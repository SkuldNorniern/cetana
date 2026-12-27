//! Loops and branches inside traced functions.

use std::ops::Range;

use numina::DType;

use super::apply::apply;
use super::error::{TraceError, TraceResult};
use super::flatten::{Shape, rebuild};
use super::forward::push;
use super::grad::{is_float, pull};
use super::graph::{Body, Graph, Op, ValueInfo};
use super::record::{recording, unrecorded};
use super::remat::trace_closed;
use crate::device::Device;
use crate::tensor::{Tensor, TensorError};
use crate::tree::{self, Tree};

fn read_predicate(pred: &Tensor) -> TraceResult<bool> {
    check_predicate(&ValueInfo::of(pred))?;
    Ok(pred.to(&Device::cpu())?.to_vec::<bool>()?[0])
}

fn check_predicate(info: &ValueInfo) -> TraceResult<()> {
    if info.dims.iter().product::<usize>() != 1 || info.dtype != DType::Bool {
        return Err(TraceError::NotPredicate {
            dims: info.dims.clone(),
            dtype: info.dtype,
        });
    }
    Ok(())
}

fn check_carry(index: usize, want: &ValueInfo, got: &ValueInfo) -> TraceResult<()> {
    if want.dims != got.dims || want.dtype != got.dtype {
        return Err(TraceError::CarryMismatch {
            index,
            expected_dims: want.dims.clone(),
            expected_dtype: want.dtype,
            got_dims: got.dims.clone(),
            got_dtype: got.dtype,
        });
    }
    Ok(())
}

fn check_carries(init: &[Tensor], got: &[Tensor]) -> TraceResult<()> {
    if got.len() < init.len() {
        return Err(TraceError::Arity {
            expected: init.len(),
            got: got.len(),
        });
    }
    for (index, (want, got)) in init.iter().zip(got).enumerate() {
        check_carry(index, &ValueInfo::of(want), &ValueInfo::of(got))?;
    }
    Ok(())
}

fn output_infos(graph: &Graph) -> Vec<ValueInfo> {
    graph
        .outputs
        .iter()
        .map(|&id| graph.info(id).clone())
        .collect()
}

fn zeros(info: &ValueInfo) -> TraceResult<Tensor> {
    Ok(Tensor::zeros(&info.dims, info.dtype, &info.device)?)
}

fn slice(t: &Tensor, at: usize) -> TraceResult<Tensor> {
    Ok(t.narrow(at, 1, 0)?.squeeze(0)?)
}

fn stack(parts: &[Tensor]) -> TraceResult<Tensor> {
    let lifted = parts
        .iter()
        .map(|p| p.unsqueeze(0))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(Tensor::cat0(&lifted)?)
}

/// Per-step outputs gathered into one stacked tensor each.
fn stack_steps(steps: &[Vec<Tensor>]) -> TraceResult<Vec<Tensor>> {
    let count = steps.first().map_or(0, Vec::len);
    (0..count)
        .map(|k| stack(&steps.iter().map(|s| s[k].clone()).collect::<Vec<_>>()))
        .collect()
}

fn scan_length(xs: &[Tensor]) -> TraceResult<usize> {
    let length = xs
        .first()
        .and_then(|x| x.dims().first().copied())
        .ok_or(TraceError::NothingToScan)?;
    for x in xs {
        let got = x.dims().first().copied().unwrap_or(0);
        if got != length {
            return Err(TraceError::ScanLength {
                expected: length,
                got,
            });
        }
    }
    if length == 0 {
        return Err(TraceError::NothingToScan);
    }
    Ok(length)
}

struct ScanParts<'a, T> {
    carry: &'a [T],
    xs: &'a [T],
    captures: &'a [T],
}

fn split_scan<T>(args: &[T], carry: usize, xs: usize) -> ScanParts<'_, T> {
    ScanParts {
        carry: &args[..carry],
        xs: &args[carry..carry + xs],
        captures: &args[carry + xs..],
    }
}

fn step_args(
    carry: &[Tensor],
    xs: &[Tensor],
    at: usize,
    captures: &[Tensor],
) -> TraceResult<Vec<Tensor>> {
    let mut args = carry.to_vec();
    for x in xs {
        args.push(slice(x, at)?);
    }
    args.extend_from_slice(captures);
    Ok(args)
}

/// Run a node that holds traced functions on `args`.
pub(crate) fn run_body(op: &Op, args: &[Tensor]) -> TraceResult<Vec<Tensor>> {
    match op {
        Op::Remat(body) => body.0.run(args),
        Op::ScanLoop {
            body,
            carry,
            xs,
            length,
        } => {
            let parts = split_scan(args, *carry, *xs);
            let mut state = parts.carry.to_vec();
            let mut steps = Vec::with_capacity(*length);
            for at in 0..*length {
                let mut outs = body
                    .0
                    .run(&step_args(&state, parts.xs, at, parts.captures)?)?;
                steps.push(outs.split_off(*carry));
                state = outs;
            }
            state.extend(stack_steps(&steps)?);
            Ok(state)
        }
        Op::Cond { branches } => {
            let first = branches[0].0.inputs.len();
            if read_predicate(&args[0])? {
                branches[0].0.run(&args[1..1 + first])
            } else {
                branches[1].0.run(&args[1 + first..])
            }
        }
        Op::While { cond, body, carry } => {
            let held = cond.0.inputs.len() - carry;
            let (state, rest) = args.split_at(*carry);
            let (cond_captures, body_captures) = rest.split_at(held);
            let mut state = state.to_vec();
            loop {
                let mut probe = state.clone();
                probe.extend_from_slice(cond_captures);
                if !read_predicate(&cond.0.run(&probe)?[0])? {
                    return Ok(state);
                }
                state.extend_from_slice(body_captures);
                state = body.0.run(&state)?;
            }
        }
        Op::CustomVjp { forward, .. } => forward.0.run(&args[..forward.0.inputs.len()]),
        Op::CustomJvp { function, .. } => function.0.run(&args[..function.0.inputs.len()]),
        Op::Host(rule) => (rule.forward)(args),
        _ => Err(TensorError::NotTraceable { op: op.name() }.into()),
    }
}

/// Loop `body` over the leading axis of every leaf of `xs`, threading `init` through
/// every step.
///
/// `body(carry, x)` takes the carry and one slice of each scanned leaf and gives the
/// next carry, shaped like `init`, and the step's outputs. Returns the final carry and
/// the step outputs with each leaf stacked along a new leading axis. Inside a traced
/// transform the loop is one node, traced once whatever its length; gradients and
/// tangents flow through the carry, the scanned inputs and anything `body` captures.
pub fn scan<C: Tree, X: Tree, Y: Tree, E: From<TraceError>>(
    body: impl Fn(&C, &X) -> Result<(C, Y), E>,
    init: &C,
    xs: &X,
) -> Result<(C, Y), E> {
    let shape = Shape::new();
    let step = |c: &[Tensor], x: &[Tensor]| -> Result<(Vec<Tensor>, Vec<Tensor>), E> {
        let (next, ys) = body(&rebuild(init, c)?, &rebuild(xs, x)?)?;
        Ok((tree::leaves(&next), shape.keep(ys)))
    };
    let (last, ys) = flat_scan(step, &tree::leaves(init), &tree::leaves(xs))?;
    Ok((rebuild(init, &last)?, shape.rebuild(ys)?))
}

/// [`scan`] over flat lists of carries, scanned inputs and step outputs.
fn flat_scan<E: From<TraceError>>(
    body: impl Fn(&[Tensor], &[Tensor]) -> Result<(Vec<Tensor>, Vec<Tensor>), E>,
    init: &[Tensor],
    xs: &[Tensor],
) -> Result<(Vec<Tensor>, Vec<Tensor>), E> {
    let length = scan_length(xs)?;
    let n = init.len();
    if !recording() {
        let mut state = init.to_vec();
        let mut steps = Vec::with_capacity(length);
        for at in 0..length {
            let slices = xs
                .iter()
                .map(|x| slice(x, at))
                .collect::<TraceResult<Vec<_>>>()?;
            let (next, ys) = body(&state, &slices)?;
            check_carries(init, &next)?;
            steps.push(ys);
            state = next;
        }
        return Ok((state, stack_steps(&steps)?));
    }
    let step = |a: &[Tensor]| -> Result<Vec<Tensor>, E> {
        let (mut next, ys) = body(&a[..n], &a[n..])?;
        check_carries(&a[..n], &next)?;
        next.truncate(n);
        next.extend(ys);
        Ok(next)
    };
    let mut first = init.to_vec();
    first.extend(unrecorded(|| {
        xs.iter()
            .map(|x| slice(x, 0))
            .collect::<TraceResult<Vec<_>>>()
    })?);
    let (body, _, captures) = trace_closed(step, &first)?;
    let mut args = init.to_vec();
    args.extend_from_slice(xs);
    args.extend(captures);
    let op = Op::ScanLoop {
        body,
        carry: n,
        xs: xs.len(),
        length,
    };
    let mut outs = apply(&op, &args.iter().collect::<Vec<_>>())?;
    let ys = outs.split_off(n);
    Ok((outs, ys))
}

/// `on_true(operands)` when the one-element bool `pred` holds, else `on_false(operands)`.
///
/// When `pred` is a traced value both branches are traced into one node that picks a
/// branch each time it runs; their results must agree in leaves, shapes and dtypes.
/// Gradients and tangents go through the branch taken.
pub fn cond<A: Tree, O: Tree, E: From<TraceError>>(
    pred: &Tensor,
    on_true: impl Fn(&A) -> Result<O, E>,
    on_false: impl Fn(&A) -> Result<O, E>,
    operands: &A,
) -> Result<O, E> {
    let shape = Shape::new();
    let branch = |f: &dyn Fn(&A) -> Result<O, E>, v: &[Tensor]| -> Result<Vec<Tensor>, E> {
        Ok(shape.keep(f(&rebuild(operands, v)?)?))
    };
    let outs = flat_cond(
        pred,
        |v: &[Tensor]| branch(&on_true, v),
        |v: &[Tensor]| branch(&on_false, v),
        &tree::leaves(operands),
    )?;
    Ok(shape.rebuild(outs)?)
}

/// [`cond`] over flat lists of operands and outputs.
fn flat_cond<E: From<TraceError>>(
    pred: &Tensor,
    on_true: impl Fn(&[Tensor]) -> Result<Vec<Tensor>, E>,
    on_false: impl Fn(&[Tensor]) -> Result<Vec<Tensor>, E>,
    operands: &[Tensor],
) -> Result<Vec<Tensor>, E> {
    check_predicate(&ValueInfo::of(pred))?;
    if !recording() || pred.trace_tag().is_none() {
        return if read_predicate(pred)? {
            on_true(operands)
        } else {
            on_false(operands)
        };
    }
    let (yes, _, yes_captures) = trace_closed(&on_true, operands)?;
    let (no, _, no_captures) = trace_closed(&on_false, operands)?;
    let (a, b) = (output_infos(&yes.0), output_infos(&no.0));
    if a.len() != b.len() {
        return Err(TraceError::Arity {
            expected: a.len(),
            got: b.len(),
        }
        .into());
    }
    for (index, (a, b)) in a.iter().zip(&b).enumerate() {
        if a.dims != b.dims || a.dtype != b.dtype {
            return Err(TraceError::BranchMismatch {
                index,
                on_true: a.dims.clone(),
                on_false: b.dims.clone(),
            }
            .into());
        }
    }
    let mut args = vec![pred.clone()];
    args.extend_from_slice(operands);
    args.extend(yes_captures);
    args.extend_from_slice(operands);
    args.extend(no_captures);
    Ok(apply(
        &Op::Cond {
            branches: [yes, no],
        },
        &args.iter().collect::<Vec<_>>(),
    )?)
}

/// Apply `body` to the carry, starting from `init`, while `cond` of the carry holds.
///
/// `cond` gives a one-element bool and `body` a carry shaped like `init`. Inside a
/// traced transform the loop is one node that reads the predicate on the host each
/// step. It has no derivative.
pub fn while_loop<C: Tree, E: From<TraceError>>(
    cond: impl Fn(&C) -> Result<Tensor, E>,
    body: impl Fn(&C) -> Result<C, E>,
    init: &C,
) -> Result<C, E> {
    let last = flat_while_loop(
        |c: &[Tensor]| cond(&rebuild(init, c)?),
        |c: &[Tensor]| Ok(tree::leaves(&body(&rebuild(init, c)?)?)),
        &tree::leaves(init),
    )?;
    Ok(rebuild(init, &last)?)
}

/// [`while_loop`] over a flat list of carries.
fn flat_while_loop<E: From<TraceError>>(
    cond: impl Fn(&[Tensor]) -> Result<Tensor, E>,
    body: impl Fn(&[Tensor]) -> Result<Vec<Tensor>, E>,
    init: &[Tensor],
) -> Result<Vec<Tensor>, E> {
    if !recording() {
        let mut state = init.to_vec();
        while read_predicate(&cond(&state)?)? {
            let next = body(&state)?;
            check_carries(init, &next)?;
            if next.len() != init.len() {
                return Err(TraceError::Arity {
                    expected: init.len(),
                    got: next.len(),
                }
                .into());
            }
            state = next;
        }
        return Ok(state);
    }
    let (test, _, test_captures) = trace_closed(|a: &[Tensor]| Ok::<_, E>(vec![cond(a)?]), init)?;
    if let Some(&id) = test.0.outputs.first() {
        check_predicate(test.0.info(id))?;
    }
    let (step, next, step_captures) = trace_closed(&body, init)?;
    check_carries(init, &next)?;
    if next.len() != init.len() {
        return Err(TraceError::Arity {
            expected: init.len(),
            got: next.len(),
        }
        .into());
    }
    let mut args = init.to_vec();
    args.extend(test_captures);
    args.extend(step_captures);
    let op = Op::While {
        cond: test,
        body: step,
        carry: init.len(),
    };
    Ok(apply(&op, &args.iter().collect::<Vec<_>>())?)
}

fn wanted(ins: &[Tensor], need: &[bool]) -> Vec<bool> {
    ins.iter()
        .enumerate()
        .map(|(i, t)| need.get(i).copied().unwrap_or(false) && is_float(t.dtype()))
        .collect()
}

fn add(total: Option<Tensor>, term: Option<Tensor>) -> TraceResult<Option<Tensor>> {
    Ok(match (total, term) {
        (Some(a), Some(b)) => Some(a.add(&b)?),
        (a, b) => a.or(b),
    })
}

fn or_zeros(t: Option<Tensor>, like: &Tensor) -> TraceResult<Tensor> {
    match t {
        Some(t) => Ok(t),
        None => zeros(&ValueInfo::of(like)),
    }
}

/// Gradients of a scan node: the forward loop again for the carries, then the body's
/// pullback from the last step to the first.
pub(crate) fn scan_loop_vjp(
    op: &Op,
    ins: &[Tensor],
    gs: &[Option<Tensor>],
    need: &[bool],
) -> TraceResult<Vec<Option<Tensor>>> {
    let Op::ScanLoop {
        body,
        carry,
        xs,
        length,
    } = op
    else {
        return Err(TensorError::NotDifferentiable { op: op.name() }.into());
    };
    let parts = split_scan(ins, *carry, *xs);
    let mut states = vec![parts.carry.to_vec()];
    for at in 0..length - 1 {
        let mut next = body
            .0
            .run(&step_args(&states[at], parts.xs, at, parts.captures)?)?;
        next.truncate(*carry);
        states.push(next);
    }
    let mut step_wrt: Vec<bool> = parts.carry.iter().map(|t| is_float(t.dtype())).collect();
    step_wrt.extend(wanted(parts.xs, &need[*carry..*carry + *xs]));
    step_wrt.extend(wanted(parts.captures, &need[*carry + *xs..]));
    let mut carry_grads: Vec<Option<Tensor>> = gs[..*carry].to_vec();
    let mut x_grads: Vec<Vec<Option<Tensor>>> = vec![Vec::with_capacity(*length); *xs];
    let mut capture_grads: Vec<Option<Tensor>> = vec![None; parts.captures.len()];
    for at in (0..*length).rev() {
        let args = step_args(&states[at], parts.xs, at, parts.captures)?;
        let mut seeds = carry_grads.clone();
        for g in &gs[*carry..] {
            seeds.push(g.as_ref().map(|g| slice(g, at)).transpose()?);
        }
        let (_, grads) = pull(
            |a: &[Tensor]| body.0.run(a),
            &args,
            &step_wrt,
            |_| Ok(seeds),
        )?;
        let mut grads = grads.into_iter();
        carry_grads = grads.by_ref().take(*carry).collect();
        for slot in x_grads.iter_mut() {
            slot.push(grads.next().flatten());
        }
        for (total, g) in capture_grads.iter_mut().zip(grads) {
            *total = add(total.take(), g)?;
        }
    }
    let mut result = carry_grads;
    for (k, mut steps) in x_grads.into_iter().enumerate() {
        steps.reverse();
        if steps.iter().all(Option::is_none) {
            result.push(None);
            continue;
        }
        let like = slice(&parts.xs[k], 0)?;
        let filled = steps
            .into_iter()
            .map(|g| or_zeros(g, &like))
            .collect::<TraceResult<Vec<_>>>()?;
        result.push(Some(stack(&filled)?));
    }
    result.extend(capture_grads);
    Ok(result)
}

/// Tangents of a scan node: the loop again carrying tangents next to the values.
pub(crate) fn scan_loop_jvp(
    op: &Op,
    ins: &[Tensor],
    ts: &[Option<Tensor>],
) -> TraceResult<Vec<Option<Tensor>>> {
    let Op::ScanLoop {
        body,
        carry,
        xs,
        length,
    } = op
    else {
        return Err(TensorError::NotDifferentiable { op: op.name() }.into());
    };
    let parts = split_scan(ins, *carry, *xs);
    let tangents = split_scan(ts, *carry, *xs);
    let mut state = parts.carry.to_vec();
    let mut state_t: Vec<Option<Tensor>> = tangents.carry.to_vec();
    let mut steps: Vec<Vec<Option<Tensor>>> = Vec::with_capacity(*length);
    for at in 0..*length {
        let args = step_args(&state, parts.xs, at, parts.captures)?;
        let mut step_t = state_t.clone();
        for t in tangents.xs {
            step_t.push(t.as_ref().map(|t| slice(t, at)).transpose()?);
        }
        step_t.extend_from_slice(tangents.captures);
        let (mut outs, mut found) = push(|a: &[Tensor]| body.0.run(a), &args, &step_t)?;
        steps.push(found.split_off(*carry));
        outs.truncate(*carry);
        state = outs;
        state_t = found;
    }
    let mut result = state_t;
    let count = steps.first().map_or(0, Vec::len);
    for k in 0..count {
        if steps.iter().all(|s| s[k].is_none()) {
            result.push(None);
            continue;
        }
        let info = body.0.info(body.0.outputs[*carry + k]).clone();
        let filled = steps
            .iter()
            .map(|s| match &s[k] {
                Some(t) => Ok(t.clone()),
                None => zeros(&info),
            })
            .collect::<TraceResult<Vec<_>>>()?;
        result.push(Some(stack(&filled)?));
    }
    Ok(result)
}

/// Positions of a cond node's inputs that can carry derivatives.
fn float_positions(ins: &[Tensor]) -> Vec<usize> {
    (1..ins.len())
        .filter(|&i| is_float(ins[i].dtype()))
        .collect()
}

/// Derivative of one branch: from the branch, the node positions of its arguments, the
/// arguments and the seeds, the values the derived node gives.
type BranchRule<'a> =
    dyn Fn(&Graph, Range<usize>, &[Tensor], &[Tensor]) -> TraceResult<Vec<Tensor>> + 'a;

/// A cond node over the same predicate whose branches are `rule` of the original ones,
/// so derivatives keep choosing the branch at run time.
fn cond_of(
    branches: &[Body; 2],
    ins: &[Tensor],
    seeds: &[Tensor],
    rule: &BranchRule<'_>,
) -> TraceResult<Vec<Tensor>> {
    let first = branches[0].0.inputs.len();
    let ranges = [1..1 + first, 1 + first..ins.len()];
    let mut args = vec![ins[0].clone()];
    let mut made = Vec::with_capacity(2);
    for (branch, range) in branches.iter().zip(&ranges) {
        let width = range.len();
        let mut examples = ins[range.clone()].to_vec();
        examples.extend_from_slice(seeds);
        let derive = |a: &[Tensor]| rule(&branch.0, range.clone(), &a[..width], &a[width..]);
        let (body, _, captures) = trace_closed(derive, &examples)?;
        args.extend(examples);
        args.extend(captures);
        made.push(body);
    }
    let [yes, no]: [Body; 2] = made.try_into().map_err(|_| TraceError::Arity {
        expected: 2,
        got: 0,
    })?;
    apply(
        &Op::Cond {
            branches: [yes, no],
        },
        &args.iter().collect::<Vec<_>>(),
    )
}

/// Gradients of a cond node, itself a cond over the branch pullbacks.
pub(crate) fn cond_vjp(
    op: &Op,
    ins: &[Tensor],
    outs: &[Tensor],
    gs: &[Option<Tensor>],
) -> TraceResult<Vec<Option<Tensor>>> {
    let Op::Cond { branches } = op else {
        return Err(TensorError::NotDifferentiable { op: op.name() }.into());
    };
    let seeds = gs
        .iter()
        .zip(outs)
        .map(|(g, out)| or_zeros(g.clone(), out))
        .collect::<TraceResult<Vec<_>>>()?;
    let positions = float_positions(ins);
    let rule = |graph: &Graph,
                range: Range<usize>,
                args: &[Tensor],
                cots: &[Tensor]|
     -> TraceResult<Vec<Tensor>> {
        let wrt: Vec<bool> = args.iter().map(|t| is_float(t.dtype())).collect();
        let cots: Vec<Option<Tensor>> = cots.iter().cloned().map(Some).collect();
        let (_, found) = pull(|a: &[Tensor]| graph.run(a), args, &wrt, |_| Ok(cots))?;
        positions
            .iter()
            .map(|&p| {
                let own = range.contains(&p).then(|| found[p - range.start].clone());
                or_zeros(own.flatten(), &ins[p])
            })
            .collect()
    };
    let values = cond_of(branches, ins, &seeds, &rule)?;
    let mut result = vec![None; ins.len()];
    for (&p, v) in positions.iter().zip(values) {
        result[p] = Some(v);
    }
    Ok(result)
}

/// Tangents of a cond node, itself a cond over the branch pushforwards.
pub(crate) fn cond_jvp(
    op: &Op,
    ins: &[Tensor],
    ts: &[Option<Tensor>],
) -> TraceResult<Vec<Option<Tensor>>> {
    let Op::Cond { branches } = op else {
        return Err(TensorError::NotDifferentiable { op: op.name() }.into());
    };
    let positions = float_positions(ins);
    let seeds = positions
        .iter()
        .map(|&p| or_zeros(ts.get(p).cloned().flatten(), &ins[p]))
        .collect::<TraceResult<Vec<_>>>()?;
    let outputs = output_infos(&branches[0].0);
    let rule = |graph: &Graph,
                range: Range<usize>,
                args: &[Tensor],
                tangents: &[Tensor]|
     -> TraceResult<Vec<Tensor>> {
        let given: Vec<Option<Tensor>> = range
            .map(|p| {
                positions
                    .iter()
                    .position(|&q| q == p)
                    .map(|k| tangents[k].clone())
            })
            .collect();
        let (_, found) = push(|a: &[Tensor]| graph.run(a), args, &given)?;
        found
            .into_iter()
            .zip(&outputs)
            .map(|(t, info)| match t {
                Some(t) => Ok(t),
                None => zeros(info),
            })
            .collect()
    };
    let values = cond_of(branches, ins, &seeds, &rule)?;
    Ok(values
        .into_iter()
        .map(|t| is_float(t.dtype()).then_some(t))
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::autodiff::check::{input, tensor};
    use crate::trace::check::assert_near;
    use crate::trace::{flat_grad, flat_jit, flat_jvp, flat_vmap, trace};

    fn data(dims: &[usize], seed: u64) -> Tensor {
        tensor(&input(dims, seed, -1.0, 1.0), DType::F64, &Device::cpu())
    }

    fn cell(h: &Tensor, x: &Tensor, w: &Tensor) -> TraceResult<(Tensor, Tensor)> {
        let next = h.matmul(w)?.add(x)?.tanh()?;
        let out = next.mul(&next)?.sum(&[1], false)?;
        Ok((next, out))
    }

    fn scanned(v: &[Tensor]) -> TraceResult<Vec<Tensor>> {
        let (last, ys) = scan(|h: &Tensor, x: &Tensor| cell(h, x, &v[2]), &v[0], &v[1])?;
        Ok(vec![last, ys])
    }

    fn unrolled(v: &[Tensor]) -> TraceResult<Vec<Tensor>> {
        let mut h = v[0].clone();
        let mut ys = Vec::new();
        for at in 0..v[1].dims()[0] {
            let (next, out) = cell(&h, &slice(&v[1], at)?, &v[2])?;
            h = next;
            ys.push(out);
        }
        Ok(vec![h, stack(&ys)?])
    }

    fn loss(
        f: fn(&[Tensor]) -> TraceResult<Vec<Tensor>>,
    ) -> impl Fn(&[Tensor]) -> TraceResult<Vec<Tensor>> {
        move |v| {
            let outs = f(v)?;
            let total = outs[0]
                .sum(&[0, 1], false)?
                .add(&outs[1].mul_scalar(0.3)?.sum(&[0, 1], false)?)?;
            Ok(vec![total])
        }
    }

    #[test]
    fn scan_matches_its_unrolled_loop_in_every_transform() {
        let inputs = [data(&[1, 3], 1), data(&[5, 3], 2), data(&[3, 3], 3)];
        let fresh = [data(&[1, 3], 4), data(&[5, 3], 5), data(&[3, 3], 6)];
        assert_near(
            &scanned(&inputs).unwrap(),
            &unrolled(&inputs).unwrap(),
            1e-12,
        );
        let (graph, _) = trace(scanned, &inputs).unwrap();
        assert_eq!(
            graph
                .nodes()
                .iter()
                .filter(|n| n.op.name() == "scan")
                .count(),
            1
        );
        assert_near(
            &graph.run(&fresh).unwrap(),
            &unrolled(&fresh).unwrap(),
            1e-12,
        );
        let want = flat_grad(loss(unrolled), &[0, 1, 2])(&inputs).unwrap();
        assert_near(
            &flat_grad(loss(scanned), &[0, 1, 2])(&inputs).unwrap(),
            &want,
            1e-12,
        );
        let compiled = flat_jit(flat_grad(loss(scanned), &[0, 1, 2]));
        assert_near(
            &compiled.call(&fresh).unwrap(),
            &flat_grad(loss(unrolled), &[0, 1, 2])(&fresh).unwrap(),
            1e-12,
        );
        let tangents = [data(&[1, 3], 7), data(&[5, 3], 8), data(&[3, 3], 9)];
        assert_near(
            &flat_jvp(scanned, &inputs, &tangents).unwrap().1,
            &flat_jvp(unrolled, &inputs, &tangents).unwrap().1,
            1e-12,
        );
        let second = |f: fn(&[Tensor]) -> TraceResult<Vec<Tensor>>| {
            move |v: &[Tensor]| -> TraceResult<Vec<Tensor>> {
                let g = flat_grad(loss(f), &[0, 1, 2])(v)?;
                Ok(vec![g[2].mul(&g[2])?.sum(&[0, 1], false)?])
            }
        };
        assert_near(
            &flat_grad(second(scanned), &[0, 1, 2])(&inputs).unwrap(),
            &flat_grad(second(unrolled), &[0, 1, 2])(&inputs).unwrap(),
            1e-10,
        );
        let batch = [
            data(&[4, 1, 3], 10),
            data(&[5, 4, 3], 11),
            inputs[2].clone(),
        ];
        let axes = [Some(0), Some(1), None];
        assert_near(
            &flat_vmap(scanned, &axes, &[0, 1])(&batch).unwrap(),
            &flat_vmap(unrolled, &axes, &[0, 1])(&batch).unwrap(),
            1e-12,
        );
        assert!(matches!(
            scan(
                |c: &Tensor, _: &Tensor| Ok::<_, TraceError>((c.sum(&[1], true)?, ())),
                &inputs[0],
                &inputs[1]
            ),
            Err(TraceError::CarryMismatch { index: 0, .. })
        ));
        assert!(matches!(
            scan(
                |c: &Tensor, (): &()| Ok::<_, TraceError>((c.clone(), ())),
                &inputs[0],
                &()
            ),
            Err(TraceError::NothingToScan)
        ));
    }

    fn branchy(v: &[Tensor]) -> TraceResult<Vec<Tensor>> {
        let zero = Tensor::zeros(&[1], DType::F64, &v[0].device())?;
        let pred = v[0].sum(&[0], true)?.gt(&zero)?;
        let w = &v[1];
        let y = cond(
            &pred,
            |o: &Tensor| -> TraceResult<Tensor> { Ok(o.exp()?.mul(w)?) },
            |o: &Tensor| -> TraceResult<Tensor> { Ok(o.sin()?.sub(w)?) },
            &v[0],
        )?;
        Ok(vec![y])
    }

    fn yes(v: &[Tensor]) -> TraceResult<Vec<Tensor>> {
        Ok(vec![v[0].exp()?.mul(&v[1])?])
    }

    fn no(v: &[Tensor]) -> TraceResult<Vec<Tensor>> {
        Ok(vec![v[0].sin()?.sub(&v[1])?])
    }

    fn branch_of(v: &[Tensor]) -> fn(&[Tensor]) -> TraceResult<Vec<Tensor>> {
        if v[0].sum(&[0], false).unwrap().item::<f64>().unwrap() > 0.0 {
            yes
        } else {
            no
        }
    }

    fn taken(v: &[Tensor]) -> TraceResult<Vec<Tensor>> {
        branch_of(v)(v)
    }

    #[test]
    fn cond_follows_the_predicate_at_run_time() {
        let up = [data(&[3], 1).abs().unwrap(), data(&[3], 2)];
        let down = [up[0].neg().unwrap(), data(&[3], 3)];
        let total = |f: fn(&[Tensor]) -> TraceResult<Vec<Tensor>>| {
            move |v: &[Tensor]| -> TraceResult<Vec<Tensor>> {
                let y = f(v)?;
                Ok(vec![y[0].mul(&y[0])?.sum(&[0], false)?])
            }
        };
        let (graph, _) = trace(branchy, &up).unwrap();
        let compiled = flat_jit(flat_grad(total(branchy), &[0, 1]));
        for inputs in [&up, &down] {
            assert_near(&branchy(inputs).unwrap(), &taken(inputs).unwrap(), 0.0);
            assert_near(&graph.run(inputs).unwrap(), &taken(inputs).unwrap(), 1e-12);
            let want = flat_grad(total(branch_of(inputs)), &[0, 1])(inputs).unwrap();
            assert_near(
                &flat_grad(total(branchy), &[0, 1])(inputs).unwrap(),
                &want,
                1e-12,
            );
            assert_near(&compiled.call(inputs).unwrap(), &want, 1e-12);
            let t = [data(&[3], 5), data(&[3], 6)];
            assert_near(
                &flat_jvp(branchy, inputs, &t).unwrap().1,
                &flat_jvp(branch_of(inputs), inputs, &t).unwrap().1,
                1e-12,
            );
        }
        assert_eq!((compiled.compiles(), compiled.hits()), (1, 1));
        let mixed =
            Tensor::cat0(&[up[0].unsqueeze(0).unwrap(), down[0].unsqueeze(0).unwrap()]).unwrap();
        let mapped = flat_vmap(branchy, &[Some(0), None], &[0])(&[mixed, up[1].clone()]).unwrap();
        let rows = [
            taken(&[up[0].clone(), up[1].clone()]).unwrap(),
            taken(&[down[0].clone(), up[1].clone()]).unwrap(),
        ];
        let want = Tensor::cat0(&[
            rows[0][0].unsqueeze(0).unwrap(),
            rows[1][0].unsqueeze(0).unwrap(),
        ])
        .unwrap();
        assert_near(&mapped, &[want], 1e-12);
        let wrong = |v: &[Tensor]| -> TraceResult<Vec<Tensor>> {
            let pred = v[0].sum(&[0], true)?.gt(&v[0].narrow(0, 1, 0)?)?;
            let y = cond(
                &pred,
                |o: &Tensor| -> TraceResult<Tensor> { Ok(o.clone()) },
                |o: &Tensor| -> TraceResult<Tensor> { Ok(o.sum(&[0], true)?) },
                &v[0],
            )?;
            Ok(vec![y])
        };
        assert!(matches!(
            trace(wrong, &up),
            Err(TraceError::BranchMismatch { index: 0, .. })
        ));
    }

    fn doubling(v: &[Tensor]) -> TraceResult<Vec<Tensor>> {
        let limit = &v[1];
        let (x, steps) = while_loop(
            |(x, _): &(Tensor, Tensor)| -> TraceResult<Tensor> {
                Ok(x.sum(&[0], true)?.lt(limit)?)
            },
            |(x, n): &(Tensor, Tensor)| Ok((x.mul_scalar(2.0)?, n.add_scalar(1.0)?)),
            &(v[0].clone(), v[0].sum(&[0], true)?.mul_scalar(0.0)?),
        )?;
        Ok(vec![x, steps])
    }

    #[test]
    fn while_loop_runs_until_the_predicate_fails() {
        let x = Tensor::from_slice(&[0.5f64, 0.25], &[2], &Device::cpu()).unwrap();
        let limit = |v: f64| Tensor::from_slice(&[v], &[1], &Device::cpu()).unwrap();
        let compiled = flat_jit(doubling);
        for (bound, steps) in [(10.0, 4.0), (0.5, 0.0), (100.0, 8.0)] {
            let inputs = [x.clone(), limit(bound)];
            let eager = doubling(&inputs).unwrap();
            assert_eq!(eager[1].to_vec::<f64>().unwrap(), vec![steps]);
            assert_near(&compiled.call(&inputs).unwrap(), &eager, 0.0);
        }
        assert_eq!(compiled.compiles(), 1);
        assert!(matches!(
            flat_grad(
                |v: &[Tensor]| Ok::<_, TraceError>(vec![doubling(v)?[0].sum(&[0], false)?]),
                &[0]
            )(&[x, limit(3.0)]),
            Err(TraceError::Tensor(TensorError::NotDifferentiable { .. }))
        ));
    }
}
