use std::slice::from_ref;
use std::sync::{Arc, Mutex, PoisonError};

use numina::DType;

use super::bucket::no_grads;
use super::error::{
    CollectiveFault, CollectiveResult, ConfigField, DistributedResult, FaultResult,
};
use super::group::Group;
use crate::device::Device;
use crate::nn::functional::Dispatch;
use crate::tensor::Tensor;
use crate::trace::{TraceResult, host_op};

/// Expert parallelism over a group: of `experts` experts, rank `r` owns the `experts / size`
/// starting at `r * experts / size`. Tokens routed with [`route`](crate::nn::functional::route) and
/// sorted with [`dispatch`](crate::nn::functional::dispatch) and [`permute`](crate::nn::functional::permute) on
/// their own rank travel to the owners of their experts with
/// [`dispatch`](Self::dispatch), and the owners' outputs come back with
/// [`combine`](Self::combine), ready for [`unpermute`](crate::nn::functional::unpermute). Both are
/// differentiable: the gradient of each is the exchange the other way.
///
/// How many rows go where depends on the routing, so each call reads the expert counts back
/// to the host and talks to every rank of the group directly.
#[derive(Clone)]
pub struct ExpertParallel {
    group: Group,
    experts: usize,
}

/// Where [`ExpertParallel::dispatch`] sent the rows, for the [`combine`](ExpertParallel::combine)
/// that brings them back.
#[derive(Clone)]
pub struct ExpertRoute {
    plan: Arc<Mutex<Option<Plan>>>,
    /// `I32` `[local experts + 1]`: where each of this rank's experts starts in the rows
    /// [`dispatch`](ExpertParallel::dispatch) returned, as
    /// [`Tensor::grouped_matmul`] takes them.
    pub offsets: Tensor,
}

/// Row counts and orders of one dispatch, made from the routing when the dispatch runs.
struct Plan {
    send: Vec<usize>,
    recv: Vec<usize>,
    slots: usize,
    kept: usize,
    order: Tensor,
    inverse: Tensor,
}

type Shared = Arc<Mutex<Option<Plan>>>;

impl ExpertParallel {
    pub fn new(group: &Group, experts: usize) -> DistributedResult<ExpertParallel> {
        if experts == 0 || experts % group.size() != 0 {
            return Err(CollectiveFault::BadConfig {
                field: ConfigField::Experts,
            }
            .into());
        }
        Ok(ExpertParallel {
            group: group.clone(),
            experts,
        })
    }

    pub fn group(&self) -> &Group {
        &self.group
    }

    /// Experts this rank owns.
    pub fn local_experts(&self) -> usize {
        self.experts / self.group.size()
    }

    /// Global id of this rank's first expert.
    pub fn first_expert(&self) -> usize {
        self.group.rank() * self.local_experts()
    }

    /// The rows of `rows`, `[tokens * k, dim]` sorted by expert as `d` says, that every rank
    /// routed to this rank's experts, sorted by local expert. Rows `d` dropped (ids of
    /// `experts` or more) stay behind.
    pub fn dispatch(
        &self,
        rows: &Tensor,
        d: &Dispatch,
    ) -> DistributedResult<(Tensor, ExpertRoute)> {
        let shared: Shared = Arc::default();
        let (me, plan) = (self.clone(), Arc::clone(&shared));
        let slots = rows.dims().first().copied().unwrap_or(0);
        let device = rows.device();
        let mut offsets = host_op(
            "expert_plan",
            from_ref(&d.offsets),
            move |xs| {
                let offsets = me.plan(&xs[0], slots, &device, &plan);
                Ok(vec![offsets.map_err(|e| e.in_trace("expert_plan"))?])
            },
            no_grads,
        )?;
        let offsets = offsets.pop().ok_or(CollectiveFault::GroupClosed)?;
        let sorted = send_op(&self.group, &shared, rows, &offsets)?;
        Ok((
            sorted,
            ExpertRoute {
                plan: shared,
                offsets,
            },
        ))
    }

    /// This rank's expert outputs `y`, in the order [`dispatch`](Self::dispatch) returned
    /// their inputs, sent back to the ranks the tokens came from: `[tokens * k, dim]` in the
    /// sorted order of their [`Dispatch`], with zero rows for the dropped ones.
    pub fn combine(&self, y: &Tensor, route: &ExpertRoute) -> DistributedResult<Tensor> {
        Ok(return_op(&self.group, &route.plan, y)?)
    }

    /// Work out where the rows go from `offsets`, the global expert offsets of this rank's
    /// [`Dispatch`], store it in `shared`, and return the local expert offsets.
    fn plan(
        &self,
        offsets: &Tensor,
        slots: usize,
        device: &Device,
        shared: &Shared,
    ) -> CollectiveResult<Tensor> {
        let (size, local) = (self.group.size(), self.local_experts());
        let offsets = offsets.to_dtype(DType::I64)?.to_vec::<i64>()?;
        if offsets.len() != self.experts + 1 {
            return Err(CollectiveFault::ShapeMismatch {
                expected: vec![self.experts + 1],
                got: vec![offsets.len()],
            }
            .into());
        }
        let counts: Vec<i64> = offsets.windows(2).map(|w| w[1] - w[0]).collect();
        let kept = count(offsets[self.experts])?;
        let send = counts
            .chunks(local)
            .map(|c| count(c.iter().sum()))
            .collect::<FaultResult<Vec<_>>>()?;
        let mine = Tensor::from_vec(counts, &[self.experts], &Device::cpu())?;
        let matrix = self
            .group
            .all_to_all(&mine)
            .finish()?
            .to_vec::<i64>()?
            .into_iter()
            .map(count)
            .collect::<FaultResult<Vec<usize>>>()?;
        let recv: Vec<usize> = matrix.chunks(local).map(|c| c.iter().sum()).collect();
        let total: usize = recv.iter().sum();
        let mut starts = Vec::with_capacity(size);
        let mut at = 0;
        for &n in &recv {
            starts.push(at);
            at += n;
        }
        let mut order = Vec::with_capacity(total);
        let mut bounds = vec![0i32];
        for expert in 0..local {
            for src in 0..size {
                let before: usize = matrix[src * local..src * local + expert].iter().sum();
                let first = starts[src] + before;
                order.extend((first..first + matrix[src * local + expert]).map(|i| i as i32));
            }
            bounds.push(order.len() as i32);
        }
        let mut inverse = vec![0i32; total];
        for (position, &row) in order.iter().enumerate() {
            inverse[row as usize] = position as i32;
        }
        *shared.lock().unwrap_or_else(PoisonError::into_inner) = Some(Plan {
            send,
            recv,
            slots,
            kept,
            order: Tensor::from_vec(order, &[total], device)?,
            inverse: Tensor::from_vec(inverse, &[total], device)?,
        });
        Ok(Tensor::from_vec(bounds, &[local + 1], device)?)
    }
}

fn count(n: i64) -> FaultResult<usize> {
    usize::try_from(n).map_err(|_| CollectiveFault::BadConfig {
        field: ConfigField::Counts,
    })
}

fn with_plan<T>(
    shared: &Shared,
    f: impl FnOnce(&Plan) -> CollectiveResult<T>,
) -> CollectiveResult<T> {
    let plan = shared.lock().unwrap_or_else(PoisonError::into_inner);
    f(plan.as_ref().ok_or(CollectiveFault::GroupClosed)?)
}

/// The kept rows of `rows` sent to the owners of their experts and sorted by local expert;
/// `after` only orders the node behind the plan.
fn send_op(group: &Group, shared: &Shared, rows: &Tensor, after: &Tensor) -> TraceResult<Tensor> {
    let (forward, back) = (
        (group.clone(), Arc::clone(shared)),
        (group.clone(), Arc::clone(shared)),
    );
    let mut out = host_op(
        "expert_send",
        &[rows.clone(), after.clone()],
        move |xs| {
            let (group, shared) = &forward;
            let sorted = with_plan(shared, |plan| {
                let kept = xs[0].narrow(0, plan.kept, 0)?;
                let received = group.all_to_all_v(&kept, &plan.send, &plan.recv).finish()?;
                Ok(received.index_select(&plan.order, 0)?)
            })
            .map_err(|e| e.in_trace("expert_send"))?;
            Ok(vec![sorted])
        },
        move |ins, _, gs| match gs.first().cloned().flatten() {
            Some(g) => Ok(vec![Some(return_op(&back.0, &back.1, &g)?), None]),
            None => no_grads(ins, &[], &[]),
        },
    )?;
    Ok(out.pop().unwrap_or_else(|| rows.clone()))
}

/// Rows in the order [`send_op`] gave, sent back to where they came from and padded with
/// zero rows for the dropped ones.
fn return_op(group: &Group, shared: &Shared, y: &Tensor) -> TraceResult<Tensor> {
    let (forward, back) = (
        (group.clone(), Arc::clone(shared)),
        (group.clone(), Arc::clone(shared)),
    );
    let mut out = host_op(
        "expert_return",
        from_ref(y),
        move |xs| {
            let (group, shared) = &forward;
            let full = with_plan(shared, |plan| {
                let sent = xs[0].index_select(&plan.inverse, 0)?;
                let returned = group.all_to_all_v(&sent, &plan.recv, &plan.send).finish()?;
                if plan.kept == plan.slots {
                    return Ok(returned);
                }
                let mut dims = returned.dims().to_vec();
                dims[0] = plan.slots - plan.kept;
                let dropped = Tensor::zeros(&dims, returned.dtype(), &returned.device())?;
                Ok(Tensor::cat0(&[returned, dropped])?)
            })
            .map_err(|e| e.in_trace("expert_return"))?;
            Ok(vec![full])
        },
        move |ins, _, gs| match gs.first().cloned().flatten() {
            Some(g) => {
                let none = Tensor::zeros(&[0], DType::I32, &g.device())?;
                Ok(vec![Some(send_op(&back.0, &back.1, &g, &none)?)])
            }
            None => no_grads(ins, &[], &[]),
        },
    )?;
    Ok(out.pop().unwrap_or_else(|| y.clone()))
}

#[cfg(test)]
mod tests {
    use super::super::group::tests::{drive, run_join};
    use super::*;
    use crate::nn::functional::{dispatch, permute, unpermute};
    use crate::trace::value_and_grad;

    const EXPERTS: usize = 6;
    const DIM: usize = 4;
    const K: usize = 2;

    /// `[EXPERTS, DIM, DIM]`.
    fn weights() -> Tensor {
        let values = (0..EXPERTS * DIM * DIM)
            .map(|i| (((i / (DIM * DIM)) * 31 + i * 7) % 13) as f32 / 6.0 - 1.0)
            .collect();
        Tensor::from_vec(values, &[EXPERTS, DIM, DIM], &Device::cpu()).unwrap()
    }

    fn tokens(rank: usize) -> (Tensor, Tensor, Tensor) {
        let cpu = Device::cpu();
        let n = 3 + rank;
        let x = (0..n * DIM)
            .map(|i| ((i * 5 + rank) % 11) as f32 / 5.0 - 1.0)
            .collect();
        let ids = (0..n * K)
            .map(|s| match s {
                1 => EXPERTS as i32,
                s => ((s / K * 5 + rank * 3 + s % K * 2) % EXPERTS) as i32,
            })
            .collect();
        let gates = (0..n * K).map(|s| 0.25 + (s % 3) as f32 * 0.25).collect();
        (
            Tensor::from_vec(x, &[n, DIM], &cpu).unwrap(),
            Tensor::from_vec(ids, &[n, K], &cpu).unwrap(),
            Tensor::from_vec(gates, &[n, K], &cpu).unwrap(),
        )
    }

    fn check(group: Group) {
        let w = weights();
        let (x, ids, gates) = tokens(group.rank());
        let d = dispatch(&ids, EXPERTS).unwrap();
        let reference = |x: &Tensor, (): &()| -> DistributedResult<Tensor> {
            let y = permute(x, &d)?.grouped_matmul(&w, &d.offsets)?;
            Ok(unpermute(&y, &d, &gates)?.mul(x)?.sum_all()?)
        };
        let ep = ExpertParallel::new(&group, EXPERTS).unwrap();
        let parallel = |x: &Tensor, (): &()| -> DistributedResult<Tensor> {
            let (rows, route) = ep.dispatch(&permute(x, &d)?, &d)?;
            let mine = w.narrow(ep.first_expert(), ep.local_experts(), 0)?;
            let y = rows.grouped_matmul(&mine, &route.offsets)?;
            let back = ep.combine(&y, &route)?;
            Ok(unpermute(&back, &d, &gates)?.mul(x)?.sum_all()?)
        };
        let (want, want_grad) = value_and_grad(reference)(&x, &()).unwrap();
        let (got, got_grad) = value_and_grad(parallel)(&x, &()).unwrap();
        let close = |a: &Tensor, b: &Tensor| {
            for (p, q) in a
                .to_vec::<f32>()
                .unwrap()
                .iter()
                .zip(b.to_vec::<f32>().unwrap())
            {
                assert!((p - q).abs() <= 1e-5 * (1.0 + q.abs()), "{p} vs {q}");
            }
        };
        close(&got, &want);
        close(&got_grad, &want_grad);
    }

    #[test]
    fn experts_across_ranks_match_one_rank() {
        for world in [1, 2, 3] {
            drive(Group::local(&vec![Device::cpu(); world]).unwrap(), &check);
        }
        run_join(2, 1, 2, check);
        assert!(
            ExpertParallel::new(
                &Group::local(&[Device::cpu(), Device::cpu()]).unwrap()[0],
                5
            )
            .is_err()
        );
    }
}
