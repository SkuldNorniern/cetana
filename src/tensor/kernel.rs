use std::mem::take;

use numina::cpu::{BinaryOp, CompareOp, UnaryOp};
use numina::{DType, Layout, NuminaError, Shape, broadcast_shapes};

use super::dense::Tensor;
use super::error::{TensorError, TensorResult};
use crate::device::{DeviceBuffer, Gpu};
use crate::kernels::{Gemm, GemmOperand, Operand, ReduceKind};
use crate::storage::Storage;
use crate::trace::Fused;

pub(super) fn unsupported(op: &'static str, dtype: DType) -> TensorError {
    TensorError::UnsupportedOnDevice { op, dtype }
}

pub(super) fn buffer(t: &Tensor) -> TensorResult<&DeviceBuffer> {
    match &*t.storage {
        Storage::Device { buf, .. } => Ok(buf),
        Storage::Host(_) => Err(TensorError::NotDeviceResident),
    }
}

pub(super) fn wrap(buf: DeviceBuffer, dims: &[usize]) -> TensorResult<Tensor> {
    let layout = numina::Layout::contiguous(numina::Shape::try_from(dims)?)?;
    let dtype = buf.dtype();
    Ok(Tensor::from_storage(Storage::Device { buf, layout, dtype }))
}

fn is_dense(t: &Tensor, buf: &DeviceBuffer) -> bool {
    t.layout.is_contiguous() && t.layout.offset() == 0 && t.numel() == buf.len()
}

pub(super) fn dense(t: &Tensor) -> TensorResult<Tensor> {
    if is_dense(t, buffer(t)?) {
        Ok(t.clone())
    } else {
        materialize(t)
    }
}

/// A tensor of `dims` filled with `value` on `gpu`, or `None` when the dtype has no fill.
pub(super) fn full(
    gpu: &Gpu,
    dims: &[usize],
    value: f64,
    dtype: DType,
) -> TensorResult<Option<Tensor>> {
    if !matches!(dtype, DType::F32 | DType::BF16) {
        return Ok(None);
    }
    let len = dims.iter().product();
    wrap(gpu.fill_dev(len, value as f32, dtype)?, dims).map(Some)
}

pub(super) fn contiguous(t: &Tensor) -> TensorResult<Tensor> {
    if t.numel() == 0 {
        return Ok(t.clone());
    }
    materialize(t)
}

pub(super) fn copy(t: &Tensor) -> TensorResult<Tensor> {
    if t.numel() == 0 {
        return Ok(t.clone());
    }
    materialize(t)
}

fn materialize(t: &Tensor) -> TensorResult<Tensor> {
    let buf = buffer(t)?;
    let offset =
        isize::try_from(t.layout.offset()).map_err(|_| unsupported("contiguous", t.dtype))?;
    let out = buf
        .gpu()
        .strided_copy_dev(buf, t.dims(), t.layout.strides(), offset)?;
    wrap(out, t.dims())
}

pub(super) fn fused(kernel: &Fused, inputs: &[&Tensor]) -> TensorResult<Vec<Tensor>> {
    let shape = Shape::try_from(kernel.shape.as_slice())?;
    let layouts = inputs
        .iter()
        .map(|t| t.layout.broadcast_to(&shape))
        .collect::<Result<Vec<_>, _>>()?;
    let operands = inputs
        .iter()
        .zip(&layouts)
        .map(|(t, layout)| operand(t, layout))
        .collect::<TensorResult<Vec<_>>>()?;
    let Some(first) = operands.first() else {
        return Err(TensorError::EmptyConcat);
    };
    let outs = first
        .buf
        .gpu()
        .fused_dev(kernel, &kernel.shape, &operands)?;
    outs.into_iter()
        .map(|buf| wrap(buf, &kernel.shape))
        .collect()
}

pub(super) fn cat0(parts: &[Tensor], dims: &[usize]) -> TensorResult<Tensor> {
    let first = parts.first().ok_or(TensorError::EmptyConcat)?;
    let gpu = buffer(first)?.gpu().clone();
    let total: usize = dims.iter().product();
    let out = gpu.alloc_dev_dtype(total, first.dtype)?;
    let mut at = 0;
    for part in parts {
        if part.numel() == 0 {
            continue;
        }
        let part = dense(part)?;
        gpu.place_dev(&out, at, buffer(&part)?)?;
        at += part.numel();
    }
    wrap(out, dims)
}

fn binary_name(op: BinaryOp) -> &'static str {
    match op {
        BinaryOp::Add => "add",
        BinaryOp::Sub => "sub",
        BinaryOp::Mul => "mul",
        BinaryOp::Div => "div",
        BinaryOp::Maximum => "maximum",
        BinaryOp::Minimum => "minimum",
        BinaryOp::Pow => "pow",
        _ => "binary",
    }
}

fn operand<'a>(t: &'a Tensor, layout: &'a Layout) -> TensorResult<Operand<'a>> {
    let offset = isize::try_from(layout.offset()).map_err(|_| unsupported("view", t.dtype))?;
    Ok(Operand {
        buf: buffer(t)?,
        strides: layout.strides(),
        offset,
    })
}

fn float_dtype(op: &'static str, dtype: DType) -> TensorResult<()> {
    match dtype {
        DType::F32 | DType::BF16 => Ok(()),
        _ => Err(unsupported(op, dtype)),
    }
}

pub(super) fn binary(op: BinaryOp, a: &Tensor, b: &Tensor) -> TensorResult<Tensor> {
    let name = binary_name(op);
    float_dtype(name, a.dtype)?;
    let shape = broadcast_shapes(a.shape(), b.shape())?;
    let (la, lb) = (
        a.layout.broadcast_to(&shape)?,
        b.layout.broadcast_to(&shape)?,
    );
    let (oa, ob) = (operand(a, &la)?, operand(b, &lb)?);
    let out = oa.buf.gpu().binary_dev(op, shape.dims(), oa.clone(), ob)?;
    wrap(out, shape.dims())
}

pub(super) fn binary_scalar(op: BinaryOp, a: &Tensor, s: f64) -> TensorResult<Tensor> {
    float_dtype(binary_name(op), a.dtype)?;
    let oa = operand(a, &a.layout)?;
    let out = oa
        .buf
        .gpu()
        .binary_scalar_dev(op, a.dims(), oa.clone(), s as f32)?;
    wrap(out, a.dims())
}

pub(super) fn compare(op: CompareOp, a: &Tensor, b: &Tensor) -> TensorResult<Tensor> {
    float_dtype("compare", a.dtype)?;
    let shape = broadcast_shapes(a.shape(), b.shape())?;
    let (la, lb) = (
        a.layout.broadcast_to(&shape)?,
        b.layout.broadcast_to(&shape)?,
    );
    let (oa, ob) = (operand(a, &la)?, operand(b, &lb)?);
    wrap(
        oa.buf.gpu().compare_dev(op, shape.dims(), oa.clone(), ob)?,
        shape.dims(),
    )
}

pub(super) fn select(mask: &Tensor, on_true: &Tensor, on_false: &Tensor) -> TensorResult<Tensor> {
    float_dtype("where", on_true.dtype)?;
    if mask.dtype != DType::Bool {
        return Err(TensorError::DTypeMismatch {
            op: "where",
            left: mask.dtype,
            right: DType::Bool,
        });
    }
    let shape = broadcast_shapes(
        mask.shape(),
        &broadcast_shapes(on_true.shape(), on_false.shape())?,
    )?;
    let lm = mask.layout.broadcast_to(&shape)?;
    let lt = on_true.layout.broadcast_to(&shape)?;
    let lf = on_false.layout.broadcast_to(&shape)?;
    let (om, ot, of) = (
        operand(mask, &lm)?,
        operand(on_true, &lt)?,
        operand(on_false, &lf)?,
    );
    wrap(
        om.buf.gpu().where_dev(shape.dims(), om.clone(), ot, of)?,
        shape.dims(),
    )
}

pub(super) fn unary(op: UnaryOp, a: &Tensor) -> TensorResult<Tensor> {
    float_dtype("unary", a.dtype)?;
    let oa = operand(a, &a.layout)?;
    wrap(oa.buf.gpu().unary_dev(op, a.dims(), oa.clone())?, a.dims())
}

fn reduce_name(kind: ReduceKind) -> &'static str {
    match kind {
        ReduceKind::Sum => "sum",
        ReduceKind::Mean => "mean",
        ReduceKind::Max => "max",
        ReduceKind::Min => "min",
    }
}

struct Rows {
    moved: Tensor,
    rows: usize,
    n: usize,
    dims: Vec<usize>,
}

fn rows_view(t: &Tensor, axes: &[usize], keepdim: bool) -> TensorResult<Rows> {
    let rank = t.rank();
    let mut axes = axes.to_vec();
    axes.sort_unstable();
    if let Some(&axis) = axes.iter().find(|&&axis| axis >= rank) {
        return Err(NuminaError::AxisOutOfRange { axis, rank }.into());
    }
    if let Some(pair) = axes.windows(2).find(|pair| pair[0] == pair[1]) {
        return Err(NuminaError::DuplicateAxis { axis: pair[0] }.into());
    }
    let dims = t.dims();
    let kept: Vec<usize> = (0..rank).filter(|i| !axes.contains(i)).collect();
    let perm: Vec<usize> = kept.iter().chain(&axes).copied().collect();
    let out_dims = (0..rank)
        .filter_map(|i| match (axes.contains(&i), keepdim) {
            (false, _) => Some(dims[i]),
            (true, true) => Some(1),
            (true, false) => None,
        })
        .collect();
    Ok(Rows {
        moved: t.permute(&perm)?.contiguous()?,
        rows: kept.iter().map(|&i| dims[i]).product(),
        n: axes.iter().map(|&i| dims[i]).product(),
        dims: out_dims,
    })
}

fn row_base(rows: &Rows) -> usize {
    if rows.rows * rows.n == 0 {
        0
    } else {
        rows.moved.layout.offset()
    }
}

/// Reduction over a leading run of axes of a contiguous tensor, which needs no copy.
fn reduce_outer(
    kind: ReduceKind,
    t: &Tensor,
    axes: &[usize],
    keepdim: bool,
) -> TensorResult<Option<Tensor>> {
    let mut sorted = axes.to_vec();
    sorted.sort_unstable();
    let lead = sorted.len();
    if lead == 0
        || lead >= t.rank()
        || !t.is_contiguous()
        || sorted.iter().enumerate().any(|(i, &a)| a != i)
    {
        return Ok(None);
    }
    let dims = t.dims();
    let rows: usize = dims[..lead].iter().product();
    let n: usize = dims[lead..].iter().product();
    if rows * n == 0 {
        return Ok(None);
    }
    let mut out_dims = if keepdim { vec![1; lead] } else { Vec::new() };
    out_dims.extend_from_slice(&dims[lead..]);
    let buf = buffer(t)?;
    let out = buf
        .gpu()
        .reduce_outer_dev(kind, buf, t.layout.offset(), rows, n)?;
    wrap(out, &out_dims).map(Some)
}

pub(super) fn reduce(
    kind: ReduceKind,
    t: &Tensor,
    axes: &[usize],
    keepdim: bool,
) -> TensorResult<Tensor> {
    let name = reduce_name(kind);
    float_dtype(name, t.dtype)?;
    if let Some(out) = reduce_outer(kind, t, axes, keepdim)? {
        return Ok(out);
    }
    let view = rows_view(t, axes, keepdim)?;
    let extreme = matches!(kind, ReduceKind::Max | ReduceKind::Min);
    if extreme && view.n == 0 && view.rows != 0 {
        return Err(NuminaError::InvalidOperand { op: name }.into());
    }
    let buf = buffer(&view.moved)?;
    let out = buf
        .gpu()
        .reduce_rows_dev(kind, buf, row_base(&view), view.rows, view.n)?;
    wrap(out, &view.dims)
}

pub(super) fn arg_reduce(
    largest: bool,
    t: &Tensor,
    axis: usize,
    keepdim: bool,
) -> TensorResult<Tensor> {
    let name = if largest { "argmax" } else { "argmin" };
    float_dtype(name, t.dtype)?;
    let view = rows_view(t, &[axis], keepdim)?;
    if view.n == 0 && view.rows != 0 {
        return Err(NuminaError::InvalidOperand { op: name }.into());
    }
    let buf = buffer(&view.moved)?;
    let out = buf
        .gpu()
        .arg_rows_dev(largest, buf, row_base(&view), view.rows, view.n)?;
    wrap(out, &view.dims)
}

pub(super) fn softmax(a: &Tensor, axis: usize, log: bool) -> TensorResult<Tensor> {
    let name = if log { "log_softmax" } else { "softmax" };
    float_dtype(name, a.dtype)?;
    let rank = a.rank();
    if axis >= rank {
        return Err(NuminaError::AxisOutOfRange { axis, rank }.into());
    }
    let perm: Vec<usize> = (0..rank).filter(|&i| i != axis).chain([axis]).collect();
    let moved = a.permute(&perm)?.contiguous()?;
    let n = a.dims()[axis];
    let rows = a.numel().checked_div(n).unwrap_or(0);
    let base = if a.numel() == 0 {
        0
    } else {
        moved.layout.offset()
    };
    let buf = buffer(&moved)?;
    let out = wrap(
        buf.gpu().softmax_rows_dev(buf, base, rows, n, log)?,
        moved.dims(),
    )?;
    let mut inverse = vec![0; rank];
    for (at, &i) in perm.iter().enumerate() {
        inverse[i] = at;
    }
    out.permute(&inverse)?.contiguous()
}

pub(super) fn cast(a: &Tensor, to: DType) -> TensorResult<Tensor> {
    match (a.dtype, to) {
        (DType::F32, DType::BF16) | (DType::BF16, DType::F32) => {}
        _ => return Err(unsupported("to_dtype", to)),
    }
    let a_dense = dense(a)?;
    let buf = buffer(&a_dense)?;
    wrap(buf.gpu().cast_dev(buf, to)?, a.dims())
}

pub(super) fn matmul(a: &Tensor, b: &Tensor) -> TensorResult<Tensor> {
    matmul_bias(a, b, None)
}

/// `a @ b` plus `bias` per column, added in the gemm epilogue when the kernel reads the
/// operands directly.
pub(super) fn matmul_bias(a: &Tensor, b: &Tensor, bias: Option<&Tensor>) -> TensorResult<Tensor> {
    let dtype = a.dtype;
    let (ra, rb) = (a.rank(), b.rank());
    if !matches!(dtype, DType::F32 | DType::BF16) || ra < 2 || rb < 2 || a.numel() * b.numel() == 0
    {
        return Err(unsupported("matmul", dtype));
    }
    let (m, k) = (a.dims()[ra - 2], a.dims()[ra - 1]);
    let (k2, n) = (b.dims()[rb - 2], b.dims()[rb - 1]);
    if k != k2 {
        return Err(TensorError::MatmulShape {
            left: a.dims().to_vec(),
            right: b.dims().to_vec(),
        });
    }
    let (batch_a, batch_b) = (&a.dims()[..ra - 2], &b.dims()[..rb - 2]);
    let folded = rb == 2;
    if !folded && batch_a != batch_b {
        return Err(unsupported("matmul", dtype));
    }
    let batch: usize = batch_a.iter().product();
    let rows = if folded { batch * m } else { m };
    let mut dims = batch_a.to_vec();
    dims.extend([m, n]);
    let gpu = buffer(a)?.gpu();
    let finish = |out: Tensor, fused: bool| match bias {
        Some(bias) if !fused => out.add(bias),
        _ => Ok(out),
    };
    if gpu.gemm_reads_transposed(dtype) {
        let fused = match bias {
            Some(t) if is_dense(t, buffer(t)?) => Some(buffer(t)?),
            _ => None,
        };
        let strided = gemm_plan(a, b);
        let out = match strided {
            Some(shape) => gpu.gemm_bias_dev(buffer(a)?, buffer(b)?, shape, fused)?,
            None => {
                let (a_dense, b_dense) = (dense(a)?, dense(b)?);
                let entries = if folded { 1 } else { batch };
                let shape = Gemm::dense(entries, [rows, n, k], false, false);
                gpu.gemm_bias_dev(buffer(&a_dense)?, buffer(&b_dense)?, shape, fused)?
            }
        };
        return finish(wrap(out, &dims)?, fused.is_some());
    }
    let (a_dense, b_dense) = (dense(a)?, dense(b)?);
    let (ba, bb) = (buffer(&a_dense)?, buffer(&b_dense)?);
    let out = match (folded, dtype) {
        (true, DType::F32) => gpu.matmul_dev(ba, bb, rows, n, k)?,
        (true, _) => gpu.matmul_bf16_dev(ba, bb, rows, n, k)?,
        (false, DType::F32) => gpu.matmul_batched_dev(ba, bb, batch, m, n, k)?,
        (false, _) => gpu.matmul_batched_bf16_dev(ba, bb, batch, m, n, k)?,
    };
    finish(wrap(out, &dims)?, false)
}

/// Adjacent axes merged where every stride list walks them contiguously; unit axes drop.
fn merge_axes(dims: &[usize], strides: &[&[isize]]) -> (Vec<usize>, Vec<Vec<isize>>) {
    let mut merged: Vec<usize> = Vec::new();
    let mut steps: Vec<Vec<isize>> = vec![Vec::new(); strides.len()];
    for (d, &extent) in dims.iter().enumerate() {
        if extent == 1 {
            continue;
        }
        let joins = !merged.is_empty()
            && strides
                .iter()
                .zip(&steps)
                .all(|(list, step)| step.last().copied() == list[d].checked_mul(extent as isize));
        if joins {
            if let Some(last) = merged.last_mut() {
                *last *= extent;
            }
            for (list, step) in strides.iter().zip(&mut steps) {
                if let Some(last) = step.last_mut() {
                    *last = list[d];
                }
            }
        } else {
            merged.push(extent);
            for (list, step) in strides.iter().zip(&mut steps) {
                step.push(list[d]);
            }
        }
    }
    (merged, steps)
}

/// `(transposed, ld)` for a `[rows, cols]` matrix with the given strides, when one axis is
/// unit stride.
fn orient(rows: usize, cols: usize, row: isize, col: isize) -> Option<(bool, usize)> {
    let (row, col) = (usize::try_from(row).ok()?, usize::try_from(col).ok()?);
    if cols == 1 || col == 1 {
        Some((false, if rows == 1 { cols } else { row }))
    } else if rows == 1 || row == 1 {
        Some((true, if cols == 1 { rows } else { col }))
    } else {
        None
    }
}

/// Describe `a @ b` for the strided gemm kernel without copying either operand, or `None`
/// when their layouts need a copy first.
fn gemm_plan(a: &Tensor, b: &Tensor) -> Option<Gemm> {
    let (ra, rb) = (a.rank(), b.rank());
    let (m, k) = (a.dims()[ra - 2], a.dims()[ra - 1]);
    let n = b.dims()[rb - 1];
    let (sa, sb) = (a.layout.strides(), b.layout.strides());
    let (mut a_row, a_col) = (sa[ra - 2], sa[ra - 1]);
    let (b_row, b_col) = (sb[rb - 2], sb[rb - 1]);
    let lead = &a.dims()[..ra - 2];
    let a_lead = &sa[..ra - 2];
    let b_lead: Vec<isize> = if rb == 2 {
        vec![0; ra - 2]
    } else {
        sb[..rb - 2].to_vec()
    };
    let mut rows = m;
    let mut batch_dims: Vec<usize> = lead.to_vec();
    if rb == 2 && !lead.is_empty() {
        let mut dims = lead.to_vec();
        dims.push(m);
        let mut steps = a_lead.to_vec();
        steps.push(a_row);
        let (merged, merged_steps) = merge_axes(&dims, &[&steps]);
        if merged.len() <= 1 {
            rows = lead.iter().product::<usize>() * m;
            a_row = merged_steps[0].last().copied().unwrap_or(a_row);
            batch_dims.clear();
        }
    }
    let (merged, steps) = merge_axes(&batch_dims, &[a_lead, &b_lead]);
    if merged.len() > 2 || (rows != m && !merged.is_empty()) {
        return None;
    }
    let mut batch = [1usize; 2];
    let mut a_strides = [0usize; 2];
    let mut b_strides = [0usize; 2];
    for (i, &extent) in merged.iter().enumerate() {
        batch[i] = extent;
        a_strides[i] = usize::try_from(steps[0][i]).ok()?;
        b_strides[i] = usize::try_from(steps[1][i]).ok()?;
    }
    let (a_transposed, a_ld) = orient(rows, k, a_row, a_col)?;
    let (b_transposed, b_ld) = orient(k, n, b_row, b_col)?;
    Some(Gemm {
        batch,
        m: rows,
        n,
        k,
        a: GemmOperand {
            offset: a.layout.offset(),
            batch_strides: a_strides,
            ld: a_ld,
            transposed: a_transposed,
        },
        b: GemmOperand {
            offset: b.layout.offset(),
            batch_strides: b_strides,
            ld: b_ld,
            transposed: b_transposed,
        },
    })
}

pub(super) fn gather(src: &Tensor, axis: usize, index: &Tensor) -> TensorResult<Tensor> {
    float_dtype("gather", src.dtype)?;
    let mut strides = src.layout.strides().to_vec();
    let step = take(&mut strides[axis]);
    let base = Layout::from_parts(src.shape().clone(), strides, src.layout.offset())?;
    let (oi, os) = (operand(index, &index.layout)?, operand(src, &base)?);
    let out = oi
        .buf
        .gpu()
        .gather_dev(index.dims(), oi.clone(), os, step, src.dims()[axis])?;
    wrap(out, index.dims())
}

pub(super) fn scatter_add(
    values: &Tensor,
    axis: usize,
    index: &Tensor,
    dims: &[usize],
) -> TensorResult<Tensor> {
    float_dtype("scatter_add", values.dtype)?;
    let wide = values.to_dtype(DType::F32)?;
    let out_layout = Layout::contiguous(Shape::try_from(dims)?)?;
    let mut strides = out_layout.strides().to_vec();
    let step = take(&mut strides[axis]);
    let base = Layout::from_parts(Shape::try_from(dims)?, strides, 0)?;
    let oi = operand(index, &index.layout)?;
    let gpu = oi.buf.gpu();
    let out = wrap(gpu.zeros_dev(base.numel())?, dims)?;
    let (ov, oo) = (operand(&wide, &wide.layout)?, operand(&out, &base)?);
    gpu.scatter_add_dev(index.dims(), oi.clone(), ov, oo, step, dims[axis])?;
    out.to_dtype(values.dtype)
}

pub(super) fn scatter_slice(
    values: &Tensor,
    dims: &[usize],
    target: &Layout,
) -> TensorResult<Tensor> {
    float_dtype("scatter_slice", values.dtype)?;
    let ov = operand(values, &values.layout)?;
    let gpu = ov.buf.gpu();
    let numel = dims.iter().product();
    let out = wrap(gpu.fill_dev(numel, 0.0, values.dtype)?, dims)?;
    gpu.copy_into_dev(values.dims(), ov.clone(), operand(&out, target)?)?;
    Ok(out)
}

pub(super) fn scatter_slices(
    parts: &[Tensor],
    dims: &[usize],
    targets: &[Layout],
) -> TensorResult<Tensor> {
    let dtype = parts[0].dtype;
    float_dtype("scatter_slices", dtype)?;
    let first = operand(&parts[0], &parts[0].layout)?;
    let gpu = first.buf.gpu();
    let out = wrap(gpu.fill_dev(dims.iter().product(), 0.0, dtype)?, dims)?;
    for (part, target) in parts.iter().zip(targets) {
        gpu.copy_into_dev(
            part.dims(),
            operand(part, &part.layout)?,
            operand(&out, target)?,
        )?;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use std::fmt::Debug;

    use numina::Element;
    use numina::cpu::{BinaryOp, CompareOp, UnaryOp};
    use numina::{Layout, Shape};

    use super::*;
    use crate::device::Device;

    fn gpu() -> Option<Device> {
        match Device::default_gpu() {
            Ok(device) => Some(device),
            Err(error) => {
                println!("skipping tensor gpu test: {error}");
                None
            }
        }
    }

    fn data(n: usize, seed: u64) -> Vec<f32> {
        let mut state = seed;
        (0..n)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((state >> 40) as f32 / (1u64 << 24) as f32) * 4.0 - 2.0
            })
            .collect()
    }

    fn close(gpu: &Tensor, cpu: &Tensor, tol: f32) {
        assert_eq!(gpu.dims(), cpu.dims());
        let g = gpu.to_dtype(DType::F32).unwrap().to_vec::<f32>().unwrap();
        let c = cpu.to_dtype(DType::F32).unwrap().to_vec::<f32>().unwrap();
        for (i, (x, y)) in g.iter().zip(&c).enumerate() {
            let both_nan = x.is_nan() && y.is_nan();
            assert!(
                x == y || both_nan || (x - y).abs() <= tol * (1.0 + y.abs()),
                "element {i}: gpu {x} cpu {y}"
            );
        }
    }

    fn pair(values: &[f32], dims: &[usize], device: &Device) -> (Tensor, Tensor) {
        (
            Tensor::from_slice(values, dims, &Device::cpu()).unwrap(),
            Tensor::from_slice(values, dims, device).unwrap(),
        )
    }

    #[test]
    fn elementwise_matches_cpu() {
        let Some(dev) = gpu() else { return };
        let (ca, ga) = pair(&data(24, 1), &[4, 6], &dev);
        let (cb, gb) = pair(&data(24, 2), &[4, 6], &dev);
        close(&ga.add(&gb).unwrap(), &ca.add(&cb).unwrap(), 1e-6);
        close(&ga.sub(&gb).unwrap(), &ca.sub(&cb).unwrap(), 1e-6);
        close(&ga.mul(&gb).unwrap(), &ca.mul(&cb).unwrap(), 1e-6);
        close(&ga.div(&gb).unwrap(), &ca.div(&cb).unwrap(), 1e-4);
        close(&ga.neg().unwrap(), &ca.neg().unwrap(), 0.0);
        close(
            &ga.mul_scalar(0.5).unwrap(),
            &ca.mul_scalar(0.5).unwrap(),
            1e-6,
        );
        close(
            &ga.div_scalar(4.0).unwrap(),
            &ca.div_scalar(4.0).unwrap(),
            1e-6,
        );
        close(&ga.gelu().unwrap(), &ca.gelu().unwrap(), 1e-4);
        close(&ga.softmax(1).unwrap(), &ca.softmax(1).unwrap(), 1e-5);
        let (cbias, gbias) = pair(&data(6, 3), &[6], &dev);
        close(&ga.add(&gbias).unwrap(), &ca.add(&cbias).unwrap(), 1e-6);
    }

    #[test]
    fn matmul_matches_cpu() {
        let Some(dev) = gpu() else { return };
        let (ca, ga) = pair(&data(2 * 5 * 7, 4), &[2, 5, 7], &dev);
        let (cb, gb) = pair(&data(2 * 7 * 3, 5), &[2, 7, 3], &dev);
        close(&ga.matmul(&gb).unwrap(), &ca.matmul(&cb).unwrap(), 1e-4);
        let (cw, gw) = pair(&data(7 * 3, 6), &[7, 3], &dev);
        close(&ga.matmul(&gw).unwrap(), &ca.matmul(&cw).unwrap(), 1e-4);
        let (cm, gm) = pair(&data(35, 7), &[5, 7], &dev);
        close(&gm.matmul(&gw).unwrap(), &cm.matmul(&cw).unwrap(), 1e-4);
    }

    #[test]
    fn transposed_operands_use_transpose_kernel() {
        let Some(dev) = gpu() else { return };
        let (ca, ga) = pair(&data(5 * 7, 8), &[5, 7], &dev);
        let (cw, gw) = pair(&data(3 * 7, 9), &[3, 7], &dev);
        let gt = gw.transpose(0, 1).unwrap();
        assert!(!gt.is_contiguous());
        close(
            &gt.contiguous().unwrap(),
            &cw.transpose(0, 1).unwrap().contiguous().unwrap(),
            0.0,
        );
        close(
            &ga.matmul(&gt).unwrap(),
            &ca.matmul(&cw.transpose(0, 1).unwrap()).unwrap(),
            1e-4,
        );
        let cols = ga.narrow(1, 2, 3).unwrap();
        close(
            &cols.contiguous().unwrap(),
            &ca.narrow(1, 2, 3).unwrap().contiguous().unwrap(),
            0.0,
        );
        let rows = ga.narrow(0, 1, 2).unwrap();
        close(
            &rows.neg().unwrap(),
            &ca.narrow(0, 1, 2).unwrap().neg().unwrap(),
            0.0,
        );
    }

    #[test]
    fn transposed_gemm_reads_match_cpu() {
        let Some(dev) = gpu() else { return };
        for dtype in [DType::F32, DType::BF16] {
            for (batch, m, n, k) in [
                (1usize, 37usize, 29usize, 41usize),
                (3, 70, 65, 33),
                (2, 5, 3, 1),
                (24, 130, 130, 45),
                (24, 130, 129, 48),
            ] {
                let (a_dims, b_dims) = (vec![batch, m, k], vec![batch, k, n]);
                let (a_store, b_store) = (vec![batch, k, m], vec![batch, n, k]);
                for ta in [false, true] {
                    for tb in [false, true] {
                        let ad = if ta { &a_store } else { &a_dims };
                        let bd = if tb { &b_store } else { &b_dims };
                        let (ca, ga) = float_pair(&data(ad.iter().product(), 70), ad, dtype, &dev);
                        let (cb, gb) = float_pair(&data(bd.iter().product(), 71), bd, dtype, &dev);
                        let view = |t: &Tensor, flip: bool| {
                            if flip {
                                t.transpose(1, 2).unwrap()
                            } else {
                                t.clone()
                            }
                        };
                        let want = view(&ca, ta).matmul(&view(&cb, tb)).unwrap();
                        let got = view(&ga, ta).matmul(&view(&gb, tb)).unwrap();
                        close(&got, &want, tol(dtype, 1e-4) * 5.0);
                    }
                }
            }
        }
        let (cw, gw) = float_pair(&data(12 * 7, 72), &[12, 7], DType::BF16, &dev);
        let (cx, gx) = float_pair(&data(2 * 9 * 7, 73), &[2, 9, 7], DType::BF16, &dev);
        close(
            &gx.matmul(&gw.transpose(0, 1).unwrap()).unwrap(),
            &cx.matmul(&cw.transpose(0, 1).unwrap()).unwrap(),
            5e-2,
        );
    }

    #[test]
    fn full_and_zeros_are_filled_on_device() {
        let Some(dev) = gpu() else { return };
        let cpu = Device::cpu();
        for dtype in [DType::F32, DType::BF16] {
            for dims in [&[3usize, 5][..], &[1], &[0, 4]] {
                let want = Tensor::full(dims, -1.25, dtype, &cpu).unwrap();
                let got = Tensor::full(dims, -1.25, dtype, &dev).unwrap();
                assert_eq!(got.device(), dev);
                close(&got, &want, 0.0);
                close(
                    &Tensor::zeros(dims, dtype, &dev).unwrap(),
                    &Tensor::zeros(dims, dtype, &cpu).unwrap(),
                    0.0,
                );
            }
        }
        let ids = Tensor::ones(&[4], DType::I32, &dev).unwrap();
        assert_eq!(ids.to_vec::<i32>().unwrap(), [1, 1, 1, 1]);
    }

    #[test]
    fn strided_gemm_reads_views_without_copies() {
        let Some(dev) = gpu() else { return };
        for dtype in [DType::F32, DType::BF16] {
            let (b, t, h, d) = (3usize, 37usize, 2usize, 16usize);
            let (cq, gq) = float_pair(&data(b * t * 3 * h * d, 80), &[b, t, 3, h, d], dtype, &dev);
            let heads = |x: &Tensor, i: usize| {
                x.permute(&[2, 0, 3, 1, 4])
                    .unwrap()
                    .narrow(0, i, 1)
                    .unwrap()
                    .squeeze(0)
                    .unwrap()
            };
            let tol = tol(dtype, 1e-4) * 5.0;
            for (qi, ki) in [(0usize, 1usize), (1, 2)] {
                let scores = |x: &Tensor| {
                    heads(x, qi)
                        .matmul(&heads(x, ki).transpose(2, 3).unwrap())
                        .unwrap()
                };
                close(&scores(&gq), &scores(&cq), tol);
            }
            let (cw, gw) = float_pair(&data(h * d * 40, 81), &[40, h * d], dtype, &dev);
            let cols = |x: &Tensor| {
                x.reshape(&[b, t, 3 * h * d])
                    .unwrap()
                    .narrow(2, h * d, h * d)
                    .unwrap()
            };
            close(
                &cols(&gq).matmul(&gw.transpose(0, 1).unwrap()).unwrap(),
                &cols(&cq).matmul(&cw.transpose(0, 1).unwrap()).unwrap(),
                tol,
            );
            let weights = |x: &Tensor| {
                x.reshape(&[b * t, 3 * h * d])
                    .unwrap()
                    .narrow(0, 5, 20)
                    .unwrap()
            };
            close(
                &weights(&gq)
                    .transpose(0, 1)
                    .unwrap()
                    .matmul(&weights(&gq))
                    .unwrap(),
                &weights(&cq)
                    .transpose(0, 1)
                    .unwrap()
                    .matmul(&weights(&cq))
                    .unwrap(),
                tol * 4.0,
            );
        }
    }

    #[test]
    fn bf16_casts_and_matmul_match_cpu() {
        let Some(dev) = gpu() else { return };
        let (ca, ga) = pair(&data(4 * 8, 10), &[4, 8], &dev);
        let (cb, gb) = pair(&data(8 * 4, 11), &[8, 4], &dev);
        let ga16 = ga.to_dtype(DType::BF16).unwrap();
        assert_eq!(ga16.dtype(), DType::BF16);
        assert_eq!(
            ga16.to_vec::<numina::BFloat16>().unwrap(),
            ca.to_dtype(DType::BF16)
                .unwrap()
                .to_vec::<numina::BFloat16>()
                .unwrap()
        );
        let out = ga16.matmul(&gb.to_dtype(DType::BF16).unwrap());
        match out {
            Ok(out) => close(&out, &ca.matmul(&cb).unwrap(), 5e-2),
            Err(TensorError::Device(_)) => println!("skipping bf16 matmul: backend lacks kernel"),
            Err(error) => panic!("{error}"),
        }
    }

    fn view_layouts(dims: &[usize; 3]) -> Vec<Layout> {
        let [a, b, c] = *dims;
        let base = Layout::contiguous(Shape::try_from(&dims[..]).unwrap()).unwrap();
        let (sa, sb) = ((b * c) as isize, c as isize);
        let part = |shape: &[usize], strides: &[isize], offset: usize| {
            Layout::from_parts(Shape::try_from(shape).unwrap(), strides.to_vec(), offset).unwrap()
        };
        vec![
            base.clone(),
            base.permute(&[2, 0, 1]).unwrap(),
            base.transpose(0, 1).unwrap(),
            base.slice(1, 1, b, 2).unwrap(),
            base.slice(2, 1, c, 1).unwrap().transpose(0, 2).unwrap(),
            part(&[a, b, c], &[-sa, -sb, -1], a * b * c - 1),
            part(&[a, b, c], &[sa, -sb, 1], (b - 1) * c),
            part(&[a, b, c], &[0, sb, 0], 0),
            part(&[b, c], &[0, 1], c),
            part(&[2, 2], &[-1, 2], 3),
            part(&[], &[], 3),
        ]
    }

    fn assert_same<T: Element + PartialEq + Debug>(gpu: &Tensor, cpu: &Tensor) {
        assert_eq!(gpu.dims(), cpu.dims());
        assert_eq!(gpu.to_vec::<T>().unwrap(), cpu.to_vec::<T>().unwrap());
    }

    #[test]
    fn strided_copy_matches_cpu_for_every_view() {
        let Some(dev) = gpu() else { return };
        for dims in [[4usize, 5, 6], [3, 1, 7], [2, 3, 1]] {
            let n: usize = dims.iter().product();
            let floats = data(n, 20);
            let (cf, gf) = pair(&floats, &dims, &dev);
            let ints: Vec<i64> = (0..n as i64).map(|i| i * 7 - 40).collect();
            let ci = Tensor::from_slice(&ints, &dims, &Device::cpu()).unwrap();
            let gi = ci.to(&dev).unwrap();
            let flags: Vec<bool> = (0..n).map(|i| i % 3 == 0).collect();
            let cb = Tensor::from_slice(&flags, &dims, &Device::cpu()).unwrap();
            let gb = cb.to(&dev).unwrap();
            for layout in view_layouts(&dims) {
                let (view_c, view_g) = (cf.view_of(layout.clone()), gf.view_of(layout.clone()));
                let out = view_g.contiguous().unwrap();
                assert!(out.is_contiguous());
                assert_same::<f32>(&out, &view_c);
                let bf = view_g.to_dtype(DType::BF16).unwrap();
                let bf_g = gf.to_dtype(DType::BF16).unwrap().view_of(layout.clone());
                assert_same::<numina::BFloat16>(
                    &bf_g.contiguous().unwrap(),
                    &view_c.to_dtype(DType::BF16).unwrap(),
                );
                assert_eq!(bf.dims(), view_c.dims());
                assert_same::<i64>(
                    &gi.view_of(layout.clone()).contiguous().unwrap(),
                    &ci.view_of(layout.clone()),
                );
                assert_same::<bool>(
                    &gb.view_of(layout.clone()).contiguous().unwrap(),
                    &cb.view_of(layout),
                );
            }
        }
        let (_, g) = pair(&data(12, 21), &[3, 4], &dev);
        let empty = g.narrow(0, 1, 0).unwrap();
        assert_eq!(empty.contiguous().unwrap().numel(), 0);
        let wild = g.view_of(
            Layout::from_parts(Shape::try_from([4usize, 4]).unwrap(), vec![1, 4], 5).unwrap(),
        );
        assert!(wild.contiguous().is_err());
    }

    fn float_pair(values: &[f32], dims: &[usize], dtype: DType, dev: &Device) -> (Tensor, Tensor) {
        let (c, g) = pair(values, dims, dev);
        (c.to_dtype(dtype).unwrap(), g.to_dtype(dtype).unwrap())
    }

    fn tol(dtype: DType, f32_tol: f32) -> f32 {
        if dtype == DType::BF16 { 1e-2 } else { f32_tol }
    }

    const BINARY_OPS: [BinaryOp; 7] = [
        BinaryOp::Add,
        BinaryOp::Sub,
        BinaryOp::Mul,
        BinaryOp::Div,
        BinaryOp::Maximum,
        BinaryOp::Minimum,
        BinaryOp::Pow,
    ];

    fn positive(values: &[f32]) -> Vec<f32> {
        values.iter().map(|v| v.abs() + 0.25).collect()
    }

    #[test]
    fn broadcast_binary_matches_cpu() {
        let Some(dev) = gpu() else { return };
        let cases: [(&[usize], &[usize]); 8] = [
            (&[4, 6], &[4, 6]),
            (&[4, 6], &[6]),
            (&[4, 1], &[1, 6]),
            (&[2, 3, 4], &[3, 1]),
            (&[5], &[1]),
            (&[1], &[3, 4]),
            (&[2, 1, 3, 1, 2], &[4, 1, 1, 2]),
            (&[0, 3], &[3]),
        ];
        for dtype in [DType::F32, DType::BF16] {
            for (i, (da, db)) in cases.iter().enumerate() {
                let (na, nb) = (da.iter().product(), db.iter().product());
                for op in BINARY_OPS {
                    let (va, vb) = (data(na, 30 + i as u64), data(nb, 50 + i as u64));
                    let (va, vb) = if op == BinaryOp::Pow {
                        (positive(&va), vb)
                    } else {
                        (va, vb)
                    };
                    let (ca, ga) = float_pair(&va, da, dtype, &dev);
                    let (cb, gb) = float_pair(&vb, db, dtype, &dev);
                    let gpu_out = ga.binary(op, &gb).unwrap();
                    assert_eq!(gpu_out.dtype(), dtype);
                    close(&gpu_out, &ca.binary(op, &cb).unwrap(), tol(dtype, 1e-5));
                }
            }
        }
        let dims = [4usize, 5, 6];
        let (ca, ga) = pair(&data(120, 60), &dims, &dev);
        let (cb, gb) = pair(&data(30, 61), &[5, 6], &dev);
        for layout in view_layouts(&dims) {
            let (va, vga) = (ca.view_of(layout.clone()), ga.view_of(layout));
            let rhs = |t: &Tensor| match t.rank() {
                0 | 1 => t.clone(),
                _ => t.narrow(1, 0, 1).unwrap(),
            };
            let (rc, rg) = (
                rhs(&va.contiguous().unwrap())
                    .broadcast_to(va.dims())
                    .unwrap(),
                rhs(&vga.contiguous().unwrap())
                    .broadcast_to(vga.dims())
                    .unwrap(),
            );
            for op in [BinaryOp::Add, BinaryOp::Maximum, BinaryOp::Mul] {
                close(
                    &vga.binary(op, &rg).unwrap(),
                    &va.binary(op, &rc).unwrap(),
                    1e-6,
                );
            }
        }
        let wide = cb.broadcast_to(&[3, 5, 6]).unwrap();
        let wide_g = gb.broadcast_to(&[3, 5, 6]).unwrap();
        close(&wide_g.add(&gb).unwrap(), &wide.add(&cb).unwrap(), 1e-6);
        let nan = Tensor::from_slice(&[f32::NAN, 1.0], &[2], &Device::cpu()).unwrap();
        let ones = Tensor::from_slice(&[1.0f32, 2.0], &[2], &Device::cpu()).unwrap();
        for op in [BinaryOp::Maximum, BinaryOp::Minimum] {
            close(
                &nan.to(&dev)
                    .unwrap()
                    .binary(op, &ones.to(&dev).unwrap())
                    .unwrap(),
                &nan.binary(op, &ones).unwrap(),
                0.0,
            );
        }
    }

    #[test]
    fn scalar_and_unary_match_cpu() {
        let Some(dev) = gpu() else { return };
        let dims = [4usize, 5, 6];
        for dtype in [DType::F32, DType::BF16] {
            let values = data(120, 70);
            let (cs, gs) = float_pair(&values, &dims, dtype, &dev);
            let (cp, gp) = float_pair(&positive(&values), &dims, dtype, &dev);
            for layout in view_layouts(&dims) {
                let view = |t: &Tensor| t.view_of(layout.clone());
                let (cv, gv) = (view(&cs), view(&gs));
                let (cpv, gpv) = (view(&cp), view(&gp));
                for op in BINARY_OPS {
                    let (c, g) = if op == BinaryOp::Pow {
                        (&cpv, &gpv)
                    } else {
                        (&cv, &gv)
                    };
                    close(
                        &g.binary_scalar(op, 1.5).unwrap(),
                        &c.binary_scalar(op, 1.5).unwrap(),
                        tol(dtype, 1e-5),
                    );
                }
                for op in [
                    UnaryOp::Neg,
                    UnaryOp::Abs,
                    UnaryOp::Exp,
                    UnaryOp::Tanh,
                    UnaryOp::Sigmoid,
                    UnaryOp::Relu,
                    UnaryOp::Gelu,
                    UnaryOp::Silu,
                    UnaryOp::Sin,
                    UnaryOp::Cos,
                ] {
                    close(
                        &gv.unary(op).unwrap(),
                        &cv.unary(op).unwrap(),
                        tol(dtype, 1e-5),
                    );
                }
                for op in [UnaryOp::Log, UnaryOp::Sqrt] {
                    close(
                        &gpv.unary(op).unwrap(),
                        &cpv.unary(op).unwrap(),
                        tol(dtype, 1e-5),
                    );
                }
            }
        }
        let empty = Tensor::from_slice(&Vec::<f32>::new(), &[0, 3], &dev).unwrap();
        assert_eq!(empty.exp().unwrap().dims(), [0, 3]);
        assert_eq!(empty.add_scalar(1.0).unwrap().numel(), 0);
    }

    #[test]
    fn compare_and_where_match_cpu() {
        let Some(dev) = gpu() else { return };
        let ops = [
            CompareOp::Eq,
            CompareOp::Ne,
            CompareOp::Lt,
            CompareOp::Le,
            CompareOp::Gt,
            CompareOp::Ge,
        ];
        let coarse = |n: usize, seed: u64| -> Vec<f32> {
            let mut v: Vec<f32> = data(n, seed).iter().map(|x| x.round()).collect();
            if let Some(first) = v.first_mut() {
                *first = f32::NAN;
            }
            v
        };
        let cases: [(&[usize], &[usize]); 5] = [
            (&[4, 6], &[4, 6]),
            (&[4, 6], &[6]),
            (&[4, 1], &[1, 6]),
            (&[2, 3, 4], &[3, 1]),
            (&[0, 3], &[3]),
        ];
        for dtype in [DType::F32, DType::BF16] {
            for (i, (da, db)) in cases.iter().enumerate() {
                let (na, nb) = (da.iter().product(), db.iter().product());
                let (ca, ga) = float_pair(&coarse(na, 80 + i as u64), da, dtype, &dev);
                let (cb, gb) = float_pair(&coarse(nb, 90 + i as u64), db, dtype, &dev);
                for op in ops {
                    let out = ga.compare(op, &gb).unwrap();
                    assert_eq!(out.dtype(), DType::Bool);
                    assert_same::<bool>(&out, &ca.compare(op, &cb).unwrap());
                }
                let (cx, gx) = float_pair(&data(na, 100), da, dtype, &dev);
                let (cy, gy) = float_pair(&data(nb, 101), db, dtype, &dev);
                let cmask = ca.compare(CompareOp::Gt, &cb).unwrap();
                let gmask = ga.compare(CompareOp::Gt, &gb).unwrap();
                let (cm, gm) = (cx.add(&cy).unwrap(), gx.add(&gy).unwrap());
                let (ct, gt) = (
                    cm.broadcast_to(cmask.dims()).unwrap(),
                    gm.broadcast_to(gmask.dims()).unwrap(),
                );
                assert_same::<bool>(&gmask, &cmask);
                let picked = gmask.where_(&gt, &gx).unwrap();
                close(&picked, &cmask.where_(&ct, &cx).unwrap(), tol(dtype, 1e-6));
            }
        }
        let dims = [4usize, 5, 6];
        let (ca, ga) = pair(&data(120, 110), &dims, &dev);
        let (cb, gb) = pair(&data(120, 111), &dims, &dev);
        for layout in view_layouts(&dims) {
            let (va, vga) = (ca.view_of(layout.clone()), ga.view_of(layout.clone()));
            let (vb, vgb) = (cb.view_of(layout.clone()), gb.view_of(layout));
            let (cm, gm) = (va.lt(&vb).unwrap(), vga.lt(&vgb).unwrap());
            assert_same::<bool>(&gm, &cm);
            close(
                &gm.where_(&vga, &vgb).unwrap(),
                &cm.where_(&va, &vb).unwrap(),
                0.0,
            );
        }
        let flipped = ga.view_of(
            Layout::from_parts(
                Shape::try_from([4usize, 5, 6]).unwrap(),
                vec![-30, -6, -1],
                119,
            )
            .unwrap(),
        );
        let mask = flipped.gt(&gb).unwrap().transpose(0, 2).unwrap();
        assert_same::<bool>(&mask.contiguous().unwrap(), &mask);
        let ints = Tensor::from_slice(&[1i32, 2], &[2], &dev).unwrap();
        assert!(matches!(
            ints.eq(&ints),
            Err(TensorError::UnsupportedOnDevice { op: "compare", .. })
        ));
        assert!(matches!(
            ga.where_(&ga, &ga),
            Err(TensorError::DTypeMismatch { .. })
        ));
    }

    #[test]
    fn axis_reductions_match_cpu() {
        let Some(dev) = gpu() else { return };
        let cases: [(&[usize], &[&[usize]]); 8] = [
            (
                &[4, 5, 6],
                &[&[2], &[0], &[1], &[0, 2], &[0, 1, 2], &[], &[2, 0]],
            ),
            (&[3, 1, 2], &[&[1], &[0, 1], &[2]]),
            (&[3, 5000], &[&[1], &[0]]),
            (&[70000], &[&[0]]),
            (&[100, 40], &[&[1], &[0, 1]]),
            (&[1000, 37], &[&[0]]),
            (&[2, 3, 700], &[&[2], &[1, 2], &[0, 2]]),
            (&[], &[&[]]),
        ];
        for dtype in [DType::F32, DType::BF16] {
            for (dims, axes_list) in cases {
                let n: usize = dims.iter().product();
                let (c, g) = float_pair(&data(n, 120), dims, dtype, &dev);
                for axes in axes_list.iter() {
                    for keepdim in [false, true] {
                        let t = tol(dtype, 1e-4) * if n > 1000 { 10.0 } else { 1.0 };
                        close(
                            &g.sum(axes, keepdim).unwrap(),
                            &c.sum(axes, keepdim).unwrap(),
                            t,
                        );
                        close(
                            &g.mean(axes, keepdim).unwrap(),
                            &c.mean(axes, keepdim).unwrap(),
                            t,
                        );
                        close(
                            &g.max(axes, keepdim).unwrap(),
                            &c.max(axes, keepdim).unwrap(),
                            0.0,
                        );
                        close(
                            &g.min(axes, keepdim).unwrap(),
                            &c.min(axes, keepdim).unwrap(),
                            0.0,
                        );
                    }
                }
            }
        }
        let dims = [4usize, 5, 6];
        let (c, g) = pair(&data(120, 121), &dims, &dev);
        for layout in view_layouts(&dims) {
            let (vc, vg) = (c.view_of(layout.clone()), g.view_of(layout));
            let last = vc.rank().saturating_sub(1);
            for axes in [&[0usize][..], &[last], &[0, last]] {
                if vc.rank() == 0 || axes.iter().any(|&a| a >= vc.rank()) {
                    continue;
                }
                close(
                    &vg.sum(axes, false).unwrap(),
                    &vc.sum(axes, false).unwrap(),
                    1e-4,
                );
                close(
                    &vg.max(axes, true).unwrap(),
                    &vc.max(axes, true).unwrap(),
                    0.0,
                );
            }
        }
        let (c, g) = pair(&[1.0, f32::NAN, 3.0, 2.0, 5.0, 4.0], &[2, 3], &dev);
        for op in [Tensor::max, Tensor::min] {
            close(
                &op(&g, &[1], false).unwrap(),
                &op(&c, &[1], false).unwrap(),
                0.0,
            );
            close(
                &op(&g, &[0], false).unwrap(),
                &op(&c, &[0], false).unwrap(),
                0.0,
            );
        }
        let empty = Tensor::from_slice(&Vec::<f32>::new(), &[3, 0], &dev).unwrap();
        let empty_c = Tensor::from_slice(&Vec::<f32>::new(), &[3, 0], &Device::cpu()).unwrap();
        close(
            &empty.sum(&[1], false).unwrap(),
            &empty_c.sum(&[1], false).unwrap(),
            0.0,
        );
        close(
            &empty.mean(&[1], false).unwrap(),
            &empty_c.mean(&[1], false).unwrap(),
            0.0,
        );
        assert!(empty.max(&[1], false).is_err() && empty.argmax(1, false).is_err());
        assert_eq!(empty.sum(&[0], false).unwrap().dims(), [0]);
        assert!(matches!(
            g.sum(&[2], false),
            Err(TensorError::Numina(NuminaError::AxisOutOfRange { .. }))
        ));
        assert!(matches!(
            g.sum(&[1, 1], false),
            Err(TensorError::Numina(NuminaError::DuplicateAxis { .. }))
        ));
    }

    #[test]
    fn arg_reductions_match_cpu() {
        let Some(dev) = gpu() else { return };
        let cases: [&[usize]; 5] = [&[4, 5, 6], &[3, 700], &[1, 70000], &[9, 1], &[5]];
        for dtype in [DType::F32, DType::BF16] {
            for dims in cases {
                let n: usize = dims.iter().product();
                let mut values: Vec<f32> = data(n, 130).iter().map(|v| (v * 2.0).round()).collect();
                if n > 8 {
                    values[n / 2] = f32::NAN;
                    values[n / 2 + 1] = f32::NAN;
                    values[3] = 9.0;
                    values[4] = 9.0;
                }
                let (c, g) = float_pair(&values, dims, dtype, &dev);
                for axis in 0..dims.len() {
                    for keepdim in [false, true] {
                        let got = g.argmax(axis, keepdim).unwrap();
                        assert_eq!(got.dtype(), DType::I64);
                        assert_same::<i64>(&got, &c.argmax(axis, keepdim).unwrap());
                        assert_same::<i64>(
                            &g.argmin(axis, keepdim).unwrap(),
                            &c.argmin(axis, keepdim).unwrap(),
                        );
                    }
                }
                let clean: Vec<f32> = values
                    .iter()
                    .map(|v| if v.is_nan() { 1.0 } else { *v })
                    .collect();
                let (c, g) = float_pair(&clean, dims, dtype, &dev);
                assert_same::<i64>(&g.argmax(0, false).unwrap(), &c.argmax(0, false).unwrap());
                assert_same::<i64>(&g.argmin(0, false).unwrap(), &c.argmin(0, false).unwrap());
            }
        }
        let dims = [4usize, 5, 6];
        let (c, g) = pair(&data(120, 131), &dims, &dev);
        for layout in view_layouts(&dims) {
            let (vc, vg) = (c.view_of(layout.clone()), g.view_of(layout));
            if vc.rank() == 0 {
                continue;
            }
            assert_same::<i64>(&vg.argmax(0, false).unwrap(), &vc.argmax(0, false).unwrap());
            let last = vc.rank() - 1;
            assert_same::<i64>(
                &vg.argmin(last, true).unwrap(),
                &vc.argmin(last, true).unwrap(),
            );
        }
    }

    #[test]
    fn softmax_over_any_axis_matches_cpu() {
        let Some(dev) = gpu() else { return };
        let cases: [&[usize]; 5] = [&[4, 5, 6], &[3, 1, 2], &[2, 5000], &[300, 3], &[7]];
        for dtype in [DType::F32, DType::BF16] {
            for dims in cases {
                let n: usize = dims.iter().product();
                let values: Vec<f32> = data(n, 140).iter().map(|v| v * 6.0).collect();
                let (c, g) = float_pair(&values, dims, dtype, &dev);
                for axis in 0..dims.len() {
                    let t = tol(dtype, 1e-5);
                    close(&g.softmax(axis).unwrap(), &c.softmax(axis).unwrap(), t);
                    close(
                        &g.log_softmax(axis).unwrap(),
                        &c.log_softmax(axis).unwrap(),
                        t,
                    );
                }
            }
        }
        let dims = [4usize, 5, 6];
        let (c, g) = pair(&data(120, 141), &dims, &dev);
        for layout in view_layouts(&dims) {
            let (vc, vg) = (c.view_of(layout.clone()), g.view_of(layout));
            for axis in 0..vc.rank() {
                let out = vg.softmax(axis).unwrap();
                assert!(out.is_contiguous());
                close(&out, &vc.softmax(axis).unwrap(), 1e-5);
                close(
                    &vg.log_softmax(axis).unwrap(),
                    &vc.log_softmax(axis).unwrap(),
                    1e-5,
                );
            }
        }
        let (c, g) = pair(&[1000.0, 1001.0, 1002.0, f32::NAN, 1.0, 2.0], &[2, 3], &dev);
        close(&g.softmax(1).unwrap(), &c.softmax(1).unwrap(), 1e-5);
        close(&g.log_softmax(1).unwrap(), &c.log_softmax(1).unwrap(), 1e-5);
        let empty = Tensor::from_slice(&Vec::<f32>::new(), &[0, 3], &dev).unwrap();
        assert_eq!(empty.softmax(1).unwrap().dims(), [0, 3]);
        assert!(matches!(
            g.softmax(2),
            Err(TensorError::Numina(NuminaError::AxisOutOfRange { .. }))
        ));
    }

    #[test]
    fn missing_kernels_and_mixed_devices_are_typed_errors() {
        let Some(dev) = gpu() else { return };
        let (ca, ga) = pair(&data(6, 12), &[2, 3], &dev);
        assert!(matches!(
            Tensor::from_slice(&[1i32, 2], &[2], &dev)
                .unwrap()
                .sum(&[0], false),
            Err(TensorError::UnsupportedOnDevice {
                op: "sum",
                dtype: DType::I32
            })
        ));
        let ints = Tensor::from_slice(&[1i32, 2, 3, 4, 5, 6], &[2, 3], &dev).unwrap();
        assert!(matches!(
            ints.maximum(&ints),
            Err(TensorError::UnsupportedOnDevice { op: "maximum", .. })
        ));
        assert!(matches!(
            ga.add(&ca),
            Err(TensorError::DeviceMismatch { .. })
        ));
        let back = ga.to(&Device::cpu()).unwrap();
        assert_eq!(back.to_vec::<f32>().unwrap(), ca.to_vec::<f32>().unwrap());
        let doubles = Tensor::from_slice(&[1.0f64, 2.0], &[2], &dev);
        assert!(doubles.is_err());
    }

    #[test]
    fn gather_matches_cpu() {
        let Some(dev) = gpu() else { return };
        let (ct, gt) = pair(&data(5 * 7, 10), &[5, 7], &dev);
        let idx: Vec<i32> = (0..5 * 3).map(|i| i * 5 % 7).collect();
        let ci = Tensor::from_slice(&idx, &[5, 3], &Device::cpu()).unwrap();
        let gi = Tensor::from_slice(&idx, &[5, 3], &dev).unwrap();
        close(
            &gt.gather(1, &gi).unwrap(),
            &ct.gather(1, &ci).unwrap(),
            0.0,
        );
        let rows: Vec<i32> = (0..2 * 7).map(|i| i * 3 % 5).collect();
        let cr = Tensor::from_slice(&rows, &[2, 7], &Device::cpu()).unwrap();
        let gr = Tensor::from_slice(&rows, &[2, 7], &dev).unwrap();
        close(
            &gt.gather(0, &gr).unwrap(),
            &ct.gather(0, &cr).unwrap(),
            0.0,
        );
        let view = gt.transpose(0, 1).unwrap();
        let cview = ct.transpose(0, 1).unwrap();
        close(
            &view.gather(1, &gr.transpose(0, 1).unwrap()).unwrap(),
            &cview.gather(1, &cr.transpose(0, 1).unwrap()).unwrap(),
            0.0,
        );
        let bf = gt.to_dtype(DType::BF16).unwrap();
        let cbf = bf.gather(1, &gi).unwrap().to_dtype(DType::F32).unwrap();
        let expect = gt.gather(1, &gi).unwrap().to_dtype(DType::BF16).unwrap();
        close(&cbf, &expect.to_dtype(DType::F32).unwrap(), 0.0);
        let stray = Tensor::from_slice(&[9i32, -1], &[1, 2], &dev).unwrap();
        let zero = gt.gather(1, &stray).unwrap();
        assert_eq!(zero.to_vec::<f32>().unwrap(), [0.0, 0.0]);
    }

    #[test]
    fn scatter_add_matches_cpu() {
        let Some(dev) = gpu() else { return };
        let (cv, gv) = pair(&data(6 * 5, 11), &[6, 5], &dev);
        let idx: Vec<i32> = (0..6 * 5).map(|i| i * 7 % 4).collect();
        let ci = Tensor::from_slice(&idx, &[6, 5], &Device::cpu()).unwrap();
        let gi = Tensor::from_slice(&idx, &[6, 5], &dev).unwrap();
        close(
            &gv.scatter_add(0, &gi, &[4, 5]).unwrap(),
            &cv.scatter_add(0, &ci, &[4, 5]).unwrap(),
            1e-5,
        );
        close(
            &gv.scatter_add(1, &gi, &[6, 4]).unwrap(),
            &cv.scatter_add(1, &ci, &[6, 4]).unwrap(),
            1e-5,
        );
        let view = gv.transpose(0, 1).unwrap();
        let cview = cv.transpose(0, 1).unwrap();
        let gt = gi.transpose(0, 1).unwrap();
        let ct = ci.transpose(0, 1).unwrap();
        close(
            &view.scatter_add(0, &gt, &[4, 6]).unwrap(),
            &cview.scatter_add(0, &ct, &[4, 6]).unwrap(),
            1e-5,
        );
        let bf = gv.to_dtype(DType::BF16).unwrap();
        let wide = bf.to_dtype(DType::F32).unwrap();
        let sum = bf.scatter_add(0, &gi, &[4, 5]).unwrap();
        assert_eq!(sum.dtype(), DType::BF16);
        close(
            &sum.to_dtype(DType::F32).unwrap(),
            &wide.scatter_add(0, &gi, &[4, 5]).unwrap(),
            1e-2,
        );
    }

    #[test]
    fn scatter_slices_match_cpu() {
        let Some(dev) = gpu() else { return };
        let (cv, gv) = pair(&data(2 * 3 * 4, 13), &[2, 3, 4], &dev);
        for dtype in [DType::F32, DType::BF16] {
            let join = |t: &Tensor| {
                let t = t.to_dtype(dtype).unwrap();
                let parts = [
                    t.narrow(1, 0, 1).unwrap(),
                    t.narrow(1, 1, 2).unwrap(),
                    t.narrow(1, 0, 2).unwrap(),
                ];
                let wide = [parts[0].clone(), parts[1].clone()];
                let disjoint =
                    Tensor::scatter_slices(&wide, &[2, 4, 4], 1, &[(0, 1), (2, 4)]).unwrap();
                let overlap = Tensor::scatter_slices(
                    &[parts[1].clone(), parts[2].clone()],
                    &[2, 4, 4],
                    1,
                    &[(1, 3), (2, 4)],
                )
                .unwrap();
                (disjoint, overlap)
            };
            let (gd, go) = join(&gv);
            let (cd, co) = join(&cv);
            assert_eq!(gd.dtype(), dtype);
            close(&gd, &cd, 0.0);
            close(&go, &co, if dtype == DType::F32 { 0.0 } else { 1e-2 });
        }
    }

    #[test]
    fn scatter_slice_matches_cpu() {
        let Some(dev) = gpu() else { return };
        let (cv, gv) = pair(&data(2 * 3 * 4, 12), &[2, 3, 4], &dev);
        close(
            &gv.slice(2, 1, 4, 2)
                .unwrap()
                .scatter_slice(&[2, 3, 4], 2, 1, 4, 2)
                .unwrap(),
            &cv.slice(2, 1, 4, 2)
                .unwrap()
                .scatter_slice(&[2, 3, 4], 2, 1, 4, 2)
                .unwrap(),
            0.0,
        );
        let part = gv.narrow(1, 1, 2).unwrap();
        let cpart = cv.narrow(1, 1, 2).unwrap();
        close(
            &part.scatter_slice(&[2, 5, 4], 1, 3, 5, 1).unwrap(),
            &cpart.scatter_slice(&[2, 5, 4], 1, 3, 5, 1).unwrap(),
            0.0,
        );
        let bf = part
            .to_dtype(DType::BF16)
            .unwrap()
            .scatter_slice(&[2, 5, 4], 1, 0, 2, 1)
            .unwrap();
        assert_eq!(bf.dtype(), DType::BF16);
        close(
            &bf.to_dtype(DType::F32).unwrap(),
            &cpart.scatter_slice(&[2, 5, 4], 1, 0, 2, 1).unwrap(),
            1e-2,
        );
    }
}
