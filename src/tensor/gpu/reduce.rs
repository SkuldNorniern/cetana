use numina::NuminaError;

use super::{buffer, float_dtype, wide_dtype, wrap};
use crate::kernels::ReduceKind;
use crate::tensor::{ScanOp, Tensor, TensorResult};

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

pub(in crate::tensor) fn reduce(
    kind: ReduceKind,
    t: &Tensor,
    axes: &[usize],
    keepdim: bool,
) -> TensorResult<Tensor> {
    let name = reduce_name(kind);
    wide_dtype(name, t.dtype)?;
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

pub(in crate::tensor) fn arg_reduce(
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

pub(in crate::tensor) fn scan(kind: ScanOp, moved: &Tensor) -> TensorResult<Tensor> {
    float_dtype(kind.name(), moved.dtype)?;
    let moved = moved.contiguous()?;
    let n = moved.dims().last().copied().unwrap_or(1);
    let rows = moved.numel().checked_div(n).unwrap_or(0);
    let base = if moved.numel() == 0 {
        0
    } else {
        moved.layout.offset()
    };
    let buf = buffer(&moved)?;
    wrap(
        buf.gpu().scan_rows_dev(kind, buf, base, rows, n, true)?,
        moved.dims(),
    )
}

pub(in crate::tensor) fn prod(t: &Tensor, axes: &[usize], keepdim: bool) -> TensorResult<Tensor> {
    float_dtype("prod", t.dtype)?;
    let view = rows_view(t, axes, keepdim)?;
    let buf = buffer(&view.moved)?;
    let out =
        buf.gpu()
            .scan_rows_dev(ScanOp::Prod, buf, row_base(&view), view.rows, view.n, false)?;
    wrap(out, &view.dims)
}

pub(in crate::tensor) fn sort(moved: &Tensor, descending: bool) -> TensorResult<(Tensor, Tensor)> {
    float_dtype("sort", moved.dtype)?;
    let moved = moved.contiguous()?;
    let n = moved.dims().last().copied().unwrap_or(1);
    let rows = moved.numel().checked_div(n).unwrap_or(0);
    let base = if moved.numel() == 0 {
        0
    } else {
        moved.layout.offset()
    };
    let buf = buffer(&moved)?;
    let (values, index) = buf.gpu().sort_rows_dev(buf, base, rows, n, descending)?;
    Ok((wrap(values, moved.dims())?, wrap(index, moved.dims())?))
}

pub(in crate::tensor) fn softmax(a: &Tensor, axis: usize, log: bool) -> TensorResult<Tensor> {
    let name = if log { "log_softmax" } else { "softmax" };
    wide_dtype(name, a.dtype)?;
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

#[cfg(test)]
mod tests {

    use super::*;
    use crate::device::Device;
    use crate::tensor::TensorError;
    use crate::tensor::gpu::support::{
        assert_same, close, data, float_pair, gpu, pair, tol, view_layouts,
    };
    use numina::{DType, NuminaError};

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
}
