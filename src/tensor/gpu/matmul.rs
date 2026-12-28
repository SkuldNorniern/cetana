use numina::DType;

use super::{buffer, dense, unsupported, wrap};
use crate::kernels::{Gemm, GemmBias, GemmEpilogue, GemmOperand};
use crate::tensor::{Tensor, TensorError, TensorResult};
use crate::trace::Epilogue;

pub(in crate::tensor) fn matmul(a: &Tensor, b: &Tensor) -> TensorResult<Tensor> {
    matmul_bias(a, b, None)
}

/// `a @ b` plus `bias` per column, added in the gemm epilogue when the kernel reads the
/// operands directly.
pub(in crate::tensor) fn matmul_bias(
    a: &Tensor,
    b: &Tensor,
    bias: Option<&Tensor>,
) -> TensorResult<Tensor> {
    let dtype = a.dtype;
    let (ra, rb) = (a.rank(), b.rank());
    if !matches!(dtype, DType::F32 | DType::BF16 | DType::F16 | DType::F64)
        || ra < 2
        || rb < 2
        || a.numel() * b.numel() == 0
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
    let fused = match bias {
        Some(t) => match t.layout.strides() {
            [s] if *s >= 0 && t.dims() == [n] => Some(GemmBias {
                buf: buffer(t)?,
                offset: t.layout.offset(),
                stride: *s as usize,
            }),
            _ => None,
        },
        None => None,
    };
    let out = match gemm_plan(a, b) {
        Some(shape) => gpu.gemm_bias_dev(buffer(a)?, buffer(b)?, shape, fused)?,
        None => {
            let (a_dense, b_dense) = (dense(a)?, dense(b)?);
            let entries = if folded { 1 } else { batch };
            let shape = Gemm::dense(entries, [rows, n, k], false, false);
            gpu.gemm_bias_dev(buffer(&a_dense)?, buffer(&b_dense)?, shape, fused)?
        }
    };
    finish(wrap(out, &dims)?, fused.is_some())
}

/// `a @ b` plus `bias` with `epilogue` applied, in the gemm's own store when the kernel
/// allows it, otherwise as separate operations.
pub(in crate::tensor) fn matmul_epilogue(
    a: &Tensor,
    b: &Tensor,
    bias: Option<&Tensor>,
    epilogue: Epilogue,
    x: Option<&Tensor>,
) -> TensorResult<Vec<Tensor>> {
    if let Some(out) = fused_epilogue(a, b, bias, epilogue, x)? {
        return Ok(out);
    }
    epilogue.evaluate(matmul_bias(a, b, bias)?, x)
}

fn fused_epilogue(
    a: &Tensor,
    b: &Tensor,
    bias: Option<&Tensor>,
    epilogue: Epilogue,
    x: Option<&Tensor>,
) -> TensorResult<Option<Vec<Tensor>>> {
    let (ra, rb) = (a.rank(), b.rank());
    let bf16 = |t: &Tensor| t.dtype == DType::BF16 && t.on_gpu();
    if ra < 2 || rb < 2 || !bf16(a) || !bf16(b) || bias.is_some_and(|t| !bf16(t)) {
        return Ok(None);
    }
    let (m, k, n) = (a.dims()[ra - 2], a.dims()[ra - 1], b.dims()[rb - 1]);
    if k != b.dims()[rb - 2] || (rb != 2 && a.dims()[..ra - 2] != b.dims()[..rb - 2]) {
        return Ok(None);
    }
    let mut dims = a.dims()[..ra - 2].to_vec();
    dims.extend([m, n]);
    a.same_device(b)?;
    if let Some(t) = bias {
        a.same_device(t)?;
    }
    let Some(shape) = gemm_plan(a, b) else {
        return Ok(None);
    };
    let bias = match bias {
        None => None,
        Some(t) => match t.layout.strides() {
            [s] if *s >= 0 && t.dims() == [n] => Some(GemmBias {
                buf: buffer(t)?,
                offset: t.layout.offset(),
                stride: *s as usize,
            }),
            _ => return Ok(None),
        },
    };
    let operand = match x {
        None => None,
        Some(x) if bf16(x) && x.dims() == dims && x.is_contiguous() => {
            a.same_device(x)?;
            Some((buffer(x)?, x.layout.offset()))
        }
        Some(_) => return Ok(None),
    };
    let fused = GemmEpilogue {
        kind: epilogue,
        operand,
    };
    let gpu = buffer(a)?.gpu();
    let Some((out, kept)) = gpu.gemm_epilogue_dev(buffer(a)?, buffer(b)?, shape, bias, fused)?
    else {
        return Ok(None);
    };
    let out = wrap(out, &dims)?;
    Ok(Some(match kept {
        Some(kept) => vec![wrap(kept, &dims)?, out],
        None => vec![out],
    }))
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

#[cfg(test)]
mod tests {

    use super::*;

    use crate::tensor::TensorError;
    use crate::tensor::gpu::support::{close, data, float_pair, gpu, pair, tol};
    use numina::DType;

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
    fn matmul_bias_reads_a_strided_bias_view() {
        let Some(dev) = gpu() else { return };
        for dtype in [DType::F32, DType::BF16] {
            let (ca, ga) = float_pair(&data(70 * 40, 1), &[70, 40], dtype, &dev);
            let (cw, gw) = float_pair(&data(40 * 33, 2), &[40, 33], dtype, &dev);
            let (cs, gs) = float_pair(&data(3 * 33 + 5, 3), &[3 * 33 + 5], dtype, &dev);
            let pick = |t: &Tensor| t.narrow(5, 99, 0).unwrap().reshape(&[33, 3]).unwrap();
            let (cb, gb) = (pick(&cs), pick(&gs));
            let (cb, gb) = (
                cb.narrow(1, 1, 1).unwrap().squeeze(1).unwrap(),
                gb.narrow(1, 1, 1).unwrap().squeeze(1).unwrap(),
            );
            let got = ga.matmul_bias(&gw, &gb).unwrap();
            let dense = ga.matmul_bias(&gw, &gb.copy().unwrap()).unwrap();
            close(&got, &dense, 0.0);
            if dtype == DType::F32 {
                close(&got, &ca.matmul(&cw).unwrap().add(&cb).unwrap(), 1e-3);
            }
        }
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
        let cols = ga.narrow(2, 3, 1).unwrap();
        close(
            &cols.contiguous().unwrap(),
            &ca.narrow(2, 3, 1).unwrap().contiguous().unwrap(),
            0.0,
        );
        let rows = ga.narrow(1, 2, 0).unwrap();
        close(
            &rows.neg().unwrap(),
            &ca.narrow(1, 2, 0).unwrap().neg().unwrap(),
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
    fn strided_gemm_reads_views_without_copies() {
        let Some(dev) = gpu() else { return };
        for dtype in [DType::F32, DType::BF16] {
            let (b, t, h, d) = (3usize, 37usize, 2usize, 16usize);
            let (cq, gq) = float_pair(&data(b * t * 3 * h * d, 80), &[b, t, 3, h, d], dtype, &dev);
            let heads = |x: &Tensor, i: usize| {
                x.permute(&[2, 0, 3, 1, 4])
                    .unwrap()
                    .narrow(i, 1, 0)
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
                    .narrow(h * d, h * d, 2)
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
                    .narrow(5, 20, 0)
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
}
