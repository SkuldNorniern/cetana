use numina::cpu::{BinaryOp, CompareOp, UnaryOp};
use numina::{DType, Shape, broadcast_shapes};

use super::{buffer, dense, float_dtype, operand, unsupported, wide_dtype, wrap};
use crate::kernels::{Operand, has_double_form};
use crate::tensor::{FloatClass, MathOp, Tensor, TensorError, TensorResult};
use crate::trace::Fused;

pub(in crate::tensor) fn fused(kernel: &Fused, inputs: &[&Tensor]) -> TensorResult<Vec<Tensor>> {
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

pub(in crate::tensor) fn binary(op: BinaryOp, a: &Tensor, b: &Tensor) -> TensorResult<Tensor> {
    let name = binary_name(op);
    wide_dtype(name, a.dtype)?;
    let shape = broadcast_shapes(a.shape(), b.shape())?;
    let (la, lb) = (
        a.layout.broadcast_to(&shape)?,
        b.layout.broadcast_to(&shape)?,
    );
    let (oa, ob) = (operand(a, &la)?, operand(b, &lb)?);
    let out = oa.buf.gpu().binary_dev(op, shape.dims(), oa.clone(), ob)?;
    wrap(out, shape.dims())
}

pub(in crate::tensor) fn binary_scalar(op: BinaryOp, a: &Tensor, s: f64) -> TensorResult<Tensor> {
    wide_dtype(binary_name(op), a.dtype)?;
    if a.dtype == DType::F64 && f64::from(s as f32) != s && s.is_finite() {
        let held = buffer(a)?
            .gpu()
            .upload_dev_bytes(DType::F64, &s.to_le_bytes())?;
        let strides = vec![0; a.rank()];
        let operand_b = Operand {
            buf: &held,
            strides: &strides,
            offset: 0,
        };
        let oa = operand(a, &a.layout)?;
        let out = oa
            .buf
            .gpu()
            .binary_dev(op, a.dims(), oa.clone(), operand_b)?;
        return wrap(out, a.dims());
    }
    let oa = operand(a, &a.layout)?;
    let out = oa
        .buf
        .gpu()
        .binary_scalar_dev(op, a.dims(), oa.clone(), s as f32)?;
    wrap(out, a.dims())
}

pub(in crate::tensor) fn compare(op: CompareOp, a: &Tensor, b: &Tensor) -> TensorResult<Tensor> {
    wide_dtype("compare", a.dtype)?;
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

pub(in crate::tensor) fn select(
    mask: &Tensor,
    on_true: &Tensor,
    on_false: &Tensor,
) -> TensorResult<Tensor> {
    wide_dtype("where", on_true.dtype)?;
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

pub(in crate::tensor) fn unary(op: UnaryOp, a: &Tensor) -> TensorResult<Tensor> {
    wide_dtype("unary", a.dtype)?;
    let oa = operand(a, &a.layout)?;
    wrap(oa.buf.gpu().unary_dev(op, a.dims(), oa.clone())?, a.dims())
}

pub(in crate::tensor) fn math(op: MathOp, a: &Tensor) -> TensorResult<Tensor> {
    wide_dtype(op.name(), a.dtype)?;
    if a.dtype == DType::F64 && !has_double_form(op) {
        return Err(unsupported(op.name(), a.dtype));
    }
    let oa = operand(a, &a.layout)?;
    wrap(oa.buf.gpu().math_dev(op, a.dims(), oa.clone())?, a.dims())
}

pub(in crate::tensor) fn classify(class: FloatClass, a: &Tensor) -> TensorResult<Tensor> {
    float_dtype(class.name(), a.dtype)?;
    let oa = operand(a, &a.layout)?;
    wrap(
        oa.buf.gpu().classify_dev(class, a.dims(), oa.clone())?,
        a.dims(),
    )
}

pub(in crate::tensor) fn atan2(y: &Tensor, x: &Tensor) -> TensorResult<Tensor> {
    float_dtype("atan2", y.dtype)?;
    let shape = broadcast_shapes(y.shape(), x.shape())?;
    let (ly, lx) = (
        y.layout.broadcast_to(&shape)?,
        x.layout.broadcast_to(&shape)?,
    );
    let (oy, ox) = (operand(y, &ly)?, operand(x, &lx)?);
    wrap(
        oy.buf.gpu().atan2_dev(shape.dims(), oy.clone(), ox)?,
        shape.dims(),
    )
}

pub(in crate::tensor) fn cast(a: &Tensor, to: DType) -> TensorResult<Tensor> {
    let known = [DType::F32, DType::BF16, DType::F16, DType::F64, DType::I32];
    let index_cast = matches!(
        (a.dtype, to),
        (DType::I64, DType::I32) | (DType::I32, DType::I64)
    );
    if !index_cast && (!known.contains(&a.dtype) || !known.contains(&to)) {
        return Err(unsupported("to_dtype", to));
    }
    let a_dense = dense(a)?;
    let buf = buffer(&a_dense)?;
    wrap(buf.gpu().cast_dev(buf, to)?, a.dims())
}

#[cfg(test)]
mod tests {

    use numina::cpu::{BinaryOp, CompareOp, UnaryOp};
    use numina::{Layout, Shape};

    use super::*;
    use crate::device::Device;
    use crate::tensor::TensorError;
    use crate::tensor::gpu::support::{
        BINARY_OPS, assert_same, close, data, float_pair, gpu, pair, positive, tol, view_layouts,
    };
    use numina::DType;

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
    fn integer_casts_match_cpu() {
        let Some(device) = gpu() else { return };
        let cpu = Device::cpu();
        let ints = Tensor::from_slice(&[-7i32, 0, 3, 1 << 20, 12345], &[5], &cpu).unwrap();
        let floats = Tensor::from_slice(&[-2.75f32, -0.5, 0.0, 3.5, 99.9], &[5], &cpu).unwrap();
        for to in [DType::F32, DType::BF16] {
            let want = ints.to_dtype(to).unwrap().to_dtype(DType::F64).unwrap();
            let got = ints.to(&device).unwrap().to_dtype(to).unwrap();
            let got = got.to(&cpu).unwrap().to_dtype(DType::F64).unwrap();
            assert_eq!(got.to_vec::<f64>().unwrap(), want.to_vec::<f64>().unwrap());
        }
        let want = floats
            .to_dtype(DType::I32)
            .unwrap()
            .to_vec::<i32>()
            .unwrap();
        let got = floats.to(&device).unwrap().to_dtype(DType::I32).unwrap();
        assert_eq!(got.to(&cpu).unwrap().to_vec::<i32>().unwrap(), want);
        let wide = ints.to(&device).unwrap().to_dtype(DType::I64).unwrap();
        assert_eq!(
            wide.to(&cpu).unwrap().to_vec::<i64>().unwrap(),
            [-7i64, 0, 3, 1 << 20, 12345]
        );
        let narrow = wide.to_dtype(DType::I32).unwrap().to(&cpu).unwrap();
        assert_eq!(
            narrow.to_vec::<i32>().unwrap(),
            ints.to_vec::<i32>().unwrap()
        );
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
}
