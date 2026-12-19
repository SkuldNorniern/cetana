use numina::{DType, NuminaError};

use super::dense::Tensor;
use super::error::{TensorError, TensorResult};
#[cfg(feature = "gpu")]
use super::kernel::{buffer, dense, wrap};

/// `(rows, n)` of a tensor viewed as rows over its last axis.
fn rows_of(op: &'static str, t: &Tensor) -> TensorResult<(usize, usize)> {
    let n = *t
        .dims()
        .last()
        .ok_or(TensorError::Numina(NuminaError::InvalidOperand { op }))?;
    Ok((t.numel().checked_div(n).unwrap_or(0), n))
}

fn expect_features(op: &'static str, t: &Tensor, n: usize) -> TensorResult<()> {
    if t.dims() == [n] {
        Ok(())
    } else {
        Err(TensorError::Numina(NuminaError::InvalidOperand { op }))
    }
}

fn reciprocal(t: &Tensor) -> TensorResult<Tensor> {
    Tensor::ones(&[1], t.dtype(), &t.device())?.div(t)
}

impl Tensor {
    /// Layer norm over the last axis, scaled by `gamma` and shifted by `beta`, with the
    /// mean and reciprocal standard deviation of each row in `f32` for the backward pass.
    pub fn layer_norm(
        &self,
        gamma: &Tensor,
        beta: &Tensor,
        eps: f64,
    ) -> TensorResult<(Tensor, Tensor, Tensor)> {
        let (rows, n) = rows_of("layer_norm", self)?;
        expect_features("layer_norm", gamma, n)?;
        expect_features("layer_norm", beta, n)?;
        self.same_device(gamma)?;
        self.same_device(beta)?;
        self.same_dtype("layer_norm", gamma)?;
        self.same_dtype("layer_norm", beta)?;
        #[cfg(feature = "gpu")]
        if self.on_gpu() {
            let x = dense(self)?;
            let (gamma, beta) = (dense(gamma)?, dense(beta)?);
            let (xb, gb, bb) = (buffer(&x)?, buffer(&gamma)?, buffer(&beta)?);
            let (y, mean, rstd) = xb.gpu().layer_norm_dev(xb, gb, bb, rows, n, eps as f32)?;
            return Ok((
                wrap(y, self.dims())?,
                wrap(mean, &[rows])?,
                wrap(rstd, &[rows])?,
            ));
        }
        let last = [self.rank() - 1];
        let centered = self.sub(&self.mean(&last, true)?)?;
        let variance = centered.mul(&centered)?.mean(&last, true)?;
        let rstd = reciprocal(&variance.add_scalar(eps)?.sqrt()?)?;
        let y = centered.mul(&rstd)?.mul(gamma)?.add(beta)?;
        let mean = self.mean(&last, false)?.reshape(&[rows])?;
        Ok((
            y,
            mean.to_dtype(DType::F32)?,
            rstd.reshape(&[rows])?.to_dtype(DType::F32)?,
        ))
    }

    /// Gradients of [`layer_norm`](Tensor::layer_norm) with respect to its input, scale
    /// and shift, given the output gradient `dy` and the saved `mean` and `rstd`.
    pub fn layer_norm_backward(
        &self,
        dy: &Tensor,
        gamma: &Tensor,
        mean: &Tensor,
        rstd: &Tensor,
    ) -> TensorResult<(Tensor, Tensor, Tensor)> {
        let (rows, n) = rows_of("layer_norm_backward", self)?;
        expect_features("layer_norm_backward", gamma, n)?;
        if dy.dims() != self.dims() || mean.dims() != [rows] || rstd.dims() != [rows] {
            return Err(TensorError::Numina(NuminaError::InvalidOperand {
                op: "layer_norm_backward",
            }));
        }
        self.same_device(dy)?;
        self.same_device(gamma)?;
        self.same_device(mean)?;
        self.same_device(rstd)?;
        self.same_dtype("layer_norm_backward", dy)?;
        self.same_dtype("layer_norm_backward", gamma)?;
        #[cfg(feature = "gpu")]
        if self.on_gpu() {
            let (x, dy, gamma) = (dense(self)?, dense(dy)?, dense(gamma)?);
            let (mean, rstd) = (dense(mean)?, dense(rstd)?);
            let (xb, db) = (buffer(&x)?, buffer(&dy)?);
            let (dx, dg, dbeta) = xb.gpu().layer_norm_backward_dev(
                db,
                xb,
                buffer(&gamma)?,
                buffer(&mean)?,
                buffer(&rstd)?,
                [rows, n],
            )?;
            return Ok((wrap(dx, self.dims())?, wrap(dg, &[n])?, wrap(dbeta, &[n])?));
        }
        let dtype = self.dtype();
        let (x, dy) = (self.reshape(&[rows, n])?, dy.reshape(&[rows, n])?);
        let mean = mean.to_dtype(dtype)?.reshape(&[rows, 1])?;
        let rstd = rstd.to_dtype(dtype)?.reshape(&[rows, 1])?;
        let xhat = x.sub(&mean)?.mul(&rstd)?;
        let scaled = dy.mul(gamma)?;
        let m1 = scaled.mean(&[1], true)?;
        let m2 = scaled.mul(&xhat)?.mean(&[1], true)?;
        let dx = rstd.mul(&scaled.sub(&m1)?.sub(&xhat.mul(&m2)?)?)?;
        let dgamma = dy.mul(&xhat)?.sum(&[0], false)?;
        let dbeta = dy.sum(&[0], false)?;
        Ok((dx.reshape(self.dims())?, dgamma, dbeta))
    }
}

#[cfg(test)]
#[cfg(feature = "gpu")]
mod tests {
    use super::*;
    use crate::device::Device;

    pub(super) fn gpu() -> Option<Device> {
        Device::default_gpu().ok()
    }

    pub(super) fn data(n: usize, seed: u64) -> Vec<f32> {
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

    pub(super) fn pair(
        values: &[f32],
        dims: &[usize],
        dtype: DType,
        gpu: &Device,
    ) -> (Tensor, Tensor) {
        let cpu = Tensor::from_slice(values, dims, &Device::cpu())
            .unwrap()
            .to_dtype(dtype)
            .unwrap();
        let dev = cpu.to(gpu).unwrap();
        (cpu, dev)
    }

    pub(super) fn close(got: &Tensor, want: &Tensor, tol: f32) {
        assert_eq!(got.dims(), want.dims());
        let g = got.to_dtype(DType::F32).unwrap().to_vec::<f32>().unwrap();
        let w = want.to_dtype(DType::F32).unwrap().to_vec::<f32>().unwrap();
        for (i, (a, b)) in g.iter().zip(&w).enumerate() {
            assert!(
                (a - b).abs() <= tol * (1.0 + b.abs()),
                "element {i}: gpu {a} cpu {b}"
            );
        }
    }

    #[test]
    fn layer_norm_matches_cpu_reference() {
        let Some(dev) = gpu() else { return };
        for (dtype, tol) in [(DType::F32, 1e-4), (DType::BF16, 5e-2)] {
            for dims in [[3usize, 5, 40], [2, 3, 300], [1, 1, 1]] {
                let n = dims[2];
                let total: usize = dims.iter().product();
                let (cx, gx) = pair(&data(total, 1), &dims, dtype, &dev);
                let (cg, gg) = pair(&data(n, 2), &[n], dtype, &dev);
                let (cb, gb) = pair(&data(n, 3), &[n], dtype, &dev);
                let (cd, gd) = pair(&data(total, 4), &dims, dtype, &dev);
                let (cy, cm, cr) = cx.layer_norm(&cg, &cb, 1e-5).unwrap();
                let (gy, gm, gr) = gx.layer_norm(&gg, &gb, 1e-5).unwrap();
                close(&gy, &cy, tol);
                close(&gm, &cm, tol);
                close(&gr, &cr, tol);
                let want = cx.layer_norm_backward(&cd, &cg, &cm, &cr).unwrap();
                let got = gx.layer_norm_backward(&gd, &gg, &gm, &gr).unwrap();
                close(&got.0, &want.0, tol);
                close(&got.1, &want.1, tol * 4.0);
                close(&got.2, &want.2, tol * 4.0);
            }
        }
    }
}
