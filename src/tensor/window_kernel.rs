use numina::DType;

use super::dense::Tensor;
use super::error::TensorResult;
use super::kernel::{buffer, dense, unsupported, wrap};
use super::window::Geom;
use crate::kernels::Window;

pub(super) fn window(geom: &Geom) -> Window {
    Window {
        planes: geom.n * geom.c,
        size: geom.size,
        out: geom.out,
        kernel: geom.kernel,
        stride: geom.stride,
        pad: geom.pad,
        dilation: geom.dilation,
        count_pad: geom.count_pad,
    }
}

pub(super) fn float(op: &'static str, t: &Tensor) -> TensorResult<Tensor> {
    match t.dtype {
        DType::F32 | DType::BF16 => dense(t),
        dtype => Err(unsupported(op, dtype)),
    }
}

pub(super) fn im2col(x: &Tensor, geom: &Geom) -> TensorResult<Tensor> {
    let x = float("im2col", x)?;
    let buf = buffer(&x)?;
    let out = buf.gpu().im2col_dev(buf, &window(geom))?;
    wrap(out, &[geom.n, geom.c * geom.taps(), geom.positions()])
}

pub(super) fn col2im(cols: &Tensor, geom: &Geom) -> TensorResult<Tensor> {
    let cols = float("col2im", cols)?;
    let buf = buffer(&cols)?;
    wrap(
        buf.gpu().col2im_dev(buf, &window(geom))?,
        &geom.input_dims(),
    )
}
