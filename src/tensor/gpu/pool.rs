use super::window::{float, window};
use super::{buffer, dense, wrap};
use crate::tensor::window::Geom;
use crate::tensor::{Tensor, TensorResult};

pub(in crate::tensor) fn max_pool(x: &Tensor, geom: &Geom) -> TensorResult<(Tensor, Tensor)> {
    let x = float("max_pool2d", x)?;
    let buf = buffer(&x)?;
    let (out, arg) = buf.gpu().max_pool_dev(buf, &window(geom))?;
    let dims = geom.output_dims();
    Ok((wrap(out, &dims)?, wrap(arg, &dims)?))
}

pub(in crate::tensor) fn max_pool_backward(
    g: &Tensor,
    indices: &Tensor,
    geom: &Geom,
) -> TensorResult<Tensor> {
    let (g, indices) = (float("max_pool2d_backward", g)?, dense(indices)?);
    let buf = buffer(&g)?;
    let out = buf
        .gpu()
        .max_pool_backward_dev(buf, buffer(&indices)?, &window(geom))?;
    wrap(out, &geom.input_dims())
}

pub(in crate::tensor) fn avg_pool(x: &Tensor, geom: &Geom) -> TensorResult<Tensor> {
    let x = float("avg_pool2d", x)?;
    let buf = buffer(&x)?;
    wrap(
        buf.gpu().avg_pool_dev(buf, &window(geom))?,
        &geom.output_dims(),
    )
}

pub(in crate::tensor) fn avg_pool_backward(g: &Tensor, geom: &Geom) -> TensorResult<Tensor> {
    let g = float("avg_pool2d_backward", g)?;
    let buf = buffer(&g)?;
    let out = buf.gpu().avg_pool_backward_dev(buf, &window(geom))?;
    wrap(out, &geom.input_dims())
}

pub(in crate::tensor) fn adaptive_pool(x: &Tensor, geom: &Geom) -> TensorResult<Tensor> {
    let x = float("adaptive_avg_pool2d", x)?;
    let buf = buffer(&x)?;
    let out = buf.gpu().adaptive_pool_dev(buf, &window(geom))?;
    wrap(out, &geom.output_dims())
}

pub(in crate::tensor) fn adaptive_pool_backward(g: &Tensor, geom: &Geom) -> TensorResult<Tensor> {
    let g = float("adaptive_avg_pool2d_backward", g)?;
    let buf = buffer(&g)?;
    let out = buf.gpu().adaptive_pool_backward_dev(buf, &window(geom))?;
    wrap(out, &geom.input_dims())
}
