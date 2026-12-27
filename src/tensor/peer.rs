use std::sync::Arc;

use super::dense::Tensor;
use super::error::TensorResult;
use super::gpu::{buffer, dense, wrap};
use crate::device::Gpu;

/// Copy of `t`, which lives on another GPU, onto `dst` without building a host tensor.
pub(super) fn copy_from_peer(t: &Tensor, dst: &Arc<Gpu>) -> TensorResult<Tensor> {
    let source = dense(t)?;
    let copied = dst.copy_from_peer(buffer(&source)?)?;
    wrap(copied, t.dims())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::{Device, devices};

    #[test]
    fn peer_copy_keeps_values_across_gpus() {
        let infos = devices();
        if infos.len() < 2 {
            println!("skipping peer_copy_keeps_values_across_gpus: fewer than two adapters");
            return;
        }
        let (Ok(a), Ok(b)) = (Device::gpu(infos[0].ordinal), Device::gpu(infos[1].ordinal)) else {
            return;
        };
        let data: Vec<f32> = (0..1000).map(|i| i as f32 * 0.5).collect();
        let on_a = Tensor::from_vec(data.clone(), &[10, 100], &a).unwrap();
        let on_b = on_a.transpose(0, 1).unwrap().to(&b).unwrap();
        assert_eq!(on_b.device(), b);
        assert_eq!(on_b.dims(), [100, 10]);
        let want = on_a.transpose(0, 1).unwrap().to_vec::<f32>().unwrap();
        assert_eq!(on_b.to_vec::<f32>().unwrap(), want);
    }

    #[test]
    fn peer_copy_spans_several_staging_chunks() {
        let infos = devices();
        if infos.len() < 2 {
            println!("skipping peer_copy_spans_several_staging_chunks: fewer than two adapters");
            return;
        }
        let (Ok(a), Ok(b)) = (Device::gpu(infos[0].ordinal), Device::gpu(infos[1].ordinal)) else {
            return;
        };
        let n = 2_500_001;
        let data: Vec<f32> = (0..n).map(|i| (i % 4099) as f32).collect();
        let on_a = Tensor::from_vec(data.clone(), &[n], &a).unwrap();
        let on_b = on_a.to(&b).unwrap();
        assert_eq!(on_b.to_vec::<f32>().unwrap(), data);
    }
}
