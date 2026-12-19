use super::dense::Tensor;
use super::error::TensorResult;
use super::kernel::{buffer, dense, wrap};
use crate::device::Device;

impl Tensor {
    /// Copy to `device`. Between two GPUs with a direct link the copy never touches
    /// the host; otherwise it is staged through host memory like [`to`](Tensor::to).
    pub fn to_peer(&self, device: &Device) -> TensorResult<Tensor> {
        let (Device::Gpu(dst), true) = (device, self.device().can_peer(device)) else {
            return self.to(device);
        };
        let source = dense(self)?;
        let copied = dst.copy_from_peer(buffer(&source)?)?;
        wrap(copied, self.dims())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::devices;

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
        let on_b = on_a.transpose(0, 1).unwrap().to_peer(&b).unwrap();
        assert_eq!(on_b.device(), b);
        assert_eq!(on_b.dims(), [100, 10]);
        let want = on_a.transpose(0, 1).unwrap().to_vec::<f32>().unwrap();
        assert_eq!(on_b.to_vec::<f32>().unwrap(), want);
    }
}
