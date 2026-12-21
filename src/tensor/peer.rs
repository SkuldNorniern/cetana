use std::sync::Arc;

use super::dense::Tensor;
use super::error::TensorResult;
use super::gpu::{buffer, dense, wrap};
use crate::device::{Device, DeviceBuffer};
use crate::trace::forbid_read;

impl Tensor {
    /// Copy to `device`. Between two GPUs the copy never builds a host tensor: it uses the
    /// direct peer link when there is one and otherwise moves the bytes through reused host
    /// slots in pipelined chunks. Other pairs use [`to`](Tensor::to).
    pub fn to_peer(&self, device: &Device) -> TensorResult<Tensor> {
        let (Device::Gpu(dst), Device::Gpu(from)) = (device, self.device()) else {
            return self.to(device);
        };
        if Arc::ptr_eq(dst, &from) {
            return Ok(self.clone());
        }
        forbid_read("to_peer", self)?;
        let source = dense(self)?;
        let copied = dst.copy_from_peer(buffer(&source)?)?;
        wrap(copied, self.dims())
    }
}

impl Tensor {
    /// `parts` joined along dimension 0 on `device`, each piece moved by a copy on the
    /// device's copy queue that runs beside launches. Later launches reading the result wait
    /// for the copies on the GPU, so no launch is queued behind them. `None` when the parts or
    /// the backend cannot do that; join them with [`cat0`](Tensor::cat0) then.
    pub fn cat0_by_copies(parts: &[Tensor], device: &Device) -> TensorResult<Option<Tensor>> {
        let Device::Gpu(dst) = device else {
            return Ok(None);
        };
        let Some(first) = parts.first() else {
            return Ok(None);
        };
        let mut dims = first.dims().to_vec();
        if dims.is_empty() {
            return Ok(None);
        }
        let mut dense_parts = Vec::with_capacity(parts.len());
        let mut rows = 0;
        for part in parts {
            if part.dtype() != first.dtype()
                || part.dims()[1..] != first.dims()[1..]
                || !matches!(part.device(), Device::Gpu(_))
            {
                return Ok(None);
            }
            forbid_read("cat0_by_copies", part)?;
            rows += part.dims()[0];
            dense_parts.push(dense(part)?);
        }
        let buffers: Vec<&DeviceBuffer> =
            dense_parts.iter().map(buffer).collect::<Result<_, _>>()?;
        let Some(joined) = dst.concat_copies(&buffers, first.dtype())? else {
            return Ok(None);
        };
        dims[0] = rows;
        wrap(joined, &dims).map(Some)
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
        let on_b = on_a.to_peer(&b).unwrap();
        assert_eq!(on_b.to_vec::<f32>().unwrap(), data);
    }

    #[test]
    fn cat0_by_copies_joins_local_and_peer_parts_in_order() {
        let infos = devices();
        if infos.len() < 2 {
            println!(
                "skipping cat0_by_copies_joins_local_and_peer_parts_in_order: fewer than two adapters"
            );
            return;
        }
        let (Ok(a), Ok(b)) = (Device::gpu(infos[0].ordinal), Device::gpu(infos[1].ordinal)) else {
            return;
        };
        let part = |seed: usize, rows: usize, device: &Device| {
            let data: Vec<f32> = (0..rows * 3).map(|i| (seed * 1000 + i) as f32).collect();
            Tensor::from_vec(data.clone(), &[rows, 3], device).unwrap()
        };
        let parts = [
            part(1, 5, &a),
            part(2, 0, &b),
            part(3, 700_001, &b),
            part(4, 2, &a),
        ];
        let want: Vec<f32> = parts
            .iter()
            .flat_map(|p| p.to_vec::<f32>().unwrap())
            .collect();
        match Tensor::cat0_by_copies(&parts, &a).unwrap() {
            Some(joined) => {
                assert_eq!(joined.dims(), [700_008, 3]);
                assert_eq!(joined.device(), a);
                assert_eq!(joined.to_vec::<f32>().unwrap(), want);
                let doubled = joined.add(&joined).unwrap().to_vec::<f32>().unwrap();
                assert!(doubled.iter().zip(&want).all(|(d, w)| *d == 2.0 * w));
            }
            None => println!("backend has no copy queue"),
        }
    }
}
