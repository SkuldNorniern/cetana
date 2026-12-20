use numina::DType;

use crate::autodiff::check::values;
use crate::device::Device;
use crate::tensor::Tensor;

pub(crate) fn rand(dims: &[usize], seed: u64, device: &Device) -> Tensor {
    let n = dims.iter().product();
    let data: Vec<f32> = values(n, seed, -1.0, 1.0)
        .into_iter()
        .map(|v| v as f32)
        .collect();
    Tensor::from_vec(data, dims, device).unwrap()
}

pub(crate) fn host(t: &Tensor) -> Vec<f32> {
    t.to(&Device::cpu())
        .unwrap()
        .to_dtype(DType::F32)
        .unwrap()
        .to_vec::<f32>()
        .unwrap()
}

pub(crate) fn assert_close(got: &[Tensor], want: &[Tensor], tol: f32) {
    assert_eq!(got.len(), want.len());
    for (g, w) in got.iter().zip(want) {
        assert_eq!(g.dims(), w.dims());
        for (a, b) in host(g).iter().zip(host(w)) {
            assert!((a - b).abs() <= tol * (1.0 + b.abs()), "{a} vs {b}");
        }
    }
}

pub(crate) fn gpu() -> Option<Device> {
    #[cfg(feature = "gpu")]
    match Device::default_gpu() {
        Ok(device) => return Some(device),
        Err(error) => println!("skipping gpu trace test: {error}"),
    }
    None
}

pub(crate) fn host64(t: &Tensor) -> Vec<f64> {
    t.to(&Device::cpu())
        .unwrap()
        .to_dtype(DType::F64)
        .unwrap()
        .to_vec::<f64>()
        .unwrap()
}

/// Like [`assert_close`] compared in `f64`.
pub(crate) fn assert_near(got: &[Tensor], want: &[Tensor], tol: f64) {
    assert_eq!(got.len(), want.len());
    for (k, (g, w)) in got.iter().zip(want).enumerate() {
        assert_eq!(g.dims(), w.dims(), "result {k}");
        for (e, (a, b)) in host64(g).iter().zip(host64(w)).enumerate() {
            assert!(
                (a - b).abs() <= tol * (1.0 + b.abs()),
                "result {k} element {e}: {a} vs {b}"
            );
        }
    }
}
