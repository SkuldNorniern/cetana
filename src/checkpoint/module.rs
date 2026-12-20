use std::collections::BTreeMap;
use std::path::Path;

use super::error::{CheckpointError, CheckpointResult};
use super::read::load;
use super::write::save;
use crate::device::Device;
use crate::nn::Module;
use crate::tensor::Tensor;

/// Save the parameters and buffers of `module` by their dotted names.
pub fn save_module(
    path: impl AsRef<Path>,
    module: &(impl Module + ?Sized),
    metadata: Option<&BTreeMap<String, String>>,
) -> CheckpointResult<()> {
    save(path, &module.state_dict(), metadata)
}

/// Load parameters and buffers into `module`. Every entry must be present with matching shape and
/// dtype and the file may hold nothing else; the module is untouched on error. Tensors are
/// staged on `device` and then moved to each parameter's device. Returns the file metadata.
pub fn load_module(
    path: impl AsRef<Path>,
    module: &(impl Module + ?Sized),
    device: &Device,
) -> CheckpointResult<BTreeMap<String, String>> {
    let (tensors, metadata) = load(path, device)?;
    check_module_state(&tensors, module)?;
    module.load_state_dict(&tensors)?;
    Ok(metadata)
}

/// Fail unless `tensors` holds exactly the state of `module`, with matching shapes and dtypes.
pub(super) fn check_module_state(
    tensors: &BTreeMap<String, Tensor>,
    module: &(impl Module + ?Sized),
) -> CheckpointResult<()> {
    let expected = module.state_dict();
    for (name, want) in &expected {
        let tensor = tensors
            .get(name)
            .ok_or_else(|| CheckpointError::MissingTensor { name: name.clone() })?;
        if tensor.dims() != want.dims() {
            return Err(CheckpointError::ShapeMismatch {
                name: name.clone(),
                expected: want.dims().to_vec(),
                got: tensor.dims().to_vec(),
            });
        }
        if tensor.dtype() != want.dtype() {
            return Err(CheckpointError::DTypeMismatch {
                name: name.clone(),
                expected: want.dtype(),
                got: tensor.dtype(),
            });
        }
    }
    if let Some(name) = tensors.keys().find(|name| !expected.contains_key(*name)) {
        return Err(CheckpointError::UnexpectedTensor { name: name.clone() });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::fs;

    use numina::DType;

    use super::super::temp_path;
    use super::*;
    use crate::autodiff::Var;
    use crate::nn::{Activation, BatchNorm2d, Linear, Sequential, gpu_device};
    use crate::tensor::Tensor;

    fn net(seed: u64, hidden: usize, device: &Device) -> Sequential {
        let cpu = Device::cpu();
        let mut net = Sequential::new()
            .push(Linear::new(3, hidden, true, seed, DType::F32, &cpu).unwrap())
            .push(Activation::Tanh)
            .push(Linear::new(hidden, 2, true, seed + 1, DType::F32, &cpu).unwrap());
        net.to(device).unwrap();
        net
    }

    fn run(net: &Sequential, device: &Device) -> Vec<f32> {
        let x = Tensor::from_vec(vec![0.5f32, -1.0, 2.0, 1.0, 0.0, -0.5], &[2, 3], device).unwrap();
        net.forward(&Var::new(x)).unwrap().value().to_vec().unwrap()
    }

    fn check_restores(device: &Device, label: &str) {
        let path = temp_path(label);
        let source = net(1, 4, device);
        let metadata = BTreeMap::from([("step".to_owned(), "7".to_owned())]);
        save_module(&path, &source, Some(&metadata)).unwrap();
        let target = net(50, 4, device);
        assert_ne!(run(&source, device), run(&target, device));
        let got = load_module(&path, &target, &Device::cpu()).unwrap();
        assert_eq!(got, metadata);
        assert_eq!(run(&source, device), run(&target, device));
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn module_save_and_load_restores_outputs() {
        check_restores(&Device::cpu(), "module-cpu");
        if let Some(gpu) = gpu_device() {
            check_restores(&gpu, "module-gpu");
        }
    }

    #[test]
    fn load_is_strict_and_leaves_module_untouched() {
        let cpu = Device::cpu();
        let path = temp_path("module-strict");
        save_module(&path, &net(1, 4, &cpu), None).unwrap();

        let wider = net(9, 5, &cpu);
        let before = run(&wider, &cpu);
        assert!(matches!(
            load_module(&path, &wider, &cpu),
            Err(CheckpointError::ShapeMismatch { .. })
        ));
        assert_eq!(run(&wider, &cpu), before);

        let small = Sequential::new().push(Linear::new(3, 4, true, 2, DType::F32, &cpu).unwrap());
        assert!(matches!(
            load_module(&path, &small, &cpu),
            Err(CheckpointError::UnexpectedTensor { .. })
        ));

        let deeper = net(3, 4, &cpu).push(Linear::new(2, 2, true, 4, DType::F32, &cpu).unwrap());
        assert!(matches!(
            load_module(&path, &deeper, &cpu),
            Err(CheckpointError::MissingTensor { .. })
        ));

        let half = Sequential::new().push(Linear::new(3, 4, true, 2, DType::F64, &cpu).unwrap());
        save_module(&path, &half, None).unwrap();
        let single = Sequential::new().push(Linear::new(3, 4, true, 2, DType::F32, &cpu).unwrap());
        assert!(matches!(
            load_module(&path, &single, &cpu),
            Err(CheckpointError::DTypeMismatch { .. })
        ));
        let _ = fs::remove_file(&path);
    }

    fn norm_net(device: &Device) -> Sequential {
        let cpu = Device::cpu();
        let mut net =
            Sequential::new().push(BatchNorm2d::new(2, 1e-5, 0.1, DType::F32, &cpu).unwrap());
        net.to(device).unwrap();
        net
    }

    fn norm_run(net: &Sequential, device: &Device) -> Vec<f32> {
        let data: Vec<f32> = (0..36).map(|i| ((i * 5) % 11) as f32 - 3.0).collect();
        let x = Tensor::from_vec(data, &[2, 2, 3, 3], device).unwrap();
        let y = net.forward(&Var::new(x)).unwrap().value();
        y.to(&Device::cpu()).unwrap().to_vec().unwrap()
    }

    fn check_running_stats(device: &Device, label: &str) {
        let path = temp_path(label);
        let mut source = norm_net(device);
        for step in 0..3 {
            let data: Vec<f32> = (0..36)
                .map(|i| ((i * 7) % 13) as f32 + step as f32)
                .collect();
            let x = Tensor::from_vec(data, &[2, 2, 3, 3], device).unwrap();
            source.forward(&Var::new(x)).unwrap();
        }
        source.train(false);
        save_module(&path, &source, None).unwrap();

        let mut target = norm_net(device);
        target.train(false);
        assert_ne!(norm_run(&source, device), norm_run(&target, device));
        load_module(&path, &target, &Device::cpu()).unwrap();
        assert_eq!(norm_run(&source, device), norm_run(&target, device));

        let plain = Sequential::new();
        assert!(matches!(
            load_module(&path, &plain, &Device::cpu()),
            Err(CheckpointError::UnexpectedTensor { .. })
        ));
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn running_statistics_survive_save_and_load() {
        check_running_stats(&Device::cpu(), "norm-cpu");
        if let Some(gpu) = gpu_device() {
            check_running_stats(&gpu, "norm-gpu");
        }
    }
}
