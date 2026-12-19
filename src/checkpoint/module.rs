use std::collections::BTreeMap;
use std::path::Path;

use super::error::{CheckpointError, CheckpointResult};
use super::read::load;
use super::write::save;
use crate::device::Device;
use crate::nn::Module;

/// Save the parameters of `module` by their dotted names.
pub fn save_module(
    path: impl AsRef<Path>,
    module: &(impl Module + ?Sized),
    metadata: Option<&BTreeMap<String, String>>,
) -> CheckpointResult<()> {
    save(path, &module.state_dict(), metadata)
}

/// Load parameters into `module`. Every parameter must be present with matching shape and
/// dtype and the file may hold nothing else; the module is untouched on error. Tensors are
/// staged on `device` and then moved to each parameter's device. Returns the file metadata.
pub fn load_module(
    path: impl AsRef<Path>,
    module: &(impl Module + ?Sized),
    device: &Device,
) -> CheckpointResult<BTreeMap<String, String>> {
    let (tensors, metadata) = load(path, device)?;
    let parameters = module.parameters();
    for (name, var) in &parameters {
        let tensor = tensors
            .get(name)
            .ok_or_else(|| CheckpointError::MissingTensor { name: name.clone() })?;
        if tensor.dims() != var.dims().as_slice() {
            return Err(CheckpointError::ShapeMismatch {
                name: name.clone(),
                expected: var.dims(),
                got: tensor.dims().to_vec(),
            });
        }
        if tensor.dtype() != var.dtype() {
            return Err(CheckpointError::DTypeMismatch {
                name: name.clone(),
                expected: var.dtype(),
                got: tensor.dtype(),
            });
        }
    }
    if let Some(name) = tensors
        .keys()
        .find(|name| !parameters.iter().any(|(own, _)| own == *name))
    {
        return Err(CheckpointError::UnexpectedTensor { name: name.clone() });
    }
    module.load_state_dict(&tensors)?;
    Ok(metadata)
}

#[cfg(test)]
mod tests {
    use std::fs;

    use numina::DType;

    use super::super::temp_path;
    use super::*;
    use crate::autodiff::Var;
    use crate::nn::{Activation, Linear, Sequential, gpu_device};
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
}
