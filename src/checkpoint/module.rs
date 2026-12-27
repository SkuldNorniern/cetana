use std::collections::BTreeMap;
use std::path::Path;

use super::error::{CheckpointError, CheckpointResult};
use super::read::load;
use super::write::save;
use crate::device::Device;
use crate::tensor::Tensor;
use crate::tree::{Tree, from_leaves, leaves, named_leaves, names};

/// Save the leaves of `tree` by their dotted names.
pub fn save_tree(
    path: impl AsRef<Path>,
    tree: &impl Tree,
    metadata: Option<&BTreeMap<String, String>>,
) -> CheckpointResult<()> {
    save(path, &named_leaves(tree), metadata)
}

/// `like` with every leaf read from `path`, and the file metadata. Every leaf must be
/// present with the shape and dtype of `like`'s and the file may hold nothing else.
/// Tensors are staged on `device` and then moved to the device of the leaf they replace.
pub fn load_tree<T: Tree>(
    path: impl AsRef<Path>,
    like: &T,
    device: &Device,
) -> CheckpointResult<(T, BTreeMap<String, String>)> {
    let (tensors, metadata) = load(path, device)?;
    Ok((tree_from(&tensors, like)?, metadata))
}

/// `like` rebuilt from `tensors` by name, failing unless they match exactly.
pub(super) fn tree_from<T: Tree>(
    tensors: &BTreeMap<String, Tensor>,
    like: &T,
) -> CheckpointResult<T> {
    let wanted = names(like);
    let mut found = Vec::with_capacity(wanted.len());
    for (name, want) in wanted.iter().zip(leaves(like)) {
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
        found.push(tensor.to(&want.device())?);
    }
    if let Some(name) = tensors.keys().find(|name| !wanted.contains(*name)) {
        return Err(CheckpointError::UnexpectedTensor { name: name.clone() });
    }
    Ok(from_leaves(like, found)?)
}

#[cfg(test)]
mod tests {
    use std::fs;

    use numina::DType;

    use super::super::temp_path;
    use super::*;
    use crate::nn::{
        Activation, BatchNorm2d, BatchNormConfig, BatchStats, Linear, Module, Sequential,
        gpu_device,
    };

    fn net(seed: u64, hidden: usize, device: &Device) -> Sequential {
        Sequential::new()
            .push(Linear::new(3, hidden, true, seed, DType::F32, device).unwrap())
            .push(Activation::Tanh)
            .push(Linear::new(hidden, 2, true, seed + 1, DType::F32, device).unwrap())
    }

    fn run(net: &Sequential, device: &Device) -> Vec<f32> {
        let x = Tensor::from_vec(vec![0.5f32, -1.0, 2.0, 1.0, 0.0, -0.5], &[2, 3], device).unwrap();
        let y = net.forward(&x).unwrap();
        y.to(&Device::cpu()).unwrap().to_vec().unwrap()
    }

    fn check_restores(device: &Device, label: &str) {
        let path = temp_path(label);
        let source = net(1, 4, device);
        let metadata = BTreeMap::from([("step".to_owned(), "7".to_owned())]);
        save_tree(&path, &source, Some(&metadata)).unwrap();
        let target = net(50, 4, device);
        assert_ne!(run(&source, device), run(&target, device));
        let (target, got) = load_tree(&path, &target, &Device::cpu()).unwrap();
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
    fn load_is_strict() {
        let cpu = Device::cpu();
        let path = temp_path("module-strict");
        save_tree(&path, &net(1, 4, &cpu), None).unwrap();

        let wider = net(9, 5, &cpu);
        assert!(matches!(
            load_tree(&path, &wider, &cpu),
            Err(CheckpointError::ShapeMismatch { .. })
        ));

        let small = Sequential::new().push(Linear::new(3, 4, true, 2, DType::F32, &cpu).unwrap());
        assert!(matches!(
            load_tree(&path, &small, &cpu),
            Err(CheckpointError::UnexpectedTensor { .. })
        ));

        let deeper = net(3, 4, &cpu).push(Linear::new(2, 2, true, 4, DType::F32, &cpu).unwrap());
        assert!(matches!(
            load_tree(&path, &deeper, &cpu),
            Err(CheckpointError::MissingTensor { .. })
        ));

        let half = Sequential::new().push(Linear::new(3, 4, true, 2, DType::F64, &cpu).unwrap());
        save_tree(&path, &half, None).unwrap();
        let single = Sequential::new().push(Linear::new(3, 4, true, 2, DType::F32, &cpu).unwrap());
        assert!(matches!(
            load_tree(&path, &single, &cpu),
            Err(CheckpointError::DTypeMismatch { .. })
        ));
        let _ = fs::remove_file(&path);
    }

    fn check_running_stats(device: &Device, label: &str) {
        let path = temp_path(label);
        let fresh = || {
            (
                BatchNorm2d::new(2, BatchNormConfig::default(), DType::F32, device).unwrap(),
                BatchStats::new(2, DType::F32, device).unwrap(),
            )
        };
        let mut source = fresh();
        for step in 0..3 {
            let data: Vec<f32> = (0..36)
                .map(|i| ((i * 7) % 13) as f32 + step as f32)
                .collect();
            let x = Tensor::from_vec(data, &[2, 2, 3, 3], device).unwrap();
            source.1 = source.0.forward(&x, &source.1, true).unwrap().1;
        }
        save_tree(&path, &source, None).unwrap();
        let data: Vec<f32> = (0..36).map(|i| ((i * 5) % 11) as f32 - 3.0).collect();
        let x = Tensor::from_vec(data, &[2, 2, 3, 3], device).unwrap();
        let eval = |(layer, stats): &(BatchNorm2d, BatchStats)| -> Vec<f32> {
            let y = layer.forward(&x, stats, false).unwrap().0;
            y.to(&Device::cpu()).unwrap().to_vec().unwrap()
        };
        let target = fresh();
        assert_ne!(eval(&source), eval(&target));
        let (target, _) = load_tree(&path, &target, &Device::cpu()).unwrap();
        assert_eq!(eval(&source), eval(&target));
        assert!(matches!(
            load_tree(&path, &Sequential::new(), &Device::cpu()),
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
