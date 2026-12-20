use std::collections::BTreeMap;
use std::ffi::OsString;
use std::path::{Path, PathBuf};

use super::zero::{Result, ZeroError};
use crate::autodiff::Var;
use crate::checkpoint::{CheckpointError, load, save};
use crate::device::Device;
use crate::optim::Optimizer;
use crate::tensor::Tensor;

const VERSION_KEY: &str = "cetana.shard.version";
const VERSION: &str = "1";
const WORLD_KEY: &str = "cetana.shard.world";
const RANK_KEY: &str = "cetana.shard.rank";
const COUNT_KEY: &str = "cetana.shard.count";
const VALUES: &str = "shard/";
const OPTIMIZER: &str = "optimizer/";

/// The file rank `rank` of `world` keeps its slices in.
pub(super) fn shard_path(path: &Path, rank: usize, world: usize) -> PathBuf {
    let mut name: OsString = path.as_os_str().to_owned();
    name.push(format!(".rank{rank}of{world}"));
    name.into()
}

fn names(count: usize) -> Vec<String> {
    (0..count).map(|index| format!("shard.{index}")).collect()
}

/// Write this rank's slices and the optimizer state over them to its own file.
pub(super) fn save_shards(
    path: &Path,
    rank: usize,
    world: usize,
    shards: &[Var],
    optimizer: &dyn Optimizer,
) -> Result<()> {
    let names = names(shards.len());
    let mut tensors = BTreeMap::new();
    for (name, shard) in names.iter().zip(shards) {
        tensors.insert(format!("{VALUES}{name}"), shard.value());
    }
    for (key, state) in optimizer.state_dict(&names)? {
        tensors.insert(format!("{OPTIMIZER}{key}"), state);
    }
    let metadata = BTreeMap::from([
        (VERSION_KEY.to_owned(), VERSION.to_owned()),
        (WORLD_KEY.to_owned(), world.to_string()),
        (RANK_KEY.to_owned(), rank.to_string()),
        (COUNT_KEY.to_owned(), shards.len().to_string()),
    ]);
    Ok(save(
        shard_path(path, rank, world),
        &tensors,
        Some(&metadata),
    )?)
}

fn number(metadata: &BTreeMap<String, String>, key: &'static str) -> Result<usize> {
    let text = metadata
        .get(key)
        .ok_or(CheckpointError::MissingMetadata { key })?;
    let canonical = text.len() <= 20 && text.bytes().all(|b| b.is_ascii_digit());
    match text.parse::<usize>() {
        Ok(value) if canonical => Ok(value),
        _ => Err(CheckpointError::BadMetadata { key }.into()),
    }
}

/// Restore what [`save_shards`] wrote. The file must come from the same rank of a group of
/// the same size with slices of the same shapes and dtypes; nothing is changed on error.
pub(super) fn load_shards(
    path: &Path,
    rank: usize,
    world: usize,
    shards: &[Var],
    optimizer: &mut dyn Optimizer,
    device: &Device,
) -> Result<()> {
    let (mut tensors, metadata) = load(shard_path(path, rank, world), device)?;
    if metadata.get(VERSION_KEY).map(String::as_str) != Some(VERSION) {
        return Err(CheckpointError::BadMetadata { key: VERSION_KEY }.into());
    }
    for (key, want) in [
        (WORLD_KEY, world),
        (RANK_KEY, rank),
        (COUNT_KEY, shards.len()),
    ] {
        if number(&metadata, key)? != want {
            return Err(CheckpointError::BadMetadata { key }.into());
        }
    }
    let names = names(shards.len());
    let mut values: Vec<Tensor> = Vec::with_capacity(shards.len());
    for (name, shard) in names.iter().zip(shards) {
        let key = format!("{VALUES}{name}");
        let tensor = tensors
            .remove(&key)
            .ok_or_else(|| CheckpointError::MissingTensor { name: key.clone() })?;
        let current = shard.value();
        if tensor.dims() != current.dims() {
            return Err(CheckpointError::ShapeMismatch {
                name: key,
                expected: current.dims().to_vec(),
                got: tensor.dims().to_vec(),
            }
            .into());
        }
        if tensor.dtype() != current.dtype() {
            return Err(CheckpointError::DTypeMismatch {
                name: key,
                expected: current.dtype(),
                got: tensor.dtype(),
            }
            .into());
        }
        values.push(tensor.to(&shard.device())?);
    }
    let mut state = BTreeMap::new();
    for (key, tensor) in tensors {
        match key.strip_prefix(OPTIMIZER) {
            Some(rest) => state.insert(rest.to_owned(), tensor),
            None => return Err(CheckpointError::UnexpectedTensor { name: key }.into()),
        };
    }
    optimizer.load_state_dict(&names, &state)?;
    for (shard, value) in shards.iter().zip(values) {
        shard.set_value(value)?;
    }
    Ok(())
}

impl From<CheckpointError> for ZeroError {
    fn from(error: CheckpointError) -> Self {
        Self::Checkpoint(error)
    }
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::slice::from_ref;

    use super::*;
    use crate::checkpoint::temp_path;
    use crate::optim::{AdamConfig, AdamW};

    fn parameter(values: Vec<f32>) -> Var {
        let n = values.len();
        Var::parameter(Tensor::from_vec(values, &[n], &Device::cpu()).unwrap())
    }

    #[test]
    fn files_of_another_rank_or_shape_are_rejected() {
        let var = parameter(vec![1.0, 2.0]);
        let mut adam = AdamW::new(vec![var.clone()], AdamConfig::default()).unwrap();
        let path = temp_path("shard");
        let cpu = Device::cpu();
        save_shards(&path, 0, 2, from_ref(&var), &adam).unwrap();
        let written = shard_path(&path, 0, 2);

        let wider = parameter(vec![0.0; 3]);
        let mut other = AdamW::new(vec![wider.clone()], AdamConfig::default()).unwrap();
        let result = load_shards(&path, 0, 2, &[wider], &mut other, &cpu);
        assert!(matches!(
            result,
            Err(ZeroError::Checkpoint(CheckpointError::ShapeMismatch { .. }))
        ));

        let moved = shard_path(&path, 1, 2);
        fs::rename(&written, &moved).unwrap();
        let result = load_shards(&path, 1, 2, from_ref(&var), &mut adam, &cpu);
        assert!(matches!(
            result,
            Err(ZeroError::Checkpoint(CheckpointError::BadMetadata {
                key: RANK_KEY
            }))
        ));
        let result = load_shards(&path, 0, 2, from_ref(&var), &mut adam, &cpu);
        assert!(matches!(
            result,
            Err(ZeroError::Checkpoint(CheckpointError::Io { .. }))
        ));
        fs::remove_file(moved).unwrap();
    }
}
