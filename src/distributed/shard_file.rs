use std::collections::BTreeMap;
use std::ffi::OsString;
use std::path::{Path, PathBuf};

use super::error::DistributedResult;
use crate::checkpoint::{CheckpointError, load_tree, save_tree};
use crate::device::Device;
use crate::tree::Tree;

const VERSION_KEY: &str = "cetana.shard.version";
const VERSION: &str = "2";
const WORLD_KEY: &str = "cetana.shard.world";
const RANK_KEY: &str = "cetana.shard.rank";
const LAYOUT_KEY: &str = "cetana.shard.layout";

/// The file rank `rank` of `world` keeps its slices in.
pub(super) fn shard_path(path: &Path, rank: usize, world: usize) -> PathBuf {
    let mut name: OsString = path.as_os_str().to_owned();
    name.push(format!(".rank{rank}of{world}"));
    name.into()
}

/// Write `tree`, this rank's part of a partitioned state, to its own file.
pub(super) fn save_rank<T: Tree>(
    path: &Path,
    rank: usize,
    world: usize,
    layout: &str,
    tree: &T,
) -> DistributedResult<()> {
    let metadata = BTreeMap::from([
        (VERSION_KEY.to_owned(), VERSION.to_owned()),
        (WORLD_KEY.to_owned(), world.to_string()),
        (RANK_KEY.to_owned(), rank.to_string()),
        (LAYOUT_KEY.to_owned(), layout.to_owned()),
    ]);
    Ok(save_tree(
        shard_path(path, rank, world),
        tree,
        Some(&metadata),
    )?)
}

fn number(metadata: &BTreeMap<String, String>, key: &'static str) -> DistributedResult<usize> {
    let text = metadata
        .get(key)
        .ok_or(CheckpointError::MissingMetadata { key })?;
    let canonical = text.len() <= 20 && text.bytes().all(|b| b.is_ascii_digit());
    match text.parse::<usize>() {
        Ok(value) if canonical => Ok(value),
        _ => Err(CheckpointError::BadMetadata { key }.into()),
    }
}

/// `like` read from what [`save_rank`] wrote. The file must come from the same rank of a
/// group of the same size and the same `layout`, with leaves of the same names, shapes
/// and dtypes.
pub(super) fn load_rank<T: Tree>(
    path: &Path,
    rank: usize,
    world: usize,
    layout: &str,
    like: &T,
    device: &Device,
) -> DistributedResult<T> {
    let (tree, metadata) = load_tree(shard_path(path, rank, world), like, device)?;
    if metadata.get(VERSION_KEY).map(String::as_str) != Some(VERSION) {
        return Err(CheckpointError::BadMetadata { key: VERSION_KEY }.into());
    }
    for (key, want) in [(WORLD_KEY, world), (RANK_KEY, rank)] {
        if number(&metadata, key)? != want {
            return Err(CheckpointError::BadMetadata { key }.into());
        }
    }
    if metadata.get(LAYOUT_KEY).map(String::as_str) != Some(layout) {
        return Err(CheckpointError::BadMetadata { key: LAYOUT_KEY }.into());
    }
    Ok(tree)
}

#[cfg(test)]
mod tests {
    use std::fs;

    use super::*;
    use crate::checkpoint::temp_path;
    use crate::distributed::DistributedError;
    use crate::tensor::Tensor;

    fn values(n: usize) -> Vec<Tensor> {
        vec![Tensor::from_vec(vec![1.0f32; n], &[n], &Device::cpu()).unwrap()]
    }

    fn rejected(result: DistributedResult<Vec<Tensor>>) -> CheckpointError {
        match result {
            Err(DistributedError::Checkpoint(error)) => error,
            other => panic!("expected a checkpoint error, got {:?}", other.map(|_| ())),
        }
    }

    #[test]
    fn files_of_another_rank_layout_or_shape_or_corrupt_are_rejected() {
        let path = temp_path("shard");
        let cpu = Device::cpu();
        let state = values(2);
        save_rank(&path, 0, 2, "a", &state).unwrap();
        let back = load_rank(&path, 0, 2, "a", &state, &cpu).unwrap();
        assert_eq!(back[0].to_vec::<f32>().unwrap(), [1.0, 1.0]);

        let error = rejected(load_rank(&path, 0, 2, "a", &values(3), &cpu));
        assert!(matches!(error, CheckpointError::ShapeMismatch { .. }));
        let error = rejected(load_rank(&path, 0, 2, "b", &state, &cpu));
        assert!(matches!(
            error,
            CheckpointError::BadMetadata { key: LAYOUT_KEY }
        ));

        let written = shard_path(&path, 0, 2);
        let moved = shard_path(&path, 1, 2);
        fs::rename(&written, &moved).unwrap();
        let error = rejected(load_rank(&path, 1, 2, "a", &state, &cpu));
        assert!(matches!(
            error,
            CheckpointError::BadMetadata { key: RANK_KEY }
        ));
        let error = rejected(load_rank(&path, 0, 2, "a", &state, &cpu));
        assert!(matches!(error, CheckpointError::Io { .. }));

        let mut bytes = fs::read(&moved).unwrap();
        bytes[..8].copy_from_slice(&u64::MAX.to_le_bytes());
        fs::write(&moved, &bytes).unwrap();
        let error = rejected(load_rank(&path, 1, 2, "a", &state, &cpu));
        assert!(matches!(error, CheckpointError::HeaderTooLarge { .. }));
        bytes.truncate(bytes.len() - 1);
        bytes[..8].copy_from_slice(&8u64.to_le_bytes());
        fs::write(&moved, &bytes).unwrap();
        assert!(load_rank(&path, 1, 2, "a", &state, &cpu).is_err());
        fs::remove_file(moved).unwrap();
    }
}
