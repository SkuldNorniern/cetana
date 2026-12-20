//! Safetensors checkpoints: tensors by name plus optional string metadata.

mod error;
mod header;
mod module;
mod read;
mod train;
mod write;

pub use error::{CheckpointError, CheckpointResult, Field, JsonError, JsonErrorKind};
pub use module::{load_module, save_module};
pub use read::{Loaded, load};
pub use train::{TrainParts, TrainProgress, load_train_state, save_train_state};
pub use write::save;

#[cfg(test)]
use std::path::PathBuf;

#[cfg(test)]
pub(crate) fn temp_path(name: &str) -> PathBuf {
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::{env, process};
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let n = NEXT.fetch_add(1, Ordering::Relaxed);
    env::temp_dir().join(format!("cetana-ckpt-{}-{n}-{name}", process::id()))
}
