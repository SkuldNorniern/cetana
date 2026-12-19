//! Safetensors checkpoints: tensors by name plus optional string metadata.

mod error;
mod header;
mod module;
mod read;
mod write;

pub use error::{CheckpointError, CheckpointResult, Field, JsonError, JsonErrorKind};
pub use module::{load_module, save_module};
pub use read::{Loaded, load};
pub use write::save;

#[cfg(test)]
use std::path::PathBuf;

#[cfg(test)]
pub(crate) fn temp_path(name: &str) -> PathBuf {
    use std::{env, process};
    env::temp_dir().join(format!("cetana-ckpt-{}-{name}", process::id()))
}
