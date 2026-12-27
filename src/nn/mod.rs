mod activation;
mod attention;
mod cache;
#[cfg(test)]
pub(crate) mod check;
mod conv;
mod conv_transpose;
mod dropout;
mod embedding;
mod embedding_bag;
mod error;
pub mod functional;
mod group_norm;
mod init;
mod kda;
mod linear;
mod lora;
pub mod loss;
mod module;
mod module_dict;
mod moe;
mod norm;
mod parametrize;
mod pool;
mod recurrent;
mod rope;
mod sequential;
mod swiglu;
mod transformer;
mod upsample;

#[cfg(test)]
use crate::device::Device;

pub use activation::Activation;
pub use attention::{AttentionMasks, MultiheadAttention, MultiheadAttentionConfig};
pub use cache::KvCache;
pub use conv::{Conv1d, Conv1dConfig, Conv2d, Conv2dConfig};
pub use conv_transpose::{
    ConvTranspose1d, ConvTranspose1dConfig, ConvTranspose2d, ConvTranspose2dConfig,
};
pub use dropout::Dropout;
pub use embedding::Embedding;
pub use embedding_bag::{BagMode, EmbeddingBag};
pub use error::{NnError, NnResult};
pub use group_norm::GroupNorm;
pub use init::{Init, fold_seed};
pub use linear::Linear;
pub use lora::Lora;
pub use module::{Module, ModuleBox, forward_remat};
pub use module_dict::ModuleDict;
pub use norm::{
    BatchNorm1d, BatchNorm2d, BatchNormConfig, BatchStats, InstanceNorm, InstanceNorm1d,
    InstanceNorm2d, InstanceNormConfig, LayerNorm, RmsNorm,
};
pub use parametrize::{spectral_norm, weight_norm};
pub use pool::{
    AdaptiveAvgPool2d, AdaptiveMaxPool2d, AvgPool1d, AvgPool2d, Flatten, MaxPool1d, MaxPool2d,
};
pub use recurrent::{Gru, Lstm, LstmState, RecurrentConfig, RecurrentWeights};
pub use rope::{Rope, RopeAngles, RopeConfig, RopeScaling};
pub use sequential::Sequential;
pub use swiglu::SwiGlu;
pub use transformer::{BlockNorm, CausalSelfAttention, TransformerBlock};
pub use upsample::{Upsample, UpsampleMode, UpsampleSize};

#[cfg(test)]
pub(crate) fn gpu_device() -> Option<Device> {
    #[cfg(feature = "gpu")]
    match Device::default_gpu() {
        Ok(device) => return Some(device),
        Err(error) => println!("skipping gpu test: {error}"),
    }
    None
}
