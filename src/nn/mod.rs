mod activation;
mod attention;
mod cache;
mod conv;
mod conv_transpose;
mod dropout;
mod embedding;
mod embedding_bag;
mod error;
mod generate;
mod group_norm;
mod init;
mod linear;
mod lora;
mod module;
mod module_dict;
mod module_list;
mod norm;
mod pool;
mod recurrent;
mod rope;
mod sequential;
mod swiglu;
mod transformer;
mod upsample;

#[cfg(test)]
use crate::autodiff::{AutodiffResult, Var};
#[cfg(test)]
use crate::device::Device;

pub use activation::Activation;
pub use attention::{AttentionMasks, MultiheadAttention};
pub use cache::KvCache;
pub use conv::{Conv1d, Conv1dConfig, Conv2d, Conv2dConfig};
pub use conv_transpose::{
    ConvTranspose1d, ConvTranspose1dConfig, ConvTranspose2d, ConvTranspose2dConfig,
};
pub use dropout::Dropout;
pub use embedding::Embedding;
pub use embedding_bag::{BagMode, EmbeddingBag};
pub use error::{NnError, NnResult};
pub use generate::{BatchGenerated, CausalLm, Generated, generate, generate_batch};
pub use group_norm::GroupNorm;
pub use init::Init;
pub use linear::Linear;
pub use lora::Lora;
pub use module::{Module, forward_checkpointed};
pub use module_dict::ModuleDict;
pub use module_list::ModuleList;
pub use norm::{BatchNorm2d, LayerNorm, RMSNorm};
pub use pool::{AdaptiveAvgPool2d, AvgPool2d, Flatten, MaxPool2d};
pub use recurrent::{Gru, Lstm, LstmState, RecurrentOptions};
pub use rope::{Rope, RopeAngles, RopeScaling};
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

#[cfg(test)]
pub(crate) fn autodiff_result(result: NnResult<Var>) -> AutodiffResult<Var> {
    result.map_err(|error| match error {
        NnError::Autodiff(error) => error,
        error => panic!("{error}"),
    })
}
