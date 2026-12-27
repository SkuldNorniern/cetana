use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

use cetana::checkpoint::load;
use cetana::device::Device;
use cetana::tensor::Tensor;
use serde_json::Value as Json;

use super::config::LlamaConfig;
use super::error::{LlamaError, LlamaResult};
use super::model::{Llama, LlamaOptions};

const INDEX: &str = "model.safetensors.index.json";
const SINGLE: &str = "model.safetensors";

/// Every tensor of the safetensors weights in a Hugging Face model directory, placed on
/// `device`: the shards listed in `model.safetensors.index.json`, or `model.safetensors`.
fn load_weights(dir: impl AsRef<Path>, device: &Device) -> LlamaResult<BTreeMap<String, Tensor>> {
    let dir = dir.as_ref();
    let index = dir.join(INDEX);
    let files = if index.exists() {
        let text = fs::read_to_string(&index).map_err(|source| LlamaError::Io {
            path: index.clone(),
            source,
        })?;
        let doc = serde_json::from_str::<Json>(&text).map_err(|source| LlamaError::Json {
            path: index.clone(),
            source,
        })?;
        let field = "weight_map";
        let map = doc
            .get(field)
            .and_then(Json::as_object)
            .ok_or(LlamaError::MissingField { field })?;
        let mut files = BTreeSet::new();
        for (_, file) in map {
            let file = file.as_str().ok_or(LlamaError::BadField { field })?;
            if file.contains(['/', '\\']) || file.starts_with('.') {
                return Err(LlamaError::BadField { field });
            }
            files.insert(file.to_string());
        }
        files.into_iter().collect()
    } else {
        vec![SINGLE.to_string()]
    };
    let mut tensors = BTreeMap::new();
    for file in files {
        let (part, _) = load(dir.join(file), device)?;
        tensors.extend(part);
    }
    Ok(tensors)
}

impl Llama {
    /// Model from a Hugging Face directory holding `config.json` and safetensors weights.
    pub fn load(
        dir: impl AsRef<Path>,
        options: LlamaOptions,
        device: &Device,
    ) -> LlamaResult<Llama> {
        let dir = dir.as_ref();
        let config = LlamaConfig::load(dir)?;
        let weights = load_weights(dir, device)?;
        Llama::from_weights(config, weights, options, device)
    }
}
