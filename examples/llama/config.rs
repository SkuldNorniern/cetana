use std::fs;
use std::hash::{Hash, Hasher};
use std::path::Path;

use cetana::nn::RopeScaling;
use serde_json::Value as Json;

use super::error::{LlamaError, LlamaResult};

/// Shape and options of a Llama-family decoder, read from a Hugging Face `config.json`.
/// Covers Llama 2 and 3, Mistral, Qwen 2 and 2.5 (bias on the query, key and value
/// projections) and dense Qwen 3 (RMS norm on each query and key head).
#[derive(Debug, Clone, PartialEq)]
pub struct LlamaConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub rms_norm_eps: f64,
    pub rope_theta: f64,
    pub rope_scaling: RopeScaling,
    pub tie_embeddings: bool,
    pub qkv_bias: bool,
    pub qk_norm: bool,
    pub eos_tokens: Vec<i32>,
}

/// A non-negative integer literal.
pub fn as_usize(value: &Json) -> Option<usize> {
    usize::try_from(value.as_u64()?).ok()
}

impl Hash for LlamaConfig {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.vocab_size.hash(state);
        self.hidden_size.hash(state);
        self.intermediate_size.hash(state);
        self.layers.hash(state);
        self.heads.hash(state);
        self.kv_heads.hash(state);
        self.head_dim.hash(state);
        self.rms_norm_eps.to_bits().hash(state);
        self.rope_theta.to_bits().hash(state);
        match self.rope_scaling {
            RopeScaling::Unscaled => 0.hash(state),
            RopeScaling::Linear { factor } => (1, factor.to_bits()).hash(state),
            RopeScaling::Llama3 {
                factor,
                low_freq_factor,
                high_freq_factor,
                original_max_position,
            } => {
                (2, factor.to_bits(), original_max_position).hash(state);
                (low_freq_factor.to_bits(), high_freq_factor.to_bits()).hash(state);
            }
            other => format!("{other:?}").hash(state),
        }
        self.tie_embeddings.hash(state);
        self.qkv_bias.hash(state);
        self.qk_norm.hash(state);
        self.eos_tokens.hash(state);
    }
}

fn usize_field(doc: &Json, field: &'static str) -> LlamaResult<usize> {
    let value = doc.get(field).ok_or(LlamaError::MissingField { field })?;
    as_usize(value).ok_or(LlamaError::BadField { field })
}

fn optional<T>(
    doc: &Json,
    field: &'static str,
    read: impl Fn(&Json) -> Option<T>,
) -> LlamaResult<Option<T>> {
    match doc.get(field) {
        None | Some(Json::Null) => Ok(None),
        Some(value) => read(value).map(Some).ok_or(LlamaError::BadField { field }),
    }
}

fn token_ids(value: &Json) -> Option<Vec<i32>> {
    let one = |v: &Json| as_usize(v).and_then(|n| i32::try_from(n).ok());
    match value {
        Json::Array(items) => items.iter().map(one).collect(),
        other => one(other).map(|id| vec![id]),
    }
}

fn rope_scaling(doc: &Json) -> LlamaResult<RopeScaling> {
    let field = "rope_scaling";
    let Some(scaling) = doc.get(field).filter(|v| !v.is_null()) else {
        return Ok(RopeScaling::Unscaled);
    };
    let kind = scaling
        .get("rope_type")
        .or_else(|| scaling.get("type"))
        .and_then(Json::as_str)
        .ok_or(LlamaError::BadField { field })?;
    let number = |key: &str| {
        scaling
            .get(key)
            .and_then(Json::as_f64)
            .ok_or(LlamaError::BadField { field })
    };
    match kind {
        "default" => Ok(RopeScaling::Unscaled),
        "linear" => Ok(RopeScaling::Linear {
            factor: number("factor")?,
        }),
        "llama3" => Ok(RopeScaling::Llama3 {
            factor: number("factor")?,
            low_freq_factor: number("low_freq_factor")?,
            high_freq_factor: number("high_freq_factor")?,
            original_max_position: number("original_max_position_embeddings")? as usize,
        }),
        other => Err(LlamaError::UnsupportedRopeScaling {
            kind: other.to_string(),
        }),
    }
}

impl LlamaConfig {
    /// Read `config.json` from a model directory.
    pub fn load(dir: impl AsRef<Path>) -> LlamaResult<LlamaConfig> {
        let path = dir.as_ref().join("config.json");
        let text = fs::read_to_string(&path).map_err(|source| LlamaError::Io {
            path: path.clone(),
            source,
        })?;
        let doc = serde_json::from_str::<Json>(&text)
            .map_err(|source| LlamaError::Json { path, source })?;
        LlamaConfig::from_json(&doc)
    }

    /// Config from a parsed `config.json`.
    pub fn from_json(doc: &Json) -> LlamaResult<LlamaConfig> {
        let model_type =
            doc.get("model_type")
                .and_then(Json::as_str)
                .ok_or(LlamaError::MissingField {
                    field: "model_type",
                })?;
        let (qkv_bias, qk_norm) = match model_type {
            "llama" | "mistral" => (false, false),
            "qwen2" => (true, false),
            "qwen3" => (false, true),
            other => {
                return Err(LlamaError::UnsupportedModel {
                    model_type: other.to_string(),
                });
            }
        };
        let act = optional(doc, "hidden_act", |v| v.as_str().map(str::to_string))?;
        if let Some(name) = act.filter(|a| a != "silu") {
            return Err(LlamaError::UnsupportedActivation { name });
        }
        let hidden_size = usize_field(doc, "hidden_size")?;
        let heads = usize_field(doc, "num_attention_heads")?;
        if heads == 0 {
            return Err(LlamaError::BadField {
                field: "num_attention_heads",
            });
        }
        let kv_heads = optional(doc, "num_key_value_heads", as_usize)?.unwrap_or(heads);
        if kv_heads == 0 || heads % kv_heads != 0 {
            return Err(LlamaError::BadField {
                field: "num_key_value_heads",
            });
        }
        let head_dim = optional(doc, "head_dim", as_usize)?.unwrap_or(hidden_size / heads);
        let bias = optional(doc, "attention_bias", Json::as_bool)?;
        Ok(LlamaConfig {
            vocab_size: usize_field(doc, "vocab_size")?,
            hidden_size,
            intermediate_size: usize_field(doc, "intermediate_size")?,
            layers: usize_field(doc, "num_hidden_layers")?,
            heads,
            kv_heads,
            head_dim,
            rms_norm_eps: optional(doc, "rms_norm_eps", Json::as_f64)?.unwrap_or(1e-6),
            rope_theta: optional(doc, "rope_theta", Json::as_f64)?.unwrap_or(10_000.0),
            rope_scaling: rope_scaling(doc)?,
            tie_embeddings: optional(doc, "tie_word_embeddings", Json::as_bool)?.unwrap_or(false),
            qkv_bias: bias.unwrap_or(qkv_bias),
            qk_norm,
            eos_tokens: optional(doc, "eos_token_id", token_ids)?.unwrap_or_default(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_qwen3_and_llama3_configs() {
        let qwen = r#"{"architectures":["Qwen3ForCausalLM"],"attention_bias":false,"bos_token_id":151643,"eos_token_id":151645,"head_dim":128,"hidden_act":"silu","hidden_size":1024,"intermediate_size":3072,"max_position_embeddings":40960,"model_type":"qwen3","num_attention_heads":16,"num_hidden_layers":28,"num_key_value_heads":8,"rms_norm_eps":1e-06,"rope_scaling":null,"rope_theta":1000000,"sliding_window":null,"tie_word_embeddings":true,"torch_dtype":"bfloat16","vocab_size":151936}"#;
        let config = LlamaConfig::from_json(&serde_json::from_str::<Json>(qwen).unwrap()).unwrap();
        assert_eq!(
            (config.heads, config.kv_heads, config.head_dim),
            (16, 8, 128)
        );
        assert!(config.qk_norm && config.tie_embeddings && !config.qkv_bias);
        assert_eq!(config.eos_tokens, [151645]);
        assert_eq!(config.rope_theta, 1e6);

        let llama = r#"{"model_type":"llama","hidden_size":2048,"intermediate_size":8192,"num_hidden_layers":16,"num_attention_heads":32,"num_key_value_heads":8,"vocab_size":128256,"eos_token_id":[128001,128008,128009],"rope_scaling":{"factor":32.0,"high_freq_factor":4.0,"low_freq_factor":1.0,"original_max_position_embeddings":8192,"rope_type":"llama3"}}"#;
        let config = LlamaConfig::from_json(&serde_json::from_str::<Json>(llama).unwrap()).unwrap();
        assert_eq!(config.head_dim, 64);
        assert_eq!(config.eos_tokens.len(), 3);
        assert!(matches!(config.rope_scaling, RopeScaling::Llama3 { .. }));

        let bad = r#"{"model_type":"llama","hidden_size":64,"intermediate_size":8,"num_hidden_layers":1,"num_attention_heads":4,"num_key_value_heads":3,"vocab_size":5}"#;
        assert!(matches!(
            LlamaConfig::from_json(&serde_json::from_str::<Json>(bad).unwrap()),
            Err(LlamaError::BadField { .. })
        ));
        let gpt = r#"{"model_type":"gpt2"}"#;
        assert!(matches!(
            LlamaConfig::from_json(&serde_json::from_str::<Json>(gpt).unwrap()),
            Err(LlamaError::UnsupportedModel { .. })
        ));
    }
}
