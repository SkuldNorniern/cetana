use std::collections::BTreeMap;
use std::hash::{Hash, Hasher};
use std::mem::discriminant;

use cetana::DType;
use cetana::device::Device;
use cetana::nn::functional::{AttentionConfig, attention, attention_with, linear};
use cetana::nn::{
    Embedding, KvCache, Linear, Lora, Module, NnError, NnResult, RMSNorm, Rope, RopeAngles, SwiGlu,
    fold_seed,
};
use cetana::tensor::Tensor;
use cetana::tree::{Tree, TreeResult, join};

use super::config::LlamaConfig;
use super::error::{LlamaError, LlamaResult};

/// How a [`Llama`] is placed and sized.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LlamaOptions {
    /// Dtype of every weight and activation; weights stored otherwise are converted.
    pub dtype: DType,
    /// Longest sequence, prompt and generated tokens together, that the rotary tables
    /// and key-value caches are sized for.
    pub context: usize,
}

/// The `(a, b)` weights of every LoRA adapter, in layer order, query before value.
pub type Adapters = Vec<(Tensor, Tensor)>;

#[derive(Clone)]
enum Projection {
    Plain(Linear),
    Adapted(Lora),
}

impl Projection {
    fn adapt(&mut self, rank: usize, alpha: f64, seed: u64) -> NnResult<()> {
        if let Projection::Plain(linear) = self {
            *self = Projection::Adapted(Lora::new(linear.clone(), rank, alpha, seed)?);
        }
        Ok(())
    }

    fn forward(&self, x: &Tensor) -> NnResult<Tensor> {
        match self {
            Projection::Plain(linear) => linear.forward(x),
            Projection::Adapted(lora) => lora.forward(x),
        }
    }
}

impl Tree for Projection {
    fn leaves(&self, out: &mut Vec<Tensor>) {
        match self {
            Projection::Plain(linear) => linear.leaves(out),
            Projection::Adapted(lora) => lora.leaves(out),
        }
    }

    fn rebuild(&self, leaves: &mut dyn Iterator<Item = Tensor>) -> TreeResult<Projection> {
        Ok(match self {
            Projection::Plain(linear) => Projection::Plain(linear.rebuild(leaves)?),
            Projection::Adapted(lora) => Projection::Adapted(lora.rebuild(leaves)?),
        })
    }

    fn names(&self, prefix: &str, out: &mut Vec<String>) {
        match self {
            Projection::Plain(linear) => linear.names(prefix, out),
            Projection::Adapted(lora) => lora.names(prefix, out),
        }
    }

    fn statics(&self, mut state: &mut dyn Hasher) {
        discriminant(self).hash(&mut state);
        match self {
            Projection::Plain(linear) => linear.statics(state),
            Projection::Adapted(lora) => lora.statics(state),
        }
    }
}

/// Grouped-query self-attention with rotary positions; Qwen 3 also normalises each query
/// and key head.
#[derive(Clone)]
struct LlamaAttention {
    q_proj: Projection,
    k_proj: Linear,
    v_proj: Projection,
    o_proj: Linear,
    q_norm: Option<RMSNorm>,
    k_norm: Option<RMSNorm>,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
}

impl LlamaAttention {
    fn split(
        &self,
        y: Tensor,
        heads: usize,
        norm: Option<&RMSNorm>,
        rope: Option<&Pass<'_, '_>>,
    ) -> NnResult<Tensor> {
        let dims = y.dims();
        let y = y.reshape(&[dims[0], dims[1], heads, self.head_dim])?;
        let y = match norm {
            Some(norm) => norm.forward(&y)?,
            None => y,
        };
        let y = match rope {
            Some(pass) => pass.rope.rotate(&y, &pass.angles)?,
            None => y,
        };
        Ok(y.permute(&[0, 2, 1, 3])?)
    }

    fn forward(&self, x: &Tensor, pass: &mut Pass<'_, '_>, layer: usize) -> NnResult<Tensor> {
        let dims = x.dims();
        let q = self.q_proj.forward(x)?;
        let q = self.split(q, self.heads, self.q_norm.as_ref(), Some(pass))?;
        let k = self.k_proj.forward(x)?;
        let k = self.split(k, self.kv_heads, self.k_norm.as_ref(), Some(pass))?;
        let v = self.split(self.v_proj.forward(x)?, self.kv_heads, None, None)?;
        let scale = 1.0 / (self.head_dim as f64).sqrt();
        let attended = match &mut pass.cache {
            Slots::Append(cache) => {
                let (keys, values) = cache.append(layer, &k, &v)?;
                attention(&q, &keys, &values, pass.mask.as_ref(), true, scale)?
            }
            Slots::At {
                cache,
                pos,
                lengths,
            } => {
                let (keys, values) = cache.write_at(layer, &k, &v, pos)?;
                let config = AttentionConfig {
                    causal: true,
                    scale,
                    mask: pass.mask.as_ref(),
                    lengths: Some(lengths),
                    ..AttentionConfig::default()
                };
                attention_with(&q, &keys, &values, &config)?
            }
            Slots::None => attention(&q, &k, &v, pass.mask.as_ref(), true, scale)?,
        };
        let merged = attended.permute(&[0, 2, 1, 3])?.contiguous()?.reshape(&[
            dims[0],
            dims[1],
            self.heads * self.head_dim,
        ])?;
        self.o_proj.forward(&merged)
    }
}

impl Tree for LlamaAttention {
    fn leaves(&self, out: &mut Vec<Tensor>) {
        self.q_proj.leaves(out);
        self.k_proj.leaves(out);
        self.v_proj.leaves(out);
        self.o_proj.leaves(out);
        self.q_norm.leaves(out);
        self.k_norm.leaves(out);
    }

    fn rebuild(&self, leaves: &mut dyn Iterator<Item = Tensor>) -> TreeResult<LlamaAttention> {
        Ok(LlamaAttention {
            q_proj: self.q_proj.rebuild(leaves)?,
            k_proj: self.k_proj.rebuild(leaves)?,
            v_proj: self.v_proj.rebuild(leaves)?,
            o_proj: self.o_proj.rebuild(leaves)?,
            q_norm: self.q_norm.rebuild(leaves)?,
            k_norm: self.k_norm.rebuild(leaves)?,
            ..*self
        })
    }

    fn names(&self, prefix: &str, out: &mut Vec<String>) {
        self.q_proj.names(&join(prefix, "q_proj"), out);
        self.k_proj.names(&join(prefix, "k_proj"), out);
        self.v_proj.names(&join(prefix, "v_proj"), out);
        self.o_proj.names(&join(prefix, "o_proj"), out);
        self.q_norm.names(&join(prefix, "q_norm"), out);
        self.k_norm.names(&join(prefix, "k_norm"), out);
    }

    fn statics(&self, mut state: &mut dyn Hasher) {
        self.q_proj.statics(state);
        self.k_proj.statics(state);
        self.v_proj.statics(state);
        self.o_proj.statics(state);
        self.q_norm.statics(state);
        self.k_norm.statics(state);
        self.heads.hash(&mut state);
        self.kv_heads.hash(&mut state);
        self.head_dim.hash(&mut state);
    }
}

/// One decoder layer: `x + attn(norm(x))`, then `x + mlp(norm(x))`.
#[derive(Clone)]
struct LlamaBlock {
    input_layernorm: RMSNorm,
    self_attn: LlamaAttention,
    post_attention_layernorm: RMSNorm,
    mlp: SwiGlu,
}

impl LlamaBlock {
    fn forward(&self, x: &Tensor, pass: &mut Pass<'_, '_>, layer: usize) -> NnResult<Tensor> {
        let attended = self
            .self_attn
            .forward(&self.input_layernorm.forward(x)?, pass, layer)?;
        let x = x.add(&attended)?;
        let mlp = self
            .mlp
            .forward(&self.post_attention_layernorm.forward(&x)?)?;
        Ok(x.add(&mlp)?)
    }
}

impl Tree for LlamaBlock {
    fn leaves(&self, out: &mut Vec<Tensor>) {
        self.input_layernorm.leaves(out);
        self.self_attn.leaves(out);
        self.post_attention_layernorm.leaves(out);
        self.mlp.leaves(out);
    }

    fn rebuild(&self, leaves: &mut dyn Iterator<Item = Tensor>) -> TreeResult<LlamaBlock> {
        Ok(LlamaBlock {
            input_layernorm: self.input_layernorm.rebuild(leaves)?,
            self_attn: self.self_attn.rebuild(leaves)?,
            post_attention_layernorm: self.post_attention_layernorm.rebuild(leaves)?,
            mlp: self.mlp.rebuild(leaves)?,
        })
    }

    fn names(&self, prefix: &str, out: &mut Vec<String>) {
        let post = "post_attention_layernorm";
        self.input_layernorm
            .names(&join(prefix, "input_layernorm"), out);
        self.self_attn.names(&join(prefix, "self_attn"), out);
        self.post_attention_layernorm
            .names(&join(prefix, post), out);
        self.mlp.names(&join(prefix, "mlp"), out);
    }

    fn statics(&self, state: &mut dyn Hasher) {
        self.input_layernorm.statics(state);
        self.self_attn.statics(state);
        self.post_attention_layernorm.statics(state);
        self.mlp.statics(state);
    }
}

enum Slots<'c> {
    None,
    Append(&'c mut KvCache),
    At {
        cache: &'c mut KvCache,
        pos: &'c Tensor,
        lengths: &'c Tensor,
    },
}

struct Pass<'r, 'c> {
    rope: &'r Rope,
    angles: RopeAngles,
    cache: Slots<'c>,
    mask: Option<Tensor>,
}

/// A Llama-family decoder built from Hugging Face weights. Its leaves are named as in the
/// Hugging Face checkpoint.
#[derive(Clone)]
pub struct Llama {
    embed_tokens: Embedding,
    layers: Vec<LlamaBlock>,
    norm: RMSNorm,
    lm_head: Option<Linear>,
    rope: Rope,
    config: LlamaConfig,
    options: LlamaOptions,
    device: Device,
}

impl Tree for Llama {
    fn leaves(&self, out: &mut Vec<Tensor>) {
        self.embed_tokens.leaves(out);
        self.layers.leaves(out);
        self.norm.leaves(out);
        self.lm_head.leaves(out);
    }

    fn rebuild(&self, leaves: &mut dyn Iterator<Item = Tensor>) -> TreeResult<Llama> {
        Ok(Llama {
            embed_tokens: self.embed_tokens.rebuild(leaves)?,
            layers: self.layers.rebuild(leaves)?,
            norm: self.norm.rebuild(leaves)?,
            lm_head: self.lm_head.rebuild(leaves)?,
            rope: self.rope.clone(),
            config: self.config.clone(),
            options: self.options,
            device: self.device.clone(),
        })
    }

    fn names(&self, prefix: &str, out: &mut Vec<String>) {
        let model = join(prefix, "model");
        self.embed_tokens.names(&join(&model, "embed_tokens"), out);
        self.layers.names(&join(&model, "layers"), out);
        self.norm.names(&join(&model, "norm"), out);
        self.lm_head.names(&join(prefix, "lm_head"), out);
    }

    fn statics(&self, mut state: &mut dyn Hasher) {
        self.embed_tokens.statics(state);
        self.layers.statics(state);
        self.norm.statics(state);
        self.lm_head.statics(state);
        self.rope.statics(state);
        self.config.hash(&mut state);
        self.options.dtype.hash(&mut state);
        self.options.context.hash(&mut state);
    }
}

struct Weights {
    map: BTreeMap<String, Tensor>,
    options: LlamaOptions,
    device: Device,
}

impl Weights {
    fn take(&mut self, name: &str, shape: &[usize]) -> LlamaResult<Tensor> {
        let tensor = self.map.remove(name).ok_or(LlamaError::MissingWeight {
            name: name.to_string(),
        })?;
        if tensor.dims() != shape {
            return Err(LlamaError::WeightShape {
                name: name.to_string(),
                expected: shape.to_vec(),
                got: tensor.dims().to_vec(),
            });
        }
        let tensor = if tensor.device() == self.device {
            tensor
        } else {
            tensor.to(&self.device)?
        };
        if tensor.dtype() == self.options.dtype {
            Ok(tensor)
        } else {
            Ok(tensor.to_dtype(self.options.dtype)?)
        }
    }

    fn linear(&mut self, name: &str, out: usize, inp: usize, bias: bool) -> LlamaResult<Linear> {
        let weight = self.take(&format!("{name}.weight"), &[out, inp])?;
        let bias = if bias {
            Some(self.take(&format!("{name}.bias"), &[out])?)
        } else {
            None
        };
        Ok(Linear { weight, bias })
    }

    fn norm(&mut self, name: &str, dim: usize, eps: f64) -> LlamaResult<RMSNorm> {
        Ok(RMSNorm {
            weight: self.take(&format!("{name}.weight"), &[dim])?,
            eps,
            f32_statistics: true,
        })
    }
}

impl Llama {
    /// Model of `config` from tensors named as in a Hugging Face checkpoint. Every tensor
    /// must be used, except rotary frequency buffers and a tied output head.
    pub fn from_weights(
        config: LlamaConfig,
        map: BTreeMap<String, Tensor>,
        options: LlamaOptions,
        device: &Device,
    ) -> LlamaResult<Llama> {
        let c = &config;
        let mut w = Weights {
            map,
            options,
            device: device.clone(),
        };
        let (h, q, kv) = (c.hidden_size, c.heads * c.head_dim, c.kv_heads * c.head_dim);
        let eps = c.rms_norm_eps;
        let embed = w.take("model.embed_tokens.weight", &[c.vocab_size, h])?;
        let mut layers = Vec::new();
        for i in 0..c.layers {
            let p = format!("model.layers.{i}");
            let a = format!("{p}.self_attn");
            let (q_norm, k_norm) = if c.qk_norm {
                (
                    Some(w.norm(&format!("{a}.q_norm"), c.head_dim, eps)?),
                    Some(w.norm(&format!("{a}.k_norm"), c.head_dim, eps)?),
                )
            } else {
                (None, None)
            };
            let self_attn = LlamaAttention {
                q_proj: Projection::Plain(w.linear(&format!("{a}.q_proj"), q, h, c.qkv_bias)?),
                k_proj: w.linear(&format!("{a}.k_proj"), kv, h, c.qkv_bias)?,
                v_proj: Projection::Plain(w.linear(&format!("{a}.v_proj"), kv, h, c.qkv_bias)?),
                o_proj: w.linear(&format!("{a}.o_proj"), h, q, false)?,
                q_norm,
                k_norm,
                heads: c.heads,
                kv_heads: c.kv_heads,
                head_dim: c.head_dim,
            };
            let m = c.intermediate_size;
            let mlp = SwiGlu {
                gate: w.linear(&format!("{p}.mlp.gate_proj"), m, h, false)?,
                up: w.linear(&format!("{p}.mlp.up_proj"), m, h, false)?,
                down: w.linear(&format!("{p}.mlp.down_proj"), h, m, false)?,
            };
            layers.push(LlamaBlock {
                input_layernorm: w.norm(&format!("{p}.input_layernorm"), h, eps)?,
                self_attn,
                post_attention_layernorm: w.norm(
                    &format!("{p}.post_attention_layernorm"),
                    h,
                    eps,
                )?,
                mlp,
            });
        }
        let norm = w.norm("model.norm", h, eps)?;
        let lm_head = if c.tie_embeddings {
            w.map.remove("lm_head.weight");
            None
        } else {
            Some(w.linear("lm_head", c.vocab_size, h, false)?)
        };
        if let Some(name) = w.map.keys().find(|n| !n.ends_with("rotary_emb.inv_freq")) {
            return Err(LlamaError::UnexpectedWeight { name: name.clone() });
        }
        let rope = Rope::new(
            c.head_dim,
            options.context,
            c.rope_theta,
            c.rope_scaling,
            options.dtype,
            device,
        )?;
        Ok(Llama {
            embed_tokens: Embedding { weight: embed },
            layers,
            norm,
            lm_head,
            rope,
            config,
            options,
            device: device.clone(),
        })
    }

    pub fn config(&self) -> &LlamaConfig {
        &self.config
    }

    /// Wrap every query and value projection in a [`Lora`] adapter of `rank` and scale
    /// `alpha / rank`, seeded from `seed`.
    pub fn add_lora(&mut self, rank: usize, alpha: f64, seed: u64) -> NnResult<()> {
        for (i, block) in self.layers.iter_mut().enumerate() {
            let s = fold_seed(seed, i as u32);
            block.self_attn.q_proj.adapt(rank, alpha, s)?;
            block.self_attn.v_proj.adapt(rank, alpha, s + 2)?;
        }
        Ok(())
    }

    fn loras(&self) -> impl Iterator<Item = &Lora> {
        let projections = self
            .layers
            .iter()
            .flat_map(|b| [&b.self_attn.q_proj, &b.self_attn.v_proj]);
        projections.filter_map(|p| match p {
            Projection::Adapted(lora) => Some(lora),
            Projection::Plain(_) => None,
        })
    }

    /// The weights of the adapters added by [`add_lora`](Llama::add_lora).
    pub fn adapters(&self) -> Adapters {
        self.loras().map(|l| (l.a.clone(), l.b.clone())).collect()
    }

    /// This model with its adapters' weights replaced by `adapters`, as from
    /// [`adapters`](Llama::adapters).
    pub fn with_adapters(&self, adapters: &Adapters) -> LlamaResult<Llama> {
        let expected = self.loras().count();
        if adapters.len() != expected {
            return Err(LlamaError::AdapterCount {
                expected,
                got: adapters.len(),
            });
        }
        let mut model = self.clone();
        let projections = model
            .layers
            .iter_mut()
            .flat_map(|b| [&mut b.self_attn.q_proj, &mut b.self_attn.v_proj]);
        let loras = projections.filter_map(|p| match p {
            Projection::Adapted(lora) => Some(lora),
            Projection::Plain(_) => None,
        });
        for (lora, (a, b)) in loras.zip(adapters) {
            lora.a = a.clone();
            lora.b = b.clone();
        }
        Ok(model)
    }

    /// Fold every adapter into its projection's weight.
    pub fn merge_lora(&mut self) -> NnResult<()> {
        for block in self.layers.iter_mut() {
            for proj in [&mut block.self_attn.q_proj, &mut block.self_attn.v_proj] {
                if let Projection::Adapted(lora) = proj {
                    *proj = Projection::Plain(lora.merged()?);
                }
            }
        }
        Ok(())
    }

    fn check_context(&self, len: usize) -> NnResult<()> {
        if len > self.options.context {
            return Err(NnError::SequenceTooLong {
                len,
                max: self.options.context,
            });
        }
        Ok(())
    }

    fn run(&self, ids: &Tensor, mut pass: Pass<'_, '_>, last_only: bool) -> NnResult<Tensor> {
        let t = ids.dims().get(1).copied().unwrap_or(0);
        let mut x = self.embed_tokens.lookup(ids)?;
        for (layer, block) in self.layers.iter().enumerate() {
            x = block.forward(&x, &mut pass, layer)?;
        }
        let x = if last_only && t > 1 {
            x.narrow(1, t - 1, 1)?
        } else {
            x
        };
        let x = self.norm.forward(&x)?;
        match &self.lm_head {
            Some(head) => head.forward(&x),
            None => linear(&x, &self.embed_tokens.weight, None),
        }
    }

    /// Logits `[batch, time, vocab]` of the `I32` ids `[batch, time]`, each row starting at
    /// position zero, with no cache.
    pub fn logits(&self, ids: &Tensor) -> NnResult<Tensor> {
        let &[batch, t] = ids.dims() else {
            return Err(NnError::CacheShape {
                expected: vec![0, 0],
                got: ids.dims().to_vec(),
            });
        };
        self.check_context(t)?;
        let positions: Vec<i32> = (0..batch).flat_map(|_| 0..t as i32).collect();
        let positions = Tensor::from_slice(&positions, &[batch, t], &self.device)?;
        let pass = Pass {
            rope: &self.rope,
            angles: self.rope.angles(&positions)?,
            cache: Slots::None,
            mask: None,
        };
        self.run(ids, pass, false)
    }

    /// An empty cache for `batch` sequences, sized for this model.
    pub fn new_cache(&self, batch: usize) -> NnResult<KvCache> {
        KvCache::new(
            self.config.layers,
            batch,
            self.config.kv_heads,
            self.config.head_dim,
            self.options.context,
            self.options.dtype,
            &self.device,
        )
    }

    /// Logits for the ids that follow the positions `cache` holds, or only those of the
    /// last position when `last_only`. Advances the cache past the ids.
    pub fn forward_cached(
        &self,
        ids: &Tensor,
        cache: &mut KvCache,
        last_only: bool,
    ) -> NnResult<Tensor> {
        let t = ids.dims().get(1).copied().unwrap_or(0);
        self.check_context(cache.len() + t)?;
        let positions = cache.positions(t)?;
        let mask = cache.padding_mask(t)?;
        let pass = Pass {
            rope: &self.rope,
            angles: self.rope.angles(&positions)?,
            cache: Slots::Append(cache),
            mask,
        };
        let logits = self.run(ids, pass, last_only)?;
        cache.advance(t)?;
        Ok(logits)
    }

    /// Logits of the ids `[batch, t]` stored in `cache` from the cache position held in the
    /// `I32` tensor `pos`, attending over the first `lengths` (`pos + t`) positions. No
    /// shape depends on the position, so a jitted step serves every position. Does not
    /// move the cache's host count.
    pub fn forward_at(
        &self,
        ids: &Tensor,
        cache: &mut KvCache,
        pos: &Tensor,
        lengths: &Tensor,
    ) -> NnResult<Tensor> {
        let &[batch, t] = ids.dims() else {
            return Err(NnError::CacheShape {
                expected: vec![0, 0],
                got: ids.dims().to_vec(),
            });
        };
        let steps: Vec<f32> = (0..t).map(|i| i as f32).collect();
        let steps = Tensor::from_slice(&steps, &[1, t], &self.device)?;
        let positions = pos.to_dtype(DType::F32)?.reshape(&[1, 1])?.add(&steps)?;
        let positions = match cache.position_offsets() {
            Some(offsets) => positions.add(offsets)?,
            None => positions.broadcast_to(&[batch, t])?,
        };
        let mask = cache.padding_bias(t)?;
        let pass = Pass {
            rope: &self.rope,
            angles: self.rope.angles_at(&positions)?,
            mask,
            cache: Slots::At {
                cache,
                pos,
                lengths,
            },
        };
        self.run(ids, pass, false)
    }

    pub fn device(&self) -> Device {
        self.device.clone()
    }
}

#[cfg(test)]
mod tests {
    use cetana::nn::Init;
    use cetana::tensor::SampleConfig;
    use cetana::tree::names;
    use serde_json::Value as Json;

    use super::*;
    use crate::generate::{Generator, generate_batch};

    /// Every weight a model of `config` reads, with its shape and whether it is a norm scale.
    fn weight_shapes(config: &LlamaConfig) -> Vec<(String, Vec<usize>, bool)> {
        let c = config;
        let (h, q, kv) = (c.hidden_size, c.heads * c.head_dim, c.kv_heads * c.head_dim);
        let mut out = vec![(
            "model.embed_tokens.weight".to_string(),
            vec![c.vocab_size, h],
            false,
        )];
        for i in 0..c.layers {
            let p = format!("model.layers.{i}");
            let mut add =
                |name: String, shape: Vec<usize>, norm: bool| out.push((name, shape, norm));
            add(format!("{p}.input_layernorm.weight"), vec![h], true);
            for (proj, rows) in [("q_proj", q), ("k_proj", kv), ("v_proj", kv)] {
                add(format!("{p}.self_attn.{proj}.weight"), vec![rows, h], false);
                if c.qkv_bias {
                    add(format!("{p}.self_attn.{proj}.bias"), vec![rows], false);
                }
            }
            add(format!("{p}.self_attn.o_proj.weight"), vec![h, q], false);
            if c.qk_norm {
                add(
                    format!("{p}.self_attn.q_norm.weight"),
                    vec![c.head_dim],
                    true,
                );
                add(
                    format!("{p}.self_attn.k_norm.weight"),
                    vec![c.head_dim],
                    true,
                );
            }
            add(
                format!("{p}.post_attention_layernorm.weight"),
                vec![h],
                true,
            );
            let m = c.intermediate_size;
            add(format!("{p}.mlp.gate_proj.weight"), vec![m, h], false);
            add(format!("{p}.mlp.up_proj.weight"), vec![m, h], false);
            add(format!("{p}.mlp.down_proj.weight"), vec![h, m], false);
        }
        out.push(("model.norm.weight".to_string(), vec![h], true));
        if !c.tie_embeddings {
            out.push(("lm_head.weight".to_string(), vec![c.vocab_size, h], false));
        }
        out
    }

    fn random(config: &LlamaConfig, seed: u64, device: &Device) -> BTreeMap<String, Tensor> {
        let mut map = BTreeMap::new();
        for (i, (name, shape, norm)) in weight_shapes(config).into_iter().enumerate() {
            let init = if norm {
                Init::Ones
            } else {
                Init::Normal {
                    mean: 0.0,
                    std: 0.02,
                }
            };
            let tensor = init.tensor(&shape, DType::F32, fold_seed(seed, i as u32), device);
            map.insert(name, tensor.unwrap());
        }
        map
    }

    fn model(kind: &str, dtype: DType, seed: u64, device: &Device) -> Llama {
        let config = tiny(kind);
        let weights = random(&config, seed, &Device::cpu());
        Llama::from_weights(config, weights, options(dtype), device).unwrap()
    }

    fn gpu_device() -> Option<Device> {
        #[cfg(feature = "gpu")]
        match Device::default_gpu() {
            Ok(device) => return Some(device),
            Err(error) => println!("skipping gpu test: {error}"),
        }
        None
    }

    fn tiny(model_type: &str) -> LlamaConfig {
        let text = format!(
            r#"{{"model_type":"{model_type}","hidden_size":64,"intermediate_size":96,"num_hidden_layers":2,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":16,"vocab_size":40,"rope_theta":500.0,"tie_word_embeddings":true}}"#
        );
        LlamaConfig::from_json(&serde_json::from_str::<Json>(&text).unwrap()).unwrap()
    }

    fn options(dtype: DType) -> LlamaOptions {
        LlamaOptions { dtype, context: 32 }
    }

    fn host(t: &Tensor) -> Vec<f32> {
        let value = t.to(&Device::cpu()).unwrap();
        value.to_dtype(DType::F32).unwrap().to_vec::<f32>().unwrap()
    }

    fn ids(rows: &[&[i32]], device: &Device) -> Tensor {
        let flat: Vec<i32> = rows.iter().flat_map(|r| r.iter().copied()).collect();
        Tensor::from_slice(&flat, &[rows.len(), rows[0].len()], device).unwrap()
    }

    #[test]
    fn cached_and_padded_decoding_match_the_full_pass() {
        let cpu = Device::cpu();
        for kind in ["qwen3", "qwen2", "llama"] {
            let model = model(kind, DType::F32, 7, &cpu);
            let mut want: Vec<String> = weight_shapes(&tiny(kind))
                .into_iter()
                .map(|w| w.0)
                .collect();
            want.sort();
            let mut named = names(&model);
            named.sort();
            assert_eq!(named, want, "{kind}");
            let seq = [3, 9, 27, 1, 14, 5, 33, 8];
            let full = host(&model.logits(&ids(&[&seq], &cpu)).unwrap());
            let mut cache = model.new_cache(1).unwrap();
            let mut got = Vec::new();
            for chunk in [&seq[..5], &seq[5..6], &seq[6..]] {
                let out = model.forward_cached(&ids(&[chunk], &cpu), &mut cache, false);
                got.extend(host(&out.unwrap()));
            }
            assert!(
                full.iter().zip(&got).all(|(a, b)| (a - b).abs() < 1e-4),
                "{kind}"
            );

            let short = [11, 2, 30];
            let alone = host(&model.logits(&ids(&[&short], &cpu)).unwrap());
            let mut cache = model.new_cache(2).unwrap();
            cache.set_padding(&[0, 5]).unwrap();
            let padded = [0, 0, 0, 0, 0, 11, 2, 30];
            let out = model.forward_cached(&ids(&[&seq, &padded], &cpu), &mut cache, true);
            let out = host(&out.unwrap());
            let vocab = 40;
            let last = |row: &[f32], t: usize| row[(t - 1) * vocab..t * vocab].to_vec();
            for (a, b) in out[..vocab].iter().zip(last(&full, 8)) {
                assert!((a - b).abs() < 1e-4);
            }
            for (a, b) in out[vocab..].iter().zip(last(&alone, 3)) {
                assert!((a - b).abs() < 1e-4, "{kind} padded row");
            }
        }
    }

    #[test]
    fn batched_generation_matches_one_prompt_at_a_time() {
        let mut devices = vec![Device::cpu()];
        devices.extend(gpu_device());
        let generator = Generator::new(SampleConfig {
            temperature: 0.0,
            ..SampleConfig::default()
        });
        for device in &devices {
            let model = model("qwen3", DType::F32, 11, device);
            let prompts: [&[i32]; 3] = [&[5, 17, 2, 30, 8, 1], &[12], &[7, 7, 3]];
            let alone: Vec<Vec<i32>> = prompts
                .iter()
                .map(|p| {
                    generate_batch(&model, &generator, &[p], 6, &[])
                        .unwrap()
                        .tokens[0]
                        .clone()
                })
                .collect();
            let batch = generate_batch(&model, &generator, &prompts, 6, &[]).unwrap();
            assert_eq!(batch.tokens, alone, "{device:?}");
            let stop = alone[1][2];
            let cut = generate_batch(&model, &generator, &prompts, 6, &[stop]).unwrap();
            let end = alone[1].iter().position(|&t| t == stop).unwrap() + 1;
            assert_eq!(cut.tokens[1], alone[1][..end]);
        }
    }

    #[test]
    fn device_bf16_matches_host_f32() {
        let Some(gpu) = gpu_device() else {
            return;
        };
        let cpu = Device::cpu();
        let reference = model("qwen3", DType::F32, 3, &cpu);
        let model = model("qwen3", DType::BF16, 3, &gpu);
        let seq = [3, 9, 27, 1, 14, 5, 33, 8, 19, 22, 4];
        let want = host(&reference.logits(&ids(&[&seq], &cpu)).unwrap());
        let got = host(&model.logits(&ids(&[&seq], &gpu)).unwrap());
        let worst = want
            .iter()
            .zip(&got)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(worst < 2e-2, "{worst}");
    }
}
