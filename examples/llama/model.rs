use std::collections::BTreeMap;

use numina::DType;

use super::config::LlamaConfig;
use super::error::{LlamaError, LlamaResult};
use crate::autodiff::{Var, functional};
use crate::device::Device;
use crate::nn::{
    CausalLm, Embedding, Init, KvCache, Linear, Lora, Module, ModuleList, NnError, NnResult,
    RMSNorm, Rope, RopeAngles, SwiGlu,
};
use crate::tensor::Tensor;

/// How a [`Llama`] is placed and sized.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LlamaOptions {
    /// Dtype of every weight and activation; weights stored otherwise are converted.
    pub dtype: DType,
    /// Longest sequence, prompt and generated tokens together, that the rotary tables
    /// and key-value caches are sized for.
    pub context: usize,
    /// Whether the loaded weights take gradients. Adapters added with
    /// [`Llama::add_lora`] always do.
    pub trainable: bool,
}

enum Projection {
    Plain(Linear),
    Adapted(Lora),
}

impl Projection {
    fn adapt(&mut self, rank: usize, alpha: f64, seed: u64) -> NnResult<()> {
        if let Projection::Plain(linear) = self {
            let base = Linear::from_parts(linear.weight().clone(), linear.bias().cloned());
            *self = Projection::Adapted(Lora::new(base, rank, alpha, seed)?);
        }
        Ok(())
    }

    fn adapters(&self) -> Vec<Var> {
        match self {
            Projection::Plain(_) => Vec::new(),
            Projection::Adapted(lora) => lora.adapters(),
        }
    }

    fn module(&self) -> &dyn Module {
        match self {
            Projection::Plain(linear) => linear,
            Projection::Adapted(lora) => lora,
        }
    }

    fn module_mut(&mut self) -> &mut dyn Module {
        match self {
            Projection::Plain(linear) => linear,
            Projection::Adapted(lora) => lora,
        }
    }
}

/// Grouped-query self-attention with rotary positions; Qwen 3 also normalises each query
/// and key head.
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
        y: Var,
        heads: usize,
        norm: Option<&RMSNorm>,
        rope: Option<&Pass<'_, '_>>,
    ) -> NnResult<Var> {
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

    fn forward(&self, x: &Var, pass: &mut Pass<'_, '_>, layer: usize) -> NnResult<Var> {
        let dims = x.dims();
        let q = self.q_proj.module().forward(x)?;
        let q = self.split(q, self.heads, self.q_norm.as_ref(), Some(pass))?;
        let k = self.k_proj.forward(x)?;
        let k = self.split(k, self.kv_heads, self.k_norm.as_ref(), Some(pass))?;
        let v = self.split(self.v_proj.module().forward(x)?, self.kv_heads, None, None)?;
        let (k, v, causal) = match &mut pass.cache {
            Slots::Append(cache) => {
                let (keys, values) = cache.append(layer, &k.value(), &v.value())?;
                (Var::new(keys), Var::new(values), true)
            }
            Slots::At(cache, pos) => {
                let (keys, values) = cache.write_at(layer, &k.value(), &v.value(), pos)?;
                (Var::new(keys), Var::new(values), false)
            }
            Slots::None => (k, v, true),
        };
        let scale = 1.0 / (self.head_dim as f64).sqrt();
        let attended = functional::attention(&q, &k, &v, pass.mask.as_ref(), causal, scale)?;
        let merged = attended.permute(&[0, 2, 1, 3])?.contiguous()?.reshape(&[
            dims[0],
            dims[1],
            self.heads * self.head_dim,
        ])?;
        self.o_proj.forward(&merged)
    }
}

impl Module for LlamaAttention {
    fn forward(&self, _x: &Var) -> NnResult<Var> {
        Err(NnError::NotStandalone {
            module: "LlamaAttention",
        })
    }

    fn children(&self) -> Vec<(String, &dyn Module)> {
        let mut out: Vec<(String, &dyn Module)> = vec![
            ("q_proj".to_string(), self.q_proj.module()),
            ("k_proj".to_string(), &self.k_proj),
            ("v_proj".to_string(), self.v_proj.module()),
            ("o_proj".to_string(), &self.o_proj),
        ];
        if let (Some(q), Some(k)) = (&self.q_norm, &self.k_norm) {
            out.push(("q_norm".to_string(), q));
            out.push(("k_norm".to_string(), k));
        }
        out
    }

    fn children_mut(&mut self) -> Vec<(String, &mut dyn Module)> {
        let mut out: Vec<(String, &mut dyn Module)> = vec![
            ("q_proj".to_string(), self.q_proj.module_mut()),
            ("k_proj".to_string(), &mut self.k_proj),
            ("v_proj".to_string(), self.v_proj.module_mut()),
            ("o_proj".to_string(), &mut self.o_proj),
        ];
        if let (Some(q), Some(k)) = (&mut self.q_norm, &mut self.k_norm) {
            out.push(("q_norm".to_string(), q));
            out.push(("k_norm".to_string(), k));
        }
        out
    }
}

/// One decoder layer: `x + attn(norm(x))`, then `x + mlp(norm(x))`.
struct LlamaBlock {
    input_layernorm: RMSNorm,
    self_attn: LlamaAttention,
    post_attention_layernorm: RMSNorm,
    mlp: SwiGlu,
}

impl LlamaBlock {
    fn forward(&self, x: &Var, pass: &mut Pass<'_, '_>, layer: usize) -> NnResult<Var> {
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

impl Module for LlamaBlock {
    fn forward(&self, _x: &Var) -> NnResult<Var> {
        Err(NnError::NotStandalone {
            module: "LlamaBlock",
        })
    }

    fn children(&self) -> Vec<(String, &dyn Module)> {
        vec![
            ("input_layernorm".to_string(), &self.input_layernorm),
            ("self_attn".to_string(), &self.self_attn),
            (
                "post_attention_layernorm".to_string(),
                &self.post_attention_layernorm,
            ),
            ("mlp".to_string(), &self.mlp),
        ]
    }

    fn children_mut(&mut self) -> Vec<(String, &mut dyn Module)> {
        vec![
            ("input_layernorm".to_string(), &mut self.input_layernorm),
            ("self_attn".to_string(), &mut self.self_attn),
            (
                "post_attention_layernorm".to_string(),
                &mut self.post_attention_layernorm,
            ),
            ("mlp".to_string(), &mut self.mlp),
        ]
    }
}

struct LlamaBody {
    embed_tokens: Embedding,
    layers: ModuleList<LlamaBlock>,
    norm: RMSNorm,
}

impl Module for LlamaBody {
    fn forward(&self, _x: &Var) -> NnResult<Var> {
        Err(NnError::NotStandalone {
            module: "LlamaBody",
        })
    }

    fn children(&self) -> Vec<(String, &dyn Module)> {
        vec![
            ("embed_tokens".to_string(), &self.embed_tokens),
            ("layers".to_string(), &self.layers),
            ("norm".to_string(), &self.norm),
        ]
    }

    fn children_mut(&mut self) -> Vec<(String, &mut dyn Module)> {
        vec![
            ("embed_tokens".to_string(), &mut self.embed_tokens),
            ("layers".to_string(), &mut self.layers),
            ("norm".to_string(), &mut self.norm),
        ]
    }
}

enum Slots<'c> {
    None,
    Append(&'c mut KvCache),
    At(&'c KvCache, &'c Tensor),
}

struct Pass<'r, 'c> {
    rope: &'r Rope,
    angles: RopeAngles,
    cache: Slots<'c>,
    mask: Option<Tensor>,
}

/// A Llama-family decoder with Hugging Face parameter names, so its state dict reads and
/// writes the same safetensors layout.
pub struct Llama {
    model: LlamaBody,
    lm_head: Option<Linear>,
    rope: Rope,
    config: LlamaConfig,
    options: LlamaOptions,
    device: Device,
}

struct Weights {
    map: BTreeMap<String, Tensor>,
    options: LlamaOptions,
    device: Device,
}

impl Weights {
    fn take(&mut self, name: &str, shape: &[usize]) -> LlamaResult<Var> {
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
        let tensor = if tensor.dtype() == self.options.dtype {
            tensor
        } else {
            tensor.to_dtype(self.options.dtype)?
        };
        Ok(Var::leaf(tensor, self.options.trainable))
    }

    fn linear(&mut self, name: &str, out: usize, inp: usize, bias: bool) -> LlamaResult<Linear> {
        let weight = self.take(&format!("{name}.weight"), &[out, inp])?;
        let bias = if bias {
            Some(self.take(&format!("{name}.bias"), &[out])?)
        } else {
            None
        };
        Ok(Linear::from_parts(weight, bias))
    }

    fn norm(&mut self, name: &str, dim: usize, eps: f64) -> LlamaResult<RMSNorm> {
        let weight = self.take(&format!("{name}.weight"), &[dim])?;
        Ok(RMSNorm::from_weight(weight, eps).with_f32_statistics())
    }
}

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
        let mut add = |name: String, shape: Vec<usize>, norm: bool| out.push((name, shape, norm));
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
        let mut layers = ModuleList::new();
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
            let mlp = SwiGlu::from_parts(
                w.linear(&format!("{p}.mlp.gate_proj"), m, h, false)?,
                w.linear(&format!("{p}.mlp.up_proj"), m, h, false)?,
                w.linear(&format!("{p}.mlp.down_proj"), h, m, false)?,
            );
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
            model: LlamaBody {
                embed_tokens: Embedding::from_weight(embed),
                layers,
                norm,
            },
            lm_head,
            rope,
            config,
            options,
            device: device.clone(),
        })
    }

    /// Model of `config` with random weights: projections and embeddings normal with
    /// standard deviation `0.02`, norm scales one.
    pub fn random(
        config: LlamaConfig,
        options: LlamaOptions,
        seed: u64,
        device: &Device,
    ) -> LlamaResult<Llama> {
        let mut map = BTreeMap::new();
        for (i, (name, shape, norm)) in weight_shapes(&config).into_iter().enumerate() {
            let init = if norm {
                Init::Ones
            } else {
                Init::Normal {
                    mean: 0.0,
                    std: 0.02,
                }
            };
            let tensor = init.tensor(&shape, options.dtype, seed + i as u64, device)?;
            map.insert(name, tensor);
        }
        Llama::from_weights(config, map, options, device)
    }

    pub fn config(&self) -> &LlamaConfig {
        &self.config
    }

    pub fn options(&self) -> &LlamaOptions {
        &self.options
    }

    /// Wrap every query and value projection in a [`Lora`] adapter of `rank` and scale
    /// `alpha / rank`, seeded from `seed`.
    pub fn add_lora(&mut self, rank: usize, alpha: f64, seed: u64) -> NnResult<()> {
        for (i, block) in self.model.layers.iter_mut().enumerate() {
            let s = seed.wrapping_add(4 * i as u64);
            block.self_attn.q_proj.adapt(rank, alpha, s)?;
            block.self_attn.v_proj.adapt(rank, alpha, s + 2)?;
        }
        Ok(())
    }

    /// Trainable adapter weights added by [`add_lora`](Llama::add_lora).
    pub fn lora_parameters(&self) -> Vec<Var> {
        self.model
            .layers
            .iter()
            .flat_map(|b| {
                let mut out = b.self_attn.q_proj.adapters();
                out.extend(b.self_attn.v_proj.adapters());
                out
            })
            .collect()
    }

    /// Fold every adapter into its projection's weight.
    pub fn merge_lora(&mut self) -> NnResult<()> {
        for block in self.model.layers.iter_mut() {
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

    fn run(&self, ids: &Tensor, mut pass: Pass<'_, '_>, last_only: bool) -> NnResult<Var> {
        let t = ids.dims().get(1).copied().unwrap_or(0);
        let mut x = self.model.embed_tokens.lookup(ids)?;
        for (layer, block) in self.model.layers.iter().enumerate() {
            x = block.forward(&x, &mut pass, layer)?;
        }
        let x = if last_only && t > 1 {
            x.narrow(1, t - 1, 1)?
        } else {
            x
        };
        let x = self.model.norm.forward(&x)?;
        match &self.lm_head {
            Some(head) => head.forward(&x),
            None => Ok(functional::linear(
                &x,
                self.model.embed_tokens.weight(),
                None,
            )?),
        }
    }

    /// Logits `[batch, time, vocab]` of the `I32` ids `[batch, time]`, each row starting at
    /// position zero, with no cache. Gradients reach every trainable weight.
    pub fn logits(&self, ids: &Tensor) -> NnResult<Var> {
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
}

impl CausalLm for Llama {
    fn new_cache(&self, batch: usize) -> NnResult<KvCache> {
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

    fn forward_cached(&self, ids: &Tensor, cache: &mut KvCache, last_only: bool) -> NnResult<Var> {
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

    fn forward_at(&self, ids: &Tensor, pos: &Tensor, cache: &KvCache) -> NnResult<Var> {
        let pass = Pass {
            rope: &self.rope,
            angles: self.rope.angles_at(&cache.positions_at(pos)?)?,
            mask: Some(cache.bias_at(pos)?),
            cache: Slots::At(cache, pos),
        };
        self.run(ids, pass, false)
    }

    fn device(&self) -> Device {
        self.device.clone()
    }
}

impl Module for Llama {
    /// `x` holds `I32` ids `[batch, time]`; gives logits as [`Llama::logits`].
    fn forward(&self, x: &Var) -> NnResult<Var> {
        self.logits(&x.value())
    }

    fn children(&self) -> Vec<(String, &dyn Module)> {
        let mut out: Vec<(String, &dyn Module)> = vec![("model".to_string(), &self.model)];
        if let Some(head) = &self.lm_head {
            out.push(("lm_head".to_string(), head));
        }
        out
    }

    fn children_mut(&mut self) -> Vec<(String, &mut dyn Module)> {
        let mut out: Vec<(String, &mut dyn Module)> = vec![("model".to_string(), &mut self.model)];
        if let Some(head) = &mut self.lm_head {
            out.push(("lm_head".to_string(), head));
        }
        out
    }

    fn to(&mut self, device: &Device) -> NnResult<()> {
        self.model.to(device)?;
        if let Some(head) = &mut self.lm_head {
            head.to(device)?;
        }
        self.rope.to(device)?;
        self.device = device.clone();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::autodiff::no_grad;
    use crate::json::Json;
    use crate::nn::{generate, generate_batch, gpu_device};
    use crate::tensor::SampleParams;

    fn tiny(model_type: &str) -> LlamaConfig {
        let text = format!(
            r#"{{"model_type":"{model_type}","hidden_size":64,"intermediate_size":96,"num_hidden_layers":2,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":16,"vocab_size":40,"rope_theta":500.0,"tie_word_embeddings":true}}"#
        );
        LlamaConfig::from_json(&Json::parse(&text).unwrap()).unwrap()
    }

    fn options(dtype: DType) -> LlamaOptions {
        LlamaOptions {
            dtype,
            context: 32,
            trainable: false,
        }
    }

    fn host(var: &Var) -> Vec<f32> {
        let value = var.value().to(&Device::cpu()).unwrap();
        value.to_dtype(DType::F32).unwrap().to_vec::<f32>().unwrap()
    }

    fn ids(rows: &[&[i32]], device: &Device) -> Tensor {
        let flat: Vec<i32> = rows.iter().flat_map(|r| r.iter().copied()).collect();
        Tensor::from_slice(&flat, &[rows.len(), rows[0].len()], device).unwrap()
    }

    #[test]
    fn cached_and_padded_decoding_match_the_full_pass() {
        let _guard = no_grad();
        let cpu = Device::cpu();
        for kind in ["qwen3", "qwen2", "llama"] {
            let model = Llama::random(tiny(kind), options(DType::F32), 7, &cpu).unwrap();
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
        let greedy = SampleParams {
            temperature: 0.0,
            ..SampleParams::default()
        };
        for device in &devices {
            let model = Llama::random(tiny("qwen3"), options(DType::F32), 11, device).unwrap();
            let prompts: [&[i32]; 3] = [&[5, 17, 2, 30, 8, 1], &[12], &[7, 7, 3]];
            let alone: Vec<Vec<i32>> = prompts
                .iter()
                .map(|p| generate(&model, p, 6, &greedy).unwrap().tokens)
                .collect();
            let batch = generate_batch(&model, &prompts, 6, &greedy, &[]).unwrap();
            assert_eq!(batch.tokens, alone, "{device:?}");
            let stop = alone[1][2];
            let cut = generate_batch(&model, &prompts, 6, &greedy, &[stop]).unwrap();
            let end = alone[1].iter().position(|&t| t == stop).unwrap() + 1;
            assert_eq!(cut.tokens[1], alone[1][..end]);
        }
    }

    #[test]
    fn device_bf16_matches_host_f32() {
        let Some(gpu) = gpu_device() else {
            return;
        };
        let _guard = no_grad();
        let cpu = Device::cpu();
        let reference = Llama::random(tiny("qwen3"), options(DType::F32), 3, &cpu).unwrap();
        let mut weights = BTreeMap::new();
        for (name, var) in reference.parameters() {
            weights.insert(name, var.value());
        }
        let model = Llama::from_weights(tiny("qwen3"), weights, options(DType::BF16), &gpu);
        let model = model.unwrap();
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
