use numina::DType;

use super::activation::Activation;
use super::cache::KvCache;
use super::error::{NnError, NnResult};
use super::linear::Linear;
use super::module::{Module, forward_checkpointed};
use super::norm::{LayerNorm, RMSNorm};
use crate::autodiff::{Var, functional};
use crate::device::Device;
use crate::tensor::Tensor;

const MASKED: f64 = -1e9;

/// Multi-head scaled dot-product self-attention over `[batch, time, embd]` with one fused
/// query-key-value projection. [`forward`](Module::forward) lets each position attend to
/// itself and earlier ones; [`forward_with_mask`](CausalSelfAttention::forward_with_mask)
/// takes any additive mask.
pub struct CausalSelfAttention {
    qkv: Box<dyn Module>,
    proj: Box<dyn Module>,
    heads: usize,
    head_dim: usize,
    mask: Var,
    max_seq: usize,
}

impl CausalSelfAttention {
    /// Attention of `heads` heads over `embd` features for sequences up to `max_seq`
    /// long. `embd` must be a multiple of `heads`. Seeds `seed` and `seed + 2` initialise
    /// the two projections.
    pub fn new(
        embd: usize,
        heads: usize,
        max_seq: usize,
        seed: u64,
        dtype: DType,
        device: &Device,
    ) -> NnResult<CausalSelfAttention> {
        if heads == 0 || embd % heads != 0 {
            return Err(NnError::HeadsDoNotDivide { embd, heads });
        }
        let future = Tensor::triangle_mask(max_seq, max_seq, 1, false, device)?;
        let zeros = Tensor::zeros(&[max_seq, max_seq], dtype, device)?;
        Ok(CausalSelfAttention {
            qkv: Box::new(Linear::new(embd, 3 * embd, true, seed, dtype, device)?),
            proj: Box::new(Linear::new(embd, embd, true, seed + 2, dtype, device)?),
            heads,
            head_dim: embd / heads,
            mask: Var::new(future.masked_fill(&zeros, MASKED)?),
            max_seq,
        })
    }

    /// Attention over `heads` heads of width `head_dim` from existing projections: `qkv`
    /// maps `[batch, time, embd]` to `3 * heads * head_dim` features laid out as query, key
    /// and value blocks of consecutive heads, and `proj` maps the `heads * head_dim` merged
    /// features back. A tensor-parallel rank passes its share of the heads.
    pub fn with_projections(
        qkv: Box<dyn Module>,
        proj: Box<dyn Module>,
        heads: usize,
        head_dim: usize,
        max_seq: usize,
        dtype: DType,
        device: &Device,
    ) -> NnResult<CausalSelfAttention> {
        let future = Tensor::triangle_mask(max_seq, max_seq, 1, false, device)?;
        let zeros = Tensor::zeros(&[max_seq, max_seq], dtype, device)?;
        Ok(CausalSelfAttention {
            qkv,
            proj,
            heads,
            head_dim,
            mask: Var::new(future.masked_fill(&zeros, MASKED)?),
            max_seq,
        })
    }

    /// Attention with `mask` added to the scores before the softmax; it broadcasts against
    /// `[batch, heads, time, time]`.
    pub fn forward_with_mask(&self, x: &Var, mask: &Var) -> NnResult<Var> {
        self.attend(x, Some(mask))
    }

    fn compose(&self, q: &Var, k: &Var, v: &Var, mask: &Var, scale: f64) -> NnResult<Var> {
        let scores = q.matmul(&k.transpose(2, 3)?)?.mul_scalar(scale)?;
        Ok(scores.add(mask)?.softmax(3)?.matmul(v)?)
    }

    /// Queries, keys and values of `x`, each `[batch, heads, time, head_dim]`.
    fn split_heads(&self, x: &Var) -> NnResult<(Var, Var, Var)> {
        let dims = x.dims();
        let (b, t) = (dims[0], dims[1]);
        let qkv = self
            .qkv
            .forward(x)?
            .reshape(&[b, t, 3, self.heads, self.head_dim])?
            .permute(&[2, 0, 3, 1, 4])?;
        let split = |i: usize| -> NnResult<Var> { Ok(qkv.narrow(0, i, 1)?.squeeze(0)?) };
        Ok((split(0)?, split(1)?, split(2)?))
    }

    fn merge_heads(&self, attended: &Var) -> NnResult<Var> {
        let dims = attended.dims();
        let (b, t, c) = (dims[0], dims[2], dims[1] * dims[3]);
        let merged = attended
            .permute(&[0, 2, 1, 3])?
            .contiguous()?
            .reshape(&[b, t, c])?;
        self.proj.forward(&merged)
    }

    /// Attention of the `t` positions of `x` that follow the ones `cache` holds for
    /// `layer`, over all of them; the new keys and values are stored in the cache, which
    /// the caller advances once every layer has run. For inference: nothing recorded for
    /// the backward pass reaches the cached values.
    pub fn forward_cached(&self, x: &Var, cache: &mut KvCache, layer: usize) -> NnResult<Var> {
        let t = x.dims()[1];
        if cache.len() + t > self.max_seq {
            return Err(NnError::SequenceTooLong {
                len: cache.len() + t,
                max: self.max_seq,
            });
        }
        let (q, k, v) = self.split_heads(x)?;
        let (keys, values) = cache.append(layer, &k.value(), &v.value())?;
        let scale = 1.0 / (q.dims()[3] as f64).sqrt();
        let attended =
            functional::attention(&q, &Var::new(keys), &Var::new(values), None, true, scale)?;
        self.merge_heads(&attended)
    }

    /// Like [`forward_cached`](Self::forward_cached) for one position per sequence, held on
    /// the device in `pos`, attending over the whole cache under `bias` from
    /// [`KvCache::bias_at`].
    pub fn forward_at(
        &self,
        x: &Var,
        cache: &KvCache,
        layer: usize,
        pos: &Tensor,
        bias: &Tensor,
    ) -> NnResult<Var> {
        let (q, k, v) = self.split_heads(x)?;
        let (keys, values) = cache.write_at(layer, &k.value(), &v.value(), pos)?;
        let scale = 1.0 / (q.dims()[3] as f64).sqrt();
        let attended = functional::attention(
            &q,
            &Var::new(keys),
            &Var::new(values),
            Some(bias),
            false,
            scale,
        )?;
        self.merge_heads(&attended)
    }

    fn attend(&self, x: &Var, mask: Option<&Var>) -> NnResult<Var> {
        let t = x.dims()[1];
        let (q, k, v) = self.split_heads(x)?;
        let scale = 1.0 / (q.dims()[3] as f64).sqrt();
        if mask.is_none() && t > self.max_seq {
            return Err(NnError::SequenceTooLong {
                len: t,
                max: self.max_seq,
            });
        }
        let fused = functional::attention_is_fused(&q, &k);
        let attended = match mask {
            Some(mask)
                if mask.requires_grad()
                    || mask.dims() != [t, t]
                    || mask.dtype() != x.dtype()
                    || mask.device() != x.device()
                    || !fused =>
            {
                self.compose(&q, &k, &v, mask, scale)?
            }
            None if !fused => {
                let future = self.mask.narrow(0, 0, t)?.narrow(1, 0, t)?;
                self.compose(&q, &k, &v, &future, scale)?
            }
            _ => {
                let bias = mask.map(Var::value);
                functional::attention(&q, &k, &v, bias.as_ref(), mask.is_none(), scale)?
            }
        };
        self.merge_heads(&attended)
    }
}

impl Module for CausalSelfAttention {
    fn forward(&self, x: &Var) -> NnResult<Var> {
        self.attend(x, None)
    }

    fn children(&self) -> Vec<(String, &dyn Module)> {
        vec![
            ("qkv".to_string(), self.qkv.as_ref()),
            ("proj".to_string(), self.proj.as_ref()),
        ]
    }

    fn children_mut(&mut self) -> Vec<(String, &mut dyn Module)> {
        vec![
            ("qkv".to_string(), &mut *self.qkv),
            ("proj".to_string(), &mut *self.proj),
        ]
    }

    fn to(&mut self, device: &Device) -> NnResult<()> {
        self.qkv.to(device)?;
        self.proj.to(device)?;
        self.mask = Var::new(self.mask.value().to(device)?);
        Ok(())
    }
}

/// Which normalisation a [`TransformerBlock`] applies before attention and the MLP.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum BlockNorm {
    /// [`LayerNorm`] with the given epsilon.
    Layer(f64),
    /// [`RMSNorm`] with the given epsilon.
    Rms(f64),
}

impl BlockNorm {
    /// A norm layer of this kind over `dim` features.
    pub fn build(self, dim: usize, dtype: DType, device: &Device) -> NnResult<Box<dyn Module>> {
        Ok(match self {
            BlockNorm::Layer(eps) => Box::new(LayerNorm::new(dim, eps, dtype, device)?),
            BlockNorm::Rms(eps) => Box::new(RMSNorm::new(dim, eps, dtype, device)?),
        })
    }
}

/// Pre-norm transformer block: `x + attn(norm1(x))`, then `x + down(gelu(up(norm2(x))))`
/// with a hidden width of four times `embd`.
pub struct TransformerBlock {
    ln1: Box<dyn Module>,
    attn: CausalSelfAttention,
    ln2: Box<dyn Module>,
    up: Box<dyn Module>,
    down: Box<dyn Module>,
    remat: bool,
}

impl TransformerBlock {
    /// Block over `embd` features with `heads` attention heads and sequences up to
    /// `max_seq`. The linear layers are seeded with `seed`, `seed + 2`, `seed + 4` and
    /// `seed + 6`.
    pub fn new(
        embd: usize,
        heads: usize,
        max_seq: usize,
        norm: BlockNorm,
        seed: u64,
        dtype: DType,
        device: &Device,
    ) -> NnResult<TransformerBlock> {
        Ok(TransformerBlock {
            ln1: norm.build(embd, dtype, device)?,
            attn: CausalSelfAttention::new(embd, heads, max_seq, seed, dtype, device)?,
            ln2: norm.build(embd, dtype, device)?,
            up: Box::new(Linear::new(embd, 4 * embd, true, seed + 4, dtype, device)?),
            down: Box::new(Linear::new(4 * embd, embd, true, seed + 6, dtype, device)?),
            remat: false,
        })
    }

    /// Block from existing layers; `up` and `down` are the two MLP projections around the
    /// GELU.
    pub fn from_parts(
        ln1: Box<dyn Module>,
        attn: CausalSelfAttention,
        ln2: Box<dyn Module>,
        up: Box<dyn Module>,
        down: Box<dyn Module>,
    ) -> TransformerBlock {
        TransformerBlock {
            ln1,
            attn,
            ln2,
            up,
            down,
            remat: false,
        }
    }

    /// The block recomputing its activations during the backward pass instead of keeping
    /// them, when `on`; see [`forward_checkpointed`].
    pub fn with_remat(mut self, on: bool) -> TransformerBlock {
        self.remat = on;
        self
    }

    fn forward_kept(&self, x: &Var) -> NnResult<Var> {
        let x = x.add(&self.attn.forward(&self.ln1.forward(x)?)?)?;
        let hidden = Activation::Gelu.forward(&self.up.forward(&self.ln2.forward(&x)?)?)?;
        Ok(x.add(&self.down.forward(&hidden)?)?)
    }
}

impl TransformerBlock {
    /// [`forward`](Module::forward) over the positions that follow the ones `cache` holds
    /// for the attention layer `layer`.
    pub fn forward_cached(&self, x: &Var, cache: &mut KvCache, layer: usize) -> NnResult<Var> {
        let attended = self
            .attn
            .forward_cached(&self.ln1.forward(x)?, cache, layer)?;
        let x = x.add(&attended)?;
        let hidden = Activation::Gelu.forward(&self.up.forward(&self.ln2.forward(&x)?)?)?;
        Ok(x.add(&self.down.forward(&hidden)?)?)
    }

    /// Like [`forward_cached`](Self::forward_cached) at the position held in `pos`; see
    /// [`CausalSelfAttention::forward_at`].
    pub fn forward_at(
        &self,
        x: &Var,
        cache: &KvCache,
        layer: usize,
        pos: &Tensor,
        bias: &Tensor,
    ) -> NnResult<Var> {
        let attended = self
            .attn
            .forward_at(&self.ln1.forward(x)?, cache, layer, pos, bias)?;
        let x = x.add(&attended)?;
        let hidden = Activation::Gelu.forward(&self.up.forward(&self.ln2.forward(&x)?)?)?;
        Ok(x.add(&self.down.forward(&hidden)?)?)
    }
}

struct Kept<'a>(&'a TransformerBlock);

impl Module for Kept<'_> {
    fn forward(&self, x: &Var) -> NnResult<Var> {
        self.0.forward_kept(x)
    }

    fn children(&self) -> Vec<(String, &dyn Module)> {
        self.0.children()
    }
}

impl Module for TransformerBlock {
    fn forward(&self, x: &Var) -> NnResult<Var> {
        if self.remat {
            return forward_checkpointed(&Kept(self), x);
        }
        self.forward_kept(x)
    }

    fn children(&self) -> Vec<(String, &dyn Module)> {
        vec![
            ("ln1".to_string(), self.ln1.as_ref()),
            ("attn".to_string(), &self.attn),
            ("ln2".to_string(), self.ln2.as_ref()),
            ("up".to_string(), self.up.as_ref()),
            ("down".to_string(), self.down.as_ref()),
        ]
    }

    fn children_mut(&mut self) -> Vec<(String, &mut dyn Module)> {
        vec![
            ("ln1".to_string(), &mut *self.ln1),
            ("attn".to_string(), &mut self.attn),
            ("ln2".to_string(), &mut *self.ln2),
            ("up".to_string(), &mut *self.up),
            ("down".to_string(), &mut *self.down),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::autodiff::check::values;
    use crate::nn::{ModuleList, gpu_device};
    use crate::tensor::Tensor;

    fn input(seed: u64, t: usize, embd: usize, device: &Device) -> Var {
        let values = values(2 * t * embd, seed, -1.0, 1.0);
        let tensor = Tensor::from_vec(
            values.iter().map(|&v| v as f32).collect(),
            &[2, t, embd],
            device,
        );
        Var::new(tensor.unwrap())
    }

    fn host(var: &Var) -> Vec<f32> {
        var.value().to_vec::<f32>().unwrap()
    }

    #[test]
    fn remat_block_matches_kept_activations() {
        use crate::autodiff::with_no_grad;
        use crate::trace::{grad, trace};

        let cpu = Device::cpu();
        let make = |remat: bool| {
            TransformerBlock::new(8, 2, 6, BlockNorm::Layer(1e-5), 3, DType::F64, &cpu)
                .unwrap()
                .with_remat(remat)
        };
        let (kept, remat) = (make(false), make(true));
        let x = Var::parameter(input(1, 5, 8, &cpu).value().to_dtype(DType::F64).unwrap());
        let eager = |block: &TransformerBlock| {
            x.zero_grad();
            let params = block.parameter_vars();
            params.iter().for_each(Var::zero_grad);
            let out = block.forward(&x).unwrap();
            out.mul(&out)
                .unwrap()
                .mean_all()
                .unwrap()
                .backward()
                .unwrap();
            let mut grads = vec![out.value(), x.grad().unwrap()];
            grads.extend(params.iter().map(|p| p.grad().unwrap()));
            grads
        };
        let host = |ts: Vec<Tensor>| -> Vec<Vec<f64>> {
            ts.iter().map(|t| t.to_vec::<f64>().unwrap()).collect()
        };
        let (want, got) = (host(eager(&kept)), host(eager(&remat)));
        assert_eq!(want.len(), 2 + 12);
        for (w, g) in want.iter().zip(&got) {
            for (a, b) in w.iter().zip(g) {
                assert!((a - b).abs() <= 1e-12 * (1.0 + a.abs()), "{a} vs {b}");
            }
        }
        let traced = |block: &TransformerBlock| {
            let loss = |v: &[Tensor]| -> NnResult<Vec<Tensor>> {
                let out = with_no_grad(|| block.forward(&Var::new(v[0].clone())))?.value();
                Ok(vec![out.mul(&out)?.mean(&[0, 1, 2], false)?])
            };
            let (graph, _) = trace(grad(loss, &[0]), &[x.value()]).unwrap();
            (
                graph.run(&[x.value()]).unwrap()[0].to_vec::<f64>().unwrap(),
                graph,
            )
        };
        let ((want, _), (got, graph)) = (traced(&kept), traced(&remat));
        assert!(graph.nodes().iter().any(|n| n.op.name() == "remat"));
        for (a, b) in want.iter().zip(&got) {
            assert!((a - b).abs() <= 1e-12 * (1.0 + a.abs()), "{a} vs {b}");
        }
    }

    #[test]
    fn attention_is_causal_and_accepts_a_mask() {
        let cpu = Device::cpu();
        let attn = CausalSelfAttention::new(8, 2, 6, 1, DType::F32, &cpu).unwrap();
        let x = input(1, 5, 8, &cpu);
        let mut changed = host(&x);
        let last = changed.len() / 2;
        changed[last - 1] += 1.0;
        changed[2 * last - 1] += 1.0;
        let y = Var::new(Tensor::from_vec(changed, &[2, 5, 8], &cpu).unwrap());
        let (a, b) = (
            host(&attn.forward(&x).unwrap()),
            host(&attn.forward(&y).unwrap()),
        );
        let head = 4 * 8;
        assert_eq!(a[..head], b[..head]);
        assert_ne!(a[head..last], b[head..last]);

        let open = Var::new(Tensor::zeros(&[5, 5], DType::F32, &cpu).unwrap());
        let free = host(&attn.forward_with_mask(&x, &open).unwrap());
        assert_ne!(free[..head], a[..head]);
        let long = input(2, 7, 8, &cpu);
        assert!(matches!(
            attn.forward(&long),
            Err(NnError::SequenceTooLong { len: 7, max: 6 })
        ));
        assert!(matches!(
            CausalSelfAttention::new(8, 3, 6, 1, DType::F32, &cpu),
            Err(NnError::HeadsDoNotDivide { .. })
        ));
    }

    #[test]
    fn blocks_compose_into_one_state_dict_and_train() {
        let cpu = Device::cpu();
        let mut stack: ModuleList<TransformerBlock> = (0..2)
            .map(|i| TransformerBlock::new(8, 2, 6, BlockNorm::Rms(1e-5), 10 * i, DType::F32, &cpu))
            .collect::<NnResult<_>>()
            .unwrap();
        let names: Vec<String> = stack.parameters().into_iter().map(|(n, _)| n).collect();
        assert_eq!(names.len(), 2 * 10);
        assert_eq!(names[0], "0.ln1.weight");
        assert_eq!(names[1], "0.attn.qkv.weight");
        assert_eq!(names[9], "0.down.bias");
        assert_eq!(stack.state_dict().len(), names.len());

        let x = input(3, 5, 8, &cpu);
        let out = stack.forward(&x).unwrap();
        out.sum_all().unwrap().backward().unwrap();
        assert!(stack.parameter_vars().iter().all(|p| p.grad().is_some()));

        let other: ModuleList<TransformerBlock> = (0..2)
            .map(|i| TransformerBlock::new(8, 2, 6, BlockNorm::Rms(1e-5), 50 + i, DType::F32, &cpu))
            .collect::<NnResult<_>>()
            .unwrap();
        other.load_state_dict(&stack.state_dict()).unwrap();
        assert_eq!(host(&other.forward(&x).unwrap()), host(&out));
        stack.train(false);
        if let Some(gpu) = gpu_device() {
            stack.to(&gpu).unwrap();
            let moved = input(3, 5, 8, &gpu);
            let got = host(&Var::new(
                stack.forward(&moved).unwrap().value().to(&cpu).unwrap(),
            ));
            let want = host(&out);
            assert!(got.iter().zip(&want).all(|(g, w)| (g - w).abs() < 1e-3));
        }
    }

    #[test]
    fn fused_attention_matches_the_composed_module() {
        let Some(gpu) = gpu_device() else { return };
        let cpu = Device::cpu();
        let mut attn = CausalSelfAttention::new(64, 1, 40, 4, DType::BF16, &cpu).unwrap();
        let x = Var::new(
            input(5, 37, 64, &cpu)
                .value()
                .to_dtype(DType::BF16)
                .unwrap(),
        );
        let flat = |y: Var| {
            let value = y.value().to(&Device::cpu()).unwrap();
            value.to_dtype(DType::F32).unwrap().to_vec::<f32>().unwrap()
        };
        let want = flat(attn.forward(&x).unwrap());
        attn.to(&gpu).unwrap();
        let moved = Var::new(x.value().to(&gpu).unwrap());
        let got = flat(attn.forward(&moved).unwrap());
        assert!(got.iter().zip(&want).all(|(g, w)| (g - w).abs() < 5e-2));
    }

    #[test]
    fn cached_decoding_matches_a_full_forward_pass() {
        let mut devices = vec![Device::cpu()];
        devices.extend(gpu_device());
        for device in &devices {
            for (dtype, tol) in [(DType::F32, 1e-4), (DType::BF16, 6e-2)] {
                if dtype == DType::BF16 && *device == Device::cpu() {
                    continue;
                }
                let blocks: ModuleList<TransformerBlock> = (0..2)
                    .map(|i| {
                        let norm = BlockNorm::Layer(1e-5);
                        TransformerBlock::new(64, 2, 32, norm, 7 * i, dtype, device)
                    })
                    .collect::<NnResult<_>>()
                    .unwrap();
                let flat = input(8, 20, 64, &Device::cpu()).value();
                let x = Var::new(flat.to_dtype(dtype).unwrap().to(device).unwrap());
                let want = blocks.forward(&x).unwrap().value();
                let want = want
                    .to(&Device::cpu())
                    .unwrap()
                    .to_dtype(DType::F32)
                    .unwrap();
                let want = want.to_vec::<f32>().unwrap();
                let mut cache = KvCache::new(2, 2, 2, 32, 24, dtype, device).unwrap();
                let mut at = 0;
                let chunks = [12, 1, 1, 3, 1, 1, 1];
                let fixed_last = *device != Device::cpu();
                for (i, chunk) in chunks.into_iter().enumerate() {
                    let mut y = Var::new(x.value().narrow(1, at, chunk).unwrap());
                    if fixed_last && i + 1 == chunks.len() {
                        cache.fix_positions().unwrap();
                        let pos = Tensor::from_slice(&[at as i32], &[1], device).unwrap();
                        let bias = cache.bias_at(&pos).unwrap();
                        for (layer, block) in blocks.iter().enumerate() {
                            y = block.forward_at(&y, &cache, layer, &pos, &bias).unwrap();
                        }
                    } else {
                        for (layer, block) in blocks.iter().enumerate() {
                            y = block.forward_cached(&y, &mut cache, layer).unwrap();
                        }
                        cache.advance(chunk).unwrap();
                    }
                    let got = y.value().to(&Device::cpu()).unwrap();
                    let got = got.to_dtype(DType::F32).unwrap().to_vec::<f32>().unwrap();
                    for b in 0..2 {
                        for p in 0..chunk {
                            for f in 0..64 {
                                let w = want[(b * 20 + at + p) * 64 + f];
                                let g = got[(b * chunk + p) * 64 + f];
                                assert!(
                                    (g - w).abs() <= tol * (1.0 + w.abs()),
                                    "{device:?} {dtype:?}"
                                );
                            }
                        }
                    }
                    at += chunk;
                }
                let held = if fixed_last { 19 } else { 20 };
                assert_eq!(cache.len(), held);
                assert!(matches!(
                    cache.advance(6),
                    Err(NnError::CacheFull { len, .. }) if len == held
                ));
            }
        }
    }

    #[test]
    fn rms_norm_matches_the_formula() {
        let cpu = Device::cpu();
        let norm = RMSNorm::new(4, 1e-6, DType::F32, &cpu).unwrap();
        let x = Var::new(Tensor::from_vec(vec![1.0f32, 2.0, 3.0, 4.0], &[1, 4], &cpu).unwrap());
        let scale = (7.5f32 + 1e-6).sqrt().recip();
        let want: Vec<f32> = [1.0f32, 2.0, 3.0, 4.0].iter().map(|v| v * scale).collect();
        let got = host(&norm.forward(&x).unwrap());
        assert!(got.iter().zip(&want).all(|(g, w)| (g - w).abs() < 1e-5));
    }
}
