use std::hash::{Hash, Hasher};
use std::slice::from_ref;

use numina::DType;

use super::activation::Activation;
use super::cache::KvCache;
use super::error::{NnError, NnResult};
use super::functional;
use super::init::fold_seed;
use super::linear::Linear;
use super::module::Module;
use super::norm::{LayerNorm, RmsNorm};
use crate::device::Device;
use crate::tensor::{AttentionConfig, AttentionPath, Tensor};
use crate::trace::remat;
use crate::tree::{Tree, TreeResult, join};

/// Multi-head scaled dot-product self-attention over `[batch, time, embd]` with one fused
/// query-key-value projection. [`forward`](Module::forward) lets each position attend to
/// itself and earlier ones; [`forward_with_mask`](CausalSelfAttention::forward_with_mask)
/// takes any additive mask.
///
/// `qkv` maps `[batch, time, embd]` to `3 * heads * head_dim` features laid out as query,
/// key and value blocks of consecutive heads, and `proj` maps the `heads * head_dim`
/// merged features back; a tensor-parallel rank holds its share of the heads. `path`
/// picks how [`functional::attention`] computes the scores.
pub struct CausalSelfAttention {
    pub qkv: Box<dyn Module>,
    pub proj: Box<dyn Module>,
    pub heads: usize,
    pub head_dim: usize,
    pub max_seq: usize,
    pub path: AttentionPath,
}

impl CausalSelfAttention {
    /// Attention of `heads` heads over `embd` features for sequences up to `max_seq`
    /// long. `embd` must be a multiple of `heads`. Each projection is
    /// seeded with its own [`fold_seed`] of `seed`.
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
        Ok(CausalSelfAttention {
            qkv: Box::new(Linear::new(
                embd,
                3 * embd,
                true,
                fold_seed(seed, 0),
                dtype,
                device,
            )?),
            proj: Box::new(Linear::new(
                embd,
                embd,
                true,
                fold_seed(seed, 1),
                dtype,
                device,
            )?),
            heads,
            head_dim: embd / heads,
            max_seq,
            path: AttentionPath::default(),
        })
    }

    /// Attention with `mask` added to the scores before the softmax; it broadcasts against
    /// `[batch, heads, time, time]`. A `[time, time]` mask of the input's dtype and device
    /// goes through [`functional::attention`]; any other is added to composed scores.
    pub fn forward_with_mask(&self, x: &Tensor, mask: &Tensor) -> NnResult<Tensor> {
        self.attend(x, Some(mask))
    }

    fn compose(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        mask: &Tensor,
        scale: f64,
    ) -> NnResult<Tensor> {
        let scores = q.matmul(&k.transpose(2, 3)?)?.mul_scalar(scale)?;
        Ok(scores.add(mask)?.softmax(3)?.matmul(v)?)
    }

    /// Queries, keys and values of `x`, each `[batch, heads, time, head_dim]`.
    fn split_heads(&self, x: &Tensor) -> NnResult<(Tensor, Tensor, Tensor)> {
        let (b, t) = (x.dims()[0], x.dims()[1]);
        let qkv = self
            .qkv
            .forward(x)?
            .reshape(&[b, t, 3, self.heads, self.head_dim])?
            .permute(&[2, 0, 3, 1, 4])?;
        let split = |i: usize| -> NnResult<Tensor> { Ok(qkv.narrow(0, i, 1)?.squeeze(0)?) };
        Ok((split(0)?, split(1)?, split(2)?))
    }

    fn merge_heads(&self, attended: &Tensor) -> NnResult<Tensor> {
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
    /// the caller advances once every layer has run. For inference.
    pub fn forward_cached(
        &self,
        x: &Tensor,
        cache: &mut KvCache,
        layer: usize,
    ) -> NnResult<Tensor> {
        let t = x.dims()[1];
        if cache.len() + t > self.max_seq {
            return Err(NnError::SequenceTooLong {
                len: cache.len() + t,
                max: self.max_seq,
            });
        }
        let (q, k, v) = self.split_heads(x)?;
        let (keys, values) = cache.append(layer, &k, &v)?;
        let config = AttentionConfig {
            causal: true,
            path: self.path,
            ..AttentionConfig::default()
        };
        let attended = functional::attention(&q, &keys, &values, &config)?;
        self.merge_heads(&attended)
    }

    /// Like [`forward_cached`](Self::forward_cached) for positions stored from the one held
    /// on the device in `pos` with [`KvCache::write_at`], attending over the first
    /// `lengths` positions of the cache, `pos` plus the new ones, under the additive
    /// `mask` if given, such as [`KvCache::padding_bias`]. Shapes do not depend on the
    /// position, so one jitted step serves every position.
    pub fn forward_at(
        &self,
        x: &Tensor,
        cache: &mut KvCache,
        layer: usize,
        pos: &Tensor,
        lengths: &Tensor,
        mask: Option<&Tensor>,
    ) -> NnResult<Tensor> {
        let (q, k, v) = self.split_heads(x)?;
        let (keys, values) = cache.write_at(layer, &k, &v, pos)?;
        let config = AttentionConfig {
            causal: true,
            mask,
            lengths: Some(lengths),
            path: self.path,
            ..AttentionConfig::default()
        };
        let attended = functional::attention(&q, &keys, &values, &config)?;
        self.merge_heads(&attended)
    }

    fn attend(&self, x: &Tensor, mask: Option<&Tensor>) -> NnResult<Tensor> {
        let t = x.dims()[1];
        let (q, k, v) = self.split_heads(x)?;
        let scale = 1.0 / (q.dims()[3] as f64).sqrt();
        if mask.is_none() && t > self.max_seq {
            return Err(NnError::SequenceTooLong {
                len: t,
                max: self.max_seq,
            });
        }
        let attended = match mask {
            Some(mask)
                if mask.dims() != [t, t]
                    || mask.dtype() != x.dtype()
                    || mask.device() != x.device() =>
            {
                self.compose(&q, &k, &v, mask, scale)?
            }
            _ => {
                let config = AttentionConfig {
                    causal: mask.is_none(),
                    scale: Some(scale),
                    mask,
                    path: self.path,
                    ..AttentionConfig::default()
                };
                functional::attention(&q, &k, &v, &config)?
            }
        };
        self.merge_heads(&attended)
    }
}

impl Tree for CausalSelfAttention {
    fn leaves(&self, out: &mut Vec<Tensor>) {
        self.qkv.leaves(out);
        self.proj.leaves(out);
    }

    fn rebuild(&self, leaves: &mut dyn Iterator<Item = Tensor>) -> TreeResult<CausalSelfAttention> {
        Ok(CausalSelfAttention {
            qkv: self.qkv.rebuild(leaves)?,
            proj: self.proj.rebuild(leaves)?,
            heads: self.heads,
            head_dim: self.head_dim,
            max_seq: self.max_seq,
            path: self.path,
        })
    }

    fn names(&self, prefix: &str, out: &mut Vec<String>) {
        self.qkv.names(&join(prefix, "qkv"), out);
        self.proj.names(&join(prefix, "proj"), out);
    }

    fn statics(&self, mut state: &mut dyn Hasher) {
        self.qkv.statics(state);
        self.proj.statics(state);
        self.heads.hash(&mut state);
        self.head_dim.hash(&mut state);
        self.max_seq.hash(&mut state);
        self.path.hash(&mut state);
    }
}

impl Module for CausalSelfAttention {
    fn forward(&self, x: &Tensor) -> NnResult<Tensor> {
        self.attend(x, None)
    }
}

/// Which normalisation a [`TransformerBlock`] applies before attention and the MLP.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum BlockNorm {
    /// [`LayerNorm`] with the given epsilon.
    Layer(f64),
    /// [`RmsNorm`] with the given epsilon.
    Rms(f64),
}

impl BlockNorm {
    /// A norm layer of this kind over `dim` features.
    pub fn build(self, dim: usize, dtype: DType, device: &Device) -> NnResult<Box<dyn Module>> {
        Ok(match self {
            BlockNorm::Layer(eps) => Box::new(LayerNorm::new(dim, eps, dtype, device)?),
            BlockNorm::Rms(eps) => Box::new(RmsNorm::new(dim, eps, dtype, device)?),
        })
    }
}

/// Pre-norm transformer block: `x + attn(ln1(x))`, then `x + down(gelu(up(ln2(x))))`.
/// With `remat` it recomputes its activations during the backward pass instead of
/// keeping them; see [`remat`].
pub struct TransformerBlock {
    pub ln1: Box<dyn Module>,
    pub attn: CausalSelfAttention,
    pub ln2: Box<dyn Module>,
    pub up: Box<dyn Module>,
    pub down: Box<dyn Module>,
    pub remat: bool,
}

impl TransformerBlock {
    /// Block over `embd` features with `heads` attention heads, sequences up to `max_seq`
    /// and a hidden width of four times `embd`. Each sublayer is seeded with its
    /// own [`fold_seed`] of `seed`.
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
            attn: CausalSelfAttention::new(
                embd,
                heads,
                max_seq,
                fold_seed(seed, 0),
                dtype,
                device,
            )?,
            ln2: norm.build(embd, dtype, device)?,
            up: Box::new(Linear::new(
                embd,
                4 * embd,
                true,
                fold_seed(seed, 1),
                dtype,
                device,
            )?),
            down: Box::new(Linear::new(
                4 * embd,
                embd,
                true,
                fold_seed(seed, 2),
                dtype,
                device,
            )?),
            remat: false,
        })
    }

    fn mlp(&self, x: &Tensor) -> NnResult<Tensor> {
        let hidden = Activation::Gelu.forward(&self.up.forward(&self.ln2.forward(x)?)?)?;
        Ok(x.add(&self.down.forward(&hidden)?)?)
    }

    fn forward_kept(&self, x: &Tensor) -> NnResult<Tensor> {
        let x = x.add(&self.attn.forward(&self.ln1.forward(x)?)?)?;
        self.mlp(&x)
    }

    /// [`forward`](Module::forward) over the positions that follow the ones `cache` holds
    /// for the attention layer `layer`.
    pub fn forward_cached(
        &self,
        x: &Tensor,
        cache: &mut KvCache,
        layer: usize,
    ) -> NnResult<Tensor> {
        let attended = self
            .attn
            .forward_cached(&self.ln1.forward(x)?, cache, layer)?;
        self.mlp(&x.add(&attended)?)
    }

    /// Like [`forward_cached`](Self::forward_cached) at the position held in `pos`; see
    /// [`CausalSelfAttention::forward_at`].
    pub fn forward_at(
        &self,
        x: &Tensor,
        cache: &mut KvCache,
        layer: usize,
        pos: &Tensor,
        lengths: &Tensor,
        mask: Option<&Tensor>,
    ) -> NnResult<Tensor> {
        let attended =
            self.attn
                .forward_at(&self.ln1.forward(x)?, cache, layer, pos, lengths, mask)?;
        self.mlp(&x.add(&attended)?)
    }
}

impl Tree for TransformerBlock {
    fn leaves(&self, out: &mut Vec<Tensor>) {
        self.ln1.leaves(out);
        self.attn.leaves(out);
        self.ln2.leaves(out);
        self.up.leaves(out);
        self.down.leaves(out);
    }

    fn rebuild(&self, leaves: &mut dyn Iterator<Item = Tensor>) -> TreeResult<TransformerBlock> {
        Ok(TransformerBlock {
            ln1: self.ln1.rebuild(leaves)?,
            attn: self.attn.rebuild(leaves)?,
            ln2: self.ln2.rebuild(leaves)?,
            up: self.up.rebuild(leaves)?,
            down: self.down.rebuild(leaves)?,
            remat: self.remat,
        })
    }

    fn names(&self, prefix: &str, out: &mut Vec<String>) {
        self.ln1.names(&join(prefix, "ln1"), out);
        self.attn.names(&join(prefix, "attn"), out);
        self.ln2.names(&join(prefix, "ln2"), out);
        self.up.names(&join(prefix, "up"), out);
        self.down.names(&join(prefix, "down"), out);
    }

    fn statics(&self, mut state: &mut dyn Hasher) {
        self.ln1.statics(state);
        self.attn.statics(state);
        self.ln2.statics(state);
        self.up.statics(state);
        self.down.statics(state);
        self.remat.hash(&mut state);
    }
}

impl Module for TransformerBlock {
    fn forward(&self, x: &Tensor) -> NnResult<Tensor> {
        if self.remat {
            let run = remat(|xs: &[Tensor]| -> NnResult<Vec<Tensor>> {
                Ok(vec![self.forward_kept(&xs[0])?])
            });
            return Ok(run(from_ref(x))?.remove(0));
        }
        self.forward_kept(x)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::autodiff::check::values;
    use crate::nn::gpu_device;
    use crate::trace::{trace, value_and_grad};
    use crate::tree::{from_leaves, leaves, map, names};

    fn input(seed: u64, t: usize, embd: usize, device: &Device) -> Tensor {
        let values = values(2 * t * embd, seed, -1.0, 1.0);
        let tensor = Tensor::from_vec(
            values.iter().map(|&v| v as f32).collect(),
            &[2, t, embd],
            device,
        );
        tensor.unwrap()
    }

    fn host(t: &Tensor) -> Vec<f32> {
        t.to(&Device::cpu()).unwrap().to_vec::<f32>().unwrap()
    }

    fn moved<T: Tree>(tree: &T, device: &Device) -> T {
        map(tree, |t| -> NnResult<Tensor> { Ok(t.to(device)?) }).unwrap()
    }

    fn square_mean(block: &TransformerBlock, x: &Tensor) -> NnResult<Tensor> {
        let out = block.forward(x)?;
        Ok(out.mul(&out)?.mean_all()?)
    }

    #[test]
    fn remat_block_matches_kept_activations() {
        let cpu = Device::cpu();
        let make = |remat: bool| {
            let mut block =
                TransformerBlock::new(8, 2, 6, BlockNorm::Layer(1e-5), 3, DType::F64, &cpu)
                    .unwrap();
            block.remat = remat;
            block
        };
        let (kept, remat) = (make(false), make(true));
        let x = input(1, 5, 8, &cpu).to_dtype(DType::F64).unwrap();
        let eager = |block: &TransformerBlock| {
            let params = (from_leaves(block, leaves(block)).unwrap(), x.clone());
            let loss = |(b, x): &(TransformerBlock, Tensor), (): &()| square_mean(b, x);
            let (value, grads) = value_and_grad(loss)(&params, &()).unwrap();
            let mut all = vec![value];
            all.extend(leaves(&grads));
            all.iter()
                .map(|t| t.to_vec::<f64>().unwrap())
                .collect::<Vec<_>>()
        };
        let (want, got) = (eager(&kept), eager(&remat));
        assert_eq!(want.len(), 2 + 12);
        for (w, g) in want.iter().zip(&got) {
            for (a, b) in w.iter().zip(g) {
                assert!((a - b).abs() <= 1e-12 * (1.0 + a.abs()), "{a} vs {b}");
            }
        }
        let (with_grad, _) = trace(
            |v: &[Tensor]| -> NnResult<Vec<Tensor>> {
                let (_, g) =
                    value_and_grad(|x: &Tensor, (): &()| square_mean(&remat, x))(&v[0], &())?;
                Ok(vec![g])
            },
            from_ref(&x),
        )
        .unwrap();
        assert!(with_grad.nodes().iter().any(|n| n.op.name() == "remat"));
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
        let y = Tensor::from_vec(changed, &[2, 5, 8], &cpu).unwrap();
        let (a, b) = (
            host(&attn.forward(&x).unwrap()),
            host(&attn.forward(&y).unwrap()),
        );
        let head = 4 * 8;
        assert_eq!(a[..head], b[..head]);
        assert_ne!(a[head..last], b[head..last]);

        let open = Tensor::zeros(&[5, 5], DType::F32, &cpu).unwrap();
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
    fn blocks_compose_into_one_tree_and_train() {
        let cpu = Device::cpu();
        let stack: Vec<TransformerBlock> = (0..2)
            .map(|i| TransformerBlock::new(8, 2, 6, BlockNorm::Rms(1e-5), 10 * i, DType::F32, &cpu))
            .collect::<NnResult<_>>()
            .unwrap();
        let named = names(&stack);
        assert_eq!(named.len(), 2 * 10);
        assert_eq!(named[0], "0.ln1.weight");
        assert_eq!(named[1], "0.attn.qkv.weight");
        assert_eq!(named[9], "0.down.bias");

        let x = input(3, 5, 8, &cpu);
        let out = stack.forward(&x).unwrap();
        let (_, grads) = value_and_grad(|s: &Vec<TransformerBlock>, x: &Tensor| {
            Ok::<_, NnError>(s.forward(x)?.sum_all()?)
        })(&stack, &x)
        .unwrap();
        assert!(
            leaves(&grads).iter().all(|g| g
                .abs()
                .unwrap()
                .sum_all()
                .unwrap()
                .item::<f32>()
                .unwrap()
                > 0.0)
        );

        let other: Vec<TransformerBlock> = (0..2)
            .map(|i| TransformerBlock::new(8, 2, 6, BlockNorm::Rms(1e-5), 50 + i, DType::F32, &cpu))
            .collect::<NnResult<_>>()
            .unwrap();
        let other = from_leaves(&other, leaves(&stack)).unwrap();
        assert_eq!(host(&other.forward(&x).unwrap()), host(&out));
        if let Some(gpu) = gpu_device() {
            let on_gpu = moved(&stack, &gpu);
            let got = host(&on_gpu.forward(&x.to(&gpu).unwrap()).unwrap());
            let want = host(&out);
            assert!(got.iter().zip(&want).all(|(g, w)| (g - w).abs() < 1e-3));
        }
    }

    #[test]
    fn fused_attention_matches_the_composed_module() {
        let Some(gpu) = gpu_device() else { return };
        let cpu = Device::cpu();
        let attn = CausalSelfAttention::new(64, 1, 40, 4, DType::BF16, &cpu).unwrap();
        let x = input(5, 37, 64, &cpu).to_dtype(DType::BF16).unwrap();
        let flat = |y: Tensor| {
            let value = y.to(&Device::cpu()).unwrap();
            value.to_dtype(DType::F32).unwrap().to_vec::<f32>().unwrap()
        };
        let want = flat(attn.forward(&x).unwrap());
        let attn = moved(&attn, &gpu);
        let got = flat(attn.forward(&x.to(&gpu).unwrap()).unwrap());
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
                let blocks: Vec<TransformerBlock> = (0..2)
                    .map(|i| {
                        let norm = BlockNorm::Layer(1e-5);
                        TransformerBlock::new(64, 2, 32, norm, 7 * i, dtype, device)
                    })
                    .collect::<NnResult<_>>()
                    .unwrap();
                let flat = input(8, 20, 64, &Device::cpu());
                let x = flat.to_dtype(dtype).unwrap().to(device).unwrap();
                let want = blocks.forward(&x).unwrap();
                let want = want
                    .to(&Device::cpu())
                    .unwrap()
                    .to_dtype(DType::F32)
                    .unwrap();
                let want = want.to_vec::<f32>().unwrap();
                let mut cache = KvCache::new(2, 2, 2, 32, 24, dtype, device).unwrap();
                let mut at = 0;
                let chunks = [12, 1, 1, 3, 1, 1, 1];
                for (i, chunk) in chunks.into_iter().enumerate() {
                    let mut y = x.narrow(1, at, chunk).unwrap();
                    if i >= 4 {
                        let pos = Tensor::from_slice(&[at as i32], &[1], device).unwrap();
                        let lengths = Tensor::from_slice(&[(at + 1) as i32], &[1], device);
                        let lengths = lengths.unwrap();
                        for (layer, block) in blocks.iter().enumerate() {
                            y = block
                                .forward_at(&y, &mut cache, layer, &pos, &lengths, None)
                                .unwrap();
                        }
                    } else {
                        for (layer, block) in blocks.iter().enumerate() {
                            y = block.forward_cached(&y, &mut cache, layer).unwrap();
                        }
                        cache.advance(chunk).unwrap();
                    }
                    let got = y.to(&Device::cpu()).unwrap();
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
                assert_eq!(cache.len(), 17);
                assert!(matches!(
                    cache.advance(8),
                    Err(NnError::CacheFull { len: 17, .. })
                ));
            }
        }
    }

    #[test]
    fn rms_norm_matches_the_formula() {
        let cpu = Device::cpu();
        let norm = RmsNorm::new(4, 1e-6, DType::F32, &cpu).unwrap();
        let x = Tensor::from_vec(vec![1.0f32, 2.0, 3.0, 4.0], &[1, 4], &cpu).unwrap();
        let scale = (7.5f32 + 1e-6).sqrt().recip();
        let want: Vec<f32> = [1.0f32, 2.0, 3.0, 4.0].iter().map(|v| v * scale).collect();
        let got = host(&norm.forward(&x).unwrap());
        assert!(got.iter().zip(&want).all(|(g, w)| (g - w).abs() < 1e-5));
    }
}
