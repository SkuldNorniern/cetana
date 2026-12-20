use std::sync::atomic::{AtomicUsize, Ordering};

use numina::DType;

use super::error::{NnError, NnResult};
use crate::device::Device;
use crate::tensor::Tensor;

const MASKED: f64 = -1e30;

#[derive(Debug)]
struct LayerKv {
    k: Option<Tensor>,
    v: Option<Tensor>,
}

/// Keys and values of the positions a decoder has already seen, one pair per attention
/// layer. On a device each pair is allocated once for `max_seq` positions and new ones are
/// copied in place, so decoding allocates nothing per token; on the host the pair grows by
/// concatenation.
#[derive(Debug)]
pub struct KvCache {
    layers: Vec<LayerKv>,
    len: usize,
    max_seq: usize,
    shape: [usize; 3],
    dtype: DType,
    in_place: bool,
    /// Additive attention bias over all positions once fixed: zero where cached.
    bias: Option<Tensor>,
    /// Leading positions fixed-position steps attend over.
    window: AtomicUsize,
    device: Device,
    pad: Vec<usize>,
    offsets: Option<(Tensor, Tensor)>,
}

impl KvCache {
    /// Cache for `layers` attention layers over `batch` sequences of `heads` heads of
    /// `head_dim` features, holding up to `max_seq` positions.
    pub fn new(
        layers: usize,
        batch: usize,
        heads: usize,
        head_dim: usize,
        max_seq: usize,
        dtype: DType,
        device: &Device,
    ) -> NnResult<KvCache> {
        let on_device = *device != Device::cpu();
        let mut slots = Vec::with_capacity(layers);
        for _ in 0..layers {
            let (k, v) = if on_device {
                let dims = [batch, heads, max_seq, head_dim];
                (
                    Some(Tensor::zeros(&dims, dtype, device)?),
                    Some(Tensor::zeros(&dims, dtype, device)?),
                )
            } else {
                (None, None)
            };
            slots.push(LayerKv { k, v });
        }
        Ok(KvCache {
            layers: slots,
            len: 0,
            max_seq,
            shape: [batch, heads, head_dim],
            dtype,
            in_place: on_device,
            bias: None,
            window: AtomicUsize::new(max_seq),
            device: device.clone(),
            pad: vec![0; batch],
            offsets: None,
        })
    }

    /// Positions held by every layer.
    pub fn len(&self) -> usize {
        self.len
    }

    /// True before the first position is cached.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Most positions the cache can hold.
    pub fn max_seq(&self) -> usize {
        self.max_seq
    }

    /// Number of attention layers.
    pub fn layers(&self) -> usize {
        self.layers.len()
    }

    /// Number of sequences.
    pub fn batch(&self) -> usize {
        self.shape[0]
    }

    /// Left padding of each sequence: its first `pad[row]` positions are filler that no
    /// position attends to, and its real positions count from zero after them.
    pub fn set_padding(&mut self, pad: &[usize]) -> NnResult<()> {
        if pad.len() != self.batch() {
            return Err(NnError::PaddingRows {
                rows: pad.len(),
                batch: self.batch(),
            });
        }
        self.pad = pad.to_vec();
        Ok(())
    }

    /// Left padding of each sequence.
    pub fn padding(&self) -> &[usize] {
        &self.pad
    }

    /// `I32` positions `[batch, t]` of the next `t` positions of each sequence, counted
    /// from its first real one.
    pub fn positions(&self, t: usize) -> NnResult<Tensor> {
        let mut ids = Vec::with_capacity(self.batch() * t);
        for &pad in &self.pad {
            for i in 0..t {
                let at = (self.len + i).saturating_sub(pad);
                ids.push(i32::try_from(at).map_err(|_| NnError::SequenceTooLong {
                    len: at,
                    max: self.max_seq,
                })?);
            }
        }
        Ok(Tensor::from_slice(&ids, &[self.batch(), t], &self.device)?)
    }

    /// Additive mask `[batch, t, len + t]` hiding the padding of each sequence from the
    /// next `t` positions, or `None` when nothing is padded.
    pub fn padding_mask(&self, t: usize) -> NnResult<Option<Tensor>> {
        if self.pad.iter().all(|&p| p == 0) {
            return Ok(None);
        }
        let keys = self.len + t;
        let mut mask = vec![0.0f32; self.batch() * t * keys];
        for (row, &pad) in self.pad.iter().enumerate() {
            for i in 0..t {
                let start = (row * t + i) * keys;
                mask[start..start + pad.min(keys)].fill(MASKED as f32);
            }
        }
        let mask = Tensor::from_vec(mask, &[self.batch(), t, keys], &Device::cpu())?;
        Ok(Some(mask.to_dtype(self.dtype)?.to(&self.device)?))
    }

    /// Forget every position and the padding; device storage is kept.
    pub fn clear(&mut self) {
        self.len = 0;
        self.bias = None;
        self.offsets = None;
        self.pad.fill(0);
        if !self.in_place {
            for layer in &mut self.layers {
                layer.k = None;
                layer.v = None;
            }
        }
    }

    /// Count `tokens` positions as cached, once every layer has appended them.
    pub fn advance(&mut self, tokens: usize) -> NnResult<()> {
        self.check_room(tokens)?;
        self.len += tokens;
        Ok(())
    }

    fn check_room(&self, adding: usize) -> NnResult<()> {
        if self.len.saturating_add(adding) > self.max_seq {
            return Err(NnError::CacheFull {
                len: self.len,
                adding,
                max: self.max_seq,
            });
        }
        Ok(())
    }

    /// Store the `[batch, heads, t, head_dim]` keys and values of the next `t` positions of
    /// `layer` after the cached ones; gives views of every key and value of the layer
    /// including them. [`advance`](KvCache::advance) moves the cache past them.
    pub fn append(&mut self, layer: usize, k: &Tensor, v: &Tensor) -> NnResult<(Tensor, Tensor)> {
        let layers = self.layers.len();
        let [batch, heads, dim] = self.shape;
        let adding = k.dims().get(2).copied().unwrap_or(0);
        let expected = vec![batch, heads, adding, dim];
        for got in [k.dims(), v.dims()] {
            if got != expected || k.dtype() != self.dtype || v.dtype() != self.dtype {
                return Err(NnError::CacheShape {
                    expected,
                    got: got.to_vec(),
                });
            }
        }
        self.check_room(adding)?;
        let (len, end) = (self.len, self.len + adding);
        let slot = self
            .layers
            .get_mut(layer)
            .ok_or(NnError::CacheLayer { layer, layers })?;
        if self.in_place {
            if let (Some(held_k), Some(held_v)) = (&slot.k, &slot.v) {
                held_k.write_slice_(k, 2, len)?;
                held_v.write_slice_(v, 2, len)?;
                return Ok((held_k.narrow(2, 0, end)?, held_v.narrow(2, 0, end)?));
            }
        }
        let join = |held: &mut Option<Tensor>, new: &Tensor| -> NnResult<Tensor> {
            let all = match held.take() {
                Some(old) if len > 0 => Tensor::cat(&[old, new.clone()], 2)?,
                _ => new.contiguous()?,
            };
            *held = Some(all.clone());
            Ok(all)
        };
        Ok((join(&mut slot.k, k)?, join(&mut slot.v, v)?))
    }

    /// Switch to decoding at positions held on the device: from here on
    /// [`write_at`](KvCache::write_at) and [`bias_at`](KvCache::bias_at) take the position
    /// from a tensor, so every step has the same shapes and can be replayed. Positions the
    /// cache already holds stay visible, apart from left padding. Only device caches can do
    /// this.
    pub fn fix_positions(&mut self) -> NnResult<()> {
        if !self.in_place {
            return Err(NnError::CacheNotFixed);
        }
        let Some(LayerKv { k: Some(held), .. }) = self.layers.first() else {
            return Err(NnError::CacheNotFixed);
        };
        let device = held.device();
        let padded = self.pad.iter().any(|&p| p > 0);
        let rows = if padded { self.batch() } else { 1 };
        let mut host = vec![MASKED as f32; rows * self.max_seq];
        for (row, line) in host.chunks_mut(self.max_seq).enumerate() {
            let start = if padded {
                self.pad[row].min(self.len)
            } else {
                0
            };
            line[start..self.len].fill(0.0);
        }
        let bias = Tensor::from_vec(host, &[rows, self.max_seq], &Device::cpu())?;
        self.bias = Some(bias.to_dtype(self.dtype)?.to(&device)?);
        let pads: Vec<f32> = self.pad.iter().map(|&p| p as f32).collect();
        let slots: Vec<f32> = (0..self.max_seq).map(|i| i as f32).collect();
        self.offsets = Some((
            Tensor::from_slice(&slots, &[self.max_seq], &device)?,
            Tensor::from_slice(&pads, &[self.batch(), 1], &device)?,
        ));
        self.window.store(self.max_seq, Ordering::Relaxed);
        Ok(())
    }

    /// `F32` positions `[batch, 1]` of the cache position held in the `I32` tensor `pos`,
    /// counted from each sequence's first real position, after
    /// [`fix_positions`](KvCache::fix_positions).
    pub fn positions_at(&self, pos: &Tensor) -> NnResult<Tensor> {
        let (slots, pads) = self.offsets.as_ref().ok_or(NnError::CacheNotFixed)?;
        let at = slots.index_select(0, pos)?.reshape(&[1, 1])?;
        Ok(at.sub(pads)?)
    }

    /// Attend over only the first `positions` positions in fixed-position steps, which must
    /// cover every position written so far. Steps made under different windows have
    /// different shapes.
    pub fn set_window(&self, positions: usize) -> NnResult<()> {
        if positions == 0 || positions > self.max_seq {
            return Err(NnError::SequenceTooLong {
                len: positions,
                max: self.max_seq,
            });
        }
        self.window.store(positions, Ordering::Relaxed);
        Ok(())
    }

    /// Positions fixed-position steps attend over.
    pub fn window(&self) -> usize {
        self.window.load(Ordering::Relaxed)
    }

    /// Store the `[batch, heads, 1, head_dim]` key and value of `layer` at the position held
    /// in the `I32` tensor `pos`; gives the keys and values of the layer over the
    /// [`window`](KvCache::window), for attention under [`bias_at`](KvCache::bias_at).
    pub fn write_at(
        &self,
        layer: usize,
        k: &Tensor,
        v: &Tensor,
        pos: &Tensor,
    ) -> NnResult<(Tensor, Tensor)> {
        let [batch, heads, dim] = self.shape;
        let expected = vec![batch, heads, 1, dim];
        for got in [k.dims(), v.dims()] {
            if got != expected || k.dtype() != self.dtype || v.dtype() != self.dtype {
                return Err(NnError::CacheShape {
                    expected,
                    got: got.to_vec(),
                });
            }
        }
        let layers = self.layers.len();
        let (Some(held_k), Some(held_v)) = self
            .layers
            .get(layer)
            .map(|slot| (slot.k.clone(), slot.v.clone()))
            .ok_or(NnError::CacheLayer { layer, layers })?
        else {
            return Err(NnError::CacheNotFixed);
        };
        held_k.write_slice_at_(k, 2, pos)?;
        held_v.write_slice_at_(v, 2, pos)?;
        let window = self.window();
        Ok((held_k.narrow(2, 0, window)?, held_v.narrow(2, 0, window)?))
    }

    /// Make the position held in `pos` visible and give the attention bias over the
    /// [`window`](KvCache::window), `[1, window]`: zero up to and including it, a large
    /// negative number after. With left padding it is `[batch, 1, window]` and also hides
    /// each sequence's padding.
    pub fn bias_at(&self, pos: &Tensor) -> NnResult<Tensor> {
        let bias = self.bias.as_ref().ok_or(NnError::CacheNotFixed)?;
        let rows = bias.dims()[0];
        let open = Tensor::zeros(&[rows, 1], self.dtype, &bias.device())?;
        bias.write_slice_at_(&open, 1, pos)?;
        let window = self.window();
        let bias = if window == self.max_seq {
            bias.clone()
        } else {
            bias.narrow(1, 0, window)?.copy()?
        };
        if rows == 1 {
            return Ok(bias);
        }
        Ok(bias.reshape(&[rows, 1, window])?)
    }
}
