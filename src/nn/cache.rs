use numina::DType;
use std::hash::{Hash, Hasher};

use super::error::{NnError, NnResult};
use crate::device::Device;
use crate::tensor::Tensor;
use crate::tree::{Tree, TreeError, TreeResult, join};

const MASKED: f64 = -1e30;

/// Keys and values of the positions a decoder has already seen: per attention layer one
/// key and one value tensor `[batch, heads, max_seq, head_dim]`, allocated once.
///
/// It is a [`Tree`] of those tensors, so a jitted decoding step can take it and give it
/// back: [`write_at`](KvCache::write_at) stores new positions at a position held on the
/// device, in place on a device, and attention reads the first `lengths` positions. The
/// eager calls [`append`](KvCache::append) and [`advance`](KvCache::advance) count
/// positions on the host instead.
#[derive(Debug, Clone)]
pub struct KvCache {
    keys: Vec<Tensor>,
    values: Vec<Tensor>,
    len: usize,
    max_seq: usize,
    shape: [usize; 3],
    dtype: DType,
    device: Device,
    pad: Vec<usize>,
    /// With padding, `F32` `[batch, 1]` minus each sequence's padding and the additive
    /// bias `[batch, 1, max_seq]` hiding it; leaves, so jitted steps read them as data.
    padded: Option<[Tensor; 2]>,
}

impl Tree for KvCache {
    fn leaves(&self, out: &mut Vec<Tensor>) {
        for (k, v) in self.keys.iter().zip(&self.values) {
            out.push(k.clone());
            out.push(v.clone());
        }
        if let Some(padded) = &self.padded {
            out.extend(padded.iter().cloned());
        }
    }

    fn rebuild(&self, leaves: &mut dyn Iterator<Item = Tensor>) -> TreeResult<KvCache> {
        let mut take = || leaves.next().ok_or(TreeError::TooFewLeaves);
        let mut keys = Vec::with_capacity(self.keys.len());
        let mut values = Vec::with_capacity(self.values.len());
        for _ in 0..self.keys.len() {
            keys.push(take()?);
            values.push(take()?);
        }
        let padded = match self.padded {
            Some(_) => Some([take()?, take()?]),
            None => None,
        };
        Ok(KvCache {
            keys,
            values,
            padded,
            pad: self.pad.clone(),
            device: self.device.clone(),
            ..*self
        })
    }

    fn names(&self, prefix: &str, out: &mut Vec<String>) {
        for layer in 0..self.keys.len() {
            let at = join(prefix, &layer.to_string());
            out.push(join(&at, "k"));
            out.push(join(&at, "v"));
        }
        if self.padded.is_some() {
            out.push(join(prefix, "pad_offsets"));
            out.push(join(prefix, "pad_bias"));
        }
    }

    fn statics(&self, mut state: &mut dyn Hasher) {
        self.len.hash(&mut state);
        self.max_seq.hash(&mut state);
        self.shape.hash(&mut state);
        self.dtype.hash(&mut state);
        self.pad.hash(&mut state);
        self.padded.is_some().hash(&mut state);
    }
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
        let dims = [batch, heads, max_seq, head_dim];
        let mut keys = Vec::with_capacity(layers);
        let mut values = Vec::with_capacity(layers);
        for _ in 0..layers {
            keys.push(Tensor::zeros(&dims, dtype, device)?);
            values.push(Tensor::zeros(&dims, dtype, device)?);
        }
        Ok(KvCache {
            keys,
            values,
            len: 0,
            max_seq,
            shape: [batch, heads, head_dim],
            dtype,
            device: device.clone(),
            pad: vec![0; batch],
            padded: None,
        })
    }

    /// Positions counted by [`advance`](KvCache::advance).
    pub fn len(&self) -> usize {
        self.len
    }

    /// True before the first position is counted.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Most positions the cache can hold.
    pub fn max_seq(&self) -> usize {
        self.max_seq
    }

    /// Number of attention layers.
    pub fn layers(&self) -> usize {
        self.keys.len()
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
        self.padded = match self.pad_mask(1, self.max_seq)? {
            Some(bias) => {
                let offsets: Vec<f32> = pad.iter().map(|&p| -(p as f32)).collect();
                let offsets = Tensor::from_slice(&offsets, &[pad.len(), 1], &self.device)?;
                Some([offsets, bias])
            }
            None => None,
        };
        Ok(())
    }

    /// `F32` `[batch, 1]` to add to a cache position to count it from each sequence's
    /// first real position, or `None` when nothing is padded.
    pub fn position_offsets(&self) -> Option<&Tensor> {
        self.padded.as_ref().map(|[offsets, _]| offsets)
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
        self.pad_mask(t, self.len + t)
    }

    /// Additive mask `[batch, t, max_seq]` hiding the padding of each sequence from `t`
    /// queries over the whole cache, as steps that read [`write_at`](KvCache::write_at)
    /// results need; `None` when nothing is padded. It is a view of a cache leaf.
    pub fn padding_bias(&self, t: usize) -> NnResult<Option<Tensor>> {
        let Some([_, bias]) = &self.padded else {
            return Ok(None);
        };
        Ok(Some(bias.broadcast_to(&[self.batch(), t, self.max_seq])?))
    }

    fn pad_mask(&self, t: usize, keys: usize) -> NnResult<Option<Tensor>> {
        if self.pad.iter().all(|&p| p == 0) {
            return Ok(None);
        }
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

    /// Forget every position and the padding; storage is kept.
    pub fn clear(&mut self) {
        self.len = 0;
        self.pad.fill(0);
        self.padded = None;
    }

    /// Count `tokens` positions as cached, once every layer has stored them.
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

    fn check_new(&self, layer: usize, k: &Tensor, v: &Tensor) -> NnResult<usize> {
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
        if layer >= self.keys.len() {
            return Err(NnError::CacheLayer {
                layer,
                layers: self.keys.len(),
            });
        }
        Ok(adding)
    }

    /// Store the `[batch, heads, t, head_dim]` keys and values of the next `t` positions of
    /// `layer` after the counted ones; gives views of every key and value of the layer
    /// including them. [`advance`](KvCache::advance) moves the count past them.
    pub fn append(&mut self, layer: usize, k: &Tensor, v: &Tensor) -> NnResult<(Tensor, Tensor)> {
        let adding = self.check_new(layer, k, v)?;
        self.check_room(adding)?;
        let (start, end) = (self.len, self.len + adding);
        if self.device.is_cpu() {
            let at = Tensor::from_slice(&[start as i32], &[1], &self.device)?;
            self.keys[layer] = self.keys[layer].write_slice_at(k, 2, &at)?;
            self.values[layer] = self.values[layer].write_slice_at(v, 2, &at)?;
        } else {
            self.keys[layer].write_slice_(k, 2, start)?;
            self.values[layer].write_slice_(v, 2, start)?;
        }
        Ok((
            self.keys[layer].narrow(2, 0, end)?,
            self.values[layer].narrow(2, 0, end)?,
        ))
    }

    /// Store the `[batch, heads, t, head_dim]` keys and values of `layer` from the position
    /// held in the `I32` tensor `pos`, and give the layer's whole key and value tensors.
    /// Traces record the write, so a jitted step that takes the cache and returns it
    /// updates it in place on a device; attention reads it with `lengths` covering the
    /// positions written. Does not move the host count.
    pub fn write_at(
        &mut self,
        layer: usize,
        k: &Tensor,
        v: &Tensor,
        pos: &Tensor,
    ) -> NnResult<(Tensor, Tensor)> {
        self.check_new(layer, k, v)?;
        self.keys[layer] = self.keys[layer].write_slice_at(k, 2, pos)?;
        self.values[layer] = self.values[layer].write_slice_at(v, 2, pos)?;
        Ok((self.keys[layer].clone(), self.values[layer].clone()))
    }
}
