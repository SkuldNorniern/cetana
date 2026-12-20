use numina::DType;

use super::error::{NnError, NnResult};
use crate::device::Device;
use crate::tensor::Tensor;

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

    /// Forget every position; device storage is kept.
    pub fn clear(&mut self) {
        self.len = 0;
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
}
