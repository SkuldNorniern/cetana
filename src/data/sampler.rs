use super::error::{DataError, DataResult};

/// Decides which dataset indices an epoch visits and in what order.
pub trait Sampler: Send + Sync {
    /// Number of indices [`indices`](Sampler::indices) returns for a dataset of `len` samples.
    fn len(&self, len: usize) -> usize;

    fn indices(&self, len: usize, epoch: u64) -> Vec<usize>;
}

pub struct SequentialSampler;

impl Sampler for SequentialSampler {
    fn len(&self, len: usize) -> usize {
        len
    }

    fn indices(&self, len: usize, _epoch: u64) -> Vec<usize> {
        (0..len).collect()
    }
}

/// A seeded permutation per epoch: the same `(seed, epoch)` always gives the same order.
pub struct ShuffledSampler {
    seed: u64,
}

impl ShuffledSampler {
    pub fn new(seed: u64) -> ShuffledSampler {
        ShuffledSampler { seed }
    }
}

fn next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn shuffled(len: usize, seed: u64, epoch: u64) -> Vec<usize> {
    let mut state = seed ^ epoch.wrapping_mul(0xD1B5_4A32_D192_ED03);
    next(&mut state);
    let mut order: Vec<usize> = (0..len).collect();
    for i in (1..len).rev() {
        let j = (next(&mut state) % (i as u64 + 1)) as usize;
        order.swap(i, j);
    }
    order
}

impl Sampler for ShuffledSampler {
    fn len(&self, len: usize) -> usize {
        len
    }

    fn indices(&self, len: usize, epoch: u64) -> Vec<usize> {
        shuffled(len, self.seed, epoch)
    }
}

/// Gives rank `rank` of `world` every `world`-th index of the (optionally shuffled) epoch
/// order. The tail that does not divide evenly is dropped so every rank sees the same number
/// of samples and ranks stay in step; shards are disjoint. All ranks must use the same seed.
pub struct DistributedSampler {
    rank: usize,
    world: usize,
    seed: Option<u64>,
}

impl DistributedSampler {
    pub fn new(rank: usize, world: usize) -> DataResult<DistributedSampler> {
        if world == 0 || rank >= world {
            return Err(DataError::BadShard { rank, world });
        }
        Ok(DistributedSampler {
            rank,
            world,
            seed: None,
        })
    }

    pub fn shuffled(mut self, seed: u64) -> DistributedSampler {
        self.seed = Some(seed);
        self
    }
}

impl Sampler for DistributedSampler {
    fn len(&self, len: usize) -> usize {
        len / self.world
    }

    fn indices(&self, len: usize, epoch: u64) -> Vec<usize> {
        let usable = len / self.world * self.world;
        let order = match self.seed {
            Some(seed) => shuffled(len, seed, epoch),
            None => (0..len).collect(),
        };
        order[..usable]
            .iter()
            .skip(self.rank)
            .step_by(self.world)
            .copied()
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shuffle_is_deterministic_and_varies_by_epoch() {
        let s = ShuffledSampler::new(7);
        let a = s.indices(100, 0);
        assert_eq!(a, s.indices(100, 0));
        assert_ne!(a, s.indices(100, 1));
        let mut sorted = a.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, (0..100).collect::<Vec<_>>());
    }

    #[test]
    fn shards_are_disjoint_equal_and_cover_the_usable_prefix() {
        for seed in [None, Some(3)] {
            let mut seen = Vec::new();
            for rank in 0..3 {
                let mut s = DistributedSampler::new(rank, 3).unwrap();
                if let Some(seed) = seed {
                    s = s.shuffled(seed);
                }
                let ids = s.indices(10, 2);
                assert_eq!(ids.len(), s.len(10));
                assert_eq!(ids.len(), 3);
                seen.extend(ids);
            }
            let total = seen.len();
            seen.sort_unstable();
            seen.dedup();
            assert_eq!(seen.len(), total);
            assert!(seen.iter().all(|&i| i < 10));
        }
        assert!(DistributedSampler::new(2, 2).is_err());
    }
}
