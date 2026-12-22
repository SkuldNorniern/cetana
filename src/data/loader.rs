use std::collections::{BTreeMap, VecDeque};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::thread::{self, JoinHandle};

use super::dataset::Dataset;
use super::error::{DataError, DataResult};
use super::sample::{Batch, Field, Sample, stack};
use super::sampler::{Sampler, SequentialSampler};
use crate::device::Device;
use crate::tensor::{PendingTensor, StagedBytes, Tensor};

/// Batches a [`Dataset`] in the order a [`Sampler`] gives, on worker threads, and delivers the
/// tensors on `device`. On a GPU the next batch is copied from pinned memory while the caller
/// works on the current one.
pub struct DataLoader {
    dataset: Arc<dyn Dataset>,
    sampler: Arc<dyn Sampler>,
    batch_size: usize,
    drop_last: bool,
    workers: usize,
    queue: usize,
    device: Device,
    device_prefetch: bool,
}

impl DataLoader {
    pub fn new(
        dataset: impl Dataset + 'static,
        batch_size: usize,
        device: &Device,
    ) -> DataResult<DataLoader> {
        if batch_size == 0 {
            return Err(DataError::ZeroBatchSize);
        }
        Ok(DataLoader {
            dataset: Arc::new(dataset),
            sampler: Arc::new(SequentialSampler),
            batch_size,
            drop_last: false,
            workers: 0,
            queue: 2,
            device: device.clone(),
            device_prefetch: true,
        })
    }

    pub fn sampler(mut self, sampler: impl Sampler + 'static) -> DataLoader {
        self.sampler = Arc::new(sampler);
        self
    }

    pub fn drop_last(mut self, drop_last: bool) -> DataLoader {
        self.drop_last = drop_last;
        self
    }

    /// Worker threads that read and stack samples; 0 does it on the calling thread.
    pub fn workers(mut self, workers: usize) -> DataLoader {
        self.workers = workers;
        self
    }

    /// Batches the workers may prepare ahead of the consumer.
    pub fn queue(mut self, batches: usize) -> DataLoader {
        self.queue = batches.max(1);
        self
    }

    /// Whether a GPU upload of the next batch overlaps the current step (default on).
    /// Fields under 1 MiB are uploaded directly instead.
    pub fn device_prefetch(mut self, on: bool) -> DataLoader {
        self.device_prefetch = on;
        self
    }

    /// Batches per epoch.
    pub fn len(&self) -> usize {
        let n = self.sampler.len(self.dataset.len());
        if self.drop_last {
            n / self.batch_size
        } else {
            n.div_ceil(self.batch_size)
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The batches of `epoch`; the order depends only on the sampler and the epoch number.
    pub fn iter(&self, epoch: u64) -> BatchIter {
        self.iter_from(epoch, 0)
    }

    /// The batches of `epoch` after the first `skip`, without reading the skipped ones: the
    /// rest of an epoch that stopped after `skip` batches. Skipping past the end gives an
    /// empty iterator.
    pub fn iter_from(&self, epoch: u64, skip: usize) -> BatchIter {
        let indices = self.sampler.indices(self.dataset.len(), epoch);
        let batches: Vec<Vec<usize>> = if self.drop_last {
            indices
                .chunks_exact(self.batch_size)
                .map(<[usize]>::to_vec)
                .collect()
        } else {
            indices
                .chunks(self.batch_size)
                .map(<[usize]>::to_vec)
                .collect()
        };
        let batches: Vec<Vec<usize>> = batches.into_iter().skip(skip).collect();
        let source = if self.workers == 0 {
            Source::Inline {
                dataset: Arc::clone(&self.dataset),
                batches: batches.into_iter().collect(),
            }
        } else {
            Source::Pool(Pool::start(
                &self.dataset,
                batches,
                self.workers,
                self.queue.max(1),
            ))
        };
        let gpu = !self.device.is_cpu();
        BatchIter {
            source,
            device: self.device.clone(),
            pinned: self.device_prefetch && gpu,
            ahead: VecDeque::new(),
            depth: if self.device_prefetch && gpu { 2 } else { 1 },
            pulled: 0,
            failed: false,
        }
    }
}

fn collate(dataset: &dyn Dataset, indices: &[usize]) -> DataResult<Vec<Field>> {
    let samples: Vec<Sample> = indices
        .iter()
        .map(|&i| dataset.get(i))
        .collect::<DataResult<_>>()?;
    stack(&samples)
}

struct PoolState {
    claimed: usize,
    consumed: usize,
    ready: BTreeMap<usize, DataResult<Vec<Field>>>,
    closed: bool,
}

struct Shared {
    state: Mutex<PoolState>,
    wake: Condvar,
    batches: Vec<Vec<usize>>,
    window: usize,
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, PoolState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn wait<'a>(&self, guard: MutexGuard<'a, PoolState>) -> MutexGuard<'a, PoolState> {
        self.wake
            .wait(guard)
            .unwrap_or_else(PoisonError::into_inner)
    }
}

struct Pool {
    shared: Arc<Shared>,
    handles: Vec<JoinHandle<()>>,
}

impl Pool {
    fn start(
        dataset: &Arc<dyn Dataset>,
        batches: Vec<Vec<usize>>,
        workers: usize,
        window: usize,
    ) -> Pool {
        let shared = Arc::new(Shared {
            state: Mutex::new(PoolState {
                claimed: 0,
                consumed: 0,
                ready: BTreeMap::new(),
                closed: false,
            }),
            wake: Condvar::new(),
            batches,
            window,
        });
        let handles = (0..workers.min(shared.batches.len()))
            .map(|_| {
                let shared = Arc::clone(&shared);
                let dataset = Arc::clone(dataset);
                thread::spawn(move || work(&shared, dataset.as_ref()))
            })
            .collect();
        Pool { shared, handles }
    }

    fn pull(&self, id: usize) -> DataResult<Vec<Field>> {
        let mut state = self.shared.lock();
        loop {
            if let Some(batch) = state.ready.remove(&id) {
                state.consumed = id + 1;
                self.shared.wake.notify_all();
                return batch;
            }
            state = self.shared.wait(state);
        }
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        self.shared.lock().closed = true;
        self.shared.wake.notify_all();
        for handle in self.handles.drain(..) {
            let _ = handle.join();
        }
    }
}

fn work(shared: &Shared, dataset: &dyn Dataset) {
    loop {
        let id = {
            let mut state = shared.lock();
            loop {
                if state.closed || state.claimed >= shared.batches.len() {
                    return;
                }
                if state.claimed < state.consumed + shared.window {
                    break;
                }
                state = shared.wait(state);
            }
            state.claimed += 1;
            state.claimed - 1
        };
        let batch = catch_unwind(AssertUnwindSafe(|| collate(dataset, &shared.batches[id])))
            .unwrap_or(Err(DataError::WorkerPanicked));
        shared.lock().ready.insert(id, batch);
        shared.wake.notify_all();
    }
}

enum Source {
    Inline {
        dataset: Arc<dyn Dataset>,
        batches: VecDeque<Vec<usize>>,
    },
    Pool(Pool),
}

impl Source {
    fn pull(&mut self, pulled: &mut usize) -> Option<DataResult<Vec<Field>>> {
        match self {
            Source::Inline { dataset, batches } => {
                let indices = batches.pop_front()?;
                Some(collate(dataset.as_ref(), &indices))
            }
            Source::Pool(pool) => {
                if *pulled >= pool.shared.batches.len() {
                    return None;
                }
                *pulled += 1;
                Some(pool.pull(*pulled - 1))
            }
        }
    }
}

/// Smallest field staged through pinned memory on the copy queue. Below it the copy is
/// cheaper than the cross-queue handoff: a 16 KiB gpt2 batch lost a fifth of throughput
/// that way on RDNA4.
#[cfg(feature = "gpu")]
const PINNED_MIN_BYTES: usize = 1 << 20;

/// One epoch of batches; yields an error once and then ends.
pub struct BatchIter {
    source: Source,
    device: Device,
    pinned: bool,
    ahead: VecDeque<DataResult<Vec<PendingTensor>>>,
    depth: usize,
    pulled: usize,
    failed: bool,
}

impl BatchIter {
    fn stage(&self, fields: Vec<Field>) -> DataResult<Vec<PendingTensor>> {
        fields
            .into_iter()
            .map(|field| {
                let bytes = self.staged_bytes(field.bytes())?;
                Ok(Tensor::begin_from_staged(
                    field.dtype(),
                    field.shape(),
                    bytes,
                    &self.device,
                )?)
            })
            .collect()
    }

    #[cfg(feature = "gpu")]
    fn staged_bytes(&self, bytes: &[u8]) -> DataResult<StagedBytes> {
        if let (true, Device::Gpu(gpu)) = (self.pinned, &self.device) {
            if bytes.len() >= PINNED_MIN_BYTES {
                let mut host = gpu.host_bytes(bytes.len())?;
                host.copy_from_slice(bytes);
                return Ok(StagedBytes::Pinned(host));
            }
        }
        Ok(StagedBytes::Host(bytes.to_vec()))
    }

    #[cfg(not(feature = "gpu"))]
    fn staged_bytes(&self, bytes: &[u8]) -> DataResult<StagedBytes> {
        let _ = self.pinned;
        Ok(StagedBytes::Host(bytes.to_vec()))
    }
}

impl Iterator for BatchIter {
    type Item = DataResult<Batch>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.failed {
            return None;
        }
        while self.ahead.len() < self.depth {
            let Some(fields) = self.source.pull(&mut self.pulled) else {
                break;
            };
            let staged = fields.and_then(|fields| self.stage(fields));
            self.ahead.push_back(staged);
        }
        let front = self.ahead.pop_front()?;
        let batch = front.and_then(|pending| {
            let tensors = pending
                .into_iter()
                .map(|tensor| tensor.wait().map_err(DataError::from))
                .collect::<DataResult<Vec<_>>>()?;
            Ok(Batch { tensors })
        });
        if batch.is_err() {
            self.failed = true;
            self.ahead.clear();
        }
        Some(batch)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::ShuffledSampler;

    struct Counting(usize);

    impl Dataset for Counting {
        fn len(&self) -> usize {
            self.0
        }

        fn get(&self, index: usize) -> DataResult<Sample> {
            Ok(Sample(vec![Field::new(
                &[index as i32, -(index as i32)],
                &[2],
            )?]))
        }
    }

    #[cfg(feature = "gpu")]
    struct Wide(usize);

    #[cfg(feature = "gpu")]
    impl Dataset for Wide {
        fn len(&self) -> usize {
            self.0
        }

        fn get(&self, index: usize) -> DataResult<Sample> {
            let row: Vec<i32> = (0..1 << 18).map(|i| i ^ index as i32).collect();
            Ok(Sample(vec![Field::new(&row, &[row.len()])?]))
        }
    }

    fn rows(loader: &DataLoader, epoch: u64) -> Vec<Vec<i32>> {
        loader
            .iter(epoch)
            .map(|b| b.unwrap().tensors[0].to_vec::<i32>().unwrap())
            .collect()
    }

    #[test]
    fn batches_keep_sampler_order_and_drop_last() {
        let cpu = Device::cpu();
        let keep = DataLoader::new(Counting(7), 3, &cpu).unwrap();
        assert_eq!(keep.len(), 3);
        let seen = rows(&keep, 0);
        assert_eq!(seen[0], vec![0, 0, 1, -1, 2, -2]);
        assert_eq!(seen[2], vec![6, -6]);
        let dropped = DataLoader::new(Counting(7), 3, &cpu)
            .unwrap()
            .drop_last(true);
        assert_eq!(rows(&dropped, 0).len(), 2);
        for workers in [1, 3] {
            let pooled = DataLoader::new(Counting(7), 3, &cpu)
                .unwrap()
                .workers(workers)
                .queue(2);
            assert_eq!(rows(&pooled, 0), seen);
            let tail: Vec<_> = pooled
                .iter_from(0, 1)
                .map(|b| b.unwrap().tensors[0].to_vec::<i32>().unwrap())
                .collect();
            assert_eq!(tail, seen[1..]);
        }
        assert_eq!(keep.iter_from(0, 9).count(), 0);
    }

    #[test]
    fn dataset_errors_reach_the_consumer() {
        let cpu = Device::cpu();
        let loader = DataLoader::new(Counting(4), 2, &cpu)
            .unwrap()
            .sampler(ShuffledSampler::new(1))
            .workers(2);
        assert!(loader.iter(0).all(|b| b.is_ok()));
        struct Bad;
        impl Dataset for Bad {
            fn len(&self) -> usize {
                3
            }
            fn get(&self, index: usize) -> DataResult<Sample> {
                Err(DataError::IndexOutOfRange { index, len: 0 })
            }
        }
        let loader = DataLoader::new(Bad, 2, &cpu).unwrap().workers(2);
        let mut it = loader.iter(0);
        assert!(it.next().unwrap().is_err());
        assert!(it.next().is_none());
    }

    #[cfg(feature = "gpu")]
    #[test]
    fn device_prefetch_matches_plain_batches() {
        let Ok(device) = Device::gpu(0) else {
            println!("skipping device_prefetch_matches_plain_batches: no adapter");
            return;
        };
        let make = |prefetch, device: &Device| {
            DataLoader::new(Counting(9), 2, device)
                .unwrap()
                .sampler(ShuffledSampler::new(5))
                .workers(2)
                .device_prefetch(prefetch)
        };
        let want = rows(&make(false, &Device::cpu()), 3);
        assert_eq!(rows(&make(true, &device), 3), want);
        assert_eq!(rows(&make(false, &device), 3), want);
        let flipped: Vec<Tensor> = make(false, &device)
            .iter(3)
            .map(|b| {
                b.unwrap().tensors[0]
                    .transpose(0, 1)
                    .unwrap()
                    .contiguous()
                    .unwrap()
            })
            .collect();
        let flipped: Vec<Vec<i32>> = flipped.iter().map(|t| t.to_vec().unwrap()).collect();
        let flipped_want: Vec<Vec<i32>> = make(false, &Device::cpu())
            .iter(3)
            .map(|b| {
                b.unwrap().tensors[0]
                    .transpose(0, 1)
                    .unwrap()
                    .contiguous()
                    .unwrap()
            })
            .map(|t| t.to_vec().unwrap())
            .collect();
        assert_eq!(flipped, flipped_want);
        let wide = |prefetch| {
            DataLoader::new(Wide(5), 2, &device)
                .unwrap()
                .device_prefetch(prefetch)
        };
        assert_eq!(rows(&wide(true), 0), rows(&wide(false), 0));
    }
}
