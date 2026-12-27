use std::collections::HashMap;
use std::collections::hash_map::{DefaultHasher, Entry};
use std::hash::{Hash, Hasher};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use super::capture::Replays;
use numina::DType;

use super::error::{TraceError, TraceResult};
use super::graph::Graph;
use super::interpret::trace;
use crate::device::Device;
use crate::tensor::Tensor;
use crate::tree::{self, Tree, from_leaves};

type Function<S, E> = dyn Fn(&S, &[Tensor]) -> Result<Vec<Tensor>, E> + Send + Sync;

/// [`Jit`] over a flat list of tensors.
///
/// The function is traced the first time it sees a combination of shapes, dtypes and
/// devices, optimised, and cached. Tensors the function captures are baked into the
/// graph as constants, so anything that changes between calls must be an argument.
/// `E` is the error type of the function; it must hold any [`TraceError`].
///
/// On a device the launches of the first run of each graph are recorded and later calls
/// with the same input layouts replay them, as [`capture`](super::capture) does.
#[cfg(test)]
pub(crate) struct FlatJit<E = TraceError>(JitStatic<(), E>);

/// Jit over a flat list of tensors for a function that also reads a plain value `S`, such
/// as a flag or a size, that steers the trace: each distinct value compiles graphs of its
/// own.
pub(crate) struct JitStatic<S, E = TraceError> {
    f: Box<Function<S, E>>,
    cache: Mutex<HashMap<(S, Signature), Arc<Graph>>>,
    replays: Mutex<HashMap<S, Arc<Replays>>>,
    compiles: AtomicUsize,
    hits: AtomicUsize,
}

/// Compile `f` for repeated calls.
#[cfg(test)]
pub(crate) fn flat_jit<E: From<TraceError>>(
    f: impl Fn(&[Tensor]) -> Result<Vec<Tensor>, E> + Send + Sync + 'static,
) -> FlatJit<E> {
    FlatJit(jit_static(move |_: &(), inputs: &[Tensor]| f(inputs)))
}

/// Compile `f`, whose first argument is static, for repeated calls.
pub(crate) fn jit_static<S, E>(
    f: impl Fn(&S, &[Tensor]) -> Result<Vec<Tensor>, E> + Send + Sync + 'static,
) -> JitStatic<S, E>
where
    S: Hash + Eq + Clone,
    E: From<TraceError>,
{
    JitStatic {
        f: Box::new(f),
        cache: Mutex::new(HashMap::new()),
        replays: Mutex::new(HashMap::new()),
        compiles: AtomicUsize::new(0),
        hits: AtomicUsize::new(0),
    }
}

/// Compiles of one function past which each further compile logs a warning.
const MANY_COMPILES: usize = 8;

/// Hash of the dims, dtype and device of every input, the key of a compiled graph.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct Signature(u64);

pub(super) fn signature(inputs: &[Tensor]) -> Signature {
    let mut state = DefaultHasher::new();
    inputs.len().hash(&mut state);
    for t in inputs {
        t.dims().hash(&mut state);
        t.dtype().hash(&mut state);
        t.device().location().hash(&mut state);
    }
    Signature(state.finish())
}

/// Hash of what [`Tree::statics`] feeds for `tree`.
pub(super) fn statics_of<T: Tree>(tree: &T) -> u64 {
    let mut state = DefaultHasher::new();
    tree.statics(&mut state);
    state.finish()
}

/// `traced` optimised, and fused into device kernels when it runs on a device.
fn compile(traced: &Graph) -> Result<Graph, TraceError> {
    let optimized = traced.reuse_recomputed().optimize()?;
    let on_device = optimized
        .values()
        .iter()
        .any(|info| !matches!(info.device, Device::Cpu));
    Ok(if on_device {
        optimized
            .map_bodies(&|body| body.fuse_elementwise())
            .fuse_elementwise()
    } else {
        optimized
    })
}

impl<S, E> JitStatic<S, E>
where
    S: Hash + Eq + Clone,
    E: From<TraceError>,
{
    /// The optimised graph for `statics` and the signature of `inputs`, compiling it on
    /// first use.
    pub fn graph(&self, statics: &S, inputs: &[Tensor]) -> Result<Arc<Graph>, E> {
        let key = (statics.clone(), signature(inputs));
        Ok(self.compiled(key, inputs)?.0)
    }

    /// The graph for `statics` and `inputs`, and the results of the trace that built it
    /// when this call compiled it.
    fn compiled(
        &self,
        key: (S, Signature),
        inputs: &[Tensor],
    ) -> Result<(Arc<Graph>, Option<Vec<Tensor>>), E> {
        let cached = self
            .cache
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(&key)
            .cloned();
        if let Some(graph) = cached {
            self.hits.fetch_add(1, Ordering::Relaxed);
            return Ok((graph, None));
        }
        let (traced, outputs) = trace(|v: &[Tensor]| (self.f)(&key.0, v), inputs)?;
        let graph = Arc::new(compile(&traced)?);
        let count = self.compiles.fetch_add(1, Ordering::Relaxed) + 1;
        log::debug!(
            "jit compiled graph {count}: {} inputs, {} nodes",
            inputs.len(),
            graph.compute_nodes()
        );
        if count > MANY_COMPILES {
            log::warn!(
                "jit compiled {count} graphs for one function; inputs whose shapes, dtypes, \
                 devices or non-leaf parts change between calls compile again each time"
            );
        }
        let mut cache = self.cache.lock().unwrap_or_else(PoisonError::into_inner);
        Ok((Arc::clone(cache.entry(key).or_insert(graph)), Some(outputs)))
    }

    /// Run the compiled function on `statics` and `inputs`. The call that compiles a
    /// signature returns what tracing it computed, so the function runs once per call
    /// and nodes that update their inputs in place do so once.
    pub fn call(&self, statics: &S, inputs: &[Tensor]) -> Result<Vec<Tensor>, E> {
        let key = (statics.clone(), signature(inputs));
        let fresh = !self
            .cache
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .contains_key(&key);
        if fresh && let (_, Some(outputs)) = self.compiled(key, inputs)? {
            return Ok(outputs);
        }
        let replays = Arc::clone(
            self.replays
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .entry(statics.clone())
                .or_default(),
        );
        replays.call(
            inputs,
            || self.graph(statics, inputs),
            |graph, inputs| Ok(graph.run(inputs)?),
        )
    }

    /// Number of graphs compiled so far.
    pub fn compiles(&self) -> usize {
        self.compiles.load(Ordering::Relaxed)
    }

    /// Number of calls served from the cache, replays included.
    pub fn hits(&self) -> usize {
        self.hits.load(Ordering::Relaxed) + self.replays()
    }

    /// Number of calls served by replaying recorded launches.
    pub fn replays(&self) -> usize {
        self.replays
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .values()
            .map(|r| r.replayed())
            .sum()
    }
}

#[cfg(test)]
impl<E: From<TraceError>> FlatJit<E> {
    /// The optimised graph for the signature of `inputs`, compiling it on first use.
    pub fn graph(&self, inputs: &[Tensor]) -> Result<Arc<Graph>, E> {
        self.0.graph(&(), inputs)
    }

    /// Run the compiled function on `inputs`.
    pub fn call(&self, inputs: &[Tensor]) -> Result<Vec<Tensor>, E> {
        self.0.call(&(), inputs)
    }

    /// Number of signatures compiled so far.
    pub fn compiles(&self) -> usize {
        self.0.compiles()
    }

    /// Number of calls served from the cache, replays included.
    pub fn hits(&self) -> usize {
        self.0.hits()
    }
}

type Skeletons<T> = Mutex<HashMap<(u64, Signature), T>>;

/// Compiled form of a function from one tree to another: one optimised graph per
/// signature of the argument's leaves.
///
/// The function is traced the first time it sees a combination of leaf shapes, dtypes
/// and devices and of what [`Tree::statics`] feeds for the argument, optimised, and
/// cached. Tensors it captures are baked into the graph as constants, and so is
/// everything else in the argument that is not a leaf: a size or flag that changes
/// between calls must be a leaf or fed by `statics`, such as a `usize` or `bool` in a
/// tuple. Graph nodes that update an argument leaf in place, such as
/// [`write_slice_at`](Tensor::write_slice_at) and fused optimizer steps, write the
/// caller's buffer, so clones of that leaf see the change. `E` is the error type of the
/// function; it must hold any [`TraceError`].
///
/// On a device the launches of the first run of each graph are recorded and later calls
/// with the same input layouts replay them, as [`capture`](super::capture) does.
pub struct Jit<A, O, E = TraceError> {
    flat: JitStatic<u64, E>,
    args: Arc<Skeletons<A>>,
    outs: Arc<Skeletons<O>>,
}

/// Compile `f` for repeated calls.
pub fn jit<A, O, E>(f: impl Fn(&A) -> Result<O, E> + Send + Sync + 'static) -> Jit<A, O, E>
where
    A: Tree + Send + 'static,
    O: Tree + Send + 'static,
    E: From<TraceError>,
{
    let args: Arc<Skeletons<A>> = Arc::default();
    let outs: Arc<Skeletons<O>> = Arc::default();
    let (shapes, results) = (Arc::clone(&args), Arc::clone(&outs));
    let flat = jit_static(
        move |&statics: &u64, inputs: &[Tensor]| -> Result<Vec<Tensor>, E> {
            let key = (statics, signature(inputs));
            let arg = {
                let shapes = shapes.lock().unwrap_or_else(PoisonError::into_inner);
                let like = shapes.get(&key).ok_or(TraceError::Arity {
                    expected: 0,
                    got: inputs.len(),
                })?;
                from_leaves(like, inputs.to_vec()).map_err(TraceError::from)?
            };
            let out = f(&arg)?;
            let leaves = tree::leaves(&out);
            let skeleton = hollow(&out)?;
            results
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .insert(key, skeleton);
            Ok(leaves)
        },
    );
    Jit { flat, args, outs }
}

/// `tree` with every leaf replaced by an empty host tensor, kept to rebuild results
/// without holding their memory.
pub(super) fn hollow<T: Tree>(tree: &T) -> TraceResult<T> {
    let empty = Tensor::zeros(&[0], DType::F32, &Device::cpu())?;
    let count = tree::leaf_count(tree);
    Ok(from_leaves(tree, vec![empty; count])?)
}

impl<A, O, E> Jit<A, O, E>
where
    A: Tree,
    O: Tree,
    E: From<TraceError>,
{
    /// Run the compiled function on `args`.
    pub fn call(&self, args: &A) -> Result<O, E> {
        let inputs = tree::leaves(args);
        let key = self.remember(args, &inputs)?;
        let leaves = self.flat.call(&key.0, &inputs)?;
        let outs = self.outs.lock().unwrap_or_else(PoisonError::into_inner);
        let like = outs.get(&key).ok_or(TraceError::Arity {
            expected: leaves.len(),
            got: 0,
        })?;
        Ok(from_leaves(like, leaves).map_err(TraceError::from)?)
    }

    /// The optimised graph for the signature of `args`, compiling it on first use.
    pub fn graph(&self, args: &A) -> Result<Arc<Graph>, E> {
        let inputs = tree::leaves(args);
        let key = self.remember(args, &inputs)?;
        self.flat.graph(&key.0, &inputs)
    }

    /// The statics and signature of `inputs`, the leaves of `args`, after keeping the
    /// shape of `args` for them.
    fn remember(&self, args: &A, inputs: &[Tensor]) -> TraceResult<(u64, Signature)> {
        let key = (statics_of(args), signature(inputs));
        let mut shapes = self.args.lock().unwrap_or_else(PoisonError::into_inner);
        if let Entry::Vacant(slot) = shapes.entry(key) {
            slot.insert(hollow(args)?);
        }
        Ok(key)
    }

    /// Number of signatures compiled so far.
    pub fn compiles(&self) -> usize {
        self.flat.compiles()
    }

    /// Number of calls served from the cache, replays included.
    pub fn hits(&self) -> usize {
        self.flat.hits()
    }

    /// Number of calls served by replaying recorded launches.
    pub fn replays(&self) -> usize {
        self.flat.replays()
    }
}

#[cfg(test)]
mod tests {
    use std::slice::from_ref;

    use super::*;
    use crate::device::Device;
    use crate::trace::TraceResult;
    use crate::trace::check::{assert_close, gpu, host, rand};
    use crate::trace::{Op, flat_value_and_grad};

    fn redundant(v: &[Tensor]) -> TraceResult<Vec<Tensor>> {
        let (x, w) = (&v[0], &v[1]);
        let scale = Tensor::full(&[1], 2.0, x.dtype(), &x.device())?
            .mul_scalar(3.0)?
            .add_scalar(1.0)?;
        let a = x.matmul(w)?.gelu()?.mul(&scale)?;
        let again = x.matmul(w)?.gelu()?.mul(&scale)?;
        let _unused = x.matmul(w)?.softmax(1)?.exp()?;
        Ok(vec![a.add(&again)?.sum(&[1], false)?])
    }

    #[test]
    fn jit_matches_eager_with_fewer_nodes() {
        let mut devices = vec![(Device::cpu(), 0.0)];
        if let Some(device) = gpu() {
            devices.push((device, 2e-3));
        }
        for (device, tol) in devices {
            let inputs = [rand(&[4, 3], 1, &device), rand(&[3, 5], 2, &device)];
            let (traced, _) = trace(redundant, &inputs).unwrap();
            let compiled = flat_jit(redundant);
            let optimized = compiled.graph(&inputs).unwrap();
            assert!(optimized.compute_nodes() < traced.compute_nodes());
            assert_eq!(
                optimized
                    .nodes()
                    .iter()
                    .filter(|n| matches!(n.op, Op::Matmul))
                    .count(),
                1
            );
            let fresh = [rand(&[4, 3], 7, &device), rand(&[3, 5], 8, &device)];
            assert_close(
                &compiled.call(&fresh).unwrap(),
                &redundant(&fresh).unwrap(),
                tol,
            );
        }
    }

    #[test]
    fn cache_hits_on_same_signature_and_recompiles_on_new_shape() {
        let cpu = Device::cpu();
        let compiled = flat_jit(|v| Ok::<_, TraceError>(vec![v[0].mul(&v[0])?.sum(&[0], false)?]));
        let a = rand(&[3, 2], 1, &cpu);
        compiled.call(from_ref(&a)).unwrap();
        assert_eq!((compiled.compiles(), compiled.hits()), (1, 0));
        compiled.call(&[rand(&[3, 2], 2, &cpu)]).unwrap();
        assert_eq!((compiled.compiles(), compiled.hits()), (1, 1));
        let wide = rand(&[5, 2], 3, &cpu);
        assert_close(
            &compiled.call(from_ref(&wide)).unwrap(),
            &[wide.mul(&wide).unwrap().sum(&[0], false).unwrap()],
            0.0,
        );
        assert_eq!(compiled.compiles(), 2);
        let ints = Tensor::from_slice(&[1i32, 2], &[2], &cpu).unwrap();
        let cast = flat_jit(|v| Ok::<_, TraceError>(vec![v[0].to_dtype(numina::DType::F32)?]));
        cast.call(from_ref(&ints)).unwrap();
        cast.call(&[rand(&[2], 1, &cpu)]).unwrap();
        assert_eq!(cast.compiles(), 2);
    }

    #[test]
    fn static_arguments_steer_the_trace_and_the_cache() {
        let cpu = Device::cpu();
        let compiled = jit_static(|&(power, negate): &(usize, bool), v: &[Tensor]| {
            let mut y = v[0].clone();
            for _ in 1..power {
                y = y.mul(&v[0])?;
            }
            Ok::<_, TraceError>(vec![if negate { y.neg()? } else { y }])
        });
        let x = rand(&[3], 1, &cpu);
        let cube = x.mul(&x).unwrap().mul(&x).unwrap();
        assert_close(
            &compiled.call(&(3, false), from_ref(&x)).unwrap(),
            from_ref(&cube),
            0.0,
        );
        assert_close(
            &compiled.call(&(3, true), from_ref(&x)).unwrap(),
            &[cube.neg().unwrap()],
            0.0,
        );
        assert_close(
            &compiled.call(&(1, false), from_ref(&x)).unwrap(),
            from_ref(&x),
            0.0,
        );
        compiled.call(&(3, false), &[rand(&[3], 2, &cpu)]).unwrap();
        assert_eq!((compiled.compiles(), compiled.hits()), (3, 1));
        let Some(device) = gpu() else { return };
        let before = compiled.compiles();
        for seed in 0..3 {
            for statics in [(3, false), (2, true)] {
                let x = rand(&[3], 10 + seed, &device);
                let (power, negate) = statics;
                let mut want = x.clone();
                for _ in 1..power {
                    want = want.mul(&x).unwrap();
                }
                let want = if negate { want.neg().unwrap() } else { want };
                assert_close(&compiled.call(&statics, &[x]).unwrap(), &[want], 0.0);
            }
        }
        assert_eq!((compiled.compiles() - before, compiled.replays()), (2, 2));
    }

    #[test]
    fn reentrant_call_during_compile_does_not_deadlock() {
        use std::sync::OnceLock;

        let cpu = Device::cpu();
        let slot: Arc<OnceLock<FlatJit>> = Arc::new(OnceLock::new());
        let inner = Arc::clone(&slot);
        let compiled = flat_jit(move |v| {
            if v[0].rank() == 2 {
                let row = v[0].sum(&[0], false)?;
                let Some(this) = inner.get() else {
                    return Ok(vec![row]);
                };
                return this.call(from_ref(&row));
            }
            Ok(vec![v[0].exp()?])
        });
        assert!(slot.set(compiled).is_ok());
        let out = slot.get().unwrap().call(&[rand(&[3, 2], 1, &cpu)]).unwrap();
        assert_eq!(out[0].dims(), &[2]);
        assert_eq!(slot.get().unwrap().compiles(), 2);
    }

    #[test]
    fn jit_of_value_and_grad_matches_eager() {
        let cpu = Device::cpu();
        let loss = |v: &[Tensor]| -> TraceResult<Vec<Tensor>> {
            Ok(vec![
                v[0].matmul(&v[1])?
                    .gelu()?
                    .mul(&v[0].matmul(&v[1])?.gelu()?)?
                    .mean(&[0, 1], false)?,
            ])
        };
        let step = move |v: &[Tensor]| -> TraceResult<Vec<Tensor>> {
            let (mut values, grads) = flat_value_and_grad(loss, &[0, 1])(v)?;
            values.extend(grads);
            Ok(values)
        };
        let compiled = flat_jit(step);
        for seed in [1, 2] {
            let inputs = [rand(&[4, 3], seed, &cpu), rand(&[3, 5], seed + 10, &cpu)];
            assert_close(
                &compiled.call(&inputs).unwrap(),
                &step(&inputs).unwrap(),
                0.0,
            );
        }
        assert_eq!((compiled.compiles(), compiled.hits()), (1, 1));
    }

    #[test]
    fn jitted_write_updates_the_passed_buffer_at_a_device_position() {
        let mut devices = vec![Device::cpu()];
        devices.extend(gpu());
        for device in devices {
            let step =
                |(cache, row, pos): &(Tensor, Tensor, Tensor)| -> TraceResult<(Tensor, Tensor)> {
                    let cache = cache.write_slice_at(row, pos, 0)?;
                    Ok((cache.sum(&[1], false)?, cache))
                };
            let compiled = jit(step);
            let mut cache = Tensor::zeros(&[5, 2], DType::F32, &device).unwrap();
            let first = cache.clone();
            let mut want = vec![0.0f32; 10];
            for at in [0i32, 3, 1, 4, 7] {
                let row = rand(&[1, 2], at as u64, &device);
                if (0..5).contains(&at) {
                    want[at as usize * 2..at as usize * 2 + 2].copy_from_slice(&host(&row));
                }
                let pos = Tensor::from_slice(&[at], &[1], &device).unwrap();
                let (sums, next) = compiled.call(&(cache, row, pos)).unwrap();
                assert_eq!(host(&next), want, "{device:?} at {at}");
                let rows: Vec<f32> = want.chunks(2).map(|r| r[0] + r[1]).collect();
                assert_close(
                    &[sums],
                    &[Tensor::from_vec(rows, &[5], &device).unwrap()],
                    1e-6,
                );
                if !device.is_cpu() {
                    assert!(next.shares_storage(&first));
                }
                cache = next;
            }
            assert_eq!(compiled.compiles(), 1);
        }
    }
}
