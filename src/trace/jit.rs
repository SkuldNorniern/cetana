use std::collections::HashMap;
use std::hash::Hash;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use super::capture::Replays;
use super::error::TraceError;
use super::graph::Graph;
use super::interpret::trace;
use crate::device::Device;
use crate::tensor::Tensor;

type Function<S, E> = dyn Fn(&S, &[Tensor]) -> Result<Vec<Tensor>, E> + Send + Sync;

/// Compiled form of a function: one optimised graph per input signature.
///
/// The function is traced the first time it sees a combination of shapes, dtypes and
/// devices, optimised, and cached. Tensors the function captures are baked into the
/// graph as constants, so anything that changes between calls must be an argument.
/// `E` is the error type of the function; it must hold any [`TraceError`].
///
/// On a device the launches of the first run of each graph are recorded and later calls
/// with the same input layouts replay them, as [`capture`](super::capture) does.
pub struct Jit<E = TraceError>(JitStatic<(), E>);

/// Like [`Jit`] for a function that also reads a plain value `S`, such as a flag or a
/// size, that steers the trace: each distinct value compiles graphs of its own.
pub struct JitStatic<S, E = TraceError> {
    f: Box<Function<S, E>>,
    cache: Mutex<HashMap<(S, String), Arc<Graph>>>,
    replays: Mutex<HashMap<S, Arc<Replays>>>,
    compiles: AtomicUsize,
    hits: AtomicUsize,
}

/// Compile `f` for repeated calls.
pub fn jit<E: From<TraceError>>(
    f: impl Fn(&[Tensor]) -> Result<Vec<Tensor>, E> + Send + Sync + 'static,
) -> Jit<E> {
    Jit(jit_static(move |_: &(), inputs: &[Tensor]| f(inputs)))
}

/// Compile `f`, whose first argument is static, for repeated calls.
pub fn jit_static<S, E>(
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

fn signature(inputs: &[Tensor]) -> String {
    format!(
        "{:?}",
        inputs
            .iter()
            .map(|t| (t.dims().to_vec(), t.dtype(), t.device().location()))
            .collect::<Vec<_>>()
    )
}

/// `traced` optimised, and fused into device kernels when it runs on a device.
fn compile(traced: &Graph) -> Result<Graph, TraceError> {
    let optimized = traced.optimize()?;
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
        let cached = self
            .cache
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(&key)
            .cloned();
        if let Some(graph) = cached {
            self.hits.fetch_add(1, Ordering::Relaxed);
            return Ok(graph);
        }
        let (traced, _) = trace(|v: &[Tensor]| (self.f)(statics, v), inputs)?;
        let graph = Arc::new(compile(&traced)?);
        self.compiles.fetch_add(1, Ordering::Relaxed);
        let mut cache = self.cache.lock().unwrap_or_else(PoisonError::into_inner);
        Ok(Arc::clone(cache.entry(key).or_insert(graph)))
    }

    /// Run the compiled function on `statics` and `inputs`.
    pub fn call(&self, statics: &S, inputs: &[Tensor]) -> Result<Vec<Tensor>, E> {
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

impl<E: From<TraceError>> Jit<E> {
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

    /// Number of calls served by replaying recorded launches.
    pub fn replays(&self) -> usize {
        self.0.replays()
    }
}

#[cfg(test)]
mod tests {
    use std::slice::from_ref;

    use super::*;
    use crate::device::Device;
    use crate::trace::TraceResult;
    use crate::trace::check::{assert_close, gpu, rand};
    use crate::trace::{Op, value_and_grad};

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
            let compiled = jit(redundant);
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
        let compiled = jit(|v| Ok::<_, TraceError>(vec![v[0].mul(&v[0])?.sum(&[0], false)?]));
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
        let cast = jit(|v| Ok::<_, TraceError>(vec![v[0].to_dtype(numina::DType::F32)?]));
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
        assert_eq!((compiled.compiles() - before, compiled.replays()), (2, 4));
    }

    #[test]
    fn reentrant_call_during_compile_does_not_deadlock() {
        use std::sync::OnceLock;

        let cpu = Device::cpu();
        let slot: Arc<OnceLock<Jit>> = Arc::new(OnceLock::new());
        let inner = Arc::clone(&slot);
        let compiled = jit(move |v| {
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
            let (mut values, grads) = value_and_grad(loss, &[0, 1])(v)?;
            values.extend(grads);
            Ok(values)
        };
        let compiled = jit(step);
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
}
