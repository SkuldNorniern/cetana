use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use numina::{DType, Location};

use super::error::TraceError;
use crate::tensor::Tensor;

/// A function whose device launches are recorded on the first call for each input
/// signature and replayed on later calls, skipping every host decision in between.
///
/// A signature is the shape, strides, offset, dtype and device of every input and which
/// inputs share storage. Replays read the new inputs in place of the recorded ones and
/// write their results to fresh buffers; everything else the function did is repeated
/// exactly, so it must be a pure function of its inputs plus device state it updates in
/// place. Calls that read device data on the host, draw host-keyed random numbers or use a
/// second device are not recorded and run as plain calls every time.
#[cfg(test)]
pub(crate) struct Capture<F> {
    f: F,
    replays: Replays,
}

/// Record `f` for replay.
#[cfg(test)]
pub(crate) fn capture<F, E>(f: F) -> Capture<F>
where
    F: Fn(&[Tensor]) -> Result<Vec<Tensor>, E>,
    E: From<TraceError>,
{
    Capture {
        f,
        replays: Replays::default(),
    }
}

#[cfg(test)]
impl<F, E> Capture<F>
where
    F: Fn(&[Tensor]) -> Result<Vec<Tensor>, E>,
    E: From<TraceError>,
{
    /// Run the function on `inputs`, by replay when this signature was recorded.
    pub(crate) fn call(&self, inputs: &[Tensor]) -> Result<Vec<Tensor>, E> {
        self.replays
            .call(inputs, || Ok(()), |(), inputs| (self.f)(inputs))
    }

    /// Number of signatures recorded so far.
    pub(crate) fn recorded(&self) -> usize {
        self.replays.recorded()
    }

    /// Number of calls served by replay.
    pub(crate) fn replayed(&self) -> usize {
        self.replays.replayed()
    }
}

#[derive(Clone, PartialEq, Eq, Hash)]
struct InputKey {
    dims: Vec<usize>,
    strides: Vec<isize>,
    offset: usize,
    dtype: DType,
    location: Location,
    shares: Option<usize>,
}

fn signature(inputs: &[Tensor]) -> Vec<InputKey> {
    inputs
        .iter()
        .enumerate()
        .map(|(at, t)| InputKey {
            dims: t.dims().to_vec(),
            strides: t.layout().strides().to_vec(),
            offset: t.layout().offset(),
            dtype: t.dtype(),
            location: t.device().location(),
            shares: inputs[..at]
                .iter()
                .position(|other| other.storage_key() == t.storage_key()),
        })
        .collect()
}

enum Entry {
    #[cfg(feature = "gpu")]
    Replay(Box<device::Replay>),
    Plain,
}

/// Recordings of one function, one per input signature.
#[derive(Default)]
pub(super) struct Replays {
    cache: Mutex<HashMap<Vec<InputKey>, Arc<Entry>>>,
    #[cfg(any(test, feature = "gpu"))]
    recorded: AtomicUsize,
    replayed: AtomicUsize,
}

impl Replays {
    #[cfg(test)]
    pub(super) fn recorded(&self) -> usize {
        self.recorded.load(Ordering::Relaxed)
    }

    pub(super) fn replayed(&self) -> usize {
        self.replayed.load(Ordering::Relaxed)
    }

    /// Replay the recording for the signature of `inputs`, or run `run` on what `prepare`
    /// gives and record that run. `prepare` runs outside the recording.
    pub(super) fn call<P, E: From<TraceError>>(
        &self,
        inputs: &[Tensor],
        prepare: impl FnOnce() -> Result<P, E>,
        run: impl FnOnce(&P, &[Tensor]) -> Result<Vec<Tensor>, E>,
    ) -> Result<Vec<Tensor>, E> {
        let key = signature(inputs);
        let entry = self
            .cache
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(&key)
            .cloned();
        match entry.as_deref() {
            #[cfg(feature = "gpu")]
            Some(Entry::Replay(replay)) => {
                self.replayed.fetch_add(1, Ordering::Relaxed);
                Ok(replay.run::<TraceError>(inputs)?)
            }
            Some(Entry::Plain) => run(&prepare()?, inputs),
            None => {
                let prepared = prepare()?;
                self.record(key, inputs, |inputs| run(&prepared, inputs))
            }
        }
    }

    #[cfg(not(feature = "gpu"))]
    fn record<E>(
        &self,
        key: Vec<InputKey>,
        inputs: &[Tensor],
        run: impl FnOnce(&[Tensor]) -> Result<Vec<Tensor>, E>,
    ) -> Result<Vec<Tensor>, E> {
        self.store(key, Entry::Plain);
        run(inputs)
    }

    #[cfg(feature = "gpu")]
    fn record<E: From<TraceError>>(
        &self,
        key: Vec<InputKey>,
        inputs: &[Tensor],
        run: impl FnOnce(&[Tensor]) -> Result<Vec<Tensor>, E>,
    ) -> Result<Vec<Tensor>, E> {
        use crate::device::{Device, DeviceError};
        use crate::tensor::TensorError;

        let gpu = inputs.iter().find_map(|t| match t.device() {
            Device::Gpu(gpu) => Some(gpu),
            Device::Cpu => None,
        });
        let host_input = inputs.iter().any(|t| t.device().is_cpu());
        let Some(gpu) = gpu.filter(|_| !host_input) else {
            self.store(key, Entry::Plain);
            return run(inputs);
        };
        if !gpu.begin_capture() {
            return run(inputs);
        }
        let outputs = match run(inputs) {
            Ok(outputs) => outputs,
            Err(error) => {
                gpu.abort_capture();
                return Err(error);
            }
        };
        match gpu.end_capture() {
            Ok(recording) => {
                let replay = device::Replay::new(recording, inputs, &outputs);
                self.store(key, Entry::Replay(Box::new(replay)));
                self.recorded.fetch_add(1, Ordering::Relaxed);
            }
            Err(DeviceError::Capture(fault)) => {
                log::debug!("not recording: {fault}");
                self.store(key, Entry::Plain);
            }
            Err(error) => return Err(TraceError::from(TensorError::Device(error)).into()),
        }
        Ok(outputs)
    }

    fn store(&self, key: Vec<InputKey>, entry: Entry) {
        self.cache
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(key, Arc::new(entry));
    }
}

#[cfg(feature = "gpu")]
mod device {
    use zengpu::hal::BufferHandle;

    use crate::device::{DeviceBuffer, Recording};
    use crate::tensor::{Tensor, TensorError};

    /// Where one result of a replay comes from.
    enum Output {
        /// A fresh buffer for group `group`, laid out like `template`.
        Fresh { group: usize, template: Tensor },
        /// A view of input `input`, laid out like `template`.
        Input { input: usize, template: Tensor },
        /// The same tensor every call.
        Fixed(Tensor),
    }

    /// A recording with the inputs and results it rebinds on each run.
    pub(super) struct Replay {
        recording: Recording,
        /// The input whose buffer fills each input slot.
        inputs: Vec<usize>,
        /// Length and dtype of the buffer each fresh group gets.
        groups: Vec<(usize, numina::DType)>,
        outputs: Vec<Output>,
    }

    fn handle(t: &Tensor) -> Option<BufferHandle> {
        t.device_buffer().map(|buf| buf.buf)
    }

    impl Replay {
        pub(super) fn new(recording: Recording, inputs: &[Tensor], outputs: &[Tensor]) -> Replay {
            let mut slots: Vec<BufferHandle> = Vec::new();
            let mut slot_inputs = Vec::new();
            for (at, input) in inputs.iter().enumerate() {
                if let Some(buf) = handle(input)
                    && recording.binds(buf)
                    && !slots.contains(&buf)
                {
                    slots.push(buf);
                    slot_inputs.push(at);
                }
            }
            let mut groups = Vec::new();
            let mut plans = Vec::with_capacity(outputs.len());
            for output in outputs {
                let key = output.storage_key();
                let template = output.clone();
                if let Some(input) = inputs.iter().position(|t| t.storage_key() == key) {
                    plans.push(Output::Input { input, template });
                    continue;
                }
                let fresh = output
                    .device_buffer()
                    .filter(|buf| recording.binds(buf.buf) && recording.produced(buf.buf));
                let Some(buf) = fresh else {
                    plans.push(Output::Fixed(template));
                    continue;
                };
                let group = match slots[slot_inputs.len()..]
                    .iter()
                    .position(|slot| *slot == buf.buf)
                {
                    Some(group) => group,
                    None => {
                        slots.push(buf.buf);
                        groups.push((buf.len(), buf.dtype()));
                        groups.len() - 1
                    }
                };
                plans.push(Output::Fresh { group, template });
            }
            Replay {
                recording: recording.with_slots(&slots),
                inputs: slot_inputs,
                groups,
                outputs: plans,
            }
        }

        pub(super) fn run<E: From<TensorError>>(
            &self,
            inputs: &[Tensor],
        ) -> Result<Vec<Tensor>, E> {
            let missing = || TensorError::NotDeviceResident;
            let mut bindings = Vec::with_capacity(self.inputs.len() + self.groups.len());
            for &at in &self.inputs {
                let input = inputs.get(at).ok_or_else(missing)?;
                bindings.push(handle(input).ok_or_else(missing)?);
            }
            let Some(first) = inputs.iter().find_map(Tensor::device_buffer) else {
                return Err(missing().into());
            };
            let gpu = first.gpu();
            let mut fresh: Vec<Option<DeviceBuffer>> = Vec::with_capacity(self.groups.len());
            for &(len, dtype) in &self.groups {
                let buf = gpu
                    .alloc_dev_dtype(len, dtype)
                    .map_err(TensorError::Device)?;
                bindings.push(buf.buf);
                fresh.push(Some(buf));
            }
            self.recording
                .replay(&bindings)
                .map_err(TensorError::Device)?;
            let mut made: Vec<Option<Tensor>> = vec![None; self.groups.len()];
            let mut results = Vec::with_capacity(self.outputs.len());
            for plan in &self.outputs {
                let result = match plan {
                    Output::Fixed(tensor) => tensor.clone(),
                    Output::Input { input, template } => {
                        inputs.get(*input).ok_or_else(missing)?.view_like(template)
                    }
                    Output::Fresh { group, template } => {
                        match made.get(*group).cloned().flatten() {
                            Some(base) => base.view_like(template),
                            None => {
                                let buf = fresh
                                    .get_mut(*group)
                                    .and_then(Option::take)
                                    .ok_or_else(missing)?;
                                let tensor = template.rebound(buf).ok_or_else(missing)?;
                                if let Some(slot) = made.get_mut(*group) {
                                    *slot = Some(tensor.clone());
                                }
                                tensor
                            }
                        }
                    }
                };
                results.push(result);
            }
            Ok(results)
        }
    }
}

#[cfg(test)]
mod tests {
    use std::slice::from_ref;

    use super::*;
    use crate::device::Device;
    use crate::trace::TraceResult;
    use crate::trace::check::{assert_close, gpu, host, rand};

    fn step(v: &[Tensor]) -> TraceResult<Vec<Tensor>> {
        let (x, w) = (&v[0], &v[1]);
        let h = x.matmul(w)?.gelu()?.mul_scalar(0.5)?;
        let row = h.sum(&[0], true)?.softmax(1)?;
        Ok(vec![h.add(&row)?, row.transpose(0, 1)?, w.clone()])
    }

    #[test]
    fn replay_is_bit_identical_and_reads_new_inputs() {
        let Some(device) = gpu() else { return };
        let recorded = capture(step);
        let first = [rand(&[4, 3], 1, &device), rand(&[3, 5], 2, &device)];
        let kept = recorded.call(&first).unwrap();
        let second = [rand(&[4, 3], 3, &device), rand(&[3, 5], 4, &device)];
        let replayed = recorded.call(&second).unwrap();
        let third = [rand(&[4, 3], 5, &device), rand(&[3, 5], 6, &device)];
        let again = recorded.call(&third).unwrap();
        assert_eq!((recorded.recorded(), recorded.replayed()), (1, 2));
        assert_close(&kept, &step(&first).unwrap(), 0.0);
        assert_close(&replayed, &step(&second).unwrap(), 0.0);
        assert_close(&again, &step(&third).unwrap(), 0.0);
        assert_eq!(host(&again[2]), host(&third[1]));
    }

    #[test]
    fn new_shape_or_layout_records_again() {
        let Some(device) = gpu() else { return };
        let recorded = capture(step);
        let w = rand(&[3, 5], 2, &device);
        for rows in [4, 6, 4] {
            let x = rand(&[rows, 3], rows as u64, &device);
            let inputs = [x, w.clone()];
            assert_close(
                &recorded.call(&inputs).unwrap(),
                &step(&inputs).unwrap(),
                0.0,
            );
        }
        let wide = rand(&[3, 4], 9, &device).transpose(0, 1).unwrap();
        let inputs = [wide, w];
        assert_close(
            &recorded.call(&inputs).unwrap(),
            &step(&inputs).unwrap(),
            0.0,
        );
        assert_eq!((recorded.recorded(), recorded.replayed()), (3, 1));
    }

    #[test]
    fn host_reads_and_host_devices_run_plain() {
        let mut devices = vec![Device::cpu()];
        devices.extend(gpu());
        for device in devices {
            let recorded = capture(|v: &[Tensor]| -> TraceResult<Vec<Tensor>> {
                let total = v[0].sum(&[0, 1], false)?.to(&Device::cpu())?;
                let scale = f64::from(total.to_vec::<f32>()?[0]);
                Ok(vec![v[0].mul_scalar(scale)?])
            });
            for seed in [1, 2, 3] {
                let x = rand(&[2, 3], seed, &device);
                let total: f32 = host(&x).iter().sum();
                let want = x.mul_scalar(f64::from(total)).unwrap();
                assert_close(&recorded.call(&[x]).unwrap(), &[want], 1e-6);
            }
            assert_eq!((recorded.recorded(), recorded.replayed()), (0, 0));
        }
        let Some(device) = gpu() else { return };
        let mixed = capture(|v: &[Tensor]| -> TraceResult<Vec<Tensor>> {
            Ok(vec![v[1].add(&v[0].to(&v[1].device())?)?])
        });
        for seed in [1, 2, 3] {
            let (x, y) = (rand(&[2], seed, &Device::cpu()), rand(&[2], 9, &device));
            let want = y.add(&x.to(&device).unwrap()).unwrap();
            assert_close(&mixed.call(&[x, y]).unwrap(), &[want], 1e-6);
        }
        assert_eq!((mixed.recorded(), mixed.replayed()), (0, 0));
    }

    #[test]
    fn planned_storage_keeps_intermediates_of_every_size_apart() {
        let Some(device) = gpu() else { return };
        let chain = |v: &[Tensor]| -> TraceResult<Vec<Tensor>> {
            let mut h = v[0].mul_scalar(1.5)?;
            let mut kept = Vec::new();
            for k in 0..6 {
                let wide = Tensor::cat(&[h.clone(), h.add_scalar(k as f64)?], 0)?;
                let half = wide.narrow(k, h.dims()[0] / 2 + k, 0)?.mul_scalar(0.5)?;
                kept.push(half.sum(&[0], true)?);
                h = Tensor::cat(&[half.clone(), half.neg()?], 0)?.exp()?;
            }
            kept.push(h);
            Ok(kept)
        };
        let recorded = capture(chain);
        for seed in 1..5 {
            let x = rand(&[64], seed, &device);
            assert_close(
                &recorded.call(from_ref(&x)).unwrap(),
                &chain(&[x]).unwrap(),
                0.0,
            );
        }
        assert_eq!((recorded.recorded(), recorded.replayed()), (1, 3));
    }
}
