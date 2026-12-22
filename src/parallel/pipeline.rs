use std::collections::VecDeque;
use std::error::Error;
use std::fmt::{Display, Formatter, Result as FmtResult};

use crate::collective::{CollectiveError, ProcessGroup};
use crate::device::Device;
use crate::nn::NnError;
use crate::tensor::{Tensor, TensorError};
use crate::trace::{TraceError, vjp};
use crate::tree::{Tree, TreeError, from_leaves, leaves};

/// Order in which a stage interleaves the forward and backward passes of its microbatches.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Schedule {
    /// Every forward pass, then every backward pass; a stage keeps the inputs of all
    /// microbatches at once.
    GPipe,
    /// Forward passes up to the depth of the pipeline, then one backward per forward; a stage
    /// keeps the inputs of at most as many microbatches as there are stages after it.
    OneFOneB,
}

/// Errors from running a [`Pipeline`].
#[derive(Debug)]
pub enum PipelineError {
    Collective(CollectiveError),
    Trace(TraceError),
    Tensor(TensorError),
    /// The stage function failed.
    Stage(NnError),
    NoMicrobatches,
    /// The last stage's function returned something other than a single value.
    LossNotScalar {
        dims: Vec<usize>,
    },
}

impl Display for PipelineError {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        match self {
            Self::Collective(error) => write!(f, "collective error: {error}"),
            Self::Trace(error) => write!(f, "trace error: {error}"),
            Self::Tensor(error) => write!(f, "tensor error: {error}"),
            Self::Stage(error) => write!(f, "stage error: {error}"),
            Self::NoMicrobatches => write!(f, "a pipeline step needs at least one microbatch"),
            Self::LossNotScalar { dims } => {
                write!(
                    f,
                    "the last stage returned shape {dims:?}, not a scalar loss"
                )
            }
        }
    }
}

impl Error for PipelineError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Collective(error) => Some(error),
            Self::Trace(error) => Some(error),
            Self::Tensor(error) => Some(error),
            Self::Stage(error) => Some(error),
            _ => None,
        }
    }
}

impl From<CollectiveError> for PipelineError {
    fn from(error: CollectiveError) -> Self {
        Self::Collective(error)
    }
}

impl From<TraceError> for PipelineError {
    fn from(error: TraceError) -> Self {
        match error {
            TraceError::Tensor(error) => Self::Tensor(error),
            error => Self::Trace(error),
        }
    }
}

impl From<TreeError> for PipelineError {
    fn from(error: TreeError) -> Self {
        Self::Trace(error.into())
    }
}

impl From<TensorError> for PipelineError {
    fn from(error: TensorError) -> Self {
        Self::Tensor(error)
    }
}

impl From<NnError> for PipelineError {
    fn from(error: NnError) -> Self {
        Self::Stage(error)
    }
}

/// Result alias for [`PipelineError`].
pub type PipelineResult<T> = Result<T, PipelineError>;

/// One stage of a model split into consecutive stages, one per rank of a group of in-process
/// ranks, stage `r` on rank `r`. Activations travel to the next stage and their gradients
/// back through the group's point-to-point transfers.
pub struct Pipeline {
    group: ProcessGroup,
    schedule: Schedule,
}

impl Pipeline {
    pub fn new(group: ProcessGroup, schedule: Schedule) -> Pipeline {
        Pipeline { group, schedule }
    }

    /// This rank's stage.
    pub fn stage(&self) -> usize {
        self.group.rank()
    }

    pub fn stages(&self) -> usize {
        self.group.world_size()
    }

    pub fn is_first(&self) -> bool {
        self.stage() == 0
    }

    pub fn is_last(&self) -> bool {
        self.stage() + 1 == self.stages()
    }

    /// Forward and backward over `microbatches` microbatches: the gradient of this stage's
    /// `params` scaled by `1 / microbatches`, so a step matches one pass over the whole batch
    /// whose loss is the mean over its microbatches, and on the last stage the mean
    /// microbatch loss, left on the device.
    ///
    /// `forward(params, i, input)` runs this stage on microbatch `i`: `input` is the previous
    /// stage's output, `None` on the first stage, which reads its own data; the last stage
    /// returns the scalar loss and the others the activation for the next stage. A stage
    /// keeps only its inputs between the passes and runs `forward` again under the gradient
    /// on the way back. Every rank must call `step` with the same `microbatches`. `device` is
    /// where this rank's tensors live.
    pub fn step<P: Tree>(
        &self,
        params: &P,
        microbatches: usize,
        device: &Device,
        forward: impl Fn(&P, usize, Option<&Tensor>) -> Result<Tensor, NnError>,
    ) -> PipelineResult<(Option<Tensor>, P)> {
        if microbatches == 0 {
            return Err(PipelineError::NoMicrobatches);
        }
        let (stage, stages) = (self.stage(), self.stages());
        let warmup = match self.schedule {
            Schedule::GPipe => microbatches,
            Schedule::OneFOneB => (stages - 1 - stage).min(microbatches),
        };
        let mut held: VecDeque<Held> = VecDeque::new();
        let mut total: Option<Tensor> = None;
        let mut grads: Option<Vec<Tensor>> = None;
        let mut back = |held: &mut VecDeque<Held>| -> PipelineResult<()> {
            let Some(next) = held.pop_front() else {
                return Ok(());
            };
            let found = self.backward(params, next, microbatches, device, &forward)?;
            grads = Some(match grads.take() {
                Some(sum) => sum
                    .iter()
                    .zip(&found)
                    .map(|(a, b)| a.add(b))
                    .collect::<Result<_, _>>()?,
                None => found,
            });
            Ok(())
        };
        for i in 0..microbatches {
            let input = match self.is_first() {
                true => None,
                false => Some(self.group.recv(stage - 1, device)?),
            };
            let out = forward(params, i, input.as_ref())?;
            if self.is_last() {
                total = Some(self.add_loss(total, &out)?);
            } else {
                self.group.send(&out, stage + 1)?;
            }
            held.push_back(Held {
                index: i,
                input,
                out_dims: out.dims().to_vec(),
                out_dtype: out.dtype(),
            });
            if i >= warmup {
                back(&mut held)?;
            }
        }
        while !held.is_empty() {
            back(&mut held)?;
        }
        let grads = match grads {
            Some(grads) => from_leaves(params, grads)?,
            None => from_leaves(params, zeros_like(&leaves(params))?)?,
        };
        let loss = total
            .map(|sum| sum.div_scalar(microbatches as f64))
            .transpose()?;
        Ok((loss, grads))
    }

    /// Like [`step`](Self::step) without gradients: the mean microbatch loss on the last stage.
    pub fn evaluate(
        &self,
        microbatches: usize,
        device: &Device,
        mut forward: impl FnMut(usize, Option<&Tensor>) -> Result<Tensor, NnError>,
    ) -> PipelineResult<Option<Tensor>> {
        if microbatches == 0 {
            return Err(PipelineError::NoMicrobatches);
        }
        let stage = self.stage();
        let mut total: Option<Tensor> = None;
        for i in 0..microbatches {
            let input = match self.is_first() {
                true => None,
                false => Some(self.group.recv(stage - 1, device)?),
            };
            let out = forward(i, input.as_ref())?;
            if self.is_last() {
                total = Some(self.add_loss(total, &out)?);
            } else {
                self.group.send(&out, stage + 1)?;
            }
        }
        total
            .map(|sum| sum.div_scalar(microbatches as f64))
            .transpose()
            .map_err(PipelineError::from)
    }

    fn add_loss(&self, total: Option<Tensor>, loss: &Tensor) -> PipelineResult<Tensor> {
        if loss.numel() != 1 {
            return Err(PipelineError::LossNotScalar {
                dims: loss.dims().to_vec(),
            });
        }
        Ok(match total {
            Some(total) => total.add(loss)?,
            None => loss.clone(),
        })
    }

    /// Gradients of `params` for one held microbatch, sending the input's gradient back.
    fn backward<P: Tree>(
        &self,
        params: &P,
        held: Held,
        microbatches: usize,
        device: &Device,
        forward: &impl Fn(&P, usize, Option<&Tensor>) -> Result<Tensor, NnError>,
    ) -> PipelineResult<Vec<Tensor>> {
        let cotangent = match self.is_last() {
            true => Tensor::full(
                &held.out_dims,
                1.0 / microbatches as f64,
                held.out_dtype,
                device,
            )?,
            false => self.group.recv(self.stage() + 1, device)?,
        };
        let mut primals = leaves(params);
        let count = primals.len();
        primals.extend(held.input.iter().cloned());
        let run = |v: &[Tensor]| -> PipelineResult<Vec<Tensor>> {
            let rebuilt = from_leaves(params, v[..count].to_vec())?;
            Ok(vec![forward(&rebuilt, held.index, v.get(count))?])
        };
        let (_, mut grads) = vjp(run, &primals, &[cotangent])?;
        if held.input.is_some()
            && let Some(grad) = grads.pop()
        {
            self.group.send(&grad, self.stage() - 1)?;
        }
        Ok(grads)
    }
}

/// What a stage keeps of a microbatch between its forward and backward passes.
struct Held {
    index: usize,
    input: Option<Tensor>,
    out_dims: Vec<usize>,
    out_dtype: numina::DType,
}

fn zeros_like(tensors: &[Tensor]) -> PipelineResult<Vec<Tensor>> {
    tensors
        .iter()
        .map(|t| Ok(Tensor::zeros(t.dims(), t.dtype(), &t.device())?))
        .collect()
}
#[cfg(test)]
mod tests {
    use std::thread;

    use numina::DType;

    use super::*;
    #[cfg(feature = "gpu")]
    use crate::device::devices;
    use crate::nn::{BlockNorm, Module, TransformerBlock};
    use crate::trace::value_and_grad;

    const EMBD: usize = 8;

    fn block(index: usize, device: &Device) -> TransformerBlock {
        let norm = BlockNorm::Layer(1e-5);
        TransformerBlock::new(EMBD, 2, 6, norm, 10 * index as u64 + 1, DType::F32, device).unwrap()
    }

    fn microbatch(i: usize, device: &Device) -> Tensor {
        let values: Vec<f32> = (0..2 * 5 * EMBD)
            .map(|k| (((k + 13 * i) * 37 % 101) as f32 - 50.0) / 50.0)
            .collect();
        Tensor::from_vec(values, &[2, 5, EMBD], device).unwrap()
    }

    fn square_mean(out: &Tensor) -> Result<Tensor, NnError> {
        Ok(out.mul(out)?.mean_all()?)
    }

    fn host(t: &Tensor) -> Vec<f32> {
        t.to(&Device::cpu()).unwrap().to_vec::<f32>().unwrap()
    }

    fn close(what: &str, got: &[f32], want: &[f32], tol: f32) {
        assert_eq!(got.len(), want.len(), "{what}");
        let scale = want.iter().fold(1.0f32, |m, v| m.max(v.abs()));
        for (g, w) in got.iter().zip(want) {
            assert!((g - w).abs() <= tol * scale, "{what}: {g} vs {w}");
        }
    }

    fn run(devices: Vec<Device>, schedule: Schedule, microbatches: usize, tol: f32) {
        let stages = devices.len();
        let reference: Vec<TransformerBlock> = (0..stages).map(|s| block(s, &devices[0])).collect();
        let whole = |layers: &Vec<TransformerBlock>, (): &()| {
            let mut total: Option<Tensor> = None;
            for i in 0..microbatches {
                let loss = square_mean(&layers.forward(&microbatch(i, &devices[0]))?)?;
                total = Some(match total {
                    Some(total) => total.add(&loss)?,
                    None => loss,
                });
            }
            let total = total.ok_or(PipelineError::NoMicrobatches)?;
            Ok::<_, PipelineError>(total.div_scalar(microbatches as f64)?)
        };
        let (want_loss, want_grads) = value_and_grad(whole)(&reference, &()).unwrap();
        let want_loss = host(&want_loss)[0];
        let want_grads = &want_grads;
        let groups = ProcessGroup::local(stages).unwrap();
        thread::scope(|scope| {
            for (group, device) in groups.into_iter().zip(&devices) {
                scope.spawn(move || {
                    let stage = group.rank();
                    let layer = block(stage, device);
                    let pipeline = Pipeline::new(group, schedule);
                    let forward = |layer: &TransformerBlock, i: usize, input: Option<&Tensor>| {
                        let x = match input {
                            Some(x) => x.clone(),
                            None => microbatch(i, device),
                        };
                        let out = layer.forward(&x)?;
                        if pipeline.is_last() {
                            square_mean(&out)
                        } else {
                            Ok(out)
                        }
                    };
                    let (loss, grads) = pipeline
                        .step(&layer, microbatches, device, forward)
                        .unwrap();
                    assert_eq!(loss.is_some(), pipeline.is_last());
                    if let Some(loss) = loss {
                        close("loss", &host(&loss), &[want_loss], tol);
                    }
                    let want = leaves(&want_grads[stage]);
                    for (got, want) in leaves(&grads).iter().zip(&want) {
                        close("grad", &host(got), &host(want), tol);
                    }
                    let seen = pipeline
                        .evaluate(microbatches, device, |i, input| {
                            let x = match input {
                                Some(x) => x.clone(),
                                None => microbatch(i, device),
                            };
                            let out = layer.forward(&x)?;
                            if pipeline.is_last() {
                                square_mean(&out)
                            } else {
                                Ok(out)
                            }
                        })
                        .unwrap();
                    if let Some(seen) = seen {
                        close("evaluate", &host(&seen), &[want_loss], tol);
                    }
                });
            }
        });
    }

    #[test]
    fn cpu_stages_match_accumulated_single_rank_gradients() {
        for schedule in [Schedule::GPipe, Schedule::OneFOneB] {
            run(vec![Device::cpu(); 3], schedule, 5, 1e-4);
            run(vec![Device::cpu(); 3], schedule, 2, 1e-4);
            run(vec![Device::cpu(); 2], schedule, 1, 1e-4);
        }
    }

    #[cfg(feature = "gpu")]
    #[test]
    fn two_gpu_stages_match_accumulated_single_rank_gradients() {
        let infos = devices();
        if infos.len() < 2 {
            println!("skipping: fewer than two adapters");
            return;
        }
        let (Ok(a), Ok(b)) = (Device::gpu(infos[0].ordinal), Device::gpu(infos[1].ordinal)) else {
            return;
        };
        for schedule in [Schedule::GPipe, Schedule::OneFOneB] {
            run(vec![a.clone(), b.clone()], schedule, 4, 2e-3);
        }
    }

    #[test]
    fn rejects_empty_steps_and_non_scalar_losses() {
        let cpu = Device::cpu();
        let solo = Pipeline::new(ProcessGroup::solo().unwrap(), Schedule::GPipe);
        let forward = |_: &(), _: usize, _: Option<&Tensor>| Ok(microbatch(0, &Device::cpu()));
        assert!(matches!(
            solo.step(&(), 0, &cpu, forward),
            Err(PipelineError::NoMicrobatches)
        ));
        assert!(matches!(
            solo.step(&(), 1, &cpu, forward),
            Err(PipelineError::LossNotScalar { .. })
        ));
    }
}
