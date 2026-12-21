use std::collections::VecDeque;
use std::error::Error;
use std::fmt::{Display, Formatter, Result as FmtResult};

use crate::autodiff::{AutodiffError, Var, with_no_grad};
use crate::collective::{CollectiveError, ProcessGroup};
use crate::device::Device;
use crate::nn::NnError;
use crate::tensor::{Tensor, TensorError};

/// Order in which a stage interleaves the forward and backward passes of its microbatches.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Schedule {
    /// Every forward pass, then every backward pass; a stage keeps the activations of all
    /// microbatches at once.
    GPipe,
    /// Forward passes up to the depth of the pipeline, then one backward per forward; a stage
    /// keeps at most as many microbatches as there are stages after it.
    OneFOneB,
}

/// Errors from running a [`Pipeline`].
#[derive(Debug)]
pub enum PipelineError {
    Collective(CollectiveError),
    Autodiff(AutodiffError),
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
            Self::Autodiff(error) => write!(f, "autodiff error: {error}"),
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
            Self::Autodiff(error) => Some(error),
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

impl From<AutodiffError> for PipelineError {
    fn from(error: AutodiffError) -> Self {
        Self::Autodiff(error)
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

    /// Forward and backward over `microbatches` microbatches, leaving the parameter gradients
    /// of this stage's modules accumulated and scaled by `1 / microbatches`, so a step matches
    /// one pass over the whole batch whose loss is the mean over its microbatches.
    ///
    /// `forward(i, input)` runs this stage on microbatch `i`: `input` is the previous stage's
    /// output, `None` on the first stage, which reads its own data; the last stage returns the
    /// scalar loss and the others the activation for the next stage. Every rank must call
    /// `step` with the same `microbatches`. `device` is where this rank's tensors live.
    ///
    /// The last stage returns the mean microbatch loss, left on the device; other stages
    /// return `None`.
    pub fn step(
        &self,
        microbatches: usize,
        device: &Device,
        mut forward: impl FnMut(usize, Option<&Var>) -> Result<Var, NnError>,
    ) -> PipelineResult<Option<Tensor>> {
        if microbatches == 0 {
            return Err(PipelineError::NoMicrobatches);
        }
        let (stage, stages) = (self.stage(), self.stages());
        let warmup = match self.schedule {
            Schedule::GPipe => microbatches,
            Schedule::OneFOneB => (stages - 1 - stage).min(microbatches),
        };
        let mut held: VecDeque<(Option<Var>, Var)> = VecDeque::new();
        let mut total: Option<Tensor> = None;
        for i in 0..microbatches {
            let input = if self.is_first() {
                None
            } else {
                Some(Var::leaf(self.group.recv(stage - 1, device)?, true))
            };
            let out = forward(i, input.as_ref())?;
            if self.is_last() {
                total = Some(self.add_loss(total, &out)?);
            } else {
                self.group.send(&out.value(), stage + 1)?;
            }
            held.push_back((input, out));
            if i >= warmup {
                self.backward(&mut held, microbatches, device)?;
            }
        }
        while !held.is_empty() {
            self.backward(&mut held, microbatches, device)?;
        }
        total
            .map(|sum| sum.div_scalar(microbatches as f64))
            .transpose()
            .map_err(PipelineError::from)
    }

    /// Like [`step`](Self::step) without gradients: the mean microbatch loss on the last stage.
    pub fn evaluate(
        &self,
        microbatches: usize,
        device: &Device,
        mut forward: impl FnMut(usize, Option<&Var>) -> Result<Var, NnError>,
    ) -> PipelineResult<Option<Tensor>> {
        if microbatches == 0 {
            return Err(PipelineError::NoMicrobatches);
        }
        let stage = self.stage();
        let mut total: Option<Tensor> = None;
        for i in 0..microbatches {
            let input = if self.is_first() {
                None
            } else {
                Some(Var::new(self.group.recv(stage - 1, device)?))
            };
            let out = with_no_grad(|| forward(i, input.as_ref()))?;
            if self.is_last() {
                total = Some(self.add_loss(total, &out)?);
            } else {
                self.group.send(&out.value(), stage + 1)?;
            }
        }
        total
            .map(|sum| sum.div_scalar(microbatches as f64))
            .transpose()
            .map_err(PipelineError::from)
    }

    fn add_loss(&self, total: Option<Tensor>, loss: &Var) -> PipelineResult<Tensor> {
        let value = loss.value();
        if value.numel() != 1 {
            return Err(PipelineError::LossNotScalar {
                dims: value.dims().to_vec(),
            });
        }
        Ok(match total {
            Some(total) => total.add(&value)?,
            None => value,
        })
    }

    fn backward(
        &self,
        held: &mut VecDeque<(Option<Var>, Var)>,
        microbatches: usize,
        device: &Device,
    ) -> PipelineResult<()> {
        let Some((input, out)) = held.pop_front() else {
            return Ok(());
        };
        if self.is_last() {
            out.mul_scalar(1.0 / microbatches as f64)?.backward()?;
        } else {
            let grad = self.group.recv(self.stage() + 1, device)?;
            out.backward_with(grad)?;
        }
        if let Some(input) = input {
            let grad = match input.grad() {
                Some(grad) => grad,
                None => Tensor::zeros(&input.dims(), input.dtype(), device)?,
            };
            self.group.send(&grad, self.stage() - 1)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::thread;

    use numina::DType;

    use super::*;
    #[cfg(feature = "gpu")]
    use crate::device::devices;
    use crate::nn::{BlockNorm, Module, TransformerBlock};

    const EMBD: usize = 8;

    fn block(index: usize, device: &Device) -> TransformerBlock {
        let norm = BlockNorm::Layer(1e-5);
        TransformerBlock::new(EMBD, 2, 6, norm, 10 * index as u64 + 1, DType::F32, device).unwrap()
    }

    fn microbatch(i: usize, device: &Device) -> Var {
        let values: Vec<f32> = (0..2 * 5 * EMBD)
            .map(|k| (((k + 13 * i) * 37 % 101) as f32 - 50.0) / 50.0)
            .collect();
        Var::new(Tensor::from_vec(values, &[2, 5, EMBD], device).unwrap())
    }

    fn square_mean(out: &Var) -> Result<Var, NnError> {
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
        let mut want_loss = 0.0;
        for i in 0..microbatches {
            let mut x = microbatch(i, &devices[0]);
            for layer in &reference {
                x = layer.forward(&x).unwrap();
            }
            let loss = square_mean(&x).unwrap();
            want_loss += host(&loss.value())[0] / microbatches as f32;
            loss.mul_scalar(1.0 / microbatches as f64)
                .unwrap()
                .backward()
                .unwrap();
        }
        let groups = ProcessGroup::local(stages).unwrap();
        thread::scope(|scope| {
            for (group, device) in groups.into_iter().zip(&devices) {
                let reference = &reference;
                scope.spawn(move || {
                    let stage = group.rank();
                    let layer = block(stage, device);
                    let pipeline = Pipeline::new(group, schedule);
                    let forward = |i: usize, input: Option<&Var>| {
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
                    let loss = pipeline.step(microbatches, device, forward).unwrap();
                    assert_eq!(loss.is_some(), pipeline.is_last());
                    if let Some(loss) = loss {
                        close("loss", &host(&loss), &[want_loss], tol);
                    }
                    let want = reference[stage].parameter_vars();
                    for (got, want) in layer.parameter_vars().iter().zip(&want) {
                        close(
                            "grad",
                            &host(&got.grad().unwrap()),
                            &host(&want.grad().unwrap()),
                            tol,
                        );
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
        let forward = |_: usize, _: Option<&Var>| Ok(microbatch(0, &Device::cpu()));
        assert!(matches!(
            solo.step(0, &cpu, forward),
            Err(PipelineError::NoMicrobatches)
        ));
        assert!(matches!(
            solo.step(1, &cpu, forward),
            Err(PipelineError::LossNotScalar { .. })
        ));
    }
}
