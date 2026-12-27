use std::collections::VecDeque;

use super::error::{DistributedError, DistributedResult};
use super::group::Group;
use crate::nn::NnError;
use crate::tensor::Tensor;
use crate::trace::vjp;
use crate::tree::{Tree, from_leaves, leaves};

/// Order in which a stage interleaves the forward and backward passes of its microbatches.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Schedule {
    /// Every forward pass, then every backward pass; a stage keeps the inputs of all
    /// microbatches at once.
    GPipe,
    /// Forward passes up to the depth of the pipeline, then one backward per forward; a stage
    /// keeps the inputs of at most as many microbatches as there are stages after it.
    OneFOneB,
}

/// One stage of a model split into consecutive stages, one per rank of a group, stage `r` on
/// rank `r`. Activations travel to the next stage and their gradients back through the
/// group's point-to-point transfers, in process or over TCP.
pub struct Pipeline {
    group: Group,
    schedule: Schedule,
}

impl Pipeline {
    pub fn new(group: Group, schedule: Schedule) -> Pipeline {
        Pipeline { group, schedule }
    }

    /// This rank's stage.
    pub fn stage(&self) -> usize {
        self.group.rank()
    }

    pub fn stages(&self) -> usize {
        self.group.size()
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
    /// on the way back. Every rank must call `step` with the same `microbatches`.
    pub fn step<P: Tree>(
        &self,
        params: &P,
        microbatches: usize,
        forward: impl Fn(&P, usize, Option<&Tensor>) -> Result<Tensor, NnError>,
    ) -> DistributedResult<(Option<Tensor>, P)> {
        if microbatches == 0 {
            return Err(DistributedError::NoMicrobatches);
        }
        let (stage, stages) = (self.stage(), self.stages());
        let warmup = match self.schedule {
            Schedule::GPipe => microbatches,
            Schedule::OneFOneB => (stages - 1 - stage).min(microbatches),
        };
        let mut held: VecDeque<Held> = VecDeque::new();
        let mut total: Option<Tensor> = None;
        let mut grads: Option<Vec<Tensor>> = None;
        let mut back = |held: &mut VecDeque<Held>| -> DistributedResult<()> {
            let Some(next) = held.pop_front() else {
                return Ok(());
            };
            let found = self.backward(params, next, microbatches, &forward)?;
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
                false => Some(self.group.recv(stage - 1).wait()?),
            };
            let out = forward(params, i, input.as_ref())?;
            if self.is_last() {
                total = Some(self.add_loss(total, &out)?);
            } else {
                self.group.send(&out, stage + 1).wait()?;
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
        mut forward: impl FnMut(usize, Option<&Tensor>) -> Result<Tensor, NnError>,
    ) -> DistributedResult<Option<Tensor>> {
        if microbatches == 0 {
            return Err(DistributedError::NoMicrobatches);
        }
        let stage = self.stage();
        let mut total: Option<Tensor> = None;
        for i in 0..microbatches {
            let input = match self.is_first() {
                true => None,
                false => Some(self.group.recv(stage - 1).wait()?),
            };
            let out = forward(i, input.as_ref())?;
            if self.is_last() {
                total = Some(self.add_loss(total, &out)?);
            } else {
                self.group.send(&out, stage + 1).wait()?;
            }
        }
        total
            .map(|sum| sum.div_scalar(microbatches as f64))
            .transpose()
            .map_err(DistributedError::from)
    }

    fn add_loss(&self, total: Option<Tensor>, loss: &Tensor) -> DistributedResult<Tensor> {
        if loss.numel() != 1 {
            return Err(DistributedError::LossNotScalar {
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
        forward: &impl Fn(&P, usize, Option<&Tensor>) -> Result<Tensor, NnError>,
    ) -> DistributedResult<Vec<Tensor>> {
        let cotangent = match self.is_last() {
            true => Tensor::full(
                &held.out_dims,
                1.0 / microbatches as f64,
                held.out_dtype,
                self.group.device(),
            )?,
            false => self.group.recv(self.stage() + 1).wait()?,
        };
        let mut primals = leaves(params);
        let count = primals.len();
        primals.extend(held.input.iter().cloned());
        let run = |v: &[Tensor]| -> DistributedResult<Vec<Tensor>> {
            let rebuilt = from_leaves(params, v[..count].to_vec())?;
            Ok(vec![forward(&rebuilt, held.index, v.get(count))?])
        };
        let (_, mut grads) = vjp(run, &primals, &[cotangent])?;
        if held.input.is_some()
            && let Some(grad) = grads.pop()
        {
            self.group.send(&grad, self.stage() - 1).wait()?;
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

fn zeros_like(tensors: &[Tensor]) -> DistributedResult<Vec<Tensor>> {
    tensors
        .iter()
        .map(|t| Ok(Tensor::zeros(t.dims(), t.dtype(), &t.device())?))
        .collect()
}
#[cfg(test)]
mod tests {
    use numina::DType;

    use super::super::group::tests::{drive, run_join};
    use super::*;
    use crate::device::Device;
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

    /// Run every stage of a pipeline of `stages` stages through `on`, which calls the body
    /// once per rank of some group, and check it against one rank running all stages.
    fn run(
        stages: usize,
        schedule: Schedule,
        microbatches: usize,
        tol: f32,
        on: impl FnOnce(&(dyn Fn(Group) + Sync)),
    ) {
        let cpu = Device::cpu();
        let reference: Vec<TransformerBlock> = (0..stages).map(|s| block(s, &cpu)).collect();
        let whole = |layers: &Vec<TransformerBlock>, (): &()| {
            let mut total: Option<Tensor> = None;
            for i in 0..microbatches {
                let loss = square_mean(&layers.forward(&microbatch(i, &cpu))?)?;
                total = Some(match total {
                    Some(total) => total.add(&loss)?,
                    None => loss,
                });
            }
            let total = total.ok_or(DistributedError::NoMicrobatches)?;
            Ok::<_, DistributedError>(total.div_scalar(microbatches as f64)?)
        };
        let (want_loss, want_grads) = value_and_grad(whole)(&reference, &()).unwrap();
        let want_loss = host(&want_loss)[0];
        on(&|group: Group| {
            let stage = group.rank();
            let device = group.device().clone();
            let layer = block(stage, &device);
            let pipeline = Pipeline::new(group, schedule);
            let forward = |layer: &TransformerBlock, i: usize, input: Option<&Tensor>| {
                let x = match input {
                    Some(x) => x.clone(),
                    None => microbatch(i, &device),
                };
                let out = layer.forward(&x)?;
                if pipeline.is_last() {
                    square_mean(&out)
                } else {
                    Ok(out)
                }
            };
            let (loss, grads) = pipeline.step(&layer, microbatches, forward).unwrap();
            assert_eq!(loss.is_some(), pipeline.is_last());
            if let Some(loss) = loss {
                close("loss", &host(&loss), &[want_loss], tol);
            }
            let want = leaves(&want_grads[stage]);
            for (got, want) in leaves(&grads).iter().zip(&want) {
                close("grad", &host(got), &host(want), tol);
            }
            let seen = pipeline
                .evaluate(microbatches, |i, input| forward(&layer, i, input))
                .unwrap();
            if let Some(seen) = seen {
                close("evaluate", &host(&seen), &[want_loss], tol);
            }
        });
    }

    #[test]
    fn stages_match_accumulated_single_rank_gradients() {
        for schedule in [Schedule::GPipe, Schedule::OneFOneB] {
            for (stages, microbatches) in [(3, 5), (3, 2), (2, 1)] {
                run(stages, schedule, microbatches, 1e-4, |body| {
                    drive(Group::local(&vec![Device::cpu(); stages]).unwrap(), body);
                });
            }
            run(2, schedule, 3, 1e-4, |body| {
                run_join(2, 1, 2, body);
            });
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
            run(2, schedule, 4, 2e-3, |body| {
                drive(Group::local(&[a.clone(), b.clone()]).unwrap(), body);
            });
        }
    }

    #[test]
    fn rejects_empty_steps_and_non_scalar_losses() {
        let solo = Pipeline::new(Group::solo(&Device::cpu()).unwrap(), Schedule::GPipe);
        let forward = |_: &(), _: usize, _: Option<&Tensor>| Ok(microbatch(0, &Device::cpu()));
        assert!(matches!(
            solo.step(&(), 0, forward),
            Err(DistributedError::NoMicrobatches)
        ));
        assert!(matches!(
            solo.step(&(), 1, forward),
            Err(DistributedError::LossNotScalar { .. })
        ));
    }
}
