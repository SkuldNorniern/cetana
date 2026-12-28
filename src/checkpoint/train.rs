use std::collections::BTreeMap;
use std::path::Path;

use super::error::{CheckpointError, CheckpointResult};
use super::module::tree_from;
use super::read::load;
use super::write::save;
use crate::device::Device;
use crate::tree::{Tree, named_leaves};

const VERSION_KEY: &str = "cetana.train.version";
const VERSION: &str = "1";
const STEP_KEY: &str = "cetana.train.step";
const EPOCH_KEY: &str = "cetana.train.epoch";
const BATCHES_KEY: &str = "cetana.train.batches_done";
const SEED_KEY: &str = "cetana.train.rng_seed";
const OFFSET_KEY: &str = "cetana.train.rng_offset";

/// Where a training run stood when it was saved: enough to continue it as if it had not
/// stopped. The learning rate schedules are functions of `step`, and the data loader
/// resumes with [`DataLoader::iter_from`](crate::data::DataLoader::iter_from) at `epoch`
/// and `batches_done`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct TrainProgress {
    /// Optimizer steps taken.
    pub step: u64,
    /// Epoch being read.
    pub epoch: u64,
    /// Batches of that epoch already consumed.
    pub batches_done: u64,
    /// Seed of the run's random stream, for [`Tensor::random_key`](crate::tensor::Tensor::random_key).
    pub rng_seed: u64,
    /// Next offset of that stream, for [`Tensor::random_key`](crate::tensor::Tensor::random_key).
    pub rng_offset: u64,
}

/// Write `state`, everything a run needs to continue such as the model with its
/// optimizer, average and scaler states in a tuple, and `progress` to `path` as one
/// safetensors file, atomically as [`save`] does.
pub fn save_train_state(
    path: impl AsRef<Path>,
    state: &impl Tree,
    progress: &TrainProgress,
) -> CheckpointResult<()> {
    let metadata = BTreeMap::from([
        (VERSION_KEY.to_owned(), VERSION.to_owned()),
        (STEP_KEY.to_owned(), progress.step.to_string()),
        (EPOCH_KEY.to_owned(), progress.epoch.to_string()),
        (BATCHES_KEY.to_owned(), progress.batches_done.to_string()),
        (SEED_KEY.to_owned(), progress.rng_seed.to_string()),
        (OFFSET_KEY.to_owned(), progress.rng_offset.to_string()),
    ]);
    save(path, &named_leaves(state), Some(&metadata))
}

fn number(metadata: &BTreeMap<String, String>, key: &'static str) -> CheckpointResult<u64> {
    let text = metadata
        .get(key)
        .ok_or(CheckpointError::MissingMetadata { key })?;
    let canonical = text.len() <= 20 && text.bytes().all(|b| b.is_ascii_digit());
    match text.parse::<u64>() {
        Ok(value) if canonical => Ok(value),
        _ => Err(CheckpointError::BadMetadata { key }),
    }
}

fn progress_of(metadata: &BTreeMap<String, String>) -> CheckpointResult<TrainProgress> {
    if metadata.get(VERSION_KEY).map(String::as_str) != Some(VERSION) {
        return Err(CheckpointError::BadMetadata { key: VERSION_KEY });
    }
    Ok(TrainProgress {
        step: number(metadata, STEP_KEY)?,
        epoch: number(metadata, EPOCH_KEY)?,
        batches_done: number(metadata, BATCHES_KEY)?,
        rng_seed: number(metadata, SEED_KEY)?,
        rng_offset: number(metadata, OFFSET_KEY)?,
    })
}

/// What [`save_train_state`] wrote, as `like` rebuilt from the file, and the saved
/// progress. Every leaf must match in name, shape and dtype and the file may hold nothing
/// else. Tensors are staged on `device` and moved to the device of the leaf they replace.
pub fn load_train_state<T: Tree>(
    path: impl AsRef<Path>,
    like: &T,
    device: &Device,
) -> CheckpointResult<(T, TrainProgress)> {
    let (tensors, metadata) = load(path, device)?;
    let progress = progress_of(&metadata)?;
    Ok((tree_from(&tensors, like)?, progress))
}
#[cfg(test)]
mod tests {
    use std::fs;

    use numina::DType;

    use super::super::temp_path;
    use super::*;
    use crate::data::{DataLoader, ShuffledSampler, TensorDataset};
    use crate::nn::functional::dropout;
    use crate::nn::loss::{Reduction, mse};
    use crate::nn::{Activation, Linear, Module, NnResult, Sequential, gpu_device};
    use crate::optim::{
        Adam, AdamConfig, AdamState, Ema, EmaState, GradScaler, Hyper, LrSchedule, OneCycle,
        Optimizer, ScalerConfig, ScalerState, Sgd, SgdConfig,
    };
    use crate::tensor::Tensor;
    use crate::trace::value_and_grad_aux;
    use crate::tree::{Tree, from_leaves, leaves};

    fn copy<T: Tree>(tree: &T) -> T {
        from_leaves(tree, leaves(tree)).unwrap()
    }

    type State = (Sequential, AdamState, EmaState<Sequential>, ScalerState);

    struct Run {
        state: State,
        adam: Adam,
        scaler: GradScaler,
        progress: TrainProgress,
        device: Device,
    }

    fn net(seed: u64, device: &Device) -> Sequential {
        Sequential::new()
            .push(Linear::new(3, 8, true, seed, DType::F32, device).unwrap())
            .push(Activation::Tanh)
            .push(Linear::new(8, 1, true, seed + 2, DType::F32, device).unwrap())
    }

    impl Run {
        fn new(seed: u64, device: &Device) -> Run {
            let net = net(seed, device);
            let adam = Adam::new(AdamConfig {
                decoupled_weight_decay: true,
                ..AdamConfig::default()
            })
            .unwrap();
            let opt = adam.init_with(&net, |_, _| Hyper::decay(0.01)).unwrap();
            let ema = Ema { decay: 0.9 }.init(&net).unwrap();
            let scaler = GradScaler::new(ScalerConfig::default()).unwrap();
            let scaled = scaler.init(device).unwrap();
            Run {
                state: (net, opt, ema, scaled),
                adam,
                scaler,
                progress: TrainProgress {
                    rng_seed: 11,
                    ..TrainProgress::default()
                },
                device: device.clone(),
            }
        }

        fn loader(&self) -> DataLoader {
            let cpu = Device::cpu();
            let x: Vec<f32> = (0..48).map(|i| ((i * 7) % 11) as f32 * 0.2 - 1.0).collect();
            let y: Vec<f32> = (0..16).map(|i| (i as f32 * 0.5).sin()).collect();
            let x = Tensor::from_vec(x, &[16, 3], &cpu).unwrap();
            let y = Tensor::from_vec(y, &[16, 1], &cpu).unwrap();
            DataLoader::new(TensorDataset::new(&[x, y]).unwrap(), 4, &self.device)
                .unwrap()
                .sampler(ShuffledSampler::new(7))
                .drop_last(true)
        }

        fn train(&mut self, until: u64) -> Vec<f32> {
            let schedule = OneCycle::new(0.05, 12);
            let loader = self.loader();
            let mut losses = Vec::new();
            while self.progress.step < until {
                let skip = self.progress.batches_done as usize;
                for batch in loader.iter_from(self.progress.epoch, skip) {
                    let batch = batch.unwrap();
                    let key = Tensor::random_key(
                        self.progress.rng_seed,
                        self.progress.rng_offset,
                        &self.device,
                    )
                    .unwrap();
                    let (net, opt, ema, scaled) = &mut self.state;
                    let scaler = &self.scaler;
                    let data = (batch.tensors[0].clone(), batch.tensors[1].clone(), key);
                    let loss = |net: &Sequential,
                                (x, y, key): &(Tensor, Tensor, Tensor)|
                     -> NnResult<(Tensor, Tensor)> {
                        let out = dropout(&net.forward(x)?, 0.2, key)?;
                        let loss = mse(&out, y, Reduction::Mean)?;
                        Ok((loss.mul(&scaled.scale)?, loss))
                    };
                    let ((_, loss), grads) = value_and_grad_aux(loss)(net, &data).unwrap();
                    losses.push(loss.to(&Device::cpu()).unwrap().item::<f32>().unwrap());
                    let (grads, found_inf) = scaler.unscale(scaled, &grads).unwrap();
                    let lr = schedule.lr_tensor(self.progress.step as usize).unwrap();
                    self.adam
                        .update(opt, net, &grads, &lr, Some(&found_inf))
                        .unwrap();
                    scaler.update(scaled, &found_inf).unwrap();
                    Ema { decay: 0.9 }.update(ema, net).unwrap();
                    self.progress.step += 1;
                    self.progress.batches_done += 1;
                    self.progress.rng_offset += 1;
                    if self.progress.step >= until {
                        return losses;
                    }
                }
                self.progress.epoch += 1;
                self.progress.batches_done = 0;
            }
            losses
        }

        fn weights(&self) -> Vec<Vec<f32>> {
            leaves(&self.state)
                .iter()
                .map(|p| p.to(&Device::cpu()).unwrap().to_vec().unwrap())
                .collect()
        }
    }

    fn check_resume(device: &Device, label: &str) {
        let path = temp_path(label);
        let mut straight = Run::new(1, device);
        let want = straight.train(12);

        let mut first = Run::new(1, device);
        let head = first.train(6);
        let progress = first.progress;
        save_train_state(&path, &first.state, &progress).unwrap();

        let mut resumed = Run::new(90, device);
        let (state, loaded) = load_train_state(&path, &resumed.state, &Device::cpu()).unwrap();
        assert_eq!(loaded, progress);
        resumed.state = state;
        resumed.progress = loaded;
        let tail = resumed.train(12);
        assert_eq!(head, want[..6]);
        assert_eq!(tail, want[6..]);
        assert_eq!(resumed.weights(), straight.weights());
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn resumed_run_reproduces_the_loss_curve() {
        check_resume(&Device::cpu(), "resume-cpu");
        if let Some(gpu) = gpu_device() {
            check_resume(&gpu, "resume-gpu");
        }
    }

    #[test]
    fn mismatched_or_corrupt_files_are_rejected() {
        let cpu = Device::cpu();
        let path = temp_path("train-guard");
        let mut source = Run::new(1, &cpu);
        source.train(3);
        let progress = source.progress;
        save_train_state(&path, &source.state, &progress).unwrap();

        let target = Run::new(5, &cpu);
        let sgd = Sgd::new(SgdConfig {
            momentum: 0.9,
            ..SgdConfig::default()
        })
        .unwrap();
        let net = &target.state.0;
        let other = (
            copy(&target.state.0),
            sgd.init(net).unwrap(),
            copy(&target.state.2),
            target.state.3.clone(),
        );
        assert!(matches!(
            load_train_state(&path, &other, &cpu),
            Err(CheckpointError::MissingTensor { .. })
        ));
        assert!(matches!(
            load_train_state(
                &path,
                &(copy(&target.state.0), target.state.1.clone()),
                &cpu
            ),
            Err(CheckpointError::UnexpectedTensor { .. })
        ));

        let (tensors, mut metadata) = load(&path, &cpu).unwrap();
        for bad in ["-1", "99999999999999999999999", "0x10", ""] {
            metadata.insert(STEP_KEY.to_owned(), bad.to_owned());
            save(&path, &tensors, Some(&metadata)).unwrap();
            assert!(matches!(
                load_train_state(&path, &target.state, &cpu),
                Err(CheckpointError::BadMetadata { .. })
            ));
        }
        metadata.remove(STEP_KEY);
        save(&path, &tensors, Some(&metadata)).unwrap();
        assert!(matches!(
            load_train_state(&path, &target.state, &cpu),
            Err(CheckpointError::MissingMetadata { .. })
        ));
        let _ = fs::remove_file(&path);
    }
}
