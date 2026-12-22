use std::collections::BTreeMap;
use std::path::Path;

use super::error::{CheckpointError, CheckpointResult};
use super::module::check_module_state;
use super::read::load;
use super::write::save;
use crate::device::Device;
use crate::nn::Module;
use crate::optim::{Ema, GradScaler, Optimizer};
use crate::tensor::Tensor;

const VERSION_KEY: &str = "cetana.train.version";
const VERSION: &str = "1";
const STEP_KEY: &str = "cetana.train.step";
const EPOCH_KEY: &str = "cetana.train.epoch";
const BATCHES_KEY: &str = "cetana.train.batches_done";
const SEED_KEY: &str = "cetana.train.rng_seed";
const OFFSET_KEY: &str = "cetana.train.rng_offset";

const MODEL: &str = "model/";
const OPTIMIZER: &str = "optimizer/";
const AVERAGE: &str = "ema/";
const SCALER: &str = "scaler/";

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
    /// Seed of the run's random stream, for [`Tensor::random_key`].
    pub rng_seed: u64,
    /// Next offset of that stream, for [`Tensor::random_key`].
    pub rng_offset: u64,
}

/// What a training checkpoint holds besides [`TrainProgress`]. The optimizer, and the
/// average when present, must have been built from the parameters of `module` in the order
/// of [`Module::parameters`], which also names their state.
pub struct TrainParts<'a> {
    pub module: &'a dyn Module,
    pub optimizer: &'a mut dyn Optimizer,
    pub ema: Option<&'a mut Ema>,
    pub scaler: Option<&'a mut GradScaler>,
}

fn names(module: &dyn Module) -> Vec<String> {
    module
        .parameters()
        .into_iter()
        .map(|(name, _)| name)
        .collect()
}

fn insert_prefixed(
    out: &mut BTreeMap<String, Tensor>,
    prefix: &str,
    state: BTreeMap<String, Tensor>,
) {
    out.extend(
        state
            .into_iter()
            .map(|(name, tensor)| (format!("{prefix}{name}"), tensor)),
    );
}

fn take_prefixed(tensors: &mut BTreeMap<String, Tensor>, prefix: &str) -> BTreeMap<String, Tensor> {
    let keys: Vec<String> = tensors
        .keys()
        .filter(|key| key.starts_with(prefix))
        .cloned()
        .collect();
    keys.into_iter()
        .filter_map(|key| {
            let tensor = tensors.remove(&key)?;
            Some((key[prefix.len()..].to_owned(), tensor))
        })
        .collect()
}

fn gather(parts: &TrainParts<'_>) -> CheckpointResult<BTreeMap<String, Tensor>> {
    let names = names(parts.module);
    let mut tensors = BTreeMap::new();
    insert_prefixed(&mut tensors, MODEL, parts.module.state_dict());
    insert_prefixed(&mut tensors, OPTIMIZER, parts.optimizer.state_dict(&names)?);
    if let Some(ema) = &parts.ema {
        insert_prefixed(&mut tensors, AVERAGE, ema.state_dict(&names)?);
    }
    if let Some(scaler) = &parts.scaler {
        insert_prefixed(&mut tensors, SCALER, scaler.state_dict()?);
    }
    Ok(tensors)
}

/// Write the model, optimizer, average, scaler and `progress` to `path` as one safetensors
/// file, atomically as [`save`] does.
pub fn save_train_state(
    path: impl AsRef<Path>,
    parts: &TrainParts<'_>,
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
    save(path, &gather(parts)?, Some(&metadata))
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

fn apply(
    parts: &mut TrainParts<'_>,
    names: &[String],
    mut tensors: BTreeMap<String, Tensor>,
) -> CheckpointResult<()> {
    let model = take_prefixed(&mut tensors, MODEL);
    let optimizer = take_prefixed(&mut tensors, OPTIMIZER);
    let average = take_prefixed(&mut tensors, AVERAGE);
    let scaler = take_prefixed(&mut tensors, SCALER);
    if let Some(name) = tensors.keys().next() {
        return Err(CheckpointError::UnexpectedTensor { name: name.clone() });
    }
    let stray = |name: &str, state: &BTreeMap<String, Tensor>| match state.is_empty() {
        true => Ok(()),
        false => Err(CheckpointError::UnexpectedTensor {
            name: format!("{name}{}", state.keys().next().map_or("", String::as_str)),
        }),
    };
    if parts.ema.is_none() {
        stray(AVERAGE, &average)?;
    }
    if parts.scaler.is_none() {
        stray(SCALER, &scaler)?;
    }
    check_module_state(&model, parts.module)?;
    parts.module.load_state_dict(&model)?;
    parts.optimizer.load_state_dict(names, &optimizer)?;
    if let Some(ema) = parts.ema.as_deref_mut() {
        ema.load_state_dict(names, &average)?;
    }
    if let Some(scaler_state) = parts.scaler.as_deref_mut() {
        scaler_state.load_state_dict(&scaler)?;
    }
    Ok(())
}

/// Restore what [`save_train_state`] wrote into `parts` and return the saved progress.
/// Everything must match: the same parameters with the same shapes and dtypes, the same
/// optimizer state keys, and an average or scaler in the file exactly when `parts` has one.
/// Tensors are staged on `device` and moved to each parameter's device. On error the parts
/// are put back as they were.
pub fn load_train_state(
    path: impl AsRef<Path>,
    parts: &mut TrainParts<'_>,
    device: &Device,
) -> CheckpointResult<TrainProgress> {
    let (tensors, metadata) = load(path, device)?;
    let progress = progress_of(&metadata)?;
    let before = gather(parts)?;
    let names = names(parts.module);
    if let Err(error) = apply(parts, &names, tensors) {
        let _ = apply(parts, &names, before);
        return Err(error);
    }
    Ok(progress)
}

#[cfg(test)]
mod tests {
    use std::fs;

    use numina::DType;

    use super::super::temp_path;
    use super::*;
    use crate::autodiff::{Var, functional};
    use crate::data::{DataLoader, ShuffledSampler, TensorDataset};
    use crate::nn::{Activation, Linear, Sequential, gpu_device};
    use crate::optim::{Adam, AdamConfig, LrSchedule, OneCycle, ScalerConfig, Sgd, SgdConfig};

    struct Run {
        net: Sequential,
        optimizer: Adam,
        scaler: GradScaler,
        ema: Ema,
        progress: TrainProgress,
        device: Device,
    }

    impl Run {
        fn new(seed: u64, device: &Device) -> Run {
            let cpu = Device::cpu();
            let mut net = Sequential::new()
                .push(Linear::new(3, 8, true, seed, DType::F32, &cpu).unwrap())
                .push(Activation::Tanh)
                .push(Linear::new(8, 1, true, seed + 2, DType::F32, &cpu).unwrap());
            net.to(device).unwrap();
            let params = net.parameter_vars();
            let config = AdamConfig {
                weight_decay: 0.01,
                decoupled_weight_decay: true,
                ..AdamConfig::default()
            };
            Run {
                optimizer: Adam::new(params.clone(), config).unwrap(),
                scaler: GradScaler::new(ScalerConfig::default(), device).unwrap(),
                ema: Ema::new(params, 0.9).unwrap(),
                net,
                progress: TrainProgress {
                    rng_seed: 11,
                    ..TrainProgress::default()
                },
                device: device.clone(),
            }
        }

        fn parts(&mut self) -> TrainParts<'_> {
            TrainParts {
                module: &self.net,
                optimizer: &mut self.optimizer,
                ema: Some(&mut self.ema),
                scaler: Some(&mut self.scaler),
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
            let params = self.net.parameter_vars();
            let mut losses = Vec::new();
            while self.progress.step < until {
                let skip = self.progress.batches_done as usize;
                for batch in loader.iter_from(self.progress.epoch, skip) {
                    let batch = batch.unwrap();
                    let (x, y) = (
                        Var::new(batch.tensors[0].clone()),
                        Var::new(batch.tensors[1].clone()),
                    );
                    schedule.apply(&mut self.optimizer, self.progress.step as usize);
                    let key = Tensor::random_key(
                        self.progress.rng_seed,
                        self.progress.rng_offset,
                        &self.device,
                    )
                    .unwrap();
                    let out =
                        functional::dropout_keyed(&self.net.forward(&x).unwrap(), 0.2, &key, true)
                            .unwrap();
                    let loss = functional::mse(&out, &y).unwrap();
                    losses.push(
                        loss.value()
                            .to(&Device::cpu())
                            .unwrap()
                            .item::<f32>()
                            .unwrap(),
                    );
                    self.optimizer.zero_grad();
                    self.scaler.scale(&loss).unwrap().backward().unwrap();
                    self.scaler.step(&mut self.optimizer, &params).unwrap();
                    self.scaler.update().unwrap();
                    self.ema.update().unwrap();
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
            self.net
                .parameter_vars()
                .iter()
                .map(|p| p.value().to(&Device::cpu()).unwrap().to_vec().unwrap())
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
        save_train_state(&path, &first.parts(), &progress).unwrap();

        let mut resumed = Run::new(90, device);
        let loaded = load_train_state(&path, &mut resumed.parts(), &Device::cpu()).unwrap();
        assert_eq!(loaded, progress);
        resumed.progress = loaded;
        let tail = resumed.train(12);
        assert_eq!(head, want[..6]);
        assert_eq!(tail, want[6..]);
        assert_eq!(resumed.weights(), straight.weights());
        assert_eq!(resumed.ema.updates(), straight.ema.updates());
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
    fn mismatched_or_corrupt_files_are_rejected_and_change_nothing() {
        let cpu = Device::cpu();
        let path = temp_path("train-guard");
        let mut source = Run::new(1, &cpu);
        source.train(3);
        let progress = source.progress;
        save_train_state(&path, &source.parts(), &progress).unwrap();

        let mut target = Run::new(5, &cpu);
        let before = target.weights();
        let params = target.net.parameter_vars();
        let mut sgd = Sgd::new(
            params,
            SgdConfig {
                momentum: 0.9,
                ..SgdConfig::default()
            },
        )
        .unwrap();
        let mut parts = TrainParts {
            module: &target.net,
            optimizer: &mut sgd,
            ema: Some(&mut target.ema),
            scaler: Some(&mut target.scaler),
        };
        assert!(matches!(
            load_train_state(&path, &mut parts, &cpu),
            Err(CheckpointError::Optim(_))
        ));
        assert_eq!(target.weights(), before);

        let mut bare = TrainParts {
            module: &target.net,
            optimizer: &mut target.optimizer,
            ema: None,
            scaler: None,
        };
        assert!(matches!(
            load_train_state(&path, &mut bare, &cpu),
            Err(CheckpointError::UnexpectedTensor { .. })
        ));
        assert_eq!(target.weights(), before);

        let (tensors, mut metadata) = load(&path, &cpu).unwrap();
        for bad in ["-1", "99999999999999999999999", "0x10", ""] {
            metadata.insert(STEP_KEY.to_owned(), bad.to_owned());
            save(&path, &tensors, Some(&metadata)).unwrap();
            assert!(matches!(
                load_train_state(&path, &mut target.parts(), &cpu),
                Err(CheckpointError::BadMetadata { .. })
            ));
        }
        metadata.remove(STEP_KEY);
        save(&path, &tensors, Some(&metadata)).unwrap();
        assert!(matches!(
            load_train_state(&path, &mut target.parts(), &cpu),
            Err(CheckpointError::MissingMetadata { .. })
        ));
        assert_eq!(target.weights(), before);
        let _ = fs::remove_file(&path);
    }
}
