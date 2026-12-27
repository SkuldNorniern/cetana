//! Train a small CNN on procedurally drawn shapes and report loss, accuracy and speed.
//!
//! `cargo run --release --example cnn_classify -- [--device cpu|gpu] [--epochs N]
//! [--batch N] [--train N]`

use std::env;
use std::error::Error;
use std::hash::Hasher;
use std::process;
use std::time::Instant;

use cetana::data::{DataLoader, ShuffledSampler, TensorDataset};
use cetana::nn::loss::{NllConfig, cross_entropy};
use cetana::nn::{Activation, BatchNorm2d, BatchStats, Conv2d, Flatten, Linear, MaxPool2d};
use cetana::nn::{AdaptiveAvgPool2d, Conv2dConfig, NnResult};
use cetana::optim::{Adam, AdamConfig, Optimizer, lr_tensor};
use cetana::prelude::*;
use cetana::tensor::Pool2dSpec;
use cetana::trace::value_and_grad_aux;
use cetana::tree::{TreeResult, join};

struct Failure(String);

impl<E: Error> From<E> for Failure {
    fn from(error: E) -> Self {
        Failure(error.to_string())
    }
}

fn flag(name: &str) -> Option<String> {
    let args: Vec<String> = env::args().collect();
    let at = args.iter().position(|a| a == name)?;
    args.get(at + 1).cloned()
}

fn number(name: &str, default: usize) -> usize {
    flag(name).and_then(|s| s.parse().ok()).unwrap_or(default)
}

fn pick_device() -> Result<Device, Failure> {
    match flag("--device").as_deref() {
        None | Some("cpu") => Ok(Device::cpu()),
        #[cfg(feature = "gpu")]
        Some("gpu") => Ok(Device::default_gpu()?),
        Some(other) => Err(Failure(format!("unknown device {other}"))),
    }
}

const SIZE: usize = 16;
const CLASSES: usize = 5;
const NAMES: [&str; CLASSES] = ["square", "frame", "disc", "cross", "diagonal"];

struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 40) as f32) / (1u64 << 24) as f32
    }

    fn range(&mut self, low: f32, high: f32) -> f32 {
        low + (high - low) * self.next()
    }
}

fn inside(class: usize, dx: f32, dy: f32, r: f32) -> bool {
    match class {
        0 => dx.abs() <= r && dy.abs() <= r,
        1 => dx.abs().max(dy.abs()) <= r && dx.abs().max(dy.abs()) >= r - 1.6,
        2 => dx * dx + dy * dy <= r * r,
        3 => (dx.abs() <= 1.0 && dy.abs() <= r) || (dy.abs() <= 1.0 && dx.abs() <= r),
        _ => (dx - dy).abs() <= 1.1 && dx.abs() <= r,
    }
}

fn image(class: usize, rng: &mut Lcg) -> Vec<f32> {
    let r = rng.range(3.0, 5.5);
    let margin = r + 1.0;
    let cx = rng.range(margin, SIZE as f32 - margin);
    let cy = rng.range(margin, SIZE as f32 - margin);
    let level = rng.range(0.7, 1.0);
    let mut pixels = Vec::with_capacity(SIZE * SIZE);
    for y in 0..SIZE {
        for x in 0..SIZE {
            let on = inside(class, x as f32 - cx, y as f32 - cy, r);
            let noise = rng.range(-0.15, 0.15);
            pixels.push(if on { level } else { 0.0 } + noise);
        }
    }
    pixels
}

fn dataset(count: usize, seed: u64) -> Result<TensorDataset, Failure> {
    let mut rng = Lcg(seed);
    let mut pixels = Vec::with_capacity(count * SIZE * SIZE);
    let mut labels = Vec::with_capacity(count);
    for _ in 0..count {
        let class = (rng.next() * CLASSES as f32) as usize % CLASSES;
        pixels.extend(image(class, &mut rng));
        labels.push(class as i32);
    }
    let cpu = Device::cpu();
    Ok(TensorDataset::new(&[
        Tensor::from_vec(pixels, &[count, 1, SIZE, SIZE], &cpu)?,
        Tensor::from_vec(labels, &[count], &cpu)?,
    ])?)
}

fn loader(count: usize, batch: usize, seed: u64, device: &Device) -> Result<DataLoader, Failure> {
    Ok(DataLoader::new(dataset(count, seed)?, batch, device)?
        .sampler(ShuffledSampler::new(seed))
        .drop_last(true)
        .workers(1))
}

struct Cnn {
    stages: Vec<(Conv2d, BatchNorm2d)>,
    head: Linear,
}

impl Cnn {
    /// The model and the running statistics of its batch norms.
    fn new(device: &Device) -> Result<(Cnn, Vec<BatchStats>), Failure> {
        let mut stages = Vec::new();
        let mut stats = Vec::new();
        for (seed, (inputs, outputs)) in [(1, 8), (8, 16)].into_iter().enumerate() {
            let config = Conv2dConfig {
                in_channels: inputs,
                out_channels: outputs,
                kernel: [3, 3],
                stride: [1, 1],
                padding: [1, 1],
                dilation: [1, 1],
                groups: 1,
                bias: false,
            };
            stages.push((
                Conv2d::new(&config, seed as u64 + 1, DType::F32, device)?,
                BatchNorm2d::new(outputs, 1e-5, 0.1, DType::F32, device)?,
            ));
            stats.push(BatchStats::new(outputs, DType::F32, device)?);
        }
        let head = Linear::new(16 * 4, CLASSES, true, 3, DType::F32, device)?;
        Ok((Cnn { stages, head }, stats))
    }

    /// Logits, and the batch-norm statistics, moved when `train`.
    fn forward(
        &self,
        x: &Tensor,
        stats: &[BatchStats],
        train: bool,
    ) -> NnResult<(Tensor, Vec<BatchStats>)> {
        let pool = MaxPool2d::new(Pool2dSpec::new(2));
        let mut x = x.clone();
        let mut moved = Vec::new();
        for ((conv, bn), stats) in self.stages.iter().zip(stats) {
            let (y, stats) = bn.forward(&conv.forward(&x)?, stats, train)?;
            x = pool.forward(&Activation::Relu.forward(&y)?)?;
            moved.push(stats);
        }
        let x = Flatten.forward(&AdaptiveAvgPool2d::new([2, 2]).forward(&x)?)?;
        Ok((self.head.forward(&x)?, moved))
    }
}

impl Tree for Cnn {
    fn leaves(&self, out: &mut Vec<Tensor>) {
        self.stages.leaves(out);
        self.head.leaves(out);
    }

    fn rebuild(&self, leaves: &mut dyn Iterator<Item = Tensor>) -> TreeResult<Cnn> {
        Ok(Cnn {
            stages: self.stages.rebuild(leaves)?,
            head: self.head.rebuild(leaves)?,
        })
    }

    fn names(&self, prefix: &str, out: &mut Vec<String>) {
        self.stages.names(&join(prefix, "stages"), out);
        self.head.names(&join(prefix, "head"), out);
    }

    fn statics(&self, state: &mut dyn Hasher) {
        self.stages.statics(state);
        self.head.statics(state);
    }
}

type Batch = (Tensor, Tensor, Vec<BatchStats>);

fn train_loss(net: &Cnn, (x, y, stats): &Batch) -> NnResult<(Tensor, (Tensor, Vec<BatchStats>))> {
    let (logits, moved) = net.forward(x, stats, true)?;
    Ok((
        cross_entropy(&logits, y, &NllConfig::default())?,
        (logits, moved),
    ))
}

fn hits(logits: &Tensor, labels: &Tensor) -> Result<usize, Failure> {
    let predicted = logits.argmax(1, false)?.to_vec::<i64>()?;
    let labels = labels.to_vec::<i32>()?;
    Ok(predicted
        .iter()
        .zip(&labels)
        .filter(|(p, l)| **p == i64::from(**l))
        .count())
}

fn main() {
    if let Err(Failure(message)) = run() {
        eprintln!("error: {message}");
        process::exit(1);
    }
}

fn run() -> Result<(), Failure> {
    let device = pick_device()?;
    let epochs = number("--epochs", 12);
    let batch = number("--batch", 64);
    let train_count = number("--train", 2048);

    let train = loader(train_count, batch, 1, &device)?;
    let test = loader(512, batch, 2, &device)?;
    let seen = train.len() * batch;

    let (mut net, mut stats) = Cnn::new(&device)?;
    let adam = Adam::new(AdamConfig {
        decoupled_weight_decay: true,
        ..AdamConfig::default()
    })?;
    let mut state = adam.init(&net)?;
    let lr = lr_tensor(5e-3)?;
    let step = value_and_grad_aux(train_loss);

    println!(
        "classes {NAMES:?}  train {seen} images  test {} images  batch {batch}",
        test.len() * batch
    );
    let mut steady = (0.0f64, 0usize);
    for epoch in 0..epochs {
        let start = Instant::now();
        let mut results = Vec::new();
        for b in train.iter(epoch as u64) {
            let [x, y] = b?.into_array()?;
            let batch = (x, y, stats);
            let ((loss, (logits, moved)), grads) = step(&net, &batch)?;
            adam.update(&mut state, &mut net, &grads, &lr)?;
            stats = moved;
            results.push((loss, logits, batch.1));
        }
        let mut loss_sum = 0.0;
        let mut correct = 0;
        for (loss, logits, y) in &results {
            loss_sum += loss.item::<f32>()?;
            correct += hits(logits, y)?;
        }
        let seconds = start.elapsed().as_secs_f64();
        let rate = seen as f64 / seconds;
        if epoch > 0 {
            steady = (steady.0 + rate, steady.1 + 1);
        }
        println!(
            "epoch {epoch:3}  loss {:.4}  train acc {:.3}  {rate:.0} imgs/s",
            loss_sum / train.len() as f32,
            correct as f32 / seen as f32
        );
    }

    let mut correct = 0;
    for b in test.iter(0) {
        let [x, y] = b?.into_array()?;
        correct += hits(&net.forward(&x, &stats, false)?.0, &y)?;
    }
    println!(
        "test acc {:.3}  mean {:.0} imgs/s after warmup",
        correct as f32 / (test.len() * batch) as f32,
        steady.0 / steady.1.max(1) as f64
    );
    Ok(())
}
