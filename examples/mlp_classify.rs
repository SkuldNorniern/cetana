//! Classify two interleaved spirals with an MLP and report accuracy.
//!
//! `cargo run --release --example mlp_classify -- [--device cpu|gpu] [--steps N]`

use std::env;
use std::error::Error;
use std::f32::consts::TAU;
use std::process;

use cetana::nn::NnResult;
use cetana::nn::loss::{NllConfig, cross_entropy};
use cetana::nn::{Activation, Linear, Sequential};
use cetana::optim::{Adam, AdamConfig, Optimizer, lr_tensor};
use cetana::prelude::*;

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

fn pick_device() -> Result<Device, Failure> {
    match flag("--device").as_deref() {
        None | Some("cpu") => Ok(Device::cpu()),
        #[cfg(feature = "gpu")]
        Some("gpu") => Ok(Device::default_gpu()?),
        Some(other) => Err(Failure(format!("unknown device {other}"))),
    }
}

struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 40) as f32) / (1u64 << 24) as f32
    }
}

/// Points of two spiral arms, `per_class` each, with label 0 or 1.
fn spirals(per_class: usize, seed: u64) -> (Vec<f32>, Vec<i32>) {
    let mut rng = Lcg(seed);
    let mut points = Vec::with_capacity(per_class * 4);
    let mut labels = Vec::with_capacity(per_class * 2);
    for class in 0..2 {
        for i in 0..per_class {
            let t = i as f32 / per_class as f32;
            let radius = 0.1 + 0.9 * t;
            let angle = 1.0 * TAU * t + class as f32 * TAU / 2.0 + (rng.next() - 0.5) * 0.4;
            points.push(radius * angle.cos());
            points.push(radius * angle.sin());
            labels.push(class);
        }
    }
    (points, labels)
}

fn accuracy(logits: &Tensor, labels: &[i32]) -> Result<f32, Failure> {
    let predicted = logits.argmax(1, false)?.to_vec::<i64>()?;
    let hits = predicted
        .iter()
        .zip(labels)
        .filter(|(p, l)| **p == i64::from(**l))
        .count();
    Ok(hits as f32 / labels.len() as f32)
}

fn loss(net: &Sequential, (x, y): &(Tensor, Tensor)) -> NnResult<Tensor> {
    cross_entropy(&net.forward(x)?, y, &NllConfig::default())
}

fn main() {
    if let Err(Failure(message)) = run() {
        eprintln!("error: {message}");
        process::exit(1);
    }
}

fn run() -> Result<(), Failure> {
    let device = pick_device()?;
    let steps: usize = flag("--steps").and_then(|s| s.parse().ok()).unwrap_or(600);

    let (train_x, train_y) = spirals(200, 1);
    let (test_x, test_y) = spirals(100, 2);
    let rows = train_y.len();
    let batch = (
        Tensor::from_vec(train_x, &[rows, 2], &device)?,
        Tensor::from_vec(train_y.clone(), &[rows], &device)?,
    );
    let test = Tensor::from_vec(test_x, &[test_y.len(), 2], &device)?;

    let mut net = Sequential::new()
        .push(Linear::new(2, 32, true, 1, DType::F32, &device)?)
        .push(Activation::Tanh)
        .push(Linear::new(32, 32, true, 2, DType::F32, &device)?)
        .push(Activation::Tanh)
        .push(Linear::new(32, 2, true, 3, DType::F32, &device)?);

    let adam = Adam::new(AdamConfig {
        decoupled_weight_decay: true,
        ..AdamConfig::default()
    })?;
    let mut state = adam.init(&net)?;
    let lr = lr_tensor(0.02)?;
    let step_fn = value_and_grad(loss);

    for step in 0..=steps {
        let (loss, grads) = step_fn(&net, &batch)?;
        if step % (steps / 10).max(1) == 0 {
            println!(
                "step {step:4}  loss {:.4}  train acc {:.3}",
                loss.item::<f32>()?,
                accuracy(&net.forward(&batch.0)?, &train_y)?
            );
        }
        if step < steps {
            adam.update(&mut state, &mut net, &grads, &lr, None)?;
        }
    }

    println!("test acc {:.3}", accuracy(&net.forward(&test)?, &test_y)?);
    Ok(())
}
