//! Train a 2-8-1 network on XOR.
//!
//! `cargo run --release --example xor -- [--device cpu|gpu] [--steps N] [--load PATH] [--save PATH]`

use std::env;
use std::error::Error;
use std::process;

use cetana::checkpoint::{load_tree, save_tree};
use cetana::nn::NnResult;
use cetana::nn::loss::{Reduction, mse};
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

fn loss(net: &Sequential, (x, y): &(Tensor, Tensor)) -> NnResult<Tensor> {
    mse(&net.forward(x)?, y, Reduction::Mean)
}

fn main() {
    if let Err(Failure(message)) = run() {
        eprintln!("error: {message}");
        process::exit(1);
    }
}

fn run() -> Result<(), Failure> {
    let device = pick_device()?;
    let steps: usize = flag("--steps").and_then(|s| s.parse().ok()).unwrap_or(500);

    let mut net = Sequential::new()
        .push(Linear::new(2, 8, true, 1, DType::F32, &device)?)
        .push(Activation::Tanh)
        .push(Linear::new(8, 1, true, 2, DType::F32, &device)?)
        .push(Activation::Sigmoid);
    if let Some(path) = flag("--load") {
        net = load_tree(&path, &net, &Device::cpu())?.0;
    }

    let x = Tensor::from_vec(
        vec![0.0f32, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0],
        &[4, 2],
        &device,
    )?;
    let y = Tensor::from_vec(vec![0.0f32, 1.0, 1.0, 0.0], &[4, 1], &device)?;
    let batch = (x, y);

    let adam = Adam::new(AdamConfig {
        decoupled_weight_decay: true,
        ..AdamConfig::default()
    })?;
    let mut state = adam.init(&net)?;
    let lr = lr_tensor(0.05)?;
    let step_fn = value_and_grad(loss);

    for step in 0..=steps {
        let (loss, grads) = step_fn(&net, &batch)?;
        if step % (steps / 10).max(1) == 0 {
            println!("step {step:4}  loss {:.5}", loss.item::<f32>()?);
        }
        if step < steps {
            adam.update(&mut state, &mut net, &grads, &lr, None)?;
        }
    }

    if let Some(path) = flag("--save") {
        save_tree(&path, &net, None)?;
    }

    let out = net.forward(&batch.0)?.to_vec::<f32>()?;
    println!("\n a  b  prediction");
    for (i, p) in out.iter().enumerate() {
        println!(" {}  {}  {p:.4}", i / 2, i % 2);
    }
    Ok(())
}
