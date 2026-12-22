//! Train a 2-16-1 network on XOR.
//!
//! `cargo run --release --example xor -- [--device cpu|gpu] [--steps N] [--load PATH] [--save PATH]`

use std::env;
use std::error::Error;
use std::process;

use cetana::DType;
use cetana::autodiff::{Var, functional};
use cetana::checkpoint::{load_module, save_module};
use cetana::device::Device;
use cetana::nn::{Activation, Linear, Module, Sequential};
use cetana::optim::{Adam, AdamConfig, Optimizer};
use cetana::tensor::Tensor;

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

fn main() {
    if let Err(Failure(message)) = run() {
        eprintln!("error: {message}");
        process::exit(1);
    }
}

fn run() -> Result<(), Failure> {
    let device = pick_device()?;
    let steps: usize = flag("--steps").and_then(|s| s.parse().ok()).unwrap_or(500);
    let cpu = Device::cpu();

    let mut net = Sequential::new()
        .push(Linear::new(2, 8, true, 1, DType::F32, &cpu)?)
        .push(Activation::Tanh)
        .push(Linear::new(8, 1, true, 2, DType::F32, &cpu)?)
        .push(Activation::Sigmoid);
    net.to(&device)?;
    if let Some(path) = flag("--load") {
        load_module(&path, &net, &cpu)?;
    }

    let x = Tensor::from_vec(
        vec![0.0f32, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0],
        &[4, 2],
        &device,
    )?;
    let y = Tensor::from_vec(vec![0.0f32, 1.0, 1.0, 0.0], &[4, 1], &device)?;
    let (x, y) = (Var::new(x), Var::new(y));

    let mut optimizer = Adam::new(
        net.parameter_vars(),
        AdamConfig {
            lr: 0.05,
            decoupled_weight_decay: true,
            ..AdamConfig::default()
        },
    )?;

    for step in 0..=steps {
        optimizer.zero_grad();
        let loss = functional::mse(&net.forward(&x)?, &y, functional::Reduction::Mean)?;
        if step % (steps / 10).max(1) == 0 {
            println!("step {step:4}  loss {:.5}", loss.value().item::<f32>()?);
        }
        if step < steps {
            loss.backward()?;
            optimizer.step()?;
        }
    }

    if let Some(path) = flag("--save") {
        save_module(&path, &net, None)?;
    }

    let out = net.forward(&x)?.value().to_vec::<f32>()?;
    println!("\n a  b  prediction");
    for (i, p) in out.iter().enumerate() {
        println!(" {}  {}  {p:.4}", i / 2, i % 2);
    }
    Ok(())
}
