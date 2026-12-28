//! Train a small mixture-of-experts feed-forward layer on a task where each input
//! cluster needs its own map, built from the routing functions and the grouped matmul.
//!
//! `cargo run --release --example moe --features gpu -- [--device cpu|gpu] [--steps N]`

use std::env;
use std::error::Error;
use std::process;
use std::time::Instant;

use cetana::nn::NnResult;
use cetana::nn::functional::{
    RouterConfig, RouterScore, dispatch, drop_over_capacity, permute, route, unpermute,
};
use cetana::nn::loss::{Reduction, load_balancing, mse};
use cetana::optim::{Adam, AdamConfig, Optimizer, lr_tensor};
use cetana::prelude::*;
use cetana::tensor::RandomKind;

const DIM: usize = 32;
const HIDDEN: usize = 64;
const EXPERTS: usize = 8;
const TOKENS: usize = 4096;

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

type Params = (Tensor, Tensor, Tensor);

fn layer((router, up, down): &Params, x: &Tensor) -> NnResult<(Tensor, Tensor)> {
    let config = RouterConfig {
        top_k: 2,
        score: RouterScore::Softmax,
        normalize: true,
    };
    let routing = route(&x.matmul(router)?, None, &config)?;
    let capacity = TOKENS * 2 / EXPERTS * 5 / 4;
    let experts = drop_over_capacity(&routing.experts, EXPERTS, capacity)?;
    let d = dispatch(&experts, EXPERTS)?;
    let h = permute(x, &d)?.grouped_matmul(up, &d.offsets)?.gelu()?;
    let y = h.grouped_matmul(down, &d.offsets)?;
    let aux = load_balancing(&routing.scores, &experts)?;
    Ok((unpermute(&y, &d, &routing.weights)?, aux))
}

fn loss(p: &Params, (x, target): &(Tensor, Tensor)) -> NnResult<Tensor> {
    let (y, aux) = layer(p, x)?;
    Ok(mse(&y, target, Reduction::Mean)?.add(&aux.mul_scalar(0.01)?)?)
}

fn normal(dims: &[usize], scale: f64, stream: u64, device: &Device) -> Result<Tensor, Failure> {
    let key = Tensor::random_key(7, stream, device)?;
    Ok(Tensor::random(RandomKind::Normal, dims, DType::F32, &key)?.mul_scalar(scale)?)
}

fn main() {
    if let Err(Failure(message)) = run() {
        eprintln!("error: {message}");
        process::exit(1);
    }
}

fn run() -> Result<(), Failure> {
    let device = pick_device()?;
    let steps: usize = flag("--steps").and_then(|s| s.parse().ok()).unwrap_or(200);
    let centers = normal(&[4, DIM], 2.0, 1, &device)?;
    let maps = normal(&[4, DIM, DIM], 0.3, 2, &device)?;
    let pick = Tensor::random(
        RandomKind::Uniform,
        &[TOKENS],
        DType::F32,
        &Tensor::random_key(7, 3, &device)?,
    )?
    .mul_scalar(4.0)?
    .floor()?
    .to_dtype(DType::I32)?;
    let x = centers
        .index_select(&pick, 0)?
        .add(&normal(&[TOKENS, DIM], 0.5, 4, &device)?)?;
    let target = x
        .unsqueeze(1)?
        .matmul(&maps.index_select(&pick, 0)?)?
        .squeeze(1)?
        .tanh()?;
    let batch = (x, target);
    let mut params: Params = (
        normal(&[DIM, EXPERTS], 0.1, 5, &device)?,
        normal(
            &[EXPERTS, DIM, HIDDEN],
            (1.0 / DIM as f64).sqrt(),
            6,
            &device,
        )?,
        normal(
            &[EXPERTS, HIDDEN, DIM],
            (1.0 / HIDDEN as f64).sqrt(),
            7,
            &device,
        )?,
    );
    let adam = Adam::new(AdamConfig::default())?;
    let mut state = adam.init(&params)?;
    let lr = lr_tensor(3e-3)?;
    let step_fn = value_and_grad(loss);
    let start = Instant::now();
    for step in 0..=steps {
        let (loss, grads) = step_fn(&params, &batch)?;
        adam.update(&mut state, &mut params, &grads, &lr, None)?;
        if step % (steps / 10).max(1) == 0 {
            println!("step {step:4}  loss {:.5}", loss.item::<f32>()?);
        }
    }
    let seconds = start.elapsed().as_secs_f64();
    println!("{:.0} tokens/s", (TOKENS * (steps + 1)) as f64 / seconds);
    Ok(())
}
