//! One fixed training step of a small transformer (forward, cross entropy, backward, one
//! Adam update), for checking two machines or backends against each other. `--dump` writes
//! the loss, every gradient and every updated parameter as safetensors; `--compare` runs
//! the step here and checks it against such a file at the cross-backend tolerance.
//!
//! `cargo run --release --example parity --features gpu -- [--device cpu|hip|cuda|vulkan|metal]
//! [--dtype f32|bf16] [--dump PATH] [--compare PATH]`

use std::collections::BTreeMap;
use std::env;
use std::error::Error;
use std::process;

use cetana::checkpoint::{load, save};
use cetana::nn::loss::{NllConfig, cross_entropy};
use cetana::nn::{BlockNorm, Embedding, LayerNorm, Linear, Module, NnResult, TransformerBlock};
use cetana::optim::{Adam, AdamConfig, Optimizer, lr_tensor};
use cetana::prelude::*;
use cetana::tree::{leaves, map, names};

const LR: f64 = 1e-3;

type Gpt = (
    (Embedding, Embedding),
    Vec<TransformerBlock>,
    LayerNorm,
    Linear,
);
type Batch = (Tensor, Tensor, Tensor);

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
    #[cfg(feature = "gpu")]
    {
        use cetana::device::DeviceApi;
        let api = match flag("--device").as_deref() {
            None | Some("cpu") => return Ok(Device::cpu()),
            Some("hip") => DeviceApi::Hip,
            Some("cuda") => DeviceApi::Cuda,
            Some("vulkan") => DeviceApi::Vulkan,
            Some("metal") => DeviceApi::Metal,
            Some(other) => return Err(Failure(format!("unknown device {other}"))),
        };
        Ok(Device::gpu_on(api, 0)?)
    }
    #[cfg(not(feature = "gpu"))]
    match flag("--device").as_deref() {
        None | Some("cpu") => Ok(Device::cpu()),
        Some(other) => Err(Failure(format!("device {other} needs --features gpu"))),
    }
}

fn pick_dtype() -> Result<DType, Failure> {
    match flag("--dtype").as_deref() {
        None | Some("f32") => Ok(DType::F32),
        Some("bf16") => Ok(DType::BF16),
        Some(other) => Err(Failure(format!("unknown dtype {other}"))),
    }
}

fn model(dtype: DType) -> NnResult<Gpt> {
    let cpu = Device::cpu();
    let norm = BlockNorm::Layer(1e-5);
    let blocks = (0..2)
        .map(|i| TransformerBlock::new(64, 4, 16, norm, 20 + i, dtype, &cpu))
        .collect::<NnResult<_>>()?;
    Ok((
        (
            Embedding::new(96, 64, 1, dtype, &cpu)?,
            Embedding::new(16, 64, 2, dtype, &cpu)?,
        ),
        blocks,
        LayerNorm::new(64, 1e-5, dtype, &cpu)?,
        Linear::new(64, 96, false, 3, dtype, &cpu)?,
    ))
}

fn loss(m: &Gpt, (ids, pos, targets): &Batch) -> NnResult<Tensor> {
    let x = m.0.0.lookup(ids)?.add(&m.0.1.lookup(pos)?)?;
    let logits = m.3.forward(&m.2.forward(&m.1.forward(&x)?)?)?;
    cross_entropy(
        &logits.to_dtype(DType::F32)?,
        targets,
        &NllConfig::default(),
    )
}

/// Loss, gradients and updated parameters of the step, keyed `loss`, `grad.*` and
/// `param.*`, on the host in the model's dtype.
fn step(dtype: DType, device: &Device) -> Result<BTreeMap<String, Tensor>, Failure> {
    let ids: Vec<i32> = (0..32).map(|i| (i * 37 + 11) % 96).collect();
    let targets: Vec<i32> = (0..32).map(|i| (i * 53 + 5) % 96).collect();
    let batch = (
        Tensor::from_vec(ids, &[2, 16], device)?,
        Tensor::from_vec((0..16).collect::<Vec<i32>>(), &[1, 16], device)?,
        Tensor::from_vec(targets, &[2, 16], device)?,
    );
    let mut model = map(&model(dtype)?, |t| -> NnResult<Tensor> {
        Ok(t.to(device)?)
    })?;
    let (value, grads) = value_and_grad(loss)(&model, &batch)?;
    let adam = Adam::new(AdamConfig::default())?;
    let mut state = adam.init(&model)?;
    adam.update(&mut state, &mut model, &grads, &lr_tensor(LR)?, None)?;
    let cpu = Device::cpu();
    let mut out = BTreeMap::new();
    out.insert("loss".to_owned(), value.reshape(&[1])?.to(&cpu)?);
    for (prefix, tree) in [("grad", &grads), ("param", &model)] {
        for (name, leaf) in names(tree).into_iter().zip(leaves(tree)) {
            out.insert(format!("{prefix}.{name}"), leaf.to(&cpu)?);
        }
    }
    Ok(out)
}

fn host(t: &Tensor) -> Result<Vec<f32>, Failure> {
    Ok(t.to_dtype(DType::F32)?.to_vec::<f32>()?)
}

fn max_abs(v: &[f32]) -> f64 {
    v.iter().map(|x| x.abs() as f64).fold(0.0, f64::max)
}

fn max_diff(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs() as f64)
        .fold(0.0, f64::max)
}

/// Same bounds as the in-crate parity test: loss relative error, gradient error relative
/// to each leaf's largest value, gradient 1 - cosine, and parameter error as a share of
/// `slack * lr` plus `ulp` of the leaf's largest weight.
fn compare(
    dtype: DType,
    ours: &BTreeMap<String, Tensor>,
    theirs: &BTreeMap<String, Tensor>,
) -> Result<bool, Failure> {
    let (loss_tol, grad_tol, cos_tol, slack, ulp) = match dtype {
        DType::F32 => (1e-5, 1e-5, 1e-9, 1.0, 2f64.powi(-20)),
        _ => (2e-3, 5e-2, 5e-4, 3.0, 2f64.powi(-7)),
    };
    if ours.len() != theirs.len() {
        return Err(Failure(format!(
            "dump has {} tensors, this run {}",
            theirs.len(),
            ours.len()
        )));
    }
    let mut pass = true;
    let (mut dot, mut aa, mut bb) = (0f64, 0f64, 0f64);
    for (name, mine) in ours {
        let other = theirs
            .get(name)
            .ok_or_else(|| Failure(format!("dump lacks {name}")))?;
        if other.dims() != mine.dims() || other.dtype() != mine.dtype() {
            return Err(Failure(format!("{name} differs in shape or dtype")));
        }
        let (a, b) = (host(mine)?, host(other)?);
        let diff = max_diff(&a, &b);
        let (error, tol) = if name == "loss" {
            (diff / max_abs(&b), loss_tol)
        } else if name.starts_with("grad.") {
            for (x, y) in a.iter().zip(&b) {
                dot += *x as f64 * *y as f64;
                aa += *x as f64 * *x as f64;
                bb += *y as f64 * *y as f64;
            }
            (diff / max_abs(&b).max(1e-12), grad_tol)
        } else {
            (diff / (slack * LR + ulp * max_abs(&b)), 1.0)
        };
        let ok = error <= tol;
        pass &= ok;
        let verdict = if ok { "ok" } else { "FAIL" };
        println!("{name:32} {error:.3e} (tol {tol:.0e}) {verdict}");
    }
    let cos = 1.0 - dot / (aa.sqrt() * bb.sqrt()).max(1e-30);
    let ok = cos <= cos_tol;
    pass &= ok;
    println!("gradient 1 - cosine {cos:.3e} (tol {cos_tol:.0e})");
    Ok(pass)
}

fn run() -> Result<bool, Failure> {
    let device = pick_device()?;
    let dtype = pick_dtype()?;
    let ours = step(dtype, &device)?;
    let loss = host(&ours["loss"])?[0];
    println!("{device:?} {dtype:?} loss {loss}");
    if let Some(path) = flag("--dump") {
        let metadata = BTreeMap::from([
            ("device".to_owned(), format!("{device:?}")),
            ("dtype".to_owned(), format!("{dtype:?}")),
        ]);
        save(&path, &ours, Some(&metadata))?;
        println!("wrote {path}");
    }
    let Some(path) = flag("--compare") else {
        return Ok(true);
    };
    let (theirs, metadata) = load(&path, &Device::cpu())?;
    let from = metadata
        .get("device")
        .map_or("unknown device", String::as_str);
    println!("against {path} from {from}");
    let pass = compare(dtype, &ours, &theirs)?;
    println!("{}", if pass { "PASS" } else { "FAIL" });
    Ok(pass)
}

fn main() {
    match run() {
        Ok(true) => {}
        Ok(false) => process::exit(1),
        Err(Failure(message)) => {
            eprintln!("error: {message}");
            process::exit(2);
        }
    }
}
