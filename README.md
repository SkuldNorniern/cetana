<div align="center">
  <img src="assets/cetana_logo.png" alt="Cetana Logo" width="200"/>
  <h1>Cetana</h1>
  <p><strong>Tensors, autodiff, layers and optimizers in Rust, on CPU and GPU.</strong></p>
  
  <p>
    <a href="#quick-start">Quick Start</a> •
    <a href="#examples">Examples</a>
  </p>
  
  <p>
    <a href="https://crates.io/crates/cetana">
      <img src="https://img.shields.io/crates/v/cetana.svg" alt="Crates.io"/>
    </a>
    <a href="https://docs.rs/cetana">
      <img src="https://docs.rs/cetana/badge.svg" alt="Documentation"/>
    </a>
  </p>
</div>

---

> **Cetana** (चेतन) is Sanskrit for "consciousness" or "intelligence".

## Overview

Cetana is a Rust tensor and training library. Tensors are strided views over numina arrays, stored on the CPU or on a GPU through [ZenGPU](https://github.com/SkuldNorniern/ZenGPU). Reverse-mode autodiff, `nn` layers and optimizers are built on them.

- `tensor::Tensor`: dtype-erased tensor with views, broadcasting, reductions and matmul on CPU and GPU
- `autodiff::Var`: tape-free reverse-mode graph nodes, `backward()`, `no_grad`
- `nn`: `Linear`, `Embedding`, `LayerNorm`, `Dropout`, `Activation`, `Sequential`
- `optim`: `Sgd`, `Adam`, `AdamW`, learning-rate schedules, gradient clipping

Enable the GPU path with `--features gpu`. Without it everything runs on the CPU.

## Quick Start

```toml
[dependencies]
cetana = "0.1.0"
```

```rust
use cetana::DType;
use cetana::autodiff::{Var, functional};
use cetana::device::Device;
use cetana::nn::{Activation, Linear, Module, Sequential};
use cetana::optim::{AdamConfig, AdamW, Optimizer};
use cetana::tensor::Tensor;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let device = Device::cpu();

    let mut net = Sequential::new()
        .push(Linear::new(2, 8, true, 1, DType::F32, &device)?)
        .push(Activation::Tanh)
        .push(Linear::new(8, 1, true, 2, DType::F32, &device)?)
        .push(Activation::Sigmoid);
    net.to(&device)?;

    let x = Var::new(Tensor::from_vec(
        vec![0.0f32, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0],
        &[4, 2],
        &device,
    )?);
    let y = Var::new(Tensor::from_vec(vec![0.0f32, 1.0, 1.0, 0.0], &[4, 1], &device)?);

    let mut optimizer = AdamW::new(
        net.parameter_vars(),
        AdamConfig { lr: 0.05, ..AdamConfig::default() },
    )?;
    for _ in 0..300 {
        optimizer.zero_grad();
        let loss = functional::mse(&net.forward(&x)?, &y)?;
        loss.backward()?;
        optimizer.step()?;
    }
    println!("{:?}", net.forward(&x)?.value().to_vec::<f32>()?);
    Ok(())
}
```

To train on a GPU, build the device with `Device::default_gpu()?` (or `Device::gpu(n)?`) and run with `--features gpu`. Parameters are moved with `Module::to` before the optimizer is built.

## Examples

```sh
cargo run --release --example xor
cargo run --release --example mlp_classify
cargo run --release --example gpt2 --features gpu -- --device gpu --dtype bf16
```

`gpt2` trains a small byte-level GPT-2 on generated text, or on any file given with `--data`, and prints loss and tokens per second.

## Not yet there

- Convolution and pooling layers
- Model checkpoints
- CUDA and Vulkan paths through ZenGPU
- Multi-GPU training
