# Cetana

Rust library for training and running neural networks. PyTorch-like eager API, and JAX-style `grad`, `vmap` and `jit` over traced pure functions. CPU, or GPU through ZenGPU (HIP and Vulkan).

## Build

```sh
cargo build --release                  # cpu only
cargo build --release --features gpu   # HIP (ROCm 7.x) and Vulkan
```

```toml
[dependencies]
cetana = { git = "https://github.com/SkuldNorniern/Cetana", features = ["gpu"] }
```

## Quick start

```rust
use cetana::DType;
use cetana::autodiff::{Var, functional};
use cetana::device::Device;
use cetana::nn::{Activation, Linear, Module, Sequential};
use cetana::optim::{AdamConfig, AdamW, Optimizer, clip_grad_norm};
use cetana::tensor::Tensor;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let device = Device::cpu(); // or Device::default_gpu()? with --features gpu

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

    let params = net.parameter_vars();
    let config = AdamConfig { lr: 0.05, ..AdamConfig::default() };
    let mut optimizer = AdamW::new(params.clone(), config)?;
    for _ in 0..300 {
        optimizer.zero_grad();
        let loss = functional::mse(&net.forward(&x)?, &y)?;
        loss.backward()?;
        clip_grad_norm(&params, 5.0)?;
        optimizer.step()?;
    }
    println!("{:?}", net.forward(&x)?.value().to_vec::<f32>()?);
    Ok(())
}
```

Call `Module::to` before building the optimizer.

## Transforms

```rust
use cetana::device::Device;
use cetana::tensor::Tensor;
use cetana::trace::{TraceResult, grad, jit, vmap};

fn square_sum(v: &[Tensor]) -> TraceResult<Vec<Tensor>> {
    Ok(vec![v[0].mul(&v[0])?.sum(&[0], false)?])
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let x = Tensor::from_vec(vec![1.0f32, 2.0, 3.0], &[3], &Device::cpu())?;
    let dx = grad(square_sum, &[0])(&[x.clone()])?;
    let y = jit(square_sum).call(&[x])?;
    let per_row = vmap(square_sum, &[Some(0)], &[0]);
    Ok(())
}
```

Traced once per signature, then replayed. On the GPU `jit` fuses elementwise chains and replays recorded kernel launches; `trace::capture` does the same for any function. Functions that read device data on the host are never recorded.

## Also in the box

- `nn`: conv, norms, attention, LSTM/GRU, LoRA, KV cache and `generate`.
- `optim`: SGD, Adam(W), RMSprop, Adagrad, Lion, Adafactor, schedules, EMA, `GradScaler`.
- `checkpoint`: safetensors and full training state. Files are untrusted input.
- `llama`: Llama/Qwen-family weights from Hugging Face safetensors.
- `collective`: `Ddp`, ZeRO-1/2 and FSDP over threads, shared memory, TCP or UDP.

## Distributed

```sh
cargo run --release --example gpt2 --features gpu -- --ddp local:2 --zero 3

export CETANA_MASTER_ADDR=192.168.0.10:29500 CETANA_WORLD_SIZE=2
export CETANA_JOIN_TOKEN=...   # same 32 random bytes (hex) on every node
CETANA_RANK=0 cargo run --release --example gpt2 --features gpu -- --ddp tcp
```

TCP frames are sealed with AES-256-GCM. `CETANA_SECURE_FRAMES=0` turns it off on a private network; `CETANA_TCP_STREAMS=2..4` wins back most of the cost. `--ddp udp` and `--ddp shm` pick the other transports; shared memory is not encrypted (segments are 0600 and unlinked once mapped).

## Examples

```sh
cargo run --release --example xor
cargo run --release --example mlp_classify
cargo run --release --example cnn_classify
cargo run --release --example gpt2 --features gpu -- --device gpu --dtype bf16
```

`examples/gpt2/main.rs` and `examples/llama` list their flags.

## Limits

- gpt2 6x384 bf16 on one RX 9060 XT: ~148k tokens/s (PyTorch 2.9 ROCm eager ~98k, `torch.compile` ~121k).
- CPU path is the reference: correct, slow.
- Only HIP and Vulkan are built and tested; CUDA and Metal not yet.
- `--jit` does not combine with `--ddp`. TCP has no reconnect; a lost rank ends the run.
