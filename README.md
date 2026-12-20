# Cetana

Cetana is a Rust library for training and running neural networks. Tensors are strided views over numina arrays, on the CPU or on a GPU through ZenGPU. Autodiff, `nn` layers, optimizers, safetensors checkpoints and data-parallel training are built on them. `grad`, `vmap` and `jit` work on traced pure functions, in the style of JAX.

## Build

```sh
cargo build --release                  # cpu only
cargo build --release --features gpu   # ZenGPU: HIP and Vulkan
```

The default feature is `cpu`. The `gpu` feature pulls in ZenGPU from its `dev` branch. For HIP you need ROCm installed (7.x is what it is tested on) and `/opt/rocm` visible to the build; Vulkan needs a working driver. Without `gpu` every `Device::gpu(..)` call returns an error and everything runs on the CPU.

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

Move a module to its device with `Module::to` before building the optimizer. `clip_grad_norm` runs on the device and returns the norm as a tensor; it never reads anything back to the host. Call `.item::<f32>()` on it when you want the number, and expect a sync at that point.

## Transforms

`grad`, `vmap` and `jit` take a function from `&[Tensor]` to `Vec<Tensor>`. The function is traced once per input signature and the graph is replayed. On a device, `jit` fuses chains of elementwise ops into single kernels.

```rust
use cetana::device::Device;
use cetana::tensor::Tensor;
use cetana::trace::{TraceResult, grad, jit, vmap};

fn square_sum(v: &[Tensor]) -> TraceResult<Vec<Tensor>> {
    Ok(vec![v[0].mul(&v[0])?.sum(&[0], false)?])
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let device = Device::cpu();
    let x = Tensor::from_vec(vec![1.0f32, 2.0, 3.0], &[3], &device)?;

    let dx = grad(square_sum, &[0])(&[x.clone()])?;
    assert_eq!(dx[0].to_vec::<f32>()?, vec![2.0, 4.0, 6.0]);

    let fast = jit(square_sum);
    assert_eq!(fast.call(&[x])?[0].item::<f32>()?, 14.0);

    let rows = Tensor::from_vec(vec![1.0f32, 2.0, 3.0, 4.0], &[2, 2], &device)?;
    let per_row = vmap(square_sum, &[Some(0)], &[0]);
    assert_eq!(per_row(&[rows])?[0].to_vec::<f32>()?, vec![5.0, 25.0]);
    Ok(())
}
```

## Checkpoints

Safetensors files, with optional string metadata. `save_module` and `load_module` use the dotted parameter names; loading checks every name, shape and dtype and leaves the module untouched on error. Checkpoint files are treated as untrusted input.

```rust
use cetana::checkpoint::{load_module, save_module};
use cetana::device::Device;
use cetana::nn::Linear;
use cetana::DType;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let device = Device::cpu();
    let layer = Linear::new(4, 4, true, 1, DType::F32, &device)?;
    let path = std::env::temp_dir().join("cetana-readme.safetensors");
    save_module(&path, &layer, None)?;
    load_module(&path, &layer, &device)?;
    Ok(())
}
```

`checkpoint::save` and `checkpoint::load` work on plain name to tensor maps.

## Distributed training

`collective::ProcessGroup` has all-reduce, broadcast, all-gather, reduce-scatter and barrier, with async variants that return a `Work` handle. `collective::Ddp` wraps a module: it broadcasts the parameters from rank 0, then all-reduces gradients in buckets while backward is still running. A step is `prepare`, forward, `backward`, `finish`, optimizer step.

Groups come from `ProcessGroup::local(n)` (n threads in one process, ring over memory), `ProcessGroup::tcp(&TcpConfig)` (one process per rank, over the network) or `ProcessGroup::solo()`.

The gpt2 example runs both:

```sh
# two ranks as threads, gpu:0 and gpu:1
cargo run --release --example gpt2 --features gpu -- --ddp local:2 --dtype bf16

# one process per node
export CETANA_MASTER_ADDR=192.168.0.10:29500   # rank 0 listens here
export CETANA_WORLD_SIZE=2
export CETANA_JOIN_TOKEN=$(head -c 32 /dev/urandom | xxd -p -c 64)   # same on every node
CETANA_RANK=0 cargo run --release --example gpt2 --features gpu -- --ddp tcp --device gpu:0
CETANA_RANK=1 cargo run --release --example gpt2 --features gpu -- --ddp tcp --device gpu:0   # on the other node
```

`--batch` is per rank. For gradient accumulation, run all but the last micro-batch under `Ddp::no_sync()` and divide each loss by the micro-batch count. The TCP transport checks the join token when a rank connects and tags every frame with a keyed HMAC, so tampering, replay and reordering are rejected. It does not encrypt: traffic is readable on the wire. The tags cost about 38% of two-process gpt2 bf16 throughput on loopback (145k to 90k tokens/s); `CETANA_AUTHENTICATE_FRAMES=0` (on every rank) drops them on a network nobody else can reach. `CETANA_CONNECT_TIMEOUT_SECS`, `CETANA_COLLECTIVE_TIMEOUT_SECS` and `CETANA_HANDSHAKE_TIMEOUT_SECS` set the join, per-collective and per-connection handshake bounds.

## Examples

```sh
cargo run --release --example xor -- [--device cpu|gpu] [--steps N] [--load PATH] [--save PATH]
cargo run --release --example mlp_classify -- [--device cpu|gpu] [--steps N]
cargo run --release --example cnn_classify -- [--device cpu|gpu] [--epochs N] [--batch N] [--train N]
cargo run --release --example gpt2 --features gpu -- --device gpu --dtype bf16
```

`gpt2` trains a byte-level GPT-2 on generated sentences or on any file given with `--data`. Flags: `--device cpu|gpu|gpu:N`, `--dtype f32|bf16`, `--steps`, `--batch`, `--block`, `--layers`, `--heads`, `--embd`, `--lr`, `--log-every`, `--seed`, `--jit` (trace forward and backward once, replay each step), `--ddp local:N|tcp`, `--bucket-mb`.

## Status and limits

- Data-parallel scaling is about 1.5x on two RX 9060 XT without peer to peer access (gpt2 6 layers 384 wide bf16: 103k tokens/s on one GPU, about 150k with two local ranks or two processes over TCP). Gradients go through pinned host memory on a separate copy stream. In-process ranks on ROCm need `AMD_DIRECT_DISPATCH=0`; the gpt2 example sets it.
- The CPU path is a reference. It is correct and tested against the GPU kernels, and slow.
- Every operator has a CPU version; GPU kernels are checked against it at a stated tolerance. Mixed precision is opt-in (`--dtype bf16`).
- The `gpu` feature enables only the HIP and Vulkan backends. CUDA and Metal are not built or tested here.
- `--jit` in the gpt2 example does not combine with `--ddp`.
- The TCP group has no encryption, no reconnect, and a lost rank ends the run.
