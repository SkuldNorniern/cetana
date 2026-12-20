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

Call `Module::to` before building the optimizer. `clip_grad_norm` stays on the device; `.item()` on its result syncs.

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

Traced once per input signature, then replayed. `jit` fuses elementwise chains on the GPU, and on the GPU it records the kernel launches of the first run and replays them on later calls with the same input layouts: no graph walk, kernel lookup or allocation per call, inputs rebound and results written to fresh buffers. `trace::capture` does the same for any function, including ones that update device state in place; `nn::generate` uses it for the per-token decode step. A function that reads device data on the host, or draws random numbers from a host seed, is never recorded and runs as plain calls.

## Also in the box

- `checkpoint`: safetensors, `save_module` / `load_module`. Files are treated as untrusted input.
- `data`: `Dataset`, samplers (shuffled, distributed), `DataLoader` with worker threads and device prefetch.
- `optim`: SGD, Adam, AdamW, param groups, opt-in f32 master weights, `GradScaler`.
- `collective`: all-reduce and friends over threads (`ProcessGroup::local`) or TCP (`ProcessGroup::tcp`), and `Ddp` with bucketed gradient all-reduce and `no_sync`.

## Distributed

```sh
# two ranks as threads
cargo run --release --example gpt2 --features gpu -- --ddp local:2 --dtype bf16

# one process per node
export CETANA_MASTER_ADDR=192.168.0.10:29500
export CETANA_WORLD_SIZE=2
export CETANA_JOIN_TOKEN=$(head -c 32 /dev/urandom | xxd -p -c 64)   # same on every node
CETANA_RANK=0 cargo run --release --example gpt2 --features gpu -- --ddp tcp
CETANA_RANK=1 cargo run --release --example gpt2 --features gpu -- --ddp tcp   # other node
```

TCP frames are sealed with AES-256-GCM (encrypted; tampering and replay rejected). That costs about 30% on gpt2 over loopback; `CETANA_SECURE_FRAMES=0` on every rank turns it off for a private network. `CETANA_TCP_STREAMS=N` (1 to 16, same on every rank) opens N connections per link and seals them in parallel; 2 to 4 win back most of the cost.

`--ddp udp` (or `CETANA_TRANSPORT=udp`) joins over TCP, then sends sealed, retransmitted UDP datagrams (`CETANA_UDP_SOCKETS`, `CETANA_UDP_PAYLOAD`, `CETANA_UDP_WINDOW`).
On loopback it is slower than TCP (about a third at 1400-byte payloads); try `CETANA_UDP_PAYLOAD=8900 CETANA_UDP_WINDOW=16` on a jumbo-frame LAN.

`--ddp shm` (or `CETANA_TRANSPORT=shm`) is for one process per GPU on one machine: it joins over TCP, then moves data through shared-memory rings (`CETANA_SHM_SLOTS`, `CETANA_SHM_SLOT_BYTES`).
Shared memory is not encrypted; segments are mode 0600 under a random name and unlinked once both ends map them.

## Examples

```sh
cargo run --release --example xor
cargo run --release --example mlp_classify
cargo run --release --example cnn_classify
cargo run --release --example gpt2 --features gpu -- --device gpu --dtype bf16
```

gpt2 trains a byte-level model on generated text or `--data FILE`. See `examples/gpt2/main.rs` for flags.

## Limits

- gpt2 6x384 bf16 on one RX 9060 XT: ~100k tokens/s, ~150k on two (no peer to peer).
- CPU path is the reference: correct, slow.
- Only HIP and Vulkan are built and tested; CUDA and Metal not yet.
- `--jit` does not combine with `--ddp`. TCP has no reconnect; a lost rank ends the run.
