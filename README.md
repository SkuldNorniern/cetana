# Cetana

Rust library for training and running neural networks. PyTorch-like eager API plus JAX-style `grad`, `vmap` and `jit`. CPU, or GPU through ZenGPU (HIP, CUDA, Metal and Vulkan).

## Build

```sh
cargo build --release --features gpu   # leave out --features gpu for cpu only
cargo build --release --features cuda  # gpu plus CUDA, needs the CUDA toolkit
```

```toml
[dependencies]
cetana = { git = "https://github.com/SkuldNorniern/Cetana", features = ["gpu"] }
```

## Example

```rust
let device = Device::cpu(); // or Device::default_gpu()?
let net = Sequential::new()
    .push(Linear::new(2, 8, true, 1, DType::F32, &device)?)
    .push(Activation::Tanh)
    .push(Linear::new(8, 1, true, 2, DType::F32, &device)?);
let mut optimizer = Adam::new(net.parameter_vars(), AdamConfig::default())?;
for _ in 0..300 {
    optimizer.zero_grad();
    functional::mse(&net.forward(&x)?, &y, functional::Reduction::Mean)?.backward()?;
    optimizer.step()?;
}

let dx = trace::grad(f, &[0])(&[t.clone()])?;
let y = trace::jit(f).call(&[t])?;
```

`examples/` has xor, mlp_classify, cnn_classify, gpt2 and llama.

## What's in it

- `nn`: linear, conv, norms, attention, KDA, LSTM/GRU, LoRA, KV cache, and sparse or host-resident embeddings.
- `optim`: SGD, Adam(W), RMSprop, Adagrad, row-wise Adagrad with sparse row steps, Lion, Adafactor, Muon, schedules, EMA.
- `trace`: `grad`, `vmap`, `jit`, `jvp`, remat, `scan`/`cond`/`while_loop`.
- `checkpoint`: safetensors and full training state.
- `collective`: DDP, ZeRO, FSDP, tensor and pipeline parallel over threads, shared memory, TCP (AES-GCM) or UDP.

Llama and Qwen from Hugging Face weights, with LoRA fine-tuning and batched generation, are in `examples/llama`.

## Distributed

```sh
cargo run --release --example gpt2 --features gpu -- --ddp local:2 --zero 3
CETANA_MASTER_ADDR=10.0.0.1:29500 CETANA_WORLD_SIZE=2 CETANA_RANK=0 \
CETANA_JOIN_TOKEN=<hex> cargo run --release --example gpt2 --features gpu -- --ddp tcp
```

## Limits

- gpt2 6x384 bf16 on one RX 9060 XT: ~148k tokens/s (PyTorch 2.9 ROCm ~98k, `torch.compile` ~121k).
- HIP and Vulkan are tested on AMD. CUDA runs on an RTX 3080 Ti but about 4x slower than PyTorch. Metal is untested.
- Tensor and pipeline parallel run in one process only.
