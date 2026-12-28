# Cetana

Rust library for training and running neural networks. Models are plain structs of tensors; `grad`, `vmap` and `jit` are functions over them, JAX-style. CPU, or GPU through ZenGPU (HIP, CUDA, Metal and Vulkan).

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
let mut net = Sequential::new()
    .push(Linear::new(2, 8, true, 1, DType::F32, &device)?)
    .push(Activation::Tanh)
    .push(Linear::new(8, 1, true, 2, DType::F32, &device)?);
let adam = Adam::new(AdamConfig::default())?;
let mut state = adam.init(&net)?;
let lr = lr_tensor(1e-2)?;
let loss = |net: &Sequential, (x, y): &(Tensor, Tensor)| mse(&net.forward(x)?, y, Reduction::Mean);
for _ in 0..300 {
    let (_, grads) = value_and_grad(loss)(&net, &batch)?;
    adam.update(&mut state, &mut net, &grads, &lr, None)?;
}
```

A model is a plain struct whose tensors form a `Tree`; gradients come back as the same
struct, and optimizer state is a tree too. `jit(step)` compiles a whole training step,
update included.

`examples/` has xor, mlp_classify, cnn_classify, moe, gpt2 and llama.

## What's in it

- `nn`: losses in `nn::loss`, linear, conv, norms, attention (grouped KV, sliding window, softcap, ALiBi, packed sequences), KDA, LSTM/GRU, LoRA, KV cache, sparse or host-resident embeddings, and mixture-of-experts routing over a grouped matmul.
- `optim`: pure updates over trees: SGD, Adam(W), RMSprop, Adagrad, row-wise Adagrad with sparse row steps, Lion, Adafactor, Muon, schedules, EMA, gradient scaling. Clipping with `max_grad_norm` scales gradients by an f32 factor inside the Adam kernel.
- `trace`: `grad`, `vmap`, `jit`, `jvp`, remat, `scan`/`cond`/`while_loop`.
- `checkpoint`: safetensors of any tree, and full training state.
- `distributed`: data parallel with optional optimizer or parameter sharding, tensor and pipeline parallel, over threads in one process or TCP (AES-GCM) between hosts.

Llama and Qwen from Hugging Face weights, with LoRA fine-tuning and batched generation, are in `examples/llama`.

## Distributed

```sh
cargo run --release --example gpt2 --features gpu -- --ddp local:2 --shard parameters --jit
CETANA_MASTER_ADDR=10.0.0.1:29500 CETANA_WORLD_SIZE=2 CETANA_RANK=0 \
CETANA_JOIN_TOKEN=<hex> cargo run --release --example gpt2 --features gpu -- --ddp join:2
```

## Across backends

CPU, HIP, CUDA and Vulkan agree to a tolerance, not bit for bit: kernels pick different tile orders per device and HIP uses the hardware `exp`, so sums round differently. On one training step of a small transformer, against the CPU, the loss matches to 1e-5 relative in f32 and 2e-3 in bf16, each gradient to 1e-5 (f32) or 5e-2 (bf16) of its largest element, and each updated weight to `lr` plus f32 rounding, or `3 * lr` plus one bf16 ulp (Adam's first step can flip the sign of a near-zero gradient). Check two machines with:

```sh
cargo run --release --example parity --features gpu -- --device hip --dtype bf16 --dump hip.safetensors
cargo run --release --example parity --features cuda -- --device cuda --dtype bf16 --compare hip.safetensors
```

## Limits

- gpt2 6x384 bf16 on one RX 9060 XT: ~153k tokens/s with `--jit`, ~149k eager (PyTorch 2.9 ROCm ~98k, `torch.compile` ~121k).
- HIP and Vulkan are tested on AMD. CUDA runs on an RTX 3080 Ti but about 4x slower than PyTorch. Metal is untested.
