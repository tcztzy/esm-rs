# esm-rs

`esm-rs` contains Rust-side ESM and ESM++ embedding code split out from `p2g`.

ESM++ is the supported 600M model path. The project loads Hugging Face
snapshot/cache files directly.

## Build

The Candle stack is pinned to `=0.9.1` on purpose. This keeps `candle-core`,
`candle-nn`, and `candle-flash-attn` on one matching release line while the
benchmark matrix is still being stabilized. It is a compatibility pin for this
repo, not a claim that V100 `sm70` becomes a flash-attn target.

```bash
cargo build --release --bin esm-embed --bin esmpp-embed
cargo build --release --features cuda --bin esm-embed --bin esmpp-embed   # Candle CUDA
```

On macOS, Candle is built with Accelerate and Metal enabled by default. Candle
CLIs use `--device mps` as the existing spelling for the Metal device; this is
not Apple Silicon-only. Pass `--device cpu` to force CPU.

The CUDA build follows Candle's CUDA toolchain requirements. With Candle
`=0.9.1`, the toolkit still needs headers such as `cuda_fp8.h`; on `ibgpu03`,
prefer the Spack CUDA 11.8 toolkit over `/usr/local/cuda-11.4`. This pin keeps
the Candle family on one reproducible release line while the benchmark matrix is
still being stabilized; it does not make the V100 `sm70` node a flash-attn
target.

## ESM++

`esmpp-embed` loads any local `Synthyra/ESMplusplus_large` snapshot/cache
directory containing `model.safetensors` and `config.json`:

```bash
cargo run --release --bin esmpp-embed -- \
  ~/.cache/huggingface/hub/models--Synthyra--ESMplusplus_large/snapshots/<REV>/model.safetensors \
  MKTAYIAKQRQISFVKSHFSRQDILDLWIYHT \
  --backend candle \
  --device cpu \
  --mean-pooled
```

On macOS Apple Silicon, run ESM++ inference through MLX:

```bash
cargo run --release --bin esmpp-embed -- \
  ~/.cache/huggingface/hub/models--Synthyra--ESMplusplus_large/snapshots/<REV>/model.safetensors \
  MKTAYIAKQRQISFVKSHFSRQDILDLWIYHT \
  --backend mlx \
  --mean-pooled
```

The MLX build requires Xcode's Metal Toolchain.

## ESM

`esm-embed` supports Hugging Face ESM snapshots with `model_type="esm"` and
Synthyra FastESM snapshots with `model_type="fast_esm"` when the checkpoint is a
single `model.safetensors` file. Sharded checkpoints need a multi-file loader
before they can run through the Rust CLI.

## Compare

Use the Python comparison script for numeric and timing checks against a Torch
reference on the same HF snapshot:

```bash
uv run --group bench python scripts/compare_embeddings.py --list-models
uv run --group bench python scripts/compare_embeddings.py --list-matrix

uv run --group bench python scripts/compare_embeddings.py \
  ~/.cache/huggingface/hub/models--Synthyra--ESMplusplus_large/snapshots/<REV>/model.safetensors \
  MKTAYIAKQRQISFVKSHFSRQDILDLWIYHT \
  --family esmpp \
  --device cpu \
  --dtype float32 \
  --rust-backend candle \
  --rust-device cpu \
  --repeat 5
```

Run the explicit matrix for one checkpoint:

```bash
uv run --group bench python scripts/compare_embeddings.py \
  ~/.cache/huggingface/hub/models--Synthyra--ESMplusplus_large/snapshots/<REV>/model.safetensors \
  MKTAYIAKQRQISFVKSHFSRQDILDLWIYHT \
  --matrix \
  --jsonl-out runs/esmpp-compare.jsonl
```
