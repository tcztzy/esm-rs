# SPEC

§G
Rust/Python protein LM embedding lab: run HF ESM and ESM++ directly from Hub
snapshot/cache files, and own perf across sane backend/device/dtype combos.

§C
- Rust 2024 crate. Default backend `candle` CPU.
- Optional Candle devices require Cargo feature `cuda` or `metal`; unsupported builds error/skip explicitly.
- Candle CUDA builds require a CUDA toolkit new enough for Candle kernels, including `cuda_fp8.h`.
- Optional `mlx` backend only on macOS with Cargo feature `mlx`.
- Perf scope covers backend `candle|mlx|pytorch` and device `cpu|cuda|mps`; no `tch-rs`.
- `pytorch` backend is Python Torch runner, used as correctness/perf reference.
- Precision scope covers `float32|float16|bfloat16` where backend/device supports it.
- Unsupported combos are explicit skip records, not silent absence.
- Rust checkpoint boundary is local HF `model.safetensors` plus sibling `config.json`.
- HF ESM and ESM++ load directly from Hugging Face Hub snapshot/cache paths.
- ESM++ is the only Rust path for the 600M model family.
- CLI stdout is machine-readable JSON for embeddings/timing; errors go stderr and exit 1.
- Python tools are for benchmark/reference runners.

§I
- I.lib: crate `esm_rs`; public API has `Result`, `Error`, `CandleEsmModel`, `EsmConfig`, `EsmSequenceTokenizer`, `CandleEsmppModel`, `EsmppConfig`, `EsmppSequenceTokenizer`, gated `MlxEsmppModel`.
- I.cli.esm-embed: `esm-embed CHECKPOINT SEQUENCE... [--mean-pooled] [--device cpu|cuda|mps] [--dtype float32|float16|bfloat16] [--repeat N] [--timing-only]`.
- I.cli.esmpp-embed: `esmpp-embed CHECKPOINT SEQUENCE... [--mean-pooled] [--backend candle|mlx] [--device cpu|cuda|mps] [--dtype float32|float16|bfloat16] [--repeat N] [--timing-only]`; default backend is `candle`, MLX only supports `mps` and `float32`.
- I.compare: `scripts/compare_embeddings.py [CHECKPOINT SEQUENCE] --family auto|esm|esmpp --mode both|mean-pooled|per-residue --device cpu|cuda|mps --dtype float32|float16|bfloat16 --rust-backend candle|mlx --rust-device cpu|cuda|mps --rust-dtype float32|float16|bfloat16 --repeat N --list-matrix|--matrix`; writes JSON rows with Rust timing, Torch timing, numeric gap, and explicit skip rows.
- I.models: `scripts/compare_embeddings.py --list-models`; lists supported model presets and whether each can run directly through Rust CLI or only through PyTorch reference.
- I.hf-cache: HF ESM/ESM++ `model.safetensors` and `config.json` may be loaded from Hugging Face Hub snapshot/cache paths directly.
- I.reference: upstream PyTorch runners load canonical model ids directly.
- I.bench: benchmark matrix runner ? accepts model, checkpoint, backend, device, dtype, sequence lengths, batch sizes, warmup, repeat, output path.
- I.perf: benchmark artifact ? writes JSONL/CSV/Markdown with host, OS, arch, backend version, device name, dtype, model, seq_len, batch, load_ms, infer_ms, throughput, memory, numeric gap, perf gap when available.

§V
- V1 `Error::Display` returns inner message; only `Error::Io` exposes source.
- V2 Tokenizers uppercase residues and add `CLS...EOS`.
- V3 Unknown tokens map to `UNK` for HF ESM and ESM++.
- V4 Model embedding output strips special tokens; per-residue rows equal input residue count; empty mean pool returns `d_model` zeros.
- V5 `--timing-only` requires exactly one sequence and emits timing JSON with mode, repeat, load/infer ms, shape fields.
- V6 Multiple sequence CLI calls preserve argument order and output JSON array; single sequence outputs one embedding object/array.
- V7 HF ESM config accepts `model_type="esm"` and Synthyra `model_type="fast_esm"`; supports absolute or rotary positions; rejects other position types.
- V8 ESM++ config requires `model_type="ESMplusplus"`; MLX path compiles only under `target_os=macos` plus `mlx`.
- V9 HF snapshot/cache paths are valid checkpoint inputs when `model.safetensors` and sibling `config.json` exist.
- V10 Rust model inputs stay HF snapshot/cache files; no project-local checkpoint format.
- V11 Benchmark matrix enumerates all requested backend/device combos and records each as `ok|skip|fail` with reason.
- V12 Perf rows include enough environment data to reproduce: git rev ?, command, model id, checkpoint path, backend, device, dtype, warmup, repeat, seq_len, batch.
- V13 Timing separates load, warmup, and measured inference; measured inference excludes checkpoint load.
- V14 Device labels are canonical `cpu|cuda|mps`; backend-specific names like Candle Metal or MLX GPU map to `mps`.
- V15 PyTorch backend stays in Python Torch; project does not add `tch-rs` binding path.
- V16 Every optimized/backend run has matching upstream PyTorch reference row when model/device/dtype is supported, else explicit skip reason.
- V17 Numeric gap reports at least `max_abs_diff`, `mean_abs_diff`, and cosine similarity for mean-pooled and per-residue outputs.
- V18 Perf gap reports latency ratio and throughput ratio versus upstream PyTorch reference for same model, device, dtype, seq_len, batch, mode.
- V19 Dtype labels are canonical `float32|float16|bfloat16`; unsupported dtype/backend/device combos are skip rows.
- V20 Comparison rows are JSON/JSONL first and include family, checkpoint, sequence length, mode, backend/device/dtype combo, output shapes, timings, numeric status, and perf gap ratios.
- V21 `--list-matrix` enumerates planned combos for Candle `cpu|cuda|mps` x `float32|float16|bfloat16`, MLX MPS float32, and PyTorch `cpu|cuda|mps` x `float32|float16|bfloat16`.
- V22 ESM1b and ESM1v use the ESM absolute-position architecture and are PyTorch-reference candidates; Rust direct loading requires safetensors, which the facebook ESM1b/ESM1v repos do not publish.
- V23 macOS-only native acceleration dependencies stay target-scoped; Linux default/release builds must not pull `accelerate-src`.

§T
id|status|task|cites
T1|.|add real batch inference path instead of per-sequence loop for multi-sequence CLI|V6,I.cli.esm-embed,I.cli.esmpp-embed
T2|.|add CLI tests for JSON shapes, ordering, and `--timing-only` rejection|V5,V6,I.cli.esm-embed,I.cli.esmpp-embed
T3|.|add config/tokenizer tests for ESM model_type, ESM++ model_type, and unknown tokens|V2,V3,V7,V8,I.lib
T4|.|add gated MLX-vs-candle ESM++ parity check on macOS|V8,I.cli.esmpp-embed
T5|.|design benchmark matrix schema and CLI/output contract|V11,V12,V13,V14,I.bench,I.perf
T6|.|add PyTorch Python inference runner for HF ESM/ESM++ on `cpu|cuda|mps`|V15,I.bench
T7|x|add Candle device selection for supported `cpu|cuda|mps` builds, with explicit unsupported skips|V11,V14,I.bench
T8|.|add MLX benchmark backend for macOS `mps` path, with skip elsewhere|V8,V11,V14,I.bench
T9|.|build benchmark matrix runner: warmup/repeat, seq_len/batch sweep, JSONL/CSV/Markdown outputs|V11,V12,V13,I.bench,I.perf
T10|.|add perf report docs: compare combos, read throughput/latency/memory, reproduce exact run|V12,V13,I.perf
T11|.|add upstream PyTorch reference runners for HF ESM/ESM++|V16,I.reference
T12|.|add dtype sweep and canonical skip handling for `float32|float16|bfloat16`|V11,V19,I.bench,I.perf
T13|.|compute numeric gap metrics against upstream reference for pooled and per-residue outputs|V16,V17,I.reference,I.perf
T14|.|compute perf gap ratios against upstream reference for same model/device/dtype/shape|V16,V18,I.reference,I.perf
T15|.|add HF snapshot/cache acquisition/provenance flow; avoid copying HF safetensors unless requested|V9,I.hf-cache
T16|x|add single-checkpoint Rust-vs-Torch numeric/perf comparison script|V15,V17,V18,V19,V20,I.compare
T17|x|write explicit comparison matrix into script and expose `--list-matrix`/`--matrix`|V11,V19,V21,I.compare

§B
id|date|cause|fix
B1|2026-04-22|`candle-core/accelerate` was enabled globally, so Linux builds tried to link Apple frameworks|V23; moved Accelerate to macOS target dependency
B2|2026-04-22|`ibgpu03` `/usr/local/cuda-11.4` lacks `cuda_fp8.h`, and Spack CUDA 11.8 then fails Candle 0.9.2 full kernel build on V100 `sm_70` MoE BF16 WMMA kernels|external toolchain/hardware constraint; ESM-only CUDA smoke works with a temporary vendored Candle kernel patch excluding unused MoE kernels
B3|2026-04-23|Downgrading Candle to 0.9.1 removed `candle_nn::cpu_flash_attention`, so CPU attention must use eager matmul/softmax instead of the old fused helper|external dependency API drift; keep CPU path explicit
B4|2026-04-23|Adding true ESM++ batch tensors left a batch dimension in single-sequence `embed_sequence`/`mean_pooled_embedding`, so numeric sanity through `esmpp-embed` failed with rank mismatch|V4; single-sequence APIs reshape back to residue-major outputs before JSON/vector conversion
B5|2026-04-23|`ibgpu03` Python benchmark env did not expose `git` in PATH, so environment metadata collection crashed before writing skip/fail rows|V12; missing `git` now records `git_rev=null` instead of aborting
