#!/usr/bin/env python3
"""Compare Rust embeddings against a Python Torch reference on HF snapshots."""

import argparse
import json
import math
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


ESM_TOKENS = "LAGVSERTIDPKQNFYMHCXBUZO.-"
ESMPP_TOKENS = "LAGVSERTIDPKQNFYMHCXBUZO.-|"
FAMILIES = ["esm", "esmpp"]
MODES = ["mean-pooled", "per-residue"]
DEVICES = ["cpu", "cuda", "mps"]
DTYPES = ["float32", "float16", "bfloat16"]


BACKEND_COMBOS = [
    {
        "backend": "candle",
        "runner": "rust-cli",
        "families": ["esm", "esmpp"],
        "devices": DEVICES,
        "dtypes": DTYPES,
        "modes": MODES,
        "note": "Rust Candle dtype sweep; cuda requires its cargo feature; mps means Candle Metal on macOS hardware",
    },
    {
        "backend": "mlx",
        "runner": "rust-cli",
        "families": ["esmpp"],
        "devices": ["mps"],
        "dtypes": ["float32"],
        "modes": MODES,
        "note": "macOS aarch64 backend (compiled unconditionally on Apple Silicon)",
    },
    {
        "backend": "pytorch",
        "runner": "python",
        "families": FAMILIES,
        "devices": DEVICES,
        "dtypes": DTYPES,
        "modes": MODES,
        "note": "Torch reference and dtype/device baseline; unavailable combos emit skip",
    },
]

MODEL_PRESETS = [
    {
        "id": "facebook/esm1b_t33_650M_UR50S",
        "family": "esm",
        "architecture": "esm1_absolute",
        "checkpoint_files": ["pytorch_model.bin"],
        "rust_cli_direct": False,
        "pytorch_reference": True,
        "note": "HF repo does not publish model.safetensors; Rust CLI needs safetensors first.",
    },
    *[
        {
            "id": f"facebook/esm1v_t33_650M_UR90S_{idx}",
            "family": "esm",
            "architecture": "esm1_absolute",
            "checkpoint_files": ["pytorch_model.bin"],
            "rust_cli_direct": False,
            "pytorch_reference": True,
            "note": "HF repo does not publish model.safetensors; Rust CLI needs safetensors first.",
        }
        for idx in range(1, 6)
    ],
    *[
        {
            "id": f"Synthyra/ESM2-{size}",
            "family": "esm",
            "architecture": "fast_esm_rotary",
            "checkpoint_files": ["model.safetensors"],
            "rust_cli_direct": True,
            "pytorch_reference": True,
            "note": "single-file safetensors FastESM/ESM2 snapshot.",
        }
        for size in ["8M", "35M", "150M", "650M"]
    ],
    {
        "id": "Synthyra/ESM2-3B",
        "family": "esm",
        "architecture": "fast_esm_rotary",
        "checkpoint_files": [
            "model-00001-of-00003.safetensors",
            "model-00002-of-00003.safetensors",
            "model-00003-of-00003.safetensors",
        ],
        "rust_cli_direct": False,
        "pytorch_reference": True,
        "note": "sharded safetensors; Rust CLI needs multi-file loader first.",
    },
    {
        "id": "Synthyra/ESMplusplus_small",
        "family": "esmpp",
        "architecture": "esmpp",
        "checkpoint_files": ["model.safetensors"],
        "rust_cli_direct": True,
        "pytorch_reference": True,
        "note": "normal ESM++ 600M runtime path.",
    },
    {
        "id": "Synthyra/ESMplusplus_large",
        "family": "esmpp",
        "architecture": "esmpp",
        "checkpoint_files": ["model.safetensors"],
        "rust_cli_direct": True,
        "pytorch_reference": True,
        "note": "normal ESM++ 600M runtime path.",
    },
]


class SkipCombo(Exception):
    pass


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare esm-rs CLI output with a Python Torch reference."
    )
    parser.add_argument("checkpoint", nargs="?", type=Path, help="Path to model.safetensors")
    parser.add_argument("sequence", nargs="?", help="Protein sequence")
    parser.add_argument(
        "--family",
        choices=["auto", "esm", "esmpp"],
        default="auto",
        help="Model family. Default: infer from sibling config.json.",
    )
    parser.add_argument(
        "--mode",
        choices=["both", "mean-pooled", "per-residue"],
        default="both",
        help="Embedding mode to compare. Default: both.",
    )
    parser.add_argument(
        "--device",
        choices=["cpu", "cuda", "mps"],
        default="cpu",
        help="Torch reference device. Default: cpu.",
    )
    parser.add_argument(
        "--dtype",
        choices=["float32", "float16", "bfloat16"],
        default="float32",
        help="Torch reference dtype. Default: float32.",
    )
    parser.add_argument("--repeat", type=int, default=5, help="Measured repeat count.")
    parser.add_argument("--warmup", type=int, default=1, help="Torch warmup count.")
    parser.add_argument(
        "--rust-runner",
        type=Path,
        help="Rust runner path. Default: target/release/{esm,esmpp}-embed.",
    )
    parser.add_argument(
        "--rust-backend",
        choices=["auto", "candle", "mlx"],
        default="auto",
        help="Rust CLI backend for esmpp-embed. Default: auto (MLX on macOS, Candle otherwise).",
    )
    parser.add_argument(
        "--rust-device",
        choices=DEVICES,
        default="cpu",
        help="Rust Candle device. Default: cpu.",
    )
    parser.add_argument(
        "--rust-dtype",
        choices=DTYPES,
        default="float32",
        help="Rust Candle dtype. Default: float32.",
    )
    parser.add_argument(
        "--jsonl-out",
        type=Path,
        help="Append machine-readable rows to this JSONL file.",
    )
    parser.add_argument(
        "--list-matrix",
        action="store_true",
        help="Print all planned backend/device/dtype comparison rows and exit.",
    )
    parser.add_argument(
        "--list-models",
        action="store_true",
        help="Print model presets and direct Rust/PyTorch support status, then exit.",
    )
    parser.add_argument(
        "--matrix",
        action="store_true",
        help="Run the explicit matrix for this checkpoint family.",
    )
    args = parser.parse_args()
    if (
        not args.list_matrix
        and not args.list_models
        and (args.checkpoint is None or args.sequence is None)
    ):
        parser.error(
            "checkpoint and sequence are required unless --list-matrix or --list-models is used"
        )
    return args


def planned_matrix(family_filter: str | None = None) -> list[dict[str, Any]]:
    rows = []
    for family in FAMILIES:
        if family_filter is not None and family != family_filter:
            continue
        for device in DEVICES:
            for dtype in DTYPES:
                for mode in MODES:
                    rows.append(
                        {
                            "schema": "esm-rs.matrix.v1",
                            "id": f"{family}.candle.{device}.{dtype}.vs.pytorch.{device}.{dtype}.{mode}",
                            "family": family,
                            "mode": mode,
                            "candidate_backend": "candle",
                            "candidate_runner": "rust-cli",
                            "candidate_device": device,
                            "candidate_dtype": dtype,
                            "reference_backend": "pytorch",
                            "reference_device": device,
                            "reference_dtype": dtype,
                            "note": f"Rust Candle {device} {dtype} vs Torch {device} {dtype} reference",
                        }
                    )
    if family_filter in (None, "esmpp"):
        for mode in MODES:
            rows.append(
                {
                    "schema": "esm-rs.matrix.v1",
                    "id": f"esmpp.mlx.mps.float32.vs.pytorch.mps.float32.{mode}",
                    "family": "esmpp",
                    "mode": mode,
                    "candidate_backend": "mlx",
                    "candidate_runner": "rust-cli",
                    "candidate_device": "mps",
                    "candidate_dtype": "float32",
                    "reference_backend": "pytorch",
                    "reference_device": "mps",
                    "reference_dtype": "float32",
                    "note": "Rust MLX vs Torch MPS float32 reference",
                }
            )
    for family in FAMILIES:
        if family_filter is not None and family != family_filter:
            continue
        for device in DEVICES:
            for dtype in DTYPES:
                for mode in MODES:
                    rows.append(
                        {
                            "schema": "esm-rs.matrix.v1",
                            "id": f"{family}.pytorch.{device}.{dtype}.vs.pytorch.cpu.float32.{mode}",
                            "family": family,
                            "mode": mode,
                            "candidate_backend": "pytorch",
                            "candidate_runner": "python",
                            "candidate_device": device,
                            "candidate_dtype": dtype,
                            "reference_backend": "pytorch",
                            "reference_device": "cpu",
                            "reference_dtype": "float32",
                            "note": "Torch dtype/device run vs Torch CPU float32 baseline",
                        }
                    )
    return rows


def read_config(checkpoint: Path) -> dict[str, Any]:
    config_path = checkpoint.parent / "config.json"
    with config_path.open() as handle:
        return json.load(handle)


def infer_family(config: dict[str, Any], requested: str) -> str:
    if requested != "auto":
        return requested
    model_type = config.get("model_type")
    if model_type == "esm":
        return "esm"
    if model_type == "fast_esm":
        return "esm"
    if model_type == "ESMplusplus":
        return "esmpp"
    raise ValueError(f"cannot infer family from model_type={model_type!r}")


def default_runner(family: str) -> Path:
    release = Path("target") / "release" / f"{family}-embed"
    if release.exists():
        return release
    return Path("target") / "debug" / f"{family}-embed"


def run_json(cmd: list[str]) -> Any:
    proc = subprocess.run(cmd, text=True, capture_output=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"command failed ({proc.returncode}): {' '.join(cmd)}\n{proc.stderr.strip()}"
        )
    return json.loads(proc.stdout)


def rust_mode_args(mode: str) -> list[str]:
    return ["--mean-pooled"] if mode == "mean-pooled" else []


def run_rust(
    runner: Path,
    checkpoint: Path,
    sequence: str,
    mode: str,
    repeat: int,
    family: str,
    backend: str,
    device: str,
    dtype: str,
) -> tuple[Any, dict[str, Any]]:
    if not runner.exists():
        raise FileNotFoundError(f"Rust runner not found: {runner}")
    base = [str(runner)]
    if family == "esmpp" and backend != "auto":
        base.extend(["--backend", backend])
    base.extend(["--device", device, "--dtype", dtype, str(checkpoint), sequence])
    output = run_json(base + rust_mode_args(mode))
    timing = run_json(
        base + rust_mode_args(mode) + ["--repeat", str(repeat), "--timing-only"]
    )
    return output, timing


def require_torch():
    try:
        import torch
    except ImportError as err:
        raise RuntimeError(
            "missing torch dependency; run with `uv run --group bench python ...`"
        ) from err
    return torch


def torch_dtype(torch: Any, name: str) -> Any:
    return {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }[name]


def torch_device(torch: Any, name: str) -> Any:
    if name == "cuda" and not torch.cuda.is_available():
        raise SkipCombo("cuda is not available")
    if name == "mps" and not torch.backends.mps.is_available():
        raise SkipCombo("mps is not available")
    return torch.device(name)


def sync_torch(torch: Any, device: Any) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps" and hasattr(torch, "mps"):
        torch.mps.synchronize()


class ResidueTokenizer:
    def __init__(self, tokens: str, start: int, eos: int, unk: int) -> None:
        self.vocab = {token: idx + 4 for idx, token in enumerate(tokens)}
        self.start = start
        self.eos = eos
        self.unk = unk

    def encode(self, sequence: str) -> list[int]:
        return [
            self.start,
            *(self.vocab.get(aa.upper(), self.unk) for aa in sequence),
            self.eos,
        ]


class EsmTransformersReference:
    def __init__(self, checkpoint: Path, device_name: str, dtype_name: str) -> None:
        torch = require_torch()
        try:
            from transformers import AutoModel
        except ImportError as err:
            raise RuntimeError(
                "missing transformers dependency; run with `uv run --group bench python ...`"
            ) from err

        config = read_config(checkpoint)
        self.torch = torch
        self.device = torch_device(torch, device_name)
        self.dtype = torch_dtype(torch, dtype_name)
        self.tokenizer = ResidueTokenizer(
            ESM_TOKENS,
            start=0,
            eos=int(config.get("eos_token_id", 2)),
            unk=3,
        )
        self.model = AutoModel.from_pretrained(
            checkpoint.parent,
            local_files_only=True,
            trust_remote_code=True,
            torch_dtype=self.dtype,
        )
        self.model.to(self.device)
        self.model.eval()

    def residues(self, sequence: str) -> Any:
        torch = self.torch
        tokens = self.tokenizer.encode(sequence)
        input_ids = torch.tensor([tokens], dtype=torch.long, device=self.device)
        attention_mask = torch.ones_like(input_ids)
        with torch.inference_mode():
            hidden = self.model(
                input_ids=input_ids, attention_mask=attention_mask
            ).last_hidden_state
        return hidden[0, 1 : len(tokens) - 1, :].float()


class EsmppTorchReference:
    def __init__(self, checkpoint: Path, device_name: str, dtype_name: str) -> None:
        torch = require_torch()
        try:
            from safetensors.torch import load_file
        except ImportError as err:
            raise RuntimeError(
                "missing safetensors dependency; run with `uv run --group bench python ...`"
            ) from err

        config = read_config(checkpoint)
        self.torch = torch
        self.device = torch_device(torch, device_name)
        self.dtype = torch_dtype(torch, dtype_name)
        self.d_model = int(config["hidden_size"])
        self.n_heads = int(config["num_attention_heads"])
        self.n_layers = int(config["num_hidden_layers"])
        self.head_dim = self.d_model // self.n_heads
        self.scale = math.sqrt(self.n_layers / 36.0)
        self.tokenizer = ResidueTokenizer(ESMPP_TOKENS, start=0, eos=2, unk=3)
        raw = load_file(str(checkpoint))
        self.weights = {
            key: value.to(device=self.device, dtype=self.dtype)
            for key, value in raw.items()
        }

    def residues(self, sequence: str) -> Any:
        torch = self.torch
        tokens = self.tokenizer.encode(sequence)
        input_ids = torch.tensor(tokens, dtype=torch.long, device=self.device)
        with torch.inference_mode():
            x = torch.nn.functional.embedding(input_ids, self.weights["embed.weight"])
            x = x.unsqueeze(0)
            cos, sin = self.rotary(len(tokens))
            for idx in range(self.n_layers):
                x = self.block(x, idx, cos, sin)
            x = self.layer_norm_no_bias(x, "transformer.norm")
        return x[0, 1 : len(tokens) - 1, :].float()

    def rotary(self, seq_len: int) -> tuple[Any, Any]:
        torch = self.torch
        half = self.head_dim // 2
        idx = torch.arange(half, device=self.device, dtype=self.dtype)
        inv_freq = 1.0 / (10000.0 ** ((2 * idx) / self.head_dim))
        positions = torch.arange(seq_len, device=self.device, dtype=self.dtype)
        freqs = positions[:, None] * inv_freq[None, :]
        return (
            torch.cos(freqs).reshape(1, seq_len, 1, half),
            torch.sin(freqs).reshape(1, seq_len, 1, half),
        )

    def apply_rotary(self, x: Any, cos: Any, sin: Any) -> Any:
        first, second = x.chunk(2, dim=-1)
        return self.torch.cat((first * cos - second * sin, second * cos + first * sin), dim=-1)

    def weight(self, name: str) -> Any:
        return self.weights[f"{name}.weight"]

    def bias(self, name: str) -> Any | None:
        return self.weights.get(f"{name}.bias")

    def linear(self, x: Any, name: str) -> Any:
        return self.torch.nn.functional.linear(x, self.weight(name), self.bias(name))

    def linear_no_bias(self, x: Any, name: str) -> Any:
        return self.torch.nn.functional.linear(x, self.weight(name), None)

    def layer_norm(self, x: Any, name: str) -> Any:
        return self.torch.nn.functional.layer_norm(
            x, (x.shape[-1],), self.weight(name), self.bias(name), eps=1e-5
        )

    def layer_norm_no_bias(self, x: Any, name: str) -> Any:
        return self.torch.nn.functional.layer_norm(
            x, (x.shape[-1],), self.weight(name), None, eps=1e-5
        )

    def block(self, x: Any, idx: int, cos: Any, sin: Any) -> Any:
        torch = self.torch
        base = f"transformer.blocks.{idx}"
        y = self.layer_norm(x, f"{base}.attn.layernorm_qkv.0")
        qkv = self.linear_no_bias(y, f"{base}.attn.layernorm_qkv.1")
        q, k, v = qkv.chunk(3, dim=-1)
        q = self.layer_norm_no_bias(q, f"{base}.attn.q_ln")
        k = self.layer_norm_no_bias(k, f"{base}.attn.k_ln")
        seq_len = q.shape[1]
        q = q.reshape(1, seq_len, self.n_heads, self.head_dim)
        k = k.reshape(1, seq_len, self.n_heads, self.head_dim)
        v = v.reshape(1, seq_len, self.n_heads, self.head_dim)
        q = self.apply_rotary(q, cos, sin).transpose(1, 2)
        k = self.apply_rotary(k, cos, sin).transpose(1, 2)
        v = v.transpose(1, 2)
        att = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        att = torch.softmax(att, dim=-1)
        y = torch.matmul(att, v).transpose(1, 2).reshape(1, seq_len, self.d_model)
        y = self.linear_no_bias(y, f"{base}.attn.out_proj")
        x = x + y / self.scale

        y = self.layer_norm(x, f"{base}.ffn.0")
        y = self.linear_no_bias(y, f"{base}.ffn.1")
        first, second = y.chunk(2, dim=-1)
        y = torch.nn.functional.silu(first) * second
        y = self.linear_no_bias(y, f"{base}.ffn.3")
        return x + y / self.scale


def load_reference(
    family: str, checkpoint: Path, device_name: str, dtype_name: str
) -> tuple[Any, float]:
    start = time.perf_counter()
    if family == "esm":
        reference = EsmTransformersReference(checkpoint, device_name, dtype_name)
    else:
        reference = EsmppTorchReference(checkpoint, device_name, dtype_name)
    load_ms = (time.perf_counter() - start) * 1000.0
    return reference, load_ms


def run_reference(
    reference: Any, sequence: str, mode: str, repeat: int, warmup: int
) -> tuple[Any, dict[str, float]]:
    torch = reference.torch
    for _ in range(warmup):
        output = reference.residues(sequence)
        if mode == "mean-pooled":
            output = output.mean(dim=0) if output.shape[0] else output.new_zeros(output.shape[-1])
        sync_torch(torch, reference.device)
    start = time.perf_counter()
    for _ in range(repeat):
        output = reference.residues(sequence)
        if mode == "mean-pooled":
            output = output.mean(dim=0) if output.shape[0] else output.new_zeros(output.shape[-1])
        sync_torch(torch, reference.device)
    total_ms = (time.perf_counter() - start) * 1000.0
    return output.cpu(), {
        "infer_total_ms": total_ms,
        "infer_avg_ms": total_ms / repeat,
        "warmup": warmup,
        "repeat": repeat,
    }


def tensor_from_json(torch: Any, value: Any) -> Any:
    return torch.tensor(value, dtype=torch.float32)


def shape_of(value: Any) -> list[int]:
    if not isinstance(value, list):
        return []
    if not value:
        return [0]
    return [len(value), *shape_of(value[0])]


def metrics(torch: Any, rust_value: Any, reference_value: Any) -> dict[str, Any]:
    rust = tensor_from_json(torch, rust_value)
    ref = reference_value.float()
    if list(rust.shape) != list(ref.shape):
        return {
            "status": "fail",
            "reason": f"shape mismatch rust={list(rust.shape)} torch={list(ref.shape)}",
        }
    diff = (rust - ref).abs()
    flat_rust = rust.flatten()
    flat_ref = ref.flatten()
    cosine = None
    if flat_rust.numel() > 0:
        cosine = float(
            torch.nn.functional.cosine_similarity(flat_rust, flat_ref, dim=0).item()
        )
    return {
        "status": "ok",
        "max_abs_diff": float(diff.max().item()) if diff.numel() else 0.0,
        "mean_abs_diff": float(diff.mean().item()) if diff.numel() else 0.0,
        "cosine_similarity": cosine,
    }


def perf_gap(rust_timing: dict[str, Any], torch_timing: dict[str, float]) -> dict[str, float]:
    rust_avg = float(rust_timing["infer_avg_ms"])
    torch_avg = float(torch_timing["infer_avg_ms"])
    return {
        "latency_ratio_rust_over_torch": rust_avg / torch_avg,
        "throughput_ratio_rust_over_torch": torch_avg / rust_avg,
    }


def compare_mode(
    args: argparse.Namespace,
    family: str,
    mode: str,
    *,
    reference_device: str | None = None,
    reference_dtype: str | None = None,
    matrix_row: dict[str, Any] | None = None,
) -> dict[str, Any]:
    torch = require_torch()
    runner = args.rust_runner or default_runner(family)
    rust_backend = matrix_row["candidate_backend"] if matrix_row else args.rust_backend
    rust_device = matrix_row["candidate_device"] if matrix_row else args.rust_device
    rust_dtype = matrix_row["candidate_dtype"] if matrix_row else args.rust_dtype
    if family == "esm" and rust_backend != "candle":
        raise SkipCombo("ESM Rust CLI only supports candle backend")
    rust_output, rust_timing = run_rust(
        runner,
        args.checkpoint,
        args.sequence,
        mode,
        args.repeat,
        family,
        rust_backend,
        rust_device,
        rust_dtype,
    )
    if matrix_row is not None:
        actual_backend = rust_timing.get("backend", "candle")
        expected_backend = matrix_row["candidate_backend"]
        if actual_backend != expected_backend:
            raise SkipCombo(
                f"runner backend is {actual_backend!r}, expected {expected_backend!r}"
            )
        actual_device = rust_timing.get("device", "cpu")
        expected_device = matrix_row["candidate_device"]
        if actual_device != expected_device:
            raise SkipCombo(
                f"runner device is {actual_device!r}, expected {expected_device!r}"
            )
        actual_dtype = rust_timing.get("dtype", "float32")
        expected_dtype = matrix_row["candidate_dtype"]
        if actual_dtype != expected_dtype:
            raise SkipCombo(
                f"runner dtype is {actual_dtype!r}, expected {expected_dtype!r}"
            )
    device = reference_device or args.device
    dtype = reference_dtype or args.dtype
    reference, load_ms = load_reference(family, args.checkpoint, device, dtype)
    ref_output, ref_timing = run_reference(
        reference, args.sequence, mode, args.repeat, args.warmup
    )
    row = {
        "schema": "esm-rs.compare.v1",
        "status": "ok",
        "family": family,
        "mode": mode,
        "checkpoint": str(args.checkpoint),
        "sequence_len": len(args.sequence),
        "rust": {
            "runner": str(runner),
            "backend": rust_timing.get("backend", "candle"),
            "device": rust_timing.get("device", rust_device),
            "dtype": rust_timing.get("dtype", rust_dtype),
            "timing": rust_timing,
            "output_shape": shape_of(rust_output),
        },
        "torch": {
            "device": device,
            "dtype": dtype,
            "load_ms": load_ms,
            **ref_timing,
            "output_shape": list(ref_output.shape),
            "version": torch.__version__,
        },
        "numeric": metrics(torch, rust_output, ref_output),
        "perf_gap": perf_gap(rust_timing, ref_timing),
        "env": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
        },
    }
    if matrix_row is not None:
        row["matrix"] = matrix_row
    return row


def compare_pytorch_mode(
    args: argparse.Namespace, matrix_row: dict[str, Any]
) -> dict[str, Any]:
    torch = require_torch()
    family = matrix_row["family"]
    mode = matrix_row["mode"]
    candidate, candidate_load_ms = load_reference(
        family,
        args.checkpoint,
        matrix_row["candidate_device"],
        matrix_row["candidate_dtype"],
    )
    candidate_output, candidate_timing = run_reference(
        candidate, args.sequence, mode, args.repeat, args.warmup
    )
    reference, reference_load_ms = load_reference(
        family,
        args.checkpoint,
        matrix_row["reference_device"],
        matrix_row["reference_dtype"],
    )
    reference_output, reference_timing = run_reference(
        reference, args.sequence, mode, args.repeat, args.warmup
    )
    return {
        "schema": "esm-rs.compare.v1",
        "status": "ok",
        "family": family,
        "mode": mode,
        "checkpoint": str(args.checkpoint),
        "sequence_len": len(args.sequence),
        "matrix": matrix_row,
        "candidate": {
            "backend": "pytorch",
            "device": matrix_row["candidate_device"],
            "dtype": matrix_row["candidate_dtype"],
            "load_ms": candidate_load_ms,
            **candidate_timing,
            "output_shape": list(candidate_output.shape),
            "version": torch.__version__,
        },
        "reference": {
            "backend": "pytorch",
            "device": matrix_row["reference_device"],
            "dtype": matrix_row["reference_dtype"],
            "load_ms": reference_load_ms,
            **reference_timing,
            "output_shape": list(reference_output.shape),
            "version": torch.__version__,
        },
        "numeric": metrics(torch, candidate_output, reference_output),
        "perf_gap": {
            "latency_ratio_candidate_over_reference": (
                candidate_timing["infer_avg_ms"] / reference_timing["infer_avg_ms"]
            ),
            "throughput_ratio_candidate_over_reference": (
                reference_timing["infer_avg_ms"] / candidate_timing["infer_avg_ms"]
            ),
        },
        "env": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
        },
    }


def skip_result(
    args: argparse.Namespace,
    family: str,
    reason: str,
    *,
    mode: str | None = None,
    matrix_row: dict[str, Any] | None = None,
) -> dict[str, Any]:
    row = {
        "schema": "esm-rs.compare.v1",
        "status": "skip",
        "family": family,
        "checkpoint": str(args.checkpoint) if args.checkpoint else None,
        "device": args.device,
        "dtype": args.dtype,
        "rust_backend": args.rust_backend,
        "rust_device": args.rust_device,
        "rust_dtype": args.rust_dtype,
        "reason": reason,
    }
    if mode is not None:
        row["mode"] = mode
    if matrix_row is not None:
        row["matrix"] = matrix_row
    return row


def run_matrix(args: argparse.Namespace, family: str) -> None:
    for matrix_row in planned_matrix(family):
        if args.mode != "both" and matrix_row["mode"] != args.mode:
            continue
        try:
            if matrix_row["candidate_backend"] == "pytorch":
                row = compare_pytorch_mode(args, matrix_row)
            else:
                row = compare_mode(
                    args,
                    matrix_row["family"],
                    matrix_row["mode"],
                    reference_device=matrix_row["reference_device"],
                    reference_dtype=matrix_row["reference_dtype"],
                    matrix_row=matrix_row,
                )
        except SkipCombo as err:
            row = skip_result(
                args,
                matrix_row["family"],
                str(err),
                mode=matrix_row["mode"],
                matrix_row=matrix_row,
            )
        except Exception as err:
            row = skip_result(
                args,
                matrix_row["family"],
                str(err),
                mode=matrix_row["mode"],
                matrix_row=matrix_row,
            )
        emit(row, args.jsonl_out)


def emit(row: dict[str, Any], jsonl_out: Path | None) -> None:
    line = json.dumps(row, ensure_ascii=False, sort_keys=True)
    print(line)
    if jsonl_out is not None:
        with jsonl_out.open("a") as handle:
            handle.write(line + "\n")


def main() -> int:
    args = parse_args()
    if args.list_models:
        family_filter = None if args.family == "auto" else args.family
        for model in MODEL_PRESETS:
            if family_filter is None or model["family"] == family_filter:
                emit({"schema": "esm-rs.model-preset.v1", **model}, args.jsonl_out)
        return 0

    if args.list_matrix:
        family_filter = None if args.family == "auto" else args.family
        emit(
            {
                "schema": "esm-rs.backend-combos.v1",
                "backends": BACKEND_COMBOS,
            },
            args.jsonl_out,
        )
        for row in planned_matrix(family_filter):
            emit(row, args.jsonl_out)
        return 0

    config = read_config(args.checkpoint)
    family = infer_family(config, args.family)
    if args.matrix:
        run_matrix(args, family)
        return 0

    modes = ["mean-pooled", "per-residue"] if args.mode == "both" else [args.mode]
    try:
        for mode in modes:
            emit(compare_mode(args, family, mode), args.jsonl_out)
    except SkipCombo as err:
        emit(skip_result(args, family, str(err)), args.jsonl_out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
