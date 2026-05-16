#!/usr/bin/env python3
"""Run GPU-only ESMC/ESM++ 600M throughput benchmarks."""

from __future__ import annotations

import argparse
import csv
import importlib.metadata as metadata
import json
import math
import os
import platform
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

SCHEMA = "esm-rs.esmc-bench.v1"
NUMERIC_SCHEMA = "esm-rs.esmc-numeric.v1"
MODEL_ID = "Synthyra/ESMplusplus_large"
ESM_MODEL = "esmc_600m"
SCHEMES = ["esm", "esmpp", "project"]
DEVICES = ["cuda", "mps"]
DTYPES = ["float32", "float16", "bfloat16"]
SEQ_LENS = [64, 128, 256, 512, 1024, 2048]
BATCH_SIZES = [1, 2, 4, 8]
AAS = b"ACDEFGHIKLMNPQRSTVWY"


class SkipCombo(Exception):
    pass


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark esm SDK, official ESM++, and esm-rs on GPU."
    )
    parser.add_argument("--checkpoint", type=Path, help="ESM++ snapshot model.safetensors path.")
    parser.add_argument("--device", choices=DEVICES, default=default_device())
    parser.add_argument("--host-label", default=socket.gethostname())
    parser.add_argument("--schemes", nargs="+", choices=SCHEMES, default=SCHEMES)
    parser.add_argument("--dtypes", nargs="+", choices=DTYPES, default=DTYPES)
    parser.add_argument("--seq-lens", nargs="+", type=int, default=SEQ_LENS)
    parser.add_argument("--batch-sizes", nargs="+", type=int, default=BATCH_SIZES)
    parser.add_argument("--warmup-batches", type=int, default=10)
    parser.add_argument("--timed-batches", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--rust-runner",
        type=Path,
        default=Path("target/release/esmpp-bench"),
        help="Path to Rust esmpp-bench binary.",
    )
    parser.add_argument(
        "--rust-embedder",
        type=Path,
        default=Path("target/release/esmpp-embed"),
        help="Path to Rust esmpp-embed binary for numeric sanity.",
    )
    parser.add_argument("--jsonl-out", type=Path, help="Append benchmark rows here.")
    parser.add_argument("--csv-out", type=Path, help="Write CSV summary after run.")
    parser.add_argument("--summary-out", type=Path, help="Write Markdown summary after run.")
    parser.add_argument("--numeric-sanity-out", type=Path, help="Write seq_len=64 batch=2 numeric sanity rows.")
    parser.add_argument(
        "--preflight",
        action="store_true",
        help="Run seq_len=64, batch=1, warmup=1, timed=1.",
    )
    parser.add_argument(
        "--summarize",
        nargs="+",
        type=Path,
        help="Summarize existing JSONL files and exit.",
    )
    return parser.parse_args()


def default_device() -> str:
    return "mps" if sys.platform == "darwin" else "cuda"


def torch_dtype(torch: Any, name: str) -> Any:
    return {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }[name]


def require_torch_device(torch: Any, name: str) -> Any:
    if name == "cuda":
        if not torch.cuda.is_available():
            raise SkipCombo("cuda is not available")
        return torch.device("cuda")
    if name == "mps":
        if not torch.backends.mps.is_available():
            raise SkipCombo("mps is not available")
        return torch.device("mps")
    raise SkipCombo(f"unsupported GPU device {name}")


def sync_torch(torch: Any, device: Any) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps" and hasattr(torch, "mps"):
        torch.mps.synchronize()


def reset_peak_memory(torch: Any, device: Any) -> None:
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def peak_memory(torch: Any, device: Any) -> int | None:
    if device.type == "cuda":
        return int(torch.cuda.max_memory_allocated(device))
    if device.type == "mps" and hasattr(torch, "mps"):
        current = getattr(torch.mps, "current_allocated_memory", None)
        if current is not None:
            return int(current())
    return None


def patch_torch_dynamo_recompile_limit() -> None:
    try:
        import torch._dynamo.config as dynamo_config

        if hasattr(dynamo_config, "recompile_limit"):
            return
        from torch.utils._config_module import Config, _ConfigEntry

        dynamo_config._config.setdefault(
            "recompile_limit", _ConfigEntry(Config(16, value_type=int))
        )
    except Exception:
        return


def to_f32_list(torch: Any, tensor: Any) -> list[list[float]]:
    tensor = tensor.float()
    if not torch.isfinite(tensor).all().item():
        raise RuntimeError("output contains NaN or Inf")
    if int(tensor.shape[-1]) != 1152:
        raise RuntimeError(f"unexpected hidden_dim {int(tensor.shape[-1])}; expected 1152")
    return tensor.cpu().tolist()


def package_version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def git_rev() -> str | None:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            text=True,
            capture_output=True,
            check=False,
        )
    except FileNotFoundError:
        return None
    return proc.stdout.strip() or None if proc.returncode == 0 else None


def find_checkpoint() -> Path:
    hub = Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface")) / "hub"
    root = hub / "models--Synthyra--ESMplusplus_large" / "snapshots"
    candidates = sorted(root.glob("*/model.safetensors"))
    if not candidates:
        raise FileNotFoundError(f"cannot find {MODEL_ID} model.safetensors under {root}")
    return candidates[-1]


def model_rev(checkpoint: Path) -> str | None:
    try:
        return checkpoint.parent.name
    except Exception:
        return None


def generate_sequences(batch_size: int, seq_len: int, seed: int) -> list[str]:
    state = seed & ((1 << 64) - 1)
    sequences = []
    for _ in range(batch_size):
        chars = []
        for _ in range(seq_len):
            state = (state * 6_364_136_223_846_793_005 + 1) & ((1 << 64) - 1)
            chars.append(chr(AAS[state % len(AAS)]))
        sequences.append("".join(chars))
    return sequences


def env_row(args: argparse.Namespace, checkpoint: Path | None) -> dict[str, Any]:
    return {
        "host": args.host_label,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "git_rev": git_rev(),
        "command": sys.argv,
        "model_rev": model_rev(checkpoint) if checkpoint else None,
        "versions": {
            "torch": package_version("torch"),
            "transformers": package_version("transformers"),
            "esm": package_version("esm"),
            "safetensors": package_version("safetensors"),
        },
    }


def base_row(
    args: argparse.Namespace,
    scheme: str,
    dtype: str,
    seq_len: int,
    batch_size: int,
    checkpoint: Path | None,
) -> dict[str, Any]:
    return {
        "schema": SCHEMA,
        "status": "ok",
        "scheme": scheme,
        "model": ESM_MODEL if scheme == "esm" else MODEL_ID,
        "checkpoint": str(checkpoint) if checkpoint else None,
        "device": args.device,
        "dtype": dtype,
        "actual_dtype": None,
        "seq_len": seq_len,
        "batch_size": batch_size,
        "warmup_batches": args.warmup_batches,
        "timed_batches": args.timed_batches,
        "seed": args.seed,
        "env": env_row(args, checkpoint),
    }


def finalize_timing(
    row: dict[str, Any],
    *,
    load_ms: float,
    warmup_ms: float,
    timed_ms: float,
    hidden_dim: int,
    output_shape: list[int],
    peak_memory_bytes: int | None,
) -> dict[str, Any]:
    timed_batches = float(row["timed_batches"])
    batch_size = float(row["batch_size"])
    seq_len = int(row["seq_len"])
    elapsed_sec = timed_ms / 1_000.0
    row.update(
        {
            "load_ms": load_ms,
            "warmup_ms": warmup_ms,
            "timed_ms": timed_ms,
            "ms_per_batch": timed_ms / timed_batches,
            "ms_per_sequence": timed_ms / (timed_batches * batch_size),
            "tokens_per_sec_model": ((seq_len + 2) * batch_size * timed_batches)
            / elapsed_sec,
            "tokens_per_sec_residue": (seq_len * batch_size * timed_batches)
            / elapsed_sec,
            "output_shape": output_shape,
            "hidden_dim": hidden_dim,
            "finite": True,
            "peak_memory_bytes": peak_memory_bytes,
        }
    )
    return row


def actual_model_dtype(model: Any) -> str:
    return str(next(model.parameters()).dtype).removeprefix("torch.")


def require_requested_dtype(row: dict[str, Any]) -> None:
    if row["actual_dtype"] != row["dtype"]:
        raise RuntimeError(f"actual dtype {row['actual_dtype']} != requested {row['dtype']}")


def run_esm_sdk(
    args: argparse.Namespace, dtype_name: str, seq_len: int, batch_size: int
) -> dict[str, Any]:
    import torch
    from esm.models.esmc import ESMC

    device = require_torch_device(torch, args.device)
    dtype = torch_dtype(torch, dtype_name)
    row = base_row(args, "esm", dtype_name, seq_len, batch_size, None)
    sequences = generate_sequences(batch_size, seq_len, args.seed)

    start = time.perf_counter()
    model = ESMC.from_pretrained(ESM_MODEL, device=device).to(dtype=dtype).eval()
    row["actual_dtype"] = actual_model_dtype(model)
    require_requested_dtype(row)
    sync_torch(torch, device)
    load_ms = (time.perf_counter() - start) * 1_000.0
    sequence_tokens = model._tokenize(sequences)
    sync_torch(torch, device)

    def run_one() -> Any:
        output = model.forward(sequence_tokens=sequence_tokens).embeddings
        assert output is not None
        return output[:, 1 : seq_len + 1, :].mean(dim=1)

    reset_peak_memory(torch, device)
    with torch.inference_mode():
        start = time.perf_counter()
        last = None
        for _ in range(args.warmup_batches):
            last = run_one()
        if last is None:
            last = run_one()
        sync_torch(torch, device)
        warmup_ms = (time.perf_counter() - start) * 1_000.0

        last_f32 = last.float()
        if not torch.isfinite(last_f32).all().item():
            raise RuntimeError("esm output contains NaN or Inf")
        hidden_dim = int(last_f32.shape[-1])
        output_shape = list(last_f32.shape)

        start = time.perf_counter()
        for _ in range(args.timed_batches):
            last = run_one()
        sync_torch(torch, device)
        timed_ms = (time.perf_counter() - start) * 1_000.0
    return finalize_timing(
        row,
        load_ms=load_ms,
        warmup_ms=warmup_ms,
        timed_ms=timed_ms,
        hidden_dim=hidden_dim,
        output_shape=output_shape,
        peak_memory_bytes=peak_memory(torch, device),
    )


def embedding_esm_sdk(
    args: argparse.Namespace, dtype_name: str, seq_len: int, batch_size: int
) -> list[list[float]]:
    import torch
    from esm.models.esmc import ESMC

    device = require_torch_device(torch, args.device)
    dtype = torch_dtype(torch, dtype_name)
    sequences = generate_sequences(batch_size, seq_len, args.seed)
    model = ESMC.from_pretrained(ESM_MODEL, device=device).to(dtype=dtype).eval()
    sequence_tokens = model._tokenize(sequences)
    sync_torch(torch, device)
    with torch.inference_mode():
        output = model.forward(sequence_tokens=sequence_tokens).embeddings
        assert output is not None
        pooled = output[:, 1 : seq_len + 1, :].mean(dim=1)
        sync_torch(torch, device)
    return to_f32_list(torch, pooled)


def load_esmpp_model(checkpoint: Path, dtype: Any, device: Any) -> tuple[Any, Any]:
    patch_torch_dynamo_recompile_limit()
    from transformers import AutoConfig, AutoModelForMaskedLM

    snapshot = checkpoint.parent
    config = AutoConfig.from_pretrained(
        str(snapshot), trust_remote_code=True, local_files_only=True
    )
    config.attn_backend = "sdpa"
    kwargs = {
        "config": config,
        "trust_remote_code": True,
        "local_files_only": True,
    }
    model = AutoModelForMaskedLM.from_pretrained(str(snapshot), torch_dtype=dtype, **kwargs)
    model = model.to(device=device, dtype=dtype).eval()
    return model, model.tokenizer


def run_esmpp(
    args: argparse.Namespace,
    checkpoint: Path,
    dtype_name: str,
    seq_len: int,
    batch_size: int,
) -> dict[str, Any]:
    import torch

    device = require_torch_device(torch, args.device)
    dtype = torch_dtype(torch, dtype_name)
    row = base_row(args, "esmpp", dtype_name, seq_len, batch_size, checkpoint)
    sequences = generate_sequences(batch_size, seq_len, args.seed)

    start = time.perf_counter()
    model, tokenizer = load_esmpp_model(checkpoint, dtype, device)
    row["actual_dtype"] = actual_model_dtype(model)
    require_requested_dtype(row)
    sync_torch(torch, device)
    load_ms = (time.perf_counter() - start) * 1_000.0
    tokenized = tokenizer(sequences, padding=True, return_tensors="pt")
    tokenized = {key: value.to(device) for key, value in tokenized.items()}
    sync_torch(torch, device)

    def run_one() -> Any:
        output = model(**tokenized).last_hidden_state
        return output[:, 1 : seq_len + 1, :].mean(dim=1)

    reset_peak_memory(torch, device)
    with torch.inference_mode():
        start = time.perf_counter()
        last = None
        for _ in range(args.warmup_batches):
            last = run_one()
        if last is None:
            last = run_one()
        sync_torch(torch, device)
        warmup_ms = (time.perf_counter() - start) * 1_000.0

        last_f32 = last.float()
        if not torch.isfinite(last_f32).all().item():
            raise RuntimeError("esm++ output contains NaN or Inf")
        hidden_dim = int(last_f32.shape[-1])
        output_shape = list(last_f32.shape)

        start = time.perf_counter()
        for _ in range(args.timed_batches):
            last = run_one()
        sync_torch(torch, device)
        timed_ms = (time.perf_counter() - start) * 1_000.0
    return finalize_timing(
        row,
        load_ms=load_ms,
        warmup_ms=warmup_ms,
        timed_ms=timed_ms,
        hidden_dim=hidden_dim,
        output_shape=output_shape,
        peak_memory_bytes=peak_memory(torch, device),
    )


def embedding_esmpp(
    args: argparse.Namespace,
    checkpoint: Path,
    dtype_name: str,
    seq_len: int,
    batch_size: int,
) -> list[list[float]]:
    import torch

    device = require_torch_device(torch, args.device)
    dtype = torch_dtype(torch, dtype_name)
    sequences = generate_sequences(batch_size, seq_len, args.seed)
    model, tokenizer = load_esmpp_model(checkpoint, dtype, device)
    tokenized = tokenizer(sequences, padding=True, return_tensors="pt")
    tokenized = {key: value.to(device) for key, value in tokenized.items()}
    sync_torch(torch, device)
    with torch.inference_mode():
        output = model(**tokenized).last_hidden_state
        pooled = output[:, 1 : seq_len + 1, :].mean(dim=1)
        sync_torch(torch, device)
    return to_f32_list(torch, pooled)


def run_project(
    args: argparse.Namespace,
    checkpoint: Path,
    dtype_name: str,
    seq_len: int,
    batch_size: int,
) -> dict[str, Any]:
    if not args.rust_runner.exists():
        raise SkipCombo(f"Rust runner not found: {args.rust_runner}")
    cmd = [
        str(args.rust_runner),
        str(checkpoint),
        "--device",
        args.device,
        "--dtype",
        dtype_name,
        "--seq-len",
        str(seq_len),
        "--batch-size",
        str(batch_size),
        "--warmup-batches",
        str(args.warmup_batches),
        "--timed-batches",
        str(args.timed_batches),
        "--seed",
        str(args.seed),
    ]
    proc = subprocess.run(cmd, text=True, capture_output=True, check=False)
    if proc.returncode != 0:
        reason = proc.stderr.strip() or proc.stdout.strip() or f"exit {proc.returncode}"
        raise RuntimeError(reason)
    row = json.loads(proc.stdout)
    row["env"] = {**env_row(args, checkpoint), **row.get("env", {})}
    return row


def embedding_project(
    args: argparse.Namespace,
    checkpoint: Path,
    dtype_name: str,
    seq_len: int,
    batch_size: int,
) -> list[list[float]]:
    if not args.rust_embedder.exists():
        raise SkipCombo(f"Rust embedder not found: {args.rust_embedder}")
    sequences = generate_sequences(batch_size, seq_len, args.seed)
    cmd = [
        str(args.rust_embedder),
        str(checkpoint),
        *sequences,
        "--mean-pooled",
        "--backend",
        "candle",
        "--device",
        args.device,
        "--dtype",
        dtype_name,
    ]
    proc = subprocess.run(cmd, text=True, capture_output=True, check=False)
    if proc.returncode != 0:
        reason = proc.stderr.strip() or proc.stdout.strip() or f"exit {proc.returncode}"
        raise RuntimeError(reason)
    try:
        values = json.loads(proc.stdout)
    except json.JSONDecodeError as err:
        stdout = proc.stdout.strip()
        stderr = proc.stderr.strip()
        raise RuntimeError(f"{err}; stdout={stdout!r}; stderr={stderr!r}") from err
    if batch_size == 1 and values and isinstance(values[0], float):
        values = [values]
    if len(values) != batch_size:
        raise RuntimeError(f"project returned batch {len(values)}, expected {batch_size}")
    hidden_dims = {len(row) for row in values}
    if hidden_dims != {1152}:
        raise RuntimeError(f"project hidden dims {sorted(hidden_dims)}, expected [1152]")
    if any(not math.isfinite(value) for row in values for value in row):
        raise RuntimeError("project output contains NaN or Inf")
    return values


def classify_error(err: Exception) -> tuple[str, str]:
    reason = str(err)
    lowered = reason.lower()
    if isinstance(err, SkipCombo):
        return "skip", reason
    if any(
        marker in lowered
        for marker in [
            "not available",
            "unsupported",
            "not implemented",
            "not found",
            "no kernel",
            "named symbol not found",
            "got dtype bf16",
            "flash-attn is only supported",
        ]
    ):
        return "skip", reason
    return "fail", reason


def error_row(
    args: argparse.Namespace,
    scheme: str,
    dtype: str,
    seq_len: int,
    batch_size: int,
    checkpoint: Path | None,
    err: Exception,
) -> dict[str, Any]:
    status, reason = classify_error(err)
    row = base_row(args, scheme, dtype, seq_len, batch_size, checkpoint)
    row.update({"status": status, "reason": reason})
    return row


def flatten(values: list[list[float]]) -> list[float]:
    return [value for row in values for value in row]


def compare_vectors(left: list[list[float]], right: list[list[float]]) -> dict[str, float]:
    a = flatten(left)
    b = flatten(right)
    if len(a) != len(b):
        raise RuntimeError(f"shape mismatch: {len(a)} vs {len(b)} flattened values")
    diffs = [abs(x - y) for x, y in zip(a, b)]
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    cosine = dot / (norm_a * norm_b) if norm_a and norm_b else math.nan
    return {
        "max_abs_diff": max(diffs) if diffs else 0.0,
        "mean_abs_diff": sum(diffs) / len(diffs) if diffs else 0.0,
        "cosine_similarity": cosine,
    }


def numeric_embedding(
    args: argparse.Namespace,
    scheme: str,
    checkpoint: Path,
    dtype: str,
    seq_len: int,
    batch_size: int,
) -> list[list[float]]:
    if scheme == "esm":
        return embedding_esm_sdk(args, dtype, seq_len, batch_size)
    if scheme == "esmpp":
        return embedding_esmpp(args, checkpoint, dtype, seq_len, batch_size)
    if scheme == "project":
        return embedding_project(args, checkpoint, dtype, seq_len, batch_size)
    raise SkipCombo(f"unknown scheme {scheme}")


def emit_numeric(row: dict[str, Any], path: Path) -> None:
    line = json.dumps(row, ensure_ascii=False, sort_keys=True)
    print(line, flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        handle.write(line + "\n")


def run_numeric_sanity(args: argparse.Namespace, checkpoint: Path, path: Path) -> None:
    seq_len = 64
    batch_size = 2
    for dtype in args.dtypes:
        embeddings: dict[str, list[list[float]]] = {}
        errors: dict[str, tuple[str, str]] = {}
        for scheme in args.schemes:
            try:
                embeddings[scheme] = numeric_embedding(
                    args, scheme, checkpoint, dtype, seq_len, batch_size
                )
            except Exception as err:
                errors[scheme] = classify_error(err)
        for left_idx, left in enumerate(args.schemes):
            for right in args.schemes[left_idx + 1 :]:
                row: dict[str, Any] = {
                    "schema": NUMERIC_SCHEMA,
                    "status": "ok",
                    "scheme_a": left,
                    "scheme_b": right,
                    "device": args.device,
                    "dtype": dtype,
                    "seq_len": seq_len,
                    "batch_size": batch_size,
                    "seed": args.seed,
                    "env": env_row(args, checkpoint),
                }
                if left in errors or right in errors:
                    status_a, reason_a = errors.get(left, ("ok", ""))
                    status_b, reason_b = errors.get(right, ("ok", ""))
                    row.update(
                        {
                            "status": "fail" if "fail" in {status_a, status_b} else "skip",
                            "reason": f"{left}: {reason_a}; {right}: {reason_b}",
                        }
                    )
                else:
                    row.update(compare_vectors(embeddings[left], embeddings[right]))
                emit_numeric(row, path)


def emit(row: dict[str, Any], path: Path | None) -> None:
    line = json.dumps(row, ensure_ascii=False, sort_keys=True)
    print(line, flush=True)
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a") as handle:
            handle.write(line + "\n")


def read_jsonl(paths: list[Path]) -> list[dict[str, Any]]:
    rows = []
    for path in paths:
        if not path.exists():
            continue
        with path.open() as handle:
            for line in handle:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
    return rows


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "status",
        "scheme",
        "host",
        "device",
        "dtype",
        "actual_dtype",
        "seq_len",
        "batch_size",
        "tokens_per_sec_residue",
        "tokens_per_sec_model",
        "ms_per_batch",
        "ms_per_sequence",
        "load_ms",
        "warmup_ms",
        "timed_ms",
        "peak_memory_bytes",
        "reason",
    ]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            env = row.get("env") or {}
            writer.writerow(
                {
                    **{field: row.get(field) for field in fields},
                    "host": env.get("host"),
                    "reason": row.get("reason"),
                }
            )


def markdown_table(rows: list[list[Any]]) -> str:
    if not rows:
        return ""
    widths = [max(len(str(row[idx])) for row in rows) for idx in range(len(rows[0]))]
    lines = []
    for idx, row in enumerate(rows):
        line = "| " + " | ".join(str(cell).ljust(widths[col]) for col, cell in enumerate(row)) + " |"
        lines.append(line)
        if idx == 0:
            lines.append("| " + " | ".join("-" * width for width in widths) + " |")
    return "\n".join(lines)


def write_summary(rows: list[dict[str, Any]], path: Path) -> None:
    ok = [row for row in rows if row.get("status") == "ok"]
    skips = [row for row in rows if row.get("status") == "skip"]
    fails = [row for row in rows if row.get("status") == "fail"]
    fastest: dict[tuple[Any, ...], dict[str, Any]] = {}
    for row in ok:
        env = row.get("env") or {}
        key = (
            env.get("host"),
            row.get("device"),
            row.get("dtype"),
            row.get("seq_len"),
            row.get("batch_size"),
        )
        if key not in fastest or row.get("tokens_per_sec_residue", 0) > fastest[key].get(
            "tokens_per_sec_residue", 0
        ):
            fastest[key] = row
    fastest_rows = [["host", "device", "dtype", "seq", "batch", "scheme", "residue tok/s"]]
    for key, row in sorted(fastest.items(), key=lambda item: tuple(str(x) for x in item[0])):
        host, device, dtype, seq_len, batch_size = key
        fastest_rows.append(
            [
                host,
                device,
                dtype,
                seq_len,
                batch_size,
                row.get("scheme"),
                f"{row.get('tokens_per_sec_residue', 0):.2f}",
            ]
        )
    status_rows = [["status", "count"], ["ok", len(ok)], ["skip", len(skips)], ["fail", len(fails)]]
    fail_rows = [["status", "scheme", "device", "dtype", "seq", "batch", "reason"]]
    for row in (skips + fails)[:50]:
        fail_rows.append(
            [
                row.get("status"),
                row.get("scheme"),
                row.get("device"),
                row.get("dtype"),
                row.get("seq_len"),
                row.get("batch_size"),
                str(row.get("reason", ""))[:160],
            ]
        )
    text = "\n\n".join(
        [
            "# ESMC/ESM++ 600M Benchmark Summary",
            "## Status",
            markdown_table(status_rows),
            "## Fastest By Shape",
            markdown_table(fastest_rows),
            "## Skip/Fail Sample",
            markdown_table(fail_rows),
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text + "\n")


def summarize(paths: list[Path], csv_out: Path | None, summary_out: Path | None) -> None:
    rows = read_jsonl(paths)
    if csv_out is not None:
        write_csv(rows, csv_out)
    if summary_out is not None:
        write_summary(rows, summary_out)


def run_matrix(args: argparse.Namespace) -> list[dict[str, Any]]:
    checkpoint = args.checkpoint or find_checkpoint()
    seq_lens = [64] if args.preflight else args.seq_lens
    batch_sizes = [1] if args.preflight else args.batch_sizes
    if args.preflight:
        args.warmup_batches = 1
        args.timed_batches = 1

    rows = []
    for scheme in args.schemes:
        for dtype in args.dtypes:
            for seq_len in seq_lens:
                for batch_size in batch_sizes:
                    try:
                        if scheme == "esm":
                            row = run_esm_sdk(args, dtype, seq_len, batch_size)
                        elif scheme == "esmpp":
                            row = run_esmpp(args, checkpoint, dtype, seq_len, batch_size)
                        elif scheme == "project":
                            row = run_project(args, checkpoint, dtype, seq_len, batch_size)
                        else:
                            raise SkipCombo(f"unknown scheme {scheme}")
                    except Exception as err:
                        row = error_row(args, scheme, dtype, seq_len, batch_size, checkpoint, err)
                    rows.append(row)
                    emit(row, args.jsonl_out)
    return rows


def main() -> int:
    args = parse_args()
    if args.summarize:
        summarize(args.summarize, args.csv_out, args.summary_out)
        return 0
    checkpoint = args.checkpoint or find_checkpoint()
    rows = run_matrix(args)
    if args.numeric_sanity_out is not None:
        run_numeric_sanity(args, checkpoint, args.numeric_sanity_out)
    if args.csv_out is not None:
        write_csv(rows, args.csv_out)
    if args.summary_out is not None:
        write_summary(rows, args.summary_out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
