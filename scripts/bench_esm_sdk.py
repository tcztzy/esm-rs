#!/usr/bin/env python3
"""Benchmark the EvolutionaryScale `esm` Python package on ESMC checkpoints."""

import argparse
import json
import platform
import time
from pathlib import Path
from typing import Any


MODELS = ["esmc_300m", "esmc_600m"]
DEVICES = ["cpu", "cuda", "mps"]
DTYPES = ["auto", "float32", "float16", "bfloat16"]
MODES = ["mean-pooled", "per-residue"]


class SkipCombo(Exception):
    pass


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark the esm SDK ESMC models.")
    parser.add_argument(
        "--model",
        choices=MODELS,
        default="esmc_600m",
        help="ESMC model alias. Default: esmc_600m.",
    )
    parser.add_argument(
        "--device",
        choices=DEVICES,
        default="cuda",
        help="Torch device. Default: cuda.",
    )
    parser.add_argument(
        "--dtype",
        choices=DTYPES,
        default="auto",
        help="Override model dtype after load. Default: auto.",
    )
    parser.add_argument(
        "--sequence",
        default="MKTAYIAKQRQISFVKSHFSRQDILDLWIYHT",
        help="Protein sequence to embed.",
    )
    parser.add_argument(
        "--mode",
        choices=["mean-pooled", "per-residue", "both"],
        default="both",
        help="Embedding shape to benchmark. Default: both.",
    )
    parser.add_argument("--repeat", type=int, default=5, help="Measured repeat count.")
    parser.add_argument("--warmup", type=int, default=1, help="Warmup count.")
    parser.add_argument(
        "--jsonl-out",
        type=Path,
        help="Append machine-readable rows to this JSONL file.",
    )
    return parser.parse_args()


def torch_device(torch: Any, name: str) -> Any:
    if name == "cuda" and not torch.cuda.is_available():
        raise SkipCombo("cuda is not available")
    if name == "mps" and not torch.backends.mps.is_available():
        raise SkipCombo("mps is not available")
    return torch.device(name)


def torch_dtype(torch: Any, name: str) -> Any:
    return {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }[name]


def sync(torch: Any, device: Any) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps" and hasattr(torch, "mps"):
        torch.mps.synchronize()


def trim_residues(sequence: str, embeddings: Any) -> Any:
    if embeddings.ndim == 3:
        embeddings = embeddings[0]
    residue_count = len(sequence)
    if embeddings.shape[0] == residue_count:
        return embeddings
    if embeddings.shape[0] >= residue_count + 2:
        return embeddings[1 : 1 + residue_count]
    raise RuntimeError(
        f"unexpected embedding shape {tuple(embeddings.shape)} for sequence length {residue_count}"
    )


def run_mode(
    *,
    torch: Any,
    model: Any,
    device: Any,
    sequence: str,
    mode: str,
    repeat: int,
    warmup: int,
) -> dict[str, Any]:
    from esm.sdk.api import ESMProtein, LogitsConfig

    cfg = LogitsConfig(sequence=True, return_embeddings=True)

    with torch.inference_mode():
        for _ in range(warmup):
            protein = ESMProtein(sequence=sequence)
            protein_tensor = model.encode(protein)
            outputs = model.logits(protein_tensor, cfg)
            residues = trim_residues(sequence, outputs.embeddings)
            if mode == "mean-pooled":
                output = (
                    residues.mean(dim=0)
                    if residues.shape[0]
                    else residues.new_zeros(residues.shape[-1])
                )
            else:
                output = residues
        sync(torch, device)
        start = time.perf_counter()
        for _ in range(repeat):
            protein = ESMProtein(sequence=sequence)
            protein_tensor = model.encode(protein)
            outputs = model.logits(protein_tensor, cfg)
            residues = trim_residues(sequence, outputs.embeddings)
            if mode == "mean-pooled":
                output = (
                    residues.mean(dim=0)
                    if residues.shape[0]
                    else residues.new_zeros(residues.shape[-1])
                )
            else:
                output = residues
        sync(torch, device)
        infer_total_ms = (time.perf_counter() - start) * 1000.0

    return {
        "mode": mode,
        "infer_total_ms": infer_total_ms,
        "infer_avg_ms": infer_total_ms / repeat,
        "output_shape": list(output.shape),
    }


def emit(row: dict[str, Any], jsonl_out: Path | None) -> None:
    line = json.dumps(row, ensure_ascii=False, sort_keys=True)
    print(line)
    if jsonl_out is not None:
        with jsonl_out.open("a") as handle:
            handle.write(line + "\n")


def main() -> int:
    args = parse_args()
    try:
        import torch
        import esm
        from esm.models.esmc import ESMC
    except ImportError as err:
        raise SystemExit(f"missing dependency: {err}")

    device = torch_device(torch, args.device)
    start = time.perf_counter()
    model = ESMC.from_pretrained(args.model, device=device)
    if args.dtype != "auto":
        model = model.to(dtype=torch_dtype(torch, args.dtype))
    model.eval()
    load_ms = (time.perf_counter() - start) * 1000.0

    modes = MODES if args.mode == "both" else [args.mode]
    for mode in modes:
        timing = run_mode(
            torch=torch,
            model=model,
            device=device,
            sequence=args.sequence,
            mode=mode,
            repeat=args.repeat,
            warmup=args.warmup,
        )
        emit(
            {
                "schema": "esm-rs.esm-sdk-bench.v1",
                "model": args.model,
                "backend": "esm",
                "device": args.device,
                "dtype": str(next(model.parameters()).dtype),
                "requested_dtype": args.dtype,
                "sequence_len": len(args.sequence),
                "repeat": args.repeat,
                "warmup": args.warmup,
                "load_ms": load_ms,
                "package_version": esm.__version__,
                "env": {
                    "python": platform.python_version(),
                    "platform": platform.platform(),
                },
                **timing,
            },
            args.jsonl_out,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
