from __future__ import annotations

import csv
import json
import math
import random
import re
import shlex
import statistics
import subprocess
import sys
from contextlib import nullcontext
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Iterable

import torch


MODEL_CONFIGS: dict[str, dict[str, int]] = {
    "small": {"d_model": 768, "d_ff": 3072, "num_layers": 12, "num_heads": 12},
    "medium": {"d_model": 1024, "d_ff": 4096, "num_layers": 24, "num_heads": 16},
    "large": {"d_model": 1280, "d_ff": 5120, "num_layers": 36, "num_heads": 20},
    "xl": {"d_model": 2560, "d_ff": 10240, "num_layers": 32, "num_heads": 32},
    "10b": {"d_model": 4608, "d_ff": 12288, "num_layers": 50, "num_heads": 36},
}


def utc_timestamp() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def slugify(value: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "-", value.strip()).strip("-.")
    if not slug:
        raise ValueError("run name must contain at least one letter or number")
    return slug


def artifact_name(path: Path | None) -> str | None:
    if path is None:
        return None
    if path.is_absolute():
        return path.name
    return path.as_posix()


def sanitized_command(argv: list[str] | None = None) -> str:
    """Return a reproducible command without leaking absolute local paths."""
    source = list(sys.argv if argv is None else argv)
    sanitized: list[str] = []
    for index, token in enumerate(source):
        path = Path(token)
        if index == 0:
            parts = path.parts
            if "profiling" in parts:
                profiling_index = parts.index("profiling")
                token = Path(*parts[profiling_index:]).as_posix()
            else:
                token = path.name
        elif path.is_absolute():
            token = path.name
        sanitized.append(token)
    return "python " + shlex.join(sanitized)


def git_commit() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
    except (FileNotFoundError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip() or None


def nvidia_driver_version() -> str | None:
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=driver_version",
                "--format=csv,noheader",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
    except (FileNotFoundError, subprocess.CalledProcessError):
        return None
    versions = sorted({line.strip() for line in result.stdout.splitlines() if line.strip()})
    return ",".join(versions) or None


def environment_metadata(device: torch.device) -> dict[str, Any]:
    metadata: dict[str, Any] = {
        "device": str(device),
        "torch_version": torch.__version__,
        "compiled_cuda": torch.version.cuda,
        "git_commit": git_commit(),
    }
    if device.type == "cuda" and torch.cuda.is_available():
        index = device.index if device.index is not None else torch.cuda.current_device()
        metadata.update(
            {
                "gpu_name": torch.cuda.get_device_name(index),
                "driver_version": nvidia_driver_version(),
                "bf16_supported": torch.cuda.is_bf16_supported(),
            }
        )
    else:
        metadata.update({"gpu_name": None, "driver_version": None, "bf16_supported": None})
    return metadata


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def autocast_context(device: torch.device, dtype_name: str):
    if dtype_name == "fp32":
        return nullcontext()
    if dtype_name != "bf16":
        raise ValueError(f"unsupported dtype: {dtype_name}")
    return torch.autocast(device_type=device.type, dtype=torch.bfloat16)


def sample_statistics(values: list[float]) -> dict[str, float]:
    if not values:
        raise ValueError("at least one timing value is required")
    mean = statistics.mean(values)
    sample_std = statistics.stdev(values) if len(values) > 1 else 0.0
    cv = sample_std / mean if not math.isclose(mean, 0.0) else 0.0
    return {"mean_ms": mean, "sample_std_ms": sample_std, "cv": cv}


def append_csv_rows(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    materialized = list(rows)
    if not materialized:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(materialized[0])
    exists = path.exists() and path.stat().st_size > 0
    if exists:
        with path.open(newline="") as file:
            existing_header = next(csv.reader(file), [])
        if existing_header != fieldnames:
            raise ValueError(
                f"CSV schema mismatch for {path}: expected {existing_header}, got {fieldnames}"
            )
    with path.open("a", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        if not exists:
            writer.writeheader()
        writer.writerows(materialized)


def append_json_record(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    if path.exists():
        loaded = json.loads(path.read_text())
        if not isinstance(loaded, list):
            raise ValueError(f"expected a JSON list in {path}")
        records = loaded
    records.append(record)
    path.write_text(json.dumps(records, indent=2, sort_keys=True) + "\n")


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")

