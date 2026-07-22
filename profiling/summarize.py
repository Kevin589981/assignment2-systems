#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from profiling.io_utils import append_csv_rows, artifact_name


PHASE_NAMES = {
    "profile/warmup",
    "profile/measure",
    "forward",
    "loss",
    "backward",
    "optimizer",
    "attention/scores",
    "attention/softmax",
    "attention/value",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize A2-P profiler artifacts")
    subparsers = parser.add_subparsers(dest="command", required=True)

    trace = subparsers.add_parser("trace", help="summarize one Chrome trace")
    trace.add_argument("--trace", type=Path, required=True)
    trace.add_argument("--metadata", type=Path, required=True)
    trace.add_argument("--run-id", required=True)
    trace.add_argument("--output", type=Path, required=True)
    trace.add_argument("--top-ops", type=int, default=25)
    trace.add_argument("--top-kernels", type=int, default=25)

    validate = subparsers.add_parser(
        "validate-profile-matrix", help="validate the required 2 x 3 trace matrix"
    )
    validate.add_argument("--metadata", type=Path, required=True)
    return parser.parse_args()


def load_metadata_record(path: Path, run_id: str) -> dict[str, Any]:
    records = json.loads(path.read_text())
    if not isinstance(records, list):
        raise ValueError(f"expected a JSON list in {path}")
    matches = [record for record in records if record.get("run_id") == run_id]
    if len(matches) != 1:
        raise ValueError(f"expected exactly one metadata record for {run_id}, found {len(matches)}")
    return matches[0]


def trace_events(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text())
    if isinstance(payload, dict):
        events = payload.get("traceEvents", [])
    elif isinstance(payload, list):
        events = payload
    else:
        raise ValueError(f"unsupported trace format in {path}")
    return [event for event in events if isinstance(event, dict)]


def event_kind(event: dict[str, Any]) -> str | None:
    category = str(event.get("cat", "")).lower()
    name = str(event.get("name", ""))
    if name in PHASE_NAMES or "user_annotation" in category:
        return "phase_range"
    if "kernel" in category:
        return "cuda_kernel"
    if "cpu_op" in category:
        return "cpu_op"
    return None


def aggregate_events(events: list[dict[str, Any]]) -> dict[str, dict[str, dict[str, float]]]:
    aggregated: dict[str, dict[str, dict[str, float]]] = defaultdict(
        lambda: defaultdict(lambda: {"calls": 0.0, "duration_us": 0.0})
    )
    for event in events:
        if event.get("ph") != "X":
            continue
        kind = event_kind(event)
        if kind is None:
            continue
        name = str(event.get("name", "<unnamed>"))
        try:
            duration = float(event.get("dur", 0.0))
        except (TypeError, ValueError):
            duration = 0.0
        aggregated[kind][name]["calls"] += 1
        aggregated[kind][name]["duration_us"] += duration
    return aggregated


def select_rows(
    aggregated: dict[str, dict[str, dict[str, float]]],
    *,
    top_ops: int,
    top_kernels: int,
) -> list[tuple[str, str, dict[str, float]]]:
    selected: list[tuple[str, str, dict[str, float]]] = []
    for name, values in sorted(aggregated.get("phase_range", {}).items()):
        if name in PHASE_NAMES:
            selected.append(("phase_range", name, values))
    for kind, limit in (("cpu_op", top_ops), ("cuda_kernel", top_kernels)):
        ranked = sorted(
            aggregated.get(kind, {}).items(),
            key=lambda item: item[1]["duration_us"],
            reverse=True,
        )[:limit]
        selected.extend((kind, name, values) for name, values in ranked)
    return selected


def summarize_trace(args: argparse.Namespace) -> int:
    metadata = load_metadata_record(args.metadata, args.run_id)
    config = metadata["configuration"]
    aggregated = aggregate_events(trace_events(args.trace))
    selected = select_rows(
        aggregated, top_ops=args.top_ops, top_kernels=args.top_kernels
    )
    if not selected:
        raise ValueError(f"no CPU ops, CUDA kernels, or phase ranges found in {args.trace}")

    rows: list[dict[str, Any]] = []
    for record_type, name, values in selected:
        duration = values["duration_us"]
        rows.append(
            {
                "run_id": args.run_id,
                "model_size": config["model_size"],
                "context_length": config["context_length"],
                "batch_size": config["batch_size"],
                "mode": config["mode"],
                "dtype": config["dtype"],
                "tool": metadata["profiler"],
                "record_type": record_type,
                "name": name,
                "calls": int(values["calls"]),
                "cpu_total_us": duration if record_type != "cuda_kernel" else 0.0,
                "cuda_total_us": duration if record_type == "cuda_kernel" else 0.0,
                "trace_file": artifact_name(args.trace),
                "command": metadata["command"],
            }
        )
    append_csv_rows(args.output, rows)
    print(f"appended {len(rows)} rows for {args.run_id} to {args.output}")
    return 0


def is_power_of_two(value: int) -> bool:
    return value > 0 and value & (value - 1) == 0


def validate_profile_matrix(path: Path) -> int:
    records = json.loads(path.read_text())
    if not isinstance(records, list):
        raise ValueError(f"expected a JSON list in {path}")
    successful = [record for record in records if record.get("status") == "success"]
    if len(successful) != 6:
        raise ValueError(f"expected 6 successful profile runs, found {len(successful)}")

    configurations = [record["configuration"] for record in successful]
    models = {config["model_size"] for config in configurations}
    contexts = {int(config["context_length"]) for config in configurations}
    if len(models) != 2:
        raise ValueError(f"expected 2 model sizes, found {sorted(models)}")
    if len(contexts) != 3:
        raise ValueError(f"expected 3 context lengths, found {sorted(contexts)}")
    if any(context <= 128 or not is_power_of_two(context) for context in contexts):
        raise ValueError("all context lengths must be powers of two greater than 128")
    expected = {(model, context) for model in models for context in contexts}
    actual = {
        (config["model_size"], int(config["context_length"]))
        for config in configurations
    }
    if actual != expected:
        raise ValueError(f"profile matrix is incomplete: expected {expected}, found {actual}")
    for record, config in zip(successful, configurations, strict=True):
        if record.get("profiler") != "torch":
            raise ValueError("all six runs must use torch.profiler")
        if config["mode"] != "train_step" or int(config["steps"]) != 1:
            raise ValueError("all six runs must capture exactly one train_step")
        if int(config["warmup"]) < 1:
            raise ValueError("each profile run must include at least one warm-up step")
    print(
        "valid profile matrix: "
        f"models={sorted(models)} contexts={sorted(contexts)} runs={len(successful)}"
    )
    return 0


def main() -> int:
    args = parse_args()
    if args.command == "trace":
        return summarize_trace(args)
    if args.command == "validate-profile-matrix":
        return validate_profile_matrix(args.metadata)
    raise AssertionError(f"unexpected command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())

