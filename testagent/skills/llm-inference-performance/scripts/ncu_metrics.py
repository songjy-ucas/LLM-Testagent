#!/usr/bin/env python3
"""NCU export and aggregation helpers used by the strict profiler.

These helpers were extracted from Week 2's first decode profiler. The legacy
target-selection workflow is intentionally not included because it did not
guarantee that the captured forward used the requested active batch size.
"""

from __future__ import annotations

import csv
import json
import os
import subprocess
from pathlib import Path
from typing import Any


NCU = Path(os.environ.get("NCU_BIN", "/usr/local/cuda-12.4/bin/ncu"))
SECTIONS = (
    "SpeedOfLight",
    "MemoryWorkloadAnalysis",
    "ComputeWorkloadAnalysis",
    "Occupancy",
)
METRICS = (
    "gpu__time_duration.sum,"
    "dram__bytes_read.sum,dram__bytes_write.sum,"
    "lts__t_bytes.sum,"
    "dram__throughput.avg.pct_of_peak_sustained_elapsed,"
    "sm__throughput.avg.pct_of_peak_sustained_elapsed,"
    "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed,"
    "smsp__inst_executed_pipe_tensor.sum"
)


def scheduler_execution_fields(
    metadata: dict[str, Any],
    *,
    phase: str,
    logical_batch_size: int,
    context_len: int,
) -> dict[str, Any]:
    """Describe logical-batch execution across scheduler forwards.

    List-valued fields are serialized as compact JSON so they remain
    machine-readable when copied into CSV summaries.
    """

    prefill = metadata.get("prefill_validation") or {}
    snapshots = metadata.get("target_forwards") or []
    if not snapshots and metadata.get("target_forward"):
        snapshots = [metadata["target_forward"]]

    actual_batch_sizes = [
        int(value)
        for value in (
            prefill.get("chunk_actual_batch_sizes")
            if phase == "prefill"
            else []
        ) or []
    ]
    actual_tokens = [
        int(value)
        for value in (
            prefill.get("chunk_actual_tokens")
            if phase == "prefill"
            else []
        ) or []
    ]
    if not actual_batch_sizes:
        actual_batch_sizes = [
            int(snapshot["actual_batch_size"])
            for snapshot in snapshots
            if snapshot.get("actual_batch_size") is not None
        ]
    if not actual_tokens:
        actual_tokens = [
            int(snapshot["num_actual_tokens"])
            for snapshot in snapshots
            if snapshot.get("num_actual_tokens") is not None
        ]

    forward_count = int(
        (
            prefill.get("forward_count")
            if phase == "prefill"
            else None
        )
        or len(snapshots)
        or len(actual_tokens)
        or len(actual_batch_sizes)
    )
    scheduler_split = forward_count > 1
    logical_token_count = (
        logical_batch_size * context_len
        if phase == "prefill"
        else logical_batch_size
    )
    effective_token_budget = int(metadata.get("max_num_batched_tokens") or 0)
    if (
        scheduler_split
        and phase == "prefill"
        and effective_token_budget
        and logical_token_count > effective_token_budget
    ):
        split_reason = "logical_prefill_tokens_exceed_max_num_batched_tokens"
    elif scheduler_split:
        split_reason = "scheduler_emitted_multiple_forwards"
    else:
        split_reason = "not_split"

    return {
        "execution_metadata_available": bool(metadata),
        "logical_batch_size": logical_batch_size,
        "logical_token_count": logical_token_count,
        "effective_max_num_batched_tokens": effective_token_budget,
        "profiled_forward_count": forward_count,
        "scheduler_split": scheduler_split,
        "scheduler_split_reason": split_reason,
        "actual_batch_sizes_per_forward": json.dumps(
            actual_batch_sizes, separators=(",", ":")
        ),
        "actual_tokens_per_forward": json.dumps(
            actual_tokens, separators=(",", ":")
        ),
        "actual_batch_size_min_per_forward": (
            min(actual_batch_sizes) if actual_batch_sizes else 0
        ),
        "actual_batch_size_max_per_forward": (
            max(actual_batch_sizes) if actual_batch_sizes else 0
        ),
        "total_actual_tokens": (
            int(prefill.get("total_actual_tokens"))
            if phase == "prefill" and prefill.get("total_actual_tokens") is not None
            else sum(actual_tokens)
        ),
        "metrics_aggregation_scope": (
            "across_scheduler_forwards"
            if scheduler_split
            else "single_scheduler_forward"
        ),
    }


def parse_number(value: str) -> float:
    text = value.strip().replace(",", "")
    return float(text) if text and text not in {"N/A", "n/a"} else 0.0


def optional_number(value: str | None) -> float | None:
    """Parse an NCU value without turning missing metrics into a real zero."""

    if value is None:
        return None
    text = value.strip().replace(",", "")
    if not text or text.lower() in {"n/a", "nan"}:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def classify_moe_kernel(name: str) -> str:
    """Best-effort MoE kernel role classifier for fused/custom kernels."""
    lowered = name.lower()
    if any(token in lowered for token in ("topk", "routing", "router", "gating", "softmax")):
        return "router"
    if any(token in lowered for token in ("permute", "unpermute", "scatter", "gather", "dispatch")):
        return "dispatch"
    if any(token in lowered for token in ("combine", "reduce", "sum")):
        return "combine"
    if any(token in lowered for token in ("moe", "expert", "grouped_gemm", "gemm")):
        return "expert_compute"
    if any(token in lowered for token in ("memcpy", "copy", "cast")):
        return "memory_or_cast"
    return "other"


def import_raw(report: Path, csv_path: Path) -> list[dict[str, str]]:
    command = [
        str(NCU), "--import", str(report), "--csv", "--page", "raw",
        "--print-units", "base",
    ]
    completed = subprocess.run(command, check=True, text=True, capture_output=True)
    csv_path.write_text(completed.stdout, encoding="utf-8")
    lines = [line for line in completed.stdout.splitlines() if line.startswith('"')]
    if not lines:
        raise RuntimeError(f"NCU raw CSV is empty: {report}")
    return [row for row in csv.DictReader(lines) if row.get("ID", "").strip()]


def aggregate(
    raw_rows: list[dict[str, str]],
    model: str,
    gpu: int,
    bs: int,
    context: int,
    prior: int,
    module: str,
    layer_index: int,
    num_layers: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    kernels: dict[tuple[str, str], dict[str, Any]] = {}
    for row in raw_rows:
        name = row.get("Kernel Name", "")
        launch = row.get("ID", "")
        kernels[(launch, name)] = {
            "kernel_id": launch,
            "kernel_name": name,
            "metrics": row,
        }

    detail: list[dict[str, Any]] = []
    totals = {
        "duration_ns": 0.0,
        "dram_read_bytes": 0.0,
        "dram_write_bytes": 0.0,
        "dram_total_bytes_measured": 0.0,
        "l2_bytes": 0.0,
        "tensor_instructions": 0.0,
    }
    weighted = {"dram_pct": 0.0, "sm_pct": 0.0, "tensor_pct": 0.0}
    for item in kernels.values():
        metrics = item["metrics"]
        duration = parse_number(metrics.get("gpu__time_duration.sum", "0"))
        dram_read = parse_number(metrics.get("dram__bytes_read.sum", "0"))
        dram_write = parse_number(metrics.get("dram__bytes_write.sum", "0"))
        dram_bandwidth = parse_number(
            metrics.get("dram__bytes.sum.per_second", "0")
        )
        dram_total_measured = (
            dram_read + dram_write
            if dram_read or dram_write
            else dram_bandwidth * duration / 1e9
        )
        values = {
            "duration_ns": duration,
            "dram_read_bytes": dram_read,
            "dram_write_bytes": dram_write,
            "dram_total_bytes_measured": dram_total_measured,
            "dram_bandwidth_bytes_s": dram_bandwidth,
            "l2_bytes": parse_number(metrics.get("lts__t_bytes.sum", "0")),
            "dram_pct": parse_number(
                metrics.get(
                    "dram__throughput.avg.pct_of_peak_sustained_elapsed",
                    metrics.get(
                        "gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed",
                        "0",
                    ),
                )
            ),
            "sm_pct": parse_number(metrics.get("sm__throughput.avg.pct_of_peak_sustained_elapsed", "0")),
            "tensor_pct": parse_number(metrics.get("sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed", "0")),
            "tensor_instructions": parse_number(metrics.get("smsp__inst_executed_pipe_tensor.sum", "0")),
        }
        for key in totals:
            totals[key] += values[key]
        for key in weighted:
            weighted[key] += values[key] * duration
        detail.append({
            "model": model,
            "gpu": gpu,
            "batch_size": bs,
            "context_len": context,
            "prior_decode_tokens": prior,
            "profiled_output_token_index": prior + 1,
            "module": module,
            "representative_layer": layer_index,
            "kernel_id": item["kernel_id"],
            "kernel_name": item["kernel_name"],
            "moe_kernel_role": classify_moe_kernel(item["kernel_name"]),
            **values,
        })

    duration = totals["duration_ns"]
    dram_total = totals["dram_total_bytes_measured"]
    summary = {
        "model": model,
        "gpu": gpu,
        "batch_size": bs,
        "context_len": context,
        "prior_decode_tokens": prior,
        "kv_length_before_target_step": context + prior,
        "profiled_output_token_index": prior + 1,
        "module": module,
        "representative_layer": layer_index,
        "model_num_layers": num_layers,
        "kernel_count": len(kernels),
        **totals,
        "dram_total_bytes": dram_total,
        "dram_read_pct": totals["dram_read_bytes"] / dram_total * 100 if dram_total else 0.0,
        "duration_ms": duration / 1e6,
        "effective_dram_gb_s": dram_total / duration if duration else 0.0,
        "effective_l2_gb_s": totals["l2_bytes"] / duration if duration else 0.0,
        "dram_throughput_pct_duration_weighted": weighted["dram_pct"] / duration if duration else 0.0,
        "sm_throughput_pct_duration_weighted": weighted["sm_pct"] / duration if duration else 0.0,
        "tensor_active_pct_duration_weighted": weighted["tensor_pct"] / duration if duration else 0.0,
        "extrapolated_all_layers_duration_ms": duration / 1e6 * num_layers,
        "extrapolated_all_layers_dram_bytes": dram_total * num_layers,
        "extrapolated_all_layers_l2_bytes": totals["l2_bytes"] * num_layers,
    }
    return summary, detail


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        fieldnames: list[str] = []
        for row in rows:
            for field in row:
                if field not in fieldnames:
                    fieldnames.append(field)
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
