#!/usr/bin/env python3
"""NCU export and aggregation helpers used by the strict profiler.

These helpers were extracted from Week 2's first decode profiler. The legacy
target-selection workflow is intentionally not included because it did not
guarantee that the captured forward used the requested active batch size.
"""

from __future__ import annotations

import csv
import os
import subprocess
from pathlib import Path
from typing import Any


NCU = Path(os.environ.get("NCU_BIN", "/usr/local/cuda-12.4/bin/ncu"))
METRICS = (
    "gpu__time_duration.sum,"
    "dram__bytes_read.sum,dram__bytes_write.sum,"
    "lts__t_bytes.sum,"
    "dram__throughput.avg.pct_of_peak_sustained_elapsed,"
    "sm__throughput.avg.pct_of_peak_sustained_elapsed,"
    "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed,"
    "smsp__inst_executed_pipe_tensor.sum"
)


def parse_number(value: str) -> float:
    text = value.strip().replace(",", "")
    return float(text) if text and text not in {"N/A", "n/a"} else 0.0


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
        "l2_bytes": 0.0,
        "tensor_instructions": 0.0,
    }
    weighted = {"dram_pct": 0.0, "sm_pct": 0.0, "tensor_pct": 0.0}
    for item in kernels.values():
        metrics = item["metrics"]
        duration = parse_number(metrics.get("gpu__time_duration.sum", "0"))
        values = {
            "duration_ns": duration,
            "dram_read_bytes": parse_number(metrics.get("dram__bytes_read.sum", "0")),
            "dram_write_bytes": parse_number(metrics.get("dram__bytes_write.sum", "0")),
            "l2_bytes": parse_number(metrics.get("lts__t_bytes.sum", "0")),
            "dram_pct": parse_number(metrics.get("dram__throughput.avg.pct_of_peak_sustained_elapsed", "0")),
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
    dram_total = totals["dram_read_bytes"] + totals["dram_write_bytes"]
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
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
