#!/usr/bin/env python3
"""Analyze the independent detailed-kernel NSYS capture.

Every CUDA kernel launch is correlated back to the dedicated scenario and
Prefill/Decode NVTX ranges.  This analyzer owns its CSV, SVG and Markdown
outputs and does not call the older module_analysis program.
"""

from __future__ import annotations

import argparse
import bisect
import csv
import hashlib
import json
import math
import re
import sqlite3
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

SCENARIO_RE = re.compile(
    r"^detailed_scenario_bs(?P<bs>\d+)_ctx(?P<input>\d+)_"
    r"decode(?P<output>\d+)_iter(?P<iter>\d+)$"
)
PHASE_RE = re.compile(
    r"^detailed_phase_(?P<phase>prefill|decode)_(?:lm_head_)?"
    r"call(?P<call>\d+)_tokens(?P<tokens>\d+)$"
)
MODULE_RE = re.compile(
    r"^detailed_module_(?P<phase>prefill|decode)_"
    r"(?P<module>attention|mlp|lm_head)(?:_call\d+_tokens\d+)?$"
)
LOGICAL_OP_RE = re.compile(
    r"^logical_op_(?P<phase>prefill|decode)_(?P<operator>"
    r"qkv_proj|rotary_embedding|attention|o_proj|gate_up_proj|activation|down_proj|lm_head"
    r")_layer(?P<layer>\d+)$"
)


def nvtx_ranges(db: sqlite3.Connection) -> list[tuple[str, int, int]]:
    tables = _table_names(db)
    columns = _columns(db, "NVTX_EVENTS")
    join = (
        "left join StringIds s on n.textId=s.id"
        if "StringIds" in tables and "textId" in columns
        else ""
    )
    inline_text = "n.text" if "text" in columns else "NULL"
    string_text = "s.value" if join else "NULL"
    text_id = "cast(n.textId as text)" if "textId" in columns else "NULL"
    query = (
        f"select coalesce({inline_text},{string_text},{text_id}),n.start,n.end "
        f"from NVTX_EVENTS n {join} where n.end is not null"
    )
    return [
        (str(name), int(start), int(end))
        for name, start, end in db.execute(query)
        if name
    ]


def classify_kernel(name: str) -> str:
    """Best-effort display category; the full kernel name remains authoritative."""

    lowered = name.lower()
    if any(token in lowered for token in ("flash", "fmha", "attention", "paged_attention")):
        return "attention"
    if any(token in lowered for token in ("gemm", "cutlass", "cublas", "matmul", "mma")):
        return "gemm"
    if any(token in lowered for token in ("rms", "layernorm", "layer_norm")):
        return "normalization"
    if any(token in lowered for token in ("silu", "swiglu", "gelu", "activation")):
        return "activation"
    if any(token in lowered for token in ("rotary", "rope", "reshape_and_cache", "kv_cache")):
        return "position_or_kv_cache"
    if any(token in lowered for token in ("softmax", "reduce", "topk", "argmax")):
        return "reduction_or_selection"
    if any(token in lowered for token in ("sampling", "multinomial", "exponential")):
        return "sampling"
    if any(token in lowered for token in ("memcpy", "copy", "fill", "set")):
        return "memory_or_fill"
    if any(token in lowered for token in ("elementwise", "vectorized")):
        return "elementwise"
    return "other"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="从独立 detailed-kernel NSYS SQLite 生成完整清单、图表、报告和 NCU 候选"
    )
    parser.add_argument("--result-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--top", type=int, default=20)
    parser.add_argument(
        "--export-perfetto",
        action="store_true",
        help="额外导出可由 Perfetto 打开的 JSON；默认保留体积更小的 .nsys-rep 时间线",
    )
    return parser.parse_args()


def _table_names(db: sqlite3.Connection) -> set[str]:
    return {
        str(row[0])
        for row in db.execute("select name from sqlite_master where type='table'")
    }


def _columns(db: sqlite3.Connection, table: str) -> set[str]:
    return {str(row[1]) for row in db.execute(f"pragma table_info({table})")}


def _string_ids(db: sqlite3.Connection, tables: set[str]) -> dict[int, str]:
    if "StringIds" not in tables:
        return {}
    return {int(row[0]): str(row[1]) for row in db.execute("select id,value from StringIds")}


def _containing_range(
    starts: list[int], ranges: list[tuple[int, int, Any]], timestamp: int
) -> Any | None:
    position = bisect.bisect_right(starts, timestamp) - 1
    if position < 0:
        return None
    start, end, value = ranges[position]
    return value if start <= timestamp < end else None


def _interval_index(
    values: Iterable[tuple[int, int, Any]]
) -> tuple[list[int], list[tuple[int, int, Any]]]:
    ranges = sorted(values, key=lambda item: (item[0], -item[1]))
    return [item[0] for item in ranges], ranges


def parse_sqlite(
    sqlite_path: Path,
    *,
    model: str,
    gpu: int,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Return one row per CUDA kernel instance inside a profiled scenario."""

    db = sqlite3.connect(sqlite_path)
    db.row_factory = sqlite3.Row
    tables = _table_names(db)
    required = {"NVTX_EVENTS", "CUPTI_ACTIVITY_KIND_KERNEL"}
    missing = required - tables
    if missing:
        db.close()
        raise RuntimeError(f"{sqlite_path} 缺少 NSYS 表：{sorted(missing)}")
    strings = _string_ids(db, tables)
    ranges = nvtx_ranges(db)

    scenarios: list[tuple[int, int, dict[str, int]]] = []
    for name, start, end in ranges:
        match = SCENARIO_RE.match(name)
        if not match:
            continue
        scenarios.append((
            start,
            end,
            {
                "batch_size": int(match.group("bs")),
                "input_len": int(match.group("input")),
                "output_len": int(match.group("output")),
                "profile_iter": int(match.group("iter")),
            },
        ))
    scenario_starts, scenario_ranges = _interval_index(scenarios)
    if not scenario_ranges:
        db.close()
        raise RuntimeError(
            f"{sqlite_path} 没有 detailed_scenario_* NVTX；"
            "必须使用独立 detailed-kernel NSYS 采集结果"
        )

    phase_values: list[tuple[int, int, str]] = []
    for name, start, end in ranges:
        phase_match = PHASE_RE.match(name)
        if phase_match:
            phase_values.append((start, end, phase_match.group("phase")))
    phase_starts, phase_ranges = _interval_index(phase_values)
    module_values: list[tuple[int, int, dict[str, Any]]] = []
    for name, start, end in ranges:
        module_match = MODULE_RE.match(name)
        if module_match:
            module_values.append((
                start,
                end,
                {
                    "module": module_match.group("module"),
                    "module_range_name": name,
                },
            ))
    module_starts, module_ranges = _interval_index(module_values)
    logical_values: list[tuple[int, int, dict[str, Any]]] = []
    for name, start, end in ranges:
        logical_match = LOGICAL_OP_RE.match(name)
        if logical_match:
            logical_values.append((
                start,
                end,
                {
                    "logical_operator": logical_match.group("operator"),
                    "logical_layer_index": int(logical_match.group("layer")),
                    "logical_range_name": name,
                },
            ))
    logical_starts, logical_ranges = _interval_index(logical_values)

    correlations: dict[int, dict[str, Any]] = {}
    api_tables = [
        name
        for name in ("CUPTI_ACTIVITY_KIND_RUNTIME", "CUPTI_ACTIVITY_KIND_DRIVER")
        if name in tables
    ]
    for table in api_tables:
        for row in db.execute(
            f"select start,correlationId from {table} "
            "where correlationId is not null"
        ):
            timestamp = int(row["start"])
            scenario = _containing_range(
                scenario_starts, scenario_ranges, timestamp
            )
            if scenario is None:
                continue
            phase = _containing_range(phase_starts, phase_ranges, timestamp)
            logical = _containing_range(
                logical_starts, logical_ranges, timestamp
            )
            module = _containing_range(
                module_starts, module_ranges, timestamp
            )
            correlations[int(row["correlationId"])] = {
                **scenario,
                "phase": str(phase or "unattributed"),
                "module": str(module["module"]) if module else "",
                "module_range_name": (
                    str(module["module_range_name"]) if module else ""
                ),
                "logical_operator": (
                    str(logical["logical_operator"]) if logical else ""
                ),
                "logical_layer_index": (
                    int(logical["logical_layer_index"]) if logical else -1
                ),
                "logical_range_name": (
                    str(logical["logical_range_name"]) if logical else ""
                ),
            }

    kernel_columns = _columns(db, "CUPTI_ACTIVITY_KIND_KERNEL")
    optional = [
        name
        for name in (
            "mangledName",
            "staticSharedMemory",
            "dynamicSharedMemory",
            "registersPerThread",
        )
        if name in kernel_columns
    ]
    query = (
        "select start,end,deviceId,streamId,correlationId,"
        "shortName,demangledName,gridX,gridY,gridZ,blockX,blockY,blockZ"
        + "".join(f",{name}" for name in optional)
        + " from CUPTI_ACTIVITY_KIND_KERNEL where end>start"
    )
    output: list[dict[str, Any]] = []
    total_kernels = 0
    for row in db.execute(query):
        total_kernels += 1
        correlation = row["correlationId"]
        target = correlations.get(int(correlation)) if correlation is not None else None
        if target is None:
            continue
        short_name = strings.get(int(row["shortName"]), str(row["shortName"]))
        demangled_name = strings.get(
            int(row["demangledName"]), str(row["demangledName"])
        )
        static_shared = int(row["staticSharedMemory"]) if "staticSharedMemory" in optional else 0
        dynamic_shared = int(row["dynamicSharedMemory"]) if "dynamicSharedMemory" in optional else 0
        registers = int(row["registersPerThread"]) if "registersPerThread" in optional else 0
        launch_config = (
            f"grid=({row['gridX']},{row['gridY']},{row['gridZ']}),"
            f"block=({row['blockX']},{row['blockY']},{row['blockZ']}),"
            f"smem={static_shared}+{dynamic_shared},regs={registers}"
        )
        output.append({
            "model": model,
            "gpu": gpu,
            "source_sqlite": str(sqlite_path),
            **target,
            "start_ns": int(row["start"]),
            "end_ns": int(row["end"]),
            "duration_ns": int(row["end"]) - int(row["start"]),
            "device_id": int(row["deviceId"]),
            "stream_id": int(row["streamId"]),
            "correlation_id": int(correlation),
            "kernel_short_name": short_name,
            "kernel_demangled_name": demangled_name,
            "kernel_category": classify_kernel(
                f"{short_name} {demangled_name}"
            ),
            "ncu_kernel_name_base": "demangled",
            "ncu_kernel_name": demangled_name,
            "grid_x": int(row["gridX"]),
            "grid_y": int(row["gridY"]),
            "grid_z": int(row["gridZ"]),
            "block_x": int(row["blockX"]),
            "block_y": int(row["blockY"]),
            "block_z": int(row["blockZ"]),
            "static_shared_memory": static_shared,
            "dynamic_shared_memory": dynamic_shared,
            "registers_per_thread": registers,
            "launch_config": launch_config,
        })
    db.close()
    return output, {
        "sqlite_kernel_count": total_kernels,
        "scenario_correlated_kernel_count": len(output),
        "unattributed_kernel_count": total_kernels - len(output),
        "scenario_count": len(scenario_ranges),
        "module_range_count": len(module_ranges),
        "logical_range_count": len(logical_ranges),
    }


def _coefficient_of_variation(values: list[float]) -> float | None:
    if len(values) < 2:
        return None
    mean = statistics.fmean(values)
    if mean <= 0:
        return None
    return statistics.pstdev(values) / mean


def _percentile(values: list[float], percentile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    position = (len(ordered) - 1) * percentile
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def aggregate_instances(instances: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate kernel instances and rank candidates inside each scenario/phase."""

    group_fields = (
        "model",
        "gpu",
        "batch_size",
        "input_len",
        "output_len",
        "phase",
        "kernel_category",
        "kernel_short_name",
        "kernel_demangled_name",
        "ncu_kernel_name_base",
        "ncu_kernel_name",
    )
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    scenario_totals: dict[tuple[Any, ...], float] = defaultdict(float)
    phase_totals: dict[tuple[Any, ...], float] = defaultdict(float)
    scenario_iterations: dict[tuple[Any, ...], set[int]] = defaultdict(set)
    for row in instances:
        key = tuple(row[field] for field in group_fields)
        groups[key].append(row)
        scenario_key = (
            row["model"],
            row["gpu"],
            row["batch_size"],
            row["input_len"],
            row["output_len"],
        )
        phase_key = (*scenario_key, row["phase"])
        duration = float(row["duration_ns"])
        scenario_totals[scenario_key] += duration
        phase_totals[phase_key] += duration
        scenario_iterations[scenario_key].add(int(row["profile_iter"]))

    output: list[dict[str, Any]] = []
    for key, rows in groups.items():
        values = dict(zip(group_fields, key))
        durations = [float(row["duration_ns"]) for row in rows]
        config_counts = Counter(str(row["launch_config"]) for row in rows)
        dominant_config, dominant_calls = config_counts.most_common(1)[0]
        dominant_durations = [
            float(row["duration_ns"])
            for row in rows
            if row["launch_config"] == dominant_config
        ]
        per_iteration: dict[int, float] = defaultdict(float)
        for row in rows:
            per_iteration[int(row["profile_iter"])] += float(row["duration_ns"])
        iteration_values = list(per_iteration.values())
        iteration_cv = _coefficient_of_variation(iteration_values)
        call_cv = _coefficient_of_variation(dominant_durations)
        if iteration_cv is not None:
            timing_cv = iteration_cv
            stability_evidence = "repeated_profile_iterations"
        elif call_cv is not None:
            timing_cv = call_cv
            stability_evidence = "repeated_calls_same_launch_config"
        else:
            timing_cv = None
            stability_evidence = "insufficient_repeats"
        input_stability = dominant_calls / len(rows)
        timing_stability = 0.5 if timing_cv is None else 1.0 / (1.0 + timing_cv)
        reproducibility = input_stability * timing_stability
        scenario_key = (
            values["model"],
            values["gpu"],
            values["batch_size"],
            values["input_len"],
            values["output_len"],
        )
        phase_key = (*scenario_key, values["phase"])
        candidate_payload = "|".join(str(values[field]) for field in group_fields)
        candidate_id = "K-" + hashlib.sha1(
            candidate_payload.encode("utf-8")
        ).hexdigest()[:12]
        total_ns = sum(durations)
        iteration_count = len(scenario_iterations[scenario_key])
        output.append({
            "candidate_id": candidate_id,
            **values,
            "profile_iteration_count": iteration_count,
            "call_count": len(rows),
            "calls_per_iteration": len(rows) / max(iteration_count, 1),
            "total_duration_ms": total_ns / 1e6,
            "duration_ms_per_iteration": total_ns / max(iteration_count, 1) / 1e6,
            "scenario_gpu_time_pct": (
                total_ns / scenario_totals[scenario_key] * 100
                if scenario_totals[scenario_key]
                else 0.0
            ),
            "phase_gpu_time_pct": (
                total_ns / phase_totals[phase_key] * 100
                if phase_totals[phase_key]
                else 0.0
            ),
            "mean_duration_us": statistics.fmean(durations) / 1e3,
            "p50_duration_us": _percentile(durations, 0.50) / 1e3,
            "p95_duration_us": _percentile(durations, 0.95) / 1e3,
            "timing_cv_pct": timing_cv * 100 if timing_cv is not None else "",
            "launch_config_count": len(config_counts),
            "dominant_launch_config": dominant_config,
            "dominant_launch_config_pct": input_stability * 100,
            "stability_evidence": stability_evidence,
            "reproducibility_score": reproducibility * 100,
        })

    ranking_groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in output:
        ranking_groups[(
            row["model"],
            row["gpu"],
            row["batch_size"],
            row["input_len"],
            row["output_len"],
            row["phase"],
        )].append(row)
    for rows in ranking_groups.values():
        max_duration = max(float(row["duration_ms_per_iteration"]) for row in rows) or 1.0
        max_calls = max(math.log1p(float(row["calls_per_iteration"])) for row in rows) or 1.0
        for row in rows:
            time_score = float(row["duration_ms_per_iteration"]) / max_duration
            call_score = math.log1p(float(row["calls_per_iteration"])) / max_calls
            reproducibility_score = float(row["reproducibility_score"]) / 100.0
            row["priority_score"] = 100.0 * (
                0.55 * time_score
                + 0.25 * call_score
                + 0.20 * reproducibility_score
            )
            reasons = [
                f"场景 GPU 时间占比 {float(row['scenario_gpu_time_pct']):.2f}%",
                f"每轮调用 {float(row['calls_per_iteration']):.1f} 次",
                f"主导 launch config 占 {float(row['dominant_launch_config_pct']):.1f}%",
            ]
            if row["timing_cv_pct"] == "":
                reasons.append("重复样本不足，NCU 前建议增加 profile-iters")
            else:
                reasons.append(f"耗时 CV {float(row['timing_cv_pct']):.1f}%")
            row["recommendation_reason"] = "；".join(reasons)
        rows.sort(
            key=lambda row: (
                -float(row["priority_score"]),
                -float(row["duration_ms_per_iteration"]),
                str(row["kernel_demangled_name"]),
            )
        )
        for rank, row in enumerate(rows, 1):
            row["priority_rank"] = rank

    return sorted(
        output,
        key=lambda row: (
            int(row["batch_size"]),
            int(row["input_len"]),
            int(row["output_len"]),
            str(row["phase"]),
            int(row["priority_rank"]),
        ),
    )


def aggregate_modules(
    instances: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Aggregate Attention, MLP and LM Head NVTX module ranges."""

    scenario_fields = (
        "model",
        "gpu",
        "batch_size",
        "input_len",
        "output_len",
        "phase",
        "module",
    )
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    phase_totals: dict[tuple[Any, ...], float] = defaultdict(float)
    iterations: dict[tuple[Any, ...], set[int]] = defaultdict(set)
    phase_scenarios: dict[str, set[tuple[Any, ...]]] = defaultdict(set)
    for row in instances:
        phase = str(row["phase"])
        scenario = (
            row["model"],
            row["gpu"],
            row["batch_size"],
            row["input_len"],
            row["output_len"],
            phase,
        )
        if phase in {"prefill", "decode"}:
            phase_totals[scenario] += float(row["duration_ns"])
            iterations[scenario].add(int(row["profile_iter"]))
            phase_scenarios[phase].add(scenario)
        if not row.get("module"):
            continue
        groups[tuple(row[field] for field in scenario_fields)].append(row)

    scenario_rows: list[dict[str, Any]] = []
    for key, rows in groups.items():
        values = dict(zip(scenario_fields, key))
        scenario = tuple(values[field] for field in scenario_fields[:-1])
        total_ns = sum(float(row["duration_ns"]) for row in rows)
        iteration_count = len(iterations[scenario])
        variants = sorted({
            str(row["kernel_demangled_name"]) for row in rows
        })
        scenario_rows.append({
            **values,
            "profile_iteration_count": iteration_count,
            "kernel_variant_count": len(variants),
            "kernel_variants": " | ".join(variants),
            "call_count": len(rows),
            "calls_per_iteration": len(rows) / max(iteration_count, 1),
            "total_duration_ms": total_ns / 1e6,
            "duration_ms_per_iteration": (
                total_ns / max(iteration_count, 1) / 1e6
            ),
            "phase_gpu_time_pct": (
                total_ns / phase_totals[scenario] * 100
                if phase_totals[scenario]
                else 0.0
            ),
        })
    ranked: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in scenario_rows:
        ranked[tuple(row[field] for field in scenario_fields[:-1])].append(row)
    for rows in ranked.values():
        rows.sort(
            key=lambda row: (
                -float(row["phase_gpu_time_pct"]),
                str(row["module"]),
            )
        )
        for rank, row in enumerate(rows, 1):
            row["module_rank"] = rank
    scenario_rows.sort(
        key=lambda row: (
            str(row["phase"]),
            int(row["batch_size"]),
            int(row["input_len"]),
            int(row["output_len"]),
            int(row["module_rank"]),
        )
    )

    module_phase_rows: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in scenario_rows:
        module_phase_rows[(str(row["phase"]), str(row["module"]))].append(row)
    importance: list[dict[str, Any]] = []
    for (phase, module), rows in module_phase_rows.items():
        scenario_count = len(phase_scenarios[phase])
        observed = {
            (
                row["model"],
                row["gpu"],
                row["batch_size"],
                row["input_len"],
                row["output_len"],
                row["phase"],
            ): float(row["phase_gpu_time_pct"])
            for row in rows
        }
        shares = [
            observed.get(scenario, 0.0)
            for scenario in sorted(phase_scenarios[phase], key=str)
        ]
        importance.append({
            "phase": phase,
            "module": module,
            "scenario_count": scenario_count,
            "observed_scenario_count": len(observed),
            "coverage_pct": (
                len(observed) / scenario_count * 100
                if scenario_count
                else 0.0
            ),
            "mean_phase_gpu_time_pct": (
                statistics.fmean(shares) if shares else 0.0
            ),
            "median_phase_gpu_time_pct": (
                statistics.median(shares) if shares else 0.0
            ),
            "max_phase_gpu_time_pct": max(shares, default=0.0),
            "min_phase_gpu_time_pct": min(shares, default=0.0),
            "top1_scenario_count": sum(
                int(row["module_rank"]) == 1 for row in rows
            ),
        })
    by_phase: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in importance:
        by_phase[str(row["phase"])].append(row)
    for rows in by_phase.values():
        rows.sort(
            key=lambda row: (
                -float(row["mean_phase_gpu_time_pct"]),
                str(row["module"]),
            )
        )
        for rank, row in enumerate(rows, 1):
            row["importance_rank"] = rank
    importance.sort(
        key=lambda row: (str(row["phase"]), int(row["importance_rank"]))
    )
    return scenario_rows, importance


def aggregate_logical_operators(
    instances: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Aggregate stable logical call sites per scenario and across scenarios."""

    scenario_fields = (
        "model",
        "gpu",
        "batch_size",
        "input_len",
        "output_len",
        "phase",
        "logical_operator",
    )
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    phase_totals: dict[tuple[Any, ...], float] = defaultdict(float)
    iterations: dict[tuple[Any, ...], set[int]] = defaultdict(set)
    phase_scenarios: dict[str, set[tuple[Any, ...]]] = defaultdict(set)
    for row in instances:
        phase = str(row["phase"])
        scenario = (
            row["model"],
            row["gpu"],
            row["batch_size"],
            row["input_len"],
            row["output_len"],
            phase,
        )
        if phase in {"prefill", "decode"}:
            phase_totals[scenario] += float(row["duration_ns"])
            iterations[scenario].add(int(row["profile_iter"]))
            phase_scenarios[phase].add(scenario)
        if not row.get("logical_operator"):
            continue
        groups[tuple(row[field] for field in scenario_fields)].append(row)

    scenario_rows: list[dict[str, Any]] = []
    for key, rows in groups.items():
        values = dict(zip(scenario_fields, key))
        scenario = tuple(values[field] for field in scenario_fields[:-1])
        total_ns = sum(float(row["duration_ns"]) for row in rows)
        iteration_count = len(iterations[scenario])
        variants = sorted({
            str(row["kernel_demangled_name"]) for row in rows
        })
        layers = sorted({
            int(row["logical_layer_index"]) for row in rows
            if int(row["logical_layer_index"]) >= 0
        })
        scenario_rows.append({
            **values,
            "profile_iteration_count": iteration_count,
            "layer_count": len(layers),
            "layer_indices": ",".join(map(str, layers)),
            "kernel_variant_count": len(variants),
            "kernel_variants": " | ".join(variants),
            "call_count": len(rows),
            "calls_per_iteration": len(rows) / max(iteration_count, 1),
            "total_duration_ms": total_ns / 1e6,
            "duration_ms_per_iteration": (
                total_ns / max(iteration_count, 1) / 1e6
            ),
            "phase_gpu_time_pct": (
                total_ns / phase_totals[scenario] * 100
                if phase_totals[scenario]
                else 0.0
            ),
        })

    ranked: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in scenario_rows:
        ranked[tuple(row[field] for field in scenario_fields[:-1])].append(row)
    for rows in ranked.values():
        rows.sort(
            key=lambda row: (
                -float(row["phase_gpu_time_pct"]),
                str(row["logical_operator"]),
            )
        )
        for rank, row in enumerate(rows, 1):
            row["logical_operator_rank"] = rank
    scenario_rows.sort(
        key=lambda row: (
            str(row["phase"]),
            int(row["batch_size"]),
            int(row["input_len"]),
            int(row["output_len"]),
            int(row["logical_operator_rank"]),
        )
    )

    operator_phase_rows: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in scenario_rows:
        operator_phase_rows[
            (str(row["phase"]), str(row["logical_operator"]))
        ].append(row)
    importance: list[dict[str, Any]] = []
    for (phase, logical_operator), rows in operator_phase_rows.items():
        scenario_count = len(phase_scenarios[phase])
        observed = {
            (
                row["model"],
                row["gpu"],
                row["batch_size"],
                row["input_len"],
                row["output_len"],
                row["phase"],
            ): float(row["phase_gpu_time_pct"])
            for row in rows
        }
        shares = [
            observed.get(scenario, 0.0)
            for scenario in sorted(phase_scenarios[phase], key=str)
        ]
        mean_share = statistics.fmean(shares) if shares else 0.0
        maximum = max(shares, default=0.0)
        top1_count = sum(
            int(row["logical_operator_rank"]) == 1 for row in rows
        )
        importance.append({
            "phase": phase,
            "logical_operator": logical_operator,
            "scenario_count": scenario_count,
            "observed_scenario_count": len(observed),
            "coverage_pct": (
                len(observed) / scenario_count * 100 if scenario_count else 0.0
            ),
            "mean_phase_gpu_time_pct": mean_share,
            "median_phase_gpu_time_pct": (
                statistics.median(shares) if shares else 0.0
            ),
            "max_phase_gpu_time_pct": maximum,
            "min_phase_gpu_time_pct": min(shares, default=0.0),
            "top1_scenario_count": top1_count,
            "important_score": 0.7 * mean_share + 0.3 * maximum,
            "recommended_for_ncu": (
                mean_share >= 5.0 or maximum >= 15.0 or top1_count > 0
            ),
            "selection_reason": (
                f"跨 {scenario_count} 个 {phase} 场景平均占比 "
                f"{mean_share:.2f}%，最大 {maximum:.2f}%，"
                f"成为逻辑算子第一名 {top1_count} 次"
            ),
        })
    by_phase: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in importance:
        by_phase[str(row["phase"])].append(row)
    for rows in by_phase.values():
        rows.sort(
            key=lambda row: (
                -float(row["mean_phase_gpu_time_pct"]),
                -float(row["max_phase_gpu_time_pct"]),
                str(row["logical_operator"]),
            )
        )
        for rank, row in enumerate(rows, 1):
            row["importance_rank"] = rank
    importance.sort(
        key=lambda row: (str(row["phase"]), int(row["importance_rank"]))
    )
    return scenario_rows, importance


def aggregate_logical_operator_kernels(
    instances: list[dict[str, Any]],
    logical_scenario_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Expand every logical operator into its concrete CUDA kernel children."""

    group_fields = (
        "model",
        "gpu",
        "batch_size",
        "input_len",
        "output_len",
        "phase",
        "logical_operator",
        "kernel_category",
        "kernel_short_name",
        "kernel_demangled_name",
    )
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    phase_totals: dict[tuple[Any, ...], float] = defaultdict(float)
    logical_totals: dict[tuple[Any, ...], float] = defaultdict(float)
    scenario_iterations: dict[tuple[Any, ...], set[int]] = defaultdict(set)
    for row in instances:
        phase = str(row["phase"])
        scenario = (
            row["model"],
            row["gpu"],
            row["batch_size"],
            row["input_len"],
            row["output_len"],
            phase,
        )
        duration = float(row["duration_ns"])
        if phase in {"prefill", "decode"}:
            phase_totals[scenario] += duration
            scenario_iterations[scenario].add(int(row["profile_iter"]))
        if not row.get("logical_operator"):
            continue
        logical_key = (*scenario, str(row["logical_operator"]))
        logical_totals[logical_key] += duration
        groups[tuple(row[field] for field in group_fields)].append(row)

    logical_ranks = {
        (
            row["model"],
            row["gpu"],
            row["batch_size"],
            row["input_len"],
            row["output_len"],
            row["phase"],
            row["logical_operator"],
        ): int(row["logical_operator_rank"])
        for row in logical_scenario_rows
    }
    output: list[dict[str, Any]] = []
    for key, rows in groups.items():
        values = dict(zip(group_fields, key))
        scenario = tuple(values[field] for field in group_fields[:6])
        logical_key = (*scenario, values["logical_operator"])
        iteration_count = len(scenario_iterations[scenario])
        total_ns = sum(float(row["duration_ns"]) for row in rows)
        logical_total_ns = logical_totals[logical_key]
        layers = sorted({
            int(row["logical_layer_index"])
            for row in rows
            if int(row["logical_layer_index"]) >= 0
        })
        configs = Counter(str(row["launch_config"]) for row in rows)
        output.append({
            **values,
            "logical_operator_rank": logical_ranks.get(logical_key, 0),
            "profile_iteration_count": iteration_count,
            "layer_count": len(layers),
            "layer_indices": ",".join(map(str, layers)),
            "call_count": len(rows),
            "calls_per_iteration": len(rows) / max(iteration_count, 1),
            "total_duration_ms": total_ns / 1e6,
            "duration_ms_per_iteration": (
                total_ns / max(iteration_count, 1) / 1e6
            ),
            "logical_operator_duration_ms_per_iteration": (
                logical_total_ns / max(iteration_count, 1) / 1e6
            ),
            "logical_operator_time_pct": (
                total_ns / logical_total_ns * 100 if logical_total_ns else 0.0
            ),
            "phase_gpu_time_pct": (
                total_ns / phase_totals[scenario] * 100
                if phase_totals[scenario]
                else 0.0
            ),
            "launch_config_count": len(configs),
            "dominant_launch_config_pct": (
                configs.most_common(1)[0][1] / len(rows) * 100
            ),
        })

    ranked: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in output:
        ranked[(
            row["model"],
            row["gpu"],
            row["batch_size"],
            row["input_len"],
            row["output_len"],
            row["phase"],
            row["logical_operator"],
        )].append(row)
    for rows in ranked.values():
        rows.sort(
            key=lambda row: (
                -float(row["duration_ms_per_iteration"]),
                str(row["kernel_demangled_name"]),
            )
        )
        for rank, row in enumerate(rows, 1):
            row["kernel_rank_within_logical_operator"] = rank
            row["logical_operator_kernel_count"] = len(rows)
    return sorted(
        output,
        key=lambda row: (
            str(row["phase"]),
            int(row["batch_size"]),
            int(row["input_len"]),
            int(row["output_len"]),
            int(row["logical_operator_rank"]),
            int(row["kernel_rank_within_logical_operator"]),
        ),
    )


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _shorten(value: str, limit: int = 100) -> str:
    return value if len(value) <= limit else value[: limit - 1] + "…"


def write_all_kernel_charts(
    output_dir: Path,
    rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Write one exhaustive horizontal-bar SVG per scenario and phase."""

    grouped: dict[tuple[int, int, int, str], list[dict[str, Any]]] = defaultdict(list)
    whole_scenario: dict[
        tuple[int, int, int, str, str, str],
        list[dict[str, Any]],
    ] = defaultdict(list)
    for row in rows:
        scenario = (
            int(row["batch_size"]),
            int(row["input_len"]),
            int(row["output_len"]),
        )
        grouped[(*scenario, str(row["phase"]))].append(row)
        whole_scenario[(
            *scenario,
            str(row["kernel_category"]),
            str(row["kernel_short_name"]),
            str(row["kernel_demangled_name"]),
        )].append(row)
    for key, kernel_rows in whole_scenario.items():
        batch, context, decode, category, short_name, demangled_name = key
        first = dict(kernel_rows[0])
        first.update({
            "phase": "all",
            "kernel_category": category,
            "kernel_short_name": short_name,
            "kernel_demangled_name": demangled_name,
            "duration_ms_per_iteration": sum(
                float(row["duration_ms_per_iteration"]) for row in kernel_rows
            ),
            "scenario_gpu_time_pct": sum(
                float(row["scenario_gpu_time_pct"]) for row in kernel_rows
            ),
        })
        grouped[(batch, context, decode, "all")].append(first)
    chart_dir = output_dir / "charts"
    chart_dir.mkdir(parents=True, exist_ok=True)
    index: list[dict[str, Any]] = []
    for (batch, context, decode, phase), candidates in sorted(grouped.items()):
        ordered = sorted(
            candidates,
            key=lambda row: (
                -float(row["duration_ms_per_iteration"]),
                str(row["kernel_demangled_name"]),
            ),
        )
        width = 1800
        left = 760
        right = 150
        row_height = 26
        height = max(240, 115 + len(ordered) * row_height)
        max_duration = max(
            (float(row["duration_ms_per_iteration"]) for row in ordered),
            default=1.0,
        ) or 1.0
        parts = [
            (
                f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
                f'height="{height}" viewBox="0 0 {width} {height}">'
            ),
            '<rect width="100%" height="100%" fill="white"/>',
            (
                f'<text x="{width / 2}" y="34" text-anchor="middle" '
                'font-family="sans-serif" font-size="22" font-weight="bold">'
                f'All CUDA kernels: BS={batch}, context={context}, '
                f'decode={decode}, phase={phase}</text>'
            ),
            (
                f'<text x="{width / 2}" y="60" text-anchor="middle" '
                'font-family="sans-serif" font-size="13" fill="#555">'
                f'{len(ordered)} aggregated kernels; duration is NSYS kernel '
                'duration sum per profile iteration</text>'
            ),
        ]
        for index_number, row in enumerate(ordered):
            y = 88 + index_number * row_height
            duration = float(row["duration_ms_per_iteration"])
            bar_width = (width - left - right) * duration / max_duration
            label = (
                f"[{row['kernel_category']}] "
                f"{_shorten(str(row['kernel_short_name']), 90)}"
            )
            escaped = (
                label.replace("&", "&amp;")
                .replace("<", "&lt;")
                .replace(">", "&gt;")
            )
            parts.append(
                f'<text x="{left - 12}" y="{y + 16}" text-anchor="end" '
                f'font-family="monospace" font-size="12">{escaped}</text>'
            )
            parts.append(
                f'<rect x="{left}" y="{y}" width="{bar_width:.2f}" '
                'height="18" fill="#1565c0"/>'
            )
            parts.append(
                f'<text x="{left + bar_width + 7:.2f}" y="{y + 15}" '
                f'font-family="sans-serif" font-size="11">'
                f'{duration:.6f} ms ({float(row["scenario_gpu_time_pct"]):.2f}%)'
                "</text>"
            )
        parts.append("</svg>")
        filename = (
            f"bs{batch}_ctx{context}_decode{decode}_{phase}_all_kernels.svg"
        )
        path = chart_dir / filename
        path.write_text("\n".join(parts) + "\n", encoding="utf-8")
        index.append({
            "batch_size": batch,
            "context_len": context,
            "decode_len": decode,
            "phase": phase,
            "kernel_row_count": len(ordered),
            "total_duration_ms_per_iteration": sum(
                float(row["duration_ms_per_iteration"]) for row in ordered
            ),
            "chart": str(path),
        })
    return index


def write_logical_operator_chart(
    output_dir: Path,
    rows: list[dict[str, Any]],
) -> str:
    """Write a compact cross-scenario importance chart."""

    if not rows:
        return ""
    width, left, row_height = 1180, 260, 34
    height = 100 + len(rows) * row_height
    maximum = max(
        float(row["mean_phase_gpu_time_pct"]) for row in rows
    ) or 1.0
    parts = [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
            f'height="{height}" viewBox="0 0 {width} {height}">'
        ),
        '<rect width="100%" height="100%" fill="white"/>',
        (
            f'<text x="{width / 2}" y="32" text-anchor="middle" '
            'font-family="sans-serif" font-size="22" font-weight="bold">'
            "跨场景逻辑算子平均 GPU 时间占比</text>"
        ),
    ]
    for index, row in enumerate(rows):
        y = 58 + index * row_height
        label = f"{row['phase']} / {row['logical_operator']}"
        share = float(row["mean_phase_gpu_time_pct"])
        bar_width = (width - left - 170) * share / maximum
        color = "#1565c0" if row["recommended_for_ncu"] else "#90a4ae"
        parts.extend([
            (
                f'<text x="{left - 12}" y="{y + 18}" text-anchor="end" '
                f'font-family="monospace" font-size="14">{label}</text>'
            ),
            (
                f'<rect x="{left}" y="{y}" width="{bar_width:.2f}" '
                f'height="22" fill="{color}"/>'
            ),
            (
                f'<text x="{left + bar_width + 8:.2f}" y="{y + 17}" '
                f'font-family="sans-serif" font-size="13">{share:.2f}% '
                f'(max {float(row["max_phase_gpu_time_pct"]):.2f}%)</text>'
            ),
        ])
    parts.append("</svg>")
    path = output_dir / "charts" / "logical_operator_importance.svg"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")
    return str(path)


def write_logical_operator_kernel_charts(
    output_dir: Path,
    rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Write scenario charts that show each logical operator and its kernels."""

    grouped: dict[
        tuple[int, int, int, str], list[dict[str, Any]]
    ] = defaultdict(list)
    for row in rows:
        grouped[(
            int(row["batch_size"]),
            int(row["input_len"]),
            int(row["output_len"]),
            str(row["phase"]),
        )].append(row)
    chart_dir = output_dir / "charts"
    chart_dir.mkdir(parents=True, exist_ok=True)
    artifacts: list[dict[str, Any]] = []
    for (batch, context, decode, phase), scenario_rows in sorted(grouped.items()):
        operators: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in scenario_rows:
            operators[str(row["logical_operator"])].append(row)
        ordered_operators = sorted(
            operators.items(),
            key=lambda item: (
                int(item[1][0]["logical_operator_rank"]),
                item[0],
            ),
        )
        visual_rows = len(scenario_rows) + len(ordered_operators)
        width, left, right, row_height = 1900, 860, 190, 27
        height = max(260, 105 + visual_rows * row_height)
        maximum = max(
            float(row["duration_ms_per_iteration"]) for row in scenario_rows
        ) or 1.0
        parts = [
            (
                f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
                f'height="{height}" viewBox="0 0 {width} {height}">'
            ),
            '<rect width="100%" height="100%" fill="white"/>',
            (
                f'<text x="{width / 2}" y="32" text-anchor="middle" '
                'font-family="sans-serif" font-size="22" font-weight="bold">'
                f'逻辑算子及其 CUDA Kernel：BS={batch}, context={context}, '
                f'decode={decode}, phase={phase}</text>'
            ),
            (
                f'<text x="{width / 2}" y="57" text-anchor="middle" '
                'font-family="sans-serif" font-size="13" fill="#555">'
                "父级百分比为 phase GPU 时间占比；子级百分比为其在父逻辑算子内的占比"
                "</text>"
            ),
        ]
        row_number = 0
        for logical_operator, children in ordered_operators:
            children.sort(
                key=lambda row: int(row["kernel_rank_within_logical_operator"])
            )
            parent_duration = float(
                children[0]["logical_operator_duration_ms_per_iteration"]
            )
            parent_phase_pct = sum(
                float(row["phase_gpu_time_pct"]) for row in children
            )
            y = 78 + row_number * row_height
            parent_label = (
                f"{children[0]['logical_operator_rank']}. {logical_operator} "
                f"({len(children)} kernels)"
            )
            parts.extend([
                (
                    f'<rect x="18" y="{y}" width="{width - 36}" height="23" '
                    'fill="#e3f2fd"/>'
                ),
                (
                    f'<text x="30" y="{y + 17}" font-family="sans-serif" '
                    f'font-size="14" font-weight="bold">{parent_label}</text>'
                ),
                (
                    f'<text x="{width - 30}" y="{y + 17}" text-anchor="end" '
                    f'font-family="sans-serif" font-size="13">'
                    f'{parent_duration:.6f} ms，phase {parent_phase_pct:.2f}%'
                    "</text>"
                ),
            ])
            row_number += 1
            for child in children:
                y = 78 + row_number * row_height
                duration = float(child["duration_ms_per_iteration"])
                bar_width = (width - left - right) * duration / maximum
                label = (
                    f"  └─ [{child['kernel_category']}] "
                    f"{_shorten(str(child['kernel_short_name']), 105)}"
                )
                escaped = (
                    label.replace("&", "&amp;")
                    .replace("<", "&lt;")
                    .replace(">", "&gt;")
                )
                parts.extend([
                    (
                        f'<text x="{left - 12}" y="{y + 17}" text-anchor="end" '
                        f'font-family="monospace" font-size="12">{escaped}</text>'
                    ),
                    (
                        f'<rect x="{left}" y="{y + 2}" width="{bar_width:.2f}" '
                        'height="18" fill="#1976d2"/>'
                    ),
                    (
                        f'<text x="{left + bar_width + 7:.2f}" y="{y + 17}" '
                        f'font-family="sans-serif" font-size="11">'
                        f'{duration:.6f} ms，父级 '
                        f'{float(child["logical_operator_time_pct"]):.2f}%，'
                        f'phase {float(child["phase_gpu_time_pct"]):.2f}%'
                        "</text>"
                    ),
                ])
                row_number += 1
        parts.append("</svg>")
        path = chart_dir / (
            f"bs{batch}_ctx{context}_decode{decode}_{phase}_"
            "logical_operator_kernels.svg"
        )
        path.write_text("\n".join(parts) + "\n", encoding="utf-8")
        artifacts.append({
            "batch_size": batch,
            "context_len": context,
            "decode_len": decode,
            "phase": phase,
            "logical_operator_count": len(ordered_operators),
            "kernel_row_count": len(scenario_rows),
            "chart": str(path),
        })
    return artifacts


def write_report(
    path: Path,
    *,
    result_dir: Path,
    inventory_rows: list[dict[str, Any]],
    recommendation_rows: list[dict[str, Any]],
    parse_stats: list[dict[str, Any]],
    timeline_rows: list[dict[str, Any]],
    chart_rows: list[dict[str, Any]],
    module_scenario_rows: list[dict[str, Any]],
    module_importance_rows: list[dict[str, Any]],
    logical_scenario_rows: list[dict[str, Any]],
    logical_importance_rows: list[dict[str, Any]],
    logical_kernel_rows: list[dict[str, Any]],
    logical_kernel_chart_rows: list[dict[str, Any]],
    logical_chart: str,
    top: int,
) -> None:
    lines = [
        f"# {result_dir.name} CUDA Kernel Inventory",
        "",
        "## 结论和使用边界",
        "",
        "- 本报告来自独立 `detailed-kernel-nsys` eager 推理采集，不读取或调用旧 `module_analysis.py`。",
        "- 报告区分稳定的“逻辑算子”和实际 CUDA kernel；一个逻辑算子可以展开或切换为多个 kernel。",
        "- 模块级 NVTX 覆盖 `attention`、`mlp` 和 `lm_head`；其中 "
        "`lm_head` 包围 `compute_logits()`，sampling 不计入该模块。",
        "- 逻辑算子通过 vLLM 模型调用点上的 NVTX 范围归因，不依赖 CUDA kernel 名称。",
        "- `scenario_gpu_time_pct` 按场景内所有已关联 CUDA kernel 的 duration sum 计算，不是墙钟时间。",
        "- 完整清单和完整 SVG 保留 `phase=unattributed` 的采样/运行时 kernel；NCU 推荐只包含可被严格目标验证的 Prefill/Decode 模型 kernel。",
        "- `kernel_category` 仅由 kernel 名称启发式分类；完整 demangled name 才是权威标识。",
        "- NCU 候选分数：累计耗时 55% + 调用次数 25% + 输入/耗时可复现性 20%。",
        "- 只有一次 profile iteration 时，稳定性证据可能来自相同 launch config 的重复调用；"
        "重要结论建议使用 `profile-iters>=3` 复核。",
        "",
        "## Attention、MLP 与 LM Head 模块",
        "",
        "| Phase | Rank | Module | Scenarios | Mean phase % | Median % | Max % | Top-1 |",
        "|---|---:|---|---:|---:|---:|---:|---:|",
    ]
    for row in module_importance_rows:
        lines.append(
            f"| {row['phase']} | {row['importance_rank']} | "
            f"`{row['module']}` | {row['scenario_count']} | "
            f"{float(row['mean_phase_gpu_time_pct']):.2f} | "
            f"{float(row['median_phase_gpu_time_pct']):.2f} | "
            f"{float(row['max_phase_gpu_time_pct']):.2f} | "
            f"{row['top1_scenario_count']} |"
        )
    lines += [
        "",
        "### 每场景模块占比",
        "",
        "| Scenario | Phase | Rank | Module | Phase % | Time/iter ms | Kernel variants |",
        "|---|---|---:|---|---:|---:|---:|",
    ]
    for row in module_scenario_rows:
        lines.append(
            f"| BS={row['batch_size']}, context={row['input_len']}, "
            f"decode={row['output_len']} | {row['phase']} | "
            f"{row['module_rank']} | `{row['module']}` | "
            f"{float(row['phase_gpu_time_pct']):.2f} | "
            f"{float(row['duration_ms_per_iteration']):.6f} | "
            f"{row['kernel_variant_count']} |"
        )
    lines += [
        "",
        "## 跨场景逻辑算子重要性",
        "",
        (
            "平均值以同一 phase 的全部场景为分母；某逻辑算子在场景中未出现时按 0% "
            "计入。推荐条件：平均占比不低于 5%，或任一场景达到 15%，"
            "或至少一次成为该 phase 的第一名。"
        ),
        "",
        f"图表：`{logical_chart}`" if logical_chart else "当前采集没有逻辑算子 NVTX。",
        "",
        "| Phase | Rank | Logical operator | Scenarios | Mean phase % | Median % | Max % | Top-1 | NCU |",
        "|---|---:|---|---:|---:|---:|---:|---:|---|",
    ]
    for row in logical_importance_rows:
        lines.append(
            f"| {row['phase']} | {row['importance_rank']} | "
            f"`{row['logical_operator']}` | {row['scenario_count']} | "
            f"{float(row['mean_phase_gpu_time_pct']):.2f} | "
            f"{float(row['median_phase_gpu_time_pct']):.2f} | "
            f"{float(row['max_phase_gpu_time_pct']):.2f} | "
            f"{row['top1_scenario_count']} | "
            f"{'推荐' if row['recommended_for_ncu'] else '暂不优先'} |"
        )
    lines += [
        "",
        "### 每场景逻辑算子占比",
        "",
        "| Scenario | Phase | Rank | Logical operator | Phase % | Time/iter ms | Kernel variants |",
        "|---|---|---:|---|---:|---:|---:|",
    ]
    for row in logical_scenario_rows:
        lines.append(
            f"| BS={row['batch_size']}, context={row['input_len']}, "
            f"decode={row['output_len']} | {row['phase']} | "
            f"{row['logical_operator_rank']} | `{row['logical_operator']}` | "
            f"{float(row['phase_gpu_time_pct']):.2f} | "
            f"{float(row['duration_ms_per_iteration']):.6f} | "
            f"{row['kernel_variant_count']} |"
        )
    lines += [
        "",
        "### 逻辑算子及其 CUDA Kernel 构成",
        "",
        (
            "下表完整展开每个 NVTX 逻辑调用点。`Parent %` 是子 Kernel 在该逻辑"
            "算子内部的耗时占比，`Phase %` 是子 Kernel 在当前 Prefill/Decode "
            "阶段全部 GPU kernel duration sum 中的占比。"
        ),
        "",
        "| Scenario | Phase | Logical rank | Logical operator | Child rank | Category | CUDA Kernel | Calls/iter | Time/iter ms | Parent % | Phase % |",
        "|---|---|---:|---|---:|---|---|---:|---:|---:|---:|",
    ]
    for row in logical_kernel_rows:
        lines.append(
            f"| BS={row['batch_size']}, context={row['input_len']}, "
            f"decode={row['output_len']} | {row['phase']} | "
            f"{row['logical_operator_rank']} | "
            f"`{row['logical_operator']}` "
            f"({row['logical_operator_kernel_count']} kernels) | "
            f"{row['kernel_rank_within_logical_operator']} | "
            f"{row['kernel_category']} | "
            f"`{_shorten(str(row['kernel_demangled_name']), 120)}` | "
            f"{float(row['calls_per_iteration']):.1f} | "
            f"{float(row['duration_ms_per_iteration']):.6f} | "
            f"{float(row['logical_operator_time_pct']):.2f} | "
            f"{float(row['phase_gpu_time_pct']):.2f} |"
        )
    lines += [
        "",
        "### 逻辑算子层级图",
        "",
        "| Scenario | Phase | Logical operators | Child kernels | SVG |",
        "|---|---|---:|---:|---|",
    ]
    for row in logical_kernel_chart_rows:
        lines.append(
            f"| BS={row['batch_size']}, context={row['context_len']}, "
            f"decode={row['decode_len']} | {row['phase']} | "
            f"{row['logical_operator_count']} | {row['kernel_row_count']} | "
            f"`{row['chart']}` |"
        )
    lines += [
        "",
        "## Timeline",
        "",
        "| BS SQLite | NSYS timeline | Perfetto JSON |",
        "|---|---|---|",
    ]
    for row in timeline_rows:
        lines.append(
            f"| `{row['sqlite']}` | `{row.get('nsys_report', '')}` | "
            f"`{row.get('perfetto_json', '')}` |"
        )
    lines += [
        "",
        "`.nsys-rep` 可直接用 NVIDIA Nsight Systems 打开；只有显式请求时才导出体积更大的 Perfetto JSON。",
        "",
        "## 全部 Kernel 耗时图",
        "",
        "| Scenario | Phase | Kernel rows | Total duration/iter ms | SVG |",
        "|---|---|---:|---:|---|",
    ]
    for row in chart_rows:
        lines.append(
            f"| BS={row['batch_size']}, context={row['context_len']}, "
            f"decode={row['decode_len']} | {row['phase']} | "
            f"{row['kernel_row_count']} | "
            f"{float(row['total_duration_ms_per_iteration']):.6f} | "
            f"`{row['chart']}` |"
        )
    lines += [
        "",
        "## 推荐优先使用 NCU 分析的 Kernel",
        "",
        "| Scenario | Rank | Candidate | Category | Kernel | Time/iter ms | Scenario % | Calls/iter | Reproducibility |",
        "|---|---:|---|---|---|---:|---:|---:|---:|",
    ]
    by_scenario: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in recommendation_rows:
        by_scenario[(
            row["batch_size"],
            row["input_len"],
            row["output_len"],
            row["phase"],
        )].append(row)
    for scenario, candidates in sorted(by_scenario.items()):
        for row in candidates[:top]:
            bs, context, decode, phase = scenario
            lines.append(
                f"| BS={bs}, context={context}, decode={decode}, {phase} | "
                f"{row['priority_rank']} | `{row['candidate_id']}` | {row['kernel_category']} | "
                f"`{_shorten(str(row['kernel_short_name']), 70)}` | "
                f"{float(row['duration_ms_per_iteration']):.4f} | "
                f"{float(row['scenario_gpu_time_pct']):.2f} | "
                f"{float(row['calls_per_iteration']):.1f} | "
                f"{float(row['reproducibility_score']):.1f} |"
            )
    lines += [
        "",
        "## 全部 CUDA Kernel 统计",
        "",
        "下表不截断 kernel 行；完整名称、launch config 和每次调用仍以 CSV 为准。",
        "",
        "| Scenario | Phase | Rank | Category | Kernel | Calls/iter | Duration/iter ms | Scenario % | Config stability % |",
        "|---|---|---:|---|---|---:|---:|---:|---:|",
    ]
    for row in inventory_rows:
        lines.append(
            f"| BS={row['batch_size']}, context={row['input_len']}, "
            f"decode={row['output_len']} | {row['phase']} | "
            f"{row['priority_rank']} | {row['kernel_category']} | "
            f"`{_shorten(str(row['kernel_demangled_name']), 140)}` | "
            f"{float(row['calls_per_iteration']):.1f} | "
            f"{float(row['duration_ms_per_iteration']):.6f} | "
            f"{float(row['scenario_gpu_time_pct']):.3f} | "
            f"{float(row['dominant_launch_config_pct']):.1f} |"
        )
    lines += [
        "",
        "## 解析覆盖",
        "",
        "| SQLite | Scenarios | All kernels | Scenario-correlated | Unattributed |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in parse_stats:
        lines.append(
            f"| `{row['sqlite']}` | {row['scenario_count']} | "
            f"{row['sqlite_kernel_count']} | {row['scenario_correlated_kernel_count']} | "
            f"{row['unattributed_kernel_count']} |"
        )
    lines += [
        "",
        "## 输出",
        "",
        "- `kernel_instances.csv`：每一次 CUDA kernel launch 及其场景、phase、category、launch config。",
        "- `kernel_inventory.csv`：按场景/phase/category/kernel 聚合的全部清单。",
        "- `module_scenarios.csv`：逐场景的 Attention、MLP、LM Head 模块耗时、阶段占比和 kernel 变体。",
        "- `module_importance.csv`：跨场景模块平均/中位/最大阶段占比。",
        "- `logical_operator_scenarios.csv`：每个场景中逻辑算子的耗时、占比和实际 kernel 变体。",
        "- `logical_operator_kernels.csv`：逐场景展开每个逻辑算子实际由哪些 CUDA kernel 构成，以及各子 kernel 的调用次数、耗时、父级占比和阶段占比。",
        "- `logical_operator_importance.csv`：跨场景平均/中位/最大占比及 NCU 推荐。",
        "- `charts/logical_operator_importance.svg`：跨场景逻辑算子重要性图。",
        "- `charts/*_logical_operator_kernels.svg`：每个场景/phase 的“逻辑算子 → CUDA kernel”层级图。",
        "- `charts/*_all_kernels.svg`：每个场景/phase 的全部 kernel 耗时图，不合并为 Other。",
        "- `kernel_recommendations.csv`：仅 Prefill/Decode 的 NCU 优先候选。",
        "- `timeline_artifacts.csv`：SQLite、NSYS report 和可选 Perfetto JSON 的索引。",
        "- `validation.json`：场景 metadata、profile iteration、report/SQLite 完整性硬门控。",
        "- `../scenario_status.json`：每个 NSYS 场景的显存稳定窗口、重试次数、最终状态和失败日志。",
        "",
        "研究具体 CUDA 实现时选择 `candidate_id` 并调用 `ProfileSelectedKernel`；"
        "比较同一模型算子随 shape 的硬件行为时选择 `logical_operator`，"
        "由逻辑算子 NCU 流程通过 NVTX 锁定调用点，并允许每个场景自动选择实际 kernel。"
        "NCU replay duration 不可当作正常推理延迟。",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def analyze_result_dir(
    result_dir: Path,
    *,
    output_dir: Path | None = None,
    top: int = 20,
    export_perfetto: bool = False,
) -> dict[str, Any]:
    result_dir = result_dir.expanduser().resolve()
    output_dir = (
        output_dir.expanduser().resolve()
        if output_dir is not None
        else result_dir / "kernel_analysis"
    )
    sqlite_paths = sorted((result_dir / "nsys").glob("*.sqlite"))
    if not sqlite_paths:
        raise RuntimeError(f"没有发现 detailed-kernel NSYS SQLite：{result_dir / 'nsys'}")
    manifest_path = result_dir / "manifest.json"
    if not manifest_path.is_file():
        raise RuntimeError(f"缺少 detailed-kernel manifest：{manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("design") != "detailed_kernel_nsys_v1":
        raise RuntimeError(
            f"不是独立 detailed-kernel 结果：design={manifest.get('design')}"
        )
    model = Path(str(manifest.get("model") or result_dir.name)).name
    assignments = list(manifest.get("assignments") or [])
    if not assignments:
        raise RuntimeError("detailed-kernel manifest 没有 assignments")
    expected_traces = {str(row["trace_name"]) for row in assignments}
    actual_traces = {path.stem for path in sqlite_paths}
    if actual_traces != expected_traces:
        raise RuntimeError(
            "NSYS SQLite 与 manifest assignments 不一致："
            f"missing={sorted(expected_traces - actual_traces)}, "
            f"extra={sorted(actual_traces - expected_traces)}"
        )
    expected_profile_iters = int(manifest.get("profile_iters") or 0)
    instrumentation_contract = str(
        manifest.get("instrumentation_contract") or ""
    )
    if expected_profile_iters < 1:
        raise RuntimeError("manifest.profile_iters 必须 >=1")
    workload_validation: list[dict[str, Any]] = []
    for assignment in assignments:
        trace = str(assignment["trace_name"])
        report_path = result_dir / "nsys" / f"{trace}.nsys-rep"
        raw_path = result_dir / "raw" / f"{trace}.json"
        if not report_path.is_file() or not raw_path.is_file():
            raise RuntimeError(
                f"场景 {trace} 缺少 .nsys-rep 或 workload JSON"
            )
        payload = json.loads(raw_path.read_text(encoding="utf-8"))
        valid = (
            payload.get("status") == "completed"
            and payload.get("design") == "detailed_kernel_nsys_v1"
            and str(payload.get("instrumentation_contract") or "")
            == instrumentation_contract
            and int(payload.get("batch_size", -1))
            == int(assignment["batch_size"])
            and int(payload.get("context_len", -1))
            == int(assignment["context_len"])
            and int(payload.get("decode_len", -1))
            == int(assignment["decode_len"])
            and int(payload.get("profile_iters", -1)) == expected_profile_iters
            and len(payload.get("records") or []) == expected_profile_iters
        )
        if not valid:
            raise RuntimeError(f"场景 workload metadata 校验失败：{raw_path}")
        workload_validation.append({
            "trace_name": trace,
            "metadata": str(raw_path),
            "nsys_report": str(report_path),
            "passed": True,
        })
    gpu_by_trace = {
        str(row["trace_name"]): int(row["gpu"])
        for row in manifest.get("assignments", [])
        if "trace_name" in row and "gpu" in row
    }

    instances: list[dict[str, Any]] = []
    parse_stats: list[dict[str, Any]] = []
    timeline_rows: list[dict[str, Any]] = []
    for sqlite_path in sqlite_paths:
        rows, stats = parse_sqlite(
            sqlite_path,
            model=model,
            gpu=gpu_by_trace.get(sqlite_path.stem, -1),
        )
        if stats["scenario_count"] != expected_profile_iters:
            raise RuntimeError(
                f"{sqlite_path} scenario NVTX 数={stats['scenario_count']}，"
                f"预期 profile_iters={expected_profile_iters}"
            )
        instances.extend(rows)
        parse_stats.append({"sqlite": str(sqlite_path), **stats})
        report_path = sqlite_path.with_suffix(".nsys-rep")
        timeline: dict[str, Any] = {
            "sqlite": str(sqlite_path),
            "nsys_report": str(report_path) if report_path.is_file() else "",
            "perfetto_json": "",
        }
        if export_perfetto:
            from nsys_sqlite_to_perfetto import convert

            perfetto_path = output_dir / "timeline" / f"{sqlite_path.stem}.perfetto.json"
            convert(sqlite_path, perfetto_path)
            timeline["perfetto_json"] = str(perfetto_path)
        timeline_rows.append(timeline)
    if not instances:
        raise RuntimeError("NSYS SQLite 中没有关联到 detailed_scenario 场景的 CUDA kernel")
    if instrumentation_contract == "attention_mlp_lm_head_v2":
        if not any(row.get("module") == "lm_head" for row in instances):
            raise RuntimeError("新采集缺少 lm_head module NVTX 归因")
        if not any(
            row.get("logical_operator") == "lm_head" for row in instances
        ):
            raise RuntimeError("新采集缺少 lm_head logical-operator NVTX 归因")
    inventory = aggregate_instances(instances)
    module_scenarios, module_importance = aggregate_modules(instances)
    logical_scenarios, logical_importance = aggregate_logical_operators(instances)
    logical_kernels = aggregate_logical_operator_kernels(
        instances, logical_scenarios
    )
    recommendations = sorted(
        (
            row
            for row in inventory
            if row["phase"] in {"prefill", "decode"}
        ),
        key=lambda row: (
            int(row["batch_size"]),
            int(row["input_len"]),
            int(row["output_len"]),
            str(row["phase"]),
            int(row["priority_rank"]),
        ),
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    chart_rows = write_all_kernel_charts(output_dir, inventory)
    logical_chart = write_logical_operator_chart(
        output_dir, logical_importance
    )
    logical_kernel_chart_rows = write_logical_operator_kernel_charts(
        output_dir, logical_kernels
    )
    write_csv(output_dir / "kernel_instances.csv", instances)
    write_csv(output_dir / "kernel_inventory.csv", inventory)
    write_csv(output_dir / "kernel_recommendations.csv", recommendations)
    write_csv(output_dir / "module_scenarios.csv", module_scenarios)
    write_csv(output_dir / "module_importance.csv", module_importance)
    write_csv(
        output_dir / "logical_operator_scenarios.csv", logical_scenarios
    )
    write_csv(
        output_dir / "logical_operator_importance.csv", logical_importance
    )
    write_csv(
        output_dir / "logical_operator_kernels.csv", logical_kernels
    )
    write_csv(output_dir / "timeline_artifacts.csv", timeline_rows)
    write_csv(output_dir / "chart_artifacts.csv", chart_rows)
    write_csv(
        output_dir / "logical_operator_chart_artifacts.csv",
        logical_kernel_chart_rows,
    )
    validation = {
        "design": "detailed_kernel_nsys_validation_v1",
        "passed": True,
        "usable_for_kernel_selection": True,
        "result_dir": str(result_dir),
        "profile_iters": expected_profile_iters,
        "scenario_count": len(assignments),
        "workloads": workload_validation,
        "sqlite_parse": parse_stats,
        "kernel_instance_count": len(instances),
        "kernel_inventory_row_count": len(inventory),
        "recommendation_row_count": len(recommendations),
        "module_scenario_row_count": len(module_scenarios),
        "module_importance_row_count": len(module_importance),
        "logical_operator_scenario_row_count": len(logical_scenarios),
        "logical_operator_importance_row_count": len(logical_importance),
        "logical_operator_kernel_row_count": len(logical_kernels),
        "logical_operator_ranges_present": any(
            int(row.get("logical_range_count", 0)) > 0 for row in parse_stats
        ),
    }
    (output_dir / "validation.json").write_text(
        json.dumps(validation, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    write_report(
        output_dir / "kernel_inventory_report.md",
        result_dir=result_dir,
        inventory_rows=inventory,
        recommendation_rows=recommendations,
        parse_stats=parse_stats,
        timeline_rows=timeline_rows,
        chart_rows=chart_rows,
        module_scenario_rows=module_scenarios,
        module_importance_rows=module_importance,
        logical_scenario_rows=logical_scenarios,
        logical_importance_rows=logical_importance,
        logical_kernel_rows=logical_kernels,
        logical_kernel_chart_rows=logical_kernel_chart_rows,
        logical_chart=logical_chart,
        top=max(1, top),
    )
    return {
        "result_dir": str(result_dir),
        "output_dir": str(output_dir),
        "kernel_instance_count": len(instances),
        "inventory_row_count": len(inventory),
        "recommendation_row_count": len(recommendations),
        "module_scenario_row_count": len(module_scenarios),
        "module_importance_row_count": len(module_importance),
        "logical_operator_scenario_row_count": len(logical_scenarios),
        "logical_operator_importance_row_count": len(logical_importance),
        "logical_operator_kernel_row_count": len(logical_kernels),
        "scenario_count": len({
            (
                row["batch_size"],
                row["input_len"],
                row["output_len"],
                row["profile_iter"],
            )
            for row in instances
        }),
        "report": str(output_dir / "kernel_inventory_report.md"),
        "recommendations": str(output_dir / "kernel_recommendations.csv"),
        "module_scenarios": str(output_dir / "module_scenarios.csv"),
        "module_importance": str(output_dir / "module_importance.csv"),
        "logical_operator_importance": str(
            output_dir / "logical_operator_importance.csv"
        ),
        "logical_operator_kernels": str(
            output_dir / "logical_operator_kernels.csv"
        ),
        "validation": str(output_dir / "validation.json"),
    }


def main() -> int:
    args = parse_args()
    result = analyze_result_dir(
        args.result_dir,
        output_dir=args.output_dir,
        top=args.top,
        export_perfetto=args.export_perfetto,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
