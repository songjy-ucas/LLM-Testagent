#!/usr/bin/env python3
"""Summarize selected-kernel NCU reports by the four requested NCU sections."""

from __future__ import annotations

import argparse
import csv
import html
import json
import re
from pathlib import Path
from typing import Any, Iterable

from ncu_metrics import optional_number, scheduler_execution_fields


SUMMARY_METRICS: dict[str, tuple[str, ...]] = {
    "duration_ns": ("gpu__time_duration.sum",),
    "sol_compute_pct": (
        "sm__throughput.avg.pct_of_peak_sustained_elapsed",
        "gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed",
    ),
    "sol_memory_pct": (
        "dram__throughput.avg.pct_of_peak_sustained_elapsed",
        "gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed",
        "gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed",
    ),
    "sm_throughput_pct": (
        "sm__throughput.avg.pct_of_peak_sustained_elapsed",
    ),
    "dram_throughput_pct": (
        "dram__throughput.avg.pct_of_peak_sustained_elapsed",
        "gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed",
    ),
    "dram_bandwidth_bytes_s": (
        "dram__bytes.sum.per_second",
        "dram__bytes.avg.per_second",
    ),
    "dram_read_bytes": ("dram__bytes_read.sum",),
    "dram_write_bytes": ("dram__bytes_write.sum",),
    "l2_bytes": ("lts__t_bytes.sum",),
    "l1_bytes": ("l1tex__t_bytes.sum",),
    "l2_hit_rate_pct": (
        "lts__t_sector_hit_rate.pct",
        "lts__t_sector_hit_rate.avg.pct",
    ),
    "l1_hit_rate_pct": (
        "l1tex__t_sector_hit_rate.pct",
        "l1tex__t_sector_hit_rate.avg.pct",
    ),
    "tensor_active_pct": (
        "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed",
    ),
    "tensor_instructions": ("smsp__inst_executed_pipe_tensor.sum",),
    "achieved_occupancy_pct": (
        "sm__warps_active.avg.pct_of_peak_sustained_active",
        "sm__warps_active.avg.pct_of_peak_sustained_elapsed",
    ),
    "theoretical_occupancy_pct": (
        "sm__maximum_warps_per_active_cycle_pct",
        "launch__occupancy_per_block_size",
    ),
    "registers_per_thread": (
        "launch__registers_per_thread",
        "launch__registers_per_thread_allocated",
    ),
    "shared_memory_bytes": (
        "launch__shared_mem_per_block",
        "launch__shared_mem_per_block_allocated",
    ),
    "waves_per_sm": ("launch__waves_per_multiprocessor",),
}

SUM_KEYS = {
    "duration_ns",
    "dram_read_bytes",
    "dram_write_bytes",
    "l2_bytes",
    "l1_bytes",
    "tensor_instructions",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "读取 kernel_ncu 中的 NCU raw CSV，汇总 Speed Of Light、Memory "
            "Workload Analysis、Compute Workload Analysis 和 Occupancy"
        )
    )
    parser.add_argument("--result-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--include-partial",
        action="store_true",
        help="同时纳入未覆盖全部四个 section 的旧 raw CSV（默认排除）",
    )
    return parser.parse_args()


def _raw_table(path: Path) -> tuple[list[dict[str, str]], dict[str, str]]:
    lines = [
        line for line in path.read_text(encoding="utf-8", errors="replace").splitlines()
        if line.startswith('"')
    ]
    if len(lines) < 2:
        return [], {}
    parsed = list(csv.reader(lines))
    header = parsed[0]
    units = dict(zip(header, parsed[1])) if len(parsed) > 1 else {}
    rows = [
        dict(zip(header, values))
        for values in parsed[2:]
        if values and values[0].strip()
    ]
    return rows, units


def _scenario(path: Path) -> dict[str, Any]:
    match = re.fullmatch(
        r"(prefill|decode)_bs(\d+)_ctx(\d+)_prior(\d+)_raw\.csv", path.name
    )
    if not match:
        return {
            "phase": "unknown",
            "batch_size": "",
            "context_len": "",
            "prior_decode_tokens": "",
        }
    phase, batch, context, prior = match.groups()
    return {
        "phase": phase,
        "batch_size": int(batch),
        "context_len": int(context),
        "prior_decode_tokens": int(prior),
    }


def _first_metric(
    rows: list[dict[str, str]], candidates: Iterable[str], *, sum_values: bool
) -> tuple[float | None, str]:
    for metric in candidates:
        values = [
            value
            for value in (optional_number(row.get(metric)) for row in rows)
            if value is not None
        ]
        if values:
            return (sum(values) if sum_values else sum(values) / len(values)), metric
    return None, ""


def _classify_metric(name: str) -> str:
    if (
        "occupancy" in name
        or "warps_active" in name
        or "maximum_warps" in name
        or name.startswith("launch__")
    ):
        return "Occupancy"
    if name.startswith(("dram__", "lts__", "l1tex__", "memory__")):
        return "Memory Workload Analysis"
    if (
        name.startswith(("sm__", "smsp__"))
        and any(token in name for token in ("pipe_", "inst_", "throughput"))
    ):
        return "Compute Workload Analysis"
    if name.startswith("gpu__") or name in {
        "sm__throughput.avg.pct_of_peak_sustained_elapsed",
        "dram__throughput.avg.pct_of_peak_sustained_elapsed",
    }:
        return "Speed Of Light"
    return "Supporting / Launch"


def _section_coverage(rows: list[dict[str, str]]) -> dict[str, bool]:
    fields = set(rows[0]) if rows else set()
    return {
        "Speed Of Light": (
            "sm__throughput.avg.pct_of_peak_sustained_elapsed" in fields
            and (
                "gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed" in fields
                or "dram__throughput.avg.pct_of_peak_sustained_elapsed" in fields
            )
        ),
        "Memory Workload Analysis": (
            "l1tex__t_sector_hit_rate.pct" in fields
            and "lts__t_sector_hit_rate.pct" in fields
        ),
        "Compute Workload Analysis": (
            "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed"
            in fields
        ),
        "Occupancy": (
            "sm__warps_active.avg.pct_of_peak_sustained_active" in fields
            and "sm__maximum_warps_per_active_cycle_pct" in fields
        ),
    }


def _fmt(value: Any, digits: int = 2) -> str:
    if value is None or value == "":
        return "N/A"
    return f"{float(value):.{digits}f}"


def _json_int_list(value: Any) -> list[int]:
    if isinstance(value, list):
        return [int(item) for item in value]
    if not value:
        return []
    try:
        parsed = json.loads(str(value))
    except (json.JSONDecodeError, TypeError, ValueError):
        return []
    return [int(item) for item in parsed] if isinstance(parsed, list) else []


def _scheduler_execution_lines(row: dict[str, Any]) -> list[str]:
    if not row.get("execution_metadata_available"):
        return [
            "- 调度执行：缺少该场景的 workload metadata，无法判断是否发生 scheduler 拆分。"
        ]

    logical_batch = int(row["logical_batch_size"])
    forward_count = int(row["profiled_forward_count"])
    actual_batches = _json_int_list(row.get("actual_batch_sizes_per_forward"))
    actual_tokens = _json_int_list(row.get("actual_tokens_per_forward"))
    token_budget = int(row.get("effective_max_num_batched_tokens") or 0)
    logical_tokens = int(row.get("logical_token_count") or 0)
    launches = int(row.get("launch_rows") or 0)
    split = bool(row.get("scheduler_split"))

    if split:
        execution = (
            f"- 调度执行：逻辑 Batch={logical_batch}，vLLM 实际拆为 "
            f"{forward_count} 个 scheduler forward；每个 forward 的实际 "
            f"Batch={actual_batches}，tokens={actual_tokens}。"
        )
    else:
        execution = (
            f"- 调度执行：逻辑 Batch={logical_batch}，实际为单个 scheduler "
            f"forward；实际 Batch={actual_batches}，tokens={actual_tokens}。"
        )

    lines = [execution]
    reason = str(row.get("scheduler_split_reason") or "")
    if reason == "logical_prefill_tokens_exceed_max_num_batched_tokens":
        lines.append(
            f"- 拆分原因：逻辑 Prefill 共 {logical_tokens} tokens，超过实际生效的 "
            f"`max_num_batched_tokens={token_budget}`。"
        )
    elif split:
        lines.append(
            "- 拆分原因：workload 观察到 scheduler 产生多个 forward；"
            "该场景不是一次单独的完整逻辑 Batch kernel launch。"
        )
    elif token_budget:
        lines.append(
            f"- Token 预算：逻辑 token 数={logical_tokens}，实际生效的 "
            f"`max_num_batched_tokens={token_budget}`，未发生拆分。"
        )
    lines.append(
        f"- NCU 聚合口径：覆盖 {forward_count} 个 scheduler forward、"
        f"{launches} 个 CUDA kernel launch；duration、bytes、instructions 等"
        "可加计数器求和，吞吐率/利用率等百分比计数器按 launch 求均值。"
    )
    return lines


def _bottleneck(row: dict[str, Any]) -> str:
    compute = row.get("sm_throughput_pct")
    memory = row.get("dram_throughput_pct")
    occupancy = row.get("achieved_occupancy_pct")
    if compute is None or memory is None:
        return "关键 Speed Of Light 指标缺失，无法判定"
    if max(compute, memory) < 35:
        if occupancy is not None and occupancy < 35:
            return "低利用率且低占用率，优先检查并行度、launch 规模和资源限制"
        return "计算与显存吞吐均低，可能受短 kernel、依赖或 latency 限制"
    if memory >= compute + 10:
        return "显存吞吐压力更高，偏 memory-bound"
    if compute >= memory + 10:
        return "SM 吞吐压力更高，偏 compute-bound"
    return "计算与显存吞吐接近，呈混合瓶颈"


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    fields: list[str] = []
    for row in rows:
        for field in row:
            if field not in fields:
                fields.append(field)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _write_svg(path: Path, rows: list[dict[str, Any]]) -> None:
    metrics = [
        ("sm_throughput_pct", "SM throughput"),
        ("dram_throughput_pct", "DRAM throughput"),
        ("tensor_active_pct", "Tensor active"),
        ("achieved_occupancy_pct", "Achieved occupancy"),
    ]
    width = 1040
    group_height = 155
    height = 100 + max(1, len(rows)) * group_height
    left, chart_width = 230, 740
    colors = ["#2563eb", "#0f766e", "#7c3aed", "#d97706"]
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">',
        '<rect width="100%" height="100%" fill="#fff"/>',
        '<style>text{font-family:Arial,sans-serif;fill:#172033}.title{font-size:22px;font-weight:700}.label{font-size:13px}.value{font-size:12px;fill:#334155}.grid{stroke:#dbe3ee;stroke-width:1}</style>',
        '<text class="title" x="28" y="34">NCU 硬件指标概览</text>',
    ]
    for tick in range(0, 101, 20):
        x = left + chart_width * tick / 100
        parts.append(f'<line class="grid" x1="{x}" y1="58" x2="{x}" y2="{height - 30}"/>')
        parts.append(f'<text class="value" x="{x - 7}" y="54">{tick}%</text>')
    for group, row in enumerate(rows):
        y0 = 78 + group * group_height
        scenario = (
            f"{row['phase']} | BS={row['batch_size']} | ctx={row['context_len']} | "
            f"prior={row['prior_decode_tokens']}"
        )
        if row.get("scheduler_split"):
            scenario += f" | forwards={row.get('profiled_forward_count')}"
        kernel = str(row["kernel_name"])
        if len(kernel) > 72:
            kernel = kernel[:69] + "..."
        parts.append(f'<text class="label" x="28" y="{y0}">{html.escape(scenario)}</text>')
        parts.append(f'<text class="value" x="28" y="{y0 + 17}">{html.escape(kernel)}</text>')
        for index, ((key, label), color) in enumerate(zip(metrics, colors)):
            y = y0 + 31 + index * 23
            value = row.get(key)
            parts.append(f'<text class="value" x="28" y="{y + 11}">{label}</text>')
            if value is None:
                parts.append(f'<text class="value" x="{left + 5}" y="{y + 11}">N/A</text>')
            else:
                bar_width = chart_width * min(max(float(value), 0), 100) / 100
                parts.append(
                    f'<rect x="{left}" y="{y}" width="{bar_width}" height="15" '
                    f'rx="3" fill="{color}"/>'
                )
                parts.append(
                    f'<text class="value" x="{left + bar_width + 6}" y="{y + 12}">'
                    f'{float(value):.2f}%</text>'
                )
    parts.append("</svg>")
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")


def main() -> int:
    args = parse_args()
    result_dir = args.result_dir.expanduser().resolve()
    kernel_ncu = result_dir / "kernel_ncu"
    if not kernel_ncu.is_dir():
        raise SystemExit(f"缺少 kernel_ncu：{kernel_ncu}")
    output_dir = (
        args.output_dir.expanduser().resolve()
        if args.output_dir
        else kernel_ncu / "analysis"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    summaries: list[dict[str, Any]] = []
    all_metrics: list[dict[str, Any]] = []
    excluded_partial: list[str] = []
    for raw_path in sorted(kernel_ncu.glob("*/csv/*_raw.csv")):
        rows, units = _raw_table(raw_path)
        if not rows:
            continue
        coverage = _section_coverage(rows)
        if not all(coverage.values()) and not args.include_partial:
            excluded_partial.append(str(raw_path))
            continue
        kernel_root = raw_path.parent.parent
        manifest_path = kernel_root / "manifest.json"
        manifest = (
            json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest_path.is_file()
            else {}
        )
        current: dict[str, Any] = {
            "candidate_id": manifest.get("candidate_id", ""),
            "kernel_name": manifest.get("kernel_name") or rows[0].get("Kernel Name", ""),
            **_scenario(raw_path),
            "launch_rows": len(rows),
            "raw_csv": str(raw_path),
            "all_four_sections_present": all(coverage.values()),
        }
        metadata_path = (
            kernel_root
            / "metadata"
            / raw_path.name.removesuffix("_raw.csv")
        ).with_suffix(".json")
        metadata = (
            json.loads(metadata_path.read_text(encoding="utf-8"))
            if metadata_path.is_file()
            else {}
        )
        current.update(scheduler_execution_fields(
            metadata,
            phase=str(current["phase"]),
            logical_batch_size=int(current["batch_size"]),
            context_len=int(current["context_len"]),
        ))
        current["metadata"] = str(metadata_path) if metadata_path.is_file() else ""
        current["configured_max_num_batched_tokens"] = int(
            manifest.get("max_num_batched_tokens") or 0
        )
        for key, candidates in SUMMARY_METRICS.items():
            value, source = _first_metric(
                rows, candidates, sum_values=key in SUM_KEYS
            )
            current[key] = value
            current[f"{key}_source"] = source
        current["duration_us"] = (
            current["duration_ns"] / 1e3
            if current.get("duration_ns") is not None
            else None
        )
        read_bytes = current.get("dram_read_bytes")
        write_bytes = current.get("dram_write_bytes")
        current["dram_total_bytes"] = (
            read_bytes + write_bytes
            if read_bytes is not None and write_bytes is not None
            else (
                current["dram_bandwidth_bytes_s"] * current["duration_ns"] / 1e9
                if current.get("dram_bandwidth_bytes_s") is not None
                and current.get("duration_ns") is not None
                else None
            )
        )
        current["occupancy_gap_pct_points"] = (
            current["theoretical_occupancy_pct"] - current["achieved_occupancy_pct"]
            if current.get("theoretical_occupancy_pct") is not None
            and current.get("achieved_occupancy_pct") is not None
            else None
        )
        current["bottleneck_assessment"] = _bottleneck(current)
        summaries.append(current)

        ignored = {
            "ID", "Process ID", "Process Name", "Host Name", "Kernel Name",
            "Context", "Stream", "Block Size", "Grid Size", "Device", "CC",
        }
        for metric in rows[0]:
            if metric in ignored:
                continue
            values = [
                value
                for value in (optional_number(row.get(metric)) for row in rows)
                if value is not None
            ]
            if not values:
                continue
            all_metrics.append({
                "candidate_id": current["candidate_id"],
                "kernel_name": current["kernel_name"],
                "phase": current["phase"],
                "batch_size": current["batch_size"],
                "context_len": current["context_len"],
                "prior_decode_tokens": current["prior_decode_tokens"],
                "logical_batch_size": current["logical_batch_size"],
                "profiled_forward_count": current["profiled_forward_count"],
                "scheduler_split": current["scheduler_split"],
                "actual_batch_sizes_per_forward": current[
                    "actual_batch_sizes_per_forward"
                ],
                "actual_tokens_per_forward": current[
                    "actual_tokens_per_forward"
                ],
                "metrics_aggregation_scope": current[
                    "metrics_aggregation_scope"
                ],
                "section": _classify_metric(metric),
                "metric": metric,
                "unit": units.get(metric, ""),
                "aggregation": "sum" if metric.endswith(".sum") else "mean",
                "value": sum(values) if metric.endswith(".sum") else sum(values) / len(values),
            })

    if not summaries:
        raise SystemExit("kernel_ncu 中没有可分析的 *_raw.csv")
    summaries.sort(
        key=lambda row: (
            str(row["phase"]),
            int(row["batch_size"]),
            int(row["context_len"]),
            int(row["prior_decode_tokens"]),
            str(row["kernel_name"]),
        )
    )
    _write_csv(output_dir / "selected_kernel_hardware_summary.csv", summaries)
    _write_csv(output_dir / "selected_kernel_all_metrics.csv", all_metrics)
    _write_svg(output_dir / "selected_kernel_hardware_overview.svg", summaries)

    lines = [
        "# NCU 硬件计数器分析报告",
        "",
        "## 数据边界",
        "",
        "- 只读取 `kernel_ncu/*/csv/*_raw.csv`，不调用旧 analysis 程序。",
        "- 百分比来自 NCU 对应 section 的硬件计数器；NCU replay duration 不是正常服务延迟。",
        "- `N/A` 表示报告没有采集该指标，不会被当作 0。",
        (
            "- 若完整 section 仅提供 DRAM bytes/s 而不提供 read/write bytes，"
            "total bytes 按 NCU measured bandwidth × NCU duration 推导。"
        ),
        (
            f"- 默认只分析四个 section 都齐全的报告；本次排除 "
            f"{len(excluded_partial)} 个旧版/不完整 raw CSV。"
        ),
        "",
        "## 汇总结论",
        "",
    ]
    for row in summaries:
        lines.extend([
            (
                f"### {row['phase']} | BS={row['batch_size']} | "
                f"context={row['context_len']} | prior={row['prior_decode_tokens']}"
            ),
            "",
            f"- Kernel：`{row['kernel_name']}`",
            *_scheduler_execution_lines(row),
            f"- Speed Of Light：SM {_fmt(row.get('sm_throughput_pct'))}%，"
            f"DRAM {_fmt(row.get('dram_throughput_pct'))}%。",
            f"- Memory Workload Analysis：DRAM read "
            f"{_fmt((row.get('dram_read_bytes') or 0) / 1e6 if row.get('dram_read_bytes') is not None else None)} MB，"
            f"write {_fmt((row.get('dram_write_bytes') or 0) / 1e6 if row.get('dram_write_bytes') is not None else None)} MB，"
            f"total {_fmt((row.get('dram_total_bytes') or 0) / 1e6 if row.get('dram_total_bytes') is not None else None)} MB，"
            f"bandwidth {_fmt((row.get('dram_bandwidth_bytes_s') or 0) / 1e9 if row.get('dram_bandwidth_bytes_s') is not None else None)} GB/s，"
            f"L1 hit {_fmt(row.get('l1_hit_rate_pct'))}%，"
            f"L2 hit {_fmt(row.get('l2_hit_rate_pct'))}%。",
            f"- Compute Workload Analysis：Tensor pipe active "
            f"{_fmt(row.get('tensor_active_pct'))}%，tensor instructions "
            f"{_fmt(row.get('tensor_instructions'), 0)}。",
            f"- Occupancy：achieved {_fmt(row.get('achieved_occupancy_pct'))}%，"
            f"theoretical {_fmt(row.get('theoretical_occupancy_pct'))}%，"
            f"gap {_fmt(row.get('occupancy_gap_pct_points'))} percentage points。",
            f"- 判断：{row['bottleneck_assessment']}。",
            "",
        ])
    lines.extend([
        "## 输出文件",
        "",
        "- `selected_kernel_hardware_summary.csv`：四类重点指标与瓶颈判断。",
        "- `selected_kernel_all_metrics.csv`：报告中全部可数值化指标的长表。",
        "- `selected_kernel_hardware_overview.svg`：可比较百分比指标概览。",
        "",
    ])
    (output_dir / "selected_kernel_analysis.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )
    print(json.dumps({
        "result_dir": str(result_dir),
        "output_dir": str(output_dir),
        "scenario_count": len(summaries),
        "numeric_metric_rows": len(all_metrics),
        "excluded_partial_raw_csv": len(excluded_partial),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
