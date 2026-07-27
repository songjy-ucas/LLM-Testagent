#!/usr/bin/env python3
"""Analyze metadata-validated strict NCU phase/module results."""

from __future__ import annotations

import argparse
import csv
import html
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from profile_host_gpu import DEFAULT_MODEL_ROOT, DEFAULT_RESULTS_ROOT, discover_models, resolve_model, safe_name


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="分析 strict NCU summary/kernels，生成 MoE operator 级报告")
    parser.add_argument("--model-root", type=Path, default=DEFAULT_MODEL_ROOT)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    parser.add_argument("--result-dir", type=Path)
    parser.add_argument("--include", default="")
    parser.add_argument("--exclude", default="")
    return parser.parse_args()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def number(row: dict[str, Any], key: str) -> float:
    value = row.get(key, 0)
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def resolve_result_dir(args: argparse.Namespace) -> Path:
    if args.result_dir:
        return args.result_dir.resolve()
    models = discover_models(args.model_root, args.include, args.exclude)
    model = resolve_model(args.model_dir, models)
    if model is None:
        raise SystemExit("未选择模型")
    return args.results_root / f"single_model_{safe_name(model)}_module_test"


def role_summary(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, int, str], dict[str, float]] = defaultdict(lambda: defaultdict(float))  # type: ignore[arg-type]
    counts: dict[tuple[str, str, int, str], int] = defaultdict(int)
    for row in rows:
        key = (
            str(row.get("phase", "")),
            str(row.get("module", "")),
            int(float(row.get("batch_size", 0) or 0)),
            str(row.get("moe_kernel_role", "other") or "other"),
        )
        counts[key] += 1
        grouped[key]["duration_ns"] += number(row, "duration_ns")
        grouped[key]["dram_read_bytes"] += number(row, "dram_read_bytes")
        grouped[key]["dram_write_bytes"] += number(row, "dram_write_bytes")
        grouped[key]["l2_bytes"] += number(row, "l2_bytes")
        grouped[key]["tensor_instructions"] += number(row, "tensor_instructions")
    output: list[dict[str, Any]] = []
    for (phase, module, batch_size, role), values in sorted(grouped.items()):
        dram_total = values["dram_read_bytes"] + values["dram_write_bytes"]
        output.append({
            "phase": phase,
            "module": module,
            "batch_size": batch_size,
            "moe_kernel_role": role,
            "kernel_count": counts[(phase, module, batch_size, role)],
            "duration_ms": values["duration_ns"] / 1e6,
            "dram_total_bytes": dram_total,
            "l2_bytes": values["l2_bytes"],
            "tensor_instructions": values["tensor_instructions"],
            "effective_dram_gb_s": dram_total / values["duration_ns"] if values["duration_ns"] else 0.0,
        })
    return output


def write_role_svg(path: Path, rows: list[dict[str, Any]]) -> None:
    selected = [row for row in rows if float(row["duration_ms"]) > 0]
    if not selected:
        return
    labels = [
        f"{row['phase']}/{row['module']}/BS{row['batch_size']}/{row['moe_kernel_role']}"
        for row in selected
    ]
    values = [float(row["duration_ms"]) for row in selected]
    width = 1280
    row_h = 28
    height = max(220, 90 + len(selected) * row_h)
    left = 360
    right = 80
    max_value = max(values) or 1.0
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="{width/2}" y="36" text-anchor="middle" font-family="sans-serif" font-size="22" font-weight="bold">Strict NCU Kernel Role Duration</text>',
    ]
    for index, (label, value) in enumerate(zip(labels, values)):
        y = 72 + index * row_h
        bar_w = (width - left - right) * value / max_value
        parts.append(f'<text x="{left-12}" y="{y+15}" text-anchor="end" font-family="sans-serif" font-size="12">{html.escape(label)}</text>')
        parts.append(f'<rect x="{left}" y="{y}" width="{bar_w:.2f}" height="18" fill="#6a1b9a"/>')
        parts.append(f'<text x="{left+bar_w+6:.2f}" y="{y+14}" font-family="sans-serif" font-size="12">{value:.3f} ms</text>')
    parts.append("</svg>")
    path.write_text("\n".join(parts), encoding="utf-8")


def write_report(path: Path, result_dir: Path, summary: list[dict[str, str]], roles: list[dict[str, Any]]) -> None:
    modules = sorted({row.get("module", "") for row in summary})
    phases = sorted({row.get("phase", "") for row in summary})
    batches = sorted({int(float(row.get("batch_size", 0) or 0)) for row in summary})
    total_duration = sum(number(row, "duration_ms") for row in summary)
    total_dram = sum(number(row, "dram_total_bytes") for row in summary)
    lines = [
        f"# {result_dir.name} Strict NCU 分析报告",
        "",
        "## 分析范围",
        "",
        f"- 输入 summary：`{result_dir / 'ncu_strict_phase_summary.csv'}`。",
        f"- 输入 kernels：`{result_dir / 'ncu_strict_phase_kernels.csv'}`。",
        f"- phase：`{', '.join(phases)}`；module：`{', '.join(modules)}`；BS：`{batches}`。",
        "- 本报告只使用 metadata-validated strict NCU 结果；NCU replay duration 不等同于正常推理延迟。",
        "- 对 MoE，`moe_kernel_role` 是基于 kernel name 的启发式分类，用于提示 router/dispatch/combine/expert_compute 证据位置，关键结论仍建议人工复核 kernel 名。",
        "",
        "## 总览",
        "",
        f"- NCU target 行数：{len(summary)}。",
        f"- kernel 明细角色行数：{len(roles)}。",
        f"- 所有 target duration 合计：{total_duration:.3f} ms。",
        f"- 所有 target DRAM bytes 合计：{total_dram / 1e9:.3f} GB。",
        "",
        "## 模块级摘要",
        "",
        "| Phase | Module | BS | Kernels | Duration ms | DRAM GB | SM% | Tensor active% |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in sorted(summary, key=lambda item: (item.get("phase", ""), item.get("module", ""), int(float(item.get("batch_size", 0) or 0)))):
        lines.append(
            f"| {row.get('phase', '')} | {row.get('module', '')} | {int(float(row.get('batch_size', 0) or 0))} | "
            f"{int(float(row.get('kernel_count', 0) or 0))} | {number(row, 'duration_ms'):.3f} | "
            f"{number(row, 'dram_total_bytes') / 1e9:.3f} | "
            f"{number(row, 'sm_throughput_pct_duration_weighted'):.1f} | "
            f"{number(row, 'tensor_active_pct_duration_weighted'):.1f} |"
        )
    lines += [
        "",
        "## MoE Kernel 角色摘要",
        "",
        "| Phase | Module | BS | Role | Kernels | Duration ms | DRAM GB |",
        "|---|---|---:|---|---:|---:|---:|",
    ]
    for row in roles:
        lines.append(
            f"| {row['phase']} | {row['module']} | {row['batch_size']} | {row['moe_kernel_role']} | "
            f"{row['kernel_count']} | {float(row['duration_ms']):.3f} | "
            f"{float(row['dram_total_bytes']) / 1e9:.3f} |"
        )
    lines += [
        "",
        "## 输出文件",
        "",
        "- `ncu_kernel_role_summary.csv`：按 phase/module/BS/kernel role 汇总。",
        "- `ncu_kernel_role_duration.svg`：kernel role duration 条形图。",
        "- `analysis_report.md`：当前报告。",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = parse_args()
    result_dir = resolve_result_dir(args)
    summary_path = result_dir / "ncu_strict_phase_summary.csv"
    kernels_path = result_dir / "ncu_strict_phase_kernels.csv"
    manifest_path = result_dir / "ncu_strict_phase_manifest.json"
    if not summary_path.is_file() or not kernels_path.is_file():
        raise SystemExit(f"缺少 strict NCU 输入：{summary_path} 或 {kernels_path}")
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("design") != "strict_phase_modules_v1":
            raise SystemExit(f"未知 strict NCU design：{manifest.get('design')}")
    summary = read_csv(summary_path)
    kernels = read_csv(kernels_path)
    invalid = [row for row in summary if str(row.get("target_validation_passed", "")).lower() not in {"true", "1", "yes"}]
    if invalid:
        raise SystemExit(f"strict NCU 包含 {len(invalid)} 个 metadata-invalid target")
    output_dir = result_dir / "ncu_strict_analysis"
    output_dir.mkdir(parents=True, exist_ok=True)
    roles = role_summary(kernels)
    write_csv(output_dir / "ncu_kernel_role_summary.csv", roles)
    write_role_svg(output_dir / "ncu_kernel_role_duration.svg", roles)
    write_report(output_dir / "analysis_report.md", result_dir, summary, roles)
    print(f"Strict NCU 分析完成：{result_dir}")
    print(f"  target 行数：{len(summary)}")
    print(f"  kernel 行数：{len(kernels)}")
    print(f"  输出目录：{output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
