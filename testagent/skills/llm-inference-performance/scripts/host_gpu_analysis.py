#!/usr/bin/env python3
"""交互分析单模型 NSYS Host/GPU 测试，并与端到端基线对比。"""

from __future__ import annotations

import argparse
import csv
import html
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

from testagent_paths import DEFAULT_MODEL_ROOT, DEFAULT_RESULTS_ROOT

WEIGHT_PATTERNS = ("*.safetensors", "pytorch_model*.bin", "*.gguf")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="分析单模型 NSYS Host/GPU 时间构成")
    parser.add_argument("--model-root", type=Path, default=DEFAULT_MODEL_ROOT)
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    parser.add_argument("--model-dir", type=Path, help="跳过交互，直接指定模型目录")
    parser.add_argument("--output-dir", type=Path, help="覆盖默认 analysis 目录")
    parser.add_argument("--trend-context", type=int, default=512)
    parser.add_argument("--trend-decode", type=int, default=512)
    parser.add_argument(
        "--close-threshold-pct", type=float, default=10.0,
        help="两次实验相对差异不超过此值时标记为 close，默认 10%%",
    )
    reparse_group = parser.add_mutually_exclusive_group()
    reparse_group.add_argument(
        "--reparse-sqlite", action="store_true",
        help=(
            "显式从 NSYS SQLite 重算 host_gpu_summary.csv；大型模型的 SQLite "
            "可能包含数百万事件，重算会明显慢于直接读取测试阶段生成的 CSV"
        ),
    )
    reparse_group.add_argument(
        "--skip-reparse-sqlite", action="store_true", help=argparse.SUPPRESS,
    )
    return parser.parse_args()


def safe_name(model: Path) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", model.name).strip("_")


def host_result_dir(results_root: Path, model: Path) -> Path:
    return results_root / f"single_model_{safe_name(model)}_host_GPU_test"


def baseline_result_dir(results_root: Path, model: Path) -> Path:
    cuda_graph = results_root / f"single_model_{safe_name(model)}_cuda_graph_test"
    if (cuda_graph / "summary.csv").is_file():
        return cuda_graph
    return results_root / f"single_model_{safe_name(model)}_test"


def discover_models(root: Path) -> list[Path]:
    models = []
    for config in sorted(root.rglob("config.json")):
        model = config.parent
        has_weights = any(any(model.glob(pattern)) for pattern in WEIGHT_PATTERNS)
        has_tokenizer = any(
            (model / name).exists()
            for name in ("tokenizer.json", "tokenizer.model", "tokenizer_config.json")
        )
        if has_weights and has_tokenizer:
            models.append(model.resolve())
    return models


def select_model(models: list[Path], results_root: Path) -> Path | None:
    print(f"发现 {len(models)} 个完整模型：")
    for index, model in enumerate(models, 1):
        host_csv = host_result_dir(results_root, model) / "host_gpu_summary.csv"
        baseline_csv = baseline_result_dir(results_root, model) / "summary.csv"
        host_status = "Host/GPU已测试" if host_csv.is_file() else "Host/GPU未测试"
        baseline_status = "端到端基线存在" if baseline_csv.is_file() else "无端到端基线"
        print(f"  {index:2d}. {model.name} [{host_status}; {baseline_status}]")
    while True:
        try:
            choice = input("\n请输入要分析的模型编号（输入 q 退出）：").strip()
        except EOFError:
            return None
        if choice.lower() in {"q", "quit", "exit"}:
            return None
        try:
            index = int(choice)
        except ValueError:
            print("输入无效：请输入模型编号。")
            continue
        if 1 <= index <= len(models):
            return models[index - 1]
        print(f"编号超出范围：请输入 1～{len(models)}。")


def resolve_paths(args: argparse.Namespace) -> tuple[Path, Path, Path, Path] | None:
    if args.model_dir:
        model = args.model_dir.resolve()
    else:
        models = discover_models(args.model_root)
        if not models:
            raise SystemExit(f"没有发现完整模型：{args.model_root}")
        selected = select_model(models, args.results_root)
        if selected is None:
            print("分析已取消。")
            return None
        model = selected
    host_dir = host_result_dir(args.results_root.resolve(), model)
    host_csv = host_dir / "host_gpu_summary.csv"
    if not host_csv.is_file():
        print(f"模型 {model.name} 尚无 Host/GPU 正式结果：{host_csv}")
        return None
    baseline_dir = baseline_result_dir(args.results_root.resolve(), model)
    baseline_csv = baseline_dir / "summary.csv"
    output_dir = args.output_dir.resolve() if args.output_dir else host_dir / "analysis"
    return model, host_dir, baseline_csv, output_dir


def read_host_rows(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(newline="", encoding="utf-8") as stream:
        for raw in csv.DictReader(stream):
            row: dict[str, Any] = dict(raw)
            for key in ("gpu", "batch_size", "input_len", "output_len", "profile_iter", "gpu_activity_count"):
                row[key] = int(raw[key])
            for key in (
                "range_ms", "gpu_busy_ms", "host_framework_overhead_ms",
                "gpu_busy_pct", "host_framework_overhead_pct", "cuda_api_ms_thread_sum",
            ):
                row[key] = float(raw[key])
            rows.append(row)
    return rows


def reparse_existing_sqlite(host_dir: Path, model: Path) -> int:
    """用当前解析公式重算现有 NSYS SQLite，不重跑模型 workload。"""
    from profile_host_gpu import parse_nsys, write_csv

    manifest = read_json(host_dir / "manifest.json")
    assignments = manifest.get("assignments", [])
    if not assignments:
        raise SystemExit(f"Host/GPU manifest 缺少 BS/GPU assignments：{host_dir}")

    rows: list[dict[str, Any]] = []
    missing: list[Path] = []
    total = len(assignments)
    for index, assignment in enumerate(assignments, 1):
        batch_size = int(assignment["batch_size"])
        gpu = int(assignment["gpu"])
        sqlite_path = host_dir / "nsys" / f"bs{batch_size}.sqlite"
        if not sqlite_path.is_file():
            missing.append(sqlite_path)
            continue
        size_mib = sqlite_path.stat().st_size / 1024**2
        print(
            f"[{index}/{total}] 正在重解析 BS={batch_size}："
            f"{sqlite_path.name} ({size_mib:.1f} MiB)",
            flush=True,
        )
        parsed = parse_nsys(sqlite_path, model.name, gpu)
        rows.extend(parsed)
        print(
            f"[{index}/{total}] BS={batch_size} 完成：{len(parsed)} 个 NVTX 区间",
            flush=True,
        )
    if missing:
        rendered = "\n".join(f"  {path}" for path in missing)
        raise SystemExit(f"缺少 NSYS SQLite，无法使用新口径完整重算：\n{rendered}")
    if not rows:
        raise SystemExit(f"NSYS SQLite 中没有可解析的 NVTX 区间：{host_dir}")

    write_csv(host_dir / "host_gpu_summary.csv", rows)
    return len(rows)


def mean(rows: list[dict[str, Any]], key: str) -> float:
    return statistics.fmean(float(row[key]) for row in rows)


def aggregate_host(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[int, int, int], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[(row["batch_size"], row["input_len"], row["output_len"])].append(row)
    output = []
    for (batch, context, decode), samples in sorted(groups.items()):
        host_ms = mean(samples, "host_framework_overhead_ms")
        gpu_ms = mean(samples, "gpu_busy_ms")
        measured_total_ms = mean(samples, "range_ms")
        reconstructed_ms = host_ms + gpu_ms
        output.append({
            "model": samples[0]["model"],
            "gpu": samples[0]["gpu"],
            "batch_size": batch,
            "input_len": context,
            "output_len": decode,
            "sample_count": len(samples),
            "activity_source": samples[0]["activity_source"],
            "host_overhead_mean_ms": host_ms,
            "gpu_busy_mean_ms": gpu_ms,
            "reconstructed_total_ms": reconstructed_ms,
            "measured_range_mean_ms": measured_total_ms,
            "closure_error_ms": reconstructed_ms - measured_total_ms,
            "host_overhead_pct": host_ms / reconstructed_ms * 100 if reconstructed_ms else 0.0,
            "gpu_busy_pct": gpu_ms / reconstructed_ms * 100 if reconstructed_ms else 0.0,
            "range_min_ms": min(float(row["range_ms"]) for row in samples),
            "range_max_ms": max(float(row["range_ms"]) for row in samples),
        })
    return output


def read_baseline(path: Path) -> dict[tuple[int, int, int], dict[str, Any]]:
    if not path.is_file():
        return {}
    rows = {}
    with path.open(newline="", encoding="utf-8") as stream:
        for raw in csv.DictReader(stream):
            if raw.get("status") != "passed":
                continue
            key = (int(raw["batch_size"]), int(raw["input_len"]), int(raw["output_len"]))
            rows[key] = raw
    return rows


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def compare_rows(
    summary: list[dict[str, Any]], baseline: dict[tuple[int, int, int], dict[str, Any]],
    host_manifest: dict[str, Any], baseline_manifest: dict[str, Any], threshold: float,
) -> list[dict[str, Any]]:
    host_mode = "cuda_graph" if host_manifest.get("cuda_graph", {}).get("enabled") else "unknown"
    baseline_eager = baseline_manifest.get("settings", {}).get("enforce_eager")
    baseline_mode = "eager" if baseline_eager is True else "cuda_graph" if baseline_eager is False else "unknown"
    output = []
    for row in summary:
        key = (row["batch_size"], row["input_len"], row["output_len"])
        if key not in baseline:
            continue
        baseline_ms = float(baseline[key]["latency_mean_seconds"]) * 1000.0
        profiled_ms = float(row["reconstructed_total_ms"])
        difference_ms = profiled_ms - baseline_ms
        difference_pct = difference_ms / baseline_ms * 100 if baseline_ms else 0.0
        output.append({
            "model": row["model"],
            "batch_size": key[0],
            "input_len": key[1],
            "output_len": key[2],
            "host_overhead_ms": row["host_overhead_mean_ms"],
            "gpu_busy_ms": row["gpu_busy_mean_ms"],
            "nsys_reconstructed_total_ms": profiled_ms,
            "baseline_latency_mean_ms": baseline_ms,
            "difference_ms": difference_ms,
            "difference_pct_vs_baseline": difference_pct,
            "nsys_to_baseline_ratio": profiled_ms / baseline_ms if baseline_ms else 0.0,
            "within_threshold": abs(difference_pct) <= threshold,
            "host_gpu_execution_mode": host_mode,
            "baseline_execution_mode": baseline_mode,
            "execution_modes_match": host_mode == baseline_mode and host_mode != "unknown",
        })
    return output


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str] | None = None) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def available_trend_pairs(rows: list[dict[str, Any]]) -> list[tuple[int, int]]:
    return sorted({(int(row["input_len"]), int(row["output_len"])) for row in rows})


def choose_trend_pair(
    rows: list[dict[str, Any]], requested_context: int, requested_decode: int
) -> tuple[int, int, str]:
    pairs = available_trend_pairs(rows)
    requested = (requested_context, requested_decode)
    if requested in pairs:
        return requested_context, requested_decode, ""
    if not pairs:
        raise RuntimeError("没有可用的 Host/GPU context/decode 切片")
    chosen = pairs[0]
    note = (
        f"请求的趋势切片 context={requested_context}, decode={requested_decode} 不存在；"
        f"已自动改用 context={chosen[0]}, decode={chosen[1]}。"
    )
    return chosen[0], chosen[1], note


def write_trend_svg(rows: list[dict[str, Any]], path: Path, context: int, decode: int) -> None:
    selected = sorted(
        (row for row in rows if row["input_len"] == context and row["output_len"] == decode),
        key=lambda row: row["batch_size"],
    )
    if not selected:
        raise RuntimeError(f"没有 context={context}, decode={decode} 的 Host/GPU 数据")
    width, height = 1120, 650
    left, right, top, bottom = 90, 40, 80, 90
    plot_w, plot_h = width - left - right, height - top - bottom
    x_max = max(row["batch_size"] for row in selected)
    y_max = max(row["reconstructed_total_ms"] for row in selected) * 1.12
    x_pos = lambda value: left + value / x_max * plot_w
    y_pos = lambda value: top + plot_h - value / y_max * plot_h
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="{width/2}" y="34" text-anchor="middle" font-family="sans-serif" font-size="22" font-weight="bold">{html.escape(str(selected[0]["model"]))}: Host and GPU time vs Batch Size</text>',
        f'<text x="{width/2}" y="58" text-anchor="middle" font-family="sans-serif" font-size="14">context={context}, decode={decode}; linear axes</text>',
    ]
    for step in range(6):
        value = y_max * step / 5
        y = y_pos(value)
        parts += [
            f'<line x1="{left}" y1="{y:.2f}" x2="{left+plot_w}" y2="{y:.2f}" stroke="#e0e0e0"/>',
            f'<text x="{left-10}" y="{y+5:.2f}" text-anchor="end" font-family="sans-serif" font-size="12">{value:.0f}</text>',
        ]
    for step in range(9):
        value = x_max * step / 8
        x = x_pos(value)
        parts += [
            f'<line x1="{x:.2f}" y1="{top}" x2="{x:.2f}" y2="{top+plot_h}" stroke="#eeeeee"/>',
            f'<text x="{x:.2f}" y="{top+plot_h+25}" text-anchor="middle" font-family="sans-serif" font-size="12">{value:.0f}</text>',
        ]
    parts += [
        f'<line x1="{left}" y1="{top+plot_h}" x2="{left+plot_w}" y2="{top+plot_h}" stroke="#333"/>',
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top+plot_h}" stroke="#333"/>',
        f'<text x="{left+plot_w/2}" y="{height-25}" text-anchor="middle" font-family="sans-serif" font-size="15">Batch size</text>',
        f'<text x="25" y="{top+plot_h/2}" text-anchor="middle" transform="rotate(-90 25 {top+plot_h/2})" font-family="sans-serif" font-size="15">Time (ms)</text>',
    ]
    series = [
        ("host_overhead_mean_ms", "Host/framework overhead", "#d84315", ""),
        ("gpu_busy_mean_ms", "GPU busy", "#1565c0", ""),
        ("reconstructed_total_ms", "Host + GPU", "#555555", ' stroke-dasharray="7 5"'),
    ]
    for key, label, color, dash in series:
        points = " ".join(f'{x_pos(row["batch_size"]):.2f},{y_pos(row[key]):.2f}' for row in selected)
        parts.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="3"{dash}/>' )
        for row in selected:
            x, y = x_pos(row["batch_size"]), y_pos(row[key])
            parts.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="4" fill="{color}"/>')
    for row in selected:
        x = x_pos(row["batch_size"])
        parts.append(f'<text x="{x:.2f}" y="{y_pos(row["reconstructed_total_ms"])-10:.2f}" text-anchor="middle" font-family="sans-serif" font-size="11">BS {row["batch_size"]}</text>')
    legend_x = left + 20
    for index, (_, label, color, dash) in enumerate(series):
        y = top + 20 + index * 24
        parts += [
            f'<line x1="{legend_x}" y1="{y}" x2="{legend_x+35}" y2="{y}" stroke="{color}" stroke-width="3"{dash}/>',
            f'<text x="{legend_x+44}" y="{y+5}" font-family="sans-serif" font-size="13">{label}</text>',
        ]
    parts.append("</svg>")
    path.write_text("\n".join(parts), encoding="utf-8")


def format_number(value: Any, digits: int = 2) -> str:
    return f"{float(value):.{digits}f}"


def write_report(
    path: Path, model: Path, summary: list[dict[str, Any]], comparisons: list[dict[str, Any]],
    context: int, decode: int, threshold: float, baseline_csv: Path,
    trend_selection_note: str = "",
) -> None:
    selected = [row for row in summary if row["input_len"] == context and row["output_len"] == decode]
    selected_comparison = {
        row["batch_size"]: row for row in comparisons
        if row["input_len"] == context and row["output_len"] == decode
    }
    closure_max = max(abs(float(row["closure_error_ms"])) for row in summary)
    lines = [
        f"# {model.name} Host/GPU 时间分析",
        "",
        "## 输出与口径",
        "",
        f"- 场景汇总：`scenario_summary.csv`，共 {len(summary)} 个场景。",
        f"- 端到端基线：`{baseline_csv}`。",
        *( [f"- 趋势切片选择：{trend_selection_note}。"] if trend_selection_note else [] ),
        "- `Host + GPU` 使用 `host_framework_overhead_ms + gpu_busy_ms` 重构。",
        "- Host 项是调度、框架、同步等待和 GPU 空闲间隙的合计近似上界，不是纯 CPU 函数时间。",
        f"- 所有场景最大闭合误差为 `{closure_max:.9f} ms`；由于 Host 项按 `range-GPU busy` 定义，理论上应接近 0。",
        "",
        "## `scenario_summary.csv` 表头说明",
        "",
        "该表一行对应一个 BS/context/decode 场景，由该场景的 NSYS 正式测量样本聚合而成。",
        "",
        "| 列名 | 含义 |",
        "|---|---|",
        "| `model` | 模型名称。 |",
        "| `gpu` | 执行该 BS 分片的物理 GPU 编号。跨 BS 对比时要注意 GPU 个体差异。 |",
        "| `batch_size` | 一次 generate 中的请求数。 |",
        "| `input_len` | 每条请求的 input/context token 数。 |",
        "| `output_len` | 每条请求的 decode token 数。 |",
        "| `sample_count` | 该场景成功聚合的正式 NSYS 样本数。 |",
        "| `activity_source` | GPU busy 时间的解析来源。`cuda_graph_and_kernel_union` 表示对 CUDA Graph 与非 Graph kernel 时间片联合求并集；只有一类 activity 时会标记为 `cuda_graph` 或 `cuda_kernel_timeline`。 |",
        "| `host_overhead_mean_ms` | 平均 Host/框架近似开销，定义为 `NVTX range - GPU busy`。包含 Python/vLLM 调度、CUDA Graph launch、同步等待和 GPU 空闲 gap，不是纯 CPU 计算时间。 |",
        "| `gpu_busy_mean_ms` | NVTX 测量区间内 GPU activity 时间片并集的平均长度；重叠 activity 不会重复计时。 |",
        "| `reconstructed_total_ms` | `host_overhead_mean_ms + gpu_busy_mean_ms`，用 Host 与 GPU 分量重构的总时间。 |",
        "| `measured_range_mean_ms` | NVTX profile range 的平均墙钟时间，是 NSYS 区间口径下的直接总时间。 |",
        "| `closure_error_ms` | `reconstructed_total_ms - measured_range_mean_ms`。因 Host 项由 range 减 GPU 定义，该值应近似 0；只检查解析内部闭合，不能证明测量口径完整。 |",
        "| `host_overhead_pct` | `host_overhead_mean_ms / reconstructed_total_ms × 100%`，表示非 GPU-busy 时间占比。 |",
        "| `gpu_busy_pct` | `gpu_busy_mean_ms / reconstructed_total_ms × 100%`，表示 GPU busy 时间占比。 |",
        "| `range_min_ms` | 该场景所有正式样本中最小的 NVTX range 时间。 |",
        "| `range_max_ms` | 该场景所有正式样本中最大的 NVTX range 时间。与 min 的差值可用于初步评估波动。 |",
        "",
        "## `latency_comparison.csv` 表头说明",
        "",
        "该表只包含 Host/GPU 结果与整模型基线中 BS/context/decode 完全相同的场景。",
        "",
        "| 列名 | 含义 |",
        "|---|---|",
        "| `model` | 模型名称。 |",
        "| `batch_size` | 匹配场景的 batch size。 |",
        "| `input_len` | 匹配场景的 context token 数。 |",
        "| `output_len` | 匹配场景的 decode token 数。 |",
        "| `host_overhead_ms` | 来自 `scenario_summary.csv` 的 Host/框架平均近似开销。 |",
        "| `gpu_busy_ms` | 来自 `scenario_summary.csv` 的 GPU busy 平均时间。 |",
        "| `nsys_reconstructed_total_ms` | NSYS 口径的 `Host + GPU` 重构总时间。 |",
        "| `baseline_latency_mean_ms` | 不挂 NSYS 的整模型测试中，相同 X 组合的平均端到端延迟。 |",
        "| `difference_ms` | `nsys_reconstructed_total_ms - baseline_latency_mean_ms`；正值表示 NSYS 更长，负值表示 NSYS 口径更短。 |",
        "| `difference_pct_vs_baseline` | `difference_ms / baseline_latency_mean_ms × 100%`，用基线作分母的相对差异。 |",
        "| `nsys_to_baseline_ratio` | `nsys_reconstructed_total_ms / baseline_latency_mean_ms`；理想近似为 1。 |",
        f"| `within_threshold` | `abs(difference_pct_vs_baseline) <= {threshold:.1f}%` 时为 True，是便于筛选的工程阈值，不是统计显著性结论。 |",
        "| `host_gpu_execution_mode` | Host/GPU profiler workload 的执行模式，本次应为 `cuda_graph`。 |",
        "| `baseline_execution_mode` | 整模型基线的执行模式。 |",
        "| `execution_modes_match` | 两次实验的执行模式是否一致。为 False 时不应直接解读延迟差异。 |",
        "",
        "## 如何用这两份 CSV 做后续分析",
        "",
        "1. **先在 `scenario_summary.csv` 中做控制变量趋势。** 固定 context/decode，按 BS 排序，观察 Host ms、GPU ms 及两者占比。Host 占比随 BS 明显增长时，优先检查 scheduler、请求准备、同步和 CUDA Graph launch；GPU 时间增长更快时，说明主要压力在计算/KV 路径。",
        "2. **用 `range_min_ms`/`range_max_ms` 找不稳定场景。** 可计算 `(max-min)/mean`。波动大的点不应只依赖平均值，应增加重复次数并检查其他 GPU 任务、JIT、频率和热稳态。",
        "3. **先检查 `closure_error_ms`，但不把它当准确性证明。** 闭合误差非零说明聚合/解析有问题；接近零只是因为 Host 项本来就按 `range-GPU` 构造，仍要用无 profiler 基线验证区间是否完整。",
        "4. **再用 `latency_comparison.csv` 验证外部一致性。** 首先筛选 `execution_modes_match=True`，再按 `abs(difference_pct_vs_baseline)` 从大到小排序。比值接近 1 表示两种口径接近；大量负差异表示 NSYS range/activity 可能漏覆盖时间，大量正差异则要检查 profiler 扰动。",
        "5. **对差异最大的点做同卡 control。** 使用同一 GPU、同一 workload、相同预热/测量次数和同步边界，只切换“挂 NSYS/不挂 NSYS”。同时检查 NVTX range 是否包含完整 generate，并确认 `activity_source` 包含 Graph 与非 Graph kernel 的时间片并集。",
        "6. **这一层先不使用 NCU。** 当 NSYS 已定位到需要下钻的代表性 kernel，且问题变为“该 kernel 为什么慢”时，再对少量 kernel 使用 NCU，避免 replay 扰动整模型延迟。",
        "",
        f"## Host/GPU 趋势：context={context}, decode={decode}",
        "",
        "| BS | Host ms | GPU ms | Host+GPU ms | Host占比 | GPU占比 |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for row in selected:
        lines.append(
            f"| {row['batch_size']} | {format_number(row['host_overhead_mean_ms'])} | "
            f"{format_number(row['gpu_busy_mean_ms'])} | {format_number(row['reconstructed_total_ms'])} | "
            f"{format_number(row['host_overhead_pct'])}% | {format_number(row['gpu_busy_pct'])}% |"
        )
    lines += [
        "",
        "## 与端到端延迟基线对比",
        "",
        f"判定阈值：相对差异绝对值不超过 `{threshold:.1f}%` 记为 close。BS=512 若无基线则显示 N/A。",
        "",
        "| BS | NSYS Host+GPU ms | 端到端 latency ms | 差异 | 比值 | 执行模式一致 |",
        "|---:|---:|---:|---:|---:|---|",
    ]
    for row in selected:
        comparison = selected_comparison.get(row["batch_size"])
        if comparison is None:
            lines.append(f"| {row['batch_size']} | {format_number(row['reconstructed_total_ms'])} | N/A | N/A | N/A | N/A |")
            continue
        lines.append(
            f"| {row['batch_size']} | {format_number(comparison['nsys_reconstructed_total_ms'])} | "
            f"{format_number(comparison['baseline_latency_mean_ms'])} | "
            f"{format_number(comparison['difference_pct_vs_baseline'])}% | "
            f"{float(comparison['nsys_to_baseline_ratio']):.3f}× | "
            f"{'是' if comparison['execution_modes_match'] else '否'} |"
        )
    if comparisons:
        close_count = sum(bool(row["within_threshold"]) for row in comparisons)
        ratios = [float(row["nsys_to_baseline_ratio"]) for row in comparisons]
        differences = [abs(float(row["difference_pct_vs_baseline"])) for row in comparisons]
        modes_match = all(bool(row["execution_modes_match"]) for row in comparisons)
        lines += [
            "",
            "## 自动检查结论",
            "",
            f"- 可精确匹配场景：`{len(comparisons)}`；落入 ±{threshold:.1f}%：`{close_count}`。",
            f"- NSYS/端到端延迟比值中位数：`{statistics.median(ratios):.3f}×`，范围：`{min(ratios):.3f}～{max(ratios):.3f}×`。",
            f"- 平均绝对差异：`{statistics.mean(differences):.2f}%`；最大绝对差异：`{max(differences):.2f}%`。",
        ]
        if not modes_match:
            lines += [
                "- 两次实验的执行模式不一致：Host/GPU 测试启用 CUDA Graph，而当前基线使用 eager mode。",
                "- 因此两者不能作为严格的 profiler 准确性对照；显著差异首先反映 CUDA Graph、profiler、测量次数和 GPU 分配等控制变量变化。",
                "- 若要验证 `Host+GPU ≈ 端到端 latency`，应补跑一份与 Host/GPU 测试完全相同 CUDA Graph、矩阵、GPU 和预热口径的无 NSYS control baseline。",
            ]
        else:
            lines.append("- 两次实验执行模式一致；仍需结合 GPU、预热和测量次数检查剩余差异。")
    else:
        lines += ["", "## 自动检查结论", "", "没有找到可精确匹配的端到端基线场景。"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = parse_args()
    resolved = resolve_paths(args)
    if resolved is None:
        return 0
    model, host_dir, baseline_csv, output_dir = resolved
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.reparse_sqlite:
        reparsed = reparse_existing_sqlite(host_dir, model)
        print(
            f"已从 NSYS SQLite 重算 {reparsed} 个区间："
            "GPU busy = union(CUDA Graph activity, kernel activity)"
        )
    else:
        print(
            f"直接使用已有 Host/GPU 汇总：{host_dir / 'host_gpu_summary.csv'}\n"
            "如需在解析公式更新后重算，请显式传入 --reparse-sqlite。"
        )
    host_rows = read_host_rows(host_dir / "host_gpu_summary.csv")
    summary = aggregate_host(host_rows)
    baseline = read_baseline(baseline_csv)
    host_manifest = read_json(host_dir / "manifest.json")
    baseline_manifest = read_json(baseline_csv.parent / "manifest.json")
    comparisons = compare_rows(summary, baseline, host_manifest, baseline_manifest, args.close_threshold_pct)
    trend_context, trend_decode, trend_note = choose_trend_pair(
        summary, args.trend_context, args.trend_decode
    )
    if trend_note:
        print(trend_note)

    write_csv(output_dir / "scenario_summary.csv", summary)
    write_trend_svg(summary, output_dir / f"host_gpu_time_vs_bs_ctx{trend_context}_dec{trend_decode}.svg", trend_context, trend_decode)
    if comparisons:
        write_csv(output_dir / "latency_comparison.csv", comparisons)
    write_report(
        output_dir / "analysis_report.md", model, summary, comparisons,
        trend_context, trend_decode, args.close_threshold_pct, baseline_csv,
        trend_note,
    )
    print(f"分析完成：{model.name}")
    print(f"  Host/GPU 场景：{len(summary)}")
    print(f"  匹配端到端基线：{len(comparisons)}")
    print(f"  输出目录：{output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
