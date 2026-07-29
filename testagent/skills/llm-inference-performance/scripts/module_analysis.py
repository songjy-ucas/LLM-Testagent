#!/usr/bin/env python3
"""交互分析已有的单模型 NSYS Attention/MLP/LM Head 模块结果。"""

from __future__ import annotations

import argparse
import bisect
import csv
import html
import json
import re
import sqlite3
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

from testagent_paths import DEFAULT_RESULTS_ROOT

RESULT_RE = re.compile(r"^single_model_(?P<model>.+)_module_test$")
SCENARIO_RE = re.compile(
    r"^profile_module_bs(?P<bs>\d+)_in(?P<input>\d+)_out(?P<output>\d+)_iter(?P<iter>\d+)$"
)
PHASE_RE = re.compile(r"^module_phase_(?P<phase>prefill|decode)_call")
PHASES = ("prefill", "decode")
MODULES = (
    "attention",
    "mlp",
    "lm_head",
    "router",
    "moe",
    "shared_mlp",
    "dispatch",
    "combine",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="分析已有 module_summary.csv，仅使用最初 NSYS 模块归因结果"
    )
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    parser.add_argument("--result-dir", type=Path, help="跳过交互，直接指定 module_test 目录")
    parser.add_argument("--output-dir", type=Path, help="覆盖默认 analysis 目录")
    parser.add_argument("--trend-context", type=int, default=512)
    parser.add_argument("--trend-decode", type=int, default=512)
    parser.add_argument(
        "--context-trend-bs", type=int, default=512,
        help="context/decode 趋势图固定使用的 BS，默认 512",
    )
    return parser.parse_args()


def discover_results(root: Path) -> list[Path]:
    return sorted(
        path.resolve()
        for path in root.glob("single_model_*_module_test")
        if path.is_dir() and (path / "module_summary.csv").is_file()
    )


def result_model_name(path: Path) -> str:
    match = RESULT_RE.match(path.name)
    return match.group("model") if match else path.name


def select_result(results: list[Path]) -> Path | None:
    print(f"发现 {len(results)} 份可分析的 NSYS module 测试结果：")
    for index, path in enumerate(results, 1):
        rows = sum(1 for _ in (path / "module_summary.csv").open(encoding="utf-8")) - 1
        manifest = read_json(path / "manifest.json")
        matrix = manifest.get("matrix", {})
        ncu_note = "；NCU 文件存在但本程序不会读取" if any(path.glob("ncu_*")) else ""
        print(
            f"  {index:2d}. {result_model_name(path)} "
            f"[module_summary={rows} 行；"
            f"BS={matrix.get('batch_sizes', '?')}{ncu_note}]"
        )
    while True:
        try:
            choice = input("\n请输入要分析的结果编号（输入 q 退出）：").strip()
        except EOFError:
            return None
        if choice.lower() in {"q", "quit", "exit"}:
            return None
        try:
            index = int(choice)
        except ValueError:
            print("输入无效：请输入结果编号。")
            continue
        if 1 <= index <= len(results):
            return results[index - 1]
        print(f"编号超出范围：请输入 1～{len(results)}。")


def resolve_paths(args: argparse.Namespace) -> tuple[Path, Path] | None:
    if args.result_dir:
        result_dir = args.result_dir.resolve()
        if not (result_dir / "module_summary.csv").is_file():
            raise SystemExit(f"缺少 NSYS 模块汇总：{result_dir / 'module_summary.csv'}")
    else:
        results = discover_results(args.results_root.resolve())
        if not results:
            raise SystemExit(f"没有发现可分析的 module_test 结果：{args.results_root}")
        selected = select_result(results)
        if selected is None:
            print("分析已取消。")
            return None
        result_dir = selected
    output_dir = args.output_dir.resolve() if args.output_dir else result_dir / "analysis"
    return result_dir, output_dir


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def read_module_rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(newline="", encoding="utf-8") as stream:
        for raw in csv.DictReader(stream):
            row: dict[str, Any] = dict(raw)
            for key in (
                "gpu", "batch_size", "input_len", "output_len", "profile_iter",
                "phase_call_count", "module_call_count",
                "phase_gpu_activity_count", "module_gpu_activity_count",
            ):
                row[key] = int(raw[key])
            for key in (
                "phase_gpu_ms", "module_gpu_ms", "module_pct_of_phase_gpu",
                "estimated_flops", "estimated_logical_bytes",
                "estimated_arithmetic_intensity_flop_per_byte",
            ):
                row[key] = float(raw[key])
            if row["phase"] not in PHASES or row["module"] not in MODULES:
                raise ValueError(f"未知 phase/module：{row['phase']}/{row['module']}")
            rows.append(row)
    if not rows:
        raise SystemExit(f"没有数据：{path}")
    return rows


def mean(rows: list[dict[str, Any]], key: str) -> float:
    return statistics.fmean(float(row[key]) for row in rows)


def aggregate(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[int, int, int], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[(row["batch_size"], row["input_len"], row["output_len"])].append(row)

    output: list[dict[str, Any]] = []
    for (batch, context, decode), samples in sorted(groups.items()):
        by_kind: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        for row in samples:
            by_kind[(row["phase"], row["module"])].append(row)
        missing = [
            f"{phase}/{module}"
            for phase in PHASES for module in MODULES
            if not by_kind[(phase, module)]
        ]
        if missing:
            raise ValueError(
                f"场景 BS={batch}, context={context}, decode={decode} 缺少：{missing}"
            )

        item: dict[str, Any] = {
            "model": samples[0]["model"],
            "gpu": samples[0]["gpu"],
            "batch_size": batch,
            "input_len": context,
            "output_len": decode,
            "sample_count": min(len(by_kind[key]) for key in by_kind),
            "gpu_time_source": samples[0]["gpu_time_source"],
            "cost_source": samples[0]["cost_source"],
        }
        for phase in PHASES:
            phase_rows = by_kind[(phase, "attention")] + by_kind[(phase, "mlp")]
            # phase_gpu_ms is repeated in the attention/mlp rows of the same sample.
            phase_ms = mean(by_kind[(phase, "attention")], "phase_gpu_ms")
            attention_ms = mean(by_kind[(phase, "attention")], "module_gpu_ms")
            mlp_ms = mean(by_kind[(phase, "mlp")], "module_gpu_ms")
            covered_ms = attention_ms + mlp_ms
            other_ms = phase_ms - covered_ms
            item.update({
                f"{phase}_phase_gpu_ms": phase_ms,
                f"{phase}_attention_gpu_ms": attention_ms,
                f"{phase}_mlp_gpu_ms": mlp_ms,
                f"{phase}_attention_plus_mlp_ms": covered_ms,
                f"{phase}_other_gpu_ms": other_ms,
                f"{phase}_attention_pct": attention_ms / phase_ms * 100 if phase_ms else 0.0,
                f"{phase}_mlp_pct": mlp_ms / phase_ms * 100 if phase_ms else 0.0,
                f"{phase}_covered_pct": covered_ms / phase_ms * 100 if phase_ms else 0.0,
                f"{phase}_phase_call_count": round(mean(phase_rows, "phase_call_count")),
                f"{phase}_attention_call_count": round(
                    mean(by_kind[(phase, "attention")], "module_call_count")
                ),
                f"{phase}_mlp_call_count": round(
                    mean(by_kind[(phase, "mlp")], "module_call_count")
                ),
            })
        item["four_modules_gpu_ms"] = (
            item["prefill_attention_gpu_ms"] + item["prefill_mlp_gpu_ms"]
            + item["decode_attention_gpu_ms"] + item["decode_mlp_gpu_ms"]
        )
        item["prefill_plus_decode_phase_gpu_ms"] = (
            item["prefill_phase_gpu_ms"] + item["decode_phase_gpu_ms"]
        )
        item["all_phase_other_gpu_ms"] = (
            item["prefill_other_gpu_ms"] + item["decode_other_gpu_ms"]
        )
        item["four_modules_covered_pct"] = (
            item["four_modules_gpu_ms"] / item["prefill_plus_decode_phase_gpu_ms"] * 100
            if item["prefill_plus_decode_phase_gpu_ms"] else 0.0
        )
        output.append(item)
    return output


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def choose_trend_pair(
    rows: list[dict[str, Any]], requested_context: int, requested_decode: int
) -> tuple[int, int, str]:
    available = sorted({(int(row["input_len"]), int(row["output_len"])) for row in rows})
    requested = (requested_context, requested_decode)
    if requested in available:
        return requested_context, requested_decode, ""
    if not available:
        raise RuntimeError("没有可用的 module context/decode 切片")
    chosen = available[0]
    note = (
        f"请求的趋势切片 context={requested_context}, decode={requested_decode} 不存在；"
        f"已自动改用 context={chosen[0]}, decode={chosen[1]}。"
    )
    return chosen[0], chosen[1], note


def choose_context_trend_bs(
    rows: list[dict[str, Any]], requested_batch_size: int
) -> tuple[int, str]:
    available = sorted({int(row["batch_size"]) for row in rows})
    if requested_batch_size in available:
        return requested_batch_size, ""
    if not available:
        raise RuntimeError("没有可用的 module BS 切片")
    chosen = available[0]
    note = f"请求的 context-trend BS={requested_batch_size} 不存在；已自动改用 BS={chosen}。"
    return chosen, note


def trend_rows(
    rows: list[dict[str, Any]], context: int, decode: int
) -> list[dict[str, Any]]:
    selected = sorted(
        (
            row for row in rows
            if row["input_len"] == context and row["output_len"] == decode
        ),
        key=lambda row: row["batch_size"],
    )
    if not selected:
        available = sorted({(row["input_len"], row["output_len"]) for row in rows})
        raise RuntimeError(
            f"没有 context={context}, decode={decode}；可用组合：{available}"
        )
    return selected


def write_trend_csv(
    rows: list[dict[str, Any]], path: Path, context: int, decode: int
) -> None:
    selected = trend_rows(rows, context, decode)
    fields = [
        "model", "gpu", "batch_size", "input_len", "output_len",
        "prefill_attention_gpu_ms", "prefill_mlp_gpu_ms",
        "decode_attention_gpu_ms", "decode_mlp_gpu_ms",
        "prefill_other_gpu_ms", "decode_other_gpu_ms",
        "prefill_covered_pct", "decode_covered_pct",
    ]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: row[key] for key in fields} for row in selected)


def write_trend_svg(
    rows: list[dict[str, Any]], path: Path, context: int, decode: int
) -> None:
    selected = trend_rows(rows, context, decode)
    width, height = 1320, 650
    top, bottom = 90, 90
    panel_w, panel_h = 520, height - top - bottom
    panels = [
        (90, "Prefill", (
            ("prefill_attention_gpu_ms", "Prefill Attention", "#1565c0"),
            ("prefill_mlp_gpu_ms", "Prefill MLP", "#d84315"),
        )),
        (730, "Decode", (
            ("decode_attention_gpu_ms", "Decode Attention", "#6a1b9a"),
            ("decode_mlp_gpu_ms", "Decode MLP", "#2e7d32"),
        )),
    ]
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="{width/2}" y="35" text-anchor="middle" font-family="sans-serif" '
        f'font-size="22" font-weight="bold">{html.escape(str(selected[0]["model"]))}: '
        "Module GPU Time vs Batch Size</text>",
        f'<text x="{width/2}" y="62" text-anchor="middle" font-family="sans-serif" '
        f'font-size="14">NSYS eager module attribution; context={context}, decode={decode}; '
        "NCU data excluded</text>",
    ]
    batches = [row["batch_size"] for row in selected]
    for left, title, series in panels:
        y_max = max(float(row[key]) for row in selected for key, _, _ in series) * 1.12
        y_max = max(y_max, 1.0)
        x_pos = lambda index: left + index / max(len(selected) - 1, 1) * panel_w
        y_pos = lambda value: top + panel_h - value / y_max * panel_h
        parts.append(
            f'<text x="{left+panel_w/2}" y="{top-18}" text-anchor="middle" '
            f'font-family="sans-serif" font-size="18" font-weight="bold">{title}</text>'
        )
        for step in range(6):
            value = y_max * step / 5
            y = y_pos(value)
            parts += [
                f'<line x1="{left}" y1="{y:.2f}" x2="{left+panel_w}" y2="{y:.2f}" '
                'stroke="#e2e2e2"/>',
                f'<text x="{left-10}" y="{y+5:.2f}" text-anchor="end" '
                f'font-family="sans-serif" font-size="12">{value:.0f}</text>',
            ]
        parts += [
            f'<line x1="{left}" y1="{top+panel_h}" x2="{left+panel_w}" '
            f'y2="{top+panel_h}" stroke="#333"/>',
            f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top+panel_h}" stroke="#333"/>',
        ]
        for index, batch in enumerate(batches):
            x = x_pos(index)
            parts += [
                f'<line x1="{x:.2f}" y1="{top}" x2="{x:.2f}" y2="{top+panel_h}" '
                'stroke="#f0f0f0"/>',
                f'<text x="{x:.2f}" y="{top+panel_h+24}" text-anchor="middle" '
                f'font-family="sans-serif" font-size="12">{batch}</text>',
            ]
        for key, label, color in series:
            points = " ".join(
                f'{x_pos(i):.2f},{y_pos(float(row[key])):.2f}'
                for i, row in enumerate(selected)
            )
            parts.append(
                f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="3"/>'
            )
            for i, row in enumerate(selected):
                x, y = x_pos(i), y_pos(float(row[key]))
                parts += [
                    f'<circle cx="{x:.2f}" cy="{y:.2f}" r="4" fill="{color}"/>',
                    f'<text x="{x:.2f}" y="{y-9:.2f}" text-anchor="middle" '
                    f'font-family="sans-serif" font-size="10">{float(row[key]):.1f}</text>',
                ]
        for index, (_, label, color) in enumerate(series):
            x, y = left + 18, top + 20 + index * 24
            parts += [
                f'<line x1="{x}" y1="{y}" x2="{x+34}" y2="{y}" '
                f'stroke="{color}" stroke-width="3"/>',
                f'<text x="{x+42}" y="{y+5}" font-family="sans-serif" '
                f'font-size="13">{label}</text>',
            ]
        parts += [
            f'<text x="{left+panel_w/2}" y="{height-28}" text-anchor="middle" '
            'font-family="sans-serif" font-size="15">Batch size</text>',
        ]
    parts.append(
        f'<text x="25" y="{top+panel_h/2}" text-anchor="middle" '
        f'transform="rotate(-90 25 {top+panel_h/2})" '
        'font-family="sans-serif" font-size="15">Correlated GPU activity duration sum (ms)</text>'
    )
    parts.append("</svg>")
    path.write_text("\n".join(parts), encoding="utf-8")


def context_trend_rows(
    rows: list[dict[str, Any]], batch_size: int
) -> list[dict[str, Any]]:
    selected = sorted(
        (row for row in rows if row["batch_size"] == batch_size),
        key=lambda row: (row["output_len"], row["input_len"]),
    )
    if not selected:
        available = sorted({row["batch_size"] for row in rows})
        raise RuntimeError(f"没有 BS={batch_size}；可用 BS：{available}")
    return selected


def write_context_trend_csv(
    rows: list[dict[str, Any]], path: Path, batch_size: int
) -> None:
    selected = context_trend_rows(rows, batch_size)
    fields = [
        "model", "gpu", "batch_size", "input_len", "output_len",
        "decode_attention_gpu_ms", "decode_mlp_gpu_ms",
        "decode_attention_ms_per_output_token", "decode_mlp_ms_per_output_token",
    ]
    output = []
    for row in selected:
        decode = int(row["output_len"])
        output.append({
            "model": row["model"],
            "gpu": row["gpu"],
            "batch_size": row["batch_size"],
            "input_len": row["input_len"],
            "output_len": decode,
            "decode_attention_gpu_ms": row["decode_attention_gpu_ms"],
            "decode_mlp_gpu_ms": row["decode_mlp_gpu_ms"],
            "decode_attention_ms_per_output_token": (
                float(row["decode_attention_gpu_ms"]) / decode
            ),
            "decode_mlp_ms_per_output_token": float(row["decode_mlp_gpu_ms"]) / decode,
        })
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(output)


def write_context_trend_svg(
    rows: list[dict[str, Any]], path: Path, batch_size: int
) -> None:
    selected = context_trend_rows(rows, batch_size)
    contexts = sorted({int(row["input_len"]) for row in selected})
    decodes = sorted({int(row["output_len"]) for row in selected})
    lookup = {
        (int(row["input_len"]), int(row["output_len"])): row for row in selected
    }
    width, height = 1320, 680
    top, bottom = 105, 100
    panel_w, panel_h = 520, height - top - bottom
    colors = ("#1565c0", "#d84315", "#6a1b9a", "#2e7d32")
    panels = [
        (90, "Decode Attention", "decode_attention_gpu_ms"),
        (730, "Decode MLP", "decode_mlp_gpu_ms"),
    ]
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="{width/2}" y="34" text-anchor="middle" font-family="sans-serif" '
        f'font-size="22" font-weight="bold">{html.escape(str(selected[0]["model"]))}: '
        "Decode Module Cost vs Context and Decode Length</text>",
        f'<text x="{width/2}" y="61" text-anchor="middle" font-family="sans-serif" '
        f'font-size="14">BS={batch_size}; Y axis is module GPU ms per output token; '
        "each line is a decode length</text>",
        f'<text x="{width/2}" y="82" text-anchor="middle" font-family="sans-serif" '
        f'font-size="12" fill="#555">Per-token normalization removes the trivial linear '
        "increase caused only by generating more tokens.</text>",
    ]
    for left, title, key in panels:
        values = [
            float(lookup[(context, decode)][key]) / decode
            for context in contexts for decode in decodes
            if (context, decode) in lookup
        ]
        y_max = max(values) * 1.12
        y_min = min(values)
        # Preserve a meaningful zero baseline for cross-shape cost comparison.
        y_min_axis = 0.0
        x_pos = lambda index: left + index / max(len(contexts) - 1, 1) * panel_w
        y_pos = lambda value: (
            top + panel_h
            - (value - y_min_axis) / max(y_max - y_min_axis, 1e-9) * panel_h
        )
        parts.append(
            f'<text x="{left+panel_w/2}" y="{top-16}" text-anchor="middle" '
            f'font-family="sans-serif" font-size="18" font-weight="bold">{title}</text>'
        )
        for step in range(6):
            value = y_max * step / 5
            y = y_pos(value)
            parts += [
                f'<line x1="{left}" y1="{y:.2f}" x2="{left+panel_w}" y2="{y:.2f}" '
                'stroke="#e2e2e2"/>',
                f'<text x="{left-10}" y="{y+5:.2f}" text-anchor="end" '
                f'font-family="sans-serif" font-size="12">{value:.1f}</text>',
            ]
        parts += [
            f'<line x1="{left}" y1="{top+panel_h}" x2="{left+panel_w}" '
            f'y2="{top+panel_h}" stroke="#333"/>',
            f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top+panel_h}" stroke="#333"/>',
        ]
        for index, context in enumerate(contexts):
            x = x_pos(index)
            parts += [
                f'<line x1="{x:.2f}" y1="{top}" x2="{x:.2f}" y2="{top+panel_h}" '
                'stroke="#f0f0f0"/>',
                f'<text x="{x:.2f}" y="{top+panel_h+25}" text-anchor="middle" '
                f'font-family="sans-serif" font-size="12">{context}</text>',
            ]
        for series_index, decode in enumerate(decodes):
            color = colors[series_index % len(colors)]
            series = [
                (context, float(lookup[(context, decode)][key]) / decode)
                for context in contexts if (context, decode) in lookup
            ]
            points = " ".join(
                f"{x_pos(contexts.index(context)):.2f},{y_pos(value):.2f}"
                for context, value in series
            )
            parts.append(
                f'<polyline points="{points}" fill="none" stroke="{color}" '
                'stroke-width="3"/>'
            )
            for context, value in series:
                x, y = x_pos(contexts.index(context)), y_pos(value)
                parts += [
                    f'<circle cx="{x:.2f}" cy="{y:.2f}" r="4" fill="{color}"/>',
                    f'<text x="{x:.2f}" y="{y-9:.2f}" text-anchor="middle" '
                    f'font-family="sans-serif" font-size="10">{value:.2f}</text>',
                ]
            legend_x, legend_y = left + 18, top + 20 + series_index * 23
            parts += [
                f'<line x1="{legend_x}" y1="{legend_y}" x2="{legend_x+34}" '
                f'y2="{legend_y}" stroke="{color}" stroke-width="3"/>',
                f'<text x="{legend_x+42}" y="{legend_y+5}" font-family="sans-serif" '
                f'font-size="13">decode={decode}</text>',
            ]
        parts.append(
            f'<text x="{left+panel_w/2}" y="{height-30}" text-anchor="middle" '
            'font-family="sans-serif" font-size="15">Context length</text>'
        )
        # Keep the observed range available in the SVG source for auditing.
        parts.append(f"<!-- observed {title}: min={y_min:.6f}, max={max(values):.6f} -->")
    parts.append(
        f'<text x="25" y="{top+panel_h/2}" text-anchor="middle" '
        f'transform="rotate(-90 25 {top+panel_h/2})" '
        'font-family="sans-serif" font-size="15">GPU time per output token (ms)</text>'
    )
    parts.append("</svg>")
    path.write_text("\n".join(parts), encoding="utf-8")


def nvtx_ranges(db: sqlite3.Connection) -> list[tuple[str, int, int]]:
    tables = {row[0] for row in db.execute(
        "select name from sqlite_master where type='table'"
    )}
    columns = {row[1] for row in db.execute("pragma table_info(NVTX_EVENTS)")}
    join = (
        "left join StringIds s on n.textId=s.id"
        if "StringIds" in tables and "textId" in columns else ""
    )
    text = "n.text" if "text" in columns else "NULL"
    string = "s.value" if join else "NULL"
    text_id = "cast(n.textId as text)" if "textId" in columns else "NULL"
    query = (
        f"select coalesce({text},{string},{text_id}),n.start,n.end "
        f"from NVTX_EVENTS n {join} where n.end is not null"
    )
    return [
        (str(name), int(start), int(end))
        for name, start, end in db.execute(query) if name
    ]


def outside_model_phase_analysis(
    result_dir: Path, batch_size: int, context: int, decode: int
) -> dict[str, Any] | None:
    sqlite_path = result_dir / "nsys" / f"bs{batch_size}.sqlite"
    if not sqlite_path.is_file():
        return None
    db = sqlite3.connect(sqlite_path)
    try:
        ranges = nvtx_ranges(db)
        scenario = next(
            (
                (start, end) for name, start, end in ranges
                if (match := SCENARIO_RE.match(name))
                and int(match.group("bs")) == batch_size
                and int(match.group("input")) == context
                and int(match.group("output")) == decode
            ),
            None,
        )
        if scenario is None:
            return None
        scenario_start, scenario_end = scenario
        phases = sorted(
            (start, end)
            for name, start, end in ranges
            if start >= scenario_start and end <= scenario_end and PHASE_RE.match(name)
        )
        phase_starts = [start for start, _ in phases]

        def inside_phase(timestamp: int) -> bool:
            position = bisect.bisect_right(phase_starts, timestamp) - 1
            return position >= 0 and timestamp < phases[position][1]

        correlations: dict[int, bool] = {}
        for start, correlation in db.execute(
            "select start,correlationId from CUPTI_ACTIVITY_KIND_RUNTIME "
            "where correlationId is not null and start>=? and start<?",
            (scenario_start, scenario_end),
        ):
            correlations[int(correlation)] = inside_phase(int(start))

        names = dict(db.execute("select id,value from StringIds"))
        total_ns = 0
        outside_ns = 0
        kernels: dict[str, list[int]] = defaultdict(lambda: [0, 0])
        for start, end, correlation, name_id in db.execute(
            "select start,end,correlationId,shortName "
            "from CUPTI_ACTIVITY_KIND_KERNEL "
            "where correlationId is not null and end>start"
        ):
            state = correlations.get(int(correlation))
            if state is None:
                continue
            duration = int(end) - int(start)
            total_ns += duration
            if not state:
                outside_ns += duration
                name = str(names.get(name_id, name_id))
                kernels[name][0] += duration
                kernels[name][1] += 1
        return {
            "batch_size": batch_size,
            "context": context,
            "decode": decode,
            "scenario_kernel_ms": total_ns / 1e6,
            "outside_model_phase_ms": outside_ns / 1e6,
            "outside_model_phase_pct": outside_ns / total_ns * 100 if total_ns else 0.0,
            "kernels": {
                name: {"ms": values[0] / 1e6, "count": values[1]}
                for name, values in kernels.items()
            },
        }
    finally:
        db.close()


def kernel_sum(analysis: dict[str, Any], *patterns: str) -> float:
    return sum(
        float(values["ms"])
        for name, values in analysis["kernels"].items()
        if any(pattern in name for pattern in patterns)
    )


def largest_gemm(analysis: dict[str, Any]) -> tuple[str, float]:
    gemms = [
        (name, float(values["ms"]))
        for name, values in analysis["kernels"].items()
        if "gemm" in name.lower()
    ]
    return max(gemms, key=lambda item: item[1]) if gemms else ("N/A", 0.0)


def second_largest_gemm_ms(analysis: dict[str, Any]) -> float:
    gemms = sorted(
        (
            float(values["ms"])
            for name, values in analysis["kernels"].items()
            if "gemm" in name.lower()
        ),
        reverse=True,
    )
    return gemms[1] if len(gemms) > 1 else 0.0


def fmt(value: Any, digits: int = 2) -> str:
    return f"{float(value):.{digits}f}"


def ratio(first: float, last: float) -> str:
    return f"{last / first:.2f}×" if first else "N/A"


def write_report(
    path: Path, result_dir: Path, summary: list[dict[str, Any]],
    context: int, decode: int, context_trend_bs: int,
    selection_note: str = "",
) -> None:
    selected = trend_rows(summary, context, decode)
    context_selected = context_trend_rows(summary, context_trend_bs)
    first, last = selected[0], selected[-1]
    model = result_model_name(result_dir)
    endpoint_analyses = [
        outside_model_phase_analysis(result_dir, batch, context, decode)
        for batch in (selected[0]["batch_size"], selected[-1]["batch_size"])
    ]
    endpoint_analyses = [analysis for analysis in endpoint_analyses if analysis]
    lines = [
        f"# {model} Module 级 NSYS 分析报告",
        "",
        "## 分析范围",
        "",
        f"- 输入数据：`{result_dir / 'module_summary.csv'}`。",
        "- 本报告只分析最初 NSYS eager module attribution 结果。",
        "- `ncu_decode_step_summary.csv`、`ncu_decode_step_kernels.csv` 和 `.ncu-rep` "
        "均未读取、未参与汇总或结论，因为当前 NCU 目标动态子批次仍存在问题。",
        *( [f"- 趋势切片选择：{selection_note}"] if selection_note else [] ),
        "- 时间口径为 NSYS 根据 CUDA API `correlationId` 归属到 NVTX phase/module "
        "范围的 kernel、memcpy、memset duration sum。",
        "- 该时间是 GPU activity duration 求和，不是 NVTX 墙钟时间，也不是 GPU "
        "activity union；存在多 stream 并发时两种口径可能不同。",
        "- 模块测试启用了 eager mode，以保留 Python Attention/MLP 调用边界；不能将其 "
        "直接等同于 CUDA Graph 部署路径的端到端性能。",
        "",
        "## 输出文件",
        "",
        f"- 场景汇总：`module_scenario_summary.csv`，共 {len(summary)} 个场景。",
        f"- 趋势数据：`module_time_vs_bs_ctx{context}_dec{decode}.csv`。",
        f"- 趋势图：`module_time_vs_bs_ctx{context}_dec{decode}.svg`。",
        f"- Context/Decode 趋势数据："
        f"`decode_module_per_token_vs_context_bs{context_trend_bs}.csv`。",
        f"- Context/Decode 趋势图："
        f"`decode_module_per_token_vs_context_bs{context_trend_bs}.svg`。",
        "- 分析报告：`analysis_report.md`。",
        "",
        "## 汇总字段说明",
        "",
        "`module_scenario_summary.csv` 一行对应一个 BS/context/decode 场景，主要字段为：",
        "",
        "| 字段 | 含义 |",
        "|---|---|",
        "| `*_phase_gpu_ms` | 该 phase 内全部被关联 GPU activity 的 duration sum。 |",
        "| `*_attention_gpu_ms` | Attention NVTX 范围内的 GPU activity duration sum。 |",
        "| `*_mlp_gpu_ms` | MLP NVTX 范围内的 GPU activity duration sum。 |",
        "| `*_attention_plus_mlp_ms` | Attention 与 MLP 时间之和。 |",
        "| `*_other_gpu_ms` | `phase - attention - mlp`，主要包含 RMSNorm/Residual、embedding/final norm 等 phase 内模块外算子。 |",
        "| `*_covered_pct` | Attention+MLP 对该 phase GPU duration sum 的覆盖率。 |",
        "| `four_modules_gpu_ms` | Prefill/Decode 的 Attention/MLP 四部分总和。 |",
        "| `four_modules_covered_pct` | 四模块相对 Prefill+Decode phase 总时间的覆盖率。 |",
        "",
        f"## BS 趋势：context={context}, decode={decode}",
        "",
        "| BS | Prefill Attn ms | Prefill MLP ms | Decode Attn ms | Decode MLP ms | "
        "Prefill覆盖率 | Decode覆盖率 |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in selected:
        lines.append(
            f"| {row['batch_size']} | {fmt(row['prefill_attention_gpu_ms'])} | "
            f"{fmt(row['prefill_mlp_gpu_ms'])} | {fmt(row['decode_attention_gpu_ms'])} | "
            f"{fmt(row['decode_mlp_gpu_ms'])} | {fmt(row['prefill_covered_pct'])}% | "
            f"{fmt(row['decode_covered_pct'])}% |"
        )
    lines += [
        "",
        "## 自动趋势摘要",
        "",
        f"- BS 从 {first['batch_size']} 增至 {last['batch_size']} 时，Prefill Attention "
        f"由 {fmt(first['prefill_attention_gpu_ms'])} ms 增至 "
        f"{fmt(last['prefill_attention_gpu_ms'])} ms，增长 "
        f"{ratio(first['prefill_attention_gpu_ms'], last['prefill_attention_gpu_ms'])}。",
        f"- Prefill MLP 由 {fmt(first['prefill_mlp_gpu_ms'])} ms 增至 "
        f"{fmt(last['prefill_mlp_gpu_ms'])} ms，增长 "
        f"{ratio(first['prefill_mlp_gpu_ms'], last['prefill_mlp_gpu_ms'])}。",
        f"- Decode Attention 由 {fmt(first['decode_attention_gpu_ms'])} ms 增至 "
        f"{fmt(last['decode_attention_gpu_ms'])} ms，增长 "
        f"{ratio(first['decode_attention_gpu_ms'], last['decode_attention_gpu_ms'])}。",
        f"- Decode MLP 由 {fmt(first['decode_mlp_gpu_ms'])} ms 增至 "
        f"{fmt(last['decode_mlp_gpu_ms'])} ms，增长 "
        f"{ratio(first['decode_mlp_gpu_ms'], last['decode_mlp_gpu_ms'])}。",
        "",
        f"## Context/Decode 趋势：固定 BS={context_trend_bs}",
        "",
        "为了避免“decode token 更多，所以累计时间必然更长”掩盖单步成本，本节和第二张"
        "趋势图使用：",
        "",
        "```text",
        "模块 GPU 总时间 / output_len",
        "```",
        "",
        "即平均每个输出 token 的 Decode Attention/MLP GPU duration sum。这样可以同时"
        "观察 context 增长和 decode 序列逐渐变长对单步成本的影响。",
        "",
        "| Context | Decode | Attention ms/token | MLP ms/token |",
        "|---:|---:|---:|---:|",
    ]
    for row in context_selected:
        output_len = int(row["output_len"])
        lines.append(
            f"| {row['input_len']} | {output_len} | "
            f"{float(row['decode_attention_gpu_ms']) / output_len:.3f} | "
            f"{float(row['decode_mlp_gpu_ms']) / output_len:.3f} |"
        )
    lines += [
        "",
        "从该归一化结果可以看到：",
        "",
        "- 固定 decode 长度时，context 增大意味着每个 decode step 需要读取更长的 KV "
        "Cache，Decode Attention 的单 token 时间明显增加；",
        "- 固定 context 时，decode 长度增大意味着后续 step 的 KV Cache 越来越长，"
        "Decode Attention 的平均单 token 时间也会上升；",
        "- Decode MLP 不读取历史 KV Cache。在相同 BS 下，其每 token 计算形状基本不随 "
        "context 改变，因此各条曲线整体较平；",
        "- Decode MLP 的累计总时间仍会随 output_len 近似线性增加。“没有明显变化”特指"
        "归一化后的每 token MLP 成本对 context/KV 长度不敏感，并不是生成更多 token "
        "不增加 MLP 总时间。",
        "",
        "## 结果解释",
        "",
        "1. Prefill Attention 和 MLP 都会随 BS 增大而增长，因为 prefill token 总量为 "
        "`BS × context`；增长不必严格线性，实际还受 GEMM/Attention kernel 形状、"
        "并行度、分块调度和 GPU 利用率影响。",
        "2. Decode Attention 对 BS 与上下文/KV 长度均敏感；本图固定 context 和 decode，"
        "主要观察 BS 增大带来的并发 sequence 数与 KV 访问增长。",
        "3. Decode MLP 的算法工作量主要随每步 active token 数和 decode step 数变化，"
        "与 KV 长度没有 Attention 那样直接的关系。",
        "4. Attention+MLP 不会覆盖完整 phase。当前 vLLM 中每层两次 fused "
        "Residual+RMSNorm、embedding 和 final RMSNorm 等位于模块标签外；LM Head、"
        "logits、sampling 等甚至位于 `LlamaModel.forward()` phase 外。",
        "5. `estimated_logical_bytes` 是算法量估算，不是硬件计数器 HBM 流量。本报告不据此 "
        "判断真实 DRAM bandwidth 或 compute/memory bottleneck；该问题应在修复严格同步 "
        "decode batch 后重新使用 NCU 分析。",
        "",
        "## Attention/MLP 标签之外的完整 GPU 工作",
        "",
        "当前模块 NVTX 只包围 `LlamaAttention.forward()` 和 `LlamaMLP.forward()`。"
        "完整 GPU 工作结构如下：",
        "",
        "```text",
        "完整 GPU 工作",
        "├── LlamaModel",
        "│   ├── Embedding                         标签外",
        "│   ├── 每层 fused residual + RMSNorm     标签外",
        "│   ├── Attention                         标签内",
        "│   ├── MLP                               标签内",
        "│   └── Final RMSNorm                     标签外",
        "├── LM Head                               标签外",
        "├── Logits processing                     标签外",
        "├── Sampling                              标签外",
        "└── KV block/slot/token 状态更新          标签外",
        "```",
        "",
        "所以 Attention+MLP 与完整端到端 GPU 时间之间的差异不是推测，NSYS 已经实证：",
        "",
        "- 每层两次 `fused_add_rms_norm_kernel` 确实未计入 Attention/MLP；",
        "- final RMSNorm、embedding 也未计入；",
        "- LM Head、logits、sampling 和调度辅助 kernel 全部位于 "
        "`LlamaModel.forward()` 外；",
        "- 小 BS 下 LM Head、sampling、Norm 等固定或弱 BS 相关开销占比高；",
        "- 大 BS 下 Attention/MLP 主体占比提高，所以缺失比例下降。",
        "",
    ]
    for analysis in endpoint_analyses:
        batch = int(analysis["batch_size"])
        largest_name, largest_ms = largest_gemm(analysis)
        lines += [
            f"### BS={batch}：LlamaModel phase 外",
            "",
            f"- 整个场景 kernel duration sum："
            f"`{float(analysis['scenario_kernel_ms']):.3f} ms`；",
            f"- LlamaModel phase 外总计："
            f"`{float(analysis['outside_model_phase_ms']):.3f} ms`，占整个场景 "
            f"`{float(analysis['outside_model_phase_pct']):.2f}%`。",
            "",
            "| 类型 | 时间 |",
            "|---|---:|",
        ]
        if batch == selected[0]["batch_size"]:
            lines += [
                f"| LM Head GEMM | {largest_ms:.3f} ms |",
                f"| logits/index elementwise | "
                f"{kernel_sum(analysis, 'index_elementwise_kernel'):.3f} ms |",
                f"| Gumbel sampling | "
                f"{kernel_sum(analysis, '_gumbel_sample_kernel'):.3f} ms |",
                f"| KV block table 更新 | "
                f"{kernel_sum(analysis, '_gather_block_tables_kernel'):.3f} ms |",
                f"| sampler elementwise | "
                f"{kernel_sum(analysis, 'unrolled_elementwise_kernel'):.3f} ms |",
                f"| token post-update | "
                f"{kernel_sum(analysis, '_post_update_kernel'):.3f} ms |",
                f"| reduce kernel | {kernel_sum(analysis, 'reduce_kernel'):.3f} ms |",
                f"| slot mapping | "
                f"{kernel_sum(analysis, '_compute_slot_mappings_kernel'):.3f} ms |",
                "",
                f"BS={batch} 时，LM Head 是 Attention/MLP 之外最大的 GPU 开销。",
                "",
            ]
        else:
            other_gemm = second_largest_gemm_ms(analysis)
            kv_runtime = kernel_sum(
                analysis,
                "_apply_write", "_gather_block", "_get_num_sampled",
                "_combine_sampled", "_post_update", "_scatter_gather",
                "_compute_slot",
            )
            lines += [
                f"| LM Head GEMM | {largest_ms:.3f} ms |",
                f"| logits/sampling elementwise | "
                f"{kernel_sum(analysis, 'unrolled_elementwise_kernel'):.3f} ms |",
                f"| Gumbel sampling | "
                f"{kernel_sum(analysis, '_gumbel_sample_kernel'):.3f} ms |",
                f"| 其他 LM Head GEMM | {other_gemm:.3f} ms |",
                f"| KV/block/token update | 约 {kv_runtime:.1f} ms |",
                "",
            ]
        lines.append(
            f"<!-- largest GEMM kernel for BS={batch}: {largest_name} -->"
        )
        lines.append("")
    lines += [
        "### 与模块覆盖率的关系",
        "",
        "上述 phase 外数据与 `prefill_other_gpu_ms`/`decode_other_gpu_ms` 不是同一个集合：",
        "",
        "- `*_other_gpu_ms` 统计 `LlamaModel.forward()` phase 内、但 Attention/MLP "
        "标签外的活动，主要是 fused residual/RMSNorm、embedding、final RMSNorm；",
        "- 本节 phase 外数据统计整个 `llm.generate()` 场景内、但 "
        "`LlamaModel.forward()` 外的 kernel，主要是 LM Head、logits、sampling "
        "和运行时状态更新；",
        "- 两部分共同解释了四模块求和为什么小于完整端到端 GPU 工作。",
        "",
        "## 使用限制",
        "",
        "- 不要把本报告中的 NSYS module duration 与当前有问题的 NCU 单步表混合。",
        "- 跨 BS 使用了不同物理 GPU，趋势较大时可信；接近的点仍可能包含 GPU 个体、频率、"
        "温度及系统负载差异。",
        "- 当前每场景只有 1 个正式 profile iteration，缺少方差和置信区间；关键结论应增加"
        "重复次数验证。",
        "- 若与端到端 CUDA Graph GPU 时间比较，应同时说明 eager/CUDA Graph 和 "
        "duration-sum/activity-union 的口径差异。",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def available_modules(rows: list[dict[str, Any]]) -> list[str]:
    order = {module: index for index, module in enumerate(MODULES)}
    modules: set[str] = set()
    for row in rows:
        if "module" in row:
            modules.add(str(row["module"]))
        elif row.get("modules"):
            modules.update(
                item.strip()
                for item in str(row["modules"]).split(",")
                if item.strip()
            )
    return sorted(modules, key=lambda module: order.get(module, 999))


def aggregate(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:  # type: ignore[no-redef]
    groups: dict[tuple[int, int, int], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[(row["batch_size"], row["input_len"], row["output_len"])].append(row)

    output: list[dict[str, Any]] = []
    for (batch, context, decode), samples in sorted(groups.items()):
        modules = available_modules(samples)
        by_kind: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        for row in samples:
            by_kind[(row["phase"], row["module"])].append(row)
        missing = [
            f"{phase}/{module}"
            for phase in PHASES for module in modules
            if not by_kind[(phase, module)]
        ]
        if missing:
            raise ValueError(
                f"场景 BS={batch}, context={context}, decode={decode} 缺少：{missing}"
            )

        item: dict[str, Any] = {
            "model": samples[0]["model"],
            "gpu": samples[0]["gpu"],
            "batch_size": batch,
            "input_len": context,
            "output_len": decode,
            "modules": ",".join(modules),
            "sample_count": min(len(by_kind[key]) for key in by_kind),
            "gpu_time_source": samples[0]["gpu_time_source"],
            "cost_source": samples[0]["cost_source"],
        }
        total_tracked = 0.0
        total_phase = 0.0
        for phase in PHASES:
            phase_ms = mean(by_kind[(phase, modules[0])], "phase_gpu_ms")
            tracked_ms = 0.0
            phase_rows: list[dict[str, Any]] = []
            item[f"{phase}_phase_gpu_ms"] = phase_ms
            for module in modules:
                module_rows = by_kind[(phase, module)]
                phase_rows.extend(module_rows)
                module_ms = mean(module_rows, "module_gpu_ms")
                tracked_ms += module_ms
                item[f"{phase}_{module}_gpu_ms"] = module_ms
                item[f"{phase}_{module}_pct"] = module_ms / phase_ms * 100 if phase_ms else 0.0
                item[f"{phase}_{module}_call_count"] = round(mean(module_rows, "module_call_count"))
            item[f"{phase}_tracked_modules_gpu_ms"] = tracked_ms
            item[f"{phase}_other_gpu_ms"] = phase_ms - tracked_ms
            item[f"{phase}_covered_pct"] = tracked_ms / phase_ms * 100 if phase_ms else 0.0
            item[f"{phase}_phase_call_count"] = round(mean(phase_rows, "phase_call_count"))
            total_tracked += tracked_ms
            total_phase += phase_ms
        item["tracked_modules_gpu_ms"] = total_tracked
        item["prefill_plus_decode_phase_gpu_ms"] = total_phase
        item["all_phase_other_gpu_ms"] = (
            item["prefill_other_gpu_ms"] + item["decode_other_gpu_ms"]
        )
        item["tracked_modules_covered_pct"] = (
            total_tracked / total_phase * 100 if total_phase else 0.0
        )
        for legacy in ("attention", "mlp"):
            for phase in PHASES:
                item.setdefault(f"{phase}_{legacy}_gpu_ms", 0.0)
                item.setdefault(f"{phase}_{legacy}_pct", 0.0)
                item.setdefault(f"{phase}_{legacy}_call_count", 0)
        item["four_modules_gpu_ms"] = (
            item["prefill_attention_gpu_ms"] + item["prefill_mlp_gpu_ms"]
            + item["decode_attention_gpu_ms"] + item["decode_mlp_gpu_ms"]
        )
        item["four_modules_covered_pct"] = (
            item["four_modules_gpu_ms"] / total_phase * 100 if total_phase else 0.0
        )
        output.append(item)
    return output


def module_series(rows: list[dict[str, Any]], phase: str) -> list[tuple[str, str, str]]:
    colors = {
        "attention": "#1565c0",
        "mlp": "#d84315",
        "lm_head": "#ad1457",
        "router": "#00897b",
        "moe": "#6a1b9a",
        "shared_mlp": "#2e7d32",
        "dispatch": "#ef6c00",
        "combine": "#5d4037",
    }
    return [
        (f"{phase}_{module}_gpu_ms", module, colors.get(module, "#455a64"))
        for module in available_modules(rows)
        if f"{phase}_{module}_gpu_ms" in rows[0]
    ]


def write_trend_csv(  # type: ignore[no-redef]
    rows: list[dict[str, Any]], path: Path, context: int, decode: int
) -> None:
    selected = trend_rows(rows, context, decode)
    modules = available_modules(selected)
    fields = ["model", "gpu", "batch_size", "input_len", "output_len"]
    for phase in PHASES:
        fields.extend(f"{phase}_{module}_gpu_ms" for module in modules)
        fields.append(f"{phase}_other_gpu_ms")
        fields.append(f"{phase}_covered_pct")
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: row.get(key, 0.0) for key in fields} for row in selected)


def write_trend_svg(  # type: ignore[no-redef]
    rows: list[dict[str, Any]], path: Path, context: int, decode: int
) -> None:
    selected = trend_rows(rows, context, decode)
    width, height = 1320, 650
    top, bottom = 90, 90
    panel_w, panel_h = 520, height - top - bottom
    panels = [(90, "Prefill", module_series(selected, "prefill")), (730, "Decode", module_series(selected, "decode"))]
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="{width/2}" y="35" text-anchor="middle" font-family="sans-serif" font-size="22" font-weight="bold">{html.escape(str(selected[0]["model"]))}: Module GPU Time vs Batch Size</text>',
        f'<text x="{width/2}" y="62" text-anchor="middle" font-family="sans-serif" font-size="14">context={context}, decode={decode}; modules={html.escape(selected[0].get("modules", ""))}</text>',
    ]
    batches = [row["batch_size"] for row in selected]
    for left, title, series in panels:
        y_max = max(float(row.get(key, 0.0)) for row in selected for key, _, _ in series) * 1.12
        y_max = max(y_max, 1.0)
        x_pos = lambda index: left + index / max(len(selected) - 1, 1) * panel_w
        y_pos = lambda value: top + panel_h - value / y_max * panel_h
        parts.append(f'<text x="{left+panel_w/2}" y="{top-18}" text-anchor="middle" font-family="sans-serif" font-size="18" font-weight="bold">{title}</text>')
        for step in range(6):
            value = y_max * step / 5
            y = y_pos(value)
            parts.append(f'<line x1="{left}" y1="{y:.2f}" x2="{left+panel_w}" y2="{y:.2f}" stroke="#e2e2e2"/>')
            parts.append(f'<text x="{left-10}" y="{y+5:.2f}" text-anchor="end" font-family="sans-serif" font-size="12">{value:.1f}</text>')
        parts.append(f'<line x1="{left}" y1="{top+panel_h}" x2="{left+panel_w}" y2="{top+panel_h}" stroke="#333"/>')
        parts.append(f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top+panel_h}" stroke="#333"/>')
        for index, batch in enumerate(batches):
            x = x_pos(index)
            parts.append(f'<text x="{x:.2f}" y="{top+panel_h+24}" text-anchor="middle" font-family="sans-serif" font-size="12">{batch}</text>')
        for series_index, (key, label, color) in enumerate(series):
            points = " ".join(f'{x_pos(i):.2f},{y_pos(float(row.get(key, 0.0))):.2f}' for i, row in enumerate(selected))
            parts.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="3"/>')
            legend_x, legend_y = left + 18, top + 20 + series_index * 23
            parts.append(f'<line x1="{legend_x}" y1="{legend_y}" x2="{legend_x+34}" y2="{legend_y}" stroke="{color}" stroke-width="3"/>')
            parts.append(f'<text x="{legend_x+42}" y="{legend_y+5}" font-family="sans-serif" font-size="13">{html.escape(label)}</text>')
    parts.append("</svg>")
    path.write_text("\n".join(parts), encoding="utf-8")


def write_context_trend_csv(  # type: ignore[no-redef]
    rows: list[dict[str, Any]], path: Path, batch_size: int
) -> None:
    selected = context_trend_rows(rows, batch_size)
    modules = available_modules(selected)
    fields = ["model", "gpu", "batch_size", "input_len", "output_len"]
    fields.extend(f"decode_{module}_ms_per_output_token" for module in modules)
    output = []
    for row in selected:
        decode = int(row["output_len"])
        output.append({
            **{key: row[key] for key in ("model", "gpu", "batch_size", "input_len", "output_len")},
            **{
                f"decode_{module}_ms_per_output_token": float(row.get(f"decode_{module}_gpu_ms", 0.0)) / decode
                for module in modules
            },
        })
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(output)


def write_context_trend_svg(  # type: ignore[no-redef]
    rows: list[dict[str, Any]], path: Path, batch_size: int
) -> None:
    selected = context_trend_rows(rows, batch_size)
    context = min(row["input_len"] for row in selected)
    decode = min(row["output_len"] for row in selected)
    write_trend_svg(
        [row for row in selected if row["input_len"] == context and row["output_len"] == decode] or selected,
        path,
        context,
        decode,
    )


def write_report(  # type: ignore[no-redef]
    path: Path, result_dir: Path, summary: list[dict[str, Any]],
    context: int, decode: int, context_trend_bs: int,
    selection_note: str = "",
) -> None:
    selected = trend_rows(summary, context, decode)
    modules = available_modules(selected)
    model = result_model_name(result_dir)
    lines = [
        f"# {model} Module 级 NSYS 分析报告",
        "",
        "## 分析范围",
        "",
        f"- 输入数据：`{result_dir / 'module_summary.csv'}`。",
        f"- 识别到的模块：`{', '.join(modules)}`。",
        "- dense 模型通常包含 `attention/mlp/lm_head`；MoE 模型包含 "
        "`attention/router/moe/lm_head`，若可见还会包含 `shared_mlp`。",
        "- `router` 与 `moe` 来自 Python/NVTX 边界；`dispatch/combine` 通常隐藏在 fused MoE kernel 内，需结合 NCU kernel 明细解释。",
        f"- 趋势切片：context={context}, decode={decode}。",
        *( [f"- 自动切片调整：{selection_note}"] if selection_note else [] ),
        "",
        "## 输出文件",
        "",
        f"- 场景汇总：`module_scenario_summary.csv`，共 {len(summary)} 个场景。",
        f"- BS 趋势：`module_time_vs_bs_ctx{context}_dec{decode}.csv/.svg`。",
        f"- Decode per-token 趋势：`decode_module_per_token_vs_context_bs{context_trend_bs}.csv/.svg`。",
        "",
        "## BS 趋势表",
        "",
    ]
    header = ["BS"] + [f"Prefill {module} ms" for module in modules] + [f"Decode {module} ms" for module in modules] + ["Prefill覆盖率", "Decode覆盖率"]
    lines.append("| " + " | ".join(header) + " |")
    lines.append("|" + "|".join("---:" for _ in header) + "|")
    for row in selected:
        values = [str(row["batch_size"])]
        values.extend(fmt(row.get(f"prefill_{module}_gpu_ms", 0.0)) for module in modules)
        values.extend(fmt(row.get(f"decode_{module}_gpu_ms", 0.0)) for module in modules)
        values.extend([f"{fmt(row['prefill_covered_pct'])}%", f"{fmt(row['decode_covered_pct'])}%"])
        lines.append("| " + " | ".join(values) + " |")
    first, last = selected[0], selected[-1]
    lines += ["", "## 自动摘要", ""]
    for module in modules:
        lines.append(
            f"- Decode {module}: BS {first['batch_size']} 为 {fmt(first.get(f'decode_{module}_gpu_ms', 0.0))} ms，"
            f"BS {last['batch_size']} 为 {fmt(last.get(f'decode_{module}_gpu_ms', 0.0))} ms，"
            f"增长 {ratio(float(first.get(f'decode_{module}_gpu_ms', 0.0)), float(last.get(f'decode_{module}_gpu_ms', 0.0)))}。"
        )
    lines += [
        "",
        "## 使用限制",
        "",
        "- 本报告使用 NSYS correlationId 将 CUDA activity 归属到 NVTX module 范围。",
        "- `lm_head` 范围包围 `compute_logits()`，包括词表投影以及该调用内的 "
        "logits gather/裁剪；sampling 位于其后，不计入 `lm_head`。",
        "- MoE `moe` 表示 fused experts 整体，不等价于已拆开的 dispatch/expert/combine。",
        "- dispatch/combine 的结论必须来自 `ncu_strict_phase_kernels.csv` 中的 kernel 角色启发式或人工核名复核。",
        "- eager module attribution 不能直接替代 CUDA Graph 端到端 benchmark。",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = parse_args()
    resolved = resolve_paths(args)
    if resolved is None:
        return 0
    result_dir, output_dir = resolved
    output_dir.mkdir(parents=True, exist_ok=True)

    # Intentionally read only module_summary.csv. NCU files are excluded.
    rows = read_module_rows(result_dir / "module_summary.csv")
    summary = aggregate(rows)
    trend_context, trend_decode, trend_note = choose_trend_pair(
        summary, args.trend_context, args.trend_decode
    )
    context_trend_bs, bs_note = choose_context_trend_bs(summary, args.context_trend_bs)
    selection_note = "；".join(note for note in (trend_note, bs_note) if note)
    if selection_note:
        print(selection_note)
    write_csv(output_dir / "module_scenario_summary.csv", summary)
    write_trend_csv(
        summary,
        output_dir / f"module_time_vs_bs_ctx{trend_context}_dec{trend_decode}.csv",
        trend_context,
        trend_decode,
    )
    write_trend_svg(
        summary,
        output_dir / f"module_time_vs_bs_ctx{trend_context}_dec{trend_decode}.svg",
        trend_context,
        trend_decode,
    )
    write_context_trend_csv(
        summary,
        output_dir / (
            f"decode_module_per_token_vs_context_bs{context_trend_bs}.csv"
        ),
        context_trend_bs,
    )
    write_context_trend_svg(
        summary,
        output_dir / (
            f"decode_module_per_token_vs_context_bs{context_trend_bs}.svg"
        ),
        context_trend_bs,
    )
    write_report(
        output_dir / "analysis_report.md", result_dir, summary,
        trend_context, trend_decode, context_trend_bs, selection_note,
    )
    print(f"Module NSYS 分析完成：{result_model_name(result_dir)}")
    print(f"  原始 module 行数：{len(rows)}")
    print(f"  汇总场景数：{len(summary)}")
    print("  NCU 数据：未读取")
    print(f"  输出目录：{output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
