#!/usr/bin/env python3
"""Interactive browser UI for exploring benchmark CSV files and drawing trends.

The server uses only the Python standard library.  The browser renders charts as
SVG, so the vLLM environment does not need pandas, matplotlib, Gradio or
Streamlit.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import threading
import webbrowser
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse


TESTAGENT_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = TESTAGENT_ROOT.parents[1]
DEFAULT_RESULTS_ROOT = TESTAGENT_ROOT / "results"
DEFAULT_MODEL_ROOT = Path(os.environ.get("MODEL_ROOT", WORKSPACE_ROOT / "test_model"))
SUPPORTED_FILENAMES = {
    "summary.csv",
    "phase_statistics.csv",
    "host_gpu_summary.csv",
    "module_summary.csv",
    "ncu_strict_decode_summary.csv",
    "ncu_strict_phase_summary.csv",
    "ncu_strict_phase_comparison.csv",
}
SKIP_DIRECTORIES = {
    "analysis",
    "full_model_benchmark",
    "logs",
    "module_smoke",
    "raw",
    "nsys",
    "ncu",
    "ncu_csv",
    "ncu_module_smoke",
    "ncu_strict_phase",
    "ncu_strict_phase_csv",
    "raw_strict_phase",
    "logs_strict_phase",
    "xy_program_validation",
    "__pycache__",
}

LABELS = {
    "model": "模型",
    "model_name": "模型",
    "architecture": "模型架构",
    "model_type": "模型类型",
    "status": "状态",
    "batch_size": "BS",
    "input_len": "Context",
    "context_len": "Context",
    "output_len": "Decode",
    "decode_len": "Decode",
    "sequence_length": "序列长度",
    "gpu": "GPU",
    "profile_iter": "测量轮次",
    "phase": "阶段",
    "module": "模块",
    "layer_index": "层编号",
    "engine_init_seconds": "模型初始化时间",
    "latency_mean_seconds": "平均延迟",
    "latency_median_seconds": "延迟中位数",
    "latency_p95_seconds": "P95 延迟",
    "request_throughput_per_second": "请求吞吐",
    "output_token_throughput_per_second": "输出 Token 吞吐",
    "total_token_throughput_per_second": "总 Token 吞吐",
    "range_ms": "总区间时间",
    "gpu_busy_ms": "GPU Busy 时间",
    "host_framework_overhead_ms": "Host/框架时间",
    "gpu_busy_pct": "GPU 占比",
    "host_framework_overhead_pct": "Host 占比",
    "phase_gpu_ms": "Phase GPU 时间",
    "module_gpu_ms": "模块 GPU 时间",
    "module_pct_of_phase_gpu": "模块覆盖率",
    "estimated_flops": "估算 FLOPs",
    "estimated_hbm_bytes": "估算 HBM 访问量",
    "estimated_logical_bytes": "估算逻辑访存量",
    "estimated_arithmetic_intensity_flop_per_byte": "估算算术强度",
    "operational_intensity_flop_per_byte": "模型级算术强度",
    "achieved_tflops": "估算实际性能",
    "roofline_efficiency_percent": "Roofline 效率",
    "duration_ms": "NCU 时间",
    "duration_ns": "NCU 时间",
    "dram_bytes": "DRAM 访问量",
    "dram_read_bytes": "DRAM 读取量",
    "dram_write_bytes": "DRAM 写入量",
    "dram_total_bytes": "DRAM 总访问量",
    "l2_bytes": "L2 访问量",
    "l2_read_bytes": "L2 读取量",
    "l2_write_bytes": "L2 写入量",
    "l2_total_bytes": "L2 总访问量",
    "phase_call_count": "阶段调用次数",
    "module_call_count": "模块调用次数",
    "activity_count": "GPU Activity 数量",
}

KNOWN_DIMENSIONS = {
    "model",
    "model_name",
    "architecture",
    "model_type",
    "status",
    "batch_size",
    "input_len",
    "context_len",
    "output_len",
    "decode_len",
    "sequence_length",
    "profile_iter",
    "phase",
    "module",
    "layer_index",
}
HIDDEN_COLUMNS = {"gpu"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="启动交互式测试结果绘图界面")
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    parser.add_argument("--model-root", type=Path, default=DEFAULT_MODEL_ROOT)
    parser.add_argument(
        "--peak-tflops",
        type=float,
        help="仅用于没有硬件元数据的历史结果；需与带宽一起显式提供",
    )
    parser.add_argument(
        "--memory-bandwidth-tb-s",
        type=float,
        help="仅用于没有硬件元数据的历史结果；需与峰值一起显式提供",
    )
    parser.add_argument("--dtype-bytes", type=int, default=2)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--no-browser", action="store_true", help="不自动打开浏览器")
    parser.add_argument(
        "--check-only", action="store_true",
        help="只检查可发现的数据集并打印字段，不启动 UI",
    )
    return parser.parse_args()


def display_label(name: str) -> str:
    return LABELS.get(name, name.replace("_", " "))


def infer_unit(name: str) -> str:
    lowered = name.lower()
    if lowered.endswith("_seconds") or "latency" in lowered and "second" in lowered:
        return "s"
    if lowered.endswith("_ms") or "_ms_" in lowered:
        return "ms"
    if lowered.endswith("_ns") or "_ns_" in lowered:
        return "ns"
    if lowered.endswith("_pct") or lowered.endswith("_percent") or "percentage" in lowered:
        return "%"
    if "throughput" in lowered:
        return "token/s" if "token" in lowered else "request/s"
    if lowered.endswith("_bytes") or "dram_bytes" in lowered or "l2_bytes" in lowered:
        return "byte"
    if "tflop" in lowered:
        return "TFLOP/s"
    if lowered.endswith("_flops"):
        return "FLOP"
    if "flop_per_byte" in lowered or "arithmetic_intensity" in lowered:
        return "FLOP/byte"
    return ""


def find_model_config(model_root: Path, model_name: str) -> Path | None:
    """Find the real model config, preferring directories outside model_configs."""
    candidates = [
        path for path in model_root.rglob("config.json")
        if path.parent.name == model_name
    ]
    if not candidates:
        return None
    return min(candidates, key=lambda path: ("model_configs" in path.parts, len(path.parts)))


def model_theory(config_path: Path) -> dict[str, int]:
    """Read the same model dimensions used by the legacy model_analysis.py."""
    config = json.loads(config_path.read_text(encoding="utf-8"))
    hidden = int(config["hidden_size"])
    layers = int(config["num_hidden_layers"])
    heads = int(config["num_attention_heads"])
    kv_heads = int(config.get("num_key_value_heads", heads))
    head_dim = int(config.get("head_dim") or hidden // heads)
    intermediate = int(config["intermediate_size"])
    q_dim = heads * head_dim
    kv_dim = kv_heads * head_dim
    attention_params_per_layer = hidden * (q_dim + 2 * kv_dim + q_dim)
    num_experts = int(config.get("num_experts") or 0)
    experts_per_token = int(config.get("num_experts_per_tok") or 0)
    expert_intermediate = 0
    shared_intermediate = 0
    if num_experts and experts_per_token:
        expert_intermediate = int(config["moe_intermediate_size"])
        shared_intermediate = int(config.get("shared_expert_intermediate_size") or 0)
        intermediate = experts_per_token * expert_intermediate + shared_intermediate
    linear_params_per_layer = attention_params_per_layer + 3 * hidden * intermediate
    return {
        "hidden": hidden,
        "layers": layers,
        "kv_dim": kv_heads * head_dim,
        "intermediate": intermediate,
        "num_experts": num_experts,
        "experts_per_token": experts_per_token,
        "attention_params_per_layer": attention_params_per_layer,
        "shared_mlp_params_per_layer": 3 * hidden * shared_intermediate,
        "expert_params_per_expert_per_layer": 3 * hidden * expert_intermediate,
        "linear_params": layers * linear_params_per_layer,
        "lm_head_params": hidden * int(config["vocab_size"]),
    }


def estimate_model_work(
    row: dict[str, Any], theory: dict[str, int], dtype_bytes: int,
) -> dict[str, float]:
    """Apply the legacy whole-model FLOP/HBM approximation to one measured row."""
    batch = int(row["batch_size"])
    context = int(row["input_len"])
    decode = int(row["output_len"])
    layers = theory["layers"]
    hidden = theory["hidden"]
    kv_dim = theory["kv_dim"]
    intermediate = theory["intermediate"]
    token_count = batch * (context + decode)
    sum_len = decode * context + decode * (decode + 1) / 2.0
    linear_flops = 2.0 * theory["linear_params"] * token_count
    attention_flops = 4.0 * batch * layers * hidden * (context * context + sum_len)
    logits_flops = 2.0 * theory["lm_head_params"] * batch * (decode + 1)
    flops = linear_flops + attention_flops + logits_flops
    if theory["num_experts"] and theory["experts_per_token"]:
        attention_params = theory["layers"] * theory["attention_params_per_layer"]
        shared_params = theory["layers"] * theory["shared_mlp_params_per_layer"]
        expert_params = theory["layers"] * theory["expert_params_per_expert_per_layer"]
        prefill_experts = min(
            theory["num_experts"],
            max(theory["experts_per_token"], batch * context * theory["experts_per_token"]),
        )
        decode_experts_per_step = min(
            theory["num_experts"],
            max(theory["experts_per_token"], batch * theory["experts_per_token"]),
        )
        model_weight_params = (
            (attention_params + shared_params) * (decode + 1)
            + expert_params * (prefill_experts + decode * decode_experts_per_step)
            + theory["lm_head_params"] * (decode + 1)
        )
        weight_bytes = dtype_bytes * model_weight_params
    else:
        weight_bytes = dtype_bytes * (theory["linear_params"] + theory["lm_head_params"]) * (decode + 1)
    kv_write_bytes = dtype_bytes * 2.0 * layers * batch * kv_dim * (context + decode)
    kv_read_bytes = dtype_bytes * 2.0 * layers * batch * kv_dim * sum_len
    activation_bytes = dtype_bytes * token_count * layers * (8 * hidden + 2 * intermediate)
    hbm_bytes = weight_bytes + kv_write_bytes + kv_read_bytes + activation_bytes
    latency = float(row["latency_mean_seconds"])
    return {
        "estimated_flops": flops,
        "estimated_hbm_bytes": hbm_bytes,
        "operational_intensity_flop_per_byte": flops / hbm_bytes,
        "achieved_tflops": flops / latency / 1e12,
    }


def metric(name: str, label: str, unit: str) -> dict[str, str]:
    return {"name": name, "label": label, "unit": unit}


def whole_model_views(rows: list[dict[str, Any]], roofline: dict[str, Any]) -> list[dict[str, Any]]:
    views = [{
        "id": "model_trend",
        "label": "吞吐与延迟趋势",
        "description": "X 可选择 BS、Context 或 Decode；Y 只提供模型级吞吐与延迟。",
        "chart": "line",
        "rows": rows,
        "x_options": ["batch_size", "input_len", "output_len"],
        "dimensions": ["batch_size", "input_len", "output_len"],
        "y_options": [
            metric("output_token_throughput_per_second", "输出 Token 吞吐", "token/s"),
            metric("latency_mean_seconds", "平均延迟", "s"),
        ],
        "default_x": "batch_size",
        "default_y": ["output_token_throughput_per_second", "latency_mean_seconds"],
    }]
    if roofline.get("available"):
        views.append({
            "id": "model_roofline",
            "label": "整模型 Roofline",
            "description": "绘制全部测试点；固定 Context/Decode 只决定哪些点被放大并标注。",
            "chart": "roofline",
            "rows": rows,
            "dimensions": ["input_len", "output_len"],
            "roofline": roofline,
        })
    return views


def phase_roofline_views(
    rows: list[dict[str, Any]], roofline: dict[str, Any]
) -> list[dict[str, Any]]:
    if not roofline.get("available"):
        return []
    mapped_rows = []
    for row in rows:
        mapped = dict(row)
        mapped["operational_intensity_flop_per_byte"] = row.get(
            "phase_operational_intensity_flop_per_byte"
        )
        mapped["achieved_tflops"] = row.get("phase_achieved_tflops")
        mapped["roofline_efficiency_percent"] = row.get("phase_roofline_efficiency_percent")
        mapped["roofline_bound"] = row.get("phase_roofline_bound")
        mapped_rows.append(mapped)
    return [{
        "id": "phase_roofline",
        "label": "Prefill / Decode 阶段 Roofline",
        "description": "建议固定 phase=prefill 或 phase=decode 后分别解释瓶颈，避免混合阶段误导。",
        "chart": "roofline",
        "rows": mapped_rows,
        "dimensions": ["phase", "batch_size", "input_len", "output_len"],
        "roofline": roofline,
    }]


def read_baseline_latency_ms(results_root: Path, model_name: str) -> dict[tuple[int, int, int], float]:
    candidates = [
        results_root / f"single_model_{model_name}_cuda_graph_test" / "summary.csv",
        results_root / f"single_model_{model_name}_test" / "summary.csv",
    ]
    summary = next((path for path in candidates if path.is_file()), None)
    if summary is None:
        return {}
    output: dict[tuple[int, int, int], float] = {}
    with summary.open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            if row.get("status", "passed").lower() != "passed":
                continue
            key = (int(row["batch_size"]), int(row["input_len"]), int(row["output_len"]))
            output[key] = float(row["latency_mean_seconds"]) * 1000.0
    return output


def host_gpu_views(rows: list[dict[str, Any]], results_root: Path) -> list[dict[str, Any]]:
    if not rows:
        return []
    model_name = str(rows[0].get("model") or rows[0].get("model_name") or "")
    baseline = read_baseline_latency_ms(results_root, model_name)
    enriched = []
    for source in rows:
        row = dict(source)
        host = float(row["host_framework_overhead_ms"])
        gpu = float(row["gpu_busy_ms"])
        total = host + gpu
        key = (int(row["batch_size"]), int(row["input_len"]), int(row["output_len"]))
        model_latency = baseline.get(key)
        row.update({
            "host_gpu_total_ms": total,
            "host_to_gpu_ratio": host / gpu if gpu else None,
            "model_latency_ms": model_latency,
            "host_gpu_to_model_latency_ratio": (
                total / model_latency if model_latency else None
            ),
        })
        enriched.append(row)
    common = {
        "chart": "line", "rows": enriched,
        "x_options": ["batch_size", "input_len", "output_len"],
        "dimensions": ["batch_size", "input_len", "output_len"],
        "default_x": "batch_size",
    }
    return [
        {
            **common,
            "id": "host_gpu_breakdown",
            "label": "Host/GPU 时间与比值",
            "description": "X 可选择 BS、Context 或 Decode；Y 可选择 Host 时间、GPU 时间和 Host/GPU 比值。",
            "y_options": [
                metric("host_framework_overhead_ms", "Host/框架时间", "ms"),
                metric("gpu_busy_ms", "GPU Busy 时间", "ms"),
                metric("host_to_gpu_ratio", "Host/GPU 比值", "ratio"),
            ],
            "default_y": ["host_framework_overhead_ms", "gpu_busy_ms"],
        },
        {
            **common,
            "id": "host_gpu_baseline",
            "label": "Host+GPU 与模型延迟对照",
            "description": "只绘制能按 BS/Context/Decode 与模型级 CUDA Graph 基线匹配的点。",
            "rows": [row for row in enriched if row["model_latency_ms"] is not None],
            "y_options": [
                metric("host_gpu_total_ms", "Host+GPU 时间", "ms"),
                metric("model_latency_ms", "模型级平均延迟", "ms"),
            ],
            "default_y": ["host_gpu_total_ms", "model_latency_ms"],
        },
    ]


def average(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def module_scenario_rows(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[str]]:
    groups: dict[tuple[int, int, int], list[dict[str, Any]]] = {}
    modules = sorted({str(row["module"]) for row in rows})
    for row in rows:
        key = (int(row["batch_size"]), int(row["input_len"]), int(row["output_len"]))
        groups.setdefault(key, []).append(row)
    output = []
    for (batch, context, decode), samples in sorted(groups.items()):
        item: dict[str, Any] = {
            "batch_size": batch, "input_len": context, "output_len": decode,
        }
        found_phases = {str(row["phase"]) for row in samples}
        ordered_phases = [phase for phase in ("prefill", "decode") if phase in found_phases]
        ordered_phases.extend(sorted(found_phases - set(ordered_phases)))
        for phase in ordered_phases:
            phase_rows = [row for row in samples if row["phase"] == phase]
            phase_ms = average([float(row["phase_gpu_ms"]) for row in phase_rows])
            module_total = 0.0
            for module_name in modules:
                values = [
                    float(row["module_gpu_ms"]) for row in phase_rows
                    if row["module"] == module_name
                ]
                value = average(values)
                item[f"{phase}_{module_name}_gpu_ms"] = value
                module_total += value
            item[f"{phase}_phase_gpu_ms"] = phase_ms
            item[f"{phase}_other_gpu_ms"] = phase_ms - module_total
            item[f"{phase}_covered_pct"] = module_total / phase_ms * 100 if phase_ms else 0.0
        for module_name in modules:
            decode_ms = float(item.get(f"decode_{module_name}_gpu_ms", 0.0))
            item[f"decode_{module_name}_ms_per_token"] = decode_ms / decode if decode else 0.0
        output.append(item)
    return output, modules


def module_nsys_views(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    scenarios, modules = module_scenario_rows(rows)
    found_phases = {str(row["phase"]) for row in rows}
    phases = [phase for phase in ("prefill", "decode") if phase in found_phases]
    phases.extend(sorted(found_phases - set(phases)))
    stage_metrics = [
        metric(f"{phase}_{module_name}_gpu_ms", f"{phase.title()} {module_name.title()} GPU 时间", "ms")
        for phase in phases for module_name in modules
    ]
    stage_metrics.extend(
        metric(f"{phase}_covered_pct", f"{phase.title()} 覆盖率", "%")
        for phase in phases
    )
    component_metrics = []
    for phase in phases:
        component_metrics.extend(
            metric(f"{phase}_{module_name}_gpu_ms", f"{phase.title()} {module_name.title()}", "ms")
            for module_name in modules
        )
        component_metrics.append(metric(f"{phase}_other_gpu_ms", f"{phase.title()} phase 内其他", "ms"))
    per_token_metrics = [
        metric(f"decode_{module_name}_ms_per_token", f"Decode {module_name.title()} 单 Token 成本", "ms/token")
        for module_name in modules
        if any(f"decode_{module_name}_ms_per_token" in row for row in scenarios)
    ]
    common = {
        "chart": "line", "rows": scenarios,
        "dimensions": ["batch_size", "input_len", "output_len"],
    }
    return [
        {
            **common,
            "id": "module_stage_total",
            "label": "Prefill/Decode 模块总时间与覆盖率",
            "description": "X 可选择 BS、Context 或 Decode；Y 为各阶段、各模块 GPU 总时间及阶段覆盖率。",
            "x_options": ["batch_size", "input_len", "output_len"],
            "y_options": stage_metrics,
            "default_x": "batch_size",
            "default_y": [item["name"] for item in stage_metrics if item["unit"] == "ms"],
        },
        {
            **common,
            "id": "module_decode_per_token",
            "label": "Decode Attention/MLP 单 Token 成本",
            "description": "固定 BS，X 为 Context；每种 Decode 长度分别画线，Y=Decode 模块总时间/output length。",
            "x_options": ["input_len"],
            "y_options": per_token_metrics,
            "default_x": "input_len",
            "default_y": [item["name"] for item in per_token_metrics],
            "series_dimension": "output_len",
            "dimensions": ["batch_size", "input_len", "output_len"],
            "required_filters": ["batch_size"],
        },
        {
            **common,
            "id": "module_components",
            "label": "各模块 GPU 时间",
            "description": "模块列表来自实际测试标签；当前未单独标记的 LM Head 不会被错误显示。",
            "x_options": ["batch_size", "input_len", "output_len"],
            "y_options": component_metrics,
            "default_x": "batch_size",
            "default_y": [item["name"] for item in component_metrics],
        },
    ]


def ncu_views(rows: list[dict[str, Any]], source_name: str) -> list[dict[str, Any]]:
    enriched = []
    for source in rows:
        row = dict(source)
        if not row.get("phase"):
            row["phase"] = "decode" if "decode" in source_name else "unknown"
        for source_key, target_key in (
            ("dram_total_bytes", "dram_total_gb"),
            ("l2_bytes", "l2_total_gb"),
        ):
            value = row.get(source_key)
            row[target_key] = float(value) / 1e9 if value not in (None, "") else None
        enriched.append(row)
    available = {key for row in enriched for key, value in row.items() if value not in (None, "")}
    phases = sorted({str(row["phase"]) for row in enriched})
    phase_text = "、".join(phase.title() for phase in phases)
    common = {
        "chart": "line",
        "rows": enriched,
        "x_options": ["batch_size"],
        "dimensions": [name for name in ("batch_size", "phase", "module") if name in available],
        "default_x": "batch_size",
        "series_dimension": "module" if "module" in available else "",
        "default_filters": {"phase": "decode"},
        "required_filters": ["phase"],
    }
    specifications = [
        (
            "ncu_time_memory", "NCU 模块时间与访存量",
            "比较 Attention/MLP 的模块时间、DRAM 和 L2 访问量。",
            [
                metric("duration_ms", "模块时间", "ms"),
                metric("dram_total_gb", "DRAM 访问量", "GB"),
                metric("l2_total_gb", "L2 访问量", "GB"),
            ],
            ["duration_ms", "dram_total_gb"],
        ),
        (
            "ncu_bandwidth_utilization", "NCU 带宽与硬件利用率",
            "比较有效带宽，以及 DRAM、SM、Tensor Core 的利用率指标。",
            [
                metric("effective_dram_gb_s", "有效 DRAM 带宽", "GB/s"),
                metric("effective_l2_gb_s", "有效 L2 带宽", "GB/s"),
                metric("dram_throughput_pct_duration_weighted", "DRAM Throughput", "%"),
                metric("sm_throughput_pct_duration_weighted", "SM Throughput", "%"),
                metric("tensor_active_pct_duration_weighted", "Tensor Active", "%"),
            ],
            ["effective_dram_gb_s", "sm_throughput_pct_duration_weighted"],
        ),
        (
            "ncu_compute_intensity", "NCU 计算性能与算术强度",
            "比较估算实际性能和基于真实 DRAM 流量得到的算术强度。",
            [
                metric("estimated_achieved_tflops", "估算实际性能", "TFLOP/s"),
                metric("estimated_arithmetic_intensity_flop_per_dram_byte", "估算算术强度", "FLOP/byte"),
            ],
            ["estimated_achieved_tflops", "estimated_arithmetic_intensity_flop_per_dram_byte"],
        ),
    ]
    views = []
    for view_id, label, description, candidates, defaults in specifications:
        y_options = [item for item in candidates if item["name"] in available]
        if not y_options:
            continue
        views.append({
            **common,
            "id": view_id,
            "label": label,
            "description": f"{description} 当前数据包含阶段：{phase_text}。",
            "y_options": y_options,
            "default_y": [name for name in defaults if name in available],
        })
    return views


def parse_number(value: str) -> int | float | None:
    text = value.strip()
    if not text:
        return None
    try:
        number = float(text)
    except ValueError:
        return None
    if not math.isfinite(number):
        return None
    if number.is_integer() and not any(character in text.lower() for character in (".", "e")):
        return int(number)
    return number


def natural_key(value: Any) -> tuple[int, Any]:
    if isinstance(value, (int, float)):
        return 0, value
    number = parse_number(str(value))
    return (0, number) if number is not None else (1, str(value))


def dataset_kind(path: Path, columns: list[str]) -> str:
    names = set(columns)
    if {
        "phase",
        "phase_operational_intensity_flop_per_byte",
        "phase_achieved_tflops",
    } <= names:
        return "阶段 Roofline"
    if {"latency_mean_seconds", "output_token_throughput_per_second"} <= names:
        return "整模型"
    if {"gpu_busy_ms", "host_framework_overhead_ms"} <= names:
        return "Host/GPU"
    if {"phase", "module", "module_gpu_ms"} <= names:
        return "Attention/MLP 模块"
    if path.name.startswith("ncu_"):
        return "NCU"
    return "CSV"


@dataclass(frozen=True)
class DatasetEntry:
    dataset_id: str
    path: Path
    label: str
    kind: str


class DataCatalog:
    def __init__(
        self,
        results_root: Path,
        model_root: Path = DEFAULT_MODEL_ROOT,
        peak_tflops: float | None = None,
        memory_bandwidth_tb_s: float | None = None,
        dtype_bytes: int = 2,
    ):
        self.results_root = results_root.resolve()
        self.model_root = model_root.resolve()
        self.peak_tflops = peak_tflops
        self.memory_bandwidth_tb_s = memory_bandwidth_tb_s
        self.dtype_bytes = dtype_bytes
        self.entries: dict[str, DatasetEntry] = {}
        self.cache: dict[str, tuple[int, dict[str, Any]]] = {}
        self.refresh()

    def roofline_metadata(
        self, path: Path, rows: list[dict[str, Any]]
    ) -> dict[str, Any]:
        candidates = [
            path.parent / "roofline_hardware.json",
            path.parent / "analysis" / "roofline_hardware.json",
        ]
        metadata: dict[str, Any] = {}
        for candidate in candidates:
            if not candidate.is_file():
                continue
            try:
                metadata = json.loads(candidate.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            break
        if not metadata and rows:
            first = rows[0]
            metadata = {
                key: first.get(key)
                for key in (
                    "roofline_hardware_name",
                    "roofline_precision",
                    "roofline_peak_tflops",
                    "roofline_memory_bandwidth_tb_s",
                    "roofline_parameter_source",
                    "roofline_spec_reference",
                    "dtype_bytes",
                )
                if first.get(key) not in (None, "")
            }

        peak = parse_number(str(metadata.get("roofline_peak_tflops", "")))
        bandwidth = parse_number(
            str(metadata.get("roofline_memory_bandwidth_tb_s", ""))
        )
        if peak is None or bandwidth is None:
            if self.peak_tflops is not None and self.memory_bandwidth_tb_s is not None:
                peak = self.peak_tflops
                bandwidth = self.memory_bandwidth_tb_s
                metadata.update({
                    "roofline_hardware_name": "UI 手工覆盖（历史结果）",
                    "roofline_precision": "由 UI 参数提供",
                    "roofline_parameter_source": "analysis_ui_explicit_override",
                    "roofline_spec_reference": "",
                })
            else:
                return {
                    "available": False,
                    "reason": (
                        "结果中没有 roofline_hardware.json；为避免把当前机器或 A800 "
                        "参数误套到历史结果，未绘制 Roofline。可同时传入 "
                        "--peak-tflops 和 --memory-bandwidth-tb-s 手工确认"
                    ),
                }
        if peak <= 0 or bandwidth <= 0:
            return {"available": False, "reason": "Roofline 峰值或带宽不是正数"}
        return {
            "available": True,
            "peak_tflops": peak,
            "memory_bandwidth_tb_s": bandwidth,
            "ridge_flop_per_byte": peak / bandwidth,
            "dtype_bytes": int(metadata.get("dtype_bytes") or self.dtype_bytes),
            "hardware_name": metadata.get("roofline_hardware_name", "未记录"),
            "precision": metadata.get("roofline_precision", "未记录"),
            "parameter_source": metadata.get(
                "roofline_parameter_source", "未记录"
            ),
            "spec_reference": metadata.get("roofline_spec_reference", ""),
        }

    def refresh(self) -> None:
        entries: dict[str, DatasetEntry] = {}
        if not self.results_root.is_dir():
            self.entries = entries
            return
        candidates = []
        for path in self.results_root.rglob("*.csv"):
            relative = path.relative_to(self.results_root)
            parent_parts = [part.lower() for part in relative.parts[:-1]]
            allowed_analysis_csv = path.name in {"phase_statistics.csv"}
            if any(
                part in SKIP_DIRECTORIES or "smoke" in part or "validation" in part
                for part in parent_parts
            ) and not allowed_analysis_csv:
                continue
            if path.name not in SUPPORTED_FILENAMES:
                continue
            parent_name = path.parent.name
            if (
                path.name == "summary.csv"
                and parent_name.startswith("single_model_")
                and parent_name.endswith("_test")
                and not parent_name.endswith("_cuda_graph_test")
            ):
                cuda_graph_name = f"{parent_name[:-5]}_cuda_graph_test"
                if (path.parent.parent / cuda_graph_name / "summary.csv").is_file():
                    continue
            candidates.append(path.resolve())
        for index, path in enumerate(sorted(candidates), 1):
            try:
                with path.open(newline="", encoding="utf-8-sig") as stream:
                    columns = next(csv.reader(stream), [])
            except OSError:
                continue
            if not columns:
                continue
            kind = dataset_kind(path, columns)
            parent = (
                f"{path.parent.parent.parent.name} / {path.parent.parent.name}"
                if path.parent.name == "analysis" and len(path.parents) >= 3
                else path.parent.name
            )
            dataset_id = f"d{index}"
            label = f"{parent} · {kind}"
            if kind == "NCU":
                label += f" · {path.stem}"
            entries[dataset_id] = DatasetEntry(
                dataset_id=dataset_id,
                path=path,
                label=label,
                kind=kind,
            )
        self.entries = entries
        # 数据集 ID 由排序后的路径生成。刷新后清空缓存，避免新增文件使 ID
        # 顺序变化时误用另一个 CSV 的旧缓存。
        self.cache = {}

    def list_entries(self) -> list[dict[str, Any]]:
        return [
            {
                "id": entry.dataset_id,
                "label": entry.label,
                "kind": entry.kind,
                "path": str(entry.path),
            }
            for entry in self.entries.values()
        ]

    def load(self, dataset_id: str) -> dict[str, Any]:
        entry = self.entries.get(dataset_id)
        if entry is None:
            raise KeyError(f"未知数据集：{dataset_id}")
        modified = entry.path.stat().st_mtime_ns
        cached = self.cache.get(dataset_id)
        if cached and cached[0] == modified:
            return cached[1]

        with entry.path.open(newline="", encoding="utf-8-sig") as stream:
            raw_rows = list(csv.DictReader(stream))
        columns = list(raw_rows[0]) if raw_rows else []
        excluded_rows = 0
        if "status" in columns:
            usable = []
            for row in raw_rows:
                if row.get("status", "").strip().lower() in {"", "passed", "success", "completed"}:
                    usable.append(row)
                else:
                    excluded_rows += 1
            raw_rows = usable

        numeric_columns = []
        for column in columns:
            values = [row.get(column, "").strip() for row in raw_rows if row.get(column, "").strip()]
            if values and all(parse_number(value) is not None for value in values):
                numeric_columns.append(column)

        rows: list[dict[str, Any]] = []
        for raw in raw_rows:
            row: dict[str, Any] = {}
            for column in columns:
                value = raw.get(column, "").strip()
                row[column] = parse_number(value) if column in numeric_columns else value
            rows.append(row)

        roofline = self.roofline_metadata(entry.path, rows)
        if entry.kind == "整模型" and rows:
            model_name = str(rows[0].get("model_name") or rows[0].get("model") or "")
            config_path = find_model_config(self.model_root, model_name)
            if config_path is not None:
                try:
                    theory = model_theory(config_path)
                    derived_columns = [
                        "estimated_flops",
                        "estimated_hbm_bytes",
                        "operational_intensity_flop_per_byte",
                        "achieved_tflops",
                        "roofline_efficiency_percent",
                    ]
                    if not roofline.get("available"):
                        raise ValueError(roofline.get("reason", "缺少 Roofline 硬件参数"))
                    peak_tflops = float(roofline["peak_tflops"])
                    memory_bandwidth_tb_s = float(
                        roofline["memory_bandwidth_tb_s"]
                    )
                    dtype_bytes = int(roofline["dtype_bytes"])
                    ridge = peak_tflops / memory_bandwidth_tb_s
                    for row in rows:
                        estimates = estimate_model_work(row, theory, dtype_bytes)
                        roof = min(
                            peak_tflops,
                            memory_bandwidth_tb_s
                            * estimates["operational_intensity_flop_per_byte"],
                        )
                        row.update(estimates)
                        row["roofline_efficiency_percent"] = (
                            100.0 * estimates["achieved_tflops"] / roof if roof else 0.0
                        )
                    columns.extend(column for column in derived_columns if column not in columns)
                    numeric_columns.extend(
                        column for column in derived_columns if column not in numeric_columns
                    )
                    roofline["ridge_flop_per_byte"] = ridge
                    roofline["config_path"] = str(config_path)
                except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
                    roofline = {"available": False, "reason": str(error)}
            else:
                roofline = {
                    "available": False,
                    "reason": f"没有找到模型 {model_name} 的 config.json",
                }

        dimensions = []
        for column in columns:
            if column in HIDDEN_COLUMNS:
                continue
            values = sorted(
                {row[column] for row in rows if row[column] not in (None, "")},
                key=natural_key,
            )
            if column in KNOWN_DIMENSIONS or (column not in numeric_columns and 1 < len(values) <= 50):
                dimensions.append({
                    "name": column,
                    "label": display_label(column),
                    "values": values,
                })

        dimension_names = {item["name"] for item in dimensions}
        metrics = [
            {
                "name": column,
                "label": display_label(column),
                "unit": infer_unit(column),
            }
            for column in numeric_columns
            if column not in dimension_names and column not in HIDDEN_COLUMNS
        ]
        default_x = next(
            (name for name in ("batch_size", "input_len", "context_len", "output_len") if name in dimension_names),
            dimensions[0]["name"] if dimensions else "",
        )
        metric_names = {item["name"] for item in metrics}
        preferred = [
            "output_token_throughput_per_second",
            "latency_mean_seconds",
            "gpu_busy_ms",
            "host_framework_overhead_ms",
            "module_gpu_ms",
            "duration_ms",
        ]
        default_metrics = [name for name in preferred if name in metric_names][:2]
        if not default_metrics:
            default_metrics = [item["name"] for item in metrics[:1]]

        if entry.kind == "整模型":
            views = whole_model_views(rows, roofline)
        elif entry.kind == "阶段 Roofline":
            views = phase_roofline_views(rows, roofline)
        elif entry.kind == "Host/GPU":
            views = host_gpu_views(rows, self.results_root)
        elif entry.kind == "Attention/MLP 模块":
            views = module_nsys_views(rows)
        elif entry.kind == "NCU":
            views = ncu_views(rows, entry.path.name)
        else:
            views = []

        payload = {
            "id": entry.dataset_id,
            "label": entry.label,
            "kind": entry.kind,
            "path": str(entry.path),
            "row_count": len(rows),
            "excluded_rows": excluded_rows,
            "columns": columns,
            "dimensions": dimensions,
            "metrics": metrics,
            "default_x": default_x,
            "default_metrics": default_metrics,
            "default_group": "module" if "module" in dimension_names else "",
            "chart_types": ["trend", "roofline"] if roofline["available"] else ["trend"],
            "roofline": roofline,
            "views": views,
            "rows": rows,
        }
        self.cache[dataset_id] = modified, payload
        return payload


HTML_PAGE = r"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>LLM 测试结果交互绘图</title>
  <style>
    :root { --blue:#1957a6; --light:#f4f7fb; --border:#d7dfeb; --text:#1d2733; }
    * { box-sizing: border-box; }
    body { margin:0; font-family:Inter,"Noto Sans SC","Microsoft YaHei",sans-serif; color:var(--text); background:#eef2f7; }
    header { background:#173a63; color:white; padding:20px 28px; }
    header h1 { margin:0 0 6px; font-size:24px; }
    header p { margin:0; opacity:.85; font-size:14px; }
    main { max-width:1440px; margin:20px auto; padding:0 18px 32px; display:grid; grid-template-columns:380px 1fr; gap:18px; }
    .card { background:white; border:1px solid var(--border); border-radius:12px; box-shadow:0 2px 8px #18324b12; }
    .controls { padding:18px; align-self:start; position:sticky; top:12px; }
    .plot-card { padding:18px; min-height:720px; }
    h2 { font-size:18px; margin:0 0 14px; }
    h3 { font-size:15px; margin:18px 0 8px; }
    label { display:block; font-size:13px; font-weight:650; margin:12px 0 6px; }
    select, button { width:100%; border:1px solid #b9c5d5; border-radius:7px; background:white; padding:9px; font-size:14px; }
    select[multiple] { min-height:130px; }
    button { border:0; background:var(--blue); color:white; font-weight:700; cursor:pointer; margin-top:14px; }
    button.secondary { color:var(--blue); background:#eaf1fa; }
    button:disabled { opacity:.5; cursor:not-allowed; }
    .assistant { background:var(--light); border-left:4px solid var(--blue); padding:12px; border-radius:7px; font-size:13px; line-height:1.65; }
    .assistant strong { color:#123f72; }
    .filter-grid { display:grid; grid-template-columns:1fr 1fr; gap:8px; }
    .filter-grid label { margin-top:6px; }
    .hint { color:#607086; font-size:12px; margin-top:5px; line-height:1.5; }
    .hidden { display:none; }
    #message { min-height:22px; margin:10px 0; color:#a43b25; font-size:13px; }
    #plot { width:100%; min-height:610px; border:1px dashed #cbd4e0; border-radius:9px; display:flex; align-items:center; justify-content:center; overflow:auto; background:#fff; }
    #plot svg { min-width:860px; width:100%; height:auto; }
    .empty { color:#718096; text-align:center; line-height:1.8; padding:40px; }
    .actions { display:flex; gap:10px; }
    .actions button { width:auto; padding:9px 16px; }
    @media (max-width:920px) { main { grid-template-columns:1fr; } .controls { position:static; } }
  </style>
</head>
<body>
<header>
  <h1>LLM 测试结果交互绘图</h1>
  <p>选择已有测试数据和图像类型，自主组合指标、分组与固定条件。</p>
</header>
<main>
  <section class="card controls">
    <h2>绘图设置</h2>
    <label for="dataset">1. 选择数据</label>
    <select id="dataset"></select>
    <div id="dataInfo" class="assistant" style="margin-top:12px">正在读取测试结果……</div>

    <label for="chartType">2. 选择分析图</label>
    <select id="chartType"></select>
    <div id="viewHelp" class="hint"></div>

    <div id="trendControls">
      <label for="xColumn">3. 选择横轴</label>
      <select id="xColumn"></select>

      <label for="yColumns">4. 选择测量结果</label>
      <select id="yColumns" multiple></select>
      <div class="hint">指标数量不限；同单位共用一个纵轴，一张图最多使用两种单位。</div>
    </div>

    <div id="rooflineHelp" class="hint hidden">双对数 Roofline 会绘制全部测试点；下面固定的 Context、Decode 等条件用于放大并标注重点测试点。</div>

    <h3>5. 固定其他条件</h3>
    <div id="filters" class="filter-grid"></div>

    <button id="draw">生成图像</button>
    <button id="reset" class="secondary">恢复推荐选择</button>
  </section>

  <section class="card plot-card">
    <div class="actions">
      <button id="download" class="secondary" disabled>下载 SVG</button>
    </div>
    <div id="message"></div>
    <div id="plot"><div class="empty">数据加载完成后，在左侧选择关系并生成趋势图。</div></div>
  </section>
</main>
<script>
const state = { catalog: [], data: null, filterValues: {}, svgText: "", downloadName: "interactive_trend.svg" };
const colors = ["#1565c0", "#d84315", "#2e7d32", "#6a1b9a", "#00838f", "#ad1457", "#5d4037", "#455a64", "#f9a825", "#00897b", "#c62828", "#3949ab"];
const $ = id => document.getElementById(id);
const esc = value => String(value).replace(/[&<>"']/g, char => ({"&":"&amp;","<":"&lt;",">":"&gt;","\"":"&quot;","'":"&#39;"}[char]));
const dimensionLabels = {batch_size:"BS",input_len:"Context",context_len:"Context",output_len:"Decode",decode_len:"Decode",attention_sequence_length:"Attention 序列长度",phase:"阶段",module:"模块"};
const currentView = () => state.data?.views.find(view => view.id === $("chartType").value) || state.data?.views[0];
const metricByName = name => currentView()?.y_options?.find(item => item.name === name);
const dimensionByName = name => ({name,label:dimensionLabels[name]||name});
const pretty = value => {
  if (!Number.isFinite(value)) return "N/A";
  const absolute = Math.abs(value);
  if (absolute >= 1e9 || (absolute > 0 && absolute < 1e-3)) return value.toExponential(3);
  if (absolute >= 1000) return value.toLocaleString("en-US", {maximumFractionDigits:2});
  return value.toLocaleString("en-US", {maximumFractionDigits:4});
};

async function loadCatalog() {
  const response = await fetch("/api/catalog");
  const payload = await response.json();
  state.catalog = payload.datasets;
  const select = $("dataset");
  select.innerHTML = state.catalog.map(item => `<option value="${esc(item.id)}">${esc(item.label)}</option>`).join("");
  if (!state.catalog.length) {
    $("dataInfo").innerHTML = "没有发现可分析的汇总 CSV。请先运行测试程序。";
    return;
  }
  await loadDataset(state.catalog[0].id);
}

async function loadDataset(datasetId) {
  $("dataInfo").innerHTML = "正在读取数据……";
  const response = await fetch(`/api/dataset?id=${encodeURIComponent(datasetId)}`);
  if (!response.ok) {
    $("dataInfo").textContent = `读取失败：${await response.text()}`;
    return;
  }
  state.data = await response.json();
  state.filterValues = {};
  renderDatasetControls(true);
}

function renderDatasetControls(useDefaults) {
  const data = state.data;
  $("dataInfo").innerHTML = `<strong>数据助手：</strong>目前读取到 ${data.row_count} 行有效数据。<br>` +
    `<strong>可选择的分析图</strong><br>${data.views.map(view=>esc(view.label)).join("、") || "无"}<br>` +
    `物理 GPU 仅用于并行测试，不参与绘图。` +
    (data.excluded_rows ? `<br>已排除 ${data.excluded_rows} 行失败结果。` : "");

  $("chartType").innerHTML = data.views.map(view => `<option value="${esc(view.id)}">${esc(view.label)}</option>`).join("");
  renderViewControls(useDefaults);
}

function renderViewControls(useDefaults=true) {
  const view=currentView();
  if(!view) return showError("当前数据没有可用分析图。");
  state.filterValues={};
  const variableText=(view.dimensions||[]).map(name=>`${dimensionByName(name).label}：${valuesForDimension(view,name).join("、")}`).join("；");
  const resultText=(view.y_options||[]).map(item=>`${item.label}${item.unit?` (${item.unit})`:""}`).join("、");
  $("viewHelp").innerHTML=`${esc(view.description||"")}<br><strong>可用变量：</strong>${esc(variableText||"由 Roofline 固定")}<br>`+
    `<strong>可选结果：</strong>${esc(resultText||"Roofline 理论屋顶与实测点")}`;
  const roofline = view.chart === "roofline";
  $("trendControls").classList.toggle("hidden", roofline);
  $("rooflineHelp").classList.toggle("hidden", !roofline);
  $("xColumn").innerHTML=(view.x_options||[]).map(name=>`<option value="${esc(name)}">${esc(dimensionByName(name).label)}</option>`).join("");
  if(view.default_x) $("xColumn").value=view.default_x;
  $("yColumns").innerHTML=(view.y_options||[]).map(item=>`<option value="${esc(item.name)}">${esc(item.label)}${item.unit?` (${esc(item.unit)})`:""}</option>`).join("");
  for(const option of $("yColumns").options) option.selected=(view.default_y||[]).includes(option.value);
  renderFilters(useDefaults);
  drawChart();
}

function valuesForDimension(view,name) {
  return Array.from(new Set(view.rows.map(row=>row[name]).filter(value=>value!==null&&value!==undefined&&value!=="")))
    .sort((a,b)=>{const an=Number(a),bn=Number(b);return Number.isFinite(an)&&Number.isFinite(bn)?an-bn:String(a).localeCompare(String(b),"zh-CN",{numeric:true});});
}

function defaultFilterValue(view,name,values,required) {
  const preferred = {batch_size:512,input_len:512,context_len:512,output_len:512,decode_len:512,profile_iter:0,phase:"decode"};
  const configured=view.default_filters?.[name];
  if(configured!==undefined){const match=values.find(value=>String(value)===String(configured));if(match!==undefined)return String(match);}
  if (Object.prototype.hasOwnProperty.call(preferred, name)) {
    const match = values.find(value => String(value) === String(preferred[name]));
    if (match !== undefined) return String(match);
  }
  return required && values.length ? String(values[0]) : "";
}

function renderFilters(useDefaults=false) {
  const view=currentView();
  const x=view.chart==="roofline"?"":$("xColumn").value;
  const group=view.series_dimension||"";
  const dimensions=(view.dimensions||[]).filter(name=>name!==x&&name!==group&&(valuesForDimension(view,name).length>1||name==="phase"));
  const previous = {...state.filterValues};
  state.filterValues = {};
  $("filters").innerHTML = dimensions.map(name => {
    const values=valuesForDimension(view,name),required=(view.required_filters||[]).includes(name);
    const current = useDefaults ? defaultFilterValue(view,name,values,required) : (previous[name] ?? defaultFilterValue(view,name,values,required));
    state.filterValues[name] = current;
    return `<div><label for="filter_${esc(name)}">${esc(dimensionByName(name).label)}${required?"（必选）":""}</label>` +
      `<select class="filter" data-column="${esc(name)}" id="filter_${esc(name)}">` +
      `${required?"":`<option value="">全部</option>`}${values.map(value => `<option value="${esc(value)}" ${String(value)===current?"selected":""}>${esc(value)}</option>`).join("")}` +
      `</select></div>`;
  }).join("");
  document.querySelectorAll(".filter").forEach(select => select.addEventListener("change", event => {
    state.filterValues[event.target.dataset.column] = event.target.value;
  }));
}

function selectedMetrics() {
  return Array.from($("yColumns").selectedOptions).map(option => option.value);
}

function filterRows(rows) {
  const active = {...state.filterValues};
  document.querySelectorAll(".filter").forEach(select => active[select.dataset.column] = select.value);
  return rows.filter(row => Object.entries(active).every(([column, value]) => !value || String(row[column]) === value));
}

function aggregateSeries(rows, xName, yNames, groupName) {
  const grouped = new Map();
  for (const row of rows) {
    const x = row[xName];
    if (x === null || x === undefined || x === "") continue;
    const group = groupName ? String(row[groupName]) : "";
    for (let metricIndex=0; metricIndex<yNames.length; metricIndex++) {
      const yName = yNames[metricIndex];
      const rawY = row[yName];
      if (rawY === null || rawY === undefined || rawY === "") continue;
      const y = Number(rawY);
      if (!Number.isFinite(y)) continue;
      const key = `${metricIndex}\u0000${group}\u0000${x}`;
      if (!grouped.has(key)) grouped.set(key, {metricIndex, group, x, values:[]});
      grouped.get(key).values.push(y);
    }
  }
  const seriesMap = new Map();
  let aggregatedPoints = 0;
  for (const item of grouped.values()) {
    const key = `${item.metricIndex}\u0000${item.group}`;
    if (!seriesMap.has(key)) seriesMap.set(key, {metricIndex:item.metricIndex, group:item.group, points:[]});
    if (item.values.length > 1) aggregatedPoints++;
    seriesMap.get(key).points.push({x:item.x, y:item.values.reduce((a,b)=>a+b,0)/item.values.length, count:item.values.length});
  }
  const series = Array.from(seriesMap.values());
  for (const item of series) item.points.sort((a,b) => {
    const an=Number(a.x), bn=Number(b.x);
    return Number.isFinite(an)&&Number.isFinite(bn) ? an-bn : String(a.x).localeCompare(String(b.x), "zh-CN", {numeric:true});
  });
  return {series, aggregatedPoints};
}

function metricUnit(name) {
  return metricByName(name)?.unit || "无单位";
}

function axisLabel(axis) {
  if (axis.metricNames.length === 1) {
    const metric=metricByName(axis.metricNames[0]);
    return `${metric?.label||axis.metricNames[0]}${metric?.unit?` (${metric.unit})`:""}`;
  }
  const common={"ms":"时间 (ms)","s":"时间 (s)","ns":"时间 (ns)","ms/token":"单 Token 时间 (ms/token)","%":"百分比 (%)","ratio":"比值","token/s":"Token 吞吐 (token/s)","request/s":"请求吞吐 (request/s)","byte":"数据量 (byte)","GB":"数据量 (GB)","GB/s":"带宽 (GB/s)","FLOP":"计算量 (FLOP)","TFLOP/s":"性能 (TFLOP/s)","FLOP/byte":"算术强度 (FLOP/byte)"};
  return common[axis.unit] || axis.unit;
}

function drawChart() {
  if (currentView()?.chart === "roofline") return drawRoofline();
  return drawTrendChart();
}

function drawTrendChart() {
  if (!state.data) return;
  const view=currentView();
  const xName = $("xColumn").value;
  const yNames = selectedMetrics();
  const groupName = view.series_dimension||"";
  $("message").textContent = "";
  if (!xName) return showError("当前数据没有可作为横轴的变量。");
  if (!yNames.length) return showError("请至少选择一个测量结果。");
  const units=Array.from(new Set(yNames.map(metricUnit)));
  if (units.length > 2) return showError(`当前选择包含 ${units.length} 种单位（${units.join("、")}）。一张图最多使用两种单位。`);
  const rows = filterRows(view.rows);
  if (!rows.length) return showError("当前固定条件下没有数据，请调整筛选项。");
  const {series, aggregatedPoints} = aggregateSeries(rows, xName, yNames, groupName);
  if (!series.length) return showError("所选指标没有可绘制的数值。");

  const legendRows=Math.ceil(series.length/3);
  const width=1080, height=660+Math.max(0,legendRows-2)*20, left=92, right=units.length===2?100:45, top=82+legendRows*20, bottom=90;
  const plotW=width-left-right, plotH=height-top-bottom;
  const xValues = Array.from(new Set(series.flatMap(item => item.points.map(point => String(point.x)))))
    .sort((a,b) => { const an=Number(a),bn=Number(b); return Number.isFinite(an)&&Number.isFinite(bn)?an-bn:a.localeCompare(b,"zh-CN",{numeric:true}); });
  const xPos = value => left + (xValues.length===1 ? plotW/2 : xValues.indexOf(String(value))/(xValues.length-1)*plotW);
  const axes = units.map(unit => {
    const metricIndexes=yNames.map((name,index)=>metricUnit(name)===unit?index:-1).filter(index=>index>=0);
    const values=series.filter(item=>metricIndexes.includes(item.metricIndex)).flatMap(item=>item.points.map(point=>point.y));
    let min=Math.min(...values), max=Math.max(...values);
    if (min>=0) min=0;
    if (max===min) max=min+1;
    max += (max-min)*0.08;
    return {unit,min,max,metricNames:metricIndexes.map(index=>yNames[index])};
  });
  const axisForMetric = name => axes.find(axis=>axis.unit===metricUnit(name));
  const yPos = (value,axis) => top+plotH-(value-axis.min)/(axis.max-axis.min)*plotH;
  const parts=[`<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${width} ${height}" role="img">`, `<rect width="100%" height="100%" fill="white"/>`];
  const title = view.label;
  parts.push(`<text x="${width/2}" y="34" text-anchor="middle" font-size="22" font-weight="700" font-family="sans-serif">${esc(title)}</text>`);
  parts.push(`<text x="${width/2}" y="57" text-anchor="middle" font-size="12" fill="#607086" font-family="sans-serif">${esc(state.data.label)} · X=${esc(dimensionByName(xName).label)}</text>`);
  for (let tick=0; tick<=5; tick++) {
    const axis=axes[0], value=axis.min+(axis.max-axis.min)*tick/5, y=yPos(value,axis);
    parts.push(`<line x1="${left}" y1="${y}" x2="${left+plotW}" y2="${y}" stroke="#e3e8ef"/>`);
    parts.push(`<text x="${left-10}" y="${y+4}" text-anchor="end" font-size="11" font-family="sans-serif">${esc(pretty(value))}</text>`);
  }
  if (axes.length===2) for (let tick=0; tick<=5; tick++) {
    const axis=axes[1], value=axis.min+(axis.max-axis.min)*tick/5, y=yPos(value,axis);
    parts.push(`<text x="${left+plotW+10}" y="${y+4}" text-anchor="start" font-size="11" font-family="sans-serif">${esc(pretty(value))}</text>`);
  }
  parts.push(`<line x1="${left}" y1="${top}" x2="${left}" y2="${top+plotH}" stroke="#34495e"/>`, `<line x1="${left}" y1="${top+plotH}" x2="${left+plotW}" y2="${top+plotH}" stroke="#34495e"/>`);
  if (axes.length===2) parts.push(`<line x1="${left+plotW}" y1="${top}" x2="${left+plotW}" y2="${top+plotH}" stroke="#34495e"/>`);
  xValues.forEach((value,index) => {
    const x=xPos(value), rotate=xValues.length>9?` transform="rotate(-35 ${x} ${top+plotH+24})"`:"";
    parts.push(`<line x1="${x}" y1="${top+plotH}" x2="${x}" y2="${top+plotH+5}" stroke="#34495e"/>`, `<text x="${x}" y="${top+plotH+24}" text-anchor="middle" font-size="11" font-family="sans-serif"${rotate}>${esc(value)}</text>`);
  });
  const xLabel=dimensionByName(xName)?.label||xName;
  parts.push(`<text x="${left+plotW/2}" y="${height-24}" text-anchor="middle" font-size="14" font-family="sans-serif">${esc(xLabel)}</text>`);
  axes.forEach((axis,index) => {
    const x=index===0?24:width-18, rotate=index===0?-90:90, label=axisLabel(axis);
    parts.push(`<text x="${x}" y="${top+plotH/2}" text-anchor="middle" font-size="13" font-family="sans-serif" transform="rotate(${rotate} ${x} ${top+plotH/2})">${esc(label)}</text>`);
  });
  series.forEach((item,index) => {
    const color=colors[index%colors.length], metric=metricByName(yNames[item.metricIndex]), axis=axisForMetric(yNames[item.metricIndex]);
    const points=item.points.map(point=>`${xPos(point.x).toFixed(2)},${yPos(point.y,axis).toFixed(2)}`).join(" ");
    const groupLabel=item.group?`${dimensionByName(groupName).label}=${item.group}`:"";
    const label=`${metric?.label||yNames[item.metricIndex]}${groupLabel?` · ${groupLabel}`:""}`;
    parts.push(`<polyline points="${points}" fill="none" stroke="${color}" stroke-width="3"/>`);
    item.points.forEach(point => parts.push(`<circle cx="${xPos(point.x)}" cy="${yPos(point.y,axis)}" r="4.5" fill="${color}"><title>${esc(`${label}: ${pretty(point.y)} ${metric?.unit||""}; ${xLabel}=${point.x}${point.count>1?`; ${point.count} 行平均`:""}`)}</title></circle>`));
    const legendX=left+(index%3)*285, legendY=78+Math.floor(index/3)*19;
    parts.push(`<line x1="${legendX}" y1="${legendY}" x2="${legendX+24}" y2="${legendY}" stroke="${color}" stroke-width="3"/><text x="${legendX+30}" y="${legendY+4}" font-size="11" font-family="sans-serif">${esc(label)}</text>`);
  });
  parts.push("</svg>");
  state.svgText=parts.join("");
  state.downloadName="interactive_trend.svg";
  $("plot").innerHTML=state.svgText;
  $("download").disabled=false;
  if (aggregatedPoints) $("message").textContent=`提示：有 ${aggregatedPoints} 个横轴点包含多行数据，图中使用了平均值。可固定更多条件避免聚合。`;
}

function logTicks(low, high) {
  const values=[];
  for (let exponent=Math.floor(Math.log10(low)); exponent<=Math.ceil(Math.log10(high)); exponent++) {
    for (const multiplier of [1,2,5]) {
      const value=multiplier*10**exponent;
      if (value>=low && value<=high) values.push(value);
    }
  }
  return values;
}

function drawRoofline() {
  const view=currentView();
  if (!view?.roofline?.available) return showError("当前整模型数据无法生成 Roofline。");
  $("message").textContent="";
  const allRows=view.rows.filter(row=>Number(row.operational_intensity_flop_per_byte)>0 && Number(row.achieved_tflops)>0);
  if (!allRows.length) return showError("当前数据没有可用于 Roofline 的估算结果。");
  const highlighted=new Set(filterRows(allRows));
  const peak=Number(view.roofline.peak_tflops), bandwidth=Number(view.roofline.memory_bandwidth_tb_s);
  const ridge=peak/bandwidth;
  const intensities=allRows.map(row=>Number(row.operational_intensity_flop_per_byte));
  const performances=allRows.map(row=>Number(row.achieved_tflops));
  const xmin=Math.max(Math.min(...intensities)/2,0.1), xmax=Math.max(...intensities)*2;
  const ymin=Math.max(Math.min(...performances)/2,0.01), ymax=peak*1.35;
  const lx0=Math.log10(xmin), lx1=Math.log10(xmax), ly0=Math.log10(ymin), ly1=Math.log10(ymax);
  const width=1100,height=730,left=92,top=68,right=850,bottom=642;
  const sx=value=>left+(Math.log10(value)-lx0)/(lx1-lx0)*(right-left);
  const sy=value=>bottom-(Math.log10(value)-ly0)/(ly1-ly0)*(bottom-top);
  const parts=[`<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${width} ${height}" role="img">`,`<rect width="100%" height="100%" fill="white"/>`];
  parts.push(`<text x="${width/2}" y="30" text-anchor="middle" font-size="22" font-weight="700" font-family="sans-serif">${esc(view.label || "Roofline")}（双对数坐标）</text>`);
  parts.push(`<text x="${width/2}" y="52" text-anchor="middle" font-size="12" fill="#607086" font-family="sans-serif">${esc(state.data.label)}</text>`);
  logTicks(xmin,xmax).forEach(value=>{const x=sx(value);parts.push(`<line x1="${x}" y1="${top}" x2="${x}" y2="${bottom}" stroke="#e3e8ef"/><text x="${x}" y="${bottom+20}" text-anchor="middle" font-size="10" font-family="sans-serif">${esc(pretty(value))}</text>`);});
  logTicks(ymin,ymax).forEach(value=>{const y=sy(value);parts.push(`<line x1="${left}" y1="${y}" x2="${right}" y2="${y}" stroke="#e3e8ef"/><text x="${left-9}" y="${y+4}" text-anchor="end" font-size="10" font-family="sans-serif">${esc(pretty(value))}</text>`);});
  parts.push(`<line x1="${left}" y1="${top}" x2="${left}" y2="${bottom}" stroke="#34495e"/><line x1="${left}" y1="${bottom}" x2="${right}" y2="${bottom}" stroke="#34495e"/>`);
  const roof=[];
  for(let index=0;index<180;index++){const intensity=10**(lx0+(lx1-lx0)*index/179);roof.push(`${sx(intensity).toFixed(2)},${sy(Math.min(peak,bandwidth*intensity)).toFixed(2)}`);}
  parts.push(`<polyline points="${roof.join(" ")}" fill="none" stroke="#111" stroke-width="3"/><text x="${sx(Math.min(ridge,xmax))}" y="${sy(peak)-10}" text-anchor="middle" font-size="11" font-family="sans-serif">ridge ≈ ${pretty(ridge)} FLOP/byte</text>`);
  const batches=Array.from(new Set(allRows.map(row=>Number(row.batch_size)))).sort((a,b)=>a-b);
  const batchColor=new Map(batches.map((batch,index)=>[batch,colors[index%colors.length]]));
  allRows.forEach(row=>{
    const ai=Number(row.operational_intensity_flop_per_byte), performance=Number(row.achieved_tflops), chosen=highlighted.has(row), color=batchColor.get(Number(row.batch_size));
    const x=sx(ai),y=sy(performance),radius=chosen?5.5:3.2,opacity=chosen?1:0.55,bound=ai<ridge?"理论访存侧":"理论计算侧";
    parts.push(`<circle cx="${x}" cy="${y}" r="${radius}" fill="${color}" opacity="${opacity}" stroke="white" stroke-width="1"><title>${esc(`BS=${row.batch_size}, Context=${row.input_len}, Decode=${row.output_len}; AI=${pretty(ai)} FLOP/byte; 性能=${pretty(performance)} TFLOP/s; Roofline效率=${pretty(Number(row.roofline_efficiency_percent))}%; ${bound}`)}</title></circle>`);
    if(chosen) parts.push(`<text x="${x+7}" y="${y-7}" font-size="9" font-family="sans-serif">BS${esc(row.batch_size)}</text>`);
  });
  parts.push(`<text x="${(left+right)/2}" y="${bottom+50}" text-anchor="middle" font-size="13" font-family="sans-serif">模型级算术强度（估算 FLOP/byte，对数）</text><text x="25" y="${(top+bottom)/2}" text-anchor="middle" font-size="13" font-family="sans-serif" transform="rotate(-90 25 ${(top+bottom)/2})">估算实际性能（TFLOP/s，对数）</text>`);
  parts.push(`<text x="875" y="85" font-size="12" font-weight="700" font-family="sans-serif">测试点颜色</text>`);
  batches.forEach((batch,index)=>{const y=110+index*24;parts.push(`<circle cx="883" cy="${y-4}" r="5" fill="${batchColor.get(batch)}"/><text x="897" y="${y}" font-size="11" font-family="sans-serif">BS ${batch}</text>`);});
  parts.push(`<text x="${left}" y="${height-31}" font-size="10" font-family="sans-serif">Roof = min(${pretty(peak)} TFLOP/s, ${pretty(bandwidth)} TB/s × AI)。较大且带 BS 标签的点符合当前固定条件。</text>`);
  parts.push(`<text x="${left}" y="${height-16}" font-size="10" fill="#607086" font-family="sans-serif">硬件：${esc(view.roofline.hardware_name||"未记录")}；口径：${esc(view.roofline.precision||"未记录")}；来源：${esc(view.roofline.parameter_source||"未记录")}</text></svg>`);
  state.svgText=parts.join("");
  state.downloadName="interactive_roofline.svg";
  $("plot").innerHTML=state.svgText;
  $("download").disabled=false;
  if(!highlighted.size) $("message").textContent="当前固定条件没有匹配点；图中仍显示全部测试结果。";
}

function showError(message) {
  $("message").textContent=message;
  $("plot").innerHTML=`<div class="empty">${esc(message)}</div>`;
  $("download").disabled=true;
  state.svgText="";
}

$("dataset").addEventListener("change", event => loadDataset(event.target.value));
$("chartType").addEventListener("change", () => renderViewControls(true));
$("xColumn").addEventListener("change", () => renderFilters(false));
$("draw").addEventListener("click", drawChart);
$("reset").addEventListener("click", () => renderDatasetControls(true));
$("download").addEventListener("click", () => {
  if (!state.svgText) return;
  const blob=new Blob([state.svgText],{type:"image/svg+xml;charset=utf-8"});
  const link=document.createElement("a"); link.href=URL.createObjectURL(blob); link.download=state.downloadName; link.click(); URL.revokeObjectURL(link.href);
});
loadCatalog().catch(error => showError(`初始化失败：${error}`));
</script>
</body>
</html>
"""


def make_handler(catalog: DataCatalog) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def send_bytes(self, body: bytes, content_type: str, status: int = 200) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def send_json(self, payload: Any, status: int = 200) -> None:
            body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
            self.send_bytes(body, "application/json; charset=utf-8", status)

        def do_GET(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
            parsed = urlparse(self.path)
            if parsed.path == "/":
                self.send_bytes(HTML_PAGE.encode("utf-8"), "text/html; charset=utf-8")
                return
            if parsed.path == "/api/catalog":
                catalog.refresh()
                self.send_json({"results_root": str(catalog.results_root), "datasets": catalog.list_entries()})
                return
            if parsed.path == "/api/dataset":
                dataset_id = parse_qs(parsed.query).get("id", [""])[0]
                try:
                    self.send_json(catalog.load(dataset_id))
                except (KeyError, OSError, csv.Error, ValueError) as error:
                    self.send_json({"error": str(error)}, 400)
                return
            if parsed.path == "/api/health":
                self.send_json({"status": "ok", "datasets": len(catalog.entries)})
                return
            self.send_json({"error": "not found"}, 404)

        def log_message(self, format_string: str, *args: Any) -> None:
            if self.path.startswith("/api/") and " 400 " in (format_string % args):
                super().log_message(format_string, *args)

    return Handler


def print_check(catalog: DataCatalog) -> int:
    entries = catalog.list_entries()
    print(f"结果目录：{catalog.results_root}")
    print(f"发现 {len(entries)} 个可分析数据集：")
    for item in entries:
        payload = catalog.load(item["id"])
        print(f"- {item['label']} | {payload['row_count']} 行")
        for view in payload["views"]:
            x_names = ", ".join(display_label(name) for name in view.get("x_options", []))
            y_names = ", ".join(entry["label"] for entry in view.get("y_options", []))
            print(f"  · {view['label']} | X={x_names or '固定'} | Y={y_names or 'Roofline'}")
    return 0 if entries else 1


def main() -> int:
    args = parse_args()
    catalog = DataCatalog(
        args.results_root,
        args.model_root,
        args.peak_tflops,
        args.memory_bandwidth_tb_s,
        args.dtype_bytes,
    )
    if args.check_only:
        return print_check(catalog)
    if not catalog.entries:
        raise SystemExit(f"没有发现可分析的汇总 CSV：{catalog.results_root}")
    server = ThreadingHTTPServer((args.host, args.port), make_handler(catalog))
    actual_host, actual_port = server.server_address[:2]
    browser_host = "127.0.0.1" if actual_host in {"0.0.0.0", "::"} else actual_host
    url = f"http://{browser_host}:{actual_port}/"
    print(f"交互式分析界面已启动：{url}")
    print(f"已发现 {len(catalog.entries)} 个数据集；按 Ctrl+C 退出。")
    if not args.no_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n正在关闭交互式分析界面……")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
