#!/usr/bin/env python3
"""汇总整模型测试结果，生成趋势图和模型级 Roofline 分析。

只依赖 Python 标准库；若安装 safetensors，则通过文件元数据统计参数量，
不会把模型权重加载到内存。图形直接输出为 SVG。
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

from testagent_paths import DEFAULT_MODEL_ROOT, DEFAULT_RESULTS_ROOT, TEST_AGENT_ROOT

if str(TEST_AGENT_ROOT) not in sys.path:
    sys.path.insert(0, str(TEST_AGENT_ROOT))

from testagent.environment import discover_gpus
from testagent.hardware import resolve_roofline_hardware

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="分析 vLLM 单模型矩阵测试结果")
    parser.add_argument("--model-root", type=Path, default=DEFAULT_MODEL_ROOT)
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    parser.add_argument(
        "--model-dir", type=Path,
        help="跳过交互，直接分析指定模型目录",
    )
    parser.add_argument("--summary", type=Path, help="可选：覆盖默认 summary.csv")
    parser.add_argument("--output-dir", type=Path, help="可选：覆盖默认 analysis 目录")
    parser.add_argument("--trend-context", type=int, default=512)
    parser.add_argument("--trend-decode", type=int, default=512)
    parser.add_argument(
        "--peak-tflops", type=float,
        help="覆盖自动识别值：Roofline 使用的 dense BF16/FP16 Tensor Core 峰值",
    )
    parser.add_argument(
        "--memory-bandwidth-tb-s", type=float,
        help="覆盖自动识别值：Roofline 使用的 HBM 带宽",
    )
    parser.add_argument("--dtype-bytes", type=int, default=2)
    parser.add_argument("--roofline-hardware-name", default="未记录（直接调用分析脚本）")
    parser.add_argument(
        "--roofline-precision", default="BF16/FP16 dense Tensor Core"
    )
    parser.add_argument("--roofline-parameter-source", default="direct_script_arguments")
    parser.add_argument("--roofline-spec-reference", default="")
    return parser.parse_args()


def manifest_gpu_ids(summary_path: Path) -> list[int]:
    manifest_path = summary_path.parent / "manifest.json"
    if not manifest_path.is_file():
        return []
    try:
        settings = json.loads(manifest_path.read_text(encoding="utf-8")).get(
            "settings", {}
        )
    except (OSError, json.JSONDecodeError):
        return []
    assignments = settings.get("gpu_batch_assignments", [])
    return sorted({
        int(assignment["gpu"])
        for assignment in assignments
        if isinstance(assignment, dict) and "gpu" in assignment
    })


def resolve_hardware_arguments(args: argparse.Namespace, summary_path: Path) -> None:
    """Fill missing Roofline arguments without a model-specific silent fallback."""

    if args.peak_tflops is not None and args.memory_bandwidth_tb_s is not None:
        return
    gpus, warnings = discover_gpus()
    if not gpus:
        detail = "；".join(warnings) or "nvidia-smi 没有返回 GPU"
        raise SystemExit(
            f"无法自动确定 Roofline 参数：{detail}。请显式传入 "
            "--peak-tflops 和 --memory-bandwidth-tb-s"
        )
    selected = manifest_gpu_ids(summary_path) or [gpu.gpu for gpu in gpus]
    try:
        hardware = resolve_roofline_hardware(
            gpus,
            selected,
            peak_tflops=args.peak_tflops,
            memory_bandwidth_tb_s=args.memory_bandwidth_tb_s,
            dtype="bfloat16" if args.dtype_bytes == 2 else f"{args.dtype_bytes}-byte dtype",
            spec_reference=args.roofline_spec_reference or None,
        )
    except ValueError as error:
        raise SystemExit(str(error)) from error
    args.peak_tflops = hardware.peak_tflops
    args.memory_bandwidth_tb_s = hardware.memory_bandwidth_tb_s
    if args.roofline_hardware_name == "未记录（直接调用分析脚本）":
        args.roofline_hardware_name = hardware.hardware_name
    if args.roofline_parameter_source == "direct_script_arguments":
        args.roofline_parameter_source = hardware.parameter_source
    if not args.roofline_spec_reference:
        args.roofline_spec_reference = hardware.spec_reference
    if args.roofline_precision == "BF16/FP16 dense Tensor Core":
        args.roofline_precision = hardware.precision


def model_result_directory_name(model: Path, suffix: str = "_test") -> str:
    safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", model.name).strip("_")
    return f"single_model_{safe_name}{suffix}"


def model_result_directory(results_root: Path, model: Path) -> Path:
    """优先分析 CUDA Graph 正式结果，缺失时兼容历史 eager 结果。"""
    cuda_graph = results_root / model_result_directory_name(model, "_cuda_graph_test")
    if (cuda_graph / "summary.csv").is_file():
        return cuda_graph
    return results_root / model_result_directory_name(model)


def discover_models(root: Path) -> list[Path]:
    """发现具有 config、tokenizer 和权重的本地完整模型。"""
    weight_patterns = ("*.safetensors", "pytorch_model*.bin", "*.gguf")
    models = []
    for config in sorted(root.rglob("config.json")):
        directory = config.parent
        has_weights = any(any(directory.glob(pattern)) for pattern in weight_patterns)
        has_tokenizer = any(
            (directory / name).exists()
            for name in ("tokenizer.json", "tokenizer.model", "tokenizer_config.json")
        )
        if has_weights and has_tokenizer:
            models.append(directory.resolve())
    return models


def select_analysis_model(models: list[Path], results_root: Path) -> Path | None:
    """展示所有模型及测试状态，并读取用户选择。"""
    print(f"发现 {len(models)} 个完整模型：")
    for index, model in enumerate(models, 1):
        result_dir = model_result_directory(results_root, model)
        tested = result_dir.is_dir() and (result_dir / "summary.csv").is_file()
        status = "已测试" if tested else "未测试"
        print(f"  {index:2d}. {model.name} [{status}]")
    while True:
        try:
            choice = input("\n请输入要分析的模型编号（输入 q 退出）：").strip()
        except EOFError:
            print("\n未收到交互输入，分析已取消。")
            return None
        if choice.lower() in {"q", "quit", "exit"}:
            print("分析已取消。")
            return None
        try:
            index = int(choice)
        except ValueError:
            print("输入无效：请输入模型编号。")
            continue
        if 1 <= index <= len(models):
            return models[index - 1]
        print(f"编号超出范围：请输入 1～{len(models)}。")


def resolve_analysis_paths(args: argparse.Namespace) -> tuple[Path, Path, Path] | None:
    """确定模型、输入汇总与分析输出目录，并检查模型是否完成测试。"""
    if args.model_dir is not None:
        model_dir = args.model_dir.resolve()
        if not (model_dir / "config.json").is_file():
            raise SystemExit(f"无效模型目录，缺少 config.json：{model_dir}")
    else:
        models = discover_models(args.model_root)
        if not models:
            raise SystemExit(f"没有发现完整模型：{args.model_root}")
        selected = select_analysis_model(models, args.results_root)
        if selected is None:
            return None
        model_dir = selected

    result_dir = model_result_directory(args.results_root.resolve(), model_dir)
    summary = args.summary.resolve() if args.summary else result_dir / "summary.csv"
    if not summary.is_file() or (args.summary is None and not result_dir.is_dir()):
        print(
            f"模型 {model_dir.name} 还未完成测试，未找到结果目录或 summary.csv：\n"
            f"  {summary}\n请先运行 benchmark 测试该模型。"
        )
        return None
    output_dir = args.output_dir.resolve() if args.output_dir else result_dir / "analysis"
    return model_dir, summary, output_dir


def read_rows(path: Path) -> list[dict[str, Any]]:
    with path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    numeric_int = ("batch_size", "input_len", "output_len")
    numeric_float = (
        "engine_init_seconds", "latency_mean_seconds", "latency_median_seconds",
        "latency_p95_seconds", "request_throughput_per_second",
        "output_token_throughput_per_second", "total_token_throughput_per_second",
    )
    passed: list[dict[str, Any]] = []
    for row in rows:
        if row.get("status") != "passed":
            continue
        for key in numeric_int:
            row[key] = int(row[key])
        for key in numeric_float:
            row[key] = float(row[key])
        passed.append(row)
    return sorted(passed, key=lambda r: (r["input_len"], r["output_len"], r["batch_size"]))


def count_safetensor_parameters(model_dir: Path) -> int | None:
    try:
        from safetensors import safe_open
    except ImportError:
        return None
    total = 0
    for path in sorted(model_dir.glob("*.safetensors")):
        with safe_open(path, framework="pt", device="cpu") as file:
            for key in file.keys():
                total += math.prod(file.get_slice(key).get_shape())
    return total or None


def model_theory(model_dir: Path) -> dict[str, Any]:
    config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    hidden = int(config["hidden_size"])
    layers = int(config["num_hidden_layers"])
    heads = int(config["num_attention_heads"])
    kv_heads = int(config.get("num_key_value_heads", heads))
    head_dim = int(config.get("head_dim") or hidden // heads)
    intermediate = int(config["intermediate_size"])
    vocab = int(config["vocab_size"])
    q_dim = heads * head_dim
    kv_dim = kv_heads * head_dim
    # Q/K/V/O 与 gate/up/down 的矩阵参数；norm、bias 和 embedding lookup 忽略。
    attention_params_per_layer = hidden * (q_dim + 2 * kv_dim + q_dim)
    num_experts = int(config.get("num_experts") or 0)
    experts_per_token = int(config.get("num_experts_per_tok") or 0)
    expert_intermediate = 0
    shared_intermediate = 0
    if num_experts and experts_per_token:
        expert_intermediate = int(config["moe_intermediate_size"])
        shared_intermediate = int(config.get("shared_expert_intermediate_size") or 0)
        active_intermediate = experts_per_token * expert_intermediate + shared_intermediate
        mlp_params_per_layer = 3 * hidden * active_intermediate
    else:
        active_intermediate = intermediate
        mlp_params_per_layer = 3 * hidden * intermediate
    linear_params_per_layer = attention_params_per_layer + mlp_params_per_layer
    return {
        "model_name": model_dir.name,
        "hidden": hidden, "layers": layers, "heads": heads, "kv_heads": kv_heads,
        "head_dim": head_dim, "kv_dim": kv_dim, "intermediate": active_intermediate,
        "num_experts": num_experts, "experts_per_token": experts_per_token,
        "expert_intermediate": expert_intermediate,
        "shared_intermediate": shared_intermediate,
        "attention_params_per_layer": attention_params_per_layer,
        "shared_mlp_params_per_layer": 3 * hidden * shared_intermediate,
        "expert_params_per_expert_per_layer": 3 * hidden * expert_intermediate,
        "vocab": vocab, "linear_params": layers * linear_params_per_layer,
        "lm_head_params": hidden * vocab,
        "stored_parameters": count_safetensor_parameters(model_dir),
    }


def estimate_work(row: dict[str, Any], theory: dict[str, Any], dtype_bytes: int) -> dict[str, float]:
    batch = row["batch_size"]
    context = row["input_len"]
    decode = row["output_len"]
    layers = theory["layers"]
    hidden = theory["hidden"]
    kv_dim = theory["kv_dim"]
    intermediate = theory["intermediate"]
    token_count = batch * (context + decode)
    linear_flops = 2.0 * theory["linear_params"] * token_count
    # Prefill QK/PV + decode QK/PV；sum_len 是每个 decode step 可见的 KV 长度。
    sum_len = decode * context + decode * (decode + 1) / 2.0
    attention_flops = 4.0 * batch * layers * hidden * (context * context + sum_len)
    logits_flops = 2.0 * theory["lm_head_params"] * batch * (decode + 1)
    flops = linear_flops + attention_flops + logits_flops

    # 理想化下每次 prefill/decode forward 各读取一次权重。
    #
    # Dense 模型可以直接按整层 linear_params 估算。MoE 不能把“每个 token
    # 激活 top-k 个 expert”的 FLOPs 口径直接用于权重流量，否则在 prefill
    # 或 decode=1 的场景会严重低估 HBM bytes，并把算术强度抬到不合理的
    # 数百/上千 FLOP/byte。这里按一次 prefill 可能覆盖的 expert 集合，加上
    # 每个 decode step 可能覆盖的 expert 集合估算 expert 权重读取量。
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
    # 对非融合激活流量的近似；真实值随 kernel fusion、调度和 cache 命中变化。
    activation_bytes = dtype_bytes * token_count * layers * (8 * hidden + 2 * intermediate)
    total_bytes = weight_bytes + kv_write_bytes + kv_read_bytes + activation_bytes
    latency = row["latency_mean_seconds"]
    return {
        "estimated_flops": flops,
        "estimated_hbm_bytes": total_bytes,
        "operational_intensity_flop_per_byte": flops / total_bytes,
        "achieved_tflops": flops / latency / 1e12,
    }


def estimate_phase_work(
    row: dict[str, Any], theory: dict[str, Any], dtype_bytes: int, phase: str
) -> dict[str, float]:
    batch = row["batch_size"]
    context = row["input_len"]
    decode = row["output_len"]
    layers = theory["layers"]
    hidden = theory["hidden"]
    kv_dim = theory["kv_dim"]
    intermediate = theory["intermediate"]

    if phase == "prefill":
        tokens = batch * context
        attention_flops = 4.0 * batch * layers * hidden * context * context
        linear_flops = 2.0 * theory["linear_params"] * tokens
        flops = linear_flops + attention_flops
        kv_write_bytes = dtype_bytes * 2.0 * layers * batch * kv_dim * context
        kv_read_bytes = 0.0
        activation_bytes = dtype_bytes * tokens * layers * (8 * hidden + 2 * intermediate)
        if theory["num_experts"] and theory["experts_per_token"]:
            attention_params = theory["layers"] * theory["attention_params_per_layer"]
            shared_params = theory["layers"] * theory["shared_mlp_params_per_layer"]
            expert_params = theory["layers"] * theory["expert_params_per_expert_per_layer"]
            prefill_experts = min(
                theory["num_experts"],
                max(theory["experts_per_token"], batch * context * theory["experts_per_token"]),
            )
            weight_params = attention_params + shared_params + expert_params * prefill_experts
        else:
            weight_params = theory["linear_params"]
    elif phase == "decode":
        tokens = batch * decode
        sum_len = decode * context + decode * (decode + 1) / 2.0
        attention_flops = 4.0 * batch * layers * hidden * sum_len
        linear_flops = 2.0 * theory["linear_params"] * tokens
        logits_flops = 2.0 * theory["lm_head_params"] * batch * decode
        flops = linear_flops + attention_flops + logits_flops
        kv_write_bytes = dtype_bytes * 2.0 * layers * batch * kv_dim * decode
        kv_read_bytes = dtype_bytes * 2.0 * layers * batch * kv_dim * sum_len
        activation_bytes = dtype_bytes * tokens * layers * (8 * hidden + 2 * intermediate)
        if theory["num_experts"] and theory["experts_per_token"]:
            attention_params = theory["layers"] * theory["attention_params_per_layer"]
            shared_params = theory["layers"] * theory["shared_mlp_params_per_layer"]
            expert_params = theory["layers"] * theory["expert_params_per_expert_per_layer"]
            decode_experts_per_step = min(
                theory["num_experts"],
                max(theory["experts_per_token"], batch * theory["experts_per_token"]),
            )
            weight_params = (
                (attention_params + shared_params + theory["lm_head_params"]) * decode
                + expert_params * decode * decode_experts_per_step
            )
        else:
            weight_params = (theory["linear_params"] + theory["lm_head_params"]) * decode
    else:
        raise ValueError(f"unknown phase: {phase}")

    hbm_bytes = dtype_bytes * weight_params + kv_write_bytes + kv_read_bytes + activation_bytes
    return {
        "phase_estimated_flops": flops,
        "phase_estimated_hbm_bytes": hbm_bytes,
        "phase_operational_intensity_flop_per_byte": flops / hbm_bytes,
    }


def build_phase_rows(
    rows: list[dict[str, Any]], theory: dict[str, Any], dtype_bytes: int,
    peak_tflops: float, bandwidth_tb_s: float,
) -> list[dict[str, Any]]:
    first_token_latency = {
        (row["batch_size"], row["input_len"]): row["latency_mean_seconds"]
        for row in rows
        if row["output_len"] <= 1
    }
    ridge = peak_tflops / bandwidth_tb_s
    phase_rows: list[dict[str, Any]] = []
    for row in rows:
        for phase in ("prefill", "decode"):
            if phase == "prefill" and row["output_len"] > 1:
                continue
            if phase == "decode" and row["output_len"] <= 1:
                continue
            phase_row = {
                "model_name": row["model_name"],
                "phase": phase,
                "batch_size": row["batch_size"],
                "input_len": row["input_len"],
                "output_len": row["output_len"],
            }
            phase_row.update(estimate_phase_work(row, theory, dtype_bytes, phase))
            if phase == "prefill":
                phase_latency = row["latency_mean_seconds"]
                latency_source = "measured_first_token_or_decode1"
            else:
                prefill_latency = first_token_latency.get((row["batch_size"], row["input_len"]))
                if prefill_latency is not None and row["latency_mean_seconds"] > prefill_latency:
                    phase_latency = row["latency_mean_seconds"] - prefill_latency
                    latency_source = "total_minus_matching_decode1"
                else:
                    phase_latency = row["latency_mean_seconds"]
                    latency_source = "end_to_end_proxy_includes_prefill"
            phase_row["phase_latency_seconds"] = phase_latency
            phase_row["latency_source"] = latency_source
            phase_row["phase_achieved_tflops"] = (
                phase_row["phase_estimated_flops"] / phase_latency / 1e12
                if phase_latency > 0 else 0.0
            )
            roof = min(
                peak_tflops,
                bandwidth_tb_s * phase_row["phase_operational_intensity_flop_per_byte"],
            )
            phase_row["phase_roofline_bound"] = (
                "memory-bound side"
                if phase_row["phase_operational_intensity_flop_per_byte"] < ridge
                else "compute-bound side"
            )
            phase_row["phase_roofline_efficiency_percent"] = (
                100.0 * phase_row["phase_achieved_tflops"] / roof if roof else 0.0
            )
            phase_rows.append(phase_row)
    return phase_rows


def write_analysis_table(rows: list[dict[str, Any]], output: Path) -> None:
    fields = [
        "model_name", "batch_size", "input_len", "output_len",
        "roofline_hardware_name", "roofline_precision",
        "roofline_peak_tflops", "roofline_memory_bandwidth_tb_s",
        "roofline_parameter_source", "roofline_spec_reference",
        "latency_mean_seconds", "latency_median_seconds", "latency_p95_seconds",
        "request_throughput_per_second", "output_token_throughput_per_second",
        "total_token_throughput_per_second", "estimated_flops",
        "estimated_hbm_bytes", "operational_intensity_flop_per_byte", "achieved_tflops",
        "roofline_bound", "roofline_efficiency_percent",
    ]
    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_phase_table(rows: list[dict[str, Any]], output: Path) -> None:
    fields = [
        "model_name", "phase", "batch_size", "input_len", "output_len",
        "roofline_hardware_name", "roofline_precision",
        "roofline_peak_tflops", "roofline_memory_bandwidth_tb_s",
        "roofline_parameter_source", "roofline_spec_reference",
        "phase_latency_seconds", "latency_source", "phase_estimated_flops",
        "phase_estimated_hbm_bytes", "phase_operational_intensity_flop_per_byte",
        "phase_achieved_tflops", "phase_roofline_bound",
        "phase_roofline_efficiency_percent",
    ]
    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def svg_start(width: int, height: int, title: str) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<style>text{font-family:Arial,"Noto Sans CJK SC",sans-serif;fill:#222}.grid{stroke:#ddd;stroke-width:1}.axis{stroke:#333;stroke-width:1.5}.line{fill:none;stroke-width:2.5}.point{stroke:#fff;stroke-width:1}</style>',
        f'<rect width="100%" height="100%" fill="white"/><text x="{width/2}" y="28" text-anchor="middle" font-size="18" font-weight="bold">{html.escape(title)}</text>',
    ]


def linear_panel(svg: list[str], rows: list[dict[str, Any]], *, x: int, y: int, w: int, h: int,
                 key: str, title: str, color: str, unit: str) -> None:
    values = [float(r[key]) for r in rows]
    ymax = max(values) * 1.12 if values else 1.0
    batches = [r["batch_size"] for r in rows]
    # BS 是数值型自变量，横坐标必须按数值比例定位，不能把测试点等距排列。
    x_min = 0
    x_max = max(batches)
    left, top, right, bottom = x + 62, y + 35, x + w - 18, y + h - 48
    svg.append(f'<text x="{x+w/2}" y="{y+18}" text-anchor="middle" font-size="15" font-weight="bold">{html.escape(title)}</text>')
    for tick in range(6):
        value = ymax * tick / 5
        py = bottom - (bottom - top) * tick / 5
        svg.append(f'<line class="grid" x1="{left}" y1="{py}" x2="{right}" y2="{py}"/><text x="{left-8}" y="{py+4}" text-anchor="end" font-size="10">{value:.2g}</text>')
    x_tick_step = 32 if x_max >= 128 else max(1, math.ceil(x_max / 8))
    for value in range(x_min, x_max + 1, x_tick_step):
        px = left + (right-left) * (value-x_min) / (x_max-x_min)
        svg.append(f'<line class="grid" x1="{px}" y1="{top}" x2="{px}" y2="{bottom}"/><text x="{px}" y="{bottom+17}" text-anchor="middle" font-size="10">{value}</text>')
    svg.append(f'<line class="axis" x1="{left}" y1="{top}" x2="{left}" y2="{bottom}"/><line class="axis" x1="{left}" y1="{bottom}" x2="{right}" y2="{bottom}"/>')
    points = []
    for row in rows:
        px = left + (right-left) * (row["batch_size"]-x_min) / (x_max-x_min)
        py = bottom - (bottom-top) * float(row[key]) / ymax
        points.append(f"{px},{py}")
        svg.append(f'<circle class="point" cx="{px}" cy="{py}" r="4" fill="{color}"><title>BS={row["batch_size"]}, {key}={float(row[key]):.6g}</title></circle>')
        # 在点上方标注实际采样 BS；非均匀 BS 会按真实间距聚集。
        svg.append(f'<text x="{px}" y="{py-8}" text-anchor="middle" font-size="9" fill="{color}">{row["batch_size"]}</text>')
    svg.append(f'<polyline class="line" points="{" ".join(points)}" stroke="{color}"/>')
    svg.append(f'<text x="{(left+right)/2}" y="{bottom+38}" text-anchor="middle" font-size="11">Batch size</text><text transform="translate({x+14},{(top+bottom)/2}) rotate(-90)" text-anchor="middle" font-size="11">{html.escape(unit)}</text>')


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
        raise RuntimeError("没有可用的 context/decode 切片")
    chosen = pairs[0]
    note = (
        f"请求的趋势切片 context={requested_context}, decode={requested_decode} 不存在；"
        f"已自动改用 context={chosen[0]}, decode={chosen[1]}。"
    )
    return chosen[0], chosen[1], note


def write_trend_svg(rows: list[dict[str, Any]], output: Path, context: int, decode: int) -> None:
    selected = sorted(
        (r for r in rows if r["input_len"] == context and r["output_len"] == decode),
        key=lambda r: r["batch_size"],
    )
    if not selected:
        raise ValueError(f"no rows for context={context}, decode={decode}")
    model_name = str(selected[0]["model_name"])
    svg = svg_start(1120, 500, f"{model_name}: context={context}, decode={decode}")
    linear_panel(svg, selected, x=20, y=45, w=535, h=430, key="output_token_throughput_per_second", title="Output-token throughput vs BS", color="#1565c0", unit="token/s")
    linear_panel(svg, selected, x=565, y=45, w=535, h=430, key="latency_mean_seconds", title="Batch latency vs BS", color="#d84315", unit="seconds")
    svg.append("</svg>")
    output.write_text("\n".join(svg), encoding="utf-8")


def log_ticks(low: float, high: float) -> Iterable[float]:
    start = math.floor(math.log10(low))
    end = math.ceil(math.log10(high))
    for exponent in range(start, end + 1):
        for multiplier in (1, 2, 5):
            value = multiplier * 10 ** exponent
            if low <= value <= high:
                yield value


def write_roofline_svg(
    rows: list[dict[str, Any]], output: Path, peak_tflops: float,
    bandwidth_tb_s: float, trend_context: int, trend_decode: int, *,
    title: str = "Model-level Roofline with measured scenarios (Log-Log)",
    intensity_key: str = "operational_intensity_flop_per_byte",
    performance_key: str = "achieved_tflops",
    bound_key: str = "roofline_bound",
    footer: str | None = None,
) -> None:
    if not rows:
        return
    width, height = 1050, 720
    left, top, right, bottom = 90, 60, 820, 640
    intensities = [r[intensity_key] for r in rows]
    performances = [r[performance_key] for r in rows]
    # 标准 Roofline 使用双对数坐标，使跨数量级的算术强度和性能可同时观察。
    xmin, xmax = max(min(intensities) / 2.0, 0.1), max(intensities) * 2.0
    ymin, ymax = max(min(performances) / 2.0, 0.01), peak_tflops * 1.35
    lx0, lx1 = math.log10(xmin), math.log10(xmax)
    ly0, ly1 = math.log10(ymin), math.log10(ymax)
    sx = lambda v: left + (math.log10(v)-lx0)/(lx1-lx0)*(right-left)
    sy = lambda v: bottom - (math.log10(v)-ly0)/(ly1-ly0)*(bottom-top)
    svg = svg_start(width, height, title)
    for value in log_ticks(xmin, xmax):
        px = sx(value); svg.append(f'<line class="grid" x1="{px}" y1="{top}" x2="{px}" y2="{bottom}"/><text x="{px}" y="{bottom+20}" text-anchor="middle" font-size="10">{value:g}</text>')
    for value in log_ticks(ymin, ymax):
        py = sy(value); svg.append(f'<line class="grid" x1="{left}" y1="{py}" x2="{right}" y2="{py}"/><text x="{left-8}" y="{py+4}" text-anchor="end" font-size="10">{value:g}</text>')
    svg.append(f'<line class="axis" x1="{left}" y1="{top}" x2="{left}" y2="{bottom}"/><line class="axis" x1="{left}" y1="{bottom}" x2="{right}" y2="{bottom}"/>')
    samples = 160
    roof = []
    for i in range(samples):
        intensity = 10 ** (lx0 + (lx1-lx0)*i/(samples-1))
        performance = min(peak_tflops, bandwidth_tb_s * intensity)
        roof.append(f"{sx(intensity)},{sy(performance)}")
    svg.append(f'<polyline class="line" points="{" ".join(roof)}" stroke="#111"/>')
    ridge = peak_tflops / bandwidth_tb_s
    svg.append(f'<text x="{sx(min(ridge,xmax))}" y="{sy(peak_tflops)-9}" text-anchor="middle" font-size="11">ridge ≈ {ridge:.1f} FLOP/byte</text>')
    palette = ["#1565c0", "#00897b", "#7b1fa2", "#ef6c00", "#c62828", "#5d4037", "#455a64", "#6a1b9a"]
    batches = sorted({r["batch_size"] for r in rows})
    colors = {batch: palette[i % len(palette)] for i, batch in enumerate(batches)}
    for row in rows:
        px, py = sx(row[intensity_key]), sy(row[performance_key])
        chosen = row["input_len"] == trend_context and row["output_len"] == trend_decode
        radius = 5 if chosen else 3.2
        phase = f', phase={row["phase"]}' if "phase" in row else ""
        svg.append(f'<circle class="point" cx="{px}" cy="{py}" r="{radius}" fill="{colors[row["batch_size"]]}"><title>BS={row["batch_size"]}, context={row["input_len"]}, decode={row["output_len"]}{phase}; AI={row[intensity_key]:.3f}; achieved={row[performance_key]:.3f} TFLOP/s; {row[bound_key]}</title></circle>')
        if chosen:
            svg.append(f'<text x="{px+6}" y="{py-6}" font-size="9">BS{row["batch_size"]}</text>')
    legend_x = 850
    svg.append(f'<text x="{legend_x}" y="80" font-size="12" font-weight="bold">Point color</text>')
    for i, batch in enumerate(batches):
        yy = 105 + i*23
        svg.append(f'<circle cx="{legend_x+7}" cy="{yy-4}" r="5" fill="{colors[batch]}"/><text x="{legend_x+20}" y="{yy}" font-size="11">BS {batch}</text>')
    svg.append(f'<text x="{(left+right)/2}" y="{bottom+52}" text-anchor="middle" font-size="12">Operational intensity (estimated FLOP/byte, logarithmic scale)</text><text transform="translate(24,{(top+bottom)/2}) rotate(-90)" text-anchor="middle" font-size="12">Achieved performance (estimated TFLOP/s, logarithmic scale)</text>')
    svg.append(f'<text x="{left}" y="{height-20}" font-size="10">{html.escape(footer or f"Roof: min({peak_tflops:g} TFLOP/s, {bandwidth_tb_s:g} TB/s × intensity). Larger highlighted points: context={trend_context}, decode={trend_decode}.")}</text>')
    svg.append("</svg>")
    output.write_text("\n".join(svg), encoding="utf-8")


def write_report(rows: list[dict[str, Any]], theory: dict[str, Any], output: Path,
                 peak_tflops: float, bandwidth_tb_s: float, trend_context: int,
                 trend_decode: int, gpu_allocation_note: str,
                 trend_selection_note: str = "", *,
                 hardware_name: str, precision: str, parameter_source: str,
                 spec_reference: str) -> None:
    counts = defaultdict(int)
    for row in rows:
        counts[row["roofline_bound"]] += 1
    trend = sorted(
        (row for row in rows if row["input_len"] == trend_context
         and row["output_len"] == trend_decode),
        key=lambda row: row["batch_size"],
    )
    first, last = trend[0], trend[-1]
    throughput_gain = (
        last["output_token_throughput_per_second"]
        / first["output_token_throughput_per_second"]
    )
    latency_gain = last["latency_mean_seconds"] / first["latency_mean_seconds"]
    linear_scaling_efficiency = throughput_gain / (
        last["batch_size"] / first["batch_size"]
    ) * 100.0
    trend_memory = sum(row["roofline_bound"] == "memory-bound side" for row in trend)
    trend_compute = len(trend) - trend_memory
    max_efficiency = max(rows, key=lambda row: row["roofline_efficiency_percent"])
    trend_by_batch = {row["batch_size"]: row for row in trend}
    if 160 in trend_by_batch and 176 in trend_by_batch:
        plateau_left = trend_by_batch[160]
        plateau_right = trend_by_batch[176]
        plateau_tput_change = 100.0 * (
            plateau_right["output_token_throughput_per_second"]
            / plateau_left["output_token_throughput_per_second"] - 1.0
        )
        plateau_latency_change = 100.0 * (
            plateau_right["latency_mean_seconds"]
            / plateau_left["latency_mean_seconds"] - 1.0
        )
        plateau_observation = (
            f"- BS 160→176 时吞吐仅变化 {plateau_tput_change:.1f}%，而 latency 增加 "
            f"{plateau_latency_change:.1f}%，表现出局部平台/调度边界；BS {last['batch_size']} 时吞吐再次"
            "上升，说明 176 并非稳定的硬件饱和点，也可能受到 vLLM 分块调度、矩阵形状、"
            "三次测量样本较少或物理 GPU 个体差异的影响。"
        )
        roofline_examples = (
            f"以 context={trend_context}、decode={trend_decode} 为例，BS=160、176、"
            f"{last['batch_size']} 的估算 AI 分别为 "
            f"{plateau_left['operational_intensity_flop_per_byte']:.1f}、"
            f"{plateau_right['operational_intensity_flop_per_byte']:.1f}、"
            f"{last['operational_intensity_flop_per_byte']:.1f} FLOP/byte，全部仍低于 "
            f"{peak_tflops / bandwidth_tb_s:.1f} FLOP/byte。"
        )
        ridge_note = (
            "BS=160→176 确实出现过局部平台，但 BS=256 又上升，说明它更可能是某个"
            "调度/矩阵形状点或测量波动，而不能直接认定为 Roofline 拐点。"
        )
    else:
        available = ", ".join(str(row["batch_size"]) for row in trend)
        plateau_observation = (
            f"- 本次切片可用 BS 为 {available}，不包含旧版报告模板中的 BS 160 和 "
            "BS 176，因此不做 160→176 局部平台判断。应直接依据本次实际 BS 点观察"
            "吞吐和 latency 趋势。"
        )
        roofline_examples = (
            f"以 context={trend_context}、decode={trend_decode} 为例，本次最大 BS="
            f"{last['batch_size']} 的估算 AI 为 "
            f"{last['operational_intensity_flop_per_byte']:.1f} FLOP/byte，"
            f"{'低于' if last['operational_intensity_flop_per_byte'] < peak_tflops / bandwidth_tb_s else '高于或等于'} "
            f"ridge point {peak_tflops / bandwidth_tb_s:.1f} FLOP/byte。"
        )
        ridge_note = (
            f"本次没有采集 BS=160/176 这两个旧版对照点，因此不能讨论 160→176 的"
            f"局部平台；若目标是定位真实饱和点，应在同一 GPU 上增加 {first['batch_size']}～"
            f"{last['batch_size']} 区间内更密的采样点。"
        )
    report = f"""# {theory['model_name']} 性能分析

## 输出

- `scenario_statistics.csv`：{len(rows)} 个实测场景及理论估算列。
- `phase_statistics.csv`：将场景拆成 `prefill` / `decode` 两类阶段估算，供阶段 Roofline 使用。
- `throughput_latency_vs_bs.svg`：context={trend_context}、decode={trend_decode} 的吞吐/延迟趋势。
- `end_to_end_roofline.svg`：端到端混合 Roofline proxy，仅用于观察整体趋势。
- `prefill_roofline.svg`：Prefill 阶段 Roofline proxy，优先用于分析长 context 计算效率。
- `decode_roofline.svg`：Decode 阶段 Roofline proxy，优先用于分析生成阶段访存/KV Cache 压力。
- `roofline.svg`：兼容旧入口的端到端混合图副本，不建议单独用于瓶颈结论。
{f"- 趋势切片选择：{trend_selection_note}" if trend_selection_note else ""}

## `scenario_statistics.csv` 表头说明

该表一行对应一个 `batch_size × input_len × output_len` 场景。时间单位为秒，
吞吐单位为每秒，FLOPs/HBM 列是模型级估算而非硬件计数器实测。

| 列名 | 含义 |
|---|---|
| `model_name` | 模型名称。 |
| `batch_size` | 一次 `LLM.generate` 中同时提交的请求数。 |
| `input_len` | 每条请求的输入 context token 数。 |
| `output_len` | 每条请求计划生成的 decode token 数。 |
| `latency_mean_seconds` | 正式测量的 batch 端到端延迟算术平均值，包含整批请求完成前的全部时间。 |
| `latency_median_seconds` | 端到端延迟中位数，相比 mean 对单次异常更不敏感。 |
| `latency_p95_seconds` | 端到端延迟 P95；本实验每点仅 3 次，只能参考，不能当作稳定尾延迟。 |
| `request_throughput_per_second` | `batch_size / mean latency`，每秒完成的请求数。 |
| `output_token_throughput_per_second` | 每秒生成的 output token 数，是对比 decode 产能的主要吞吐指标。 |
| `total_token_throughput_per_second` | 每秒处理的 input+output token 总数；与 output throughput 口径不同，不应混用。 |
| `estimated_flops` | 根据模型结构、BS、context 和 decode 估算的本场景总浮点运算量。 |
| `estimated_hbm_bytes` | 估算的 HBM 数据移动量，包括权重、KV Cache 和激活读写。未精确建模 fusion 和 cache 命中。 |
| `operational_intensity_flop_per_byte` | 算术强度 `estimated_flops / estimated_hbm_bytes`，单位 FLOP/byte，是 Roofline 横坐标。 |
| `achieved_tflops` | `estimated_flops / latency_mean_seconds / 1e12`，为端到端时间折算的估算 TFLOP/s，不是 GPU 实际指令计数。 |
| `roofline_bound` | 根据算术强度与 ridge point 的相对位置，标记为 `memory-bound side` 或 `compute-bound side`。它表示理论区域，不是已证明的真实瓶颈。 |
| `roofline_efficiency_percent` | `achieved_tflops / min(计算峰值, 带宽×算术强度) × 100%`，表示实测点到估算 Roofline 屋顶的比例。 |

## 如何用 CSV 做后续分析

1. **先固定两个自变量再比较第三个。** 例如固定 `input_len=512`、
   `output_len=512`，按 `batch_size` 排序，观察 throughput 是否继续增长、
   latency 从哪个 BS 开始快速上升。不要直接比较 context/decode 都不同的行。
2. **分开看延迟与吞吐。** `latency_mean_seconds` 是整个 batch 的完成时间；
   `request_throughput_per_second` 和 token throughput 是总产能。较大 BS 下延迟与
   吞吐同时上升并不矛盾。
3. **检查稳定性。** 比较 mean、median 和 P95；若 mean 明显高于 median，
   说明存在慢样本。但当前只有 3 次测量，发现关键拐点后应补测 20～30 次。
4. **用 Roofline 筛选后续 profiler 目标。** 按 `operational_intensity_flop_per_byte` 和
   `roofline_bound` 筛选代表场景，再看 `roofline_efficiency_percent`。低效率且位于
   访存侧的点可优先检查 HBM/KV 流量；计算侧的低效率点可优先检查
   Tensor Core 利用率、occupancy 和矩阵形状。
5. **最终用 NSYS/NCU 验证，不把估算当实测。** NSYS 用于判断 Host 调度、
   GPU busy 和时间线空隙；只有需要回答“某个 kernel 为什么慢”时，再对少量
   kernel 使用 NCU 验证实际 FLOPs、DRAM throughput、cache、occupancy 等指标。

## 模型与硬件假设

- safetensors 存储参数量：{theory['stored_parameters']:,}。
- 层数/hidden/KV heads：{theory['layers']} / {theory['hidden']} / {theory['kv_heads']}。
- MoE experts/每 token 激活 experts：{theory['num_experts']} / {theory['experts_per_token']}（0 表示 Dense）。
- Roofline 硬件：{hardware_name}。
- 计算精度口径：{precision}（dense，不使用结构化稀疏峰值）。
- BF16 计算峰值：{peak_tflops:g} TFLOP/s；HBM 带宽：{bandwidth_tb_s:g} TB/s。
- 参数来源：{parameter_source}。
- 规格参考：{spec_reference or '未记录'}。
- Roofline ridge point：{peak_tflops / bandwidth_tb_s:.1f} FLOP/byte。
- 按估算算术强度分类：访存侧 {counts['memory-bound side']} 点，计算侧 {counts['compute-bound side']} 点。

## 吞吐与延迟随 BS 变化的理论预期

本实验中的 BS 是一次提交的完整请求数，而不是把一条请求拆成多份。固定
context 和 decode 后，总工作量近似随 BS 线性增加。增大 BS 能把同一层的请求
合并为更大的矩阵运算，分摊权重读取、kernel launch 和调度开销，因此 GPU
利用率及 token throughput 通常上升。但增长不会无限保持线性：达到 Tensor
Core、HBM 带宽、KV Cache 或调度器上限后，吞吐会趋于平台，甚至下降。

图中的 latency 是“整个 batch 全部完成”的时间，不是单个用户的 TTFT/TPOT。
由于大 BS 包含更多请求和 token，batch latency 理论上通常保持不变或增加；
如果吞吐提升足够快，它的增长会远慢于 BS。因而“吞吐增加、batch latency 也
增加”并不矛盾，代表系统用更长一点的批次时间完成了多得多的请求。

## 吞吐与延迟实测图分析

在 context={trend_context}、decode={trend_decode} 的切片中，BS 从
{first['batch_size']} 增至 {last['batch_size']}：

- output-token throughput 从 {first['output_token_throughput_per_second']:.1f}
  增至 {last['output_token_throughput_per_second']:.1f} token/s，提高
  {throughput_gain:.1f} 倍；相对于 BS 的 {last['batch_size']/first['batch_size']:.0f}
  倍增长，线性扩展效率约 {linear_scaling_efficiency:.1f}%。
- batch mean latency 从 {first['latency_mean_seconds']:.3f}s 增至
  {last['latency_mean_seconds']:.3f}s，仅增长 {latency_gain:.2f} 倍，明显慢于
  请求数增长，说明 batching 确实显著提高了总体处理效率。
{plateau_observation}

总体趋势符合理论预期：吞吐随 BS 增大而提高，batch latency 同时缓慢增加，
没有出现明显反常的整体倒退。{gpu_allocation_note}因此曲线仍可能混入 GPU
间差异；当前每场景仅测 3 次，P95 也不具备稳定尾延迟意义。若要严谨
确认局部平台，应在同一张 GPU 上轮换测试关键 BS，并随机测试顺序，
对关键点至少重复 20～30 次。

## Roofline 图分析

理论屋顶为 `min({peak_tflops:g} TFLOP/s, {bandwidth_tb_s:g} TB/s × AI)`，ridge
point 为 {peak_tflops / bandwidth_tb_s:.1f} FLOP/byte。点位于 ridge 左侧表示
理论上更容易受 HBM/数据搬运限制，右侧表示理论上更容易受计算峰值限制；它
描述的是潜在瓶颈区域，不表示测试点已经贴近屋顶。

LLM 推理中的 prefill 和 decode 不应混在一张 Roofline 中下最终结论：prefill
通常长 context GEMM 比例高、权重复用强，更偏计算效率；decode 逐 token 生成、
反复读取 KV Cache 和权重，更容易表现为访存瓶颈。因此本报告保留
`end_to_end_roofline.svg` 作为整体趋势图，但更推荐使用
`prefill_roofline.svg` 和 `decode_roofline.svg` 分阶段解释瓶颈。

{len(rows)} 个场景中有 {counts['memory-bound side']} 个位于访存侧、
{counts['compute-bound side']} 个位于计算侧。context={trend_context}、
decode={trend_decode} 的 {len(trend)} 个重点点中，访存侧 {trend_memory} 个、计算侧
{trend_compute} 个；其算术强度随 BS 从
{first['operational_intensity_flop_per_byte']:.1f} 提高到
{last['operational_intensity_flop_per_byte']:.1f} FLOP/byte，
{'仍低于' if last['operational_intensity_flop_per_byte'] < peak_tflops / bandwidth_tb_s else '已经高于或等于'}
ridge。batching 会通过复用权重提高计算/访存比；但端到端混合图不应单独用于
判断 prefill 或 decode 的最终瓶颈。

所有点均明显低于理论屋顶。最高估算 Roofline 效率为
{max_efficiency['roofline_efficiency_percent']:.1f}%（BS={max_efficiency['batch_size']}、
context={max_efficiency['input_len']}、decode={max_efficiency['output_len']}）。这并不
能简单解释为“剩余比例都是某一种损失”：端到端时间还包含 sampling、调度、
Python/CUDA launch、非 Tensor Core 算子和同步；同时 FLOPs/HBM bytes 本身也是
模型级估算。当前 Roofline 适合观察 BS 增大使点向右上移动以及跨越 ridge 的
趋势，最终瓶颈仍应使用 NCU 的实际 FLOP、DRAM throughput 和 kernel 指标验证。

## 对当前三个关键现象的解释

### 1. 为什么到最大 BS={last['batch_size']} 仍没有出现理论平台？

首先必须区分两个单位不同的量：本图的 ridge point 是
`{peak_tflops / bandwidth_tb_s:.1f} FLOP/byte`，不是 `BS={peak_tflops / bandwidth_tb_s:.0f}`。
Roofline 的拐点条件是算术强度 AI 达到 {peak_tflops / bandwidth_tb_s:.1f} FLOP/byte，而不是 batch size 达到
156。只有在额外假设“AI 与 BS 数值近似相等”时，才能把 ridge 粗略换算成
BS≈{peak_tflops / bandwidth_tb_s:.0f}；对于包含 prefill、decode、GQA KV Cache、LM head 和 vLLM 调度的
端到端实验，这个近似并不成立。

{roofline_examples} 因此这些点在理论 Roofline 上仍处于
斜线段，随着 AI 增加，带宽屋顶本来就仍会升高，并不应该已经进入水平计算屋顶。

其次，即使某些场景跨过 ridge，Roofline 描述的也是硬件“可达到上限”，不是
程序必然贴着屋顶运行。当前测试点明显低于理论屋顶；随着 BS 增加，GEMM 形状、
Tensor Core 占用率和固定开销摊销仍可能改善，所以实测性能可以在越过理论 ridge
之后继续上升，直到真正碰到某个实现层面的瓶颈。

### 2. 为什么同一 BS 下 context/decode 不同，AI 和性能也不同？

AI 由 `总 FLOPs / 总 HBM bytes` 决定，不仅取决于 BS：

- Prefill Attention 的计算量近似随 context² 增长，而 QKV、激活和 KV 写入的
  数据量通常更接近随 context 线性增长；context 改变会改变计算/访存比例。
- Decode 每一步都要读取不断增长的历史 KV Cache。decode 越长，后期 Attention
  读取的 KV 越多，同时模型权重也会在每个 decode step 被使用，因此 FLOPs 和
  bytes 并不是按相同比例增长。
- 当前模型的 K/V head 配置会影响 KV 流量；若使用 GQA，K/V head 少于 Q head，
  其 KV 流量与普通 MHA 不同。LM
  head、MLP 和 Attention 在不同 context/decode 下的占比也会变化。
- 实际性能还受 prefill GEMM 与逐 token decode kernel 的比例、矩阵形状、KV
  Cache 命中、paged attention 和 scheduler chunking 影响。相同 AI 的两个场景
  也不保证得到相同 TFLOP/s。

所以 BS 主要控制跨请求的权重复用，而 context/decode 控制单请求内部的
Attention 计算量、KV Cache 流量和 prefill/decode 组成；三者共同决定点的位置。

### 3. 为什么吞吐曲线在 BS≈156 附近没有清晰拐点？

原因仍是“{peak_tflops / bandwidth_tb_s:.1f} FLOP/byte 不等于 BS={peak_tflops / bandwidth_tb_s:.0f}”。当前重点切片在 BS={last['batch_size']} 时 AI 为
{last['operational_intensity_flop_per_byte']:.1f} FLOP/byte，按本模型级估算尚未
到达 ridge，因此 BS={first['batch_size']}→{last['batch_size']} 期间吞吐继续提高符合 Roofline 方向。
{ridge_note}

此外，吞吐 `output tokens/s` 不是 TFLOP/s：不同 context/decode 下每个输出
token 对应的 FLOPs 和 KV 访问量不同。vLLM 还可能把一次提交的请求拆成多个
scheduler step，提交 BS 不等于每个 kernel 的实际 batch。当前 BS 点较稀疏、
每点只有三次测量，而且 BS 分片分布在多张 GPU 上，这些因素都会使拐点变得
不明显。若目标是定位真实饱和点，应在同一 GPU 上增加关键区间内的采样点，
记录每步实际 scheduled sequences/tokens，并结合 NCU 测得的 DRAM 与 Tensor
Core 利用率，而不是只用提交 BS 推断 ridge。

## 估算口径与限制

FLOPs 包含 Transformer 线性层、prefill/decode attention 的 QK/PV，以及生成位置
的 LM head。HBM 字节数包含理想化权重读取、KV Cache 读写和激活流量估算。
该模型级 Roofline 用于判断趋势，不是 NCU 硬件计数器结果；kernel fusion、L2
cache、paged attention、scheduler chunking 和非矩阵算子会造成偏差。图中点的
纵轴是“理论工作量 ÷ 实测端到端延迟”，不是 GPU 实际执行指令计数。
"""
    output.write_text(report, encoding="utf-8")


def main() -> int:
    args = parse_args()
    resolved = resolve_analysis_paths(args)
    if resolved is None:
        return 0
    model_dir, summary_path, output_dir = resolved
    rows = read_rows(summary_path)
    if not rows:
        raise SystemExit(f"没有可分析的 passed 场景：{summary_path}")
    resolve_hardware_arguments(args, summary_path)
    theory = model_theory(model_dir)
    peak = args.peak_tflops
    bandwidth = args.memory_bandwidth_tb_s
    roofline_metadata = {
        "roofline_hardware_name": args.roofline_hardware_name,
        "roofline_precision": args.roofline_precision,
        "roofline_peak_tflops": peak,
        "roofline_memory_bandwidth_tb_s": bandwidth,
        "roofline_parameter_source": args.roofline_parameter_source,
        "roofline_spec_reference": args.roofline_spec_reference,
        "dtype_bytes": args.dtype_bytes,
    }
    ridge = peak / bandwidth
    for row in rows:
        row.update(roofline_metadata)
        row.update(estimate_work(row, theory, args.dtype_bytes))
        roof = min(peak, bandwidth * row["operational_intensity_flop_per_byte"])
        row["roofline_bound"] = (
            "memory-bound side" if row["operational_intensity_flop_per_byte"] < ridge
            else "compute-bound side"
        )
        row["roofline_efficiency_percent"] = 100.0 * row["achieved_tflops"] / roof
    phase_rows = build_phase_rows(rows, theory, args.dtype_bytes, peak, bandwidth)
    for row in phase_rows:
        row.update(roofline_metadata)

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "roofline_hardware.json").write_text(
        json.dumps(roofline_metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    trend_context, trend_decode, trend_note = choose_trend_pair(
        rows, args.trend_context, args.trend_decode
    )
    if trend_note:
        print(trend_note)
    write_analysis_table(rows, output_dir / "scenario_statistics.csv")
    write_phase_table(phase_rows, output_dir / "phase_statistics.csv")
    write_trend_svg(rows, output_dir / "throughput_latency_vs_bs.svg", trend_context, trend_decode)
    write_roofline_svg(
        rows, output_dir / "end_to_end_roofline.svg", peak, bandwidth,
        trend_context, trend_decode,
        title="End-to-end Roofline proxy (Prefill + Decode mixed, Log-Log)",
        footer=(
            f"End-to-end proxy mixes prefill and decode; use prefill_roofline.svg "
            f"and decode_roofline.svg for bottleneck conclusions. Roof=min({peak:g} TFLOP/s, {bandwidth:g} TB/s × AI)."
        ),
    )
    write_roofline_svg(
        rows, output_dir / "roofline.svg", peak, bandwidth, trend_context, trend_decode,
        title="End-to-end Roofline proxy (Prefill + Decode mixed, Log-Log)",
        footer=(
            "Compatibility copy of end_to_end_roofline.svg. Do not use this mixed view "
            "alone for prefill/decode bottleneck conclusions."
        ),
    )
    prefill_rows = [row for row in phase_rows if row["phase"] == "prefill"]
    decode_rows = [row for row in phase_rows if row["phase"] == "decode"]
    write_roofline_svg(
        prefill_rows, output_dir / "prefill_roofline.svg", peak, bandwidth,
        trend_context, trend_decode,
        title="Prefill Roofline proxy (decode<=1 first-token rows, Log-Log)",
        intensity_key="phase_operational_intensity_flop_per_byte",
        performance_key="phase_achieved_tflops",
        bound_key="phase_roofline_bound",
        footer="Prefill view uses first-token/decode<=1 rows; suitable for compute-heavy prefill trend checks.",
    )
    write_roofline_svg(
        decode_rows, output_dir / "decode_roofline.svg", peak, bandwidth,
        trend_context, trend_decode,
        title="Decode Roofline proxy (long-decode rows, Log-Log)",
        intensity_key="phase_operational_intensity_flop_per_byte",
        performance_key="phase_achieved_tflops",
        bound_key="phase_roofline_bound",
        footer=(
            "Decode view uses decode-only work. If no matching decode=1 baseline exists, "
            "latency is an end-to-end conservative proxy including prefill."
        ),
    )
    manifest_path = summary_path.parent / "manifest.json"
    gpu_note = "本次 BS 分片分布在多张物理 GPU 上。"
    if manifest_path.is_file():
        settings = json.loads(manifest_path.read_text(encoding="utf-8")).get("settings", {})
        assignments = settings.get("gpu_batch_assignments", [])
        if assignments:
            gpu_to_bs: dict[int, list[int]] = defaultdict(list)
            for assignment in assignments:
                gpu_to_bs[int(assignment["gpu"])].append(int(assignment["batch_size"]))
            mapping = "；".join(
                f"GPU {gpu}: BS {','.join(map(str, batches))}"
                for gpu, batches in sorted(gpu_to_bs.items())
            )
            shard_count = sum(len(batches) for batches in gpu_to_bs.values())
            gpu_note = f"本次 {shard_count} 个 BS 分片分布在 {len(gpu_to_bs)} 张物理 GPU 上（{mapping}）。"
    write_report(
        rows, theory, output_dir / "analysis_report.md", peak, bandwidth,
        trend_context, trend_decode, gpu_note, trend_note,
        hardware_name=args.roofline_hardware_name,
        precision=args.roofline_precision,
        parameter_source=args.roofline_parameter_source,
        spec_reference=args.roofline_spec_reference,
    )
    print(f"分析完成：{output_dir}")
    print(f"场景数：{len(rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
