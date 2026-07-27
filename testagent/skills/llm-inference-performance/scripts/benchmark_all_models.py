#!/usr/bin/env python3
"""自动发现本地模型，由用户选择一个模型后测试延迟与吞吐。

实验自变量 X：batch size、输入 context 长度、输出 decode 长度。
实验因变量 Y：端到端延迟、请求吞吐、输出 token 吞吐和总 token 吞吐。

父进程负责发现并展示模型，用户在终端选择一个模型后，由独立 worker 子进程
完成测试。单次只测一个模型，先验证测试可靠性，再逐个开展后续实验。
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
import math
import os
import re
import statistics
import subprocess
import sys
import threading
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any

from testagent_paths import DEFAULT_MODEL_ROOT, DEFAULT_RESULTS_ROOT, WORKSPACE_ROOT

# 精简后的默认矩阵。1024/2048 分别对应终端习惯写法 1k/2k。
DEFAULT_BATCH_SIZES = [1, 16, 64, 128, 144, 160, 176, 256]
DEFAULT_INPUT_LENS = [512, 1024, 2048]
DEFAULT_OUTPUT_LENS = [256, 512, 1024, 2048]
WEIGHT_PATTERNS = (
    "*.safetensors",
    "pytorch_model*.bin",
    "*.gguf",
)


def parse_int_list(value: str) -> list[int]:
    """把形如 ``1,4,16`` 的命令行参数转换为正整数列表。"""
    values = [int(item.strip()) for item in value.split(",") if item.strip()]
    if not values or any(item <= 0 for item in values):
        raise argparse.ArgumentTypeError("expected comma-separated positive integers")
    return values


def parse_gpu_list(value: str) -> list[int]:
    """解析 GPU 编号；GPU 0 合法，因此这里只禁止负数和重复编号。"""
    values = [int(item.strip()) for item in value.split(",") if item.strip()]
    if not values or any(item < 0 for item in values):
        raise argparse.ArgumentTypeError("expected comma-separated GPU ids >= 0")
    if len(values) != len(set(values)):
        raise argparse.ArgumentTypeError("GPU ids must not be duplicated")
    return values


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="发现本地完整模型，交互选择一个模型后测试 X-Y 性能矩阵。",
    )
    parser.add_argument("--model-root", type=Path, default=DEFAULT_MODEL_ROOT)
    parser.add_argument(
        "--model-dir", type=Path,
        help="跳过交互，直接测试指定的完整模型目录（Agent 调用推荐）",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=DEFAULT_RESULTS_ROOT,
        help="结果根目录；选定模型后自动创建 single_model_<模型名>_test",
    )
    parser.add_argument(
        "--result-suffix",
        default="_test",
        help="单模型结果目录后缀；CUDA Graph 正式复测建议使用 _cuda_graph_test",
    )
    parser.add_argument(
        "--batch-sizes", type=parse_int_list, default=DEFAULT_BATCH_SIZES
    )
    parser.add_argument(
        "--input-lens", type=parse_int_list, default=DEFAULT_INPUT_LENS
    )
    parser.add_argument(
        "--output-lens", type=parse_int_list, default=DEFAULT_OUTPUT_LENS
    )
    parser.add_argument("--warmup-iters", type=int, default=1)
    parser.add_argument("--measure-iters", type=int, default=3)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.80)
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument(
        "--gpus",
        type=parse_gpu_list,
        default=list(range(8)),
        help="按 batch size 分片使用的物理 GPU，默认 0,1,2,3,4,5,6,7",
    )
    parser.add_argument(
        "--heartbeat-seconds",
        type=float,
        default=15.0,
        help="单次 generate 阻塞时打印运行心跳的间隔秒数",
    )
    parser.add_argument("--include", default="", help="Regex matched against model path")
    parser.add_argument("--exclude", default="", help="Regex matched against model path")
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--continue-existing",
        action="store_true",
        help="读取模型 JSON，跳过其中已经完成的 X 组合，实现断点续测",
    )

    # 内部 worker 参数：父子进程共用一个文件，避免维护两套测试逻辑。
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--model", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--result-json", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--gpu", default="0", help=argparse.SUPPRESS)
    return parser.parse_args()


def has_weights(directory: Path) -> bool:
    """判断目录顶层是否包含可加载的模型权重。"""
    return any(any(directory.glob(pattern)) for pattern in WEIGHT_PATTERNS)


def has_tokenizer(directory: Path) -> bool:
    """判断目录是否具有本地 tokenizer，防止测试时访问网络。"""
    return any(
        (directory / name).exists()
        for name in ("tokenizer.json", "tokenizer.model", "tokenizer_config.json")
    )


def discover_models(root: Path, include: str = "", exclude: str = "") -> list[Path]:
    """递归发现同时具有 config、权重和 tokenizer 的完整模型。"""
    include_re = re.compile(include) if include else None
    exclude_re = re.compile(exclude) if exclude else None
    models: list[Path] = []
    for config_path in sorted(root.rglob("config.json")):
        directory = config_path.parent
        path_text = str(directory)
        if not has_weights(directory) or not has_tokenizer(directory):
            continue
        if include_re and not include_re.search(path_text):
            continue
        if exclude_re and exclude_re.search(path_text):
            continue
        models.append(directory.resolve())
    return models


def select_one_model(models: list[Path]) -> Path | None:
    """打印模型编号并循环读取选择；输入 q 时安全退出。"""
    print(f"发现 {len(models)} 个完整待测模型：")
    for index, model in enumerate(models, 1):
        print(f"  {index:2d}. {model.name} ({model})")

    while True:
        try:
            choice = input("\n请输入要测试的模型编号（输入 q 退出）：").strip()
        except EOFError:
            print("\n未收到交互输入，测试已取消。", file=sys.stderr)
            return None
        if choice.lower() in {"q", "quit", "exit"}:
            print("测试已取消。")
            return None
        try:
            selected_index = int(choice)
        except ValueError:
            print("输入无效：请输入列表中的模型编号。")
            continue
        if 1 <= selected_index <= len(models):
            selected = models[selected_index - 1]
            print(f"已选择：{selected.name}")
            return selected
        print(f"编号超出范围：请输入 1～{len(models)}。")


def model_slug(model: Path, model_root: Path) -> str:
    """把模型相对路径转换为不会重名且适合作为文件名的字符串。"""
    try:
        relative = model.relative_to(model_root.resolve())
    except ValueError:
        relative = model
    slug = "__".join(relative.parts)
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", slug).strip("_").lower()


def model_result_directory_name(model: Path, suffix: str = "_test") -> str:
    """返回稳定且可读的单模型测试目录名。"""
    safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", model.name).strip("_")
    safe_suffix = re.sub(r"[^A-Za-z0-9_.-]+", "_", suffix).strip("_")
    return f"single_model_{safe_name}_{safe_suffix}"


def read_model_config(model: Path) -> dict[str, Any]:
    """读取后续分析最常用的模型结构字段。"""
    with (model / "config.json").open(encoding="utf-8") as file:
        config = json.load(file)
    keys = (
        "architectures",
        "model_type",
        "torch_dtype",
        "num_hidden_layers",
        "hidden_size",
        "intermediate_size",
        "num_attention_heads",
        "num_key_value_heads",
        "vocab_size",
    )
    return {key: config.get(key) for key in keys}


def percentile(values: list[float], fraction: float) -> float:
    """用 nearest-rank 方法计算小样本百分位数。"""
    ordered = sorted(values)
    index = max(0, math.ceil(fraction * len(ordered)) - 1)
    return ordered[index]


def make_token_prompts(tokenizer: Any, batch_size: int, input_len: int) -> list[dict[str, list[int]]]:
    """构造 token 数严格等于 input_len 的同长度输入请求。"""
    seed = "The quick brown fox jumps over the lazy dog. Whole model benchmark. "
    token_ids = tokenizer.encode(seed, add_special_tokens=False)
    if not token_ids:
        fallback = tokenizer.eos_token_id
        token_ids = [fallback if fallback is not None else 0]
    repeated = (token_ids * (input_len // len(token_ids) + 1))[:input_len]
    return [{"prompt_token_ids": list(repeated)} for _ in range(batch_size)]


def sync_cuda(torch_module: Any) -> None:
    """计时边界同步 GPU，避免只测到异步 kernel launch 时间。"""
    if torch_module.cuda.is_available():
        torch_module.cuda.synchronize()


def shutdown_distributed(torch_module: Any) -> None:
    """worker 退出前清理 vLLM 创建的单 rank NCCL 进程组。"""
    if (
        torch_module.distributed.is_available()
        and torch_module.distributed.is_initialized()
    ):
        torch_module.distributed.destroy_process_group()


def write_json(path: Path, data: dict[str, Any] | list[dict[str, Any]]) -> None:
    """先写临时文件再替换，避免中断时留下半个 JSON。"""
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def scenario_key(batch_size: int, input_len: int, output_len: int) -> tuple[int, int, int]:
    """一个实验点由三个自变量共同唯一确定。"""
    return batch_size, input_len, output_len


def wall_time() -> str:
    """返回适合终端日志阅读的本地时间。"""
    return datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S")


def generate_with_heartbeat(
    *,
    llm: Any,
    prompts: list[dict[str, list[int]]],
    sampling: Any,
    torch_module: Any,
    label: str,
    heartbeat_seconds: float,
) -> tuple[Any, float]:
    """执行一次阻塞 generate，并由后台线程定期打印心跳。

    vLLM 的离线 ``generate`` 在整个 batch 完成前不会返回。大 batch、长 decode
    可能持续数分钟，因此心跳只负责显示“仍在运行”，不参与 GPU 计算和计时。
    """
    sync_cuda(torch_module)
    started = time.perf_counter()
    print(f"[{wall_time()}] 开始 {label}", flush=True)
    stop_event = threading.Event()

    def heartbeat() -> None:
        while not stop_event.wait(heartbeat_seconds):
            elapsed = time.perf_counter() - started
            print(
                f"[{wall_time()}] 心跳 {label} | 已运行 {elapsed:.1f}s | 仍在计算",
                flush=True,
            )

    monitor = threading.Thread(target=heartbeat, daemon=True)
    monitor.start()
    try:
        outputs = llm.generate(prompts, sampling, use_tqdm=False)
        sync_cuda(torch_module)
        elapsed = time.perf_counter() - started
    finally:
        stop_event.set()
        monitor.join(timeout=max(heartbeat_seconds, 0.1) + 1.0)

    generated_tokens = sum(
        len(request.outputs[0].token_ids) for request in outputs
    )
    print(
        f"[{wall_time()}] 完成 {label} | 耗时 {elapsed:.3f}s | "
        f"生成 {generated_tokens} tokens",
        flush=True,
    )
    return outputs, elapsed


def benchmark_worker(args: argparse.Namespace) -> int:
    """加载一个模型，遍历全部 X 组合，并在每个场景后保存结果。"""
    if args.model is None or args.result_json is None:
        raise SystemExit("--worker requires --model and --result-json")

    # GPU 相关包只在 worker 导入，父进程始终不创建 CUDA context。
    import torch
    import vllm
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    model = args.model.resolve()
    result_path = args.result_json.resolve()
    result_path.parent.mkdir(parents=True, exist_ok=True)
    started_at = datetime.now().astimezone().isoformat()
    scenarios: list[dict[str, Any]] = []
    engine_init_seconds: float | None = None

    # 断点续测：passed 和 failed 场景都视为已经执行过，避免反复卡在同一 OOM 点。
    if args.continue_existing and result_path.exists():
        try:
            previous = json.loads(result_path.read_text(encoding="utf-8"))
            scenarios = list(previous.get("scenarios", []))
        except (OSError, json.JSONDecodeError):
            scenarios = []
    completed = {
        scenario_key(
            int(item["batch_size"]),
            int(item["input_len"]),
            int(item["requested_output_len"]),
        )
        for item in scenarios
        if item.get("status") in {"passed", "failed"}
    }

    try:
        # tokenizer 只从本地读取；它负责生成不同模型都能接受的固定 token 长输入。
        tokenizer = AutoTokenizer.from_pretrained(
            str(model),
            trust_remote_code=True,
            local_files_only=True,
        )

        init_start = time.perf_counter()
        llm = LLM(
            model=str(model),
            tokenizer=str(model),
            dtype=args.dtype,
            max_model_len=args.max_model_len,
            # 明确允许调度器同时容纳最大的实验 batch。
            max_num_seqs=max(args.batch_sizes),
            gpu_memory_utilization=args.gpu_memory_utilization,
            enforce_eager=args.enforce_eager,
            enable_prefix_caching=False,
            trust_remote_code=True,
        )
        sync_cuda(torch)
        engine_init_seconds = time.perf_counter() - init_start

        result: dict[str, Any] = {
            "status": "running",
            "started_at": started_at,
            "updated_at": datetime.now().astimezone().isoformat(),
            "model_name": model.name,
            "model_path": str(model),
            "model_config": read_model_config(model),
            "environment": {
                "python": sys.version.split()[0],
                "vllm": vllm.__version__,
                "torch": torch.__version__,
                "cuda_device": torch.cuda.get_device_name(0)
                if torch.cuda.is_available()
                else None,
                "dtype": args.dtype,
                "enforce_eager": args.enforce_eager,
                "gpu_memory_utilization": args.gpu_memory_utilization,
                "max_model_len": args.max_model_len,
                "max_num_seqs": max(args.batch_sizes),
                "assigned_physical_gpu": int(args.gpu),
            },
            "engine_init_seconds": engine_init_seconds,
            "scenarios": scenarios,
            "independent_variables_x": {
                "batch_size": args.batch_sizes,
                "input_context_tokens": args.input_lens,
                "output_decode_tokens": args.output_lens,
            },
            "dependent_variables_y": [
                "latency_mean_seconds",
                "latency_median_seconds",
                "latency_p95_seconds",
                "request_throughput_per_second",
                "output_token_throughput_per_second",
                "total_token_throughput_per_second",
            ],
            "metric_scope": {
                "batch_size": (
                    "number of requests submitted together; vLLM may split work "
                    "according to scheduler token budget and available KV cache"
                ),
                "latency": "offline LLM.generate end-to-end latency after warmup",
                "output_throughput": "generated tokens divided by measured wall time",
                "total_throughput": "input plus generated tokens divided by measured wall time",
                "ttft": "not measured by the offline LLM.generate API",
            },
        }
        write_json(result_path, result)

        # 循环次序让相同 context/decode 下的 batch sweep 连续执行，便于观察
        # batch≈150 附近是否出现 roofline 拐点。
        total_scenarios = (
            len(args.batch_sizes) * len(args.input_lens) * len(args.output_lens)
        )
        scenario_index = len(completed)
        failed_scenarios = sum(item.get("status") == "failed" for item in scenarios)
        for input_len in args.input_lens:
            for output_len in args.output_lens:
                sampling = SamplingParams(
                    max_tokens=output_len,
                    temperature=0.0,
                    ignore_eos=True,
                )
                for batch_size in args.batch_sizes:
                    key = scenario_key(batch_size, input_len, output_len)
                    if key in completed:
                        print(f"跳过已完成场景 X={key}", flush=True)
                        continue

                    scenario_index += 1
                    model_label = f"GPU={args.gpu} 模型={model.name}"
                    print(
                        f"\n[{wall_time()}] {model_label} | "
                        f"场景 {scenario_index}/{total_scenarios} | "
                        f"X=(bs={batch_size}, context={input_len}, "
                        f"decode={output_len}) | "
                        f"每次请求数={batch_size} | "
                        f"每次计划生成={batch_size * output_len} tokens",
                        flush=True,
                    )
                    try:
                        prompts = make_token_prompts(tokenizer, batch_size, input_len)

                        # 预热不计入 Y，目的是覆盖首次 kernel/JIT/cache 开销。
                        for warmup_index in range(args.warmup_iters):
                            generate_with_heartbeat(
                                llm=llm,
                                prompts=prompts,
                                sampling=sampling,
                                torch_module=torch,
                                label=(
                                    f"{model_label} X=({batch_size},{input_len},"
                                    f"{output_len}) 预热 "
                                    f"{warmup_index + 1}/{args.warmup_iters}"
                                ),
                                heartbeat_seconds=args.heartbeat_seconds,
                            )

                        latencies: list[float] = []
                        generated_counts: list[int] = []
                        for measure_index in range(args.measure_iters):
                            outputs, latency = generate_with_heartbeat(
                                llm=llm,
                                prompts=prompts,
                                sampling=sampling,
                                torch_module=torch,
                                label=(
                                    f"{model_label} X=({batch_size},{input_len},"
                                    f"{output_len}) 正式测量 "
                                    f"{measure_index + 1}/{args.measure_iters}"
                                ),
                                heartbeat_seconds=args.heartbeat_seconds,
                            )
                            latencies.append(latency)
                            generated_counts.append(
                                sum(
                                    len(request.outputs[0].token_ids)
                                    for request in outputs
                                )
                            )

                        total_seconds = sum(latencies)
                        total_requests = batch_size * args.measure_iters
                        total_generated_tokens = sum(generated_counts)
                        total_input_tokens = input_len * total_requests
                        scenario: dict[str, Any] = {
                            "status": "passed",
                            "batch_size": batch_size,
                            "input_len": input_len,
                            "requested_output_len": output_len,
                            "warmup_iters": args.warmup_iters,
                            "measure_iters": args.measure_iters,
                            "latencies_seconds": latencies,
                            "generated_tokens_per_iter": generated_counts,
                            "latency_mean_seconds": statistics.mean(latencies),
                            "latency_median_seconds": statistics.median(latencies),
                            "latency_p95_seconds": percentile(latencies, 0.95),
                            "latency_min_seconds": min(latencies),
                            "latency_per_request_mean_ms": 1000.0
                            * statistics.mean(latencies)
                            / batch_size,
                            "request_throughput_per_second": total_requests
                            / total_seconds,
                            "output_token_throughput_per_second": (
                                total_generated_tokens / total_seconds
                            ),
                            "total_token_throughput_per_second": (
                                total_input_tokens + total_generated_tokens
                            )
                            / total_seconds,
                        }
                    except Exception as scenario_error:
                        # 某些极端 X 组合可能超过 KV Cache/显存容量。记录失败点后
                        # 继续其他组合，使可运行区域仍能形成完整曲线。
                        failed_scenarios += 1
                        scenario = {
                            "status": "failed",
                            "batch_size": batch_size,
                            "input_len": input_len,
                            "requested_output_len": output_len,
                            "error_type": type(scenario_error).__name__,
                            "error": str(scenario_error),
                            "traceback": traceback.format_exc(),
                        }
                        print(f"场景失败 X={key}: {scenario_error}", flush=True)
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()

                    scenarios.append(scenario)
                    completed.add(key)
                    result["scenarios"] = scenarios
                    result["updated_at"] = datetime.now().astimezone().isoformat()
                    result["completed_scenarios"] = len(completed)
                    result["failed_scenarios"] = failed_scenarios
                    write_json(result_path, result)

        result["status"] = "completed"
        result["finished_at"] = datetime.now().astimezone().isoformat()
        result["completed_scenarios"] = len(completed)
        result["failed_scenarios"] = failed_scenarios
        write_json(result_path, result)
        print(
            f"模型 {model.name} 完成：{len(completed)}/{total_scenarios} 场景，"
            f"失败 {failed_scenarios} 个",
            flush=True,
        )
        shutdown_distributed(torch)
        return 0
    except BaseException as exc:
        failure = {
            "status": "failed",
            "started_at": started_at,
            "finished_at": datetime.now().astimezone().isoformat(),
            "model_name": model.name,
            "model_path": str(model),
            "model_config": read_model_config(model),
            "error_type": type(exc).__name__,
            "error": str(exc),
            "traceback": traceback.format_exc(),
            "engine_init_seconds": engine_init_seconds,
            "scenarios": scenarios,
        }
        write_json(result_path, failure)
        traceback.print_exc()
        shutdown_distributed(torch)
        return 1


def worker_command(
    args: argparse.Namespace,
    model: Path,
    result_json: Path,
    gpu: int,
    batch_sizes: list[int] | None = None,
) -> list[str]:
    """构造单模型 worker 命令，显式传递全部 X 和实验控制参数。"""
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker",
        "--model",
        str(model),
        "--result-json",
        str(result_json),
        "--model-root",
        str(args.model_root),
        "--output-dir",
        str(args.output_dir),
        "--batch-sizes",
        ",".join(str(value) for value in (batch_sizes or args.batch_sizes)),
        "--input-lens",
        ",".join(str(value) for value in args.input_lens),
        "--output-lens",
        ",".join(str(value) for value in args.output_lens),
        "--warmup-iters",
        str(args.warmup_iters),
        "--measure-iters",
        str(args.measure_iters),
        "--max-model-len",
        str(args.max_model_len),
        "--gpu-memory-utilization",
        str(args.gpu_memory_utilization),
        "--dtype",
        args.dtype,
        "--gpu",
        str(gpu),
        "--heartbeat-seconds",
        str(args.heartbeat_seconds),
    ]
    if args.enforce_eager:
        command.append("--enforce-eager")
    if args.continue_existing:
        command.append("--continue-existing")
    return command


def flatten_results(result_files: list[Path]) -> list[dict[str, Any]]:
    """把每模型嵌套 JSON 展平为一行一个 X 组合，便于画图。"""
    rows: list[dict[str, Any]] = []
    for path in result_files:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        scenarios = data.get("scenarios", [])
        if not scenarios:
            rows.append(
                {
                    "model_name": data.get("model_name", path.stem),
                    "status": "failed",
                    "error": data.get("error", "unknown error"),
                }
            )
            continue
        for scenario in scenarios:
            scenario_status = scenario.get("status", "passed")
            if scenario_status != "passed":
                rows.append(
                    {
                        "model_name": data.get("model_name", path.stem),
                        "status": "failed",
                        "architecture": "",
                        "model_type": "",
                        "batch_size": scenario.get("batch_size"),
                        "input_len": scenario.get("input_len"),
                        "output_len": scenario.get("requested_output_len"),
                        "error": scenario.get("error", "unknown scenario error"),
                    }
                )
                continue
            rows.append(
                {
                    "model_name": data["model_name"],
                    "status": "passed",
                    "architecture": ",".join(
                        data.get("model_config", {}).get("architectures") or []
                    ),
                    "model_type": data.get("model_config", {}).get("model_type"),
                    "batch_size": scenario["batch_size"],
                    "input_len": scenario["input_len"],
                    "output_len": scenario["requested_output_len"],
                    "engine_init_seconds": data["engine_init_seconds"],
                    "latency_mean_seconds": scenario["latency_mean_seconds"],
                    "latency_median_seconds": scenario["latency_median_seconds"],
                    "latency_p95_seconds": scenario["latency_p95_seconds"],
                    "request_throughput_per_second": scenario[
                        "request_throughput_per_second"
                    ],
                    "output_token_throughput_per_second": scenario[
                        "output_token_throughput_per_second"
                    ],
                    "total_token_throughput_per_second": scenario[
                        "total_token_throughput_per_second"
                    ],
                    "error": "",
                }
            )
    return rows


def write_summary(output_dir: Path, result_files: list[Path]) -> None:
    """每完成一个场景/模型后刷新 CSV 和 JSON 汇总。"""
    rows = flatten_results(result_files)
    summary_json = output_dir / "summary.json"
    summary_csv = output_dir / "summary.csv"
    summary_json.write_text(
        json.dumps(rows, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    fieldnames = [
        "model_name",
        "status",
        "architecture",
        "model_type",
        "batch_size",
        "input_len",
        "output_len",
        "engine_init_seconds",
        "latency_mean_seconds",
        "latency_median_seconds",
        "latency_p95_seconds",
        "request_throughput_per_second",
        "output_token_throughput_per_second",
        "total_token_throughput_per_second",
        "error",
    ]
    with summary_csv.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def run_model_subprocess(
    *,
    args: argparse.Namespace,
    model_index: int,
    model_count: int,
    model: Path,
    gpu: int,
    batch_size: int,
    result_files: list[Path],
    summary_lock: threading.Lock,
    console_lock: threading.Lock,
) -> int:
    """在指定 GPU 上运行一个模型的固定 batch-size 分片。"""
    slug = model_slug(model, args.model_root)
    shard_slug = f"{slug}__bs{batch_size}"
    result_json = args.output_dir / "models" / f"{shard_slug}.json"
    log_path = args.output_dir / "logs" / f"{shard_slug}.log"
    command = worker_command(args, model, result_json, gpu, [batch_size])

    environment = os.environ.copy()
    # 每个 worker 只看见一张物理卡；其进程内部仍使用逻辑 cuda:0。
    environment["CUDA_VISIBLE_DEVICES"] = str(gpu)
    environment["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    prefix = f"[GPU {gpu}][{model.name}][BS {batch_size}]"
    with console_lock:
        print(
            f"{prefix} 启动分片 {model_index}/{model_count}，"
            f"结果将写入 {result_json.name}",
            flush=True,
        )

    # 续测时追加日志；新实验则覆盖旧日志。
    log_mode = "a" if args.continue_existing else "w"
    with log_path.open(log_mode, encoding="utf-8") as log:
        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=environment,
            cwd=WORKSPACE_ROOT,
        )
        assert process.stdout is not None
        for line in process.stdout:
            log.write(line)
            log.flush()
            # 八个 worker 会交错输出，统一前缀用于识别来源。
            with console_lock:
                print(f"{prefix} {line}", end="", flush=True)
        return_code = process.wait()

    with console_lock:
        if return_code != 0:
            print(f"{prefix} FAILED (rc={return_code})", flush=True)
        else:
            print(f"{prefix} 模型测试完成", flush=True)
    with summary_lock:
        write_summary(args.output_dir, result_files)
    return return_code


def run_parent(args: argparse.Namespace) -> int:
    """选择一个模型，将不同 batch size 分配到多张 GPU 并行测试。"""
    models = discover_models(args.model_root, args.include, args.exclude)
    if not models:
        print(f"No complete models found under {args.model_root}", file=sys.stderr)
        return 2

    if args.model_dir is not None:
        selected_model = args.model_dir.expanduser().resolve()
        if not (
            (selected_model / "config.json").is_file()
            and has_weights(selected_model)
            and has_tokenizer(selected_model)
        ):
            raise SystemExit(f"指定目录不是完整本地模型：{selected_model}")
    else:
        selected_model = select_one_model(models)
    if selected_model is None:
        return 0
    models = [selected_model]
    # 父进程收到的是 results 根目录；worker 收到的是选定模型的实际结果目录。
    args.output_dir = args.output_dir.resolve() / model_result_directory_name(
        selected_model, args.result_suffix
    )
    # GPU 少于 BS 分片时，同一 GPU 上的多个分片通过锁串行执行；不同 GPU 仍并行。
    # 连续分配可让较小 BS 排在同一张卡，避免把最大 BS 延迟到其他长分片之后。
    assignments: list[tuple[int, int]] = []
    base, extra = divmod(len(args.batch_sizes), len(args.gpus))
    offset = 0
    for gpu_index, gpu in enumerate(args.gpus):
        count = base + (1 if gpu_index < extra else 0)
        for batch_size in args.batch_sizes[offset:offset + count]:
            assignments.append((gpu, batch_size))
        offset += count
    scenario_count = (
        len(args.batch_sizes) * len(args.input_lens) * len(args.output_lens)
    )
    print(
        f"本次将用 {len(args.gpus)} 张 GPU 调度 {len(assignments)} 个 BS 分片，"
        f"测试 {selected_model.name}："
        f"共 {scenario_count} 个场景，每张卡 {len(args.input_lens) * len(args.output_lens)} 个。"
    )
    print(f"结果目录：{args.output_dir}")
    for gpu, batch_size in assignments:
        print(f"  GPU {gpu} <- BS {batch_size}")
    if args.dry_run:
        return 0

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "models").mkdir(exist_ok=True)
    (args.output_dir / "logs").mkdir(exist_ok=True)
    manifest = {
        "created_at": datetime.now().astimezone().isoformat(),
        "model_root": str(args.model_root.resolve()),
        "models": [str(model) for model in models],
        "settings": {
            "batch_sizes": args.batch_sizes,
            "input_lens": args.input_lens,
            "output_lens": args.output_lens,
            "warmup_iters": args.warmup_iters,
            "measure_iters": args.measure_iters,
            "max_model_len": args.max_model_len,
            "gpu_memory_utilization": args.gpu_memory_utilization,
            "dtype": args.dtype,
            "enforce_eager": args.enforce_eager,
            "execution_mode": "eager" if args.enforce_eager else "cuda_graph",
            "result_suffix": args.result_suffix,
            "gpu_batch_assignments": [
                {"gpu": gpu, "batch_size": batch_size}
                for gpu, batch_size in assignments
            ],
            "interactive_single_model": args.model_dir is None,
            "parallel_strategy": "different GPUs run in parallel; multiple BS shards on one GPU are queued serially",
            "heartbeat_seconds": args.heartbeat_seconds,
            "max_num_seqs": "each worker uses its assigned batch size",
        },
        "experiment_design": {
            "independent_variables_x": {
                "batch_size": args.batch_sizes,
                "input_context_tokens": args.input_lens,
                "output_decode_tokens": args.output_lens,
            },
            "dependent_variables_y": {
                "latency": [
                    "latency_mean_seconds",
                    "latency_median_seconds",
                    "latency_p95_seconds",
                ],
                "throughput": [
                    "request_throughput_per_second",
                    "output_token_throughput_per_second",
                    "total_token_throughput_per_second",
                ],
            },
        },
    }
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    slug = model_slug(selected_model, args.model_root)
    result_files = [
        args.output_dir / "models" / f"{slug}__bs{batch_size}.json"
        for batch_size in args.batch_sizes
    ]
    summary_lock = threading.Lock()
    console_lock = threading.Lock()
    failed = 0
    gpu_locks = {gpu: threading.Lock() for gpu in args.gpus}

    def run_assignment(index: int, gpu: int, batch_size: int) -> int:
        with gpu_locks[gpu]:
            return run_model_subprocess(
                args=args,
                model_index=index,
                model_count=len(assignments),
                model=selected_model,
                gpu=gpu,
                batch_size=batch_size,
                result_files=result_files,
                summary_lock=summary_lock,
                console_lock=console_lock,
            )

    with concurrent.futures.ThreadPoolExecutor(
        max_workers=len(assignments)
    ) as executor:
        futures = [
            executor.submit(
                run_assignment, index, gpu, batch_size,
            )
            for index, (gpu, batch_size) in enumerate(assignments, 1)
        ]
        for future in concurrent.futures.as_completed(futures):
            failed += int(future.result() != 0)

    write_summary(args.output_dir, result_files)
    print(f"Summary: {args.output_dir / 'summary.csv'}")
    print(f"BS shards passed: {len(assignments) - failed}; failed: {failed}")
    return 1 if failed else 0


def main() -> int:
    """校验实验矩阵后进入父进程或 worker 模式。"""
    args = parse_args()
    if max(args.input_lens) + max(args.output_lens) > args.max_model_len:
        raise SystemExit(
            "max(input_lens) + max(output_lens) must be <= max_model_len"
        )
    if args.warmup_iters < 0 or args.measure_iters <= 0:
        raise SystemExit("warmup_iters must be >= 0 and measure_iters must be > 0")
    if not 0 < args.gpu_memory_utilization < 1:
        raise SystemExit("gpu_memory_utilization must be between 0 and 1")
    if args.heartbeat_seconds <= 0:
        raise SystemExit("heartbeat_seconds must be > 0")
    if not args.gpus:
        raise SystemExit("at least one GPU is required")
    if args.worker:
        return benchmark_worker(args)
    return run_parent(args)


if __name__ == "__main__":
    raise SystemExit(main())
