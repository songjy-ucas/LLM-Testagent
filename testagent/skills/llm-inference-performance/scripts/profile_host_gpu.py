#!/usr/bin/env python3
"""交互选模，用 NSYS + CUDA Graph 测量 Host/GPU 时间构成。"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from testagent_paths import DEFAULT_MODEL_ROOT, DEFAULT_RESULTS_ROOT

WORKLOAD = Path(__file__).resolve().with_name("host_gpu_profile_workload.py")
WEIGHT_PATTERNS = ("*.safetensors", "pytorch_model*.bin", "*.gguf")
RANGE_RE = re.compile(
    r"^profile_generate_bs(?P<bs>\d+)_in(?P<input>\d+)_out(?P<output>\d+)_iter(?P<iter>\d+)$"
)
CONSOLE_LOCK = threading.Lock()


def int_list(value: str) -> list[int]:
    values = [int(item.strip()) for item in value.split(",") if item.strip()]
    if not values or any(item <= 0 for item in values):
        raise argparse.ArgumentTypeError("expected comma-separated positive integers")
    return values


def gpu_list(value: str) -> list[int]:
    values = [int(item.strip()) for item in value.split(",") if item.strip()]
    if not values or any(item < 0 for item in values) or len(values) != len(set(values)):
        raise argparse.ArgumentTypeError("expected unique comma-separated GPU ids")
    return values


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="交互选择模型，使用 NSYS 在 CUDA Graph 模式下分解 Host/GPU 时间。"
    )
    parser.add_argument("--model-root", type=Path, default=DEFAULT_MODEL_ROOT)
    parser.add_argument(
        "--model-dir", type=Path,
        help="跳过交互，直接测试指定的完整模型目录（Agent 调用推荐）",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_RESULTS_ROOT)
    parser.add_argument("--batch-sizes", type=int_list, default=[1, 16, 64, 128, 256, 512])
    parser.add_argument("--input-lens", type=int_list, default=[512, 1024, 2048])
    parser.add_argument("--output-lens", type=int_list, default=[128, 512, 1024])
    parser.add_argument("--warmup-iters", type=int, default=1)
    parser.add_argument("--profile-iters", type=int, default=1)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.8)
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--gpus", type=gpu_list, help="指定 GPU；省略则扫描并优先空闲卡")
    parser.add_argument("--heartbeat-seconds", type=float, default=15.0)
    parser.add_argument("--continue-existing", action="store_true")
    parser.add_argument("--include", default="")
    parser.add_argument("--exclude", default="")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def discover_models(root: Path, include: str, exclude: str) -> list[Path]:
    include_re = re.compile(include) if include else None
    exclude_re = re.compile(exclude) if exclude else None
    models = []
    for config in sorted(root.rglob("config.json")):
        model = config.parent
        complete = any(any(model.glob(pattern)) for pattern in WEIGHT_PATTERNS) and any(
            (model / name).exists()
            for name in ("tokenizer.json", "tokenizer.model", "tokenizer_config.json")
        )
        text = str(model)
        if complete and (not include_re or include_re.search(text)) and (not exclude_re or not exclude_re.search(text)):
            models.append(model.resolve())
    return models


def select_model(models: list[Path]) -> Path | None:
    print(f"发现 {len(models)} 个完整模型：")
    for index, model in enumerate(models, 1):
        print(f"  {index:2d}. {model.name} ({model})")
    while True:
        try:
            choice = input("\n请输入要测试的模型编号（输入 q 退出）：").strip()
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
            print(f"已选择：{models[index - 1].name}")
            return models[index - 1]
        print(f"编号超出范围：请输入 1～{len(models)}。")


def safe_name(model: Path) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", model.name).strip("_")


def resolve_model(model_dir: Path | None, models: list[Path]) -> Path | None:
    """Resolve a non-interactive model or fall back to terminal selection."""
    if model_dir is None:
        return select_model(models)
    model = model_dir.expanduser().resolve()
    if model not in models:
        raise SystemExit(
            f"指定目录不是 --model-root 下通过完整性检查的模型：{model}"
        )
    return model


def nsys_path() -> str:
    preferred = Path("/usr/local/cuda-13.0/bin/nsys")
    found = str(preferred) if preferred.is_file() else shutil.which("nsys")
    if not found:
        raise SystemExit("找不到 nsys")
    return found


def scan_gpus(required: int, dry_run: bool) -> list[dict[str, int]]:
    command = [
        "nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu",
        "--format=csv,noheader,nounits",
    ]
    try:
        output = subprocess.run(command, check=True, text=True, capture_output=True).stdout
        rows = []
        for line in output.splitlines():
            index, memory, utilization = [int(item.strip()) for item in line.split(",")]
            rows.append({"gpu": index, "memory_used_mib": memory, "utilization_pct": utilization})
    except (OSError, subprocess.CalledProcessError, ValueError) as error:
        if dry_run:
            rows = [{"gpu": index, "memory_used_mib": 0, "utilization_pct": 0} for index in range(required)]
            print(f"dry-run：GPU 扫描不可用，使用模拟 GPU 0～{required - 1}（{error}）")
        else:
            raise SystemExit(f"GPU 扫描失败：{error}") from error
    rows.sort(key=lambda item: (item["memory_used_mib"], item["utilization_pct"], item["gpu"]))
    if len(rows) < required:
        raise SystemExit(f"需要 {required} 张 GPU，但只发现 {len(rows)} 张")
    return rows[:required]


def run_logged(
    command: list[str], log: Path, env: dict[str, str], label: str,
    heartbeat_seconds: float, dry_run: bool,
) -> int:
    with CONSOLE_LOCK:
        print(f"[{label}] COMMAND: {subprocess.list2cmdline(command)}", flush=True)
    if dry_run:
        return 0
    log.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    with log.open("w", encoding="utf-8") as stream:
        process = subprocess.Popen(
            command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, bufsize=1, env=env,
        )
        assert process.stdout is not None

        def relay() -> None:
            for line in process.stdout:
                stream.write(line)
                stream.flush()
                with CONSOLE_LOCK:
                    print(f"[{label}] {line}", end="", flush=True)

        reader = threading.Thread(target=relay, daemon=True)
        reader.start()
        while process.poll() is None:
            time.sleep(min(1.0, heartbeat_seconds))
            elapsed = time.monotonic() - started
            if elapsed >= heartbeat_seconds and int(elapsed) % max(1, int(heartbeat_seconds)) == 0:
                with CONSOLE_LOCK:
                    print(f"[{label}] 心跳：已运行 {elapsed:.0f}s，进程仍在执行", flush=True)
        reader.join(timeout=5)
        return process.returncode


def tables(connection: sqlite3.Connection) -> set[str]:
    return {row[0] for row in connection.execute("select name from sqlite_master where type='table'")}


def nvtx_ranges(connection: sqlite3.Connection) -> list[tuple[str, int, int]]:
    available = tables(connection)
    columns = {row[1] for row in connection.execute("pragma table_info(NVTX_EVENTS)")}
    text_expr = "n.text" if "text" in columns else "NULL"
    id_expr = "n.textId" if "textId" in columns else "NULL"
    join = "left join StringIds s on n.textId=s.id" if "StringIds" in available and "textId" in columns else ""
    string_expr = "s.value" if join else "NULL"
    query = f"select coalesce({text_expr},{string_expr},cast({id_expr} as text)),n.start,n.end from NVTX_EVENTS n {join} where n.end is not null"
    return [(str(name), int(start), int(end)) for name, start, end in connection.execute(query) if name and RANGE_RE.match(str(name))]


def clipped_intervals(connection: sqlite3.Connection, table: str, start: int, end: int) -> list[tuple[int, int]]:
    return [
        (max(int(left), start), min(int(right), end))
        for left, right in connection.execute(
            f"select start,end from {table} where start < ? and end > ?", (end, start)
        )
        if right > left
    ]


def interval_union_ns(intervals: list[tuple[int, int]]) -> int:
    ordered = sorted(intervals)
    if not ordered:
        return 0
    total = 0
    left, right = ordered[0]
    for new_left, new_right in ordered[1:]:
        if new_left <= right:
            right = max(right, new_right)
        else:
            total += right - left
            left, right = new_left, new_right
    return total + right - left


def cuda_api_ns(connection: sqlite3.Connection, start: int, end: int) -> int:
    available = tables(connection)
    table = next((name for name in ("CUPTI_ACTIVITY_KIND_RUNTIME", "CUPTI_ACTIVITY_KIND_DRIVER") if name in available), None)
    if not table:
        return 0
    value = connection.execute(
        f"select coalesce(sum(min(end,?)-max(start,?)),0) from {table} where start < ? and end > ?",
        (end, start, end, start),
    ).fetchone()[0]
    return int(value or 0)


def parse_nsys(sqlite_path: Path, model_name: str, gpu: int) -> list[dict[str, Any]]:
    connection = sqlite3.connect(sqlite_path)
    available = tables(connection)
    graph_table = "CUPTI_ACTIVITY_KIND_GRAPH_TRACE" if "CUPTI_ACTIVITY_KIND_GRAPH_TRACE" in available else None
    kernel_table = "CUPTI_ACTIVITY_KIND_KERNEL" if "CUPTI_ACTIVITY_KIND_KERNEL" in available else None
    if not graph_table and not kernel_table:
        raise RuntimeError("NSYS 没有捕获到 CUDA Graph 或 kernel activity")
    rows = []
    for name, start, end in nvtx_ranges(connection):
        match = RANGE_RE.match(name)
        assert match is not None
        # vLLM 同一 generate 区间中可能既有 CUDA Graph 执行，也有未被
        # Graph 覆盖的 prefill/调度 kernel。两类 activity 必须合并后求
        # 时间片并集；只要区间内存在 Graph 就忽略 kernel，会把真实 GPU
        # 计算误归入 Host。interval_union_ns 会消除两类时间片的重叠，
        # 因此合并不会重复计时。
        graph_intervals = (
            clipped_intervals(connection, graph_table, start, end)
            if graph_table else []
        )
        kernel_intervals = (
            clipped_intervals(connection, kernel_table, start, end)
            if kernel_table else []
        )
        intervals = graph_intervals + kernel_intervals
        if graph_intervals and kernel_intervals:
            source = "cuda_graph_and_kernel_union"
        elif graph_intervals:
            source = "cuda_graph"
        else:
            source = "cuda_kernel_timeline"
        wall_ns = end - start
        gpu_busy_ns = interval_union_ns(intervals)
        overhead_ns = max(wall_ns - gpu_busy_ns, 0)
        rows.append({
            "model": model_name,
            "gpu": gpu,
            "batch_size": int(match.group("bs")),
            "input_len": int(match.group("input")),
            "output_len": int(match.group("output")),
            "profile_iter": int(match.group("iter")),
            "activity_source": source,
            "range_ms": wall_ns / 1e6,
            "gpu_busy_ms": gpu_busy_ns / 1e6,
            "host_framework_overhead_ms": overhead_ns / 1e6,
            "gpu_busy_pct": gpu_busy_ns / wall_ns * 100 if wall_ns else 0,
            "host_framework_overhead_pct": overhead_ns / wall_ns * 100 if wall_ns else 0,
            "cuda_api_ms_thread_sum": cuda_api_ns(connection, start, end) / 1e6,
            "gpu_activity_count": len(intervals),
            "graph_activity_count": len(graph_intervals),
            "kernel_activity_count": len(kernel_intervals),
        })
    connection.close()
    return rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda row: (row["batch_size"], row["input_len"], row["output_len"], row["profile_iter"])))


def run_bs_worker(
    args: argparse.Namespace, nsys: str, model: Path, result_dir: Path,
    batch_size: int, gpu: int,
) -> tuple[list[dict[str, Any]], int]:
    label = f"GPU {gpu} | BS {batch_size}"
    prefix = result_dir / "nsys" / f"bs{batch_size}"
    report = prefix.with_suffix(".nsys-rep")
    sqlite_path = prefix.with_suffix(".sqlite")
    env = os.environ.copy()
    env.update({
        "CUDA_VISIBLE_DEVICES": str(gpu),
        "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
        "PYTHONUNBUFFERED": "1",
    })
    if not (args.continue_existing and report.exists()):
        command = [
            nsys, "profile", "--trace-fork-before-exec=true", "-w", "true",
            "-t", "cuda,nvtx,osrt,cudnn,cublas", "--cuda-graph-trace=graph:host-only",
            "-s", "none", "--force-overwrite=true", "-o", str(prefix),
            sys.executable, str(WORKLOAD),
            "--model", str(model), "--batch-size", str(batch_size),
            "--input-lens", ",".join(map(str, args.input_lens)),
            "--output-lens", ",".join(map(str, args.output_lens)),
            "--warmup-iters", str(args.warmup_iters),
            "--profile-iters", str(args.profile_iters),
            "--max-model-len", str(args.max_model_len),
            "--gpu-memory-utilization", str(args.gpu_memory_utilization),
            "--dtype", args.dtype,
            "--json-out", str(result_dir / "raw" / f"bs{batch_size}.json"),
        ]
        status = run_logged(command, result_dir / "logs" / f"bs{batch_size}_nsys.log", env, label, args.heartbeat_seconds, args.dry_run)
        if status:
            return [], 1
    if args.dry_run:
        return [], 0
    export = [nsys, "export", "--type", "sqlite", "--force-overwrite", "true", "-o", str(sqlite_path), str(report)]
    status = run_logged(export, result_dir / "logs" / f"bs{batch_size}_export.log", env, f"{label} export", args.heartbeat_seconds, False)
    if status or not sqlite_path.exists():
        return [], 1
    rows = parse_nsys(sqlite_path, model.name, gpu)
    with CONSOLE_LOCK:
        print(f"[{label}] 完成：解析得到 {len(rows)} 个场景区间", flush=True)
    return rows, int(len(rows) != len(args.input_lens) * len(args.output_lens) * args.profile_iters)


def main() -> int:
    args = parse_args()
    if max(args.input_lens) + max(args.output_lens) > args.max_model_len:
        raise SystemExit("max(input_lens) + max(output_lens) must be <= max_model_len")
    models = discover_models(args.model_root, args.include, args.exclude)
    if not models:
        raise SystemExit(f"在 {args.model_root} 下没有发现完整模型")
    model = resolve_model(args.model_dir, models)
    if model is None:
        print("测试已取消。")
        return 0

    result_dir = args.output_dir / f"single_model_{safe_name(model)}_host_GPU_test"
    for name in ("nsys", "raw", "logs"):
        (result_dir / name).mkdir(parents=True, exist_ok=True)

    # 旧报告在 vLLM 默认 Prefix Caching 开启时采集，与当前受控
    # workload 不可比。即使启动脚本传入 --continue-existing，也不能
    # 复用未明确记录 enable_prefix_caching=False 的历史 .nsys-rep。
    manifest_path = result_dir / "manifest.json"
    previous_manifest: dict[str, Any] = {}
    if manifest_path.is_file():
        try:
            previous_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            previous_manifest = {}
    previous_prefix_setting = previous_manifest.get("execution_controls", {}).get(
        "enable_prefix_caching"
    )
    has_existing_reports = any((result_dir / "nsys").glob("*.nsys-rep"))
    if args.continue_existing and has_existing_reports and previous_prefix_setting is not False:
        print(
            "检测到旧 NSYS 报告未明确关闭 Prefix Caching；"
            "本次将忽略 --continue-existing 并全量重跑。",
            flush=True,
        )
        args.continue_existing = False
    if args.gpus:
        gpu_rows = [{"gpu": gpu, "memory_used_mib": -1, "utilization_pct": -1} for gpu in args.gpus]
        if len(gpu_rows) < len(args.batch_sizes):
            raise SystemExit("指定的 GPU 数少于 batch size 分片数")
    else:
        gpu_rows = scan_gpus(len(args.batch_sizes), args.dry_run)
    assignments = list(zip(args.batch_sizes, [row["gpu"] for row in gpu_rows]))
    print("GPU 自动选择与 BS 分配：")
    for (batch_size, gpu), state in zip(assignments, gpu_rows):
        print(f"  GPU {gpu} <- BS {batch_size} (memory={state['memory_used_mib']} MiB, util={state['utilization_pct']}%)")

    manifest = {
        "created_at": datetime.now().astimezone().isoformat(),
        "model": str(model),
        "result_dir": str(result_dir),
        "tool": "nsys_only",
        "cuda_graph": {"enabled": True, "nsys_trace": "graph:host-only", "node_trace": False},
        "execution_controls": {
            "enforce_eager": False,
            "enable_prefix_caching": False,
            "vllm_enable_v1_multiprocessing": False,
            "dtype": args.dtype,
            "max_model_len": args.max_model_len,
            "gpu_memory_utilization": args.gpu_memory_utilization,
            "warmup_iters": args.warmup_iters,
            "profile_iters": args.profile_iters,
        },
        "parallel_strategy": "one batch size per GPU; context/decode serial within GPU",
        "assignments": [{"batch_size": bs, "gpu": gpu} for bs, gpu in assignments],
        "matrix": {"batch_sizes": args.batch_sizes, "input_lens": args.input_lens, "output_lens": args.output_lens},
        "gpu_busy_definition": (
            "union of CUDA Graph activity intervals and CUDA kernel activity "
            "intervals inside each NVTX range"
        ),
        "host_overhead_definition": "NVTX wall time minus combined GPU activity union",
    }
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    nsys = nsys_path()
    all_rows: list[dict[str, Any]] = []
    failures = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(assignments)) as executor:
        futures = [executor.submit(run_bs_worker, args, nsys, model, result_dir, bs, gpu) for bs, gpu in assignments]
        for future in concurrent.futures.as_completed(futures):
            try:
                rows, failed = future.result()
                all_rows.extend(rows)
                failures += failed
            except Exception as error:
                failures += 1
                with CONSOLE_LOCK:
                    print(f"worker 异常：{error}", file=sys.stderr, flush=True)
    if not args.dry_run:
        write_csv(result_dir / "host_gpu_summary.csv", all_rows)
    expected = len(args.batch_sizes) * len(args.input_lens) * len(args.output_lens) * args.profile_iters
    print(f"结果目录：{result_dir}")
    print(f"完成区间：{len(all_rows)}/{expected}；失败 BS 分片：{failures}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
