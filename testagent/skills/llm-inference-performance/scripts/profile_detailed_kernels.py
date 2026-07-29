#!/usr/bin/env python3
"""Independent NSYS collection and analysis for whole-inference CUDA kernels."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from kernel_inventory import analyze_result_dir
from profile_host_gpu import (
    DEFAULT_MODEL_ROOT,
    DEFAULT_RESULTS_ROOT,
    discover_models,
    gpu_list,
    nsys_path,
    resolve_model,
    run_logged,
    scan_gpus,
)


WORKLOAD = Path(__file__).resolve().with_name("detailed_kernel_workload.py")
MEMORY_PROFILE_ERROR_MARKERS = (
    "Error in memory profiling.",
    "Initial free memory",
    "current free memory",
)


def scenario(value: str) -> dict[str, int]:
    parts = [item.strip() for item in value.split(",")]
    if len(parts) != 3:
        raise argparse.ArgumentTypeError("scenario 必须是 BS,CONTEXT,DECODE")
    try:
        batch_size, context_len, decode_len = map(int, parts)
    except ValueError as error:
        raise argparse.ArgumentTypeError("BS/context/decode 必须是整数") from error
    if min(batch_size, context_len, decode_len) <= 0:
        raise argparse.ArgumentTypeError("BS/context/decode 必须是正整数")
    return {
        "batch_size": batch_size,
        "context_len": context_len,
        "decode_len": decode_len,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "独立运行 NSYS，采集完整推理 Timeline，并生成全部 CUDA kernel "
            "调用/耗时表、SVG、报告和 NCU 推荐"
        )
    )
    parser.add_argument("--model-root", type=Path, default=DEFAULT_MODEL_ROOT)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_RESULTS_ROOT)
    parser.add_argument("--result-dir", type=Path)
    parser.add_argument(
        "--scenario",
        action="append",
        type=scenario,
        required=True,
        dest="scenarios",
    )
    parser.add_argument("--gpus", type=gpu_list)
    parser.add_argument("--warmup-iters", type=int, default=1)
    parser.add_argument("--profile-iters", type=int, default=3)
    parser.add_argument("--max-model-len", type=int)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.5)
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--heartbeat-seconds", type=float, default=15.0)
    parser.add_argument("--top", type=int, default=20)
    parser.add_argument("--export-perfetto", action="store_true")
    parser.add_argument("--continue-existing", action="store_true")
    parser.add_argument(
        "--gpu-memory-stability-samples",
        type=int,
        default=3,
        help="每个场景启动前要求连续稳定的显存采样数，默认 3。",
    )
    parser.add_argument(
        "--gpu-memory-stability-interval-seconds",
        type=float,
        default=2.0,
        help="GPU 空闲显存采样间隔，默认 2 秒。",
    )
    parser.add_argument(
        "--gpu-memory-stability-tolerance-mib",
        type=int,
        default=64,
        help="稳定采样窗口允许的最大空闲显存波动，默认 64 MiB。",
    )
    parser.add_argument(
        "--gpu-memory-stability-timeout-seconds",
        type=float,
        default=60.0,
        help="等待目标 GPU 显存稳定的最长时间，默认 60 秒。",
    )
    parser.add_argument(
        "--memory-profile-retries",
        type=int,
        default=2,
        help="vLLM 显存 profiling 受外部进程干扰时的额外重试次数，默认 2。",
    )
    parser.add_argument(
        "--memory-profile-retry-backoff-seconds",
        type=float,
        default=5.0,
        help="显存 profiling 重试前的等待时间，默认 5 秒。",
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_")


def trace_name(index: int, current: dict[str, int]) -> str:
    return (
        f"s{index:02d}_bs{current['batch_size']}_ctx{current['context_len']}_"
        f"decode{current['decode_len']}"
    )


def query_gpu_free_memory_mib(gpu: int) -> int:
    completed = subprocess.run(
        [
            "nvidia-smi",
            "-i",
            str(gpu),
            "--query-gpu=memory.free",
            "--format=csv,noheader,nounits",
        ],
        check=False,
        text=True,
        capture_output=True,
    )
    if completed.returncode:
        detail = completed.stderr.strip() or completed.stdout.strip()
        raise RuntimeError(
            f"GPU {gpu} 空闲显存查询失败：{detail or completed.returncode}"
        )
    first_line = completed.stdout.strip().splitlines()
    if not first_line:
        raise RuntimeError(f"GPU {gpu} 空闲显存查询没有返回数据")
    try:
        return int(float(first_line[0].strip()))
    except ValueError as error:
        raise RuntimeError(
            f"GPU {gpu} 空闲显存返回值无效：{first_line[0]!r}"
        ) from error


def wait_for_gpu_memory_stable(
    gpu: int,
    *,
    samples: int,
    interval_seconds: float,
    tolerance_mib: int,
    timeout_seconds: float,
    query: Callable[[int], int] = query_gpu_free_memory_mib,
    sleeper: Callable[[float], None] = time.sleep,
) -> list[int]:
    """Wait until the target GPU has a stable free-memory window."""

    if samples < 2:
        raise ValueError("gpu-memory-stability-samples 必须至少为 2")
    started = time.monotonic()
    readings: list[int] = []
    last_error = ""
    while True:
        try:
            readings.append(query(gpu))
            last_error = ""
        except RuntimeError as error:
            last_error = str(error)
        window = readings[-samples:]
        if len(window) == samples and max(window) - min(window) <= tolerance_mib:
            return window
        elapsed = time.monotonic() - started
        if elapsed >= timeout_seconds:
            detail = (
                f"最近采样={window} MiB"
                if window
                else f"没有有效采样；最后错误={last_error or 'unknown'}"
            )
            raise TimeoutError(
                f"GPU {gpu} 在 {timeout_seconds:.1f}s 内显存未稳定：{detail}，"
                f"允许波动={tolerance_mib} MiB"
            )
        sleeper(max(0.0, interval_seconds))


def workload_metadata_complete(
    path: Path,
    current: dict[str, int],
    profile_iters: int,
) -> bool:
    if not path.is_file() or path.stat().st_size <= 0:
        return False
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    expected = {
        "batch_size": int(current["batch_size"]),
        "context_len": int(current["context_len"]),
        "decode_len": int(current["decode_len"]),
        "profile_iters": int(profile_iters),
    }
    return (
        payload.get("status") == "completed"
        and payload.get("design") == "detailed_kernel_nsys_v1"
        and all(int(payload.get(key) or 0) == value for key, value in expected.items())
        and len(payload.get("records") or []) == profile_iters
    )


def sqlite_export_complete(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size <= 0:
        return False
    try:
        connection = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        try:
            tables = {
                str(row[0])
                for row in connection.execute(
                    "select name from sqlite_master where type='table'"
                )
            }
        finally:
            connection.close()
    except sqlite3.Error:
        return False
    return {
        "NVTX_EVENTS",
        "CUPTI_ACTIVITY_KIND_KERNEL",
    }.issubset(tables)


def collection_artifacts_complete(
    report: Path,
    metadata: Path,
    current: dict[str, int],
    profile_iters: int,
) -> bool:
    return (
        report.is_file()
        and report.stat().st_size > 0
        and workload_metadata_complete(metadata, current, profile_iters)
    )


def scenario_artifacts_complete(
    report: Path,
    sqlite_path: Path,
    metadata: Path,
    current: dict[str, int],
    profile_iters: int,
) -> bool:
    return (
        collection_artifacts_complete(
            report, metadata, current, profile_iters
        )
        and sqlite_export_complete(sqlite_path)
    )


def is_vllm_memory_profile_error(log: Path) -> bool:
    if not log.is_file():
        return False
    try:
        text = log.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False
    return all(marker in text for marker in MEMORY_PROFILE_ERROR_MARKERS)


def _remove_incomplete_artifacts(paths: tuple[Path, ...]) -> None:
    for path in paths:
        path.unlink(missing_ok=True)


def collect_nsys_scenario(
    *,
    command: list[str],
    report: Path,
    sqlite_path: Path,
    metadata: Path,
    canonical_log: Path,
    env: dict[str, str],
    label: str,
    heartbeat_seconds: float,
    gpu: int,
    current: dict[str, int],
    profile_iters: int,
    stability_samples: int,
    stability_interval_seconds: float,
    stability_tolerance_mib: int,
    stability_timeout_seconds: float,
    memory_profile_retries: int,
    retry_backoff_seconds: float,
) -> dict[str, Any]:
    """Collect one scenario, retrying only transient vLLM memory profiling."""

    attempts = memory_profile_retries + 1
    memory_windows: list[list[int]] = []
    last_error = ""
    last_log = canonical_log
    for attempt in range(1, attempts + 1):
        try:
            window = wait_for_gpu_memory_stable(
                gpu,
                samples=stability_samples,
                interval_seconds=stability_interval_seconds,
                tolerance_mib=stability_tolerance_mib,
                timeout_seconds=stability_timeout_seconds,
            )
            memory_windows.append(window)
            print(
                f"[{label}] GPU {gpu} 空闲显存稳定：{window} MiB",
                flush=True,
            )
        except TimeoutError as error:
            last_error = f"gpu_memory_unstable: {error}"
            print(f"[{label}] {last_error}", file=sys.stderr, flush=True)
            if attempt < attempts:
                time.sleep(max(0.0, retry_backoff_seconds))
                continue
            return {
                "status": "failed",
                "attempts": attempt,
                "error_kind": "gpu_memory_unstable",
                "error": str(error),
                "log": "",
                "memory_windows_mib": memory_windows,
            }

        _remove_incomplete_artifacts((report, sqlite_path, metadata))
        attempt_log = canonical_log.with_name(
            f"{canonical_log.stem}_attempt{attempt}{canonical_log.suffix}"
        )
        status = run_logged(
            command,
            attempt_log,
            env,
            f"{label} | attempt {attempt}/{attempts}",
            heartbeat_seconds,
            False,
        )
        canonical_log.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(attempt_log, canonical_log)
        last_log = attempt_log
        if (
            status == 0
            and collection_artifacts_complete(
                report, metadata, current, profile_iters
            )
        ):
            return {
                "status": "collected",
                "attempts": attempt,
                "error_kind": "",
                "error": "",
                "log": str(canonical_log),
                "memory_windows_mib": memory_windows,
            }

        retryable = is_vllm_memory_profile_error(attempt_log)
        if retryable:
            last_error = "vllm_memory_profiling_interference"
        elif status == 0:
            last_error = "workload_metadata_missing_or_invalid"
        else:
            last_error = f"nsys_exit_{status}"
        if retryable and attempt < attempts:
            print(
                f"[{label}] 检测到 vLLM 显存 profiling 受外部进程干扰，"
                f"{retry_backoff_seconds:.1f}s 后只重试当前场景。",
                file=sys.stderr,
                flush=True,
            )
            time.sleep(max(0.0, retry_backoff_seconds))
            continue
        break
    return {
        "status": "failed",
        "attempts": min(attempts, attempt),
        "error_kind": last_error,
        "error": last_error,
        "log": str(last_log),
        "memory_windows_mib": memory_windows,
    }


def write_scenario_statuses(
    result_dir: Path,
    statuses: list[dict[str, Any]],
) -> None:
    payload = {
        "design": "detailed_kernel_nsys_scenario_status_v1",
        "updated_at": datetime.now().astimezone().isoformat(),
        "completed": sum(row["status"] == "completed" for row in statuses),
        "failed": sum(row["status"] == "failed" for row in statuses),
        "scenarios": statuses,
    }
    (result_dir / "scenario_status.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def build_nsys_command(
    args: argparse.Namespace,
    *,
    nsys: str,
    model: Path,
    current: dict[str, int],
    prefix: Path,
    json_path: Path,
    max_model_len: int,
) -> list[str]:
    return [
        nsys,
        "profile",
        "--trace-fork-before-exec=true",
        "-w",
        "true",
        "-t",
        "cuda,nvtx,osrt,cudnn,cublas",
        "--cuda-graph-trace=node",
        "-s",
        "none",
        "--force-overwrite=true",
        "-o",
        str(prefix),
        sys.executable,
        str(WORKLOAD),
        "--model",
        str(model),
        "--batch-size",
        str(current["batch_size"]),
        "--context-len",
        str(current["context_len"]),
        "--decode-len",
        str(current["decode_len"]),
        "--warmup-iters",
        str(args.warmup_iters),
        "--profile-iters",
        str(args.profile_iters),
        "--max-model-len",
        str(max_model_len),
        "--gpu-memory-utilization",
        str(args.gpu_memory_utilization),
        "--dtype",
        args.dtype,
        "--json-out",
        str(json_path),
    ]


def main() -> int:
    args = parse_args()
    if not 1 <= args.profile_iters <= 20:
        raise SystemExit("profile-iters 必须在 1..20")
    if not 0 <= args.warmup_iters <= 20:
        raise SystemExit("warmup-iters 必须在 0..20")
    if len(args.scenarios) > 32:
        raise SystemExit("一次最多 32 个 detailed-kernel NSYS 场景")
    if args.gpu_memory_stability_samples < 2:
        raise SystemExit("gpu-memory-stability-samples 必须至少为 2")
    if args.gpu_memory_stability_interval_seconds < 0:
        raise SystemExit("gpu-memory-stability-interval-seconds 不能为负数")
    if args.gpu_memory_stability_tolerance_mib < 0:
        raise SystemExit("gpu-memory-stability-tolerance-mib 不能为负数")
    if args.gpu_memory_stability_timeout_seconds <= 0:
        raise SystemExit("gpu-memory-stability-timeout-seconds 必须为正数")
    if not 0 <= args.memory_profile_retries <= 10:
        raise SystemExit("memory-profile-retries 必须在 0..10")
    if args.memory_profile_retry_backoff_seconds < 0:
        raise SystemExit("memory-profile-retry-backoff-seconds 不能为负数")
    models = discover_models(args.model_root, "", "")
    model = resolve_model(args.model_dir, models)
    if model is None:
        return 0
    config = json.loads((model / "config.json").read_text(encoding="utf-8"))
    model_limit = int(config.get("max_position_embeddings") or 0)
    required_lengths = [
        int(item["context_len"]) + int(item["decode_len"])
        for item in args.scenarios
    ]
    required_max = max(required_lengths)
    if model_limit and required_max > model_limit:
        raise SystemExit(
            f"场景长度 {required_max} 超过模型 max_position_embeddings={model_limit}"
        )
    max_model_len = args.max_model_len or max(128, required_max)
    if max_model_len < required_max:
        raise SystemExit(
            f"max-model-len={max_model_len} 小于场景所需长度 {required_max}"
        )
    if model_limit:
        max_model_len = min(max_model_len, model_limit)

    if args.gpus:
        gpu_ids = list(args.gpus)
    else:
        gpu_ids = [int(scan_gpus(1, args.dry_run)[0]["gpu"])]
    if not gpu_ids:
        raise SystemExit("没有可用 GPU")

    if args.result_dir:
        result_dir = args.result_dir.expanduser().resolve()
    else:
        timestamp = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S")
        result_dir = (
            args.output_dir.expanduser().resolve()
            / f"detailed_kernel_{timestamp}_{safe_name(model.name)}"
        )
    for name in ("nsys", "raw", "logs", "kernel_analysis"):
        (result_dir / name).mkdir(parents=True, exist_ok=True)

    assignments = []
    for index, current in enumerate(args.scenarios, 1):
        assignments.append({
            **current,
            "trace_name": trace_name(index, current),
            "gpu": gpu_ids[(index - 1) % len(gpu_ids)],
        })
    manifest = {
        "created_at": datetime.now().astimezone().isoformat(),
        "design": "detailed_kernel_nsys_v1",
        "instrumentation_contract": "attention_mlp_lm_head_v2",
        "model": str(model),
        "result_dir": str(result_dir),
        "execution_mode": "eager_whole_inference_kernel_timeline",
        "enforce_eager": True,
        "enable_prefix_caching": False,
        "warmup_iters": args.warmup_iters,
        "profile_iters": args.profile_iters,
        "max_model_len": max_model_len,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "dtype": args.dtype,
        "gpu_memory_stability_policy": {
            "samples": args.gpu_memory_stability_samples,
            "interval_seconds": args.gpu_memory_stability_interval_seconds,
            "tolerance_mib": args.gpu_memory_stability_tolerance_mib,
            "timeout_seconds": args.gpu_memory_stability_timeout_seconds,
            "memory_profile_retries": args.memory_profile_retries,
            "retry_backoff_seconds": args.memory_profile_retry_backoff_seconds,
        },
        "assignments": assignments,
        "analysis_program": str(Path(__file__).resolve().with_name("kernel_inventory.py")),
        "independence_contract": (
            "This workflow owns its NSYS collection, SQLite parser, exhaustive "
            "charts and report; it does not invoke module_analysis.py."
        ),
    }
    if not args.dry_run:
        (result_dir / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    nsys = nsys_path()
    statuses: list[dict[str, Any]] = []
    for current in assignments:
        name = str(current["trace_name"])
        gpu = int(current["gpu"])
        prefix = result_dir / "nsys" / name
        report = prefix.with_suffix(".nsys-rep")
        sqlite_path = prefix.with_suffix(".sqlite")
        json_path = result_dir / "raw" / f"{name}.json"
        label = (
            f"Detailed NSYS | GPU {gpu} | BS {current['batch_size']} | "
            f"context {current['context_len']} | decode {current['decode_len']}"
        )
        env = os.environ.copy()
        env.update({
            "CUDA_VISIBLE_DEVICES": str(gpu),
            "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
            "VLLM_USE_FLASHINFER_SAMPLER": "0",
            "PYTHONUNBUFFERED": "1",
            "PATH": str(Path(sys.prefix) / "bin")
            + os.pathsep
            + env.get("PATH", ""),
        })
        status_row: dict[str, Any] = {
            "trace_name": name,
            "gpu": gpu,
            "batch_size": int(current["batch_size"]),
            "context_len": int(current["context_len"]),
            "decode_len": int(current["decode_len"]),
            "status": "pending",
            "attempts": 0,
            "error_kind": "",
            "error": "",
            "nsys_report": str(report),
            "sqlite": str(sqlite_path),
            "metadata": str(json_path),
            "log": str(result_dir / "logs" / f"{name}_nsys.log"),
        }
        if args.dry_run:
            command = build_nsys_command(
                args,
                nsys=nsys,
                model=model,
                current=current,
                prefix=prefix,
                json_path=json_path,
                max_model_len=max_model_len,
            )
            run_logged(
                command,
                result_dir / "logs" / f"{name}_nsys.log",
                env,
                label,
                args.heartbeat_seconds,
                True,
            )
            status_row["status"] = "planned"
            statuses.append(status_row)
            continue

        if (
            args.continue_existing
            and scenario_artifacts_complete(
                report,
                sqlite_path,
                json_path,
                current,
                args.profile_iters,
            )
        ):
            print(
                f"[{label}] 已存在通过完整性校验的 report/SQLite/metadata，跳过。",
                flush=True,
            )
            status_row.update({
                "status": "completed",
                "attempts": 0,
                "resume_action": "skipped_complete",
            })
            statuses.append(status_row)
            write_scenario_statuses(result_dir, statuses)
            continue

        collection_ready = (
            args.continue_existing
            and collection_artifacts_complete(
                report, json_path, current, args.profile_iters
            )
        )
        if collection_ready:
            collection_result = {
                "status": "collected",
                "attempts": 0,
                "error_kind": "",
                "error": "",
                "log": status_row["log"],
                "memory_windows_mib": [],
                "resume_action": "export_existing_report",
            }
        else:
            command = build_nsys_command(
                args,
                nsys=nsys,
                model=model,
                current=current,
                prefix=prefix,
                json_path=json_path,
                max_model_len=max_model_len,
            )
            collection_result = collect_nsys_scenario(
                command=command,
                report=report,
                sqlite_path=sqlite_path,
                metadata=json_path,
                canonical_log=result_dir / "logs" / f"{name}_nsys.log",
                env=env,
                label=label,
                heartbeat_seconds=args.heartbeat_seconds,
                gpu=gpu,
                current=current,
                profile_iters=args.profile_iters,
                stability_samples=args.gpu_memory_stability_samples,
                stability_interval_seconds=(
                    args.gpu_memory_stability_interval_seconds
                ),
                stability_tolerance_mib=(
                    args.gpu_memory_stability_tolerance_mib
                ),
                stability_timeout_seconds=(
                    args.gpu_memory_stability_timeout_seconds
                ),
                memory_profile_retries=args.memory_profile_retries,
                retry_backoff_seconds=(
                    args.memory_profile_retry_backoff_seconds
                ),
            )
        status_row.update(collection_result)
        if collection_result["status"] != "collected":
            status_row["status"] = "failed"
            statuses.append(status_row)
            write_scenario_statuses(result_dir, statuses)
            continue

        export = [
            nsys,
            "export",
            "--type",
            "sqlite",
            "--force-overwrite",
            "true",
            "-o",
            str(sqlite_path),
            str(report),
        ]
        status = run_logged(
            export,
            result_dir / "logs" / f"{name}_export.log",
            env,
            f"{label} export",
            args.heartbeat_seconds,
            False,
        )
        if status:
            status_row.update({
                "status": "failed",
                "error_kind": f"nsys_export_exit_{status}",
                "error": f"NSYS SQLite export exited {status}",
            })
        elif not sqlite_export_complete(sqlite_path):
            status_row.update({
                "status": "failed",
                "error_kind": "sqlite_missing_required_tables",
                "error": "导出的 SQLite 缺少 NVTX 或 CUDA kernel 表",
            })
        else:
            status_row["status"] = "completed"
        statuses.append(status_row)
        write_scenario_statuses(result_dir, statuses)

    if args.dry_run:
        print(json.dumps({
            "dry_run": True,
            "result_dir": str(result_dir),
            "scenarios": assignments,
        }, ensure_ascii=False, indent=2))
        return 0
    failures = [row for row in statuses if row["status"] == "failed"]
    if failures:
        completed = sum(row["status"] == "completed" for row in statuses)
        print(
            f"Detailed NSYS 完成场景数：{completed}；失败场景数：{len(failures)}",
            file=sys.stderr,
        )
        for row in failures:
            print(
                f"- {row['trace_name']} | GPU={row['gpu']} | "
                f"attempts={row['attempts']} | {row['error_kind']} | "
                f"log={row['log']}",
                file=sys.stderr,
            )
        print(
            f"场景状态：{result_dir / 'scenario_status.json'}",
            file=sys.stderr,
        )
        return 1

    analysis = analyze_result_dir(
        result_dir,
        top=args.top,
        export_perfetto=args.export_perfetto,
    )
    print(json.dumps({
        "status": "completed",
        "result_dir": str(result_dir),
        "timeline_count": len(assignments),
        "analysis": analysis,
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
