#!/usr/bin/env python3
"""Profile one user-selected CUDA kernel in one or more validated scenarios."""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import hashlib
import json
import os
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from ncu_metrics import NCU, SECTIONS, aggregate, import_raw, write_csv
from ncu_parallel import assign_scenarios_by_batch, assignment_records
from profile_host_gpu import (
    DEFAULT_MODEL_ROOT,
    DEFAULT_RESULTS_ROOT,
    discover_models,
    gpu_list,
    resolve_model,
    run_logged,
    safe_name,
    scan_gpus,
)
from profile_ncu_strict_phases import read_validation


WORKLOAD = Path(__file__).resolve().with_name("ncu_strict_phase_workload.py")
PHASES = {"prefill", "decode"}


def scenario(value: str) -> dict[str, Any]:
    """Parse PHASE,BS,CONTEXT,PRIOR_DECODE."""

    parts = [item.strip() for item in value.split(",")]
    if len(parts) != 4:
        raise argparse.ArgumentTypeError(
            "scenario 必须是 PHASE,BS,CONTEXT,PRIOR_DECODE"
        )
    phase = parts[0].lower()
    if phase not in PHASES:
        raise argparse.ArgumentTypeError(f"phase 必须是 {sorted(PHASES)}")
    try:
        batch_size, context_len, prior_decode_tokens = map(int, parts[1:])
    except ValueError as error:
        raise argparse.ArgumentTypeError("BS/context/prior-decode 必须是整数") from error
    if batch_size <= 0 or context_len <= 0:
        raise argparse.ArgumentTypeError("BS 和 context 必须为正整数")
    if phase == "decode" and prior_decode_tokens < 1:
        raise argparse.ArgumentTypeError("Decode 的 prior-decode 必须至少为 1")
    if phase == "prefill":
        prior_decode_tokens = max(0, prior_decode_tokens)
    return {
        "phase": phase,
        "batch_size": batch_size,
        "context_len": context_len,
        "prior_decode_tokens": prior_decode_tokens,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="对用户从 NSYS 清单中选择的单个 CUDA kernel 执行 metadata-validated NCU"
    )
    parser.add_argument("--model-root", type=Path, default=DEFAULT_MODEL_ROOT)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_RESULTS_ROOT)
    parser.add_argument("--result-dir", type=Path)
    parser.add_argument("--candidate-id", default="")
    parser.add_argument("--kernel-name", required=True)
    parser.add_argument(
        "--kernel-name-base",
        choices=("function", "demangled", "mangled"),
        default="function",
    )
    parser.add_argument(
        "--scenario",
        action="append",
        type=scenario,
        required=True,
        dest="scenarios",
    )
    parser.add_argument(
        "--gpus",
        type=gpu_list,
        help=(
            "逗号分隔的 GPU ID；多卡时按 BS 分组并行，"
            "同一卡上的场景串行。省略时使用一张最空闲 GPU。"
        ),
    )
    parser.add_argument("--launch-count", type=int, default=1)
    parser.add_argument("--max-model-len", type=int)
    parser.add_argument("--max-num-batched-tokens", type=int, default=16384)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.5)
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--heartbeat-seconds", type=float, default=15.0)
    parser.add_argument("--continue-existing", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def _safe_kernel_slug(name: str) -> str:
    readable = re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("_")[:48]
    digest = hashlib.sha1(name.encode("utf-8")).hexdigest()[:10]
    return f"{readable or 'kernel'}_{digest}"


def build_ncu_command(
    args: argparse.Namespace,
    *,
    model: Path,
    current: dict[str, Any],
    prefix: Path,
    json_path: Path,
) -> list[str]:
    batch_size = int(current["batch_size"])
    context_len = int(current["context_len"])
    prior_decode_tokens = int(current["prior_decode_tokens"])
    phase = str(current["phase"])
    required_length = context_len + (prior_decode_tokens if phase == "decode" else 0) + 1
    max_model_len = args.max_model_len or max(128, required_length)
    if required_length > max_model_len:
        raise ValueError(
            f"场景需要 max-model-len>={required_length}，当前为 {max_model_len}"
        )
    effective_batched_tokens = min(
        int(args.max_num_batched_tokens), batch_size * max_model_len
    )
    nvtx_range = f"ncu_strict_target_{phase}/"
    command = [
        str(NCU),
        "--target-processes",
        "all",
        "--profile-from-start",
        "off",
        "--nvtx",
        "--nvtx-include",
        nvtx_range,
        "--kernel-name-base",
        args.kernel_name_base,
        "--kernel-name",
        args.kernel_name,
        "--launch-count",
        str(args.launch_count),
        "--replay-mode",
        "kernel",
        "--force-overwrite",
        "-o",
        str(prefix),
    ]
    for section_name in SECTIONS:
        command.extend(["--section", section_name])
    command.extend([
        sys.executable,
        str(WORKLOAD),
        "--model",
        str(model),
        "--batch-size",
        str(batch_size),
        "--context-len",
        str(context_len),
        "--prior-decode-tokens",
        str(prior_decode_tokens),
        "--phase",
        phase,
        "--module",
        "attention",
        "--max-model-len",
        str(max_model_len),
        "--max-num-batched-tokens",
        str(effective_batched_tokens),
        "--layer-index",
        "0",
        "--gpu-memory-utilization",
        str(args.gpu_memory_utilization),
        "--dtype",
        args.dtype,
        "--json-out",
        str(json_path),
    ])
    return command


def _read_existing_rows(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _deduplicate_scenarios(scenarios: list[dict[str, Any]]) -> list[dict[str, Any]]:
    unique: list[dict[str, Any]] = []
    seen: set[tuple[str, int, int, int]] = set()
    for current in scenarios:
        key = (
            str(current["phase"]),
            int(current["batch_size"]),
            int(current["context_len"]),
            int(current["prior_decode_tokens"]),
        )
        if key not in seen:
            seen.add(key)
            unique.append(current)
    return unique


def _validate_nsys_selection_contract(
    args: argparse.Namespace, result_dir: Path
) -> None:
    """Reject directory slugs and shape-unverified exact-kernel requests."""

    slug_manifest = result_dir / "kernel_ncu" / args.kernel_name / "manifest.json"
    if slug_manifest.is_file():
        try:
            slug_data = json.loads(slug_manifest.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            slug_data = {}
        actual = str(slug_data.get("kernel_name") or "")
        candidate = str(slug_data.get("candidate_id") or "")
        raise SystemExit(
            "kernel-name 收到了 kernel_ncu 目录 slug，而不是 CUDA function："
            f"{args.kernel_name}。真实 kernel={actual or 'manifest 缺失'}；"
            f"candidate_id={candidate or '未记录'}。请使用 candidate_id 重新创建请求。"
        )

    inventory = result_dir / "kernel_analysis" / "kernel_inventory.csv"
    if not inventory.is_file():
        raise SystemExit(f"缺少 NSYS kernel inventory，不能验证 NCU selector：{inventory}")
    with inventory.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if args.candidate_id:
        matches = [
            row for row in rows
            if row.get("candidate_id") == args.candidate_id
        ]
    else:
        matches = [
            row for row in rows
            if args.kernel_name in {
                str(row.get("ncu_kernel_name") or ""),
                str(row.get("kernel_demangled_name") or ""),
                str(row.get("kernel_short_name") or ""),
            }
        ]
    if not matches:
        selector = args.candidate_id or args.kernel_name
        raise SystemExit(
            f"NSYS kernel inventory 中不存在 selector={selector}；"
            "不能对未观察到的函数/shape 启动 NCU。"
        )
    selectors = {
        (
            str(row.get("ncu_kernel_name_base") or "function"),
            str(row.get("ncu_kernel_name") or ""),
        )
        for row in matches
    }
    if len(selectors) != 1:
        raise SystemExit("selector 对应多个 NCU kernel，请重新生成 NSYS inventory")
    expected_base, expected_name = selectors.pop()
    if args.kernel_name != expected_name:
        raise SystemExit(
            f"kernel-name 与 NSYS selector 不一致：收到 {args.kernel_name}；"
            f"应为 {expected_name}"
        )
    args.kernel_name_base = expected_base

    def observed(current: dict[str, Any], row: dict[str, str]) -> bool:
        if str(row.get("phase") or "") != str(current["phase"]):
            return False
        if int(float(row.get("batch_size") or 0)) != int(current["batch_size"]):
            return False
        if int(float(row.get("input_len") or 0)) != int(current["context_len"]):
            return False
        if current["phase"] == "decode":
            return int(float(row.get("output_len") or 0)) == (
                int(current["prior_decode_tokens"]) + 1
            )
        return True

    incompatible = [
        current for current in args.scenarios
        if not any(observed(current, row) for row in matches)
    ]
    if incompatible:
        compatible = sorted({
            (
                str(row.get("phase") or ""),
                int(float(row.get("batch_size") or 0)),
                int(float(row.get("input_len") or 0)),
                int(float(row.get("output_len") or 0)),
            )
            for row in matches
        })
        raise SystemExit(
            "请求包含该 exact kernel 未经 NSYS 观察的场景："
            f"{incompatible}。已验证来源场景={compatible}。"
            "请先对目标矩阵运行 ProfileDetailedKernels；不同 BS/shape "
            "可能选择不同 GEMM 实现。"
        )


def _upsert_status(
    rows: list[dict[str, Any]],
    *,
    target_name: str,
    values: dict[str, Any],
) -> None:
    rows[:] = [row for row in rows if row.get("scenario_id") != target_name]
    rows.append({"scenario_id": target_name, **values})


def _failure_kind(
    log_path: Path, report: Path, metadata_path: Path
) -> tuple[str, str]:
    if metadata_path.is_file():
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            metadata = {}
        if metadata.get("status") == "failed":
            return (
                "workload_failed",
                str(metadata.get("error") or "目标 workload 在进入采集阶段前失败"),
            )
    text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.is_file() else ""
    if "No kernels were profiled" in text:
        return (
            "no_kernel_match",
            "目标阶段已执行，但精确 kernel 名在该场景中没有命中；"
            "请使用该 candidate 的 NSYS 来源场景。",
        )
    if not report.is_file():
        return "missing_report", "NCU 未生成 .ncu-rep"
    return "collection_failed", "NCU 采集或导出失败"


def _profile_gpu_queue(
    args: argparse.Namespace,
    model: Path,
    kernel_root: Path,
    gpu: int,
    scenarios: list[dict[str, Any]],
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    int,
]:
    """Run one GPU's NCU scenarios serially and return mergeable results."""

    summaries: list[dict[str, Any]] = []
    details: list[dict[str, Any]] = []
    scenario_statuses: list[dict[str, Any]] = []
    failures = 0
    for current in scenarios:
        phase = str(current["phase"])
        batch_size = int(current["batch_size"])
        context_len = int(current["context_len"])
        prior = int(current["prior_decode_tokens"])
        target_name = f"{phase}_bs{batch_size}_ctx{context_len}_prior{prior}"
        prefix = kernel_root / "reports" / target_name
        report = prefix.with_suffix(".ncu-rep")
        raw_csv = kernel_root / "csv" / f"{target_name}_raw.csv"
        json_path = kernel_root / "metadata" / f"{target_name}.json"
        command = build_ncu_command(
            args,
            model=model,
            current=current,
            prefix=prefix,
            json_path=json_path,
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
        label = (
            f"GPU {gpu} | {phase} | BS {batch_size} | context {context_len} | "
            f"prior {prior} | {args.kernel_name}"
        )
        log_path = kernel_root / "logs" / f"{target_name}.log"
        reused = bool(
            args.continue_existing and report.is_file() and json_path.is_file()
        )
        if not reused:
            status = run_logged(
                command,
                log_path,
                env,
                label,
                args.heartbeat_seconds,
                args.dry_run,
            )
            if status or (not args.dry_run and not report.is_file()):
                kind, message = _failure_kind(log_path, report, json_path)
                _upsert_status(
                    scenario_statuses,
                    target_name=target_name,
                    values={
                        "phase": phase,
                        "batch_size": batch_size,
                        "context_len": context_len,
                        "prior_decode_tokens": prior,
                        "gpu": gpu,
                        "status": kind,
                        "message": message,
                        "report": str(report) if report.is_file() else "",
                        "metadata": str(json_path) if json_path.is_file() else "",
                        "raw_csv": "",
                        "updated_at": datetime.now().astimezone().isoformat(),
                    },
                )
                print(f"[{label}] {kind}: {message}", flush=True)
                failures += 1
                continue
        if args.dry_run:
            print("DRY-RUN:", " ".join(command), flush=True)
            continue

        try:
            target_sequence_length = (
                context_len + prior if phase == "decode" else context_len
            )
            validation = read_validation(
                json_path,
                batch_size,
                context_len,
                target_sequence_length,
                phase,
                "attention",
                0,
            )
            raw_rows = import_raw(report, raw_csv)
            summary, kernel_rows = aggregate(
                raw_rows,
                model.name,
                gpu,
                batch_size,
                context_len,
                prior,
                "selected_kernel",
                0,
                1,
            )
        except Exception as error:
            _upsert_status(
                scenario_statuses,
                target_name=target_name,
                values={
                    "phase": phase,
                    "batch_size": batch_size,
                    "context_len": context_len,
                    "prior_decode_tokens": prior,
                    "gpu": gpu,
                    "status": "postprocess_failed",
                    "message": f"{type(error).__name__}: {error}",
                    "report": str(report) if report.is_file() else "",
                    "metadata": str(json_path) if json_path.is_file() else "",
                    "raw_csv": str(raw_csv) if raw_csv.is_file() else "",
                    "updated_at": datetime.now().astimezone().isoformat(),
                },
            )
            print(f"[{label}] postprocess_failed: {error}", flush=True)
            failures += 1
            continue
        common = {
            "candidate_id": args.candidate_id,
            "selected_kernel_name": args.kernel_name,
            "selected_kernel_name_base": args.kernel_name_base,
            "phase": phase,
            "target_validation_passed": True,
            "test_design": "selected_kernel_ncu_v2",
            "profiled_forward_count": len(
                validation.get("target_forwards") or [validation["target_forward"]]
            ),
            "ncu_replay_not_serving_latency": True,
        }
        summary.update(common)
        summary.pop("extrapolated_all_layers_duration_ms", None)
        summary.pop("extrapolated_all_layers_dram_bytes", None)
        summary.pop("extrapolated_all_layers_l2_bytes", None)
        for row in kernel_rows:
            row.update(common)
        summaries.append(summary)
        details.extend(kernel_rows)
        _upsert_status(
            scenario_statuses,
            target_name=target_name,
            values={
                "phase": phase,
                "batch_size": batch_size,
                "context_len": context_len,
                "prior_decode_tokens": prior,
                "gpu": gpu,
                "status": "completed",
                "message": "四个 NCU section 已采集、目标 metadata 已验证并成功导出 raw CSV",
                "report": str(report),
                "metadata": str(json_path),
                "raw_csv": str(raw_csv),
                "updated_at": datetime.now().astimezone().isoformat(),
            },
        )
        print(
            f"[{label}] kernels={summary['kernel_count']} "
            f"duration={summary['duration_ms']:.4f} ms "
            f"DRAM={summary['dram_total_bytes'] / 1e6:.3f} MB",
            flush=True,
        )
    return summaries, details, scenario_statuses, failures


def _same_scenario(
    row: dict[str, Any],
    current: dict[str, Any],
) -> bool:
    return (
        str(row.get("phase")) == str(current["phase"])
        and int(float(row.get("batch_size") or 0)) == int(current["batch_size"])
        and int(float(row.get("context_len") or 0)) == int(current["context_len"])
        and int(float(row.get("prior_decode_tokens") or 0))
        == int(current["prior_decode_tokens"])
    )


def main() -> int:
    args = parse_args()
    if not args.kernel_name.strip() or len(args.kernel_name) > 2048:
        raise SystemExit("kernel-name 不能为空且不能超过 2048 字符")
    if not 1 <= args.launch_count <= 32:
        raise SystemExit("launch-count 必须在 1..32")
    args.scenarios = _deduplicate_scenarios(args.scenarios)
    models = discover_models(args.model_root, "", "")
    model = resolve_model(args.model_dir, models)
    if model is None:
        return 0
    config = json.loads((model / "config.json").read_text(encoding="utf-8"))
    model_limit = int(config.get("max_position_embeddings") or 0)
    for current in args.scenarios:
        required = int(current["context_len"]) + (
            int(current["prior_decode_tokens"])
            if current["phase"] == "decode"
            else 0
        ) + 1
        if model_limit and required > model_limit:
            raise SystemExit(
                f"场景长度 {required} 超过模型 max_position_embeddings={model_limit}"
            )

    result_dir = (
        args.result_dir.expanduser().resolve()
        if args.result_dir
        else args.output_dir.expanduser().resolve()
        / f"single_model_{safe_name(model)}_module_test"
    )
    _validate_nsys_selection_contract(args, result_dir)
    kernel_root = result_dir / "kernel_ncu" / _safe_kernel_slug(args.kernel_name)
    for name in ("reports", "csv", "metadata", "logs"):
        (kernel_root / name).mkdir(parents=True, exist_ok=True)

    if args.gpus:
        gpu_ids = list(args.gpus)
    else:
        gpu_ids = [int(scan_gpus(1, args.dry_run)[0]["gpu"])]
    if not gpu_ids:
        raise SystemExit("没有可用 GPU")
    assignments = assign_scenarios_by_batch(args.scenarios, gpu_ids)
    print("NCU 多 GPU 调度（不同 GPU 并行、同一 GPU 内串行）：", flush=True)
    for gpu, queue in assignments:
        batches = sorted({int(item["batch_size"]) for item in queue})
        print(f"  GPU {gpu} <- BS {batches}，{len(queue)} 个场景", flush=True)

    manifest = {
        "created_at": datetime.now().astimezone().isoformat(),
        "design": "selected_kernel_ncu_v2",
        "model": str(model),
        "candidate_id": args.candidate_id,
        "kernel_name": args.kernel_name,
        "kernel_name_base": args.kernel_name_base,
        "launch_count": args.launch_count,
        "scenarios": args.scenarios,
        "gpus": gpu_ids,
        "parallel_strategy": (
            "scenarios grouped by batch size; one serial queue per GPU; "
            "GPU queues run concurrently"
        ),
        "assignments": assignment_records(assignments),
        "sections": list(SECTIONS),
        "selection_contract": (
            "Kernel was selected from NSYS inventory by the user; NCU is filtered "
            "by exact kernel name inside one metadata-validated target phase."
        ),
        "interpretation_warning": (
            "NCU replay duration is profiler measurement and must not be used as "
            "normal serving latency."
        ),
    }
    if not args.dry_run:
        (kernel_root / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    summaries: list[dict[str, Any]] = _read_existing_rows(
        kernel_root / "selected_kernel_summary.csv"
    ) if args.continue_existing else []
    details: list[dict[str, Any]] = _read_existing_rows(
        kernel_root / "selected_kernel_metrics.csv"
    ) if args.continue_existing else []
    status_path = kernel_root / "scenario_status.csv"
    scenario_statuses: list[dict[str, Any]] = _read_existing_rows(status_path)
    failures = 0
    with concurrent.futures.ThreadPoolExecutor(
        max_workers=len(assignments)
    ) as pool:
        futures = {
            pool.submit(
                _profile_gpu_queue,
                args,
                model,
                kernel_root,
                gpu,
                queue,
            ): len(queue)
            for gpu, queue in assignments
        }
        for future in concurrent.futures.as_completed(futures):
            try:
                worker_summaries, worker_details, worker_statuses, failed = (
                    future.result()
                )
            except Exception as error:
                print(f"selected-kernel NCU worker 异常：{error}", flush=True)
                failures += futures[future]
                continue
            for current in worker_summaries:
                summaries[:] = [
                    row for row in summaries
                    if not _same_scenario(row, current)
                ]
                details[:] = [
                    row for row in details
                    if not _same_scenario(row, current)
                ]
                summaries.append(current)
            details.extend(worker_details)
            for current in worker_statuses:
                scenario_id = str(current["scenario_id"])
                _upsert_status(
                    scenario_statuses,
                    target_name=scenario_id,
                    values={
                        key: value
                        for key, value in current.items()
                        if key != "scenario_id"
                    },
                )
            failures += failed

    if not args.dry_run:
        summaries.sort(
            key=lambda row: (
                str(row["phase"]),
                int(float(row["batch_size"])),
                int(float(row["context_len"])),
                int(float(row["prior_decode_tokens"])),
            )
        )
        write_csv(kernel_root / "selected_kernel_summary.csv", summaries)
        write_csv(kernel_root / "selected_kernel_metrics.csv", details)
        scenario_statuses.sort(key=lambda row: str(row["scenario_id"]))
        write_csv(status_path, scenario_statuses)
    print(
        json.dumps(
            {
                "kernel_root": str(kernel_root),
                "completed_scenarios": 0 if args.dry_run else len(summaries),
                "requested_scenarios": len(args.scenarios),
                "failures": failures,
                "dry_run": args.dry_run,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return int(failures > 0)


if __name__ == "__main__":
    raise SystemExit(main())
