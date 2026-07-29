#!/usr/bin/env python3
"""Profile one stable logical operator across arbitrary validated scenarios."""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
import os
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from logical_operator_ranges import LOGICAL_OPERATORS
from ncu_metrics import (
    NCU,
    SECTIONS,
    aggregate,
    import_raw,
    scheduler_execution_fields,
    write_csv,
)
from ncu_parallel import assign_scenarios_by_batch, assignment_records
from profile_host_gpu import (
    DEFAULT_MODEL_ROOT,
    DEFAULT_RESULTS_ROOT,
    discover_models,
    gpu_list,
    resolve_model,
    run_logged,
    scan_gpus,
)


WORKLOAD = Path(__file__).resolve().with_name("ncu_strict_phase_workload.py")


def scenario(value: str) -> dict[str, Any]:
    parts = [item.strip() for item in value.split(",")]
    if len(parts) != 4 or parts[0] not in {"prefill", "decode"}:
        raise argparse.ArgumentTypeError(
            "scenario 必须是 PHASE,BS,CONTEXT,DECODE"
        )
    try:
        batch, context, decode = map(int, parts[1:])
    except ValueError as error:
        raise argparse.ArgumentTypeError("BS/context/decode 必须是整数") from error
    if min(batch, context, decode) <= 0:
        raise argparse.ArgumentTypeError("BS/context/decode 必须是正整数")
    if parts[0] == "decode" and decode < 2:
        raise argparse.ArgumentTypeError("Decode 场景的 decode 必须至少为 2")
    return {
        "phase": parts[0],
        "batch_size": batch,
        "context_len": context,
        "decode_len": decode,
        "prior_decode_tokens": decode - 1 if parts[0] == "decode" else 0,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="通过逻辑算子 NVTX 范围跨场景运行 NCU，不固定 CUDA kernel 名"
    )
    parser.add_argument("--model-root", type=Path, default=DEFAULT_MODEL_ROOT)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_RESULTS_ROOT)
    parser.add_argument("--result-dir", type=Path)
    parser.add_argument(
        "--logical-operator", choices=LOGICAL_OPERATORS, required=True
    )
    parser.add_argument(
        "--scenario", action="append", type=scenario, required=True,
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
    parser.add_argument("--layer-index", type=int, default=0)
    parser.add_argument("--max-model-len", type=int)
    parser.add_argument("--max-num-batched-tokens", type=int, default=16384)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.5)
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--heartbeat-seconds", type=float, default=15.0)
    parser.add_argument("--continue-existing", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def build_command(
    args: argparse.Namespace,
    *,
    model: Path,
    current: dict[str, Any],
    prefix: Path,
    metadata: Path,
) -> list[str]:
    phase = str(current["phase"])
    batch = int(current["batch_size"])
    context = int(current["context_len"])
    prior = int(current["prior_decode_tokens"])
    required_length = context + (prior if phase == "decode" else 0) + 1
    max_model_len = args.max_model_len or max(128, required_length)
    if required_length > max_model_len:
        raise ValueError(
            f"场景需要 max-model-len>={required_length}，当前为 {max_model_len}"
        )
    max_batched = min(args.max_num_batched_tokens, batch * max_model_len)
    command = [
        str(NCU),
        "--target-processes", "all",
        "--profile-from-start", "off",
        "--nvtx", "--nvtx-include",
        (
            f"ncu_logical_{phase}_{args.logical_operator}_"
            f"layer{args.layer_index}/"
        ),
        "--replay-mode", "kernel",
        "--force-overwrite",
        "-o", str(prefix),
    ]
    for section in SECTIONS:
        command.extend(["--section", section])
    command.extend([
        sys.executable, str(WORKLOAD),
        "--model", str(model),
        "--batch-size", str(batch),
        "--context-len", str(context),
        "--prior-decode-tokens", str(prior),
        "--phase", phase,
        "--logical-operator", args.logical_operator,
        "--layer-index", str(args.layer_index),
        "--max-model-len", str(max_model_len),
        "--max-num-batched-tokens", str(max_batched),
        "--gpu-memory-utilization", str(args.gpu_memory_utilization),
        "--dtype", args.dtype,
        "--json-out", str(metadata),
    ])
    return command


def validate_metadata(
    path: Path,
    current: dict[str, Any],
    logical_operator: str,
    layer_index: int,
) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    phase = str(current["phase"])
    expected_ranges = (
        len((payload.get("prefill_validation") or {}).get(
            "chunk_actual_tokens", []
        ))
        if phase == "prefill"
        else 1
    )
    valid = (
        payload.get("status") == "completed"
        and payload.get("design") == "strict_phase_logical_operator_v1"
        and payload.get("target_validation_passed") is True
        and payload.get("phase") == phase
        and payload.get("logical_operator") == logical_operator
        and int(payload.get("layer_index", -1)) == layer_index
        and int(payload.get("module_range_count", -1)) == expected_ranges
    )
    if not valid:
        raise RuntimeError(f"逻辑算子目标 metadata 校验失败：{path}")
    return payload


def read_rows(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _profile_gpu_queue(
    args: argparse.Namespace,
    model: Path,
    root: Path,
    gpu: int,
    scenarios: list[dict[str, Any]],
    num_layers: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int]:
    """Run one GPU's assigned scenarios serially."""

    summaries: list[dict[str, Any]] = []
    details: list[dict[str, Any]] = []
    failures = 0
    for current in scenarios:
        phase = str(current["phase"])
        batch = int(current["batch_size"])
        context = int(current["context_len"])
        prior = int(current["prior_decode_tokens"])
        target = f"{phase}_bs{batch}_ctx{context}_prior{prior}"
        prefix = root / "reports" / target
        report = prefix.with_suffix(".ncu-rep")
        raw_csv = root / "csv" / f"{target}_raw.csv"
        metadata = root / "metadata" / f"{target}.json"
        command = build_command(
            args, model=model, current=current, prefix=prefix, metadata=metadata
        )
        env = os.environ.copy()
        env.update({
            "CUDA_VISIBLE_DEVICES": str(gpu),
            "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
            "VLLM_USE_FLASHINFER_SAMPLER": "0",
            "PYTHONUNBUFFERED": "1",
            "PATH": str(Path(sys.prefix) / "bin")
            + os.pathsep + env.get("PATH", ""),
        })
        label = (
            f"GPU {gpu} | {phase} | BS {batch} | context {context} | "
            f"decode {current['decode_len']} | logical {args.logical_operator}"
        )
        reused = (
            args.continue_existing and report.is_file() and metadata.is_file()
        )
        if not reused:
            status = run_logged(
                command, root / "logs" / f"{target}.log", env, label,
                args.heartbeat_seconds, args.dry_run,
            )
            if status or (not args.dry_run and not report.is_file()):
                failures += 1
                continue
        if args.dry_run:
            print("DRY-RUN:", " ".join(command), flush=True)
            continue
        try:
            validation = validate_metadata(
                metadata, current, args.logical_operator, args.layer_index
            )
            raw_rows = import_raw(report, raw_csv)
            summary, kernel_rows = aggregate(
                raw_rows, model.name, gpu, batch, context, prior,
                args.logical_operator, args.layer_index, num_layers,
            )
        except Exception as error:
            print(f"[{label}] 后处理失败：{error}", flush=True)
            failures += 1
            continue
        common = {
            "phase": phase,
            "decode_len": current["decode_len"],
            "logical_operator": args.logical_operator,
            "target_validation_passed": True,
            "test_design": "logical_operator_ncu_v1",
            "configured_max_num_batched_tokens": args.max_num_batched_tokens,
            "ncu_replay_not_serving_latency": True,
            **scheduler_execution_fields(
                validation,
                phase=phase,
                logical_batch_size=batch,
                context_len=context,
            ),
        }
        summary.update(common)
        for row in kernel_rows:
            row.update(common)
        summaries.append(summary)
        details.extend(kernel_rows)
        print(
            f"[{label}] 实际 kernels={summary['kernel_count']}："
            + " | ".join(sorted({row["kernel_name"] for row in kernel_rows})),
            flush=True,
        )
    return summaries, details, failures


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
    if args.layer_index < 0:
        raise SystemExit("layer-index 必须 >=0")
    if args.logical_operator == "lm_head" and args.layer_index != 0:
        raise SystemExit("lm_head 是非分层输出投影，layer-index 必须为 0")
    models = discover_models(args.model_root, "", "")
    model = resolve_model(args.model_dir, models)
    if model is None:
        return 0
    config = json.loads((model / "config.json").read_text(encoding="utf-8"))
    num_layers = int(config.get("num_hidden_layers") or 1)
    if args.layer_index >= num_layers:
        raise SystemExit(
            f"layer-index={args.layer_index} 超过模型层数 {num_layers}"
        )
    result_dir = (
        args.result_dir.expanduser().resolve()
        if args.result_dir
        else args.output_dir.expanduser().resolve()
        / f"logical_operator_ncu_{model.name}"
    )
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", args.logical_operator)
    root = result_dir / "kernel_ncu" / f"logical_{slug}_layer{args.layer_index}"
    for name in ("reports", "csv", "metadata", "logs"):
        (root / name).mkdir(parents=True, exist_ok=True)
    gpu_ids = (
        list(args.gpus)
        if args.gpus
        else [int(scan_gpus(1, args.dry_run)[0]["gpu"])]
    )
    assignments = assign_scenarios_by_batch(args.scenarios, gpu_ids)
    print("NCU 多 GPU 调度（不同 GPU 并行、同一 GPU 内串行）：", flush=True)
    for gpu, queue in assignments:
        batches = sorted({int(item["batch_size"]) for item in queue})
        print(f"  GPU {gpu} <- BS {batches}，{len(queue)} 个场景", flush=True)
    manifest = {
        "created_at": datetime.now().astimezone().isoformat(),
        "design": "logical_operator_ncu_v1",
        "model": str(model),
        "candidate_id": f"logical:{args.logical_operator}:layer{args.layer_index}",
        "kernel_name": f"logical::{args.logical_operator}",
        "logical_operator": args.logical_operator,
        "representative_layer": args.layer_index,
        "scenarios": args.scenarios,
        "gpus": gpu_ids,
        "parallel_strategy": (
            "scenarios grouped by batch size; one serial queue per GPU; "
            "GPU queues run concurrently"
        ),
        "assignments": assignment_records(assignments),
        "sections": list(SECTIONS),
        "max_num_batched_tokens": args.max_num_batched_tokens,
        "selection_contract": (
            "NVTX locks one model call site; no CUDA kernel-name filter is used. "
            "Each scenario may select a different concrete kernel."
        ),
    }
    if not args.dry_run:
        (root / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    summaries = read_rows(root / "logical_operator_summary.csv")
    details = read_rows(root / "logical_operator_metrics.csv")
    failures = 0
    with concurrent.futures.ThreadPoolExecutor(
        max_workers=len(assignments)
    ) as pool:
        futures = {
            pool.submit(
                _profile_gpu_queue,
                args,
                model,
                root,
                gpu,
                queue,
                num_layers,
            ): len(queue)
            for gpu, queue in assignments
        }
        for future in concurrent.futures.as_completed(futures):
            try:
                worker_summaries, worker_details, failed = future.result()
            except Exception as error:
                print(f"logical-operator NCU worker 异常：{error}", flush=True)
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
            failures += failed
    if not args.dry_run:
        write_csv(root / "logical_operator_summary.csv", summaries)
        write_csv(root / "logical_operator_metrics.csv", details)
    print(json.dumps({
        "logical_operator_root": str(root),
        "completed_scenarios": 0 if args.dry_run else len(summaries),
        "requested_scenarios": len(args.scenarios),
        "failures": failures,
        "dry_run": args.dry_run,
    }, ensure_ascii=False, indent=2))
    return int(failures > 0)


if __name__ == "__main__":
    raise SystemExit(main())
