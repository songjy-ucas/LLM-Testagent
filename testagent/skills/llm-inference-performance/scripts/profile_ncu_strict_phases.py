#!/usr/bin/env python3
"""Profile metadata-validated Prefill/Decode Attention and MLP phases with NCU."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from profile_host_gpu import (
    DEFAULT_MODEL_ROOT,
    DEFAULT_RESULTS_ROOT,
    discover_models,
    gpu_list,
    int_list,
    run_logged,
    safe_name,
    scan_gpus,
    resolve_model,
)
from ncu_metrics import METRICS, NCU, aggregate, import_raw, write_csv


WORKLOAD = Path(__file__).resolve().with_name("ncu_strict_phase_workload.py")
PHASES = ("prefill", "decode")


def phase_list(value: str) -> list[str]:
    phases = [item.strip().lower() for item in value.split(",") if item.strip()]
    invalid = [phase for phase in phases if phase not in PHASES]
    if not phases or invalid:
        raise argparse.ArgumentTypeError(
            f"phases must be a comma-separated subset of {PHASES}; invalid={invalid}"
        )
    return list(dict.fromkeys(phases))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-root", type=Path, default=DEFAULT_MODEL_ROOT)
    parser.add_argument(
        "--model-dir", type=Path,
        help="跳过交互，直接测试指定的完整模型目录（Agent 调用推荐）",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_RESULTS_ROOT)
    parser.add_argument(
        "--batch-sizes", type=int_list, default=[1, 16, 64, 128, 256, 512]
    )
    parser.add_argument("--context-len", type=int, default=512)
    parser.add_argument("--prior-decode-tokens", type=int, default=1)
    parser.add_argument("--phases", type=phase_list, default=list(PHASES))
    parser.add_argument("--layer-index", type=int, default=0)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--max-num-batched-tokens", type=int, default=16384)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.5)
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--gpus", type=gpu_list)
    parser.add_argument("--heartbeat-seconds", type=float, default=15.0)
    parser.add_argument("--include", default="")
    parser.add_argument("--exclude", default="")
    parser.add_argument("--continue-existing", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def modules_for_config(model_config: dict[str, Any]) -> tuple[str, ...]:
    if int(model_config.get("num_experts") or 0) > 0:
        return ("attention", "router", "moe")
    return ("attention", "mlp")


def read_validation(
    path: Path,
    batch_size: int,
    context_len: int,
    sequence_length: int,
    phase: str,
    module: str,
    layer_index: int,
) -> dict[str, Any]:
    if not path.is_file():
        raise RuntimeError(f"Missing strict workload JSON: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    common_valid = (
        payload.get("status") == "completed"
        and payload.get("design") == "strict_phase_modules_v1"
        and payload.get("target_validation_passed") is True
        and payload.get("phase") == phase
        and payload.get("module") == module
        and int(payload.get("layer_index", -1)) == layer_index
    )
    if phase == "prefill":
        validation = payload.get("prefill_validation") or {}
        valid = (
            common_valid
            and validation.get("passed") is True
            and int(validation.get("expected_prompt_tokens", -1))
            == batch_size * context_len
            and int(validation.get("total_actual_tokens", -1))
            == batch_size * context_len
            and int(validation.get("total_query_tokens", -1))
            == batch_size * context_len
            and int(validation.get("position_count", -1))
            == batch_size * context_len
            and int(validation.get("position_min", -1)) == 0
            and int(validation.get("position_max", -1)) == context_len - 1
            and int(validation.get("positions_with_wrong_multiplicity", -1)) == 0
            and int(payload.get("module_range_count", -1))
            == int(validation.get("forward_count", -2))
        )
    else:
        target = payload.get("target_forward") or {}
        target_position = sequence_length - 1
        valid = (
            common_valid
            and int(target.get("input_token_count", -1)) == batch_size
            and int(target.get("actual_batch_size", -1)) == batch_size
            and int(target.get("num_actual_tokens", -1)) == batch_size
            and int(target.get("max_query_len", -1)) == 1
            and int(target.get("max_seq_len", -1)) == sequence_length
            and len(target.get("query_lens", [])) == batch_size
            and all(int(value) == 1 for value in target.get("query_lens", []))
            and len(target.get("sequence_lengths", [])) == batch_size
            and all(
                int(value) == sequence_length
                for value in target.get("sequence_lengths", [])
            )
            and len(target.get("positions", [])) == batch_size
            and all(
                int(value) == target_position for value in target.get("positions", [])
            )
            and int(payload.get("module_range_count", -1)) == 1
        )
    if not valid:
        raise RuntimeError(f"Strict target validation failed: {path}")
    return payload


def estimated_module_flops(
    model_config: dict[str, Any],
    batch_size: int,
    context_len: int,
    sequence_length: int,
    phase: str,
    module: str,
) -> dict[str, float]:
    """Return deterministic matmul FLOPs for one decoder layer.

    These are algorithmic FLOPs, not a replacement for NCU hardware counters.
    They make the expected BS scaling explicit and allow arithmetic-intensity
    comparisons against NCU's measured DRAM traffic.
    """
    hidden = int(model_config["hidden_size"])
    intermediate = int(model_config["intermediate_size"])
    attention_heads = int(model_config["num_attention_heads"])
    kv_heads = int(model_config.get("num_key_value_heads", attention_heads))
    head_dim = int(model_config.get("head_dim", hidden // attention_heads))
    kv_width = kv_heads * head_dim

    query_tokens = batch_size if phase == "decode" else batch_size * context_len
    if module == "attention":
        qkv_projection = (
            2.0 * query_tokens * hidden * (hidden + 2 * kv_width)
        )
        if phase == "decode":
            visible_pairs = batch_size * sequence_length
        else:
            visible_pairs = batch_size * context_len * (context_len + 1) / 2
        attention_qk_pv = 4.0 * attention_heads * head_dim * visible_pairs
        output_projection = 2.0 * query_tokens * hidden * hidden
        return {
            "estimated_qkv_projection_flops": qkv_projection,
            "estimated_attention_qk_pv_flops": attention_qk_pv,
            "estimated_output_projection_flops": output_projection,
            "estimated_matmul_flops": (
                qkv_projection + attention_qk_pv + output_projection
            ),
        }

    if module == "router":
        num_experts = int(model_config.get("num_experts", 0))
        router_matmul = 2.0 * query_tokens * hidden * num_experts
        return {
            "estimated_qkv_projection_flops": 0.0,
            "estimated_attention_qk_pv_flops": 0.0,
            "estimated_output_projection_flops": 0.0,
            "estimated_matmul_flops": router_matmul,
        }
    if module == "moe":
        moe_intermediate = int(model_config.get("moe_intermediate_size", intermediate))
        experts_per_token = int(model_config.get("num_experts_per_tok", 1))
        moe_matmuls = 6.0 * query_tokens * hidden * moe_intermediate * experts_per_token
        return {
            "estimated_qkv_projection_flops": 0.0,
            "estimated_attention_qk_pv_flops": 0.0,
            "estimated_output_projection_flops": 0.0,
            "estimated_matmul_flops": moe_matmuls,
        }

    mlp_matmuls = 6.0 * query_tokens * hidden * intermediate
    return {
        "estimated_qkv_projection_flops": 0.0,
        "estimated_attention_qk_pv_flops": 0.0,
        "estimated_output_projection_flops": 0.0,
        "estimated_matmul_flops": mlp_matmuls,
    }


def phase_comparison_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Pivot four validated phase/module rows into one comparison row per BS."""
    grouped: dict[int, dict[tuple[str, str], dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(int(row["batch_size"]), {})[
            (str(row["phase"]), str(row["module"]))
        ] = row

    metrics = (
        "kernel_count",
        "profiled_forward_count",
        "query_token_count",
        "duration_ms",
        "dram_total_bytes",
        "l2_bytes",
        "tensor_instructions",
        "estimated_matmul_flops",
        "estimated_achieved_tflops",
        "estimated_arithmetic_intensity_flop_per_dram_byte",
        "effective_dram_gb_s",
        "effective_l2_gb_s",
        "dram_throughput_pct_duration_weighted",
        "sm_throughput_pct_duration_weighted",
        "tensor_active_pct_duration_weighted",
    )
    all_modules = tuple(sorted({str(row["module"]) for row in rows}))
    expected = {(phase, module) for phase in PHASES for module in all_modules}
    output: list[dict[str, Any]] = []
    for batch_size, targets in sorted(grouped.items()):
        if set(targets) != expected:
            continue
        reference = targets[("prefill", "attention")]
        wide: dict[str, Any] = {
            "model": reference["model"],
            "gpu": reference["gpu"],
            "batch_size": batch_size,
            "context_len": reference["context_len"],
            "decode_target_sequence_length": targets[("decode", "attention")][
                "attention_sequence_length"
            ],
            "representative_layer": reference["representative_layer"],
            "target_validation_passed": all(
                bool(row["target_validation_passed"]) for row in targets.values()
            ),
        }
        for phase in PHASES:
            for module in all_modules:
                row = targets[(phase, module)]
                prefix = f"{phase}_{module}"
                for metric in metrics:
                    wide[f"{prefix}_{metric}"] = row[metric]
                tokens = float(row["query_token_count"])
                wide[f"{prefix}_duration_ms_per_query_token"] = (
                    float(row["duration_ms"]) / tokens if tokens else 0.0
                )
                wide[f"{prefix}_dram_bytes_per_query_token"] = (
                    float(row["dram_total_bytes"]) / tokens if tokens else 0.0
                )
        for module in all_modules:
            prefill = targets[("prefill", module)]
            decode = targets[("decode", module)]
            decode_ai = float(
                decode["estimated_arithmetic_intensity_flop_per_dram_byte"]
            )
            wide[f"{module}_prefill_vs_decode_arithmetic_intensity_ratio"] = (
                float(prefill["estimated_arithmetic_intensity_flop_per_dram_byte"])
                / decode_ai
                if decode_ai
                else 0.0
            )
        output.append(wide)
    return output


def worker(
    args: argparse.Namespace,
    model: Path,
    result: Path,
    batch_size: int,
    gpu: int,
    model_config: dict[str, Any],
    num_layers: int,
    target_modules: tuple[str, ...],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int]:
    summaries: list[dict[str, Any]] = []
    details: list[dict[str, Any]] = []
    failures = 0
    effective_max_num_batched_tokens = min(
        args.max_num_batched_tokens, batch_size * args.max_model_len
    )
    env = os.environ.copy()
    env.update({
        "CUDA_VISIBLE_DEVICES": str(gpu),
        "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
        "PYTHONUNBUFFERED": "1",
    })
    for phase in args.phases:
        target_sequence_length = (
            args.context_len + args.prior_decode_tokens
            if phase == "decode"
            else args.context_len
        )
        for module in target_modules:
            target_name = f"bs{batch_size}_{phase}_{module}"
            label = f"GPU {gpu} | BS {batch_size} | {phase} | {module}"
            prefix = result / "ncu_strict_phase" / target_name
            report = prefix.with_suffix(".ncu-rep")
            raw_csv = result / "ncu_strict_phase_csv" / f"{target_name}_raw.csv"
            json_path = result / "raw_strict_phase" / f"{target_name}.json"
            can_continue = False
            if args.continue_existing and report.is_file() and json_path.is_file():
                try:
                    read_validation(
                        json_path,
                        batch_size,
                        args.context_len,
                        target_sequence_length,
                        phase,
                        module,
                        args.layer_index,
                    )
                    can_continue = True
                except Exception:
                    can_continue = False
            if not can_continue:
                nvtx_range = (
                    f"ncu_strict_prefill_{module}/"
                    if phase == "prefill"
                    else f"ncu_strict_{module}/"
                )
                command = [
                    str(NCU),
                    "--target-processes", "all",
                    "--profile-from-start", "off",
                    "--nvtx", "--nvtx-include", nvtx_range,
                    "--replay-mode", "kernel",
                    "--metrics", METRICS,
                    "--force-overwrite",
                    "-o", str(prefix),
                    sys.executable, str(WORKLOAD),
                    "--model", str(model),
                    "--batch-size", str(batch_size),
                    "--context-len", str(args.context_len),
                    "--prior-decode-tokens", str(args.prior_decode_tokens),
                    "--phase", phase,
                    "--module", module,
                    "--max-model-len", str(args.max_model_len),
                    "--max-num-batched-tokens",
                    str(effective_max_num_batched_tokens),
                    "--layer-index", str(args.layer_index),
                    "--gpu-memory-utilization", str(args.gpu_memory_utilization),
                    "--dtype", args.dtype,
                    "--json-out", str(json_path),
                ]
                status = run_logged(
                    command,
                    result / "logs_strict_phase" / f"{target_name}_ncu.log",
                    env,
                    label,
                    args.heartbeat_seconds,
                    args.dry_run,
                )
                if status:
                    failures += 1
                    continue
            if args.dry_run:
                continue

            validation = read_validation(
                json_path,
                batch_size,
                args.context_len,
                target_sequence_length,
                phase,
                module,
                args.layer_index,
            )
            raw_rows = import_raw(report, raw_csv)
            summary, detail = aggregate(
                raw_rows,
                model.name,
                gpu,
                batch_size,
                args.context_len,
                args.prior_decode_tokens,
                module,
                args.layer_index,
                num_layers,
            )
            snapshots = validation.get("target_forwards") or [
                validation["target_forward"]
            ]
            query_lens = [value for item in snapshots for value in item["query_lens"]]
            sequence_lens = [
                value for item in snapshots for value in item["sequence_lengths"]
            ]
            positions = [value for item in snapshots for value in item["positions"]]
            actual_batch_sizes = [int(item["actual_batch_size"]) for item in snapshots]
            actual_num_tokens = sum(int(item["num_actual_tokens"]) for item in snapshots)
            flop_fields = estimated_module_flops(
                model_config,
                batch_size,
                args.context_len,
                target_sequence_length,
                phase,
                module,
            )
            estimated_flops = flop_fields["estimated_matmul_flops"]
            duration_ns = float(summary["duration_ns"])
            dram_bytes = float(summary["dram_total_bytes"])
            validation_fields = {
                "phase": phase,
                "phase_scope": validation["phase_scope"],
                "profiled_output_token_index": (
                    args.prior_decode_tokens + 1 if phase == "decode" else 1
                ),
                "phase_prior_decode_tokens": (
                    args.prior_decode_tokens if phase == "decode" else 0
                ),
                "kv_length_before_target_step": (
                    target_sequence_length if phase == "decode" else 0
                ),
                "test_design": validation["design"],
                "target_validation_passed": True,
                "configured_max_num_batched_tokens": args.max_num_batched_tokens,
                "effective_max_num_batched_tokens": effective_max_num_batched_tokens,
                "profiled_forward_count": len(snapshots),
                "actual_batch_size": batch_size,
                "actual_batch_size_min_per_forward": min(actual_batch_sizes),
                "actual_batch_size_max_per_forward": max(actual_batch_sizes),
                "actual_num_tokens": actual_num_tokens,
                "actual_query_len_min": min(query_lens),
                "actual_query_len_max": max(query_lens),
                "actual_sequence_len_min": min(sequence_lens),
                "actual_sequence_len_max": max(sequence_lens),
                "actual_position_min": min(positions),
                "actual_position_max": max(positions),
                "cached_prefix_length": (
                    target_sequence_length - 1 if phase == "decode" else 0
                ),
                "attention_sequence_length": target_sequence_length,
                "query_token_count": (
                    batch_size if phase == "decode" else batch_size * args.context_len
                ),
                "unique_prefixes": validation["unique_prefixes"],
                "enable_prefix_caching_for_state_construction": validation[
                    "enable_prefix_caching"
                ],
                **flop_fields,
                "estimated_achieved_tflops": (
                    estimated_flops / duration_ns / 1e3 if duration_ns else 0.0
                ),
                "estimated_arithmetic_intensity_flop_per_dram_byte": (
                    estimated_flops / dram_bytes if dram_bytes else 0.0
                ),
            }
            summary.update(validation_fields)
            for row in detail:
                row.update(validation_fields)
            summaries.append(summary)
            details.extend(detail)
            print(
                f"[{label}] validated forwards={len(snapshots)} "
                f"tokens={actual_num_tokens} kernels={summary['kernel_count']} "
                f"duration={summary['duration_ms']:.3f} ms "
                f"DRAM={summary['dram_total_bytes']/1e9:.3f} GB",
                flush=True,
            )
    return summaries, details, failures


def main() -> int:
    args = parse_args()
    models = discover_models(args.model_root, args.include, args.exclude)
    if not models:
        raise SystemExit("没有发现完整模型")
    model = resolve_model(args.model_dir, models)
    if model is None:
        return 0
    result = args.output_dir / f"single_model_{safe_name(model)}_module_test"
    model_config = json.loads((model / "config.json").read_text(encoding="utf-8"))
    target_modules = modules_for_config(model_config)
    num_layers = int(model_config.get("num_hidden_layers", 1))
    for name in (
        "ncu_strict_phase",
        "ncu_strict_phase_csv",
        "raw_strict_phase",
        "logs_strict_phase",
    ):
        (result / name).mkdir(parents=True, exist_ok=True)

    if args.gpus:
        if len(args.gpus) < len(args.batch_sizes):
            raise SystemExit("指定 GPU 数少于 BS 分片数")
        gpu_rows = [{"gpu": gpu} for gpu in args.gpus]
    else:
        gpu_rows = scan_gpus(len(args.batch_sizes), args.dry_run)
    assignments = list(zip(args.batch_sizes, [row["gpu"] for row in gpu_rows]))
    print(f"严格 NCU phases={args.phases}，GPU 与 BS 分配：", assignments)

    manifest = {
        "created_at": datetime.now().astimezone().isoformat(),
        "design": "strict_phase_modules_v1",
        "model": str(model),
        "phases": args.phases,
        "context_len": args.context_len,
        "prior_decode_tokens": args.prior_decode_tokens,
        "target_prefix_length": args.context_len + args.prior_decode_tokens - 1,
        "target_sequence_length": args.context_len + args.prior_decode_tokens,
        "profiled_output_token_index": args.prior_decode_tokens + 1,
        "batch_sizes": args.batch_sizes,
        "assignments": [
            {
                "batch_size": batch,
                "gpu": gpu,
                "effective_max_num_batched_tokens": min(
                    args.max_num_batched_tokens, batch * args.max_model_len
                ),
            }
            for batch, gpu in assignments
        ],
        "modules": list(target_modules),
        "moe_kernel_role_note": (
            "For MoE, strict NCU profiles attention/router/fused-MoE NVTX ranges. "
            "dispatch/combine are fused-kernel substeps and are exposed through "
            "ncu_strict_phase_kernels.csv moe_kernel_role heuristics."
        ),
        "metrics": METRICS.split(","),
        "representative_layer": args.layer_index,
        "model_num_layers": num_layers,
        "max_num_batched_tokens": args.max_num_batched_tokens,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "validation_contract": {
            "prefill": {
                "scope": "all chunks of one complete cold prompt batch",
                "total_actual_tokens": f"must equal BS * {args.context_len}",
                "total_query_tokens": f"must equal BS * {args.context_len}",
                "positions": (
                    f"every position 0..{args.context_len - 1} must occur BS times"
                ),
                "module_ranges": "one selected-layer range per prefill forward",
            },
            "decode": {
                "input_token_count": "must equal requested batch size",
                "actual_batch_size": "must equal requested batch size",
                "num_actual_tokens": "must equal requested batch size",
                "query_lens": "all exactly 1",
                "sequence_lengths": (
                    f"all exactly {args.context_len + args.prior_decode_tokens}"
                ),
                "positions": (
                    f"all exactly {args.context_len + args.prior_decode_tokens - 1}"
                ),
                "module_ranges": "exactly one selected-layer range",
            },
        },
        "state_construction": {
            "shared": (
                "Fresh eager engine, unique per-request prompts, prefix caching enabled, "
                "same scheduler limits and NCU metrics for both phases."
            ),
            "prefill": (
                "Profile the complete cold prompt ingestion, including every chunk, "
                "and validate exact token-position coverage."
            ),
            "decode": (
                "Generate unique histories, prime each replay prefix, then profile only "
                "one exact metadata-matched synchronized decode."
            ),
        },
        "compute_and_memory_interpretation": (
            "NCU provides measured kernel time, DRAM/L2 traffic, SM/tensor-pipe "
            "utilization and tensor instructions. The CSV also reports deterministic "
            "per-layer matmul FLOPs from model dimensions, plus estimated achieved "
            "TFLOP/s and FLOP/DRAM-byte arithmetic intensity."
        ),
        "old_result_status": (
            "ncu_decode_step_summary.csv and ncu_decode_step_kernels.csv are legacy "
            "invalid-for-BS-trends results and are not overwritten."
        ),
    }
    if not args.dry_run:
        (result / "ncu_strict_phase_manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    summaries: list[dict[str, Any]] = []
    details: list[dict[str, Any]] = []
    failures = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(assignments)) as pool:
        futures = [
            pool.submit(
                worker,
                args,
                model,
                result,
                batch,
                gpu,
                model_config,
                num_layers,
                target_modules,
            )
            for batch, gpu in assignments
        ]
        for future in concurrent.futures.as_completed(futures):
            try:
                summary, detail, failed = future.result()
                summaries.extend(summary)
                details.extend(detail)
                failures += failed
            except Exception as error:
                failures += 1
                print(f"strict worker异常：{error}", file=sys.stderr, flush=True)

    if not args.dry_run:
        phase_order = {phase: index for index, phase in enumerate(PHASES)}
        summaries.sort(
            key=lambda row: (
                row["batch_size"], phase_order[row["phase"]], row["module"]
            )
        )
        details.sort(
            key=lambda row: (
                row["batch_size"],
                phase_order[row["phase"]],
                row["module"],
                str(row["kernel_id"]),
            )
        )
        write_csv(result / "ncu_strict_phase_summary.csv", summaries)
        write_csv(result / "ncu_strict_phase_kernels.csv", details)
        write_csv(
            result / "ncu_strict_phase_comparison.csv",
            phase_comparison_rows(summaries),
        )
    expected_targets = len(args.batch_sizes) * len(args.phases) * len(target_modules)
    print(
        f"严格验证完成目标：{len(summaries)}/{expected_targets}；"
        f"失败目标/worker：{failures}"
    )
    return int(failures > 0)


if __name__ == "__main__":
    raise SystemExit(main())
