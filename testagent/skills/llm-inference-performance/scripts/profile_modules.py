#!/usr/bin/env python3
"""Interactive NSYS module profiler for Attention, MLP and LM Head."""

from __future__ import annotations

import argparse
import bisect
import concurrent.futures
import csv
import json
import os
import re
import sqlite3
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from profile_host_gpu import (
    CONSOLE_LOCK, DEFAULT_MODEL_ROOT, DEFAULT_RESULTS_ROOT, discover_models,
    gpu_list, int_list, interval_union_ns, nsys_path, run_logged, safe_name,
    scan_gpus, resolve_model,
)


WORKLOAD = Path(__file__).resolve().with_name("module_profile_workload.py")
MODULE_TYPES = (
    "attention",
    "mlp",
    "lm_head",
    "router",
    "moe",
    "shared_mlp",
    "dispatch",
    "combine",
)
SCENARIO_RE = re.compile(r"^profile_module_bs(?P<bs>\d+)_in(?P<input>\d+)_out(?P<output>\d+)_iter(?P<iter>\d+)$")
MODULE_RE = re.compile(
    r"^module_(?P<module>attention|mlp|lm_head|router|moe|shared_mlp|dispatch|combine)_"
    r"(?P<phase>prefill|decode)_call(?P<call>\d+)_tokens(?P<tokens>\d+)"
)
PHASE_RE = re.compile(
    r"^module_phase_(?P<phase>prefill|decode)_call(?P<call>\d+)_"
    r"tokens(?P<tokens>\d+)(?:_lm_head)?$"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="交互选择模型并测量 Prefill/Decode 的 Attention/MLP/LM Head 模块开销"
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
    parser.add_argument("--gpus", type=gpu_list)
    parser.add_argument("--heartbeat-seconds", type=float, default=15.0)
    parser.add_argument("--continue-existing", action="store_true")
    parser.add_argument("--include", default="")
    parser.add_argument("--exclude", default="")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--reparse-only", action="store_true", help="只串行解析已有 SQLite，不启动 GPU")
    return parser.parse_args()


def nvtx_ranges(db: sqlite3.Connection) -> list[tuple[str, int, int]]:
    tables = {r[0] for r in db.execute("select name from sqlite_master where type='table'")}
    cols = {r[1] for r in db.execute("pragma table_info(NVTX_EVENTS)")}
    join = "left join StringIds s on n.textId=s.id" if "StringIds" in tables and "textId" in cols else ""
    text = "n.text" if "text" in cols else "NULL"
    sid = "s.value" if join else "NULL"
    tid = "cast(n.textId as text)" if "textId" in cols else "NULL"
    query = f"select coalesce({text},{sid},{tid}),n.start,n.end from NVTX_EVENTS n {join} where n.end is not null"
    return [(str(n), int(s), int(e)) for n, s, e in db.execute(query) if n]


def projected_gpu_union_for_ranges(
    db: sqlite3.Connection, ranges: list[tuple[int, int]]
) -> tuple[int, int]:
    """Project many NVTX ranges to GPU activity with batched SQL joins."""
    if not ranges:
        return 0, 0
    tables = {r[0] for r in db.execute("select name from sqlite_master where type='table'")}
    db.execute("create temp table if not exists module_target_ranges(start integer, end integer)")
    db.execute("delete from module_target_ranges")
    db.executemany("insert into module_target_ranges values (?,?)", ranges)
    db.execute("create index if not exists module_target_ranges_start on module_target_ranges(start,end)")
    api_tables = [name for name in ("CUPTI_ACTIVITY_KIND_RUNTIME", "CUPTI_ACTIVITY_KIND_DRIVER") if name in tables]
    if not api_tables:
        return 0, 0
    db.execute("create temp table if not exists module_correlations(id integer primary key)")
    db.execute("delete from module_correlations")
    for table in api_tables:
        db.execute(
            f"insert or ignore into module_correlations "
            f"select a.correlationId from {table} a join module_target_ranges t "
            f"on a.start>=t.start and a.start<t.end where a.correlationId is not null"
        )
    activity_tables = [name for name in (
        "CUPTI_ACTIVITY_KIND_KERNEL", "CUPTI_ACTIVITY_KIND_MEMCPY",
        "CUPTI_ACTIVITY_KIND_MEMSET") if name in tables]
    selects = " union all ".join(
        f"select g.start as start,g.end as end from {table} g join module_correlations c on g.correlationId=c.id where g.end>g.start"
        for table in activity_tables
    )
    if not selects:
        return 0, 0
    query = f"with activities as ({selects}) select start,end from activities order by start,end"
    total = count = 0
    current_start: int | None = None
    current_end = 0
    for start, end in db.execute(query):
        start, end = int(start), int(end)
        count += 1
        if current_start is None:
            current_start, current_end = start, end
        elif start <= current_end:
            current_end = max(current_end, end)
        else:
            total += current_end - current_start
            current_start, current_end = start, end
    if current_start is not None:
        total += current_end - current_start
    return total, count


def estimates(config: dict[str, Any], bs: int, input_len: int, output_len: int) -> dict[tuple[str, str], tuple[float, float]]:
    """Transformer algorithmic FLOPs and logical minimum bytes.

    Dense models emit Attention/MLP estimates.  MoE models additionally emit
    router/fused-MoE/shared-expert estimates.  Dispatch/combine are custom-op
    sub-steps and are estimated from NCU kernel heuristics, not Python ranges.
    """
    hidden = config.get("hidden_size")
    layers = config.get("num_hidden_layers")
    heads = config.get("num_attention_heads")
    kv_heads = config.get("num_key_value_heads", heads)
    intermediate = config.get("intermediate_size")
    if not all(isinstance(x, int) and x > 0 for x in (hidden, layers, heads, kv_heads, intermediate)):
        return {}
    head_dim = config.get("head_dim", hidden // heads)
    kv_dim = kv_heads * head_dim
    dtype_bytes = 2
    result: dict[tuple[str, str], tuple[float, float]] = {}
    for phase in ("prefill", "decode"):
        # The prefill forward produces the first output token. Therefore a
        # max_tokens=N generation has N-1 transformer decode forwards.
        decode_steps = max(output_len - 1, 0)
        tokens = bs * input_len if phase == "prefill" else bs * decode_steps
        projection = 2 * tokens * (hidden * (hidden + 2 * kv_dim) + hidden * hidden) * layers
        if phase == "prefill":
            core = 2 * bs * heads * head_dim * input_len * (input_len + 1) * layers
        else:
            visible_sum = decode_steps * input_len + decode_steps * (decode_steps + 1) / 2
            core = 4 * bs * heads * head_dim * visible_sum * layers
        attn_flops = projection + core
        mlp_flops = 6 * tokens * hidden * intermediate * layers
        # Logical lower-bound bytes: weights once per model call plus main tensor I/O.
        attn_weights = layers * (hidden * (hidden + 2 * kv_dim) + hidden * hidden) * dtype_bytes
        mlp_weights = layers * (3 * hidden * intermediate) * dtype_bytes
        attn_activations = tokens * (4 * hidden + 2 * kv_dim) * dtype_bytes * layers
        mlp_activations = tokens * (2 * hidden + 3 * intermediate) * dtype_bytes * layers
        if phase == "decode":
            attn_activations += 2 * bs * kv_dim * visible_sum * dtype_bytes * layers
        else:
            attn_activations += 2 * bs * kv_dim * input_len * dtype_bytes * layers
        result[(phase, "attention")] = (float(attn_flops), float(attn_weights + attn_activations))
        result[(phase, "mlp")] = (float(mlp_flops), float(mlp_weights + mlp_activations))
        logits_tokens = bs if phase == "prefill" else bs * decode_steps
        logits_calls = 1 if phase == "prefill" else decode_steps
        vocab_size = int(config.get("vocab_size") or 0)
        if vocab_size > 0:
            lm_head_flops = 2 * logits_tokens * hidden * vocab_size
            lm_head_weights = (
                logits_calls * hidden * vocab_size * dtype_bytes
            )
            lm_head_activations = (
                logits_tokens * (hidden + vocab_size) * dtype_bytes
            )
            result[(phase, "lm_head")] = (
                float(lm_head_flops),
                float(lm_head_weights + lm_head_activations),
            )

        num_experts = int(config.get("num_experts") or 0)
        experts_per_token = int(config.get("num_experts_per_tok") or 0)
        moe_intermediate = int(config.get("moe_intermediate_size") or 0)
        shared_intermediate = int(config.get("shared_expert_intermediate_size") or 0)
        if num_experts > 0 and experts_per_token > 0 and moe_intermediate > 0:
            router_flops = 2 * tokens * hidden * num_experts * layers
            router_weights = layers * hidden * num_experts * dtype_bytes
            router_activations = tokens * (hidden + num_experts) * dtype_bytes * layers
            result[(phase, "router")] = (
                float(router_flops),
                float(router_weights + router_activations),
            )
            moe_flops = 6 * tokens * hidden * moe_intermediate * experts_per_token * layers
            moe_weights = layers * experts_per_token * 3 * hidden * moe_intermediate * dtype_bytes
            moe_activations = tokens * experts_per_token * (2 * hidden + 3 * moe_intermediate) * dtype_bytes * layers
            result[(phase, "moe")] = (
                float(moe_flops),
                float(moe_weights + moe_activations),
            )
            if shared_intermediate > 0:
                shared_flops = 6 * tokens * hidden * shared_intermediate * layers
                shared_weights = layers * 3 * hidden * shared_intermediate * dtype_bytes
                shared_activations = tokens * (2 * hidden + 3 * shared_intermediate) * dtype_bytes * layers
                result[(phase, "shared_mlp")] = (
                    float(shared_flops),
                    float(shared_weights + shared_activations),
                )
    return result


def expected_modules_for_config(config: dict[str, Any]) -> tuple[str, ...]:
    if int(config.get("num_experts") or 0) > 0:
        modules = ["attention", "router", "moe"]
        if int(config.get("shared_expert_intermediate_size") or 0) > 0:
            modules.append("shared_mlp")
        modules.append("lm_head")
        return tuple(modules)
    return ("attention", "mlp", "lm_head")


def parse_report(sqlite_path: Path, config: dict[str, Any], model: str, gpu: int) -> list[dict[str, Any]]:
    db = sqlite3.connect(sqlite_path)
    ranges = nvtx_ranges(db)
    scenarios = [(SCENARIO_RE.match(n), s, e) for n, s, e in ranges if SCENARIO_RE.match(n)]
    scenarios.sort(key=lambda item: item[1])
    scenario_starts = [item[1] for item in scenarios]
    instrumented = [(n, s, e) for n, s, e in ranges if MODULE_RE.match(n) or PHASE_RE.match(n)]
    interval_index: dict[tuple[int, str, str], tuple[list[int], list[tuple[int, int]]]] = {}
    call_counts: dict[tuple[int, str, str], int] = {}
    for scenario_index, (_, scenario_start, scenario_end) in enumerate(scenarios):
        for phase in ("prefill", "decode"):
            selected_phase = sorted(
                (s, e) for n, s, e in instrumented
                if s >= scenario_start and e <= scenario_end
                and (m := PHASE_RE.match(n)) and m.group("phase") == phase
            )
            interval_index[(scenario_index, phase, "phase")] = ([x[0] for x in selected_phase], selected_phase)
            call_counts[(scenario_index, phase, "phase")] = sum(
                1
                for n, s, e in instrumented
                if s >= scenario_start
                and e <= scenario_end
                and not n.endswith("_lm_head")
                and (m := PHASE_RE.match(n))
                and m.group("phase") == phase
            )
            for module in MODULE_TYPES:
                selected = sorted(
                    (s, e) for n, s, e in instrumented
                    if s >= scenario_start and e <= scenario_end
                    and (m := MODULE_RE.match(n)) and m.group("phase") == phase and m.group("module") == module
                )
                interval_index[(scenario_index, phase, module)] = ([x[0] for x in selected], selected)
                call_counts[(scenario_index, phase, module)] = len(selected)

    def contains(index: tuple[list[int], list[tuple[int, int]]], timestamp: int) -> bool:
        starts, values = index
        position = bisect.bisect_right(starts, timestamp) - 1
        return position >= 0 and timestamp < values[position][1]

    correlations: dict[int, tuple[int, str, str | None]] = {}
    tables = {r[0] for r in db.execute("select name from sqlite_master where type='table'")}
    for api_table in ("CUPTI_ACTIVITY_KIND_RUNTIME", "CUPTI_ACTIVITY_KIND_DRIVER"):
        if api_table not in tables:
            continue
        for timestamp, correlation in db.execute(
            f"select start,correlationId from {api_table} where correlationId is not null"
        ):
            timestamp = int(timestamp)
            scenario_index = bisect.bisect_right(scenario_starts, timestamp) - 1
            if scenario_index < 0 or timestamp >= scenarios[scenario_index][2]:
                continue
            assigned = False
            for phase in ("prefill", "decode"):
                if not contains(interval_index[(scenario_index, phase, "phase")], timestamp):
                    continue
                module_name: str | None = None
                for module in MODULE_TYPES:
                    if contains(interval_index[(scenario_index, phase, module)], timestamp):
                        module_name = module
                        break
                correlations[int(correlation)] = (scenario_index, phase, module_name)
                assigned = True
                break
            if assigned:
                continue

    phase_ns: dict[tuple[int, str], int] = {}
    phase_count: dict[tuple[int, str], int] = {}
    module_ns: dict[tuple[int, str, str], int] = {}
    module_count: dict[tuple[int, str, str], int] = {}
    for activity_table in ("CUPTI_ACTIVITY_KIND_KERNEL", "CUPTI_ACTIVITY_KIND_MEMCPY", "CUPTI_ACTIVITY_KIND_MEMSET"):
        if activity_table not in tables:
            continue
        for start, end, correlation in db.execute(
            f"select start,end,correlationId from {activity_table} where correlationId is not null and end>start"
        ):
            target = correlations.get(int(correlation))
            if target is None:
                continue
            scenario_index, phase, module = target
            duration = int(end) - int(start)
            phase_key = (scenario_index, phase)
            phase_ns[phase_key] = phase_ns.get(phase_key, 0) + duration
            phase_count[phase_key] = phase_count.get(phase_key, 0) + 1
            if module:
                module_key = (scenario_index, phase, module)
                module_ns[module_key] = module_ns.get(module_key, 0) + duration
                module_count[module_key] = module_count.get(module_key, 0) + 1

    output: list[dict[str, Any]] = []
    for scenario_index, (match, scenario_start, scenario_end) in enumerate(scenarios):
        assert match
        bs, inp, out, iteration = map(int, (match.group("bs"), match.group("input"), match.group("output"), match.group("iter")))
        estimate = estimates(config, bs, inp, out)
        for phase in ("prefill", "decode"):
            current_phase_ns = phase_ns.get((scenario_index, phase), 0)
            phase_activity_count = phase_count.get((scenario_index, phase), 0)
            modules = [
                module for module in MODULE_TYPES
                if call_counts.get((scenario_index, phase, module), 0) > 0
            ]
            if not modules:
                modules = list(expected_modules_for_config(config))
            for module in modules:
                current_module_ns = module_ns.get((scenario_index, phase, module), 0)
                module_activity_count = module_count.get((scenario_index, phase, module), 0)
                flops, logical_bytes = estimate.get((phase, module), (float("nan"), float("nan")))
                output.append({
                    "model": model, "gpu": gpu, "batch_size": bs, "input_len": inp,
                    "output_len": out, "profile_iter": iteration, "phase": phase,
                    "module": module, "phase_call_count": call_counts[(scenario_index, phase, "phase")],
                    "module_call_count": call_counts[(scenario_index, phase, module)], "phase_gpu_ms": current_phase_ns / 1e6,
                    "module_gpu_ms": current_module_ns / 1e6,
                    "phase_gpu_activity_count": phase_activity_count,
                    "module_gpu_activity_count": module_activity_count,
                    "module_pct_of_phase_gpu": current_module_ns / current_phase_ns * 100 if current_phase_ns else 0.0,
                    "estimated_flops": flops, "estimated_logical_bytes": logical_bytes,
                    "estimated_arithmetic_intensity_flop_per_byte": flops / logical_bytes if logical_bytes else float("nan"),
                    "gpu_time_source": "NSYS correlated kernel/memcpy/memset duration sum (eager single-GPU path)",
                    "cost_source": (
                        "algorithmic dense/MoE estimate; dispatch/combine require NCU kernel heuristics; "
                        "not hardware-counter HBM bytes"
                    ),
                })
    db.close()
    return output


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda r: (r["batch_size"], r["input_len"], r["output_len"], r["phase"], r["module"])))


def worker(args: argparse.Namespace, nsys: str, model: Path, result_dir: Path,
           config: dict[str, Any], bs: int, gpu: int) -> tuple[list[dict[str, Any]], int]:
    label = f"GPU {gpu} | BS {bs}"
    prefix = result_dir / "nsys" / f"bs{bs}"
    report, sqlite_path = prefix.with_suffix(".nsys-rep"), prefix.with_suffix(".sqlite")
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
    if not (args.continue_existing and report.exists()):
        command = [nsys, "profile", "--trace-fork-before-exec=true", "-w", "true",
                   "-t", "cuda,nvtx,osrt,cudnn,cublas", "--cuda-graph-trace=node",
                   "-s", "none", "--force-overwrite=true", "-o", str(prefix),
                   sys.executable, str(WORKLOAD), "--model", str(model), "--batch-size", str(bs),
                   "--input-lens", ",".join(map(str, args.input_lens)), "--output-lens", ",".join(map(str, args.output_lens)),
                   "--warmup-iters", str(args.warmup_iters), "--profile-iters", str(args.profile_iters),
                   "--max-model-len", str(args.max_model_len), "--gpu-memory-utilization", str(args.gpu_memory_utilization),
                   "--dtype", args.dtype, "--json-out", str(result_dir / "raw" / f"bs{bs}.json")]
        if run_logged(command, result_dir / "logs" / f"bs{bs}_nsys.log", env, label, args.heartbeat_seconds, args.dry_run):
            return [], 1
    if args.dry_run:
        return [], 0
    export = [nsys, "export", "--type", "sqlite", "--force-overwrite", "true", "-o", str(sqlite_path), str(report)]
    if run_logged(export, result_dir / "logs" / f"bs{bs}_export.log", env, f"{label} export", args.heartbeat_seconds, False):
        return [], 1
    print(f"[{label}] 采集与 SQLite 导出完成；等待串行解析", flush=True)
    return [], 0


def main() -> int:
    args = parse_args()
    models = discover_models(args.model_root, args.include, args.exclude)
    if not models:
        raise SystemExit("没有发现完整模型")
    model = resolve_model(args.model_dir, models)
    if model is None:
        return 0
    config = json.loads((model / "config.json").read_text(encoding="utf-8"))
    result_dir = args.output_dir / f"single_model_{safe_name(model)}_module_test"
    for name in ("nsys", "raw", "logs", "analysis"):
        (result_dir / name).mkdir(parents=True, exist_ok=True)
    if args.reparse_only:
        manifest_path = result_dir / "manifest.json"
        if not manifest_path.is_file():
            raise SystemExit(f"缺少 manifest：{manifest_path}")
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        gpu_by_bs = {int(x["batch_size"]): int(x["gpu"]) for x in previous.get("assignments", [])}
        rows: list[dict[str, Any]] = []
        for bs in args.batch_sizes:
            sqlite_path = result_dir / "nsys" / f"bs{bs}.sqlite"
            if not sqlite_path.is_file():
                raise SystemExit(f"缺少 SQLite：{sqlite_path}")
            print(f"[reparse] BS={bs} 开始：{sqlite_path}", flush=True)
            part = parse_report(sqlite_path, config, model.name, gpu_by_bs.get(bs, -1))
            rows.extend(part)
            print(f"[reparse] BS={bs} 完成：{len(part)} 行", flush=True)
        write_csv(result_dir / "module_summary.csv", rows)
        expected = (
            len(args.batch_sizes)
            * len(args.input_lens)
            * len(args.output_lens)
            * args.profile_iters
            * len(("prefill", "decode"))
            * len(expected_modules_for_config(config))
        )
        print(f"串行重解析完成：{len(rows)}/{expected} 行；{result_dir / 'module_summary.csv'}")
        return int(len(rows) != expected)
    if args.gpus:
        if len(args.gpus) < len(args.batch_sizes):
            raise SystemExit("指定 GPU 数少于 BS 分片数")
        states = [{"gpu": g, "memory_used_mib": -1, "utilization_pct": -1} for g in args.gpus]
    else:
        states = scan_gpus(len(args.batch_sizes), args.dry_run)
    assignments = list(zip(args.batch_sizes, [x["gpu"] for x in states]))
    print("GPU 与 BS 分配：", assignments)
    manifest = {
        "created_at": datetime.now().astimezone().isoformat(), "model": str(model),
        "result_dir": str(result_dir), "tool": "nsys_module_attribution",
        "execution_controls": {"enforce_eager": True, "execution_mode": "eager_module_attribution",
            "enable_prefix_caching": False, "dtype": args.dtype, "max_model_len": args.max_model_len,
            "gpu_memory_utilization": args.gpu_memory_utilization, "warmup_iters": args.warmup_iters,
            "profile_iters": args.profile_iters},
        "matrix": {"batch_sizes": args.batch_sizes, "input_lens": args.input_lens, "output_lens": args.output_lens},
        "assignments": [{"batch_size": b, "gpu": g} for b, g in assignments],
        "measurement_scope": {"time": "NSYS NVTX-to-CUDA correlation projection",
            "compute_and_memory": "algorithmic dense/MoE estimate; actual HBM traffic requires NCU",
            "reason_for_eager": "CUDA Graph replay bypasses Python module boundaries",
            "modules": list(expected_modules_for_config(config)),
            "moe_note": "router and fused MoE are Python/NVTX ranges; dispatch/combine are fused-kernel substeps analyzed from NCU kernel names"},
    }
    (result_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    nsys = nsys_path()
    all_rows: list[dict[str, Any]] = []
    failures = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(assignments)) as pool:
        # Worker only captures/exports. Large SQLite parsing is intentionally
        # serialized below to avoid holding six multi-million-event joins in RAM.
        futures = [pool.submit(worker, args, nsys, model, result_dir, config, bs, gpu) for bs, gpu in assignments]
        for future in concurrent.futures.as_completed(futures):
            try:
                rows, failed = future.result()
                all_rows.extend(rows); failures += failed
            except Exception as error:
                failures += 1
                print(f"worker 异常：{error}", file=sys.stderr, flush=True)
    if not args.dry_run and failures == 0:
        for bs, gpu in assignments:
            sqlite_path = result_dir / "nsys" / f"bs{bs}.sqlite"
            print(f"[serial parse] BS={bs} 开始", flush=True)
            part = parse_report(sqlite_path, config, model.name, gpu)
            all_rows.extend(part)
            print(f"[serial parse] BS={bs} 完成：{len(part)} 行", flush=True)
    if not args.dry_run:
        write_csv(result_dir / "module_summary.csv", all_rows)
    expected = (
        len(args.batch_sizes)
        * len(args.input_lens)
        * len(args.output_lens)
        * args.profile_iters
        * len(("prefill", "decode"))
        * len(expected_modules_for_config(config))
    )
    print(f"结果目录：{result_dir}\n完成汇总行：{len(all_rows)}/{expected}；失败 BS 分片：{failures}")
    return int(failures > 0)


if __name__ == "__main__":
    raise SystemExit(main())
