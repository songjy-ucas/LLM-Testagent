#!/usr/bin/env python3
"""Read-only environment and model checks for TestAgent performance stages."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from testagent_paths import DEFAULT_RESULTS_ROOT


STAGES = {
    "smoke",
    "benchmark",
    "host-gpu",
    "module-nsys",
    "strict-ncu",
    "moe-benchmark",
    "moe-host-gpu",
    "moe-module-nsys",
    "moe-strict-ncu",
}
WEIGHT_PATTERNS = ("*.safetensors", "pytorch_model*.bin", "*.gguf")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Preflight a performance experiment.")
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument(
        "--stages", default="benchmark",
        help=(
            "Comma-separated subset: smoke,benchmark,host-gpu,module-nsys,"
            "strict-ncu and MoE aliases moe-benchmark,moe-host-gpu,"
            "moe-module-nsys,moe-strict-ncu"
        ),
    )
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    parser.add_argument(
        "--gpus",
        help="Comma-separated physical GPU ids required by the plan",
    )
    parser.add_argument("--json-out", type=Path)
    return parser.parse_args()


def executable(candidates: list[str]) -> str | None:
    for candidate in candidates:
        path = Path(candidate)
        if path.is_file():
            return str(path)
        found = shutil.which(candidate)
        if found:
            return found
    return None


def main() -> int:
    args = parse_args()
    requested = [value.strip() for value in args.stages.split(",") if value.strip()]
    invalid = sorted(set(requested) - STAGES)
    if not requested or invalid:
        raise SystemExit(f"invalid stages: {invalid}; allowed={sorted(STAGES)}")

    model = args.model_dir.expanduser().resolve()
    errors: list[str] = []
    warnings: list[str] = []
    checks: dict[str, Any] = {}
    checks["config"] = (model / "config.json").is_file()
    checks["tokenizer"] = any(
        (model / name).is_file()
        for name in ("tokenizer.json", "tokenizer.model", "tokenizer_config.json")
    )
    checks["weights"] = any(any(model.glob(pattern)) for pattern in WEIGHT_PATTERNS)
    for name in ("config", "tokenizer", "weights"):
        if not checks[name]:
            errors.append(f"model {name} check failed: {model}")

    checks["python"] = sys.executable
    checks["vllm_importable"] = importlib.util.find_spec("vllm") is not None
    checks["torch_importable"] = importlib.util.find_spec("torch") is not None
    if not checks["vllm_importable"] or not checks["torch_importable"]:
        errors.append("run preflight with the shared vLLM Python environment")

    requested_gpus = (
        [int(value.strip()) for value in args.gpus.split(",") if value.strip()]
        if args.gpus
        else []
    )
    if len(requested_gpus) != len(set(requested_gpus)) or any(
        value < 0 for value in requested_gpus
    ):
        raise SystemExit("--gpus must contain unique non-negative ids")

    nvidia_smi = executable(["nvidia-smi"])
    checks["nvidia_smi"] = nvidia_smi
    if not nvidia_smi:
        errors.append("nvidia-smi not found")
    else:
        completed = subprocess.run(
            [
                nvidia_smi,
                "--query-gpu=index,name,memory.used,memory.total,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            check=False,
            text=True,
            capture_output=True,
        )
        checks["gpu_query_returncode"] = completed.returncode
        gpu_rows: list[dict[str, Any]] = []
        for line in completed.stdout.strip().splitlines():
            parts = [part.strip() for part in line.split(",")]
            if len(parts) != 5:
                continue
            try:
                gpu_rows.append({
                    "gpu": int(parts[0]),
                    "name": parts[1],
                    "memory_used_mib": int(parts[2]),
                    "memory_total_mib": int(parts[3]),
                    "utilization_pct": int(parts[4]),
                })
            except ValueError:
                continue
        checks["gpus"] = gpu_rows
        if completed.returncode != 0:
            detail = completed.stderr.strip() or completed.stdout.strip()
            errors.append(f"GPU query failed: {detail}")
        elif requested_gpus:
            by_id = {row["gpu"]: row for row in gpu_rows}
            missing = [gpu for gpu in requested_gpus if gpu not in by_id]
            if missing:
                errors.append(f"requested GPU ids do not exist: {missing}")
            busy = [
                by_id[gpu]
                for gpu in requested_gpus
                if gpu in by_id
                and (
                    by_id[gpu]["memory_used_mib"] > 1024
                    or by_id[gpu]["utilization_pct"] > 10
                )
            ]
            if busy:
                checks["requested_gpus_busy_warning"] = busy

    if {"host-gpu", "module-nsys", "moe-host-gpu", "moe-module-nsys"} & set(requested):
        nsys = executable(["/usr/local/cuda-13.0/bin/nsys", "nsys"])
        checks["nsys"] = nsys
        if not nsys:
            errors.append("NSYS is required but was not found")
    if {"strict-ncu", "moe-strict-ncu"} & set(requested):
        ncu = executable([os.environ.get("NCU_BIN", "/usr/local/cuda-12.4/bin/ncu")])
        checks["ncu"] = ncu
        if not ncu:
            errors.append("validated CUDA 12.4 NCU is required but was not found")

    results_root = args.results_root.expanduser().resolve()
    existing = results_root if results_root.exists() else results_root.parent
    while not existing.exists() and existing != existing.parent:
        existing = existing.parent
    disk = shutil.disk_usage(existing)
    checks["results_root"] = str(results_root)
    checks["disk_free_bytes"] = disk.free
    if disk.free < 20 * 1024**3:
        warnings.append("less than 20 GiB free for profiler artifacts")

    payload = {
        "status": "passed" if not errors else "failed",
        "model": str(model),
        "stages": requested,
        "checks": checks,
        "warnings": warnings,
        "errors": errors,
    }
    text = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(text, encoding="utf-8")
    print(text, end="")
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
