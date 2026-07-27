#!/usr/bin/env python3
"""Apply hard validity gates to collected performance results."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


STAGES = ("benchmark", "host-gpu", "module-nsys", "strict-ncu")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate one performance result directory.")
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--result-dir", type=Path, required=True)
    parser.add_argument("--json-out", type=Path)
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def truthy(value: Any) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes"}


def require_file(path: Path, errors: list[str]) -> bool:
    if path.is_file():
        return True
    errors.append(f"missing file: {path}")
    return False


def validate_benchmark(root: Path, errors: list[str], checks: dict[str, Any]) -> None:
    manifest_path = root / "manifest.json"
    summary_path = root / "summary.csv"
    if not require_file(manifest_path, errors) or not require_file(summary_path, errors):
        return
    manifest = read_json(manifest_path)
    settings = manifest.get("settings", {})
    expected = (
        len(settings.get("batch_sizes", []))
        * len(settings.get("input_lens", []))
        * len(settings.get("output_lens", []))
    )
    rows = read_csv(summary_path)
    checks.update({
        "expected_rows": expected,
        "actual_rows": len(rows),
        "execution_mode": settings.get("execution_mode"),
    })
    if len(rows) != expected:
        errors.append(f"benchmark row count {len(rows)} != expected {expected}")
    failed = [row for row in rows if row.get("status") != "passed"]
    if failed:
        errors.append(f"benchmark contains {len(failed)} failed rows")
    shard_paths = sorted((root / "models").glob("*.json"))
    raw_scenarios = 0
    token_mismatches = 0
    incomplete_shards = 0
    for path in shard_paths:
        shard = read_json(path)
        if shard.get("status") != "completed":
            incomplete_shards += 1
        for scenario in shard.get("scenarios", []):
            raw_scenarios += 1
            batch_size = int(scenario.get("batch_size", 0))
            output_len = int(scenario.get("requested_output_len", 0))
            counts = scenario.get("generated_tokens_per_iter", [])
            expected_tokens = batch_size * output_len
            if (
                len(counts) != int(scenario.get("measure_iters", -1))
                or any(int(value) != expected_tokens for value in counts)
            ):
                token_mismatches += 1
    checks.update({
        "shard_count": len(shard_paths),
        "raw_scenarios": raw_scenarios,
        "generated_token_mismatches": token_mismatches,
    })
    if raw_scenarios != expected:
        errors.append(f"raw benchmark scenario count {raw_scenarios} != expected {expected}")
    if incomplete_shards:
        errors.append(f"benchmark contains {incomplete_shards} incomplete shards")
    if token_mismatches:
        errors.append(f"benchmark contains {token_mismatches} generated-token mismatches")


def validate_host_gpu(root: Path, errors: list[str], checks: dict[str, Any]) -> None:
    manifest_path = root / "manifest.json"
    summary_path = root / "host_gpu_summary.csv"
    if not require_file(manifest_path, errors) or not require_file(summary_path, errors):
        return
    manifest = read_json(manifest_path)
    matrix = manifest.get("matrix", {})
    profile_iters = int(manifest.get("execution_controls", {}).get("profile_iters", 1))
    expected = (
        len(matrix.get("batch_sizes", []))
        * len(matrix.get("input_lens", []))
        * len(matrix.get("output_lens", []))
        * profile_iters
    )
    rows = read_csv(summary_path)
    sources = sorted({row.get("activity_source", "") for row in rows})
    checks.update({"expected_rows": expected, "actual_rows": len(rows), "activity_sources": sources})
    if len(rows) != expected:
        errors.append(f"Host/GPU row count {len(rows)} != expected {expected}")
    invalid_sources = [value for value in sources if value != "cuda_graph_and_kernel_union"]
    if invalid_sources:
        errors.append(f"invalid GPU busy source(s): {invalid_sources}")
    for row in rows:
        range_ms = float(row["range_ms"])
        reconstructed = float(row["gpu_busy_ms"]) + float(row["host_framework_overhead_ms"])
        if abs(range_ms - reconstructed) > 1e-3:
            errors.append("Host/GPU closure error exceeds 0.001 ms")
            break


def validate_module(root: Path, errors: list[str], checks: dict[str, Any]) -> None:
    manifest_path = root / "manifest.json"
    summary_path = root / "module_summary.csv"
    if not require_file(manifest_path, errors) or not require_file(summary_path, errors):
        return
    manifest = read_json(manifest_path)
    matrix = manifest.get("matrix", {})
    controls = manifest.get("execution_controls", {})
    expected_modules = (
        manifest.get("measurement_scope", {}).get("modules")
        or ["attention", "mlp"]
    )
    expected = (
        len(matrix.get("batch_sizes", []))
        * len(matrix.get("input_lens", []))
        * len(matrix.get("output_lens", []))
        * int(controls.get("profile_iters", 1))
        * len(("prefill", "decode"))
        * len(expected_modules)
    )
    rows = read_csv(summary_path)
    combinations = {(row.get("phase"), row.get("module")) for row in rows}
    checks.update({
        "expected_rows": expected,
        "actual_rows": len(rows),
        "expected_modules": expected_modules,
        "phase_modules": sorted(combinations),
    })
    if controls.get("enforce_eager") is not True:
        errors.append("module attribution must use eager mode")
    if len(rows) != expected:
        errors.append(f"module row count {len(rows)} != expected {expected}")
    expected_combinations = {
        (phase, module)
        for phase in ("prefill", "decode")
        for module in expected_modules
    }
    if combinations != expected_combinations:
        errors.append(f"incomplete phase/module combinations: {sorted(combinations)}")


def validate_strict_ncu(root: Path, errors: list[str], checks: dict[str, Any]) -> None:
    manifest_path = root / "ncu_strict_phase_manifest.json"
    summary_path = root / "ncu_strict_phase_summary.csv"
    if not require_file(manifest_path, errors) or not require_file(summary_path, errors):
        return
    manifest = read_json(manifest_path)
    expected_modules = manifest.get("modules") or ["attention", "mlp"]
    expected = (
        len(manifest.get("batch_sizes", []))
        * len(manifest.get("phases", []))
        * len(expected_modules)
    )
    rows = read_csv(summary_path)
    checks.update({
        "expected_rows": expected,
        "actual_rows": len(rows),
        "design": manifest.get("design"),
        "modules": expected_modules,
    })
    if manifest.get("design") != "strict_phase_modules_v1":
        errors.append("unexpected strict NCU design")
    if len(rows) != expected:
        errors.append(f"strict NCU row count {len(rows)} != expected {expected}")
    invalid = [row for row in rows if not truthy(row.get("target_validation_passed"))]
    if invalid:
        errors.append(f"strict NCU has {len(invalid)} metadata-invalid targets")
    for row in rows:
        if int(row.get("actual_batch_size", -1)) != int(row.get("batch_size", -2)):
            errors.append("strict NCU actual batch differs from requested batch")
            break


def main() -> int:
    args = parse_args()
    root = args.result_dir.expanduser().resolve()
    errors: list[str] = []
    checks: dict[str, Any] = {}
    validators = {
        "benchmark": validate_benchmark,
        "host-gpu": validate_host_gpu,
        "module-nsys": validate_module,
        "strict-ncu": validate_strict_ncu,
    }
    validators[args.stage](root, errors, checks)
    payload = {
        "stage": args.stage,
        "result_dir": str(root),
        "status": "valid" if not errors else "invalid",
        "usable_for_performance_conclusions": not errors,
        "checks": checks,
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
