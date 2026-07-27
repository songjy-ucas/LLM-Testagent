#!/usr/bin/env python3
"""Non-interactive entry point for the performance skill's deterministic stages."""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

from testagent_paths import DEFAULT_MODEL_ROOT, DEFAULT_RESULTS_ROOT, TEST_AGENT_ROOT


COLLECTION_STAGES = {
    "benchmark",
    "host-gpu",
    "module-nsys",
    "strict-ncu",
    "moe-benchmark",
    "moe-host-gpu",
    "moe-module-nsys",
    "moe-strict-ncu",
}
STAGES = (
    "smoke",
    "benchmark",
    "host-gpu",
    "module-nsys",
    "strict-ncu",
    "moe-benchmark",
    "moe-host-gpu",
    "moe-module-nsys",
    "moe-strict-ncu",
    "analyze-benchmark",
    "analyze-host-gpu",
    "analyze-module",
    "analyze-strict-ncu",
)


def parse_args() -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(
        description="Run one TestAgent performance stage without interactive model selection."
    )
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--model-root", type=Path, default=DEFAULT_MODEL_ROOT)
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--continue-existing", action="store_true")
    parser.add_argument(
        "--smoke-gpu", type=int, default=0,
        help="Physical GPU exposed to the smoke stage",
    )
    parser.add_argument(
        "--print-command", action="store_true",
        help="Print the resolved child command before executing it.",
    )
    return parser.parse_known_args()


def safe_name(model: Path) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", model.name).strip("_")


def script(name: str) -> str:
    return str(Path(__file__).resolve().with_name(name))


def normalize_results_root(path: Path) -> Path:
    """Keep collection and analysis artifacts inside TestAgent/results.

    The stage scripts are sometimes launched directly while experimenting.  To
    avoid accidentally creating sibling directories such as results_moe_xxx or
    /tmp/foo, any path outside TestAgent/results is redirected to
    TestAgent/results/<provided-name>.
    """
    requested = path.expanduser().resolve()
    canonical_root = (TEST_AGENT_ROOT / "results").resolve()
    try:
        requested.relative_to(canonical_root)
        return requested
    except ValueError:
        redirected = canonical_root / requested.name
        print(
            f"[TestAgent] results-root 已重定向到 {redirected}；"
            "测试和分析产物必须放在 TestAgent/results 下。",
            file=sys.stderr,
            flush=True,
        )
        return redirected


def build_command(args: argparse.Namespace, extra: list[str]) -> list[str]:
    model = args.model_dir.expanduser().resolve()
    model_root = args.model_root.expanduser().resolve()
    results = normalize_results_root(args.results_root)
    script_stage = args.stage.removeprefix("moe-")
    common = [
        "--model-root", str(model_root),
        "--model-dir", str(model),
    ]

    if script_stage == "smoke":
        output = results / "smoke" / f"{safe_name(model)}.json"
        command = [
            sys.executable,
            script("smoke_vllm.py"),
            "--model", str(model),
            "--output", str(output),
        ]
    elif script_stage == "benchmark":
        command = [
            sys.executable,
            script("benchmark_all_models.py"),
            *common,
            "--output-dir", str(results),
            "--result-suffix", "_cuda_graph_test",
        ]
    elif script_stage == "host-gpu":
        command = [
            sys.executable,
            script("profile_host_gpu.py"),
            *common,
            "--output-dir", str(results),
        ]
    elif script_stage == "module-nsys":
        command = [
            sys.executable,
            script("profile_modules.py"),
            *common,
            "--output-dir", str(results),
        ]
    elif script_stage == "strict-ncu":
        command = [
            sys.executable,
            script("profile_ncu_strict_phases.py"),
            *common,
            "--output-dir", str(results),
        ]
    elif args.stage == "analyze-benchmark":
        command = [
            sys.executable,
            script("model_analysis.py"),
            *common,
            "--results-root", str(results),
        ]
    elif args.stage == "analyze-host-gpu":
        command = [
            sys.executable,
            script("host_gpu_analysis.py"),
            *common,
            "--results-root", str(results),
        ]
    elif args.stage == "analyze-module":
        result_dir = results / f"single_model_{safe_name(model)}_module_test"
        command = [
            sys.executable,
            script("module_analysis.py"),
            "--results-root", str(results),
            "--result-dir", str(result_dir),
        ]
    elif args.stage == "analyze-strict-ncu":
        result_dir = results / f"single_model_{safe_name(model)}_module_test"
        command = [
            sys.executable,
            script("strict_ncu_analysis.py"),
            *common,
            "--results-root", str(results),
            "--result-dir", str(result_dir),
        ]
    else:  # pragma: no cover - argparse constrains the value
        raise AssertionError(args.stage)

    if args.dry_run:
        if args.stage in COLLECTION_STAGES:
            command.append("--dry-run")
        elif args.stage == "smoke":
            raise SystemExit("smoke does not support --dry-run; use preflight.py instead")
    if args.continue_existing and args.stage in COLLECTION_STAGES:
        command.append("--continue-existing")
    command.extend(extra)
    return command


def main() -> int:
    args, extra = parse_args()
    command = build_command(args, extra)
    if args.print_command or args.dry_run:
        print(subprocess.list2cmdline(command), flush=True)
    environment = os.environ.copy()
    if args.stage == "smoke":
        environment["CUDA_VISIBLE_DEVICES"] = str(args.smoke_gpu)
        environment["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    return subprocess.run(command, check=False, env=environment).returncode


if __name__ == "__main__":
    raise SystemExit(main())
