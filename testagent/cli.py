"""Command-line interface for TestAgent."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from .api import DEFAULT_OPENAI_MODEL, api_error_hint, interactive_api_settings
from .chat import ConversationAgent
from .executor import AgentExecutor
from .environment import discover_gpus
from .hardware import resolve_roofline_hardware
from .models import (
    AnalysisConfig,
    ControlConfig,
    ExecutionPolicy,
    ExperimentPlan,
    MatrixConfig,
)
from .planner import OpenAIPlanner, RuleBasedPlanner, ordered
from .reasoning import LLMAPIError
from .registry import PerformanceSkillAdapter, SkillRegistry
from .terminal_input import create_terminal_input


TEST_AGENT_ROOT = Path(__file__).resolve().parents[1]
TESTAGENT_PACKAGE_ROOT = Path(__file__).resolve().parent
DEFAULT_SKILLS_ROOT = TESTAGENT_PACKAGE_ROOT / "skills"
DEFAULT_RUNS_ROOT = TEST_AGENT_ROOT / "runs"
DEFAULT_RESULTS_ROOT = TEST_AGENT_ROOT / "results"


def int_list(value: str) -> list[int]:
    try:
        values = [int(item.strip()) for item in value.split(",") if item.strip()]
    except ValueError as error:
        raise argparse.ArgumentTypeError("expected comma-separated integers") from error
    if not values:
        raise argparse.ArgumentTypeError("list must not be empty")
    return values


def string_list(value: str) -> list[str]:
    values = [item.strip() for item in value.split(",") if item.strip()]
    if not values:
        raise argparse.ArgumentTypeError("list must not be empty")
    return values


def default_run_id(model_dir: Path) -> str:
    timestamp = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S")
    safe = "".join(char if char.isalnum() else "-" for char in model_dir.name).strip("-")
    return f"{timestamp}_{safe.lower()}"


def normalize_results_root(path: Path, *, run_id: str | None = None) -> Path:
    requested = path.expanduser().resolve()
    canonical_root = DEFAULT_RESULTS_ROOT.resolve()
    try:
        requested.relative_to(canonical_root)
        return requested
    except ValueError:
        redirected = canonical_root / (run_id or requested.name)
        print(
            f"[TestAgent] results-root 已重定向到 {redirected}；"
            "测试和分析产物统一写入 TestAgent/results。",
            file=sys.stderr,
        )
        return redirected


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="testagent",
        description="Guarded local agent for layered vLLM performance experiments.",
    )
    parser.add_argument("--skills-root", type=Path, default=DEFAULT_SKILLS_ROOT)
    sub = parser.add_subparsers(dest="command")

    chat = sub.add_parser("chat", help="Start the LLM conversational Agent")
    chat.add_argument("--objective", help="Optional first user message")
    chat.add_argument("--model", help="API model; defaults to OPENAI_MODEL")
    chat.add_argument("--base-url", help="Optional Responses-compatible API base URL")
    chat.add_argument("--model-root", type=Path)
    chat.add_argument("--runs-root", type=Path, default=DEFAULT_RUNS_ROOT)
    chat.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)

    sub.add_parser("skills", help="List discovered local Skills")

    plan = sub.add_parser("plan", help="Create and persist an experiment plan")
    plan.add_argument("--objective", required=True)
    plan.add_argument("--model-dir", type=Path, required=True)
    plan.add_argument("--model-root", type=Path)
    plan.add_argument("--run-id")
    plan.add_argument("--runs-root", type=Path, default=DEFAULT_RUNS_ROOT)
    plan.add_argument("--results-root", type=Path)
    plan.add_argument("--planner", choices=("rules", "openai"), default="rules")
    plan.add_argument("--openai-model")
    plan.add_argument(
        "--stages", type=string_list,
        help="Explicit comma-separated stages; bypasses planner stage selection",
    )
    plan.add_argument("--batch-sizes", type=int_list, default=[1, 16, 64, 128, 256])
    plan.add_argument("--input-lens", type=int_list, default=[512, 1024, 2048])
    plan.add_argument("--output-lens", type=int_list, default=[128, 512, 1024])
    plan.add_argument("--context-len", type=int, default=512)
    plan.add_argument("--prior-decode-tokens", type=int, default=511)
    plan.add_argument("--phases", type=string_list, default=["decode"])
    plan.add_argument("--gpus", type=int_list, default=[0, 1, 2, 3, 4])
    plan.add_argument("--dtype", default="bfloat16")
    plan.add_argument("--warmup-iters", type=int, default=1)
    plan.add_argument("--measure-iters", type=int, default=3)
    plan.add_argument("--profile-iters", type=int, default=1)
    plan.add_argument("--max-model-len", type=int, default=4096)
    plan.add_argument("--max-num-batched-tokens", type=int, default=16384)
    plan.add_argument("--gpu-memory-utilization", type=float, default=0.8)
    plan.add_argument("--heartbeat-seconds", type=float, default=15.0)
    plan.add_argument("--layer-index", type=int, default=0)
    plan.add_argument("--trend-context", type=int)
    plan.add_argument("--trend-decode", type=int)
    plan.add_argument("--context-trend-bs", type=int)
    plan.add_argument(
        "--peak-tflops",
        type=float,
        help="覆盖自动识别值：当前精度的 dense 计算峰值（TFLOP/s）",
    )
    plan.add_argument(
        "--memory-bandwidth-tb-s",
        type=float,
        help="覆盖自动识别值：显存理论带宽（TB/s）",
    )
    plan.add_argument(
        "--roofline-spec-reference",
        help="手工覆盖 Roofline 参数时使用的厂商规格 URL",
    )
    plan.add_argument("--dtype-bytes", type=int, default=2)
    plan.add_argument("--close-threshold-pct", type=float, default=10.0)
    plan.add_argument("--no-smoke", action="store_true")
    plan.add_argument("--continue-existing", action="store_true")
    plan.add_argument("--no-reuse-existing", action="store_true")
    plan.add_argument("--no-analysis", action="store_true")

    preview = sub.add_parser("preview", help="Print every command without running it")
    preview.add_argument("plan", type=Path)

    run = sub.add_parser("run", help="Preflight/dry-run or execute a saved plan")
    run.add_argument("plan", type=Path)
    run.add_argument(
        "--execute", action="store_true",
        help="Actually run smoke/collection/validation/analysis; omit for safe dry-run",
    )

    status = sub.add_parser("status", help="Show persisted run state")
    status.add_argument("run", type=Path, help="Run directory or state.json")
    return parser


def load_plan(path: Path) -> ExperimentPlan:
    return ExperimentPlan.model_validate_json(path.read_text(encoding="utf-8"))


def save_plan(plan: ExperimentPlan, run_dir: Path) -> Path:
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / "plan.json"
    if path.exists():
        existing = ExperimentPlan.model_validate_json(path.read_text(encoding="utf-8"))
        if existing != plan:
            raise FileExistsError(
                f"run_id already has a different plan: {path}; choose another --run-id"
            )
        return path
    path.write_text(plan.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return path


def adapter_for(args: argparse.Namespace, plan: ExperimentPlan | None = None) -> PerformanceSkillAdapter:
    registry = SkillRegistry(args.skills_root)
    name = plan.skill_name if plan else "llm-inference-performance"
    return PerformanceSkillAdapter(registry.require(name))


def command_skills(args: argparse.Namespace) -> int:
    registry = SkillRegistry(args.skills_root)
    skills = registry.list()
    if not skills:
        print(f"No skills found under {args.skills_root}", file=sys.stderr)
        return 1
    for skill in skills:
        print(f"{skill.name}\n  {skill.description}\n  {skill.root}")
    return 0


def command_chat(args: argparse.Namespace) -> int:
    settings = interactive_api_settings(model=args.model, base_url=args.base_url)
    if settings is None:
        return 2
    model_root = (
        args.model_root.expanduser().resolve()
        if args.model_root
        else Path(
            os.environ.get("MODEL_ROOT", TEST_AGENT_ROOT.parents[1] / "test_model")
        ).expanduser().resolve()
    )
    registry = SkillRegistry(args.skills_root)
    skill = registry.require("llm-inference-performance")
    adapter = PerformanceSkillAdapter(skill)
    try:
        return ConversationAgent(
            settings=settings,
            skill=skill,
            adapter=adapter,
            model_root=model_root,
            runs_root=args.runs_root,
            results_root=normalize_results_root(args.results_root),
            input_fn=create_terminal_input(),
        ).run(args.objective)
    except LLMAPIError as error:
        # Avoid credential-bearing tracebacks for auth/endpoint/transport failures.
        print(api_error_hint(error.__cause__ or error, settings), file=sys.stderr)
        return 2


def command_plan(args: argparse.Namespace) -> int:
    model_dir = args.model_dir.expanduser().resolve()
    model_root = (
        args.model_root.expanduser().resolve()
        if args.model_root
        else Path(os.environ.get("MODEL_ROOT", model_dir.parent)).expanduser().resolve()
    )
    run_id = args.run_id or default_run_id(model_dir)
    run_dir = args.runs_root.expanduser().resolve() / run_id
    results_root = (
        normalize_results_root(args.results_root, run_id=run_id)
        if args.results_root
        else (DEFAULT_RESULTS_ROOT / run_id).resolve()
    )
    registry = SkillRegistry(args.skills_root)
    skill = registry.require("llm-inference-performance")

    if args.stages:
        decision_stages = ordered(args.stages)
        if len(decision_stages) != len(args.stages):
            raise ValueError(f"invalid explicit stages: {args.stages}")
        planner_name = "explicit"
        planner_model = None
        rationale = "Stages were explicitly selected by the user."
        risks: list[str] = []
    elif args.planner == "openai":
        decision = OpenAIPlanner(skill.root / "SKILL.md", args.openai_model).decide(
            args.objective
        )
        decision_stages = decision.stages
        planner_name = "openai"
        planner_model = args.openai_model or os.environ.get(
            "OPENAI_MODEL", DEFAULT_OPENAI_MODEL
        )
        rationale = decision.rationale
        risks = decision.risks
    else:
        decision = RuleBasedPlanner().decide(args.objective)
        decision_stages = decision.stages
        planner_name = "rules"
        planner_model = None
        rationale = decision.rationale
        risks = decision.risks

    if {"benchmark", "moe-benchmark"}.intersection(decision_stages):
        discovered_gpus, gpu_warnings = discover_gpus()
        if gpu_warnings and not discovered_gpus:
            raise ValueError("；".join(gpu_warnings))
        hardware = resolve_roofline_hardware(
            discovered_gpus,
            args.gpus,
            peak_tflops=args.peak_tflops,
            memory_bandwidth_tb_s=args.memory_bandwidth_tb_s,
            dtype=args.dtype,
            spec_reference=args.roofline_spec_reference,
        )
        roofline_fields = {
            "peak_tflops": hardware.peak_tflops,
            "memory_bandwidth_tb_s": hardware.memory_bandwidth_tb_s,
            "roofline_hardware_name": hardware.hardware_name,
            "roofline_precision": hardware.precision,
            "roofline_parameter_source": hardware.parameter_source,
            "roofline_spec_reference": hardware.spec_reference,
            "roofline_auto_detected": hardware.auto_detected,
        }
    else:
        roofline_fields = {
            "roofline_hardware_name": "本计划不运行模型级 Roofline 分析",
            "roofline_parameter_source": "not_applicable",
        }

    plan = ExperimentPlan(
        run_id=run_id,
        objective=args.objective,
        planner=planner_name,
        planner_model=planner_model,
        model_dir=model_dir,
        model_root=model_root,
        results_root=results_root,
        stages=decision_stages,
        matrix=MatrixConfig(
            batch_sizes=args.batch_sizes,
            input_lens=args.input_lens,
            output_lens=args.output_lens,
            context_len=args.context_len,
            prior_decode_tokens=args.prior_decode_tokens,
            phases=args.phases,
        ),
        controls=ControlConfig(
            gpus=args.gpus,
            dtype=args.dtype,
            warmup_iters=args.warmup_iters,
            measure_iters=args.measure_iters,
            profile_iters=args.profile_iters,
            max_model_len=args.max_model_len,
            max_num_batched_tokens=args.max_num_batched_tokens,
            gpu_memory_utilization=args.gpu_memory_utilization,
            heartbeat_seconds=args.heartbeat_seconds,
            layer_index=args.layer_index,
        ),
        analysis=AnalysisConfig(
            trend_context=args.trend_context or args.input_lens[0],
            trend_decode=args.trend_decode or args.output_lens[0],
            context_trend_bs=args.context_trend_bs or args.batch_sizes[0],
            dtype_bytes=args.dtype_bytes,
            close_threshold_pct=args.close_threshold_pct,
            **roofline_fields,
        ),
        policy=ExecutionPolicy(
            run_smoke=not args.no_smoke,
            continue_existing=args.continue_existing,
            reuse_existing_valid=not args.no_reuse_existing,
            run_analysis=not args.no_analysis,
        ),
        rationale=rationale,
        risks=risks,
    )
    path = save_plan(plan, run_dir)
    estimates = plan.scenario_estimate()
    print(json.dumps({
        "plan": str(path),
        "run_id": plan.run_id,
        "stages": plan.stages,
        "scenario_estimate": {stage: estimates[stage] for stage in plan.stages},
        "results_root": str(plan.results_root),
        "next": f"{sys.executable} -m testagent preview {path}",
    }, ensure_ascii=False, indent=2))
    return 0


def command_preview(args: argparse.Namespace) -> int:
    plan_path = args.plan.expanduser().resolve()
    plan = load_plan(plan_path)
    executor = AgentExecutor(plan, plan_path.parent, adapter_for(args, plan))
    for index, command in enumerate(executor.preview(), 1):
        print(f"[{index}] {subprocess.list2cmdline(command)}")
    return 0


def command_run(args: argparse.Namespace) -> int:
    plan_path = args.plan.expanduser().resolve()
    plan = load_plan(plan_path)
    executor = AgentExecutor(plan, plan_path.parent, adapter_for(args, plan))
    return executor.run(execute=args.execute)


def command_status(args: argparse.Namespace) -> int:
    path = args.run.expanduser().resolve()
    state_path = path if path.name == "state.json" else path / "state.json"
    if not state_path.is_file():
        print(f"Missing state: {state_path}", file=sys.stderr)
        return 1
    print(state_path.read_text(encoding="utf-8"), end="")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    effective_argv = sys.argv[1:] if argv is None else argv
    args = parser.parse_args(effective_argv)
    if args.command is None:
        args = parser.parse_args(["chat"])
    commands = {
        "chat": command_chat,
        "skills": command_skills,
        "plan": command_plan,
        "preview": command_preview,
        "run": command_run,
        "status": command_status,
    }
    try:
        return commands[args.command](args)
    except (FileNotFoundError, FileExistsError, KeyError, RuntimeError, ValueError) as error:
        print(f"TestAgent error: {error}", file=sys.stderr)
        return 2
