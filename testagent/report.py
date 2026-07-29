"""Generate a deterministic run handoff report."""

from __future__ import annotations

from pathlib import Path

from .models import ExperimentPlan
from .registry import PerformanceSkillAdapter
from .state import StateStore


def analysis_artifact(adapter: PerformanceSkillAdapter, plan: ExperimentPlan, stage: str) -> Path:
    result = adapter.result_dir(plan, stage)  # type: ignore[arg-type]
    if stage == "strict-ncu":
        return result / "ncu_strict_phase_summary.csv"
    return result / "analysis" / "analysis_report.md"


def write_report(
    plan: ExperimentPlan,
    state: StateStore,
    adapter: PerformanceSkillAdapter,
) -> Path:
    estimates = plan.scenario_estimate()
    lines = [
        f"# TestAgent run: {plan.run_id}",
        "",
        f"- Objective: {plan.objective}",
        f"- Status: `{state.state.get('status')}`",
        f"- Planner: `{plan.planner}`",
        f"- Planner model: `{plan.planner_model or 'none'}`",
        f"- Skill: `{plan.skill_name}`",
        f"- Model: `{plan.model_dir}`",
        f"- Results root: `{plan.results_root}`",
        "",
        "## Planned stages",
        "",
        "| Stage | Estimated targets | Status | Result | Analysis |",
        "|---|---:|---|---|---|",
    ]
    for stage in plan.stages:
        entry = state.state.get("stages", {}).get(stage, {})
        result = adapter.result_dir(plan, stage)
        analysis = analysis_artifact(adapter, plan, stage)
        lines.append(
            f"| `{stage}` | {estimates[stage]} | `{entry.get('status', 'pending')}` "
            f"| `{result}` | `{analysis}` |"
        )

    roofline_controls = (
        [
            f"- Roofline peak/bandwidth: `{plan.analysis.peak_tflops}` TFLOP/s / `{plan.analysis.memory_bandwidth_tb_s}` TB/s",
            f"- Roofline hardware: `{plan.analysis.roofline_hardware_name}`",
            f"- Roofline precision: `{plan.analysis.roofline_precision}`",
            f"- Roofline parameter source: `{plan.analysis.roofline_parameter_source}`",
            f"- Roofline specification reference: `{plan.analysis.roofline_spec_reference or 'none'}`",
        ]
        if {"benchmark", "moe-benchmark"}.intersection(plan.stages)
        else ["- Roofline: `not applicable to this profiler-only plan`"]
    )
    lines.extend([
        "",
        "## Controls",
        "",
        f"- Batch sizes: `{plan.matrix.batch_sizes}`",
        f"- Input lengths: `{plan.matrix.input_lens}`",
        f"- Output lengths: `{plan.matrix.output_lens}`",
        f"- NCU phases: `{plan.matrix.phases}`",
        f"- GPUs: `{plan.controls.gpus}`",
        f"- dtype: `{plan.controls.dtype}`",
        f"- max_model_len: `{plan.controls.max_model_len}`",
        f"- Analysis trend context/decode: `{plan.analysis.trend_context}` / `{plan.analysis.trend_decode}`",
        f"- Analysis context-trend BS: `{plan.analysis.context_trend_bs}`",
        *roofline_controls,
        f"- continue_existing: `{plan.policy.continue_existing}`",
        f"- reuse_existing_valid: `{plan.policy.reuse_existing_valid}`",
        "",
        "## Evidence",
        "",
        f"- Plan: `{state.run_dir / 'plan.json'}`",
        f"- State: `{state.state_path}`",
        f"- Events: `{state.events_path}`",
        f"- Preflight: `{state.run_dir / 'preflight.json'}`",
        f"- Validation: `{state.run_dir / 'validation'}`",
        f"- Logs: `{state.run_dir / 'logs'}`",
    ])
    errors = state.state.get("errors", [])
    if errors:
        lines.extend(["", "## Errors", ""])
        for error in errors:
            lines.append(
                f"- `{error.get('stage') or 'run'}`: {error.get('message', '')}"
            )
    lines.extend([
        "",
        "## Interpretation boundary",
        "",
        "Only stages marked validated, analyzed, or reused-valid may support performance conclusions. "
        "Read each generated analysis report for execution-mode and sampling limitations.",
        "",
    ])
    path = state.run_dir / "report.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path
