"""Rule-based and optional OpenAI structured planners."""

from __future__ import annotations

import os
from pathlib import Path

from .api import APISettings, DEFAULT_OPENAI_MODEL
from .models import PlannerDecision, StageName


STAGE_ORDER: tuple[StageName, ...] = (
    "benchmark",
    "moe-benchmark",
    "host-gpu",
    "moe-host-gpu",
    "module-nsys",
    "moe-module-nsys",
    "strict-ncu",
    "moe-strict-ncu",
)


def ordered(stages: set[str] | list[str]) -> list[StageName]:
    selected = set(stages)
    return [stage for stage in STAGE_ORDER if stage in selected]


class RuleBasedPlanner:
    def decide(self, objective: str) -> PlannerDecision:
        text = objective.lower()
        stages: set[str] = {"benchmark"}
        is_moe = any(word in text for word in ("moe", "qwen2-moe", "router", "dispatch", "combine", "expert"))
        if is_moe:
            stages = {"moe-benchmark"}
        if any(word in text for word in (
            "host", "cpu", "gpu busy", "调度", "框架开销", "nsys host",
        )):
            stages.add("moe-host-gpu" if is_moe else "host-gpu")
        if any(word in text for word in (
            "attention", "mlp", "module", "prefill attention",
            "decode attention", "prefill mlp", "decode mlp", "模块", "算子归因",
            "router", "dispatch", "combine", "expert",
        )):
            stages.add("moe-module-nsys" if is_moe else "module-nsys")
        if any(word in text for word in (
            "ncu", "dram", "hbm", "l2", "tensor core", "sm 利用", "kernel",
            "kv cache", "访存瓶颈", "硬件计数器", "dispatch", "combine",
        )):
            stages.update(
                {"moe-module-nsys", "moe-strict-ncu"}
                if is_moe else {"module-nsys", "strict-ncu"}
            )
        selected = ordered(stages)
        return PlannerDecision(
            stages=selected,
            rationale=(
                "Start with the CUDA Graph end-to-end baseline and add only the "
                "profiling layers indicated by the objective."
            ),
            risks=[
                "Profiler layers use different execution modes; do not subtract them directly.",
                "Conclusion-critical anomalies require same-GPU repeated measurements.",
            ],
        )


class OpenAIPlanner:
    def __init__(self, skill_md: Path, model: str | None = None):
        self.skill_md = skill_md
        self.model = model or os.environ.get("OPENAI_MODEL", DEFAULT_OPENAI_MODEL)

    def decide(self, objective: str) -> PlannerDecision:
        settings = APISettings.from_env(model=self.model)
        if settings is None:
            raise RuntimeError("OPENAI_API_KEY is required for --planner openai")

        skill_text = self.skill_md.read_text(encoding="utf-8")
        instructions = (
            "You are the planning component of a guarded local LLM performance agent. "
            "Select the minimum sufficient collection stages from benchmark, host-gpu, "
            "module-nsys, strict-ncu, and their MoE-specific variants moe-benchmark, "
            "moe-host-gpu, moe-module-nsys, moe-strict-ncu. Use benchmark or "
            "moe-benchmark for end-to-end throughput/latency; an explicit "
            "profiler-only request may omit that baseline. Add strict-ncu only "
            "when hardware counters are needed. "
            "Do not invent paths, commands, metrics, or execution results. The executor "
            "will construct all commands deterministically."
        )
        prompt = (
            f"Research objective:\n{objective}\n\n"
            f"Available Skill instructions:\n{skill_text[:8000]}"
        )
        response = settings.client().responses.parse(
            model=self.model,
            instructions=instructions,
            input=prompt,
            text_format=PlannerDecision,
        )
        decision = response.output_parsed
        if decision is None:
            raise RuntimeError("OpenAI planner returned no parsed decision")
        decision.stages = ordered(decision.stages)
        return decision
