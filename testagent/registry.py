"""Discover the local Skill and translate plans into deterministic commands."""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass
from pathlib import Path

from .models import ExperimentPlan, StageName


COLLECTION_STAGES: tuple[StageName, ...] = (
    "benchmark",
    "host-gpu",
    "module-nsys",
    "strict-ncu",
    "moe-benchmark",
    "moe-host-gpu",
    "moe-module-nsys",
    "moe-strict-ncu",
)
ANALYSIS_STAGE = {
    "benchmark": "analyze-benchmark",
    "host-gpu": "analyze-host-gpu",
    "module-nsys": "analyze-module",
    "strict-ncu": "analyze-strict-ncu",
    "moe-benchmark": "analyze-benchmark",
    "moe-host-gpu": "analyze-host-gpu",
    "moe-module-nsys": "analyze-module",
    "moe-strict-ncu": "analyze-strict-ncu",
}


def safe_name(path: Path) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", path.name).strip("_")


def parse_frontmatter(path: Path) -> dict[str, str]:
    text = path.read_text(encoding="utf-8")
    if not text.startswith("---\n"):
        raise ValueError(f"missing YAML frontmatter: {path}")
    _, frontmatter, _ = text.split("---", 2)
    output: dict[str, str] = {}
    for line in frontmatter.splitlines():
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        output[key.strip()] = value.strip().strip('"').strip("'")
    return output


@dataclass(frozen=True)
class SkillInfo:
    name: str
    description: str
    root: Path


class SkillRegistry:
    def __init__(self, skills_root: Path):
        self.skills_root = skills_root.expanduser().resolve()
        self._skills = self._discover()

    def _discover(self) -> dict[str, SkillInfo]:
        skills: dict[str, SkillInfo] = {}
        for path in sorted(self.skills_root.glob("*/SKILL.md")):
            metadata = parse_frontmatter(path)
            name = metadata.get("name", "")
            if not name:
                continue
            skills[name] = SkillInfo(
                name=name,
                description=metadata.get("description", ""),
                root=path.parent.resolve(),
            )
        return skills

    def list(self) -> list[SkillInfo]:
        return list(self._skills.values())

    def require(self, name: str) -> SkillInfo:
        if name not in self._skills:
            raise KeyError(f"skill not found: {name}; root={self.skills_root}")
        return self._skills[name]


class PerformanceSkillAdapter:
    def __init__(self, skill: SkillInfo, python: Path | None = None):
        self.skill = skill
        # Do not resolve the venv launcher symlink: resolving it can bypass the
        # virtual environment and lose the installed vLLM/OpenAI packages.
        self.python = (python or Path(sys.executable)).expanduser().absolute()
        self.scripts = self.skill.root / "scripts"
        for name in ("run_stage.py", "preflight.py", "validate_results.py"):
            if not (self.scripts / name).is_file():
                raise FileNotFoundError(self.scripts / name)

    def preflight_command(self, plan: ExperimentPlan, json_out: Path) -> list[str]:
        stages = ["smoke"] if plan.policy.run_smoke else []
        stages.extend(plan.stages)
        return [
            str(self.python),
            str(self.scripts / "preflight.py"),
            "--model-dir", str(plan.model_dir),
            "--stages", ",".join(dict.fromkeys(stages)),
            "--gpus", ",".join(map(str, plan.controls.gpus)),
            "--results-root", str(plan.results_root),
            "--json-out", str(json_out),
        ]

    def stage_command(
        self,
        plan: ExperimentPlan,
        stage: str,
        *,
        dry_run: bool = False,
    ) -> list[str]:
        command = [
            str(self.python),
            str(self.scripts / "run_stage.py"),
            stage,
            "--model-dir", str(plan.model_dir),
            "--model-root", str(plan.model_root),
            "--results-root", str(plan.results_root),
        ]
        if dry_run:
            command.extend(["--dry-run", "--print-command"])
        if plan.policy.continue_existing and stage in COLLECTION_STAGES:
            command.append("--continue-existing")
        command.extend(self._stage_arguments(plan, stage))
        return command

    @staticmethod
    def _script_stage(stage: str) -> str:
        return stage.removeprefix("moe-")

    def _stage_arguments(self, plan: ExperimentPlan, stage: str) -> list[str]:
        matrix = plan.matrix
        controls = plan.controls
        common_profile = [
            "--batch-sizes", ",".join(map(str, matrix.batch_sizes)),
            "--gpus", ",".join(map(str, controls.gpus)),
            "--max-model-len", str(controls.max_model_len),
            "--gpu-memory-utilization", str(controls.gpu_memory_utilization),
            "--dtype", controls.dtype,
            "--heartbeat-seconds", str(controls.heartbeat_seconds),
        ]
        script_stage = self._script_stage(stage)
        if script_stage == "smoke":
            return [
                "--smoke-gpu", str(controls.gpus[0]),
                "--max-model-len", str(min(controls.max_model_len, 128)),
                "--gpu-memory-utilization", str(controls.gpu_memory_utilization),
            ]
        if script_stage == "benchmark":
            return [
                *common_profile,
                "--input-lens", ",".join(map(str, matrix.input_lens)),
                "--output-lens", ",".join(map(str, matrix.output_lens)),
                "--warmup-iters", str(controls.warmup_iters),
                "--measure-iters", str(controls.measure_iters),
            ]
        if script_stage in {"host-gpu", "module-nsys"}:
            return [
                *common_profile,
                "--input-lens", ",".join(map(str, matrix.input_lens)),
                "--output-lens", ",".join(map(str, matrix.output_lens)),
                "--warmup-iters", str(controls.warmup_iters),
                "--profile-iters", str(controls.profile_iters),
            ]
        if script_stage == "strict-ncu":
            return [
                *common_profile,
                "--context-len", str(matrix.context_len),
                "--prior-decode-tokens", str(matrix.prior_decode_tokens),
                "--phases", ",".join(matrix.phases),
                "--layer-index", str(controls.layer_index),
                "--max-num-batched-tokens", str(controls.max_num_batched_tokens),
            ]
        if stage in {"analyze-benchmark", "analyze-host-gpu", "analyze-module", "analyze-strict-ncu"}:
            args = [
                "--trend-context", str(matrix.input_lens[0]),
                "--trend-decode", str(matrix.output_lens[0]),
            ]
            if plan.analysis.trend_context is not None:
                args[1] = str(plan.analysis.trend_context)
            if plan.analysis.trend_decode is not None:
                args[3] = str(plan.analysis.trend_decode)
            if stage == "analyze-benchmark":
                args.extend([
                    "--peak-tflops", str(plan.analysis.peak_tflops),
                    "--memory-bandwidth-tb-s", str(plan.analysis.memory_bandwidth_tb_s),
                    "--dtype-bytes", str(plan.analysis.dtype_bytes),
                    "--roofline-hardware-name", plan.analysis.roofline_hardware_name,
                    "--roofline-precision", plan.analysis.roofline_precision,
                    "--roofline-parameter-source", plan.analysis.roofline_parameter_source,
                    "--roofline-spec-reference", plan.analysis.roofline_spec_reference,
                ])
            if stage == "analyze-host-gpu":
                args.extend([
                    "--close-threshold-pct", str(plan.analysis.close_threshold_pct),
                ])
            if stage == "analyze-module" and plan.analysis.context_trend_bs is not None:
                args.extend(["--context-trend-bs", str(plan.analysis.context_trend_bs)])
            if stage == "analyze-strict-ncu":
                return []
            return args
        raise ValueError(f"unsupported stage: {stage}")

    def result_dir(self, plan: ExperimentPlan, stage: StageName) -> Path:
        model = safe_name(plan.model_dir)
        suffixes = {
            "benchmark": "_cuda_graph_test",
            "moe-benchmark": "_cuda_graph_test",
            "host-gpu": "_host_GPU_test",
            "moe-host-gpu": "_host_GPU_test",
            "module-nsys": "_module_test",
            "moe-module-nsys": "_module_test",
            "strict-ncu": "_module_test",
            "moe-strict-ncu": "_module_test",
        }
        return plan.results_root / f"single_model_{model}{suffixes[stage]}"

    def validation_command(
        self,
        plan: ExperimentPlan,
        stage: StageName,
        json_out: Path,
    ) -> list[str]:
        return [
            str(self.python),
            str(self.scripts / "validate_results.py"),
            self._script_stage(stage),
            "--result-dir", str(self.result_dir(plan, stage)),
            "--json-out", str(json_out),
        ]

    def analysis_command(self, plan: ExperimentPlan, stage: StageName) -> list[str] | None:
        analysis = ANALYSIS_STAGE[stage]
        return self.stage_command(plan, analysis) if analysis else None
