"""Validated experiment-plan models."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


StageName = Literal[
    "benchmark",
    "host-gpu",
    "module-nsys",
    "strict-ncu",
    "moe-benchmark",
    "moe-host-gpu",
    "moe-module-nsys",
    "moe-strict-ncu",
]
PlannerName = Literal["rules", "openai", "explicit"]


def now_iso() -> str:
    return datetime.now().astimezone().isoformat()


class MatrixConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    batch_sizes: list[int] = Field(default_factory=lambda: [1, 16, 64, 128, 256])
    input_lens: list[int] = Field(default_factory=lambda: [512, 1024, 2048])
    output_lens: list[int] = Field(default_factory=lambda: [128, 512, 1024])
    include_decode1_prefill_probe: bool = False
    context_len: int = 512
    prior_decode_tokens: int = 511
    phases: list[Literal["prefill", "decode"]] = Field(
        default_factory=lambda: ["decode"]
    )

    @field_validator("batch_sizes", "input_lens", "output_lens")
    @classmethod
    def positive_unique_list(cls, values: list[int]) -> list[int]:
        if not values or any(value <= 0 for value in values):
            raise ValueError("matrix lists must contain positive integers")
        if len(values) != len(set(values)):
            raise ValueError("matrix lists must not contain duplicates")
        return values

    @field_validator("context_len")
    @classmethod
    def positive_context(cls, value: int) -> int:
        if value <= 0:
            raise ValueError("context_len must be positive")
        return value

    @field_validator("prior_decode_tokens")
    @classmethod
    def non_negative_prior(cls, value: int) -> int:
        if value < 0:
            raise ValueError("prior_decode_tokens must be non-negative")
        return value

    @field_validator("phases")
    @classmethod
    def unique_phases(cls, values: list[str]) -> list[str]:
        if not values or len(values) != len(set(values)):
            raise ValueError("phases must be a non-empty unique list")
        return values


class ControlConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    gpus: list[int] = Field(default_factory=lambda: [0, 1, 2, 3, 4])
    dtype: str = "bfloat16"
    warmup_iters: int = 1
    measure_iters: int = 3
    profile_iters: int = 1
    max_model_len: int = 4096
    max_num_batched_tokens: int = 16384
    gpu_memory_utilization: float = 0.8
    heartbeat_seconds: float = 15.0
    layer_index: int = 0

    @field_validator("gpus")
    @classmethod
    def valid_gpus(cls, values: list[int]) -> list[int]:
        if not values or any(value < 0 for value in values):
            raise ValueError("gpus must contain non-negative ids")
        if len(values) != len(set(values)):
            raise ValueError("gpus must not contain duplicates")
        return values

    @model_validator(mode="after")
    def validate_controls(self) -> "ControlConfig":
        if self.warmup_iters < 0:
            raise ValueError("warmup_iters must be non-negative")
        if self.measure_iters <= 0 or self.profile_iters <= 0:
            raise ValueError("measurement/profile iterations must be positive")
        if self.max_model_len <= 0 or self.max_num_batched_tokens <= 0:
            raise ValueError("model/token limits must be positive")
        if not 0 < self.gpu_memory_utilization < 1:
            raise ValueError("gpu_memory_utilization must be between 0 and 1")
        if self.heartbeat_seconds <= 0 or self.layer_index < 0:
            raise ValueError("heartbeat must be positive and layer_index non-negative")
        return self


class AnalysisConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    trend_context: int | None = None
    trend_decode: int | None = None
    context_trend_bs: int | None = None
    peak_tflops: float | None = None
    memory_bandwidth_tb_s: float | None = None
    dtype_bytes: int = 2
    close_threshold_pct: float = 10.0
    roofline_hardware_name: str = "未记录"
    roofline_precision: str = "BF16/FP16 dense Tensor Core"
    roofline_parameter_source: str = "not_configured"
    roofline_spec_reference: str = ""
    roofline_auto_detected: bool = False

    @model_validator(mode="after")
    def validate_analysis(self) -> "AnalysisConfig":
        for name in ("trend_context", "trend_decode", "context_trend_bs"):
            value = getattr(self, name)
            if value is not None and value <= 0:
                raise ValueError(f"{name} must be positive when provided")
        if (self.peak_tflops is None) != (self.memory_bandwidth_tb_s is None):
            raise ValueError(
                "peak_tflops and memory_bandwidth_tb_s must be provided together"
            )
        if (
            self.peak_tflops is not None
            and (
                self.peak_tflops <= 0
                or self.memory_bandwidth_tb_s is None
                or self.memory_bandwidth_tb_s <= 0
            )
        ):
            raise ValueError("hardware roofline parameters must be positive")
        if self.dtype_bytes <= 0:
            raise ValueError("dtype_bytes must be positive")
        if self.close_threshold_pct < 0:
            raise ValueError("close_threshold_pct must be non-negative")
        return self


class ExecutionPolicy(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_smoke: bool = True
    continue_existing: bool = False
    reuse_existing_valid: bool = True
    run_analysis: bool = True
    stop_on_failure: bool = True


class ExperimentPlan(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: int = 1
    run_id: str
    created_at: str = Field(default_factory=now_iso)
    objective: str
    planner: PlannerName = "rules"
    planner_model: str | None = None
    skill_name: str = "llm-inference-performance"
    model_dir: Path
    model_root: Path
    results_root: Path
    stages: list[StageName]
    matrix: MatrixConfig = Field(default_factory=MatrixConfig)
    controls: ControlConfig = Field(default_factory=ControlConfig)
    analysis: AnalysisConfig = Field(default_factory=AnalysisConfig)
    policy: ExecutionPolicy = Field(default_factory=ExecutionPolicy)
    rationale: str = ""
    risks: list[str] = Field(default_factory=list)

    @field_validator("run_id")
    @classmethod
    def safe_run_id(cls, value: str) -> str:
        if not value or any(char not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_" for char in value):
            raise ValueError("run_id may contain only letters, digits, '-' and '_'")
        return value

    @field_validator("objective")
    @classmethod
    def non_empty_objective(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("objective must not be empty")
        return value.strip()

    @field_validator("stages")
    @classmethod
    def unique_stages(cls, values: list[str]) -> list[str]:
        if not values or len(values) != len(set(values)):
            raise ValueError("stages must be a non-empty unique list")
        return values

    @model_validator(mode="after")
    def validate_plan(self) -> "ExperimentPlan":
        self.model_dir = self.model_dir.expanduser().resolve()
        self.model_root = self.model_root.expanduser().resolve()
        self.results_root = self.results_root.expanduser().resolve()
        if self.model_root not in self.model_dir.parents:
            raise ValueError("model_dir must be below model_root")
        if max(self.matrix.input_lens) + max(self.matrix.output_lens) > self.controls.max_model_len:
            raise ValueError("max input + max output exceeds max_model_len")
        if (
            {"strict-ncu", "moe-strict-ncu"}.intersection(self.stages)
            and self.matrix.context_len + self.matrix.prior_decode_tokens
            > self.controls.max_model_len
        ):
            raise ValueError("strict NCU target sequence exceeds max_model_len")
        profile_stages = {
            "host-gpu",
            "module-nsys",
            "strict-ncu",
            "moe-host-gpu",
            "moe-module-nsys",
            "moe-strict-ncu",
        }
        if profile_stages.intersection(self.stages) and len(self.controls.gpus) < len(self.matrix.batch_sizes):
            raise ValueError(
                "current profiler drivers require at least one GPU per batch-size shard"
            )
        if (
            {"benchmark", "moe-benchmark"}.intersection(self.stages)
            and (
                self.analysis.peak_tflops is None
                or self.analysis.memory_bandwidth_tb_s is None
            )
        ):
            raise ValueError(
                "benchmark plans require Roofline parameters resolved from the "
                "GPU hardware database or explicitly confirmed by the user"
            )
        return self

    def scenario_estimate(self) -> dict[str, int]:
        dense = (
            len(self.matrix.batch_sizes)
            * len(self.matrix.input_lens)
            * len(self.matrix.output_lens)
        )
        return {
            "benchmark": dense,
            "moe-benchmark": dense,
            "host-gpu": dense * self.controls.profile_iters,
            "moe-host-gpu": dense * self.controls.profile_iters,
            "module-nsys": dense * self.controls.profile_iters,
            "moe-module-nsys": dense * self.controls.profile_iters,
            "strict-ncu": (
                len(self.matrix.batch_sizes) * len(self.matrix.phases) * 2
            ),
            "moe-strict-ncu": (
                len(self.matrix.batch_sizes) * len(self.matrix.phases) * 3
            ),
        }


class PlannerDecision(BaseModel):
    """Structured output accepted from the optional LLM planner."""

    model_config = ConfigDict(extra="forbid")

    stages: list[StageName]
    rationale: str
    risks: list[str] = Field(default_factory=list)

    @field_validator("stages")
    @classmethod
    def valid_stage_selection(cls, values: list[str]) -> list[str]:
        if not values or len(values) != len(set(values)):
            raise ValueError("planner must return unique non-empty stages")
        return values


class ChatDecision(BaseModel):
    """One structured reasoning step returned by the conversational LLM."""

    model_config = ConfigDict(extra="forbid")

    action: Literal[
        "ask_user",
        "propose_plan",
        "answer",
        "inspect_workspace",
        "launch_analysis_ui",
        "tool_call",
    ]
    message: str
    thought: str = ""
    tool_name: str | None = None
    arguments: dict[str, object] = Field(default_factory=dict)
    objective: str | None = None
    model_id: str | None = None
    stages: list[StageName] = Field(default_factory=list)
    batch_sizes: list[int] = Field(default_factory=list)
    input_lens: list[int] = Field(default_factory=list)
    output_lens: list[int] = Field(default_factory=list)
    include_decode1_prefill_probe: bool | None = None
    context_len: int | None = None
    prior_decode_tokens: int | None = None
    phases: list[Literal["prefill", "decode"]] = Field(default_factory=list)
    gpus: list[int] = Field(default_factory=list)
    trend_context: int | None = None
    trend_decode: int | None = None
    context_trend_bs: int | None = None
    peak_tflops: float | None = None
    memory_bandwidth_tb_s: float | None = None
    roofline_spec_reference: str | None = None
    dtype_bytes: int | None = None
    close_threshold_pct: float | None = None
    rationale: str = ""
    risks: list[str] = Field(default_factory=list)

    @field_validator("message")
    @classmethod
    def non_empty_message(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("chat decision message must not be empty")
        return value.strip()

    @model_validator(mode="after")
    def valid_tool_call(self) -> "ChatDecision":
        if self.action == "tool_call" and not self.tool_name:
            raise ValueError("tool_call must include tool_name")
        return self


class SuggestedNextAction(BaseModel):
    """A user-confirmable next action after interpreting a run."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["tool", "experiment", "analysis"]
    description: str
    tool_name: str | None = None
    arguments: dict[str, object] = Field(default_factory=dict)


class RunInterpretation(BaseModel):
    """Evidence-bounded interpretation of a completed Agent run."""

    model_config = ConfigDict(extra="forbid")

    summary: str
    evidence: list[str] = Field(default_factory=list)
    caveats: list[str] = Field(default_factory=list)
    next_actions: list[SuggestedNextAction] = Field(default_factory=list)
    follow_up: str | None = None
