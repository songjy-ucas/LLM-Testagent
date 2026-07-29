"""Primary conversational Agent loop."""

from __future__ import annotations

import inspect
import json
import os
import shutil
import subprocess
import sys
import textwrap
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Iterator, TextIO

from .api import APISettings
from .environment import EnvironmentSnapshot, discover_environment
from .executor import AgentExecutor
from .hardware import (
    DEFAULT_GPU_HARDWARE_DATABASE,
    inspect_gpu_hardware_database,
    resolve_roofline_hardware,
)
from .models import (
    AnalysisConfig,
    ChatDecision,
    ControlConfig,
    ExecutionPolicy,
    ExperimentPlan,
    MatrixConfig,
    RunInterpretation,
    SuggestedNextAction,
)
from .planner import ordered
from .reasoning import LLMAPIError, OpenAIReasoner
from .registry import PerformanceSkillAdapter, SkillInfo
from .tool_executor import ToolExecutionError, ToolExecutor, ToolResult, ToolSpec
from .tools import (
    DetailedNsysRequest,
    KernelNcuRequest,
    LogicalOperatorNcuRequest,
    analyze_workspace_model_source,
    analyze_nsys_kernels,
    launch_interactive_analysis_ui,
    require_within,
    run_detailed_nsys_request,
    run_kernel_ncu_request,
    run_logical_operator_ncu_request,
    selected_kernel_from_inventory,
    selected_kernel_inventory_rows,
    selected_kernel_inventory_rows_by_name,
    summarize_workspace,
)


BENCHMARK_STAGES = {"benchmark", "moe-benchmark"}
PROFILE_STAGES = {
    "host-gpu",
    "module-nsys",
    "strict-ncu",
    "moe-host-gpu",
    "moe-module-nsys",
    "moe-strict-ncu",
}
MODULE_PROFILE_STAGES = {
    "module-nsys",
    "strict-ncu",
    "moe-module-nsys",
    "moe-strict-ncu",
}
STRICT_NCU_STAGES = {"strict-ncu", "moe-strict-ncu"}


def _detailed_nsys_failure_summary(result_dir: Path) -> str:
    status_path = result_dir / "scenario_status.json"
    if not status_path.is_file():
        return f"Scenario status: {status_path} (not generated)"
    try:
        payload = json.loads(status_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        return f"Scenario status unreadable: {status_path}: {error}"
    scenarios = list(payload.get("scenarios") or [])
    failed = [row for row in scenarios if row.get("status") == "failed"]
    lines = [
        f"Scenario status: {status_path}",
        (
            f"Completed scenarios: {int(payload.get('completed') or 0)}; "
            f"failed scenarios: {int(payload.get('failed') or len(failed))}"
        ),
    ]
    for row in failed[:8]:
        lines.append(
            f"- {row.get('trace_name')} | GPU={row.get('gpu')} | "
            f"attempts={row.get('attempts')} | "
            f"error={row.get('error_kind') or row.get('error')} | "
            f"log={row.get('log')}"
        )
    return "\n".join(lines)


def _run_id(model_dir: Path) -> str:
    timestamp = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S")
    safe = "".join(
        character if character.isalnum() else "-" for character in model_dir.name
    ).strip("-")
    return f"{timestamp}_{safe.lower()}"


def _yes(value: str, *, default: bool) -> bool:
    normalized = value.strip().lower()
    if not normalized:
        return default
    return normalized in {"y", "yes", "是", "确认", "开始", "执行"}


def nsys_request_needs_scope(message: str) -> bool:
    """Return true when NSYS is requested without an analysis target."""

    normalized = message.strip().lower()
    if not any(token in normalized for token in ("nsys", "nsight systems")):
        return False
    explicit_targets = (
        "host/gpu",
        "host gpu",
        "cpu",
        "调度",
        "timeline",
        "空闲",
        "gap",
        "attention",
        "mlp",
        "router",
        "moe",
        "模块",
        "module",
        "全部算子",
        "所有算子",
        "全部kernel",
        "全部 kernel",
        "所有kernel",
        "所有 kernel",
        "cuda kernel",
        "逻辑算子",
        "调用次数",
        "耗时占比",
        "最长算子",
        "detailed",
        "吞吐",
        "延迟",
        "ttft",
        "tpot",
    )
    return not any(token in normalized for token in explicit_targets)


def nsys_capability_menu() -> str:
    return "\n".join([
        "你已经指定使用 NSYS，但还没有说明希望观察哪一层信息。当前可选：",
        "",
        "1. `host-gpu`：Host/GPU Timeline，分析 CPU 调度、CUDA API、"
        "GPU busy/idle、多 stream 和 Host 等待；适合查调度空洞。",
        "2. `module-nsys`：按 Attention、MLP（MoE 模型还包括 "
        "router/fused-MoE）统计调用和 GPU 时间；适合判断哪个模型模块更重要。",
        "3. `ProfileDetailedKernels`：统计 Prefill/Decode 中全部 CUDA Kernel、"
        "调用次数、耗时占比、逻辑算子归因，并为后续 NCU 筛选对象。",
        "4. `benchmark`：只测稳定的端到端吞吐/延迟。NSYS 有 profiler 扰动，"
        "只用于解释时间花在哪里。",
        "已有 detailed NSYS 结果需要重新汇总时，可用只读工具 "
        "`AnalyzeNsysKernels`，不会重新运行模型。",
        "",
        "请回复编号或直接说明目标，例如“选3，BS=1/16，context=128，"
        "decode=256”。在你选择前不会启动实验。",
    ])


class AgentReplyStream:
    """Render user-visible LLM text as soon as deltas arrive."""

    def __init__(self, output: TextIO):
        self.output = output
        self.started = False
        self.text = ""

    def write(self, delta: str) -> None:
        if not delta:
            return
        if not self.started:
            print("Agent> ", end="", file=self.output, flush=True)
            self.started = True
        print(delta, end="", file=self.output, flush=True)
        self.text += delta

    def finish(self) -> bool:
        if self.started:
            print("", file=self.output, flush=True)
        return self.started


def build_plan_from_decision(
    decision: ChatDecision,
    snapshot: EnvironmentSnapshot,
    *,
    planner_model: str,
    results_root: Path,
) -> ExperimentPlan:
    """Convert an untrusted LLM draft into a locally validated ExperimentPlan."""

    if decision.action != "propose_plan":
        raise ValueError("LLM decision is not a plan proposal")
    if not decision.objective:
        raise ValueError("计划缺少 objective")
    if not decision.model_id:
        raise ValueError("计划缺少 model_id")
    model = snapshot.model_by_id(decision.model_id)
    if model is None:
        raise ValueError(f"model_id 不在本地发现列表中：{decision.model_id}")

    stages = ordered(decision.stages)
    if not stages:
        raise ValueError("实验计划必须至少包含一个测试阶段")
    if len(stages) != len(decision.stages):
        raise ValueError(f"包含未知或重复阶段：{decision.stages}")
    architecture = " ".join(model.architectures).lower()
    profiler_supported = any(
        token in architecture
        for token in ("llama", "qwen2forcausallm", "qwen2moe", "qwen2moeforcausallm")
    )
    if MODULE_PROFILE_STAGES.intersection(stages) and not profiler_supported:
        raise ValueError(
            "module-nsys/strict-ncu 及 MoE 专用阶段当前支持 Llama、Qwen2 dense 和 Qwen2-MoE；"
            "请选择受支持架构或缩小阶段"
        )
    if any(stage.startswith("moe-") for stage in stages) and "moe" not in architecture:
        raise ValueError("moe-* 阶段只能用于 MoE 架构模型")

    batches = decision.batch_sizes or [1, 16, 64, 128, 256]
    input_lens = decision.input_lens or [512]
    output_lens = decision.output_lens or [128]
    include_decode1_prefill_probe = bool(decision.include_decode1_prefill_probe)
    if include_decode1_prefill_probe and 1 not in output_lens:
        output_lens = sorted([*output_lens, 1])
    phases = decision.phases or ["decode"]
    context_len = decision.context_len or max(input_lens)
    prior_decode_tokens = (
        decision.prior_decode_tokens
        if decision.prior_decode_tokens is not None
        else max(0, context_len - 1)
    )

    available = set(snapshot.all_gpu_ids)
    if decision.gpus:
        gpus = decision.gpus
        invalid = [gpu for gpu in gpus if gpu not in available]
        if invalid:
            raise ValueError(f"计划选择了不存在的 GPU：{invalid}")
    else:
        count = (
            len(batches)
            if PROFILE_STAGES.intersection(stages)
            else min(len(batches), len(available))
        )
        gpus = snapshot.least_busy_gpu_ids(count)
    if not gpus:
        raise ValueError("未发现 GPU，无法生成实验计划")
    if (
        PROFILE_STAGES.intersection(stages)
        and len(gpus) < len(batches)
    ):
        raise ValueError(
            f"当前 profiler 需要每个 BS shard 一张 GPU：{len(batches)} 个 BS，"
            f"但只选择了 {len(gpus)} 张 GPU"
        )

    required_length = max(
        max(input_lens) + max(output_lens),
        context_len + prior_decode_tokens if STRICT_NCU_STAGES.intersection(stages) else 0,
    )
    configured_limit = model.max_position_embeddings or 4096
    max_model_len = max(required_length, min(4096, configured_limit))
    if model.max_position_embeddings and required_length > configured_limit:
        raise ValueError(
            f"计划序列长度 {required_length} 超过模型配置上限 {configured_limit}"
        )

    run_id = _run_id(model.path)
    roofline_used = bool(BENCHMARK_STAGES.intersection(stages))
    if roofline_used:
        hardware = resolve_roofline_hardware(
            snapshot.gpus,
            gpus,
            peak_tflops=decision.peak_tflops,
            memory_bandwidth_tb_s=decision.memory_bandwidth_tb_s,
            spec_reference=decision.roofline_spec_reference,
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
    analysis = AnalysisConfig(
        trend_context=decision.trend_context or input_lens[0],
        trend_decode=decision.trend_decode or output_lens[0],
        context_trend_bs=decision.context_trend_bs or batches[0],
        dtype_bytes=decision.dtype_bytes or 2,
        close_threshold_pct=(
            decision.close_threshold_pct
            if decision.close_threshold_pct is not None
            else 10.0
        ),
        **roofline_fields,
    )
    return ExperimentPlan(
        run_id=run_id,
        objective=decision.objective,
        planner="openai",
        planner_model=planner_model,
        model_dir=model.path,
        model_root=snapshot.model_root,
        results_root=(results_root / run_id).resolve(),
        stages=stages,
        matrix=MatrixConfig(
            batch_sizes=batches,
            input_lens=input_lens,
            output_lens=output_lens,
            include_decode1_prefill_probe=include_decode1_prefill_probe,
            context_len=context_len,
            prior_decode_tokens=prior_decode_tokens,
            phases=phases,
        ),
        controls=ControlConfig(
            gpus=gpus,
            max_model_len=max_model_len,
        ),
        analysis=analysis,
        policy=ExecutionPolicy(),
        rationale=decision.rationale,
        risks=decision.risks,
    )


def tool_call_plan_guard_feedback(error: Exception) -> str:
    return (
        f"本地计划校验拒绝了该草案：{error}。\n"
        "请不要再次使用旧式 action=propose_plan。下一轮必须改用：\n"
        "{\n"
        '  "action": "tool_call",\n'
        '  "tool_name": "ProposeExperimentPlan",\n'
        '  "arguments": {\n'
        '    "objective": "用一句话写清实验目标",\n'
        '    "model_id": "必须逐字来自 environment.models[].model_id",\n'
        '    "stages": ["benchmark"],\n'
        '    "batch_sizes": [1, 16, 64, 128],\n'
        '    "input_lens": [128, 256],\n'
        '    "output_lens": [256, 512],\n'
        '    "include_decode1_prefill_probe": false,\n'
        '    "gpus": [0, 1, 2, 3],\n'
        '    "rationale": "解释为什么选择这些阶段和参数"\n'
        "  },\n"
        '  "message": "我将调用 ProposeExperimentPlan 生成并校验计划。"\n'
        "}\n"
        "如果缺少模型或目标，请 action=ask_user 只追问缺失项。"
    )


def format_plan(plan: ExperimentPlan) -> str:
    estimates = plan.scenario_estimate()
    estimate_text = ", ".join(
        f"{stage}={estimates[stage]}" for stage in plan.stages
    )
    if BENCHMARK_STAGES.intersection(plan.stages):
        roofline_text = (
            f"  Roofline 硬件：{plan.analysis.roofline_hardware_name}\n"
            f"  Roofline 参数：{plan.analysis.peak_tflops:g} TFLOP/s, "
            f"{plan.analysis.memory_bandwidth_tb_s:g} TB/s "
            f"（{plan.analysis.roofline_parameter_source}）\n"
        )
    else:
        roofline_text = "  Roofline：本计划不运行模型级 Roofline 分析\n"
    detail = (
        "\n实验计划\n"
        f"  目标：{plan.objective}\n"
        f"  模型：{plan.model_dir.name}\n"
        f"  阶段：{', '.join(plan.stages)}\n"
        f"  BS：{plan.matrix.batch_sizes}\n"
        f"  输入/输出长度：{plan.matrix.input_lens} / {plan.matrix.output_lens}\n"
        f"  Prefill probe：{'启用，已包含 decode=1' if plan.matrix.include_decode1_prefill_probe else '未启用'}\n"
        f"  GPU：{plan.controls.gpus}\n"
        f"  分析切片：context={plan.analysis.trend_context}, decode={plan.analysis.trend_decode}, "
        f"context-trend-bs={plan.analysis.context_trend_bs}\n"
        f"{roofline_text}"
        f"  场景估算：{estimate_text}\n"
        f"  依据：{plan.rationale or '由 LLM 根据 Skill 选择'}"
    )
    if STRICT_NCU_STAGES.intersection(plan.stages):
        detail += (
            f"\n  NCU：context={plan.matrix.context_len}, "
            f"prior_decode={plan.matrix.prior_decode_tokens}, "
            f"phases={plan.matrix.phases}"
        )
    if plan.risks:
        detail += "\n  风险：" + "；".join(plan.risks)
    return detail


def should_offer_decode1_prefill_probe(plan: ExperimentPlan) -> bool:
    return (
        bool(BENCHMARK_STAGES.intersection(plan.stages))
        and not plan.matrix.include_decode1_prefill_probe
        and 1 not in plan.matrix.output_lens
        and any(value > 1 for value in plan.matrix.output_lens)
    )


def persist_conversation(run_dir: Path, conversation: list[dict[str, str]]) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "conversation.json").write_text(
        json.dumps(conversation, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def collect_run_evidence(
    plan: ExperimentPlan,
    run_dir: Path,
    adapter: PerformanceSkillAdapter,
    *,
    max_chars: int = 60000,
) -> str:
    """Collect bounded text evidence; raw profiler reports are never sent."""

    paths: list[Path] = [run_dir / "report.md", run_dir / "state.json"]
    paths.extend(sorted((run_dir / "validation").glob("*.json")))
    for stage in plan.stages:
        result_dir = adapter.result_dir(plan, stage)
        primary_names = {
            "benchmark": "summary.csv",
            "moe-benchmark": "summary.csv",
            "host-gpu": "host_gpu_summary.csv",
            "moe-host-gpu": "host_gpu_summary.csv",
            "module-nsys": "module_summary.csv",
            "moe-module-nsys": "module_summary.csv",
            "strict-ncu": "ncu_strict_phase_summary.csv",
            "moe-strict-ncu": "ncu_strict_phase_summary.csv",
        }
        paths.append(result_dir / primary_names[stage])
        paths.extend(sorted(result_dir.glob("analysis/*report.md")))
        paths.extend(sorted(result_dir.glob("ncu_strict_analysis/*report.md")))

    sections = [
        "以下内容来自 TestAgent 本次 run。CSV 最多截取前 80 行；路径用于证据定位。"
    ]
    used: set[Path] = set()
    for path in paths:
        path = path.resolve()
        if path in used or not path.is_file():
            continue
        used.add(path)
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if path.suffix == ".csv":
            text = "\n".join(text.splitlines()[:80])
        section = f"\n## {path}\n{text[:20000]}"
        if sum(len(value) for value in sections) + len(section) > max_chars:
            break
        sections.append(section)
    return "\n".join(sections)


def _terminal_width(default: int = 100) -> int:
    return max(60, min(120, shutil.get_terminal_size((default, 24)).columns))


def format_thinking_box(content: str, *, title: str = "Thinking") -> str:
    width = _terminal_width()
    label = f" {title} "
    top = "╭" + label + "─" * max(0, width - len(label) - 2) + "╮"
    bottom = "╰" + "─" * (width - 2) + "╯"
    body_width = width - 4
    lines = [top]
    for raw_line in content.splitlines() or [""]:
        if raw_line == "":
            lines.append("│ " + " " * body_width + " │")
            continue
        wrapped = textwrap.wrap(
            raw_line,
            width=body_width,
            replace_whitespace=False,
            drop_whitespace=False,
        ) or [""]
        for line in wrapped:
            lines.append(f"│ {line.ljust(body_width)} │")
    lines.append(bottom)
    return "\n".join(lines)


class ThinkingStream:
    def __init__(self, output: TextIO, *, title: str = "Thinking"):
        self.output = output
        self.title = title
        self.width = _terminal_width()
        self.body_width = self.width - 4
        self.buffer = ""
        self.started = False

    def write(self, text: str) -> int:
        if not text:
            return 0
        if not self.started:
            label = f" {self.title} "
            print(
                "╭" + label + "─" * max(0, self.width - len(label) - 2) + "╮",
                file=self.output,
            )
            self.started = True
        self.buffer += text
        while "\n" in self.buffer:
            line, self.buffer = self.buffer.split("\n", 1)
            self._write_line(line)
        return len(text)

    def flush(self) -> None:
        self.output.flush()

    def close(self) -> None:
        if not self.started:
            return
        if self.buffer:
            self._write_line(self.buffer)
            self.buffer = ""
        print("╰" + "─" * (self.width - 2) + "╯", file=self.output)
        self.output.flush()

    def _write_line(self, raw_line: str) -> None:
        wrapped = textwrap.wrap(
            raw_line,
            width=self.body_width,
            replace_whitespace=False,
            drop_whitespace=False,
        ) or [""]
        for line in wrapped:
            print(f"│ {line.ljust(self.body_width)} │", file=self.output)


class ConversationAgent:
    def __init__(
        self,
        *,
        settings: APISettings,
        skill: SkillInfo,
        adapter: PerformanceSkillAdapter,
        model_root: Path,
        runs_root: Path,
        results_root: Path,
        input_fn: Callable[[str], str] = input,
        output: TextIO | None = None,
        reasoner: OpenAIReasoner | None = None,
    ):
        self.settings = settings
        self.skill = skill
        self.adapter = adapter
        self.model_root = model_root.expanduser().resolve()
        self.runs_root = runs_root.expanduser().resolve()
        self.results_root = results_root.expanduser().resolve()
        self.input_fn = input_fn
        self.output = output or sys.stdout
        self.reasoner = reasoner or OpenAIReasoner(settings, skill.root)
        self._agent_reply_required = False
        self._agent_reply_fallback = "我已完成当前步骤的处理，请根据下面的提示继续。"

    def _print_thinking(self, content: str) -> None:
        print(format_thinking_box(content), file=self.output)
        self._agent_reply_required = True

    def _print_agent(self, message: str) -> None:
        visible = message.strip() or "当前步骤已完成。"
        print(f"Agent> {visible}", file=self.output)
        self._agent_reply_required = False

    @contextmanager
    def _thinking_stream(self) -> Iterator[None]:
        stream = ThinkingStream(self.output)
        with redirect_stdout(stream), redirect_stderr(stream):
            try:
                yield
            finally:
                stream.close()
        self._agent_reply_required = True

    @staticmethod
    def _accepts_parameter(callable_object: Callable[..., Any], name: str) -> bool:
        try:
            parameters = inspect.signature(callable_object).parameters.values()
        except (TypeError, ValueError):
            return False
        return any(
            parameter.name == name
            or parameter.kind is inspect.Parameter.VAR_KEYWORD
            for parameter in parameters
        )

    def _streaming_decision(
        self,
        conversation: list[dict[str, str]],
        snapshot: EnvironmentSnapshot,
        tools: list[dict[str, Any]],
    ) -> tuple[ChatDecision, bool]:
        reply = AgentReplyStream(self.output)
        kwargs: dict[str, Any] = {}
        if self._accepts_parameter(self.reasoner.decide, "tools"):
            kwargs["tools"] = tools
        if self._accepts_parameter(
            self.reasoner.decide, "on_message_delta"
        ):
            kwargs["on_message_delta"] = reply.write
        try:
            decision = self.reasoner.decide(
                conversation, snapshot, **kwargs
            )
        finally:
            streamed = reply.finish()
            if streamed:
                self._agent_reply_required = False
        return decision, streamed

    def _streaming_interpretation(
        self,
        evidence: str,
    ) -> tuple[RunInterpretation, bool]:
        reply = AgentReplyStream(self.output)
        kwargs: dict[str, Any] = {}
        if self._accepts_parameter(
            self.reasoner.interpret, "on_summary_delta"
        ):
            kwargs["on_summary_delta"] = reply.write
        try:
            result = self.reasoner.interpret(evidence, **kwargs)
        finally:
            streamed = reply.finish()
            if streamed:
                self._agent_reply_required = False
        return result, streamed

    def _build_tool_executor(
        self,
        snapshot: EnvironmentSnapshot,
        *,
        last_plan: ExperimentPlan | None,
        last_run_dir: Path | None,
    ) -> ToolExecutor:
        executor = ToolExecutor()
        executor.register(ToolSpec(
            name="InspectGPUHardware",
            description=(
                "只读检查 GPU 硬件：使用环境快照中的 nvidia-smi 型号和显存容量，"
                "在 testagent/data/gpu_hardware_profiles.json 中查找 Roofline 参数。"
                "返回是否已记录、dense BF16/FP16 峰值、HBM 带宽和官网来源；"
                "未记录时必须请用户提供官方规格或明确参数，不得猜测。"
            ),
            parameters={
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
            handler=lambda _arguments: self._tool_inspect_gpu_hardware(snapshot),
        ))
        executor.register(ToolSpec(
            name="InspectWorkspace",
            description=(
                "扫描 TestAgent 工作目录，汇总项目文件、runs、results、已完成测试和主要产物；"
                "传 file_query 时还会递归检索共享工作区，用来定位用户提到的模型源码文件。"
            ),
            parameters={
                "type": "object",
                "properties": {
                    "max_items": {
                        "type": "integer",
                        "description": "每类最多返回多少条，默认 12。",
                    },
                    "file_query": {
                        "type": "string",
                        "description": (
                            "可选文件名或路径片段，例如 llama.py；"
                            "vLLM model_executor/models 下的精确文件名优先。"
                        ),
                    },
                },
                "additionalProperties": False,
            },
            handler=lambda arguments: ToolResult(
                observation=summarize_workspace(
                    runs_root=self.runs_root,
                    results_root=self.results_root,
                    max_items=int(arguments.get("max_items") or 12),
                    file_query=(
                        str(arguments["file_query"])
                        if arguments.get("file_query")
                        else None
                    ),
                    file_search_root=self._workspace_root(),
                )
            ),
        ))
        executor.register(ToolSpec(
            name="AnalyzeModelSource",
            description=(
                "复用 InspectWorkspace 的文件扫描器定位一个 Python 模型实现，进行确定性的"
                "静态理论分析，提取类/层级结构、forward 调用顺序、Linear/Attention/Norm/"
                "RoPE/Activation 等语义算子和 shape 公式。输出 Markdown、JSON、CSV 到 "
                "TestAgent/results/model；不运行 GPU，也不把可能的运行时实现当成实测 CUDA kernel。"
            ),
            parameters={
                "type": "object",
                "properties": {
                    "source_path": {
                        "type": "string",
                        "description": (
                            "InspectWorkspace 返回的精确 Python 源码路径；"
                            "source_path/source_query 至少提供一个。"
                        ),
                    },
                    "source_query": {
                        "type": "string",
                        "description": (
                            "模型源码文件名或路径片段，例如 llama.py；"
                            "工具内部会再次复用工作区扫描器并优先选择 vLLM 模型实现。"
                        ),
                    },
                    "model_id": {
                        "type": "string",
                        "enum": [model.model_id for model in snapshot.models],
                        "description": (
                            "可选本地模型 ID；提供后会结合该模型 config.json "
                            "计算具体层数、hidden size、head 数和理论 shape。"
                        ),
                    },
                },
                "anyOf": [
                    {"required": ["source_path"]},
                    {"required": ["source_query"]},
                ],
                "additionalProperties": False,
            },
            handler=lambda arguments: self._tool_analyze_model_source(
                arguments, snapshot
            ),
        ))
        executor.register(ToolSpec(
            name="LaunchAnalysisUI",
            description="启动包内交互式绘图 UI。适合用户想自己选择图像、查看趋势图或可视化分析结果。",
            parameters={
                "type": "object",
                "properties": {
                    "results_scope": {
                        "type": "string",
                        "enum": ["all_testagent", "latest_run"],
                        "description": "all_testagent 打开全部 TestAgent 结果；latest_run 打开最近一次 run 的结果。",
                    }
                },
                "additionalProperties": False,
            },
            handler=lambda arguments: ToolResult(
                observation=self._launch_analysis_ui_for_results(
                    last_plan.results_root
                    if arguments.get("results_scope") == "latest_run" and last_plan is not None
                    else self.results_root
                )
            ),
        ))
        executor.register(ToolSpec(
            name="ProfileDetailedKernels",
            description=(
                "创建独立的 whole-inference detailed-kernel NSYS 请求。它不使用旧 "
                "module_analysis.py：会为每个 BS/context/decode 场景采集独立 .nsys-rep "
                "Timeline，然后由自己的 SQLite parser 统计全部 CUDA kernel、调用次数、"
                "累计耗时、稳定性，生成不省略 kernel 的 SVG/CSV/Markdown 和 NCU 推荐。"
                "共享 GPU 上会在每个场景前等待空闲显存稳定；若 vLLM 显存 profiling "
                "检测到外部进程干扰，只自动重试受影响的场景。"
                "工具调用先展示请求，得到用户二次确认后才运行 NSYS。"
            ),
            parameters={
                "type": "object",
                "properties": {
                    "model_id": {
                        "type": "string",
                        "enum": [model.model_id for model in snapshot.models],
                    },
                    "scenarios": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "batch_size": {"type": "integer"},
                                "context_len": {"type": "integer"},
                                "decode_len": {"type": "integer"},
                            },
                            "required": [
                                "batch_size",
                                "context_len",
                                "decode_len",
                            ],
                            "additionalProperties": False,
                        },
                        "description": (
                            "一个或多个精确场景组合，不会自动扩成笛卡尔积。"
                        ),
                    },
                    "gpus": {
                        "type": "array",
                        "items": {"type": "integer", "enum": snapshot.all_gpu_ids},
                    },
                    "warmup_iters": {
                        "type": "integer",
                        "description": "每场景预热次数，默认 1。",
                    },
                    "profile_iters": {
                        "type": "integer",
                        "description": (
                            "NSYS 记录次数，默认 3，以便评估耗时稳定性。"
                        ),
                    },
                    "export_perfetto": {
                        "type": "boolean",
                        "description": (
                            "是否额外导出体积较大的 Perfetto JSON；默认 false，"
                            "NSYS .nsys-rep 本身已经是完整 Timeline。"
                        ),
                    },
                },
                "required": ["model_id", "scenarios"],
                "additionalProperties": False,
            },
            handler=lambda arguments: self._tool_profile_detailed_kernels(
                arguments, snapshot
            ),
        ))
        executor.register(ToolSpec(
            name="AnalyzeNsysKernels",
            description=(
                "只重新解析已有的独立 detailed-kernel NSYS SQLite，不运行模型；"
                "重新生成全部 kernel CSV、完整 SVG、Markdown、Timeline 索引和 NCU 推荐。"
                "拒绝旧 module-nsys/module_analysis 结果。"
            ),
            parameters={
                "type": "object",
                "properties": {
                    "result_dir": {
                        "type": "string",
                        "description": (
                            "TestAgent results 内的 detailed_kernel_* 绝对路径；"
                            "省略时选择最新的独立 detailed-kernel 结果。"
                        ),
                    },
                    "top_n": {
                        "type": "integer",
                        "description": "返回多少个优先候选，默认 10，最大 100。",
                    },
                    "export_perfetto": {
                        "type": "boolean",
                        "description": "是否额外导出 Perfetto JSON。",
                    },
                },
                "additionalProperties": False,
            },
            handler=lambda arguments: ToolResult(
                observation=analyze_nsys_kernels(
                    scripts_root=self.skill.root / "scripts",
                    results_root=self.results_root,
                    result_dir=(
                        Path(str(arguments["result_dir"]))
                        if arguments.get("result_dir")
                        else None
                    ),
                    top_n=int(arguments.get("top_n") or 10),
                    export_perfetto=bool(arguments.get("export_perfetto", False)),
                )
            ),
        ))
        executor.register(ToolSpec(
            name="ProfileSelectedKernel",
            description=(
                "为用户明确选择的 NSYS candidate 和一个或多个已观察场景创建受控 NCU 请求。"
                "工具调用本身只生成请求；TestAgent 会展示 kernel、模型、GPU、phase/BS/context/"
                "prior-decode，并再次征求用户确认后才启动 NCU replay。必须传 candidate_id；"
                "kernel_name 仅保留给旧请求兼容，不能传 kernel_ncu 目录 slug。"
                "多场景时应尽量传入多张空闲 GPU：执行器按 Batch Size 分组，不同 GPU "
                "并行运行，同一 GPU 内串行运行；未传 gpus 时工具会按不同 BS 数自动选择空闲卡。"
            ),
            parameters={
                "type": "object",
                "properties": {
                    "model_id": {
                        "type": "string",
                        "enum": [model.model_id for model in snapshot.models],
                    },
                    "result_dir": {
                        "type": "string",
                        "description": (
                            "包含独立 NSYS kernel_analysis 的 detailed_kernel_* 绝对路径。"
                        ),
                    },
                    "candidate_id": {
                        "type": "string",
                        "description": (
                            "AnalyzeNsysKernels 返回的 K-xxxxxxxxxxxx 标识；"
                            "必须属于每一个请求场景。"
                        ),
                    },
                    "kernel_name": {
                        "type": "string",
                        "description": "用户直接指定的 NCU function 名；有 candidate_id 时省略。",
                    },
                    "kernel_name_base": {
                        "type": "string",
                        "enum": ["function", "demangled", "mangled"],
                    },
                    "scenarios": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "phase": {
                                    "type": "string",
                                    "enum": ["prefill", "decode"],
                                },
                                "batch_size": {"type": "integer"},
                                "context_len": {"type": "integer"},
                                "decode_len": {
                                    "type": "integer",
                                    "description": (
                                        "与独立 NSYS 场景一致的生成长度。"
                                        "Decode phase 必须 >=2，默认测试最后一个 decode forward。"
                                    ),
                                },
                                "prior_decode_tokens": {
                                    "type": "integer",
                                    "description": (
                                        "高级覆盖项；默认由 decode_len-1 推导，"
                                        "一般不要单独填写。"
                                    ),
                                },
                            },
                            "required": [
                                "phase",
                                "batch_size",
                                "context_len",
                                "decode_len",
                            ],
                            "additionalProperties": False,
                        },
                    },
                    "gpus": {
                        "type": "array",
                        "items": {"type": "integer", "enum": snapshot.all_gpu_ids},
                        "description": (
                            "用于 NCU 并行的空闲 GPU。建议数量为 min(不同 BS 数, 可用 GPU 数)；"
                            "同一 BS 的全部 context/decode 场景固定在同一卡串行执行。"
                        ),
                    },
                    "launch_count": {
                        "type": "integer",
                        "description": "每场景最多 profile 的匹配 launch 数，默认 1，最大 32。",
                    },
                },
                "required": [
                    "model_id",
                    "result_dir",
                    "candidate_id",
                    "scenarios",
                ],
                "additionalProperties": False,
            },
            handler=lambda arguments: self._tool_profile_selected_kernel(
                arguments, snapshot
            ),
        ))
        executor.register(ToolSpec(
            name="ProfileLogicalOperator",
            description=(
                "对同一个稳定逻辑算子在多个 phase/BS/context/decode 场景执行 NCU。"
                "通过代表层上的 NVTX 调用点过滤，不固定 CUDA kernel 名，因此无需先为每个 "
                "shape 运行 NSYS，且不会混合 qkv/o_proj/down_proj/lm_head 等不同调用点。"
                "这是高开销操作，创建请求后仍需用户二次确认。多场景时应尽量传入多张空闲 "
                "GPU；执行器按 Batch Size 分组，让不同 GPU 并行、同一 GPU 内保持串行。"
                "未传 gpus 时工具会按不同 BS 数自动选择空闲卡。"
            ),
            parameters={
                "type": "object",
                "properties": {
                    "model_id": {
                        "type": "string",
                        "enum": [model.model_id for model in snapshot.models],
                    },
                    "logical_operator": {
                        "type": "string",
                        "enum": [
                            "qkv_proj", "rotary_embedding", "attention",
                            "o_proj", "gate_up_proj", "activation", "down_proj",
                            "lm_head",
                        ],
                    },
                    "scenarios": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "phase": {
                                    "type": "string",
                                    "enum": ["prefill", "decode"],
                                },
                                "batch_size": {"type": "integer"},
                                "context_len": {"type": "integer"},
                                "decode_len": {"type": "integer"},
                            },
                            "required": [
                                "phase", "batch_size", "context_len", "decode_len",
                            ],
                            "additionalProperties": False,
                        },
                    },
                    "layer_index": {
                        "type": "integer",
                        "description": "代表层，默认第 0 层。",
                    },
                    "gpus": {
                        "type": "array",
                        "items": {"type": "integer", "enum": snapshot.all_gpu_ids},
                        "description": (
                            "用于 NCU 并行的空闲 GPU。建议数量为 min(不同 BS 数, 可用 GPU 数)；"
                            "同一 BS 的全部 phase/context/decode 场景固定在同一卡串行执行。"
                        ),
                    },
                },
                "required": ["model_id", "logical_operator", "scenarios"],
                "additionalProperties": False,
            },
            handler=lambda arguments: self._tool_profile_logical_operator(
                arguments, snapshot
            ),
        ))
        executor.register(ToolSpec(
            name="ProposeExperimentPlan",
            description=(
                "根据用户自然语言目标生成本地 ExperimentPlan 草案；本工具只生成并校验计划，不执行 GPU 实验。"
                "benchmark/moe-benchmark 可设置 include_decode1_prefill_probe=true 自动补测 output_len=1，"
                "作为端到端 prefill/首 token Roofline proxy；如果用户要求 Roofline 或分开 prefill/decode "
                "但未指定 decode=1，应在 message/risks 中建议用户确认是否补测该场景。"
            ),
            parameters={
                "type": "object",
                "properties": {
                    "objective": {"type": "string"},
                    "model_id": {
                        "type": "string",
                        "enum": [model.model_id for model in snapshot.models],
                    },
                    "stages": {
                        "type": "array",
                        "items": {
                            "type": "string",
                            "enum": [
                                "benchmark",
                                "host-gpu",
                                "module-nsys",
                                "strict-ncu",
                                "moe-benchmark",
                                "moe-host-gpu",
                                "moe-module-nsys",
                                "moe-strict-ncu",
                            ],
                        },
                    },
                    "batch_sizes": {"type": "array", "items": {"type": "integer"}},
                    "input_lens": {"type": "array", "items": {"type": "integer"}},
                    "output_lens": {"type": "array", "items": {"type": "integer"}},
                    "include_decode1_prefill_probe": {
                        "type": "boolean",
                        "description": (
                            "仅影响 benchmark/moe-benchmark：为每个 BS/context 额外加入 output_len=1，"
                            "用于生成 prefill/首 token Roofline proxy。"
                        ),
                    },
                    "context_len": {"type": "integer"},
                    "prior_decode_tokens": {"type": "integer"},
                    "phases": {
                        "type": "array",
                        "items": {"type": "string", "enum": ["prefill", "decode"]},
                    },
                    "gpus": {
                        "type": "array",
                        "items": {"type": "integer", "enum": snapshot.all_gpu_ids},
                    },
                    "trend_context": {"type": "integer"},
                    "trend_decode": {"type": "integer"},
                    "context_trend_bs": {"type": "integer"},
                    "peak_tflops": {"type": "number"},
                    "memory_bandwidth_tb_s": {"type": "number"},
                    "roofline_spec_reference": {
                        "type": "string",
                        "description": (
                            "仅用于未记录型号的用户确认参数：厂商官网产品页、"
                            "数据表或架构白皮书 URL。"
                        ),
                    },
                    "dtype_bytes": {"type": "integer"},
                    "close_threshold_pct": {"type": "number"},
                    "rationale": {"type": "string"},
                    "risks": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["objective", "model_id", "stages", "rationale"],
                "additionalProperties": False,
            },
            handler=lambda arguments: self._tool_propose_experiment_plan(arguments, snapshot),
        ))
        if last_plan is not None and last_run_dir is not None:
            executor.register(ToolSpec(
                name="InterpretLatestRun",
                description="读取最近一次 run 的验证产物和报告，让 LLM 基于证据解释结果。",
                parameters={"type": "object", "properties": {}, "additionalProperties": False},
                handler=lambda _arguments: ToolResult(
                    observation=collect_run_evidence(last_plan, last_run_dir, self.adapter),
                    data={"interpret_latest_run": True},
                ),
            ))
        return executor

    def _workspace_root(self) -> Path:
        candidates = [
            str(self.model_root),
            str(self.runs_root),
            str(self.results_root),
        ]
        return Path(os.path.commonpath(candidates)).resolve()

    def _tool_inspect_gpu_hardware(
        self,
        snapshot: EnvironmentSnapshot,
    ) -> ToolResult:
        rows = inspect_gpu_hardware_database(snapshot.gpus)
        lines = [
            "# GPU 硬件规格检查",
            f"记录文件：{DEFAULT_GPU_HARDWARE_DATABASE}",
        ]
        if not rows:
            lines.append("nvidia-smi 未发现 GPU。")
        for row in rows:
            prefix = (
                f"GPU {row['gpu']}: {row['nvidia_smi_name']} "
                f"({row['memory_total_mib']} MiB)"
            )
            if not row["recorded"]:
                lines.append(
                    f"- {prefix}：未记录。请用户提供该精度的 dense 峰值、HBM "
                    "带宽及官方来源，确认后再规划 Roofline 分析。"
                )
                continue
            lines.append(
                f"- {prefix}：已匹配 `{row['profile_id']}`；"
                f"{row['precision']}={row['peak_tflops']} TFLOP/s，"
                f"HBM={row['memory_bandwidth_tb_s']} TB/s；"
                f"验证方式={row['verification_method']}；来源={row['reference']}"
            )
        return ToolResult(
            observation="\n".join(lines),
            data={
                "hardware_database": str(DEFAULT_GPU_HARDWARE_DATABASE),
                "gpus": rows,
            },
        )

    def _tool_analyze_model_source(
        self,
        arguments: dict[str, Any],
        snapshot: EnvironmentSnapshot,
    ) -> ToolResult:
        model_id = (
            str(arguments["model_id"])
            if arguments.get("model_id")
            else None
        )
        config_path: Path | None = None
        if model_id is not None:
            model = snapshot.model_by_id(model_id)
            if model is None:
                raise ValueError(f"model_id 不在本地发现列表中：{model_id}")
            config_path = model.path / "config.json"
        result, matches = analyze_workspace_model_source(
            workspace_root=self._workspace_root(),
            results_root=self.results_root,
            source_path=(
                Path(str(arguments["source_path"]))
                if arguments.get("source_path")
                else None
            ),
            source_query=(
                str(arguments["source_query"])
                if arguments.get("source_query")
                else None
            ),
            config_path=config_path,
            model_id=model_id,
        )
        alternatives = [
            str(path)
            for path in matches
            if path != result.source_path
        ][:5]
        lines = [
            "# 模型源码分析已完成",
            f"工作区扫描器选择的源码：{result.source_path}",
            f"结果目录：{result.result_dir}",
            f"结构报告：{result.report_path}",
            f"算子清单：{result.operator_csv_path}",
            f"机器可读结构：{result.structure_json_path}",
            f"解析到的类/算子数量：{result.class_count}/{result.operator_count}",
            (
                "证据边界：当前结果仅为静态理论分析；具体 CUDA Kernel 和耗时"
                "仍需针对每个场景使用 NSYS/NCU 实测。"
            ),
        ]
        if alternatives:
            lines.append("扫描到但未分析的其他匹配文件：")
            lines.extend(f"- {path}" for path in alternatives)
        return ToolResult(
            observation="\n".join(lines),
            data={
                "analysis_kind": "static_model_source",
                "result_dir": str(result.result_dir),
                "report": str(result.report_path),
                "operators": str(result.operator_csv_path),
                "structure": str(result.structure_json_path),
            },
        )

    def _tool_propose_experiment_plan(
        self,
        arguments: dict[str, Any],
        snapshot: EnvironmentSnapshot,
    ) -> ToolResult:
        decision = ChatDecision(
            action="propose_plan",
            message="已选择 ProposeExperimentPlan 工具并生成实验计划草案。",
            objective=str(arguments.get("objective") or ""),
            model_id=str(arguments.get("model_id") or ""),
            stages=list(arguments.get("stages") or []),
            batch_sizes=list(arguments.get("batch_sizes") or []),
            input_lens=list(arguments.get("input_lens") or []),
            output_lens=list(arguments.get("output_lens") or []),
            include_decode1_prefill_probe=arguments.get("include_decode1_prefill_probe"),
            context_len=arguments.get("context_len"),
            prior_decode_tokens=arguments.get("prior_decode_tokens"),
            phases=list(arguments.get("phases") or []),
            gpus=list(arguments.get("gpus") or []),
            trend_context=arguments.get("trend_context"),
            trend_decode=arguments.get("trend_decode"),
            context_trend_bs=arguments.get("context_trend_bs"),
            peak_tflops=arguments.get("peak_tflops"),
            memory_bandwidth_tb_s=arguments.get("memory_bandwidth_tb_s"),
            roofline_spec_reference=arguments.get("roofline_spec_reference"),
            dtype_bytes=arguments.get("dtype_bytes"),
            close_threshold_pct=arguments.get("close_threshold_pct"),
            rationale=str(arguments.get("rationale") or ""),
            risks=list(arguments.get("risks") or []),
        )
        plan = build_plan_from_decision(
            decision,
            snapshot,
            planner_model=self.settings.model,
            results_root=self.results_root,
        )
        return ToolResult(observation=format_plan(plan), data=plan)

    def _tool_profile_selected_kernel(
        self,
        arguments: dict[str, Any],
        snapshot: EnvironmentSnapshot,
    ) -> ToolResult:
        model_id = str(arguments.get("model_id") or "")
        model = snapshot.model_by_id(model_id)
        if model is None:
            raise ValueError(f"model_id 不在本地发现列表中：{model_id}")
        result_dir = require_within(
            self.results_root,
            Path(str(arguments.get("result_dir") or "")),
        )
        if not result_dir.is_dir():
            raise FileNotFoundError(result_dir)
        manifest_path = result_dir / "manifest.json"
        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest.get("design") != "detailed_kernel_nsys_v1":
                raise ValueError(
                    "ProfileSelectedKernel 只接受独立 detailed-kernel NSYS 结果；"
                    "不能使用旧 module-nsys/module_analysis 目录"
                )
            manifest_model = Path(str(manifest.get("model") or "")).expanduser()
            if manifest_model.name and manifest_model.name != model.path.name:
                raise ValueError(
                    f"result_dir 属于模型 {manifest_model.name}，"
                    f"但请求模型是 {model.path.name}"
                )
        else:
            raise FileNotFoundError(f"缺少 detailed-kernel manifest：{manifest_path}")

        candidate_id = str(arguments.get("candidate_id") or "").strip()
        kernel_name = str(arguments.get("kernel_name") or "").strip()
        kernel_name_base = str(arguments.get("kernel_name_base") or "function")
        candidate_records: list[dict[str, str]] = []
        if candidate_id:
            candidate_records = selected_kernel_inventory_rows(
                result_dir, candidate_id
            )
            kernel_name_base, kernel_name = selected_kernel_from_inventory(
                result_dir, candidate_id
            )
        elif not kernel_name:
            raise ValueError("必须提供 candidate_id，或提供用户明确指定的 kernel_name")
        else:
            # Users and LLMs may copy the readable kernel_ncu directory slug.
            # It is not a CUDA function name; recover the manifest selector
            # before validating it against the authoritative NSYS inventory.
            slug_manifest = result_dir / "kernel_ncu" / kernel_name / "manifest.json"
            if slug_manifest.is_file():
                slug_data = json.loads(slug_manifest.read_text(encoding="utf-8"))
                actual_name = str(slug_data.get("kernel_name") or "").strip()
                if not actual_name:
                    raise ValueError(f"kernel 目录 manifest 缺少 kernel_name：{slug_manifest}")
                kernel_name = actual_name
                kernel_name_base = str(
                    slug_data.get("kernel_name_base") or "function"
                )
                candidate_id = str(
                    slug_data.get("candidate_id") or ""
                ).strip()
            candidate_records = selected_kernel_inventory_rows_by_name(
                result_dir, kernel_name
            )
            if not candidate_records:
                raise ValueError(
                    "直接提供的 kernel_name 不在该 detailed-kernel NSYS 清单中："
                    f"{kernel_name}。不能把 kernel_ncu 目录名或其他 shape 的实现"
                    "当作 CUDA function；请使用 AnalyzeNsysKernels 返回的 candidate_id。"
                )
            candidate_ids = {
                str(row.get("candidate_id") or "").strip()
                for row in candidate_records
                if str(row.get("candidate_id") or "").strip()
            }
            if not candidate_id and len(candidate_ids) == 1:
                candidate_id = candidate_ids.pop()
            selectors = {
                (
                    str(row.get("ncu_kernel_name_base") or "function"),
                    str(row.get("ncu_kernel_name") or ""),
                )
                for row in candidate_records
            }
            if len(selectors) != 1:
                raise ValueError(
                    f"kernel_name={kernel_name} 对应多个 NCU selector，"
                    "请改用明确的 candidate_id"
                )
            kernel_name_base, kernel_name = selectors.pop()
        if kernel_name_base not in {"function", "demangled", "mangled"}:
            raise ValueError(f"不支持 kernel_name_base={kernel_name_base}")
        if len(kernel_name) > 2048:
            raise ValueError("kernel_name 不能超过 2048 字符")

        raw_scenarios = arguments.get("scenarios")
        if not isinstance(raw_scenarios, list) or not raw_scenarios:
            raise ValueError("scenarios 必须是非空数组")
        if len(raw_scenarios) > 16:
            raise ValueError("一次最多允许 16 个 NCU 场景")
        scenarios: list[dict[str, Any]] = []
        seen_scenarios: set[tuple[str, int, int, int]] = set()
        for index, raw in enumerate(raw_scenarios):
            if not isinstance(raw, dict):
                raise ValueError(f"scenario[{index}] 必须是 object")
            phase = str(raw.get("phase") or "")
            batch_size = int(raw.get("batch_size") or 0)
            context_len = int(raw.get("context_len") or 0)
            decode_len = int(raw.get("decode_len") or 0)
            if phase not in {"prefill", "decode"}:
                raise ValueError(f"scenario[{index}] phase 无效：{phase}")
            if batch_size <= 0 or context_len <= 0 or decode_len <= 0:
                raise ValueError(
                    f"scenario[{index}] BS/context/decode 必须为正整数"
                )
            if phase == "decode" and decode_len < 2:
                raise ValueError(
                    f"scenario[{index}] decode_len=1 只有 Prefill/首 token，"
                    "没有可单独 profile 的 Decode forward"
                )
            derived_prior = decode_len - 1 if phase == "decode" else 0
            if raw.get("prior_decode_tokens") is not None:
                prior = int(raw["prior_decode_tokens"])
                if prior != derived_prior:
                    raise ValueError(
                        f"scenario[{index}] prior_decode_tokens 应等于 "
                        f"decode_len-1={derived_prior}；请直接按独立 NSYS 场景填写 decode_len"
                    )
            else:
                prior = derived_prior
            required_length = context_len + (prior if phase == "decode" else 0) + 1
            if (
                model.max_position_embeddings
                and required_length > model.max_position_embeddings
            ):
                raise ValueError(
                    f"scenario[{index}] 长度 {required_length} 超过模型上限 "
                    f"{model.max_position_embeddings}"
                )
            key = (phase, batch_size, context_len, decode_len)
            if key in seen_scenarios:
                continue
            seen_scenarios.add(key)
            scenarios.append({
                "phase": phase,
                "batch_size": batch_size,
                "context_len": context_len,
                "decode_len": decode_len,
                "prior_decode_tokens": prior,
            })

        if candidate_records:
            observed = {
                (
                    str(row.get("phase") or ""),
                    int(float(row.get("batch_size") or 0)),
                    int(float(row.get("input_len") or 0)),
                    int(float(row.get("output_len") or 0)),
                )
                for row in candidate_records
                if row.get("phase") in {"prefill", "decode"}
                and int(float(row.get("batch_size") or 0)) > 0
                and int(float(row.get("input_len") or 0)) > 0
                and int(float(row.get("output_len") or 0)) > 0
            }
            incompatible = [
                (
                    str(item["phase"]),
                    int(item["batch_size"]),
                    int(item["context_len"]),
                    int(item["decode_len"]),
                )
                for item in scenarios
                if (
                    str(item["phase"]),
                    int(item["batch_size"]),
                    int(item["context_len"]),
                    int(item["decode_len"]),
                ) not in observed
            ]
            if observed and incompatible:
                observed_text = ", ".join(
                    f"{phase}/BS={batch}/ctx={context}/decode={decode}"
                    for phase, batch, context, decode in sorted(observed)
                )
                raise ValueError(
                    "所选 candidate 的精确 kernel 只在以下 NSYS 场景中被观察到："
                    f"{observed_text}。不兼容请求：{incompatible}。"
                    "必须先对新场景运行独立 NSYS 清单，不能假定不同 shape 使用同一实现。"
                )

        requested_gpus = [int(value) for value in arguments.get("gpus") or []]
        if not requested_gpus:
            parallel_gpu_count = min(
                len({int(item["batch_size"]) for item in scenarios}),
                len(snapshot.all_gpu_ids),
            )
            requested_gpus = snapshot.least_busy_gpu_ids(parallel_gpu_count)
        if len(requested_gpus) != len(set(requested_gpus)):
            raise ValueError("GPU ID 不能重复")
        invalid_gpus = [
            gpu for gpu in requested_gpus if gpu not in set(snapshot.all_gpu_ids)
        ]
        if invalid_gpus:
            raise ValueError(f"请求了不存在的 GPU：{invalid_gpus}")
        if not requested_gpus:
            raise ValueError("没有发现可用于 NCU 的 GPU")
        launch_count = int(arguments.get("launch_count") or 1)
        if not 1 <= launch_count <= 32:
            raise ValueError("launch_count 必须在 1..32")

        request = KernelNcuRequest(
            python=Path(sys.executable).expanduser().absolute(),
            script=self.skill.root / "scripts" / "profile_ncu_kernel.py",
            model_root=self.model_root,
            model_dir=model.path,
            result_dir=result_dir,
            candidate_id=candidate_id,
            kernel_name=kernel_name,
            kernel_name_base=kernel_name_base,
            scenarios=tuple(scenarios),
            gpus=tuple(requested_gpus),
            launch_count=launch_count,
        )
        return ToolResult(observation=request.describe(), data=request)

    def _tool_profile_logical_operator(
        self,
        arguments: dict[str, Any],
        snapshot: EnvironmentSnapshot,
    ) -> ToolResult:
        model_id = str(arguments.get("model_id") or "")
        model = snapshot.model_by_id(model_id)
        if model is None:
            raise ValueError(f"model_id 不在本地发现列表中：{model_id}")
        architecture = " ".join(model.architectures).lower()
        if not any(token in architecture for token in ("llama", "qwen2forcausallm")):
            raise ValueError("逻辑算子 NCU 当前支持 Llama 和 Qwen2 dense")
        supported = {
            "qkv_proj", "rotary_embedding", "attention", "o_proj",
            "gate_up_proj", "activation", "down_proj", "lm_head",
        }
        logical_operator = str(arguments.get("logical_operator") or "")
        if logical_operator not in supported:
            raise ValueError(f"不支持 logical_operator={logical_operator}")
        config = json.loads(
            (model.path / "config.json").read_text(encoding="utf-8")
        )
        num_layers = int(config.get("num_hidden_layers") or 0)
        layer_index = int(arguments.get("layer_index") or 0)
        if logical_operator == "lm_head" and layer_index != 0:
            raise ValueError("lm_head 是非分层输出投影，layer_index 必须为 0")
        if layer_index < 0 or (num_layers and layer_index >= num_layers):
            raise ValueError(
                f"layer_index={layer_index} 不在模型层范围 0..{num_layers - 1}"
            )
        raw_scenarios = arguments.get("scenarios")
        if not isinstance(raw_scenarios, list) or not raw_scenarios:
            raise ValueError("scenarios 必须是非空数组")
        if len(raw_scenarios) > 16:
            raise ValueError("一次最多允许 16 个逻辑算子 NCU 场景")
        scenarios: list[dict[str, Any]] = []
        seen: set[tuple[str, int, int, int]] = set()
        for index, raw in enumerate(raw_scenarios):
            if not isinstance(raw, dict):
                raise ValueError(f"scenario[{index}] 必须是 object")
            phase = str(raw.get("phase") or "")
            batch = int(raw.get("batch_size") or 0)
            context = int(raw.get("context_len") or 0)
            decode = int(raw.get("decode_len") or 0)
            if phase not in {"prefill", "decode"}:
                raise ValueError(f"scenario[{index}] phase 无效：{phase}")
            if min(batch, context, decode) <= 0:
                raise ValueError(
                    f"scenario[{index}] BS/context/decode 必须为正整数"
                )
            if phase == "decode" and decode < 2:
                raise ValueError(
                    f"scenario[{index}] decode_len 至少为 2 才存在 Decode forward"
                )
            required = context + (decode if phase == "decode" else 1)
            if (
                model.max_position_embeddings
                and required > model.max_position_embeddings
            ):
                raise ValueError(
                    f"scenario[{index}] 长度 {required} 超过模型上限 "
                    f"{model.max_position_embeddings}"
                )
            key = (phase, batch, context, decode)
            if key in seen:
                continue
            seen.add(key)
            scenarios.append({
                "phase": phase,
                "batch_size": batch,
                "context_len": context,
                "decode_len": decode,
                "prior_decode_tokens": decode - 1 if phase == "decode" else 0,
            })
        requested_gpus = [int(value) for value in arguments.get("gpus") or []]
        if not requested_gpus:
            parallel_gpu_count = min(
                len({int(item["batch_size"]) for item in scenarios}),
                len(snapshot.all_gpu_ids),
            )
            requested_gpus = snapshot.least_busy_gpu_ids(parallel_gpu_count)
        if len(requested_gpus) != len(set(requested_gpus)):
            raise ValueError("GPU ID 不能重复")
        invalid = [
            gpu for gpu in requested_gpus if gpu not in set(snapshot.all_gpu_ids)
        ]
        if invalid:
            raise ValueError(f"请求了不存在的 GPU：{invalid}")
        if not requested_gpus:
            raise ValueError("没有发现可用于 NCU 的 GPU")
        timestamp = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S_%f")
        result_dir = (
            self.results_root
            / f"logical_operator_ncu_{timestamp}_{model.path.name.lower()}"
        ).resolve()
        request = LogicalOperatorNcuRequest(
            python=Path(sys.executable).expanduser().absolute(),
            script=(
                self.skill.root / "scripts" / "profile_ncu_logical_operator.py"
            ),
            model_root=self.model_root,
            model_dir=model.path,
            result_dir=result_dir,
            logical_operator=logical_operator,
            scenarios=tuple(scenarios),
            gpus=tuple(requested_gpus),
            layer_index=layer_index,
        )
        return ToolResult(observation=request.describe(), data=request)

    def _tool_profile_detailed_kernels(
        self,
        arguments: dict[str, Any],
        snapshot: EnvironmentSnapshot,
    ) -> ToolResult:
        model_id = str(arguments.get("model_id") or "")
        model = snapshot.model_by_id(model_id)
        if model is None:
            raise ValueError(f"model_id 不在本地发现列表中：{model_id}")
        architecture = " ".join(model.architectures).lower()
        if not any(
            token in architecture
            for token in ("llama", "qwen2forcausallm", "qwen2moe")
        ):
            raise ValueError(
                "独立 detailed-kernel NSYS 当前支持 Llama、Qwen2 dense 和 Qwen2-MoE"
            )

        raw_scenarios = arguments.get("scenarios")
        if not isinstance(raw_scenarios, list) or not raw_scenarios:
            raise ValueError("scenarios 必须是非空数组")
        if len(raw_scenarios) > 32:
            raise ValueError("一次最多允许 32 个 detailed-kernel NSYS 场景")
        scenarios: list[dict[str, int]] = []
        seen: set[tuple[int, int, int]] = set()
        for index, raw in enumerate(raw_scenarios):
            if not isinstance(raw, dict):
                raise ValueError(f"scenario[{index}] 必须是 object")
            current = {
                "batch_size": int(raw.get("batch_size") or 0),
                "context_len": int(raw.get("context_len") or 0),
                "decode_len": int(raw.get("decode_len") or 0),
            }
            if min(current.values()) <= 0:
                raise ValueError(
                    f"scenario[{index}] BS/context/decode 必须为正整数"
                )
            required_length = current["context_len"] + current["decode_len"]
            if (
                model.max_position_embeddings
                and required_length > model.max_position_embeddings
            ):
                raise ValueError(
                    f"scenario[{index}] 长度 {required_length} 超过模型上限 "
                    f"{model.max_position_embeddings}"
                )
            key = (
                current["batch_size"],
                current["context_len"],
                current["decode_len"],
            )
            if key in seen:
                raise ValueError(f"scenarios 包含重复场景：{key}")
            seen.add(key)
            scenarios.append(current)

        requested_gpus = [int(value) for value in arguments.get("gpus") or []]
        if not requested_gpus:
            requested_gpus = snapshot.least_busy_gpu_ids(1)
        invalid_gpus = [
            gpu for gpu in requested_gpus if gpu not in set(snapshot.all_gpu_ids)
        ]
        if invalid_gpus:
            raise ValueError(f"请求了不存在的 GPU：{invalid_gpus}")
        if not requested_gpus:
            raise ValueError("没有发现可用于 NSYS 的 GPU")
        warmup_iters = int(arguments.get("warmup_iters") or 1)
        profile_iters = int(arguments.get("profile_iters") or 3)
        if not 0 <= warmup_iters <= 20:
            raise ValueError("warmup_iters 必须在 0..20")
        if not 1 <= profile_iters <= 20:
            raise ValueError("profile_iters 必须在 1..20")

        timestamp = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S_%f")
        safe_model = "".join(
            character if character.isalnum() else "-"
            for character in model.path.name
        ).strip("-").lower()
        result_dir = (
            self.results_root
            / f"detailed_kernel_{timestamp}_{safe_model}"
        ).resolve()
        request = DetailedNsysRequest(
            python=Path(sys.executable).expanduser().absolute(),
            script=self.skill.root / "scripts" / "profile_detailed_kernels.py",
            model_root=self.model_root,
            model_dir=model.path,
            result_dir=result_dir,
            scenarios=tuple(scenarios),
            gpus=tuple(requested_gpus),
            warmup_iters=warmup_iters,
            profile_iters=profile_iters,
            export_perfetto=bool(arguments.get("export_perfetto", False)),
        )
        return ToolResult(observation=request.describe(), data=request)

    def _prefill_probe_status(self, plan: ExperimentPlan) -> str:
        if plan.matrix.include_decode1_prefill_probe:
            return (
                "已启用 decode=1 prefill probe；benchmark 会额外采集 "
                f"output_lens={plan.matrix.output_lens}，后续可生成 prefill_roofline.svg。"
            )
        if should_offer_decode1_prefill_probe(plan):
            return (
                "当前端到端 benchmark 未包含 decode=1；只能生成混合/Decode proxy，"
                "不能可靠生成 prefill Roofline。"
            )
        return "当前计划不需要额外 decode=1 prefill probe。"

    def _maybe_offer_decode1_prefill_probe(
        self, plan: ExperimentPlan
    ) -> ExperimentPlan | None:
        if not should_offer_decode1_prefill_probe(plan):
            return plan
        self._print_thinking(
            "Agent guard: 当前端到端 benchmark 没有包含 decode=1。\n"
            "如果后续想把 prefill 和 decode 的 Roofline 分开画，建议额外补测 "
            "decode=1 作为 prefill/首 token proxy。\n"
            "这会把每个 BS/context 多增加一个场景，但不改变你指定的长 decode 场景。"
        )
        approval = self._read_user("是否将 decode=1 加入本次 benchmark 矩阵？[y/N] ")
        if approval is None:
            return None
        if not _yes(approval, default=False):
            return plan
        output_lens = sorted({*plan.matrix.output_lens, 1})
        plan.matrix = plan.matrix.model_copy(
            update={
                "output_lens": output_lens,
                "include_decode1_prefill_probe": True,
            }
        )
        if plan.analysis.trend_decode not in output_lens:
            plan.analysis = plan.analysis.model_copy(
                update={"trend_decode": output_lens[0]}
            )
        return plan

    def run(self, initial_objective: str | None = None) -> int:
        snapshot = discover_environment(self.model_root)
        print(
            f"TestAgent 已启动：发现 {len(snapshot.models)} 个模型、"
            f"{len(snapshot.gpus)} 张 GPU。每次规划前会刷新 nvidia-smi；输入 /help 查看命令。",
            file=self.output,
        )
        for warning in snapshot.warnings:
            print(f"环境提示：{warning}", file=self.output)

        conversation: list[dict[str, str]] = []
        if initial_objective:
            conversation.append({"role": "user", "content": initial_objective.strip()})
        else:
            first = self._read_user("用户> ")
            if first is None:
                return 0
            conversation.append({"role": "user", "content": first})

        last_plan: ExperimentPlan | None = None
        last_run_dir: Path | None = None

        while True:
            latest = conversation[-1]["content"].strip()
            command = latest.lower()
            if command in {"/quit", "/exit", "退出"}:
                self._print_agent("已退出 TestAgent。")
                return 0
            if command == "/help":
                self._print_help()
                next_message = self._read_user("用户> ")
                if next_message is None:
                    return 0
                conversation.append({"role": "user", "content": next_message})
                continue
            if command == "/api":
                print(f"当前 API：{self.settings.public_summary()}", file=self.output)
                next_message = self._read_user("用户> ")
                if next_message is None:
                    return 0
                conversation.append({"role": "user", "content": next_message})
                continue
            if command == "/changeapi":
                if not self._change_api_settings():
                    print("API 配置未修改。", file=self.output)
                next_message = self._read_user("用户> ")
                if next_message is None:
                    return 0
                conversation.append({"role": "user", "content": next_message})
                continue
            if command == "/skill":
                self._print_skill()
                next_message = self._read_user("用户> ")
                if next_message is None:
                    return 0
                conversation.append({"role": "user", "content": next_message})
                continue
            if command == "/tool":
                self._print_tools()
                next_message = self._read_user("用户> ")
                if next_message is None:
                    return 0
                conversation.append({"role": "user", "content": next_message})
                continue
            if command in {"/workspace", "/workdir", "/progress"}:
                observation = self._inspect_workspace()
                self._print_thinking(
                    "Action: InspectWorkspace[runs/results]\n"
                    f"Observation: {observation}"
                )
                conversation.append({"role": "observation", "content": observation})
                next_message = self._read_user("用户> ")
                if next_message is None:
                    return 0
                conversation.append({"role": "user", "content": next_message})
                continue
            if command == "/ui" or command.startswith("/ui "):
                target = command.removeprefix("/ui").strip()
                observation = self._launch_analysis_ui(target)
                self._print_thinking(
                    "Action: LaunchAnalysisUI[interactive plotting UI]\n"
                    f"Observation: {observation}"
                )
                conversation.append({"role": "observation", "content": observation})
                next_message = self._read_user("用户> ")
                if next_message is None:
                    return 0
                conversation.append({"role": "user", "content": next_message})
                continue
            if command == "/models":
                for model in snapshot.models:
                    print(f"- {model.model_id}: {model.architectures}", file=self.output)
                next_message = self._read_user("用户> ")
                if next_message is None:
                    return 0
                conversation.append({"role": "user", "content": next_message})
                continue
            if command == "/gpus":
                snapshot = discover_environment(self.model_root)
                for gpu in snapshot.gpus:
                    status = "空闲" if gpu.idle else "繁忙"
                    print(
                        f"- GPU {gpu.gpu} {gpu.name}: {status}, "
                        f"memory={gpu.memory_used_mib}/{gpu.memory_total_mib} MiB, "
                        f"util={gpu.utilization_pct}%",
                        file=self.output,
                    )
                next_message = self._read_user("用户> ")
                if next_message is None:
                    return 0
                conversation.append({"role": "user", "content": next_message})
                continue
            if nsys_request_needs_scope(latest):
                clarification = nsys_capability_menu()
                self._print_agent(clarification)
                conversation.append({
                    "role": "assistant",
                    "content": clarification,
                })
                next_message = self._read_user("用户> ")
                if next_message is None:
                    return 0
                conversation.append({"role": "user", "content": next_message})
                continue

            snapshot = discover_environment(self.model_root)
            tool_executor = self._build_tool_executor(
                snapshot,
                last_plan=last_plan,
                last_run_dir=last_run_dir,
            )
            try:
                decision, message_streamed = self._streaming_decision(
                    conversation,
                    snapshot,
                    tool_executor.catalog(),
                )
            except LLMAPIError as error:
                self._print_agent(
                    f"本轮 LLM 决策失败：{error}。本地结果没有被删除，"
                    "你可以重试或输入新的任务。"
                )
                next_message = self._read_user("用户> ")
                if next_message is None:
                    return 1
                conversation.append({"role": "user", "content": next_message})
                continue
            self._print_decision(
                decision, message_streamed=message_streamed
            )
            conversation.append({
                "role": "assistant",
                "content": decision.model_dump_json(exclude_none=True),
            })

            if decision.action in {"ask_user", "answer"}:
                next_message = self._read_user("用户> ")
                if next_message is None:
                    return 0
                conversation.append({"role": "user", "content": next_message})
                continue

            plan: ExperimentPlan | None = None
            if decision.action == "tool_call":
                try:
                    tool_result = tool_executor.execute(
                        decision.tool_name or "",
                        decision.arguments,
                    )
                except ToolExecutionError as error:
                    if decision.tool_name == "ProposeExperimentPlan":
                        feedback = tool_call_plan_guard_feedback(error)
                    else:
                        feedback = f"本地工具校验拒绝了该调用：{error}。请重新选择工具或修正参数。"
                    self._print_thinking(f"Agent guard: {feedback}")
                    conversation.append({"role": "guard", "content": feedback})
                    continue
                if isinstance(tool_result.data, DetailedNsysRequest):
                    request = tool_result.data
                    self._print_thinking(
                        f"Observation: {tool_result.observation}\n\n"
                        "Agent guard: 这是独立 NSYS GPU 采集；"
                        "只有下面确认通过后才会启动模型和 profiler。"
                    )
                    approval = self._read_user(
                        "确认执行以上 detailed-kernel NSYS 场景？[y/N] "
                    )
                    if approval is None:
                        return 0
                    if not _yes(approval, default=False):
                        conversation.append({
                            "role": "observation",
                            "content": (
                                f"{tool_result.observation}\n"
                                "用户未批准执行 NSYS；没有启动 profiler。"
                            ),
                        })
                        next_message = self._read_user("用户> ")
                        if next_message is None:
                            return 0
                        conversation.append({"role": "user", "content": next_message})
                        continue
                    self._print_thinking(
                        "Action: ProfileDetailedKernels[confirmed]\n"
                        "独立 NSYS 采集已获用户确认，开始执行。"
                    )
                    try:
                        with self._thinking_stream():
                            returncode = run_detailed_nsys_request(request)
                    except Exception as error:
                        returncode = 1
                        self._print_thinking(
                            f"Observation: NSYS 执行器异常："
                            f"{type(error).__name__}: {error}"
                        )
                    if returncode == 0:
                        try:
                            evidence = analyze_nsys_kernels(
                                scripts_root=self.skill.root / "scripts",
                                results_root=self.results_root,
                                result_dir=request.result_dir,
                                top_n=10,
                                export_perfetto=False,
                            )
                        except Exception as error:
                            evidence = (
                                f"NSYS collection exited 0, but result summary failed: "
                                f"{error}\nResult: {request.result_dir}"
                            )
                    else:
                        evidence = (
                            f"Independent detailed-kernel NSYS failed with "
                            f"exit_code={returncode}.\nResult: {request.result_dir}\n"
                            f"{_detailed_nsys_failure_summary(request.result_dir)}"
                        )
                    self._print_thinking(f"Observation: {evidence}")
                    conversation.append({
                        "role": "observation",
                        "content": evidence,
                    })
                    if returncode == 0:
                        completion_message = (
                            "独立 NSYS kernel 采集和清单分析已完成。\n"
                            f"结果目录：{request.result_dir}\n"
                            f"报告：{request.result_dir / 'kernel_analysis' / 'kernel_inventory_report.md'}\n"
                            f"Attention/MLP/LM Head 模块："
                            f"{request.result_dir / 'kernel_analysis' / 'module_scenarios.csv'}\n"
                            f"逻辑算子与子 Kernel："
                            f"{request.result_dir / 'kernel_analysis' / 'logical_operator_kernels.csv'}\n"
                            f"NCU 候选：{request.result_dir / 'kernel_analysis' / 'kernel_recommendations.csv'}"
                        )
                    else:
                        completion_message = (
                            f"独立 NSYS kernel 矩阵未全部完成，exit_code={returncode}。\n"
                            f"诊断结果保留在：{request.result_dir}\n"
                            f"{_detailed_nsys_failure_summary(request.result_dir)}"
                        )
                    self._print_agent(completion_message)
                    conversation.append({
                        "role": "assistant",
                        "content": completion_message,
                    })
                    next_message = self._read_user("用户> ")
                    if next_message is None:
                        return int(returncode != 0)
                    conversation.append({"role": "user", "content": next_message})
                    continue
                if isinstance(tool_result.data, LogicalOperatorNcuRequest):
                    request = tool_result.data
                    self._print_thinking(
                        f"Observation: {tool_result.observation}\n\n"
                        "Agent guard: 这是高开销 NCU replay；"
                        "确认后会按同一逻辑调用点逐场景采集实际 Kernel。"
                    )
                    approval = self._read_user(
                        "确认对该逻辑算子和全部场景执行 NCU replay？[y/N] "
                    )
                    if approval is None:
                        return 0
                    if not _yes(approval, default=False):
                        conversation.append({
                            "role": "observation",
                            "content": (
                                f"{tool_result.observation}\n"
                                "用户未批准执行逻辑算子 NCU；没有启动 profiler。"
                            ),
                        })
                        next_message = self._read_user("用户> ")
                        if next_message is None:
                            return 0
                        conversation.append({"role": "user", "content": next_message})
                        continue
                    self._print_thinking(
                        "Action: ProfileLogicalOperator[confirmed]\n"
                        "逻辑算子 NCU 已获用户确认，开始执行。"
                    )
                    try:
                        with self._thinking_stream():
                            returncode = run_logical_operator_ncu_request(request)
                    except Exception as error:
                        returncode = 1
                        self._print_thinking(
                            f"Observation: 逻辑算子 NCU 执行器异常："
                            f"{type(error).__name__}: {error}"
                        )
                    analysis_ok = False
                    analysis_detail = ""
                    if returncode == 0:
                        analysis_ok, analysis_detail = (
                            self._run_selected_kernel_ncu_analysis(
                                request.result_dir
                            )
                        )
                    result_observation = (
                        f"Logical-operator NCU finished with exit_code={returncode}.\n"
                        f"Logical operator: {request.logical_operator}\n"
                        f"Result root: {request.result_dir / 'kernel_ncu'}\n"
                        f"Automatic four-section analysis: "
                        f"{'completed' if analysis_ok else analysis_detail or 'not run'}\n"
                        "The NVTX call site is fixed; concrete kernel names may "
                        "differ by scenario. NCU replay duration is not serving latency."
                    )
                    self._print_thinking(f"Observation: {result_observation}")
                    conversation.append({
                        "role": "observation",
                        "content": result_observation,
                    })
                    if returncode == 0:
                        completion_message = (
                            "逻辑算子 NCU 测试已完成，并已生成中文四部分硬件分析。\n"
                            f"逻辑算子：{request.logical_operator}（代表层 "
                            f"{request.layer_index}）\n"
                            f"结果目录：{request.result_dir / 'kernel_ncu'}\n"
                            f"分析报告：{request.result_dir / 'kernel_ncu' / 'analysis' / 'selected_kernel_analysis.md'}\n"
                            "每个场景实际命中的 Kernel 保存在 "
                            "`logical_operator_metrics.csv` 和 raw CSV 中；"
                            "逻辑 Batch、实际 scheduler forward 拆分及指标聚合口径"
                            "已写入汇总 CSV 和分析报告。"
                        )
                    else:
                        completion_message = (
                            f"逻辑算子 NCU 测试失败，exit_code={returncode}。\n"
                            f"日志和已有产物保留在：{request.result_dir / 'kernel_ncu'}"
                        )
                    self._print_agent(completion_message)
                    conversation.append({
                        "role": "assistant",
                        "content": completion_message,
                    })
                    next_message = self._read_user("用户> ")
                    if next_message is None:
                        return int(returncode != 0)
                    conversation.append({"role": "user", "content": next_message})
                    continue
                if isinstance(tool_result.data, KernelNcuRequest):
                    request = tool_result.data
                    self._print_thinking(
                        f"Observation: {tool_result.observation}\n\n"
                        "Agent guard: 这是高开销 NCU kernel replay；"
                        "只有下面确认通过后才会正式启动。"
                    )
                    approval = self._read_user(
                        "确认对所选 kernel 和场景执行 NCU replay？[y/N] "
                    )
                    if approval is None:
                        return 0
                    if not _yes(approval, default=False):
                        conversation.append({
                            "role": "observation",
                            "content": (
                                f"{tool_result.observation}\n"
                                "用户未批准执行 NCU；没有启动 profiler。"
                            ),
                        })
                        next_message = self._read_user("用户> ")
                        if next_message is None:
                            return 0
                        conversation.append({"role": "user", "content": next_message})
                        continue
                    self._print_thinking(
                        "Action: ProfileSelectedKernel[confirmed]\n"
                        "NCU replay 已获用户确认，开始执行。"
                    )
                    try:
                        with self._thinking_stream():
                            returncode = run_kernel_ncu_request(request)
                    except Exception as error:
                        returncode = 1
                        self._print_thinking(
                            f"Observation: NCU 执行器异常："
                            f"{type(error).__name__}: {error}"
                        )
                    analysis_ok = False
                    analysis_detail = ""
                    if returncode == 0:
                        analysis_ok, analysis_detail = (
                            self._run_selected_kernel_ncu_analysis(
                                request.result_dir
                            )
                        )
                    result_observation = (
                        f"Selected-kernel NCU finished with exit_code={returncode}.\n"
                        f"Result root: {request.result_dir / 'kernel_ncu'}\n"
                        f"Automatic four-section analysis: "
                        f"{'completed' if analysis_ok else analysis_detail or 'not run'}\n"
                        "Use selected_kernel_summary.csv and selected_kernel_metrics.csv; "
                        "do not interpret NCU replay duration as serving latency."
                    )
                    self._print_thinking(f"Observation: {result_observation}")
                    conversation.append({
                        "role": "observation",
                        "content": result_observation,
                    })
                    analysis_dir = request.result_dir / "kernel_ncu" / "analysis"
                    if returncode == 0:
                        completion_message = (
                            "NCU 测试已完成，并已生成用户可读输出。\n"
                            f"结果目录：{request.result_dir / 'kernel_ncu'}\n"
                            + (
                                f"四类硬件分析：{analysis_dir / 'selected_kernel_analysis.md'}\n"
                                f"重点指标：{analysis_dir / 'selected_kernel_hardware_summary.csv'}\n"
                                f"图表：{analysis_dir / 'selected_kernel_hardware_overview.svg'}"
                                if analysis_ok
                                else (
                                    "NCU 原始报告完整，但自动分析未成功："
                                    f"{analysis_detail}"
                                )
                            )
                        )
                    else:
                        completion_message = (
                            f"NCU 测试失败，exit_code={returncode}。\n"
                            f"日志和已有产物保留在：{request.result_dir / 'kernel_ncu'}"
                        )
                    self._print_agent(completion_message)
                    conversation.append({
                        "role": "assistant",
                        "content": completion_message,
                    })
                    next_message = self._read_user("用户> ")
                    if next_message is None:
                        return int(returncode != 0)
                    conversation.append({"role": "user", "content": next_message})
                    continue
                if (
                    isinstance(tool_result.data, dict)
                    and tool_result.data.get("interpret_latest_run")
                    and last_plan is not None
                    and last_run_dir is not None
                ):
                    self._print_thinking("Observation: 已读取最近一次 run 的验证证据。")
                    try:
                        interpretation, summary_streamed = (
                            self._streaming_interpretation(
                                tool_result.observation
                            )
                        )
                    except LLMAPIError:
                        self._print_thinking(
                            f"LLM 结果解读失败。确定性报告仍可用："
                            f"{last_run_dir / 'report.md'}"
                        )
                    else:
                        self._print_interpretation(
                            interpretation,
                            summary_streamed=summary_streamed,
                        )
                        conversation.append({
                            "role": "assistant",
                            "content": interpretation.model_dump_json(exclude_none=True),
                        })
                        persist_conversation(last_run_dir, conversation)
                    next_message = self._read_user("用户> ")
                    if next_message is None:
                        return 0
                    conversation.append({"role": "user", "content": next_message})
                    continue
                if isinstance(tool_result.data, ExperimentPlan):
                    plan = tool_result.data
                    maybe_plan = self._maybe_offer_decode1_prefill_probe(plan)
                    if maybe_plan is None:
                        return 0
                    plan = maybe_plan
                    plan_observation = format_plan(plan)
                    self._print_thinking(
                        f"Observation: {plan_observation}\n\n"
                        f"Agent guard: {self._prefill_probe_status(plan)}\n\n"
                        f"Action: PreflightDryRun[{plan.run_id}]"
                    )
                    conversation.append({
                        "role": "observation",
                        "content": f"{plan_observation}\n{self._prefill_probe_status(plan)}",
                    })
                else:
                    self._print_thinking(f"Observation: {tool_result.observation}")
                    conversation.append({"role": "observation", "content": tool_result.observation})
                    continue
            elif decision.action in {"inspect_workspace", "launch_analysis_ui"}:
                legacy_tool = (
                    "InspectWorkspace"
                    if decision.action == "inspect_workspace"
                    else "LaunchAnalysisUI"
                )
                try:
                    tool_result = tool_executor.execute(legacy_tool, {})
                except ToolExecutionError as error:
                    feedback = f"本地工具校验拒绝了该调用：{error}。请重新选择工具或修正参数。"
                    self._print_thinking(f"Agent guard: {feedback}")
                    conversation.append({"role": "guard", "content": feedback})
                    continue
                self._print_thinking(f"Observation: {tool_result.observation}")
                conversation.append({"role": "observation", "content": tool_result.observation})
                continue
            else:
                try:
                    plan = build_plan_from_decision(
                        decision,
                        snapshot,
                        planner_model=self.settings.model,
                        results_root=self.results_root,
                    )
                except ValueError as error:
                    feedback = tool_call_plan_guard_feedback(error)
                    self._print_thinking(f"Agent guard: {feedback}")
                    conversation.append({"role": "guard", "content": feedback})
                    continue

                maybe_plan = self._maybe_offer_decode1_prefill_probe(plan)
                if maybe_plan is None:
                    return 0
                plan = maybe_plan
                self._print_thinking(
                    f"{format_plan(plan)}\n\n"
                    f"Agent guard: {self._prefill_probe_status(plan)}\n\n"
                    f"Action: PreflightDryRun[{plan.run_id}]"
                )
            approval = self._read_user("允许先执行只读预检和 dry-run？[Y/n] ")
            if approval is None:
                return 0
            if not _yes(approval, default=True):
                revision = self._read_user("请说明希望如何修改计划（直接回车则退出）：")
                if not revision:
                    return 0
                conversation.append({"role": "user", "content": revision})
                continue

            busy_warning = self._selected_gpu_busy_warning(plan, snapshot)
            if busy_warning:
                self._print_thinking(
                    "Observation: 当前计划选择的部分 GPU 已有占用。\n"
                    f"{busy_warning}"
                )
                risk_approval = self._read_user(
                    "这些 GPU 当前并非完全空闲。仍继续 preflight/dry-run？[y/N] "
                )
                if risk_approval is None:
                    return 0
                if not _yes(risk_approval, default=False):
                    revision = self._read_user(
                        "请说明希望如何调整 GPU 或实验计划（直接回车则回到新的交互）："
                    )
                    if revision:
                        conversation.append({"role": "user", "content": revision})
                        continue
                    next_message = self._read_user("用户> ")
                    if next_message is None:
                        return 0
                    conversation.append({"role": "user", "content": next_message})
                    continue

            run_dir = self.runs_root / plan.run_id
            last_plan = plan
            last_run_dir = run_dir
            persist_conversation(run_dir, conversation)
            executor = AgentExecutor(plan, run_dir, self.adapter)
            with self._thinking_stream():
                result = executor.run(execute=False)
            if result:
                message = (
                    f"dry-run 未通过，已保留报告：{run_dir / 'report.md'}。"
                    "你可以调整目标、换模型/GPU，或让我分析失败原因。"
                )
                self._print_thinking(f"Observation: {message}")
                conversation.append({"role": "observation", "content": message})
                persist_conversation(run_dir, conversation)
                next_message = self._read_user("用户> ")
                if next_message is None:
                    return result
                conversation.append({"role": "user", "content": next_message})
                continue
            self._print_thinking(
                f"Observation: preflight + dry-run 已通过；计划文件 {run_dir / 'plan.json'}。",
            )
            conversation.append({
                "role": "observation",
                "content": (
                    f"preflight + dry-run 已通过；run={run_dir}；"
                    f"plan={run_dir / 'plan.json'}。"
                ),
            })
            formal = self._read_user(
                "预检和 dry-run 已通过。现在开始正式 GPU 采集、验证和分析？[y/N] "
            )
            if formal is None or not _yes(formal, default=False):
                self._print_thinking(
                    f"已保留计划：{run_dir / 'plan.json'}。需要时可执行 "
                    f"{sys.executable} -m testagent run "
                    f"{run_dir / 'plan.json'} --execute"
                )
                message = (
                    f"dry-run 已通过但未启动正式实验；计划文件：{run_dir / 'plan.json'}。"
                )
                conversation.append({"role": "observation", "content": message})
                persist_conversation(run_dir, conversation)
                next_message = self._read_user("用户> ")
                if next_message is None:
                    return 0
                conversation.append({"role": "user", "content": next_message})
                continue
            self._print_thinking(f"Action: ExecuteExperiment[{plan.run_id}]")
            with self._thinking_stream():
                result = executor.run(execute=True)
            if result:
                message = (
                    f"刚刚的实验没有完整完成，run={run_dir}，报告={run_dir / 'report.md'}。"
                    "如果采集和验证已成功但分析失败，可以继续让我基于现有产物分析。"
                )
                self._print_thinking(f"Observation: {message}")
                conversation.append({"role": "observation", "content": message})
                persist_conversation(run_dir, conversation)
                next_message = self._read_user("用户> ")
                if next_message is None:
                    return result
                conversation.append({"role": "user", "content": next_message})
                continue
            self._print_thinking(
                f"Observation: 实验、验证和确定性分析已完成；run={run_dir}。",
            )
            conversation.append({
                "role": "observation",
                "content": (
                    f"实验、验证和确定性分析已完成；run={run_dir}；"
                    f"report={run_dir / 'report.md'}；results={plan.results_root}。"
                ),
            })
            self._print_thinking(f"Action: InterpretResults[{plan.run_id}]")
            evidence = collect_run_evidence(plan, run_dir, self.adapter)
            interpretation_result: RunInterpretation | None = None
            try:
                interpretation_result, summary_streamed = (
                    self._streaming_interpretation(evidence)
                )
            except LLMAPIError:
                self._print_thinking(
                    f"GPU 实验已经完成并保存，但 LLM 结果解读失败。"
                    f"确定性报告仍可用：{run_dir / 'report.md'}"
                )
            else:
                self._print_interpretation(
                    interpretation_result,
                    summary_streamed=summary_streamed,
                )
                conversation.append({
                    "role": "assistant",
                    "content": interpretation_result.model_dump_json(exclude_none=True),
                })
            persist_conversation(run_dir, conversation)
            next_message = self._read_follow_up(interpretation_result)
            if next_message is None:
                return 0
            conversation.append({"role": "user", "content": next_message})
            continue

    def _read_user(self, prompt: str) -> str | None:
        # A Thinking/Observation box is internal trace, not the Agent's
        # user-facing turn. Never hand control back to the user without a
        # visible Agent reply after such a trace.
        if self._agent_reply_required:
            self._print_agent(self._agent_reply_fallback)
        try:
            return self.input_fn(prompt).strip()
        except EOFError:
            return None

    def _print_help(self) -> None:
        print(
            "命令：\n"
            "/models     查看发现的本地模型\n"
            "/gpus       刷新并查看 GPU 显存/利用率状态\n"
            "/API        查看当前 LLM API 模型和端点\n"
            "/changeapi  修改当前进程内的 API key、模型或端点\n"
            "/skill      查看当前 Skill\n"
            "/tool       查看当前 Agent 可调用的受控工具\n"
            "/workspace  扫描项目文件和 runs/results，总结已完成工作\n"
            "/ui         启动交互式绘图 UI；读取 TestAgent 结果\n"
            "/help       查看帮助\n"
            "/quit       退出",
            file=self.output,
        )

    def _change_api_settings(self) -> bool:
        print(f"当前 API：{self.settings.public_summary()}", file=self.output)
        model = self._read_user(
            f"新模型名（留空保持 {self.settings.model}）："
        )
        if model is None:
            return False
        base_url = self._read_user(
            f"新 Base URL（留空保持 {self.settings.base_url or '默认端点'}）："
        )
        if base_url is None:
            return False
        api_key = self._read_user("新 API Key（留空保持当前 key，输入不会写入文件）：")
        if api_key is None:
            return False

        selected_model = model or self.settings.model
        selected_base_url = base_url or self.settings.base_url
        selected_key = api_key or self.settings.api_key
        self.settings = APISettings(
            api_key=selected_key,
            model=selected_model,
            base_url=selected_base_url,
        )
        self.reasoner = OpenAIReasoner(self.settings, self.skill.root)
        print(f"API 已更新：{self.settings.public_summary()}", file=self.output)
        return True

    def _print_skill(self) -> None:
        print(
            f"当前 Skill：{self.skill.name}\n"
            f"描述：{self.skill.description}\n"
            f"目录：{self.skill.root}",
            file=self.output,
        )

    def _print_tools(self) -> None:
        scripts = self.adapter.scripts
        print(
            "当前 LLM 可选择的受控工具：\n"
            "- InspectWorkspace: 扫描项目文件和 runs/results；可按文件名定位模型源码\n"
            "- AnalyzeModelSource: 静态分析模型源码的结构、层级、语义算子和理论 shape，"
            "输出到 results/model\n"
            "- LaunchAnalysisUI: 启动包内交互式绘图 UI，让用户自主选择图像\n"
            "- ProfileDetailedKernels: 独立采集 whole-inference NSYS Timeline，"
            "用 NVTX 划分 Attention/MLP/LM Head，统计全部逻辑算子和 CUDA kernel\n"
            "- AnalyzeNsysKernels: 重新解析已有独立 detailed-kernel NSYS 结果，不运行模型\n"
            "- ProfileSelectedKernel: 用户选定 kernel 和场景后创建 NCU 请求；"
            "按 BS 分组在多张 GPU 间并行，二次确认后执行\n"
            "- ProfileLogicalOperator: 用代表层 NVTX 锁定同一 qkv/attention/o_proj/"
            "gate_up/activation/down_proj/lm_head 调用点，跨场景自动采集实际 Kernel；"
            "按 BS 分组在多张 GPU 间并行\n"
            "- ProposeExperimentPlan: 生成并本地校验 ExperimentPlan，不直接执行 GPU 实验；"
            "端到端 Roofline 可用 include_decode1_prefill_probe 补测 decode=1 prefill proxy\n"
            "- InterpretLatestRun: 读取最近一次 run 的验证证据并交给 LLM 解释\n"
            "\n底层确定性执行能力：\n"
            f"- EnvironmentDiscovery: 发现模型和 GPU 状态，代码在 testagent/environment.py\n"
            f"- ProposePlan: 生成并校验 ExperimentPlan，代码在 testagent/chat.py 和 testagent/models.py\n"
            f"- Preflight: 只读预检，脚本 {scripts / 'preflight.py'}\n"
            f"- Smoke: 最小生成测试，脚本 {scripts / 'smoke_vllm.py'}\n"
            f"- Benchmark: 端到端 CUDA Graph benchmark，脚本 {scripts / 'benchmark_all_models.py'}\n"
            f"- HostGPU: Host/GPU NSYS 分解，脚本 {scripts / 'profile_host_gpu.py'}\n"
            f"- ModuleNSYS: Attention/MLP/LM Head 与 dense/MoE 模块级 NSYS，"
            f"脚本 {scripts / 'profile_modules.py'}\n"
            f"- DetailedKernelNSYS: 独立 whole-inference kernel NSYS，脚本 "
            f"{scripts / 'profile_detailed_kernels.py'}\n"
            f"- SelectedKernelNCU: 用户选定 kernel 的多场景 NCU，脚本 "
            f"{scripts / 'profile_ncu_kernel.py'}\n"
            f"- StrictNCU: dense/MoE metadata 校验的 NCU profiling，脚本 {scripts / 'profile_ncu_strict_phases.py'}\n"
            "- MoEStageAliases: moe-benchmark/moe-host-gpu/moe-module-nsys/moe-strict-ncu 会映射到对应采集脚本\n"
            f"- ValidateResults: validity gate，脚本 {scripts / 'validate_results.py'}\n"
            f"- AnalyzeResults: benchmark/host/module/strict-ncu 分析，脚本 {scripts / 'model_analysis.py'}, "
            f"{scripts / 'host_gpu_analysis.py'}, {scripts / 'module_analysis.py'}, "
            f"{scripts / 'strict_ncu_analysis.py'}\n"
            "- InterpretResults: LLM 只基于已验证文本证据解释结果",
            file=self.output,
        )

    def _selected_gpu_busy_warning(
        self,
        plan: ExperimentPlan,
        snapshot: EnvironmentSnapshot,
    ) -> str:
        by_id = {gpu.gpu: gpu for gpu in snapshot.gpus}
        lines = []
        for gpu_id in plan.controls.gpus:
            gpu = by_id.get(gpu_id)
            if gpu is None:
                lines.append(f"- GPU {gpu_id}: 当前 nvidia-smi 未发现该 GPU")
                continue
            memory_ratio = gpu.memory_used_mib / max(gpu.memory_total_mib, 1)
            if gpu.memory_used_mib > 1024 or gpu.utilization_pct > 10:
                lines.append(
                    f"- GPU {gpu.gpu} {gpu.name}: "
                    f"memory={gpu.memory_used_mib}/{gpu.memory_total_mib} MiB "
                    f"({memory_ratio:.1%}), util={gpu.utilization_pct}%"
                )
        return "\n".join(lines)

    def _inspect_workspace(self) -> str:
        return summarize_workspace(
            runs_root=self.runs_root,
            results_root=self.results_root,
        )

    def _launch_analysis_ui(self, target: str) -> str:
        results_root = self.results_root
        try:
            launched = launch_interactive_analysis_ui(
                results_root=results_root,
                log_dir=self.runs_root / "_tool_logs",
            )
        except Exception as error:
            return f"启动交互式分析 UI 失败：{error}"
        return (
            "交互式分析 UI 已启动。\n"
            f"url={launched.url}\n"
            f"pid={launched.pid}\n"
            f"results_root={launched.results_root}\n"
            f"log={launched.log_path}"
        )

    def _launch_analysis_ui_for_results(self, results_root: Path) -> str:
        try:
            launched = launch_interactive_analysis_ui(
                results_root=results_root,
                log_dir=self.runs_root / "_tool_logs",
            )
        except Exception as error:
            return f"启动交互式分析 UI 失败：{error}"
        return (
            "交互式分析 UI 已启动。\n"
            f"url={launched.url}\n"
            f"pid={launched.pid}\n"
            f"results_root={launched.results_root}\n"
            f"log={launched.log_path}"
        )

    def _run_selected_kernel_ncu_analysis(
        self, result_dir: Path
    ) -> tuple[bool, str]:
        script = self.skill.root / "scripts" / "analyze_kernel_ncu.py"
        if not script.is_file():
            return False, f"缺少分析程序：{script}"
        try:
            completed = subprocess.run(
                [
                    sys.executable,
                    str(script),
                    "--result-dir",
                    str(result_dir),
                ],
                text=True,
                capture_output=True,
                check=False,
            )
        except OSError as error:
            return False, f"无法启动分析程序：{error}"
        if completed.returncode == 0:
            return True, str(result_dir / "kernel_ncu" / "analysis")
        detail = (completed.stderr or completed.stdout).strip()
        return (
            False,
            f"exit_code={completed.returncode}; {detail[-1000:] or '没有错误输出'}",
        )

    def _print_interpretation(
        self,
        result: RunInterpretation,
        *,
        summary_streamed: bool = False,
    ) -> None:
        self._ensure_ui_next_action_if_supported(result)
        if not summary_streamed:
            self._print_thinking(
                "Thought: 我已收到工具产物和验证结果，下面只基于这些证据总结。\n"
                f"Action: SummarizeResult[{result.summary[:40]}...]"
            )
            self._print_agent(result.summary)
        if result.evidence:
            print("证据：", file=self.output)
            for item in result.evidence:
                print(f"- {item}", file=self.output)
        if result.caveats:
            print("限制：", file=self.output)
            for item in result.caveats:
                print(f"- {item}", file=self.output)
        if result.next_actions:
            print("建议的下一步：", file=self.output)
            for index, action in enumerate(result.next_actions, start=1):
                tool = f"（工具：{action.tool_name}）" if action.tool_name else ""
                print(f"{index}. {action.description}{tool}", file=self.output)
        if result.follow_up:
            print(f"兼容 follow_up：{result.follow_up}", file=self.output)

    def _ensure_ui_next_action_if_supported(self, result: RunInterpretation) -> None:
        if any(action.tool_name == "LaunchAnalysisUI" for action in result.next_actions):
            return
        if not self._has_visualizable_interpretation_evidence(result):
            return
        result.next_actions.insert(0, SuggestedNextAction(
            kind="tool",
            description="打开交互式绘图 UI，查看本次结果的吞吐、延迟、Host/GPU 分解和 Roofline 图。",
            tool_name="LaunchAnalysisUI",
            arguments={"results_scope": "latest_run"},
        ))

    @staticmethod
    def _has_visualizable_interpretation_evidence(result: RunInterpretation) -> bool:
        text = "\n".join([result.summary, *result.evidence, *result.caveats]).lower()
        if any(marker in text for marker in (
            "no performance data",
            "没有数据",
            "没有性能数据",
            "未采集",
            "no collection",
            "failed at preflight",
            "preflight failed",
            "dry-run 未通过",
        )):
            return False
        has_valid_signal = any(marker in text for marker in (
            "usable_for_performance_conclusions=true",
            "status: valid",
            "validated",
            "验证通过",
            "validity gate 通过",
        ))
        has_visual_artifact = any(marker in text for marker in (
            ".csv",
            ".svg",
            "summary.csv",
            "roofline",
            "host/gpu",
            "吞吐",
            "延迟",
        ))
        return has_valid_signal and has_visual_artifact

    def _print_decision(
        self,
        decision: ChatDecision,
        *,
        message_streamed: bool = False,
    ) -> None:
        if message_streamed:
            return
        thought = decision.thought or decision.rationale or decision.message
        lines = [f"Thought: {thought}"]
        if decision.action == "propose_plan":
            stages = ",".join(decision.stages)
            model = decision.model_id or "待定模型"
            lines.append(f"Action: ProposePlan[model={model}; stages={stages}]")
        elif decision.action == "tool_call":
            arguments = json.dumps(decision.arguments, ensure_ascii=False)
            lines.append(f"Action: ToolCall[{decision.tool_name or '未选择工具'}]")
            lines.append(f"Arguments: {arguments}")
        elif decision.action == "ask_user":
            lines.append("Action: AskUser[补充关键信息]")
        elif decision.action == "inspect_workspace":
            lines.append("Action: InspectWorkspace[runs/results]")
        elif decision.action == "launch_analysis_ui":
            lines.append("Action: LaunchAnalysisUI[interactive plotting UI]")
        else:
            lines.append("Action: Answer[无需运行实验]")
        self._print_thinking("\n".join(lines))
        self._print_agent(decision.message)

    def _read_follow_up(self, result: RunInterpretation | None) -> str | None:
        if result is not None:
            self._ensure_ui_next_action_if_supported(result)
        if result is not None and result.next_actions:
            prompt = (
                f"请选择要执行的建议编号（1-{len(result.next_actions)}），"
                "或直接输入新的任务/修改意见（回车则回到新的交互）："
            )
            answer = self._read_user(prompt)
            if answer is None:
                return None
            if not answer:
                print("好的，回到新的交互。", file=self.output)
                return self._read_user("用户> ")
            if _yes(answer, default=False):
                return self._next_message_from_action(result.next_actions[0])
            if answer.strip().isdigit():
                index = int(answer.strip())
                if 1 <= index <= len(result.next_actions):
                    return self._next_message_from_action(result.next_actions[index - 1])
                print(
                    f"没有第 {index} 个建议，请直接输入新的任务或修改意见。",
                    file=self.output,
                )
                return self._read_user("用户> ")
            if answer.strip().lower() in {"n", "no", "否", "不", "不用"}:
                print("好的，回到新的交互。", file=self.output)
                return self._read_user("用户> ")
            return answer
        if result is not None and result.follow_up:
            answer = self._read_user(
                "输入 1 执行兼容 follow_up，或直接输入新的任务/修改意见（回车则回到新的交互）："
            )
            if answer is None:
                return None
            if not answer:
                print("好的，回到新的交互。", file=self.output)
                return self._read_user("用户> ")
            if _yes(answer, default=False) or answer.strip() == "1":
                return result.follow_up
            if answer.strip().lower() in {"n", "no", "否", "不", "不用"}:
                print("好的，回到新的交互。", file=self.output)
                return self._read_user("用户> ")
            return answer
        return self._read_user("用户> ")

    @staticmethod
    def _next_message_from_action(action: SuggestedNextAction) -> str:
        if action.tool_name:
            arguments = json.dumps(action.arguments, ensure_ascii=False)
            return (
                f"请执行建议：{action.description}。"
                f"优先选择工具 {action.tool_name}，参数 {arguments}。"
            )
        return action.description
