"""Primary conversational Agent loop."""

from __future__ import annotations

import json
import shutil
import sys
import textwrap
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Iterator, TextIO

from .api import APISettings
from .environment import EnvironmentSnapshot, discover_environment
from .executor import AgentExecutor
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
from .tools import launch_interactive_analysis_ui, summarize_workspace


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
    if not stages or not BENCHMARK_STAGES.intersection(stages):
        raise ValueError("新的实证计划必须包含 benchmark 或 moe-benchmark")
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
    analysis = AnalysisConfig(
        trend_context=decision.trend_context or input_lens[0],
        trend_decode=decision.trend_decode or output_lens[0],
        context_trend_bs=decision.context_trend_bs or batches[0],
        peak_tflops=decision.peak_tflops or 312.0,
        memory_bandwidth_tb_s=decision.memory_bandwidth_tb_s or 2.0,
        dtype_bytes=decision.dtype_bytes or 2,
        close_threshold_pct=(
            decision.close_threshold_pct
            if decision.close_threshold_pct is not None
            else 10.0
        ),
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

    def _print_thinking(self, content: str) -> None:
        print(format_thinking_box(content), file=self.output)

    @contextmanager
    def _thinking_stream(self) -> Iterator[None]:
        stream = ThinkingStream(self.output)
        with redirect_stdout(stream), redirect_stderr(stream):
            try:
                yield
            finally:
                stream.close()

    def _build_tool_executor(
        self,
        snapshot: EnvironmentSnapshot,
        *,
        last_plan: ExperimentPlan | None,
        last_run_dir: Path | None,
    ) -> ToolExecutor:
        executor = ToolExecutor()
        executor.register(ToolSpec(
            name="InspectWorkspace",
            description="扫描 TestAgent 工作目录，汇总项目文件、runs、results、已完成测试和主要产物。",
            parameters={
                "type": "object",
                "properties": {
                    "max_items": {
                        "type": "integer",
                        "description": "每类最多返回多少条，默认 12。",
                    }
                },
                "additionalProperties": False,
            },
            handler=lambda arguments: ToolResult(
                observation=summarize_workspace(
                    runs_root=self.runs_root,
                    results_root=self.results_root,
                    max_items=int(arguments.get("max_items") or 12),
                )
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
            snapshot = discover_environment(self.model_root)
            tool_executor = self._build_tool_executor(
                snapshot,
                last_plan=last_plan,
                last_run_dir=last_run_dir,
            )
            try:
                decision = self.reasoner.decide(
                    conversation,
                    snapshot,
                    tools=tool_executor.catalog(),
                )
            except TypeError:
                decision = self.reasoner.decide(conversation, snapshot)
            self._print_decision(decision)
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
                if (
                    isinstance(tool_result.data, dict)
                    and tool_result.data.get("interpret_latest_run")
                    and last_plan is not None
                    and last_run_dir is not None
                ):
                    self._print_thinking("Observation: 已读取最近一次 run 的验证证据。")
                    try:
                        interpretation = self.reasoner.interpret(tool_result.observation)
                    except LLMAPIError:
                        self._print_thinking(
                            f"LLM 结果解读失败。确定性报告仍可用："
                            f"{last_run_dir / 'report.md'}"
                        )
                    else:
                        self._print_interpretation(interpretation)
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
                interpretation_result = self.reasoner.interpret(evidence)
            except LLMAPIError:
                self._print_thinking(
                    f"GPU 实验已经完成并保存，但 LLM 结果解读失败。"
                    f"确定性报告仍可用：{run_dir / 'report.md'}"
                )
            else:
                self._print_interpretation(interpretation_result)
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
            "- InspectWorkspace: 扫描项目文件和 runs/results，总结已完成测试、验证状态和主要产物\n"
            "- LaunchAnalysisUI: 启动包内交互式绘图 UI，让用户自主选择图像\n"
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
            f"- ModuleNSYS: dense/MoE 模块级 NSYS，脚本 {scripts / 'profile_modules.py'}\n"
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

    def _print_interpretation(self, result: RunInterpretation) -> None:
        self._ensure_ui_next_action_if_supported(result)
        self._print_thinking(
            "Thought: 我已收到工具产物和验证结果，下面只基于这些证据总结。\n"
            f"Action: SummarizeResult[{result.summary[:40]}...]"
        )
        print(f"Agent> {result.summary}", file=self.output)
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

    def _print_decision(self, decision: ChatDecision) -> None:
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
        print(f"Agent> {decision.message}", file=self.output)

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
