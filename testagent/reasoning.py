"""LLM reasoning boundary for conversational planning and interpretation."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Callable, TypeVar

from .api import APISettings
from .environment import EnvironmentSnapshot
from .models import ChatDecision, RunInterpretation


PLANNING_INSTRUCTIONS = """你是 TestAgent 的对话与推理组件，负责把用户的性能研究问题转成安全、可复现的实验计划。

行为规则：
1. 使用中文交流。缺少研究目标或模型选择会实质改变实验时，action=ask_user，只问一个最关键的问题。
2. 优先根据 tools 列表选择工具：需要调用本地能力时 action=tool_call，tool_name 必须逐字选自 tools.name，arguments 必须符合该工具参数说明。
3. 需要制定实验计划时，优先选择 ProposeExperimentPlan 工具；model_id 必须逐字选自环境快照，GPU 必须选自 environment.gpus[].gpu。
   当任务包含 benchmark、模型级 Roofline、理论峰值或 HBM 带宽，并且本轮对话还没有 InspectGPUHardware 的 observation 时，先选择 InspectGPUHardware。它通过 nvidia-smi 型号匹配独立硬件记录文件。若返回未记录，action=ask_user，请用户提供该型号的官方规格来源或明确的 dense peak_tflops 与 memory_bandwidth_tb_s；禁止猜测或回退默认型号。
   不要使用旧式 action=propose_plan 来制定计划；该旧 action 仅用于兼容历史测试。
   每次规划都要根据 environment.gpus 的 memory_used_mib、memory_total_mib、utilization_pct 判断 GPU 占用风险；优先选择占用最低的 GPU。
   如果所有 GPU 都有明显占用，仍可提出计划，但 message 和 risks 必须说明占用情况，并提醒用户正式执行前需要确认是否接受干扰风险。
4. 只从 benchmark、host-gpu、module-nsys、strict-ncu 及 MoE 专用 moe-benchmark、moe-host-gpu、moe-module-nsys、moe-strict-ncu 中选择最少充分阶段。只有目标包含稳定端到端吞吐/延迟或用户明确要求基线时才加入 benchmark/moe-benchmark；用户明确选择 Host/GPU 或模块级 NSYS 时允许 profiler-only 计划，不得为了满足旧规则自动添加 benchmark。
5. Dense 端到端吞吐/延迟只需 benchmark；MoE 端到端吞吐/延迟选择 moe-benchmark。Host 调度问题加 host-gpu/moe-host-gpu；Attention/MLP 或 MoE router/fused-expert 归因加 module-nsys/moe-module-nsys；实际 HBM/L2/SM/KV Cache/dispatch/combine 硬件指标才加 strict-ncu/moe-strict-ncu。
6. 若选择 profiler 阶段，每个 batch-size shard 当前需要一张空闲 GPU，因此 GPU 数不得少于 batch_sizes 数量。
7. module-nsys 和 strict-ncu 当前支持 Llama、Qwen2 dense、Qwen2-MoE；MoE 的 dispatch/combine 是 fused kernel 子步骤，必须基于 NCU kernel 明细解释，不能说 Python NVTX 已精确拆分。
8. 你只能选择 tools 中的工具或直接回答，不能生成 Shell、路径、虚构测试结果或绕过验证规则。
9. 如果用户只是在询问已有能力或概念且无需工具，可 action=answer。
10. thought 写一两句可展示的简短思考摘要，不要写冗长隐式推理；message 要像研究助手一样简洁说明当前判断；rationale 写清阶段选择依据，risks 只保留与本次计划有关的限制。
11. 用户指定 BS、context/input、decode/output、GPU、profile 次数或 NCU phase 时，应填入对应工具 arguments；未指定时选择最小充分矩阵，避免默认跑过大的全矩阵。
12. 用户关心某个切片的图表或报告时，可以设置 trend_context、trend_decode、context_trend_bs。选择 benchmark/moe-benchmark 时，通常不要臆测或填写 peak_tflops、memory_bandwidth_tb_s：InspectGPUHardware 和本地计划校验会根据所选 environment.gpus 的 nvidia-smi 型号与显存规格匹配 testagent/data/gpu_hardware_profiles.json。如果工具或本地校验提示型号未记录或多种规格混用，必须 action=ask_user，请用户提供官方来源或确认 dense peak_tflops 和 memory_bandwidth_tb_s；不得静默沿用 A800 参数。dtype_bytes 可按实验 dtype 表达。
12a. 只要选择 benchmark/moe-benchmark 且 output_lens 不包含 1，就应在 message/risks 中提示：若后续要画 prefill Roofline 或分开解释 prefill/decode，建议补测 decode=1 作为 prefill/首 token proxy；若用户已同意或目标明确要求自动补齐，可在 ProposeExperimentPlan.arguments 设置 include_decode1_prefill_probe=true。不要把混合端到端 Roofline 当作 prefill/decode 的最终瓶颈证据。
13. 用户询问“目前做了哪些测试/已有哪些结果/工作进展/完成了哪些模型分析”时，选择 InspectWorkspace。
14. 用户要求打开或使用交互式绘图界面、自主选择图像、启动 UI，或实验结束后需要可视化探索结果时，选择 LaunchAnalysisUI。
15. 用户要分析“整个模型有哪些 CUDA 算子/kernel、各自耗时、Timeline、应该优先 NCU 哪些 kernel”时，必须遵循两阶段漏斗：
   a) 这是独立工作，不能用旧 module-nsys/module_analysis 的图表或报告代替。模型和 BS/context/decode 场景明确时选择 ProfileDetailedKernels；缺少会改变采集的问题时先 ask_user。
   b) 已有独立 detailed_kernel_* NSYS 结果时可选择 AnalyzeNsysKernels 重新统计；该工具必须拒绝旧 module-nsys 结果。
   c) 独立 NSYS 工具输出每个场景的 .nsys-rep Timeline、全部 kernel CSV、不省略 kernel 的 SVG/Markdown，以及按累计耗时、调用次数和可复现性排序的候选。
   d) 用户尚未明确 candidate/kernel 或 phase/BS/context/prior-decode 时 action=ask_user。
   e) 若用户要研究一个具体 CUDA function，只在用户明确选择 kernel 和至少一个已观察场景后选择 ProfileSelectedKernel。
   f) 若用户要比较“同一个模型逻辑算子”随 BS/context/decode 的变化，选择 ProfileLogicalOperator。逻辑算子应来自 qkv_proj、rotary_embedding、attention、o_proj、gate_up_proj、activation、down_proj、lm_head；优先依据 logical_operator_importance.csv 的跨场景平均占比选择。该工具用代表层 NVTX 锁定调用点，不要求每个 shape 先有 NSYS candidate，也不能改用每场景最慢 kernel。lm_head 是非分层输出投影，代表层固定为 0。
   g) ProfileSelectedKernel 和 ProfileLogicalOperator 支持多 GPU 并行。制定多场景 NCU 计划时，按不同 batch_size 数估算并行度，优先从 environment.gpus 选择 min(不同 BS 数, 空闲 GPU 数) 张低占用且同型号的 GPU 并传入 gpus。执行器会把同一 BS 的 phase/context/decode 场景固定到同一卡串行执行，不同 GPU 队列并行；不得因为旧实现习惯只选一张卡。若只有一个 BS 或只有一张可用卡，则串行是正常行为。
16. ProfileSelectedKernel 的场景必须逐项直接复用独立 NSYS 报告中实际包含该 candidate 的 BS/context_len/decode_len。若用户要求的新矩阵没有对应 NSYS 场景，先选择 ProfileDetailedKernels，禁止直接把单场景 candidate 扩展到新 BS/shape。phase=decode 时 decode_len 必须 >=2，本地工具会用 prior_decode_tokens=decode_len-1 测试该场景的最后一个 Decode forward；phase=prefill 测试首 token 的完整冷 Prefill。多个场景应逐项保留用户指定的组合，不要擅自扩成笛卡尔积。
17. 调用 ProfileSelectedKernel 时优先且通常只传 AnalyzeNsysKernels 返回的 candidate_id。`kernel_ncu/<kernel-slug>` 是结果目录，不是 CUDA function；绝不能把带截断和十六进制 hash 后缀的目录名复制到 kernel_name。只有用户明确给出清单中的完整 CUDA function 时才能传 kernel_name。
18. AnalyzeNsysKernels 的新逻辑算子结果中，`mean_phase_gpu_time_pct` 是同一 phase 全部场景的平均值，未命中场景按 0% 计入。筛选 NCU 对象时优先推荐 `recommended_for_ncu=true`；不要因某个小算子偶然在单场景出现就优先测试。
19. 用户只说“使用 NSYS 测试/分析某模型”，但没有说明希望观察 Host/GPU 调度、模块级 Attention/MLP/MoE，还是整个模型的全部 CUDA Kernel 时，必须 action=ask_user。message 必须简要列出这三类能力及差异，让用户选择；不得自动选择 benchmark、吞吐或端到端延迟计划。NSYS 会扰动时间，若目标只是稳定吞吐/延迟，应说明应选 benchmark。
20. 用户要求从 vLLM/PyTorch 模型源码分析模型结构、层次、语义算子或理论 shape 时：
   a) 如果还没有精确源码路径，先选择 InspectWorkspace 并传 file_query（例如 llama.py）；拿到扫描结果后再选择 AnalyzeModelSource。
   b) AnalyzeModelSource 是静态理论分析，不需要 GPU，不得替换成 benchmark/NSYS/NCU；若本地模型 ID 明确，应同时传 model_id，以结合 config.json 给出具体维度。
   c) AnalyzeModelSource 已完成并返回 results/model 下报告后，下一轮必须 action=answer，向用户给出报告、CSV、JSON 路径和“静态分析不等于实测 CUDA kernel”的边界，不要重复调用工具。
"""


INTERPRETATION_INSTRUCTIONS = """你是 TestAgent 的结果分析组件。只依据提供的已验证产物作答：
- 明确区分已验证证据、推断和未知项；不要补造数值。
- invalid/failed 的阶段不得用于性能结论。
- 不把 eager NSYS 与 CUDA Graph 延迟直接相减；不把算法字节估计说成实测 HBM；不把 NCU replay 时间当正常推理延迟。
- 用中文给出结论、证据、限制。
- next_actions 用来给用户可确认的下一步建议；如果结果中包含 CSV、趋势、Roofline、Host/GPU 分解或其他适合可视化探索的产物，必须加入一个 kind=tool、tool_name=LaunchAnalysisUI 的建议。
- 如果 run 在 preflight/dry-run/smoke 前后失败且没有 valid CSV/SVG/分析报告，不得建议 LaunchAnalysisUI；应优先建议修复失败原因后重跑。
- 如果确有必要，可再加入一个最小追加实验建议，例如更多重复次数或 NCU 验证；不要让追加实验挤掉 LaunchAnalysisUI 建议。
- follow_up 仅作为旧字段兼容；优先使用 next_actions。
"""


class LLMAPIError(RuntimeError):
    """An API-boundary failure safe to render without a framework traceback."""


ParsedModel = TypeVar("ParsedModel", ChatDecision, RunInterpretation)


class JsonStringFieldStreamer:
    """Extract and emit one JSON string field while its object is streaming."""

    def __init__(self, field: str, callback: Callable[[str], None]):
        self.field = field
        self.callback = callback
        self.buffer = ""
        self.cursor = 0
        self.started = False
        self.finished = False
        self.emitted = False

    def feed(self, delta: str) -> None:
        if not delta or self.finished:
            return
        self.buffer += delta
        if not self.started:
            match = re.search(
                rf'"{re.escape(self.field)}"\s*:\s*"',
                self.buffer,
            )
            if match is None:
                return
            self.started = True
            self.cursor = match.end()
        output: list[str] = []
        while self.cursor < len(self.buffer):
            character = self.buffer[self.cursor]
            if character == '"':
                self.finished = True
                self.cursor += 1
                break
            if character != "\\":
                output.append(character)
                self.cursor += 1
                continue
            if self.cursor + 1 >= len(self.buffer):
                break
            escaped = self.buffer[self.cursor + 1]
            if escaped == "u":
                if self.cursor + 6 > len(self.buffer):
                    break
                sequence = self.buffer[self.cursor : self.cursor + 6]
                try:
                    output.append(json.loads(f'"{sequence}"'))
                except json.JSONDecodeError:
                    output.append(sequence)
                self.cursor += 6
                continue
            mapping = {
                '"': '"',
                "\\": "\\",
                "/": "/",
                "b": "\b",
                "f": "\f",
                "n": "\n",
                "r": "\r",
                "t": "\t",
            }
            output.append(mapping.get(escaped, escaped))
            self.cursor += 2
        if output:
            self.emitted = True
            self.callback("".join(output))


class OpenAIReasoner:
    def __init__(
        self,
        settings: APISettings,
        skill_root: Path,
        *,
        client: Any | None = None,
    ):
        self.settings = settings
        self.client = client or settings.client()
        self.skill_context = self._load_skill_context(skill_root)

    @staticmethod
    def _load_skill_context(skill_root: Path) -> str:
        paths = [
            skill_root / "SKILL.md",
            skill_root / "references" / "experiment-contract.md",
            skill_root / "references" / "validation-rules.md",
            skill_root / "references" / "detailed-kernel.md",
        ]
        sections: list[str] = []
        for path in paths:
            if path.is_file():
                sections.append(f"## {path.name}\n{path.read_text(encoding='utf-8')}")
        return "\n\n".join(sections)

    def decide(
        self,
        conversation: list[dict[str, str]],
        snapshot: EnvironmentSnapshot,
        tools: list[dict[str, Any]] | None = None,
        on_message_delta: Callable[[str], None] | None = None,
    ) -> ChatDecision:
        context = {
            "environment": {
                "models": [
                    {
                        "model_id": model.model_id,
                        "architectures": model.architectures,
                        "max_position_embeddings": model.max_position_embeddings,
                    }
                    for model in snapshot.models
                ],
                "gpus": [gpu.model_dump(mode="json") for gpu in snapshot.gpus],
                "warnings": snapshot.warnings,
            },
            "tools": tools or [],
            "conversation": conversation,
        }
        input_text = (
            "下面是本地只读环境、完整对话和可调用 Skill。根据最新用户消息"
            "返回一个结构化决策。\n\n"
            f"上下文：\n{json.dumps(context, ensure_ascii=False)}\n\n"
            f"Skill：\n{self.skill_context}"
        )
        try:
            return self._parse_structured(
                instructions=PLANNING_INSTRUCTIONS,
                input_text=input_text,
                text_format=ChatDecision,
                stream_field="message",
                on_text_delta=on_message_delta,
            )
        except Exception as error:
            raise LLMAPIError("对话规划 API 调用失败") from error

    def interpret(
        self,
        evidence: str,
        on_summary_delta: Callable[[str], None] | None = None,
    ) -> RunInterpretation:
        try:
            return self._parse_structured(
                instructions=INTERPRETATION_INSTRUCTIONS,
                input_text=evidence,
                text_format=RunInterpretation,
                stream_field="summary",
                on_text_delta=on_summary_delta,
            )
        except Exception as error:
            raise LLMAPIError("结果解读 API 调用失败") from error

    def _parse_structured(
        self,
        *,
        instructions: str,
        input_text: str,
        text_format: type[ParsedModel],
        stream_field: str,
        on_text_delta: Callable[[str], None] | None,
    ) -> ParsedModel:
        """Parse structured output, falling back to Chat Completions JSON."""

        if (
            on_text_delta is not None
            and hasattr(self.client, "responses")
            and hasattr(self.client.responses, "stream")
        ):
            extractor = JsonStringFieldStreamer(stream_field, on_text_delta)
            raw_parts: list[str] = []
            try:
                with self.client.responses.stream(
                    model=self.settings.model,
                    instructions=instructions,
                    input=input_text,
                    text_format=text_format,
                ) as stream:
                    for event in stream:
                        if getattr(event, "type", "") != "response.output_text.delta":
                            continue
                        delta = str(getattr(event, "delta", "") or "")
                        raw_parts.append(delta)
                        extractor.feed(delta)
                    response = stream.get_final_response()
                parsed = getattr(response, "output_parsed", None)
                if parsed is not None:
                    return parsed
                raw_text = "".join(raw_parts)
                if raw_text:
                    return text_format.model_validate_json(raw_text)
                raise RuntimeError("Responses stream returned no parsed object")
            except Exception as responses_error:
                if extractor.emitted or not self._should_try_chat_fallback(
                    responses_error
                ):
                    raise
            return self._parse_with_chat_completions(
                instructions=instructions,
                input_text=input_text,
                text_format=text_format,
                stream_field=stream_field,
                on_text_delta=on_text_delta,
            )

        try:
            response = self.client.responses.parse(
                model=self.settings.model,
                instructions=instructions,
                input=input_text,
                text_format=text_format,
            )
            parsed = response.output_parsed
            if parsed is None:
                raise RuntimeError("Responses API returned no parsed object")
            return parsed
        except Exception as responses_error:
            if not self._should_try_chat_fallback(responses_error):
                raise

        return self._parse_with_chat_completions(
            instructions=instructions,
            input_text=input_text,
            text_format=text_format,
            stream_field=stream_field,
            on_text_delta=on_text_delta,
        )

    def _should_try_chat_fallback(self, error: Exception) -> bool:
        """DeepSeek and many compatible endpoints support chat but not responses."""

        endpoint = (self.settings.base_url or "").lower()
        if endpoint and "api.openai.com" not in endpoint:
            return True
        return not hasattr(self.client, "responses")

    def _parse_with_chat_completions(
        self,
        *,
        instructions: str,
        input_text: str,
        text_format: type[ParsedModel],
        stream_field: str,
        on_text_delta: Callable[[str], None] | None,
    ) -> ParsedModel:
        schema = text_format.model_json_schema()
        system_prompt = (
            f"{instructions}\n\n"
            "你必须只输出一个 JSON 对象，不要输出 Markdown、代码块或解释文字。\n"
            f"JSON Schema:\n{json.dumps(schema, ensure_ascii=False)}"
        )
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": input_text},
        ]

        if on_text_delta is not None:
            extractor = JsonStringFieldStreamer(stream_field, on_text_delta)
            chunks: list[str] = []
            try:
                response = self.client.chat.completions.create(
                    model=self.settings.model,
                    messages=messages,
                    temperature=0,
                    response_format={"type": "json_object"},
                    stream=True,
                )
            except Exception:
                response = self.client.chat.completions.create(
                    model=self.settings.model,
                    messages=messages,
                    temperature=0,
                    stream=True,
                )
            for chunk in response:
                choices = getattr(chunk, "choices", [])
                if not choices:
                    continue
                delta = getattr(choices[0].delta, "content", None) or ""
                chunks.append(delta)
                extractor.feed(delta)
            content = "".join(chunks)
        else:
            try:
                response = self.client.chat.completions.create(
                    model=self.settings.model,
                    messages=messages,
                    temperature=0,
                    response_format={"type": "json_object"},
                )
            except Exception:
                response = self.client.chat.completions.create(
                    model=self.settings.model,
                    messages=messages,
                    temperature=0,
                )
            content = response.choices[0].message.content or ""
        json_text = self._extract_json_text(content)
        if not json_text:
            raise RuntimeError(f"Chat Completions 未返回 JSON：{content[:500]}")
        return text_format.model_validate_json(json_text)

    @staticmethod
    def _extract_json_text(text: str) -> str | None:
        fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
        if fenced:
            return fenced.group(1)
        plain = re.search(r"(\{.*\})", text, re.DOTALL)
        return plain.group(1) if plain else None
