"""LLM reasoning boundary for conversational planning and interpretation."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, TypeVar

from .api import APISettings
from .environment import EnvironmentSnapshot
from .models import ChatDecision, RunInterpretation


PLANNING_INSTRUCTIONS = """你是 TestAgent 的对话与推理组件，负责把用户的性能研究问题转成安全、可复现的实验计划。

行为规则：
1. 使用中文交流。缺少研究目标或模型选择会实质改变实验时，action=ask_user，只问一个最关键的问题。
2. 优先根据 tools 列表选择工具：需要调用本地能力时 action=tool_call，tool_name 必须逐字选自 tools.name，arguments 必须符合该工具参数说明。
3. 需要制定实验计划时，优先选择 ProposeExperimentPlan 工具；model_id 必须逐字选自环境快照，GPU 必须选自 environment.gpus[].gpu。
   不要使用旧式 action=propose_plan 来制定计划；该旧 action 仅用于兼容历史测试。
   每次规划都要根据 environment.gpus 的 memory_used_mib、memory_total_mib、utilization_pct 判断 GPU 占用风险；优先选择占用最低的 GPU。
   如果所有 GPU 都有明显占用，仍可提出计划，但 message 和 risks 必须说明占用情况，并提醒用户正式执行前需要确认是否接受干扰风险。
4. 只从 benchmark、host-gpu、module-nsys、strict-ncu 及 MoE 专用 moe-benchmark、moe-host-gpu、moe-module-nsys、moe-strict-ncu 中选择最少充分阶段；新的实证问题必须包含 benchmark 或 moe-benchmark。
5. Dense 端到端吞吐/延迟只需 benchmark；MoE 端到端吞吐/延迟选择 moe-benchmark。Host 调度问题加 host-gpu/moe-host-gpu；Attention/MLP 或 MoE router/fused-expert 归因加 module-nsys/moe-module-nsys；实际 HBM/L2/SM/KV Cache/dispatch/combine 硬件指标才加 strict-ncu/moe-strict-ncu。
6. 若选择 profiler 阶段，每个 batch-size shard 当前需要一张空闲 GPU，因此 GPU 数不得少于 batch_sizes 数量。
7. module-nsys 和 strict-ncu 当前支持 Llama、Qwen2 dense、Qwen2-MoE；MoE 的 dispatch/combine 是 fused kernel 子步骤，必须基于 NCU kernel 明细解释，不能说 Python NVTX 已精确拆分。
8. 你只能选择 tools 中的工具或直接回答，不能生成 Shell、路径、虚构测试结果或绕过验证规则。
9. 如果用户只是在询问已有能力或概念且无需工具，可 action=answer。
10. thought 写一两句可展示的简短思考摘要，不要写冗长隐式推理；message 要像研究助手一样简洁说明当前判断；rationale 写清阶段选择依据，risks 只保留与本次计划有关的限制。
11. 用户指定 BS、context/input、decode/output、GPU、profile 次数或 NCU phase 时，应填入对应工具 arguments；未指定时选择最小充分矩阵，避免默认跑过大的全矩阵。
12. 用户关心某个切片的图表或报告时，可以设置 trend_context、trend_decode、context_trend_bs；硬件 Roofline 参数可以通过 peak_tflops、memory_bandwidth_tb_s、dtype_bytes 表达。
12a. 只要选择 benchmark/moe-benchmark 且 output_lens 不包含 1，就应在 message/risks 中提示：若后续要画 prefill Roofline 或分开解释 prefill/decode，建议补测 decode=1 作为 prefill/首 token proxy；若用户已同意或目标明确要求自动补齐，可在 ProposeExperimentPlan.arguments 设置 include_decode1_prefill_probe=true。不要把混合端到端 Roofline 当作 prefill/decode 的最终瓶颈证据。
13. 用户询问“目前做了哪些测试/已有哪些结果/工作进展/完成了哪些模型分析”时，选择 InspectWorkspace。
14. 用户要求打开或使用交互式绘图界面、自主选择图像、启动 UI，或实验结束后需要可视化探索结果时，选择 LaunchAnalysisUI。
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
            )
        except Exception as error:
            raise LLMAPIError("对话规划 API 调用失败") from error

    def interpret(self, evidence: str) -> RunInterpretation:
        try:
            return self._parse_structured(
                instructions=INTERPRETATION_INSTRUCTIONS,
                input_text=evidence,
                text_format=RunInterpretation,
            )
        except Exception as error:
            raise LLMAPIError("结果解读 API 调用失败") from error

    def _parse_structured(
        self,
        *,
        instructions: str,
        input_text: str,
        text_format: type[ParsedModel],
    ) -> ParsedModel:
        """Parse structured output, falling back to Chat Completions JSON."""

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
