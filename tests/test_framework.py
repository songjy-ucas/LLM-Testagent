from __future__ import annotations

import tempfile
import unittest
import sys
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from testagent.api import APISettings, api_error_hint, interactive_api_settings
from testagent.chat import (
    AgentReplyStream,
    ConversationAgent,
    build_plan_from_decision,
    nsys_request_needs_scope,
)
from testagent.environment import EnvironmentSnapshot, GPUInfo, LocalModel
from testagent.executor import AgentExecutor
from testagent.models import (
    AnalysisConfig,
    ChatDecision,
    ControlConfig,
    ExperimentPlan,
    MatrixConfig,
    RunInterpretation,
    SuggestedNextAction,
)
from testagent.planner import RuleBasedPlanner
from testagent.reasoning import JsonStringFieldStreamer, OpenAIReasoner
from testagent.registry import PerformanceSkillAdapter, SkillRegistry
from testagent.terminal_input import create_terminal_input
from testagent.tool_executor import ToolExecutionError, ToolExecutor, ToolResult, ToolSpec
from testagent.tools import KernelNcuRequest


ROOT = Path(__file__).resolve().parents[1]
SKILLS_ROOT = ROOT / "testagent" / "skills"


def small_plan(root: Path) -> ExperimentPlan:
    model_root = root / "models"
    model_dir = model_root / "Llama-3.2-1B"
    return ExperimentPlan(
        run_id="unit-test",
        objective="测试 batch 对吞吐和 Decode Attention DRAM 的影响",
        model_dir=model_dir,
        model_root=model_root,
        results_root=root / "results",
        stages=["benchmark", "module-nsys", "strict-ncu"],
        matrix=MatrixConfig(
            batch_sizes=[1],
            input_lens=[64],
            output_lens=[2],
            context_len=64,
            prior_decode_tokens=1,
            phases=["decode"],
        ),
        controls=ControlConfig(
            gpus=[0],
            warmup_iters=0,
            measure_iters=1,
            profile_iters=1,
            max_model_len=128,
            max_num_batched_tokens=64,
            gpu_memory_utilization=0.3,
        ),
        analysis=AnalysisConfig(
            peak_tflops=312.0,
            memory_bandwidth_tb_s=2.03904,
            roofline_hardware_name="测试 GPU",
            roofline_parameter_source="unit_test",
        ),
    )


class FrameworkTests(unittest.TestCase):
    def test_ambiguous_nsys_request_lists_scopes_without_calling_llm(
        self,
    ) -> None:
        self.assertTrue(
            nsys_request_needs_scope("使用 NSYS 测试 Llama-3.2-1B")
        )
        self.assertFalse(
            nsys_request_needs_scope(
                "使用 NSYS 统计 Llama 的全部 CUDA Kernel 和耗时占比"
            )
        )
        output = StringIO()
        skill = SkillRegistry(SKILLS_ROOT).require(
            "llm-inference-performance"
        )

        class Reasoner:
            def decide(self, *_args, **_kwargs):
                raise AssertionError("模糊 NSYS 请求不应进入 LLM 自动规划")

        agent = ConversationAgent(
            settings=APISettings(api_key="not-sent", model="fake-model"),
            skill=skill,
            adapter=PerformanceSkillAdapter(skill),
            model_root=ROOT,
            runs_root=ROOT / "runs",
            results_root=ROOT / "results",
            input_fn=lambda _prompt: (_ for _ in ()).throw(EOFError()),
            output=output,
            reasoner=Reasoner(),
        )
        self.assertEqual(agent.run("使用 NSYS 测试 Llama-3.2-1B"), 0)
        rendered = output.getvalue()
        self.assertIn("Host/GPU Timeline", rendered)
        self.assertIn("`module-nsys`", rendered)
        self.assertIn("`ProfileDetailedKernels`", rendered)
        self.assertIn("在你选择前不会启动实验", rendered)

    def test_json_message_field_is_emitted_incrementally(self) -> None:
        deltas: list[str] = []
        extractor = JsonStringFieldStreamer("message", deltas.append)
        for chunk in (
            '{"action":"ask_user","thought":"x","mes',
            'sage":"请选择\\n',
            'NSYS 类型：1、2、3","arguments":{}}',
        ):
            extractor.feed(chunk)
        self.assertEqual("".join(deltas), "请选择\nNSYS 类型：1、2、3")
        self.assertGreaterEqual(len(deltas), 2)

    def test_responses_api_streams_visible_message_without_raw_json(
        self,
    ) -> None:
        class Event:
            type = "response.output_text.delta"

            def __init__(self, delta: str):
                self.delta = delta

        class Response:
            output_parsed = ChatDecision(
                action="ask_user",
                message="请选择 NSYS 类型。",
            )

        class Stream:
            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

            def __iter__(self):
                return iter([
                    Event('{"action":"ask_user","message":"请选择'),
                    Event(' NSYS 类型。","arguments":{}}'),
                ])

            def get_final_response(self):
                return Response()

        class Responses:
            def stream(self, **_kwargs):
                return Stream()

        class Client:
            responses = Responses()

        skill = SkillRegistry(SKILLS_ROOT).require(
            "llm-inference-performance"
        )
        reasoner = OpenAIReasoner(
            APISettings(api_key="not-sent", model="fake-model"),
            skill.root,
            client=Client(),
        )
        output = StringIO()
        reply = AgentReplyStream(output)
        decision = reasoner.decide(
            [{"role": "user", "content": "使用 NSYS"}],
            EnvironmentSnapshot(model_root=ROOT, models=[], gpus=[]),
            on_message_delta=reply.write,
        )
        reply.finish()
        self.assertEqual(decision.action, "ask_user")
        self.assertEqual(output.getvalue(), "Agent> 请选择 NSYS 类型。\n")
        self.assertNotIn('"action"', output.getvalue())

    def test_chat_completions_fallback_streams_visible_message(
        self,
    ) -> None:
        class Delta:
            def __init__(self, content: str):
                self.content = content

        class Choice:
            def __init__(self, content: str):
                self.delta = Delta(content)

        class Chunk:
            def __init__(self, content: str):
                self.choices = [Choice(content)]

        class Completions:
            def create(self, **kwargs):
                self.stream_enabled = kwargs.get("stream") is True
                return iter([
                    Chunk('{"action":"answer","message":"正在'),
                    Chunk('逐段输出。","arguments":{}}'),
                ])

        class Chat:
            completions = Completions()

        class Client:
            chat = Chat()

        skill = SkillRegistry(SKILLS_ROOT).require(
            "llm-inference-performance"
        )
        reasoner = OpenAIReasoner(
            APISettings(
                api_key="not-sent",
                model="fake-model",
                base_url="https://compatible.example/v1",
            ),
            skill.root,
            client=Client(),
        )
        deltas: list[str] = []
        decision = reasoner.decide(
            [{"role": "user", "content": "解释结果"}],
            EnvironmentSnapshot(model_root=ROOT, models=[], gpus=[]),
            on_message_delta=deltas.append,
        )
        self.assertEqual(decision.message, "正在逐段输出。")
        self.assertEqual("".join(deltas), "正在逐段输出。")
        self.assertTrue(Client.chat.completions.stream_enabled)

    def test_conversation_agent_does_not_duplicate_streamed_reply(
        self,
    ) -> None:
        class Reasoner:
            def decide(
                self,
                _conversation,
                _snapshot,
                tools=None,
                on_message_delta=None,
            ):
                self.tools = tools
                assert on_message_delta is not None
                on_message_delta("第一段")
                on_message_delta("，第二段。")
                return ChatDecision(
                    action="answer",
                    message="第一段，第二段。",
                )

        output = StringIO()
        snapshot = EnvironmentSnapshot(
            model_root=ROOT, models=[], gpus=[]
        )
        skill = SkillRegistry(SKILLS_ROOT).require(
            "llm-inference-performance"
        )
        agent = ConversationAgent(
            settings=APISettings(api_key="not-sent", model="fake-model"),
            skill=skill,
            adapter=PerformanceSkillAdapter(skill),
            model_root=ROOT,
            runs_root=ROOT / "runs",
            results_root=ROOT / "results",
            input_fn=lambda _prompt: (_ for _ in ()).throw(EOFError()),
            output=output,
            reasoner=Reasoner(),
        )
        with patch(
            "testagent.chat.discover_environment", return_value=snapshot
        ):
            self.assertEqual(agent.run("解释一个明确问题"), 0)
        rendered = output.getvalue()
        self.assertEqual(rendered.count("第一段，第二段。"), 1)
        self.assertIn("Agent> 第一段，第二段。", rendered)

    def test_user_prompt_never_follows_thinking_without_agent_reply(self) -> None:
        output = StringIO()
        skill = SkillRegistry(SKILLS_ROOT).require("llm-inference-performance")
        agent = ConversationAgent(
            settings=APISettings(api_key="not-sent", model="fake-model"),
            skill=skill,
            adapter=PerformanceSkillAdapter(skill),
            model_root=ROOT,
            runs_root=ROOT / "runs",
            results_root=ROOT / "results",
            input_fn=lambda _prompt: "继续",
            output=output,
            reasoner=object(),
        )
        agent._print_thinking("Observation: 工具执行结束，但尚未生成可见回复。")
        self.assertEqual(agent._read_user("用户> "), "继续")
        rendered = output.getvalue()
        self.assertIn("Agent>", rendered)
        self.assertLess(rendered.index("Thinking"), rendered.index("Agent>"))

    def test_selected_kernel_ncu_prints_completion_before_next_user_prompt(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            snapshot = EnvironmentSnapshot(
                model_root=root / "models",
                models=[],
                gpus=[],
            )
            request = KernelNcuRequest(
                python=Path(sys.executable),
                script=root / "profile_ncu_kernel.py",
                model_root=root / "models",
                model_dir=root / "models" / "Llama-3.2-3B",
                result_dir=root / "results" / "detailed_kernel_test",
                candidate_id="K-test",
                kernel_name="test_kernel",
                kernel_name_base="demangled",
                scenarios=({
                    "phase": "decode",
                    "batch_size": 1,
                    "context_len": 128,
                    "decode_len": 128,
                    "prior_decode_tokens": 127,
                },),
                gpus=(0,),
            )

            class Reasoner:
                def decide(self, _conversation, _snapshot, tools=None):
                    return ChatDecision(
                        action="tool_call",
                        message="准备执行所选 kernel 的 NCU 测试。",
                        tool_name="ProfileSelectedKernel",
                        arguments={},
                    )

            class Executor:
                @staticmethod
                def catalog():
                    return []

                @staticmethod
                def execute(_name, _arguments):
                    return ToolResult(observation="validated request", data=request)

            def input_fn(prompt: str) -> str:
                if "确认对所选 kernel" in prompt:
                    return "y"
                raise EOFError

            output = StringIO()
            skill = SkillRegistry(SKILLS_ROOT).require(
                "llm-inference-performance"
            )
            agent = ConversationAgent(
                settings=APISettings(api_key="not-sent", model="fake-model"),
                skill=skill,
                adapter=PerformanceSkillAdapter(skill),
                model_root=root / "models",
                runs_root=root / "runs",
                results_root=root / "results",
                input_fn=input_fn,
                output=output,
                reasoner=Reasoner(),
            )
            with (
                patch("testagent.chat.discover_environment", return_value=snapshot),
                patch.object(agent, "_build_tool_executor", return_value=Executor()),
                patch("testagent.chat.run_kernel_ncu_request", return_value=0),
                patch.object(
                    agent,
                    "_run_selected_kernel_ncu_analysis",
                    return_value=(True, "analysis complete"),
                ),
            ):
                self.assertEqual(agent.run("执行 NCU"), 0)
            rendered = output.getvalue()
            self.assertIn("Agent> NCU 测试已完成", rendered)
            self.assertGreaterEqual(rendered.count("Agent>"), 2)

    def test_conversation_agent_accepts_plain_language_and_proposes_plan(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            snapshot = EnvironmentSnapshot(
                model_root=root,
                models=[LocalModel(
                    model_id="Llama-3.2-1B",
                    path=root / "Llama-3.2-1B",
                    architectures=["LlamaForCausalLM"],
                    max_position_embeddings=8192,
                )],
                gpus=[GPUInfo(
                    gpu=0,
                    name="A800",
                    memory_used_mib=0,
                    memory_total_mib=81920,
                    utilization_pct=0,
                    idle=True,
                )],
            )

            class Reasoner:
                def decide(self, _conversation, _snapshot):
                    return ChatDecision(
                        action="propose_plan",
                        message="建议先测端到端基线。",
                        objective="分析 batch 对吞吐的影响",
                        model_id="Llama-3.2-1B",
                        stages=["benchmark"],
                        batch_sizes=[1],
                        input_lens=[64],
                        output_lens=[2],
                        gpus=[0],
                        rationale="端到端问题只需 benchmark。",
                    )

            answers = iter(["n", "n", ""])
            output = StringIO()
            skill = SkillRegistry(SKILLS_ROOT).require(
                "llm-inference-performance"
            )
            with patch("testagent.chat.discover_environment", return_value=snapshot):
                result = ConversationAgent(
                    settings=APISettings(api_key="not-sent", model="fake-model"),
                    skill=skill,
                    adapter=PerformanceSkillAdapter(skill),
                    model_root=root,
                    runs_root=root / "runs",
                    results_root=root / "results",
                    input_fn=lambda _prompt: next(answers),
                    output=output,
                    reasoner=Reasoner(),
                ).run("帮我分析 batch 对吞吐的影响")
            self.assertEqual(result, 0)
            self.assertIn("实验计划", output.getvalue())
            self.assertIn("benchmark", output.getvalue())

    def test_conversation_agent_executes_llm_selected_plan_tool(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            snapshot = EnvironmentSnapshot(
                model_root=root,
                models=[LocalModel(
                    model_id="Llama-3.2-1B",
                    path=root / "Llama-3.2-1B",
                    architectures=["LlamaForCausalLM"],
                    max_position_embeddings=8192,
                )],
                gpus=[GPUInfo(
                    gpu=0,
                    name="A800",
                    memory_used_mib=0,
                    memory_total_mib=81920,
                    utilization_pct=0,
                    idle=True,
                )],
            )

            class Reasoner:
                def decide(self, _conversation, _snapshot, tools=None):
                    assert tools is not None
                    return ChatDecision(
                        action="tool_call",
                        message="我会调用计划生成工具。",
                        tool_name="ProposeExperimentPlan",
                        arguments={
                            "objective": "分析 batch 对吞吐的影响",
                            "model_id": "Llama-3.2-1B",
                            "stages": ["benchmark"],
                            "batch_sizes": [1],
                            "input_lens": [64],
                            "output_lens": [2],
                            "gpus": [0],
                            "rationale": "端到端问题只需 benchmark。",
                        },
                    )

            answers = iter(["n", "n", ""])
            output = StringIO()
            skill = SkillRegistry(SKILLS_ROOT).require(
                "llm-inference-performance"
            )
            with patch("testagent.chat.discover_environment", return_value=snapshot):
                result = ConversationAgent(
                    settings=APISettings(api_key="not-sent", model="fake-model"),
                    skill=skill,
                    adapter=PerformanceSkillAdapter(skill),
                    model_root=root,
                    runs_root=root / "runs",
                    results_root=root / "results",
                    input_fn=lambda _prompt: next(answers),
                    output=output,
                    reasoner=Reasoner(),
                ).run("帮我分析 batch 对吞吐的影响")
            self.assertEqual(result, 0)
            self.assertIn("Action: ToolCall[ProposeExperimentPlan]", output.getvalue())
            self.assertIn("实验计划", output.getvalue())

    def test_conversation_agent_warns_before_busy_gpu_plan(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            snapshot = EnvironmentSnapshot(
                model_root=root,
                models=[LocalModel(
                    model_id="Qwen2-MoE-1.5B",
                    path=root / "Qwen2-MoE-1.5B",
                    architectures=["Qwen2MoeForCausalLM"],
                    max_position_embeddings=8192,
                )],
                gpus=[GPUInfo(
                    gpu=0,
                    name="A800",
                    memory_used_mib=70000,
                    memory_total_mib=81920,
                    utilization_pct=90,
                    idle=False,
                )],
            )

            class Reasoner:
                def decide(self, _conversation, _snapshot, tools=None):
                    assert tools is not None
                    return ChatDecision(
                        action="tool_call",
                        message="我会调用计划生成工具。",
                        tool_name="ProposeExperimentPlan",
                        arguments={
                            "objective": "测试 MoE 端到端吞吐",
                            "model_id": "Qwen2-MoE-1.5B",
                            "stages": ["benchmark"],
                            "batch_sizes": [1],
                            "input_lens": [128],
                            "output_lens": [256],
                            "gpus": [0],
                            "rationale": "用户要求选择可测试 MoE，先做最小 benchmark。",
                        },
                    )

            def answer_busy_gpu_prompts(prompt: str) -> str:
                if "是否将 decode=1" in prompt:
                    return "n"
                if "允许先执行" in prompt:
                    return "y"
                if "仍继续" in prompt:
                    return "n"
                if "请说明" in prompt:
                    return ""
                raise EOFError
            output = StringIO()
            skill = SkillRegistry(SKILLS_ROOT).require(
                "llm-inference-performance"
            )
            with patch("testagent.chat.discover_environment", return_value=snapshot):
                result = ConversationAgent(
                    settings=APISettings(api_key="not-sent", model="fake-model"),
                    skill=skill,
                    adapter=PerformanceSkillAdapter(skill),
                    model_root=root,
                    runs_root=root / "runs",
                    results_root=root / "results",
                    input_fn=answer_busy_gpu_prompts,
                    output=output,
                    reasoner=Reasoner(),
                ).run("请选择一个目前可以测试的MOE模型进行测试")
            self.assertEqual(result, 0)
            self.assertIn("当前计划选择的部分 GPU 已有占用", output.getvalue())

    def test_rule_based_planner_uses_moe_stage_aliases(self) -> None:
        decision = RuleBasedPlanner().decide(
            "测试 Qwen2-MoE 的端到端吞吐、host/GPU 时间、router、dispatch、combine 和 NCU 硬件计数器"
        )
        self.assertEqual(
            decision.stages,
            [
                "moe-benchmark",
                "moe-host-gpu",
                "moe-module-nsys",
                "moe-strict-ncu",
            ],
        )

    def test_responses_reasoning_boundary_with_fake_client(self) -> None:
        class Response:
            def __init__(self, parsed):
                self.output_parsed = parsed

        class Responses:
            def parse(self, *, text_format, **_kwargs):
                if text_format is ChatDecision:
                    return Response(ChatDecision(
                        action="ask_user",
                        message="请选择一个模型。",
                    ))
                from testagent.models import RunInterpretation
                return Response(RunInterpretation(
                    summary="已完成验证。",
                    evidence=["validation=true"],
                ))

        class Client:
            responses = Responses()

        snapshot = EnvironmentSnapshot(
            model_root=ROOT,
            models=[],
            gpus=[],
        )
        skill = SkillRegistry(SKILLS_ROOT).require(
            "llm-inference-performance"
        )
        reasoner = OpenAIReasoner(
            APISettings(api_key="not-sent", model="fake-model"),
            skill.root,
            client=Client(),
        )
        decision = reasoner.decide(
            [{"role": "user", "content": "分析性能"}], snapshot
        )
        self.assertEqual(decision.action, "ask_user")
        interpretation = reasoner.interpret("validated evidence")
        self.assertEqual(interpretation.evidence, ["validation=true"])

    def test_api_setup_detects_missing_key_without_persisting_secret(self) -> None:
        class TtyInput(StringIO):
            def isatty(self) -> bool:
                return True

        output = StringIO()
        settings = interactive_api_settings(
            environ={}, input_stream=StringIO(), output=output
        )
        self.assertIsNone(settings)
        self.assertIn("OPENAI_API_KEY", output.getvalue())

        configured = APISettings.from_env({"OPENAI_API_KEY": "super-secret"})
        self.assertIsNotNone(configured)
        assert configured is not None
        self.assertNotIn("super-secret", repr(configured))
        self.assertNotIn("super-secret", configured.public_summary())

        llm_configured = APISettings.from_env({
            "LLM_API_KEY": "llm-secret",
            "LLM_MODEL_ID": "deepseek-v4-flash",
            "LLM_BASE_URL": "https://api.deepseek.com",
        })
        self.assertIsNotNone(llm_configured)
        assert llm_configured is not None
        self.assertEqual(llm_configured.model, "deepseek-v4-flash")
        self.assertEqual(llm_configured.base_url, "https://api.deepseek.com")

        temporary = interactive_api_settings(
            environ={},
            input_stream=TtyInput("\n"),
            output=output,
            secret_fn=lambda _prompt: "temporary-secret",
        )
        self.assertIsNotNone(temporary)
        assert temporary is not None
        self.assertEqual(temporary.api_key, "temporary-secret")
        self.assertNotIn("temporary-secret", output.getvalue())

    def test_terminal_input_factory_returns_callable(self) -> None:
        reader = create_terminal_input()
        self.assertTrue(callable(reader))

    def test_follow_up_accepts_direct_text_revision(self) -> None:
        answers = iter(["不要打开UI，改为补测BS=128"])
        agent = ConversationAgent(
            settings=APISettings(api_key="not-sent", model="fake-model"),
            skill=SkillRegistry(SKILLS_ROOT).require("llm-inference-performance"),
            adapter=PerformanceSkillAdapter(
                SkillRegistry(SKILLS_ROOT).require("llm-inference-performance")
            ),
            model_root=ROOT,
            runs_root=ROOT / "runs",
            results_root=ROOT / "results",
            input_fn=lambda _prompt: next(answers),
            output=StringIO(),
            reasoner=object(),
        )
        revision = agent._read_follow_up(RunInterpretation(
            summary="benchmark validated",
            evidence=[
                "usable_for_performance_conclusions=true",
                "summary.csv contains throughput and latency rows",
            ],
        ))
        self.assertEqual(revision, "不要打开UI，改为补测BS=128")

    def test_follow_up_can_select_numbered_next_action(self) -> None:
        answers = iter(["2"])
        agent = ConversationAgent(
            settings=APISettings(api_key="not-sent", model="fake-model"),
            skill=SkillRegistry(SKILLS_ROOT).require("llm-inference-performance"),
            adapter=PerformanceSkillAdapter(
                SkillRegistry(SKILLS_ROOT).require("llm-inference-performance")
            ),
            model_root=ROOT,
            runs_root=ROOT / "runs",
            results_root=ROOT / "results",
            input_fn=lambda _prompt: next(answers),
            output=StringIO(),
            reasoner=object(),
        )
        revision = agent._read_follow_up(RunInterpretation(
            summary="benchmark validated",
            evidence=[
                "usable_for_performance_conclusions=true",
                "summary.csv contains throughput and latency rows",
            ],
            next_actions=[
                SuggestedNextAction(
                    kind="tool",
                    description="打开 UI",
                    tool_name="LaunchAnalysisUI",
                    arguments={"results_scope": "latest_run"},
                ),
                SuggestedNextAction(
                    kind="experiment",
                    description="补测 BS=128 的 profiler 扰动 control 实验",
                ),
            ],
        ))
        self.assertEqual(revision, "补测 BS=128 的 profiler 扰动 control 实验")

    def test_failed_interpretation_does_not_suggest_plotting_ui(self) -> None:
        agent = ConversationAgent(
            settings=APISettings(api_key="not-sent", model="fake-model"),
            skill=SkillRegistry(SKILLS_ROOT).require("llm-inference-performance"),
            adapter=PerformanceSkillAdapter(
                SkillRegistry(SKILLS_ROOT).require("llm-inference-performance")
            ),
            model_root=ROOT,
            runs_root=ROOT / "runs",
            results_root=ROOT / "results",
            input_fn=lambda _prompt: "分析失败原因",
            output=StringIO(),
            reasoner=object(),
        )
        result = RunInterpretation(
            summary="Run failed at preflight stage; no performance data collected.",
            evidence=["state.json status: failed"],
        )
        revision = agent._read_follow_up(result)
        self.assertEqual(revision, "分析失败原因")
        self.assertFalse(result.next_actions)

    def test_tool_executor_runs_registered_tools_only(self) -> None:
        executor = ToolExecutor()
        executor.register(ToolSpec(
            name="Echo",
            description="Return the input text.",
            parameters={"type": "object"},
            handler=lambda arguments: ToolResult(
                observation=f"echo={arguments.get('text', '')}"
            ),
        ))
        self.assertEqual(
            executor.execute("Echo", {"text": "ok"}).observation,
            "echo=ok",
        )
        self.assertEqual(executor.catalog()[0]["name"], "Echo")
        with self.assertRaises(ToolExecutionError):
            executor.execute("MadeUpTool", {})

    def test_api_error_hint_redacts_key(self) -> None:
        settings = APISettings(api_key="super-secret")
        hint = api_error_hint(RuntimeError("bad super-secret"), settings)
        self.assertNotIn("super-secret", hint)
        self.assertIn("<redacted>", hint)

    def test_reasoning_falls_back_to_chat_completions_json(self) -> None:
        class Message:
            content = '{"action":"ask_user","message":"请选择一个模型。"}'

        class Choice:
            message = Message()

        class Completion:
            choices = [Choice()]

        class Completions:
            def create(self, **_kwargs):
                return Completion()

        class Chat:
            completions = Completions()

        class Client:
            chat = Chat()

        snapshot = EnvironmentSnapshot(
            model_root=ROOT,
            models=[],
            gpus=[],
        )
        skill = SkillRegistry(SKILLS_ROOT).require(
            "llm-inference-performance"
        )
        reasoner = OpenAIReasoner(
            APISettings(
                api_key="not-sent",
                model="deepseek-v4-flash",
                base_url="https://api.deepseek.com",
            ),
            skill.root,
            client=Client(),
        )
        decision = reasoner.decide(
            [{"role": "user", "content": "分析性能"}], snapshot
        )
        self.assertEqual(decision.action, "ask_user")

    def test_reasoning_can_select_tool_call_from_catalog(self) -> None:
        class Message:
            content = (
                '{"action":"tool_call","tool_name":"InspectWorkspace",'
                '"arguments":{"max_items":3},"message":"我先查看已有工作。"}'
            )

        class Choice:
            message = Message()

        class Completion:
            choices = [Choice()]

        class Completions:
            def create(self, **_kwargs):
                return Completion()

        class Chat:
            completions = Completions()

        class Client:
            chat = Chat()

        snapshot = EnvironmentSnapshot(
            model_root=ROOT,
            models=[],
            gpus=[],
        )
        skill = SkillRegistry(SKILLS_ROOT).require(
            "llm-inference-performance"
        )
        reasoner = OpenAIReasoner(
            APISettings(
                api_key="not-sent",
                model="deepseek-v4-flash",
                base_url="https://api.deepseek.com",
            ),
            skill.root,
            client=Client(),
        )
        decision = reasoner.decide(
            [{"role": "user", "content": "目前完成了哪些测试？"}],
            snapshot,
            tools=[{
                "name": "InspectWorkspace",
                "description": "scan",
                "parameters": {"type": "object"},
            }],
        )
        self.assertEqual(decision.action, "tool_call")
        self.assertEqual(decision.tool_name, "InspectWorkspace")
        self.assertEqual(decision.arguments["max_items"], 3)

    def test_llm_plan_is_revalidated_against_local_environment(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            model = LocalModel(
                model_id="Llama-3.2-1B",
                path=root / "Llama-3.2-1B",
                architectures=["LlamaForCausalLM"],
                max_position_embeddings=8192,
            )
            snapshot = EnvironmentSnapshot(
                model_root=root,
                models=[model],
                gpus=[
                    GPUInfo(
                        gpu=index,
                        name="A800",
                        memory_used_mib=0,
                        memory_total_mib=81920,
                        utilization_pct=0,
                        idle=True,
                    )
                    for index in range(2)
                ],
            )
            decision = ChatDecision(
                action="propose_plan",
                message="建议测试端到端与硬件计数器。",
                objective="分析 Decode Attention 的 HBM 限制",
                model_id="Llama-3.2-1B",
                stages=["benchmark", "module-nsys", "strict-ncu"],
                batch_sizes=[1, 16],
                input_lens=[512],
                output_lens=[128],
                context_len=512,
                prior_decode_tokens=511,
                phases=["decode"],
                gpus=[0, 1],
                rationale="需要 NCU 实测 DRAM 指标。",
            )
            plan = build_plan_from_decision(
                decision,
                snapshot,
                planner_model="fake-model",
                results_root=root / "results",
            )
            self.assertEqual(plan.planner, "openai")
            self.assertEqual(plan.controls.gpus, [0, 1])
            self.assertEqual(
                plan.stages, ["benchmark", "module-nsys", "strict-ncu"]
            )
            self.assertEqual(
                plan.analysis.roofline_hardware_name,
                "NVIDIA A800-SXM4-80GB",
            )
            self.assertEqual(
                plan.analysis.roofline_parameter_source,
                "nvidia_smi_and_gpu_hardware_database",
            )
            self.assertTrue(plan.analysis.roofline_auto_detected)

            invalid = decision.model_copy(update={"gpus": [0, 7]})
            with self.assertRaisesRegex(ValueError, "不存在的 GPU"):
                build_plan_from_decision(
                    invalid,
                    snapshot,
                    planner_model="fake-model",
                    results_root=root / "results",
                )

    def test_decode1_prefill_probe_is_added_to_benchmark_matrix(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            model = LocalModel(
                model_id="Qwen2-MoE-1.5B",
                path=root / "Qwen2-MoE-1.5B",
                architectures=["Qwen2MoeForCausalLM"],
                max_position_embeddings=4096,
            )
            snapshot = EnvironmentSnapshot(
                model_root=root,
                models=[model],
                gpus=[
                    GPUInfo(
                        gpu=0,
                        name="A800",
                        memory_used_mib=0,
                        memory_total_mib=81920,
                        utilization_pct=0,
                        idle=True,
                    )
                ],
            )
            decision = ChatDecision(
                action="propose_plan",
                message="建议补测 decode=1 以支持 prefill Roofline。",
                objective="端到端测试并分开分析 prefill/decode Roofline",
                model_id="Qwen2-MoE-1.5B",
                stages=["moe-benchmark"],
                batch_sizes=[1],
                input_lens=[128],
                output_lens=[128, 256],
                include_decode1_prefill_probe=True,
                gpus=[0],
                rationale="需要 decode=1 作为 prefill/首 token proxy。",
            )
            plan = build_plan_from_decision(
                decision,
                snapshot,
                planner_model="fake-model",
                results_root=root / "results",
            )
            self.assertEqual(plan.matrix.output_lens, [1, 128, 256])
            self.assertTrue(plan.matrix.include_decode1_prefill_probe)

    def test_agent_prompts_for_decode1_probe_before_dry_run(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            snapshot = EnvironmentSnapshot(
                model_root=root,
                models=[LocalModel(
                    model_id="Qwen2-MoE-1.5B",
                    path=root / "Qwen2-MoE-1.5B",
                    architectures=["Qwen2MoeForCausalLM"],
                    max_position_embeddings=4096,
                )],
                gpus=[GPUInfo(
                    gpu=0,
                    name="A800",
                    memory_used_mib=0,
                    memory_total_mib=81920,
                    utilization_pct=0,
                    idle=True,
                )],
            )

            class Reasoner:
                def decide(self, _conversation, _snapshot, tools=None):
                    assert tools is not None
                    return ChatDecision(
                        action="tool_call",
                        message="我会调用计划生成工具。",
                        tool_name="ProposeExperimentPlan",
                        arguments={
                            "objective": "测试 MoE 端到端延迟吞吐",
                            "model_id": "Qwen2-MoE-1.5B",
                            "stages": ["moe-benchmark"],
                            "batch_sizes": [1],
                            "input_lens": [256],
                            "output_lens": [128, 256],
                            "gpus": [0],
                            "rationale": "用户要求端到端 MoE benchmark。",
                        },
                    )

            answers = iter(["y", "n", ""])
            output = StringIO()
            skill = SkillRegistry(SKILLS_ROOT).require(
                "llm-inference-performance"
            )
            with patch("testagent.chat.discover_environment", return_value=snapshot):
                result = ConversationAgent(
                    settings=APISettings(api_key="not-sent", model="fake-model"),
                    skill=skill,
                    adapter=PerformanceSkillAdapter(skill),
                    model_root=root,
                    runs_root=root / "runs",
                    results_root=root / "results",
                    input_fn=lambda _prompt: next(answers),
                    output=output,
                    reasoner=Reasoner(),
                ).run("测试moe端到端延迟吞吐，decode=128,256")
            self.assertEqual(result, 0)
            text = output.getvalue()
            self.assertIn("当前端到端 benchmark 没有包含 decode=1", text)
            self.assertIn("Prefill probe：启用，已包含 decode=1", text)
            self.assertIn("输入/输出长度：[256] / [1, 128, 256]", text)

    def test_registry_discovers_performance_skill(self) -> None:
        registry = SkillRegistry(SKILLS_ROOT)
        skill = registry.require("llm-inference-performance")
        self.assertTrue((skill.root / "SKILL.md").is_file())

    def test_rule_planner_escalates_to_ncu(self) -> None:
        decision = RuleBasedPlanner().decide(
            "分析 Decode Attention 的 KV Cache/HBM 访存瓶颈和 DRAM 指标"
        )
        self.assertEqual(
            decision.stages, ["benchmark", "module-nsys", "strict-ncu"]
        )

    def test_rule_planner_keeps_decode_throughput_at_model_level(self) -> None:
        decision = RuleBasedPlanner().decide(
            "测试不同 decode length 下的端到端吞吐和延迟"
        )
        self.assertEqual(decision.stages, ["benchmark"])

    def test_preview_builds_only_deterministic_skill_commands(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            plan = small_plan(root)
            plan.analysis = AnalysisConfig(
                trend_context=64,
                trend_decode=2,
                context_trend_bs=1,
                peak_tflops=300.0,
                memory_bandwidth_tb_s=1.8,
                dtype_bytes=2,
                close_threshold_pct=5.0,
            )
            skill = SkillRegistry(SKILLS_ROOT).require(
                "llm-inference-performance"
            )
            executor = AgentExecutor(
                plan,
                root / "runs" / plan.run_id,
                PerformanceSkillAdapter(skill),
            )
            commands = executor.preview()
            rendered = "\n".join(" ".join(command) for command in commands)
            self.assertEqual(commands[0][0], str(Path(sys.executable).absolute()))
            self.assertIn("preflight.py", rendered)
            self.assertIn("run_stage.py smoke", rendered)
            self.assertIn("--smoke-gpu 0", rendered)
            self.assertIn("run_stage.py benchmark", rendered)
            self.assertIn("--trend-context 64", rendered)
            self.assertIn("--trend-decode 2", rendered)
            self.assertIn("--peak-tflops 300.0", rendered)
            self.assertIn("--context-trend-bs 1", rendered)
            self.assertIn("validate_results.py strict-ncu", rendered)
            self.assertNotIn("shell=True", rendered)

    def test_moe_stage_primary_artifacts_do_not_raise_keyerror(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model_root = root / "models"
            model_dir = model_root / "Qwen2-MoE-1.5B"
            plan = ExperimentPlan(
                run_id="moe-unit-test",
                objective="测试 MoE 端到端吞吐",
                model_dir=model_dir,
                model_root=model_root,
                results_root=root / "results",
                stages=["moe-benchmark"],
                matrix=MatrixConfig(
                    batch_sizes=[1],
                    input_lens=[128],
                    output_lens=[128],
                ),
                controls=ControlConfig(gpus=[0]),
                analysis=AnalysisConfig(
                    peak_tflops=312.0,
                    memory_bandwidth_tb_s=2.03904,
                    roofline_hardware_name="测试 GPU",
                    roofline_parameter_source="unit_test",
                ),
            )
            skill = SkillRegistry(SKILLS_ROOT).require(
                "llm-inference-performance"
            )
            executor = AgentExecutor(
                plan,
                root / "runs" / plan.run_id,
                PerformanceSkillAdapter(skill),
            )
            artifact = executor._primary_artifact("moe-benchmark")
            self.assertEqual(artifact.name, "summary.csv")
            self.assertIn("cuda_graph_test", str(artifact))

    def test_plan_rejects_too_few_profile_gpus(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            plan = small_plan(root).model_dump()
            plan["matrix"]["batch_sizes"] = [1, 16]
            with self.assertRaises(ValueError):
                ExperimentPlan.model_validate(plan)

    def test_benchmark_plan_ignores_unused_ncu_target_length(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            plan = small_plan(root).model_dump()
            plan["stages"] = ["benchmark"]
            plan["controls"]["max_model_len"] = 128
            plan["matrix"]["context_len"] = 512
            plan["matrix"]["prior_decode_tokens"] = 511
            validated = ExperimentPlan.model_validate(plan)
            self.assertEqual(validated.stages, ["benchmark"])

    def test_explicit_module_nsys_plan_does_not_force_benchmark(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            snapshot = EnvironmentSnapshot(
                model_root=root / "models",
                models=[LocalModel(
                    model_id="Llama-3.2-1B",
                    path=root / "models" / "Llama-3.2-1B",
                    architectures=["LlamaForCausalLM"],
                    max_position_embeddings=8192,
                )],
                gpus=[GPUInfo(
                    gpu=0,
                    name="A800",
                    memory_used_mib=0,
                    memory_total_mib=81920,
                    utilization_pct=0,
                    idle=True,
                )],
            )
            decision = ChatDecision(
                action="propose_plan",
                message="只执行模块级 NSYS。",
                objective="分析 Attention 和 MLP 的 GPU 时间占比",
                model_id="Llama-3.2-1B",
                stages=["module-nsys"],
                batch_sizes=[1],
                input_lens=[128],
                output_lens=[2],
                gpus=[0],
                rationale="用户已经明确选择模块级 NSYS。",
            )
            plan = build_plan_from_decision(
                decision,
                snapshot,
                planner_model="fake-model",
                results_root=root / "results",
            )
            self.assertEqual(plan.stages, ["module-nsys"])
            self.assertNotIn("benchmark", plan.stages)


if __name__ == "__main__":
    unittest.main()
