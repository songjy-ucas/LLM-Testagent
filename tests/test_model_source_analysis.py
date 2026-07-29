from __future__ import annotations

import csv
import json
import tempfile
import unittest
from io import StringIO
from pathlib import Path

from testagent.api import APISettings
from testagent.chat import ConversationAgent
from testagent.environment import EnvironmentSnapshot, LocalModel
from testagent.model_source_analysis import analyze_model_source
from testagent.registry import PerformanceSkillAdapter, SkillRegistry
from testagent.tools import find_workspace_files, resolve_model_source


ROOT = Path(__file__).resolve().parents[1]
SKILLS_ROOT = ROOT / "testagent" / "skills"


SAMPLE_SOURCE = """\
from torch import nn
from vllm.model_executor.layers.linear import QKVParallelLinear, RowParallelLinear

class DemoAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.qkv_proj = QKVParallelLinear(
            hidden_size=config.hidden_size,
            head_size=config.head_dim,
            total_num_heads=config.num_attention_heads,
            total_num_kv_heads=config.num_key_value_heads,
        )
        self.o_proj = RowParallelLinear(
            input_size=config.hidden_size,
            output_size=config.hidden_size,
        )

    def forward(self, hidden_states):
        qkv, _ = self.qkv_proj(hidden_states)
        q, k, v = qkv.split([1, 1, 1], dim=-1)
        return self.o_proj(q)

class DemoDecoderLayer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.self_attn = DemoAttention(config)

    def forward(self, hidden_states):
        return self.self_attn(hidden_states)
"""


class ModelSourceAnalysisTests(unittest.TestCase):
    def test_static_analysis_writes_structure_operator_and_manifest_artifacts(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "vllm" / "model_executor" / "models" / "demo.py"
            source.parent.mkdir(parents=True)
            source.write_text(SAMPLE_SOURCE, encoding="utf-8")
            config = root / "models" / "Demo" / "config.json"
            config.parent.mkdir(parents=True)
            config.write_text(
                json.dumps({
                    "architectures": ["DemoForCausalLM"],
                    "hidden_size": 3072,
                    "intermediate_size": 8192,
                    "num_hidden_layers": 28,
                    "num_attention_heads": 24,
                    "num_key_value_heads": 8,
                    "head_dim": 128,
                    "torch_dtype": "bfloat16",
                }),
                encoding="utf-8",
            )

            result = analyze_model_source(
                source_path=source,
                output_root=root / "results" / "model",
                config_path=config,
                model_id="Demo",
                timestamp="unit",
            )

            self.assertEqual(
                result.result_dir,
                (root / "results" / "model" / "demo_unit").resolve(),
            )
            for artifact in (
                result.report_path,
                result.operator_csv_path,
                result.structure_json_path,
                result.manifest_path,
            ):
                self.assertTrue(artifact.is_file(), artifact)
            report = result.report_path.read_text(encoding="utf-8")
            self.assertIn("# 模型源码静态分析", report)
            self.assertIn("## 模型结构框架", report)
            self.assertIn("## 算子清单", report)
            self.assertIn("DemoAttention", report)
            self.assertIn("qkv_proj", report)
            self.assertIn("线性层 / GEMM", report)
            self.assertIn("源码级理论分析", report)
            self.assertNotIn("# Static model-source analysis", report)
            self.assertNotIn("## Operator catalog", report)
            structure = json.loads(
                result.structure_json_path.read_text(encoding="utf-8")
            )
            self.assertEqual(structure["config"]["hidden_size"], 3072)
            self.assertEqual(structure["analysis_kind"], "static_model_source")
            with result.operator_csv_path.open(
                newline="", encoding="utf-8"
            ) as stream:
                rows = list(csv.DictReader(stream))
            self.assertTrue(
                any(row["attribute"] == "qkv_proj" for row in rows)
            )
            self.assertTrue(
                any(row["attribute"] == "o_proj" for row in rows)
            )
            self.assertTrue(
                all(
                    "Usually dispatched" not in row["possible_runtime_implementation"]
                    for row in rows
                )
            )

    def test_scanner_prefers_vllm_model_executor_exact_match(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            preferred = (
                root / "env" / "site-packages" / "vllm"
                / "model_executor" / "models" / "llama.py"
            )
            other = (
                root / "env" / "site-packages" / "transformers"
                / "models" / "llama" / "modeling_llama.py"
            )
            preferred.parent.mkdir(parents=True)
            other.parent.mkdir(parents=True)
            preferred.write_text("class Llama: pass\n", encoding="utf-8")
            other.write_text("class Llama: pass\n", encoding="utf-8")

            matches = find_workspace_files(
                search_root=root,
                query="llama.py",
            )
            self.assertEqual(matches[0], preferred.resolve())
            selected, all_matches = resolve_model_source(
                workspace_root=root,
                source_query="llama.py",
            )
            self.assertEqual(selected, preferred.resolve())
            self.assertIn(other.resolve(), all_matches)

    def test_agent_catalog_exposes_scan_and_model_analysis_tools(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            source = (
                root / "envs" / "vllm" / "site-packages" / "vllm"
                / "model_executor" / "models" / "llama.py"
            )
            source.parent.mkdir(parents=True)
            source.write_text(SAMPLE_SOURCE, encoding="utf-8")
            model_dir = root / "models" / "Llama-3.2-3B"
            model_dir.mkdir(parents=True)
            (model_dir / "config.json").write_text(
                json.dumps({
                    "architectures": ["LlamaForCausalLM"],
                    "hidden_size": 3072,
                    "intermediate_size": 8192,
                    "num_hidden_layers": 28,
                    "num_attention_heads": 24,
                    "num_key_value_heads": 8,
                    "head_dim": 128,
                }),
                encoding="utf-8",
            )
            snapshot = EnvironmentSnapshot(
                model_root=root / "models",
                models=[
                    LocalModel(
                        model_id="Llama-3.2-3B",
                        path=model_dir,
                        architectures=["LlamaForCausalLM"],
                        max_position_embeddings=8192,
                    )
                ],
                gpus=[],
            )
            skill = SkillRegistry(SKILLS_ROOT).require(
                "llm-inference-performance"
            )
            agent = ConversationAgent(
                settings=APISettings(api_key="not-sent", model="fake"),
                skill=skill,
                adapter=PerformanceSkillAdapter(skill),
                model_root=root / "models",
                runs_root=root / "runs",
                results_root=root / "results",
                input_fn=lambda _prompt: "",
                output=StringIO(),
                reasoner=object(),
            )
            executor = agent._build_tool_executor(
                snapshot,
                last_plan=None,
                last_run_dir=None,
            )
            catalog = {item["name"]: item for item in executor.catalog()}
            self.assertIn("InspectGPUHardware", catalog)
            self.assertIn("file_query", catalog["InspectWorkspace"]["parameters"]["properties"])
            self.assertIn("AnalyzeModelSource", catalog)

            scan = executor.execute(
                "InspectWorkspace",
                {"file_query": "llama.py", "max_items": 5},
            )
            self.assertIn(str(source), scan.observation)
            analysis = executor.execute(
                "AnalyzeModelSource",
                {
                    "source_query": "llama.py",
                    "model_id": "Llama-3.2-3B",
                },
            )
            self.assertIn("模型源码分析已完成", analysis.observation)
            result_dir = Path(analysis.data["result_dir"])
            self.assertEqual(result_dir.parent, root / "results" / "model")
            self.assertTrue(Path(analysis.data["report"]).is_file())


if __name__ == "__main__":
    unittest.main()
