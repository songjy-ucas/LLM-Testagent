from __future__ import annotations

import csv
import json
import sqlite3
import sys
import tempfile
import unittest
from argparse import Namespace
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from testagent.api import APISettings
from testagent.chat import ConversationAgent, _detailed_nsys_failure_summary
from testagent.environment import EnvironmentSnapshot, GPUInfo, LocalModel
from testagent.models import ChatDecision
from testagent.registry import PerformanceSkillAdapter, SkillRegistry
from testagent.tools import (
    DetailedNsysRequest,
    KernelNcuRequest,
    LogicalOperatorNcuRequest,
    selected_kernel_from_inventory,
)


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = (
    ROOT
    / "testagent"
    / "skills"
    / "llm-inference-performance"
    / "scripts"
)
sys.path.insert(0, str(SCRIPTS))

from kernel_inventory import (  # noqa: E402
    aggregate_instances,
    aggregate_logical_operator_kernels,
    aggregate_logical_operators,
    aggregate_modules,
    analyze_result_dir,
    parse_sqlite,
)
from analyze_kernel_ncu import (  # noqa: E402
    _bottleneck,
    _scheduler_execution_lines,
    _section_coverage,
)
from ncu_metrics import scheduler_execution_fields  # noqa: E402
from ncu_parallel import assign_scenarios_by_batch  # noqa: E402
import profile_detailed_kernels as detailed_profile  # noqa: E402
from profile_detailed_kernels import (  # noqa: E402
    collect_nsys_scenario,
    is_vllm_memory_profile_error,
    scenario_artifacts_complete,
    wait_for_gpu_memory_stable,
)
from profile_ncu_kernel import _validate_nsys_selection_contract  # noqa: E402
from profile_ncu_logical_operator import validate_metadata  # noqa: E402


def create_nsys_sqlite(path: Path, *, include_lm_head: bool = False) -> None:
    db = sqlite3.connect(path)
    db.executescript(
        """
        create table StringIds(id integer primary key, value text);
        create table NVTX_EVENTS(
            start integer not null,
            end integer,
            text text,
            textId integer
        );
        create table CUPTI_ACTIVITY_KIND_RUNTIME(
            start integer not null,
            end integer not null,
            correlationId integer
        );
        create table CUPTI_ACTIVITY_KIND_KERNEL(
            start integer not null,
            end integer not null,
            deviceId integer not null,
            streamId integer not null,
            correlationId integer,
            shortName integer not null,
            demangledName integer not null,
            gridX integer not null,
            gridY integer not null,
            gridZ integer not null,
            blockX integer not null,
            blockY integer not null,
            blockZ integer not null,
            staticSharedMemory integer not null,
            dynamicSharedMemory integer not null,
            registersPerThread integer not null
        );
        """
    )
    db.executemany(
        "insert into StringIds values (?,?)",
        [
            (1, "flash_fwd_kernel"),
            (2, "void flash_fwd_kernel<half>(Params)"),
            (3, "rms_norm_kernel"),
            (4, "void rms_norm_kernel<half>(Params)"),
            (5, "lm_head_gemm_kernel"),
            (6, "void lm_head_gemm_kernel<half>(Params)"),
        ],
    )
    for offset, iteration in ((0, 0), (1000, 1)):
        nvtx_rows = [
            (
                100 + offset,
                900 + offset,
                f"detailed_scenario_bs1_ctx64_decode2_iter{iteration}",
            ),
            (
                150 + offset,
                400 + offset,
                "detailed_phase_prefill_call1_tokens64",
            ),
            (
                500 + offset,
                850 + offset,
                "detailed_phase_decode_call1_tokens1",
            ),
            (
                160 + offset,
                300 + offset,
                "logical_op_prefill_qkv_proj_layer0",
            ),
            (
                505 + offset,
                530 + offset,
                "logical_op_decode_attention_layer0",
            ),
        ]
        if include_lm_head:
            nvtx_rows.extend([
                (
                    405 + offset,
                    480 + offset,
                    "detailed_phase_prefill_lm_head_call1_tokens64",
                ),
                (
                    410 + offset,
                    475 + offset,
                    "detailed_module_prefill_lm_head_call1_tokens1",
                ),
                (
                    415 + offset,
                    470 + offset,
                    "logical_op_prefill_lm_head_layer0",
                ),
            ])
        db.executemany(
            "insert into NVTX_EVENTS values (?,?,?,NULL)",
            nvtx_rows,
        )
        runtime_rows = [
            (170 + offset, 175 + offset, 10 + iteration * 10),
            (510 + offset, 515 + offset, 11 + iteration * 10),
            (520 + offset, 525 + offset, 12 + iteration * 10),
        ]
        if include_lm_head:
            runtime_rows.append(
                (420 + offset, 425 + offset, 13 + iteration * 10)
            )
        db.executemany(
            "insert into CUPTI_ACTIVITY_KIND_RUNTIME values (?,?,?)",
            runtime_rows,
        )
        kernel_rows = [
            (
                200 + offset,
                300 + offset,
                0,
                7,
                10 + iteration * 10,
                1,
                2,
                8,
                1,
                1,
                128,
                1,
                1,
                0,
                0,
                32,
            ),
            (
                600 + offset,
                660 + offset,
                0,
                7,
                11 + iteration * 10,
                3,
                4,
                4,
                1,
                1,
                128,
                1,
                1,
                0,
                0,
                16,
            ),
            (
                670 + offset,
                730 + offset,
                0,
                7,
                12 + iteration * 10,
                3,
                4,
                4,
                1,
                1,
                128,
                1,
                1,
                0,
                0,
                16,
            ),
        ]
        if include_lm_head:
            kernel_rows.append((
                440 + offset,
                490 + offset,
                0,
                7,
                13 + iteration * 10,
                5,
                6,
                2004,
                1,
                1,
                128,
                1,
                1,
                0,
                0,
                64,
            ))
        db.executemany(
            "insert into CUPTI_ACTIVITY_KIND_KERNEL values "
            "(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            kernel_rows,
        )
    db.commit()
    db.close()


class LogicalOperatorNcuValidationTests(unittest.TestCase):
    def test_prefill_lm_head_accepts_one_range_per_scheduler_forward(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            metadata = Path(directory) / "metadata.json"
            metadata.write_text(
                json.dumps({
                    "status": "completed",
                    "design": "strict_phase_logical_operator_v1",
                    "target_validation_passed": True,
                    "phase": "prefill",
                    "logical_operator": "lm_head",
                    "layer_index": 0,
                    "module_range_count": 2,
                    "prefill_validation": {
                        "chunk_actual_tokens": [16384, 16384],
                    },
                }),
                encoding="utf-8",
            )

            payload = validate_metadata(
                metadata,
                {
                    "phase": "prefill",
                    "batch_size": 128,
                    "context_len": 256,
                    "prior_decode_tokens": 0,
                },
                "lm_head",
                0,
            )

            self.assertEqual(payload["module_range_count"], 2)

    def test_scheduler_split_is_structured_for_csv_and_report(self) -> None:
        fields = scheduler_execution_fields(
            {
                "max_num_batched_tokens": 16384,
                "prefill_validation": {
                    "forward_count": 2,
                    "total_actual_tokens": 32768,
                    "chunk_actual_tokens": [16384, 16384],
                    "chunk_actual_batch_sizes": [64, 64],
                },
            },
            phase="prefill",
            logical_batch_size=128,
            context_len=256,
        )
        fields["launch_rows"] = 2

        self.assertTrue(fields["scheduler_split"])
        self.assertEqual(fields["profiled_forward_count"], 2)
        self.assertEqual(fields["actual_batch_sizes_per_forward"], "[64,64]")
        self.assertEqual(
            fields["scheduler_split_reason"],
            "logical_prefill_tokens_exceed_max_num_batched_tokens",
        )
        report = "\n".join(_scheduler_execution_lines(fields))
        self.assertIn("逻辑 Batch=128", report)
        self.assertIn("[64, 64]", report)
        self.assertIn("max_num_batched_tokens=16384", report)
        self.assertIn("2 个 CUDA kernel launch", report)

    def test_single_forward_is_recorded_without_split(self) -> None:
        fields = scheduler_execution_fields(
            {
                "max_num_batched_tokens": 16384,
                "prefill_validation": {
                    "forward_count": 1,
                    "total_actual_tokens": 16384,
                    "chunk_actual_tokens": [16384],
                    "chunk_actual_batch_sizes": [128],
                },
            },
            phase="prefill",
            logical_batch_size=128,
            context_len=128,
        )

        self.assertFalse(fields["scheduler_split"])
        self.assertEqual(fields["metrics_aggregation_scope"], "single_scheduler_forward")


class DetailedKernelTests(unittest.TestCase):
    def test_gpu_memory_stability_waits_for_consecutive_window(self) -> None:
        values = iter([70000, 69000, 68000, 68100, 68090, 68110])
        window = wait_for_gpu_memory_stable(
            3,
            samples=3,
            interval_seconds=0,
            tolerance_mib=32,
            timeout_seconds=1,
            query=lambda _gpu: next(values),
            sleeper=lambda _seconds: None,
        )
        self.assertEqual(window, [68100, 68090, 68110])

    def test_vllm_memory_profile_error_is_retryable(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "attempt.log"
            log.write_text(
                "AssertionError: Error in memory profiling. "
                "Initial free memory 70.39 GiB, "
                "current free memory 71.61 GiB.\n",
                encoding="utf-8",
            )
            self.assertTrue(is_vllm_memory_profile_error(log))
            log.write_text(
                "torch.OutOfMemoryError: CUDA out of memory\n",
                encoding="utf-8",
            )
            self.assertFalse(is_vllm_memory_profile_error(log))

    def test_memory_profile_interference_retries_only_scenario(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            report = root / "scenario.nsys-rep"
            sqlite_path = root / "scenario.sqlite"
            metadata = root / "scenario.json"
            canonical_log = root / "scenario_nsys.log"
            current = {
                "batch_size": 16,
                "context_len": 128,
                "decode_len": 128,
            }
            calls = 0

            def fake_run_logged(
                _command: list[str],
                log: Path,
                _env: dict[str, str],
                _label: str,
                _heartbeat: float,
                _dry_run: bool,
            ) -> int:
                nonlocal calls
                calls += 1
                if calls == 1:
                    log.write_text(
                        "AssertionError: Error in memory profiling. "
                        "Initial free memory 70.39 GiB, "
                        "current free memory 71.61 GiB.\n",
                        encoding="utf-8",
                    )
                    report.write_bytes(b"failed startup trace")
                    return 1
                log.write_text("completed\n", encoding="utf-8")
                report.write_bytes(b"valid report")
                metadata.write_text(
                    json.dumps({
                        "status": "completed",
                        "design": "detailed_kernel_nsys_v1",
                        **current,
                        "profile_iters": 1,
                        "records": [{"profile_iter": 0}],
                    }),
                    encoding="utf-8",
                )
                return 0

            with (
                patch.object(
                    detailed_profile,
                    "wait_for_gpu_memory_stable",
                    return_value=[70000, 70000, 70000],
                ),
                patch.object(
                    detailed_profile,
                    "run_logged",
                    side_effect=fake_run_logged,
                ),
                patch.object(detailed_profile.time, "sleep"),
            ):
                result = collect_nsys_scenario(
                    command=["nsys", "profile"],
                    report=report,
                    sqlite_path=sqlite_path,
                    metadata=metadata,
                    canonical_log=canonical_log,
                    env={},
                    label="test",
                    heartbeat_seconds=1,
                    gpu=3,
                    current=current,
                    profile_iters=1,
                    stability_samples=3,
                    stability_interval_seconds=0,
                    stability_tolerance_mib=64,
                    stability_timeout_seconds=1,
                    memory_profile_retries=2,
                    retry_backoff_seconds=0,
                )
            self.assertEqual(result["status"], "collected")
            self.assertEqual(result["attempts"], 2)
            self.assertEqual(calls, 2)
            self.assertTrue((root / "scenario_nsys_attempt1.log").is_file())
            self.assertTrue((root / "scenario_nsys_attempt2.log").is_file())
            self.assertEqual(
                canonical_log.read_text(encoding="utf-8"), "completed\n"
            )

    def test_resume_requires_report_metadata_and_valid_sqlite(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            report = root / "scenario.nsys-rep"
            sqlite_path = root / "scenario.sqlite"
            metadata = root / "scenario.json"
            current = {
                "batch_size": 1,
                "context_len": 64,
                "decode_len": 2,
            }
            report.write_bytes(b"valid report")
            create_nsys_sqlite(sqlite_path)
            metadata.write_text(
                json.dumps({
                    "status": "completed",
                    "design": "detailed_kernel_nsys_v1",
                    **current,
                    "profile_iters": 2,
                    "records": [
                        {"profile_iter": 0},
                        {"profile_iter": 1},
                    ],
                }),
                encoding="utf-8",
            )
            self.assertTrue(
                scenario_artifacts_complete(
                    report, sqlite_path, metadata, current, 2
                )
            )
            metadata.unlink()
            self.assertFalse(
                scenario_artifacts_complete(
                    report, sqlite_path, metadata, current, 2
                )
            )

    def test_agent_failure_summary_reports_exact_scenario(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            result_dir = Path(directory)
            (result_dir / "scenario_status.json").write_text(
                json.dumps({
                    "completed": 15,
                    "failed": 1,
                    "scenarios": [{
                        "trace_name": "s05_bs16_ctx128_decode128",
                        "gpu": 1,
                        "status": "failed",
                        "attempts": 3,
                        "error_kind": "vllm_memory_profiling_interference",
                        "log": "/tmp/s05.log",
                    }],
                }),
                encoding="utf-8",
            )
            summary = _detailed_nsys_failure_summary(result_dir)
            self.assertIn("Completed scenarios: 15; failed scenarios: 1", summary)
            self.assertIn("s05_bs16_ctx128_decode128", summary)
            self.assertIn("vllm_memory_profiling_interference", summary)

    def test_ncu_parallel_scheduler_keeps_batch_groups_together(self) -> None:
        scenarios = [
            {
                "phase": "decode",
                "batch_size": 16,
                "context_len": 128,
                "prior_decode_tokens": 127,
            },
            {
                "phase": "prefill",
                "batch_size": 1,
                "context_len": 256,
                "prior_decode_tokens": 0,
            },
            {
                "phase": "decode",
                "batch_size": 1,
                "context_len": 128,
                "prior_decode_tokens": 127,
            },
            {
                "phase": "decode",
                "batch_size": 64,
                "context_len": 128,
                "prior_decode_tokens": 127,
            },
        ]
        assignments = assign_scenarios_by_batch(scenarios, [3, 5])
        self.assertEqual([gpu for gpu, _queue in assignments], [3, 5])
        self.assertEqual(
            [
                sorted({item["batch_size"] for item in queue})
                for _gpu, queue in assignments
            ],
            [[1, 64], [16]],
        )
        owners = {
            item["batch_size"]: gpu
            for gpu, queue in assignments
            for item in queue
        }
        self.assertEqual(owners[1], 3)
        self.assertEqual(owners[16], 5)
        self.assertEqual(owners[64], 3)

    def test_lm_head_module_logical_operator_and_kernel_are_attributed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            sqlite_path = Path(directory) / "trace.sqlite"
            create_nsys_sqlite(sqlite_path, include_lm_head=True)
            instances, stats = parse_sqlite(
                sqlite_path, model="llama", gpu=0
            )
            lm_head = [
                row
                for row in instances
                if row["logical_operator"] == "lm_head"
            ]
            self.assertEqual(len(lm_head), 2)
            self.assertEqual(
                {row["module"] for row in lm_head}, {"lm_head"}
            )
            self.assertEqual(
                {row["phase"] for row in lm_head}, {"prefill"}
            )
            self.assertEqual(
                {row["kernel_short_name"] for row in lm_head},
                {"lm_head_gemm_kernel"},
            )
            self.assertEqual(stats["module_range_count"], 2)
            scenario_rows, importance = aggregate_modules(instances)
            lm_head_modules = [
                row for row in scenario_rows if row["module"] == "lm_head"
            ]
            self.assertEqual(len(lm_head_modules), 1)
            self.assertTrue(
                any(row["module"] == "lm_head" for row in importance)
            )

    def test_logical_operator_aggregation_uses_stable_call_site(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            sqlite_path = Path(directory) / "trace.sqlite"
            create_nsys_sqlite(sqlite_path)
            instances, stats = parse_sqlite(
                sqlite_path, model="llama", gpu=0
            )
            scenario_rows, importance = aggregate_logical_operators(instances)
            self.assertEqual(stats["logical_range_count"], 4)
            self.assertEqual(
                {
                    (row["phase"], row["logical_operator"])
                    for row in scenario_rows
                },
                {("prefill", "qkv_proj"), ("decode", "attention")},
            )
            self.assertTrue(
                all(row["recommended_for_ncu"] for row in importance)
            )
            expanded_instances = [dict(row) for row in instances]
            second_attention_launch = [
                row
                for row in expanded_instances
                if row["phase"] == "decode"
                and row["profile_iter"] == 0
            ][1]
            second_attention_launch.update({
                "kernel_short_name": "splitKreduce_kernel",
                "kernel_demangled_name": "void cublasLt::splitKreduce_kernel",
                "kernel_category": "gemm",
            })
            expanded_scenarios, _ = aggregate_logical_operators(
                expanded_instances
            )
            breakdown = aggregate_logical_operator_kernels(
                expanded_instances, expanded_scenarios
            )
            attention_children = [
                row
                for row in breakdown
                if row["phase"] == "decode"
                and row["logical_operator"] == "attention"
            ]
            self.assertEqual(len(attention_children), 2)
            self.assertEqual(
                {
                    row["logical_operator_kernel_count"]
                    for row in attention_children
                },
                {2},
            )
            self.assertAlmostEqual(
                sum(
                    row["logical_operator_time_pct"]
                    for row in attention_children
                ),
                100.0,
            )

    def test_ncu_rejects_kernel_directory_slug_before_gpu_execution(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            result_dir = Path(directory)
            slug = "ampere_kernel_123456789a"
            manifest = result_dir / "kernel_ncu" / slug / "manifest.json"
            manifest.parent.mkdir(parents=True)
            manifest.write_text(json.dumps({
                "candidate_id": "K-source",
                "kernel_name": "ampere_kernel",
            }), encoding="utf-8")
            args = Namespace(
                kernel_name=slug,
                kernel_name_base="function",
                candidate_id="",
                scenarios=[],
            )
            with self.assertRaisesRegex(
                SystemExit, "目录 slug，而不是 CUDA function"
            ):
                _validate_nsys_selection_contract(args, result_dir)

    def test_ncu_rejects_candidate_on_unobserved_shape(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            result_dir = Path(directory)
            analysis = result_dir / "kernel_analysis"
            analysis.mkdir()
            with (analysis / "kernel_inventory.csv").open(
                "w", newline="", encoding="utf-8"
            ) as stream:
                writer = csv.DictWriter(stream, fieldnames=[
                    "candidate_id",
                    "phase",
                    "batch_size",
                    "input_len",
                    "output_len",
                    "ncu_kernel_name_base",
                    "ncu_kernel_name",
                ])
                writer.writeheader()
                writer.writerow({
                    "candidate_id": "K-source",
                    "phase": "decode",
                    "batch_size": 1,
                    "input_len": 128,
                    "output_len": 128,
                    "ncu_kernel_name_base": "demangled",
                    "ncu_kernel_name": "ampere_kernel",
                })
            args = Namespace(
                kernel_name="ampere_kernel",
                kernel_name_base="demangled",
                candidate_id="K-source",
                scenarios=[{
                    "phase": "decode",
                    "batch_size": 128,
                    "context_len": 256,
                    "prior_decode_tokens": 255,
                }],
            )
            with self.assertRaisesRegex(
                SystemExit, "未经 NSYS 观察的场景"
            ):
                _validate_nsys_selection_contract(args, result_dir)

    def test_ncu_four_section_coverage_and_bottleneck(self) -> None:
        row = {
            "sm__throughput.avg.pct_of_peak_sustained_elapsed": "34",
            "gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed": "62",
            "l1tex__t_sector_hit_rate.pct": "0",
            "lts__t_sector_hit_rate.pct": "45",
            "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed": "34",
            "sm__warps_active.avg.pct_of_peak_sustained_active": "11",
            "sm__maximum_warps_per_active_cycle_pct": "12.5",
        }
        self.assertTrue(all(_section_coverage([row]).values()))
        self.assertIn(
            "memory-bound",
            _bottleneck({
                "sm_throughput_pct": 34.0,
                "dram_throughput_pct": 62.0,
                "achieved_occupancy_pct": 11.0,
            }),
        )

    def test_nsys_sqlite_is_attributed_and_ranked(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            sqlite_path = Path(directory) / "bs1.sqlite"
            create_nsys_sqlite(sqlite_path)
            instances, stats = parse_sqlite(
                sqlite_path,
                model="Llama-3.2-1B",
                gpu=0,
            )
            self.assertEqual(len(instances), 6)
            self.assertEqual(stats["scenario_count"], 2)
            prefill = [row for row in instances if row["phase"] == "prefill"]
            self.assertEqual(
                {row["kernel_category"] for row in prefill}, {"attention"}
            )
            decode = [row for row in instances if row["phase"] == "decode"]
            self.assertEqual(
                {row["kernel_category"] for row in decode}, {"normalization"}
            )

            rows = aggregate_instances(instances)
            rms = next(
                row
                for row in rows
                if row["phase"] == "decode"
                and row["kernel_short_name"] == "rms_norm_kernel"
            )
            self.assertEqual(rms["profile_iteration_count"], 2)
            self.assertEqual(rms["call_count"], 4)
            self.assertEqual(rms["calls_per_iteration"], 2)
            self.assertEqual(rms["dominant_launch_config_pct"], 100)
            self.assertEqual(rms["stability_evidence"], "repeated_profile_iterations")
            self.assertTrue(str(rms["candidate_id"]).startswith("K-"))
            self.assertEqual(rms["priority_rank"], 1)

    def test_independent_analysis_writes_all_kernel_chart_and_report(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            result_dir = Path(directory) / "detailed_kernel_test_llama"
            nsys_dir = result_dir / "nsys"
            nsys_dir.mkdir(parents=True)
            sqlite_path = nsys_dir / "s01_bs1_ctx64_decode2.sqlite"
            create_nsys_sqlite(sqlite_path)
            sqlite_path.with_suffix(".nsys-rep").write_bytes(b"test")
            (result_dir / "manifest.json").write_text(
                """
{
  "design": "detailed_kernel_nsys_v1",
  "model": "/models/Llama-3.2-1B",
  "profile_iters": 2,
  "assignments": [
    {
      "trace_name": "s01_bs1_ctx64_decode2",
      "gpu": 0,
      "batch_size": 1,
      "context_len": 64,
      "decode_len": 2
    }
  ]
}
""".strip()
                + "\n",
                encoding="utf-8",
            )
            raw_dir = result_dir / "raw"
            raw_dir.mkdir()
            (raw_dir / "s01_bs1_ctx64_decode2.json").write_text(
                json.dumps({
                    "status": "completed",
                    "design": "detailed_kernel_nsys_v1",
                    "batch_size": 1,
                    "context_len": 64,
                    "decode_len": 2,
                    "profile_iters": 2,
                    "records": [
                        {"profile_iter": 0},
                        {"profile_iter": 1},
                    ],
                })
                + "\n",
                encoding="utf-8",
            )
            result = analyze_result_dir(result_dir)
            output_dir = Path(result["output_dir"])
            inventory_path = output_dir / "kernel_inventory.csv"
            recommendations_path = output_dir / "kernel_recommendations.csv"
            report_path = output_dir / "kernel_inventory_report.md"
            chart_index = output_dir / "chart_artifacts.csv"
            self.assertTrue(inventory_path.is_file())
            self.assertTrue(recommendations_path.is_file())
            self.assertTrue(report_path.is_file())
            self.assertTrue(chart_index.is_file())
            self.assertTrue(
                (output_dir / "logical_operator_scenarios.csv").is_file()
            )
            self.assertTrue(
                (output_dir / "logical_operator_importance.csv").is_file()
            )
            self.assertTrue(
                (output_dir / "logical_operator_kernels.csv").is_file()
            )
            self.assertTrue(
                (
                    output_dir
                    / "logical_operator_chart_artifacts.csv"
                ).is_file()
            )
            self.assertTrue(
                (
                    output_dir / "charts" / "logical_operator_importance.svg"
                ).is_file()
            )
            self.assertTrue((output_dir / "validation.json").is_file())
            with inventory_path.open(newline="", encoding="utf-8") as stream:
                inventory = list(csv.DictReader(stream))
            self.assertEqual(len(inventory), 2)
            with chart_index.open(newline="", encoding="utf-8") as stream:
                charts = list(csv.DictReader(stream))
            self.assertEqual(len(charts), 3)
            self.assertIn("all", {row["phase"] for row in charts})
            for row in charts:
                self.assertTrue(Path(row["chart"]).is_file())
            report = report_path.read_text(encoding="utf-8")
            self.assertIn("不读取或调用旧 `module_analysis.py`", report)
            self.assertIn("跨场景逻辑算子重要性", report)
            self.assertIn("逻辑算子及其 CUDA Kernel 构成", report)
            self.assertIn("全部 CUDA Kernel 统计", report)

    def test_candidate_resolves_to_controlled_ncu_request(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            result_dir = Path(directory)
            analysis = result_dir / "kernel_analysis"
            analysis.mkdir()
            path = analysis / "kernel_recommendations.csv"
            with path.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(
                    stream,
                    fieldnames=[
                        "candidate_id",
                        "ncu_kernel_name_base",
                        "ncu_kernel_name",
                    ],
                )
                writer.writeheader()
                writer.writerow({
                    "candidate_id": "K-123456789abc",
                    "ncu_kernel_name_base": "demangled",
                    "ncu_kernel_name": "void flash_fwd_kernel<half>(Params)",
                })
            base, name = selected_kernel_from_inventory(
                result_dir, "K-123456789abc"
            )
            self.assertEqual(
                (base, name),
                ("demangled", "void flash_fwd_kernel<half>(Params)"),
            )

            request = KernelNcuRequest(
                python=Path("/venv/bin/python"),
                script=Path("/project/profile_ncu_kernel.py"),
                model_root=Path("/models"),
                model_dir=Path("/models/Llama-3.2-1B"),
                result_dir=result_dir,
                candidate_id="K-123456789abc",
                kernel_name=name,
                kernel_name_base=base,
                scenarios=(
                    {
                        "phase": "decode",
                        "batch_size": 1,
                        "context_len": 64,
                        "decode_len": 4,
                        "prior_decode_tokens": 3,
                    },
                    {
                        "phase": "prefill",
                        "batch_size": 16,
                        "context_len": 128,
                        "decode_len": 1,
                        "prior_decode_tokens": 0,
                    },
                ),
                gpus=(0, 1),
            )
            command = request.command(dry_run=True)
            self.assertIn("--kernel-name", command)
            self.assertIn("void flash_fwd_kernel<half>(Params)", command)
            self.assertEqual(command.count("--scenario"), 2)
            self.assertEqual(command[-1], "--dry-run")

    def test_agent_exposes_independent_nsys_tool_and_builds_request(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            model_path = root / "models" / "Llama-3.2-1B"
            model_path.mkdir(parents=True)
            (model_path / "config.json").write_text(
                json.dumps({
                    "model_type": "llama",
                    "num_hidden_layers": 16,
                    "max_position_embeddings": 8192,
                }),
                encoding="utf-8",
            )
            snapshot = EnvironmentSnapshot(
                model_root=model_path.parent,
                models=[
                    LocalModel(
                        model_id="Llama-3.2-1B",
                        path=model_path,
                        architectures=["LlamaForCausalLM"],
                        max_position_embeddings=8192,
                    )
                ],
                gpus=[
                    GPUInfo(
                        gpu=0,
                        name="A800",
                        memory_used_mib=0,
                        memory_total_mib=81920,
                        utilization_pct=0,
                        idle=True,
                    ),
                    GPUInfo(
                        gpu=1,
                        name="A800",
                        memory_used_mib=10,
                        memory_total_mib=81920,
                        utilization_pct=0,
                        idle=True,
                    ),
                ],
            )
            skill = SkillRegistry(
                ROOT / "testagent" / "skills"
            ).require("llm-inference-performance")
            agent = ConversationAgent(
                settings=APISettings(api_key="not-sent", model="fake-model"),
                skill=skill,
                adapter=PerformanceSkillAdapter(skill),
                model_root=model_path.parent,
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
            catalog = executor.catalog()
            names = {item["name"] for item in catalog}
            self.assertIn("ProfileDetailedKernels", names)
            self.assertIn("AnalyzeNsysKernels", names)
            self.assertIn("ProfileSelectedKernel", names)
            self.assertIn("ProfileLogicalOperator", names)
            self.assertIn("InspectGPUHardware", names)
            ncu_descriptions = {
                item["name"]: item["description"]
                for item in catalog
                if item["name"] in {
                    "ProfileSelectedKernel", "ProfileLogicalOperator"
                }
            }
            self.assertTrue(
                all("不同 GPU" in text for text in ncu_descriptions.values())
            )
            hardware = executor.execute("InspectGPUHardware", {})
            self.assertIn("已匹配 `nvidia-a800-sxm4-80gb`", hardware.observation)
            self.assertIn("2.03904 TB/s", hardware.observation)
            result = executor.execute(
                "ProfileDetailedKernels",
                {
                    "model_id": "Llama-3.2-1B",
                    "scenarios": [
                        {
                            "batch_size": 1,
                            "context_len": 64,
                            "decode_len": 2,
                        }
                    ],
                    "gpus": [0],
                    "profile_iters": 3,
                },
            )
            self.assertIsInstance(result.data, DetailedNsysRequest)
            request = result.data
            assert isinstance(request, DetailedNsysRequest)
            self.assertIn("detailed_kernel_", request.result_dir.name)
            self.assertIn("profile_detailed_kernels.py", str(request.script))
            self.assertNotIn("profile_modules.py", " ".join(request.command()))
            self.assertEqual(request.command().count("--scenario"), 1)

            detailed_result = root / "results" / "detailed_kernel_test_llama"
            analysis = detailed_result / "kernel_analysis"
            analysis.mkdir(parents=True)
            (detailed_result / "manifest.json").write_text(
                json.dumps({
                    "design": "detailed_kernel_nsys_v1",
                    "model": str(model_path),
                })
                + "\n",
                encoding="utf-8",
            )
            with (
                analysis / "kernel_recommendations.csv"
            ).open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(
                    stream,
                    fieldnames=[
                        "candidate_id",
                        "ncu_kernel_name_base",
                        "ncu_kernel_name",
                    ],
                )
                writer.writeheader()
                writer.writerow({
                    "candidate_id": "K-selected",
                    "ncu_kernel_name_base": "demangled",
                    "ncu_kernel_name": "void selected_kernel(Params)",
                })
            ncu_result = executor.execute(
                "ProfileSelectedKernel",
                {
                    "model_id": "Llama-3.2-1B",
                    "result_dir": str(detailed_result),
                    "candidate_id": "K-selected",
                    "scenarios": [
                        {
                            "phase": "decode",
                            "batch_size": 1,
                            "context_len": 64,
                            "decode_len": 2,
                        },
                        {
                            "phase": "prefill",
                            "batch_size": 16,
                            "context_len": 128,
                            "decode_len": 1,
                        },
                    ],
                },
            )
            self.assertIsInstance(ncu_result.data, KernelNcuRequest)
            ncu_request = ncu_result.data
            assert isinstance(ncu_request, KernelNcuRequest)
            self.assertEqual(
                ncu_request.kernel_name,
                "void selected_kernel(Params)",
            )
            self.assertEqual(ncu_request.kernel_name_base, "demangled")
            self.assertEqual(ncu_request.gpus, (0, 1))

            logical_result = executor.execute(
                "ProfileLogicalOperator",
                {
                    "model_id": "Llama-3.2-1B",
                    "logical_operator": "attention",
                    "scenarios": [
                        {
                            "phase": "decode",
                            "batch_size": 1,
                            "context_len": 64,
                            "decode_len": 2,
                        },
                        {
                            "phase": "decode",
                            "batch_size": 16,
                            "context_len": 128,
                            "decode_len": 32,
                        },
                    ],
                    "layer_index": 0,
                },
            )
            self.assertIsInstance(
                logical_result.data, LogicalOperatorNcuRequest
            )
            logical_request = logical_result.data
            assert isinstance(logical_request, LogicalOperatorNcuRequest)
            command = logical_request.command(dry_run=True)
            self.assertNotIn("--kernel-name", command)
            self.assertEqual(command.count("--scenario"), 2)
            self.assertIn("--logical-operator", command)
            self.assertEqual(logical_request.gpus, (0, 1))

            lm_head_result = executor.execute(
                "ProfileLogicalOperator",
                {
                    "model_id": "Llama-3.2-1B",
                    "logical_operator": "lm_head",
                    "scenarios": [
                        {
                            "phase": "decode",
                            "batch_size": 1,
                            "context_len": 64,
                            "decode_len": 2,
                        }
                    ],
                    "layer_index": 0,
                    "gpus": [0],
                },
            )
            self.assertIsInstance(
                lm_head_result.data, LogicalOperatorNcuRequest
            )
            lm_head_request = lm_head_result.data
            assert isinstance(lm_head_request, LogicalOperatorNcuRequest)
            self.assertIn("lm_head", lm_head_request.command(dry_run=True))

    def test_independent_nsys_requires_explicit_confirmation(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            model_path = root / "models" / "Llama-3.2-1B"
            snapshot = EnvironmentSnapshot(
                model_root=model_path.parent,
                models=[
                    LocalModel(
                        model_id="Llama-3.2-1B",
                        path=model_path,
                        architectures=["LlamaForCausalLM"],
                        max_position_embeddings=8192,
                    )
                ],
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

            class Reasoner:
                def decide(self, _conversation, _snapshot, tools=None):
                    assert tools is not None
                    return ChatDecision(
                        action="tool_call",
                        message="创建独立 NSYS 请求。",
                        tool_name="ProfileDetailedKernels",
                        arguments={
                            "model_id": "Llama-3.2-1B",
                            "scenarios": [
                                {
                                    "batch_size": 1,
                                    "context_len": 64,
                                    "decode_len": 2,
                                }
                            ],
                            "gpus": [0],
                            "profile_iters": 3,
                        },
                    )

            answers = iter(["n"])

            def input_fn(_prompt: str) -> str:
                try:
                    return next(answers)
                except StopIteration as error:
                    raise EOFError from error

            skill = SkillRegistry(
                ROOT / "testagent" / "skills"
            ).require("llm-inference-performance")
            output = StringIO()
            agent = ConversationAgent(
                settings=APISettings(api_key="not-sent", model="fake-model"),
                skill=skill,
                adapter=PerformanceSkillAdapter(skill),
                model_root=model_path.parent,
                runs_root=root / "runs",
                results_root=root / "results",
                input_fn=input_fn,
                output=output,
                reasoner=Reasoner(),
            )
            with (
                patch(
                    "testagent.chat.discover_environment",
                    return_value=snapshot,
                ),
                patch("testagent.chat.run_detailed_nsys_request") as run_nsys,
            ):
                result = agent.run("统计全部 CUDA kernel")
            self.assertEqual(result, 0)
            run_nsys.assert_not_called()
            self.assertIn("只有下面确认通过后才会启动模型", output.getvalue())


if __name__ == "__main__":
    unittest.main()
