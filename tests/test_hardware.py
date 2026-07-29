from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from testagent.analysis_ui import DataCatalog
from testagent.environment import GPUInfo
from testagent.hardware import (
    DEFAULT_GPU_HARDWARE_DATABASE,
    inspect_gpu_hardware_database,
    load_gpu_hardware_profiles,
    resolve_roofline_hardware,
)
from testagent.models import AnalysisConfig


def gpu(index: int, name: str, memory_total_mib: int) -> GPUInfo:
    return GPUInfo(
        gpu=index,
        name=name,
        memory_used_mib=0,
        memory_total_mib=memory_total_mib,
        utilization_pct=0,
        idle=True,
    )


class RooflineHardwareTests(unittest.TestCase):
    def test_analysis_config_has_no_gpu_fallback_defaults(self) -> None:
        config = AnalysisConfig()
        self.assertIsNone(config.peak_tflops)
        self.assertIsNone(config.memory_bandwidth_tb_s)

    def test_a800_sxm_is_resolved_from_nvidia_smi_identity(self) -> None:
        resolved = resolve_roofline_hardware(
            [gpu(0, "NVIDIA A800-SXM4-80GB", 81920)],
            [0],
        )
        self.assertEqual(resolved.hardware_name, "NVIDIA A800-SXM4-80GB")
        self.assertEqual(resolved.peak_tflops, 312.0)
        self.assertEqual(resolved.memory_bandwidth_tb_s, 2.03904)
        self.assertTrue(resolved.auto_detected)
        self.assertEqual(
            resolved.parameter_source, "nvidia_smi_and_gpu_hardware_database"
        )

    def test_default_database_is_external_and_auditable(self) -> None:
        profiles = load_gpu_hardware_profiles()
        self.assertTrue(DEFAULT_GPU_HARDWARE_DATABASE.is_file())
        self.assertIn("nvidia-a800-sxm4-80gb", {item.key for item in profiles})
        a800 = next(item for item in profiles if item.key == "nvidia-a800-sxm4-80gb")
        self.assertIn("official_architecture", a800.verification_method)
        self.assertIn("developer.nvidia.com", a800.reference)

    def test_inspection_marks_unknown_gpu_as_unrecorded(self) -> None:
        rows = inspect_gpu_hardware_database(
            [gpu(0, "NVIDIA FutureGPU-96GB", 98304)]
        )
        self.assertFalse(rows[0]["recorded"])
        self.assertEqual(
            rows[0]["database_path"], str(DEFAULT_GPU_HARDWARE_DATABASE)
        )

    def test_unknown_gpu_requires_explicit_confirmation(self) -> None:
        with self.assertRaisesRegex(ValueError, "不会回退到 A800 默认值"):
            resolve_roofline_hardware(
                [gpu(0, "NVIDIA FutureGPU-96GB", 98304)],
                [0],
            )

    def test_unknown_gpu_accepts_complete_user_override(self) -> None:
        resolved = resolve_roofline_hardware(
            [gpu(0, "NVIDIA FutureGPU-96GB", 98304)],
            [0],
            peak_tflops=500.0,
            memory_bandwidth_tb_s=3.0,
        )
        self.assertEqual(resolved.peak_tflops, 500.0)
        self.assertEqual(resolved.memory_bandwidth_tb_s, 3.0)
        self.assertEqual(resolved.parameter_source, "user_override")
        self.assertFalse(resolved.auto_detected)

    def test_non_bf16_dtype_requires_matching_compute_peak(self) -> None:
        selected = [gpu(0, "NVIDIA A800-SXM4-80GB", 81920)]
        with self.assertRaisesRegex(ValueError, "只提供 dense BF16/FP16"):
            resolve_roofline_hardware(selected, [0], dtype="float32")
        resolved = resolve_roofline_hardware(
            selected,
            [0],
            dtype="float32",
            peak_tflops=19.5,
            memory_bandwidth_tb_s=2.0,
        )
        self.assertEqual(resolved.precision, "float32 dense（用户指定）")

    def test_mixed_known_skus_require_complete_override(self) -> None:
        selected = [
            gpu(0, "NVIDIA A800-SXM4-80GB", 81920),
            gpu(1, "NVIDIA A100-SXM4-80GB", 81920),
        ]
        with self.assertRaisesRegex(ValueError, "规格不一致"):
            resolve_roofline_hardware(selected, [0, 1])

    def test_analysis_ui_reads_embedded_hardware_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            analysis = root / "analysis"
            analysis.mkdir()
            metadata = {
                "roofline_hardware_name": "NVIDIA A800-SXM4-80GB",
                "roofline_precision": "BF16/FP16 dense Tensor Core",
                "roofline_peak_tflops": 312.0,
                "roofline_memory_bandwidth_tb_s": 2.0,
                "roofline_parameter_source": "test",
                "dtype_bytes": 2,
            }
            (analysis / "roofline_hardware.json").write_text(
                json.dumps(metadata),
                encoding="utf-8",
            )
            catalog = DataCatalog(root)
            resolved = catalog.roofline_metadata(
                analysis / "phase_statistics.csv", []
            )
            self.assertTrue(resolved["available"])
            self.assertEqual(resolved["hardware_name"], metadata["roofline_hardware_name"])
            self.assertEqual(resolved["ridge_flop_per_byte"], 156.0)


if __name__ == "__main__":
    unittest.main()
