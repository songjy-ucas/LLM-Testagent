"""Resolve auditable Roofline parameters from the local GPU hardware database."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from .environment import GPUInfo


DEFAULT_GPU_HARDWARE_DATABASE = (
    Path(__file__).resolve().parent / "data" / "gpu_hardware_profiles.json"
)


@dataclass(frozen=True)
class GPUHardwareProfile:
    """A dense Tensor Core Roofline profile for one unambiguous GPU SKU."""

    key: str
    vendor: str
    canonical_name: str
    architecture: str
    name_patterns: tuple[re.Pattern[str], ...]
    memory_min_mib: int
    memory_max_mib: int
    peak_tflops: float
    memory_bandwidth_tb_s: float
    precision: str
    reference: str
    verification_method: str
    notes: str

    def matches(self, gpu: GPUInfo) -> bool:
        return (
            any(pattern.fullmatch(gpu.name) for pattern in self.name_patterns)
            and self.memory_min_mib <= gpu.memory_total_mib <= self.memory_max_mib
        )


@dataclass(frozen=True)
class ResolvedRooflineHardware:
    hardware_name: str
    peak_tflops: float
    memory_bandwidth_tb_s: float
    precision: str
    parameter_source: str
    spec_reference: str
    auto_detected: bool


def _required(mapping: dict[str, object], key: str, context: str) -> object:
    if key not in mapping:
        raise ValueError(f"GPU 硬件数据库 {context} 缺少字段：{key}")
    return mapping[key]


def load_gpu_hardware_profiles(
    database_path: Path = DEFAULT_GPU_HARDWARE_DATABASE,
) -> tuple[GPUHardwareProfile, ...]:
    """Load and validate the editable JSON database on every inspection."""

    path = database_path.expanduser().resolve()
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise ValueError(f"GPU 硬件数据库不存在：{path}") from error
    except json.JSONDecodeError as error:
        raise ValueError(f"GPU 硬件数据库 JSON 无效：{path}: {error}") from error
    if payload.get("schema_version") != 1:
        raise ValueError(
            f"GPU 硬件数据库 schema_version 不受支持：{payload.get('schema_version')}"
        )
    rows = payload.get("profiles")
    if not isinstance(rows, list) or not rows:
        raise ValueError("GPU 硬件数据库 profiles 必须是非空数组")

    profiles: list[GPUHardwareProfile] = []
    seen_ids: set[str] = set()
    for index, raw in enumerate(rows):
        context = f"profiles[{index}]"
        if not isinstance(raw, dict):
            raise ValueError(f"GPU 硬件数据库 {context} 必须是 object")
        profile_id = str(_required(raw, "id", context))
        if profile_id in seen_ids:
            raise ValueError(f"GPU 硬件数据库存在重复 id：{profile_id}")
        seen_ids.add(profile_id)
        match = _required(raw, "match", context)
        roofline = _required(raw, "roofline", context)
        if not isinstance(match, dict) or not isinstance(roofline, dict):
            raise ValueError(f"GPU 硬件数据库 {context} 的 match/roofline 必须是 object")
        patterns = _required(match, "nvidia_smi_name_patterns", f"{context}.match")
        if not isinstance(patterns, list) or not patterns:
            raise ValueError(f"GPU 硬件数据库 {context} 的型号匹配规则不能为空")
        try:
            compiled = tuple(re.compile(str(value), re.IGNORECASE) for value in patterns)
        except re.error as error:
            raise ValueError(f"GPU 硬件数据库 {context} 的正则表达式无效：{error}") from error
        sources = raw.get("sources", [])
        if not isinstance(sources, list):
            raise ValueError(f"GPU 硬件数据库 {context}.sources 必须是数组")
        urls = [
            str(source.get("url"))
            for source in sources
            if isinstance(source, dict) and source.get("url")
        ]
        verification = raw.get("verification", {})
        verification_method = (
            str(verification.get("method", "unspecified"))
            if isinstance(verification, dict)
            else "unspecified"
        )
        profile = GPUHardwareProfile(
            key=profile_id,
            vendor=str(_required(raw, "vendor", context)),
            canonical_name=str(_required(raw, "canonical_name", context)),
            architecture=str(raw.get("architecture", "未记录")),
            name_patterns=compiled,
            memory_min_mib=int(
                _required(match, "memory_total_mib_min", f"{context}.match")
            ),
            memory_max_mib=int(
                _required(match, "memory_total_mib_max", f"{context}.match")
            ),
            peak_tflops=float(
                _required(roofline, "peak_tflops", f"{context}.roofline")
            ),
            memory_bandwidth_tb_s=float(
                _required(
                    roofline, "memory_bandwidth_tb_s", f"{context}.roofline"
                )
            ),
            precision=str(_required(roofline, "precision", f"{context}.roofline")),
            reference="；".join(urls) or f"数据库记录 {profile_id} 未提供 URL",
            verification_method=verification_method,
            notes=str(raw.get("notes", "")),
        )
        if (
            profile.memory_min_mib <= 0
            or profile.memory_max_mib < profile.memory_min_mib
            or profile.peak_tflops <= 0
            or profile.memory_bandwidth_tb_s <= 0
        ):
            raise ValueError(f"GPU 硬件数据库 {context} 包含非正数或无效范围")
        profiles.append(profile)
    return tuple(profiles)


def match_gpu_hardware_profile(
    gpu: GPUInfo,
    profiles: Iterable[GPUHardwareProfile] | None = None,
) -> GPUHardwareProfile | None:
    available = profiles if profiles is not None else load_gpu_hardware_profiles()
    return next((profile for profile in available if profile.matches(gpu)), None)


def inspect_gpu_hardware_database(
    gpus: Iterable[GPUInfo],
    database_path: Path = DEFAULT_GPU_HARDWARE_DATABASE,
) -> list[dict[str, object]]:
    """Match every nvidia-smi GPU against the editable hardware database."""

    profiles = load_gpu_hardware_profiles(database_path)
    rows: list[dict[str, object]] = []
    for gpu in gpus:
        profile = match_gpu_hardware_profile(gpu, profiles)
        row: dict[str, object] = {
            "gpu": gpu.gpu,
            "nvidia_smi_name": gpu.name,
            "memory_total_mib": gpu.memory_total_mib,
            "recorded": profile is not None,
            "database_path": str(database_path.expanduser().resolve()),
        }
        if profile is not None:
            row.update({
                "profile_id": profile.key,
                "canonical_name": profile.canonical_name,
                "architecture": profile.architecture,
                "precision": profile.precision,
                "peak_tflops": profile.peak_tflops,
                "memory_bandwidth_tb_s": profile.memory_bandwidth_tb_s,
                "verification_method": profile.verification_method,
                "reference": profile.reference,
                "notes": profile.notes,
            })
        rows.append(row)
    return rows


def selected_gpu_info(gpus: Iterable[GPUInfo], selected_ids: Iterable[int]) -> list[GPUInfo]:
    by_id = {gpu.gpu: gpu for gpu in gpus}
    selected = []
    missing = []
    for gpu_id in selected_ids:
        gpu = by_id.get(gpu_id)
        if gpu is None:
            missing.append(gpu_id)
        else:
            selected.append(gpu)
    if missing:
        raise ValueError(f"nvidia-smi 未发现计划选择的 GPU：{missing}")
    if not selected:
        raise ValueError("没有选择 GPU，无法确定 Roofline 硬件参数")
    return selected


def resolve_roofline_hardware(
    gpus: Iterable[GPUInfo],
    selected_ids: Iterable[int],
    *,
    peak_tflops: float | None = None,
    memory_bandwidth_tb_s: float | None = None,
    dtype: str = "bfloat16",
    spec_reference: str | None = None,
    database_path: Path = DEFAULT_GPU_HARDWARE_DATABASE,
) -> ResolvedRooflineHardware:
    """Resolve selected GPUs, requiring explicit values for unknown/mixed SKUs."""

    selected = selected_gpu_info(gpus, selected_ids)
    normalized_dtype = dtype.strip().lower().replace("_", "")
    tensor16_dtype = normalized_dtype in {
        "bfloat16",
        "bf16",
        "float16",
        "fp16",
        "half",
    }
    if not tensor16_dtype and (peak_tflops is None or memory_bandwidth_tb_s is None):
        raise ValueError(
            f"GPU 硬件数据库只提供 dense BF16/FP16 峰值，当前 dtype={dtype}。"
            "请明确提供该精度的 peak_tflops 和 memory_bandwidth_tb_s"
        )
    observed_names = sorted({f"{gpu.name} ({gpu.memory_total_mib} MiB)" for gpu in selected})
    hardware_name = "；".join(observed_names)
    database_profiles = load_gpu_hardware_profiles(database_path)
    profiles = [
        match_gpu_hardware_profile(gpu, database_profiles) for gpu in selected
    ]
    unknown = [gpu for gpu, profile in zip(selected, profiles) if profile is None]

    if unknown and (peak_tflops is None or memory_bandwidth_tb_s is None):
        unknown_text = "；".join(
            f"GPU {gpu.gpu}={gpu.name} ({gpu.memory_total_mib} MiB)" for gpu in unknown
        )
        raise ValueError(
            "无法从 GPU 硬件数据库唯一确定以下 GPU 的 Roofline 参数："
            f"{unknown_text}。记录文件：{database_path.expanduser().resolve()}。"
            "请提供该型号的官方规格来源，或明确提供 peak_tflops（当前精度的 dense 峰值）和 "
            "memory_bandwidth_tb_s，确认后才会绘制 Roofline；不会回退到 A800 默认值"
        )

    known_profiles = [profile for profile in profiles if profile is not None]
    profile_keys = {profile.key for profile in known_profiles}
    if len(profile_keys) > 1 and (peak_tflops is None or memory_bandwidth_tb_s is None):
        resolved = "；".join(
            f"GPU {gpu.gpu}={profile.canonical_name}"
            for gpu, profile in zip(selected, profiles)
            if profile is not None
        )
        raise ValueError(
            f"所选 GPU 规格不一致：{resolved}。请只选择同一型号，或明确提供 "
            "peak_tflops 和 memory_bandwidth_tb_s 作为本次统一 Roofline 口径"
        )

    profile = known_profiles[0] if known_profiles else None
    resolved_peak = peak_tflops if peak_tflops is not None else profile.peak_tflops
    resolved_bandwidth = (
        memory_bandwidth_tb_s
        if memory_bandwidth_tb_s is not None
        else profile.memory_bandwidth_tb_s
    )
    if resolved_peak <= 0 or resolved_bandwidth <= 0:
        raise ValueError("Roofline 峰值和显存带宽必须为正数")

    if peak_tflops is not None and memory_bandwidth_tb_s is not None:
        source = "user_override"
        reference = spec_reference or "用户为本次计划明确提供（未附来源 URL）"
        precision = (
            profile.precision
            if profile and tensor16_dtype
            else f"{dtype} dense（用户指定）"
        )
        auto_detected = False
    elif peak_tflops is not None or memory_bandwidth_tb_s is not None:
        source = "mixed_user_override_and_gpu_hardware_database"
        reference = spec_reference or profile.reference
        precision = profile.precision
        auto_detected = False
    else:
        source = "nvidia_smi_and_gpu_hardware_database"
        reference = profile.reference
        precision = profile.precision
        auto_detected = True

    canonical_names = sorted({profile.canonical_name for profile in known_profiles})
    if len(canonical_names) == 1 and not unknown:
        hardware_name = canonical_names[0]
    return ResolvedRooflineHardware(
        hardware_name=hardware_name,
        peak_tflops=float(resolved_peak),
        memory_bandwidth_tb_s=float(resolved_bandwidth),
        precision=precision,
        parameter_source=source,
        spec_reference=reference,
        auto_detected=auto_detected,
    )
