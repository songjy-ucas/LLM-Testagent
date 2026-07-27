"""Read-only discovery of local models and GPU availability."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field


class LocalModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_id: str
    path: Path
    architectures: list[str] = Field(default_factory=list)
    max_position_embeddings: int | None = None


class GPUInfo(BaseModel):
    model_config = ConfigDict(extra="forbid")

    gpu: int
    name: str
    memory_used_mib: int
    memory_total_mib: int
    utilization_pct: int
    idle: bool


class EnvironmentSnapshot(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_root: Path
    models: list[LocalModel]
    gpus: list[GPUInfo]
    warnings: list[str] = Field(default_factory=list)

    def model_by_id(self, model_id: str) -> LocalModel | None:
        return next((model for model in self.models if model.model_id == model_id), None)

    @property
    def idle_gpu_ids(self) -> list[int]:
        return [gpu.gpu for gpu in self.gpus if gpu.idle]

    @property
    def all_gpu_ids(self) -> list[int]:
        return [gpu.gpu for gpu in self.gpus]

    def least_busy_gpu_ids(self, limit: int | None = None) -> list[int]:
        ordered = sorted(
            self.gpus,
            key=lambda gpu: (
                gpu.memory_used_mib / max(gpu.memory_total_mib, 1),
                gpu.utilization_pct,
                gpu.gpu,
            ),
        )
        ids = [gpu.gpu for gpu in ordered]
        return ids if limit is None else ids[:limit]


def discover_models(model_root: Path) -> list[LocalModel]:
    root = model_root.expanduser().resolve()
    if not root.is_dir():
        return []
    models: list[LocalModel] = []
    for config_path in sorted(root.rglob("config.json")):
        model_dir = config_path.parent.resolve()
        try:
            relative = model_dir.relative_to(root).as_posix()
            payload = json.loads(config_path.read_text(encoding="utf-8"))
        except (OSError, ValueError, json.JSONDecodeError):
            continue
        architectures = payload.get("architectures") or []
        max_position = payload.get("max_position_embeddings")
        models.append(LocalModel(
            model_id=relative,
            path=model_dir,
            architectures=[str(value) for value in architectures],
            max_position_embeddings=(
                int(max_position) if isinstance(max_position, (int, float)) else None
            ),
        ))
    return models


def discover_gpus() -> tuple[list[GPUInfo], list[str]]:
    executable = shutil.which("nvidia-smi")
    if not executable:
        return [], ["nvidia-smi 不可用，无法自动发现 GPU"]
    completed = subprocess.run(
        [
            executable,
            "--query-gpu=index,name,memory.used,memory.total,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        check=False,
        text=True,
        capture_output=True,
    )
    if completed.returncode:
        detail = completed.stderr.strip() or completed.stdout.strip()
        return [], [f"GPU 查询失败：{detail}"]
    rows: list[GPUInfo] = []
    for line in completed.stdout.strip().splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) != 5:
            continue
        try:
            index, used, total, utilization = (
                int(parts[0]), int(parts[2]), int(parts[3]), int(parts[4])
            )
        except ValueError:
            continue
        rows.append(GPUInfo(
            gpu=index,
            name=parts[1],
            memory_used_mib=used,
            memory_total_mib=total,
            utilization_pct=utilization,
            idle=used <= 1024 and utilization <= 10,
        ))
    return rows, []


def discover_environment(model_root: Path) -> EnvironmentSnapshot:
    models = discover_models(model_root)
    gpus, warnings = discover_gpus()
    if not models:
        warnings.append(f"在 {model_root.expanduser().resolve()} 下未发现模型 config.json")
    if not gpus:
        warnings.append("未发现可用 GPU")
    return EnvironmentSnapshot(
        model_root=model_root.expanduser().resolve(),
        models=models,
        gpus=gpus,
        warnings=warnings,
    )
