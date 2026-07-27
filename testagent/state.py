"""Atomic run-state and append-only event persistence."""

from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any

from .models import ExperimentPlan


def now_iso() -> str:
    return datetime.now().astimezone().isoformat()


class StateStore:
    def __init__(self, run_dir: Path, plan: ExperimentPlan):
        self.run_dir = run_dir.expanduser().resolve()
        self.run_dir.mkdir(parents=True, exist_ok=True)
        (self.run_dir / "logs").mkdir(exist_ok=True)
        (self.run_dir / "validation").mkdir(exist_ok=True)
        self.state_path = self.run_dir / "state.json"
        self.events_path = self.run_dir / "events.jsonl"
        if self.state_path.is_file():
            self.state = json.loads(self.state_path.read_text(encoding="utf-8"))
        else:
            self.state = {
                "run_id": plan.run_id,
                "status": "planned",
                "created_at": now_iso(),
                "updated_at": now_iso(),
                "current_stage": None,
                "stages": {
                    stage: {"status": "pending", "updated_at": now_iso()}
                    for stage in plan.stages
                },
                "errors": [],
            }
            self.save()

    def save(self) -> None:
        self.state["updated_at"] = now_iso()
        temporary = self.state_path.with_suffix(".json.tmp")
        temporary.write_text(
            json.dumps(self.state, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, self.state_path)

    def event(self, kind: str, **payload: Any) -> None:
        record = {"time": now_iso(), "kind": kind, **payload}
        with self.events_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")

    def set_run_status(self, status: str, current_stage: str | None = None) -> None:
        self.state["status"] = status
        self.state["current_stage"] = current_stage
        self.save()
        self.event("run_status", status=status, current_stage=current_stage)

    def set_stage_status(self, stage: str, status: str, **details: Any) -> None:
        entry = self.state.setdefault("stages", {}).setdefault(stage, {})
        entry.update({"status": status, "updated_at": now_iso(), **details})
        self.state["current_stage"] = stage
        self.save()
        self.event("stage_status", stage=stage, status=status, **details)

    def add_error(self, message: str, stage: str | None = None) -> None:
        self.state.setdefault("errors", []).append(
            {"time": now_iso(), "stage": stage, "message": message}
        )
        self.save()
        self.event("error", stage=stage, message=message)

