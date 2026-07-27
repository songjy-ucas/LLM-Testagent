"""Guarded state-machine executor for the performance Skill."""

from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from .models import ExperimentPlan, StageName
from .registry import COLLECTION_STAGES, PerformanceSkillAdapter, safe_name
from .report import write_report
from .state import StateStore


@dataclass(frozen=True)
class CommandResult:
    returncode: int
    log_path: Path


class AgentExecutor:
    def __init__(
        self,
        plan: ExperimentPlan,
        run_dir: Path,
        adapter: PerformanceSkillAdapter,
    ):
        self.plan = plan
        self.run_dir = run_dir.expanduser().resolve()
        self.adapter = adapter
        self.state = StateStore(self.run_dir, plan)
        plan_path = self.run_dir / "plan.json"
        plan_path.write_text(
            self.plan.model_dump_json(indent=2) + "\n", encoding="utf-8"
        )

    def preview(self) -> list[list[str]]:
        commands = [
            self.adapter.preflight_command(
                self.plan, self.run_dir / "preflight.json"
            )
        ]
        if self.plan.policy.run_smoke:
            commands.append(self.adapter.stage_command(self.plan, "smoke"))
        for stage in self.plan.stages:
            commands.append(self.adapter.stage_command(self.plan, stage, dry_run=True))
            commands.append(
                self.adapter.validation_command(
                    self.plan,
                    stage,
                    self.run_dir / "validation" / f"{stage}.json",
                )
            )
            if self.plan.policy.run_analysis:
                analysis = self.adapter.analysis_command(self.plan, stage)
                if analysis:
                    commands.append(analysis)
        return commands

    def run(self, *, execute: bool) -> int:
        try:
            return self._run_impl(execute=execute)
        except KeyboardInterrupt:
            self.state.add_error("run interrupted by user", self.state.state.get("current_stage"))
            self.state.set_run_status(
                "interrupted", self.state.state.get("current_stage")
            )
            report = write_report(self.plan, self.state, self.adapter)
            print(f"TestAgent interrupted; resumable state: {report}", file=sys.stderr)
            return 130

    def _run_impl(self, *, execute: bool) -> int:
        self.state.set_run_status("preflighting")
        preflight = self._run_command(
            "preflight",
            self.adapter.preflight_command(
                self.plan, self.run_dir / "preflight.json"
            ),
        )
        if preflight.returncode:
            return self._fail("preflight failed; no collection was started")

        if not execute:
            self.state.set_run_status("dry_running")
            for stage in self.plan.stages:
                result = self._run_command(
                    f"dry-run-{stage}",
                    self.adapter.stage_command(self.plan, stage, dry_run=True),
                )
                if result.returncode:
                    return self._fail(f"dry-run failed for {stage}", stage)
                self.state.set_stage_status(stage, "dry-run-passed")
            self.state.set_run_status("awaiting_approval")
            report = write_report(self.plan, self.state, self.adapter)
            print(
                f"Dry-run passed. Review {report} and rerun with --execute to start GPU work.",
                flush=True,
            )
            return 0

        self.state.set_run_status("running")
        if self.plan.policy.run_smoke and not self._valid_smoke_exists():
            self.state.event("skill_action", action="run_smoke")
            smoke = self._run_command(
                "smoke", self.adapter.stage_command(self.plan, "smoke")
            )
            if smoke.returncode or not self._valid_smoke_exists():
                return self._fail("smoke test failed")

        for stage in self.plan.stages:
            self.state.set_stage_status(stage, "checking-existing")
            if self.plan.policy.reuse_existing_valid and self._primary_artifact(stage).is_file():
                if self._validate(stage, suffix="existing"):
                    self.state.set_stage_status(stage, "reused-valid")
                    if self.plan.policy.run_analysis and not self._analyze(stage):
                        return self._stage_failure(stage, "analysis failed for reused result")
                    continue

            self.state.event("skill_action", action="collect", stage=stage)
            self.state.set_stage_status(stage, "collecting")
            collection = self._run_command(
                f"collect-{stage}", self.adapter.stage_command(self.plan, stage)
            )
            if collection.returncode:
                return self._stage_failure(stage, "collection command failed")
            self.state.set_stage_status(stage, "collected")
            if not self._validate(stage):
                return self._stage_failure(
                    stage, "validity gate failed; result excluded from conclusions"
                )
            self.state.set_stage_status(stage, "validated")
            if self.plan.policy.run_analysis and not self._analyze(stage):
                return self._stage_failure(stage, "analysis command failed")

        self.state.set_run_status("completed")
        report = write_report(self.plan, self.state, self.adapter)
        print(f"TestAgent completed: {report}", flush=True)
        return 0

    def _run_command(self, label: str, command: list[str]) -> CommandResult:
        log_path = self.run_dir / "logs" / f"{label}.log"
        self.state.event("command_start", label=label, command=command, log=str(log_path))
        print(f"[TestAgent][{label}] {subprocess.list2cmdline(command)}", flush=True)
        with log_path.open("w", encoding="utf-8") as stream:
            process = subprocess.Popen(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            assert process.stdout is not None
            try:
                for line in process.stdout:
                    stream.write(line)
                    stream.flush()
                    print(f"[{label}] {line}", end="", flush=True)
                returncode = process.wait()
            except KeyboardInterrupt:
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
                self.state.event("command_interrupted", label=label)
                raise
        self.state.event("command_end", label=label, returncode=returncode)
        return CommandResult(returncode=returncode, log_path=log_path)

    def _validate(self, stage: StageName, suffix: str = "") -> bool:
        name = f"{stage}-{suffix}" if suffix else stage
        json_out = self.run_dir / "validation" / f"{name}.json"
        self.state.event("skill_action", action="validate", stage=stage)
        result = self._run_command(
            f"validate-{name}",
            self.adapter.validation_command(self.plan, stage, json_out),
        )
        if result.returncode or not json_out.is_file():
            return False
        payload = json.loads(json_out.read_text(encoding="utf-8"))
        return payload.get("usable_for_performance_conclusions") is True

    def _analyze(self, stage: StageName) -> bool:
        command = self.adapter.analysis_command(self.plan, stage)
        if command is None:
            self.state.set_stage_status(stage, "validated-no-analyzer")
            return True
        self.state.event("skill_action", action="analyze", stage=stage)
        result = self._run_command(f"analyze-{stage}", command)
        if result.returncode:
            return False
        current = self.state.state.get("stages", {}).get(stage, {}).get("status")
        final = "reused-valid-analyzed" if current == "reused-valid" else "analyzed"
        self.state.set_stage_status(stage, final)
        return True

    def _primary_artifact(self, stage: StageName) -> Path:
        result = self.adapter.result_dir(self.plan, stage)
        names = {
            "benchmark": "summary.csv",
            "moe-benchmark": "summary.csv",
            "host-gpu": "host_gpu_summary.csv",
            "moe-host-gpu": "host_gpu_summary.csv",
            "module-nsys": "module_summary.csv",
            "moe-module-nsys": "module_summary.csv",
            "strict-ncu": "ncu_strict_phase_summary.csv",
            "moe-strict-ncu": "ncu_strict_phase_summary.csv",
        }
        return result / names[stage]

    def _smoke_path(self) -> Path:
        return self.plan.results_root / "smoke" / f"{safe_name(self.plan.model_dir)}.json"

    def _valid_smoke_exists(self) -> bool:
        path = self._smoke_path()
        if not path.is_file():
            return False
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            return (
                payload.get("status") == "passed"
                and int(payload.get("output", {}).get("num_tokens", 0)) > 0
                and Path(payload.get("model", "")).resolve() == self.plan.model_dir
            )
        except (OSError, ValueError, json.JSONDecodeError):
            return False

    def _stage_failure(self, stage: StageName, message: str) -> int:
        self.state.set_stage_status(stage, "failed", error=message)
        return self._fail(message, stage)

    def _fail(self, message: str, stage: str | None = None) -> int:
        self.state.add_error(message, stage)
        self.state.set_run_status("failed", stage)
        report = write_report(self.plan, self.state, self.adapter)
        print(f"TestAgent failed: {message}; report={report}", file=sys.stderr)
        return 1
