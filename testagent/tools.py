"""Controlled local tools available to the conversational Agent."""

from __future__ import annotations

import csv
import json
import os
import socket
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .model_source_analysis import ModelSourceAnalysisResult, analyze_model_source


@dataclass(frozen=True)
class LaunchedProcess:
    url: str
    pid: int
    log_path: Path
    results_root: Path


@dataclass(frozen=True)
class KernelNcuRequest:
    """A validated, user-confirmable selected-kernel NCU request."""

    python: Path
    script: Path
    model_root: Path
    model_dir: Path
    result_dir: Path
    candidate_id: str
    kernel_name: str
    kernel_name_base: str
    scenarios: tuple[dict[str, Any], ...]
    gpus: tuple[int, ...]
    launch_count: int = 1

    def command(self, *, dry_run: bool = False) -> list[str]:
        command = [
            str(self.python),
            str(self.script),
            "--model-root",
            str(self.model_root),
            "--model-dir",
            str(self.model_dir),
            "--result-dir",
            str(self.result_dir),
            "--candidate-id",
            self.candidate_id,
            "--kernel-name",
            self.kernel_name,
            "--kernel-name-base",
            self.kernel_name_base,
            "--launch-count",
            str(self.launch_count),
        ]
        if self.gpus:
            command.extend(["--gpus", ",".join(map(str, self.gpus))])
        for current in self.scenarios:
            command.extend([
                "--scenario",
                ",".join((
                    str(current["phase"]),
                    str(current["batch_size"]),
                    str(current["context_len"]),
                    str(current["prior_decode_tokens"]),
                )),
            ])
        if dry_run:
            command.append("--dry-run")
        return command

    def describe(self) -> str:
        scenario_lines = [
            (
                f"- {item['phase']}: BS={item['batch_size']}, "
                f"context={item['context_len']}, "
                f"decode_len={item['decode_len']}, "
                f"target_output_token={item['prior_decode_tokens'] + 1}, "
                f"prior_decode_tokens={item['prior_decode_tokens']}"
            )
            for item in self.scenarios
        ]
        return "\n".join([
            "# Selected-kernel NCU request",
            f"Candidate: {self.candidate_id or '(direct kernel name)'}",
            f"Kernel ({self.kernel_name_base}): {self.kernel_name}",
            f"Model: {self.model_dir}",
            f"Result directory: {self.result_dir}",
            f"GPUs: {list(self.gpus)}",
            (
                "Parallel schedule: scenarios are grouped by batch size; "
                "different GPUs run concurrently and each GPU runs serially."
            ),
            f"Launch count per scenario: {self.launch_count}",
            "Scenarios:",
            *scenario_lines,
            (
                "NCU will use kernel replay inside a metadata-validated target phase. "
                "Its duration is not normal serving latency."
            ),
        ])


@dataclass(frozen=True)
class LogicalOperatorNcuRequest:
    """A confirmable NCU request keyed by a stable model call site."""

    python: Path
    script: Path
    model_root: Path
    model_dir: Path
    result_dir: Path
    logical_operator: str
    scenarios: tuple[dict[str, Any], ...]
    gpus: tuple[int, ...]
    layer_index: int = 0

    def command(self, *, dry_run: bool = False) -> list[str]:
        command = [
            str(self.python),
            str(self.script),
            "--model-root", str(self.model_root),
            "--model-dir", str(self.model_dir),
            "--result-dir", str(self.result_dir),
            "--logical-operator", self.logical_operator,
            "--layer-index", str(self.layer_index),
        ]
        if self.gpus:
            command.extend(["--gpus", ",".join(map(str, self.gpus))])
        for item in self.scenarios:
            command.extend([
                "--scenario",
                ",".join((
                    str(item["phase"]),
                    str(item["batch_size"]),
                    str(item["context_len"]),
                    str(item["decode_len"]),
                )),
            ])
        if dry_run:
            command.append("--dry-run")
        return command

    def describe(self) -> str:
        lines = [
            "# Logical-operator NCU request",
            f"Logical operator: {self.logical_operator}",
            f"Representative layer: {self.layer_index}",
            f"Model: {self.model_dir}",
            f"Result directory: {self.result_dir}",
            f"GPUs: {list(self.gpus)}",
            (
                "Parallel schedule: scenarios are grouped by batch size; "
                "different GPUs run concurrently and each GPU runs serially."
            ),
            "Scenarios:",
        ]
        lines.extend(
            f"- {item['phase']}: BS={item['batch_size']}, "
            f"context={item['context_len']}, decode={item['decode_len']}"
            for item in self.scenarios
        )
        lines.extend([
            (
                "NCU uses one logical NVTX call site and does not filter by "
                "CUDA kernel name. Concrete kernels may vary by scenario."
            ),
            "NCU replay duration is not serving latency.",
        ])
        return "\n".join(lines)


@dataclass(frozen=True)
class DetailedNsysRequest:
    """A validated, user-confirmable independent whole-kernel NSYS request."""

    python: Path
    script: Path
    model_root: Path
    model_dir: Path
    result_dir: Path
    scenarios: tuple[dict[str, int], ...]
    gpus: tuple[int, ...]
    warmup_iters: int = 1
    profile_iters: int = 3
    export_perfetto: bool = False

    def command(self, *, dry_run: bool = False) -> list[str]:
        command = [
            str(self.python),
            str(self.script),
            "--model-root",
            str(self.model_root),
            "--model-dir",
            str(self.model_dir),
            "--result-dir",
            str(self.result_dir),
            "--gpus",
            ",".join(map(str, self.gpus)),
            "--warmup-iters",
            str(self.warmup_iters),
            "--profile-iters",
            str(self.profile_iters),
        ]
        for current in self.scenarios:
            command.extend([
                "--scenario",
                ",".join((
                    str(current["batch_size"]),
                    str(current["context_len"]),
                    str(current["decode_len"]),
                )),
            ])
        if self.export_perfetto:
            command.append("--export-perfetto")
        if dry_run:
            command.append("--dry-run")
        return command

    def describe(self) -> str:
        lines = [
            "# Independent detailed-kernel NSYS request",
            f"Model: {self.model_dir}",
            f"Result directory: {self.result_dir}",
            f"GPUs: {list(self.gpus)}",
            f"Warmup/profile iterations: {self.warmup_iters}/{self.profile_iters}",
            "Execution mode: eager whole-inference Timeline",
            "Scenarios:",
        ]
        lines.extend(
            (
                f"- BS={item['batch_size']}, context={item['context_len']}, "
                f"decode={item['decode_len']}"
            )
            for item in self.scenarios
        )
        lines.extend([
            (
                "Outputs: one .nsys-rep Timeline per scenario, every kernel launch "
                "CSV, exhaustive all-kernel SVGs, Markdown report and NCU ranking."
            ),
            (
                "Shared-GPU protection: before every scenario, wait for free-memory "
                "samples to stabilize; retry only the affected scenario when vLLM "
                "detects memory-profiling interference."
            ),
            (
                "This is independent of module_analysis.py and does not consume "
                "the older module-nsys analysis report."
            ),
        ])
        return "\n".join(lines)


def summarize_workspace(
    *,
    runs_root: Path,
    results_root: Path,
    week2_results_root: Path | None = None,
    max_items: int = 12,
    file_query: str | None = None,
    file_search_root: Path | None = None,
) -> str:
    """Summarize existing run/result artifacts for planning and user answers."""

    workspace_root = runs_root.expanduser().resolve().parent
    sections = ["# Workspace inspection"]
    sections.append(_summarize_project_files(workspace_root, max_items))
    if file_query:
        search_root = (
            file_search_root.expanduser().resolve()
            if file_search_root is not None
            else workspace_root
        )
        matches = find_workspace_files(
            search_root=search_root,
            query=file_query,
            max_items=max_items,
        )
        lines = [
            "## File search",
            f"Root: {search_root}",
            f"Query: {file_query}",
        ]
        if matches:
            lines.extend(f"- {path}" for path in matches)
        else:
            lines.append("No matching files found.")
        sections.append("\n".join(lines))
    sections.append(_summarize_runs(runs_root.expanduser().resolve(), max_items))
    sections.append(_summarize_results(results_root.expanduser().resolve(), "Week3/TestAgent results", max_items))
    if week2_results_root is not None:
        sections.append(_summarize_results(week2_results_root.expanduser().resolve(), "Week2 results", max_items))
    return "\n\n".join(section for section in sections if section)


_FILE_SEARCH_IGNORED_DIRS = {
    ".git",
    ".pytest_cache",
    "__pycache__",
    "cache",
    "node_modules",
    "results",
    "runs",
}


def find_workspace_files(
    *,
    search_root: Path,
    query: str,
    max_items: int = 20,
) -> list[Path]:
    """Find user-mentioned files under the shared workspace.

    Exact file-name matches in vLLM's model executor are ranked first so a
    query such as ``llama.py`` resolves to the model implementation rather than
    an unrelated helper or cache copy.
    """

    root = search_root.expanduser().resolve()
    normalized = query.strip().replace("\\", "/").lower()
    if not normalized:
        raise ValueError("file query must not be empty")
    if not root.is_dir():
        raise FileNotFoundError(f"workspace search root does not exist: {root}")
    direct = Path(query).expanduser()
    if direct.is_absolute() and direct.is_file():
        resolved = direct.resolve()
        require_within(root, resolved)
        return [resolved]

    query_name = Path(normalized).name
    ranked: list[tuple[tuple[int, int, int, int, str], Path]] = []
    for directory, names, files in os.walk(root):
        names[:] = [
            name
            for name in names
            if name not in _FILE_SEARCH_IGNORED_DIRS
            and not name.startswith(".")
        ]
        base = Path(directory)
        for filename in files:
            path = base / filename
            relative = path.relative_to(root).as_posix()
            lowered = relative.lower()
            if normalized not in lowered and query_name not in filename.lower():
                continue
            exact_name = int(filename.lower() != query_name)
            preferred_vllm = int("/vllm/model_executor/models/" not in f"/{lowered}")
            suffix_match = int(not lowered.endswith(normalized))
            ranked.append(
                (
                    (preferred_vllm, exact_name, suffix_match, len(relative), relative),
                    path.resolve(),
                )
            )
    ranked.sort(key=lambda item: item[0])
    return [path for _, path in ranked[: max(1, min(int(max_items), 200))]]


def resolve_model_source(
    *,
    workspace_root: Path,
    source_path: Path | None = None,
    source_query: str | None = None,
) -> tuple[Path, list[Path]]:
    """Resolve an exact model source, reusing the workspace file scanner."""

    root = workspace_root.expanduser().resolve()
    if source_path is not None:
        supplied = source_path.expanduser()
        candidate = (
            supplied.resolve()
            if supplied.is_absolute()
            else (root / supplied).resolve()
        )
        require_within(root, candidate)
        if not candidate.is_file():
            raise FileNotFoundError(f"model source does not exist: {candidate}")
        if candidate.suffix != ".py":
            raise ValueError(f"model source must be a Python file: {candidate}")
        query = source_query or candidate.name
        matches = find_workspace_files(
            search_root=root,
            query=query,
            max_items=20,
        )
        return candidate, matches
    if not source_query:
        raise ValueError("source_path or source_query is required")
    matches = find_workspace_files(
        search_root=root,
        query=source_query,
        max_items=20,
    )
    python_matches = [path for path in matches if path.suffix == ".py"]
    if not python_matches:
        raise FileNotFoundError(
            f"no Python model source matched {source_query!r} under {root}"
        )
    return python_matches[0], matches


def analyze_workspace_model_source(
    *,
    workspace_root: Path,
    results_root: Path,
    source_path: Path | None,
    source_query: str | None,
    config_path: Path | None,
    model_id: str | None,
) -> tuple[ModelSourceAnalysisResult, list[Path]]:
    """Resolve with the shared scanner, then create the static model report."""

    source, matches = resolve_model_source(
        workspace_root=workspace_root,
        source_path=source_path,
        source_query=source_query,
    )
    result = analyze_model_source(
        source_path=source,
        output_root=results_root.expanduser().resolve() / "model",
        config_path=config_path,
        model_id=model_id,
    )
    return result, matches


def launch_interactive_analysis_ui(
    *,
    results_root: Path,
    log_dir: Path,
    host: str = "127.0.0.1",
    preferred_port: int = 7860,
) -> LaunchedProcess:
    """Launch the package-local interactive analysis UI against a chosen results root."""

    package_root = Path(__file__).resolve().parent
    module_path = package_root / "analysis_ui.py"
    if not module_path.is_file():
        raise FileNotFoundError(module_path)

    port = _find_free_port(host, preferred_port)
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"interactive_analysis_ui_{port}.log"
    command = [
        sys.executable,
        "-m",
        "testagent.analysis_ui",
        "--results-root", str(results_root.expanduser().resolve()),
        "--host", host,
        "--port", str(port),
        "--no-browser",
    ]
    with log_path.open("w", encoding="utf-8") as stream:
        process = subprocess.Popen(
            command,
            stdout=stream,
            stderr=subprocess.STDOUT,
            text=True,
        )
    return LaunchedProcess(
        url=f"http://{host}:{port}/",
        pid=process.pid,
        log_path=log_path,
        results_root=results_root.expanduser().resolve(),
    )


def _summarize_project_files(workspace_root: Path, max_items: int) -> str:
    if not workspace_root.is_dir():
        return f"## Project files\nNo workspace directory found: {workspace_root}"
    ignored_dirs = {
        ".git",
        ".venv",
        "__pycache__",
        ".pytest_cache",
        "cache",
        "runs",
        "results",
    }
    files = []
    directories = []
    for path in sorted(workspace_root.iterdir(), key=lambda item: item.name.lower()):
        if path.name in ignored_dirs:
            continue
        if path.is_dir():
            child_count = sum(
                1
                for child in path.iterdir()
                if child.name not in ignored_dirs and not child.name.startswith(".")
            )
            directories.append(f"{path.name}/({child_count} items)")
        elif path.is_file():
            files.append(f"{path.name}({_line_count(path)})")
    lines = ["## Project files", f"Root: {workspace_root}"]
    lines.append("Directories: " + (", ".join(directories[:max_items]) if directories else "none"))
    lines.append("Files: " + (", ".join(files[:max_items]) if files else "none"))
    return "\n".join(lines)


def _summarize_runs(runs_root: Path, max_items: int) -> str:
    if not runs_root.is_dir():
        return f"## Runs\nNo runs directory found: {runs_root}"
    rows = []
    for state_path in sorted(runs_root.glob("*/state.json"), key=lambda path: path.stat().st_mtime, reverse=True):
        run_dir = state_path.parent
        state = _read_json(state_path)
        plan = _read_json(run_dir / "plan.json")
        rows.append({
            "run_id": state.get("run_id") or run_dir.name,
            "status": state.get("status", "unknown"),
            "objective": plan.get("objective", ""),
            "model": Path(plan.get("model_dir", "")).name if plan.get("model_dir") else "",
            "stages": plan.get("stages", []),
            "updated_at": state.get("updated_at", ""),
            "report": str(run_dir / "report.md"),
        })
        if len(rows) >= max_items:
            break
    if not rows:
        return f"## Runs\nNo saved runs under {runs_root}"
    lines = ["## Runs", f"Root: {runs_root}"]
    for row in rows:
        lines.append(
            "- "
            f"{row['run_id']} | status={row['status']} | model={row['model']} | "
            f"stages={','.join(row['stages'])} | updated={row['updated_at']}\n"
            f"  objective={row['objective']}\n"
            f"  report={row['report']}"
        )
    return "\n".join(lines)


def _summarize_results(root: Path, title: str, max_items: int) -> str:
    if not root.is_dir():
        return f"## {title}\nNo results directory found: {root}"
    result_dirs = [
        path for path in sorted(root.rglob("single_model_*"), key=lambda item: item.stat().st_mtime, reverse=True)
        if path.is_dir()
    ]
    result_dirs.extend(
        path
        for path in sorted(
            root.rglob("detailed_kernel_*"),
            key=lambda item: item.stat().st_mtime,
            reverse=True,
        )
        if path.is_dir() and (path / "manifest.json").is_file()
    )
    lines = [f"## {title}", f"Root: {root}"]
    if not result_dirs:
        lines.append("No single_model_* result directories found.")
        return "\n".join(lines)
    for result_dir in result_dirs[:max_items]:
        files = []
        for name in (
            "summary.csv",
            "host_gpu_summary.csv",
            "module_summary.csv",
            "ncu_strict_phase_summary.csv",
            "kernel_analysis/kernel_inventory.csv",
            "kernel_analysis/kernel_recommendations.csv",
            "kernel_analysis/module_scenarios.csv",
            "kernel_analysis/module_importance.csv",
            "kernel_analysis/logical_operator_kernels.csv",
            "kernel_analysis/kernel_inventory_report.md",
            "kernel_analysis/validation.json",
            "analysis/analysis_report.md",
            "analysis/scenario_statistics.csv",
            "analysis/scenario_summary.csv",
            "analysis/module_scenario_summary.csv",
        ):
            path = result_dir / name
            if path.is_file():
                files.append(f"{name}({ _line_count(path) })")
        manifest = _read_json(result_dir / "manifest.json")
        matrix = manifest.get("matrix") or manifest.get("settings", {})
        lines.append(
            "- "
            f"{result_dir.name}\n"
            f"  path={result_dir}\n"
            f"  matrix={_compact_json(matrix)}\n"
            f"  files={', '.join(files) if files else 'no primary summaries found'}"
        )
    return "\n".join(lines)


def _read_json(path: Path) -> dict:
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def _line_count(path: Path) -> str:
    try:
        if path.suffix == ".csv":
            return f"{max(0, len(path.read_text(encoding='utf-8', errors='replace').splitlines()) - 1)} rows"
        return "exists"
    except OSError:
        return "unreadable"


def _compact_json(payload: object, max_chars: int = 260) -> str:
    text = json.dumps(payload, ensure_ascii=False, sort_keys=True)
    return text if len(text) <= max_chars else text[:max_chars] + "..."


def _find_free_port(host: str, preferred_port: int) -> int:
    for port in range(preferred_port, preferred_port + 50):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind((host, port))
            except OSError:
                continue
            return port
    raise RuntimeError(f"no free port found from {preferred_port} to {preferred_port + 49}")


def require_within(root: Path, target: Path) -> Path:
    """Resolve a user/LLM supplied path and keep it inside the result root."""

    resolved_root = root.expanduser().resolve()
    resolved_target = target.expanduser().resolve()
    try:
        resolved_target.relative_to(resolved_root)
    except ValueError as error:
        raise ValueError(
            f"路径必须位于 TestAgent results 内：{resolved_target}"
        ) from error
    return resolved_target


def latest_detailed_kernel_result(results_root: Path) -> Path:
    candidates = [
        path
        for path in results_root.expanduser().resolve().rglob("detailed_kernel_*")
        if (
            path.is_dir()
            and any((path / "nsys").glob("*.sqlite"))
            and _read_json(path / "manifest.json").get("design")
            == "detailed_kernel_nsys_v1"
        )
    ]
    if not candidates:
        raise FileNotFoundError(
            f"没有独立 detailed-kernel NSYS 结果：{results_root}"
        )
    return max(candidates, key=lambda path: path.stat().st_mtime)


def analyze_nsys_kernels(
    *,
    scripts_root: Path,
    results_root: Path,
    result_dir: Path | None,
    top_n: int,
    export_perfetto: bool,
) -> str:
    """Run deterministic NSYS SQLite analysis and return its top candidates."""

    selected = (
        require_within(results_root, result_dir)
        if result_dir is not None
        else latest_detailed_kernel_result(results_root)
    )
    manifest = _read_json(selected / "manifest.json")
    if manifest.get("design") != "detailed_kernel_nsys_v1":
        raise ValueError(
            f"result_dir 不是独立 detailed-kernel 结果：{selected}"
        )
    script = scripts_root / "kernel_inventory.py"
    command = [
        sys.executable,
        str(script),
        "--result-dir",
        str(selected),
        "--top",
        str(max(1, min(int(top_n), 100))),
    ]
    if export_perfetto:
        command.append("--export-perfetto")
    completed = subprocess.run(
        command,
        check=False,
        text=True,
        capture_output=True,
    )
    if completed.returncode:
        detail = completed.stderr.strip() or completed.stdout.strip()
        raise RuntimeError(detail or f"kernel inventory exited {completed.returncode}")
    recommendations = selected / "kernel_analysis" / "kernel_recommendations.csv"
    logical_importance = (
        selected / "kernel_analysis" / "logical_operator_importance.csv"
    )
    module_scenarios = selected / "kernel_analysis" / "module_scenarios.csv"
    logical_kernels = (
        selected / "kernel_analysis" / "logical_operator_kernels.csv"
    )
    report = selected / "kernel_analysis" / "kernel_inventory_report.md"
    if not recommendations.is_file():
        raise RuntimeError(f"分析没有生成推荐表：{recommendations}")
    with recommendations.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    top_rows = sorted(
        rows,
        key=lambda row: (
            int(float(row.get("priority_rank", 999999) or 999999)),
            -float(row.get("priority_score", 0) or 0),
        ),
    )[: max(1, min(int(top_n), 100))]
    lines = [
        "# NSYS kernel inventory completed",
        f"Result: {selected}",
        f"Report: {report}",
        f"Recommendations: {recommendations}",
        f"Attention/MLP/LM Head modules: {module_scenarios}",
        f"Logical operator kernel hierarchy: {logical_kernels}",
        f"Kernel inventory rows: {len(rows)}",
        "",
        "Top NCU candidates (across available scenarios):",
    ]
    for row in top_rows:
        lines.append(
            "- "
            f"{row.get('candidate_id')} | rank={row.get('priority_rank')} | "
            f"BS={row.get('batch_size')} context={row.get('input_len')} "
            f"decode={row.get('output_len')} phase={row.get('phase')} "
            f"module={row.get('module')} | kernel={row.get('kernel_short_name')} | "
            f"time/iter={float(row.get('duration_ms_per_iteration', 0) or 0):.4f} ms | "
            f"share={float(row.get('scenario_gpu_time_pct', 0) or 0):.2f}% | "
            f"calls/iter={float(row.get('calls_per_iteration', 0) or 0):.1f} | "
            f"repro={float(row.get('reproducibility_score', 0) or 0):.1f}"
        )
    if logical_importance.is_file():
        with logical_importance.open(newline="", encoding="utf-8") as stream:
            logical_rows = list(csv.DictReader(stream))
        lines.extend([
            "",
            f"Logical operator importance: {logical_importance}",
            "跨场景逻辑算子 NCU 推荐：",
        ])
        for row in logical_rows:
            if str(row.get("recommended_for_ncu", "")).lower() != "true":
                continue
            lines.append(
                f"- {row.get('phase')} / {row.get('logical_operator')} | "
                f"rank={row.get('importance_rank')} | "
                f"mean phase share="
                f"{float(row.get('mean_phase_gpu_time_pct', 0) or 0):.2f}% | "
                f"max={float(row.get('max_phase_gpu_time_pct', 0) or 0):.2f}% | "
                f"top1={row.get('top1_scenario_count')}"
            )
        lines.append(
            "比较同一模型算子随 shape 的变化时，应选择 logical_operator 并调用 "
            "ProfileLogicalOperator；不需要为每个新 shape 先运行 NSYS。"
        )
    else:
        lines.append(
            "当前结果没有 logical_operator_importance.csv；这是旧采集，需用新增 "
            "逻辑 NVTX 插桩重新运行 detailed NSYS 才能跨场景归因。"
        )
    lines.append(
        "只研究具体 CUDA function 时，再选择 candidate_id 和已观察场景。"
    )
    return "\n".join(lines)


def selected_kernel_from_inventory(
    result_dir: Path,
    candidate_id: str,
) -> tuple[str, str]:
    matches = selected_kernel_inventory_rows(result_dir, candidate_id)
    if not matches:
        raise ValueError(f"推荐表中不存在 candidate_id={candidate_id}")
    selectors = {
        (
            str(row.get("ncu_kernel_name_base") or "function"),
            str(row.get("ncu_kernel_name") or ""),
        )
        for row in matches
    }
    if len(selectors) != 1:
        raise ValueError(
            f"candidate_id={candidate_id} 对应多个 NCU selector，请重新生成清单"
        )
    name_base, name = selectors.pop()
    if not name:
        raise ValueError(f"candidate_id={candidate_id} 没有有效 kernel selector")
    return name_base, name


def selected_kernel_inventory_rows(
    result_dir: Path,
    candidate_id: str,
) -> list[dict[str, str]]:
    """Return every NSYS-observed scenario that contains a candidate kernel."""

    analysis = result_dir / "kernel_analysis"
    paths = [
        analysis / "kernel_inventory.csv",
        analysis / "kernel_recommendations.csv",
    ]
    path = next((candidate for candidate in paths if candidate.is_file()), None)
    if path is None:
        raise FileNotFoundError(
            f"缺少 kernel 清单，请先运行 NSYS kernel 分析：{paths[0]}"
        )
    with path.open(newline="", encoding="utf-8") as stream:
        matches = [
            row for row in csv.DictReader(stream)
            if row.get("candidate_id") == candidate_id
        ]
    if not matches:
        raise ValueError(f"kernel 清单中不存在 candidate_id={candidate_id}")
    return matches


def selected_kernel_inventory_rows_by_name(
    result_dir: Path,
    kernel_name: str,
) -> list[dict[str, str]]:
    """Resolve an exact CUDA function name against the NSYS inventory."""

    path = result_dir / "kernel_analysis" / "kernel_inventory.csv"
    if not path.is_file():
        raise FileNotFoundError(
            f"缺少 kernel 清单，请先运行 NSYS kernel 分析：{path}"
        )
    fields = (
        "ncu_kernel_name",
        "kernel_demangled_name",
        "kernel_short_name",
    )
    with path.open(newline="", encoding="utf-8") as stream:
        return [
            row for row in csv.DictReader(stream)
            if any(str(row.get(field) or "") == kernel_name for field in fields)
        ]


def run_kernel_ncu_request(request: KernelNcuRequest) -> int:
    """Execute an already confirmed request with live output."""

    return subprocess.run(request.command(), check=False).returncode


def run_logical_operator_ncu_request(
    request: LogicalOperatorNcuRequest,
) -> int:
    """Execute an already confirmed logical-operator request."""

    return subprocess.run(request.command(), check=False).returncode


def run_detailed_nsys_request(request: DetailedNsysRequest) -> int:
    """Execute an already confirmed independent detailed-kernel NSYS request."""

    return subprocess.run(request.command(), check=False).returncode
