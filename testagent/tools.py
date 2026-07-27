"""Controlled local tools available to the conversational Agent."""

from __future__ import annotations

import json
import socket
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class LaunchedProcess:
    url: str
    pid: int
    log_path: Path
    results_root: Path


def summarize_workspace(
    *,
    runs_root: Path,
    results_root: Path,
    week2_results_root: Path | None = None,
    max_items: int = 12,
) -> str:
    """Summarize existing run/result artifacts for planning and user answers."""

    workspace_root = runs_root.expanduser().resolve().parent
    sections = ["# Workspace inspection"]
    sections.append(_summarize_project_files(workspace_root, max_items))
    sections.append(_summarize_runs(runs_root.expanduser().resolve(), max_items))
    sections.append(_summarize_results(results_root.expanduser().resolve(), "Week3/TestAgent results", max_items))
    if week2_results_root is not None:
        sections.append(_summarize_results(week2_results_root.expanduser().resolve(), "Week2 results", max_items))
    return "\n\n".join(section for section in sections if section)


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
