"""Start TestAgent in terminal chat mode.

Usage:
  python start_agent.py
  python start_agent.py "帮我分析 Llama-3.2-1B 大 batch 下 Decode Attention 是否受到 HBM 限制"
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from testagent.cli import main


PROJECT_ROOT = Path("/data/workspace/songjunyi")
DEFAULT_MODEL_ROOT = PROJECT_ROOT / "test_model" / "LLM-Research"
DEFAULT_VENV_DIR = PROJECT_ROOT / "envs" / "vllm"


def ensure_default_environment() -> None:
    """Set the most important defaults normally provided by project_env.sh."""

    os.environ.setdefault("PROJECT_ROOT", str(PROJECT_ROOT))
    os.environ.setdefault("MODEL_ROOT", str(DEFAULT_MODEL_ROOT))
    os.environ.setdefault("VENV_DIR", str(DEFAULT_VENV_DIR))


if __name__ == "__main__":
    ensure_default_environment()
    if sys.argv[1:] and sys.argv[1][0] == "-":
        raise SystemExit(main(["chat", *sys.argv[1:]]))
    objective = " ".join(sys.argv[1:]).strip()
    if objective:
        raise SystemExit(main(["chat", "--objective", objective]))
    raise SystemExit(main(["chat"]))
