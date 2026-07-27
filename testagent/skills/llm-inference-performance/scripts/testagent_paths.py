#!/usr/bin/env python3
"""Shared, relocatable paths for the TestAgent performance skill."""

from __future__ import annotations

import os
from pathlib import Path


SKILL_ROOT = Path(__file__).resolve().parents[1]
TEST_AGENT_ROOT = SKILL_ROOT.parents[2]
DEFAULT_WORKSPACE_ROOT = TEST_AGENT_ROOT.parents[1]


def environment_path(name: str, default: Path) -> Path:
    """Resolve an optional environment override without requiring it to exist."""
    value = os.environ.get(name)
    return Path(value).expanduser().resolve() if value else default.resolve()


WORKSPACE_ROOT = environment_path("TESTAGENT_WORKSPACE_ROOT", DEFAULT_WORKSPACE_ROOT)
DEFAULT_MODEL_ROOT = environment_path("MODEL_ROOT", WORKSPACE_ROOT / "test_model")
DEFAULT_RESULTS_ROOT = environment_path(
    "TESTAGENT_RESULTS_ROOT", TEST_AGENT_ROOT / "results"
)
