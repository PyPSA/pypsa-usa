"""Tier A — keep API keys out of git and out of coding agents' reach.

Keys live in the gitignored ``.env`` at the repository root, created from the
tracked ``.env.example`` template and loaded by ``workflow/Snakefile``.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]


def _git_ignored(path: str) -> bool:
    result = subprocess.run(
        ["git", "check-ignore", "--quiet", "--no-index", path],
        cwd=REPO_ROOT,
        check=False,
    )
    return result.returncode == 0


@pytest.mark.fast
def test_env_is_gitignored_and_template_is_not():
    assert _git_ignored(".env")
    assert not _git_ignored(".env.example")


@pytest.mark.fast
def test_env_template_holds_no_values():
    lines = (REPO_ROOT / ".env.example").read_text(encoding="utf-8").splitlines()
    entries = [line for line in lines if line.strip() and not line.lstrip().startswith("#")]
    assert entries, ".env.example lists no keys"
    filled = [line for line in entries if line.partition("=")[2].strip()]
    assert not filled, f".env.example must not carry values: {filled}"


@pytest.mark.fast
def test_claude_settings_deny_reading_secrets():
    settings = json.loads((REPO_ROOT / ".claude" / "settings.json").read_text(encoding="utf-8"))
    deny = settings["permissions"]["deny"]
    assert "Read(./.env)" in deny
    assert "Read(./workflow/config/config.api.yaml)" in deny
