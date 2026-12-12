"""Tier A — the Slurm layer: shell syntax, the environment prelude, skills.

``workflow/slurm_env.sh`` is sourced at the top of job scripts that run under
``set -euo pipefail``, so it must never abort its caller: not without a site
profile, not on a machine without ``module``, not when sourced twice. The
tracked layer must also stay generic: cluster values live in the gitignored
site profile, and the tracked template sets none.

Each shell runs with a minimal environment (``PATH=/usr/bin:/bin``, ``HOME`` in
a temporary directory), so no ``module`` function, scheduler or user profile
leaks in.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

pytestmark = [
    pytest.mark.fast,
    pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash"),
]

REPO = Path(__file__).resolve().parents[2]
PRELUDE = REPO / "workflow" / "slurm_env.sh"
TJOB = REPO / "workflow" / "bin" / "tjob"
TEMPLATE = REPO / "workflow" / "job_template.sbatch"
EXAMPLE_PROFILE = REPO / "workflow" / "repo_data" / "site" / "site_env.example.sh"
DOC = REPO / "docs" / "source" / "about-slurm.md"
SKILLS = REPO / ".claude" / "skills"
NEW_SKILLS = [SKILLS / name / "SKILL.md" for name in ("hpc-setup", "hpc-submit", "hpc-status")]

SHELL_SCRIPTS = [PRELUDE, TJOB, TEMPLATE, EXAMPLE_PROFILE]
# Files that must work on any cluster: no site value may appear in them.
GENERIC_FILES = [PRELUDE, TJOB, TEMPLATE, *NEW_SKILLS]


def _run(script: str, tmp_path: Path, **env: str) -> subprocess.CompletedProcess:
    """Run ``script`` in a clean bash with a minimal environment."""
    base = {"PATH": "/usr/bin:/bin", "HOME": str(tmp_path / "home"), "LANG": "C"}
    (tmp_path / "home").mkdir(exist_ok=True)
    return subprocess.run(
        ["bash", "--noprofile", "--norc", "-c", script],
        env={**base, **env},
        capture_output=True,
        text=True,
        cwd=REPO,
        timeout=60,
        check=False,
    )


def _source(times: int = 1) -> str:
    return "set -euo pipefail\n" + f'source "{PRELUDE}"\n' * times


@pytest.mark.parametrize("script", SHELL_SCRIPTS, ids=lambda p: p.name)
def test_shell_syntax(script):
    result = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr


def test_tjob_is_executable():
    assert os.access(TJOB, os.X_OK)


def test_prelude_without_profile_is_silent_and_complete(tmp_path):
    venv = tmp_path / "venv"
    script = _source() + (
        'echo "venv=$UV_PROJECT_ENVIRONMENT"\n'
        'echo "path=$PATH"\n'
        'echo "mpl=$MPLBACKEND"\n'
        'echo "repo=$PYPSAUSA_REPO"\n'
        'echo "leaked=$(compgen -v _pypsausa_ || true)"\n'
    )
    result = _run(script, tmp_path, PYPSAUSA_SITE_ENV="none", PYPSAUSA_VENV=str(venv))
    assert result.returncode == 0, result.stderr
    assert "site profile" not in result.stderr
    out = dict(line.split("=", 1) for line in result.stdout.splitlines())
    assert out["venv"] == str(venv)
    assert out["path"].split(":")[0] == f"{venv}/bin"
    assert f"{REPO}/workflow/bin" in out["path"].split(":")
    assert out["mpl"] == "Agg"
    assert out["repo"] == str(REPO)
    assert out["leaked"] == ""


def test_prelude_with_missing_profile_warns_and_continues(tmp_path):
    missing = tmp_path / "no_such_site_env.sh"
    result = _run(
        _source() + "echo ok\n",
        tmp_path,
        PYPSAUSA_SITE_ENV=str(missing),
        PYPSAUSA_VENV=str(tmp_path / "venv"),
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "ok"
    assert "no site profile" in result.stderr


# A filled-in profile, as a user would write it from the template.
FILLED_PROFILE = """\
export SBATCH_PARTITION="${SBATCH_PARTITION:-batch}"
export PYPSAUSA_SUBMIT_MAX_CPUS="${PYPSAUSA_SUBMIT_MAX_CPUS:-8}"
export SSL_CERT_FILE="${SSL_CERT_FILE:-/path/to/ca-bundle.crt}"
export PYPSAUSA_CACHE_ROOT="${PYPSAUSA_CACHE_ROOT:-${SCRATCH:-$HOME}/.cache/pypsa-usa}"
PYPSAUSA_MODULES=("uv" "git")
"""


def test_prelude_with_filled_profile_and_no_module_command(tmp_path):
    profile = tmp_path / "site_env.sh"
    profile.write_text(FILLED_PROFILE)
    script = _source() + (
        'echo "partition=$SBATCH_PARTITION"\n'
        'echo "uv_cache=$UV_CACHE_DIR"\n'
        'echo "ca=$REQUESTS_CA_BUNDLE"\n'
        'echo "ceiling=$PYPSAUSA_SUBMIT_MAX_CPUS"\n'
    )
    result = _run(
        script,
        tmp_path,
        PYPSAUSA_SITE_ENV=str(profile),
        PYPSAUSA_VENV=str(tmp_path / "venv"),
    )
    assert result.returncode == 0, result.stderr
    assert "no 'module' command" in result.stderr
    out = dict(line.split("=", 1) for line in result.stdout.splitlines())
    assert out["partition"] == "batch"
    assert out["ceiling"] == "8"
    assert out["ca"] == "/path/to/ca-bundle.crt"
    # Without $SCRATCH the profile's cache root falls back to $HOME.
    assert out["uv_cache"].startswith(str(tmp_path / "home"))
    assert Path(out["uv_cache"]).is_dir()


def test_template_profile_sets_nothing(tmp_path):
    """As copied, the template is all comments: no cluster's values are tracked."""
    active = [
        f"{n}: {line}"
        for n, line in enumerate(EXAMPLE_PROFILE.read_text().splitlines(), 1)
        if line.strip() and not line.lstrip().startswith("#")
    ]
    assert not active, "the template must set nothing; every value stays commented out:\n" + "\n".join(active)
    result = _run(f'set -euo pipefail\nsource "{EXAMPLE_PROFILE}"\nenv', tmp_path)
    assert result.returncode == 0, result.stderr
    assert not re.search(r"^(PYPSAUSA_|SBATCH_|TJOB_)", result.stdout, re.MULTILINE)


def test_prelude_sourced_twice_does_not_duplicate_path(tmp_path):
    venv = tmp_path / "venv"
    result = _run(
        _source(times=2) + 'echo "$PATH"\n',
        tmp_path,
        PYPSAUSA_SITE_ENV=str(EXAMPLE_PROFILE),
        PYPSAUSA_VENV=str(venv),
    )
    assert result.returncode == 0, result.stderr
    entries = result.stdout.strip().split(":")
    assert entries.count(f"{venv}/bin") == 1
    assert entries.count(f"{REPO}/workflow/bin") == 1
    assert entries[0] == f"{venv}/bin"


@pytest.mark.parametrize("site_env", ["none", str(EXAMPLE_PROFILE)], ids=["no-profile", "example"])
def test_tjob_help_needs_no_scheduler(tmp_path, site_env):
    result = _run(f'"{TJOB}" -h', tmp_path, PYPSAUSA_SITE_ENV=site_env)
    assert result.returncode == 0, result.stderr
    assert "usage: tjob" in result.stdout


# Values of one cluster that once sat in tracked files of this layer.
SITE_STRINGS = re.compile(
    r"sherlock|stanford|\bserc\b|/etc/agents|/share/software|/etc/pki|\bsh_dev\b|\bsh_part\b",
    re.IGNORECASE,
)


@pytest.mark.parametrize(
    "path",
    [*GENERIC_FILES, EXAMPLE_PROFILE, DOC],
    ids=lambda p: str(p.relative_to(REPO)),
)
def test_generic_files_carry_no_site_values(path):
    hits = [
        f"{n}: {line.strip()}" for n, line in enumerate(path.read_text().splitlines(), 1) if SITE_STRINGS.search(line)
    ]
    assert not hits, "site values belong in the site profile:\n" + "\n".join(hits)


@pytest.mark.parametrize("skill", NEW_SKILLS, ids=lambda p: p.parent.name)
def test_skill_front_matter(skill):
    text = skill.read_text()
    assert text.startswith("---\n"), "SKILL.md must open with YAML front-matter"
    front = yaml.safe_load(text.split("---\n", 2)[1])
    assert front["name"] == skill.parent.name
    assert isinstance(front["description"], str)
    assert front["description"].strip()
