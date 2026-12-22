"""Scripts run through a rule's ``script:`` directive must not use ``from __future__``.

Snakemake prepends its own preamble (the injected ``snakemake`` object) to the
script before executing it, so a ``from __future__ import ...`` line is no longer
the first statement and Python raises ``SyntaxError: from __future__ imports must
occur at the beginning of the file``. Unit tests that import the module never see
this; only a real pipeline run does.
"""

import re
from pathlib import Path

import pytest

pytestmark = pytest.mark.fast

WORKFLOW = Path(__file__).resolve().parents[2] / "workflow"
SCRIPT_RE = re.compile(r"""^\s*script:\s*\n\s*["']([^"']+\.py)["']""", re.MULTILINE)


def _rule_scripts() -> list[Path]:
    scripts = set()
    for smk in [WORKFLOW / "Snakefile", *sorted((WORKFLOW / "rules").glob("*.smk"))]:
        for rel in SCRIPT_RE.findall(smk.read_text()):
            path = (smk.parent / rel).resolve()
            if path.exists():
                scripts.add(path)
    return sorted(scripts)


def test_rule_scripts_are_found():
    names = {p.name for p in _rule_scripts()}
    assert "build_substation_resource_potential.py" in names
    assert "cluster_simpl.py" in names


@pytest.mark.parametrize("script", _rule_scripts(), ids=lambda p: p.name)
def test_no_future_import_in_rule_script(script):
    offending = [line for line in script.read_text().splitlines() if line.startswith("from __future__")]
    assert not offending, f"{script.name} is run via `script:`; remove {offending[0]!r}"
