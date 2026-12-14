"""Tier A — rules that share a Snakemake group ask for the same walltime.

Snakemake submits a group as one job and refuses it when its members declare
different values of a string resource. Under ``run_slurm.sh`` every rule has a
walltime (the rule's own, or the ``--default-resources`` one), so a group
member without a declared walltime, or with another default than its
neighbours, stops the workflow at submission.
"""

from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path

import pytest

pytestmark = pytest.mark.fast

RULES = Path(__file__).resolve().parents[2] / "workflow" / "rules"

_RULE = re.compile(r"^(?:rule|checkpoint)\s+(\w+)\s*:", re.MULTILINE)
_GROUP = re.compile(r"^\s+group:\s*\n?\s*[\"'](\w+)[\"']", re.MULTILINE)
_WALLTIME = re.compile(
    r"walltime\s*=\s*config_provider\(\s*[\"']walltime[\"']\s*,\s*[\"'](\w+)[\"']\s*,\s*default\s*=\s*[\"']([\d:]+)[\"']",
)


def grouped_rules() -> dict[str, dict[str, tuple[str, str] | None]]:
    """Map each group to its rules and their ``(config key, default walltime)``."""
    groups: dict[str, dict[str, tuple[str, str] | None]] = defaultdict(dict)
    for smk in sorted(RULES.glob("*.smk")):
        text = smk.read_text()
        starts = [(m.start(), m.group(1)) for m in _RULE.finditer(text)]
        for (start, name), (end, _) in zip(starts, [*starts[1:], (len(text), "")]):
            body = text[start:end]
            group = _GROUP.search(body)
            if group is None:
                continue
            walltime = _WALLTIME.search(body)
            groups[group.group(1)][name] = walltime.groups() if walltime else None
    return groups


def test_the_prepare_group_is_found():
    assert {"add_extra_components", "prepare_network", "add_sectors"} <= set(grouped_rules()["prepare"])


@pytest.mark.parametrize("group", sorted(grouped_rules()))
def test_group_members_share_one_walltime(group):
    members = grouped_rules()[group]
    if len(members) < 2:
        pytest.skip("a group of one rule cannot disagree with itself")
    undeclared = [rule for rule, walltime in members.items() if walltime is None]
    assert not undeclared, f"rules of group {group!r} without a walltime: {undeclared}"
    assert {key for key, _ in members.values()} == set(members), "each rule reads its own walltime key"
    defaults = {rule: default for rule, (_, default) in members.items()}
    assert len(set(defaults.values())) == 1, f"group {group!r} mixes walltimes: {defaults}"
