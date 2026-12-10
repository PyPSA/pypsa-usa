"""Tier A — the optional site overlay ``workflow/config/config.site.yaml``.

Machine-specific paths (the root of a local GODEEEP capacity-factor mirror)
live in that gitignored file, never in the tracked configs. These tests pin
that the Snakefile loads it, that the tracked base carries no site path, and
that setting ``godeeep_cf_registry.local_root`` there resolves exactly the file
the base config resolved when it hard-coded the Sherlock mirror.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import jsonschema
import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKFLOW_DIR = REPO_ROOT / "workflow"
CONFIG_DIR = WORKFLOW_DIR / "repo_data" / "config"
EXAMPLE = CONFIG_DIR / "config.site.example.yaml"

sys.path.insert(0, str(WORKFLOW_DIR / "scripts"))
from godeeep_cf_registry import CfNotAvailableError, resolve_cf  # noqa: E402

# Must match the unconditional configfile: chain in workflow/Snakefile.
LAYERS = [
    "config.slurm.yaml",
    "config.common.yaml",
    "config.plotting.yaml",
    "config.api.yaml",
    "config.sector.yaml",
    "config.default.yaml",
]

# The root the tracked config.common.yaml hard-coded before local_root existed.
SHERLOCK_ROOT = "/oak/stanford/groups/iazevedo/GoDEEEP_Capacity_Factors_compressed"

HISTORICAL_2012 = {"renewable_scenarios": ["historical"], "renewable_weather_years": [2012]}


@pytest.fixture(autouse=True)
def _no_local_root_env(monkeypatch):
    """A developer's own GODEEEP_LOCAL_ROOT must not stand in for a site file."""
    monkeypatch.delenv("GODEEEP_LOCAL_ROOT", raising=False)


def _merge(a: dict, b: dict) -> dict:
    """Deep-merge b into a; b wins on conflict (snakemake's configfile merge)."""
    out = dict(a)
    for k, v in b.items():
        if k in out and isinstance(out[k], dict) and isinstance(v, dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def _base(*overlays: dict) -> dict:
    merged: dict = {}
    for name in LAYERS:
        merged = _merge(merged, yaml.safe_load((CONFIG_DIR / name).read_text()) or {})
    for overlay in overlays:
        merged = _merge(merged, overlay)
    return merged


def _site(local_root: str) -> dict:
    return {"godeeep_cf_registry": {"local_root": local_root}}


@pytest.mark.fast
def test_snakefile_loads_site_overlay_last_and_only_if_present():
    snakefile = (WORKFLOW_DIR / "Snakefile").read_text(encoding="utf-8")
    assert re.search(
        r'^if os\.path\.exists\("config/config\.site\.yaml"\):\s*\n\s+configfile: "config/config\.site\.yaml"',
        snakefile,
        re.MULTILINE,
    ), "workflow/Snakefile must load config/config.site.yaml behind an os.path.exists guard"
    overlays = re.findall(r'^\s+configfile:\s*"config/([^"]+)"', snakefile, re.MULTILINE)
    assert overlays[-1] == "config.site.yaml", f"site overlay must come after the others: {overlays}"
    loaded = re.findall(r'configfile:\s*"([^"]+)"', snakefile)
    assert not [p for p in loaded if "example" in p], "the tracked example must never be auto-loaded"


@pytest.mark.fast
def test_tracked_configs_carry_no_group_paths():
    offenders = [p.name for p in sorted(CONFIG_DIR.glob("*.yaml")) if "/oak/" in p.read_text()]
    assert not offenders, f"site paths belong in workflow/config/config.site.yaml: {offenders}"
    registry = _base()["godeeep_cf_registry"]
    assert registry["local_root"] is None
    assert all("root" not in source for source in registry["sources"] if source["kind"] == "local")


@pytest.mark.fast
def test_example_site_file_is_a_valid_overlay():
    example = yaml.safe_load(EXAMPLE.read_text())
    assert set(example) == {"godeeep_cf_registry"}
    assert set(example["godeeep_cf_registry"]) == {"local_root"}
    schema = yaml.safe_load((WORKFLOW_DIR / "schemas" / "config.schema.yaml").read_text())
    jsonschema.validate(_base(example), schema)


@pytest.mark.fast
@pytest.mark.parametrize(
    "technology,expected",
    [
        ("solar", f"{SHERLOCK_ROOT}/historical/solar/solar_gen_cf_2012_compressed.nc"),
        ("onwind", f"{SHERLOCK_ROOT}/historical/wind_125m/wind_gen_cf_2012_125m_compressed.nc"),
    ],
)
def test_site_local_root_reproduces_the_former_sherlock_resolution(technology, expected):
    resolution = resolve_cf(_base(HISTORICAL_2012, _site(SHERLOCK_ROOT)), technology)
    assert (resolution.kind, resolution.source_index, resolution.path) == ("local", 0, expected)


@pytest.mark.fast
def test_without_site_file_2012_comes_from_zenodo_and_2019_fails_with_a_hint():
    resolution = resolve_cf(_base(HISTORICAL_2012), "solar")
    assert (resolution.kind, resolution.record_id) == ("zenodo", "20127513")

    config = _base({"renewable_scenarios": ["historical"], "renewable_weather_years": [2019]})
    with pytest.raises(CfNotAvailableError) as excinfo:
        resolve_cf(config, "solar")
    assert "config/config.site.yaml" in str(excinfo.value)


@pytest.mark.fast
def test_retrieve_rule_reruns_when_the_resolved_source_changes():
    """The winning source is a rule param, so setting local_root later re-retrieves."""
    rules = (WORKFLOW_DIR / "rules" / "retrieve.smk").read_text(encoding="utf-8")
    rule = rules.split("rule retrieve_godeeep_cf:")[1].split("\nrule ")[0]
    assert re.search(r"params:\s*\n\s+source=godeeep_cf_source,", rule)
