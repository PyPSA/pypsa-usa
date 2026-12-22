"""Parse-time checks of resource-quality simpl clustering.

``workflow/rules/common.smk`` calls
``simpl_weighting_config.validate_simpl_resource_weighting`` on the merged
config. These tests replay the Snakefile's layering and check the validator,
the schema, which GODEEEP file the rule reads (the run's own file by default, a
pinned historical year otherwise), the retrieval of a pinned year, and the DAG.
"""

from __future__ import annotations

import copy
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
from snakemake.exceptions import WorkflowError
from snakemake.io import load_configfile
from snakemake.utils import update_config, validate

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKFLOW_DIR = REPO_ROOT / "workflow"
CONFIG_DIR = WORKFLOW_DIR / "repo_data" / "config"
SCHEMA_PATH = WORKFLOW_DIR / "schemas" / "config.schema.yaml"

sys.path.insert(0, str(WORKFLOW_DIR / "scripts"))

from simpl_weighting_config import (  # noqa: E402
    NREL_ARTIFACT_PATTERN,
    RESOURCE_WEIGHTING_DEFAULTS,
    cf_request_config,
    resource_carriers,
    resource_cf_year,
    resource_input_tag,
    resource_weighting_settings,
    substation_resource_paths,
    validate_simpl_resource_weighting,
)

BASE_LAYERS = [
    "config.slurm.yaml",
    "config.common.yaml",
    "config.plotting.yaml",
    "config.api.yaml",
    "config.sector.yaml",
    "config.default.yaml",
]
RESOURCE_OVERLAY = {"clustering": {"simplify_network": {"weighting_strategy": "resource"}}}
MIRROR = "/path/to/godeeep_mirror"  # any root makes the local source active; files are not opened


def _layered(*user_configfiles: str) -> dict:
    config: dict = {}
    for name in [*BASE_LAYERS, *user_configfiles]:
        update_config(config, load_configfile(str(CONFIG_DIR / name)))
    # a developer's own site file is not layered here; keep the environment fallback out too
    config["godeeep_cf_registry"]["local_root"] = None
    return config


@pytest.fixture(scope="module")
def california() -> dict:
    config = _layered("config.california.yaml")
    update_config(config, copy.deepcopy(RESOURCE_OVERLAY))
    return config


@pytest.fixture
def cfg(california) -> dict:
    return copy.deepcopy(california)


@pytest.fixture(autouse=True)
def _no_mirror_env(monkeypatch):
    monkeypatch.delenv("GODEEEP_LOCAL_ROOT", raising=False)


def _rw(config: dict) -> dict:
    return config["clustering"]["simplify_network"].setdefault("resource_weighting", {})


def _problems(config: dict) -> str:
    with pytest.raises(ValueError) as exc:
        validate_simpl_resource_weighting(config)
    return str(exc.value)


# ---------------------------------------------------------------- accepts


@pytest.mark.fast
def test_resource_overlay_validates_with_the_shipped_defaults(cfg):
    validate(copy.deepcopy(cfg), str(SCHEMA_PATH), set_default=False)
    assert resource_carriers(cfg) == ["onwind", "offwind_floating", "solar"]
    validate_simpl_resource_weighting(cfg)
    assert resource_weighting_settings(cfg) == RESOURCE_WEIGHTING_DEFAULTS
    assert RESOURCE_WEIGHTING_DEFAULTS["base_weather_year"] is None


@pytest.mark.fast
def test_default_config_is_a_no_op():
    config = _layered()
    assert config["clustering"]["simplify_network"]["weighting_strategy"] == "demand-capacity"
    validate_simpl_resource_weighting(config)
    # the shipped defaults equal the code defaults
    assert config["clustering"]["simplify_network"]["resource_weighting"] == RESOURCE_WEIGHTING_DEFAULTS


@pytest.mark.fast
def test_no_op_even_for_an_invalid_block_when_strategy_is_not_resource(cfg):
    cfg["clustering"]["simplify_network"]["weighting_strategy"] = "population"
    cfg["renewable"]["dataset"] = "atlite"
    _rw(cfg)["base_weather_year"] = 1900
    validate_simpl_resource_weighting(cfg)


@pytest.mark.fast
def test_pinned_2012_needs_no_mirror(cfg):
    """Zenodo serves the 2012 historical files, so a public checkout can pin 2012."""
    _rw(cfg)["base_weather_year"] = 2012
    validate_simpl_resource_weighting(cfg)


@pytest.mark.fast
def test_pinned_mirror_year_needs_an_active_local_source(cfg):
    _rw(cfg)["base_weather_year"] = 2013
    msg = _problems(cfg)
    assert "base_weather_year 2013" in msg
    for carrier in ("onwind", "offwind_floating", "solar"):
        assert f"carrier {carrier!r}" in msg
    assert "local_root" in msg  # the registry's own fix hint
    cfg["godeeep_cf_registry"]["local_root"] = MIRROR
    validate_simpl_resource_weighting(cfg)


# ---------------------------------------------------------------- rejects


@pytest.mark.fast
def test_rejects_modularity(cfg):
    cfg["clustering"]["simplify_network"]["algorithm"] = "modularity"
    assert "modularity" in _problems(cfg)


@pytest.mark.fast
def test_rejects_atlite(cfg):
    cfg["renewable"]["dataset"] = "atlite"
    assert "renewable.dataset: godeeep" in _problems(cfg)


@pytest.mark.fast
def test_rejects_missing_land_access(cfg):
    cfg["renewable_land_access"] = None
    assert "renewable_land_access" in _problems(cfg)


@pytest.mark.fast
def test_rejects_a_pinned_year_no_source_holds(cfg):
    cfg["godeeep_cf_registry"]["local_root"] = MIRROR
    _rw(cfg)["base_weather_year"] = 2023
    msg = _problems(cfg)
    assert "base_weather_year 2023" in msg
    for carrier in ("onwind", "offwind_floating", "solar"):
        assert f"carrier {carrier!r}" in msg
    assert "electricity.renewable_carriers" in msg


@pytest.mark.fast
def test_rejects_a_pinned_year_missing_for_the_wind_carriers_only(cfg):
    """Registry lacking wind_125m historical 2013: the wind carriers are named, solar is not."""
    cfg["godeeep_cf_registry"]["local_root"] = MIRROR
    _rw(cfg)["base_weather_year"] = 2013
    for source in cfg["godeeep_cf_registry"]["sources"]:
        datasets = source.get("datasets", {})
        if "wind_125m_historical_compressed" in datasets:
            datasets["wind_125m_historical_compressed"]["years"] = [2012]
    msg = _problems(cfg)
    assert "carrier 'offwind_floating'" in msg
    assert "carrier 'onwind'" in msg
    assert "carrier 'solar'" not in msg


@pytest.mark.fast
def test_rejects_a_carrier_without_godeeep_cf(cfg):
    cfg["electricity"]["renewable_carriers"] = ["onwind", "solar", "EGS", "hydro"]
    msg = _problems(cfg)
    assert "carrier 'EGS' has no GODEEEP CF source" in msg


@pytest.mark.fast
def test_rejects_an_nrel_artifact_the_retrieve_rule_cannot_fetch(cfg):
    cfg["renewable_land_access"] = "aggressive"
    msg = _problems(cfg)
    assert "caps_onwind_aggressive" in msg
    assert "retrieve_nrel_exclusion_artifact" in msg


@pytest.mark.fast
def test_rejects_an_empty_carrier_set(cfg):
    cfg["electricity"]["renewable_carriers"] = ["hydro"]
    assert "no clustering carriers" in _problems(cfg)


@pytest.mark.fast
def test_rejects_cf_kmeans_under_tamu(cfg):
    _rw(cfg).update(partition="kmeans", cf_feature_km=10)
    cfg["model_topology"]["transmission_network"] = "tamu"
    assert "partition 'kmeans'" in _problems(cfg)
    _rw(cfg)["cf_feature_km"] = 0
    validate_simpl_resource_weighting(cfg)
    _rw(cfg).update(cf_feature_km=10)
    cfg["model_topology"]["transmission_network"] = "reeds"
    validate_simpl_resource_weighting(cfg)


@pytest.mark.fast
def test_reports_every_problem_at_once(cfg):
    cfg["clustering"]["simplify_network"]["algorithm"] = "modularity"
    cfg["renewable"]["dataset"] = "atlite"
    _rw(cfg)["base_weather_year"] = 2023
    msg = _problems(cfg)
    assert "modularity" in msg and "godeeep" in msg and "2023" in msg


@pytest.mark.fast
@pytest.mark.parametrize(
    "key,value",
    [
        ("carriers", ["solar", "onwind"]),
        ("feature_weights", {"solar": 1.0}),
        ("carrier_weights", {"solar": 1.0}),
        ("cf_features", ["solar"]),
        ("partition", "ward"),
        ("cf_resolution", "weekly"),
        ("connectivity", "rook"),
        ("resource_share", 1.5),
        ("offshore_share", 1.0),
        ("base_weather_year", "2013"),
    ],
)
def test_schema_rejects_removed_keys_and_bad_values(california, key, value):
    bad = copy.deepcopy(california)
    _rw(bad)[key] = value
    with pytest.raises(WorkflowError, match="Error validating config file"):
        validate(bad, str(SCHEMA_PATH), set_default=False)


@pytest.mark.fast
def test_schema_rejects_resource_under_cluster_network(california):
    bad = copy.deepcopy(california)
    bad["clustering"]["cluster_network"]["weighting_strategy"] = "resource"
    with pytest.raises(WorkflowError, match="Error validating config file"):
        validate(bad, str(SCHEMA_PATH), set_default=False)


@pytest.mark.fast
def test_nrel_pattern_matches_the_retrieve_rule():
    text = (WORKFLOW_DIR / "rules" / "retrieve.smk").read_text()
    match = re.search(r'nrel_artifact=r"([^"]+)"', text)
    assert match, "retrieve_nrel_exclusion_artifact wildcard constraint not found"
    assert match.group(1) == NREL_ARTIFACT_PATTERN


# ---------------------------------------------------------------- which CF file


def _expected_paths(scenario: str, year: int) -> dict:
    return {
        "godeeep_cf_onwind": f"data/godeeep/{scenario}/wind_gen_cf_{year}_125m_compressed.nc",
        "nrel_avail_onwind": "data/nrel_exclusion/derived/avail_onwind_reference.nc",
        "nrel_caps_onwind": "data/nrel_exclusion/derived/caps_onwind_reference.nc",
        "godeeep_cf_offwind_floating": f"data/godeeep/{scenario}/wind_gen_cf_{year}_125m_compressed.nc",
        "nrel_avail_offwind_floating": "data/nrel_exclusion/derived/avail_offwind_floating_reference.nc",
        "nrel_caps_offwind_floating": "data/nrel_exclusion/derived/caps_offwind_floating_reference.nc",
        "godeeep_cf_solar": f"data/godeeep/{scenario}/solar_gen_cf_{year}_compressed.nc",
        "nrel_avail_solar": "data/nrel_exclusion/derived/avail_solar_reference.nc",
        "nrel_caps_solar": "data/nrel_exclusion/derived/caps_solar_reference.nc",
    }


@pytest.mark.fast
@pytest.mark.parametrize("weather_year", [2004, 2012, 2019])
def test_default_follows_the_runs_historical_weather_year(cfg, weather_year):
    cfg["renewable_weather_years"] = [weather_year]
    assert resource_cf_year(cfg) == ("historical", weather_year)
    assert substation_resource_paths(cfg, "data/") == _expected_paths("historical", weather_year)


@pytest.mark.fast
def test_default_follows_a_climate_scenario_at_the_first_horizon(cfg):
    cfg["renewable_scenarios"] = ["rcp85cooler"]
    cfg["scenario"]["planning_horizons"] = [2030, 2040]
    assert resource_cf_year(cfg) == ("rcp85cooler", 2030)
    assert substation_resource_paths(cfg, "data/") == _expected_paths("rcp85cooler", 2030)


@pytest.mark.fast
def test_output_tag_names_every_cf_input(cfg):
    """Wind hub height and NREL land-access variant are in the output names; overlays only where they apply."""
    cfg["renewable_weather_years"] = [2013]
    assert resource_carriers(cfg) == ["onwind", "offwind_floating", "solar"]
    assert resource_input_tag(cfg) == "historical2013_125m_reference"
    cfg["godeeep_wind_height"] = "_100m"
    cfg["renewable_land_access"] = "limited"
    cfg["apply_cec_basescreen"] = True
    assert resource_input_tag(cfg) == "historical2013_100m_limited_cec"
    cfg["apply_boem_osw"] = True
    assert resource_input_tag(cfg) == "historical2013_100m_limited_cec_boem"
    cfg["electricity"]["renewable_carriers"] = ["solar", "hydro"]  # no wind, no offshore carrier
    assert resource_input_tag(cfg) == "historical2013_limited_cec"


@pytest.mark.fast
@pytest.mark.parametrize("weather_year", [2004, 2013])
def test_pinned_year_is_used_whatever_the_runs_year(cfg, weather_year):
    _rw(cfg)["base_weather_year"] = 2013
    cfg["renewable_weather_years"] = [weather_year]
    assert substation_resource_paths(cfg, "data/") == _expected_paths("historical", 2013)
    cfg["renewable_scenarios"] = ["rcp85cooler"]
    assert substation_resource_paths(cfg, "data/") == _expected_paths("historical", 2013)


@pytest.mark.fast
def test_cf_request_config_patches_the_pinned_year_only(cfg):
    assert cf_request_config(cfg, "historical", 2013) is cfg  # nothing pinned
    _rw(cfg)["base_weather_year"] = 2013
    cfg["renewable_weather_years"] = [2019]
    patched = cf_request_config(cfg, "historical", 2013)
    assert patched["renewable_weather_years"] == [2013]
    assert patched["renewable_scenarios"] == ["historical"]
    assert cf_request_config(cfg, "historical", 2019) is cfg
    assert cf_request_config(cfg, "rcp85cooler", 2013) is cfg
    cfg["clustering"]["simplify_network"]["weighting_strategy"] = "population"
    assert cf_request_config(cfg, "historical", 2013) is cfg


@pytest.mark.fast
def test_retrieve_resolves_a_pinned_year_and_still_refuses_others(cfg):
    from retrieve_godeeep_cf import resolve_request

    cfg["godeeep_cf_registry"]["local_root"] = MIRROR
    _rw(cfg)["base_weather_year"] = 2013
    cfg["renewable_weather_years"] = [2019]
    resolution = resolve_request(cfg, "historical", "solar_gen_cf_2013_compressed")
    assert (resolution.year, resolution.filename) == (2013, "solar_gen_cf_2013_compressed.nc")
    assert resolve_request(cfg, "historical", "solar_gen_cf_2019_compressed").year == 2019
    with pytest.raises(ValueError, match="silently substitute"):
        resolve_request(cfg, "historical", "solar_gen_cf_2004_compressed")


# ---------------------------------------------------------------- DAG


def _dryrun(configfiles: list[str], targets: list[str], extra: list[str] | None = None) -> str:
    # targets first: --configfile, --rerun-triggers and --config all take several values
    cmd = ["snakemake", *targets, "-n", "--configfile", *configfiles, "--rerun-triggers", "mtime"]
    cmd += ["--config", f"godeeep_cf_registry={{local_root: {MIRROR}}}", *(extra or [])]
    env = {k: v for k, v in os.environ.items() if k != "GODEEEP_LOCAL_ROOT"}
    result = subprocess.run(cmd, cwd=WORKFLOW_DIR, capture_output=True, text=True, timeout=300, env=env)
    assert result.returncode == 0, f"{cmd}\nstderr:\n{result.stderr}\nstdout:\n{result.stdout[-3000:]}"
    return result.stdout


def _job_count(stdout: str, rule: str) -> int:
    match = re.search(rf"^{rule}\s+(\d+)$", stdout, re.MULTILINE)
    return int(match.group(1)) if match else 0


def _overlay(tmp_path: Path, name: str, extra: str = "") -> str:
    path = tmp_path / f"{name}.yaml"
    path.write_text(
        f"run: {{name: {name}}}\nrenewable_weather_years: [2004]\n"
        "electricity:\n  demand:\n    scenario:\n      servm_weather_years: [2004]\n"
        "clustering:\n  simplify_network:\n    weighting_strategy: resource\n" + extra,
    )
    return str(path)


@pytest.mark.fast
@pytest.mark.parametrize(
    "extra,year",
    [("", "2004"), ("    resource_weighting:\n      base_weather_year: 2013\n", "2013")],
    ids=["run-year", "pinned"],
)
def test_resource_dryrun_has_one_resource_job_on_the_right_file(tmp_path, extra, year):
    name = f"simpl_resource_dryrun_{year}"
    out = _dryrun(
        ["repo_data/config/config.california.yaml", _overlay(tmp_path, name, extra)],
        # own run.name, never built, so the dry-run DAG is complete whatever the workspace holds
        [f"resources/{name}/networks/western/elec_s100.nc"],
    )
    assert _job_count(out, "build_substation_resource_potential") == 1
    assert _job_count(out, "cluster_resources") == 1
    block = out[out.index("rule build_substation_resource_potential:") :]
    inputs = re.search(r"^\s+input: (.*)$", block, re.MULTILINE).group(1)
    assert f"_{year}_" in inputs
    assert f"historical{year}_125m_reference_table.csv" in block
    assert f"historical{year}_125m_reference_cf_daily.nc" in block
    other = "2013" if year == "2004" else "2004"
    assert f"_{other}_" not in inputs


@pytest.mark.fast
def test_default_dryrun_has_no_resource_job():
    out = _dryrun(["repo_data/config/config.default.yaml"], ["--until", "cluster_network"])
    assert _job_count(out, "build_substation_resource_potential") == 0
    assert _job_count(out, "cluster_resources") == 1
