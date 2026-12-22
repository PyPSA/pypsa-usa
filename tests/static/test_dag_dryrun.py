"""Tier A — verify the snakemake DAG resolves on representative configs.

Catches: missing inputs, typo'd rule names, wildcard mismatches, and
syntactically broken ``.smk`` files. Runs ``snakemake -n`` (dry-run only,
no rule actually executes).

No seeding step: ``workflow/Snakefile`` reads its whole layered base and the
``policy_constraints/`` static inputs out of the tracked
``workflow/repo_data/config/`` tree, and treats the per-user files under
``workflow/config/`` as optional overlays. A fresh clone resolves without
``init_pypsa_usa.sh`` having been run.
"""

import os
import re
import subprocess
from pathlib import Path

import pytest

WORKFLOW_DIR = Path(__file__).resolve().parents[2] / "workflow"


# County-resolution overrides for the California config. `config.california.yaml`
# ships this same block commented out; snakemake's ``--config`` performs a
# recursive dict update, so only the listed sub-keys are replaced. California has
# 58 counties, and ``simpl: county`` selects the county-FIPS fast path in
# ``cluster_simpl``.
CALIFORNIA_COUNTY_OVERRIDE = [
    "scenario={clusters: [58], simpl: ['county']}",
    "model_topology={topological_boundaries: 'county'}",
]

# The California config runs historical weather year 2019, which only a local
# GODEEEP CF mirror holds. On a real machine its root comes from
# config/config.site.yaml; a dry run never opens the file, so any path will do.
LOCAL_MIRROR_OVERRIDE = ["godeeep_cf_registry={local_root: /path/to/godeeep_mirror}"]


@pytest.mark.fast
@pytest.mark.parametrize(
    "configfile,target,overrides",
    [
        ("repo_data/config/config.tutorial.yaml", "cluster_network", []),
        ("repo_data/config/config.tutorial.yaml", "solve_network", []),
        ("repo_data/config/config.tutorial.yaml", "solve_network", ["scenario={sector: E-H}"]),
        ("repo_data/config/config.default.yaml", "cluster_network", []),
        ("repo_data/config/config.test.yaml", "cluster_network", []),
        ("repo_data/config/config.california.yaml", "cluster_network", LOCAL_MIRROR_OVERRIDE),
        ("repo_data/config/config.california.yaml", "solve_network", LOCAL_MIRROR_OVERRIDE),
        (
            "repo_data/config/config.california.yaml",
            "cluster_network",
            CALIFORNIA_COUNTY_OVERRIDE + LOCAL_MIRROR_OVERRIDE,
        ),
    ],
    ids=lambda v: "+".join(v) if isinstance(v, list) else v,
)
def test_snakemake_dryrun_resolves(configfile, target, overrides):
    cmd = [
        "snakemake",
        "-n",
        "--configfile",
        configfile,
        "--until",
        target,
        "--quiet",
    ]
    if overrides:
        cmd += ["--config", *overrides]
    result = subprocess.run(
        cmd,
        cwd=WORKFLOW_DIR,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, (
        f"snakemake -n failed for {configfile} --until {target} (overrides={overrides})\n"
        f"stderr:\n{result.stderr}\n"
        f"stdout (last 50 lines):\n" + "\n".join(result.stdout.splitlines()[-50:])
    )


@pytest.mark.fast
def test_mirror_only_year_without_local_root_fails_at_parse_time():
    """Without a local mirror, weather year 2019 must fail early and say how to configure one.

    An empty ``local_root`` is passed explicitly so a developer's own
    config/config.site.yaml cannot turn this into a pass (``--config`` reads
    values with YAML's BaseLoader, so ``null`` would arrive as the string "null").
    The GODEEEP_LOCAL_ROOT fallback is dropped from the environment likewise.
    """
    env = {k: v for k, v in os.environ.items() if k != "GODEEEP_LOCAL_ROOT"}
    result = subprocess.run(
        [
            "snakemake",
            "-n",
            "--quiet",
            "--configfile",
            "repo_data/config/config.california.yaml",
            "--until",
            "cluster_network",
            "--config",
            "godeeep_cf_registry={local_root: ''}",
        ],
        cwd=WORKFLOW_DIR,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode != 0
    output = result.stdout + result.stderr
    assert "solar_historical_compressed" in output
    assert "2019" in output
    assert "config/config.site.yaml" in output
    assert "GODEEEP_LOCAL_ROOT" in output


@pytest.mark.fast
@pytest.mark.parametrize("sector", ["G", "E-G"])
def test_sector_weather_year_is_checked_at_workflow_start(tmp_path, sector):
    configfile = tmp_path / "sector.yaml"
    configfile.write_text(f"scenario:\n  sector: {sector}\nrenewable_weather_years: [2019]\n")
    result = subprocess.run(
        ["snakemake", "--list", "--configfile", str(configfile)],
        cwd=WORKFLOW_DIR,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode != 0
    output = result.stdout + result.stderr
    assert "Error validating config file" in output
    assert "renewable_weather_years" in output
    assert "Sector-coupled runs require" in output
    assert "[2018]" in output
    assert "[2019]" in output


@pytest.mark.fast
@pytest.mark.parametrize(("setting", "rejected"), [("true", True), ("false", False), ("auto", False)])
def test_reinforcement_without_interconnection_cost_is_checked_at_workflow_start(tmp_path, setting, rejected):
    """An explicit ``true`` does nothing while ``renewable_interconnection_costs.enable`` is off (the default)."""
    configfile = tmp_path / "reinforcement.yaml"
    configfile.write_text(
        f"costs:\n  regional:\n    renewable_interconnection_costs:\n      reinforcement_component: {setting}\n",
    )
    result = subprocess.run(
        ["snakemake", "--list", "--configfile", str(configfile)],
        cwd=WORKFLOW_DIR,
        capture_output=True,
        text=True,
        timeout=60,
    )
    output = result.stdout + result.stderr
    assert (result.returncode != 0) == rejected, output
    assert ("reinforcement_component: true has no effect" in output) == rejected


def _list_rules(tmp_path, costs_yaml: str) -> subprocess.CompletedProcess:
    configfile = tmp_path / "regional.yaml"
    configfile.write_text(costs_yaml)
    return subprocess.run(
        ["snakemake", "--list", "--configfile", str(configfile)],
        cwd=WORKFLOW_DIR,
        capture_output=True,
        text=True,
        timeout=60,
    )


@pytest.mark.fast
def test_removed_regional_multipliers_block_names_the_new_keys(tmp_path):
    """The old block fails with where each key went, not with the schema's "additional properties"."""
    result = _list_rules(tmp_path, "costs:\n  regional_multipliers:\n    renewable_interconnection: true\n")
    output = result.stdout + result.stderr
    assert result.returncode != 0
    assert "costs.regional_multipliers was replaced by costs.regional" in output
    assert "costs.regional_multipliers.enable -> costs.regional.capex_multipliers.source" in output
    assert (
        "costs.regional_multipliers.renewable_interconnection -> costs.regional.renewable_interconnection_costs.enable"
    ) in output
    assert "Additional properties" not in output


@pytest.mark.fast
@pytest.mark.parametrize("source", ["reeds_county", "eia_state", "none"])
def test_interconnection_cost_parses_under_every_multiplier_source(tmp_path, source):
    """The interconnection cost, with an explicit reinforcement ``true``, does not need the county multipliers."""
    result = _list_rules(
        tmp_path,
        "costs:\n  regional:\n"
        f"    capex_multipliers:\n      source: {source}\n"
        "    renewable_interconnection_costs:\n      enable: true\n      reinforcement_component: true\n",
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.fast
def test_hydrogen_sector_keeps_the_electricity_demand():
    """E-H adds hydrogen to the electricity only demand, without the end-use sectors of G."""
    result = subprocess.run(
        [
            "snakemake",
            "-n",
            "--configfile",
            "repo_data/config/config.tutorial.yaml",
            "--config",
            "scenario={sector: E-H}",
            "--until",
            "solve_network",
        ],
        cwd=WORKFLOW_DIR,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, (
        f"snakemake -n failed for sector E-H\nstderr:\n{result.stderr}\n"
        f"stdout (last 50 lines):\n" + "\n".join(result.stdout.splitlines()[-50:])
    )
    match = re.search(r"^rule add_sectors:\n\s*input: (.*)$", result.stdout, re.MULTILINE)
    assert match, f"no add_sectors job in the dry run output:\n{result.stdout}"
    inputs = match.group(1)
    assert "repo_data/hydrogen/adp2024_h2_demand.csv" in inputs
    assert "cop_" not in inputs
    assert "pop_layout" not in inputs
    assert "rule build_cop_profiles:" not in result.stdout


def _solve_network_inputs(overrides):
    """Return the ``solve_network`` input paths snakemake resolves in a dry run."""
    cmd = [
        "snakemake",
        "-n",
        "--configfile",
        "repo_data/config/config.tutorial.yaml",
        "--until",
        "solve_network",
    ]
    if overrides:
        cmd += ["--config", *overrides]
    result = subprocess.run(
        cmd,
        cwd=WORKFLOW_DIR,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, (
        f"snakemake -n failed (overrides={overrides})\nstderr:\n{result.stderr}\n"
        f"stdout (last 50 lines):\n" + "\n".join(result.stdout.splitlines()[-50:])
    )
    match = re.search(r"^rule solve_network:\n\s*input: (.*)$", result.stdout, re.MULTILINE)
    assert match, f"no solve_network job in the dry run output:\n{result.stdout}"
    return [path.strip() for path in match.group(1).split(",")]


@pytest.mark.fast
def test_interface_limits_input_follows_config_key(tmp_path):
    """``electricity: transmission_interface_limits`` selects the interface CSV.

    The key was declared in the schema, documented and defaulted, but
    ``solve_network`` hard-coded the repo path as its ``interface_limits``
    input, so pointing the key elsewhere had no effect. Assert the rule input
    tracks the config value: the default path by default, an overridden path
    when the key is overridden.
    """
    default_path = "repo_data/config/policy_constraints/transmission_interface_limits.csv"
    assert default_path in _solve_network_inputs([])

    custom = tmp_path / "custom_interface_limits.csv"
    custom.write_text((WORKFLOW_DIR / default_path).read_text())
    inputs = _solve_network_inputs([f"electricity={{transmission_interface_limits: '{custom}'}}"])
    assert str(custom) in inputs
    assert default_path not in inputs


@pytest.mark.fast
@pytest.mark.parametrize("sector", ["", "E"])
def test_co2_storage_input_in_electricity_studies(tmp_path, sector):
    """``co2: storage`` gives ``add_extra_components`` the CO2 storage CSV in electricity-only studies.

    The rules are parsed before the Snakefile pads an empty ``sector`` to ``E``,
    so the rule sees either spelling and must give the input for both.
    """
    configfile = tmp_path / "co2_storage.yaml"
    configfile.write_text(f"scenario:\n  sector: '{sector}'\nco2:\n  storage: true\n")
    result = subprocess.run(
        [
            "snakemake",
            "-n",
            "--configfile",
            "repo_data/config/config.tutorial.yaml",
            str(configfile),
            "--until",
            "add_extra_components",
        ],
        cwd=WORKFLOW_DIR,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, f"snakemake -n failed\nstderr:\n{result.stderr}"
    match = re.search(r"^rule add_extra_components:\n\s*input: (.*)$", result.stdout, re.MULTILINE)
    assert match, f"no add_extra_components job in the dry run output:\n{result.stdout}"
    assert "co2_storage_s" in match.group(1)


@pytest.mark.fast
@pytest.mark.parametrize("enable", [True, False])
def test_ambient_derate_inputs_in_electricity_studies(tmp_path, enable):
    """``conventional: ambient_derate`` gives ``add_extra_components`` the bus temperatures.

    An electricity-only GODEEEP study reads no cutout for its renewable profiles,
    so the bus temperatures must still resolve down to a cutout, without the
    population layouts of the heating temperatures; with the derate off nothing
    changes.
    """
    configfile = tmp_path / "ambient_derate.yaml"
    configfile.write_text(f"conventional:\n  ambient_derate:\n    enable: {str(enable).lower()}\n")
    result = subprocess.run(
        [
            "snakemake",
            "-n",
            "--configfile",
            "repo_data/config/config.tutorial.yaml",
            str(configfile),
            "--until",
            "add_extra_components",
        ],
        cwd=WORKFLOW_DIR,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, f"snakemake -n failed\nstderr:\n{result.stderr}"
    match = re.search(r"^rule add_extra_components:\n\s*input: (.*)$", result.stdout, re.MULTILINE)
    assert match, f"no add_extra_components job in the dry run output:\n{result.stdout}"
    inputs = match.group(1)
    assert ("temp_air_bus_s" in inputs) is enable
    assert ("outage_forced_temperature_murphy2019.csv" in inputs) is enable
    assert ("rule build_bus_temperature:" in result.stdout) is enable
    assert "rule build_population_layouts:" not in result.stdout
