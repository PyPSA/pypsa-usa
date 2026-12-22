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
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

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


# A dry run writes a clustering.resolution stamp file for the block it resolves
# (one file per block, so it cannot make a finished run stale). The cases below
# that change the block use their own run name, so nothing of theirs lands in
# the resources of a real ``test`` run.
DRYRUN_RUN = "pytest-resolution-dryrun"
DRYRUN_RUN_OVERRIDE = f"run={{name: {DRYRUN_RUN}}}"


@pytest.fixture(autouse=True, scope="module")
def _remove_dryrun_run_resources():
    path = WORKFLOW_DIR / "resources" / DRYRUN_RUN
    shutil.rmtree(path, ignore_errors=True)
    yield
    shutil.rmtree(path, ignore_errors=True)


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
        # clustering.resolution: a numeric {clusters} with a non-default block,
        # and a deprecated letter (translated into its block, with a warning).
        (
            "repo_data/config/config.test.yaml",
            "cluster_network",
            ["clustering={resolution: {existing: {thermal: base, storage: base}}}", DRYRUN_RUN_OVERRIDE],
        ),
        (
            "repo_data/config/config.test.yaml",
            "cluster_network",
            ["scenario={clusters: ['4a']}", DRYRUN_RUN_OVERRIDE],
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
@pytest.mark.parametrize(
    "overrides,message",
    [
        (["clustering={resolution: {new_build: {thermal: base}}}"], "clustering.resolution.new_build.thermal"),
        (
            ["scenario={clusters: ['4m']}", "clustering={resolution: {existing: {thermal: resource_region}}}"],
            "set either the suffix or",
        ),
    ],
)
def test_bad_resolution_block_fails_at_parse_time(overrides, message):
    result = subprocess.run(
        ["snakemake", "-n", "--configfile", "repo_data/config/config.test.yaml", "--quiet", "--config", *overrides],
        cwd=WORKFLOW_DIR,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode != 0
    assert message in result.stdout + result.stderr


@pytest.mark.fast
@pytest.mark.parametrize("target", ["docs_figures", "docs_simpl_resolutions"])
def test_docs_figure_targets_resolve_with_the_tutorial_block(target):
    """The docs figures ask for lettered ``{clusters}`` networks (``4m``, ``4c``, ``4a``) while
    ``config.tutorial.yaml`` carries its own ``clustering.resolution`` block. A lettered target
    outside ``scenario.clusters`` takes the block of its letter, so the DAG resolves.
    """
    result = subprocess.run(
        [
            "snakemake",
            "-n",
            target,
            "--configfile",
            "repo_data/config/config.tutorial.yaml",
            "--quiet",
            "--config",
            DRYRUN_RUN_OVERRIDE,
        ],
        cwd=WORKFLOW_DIR,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr + "\n".join(result.stdout.splitlines()[-50:])
    assert re.search(rf"^{target}\s+1$", result.stdout, re.MULTILINE)
    assert re.search(r"^cluster_network\s+[2-9]$", result.stdout, re.MULTILINE)


STAMP_RUN = "pytest-resolution-stamp"


@pytest.fixture
def stamp_dir():
    """The run's resources folder, removed before and after (a dry run leaves stamp files there)."""
    path = WORKFLOW_DIR / "resources" / STAMP_RUN
    shutil.rmtree(path, ignore_errors=True)
    yield path
    shutil.rmtree(path, ignore_errors=True)


def _dryrun_cluster_network(block, mode="-n"):
    overrides = [f"run={{name: {STAMP_RUN}}}"]
    if block:
        overrides.append(f"clustering={{resolution: {block}}}")
    result = subprocess.run(
        [
            "snakemake",
            mode,
            "--configfile",
            "repo_data/config/config.test.yaml",
            "--until",
            "cluster_network",
            "--rerun-triggers",
            "mtime",
            "--config",
            *overrides,
        ],
        cwd=WORKFLOW_DIR,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr + "\n".join(result.stdout.splitlines()[-50:])
    return result.stdout


def _stamp_input(out):
    """The stamp file among the inputs of cluster_network in a dry-run listing."""
    match = re.search(r"^rule cluster_network:\n\s*input: (.*)$", out, re.MULTILINE)
    assert match, out[-2000:]
    stamps = re.findall(rf"resources/{STAMP_RUN}/networks/\S+\.resolution_stamp\.[0-9a-f]{{10}}\.yaml", match.group(1))
    assert len(stamps) == 1, match.group(1)
    return WORKFLOW_DIR / stamps[0]


def _state(path):
    return path.read_text(), path.stat().st_mtime_ns


def _age(*paths):
    for path in paths:
        old = path.stat().st_mtime_ns - 10**10
        os.utime(path, ns=(old, old))


@pytest.mark.fast
def test_resolution_stamp_follows_the_block_the_network_was_built_with(stamp_dir):
    """cluster_network reads a stamp of the resolved block and records, next to its network, the
    block it clustered with. The stamp of a block is written anew (so cluster_network is due, also
    under ``--rerun-triggers mtime``) unless the record holds that block. Each block has its own
    stamp file, so planning with another block (``-n``, ``--d3dag`` ...) leaves a finished run as it is.
    """
    other = "{existing: {thermal: base}}"

    # never built: a stamp for the block, no record
    stamp_a = _stamp_input(_dryrun_cluster_network(None))
    record = stamp_a.with_name(stamp_a.name.split(".resolution_stamp.")[0] + ".resolution.yaml")
    assert not record.exists()
    default = yaml.safe_load(stamp_a.read_text())
    assert default["existing"] == {
        "hydro": "base",
        "renewable": "resource_region",
        "storage": "cluster",
        "thermal": "cluster",
    }
    assert default["source"] == "config"

    # what cluster_network leaves: the record of the block, written after the stamp
    record.write_text(stamp_a.read_text())
    _age(stamp_a, record)
    built = _state(stamp_a), _state(record)

    # the same block again: the same stamp, untouched
    assert _stamp_input(_dryrun_cluster_network(None)) == stamp_a
    assert (_state(stamp_a), _state(record)) == built

    # another block: its own, new stamp; the built run is as it was, whatever the mode
    stamp_b = _stamp_input(_dryrun_cluster_network(other))
    assert stamp_b != stamp_a
    assert yaml.safe_load(stamp_b.read_text())["existing"]["thermal"] == "base"
    _dryrun_cluster_network(other, mode="--d3dag")
    _dryrun_cluster_network(other, mode="--summary")
    assert (_state(stamp_a), _state(record)) == built
    assert _stamp_input(_dryrun_cluster_network(None)) == stamp_a
    assert (_state(stamp_a), _state(record)) == built

    # the network rebuilt with the other block: going back to the first block is due again
    record.write_text(stamp_b.read_text())
    _age(stamp_b)
    assert _stamp_input(_dryrun_cluster_network(other)) == stamp_b
    assert stamp_b.stat().st_mtime_ns < record.stat().st_mtime_ns
    assert _stamp_input(_dryrun_cluster_network(None)) == stamp_a
    assert stamp_a.stat().st_mtime_ns > record.stat().st_mtime_ns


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
