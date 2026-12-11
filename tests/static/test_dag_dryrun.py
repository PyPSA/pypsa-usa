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


# A dry run writes the clustering.resolution stamp of the run it resolves. The
# cases below that change the block use their own run name, so they never
# touch the stamp (and with it the up-to-date state) of a real ``test`` run.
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


STAMP_RUN = "pytest-resolution-stamp"


@pytest.fixture
def stamp_dir():
    """The run's resources folder, removed before and after (the stamp is written by a dry run)."""
    path = WORKFLOW_DIR / "resources" / STAMP_RUN
    shutil.rmtree(path, ignore_errors=True)
    yield path
    shutil.rmtree(path, ignore_errors=True)


def _dryrun_cluster_network(block):
    overrides = [f"run={{name: {STAMP_RUN}}}"]
    if block:
        overrides.append(f"clustering={{resolution: {block}}}")
    result = subprocess.run(
        [
            "snakemake",
            "-n",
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


@pytest.mark.fast
def test_resolution_stamp_changes_only_with_the_block(stamp_dir):
    """cluster_network reads a stamp of the resolved block, rewritten only when the block changes,
    so under ``--rerun-triggers mtime`` a changed block re-runs cluster_network and an unchanged one
    does not.
    """
    stamp = stamp_dir / "networks" / "clustering_resolution_c4.yaml"

    out = _dryrun_cluster_network(None)
    match = re.search(r"^rule cluster_network:\n\s*input: (.*)$", out, re.MULTILINE)
    assert match and f"resources/{STAMP_RUN}/networks/clustering_resolution_c4.yaml" in match.group(1)
    default = yaml.safe_load(stamp.read_text())
    assert default["existing"] == {
        "hydro": "base",
        "renewable": "resource_region",
        "storage": "cluster",
        "thermal": "cluster",
    }
    assert default["source"] == "config"

    mtime = stamp.stat().st_mtime_ns
    os.utime(stamp, ns=(mtime - 10**9, mtime - 10**9))  # an old stamp, so a rewrite would show
    mtime = stamp.stat().st_mtime_ns
    _dryrun_cluster_network(None)
    assert stamp.stat().st_mtime_ns == mtime

    _dryrun_cluster_network("{existing: {thermal: base}}")
    assert stamp.stat().st_mtime_ns > mtime
    assert yaml.safe_load(stamp.read_text())["existing"]["thermal"] == "base"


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
