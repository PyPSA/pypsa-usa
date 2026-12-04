# SPDX-FileCopyrightText: : 2023-2024 The PyPSA-Eur Authors
#
# SPDX-License-Identifier: MIT

import copy
from functools import partial, lru_cache

import os, re, sys

import yaml

path = workflow.source_path("../scripts/_helpers.py")
# Materialize the sibling modules imported below (e.g. constants.py) into the
# same source-cache dir, or those imports fail under a fresh cache.
workflow.source_path("../scripts/constants.py")
workflow.source_path("../scripts/godeeep_cf_registry.py")
workflow.source_path("../scripts/clustering_resolution.py")
workflow.source_path("../scripts/tax_credits.py")  # imported by _helpers
sys.path.insert(0, os.path.dirname(path))

from _helpers import (
    check_extendable_carriers,
    validate_checksum,
    update_config_from_wildcards,
)
from constants import HOURS_PER_YEAR
from snakemake.logging import logger
from snakemake.utils import update_config
from clustering_resolution import (
    resolve_resolution,
    validate_clustering_resolution,
    write_if_changed,
)

# clustering.resolution (replaces the {clusters} suffix letters): every
# scenario.clusters entry must resolve to a block whose cells are all allowed.
# Raises ValueError at parse time; logs the suffix-letter and exclude_carriers
# deprecations and the per-unit thermal expansion warning.
validate_clustering_resolution(config)

# Carriers listed under the wrong component are skipped without a word by the
# scripts that read the lists, so say it once here, before any rule runs.
for message in check_extendable_carriers(config["electricity"]["extendable_carriers"]):
    logger.warning(message)


def sector_letters(sector):
    """Sectors of a ``{sector}`` wildcard or ``scenario.sector`` ("" is electricity only)."""
    return set(filter(None, str(sector).split("-"))) | {"E"}


def sector_on(sector):
    """Every sector but electricity only ("" or E) is a sector coupled model."""
    return sector_letters(sector) != {"E"}


def gas_sector_on(sector):
    """Natural gas and the end-use (service, transport, industry) sectors."""
    return "G" in sector_letters(sector)


def hydrogen_sector_on(sector):
    return "H" in sector_letters(sector)


def get_config(config, keys, default=None):
    """Retrieve a nested value from a dictionary using a tuple of keys."""
    value = config
    for key in keys:
        if isinstance(value, list):
            value = value[key]
        else:
            value = value.get(key, default)
        if value == default:
            return default
    return value


def merge_configs(base_config, scenario_config):
    """Merge base config with a specific scenario without modifying the original."""
    merged = copy.deepcopy(base_config)
    update_config(merged, scenario_config)
    return merged


@lru_cache
def scenario_config(scenario_name):
    """Retrieve a scenario config based on the overrides from the scenario file."""
    return merge_configs(config, scenarios[scenario_name])


def static_getter(wildcards, keys, default):
    """Getter function for static config values."""
    config_with_wildcards = update_config_from_wildcards(
        config, wildcards, inplace=False
    )
    return get_config(config_with_wildcards, keys, default)


def dynamic_getter(wildcards, keys, default):
    """Getter function for dynamic config values based on scenario."""
    if "run" not in wildcards.keys():
        return get_config(config, keys, default)
    scenario_name = wildcards.run
    if scenario_name not in scenarios:
        raise ValueError(
            f"Scenario {scenario_name} not found in file {config['run']['scenario']['file']}."
        )
    config_with_scenario = scenario_config(scenario_name)
    config_with_wildcards = update_config_from_wildcards(
        config_with_scenario, wildcards, inplace=False
    )
    return get_config(config_with_wildcards, keys, default)


def config_provider(*keys, default=None):
    """Dynamically provide config values based on 'run' -> 'name'.

    Usage in Snakemake rules would look something like:
    params:
        my_param=config_provider("key1", "key2", default="some_default_value")
    """
    # Using functools.partial to freeze certain arguments in our getter functions.
    if config["run"].get("scenarios", {}).get("enable", False):
        return partial(dynamic_getter, keys=keys, default=default)
    else:
        return partial(static_getter, keys=keys, default=default)


def solver_threads(w):
    solver_options = config_provider("solving", "solver_options")(w)
    option_set = config_provider("solving", "solver", "options")(w)
    threads = solver_options[option_set].get("threads", 4)
    return threads


def memory(w):
    factor = 4.0
    for o in w.opts.split("-"):
        m = re.match(r"^(\d+)h$", o, re.IGNORECASE)
        if m is not None:
            factor /= int(m.group(1))
            break
    for o in w.opts.split("-"):
        m = re.match(r"^(\d+)seg$", o, re.IGNORECASE)
        if m is not None:
            factor *= int(m.group(1)) / HOURS_PER_YEAR
            break
    resolution = resolve_resolution(
        w.clusters,
        config_provider("clustering", "resolution", default=None)(w),
        config_provider(
            "clustering", "cluster_network", "exclude_carriers", default=[]
        )(w),
    )
    merged = all(level == "cluster" for level in resolution.existing.values()) and all(
        axes.get("existing", "cluster") == "cluster"
        for axes in resolution.overrides.values()
    )
    if w.clusters == "all":
        val = int(factor * (18000 + 180 * 4000))
    elif merged:
        # every existing class merged per cluster bus: the small network
        val = int(factor * (15000 + 195 * int(re.match(r"\d+", w.clusters).group())))
    else:
        # some class keeps {simpl}-level or unit rows: scale with simpl
        val = int(
            factor
            * (
                50000
                + 30 * int(w.simpl)
                + 195 * int(re.match(r"\d+", w.clusters).group())
            )
        )
    return int(val * len(config_provider("scenario", "planning_horizons")(w)))


def clustering_resolution_stamp(wildcards):
    """Input function of cluster_network: the resolved clustering.resolution block as a file.

    Written only when its content changes, so under ``--rerun-triggers mtime``
    a changed block re-runs cluster_network and everything downstream, and an
    unchanged one leaves the mtime alone. A dry run writes the stamp too.
    """
    block = config_provider("clustering", "resolution", default=None)(wildcards)
    exclude = config_provider(
        "clustering", "cluster_network", "exclude_carriers", default=[]
    )(wildcards)
    res = resolve_resolution(wildcards.clusters, block, exclude)
    path = RESOURCES + f"clustering_resolution_c{wildcards.clusters}.yaml"
    write_if_changed(path, yaml.safe_dump(res.to_dict(), sort_keys=True))
    # Snakemake 7 caches directory listings (IOCache inventory): if the run's
    # resources/ folder was scanned, or found missing, before this function ran,
    # the file just written would be reported as a missing input. Record it.
    iocache = getattr(workflow, "iocache", None)
    if iocache is not None and iocache.active:
        iocache.exists_local[path] = True
    return path
