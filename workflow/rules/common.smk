# SPDX-FileCopyrightText: : 2023-2024 The PyPSA-Eur Authors
#
# SPDX-License-Identifier: MIT

import copy
from functools import partial, lru_cache

import os, re, sys

path = workflow.source_path("../scripts/_helpers.py")
# Materialize the sibling modules imported below (e.g. constants.py) into the
# same source-cache dir, or those imports fail under a fresh cache.
workflow.source_path("../scripts/constants.py")
workflow.source_path("../scripts/godeeep_cf_registry.py")
workflow.source_path("../scripts/simpl_weighting_config.py")
workflow.source_path("../scripts/regional_cost.py")  # reinforcement resolver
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
from simpl_weighting_config import (
    resource_cf_year,
    resource_input_tag,
    resource_weighting_enabled,
    resource_weighting_settings,
    validate_simpl_resource_weighting,
)

# Resource-quality simpl clustering (clustering.simplify_network.weighting_strategy:
# resource). A no-op for every other strategy; otherwise raises one ValueError
# naming each problem (carriers the resource path cannot serve, a pinned base
# weather year no registry source holds, ...). The RW_* values go into the
# build_substation_resource_potential output names, so a changed CF file (scenario,
# year, wind hub height, NREL land-access variant), resolution or connectivity never
# reuses a stale file under --rerun-triggers mtime.
validate_simpl_resource_weighting(config)
SIMPL_RESOURCE = resource_weighting_enabled(config)
_RW = resource_weighting_settings(config)
RW_SCENARIO, RW_YEAR = resource_cf_year(config) if SIMPL_RESOURCE else ("none", 0)
RW_TAG = resource_input_tag(config) if SIMPL_RESOURCE else "none"
RW_RESOLUTION = str(_RW["cf_resolution"])
RW_CONNECTIVITY = str(_RW["connectivity"])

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
    m = re.fullmatch(r"(\d+)([msac]?)", w.clusters)
    if w.clusters == "all":
        val = int(factor * (18000 + 180 * 4000))
    elif m.group(2) == "s":
        # every carrier aggregated: the small network
        val = int(factor * (15000 + 195 * int(m.group(1))))
    else:
        # plain / m / c / a keep {simpl}-level generators: scale with simpl
        val = int(factor * (50000 + 30 * int(w.simpl) + 195 * int(m.group(1))))
    return int(val * len(config_provider("scenario", "planning_horizons")(w)))
