"""Tier A — the merged config of every shipped config must satisfy the schema.

``workflow/Snakefile`` runs ``snakemake.utils.validate`` on the merged config
at parse time. This test replays the same merge and the same validation
without spawning snakemake, so a schema/config mismatch is caught in
milliseconds rather than at the top of a build.

It also pins the schema's reason for existing: a typo'd key inside one of the
closed subtrees, and an out-of-range enum value, must both fail.
"""

from __future__ import annotations

import copy
from pathlib import Path

import jsonschema
import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKFLOW_DIR = REPO_ROOT / "workflow"
CONFIG_DIR = WORKFLOW_DIR / "repo_data" / "config"
SCHEMA_PATH = WORKFLOW_DIR / "schemas" / "config.schema.yaml"

# Must match the unconditional configfile: chain in workflow/Snakefile.
LAYERS = [
    "config.slurm.yaml",
    "config.common.yaml",
    "config.plotting.yaml",
    "config.api.yaml",
    "config.sector.yaml",
    "config.default.yaml",
]

SHIPPED_CONFIGS = [
    "config.default.yaml",
    "config.tutorial.yaml",
    "config.test.yaml",
    "config.equivalence.yaml",
    "config.equivalence-usa.yaml",
]


def _load(name: str) -> dict:
    return yaml.safe_load((CONFIG_DIR / name).read_text()) or {}


def _merge(a: dict, b: dict) -> dict:
    """Deep-merge b into a; b wins on conflict.

    Kept dependency-light (no snakemake import) like the other Tier A tests.
    It differs from ``snakemake.utils.update_config`` in exactly one corner —
    an empty mapping merged onto a null yields ``{}`` here and ``None`` there —
    which only reaches ``model_topology.include``/``aggregate``, typed
    ``[object, "null"]`` in the schema and therefore valid either way.
    """
    out = dict(a)
    for k, v in b.items():
        if k in out and isinstance(out[k], dict) and isinstance(v, dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def _merged(user_config: str) -> dict:
    merged: dict = {}
    for name in LAYERS:
        merged = _merge(merged, _load(name))
    if user_config not in LAYERS:
        merged = _merge(merged, _load(user_config))
    return merged


@pytest.fixture(scope="module")
def schema() -> dict:
    return yaml.safe_load(SCHEMA_PATH.read_text())


@pytest.mark.fast
def test_schema_is_a_valid_json_schema(schema):
    jsonschema.Draft7Validator.check_schema(schema)


@pytest.mark.fast
@pytest.mark.parametrize("config_name", SHIPPED_CONFIGS)
def test_shipped_configs_validate(config_name, schema):
    jsonschema.validate(_merged(config_name), schema)


@pytest.mark.fast
def test_typo_in_closed_subtree_is_rejected(schema):
    """A misspelled key under `electricity:` must not silently fall through."""
    cfg = copy.deepcopy(_merged("config.default.yaml"))
    cfg["electricity"]["retirment"] = cfg["electricity"].pop("retirement")
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(cfg, schema)


@pytest.mark.fast
@pytest.mark.parametrize(
    "path,bad_value",
    [
        (("foresight",), "perfetc"),
        (("electricity", "retirement"), "econmic"),
        (("model_topology", "transmission_network"), "reads"),
        (("clustering", "cluster_network", "algorithm"), "hac"),
        (("solving", "solver", "name"), "gurbi"),
        (("costs", "atb", "scenario"), "moderate"),
        (("costs", "atb", "model_case"), "Market"),  # 2024 ATB label, gone from the 2025 ATB
        (("renewable_land_access",), "refrence"),
        (("renewable", "dataset"), "reed"),
        (("costs", "regional", "capex_multipliers", "source"), "reeds"),
        (("costs", "regional", "capex_multipliers", "source"), True),
        (("costs", "regional", "capex_multipliers", "source"), None),
        (("costs", "regional", "renewable_interconnection_costs", "enable"), "yes"),
        (("costs", "regional", "renewable_interconnection_costs", "reinforcement_component"), "yes"),
        (("costs", "regional", "renewable_interconnection_costs", "reinforcement_component"), "Auto"),
    ],
)
def test_bad_enum_values_are_rejected(path, bad_value, schema):
    cfg = copy.deepcopy(_merged("config.default.yaml"))
    node = cfg
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = bad_value
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(cfg, schema)


@pytest.mark.fast
@pytest.mark.parametrize("value", ["auto", True, False])
def test_interconnection_reinforcement_accepts_auto_and_booleans(value, schema):
    cfg = copy.deepcopy(_merged("config.default.yaml"))
    interconnection = cfg["costs"]["regional"]["renewable_interconnection_costs"]
    assert interconnection["reinforcement_component"] == "auto"
    interconnection["reinforcement_component"] = value
    jsonschema.validate(cfg, schema)


@pytest.mark.fast
@pytest.mark.parametrize("source", ["reeds_county", "eia_state", "none"])
@pytest.mark.parametrize("interconnection", [True, False])
def test_capex_multiplier_sources_are_valid_with_and_without_the_interconnection_cost(source, interconnection, schema):
    cfg = copy.deepcopy(_merged("config.default.yaml"))
    assert cfg["costs"]["regional"]["capex_multipliers"]["source"] == "reeds_county"
    cfg["costs"]["regional"]["capex_multipliers"]["source"] = source
    cfg["costs"]["regional"]["renewable_interconnection_costs"]["enable"] = interconnection
    jsonschema.validate(cfg, schema)


@pytest.mark.fast
@pytest.mark.parametrize(
    "path",
    [
        ("costs", "regional_multipliers"),
        ("costs", "regional", "enable"),
        ("costs", "regional", "capex_multipliers", "enable"),
        ("costs", "regional", "renewable_interconnection_costs", "reinforcement"),
    ],
)
def test_removed_and_misplaced_regional_cost_keys_are_rejected(path, schema):
    """``costs: regional_multipliers`` is gone, and its old key names have no place in ``costs: regional``."""
    cfg = copy.deepcopy(_merged("config.default.yaml"))
    node = cfg
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = {"enable": True} if path[-1] == "regional_multipliers" else True
    with pytest.raises(jsonschema.ValidationError, match="Additional properties"):
        jsonschema.validate(cfg, schema)


@pytest.mark.fast
@pytest.mark.parametrize(
    "credits,valid",
    [
        (
            {
                "itc_modifier": {"solar": 0.3, "offwind": {2030: 0.3, 2040: None}},
                "ptc_modifier": {"onwind": {2030: 27.5, 2035: 0}},
            },
            True,
        ),
        ({"itc_modifier": {"solar": 1.0}}, False),  # an ITC is a share of capex below 1
        ({"itc_modifier": {"solar": {2030: 1.2}}}, False),
        ({"ptc_modifier": {"onwind": -1}}, False),
        ({"ptc_modifier": {"onwind": "27.5"}}, False),
        ({"ptc_tax_rate": 0}, True),  # no gross-up
        ({"ptc_tax_rate": 1.0}, False),
        ({"ptc_tax_rate": None}, False),
    ],
)
def test_tax_credit_modifiers(credits, valid, schema):
    """ITC/PTC take one number per carrier or a {build year: number} mapping."""
    cfg = copy.deepcopy(_merged("config.default.yaml"))
    cfg["costs"].update(credits)
    if valid:
        jsonschema.validate(cfg, schema)
    else:
        with pytest.raises(jsonschema.ValidationError):
            jsonschema.validate(cfg, schema)


@pytest.mark.fast
def test_godeeep_requires_renewable_land_access_key(schema):
    """The godeeep conditional must fire when the key is missing entirely."""
    cfg = copy.deepcopy(_merged("config.default.yaml"))
    assert cfg["renewable"]["dataset"] == "godeeep"
    cfg.pop("renewable_land_access")
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(cfg, schema)


@pytest.mark.fast
def test_reeds_dataset_validates_and_needs_land_access(schema):
    """ReEDS picks its supply-curve variant by renewable_land_access, so null/missing is rejected."""
    cfg = copy.deepcopy(_merged("config.default.yaml"))
    cfg["renewable"]["dataset"] = "reeds"
    jsonschema.validate(cfg, schema)
    cfg["renewable_land_access"] = None
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(cfg, schema)
    cfg.pop("renewable_land_access")
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(cfg, schema)


@pytest.mark.fast
@pytest.mark.parametrize("sector", ["G", "E-G"])
@pytest.mark.parametrize("weather_years", [[2019], [2018, 2019], []])
def test_sector_weather_year_must_be_2018(sector, weather_years, schema):
    cfg = _merged("config.default.yaml")
    cfg["scenario"]["sector"] = sector
    cfg["renewable_weather_years"] = weather_years
    with pytest.raises(jsonschema.ValidationError) as exc_info:
        jsonschema.validate(cfg, schema)
    assert list(exc_info.value.path) == ["renewable_weather_years"]


@pytest.mark.fast
@pytest.mark.parametrize("sector", ["G", "E-G"])
def test_sector_weather_year_2018_is_supported(sector, schema):
    cfg = _merged("config.default.yaml")
    cfg["scenario"]["sector"] = sector
    cfg["renewable_weather_years"] = [2018]
    jsonschema.validate(cfg, schema)


@pytest.mark.fast
@pytest.mark.parametrize("sector", ["", "E"])
@pytest.mark.parametrize("weather_years", [[2019], [2018, 2019]])
def test_electricity_weather_years_remain_supported(sector, weather_years, schema):
    cfg = _merged("config.default.yaml")
    cfg["scenario"]["sector"] = sector
    cfg["renewable_weather_years"] = weather_years
    jsonschema.validate(cfg, schema)


@pytest.mark.fast
@pytest.mark.parametrize(
    "name,options",
    [
        ("highs", "gurobi-default"),  # the mistake the docs used to invite
        ("gurobi", "highs-default"),
        ("highs", "cplex-default"),
        ("cplex", "gurobi-pdhg"),
        ("cbc", "glpk-default"),
        ("glpk", "highs-ipx"),
    ],
)
def test_options_block_of_another_solver_is_rejected(name, options, schema):
    cfg = _merged("config.default.yaml")
    cfg["solving"]["solver"] = {"name": name, "options": options}
    with pytest.raises(jsonschema.ValidationError) as exc_info:
        jsonschema.validate(cfg, schema)
    assert list(exc_info.value.path) == ["solving", "solver", "options"]


@pytest.mark.fast
@pytest.mark.parametrize(
    "name,options",
    [
        ("highs", "highs-default"),
        ("highs", "highs-ipx"),
        ("gurobi", "gurobi-pdhg-gpu"),
        ("cbc", "cbc-default"),
        ("glpk", "glpk-default"),
        ("highs", "my-tuned-block"),  # a user's own block name is not checked
    ],
)
def test_options_block_of_the_same_solver_is_accepted(name, options, schema):
    cfg = _merged("config.default.yaml")
    cfg["solving"]["solver"] = {"name": name, "options": options}
    cfg["solving"]["solver_options"].setdefault(options, {"threads": 1})
    jsonschema.validate(cfg, schema)
