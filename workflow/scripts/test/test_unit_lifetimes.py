"""Evidence-based generator lifetimes, the remote-hydro lifetime fix, and lifetime vs cost recovery period.

Toy inputs only: small cost tables, a handful of plants, a one-bus network with
three investment periods, and synthetic survival frames with a known answer.
"""

import ast
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pypsa
import pytest

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

import add_electricity
import add_extra_components as aec
import build_cost_data
from add_electricity import (
    REMOTE_PREFIX,
    _attach_remote_batteries,
    _attach_remote_vre,
    attach_conventional_generators,
    attach_remote_units,
)
from eia_unit_survival import (
    COLUMNS,
    decide_lifetime,
    median_survival_age,
    survival,
    surviving_share_at,
)
from unit_lifetimes import cost_lifetime, existing_unit_lifetimes, load_unit_lifetimes

pytestmark = pytest.mark.fast

LIFETIMES_CSV = Path(__file__).resolve().parents[2] / "repo_data" / "unit_lifetimes" / "eia_unit_lifetimes.csv"
CC = "Natural Gas Fired Combined Cycle"
CT = "Natural Gas Fired Combustion Turbine"
STEAM = "Natural Gas Steam Turbine"
ICE = "Natural Gas Internal Combustion Engine"
PERIODS = [2030, 2040, 2050]


@pytest.fixture
def table() -> pd.Series:
    return load_unit_lifetimes(LIFETIMES_CSV)


def _costs(**lifetimes) -> pd.DataFrame:
    return pd.DataFrame({"lifetime": lifetimes})


# --------------------------------------------------------------------------- cost_lifetime


@pytest.mark.parametrize("value", [np.nan, 0.0, -5.0])
def test_cost_lifetime_meaningless_value_is_infinite(value):
    assert cost_lifetime(_costs(hydro=value), "hydro") == np.inf


def test_cost_lifetime_missing_carrier_or_field_is_infinite():
    assert cost_lifetime(_costs(CCGT=55.0), "hydro") == np.inf
    assert cost_lifetime(pd.DataFrame(), "hydro") == np.inf
    assert cost_lifetime(pd.DataFrame({"capex": {"hydro": 1.0}}), "hydro") == np.inf


def test_cost_lifetime_valid_value_and_custom_default():
    assert cost_lifetime(_costs(CCGT=55.0), "CCGT") == 55.0
    assert cost_lifetime(_costs(hydro=0.0), "hydro", default=100.0) == 100.0


# --------------------------------------------------------------------------- existing_unit_lifetimes


def test_existing_unit_lifetimes_per_technology(table):
    plants = pd.DataFrame(
        {
            "carrier": ["OCGT", "OCGT", "CCGT", "OCGT", "coal", "nuclear"],
            "technology_description": [CT, STEAM, CC, ICE, "Conventional Steam Coal", "Nuclear"],
        },
        index=["ct", "steam", "cc", "ice", "coal", "nuc"],
    )
    costs = _costs(OCGT=53.0, CCGT=55.0, coal=70.0)
    lifetimes = existing_unit_lifetimes(plants, costs, table)
    expected = pd.Series(
        {"ct": 53.0, "steam": 64.0, "cc": 55.0, "ice": 55.0, "coal": 70.0, "nuc": np.nan},
        name="lifetime",
    )
    pd.testing.assert_series_equal(lifetimes, expected)


def test_existing_unit_lifetimes_empty_table_is_todays_carrier_map():
    plants = pd.DataFrame({"carrier": ["OCGT", "coal"], "technology_description": [STEAM, "Coal"]})
    costs = _costs(OCGT=53.0, coal=70.0)
    out = existing_unit_lifetimes(plants, costs, pd.Series(dtype=float))
    pd.testing.assert_series_equal(out, plants.carrier.map(costs.lifetime).astype(float).rename("lifetime"))


def test_existing_unit_lifetimes_requires_technology_column(table):
    with pytest.raises(KeyError, match="technology_description"):
        existing_unit_lifetimes(pd.DataFrame({"carrier": ["OCGT"]}), _costs(OCGT=53.0), table)


# --------------------------------------------------------------------------- remote hydro


def _network() -> pypsa.Network:
    n = pypsa.Network()
    stamps = pd.DatetimeIndex([pd.Timestamp(f"{p}-07-01 {h:02d}:00") for p in PERIODS for h in range(2)])
    n.set_snapshots(pd.MultiIndex.from_arrays([stamps.year, stamps], names=["period", "timestep"]))
    n.set_investment_periods(periods=PERIODS)
    n.add("Bus", "b1", v_nom=230.0, carrier="AC")
    return n


def _remote_firm_hydro() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "carrier": ["hydro"],
            "bus": ["b1"],
            "p_nom": [100.0],
            "build_year": [1936],
            "ramp_limit_up": [1.0],
            "ramp_limit_down": [1.0],
            "efficiency": [1.0],
            "marginal_cost": [0.0],
            "vom": [0.0],
            "fuel_cost": [0.0],
            "heat_rate": [0.0],
            "summer_derate": [1.0],
            "winter_derate": [1.0],
        },
        index=[REMOTE_PREFIX + "HOOVER_TEST"],
    )


@pytest.mark.parametrize("blank", [0.0, np.nan])
def test_remote_firm_hydro_with_blank_cost_lifetime_is_active_in_every_period(blank):
    n = _network()
    units = _remote_firm_hydro()
    costs = pd.DataFrame(
        {"lifetime": {"hydro": blank, "CCGT": 55.0}, "annualized_capex_fom": {"hydro": 0.0, "CCGT": 1.0}},
    )
    attach_remote_units(n, units, costs, ["CCGT"], False)
    name = units.index[0]
    assert n.generators.at[name, "lifetime"] == np.inf
    for period in PERIODS:
        active = n.components["Generator"].get_active_assets(investment_period=period)
        assert bool(active[name]), f"{name} inactive in {period}"


@pytest.mark.parametrize("blank", [0.0, np.nan])
def test_remote_vre_with_blank_cost_lifetime_is_active_in_every_period(blank):
    n = _network()
    n.add("Carrier", ["solar"])
    n.add("Generator", "b1 solar", bus="b1", carrier="solar", p_max_pu=pd.Series(0.5, index=n.snapshots))
    vre = pd.DataFrame(
        {"carrier": ["solar"], "bus": ["b1"], "p_nom": [50.0], "build_year": [2020]},
        index=[REMOTE_PREFIX + "SOLAR_TEST"],
    )
    costs = pd.DataFrame({"lifetime": {"solar": blank}, "annualized_capex_fom": {"solar": 0.0}})
    assert _attach_remote_vre(n, vre, costs) == []
    name = vre.index[0]
    assert n.generators.at[name, "lifetime"] == np.inf
    for period in PERIODS:
        assert bool(n.components["Generator"].get_active_assets(investment_period=period)[name]), period


@pytest.mark.parametrize("blank", [0.0, np.nan])
def test_remote_battery_with_blank_cost_lifetime_is_active_in_every_period(blank):
    n = _network()
    n.add("Carrier", ["battery"])
    batteries = pd.DataFrame(
        {"bus": ["b1"], "p_nom": [20.0], "duration": [4.0], "build_year": [2022]},
        index=[REMOTE_PREFIX + "BESS_TEST"],
    )
    costs = pd.DataFrame(
        {"lifetime": {"4hr_battery_storage": blank}, "opex_fixed_per_kw": {"4hr_battery_storage": 0.0}}
    )
    _attach_remote_batteries(n, batteries, costs)
    name = batteries.index[0]
    assert n.storage_units.at[name, "lifetime"] == np.inf
    for period in PERIODS:
        assert bool(n.components["StorageUnit"].get_active_assets(investment_period=period)[name]), period


# --------------------------------------------------------------------------- existing fleet wiring


def _plants() -> pd.DataFrame:
    """One existing unit per case: three table technologies, one OCGT technology outside it, one coal unit."""
    index = ["ct", "steam", "cc", "other_gas", "coal"]
    return pd.DataFrame(
        {
            "carrier": ["OCGT", "OCGT", "CCGT", "OCGT", "coal"],
            "technology_description": [CT, STEAM, CC, "Other Natural Gas", "Conventional Steam Coal"],
            "p_nom": [100.0, 200.0, 300.0, 10.0, 400.0],
            "bus_assignment": "b1",
            "efficiency": np.nan,
            "vom": 1.0,
            "fuel_cost": 3.0,
            "heat_rate": 10.0,
            "marginal_cost": 31.0,
            "ramp_limit_up": 1.0,
            "ramp_limit_down": 1.0,
            "build_year": [1980, 1970, 2000, 1990, 1975],
            "heat_rate_mmbtu_per_mwh": 10.0,
            "balancing_authority_code": "CISO",
        },
        index=index,
    )


def test_attach_conventional_generators_takes_the_lifetime_of_each_technology(table):
    n = _network()
    costs = pd.DataFrame(
        {
            "lifetime": {"OCGT": 53.0, "CCGT": 55.0, "coal": 70.0},
            "efficiency": {"OCGT": 0.35, "CCGT": 0.55, "coal": 0.33},
            "annualized_capex_fom": {"OCGT": 0.0, "CCGT": 0.0, "coal": 0.0},
            "opex_variable_per_mwh": {"OCGT": 1.0, "CCGT": 1.0, "coal": 1.0},
        },
    )
    attach_conventional_generators(
        n,
        costs,
        _plants(),
        ["OCGT", "CCGT", "coal"],
        {"Generator": []},
        [],
        unit_commitment=False,
        unit_lifetimes=table,
    )
    lifetimes = n.generators.lifetime
    expected = {"Cct": 53.0, "Csteam": 64.0, "Ccc": 55.0, "Cother_gas": 53.0, "Ccoal": 70.0}
    assert lifetimes.loc[list(expected)].to_dict() == expected


def test_attach_conventional_generators_requires_the_lifetimes_table():
    with pytest.raises(TypeError, match="unit_lifetimes"):
        attach_conventional_generators(_network(), pd.DataFrame(), _plants(), [], {"Generator": []}, [])


def test_add_electricity_main_passes_the_lifetimes_table():
    """main() hands the rule's ``unit_lifetimes`` input to attach_conventional_generators."""
    tree = ast.parse(Path(add_electricity.__file__).read_text())
    main = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "main")
    calls = [
        node
        for node in ast.walk(main)
        if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "attach_conventional_generators"
    ]
    assert len(calls) == 1
    keywords = {kw.arg: ast.unparse(kw.value) for kw in calls[0].keywords}
    assert keywords.get("unit_lifetimes") == "load_unit_lifetimes(snakemake.input.unit_lifetimes)"
    rules = Path(__file__).resolve().parents[2] / "rules" / "build_electricity.smk"
    rule = rules.read_text().split("rule add_electricity:")[1].split("\nrule ")[0]
    assert 'unit_lifetimes="repo_data/unit_lifetimes/eia_unit_lifetimes.csv"' in rule


# --------------------------------------------------------------------------- lifetime vs cost recovery period

# Technical lifetimes differ from the 30-year cost recovery period on purpose:
# `lifetime` must take the former, `capital_cost` (the CRP annuity) the latter.
CANDIDATE_COSTS = pd.DataFrame(
    {
        "lifetime": {"OCGT": 53.0, "CCGT": 55.0, "hydro": 0.0, "4hr_battery_storage": 20.0, "8hr_battery_storage": 0.0},
        "cost_recovery_period_years": {
            "OCGT": 30.0,
            "CCGT": 30.0,
            "hydro": 30.0,
            "4hr_battery_storage": 15.0,
            "8hr_battery_storage": 15.0,
        },
        "annualized_capex_fom": {
            "OCGT": 1.1e5,
            "CCGT": 1.3e5,
            "hydro": 2.0e5,
            "4hr_battery_storage": 9.0e4,
            "8hr_battery_storage": 1.5e5,
        },
        "efficiency": {
            "OCGT": 0.35,
            "CCGT": 0.55,
            "hydro": 1.0,
            "4hr_battery_storage": 0.85,
            "8hr_battery_storage": 0.85,
        },
        "co2_emissions": {
            "OCGT": 0.18,
            "CCGT": 0.18,
            "hydro": 0.0,
            "4hr_battery_storage": 0.0,
            "8hr_battery_storage": 0.0,
        },
    },
).assign(opex_variable_per_mwh=0.0, heat_rate_mmbtu_per_mwh=0.0)


def test_vintage_copies_take_the_technical_lifetime_and_the_crp_annuity():
    n = _network()
    carriers = ["OCGT", "CCGT", "hydro"]
    n.add("Carrier", carriers)
    n.add(
        "Generator",
        [f"b1 {c}" for c in carriers],
        bus="b1",
        carrier=carriers,
        p_nom_extendable=True,
        p_nom_max=1000.0,
        build_year=PERIODS[0],
    )
    n.generators["land_region"] = ""
    gens = n.generators.copy()
    for year in PERIODS:
        aec.attach_multihorizon_existing_generators(n, CANDIDATE_COSTS, gens, year)
    for carrier, lifetime in (("OCGT", 53.0), ("CCGT", 55.0), ("hydro", np.inf)):
        for year in PERIODS:
            name = f"b1 {carrier} {year}"
            assert n.generators.at[name, "lifetime"] == lifetime, name
            assert n.generators.at[name, "capital_cost"] == CANDIDATE_COSTS.at[carrier, "annualized_capex_fom"], name


def test_expansion_copy_with_blank_cost_lifetime_is_active_in_every_period():
    n = _network()
    n.add("Carrier", ["hydro"])
    n.add(
        "Generator",
        "b1 hydro",
        bus="b1",
        carrier="hydro",
        p_nom=100.0,
        p_nom_extendable=True,
        p_nom_max=1000.0,
        build_year=1950,
        lifetime=np.inf,
    )
    n.generators["land_region"] = ""
    costs = CANDIDATE_COSTS.assign(opex_fixed_per_kw=10.0)
    aec.split_retirement_gens(n, costs, ["hydro"], economic=False)
    assert n.generators.at["b1 hydro", "lifetime"] == np.inf
    for period in PERIODS:
        active = n.components["Generator"].get_active_assets(investment_period=period)
        assert bool(active["b1 hydro"]), f"expansion copy inactive in {period}"


@pytest.mark.parametrize("blank", [0.0, np.nan])
def test_new_carrier_candidates_with_blank_cost_lifetime_are_active_in_every_period(monkeypatch, blank):
    monkeypatch.setattr(aec, "snakemake", SimpleNamespace(config={"costs": {}}), raising=False)
    n = _network()
    costs = CANDIDATE_COSTS.assign(marginal_cost=0.0)
    costs.loc["hydro", "lifetime"] = blank
    for year in PERIODS:
        aec.attach_multihorizon_new_generators(n, costs, ["hydro", "OCGT"], year)
    for year in PERIODS:
        assert n.generators.at[f"b1 hydro_{year}", "lifetime"] == np.inf
        assert n.generators.at[f"b1 OCGT_{year}", "lifetime"] == 53.0
    active = n.components["Generator"].get_active_assets(investment_period=PERIODS[-1])
    assert active[[f"b1 hydro_{year}" for year in PERIODS]].all()


def test_storage_candidates_take_the_technical_lifetime_and_the_crp_annuity():
    n = _network()
    carriers = ["4hr_battery_storage", "8hr_battery_storage"]
    for year in PERIODS:
        aec.attach_storageunits(n, CANDIDATE_COSTS, {"extendable_carriers": {"StorageUnit": carriers}}, year)
    for carrier, lifetime in (("4hr_battery_storage", 20.0), ("8hr_battery_storage", np.inf)):
        for year in PERIODS:
            name = f"b1 {carrier}_{year}"
            assert n.storage_units.at[name, "lifetime"] == lifetime, name
            assert n.storage_units.at[name, "capital_cost"] == CANDIDATE_COSTS.at[carrier, "annualized_capex_fom"]


# --------------------------------------------------------------------------- table vs cost table


def test_lifetimes_csv_schema_and_values():
    df = pd.read_csv(LIFETIMES_CSV)
    assert list(df.columns) == COLUMNS
    assert df.technology_description.is_unique
    assert (df.lifetime_years > 0).all()
    assert set(df.technology_description) == {CC, CT, STEAM, ICE}


def test_cost_table_gas_lifetimes_match_the_evidence_table():
    df = pd.read_csv(LIFETIMES_CSV).set_index("technology_description")
    cost_lifetimes = {row["pypsa-name"]: row["value"] for row in build_cost_data.LIFETIME_DATA}
    assert cost_lifetimes["OCGT"] == df.at[CT, "lifetime_years"]
    assert cost_lifetimes["CCGT"] == df.at[CC, "lifetime_years"]
    assert set(df.carrier) <= set(cost_lifetimes)
    assert all(v > 0 for v in cost_lifetimes.values())


# --------------------------------------------------------------------------- survival


def _units(rows) -> pd.DataFrame:
    """rows: (op_year, ret_year or None, capacity_mw)."""
    df = pd.DataFrame(rows, columns=["op_year", "ret_year", "capacity_mw"])
    df["retired"] = df.ret_year.notna()
    return df


def test_survival_known_answer():
    # Four 1,000 MW units built 1960, last report 2024 (all eligible to age 64).
    # Retire at ages 10, 30, 50; one survives. S(a) drops by 25 % after each retirement.
    df = _units([(1960, 1970, 1000.0), (1960, 1990, 1000.0), (1960, 2010, 1000.0), (1960, None, 1000.0)])
    curve = survival(df, 2024, ages=range(0, 61))
    s = curve.set_index("age").surviving_share
    assert s[10] == 1.0  # retired AT age 10 still counts as reaching 10
    assert s[11] == 0.75
    assert s[31] == 0.5
    assert s[51] == 0.25
    assert median_survival_age(curve) == 31.0
    assert decide_lifetime(median_survival_age(curve)) == 31
    assert surviving_share_at(curve, 40) == 0.5


def test_survival_only_counts_units_old_enough():
    # A young unit (built 2014) is eligible for ages <= 10 only; at age 20 only the old unit counts.
    df = _units([(1990, None, 1000.0), (2014, 2016, 1000.0)])
    curve = survival(df, 2024, ages=[5, 20])
    s = curve.set_index("age").surviving_share
    assert s[5] == 0.5
    assert s[20] == 1.0
    assert curve.set_index("age").n_eligible.to_dict() == {5: 2, 20: 1}


def test_survival_skips_ages_with_too_little_capacity():
    df = _units([(1990, None, 400.0)])
    assert survival(df, 2024, ages=[5]).empty
    assert len(survival(df, 2024, ages=[5], min_eligible_mw=100.0)) == 1


def test_curve_that_never_crosses_half_keeps_the_prior():
    df = _units([(1960, 1980, 1000.0), (1960, None, 3000.0)])
    curve = survival(df, 2024, ages=range(0, 61))
    assert curve.surviving_share.min() == 0.75
    assert np.isnan(median_survival_age(curve))
    assert decide_lifetime(median_survival_age(curve)) == 55
    assert np.isnan(surviving_share_at(curve, 70))
