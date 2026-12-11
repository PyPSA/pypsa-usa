"""Thermal new build: one generic candidate per (cluster bus, carrier, period).

Toy input: 3 plants on 2 buses -- CCGT U1 400 MW
and U2 200 MW on ``c1``, OCGT U3 100 MW on ``c2`` -- two investment periods
(2030, 2040), extendable CCGT, OCGT, nuclear, hydrogen_ct (``min_year`` 2040)
and solar. The candidate unit table is the tracked
``repo_data/unit_commitment/candidate_units.csv``.
"""

import logging
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pypsa
import pytest
import yaml

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

import add_extra_components as aec
from _helpers import calculate_annuity
from clustering_resolution import carrier_class
from resource_region import LEVEL_CLUSTER, LEVEL_SIMPL, fill_region_columns
from unit_commitment_defaults import UC_BOUNDS

pytestmark = pytest.mark.fast

PERIODS = [2030, 2040]
BUSES = ["c1", "c2"]
UNITS_CSV = Path(__file__).resolve().parents[2] / "repo_data" / "unit_commitment" / "candidate_units.csv"
THERMAL_EXTENDABLE = ["CCGT", "OCGT", "nuclear", "hydrogen_ct"]
MIN_YEARS = {"hydrogen_ct": 2040}


def _cost_table(capex_scale: float) -> pd.DataFrame:
    """Cost table of one period; marginal_cost = vom + fuel ($/MMBtu) x heat rate."""
    carriers = ["CCGT", "OCGT", "nuclear", "hydrogen_ct", "solar", "4hr_battery_storage"]
    vom = {"CCGT": 1.7, "OCGT": 0.7, "nuclear": 3.8, "hydrogen_ct": 0.7, "solar": 0.0, "4hr_battery_storage": 0.0}
    heat_rate = {
        "CCGT": 6.4,
        "OCGT": 9.9,
        "nuclear": 10.4,
        "hydrogen_ct": 9.9,
        "solar": 0.0,
        "4hr_battery_storage": 0.0,
    }
    fuel_mmbtu = {"CCGT": 3.0, "OCGT": 3.0, "nuclear": 0.7, "hydrogen_ct": 12.0, "solar": 0.0, "4hr_battery_storage": 0}
    df = pd.DataFrame(
        {
            "annualized_capex_fom": {
                "CCGT": 1.3e5,
                "OCGT": 1.1e5,
                "nuclear": 6.0e5,
                "hydrogen_ct": 1.2e5,
                "solar": 4.0e4,
                "4hr_battery_storage": 3.0e4,
            },
            "opex_fixed_per_kw": {
                "CCGT": 20.0,
                "OCGT": 15.0,
                "nuclear": 120.0,
                "hydrogen_ct": 16.0,
                "solar": 10.0,
                "4hr_battery_storage": 25.0,
            },
            "lifetime": {
                "CCGT": 55.0,
                "OCGT": 53.0,
                "nuclear": 60.0,
                "hydrogen_ct": 30.0,
                "solar": 30.0,
                "4hr_battery_storage": 15.0,
            },
            "efficiency": {
                "CCGT": 0.53,
                "OCGT": 0.345,
                "nuclear": 0.33,
                "hydrogen_ct": 0.345,
                "solar": 1.0,
                "4hr_battery_storage": 0.85,
            },
            "co2_emissions": dict.fromkeys(carriers, 0.0),
            "opex_variable_per_mwh": vom,
            "heat_rate_mmbtu_per_mwh": heat_rate,
            "fuel_cost_real_per_mwhth": {c: fuel_mmbtu[c] * aec.MMBTU_PER_MWH for c in carriers},
        },
    )
    df["annualized_capex_fom"] *= capex_scale
    df["marginal_cost"] = df.opex_variable_per_mwh + pd.Series(fuel_mmbtu) * df.heat_rate_mmbtu_per_mwh
    return df


COSTS = {2030: _cost_table(1.0), 2040: _cost_table(0.9)}


def _elec_config(extra_generators=()):
    return {
        "renewable_carriers": ["solar", "onwind", "offwind_floating", "hydro"],
        "conventional_carriers": ["CCGT", "OCGT"],
        "extendable_carriers": {
            "Generator": ["solar", *THERMAL_EXTENDABLE, *extra_generators],
            "StorageUnit": ["4hr_battery_storage"],
        },
    }


def toy_network() -> pypsa.Network:
    """Clustered network as cluster_network leaves it with existing thermal kept per unit (``existing.thermal: base``)."""
    n = pypsa.Network()
    stamps = pd.DatetimeIndex([pd.Timestamp(f"{p}-07-01 {h:02d}:00") for p in PERIODS for h in range(4)])
    n.set_snapshots(pd.MultiIndex.from_arrays([stamps.year, stamps], names=["period", "timestep"]))
    n.set_investment_periods(periods=PERIODS)
    n.add("Bus", BUSES, v_nom=230.0, carrier="AC")
    n.add("Carrier", ["CCGT", "OCGT", "solar"])
    common = dict(p_nom_extendable=True, committable=True, min_up_time=3.0, min_down_time=5.0, up_time_before=0)
    n.add(
        "Generator",
        "U1",
        bus="c1",
        carrier="CCGT",
        p_nom=400.0,
        build_year=2001,
        lifetime=55.0,
        efficiency=0.5,
        marginal_cost=30.0,
        p_min_pu=0.43,
        p_max_pu=pd.Series(0.9, index=n.snapshots),
        **common,
    )
    n.add(
        "Generator",
        "U2",
        bus="c1",
        carrier="CCGT",
        p_nom=200.0,
        build_year=2010,
        lifetime=55.0,
        efficiency=0.5,
        marginal_cost=32.0,
        p_min_pu=0.43,
        p_max_pu=0.8,
        **common,
    )
    n.add(
        "Generator",
        "U3",
        bus="c2",
        carrier="OCGT",
        p_nom=100.0,
        build_year=2015,
        lifetime=53.0,
        efficiency=0.35,
        marginal_cost=60.0,
        p_min_pu=0.46,
        p_max_pu=0.95,
        **common,
    )
    hours = np.arange(len(n.snapshots))
    for k, bus in enumerate(BUSES):
        profile = pd.Series(np.clip(np.sin((hours + k) / 4 * np.pi), 0, None), index=n.snapshots)
        n.add(
            "Generator",
            f"{bus} solar",
            bus=bus,
            carrier="solar",
            p_nom=10.0,
            p_nom_extendable=True,
            p_nom_max=500.0,
            build_year=PERIODS[0],
            lifetime=30.0,
            p_max_pu=profile,
            cf_source=bus,
        )
    gens = n.generators
    gens["vom_cost"] = gens.carrier.map({"CCGT": 1.5, "OCGT": 0.8, "solar": 0.0})
    gens["heat_rate"] = gens.carrier.map({"CCGT": 7.0, "OCGT": 10.5, "solar": 0.0})
    gens["fuel_cost"] = gens.carrier.map({"CCGT": 3.2, "OCGT": 3.2, "solar": 0.0})
    gens["resource_region"] = gens.bus
    gens["region_level"] = LEVEL_SIMPL
    gens["land_region"] = ""
    return n


def build(retirement="economic", unit_commitment=True, units=None, costs=None, extra_generators=()):
    n = toy_network()
    thermal = aec.attach_generator_and_storage_options(
        n,
        costs or COSTS,
        _elec_config(extra_generators),
        retirement=retirement,
        units=aec.load_candidate_units(UNITS_CSV) if units is None else units,
        unit_commitment=unit_commitment,
        min_years=MIN_YEARS,
    )
    fill_region_columns(n)
    aec.check_generator_invariants(n, thermal)
    return n, thermal


def _candidates(n):
    gens = n.generators
    thermal = gens.carrier.isin(THERMAL_EXTENDABLE)
    return gens[thermal & gens.p_nom_extendable & gens.p_nom.eq(0)]


# --------------------------------------------------------------------------- one candidate per bus, carrier and period


def test_one_candidate_per_bus_carrier_period():
    n, _ = build()
    cands = _candidates(n)
    # 2 buses x {CCGT, OCGT, nuclear} x 2 periods + 2 buses x hydrogen_ct x 2040 only
    assert len(cands) == 2 * 3 * 2 + 2 * 1 == 14
    cells = cands.groupby(["bus", "carrier", "build_year"]).size()
    assert (cells == 1).all()
    expected = {(b, c, y) for b in BUSES for c in ("CCGT", "OCGT", "nuclear") for y in PERIODS}
    expected |= {(b, "hydrogen_ct", 2040) for b in BUSES}
    assert set(cells.index) == expected
    assert set(cands.index) == {f"{b} {c}_{y}" for b, c, y in expected}
    # no per-plant twins or vintages
    assert not {"U1", "U2", "U3", "U1 2030", "U1 2040", "U3 2030"} & set(n.generators.index)
    thermal = n.generators.carrier.isin(THERMAL_EXTENDABLE)
    assert not n.generators.index[thermal].str.endswith((" 2030", " 2040")).any()
    assert (cands.region_level == LEVEL_CLUSTER).all()


def test_economic_existing_rows_keep_their_unit_data():
    n, _ = build(retirement="economic")
    gens = n.generators
    for name, p_nom, build_year, lifetime, carrier in (
        ("U1", 400.0, 2001, 55.0, "CCGT"),
        ("U2", 200.0, 2010, 55.0, "CCGT"),
        ("U3", 100.0, 2015, 53.0, "OCGT"),
    ):
        row = gens.loc[f"{name} existing"]
        assert row.p_nom == p_nom
        assert row.build_year == build_year
        assert row.lifetime == lifetime
        assert row.p_nom_extendable
        assert row.p_nom_max == p_nom
        assert row.p_nom_min == 0
        assert row.capital_cost == COSTS[2030].at[carrier, "opex_fixed_per_kw"] * 1e3
        assert row.region_level == LEVEL_SIMPL
    # U1's time series moved to the renamed row, none left under the old name
    assert "U1 existing" in n.generators_t.p_max_pu.columns
    assert "U1" not in n.generators_t.p_max_pu.columns


def test_technical_retirement_keeps_names_and_freezes_existing_units():
    n, _ = build(retirement="technical")
    gens = n.generators
    assert not gens.index[gens.carrier.isin(THERMAL_EXTENDABLE)].str.endswith(" existing").any()
    for name, p_nom, build_year, lifetime in (("U1", 400.0, 2001, 55.0), ("U3", 100.0, 2015, 53.0)):
        row = gens.loc[name]
        assert not row.p_nom_extendable
        assert row.p_nom == p_nom
        assert row.p_nom_min == p_nom
        assert row.build_year == build_year
        assert row.lifetime == lifetime
    assert len(_candidates(n)) == 14


def test_candidate_costs_equal_the_cost_table_of_their_period():
    n, _ = build()
    gens = n.generators
    for year in PERIODS:
        costs = COSTS[year]
        for carrier in ("CCGT", "OCGT", "nuclear"):
            row = gens.loc[f"c1 {carrier}_{year}"]
            assert row.capital_cost == pytest.approx(costs.at[carrier, "annualized_capex_fom"])
            assert row.marginal_cost == pytest.approx(costs.at[carrier, "marginal_cost"])
            assert row.efficiency == pytest.approx(costs.at[carrier, "efficiency"])
            assert row.lifetime == costs.at[carrier, "lifetime"]
            assert row.build_year == year
            assert row.vom_cost == pytest.approx(costs.at[carrier, "opex_variable_per_mwh"])
            assert row.heat_rate == pytest.approx(costs.at[carrier, "heat_rate_mmbtu_per_mwh"])
            assert row.fuel_cost == pytest.approx(costs.at[carrier, "fuel_cost_real_per_mwhth"] / 3.412)
            assert row.marginal_cost == pytest.approx(row.vom_cost + row.fuel_cost * row.heat_rate)


def test_uc_on_candidates_take_the_defaults_and_the_reference_unit():
    n, _ = build(unit_commitment=True)
    ccgt = n.generators.loc["c1 CCGT_2030"]
    bounds = UC_BOUNDS["CCGT"]
    assert bool(ccgt.committable)
    assert ccgt.unit_size_mw == 418.0
    assert ccgt.start_up_cost == pytest.approx(75.0 * 418.0)
    assert ccgt.min_up_time == bounds["up_h"][2] == 4.0
    assert ccgt.min_down_time == bounds["down_h"][2] == 6.0
    assert ccgt.ramp_limit_up == ccgt.ramp_limit_down == 0.6
    # capacity-weighted mean p_max_pu of U1 (400 MW, 0.9 series) and U2 (200 MW, 0.8)
    assert ccgt.p_max_pu == pytest.approx((400 * 0.9 + 200 * 0.8) / 600)
    assert ccgt.p_min_pu == pytest.approx(0.40)
    assert ccgt.up_time_before == 0
    # no existing nuclear in the footprint: p_max_pu 1, nuclear p_min_pu default
    nuc = n.generators.loc["c2 nuclear_2040"]
    assert nuc.p_max_pu == 1.0
    assert nuc.p_min_pu == pytest.approx(UC_BOUNDS["nuclear"]["p_min_pu"][1])
    assert nuc.start_up_cost == pytest.approx(UC_BOUNDS["nuclear"]["start_usd_mw"][2] * 2156.0)


def test_hydrogen_ct_takes_ocgt_bounds_with_its_own_size():
    n, _ = build(unit_commitment=True)
    units = aec.load_candidate_units(UNITS_CSV)
    h2 = n.generators.loc["c1 hydrogen_ct_2040"]
    ocgt = UC_BOUNDS["OCGT"]
    assert units.at["hydrogen_ct", "uc_carrier"] == "OCGT"
    assert h2.unit_size_mw == units.at["hydrogen_ct", "unit_size_mw"]
    assert h2.start_up_cost == pytest.approx(ocgt["start_usd_mw"][2] * units.at["hydrogen_ct", "unit_size_mw"])
    assert h2.min_up_time == ocgt["up_h"][2]
    assert h2.ramp_limit_up == ocgt["ramp"][2]
    assert h2.p_min_pu == pytest.approx(ocgt["p_min_pu"][1])
    assert "c1 hydrogen_ct_2030" not in n.generators.index


def test_uc_off_candidates_are_not_committable_and_carry_no_must_run():
    n, _ = build(unit_commitment=False)
    cands = _candidates(n)
    assert not cands.committable.astype(bool).any()
    assert (cands.p_min_pu == 0).all()
    assert (cands.start_up_cost == 0).all()
    assert (cands.min_up_time == 0).all()
    assert (cands.min_down_time == 0).all()
    assert (cands.unit_size_mw > 0).all()


def test_uc_off_candidates_keep_ramp_limits_and_may_run_in_the_first_snapshot():
    """Without unit commitment a candidate keeps its carrier's ramp limit and PyPSA's ``up_time_before = 1``.

    With ``up_time_before = 0`` PyPSA treats a non-committable unit with a ramp limit
    as off before the horizon, so its output in the first snapshot is capped at zero.
    """
    n, _ = build(unit_commitment=False)
    cands = _candidates(n)
    probe = pypsa.Network()
    probe.add("Bus", "b")
    probe.add("Generator", "g", bus="b")
    default = probe.generators.at["g", "up_time_before"]
    assert default == 1
    assert (cands.up_time_before == default).all()
    for carrier, uc_carrier in (("CCGT", "CCGT"), ("OCGT", "OCGT"), ("nuclear", "nuclear")):
        rows = cands[cands.carrier == carrier]
        ramp = UC_BOUNDS[uc_carrier]["ramp"][2]
        assert (rows.ramp_limit_up == ramp).all(), carrier
        assert (rows.ramp_limit_down == ramp).all(), carrier


def test_uc_on_candidates_start_with_no_prior_commitment():
    """Committable candidates start uncommitted, as committable existing units do in add_electricity."""
    n, _ = build(unit_commitment=True)
    cands = _candidates(n)
    assert cands.committable.astype(bool).all()
    assert (cands.up_time_before == 0).all()


@pytest.mark.parametrize("unit_commitment", [False, True])
def test_operating_parameters_set_up_time_before_only_when_committable(unit_commitment):
    units = aec.load_candidate_units(UNITS_CSV)
    params = aec.candidate_operating_parameters("CCGT", COSTS[2030], units, unit_commitment, 0.9)
    assert ("up_time_before" in params) is unit_commitment
    if unit_commitment:
        assert params["up_time_before"] == 0


def test_candidate_p_max_pu_does_not_depend_on_how_existing_units_are_merged():
    """Per-unit rows and their capacity-weighted merge give the candidate the same ``p_max_pu``."""
    per_unit = toy_network()
    merged = toy_network()
    u1 = merged.generators_t.p_max_pu["U1"]
    weighted = (400.0 * u1 + 200.0 * 0.8) / 600.0
    merged.remove("Generator", ["U1", "U2"])
    merged.add(
        "Generator",
        "c1 CCGT",
        bus="c1",
        carrier="CCGT",
        p_nom=600.0,
        p_nom_extendable=True,
        efficiency=0.5,
        marginal_cost=31.0,
        p_max_pu=weighted,
        region_level=LEVEL_CLUSTER,
    )
    values = [aec._fleet_mean_p_max_pu(net, "CCGT") for net in (per_unit, merged)]
    assert values[0] == pytest.approx(values[1])
    assert values[0] == pytest.approx((400 * 0.9 + 200 * 0.8) / 600)


def test_absent_renewable_carrier_gets_no_candidate(caplog):
    with caplog.at_level(logging.WARNING, logger="add_extra_components"):
        n, _ = build(extra_generators=("offwind_floating",))
    assert not n.generators.carrier.eq("offwind_floating").any()
    assert "offwind_floating" in caplog.text  # no resource site in the footprint (#974)


def test_renewable_vintages_are_unchanged():
    n, _ = build()
    gens = n.generators
    for bus in BUSES:
        assert {f"{bus} solar existing", f"{bus} solar 2030", f"{bus} solar 2040"} <= set(gens.index)
        assert f"{bus} solar" not in gens.index


# --------------------------------------------------------------------------- errors


def test_thermal_carrier_missing_from_the_unit_table_raises():
    units = aec.load_candidate_units(UNITS_CSV).drop(index="nuclear")
    with pytest.raises(ValueError, match="nuclear"):
        build(units=units)


def test_nan_cost_table_marginal_cost_raises():
    costs = {y: c.copy() for y, c in COSTS.items()}
    costs[2030].loc["nuclear", "marginal_cost"] = np.nan
    with pytest.raises(ValueError, match="nuclear"):
        build(costs=costs)


def test_candidate_unit_table_covers_every_thermal_cost_carrier():
    units = aec.load_candidate_units(UNITS_CSV)
    assert set(units.uc_carrier) <= set(UC_BOUNDS)
    assert (units.unit_size_mw > 0).all()
    for carrier in units.index:
        assert carrier_class(carrier, "Generator", ["solar", "onwind", "hydro"]) == "thermal", carrier
    assert {"CCGT", "OCGT", "nuclear", "SMR", "hydrogen_ct", "CCGT-95CCS", "coal"} <= set(units.index)


@pytest.mark.parametrize("config", ["config.default.yaml", "config.california.yaml", "config.tutorial.yaml"])
def test_candidate_unit_table_covers_the_extendable_thermal_carriers_of_the_shipped_configs(config):
    """Every extendable thermal carrier of a shipped config needs a reference unit, or its first period raises."""
    path = UNITS_CSV.parents[1] / "config" / config
    elec = yaml.safe_load(path.read_text()).get("electricity") or {}
    extendable = (elec.get("extendable_carriers") or {}).get("Generator") or []
    renewables = elec.get("renewable_carriers") or ["solar", "onwind", "offwind", "offwind_floating", "hydro"]
    thermal = aec.thermal_candidate_carriers(extendable, renewables)
    missing = sorted(set(thermal) - set(aec.load_candidate_units(UNITS_CSV).index))
    assert not missing, f"{config}: no candidate_units.csv row for {missing}"


def test_load_candidate_units_rejects_unknown_uc_carrier(tmp_path):
    path = tmp_path / "units.csv"
    path.write_text("carrier,uc_carrier,unit_size_mw,source\nCCGT,steam,400,x\n")
    with pytest.raises(ValueError, match="steam"):
        aec.load_candidate_units(path)


# --------------------------------------------------------------------------- dynamic fuel price


def test_implied_fuel_price_of_one_unit_and_candidate_series():
    n = toy_network()
    mc = pd.Series(np.linspace(30.0, 50.0, len(n.snapshots)), index=n.snapshots)
    n.generators_t.marginal_cost["U3"] = mc
    price = aec.implied_fuel_price(n, "OCGT", "c2")
    pd.testing.assert_series_equal(price, (mc - 0.8) / 10.5, check_names=False)
    # c1 has no OCGT unit: the price of all OCGT units (here only U3) applies
    pd.testing.assert_series_equal(aec.implied_fuel_price(n, "OCGT", "c1"), price, check_names=False)
    assert aec.implied_fuel_price(n, "nuclear", "c1") is None

    units = aec.load_candidate_units(UNITS_CSV)
    aec.attach_thermal_candidates(
        n,
        COSTS[2030],
        ["OCGT"],
        2030,
        units=units,
        unit_commitment=True,
        dynamic_fuel_price=True,
    )
    vom, hr = COSTS[2030].at["OCGT", "opex_variable_per_mwh"], COSTS[2030].at["OCGT", "heat_rate_mmbtu_per_mwh"]
    for name in ("c1 OCGT_2030", "c2 OCGT_2030"):
        pd.testing.assert_series_equal(
            n.generators_t.marginal_cost[name],
            vom + price * hr,
            check_names=False,
        )


def test_implied_fuel_price_prefers_the_units_on_the_candidate_bus():
    n = toy_network()
    n.add("Generator", "U4", bus="c1", carrier="OCGT", p_nom=300.0, efficiency=0.35, marginal_cost=50.0)
    n.generators.loc["U4", ["vom_cost", "heat_rate"]] = [0.5, 10.0]
    mc3 = pd.Series(np.linspace(30.0, 50.0, len(n.snapshots)), index=n.snapshots)
    mc4 = pd.Series(np.linspace(60.0, 80.0, len(n.snapshots)), index=n.snapshots)
    n.generators_t.marginal_cost["U3"] = mc3
    n.generators_t.marginal_cost["U4"] = mc4
    pd.testing.assert_series_equal(aec.implied_fuel_price(n, "OCGT", "c2"), (mc3 - 0.8) / 10.5, check_names=False)
    pd.testing.assert_series_equal(aec.implied_fuel_price(n, "OCGT", "c1"), (mc4 - 0.5) / 10.0, check_names=False)
    # a bus without OCGT units takes the capacity-weighted price of all of them
    n.add("Bus", "c3", v_nom=230.0, carrier="AC")
    both = ((mc3 - 0.8) / 10.5 * 100.0 + (mc4 - 0.5) / 10.0 * 300.0) / 400.0
    pd.testing.assert_series_equal(aec.implied_fuel_price(n, "OCGT", "c3"), both, check_names=False)


# --------------------------------------------------------------------------- invariants


def _valid():
    n, thermal = build(unit_commitment=False)
    return n, thermal


def test_invariant_a_vintage_name_raises():
    n, thermal = _valid()
    n.add("Generator", "U1 2030", bus="c1", carrier="CCGT", p_nom=0.0, p_nom_extendable=True, build_year=2030)
    with pytest.raises(ValueError, match=r"\(a\).*U1 2030"):
        aec.check_generator_invariants(n, thermal)


def test_invariant_a_duplicate_generic_rows_raise():
    n, thermal = _valid()
    n.add(
        "Generator",
        "c1 CCGT twin",
        bus="c1",
        carrier="CCGT",
        p_nom=0.0,
        p_nom_extendable=True,
        build_year=2030,
        marginal_cost=20.0,
        unit_size_mw=418.0,
        region_level=LEVEL_CLUSTER,
    )
    with pytest.raises(ValueError, match=r"\(a\) more than one generic"):
        aec.check_generator_invariants(n, thermal)


def test_invariant_a_ignores_a_zero_mw_eia_unit():
    n, thermal = _valid()
    n.add(
        "Generator",
        "CPlant_4_GT1",
        bus="c1",
        carrier="CCGT",
        p_nom=0.0,
        p_nom_extendable=True,
        build_year=2030,
        marginal_cost=25.0,
        region_level=LEVEL_SIMPL,
        resource_region="c1",
        cf_source="",
    )
    aec.check_generator_invariants(n, thermal)


def test_invariant_b_must_run_on_a_non_committable_candidate_raises():
    n, thermal = _valid()
    n.generators.loc["c2 OCGT_2040", "p_min_pu"] = 0.3
    with pytest.raises(ValueError, match=r"\(b\).*c2 OCGT_2040"):
        aec.check_generator_invariants(n, thermal)


def test_invariant_c_non_finite_marginal_cost_raises():
    n, thermal = _valid()
    n.generators.loc["U2 existing", "marginal_cost"] = np.nan
    with pytest.raises(ValueError, match=r"\(c\).*U2 existing"):
        aec.check_generator_invariants(n, thermal)


# --------------------------------------------------------------------------- ReEDS regional capital costs (#918)


def _overnight_costs(capital_charge_rate=None) -> dict:
    costs = {}
    for year, table in COSTS.items():
        table = table.copy()
        table["capex_overnight_per_kw"] = 1000.0
        table["cost_recovery_period_years"] = 30.0
        table["wacc_real"] = 0.05
        if capital_charge_rate is not None:
            table["capital_charge_rate"] = capital_charge_rate
        costs[year] = table
    return costs


def _attach(costs, bus_multipliers, n=None):
    n = toy_network() if n is None else n
    return n, aec.attach_generator_and_storage_options(
        n,
        costs,
        _elec_config(),
        retirement="economic",
        units=aec.load_candidate_units(UNITS_CSV),
        unit_commitment=False,
        min_years=MIN_YEARS,
        bus_multipliers=bus_multipliers,
    )


def test_candidates_and_storage_take_the_regional_multiplier_of_their_bus():
    costs = _overnight_costs()
    multipliers = pd.DataFrame(
        {"CCGT": {"c1": 1.2, "c2": 0.9}, "4hr_battery_storage": {"c1": 1.1, "c2": 1.0}},
    )
    n, _ = _attach(costs, multipliers)

    annuity = calculate_annuity(30.0, 0.05)
    for year in PERIODS:
        table = costs[year]
        for bus, m in (("c1", 1.2), ("c2", 0.9)):
            expected = table.at["CCGT", "annualized_capex_fom"] + annuity * (m - 1) * 1000.0 * 1e3
            assert n.generators.at[f"{bus} CCGT_{year}", "capital_cost"] == pytest.approx(expected)
        # a carrier the table does not map keeps the uniform cost
        for bus in BUSES:
            uniform = table.at["OCGT", "annualized_capex_fom"]
            assert n.generators.at[f"{bus} OCGT_{year}", "capital_cost"] == pytest.approx(uniform)
        battery = table.at["4hr_battery_storage", "annualized_capex_fom"]
        assert n.storage_units.at[f"c1 4hr_battery_storage_{year}", "capital_cost"] == pytest.approx(
            battery + annuity * 0.1 * 1e6,
        )
        assert n.storage_units.at[f"c2 4hr_battery_storage_{year}", "capital_cost"] == pytest.approx(battery)


def test_without_multipliers_candidates_keep_the_uniform_cost():
    costs = _overnight_costs()
    n, _ = _attach(costs, None)
    for year in PERIODS:
        for bus in BUSES:
            assert n.generators.at[f"{bus} CCGT_{year}", "capital_cost"] == pytest.approx(
                costs[year].at["CCGT", "annualized_capex_fom"],
            )


def test_non_finite_regional_capital_cost_raises():
    costs = _overnight_costs(capital_charge_rate=np.inf)
    with pytest.raises(ValueError, match="non-finite capital cost"):
        _attach(costs, pd.DataFrame({"CCGT": {"c1": 1.2, "c2": 0.9}}))


# --------------------------------------------------------------------------- retrofits of existing plants


def test_retrofits_keep_the_plant_region_and_are_not_generic_candidates():
    """
    Two CCGT plants on c1 retrofitted to CCHT beside the generic CCHT candidate of c1 (#879).

    The plants are kept per unit, so their names hold no carrier: the two
    retrofits of one plant (CCHT and CCGT-90CCS) must still get distinct names.
    """
    costs = {}
    for year, table in COSTS.items():
        table = table.copy()
        table.loc["CCHT"] = table.loc["CCGT"]
        table.loc["CCGT-90CCS"] = table.loc["CCGT"]
        table["retrofit_capex_per_kw"] = 300.0
        table["cost_recovery_period_years"] = 30.0
        table["wacc_real"] = 0.05
        costs[year] = table
    units = aec.load_candidate_units(UNITS_CSV)
    units.loc["CCHT"] = units.loc["CCGT"]
    n = toy_network()
    # existing thermal kept at cluster level, as with clustering.resolution existing: thermal: cluster
    n.generators.loc[["U1", "U2"], "region_level"] = LEVEL_CLUSTER

    thermal = aec.attach_generator_and_storage_options(
        n,
        costs,
        _elec_config(("CCHT",)),
        retirement="economic",
        units=units,
        unit_commitment=False,
        min_years=MIN_YEARS,
    )
    aec.attach_retrofits(
        n,
        costs,
        {"CCHT": {"enable": True, "lifetime": 30}, "CCGT-90CCS": {"enable": True, "lifetime": 30}},
    )
    fill_region_columns(n)

    retrofits = n.generators[n.generators.index.str.contains(" retrofit_")]
    assert set(retrofits.index) == {
        f"{u} {target} retrofit_{y}" for u in ("U1", "U2") for target in ("CCHT", "CCGT-90CCS") for y in PERIODS
    }
    assert retrofits.groupby("carrier").size().to_dict() == {"CCHT": 2 * len(PERIODS), "CCGT-90CCS": 2 * len(PERIODS)}
    assert (retrofits.region_level == LEVEL_CLUSTER).all()
    assert (retrofits.resource_region == "c1").all()
    assert f"c1 CCHT_{PERIODS[0]}" in n.generators.index
    # same (bus, carrier, build_year) as the generic candidate, but plant-level options
    aec.check_generator_invariants(n, thermal)
