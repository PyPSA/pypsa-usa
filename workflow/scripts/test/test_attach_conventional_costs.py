"""Marginal-cost fallback and reporting columns of the existing fleet (D7, HF-37 items 2-3).

Two CCGT plants on one bus, plus remote firm contracts; toy cost table.
"""

import os
import sys

import numpy as np
import pandas as pd
import pypsa
import pytest

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from add_electricity import REMOTE_PREFIX, _remote_unit_attributes, attach_conventional_generators, attach_remote_units

pytestmark = pytest.mark.fast

COSTS = pd.DataFrame(
    {
        "annualized_capex_fom": {"CCGT": 1.3e5, "OCGT": 1.1e5, "hydro": 0.0},
        "lifetime": {"CCGT": 55.0, "OCGT": 53.0, "hydro": 0.0},
        "efficiency": {"CCGT": 0.55, "OCGT": 0.35, "hydro": 1.0},
        "marginal_cost": {"CCGT": 20.0, "OCGT": 40.0, "hydro": np.nan},
        "opex_variable_per_mwh": {"CCGT": 1.5, "OCGT": 0.7, "hydro": 0.0},
        "heat_rate_mmbtu_per_mwh": {"CCGT": 6.0, "OCGT": 9.9, "hydro": 0.0},
        "fuel_cost": {"CCGT": 99.0, "OCGT": 99.0, "hydro": 0.0},
    },
)


def network() -> pypsa.Network:
    n = pypsa.Network()
    stamps = pd.date_range("2030-01-01", periods=4, freq="h")
    n.set_snapshots(pd.MultiIndex.from_arrays([stamps.year, stamps], names=["period", "timestep"]))
    n.set_investment_periods(periods=[2030])
    n.add("Bus", "b1", v_nom=230.0, carrier="AC")
    return n


def plants() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "carrier": ["CCGT", "CCGT", "OCGT"],
            "bus_assignment": ["b1", "b1", "b1"],
            "p_nom": [300.0, 200.0, 50.0],
            "efficiency": [0.5, 0.5, 0.33],
            "vom": [np.nan, 2.0, 1.0],
            "marginal_cost": [np.nan, 25.0, 40.0],
            "fuel_cost": [3.0, 3.3, 3.0],
            "heat_rate": [7.0, 7.1, 10.0],
            "ramp_limit_up": [1.0, 1.0, 1.0],
            "ramp_limit_down": [1.0, 1.0, 1.0],
            "build_year": [2001, 2005, 2010],
            "technology_description": ["Natural Gas Fired Combined Cycle"] * 2
            + ["Natural Gas Fired Combustion Turbine"],
            "balancing_authority_code": ["CISO"] * 3,
            "start_up_cost": [np.nan] * 3,
            "min_down_time": [np.nan] * 3,
            "min_up_time": [np.nan] * 3,
        },
        index=["P1", "P2", "P3"],
    )


def attach(df: pd.DataFrame, n: pypsa.Network | None = None) -> pypsa.Network:
    n = n or network()
    attach_conventional_generators(
        n,
        COSTS,
        df,
        conventional_carriers=["CCGT"],
        extendable_carriers={"Generator": ["CCGT", "OCGT"]},
        renewable_carriers=["solar"],
        unit_commitment=False,
    )
    return n


def test_nan_plant_vom_takes_the_cost_table_vom_in_marginal_cost():
    gens = attach(plants()).generators
    assert gens.at["CP1", "marginal_cost"] == pytest.approx(1.5 + 3.0 * 7.0)
    assert gens.at["CP1", "vom_cost"] == pytest.approx(1.5)
    assert gens.at["CP2", "marginal_cost"] == pytest.approx(25.0)  # the plant's own value is kept


def test_reporting_columns_are_the_plants_values():
    gens = attach(plants()).generators
    assert gens.at["CP2", "vom_cost"] == pytest.approx(2.0)
    assert gens.loc[["CP1", "CP2"], "heat_rate"].tolist() == pytest.approx([7.0, 7.1])  # not the table's 6.0
    assert gens.loc[["CP1", "CP2"], "fuel_cost"].tolist() == pytest.approx([3.0, 3.3])  # not the table's 99


def test_extendable_only_carrier_gets_no_per_plant_rows():
    gens = attach(plants()).generators
    assert "CP3" not in gens.index
    assert (gens.loc[["CP1", "CP2"], "p_nom"] == [300.0, 200.0]).all()
    assert (gens.loc[["CP1", "CP2"], "p_nom_min"] == [300.0, 200.0]).all()


def test_nan_heat_rate_without_marginal_cost_raises():
    df = plants()
    df.loc["P1", "heat_rate"] = np.nan
    with pytest.raises(ValueError, match="CP1"):
        attach(df)


# --------------------------------------------------------------------------- remote firm units


def _remote(carrier: str, marginal_cost: float, **extra) -> pd.DataFrame:
    row = {
        "carrier": carrier,
        "bus": "b1",
        "p_nom": 100.0,
        "build_year": 1990,
        "ramp_limit_up": 1.0,
        "ramp_limit_down": 1.0,
        "efficiency": 0.5,
        "marginal_cost": marginal_cost,
        "fuel_cost": 3.0,
        "heat_rate": 7.0,
        "summer_derate": 1.0,
        "winter_derate": 1.0,
        **extra,
    }
    return pd.DataFrame([row], index=[REMOTE_PREFIX + f"TEST_{carrier}"])


def test_remote_thermal_unit_with_nan_marginal_cost_raises():
    with pytest.raises(ValueError, match="TEST_CCGT"):
        attach_remote_units(network(), _remote("CCGT", np.nan), COSTS, ["CCGT"], False)


def test_remote_hydro_with_nan_marginal_cost_keeps_zero():
    n = network()
    attach_remote_units(n, _remote("hydro", np.nan), COSTS, ["CCGT"], False)
    assert n.generators.at[REMOTE_PREFIX + "TEST_hydro", "marginal_cost"] == 0.0


def test_remote_vom_cost_comes_from_the_constituents():
    n = network()
    attach_remote_units(n, _remote("CCGT", 25.0, vom=2.4), COSTS, ["CCGT"], False)
    assert n.generators.at[REMOTE_PREFIX + "TEST_CCGT", "vom_cost"] == pytest.approx(2.4)
    n = network()
    attach_remote_units(n, _remote("CCGT", 25.0), COSTS, ["CCGT"], False)  # old bundle: no vom column
    assert n.generators.at[REMOTE_PREFIX + "TEST_CCGT", "vom_cost"] == pytest.approx(1.5)


def test_remote_unit_attributes_weight_vom_and_leave_marginal_cost_nan_without_a_source():
    constituents = pd.DataFrame(
        {
            "p_nom": [100.0, 300.0],
            "vom": [1.0, 3.0],
            "marginal_cost": [np.nan, np.nan],
            "minimum_load_mw": [0.0, 0.0],
            "energy_storage_capacity_mwh": [np.nan, np.nan],
            "build_year": [2000, 2010],
        },
    )
    costs = COSTS.drop(columns="marginal_cost")
    attrs = _remote_unit_attributes(constituents, 400.0, "CCGT", costs)
    assert attrs["vom"] == pytest.approx(2.5)
    assert np.isnan(attrs["marginal_cost"])
