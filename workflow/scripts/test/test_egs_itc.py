"""The EGS investment tax credit (``costs: itc_modifier: EGS``) on the annualized supply-curve capex.

EGS is priced from its supply curve, not the cost table. ``attach_egs`` keeps the
annualized capex and the fixed O&M of each site in two generator columns and takes
the ITC of the first build year off the capex; ``attach_multihorizon_egs`` prices
every later vintage from the same columns with the ITC of its own build year. Fixed
O&M gets no credit. Without a credit the capital costs are those of before, bit for bit.
"""

import os
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pypsa
import pytest
import xarray as xr

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

import add_extra_components as aec
from _helpers import calculate_annuity, get_multiindex_snapshots, load_costs
from add_electricity import attach_egs
from cluster_network import clustering_for_n_clusters
from constants import EGS_ANNUALIZED_CAPEX_COL, EGS_FOM_COL
from tax_credits import supply_curve_capital_cost

pytestmark = pytest.mark.fast

ANNUITY = calculate_annuity(25, 0.07)
CAPEX = {"base": [5000.0, 6000.0], "advanced": [4000.0, 4500.0]}  # USD/kW of sites b1, b2
FOM = np.array([100.0, 120.0])  # USD/kW-yr of sites b1, b2: each site keeps its own
PERIODS = [2030, 2040, 2050]


def _write_egs_inputs(tmp_path):
    """Minimal specs and profile files in the layout ``aggregate_egs`` produces: two sites, quality 1."""
    subs = ["b1", "b2"]
    years = [2030.0, 2040.0]
    dates = pd.DatetimeIndex([d for y in years for d in pd.date_range(f"{int(y)}-01-01", periods=6, freq="h")])
    data = np.full((len(subs), 1, len(years), len(dates)), np.nan)
    for j, year in enumerate(years):
        positions = dates.get_indexer(pd.date_range(f"{int(year)}-01-01", periods=6, freq="h"))
        data[:, 0, j, positions] = 0.9
    profile = xr.Dataset(
        {"capacity_factor": (("sub_id", "Quality", "year", "Date"), data)},
        coords={"sub_id": subs, "Quality": [1], "year": np.array(years), "Date": dates},
    )
    specs = xr.Dataset(
        {
            "avail_capacity_mw": (("sub_id", "Quality"), [[100.0], [200.0]]),
            "capex_usd_kw": (("sub_id", "Quality"), [[c] for c in CAPEX["base"]]),
            "advanced_capex_usd_kw": (("sub_id", "Quality"), [[c] for c in CAPEX["advanced"]]),
            "fixed_om": (("sub_id", "Quality"), [[f] for f in FOM]),
        },
        coords={"sub_id": subs, "Quality": [1]},
    )
    profile.to_netcdf(tmp_path / "profile_EGS.nc")
    specs.to_netcdf(tmp_path / "specs_EGS.nc")
    return SimpleNamespace(specs_egs=str(tmp_path / "specs_EGS.nc"), profile_egs=str(tmp_path / "profile_EGS.nc"))


def _attach(tmp_path, costs, drilling_cost="advanced") -> pd.DataFrame:
    periods = [2030, 2040]
    n = pypsa.Network()
    n.snapshots = get_multiindex_snapshots(
        sns_config={"start": "2030-01-01 00:00", "end": "2030-01-01 05:00", "inclusive": "both"},
        invest_periods=periods,
    )
    n.set_investment_periods(periods=periods)
    n.add("Bus", ["b1", "b2"], x=[0.0, 1.0], y=[0.0, 1.0])
    attach_egs(n, costs, _write_egs_inputs(tmp_path), ["EGS"], {"Generator": ["EGS"]}, {"drilling_cost": drilling_cost})
    return n.generators.loc[["b1 EGS Q1", "b2 EGS Q1"]]


def _itc_table(itc: float) -> pd.DataFrame:
    return pd.DataFrame({"capex_per_kw": {"EGS": 5000.0}, "itc_effective": {"EGS": itc}})


@pytest.mark.parametrize("drilling_cost", ["advanced", "base"])
def test_attach_egs_takes_the_itc_off_the_annualized_capex(tmp_path, drilling_cost):
    gens = _attach(tmp_path, _itc_table(0.3), drilling_cost)
    capex = np.array(CAPEX[drilling_cost])

    np.testing.assert_allclose(gens[EGS_ANNUALIZED_CAPEX_COL].to_numpy(), capex * ANNUITY, rtol=1e-12)
    np.testing.assert_allclose(gens[EGS_FOM_COL].to_numpy(), FOM, rtol=1e-12)
    np.testing.assert_allclose(gens["capital_cost"].to_numpy(), 1e3 * (0.7 * capex * ANNUITY + FOM), rtol=1e-12)


def test_attach_egs_without_itc_is_unchanged(tmp_path):
    old = 1000 * (np.array(CAPEX["advanced"]) * ANNUITY + FOM)  # the expression before the ITC
    for costs in (None, _itc_table(0.0)):
        assert np.array_equal(_attach(tmp_path, costs)["capital_cost"].to_numpy(), old)


def _vintage_network(columns: bool = True, capital_cost: float = 1e3 * (400.0 * 0.7 + 50.0)) -> pypsa.Network:
    """1 bus, 3 periods: one EGS source row as add_electricity leaves it, A = 400, F = 50 USD/kW-yr.

    ``capital_cost`` defaults to what ``attach_egs`` gives it with the 2030 ITC of 0.3.
    """
    n = pypsa.Network()
    n.snapshots = get_multiindex_snapshots(
        sns_config={"start": "2030-01-01 00:00", "end": "2030-01-01 01:00", "inclusive": "both"},
        invest_periods=PERIODS,
    )
    n.set_investment_periods(periods=PERIODS)
    n.add("Bus", "z1", carrier="AC")
    n.add("Carrier", ["AC", "EGS"], co2_emissions=0)
    n.add(
        "Generator",
        "z1 EGS Q1",
        bus="z1",
        carrier="EGS",
        p_nom_extendable=True,
        p_nom_max=10.0,
        capital_cost=capital_cost,
        p_max_pu=pd.Series(0.9, index=n.snapshots),
        build_year=PERIODS[0],
        lifetime=25,
        land_region="z1",
    )
    if columns:
        n.generators.loc["z1 EGS Q1", EGS_ANNUALIZED_CAPEX_COL] = 400.0
        n.generators.loc["z1 EGS Q1", EGS_FOM_COL] = 50.0
    return n


def _cost_tables(tmp_path, itc_modifier) -> dict[int, pd.DataFrame]:
    """``costs_{year}.csv`` with the EGS capex of each year, loaded the way add_extra_components loads them."""
    costs_dict = {}
    for year, capex in zip(PERIODS, [5000.0, 4000.0, 3000.0]):
        path = tmp_path / f"costs_{year}.csv"
        pd.DataFrame(
            [("EGS", "capex_per_kw", capex), ("EGS", "opex_fixed_per_kw", 50.0)],
            columns=["pypsa-name", "parameter", "value"],
        ).to_csv(path, index=False)
        costs_dict[year] = load_costs(str(path), {"itc_modifier": itc_modifier}, year=year)
    return costs_dict


def _vintage_costs(n: pypsa.Network, costs_dict: dict[int, pd.DataFrame]) -> pd.Series:
    sources = n.generators.query("carrier == 'EGS'")
    for year in PERIODS:
        aec.attach_multihorizon_egs(n, costs_dict[year], costs_dict, sources, year)
    return n.generators.capital_cost.loc[[f"z1 EGS Q1 {year}" for year in PERIODS]]


def test_egs_vintages_take_their_own_year_itc(tmp_path):
    costs_dict = _cost_tables(tmp_path, {"EGS": {2030: 0.3, 2040: 0.1}})
    capital_cost = _vintage_costs(_vintage_network(), costs_dict)

    expected = [1e3 * (400 * 0.7 + 50), 0.8 * 1e3 * (400 * 0.9 + 50), 0.6 * 1e3 * (400 + 50)]
    np.testing.assert_allclose(capital_cost.to_numpy(), expected, rtol=1e-12)


def test_zero_itc_vintages_are_bit_identical(tmp_path):
    for itc_modifier in (None, {"EGS": 0.0}):
        n = _vintage_network(capital_cost=1000 * (400.0 + 50.0))
        costs_dict = _cost_tables(tmp_path, itc_modifier)
        learning_ratios = [1.0, 4000.0 / 5000.0, 3000.0 / 5000.0]
        old = np.array([lr * (1000 * (400.0 + 50.0)) for lr in learning_ratios])  # the code before the ITC
        assert np.array_equal(_vintage_costs(n, costs_dict).to_numpy(), old)


def test_vintages_without_the_columns(tmp_path):
    n = _vintage_network(columns=False, capital_cost=450_000.0)
    capital_cost = _vintage_costs(n, _cost_tables(tmp_path, None))
    np.testing.assert_allclose(capital_cost.to_numpy(), [450_000.0, 0.8 * 450_000.0, 0.6 * 450_000.0], rtol=1e-12)

    n = _vintage_network(columns=False, capital_cost=450_000.0)
    with pytest.raises(ValueError, match="add_electricity"):
        _vintage_costs(n, _cost_tables(tmp_path, {"EGS": 0.3}))


def test_single_period_network_without_the_columns_fails_with_an_itc(tmp_path):
    """One investment period adds no vintage, but a stale build must not pass with a credit set."""
    for columns, lost in [(False, False), (True, True)]:
        n = _vintage_network(columns=columns, capital_cost=450_000.0)
        n.snapshots = n.snapshots[n.snapshots.get_level_values(0) == PERIODS[0]]
        assert list(n.investment_periods) == PERIODS[:1]
        if lost:
            n.generators.loc["z1 EGS Q1", EGS_ANNUALIZED_CAPEX_COL] = 0.0  # as a merge with a NaN member leaves it
        sources = n.generators.query("carrier == 'EGS'")
        year = PERIODS[0]
        with pytest.raises(ValueError, match="add_electricity"):
            aec.attach_multihorizon_egs(n, _cost_tables(tmp_path, {"EGS": 0.3})[year], {}, sources, year)
        aec.attach_multihorizon_egs(n, _cost_tables(tmp_path, None)[year], {}, sources, year)
        assert list(n.generators.index) == ["z1 EGS Q1"]


def test_egs_columns_survive_clustering(base_network):
    """Merged EGS generators keep the capacity-weighted columns their ``capital_cost`` is rebuilt from."""
    from pypsa.clustering.spatial import get_clustering_from_busmap

    n = base_network
    annualized = pd.Series([400.0, 600.0], index=["z2 EGS", "z3 EGS"])
    fom = pd.Series([50.0, 80.0], index=annualized.index)
    n.add("Carrier", "EGS", co2_emissions=0)
    n.add(
        "Generator",
        annualized.index,
        bus=["z2", "z3"],
        carrier="EGS",
        p_nom=[100.0, 300.0],
        p_nom_extendable=True,
        capital_cost=supply_curve_capital_cost(annualized, fom, 0.0).to_numpy(),
        **{EGS_ANNUALIZED_CAPEX_COL: annualized.to_numpy(), EGS_FOM_COL: fom.to_numpy()},
    )
    busmap = pd.Series({"z1": "z1", "z2": "X", "z3": "X"})

    with pytest.raises(ValueError, match="egs_"):
        get_clustering_from_busmap(n, busmap, aggregate_generators_weighted=True, aggregate_generators_carriers=["EGS"])

    merged = clustering_for_n_clusters(n, 2, custom_busmap=busmap, aggregate_carriers=["EGS"]).n.generators
    merged = merged[merged.carrier == "EGS"].iloc[0]
    weights = np.array([0.25, 0.75])
    assert merged[EGS_ANNUALIZED_CAPEX_COL] == pytest.approx(weights @ annualized.to_numpy(), rel=1e-12)
    assert merged[EGS_FOM_COL] == pytest.approx(weights @ fom.to_numpy(), rel=1e-12)
    rebuilt = supply_curve_capital_cost(merged[EGS_ANNUALIZED_CAPEX_COL], merged[EGS_FOM_COL], 0.0)
    assert rebuilt == pytest.approx(merged["capital_cost"], rel=1e-12)
