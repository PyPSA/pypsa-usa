"""EGS vintages carry a land_region, so the land-use constraint covers them.

``attach_multihorizon_egs`` copies each EGS source row once per investment
period. Without a ``land_region`` on the copies, ``add_land_use_constraints``
drops them (pandas groupby drops NaN keys) and each vintage can build the full
potential again in every horizon. Each quality tier is its own land group.
"""

import os
import sys

import numpy as np
import pandas as pd
import pypsa
import pytest

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

import add_extra_components as aec
from _helpers import get_multiindex_snapshots
from opts.land import add_land_use_constraints

PERIODS = [2030, 2040, 2050]


def _egs_network(qualities: dict[int, float]) -> pypsa.Network:
    """1 bus, 3 periods x 2 h, EGS source rows ``"z1 EGS Q<q>"`` vintaged per period."""
    n = pypsa.Network()
    n.snapshots = get_multiindex_snapshots(
        sns_config={"start": "2030-01-01 00:00", "end": "2030-01-01 01:00", "inclusive": "both"},
        invest_periods=PERIODS,
    )
    n.set_investment_periods(periods=PERIODS)
    n.add("Bus", "z1", carrier="AC")
    n.add("Carrier", ["AC", "EGS", "backup"], co2_emissions=0)

    for q, p_nom_max in qualities.items():
        n.add(
            "Generator",
            f"z1 EGS Q{q}",
            bus="z1",
            carrier="EGS",
            p_nom_extendable=True,
            p_nom_max=p_nom_max,
            capital_cost=1.0,
            p_max_pu=pd.Series(0.9, index=n.snapshots),
            build_year=PERIODS[0],
            lifetime=25,
            land_region="z1",
        )

    costs = pd.DataFrame({"capex_per_kw": {"EGS": 5000.0}})
    costs_dict = dict.fromkeys(PERIODS, costs)
    sources = n.generators.query("carrier == 'EGS'")
    for year in PERIODS:
        aec.attach_multihorizon_egs(n, costs_dict[year], costs_dict, sources, year)
    n.remove("Generator", sources.index)
    return n


def _myopic_2040_shape(n: pypsa.Network) -> pypsa.Network:
    """The 2030 vintage frozen at 7 MW, as freeze_prior_periods leaves it before the 2040 solve."""
    n.generators.loc["z1 EGS Q1 2030", ["p_nom", "p_nom_extendable"]] = [7.0, False]
    n.generators.loc[["z1 EGS Q1 2040", "z1 EGS Q1 2050"], "p_nom_max"] = 10.0
    return n


def _snapshots(n: pypsa.Network, period: int) -> pd.MultiIndex:
    sns = n.snapshots[n.snapshots.get_level_values(0) == period]
    sns.name = "snapshot"
    return sns


def test_egs_land_region_appends_quality_tier():
    gens = pd.DataFrame(
        {"bus": ["z1", "z1", "z2", "z3"], "land_region": ["z1", "z1", np.nan, ""]},
        index=["z1 EGS Q1", "z1 EGS Q2", "z2 EGS Q1", "z3 EGS"],
    )
    region = aec.egs_land_region(gens)

    assert region.to_dict() == {
        "z1 EGS Q1": "z1 EGS Q1",
        "z1 EGS Q2": "z1 EGS Q2",
        "z2 EGS Q1": "z2 EGS Q1",  # no land_region: falls back to the bus
        "z3 EGS": "z3",  # no quality tier in the name: the base is kept
    }


def test_every_egs_vintage_has_a_land_region_per_quality():
    n = _egs_network({1: 10.0, 2: 20.0})
    egs = n.generators.query("carrier == 'EGS'")

    assert len(egs) == 6
    assert egs.land_region.notna().all()
    assert (egs.land_region != "").all()
    q1 = egs.filter(like="EGS Q1", axis=0).land_region
    q2 = egs.filter(like="EGS Q2", axis=0).land_region
    assert q1.nunique() == 1
    assert q2.nunique() == 1
    assert q1.iloc[0] != q2.iloc[0]


def test_frozen_egs_vintage_reduces_land_headroom():
    n = _myopic_2040_shape(_egs_network({1: 10.0}))
    group = n.generators.at["z1 EGS Q1 2040", "land_region"]

    n.optimize.create_model(snapshots=_snapshots(n, 2040), multi_investment_periods=True)
    add_land_use_constraints(n)

    assert "land_use_constraint" in n.model.constraints
    rhs = n.model.constraints["land_use_constraint"].rhs.to_pandas()
    assert rhs.loc[("EGS", group)] == pytest.approx(3.0)


def test_egs_vintages_build_at_most_the_remaining_potential():
    n = _myopic_2040_shape(_egs_network({1: 10.0}))
    # cheap EGS against an expensive backup, demand well above the potential
    n.add("Load", "load", bus="z1", p_set=20.0)
    n.add("Generator", "backup", bus="z1", carrier="backup", p_nom=100.0, marginal_cost=1000.0)

    status, _ = n.optimize(
        snapshots=_snapshots(n, 2040),
        multi_investment_periods=True,
        solver_name="highs",
        extra_functionality=lambda network, snapshots: add_land_use_constraints(network),
    )

    assert status == "ok"
    built = n.generators.loc[["z1 EGS Q1 2040", "z1 EGS Q1 2050"], "p_nom_opt"].sum()
    assert built <= 3.0 + 1e-6


def _egs_source_network(qualities: dict[int, float], periods: list[int]) -> pypsa.Network:
    """1 bus, EGS rows ``"z1 EGS Q<q>"`` sharing ``land_region="z1"`` as add_electricity writes them."""
    n = pypsa.Network()
    n.snapshots = get_multiindex_snapshots(
        sns_config={"start": "2030-01-01 00:00", "end": "2030-01-01 01:00", "inclusive": "both"},
        invest_periods=periods,
    )
    n.set_investment_periods(periods=periods)
    n.add("Bus", "z1", carrier="AC")
    n.add("Carrier", ["AC", "EGS", "backup"], co2_emissions=0)
    for q, p_nom_max in qualities.items():
        n.add(
            "Generator",
            f"z1 EGS Q{q}",
            bus="z1",
            carrier="EGS",
            p_nom_extendable=True,
            p_nom_max=p_nom_max,
            capital_cost=1.0,
            p_max_pu=pd.Series(0.9, index=n.snapshots),
            build_year=2030,
            lifetime=25,
            land_region="z1",
        )
    return n


def test_egs_tiers_are_separate_land_groups_with_one_period():
    """With one period the source rows are kept: each tier is still its own land group."""
    n = _egs_source_network({1: 10.0, 2: 20.0}, [2030])

    sources = aec.egs_source_generators(n)

    assert sources.land_region.to_dict() == {"z1 EGS Q1": "z1 EGS Q1", "z1 EGS Q2": "z1 EGS Q2"}
    assert n.generators.loc[sources.index, "land_region"].to_dict() == sources.land_region.to_dict()

    n.optimize.create_model(multi_investment_periods=True)
    add_land_use_constraints(n)
    rhs = n.model.constraints["land_use_constraint"].rhs.to_pandas()
    assert rhs.to_dict() == {("EGS", "z1 EGS Q1"): 10.0, ("EGS", "z1 EGS Q2"): 20.0}


def test_egs_tiers_build_their_own_potential_with_one_period():
    """Both tiers can be built to their own potential, 30 MW in all, not 20 MW together."""
    n = _egs_source_network({1: 10.0, 2: 20.0}, [2030])
    aec.egs_source_generators(n)
    n.add("Load", "load", bus="z1", p_set=50.0)
    n.add("Generator", "backup", bus="z1", carrier="backup", p_nom=100.0, marginal_cost=1000.0, land_region="")

    status, _ = n.optimize(
        multi_investment_periods=True,
        solver_name="highs",
        extra_functionality=lambda network, snapshots: add_land_use_constraints(network),
    )

    assert status == "ok"
    built = n.generators.p_nom_opt
    assert built["z1 EGS Q1"] == pytest.approx(10.0, abs=1e-4)
    assert built["z1 EGS Q2"] == pytest.approx(20.0, abs=1e-4)


def test_egs_grouping_is_the_same_with_one_period_and_several():
    """The vintages of several periods carry the land region the source rows get with one period."""
    single = _egs_source_network({1: 10.0, 2: 20.0}, [2030])
    single_regions = aec.egs_source_generators(single).land_region

    n = _egs_source_network({1: 10.0, 2: 20.0}, PERIODS)
    sources = aec.egs_source_generators(n)
    costs = pd.DataFrame({"capex_per_kw": {"EGS": 5000.0}})
    costs_dict = dict.fromkeys(PERIODS, costs)
    for year in PERIODS:
        aec.attach_multihorizon_egs(n, costs_dict[year], costs_dict, sources, year)
    n.remove("Generator", sources.index)

    vintages = n.generators.query("carrier == 'EGS'")
    assert len(vintages) == 2 * len(PERIODS)
    tier = vintages.index.str.extract(r"(EGS Q\d)", expand=False)
    for source, region in single_regions.items():
        same_tier = vintages.land_region[tier == source.removeprefix("z1 ")]
        assert set(same_tier) == {region}


def test_egs_land_region_keeps_a_tier_already_set():
    """Applied to rows that already carry their tier (the source rows, then their copies), nothing changes."""
    gens = pd.DataFrame(
        {"bus": ["z1", "z1"], "land_region": ["z1 EGS Q1", "z1 EGS Q2"]},
        index=["z1 EGS Q1", "z1 EGS Q2 2040"],
    )
    assert aec.egs_land_region(gens).to_dict() == {"z1 EGS Q1": "z1 EGS Q1", "z1 EGS Q2 2040": "z1 EGS Q2"}
