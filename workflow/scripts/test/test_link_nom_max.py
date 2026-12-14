"""The cap on the capacity of an AC interface summed over its vintages (opts/link_nom_max.py).

Each direction of an interface is a group of links, one per vintage. With a finite
``p_nom_max`` the group may hold at most that much capacity in total, also after a
myopic hand-over has fixed the earlier vintages.
"""

import os
import sys

import pandas as pd
import pypsa
import pytest

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from _helpers import get_multiindex_snapshots
from opts.bidirectional_link import add_bidirectional_link_constraints
from opts.link_nom_max import add_interface_nom_max_constraints
from solve_network import freeze_prior_periods

pytestmark = pytest.mark.fast

PERIODS = [2030, 2040, 2050]
CAP = 1300.0
EXISTING = 300.0


def _interface_network(periods=PERIODS, cap=CAP):
    """Zone a feeds zone b through the capped interface a||b and the uncapped a||c, c||b.

    Power at a is cheap, at b dear, so every interface is worth expanding; a||c and
    c||b cost more than a||b. Each interface has a base pair and a pair per later period,
    extendable as prepare_network leaves them under ``lvopt``.
    """
    n = pypsa.Network()
    n.snapshots = get_multiindex_snapshots(
        sns_config={"start": "2030-01-01 00:00", "end": "2030-01-01 01:00", "inclusive": "both"},
        invest_periods=periods,
    )
    n.set_investment_periods(periods=periods)
    n.add("Bus", ["a", "b", "c"], carrier="AC")
    n.add("Carrier", ["AC", "cheap", "dear"])
    n.add("Generator", "cheap", bus="a", carrier="cheap", p_nom=10000.0, marginal_cost=1.0, build_year=periods[0])
    n.add("Generator", "dear", bus="b", carrier="dear", p_nom=10000.0, marginal_cost=1000.0, build_year=periods[0])
    n.add("Load", "load", bus="b", p_set=2000.0)

    for name, bus0, bus1, p_nom_max, capital_cost in [
        ("a||b", "a", "b", cap, 1.0),
        ("a||c", "a", "c", float("inf"), 5.0),
        ("c||b", "c", "b", float("inf"), 5.0),
    ]:
        for suffix, buses in [("_fwd", (bus0, bus1)), ("_rev", (bus1, bus0))]:
            for i, period in enumerate(periods):
                p_nom = EXISTING if i == 0 else 0.0
                n.add(
                    "Link",
                    f"{name}{suffix}" + ("" if i == 0 else f"_{period}"),
                    bus0=buses[0],
                    bus1=buses[1],
                    p_nom=p_nom,
                    p_nom_min=p_nom,
                    p_nom_max=p_nom_max,
                    p_nom_extendable=True,
                    capital_cost=capital_cost,
                    carrier="AC",
                    build_year=period,
                    lifetime=60,
                )
    n.config = {"electricity": {"retirement": "technical", "renewable_carriers": []}}
    return n


def _snapshots(n, period):
    return n.snapshots[n.snapshots.get_level_values(0) == period]


def _extra(n, snapshots):
    add_bidirectional_link_constraints(n)
    add_interface_nom_max_constraints(n)


def _capacity(n, interface, column="p_nom_opt"):
    return n.links.loc[n.links.index.str.startswith(interface), column].sum()


def _cap_constraints(n):
    return sorted(c for c in n.model.constraints if c.startswith("interface_nom_max_"))


# Model structure


def test_only_capped_groups_get_a_constraint_per_period():
    n = _interface_network()
    n.optimize.create_model(multi_investment_periods=True)

    add_interface_nom_max_constraints(n)

    assert _cap_constraints(n) == [
        f"interface_nom_max_{b0}_{b1}_{p}" for b0, b1 in [("a", "b"), ("b", "a")] for p in PERIODS
    ]


def test_constraint_sums_the_vintages_active_in_the_period():
    n = _interface_network()
    n.optimize.create_model(multi_investment_periods=True)
    add_interface_nom_max_constraints(n)

    labels = n.model.variables["Link-p_nom"].labels.to_series()
    for period, members in [
        (2030, ["a||b_fwd"]),
        (2040, ["a||b_fwd", "a||b_fwd_2040"]),
        (2050, ["a||b_fwd", "a||b_fwd_2040", "a||b_fwd_2050"]),
    ]:
        con = n.model.constraints[f"interface_nom_max_a_b_{period}"]
        coeffs = dict(zip(con.vars.values.ravel(), con.coeffs.values.ravel()))
        assert coeffs == {labels[m]: 1.0 for m in members}
        assert float(con.rhs) == CAP


def test_network_without_periods_gets_one_constraint_per_group():
    n = pypsa.Network()
    n.set_snapshots(pd.RangeIndex(2))
    n.add("Bus", ["a", "b"], carrier="AC")
    n.add("Carrier", "AC")
    common = {
        "bus0": "a",
        "bus1": "b",
        "p_nom_max": CAP,
        "p_nom_extendable": True,
        "capital_cost": 1.0,
        "carrier": "AC",
    }
    n.add("Link", "a||b_fwd", p_nom=300, p_nom_min=300, **common)
    n.add("Link", "a||b_fwd_2040", **common)
    n.optimize.create_model()

    add_interface_nom_max_constraints(n)

    assert _cap_constraints(n) == ["interface_nom_max_a_b"]
    assert float(n.model.constraints["interface_nom_max_a_b"].rhs) == CAP


def test_dc_links_with_a_finite_p_nom_max_get_no_constraint():
    """prepare_network gives every DC link a finite p_nom_max; the cap is for AC interfaces only."""
    n = _interface_network(cap=float("inf"))
    n.add("Carrier", "DC")
    for i, period in enumerate(PERIODS):
        n.add(
            "Link",
            "dc" + ("" if i == 0 else f"_{period}"),
            bus0="a",
            bus1="b",
            p_nom=100.0,
            p_nom_max=500.0,
            p_nom_extendable=True,
            carrier="DC",
            build_year=period,
            lifetime=60,
        )
    n.optimize.create_model(multi_investment_periods=True)

    add_interface_nom_max_constraints(n)

    assert _cap_constraints(n) == []


def test_group_with_an_uncapped_row_gets_no_constraint():
    n = _interface_network()
    n.links.loc["a||b_fwd_2040", "p_nom_max"] = float("inf")
    n.optimize.create_model(multi_investment_periods=True)

    add_interface_nom_max_constraints(n)

    assert _cap_constraints(n) == [f"interface_nom_max_b_a_{p}" for p in PERIODS]


def test_uncapped_network_is_left_alone():
    n = _interface_network(cap=float("inf"))
    n.optimize.create_model(multi_investment_periods=True)
    before = set(n.model.constraints)

    add_interface_nom_max_constraints(n)

    assert set(n.model.constraints) == before


def test_fixed_capacity_beyond_the_cap_leaves_the_floor():
    """A hand-over 5e-4 MW above the cap (solver noise) must not give a negative bound."""
    n = _interface_network()
    for c in ("Generator", "Link"):
        n.components[c].static["p_nom_opt"] = n.components[c].static.p_nom
    n.links.loc[["a||b_fwd", "a||b_rev"], "p_nom_opt"] = CAP + 5e-4
    freeze_prior_periods(n, 2030)
    n.optimize.create_model(snapshots=_snapshots(n, 2040), multi_investment_periods=True)

    add_interface_nom_max_constraints(n)

    assert _cap_constraints(n) == ["interface_nom_max_a_b_2040", "interface_nom_max_b_a_2040"]
    assert float(n.model.constraints["interface_nom_max_a_b_2040"].rhs) == 0.0


# Solves


def test_perfect_foresight_builds_up_to_the_cap():
    """The 2030 row fills the cap; the growth of 2040 must take the dearer route, not a 2040 vintage."""
    n = _interface_network()
    n.loads_t.p_set = pd.DataFrame({"load": 2600.0}, index=n.snapshots)
    n.loads_t.p_set.loc[_snapshots(n, 2030), "load"] = 1600.0

    status, _ = n.optimize(multi_investment_periods=True, solver_name="highs", extra_functionality=_extra)

    assert status == "ok"
    assert _capacity(n, "a||b_fwd") == pytest.approx(CAP, abs=1e-3)
    assert _capacity(n, "a||b_rev") == pytest.approx(CAP, abs=1e-3)
    # the rest of the load comes over the uncapped route, which is not held back
    assert _capacity(n, "a||c_fwd") == pytest.approx(2600.0 - CAP, abs=1e-3)


def test_myopic_vintages_stop_at_the_cap_after_the_freeze():
    """Each period may build only what earlier periods left of the cap."""
    n = _interface_network()
    # a tight start: 2030 needs 800 MW over a||b, 2040 and 2050 want 2000 MW
    n.loads_t.p_set = pd.DataFrame({"load": 2000.0}, index=n.snapshots)
    n.loads_t.p_set.loc[_snapshots(n, 2030), "load"] = 800.0
    n.remove("Link", n.links.index[n.links.index.str.startswith(("a||c", "c||b"))])

    built = {}
    for period in PERIODS:
        status, _ = n.optimize(
            snapshots=_snapshots(n, period),
            multi_investment_periods=True,
            solver_name="highs",
            extra_functionality=_extra,
        )
        assert status == "ok"
        built[period] = n.links.p_nom_opt.copy()
        freeze_prior_periods(n, period)

    assert built[2030]["a||b_fwd"] == pytest.approx(800.0, abs=1e-3)
    assert built[2040]["a||b_fwd_2040"] == pytest.approx(CAP - 800.0, abs=1e-3)
    assert built[2050]["a||b_fwd_2050"] == pytest.approx(0.0, abs=1e-3)
    assert _capacity(n, "a||b_fwd", "p_nom") == pytest.approx(CAP, abs=1e-3)
    assert _capacity(n, "a||b_rev", "p_nom") == pytest.approx(CAP, abs=1e-3)
