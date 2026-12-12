"""Ramp limits across the myopic hand-over in ``solve_network``.

Solving one investment period of a multi-period network looks to pypsa like a
rolling-horizon window, so the ramp constraints of the period's first snapshot
start from the stored dispatch of the last snapshot of the previous period. A
unit whose capacity falls to zero between the periods then cannot ramp down and
the period is infeasible. ``_stash_prior_dispatch`` removes that history for the
solve and ``_restore_prior_dispatch`` puts the earlier periods' rows back.
"""

import os
import sys
from unittest.mock import MagicMock, patch

import pandas as pd
import pypsa
import pytest

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
import solve_network as sn_module

pytestmark = pytest.mark.fast

PERIODS = [2030, 2040]
LOAD = {2030: [80.0, 80.0, 80.0, 80.0], 2040: [20.0, 80.0, 80.0, 80.0]}


def _network(slow_ramp=0.1):
    """One bus, two periods of four hours, a retiring and a slow ramp-limited unit and a backup."""
    n = pypsa.Network()
    hours = pd.date_range("2030-01-01", periods=4, freq="h")
    n.snapshots = pd.MultiIndex.from_product([PERIODS, hours], names=["period", "timestep"])
    n.set_investment_periods(periods=PERIODS)
    n.add("Bus", "b")
    n.add("Carrier", ["gas", "coal", "backup"])
    n.add("Load", "load", bus="b", p_set=pd.Series(LOAD[2030] + LOAD[2040], index=n.snapshots))
    common = {"bus": "b", "p_nom": 100.0, "build_year": 2030, "lifetime": 100}
    n.add("Generator", "retiring", carrier="coal", marginal_cost=10.0, ramp_limit_up=0.1, ramp_limit_down=0.1, **common)
    n.add(
        "Generator",
        "slow",
        carrier="gas",
        marginal_cost=20.0,
        ramp_limit_up=slow_ramp,
        ramp_limit_down=slow_ramp,
        **common,
    )
    n.add(
        "Generator",
        "backup",
        bus="b",
        carrier="backup",
        p_nom=1000.0,
        marginal_cost=100.0,
        build_year=2030,
        lifetime=100,
    )
    return n


def _period(n, period):
    return n.snapshots[n.snapshots.get_level_values(0) == period]


def _solve(n, period):
    return n.optimize(snapshots=_period(n, period), multi_investment_periods=True, solver_name="highs")


def _solve_first_then_retire(n):
    status, _ = _solve(n, 2030)
    assert status == "ok"
    assert (n.generators_t.p.loc[2030, "retiring"] == 80.0).all()
    n.generators.loc["retiring", "p_nom"] = 0.0  # as a retirement between the periods would
    return n.generators_t.p.loc[2030].copy()


def test_stored_dispatch_makes_the_next_period_infeasible():
    # documents the defect: pypsa ramps the retired unit down from its last 2030 hour
    n = _network()
    _solve_first_then_retire(n)

    status, condition = _solve(n, 2040)

    assert status != "ok"
    assert "infeasible" in condition.lower()


def test_stash_lets_the_next_period_solve_and_keeps_the_first():
    n = _network()
    first = _solve_first_then_retire(n)

    stash = sn_module._stash_prior_dispatch(n)
    assert n.generators_t.p.empty
    try:
        status, condition = _solve(n, 2040)
    finally:
        sn_module._restore_prior_dispatch(n, stash, _period(n, 2040))

    assert (status, condition) == ("ok", "optimal")
    p = n.generators_t.p
    assert p.index.equals(n.snapshots)
    assert list(p.columns) == list(n.generators.index)
    assert (p.dtypes == "float64").all()
    pd.testing.assert_frame_equal(p.loc[2030], first)
    # 2040: the retired unit is off; the slow unit starts where it likes, then ramps 10 MW an hour
    assert p.loc[2040, "retiring"].tolist() == pytest.approx([0.0] * 4, abs=1e-6)
    assert p.loc[2040, "slow"].tolist() == pytest.approx([20.0, 30.0, 40.0, 50.0], abs=1e-6)
    assert p.loc[2040, "backup"].tolist() == pytest.approx([0.0, 50.0, 40.0, 30.0], abs=1e-6)


def test_ramp_limits_inside_the_period_still_bind():
    # without the slow unit's ramp limit it follows the load step at once
    n = _network(slow_ramp=float("nan"))
    _solve_first_then_retire(n)

    stash = sn_module._stash_prior_dispatch(n)
    try:
        _solve(n, 2040)
    finally:
        sn_module._restore_prior_dispatch(n, stash, _period(n, 2040))

    assert n.generators_t.p.loc[2040, "slow"].tolist() == pytest.approx([20.0, 80.0, 80.0, 80.0], abs=1e-6)


def test_restore_after_a_failed_solve_returns_the_stash():
    n = _network()
    first = _solve_first_then_retire(n)
    before = n.generators_t.p.copy()

    stash = sn_module._stash_prior_dispatch(n)
    # a solve that raises before pypsa writes a solution leaves the frame empty
    sn_module._restore_prior_dispatch(n, stash, _period(n, 2040))

    pd.testing.assert_frame_equal(n.generators_t.p, before)
    pd.testing.assert_frame_equal(n.generators_t.p.loc[2030], first)


def test_stash_covers_link_p0_and_skips_empty_frames():
    n = _network()
    n.add("Bus", "c")
    n.add("Link", "l", bus0="b", bus1="c", p_nom=10.0, ramp_limit_up=0.5)
    n.links_t.p0 = pd.DataFrame(1.0, index=n.snapshots, columns=pd.Index(["l"], name="name"))

    stash = sn_module._stash_prior_dispatch(n)

    assert set(stash) == {("Link", "p0")}  # generator dispatch is still unset
    assert n.links_t.p0.empty
    sn_module._restore_prior_dispatch(n, stash, _period(n, 2040))
    assert (n.links_t.p0["l"] == 1.0).all()


def test_myopic_solve_network_survives_a_retirement():
    n = _network()
    solving = {
        "solver": {"name": "highs", "options": None},
        "solver_options": {},
        "options": {"skip_iterations": True},
    }
    snakemake = MagicMock()
    snakemake.params.foresight = "myopic"
    freeze = sn_module.freeze_prior_periods
    first = {}

    def freeze_then_retire(n, period):
        freeze(n, period)
        first.setdefault("p", n.generators_t.p.loc[2030].copy())  # after the 2030 solve
        n.generators.loc["retiring", "p_nom"] = 0.0

    with (
        patch.object(sn_module, "snakemake", snakemake, create=True),
        patch.object(sn_module, "extra_functionality", lambda n, sns: None),
        patch.object(sn_module, "freeze_prior_periods", freeze_then_retire),
    ):
        sn_module.solve_network(n, {"electricity": {}}, solving, opts=[])

    p = n.generators_t.p
    pd.testing.assert_frame_equal(p.loc[2030], first["p"])
    assert p.loc[2040, "slow"].tolist() == pytest.approx([20.0, 30.0, 40.0, 50.0], abs=1e-6)
