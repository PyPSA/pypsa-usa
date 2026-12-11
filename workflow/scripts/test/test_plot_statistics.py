"""Helpers of plot_statistics."""

import os
import sys

import pandas as pd
import pytest

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from plot_statistics import single_signed_columns

pytestmark = pytest.mark.fast


def test_area_columns_are_clipped_to_one_sign():
    """Slightly negative dispatch from a barrier solution must not break the stacked area chart (#639)."""
    energy_mix = pd.DataFrame(
        {
            "solar": [-1e-3, 5.0],
            "battery_discharger": [1e-4, 2.0],
            "battery_charger": [-3.0, 1e-4],
            "exports": [-1.0, 1e-5],
        },
    )
    clipped = single_signed_columns(energy_mix)

    assert (clipped[["solar", "battery_discharger"]] >= 0).all().all()
    assert (clipped[["battery_charger", "exports"]] <= 0).all().all()
    assert clipped.loc[1, "solar"] == 5.0
    assert clipped.loc[0, "battery_charger"] == -3.0
    assert energy_mix.loc[0, "solar"] == -1e-3  # the input is left as it was
    clipped.plot.area()  # raises if a column mixes signs


def _period_capacity_network():
    """2 periods, 1 bus, generator ``g`` built 5 MW in 2030 and retired to 0 in 2040, no solve."""
    import pypsa
    from _helpers import get_multiindex_snapshots

    n = pypsa.Network()
    n.snapshots = get_multiindex_snapshots(
        sns_config={"start": "2030-01-01 00:00", "end": "2030-01-01 01:00", "inclusive": "both"},
        invest_periods=[2030, 2040],
    )
    n.set_investment_periods([2030, 2040])
    n.add("Bus", "z1", carrier="AC")
    n.add("Carrier", ["AC", "solar"])
    n.add(
        "Generator",
        "g",
        bus="z1",
        carrier="solar",
        p_nom_extendable=True,
        build_year=2030,
        lifetime=30,
        capital_cost=1,
    )
    n.generators["p_nom_opt"] = 0.0
    n.generators["p_nom_opt_2030"] = 5.0
    n.generators["p_nom_opt_2040"] = 0.0
    # filled in place: n.statistics() needs the solved frames' structure
    n.generators_t.p["g"] = 0.0
    n.buses_t.marginal_price["z1"] = 1.0
    return n


def test_per_period_capacity_columns_match_the_component_attribute():
    from plot_statistics import per_period_capacity_columns

    n = _period_capacity_network()
    n.generators["s_nom_opt_2030"] = 1.0  # the wrong attribute for a generator: ignored

    assert per_period_capacity_columns(n) == {
        2030: {"Generator": "p_nom_opt_2030"},
        2040: {"Generator": "p_nom_opt_2040"},
    }


def test_apply_per_period_capacity_uses_each_period_capacity():
    from plot_statistics import apply_per_period_capacity

    n = _period_capacity_network()
    stats = apply_per_period_capacity(n, n.statistics().round(2))

    row = ("Generator", "solar")
    assert stats.loc[row, ("Optimal Capacity", 2030)] == 5
    assert stats.loc[row, ("Optimal Capacity", 2040)] == 0
    assert stats.loc[row, ("Capital Expenditure", 2030)] > 0
    # the network keeps its end-of-horizon capacity
    assert n.generators.at["g", "p_nom_opt"] == 0.0

    groupby = ["name", "bus", "carrier"]
    disagg = apply_per_period_capacity(n, n.statistics(groupby=groupby).round(3), groupby=groupby, decimals=3)
    assert disagg.loc[("Generator", "g", "z1", "solar"), ("Optimal Capacity", 2030)] == 5


def test_with_period_capacity_restores_on_error():
    from plot_statistics import with_period_capacity

    n = _period_capacity_network()
    n.generators.loc["g", "p_nom_opt_2040"] = float("nan")
    with with_period_capacity(n, {"Generator": "p_nom_opt_2040"}):
        assert n.generators.at["g", "p_nom_opt"] == 0.0  # NaN keeps the final value
    with pytest.raises(RuntimeError), with_period_capacity(n, {"Generator": "p_nom_opt_2030"}):
        assert n.generators.at["g", "p_nom_opt"] == 5.0
        raise RuntimeError
    assert n.generators.at["g", "p_nom_opt"] == 0.0


def test_original_p_nom_reads_the_stashed_capacity():
    """freeze_prior_periods leaves p_nom_max = kept capacity; the original is in p_nom_initial."""
    from plot_statistics import _original_p_nom

    gens = pd.DataFrame(
        {"p_nom": [8.0, 3.0], "p_nom_max": [2.0, 3.0], "p_nom_initial": [8.0, 3.0]},
        index=["gas existing", "coal"],
    )
    assert _original_p_nom(gens).to_dict() == {"gas existing": 8.0, "coal": 3.0}
    assert _original_p_nom(gens.drop(columns="p_nom_initial")).to_dict() == {"gas existing": 8.0, "coal": 3.0}


def test_corrected_curtailment_is_indexed_by_nice_name():
    """n.statistics() indexes rows by nice name; the corrected curtailment must match it."""
    from plot_statistics import compute_corrected_curtailment

    n = _period_capacity_network()
    n.carriers.loc["solar", "nice_name"] = "Solar PV"
    n.generators["p_nom_opt"] = 5.0

    curtailment = compute_corrected_curtailment(n)

    assert list(curtailment.index) == [("Generator", "Solar PV")]
    assert curtailment.index.intersection(n.statistics().index).tolist() == [("Generator", "Solar PV")]


def test_apply_per_period_capacity_writes_curtailment_under_nice_names():
    """Each period's curtailment comes from that period's capacity: 5 MW x 2 h idle in 2030, none in 2040."""
    from plot_statistics import apply_per_period_capacity

    n = _period_capacity_network()
    n.carriers.loc["solar", "nice_name"] = "Solar PV"

    stats = apply_per_period_capacity(n, n.statistics().round(2))

    row = ("Generator", "Solar PV")
    assert stats.loc[row, ("Curtailment", 2030)] == pytest.approx(10.0)
    assert stats.loc[row, ("Curtailment", 2040)] == pytest.approx(0.0)
    assert stats.loc[row, ("Optimal Capacity", 2030)] == 5


def test_apply_per_period_capacity_ignores_rows_not_active_in_the_period():
    """A row built in 2040 has NaN in p_nom_opt_2030 (solve_network.record_period_capacity); 2030 is unaffected."""
    from plot_statistics import apply_per_period_capacity

    n = _period_capacity_network()
    n.add("Generator", "g 2040", bus="z1", carrier="solar", p_nom_extendable=True, build_year=2040, lifetime=30)
    n.generators.loc["g 2040", ["p_nom_opt", "p_nom_opt_2030", "p_nom_opt_2040"]] = [3.0, float("nan"), 3.0]
    n.generators_t.p["g 2040"] = 0.0

    stats = apply_per_period_capacity(n, n.statistics().round(2))

    row = ("Generator", "solar")
    assert stats.loc[row, ("Optimal Capacity", 2030)] == 5
    assert stats.loc[row, ("Optimal Capacity", 2040)] == 3
    assert stats.loc[row, ("Curtailment", 2030)] == pytest.approx(10.0)
    assert stats.loc[row, ("Curtailment", 2040)] == pytest.approx(6.0)
