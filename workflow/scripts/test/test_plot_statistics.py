"""Helpers of plot_statistics."""

import os
import sys

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import pypsa
import pytest

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from _helpers import get_multiindex_snapshots
from add_electricity import sanitize_carriers
from plot_statistics import (
    compute_corrected_curtailment,
    plot_global_constraint_shadow_prices,
    single_signed_columns,
    stacked_bar_horizons,
)
from summary import get_fuel_costs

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


# --- PyPSA 1.3 compatibility of the statistics plots (#891) ---------------------


@pytest.fixture
def solved_network():
    """One investment period of three hours: a gas and a solar plant with dispatch."""
    n = pypsa.Network()
    n.snapshots = get_multiindex_snapshots(
        sns_config={"start": "2030-01-01 00:00", "end": "2030-01-01 02:00", "inclusive": "both"},
        invest_periods=[2030],
    )
    n.set_investment_periods(periods=[2030])
    n.add("Bus", ["b0", "b1"], x=[-120.0, -118.0], y=[37.0, 34.0], carrier="AC")
    n.add("Carrier", ["CCGT", "solar"])
    # solar has no tech_color, as for a carrier missing from config.plotting.yaml
    sanitize_carriers(
        n,
        {
            "plotting": {
                "nice_names": {"CCGT": "Combined-Cycle Gas", "solar": "Solar"},
                "tech_colors": {"CCGT": "#aa0000"},
            },
        },
    )
    n.add(
        "Generator",
        ["gas0", "pv1"],
        bus=["b0", "b1"],
        carrier=["CCGT", "solar"],
        p_nom=[100.0, 50.0],
        build_year=2030,
        lifetime=30,
        efficiency=[0.5, 1.0],
        marginal_cost=[40.0, 0.0],
    )
    n.generators["p_nom_opt"] = n.generators.p_nom
    n.generators_t.p_max_pu = pd.DataFrame({"pv1": [0.0, 0.8, 0.6]}, index=n.snapshots)
    n.generators_t.p = pd.DataFrame({"gas0": [80.0, 50.0, 60.0], "pv1": [0.0, 30.0, 30.0]}, index=n.snapshots)
    n.add("GlobalConstraint", "co2_limit", type="primary_energy", carrier_attribute="co2_emissions", constant=1.0)
    n.global_constraints.loc["co2_limit", "mu"] = -12.5
    return n


def test_curtailment_accepts_a_list_groupby(solved_network):
    """export_statistics calls it with groupby=["name", "bus", "carrier"], a key list, not a callable."""
    curtailment = compute_corrected_curtailment(solved_network, groupby=["name", "bus", "carrier"])

    assert list(curtailment.index.names) == ["component", "name", "bus", "carrier"]
    # pv1: 50 MW x (0.8, 0.6) available, 30 MW dispatched -> 10 + 0 MWh curtailed
    assert curtailment.loc[("Generator", "pv1", "b1", "Solar"), 2030] == pytest.approx(10.0)
    assert curtailment.loc[("Generator", "gas0", "b0", "Combined-Cycle Gas"), 2030] == pytest.approx(
        3 * 100.0 - 190.0,
    )
    total = compute_corrected_curtailment(solved_network)
    assert curtailment[2030].sum() == pytest.approx(total[2030].sum())


def test_shadow_price_chart_reads_the_constraint_names(solved_network, tmp_path):
    plot_global_constraint_shadow_prices(solved_network, str(tmp_path / "shadow_prices.pdf"))
    assert (tmp_path / "shadow_prices.pdf").exists()


def test_stacked_bars_draw_a_carrier_without_tech_color(solved_network):
    stats = {"": pd.DataFrame({"": [100.0, 50.0]}, index=["Combined-Cycle Gas", "Solar"])}
    stacked_bar_horizons(stats, "Optimal Capacity", " GW", solved_network.carriers)  # Solar has no colour
    plt.close("all")


def test_fuel_costs_are_indexed_by_generator(solved_network):
    fuel_costs = get_fuel_costs(solved_network)

    assert list(fuel_costs.index.names) == ["carrier", "bus", "Generator"]
    # (marginal cost - fixed VOM of CCGT, 1.84 USD/MWh) x efficiency
    assert fuel_costs.loc[("CCGT", "b0", "gas0")].unique() == pytest.approx([(40.0 - 1.84) * 0.5])
