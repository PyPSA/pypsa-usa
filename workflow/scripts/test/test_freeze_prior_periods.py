"""The myopic hand-over between periods in ``solve_network``.

``freeze_prior_periods`` locks the solved capacity, clipped at zero: a barrier
solve without crossover can return a slightly negative ``p_nom_opt``, which
would give a retirable row ``p_nom_max < p_nom_min``.
"""

import os
import sys

import pytest

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from solve_network import freeze_prior_periods, record_period_capacity


@pytest.fixture
def economic_network(multi_period_base_network):
    """The two-period fixture with economic retirement and a retirable ``gas existing`` row."""
    n = multi_period_base_network
    n.config = {"electricity": {"retirement": "economic", "renewable_carriers": []}}
    n.add(
        "Generator",
        "gas existing",
        bus="z1",
        carrier="gas",
        p_nom=50,
        p_nom_min=0,
        p_nom_max=50,
        p_nom_extendable=True,
        marginal_cost=20,
        build_year=2020,
        lifetime=40,
    )
    for c in ("Generator", "StorageUnit", "Link"):
        static = n.components[c].static
        static["p_nom_opt"] = static["p_nom"]
    return n


def test_freeze_clips_negative_solved_capacity(economic_network):
    n = economic_network
    n.generators.loc[["wind1", "gas existing"], "p_nom_opt"] = -1e-4

    freeze_prior_periods(n, 2030)

    wind = n.generators.loc["wind1"]
    assert wind.p_nom == 0
    assert not wind.p_nom_extendable

    gas = n.generators.loc["gas existing"]
    assert gas.p_nom_max == 0
    assert gas.p_nom_extendable
    assert gas.p_nom_max >= gas.p_nom_min


def test_record_period_capacity_writes_clipped_columns(economic_network):
    n = economic_network
    n.generators.loc["wind1", "p_nom_opt"] = -1e-5
    n.generators.loc["wind2", "p_nom_opt"] = 12.5
    n.lines["s_nom_opt"] = [-1e-5] + [7.0] * (len(n.lines) - 1)

    record_period_capacity(n, 2030)

    assert n.generators.at["wind1", "p_nom_opt_2030"] == 0.0
    assert n.generators.at["wind2", "p_nom_opt_2030"] == 12.5
    assert (n.storage_units["p_nom_opt_2030"] == n.storage_units["p_nom_opt"].clip(lower=0)).all()
    assert n.lines["s_nom_opt_2030"].iloc[0] == 0.0
    # the source columns are left as they were
    assert n.generators.at["wind1", "p_nom_opt"] == -1e-5
    # each component gets only its own attribute
    assert "s_nom_opt_2030" not in n.generators
