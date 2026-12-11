"""The myopic hand-over between periods in ``solve_network``.

``freeze_prior_periods`` locks the solved capacity, clipped at zero: a barrier
solve without crossover can return a slightly negative ``p_nom_opt``, which
would give a retirable row ``p_nom_max < p_nom_min``.
"""

import os
import sys

import pytest

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from solve_network import freeze_prior_periods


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
