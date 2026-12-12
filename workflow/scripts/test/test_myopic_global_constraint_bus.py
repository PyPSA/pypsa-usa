"""Placeholder global constraints across the myopic hand-over in ``solve_network``.

With ``assign_all_duals`` pypsa stores the dual of each custom constraint named
``GlobalConstraint-<x>`` in a new global constraint ``<x>`` whose attributes are
all None. The next ``n.optimize()`` checks buses strictly and accepts a global
constraint only with a known bus or ``""``, so the second myopic period failed.
"""

import os
import sys
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from pypsa.consistency import ConsistencyError

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
import solve_network as sn_module

GAS_CAP = 1000.0  # MWh per period, well below what the gas units would produce unconstrained


def _add_placeholder(n, name, mu):
    """Add a global constraint the way pypsa's ``assign_duals`` does for a custom constraint."""
    static = n.components["GlobalConstraint"].static
    static.loc[name] = None
    static.loc[name, "mu"] = mu


def test_placeholder_bus_fails_the_check_until_blanked(multi_period_base_network):
    n = multi_period_base_network
    n.add(
        "GlobalConstraint",
        "z1_onwind_limit",
        type="tech_capacity_expansion_limit",
        bus="z1",
        carrier_attribute="onwind",
        sense="<=",
        constant=1000.0,
    )
    n.add("GlobalConstraint", "co2_limit", constant=5.0)
    _add_placeholder(n, "x_2030co2_limit", mu=-42.0)

    with pytest.raises(ConsistencyError, match="x_2030co2_limit"):
        n.consistency_check(strict=["unknown_buses"])

    sn_module.blank_placeholder_constraint_buses(n)

    n.consistency_check(strict=["unknown_buses"])
    gc = n.components["GlobalConstraint"].static
    assert gc.at["x_2030co2_limit", "bus"] == ""
    assert gc.at["x_2030co2_limit", "mu"] == -42.0
    assert gc.at["z1_onwind_limit", "bus"] == "z1"
    assert gc.at["co2_limit", "bus"] == ""
    assert len(gc) == 3


def test_placeholder_in_an_empty_table_gets_an_empty_bus(multi_period_base_network):
    # the first row of an empty table leaves a float NaN bus column
    n = multi_period_base_network
    _add_placeholder(n, "x_2030co2_limit", mu=-42.0)

    with pytest.raises(ConsistencyError, match="x_2030co2_limit"):
        n.consistency_check(strict=["unknown_buses"])

    sn_module.blank_placeholder_constraint_buses(n)

    n.consistency_check(strict=["unknown_buses"])
    gc = n.components["GlobalConstraint"].static
    assert gc.at["x_2030co2_limit", "bus"] == ""
    assert gc.at["x_2030co2_limit", "mu"] == -42.0


def test_no_global_constraints_is_a_no_op(multi_period_base_network):
    n = multi_period_base_network

    sn_module.blank_placeholder_constraint_buses(n)

    assert n.components["GlobalConstraint"].static.empty


def _gas_cap(n, snapshots):
    """Cap gas output per period through a custom constraint, named as ``opts/policy.py`` names its own."""
    period = snapshots.get_level_values(0)[0]
    gas = n.generators.index[n.generators.carrier == "gas"]
    lhs = n.model["Generator-p"].loc[:, gas].sum()
    n.model.add_constraints(lhs <= GAS_CAP, name=f"GlobalConstraint-gas_{period}_cap")


def test_myopic_solve_keeps_custom_constraint_duals(multi_period_base_network):
    n = multi_period_base_network
    # expensive backstop on every bus, so each period stays feasible under the cap
    n.add("Carrier", "shed")
    for bus in n.buses.index:
        n.add("Generator", f"{bus} shed", bus=bus, carrier="shed", p_nom=1000.0, marginal_cost=1e4)
    solving = {
        "solver": {"name": "highs", "options": None},
        "solver_options": {},
        "options": {"skip_iterations": True, "assign_all_duals": True},
    }
    snakemake = MagicMock()
    snakemake.params.foresight = "myopic"

    mu_after_solve = {}
    freeze = sn_module.freeze_prior_periods

    def record_mu_then_freeze(n, period):
        mu_after_solve[period] = n.components["GlobalConstraint"].static["mu"].copy()
        freeze(n, period)

    with (
        patch.object(sn_module, "snakemake", snakemake, create=True),
        patch.object(sn_module, "extra_functionality", _gas_cap),
        patch.object(sn_module, "freeze_prior_periods", record_mu_then_freeze),
    ):
        sn_module.solve_network(n, {"electricity": {}}, solving, opts=[])

    gc = n.components["GlobalConstraint"].static
    assert list(gc.index) == ["gas_2030_cap", "gas_2040_cap"]
    assert (gc["bus"] == "").all()
    # the cap binds in 2030, and the 2040 solve leaves the 2030 dual as it was
    assert np.isfinite(gc["mu"]).all()
    assert gc.at["gas_2030_cap", "mu"] < 0
    assert gc.at["gas_2030_cap", "mu"] == mu_after_solve[2030]["gas_2030_cap"]
    assert gc.at["gas_2040_cap", "mu"] == mu_after_solve[2040]["gas_2040_cap"]
