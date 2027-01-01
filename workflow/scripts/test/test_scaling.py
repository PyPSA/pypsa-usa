"""Bound diagnostics for the solver input."""

import logging

import linopy
import numpy as np
import pandas as pd
import pytest
from opts.scaling import log_large_bounds


def test_bound_sources(caplog):
    model = linopy.Model()
    names = pd.Index(["east", "west", "masked", "free"], name="bus")
    x = model.add_variables(
        lower=[-2e6, -6e6, -8e9, -np.inf],
        upper=[1e6, 30, 9e9, np.inf],
        coords=[names],
        mask=[True, True, False, True],
        name="power",
    )
    model.add_constraints(x >= pd.Series([-4e6, 0, -7e9, 5], index=names), name="balance", mask=x.labels != -1)
    model.add_constraints(x.sum() <= 5e9, name="total")
    with caplog.at_level(logging.INFO, logger="opts.scaling"):
        log_large_bounds(model, 1e6)
    assert len(caplog.messages) == 4
    assert "power lower: 2" in caplog.text
    assert "largest -6e+06 at {'bus': 'west'}" in caplog.text
    assert "power upper: 1" in caplog.text
    assert "balance rhs: 1" in caplog.text
    assert "largest -4e+06 at {'bus': 'east'}" in caplog.text
    assert "total rhs: 1" in caplog.text
    assert "masked" not in caplog.text


def test_scan_keeps_model_unchanged(base_network, caplog):
    model = base_network.optimize.create_model(multi_investment_periods=True, include_objective_constant=True)
    before = model.matrices
    with caplog.at_level(logging.INFO, logger="opts.scaling"):
        log_large_bounds(model, 1)
    assert "Bus-nodal_balance" in caplog.text
    after = model.matrices
    for key in ("lb", "ub", "b", "c"):
        np.testing.assert_array_equal(getattr(before, key), getattr(after, key))
    assert (before.A != after.A).nnz == 0


@pytest.mark.parametrize("threshold", [0, -1, np.inf, np.nan])
def test_invalid_threshold(threshold):
    with pytest.raises(ValueError, match="positive and finite"):
        log_large_bounds(linopy.Model(), threshold)


@pytest.mark.parametrize("enabled", [False, True])
def test_extra_functionality_opt_in(base_network, caplog, enabled):
    from solve_network import extra_functionality

    n = base_network
    n.generators["land_region"] = ""
    n.config = {"electricity": {}, "sector": {}, "model_topology": {}}
    if enabled:
        n.config["solving"] = {"options": {"report_bounds_above": 1}}
    n.opts = []
    n.optimize.create_model(multi_investment_periods=True, include_objective_constant=True)
    with caplog.at_level(logging.INFO, logger="opts.scaling"):
        extra_functionality(n, n.snapshots)
    assert ("Large bound Bus-nodal_balance rhs" in caplog.text) == enabled
