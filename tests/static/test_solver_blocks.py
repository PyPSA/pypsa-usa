"""The solver option blocks shipped in ``config.default.yaml`` (issue #1014).

Checks the shape of every block the docs name, and solves a small LP through
linopy with each HiGHS interior-point block, so a block whose options the
installed HiGHS rejects (or a missing ``highspy-extras``, which HiPO needs)
fails here and not in a user's solve.
"""

from pathlib import Path

import pytest
import yaml

CONFIG = Path(__file__).resolve().parents[2] / "workflow" / "repo_data" / "config" / "config.default.yaml"

pytestmark = pytest.mark.fast


@pytest.fixture(scope="module")
def solving():
    return yaml.safe_load(CONFIG.read_text())["solving"]


def test_default_block_exists(solving):
    assert solving["solver"]["options"] in solving["solver_options"]


@pytest.mark.parametrize(
    "block,expected",
    [
        ("highs-default", {"solver": "hipo", "run_crossover": "on"}),
        ("highs-ipx", {"solver": "ipm", "run_crossover": "on"}),
        ("highs-pdlp", {"solver": "pdlp"}),
        ("highs-hipdlp", {"solver": "hipdlp"}),
        ("gurobi-default", {"method": 2, "crossover": 0}),
        ("gurobi-pdhg", {"method": 6, "crossover": 0}),
        ("gurobi-pdhg-gpu", {"method": 6, "crossover": 0, "PDHGGPU": 1}),
    ],
)
def test_block_selects_the_documented_method(solving, block, expected):
    options = solving["solver_options"][block]
    assert {key: options[key] for key in expected} == expected


def test_gpu_block_is_the_cpu_pdhg_block_plus_the_gpu_switch(solving):
    blocks = solving["solver_options"]
    assert {**blocks["gurobi-pdhg"], "PDHGGPU": 1} == blocks["gurobi-pdhg-gpu"]


@pytest.mark.parametrize("block", ["highs-default", "highs-ipx"])
def test_highs_interior_point_blocks_solve_a_small_lp(solving, block):
    linopy = pytest.importorskip("linopy")
    pytest.importorskip("highspy")
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(0)
    n_vars, n_rows = 200, 40
    matrix = rng.random((n_rows, n_vars))
    rhs = matrix @ rng.random(n_vars) + 1
    cost = rng.random(n_vars)

    model = linopy.Model()
    x = model.add_variables(lower=0, upper=10, coords=[pd.RangeIndex(n_vars, name="i")], name="x")
    for row in range(n_rows):
        model.add_constraints((x * matrix[row]).sum() >= rhs[row] / 4, name=f"c{row}")
    model.add_objective((x * cost).sum())

    status, condition = model.solve(solver_name="highs", **solving["solver_options"][block])
    assert (status, condition) == ("ok", "optimal")
    assert model.objective.value > 0
