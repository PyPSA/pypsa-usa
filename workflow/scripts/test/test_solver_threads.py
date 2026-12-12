"""The solver's thread count is capped at the threads Snakemake gave the job."""

import logging
import os
import sys
from unittest.mock import MagicMock, patch

import pytest

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
import solve_network as sn_module
from solve_network import cap_solver_threads


def test_threads_above_the_job_are_lowered(caplog):
    options = {"threads": 8, "solver": "hipo", "run_crossover": "on"}
    with caplog.at_level(logging.INFO, logger="solve_network"):
        capped = cap_solver_threads(options, 4)
    assert capped == {"threads": 4, "solver": "hipo", "run_crossover": "on"}
    assert options["threads"] == 8, "the config block must not be modified"
    assert "threads=8 lowered to 4" in caplog.text


@pytest.mark.parametrize("key", ["threads", "Threads", "THREADS"])
def test_gurobi_spellings_are_capped(key):
    assert cap_solver_threads({key: 8, "method": 2}, 2) == {key: 2, "method": 2}


@pytest.mark.parametrize(
    "options,available",
    [
        ({"threads": 4}, 8),  # fewer than the job has
        ({"threads": 4}, 4),  # exactly the job
        ({"threads": 0}, 4),  # 0 = the solver's own choice
        ({"method": 2}, 4),  # no thread option
        ({"threads": 8}, None),  # not run by Snakemake
        ({"threads": 8}, MagicMock()),  # a mocked snakemake object
    ],
)
def test_other_cases_are_left_alone(options, available, caplog):
    with caplog.at_level(logging.INFO, logger="solve_network"):
        assert cap_solver_threads(options, available) == options
    assert "lowered" not in caplog.text


def test_solve_network_hands_the_capped_block_to_the_solver():
    block = {"threads": 8, "solver": "hipo"}
    solving = {
        "solver": {"name": "highs", "options": "highs-default"},
        "solver_options": {"highs-default": block},
        "options": {"skip_iterations": True},
    }
    mock_snakemake = MagicMock()
    mock_snakemake.params.foresight = "perfect"
    mock_snakemake.threads = 3

    with (
        patch.object(sn_module, "snakemake", mock_snakemake, create=True),
        patch.object(sn_module, "run_optimize") as run_optimize,
    ):
        sn_module.solve_network(MagicMock(), {}, solving)

    assert run_optimize.call_args.kwargs["solver_options"] == {"threads": 3, "solver": "hipo"}
    assert block["threads"] == 8
