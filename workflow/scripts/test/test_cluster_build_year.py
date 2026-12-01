"""Clustering keeps the averaged build_year and lifetime (cluster_network.clustering_for_n_clusters)."""

import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from cluster_network import clustering_for_n_clusters, one_port_aggregation_strategies
from constants import STORAGE_UNIT_VINTAGE_STRATEGIES

MERGE_Z2_Z3 = pd.Series({"z1": "z1", "z2": "X", "z3": "X"})


def _add_existing_storage(n, carrier, p_nom, build_year, lifetime):
    """Add one non-extendable storage unit of ``carrier`` at z2 and one at z3."""
    n.add(
        "StorageUnit",
        [f"{carrier}_z2", f"{carrier}_z3"],
        bus=["z2", "z3"],
        carrier=carrier,
        p_nom=p_nom,
        max_hours=4,
        build_year=build_year,
        lifetime=lifetime,
    )


@pytest.mark.fast
def test_clustering_rounds_the_averaged_build_year(base_network):
    """Averaging two 2030 units gives 2029.9999999999998, which a cast to int truncated to 2029."""
    n = base_network
    gas = ["gas1", "gas2"]
    n.generators.loc[gas, "bus"] = ["z2", "z3"]
    n.generators.loc[gas, "p_nom"] = [1.0, 41.0]
    n.generators.loc[gas, "p_nom_extendable"] = False
    n.generators.loc[gas, "build_year"] = 2030

    clustered = clustering_for_n_clusters(
        n,
        2,
        custom_busmap=pd.Series({"z1": "z1", "z2": "X", "z3": "X"}),
        aggregate_carriers=["gas"],
        aggregation_strategies={"generators": {"build_year": "capacity_weighted_average"}},
    ).n

    assert clustered.generators.at["X gas", "build_year"] == 2030
    assert "build_year_float" not in clustered.generators
    assert "build_year_float" not in n.generators

    n.generators.loc[gas, "build_year"] = [1950, 1961]
    n.generators.loc[gas, "p_nom"] = [1.0, 2.0]
    clustered = clustering_for_n_clusters(
        n,
        2,
        custom_busmap=pd.Series({"z1": "z1", "z2": "X", "z3": "X"}),
        aggregate_carriers=["gas"],
        aggregation_strategies={"generators": {"build_year": "capacity_weighted_average"}},
    ).n
    assert clustered.generators.at["X gas", "build_year"] == round((1950 + 2 * 1961) / 3)


@pytest.mark.fast
def test_clustering_keeps_the_storage_unit_vintage(base_network):
    """Merged storage used to get pypsa's one-port defaults, build_year 0 and lifetime inf, and never retired."""
    n = base_network
    _add_existing_storage(n, "battery", [1.0, 2.0], [2021, 2028], [10.0, 25.0])
    _add_existing_storage(n, "PHS", [1.0, 41.0], 1980, np.inf)

    clustered = clustering_for_n_clusters(n, 2, custom_busmap=MERGE_Z2_Z3).n
    storage = clustered.storage_units

    # (2021 + 2 * 2028) / 3 = 2025.67: rounded, not truncated
    assert storage.at["X battery", "build_year"] == 2026
    assert storage.at["X battery", "lifetime"] == pytest.approx((10 + 2 * 25) / 3)
    assert storage.at["X PHS", "build_year"] == 1980
    assert storage.at["X PHS", "lifetime"] == np.inf
    assert storage.at["z1 battery", "build_year"] == 2030
    assert storage.at["z1 battery", "lifetime"] == 20
    assert "build_year_float" not in storage
    assert "build_year_float" not in n.storage_units


@pytest.mark.fast
def test_a_configured_storage_unit_strategy_wins(base_network):
    n = base_network
    _add_existing_storage(n, "battery", [1.0, 2.0], [2021, 2028], 20.0)

    clustered = clustering_for_n_clusters(
        n,
        2,
        custom_busmap=MERGE_Z2_Z3,
        aggregation_strategies={"one_ports": {"StorageUnit": {"build_year": "min"}}},
    ).n

    assert clustered.storage_units.at["X battery", "build_year"] == 2021
    assert clustered.storage_units.at["X battery", "lifetime"] == 20


@pytest.mark.fast
@pytest.mark.parametrize("aggregation_strategies", [{}, {"one_ports": None}, None])
def test_missing_one_port_strategies_fall_back_to_the_defaults(aggregation_strategies):
    assert one_port_aggregation_strategies(aggregation_strategies) == {"StorageUnit": STORAGE_UNIT_VINTAGE_STRATEGIES}


@pytest.mark.fast
def test_configured_one_port_strategies_extend_the_defaults():
    configured = {"one_ports": {"Load": {"p_set": "sum"}, "StorageUnit": {"build_year": "min"}}}
    assert one_port_aggregation_strategies(configured) == {
        "Load": {"p_set": "sum"},
        "StorageUnit": {**STORAGE_UNIT_VINTAGE_STRATEGIES, "build_year": "min"},
    }
