"""Clustering keeps the generators' averaged build_year (cluster_network.clustering_for_n_clusters)."""

import os
import sys

import pandas as pd
import pytest

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from cluster_network import clustering_for_n_clusters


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
