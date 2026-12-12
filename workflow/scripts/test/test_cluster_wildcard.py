"""The ``{clusters}`` wildcard under ``clustering.resolution`` keeps its public meaning.

``cluster_network`` used to resolve the wildcard with ``parse_clusters_wildcard``
(aggregate / keep carrier sets) and ``is_noop_clustering``. Both are replaced by
``clustering_resolution.resolve_resolution`` + ``cluster_network.plan_aggregation``.
The removed function is copied here as the oracle: every letter, the plain
integer and ``all`` must merge the same carriers as before. Storage was always
merged per cluster bus, except by the no-op clustering (``all``).
"""

import re
import sys
from pathlib import Path

import pandas as pd
import pypsa
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cluster_network import clustering_for_n_clusters, plan_aggregation
from clustering_resolution import parse_clusters, resolve_resolution

GENERATORS = {"onwind", "solar", "hydro", "CCGT", "coal", "nuclear"}
STORAGE = {"battery", "PHS"}
ALL = GENERATORS | STORAGE
CONV = {"CCGT", "coal", "nuclear"}
RENEWABLES = ["onwind", "solar", "hydro"]


def old_parse_clusters_wildcard(cluster_wc, all_carriers, conventional_carriers, aggregate_carriers, n_buses):
    """``cluster_network.parse_clusters_wildcard`` as it was before ``clustering.resolution`` (oracle)."""
    if cluster_wc == "all":
        return n_buses, aggregate_carriers, set()
    m = re.fullmatch(r"(\d+)([msac]?)", str(cluster_wc))
    if m is None:
        raise ValueError(f"unrecognised clusters wildcard {cluster_wc!r}; expected <int>[m|s|a|c] or 'all'")
    n_clusters, suffix = int(m.group(1)), m.group(2)
    if suffix in ("", "m"):
        agg = conventional_carriers & aggregate_carriers
    elif suffix == "s":
        agg = aggregate_carriers
    elif suffix == "c":
        agg = aggregate_carriers - conventional_carriers
    else:  # "a"
        agg = set()
    return n_clusters, agg, all_carriers - agg


def carrier_network() -> pypsa.Network:
    """One row of every carrier: conventional thermal, hydro, onwind, solar, battery, PHS."""
    n = pypsa.Network()
    n.add("Bus", "b", x=0.0, y=0.0)
    for carrier in sorted(GENERATORS):
        n.add("Generator", f"g {carrier}", bus="b", carrier=carrier, p_nom=1.0)
    for carrier in sorted(STORAGE):
        n.add("StorageUnit", f"s {carrier}", bus="b", carrier=carrier, p_nom=1.0)
    return n


def _plan(wc, exclude=()):
    return plan_aggregation(carrier_network(), resolve_resolution(wc, None, exclude), RENEWABLES)


@pytest.mark.fast
@pytest.mark.parametrize("wc", ["33", "33m", "33s", "33c", "33a", "all"])
def test_plan_matches_public_parse(wc):
    """Generators: the carriers the old parse merged. Storage: merged, except by ``all``."""
    _, old_agg, old_keep = old_parse_clusters_wildcard(wc, ALL, CONV, ALL, n_buses=500)
    plan = _plan(wc)
    if wc == "all":
        # the old parse returned every carrier as "aggregate", but the no-op clustering merged none
        assert plan.cluster_generators == set()
        assert plan.kept_generators == GENERATORS
        assert plan.kept_storage == STORAGE
        assert plan.cluster_storage == set()
    else:
        assert plan.cluster_generators == old_agg & GENERATORS
        assert plan.kept_generators == old_keep & GENERATORS
        assert plan.cluster_storage == STORAGE
        assert plan.storage_kept_carriers == set()
    assert plan.resource_region_generators == set()
    assert plan.resource_region_storage == set()


@pytest.mark.fast
@pytest.mark.parametrize("wc", ["33", "33m"])
def test_plain_and_m_aggregate_conventional_only(wc):
    plan = _plan(wc)
    assert parse_clusters(wc)[0] == 33
    assert plan.cluster_generators == CONV
    assert plan.kept_generators == {"onwind", "solar", "hydro"}


@pytest.mark.fast
def test_s_aggregates_every_carrier():
    plan = _plan("33s")
    assert plan.cluster_generators == GENERATORS
    assert plan.cluster_storage == STORAGE


@pytest.mark.fast
def test_a_aggregates_no_generator_and_merges_storage():
    plan = _plan("33a")
    assert plan.cluster_generators == set()
    assert plan.kept_generators == GENERATORS
    assert plan.cluster_storage == STORAGE


@pytest.mark.fast
def test_c_aggregates_all_but_conventional():
    plan = _plan("33c")
    assert plan.cluster_generators == {"onwind", "solar", "hydro"}
    assert plan.kept_generators == CONV


@pytest.mark.fast
def test_all_keeps_every_bus_and_row():
    assert parse_clusters("all") == (None, "")
    plan = _plan("all")
    assert plan.cluster_generators == set() and plan.cluster_storage == set()


@pytest.mark.fast
def test_exclude_carriers_are_never_aggregated():
    plan = _plan("33s", exclude={"nuclear"})
    assert "nuclear" not in plan.cluster_generators and "nuclear" in plan.kept_generators


@pytest.mark.fast
def test_unknown_suffix_rejected():
    with pytest.raises(ValueError):
        _plan("33x")


@pytest.mark.fast
def test_cluster_count_equal_to_bus_count_still_merges_generators():
    """An identity busmap keeps buses and lines and merges the generators of a carrier per bus."""
    n = pypsa.Network()
    n.add("Bus", ["a", "b"], x=[0, 1], y=[0, 0], country="z", Pd=0.0, load_weight=1.0, LAF_state=0.5)
    n.add("Line", "ab", bus0="a", bus1="b", x=0.1, s_nom=100, length=10)
    n.add("Generator", ["ccgt1", "ccgt2"], bus="a", carrier="CCGT", p_nom=[100, 200], marginal_cost=[30, 40])
    n.add("Generator", "wind", bus="b", carrier="onwind", p_nom=50)

    plan = plan_aggregation(n, resolve_resolution("2", None), RENEWABLES)
    clustering = clustering_for_n_clusters(n, 2, n.buses.index.to_series(), aggregate_carriers=plan.cluster_generators)

    assert list(clustering.n.buses.index) == ["a", "b"]
    assert len(clustering.n.lines) == 1
    gens = clustering.n.generators
    assert (gens.carrier == "CCGT").sum() == 1
    assert gens.loc[gens.carrier == "CCGT", "p_nom"].sum() == pytest.approx(300)
    assert (gens.carrier == "onwind").sum() == 1


@pytest.mark.fast
def test_storage_units_kept_per_row_when_not_aggregated():
    """``aggregate_storage_units=False`` only remaps the bus of each storage unit."""
    n = pypsa.Network()
    n.add("Bus", ["a", "b"], x=[0, 1], y=[0, 0], country="z")
    n.add("Load", "l", bus="a", p_set=1.0)
    n.add("StorageUnit", ["s1", "s2"], bus=["a", "b"], carrier="battery", p_nom=[10, 20], max_hours=4)
    busmap = pd.Series("c", index=n.buses.index)

    kept = clustering_for_n_clusters(n, 1, busmap, set(), aggregate_storage_units=False).n.storage_units
    assert list(kept.index) == ["s1", "s2"] and (kept.bus == "c").all()
    merged = clustering_for_n_clusters(n, 1, busmap, set()).n.storage_units
    assert list(merged.index) == ["c battery"] and merged.p_nom.iat[0] == pytest.approx(30)
