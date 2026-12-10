"""cluster_network under clustering.resolution on a toy network.

Toy: ``test_resource_region.toy_network`` (3 ``{simpl}`` buses, solar/onwind
per region, 2 batteries + 1 PHS) with its two CCGT rows replaced by three EIA
CCGT units -- U1 (400 MW) and U2 (200 MW) on ``s1``, U3 (100 MW) on ``s2`` -- and
one hydro plant on ``s3``. Clustered onto one bus ``c1`` (or, when the cluster
count equals the bus count, onto itself) the way ``cluster_network``'s main does.

The default block and every deprecated letter must give the network the former
``parse_clusters_wildcard`` + ``is_noop_clustering`` flow gave, which
``old_main_clustering`` reproduces; only the new region columns differ.
"""

import os
import re
import sys

import pandas as pd
import pypsa
import pytest

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from cluster_network import (
    aggregate_rows_by_bus_carrier,
    clustering_for_n_clusters,
    plan_aggregation,
    post_aggregate_cluster_level,
    prepare_resolution,
)
from clustering_resolution import parse_clusters, resolve_resolution
from resource_region import (
    GENERATOR_REGION_COLUMNS,
    LEVEL_CLUSTER,
    LEVEL_EXTERNAL,
    LEVEL_SIMPL,
    STORAGE_REGION_COLUMNS,
)
from test_resource_region import SIMPL_BUSES, toy_network

pytestmark = pytest.mark.fast

RENEWABLES = ["onwind", "solar", "hydro"]
CONVENTIONAL = {"CCGT"}
STRATEGIES = {"generators": {"build_year": "capacity_weighted_average", "lifetime": "capacity_weighted_average"}}
UNITS = {"U1": ("s1", 400.0, 2005), "U2": ("s1", 200.0, 2015), "U3": ("s2", 100.0, 2010)}


def unit_network(cf_source: bool = True) -> pypsa.Network:
    n = toy_network(cf_source=cf_source)
    n.remove("Generator", ["s1 CCGT", "s2 CCGT"])
    n.add("Carrier", "hydro")
    for name, (bus, p_nom, build_year) in UNITS.items():
        n.add(
            "Generator",
            name,
            bus=bus,
            carrier="CCGT",
            p_nom=p_nom,
            p_nom_extendable=True,
            build_year=build_year,
            lifetime=40.0,
            efficiency=0.5,
            marginal_cost=30.0,
        )
    n.add("Generator", "H1", bus="s3", carrier="hydro", p_nom=80.0, build_year=1960, lifetime=100.0)
    return n


def _busmap(n, n_clusters):
    """Identity when the cluster count equals the bus count, else everything onto ``c1``."""
    if n_clusters == len(n.buses):
        return n.buses.index.to_series()
    return pd.Series("c1", index=n.buses.index)


def cluster_with(n, wc, block=None, exclude=(), strategies=STRATEGIES):
    """cluster_network's main, minus I/O and transmission (busmap: :func:`_busmap`)."""
    resolution = resolve_resolution(wc, block, exclude)
    n_clusters = parse_clusters(wc)[0] or len(n.buses)
    plan = prepare_resolution(n, resolution, RENEWABLES, strategies)
    if n_clusters == len(n.buses) and not (plan.cluster_generators or plan.cluster_storage):
        nc = pypsa.clustering.spatial.Clustering(n, n.buses.index.to_series(), n.lines.index.to_series()).n
    else:
        aggregate_storage_units = not plan.storage_kept_carriers
        nc = clustering_for_n_clusters(
            n,
            n_clusters,
            _busmap(n, n_clusters),
            plan.cluster_generators,
            aggregation_strategies=strategies,
            aggregate_storage_units=aggregate_storage_units,
        ).n
        if not aggregate_storage_units:
            post_aggregate_cluster_level(nc, plan, plan.cluster_generators, strategies, generators=False, storage=True)
    nc.generators.land_region = nc.generators.land_region.fillna(nc.generators.bus)
    return nc


def _old_parse(cluster_wc, all_carriers, aggregate_carriers, n_buses):
    """The removed ``parse_clusters_wildcard``."""
    if cluster_wc == "all":
        return n_buses, aggregate_carriers, set()
    m = re.fullmatch(r"(\d+)([msac]?)", str(cluster_wc))
    n_clusters, suffix = int(m.group(1)), m.group(2)
    if suffix in ("", "m"):
        agg = CONVENTIONAL & aggregate_carriers
    elif suffix == "s":
        agg = aggregate_carriers
    elif suffix == "c":
        agg = aggregate_carriers - CONVENTIONAL
    else:
        agg = set()
    return n_clusters, agg, all_carriers - agg


def old_main_clustering(n, wc, strategies=STRATEGIES):
    """``cluster_network``'s main before ``clustering.resolution`` (no region columns)."""
    all_carriers = set(n.generators.carrier) | set(n.storage_units.carrier)
    n_clusters, aggregate, keep = _old_parse(wc, all_carriers, all_carriers, len(n.buses))
    mask = n.generators.carrier.isin(keep)
    n.generators.loc[mask, "land_region"] = n.generators.loc[mask, "bus"]
    noop = n_clusters == len(n.buses) and (wc == "all" or not aggregate)
    if noop:
        nc = pypsa.clustering.spatial.Clustering(n, n.buses.index.to_series(), n.lines.index.to_series()).n
    else:
        nc = clustering_for_n_clusters(
            n,
            n_clusters,
            _busmap(n, n_clusters),
            aggregate,
            aggregation_strategies=strategies,
        ).n
    nc.generators.land_region = nc.generators.land_region.fillna(nc.generators.bus)
    return nc


def assert_same_network_but_region_columns(new, old):
    for component, columns in (("generators", GENERATOR_REGION_COLUMNS), ("storage_units", STORAGE_REGION_COLUMNS)):
        new_static = getattr(new, component).drop(columns=list(columns))
        old_static = getattr(old, component)
        pd.testing.assert_frame_equal(new_static.sort_index(), old_static.sort_index())
        for attr, df in getattr(old, f"{component}_t").items():
            new_df = getattr(new, f"{component}_t")[attr]
            pd.testing.assert_frame_equal(new_df.sort_index(axis=1), df.sort_index(axis=1))
    for component in ("loads", "lines", "buses"):
        pd.testing.assert_frame_equal(getattr(new, component), getattr(old, component))
    pd.testing.assert_frame_equal(new.loads_t.p_set, old.loads_t.p_set)


# --------------------------------------------------------------------------- public equivalence


@pytest.mark.parametrize("wc", ["1", "1m", "1s", "1c", "1a", "all", "3", "3m", "3s", "3c"])
def test_default_block_and_letters_reproduce_the_public_clustering(wc):
    """No block: same rows and values as before the block existed, on 1 cluster and on N == bus count."""
    new = cluster_with(unit_network(), wc)
    old = old_main_clustering(unit_network(cf_source=False), wc)
    assert_same_network_but_region_columns(new, old)


def test_default_block_equals_m_on_the_network():
    a = cluster_with(unit_network(), "1")
    b = cluster_with(unit_network(), "1m")
    for component in ("generators", "storage_units", "loads"):
        pd.testing.assert_frame_equal(getattr(a, component), getattr(b, component))


def test_a_at_the_bus_count_merges_storage_per_bus():
    """Known change: ``Na`` with N == bus count used to be the no-op clustering, which kept
    every storage unit; ``a`` now means storage at ``cluster`` everywhere, so it merges per bus.
    """
    nc = cluster_with(unit_network(), "3a")
    su = nc.storage_units
    assert set(su.index) == {"s1 battery", "s2 battery", "s3 PHS"}
    assert set(nc.generators.index) == {"U1", "U2", "U3", "H1", "s1 solar", "s2 solar", "s3 onwind"}


def test_all_is_identity():
    """``all`` with no block keeps every row (the former no-op clustering)."""
    n = unit_network()
    rows = {c: set(getattr(n, c).index) for c in ("generators", "storage_units", "loads")}
    nc = cluster_with(n, "all")
    for component, names in rows.items():
        assert set(getattr(nc, component).index) == names, component
    assert (nc.generators.region_level == LEVEL_SIMPL).all()
    assert (nc.storage_units.region_level == LEVEL_SIMPL).all()


# --------------------------------------------------------------------------- plan


def test_plan_of_the_default_block():
    plan = plan_aggregation(unit_network(), resolve_resolution("1", None), RENEWABLES)
    assert plan.cluster_generators == {"CCGT"}
    assert plan.kept_generators == {"solar", "onwind", "hydro"}
    assert plan.resource_region_generators == set()
    assert plan.cluster_storage == {"battery", "PHS"}
    assert plan.storage_kept_carriers == set()


def test_default_block_merges_thermal_keeps_regions_and_hydro_merges_storage():
    nc = cluster_with(unit_network(), "1")
    gens = nc.generators
    assert set(gens.index) == {"c1 CCGT", "H1", "s1 solar", "s2 solar", "s3 onwind"}
    assert (gens.bus == "c1").all()
    assert gens.at["c1 CCGT", "p_nom"] == pytest.approx(700.0)
    assert gens.at["c1 CCGT", "region_level"] == LEVEL_CLUSTER
    assert gens.loc[["H1", "s1 solar", "s2 solar", "s3 onwind"], "resource_region"].tolist() == ["s3", "s1", "s2", "s3"]
    su = nc.storage_units
    assert set(su.index) == {"c1 battery", "c1 PHS"}
    assert (su.region_level == LEVEL_CLUSTER).all()
    assert len(nc.loads) == 1


def test_per_unit_block_keeps_units_regions_and_storage():
    block = {"existing": {"thermal": "base", "storage": "base"}}
    nc = cluster_with(unit_network(), "1", block)
    gens = nc.generators
    assert set(gens.index) == {"U1", "U2", "U3", "H1", "s1 solar", "s2 solar", "s3 onwind"}
    assert (gens.bus == "c1").all()
    assert gens.loc[["U1", "U2", "U3", "H1"], "resource_region"].tolist() == ["s1", "s1", "s2", "s3"]
    assert (gens.region_level == LEVEL_SIMPL).all()
    assert gens.loc[["U1", "U2", "U3"], "land_region"].tolist() == ["s1", "s1", "s2"]
    su = nc.storage_units
    assert set(su.index) == {"1001_B1", "1002_B1", "2001"}
    assert su.resource_region.to_dict() == {"1001_B1": "s1", "1002_B1": "s2", "2001": "s3"}
    assert len(nc.loads) == 1


# --------------------------------------------------------------------------- thermal levels


def test_existing_thermal_resource_region_merges_per_simpl_bus():
    nc = cluster_with(unit_network(), "1", {"existing": {"thermal": "resource_region"}})
    ccgt = nc.generators[nc.generators.carrier == "CCGT"]
    assert set(ccgt.index) == {"s1 CCGT", "s2 CCGT"}
    assert ccgt.at["s1 CCGT", "p_nom"] == pytest.approx(600.0)
    assert ccgt.at["s1 CCGT", "build_year"] == round((400 * 2005 + 200 * 2015) / 600)
    assert ccgt.at["s2 CCGT", "p_nom"] == pytest.approx(100.0)
    assert ccgt.at["s2 CCGT", "build_year"] == 2010
    assert ccgt.resource_region.to_dict() == {"s1 CCGT": "s1", "s2 CCGT": "s2"}
    assert (ccgt.region_level == LEVEL_SIMPL).all()
    assert (ccgt.bus == "c1").all()


def test_resource_region_merge_treats_missing_ramp_limits_as_the_cluster_merge_does():
    """A ``resource_region`` merge uses the ramp-limit rule of the cluster-level merge.

    PyPSA's own capacity-weighted average skips a missing limit, so a unit without
    one would pull the merged limit towards 0, and a row with none would get 0
    ("output may not change"). No limit counts as 1; all-missing stays missing.
    """
    strategies = {
        "generators": {
            **STRATEGIES["generators"],
            "ramp_limit_up": "capacity_weighted_average",
            "ramp_limit_down": "capacity_weighted_average",
        }
    }
    n = unit_network()
    n.generators.loc["U2", ["ramp_limit_up", "ramp_limit_down"]] = 0.5
    block = {"existing": {"thermal": "resource_region", "hydro": "resource_region"}}
    gens = cluster_with(n, "1", block, strategies=strategies).generators
    for attr in ("ramp_limit_up", "ramp_limit_down"):
        assert gens.at["s1 CCGT", attr] == pytest.approx((400 * 1.0 + 200 * 0.5) / 600)
        assert pd.isna(gens.at["s2 CCGT", attr])
        assert gens.loc[gens.carrier == "hydro", attr].isna().all()


def test_resource_region_thermal_excludes_remote():
    """Remote contracted units (``R `` prefix, ``region_level = external``) stay out of the pre-pass."""
    n = unit_network()
    n.add(
        "Generator",
        "R remote CCGT",
        bus="s2",
        carrier="CCGT",
        p_nom=50.0,
        build_year=2000,
        region_level=LEVEL_EXTERNAL,
        resource_region="",
        cf_source="",
    )
    nc = cluster_with(n, "1", {"existing": {"thermal": "resource_region"}})
    ccgt = nc.generators[nc.generators.carrier == "CCGT"]
    assert set(ccgt.index) == {"s1 CCGT", "s2 CCGT", "R remote CCGT"}
    assert ccgt.at["s2 CCGT", "p_nom"] == pytest.approx(100.0)
    assert ccgt.at["R remote CCGT", "p_nom"] == pytest.approx(50.0)
    assert ccgt.at["R remote CCGT", "region_level"] == LEVEL_EXTERNAL
    assert ccgt.at["R remote CCGT", "resource_region"] == ""


def test_aggregate_rows_by_bus_carrier_keeps_time_series_and_other_rows():
    n = unit_network()
    n.generators_t.p_max_pu["U1"] = 0.9
    n.generators_t.p_max_pu["U2"] = 0.6
    solar_before = n.generators_t.p_max_pu["s1 solar"].copy()
    aggregate_rows_by_bus_carrier(n, "Generator", {"CCGT"}, STRATEGIES["generators"])
    assert {"U1", "U2", "U3"}.isdisjoint(n.generators.index)
    # capacity-weighted p_max_pu: (400 * 0.9 + 200 * 0.6) / 600
    assert n.generators_t.p_max_pu["s1 CCGT"].iloc[0] == pytest.approx(0.8)
    pd.testing.assert_series_equal(n.generators_t.p_max_pu["s1 solar"], solar_before)


# --------------------------------------------------------------------------- storage


def test_storage_base_mixed():
    """``existing.storage: base`` keeps units; a storage carrier overridden to ``cluster`` is merged."""
    n = unit_network()
    nc = cluster_with(n, "1", {"existing": {"storage": "base"}, "overrides": {"battery": {"existing": "cluster"}}})
    su = nc.storage_units
    assert set(su.index) == {"c1 battery", "2001"}
    assert su.at["c1 battery", "p_nom"] == pytest.approx(50.0)
    assert su.at["c1 battery", "region_level"] == LEVEL_CLUSTER
    assert su.at["2001", "resource_region"] == "s3"
    assert su.at["2001", "region_level"] == LEVEL_SIMPL


def test_storage_resource_region_merges_per_simpl_bus():
    n = unit_network()
    n.add("StorageUnit", "1003_B1", bus="s1", carrier="battery", p_nom=5.0, max_hours=4.0, build_year=2022)
    nc = cluster_with(n, "1", {"existing": {"storage": "resource_region"}})
    su = nc.storage_units
    assert set(su.index) == {"s1 battery", "s2 battery", "s3 PHS"}
    assert su.at["s1 battery", "p_nom"] == pytest.approx(25.0)
    assert su.resource_region.to_dict() == {"s1 battery": "s1", "s2 battery": "s2", "s3 PHS": "s3"}


# --------------------------------------------------------------------------- bus count


def test_all_with_a_cluster_level_block_merges_per_bus():
    """``all`` with a block that merges thermal keeps the buses and merges per bus (#965 path)."""
    nc = cluster_with(unit_network(), "all", {"existing": {"thermal": "cluster", "storage": "base"}})
    ccgt = nc.generators[nc.generators.carrier == "CCGT"]
    assert set(ccgt.index) == {"s1 CCGT", "s2 CCGT"}
    assert ccgt.at["s1 CCGT", "p_nom"] == pytest.approx(600.0)
    assert (ccgt.region_level == LEVEL_CLUSTER).all()
    assert set(nc.storage_units.index) == {"1001_B1", "1002_B1", "2001"}
    assert list(nc.buses.index) == SIMPL_BUSES


def test_post_aggregate_merges_cluster_level_carriers_on_a_clustered_network():
    n = unit_network()
    resolution = resolve_resolution("all", {"existing": {"thermal": "cluster", "storage": "base"}})
    plan = prepare_resolution(n, resolution, RENEWABLES, STRATEGIES)
    clustering = pypsa.clustering.spatial.Clustering(n, n.buses.index.to_series(), n.lines.index.to_series())
    post_aggregate_cluster_level(clustering.n, plan, plan.cluster_generators, STRATEGIES, generators=True, storage=True)
    ccgt = clustering.n.generators[clustering.n.generators.carrier == "CCGT"]
    assert set(ccgt.index) == {"s1 CCGT", "s2 CCGT"}
    assert ccgt.at["s1 CCGT", "p_nom"] == pytest.approx(600.0)
    assert (ccgt.region_level == LEVEL_CLUSTER).all()
    assert set(clustering.n.storage_units.index) == {"1001_B1", "1002_B1", "2001"}  # storage base


# --------------------------------------------------------------------------- n.meta check


def _add_extra_components_snakemake(network_path, clusters, block=None):
    from types import SimpleNamespace

    return SimpleNamespace(
        input=SimpleNamespace(network=str(network_path)),
        wildcards=SimpleNamespace(clusters=clusters),
        params=SimpleNamespace(resolution=block, exclude_carriers=[]),
    )


@pytest.mark.parametrize(
    "stored,expected_message",
    [
        ({"existing": {"thermal": "base"}}, "was clustered with clustering.resolution"),
        (None, "carries no meta['clustering_resolution']"),
    ],
)
def test_add_extra_components_rejects_stale_meta(tmp_path, stored, expected_message):
    """A network clustered under another block (or before the block existed) is refused before any work."""
    import add_extra_components as aec

    n = cluster_with(unit_network(), "1")
    if stored is None:
        n.meta = {}
    else:
        n.meta = {"clustering_resolution": resolve_resolution("1", stored).to_dict()}
    path = tmp_path / "elec_s3_c1.nc"
    n.export_to_netcdf(path)

    with pytest.raises(ValueError, match=re.escape(expected_message)):
        aec.main(_add_extra_components_snakemake(path, "1"))


def test_resolved_block_survives_netcdf_and_passes_the_check(tmp_path):
    from clustering_resolution import check_network_resolution

    n = cluster_with(unit_network(), "1")
    n.meta = {"clustering_resolution": resolve_resolution("1", None).to_dict()}
    path = tmp_path / "elec_s3_c1.nc"
    n.export_to_netcdf(path)
    stored = check_network_resolution(pypsa.Network(path).meta, resolve_resolution("1", {}), "test")
    assert stored == resolve_resolution("1", None).to_dict()
    with pytest.raises(ValueError):
        check_network_resolution(pypsa.Network(path).meta, resolve_resolution("1m", None), "test")
