"""Resource-quality simpl clustering: weights, allocation, HAC partition, end to end.

Toy inputs only: a 2 x 20-bus population network for the golden busmap, small
tables for the weights and the allocation, and square-polygon lattices for the
HAC contiguity and bridging checks.
"""

import itertools
import os
import sys
import warnings
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pypsa
import pytest
from shapely.geometry import box
from shapely.ops import unary_union

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(os.path.dirname(__file__))

import yaml
from build_substation_resource_potential import substation_adjacency, substation_table
from cluster_network import apply_focus_weights, normed
from cluster_simpl import build_resource_busmap, select_simpl_path
from resource_clustering import (
    adjacency_matrix,
    allocate_regions,
    busmap_by_feature_kmeans,
    busmap_by_hac,
    canonical_labels,
    carrier_shares,
    hac_features,
    kmeans_features,
    read_cf_steps,
    resource_bus_weights,
    write_cf_steps,
)
from simpl_toy import population_busmap, population_distribution, qp_solver
from simpl_weighting_config import resource_carriers

pytestmark = pytest.mark.fast

FIXTURES = Path(__file__).parent / "fixtures"
CONFIG_DIR = Path(__file__).resolve().parents[2] / "repo_data" / "config"


# ---------------------------------------------------------------- test 1: population path unchanged


@pytest.fixture(scope="module")
def solver():
    name = qp_solver()
    if name is None:
        pytest.skip("no linopy solver for distribute_clusters' integer QP (gurobi, scip, ...)")
    return name


def test_population_busmap_matches_golden(solver):
    """Golden recorded on develop before cluster_network/cluster_simpl were edited (population path unchanged)."""
    golden = pd.read_csv(FIXTURES / "simpl_population_busmap.csv", index_col=0, dtype=str).iloc[:, 0]
    busmap = population_busmap(6, solver)
    pd.testing.assert_series_equal(busmap, golden.rename(busmap.name).sort_index(), check_names=False)


def test_distribute_clusters_matches_golden_with_and_without_focus_weights(solver):
    golden = pd.read_csv(FIXTURES / "simpl_population_distribution.csv", dtype=str)
    golden = golden.set_index(["country", "sub_network"]).astype(int)
    no_focus = population_distribution(None, solver)
    focus = population_distribution({"06001": 0.3}, solver)
    assert no_focus.to_dict() == golden["no_focus"].to_dict()
    assert focus.to_dict() == golden["focus_06001_0.3"].to_dict()


def _original_inline_focus_weights(factors, focus_weights):
    """Verbatim copy of distribute_clusters' focus-weights block before the extraction."""
    total_focus = sum(list(focus_weights.values()))
    assert total_focus <= 1.0, "The sum of focus weights must be less than or equal to 1."
    for country, weight in focus_weights.items():
        factors[country] = weight / len(factors[country])
    remainder = [c not in focus_weights.keys() for c in factors.index.get_level_values("country")]
    factors[remainder] = factors.loc[remainder].pipe(normed) * (1 - total_focus)
    return factors


@pytest.mark.parametrize("focus", [{"A": 0.3}, {"A": 0.2, "C": 0.5}, {}])
def test_apply_focus_weights_is_bit_identical_to_the_inline_block(focus):
    idx = pd.MultiIndex.from_tuples([("A", "0"), ("A", "1"), ("B", "2"), ("C", "3")], names=["country", "sub_network"])
    factors = pd.Series([0.1, 0.2, 0.3, 0.4], index=idx)
    expected = _original_inline_focus_weights(factors.copy(), focus)
    got = apply_focus_weights(factors.copy(), focus)
    pd.testing.assert_series_equal(got, expected, check_exact=True)


def test_no_shipped_config_sets_resource():
    setting = {}
    for path in sorted(CONFIG_DIR.glob("*.yaml")):
        cfg = yaml.safe_load(path.read_text()) or {}
        strategy = ((cfg.get("clustering") or {}).get("simplify_network") or {}).get("weighting_strategy")
        setting[path.name] = strategy
    assert {name for name, s in setting.items() if s == "resource"} == set()
    assert setting["config.default.yaml"] == "demand-capacity"


# ---------------------------------------------------------------- test 2: allocation


def _brute_force(factors, n_clusters, upper):
    f = (factors / factors.sum()).to_numpy()
    best, best_cost = None, np.inf
    ranges = [range(1, int(u) + 1) for u in upper]
    for combo in itertools.product(*ranges):
        if sum(combo) != n_clusters:
            continue
        cost = float(((np.array(combo) - f * n_clusters) ** 2).sum())
        if cost < best_cost - 1e-12:
            best, best_cost = combo, cost
    return np.array(best), best_cost


@pytest.mark.parametrize("seed", range(12))
def test_allocate_regions_is_the_brute_force_optimum(seed):
    rng = np.random.default_rng(seed)
    idx = pd.Index(["g0", "g1", "g2"])
    factors = pd.Series(rng.uniform(0.01, 1, 3), index=idx)
    upper = pd.Series(rng.integers(1, 5, 3), index=idx)
    for n_clusters in range(3, min(8, int(upper.sum())) + 1):
        alloc = allocate_regions(factors, n_clusters, upper)
        _, best_cost = _brute_force(factors, n_clusters, upper)
        f = (factors / factors.sum()).to_numpy()
        cost = float(((alloc.to_numpy() - f * n_clusters) ** 2).sum())
        assert cost == pytest.approx(best_cost, abs=1e-12)
        assert alloc.sum() == n_clusters
        assert (alloc >= 1).all()
        assert (alloc <= upper).all()


def test_allocate_regions_floor_bounds_and_ties():
    idx = pd.Index(["a", "b", "c"])
    # all weight on a, but a is capped at 2 and every group keeps one region
    alloc = allocate_regions(pd.Series([1.0, 0.0, 0.0], index=idx), 5, pd.Series([2, 5, 5], index=idx))
    assert alloc.to_dict()["a"] == 2
    assert alloc.sum() == 5
    assert (alloc >= 1).all()
    # equal factors: the extra region goes to the first group in sorted order, every time
    eq = pd.Series([1.0, 1.0, 1.0], index=pd.Index(["c", "a", "b"]))
    ub = pd.Series([3, 3, 3], index=eq.index)
    first = allocate_regions(eq, 4, ub)
    assert first.to_dict() == {"a": 2, "b": 1, "c": 1}
    assert allocate_regions(eq, 4, ub).equals(first)
    with pytest.raises(AssertionError):
        allocate_regions(eq, 2, ub)
    with pytest.raises(AssertionError):
        allocate_regions(eq, 10, ub)


# ---------------------------------------------------------------- tests 3, 3b, 7: weights


def _resource_table(groups: dict[str, int], energy: dict[str, dict[str, float]], coastal=()) -> pd.DataFrame:
    """Substations per group with energy per carrier spread equally over the group's substations."""
    rows = []
    for g, size in groups.items():
        for i in range(size):
            rows.append({"sub_id": f"{g}{i}", "country": g, "sub_network": "0", "load_weight": 1.0})
    t = pd.DataFrame(rows).set_index("sub_id")
    t["coastal"] = t.index.isin(list(coastal))
    for c, per_group in energy.items():
        e = pd.Series(0.0, index=t.index)
        for g, total in per_group.items():
            members = t.index[t["country"] == g]
            if c.startswith("offwind"):
                members = members[members.isin(list(coastal))]
            e[members] = total / len(members)
        t[f"energy_{c}_mwh"] = e
        t[f"share_{c}"] = e / e.sum()
    return t


def _alloc(table, w, n_clusters):
    factors = w.groupby(table["country"]).sum()
    upper = table.groupby("country").size()
    return allocate_regions(factors, n_clusters, upper)


def test_equal_carrier_weighting_gives_the_wind_group_regions():
    t = _resource_table({"S": 10, "W": 10}, {"solar": {"S": 9.0}, "onwind": {"W": 1.0}})
    unweighted = sum(t[f"energy_{c}_mwh"] for c in ("solar", "onwind"))
    assert _alloc(t, unweighted / unweighted.sum(), 10)["W"] == 1
    w = resource_bus_weights(t, t["load_weight"], ["onwind", "solar"], resource_share=1.0, offshore_share=0.2)
    assert w.sum() == pytest.approx(1.0)
    assert _alloc(t, w, 10)["W"] >= 4


def test_offshore_share_fixes_the_offshore_weight():
    t = _resource_table(
        {"S": 10, "W": 10, "O": 5},
        {"solar": {"S": 9.0}, "onwind": {"W": 1.0}, "offwind_floating": {"O": 0.5}},
        coastal=("O0", "O1"),
    )
    carriers = ["onwind", "offwind_floating", "solar"]
    a = carrier_shares(carriers, 0.2)
    assert a.to_dict() == pytest.approx({"onwind": 0.4, "offwind_floating": 0.2, "solar": 0.4}, abs=1e-12)
    w = resource_bus_weights(t, t["load_weight"], carriers, resource_share=1.0, offshore_share=0.2)
    by_group = w.groupby(t["country"]).sum()
    assert by_group["O"] == pytest.approx(0.2, abs=1e-12)
    assert by_group["S"] == pytest.approx(0.4, abs=1e-12)
    assert by_group["W"] == pytest.approx(0.4, abs=1e-12)
    alloc = _alloc(t, w, 10)
    assert alloc["O"] == 2  # targets 4 / 4 / 2
    assert alloc.to_dict() == allocate_regions(by_group, 10, t.groupby("country").size()).to_dict()

    third = resource_bus_weights(t, t["load_weight"], carriers, resource_share=1.0, offshore_share=1 / 3)
    equal = sum(t[f"share_{c}"] for c in carriers) / 3
    np.testing.assert_allclose(third.to_numpy(), equal.to_numpy(), rtol=0, atol=1e-15)


def test_resource_share_blends_population():
    t = _resource_table({"S": 2, "W": 2}, {"solar": {"S": 1.0}, "onwind": {"W": 1.0}})
    t["load_weight"] = [1.0, 1.0, 0.0, 2.0]
    w = resource_bus_weights(t, t["load_weight"], ["solar", "onwind"], resource_share=0.8, offshore_share=0.2)
    expected = 0.8 * (0.5 * t["share_solar"] + 0.5 * t["share_onwind"]) + 0.2 * t["load_weight"] / 4.0
    np.testing.assert_allclose(w.to_numpy(), expected.to_numpy(), atol=1e-15)


def _carrier_toy():
    """Groups A and B hold all solar and onwind energy; K (coastal) holds the only offshore cells."""
    buses = pd.DataFrame(
        {
            "country": ["A"] * 5 + ["B"] * 5 + ["K"] * 5,
            "sub_network": "0",
            "x_km": np.arange(15.0),
            "y_km": 0.0,
            "load_weight": 1.0,
        },
        index=[f"{g}{i}" for g in "ABK" for i in range(5)],
    )
    buses["coastal"] = buses.index.isin(["K0", "K1"])
    caps = {
        "onwind": pd.Series([10.0] * 5 + [30.0] * 5 + [0.0] * 5, index=buses.index),
        "solar": pd.Series([20.0] * 5 + [5.0] * 5 + [0.0] * 5, index=buses.index),
        "offwind_floating": pd.Series(0.0, index=buses.index).where(~buses["coastal"], 50.0),
    }
    annual = pd.DataFrame({"onwind": 0.3, "solar": 0.25, "offwind_floating": np.nan}, index=buses.index)
    annual.loc[["K0", "K1"], "offwind_floating"] = [0.45, 0.4]
    basis = pd.DataFrame({"onwind": "avail", "solar": "avail", "offwind_floating": "none"}, index=buses.index)
    basis.loc[["K0", "K1"], "offwind_floating"] = "avail"
    return buses, caps, annual, basis


@pytest.mark.parametrize(
    "renewables,offshore_share,k_regions",
    [
        (["onwind", "offwind_floating", "solar", "hydro"], 1 / 3, ">=3"),  # equal carriers: K factor 1/3
        (["onwind", "offwind_floating", "solar", "hydro"], 0.2, 2),  # spec section 0: offshore fixed at 0.2
        (["onwind", "solar", "hydro"], 0.2, 1),  # offwind_floating dropped: K back to its floor
    ],
)
def test_offshore_carrier_gets_its_share(renewables, offshore_share, k_regions):
    carriers = resource_carriers({"electricity": {"renewable_carriers": renewables}})
    assert carriers == [c for c in renewables if c != "hydro"]
    buses, caps, annual, basis = _carrier_toy()
    t = substation_table(buses, caps, annual[carriers], basis[carriers], carriers)
    if "offwind_floating" in carriers:
        assert t["share_offwind_floating"].sum() == pytest.approx(1.0)
        assert t.loc[t["coastal"], "share_offwind_floating"].sum() == pytest.approx(1.0)
        assert t["cf_offwind_floating"].isna().sum() == 13
    w = resource_bus_weights(t, t["load_weight"], carriers, resource_share=1.0, offshore_share=offshore_share)
    factor_k = w[t["country"] == "K"].sum()
    alloc = _alloc(t, w, 9)
    if k_regions == ">=3":
        assert factor_k >= 1 / 3 - 1e-12
        assert alloc["K"] >= 3
    else:
        assert alloc["K"] == k_regions
    assert alloc["K"] <= 5


def test_carrier_order_follows_the_config():
    cfg = {"electricity": {"renewable_carriers": ["solar", "hydro", "offwind_floating", "onwind"]}}
    assert resource_carriers(cfg) == ["solar", "offwind_floating", "onwind"]


# ---------------------------------------------------------------- test 7b: offshore imputation


def test_hac_features_imputes_the_coastal_mean_profile():
    ids = pd.Index(["1", "2", "3", "4", "5"])
    rng = np.random.default_rng(0)
    onwind = pd.DataFrame(rng.uniform(0, 0.5, (5, 6)), index=ids)
    coastal = pd.DataFrame(rng.uniform(0.2, 0.7, (2, 6)), index=["1", "2"])
    feats = hac_features({"onwind": onwind, "offwind_floating": coastal}, ids)
    off = feats[:, 6:]
    # z-score scalars come from the coastal rows only
    mu, sd = coastal.to_numpy().mean(), coastal.to_numpy().std()
    np.testing.assert_allclose(off[:2], (coastal.to_numpy() - mu) / sd)
    # inland rows are identical on the offshore block
    assert np.abs(off[2:] - off[2]).max() == 0.0
    # a coastal row's distance to an inland row is its deviation from the coastal-mean profile
    mean_z = (coastal.to_numpy().mean(axis=0) - mu) / sd
    np.testing.assert_allclose(np.linalg.norm(off[0] - off[3]), np.linalg.norm(off[0] - mean_z))
    # the onshore block is the plain standardisation
    on = onwind.to_numpy()
    np.testing.assert_allclose(feats[:, :6], (on - on.mean()) / on.std())


def test_hac_features_names_nan_profiles():
    ids = pd.Index(["1", "2", "3"])
    onwind = pd.DataFrame(np.random.default_rng(0).uniform(0, 0.5, (3, 4)), index=ids)
    onwind.iloc[1, 2] = np.nan
    with pytest.raises(ValueError, match=r"'onwind' has NaN or infinite values for 1 of 3 substations.*'2'"):
        hac_features({"onwind": onwind}, ids)
    with pytest.raises(ValueError, match="zero variance"):
        hac_features({"solar": pd.DataFrame(0.25, index=ids, columns=range(4))}, ids)


# ---------------------------------------------------------------- lattices for tests 4-6, 8


SIDE = 10_000.0  # m


def _lattice(n_rows, n_cols, brick=True, island=None, group=None):
    """Square cells (EPSG:5070) in a running-bond layout, so touching cells share an edge segment."""
    cells, names = [], []
    for r in range(n_rows):
        for c in range(n_cols):
            x0 = c * SIDE + (SIDE / 2 if brick and r % 2 else 0.0)
            cells.append(box(x0, r * SIDE, x0 + SIDE, (r + 1) * SIDE))
            names.append(str(r * n_cols + c))
    if island is not None:
        cells.append(box(*island))
        names.append(str(len(names)))
    regions = gpd.GeoDataFrame({"name": names}, geometry=cells, crs=5070)
    centroids = regions.geometry.centroid.to_crs(4326)
    n = pypsa.Network()
    n.add("Bus", names, x=centroids.x.to_numpy(), y=centroids.y.to_numpy(), carrier="AC")
    n.buses["country"] = "A" if group is None else group
    n.buses["sub_network"] = "0"
    return regions.to_crs(4326), n


def _daily_profiles(n_ids, base_shift, seasonal):
    t = np.arange(365)
    return np.array([0.3 + base_shift[i] + seasonal[i] * np.sin(2 * np.pi * t / 365) for i in range(n_ids)])


def _lattice_features():
    rows = cols = 6
    regions, n = _lattice(rows, cols)
    ids = pd.Index(regions["name"])
    r = np.repeat(np.arange(rows), cols)
    c = np.tile(np.arange(cols), rows)
    gradient = 0.01 * (r + c)
    seasonal = np.full(len(ids), 0.05)
    patch_a, patch_b = ["0", "1"], ["34", "35"]
    patch = ids.isin(patch_a + patch_b)
    gradient[patch] = 0.25
    seasonal[patch] = -0.2
    onwind = pd.DataFrame(_daily_profiles(len(ids), gradient, seasonal), index=ids)
    solar = pd.DataFrame(_daily_profiles(len(ids), 0.001 * (r - c), np.full(len(ids), 0.1)), index=ids)
    feats = hac_features({"solar": solar, "onwind": onwind}, ids)
    return regions, n, ids, feats, patch_a, patch_b


def test_hac_regions_are_contiguous_and_keep_separated_patches_apart():
    regions, n, ids, feats, patch_a, patch_b = _lattice_features()
    edges = substation_adjacency(regions, n, "polygon", 1000.0)
    assert set(edges["kind"]) == {"polygon"}
    groups = pd.Series("A0", index=ids)
    k = pd.Series({"A0": 6})
    busmap = busmap_by_hac(feats, ids, groups, k, adjacency_matrix(edges, ids))
    assert busmap.nunique() == 6
    shapes = regions.set_index("name").to_crs(5070).geometry
    for _, members in busmap.groupby(busmap):
        # 1 m buffer: the 5070 -> 4326 -> 5070 round trip leaves sub-metre gaps on shared edges
        union = unary_union([g.buffer(1.0) for g in shapes[members.index]])
        assert union.geom_type == "Polygon"
    assert busmap[patch_a[0]] != busmap[patch_b[0]]

    # control: without connectivity Ward merges the identical patches first
    free = busmap_by_hac(feats, ids, groups, k, None)
    assert free[patch_a[0]] == free[patch_b[0]]


# ---------------------------------------------------------------- test 5: bridging


def test_island_gets_one_bridge_to_its_nearest_substation():
    island = (2 * SIDE + 5_000, SIDE + 2_000, 3 * SIDE + 5_000, 2 * SIDE + 2_000)  # 5 km east of cell "3"
    regions, n = _lattice(2, 2, brick=False, island=island)
    edges = substation_adjacency(regions, n, "polygon", 1000.0)
    bridges = edges[edges["kind"] == "bridge"]
    assert len(bridges) == 1
    assert set(bridges.iloc[0][["sub_a", "sub_b"]]) == {"3", "4"}
    assert bridges.iloc[0]["distance_km"] == pytest.approx(15.0, rel=1e-2)  # centroid to centroid

    ids = pd.Index(regions["name"])
    feats = np.random.default_rng(0).normal(size=(len(ids), 4))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        busmap = busmap_by_hac(
            feats, ids, pd.Series("A0", index=ids), pd.Series({"A0": 2}), adjacency_matrix(edges, ids)
        )
    assert busmap.nunique() == 2


def test_disconnected_group_without_bridge_raises():
    regions, _n = _lattice(1, 3, brick=False)
    ids = pd.Index(regions["name"])
    edges = pd.DataFrame({"sub_a": ["0"], "sub_b": ["1"]})  # "2" cut off: a stale adjacency
    with pytest.raises(ValueError, match="components"):
        busmap_by_hac(np.eye(3), ids, pd.Series("A0", index=ids), pd.Series({"A0": 2}), adjacency_matrix(edges, ids))


# ---------------------------------------------------------------- test 6: determinism


def test_hac_busmap_is_deterministic_and_order_free():
    regions, n, ids, feats, *_ = _lattice_features()
    edges = substation_adjacency(regions, n, "polygon", 1000.0)
    groups = pd.Series("p0601", index=ids)
    k = pd.Series({"p0601": 5})
    first = busmap_by_hac(feats, ids, groups, k, adjacency_matrix(edges, ids))
    second = busmap_by_hac(feats, ids, groups, k, adjacency_matrix(edges, ids))
    assert first.equals(second)

    rev = ids[::-1]
    reversed_map = busmap_by_hac(feats[::-1], rev, groups[rev], k, adjacency_matrix(edges.iloc[::-1], rev))
    assert reversed_map.reindex(ids).equals(first)

    assert set(first) == {f"p0601 {i}" for i in range(5)}
    smallest = first.groupby(first).apply(lambda s: min(int(i) for i in s.index))
    assert list(smallest.sort_values().index) == [f"p0601 {i}" for i in range(5)]


def test_canonical_labels_rank_by_smallest_member():
    assert list(canonical_labels([7, 7, 3, 3, 9], pd.Index(["10", "2", "5", "30", "1"]))) == [1, 1, 2, 2, 0]


# ---------------------------------------------------------------- test 8: edge cases


def test_k_one_and_k_group_size():
    regions, n = _lattice(2, 2, brick=False)
    ids = pd.Index(regions["name"])
    edges = substation_adjacency(regions, n, "polygon", 1000.0)
    adj = adjacency_matrix(edges, ids)
    feats = np.random.default_rng(1).normal(size=(4, 3))
    groups = pd.Series("G", index=ids)
    one = busmap_by_hac(feats, ids, groups, pd.Series({"G": 1}), adj)
    assert set(one) == {"G 0"}
    every = busmap_by_hac(feats, ids, groups, pd.Series({"G": 4}), adj)
    assert every.to_dict() == {"0": "G 0", "1": "G 1", "2": "G 2", "3": "G 3"}
    with pytest.raises(ValueError):
        busmap_by_hac(feats, ids, groups, pd.Series({"G": 5}), adj)


# ---------------------------------------------------------------- test 9: k-means alternative


def test_kmeans_feature_scale_switches_between_space_and_resource():
    ids = [str(i) for i in range(12)]
    rows, cols = np.divmod(np.arange(12), 6)
    cf = np.where((rows + cols) % 2 == 0, 0.15, 0.30)
    table = pd.DataFrame({"x_km": cols * 10.0, "y_km": rows * 10.0, "cf_onwind": cf}, index=ids)
    w = pd.Series(1.0, index=ids)
    spatial = busmap_by_feature_kmeans(kmeans_features(table, ["onwind"], 0.0), w, 2)
    by_cf = busmap_by_feature_kmeans(kmeans_features(table, ["onwind"], 50.0), w, 2)
    # spatial: the two halves (x < 30 km and x >= 30 km), each holding both CF levels
    assert (spatial.to_numpy() == (cols >= 3).astype(int)).all()
    assert all(len(set(cf[spatial.to_numpy() == k])) == 2 for k in (0, 1))
    # resource: one cluster per CF level; "0" (cf 0.15) carries label 0
    assert (by_cf.to_numpy() == (cf == 0.30).astype(int)).all()


# ---------------------------------------------------------------- end-to-end resource busmap


def _resource_case():
    """Two 8-substation groups on a lattice, the onwind-rich group second; rule outputs as frames."""
    regions, n = _lattice(4, 4, brick=True)
    n.buses["country"] = ["p1"] * 8 + ["p2"] * 8
    n.buses["load_weight"] = 1.0
    ids = pd.Index(regions["name"])
    n.determine_network_topology()  # no lines: one sub_network per bus
    n.add("Line", [f"l{i}" for i in range(7)], bus0=ids[:7], bus1=ids[1:8], x=0.1, s_nom=1.0)
    n.add("Line", [f"m{i}" for i in range(7)], bus0=ids[8:15], bus1=ids[9:16], x=0.1, s_nom=1.0)
    n.determine_network_topology()
    rng = np.random.default_rng(3)
    table = pd.DataFrame(
        {
            "country": n.buses["country"].to_numpy(),
            "sub_network": n.buses["sub_network"].to_numpy(),
            "x_km": rng.uniform(0, 1, 16),
            "y_km": rng.uniform(0, 1, 16),
            "load_weight": 1.0,
            "coastal": False,
        },
        index=ids,
    )
    for c, scale in (("solar", 1.0), ("onwind", 3.0)):
        e = pd.Series(rng.uniform(0, 1, 16), index=ids) * (np.arange(16) >= 8) * scale + 0.01
        table[f"share_{c}"] = e / e.sum()
        table[f"cf_{c}"] = rng.uniform(0.1, 0.4, 16)
    steps = rng.uniform(0, 0.6, (16, 365)).astype(np.float32)
    cf_steps = {c: pd.DataFrame(steps, index=ids) for c in ("solar", "onwind")}
    edges = substation_adjacency(regions, n, "polygon", 1000.0)
    return regions, n, table, cf_steps, edges


def test_build_resource_busmap_end_to_end():
    _regions, n, table, cf_steps, edges = _resource_case()
    busmap = build_resource_busmap(n, table, cf_steps, edges, {"resource_share": 1.0}, ["solar", "onwind"], 6)
    assert busmap.nunique() == 6
    assert busmap.index.equals(n.buses.index)
    prefix = (n.buses["country"] + n.buses["sub_network"]).to_numpy()
    assert (busmap.str.split(" ").str[0].to_numpy() == prefix).all()  # regions never cross a group
    regions_per_group = busmap.groupby(prefix).nunique()
    poor, rich = prefix[0], prefix[-1]
    assert regions_per_group[rich] > regions_per_group[poor]  # the resource-rich group gets more regions

    stale = table.drop(index="0")
    with pytest.raises(ValueError, match="another elec_b"):
        build_resource_busmap(n, stale, cf_steps, edges, {}, ["solar", "onwind"], 6)
    with pytest.raises(ValueError, match="lack carriers"):
        build_resource_busmap(n, table, cf_steps, edges, {}, ["solar", "onwind", "offwind_floating"], 6)
    no_onwind_cf = {"solar": cf_steps["solar"]}
    with pytest.raises(ValueError, match="lack carriers"):
        build_resource_busmap(n, table, no_onwind_cf, edges, {}, ["solar", "onwind"], 6)


@pytest.mark.parametrize("partition", ["hac", "kmeans"])
def test_offshore_carrier_without_energy_is_left_out(partition):
    """An inland footprint: offwind_floating has zero share and no CF; the busmap is the one without it."""
    _regions, n, table, cf_steps, edges = _resource_case()
    table["share_offwind_floating"] = 0.0
    table["cf_offwind_floating"] = np.nan
    rw = {"resource_share": 0.8, "offshore_share": 0.1, "partition": partition, "cf_feature_km": 0}
    with_off = build_resource_busmap(n, table, cf_steps, edges, rw, ["solar", "onwind", "offwind_floating"], 6)
    without = build_resource_busmap(n, table, cf_steps, edges, rw, ["solar", "onwind"], 6)
    pd.testing.assert_series_equal(with_off, without)
    no_energy = table.assign(share_solar=0.0, share_onwind=0.0)
    with pytest.raises(ValueError, match="no clustering carrier has potential energy"):
        build_resource_busmap(n, no_energy, cf_steps, edges, rw, ["solar", "onwind", "offwind_floating"], 6)


def test_cf_steps_file_round_trip(tmp_path):
    rng = np.random.default_rng(2)
    onwind = rng.uniform(0, 1, (3, 365))
    path = tmp_path / "cf.nc"
    write_cf_steps(path, "onwind", ["10", "2", "3"], onwind, append=False)
    write_cf_steps(path, "offwind_floating", ["2"], rng.uniform(0, 1, (1, 365)), append=True)
    back = read_cf_steps(path, ["onwind", "offwind_floating", "solar"])
    assert list(back) == ["onwind", "offwind_floating"]  # solar has no variable
    assert back["onwind"].index.tolist() == ["10", "2", "3"]  # sorted as strings
    assert back["onwind"].dtypes.unique().tolist() == [np.float32]
    np.testing.assert_array_equal(back["onwind"].loc[["10", "2", "3"]].to_numpy(), onwind.astype(np.float32))
    assert back["offwind_floating"].shape == (1, 365)
    write_cf_steps(path, "solar", ["1"], np.zeros((1, 8760)), append=False)  # a new file, hourly
    assert list(read_cf_steps(path, ["onwind", "solar"])) == ["solar"]


# ---------------------------------------------------------------- cluster_simpl dispatch


@pytest.mark.parametrize(
    "simpl,strategy,path",
    [
        ("6", "resource", "resource"),
        ("6", "population", "kmeans"),
        ("6", "demand-capacity", "kmeans"),
        ("6", None, "kmeans"),
        ("county", "resource", "county"),
        ("", "resource", "identity"),
        ("county", "population", "county"),
    ],
)
def test_select_simpl_path(simpl, strategy, path):
    block = {"algorithm": "kmeans"} if strategy is None else {"algorithm": "kmeans", "weighting_strategy": strategy}
    assert select_simpl_path(simpl, block) == path


def _run_cluster_simpl(tmp_path, strategy, solver_name="highs"):
    """Run cluster_simpl.py's __main__ on the lattice case; return the busmap it writes."""
    import runpy
    from types import SimpleNamespace

    regions, n, table, cf_steps, edges = _resource_case()
    n.buses["v_nom"] = 230.0
    n.buses["Pd"] = n.buses["load_weight"]
    n.buses["LAF_state"] = 1.0 / len(n.buses)
    n.buses["rec_trading_zone"] = "CA"
    n.buses["original_reeds_zone"] = n.buses["country"]
    n.lines["length"] = 10.0
    n.add("Carrier", "AC")
    d = tmp_path / strategy
    d.mkdir()
    paths = {
        "network": d / "elec_b.nc",
        "regions_onshore": d / "regions_onshore.geojson",
        "regions_offshore": d / "regions_offshore.geojson",
        "resource_table": d / "table.csv",
        "resource_cf": d / "cf.nc",
        "resource_adjacency": d / "adjacency.csv",
    }
    n.export_to_netcdf(paths["network"])
    regions.to_file(paths["regions_onshore"])
    gpd.GeoDataFrame(geometry=[], crs=4326).to_file(paths["regions_offshore"])
    table.rename_axis("sub_id").to_csv(paths["resource_table"])
    for c, frame in cf_steps.items():
        write_cf_steps(paths["resource_cf"], c, frame.index, frame.to_numpy(), append=c != "solar")
    edges.to_csv(paths["resource_adjacency"], index=False)
    snakemake = SimpleNamespace(
        rule="cluster_resources",
        config={"solving": {"solver": {"name": solver_name}}},
        log={0: d / "cluster.log"},
        input=SimpleNamespace(**paths),
        output=SimpleNamespace(
            network=d / "elec_s6.nc",
            busmap=d / "busmap_s6.csv",
            regions_onshore=d / "regions_onshore_s6.geojson",
            regions_offshore=d / "regions_offshore_s6.geojson",
        ),
        wildcards=SimpleNamespace(simpl="6"),
        params=SimpleNamespace(
            aggregation_strategies={},
            length_factor=1.25,
            focus_weights=None,  # config.default.yaml: focus_weights: null
            simplify_network={
                "algorithm": "kmeans",
                "weighting_strategy": strategy,
                "resource_weighting": {"resource_share": 1.0},
            },
            resource_carriers=["solar", "onwind"] if strategy == "resource" else [],
        ),
    )
    scripts = Path(__file__).resolve().parents[1]
    runpy.run_path(str(scripts / "cluster_simpl.py"), init_globals={"snakemake": snakemake}, run_name="__main__")
    busmap = pd.read_csv(snakemake.output.busmap, dtype=str).set_index("sub_id")["cluster_bus"]
    return busmap, (n, table, cf_steps, edges)


def test_cluster_simpl_script_takes_the_resource_path(tmp_path):
    busmap, (n, table, cf_steps, edges) = _run_cluster_simpl(tmp_path, "resource")
    expected = build_resource_busmap(n, table, cf_steps, edges, {"resource_share": 1.0}, ["solar", "onwind"], 6)
    expected.index = expected.index.astype(str)
    assert busmap.sort_index().to_dict() == expected.astype(str).sort_index().to_dict()


def test_cluster_simpl_script_keeps_the_population_path(tmp_path, solver):
    busmap, (n, *_rest) = _run_cluster_simpl(tmp_path, "population", solver)
    assert busmap.nunique() == 6
    # population k-means ignores the resource tables: with uniform load_weight both groups of
    # 8 substations get 3 regions each, where the resource path gives the onwind-rich group more
    group = (n.buses["country"] + n.buses["sub_network"]).reindex(busmap.index)
    assert busmap.groupby(group).nunique().tolist() == [3, 3]
