"""Resource-quality partition of substations into ``{simpl}`` regions.

Used by ``cluster_simpl.py`` when
``clustering.simplify_network.weighting_strategy: resource``. Inputs come from
rule ``build_substation_resource_potential`` (one row per substation: NREL
``p_nom_max`` and mean CF of the clustering weather year per carrier, the CF series at daily or
hourly steps (:func:`write_cf_steps` / :func:`read_cf_steps`), and an adjacency edge list).
Only the carriers with potential energy in the footprint take part
(:func:`active_carriers`).

Three steps:

1. **Weight** (:func:`resource_bus_weights`). Each carrier's potential energy
   ``E_c`` (MW x mean CF x hours per year) is normalised to its own footprint total. The
   offshore carriers (``offwind*``) together get ``offshore_share`` of it,
   the onshore carriers split the rest equally:
   ``S = sum_c a_c E_c / sum(E_c)``; then ``w = r S + (1 - r) P / sum(P)``.
2. **Allocation** (:func:`allocate_regions`): the exact integer minimiser of
   ``sum_g (n_g - f_g N)^2`` with ``1 <= n_g <= |g|`` and ``sum n_g = N``.
3. **Partition** per ``(country, sub_network)`` group: Ward HAC on the
   standardised CF profiles with a contiguity constraint
   (:func:`busmap_by_hac`, default), or weighted k-means on position plus
   scaled annual CF (:func:`busmap_by_feature_kmeans`).

Labels are ``f"{country}{sub_network} {i}"`` with ``i`` the rank of the
region's smallest member id, so the busmap does not depend on sklearn's label
order.
"""

from __future__ import annotations

import logging
import warnings
from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
import scipy.sparse as sp
import xarray as xr
from scipy.sparse.csgraph import connected_components
from simpl_weighting_config import is_offshore

logger = logging.getLogger(__name__)

#: Fragment of sklearn's warning when a connectivity matrix has several
#: components (it would then complete the graph with feature-space links).
_SKLEARN_COMPONENTS_WARNING = "the number of connected components of the connectivity matrix"


# ---------------------------------------------------------------- ids


def id_sort_key(value) -> tuple:
    """Natural order of substation ids: integers numerically, then strings."""
    s = str(value)
    return (0, int(s), "") if s.isdigit() else (1, 0, s)


def sorted_ids(ids: Sequence) -> pd.Index:
    return pd.Index(sorted((str(i) for i in ids), key=id_sort_key), dtype=object)


# ---------------------------------------------------------------- weight


def carrier_shares(carriers: Sequence[str], offshore_share: float) -> pd.Series:
    """Weight share ``a_c`` per carrier; sums to 1.

    Offshore carriers together get ``offshore_share``, split equally; onshore
    carriers split ``1 - offshore_share`` equally. Without an offshore carrier
    every carrier gets ``1/|C|``; with only offshore carriers they get
    ``1/|C|`` too.
    """
    carriers = list(carriers)
    if not carriers:
        raise ValueError("no clustering carriers")
    offshore = [c for c in carriers if is_offshore(c)]
    onshore = [c for c in carriers if not is_offshore(c)]
    if not offshore or not onshore:
        return pd.Series(1.0 / len(carriers), index=carriers)
    if not 0.0 <= offshore_share < 1.0:
        raise ValueError(f"offshore_share must be in [0, 1), got {offshore_share}")
    return pd.Series(
        {
            c: (offshore_share / len(offshore) if is_offshore(c) else (1.0 - offshore_share) / len(onshore))
            for c in carriers
        },
    )


def resource_bus_weights(
    table: pd.DataFrame,
    load_weight: pd.Series,
    carriers: Sequence[str],
    resource_share: float,
    offshore_share: float,
) -> pd.Series:
    """Per-substation weight ``w = r S + (1 - r) P/sum(P)``; sums to 1.

    ``table`` carries ``share_<c>`` = ``E_c / sum(E_c)`` per carrier (rule
    ``build_substation_resource_potential``); ``load_weight`` is ``P``.
    """
    if not 0.0 <= resource_share <= 1.0:
        raise ValueError(f"resource_share must be in [0, 1], got {resource_share}")
    a = carrier_shares(carriers, offshore_share)
    s = sum(a[c] * table[f"share_{c}"].fillna(0.0).astype(float) for c in a.index)
    w = resource_share * s
    if resource_share < 1.0:
        p = load_weight.reindex(table.index).fillna(0.0).astype(float)
        if p.sum() <= 0:
            raise ValueError("load_weight sums to 0 over the footprint, but resource_share < 1 needs it")
        w = w + (1.0 - resource_share) * p / p.sum()
    return w.rename("weight")


def allocate_regions(factors: pd.Series, n_clusters: int, upper: pd.Series) -> pd.Series:
    """Exact integer minimiser of ``sum_g (n_g - f_g N)^2``, ``1 <= n_g <= upper_g``, ``sum n_g = N``.

    Start every group at 1 and add one region at a time to the group with the
    largest ``f_g N - n_g`` that is still below its bound. The objective is
    separable and convex, so the greedy is exact. Ties go to the first group
    in sorted index order. ``factors`` need not be normalised.
    """
    factors = factors.sort_index()
    upper = upper.reindex(factors.index)
    if upper.isna().any():
        raise ValueError(f"no upper bound for groups {list(upper.index[upper.isna()])}")
    upper = upper.astype(int)
    assert len(factors) <= n_clusters <= int(upper.sum()), (
        f"Number of clusters must be {len(factors)} <= n_clusters <= {int(upper.sum())}; got {n_clusters}."
    )
    total = float(factors.sum())
    target = (factors / total if total > 0 else pd.Series(1.0 / len(factors), index=factors.index)) * n_clusters
    target = target.to_numpy(dtype=float)
    bound = upper.to_numpy()
    n = np.ones(len(factors), dtype=int)
    for _ in range(n_clusters - len(factors)):
        gain = np.where(n < bound, target - n, -np.inf)
        n[int(np.argmax(gain))] += 1  # argmax returns the first maximum
    return pd.Series(n, index=factors.index, name="n_clusters")


def active_carriers(table: pd.DataFrame, carriers: Sequence[str]) -> list[str]:
    """Carriers with potential energy in the footprint (``share_<c>`` sums to > 0), in the order given.

    An offshore carrier on a footprint without offshore regions (an inland
    footprint) has zero energy and share in the substation table and no CF; it
    takes no part in the weight or the partition.
    """
    return [c for c in carriers if float(table[f"share_{c}"].fillna(0.0).sum()) > 0]


# ---------------------------------------------------------------- CF file
#
# The CF output of rule build_substation_resource_potential is a netCDF file
# with one float32 variable ``cf_<carrier>`` per carrier, dims
# ``(sub_id_<carrier>, step)``; the coordinate holds the substation ids that
# have the carrier (all substations for onshore carriers, the coastal ones for
# offshore). A carrier without CF (offshore on an inland footprint) has no variable.


def write_cf_steps(path, carrier: str, ids: Sequence, values: np.ndarray, append: bool) -> None:
    """Write one carrier's ``(n_sub, n_step)`` CF steps to the CF file (``append`` adds to an existing file)."""
    dim = f"sub_id_{carrier}"
    da = xr.DataArray(
        np.asarray(values, dtype=np.float32),
        dims=(dim, "step"),
        coords={dim: np.asarray([str(i) for i in ids], dtype=object)},
    )
    name = f"cf_{carrier}"
    da.to_dataset(name=name).to_netcdf(
        path,
        mode="a" if append else "w",
        encoding={name: {"zlib": True, "complevel": 4}},
    )


def read_cf_steps(path, carriers: Sequence[str]) -> dict[str, pd.DataFrame]:
    """One float32 frame per carrier of ``carriers`` present in the CF file: rows = sub ids (sorted), columns = steps."""
    out = {}
    with xr.open_dataset(path) as ds:
        for c in carriers:
            name = f"cf_{c}"
            if name not in ds:
                continue
            da = ds[name]
            ids = pd.Index([str(i) for i in da[f"sub_id_{c}"].values], dtype=object)
            frame = pd.DataFrame(da.values, index=ids, columns=pd.RangeIndex(da.sizes["step"]))
            out[c] = frame.sort_index()
    return out


# ---------------------------------------------------------------- features


def hac_features(cf_steps: Mapping[str, pd.DataFrame], ids: pd.Index) -> np.ndarray:
    """Ward feature matrix: one standardised CF block per carrier, uniform fixed weights.

    ``cf_steps[c]`` holds the substations that HAVE carrier ``c`` (all for
    onshore carriers, the coastal ones for offshore). Each block is
    ``(D - mean(D)) / std(D)`` with one scalar mean and std per carrier over
    those rows and all steps. Substations without the carrier get the mean
    profile of the rows that have it, standardised with the same scalars, so
    they are mutually identical on that block (footprint-mean imputation).
    """
    ids = pd.Index(ids).astype(str)
    blocks = []
    for c, frame in cf_steps.items():
        frame = frame.copy()
        frame.index = frame.index.astype(str)
        values = frame.to_numpy(dtype=np.float64)
        if values.size == 0:
            raise ValueError(f"no CF rows for carrier {c!r}")
        bad_rows = ~np.isfinite(values).all(axis=1)
        if bad_rows.any():
            raise ValueError(
                f"CF of carrier {c!r} has NaN or infinite values for {int(bad_rows.sum())} of {len(values)} "
                f"substations, e.g. {list(frame.index[bad_rows][:5])}: the capacity-factor input has no finite value "
                "in their cells, which a rebuild does not change. Check the CF file, or cluster with `partition: kmeans`.",
            )
        mu, sd = values.mean(), values.std()
        if not sd > 0:
            raise ValueError(f"CF of carrier {c!r} has zero variance; cannot standardise")
        z = pd.DataFrame((values - mu) / sd, index=frame.index, columns=frame.columns)
        missing = ids.difference(z.index)
        if len(missing):
            if not is_offshore(c):
                logger.warning(f"{len(missing)} substations have no {c} CF; imputing the footprint-mean profile.")
            fill = (values.mean(axis=0) - mu) / sd
            z = pd.concat([z, pd.DataFrame(np.tile(fill, (len(missing), 1)), index=missing, columns=frame.columns)])
        blocks.append(z.reindex(ids).to_numpy())
    return np.hstack(blocks)


def kmeans_features(table: pd.DataFrame, carriers: Sequence[str], cf_feature_km: float) -> pd.DataFrame:
    """``x_km, y_km`` plus ``cf_feature_km * 100 * cf_c`` per carrier (annual-mean CF).

    An offshore carrier's CF is imputed with its footprint mean where a
    substation has no offshore cell (NaN in the table).
    """
    out = table[["x_km", "y_km"]].astype(float).copy()
    for c in carriers:
        cf = table[f"cf_{c}"].astype(float)
        cf = cf.fillna(cf.mean())
        out[f"cf_{c}"] = cf_feature_km * 100.0 * cf
    return out


# ---------------------------------------------------------------- labels


def canonical_labels(labels: Sequence, ids: pd.Index) -> np.ndarray:
    """Relabel clusters 0..k-1 by the rank of each cluster's smallest member id."""
    labels = np.asarray(labels)
    ids = pd.Index(ids).astype(str)
    first = {}
    for lab, i in zip(labels, ids, strict=True):
        key = id_sort_key(i)
        if lab not in first or key < first[lab]:
            first[lab] = key
    order = {lab: rank for rank, lab in enumerate(sorted(first, key=first.__getitem__))}
    return np.array([order[lab] for lab in labels], dtype=int)


# ---------------------------------------------------------------- adjacency


def adjacency_matrix(edges: pd.DataFrame, ids: pd.Index) -> sp.csr_matrix:
    """Symmetric 0/1 adjacency over ``ids`` from an edge list (sub_a, sub_b)."""
    ids = pd.Index(ids).astype(str)
    a = ids.get_indexer(edges["sub_a"].astype(str))
    b = ids.get_indexer(edges["sub_b"].astype(str))
    keep = (a >= 0) & (b >= 0) & (a != b)
    adj = sp.coo_matrix((np.ones(keep.sum(), dtype=np.int8), (a[keep], b[keep])), shape=(len(ids), len(ids)))
    adj = ((adj + adj.T) > 0).astype(np.int8)
    return sp.csr_matrix(adj)


# ---------------------------------------------------------------- partitions


def busmap_by_hac(
    features: np.ndarray,
    ids: pd.Index,
    groups: pd.Series,
    n_per_group: pd.Series,
    adjacency: sp.csr_matrix | None,
) -> pd.Series:
    """Ward HAC per group under a contiguity constraint.

    ``features`` rows and ``adjacency`` rows/columns follow ``ids``; ``groups`` maps
    each id to its label prefix (``f"{country}{sub_network}"``) and
    ``n_per_group`` gives the region count per prefix. Within a group, rows are
    taken in :func:`id_sort_key` order. ``adjacency=None`` drops the
    constraint (test control only). Each group subgraph must be connected; the
    adjacency rule bridges disconnected groups, so a failure means a stale
    adjacency file.
    """
    from sklearn.cluster import AgglomerativeClustering

    ids = pd.Index(ids).astype(str)
    groups = groups.copy()
    groups.index = groups.index.astype(str)
    groups = groups.reindex(ids)
    if groups.isna().any():
        raise ValueError(f"{int(groups.isna().sum())} ids have no group")
    position = pd.Series(np.arange(len(ids)), index=ids)
    out = pd.Series("", index=ids, dtype=object, name="busmap")
    for prefix in sorted(groups.unique()):
        members = sorted_ids(groups.index[groups == prefix])
        k = int(n_per_group[prefix])
        if not 1 <= k <= len(members):
            raise ValueError(f"group {prefix!r}: {k} regions for {len(members)} substations")
        if k == 1:
            out[members] = f"{prefix} 0"
            continue
        if k == len(members):
            out[members] = [f"{prefix} {i}" for i in range(len(members))]
            continue
        pos = position[members].to_numpy()
        conn = None
        if adjacency is not None:
            conn = adjacency[pos][:, pos]
            n_comp, _ = connected_components(conn, directed=False)
            if n_comp != 1:
                raise ValueError(
                    f"group {prefix!r}: adjacency subgraph has {n_comp} components; "
                    "the substation_resource adjacency file is stale or was built for another network.",
                )
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message=f".*{_SKLEARN_COMPONENTS_WARNING}.*")
            labels = AgglomerativeClustering(n_clusters=k, linkage="ward", connectivity=conn).fit_predict(features[pos])
        out[members] = [f"{prefix} {i}" for i in canonical_labels(labels, members)]
    return out


def busmap_by_feature_kmeans(
    features: pd.DataFrame,
    weights: pd.Series,
    n_clusters: int,
    n_init: int = 1000,
    max_iter: int = 20000,
    tol: float = 1e-6,
    random_state: int = 0,
) -> pd.Series:
    """Weighted k-means on arbitrary features for ONE group; canonical integer labels.

    pypsa's ``busmap_by_kmeans`` clusters (x, y) only, hence this local
    version. Weights are floored at 1 % of the group maximum (today's
    ``clip(lower=1)`` on the 1-100 scale).
    """
    from sklearn.cluster import KMeans
    from threadpoolctl import threadpool_limits

    ids = pd.Index(features.index).astype(str)
    if n_clusters == 1:
        return pd.Series(0, index=ids)
    if n_clusters >= len(ids):
        order = sorted_ids(ids)
        return pd.Series(order.get_indexer(ids), index=ids)
    w = weights.reindex(features.index).astype(float).to_numpy()
    w = np.maximum(w, 0.01 * w.max()) if w.max() > 0 else np.ones(len(w))
    with threadpool_limits(1):
        km = KMeans(
            n_clusters=n_clusters,
            init="k-means++",
            n_init=n_init,
            max_iter=max_iter,
            tol=tol,
            random_state=random_state,
        ).fit(features.to_numpy(dtype=float), sample_weight=w)
    return pd.Series(canonical_labels(km.labels_, ids), index=ids)


def busmap_by_kmeans_groups(
    features: pd.DataFrame,
    weights: pd.Series,
    groups: pd.Series,
    n_per_group: pd.Series,
    **kmeans_kw,
) -> pd.Series:
    """:func:`busmap_by_feature_kmeans` per group, labelled ``f"{prefix} {i}"``."""
    features = features.copy()
    features.index = features.index.astype(str)
    groups = groups.copy()
    groups.index = groups.index.astype(str)
    out = pd.Series("", index=features.index, dtype=object, name="busmap")
    for prefix in sorted(groups.unique()):
        members = sorted_ids(groups.index[groups == prefix])
        k = int(n_per_group[prefix])
        lab = busmap_by_feature_kmeans(features.loc[members], weights.reindex(members), k, **kmeans_kw)
        out[members] = [f"{prefix} {i}" for i in lab]
    return out
