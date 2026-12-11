"""Per-substation renewable potential and CF profiles for resource-quality simpl clustering.

Rule ``build_substation_resource_potential``; runs only when
``clustering.simplify_network.weighting_strategy: resource``. For every
substation bus of ``elec_b`` and every clustering carrier (``electricity.
renewable_carriers`` minus hydro) it computes, from ONE GODEEEP CF file (by
default the run's own file for the first planning horizon; with
``resource_weighting.base_weather_year`` set, the historical file of that year;
see ``simpl_weighting_config.resource_cf_year``):

* the availability-weighted CF series over the substation's GODEEEP cells
  (the stage-1 CF of the production profile, ``weighted_bus_aggregation``),
  reduced to daily (365) or hourly (one year of hours) steps;
* the NREL ``p_nom_max`` and the potential energy ``E = p_nom_max x mean CF x HOURS_PER_YEAR``.

Onshore carriers map cells on ``regions_onshore.geojson``; offshore carriers on
``regions_offshore.geojson``, whose cells are named after the onshore
substation they attach to (the "coastal" substations). Offshore carriers have
no CF and no energy on inland substations; on a footprint without offshore
regions they have no CF at all, and zero energy and weight.

Outputs: ``table`` (one row per substation), ``cf`` (netCDF, one float32
array per carrier, ``resource_clustering.write_cf_steps``) and ``adjacency``
(edge list for the HAC contiguity constraint: buffered onshore-polygon
adjacency, grid edges for substations without a polygon neighbour in their
group, and geographic bridges between the components of a
``(country, sub_network)`` group).
"""

import logging
from collections.abc import Collection, Mapping, Sequence

import geopandas as gpd
import numpy as np
import pandas as pd
import pypsa
import scipy.sparse as sp
import xarray as xr
from constants import HOURS_PER_YEAR
from nrel_exclusion.aggregate_godeeep_weighted import _map_with_int_fallback
from resource_clustering import id_sort_key, sorted_ids, write_cf_steps
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from simpl_weighting_config import is_offshore

logger = logging.getLogger(__name__)

HOURS = HOURS_PER_YEAR
DAYS = HOURS_PER_YEAR // 24
EQUAL_AREA_CRS = 5070


# ---------------------------------------------------------------- ids


def normalise_names(names: Sequence, bus_ids: pd.Index) -> pd.Series:
    """Map region / caps names ("35827.0") onto bus ids ("35827"); NaN where unmatched."""
    bus_ids = pd.Index(bus_ids).astype(str)
    lookup = pd.Series(bus_ids, index=bus_ids)
    keys = pd.Index(pd.Series(names).astype(str).unique())
    mapped = _map_with_int_fallback(keys, lookup)
    return pd.Series(pd.Series(names).astype(str).map(mapped).to_numpy(), index=pd.Index(names).astype(str))


def coastal_substation_ids(regions_offshore: gpd.GeoDataFrame, bus_ids: pd.Index) -> pd.Index:
    """Bus ids of the substations that own an offshore region (the "coastal" substations).

    A footprint far from the coast (e.g. ``model_topology.include: {reeds_state: [UT]}``)
    has no offshore regions; the empty geojson then reads back without a ``name``
    column, and no substation is coastal.
    """
    if regions_offshore.empty or "name" not in regions_offshore.columns:
        return pd.Index([], dtype=object)
    return pd.Index(normalise_names(regions_offshore["name"], bus_ids).dropna().unique())


def caps_per_bus(caps: xr.Dataset, bus_ids: pd.Index) -> tuple[pd.Series, float]:
    """``p_nom_max`` summed per bus, and the MW of entries matching no bus."""
    s = caps["p_nom_max"].to_series().astype(float)
    s.index = s.index.astype(str)
    target = normalise_names(s.index, bus_ids)
    matched = target.notna().to_numpy()
    per_bus = s[matched].groupby(target[matched].to_numpy()).sum()
    return per_bus.reindex(pd.Index(bus_ids).astype(str), fill_value=0.0), float(s[~matched].sum())


# ---------------------------------------------------------------- CF series


def substation_cf_series(
    cf: xr.DataArray,
    avail: xr.DataArray,
    mapping_sub: pd.DataFrame,
    ids: pd.Index,
    chunk_t: int = 500,
) -> tuple[np.ndarray, np.ndarray]:
    """``(n_sub, T)`` float32 availability-weighted CF per substation.

    ``cf`` is ``(time, south_north, west_east)``; ``avail`` ``(south_north,
    west_east)``; ``mapping_sub`` has ``[name, NS, EW]`` rows with ``name`` in
    ``ids``. Where a substation's availability sums to > 0 the series equals
    ``weighted_bus_aggregation``'s profile: only its cells with availability
    > 0 enter, so a NaN CF on a zero-availability cell is ignored. Otherwise
    it is the mean of its cells, NaN cells left out (``area_fallback`` True).
    Every id must have at least one mapped cell. Streams ``chunk_t`` time slabs
    through a sparse ``W @ block``.
    """
    ids = pd.Index(ids).astype(str)
    names = mapping_sub["name"].astype(str)
    missing = ids.difference(pd.Index(names.unique()))
    if len(missing):
        raise ValueError(f"{len(missing)} substations have no mapped GODEEEP cell, e.g. {list(missing[:5])}")
    rows = ids.get_indexer(names)
    keep_rows = rows >= 0
    rows = rows[keep_rows]
    ns = mapping_sub["NS"].to_numpy(dtype=np.int64)[keep_rows]
    ew = mapping_sub["EW"].to_numpy(dtype=np.int64)[keep_rows]
    nx = cf.sizes["west_east"]
    flat = ns * nx + ew
    used, col = np.unique(flat, return_inverse=True)

    av = np.asarray(avail.values, dtype=np.float64)
    if av.shape != (cf.sizes["south_north"], nx):
        raise ValueError(f"availability grid {av.shape} does not match the CF grid {(cf.sizes['south_north'], nx)}")
    w = av[ns, ew]
    positive = np.isfinite(w) & (w > 0)
    area_fallback = np.bincount(rows[positive], weights=w[positive], minlength=len(ids)) == 0
    # Zero-availability cells are left out of the matrix (no explicit zeros: 0 x NaN
    # would make the whole series NaN); a fallback substation takes all its cells at weight 1.
    use = positive | area_fallback[rows]
    shape = (len(ids), len(used))
    wmat = sp.csr_matrix((np.where(positive, w, 1.0)[use], (rows[use], col[use])), shape=shape)
    rowsum = np.asarray(wmat.sum(axis=1)).ravel()
    wmat = sp.csr_matrix(sp.diags(1.0 / rowsum) @ wmat)
    fallback = np.flatnonzero(area_fallback)
    if len(fallback):
        fb_mat = sp.csr_matrix(
            (np.ones(int(area_fallback[rows].sum())), (rows[area_fallback[rows]], col[area_fallback[rows]])),
            shape=shape,
        )[fallback]

    n_t = cf.sizes["time"]
    series = np.empty((len(ids), n_t), dtype=np.float32)
    for t0 in range(0, n_t, chunk_t):
        t1 = min(t0 + chunk_t, n_t)
        block = np.asarray(cf.isel(time=slice(t0, t1)).values).reshape(t1 - t0, -1)[:, used].astype(np.float64)
        out = wmat @ block.T
        if len(fallback):
            # Fallback substations: mean over their finite cells where a cell is NaN.
            bad = ~np.isfinite(out[fallback])
            if bad.any():
                finite = np.isfinite(block)
                with np.errstate(invalid="ignore", divide="ignore"):
                    nanmean = (fb_mat @ np.where(finite, block, 0.0).T) / (fb_mat @ finite.T.astype(np.float64))
                out[fallback] = np.where(bad, nanmean, out[fallback])
        series[:, t0:t1] = out.astype(np.float32)
    return series, area_fallback


def to_steps(series: np.ndarray, resolution: str) -> np.ndarray:
    """Daily (365 means of 24 h) or hourly steps from the first ``HOURS_PER_YEAR`` hours."""
    if series.shape[1] < HOURS:
        raise ValueError(f"CF series has {series.shape[1]} hours, need {HOURS}")
    hours = series[:, :HOURS]
    if resolution == "daily":
        return hours.reshape(len(series), DAYS, 24).mean(axis=2)
    if resolution == "hourly":
        return np.ascontiguousarray(hours)  # no copy when the series has exactly one year of hours
    raise ValueError(f"cf_resolution must be 'daily' or 'hourly', got {resolution!r}")


def annual_mean(series: np.ndarray, chunk_rows: int = 1000) -> np.ndarray:
    """Mean CF over the same hours :func:`to_steps` uses (in float64, ``chunk_rows`` substations at a time)."""
    return np.concatenate(
        [series[i : i + chunk_rows, :HOURS].astype(np.float64).mean(axis=1) for i in range(0, len(series), chunk_rows)]
        or [np.empty(0)],
    )


# ---------------------------------------------------------------- table


def substation_table(
    buses: pd.DataFrame,
    caps: Mapping[str, pd.Series],
    annual_cf: pd.DataFrame,
    basis: pd.DataFrame,
    carriers: Sequence[str],
    without_cf: Collection[str] = (),
) -> pd.DataFrame:
    """One row per substation; no blend of carriers or population.

    ``buses``: index sub_id, columns ``country, sub_network, x_km, y_km,
    load_weight, coastal``. ``caps[c]``: MW per sub_id (0 where none).
    ``annual_cf``/``basis``: per sub_id x carrier, NaN / "none" where the
    substation has no cell for the carrier. ``without_cf``: carriers with no
    cell in the footprint (offshore carriers on an inland footprint); they get
    zero energy and zero share. Raises if any other carrier's footprint energy
    is 0, or if no carrier has energy.
    """
    out = buses[["country", "sub_network", "x_km", "y_km", "load_weight", "coastal"]].copy()
    for c in carriers:
        p = caps[c].reindex(out.index).fillna(0.0).astype(float)
        cf = annual_cf[c].reindex(out.index).astype(float)
        energy = (p * cf.fillna(0.0) * HOURS).astype(float)
        total = energy.sum()
        if c in without_cf:
            share = pd.Series(0.0, index=out.index)
        elif total > 0:
            share = energy / total
        else:
            raise ValueError(
                f"carrier {c!r} has zero potential energy in the footprint (sum E = {total}); "
                "remove it from electricity.renewable_carriers.",
            )
        out[f"p_nom_max_{c}"] = p
        out[f"cf_{c}"] = cf
        out[f"cf_basis_{c}"] = basis[c].reindex(out.index).fillna("none")
        out[f"energy_{c}_mwh"] = energy
        out[f"share_{c}"] = share
    if all(c in without_cf for c in carriers):
        raise ValueError(f"no clustering carrier has a CF cell in the footprint: {list(carriers)}")
    out.index.name = "sub_id"
    return out


# ---------------------------------------------------------------- adjacency


def _bus_groups(n: pypsa.Network) -> pd.Series:
    b = n.buses
    return (b["country"].astype(str) + b["sub_network"].astype(str)).rename("group")


def _grid_edges(n: pypsa.Network) -> list[tuple[str, str]]:
    edges = []
    for df in (n.lines, n.links):
        if df.empty:
            continue
        for a, b in zip(df["bus0"].astype(str), df["bus1"].astype(str), strict=True):
            if a != b and a in n.buses.index and b in n.buses.index:
                edges.append((a, b))
    return edges


def _ordered(a: str, b: str) -> tuple[str, str]:
    return (a, b) if id_sort_key(a) < id_sort_key(b) else (b, a)


def substation_adjacency(
    regions_onshore: gpd.GeoDataFrame,
    n: pypsa.Network,
    connectivity: str,
    buffer_m: float,
) -> pd.DataFrame:
    """Edge list ``sub_a < sub_b, kind, distance_km`` over the buses of ``n``.

    ``polygon``: onshore substation polygons in EPSG:5070, buffered by
    ``buffer_m``, are adjacent when they intersect; a substation with no polygon
    neighbour in its own ``(country, sub_network)`` group (or no polygon) gets
    its grid edges (``kind=grid``) as well.
    ``grid``: grid edges only. Then, per ``(country, sub_network)`` group, the
    components of the group subgraph are joined by their shortest geographic
    substation-pair edges (Kruskal over components, ties by sorted ids;
    ``kind=bridge``, logged). ``n`` needs ``sub_network`` (call
    ``n.determine_network_topology()`` first) and ``regions_onshore`` names
    already mapped to bus ids.
    """
    ids = sorted_ids(n.buses.index)
    edges: dict[tuple[str, str], tuple[str, float]] = {}
    grid = _grid_edges(n)
    groups = _bus_groups(n)
    groups.index = groups.index.astype(str)

    if connectivity == "polygon":
        reg = regions_onshore[regions_onshore["name"].isin(ids)][["name", "geometry"]]
        reg = reg.dissolve("name").to_crs(EQUAL_AREA_CRS)
        geo = gpd.GeoSeries(reg.geometry.buffer(buffer_m).values, crs=EQUAL_AREA_CRS)
        names = reg.index.astype(str).to_numpy()
        left, right = geo.sindex.query(geo, predicate="intersects")
        for i, j in zip(left, right, strict=True):
            if i < j:
                edges[_ordered(names[i], names[j])] = ("polygon", np.nan)
        # A substation without a polygon neighbour in its own (country, sub_network)
        # group (the partition never uses edges across groups), or without a
        # polygon, keeps its grid edges; the edge is symmetric, so its far end is linked too.
        has_neighbour = {x for a, b in edges if groups[a] == groups[b] for x in (a, b)}
        for a, b in grid:
            if a not in has_neighbour or b not in has_neighbour:
                edges.setdefault(_ordered(a, b), ("grid", np.nan))
    elif connectivity == "grid":
        for a, b in grid:
            edges.setdefault(_ordered(a, b), ("grid", np.nan))
    else:
        raise ValueError(f"connectivity must be 'polygon' or 'grid', got {connectivity!r}")

    pts = gpd.GeoSeries(gpd.points_from_xy(n.buses["x"], n.buses["y"]), index=n.buses.index.astype(str), crs=4326)
    pts = pts.to_crs(EQUAL_AREA_CRS)
    xy = pd.DataFrame({"x": pts.x / 1e3, "y": pts.y / 1e3}, index=pts.index)
    for prefix in sorted(groups.unique()):
        members = sorted_ids(groups.index[groups == prefix])
        bridges = _bridges(members, edges, xy)
        for a, b, d in bridges:
            edges[_ordered(a, b)] = ("bridge", d)
        if bridges:
            logger.warning(
                f"group {prefix}: {len(bridges)} bridge edge(s) join its {len(bridges) + 1} disconnected "
                f"components: {[(a, b, round(d, 1)) for a, b, d in bridges]}",
            )

    rows = [(a, b, kind, d) for (a, b), (kind, d) in edges.items()]
    df = pd.DataFrame(rows, columns=["sub_a", "sub_b", "kind", "distance_km"])
    key = df.apply(lambda r: (id_sort_key(r.sub_a), id_sort_key(r.sub_b)), axis=1)
    return df.iloc[np.argsort(key.to_numpy(), kind="stable")].reset_index(drop=True)


def _bridges(members: pd.Index, edges: Mapping[tuple[str, str], tuple], xy: pd.DataFrame) -> list:
    """Shortest geographic edges joining the components of ``members``' subgraph."""
    if len(members) < 2:
        return []
    pos = pd.Series(np.arange(len(members)), index=members)
    pairs = [(pos[a], pos[b]) for (a, b) in edges if a in pos.index and b in pos.index]
    if pairs:
        r, c = np.array(pairs).T
        adj = sp.coo_matrix((np.ones(len(r)), (r, c)), shape=(len(members),) * 2)
    else:
        adj = sp.coo_matrix((len(members), len(members)))
    n_comp, label = connected_components(adj, directed=False)
    if n_comp == 1:
        return []
    coords = xy.loc[members, ["x", "y"]].to_numpy()
    candidates = []
    for ci in range(n_comp):
        for cj in range(ci + 1, n_comp):
            ii, jj = np.flatnonzero(label == ci), np.flatnonzero(label == cj)
            d = np.hypot(coords[ii, None, 0] - coords[None, jj, 0], coords[ii, None, 1] - coords[None, jj, 1])
            best = None
            for a_i, b_j in zip(*np.nonzero(d == d.min()), strict=True):
                pair = _ordered(members[ii[a_i]], members[jj[b_j]])
                cand = (float(d.min()), id_sort_key(pair[0]), id_sort_key(pair[1]), pair, ci, cj)
                best = cand if best is None or cand[:3] < best[:3] else best
            candidates.append(best)
    candidates.sort(key=lambda t: t[:3])
    parent = list(range(n_comp))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    out = []
    for d, _, _, (a, b), ci, cj in candidates:
        ri, rj = find(ci), find(cj)
        if ri != rj:
            parent[ri] = rj
            out.append((a, b, d))
    return out


# ---------------------------------------------------------------- driver


def _nearest_cells(xlong: np.ndarray, xlat: np.ndarray, lon: np.ndarray, lat: np.ndarray) -> tuple:
    """(NS, EW) of the GODEEEP cell nearest to each point (EPSG:3857, as build_cell_to_bus_mapping)."""
    grid = gpd.GeoSeries(gpd.points_from_xy(xlong.ravel(), xlat.ravel()), crs=4326).to_crs(3857)
    query = gpd.GeoSeries(gpd.points_from_xy(lon, lat), crs=4326).to_crs(3857)
    _, idx = cKDTree(np.c_[grid.x, grid.y]).query(np.c_[query.x, query.y])
    return np.unravel_index(idx, xlong.shape)


def carrier_cf(
    carrier: str,
    ds: xr.Dataset,
    avail: xr.DataArray,
    mapping: pd.DataFrame,
    bus_ids: pd.Index,
    ids: pd.Index,
    buses: pd.DataFrame,
    caps_mw: pd.Series,
    chunk_t: int = 500,
) -> tuple[pd.Index, np.ndarray, pd.Series]:
    """CF series and basis for one carrier over ``ids`` (all buses onshore, coastal offshore).

    Region names in ``mapping`` are normalised to bus ids. An onshore
    substation with no polygon (hence no mapped cell) and no NREL capacity
    takes the CF of the GODEEEP cell nearest its bus (``basis="nearest"``,
    logged); one WITH capacity raises, since its energy would be invented.
    """
    m = mapping.copy()
    m["name"] = normalise_names(m["name"], bus_ids).to_numpy()
    m = m.dropna(subset=["name"])
    ids = pd.Index(ids).astype(str)
    unmapped = ids.difference(pd.Index(m["name"].unique()))
    basis = pd.Series("avail", index=ids, dtype=object)
    if len(unmapped):
        with_caps = caps_mw.reindex(unmapped).fillna(0.0)
        if (with_caps > 0).any():
            raise ValueError(
                f"{carrier}: substations {list(with_caps.index[with_caps > 0])} carry "
                f"{with_caps.sum():.1f} MW of NREL capacity but have no region polygon to take a CF from.",
            )
        ns, ew = _nearest_cells(
            ds["XLONG"].values,
            ds["XLAT"].values,
            buses.loc[unmapped, "x"].to_numpy(),
            buses.loc[unmapped, "y"].to_numpy(),
        )
        m = pd.concat([m, pd.DataFrame({"name": unmapped, "NS": ns, "EW": ew})], ignore_index=True)
        basis[unmapped] = "nearest"
        logger.warning(
            f"{carrier}: {len(unmapped)} substation(s) without a region polygon and without NREL capacity "
            f"take the CF of their nearest GODEEEP cell: {list(unmapped)}",
        )
    series, area = substation_cf_series(ds["capacity_factor"], avail, m, ids, chunk_t=chunk_t)
    basis[area & (basis == "avail").to_numpy()] = "area"
    return ids, series, basis


def main(snakemake) -> None:
    from nrel_exclusion.aggregate_godeeep_weighted import fix_godeeep_time, get_cell_to_bus_mapping

    rw = snakemake.params.resource_weighting
    carriers = list(snakemake.params.carriers)
    # The year of the CF file (simpl_weighting_config.resource_cf_year), for
    # fix_godeeep_time; resolved in the rule so file and year cannot drift.
    year = int(snakemake.params.cf_year)
    resolution = rw["cf_resolution"]

    n = pypsa.Network(snakemake.input.network)
    n.determine_network_topology()
    bus_ids = pd.Index(n.buses.index.astype(str))
    regions_on = gpd.read_file(snakemake.input.regions_onshore)
    regions_off = gpd.read_file(snakemake.input.regions_offshore)
    coastal_ids = coastal_substation_ids(regions_off, bus_ids)

    pts = gpd.GeoSeries(gpd.points_from_xy(n.buses["x"], n.buses["y"]), index=bus_ids, crs=4326).to_crs(
        EQUAL_AREA_CRS,
    )
    buses = pd.DataFrame(
        {
            "country": n.buses["country"].astype(str).to_numpy(),
            "sub_network": n.buses["sub_network"].astype(str).to_numpy(),
            "x": n.buses["x"].to_numpy(),
            "y": n.buses["y"].to_numpy(),
            "x_km": pts.x.to_numpy() / 1e3,
            "y_km": pts.y.to_numpy() / 1e3,
            "load_weight": n.buses["load_weight"].astype(float).to_numpy(),
            "coastal": bus_ids.isin(coastal_ids),
        },
        index=bus_ids,
    )
    logger.info(f"{len(buses)} substations, {int(buses.coastal.sum())} coastal (own an offshore cell).")

    # The CF file is written one carrier at a time, so only one carrier's series is in memory.
    caps, annual, basis, without_cf, written = {}, {}, {}, [], False
    for c in carriers:
        mw, lost = caps_per_bus(xr.open_dataset(getattr(snakemake.input, f"nrel_caps_{c}")), bus_ids)
        if is_offshore(c):
            inland = mw[~buses.coastal]
            if inland.sum() > 0:
                logger.warning(
                    f"{c}: {inland.sum():.1f} MW of NREL capacity on {int((inland > 0).sum())} substations "
                    "without an offshore cell is dropped (no offshore CF to weight it).",
                )
            mw = mw.where(buses.coastal, 0.0)
            ids = sorted_ids(coastal_ids)
            shapes = snakemake.input.regions_offshore
        else:
            ids = sorted_ids(bus_ids)
            shapes = snakemake.input.regions_onshore
        caps[c] = mw
        logger.info(f"{c}: {mw.sum():.1f} MW NREL capacity in the footprint; {lost:.1f} MW of entries match no bus.")
        if not len(ids):
            # An inland footprint has no offshore regions: no cell, no CF, zero energy and weight.
            logger.warning(
                f"{c}: no substation owns an offshore region in this footprint; {c} gets zero potential "
                "energy and weight and is left out of the CF features.",
            )
            annual[c] = pd.Series(dtype=float)
            basis[c] = pd.Series(dtype=object)
            without_cf.append(c)
            continue

        ds = fix_godeeep_time(xr.open_dataset(getattr(snakemake.input, f"godeeep_cf_{c}")), year)
        mapping = get_cell_to_bus_mapping(
            ds["XLONG"].values,
            ds["XLAT"].values,
            [shapes],
            cache_dir=snakemake.params.mapping_cache_dir,
        )
        avail = xr.open_dataarray(getattr(snakemake.input, f"nrel_avail_{c}"))
        ids, series, b = carrier_cf(c, ds, avail, mapping, bus_ids, ids, buses, mw)
        annual[c] = pd.Series(annual_mean(series), index=ids)
        basis[c] = b
        write_cf_steps(snakemake.output.cf, c, ids, to_steps(series, resolution), append=written)
        written = True
        logger.info(
            f"{c}: CF over {len(ids)} substations, mean {annual[c].mean():.3f}; basis counts "
            f"{b.value_counts().to_dict()}",
        )
        del series, ds

    table = substation_table(buses, caps, pd.DataFrame(annual), pd.DataFrame(basis), carriers, without_cf)
    for c in carriers:
        logger.info(f"{c}: footprint potential energy {table[f'energy_{c}_mwh'].sum() / 1e6:,.1f} TWh/yr")
    table.to_csv(snakemake.output.table)

    regions_on = regions_on.assign(name=normalise_names(regions_on["name"], bus_ids).to_numpy()).dropna(
        subset=["name"],
    )
    adjacency = substation_adjacency(regions_on, n, rw["connectivity"], float(rw["polygon_buffer_m"]))
    logger.info(f"adjacency: {adjacency['kind'].value_counts().to_dict()}")
    adjacency.to_csv(snakemake.output.adjacency, index=False)


if __name__ == "__main__":
    if "snakemake" not in globals():
        from _helpers import mock_snakemake

        snakemake = mock_snakemake("build_substation_resource_potential", interconnect="western")
    from _helpers import configure_logging

    configure_logging(snakemake)
    main(snakemake)
