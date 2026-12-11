"""
Validation figures F7-F11 for resource-quality simpl clustering.

Compares simpl busmaps from different runs, so it is an argparse CLI and not a
DAG rule::

    python workflow/scripts/plot_simpl_resource_regions.py --spec cases.yaml --out DIR

``cases.yaml``::

    reference_metrics: .../partition_metrics.csv   # optional: an earlier run's metrics, markers in F9
    counties: workflow/data/counties/cb_2020_us_county_500k.shp   # optional: county names
    cases:
      ca100:
        n_clusters: 100
        resource_share: 0.8
        offshore_share: 0.1
        polygon_buffer_m: 1000      # optional, for the in-script HAC-on-grid partition
        cf_feature_km: 10           # optional, for the in-script resource k-means
        elec_b: .../networks/western/elec_b.nc
        regions_onshore: .../geospatial/western/regions_onshore.geojson
        main:    {table: ..., cf: ..., adjacency: ..., busmap: ...}   # HAC, every derived carrier
        control: {table: ..., cf: ..., adjacency: ..., busmap: ...}   # HAC, [onwind, solar]
        kmeans_pop: {busmap: ...}                                      # population k-means busmap (default strategy)

Relative paths are resolved against the directory holding ``cases.yaml``. Of the
control run only ``busmap`` is read: every partition is scored on the MAIN run's
table and daily CF, so the methods differ only in the busmap.

Partitions ("methods") per case:

- ``kmeans_pop``: population k-means busmap of the default strategy (file);
- ``hac_daily_poly``: main HAC busmap (file);
- ``hac_daily_poly_control``: control HAC busmap, 2 carriers (file);
- ``kmeans_res`` and ``hac_daily`` (HAC on grid adjacency): computed here at the
  main run's allocation with ``resource_clustering`` and
  ``build_substation_resource_potential.substation_adjacency``. If those modules
  (or pypsa) cannot be imported at that point, or their API differs, both are
  skipped with a logged warning (``--strict`` raises instead).

The CF file reader, the carrier shares and the set of carriers taking part (those
with potential energy in the footprint) come from ``resource_clustering``, so the
figures weigh carriers exactly as the pipeline does.

Outputs (PNG + CSV twin each, in ``--out``):

- ``F7a_region_maps_onwind.png``, ``F7b_region_maps_solar.png``; twin ``F7_region_maps.csv``
  (``case, method, region, cluster_bus, n_substations, n_parts, area_km2`` and per carrier
  ``cf_<c>, daily_rms_<c>, p_nom_max_<c>, share_<c>``, then ``pop_share``). ``cluster_bus``
  is the group (zone or county) the region lies in, i.e. its bus under ``a``;
  ``daily_rms_<c>`` is in percentage points.
- ``F8_regions_per_group_<case>.png`` + ``.csv``: regions per zone/county under
  population, control and main, deltas, weight components, capped and offshore flags.
- ``F9_method_comparison.png`` + ``.csv`` (long: ``case, method, metric, value, reference``).
- ``F10_daily_rms_distribution.png`` + ``.csv``.
- ``F11_adjacency_<case>.png`` + ``.csv`` (cause of every multi-part main region), plus
  ``F11_coastal_<case>.csv`` and ``F11_lost_resolution_<case>.csv``.
- ``partition_metrics.csv``: wide metrics, the layout ``reference_metrics`` reads.
"""

from __future__ import annotations

import argparse
import logging
import re
import sys
import warnings
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

import geopandas as gpd
import matplotlib
import numpy as np
import pandas as pd
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

logger = logging.getLogger(__name__)

SCRIPTS = Path(__file__).resolve().parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from resource_clustering import active_carriers, read_cf_steps  # noqa: E402
from resource_clustering import carrier_shares as pipeline_carrier_shares  # noqa: E402

SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"
CAT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]  # categorical slots 1-5, fixed order
FLAG = "#d03b3b"  # status red: flags only
CMAP = {"solar": "Blues", "onwind": "Greens"}  # offwind* -> Purples
MIN_PART_M2 = 1e6  # a part counts when larger than 1 km2
OUTLINE_CLOSE_M = 300.0  # morphological closing for zone/county outlines (display only)
DELTA_GREYS = [INK2, "#a8a7a2"]  # neutral fills for the two delta series in F8
CRS_EQ = 5070

METHODS = ["kmeans_pop", "kmeans_res", "hac_daily", "hac_daily_poly", "hac_daily_poly_control"]
METHOD_LABEL = {
    "kmeans_pop": "kmeans_pop",
    "kmeans_res": "kmeans_res",
    "hac_daily": "HAC, grid",
    "hac_daily_poly": "HAC, polygon",
    "hac_daily_poly_control": "HAC, polygon\n(control, 2 carriers)",
}
REFERENCE_METHOD = {m: m for m in METHODS} | {"hac_daily_poly_control": "hac_daily_poly"}
MAP_METHODS = ["kmeans_pop", "hac_daily_poly", "kmeans_res"]  # F7 rows
CAUSES = ["multipart_member", "bridge", "grid", "buffer", "point_contact", "other"]
EDGE_STYLE = {
    "polygon": {"color": INK2, "linewidth": 0.3, "linestyle": "-", "alpha": 0.6},
    "grid": {"color": INK, "linewidth": 0.9, "linestyle": (0, (4, 2))},
    "bridge": {"color": INK, "linewidth": 1.6, "linestyle": (0, (1, 1.5))},
}


# ---------------------------------------------------------------- loading
def norm_id(s) -> pd.Index:
    """Substation ids as strings without a float suffix ('35827.0' -> '35827')."""
    s = pd.Series(np.asarray(s), dtype=str).str.strip()
    num = pd.to_numeric(s, errors="coerce")
    whole = num.notna() & (num == np.floor(num.fillna(0)))
    s[whole] = num[whole].astype("int64").astype(str)
    return pd.Index(s.values)


def is_offshore(carrier: str) -> bool:
    return carrier.startswith("offwind")


def cmap_for(carrier: str) -> str:
    return "Purples" if is_offshore(carrier) else CMAP.get(carrier, "Greens")


@dataclass
class Case:
    """Everything one case needs, aligned on the main table's sub ids."""

    name: str
    table: pd.DataFrame  # index sub_id (str, sorted)
    carriers: list[str]
    daily: dict[str, pd.DataFrame]  # carrier -> rows = subs having it, cols = steps
    adjacency: pd.DataFrame  # sub_a, sub_b, kind, distance_km
    polygons: gpd.GeoSeries  # EPSG:5070, index sub ids (NaN geometry where missing)
    partitions: dict[str, pd.Series] = field(default_factory=dict)  # method -> sub -> region label
    n_clusters: int = 0
    resource_share: float = 0.8
    offshore_share: float = 0.1
    polygon_buffer_m: float = 1000.0
    cf_feature_km: float = 10.0
    elec_b: Path | None = None
    regions_path: Path | None = None

    @property
    def country(self) -> pd.Series:
        """Zone or county per substation (the `a` cluster bus)."""
        return self.table["country"]

    @property
    def group_key(self) -> pd.Series:
        """Partition group: country + sub_network, the busmap label prefix."""
        return self.table["country"] + self.table["sub_network"]


def read_table(path: Path) -> pd.DataFrame:
    t = pd.read_csv(path, dtype={"sub_id": str, "country": str, "sub_network": str})
    t.index = norm_id(t.pop("sub_id"))
    t.index.name = "sub_id"
    t["sub_network"] = t["sub_network"].fillna("").astype(str).str.replace(r"\.0$", "", regex=True)
    return t.sort_index()


def table_carriers(table: pd.DataFrame) -> list[str]:
    return [c[len("p_nom_max_") :] for c in table.columns if c.startswith("p_nom_max_")]


def read_daily(path: Path, carriers: list[str]) -> dict[str, pd.DataFrame]:
    steps = read_cf_steps(path, carriers)
    out = {}
    for c in carriers:
        if c not in steps:
            raise ValueError(f"{path}: no CF for carrier {c}")
        d = steps[c].astype(float)
        d.index = norm_id(d.index)
        out[c] = d.sort_index()
    return out


def read_adjacency(path: Path) -> pd.DataFrame:
    a = pd.read_csv(path, dtype={"sub_a": str, "sub_b": str, "kind": str})
    a["sub_a"], a["sub_b"] = norm_id(a["sub_a"]), norm_id(a["sub_b"])
    if "distance_km" not in a:
        a["distance_km"] = np.nan
    return a


def read_busmap(path: Path, ids: pd.Index) -> pd.Series:
    bm = pd.read_csv(path, dtype=str)
    s = pd.Series(bm.iloc[:, 1].values, index=norm_id(bm.iloc[:, 0]), name="region")
    missing = ids.difference(s.index)
    if len(missing):
        logger.warning("%s: %d table substations not in the busmap (dropped from scores)", path, len(missing))
    return s.reindex(ids)


def read_polygons(path: Path, ids: pd.Index) -> gpd.GeoSeries:
    g = gpd.read_file(path)
    g["name"] = norm_id(g["name"].astype(str))
    if g["name"].duplicated().any():
        g = g.dissolve("name").reset_index()
    g = g.set_index("name").to_crs(CRS_EQ)
    missing = ids.difference(g.index)
    if len(missing):
        logger.info("%d substations have no onshore polygon: %s", len(missing), list(missing[:5]))
    return g.geometry.reindex(ids)


def load_case(name: str, spec: Mapping, base: Path) -> Case:
    def p(x):
        return (base / x).resolve() if x and not Path(x).is_absolute() else Path(x) if x else None

    main = spec["main"]
    table = read_table(p(main["table"]))
    # as the pipeline: a carrier without potential energy in the footprint takes no part
    carriers = active_carriers(table, table_carriers(table))
    case = Case(
        name=str(name),
        table=table,
        carriers=carriers,
        daily=read_daily(p(main["cf"]), carriers),
        adjacency=read_adjacency(p(main["adjacency"])),
        polygons=read_polygons(p(spec["regions_onshore"]), table.index),
        n_clusters=int(spec.get("n_clusters", 0)),
        resource_share=float(spec.get("resource_share", 0.8)),
        offshore_share=float(spec.get("offshore_share", 0.1)),
        polygon_buffer_m=float(spec.get("polygon_buffer_m", 1000.0)),
        cf_feature_km=float(spec.get("cf_feature_km", 10.0)),
        elec_b=p(spec.get("elec_b")),
        regions_path=p(spec["regions_onshore"]),
    )
    case.partitions["kmeans_pop"] = read_busmap(p(spec["kmeans_pop"]["busmap"]), table.index)
    case.partitions["hac_daily_poly"] = read_busmap(p(main["busmap"]), table.index)
    if spec.get("control", {}).get("busmap"):
        case.partitions["hac_daily_poly_control"] = read_busmap(p(spec["control"]["busmap"]), table.index)
    n_main = case.partitions["hac_daily_poly"].nunique()
    if case.n_clusters and n_main != case.n_clusters:
        logger.warning("%s: main busmap has %d regions, n_clusters is %d", name, n_main, case.n_clusters)
    logger.info(
        "case %s: %d substations, carriers %s, %d adjacency edges", name, len(table), carriers, len(case.adjacency)
    )
    return case


# ---------------------------------------------------------------- weights
def carrier_shares(carriers: list[str], offshore_share: float) -> dict[str, float]:
    """a_c as the pipeline computes it (:func:`resource_clustering.carrier_shares`)."""
    return pipeline_carrier_shares(carriers, offshore_share).to_dict()


def weight_components(table: pd.DataFrame, carriers: list[str], resource_share: float, offshore_share: float):
    """Per-substation weight split into r*a_c*E_c/sum(E_c) per carrier and (1-r)*P/sum(P); rows sum to w."""
    a = carrier_shares(carriers, offshore_share)
    out = {}
    for c in carriers:
        if f"share_{c}" in table:
            share = table[f"share_{c}"].fillna(0.0)
        else:
            e = table[f"energy_{c}_mwh"].fillna(0.0)
            share = e / e.sum()
        out[c] = resource_share * a[c] * share
    pop = table["load_weight"].astype(float)
    out["population"] = (1 - resource_share) * pop / pop.sum()
    return pd.DataFrame(out, index=table.index)


# ---------------------------------------------------------------- extra partitions (F9)
def compute_extra_partitions(case: Case, strict: bool = False) -> dict[str, pd.Series]:
    """kmeans_res and HAC on grid adjacency at the main run's allocation, with the pipeline's own code.

    The allocation is read off the main busmap (regions per ``country + sub_network``),
    so both partitions use exactly the main run's region counts. The grid adjacency is
    rebuilt by ``substation_adjacency(..., connectivity="grid")`` on elec_b, as the rule
    would with ``connectivity: grid``.
    """
    try:
        import resource_clustering as rc
        from build_substation_resource_potential import normalise_names, substation_adjacency
    except ImportError as exc:
        if strict:
            raise
        logger.warning("F9: kmeans_res and hac_daily skipped, pipeline modules not importable (%s)", exc)
        return {}
    t, ids, gk = case.table, case.table.index, case.group_key
    n_per_group = case.partitions["hac_daily_poly"].groupby(gk).nunique()
    out = {}
    try:
        import pypsa

        n = pypsa.Network(case.elec_b)
        n.determine_network_topology()
        bus_ids = pd.Index(n.buses.index.astype(str))
        regions = gpd.read_file(case.regions_path)
        regions = regions.assign(name=normalise_names(regions["name"], bus_ids).to_numpy()).dropna(subset=["name"])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            adj = substation_adjacency(regions, n, connectivity="grid", buffer_m=case.polygon_buffer_m)
        logger.info("%s: grid adjacency %s", case.name, adj["kind"].value_counts().to_dict())
        feat = rc.hac_features(case.daily, ids)
        bm = rc.busmap_by_hac(feat, ids, gk, n_per_group, rc.adjacency_matrix(adj, ids))
        out["hac_daily"] = bm.reindex(ids)
    except Exception as exc:
        if strict:
            raise
        logger.warning("F9: hac_daily (grid) skipped: %r", exc, exc_info=True)
    try:
        w = rc.resource_bus_weights(t, t["load_weight"], case.carriers, case.resource_share, case.offshore_share)
        mine = weight_components(t, case.carriers, case.resource_share, case.offshore_share).sum(axis=1)
        diff = float((w.reindex(ids) - mine).abs().max())
        if diff > 1e-12:
            logger.warning("%s: F8 weight components differ from resource_bus_weights by %.3g", case.name, diff)
        feats = rc.kmeans_features(t, case.carriers, case.cf_feature_km)
        out["kmeans_res"] = rc.busmap_by_kmeans_groups(feats, w, gk, n_per_group).reindex(ids)
    except Exception as exc:
        if strict:
            raise
        logger.warning("F9: kmeans_res skipped: %r", exc, exc_info=True)
    return out


# ---------------------------------------------------------------- scoring
def count_parts(geom, min_area: float = MIN_PART_M2) -> int:
    if geom is None or geom.is_empty:
        return 0
    return sum(p.area > min_area for p in getattr(geom, "geoms", [geom]))


def region_scores(case: Case, labels: pd.Series):
    """Per-region stats and the partition metrics (capacity-weighted spread and daily RMS, multi-part count)."""
    t = case.table
    labels = labels.dropna()
    w_pop = t["load_weight"].astype(float) / t["load_weight"].astype(float).sum()
    rows, agg = [], {c: {"spread": [], "rms": [], "w": []} for c in case.carriers}
    for reg, ix in labels.groupby(labels).groups.items():
        members = t.loc[ix]
        row = {"region": reg, "cluster_bus": members["country"].mode().iat[0], "n_substations": len(ix)}
        for c in case.carriers:
            have = case.daily[c].index.intersection(ix)
            cf = t.loc[have, f"cf_{c}"].astype(float)
            have = cf.dropna().index
            row[f"p_nom_max_{c}"] = float(members[f"p_nom_max_{c}"].fillna(0).sum())
            row[f"share_{c}"] = float(members[f"share_{c}"].fillna(0).sum()) if f"share_{c}" in t else np.nan
            if len(have) == 0:
                row[f"cf_{c}"] = row[f"daily_rms_{c}"] = np.nan
                continue
            w = t.loc[have, f"p_nom_max_{c}"].astype(float).fillna(0).clip(lower=1e-6).values
            x = cf.loc[have].values
            mu = np.average(x, weights=w)
            spread = np.sqrt(np.average((x - mu) ** 2, weights=w))
            d = case.daily[c].loc[have].values
            prof = np.average(d, axis=0, weights=w)
            rms = np.sqrt(np.average(((d - prof) ** 2).mean(axis=1), weights=w))
            row[f"cf_{c}"], row[f"daily_rms_{c}"] = mu, 100 * rms
            agg[c]["spread"].append(spread)
            agg[c]["rms"].append(rms)
            agg[c]["w"].append(w.sum())
        row["pop_share"] = float(w_pop.loc[ix].sum())
        rows.append(row)
    per_region = pd.DataFrame(rows).set_index("region")

    geo = gpd.GeoDataFrame({"region": labels}, geometry=case.polygons.reindex(labels.index), crs=CRS_EQ)
    diss = geo[geo.geometry.notna()].dissolve("region")
    per_region["n_parts"] = diss.geometry.apply(count_parts).reindex(per_region.index).fillna(0).astype(int)
    per_region["area_km2"] = (diss.geometry.area / 1e6).reindex(per_region.index)

    metrics = {}
    for c in case.carriers:
        a = agg[c]
        metrics[f"{c}_cf_spread_pp"] = 100 * np.average(a["spread"], weights=a["w"]) if a["w"] else np.nan
        metrics[f"{c}_daily_rms_pp"] = 100 * np.average(a["rms"], weights=a["w"]) if a["w"] else np.nan
    metrics["regions"] = int(labels.nunique())
    metrics["multipart_regions"] = int((per_region["n_parts"] > 1).sum())
    return metrics, per_region, gpd.GeoDataFrame(per_region.join(diss[["geometry"]]), geometry="geometry", crs=CRS_EQ)


# ---------------------------------------------------------------- multi-part attribution (F11)
def _parts_touched(poly, parts) -> set[int]:
    """Indices of the big parts that the pieces of one member polygon lie in (largest overlap per piece)."""
    out = set()
    for piece in getattr(poly, "geoms", [poly]):
        ov = [piece.intersection(p).area if piece.intersects(p) else 0.0 for p in parts]
        if max(ov) > 0:
            out.add(int(np.argmax(ov)))
    return out


def attribute_multipart(case: Case, labels: pd.Series, diss: gpd.GeoDataFrame) -> pd.DataFrame:
    """For each region with > 1 part above 1 km2, every cause that applies.

    Each piece of each member polygon is placed in the big part (> 1 km2) it
    overlaps most. Causes:

    - ``multipart_member``: a member polygon is itself multi-part and its pieces
      lie in different big parts;
    - for every adjacency edge between two members that share no big part, the
      edge kind: ``bridge``, ``grid``, or for a ``polygon`` edge ``buffer`` (the
      polygons are apart, linked only by the buffer) or ``point_contact`` (they
      touch, but only at a point or through a part below 1 km2);
    - ``other``: none of the above.
    """
    adj = case.adjacency
    rows = []
    for reg, geom in diss.geometry.items():
        if count_parts(geom) <= 1:
            continue
        parts = [p for p in getattr(geom, "geoms", [geom]) if p.area > MIN_PART_M2]
        members = labels.index[labels == reg]
        polys = case.polygons.reindex(members).dropna()
        part_of = {sid: _parts_touched(poly, parts) for sid, poly in polys.items()}
        part_of = {sid: s for sid, s in part_of.items() if s}
        found = {"multipart_member"} if any(len(s) > 1 for s in part_of.values()) else set()
        e = adj[adj.sub_a.isin(part_of) & adj.sub_b.isin(part_of)]
        for a, b, kind in zip(e.sub_a, e.sub_b, e.kind, strict=True):
            if part_of[a] & part_of[b]:
                continue
            if kind in ("bridge", "grid"):
                found.add(kind)
            elif kind == "polygon":
                found.add("point_contact" if polys[a].distance(polys[b]) == 0 else "buffer")
            else:
                found.add("other")
        if not found:
            found.add("other")
        rows.append(
            {
                "case": case.name,
                "method": "hac_daily_poly",
                "region": reg,
                "cluster_bus": case.country.loc[members].mode().iat[0],
                "n_parts": len(parts),
                "n_substations": len(members),
                **{c: c in found for c in CAUSES},
                "causes": "+".join(c for c in CAUSES if c in found),
            }
        )
    cols = ["case", "method", "region", "cluster_bus", "n_parts", "n_substations", *CAUSES, "causes"]
    return pd.DataFrame(rows, columns=cols)


# ---------------------------------------------------------------- figure helpers
def style():
    plt.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "axes.edgecolor": INK2,
            "axes.labelcolor": INK,
            "xtick.color": INK2,
            "ytick.color": INK2,
            "text.color": INK,
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "hatch.color": INK2,
            "hatch.linewidth": 0.5,
        }
    )


def group_names(keys, counties_path: Path | None) -> dict[str, str]:
    """County GEOID keys ('p06023') -> county names; anything else maps to itself."""
    keys = list(dict.fromkeys(str(k) for k in keys))
    names = {k: k for k in keys}
    geoid = {k: m.group(1) for k in keys if (m := re.fullmatch(r"p?(\d{5})", k))}
    if geoid and counties_path is not None and Path(counties_path).exists():
        c = gpd.read_file(counties_path, columns=["GEOID", "NAME"], ignore_geometry=True)
        lut = dict(zip(c.GEOID.astype(str), c.NAME.astype(str), strict=False))
        names.update({k: lut.get(g, k) for k, g in geoid.items()})
    return names


def group_outlines(case: Case) -> gpd.GeoSeries:
    g = gpd.GeoDataFrame({"country": case.country}, geometry=case.polygons, crs=CRS_EQ)
    g = g[g.geometry.notna()]
    # close the sliver gaps between substation polygons so only the group boundary is drawn
    g = g.set_geometry(g.geometry.buffer(OUTLINE_CLOSE_M))
    return g.dissolve("country").buffer(-OUTLINE_CLOSE_M).boundary


def savefig(fig, out: Path, stem: str):
    fig.savefig(out / f"{stem}.png", dpi=140)
    plt.close(fig)
    logger.info("wrote %s.png", stem)


# ---------------------------------------------------------------- F7
def fig_f7(cases: list[Case], scored: dict, out: Path):
    rows = []
    for case in cases:
        for m, (_, per_region, _) in scored[case.name].items():
            rows.append(per_region.reset_index().assign(case=case.name, method=m))
    tab = pd.concat(rows, ignore_index=True)
    carriers = list(dict.fromkeys(c for case in cases for c in case.carriers))
    cols = ["case", "method", "region", "cluster_bus", "n_substations", "n_parts", "area_km2"]
    for c in carriers:
        cols += [f"cf_{c}", f"daily_rms_{c}", f"p_nom_max_{c}", f"share_{c}"]
    tab.reindex(columns=[*cols, "pop_share"]).to_csv(out / "F7_region_maps.csv", index=False)

    for tag, c in [("F7a", "onwind"), ("F7b", "solar")]:
        if c not in carriers:
            logger.warning("F7: carrier %s not in the tables, %s skipped", c, tag)
            continue
        methods = [m for m in MAP_METHODS if any(m in scored[k.name] for k in cases)]
        vals = tab.loc[tab.method.isin(methods), f"cf_{c}"].dropna()
        vmin, vmax = vals.quantile(0.02), vals.quantile(0.98)
        # one row per case, the methods side by side
        fig, axes = plt.subplots(
            len(cases),
            len(methods),
            figsize=(4.8 * len(methods), 5.2 * len(cases) + 1.6),
            squeeze=False,
            layout="constrained",
        )
        for i, case in enumerate(cases):
            outline = group_outlines(case)
            for j, m in enumerate(methods):
                ax = axes[i, j]
                ax.set_axis_off()
                if m not in scored[case.name]:
                    ax.set_title(f"{case.name} · {METHOD_LABEL[m]}: not computed", loc="left", fontsize=8)
                    continue
                met, _, geo = scored[case.name][m]
                geo = geo[geo.geometry.notna()]
                geo.plot(
                    ax=ax,
                    column=f"cf_{c}",
                    cmap=cmap_for(c),
                    vmin=vmin,
                    vmax=vmax,
                    edgecolor=SURFACE,
                    linewidth=0.3,
                    missing_kwds={"color": GRID},
                )
                multi = geo[geo.n_parts > 1]
                if len(multi):
                    multi.plot(ax=ax, facecolor="none", edgecolor=INK2, hatch="////", linewidth=0.4)
                outline.plot(ax=ax, color=INK, linewidth=0.7)
                ax.set_title(
                    f"{case.name} · {METHOD_LABEL[m]}\n{c} spread {met[f'{c}_cf_spread_pp']:.2f} pp, "
                    f"daily RMS {met[f'{c}_daily_rms_pp']:.2f} pp; multi-part {met['multipart_regions']}",
                    loc="left",
                    fontsize=8,
                )
        sm = plt.cm.ScalarMappable(cmap=cmap_for(c), norm=plt.Normalize(vmin, vmax))
        fig.colorbar(
            sm,
            ax=axes,
            location="bottom",
            shrink=0.5,
            aspect=40,
            label=f"region capacity-weighted mean {c} CF (base year)",
        )
        fig.legend(
            handles=[
                Patch(facecolor="none", edgecolor=INK2, hatch="////", label="multi-part region (> 1 part > 1 km²)"),
                Line2D([], [], color=INK, linewidth=0.7, label="zone / county boundary"),
            ],
            loc="outside lower center",
            ncol=2,
        )
        fig.suptitle(f"{tag}: simpl regions coloured by mean {c} CF, by partition method", fontsize=11)
        savefig(fig, out, f"{tag}_region_maps_{c}")


# ---------------------------------------------------------------- F8
def f8_table(case: Case, names: dict[str, str]) -> pd.DataFrame:
    cty = case.country
    sizes = cty.value_counts()
    res = pd.DataFrame(index=sizes.index.sort_values())
    res["group_name"] = [names.get(g, g) for g in res.index]
    res["n_substations"] = sizes
    sub_sizes = case.group_key.value_counts()
    for col, m in [("population", "kmeans_pop"), ("control", "hac_daily_poly_control"), ("main", "hac_daily_poly")]:
        if m not in case.partitions:
            res[f"n_regions_{col}"] = np.nan
            res[f"capped_{col}"] = False
            continue
        lab = case.partitions[m]
        per_gk = lab.groupby(case.group_key).nunique()
        res[f"n_regions_{col}"] = lab.groupby(cty).nunique()
        # a partition group (country + sub_network) of > 1 substation that got one region per substation
        capped_gk = set(per_gk[(per_gk == sub_sizes.reindex(per_gk.index)) & (per_gk > 1)].index)
        res[f"capped_{col}"] = [bool(capped_gk & set(case.group_key[cty == g])) for g in res.index]
    res["delta_main_vs_control"] = res["n_regions_main"] - res["n_regions_control"]
    res["delta_main_vs_population"] = res["n_regions_main"] - res["n_regions_population"]
    w = weight_components(case.table, case.carriers, case.resource_share, case.offshore_share)
    wg = w.groupby(cty).sum().add_prefix("w_")
    res = res.join(wg)
    res["w_total"] = wg.sum(axis=1)
    off = [f"w_{c}" for c in case.carriers if is_offshore(c)]
    res["offshore_weight_frac"] = res[off].sum(axis=1) / res["w_total"] if off else 0.0
    res["offshore_dominant"] = res["offshore_weight_frac"] > 0.5
    res.index.name = "group"
    return res.reset_index().assign(case=case.name)


def fig_f8(case: Case, names: dict[str, str], out: Path):
    tab = f8_table(case, names)
    lead = ["case", "group", "group_name", "n_substations"]
    tab[lead + [c for c in tab.columns if c not in lead]].to_csv(
        out / f"F8_regions_per_group_{case.name}.csv", index=False
    )

    t = tab.sort_values(["n_regions_main", "group"], ascending=[True, False]).reset_index(drop=True)
    y = np.arange(len(t))
    h = max(3.5, 0.2 * len(t) + 2.2)
    fig, axes = plt.subplots(1, 3, figsize=(15, h), sharey=True, layout="constrained", width_ratios=[1.3, 1, 1.2])
    series = [("population", "population (kmeans_pop)"), ("control", "control (onwind + solar)"), ("main", "main")]
    bw = 0.8 / len(series)
    ax = axes[0]
    for k, (col, lab) in enumerate(series):
        ax.barh(
            y + (k - 1) * bw,
            t[f"n_regions_{col}"].fillna(0),
            height=bw * 0.9,
            color=CAT[k],
            label=lab,
            edgecolor=SURFACE,
            linewidth=0.5,
        )
    capped = t[t.capped_main]
    ax.scatter(
        capped["n_regions_main"] + 0.4,
        capped.index + bw,
        marker="s",
        s=14,
        color=FLAG,
        zorder=3,
        label="main capped at substation count",
    )
    ax.set_yticks(y)
    ax.set_yticklabels(t["group_name"])
    ax.set_ylim(-0.6, len(t) - 0.4)
    ax.set_xlabel("simpl regions")
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.legend(loc="best")
    ax.set_title("Regions per group", loc="left")

    ax = axes[1]
    for k, (col, lab) in enumerate(
        [
            ("delta_main_vs_control", "main \N{MINUS SIGN} control"),
            ("delta_main_vs_population", "main \N{MINUS SIGN} population"),
        ]
    ):
        ax.barh(
            y + (k - 0.5) * 0.4,
            t[col].fillna(0),
            height=0.36,
            color=DELTA_GREYS[k],
            label=lab,
            edgecolor=SURFACE,
            linewidth=0.5,
        )
    ax.axvline(0, color=INK2, linewidth=0.8)
    ax.set_xlabel("Δ simpl regions")
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.legend(loc="lower right")
    ax.set_title("Change in regions", loc="left")

    ax = axes[2]
    comps = [*case.carriers, "population"]
    left = np.zeros(len(t))
    for k, comp in enumerate(comps):
        v = t[f"w_{comp}"].values
        ax.barh(y, v, left=left, height=0.7, color=CAT[k % len(CAT)], label=comp, edgecolor=SURFACE, linewidth=0.5)
        left += v
    ax.set_xlabel("weight (sums to 1 over the footprint)")
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.legend(loc="lower right")
    ax.set_title(f"Weight by component (r = {case.resource_share}, offshore share {case.offshore_share})", loc="left")

    dom = t[t.offshore_dominant]
    note = (
        "Groups with > 50 % offshore weight: "
        + ", ".join(f"{r.group_name} ({r.delta_main_vs_control:+.0f} vs control)" for r in dom.itertuples())
        if len(dom)
        else "No group has > 50 % offshore weight."
    )
    fig.suptitle(f"F8 · {case.name}: simpl regions per zone/county\n{note}", fontsize=10)
    savefig(fig, out, f"F8_regions_per_group_{case.name}")


# ---------------------------------------------------------------- F9
def fig_f9(metrics: pd.DataFrame, reference: pd.DataFrame | None, out: Path):
    long = metrics.reset_index().melt(id_vars=["case", "method"], var_name="metric", value_name="value")
    if reference is not None:
        ref = reference.reset_index().melt(id_vars=["case", "method"], var_name="metric", value_name="reference")
        ref = ref.rename(columns={"method": "reference_method"})
        long["reference_method"] = long["method"].map(REFERENCE_METHOD)
        long = long.merge(ref, on=["case", "reference_method", "metric"], how="left").drop(columns="reference_method")
    else:
        long["reference"] = np.nan
    long.to_csv(out / "F9_method_comparison.csv", index=False)

    panels = [m for m in metrics.columns if m.endswith("_pp")] + ["multipart_regions"]
    cases = list(dict.fromkeys(metrics.index.get_level_values("case")))
    methods = [m for m in METHODS if m in set(metrics.index.get_level_values("method"))]
    ncol = 4
    nrow = int(np.ceil(len(panels) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 3.6 * nrow), squeeze=False, layout="constrained")
    x = np.arange(len(methods))
    bw = 0.8 / max(len(cases), 1)
    for ax, col in zip(axes.flat, panels, strict=False):
        for j, case in enumerate(cases):
            v = [metrics[col].get((case, m), np.nan) for m in methods]
            xs = x + (j - (len(cases) - 1) / 2) * bw
            ax.bar(xs, v, width=bw * 0.92, color=CAT[j % len(CAT)], label=case, edgecolor=SURFACE, linewidth=0.5)
            if reference is not None and col in reference:
                r = [reference[col].get((case, REFERENCE_METHOD[m]), np.nan) for m in methods]
                ax.scatter(
                    xs,
                    r,
                    marker="D",
                    s=22,
                    color=INK,
                    edgecolor=SURFACE,
                    linewidth=1.0,
                    zorder=3,
                    label=f"reference {case}" if j == 0 else None,
                )
        ax.set_xticks(x)
        ax.set_xticklabels([METHOD_LABEL[m] for m in methods], rotation=30, ha="right", fontsize=7)
        ax.set_title(col.replace("_pp", " (pp)").replace("_", " "), loc="left", fontsize=9)
        ax.grid(axis="y", color=GRID, linewidth=0.6)
    for ax in list(axes.flat)[len(panels) :]:
        ax.set_axis_off()
    handles, labels = axes.flat[0].get_legend_handles_labels()
    if reference is not None:
        labels = [lb if not lb.startswith("reference ") else "reference metrics" for lb in labels]
    fig.legend(handles, labels, loc="outside upper right", ncol=len(handles))
    fig.suptitle(
        "F9: within-region CF spread and daily-profile RMS by partition method (lower = more uniform)",
        fontsize=11,
        x=0.01,
        ha="left",
    )
    savefig(fig, out, "F9_method_comparison")


# ---------------------------------------------------------------- F10
def fig_f10(cases: list[Case], scored: dict, out: Path):
    rows = []
    for case in cases:
        for m in ("kmeans_pop", "hac_daily_poly"):
            _, per_region, _ = scored[case.name][m]
            for c in case.carriers:
                rows.append(
                    pd.DataFrame(
                        {
                            "case": case.name,
                            "method": m,
                            "region": per_region.index,
                            "carrier": c,
                            "daily_rms_pp": per_region[f"daily_rms_{c}"].values,
                            "p_nom_max_mw": per_region[f"p_nom_max_{c}"].values,
                        }
                    )
                )
    tab = pd.concat(rows, ignore_index=True)
    tab.to_csv(out / "F10_daily_rms_distribution.csv", index=False)
    carriers = list(dict.fromkeys(tab.carrier))
    fig, axes = plt.subplots(
        len(cases), len(carriers), figsize=(4 * len(carriers), 3.3 * len(cases)), squeeze=False, layout="constrained"
    )
    for i, case in enumerate(cases):
        for j, c in enumerate(carriers):
            ax = axes[i, j]
            for k, m in enumerate(("kmeans_pop", "hac_daily_poly")):
                v = np.sort(tab.query("case == @case.name and method == @m and carrier == @c").daily_rms_pp.dropna())
                if len(v):
                    ax.step(
                        v,
                        np.arange(1, len(v) + 1) / len(v),
                        where="post",
                        color=CAT[k],
                        linewidth=2,
                        label=f"{METHOD_LABEL[m]} (median {np.median(v):.1f})",
                    )
            ax.set_title(f"{case.name} · {c}", loc="left")
            ax.set_xlabel("within-region daily RMS (pp)")
            ax.set_ylabel("share of regions ≤ x")
            ax.grid(color=GRID, linewidth=0.6)
            ax.legend(loc="lower right", fontsize=7)
    fig.suptitle("F10: distribution over regions of the within-region daily-CF RMS", fontsize=11, x=0.01, ha="left")
    savefig(fig, out, "F10_daily_rms_distribution")


# ---------------------------------------------------------------- F11
def greedy_colours(geo: gpd.GeoDataFrame) -> pd.Series:
    """Five-colour greedy map colouring so neighbouring regions differ (colour carries no identity)."""
    g = geo[geo.geometry.notna()]
    left, right = g.sindex.query(g.geometry.buffer(100), predicate="intersects")
    nb = {k: set() for k in range(len(g))}
    for a, b in zip(left, right, strict=True):
        if a != b:
            nb[a].add(b)
    col = {}
    for k in sorted(nb, key=lambda k: -len(nb[k])):
        used = {col[n] for n in nb[k] if n in col}
        free = [c for c in range(len(CAT)) if c not in used]
        col[k] = free[0] if free else k % len(CAT)
    return pd.Series([CAT[col[k]] for k in range(len(g))], index=g.index)


def lost_resolution(case: Case) -> pd.DataFrame:
    """High-onwind substations (top decile of onwind energy) whose main region is coarser than in control."""
    if "hac_daily_poly_control" not in case.partitions or "onwind" not in case.carriers:
        return pd.DataFrame(
            columns=[
                "sub_id",
                "cluster_bus",
                "share_onwind",
                "region_main",
                "region_control",
                "size_main",
                "size_control",
            ]
        )
    t = case.table
    e = t["share_onwind"] if "share_onwind" in t else t["energy_onwind_mwh"] / t["energy_onwind_mwh"].sum()
    e = e.fillna(0)
    top = e[e > 0]
    top = top[top >= top.quantile(0.9)].index
    main, ctrl = case.partitions["hac_daily_poly"], case.partitions["hac_daily_poly_control"]
    size_m, size_c = main.map(main.value_counts()), ctrl.map(ctrl.value_counts())
    lost = [s for s in top if size_m[s] > size_c[s]]
    return pd.DataFrame(
        {
            "sub_id": lost,
            "cluster_bus": case.country.reindex(lost).values,
            "share_onwind": e.reindex(lost).values,
            "region_main": main.reindex(lost).values,
            "region_control": ctrl.reindex(lost).values,
            "size_main": size_m.reindex(lost).values,
            "size_control": size_c.reindex(lost).values,
        }
    )


def fig_f11(case: Case, scored: dict, out: Path):
    labels = case.partitions["hac_daily_poly"]
    _, _, geo = scored[case.name]["hac_daily_poly"]
    attr = attribute_multipart(case, labels, geo)
    attr.to_csv(out / f"F11_adjacency_{case.name}.csv", index=False)

    t = case.table
    off = [c for c in case.carriers if is_offshore(c)]
    e_off = t[[f"energy_{c}_mwh" for c in off]].fillna(0).sum(axis=1) if off else pd.Series(0.0, index=t.index)
    coastal = t.index[t["coastal"].astype(bool)] if "coastal" in t else e_off.index[e_off > 0]
    coast = pd.DataFrame(
        {
            "sub_id": coastal,
            "region": labels.reindex(coastal).values,
            "cluster_bus": case.country.reindex(coastal).values,
            "energy_offwind_mwh": e_off.reindex(coastal).values,
        }
    )
    coast.to_csv(out / f"F11_coastal_{case.name}.csv", index=False)
    lost = lost_resolution(case)
    lost.to_csv(out / f"F11_lost_resolution_{case.name}.csv", index=False)

    fig, ax = plt.subplots(figsize=(10, 11), layout="constrained")
    g = geo[geo.geometry.notna()]
    fills = greedy_colours(g)
    g.plot(ax=ax, color=fills.reindex(g.index).values, alpha=0.3, edgecolor=SURFACE, linewidth=0.4)
    group_outlines(case).plot(ax=ax, color=INK2, linewidth=0.8)
    xy = t[["x_km", "y_km"]].astype(float) * 1000
    handles = []
    for kind, st in EDGE_STYLE.items():
        e = case.adjacency[case.adjacency.kind == kind]
        e = e[e.sub_a.isin(xy.index) & e.sub_b.isin(xy.index)]
        if len(e):
            segs = np.stack([xy.loc[e.sub_a].values, xy.loc[e.sub_b].values], axis=1)
            ax.add_collection(LineCollection(segs, **st))
        handles.append(Line2D([], [], **st, label=f"{kind} edge ({len(e)})"))
    multi = g.loc[g.index.intersection(attr.region)]
    if len(multi):
        multi.boundary.plot(ax=ax, color=FLAG, linewidth=1.4)
        causes = attr.set_index("region").causes
        key = []
        for k, (reg, geom) in enumerate(multi.geometry.items(), start=1):
            p = geom.representative_point()
            ax.annotate(
                str(k),
                (p.x, p.y),
                fontsize=7,
                color=INK,
                ha="center",
                va="center",
                zorder=5,
                bbox={"facecolor": SURFACE, "edgecolor": FLAG, "boxstyle": "circle,pad=0.2", "linewidth": 0.8},
            )
            key.append(f"{k:>2}  {reg}: {causes[reg].replace('+', ', ')}")
        ax.text(
            0.0,
            0.0,
            "Multi-part regions and causes\n" + "\n".join(key),
            transform=ax.transAxes,
            fontsize=6.5,
            va="bottom",
            ha="left",
            family="monospace",
            color=INK,
        )
        handles.append(Line2D([], [], color=FLAG, linewidth=1.4, label=f"multi-part region ({len(multi)}), numbered"))
    if len(lost):
        area = gpd.GeoSeries(case.polygons.reindex(lost.sub_id).dropna(), crs=CRS_EQ)
        if len(area):
            gpd.GeoSeries([area.union_all()], crs=CRS_EQ).boundary.plot(ax=ax, color=INK, linewidth=2.2)
        handles.append(
            Line2D(
                [],
                [],
                color=INK,
                linewidth=2.2,
                label=f"top-decile onwind, coarser than control ({len(lost)} substations)",
            )
        )
    if len(coast):
        e = coast.energy_offwind_mwh.values
        size = 12 + 160 * e / e.max() if e.max() > 0 else np.full(len(e), 12.0)
        reg_col = fills.reindex(coast.region).fillna(INK2).values
        cxy = xy.loc[coast.sub_id]
        ax.scatter(cxy.x_km, cxy.y_km, s=size, c=reg_col, edgecolor=INK, linewidth=0.6, zorder=4)
        handles.append(
            Line2D(
                [],
                [],
                marker="o",
                linestyle="",
                markerfacecolor=GRID,
                markeredgecolor=INK,
                markersize=7,
                label="coastal substation, size ∝ offshore energy, fill = its region",
            )
        )
    ax.set_axis_off()
    ax.legend(handles=handles, loc="upper right", fontsize=7)
    ax.set_title(
        f"F11 · {case.name}: adjacency graph and multi-part regions (main HAC partition)\n"
        "region fills distinguish neighbours only",
        loc="left",
        fontsize=10,
    )
    savefig(fig, out, f"F11_adjacency_{case.name}")


# ---------------------------------------------------------------- driver
def run(spec_path: Path, out: Path, strict: bool = False) -> pd.DataFrame:
    spec_path = Path(spec_path)
    spec = yaml.safe_load(spec_path.read_text())
    base = spec_path.parent
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    style()

    cases = [load_case(k, v, base) for k, v in spec["cases"].items()]
    counties = spec.get("counties")
    counties = (base / counties if counties and not Path(counties).is_absolute() else counties) if counties else None
    reference = None
    if spec.get("reference_metrics"):
        rp = Path(spec["reference_metrics"])
        reference = pd.read_csv(rp if rp.is_absolute() else base / rp, dtype={"case": str}).set_index(
            ["case", "method"]
        )

    scored, rows = {}, []
    for case in cases:
        case.partitions.update(compute_extra_partitions(case, strict=strict))
        scored[case.name] = {}
        for m in METHODS:
            if m in case.partitions:
                met, per_region, geo = region_scores(case, case.partitions[m])
                scored[case.name][m] = (met, per_region, geo)
                rows.append({"case": case.name, "method": m, **met})
                logger.info("%s %s %s", case.name, m, {k: round(v, 2) for k, v in met.items()})
    metrics = pd.DataFrame(rows).set_index(["case", "method"])
    metrics.to_csv(out / "partition_metrics.csv")

    fig_f7(cases, scored, out)
    for case in cases:
        fig_f8(case, group_names(case.country.unique(), counties), out)
    fig_f9(metrics, reference, out)
    fig_f10(cases, scored, out)
    for case in cases:
        fig_f11(case, scored, out)
    return metrics


def main(argv: list[str] | None = None) -> pd.DataFrame:
    ap = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[1], formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--spec", required=True, type=Path, help="cases.yaml (see module docstring)")
    ap.add_argument("--out", required=True, type=Path, help="output directory for PNG + CSV")
    ap.add_argument("--strict", action="store_true", help="raise instead of skipping the in-script F9 partitions")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    return run(args.spec, args.out, strict=args.strict)


if __name__ == "__main__":
    main()
