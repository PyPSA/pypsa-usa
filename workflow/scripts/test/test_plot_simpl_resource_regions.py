"""Smoke test for the F7-F11 figure CLI on a 13-substation synthetic case (no data access)."""

import os
import sys

import geopandas as gpd
import numpy as np
import pandas as pd
import pypsa
import pytest
import yaml
from shapely.geometry import box

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
import plot_simpl_resource_regions as psr
from resource_clustering import write_cf_steps

CARRIERS = ["onwind", "solar", "offwind_floating"]
SIDE = 10_000.0  # m, square substation polygons in EPSG:5070
X0, Y0 = -2_200_000.0, 1_900_000.0


def _layout():
    """4 x 3 lattice of touching squares (2 counties of 6) plus one island 25 km off group A."""
    rows = []
    for k, (i, j) in enumerate((i, j) for j in range(3) for i in range(4)):
        rows.append({"sub_id": 35800 + k, "i": i, "j": j, "country": "p06001" if i < 2 else "p06003"})
    rows.append({"sub_id": 35899, "i": -3.5, "j": 1, "country": "p06001"})  # island
    df = pd.DataFrame(rows).set_index("sub_id")
    df["geometry"] = [
        box(X0 + i * SIDE, Y0 + j * SIDE, X0 + (i + 1) * SIDE, Y0 + (j + 1) * SIDE) for i, j in zip(df.i, df.j)
    ]
    return gpd.GeoDataFrame(df, geometry="geometry", crs=5070)


def _write_case(tmp_path):
    rng = np.random.default_rng(0)
    g = _layout()
    ids = g.index
    cen = g.geometry.centroid
    coastal = g.i == 0  # western column is "coastal"
    t = pd.DataFrame(index=ids)
    t["country"], t["sub_network"] = g.country, "0"
    t["x_km"], t["y_km"] = cen.x / 1e3, cen.y / 1e3
    t["load_weight"] = rng.uniform(1, 10, len(ids))
    t["coastal"] = coastal
    days = np.arange(365)
    cf_path = tmp_path / "wy2013_cf_daily.nc"
    for k, c in enumerate(CARRIERS):
        have = ids[coastal] if c.startswith("offwind") else ids
        base = {"onwind": 0.2 + 0.05 * g.i, "solar": 0.28 + 0.002 * g.j, "offwind_floating": 0.45 + 0.0 * g.i}[c]
        cf = base.reindex(have)
        caps = pd.Series(rng.uniform(50, 500, len(have)), index=have)
        t[f"p_nom_max_{c}"] = caps.reindex(ids)
        t[f"cf_{c}"] = cf.reindex(ids)
        t[f"cf_basis_{c}"] = np.where(ids.isin(have), "avail", "none")
        t[f"energy_{c}_mwh"] = (caps * cf * 8760).reindex(ids).fillna(0.0)
        t[f"share_{c}"] = t[f"energy_{c}_mwh"] / t[f"energy_{c}_mwh"].sum()
        profiles = [
            cf[s] + 0.05 * np.sin(2 * np.pi * days / 365 + 0.3 * g.i[s]) + rng.normal(0, 0.01, 365) for s in have
        ]
        write_cf_steps(cf_path, c, [str(s) for s in have], np.array(profiles), append=k > 0)
    t.index.name = "sub_id"
    t.reset_index().to_csv(tmp_path / "wy2013_table.csv", index=False)

    # adjacency: touching squares are polygon edges; the island gets a bridge to its nearest substation
    edges = []
    for a in ids:
        for b in ids:
            if a < b and g.geometry[a].buffer(1000).intersects(g.geometry[b].buffer(1000)):
                edges.append((a, b, "polygon", np.nan))
    edges.append((35804, 35899, "bridge", 25.0))  # (i=0, j=1) <-> island
    edges.append((35810, 35811, "grid", np.nan))
    adj = pd.DataFrame(edges, columns=["sub_a", "sub_b", "kind", "distance_km"])
    adj.to_csv(tmp_path / "wy2013_adjacency_polygon.csv", index=False)

    regions = g[["country", "geometry"]].to_crs(4326).reset_index()
    regions["name"] = regions.pop("sub_id").astype(float).astype(str)  # '35800.0', as in the pipeline
    cen4326 = cen.to_crs(4326).values
    regions["x"], regions["y"] = [p.x for p in cen4326], [p.y for p in cen4326]
    regions[["name", "x", "y", "country", "geometry"]].to_file(tmp_path / "regions_onshore.geojson", driver="GeoJSON")

    n = pypsa.Network()
    xy = cen.to_crs(4326)
    n.add("Bus", [str(s) for s in ids], x=xy.x.values, y=xy.y.values, v_nom=230.0, country=g.country.values)
    n.add(
        "Line",
        [f"l{k}" for k in range(len(ids) - 1)],
        bus0=[str(s) for s in ids[:-1]],
        bus1=[str(s) for s in ids[1:]],
        x=0.1,
        s_nom=100.0,
    )
    n.export_to_netcdf(tmp_path / "elec_b.nc")

    def busmap(name, lab):
        pd.DataFrame({"sub_id": ids, "cluster_bus": lab}).to_csv(tmp_path / name, index=False)

    a, b = "p060010", "p060030"
    # main: island shares region 0 with the coastal column (bridge-linked: multi-part region)
    main = {35800: 0, 35804: 0, 35808: 0, 35899: 0, 35801: 1, 35805: 1, 35809: 2}
    busmap(
        "busmap_main.csv",
        [f"{a} {main[s]}" if s in main else f"{b} {int(s in (35806, 35807, 35810, 35811))}" for s in ids],
    )
    busmap("busmap_control.csv", [f"{a} {int(g.j[s] > 0)}" if g.country[s] == "p06001" else f"{b} 0" for s in ids])
    busmap(
        "busmap_pop.csv",
        [f"{a} {int(g.i[s] > -1)}" if g.country[s] == "p06001" else f"{b} {int(g.j[s] > 1)}" for s in ids],
    )

    pd.DataFrame(
        {
            "case": ["t1"] * 2,
            "method": ["kmeans_pop", "hac_daily_poly"],
            "solar_cf_spread_pp": [0.3, 0.25],
            "solar_daily_rms_pp": [1.2, 1.1],
            "onwind_cf_spread_pp": [5.0, 3.3],
            "onwind_daily_rms_pp": [10.9, 8.5],
            "regions": [4, 5],
            "multipart_regions": [1, 1],
        }
    ).to_csv(tmp_path / "reference.csv", index=False)

    run = {"table": "wy2013_table.csv", "cf": "wy2013_cf_daily.nc", "adjacency": "wy2013_adjacency_polygon.csv"}
    spec = {
        "reference_metrics": "reference.csv",
        "counties": "no_such_counties.shp",
        "cases": {
            "t1": {
                "n_clusters": 5,
                "resource_share": 0.8,
                "offshore_share": 0.2,
                "elec_b": "elec_b.nc",
                "regions_onshore": "regions_onshore.geojson",
                "main": {**run, "busmap": "busmap_main.csv"},
                "control": {**run, "busmap": "busmap_control.csv"},
                "kmeans_pop": {"busmap": "busmap_pop.csv"},
            }
        },
    }
    (tmp_path / "cases.yaml").write_text(yaml.safe_dump(spec))
    return tmp_path / "cases.yaml"


def _pipeline_modules_importable() -> bool:
    try:
        import build_substation_resource_potential  # noqa: F401
        import resource_clustering  # noqa: F401
    except ImportError:
        return False
    return True


def test_carrier_shares_offshore_fixed():
    a = psr.carrier_shares(CARRIERS, 0.2)
    assert a == pytest.approx({"onwind": 0.4, "solar": 0.4, "offwind_floating": 0.2})
    assert psr.carrier_shares(["onwind", "solar"], 0.2) == pytest.approx({"onwind": 0.5, "solar": 0.5})
    # every carrier offshore: equal shares summing to 1, as resource_clustering.carrier_shares
    assert psr.carrier_shares(["offwind", "offwind_floating"], 0.2) == pytest.approx(
        {"offwind": 0.5, "offwind_floating": 0.5},
    )


def test_cli_end_to_end(tmp_path):
    spec = _write_case(tmp_path)
    out = tmp_path / "figs"
    metrics = psr.main(["--spec", str(spec), "--out", str(out)])

    pngs = [
        "F7a_region_maps_onwind",
        "F7b_region_maps_solar",
        "F8_regions_per_group_t1",
        "F9_method_comparison",
        "F10_daily_rms_distribution",
        "F11_adjacency_t1",
    ]
    for stem in pngs:
        assert (out / f"{stem}.png").stat().st_size > 0, stem

    f7 = pd.read_csv(out / "F7_region_maps.csv")
    want = ["case", "method", "region", "cluster_bus", "n_substations", "n_parts", "area_km2"]
    for c in CARRIERS:
        want += [f"cf_{c}", f"daily_rms_{c}", f"p_nom_max_{c}", f"share_{c}"]
    assert list(f7.columns) == [*want, "pop_share"]
    assert set(f7.method) >= {"kmeans_pop", "hac_daily_poly", "hac_daily_poly_control"}
    if _pipeline_modules_importable():  # F9's in-script partitions, at the main allocation
        assert set(f7.method) >= {"kmeans_res", "hac_daily"}
        for m in ("kmeans_res", "hac_daily"):
            assert f7[f7.method == m].groupby("cluster_bus").region.nunique().to_dict() == {"p06001": 3, "p06003": 2}

    f8 = pd.read_csv(out / "F8_regions_per_group_t1.csv")
    for col in [
        "case",
        "group",
        "group_name",
        "n_substations",
        "n_regions_population",
        "n_regions_control",
        "n_regions_main",
        "delta_main_vs_control",
        "delta_main_vs_population",
        "capped_main",
        "offshore_weight_frac",
        "offshore_dominant",
        "w_population",
        "w_total",
        *[f"w_{c}" for c in CARRIERS],
    ]:
        assert col in f8, col
    assert f8.w_total.sum() == pytest.approx(1.0)
    assert f8.set_index("group").n_regions_main.to_dict() == {"p06001": 3, "p06003": 2}

    f9 = pd.read_csv(out / "F9_method_comparison.csv")
    assert list(f9.columns) == ["case", "method", "metric", "value", "reference"]
    ref = f9.query("method == 'hac_daily_poly_control' and metric == 'onwind_daily_rms_pp'").reference
    assert ref.iat[0] == pytest.approx(8.5)  # control is marked against the reference hac_daily_poly

    f10 = pd.read_csv(out / "F10_daily_rms_distribution.csv")
    assert list(f10.columns) == ["case", "method", "region", "carrier", "daily_rms_pp", "p_nom_max_mw"]

    f11 = pd.read_csv(out / "F11_adjacency_t1.csv")
    assert list(f11.columns) == [
        "case",
        "method",
        "region",
        "cluster_bus",
        "n_parts",
        "n_substations",
        *psr.CAUSES,
        "causes",
    ]
    island = f11.set_index("region").loc["p060010 0"]
    assert island.n_parts == 2 and island.bridge and not island.buffer
    for extra in ["F11_coastal_t1.csv", "F11_lost_resolution_t1.csv", "partition_metrics.csv"]:
        assert (out / extra).exists(), extra

    assert metrics.loc[("t1", "hac_daily_poly"), "multipart_regions"] == 1
    assert metrics.loc[("t1", "hac_daily_poly"), "regions"] == 5


def test_cli_skips_in_script_partitions_without_pipeline_modules(tmp_path, monkeypatch, caplog):
    """Without resource_clustering, kmeans_res and hac_daily are skipped with a warning; outputs still written."""
    monkeypatch.setitem(sys.modules, "resource_clustering", None)  # import -> ImportError
    spec = _write_case(tmp_path)
    out = tmp_path / "figs"
    metrics = psr.main(["--spec", str(spec), "--out", str(out)])
    methods = set(metrics.index.get_level_values("method"))
    assert methods == {"kmeans_pop", "hac_daily_poly", "hac_daily_poly_control"}
    assert "kmeans_res and hac_daily skipped" in caplog.text
    assert (out / "F9_method_comparison.png").exists()
    with pytest.raises(ImportError):
        psr.main(["--spec", str(spec), "--out", str(out), "--strict"])
