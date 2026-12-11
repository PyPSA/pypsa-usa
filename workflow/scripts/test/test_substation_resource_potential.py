"""Rule build_substation_resource_potential: CF series, table, adjacency.

Synthetic GODEEEP-like grids, availability and polygons only; no data/ access.
"""

import os
import sys

import geopandas as gpd
import numpy as np
import pandas as pd
import pypsa
import pytest
import xarray as xr
from shapely.geometry import box

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(os.path.dirname(__file__))

from build_substation_resource_potential import (
    annual_mean,
    caps_per_bus,
    carrier_cf,
    cf_long_frame,
    coastal_substation_ids,
    substation_adjacency,
    substation_cf_series,
    substation_table,
    to_steps,
)
from nrel_exclusion.aggregate_godeeep_weighted import weighted_bus_aggregation
from test_aggregate_godeeep_weighted import NX, NY, make_avail, mapping_from

pytestmark = pytest.mark.fast


def make_cf_t(nt: int, seed: int = 0) -> xr.DataArray:
    """``make_cf`` of test_aggregate_godeeep_weighted with a configurable time length."""
    rng = np.random.default_rng(seed)
    return xr.DataArray(
        rng.uniform(0.05, 0.95, size=(nt, NY, NX)).astype(np.float32),
        dims=("time", "south_north", "west_east"),
        coords={"time": pd.date_range("2013-01-01", periods=nt, freq="h")},
        name="capacity_factor",
    )


# ---------------------------------------------------------------- test 10: series


def test_series_equals_weighted_bus_aggregation_and_area_fallback():
    cf = make_cf_t(1200)
    avail = make_avail([0.5, 1.0, 0.0, 0.2, 0.0, 0.0])
    mapping = mapping_from({"10": [(0, 0), (0, 1), (0, 2)], "20": [(1, 0), (0, 1)], "30": [(1, 1), (1, 2)]})
    ids = pd.Index(["10", "20", "30"])
    series, area = substation_cf_series(cf, avail, mapping, ids, chunk_t=500)
    assert series.shape == (3, 1200) and series.dtype == np.float32
    ref = weighted_bus_aggregation(cf, avail, mapping)["profile"].to_pandas().T
    for sub in ("10", "20"):
        np.testing.assert_allclose(series[ids.get_loc(sub)], ref.loc[sub].to_numpy(), atol=1e-6)
    # "30" has zero availability on both its cells: plain area mean
    assert area.tolist() == [False, False, True]
    area_mean = cf.values[:, [1, 1], [1, 2]].mean(axis=1)
    np.testing.assert_allclose(series[2], area_mean, atol=1e-6)


def test_series_grid_mismatch_raises():
    cf = make_cf_t(4)
    avail = xr.DataArray(np.ones((NY + 1, NX)), dims=("south_north", "west_east"))
    with pytest.raises(ValueError, match="does not match"):
        substation_cf_series(cf, avail, mapping_from({"1": [(0, 0)]}), pd.Index(["1"]))


# ---------------------------------------------------------------- test 11: steps


def test_daily_steps_keep_the_annual_mean():
    rng = np.random.default_rng(1)
    series = rng.uniform(0, 1, (4, 8760)).astype(np.float32)
    daily = to_steps(series, "daily")
    assert daily.shape == (4, 365)
    np.testing.assert_allclose(daily.mean(axis=1), annual_mean(series), rtol=1e-6)
    np.testing.assert_allclose(daily[:, 0], series[:, :24].mean(axis=1), rtol=1e-6)
    assert to_steps(series, "hourly").shape == (4, 8760)
    # a leap year's 8784 hours: the first 8760 are used
    assert to_steps(np.zeros((1, 8784), dtype=np.float32), "daily").shape == (1, 365)
    with pytest.raises(ValueError):
        to_steps(series, "weekly")


# ---------------------------------------------------------------- test 12: ids


def test_caps_keyed_with_float_suffix_join_bare_bus_ids():
    caps = xr.Dataset(
        {"p_nom_max": ("bus", np.array([10.0, 5.0, 7.0, 1.0], dtype=np.float32))},
        coords={"bus": ["35827.0", "35828.0", "35827", "99999.0"]},
    )
    per_bus, lost = caps_per_bus(caps, pd.Index(["35827", "35828", "40000"]))
    assert per_bus.to_dict() == {"35827": 17.0, "35828": 5.0, "40000": 0.0}
    assert lost == 1.0


def test_bus_missing_from_the_mapping_raises():
    cf = make_cf_t(4)
    avail = make_avail([1.0] * 6)
    with pytest.raises(ValueError, match="no mapped GODEEEP cell"):
        substation_cf_series(cf, avail, mapping_from({"1": [(0, 0)]}), pd.Index(["1", "2"]))


def _buses(ids, coastal=()):
    return pd.DataFrame(
        {
            "country": "A",
            "sub_network": "0",
            "x_km": 0.0,
            "y_km": 0.0,
            "load_weight": 1.0,
            "coastal": [i in coastal for i in ids],
        },
        index=pd.Index(ids, name="sub_id"),
    )


def test_zero_footprint_energy_raises():
    buses = _buses(["1", "2"])
    caps = {"onwind": pd.Series([0.0, 0.0], index=buses.index)}
    annual = pd.DataFrame({"onwind": [0.3, 0.3]}, index=buses.index)
    basis = pd.DataFrame({"onwind": "avail"}, index=buses.index)
    with pytest.raises(ValueError, match="zero potential energy"):
        substation_table(buses, caps, annual, basis, ["onwind"])


def _cf_dataset(nt=24):
    cf = make_cf_t(nt)
    lon, lat = np.meshgrid(np.linspace(-122, -121, NX), np.linspace(37, 38, NY))
    return xr.Dataset(
        {"capacity_factor": cf},
        coords={"XLONG": (("south_north", "west_east"), lon), "XLAT": (("south_north", "west_east"), lat)},
    )


def test_polygon_less_bus_takes_its_nearest_cell_unless_it_has_capacity():
    ds = _cf_dataset()
    avail = make_avail([1.0] * 6)
    mapping = mapping_from({"1.0": [(0, 0), (0, 1)]})  # region names carry the float suffix
    buses = pd.DataFrame({"x": [-122.0, -121.0], "y": [37.0, 38.0]}, index=["1", "2"])
    ids = pd.Index(["1", "2"])
    no_caps = pd.Series([5.0, 0.0], index=ids)
    _ids, series, basis = carrier_cf("onwind", ds, avail, mapping, ids, ids, buses, no_caps)
    assert basis.to_dict() == {"1": "avail", "2": "nearest"}
    np.testing.assert_allclose(series[1], ds["capacity_factor"].values[:, NY - 1, NX - 1], atol=1e-6)
    with pytest.raises(ValueError, match="no region polygon"):
        carrier_cf("onwind", ds, avail, mapping, ids, ids, buses, pd.Series([5.0, 2.0], index=ids))


# ---------------------------------------------------------------- test 13: adjacency


def _network(points: dict[str, tuple[float, float]], lines=(), groups=None) -> pypsa.Network:
    n = pypsa.Network()
    pts = gpd.GeoSeries(gpd.points_from_xy(*zip(*points.values(), strict=True)), crs=5070).to_crs(4326)
    n.add("Bus", list(points), x=pts.x.to_numpy(), y=pts.y.to_numpy(), carrier="AC")
    for i, (a, b) in enumerate(lines):
        n.add("Line", f"l{i}", bus0=a, bus1=b, x=0.1, s_nom=1.0)
    n.buses["country"] = "A" if groups is None else [groups[b] for b in points]
    n.buses["sub_network"] = "0"
    return n


def _regions(boxes: dict[str, tuple]) -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame({"name": list(boxes)}, geometry=[box(*b) for b in boxes.values()], crs=5070).to_crs(4326)


def _edges(df):
    return {(r.sub_a, r.sub_b): r.kind for r in df.itertuples()}


@pytest.mark.parametrize(
    "gap_m,expected",
    [(0.0, "polygon"), (500.0, "polygon"), (3000.0, "grid")],
)
def test_polygon_edges_by_gap(gap_m, expected):
    w = 10_000.0
    boxes = {"1": (0, 0, w, w), "2": (w + gap_m, 0, 2 * w + gap_m, w)}
    n = _network({"1": (w / 2, w / 2), "2": (1.5 * w + gap_m, w / 2)}, lines=[("1", "2")])
    edges = substation_adjacency(_regions(boxes), n, "polygon", 1000.0)
    assert _edges(edges) == {("1", "2"): expected}


def test_island_without_grid_line_gets_a_bridge():
    w = 10_000.0
    boxes = {"1": (0, 0, w, w), "2": (w, 0, 2 * w, w), "3": (2 * w + 4000, 0, 3 * w + 4000, w)}
    n = _network({"1": (5e3, 5e3), "2": (15e3, 5e3), "3": (29e3, 5e3)})
    edges = substation_adjacency(_regions(boxes), n, "polygon", 1000.0)
    assert _edges(edges) == {("1", "2"): "polygon", ("2", "3"): "bridge"}
    assert edges.loc[edges["kind"] == "bridge", "distance_km"].iloc[0] == pytest.approx(14.0, rel=1e-3)


def test_offshore_cells_touching_over_water_give_no_edge():
    """Onshore polygons 20 km apart in different groups give no edge of any kind.

    Their (unused) offshore cells may touch over water, but adjacency is built
    from onshore polygons only.
    """
    w = 10_000.0
    boxes = {"1": (0, 0, w, w), "2": (3 * w, 0, 4 * w, w)}
    n = _network({"1": (5e3, 5e3), "2": (35e3, 5e3)}, groups={"1": "A", "2": "B"})
    edges = substation_adjacency(_regions(boxes), n, "polygon", 1000.0)
    assert edges.empty


def test_grid_connectivity_uses_lines_only_and_bus_without_polygon_keeps_its_lines():
    w = 10_000.0
    boxes = {"1": (0, 0, w, w), "2": (w, 0, 2 * w, w)}
    n = _network({"1": (5e3, 5e3), "2": (15e3, 5e3), "3": (16e3, 5e3)}, lines=[("2", "3")])
    poly = substation_adjacency(_regions(boxes), n, "polygon", 1000.0)
    assert _edges(poly) == {("1", "2"): "polygon", ("2", "3"): "grid"}
    grid = substation_adjacency(_regions(boxes), n, "grid", 1000.0)
    assert _edges(grid) == {("2", "3"): "grid", ("1", "2"): "bridge"}


# ---------------------------------------------------------------- test 14: parquet


def test_cf_parquet_schema_and_round_trip(tmp_path):
    rng = np.random.default_rng(2)
    steps = {
        "onwind": (pd.Index(["1", "2", "3"]), rng.uniform(0, 1, (3, 365))),
        "offwind_floating": (pd.Index(["2"]), rng.uniform(0, 1, (1, 365))),
    }
    df = cf_long_frame(steps)
    path = tmp_path / "cf.parquet"
    df.to_parquet(path, compression="zstd", index=False)
    back = pd.read_parquet(path)
    assert list(back.columns) == ["sub_id", "carrier", "step", "cf"]
    assert isinstance(back["sub_id"].dtype, pd.CategoricalDtype)
    assert isinstance(back["carrier"].dtype, pd.CategoricalDtype)
    assert back["step"].dtype == np.int16 and back["cf"].dtype == np.float32
    assert len(back) == 4 * 365
    assert set(back.loc[back["carrier"] == "offwind_floating", "sub_id"].astype(str)) == {"2"}
    on = back[back["carrier"] == "onwind"].pivot(index="sub_id", columns="step", values="cf")
    on.index = on.index.astype(str)
    np.testing.assert_array_equal(on.loc[["1", "2", "3"]].to_numpy(), steps["onwind"][1].astype(np.float32))


# ---------------------------------------------------------------- inland footprint


def test_coastal_ids_from_offshore_regions():
    regions = gpd.GeoDataFrame({"name": ["10.0", "12.0", "99.0"]}, geometry=[box(0, 0, 1, 1)] * 3, crs=4326)
    ids = coastal_substation_ids(regions, pd.Index(["10", "11", "12"]))
    assert sorted(ids) == ["10", "12"]


def test_inland_footprint_has_no_coastal_substations(tmp_path):
    """An empty offshore layer (inland footprint) has only a geometry column, also after a round trip."""
    bus_ids = pd.Index(["1", "2"])
    empty = gpd.GeoDataFrame(geometry=[], crs=4326)
    assert "name" not in empty.columns
    assert len(coastal_substation_ids(empty, bus_ids)) == 0
    path = tmp_path / "regions_offshore.geojson"
    empty.to_file(path)
    back = gpd.read_file(path)
    assert back.empty
    assert len(coastal_substation_ids(back, bus_ids)) == 0
