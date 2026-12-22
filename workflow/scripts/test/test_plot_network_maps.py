"""Map plots of plot_network_maps under PyPSA 1.3 (#891).

PyPSA 1.x renamed the keywords of ``n.plot()``: ``color_geomap``, ``flow`` and
``line_norm`` raise a TypeError, and the plural names (``bus_sizes``,
``line_widths``, ...) raise a DeprecationWarning. These tests draw each map
helper on a two-bus network with PyPSA's real ``n.plot()`` (only the Natural
Earth backdrop is stubbed out, so no download is needed).
"""

import os
import sys
import warnings

import matplotlib

matplotlib.use("Agg")

import geopandas as gpd
import matplotlib.pyplot as plt
import pandas as pd
import pypsa
import pytest
from cartopy import crs as ccrs
from matplotlib.colors import Normalize
from shapely.geometry import box

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

import plot_docs_figures
import plot_network_maps
from add_electricity import sanitize_carriers

pytestmark = pytest.mark.fast

DEPRECATED_KWARG = "is deprecated as an argument to"


@pytest.fixture(autouse=True)
def _no_natural_earth(monkeypatch):
    """Skip the coastline/border download; the keyword handling is unchanged."""
    monkeypatch.setattr(pypsa.plot.maps.static.MapPlotter, "add_geomap_features", lambda *a, **k: None)
    yield
    plt.close("all")


@pytest.fixture
def network():
    n = pypsa.Network()
    n.set_snapshots(pd.date_range("2030-01-01", periods=3, freq="h"))
    n.add("Bus", ["b0", "b1"], x=[-120.0, -118.0], y=[37.0, 34.0], carrier="AC")
    n.add("Line", "l0", bus0="b0", bus1="b1", s_nom=1000.0, x=0.1, r=0.01)
    n.add("Carrier", ["gas", "solar", "mystery"])
    # "mystery" has no tech_color, as for a carrier missing from config.plotting.yaml:
    # sanitize_carriers leaves its colour NaN.
    sanitize_carriers(
        n,
        {
            "plotting": {
                "nice_names": {"gas": "Gas", "solar": "Solar", "mystery": "Mystery"},
                "tech_colors": {"gas": "#aa0000", "solar": "#ffcc00"},
            },
        },
    )
    return n


@pytest.fixture
def regions():
    return gpd.GeoDataFrame(
        {"name": ["b0", "b1"]},
        geometry=[box(-122, 35.5, -119, 38.5), box(-119.5, 32.5, -116.5, 35.5)],
        crs="EPSG:4326",
    )


@pytest.fixture
def geo_ax(network):
    _, ax = plt.subplots(subplot_kw={"projection": ccrs.EqualEarth(network.buses.x.mean())})
    return ax


def _deprecations(record):
    return [str(w.message) for w in record if DEPRECATED_KWARG in str(w.message)]


def test_capacity_map_uses_pypsa13_keywords(network, regions, geo_ax):
    bus_values = pd.Series(
        [500.0, 300.0, 100.0],
        index=pd.MultiIndex.from_tuples(
            [("b0", "gas"), ("b1", "solar"), ("b1", "mystery")],
            names=["bus", "carrier"],
        ),
    )
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        plot_network_maps._plot_capacity_on_ax(
            network,
            bus_values,
            network.lines.s_nom,
            pd.Series(dtype=float),
            regions,
            geo_ax,
        )
    assert _deprecations(record) == []
    assert geo_ax.collections  # buses and the line were drawn


def test_capacity_map_with_line_flow_and_colour_norm(network, regions, geo_ax):
    """The flow / colour-norm path used by the line-loading map of plot_validation_production."""
    bus_values = pd.Series([500.0], index=pd.MultiIndex.from_tuples([("b0", "gas")], names=["bus", "carrier"]))
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        plot_network_maps._plot_capacity_on_ax(
            network,
            bus_values,
            network.lines.s_nom,
            pd.Series(dtype=float),
            regions,
            geo_ax,
            line_colors=pd.Series(40.0, index=network.lines.index),
            line_cmap="plasma",
            line_norm=Normalize(vmin=0, vmax=100),
            flow=pd.Series(200.0, index=network.lines.index),
        )
    assert _deprecations(record) == []


def test_emissions_map_uses_pypsa13_keywords(network, regions, tmp_path, monkeypatch):
    emissions = pd.DataFrame(
        2e6,
        index=network.snapshots,
        columns=pd.MultiIndex.from_tuples([("b0", "gas"), ("b1", "gas")], names=["bus", "carrier"]),
    )
    monkeypatch.setattr(plot_network_maps, "get_node_emissions_timeseries", lambda n: emissions)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        plot_network_maps.plot_emissions_map(network, regions, str(tmp_path / "emissions_map.pdf"))
    assert _deprecations(record) == []
    assert (tmp_path / "emissions_map.pdf").exists()


def test_choropleth_draws_lines_with_pypsa13_keywords(network, regions, geo_ax):
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        plot_network_maps._plot_choropleth_on_ax(network, pd.Series({"b0": 1.0, "b1": 2.0}), regions, geo_ax)
    assert _deprecations(record) == []


def test_docs_network_panel_uses_pypsa13_keywords(network):
    _, ax = plt.subplots()
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        plot_docs_figures._plot_network_panel(ax, network, None, "toy")
    assert _deprecations(record) == []


def test_colour_palette_has_no_nan_for_a_carrier_without_tech_color(network):
    palette = plot_network_maps.get_color_palette(network)
    assert palette["Gas"] == "#aa0000"
    assert not pd.isna(palette["Mystery"])
    plt.bar([0], [1], color=palette["Mystery"])  # matplotlib accepts it
