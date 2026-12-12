"""Balancing-area demand shares (``LAF_ba``), how build_base_network sets them, and their use by ``WriteBalancingArea``."""

import logging
import sys
from pathlib import Path

import pandas as pd
import pypsa
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from aggregate_to_substations import aggregate_to_substations, remove_transformers
from build_base_network import add_buses_from_file, ba_load_allocation_factors, filter_to_model_topology
from build_demand import WriteBalancingArea, load_base_buses
from cluster_network import clustering_for_n_clusters

pytestmark = pytest.mark.fast


def buses(rows):
    """rows: bus_id -> (balancing_area, load_weight)."""
    frame = pd.DataFrame.from_dict(rows, orient="index", columns=["balancing_area", "load_weight"])
    frame.index.name = "bus_id"
    return frame


def test_iso_sub_areas_share_one_total():
    """CISO-PGAE and CISO-SCE are one EIA column, so their buses share one total."""
    gdf = buses({1: ("CISO-PGAE", 30.0), 2: ("CISO-SCE", 70.0), 3: ("BANC", 10.0)})
    assert ba_load_allocation_factors(gdf).tolist() == pytest.approx([0.3, 0.7, 1.0])


def test_bus_without_a_balancing_area_gets_nothing():
    gdf = buses({1: ("PACW", 4.0), 2: (None, 5.0), 3: ("", 6.0)})
    assert ba_load_allocation_factors(gdf).tolist() == pytest.approx([1.0, 0.0, 0.0])


def test_duplicate_rows_count_once():
    gdf = buses({1: ("PACW", 1.0), 2: ("PACW", 3.0)})
    gdf = pd.concat([gdf, gdf.loc[[1]]])
    assert ba_load_allocation_factors(gdf).tolist() == pytest.approx([0.25, 0.75, 0.25])


def test_network_balancing_area_wins_for_its_buses():
    """A bus the network assigned to another area counts for that area."""
    gdf = buses({1: (None, 1.0), 2: ("PACW", 3.0), 3: ("WALC", 4.0)})
    network_ba = pd.Series({"1": "PACW"})
    assert ba_load_allocation_factors(gdf, network_ba).tolist() == pytest.approx([0.25, 0.75, 1.0])


def test_bus_moved_to_another_area_keeps_both_areas_at_most_one():
    """
    A bus relabelled by the network (an island merged into a neighbouring substation).

    It leaves the total of its old area and joins that of its new one,
    so the area it joined still sums to one inside the network.
    """
    gdf = buses({1: ("CISO-PGAE", 50.0), 2: ("CISO-SCE", 40.0), 3: ("PACW", 10.0), 4: ("PACW", 90.0)})
    network_ba = pd.Series({"1": "CISO-PGAE", "2": "CISO-SCE", "3": "CISO-PGAE"})
    laf = ba_load_allocation_factors(gdf, network_ba)
    assert laf.tolist() == pytest.approx([0.5, 0.4, 0.1, 1.0])
    assert laf.loc[[1, 2, 3]].sum() == pytest.approx(1.0)


def make_demand(**columns):
    df = pd.DataFrame(columns, index=pd.date_range("2019-01-01", periods=2, freq="h", name="snapshot"))
    df["sector"], df["subsector"], df["fuel"] = "all", "all", "electricity"
    return df.set_index(["sector", "subsector", "fuel"], append=True)


@pytest.fixture
def california():
    """
    A California footprint cut out of an interconnect.

    PACW has 10 of its 100 units of load weight inside the footprint; CISO is
    wholly inside. ``LAF_ba`` comes from the whole set, as build_base_network
    computes it before filtering the network to the footprint.
    """
    national = buses(
        {
            "ca1": ("CISO-PGAE", 30.0),
            "ca2": ("CISO-SCE", 70.0),
            "ca3": ("PACW", 10.0),
            "or1": ("PACW", 90.0),
        },
    )
    national["LAF_ba"] = ba_load_allocation_factors(national)
    base_buses = national.loc[["ca1", "ca2", "ca3"]].copy()
    base_buses["bus"] = ["c1", "c2", "c1"]
    n = pypsa.Network()
    n.add("Bus", ["c1", "c2"], interconnect="Western")
    return n, base_buses


def test_cut_balancing_area_brings_in_its_share_only(california):
    n, base_buses = california
    writer = WriteBalancingArea(n, base_buses)
    demand = make_demand(CISO=[1000.0, 2000.0], PACW=[500.0, 500.0])

    out = writer.dissagregate_demand(demand, "ba")

    assert out.sum(axis=1).tolist() == pytest.approx([1050.0, 2050.0])  # all of CISO, a tenth of PACW
    assert out["c1"].tolist() == pytest.approx([350.0, 650.0])
    assert out["c2"].tolist() == pytest.approx([700.0, 1400.0])


def test_without_laf_ba_a_cut_area_brings_in_everything(california):
    """A base network built before LAF_ba existed is normalised over its own buses."""
    n, base_buses = california
    writer = WriteBalancingArea(n, base_buses.drop(columns="LAF_ba"))
    demand = make_demand(CISO=[1000.0, 2000.0], PACW=[500.0, 500.0])

    out = writer.dissagregate_demand(demand, "ba")

    assert out.sum(axis=1).tolist() == pytest.approx([1500.0, 2500.0])


def test_laf_ba_above_one_is_rejected(california):
    n, base_buses = california
    base_buses.loc["ca3", "LAF_ba"] = 1.5
    with pytest.raises(ValueError, match="LAF_ba sums to more than one"):
        WriteBalancingArea(n, base_buses)


# --- the column through the network stages -------------------------------------

#: interconnect bus: (sub_id, balancing_area, load_weight). or1 lies outside the footprint.
NATIONAL = {
    "ca1": ("1", "CISO-PGAE", 20.0),
    "ca2": ("1", "CISO-PGAE", 10.0),
    "ca3": ("2", "BANC", 10.0),
    "ca4": ("3", "CISO-SCE", 70.0),
    "ca5": ("4", "PACW", 10.0),
    "or1": ("9", "PACW", 90.0),
}

#: substation -> cluster bus. c1 holds a CISO and the BANC substation, c2 CISO and the PACW one.
CLUSTERS = {"1": "c1", "2": "c1", "3": "c2", "4": "c2"}


def make_footprint_base_network():
    """The base network of a footprint holding all of CISO and BANC and a tenth of PACW."""
    gdf = pd.DataFrame.from_dict(NATIONAL, orient="index", columns=["sub_id", "balancing_area", "load_weight"])
    laf_ba = ba_load_allocation_factors(gdf)
    inside = [b for b in NATIONAL if b != "or1"]

    n = pypsa.Network()
    n.add("Bus", inside, v_nom=230.0, x=0.0, y=0.0)
    for col in ("sub_id", "balancing_area", "load_weight"):
        n.buses[col] = gdf.loc[inside, col]
    n.buses["LAF_ba"] = laf_ba.loc[inside]
    for col, value in {
        "interconnect": "Western",
        "state": "CA",
        "country": "US",
        "county": "c",
        "reeds_zone": "p9",
        "reeds_ba": "CISO",
        "reeds_state": "CA",
        "Pd": 1.0,
        "LAF_state": 0.25,
    }.items():
        n.buses[col] = value
    for i, (bus0, bus1) in enumerate([("ca1", "ca2"), ("ca1", "ca3"), ("ca3", "ca4"), ("ca4", "ca5")]):
        n.add("Line", f"l{i}", bus0=bus0, bus1=bus1, x=0.1, r=0.01, s_nom=100.0, length=1.0)
    return n


def test_laf_ba_is_summed_onto_the_bus_a_transformer_is_folded_into():
    n = pypsa.Network()
    n.add("Bus", ["hv", "lv"], v_nom=[230.0, 115.0])
    n.buses["LAF_ba"] = [0.25, 0.5]
    n.add("Transformer", "t", bus0="hv", bus1="lv", s_nom=100.0, x=0.1)

    n, _ = remove_transformers(n)

    assert n.buses.LAF_ba.to_dict() == {"lv": pytest.approx(0.75)}


def test_laf_ba_is_summed_through_substations_and_clusters():
    """
    Buses merged into one substation or cluster carry different shares; pypsa's
    default strategy (``consense``) would refuse them, so both stages must sum.
    """
    base = make_footprint_base_network()
    substations, _ = aggregate_to_substations(base, base.buses.sub_id.rename("sub_id"), "reeds_zone")
    assert substations.buses.LAF_ba.to_dict() == pytest.approx({"1": 0.3, "2": 1.0, "3": 0.7, "4": 0.1})

    substations.buses["load_weight"] = substations.buses.load_weight.astype(float)
    clustering = clustering_for_n_clusters(
        substations,
        0,
        custom_busmap=pd.Series(CLUSTERS).reindex(substations.buses.index),
        aggregation_strategies={},
        weighting_strategy="population",
    )
    assert clustering.n.buses.LAF_ba.to_dict() == pytest.approx({"c1": 1.3, "c2": 0.8})
    assert clustering.n.buses.LAF_ba.sum() == pytest.approx(base.buses.LAF_ba.sum())


def test_cut_area_share_from_the_base_network_on_disk(tmp_path):
    """End to end from elec_base_network.nc: the cut area brings in a tenth, the others all."""
    base = make_footprint_base_network()
    path = tmp_path / "elec_base_network.nc"
    base.export_to_netcdf(path)
    base.buses.sub_id.rename("sub_id").to_csv(tmp_path / "busmap_b.csv")
    pd.Series(CLUSTERS, name="cluster_bus").to_csv(tmp_path / "busmap_s.csv")
    base_buses = load_base_buses(str(path), tmp_path / "busmap_b.csv", tmp_path / "busmap_s.csv")
    assert "LAF_ba" in base_buses

    n = pypsa.Network()
    n.add("Bus", ["c1", "c2"], interconnect="Western")
    out = WriteBalancingArea(n, base_buses).dissagregate_demand(
        make_demand(CISO=[100.0, 200.0], BANC=[8.0, 9.0], PACW=[50.0, 60.0]),
        "ba",
    )

    assert out.sum(axis=1).tolist() == pytest.approx([113.0, 215.0])  # CISO + BANC + PACW / 10
    assert out["c1"].tolist() == pytest.approx([38.0, 69.0])  # 30 % of CISO, all of BANC
    assert out["c2"].tolist() == pytest.approx([75.0, 146.0])  # 70 % of CISO, 10 % of PACW


# --- how build_base_network sets LAF_ba ----------------------------------------

#: national bus file: bus_id -> (interconnect, reeds_state, balancing_area, load_weight).
#: Bus 6 is an Eastern bus inside the NWMT polygon, as some Montana buses are.
NATIONAL_FILE = {
    1: ("Western", "CA", "CISO-PGAE", 30.0),
    2: ("Western", "CA", "CISO-SCE", 70.0),
    3: ("Western", "CA", "PACW", 10.0),
    4: ("Western", "OR", "PACW", 90.0),
    5: ("Western", "MT", "NWMT", 50.0),
    6: ("Eastern", "MT", "NWMT", 50.0),
}


def interconnect_network(interconnect="Western"):
    """The buses of one interconnect, read from the national bus file as build_base_network does."""
    gdf = pd.DataFrame.from_dict(
        NATIONAL_FILE,
        orient="index",
        columns=["interconnect", "reeds_state", "balancing_area", "load_weight"],
    )
    for col, value in {
        "Pd": 1.0,
        "baseKV": 230.0,
        "state": "x",
        "country": "US",
        "county": "c",
        "reeds_zone": "p",
        "reeds_ba": "p",
        "lon": 0.0,
        "lat": 0.0,
    }.items():
        gdf[col] = value
    gdf["sub_id"] = gdf.index
    n = add_buses_from_file(pypsa.Network(), gdf, interconnect, offshore_sub_id_min=None)
    n.buses["reeds_state"] = gdf.reeds_state.set_axis(gdf.index.astype(str)).reindex(n.buses.index)
    return n


def row_sums(n):
    return n.buses.LAF_ba.groupby(n.buses.balancing_area.replace({"^CISO.*": "CISO"}, regex=True)).sum()


def test_footprint_cutting_an_area_keeps_its_share_inside():
    n = filter_to_model_topology(interconnect_network(), {"reeds_state": ["CA"]})
    assert row_sums(n).to_dict() == pytest.approx({"CISO": 1.0, "PACW": 0.1})


def test_whole_interconnect_has_every_area_at_one():
    """The Eastern bus in the NWMT polygon does not count: NWMT's EIA demand is western."""
    n = filter_to_model_topology(interconnect_network(), None)
    assert row_sums(n).to_dict() == pytest.approx({"CISO": 1.0, "PACW": 1.0, "NWMT": 1.0})


def test_usa_counts_every_bus():
    n = filter_to_model_topology(interconnect_network("usa"), None)
    assert row_sums(n).to_dict() == pytest.approx({"CISO": 1.0, "PACW": 1.0, "NWMT": 1.0})
    assert n.buses.LAF_ba.loc[["5", "6"]].tolist() == pytest.approx([0.5, 0.5])


def test_blank_area_with_load_weight_still_warns(california, caplog):
    n, base_buses = california
    base_buses.loc["ca4"] = {"balancing_area": None, "load_weight": 5.0, "LAF_ba": 0.0, "bus": "c1"}
    with caplog.at_level(logging.WARNING):
        WriteBalancingArea(n, base_buses)
    assert "1 buses have demand weight but no balancing area" in caplog.text


def test_missing_laf_ba_is_logged(california, caplog):
    n, base_buses = california
    with caplog.at_level(logging.WARNING):
        WriteBalancingArea(n, base_buses.drop(columns="LAF_ba"))
    assert "no LAF_ba column" in caplog.text
