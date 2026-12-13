"""Ties for zones the ReEDS ITLs leave without transfer capacity (cluster_network)."""

import sys
from pathlib import Path

import pandas as pd
import pypsa
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cluster_network
from cluster_network import isolated_zone_ties, tie_isolated_zones

pytestmark = pytest.mark.fast

#: Five zones on a line, 1 degree apart: a - b - c - d - e.
COORDS = pd.DataFrame({"x": [0.0, 1.0, 2.0, 3.0, 4.0], "y": 0.0}, index=list("abcde"))


def adjacency(*pairs):
    return pd.DataFrame(list(pairs), columns=["r", "rr"])


def test_tied_to_the_adjacent_zone_with_the_largest_capacity():
    capacity = pd.Series({"a": 100.0, "b": 0.0, "c": 500.0, "d": 900.0, "e": 0.0})
    peak = pd.Series({"a": 10.0, "b": 40.0, "c": 10.0, "d": 10.0, "e": 0.0})
    # d has the most capacity but is not adjacent to b; e has no demand.
    ties = isolated_zone_ties(capacity, peak, adjacency(("a", "b"), ("c", "b"), ("d", "e")), COORDS)
    assert ties.to_dict("records") == [{"interface": "b||c", "r": "b", "rr": "c", "mw_f0": 40.0, "mw_r0": 40.0}]


def test_nearest_zone_wins_a_draw():
    coords = COORDS.copy()
    coords.loc["c", "x"] = 5.0
    capacity = pd.Series({"a": 300.0, "b": 0.0, "c": 300.0})
    peak = pd.Series({"b": 7.0})
    ties = isolated_zone_ties(capacity, peak, adjacency(("a", "b"), ("b", "c")), coords.loc[list("abc")])
    assert ties.rr.tolist() == ["a"]


def test_chain_is_tied_inwards_and_the_first_tie_carries_both_demands():
    capacity = pd.Series({"a": 200.0, "b": 0.0, "c": 0.0})
    peak = pd.Series({"a": 50.0, "b": 30.0, "c": 20.0})
    ties = isolated_zone_ties(capacity, peak, adjacency(("a", "b"), ("b", "c")), COORDS.loc[list("abc")])
    assert ties.set_index("interface").mw_f0.to_dict() == {"b||a": 50.0, "c||b": 20.0}


def test_zone_with_no_connected_neighbour_stays_untied():
    capacity = pd.Series({"a": 200.0, "b": 0.0, "c": 0.0})
    peak = pd.Series({"b": 30.0, "c": 20.0})
    # c is adjacent to nothing in the network
    ties = isolated_zone_ties(capacity, peak, adjacency(("a", "b"), ("c", "z")), COORDS.loc[list("abc")])
    assert ties.r.tolist() == ["b"]


def test_no_isolated_zone_gives_an_empty_table():
    ties = isolated_zone_ties(pd.Series({"a": 1.0, "b": 2.0}), pd.Series({"a": 5.0}), adjacency(("a", "b")), COORDS)
    assert ties.empty
    assert list(ties.columns) == ["interface", "r", "rr", "mw_f0", "mw_r0"]


@pytest.fixture
def network():
    """Zones a - b - c - d. Only a-b has capacity; b-c is in the ITL table with a zero limit."""
    n = pypsa.Network()
    n.set_snapshots(range(3))
    for zone in "abcd":
        n.add("Bus", zone, x=COORDS.at[zone, "x"], y=0.0)
    n.add("Load", list("abcd"), bus=list("abcd"), p_set=pd.DataFrame({"a": 5.0, "b": 5.0, "c": [1, 8, 3], "d": 2.0}))
    for name, bus0, bus1, p_nom in (
        ("a||b_fwd", "a", "b", 100.0),
        ("a||b_rev", "b", "a", 100.0),
        ("b||c_fwd", "b", "c", 0.0),
        ("b||c_rev", "c", "b", 0.0),
    ):
        n.add("Link", name, bus0=bus0, bus1=bus1, p_nom=p_nom, p_nom_min=p_nom, carrier="AC")
    return n


def test_network_step_raises_a_zero_interface_and_adds_a_new_one(network, monkeypatch):
    added = []
    monkeypatch.setattr(cluster_network, "add_itls", lambda buses, itls, *args: added.append(itls))
    ties = tie_isolated_zones(
        network,
        network.buses,
        adjacency(("a", "b"), ("b", "c"), ("c", "d")),
        None,
        [2030],
        60,
    )
    # c (peak 8) hangs off b through the existing interface and carries d (peak 2) as well
    assert ties.set_index("interface").mw_f0.to_dict() == {"c||b": 10.0, "d||c": 2.0}
    assert network.links.loc[["b||c_fwd", "b||c_rev"], "p_nom"].tolist() == [10.0, 10.0]
    assert network.links.loc[["b||c_fwd", "b||c_rev"], "p_nom_min"].tolist() == [10.0, 10.0]
    assert [itls.interface.tolist() for itls in added] == [["d||c"]]
