"""The p19 - p20 interface that cluster_network adds where the ReEDS ITLs have none.

It is an ordinary ITL pair built by ``add_itls``, priced from the ReEDS cost table,
with a ``p_nom_max`` that records its capacity cap on every link of the interface.
"""

import logging
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pypsa
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cluster_network
from _helpers import calculate_annuity
from cluster_network import (
    P19_P20_EXISTING_MW,
    P19_P20_INTERFACE,
    P19_P20_MAX_EXPANSION_MW,
    convert_to_transport,
)

pytestmark = pytest.mark.fast

HORIZONS = [2030, 2040, 2050]
LIFETIME = 60
COST_TABLE = (
    Path(__file__).resolve().parents[2]
    / "repo_data/ReEDS_Constraints/transmission/transmission_distance_cost_500kVac_ba.csv"
)
P19_LINKS = [
    f"{P19_P20_INTERFACE}{suffix}" for suffix in ["_fwd", "_rev", "_fwd_2040", "_rev_2040", "_fwd_2050", "_rev_2050"]
]


def _zonal_network():
    """Three ReEDS zones, p19 - p20 - p21, as clustering on ``reeds_zone`` leaves them."""
    n = pypsa.Network()
    zones = ["p19", "p20", "p21"]
    n.add("Bus", zones, x=[-100.0, -101.0, -102.0], y=40.0, carrier="AC")
    n.buses["reeds_zone"] = zones
    n.add("Line", "p20-p21", bus0="p20", bus1="p21", x=0.1, s_nom=100)
    return n


def _transport(tmp_path, monkeypatch, itl_rows):
    """Run convert_to_transport on the three-zone network with the ITLs ``itl_rows``."""
    itl_fn = tmp_path / "itl.csv"
    pd.DataFrame(itl_rows, columns=["interface", "r", "rr", "MW_f0", "MW_r0"]).to_csv(itl_fn, index=False)
    clustering = SimpleNamespace(n=_zonal_network())
    # add_itls writes to the module's global clustering, as cluster_network's main block sets it
    monkeypatch.setattr(cluster_network, "clustering", clustering, raising=False)
    convert_to_transport(
        clustering,
        itl_fn,
        COST_TABLE,
        None,
        None,
        "reeds_zone",
        None,
        HORIZONS,
        LIFETIME,
    )
    return clustering.n


ITLS = [["p20||p21", "p20", "p21", 1000.0, 900.0]]


@pytest.fixture
def tied(tmp_path, monkeypatch):
    return _transport(tmp_path, monkeypatch, ITLS)


def test_p19_gets_a_fwd_rev_pair_with_vintages(tied):
    links = tied.links
    assert not links.index.str.startswith("p19_to_p20").any()
    assert set(P19_LINKS) <= set(links.index)

    p19 = links.loc[P19_LINKS]
    assert (p19.carrier == "AC").all()
    assert (p19.p_min_pu == 0.0).all()
    assert not p19.p_nom_extendable.any()
    assert p19.bus0.tolist() == ["p19", "p20"] * 3
    assert p19.bus1.tolist() == ["p20", "p19"] * 3
    assert p19.build_year.tolist() == [2030, 2030, 2040, 2040, 2050, 2050]
    assert p19.p_nom.tolist() == [P19_P20_EXISTING_MW] * 2 + [0.0] * 4
    assert p19.p_nom_min.tolist() == [P19_P20_EXISTING_MW] * 2 + [0.0] * 4
    assert (p19.lifetime == LIFETIME).all()


def test_p19_is_priced_from_the_reeds_table_row(tied):
    """p19,p20,239.51 miles,366933.01 USD2004/MW: annualized, inflated and halved per direction."""
    p19 = tied.links.loc[P19_LINKS]
    usd2023_per_mw_yr = calculate_annuity(60, 0.044) * 366933.01 * (314.54 / 188.9)

    assert p19.capital_cost.to_numpy() == pytest.approx(usd2023_per_mw_yr / 2)
    assert p19.capital_cost.iloc[0] > 0
    assert p19.length.to_numpy() == pytest.approx(239.51 * 1.6093)
    assert p19.efficiency.to_numpy() == pytest.approx(1 - 239.51 / 100 * 0.01)


def test_p19_is_priced_like_an_interface_from_the_itl_table(tmp_path, monkeypatch, tied):
    """The same links as when the ITL table itself held a 300 MW p19||p20 row."""
    listed = _transport(
        tmp_path,
        monkeypatch,
        [*ITLS, ["p19||p20", "p19", "p20", 300.0, 300.0]],
    )
    columns = ["bus0", "bus1", "p_nom", "p_nom_min", "capital_cost", "efficiency", "length", "build_year"]
    pd.testing.assert_frame_equal(tied.links.loc[P19_LINKS, columns], listed.links.loc[P19_LINKS, columns])
    # a listed interface carries no cap
    assert (listed.links.loc[P19_LINKS, "p_nom_max"] == float("inf")).all()


def test_p19_links_record_the_gross_cap(tied):
    p_nom_max = tied.links.p_nom_max
    assert (p_nom_max[P19_LINKS] == P19_P20_EXISTING_MW + P19_P20_MAX_EXPANSION_MW).all()
    assert P19_P20_EXISTING_MW + P19_P20_MAX_EXPANSION_MW == 1300.0
    # the other interfaces are not capped
    assert (p_nom_max.drop(P19_LINKS) == float("inf")).all()


def test_p19_is_not_disconnected(tmp_path, monkeypatch, caplog):
    with caplog.at_level(logging.WARNING, logger=cluster_network.logger.name):
        n = _transport(tmp_path, monkeypatch, ITLS)
    assert not [r.message for r in caplog.records if "disconnected" in r.message]
    assert "p19" in n.buses.index
