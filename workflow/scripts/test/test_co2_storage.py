"""
Test the CO2 storage, CO2 network and DAC components of ``add_extra_components``.

``add_co2_storage`` sends the CO2 captured by CCS plants to the capture bus of
their node, and in electricity-only studies vents what is not captured to an
atmosphere bus. ``add_dac`` adds one DAC per node with a CC plant, and
``add_co2_network`` links the capture buses along the transmission lines.
"""

import os
import sys

import pandas as pd
import pypsa
import pytest

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from _helpers import get_multiindex_snapshots
from add_extra_components import add_co2_network, add_co2_storage, add_dac
from opts._helpers import get_region_buses

GAS, COAL = 0.2, 0.3  # t CO2 / MWh_th
COSTS = pd.DataFrame({"co2_emissions": [GAS, COAL]}, index=["gas", "coal"])


def config(granularity: str = "node") -> dict:
    return {
        "plotting": {
            "tech_colors": {"co2": "#000000", "dac": "#000000"},
            "nice_names": {"co2": "CO2", "dac": "DAC"},
        },
        "dac": {
            "granularity": granularity,
            "capital_cost": 1e6,
            "lifetime": 20,
            "discount_rate": 0.07,
            "electricity_input": 2.5,
        },
        "co2": {"network": {"capital_cost": 1e6, "lifetime": 40, "discount_rate": 0.07, "marginal_cost": 4}},
        "model_topology": {"transmission_network": "reeds"},
    }


@pytest.fixture
def storage_csv(tmp_path):
    """CO2 storage of both nodes, listed in the opposite order of the CCS plants."""
    fn = tmp_path / "co2_storage.csv"
    storage = pd.DataFrame({"node": ["p2", "p1"], "potential [MtCO2]": [10, 20], "cost [USD/tCO2]": [5, 10]})
    storage.to_csv(fn, index=False)
    return str(fn)


def network() -> pypsa.Network:
    """Two nodes linked by an AC link, the first with a gas and a coal CCS plant."""
    n = pypsa.Network()
    n.snapshots = get_multiindex_snapshots(
        sns_config={"start": "2030-01-01 00:00", "end": "2030-01-01 01:00", "inclusive": "both"},
        invest_periods=[2030],
    )
    n.set_investment_periods(periods=[2030])
    n.add("Bus", ["p1", "p2"], carrier="AC")
    n.add("Link", "p1||p2", bus0="p1", bus1="p2", carrier="AC", length=100)
    n.add("Carrier", ["CCGT-95CCS", "coal-99CCS"], color="#000000", nice_name=["CCGT 95% CCS", "Coal 99% CCS"])
    return n


@pytest.fixture
def elec_network():
    """CCS plants as generators, as in electricity-only studies."""
    n = network()
    n.add(
        "Generator",
        ["p1 CCGT-95CCS_2030", "p1 coal-99CCS_2030", "p2 CCGT-95CCS_2030"],
        bus=["p1", "p1", "p2"],
        carrier=["CCGT-95CCS", "coal-99CCS", "CCGT-95CCS"],
        efficiency=[0.5, 0.4, 0.5],
        capital_cost=100,
    )
    n.generators_t.p_max_pu["p1 CCGT-95CCS_2030"] = 0.9
    return n


@pytest.fixture
def sector_network():
    """CCS plants as links drawing fuel from state buses, as in sector studies."""
    n = network()
    n.add("Bus", ["UT gas", "UT coal", "UT pwr-co2"])
    n.add(
        "Link",
        ["p1 CCGT-95CCS_2030", "p2 coal-99CCS_2030"],
        bus0=["UT gas", "UT coal"],
        bus1=["p1", "p2"],
        bus2="UT pwr-co2",
        carrier=["CCGT-95CCS", "coal-99CCS"],
        efficiency=[0.5, 0.4],
        capital_cost=100,
    )
    n.links_t.p_max_pu["p1 CCGT-95CCS_2030"] = 0.9
    return n


# electricity-only studies


@pytest.mark.parametrize(
    "regions",
    [
        {"reeds_state": ["UT", "UT"]},
        {
            "reeds_state": ["UT", "CO"],
            "reeds_zone": ["z1", "z2"],
            "nerc_reg": ["n1", "n2"],
            "country": ["US", "US"],
            "region": ["r1", "r2"],
        },
    ],
    ids=["state-only", "multiple-regions"],
)
def test_cc_generators_keep_their_regions(elec_network, storage_csv, regions):
    """Splitting the plant buses must preserve regional generator membership."""
    n = elec_network
    for column, labels in regions.items():
        n.buses[column] = labels
    n.buses["interconnect"] = "Western"
    n.buses["x"] = [-111.0, -109.0]
    n.buses["y"] = [39.0, 40.0]
    original = n.generators.bus.copy()

    def members(region):
        buses = get_region_buses(n, [region]).index
        return set(n.generators.index[n.generators.bus.isin(buses)])

    labels = {label for values in regions.values() for label in values}
    before = {region: members(region) for region in labels | {"western", "all"}}
    assert len(before["UT"]) == (3 if regions["reeds_state"][1] == "UT" else 2)
    add_co2_storage(n, config(), storage_csv, COSTS, sector=False)

    for region, expected in before.items():
        assert members(region) == expected
    for plant, node in original.items():
        assert n.generators.at[plant, "bus"] == plant
        assert n.buses.at[plant, "carrier"] == n.generators.at[plant, "carrier"]
        assert n.buses.loc[plant, ["x", "y"]].equals(n.buses.loc[node, ["x", "y"]])


def test_cc_generators_vent_and_capture_at_their_node(elec_network, storage_csv):
    n = elec_network
    add_co2_storage(n, config(), storage_csv, COSTS, sector=False)

    cc = n.links.loc[["p1 CCGT-95CCS_2030", "p1 coal-99CCS_2030", "p2 CCGT-95CCS_2030"]]
    assert cc.bus1.tolist() == ["p1", "p1", "p2"]
    assert cc.bus2.tolist() == ["p1 atmosphere", "p1 atmosphere", "p2 atmosphere"]
    assert cc.bus3.tolist() == ["p1 co2 capture", "p1 co2 capture", "p2 co2 capture"]
    # one atmosphere store per node, however many plants vent to it
    assert sorted(n.stores.index[n.stores.index.str.endswith("atmosphere")]) == ["p1 atmosphere", "p2 atmosphere"]


def test_cc_generators_keep_their_name_carrier_and_cost(elec_network, storage_csv):
    """Carrier-keyed policies (RPS, CES, capacity targets) must still find the plants (#869)."""
    n = elec_network
    add_co2_storage(n, config(), storage_csv, COSTS, sector=False)

    assert n.generators.at["p1 CCGT-95CCS_2030", "bus"] == "p1 CCGT-95CCS_2030"
    assert n.generators.at["p1 CCGT-95CCS_2030", "carrier"] == "CCGT-95CCS"
    assert n.generators_t.p_max_pu.columns.tolist() == ["p1 CCGT-95CCS_2030"]
    # the capital cost excludes CO2 transport and storage to begin with
    assert (n.generators.capital_cost == 100).all()
    assert not n.carriers.index.str.endswith("CC").any()
    n.consistency_check(strict=["unknown_buses"])


def test_one_national_atmosphere(elec_network, storage_csv):
    n = elec_network
    add_co2_storage(n, config("nation"), storage_csv, COSTS, sector=False)

    assert (n.links.loc[n.links.bus2.str.endswith("atmosphere"), "bus2"] == "atmosphere").all()
    assert n.stores.index[n.stores.index.str.endswith("atmosphere")].tolist() == ["atmosphere"]


def test_one_dac_per_node_with_a_cc_generator(elec_network, storage_csv):
    n = elec_network
    add_co2_storage(n, config(), storage_csv, COSTS, sector=False)
    add_dac(n, config(), sector=False)

    dac = n.links[n.links.carrier == "dac"].sort_index()
    assert dac.index.tolist() == ["p1 dac", "p2 dac"]
    assert dac.bus0.tolist() == ["p1 atmosphere", "p2 atmosphere"]
    assert dac.bus1.tolist() == ["p1 co2 capture", "p2 co2 capture"]
    assert dac.bus2.tolist() == ["p1", "p2"]


def test_co2_network_follows_the_ac_links(elec_network, storage_csv):
    n = elec_network
    add_co2_storage(n, config(), storage_csv, COSTS, sector=False)
    add_co2_network(n, config())

    transport = n.links.loc["p1||p2 co2 transport"]
    assert (transport.bus0, transport.bus1) == ("p1 co2 capture", "p2 co2 capture")


# sector studies


def test_ccs_links_capture_at_their_node(sector_network, storage_csv):
    n = sector_network
    add_co2_storage(n, config(), storage_csv, COSTS, sector=True)

    cc = n.links.loc[["p1 CCGT-95CCS_2030", "p2 coal-99CCS_2030"]]
    assert cc.bus4.tolist() == ["p1 co2 capture", "p2 co2 capture"]
    # the links keep their name, carrier and capital cost (#869)
    assert cc.carrier.tolist() == ["CCGT-95CCS", "coal-99CCS"]
    assert (cc.capital_cost == 100).all()
    assert n.links_t.p_max_pu.columns.tolist() == ["p1 CCGT-95CCS_2030"]
    n.consistency_check(strict=["unknown_buses"])


# CO2 of the CCS plants


def test_cc_generators_vent_the_uncaptured_share(elec_network, storage_csv):
    """Per MWh of electricity, a plant burns CO2 intensity / efficiency, of which it captures its CC level."""
    n = elec_network
    add_co2_storage(n, config(), storage_csv, COSTS, sector=False)

    cc = n.links.loc[["p1 CCGT-95CCS_2030", "p1 coal-99CCS_2030"]]
    burnt = pd.Series([GAS / 0.5, COAL / 0.4], index=cc.index)
    assert cc.efficiency2.tolist() == pytest.approx((burnt * [0.05, 0.01]).tolist())
    assert cc.efficiency3.tolist() == pytest.approx((burnt * [0.95, 0.99]).tolist())


def test_ccs_links_vent_the_uncaptured_share(sector_network, storage_csv):
    """Per MWh of fuel drawn, a link burns the fuel's CO2 intensity, of which it captures its CC level."""
    n = sector_network
    add_co2_storage(n, config(), storage_csv, COSTS, sector=True)

    cc = n.links.loc[["p1 CCGT-95CCS_2030", "p2 coal-99CCS_2030"]]
    assert cc.efficiency2.tolist() == pytest.approx([GAS * 0.05, COAL * 0.01])
    assert cc.efficiency4.tolist() == pytest.approx([GAS * 0.95, COAL * 0.99])


def test_coal_ccs_links_emit_coal_co2():
    from add_sectors import get_pwr_co2_intensity

    costs = pd.DataFrame({"co2_emissions": [GAS, COAL]}, index=["gas", "coal"])
    assert get_pwr_co2_intensity("coal-99CCS", costs) == pytest.approx(COAL * 0.01)
    assert get_pwr_co2_intensity("CCGT-95CCS", costs) == pytest.approx(GAS * 0.05)
