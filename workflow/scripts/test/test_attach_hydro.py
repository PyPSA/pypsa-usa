"""Unit tests for attach_hydro: EIA-860 hydro capacity with Breakthrough hourly shapes.

Layout (longitude, latitude 40):

* bus 1: EIA hydro unit ``A`` at -120.0 (100 MW, built 1950) and unit ``C`` at
  -119.0 (300 MW, built 1990). Breakthrough site 10 sits at ``A`` and site 30
  at ``C``.
* bus 2: EIA hydro unit ``B`` at -118.2 (50 MW, built 2000) and pumped storage
  unit ``P`` at -118.0 (400 MW). Breakthrough site 20 sits 1 km from ``P``.

Site 20 is closer to ``P`` than to any conventional unit, so it gives no shape
and ``B`` takes the shape of the next site, 30, although 20 is nearer.
"""

import os
import sys

import numpy as np
import pandas as pd
import pypsa
import pytest

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from add_electricity import _eia860_2016_hydro_capacity_by_state, attach_hydro

pytestmark = pytest.mark.fast

HOURS = pd.date_range("2016-01-01", periods=4, freq="h", name="UTC")


def write_eia860(paths, rows, other=()):
    """Write a PUDL ``out_eia__yearly_generators.parquet`` into ``paths["pudl"]``.

    ``rows`` are (state code, prime mover, nameplate MW) of generators existing in 2016;
    ``other`` adds (state code, prime mover, MW, operational status, year) rows.
    """
    rows = [(*row, "existing", 2016) for row in rows] + list(other)
    frame = pd.DataFrame(rows, columns=["state", "prime_mover_code", "capacity_mw", "operational_status", "year"])
    frame["report_date"] = pd.to_datetime(frame.pop("year").astype(str) + "-01-01")
    frame["capacity_mw"] = frame["capacity_mw"].astype(float)
    paths["pudl"].mkdir(exist_ok=True)
    frame.to_parquet(paths["pudl"] / "out_eia__yearly_generators.parquet", index=False)


@pytest.fixture
def breakthrough(tmp_path):
    """Breakthrough plant.csv, hydro.csv and this network's bus2sub.csv."""
    plants = pd.DataFrame(
        {
            "bus_id": [101, 102, 103, 104, 105, 999],
            "Pmax": [80.0, 20.0, 500.0, 200.0, 0.0, 70.0],
            "type": ["hydro", "hydro", "hydro", "hydro", "hydro", "hydro"],
            "interconnect": ["Western"] * 6,
        },
        index=pd.Index([1, 2, 3, 4, 5, 6], name="plant_id"),
    )
    # site 10 holds plants 1 and 2; 999 is a raw bus of another interconnect
    bus2sub = pd.DataFrame(
        {
            "Bus": [101, 102, 103, 104, 105],
            "sub_id": [10.0, 10.0, 20.0, 30.0, 30.0],
            "x": [-120.0, -120.0, -118.01, -119.0, -119.0],
            "y": [40.0, 40.0, 40.0, 40.0, 40.0],
        },
    )
    profiles = pd.DataFrame(
        {
            "1": [40.0, 80.0, 0.0, 120.0],
            "2": [10.0, 20.0, 0.0, 30.0],  # site 10: 0.5, 1.0, 0.0 and 1.5 clipped to 1.0
            "3": [75.0, 75.0, 75.0, 75.0],  # generic pumped storage profile
            "4": [50.0, 100.0, 150.0, 200.0],  # site 30: 0.25 ... 1.0
            "5": [0.0, 0.0, 0.0, 0.0],
            "6": [70.0, 70.0, 70.0, 70.0],
        },
        index=HOURS,
    )
    # Breakthrough's own bus -> zone -> state tables: site 20 is in California, the rest in Oregon
    buses = pd.DataFrame({"zone_id": [1, 1, 2, 1, 1, 1]}, index=pd.Index([101, 102, 103, 104, 105, 999], name="bus_id"))
    zones = pd.DataFrame({"state": ["Oregon", "California"]}, index=pd.Index([1, 2], name="zone_id"))
    paths = {name: tmp_path / f"{name}.csv" for name in ["plant", "hydro", "bus2sub", "ps_list", "bus", "zone"]}
    paths["pudl"] = tmp_path / "pudl"
    plants.to_csv(paths["plant"])
    profiles.to_csv(paths["hydro"])
    bus2sub.to_csv(paths["bus2sub"], index=False)
    pd.DataFrame({"PlantIDs": []}).to_csv(paths["ps_list"], index=False)
    buses.to_csv(paths["bus"])
    zones.to_csv(paths["zone"])
    write_eia860(paths, [("OR", "HY", 300.0)])  # no pumped storage: no shape is scaled
    return paths


@pytest.fixture
def plants():
    return pd.DataFrame(
        {
            "carrier": ["hydro", "hydro", "hydro", "hydro", "CCGT"],
            "prime_mover_code": ["HY", "HY", "HY", "PS", "CT"],
            "bus_assignment": ["1", "1", "2", "2", "2"],
            "p_nom": [100.0, 300.0, 50.0, 400.0, 500.0],
            "longitude": [-120.0, -119.0, -118.2, -118.0, -118.0],
            "latitude": [40.0, 40.0, 40.0, 40.0, 40.0],
            "build_year": [1950, 1990, 2000, 1970, 2010],
            # filter_plants_by_region joins the bus region's x/y onto each plant
            "x": [0.0, 0.0, 0.0, 0.0, 0.0],
            "y": [0.0, 0.0, 0.0, 0.0, 0.0],
        },
        index=["A", "C", "B", "P", "G"],
    )


@pytest.fixture
def network():
    n = pypsa.Network()
    n.set_snapshots(HOURS)
    n.add("Bus", ["1", "2"], x=[-119.5, -118.1], y=[40.0, 40.0])
    return n


def attach(n, plants, paths):
    attach_hydro(
        n,
        plants,
        str(paths["plant"]),
        str(paths["hydro"]),
        str(paths["bus2sub"]),
        str(paths["ps_list"]),
        str(paths["plant"]),
        str(paths["bus"]),
        str(paths["zone"]),
        _eia860_2016_hydro_capacity_by_state(str(paths["pudl"])),
    )
    return n.generators[n.generators.carrier == "hydro"]


def test_capacity_and_vintage_come_from_eia(network, plants, breakthrough):
    hydro = attach(network, plants, breakthrough)

    assert list(hydro.index) == ["1 hydro", "2 hydro"]
    assert list(hydro.bus) == ["1", "2"]
    # pumped storage (P) and the gas turbine (G) are not hydro generators
    assert hydro.p_nom.tolist() == [400.0, 50.0]
    assert hydro.p_nom_min.tolist() == [400.0, 50.0]
    assert not hydro.p_nom_extendable.any()
    # capacity-weighted: (100 * 1950 + 300 * 1990) / 400 = 1980
    assert hydro.build_year.tolist() == [1980, 2000]
    assert np.isinf(hydro.lifetime).all()
    assert (hydro.marginal_cost == 0).all()


def test_shape_is_the_capacity_weighted_mean_of_the_nearest_sites(network, plants, breakthrough):
    attach(network, plants, breakthrough)
    p_max_pu = network.generators_t.p_max_pu

    site_10 = np.array([0.5, 1.0, 0.0, 1.0])  # clipped at 1
    site_30 = np.array([0.25, 0.5, 0.75, 1.0])
    np.testing.assert_allclose(p_max_pu["1 hydro"], 0.25 * site_10 + 0.75 * site_30)


def test_sites_at_pumped_storage_give_no_shape(network, plants, breakthrough):
    attach(network, plants, breakthrough)

    # B is nearest to site 20, which lies at the pumped storage plant P
    np.testing.assert_allclose(network.generators_t.p_max_pu["2 hydro"], [0.25, 0.5, 0.75, 1.0])


def test_shapes_are_scaled_up_for_pumped_storage_in_the_2016_hydro_capacity(network, plants, breakthrough):
    # Oregon's 2016 EIA hydro is 200 + 100 MW conventional and 100 MW pumped storage,
    # so its shapes are scaled by 400 / 300, then clipped at 1. (Oregon's Breakthrough
    # Pmax, 300 MW, would give 300 / 200 instead.)
    write_eia860(breakthrough, [("OR", "HY", 200.0), ("OR", "HY", 100.0), ("OR", "PS", 100.0)])
    attach(network, plants, breakthrough)

    # B takes site 30: 0.25, 0.5, 0.75, 1.0 times 4 / 3
    np.testing.assert_allclose(network.generators_t.p_max_pu["2 hydro"], [1 / 3, 2 / 3, 1.0, 1.0])


def test_eastern_site_in_a_scaled_state_is_not_scaled(network, plants, breakthrough):
    # Oregon has a Western site (30) and here an Eastern one (10): only site 30 is scaled
    make_eastern(breakthrough, eastern=[1, 2])
    write_eia860(breakthrough, [("OR", "HY", 300.0), ("OR", "PS", 100.0)])
    attach(network, plants, breakthrough)

    site_10 = np.array([0.5, 1.0, 0.0, 1.0])  # 1.5 clipped at 1, not scaled
    site_30 = np.array([1 / 3, 2 / 3, 1.0, 1.0])  # 0.25 ... 1.0 times 4 / 3, clipped at 1
    np.testing.assert_allclose(network.generators_t.p_max_pu["1 hydro"], 0.25 * site_10 + 0.75 * site_30)


def test_state_without_conventional_hydro_is_not_scaled(network, plants, breakthrough):
    # only pumped storage in Oregon's 2016 EIA hydro: no finite factor, so no scaling
    write_eia860(breakthrough, [("OR", "PS", 100.0)])
    attach(network, plants, breakthrough)

    np.testing.assert_allclose(network.generators_t.p_max_pu["2 hydro"], [0.25, 0.5, 0.75, 1.0])


def test_eia860_2016_capacity_counts_only_generators_existing_in_2016(breakthrough):
    # other prime movers, other years, retired and proposed units are not counted
    write_eia860(
        breakthrough,
        [("OR", "HY", 200.0), ("OR", "PS", 100.0), ("OR", "WT", 50.0), ("CA", "HY", 80.5)],
        other=[
            ("OR", "PS", 1000.0, "retired", 2016),
            ("OR", "HY", 7.0, "proposed", 2016),
            ("OR", "HY", 9.0, "existing", 2017),
        ],
    )
    capacity = _eia860_2016_hydro_capacity_by_state(str(breakthrough["pudl"]))

    assert list(capacity.columns) == ["HY", "PS"]
    assert capacity.loc["Oregon"].tolist() == [200.0, 100.0]
    assert capacity.loc["California"].tolist() == [80.5, 0.0]
    assert len(capacity) == 2


def make_eastern(paths, eastern, listed=()):
    """Move Breakthrough plants ``eastern`` to the Eastern interconnection and list ``listed``."""
    plant = pd.read_csv(paths["plant"], index_col=0)
    plant.loc[list(eastern), "interconnect"] = "Eastern"
    plant.to_csv(paths["plant"])
    pd.DataFrame({"PlantIDs": list(listed)}).to_csv(paths["ps_list"], index=False)


def test_listed_eastern_plants_give_no_shape(network, plants, breakthrough):
    # plant 4 (site 30) sits at the conventional unit C, so the distance rule
    # would keep it; the list drops it, and A and C both take site 10
    make_eastern(breakthrough, eastern=[4], listed=[4])
    attach(network, plants, breakthrough)

    np.testing.assert_allclose(network.generators_t.p_max_pu["1 hydro"], [0.5, 1.0, 0.0, 1.0])


def test_unlisted_eastern_sites_at_pumped_storage_still_give_a_shape(network, plants, breakthrough):
    # site 20 lies at the pumped storage unit P but is Eastern and not listed,
    # so the distance rule does not drop it and B takes its shape (75 / 500)
    make_eastern(breakthrough, eastern=[3])
    attach(network, plants, breakthrough)
    np.testing.assert_allclose(network.generators_t.p_max_pu["2 hydro"], 0.15)


def test_without_pumped_storage_every_site_gives_a_shape(network, plants, breakthrough):
    attach(network, plants.drop("P"), breakthrough)

    np.testing.assert_allclose(network.generators_t.p_max_pu["2 hydro"], 0.15)
