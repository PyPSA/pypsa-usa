"""resource_region / region_level / cf_source on generators and storage units.

Toy network: 3 ``{simpl}`` buses clustered onto 1 cluster bus, 2 investment
periods x 24 h. The steps of the pipeline that set or copy the columns run on it
in order: ``add_electricity`` (own-bus VRE ``cf_source``, remote contracted units),
``cluster_network`` (``assign_pre_clustering_regions`` + ``clustering_for_n_clusters``)
and ``add_extra_components`` (``existing`` rows and new-build copies, vintage
copies, new-carrier and storage candidates).

The columns only describe where a row sits; no value the model reads changes,
which ``test_clustering_is_bit_identical_without_the_columns`` pins.
"""

import os
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pypsa
import pytest

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

import add_extra_components as aec
from add_electricity import REMOTE_PREFIX, attach_remote_units, build_remote_unit_bundle
from cluster_network import clustering_for_n_clusters
from resource_region import (
    CF_SOURCE_MEAN,
    GENERATOR_REGION_COLUMNS,
    LEVEL_CLUSTER,
    LEVEL_EXTERNAL,
    LEVEL_SIMPL,
    STORAGE_REGION_COLUMNS,
    assign_pre_clustering_regions,
    cluster_level_columns,
    external_level_columns,
    fill_region_columns,
    region_columns_of,
)

pytestmark = pytest.mark.fast

PERIODS = [2030, 2040]
SIMPL_BUSES = ["s1", "s2", "s3"]
CONVENTIONAL = ["CCGT"]
STORAGE = {"battery", "PHS"}

COSTS = pd.DataFrame(
    {
        "annualized_capex_fom": {"CCGT": 9e4, "solar": 4e4, "onwind": 5e4, "nuclear": 6e5, "4hr_battery_storage": 3e4},
        "opex_fixed_per_kw": {
            "CCGT": 20.0,
            "solar": 10.0,
            "onwind": 12.0,
            "nuclear": 100.0,
            "4hr_battery_storage": 25.0,
        },
        "opex_variable_per_mwh": {"CCGT": 2.0, "solar": 0.0, "onwind": 0.0, "nuclear": 3.0, "4hr_battery_storage": 0},
        "heat_rate_mmbtu_per_mwh": {
            "CCGT": 6.8,
            "solar": 0.0,
            "onwind": 0.0,
            "nuclear": 10.4,
            "4hr_battery_storage": 0,
        },
        "lifetime": {"CCGT": 30.0, "solar": 25.0, "onwind": 25.0, "nuclear": 60.0, "4hr_battery_storage": 15.0},
        "cost_recovery_period_years": {
            "CCGT": 30.0,
            "solar": 25.0,
            "onwind": 25.0,
            "nuclear": 60.0,
            "4hr_battery_storage": 15.0,
        },
        "marginal_cost": {"CCGT": 30.0, "solar": 0.0, "onwind": 0.0, "nuclear": 10.0, "4hr_battery_storage": 0.0},
        "efficiency": {"CCGT": 0.55, "solar": 1.0, "onwind": 1.0, "nuclear": 0.33, "4hr_battery_storage": 0.85},
        "co2_emissions": {"CCGT": 0.2, "solar": 0.0, "onwind": 0.0, "nuclear": 0.0, "4hr_battery_storage": 0.0},
    },
)


def _snapshots():
    stamps = []
    for period in PERIODS:
        stamps += list(pd.date_range(f"{period}-01-01", periods=24, freq="h"))
    times = pd.DatetimeIndex(stamps)
    return pd.MultiIndex.from_arrays([times.year, times], names=["period", "timestep"])


def toy_network(cf_source: bool = True) -> pypsa.Network:
    """Pre-clustering network as add_electricity leaves it (cf_source on own-bus VRE)."""
    n = pypsa.Network()
    n.set_snapshots(_snapshots())
    n.set_investment_periods(periods=PERIODS)
    for i, bus in enumerate(SIMPL_BUSES):
        n.add("Bus", bus, x=float(i), y=0.0, v_nom=230.0, carrier="AC")
    n.add("Carrier", ["solar", "onwind", "CCGT", "battery", "PHS"])

    source = (lambda bus: {"cf_source": bus}) if cf_source else (lambda bus: {})
    hours = np.arange(len(n.snapshots))
    for k, bus in enumerate(("s1", "s2")):
        profile = pd.Series(np.clip(np.sin((hours + 3 * k) / 24 * 2 * np.pi), 0, None), index=n.snapshots)
        n.add(
            "Generator",
            f"{bus} solar",
            bus=bus,
            carrier="solar",
            p_nom=10.0 * (k + 1),
            p_nom_extendable=True,
            p_nom_max=500.0,
            build_year=PERIODS[0],
            lifetime=25.0,
            p_max_pu=profile,
            **source(bus),
        )
    n.add(
        "Generator",
        "s3 onwind",
        bus="s3",
        carrier="onwind",
        p_nom=5.0,
        p_nom_extendable=True,
        p_nom_max=300.0,
        build_year=PERIODS[0],
        lifetime=25.0,
        p_max_pu=pd.Series(0.35, index=n.snapshots),
        **source("s3"),
    )
    for bus, p_nom in (("s1", 400.0), ("s2", 200.0)):
        n.add(
            "Generator",
            f"{bus} CCGT",
            bus=bus,
            carrier="CCGT",
            p_nom=p_nom,
            p_nom_extendable=True,
            build_year=2005,
            lifetime=40.0,
            efficiency=0.5,
            marginal_cost=30.0,
        )
    n.add("Load", SIMPL_BUSES, suffix=" load", bus=SIMPL_BUSES, p_set=50.0)

    n.add("StorageUnit", "1001_B1", bus="s1", carrier="battery", p_nom=20.0, max_hours=4.0, build_year=2020)
    n.add("StorageUnit", "1002_B1", bus="s2", carrier="battery", p_nom=30.0, max_hours=4.0, build_year=2021)
    n.add("StorageUnit", "2001", bus="s3", carrier="PHS", p_nom=100.0, max_hours=12.0, build_year=1980)
    return n


def remote_units() -> pd.DataFrame:
    """Two remote solar contracts: one at a bus with a solar profile, one without."""
    return pd.DataFrame(
        {
            "carrier": ["solar", "solar"],
            "bus": ["s1", "s3"],
            "p_nom": [15.0, 25.0],
            "build_year": [2019, 2020],
        },
        index=[REMOTE_PREFIX + "OWN", REMOTE_PREFIX + "MEAN"],
    )


def cluster(n: pypsa.Network, aggregate: set[str]) -> pypsa.Network:
    """What cluster_network's main does with the columns, onto one cluster bus ``c1``.

    Generators of ``aggregate`` are merged per (cluster bus, carrier); every
    other carrier keeps its rows. Storage is always merged per carrier.
    """
    carriers = set(n.generators.carrier)
    assign_pre_clustering_regions(n, carriers - set(aggregate))
    busmap = pd.Series("c1", index=n.buses.index)
    return clustering_for_n_clusters(n, 1, busmap, set(aggregate)).n


# --------------------------------------------------------------------------- module functions


def test_assign_keeps_or_clears_the_region_per_carrier():
    n = toy_network()
    assign_pre_clustering_regions(n, {"solar", "onwind"}, storage_kept_carriers={"PHS"})
    gens = n.generators
    assert gens.resource_region.to_dict() == {
        "s1 solar": "s1",
        "s2 solar": "s2",
        "s3 onwind": "s3",
        "s1 CCGT": "",
        "s2 CCGT": "",
    }
    assert gens.region_level.to_dict() == {
        "s1 solar": LEVEL_SIMPL,
        "s2 solar": LEVEL_SIMPL,
        "s3 onwind": LEVEL_SIMPL,
        "s1 CCGT": LEVEL_CLUSTER,
        "s2 CCGT": LEVEL_CLUSTER,
    }
    assert gens.cf_source.to_dict() == {
        "s1 solar": "s1",
        "s2 solar": "s2",
        "s3 onwind": "s3",
        "s1 CCGT": "",
        "s2 CCGT": "",
    }
    su = n.storage_units
    assert su.resource_region.to_dict() == {"1001_B1": "", "1002_B1": "", "2001": "s3"}
    assert su.region_level.to_dict() == {"1001_B1": LEVEL_CLUSTER, "1002_B1": LEVEL_CLUSTER, "2001": LEVEL_SIMPL}
    assert "cf_source" not in su.columns
    for df in (gens, su):
        assert all(df[col].dtype == object for col in ("resource_region", "region_level"))


def test_assign_keeps_a_preset_external_level_unless_merged():
    n = toy_network()
    attach_remote_units(n, remote_units(), pd.DataFrame(), CONVENTIONAL, False)
    kept = n.copy()
    assign_pre_clustering_regions(kept, {"solar", "onwind"})
    remote = [REMOTE_PREFIX + "OWN", REMOTE_PREFIX + "MEAN"]
    assert (kept.generators.loc[remote, "region_level"] == LEVEL_EXTERNAL).all()
    assert (kept.generators.loc[remote, "resource_region"] == "").all()
    assert kept.generators.loc[remote, "cf_source"].tolist() == ["s1", CF_SOURCE_MEAN]

    assign_pre_clustering_regions(n, {"onwind"})  # solar merged: its remote rows join the cluster row
    assert (n.generators.loc[remote, "region_level"] == LEVEL_CLUSTER).all()
    assert (n.generators.loc[remote, "cf_source"] == "").all()


def test_land_region_is_untouched():
    n = toy_network()
    n.generators["land_region"] = ["L1", "L2", "L3", np.nan, np.nan]
    before = n.generators.land_region.copy()
    assign_pre_clustering_regions(n, {"solar", "onwind"}, storage_kept_carriers=STORAGE)
    pd.testing.assert_series_equal(n.generators.land_region, before)


def test_region_columns_of_copies_only_the_columns_present():
    n = toy_network()
    assert set(region_columns_of(n.generators)) == {"cf_source"}
    assign_pre_clustering_regions(n, {"solar"})
    assert set(region_columns_of(n.generators)) == set(GENERATOR_REGION_COLUMNS)
    assert set(region_columns_of(n.storage_units, STORAGE_REGION_COLUMNS)) == set(STORAGE_REGION_COLUMNS)
    assert region_columns_of(pd.DataFrame(index=["a"])) == {}


def test_cluster_and_external_level_columns():
    assert cluster_level_columns() == {"resource_region": "", "region_level": LEVEL_CLUSTER, "cf_source": ""}
    assert cluster_level_columns("StorageUnit") == {"resource_region": "", "region_level": LEVEL_CLUSTER}
    assert external_level_columns() == {"resource_region": "", "region_level": LEVEL_EXTERNAL, "cf_source": ""}
    assert external_level_columns("StorageUnit") == {"resource_region": "", "region_level": LEVEL_EXTERNAL}


def test_fill_region_columns_replaces_missing_values_and_adds_missing_columns():
    n = toy_network()
    n.generators.loc["s1 CCGT", "cf_source"] = np.nan
    fill_region_columns(n)
    for df, columns in ((n.generators, GENERATOR_REGION_COLUMNS), (n.storage_units, STORAGE_REGION_COLUMNS)):
        for col in columns:
            assert df[col].notna().all(), col
            assert df[col].map(type).eq(str).all(), col
    assert n.generators.at["s1 solar", "cf_source"] == "s1"
    assert n.generators.at["s1 CCGT", "cf_source"] == ""
    assert (n.storage_units.region_level == "").all()


# --------------------------------------------------------------------------- clustering


def test_kept_generators_keep_their_simpl_region_through_clustering():
    nc = cluster(toy_network(), aggregate=set())
    gens = nc.generators
    assert set(gens.index) == {"s1 solar", "s2 solar", "s3 onwind", "s1 CCGT", "s2 CCGT"}
    assert (gens.bus == "c1").all()
    assert gens.resource_region.to_dict() == {
        "s1 solar": "s1",
        "s2 solar": "s2",
        "s3 onwind": "s3",
        "s1 CCGT": "s1",
        "s2 CCGT": "s2",
    }
    assert (gens.region_level == LEVEL_SIMPL).all()
    assert gens.cf_source.to_dict() == {
        "s1 solar": "s1",
        "s2 solar": "s2",
        "s3 onwind": "s3",
        "s1 CCGT": "",
        "s2 CCGT": "",
    }


@pytest.mark.parametrize("aggregate", [{"CCGT"}, {"CCGT", "solar", "onwind"}, {"solar", "onwind"}])
def test_merged_rows_are_cluster_level(aggregate):
    """Merging solar rows with different ``cf_source`` passes PyPSA's consense: they are cleared first."""
    nc = cluster(toy_network(), aggregate)
    gens = nc.generators
    merged = gens[gens.carrier.isin(aggregate)]
    assert len(merged) == len(aggregate)
    assert (merged.resource_region == "").all()
    assert (merged.region_level == LEVEL_CLUSTER).all()
    assert (merged.cf_source == "").all()
    kept = gens[~gens.carrier.isin(aggregate)]
    assert (kept.region_level == LEVEL_SIMPL).all()
    assert (kept.resource_region == kept.index.str.split(" ").str[0]).all()
    su = nc.storage_units
    assert sorted(su.carrier) == ["PHS", "battery"]
    assert (su.resource_region == "").all()
    assert (su.region_level == LEVEL_CLUSTER).all()


@pytest.mark.parametrize("aggregate", [{"CCGT"}, {"CCGT", "solar", "onwind"}, {"solar", "onwind"}, set()])
def test_clustering_is_bit_identical_without_the_columns(aggregate):
    """The clustered network minus the region columns equals the one clustered without them."""
    new = cluster(toy_network(), aggregate)
    old = clustering_for_n_clusters(
        toy_network(cf_source=False),
        1,
        pd.Series("c1", index=SIMPL_BUSES),
        set(aggregate),
    ).n
    for component, columns in (("generators", GENERATOR_REGION_COLUMNS), ("storage_units", STORAGE_REGION_COLUMNS)):
        new_static = getattr(new, component).drop(columns=list(columns))
        pd.testing.assert_frame_equal(new_static, getattr(old, component))
        for attr, df in getattr(old, f"{component}_t").items():
            pd.testing.assert_frame_equal(getattr(new, f"{component}_t")[attr], df)


# --------------------------------------------------------------------------- remote VRE


def test_remote_vre_cf_source_own_bus_and_mean_store_mode():
    """``store`` mode: the units are attached before clustering and stay external."""
    n = toy_network()
    attach_remote_units(n, remote_units(), pd.DataFrame(), CONVENTIONAL, False)
    gens = n.generators
    assert gens.at[REMOTE_PREFIX + "OWN", "cf_source"] == "s1"
    assert gens.at[REMOTE_PREFIX + "MEAN", "cf_source"] == CF_SOURCE_MEAN
    pd.testing.assert_series_equal(
        n.generators_t.p_max_pu[REMOTE_PREFIX + "MEAN"],
        n.generators_t.p_max_pu[["s1 solar", "s2 solar"]].mean(axis=1),
        check_names=False,
    )

    nc = cluster(n, aggregate={"CCGT"})
    for name, source in ((REMOTE_PREFIX + "OWN", "s1"), (REMOTE_PREFIX + "MEAN", CF_SOURCE_MEAN)):
        assert nc.generators.at[name, "region_level"] == LEVEL_EXTERNAL
        assert nc.generators.at[name, "resource_region"] == ""
        assert nc.generators.at[name, "cf_source"] == source


def test_remote_vre_cf_source_travels_on_the_bundle_generator_mode():
    """``generator`` mode: the sources are recorded before clustering and attached behind the boundary."""
    n = toy_network()
    units = remote_units()
    summary = pd.DataFrame(
        {
            "cpuc_unit_name": ["OWN", "MEAN"],
            "status": ["attached", "attached"],
            "p_nom": units.p_nom.to_numpy(),
            "carrier": ["solar", "solar"],
            "capmax_mw": units.p_nom.to_numpy(),
        },
    )
    bundle = build_remote_unit_bundle(n, units, summary, pd.DataFrame(), CONVENTIONAL, False)
    assert bundle["vre_cf_source"].to_dict() == {REMOTE_PREFIX + "OWN": "s1", REMOTE_PREFIX + "MEAN": CF_SOURCE_MEAN}

    nc = cluster(n, aggregate={"CCGT"})
    nc.add("Bus", "p28_imports", carrier="AC")
    external = bundle["units"].assign(bus="p28_imports")
    attach_remote_units(
        nc,
        external,
        bundle["costs"],
        CONVENTIONAL,
        False,
        profiles=bundle["vre_profiles"],
        cf_sources=bundle["vre_cf_source"],
    )
    gens = nc.generators
    assert gens.at[REMOTE_PREFIX + "OWN", "cf_source"] == "s1"
    assert gens.at[REMOTE_PREFIX + "MEAN", "cf_source"] == CF_SOURCE_MEAN
    assert (gens.loc[external.index, "region_level"] == LEVEL_EXTERNAL).all()
    assert (gens.loc[external.index, "resource_region"] == "").all()


def test_remote_vre_without_recorded_source_gets_an_empty_cf_source():
    """A bundle serialised before ``cf_source`` existed still attaches, with ``""``."""
    n = toy_network()
    units = remote_units()
    profiles = pd.DataFrame({name: n.generators_t.p_max_pu["s1 solar"] for name in units.index})
    attach_remote_units(n, units, pd.DataFrame(), CONVENTIONAL, False, profiles=profiles)
    assert (n.generators.loc[units.index, "cf_source"] == "").all()


# --------------------------------------------------------------------------- add_extra_components


@pytest.fixture
def extra_components(monkeypatch):
    """The clustered toy network (thermal and storage merged, renewables kept) after the
    add_extra_components generator and storage section, as main runs it.
    """
    n = cluster(toy_network(), aggregate={"CCGT"})
    n.generators["land_region"] = n.generators.resource_region.where(n.generators.resource_region != "", "c1")
    monkeypatch.setattr(aec, "snakemake", SimpleNamespace(config={"costs": {}}), raising=False)

    costs = COSTS.copy()
    aec.split_retirement_gens(n, costs, ["CCGT"], economic=True)
    aec.split_retirement_gens(n, costs, ["solar", "onwind"], economic=False)
    vre = n.generators[n.generators.carrier.isin(["solar", "onwind"]) & ~n.generators.index.str.contains("existing")]
    elec_config = {"extendable_carriers": {"StorageUnit": ["4hr_battery_storage"]}}
    for year in PERIODS:
        aec.attach_storageunits(n, costs, elec_config, year)
        aec.attach_multihorizon_existing_generators(n, costs, vre, year)
        aec.attach_multihorizon_new_generators(n, costs, ["nuclear"], year)
    n.remove("Generator", vre.index)
    fill_region_columns(n)
    return n


def test_existing_rows_and_vintage_copies_inherit_the_region(extra_components):
    gens = extra_components.generators
    for base, region in (("s1 solar", "s1"), ("s2 solar", "s2"), ("s3 onwind", "s3")):
        names = [f"{base} existing", f"{base} 2030", f"{base} 2040"]
        assert set(names) <= set(gens.index), names
        assert (gens.loc[names, "resource_region"] == region).all()
        assert (gens.loc[names, "region_level"] == LEVEL_SIMPL).all()
        assert (gens.loc[names, "cf_source"] == region).all()
    # the merged thermal row and its new-build copy stay cluster level
    for name in ("c1 CCGT existing", "c1 CCGT"):
        assert gens.at[name, "resource_region"] == ""
        assert gens.at[name, "region_level"] == LEVEL_CLUSTER
        assert gens.at[name, "cf_source"] == ""


def test_new_carrier_candidate_is_cluster_level(extra_components):
    gens = extra_components.generators
    candidates = gens[gens.carrier == "nuclear"]
    assert list(candidates.index) == ["c1 nuclear_2030", "c1 nuclear_2040"]
    assert (candidates.region_level == LEVEL_CLUSTER).all()
    assert (candidates.resource_region == "").all()
    assert (candidates.cf_source == "").all()


def test_storage_candidates_and_merged_existing_storage_are_cluster_level(extra_components):
    su = extra_components.storage_units
    candidates = su[su.carrier == "4hr_battery_storage"]
    assert len(candidates) == 2
    assert (candidates.resource_region == "").all()
    assert (candidates.region_level == LEVEL_CLUSTER).all()
    existing = su.loc[["c1 battery", "c1 PHS"]]
    assert (existing.resource_region == "").all()
    assert (existing.region_level == LEVEL_CLUSTER).all()


def test_no_missing_values_after_fill(extra_components):
    for df, columns in (
        (extra_components.generators, GENERATOR_REGION_COLUMNS),
        (extra_components.storage_units, STORAGE_REGION_COLUMNS),
    ):
        for col in columns:
            assert df[col].notna().all(), col
            assert df[col].map(type).eq(str).all(), col


# --------------------------------------------------------------------------- netcdf


def test_string_columns_survive_netcdf(extra_components, tmp_path):
    path = tmp_path / "ec.nc"
    extra_components.export_to_netcdf(path)
    m = pypsa.Network(path)
    for component, columns in (("generators", GENERATOR_REGION_COLUMNS), ("storage_units", STORAGE_REGION_COLUMNS)):
        before = getattr(extra_components, component)[list(columns)]
        after = getattr(m, component)[list(columns)].reindex(before.index)
        pd.testing.assert_frame_equal(after.astype(str), before.astype(str), check_names=False)
        assert (after == "").any().any(), f"{component}: no empty string survived"
