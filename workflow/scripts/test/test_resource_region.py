"""resource_region / region_level / cf_source on generators and storage units.

Toy network (:func:`build_toy_network`, on conftest's ``multi_period_base_network``):
3 ``{simpl}`` buses clustered onto 1 cluster bus, 2 investment periods x 24 h. The
steps of the pipeline that set or copy the columns run on it in order: ``add_electricity`` (own-bus VRE ``cf_source``, remote contracted units),
``cluster_network`` (``assign_pre_clustering_regions`` + ``clustering_for_n_clusters``)
and ``add_extra_components`` (``existing`` rows and new-build copies, vintage
copies, new-carrier and storage candidates).

The columns only describe where a row sits; no value the model reads changes,
which ``test_clustering_is_bit_identical_without_the_columns`` pins.
"""

import os
import sys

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

#: investment periods and buses of conftest's ``multi_period_base_network``
PERIODS = [2030, 2040]
SIMPL_BUSES = ["z1", "z2", "z3"]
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


#: zone labels that differ between the shared fixture's buses
FIXTURE_ZONE_COLUMNS = ["region", "nerc_reg", "reeds_state", "reeds_zone"]


def build_toy_network(base: pypsa.Network, cf_source: bool = True) -> pypsa.Network:
    """Pre-clustering network as add_electricity leaves it (cf_source on own-bus VRE).

    A copy of conftest's ``multi_period_base_network`` (``base``): its three buses
    become the ``{simpl}`` buses, and its snapshots, investment periods, carriers,
    loads, lines and link are kept. Its aggregated generator and storage rows are
    swapped for the unit-level layout ``add_electricity`` leaves, which these tests
    are about and the shared fixture does not have: per-region solar/onwind rows
    with ``cf_source``, one CCGT row per bus, two unit-level batteries and one PHS
    plant. Two fixture details are dropped so the buses can be clustered onto one:
    the zone labels that differ between them (PyPSA's bus aggregation requires them
    to agree) and ``load1``, the one load without the ``AC`` carrier (it would stay
    a second load on the cluster bus, since loads merge per bus and carrier).
    """
    n = base.copy()
    assert list(n.buses.index) == SIMPL_BUSES
    assert list(n.investment_periods) == PERIODS
    n.remove("Generator", n.generators.index)
    n.remove("StorageUnit", n.storage_units.index)
    n.remove("Load", "load1")
    n.buses.drop(columns=FIXTURE_ZONE_COLUMNS, inplace=True)
    n.add("Carrier", ["CCGT", "PHS"])

    source = (lambda bus: {"cf_source": bus}) if cf_source else (lambda bus: {})
    hours = np.arange(len(n.snapshots))
    for k, bus in enumerate(("z1", "z2")):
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
        "z3 onwind",
        bus="z3",
        carrier="onwind",
        p_nom=5.0,
        p_nom_extendable=True,
        p_nom_max=300.0,
        build_year=PERIODS[0],
        lifetime=25.0,
        p_max_pu=pd.Series(0.35, index=n.snapshots),
        **source("z3"),
    )
    for bus, p_nom in (("z1", 400.0), ("z2", 200.0)):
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
    n.add("StorageUnit", "1001_B1", bus="z1", carrier="battery", p_nom=20.0, max_hours=4.0, build_year=2020)
    n.add("StorageUnit", "1002_B1", bus="z2", carrier="battery", p_nom=30.0, max_hours=4.0, build_year=2021)
    n.add("StorageUnit", "2001", bus="z3", carrier="PHS", p_nom=100.0, max_hours=12.0, build_year=1980)
    return n


@pytest.fixture
def toy_network(multi_period_base_network):
    """Factory: ``make(cf_source=True)`` returns a fresh :func:`build_toy_network` on each call."""

    def make(cf_source: bool = True) -> pypsa.Network:
        return build_toy_network(multi_period_base_network, cf_source)

    return make


def remote_units() -> pd.DataFrame:
    """Two remote solar contracts: one at a bus with a solar profile, one without."""
    return pd.DataFrame(
        {
            "carrier": ["solar", "solar"],
            "bus": ["z1", "z3"],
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


def test_assign_keeps_or_clears_the_region_per_carrier(toy_network):
    n = toy_network()
    assign_pre_clustering_regions(n, {"solar", "onwind"}, storage_kept_carriers={"PHS"})
    gens = n.generators
    assert gens.resource_region.to_dict() == {
        "z1 solar": "z1",
        "z2 solar": "z2",
        "z3 onwind": "z3",
        "z1 CCGT": "",
        "z2 CCGT": "",
    }
    assert gens.region_level.to_dict() == {
        "z1 solar": LEVEL_SIMPL,
        "z2 solar": LEVEL_SIMPL,
        "z3 onwind": LEVEL_SIMPL,
        "z1 CCGT": LEVEL_CLUSTER,
        "z2 CCGT": LEVEL_CLUSTER,
    }
    assert gens.cf_source.to_dict() == {
        "z1 solar": "z1",
        "z2 solar": "z2",
        "z3 onwind": "z3",
        "z1 CCGT": "",
        "z2 CCGT": "",
    }
    su = n.storage_units
    assert su.resource_region.to_dict() == {"1001_B1": "", "1002_B1": "", "2001": "z3"}
    assert su.region_level.to_dict() == {"1001_B1": LEVEL_CLUSTER, "1002_B1": LEVEL_CLUSTER, "2001": LEVEL_SIMPL}
    assert "cf_source" not in su.columns
    for df in (gens, su):
        assert all(df[col].dtype == object for col in ("resource_region", "region_level"))


def test_assign_keeps_a_preset_external_level_unless_merged(toy_network):
    n = toy_network()
    attach_remote_units(n, remote_units(), pd.DataFrame(), CONVENTIONAL, False)
    kept = n.copy()
    assign_pre_clustering_regions(kept, {"solar", "onwind"})
    remote = [REMOTE_PREFIX + "OWN", REMOTE_PREFIX + "MEAN"]
    assert (kept.generators.loc[remote, "region_level"] == LEVEL_EXTERNAL).all()
    assert (kept.generators.loc[remote, "resource_region"] == "").all()
    assert kept.generators.loc[remote, "cf_source"].tolist() == ["z1", CF_SOURCE_MEAN]

    assign_pre_clustering_regions(n, {"onwind"})  # solar merged: its remote rows join the cluster row
    assert (n.generators.loc[remote, "region_level"] == LEVEL_CLUSTER).all()
    assert (n.generators.loc[remote, "cf_source"] == "").all()


def test_land_region_is_untouched(toy_network):
    n = toy_network()
    n.generators["land_region"] = ["L1", "L2", "L3", np.nan, np.nan]
    before = n.generators.land_region.copy()
    assign_pre_clustering_regions(n, {"solar", "onwind"}, storage_kept_carriers=STORAGE)
    pd.testing.assert_series_equal(n.generators.land_region, before)


def test_region_columns_of_copies_only_the_columns_present(toy_network):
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


def test_fill_region_columns_replaces_missing_values_and_adds_missing_columns(toy_network):
    n = toy_network()
    n.generators.loc["z1 CCGT", "cf_source"] = np.nan
    fill_region_columns(n)
    for df, columns in ((n.generators, GENERATOR_REGION_COLUMNS), (n.storage_units, STORAGE_REGION_COLUMNS)):
        for col in columns:
            assert df[col].notna().all(), col
            assert df[col].map(type).eq(str).all(), col
    assert n.generators.at["z1 solar", "cf_source"] == "z1"
    assert n.generators.at["z1 CCGT", "cf_source"] == ""
    assert (n.storage_units.region_level == "").all()


# --------------------------------------------------------------------------- clustering


def test_kept_generators_keep_their_simpl_region_through_clustering(toy_network):
    nc = cluster(toy_network(), aggregate=set())
    gens = nc.generators
    assert set(gens.index) == {"z1 solar", "z2 solar", "z3 onwind", "z1 CCGT", "z2 CCGT"}
    assert (gens.bus == "c1").all()
    assert gens.resource_region.to_dict() == {
        "z1 solar": "z1",
        "z2 solar": "z2",
        "z3 onwind": "z3",
        "z1 CCGT": "z1",
        "z2 CCGT": "z2",
    }
    assert (gens.region_level == LEVEL_SIMPL).all()
    assert gens.cf_source.to_dict() == {
        "z1 solar": "z1",
        "z2 solar": "z2",
        "z3 onwind": "z3",
        "z1 CCGT": "",
        "z2 CCGT": "",
    }


@pytest.mark.parametrize("aggregate", [{"CCGT"}, {"CCGT", "solar", "onwind"}, {"solar", "onwind"}])
def test_merged_rows_are_cluster_level(toy_network, aggregate):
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
def test_clustering_is_bit_identical_without_the_columns(toy_network, aggregate):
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


def test_remote_vre_cf_source_own_bus_and_mean_store_mode(toy_network):
    """``store`` mode: the units are attached before clustering and stay external."""
    n = toy_network()
    attach_remote_units(n, remote_units(), pd.DataFrame(), CONVENTIONAL, False)
    gens = n.generators
    assert gens.at[REMOTE_PREFIX + "OWN", "cf_source"] == "z1"
    assert gens.at[REMOTE_PREFIX + "MEAN", "cf_source"] == CF_SOURCE_MEAN
    pd.testing.assert_series_equal(
        n.generators_t.p_max_pu[REMOTE_PREFIX + "MEAN"],
        n.generators_t.p_max_pu[["z1 solar", "z2 solar"]].mean(axis=1),
        check_names=False,
    )

    nc = cluster(n, aggregate={"CCGT"})
    for name, source in ((REMOTE_PREFIX + "OWN", "z1"), (REMOTE_PREFIX + "MEAN", CF_SOURCE_MEAN)):
        assert nc.generators.at[name, "region_level"] == LEVEL_EXTERNAL
        assert nc.generators.at[name, "resource_region"] == ""
        assert nc.generators.at[name, "cf_source"] == source


def test_remote_vre_cf_source_travels_on_the_bundle_generator_mode(toy_network):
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
    assert bundle["vre_cf_source"].to_dict() == {REMOTE_PREFIX + "OWN": "z1", REMOTE_PREFIX + "MEAN": CF_SOURCE_MEAN}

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
    assert gens.at[REMOTE_PREFIX + "OWN", "cf_source"] == "z1"
    assert gens.at[REMOTE_PREFIX + "MEAN", "cf_source"] == CF_SOURCE_MEAN
    assert (gens.loc[external.index, "region_level"] == LEVEL_EXTERNAL).all()
    assert (gens.loc[external.index, "resource_region"] == "").all()


def test_remote_vre_without_recorded_source_gets_an_empty_cf_source(toy_network):
    """A bundle serialised before ``cf_source`` existed still attaches, with ``""``."""
    n = toy_network()
    units = remote_units()
    profiles = pd.DataFrame({name: n.generators_t.p_max_pu["z1 solar"] for name in units.index})
    attach_remote_units(n, units, pd.DataFrame(), CONVENTIONAL, False, profiles=profiles)
    assert (n.generators.loc[units.index, "cf_source"] == "").all()


# --------------------------------------------------------------------------- add_extra_components


CANDIDATE_UNITS = pd.DataFrame(
    {"uc_carrier": {"CCGT": "CCGT", "nuclear": "nuclear"}, "unit_size_mw": {"CCGT": 418.0, "nuclear": 2156.0}},
).rename_axis("carrier")


@pytest.fixture
def extra_components(toy_network):
    """The clustered toy network (thermal and storage merged, renewables kept) after the
    add_extra_components generator and storage section, as main runs it.
    """
    n = cluster(toy_network(), aggregate={"CCGT"})
    n.generators["land_region"] = n.generators.resource_region.where(n.generators.resource_region != "", "c1")

    elec_config = {
        "renewable_carriers": ["solar", "onwind", "hydro"],
        "extendable_carriers": {
            "Generator": ["solar", "onwind", "CCGT", "nuclear"],
            "StorageUnit": ["4hr_battery_storage"],
        },
    }
    thermal = aec.attach_generator_and_storage_options(
        n,
        dict.fromkeys(PERIODS, COSTS.copy()),
        elec_config,
        retirement="economic",
        units=CANDIDATE_UNITS,
        unit_commitment=False,
    )
    fill_region_columns(n)
    aec.check_generator_invariants(n, thermal)
    return n


def test_existing_rows_and_vintage_copies_inherit_the_region(extra_components):
    gens = extra_components.generators
    for base, region in (("z1 solar", "z1"), ("z2 solar", "z2"), ("z3 onwind", "z3")):
        names = [f"{base} existing", f"{base} 2030", f"{base} 2040"]
        assert set(names) <= set(gens.index), names
        assert (gens.loc[names, "resource_region"] == region).all()
        assert (gens.loc[names, "region_level"] == LEVEL_SIMPL).all()
        assert (gens.loc[names, "cf_source"] == region).all()
    # the merged thermal row stays cluster level and gets no new-build copy;
    # new build is one generic cluster-level candidate per period
    assert gens.at["c1 CCGT existing", "resource_region"] == ""
    assert gens.at["c1 CCGT existing", "region_level"] == LEVEL_CLUSTER
    assert gens.at["c1 CCGT existing", "cf_source"] == ""
    assert "c1 CCGT" not in gens.index
    candidates = gens[gens.carrier.eq("CCGT") & gens.p_nom_extendable & gens.p_nom.eq(0)]
    assert list(candidates.index) == ["c1 CCGT_2030", "c1 CCGT_2040"]
    assert (candidates.region_level == LEVEL_CLUSTER).all()
    assert (candidates.resource_region == "").all()
    assert (candidates.cf_source == "").all()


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
