"""Cluster_network aggregates the outputs of simplify_network, and transforms the network to a zonal power balance model if specified in the configuration."""

import logging
import warnings
from dataclasses import dataclass, field
from functools import reduce

import geopandas as gpd
import linopy
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pypsa
import seaborn as sns
from _helpers import (
    calculate_annuity,
    configure_logging,
    is_transport_model,
    load_costs,
    log_network_schema,
    plot_geojson,
    update_p_nom_max,
)
from add_electricity import update_transmission_costs
from clustering_resolution import (
    NATIVE_LEVEL,
    Resolution,
    carrier_class,
    deprecation_messages,
    parse_clusters,
    resolution_text,
    resolve_resolution,
)
from constants import (
    FWD_SUFFIX,
    GENERATOR_CAPEX_STRATEGIES,
    REEDS_NERC_INTERCONNECT_MAPPER,
    REV_SUFFIX,
    STATES_INTERCONNECT_MAPPER,
    STORAGE_UNIT_VINTAGE_STRATEGIES,
)
from pypsa.clustering.spatial import (
    aggregateoneport,
    busmap_by_greedy_modularity,
    busmap_by_kmeans,
    get_clustering_from_busmap,
)
from regional_cost import (
    BRANCH_CAPEX_COL,
    LINE_CAPEX_STRATEGIES,
    TransmissionCostModel,
    assign_bus_counties,
)
from resource_region import LEVEL_EXTERNAL, assign_pre_clustering_regions

warnings.filterwarnings(action="ignore", category=UserWarning)

idx = pd.IndexSlice

logger = logging.getLogger(__name__)

TRANSMISSION_LIFETIME = 60  # years; matches HVAC/HVDC cost_recovery_period_years in build_cost_data.py


def normed(x):
    return (x / x.sum()).fillna(0.0)


def weighting_for_region(n, x, weighting_strategy=None):
    """Calculate the weighting for internal nodes within a given region."""
    conv_carriers = {"nuclear", "OCGT", "CCGT", "PHS", "hydro", "coal", "biomass"}
    generators = n.generators
    generators["carrier_base"] = generators.carrier.str.split().str[0]
    gen = generators.loc[generators.carrier_base.isin(conv_carriers)].groupby(
        "bus",
    ).p_nom.sum().reindex(
        n.buses.index,
        fill_value=0.0,
    ) + n.storage_units.loc[n.storage_units.carrier.isin(conv_carriers)].groupby(
        "bus",
    ).p_nom.sum().reindex(
        n.buses.index,
        fill_value=0.0,
    )
    load = n.loads_t.p_set.mean().groupby(n.loads.bus).sum()

    b_i = x.index
    gen_weight = normed(gen.reindex(b_i, fill_value=0))
    load_weight = normed(load.reindex(b_i, fill_value=0))
    weighting = gen_weight + load_weight

    if weighting_strategy == "population":
        weighting = normed(n.buses.loc[x.index].load_weight)

    return (weighting * (100.0 / weighting.max())).clip(lower=1.0).astype(int)


# solvers linopy can hand a quadratic objective with integer variables
MIQP_SOLVERS = ["gurobi", "scip", "cplex", "xpress", "copt", "mosek"]


def allocate_clusters(
    target: pd.Series,
    n_clusters: int,
    n_nodes: pd.Series,
    solver_name: str = "scip",
) -> pd.Series:
    """
    Whole clusters per region that add up to ``n_clusters`` and stay closest to ``target``.

    Minimises ``sum((n - target) ** 2)`` over integers with ``1 <= n <= n_nodes``
    and ``sum(n) == n_clusters``. This is the mixed-integer quadratic program of
    PyPSA-Eur's ``distribute_n_clusters_to_countries``. A solver that cannot
    solve one, such as HiGHS, is replaced by SCIP.
    """
    n_nodes = n_nodes.reindex(target.index)
    if not len(target) <= n_clusters <= n_nodes.sum():
        raise ValueError(
            f"Number of clusters must be {len(target)} <= n_clusters <= {n_nodes.sum()}, got {n_clusters}.",
        )
    if solver_name == "gurobi":
        logging.getLogger("gurobipy").propagate = False
    elif solver_name not in MIQP_SOLVERS:
        logger.info(
            f"The configured solver `{solver_name}` does not support quadratic objectives. Falling back to `scip`.",
        )
        solver_name = "scip"

    # linopy coordinates cannot be the (country, sub_network) MultiIndex
    region = pd.RangeIndex(len(target), name="region")
    target_ = pd.Series(target.to_numpy(), index=region)
    upper = pd.Series(n_nodes.to_numpy(), index=region)

    m = linopy.Model()
    clusters = m.add_variables(lower=1, upper=upper, coords=[region], name="n", integer=True)
    m.add_constraints(clusters.sum() == n_clusters, name="tot")
    # leave out the constant target ** 2 of the objective
    m.objective = (clusters * clusters - 2 * clusters * target_).sum()
    status, condition = m.solve(solver_name=solver_name, progress=False)
    if status != "ok":
        raise RuntimeError(f"Distributing clusters to regions failed: {status}, {condition}.")
    return pd.Series(m.solution["n"].to_numpy().round().astype(int), index=target.index)


def distribute_clusters(
    n,
    n_clusters,
    focus_weights=None,
    solver_name="scip",
    weighting_strategy=None,
):
    """Determine the number of clusters per region."""
    if weighting_strategy == "population":
        bus_distribution_factor = n.buses.load_weight
    else:
        bus_distribution_factor = n.loads_t.p_set.mean().groupby(n.loads.bus).sum()
    factors = bus_distribution_factor.groupby([n.buses.country, n.buses.sub_network]).sum().pipe(normed)

    n_subnetwork_nodes = n.buses.groupby(["country", "sub_network"]).size()
    assert n_clusters >= len(n_subnetwork_nodes) and n_clusters <= n_subnetwork_nodes.sum(), (
        f"Number of clusters must be {len(n_subnetwork_nodes)} <= n_clusters <= {n_subnetwork_nodes.sum()} for this selection of countries."
    )

    if focus_weights is not None:
        total_focus = sum(list(focus_weights.values()))

        assert total_focus <= 1.0, "The sum of focus weights must be less than or equal to 1."

        for country, weight in focus_weights.items():
            factors[country] = weight / len(factors[country])

        remainder = [c not in focus_weights.keys() for c in factors.index.get_level_values("country")]
        factors[remainder] = factors.loc[remainder].pipe(normed) * (1 - total_focus)

        logger.warning("Using custom focus weights for determining number of clusters.")

    assert np.isclose(
        factors.sum(),
        1.0,
        rtol=1e-3,
    ), f"Country weights L must sum up to 1.0 when distributing clusters. Is {factors.sum()}."

    return allocate_clusters(factors * n_clusters, n_clusters, n_subnetwork_nodes, solver_name)


def busmap_for_n_clusters(
    n,
    n_clusters,
    solver_name,
    focus_weights=None,
    algorithm="kmeans",
    weighting_strategy=None,
    **algorithm_kwds,
):
    """
    Create a busmap for the given number of clusters.

    Parameters
    ----------
    n : pypsa.Network
    n_clusters : int
        The number of clusters in the new network.
    solver_name : str
        The name of the solver to use.

    Returns
    -------
    pd.Series
        A series with the busmap for the given number of clusters.
    """
    if algorithm == "kmeans":
        algorithm_kwds.setdefault("n_init", 1000)
        algorithm_kwds.setdefault("max_iter", 20000)
        algorithm_kwds.setdefault("tol", 1e-6)
        algorithm_kwds.setdefault("random_state", 0)

    if algorithm == "hac":
        raise ValueError(
            "HAC clustering was removed from pypsa-usa. Use algorithm='kmeans' or 'modularity'.",
        )

    n.determine_network_topology()

    n_clusters_per_region = distribute_clusters(
        n,
        n_clusters,
        focus_weights=focus_weights,
        weighting_strategy=weighting_strategy,
        solver_name=solver_name,
    )
    # Remove buses and lines that are not part of the clustering to reconcile TAMU and ReEDS Topologies
    nc_set = set(n_clusters_per_region.index.get_level_values(0).unique())
    bus_set = set(n.buses.country.unique())
    countries_remove = list(bus_set - nc_set)
    buses_remove = n.buses[n.buses.country.isin(countries_remove)]
    if not buses_remove.empty:
        logger.warning(
            f"Reconciling TAMU and ReEDS Topologies. \n Removing buses: {buses_remove.index}",
        )
        for c in n.one_port_components:
            component = n.components[c].static
            rm = component[component.bus.isin(buses_remove.index)]
            logger.warning(f"Removing {rm.shape} component {c}")
            n.remove(c, rm.index)
        for c in ["Line", "Link"]:
            component = n.components[c].static
            rm = component[component.bus0.isin(buses_remove.index) | component.bus1.isin(buses_remove.index)]
            logger.warning(f"Removing {rm.shape} component {c}")
            n.remove(c, rm.index)
        n.remove("Bus", buses_remove.index)
        n.determine_network_topology()

    def busmap_for_country(x):
        prefix = x.name[0] + x.name[1] + " "
        logger.debug(f"Determining busmap for country {prefix[:-1]}")
        if len(x) == 1:
            return pd.Series(prefix + "0", index=x.index)
        weight = weighting_for_region(n, x, weighting_strategy)
        if algorithm == "kmeans":
            return prefix + busmap_by_kmeans(
                n,
                weight,
                n_clusters_per_region[x.name],
                buses_i=x.index,
                **algorithm_kwds,
            )
        elif algorithm == "modularity":
            return prefix + busmap_by_greedy_modularity(
                n,
                n_clusters_per_region[x.name],
                buses_i=x.index,
            )
        else:
            raise ValueError(
                f"`algorithm` must be one of 'kmeans' or 'modularity'. Is {algorithm}.",
            )

    return (
        n.buses.groupby(["country", "sub_network"], group_keys=False)
        .apply(busmap_for_country, include_groups=False)
        .squeeze()
        .rename("busmap")
    )


def generator_aggregation_strategies(aggregation_strategies: dict | None) -> dict:
    """Generator strategies for clustering: the configured ones over the regional-capex defaults.

    The ReEDS regional cost columns are intensive (per MW), so merged generators
    take their capacity-weighted mean, like ``capital_cost``. A user strategy still
    wins. ``generators`` may be missing or null in the config.
    """
    configured = (aggregation_strategies or {}).get("generators") or {}
    return {**GENERATOR_CAPEX_STRATEGIES, **configured}


def ramp_limit_mean(p_nom: pd.Series):
    """
    Capacity-weighted mean of the ramp limits of merged generators, as a groupby reduction.

    PyPSA's ``capacity_weighted_average`` sums the capacity-weighted values, and the sum
    skips NaN: generators without a ramp limit (renewables) merge into a limit of 0, which
    PyPSA enforces as "output may not change". Here a generator without a limit counts as
    1, since it may change its output by its whole capacity between snapshots, and a merged
    generator whose members all have none has none.
    """

    def aggregate(limits: pd.Series) -> float:
        if limits.isna().all():
            return np.nan
        weights = p_nom.reindex(limits.index).fillna(0.0)
        limits = limits.fillna(1.0)
        if weights.sum() <= 0:
            return float(limits.mean())
        return float((limits * weights).sum() / weights.sum())

    return aggregate


def generator_merge_strategies(n: pypsa.Network, aggregation_strategies: dict | None) -> dict:
    """Generator strategies as every merge of ``n``'s generators must use them.

    :func:`generator_aggregation_strategies`, with a ``capacity_weighted_average``
    of the ramp limits replaced by :func:`ramp_limit_mean` over ``n``'s capacities,
    so a merge per cluster bus and a merge per ``{simpl}`` region
    (``clustering.resolution`` level ``resource_region``) treat a missing ramp
    limit alike.
    """
    strategies = generator_aggregation_strategies(aggregation_strategies)
    for attr in ("ramp_limit_up", "ramp_limit_down"):
        if strategies.get(attr) == "capacity_weighted_average":
            strategies[attr] = ramp_limit_mean(n.generators.p_nom)
    return strategies


def one_port_aggregation_strategies(aggregation_strategies: dict | None) -> dict:
    """One-port strategies for clustering, keyed by component, with StorageUnit vintage defaults.

    pypsa gives an aggregated one-port ``build_year`` 0 and ``lifetime`` inf, so a
    merged StorageUnit would never retire. It takes the capacity-weighted mean of
    both instead, as generators do. A user strategy
    (``one_ports: {StorageUnit: {attr: strategy}}``) still wins.
    """
    configured = (aggregation_strategies or {}).get("one_ports") or {}
    storage_units = {**STORAGE_UNIT_VINTAGE_STRATEGIES, **(configured.get("StorageUnit") or {})}
    return {**configured, "StorageUnit": storage_units}


def clustering_for_n_clusters(
    n,
    n_clusters,
    custom_busmap=False,
    aggregate_carriers=None,
    line_length_factor=1.25,
    aggregation_strategies=dict(),
    solver_name="scip",
    algorithm="kmeans",
    focus_weights=None,
    weighting_strategy=None,
    aggregate_storage_units=True,
):
    """Cluster ``n`` onto ``n_clusters`` buses (or onto ``custom_busmap``).

    ``aggregate_storage_units=False`` keeps every StorageUnit as its own row and
    only remaps its bus (used when any storage carrier is not at the ``cluster``
    level; the main flow then merges the ``cluster``-level carriers itself);
    otherwise storage units are merged per (cluster bus, carrier). Loads are
    always merged.
    """
    if not isinstance(custom_busmap, pd.Series):
        busmap = busmap_for_n_clusters(
            n,
            n_clusters,
            solver_name,
            focus_weights,
            algorithm,
            weighting_strategy,
        )
        # plot_busmap(n, busmap, 'busmap.png')
    else:
        busmap = custom_busmap

    # The region/voltage-resolved transmission unit cost is intensive (per km), so
    # merged parallel lines take its capacity-weighted mean, as pypsa does for
    # capital_cost / length. A user strategy for the column still wins.
    line_strategies = {**LINE_CAPEX_STRATEGIES, **aggregation_strategies.get("lines", dict())}
    one_port_strategies = one_port_aggregation_strategies(aggregation_strategies)
    generator_strategies = generator_merge_strategies(n, aggregation_strategies)
    bus_strategies = {
        "Pd": "sum",
        "load_weight": "sum",
        "LAF_state": "sum",
        "LAF_ba": "sum",
        "rec_trading_zone": "first",
        "original_reeds_zone": "first",
    }
    # pypsa stores an averaged build_year as int, truncating (a cluster of 2030 units
    # averages to 2029.9999999999998 and becomes 2029): cluster a float copy and round it
    year_strategies = {"Generator": generator_strategies, "StorageUnit": one_port_strategies["StorageUnit"]}
    year_strategies = {c: s for c, s in year_strategies.items() if s.get("build_year") is not None}
    for c, strategies in year_strategies.items():
        static = n.components[c].static
        static["build_year_float"] = static.build_year.astype(float)
        strategies["build_year_float"] = strategies["build_year"]
    clustering = get_clustering_from_busmap(
        n,
        busmap,
        aggregate_generators_weighted=True,
        aggregate_generators_carriers=aggregate_carriers,
        aggregate_one_ports=["Load", "StorageUnit"] if aggregate_storage_units else ["Load"],
        line_length_factor=line_length_factor,
        line_strategies=line_strategies,
        generator_strategies=generator_strategies,
        bus_strategies=bus_strategies,
        one_port_strategies=one_port_strategies,
        scale_link_capital_costs=False,
    )
    for c in year_strategies:
        n.components[c].static.drop(columns="build_year_float", inplace=True)
        clustered = clustering.n.components[c].static
        clustered["build_year"] = clustered.pop("build_year_float").round().astype(int)

    return clustering


def add_itls(buses, itls, itl_cost, planning_horizons, lifetime):
    """
    Adds ITL limits to the network.

    Adds a fwd and a rev link for every ITL, non-expandable here. prepare_network
    makes them extendable when the transmission limit allows expansion, and
    solve_network constrains each pair to equal expansion in both directions.

    For each ITL, the original fwd/rev links are stamped at the first planning
    horizon and carry the existing REEDS capacity (mw_f0/mw_r0). For every
    subsequent horizon, a vintaged duplicate is added with p_nom=0 and
    build_year set to that horizon, so prepare_network can flip them to
    extendable and the optimizer can build new vintage-tagged transmission
    capacity in each period.
    """
    if itl_cost is not None:
        itl_cost["interface"] = itl_cost.r + "||" + itl_cost.rr
        itl_cost = itl_cost[itl_cost.interface.isin(itls.interface)]
        itl_cost["USD2023perMW"] = itl_cost["USD2004perMW"] * (314.54 / 188.9)
        itl_cost["USD2023perMWyr"] = (
            calculate_annuity(60, 0.044) * itl_cost["USD2023perMW"]
        )  # wacc_real = 0.044 according to build_cost_data.py
        itls = itls.merge(
            itl_cost[["interface", "length_miles", "USD2023perMWyr"]],
            on="interface",
            how="left",
        )
    else:
        itls["length_miles"] = 0
        itls["USD2023perMWyr"] = 0

    itls["efficiency"] = 1 - ((itls.length_miles / 100) * 0.01)

    sorted_horizons = sorted(int(h) for h in planning_horizons)
    first_horizon = sorted_horizons[0]
    future_horizons = sorted_horizons[1:]

    length_km = 0 if itl_cost is None else itls.length_miles.values * 1.6093  # mile to km
    capital_cost = (
        0 if itl_cost is None else itls.USD2023perMWyr.values / 2
    )  # divide by 2 to avoid accounting for the capital cost repeatedly
    efficiency = 1 if itl_cost is None else itls.efficiency.values

    # The fwd and rev links will be made extendable in prepare_network
    clustering.n.add(
        "Link",
        name=itls.interface,  # itl name
        suffix=FWD_SUFFIX,
        bus0=buses.loc[itls.r].index,
        bus1=buses.loc[itls.rr].index,
        p_nom=itls.mw_f0.values,
        p_nom_min=itls.mw_f0.values,
        p_max_pu=1.0,
        p_min_pu=0.0,
        length=length_km,
        capital_cost=capital_cost,
        p_nom_extendable=False,
        efficiency=efficiency,
        carrier="AC",
        build_year=first_horizon,
        lifetime=lifetime,
    )

    clustering.n.add(
        "Link",
        name=itls.interface,  # itl name
        suffix=REV_SUFFIX,
        bus0=buses.loc[itls.rr].index,
        bus1=buses.loc[itls.r].index,
        p_nom=itls.mw_r0.values,
        p_nom_min=itls.mw_r0.values,
        p_max_pu=1.0,
        p_min_pu=0.0,
        length=length_km,
        capital_cost=capital_cost,
        p_nom_extendable=False,
        efficiency=efficiency,
        carrier="AC",
        build_year=first_horizon,
        lifetime=lifetime,
    )

    # Vintaged duplicates: one per future horizon, starting at p_nom=0. prepare_network
    # will flip these to extendable alongside the originals so each period can build
    # new transmission capacity tagged with its own build_year.
    for horizon in future_horizons:
        clustering.n.add(
            "Link",
            name=itls.interface,
            suffix=f"{FWD_SUFFIX}_{horizon}",
            bus0=buses.loc[itls.r].index,
            bus1=buses.loc[itls.rr].index,
            p_nom=0.0,
            p_nom_min=0.0,
            p_max_pu=1.0,
            p_min_pu=0.0,
            length=length_km,
            capital_cost=capital_cost,
            p_nom_extendable=False,
            efficiency=efficiency,
            carrier="AC",
            build_year=horizon,
            lifetime=lifetime,
        )
        clustering.n.add(
            "Link",
            name=itls.interface,
            suffix=f"{REV_SUFFIX}_{horizon}",
            bus0=buses.loc[itls.rr].index,
            bus1=buses.loc[itls.r].index,
            p_nom=0.0,
            p_nom_min=0.0,
            p_max_pu=1.0,
            p_min_pu=0.0,
            length=length_km,
            capital_cost=capital_cost,
            p_nom_extendable=False,
            efficiency=efficiency,
            carrier="AC",
            build_year=horizon,
            lifetime=lifetime,
        )


def convert_to_transport(
    clustering,
    itl_fn,
    itl_cost_fn,
    itl_agg_fn,
    itl_agg_costs_fn,
    topological_boundaries,
    topology_aggregation,
    planning_horizons,
    lifetime,
    agg_busmap=None,
):
    """
    Replaces all Lines according to Links with the transfer capacity specified
    by the ITLs.
    """
    clustering.n.remove("Line", clustering.n.lines.index)
    buses = clustering.n.buses.copy()

    itls = pd.read_csv(itl_fn)
    itl_cost = pd.read_csv(itl_cost_fn)
    itls.columns = itls.columns.str.lower()
    if topological_boundaries == "state":  # use reeds_state - abbreviations
        itls_filt = itls[
            itls.r.isin(clustering.n.buses["reeds_state"]) & itls.rr.isin(clustering.n.buses["reeds_state"])
        ]
    else:
        itls_filt = itls[
            itls.r.isin(clustering.n.buses[f"{topological_boundaries}"])
            & itls.rr.isin(clustering.n.buses[f"{topological_boundaries}"])
        ]
    add_itls(buses, itls_filt, itl_cost, planning_horizons, lifetime)

    if itl_agg_fn:
        assert agg_busmap is not None, "agg_busmap is required when itl_agg_fn is given."
        # Aggregating the ITLs to lower resolution
        itl_lower_res = pd.read_csv(itl_agg_fn)
        itl_lower_res.columns = itl_lower_res.columns.str.lower()
        itl_lower_res = itl_lower_res.rename(
            columns={"transgrp": "r", "transgrpp": "rr"},
        )

        itl_lower_res = itl_lower_res[  # Filter low-res ITLs to only include those that have an end in the network
            itl_lower_res.r.isin(buses["country"]) | itl_lower_res.rr.isin(buses["country"])
        ]
        aggregated_buses = agg_busmap.rename(index=lambda x: x.rsplit(" ", 1)[0])
        aggregated_buses = aggregated_buses[~aggregated_buses.index.duplicated(keep="first")]

        itl_lower_res = itl_lower_res[  # Filter low-res ITLs to only include those that have both ends in the network
            itl_lower_res.r.isin(buses["country"])
            & itl_lower_res.rr.isin(buses["country"])
            & (itl_lower_res.r.isin(agg_busmap.values) | itl_lower_res.rr.isin(agg_busmap.values))
        ]

        # itls from county to respective virtual bus
        itls_between = itls[  # Remove ITLs internal to the aggregated buses
            (itls.r.isin(aggregated_buses.index) | itls.rr.isin(aggregated_buses.index))
            & ~(itls.r.isin(aggregated_buses.index) & itls.rr.isin(aggregated_buses.index))
        ]
        itls_between = itls_between[  # Keep only ITLS which have end in network buses
            itls_between.r.isin(buses.index) | itls_between.rr.isin(buses.index)
        ]

        # Instead replace the itl aggregated bus with the new agg_bus
        itls_between.loc[itls_between.r.isin(aggregated_buses.index), "r"] = itls_between.r.map(
            aggregated_buses,
        ).dropna()
        itls_between.loc[itls_between.rr.isin(aggregated_buses.index), "rr"] = itls_between.rr.map(
            aggregated_buses,
        ).dropna()

        itl_lower_res = pd.concat([itl_lower_res, itls_between])
        itl_agg_costs = None if itl_agg_costs_fn is None else pd.concat([itl_cost, pd.read_csv(itl_agg_costs_fn)])
        add_itls(buses, itl_lower_res, itl_agg_costs, planning_horizons, lifetime)
        itls = pd.concat([itls_filt, itl_lower_res])
    else:
        itls = itls_filt

    # If bus 'p19' is in the network, add a link from it to 'p20'
    # reeds dataset is missing link to and from this zone
    if (
        topological_boundaries == "reeds_zone"
        and "p19" in clustering.n.buses.reeds_zone.unique()
        and "p20" in clustering.n.buses.reeds_zone.unique()
    ):
        buses_p19 = clustering.n.buses[clustering.n.buses.reeds_zone == "p19"]
        buses_p20 = clustering.n.buses[clustering.n.buses.reeds_zone == "p20"]
        existing_links = clustering.n.links[clustering.n.links.bus0.isin(buses_p19.index)]
        if existing_links.empty:
            sorted_horizons = sorted(int(h) for h in planning_horizons)
            first_horizon = sorted_horizons[0]
            future_horizons = sorted_horizons[1:]
            clustering.n.add(
                "Link",
                name=["p19_to_p20"],
                bus0=buses_p19.iloc[0].name,
                bus1=buses_p20.iloc[0].name,
                p_nom=300,
                length=0,
                p_min_pu=-1,
                p_nom_extendable=False,
                carrier="AC",
                build_year=first_horizon,
                lifetime=lifetime,
            )
            for horizon in future_horizons:
                clustering.n.add(
                    "Link",
                    name=[f"p19_to_p20_{horizon}"],
                    bus0=buses_p19.iloc[0].name,
                    bus1=buses_p20.iloc[0].name,
                    p_nom=0,
                    length=0,
                    p_min_pu=-1,
                    p_nom_extendable=False,
                    carrier="AC",
                    build_year=horizon,
                    lifetime=lifetime,
                )

    # Remove any disconnected buses
    unique_buses = buses.loc[itls.r].index.union(buses.loc[itls.rr].index).unique()
    disconnected_buses = clustering.n.buses.index[~clustering.n.buses.index.isin(unique_buses)]

    if len(disconnected_buses) > 0:
        logger.warning(
            f"Network configuration contains {len(disconnected_buses)} disconnected buses. ",
        )

    logger.info("Replaced Lines with Links for zonal model configuration.")
    return clustering


@dataclass
class AggregationPlan:
    """Carriers per ``clustering.resolution`` level, as ``cluster_network`` applies them.

    ``cluster_*`` carriers are merged per (cluster bus, carrier);
    ``resource_region_*`` carriers are merged per (``{simpl}`` bus, carrier) by the
    pre-pass and then passed through; ``kept_*`` carriers are passed through at
    their native level (EIA unit, Breakthrough plant, or the ``{simpl}`` region of
    a renewable generator).
    """

    cluster_generators: set[str] = field(default_factory=set)
    resource_region_generators: set[str] = field(default_factory=set)
    kept_generators: set[str] = field(default_factory=set)
    cluster_storage: set[str] = field(default_factory=set)
    resource_region_storage: set[str] = field(default_factory=set)
    kept_storage: set[str] = field(default_factory=set)

    @property
    def non_aggregated_generators(self) -> set[str]:
        """Generator carriers that keep a row per ``{simpl}`` region or unit through clustering."""
        return self.kept_generators | self.resource_region_generators

    @property
    def storage_kept_carriers(self) -> set[str]:
        """StorageUnit carriers that keep a row per ``{simpl}`` region or unit through clustering."""
        return self.kept_storage | self.resource_region_storage

    def describe(self) -> str:
        """One line per level for the log."""
        parts = []
        for label, gens, su in (
            ("cluster", self.cluster_generators, self.cluster_storage),
            ("resource_region (pre-pass)", self.resource_region_generators, self.resource_region_storage),
            ("native (passed through)", self.kept_generators, self.kept_storage),
        ):
            parts.append(f"{label}: generators {sorted(gens)}, storage {sorted(su)}")
        return "; ".join(parts)


def plan_aggregation(n, resolution: Resolution, renewable_carriers) -> AggregationPlan:
    """Sort every Generator and StorageUnit carrier of ``n`` into its ``clustering.resolution`` level."""
    plan = AggregationPlan()
    renewable_carriers = list(renewable_carriers or [])
    for component, df, (to_cluster, to_rr, to_keep) in (
        ("Generator", n.generators, (plan.cluster_generators, plan.resource_region_generators, plan.kept_generators)),
        ("StorageUnit", n.storage_units, (plan.cluster_storage, plan.resource_region_storage, plan.kept_storage)),
    ):
        for carrier in df.carrier.unique():
            cls = carrier_class(carrier, component, renewable_carriers)
            level = resolution.existing_level(carrier, cls)
            if level == "cluster":
                to_cluster.add(carrier)
            elif level == NATIVE_LEVEL[cls]:
                to_keep.add(carrier)
            elif level == "resource_region":
                to_rr.add(carrier)
            else:  # renewable at "base": the validator rejects it at parse time
                raise ValueError(
                    f"clustering.resolution: {component} carrier {carrier!r} (class {cls}) cannot be kept at "
                    f"level {level!r}",
                )
    return plan


def aggregate_rows_by_bus_carrier(
    n,
    component: str,
    carriers: set,
    strategies: dict,
    exclude: pd.Series | None = None,
) -> None:
    """Merge the rows of ``carriers`` per (bus, carrier) in place, on an identity busmap.

    Uses PyPSA's ``aggregateoneport`` (the same function the clustering uses),
    so the merged rows follow ``strategies`` as a cluster-level merge would
    (pass :func:`generator_merge_strategies` for generators, which carries the
    ramp-limit rule); they are named ``"<bus> <carrier>"``. The source rows are removed and
    only the merged rows are added back, with their time series. Rows flagged in
    ``exclude`` (e.g. remote contracted units behind the boundary) are left
    untouched.
    """
    carriers = set(carriers)
    if not carriers:
        return
    static = n.c[component].static
    if static.empty:
        return
    excluded = (
        exclude.reindex(static.index, fill_value=False).astype(bool)
        if exclude is not None
        else pd.Series(False, index=static.index)
    )
    selected = static.carrier.isin(carriers) & ~excluded
    if not selected.any():
        return
    n_groups = static.loc[selected].groupby(["bus", "carrier"]).ngroups

    # pypsa stores an averaged build_year as int, truncating: aggregate a float
    # copy and round it, as clustering_for_n_clusters does
    strategies = dict(strategies or {})
    float_year = strategies.get("build_year") is not None and "build_year" in static
    if float_year:
        static["build_year_float"] = static.build_year.astype(float)
        strategies["build_year_float"] = strategies["build_year"]

    # aggregateoneport selects rows by carrier only: hide the excluded rows behind
    # a carrier label it is not asked to aggregate, and restore them afterwards.
    hidden = excluded & static.carrier.isin(carriers)
    original_carrier = static.loc[hidden, "carrier"].copy()
    if hidden.any():
        static.loc[hidden, "carrier"] = static.loc[hidden, "carrier"] + "\x00excluded"
    try:
        busmap = n.buses.index.to_series()
        new_static, new_dynamic = aggregateoneport(
            n,
            busmap,
            component,
            carriers=sorted(carriers),
            custom_strategies=strategies,
        )
    finally:
        if hidden.any():
            static.loc[hidden, "carrier"] = original_carrier
        if float_year:
            static.drop(columns="build_year_float", inplace=True)

    merged = new_static.iloc[:n_groups].copy()
    if float_year:
        merged["build_year"] = merged.pop("build_year_float").round().astype(int)
    source = static.index[selected]
    survivors = static.index.difference(source)
    clash = merged.index.intersection(survivors)
    if len(clash):
        raise ValueError(
            f"aggregate_rows_by_bus_carrier: merged {component} names {list(clash)[:5]} collide with rows that "
            "are not merged",
        )
    merged_dynamic = {
        attr: df.loc[:, df.columns.intersection(merged.index)]
        for attr, df in new_dynamic.items()
        if not df.empty and len(df.columns.intersection(merged.index))
    }

    n.remove(component, source)
    n.add(component, merged.index, **merged)
    for attr, df in merged_dynamic.items():
        n._import_series_from_df(df, component, attr)
    logger.info(
        f"Aggregated {len(source)} {component} rows of {sorted(carriers)} into {len(merged)} rows per (bus, carrier).",
    )


def _strategies(n, aggregation_strategies: dict | None, component: str) -> dict:
    """Strategies of ``component``, with the same defaults as the clustering itself."""
    if component == "Generator":
        return generator_merge_strategies(n, aggregation_strategies)
    return dict(one_port_aggregation_strategies(aggregation_strategies).get(component) or {})


def prepare_resolution(n, resolution: Resolution, renewable_carriers, aggregation_strategies) -> AggregationPlan:
    """Everything ``cluster_network`` does to ``n`` for ``clustering.resolution`` before the busmap.

    Plans the levels, merges the ``resource_region``-level carriers per
    (``{simpl}`` bus, carrier) (remote units behind the boundary excluded), sets
    ``land_region`` of every carrier that keeps a ``{simpl}``-level row to its
    bus, and sets the region columns (``assign_pre_clustering_regions``).
    """
    plan = plan_aggregation(n, resolution, renewable_carriers)
    logger.info(f"clustering.resolution ({resolution.source}): {plan.describe()}")

    for component, carriers in (
        ("Generator", plan.resource_region_generators),
        ("StorageUnit", plan.resource_region_storage),
    ):
        static = n.c[component].static
        external = (
            static["region_level"].eq(LEVEL_EXTERNAL)
            if "region_level" in static.columns
            else pd.Series(False, index=static.index)
        )
        aggregate_rows_by_bus_carrier(
            n,
            component,
            carriers,
            _strategies(n, aggregation_strategies, component),
            exclude=external,
        )

    non_aggregated = plan.non_aggregated_generators
    mask = n.generators.carrier.isin(non_aggregated)
    n.generators.loc[mask, "land_region"] = n.generators.loc[mask, "bus"]

    assign_pre_clustering_regions(
        n,
        non_aggregated,
        storage_kept_carriers=plan.storage_kept_carriers,
    )
    return plan


def post_aggregate_cluster_level(
    n,
    plan: AggregationPlan,
    aggregate_carriers,
    aggregation_strategies,
    *,
    generators: bool,
    storage: bool,
) -> None:
    """Merge the ``cluster``-level carriers per (cluster bus, carrier) on an already clustered network.

    Used where the PyPSA clustering did not merge them: the fast path (busmap
    is the identity, so nothing was merged) and, for storage, a block that mixes
    storage levels (the clustering then keeps every storage row).
    ``aggregate_carriers`` are the cluster-level generator carriers, with the
    efficiency-class labels when ``consider_efficiency_classes`` is on.
    """
    if generators:
        aggregate_rows_by_bus_carrier(
            n,
            "Generator",
            set(aggregate_carriers),
            _strategies(n, aggregation_strategies, "Generator"),
        )
    if storage:
        aggregate_rows_by_bus_carrier(
            n,
            "StorageUnit",
            plan.cluster_storage,
            _strategies(n, aggregation_strategies, "StorageUnit"),
        )


def cluster_regions(busmaps, input=None, output=None):
    """Create new geojson files for the clustered regions."""
    busmap = reduce(lambda x, y: x.map(y), busmaps[1:], busmaps[0])

    for which in ("regions_onshore", "regions_offshore"):
        regions = gpd.read_file(getattr(input, which))
        out_path = getattr(output, which)

        # A footprint far from the coast (e.g. model_topology.include:
        # {reeds_state: [UT]}) has no offshore regions; the empty geojson then
        # reads back without a "name" column. Pass it through unchanged.
        if regions.empty:
            regions.to_file(out_path)
            plot_geojson(out_path)
            continue

        # Check if name column contains float values before indexing
        try:
            # Try to convert to float to see if values are numeric
            pd.to_numeric(regions["name"], errors="raise")
            is_float = True
        except (ValueError, TypeError):
            is_float = False

        # Preserve representative coordinates alongside geometry; downstream
        # consumers (e.g. build_renewable_profiles) require x/y on each cluster,
        # add_electricity.match_plant_to_bus requires `country` on each region.
        keep_cols = [c for c in ("name", "x", "y", "country", "geometry") if c in regions.columns]
        regions = regions.reindex(columns=keep_cols).set_index("name")

        # Convert float indices to string representation of integers if needed
        if is_float:
            regions.index = regions.index.astype(float).astype(int).astype(str)

        # Dissolve regions according to busmap; mean-aggregate coords so the
        # cluster's x/y match pypsa's mean aggregation of the underlying buses.
        agg = {c: "mean" for c in ("x", "y") if c in regions.columns}
        if "country" in regions.columns:
            agg["country"] = "first"
        regions_c = regions.dissolve(
            busmap,
            aggfunc=agg if agg else "first",
        )
        regions_c.index.name = "name"
        regions_c = regions_c.reset_index()
        regions_c.to_file(out_path)
        plot_geojson(out_path)


def plot_busmap(n, busmap, fn=None):
    cs = busmap.unique()
    cr = sns.color_palette("hls", len(cs))
    n.plot(bus_color=busmap.map(dict(zip(cs, cr))))
    if fn is not None:
        plt.savefig(fn, bbox_inches="tight")
    del cs, cr


def calibrate_tamu_transmission_capacity(
    clustering,
    reeds_capacity_file,
    topological_boundaries,
    s_max_pu,
    length_factor,
    costs,
    build_year,
    lifetime,
    use_original_region=False,
    cost_model=None,
    county_shapes=None,
):
    """
    Apply REEDS transmission capacity data to correct the aggregated TAMU network.

    For lines present in both TAMU and REEDS: correct capacity and electrical parameters.
    For lines present in REEDS but missing in TAMU: add new lines with calculated parameters.

    Parameters
    ----------
    clustering : pypsa.clustering.spatial.Clustering
        The clustered network object
    reeds_capacity_file : str
        Path to REEDS transmission capacity CSV file
    topological_boundaries : str
        The topological boundary level ('state', 'reeds_zone', 'county')
    s_max_pu : float
        Maximum loading factor for lines (from config lines:s_max_pu)
    length_factor : float
        Factor to multiply air-line distance for line length calculation
    costs : pd.DataFrame
        Technology costs dataframe with transmission line cost parameters
    build_year : int
        Build year stamped on calibrated existing TAMU lines and new REEDS-backfill lines.
    lifetime : int | float
        Lifetime stamped on calibrated existing TAMU lines and new REEDS-backfill lines.
    use_original_region : bool
        If True, use original region info saved before aggregation
    cost_model : regional_cost.TransmissionCostModel, optional
        When given (with ``county_shapes``), lines backfilled from REEDS are
        priced by region and voltage instead of the national HVAC cost.
    county_shapes : str, optional
        County polygons used to locate the backfilled lines' endpoints.
    """
    logger.info("Calibrate TAMU transmission capacity...")

    hvac_overhead_cost = costs.at["HVAC overhead", "annualized_capex_per_mw_km"]

    # Read REEDS capacity data
    reeds_data = pd.read_csv(reeds_capacity_file)
    reeds_data.columns = reeds_data.columns.str.lower()

    # Create mapping from interface to maximum capacity
    # Use the larger value between forward and reverse divided by s_max_pu as new s_nom
    reeds_data["max_capacity_mw"] = np.maximum(reeds_data["mw_f0"], reeds_data["mw_r0"])
    reeds_data["new_s_nom"] = reeds_data["max_capacity_mw"] / s_max_pu

    # Create bidirectional mapping from region pairs to new s_nom and original data
    reeds_capacity_map = {}
    reeds_interface_data = {}
    for _, row in reeds_data.iterrows():
        key1 = f"{row['r']}-{row['rr']}"
        key2 = f"{row['rr']}-{row['r']}"
        reeds_capacity_map[key1] = row["new_s_nom"]
        reeds_capacity_map[key2] = row["new_s_nom"]
        reeds_interface_data[key1] = row
        reeds_interface_data[key2] = row

    # Track which REEDS interfaces are matched by existing TAMU lines
    matched_reeds_interfaces = set()

    # Get lines from the network
    lines = clustering.n.lines.copy()
    lines_not_in_reeds = []
    lines_updated = 0

    # Build region to bus mapping for later adding missing lines
    region_to_bus = {}
    for bus_id, bus in clustering.n.buses.iterrows():
        if use_original_region:
            region_field = f"original_{topological_boundaries}"
            if region_field in bus.index:
                region = bus[region_field]
            else:
                region = bus.get(topological_boundaries, bus.get("country", ""))
        else:
            if topological_boundaries == "state":
                region = bus.get("reeds_state", bus.get("country", ""))
            elif topological_boundaries == "reeds_zone":
                region = bus.get("reeds_zone", bus.get("country", ""))
            elif topological_boundaries == "county":
                region = bus.get("county", bus.get("country", ""))
            else:
                region = bus.get("country", "")

        if region and region != "na":
            if region not in region_to_bus:
                region_to_bus[region] = []
            region_to_bus[region].append(bus_id)

    # Update existing lines
    for line_idx in lines.index:
        line = lines.loc[line_idx]
        bus0 = clustering.n.buses.loc[line.bus0]
        bus1 = clustering.n.buses.loc[line.bus1]

        # Determine which field to use for region identification
        if use_original_region:
            region_field = f"original_{topological_boundaries}"
            if region_field in bus0.index and region_field in bus1.index:
                region0 = bus0[region_field]
                region1 = bus1[region_field]
            else:
                logger.warning(f"Original region field '{region_field}' not found, using current region")
                region0 = bus0.get(topological_boundaries, bus0.get("country", ""))
                region1 = bus1.get(topological_boundaries, bus1.get("country", ""))
        else:
            # Use current region assignment based on topological_boundaries
            if topological_boundaries == "state":
                region0 = bus0.get("reeds_state", bus0.get("country", ""))
                region1 = bus1.get("reeds_state", bus1.get("country", ""))
            elif topological_boundaries == "reeds_zone":
                region0 = bus0.get("reeds_zone", bus0.get("country", ""))
                region1 = bus1.get("reeds_zone", bus1.get("country", ""))
            elif topological_boundaries == "county":
                region0 = bus0.get("county", bus0.get("country", ""))
                region1 = bus1.get("county", bus1.get("country", ""))
            else:
                region0 = bus0.get("country", "")
                region1 = bus1.get("country", "")

        line_key = f"{region0}-{region1}"

        if line_key in reeds_capacity_map:
            # Mark this REEDS interface as matched
            matched_reeds_interfaces.add(line_key)
            matched_reeds_interfaces.add(f"{region1}-{region0}")  # Add reverse direction

            # Update line parameters based on REEDS capacity
            old_s_nom = line["s_nom"] if line["s_nom"] > 0 else 1.0  # Avoid division by zero
            new_s_nom = reeds_capacity_map[line_key]
            capacity_ratio = new_s_nom / old_s_nom

            # Update s_nom
            clustering.n.lines.loc[line_idx, "s_nom"] = new_s_nom
            # Stamp these as existing brownfield infrastructure
            clustering.n.lines.loc[line_idx, "build_year"] = build_year
            clustering.n.lines.loc[line_idx, "lifetime"] = lifetime

            # Update electrical parameters based on power system principles
            if capacity_ratio != 1.0:
                # r (resistance) and x (reactance) are inversely proportional to capacity
                # (capacity increase through increased conductor cross-section)
                if line["r"] > 0:
                    clustering.n.lines.loc[line_idx, "r"] = line["r"] / capacity_ratio
                if line["x"] > 0:
                    clustering.n.lines.loc[line_idx, "x"] = line["x"] / capacity_ratio

                # b (susceptance) and g (conductance) are proportional to capacity
                clustering.n.lines.loc[line_idx, "b"] = line["b"] * capacity_ratio
                clustering.n.lines.loc[line_idx, "g"] = line["g"] * capacity_ratio

                lines_updated += 1
        else:
            # Lines not present in REEDS data, mark for removal
            lines_not_in_reeds.append(line_idx)

    # Remove lines not in REEDS data
    if lines_not_in_reeds:
        clustering.n.remove("Line", lines_not_in_reeds)

    logger.info(
        f"REEDS capacity corrections completed: {lines_updated} lines updated with REEDS data, "
        f"{len(lines_not_in_reeds)} lines removed (not in REEDS data)",
    )

    # Calculate average line parameters per unit length and capacity from existing lines
    # These will be used to estimate parameters for new lines
    existing_lines = clustering.n.lines
    # Calculate per-unit parameters: parameter / (length * s_nom)
    # For r and x: Ohm = (Ohm*km*MW) / (km * MW)
    avg_r_per_length_capacity = (existing_lines["r"] / existing_lines["length"] * existing_lines["s_nom"]).mean()
    avg_x_per_length_capacity = (existing_lines["x"] / existing_lines["length"] * existing_lines["s_nom"]).mean()
    # For b and g: S = (S*MW) / (km * MW)
    avg_b_per_length_capacity = (existing_lines["b"] * existing_lines["s_nom"] / existing_lines["length"]).mean()
    avg_g_per_length_capacity = (existing_lines["g"] * existing_lines["s_nom"] / existing_lines["length"]).mean()

    # Find REEDS interfaces that are not matched by existing TAMU lines
    # Collect all new lines to add in batch
    new_lines_data = []

    for interface_key, interface_row in reeds_interface_data.items():
        # Skip if already matched (check both directions)
        if interface_key in matched_reeds_interfaces:
            continue

        region0 = interface_row["r"]
        region1 = interface_row["rr"]

        # Skip if we already processed the reverse direction
        reverse_key = f"{region1}-{region0}"
        if reverse_key in matched_reeds_interfaces:
            matched_reeds_interfaces.add(interface_key)
            continue

        # Check if both regions have buses in the network
        if region0 not in region_to_bus or region1 not in region_to_bus:
            matched_reeds_interfaces.add(interface_key)
            matched_reeds_interfaces.add(reverse_key)
            continue

        # Get representative buses for each region (use first bus in each region)
        bus0_id = region_to_bus[region0][0]
        bus1_id = region_to_bus[region1][0]

        bus0 = clustering.n.buses.loc[bus0_id]
        bus1 = clustering.n.buses.loc[bus1_id]

        # Calculate distance using PyPSA's haversine function
        bus0_coords = pd.DataFrame([[bus0["x"], bus0["y"]]], columns=["x", "y"])
        bus1_coords = pd.DataFrame([[bus1["x"], bus1["y"]]], columns=["x", "y"])
        distance_km = pypsa.geo.haversine_pts(bus0_coords, bus1_coords)[0] * length_factor

        # Get capacity from REEDS data
        new_s_nom = interface_row["new_s_nom"]
        if new_s_nom == 0:
            continue

        # Calculate line parameters based on distance and capacity
        new_r = avg_r_per_length_capacity / new_s_nom * distance_km
        new_x = avg_x_per_length_capacity / new_s_nom * distance_km
        new_b = avg_b_per_length_capacity * new_s_nom / distance_km
        new_g = avg_g_per_length_capacity * new_s_nom / distance_km

        # Annualized cost per MW (pypsa multiplies by s_nom itself); replaced by
        # the regional cost below when a cost model is given.
        new_capital_cost = hvac_overhead_cost * distance_km

        # Generate unique line name
        line_name = f"REEDS_{region0}_{region1}"

        # Get v_nom from bus, handle NaN properly
        v_nom_value = bus0["v_nom"] if pd.notna(bus0["v_nom"]) else 230.0

        # Get interconnect, handle NaN properly
        bus0_interconnect = bus0["interconnect"] if pd.notna(bus0.get("interconnect")) else "NaN"
        bus1_interconnect = bus1["interconnect"] if pd.notna(bus1.get("interconnect")) else "NaN"

        if bus0_interconnect == bus1_interconnect:
            line_interconnect = bus0_interconnect
        else:
            line_interconnect = "NaN"

        # Collect line data
        new_lines_data.append(
            {
                "name": line_name,
                "bus0": bus0_id,
                "bus1": bus1_id,
                "v_nom": v_nom_value,
                "carrier": "AC",
                "underwater_fraction": 0.0,
                "s_nom": new_s_nom,
                "s_nom_extendable": False,
                "length": distance_km,
                "r": new_r,
                "x": new_x,
                "b": new_b,
                "g": new_g,
                "capital_cost": new_capital_cost,
                "interconnect": line_interconnect,
                "num_parallel": 1,
            },
        )

        matched_reeds_interfaces.add(interface_key)
        matched_reeds_interfaces.add(reverse_key)

    # Batch add all new lines using madd
    if new_lines_data:
        new_lines_df = pd.DataFrame(new_lines_data)
        if cost_model is not None:
            # Price the backfilled interfaces like every other line: ReEDS route
            # cost between the endpoint counties x voltage ratio, per great-circle
            # km (distance_km carries length_factor, which ReEDS prices embed).
            bus_county = assign_bus_counties(clustering.n.buses, county_shapes)
            unit = cost_model.ac_unit_cost(
                bus_county.reindex(new_lines_df["bus0"]).set_axis(new_lines_df.index),
                bus_county.reindex(new_lines_df["bus1"]).set_axis(new_lines_df.index),
                new_lines_df["v_nom"].to_numpy(),
            )
            annuity = calculate_annuity(
                costs.at["HVAC overhead", "cost_recovery_period_years"],
                costs.at["HVAC overhead", "wacc_real"],
            )
            new_lines_df[BRANCH_CAPEX_COL] = unit.to_numpy()
            new_lines_df["capital_cost"] = annuity * unit.to_numpy() * new_lines_df["length"] / length_factor
        clustering.n.add(
            "Line",
            name=new_lines_df["name"],
            bus0=new_lines_df["bus0"].values,
            bus1=new_lines_df["bus1"].values,
            v_nom=new_lines_df["v_nom"].values,
            carrier=new_lines_df["carrier"].values,
            underwater_fraction=new_lines_df["underwater_fraction"].values,
            s_nom=new_lines_df["s_nom"].values,
            s_nom_extendable=new_lines_df["s_nom_extendable"].values,
            length=new_lines_df["length"].values,
            r=new_lines_df["r"].values,
            x=new_lines_df["x"].values,
            b=new_lines_df["b"].values,
            g=new_lines_df["g"].values,
            capital_cost=new_lines_df["capital_cost"].values,
            interconnect=new_lines_df["interconnect"].values,
            num_parallel=new_lines_df["num_parallel"].values,
            build_year=build_year,
            lifetime=lifetime,
        )
        if BRANCH_CAPEX_COL in new_lines_df:
            clustering.n.lines.loc[new_lines_df["name"], BRANCH_CAPEX_COL] = new_lines_df[BRANCH_CAPEX_COL].to_numpy()

    logger.info(
        f"Added {len(new_lines_data)} missing lines from REEDS data that were not present in TAMU network",
    )


if __name__ == "__main__":
    if "snakemake" not in globals():
        from _helpers import mock_snakemake

        snakemake = mock_snakemake(
            "cluster_network",
            simpl="33",
            clusters="33",
            interconnect="western",
        )
    configure_logging(snakemake)

    params = snakemake.params
    solver_name = snakemake.config["solving"]["solver"]["name"]

    if str(snakemake.input.network).endswith(".pkl"):
        import dill as pickle

        with open(snakemake.input.network, "rb") as fh:
            n = pickle.load(fh)
    else:
        n = pypsa.Network(snakemake.input.network)

    schema_entry = log_network_schema(n, stage="entry")

    n.set_investment_periods(
        periods=snakemake.params.planning_horizons,
    )

    # Stamp REEDS-derived and existing transmission as pre-existing brownfield infrastructure
    # so PyPSA's per-period active-asset logic treats them correctly across investment periods.
    transmission_build_year = int(min(snakemake.params.planning_horizons))
    transmission_lifetime = TRANSMISSION_LIFETIME

    topological_boundaries = params.topological_boundaries
    transport_model = is_transport_model(params.transmission_network)
    topology_aggregation = params.topology_aggregation

    exclude_carriers = params.cluster_network.get("exclude_carriers") or []

    # Spatial resolution of each asset class (clustering_resolution.py): the
    # clustering.resolution block, or the block a deprecated suffix letter stands for.
    cluster_wc = snakemake.wildcards.get("clusters", None) or snakemake.wildcards.get("clusters_hires", None)
    resolution = resolve_resolution(cluster_wc, params.resolution, exclude_carriers)
    for message in deprecation_messages(resolution, cluster_wc, exclude_carriers, params.resolution):
        logger.warning(message)
    n_clusters, _ = parse_clusters(cluster_wc)
    if n_clusters is None:  # "all"
        n_clusters = len(n.buses)

    plan = prepare_resolution(
        n,
        resolution,
        params.renewable_carriers,
        params.aggregation_strategies,
    )
    aggregate_carriers = set(plan.cluster_generators)
    aggregate_storage_units = not plan.storage_kept_carriers

    if params.cluster_network.get("consider_efficiency_classes", False):
        carriers = []
        for c in aggregate_carriers:
            gens = n.generators.query("carrier == @c")
            low = gens.efficiency.quantile(0.10)
            high = gens.efficiency.quantile(0.90)
            if low >= high or low.round(2) == high.round(2):
                carriers += [c]
            else:
                labels = ["low", "medium", "high"]
                suffix = pd.cut(
                    gens.efficiency,
                    bins=[0, low, high, 1],
                    labels=labels,
                ).astype(str)
                carriers += [f"{c} {label} efficiency" for label in labels]
                n.generators.update(
                    {"carrier": gens.carrier + " " + suffix + " efficiency"},
                )
        aggregate_carriers = carriers

    costs = load_costs(snakemake.input.tech_costs, params.costs)

    regional_transmission_costs = snakemake.config["lines"].get("regional_costs", True)
    # Only needed to price the lines calibrate_tamu_transmission_capacity backfills.
    transmission_cost_model = None
    if regional_transmission_costs and params.transmission_network == "tamu":
        from money import dollar_year_from_config

        transmission_cost_model = TransmissionCostModel.from_files(
            snakemake.input.itl_costs_county,
            snakemake.input.transmission_basecost,
            dollar_year=dollar_year_from_config(snakemake.config),
            voltage_factor=snakemake.config["lines"].get("voltage_factor", False),
        )

    if n_clusters == len(n.buses) and not transport_model and not (plan.cluster_generators or plan.cluster_storage):
        # Fast-path if no clustering is necessary: the buses stay and no carrier is at the
        # cluster level (`all` with the default block, or a block that keeps every class).
        busmap = n.buses.index.to_series()
        linemap = n.lines.index.to_series()
        clustering = pypsa.clustering.spatial.Clustering(
            n,
            busmap,
            linemap,
        )
    else:
        custom_busmap = params.custom_busmap
        if custom_busmap:
            custom_busmap = pd.read_csv(
                snakemake.input.custom_busmap,
                index_col=0,
            ).squeeze("columns")
            custom_busmap.index = custom_busmap.index.astype(str)
            logger.info(f"Imported custom busmap from {snakemake.input.custom_busmap}")
        elif n_clusters == len(n.buses) and not transport_model:
            # keep every bus; only merge the cluster-level carriers per bus
            custom_busmap = n.buses.index.to_series()
            logger.info(
                f"Keeping all {n_clusters} buses and aggregating the generators of {sorted(aggregate_carriers)}."
            )

        if transport_model:
            # Prepare data for transport model
            itl_agg_fn = None
            itl_agg_costs_fn = None
            agg_busmap = None
            logger.info(
                f"Aggregating to transport model with {topological_boundaries} zones.",
            )
            match topological_boundaries:
                case "state":
                    custom_busmap = n.buses.reeds_state.copy()
                    itl_fn = snakemake.input.itl_state
                    itl_cost_fn = snakemake.input.itl_costs_state
                case "reeds_zone":
                    custom_busmap = n.buses.reeds_zone.copy()
                    itl_fn = snakemake.input.itl_reeds_zone
                    itl_cost_fn = snakemake.input.itl_costs_reeds_zone
                case "county":
                    custom_busmap = n.buses.county.copy()
                    itl_fn = snakemake.input.itl_county
                    itl_cost_fn = snakemake.input.itl_costs_county
                case _:
                    raise ValueError(
                        f"Unknown aggregation zone {topological_boundaries}",
                    )

            if topology_aggregation:
                assert isinstance(
                    topology_aggregation,
                    dict,
                ), "topology_aggregation must be a dictionary."
                assert len(topology_aggregation) == 1, "topology_aggregation must contain exactly one key."

                # Save original region info before aggregation for later REEDS capacity correction
                n.buses[f"original_{topological_boundaries}"] = n.buses[topological_boundaries].copy()

                # Extract the single key and value
                key, value = next(iter(topology_aggregation.items()))
                agg_busmap = n.buses[key][n.buses[key].isin(value)]
                logger.info(f"Aggregating {agg_busmap.unique()} {key} zones.")
                custom_busmap.update(agg_busmap.copy())
                n.buses.loc[agg_busmap.index, "country"] = agg_busmap
                if key == "trans_grp":
                    n.buses.loc[agg_busmap.index, "reeds_zone"] = "na"
                    n.buses.loc[agg_busmap.index, "reeds_ba"] = "na"
                    n.buses.loc[agg_busmap.index, "reeds_state"] = "na"
                    n.buses.loc[agg_busmap.index, "county"] = "na"
                if key == "reeds_zone":
                    n.buses.loc[agg_busmap.index, "county"] = "na"
                if key == "reeds_state":
                    n.buses.loc[agg_busmap.index, "county"] = "na"
                itl_agg_fn = snakemake.input[f"itl_{key}"]
                itl_agg_costs_fn = snakemake.input.get(f"itl_costs_{key}", None)

            logger.info("Using Transport Model.")
            nodes_req = custom_busmap.unique()

            assert n_clusters == len(
                nodes_req,
            ), f"Number of clusters must be {len(nodes_req)} for current configuration."

            if topological_boundaries != "state":  # nerc_reg was droped in the "state" case
                n.buses.interconnect = n.buses.nerc_reg.map(REEDS_NERC_INTERCONNECT_MAPPER)
            n.lines = n.lines.drop(columns=["interconnect"])

        if (
            topological_boundaries == "state"
        ):  # Some states span multiple interconnects and will affect clustering_for_n_clusters
            n.buses = n.buses.drop(columns=["interconnect"])

        clustering = clustering_for_n_clusters(
            n,
            n_clusters,
            custom_busmap,
            aggregate_carriers,
            params.length_factor,
            params.aggregation_strategies,
            solver_name,
            params.cluster_network["algorithm"],
            params.focus_weights,
            weighting_strategy=params.cluster_network.get("weighting_strategy", None),
            aggregate_storage_units=aggregate_storage_units,
        )
        if not aggregate_storage_units:
            # mixed storage levels: merge the cluster-level carriers after the fact
            post_aggregate_cluster_level(
                clustering.n,
                plan,
                aggregate_carriers,
                params.aggregation_strategies,
                generators=False,
                storage=True,
            )

        # add interconnect information back to clustered network
        if topological_boundaries == "state":
            clustering.n.buses["interconnect"] = clustering.n.buses["reeds_state"].map(
                STATES_INTERCONNECT_MAPPER,
            )

        if transport_model:
            # Use Reeds Data
            clustering = convert_to_transport(
                clustering,
                itl_fn,
                itl_cost_fn,
                itl_agg_fn,
                itl_agg_costs_fn,
                topological_boundaries,
                topology_aggregation,
                snakemake.params.planning_horizons,
                transmission_lifetime,
                agg_busmap=agg_busmap,
            )
        else:
            # Re-price on the clustered buses. With lines.regional_costs the
            # unit cost aggregated above (capacity-weighted) is kept and only the
            # great-circle length of each new corridor changes.
            update_transmission_costs(clustering.n, costs, regional=regional_transmission_costs)

    # Only the synthetic TAMU grid is calibrated to ReEDS interface capacities.
    # 'hifld' keeps the ratings build_hifld_grid gives HIFLD's real corridors.
    if params.transmission_network == "tamu":
        # Apply REEDS transmission capacity corrections
        logger.info("Applying REEDS transmission capacity corrections to TAMU network...")

        # Select appropriate REEDS capacity file based on topological_boundaries
        match topological_boundaries:
            case "state":
                reeds_capacity_file = snakemake.input.itl_state
            case "reeds_zone":
                reeds_capacity_file = snakemake.input.itl_reeds_zone
            case "county":
                reeds_capacity_file = snakemake.input.itl_county
            case _:
                raise ValueError(
                    f"Unknown topological_boundaries: {topological_boundaries}. "
                    f"Valid values are 'state', 'reeds_zone', 'county'",
                )

        # Get s_max_pu from config
        s_max_pu = params.get("s_max_pu", 0.7)  # Default to 0.7 if not specified

        # Check if topology_aggregation was used (original region info saved)
        use_original_region = False
        if hasattr(clustering.n.buses, "columns"):
            use_original_region = f"original_{topological_boundaries}" in clustering.n.buses.columns

        # Apply corrections
        calibrate_tamu_transmission_capacity(
            clustering,
            reeds_capacity_file,
            topological_boundaries,
            s_max_pu,
            params.length_factor,
            costs,
            transmission_build_year,
            transmission_lifetime,
            use_original_region=use_original_region,
            cost_model=transmission_cost_model,
            county_shapes=snakemake.input.get("county_shapes"),
        )

    # Defensive backstop: stamp any transmission Line/Link still carrying PyPSA's default
    # build_year=0 / lifetime=inf so existing infrastructure (e.g. TAMU lines from
    # build_base_network.py) is treated as pre-existing brownfield in myopic per-period
    # accounting. The targeted edits in convert_to_transport/calibrate_tamu_transmission_capacity
    # already cover the REEDS path; this catches everything else.
    lines = clustering.n.lines
    if not lines.empty:
        lines.loc[lines["build_year"] == 0, "build_year"] = transmission_build_year
        lines.loc[~np.isfinite(lines["lifetime"]), "lifetime"] = transmission_lifetime
    links = clustering.n.links
    if not links.empty:
        transmission_link_mask = links["carrier"].isin(["AC", "DC"])
        links.loc[transmission_link_mask & (links["build_year"] == 0), "build_year"] = transmission_build_year
        links.loc[transmission_link_mask & ~np.isfinite(links["lifetime"]), "lifetime"] = transmission_lifetime

    update_p_nom_max(clustering.n)
    clustering.n.generators.land_region = clustering.n.generators.land_region.fillna(
        clustering.n.generators.bus,
    )

    if params.cluster_network.get("consider_efficiency_classes"):
        labels = [f" {label} efficiency" for label in ["low", "medium", "high"]]
        nc = clustering.n
        nc.generators["carrier"] = nc.generators.carrier.replace(labels, "", regex=True)

    clustering.n.meta = dict(
        snakemake.config,
        **dict(wildcards=dict(snakemake.wildcards)),
    )
    # The resolved block: add_extra_components refuses a network whose block differs
    # from the one it resolves.
    clustering.n.meta["clustering_resolution"] = resolution.to_dict()

    clustering.n.set_investment_periods(
        periods=snakemake.params.planning_horizons,
    )

    log_network_schema(clustering.n, stage="exit", baseline=schema_entry)
    clustering.n.export_to_netcdf(snakemake.output.network)
    # The record the stamp input of this rule is compared with (common.smk).
    with open(snakemake.output.resolution, "w") as record:
        record.write(resolution_text(resolution))

    for attr in (
        "busmap",
        "linemap",
    ):  # also available: linemap_positive, linemap_negative
        getattr(clustering, attr).to_csv(snakemake.output[attr])

    cluster_regions((clustering.busmap,), snakemake.input, snakemake.output)
    n.consistency_check()
    logger.info(f"Saved clustered network to {snakemake.output.network}")
