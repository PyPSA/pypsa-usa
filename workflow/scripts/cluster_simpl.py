# BY PyPSA-USA Authors
"""Optional clustering of the substation-level network to ``{simpl}`` clusters.

Second stage of the topology-aggregation pipeline. Consumes the substation-level
topology produced by :mod:`aggregate_to_substations` (buses, lines, links only —
no loads, generators, or storage attached) and either:

- When ``{simpl}`` is empty: pass-through the substation-level network and regions.
- When ``{simpl}=county``: one bus per county (county FIPS busmap).
- When ``{simpl}=N`` and ``simplify_network.weighting_strategy`` is ``population``
  or ``demand-capacity``: k-means cluster to N buses using ``n.buses.load_weight``
  as the static per-bus weight (i.e. ``weighting_strategy=population``), then
  dissolve the substation Voronoi cells accordingly.
- When ``{simpl}=N`` and ``weighting_strategy`` is ``resource``: allocate the N
  regions to the ``(country, sub_network)`` groups by a blend of renewable
  potential energy (every profiled renewable carrier, offshore carriers sharing
  ``resource_weighting.offshore_share``) and population, then partition each
  group by Ward HAC on the substations' CF profiles under a
  substation-polygon contiguity constraint (or by resource k-means). Inputs come
  from rule ``build_substation_resource_potential``; see
  :mod:`resource_clustering`. For ``county`` and ``""`` the resource strategy is
  a logged no-op.

Because the input network has no time-varying data attached, the k-means path
always uses the ``population`` weighting branch for ``population`` and
``demand-capacity``. Demand-capacity weighting requires loads to be attached,
which only happens at the downstream ``cluster_network`` step.

HAC on bus coordinates is no longer supported; ``cluster_network.busmap_for_n_clusters``
will raise if ``algorithm: hac`` is selected (the resource path's Ward HAC is separate).
"""

import logging

import geopandas as gpd
import pandas as pd
import pypsa
from _helpers import configure_logging, log_network_schema, plot_geojson, update_p_nom_max
from cluster_network import apply_focus_weights, cluster_regions, clustering_for_n_clusters, normed
from resource_clustering import (
    active_carriers,
    adjacency_matrix,
    allocate_regions,
    busmap_by_hac,
    busmap_by_kmeans_groups,
    hac_features,
    kmeans_features,
    read_cf_steps,
    resource_bus_weights,
    sorted_ids,
)
from simpl_weighting_config import RESOURCE_WEIGHTING_DEFAULTS

logger = logging.getLogger(__name__)


def resolve_simpl_mode(value: str) -> str:
    """Map a `{simpl}` wildcard value to its dispatch branch.

    Returns one of:
      - "identity": pass-through (empty string)
      - "county":   fast-path using county FIPS as busmap
      - "kmeans":   numeric value -> N-cluster k-means

    Raises ValueError for anything else, listing the recognized values.
    """
    if value == "":
        return "identity"
    if value == "county":
        return "county"
    if value.isdigit():
        return "kmeans"
    raise ValueError(
        f"Unknown simpl wildcard value {value!r}. Recognized values are: "
        f'"" (identity pass-through), "county" (county FIPS fast-path), '
        f"or a positive integer (k-means).",
    )


def select_simpl_path(simpl: str, simplify_network: dict) -> str:
    """Which branch of ``cluster_simpl`` runs for a ``{simpl}`` value and ``simplify_network`` config.

    Returns ``"resource"`` (resource-quality partition: numeric ``{simpl}`` and
    ``weighting_strategy: resource``), ``"kmeans"`` (population k-means, every
    other strategy), ``"county"`` or ``"identity"``. ``resource`` with ``county``
    or ``""`` is a no-op for the strategy: those modes need no partition.
    """
    mode = resolve_simpl_mode(simpl)
    strategy = (simplify_network or {}).get("weighting_strategy", "population")
    if mode == "kmeans" and strategy == "resource":
        return "resource"
    return mode


def build_county_busmap(n: "pypsa.Network") -> "pd.Series":
    """Construct a sub_id -> '<reeds_zone>_<county_fips>' busmap.

    Used by the simpl='county' fast-path. The county field is the 5-digit FIPS
    GEOID assigned in build_base_network from county_shapes.GEOID, which is
    nationally unique; the reeds_zone prefix is added for human readability
    when inspecting clustered networks.
    """
    if "county" not in n.buses.columns or n.buses.county.isna().any():
        raise ValueError(
            "simpl='county' requires every substation bus to carry a non-null "
            "'county' attribute. This attribute is dropped by "
            "aggregate_to_substations when topological_boundaries='state'. "
            "Set model_topology.topological_boundaries to 'county' (or "
            "'reeds_zone') in your config, or use a numeric {simpl} wildcard.",
        )
    busmap = n.buses.reeds_zone.astype(str) + "_" + n.buses.county.astype(str)

    # A few counties straddle an interconnection seam (east Texas, MT/WY).
    # Buses of different interconnections must not be merged: pypsa refuses
    # to aggregate a disagreeing bus attribute, and the merge would join two
    # asynchronous systems. Those counties get one bus per interconnection.
    if "interconnect" in n.buses.columns:
        split = n.buses.groupby(busmap).interconnect.transform("nunique") > 1
        if split.any():
            groups = sorted(busmap[split].unique())
            busmap[split] = busmap[split] + "_" + n.buses.interconnect[split].astype(str)
            logger.info(
                "simpl='county': %d county group(s) span two interconnections and are split: %s",
                len(groups),
                groups,
            )
    return busmap.rename("busmap")


def build_resource_busmap(
    n: "pypsa.Network",
    table: "pd.DataFrame",
    cf_steps: "dict[str, pd.DataFrame]",
    edges: "pd.DataFrame",
    resource_weighting: dict,
    carriers: list[str],
    n_clusters: int,
    focus_weights: dict | None = None,
) -> "pd.Series":
    """Resource-quality busmap sub_id -> ``f"{country}{sub_network} {i}"``.

    ``table``, ``cf_steps`` (:func:`resource_clustering.read_cf_steps`) and
    ``edges`` are the outputs of rule ``build_substation_resource_potential``
    for the same ``elec_b``. Steps: topology; per-substation weight; factors
    per ``(country, sub_network)``; ``apply_focus_weights``; exact integer
    allocation; HAC or k-means per group. A carrier with zero potential energy
    in the footprint (offshore on an inland footprint) is left out of the
    weight and the features.
    """
    rw = {**RESOURCE_WEIGHTING_DEFAULTS, **(resource_weighting or {})}
    n.determine_network_topology()
    buses = n.buses.copy()
    buses.index = buses.index.astype(str)
    ids = sorted_ids(buses.index)

    table = table.copy()
    table.index = table.index.astype(str)
    if set(table.index) != set(ids):
        raise ValueError(
            "substation resource table does not match the network buses "
            f"({len(table.index.difference(ids))} extra, {len(ids.difference(table.index))} missing); "
            "it was built for another elec_b.",
        )
    table = table.loc[ids]
    for col in ("country", "sub_network"):
        if not (table[col].astype(str) == buses.loc[ids, col].astype(str)).all():
            raise ValueError(f"substation resource table column {col!r} disagrees with the network; stale table.")
    # The rule's output names carry the CF file, resolution and connectivity but
    # not the carrier set, so a table built for other carriers must fail loudly here.
    missing = [c for c in carriers if f"share_{c}" not in table.columns]
    active = active_carriers(table, carriers) if not missing else []
    missing += [c for c in active if c not in cf_steps]
    if missing:
        raise ValueError(
            f"substation resource outputs lack carriers {missing}; they were built for another "
            "electricity.renewable_carriers. Rerun rule build_substation_resource_potential (-R).",
        )
    if not active:
        raise ValueError(f"no clustering carrier has potential energy in the footprint: {carriers}")
    if dropped := [c for c in carriers if c not in active]:
        logger.warning("Resource simpl: carriers %s have no potential energy in the footprint; left out.", dropped)

    w = resource_bus_weights(
        table,
        table["load_weight"],
        active,
        float(rw["resource_share"]),
        float(rw["offshore_share"]),
    )
    keys = [buses.loc[ids, "country"].astype(str).to_numpy(), buses.loc[ids, "sub_network"].astype(str).to_numpy()]
    factors = w.groupby(keys).sum()
    factors.index.names = ["country", "sub_network"]
    factors = factors.pipe(normed)
    if focus_weights:
        factors = apply_focus_weights(factors, focus_weights)
    upper = buses.groupby([buses["country"].astype(str), buses["sub_network"].astype(str)]).size()
    upper.index.names = ["country", "sub_network"]
    alloc = allocate_regions(factors, n_clusters, upper)

    prefix = pd.Series(
        [c + s for c, s in alloc.index],
        index=alloc.index,
    )
    if prefix.duplicated().any():
        raise ValueError(f"(country, sub_network) label prefixes collide: {prefix[prefix.duplicated()].tolist()}")
    n_per_group = pd.Series(alloc.to_numpy(), index=prefix.to_numpy())
    groups = pd.Series(
        (buses.loc[ids, "country"].astype(str) + buses.loc[ids, "sub_network"].astype(str)).to_numpy(),
        index=ids,
    )
    logger.info(
        "Resource simpl allocation of %d regions over %d groups (partition %s): %s",
        n_clusters,
        len(alloc),
        rw["partition"],
        n_per_group[n_per_group > 1].to_dict(),
    )

    if rw["partition"] == "hac":
        features = hac_features({c: cf_steps[c] for c in active}, ids)
        busmap = busmap_by_hac(features, ids, groups, n_per_group, adjacency_matrix(edges, ids))
    elif rw["partition"] == "kmeans":
        features = kmeans_features(table, active, float(rw["cf_feature_km"]))
        busmap = busmap_by_kmeans_groups(features, w, groups, n_per_group)
    else:
        raise ValueError(f"resource_weighting.partition must be 'hac' or 'kmeans', got {rw['partition']!r}")

    if busmap.nunique() != n_clusters:
        raise AssertionError(f"resource busmap has {busmap.nunique()} regions, expected {n_clusters}")
    busmap = busmap.reindex(n.buses.index.astype(str))
    busmap.index = n.buses.index
    return busmap.rename("busmap")


if __name__ == "__main__":
    if "snakemake" not in globals():
        from _helpers import mock_snakemake

        snakemake = mock_snakemake(
            "cluster_simpl",
            interconnect="texas",
            simpl="50",
        )
    configure_logging(snakemake)
    params = snakemake.params
    solver_name = snakemake.config["solving"]["solver"]["name"]

    n = pypsa.Network(snakemake.input.network)
    schema_entry = log_network_schema(n, stage="entry")

    simpl_mode = resolve_simpl_mode(snakemake.wildcards.simpl)
    simpl_path = select_simpl_path(snakemake.wildcards.simpl, params.simplify_network)
    configured_strategy = params.simplify_network.get(
        "weighting_strategy",
        "population",
    )
    if configured_strategy == "resource" and simpl_path != "resource":
        logger.info(
            "weighting_strategy 'resource' is a no-op for simpl=%r (no partition runs).",
            snakemake.wildcards.simpl,
        )
    if simpl_path == "resource":
        n_clusters = int(snakemake.wildcards.simpl)
        resource_carriers = list(params.resource_carriers)
        busmap = build_resource_busmap(
            n,
            pd.read_csv(
                snakemake.input.resource_table,
                index_col="sub_id",
                dtype={"sub_id": str, "country": str, "sub_network": str},
            ),
            read_cf_steps(snakemake.input.resource_cf, resource_carriers),
            pd.read_csv(snakemake.input.resource_adjacency, dtype={"sub_a": str, "sub_b": str}),
            params.simplify_network.get("resource_weighting") or {},
            resource_carriers,
            n_clusters,
            focus_weights=params.focus_weights or None,
        )
        clustering = clustering_for_n_clusters(
            n,
            0,
            custom_busmap=busmap,
            aggregation_strategies=params.aggregation_strategies,
            line_length_factor=params.length_factor,
        )
        busmap = clustering.busmap
        n = clustering.n
        if len(n.buses) != n_clusters:
            raise AssertionError(f"resource simpl network has {len(n.buses)} buses, expected {n_clusters}")

        cluster_regions((busmap,), snakemake.input, snakemake.output)
    elif simpl_path in ("kmeans", "county"):
        if configured_strategy != "population":
            logger.info(
                "cluster_simpl runs before loads/generators are attached; using "
                "weighting_strategy='population' (n.buses.load_weight) regardless of "
                "configured '%s'.",
                configured_strategy,
            )

        # county fast-path: the busmap is the county FIPS partition, so no
        # k-means (and no cluster-count QP) runs at all.
        county_busmap = build_county_busmap(n) if simpl_mode == "county" else False

        clustering = clustering_for_n_clusters(
            n,
            0 if simpl_mode == "county" else int(snakemake.wildcards.simpl),
            custom_busmap=county_busmap,
            focus_weights=params.focus_weights,
            solver_name=solver_name,
            algorithm=params.simplify_network["algorithm"],
            aggregation_strategies=params.aggregation_strategies,
            line_length_factor=params.length_factor,
            weighting_strategy="population",
        )
        busmap = clustering.busmap
        n = clustering.n

        cluster_regions((busmap,), snakemake.input, snakemake.output)
    else:
        for which in ("regions_onshore", "regions_offshore"):
            regions = gpd.read_file(getattr(snakemake.input, which))
            # Substation-level region names carry a float ".0" suffix (e.g.
            # "35827.0") while the pass-through network keeps bare bus IDs
            # ("35827"). Normalize so regions_s{simpl} names match
            # n.buses.index — the invariant downstream consumers (e.g. the
            # godeeep path of build_renewable_profiles) rely on. The kmeans
            # branch gets the same normalization inside cluster_regions().
            # An empty layer (no offshore regions for an inland footprint) has
            # no "name" column; it is written through as is.
            if not regions.empty:
                try:
                    regions["name"] = pd.to_numeric(regions["name"]).astype(int).astype(str)
                except (ValueError, TypeError):
                    pass  # non-numeric names are already canonical
            out_path = getattr(snakemake.output, which)
            regions.to_file(out_path)
            plot_geojson(out_path)
        busmap = pd.Series(n.buses.index, index=n.buses.index, name="cluster_bus")

    busmap.index = busmap.index.astype(str)
    busmap = busmap.astype(str)
    busmap.index.name = "sub_id"
    busmap.name = "cluster_bus"
    busmap.to_csv(snakemake.output.busmap)

    update_p_nom_max(n)

    log_network_schema(n, stage="exit", baseline=schema_entry)
    n.export_to_netcdf(snakemake.output.network)
