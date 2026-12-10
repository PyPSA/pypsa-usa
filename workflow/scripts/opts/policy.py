import logging  # noqa: D100

import numpy as np
import pandas as pd
import pypsa
from opts._helpers import (
    ceil_precision,
    filter_components,
    floor_precision,
    get_last_snapshot,
    get_model_horizon,
    get_region_buses,
)

logger = logging.getLogger(__name__)

RPS_CARRIERS = [
    "onwind",
    "offwind",
    "offwind_floating",
    "solar",
    "hydro",
    "geothermal",
    "biomass",
    "biomass-95CCS",
    "EGS",
]
CES_CARRIERS = [
    *RPS_CARRIERS,
    "nuclear",
    "SMR",
    "OCHT",
    "CCHT",
    "CCGT-90CCS",
    "CCGT-95CCS",
    "CCGT-97CCS",
    "coal-95CCS",
    "coal-99CCS",
]


def add_technology_capacity_target_constraints(n, config):
    """
    Add Technology Capacity Target (TCT) constraint to the network.

    Add minimum or maximum levels of generator nominal capacity per carrier for individual regions.
    Each constraint can be designated for a specified planning horizon in multi-period models.
    Opts and path for technology_capacity_targets.csv must be defined in config.yaml.
    Default file is available at repo_data/config/policy_constraints/technology_capacity_targets.csv.

    Parameters
    ----------
    n : pypsa.Network
    config : dict

    Example
    -------
    scenario:
        opts: [Co2L-TCT-24H]
    electricity:
        technology_capacity_target: repo_data/config/policy_constraints/technology_capacity_target.csv
    """
    tct_data = pd.read_csv(config["electricity"]["technology_capacity_targets"], comment="#")
    if tct_data.empty:
        return

    model_horizon = get_model_horizon(n.model)

    for _, target in tct_data.iterrows():
        # pandas 3 infers a str row when most columns are strings; "max"/"min" get numbers below
        target = target.astype(object)
        planning_horizon = target.planning_horizon
        if planning_horizon != "all" and int(planning_horizon) > max(model_horizon):
            continue

        region_list = [region_.strip() for region_ in target.region.split(",")]
        carrier_list = [carrier_.strip() for carrier_ in target.carrier.split(",")]
        region_buses = get_region_buses(n, region_list)

        lhs_gens_ext = filter_components(
            n=n,
            component_type="Generator",
            planning_horizon=planning_horizon,
            carrier_list=carrier_list,
            region_buses=region_buses.index,
            extendable=True,
        )
        lhs_gens_existing = filter_components(
            n=n,
            component_type="Generator",
            planning_horizon=planning_horizon,
            carrier_list=carrier_list,
            region_buses=region_buses.index,
            extendable=False,
        )

        lhs_storage_ext = filter_components(
            n=n,
            component_type="StorageUnit",
            planning_horizon=planning_horizon,
            carrier_list=carrier_list,
            region_buses=region_buses.index,
            extendable=True,
        )
        lhs_storage_existing = filter_components(
            n=n,
            component_type="StorageUnit",
            planning_horizon=planning_horizon,
            carrier_list=carrier_list,
            region_buses=region_buses.index,
            extendable=False,
        )

        lhs_link_ext = filter_components(
            n=n,
            component_type="Link",
            planning_horizon=planning_horizon,
            carrier_list=carrier_list,
            region_buses=region_buses.index,
            extendable=True,
        )
        lhs_link_existing = filter_components(
            n=n,
            component_type="Link",
            planning_horizon=planning_horizon,
            carrier_list=carrier_list,
            region_buses=region_buses.index,
            extendable=False,
        )

        if region_buses.empty or (lhs_gens_ext.empty and lhs_storage_ext.empty and lhs_link_ext.empty):
            continue

        if not lhs_gens_ext.empty:
            grouper_g = pd.concat(
                [lhs_gens_ext.bus.map(n.buses.country), lhs_gens_ext.carrier],
                axis=1,
            ).rename_axis(
                "name",
            )
            lhs_g = n.model["Generator-p_nom"].loc[lhs_gens_ext.index].groupby(grouper_g).sum().rename(bus="country")
        else:
            lhs_g = None

        if not lhs_storage_ext.empty:
            grouper_s = pd.concat(
                [lhs_storage_ext.bus.map(n.buses.country), lhs_storage_ext.carrier],
                axis=1,
            ).rename_axis(
                "name",
            )
            lhs_s = n.model["StorageUnit-p_nom"].loc[lhs_storage_ext.index].groupby(grouper_s).sum()
        else:
            lhs_s = None

        if not lhs_link_ext.empty:
            grouper_l = pd.concat(
                [lhs_link_ext.bus1.map(n.buses.country), lhs_link_ext.carrier],
                axis=1,
            ).rename_axis(
                "name",
            )
            lhs_l = n.model["Link-p_nom"].loc[lhs_link_ext.index].groupby(grouper_l).sum()
        else:
            lhs_l = None

        if lhs_g is None and lhs_s is None and lhs_l is None:
            continue
        else:
            gen = lhs_g.sum() if lhs_g is not None else 0
            lnk = lhs_l.sum() if lhs_l is not None else 0
            sto = lhs_s.sum() if lhs_s is not None else 0

        lhs = gen + lnk + sto

        lhs_existing = lhs_gens_existing.p_nom.sum() + lhs_storage_existing.p_nom.sum() + lhs_link_existing.p_nom.sum()

        if target["max"] == "existing":
            target["max"] = ceil_precision(lhs_existing, 2)
        else:
            target["max"] = float(target["max"])

        if target["min"] == "existing":
            target["min"] = floor_precision(lhs_existing, 2)
        else:
            target["min"] = float(target["min"])

        if not np.isnan(target["min"]):
            rhs = floor_precision(target["min"] - lhs_existing, 2)

            n.model.add_constraints(
                lhs >= rhs,
                name=f"GlobalConstraint-{target.name}_{target.planning_horizon}_min",
            )

            logger.info(
                f"Adding TCT Constraint: Name: {target.name}, Planning Horizon: {target.planning_horizon}, Region: {target.region}, Carrier: {target.carrier}, Min Value: {target['min']}, Min Value Adj: {rhs}",
            )

        if not np.isnan(target["max"]):
            residual_tol = 1.0  # MW — treat clustering residuals below this as zero
            if target["max"] < lhs_existing:
                if lhs_existing - target["max"] > residual_tol:
                    logger.warning(
                        f"TCT max of {target['max']} MW for {target['carrier']} in region {target['region']} "
                        f"is below existing non-extendable capacity of {lhs_existing:.1f} MW — "
                        f"constraining new builds to 0 only (existing capacity cannot be retired via TCT)",
                    )
                else:
                    logger.warning(
                        f"TCT max of {target['max']} MW for {target['carrier']} is below existing "
                        f"{lhs_existing:.4f} MW (within {residual_tol} MW tolerance — treating as numerical residual)",
                    )
                lhs_existing = target["max"]  # clamp so rhs = 0 in both cases

            rhs = ceil_precision(target["max"] - lhs_existing, 2)

            n.model.add_constraints(
                lhs <= rhs,
                name=f"GlobalConstraint-{target.name}_{target.planning_horizon}_max",
            )

            logger.info(
                f"Adding TCT Constraint: Name: {target.name}, Planning Horizon: {target.planning_horizon}, Region: {target.region}, Carrier: {target.carrier}, Max Value: {target['max']}, Max Value Adj: {rhs}",
            )


def apply_forced_retirements(n, planning_horizon, config):
    """Zero out non-extendable generators scheduled for forced retirement.

    Must be called before n.optimize() so that retired capacity is excluded
    from the LP formulation. The TCT extra_functionality handles the same
    targets for extendable (newly-built) generators via optimizer constraints.

    In myopic foresight, prepare_brownfield() locks all previous-period
    generators as non-extendable. This function zeros their p_nom so the
    forced-retirement targets from the TCT CSV are actually enforced.
    """
    tct_path = config["electricity"].get("technology_capacity_targets")
    if not tct_path:
        return

    tct_data = pd.read_csv(tct_path, comment="#")
    if tct_data.empty:
        return

    for _, target in tct_data.iterrows():
        try:
            if pd.isna(target.get("max", float("nan"))) or float(target["max"]) != 0.0:
                continue
        except (ValueError, TypeError):
            continue  # skip non-numeric max values like "existing"

        th = target["planning_horizon"]
        if th != "all" and int(th) > planning_horizon:
            continue

        carrier_list = [c.strip() for c in str(target["carrier"]).split(",")]
        region_list = [r.strip() for r in str(target["region"]).split(",")]
        region_buses = get_region_buses(n, region_list)

        if region_buses.empty:
            continue

        gen_mask = (
            n.generators["carrier"].isin(carrier_list)
            & n.generators["bus"].isin(region_buses.index)
            & ~n.generators["p_nom_extendable"]
            & (n.generators["p_nom"] > 0)
        )
        retirement_gens = n.generators.index[gen_mask]

        if retirement_gens.empty:
            continue

        total_mw = n.generators.loc[retirement_gens, "p_nom"].sum()
        logger.info(
            f"Forced retirement: zeroing {len(retirement_gens)} non-extendable "
            f"{carrier_list} generator(s) in {region_list} "
            f"({total_mw:.1f} MW total) for planning horizon {planning_horizon}",
        )
        n.generators.loc[retirement_gens, ["p_nom", "p_nom_min", "p_nom_max"]] = 0.0
        # Clear ramp limits so the ramp constraint (p[t] ≥ p[t-1] - ramp_down * p_nom)
        # doesn't become p[t] ≥ prev_dispatch when p_nom=0, conflicting with p ≤ 0.
        n.generators.loc[retirement_gens, "ramp_limit_down"] = np.nan
        n.generators.loc[retirement_gens, "ramp_limit_up"] = np.nan
        # Clear time-varying ramp limits for the same reason.
        for attr in ("ramp_limit_down", "ramp_limit_up"):
            if attr in n.generators_t:
                cols = retirement_gens.intersection(n.generators_t[attr].columns)
                if not cols.empty:
                    n.generators_t[attr].drop(columns=cols, inplace=True)
        # Disable unit-commitment for retired generators to avoid min_up_time /
        # min_down_time constraints carrying over a committed status from the prior period.
        if "committable" in n.generators.columns:
            n.generators.loc[retirement_gens, "committable"] = False


def apply_zero_emission_retirements(n, planning_horizon, config):
    """Zero emitting generators in zero-CO2 planning horizons.

    apply_forced_retirements() covers carriers listed in the TCT CSV (CCGT, OCGT,
    coal, oil).  Carriers like waste and conventional geothermal are NOT in that
    CSV but can have p_min_pu > 0 (must-run ratings from ADS data).  When a
    national CO2 limit of 0 is active, any positive must-run dispatch from those
    carriers makes the model infeasible.

    This function handles two generator categories:

    1. Non-extendable emitting generators (frozen by freeze_prior_periods): zero their
       p_nom entirely so the CO2=0 constraint is satisfiable.

    2. Retirable (p_nom_extendable=True) emitting generators from prior periods: these
       are "existing" vintage assets that freeze_prior_periods made retirable so the
       optimizer can economically retire them.  With p_min_pu > 0, however, they create
       a degenerate feasible set — the only feasible solution is p_nom=0, p=0 — which
       prevents Gurobi's barrier method from finding a strictly interior starting point,
       causing it to report infeasible_or_unbounded after falling back to simplex.
       We force-retire them pre-solve (p_nom=0, non-extendable) to remove this degeneracy.
    """
    try:
        co2_lims = pd.read_csv(config["electricity"]["regional_Co2_limits"])
    except (KeyError, FileNotFoundError, TypeError):
        return
    mask = (co2_lims["regions"].str.strip() == "all") & (co2_lims["limit"] == 0)
    zero_emission_periods = set(co2_lims.loc[mask, "planning_horizon"])
    if planning_horizon not in zero_emission_periods:
        return

    emitting = set(n.carriers.index[n.carriers.co2_emissions.fillna(0) > 0])
    if not emitting:
        return

    def _zero_gens(gens):
        n.generators.loc[gens, ["p_nom", "p_nom_min", "p_nom_max"]] = 0.0
        n.generators.loc[gens, "p_nom_extendable"] = False
        n.generators.loc[gens, "p_min_pu"] = 0.0
        n.generators.loc[gens, "ramp_limit_down"] = np.nan
        n.generators.loc[gens, "ramp_limit_up"] = np.nan
        for attr in ("ramp_limit_down", "ramp_limit_up"):
            if attr in n.generators_t:
                cols = gens.intersection(n.generators_t[attr].columns)
                if not cols.empty:
                    n.generators_t[attr].drop(columns=cols, inplace=True)
        if "committable" in n.generators.columns:
            n.generators.loc[gens, "committable"] = False

    # --- non-extendable emitting generators ---
    nonext_mask = (
        n.generators["carrier"].isin(emitting) & ~n.generators["p_nom_extendable"] & (n.generators["p_nom"] > 0)
    )
    nonext_gens = n.generators.index[nonext_mask]
    if not nonext_gens.empty:
        total_mw = n.generators.loc[nonext_gens, "p_nom"].sum()
        carriers_found = n.generators.loc[nonext_gens, "carrier"].unique().tolist()
        logger.info(
            f"Zero-emission retirement: zeroing {len(nonext_gens)} non-extendable emitting "
            f"{carriers_found} generator(s) ({total_mw:.1f} MW total) for planning horizon "
            f"{planning_horizon} (CO2 limit = 0)",
        )
        _zero_gens(nonext_gens)

    # --- retirable (extendable) emitting generators ---
    # These are "existing" vintage assets made retirable by freeze_prior_periods.
    # Force-retire them to avoid a degenerate LP where the only feasible point is
    # p_nom=0, preventing Gurobi's barrier from initialising.
    retirable_mask = (
        n.generators["carrier"].isin(emitting)
        & n.generators["p_nom_extendable"]
        & (n.generators["p_nom"] > 0)
        & (n.generators["build_year"] < planning_horizon)
    )
    retirable_gens = n.generators.index[retirable_mask]
    if not retirable_gens.empty:
        total_mw = n.generators.loc[retirable_gens, "p_nom"].sum()
        carriers_found = n.generators.loc[retirable_gens, "carrier"].unique().tolist()
        logger.info(
            f"Zero-emission retirement: force-retiring {len(retirable_gens)} retirable emitting "
            f"{carriers_found} generator(s) ({total_mw:.1f} MW total) for planning horizon "
            f"{planning_horizon} (CO2 limit = 0)",
        )
        _zero_gens(retirable_gens)


def _process_reeds_data(filepath, carriers, value_col):
    """Read a ReEDS RPS or CES file in long format (one row per year and state).

    ``rps_fraction.csv`` has columns ``t,st,rps_all,rps_solar,rps_wind`` and
    ``ces_fraction.csv`` has ``*t,st,Value``. Only the overall fraction is used;
    the solar and wind carve-outs are ignored, as in the ReEDS default
    (``GSw_StateRPS_Carveouts = 0``).
    """
    reeds = pd.read_csv(filepath)
    # ReEDS marks the first index column of a GAMS table with a leading '*'
    reeds.columns = reeds.columns.str.lstrip("*")

    fraction_cols = [col for col in ("rps_all", "Value") if col in reeds.columns]
    if not {"t", "st"} <= set(reeds.columns) or len(fraction_cols) != 1:
        raise ValueError(
            f"{filepath}: expected a long-format ReEDS table with columns 't', 'st' and one of "
            f"'rps_all' or 'Value', found {list(reeds.columns)}",
        )

    reeds = reeds.rename(
        columns={"st": "region", "t": "planning_horizon", fraction_cols[0]: value_col},
    )
    reeds["planning_horizon"] = reeds["planning_horizon"].astype(int)
    reeds["carrier"] = [", ".join(carriers)] * len(reeds)

    # Ensure the final dataframe has consistent columns
    reeds = reeds[["region", "planning_horizon", "carrier", value_col]]
    reeds = reeds[reeds[value_col] > 0.0]  # Remove any rows with zero or negative percentages

    return reeds


def _collapse_portfolio_standards(n: pypsa.Network, planning_horizons: list[int], *args):
    """Collapse portfolio standards into a single row per region, planning horizon, and carrier.

    ``policy`` names the standard a row belongs to (``rps``, ``ces``); rows without
    one (the ``portfolio_standards`` file) count as ``rps``.
    """
    expected_columns = ["region", "planning_horizon", "carrier", "pct"]
    dfs = [df[expected_columns].assign(policy=df["policy"] if "policy" in df else None) for df in args]
    # a fresh index: the inputs' rows share labels, and add_RPS_constraints writes rows back by label
    portfolio_standards = pd.concat(dfs, ignore_index=True)
    portfolio_standards["policy"] = portfolio_standards["policy"].fillna("rps").astype(str)

    portfolio_standards = portfolio_standards[
        (portfolio_standards.pct > 0.0)
        & (
            portfolio_standards.planning_horizon.isin(
                planning_horizons,
            )
        )
        & (portfolio_standards.region.isin(n.buses.reeds_state.unique()))
    ]

    mapper = n.buses.groupby("reeds_state")["rec_trading_zone"].first().to_dict()
    portfolio_standards["rec_trading_zone"] = portfolio_standards.region.map(mapper).fillna(portfolio_standards.region)

    return portfolio_standards


def add_RPS_constraints(n, config, snakemake=None):
    """
    Add Renewable Portfolio Standards (RPS) constraints to the network.

    This function enforces constraints on the percentage of electricity generation
    from renewable energy sources for specific regions and planning horizons.
    It reads the necessary data from configuration files and the network.

    The differenct between electrical and sector implementation is:
    - Electrical applies RPS against exogenously defined demand
    - Sector applies RPS against endogenously solved power sector generation

    Parameters
    ----------
    n : pypsa.Network
        The PyPSA network object.
    config : dict
        A dictionary containing configuration settings and file paths.
    snakemake: object, optional
        Snakemake object containing inputs and parameters

    Returns
    -------
    None
    """
    # Get model horizon
    model_horizon = get_model_horizon(n.model)

    # Read portfolio standards data
    portfolio_standards = pd.read_csv(config["electricity"]["portfolio_standards"])

    # Process RPS and CES REEDS data
    rps_reeds = _process_reeds_data(
        snakemake.input.rps_reeds,
        RPS_CARRIERS,
        value_col="pct",
    ).assign(policy="rps")
    ces_reeds = _process_reeds_data(
        snakemake.input.ces_reeds,
        CES_CARRIERS,
        value_col="pct",
    ).assign(policy="ces")

    # Concatenate all portfolio standards
    portfolio_standards = _collapse_portfolio_standards(
        n,
        list(n.investment_periods),
        portfolio_standards,
        rps_reeds,
        ces_reeds,
    )

    for _, constraint_row in portfolio_standards.iterrows():
        region_list = [region.strip() for region in constraint_row.region.split(",")]
        region_buses = get_region_buses(n, region_list)
        if region_buses.empty:
            continue

        region_demand = (
            n.loads_t.p_set.loc[constraint_row.planning_horizon]
            .loc[:, n.loads.bus.isin(region_buses.index)]
            .sum(axis=1)
            .mul(n.snapshot_weightings.generators.loc[constraint_row.planning_horizon])
            .sum()
        )
        region_rps_rhs = int(constraint_row.pct * region_demand)
        portfolio_standards.loc[constraint_row.name, "rps_rhs"] = region_rps_rhs

    # Iterate through constraints and add RPS constraints to the model; a REC trading
    # zone can hold several standards in one year (e.g. an RPS and a CES)
    for (rec_trading_zone, planning_horizon, policy, policy_carriers), zone_constraints in portfolio_standards.groupby(
        ["rec_trading_zone", "planning_horizon", "policy", "carrier"],
    ):
        if planning_horizon not in model_horizon:
            continue
        region_buses = get_region_buses(n, zone_constraints.region.unique())
        carriers = [carrier.strip() for carrier in policy_carriers.split(",")]

        # Filter region generators
        region_gens = n.generators[n.generators.bus.isin(region_buses.index)]
        region_gens_eligible = region_gens[region_gens.carrier.isin(carriers)]

        if region_gens_eligible.empty:
            logger.warning(
                f"RPS constraint '{rec_trading_zone}' for {planning_horizon} skipped: "
                f"no generators with carriers {carriers} in the zone.",
            )
            continue

        # Eligible generation
        p_eligible = n.model["Generator-p"].sel(
            period=planning_horizon,
            name=region_gens_eligible.index,
        )
        renewable_gen = zone_constraints.rps_rhs.sum()
        weights = n.snapshot_weightings.generators.loc[planning_horizon]
        lhs = (p_eligible * weights).sum() - renewable_gen
        rhs = 0

        name = f"GlobalConstraint-{rec_trading_zone}_{planning_horizon}_{policy}_limit"
        if name in n.model.constraints:  # another carrier set of the same standard, e.g. a custom RPS
            name = f"{name}_{sum(c.startswith(name) for c in n.model.constraints)}"
        n.model.add_constraints(lhs >= rhs, name=name)

        logger.info(
            f"Added {policy} constraint '{rec_trading_zone}' for {planning_horizon} "
            f"requiring {renewable_gen / 1e6:.1f} TWh of {policy_carriers} generation ",
        )


def _get_state_generation(n, planning_horizon, state, carriers):
    """Generation of supply side technologies excluding trade."""
    state_buses = n.buses[(n.buses.reeds_state == state) & (n.buses.carrier == "AC")]
    state_gens = n.generators[n.generators.bus.isin(state_buses.index) & n.generators.carrier.isin(carriers)]
    state_links = n.links[n.links.bus1.isin(state_buses.index) & n.links.carrier.isin(carriers)]
    weights = n.snapshot_weightings.generators.loc[planning_horizon]

    gens_demand = (
        n.model["Generator-p"]
        .sel(
            period=planning_horizon,
            name=state_gens.index,
        )
        .mul(weights)
        .sum()
    )
    links_demand = (
        n.model["Link-p"]
        .sel(period=planning_horizon, name=state_links.index)
        .mul(state_links.efficiency)
        .mul(weights)
        .sum()
    )

    return gens_demand + links_demand


def add_RPS_constraints_sector(n, config, snakemake=None):
    """Add RPS constraints to the network for sector studies.

    This function enforces constraints on the percentage of electricity generation
    from renewable energy sources for specific regions and planning horizons.
    It reads the necessary data from configuration files and the network.

    The differenct between electrical and sector implementation is:
    - Electrical applies RPS against exogenously defined demand
    - Sector applies RPS against endogenously solved power sector generation as final
    demand is not exogenously availabele.
    """
    # Get model horizon
    model_horizon = get_model_horizon(n.model)

    # Read portfolio standards data
    portfolio_standards = pd.read_csv(config["electricity"]["portfolio_standards"])

    # Process RPS and CES REEDS data
    rps_reeds = _process_reeds_data(
        snakemake.input.rps_reeds,
        RPS_CARRIERS,
        value_col="pct",
    ).assign(policy="rps")
    ces_reeds = _process_reeds_data(
        snakemake.input.ces_reeds,
        CES_CARRIERS,
        value_col="pct",
    ).assign(policy="ces")

    # Concatenate all portfolio standards
    portfolio_standards = _collapse_portfolio_standards(
        n,
        list(n.investment_periods),
        portfolio_standards,
        rps_reeds,
        ces_reeds,
    )

    # get all genertion carriers
    all_carriers = list(
        set(config["electricity"].get("conventional_carriers", []))
        | set(config["electricity"].get("renewable_carriers", []))
        | set(config["electricity"].get("extendable_carriers", {}).get("Generator", [])),
    )
    # Iterate through constraints and add RPS constraints to the model
    for rec_trading_zone in portfolio_standards.rec_trading_zone.unique():
        rtz = portfolio_standards[portfolio_standards.rec_trading_zone == rec_trading_zone]

        for planning_horizon in rtz.planning_horizon.unique():
            # only add constraints for planning horizons in the model horizon
            if planning_horizon not in model_horizon:
                continue

            rtz_planning_horizon = rtz[rtz.planning_horizon == planning_horizon]

            for policy_carriers in rtz_planning_horizon.carrier.unique():
                carriers = [x.strip() for x in policy_carriers.split(",")]

                policy = rtz_planning_horizon[rtz_planning_horizon.carrier == policy_carriers]

                # total supply side demand in the rec zone scaled by state level rps
                demands = []  # linopy sums
                for state, rps in zip(policy.region, policy.pct):
                    demand = _get_state_generation(n, planning_horizon, state, all_carriers)
                    demands.append(demand * rps)
                rps_required_generation = sum(demands)

                # rps eligible generation in the rec zone
                generations = []  # linopy sums
                for state in policy.region.unique():
                    generations.append(_get_state_generation(n, planning_horizon, state, carriers))
                rps_actual_generation = sum(generations)

                lhs = rps_actual_generation - rps_required_generation
                rhs = 0

                # add constraint
                carrier_name = "-".join(carriers)
                n.model.add_constraints(
                    lhs >= rhs,
                    name=f"GlobalConstraint-{rec_trading_zone}_{planning_horizon}_{carrier_name}_limit",
                )
                logger.info(
                    f"Added {rec_trading_zone} for {planning_horizon} for carriers {carrier_name}.",
                )


def add_regional_co2limit(n, config):
    """Adding regional regional CO2 Limits Specified in the config.yaml."""
    model_horizon = get_model_horizon(n.model)
    regional_co2_lims = pd.read_csv(
        config["electricity"]["regional_Co2_limits"],
        index_col=[0],
    )

    regional_co2_lims = regional_co2_lims[regional_co2_lims.planning_horizon.isin(n.investment_periods)]
    weightings = n.snapshot_weightings.loc[n.snapshots]

    for idx, emmission_lim in regional_co2_lims.iterrows():
        region_list = [region.strip() for region in emmission_lim.regions.split(",")]
        region_buses = get_region_buses(n, region_list)

        emissions = n.carriers.co2_emissions.fillna(0)[lambda ds: ds != 0]
        region_gens = n.generators[n.generators.bus.isin(region_buses.index)]
        region_gens_em = region_gens.query("carrier in @emissions.index")

        if region_buses.empty or region_gens_em.empty:
            continue

        region_co2lim = emmission_lim.limit
        planning_horizon = emmission_lim.planning_horizon
        if planning_horizon not in model_horizon:
            continue

        efficiency = n.get_switchable_as_dense(
            "Generator",
            "efficiency",
            inds=region_gens_em.index,
        )  # mw_elect/mw_th
        em_pu = region_gens_em.carrier.map(emissions) / efficiency  # tonnes_co2/mw_electrical
        em_pu = em_pu.multiply(weightings.generators, axis=0).loc[planning_horizon].fillna(0)

        # Emitting Gens
        p_em = n.model["Generator-p"].loc[:, region_gens_em.index].sel(period=planning_horizon)

        # CO2 Atmospheric Emissions
        if any(n.carriers.index.isin(["co2"])):
            co2_atm = n.stores.loc[["atmosphere" in name for name in n.stores.index]]
            end_co2_atm_storage = (
                n.model["Store-e"].loc[:, co2_atm.index].sel(snapshot=get_last_snapshot(n, planning_horizon))
            ).sum()
        else:
            end_co2_atm_storage = 0

        lhs = (p_em * em_pu).sum() + end_co2_atm_storage
        rhs = region_co2lim

        n.model.add_constraints(
            lhs <= rhs,
            name=f"GlobalConstraint-{emmission_lim.name}_{planning_horizon}co2_limit",
        )

        logger.info(
            f"Adding regional Co2 Limit for {emmission_lim.name} in {planning_horizon} with limit {rhs}",
        )
