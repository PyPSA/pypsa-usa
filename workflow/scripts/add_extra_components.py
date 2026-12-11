"""Adds extra extendable components to the clustered and simplified network."""

import functools
import logging

import geopandas as gpd
import numpy as np
import pandas as pd
import pypsa
from _helpers import (
    calculate_annuity,
    ccs_capture_rate,
    ccs_co2_emissions,
    configure_logging,
    load_costs,
    log_network_schema,
)
from add_electricity import add_missing_carriers
from clustering_resolution import carrier_class, check_network_resolution, resolve_resolution
from constants import (
    BECCS_CO2_REMOVAL,
    GENERATOR_CAPEX_STRATEGIES,
    HOURS_PER_YEAR,
    REGIONAL_MULTIPLIER_COL,
    RENEWABLE_INTERCONNECTION_COL,
    RENEWABLE_INTERCONNECTION_SHARE_COL,
    RETROFITS,
)
from external_regions import (
    add_external_regions,
    convert_flowgates_to_state,
    format_flowgates_for_imports_exports,
    load_remote_unit_bundle,
    resolve_trade_costs,
)
from regional_cost import (
    build_bus_multipliers,
    regional_capital_cost,
    renewable_interconnection_capital_cost,
)
from resource_region import (
    LEVEL_CLUSTER,
    LEVEL_EXTERNAL,
    cluster_level_columns,
    fill_region_columns,
    region_columns_of,
)
from shapely.geometry import Point
from tax_credits import check_tax_credit_years
from unit_commitment_defaults import UC_BOUNDS

idx = pd.IndexSlice

logger = logging.getLogger(__name__)

# MMBtu per MWh (thermal): a cost-table fuel cost in $/MWh_th divided by this is $/MMBtu.
MMBTU_PER_MWH = 3.412


def _cost(costs: pd.DataFrame, carrier: str, field: str, default: float = np.nan) -> float:
    """Look up a cost-table field as a float, tolerating carriers or fields the table does not cover."""
    try:
        return float(costs.at[carrier, field])
    except (KeyError, TypeError, ValueError):
        return default


# carriers of the plants paying the fuel costs of the cost data: the AEO fuel costs
# of gas, coal and oil plants, the ATB fuel costs of nuclear and biomass plants
POWER_FUEL_CARRIERS = [
    "OCGT",
    "CCGT",
    "CCGT-90CCS",
    "CCGT-95CCS",
    "CCGT-97CCS",
    "coal",
    "coal-95CCS",
    "coal-99CCS",
    "oil",
    "nuclear",
    "SMR",
    "biomass",
    "biomass-95CCS",
]


def add_co2_emissions(n, costs, carriers):
    """Add CO2 emissions to the network's carriers attribute."""
    suptechs = n.carriers.loc[carriers].index.str.split("-").str[0]
    missing_carriers = set(suptechs) - set(costs.index)
    if missing_carriers:
        logger.warning(
            f"CO2 emissions for carriers {missing_carriers} not defined in cost data.",
        )
        suptechs = suptechs.difference(missing_carriers)
    n.carriers.loc[suptechs, "co2_emissions"] = costs.co2_emissions[suptechs].values

    n.carriers = n.carriers.fillna(
        {"co2_emissions": 0},
    )  # TODO: FIX THIS ISSUE IN BUILD_COST_DATA- missing co2_emissions for some VRE carriers

    if any("CCS" in carrier for carrier in carriers):
        ccs_carriers = [carrier for carrier in carriers if "CCS" in carrier]
        for ccs_carrier in ccs_carriers:
            if ccs_carrier.startswith("biomass"):  # biomass has no base emissions: the removal of the cost data
                n.carriers.loc[ccs_carrier, "co2_emissions"] = costs.at[ccs_carrier, "co2_emissions"]
                continue
            base_carrier = ccs_carrier.split("-")[0]
            base_emissions = n.carriers.loc[base_carrier, "co2_emissions"]
            n.carriers.loc[ccs_carrier, "co2_emissions"] = ccs_co2_emissions(ccs_carrier, base_emissions)


def add_nice_carrier_names(n, config):
    carrier_i = n.carriers.index
    nice_names = (
        pd.Series(config["plotting"]["nice_names"]).reindex(carrier_i).fillna(carrier_i.to_series().str.title())
    )
    n.carriers["nice_name"] = nice_names
    colors = pd.Series(config["plotting"]["tech_colors"]).reindex(carrier_i)
    if colors.isna().any():
        missing_i = list(colors.index[colors.isna()])
        logger.warning(f"tech_colors for carriers {missing_i} not defined in config.")
    n.carriers["color"] = colors


def regional_capital_costs(
    costs: pd.DataFrame,
    carriers: pd.Series,
    buses: pd.Series,
    bus_multipliers,
    own_multipliers: pd.Series | None = None,
) -> pd.Series:
    """Per-component ``capital_cost`` with the ReEDS regional overnight multiplier.

    ``carriers`` and ``buses`` share one index (the components). Carriers the
    multiplier table does not map keep the uniform ``annualized_capex_fom``.

    ``own_multipliers`` is the :data:`REGIONAL_MULTIPLIER_COL` column of the
    components, where they have one. ``add_electricity`` sets it and clustering
    averages it over the merged generators, so it is the multiplier their
    ``capital_cost`` holds; where set it is used in place of the county of the bus.
    """
    capex = carriers.map(costs["annualized_capex_fom"]).astype(float)
    if bus_multipliers is None:
        return capex
    for carrier in set(carriers.unique()) & set(bus_multipliers.columns) & set(costs.index):
        members = carriers.index[carriers == carrier]
        capex.loc[members] = regional_capital_cost(
            costs,
            carrier,
            buses.loc[members],
            bus_multipliers,
            own_multiplier=None if own_multipliers is None else own_multipliers.loc[members],
        )
    return capex


def copy_capex_columns(n: pypsa.Network, source: pd.DataFrame, targets: pd.Index) -> None:
    """Carry the columns regional capital costs are rebuilt from over to new units.

    ``n.add`` does not take them, and the units added for the expansion of a
    generator price every later vintage from them.
    """
    for column in GENERATOR_CAPEX_STRATEGIES:
        if column in source.columns:
            n.generators.loc[targets, column] = source[column].to_numpy()


def apply_renewable_interconnection_costs(capex: pd.Series, costs: pd.DataFrame, gens: pd.DataFrame) -> pd.Series:
    """Reprice wind/solar that carry a ReEDS interconnection cost with this year's costs.

    ``add_electricity`` stores each generator's interconnection cost (overnight
    USD/MW) in :data:`RENEWABLE_INTERCONNECTION_COL`. Each vintage swaps it for the
    ATB grid connection of its own investment year, at that year's capital charge rate.
    Generators without the column keep ``capex``.

    A generator that clustering merged from members with and without a ReEDS site
    swaps only the share :data:`RENEWABLE_INTERCONNECTION_SHARE_COL` gives; the
    rest of its capacity keeps the ATB grid connection.
    """
    if RENEWABLE_INTERCONNECTION_COL not in gens.columns:
        return capex
    interconnection = pd.to_numeric(gens[RENEWABLE_INTERCONNECTION_COL], errors="coerce")
    share = (
        pd.to_numeric(gens[RENEWABLE_INTERCONNECTION_SHARE_COL], errors="coerce")
        if RENEWABLE_INTERCONNECTION_SHARE_COL in gens.columns
        else pd.Series(np.nan, index=gens.index)
    )
    capex = capex.copy()
    for carrier in set(gens.carrier[interconnection > 0]) & set(costs.index):
        members = gens.index[(gens.carrier == carrier) & (interconnection > 0)]
        capex.loc[members] = renewable_interconnection_capital_cost(
            costs,
            carrier,
            interconnection.loc[members],
            share=share.loc[members],
        )
    return capex


def finite_regional_capital_cost(costs: pd.DataFrame, carrier: str, buses_i, bus_multipliers, investment_year):
    """:func:`regional_cost.regional_capital_cost` of a candidate at ``buses_i``; raises on a non-finite value.

    A scalar (no multiplier for the carrier) or one value per bus.
    """
    capex = regional_capital_cost(costs, carrier, buses_i, bus_multipliers)
    if not np.isfinite(np.asarray(capex, dtype=float)).all():
        raise ValueError(
            f"Candidate carrier {carrier!r} has a non-finite capital cost in the {investment_year} cost table "
            "(annualized_capex_fom, or capex_overnight_per_kw with costs.regional_multipliers)",
        )
    return capex


def attach_storageunits(n, costs, elec_opts, investment_year, bus_multipliers=None):
    carriers = elec_opts["extendable_carriers"]["StorageUnit"]
    carriers = [k for k in carriers if "battery_storage" in k]

    buses_i = n.buses.index

    add_missing_carriers(n, carriers)
    add_co2_emissions(n, costs, carriers)
    for carrier in carriers:
        max_hours = int(carrier.split("hr_")[0])
        roundtrip_correction = 0.5 if "battery" in carrier else 1

        n.add(
            "StorageUnit",
            buses_i,
            suffix=f" {carrier}_{investment_year}",
            bus=buses_i,
            carrier=carrier,
            p_nom_extendable=True,
            # ReEDS regional overnight multiplier of each bus (#918), the uniform value when disabled
            capital_cost=finite_regional_capital_cost(costs, carrier, buses_i, bus_multipliers, investment_year),
            marginal_cost=0,  # costs.at[carrier, "marginal_cost"], # TODO: FIX THIS ISSUE IN BUILD_COST_DATA
            efficiency_store=costs.at[carrier, "efficiency"] ** roundtrip_correction,
            efficiency_dispatch=costs.at[carrier, "efficiency"] ** roundtrip_correction,
            max_hours=max_hours / (costs.at[carrier, "efficiency"] ** roundtrip_correction),
            cyclic_state_of_charge=True,
            cyclic_state_of_charge_per_period=True,  # pypsa v1 flipped this default to False
            build_year=investment_year,
            lifetime=costs.at[carrier, "lifetime"],
            **cluster_level_columns("StorageUnit"),
        )


def attach_phs_storageunits(n: pypsa.Network, elec_opts, costs: pd.DataFrame):
    carriers = elec_opts["extendable_carriers"]["StorageUnit"]
    carriers = [k for k in carriers if "PHS" in k]

    for carrier in carriers:
        max_hours = int(carrier.split("hr_")[0])

        psh_resources = (
            gpd.read_file(snakemake.input[f"phs_shp_{max_hours}"])
            .to_crs(4326)
            .rename(
                columns={
                    "System Installed Capacity (Megawatts)": "potential_mw",
                    "System Energy Storage Capacity (Gigawatt hours)": "potential_gwh",
                    "System Cost (2020 US Dollars per Installed Kilowatt)": "cost_kw",
                    "Longitude": "longitude",
                    "Latitude": "latitude",
                },
            )
        )[
            [
                "longitude",
                "latitude",
                "potential_gwh",
                "potential_mw",
                "cost_kw",
                "geometry",
            ]
        ]

        # Round CAPEX to $500 interval
        psh_resources["cost_kw_round"] = (psh_resources["cost_kw"] / 500).round() * 500

        # Join SC to PyPSA cluster
        region_onshore = gpd.read_file(snakemake.input.regions_onshore)
        region_onshore_psh = gpd.sjoin(
            region_onshore,
            psh_resources,
            how="inner",
        ).reset_index(drop=True)

        if region_onshore_psh.empty:
            continue

        region_onshore_psh_grp = (
            region_onshore_psh.groupby(["name", "cost_kw_round"])["potential_mw"].agg("sum").reset_index()
        )

        region_onshore_psh_grp["class"] = region_onshore_psh_grp.groupby(["name"]).cumcount() + 1
        region_onshore_psh_grp["class"] = "c" + region_onshore_psh_grp["class"].astype(
            str,
        )
        region_onshore_psh_grp["tech"] = carrier
        region_onshore_psh_grp["carrier"] = region_onshore_psh_grp[["tech", "class"]].agg("_".join, axis=1)
        region_onshore_psh_grp["Generator"] = region_onshore_psh_grp["name"] + " " + region_onshore_psh_grp["carrier"]
        region_onshore_psh_grp = region_onshore_psh_grp.set_index("Generator")

        # Updated annualize capital cost based on real location
        psh_lifetime = 100  # years
        psh_discount_rate = 0.055  # per unit
        psh_fom = 0.885  # %/year
        psh_vom = 0.54  # $/MWh_e

        region_onshore_psh_grp["capital_cost"] = (
            (calculate_annuity(psh_lifetime, psh_discount_rate) + psh_fom / 100)
            * region_onshore_psh_grp["cost_kw_round"]
            * 1e3
            * n.snapshot_weightings.objective.sum()
            / HOURS_PER_YEAR
        )

        region_onshore_psh_grp["marginal_cost"] = psh_vom

        # Set RT efficiency = 0.8
        efficiency_store = 0.894427191  # 0.894427191^2 = 0.8
        efficiency_dispatch = 0.894427191  # 0.894427191^2 = 0.8

        costs.at["PHS", "efficiency"] = efficiency_store
        costs.at["PHS", "co2_emissions"] = 0
        add_missing_carriers(n, ["PHS"])
        add_co2_emissions(n, costs, ["PHS"])
        n.add(
            "StorageUnit",
            region_onshore_psh_grp.index,
            bus=region_onshore_psh_grp.name,
            carrier="PHS",  # region_onshore_psh_grp.tech,
            p_nom_max=region_onshore_psh_grp.potential_mw,
            p_nom_extendable=True,
            capital_cost=region_onshore_psh_grp.capital_cost,
            marginal_cost=region_onshore_psh_grp.marginal_cost,
            efficiency_store=efficiency_store,
            efficiency_dispatch=efficiency_dispatch,
            max_hours=max_hours / efficiency_dispatch,
            cyclic_state_of_charge=True,
            cyclic_state_of_charge_per_period=True,  # pypsa v1 flipped this default to False
            **cluster_level_columns("StorageUnit"),
        )


def copy_timeseries_for_suffix(
    n: pypsa.Network,
    source_index: pd.Index,
    suffix: str | int,
    attrs: tuple[str, ...] = ("marginal_cost", "p_max_pu"),
) -> None:
    """
    Copy time dependent generator attributes onto suffixed duplicates.

    Only generators that actually carry a time series for ``attr`` are copied,
    since not all generators are time dependent.
    """
    for attr in attrs:
        source = n.generators_t[attr]
        columns = [x for x in source_index if x in source.columns]
        renamed = source[columns].rename(
            columns={x: f"{x} {suffix}" for x in columns},
        )
        n.generators_t[attr] = source.join(renamed)


def apply_new_build_parameters(
    n: pypsa.Network,
    fleet: pd.DataFrame,
    new_index: pd.Index,
    costs: pd.DataFrame,
) -> None:
    """
    Gives new units copied from an existing fleet the ATB efficiency and VOM.

    ``new_index[i]`` is the unit copied from ``fleet.iloc[i]``. A new unit keeps
    the fleet's fuel price per MWh_th, burnt at the ATB efficiency, so static
    and time varying (dynamic fuel price) marginal costs are converted alike.
    Units holding existing capacity, and carriers without an ATB heat rate
    (renewables), keep the fleet's values.
    """
    new = pd.DataFrame(
        {
            "fleet_eff": fleet.efficiency.to_numpy(),
            "fleet_vom": fleet.get("vom_cost", pd.Series(np.nan, index=fleet.index)).fillna(0).to_numpy(),
            "atb_eff": fleet.carrier.map(costs.efficiency).to_numpy(),
            # a cost table without the ATB columns leaves every unit on the fleet's values
            "atb_vom": fleet.carrier.map(costs.get("opex_variable_per_mwh", pd.Series(dtype=float))).to_numpy(),
            "atb_heat_rate": fleet.carrier.map(costs.get("heat_rate_mmbtu_per_mwh", pd.Series(dtype=float))).to_numpy(),
        },
        index=new_index,
    )
    new = new[(new.atb_heat_rate > 0) & (new.atb_eff > 0) & (n.generators.loc[new_index, "p_nom"] == 0)]
    if new.empty:
        return

    # $/MWh_el of the fleet -> $/MWh_el of the new unit
    mc = n.generators.loc[new.index, "marginal_cost"]
    n.generators.loc[new.index, "marginal_cost"] = (mc - new.fleet_vom) * new.fleet_eff / new.atb_eff + new.atb_vom
    n.generators.loc[new.index, "efficiency"] = new.atb_eff
    n.generators.loc[new.index, "vom_cost"] = new.atb_vom

    mc_t = n.generators_t.marginal_cost
    cols = mc_t.columns.intersection(new.index)
    if len(cols):
        p = new.loc[cols]
        mc_t[cols] = mc_t[cols].sub(p.fleet_vom).mul(p.fleet_eff).div(p.atb_eff).add(p.atb_vom)


def split_retirement_gens(
    n: pypsa.Network,
    costs: pd.DataFrame,
    carriers: list[str] | None = None,
    economic: bool = True,
    add_candidates: bool = True,
):
    """
    Seperates extendable generators with existing capacity into an existing
    row and (optionally) a new-build twin, to support economic or technical
    retirement.


    Specifically this function does the following, for every extendable
    generator of ``carriers`` with ``p_nom > 0``:
    1. Renames it ``"<name> existing"``.
    2. Replaces its capital cost with the fixed O&M cost.
    3. Sets its ``p_nom_max`` to ``p_nom`` and its ``p_nom_min`` to zero.
    4. Keeps it extendable only if ``economic``.
    5. If ``add_candidates``, adds a 0 MW extendable twin under the original
       name for the first investment period (renewables: the twin carries the
       region's remaining potential and is vintaged later). Thermal carriers
       pass ``add_candidates=False``: their new build is the generic
       ``attach_thermal_candidates`` row per cluster bus, so an existing plant
       (e.g. nuclear, #632) never gets a second, plant-level way to expand.

    Arguments:
    n: pypsa.Network,
    costs: pd.DataFrame,
    carriers: List[str]
        Generator carriers to split; ``None`` means every carrier, an empty
        collection means none.
    economic: bool
        If True, enable economic retirement, else only allow lifetime
        retirement for the new generators
    add_candidates: bool
        Whether to add the new-build twin of each split row.
    """
    if carriers is not None and len(carriers) == 0:
        return
    carrier_mask = n.generators["carrier"].isin(list(carriers)) if carriers is not None else True
    retirement_mask = n.generators["p_nom_extendable"] & carrier_mask & (n.generators.p_nom > 0)
    retirement_gens = n.generators[retirement_mask]
    if retirement_gens.empty:
        return

    # Change capex to fixed OM cost for retiring generators
    n.generators["capital_cost"] = n.generators.apply(
        lambda row: (
            row["capital_cost"]
            if row.name not in (retirement_gens.index)
            else costs.at[row["carrier"], "opex_fixed_per_kw"] * 1e3
        ),
        axis=1,
    )

    # Rename retiring generators to include "existing" suffix
    n.generators.index = n.generators.apply(
        lambda row: row.name if row.name not in (retirement_gens.index) else row.name + " existing",
        axis=1,
    )

    n.generators["p_nom_max"] = np.where(
        retirement_mask,
        n.generators["p_nom"],
        n.generators["p_nom_max"],
    )

    n.generators["p_nom_min"] = np.where(
        retirement_mask,
        0,
        n.generators["p_nom_min"],
    )

    n.generators.loc[
        retirement_mask.values,
        "p_nom_extendable",
    ] = economic  # if economic retirement is true enable extendable

    if add_candidates:
        # time dependent factors added after as not all generators are time dependent
        copy_timeseries_for_suffix(n, retirement_gens.index, "existing")
    else:
        # No twin takes over the original name, so every time series of the
        # split rows moves to the renamed row instead of being copied.
        rename = {name: f"{name} existing" for name in retirement_gens.index}
        for attr in list(n.generators_t.keys()):
            frame = n.generators_t[attr]
            if frame.columns.isin(retirement_gens.index).any():
                n.generators_t[attr] = frame.rename(columns=rename)
        return

    # Adding Expanding generators for the first investment period
    # There are generators that exist today and could expand
    # in the first time horizon
    n.add(
        "Generator",
        retirement_gens.index,
        carrier=retirement_gens.carrier,
        bus=retirement_gens.bus,
        p_nom_min=0,
        p_nom=0,
        p_nom_max=retirement_gens.p_nom_max,
        p_nom_extendable=True,
        ramp_limit_up=retirement_gens.ramp_limit_up,
        ramp_limit_down=retirement_gens.ramp_limit_down,
        efficiency=retirement_gens.efficiency,
        marginal_cost=retirement_gens.marginal_cost,
        capital_cost=retirement_gens.capital_cost,
        build_year=n.investment_periods[0],
        lifetime=retirement_gens.carrier.map(costs.lifetime).fillna(np.inf),
        p_min_pu=retirement_gens.p_min_pu,
        p_max_pu=retirement_gens.p_max_pu,
        land_region=retirement_gens.land_region,
        **region_columns_of(retirement_gens),
    )
    n.generators.loc[retirement_gens.index, "vom_cost"] = retirement_gens.get("vom_cost", np.nan)
    # the new units reprice their vintages with the ReEDS regional costs
    copy_capex_columns(n, retirement_gens, retirement_gens.index)

    apply_new_build_parameters(n, retirement_gens, retirement_gens.index, costs)


def attach_multihorizon_existing_generators(
    n: pypsa.Network,
    costs: dict,
    gens: pd.DataFrame,
    investment_year: int,
    bus_multipliers=None,
):
    """
    Adds multiple investment options for renewable generators that already
    exist in the network (renewable candidates only: thermal new build is
    ``attach_thermal_candidates``). Generators are added only to the nodes where
    they already exist because their resource potential and profile are
    spatially resolved.

    Specifically this function does the following:
    1. Adds new generators for the given investment year, according that year's costs.
        if this is the first investment period we use the existing generator's p_nom and p_nom_min
    2. Adds time dependent factors for the new generators


    Arguments:
    n: pypsa.Network,
    costs_dict: dict,
        Dict of costs for each investment period
    carriers: List[str]
        List of carriers to add multiple investment options for
    """
    if gens.empty or len(n.investment_periods) == 1:
        return

    capital_cost = apply_renewable_interconnection_costs(
        regional_capital_costs(costs, gens.carrier, gens.bus, bus_multipliers, gens.get(REGIONAL_MULTIPLIER_COL)),
        costs,
        gens,
    )
    n.add(
        "Generator",
        gens.index,
        suffix=f" {investment_year}",
        carrier=gens.carrier,
        bus=gens.bus,
        p_nom_min=0 if investment_year != n.investment_periods[0] else gens.p_nom_min,
        p_nom=0 if investment_year != n.investment_periods[0] else gens.p_nom,
        p_nom_max=gens.p_nom_max,
        p_nom_extendable=True,
        ramp_limit_up=gens.ramp_limit_up,
        ramp_limit_down=gens.ramp_limit_down,
        efficiency=gens.efficiency,
        marginal_cost=gens.marginal_cost,
        p_min_pu=gens.p_min_pu,
        p_max_pu=gens.p_max_pu,
        capital_cost=capital_cost.to_numpy(),
        build_year=investment_year,
        lifetime=gens.carrier.map(costs.lifetime),
        land_region=gens.land_region,
        **region_columns_of(gens),
    )
    vom = gens.get("vom_cost", pd.Series(np.nan, index=gens.index))
    n.generators.loc[gens.index + f" {investment_year}", "vom_cost"] = vom.to_numpy()
    copy_capex_columns(n, gens, gens.index + f" {investment_year}")

    # time dependent factors added after as not all generators are time dependent
    copy_timeseries_for_suffix(n, gens.index, investment_year)

    apply_new_build_parameters(n, gens, gens.index + f" {investment_year}", costs)


def attach_multihorizon_egs(
    n: pypsa.Network,
    costs: pd.DataFrame,
    costs_dict: dict,
    gens: pd.DataFrame,
    investment_year: int,
):
    """
    Adds multiple investment options for EGS.
    Arguments:
    n: pypsa.Network,
    costs: pd.DataFrame,
        dataframe with costs of investment year
    costs_dict: dict,
        Dict of costs for each investment period
    carriers: List[str]
        List of carriers to add multiple investment options for.
    """
    if gens.empty or len(n.investment_periods) == 1:
        return

    lifetime = 25  # Following EGS supply curves by Aljubran et al. (2024)
    base_year = n.investment_periods[0]
    learning_ratio = costs.loc["EGS", "capex_per_kw"] / costs_dict[base_year].loc["EGS", "capex_per_kw"]
    capital_cost = learning_ratio * gens["capital_cost"]
    n.add(
        "Generator",
        gens.index,
        suffix=f" {investment_year}",
        carrier=gens.carrier,
        bus=gens.bus,
        p_nom_min=0,
        p_nom=0,
        p_nom_max=gens.p_nom_max,
        p_nom_extendable=True,
        ramp_limit_up=gens.ramp_limit_up,
        ramp_limit_down=gens.ramp_limit_down,
        efficiency=gens.efficiency,
        marginal_cost=gens.marginal_cost,
        p_min_pu=gens.p_min_pu,
        p_max_pu=gens.p_max_pu,
        capital_cost=capital_cost,
        build_year=investment_year,
        lifetime=lifetime,
        **region_columns_of(gens),
    )

    # time dependent factors added after
    copy_timeseries_for_suffix(n, gens.index, investment_year)

    # shift over time to capture decline
    investment_year_idx = np.where(n.investment_periods == investment_year)[0][0]
    cars = list(
        n.generators_t["p_max_pu"].filter(like="EGS").filter(like=str(investment_year)).columns,
    )
    n.generators_t["p_max_pu"].loc[n.investment_periods[investment_year_idx:], cars] = (
        n.generators_t["p_max_pu"]
        .loc[
            n.investment_periods[: len(n.investment_periods) - investment_year_idx],
            cars,
        ]
        .values
    )


def fix_existing_generators(n: pypsa.Network, carriers) -> None:
    """Technical retirement of existing generators: make them non-extendable.

    Every extendable generator of ``carriers`` that is already in the network
    (i.e. before any candidate is attached) keeps its name, its ``p_nom``,
    ``build_year`` and unit ``lifetime``; it becomes non-extendable with
    ``p_nom_min = p_nom``, so it retires at the end of its lifetime only. Names
    stay unchanged on purpose: an ``existing`` suffix would make
    ``solve_network.freeze_prior_periods`` treat the unit as economically
    retirable in myopic runs.
    """
    if not len(carriers):
        return
    mask = n.generators["carrier"].isin(list(carriers)) & n.generators["p_nom_extendable"].astype(bool)
    if not mask.any():
        return
    n.generators.loc[mask, "p_nom_extendable"] = False
    n.generators.loc[mask, "p_nom_min"] = n.generators.loc[mask, "p_nom"]


def thermal_candidate_carriers(extendable_generators, renewable_carriers) -> list[str]:
    """Extendable Generator carriers of the ``thermal`` class, in config order, without duplicates."""
    seen: list[str] = []
    for carrier in extendable_generators or []:
        if carrier in seen:
            continue
        if carrier_class(carrier, "Generator", renewable_carriers or []) == "thermal":
            seen.append(carrier)
    return seen


def carriers_without_sites(extendable_generators, network_carriers, renewable_carriers) -> list[str]:
    """Extendable site-bound carriers (renewable, EGS, hydro) with no generator in the network; warns if any (#974).

    Such a carrier can only be built at the resource sites ``add_electricity``
    attaches with a profile. Without one in the footprint (e.g.
    ``offwind_floating`` in an inland run) no new capacity of it is added: only
    thermal carriers get a candidate at every bus
    (:func:`thermal_candidate_carriers`), never one with ``p_max_pu = 1``.
    """
    missing = sorted(
        carrier
        for carrier in set(extendable_generators or []) - set(network_carriers)
        if carrier_class(carrier, "Generator", renewable_carriers or []) != "thermal"
    )
    if missing:
        logger.warning(
            f"Extendable carriers {missing} have no resource sites in the network; no new capacity of them is added.",
        )
    return missing


CANDIDATE_UNIT_COLUMNS = ("carrier", "uc_carrier", "unit_size_mw", "source")


def load_candidate_units(path) -> pd.DataFrame:
    """Read ``repo_data/unit_commitment/candidate_units.csv`` (index ``carrier``) and validate it.

    Raises ``ValueError`` on missing columns, duplicate carriers, a
    ``uc_carrier`` that is not a key of ``UC_BOUNDS`` or a non-positive
    ``unit_size_mw``.
    """
    units = pd.read_csv(path, comment="#", skipinitialspace=True)
    missing = [c for c in CANDIDATE_UNIT_COLUMNS if c not in units.columns]
    if missing:
        raise ValueError(f"{path}: candidate unit table lacks column(s) {missing}")
    if units["carrier"].duplicated().any():
        raise ValueError(f"{path}: duplicate carrier(s) {sorted(units.carrier[units.carrier.duplicated()])}")
    unknown = sorted(set(units["uc_carrier"]) - set(UC_BOUNDS))
    if unknown:
        raise ValueError(f"{path}: uc_carrier(s) {unknown} are not keys of UC_BOUNDS {sorted(UC_BOUNDS)}")
    units["unit_size_mw"] = pd.to_numeric(units["unit_size_mw"], errors="coerce")
    bad = units["unit_size_mw"].isna() | (units["unit_size_mw"] <= 0)
    if bad.any():
        raise ValueError(f"{path}: non-positive or missing unit_size_mw for {units.carrier[bad].tolist()}")
    return units.set_index("carrier")


def candidate_operating_parameters(
    carrier: str,
    costs: pd.DataFrame,
    units: pd.DataFrame,
    unit_commitment: bool,
    p_max_pu: float,
) -> dict:
    """Operating parameters of one generic thermal candidate.

    UC data are the per-carrier defaults of ``UC_BOUNDS`` (through the
    ``uc_carrier`` alias of the unit table) and the reference unit size; the
    start-up cost is that of one reference unit. A non-committable candidate
    gets PyPSA's defaults and ``p_min_pu = 0`` (no must-run on capacity the
    model has not built). ``costs`` is accepted for symmetry with the cost
    attributes and is not read here.
    """
    if carrier not in units.index:
        raise ValueError(
            f"Thermal candidate carrier {carrier!r} has no row in the candidate unit table "
            f"(repo_data/unit_commitment/candidate_units.csv; carriers: {sorted(units.index)})",
        )
    uc_carrier = units.at[carrier, "uc_carrier"]
    size = float(units.at[carrier, "unit_size_mw"])
    bounds = UC_BOUNDS[uc_carrier]
    ramp = bounds["ramp"][2]
    params = {
        "p_max_pu": float(p_max_pu),
        "ramp_limit_up": ramp,
        "ramp_limit_down": ramp,
        "committable": bool(unit_commitment),
        "unit_size_mw": size,
    }
    if unit_commitment:
        # As for existing units in add_electricity: a committable unit starts with no
        # prior commitment. A non-committable one keeps PyPSA's default
        # up_time_before = 1, without which its ramp limit would pin its first
        # snapshot to zero output.
        params.update(
            up_time_before=0,
            min_up_time=bounds["up_h"][2],
            min_down_time=bounds["down_h"][2],
            start_up_cost=bounds["start_usd_mw"][2] * size,
            p_min_pu=min(bounds["p_min_pu"][1], float(p_max_pu)),
        )
    else:
        params.update(min_up_time=0, min_down_time=0, start_up_cost=0.0, p_min_pu=0.0)
    return params


def _fleet_mean_p_max_pu(n: pypsa.Network, carrier: str) -> float:
    """Capacity-weighted mean ``p_max_pu`` of the in-footprint existing units of ``carrier``, else 1.

    The time mean of each unit is weighted by its ``p_nom``, so the value does not
    depend on whether the existing units are kept per unit or merged (clustering
    averages ``p_max_pu`` with the same weights).
    """
    gens = n.generators
    level = gens["region_level"] if "region_level" in gens else pd.Series("", index=gens.index)
    existing = gens.index[(gens.carrier == carrier) & (gens.p_nom > 0) & (level != LEVEL_EXTERNAL)]
    if existing.empty:
        return 1.0
    p_max_pu = n.get_switchable_as_dense("Generator", "p_max_pu", inds=existing).mean()
    weights = gens.loc[existing, "p_nom"].astype(float)
    value = float((p_max_pu * weights).sum() / weights.sum())
    return value if np.isfinite(value) else 1.0


def implied_fuel_price(n: pypsa.Network, carrier: str, bus: str) -> pd.Series | None:
    """Capacity-weighted fuel price ($/MMBtu per snapshot) implied by the units of ``carrier``.

    ``(marginal_cost_t - vom_cost) / heat_rate`` of the same-carrier units with
    a time-varying marginal cost on ``bus``; if there are none on ``bus``, of
    those on every bus; ``None`` when no unit carries a usable series.
    """
    mc_t = n.generators_t.marginal_cost
    gens = n.generators
    if mc_t.empty or "vom_cost" not in gens or "heat_rate" not in gens:
        return None
    usable = (
        (gens.carrier == carrier)
        & (gens.p_nom > 0)
        & gens.index.isin(mc_t.columns)
        & gens.heat_rate.astype(float).gt(0)
        & gens.vom_cost.astype(float).notna()
    )
    units = gens[usable]
    if units.empty:
        return None
    local = units[units.bus == bus]
    units = local if not local.empty else units
    price = mc_t[units.index].sub(units.vom_cost.astype(float), axis=1).div(units.heat_rate.astype(float), axis=1)
    weights = units.p_nom.astype(float)
    return price.mul(weights, axis=1).sum(axis=1) / weights.sum()


def attach_thermal_candidates(
    n: pypsa.Network,
    costs: pd.DataFrame,
    carriers,
    investment_year: int,
    *,
    units: pd.DataFrame,
    unit_commitment: bool,
    min_years: dict | None = None,
    dynamic_fuel_price: bool = False,
    bus_multipliers: pd.DataFrame | None = None,
) -> pd.Index:
    """One generic new-build candidate per (cluster bus, thermal carrier) for ``investment_year``.

    Added at every in-footprint AC bus as ``f"{bus} {carrier}_{investment_year}"``,
    0 MW, extendable, with the period's cost-table capital cost (times the ReEDS
    regional overnight multiplier of the bus, ``bus_multipliers`` from
    ``regional_cost.build_bus_multipliers``; ``None`` keeps the uniform value),
    marginal cost, efficiency and technical lifetime, and the reporting columns
    ``vom_cost`` ($/MWh), ``heat_rate`` (MMBtu/MWh) and ``fuel_cost`` ($/MMBtu).
    ``p_max_pu`` is the capacity-weighted mean of the carrier's existing in-footprint
    units, else 1; the UC parameters come from :func:`candidate_operating_parameters`.
    Carriers whose ``min_years`` entry is later than ``investment_year`` are skipped.

    With ``dynamic_fuel_price`` the candidate's marginal cost becomes the series
    ``vom_cost + implied_fuel_price x heat_rate`` where existing units of the
    carrier imply a price.

    Raises ``ValueError`` when the cost table has no finite marginal cost for a
    carrier or the unit table has no row for it. Returns the added names.
    """
    added = pd.Index([], dtype=object)
    carriers = [c for c in carriers if not (min_years and min_years.get(c, 0) > investment_year)]
    if not carriers:
        return added

    for carrier in carriers:
        for field in ("marginal_cost", "annualized_capex_fom", "efficiency"):
            if not np.isfinite(_cost(costs, carrier, field)):
                raise ValueError(
                    f"Thermal candidate carrier {carrier!r} has no finite {field} in the {investment_year} cost "
                    "table; add it to the cost data or remove the carrier from electricity.extendable_carriers.Generator",
                )
        if carrier not in units.index:
            raise ValueError(
                f"Thermal candidate carrier {carrier!r} has no row in the candidate unit table "
                f"(repo_data/unit_commitment/candidate_units.csv; carriers: {sorted(units.index)})",
            )

    add_missing_carriers(n, carriers)
    add_co2_emissions(n, costs, carriers)
    bus_carrier = n.buses["carrier"] if "carrier" in n.buses else pd.Series("AC", index=n.buses.index)
    buses_i = n.buses.index[bus_carrier.eq("AC")]
    if buses_i.empty:
        return added

    for carrier in carriers:
        p_max_pu = _fleet_mean_p_max_pu(n, carrier)
        operating = candidate_operating_parameters(carrier, costs, units, unit_commitment, p_max_pu)
        heat_rate = _cost(costs, carrier, "heat_rate_mmbtu_per_mwh")
        vom_cost = _cost(costs, carrier, "opex_variable_per_mwh")
        names = buses_i + f" {carrier}_{investment_year}"
        n.add(
            "Generator",
            names,
            bus=buses_i,
            carrier=carrier,
            p_nom=0.0,
            p_nom_min=0.0,
            p_nom_extendable=True,
            # ReEDS regional overnight multiplier of each bus (#918), the uniform value when disabled
            capital_cost=finite_regional_capital_cost(costs, carrier, buses_i, bus_multipliers, investment_year),
            marginal_cost=_cost(costs, carrier, "marginal_cost"),
            efficiency=_cost(costs, carrier, "efficiency"),
            build_year=investment_year,
            # technical lifetime; cost_recovery_period_years only enters the annuity
            lifetime=costs.at[carrier, "lifetime"],
            vom_cost=vom_cost,
            heat_rate=heat_rate,
            fuel_cost=_cost(costs, carrier, "fuel_cost_real_per_mwhth") / MMBTU_PER_MWH,
            **operating,
            **cluster_level_columns("Generator"),
        )
        added = added.append(names)

        if dynamic_fuel_price and np.isfinite(heat_rate) and np.isfinite(vom_cost):
            series = {}
            for bus, name in zip(buses_i, names):
                price = implied_fuel_price(n, carrier, bus)
                if price is not None:
                    series[name] = vom_cost + price * heat_rate
            if series:
                n.generators_t["marginal_cost"] = pd.concat(
                    [n.generators_t["marginal_cost"], pd.DataFrame(series, index=n.snapshots)],
                    axis=1,
                )
    logger.info(
        f"Attached {len(added)} generic thermal candidates for {investment_year}: {carriers} "
        f"x {len(buses_i)} bus(es), committable={bool(unit_commitment)}",
    )
    return added


def _generic_thermal_rows(gens: pd.DataFrame, thermal_carriers) -> pd.Series:
    """Rows produced by candidate attachment (not EIA units): ``unit_size_mw`` set, or 0 MW extendable at cluster level.

    Retrofits of an existing plant (``retrofit_from`` set, :func:`attach_retrofits`)
    are plant-level options, not generic candidates, even where they share a
    bus, carrier and build year with one.
    """
    thermal = gens.carrier.isin(list(thermal_carriers))
    tagged = gens["unit_size_mw"].notna() if "unit_size_mw" in gens else pd.Series(False, index=gens.index)
    level = gens["region_level"] if "region_level" in gens else pd.Series("", index=gens.index)
    untagged = (
        gens.p_nom_extendable.astype(bool)
        & gens.p_nom.eq(0)
        & level.eq(LEVEL_CLUSTER)
        & ~gens.index.str.endswith(" existing")
    )
    if "retrofit_from" in gens:
        retrofit = gens["retrofit_from"].fillna("").astype(str).ne("")
    else:
        retrofit = pd.Series(False, index=gens.index)
    return thermal & (tagged | untagged) & ~retrofit


def check_generator_invariants(n: pypsa.Network, thermal_carriers) -> None:
    """Raise if the generator table violates the thermal new-build contract.

    (a) a thermal row named ``"<...> <investment period>"`` (the old per-plant
        twin / vintage pattern), or two generic thermal rows sharing
        (bus, carrier, build_year). Rows of EIA units are not inspected for
        duplicates, so a 0 MW unit in the data cannot trip it;
    (b) a non-committable generic thermal candidate with ``p_min_pu > 0``
        (an unconditional must-run on capacity the model has not built);
    (c) an in-footprint thermal row (``region_level != external``) with a
        non-finite static or time-varying ``marginal_cost``.
    """
    gens = n.generators
    thermal = gens.carrier.isin(list(thermal_carriers))
    problems: list[str] = []

    period_suffixes = tuple(f" {p}" for p in n.investment_periods)
    vintaged = gens.index[thermal & gens.index.str.endswith(period_suffixes)]
    if len(vintaged):
        problems.append(f"(a) thermal rows named '<unit> <period>' (per-plant twins/vintages): {list(vintaged[:20])}")

    generic = gens[_generic_thermal_rows(gens, thermal_carriers)]
    dup = generic.duplicated(subset=["bus", "carrier", "build_year"], keep=False)
    if dup.any():
        problems.append(
            f"(a) more than one generic thermal row per (bus, carrier, build_year): {list(generic.index[dup][:20])}",
        )

    if "committable" in generic:
        committable = generic["committable"].fillna(False).astype(bool)
    else:
        committable = pd.Series(False, index=generic.index)
    must_run = generic.index[~committable & generic.p_min_pu.astype(float).gt(0)]
    if len(must_run):
        problems.append(f"(b) non-committable thermal candidates with p_min_pu > 0: {list(must_run[:20])}")

    level = gens["region_level"] if "region_level" in gens else pd.Series("", index=gens.index)
    in_footprint = thermal & level.ne(LEVEL_EXTERNAL)
    static = gens.marginal_cost.astype(float)
    bad = set(gens.index[in_footprint & ~np.isfinite(static)])
    mc_t = n.generators_t.marginal_cost
    cols = [c for c in gens.index[in_footprint] if c in mc_t.columns]
    if cols:
        finite = np.isfinite(mc_t[cols].astype(float)).all()
        bad |= set(finite.index[~finite])
    if bad:
        problems.append(f"(c) in-footprint thermal rows with non-finite marginal_cost: {sorted(bad)[:20]}")

    if problems:
        raise ValueError("Generator invariants violated:\n  " + "\n  ".join(problems))


def attach_generator_and_storage_options(
    n: pypsa.Network,
    costs_dict: dict,
    elec_config: dict,
    *,
    retirement: str,
    units: pd.DataFrame,
    unit_commitment: bool,
    min_years: dict | None = None,
    dynamic_fuel_price: bool = False,
    bus_multipliers: pd.DataFrame | None = None,
) -> set[str]:
    """The generator section of ``main``: existing rows, then candidates per period.

    1. Existing thermal rows: economic retirement splits them into
       ``"<name> existing"`` without a twin; technical retirement freezes them.
       Either way an existing plant has no plant-level expansion: new thermal
       capacity (nuclear included, #632) is only the generic candidate per bus.
    2. Renewables split as before (twin per region, vintaged below).
    3. Renewable candidates = extendable, non-``existing`` renewable rows
       except EGS (vintaged by ``attach_multihorizon_egs``). An extendable
       renewable carrier without any row has no site in the footprint and gets
       nothing (:func:`carriers_without_sites` warns, #974).
    4. Per period: battery candidates, renewable vintages, EGS vintages and
       one generic thermal candidate per (bus, carrier). Battery, renewable
       and thermal candidates take the ReEDS regional capital costs of
       ``bus_multipliers`` (#918; ``None`` keeps the uniform costs).
    5. The un-vintaged renewable and EGS source rows are removed.

    Returns the thermal carriers (existing and candidate) for
    :func:`check_generator_invariants`.
    """
    first = n.investment_periods[0]
    renewables = list(elec_config.get("renewable_carriers") or [])
    extendable = list(elec_config["extendable_carriers"].get("Generator") or [])

    def cls(carrier):
        return carrier_class(carrier, "Generator", renewables)

    carriers_without_sites(extendable, n.generators.carrier.unique(), renewables)

    # (1) existing thermal
    thermal_existing = sorted({c for c in n.generators.carrier.unique() if cls(c) == "thermal"})
    if retirement == "economic":
        split_retirement_gens(n, costs_dict[first], thermal_existing, economic=True, add_candidates=False)
    else:
        fix_existing_generators(n, thermal_existing)

    # (2) renewables (hydro rows are non-extendable; dropping it changes nothing)
    split_retirement_gens(
        n,
        costs_dict[first],
        {c for c in renewables if cls(c) == "renewable"},
        economic=False,
        add_candidates=True,
    )

    # (3) renewable candidates to vintage
    gens = n.generators
    renewable_rows = gens.carrier.map(lambda c: cls(c) == "renewable").astype(bool)
    multi_horizon_gens = gens[
        gens["p_nom_extendable"]
        & gens["carrier"].isin(extendable)
        & ~gens.index.str.contains("existing")
        & renewable_rows
        & ~gens["carrier"].str.contains("EGS")
    ]
    egs_gens = gens[gens["p_nom_extendable"]]
    egs_gens = egs_gens.loc[egs_gens["carrier"].str.contains("EGS")]

    thermal_new = thermal_candidate_carriers(extendable, renewables)

    # (4) per period
    for investment_year in n.investment_periods:
        costs = costs_dict[investment_year]
        attach_storageunits(n, costs, elec_config, investment_year, bus_multipliers=bus_multipliers)
        attach_multihorizon_existing_generators(
            n,
            costs,
            multi_horizon_gens,
            investment_year,
            bus_multipliers=bus_multipliers,
        )
        attach_multihorizon_egs(n, costs, costs_dict, egs_gens, investment_year)
        attach_thermal_candidates(
            n,
            costs,
            thermal_new,
            investment_year,
            units=units,
            unit_commitment=unit_commitment,
            min_years=min_years,
            dynamic_fuel_price=dynamic_fuel_price,
            bus_multipliers=bus_multipliers,
        )

    # (5) removals
    if not multi_horizon_gens.empty and not len(n.investment_periods) == 1:
        # Remove duplicate generators from first investment period,
        # created by attach_multihorizon_existing_generators
        n.remove("Generator", multi_horizon_gens.index)

    if not egs_gens.empty and not len(n.investment_periods) == 1:
        # Remove original EGS generators now that vintaged copies exist for
        # each investment period. Without this, the originals (build_year=0)
        # are always active, accumulate capacity through prepare_brownfield,
        # and compound across periods.
        n.remove("Generator", egs_gens.index)

    return set(thermal_existing) | set(thermal_new)


def attach_retrofits(n: pypsa.Network, costs_dict: dict[int, pd.DataFrame], retrofit: dict) -> None:
    """
    Lets existing gas plants be retrofitted to hydrogen turbines or carbon capture.

    ``retrofit`` is ``electricity: retrofit``. ``constants.RETROFITS`` maps each
    technology there to the technology of the plants it is retrofitted from
    (e.g. CCHT from CCGT).

    For each enabled technology, every existing plant of its source technology
    gets, in each investment period the plant is still active in, an extendable
    retrofit generator at the plant's bus, with ``retrofit_from`` set to the plant.
    The retrofit:

    - has the plant's efficiency, times the ATB efficiency of the target over that
      of the source technology;
    - takes the ATB O&M of the target technology;
    - runs for the configured ``lifetime``, and annualizes its overnight cost
      (``retrofit_capex_per_kw``, see build_cost_data) over
      ``min(lifetime, ATB cost recovery period of the target technology)``;
    - burns the plant's fuel if it captures carbon, and hydrogen at the fuel
      cost of the cost data if it is a hydrogen turbine.

    The plant and its retrofits share the plant's fuel input
    (``opts.retrofit.add_retrofit_constraints``). So the plant becomes extendable
    down to zero at its fixed O&M. It may retire only with ``electricity:
    retirement: economic``; otherwise it keeps its fuel input, as the plant or
    retrofitted. Only existing plants are retrofitted.
    """
    enabled = {target: options for target, options in retrofit.items() if options.get("enable", False)}
    if not enabled:
        return
    # plants are still generators here in every model; add_sectors later converts
    # them and their retrofits to links, keeping retrofit_from and retrofit_factor
    plants = n.generators[
        n.generators.carrier.isin({RETROFITS[target] for target in enabled}) & (n.generators.p_nom > 0)
    ]
    if plants.empty:
        return

    fixed = plants.index[~plants.p_nom_extendable]
    fom = plants.loc[fixed, "carrier"].map(costs_dict[n.investment_periods[0]].opex_fixed_per_kw) * 1e3
    n.generators.loc[fixed, "capital_cost"] = fom
    n.generators.loc[plants.index, "p_nom_extendable"] = True
    n.generators.loc[plants.index, "p_nom_min"] = 0
    n.generators.loc[plants.index, "p_nom_max"] = plants.p_nom

    add_missing_carriers(n, list(enabled))
    plant_vom = plants.get("vom_cost", pd.Series(np.nan, index=plants.index)).fillna(0)
    for year in n.investment_periods:
        costs = costs_dict[year]
        active = plants[(plants.build_year <= year) & (plants.build_year + plants.lifetime > year)]
        for target, options in enabled.items():
            source = RETROFITS[target]
            fleet = active[active.carrier == source]
            if fleet.empty:
                continue
            efficiency = fleet.efficiency * costs.at[target, "efficiency"] / costs.at[source, "efficiency"]
            vom = costs.at[target, "opex_variable_per_mwh"]
            if target in POWER_FUEL_CARRIERS:
                fuel = (fleet.marginal_cost - plant_vom[fleet.index]) * fleet.efficiency
            else:
                fuel = costs.at[target, "fuel_cost_real_per_mwhth"]
            # recovered over the retrofit's lifetime, at most the ATB cost recovery period
            recovery = min(options["lifetime"], costs.at[target, "cost_recovery_period_years"])
            annuity = calculate_annuity(recovery, costs.at[target, "wacc_real"])
            # a plant kept per unit has no carrier in its name: name the target, or
            # two retrofits of one plant (CCHT and CCGT-90CCS of a CCGT) would collide
            names = fleet.index.str.replace(source, target, n=1)
            names = names.where(names != fleet.index, fleet.index + f" {target}")
            names = names.str.replace(" existing", "") + f" retrofit_{year}"
            n.add(
                "Generator",
                names,
                bus=fleet.bus.to_numpy(),
                carrier=target,
                p_nom_extendable=True,
                p_nom_max=(fleet.p_nom * efficiency / fleet.efficiency).to_numpy(),
                efficiency=efficiency.to_numpy(),
                marginal_cost=(fuel / efficiency + vom).to_numpy(),
                capital_cost=(
                    annuity * costs.at[target, "retrofit_capex_per_kw"] + costs.at[target, "opex_fixed_per_kw"]
                )
                * 1e3,
                build_year=year,
                lifetime=options["lifetime"],
                p_max_pu=fleet.p_max_pu.to_numpy(),
                ramp_limit_up=fleet.ramp_limit_up.to_numpy(),
                ramp_limit_down=fleet.ramp_limit_down.to_numpy(),
                retrofit_from=fleet.index.to_numpy(),
                retrofit_factor=1,  # of the plant's fuel input
                # a retrofit is a plant-level option: it keeps the plant's region (resource_region.py)
                **{col: values.to_numpy() for col, values in region_columns_of(fleet).items()},
            )
            n.generators.loc[names, "vom_cost"] = vom
            logger.info(f"Added {len(names)} retrofits of existing {source} plants to {target} in {year}")

            renamed = dict(zip(fleet.index, names))
            p_max_pu = n.generators_t.p_max_pu.filter(items=fleet.index)
            n.generators_t.p_max_pu = n.generators_t.p_max_pu.join(p_max_pu.rename(columns=renamed))
            if target in POWER_FUEL_CARRIERS:
                # USD/MWh_el of the plant -> USD/MWh_th of its fuel -> USD/MWh_el of the retrofit
                mc = n.generators_t.marginal_cost.filter(items=fleet.index)
                mc = mc.sub(plant_vom[mc.columns]).mul(fleet.efficiency[mc.columns]).div(efficiency[mc.columns])
                n.generators_t.marginal_cost = n.generators_t.marginal_cost.join(mc.add(vom).rename(columns=renamed))


def apply_power_fuel_prices(n: pypsa.Network, costs_dict: dict[int, pd.DataFrame]) -> None:
    """
    Prices the fuel of plants, existing and new, at the fuel costs of each investment period.

    A plant's marginal cost in a period becomes its VOM plus the fuel cost of its
    carrier in that period's cost data (``fuel_cost_real_per_mwhth``, see
    build_cost_data) over its efficiency: the AEO fuel cost of gas, coal and oil
    plants, the ATB fuel cost of nuclear and biomass plants. This replaces the
    plant level fuel costs of the existing fleet, which new units copied from it
    also carry.
    """
    plants = n.generators[n.generators.carrier.isin(POWER_FUEL_CARRIERS)]
    if plants.empty:
        return

    vom = plants.get("vom_cost", pd.Series(np.nan, index=plants.index))
    vom = vom.fillna(plants.carrier.map(costs_dict[n.investment_periods[0]].opex_variable_per_mwh)).fillna(0)

    # USD/MWh_th of each carrier's fuel in each period -> each plant in each snapshot -> USD/MWh_el
    fuel_cost = pd.DataFrame({period: costs.fuel_cost_real_per_mwhth for period, costs in costs_dict.items()}).T
    price = fuel_cost.loc[n.snapshots.get_level_values("period"), plants.carrier]
    price = price.set_axis(n.snapshots).set_axis(plants.index, axis=1)
    marginal_cost = price.div(plants.efficiency).add(vom)

    n.generators_t.marginal_cost = pd.concat(
        [n.generators_t.marginal_cost.drop(columns=plants.index, errors="ignore"), marginal_cost],
        axis=1,
    )
    n.generators.loc[plants.index, "marginal_cost"] = marginal_cost.iloc[0]
    logger.info(f"Priced the fuel of {len(plants)} plants at the fuel costs of the cost data")


def apply_ptc(n: pypsa.Network, costs_dict: dict[int, pd.DataFrame]) -> None:
    """
    Take the levelized production tax credit off the marginal cost of new builds.

    Each vintage claims the credit of its build year, ``ptc_per_mwh`` of that year's
    costs: the ATB value of the selected case or the ``costs: ptc_modifier`` override
    (``tax_credits.resolve_tax_credits``), zero where none is granted. The
    credit is levelized over the cost recovery period like the capex it offsets, so
    it applies in every period the vintage operates (a vintage does not operate
    before its build year). Generators that are not extendable (the existing fleet)
    get none.
    """
    for build_year, costs in costs_dict.items():
        if "ptc_per_mwh" not in costs.columns:
            continue
        ptc = costs["ptc_per_mwh"][costs["ptc_per_mwh"] > 0]
        mask = (
            n.generators.p_nom_extendable
            & (n.generators.build_year == build_year)
            & n.generators.carrier.isin(ptc.index)
        )
        if not mask.any():
            continue
        credit = n.generators.loc[mask, "carrier"].map(ptc)
        n.generators.loc[credit.index, "marginal_cost"] -= credit

        varying = credit.index.intersection(n.generators_t.marginal_cost.columns)
        if not varying.empty:
            marginal_cost = n.generators_t.marginal_cost.copy()
            marginal_cost[varying] = marginal_cost[varying].sub(credit[varying], axis=1)
            n.generators_t.marginal_cost = marginal_cost

        claimed = ptc[ptc.index.isin(n.generators.loc[mask, "carrier"])]
        logger.info(
            f"PTC of {build_year} builds: " + ", ".join(f"{c} {v:.2f} USD/MWh" for c, v in claimed.items()),
        )


def apply_max_annual_growth_rate(n, max_growth):
    """
    Applies maximum annual growth rate to components specified in the
    configuration file.

    Arguments:
    n: pypsa.Network,
    max_growth: dict,
        Dict of maximum annual growth rate and base for each carrier.
        Format: #{carrier_name: {base: , rate: }}
    """
    if max_growth is None or len(n.investment_periods) <= 1:
        return

    years = n.investment_period_weightings.index.to_series().diff().dropna().mean()

    for carrier, growth_params in max_growth.items():
        base = growth_params.get("base", None)
        rate = growth_params.get("rate", None)

        if base is None and rate is None:
            continue

        p_nom = n.generators.p_nom.loc[n.generators.carrier == carrier].sum()
        n.carriers.loc[carrier, "max_growth"] = base or p_nom
        n.carriers.loc[carrier, "max_relative_growth"] = rate**years


def add_demand_response(
    n: pypsa.Network,
    dr_config: dict[str, str | float],
) -> None:
    """Add price based demand response to network."""
    n.add("Carrier", "demand_response", color="#dd2e23", nice_name="Demand Response")

    shift = dr_config.get("shift", 0)
    if shift == 0:
        logger.info(f"DR not applied as allowable shift is {shift}")
        return

    marginal_cost_storage = dr_config.get("marginal_cost", 0)
    if marginal_cost_storage == 0:
        logger.warning("No cost applied to demand response")

    # attach dr at all load locations

    buses = n.loads.bus
    df = n.buses[n.buses.index.isin(buses)].copy()

    # two storageunits for forward and backwards load shifting

    n.add(
        "Bus",
        name=df.index,
        suffix="-fwd-dr",
        x=df.x,
        y=df.y,
        carrier="demand_response",
        unit="MWh",
        country=df.country,
        reeds_zone=df.reeds_zone,
        reeds_ba=df.reeds_ba,
        interconnect=df.interconnect,
        trans_reg=df.trans_reg,
        trans_grp=df.trans_grp,
        reeds_state=df.reeds_state,
        substation_lv=df.substation_lv,
    )

    n.add(
        "Bus",
        name=df.index,
        suffix="-bck-dr",
        x=df.x,
        y=df.y,
        carrier="demand_response",
        unit="MWh",
        country=df.country,
        reeds_zone=df.reeds_zone,
        reeds_ba=df.reeds_ba,
        interconnect=df.interconnect,
        trans_reg=df.trans_reg,
        trans_grp=df.trans_grp,
        reeds_state=df.reeds_state,
        substation_lv=df.substation_lv,
    )

    # seperate charging/discharging links for easier constraint generation

    n.add(
        "Link",
        name=df.index,
        suffix="-fwd-dr-charger",
        bus0=df.index,
        bus1=df.index + "-fwd-dr",
        carrier="demand_response",
        p_nom_extendable=False,
        p_nom=np.inf,
    )

    n.add(
        "Link",
        name=df.index,
        suffix="-fwd-dr-discharger",
        bus0=df.index + "-fwd-dr",
        bus1=df.index,
        carrier="demand_response",
        p_nom_extendable=False,
        p_nom=np.inf,
    )

    n.add(
        "Link",
        name=df.index,
        suffix="-bck-dr-charger",
        bus0=df.index,
        bus1=df.index + "-bck-dr",
        carrier="demand_response",
        p_nom_extendable=False,
        p_nom=np.inf,
    )

    n.add(
        "Link",
        name=df.index,
        suffix="-bck-dr-discharger",
        bus0=df.index + "-bck-dr",
        bus1=df.index,
        carrier="demand_response",
        p_nom_extendable=False,
        p_nom=np.inf,
    )

    # backward stores have positive marginal cost storage and postive e
    # forward stores have negative marginal cost storage and negative e

    n.add(
        "Store",
        name=df.index,
        suffix="-bck-dr",
        bus=df.index + "-bck-dr",
        e_cyclic=True,
        e_cyclic_per_period=True,  # pypsa v1 flipped this default to False
        e_nom_extendable=False,
        e_nom=1e9,
        e_min_pu=0,
        e_max_pu=1,
        carrier="demand_response",
        marginal_cost_storage=marginal_cost_storage,
    )

    n.add(
        "Store",
        name=df.index,
        suffix="-fwd-dr",
        bus=df.index + "-fwd-dr",
        e_cyclic=True,
        e_cyclic_per_period=True,  # pypsa v1 flipped this default to False
        e_nom_extendable=False,
        e_nom=1e9,
        e_min_pu=-1,
        e_max_pu=0,
        carrier="demand_response",
        marginal_cost_storage=marginal_cost_storage * (-1),
    )


@functools.cache
def pypsa_renames_non_bus_components() -> bool:
    """
    Whether pypsa's rename_component_names can rename components other than buses.

    Up to and including pypsa 1.4.0, renaming e.g. a link renames it and its time series, then raises a KeyError
    while updating the references to it, because it looks for "link0", "link1", ... columns in every other component
    (PyPSA/PyPSA#2057). PyPSA/PyPSA#2058 fixed this after 1.4.0, but no release includes the fix yet, so rather than
    guess the version it will ship in, this tries a rename on a tiny network.
    """
    n = pypsa.Network()
    n.add("Bus", ["bus0", "bus1"])
    n.add("Link", "link", bus0="bus0", bus1="bus1")
    try:
        n.rename_component_names("Link", link="renamed")
    except KeyError:
        return False
    return n.links.index.tolist() == ["renamed"]


def rename_components(n: pypsa.Network, component: str, names: dict[str, str]) -> None:
    """
    Renames components, along with their time series and the references to them in other components.

    Uses pypsa's rename_component_names wherever it works: always for buses, and for every other component once pypsa
    includes PyPSA/PyPSA#2058 (see pypsa_renames_non_bus_components). With older pypsa versions, this renames the
    component and its time series itself, which leaves no stale references for the generators and links renamed in
    this module, since nothing refers to them by name.

    TODO: once the pinned pypsa includes PyPSA/PyPSA#2058, call n.rename_component_names(component, **names) at the
    call sites and drop this helper and pypsa_renames_non_bus_components.
    """
    if component == "Bus" or pypsa_renames_non_bus_components():
        n.rename_component_names(component, **names)
        return

    c = n.components[component]
    c.static = c.static.rename(index=names)
    for attr, df in c.dynamic.items():
        c.dynamic[attr] = df.rename(columns=names)


def add_co2_storage(n: pypsa.Network, config: dict, co2_storage_csv: str, costs: pd.DataFrame, sector: bool):
    """Adds node level CO2 (underground) storage."""
    # get node level CO2 (underground) storage potential and cost from CSV file
    co2_storage = pd.read_csv(co2_storage_csv).set_index("node")

    # add carrier to represent CO2
    n.add(
        "Carrier",
        ["co2"],
        color=config["plotting"]["tech_colors"]["co2"],
        nice_name=config["plotting"]["nice_names"]["co2"],
    )

    # add buses to represent node level CO2 captured by different processes
    n.add(
        "Bus",
        co2_storage.index,
        suffix=" co2 capture",
        carrier="co2",
    )

    # add stores to represent node level CO2 (underground) storage
    n.add(
        "Store",
        co2_storage.index,
        suffix=" co2 storage",
        bus=co2_storage.index + " co2 capture",
        e_nom_extendable=True,
        e_nom_max=co2_storage["potential [MtCO2]"] * 1e6,  # in tCO2
        marginal_cost=co2_storage["cost [USD/tCO2]"],
        carrier="co2",
    )

    # get CO2 intensity for gas and coal
    gas_co2_intensity = costs.loc["gas"]["co2_emissions"]
    coal_co2_intensity = costs.loc["coal"]["co2_emissions"]

    if sector:
        links = n.links.index[n.links.index.str.contains("CCS")]
        if not links.empty:  # found links equipped with CCS
            # specify links' bus4 to point to the CO2 capture bus of their node (e.g. "p9 co2 capture"),
            # registering the port with pypsa first so that links added later leave it unconnected
            n.add("Link", [], bus0=[], bus1=[], bus4=[])
            n.links.loc[links, "bus4"] = n.links.loc[links, "bus1"] + " co2 capture"

            # calculate efficiencies, per MWh of fuel the links draw (CO2 of the fuel burnt, emitted or captured)
            efficiency2 = []  # to node or state atmosphere bus (e.g. "p9 pwr atmosphere", "CA pwr atmosphere")
            efficiency4 = []  # to node co2 capture bus (e.g. "p9 co2 capture")
            for index in links:
                if "biomass" in index:  # BECCS: the CO2 captured is removed from the atmosphere
                    efficiency2.append(-BECCS_CO2_REMOVAL)
                    efficiency4.append(BECCS_CO2_REMOVAL)
                    continue
                if "CCGT" in index:
                    efficiency = gas_co2_intensity
                elif "coal" in index:
                    efficiency = coal_co2_intensity
                else:
                    logger.warning(
                        f"Assuming a CO2 intensity equal to 1 given that link '{index}' is not powered by gas or coal",
                    )
                    efficiency = 1
                cc_level = ccs_capture_rate(index)  # e.g. 0.95 for "p1 CCGT-95CCS_2030"
                efficiency2.append(efficiency * (1 - cc_level))
                efficiency4.append(efficiency * cc_level)

            # set links' bus2 and bus4 efficiencies
            n.links.loc[links, "efficiency2"] = efficiency2
            n.links.loc[links, "efficiency4"] = efficiency4
            # other links have no fourth output
            n.links["bus4"] = n.links.bus4.fillna("")
            n.links["efficiency4"] = n.links.efficiency4.fillna(0)

    else:  # sector-less
        generators = n.generators.index[n.generators.index.str.contains("CCS")]
        if not generators.empty:  # found generators equipped with CCS
            # the plants keep their CCS name and carrier, so that carrier-keyed policies still apply, and
            # their capital cost, which excludes CO2 transport and storage (charged by the storage store)
            indexes = generators
            nodes = n.generators.loc[indexes, "bus"]  # node level electricity buses (e.g. "p9")

            # add buses to represent node level electricity CC generator
            n.add(
                "Bus",
                indexes,
                carrier=n.generators.loc[indexes].carrier,
            )

            # add buses to represent node level emitted CO2 by different processes
            granularity = config["dac"]["granularity"]
            if granularity == "nation":
                buses_atmosphere = pd.Series("atmosphere", index=indexes)
            elif granularity == "state":
                buses = n.buses[["x", "y"]].query("x != 0 and y != 0").copy()
                buses["geometry"] = buses.apply(lambda x: Point(x.x, x.y), axis=1)
                buses_gdf = gpd.GeoDataFrame(buses, crs="EPSG:4269")
                states_gdf = gpd.GeoDataFrame(
                    gpd.read_file(snakemake.input.county_shapes).dissolve("STUSPS")["geometry"],
                )
                buses_projected = buses_gdf.to_crs("EPSG:3857")
                states_projected = states_gdf.to_crs("EPSG:3857")
                states = gpd.sjoin_nearest(buses_projected, states_projected, how="left")["STUSPS"]
                buses_atmosphere = nodes.map(states) + " atmosphere"
            else:  # node
                buses_atmosphere = nodes + " atmosphere"
            # one atmosphere bus per node, state or nation, however many CC generators vent to it
            buses_atmosphere_unique = buses_atmosphere.unique()

            # add buses to represent (air) atmosphere where CO2 emissions are sent to
            n.add(
                "Bus",
                buses_atmosphere_unique,
                carrier="co2",
            )

            # add stores to represent (air) atmosphere where CO2 emissions are stored,
            # counted per investment period (as the regional co2 limits read them)
            n.add(
                "Store",
                buses_atmosphere_unique,
                bus=buses_atmosphere_unique,
                e_nom_extendable=True,
                e_min_pu=-1,
                e_initial_per_period=True,
                carrier="co2",
            )

            # calculate efficiencies, per MWh of electricity (CO2 of the fuel burnt, emitted or captured)
            efficiency2 = []  # to node or state atmosphere bus (e.g. "p9 atmosphere", "CA atmosphere")
            efficiency3 = []  # to node co2 capture bus (e.g. "p9 co2 capture")
            for index in indexes:
                generator_efficiency = n.generators.loc[index]["efficiency"]
                if "biomass" in index:  # BECCS: the CO2 captured is removed from the atmosphere
                    efficiency2.append(-BECCS_CO2_REMOVAL / generator_efficiency)
                    efficiency3.append(BECCS_CO2_REMOVAL / generator_efficiency)
                    continue
                if "CCGT" in index:
                    efficiency = 1 / generator_efficiency * gas_co2_intensity
                elif "coal" in index:
                    efficiency = 1 / generator_efficiency * coal_co2_intensity
                else:
                    logger.warning(
                        f"Assuming a CO2 intensity equal to 1 given that generator '{index}' is not powered by gas or coal",
                    )
                    efficiency = 1 / generator_efficiency * 1
                cc_level = ccs_capture_rate(index)  # e.g. 0.95 for "p1 CCGT-95CCS_2030"
                efficiency2.append(efficiency * (1 - cc_level))
                efficiency3.append(efficiency * cc_level)

            # add links to represent sending electricity (in MW) to the electricity bus (e.g. "p9" if ReEDS or "p100 0" if TAMU) as well as sending emitted CO2 (by the generator) to both the atmosphere bus and the co2 capture bus
            n.add(
                "Link",
                indexes,
                bus0=indexes,
                bus1=nodes,
                bus2=buses_atmosphere,
                bus3=nodes + " co2 capture",
                efficiency=1,
                efficiency2=efficiency2,
                efficiency3=efficiency3,
                p_nom_extendable=True,
                capital_cost=0,
                marginal_cost=0,
                carrier=n.generators.loc[indexes].carrier,
            )

            # (re-)attach generators to new buses (that represent node level CC generator)
            n.generators.loc[indexes, "bus"] = indexes


def add_co2_network(n: pypsa.Network, config: dict):
    """Adds CO2 (transportation) network."""
    # get electricity connections
    if config["model_topology"]["transmission_network"] == "reeds":
        connections = n.links[(n.links.carrier == "AC") & ~n.links.index.str.endswith("exp")]
    else:  # TAMU
        connections = n.lines

    # calculate annualized capital cost
    number_years = n.snapshot_weightings.generators.sum() / HOURS_PER_YEAR
    cost = (
        config["co2"]["network"]["capital_cost"]
        * calculate_annuity(config["co2"]["network"]["lifetime"], config["co2"]["network"]["discount_rate"])
        * number_years
    )

    # add links to represent CO2 (transportation) network based on electricity connections layout
    n.add(
        "Link",
        connections.index,
        suffix=" co2 transport",
        bus0=connections["bus0"] + " co2 capture",
        bus1=connections["bus1"] + " co2 capture",
        efficiency=1,
        p_min_pu=-1,
        p_nom_extendable=True,
        length=connections["length"].values,
        capital_cost=cost * connections["length"].values,
        marginal_cost=config["co2"]["network"]["marginal_cost"],
        carrier="co2",
        lifetime=config["co2"]["network"]["lifetime"],
    )


def apply_ucap(n: pypsa.Network, ucap_config: dict) -> None:
    """
    Apply UCAP (Unforced Capacity) derating to conventional generators.

    Sets p_max_pu = 1 - FOR (Forced Outage Rate) for each carrier specified
    in the configuration. This converts ICAP to UCAP using the formula:
    UCAP = ICAP * (1 - FOR)

    For generators with time-varying p_max_pu values in n.generators_t.p_max_pu,
    the time series is multiplied by (1 - FOR).

    Arguments:
        n: pypsa.Network
        ucap_config: dict with 'enable' boolean and 'forced_outage_rates' dict
            mapping carrier names to FOR values in percent
    """
    if not ucap_config.get("enable", False):
        return

    forced_outage_rates = ucap_config.get("forced_outage_rates", {})
    if not forced_outage_rates:
        logger.warning("UCAP enabled but no forced_outage_rates defined")
        return

    for carrier, for_pct in forced_outage_rates.items():
        ucap_factor = 1 - (for_pct / 100)
        mask = n.generators["carrier"] == carrier
        if not mask.any():
            logger.debug(f"No generators found for carrier {carrier} when applying UCAP")
            continue

        gen_names = n.generators.index[mask]

        # Apply to static p_max_pu
        n.generators.loc[mask, "p_max_pu"] *= ucap_factor

        # Committable units carry a minimum stable level (p_min_pu) that must stay
        # below the derated p_max_pu, otherwise the unit's dispatch box is empty and
        # the MILP is infeasible. UCAP shrinks the whole usable range of the unit, so
        # scale p_min_pu by the same factor rather than leaving it at the ICAP level.
        if "committable" in n.generators:
            com_mask = mask & n.generators.committable.fillna(False).astype(bool)
            if com_mask.any():
                n.generators.loc[com_mask, "p_min_pu"] *= ucap_factor
                com_varying = [g for g in n.generators.index[com_mask] if g in n.generators_t.p_min_pu.columns]
                if com_varying:
                    n.generators_t.p_min_pu[com_varying] *= ucap_factor

        # Apply to time-varying p_max_pu if present
        gens_with_time_varying = [g for g in gen_names if g in n.generators_t.p_max_pu.columns]
        if gens_with_time_varying:
            n.generators_t.p_max_pu[gens_with_time_varying] *= ucap_factor
            logger.info(
                f"Applied UCAP derating to {carrier}: factor = {ucap_factor:.4f} (FOR = {for_pct}%) "
                f"[{len(gen_names)} static, {len(gens_with_time_varying)} time-varying]",
            )
        else:
            logger.info(f"Applied UCAP derating to {carrier}: factor = {ucap_factor:.4f} (FOR = {for_pct}%)")


def add_dac(n: pypsa.Network, config: dict, sector: bool):
    """Adds node level DAC capabilities."""
    # generate node level buses to represent emitted, captured and accounted CO2 and links to represent DAC in function of whether network is based on sectors or not
    if sector:
        # get DAC granularity/scope
        granularity = config["dac"]["granularity"]
        if granularity == "nation":
            granularity = "node"
            logger.warning(
                "Nation level DAC capabilities is not applicable for a network based on sectors - defaulting to node level instead",
            )

        # set number of elements based on electricity transmission network type
        if config["model_topology"]["transmission_network"] == "reeds":
            elements = 1
        else:  # TAMU
            elements = 2

        # get links that emit CO2 for all sectors
        links = n.links.query("bus2.str.endswith('-co2')")

        # set buses needed to create DAC links properly afterwards
        exists_atmosphere = set()
        exists_dac = set()
        buses_atmosphere = []
        buses_atmosphere_all = []
        buses_atmosphere_unique = []
        buses_co2_capture = []
        buses_co2_account = []
        buses_ac = []
        links_dac = []
        for index in links.index:
            bus2 = links.loc[index]["bus2"]  # e.g. "CA pwr-co2"
            node = " ".join(index.split(" ")[:elements])  # e.g. "p9" if ReEDS or "p100 0" if TAMU
            state = bus2.split(" ")[0]  # e.g. "CA"
            state_sector = bus2.split(" ")[1].split("-")[0]  # e.g. "pwr"
            if granularity == "node":
                atmosphere = f"{node} {state_sector} atmosphere"
            else:  # state
                atmosphere = f"{state} {state_sector} atmosphere"
            buses_atmosphere_all.append(atmosphere)
            if atmosphere not in exists_atmosphere:
                buses_atmosphere_unique.append(atmosphere)
                buses_co2_account.append(bus2)
                exists_atmosphere.add(atmosphere)
            dac = f"{node} {state_sector} dac"
            if dac not in exists_dac:
                buses_atmosphere.append(atmosphere)
                buses_co2_capture.append(f"{node} co2 capture")
                buses_ac.append(node)
                links_dac.append(dac)
                exists_dac.add(dac)

        # add node or state level buses to represent (air) atmosphere where CO2 emissions are sent to (on a per sector basis)
        n.add(
            "Bus",
            buses_atmosphere_unique,
            carrier="co2",
        )

        # add links from node or state level buses that represent (air) atmosphere to state level buses tracking CO2 emissions (on a per sector basis)
        n.add(
            "Link",
            buses_atmosphere_unique,
            bus0=buses_atmosphere_unique,
            bus1=buses_co2_account,
            efficiency=1,
            p_nom_extendable=True,
            capital_cost=0,
            marginal_cost=0,
            carrier="co2",
        )

        # redirect links that emit CO2 to node or state level buses that represent (air) atmosphere   # e.g. "p1 trn atmosphere"
        n.links.loc[links.index, "bus2"] = buses_atmosphere_all

    else:  # sector-less
        # set buses needed to create DAC links properly afterwards: one DAC per node with a CC generator, taking
        # CO2 from the atmosphere bus the generator vents to and sending it to the node's co2 capture bus
        cc_links = n.links[n.links.bus2.str.endswith("atmosphere") & n.links.bus3.str.endswith(" co2 capture")]
        cc_links = cc_links.drop_duplicates(subset="bus1")
        if cc_links.empty:
            logger.warning("Not adding DAC capabilities given that no CC generator vents to an atmosphere bus")
            return
        buses_atmosphere = cc_links.bus2.values
        buses_co2_capture = cc_links.bus3.values
        buses_ac = cc_links.bus1.values
        links_dac = cc_links.bus1.values + " dac"

    # add carrier to represent DAC
    n.add(
        "Carrier",
        ["dac"],
        color=config["plotting"]["tech_colors"]["dac"],
        nice_name=config["plotting"]["nice_names"]["dac"],
    )

    # calculate annualized capital cost
    number_years = n.snapshot_weightings.generators.sum() / HOURS_PER_YEAR
    cost = (
        config["dac"]["capital_cost"]
        * calculate_annuity(config["dac"]["lifetime"], config["dac"]["discount_rate"])
        * number_years
    )

    # add links to represent node level DAC capabilities
    n.add(
        "Link",
        links_dac,
        bus0=buses_atmosphere,
        bus1=buses_co2_capture,
        bus2=buses_ac,
        efficiency=1,  # in tCO2
        efficiency2=-config["dac"]["electricity_input"],  # in MWh (for each tCO2)
        p_nom_extendable=True,
        capital_cost=cost,
        marginal_cost=0,
        carrier="dac",
        lifetime=config["dac"]["lifetime"],
    )


def main(snakemake) -> None:
    """Add the extra extendable components to the clustered network."""
    n = pypsa.Network(snakemake.input.network)
    # The clustered network must have been built with the block resolved now
    # (the stamp input of cluster_network normally guarantees it).
    resolution = resolve_resolution(
        snakemake.wildcards.clusters,
        snakemake.params.resolution,
        snakemake.params.exclude_carriers or (),
    )
    clustering_resolution = check_network_resolution(n.meta, resolution, "add_extra_components")

    schema_entry = log_network_schema(n, stage="entry")
    elec_config = snakemake.config["electricity"]

    costs_dict = {
        n.investment_periods[i]: load_costs(
            snakemake.input.tech_costs[i],
            snakemake.params.costs,
            year=n.investment_periods[i],
        )
        for i in range(len(n.investment_periods))
    }
    check_tax_credit_years(snakemake.params.costs, n.investment_periods)

    if any("PHS" in s for s in elec_config["extendable_carriers"]["StorageUnit"]):
        attach_phs_storageunits(n, elec_config, costs_dict[n.investment_periods[0]])

    # ReEDS county overnight-capex multipliers for new builds (None when disabled,
    # which leaves every capital cost at its uniform national value)
    bus_multipliers = build_bus_multipliers(
        n,
        snakemake.params.costs.get("regional_multipliers"),
        snakemake.input.get("reg_cap_cost_diff"),
        snakemake.input.get("county_shapes"),
    )

    thermal_carriers = attach_generator_and_storage_options(
        n,
        costs_dict,
        elec_config,
        retirement=snakemake.params.retirement,
        units=load_candidate_units(snakemake.input.candidate_units),
        unit_commitment=bool(snakemake.params.unit_commitment),
        min_years=snakemake.params.min_year,
        dynamic_fuel_price=bool(snakemake.params.dynamic_fuel_price),
        bus_multipliers=bus_multipliers,
    )
    costs = costs_dict[n.investment_periods[-1]]

    attach_retrofits(n, costs_dict, elec_config.get("retrofit", {}))

    # gas, coal and oil plants pay the AEO fuel costs, nuclear and biomass plants the ATB
    # fuel costs, unless dynamic fuel prices are enabled
    if not snakemake.config["conventional"]["dynamic_fuel_price"].get("enable", False):
        apply_power_fuel_prices(n, costs_dict)

    # The ITC is in the capital costs already (capital charge rate, load_costs)
    apply_ptc(n, costs_dict)
    apply_max_annual_growth_rate(n, snakemake.config["costs"]["max_growth"])
    add_nice_carrier_names(n, snakemake.config)
    add_co2_emissions(n, costs_dict[n.investment_periods[0]], n.carriers.index)

    dr_config = snakemake.params.demand_response
    if dr_config:
        add_demand_response(n, dr_config)

    imports_config = snakemake.params.imports
    exports_config = snakemake.params.exports
    representation = imports_config.get("representation", "store")

    if snakemake.params.transmission_network == "reeds":
        # flowgates to limit the capacity (removed later if configured capacity limit is inf)
        flowgates = pd.read_csv(snakemake.input.flowgates)
        membership = pd.read_csv(snakemake.input.reeds_memberships)
        if snakemake.params.topological_boundaries == "state":
            zone_col = "reeds_state"
            flowgates = convert_flowgates_to_state(flowgates, membership)
            flowgates = format_flowgates_for_imports_exports(n, flowgates, zone_col)
            flowgates = flowgates.groupby(["r", "rr"], as_index=False).sum()
        elif snakemake.params.topological_boundaries == "county":
            zone_col = "county"
            flowgates = format_flowgates_for_imports_exports(n, flowgates, zone_col)
        elif snakemake.params.topological_boundaries == "reeds_zone":
            zone_col = "reeds_zone"
            flowgates = format_flowgates_for_imports_exports(n, flowgates, zone_col)
        else:
            raise ValueError(f"Invalid topological boundaries: {snakemake.params.topological_boundaries}")

    # Electricity imports configuration
    if imports_config.get("enable", False) and snakemake.params.transmission_network == "reeds":
        co2_emissions = imports_config.get("co2_emissions", 0)

        weather_year = snakemake.params.weather_year
        if isinstance(weather_year, list):
            year = weather_year[0]

        import_flowgates = flowgates.copy()
        if not imports_config.get("capacity_limit", True):
            import_flowgates["value"] = np.inf

        fuel_costs = resolve_trade_costs(n, imports_config, "imports", snakemake.params.eia_api, year)

        # Only `generator` mode places the CPUC contracted units behind the
        # boundary; in `store` mode add_electricity has already attached them
        # and the bundle is a sentinel.
        remote_bundle = load_remote_unit_bundle(snakemake.input.remote_units) if representation == "generator" else None

        add_external_regions(
            n,
            "imports",
            representation,
            import_flowgates,
            fuel_costs,
            co2_emissions,
            zone_col,
            remote_bundle=remote_bundle,
            membership=membership,
        )

    # Electricity exports configuration
    if exports_config.get("enable", False) and snakemake.params.transmission_network == "reeds":
        co2_emissions = 0

        weather_year = snakemake.params.weather_year
        if isinstance(weather_year, list):
            year = weather_year[0]

        # flowgates to limit the capacity
        export_flowgates = flowgates.copy()
        if not exports_config.get("capacity_limit", True):
            export_flowgates["value"] = np.inf

        fuel_costs = resolve_trade_costs(n, exports_config, "exports", snakemake.params.eia_api, year)

        add_external_regions(
            n,
            "exports",
            representation,
            export_flowgates,
            fuel_costs,
            co2_emissions,
            zone_col,
        )

    # sector coupled models add CO2 storage, transport and DAC in add_sectors
    if snakemake.config["scenario"]["sector"] == "E":
        co2_storage = snakemake.config.get("co2", {}).get("storage", False)
        co2_network_enable = snakemake.config.get("co2", {}).get("network", {}).get("enable", False)
        dac_enable = snakemake.config.get("dac", {}).get("enable", False)

        # add node level CO2 (underground) storage
        if co2_storage:
            logger.info("Adding node level CO2 (underground) storage")
            add_co2_storage(n, snakemake.config, snakemake.input.co2_storage, costs, False)

        # add CO2 (transportation) network
        if co2_network_enable:
            if co2_storage:
                logger.info("Adding CO2 (transportation) network")
                add_co2_network(n, snakemake.config)
            else:
                logger.warning(
                    "Not adding CO2 (transportation) network given that CO2 (underground) storage is not enabled",
                )

        # add node level DAC capabilities
        if dac_enable:
            if co2_storage:
                logger.info("Adding DAC capabilities")
                add_dac(n, snakemake.config, False)
            else:
                logger.warning(
                    "Not adding DAC capabilities given that CO2 (underground) storage is not enabled",
                )

    # Apply UCAP derating to conventional generators
    ucap_config = snakemake.config.get("ucap", {})
    if ucap_config.get("enable", False):
        logger.info("Applying UCAP derating to conventional generators")
        apply_ucap(n, ucap_config)

    # no NaN in the region columns of the export source (resource_region.py)
    fill_region_columns(n)
    check_generator_invariants(n, thermal_carriers)

    n.consistency_check()
    n.meta = dict(snakemake.config, **dict(wildcards=dict(snakemake.wildcards)))
    n.meta["clustering_resolution"] = clustering_resolution
    log_network_schema(n, stage="exit", baseline=schema_entry)
    n.export_to_netcdf(snakemake.output[0])


if __name__ == "__main__":
    if "snakemake" not in globals():
        from _helpers import mock_snakemake

        snakemake = mock_snakemake(
            "add_extra_components",
            interconnect="western",
            simpl="20",
            clusters="4m",
        )
    configure_logging(snakemake)
    main(snakemake)
