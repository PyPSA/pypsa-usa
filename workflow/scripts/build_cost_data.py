"""Combines all time independent cost data sources into a standard format."""

import logging

import constants as const
import duckdb
import numpy as np
import pandas as pd
from _helpers import calculate_annuity
from build_sector_costs import (
    EfsIceTransportationData,
    EfsTechnologyData,
    EiaBuildingData,
)
from eia import ProjectedFuelCost
from money import deflator, dollar_year_from_config, parse_unit_year, to_dollars
from tax_credits import base_model_case

logger = logging.getLogger(__name__)

# Impute emissions factor data
# https://www.eia.gov/environment/emissions/co2_vol_mass.php
# Units: [tCO2/MWh_thermal]
EMISSIONS_DATA = [
    {"pypsa-name": "coal", "parameter": "co2_emissions", "value": 0.3453},
    {"pypsa-name": "oil", "parameter": "co2_emissions", "value": 0.34851},
    {"pypsa-name": "geothermal", "parameter": "co2_emissions", "value": 0.04029},
    {"pypsa-name": "waste", "parameter": "co2_emissions", "value": 0.1016},
    {"pypsa-name": "gas", "parameter": "co2_emissions", "value": 0.18058},
    {"pypsa-name": "CCGT", "parameter": "co2_emissions", "value": 0.18058},
    {"pypsa-name": "OCGT", "parameter": "co2_emissions", "value": 0.18058},
    {
        "pypsa-name": "geothermal",
        "parameter": "heat_rate_mmbtu_per_mwh",
        "value": 8.881,
    },  # AEO 2023
]

LIFETIME_DATA = [
    {"pypsa-name": "coal", "parameter": "lifetime", "value": 70},
    {"pypsa-name": "oil", "parameter": "lifetime", "value": 55},  # using gas CT
    # Confirm with Jabs / NREL. 30 is way too small
    {"pypsa-name": "geothermal", "parameter": "lifetime", "value": 70},
    {"pypsa-name": "waste", "parameter": "lifetime", "value": 55},  # using gas CT
    {"pypsa-name": "CCGT", "parameter": "lifetime", "value": 55},
    {"pypsa-name": "OCGT", "parameter": "lifetime", "value": 55},
    {"pypsa-name": "CCGT-95CCS", "parameter": "lifetime", "value": 55},
    {"pypsa-name": "CCGT-97CCS", "parameter": "lifetime", "value": 55},
    {"pypsa-name": "coal-95CCS", "parameter": "lifetime", "value": 70},
    {"pypsa-name": "coal-99CCS", "parameter": "lifetime", "value": 70},
    {"pypsa-name": "SMR", "parameter": "lifetime", "value": 40},
    {"pypsa-name": "nuclear", "parameter": "lifetime", "value": 60},
    {"pypsa-name": "biomass", "parameter": "lifetime", "value": 45},
    {"pypsa-name": "offwind_floating", "parameter": "lifetime", "value": 30},
    {"pypsa-name": "offwind", "parameter": "lifetime", "value": 30},
    {"pypsa-name": "onwind", "parameter": "lifetime", "value": 30},
    {"pypsa-name": "solar", "parameter": "lifetime", "value": 30},
    {
        "pypsa-name": "2hr_battery_storage",
        "parameter": "lifetime",
        "value": 20,
    },  # inquired with NREL on why they have CRP of 20 but lifetime of 15
    {"pypsa-name": "4hr_battery_storage", "parameter": "lifetime", "value": 20},
    {"pypsa-name": "6hr_battery_storage", "parameter": "lifetime", "value": 20},
    {"pypsa-name": "8hr_battery_storage", "parameter": "lifetime", "value": 20},
    {"pypsa-name": "10hr_battery_storage", "parameter": "lifetime", "value": 20},
]  # https://github.com/NREL/ReEDS-2.0/blob/e65ed5ed4ffff973071839481309f77d12d802cd/inputs/plant_characteristics/maxage.csv#L4

# NREL ATB release read from PUDL (first carried by PUDL v2026.9.0). The 2025 ATB
# replaced the Market / R&D financial cases with cost-driver cases crossed with a
# tax-credit flag: R&D, R&D + TC, Exp (expanded cost drivers) and Exp + TC.
ATB_REPORT_YEAR = 2025

# Exp cases are only published for some technologies (utility PV, land-based wind,
# utility-scale batteries); every other carrier takes the R&D cost-driver case with
# the same tax-credit treatment.
ATB_MODEL_CASE_FALLBACK = {"Exp": "R&D", "Exp + TC": "R&D + TC"}


def create_duckdb_instance():
    """Set up DuckDB to read parquet files directly."""
    duckdb.connect(database=":memory:", read_only=False)
    # Install httpfs extension to access remote files if needed
    duckdb.query("INSTALL httpfs;")


def load_pudl_atb_data(parquet_path: str):
    """Loads ATB data directly from parquet files."""
    create_duckdb_instance()

    query = f"""
    WITH finance_cte AS (
        SELECT
            wacc_real,
            fixed_charge_rate,
            technology_description,
            model_case_nrelatb,
            scenario_atb,
            projection_year,
            cost_recovery_period_years,
            report_year
        FROM read_parquet('{parquet_path}/core_nrelatb__yearly_projected_financial_cases_by_scenario.parquet')
    )
    SELECT *
    FROM read_parquet('{parquet_path}/core_nrelatb__yearly_projected_cost_performance.parquet') atb
    LEFT JOIN finance_cte AS finance
        ON atb.technology_description = finance.technology_description
            AND atb.model_case_nrelatb = finance.model_case_nrelatb
            AND atb.scenario_atb = finance.scenario_atb
            AND atb.projection_year = finance.projection_year
            AND atb.cost_recovery_period_years = finance.cost_recovery_period_years
            AND atb.report_year = finance.report_year
    WHERE atb.report_year = {ATB_REPORT_YEAR}
    """
    return duckdb.query(query).to_df()


def match_technology(row, tech_dict):
    for key, value in tech_dict.items():
        # Match technology and techdetail
        if row["technology_description"] == value.get("technology") and row[
            "technology_description_detail_1"
        ] == value.get("techdetail"):
            return key
        # Match technology and techdetail2
        elif row["technology_description"] == value.get("technology") and row[
            "technology_description_detail_2"
        ] == value.get("techdetail2"):
            return key

    return None


# Temperature rise (K) of the water in a storage water heater, from the DOE test
# procedures behind the EIA efficiencies (EIA, Updated Buildings Sector Appliance
# and Equipment Costs and Efficiencies, 2023; page numbers as printed)
# https://www.eia.gov/analysis/studies/buildings/equipcosts/pdf/full.pdf
# - residential units are rated by UEF (EIA pp. 56, 59, 62 for gas, oil, electric),
#   tested 58 -> 125 F (10 CFR 430 Subpart B, Appendix E, sections 2.3-2.4)
#   https://www.ecfr.gov/current/title-10/chapter-II/subchapter-D/part-430/subpart-B/appendix-Appendix%20E%20to%20Subpart%20B%20of%20Part%20430
# - commercial units are rated by thermal efficiency (EIA pp. 148, 151, 156 for gas,
#   electric, oil), tested 70 -> 140 F (10 CFR 431 Subpart G, Appendix A, sections
#   3.1.2 and 5.1.2)
#   https://www.ecfr.gov/current/title-10/chapter-II/subchapter-D/part-431/subpart-G/appendix-Appendix%20A%20to%20Subpart%20G%20of%20Part%20431
WATER_HEATER_DELTA_T = {"Residential": 67 * 5 / 9, "Commercial": 70 * 5 / 9}
KJ_PER_GALLON_KELVIN = 3.785 * 4.186  # 3.785 kg of water per gallon, cp of 4.186 kJ/kg/K


def size_water_heaters(df: pd.DataFrame) -> pd.DataFrame:
    """
    Prices storage water heaters per MW of input and adds the energy to power ratio of their tank.

    A storage water heater costs a fixed amount per unit (USD/unit), for a unit of the
    given tank volume (gal) and input capacity (kW). The energy to power ratio is the
    heat the tank holds across its test temperature rise, in MWh per MW of input.
    """
    sizes = df[df.parameter.isin(["tank volume", "input capacity"])]
    sizes = sizes.pivot(index="technology", columns="parameter", values="value")

    per_unit = df.unit == "USD/unit"
    techs = df.technology[per_unit]
    assert techs.isin(sizes.index).all(), "No tank volume and input capacity for a USD/unit cost"
    df.loc[per_unit, "value"] /= techs.map(sizes["input capacity"]).to_numpy() / 1e3
    df.loc[per_unit, "unit"] = "USD/MW"

    delta_t = sizes.index.str.split().str[0].map(WATER_HEATER_DELTA_T).to_numpy()
    tank_mwh = sizes["tank volume"] * KJ_PER_GALLON_KELVIN * delta_t / 3.6e6
    ratio = tank_mwh / (sizes["input capacity"] / 1e3)

    rows = df[df.parameter == "tank volume"].copy()
    rows["parameter"] = "energy to power ratio"
    rows["value"] = rows.technology.map(ratio).to_numpy()
    rows["unit"] = "MWh/MW"
    rows["further_description"] = "Heat the tank holds across its test temperature rise per MW of input capacity"
    return pd.concat([df, rows])


def get_sector_costs(
    efs_tech_costs: str,
    efs_icev_costs: str,
    eia_tech_costs,
    year: int,
    dollar_year: int,
    additional_costs_csv: str | None = None,
) -> pd.DataFrame:
    """Gets end-use tech costs for sector coupling studies, in US dollars of ``dollar_year``."""

    def correct_units(df: pd.DataFrame) -> pd.DataFrame:
        df = size_water_heaters(df)

        df.unit = df.unit.str.replace("$/", "USD/")

        df.loc[df.unit.str.contains("/kW"), "value"] *= 1e3
        df.unit = df.unit.str.replace("/kW", "/MW")

        # 1 euro = 1.11 USD
        # taked on Sept. 2, 2024

        df.loc[df.unit.str.contains("EUR/"), "value"] *= 1.11
        df.unit = df.unit.str.replace("EUR/", "USD/")

        return df

    def get_investment_year_data(df: pd.DataFrame, year: int) -> pd.DataFrame:
        return df[df.year == year].drop(columns="year")

    def calculate_capex(df: pd.DataFrame, discount_rate: float) -> pd.DataFrame:
        """Calcualtes capex based on annuity payments."""
        capex = df.copy().set_index(["technology", "parameter"])
        capex = capex.value.unstack().fillna(0)

        # n years should be
        # n.snapshot_weightings.loc[n.investment_periods[x]].objective.sum() / const.HOURS_PER_YEAR

        capex["capital_cost"] = (
            (
                calculate_annuity(
                    capex["lifetime"],
                    discount_rate,
                )
                + capex["FOM"] / 100
            )
            * capex["investment"]
            * 1
        )

        capex = capex["capital_cost"].dropna().to_frame(name="value")

        investment = df[df.parameter == "investment"].set_index("technology")

        assert len(capex) == len(investment)

        final = capex.reindex_like(investment)
        final["parameter"] = "capital_cost"
        final["unit"] = investment.unit
        final["source"] = investment.source
        final["further_description"] = investment.further_description

        return final

    bev = EfsTechnologyData(efs_tech_costs).get_data("Transportation")
    ice = EfsIceTransportationData(efs_icev_costs).get_data()
    builidng = EiaBuildingData(eia_tech_costs, dollar_year).get_data()

    df = pd.concat([bev, ice, builidng])
    df = get_investment_year_data(df, year)
    df = df.rename(columns={"further description": "further_description"})

    if additional_costs_csv:
        additional = pd.read_csv(additional_costs_csv)
        assert all(x in df.columns for x in additional.columns)
        df = pd.concat([df, additional]).reset_index(drop=True)

    df = correct_units(df)

    discount_rate = 0.05
    capex = calculate_capex(df, discount_rate)
    capex = capex.reset_index()[df.columns]

    final = pd.concat([df, capex])
    final["value"] = final.value.round(4)

    final = final.rename(columns={"technology": "pypsa-name"})

    return final


# Transmission cost assumptions are independent of ATB scenario / model case.
# TEPCC 2023; WACC & Lifetime from https://emp.lbl.gov/publications/improving-estimates-transmission
# Subsea: Purvins et al. (2018): https://doi.org/10.1016/j.jclepro.2018.03.095
TRANSMISSION_DATA = [
    {"pypsa-name": "HVAC overhead", "parameter": "capex_per_mw_km", "value": 1541},
    {
        "pypsa-name": "HVAC overhead",
        "parameter": "cost_recovery_period_years",
        "value": 60,
    },
    {"pypsa-name": "HVAC overhead", "parameter": "wacc_real", "value": 0.044},
    {"pypsa-name": "HVDC overhead", "parameter": "capex_per_mw_km", "value": 1026.53},
    {
        "pypsa-name": "HVDC overhead",
        "parameter": "cost_recovery_period_years",
        "value": 60,
    },
    {"pypsa-name": "HVDC overhead", "parameter": "wacc_real", "value": 0.044},
    {"pypsa-name": "HVDC submarine", "parameter": "capex_per_mw_km", "value": 504.141},
    {
        "pypsa-name": "HVDC submarine",
        "parameter": "cost_recovery_period_years",
        "value": 60,
    },
    {"pypsa-name": "HVDC submarine", "parameter": "wacc_real", "value": 0.044},
    {
        "pypsa-name": "HVDC inverter pair",
        "parameter": "capex_per_kw",
        "value": 173.730,
    },
    {
        "pypsa-name": "HVDC inverter pair",
        "parameter": "cost_recovery_period_years",
        "value": 60,
    },
    {"pypsa-name": "HVDC inverter pair", "parameter": "wacc_real", "value": 0.044},
]


# Technologies paying the ATB fuel cost of their scenario rather than an AEO price
ATB_FUEL_CARRIERS = ["nuclear", "SMR", "biomass"]

# Biomass power with 95% carbon capture: Case 8 of Sargent & Lundy for the EIA, Capital Cost
# and Performance Characteristic Estimates for Utility Scale Electric Power Generating
# Technologies (2024), a 50 MW bubbling fluidized bed burning wood chips with amine capture.
# https://www.eia.gov/analysis/studies/powerplants/capitalcost/pdf/capital_cost_AEO2025.pdf
BECCS_DOLLAR_YEAR = 2023
BECCS_DATA = {
    "capcost": 12631.0,  # USD/kW; with owner's costs, land and grid connection, without CO2 transport and storage
    "fom": 261.18,  # USD/kW-year
    "vom": 9.65,  # USD/MWh
    "heatrate": 19.965,  # MMBtu/MWh, HHV
}

# Retrofits of existing gas plants, as the ReEDS upgrades: repo_data/costs/reeds_gas_ccs_retrofit_costs.csv
# holds the default "atb22_1p2_moderate" column of ReEDS inputs/upgrades/upgrade_costs_ccs_gas.csv,
# in GAS_CCS_RETROFIT_DOLLAR_YEAR dollars; the hydrogen retrofits cost a share of the overnight capital cost of the gas plant
# (ReEDS inputs/scalars.csv cost_upgrade_gasct2h2ct and cost_upgrade_gascc2h2cc)
GAS_CCS_RETROFIT_DOLLAR_YEAR = 2004
H2_RETROFIT_COST_SHARES = {"OCHT": ("OCGT", 0.33), "CCHT": ("CCGT", 0.28)}

# repo_data/costs/hydrogen_costs.csv holds its costs in HYDROGEN_DOLLAR_YEAR dollars
HYDROGEN_DOLLAR_YEAR = 2023
HYDROGEN_COST_PARAMETERS = ["investment", "fixed-om", "variable-om"]

ATB_VALUE_COLS = [
    "cost_recovery_period_years",
    "capacity_factor",
    "capex_per_kw",
    "capex_overnight_per_kw",
    "capex_overnight_additional_per_kw",
    "capex_grid_connection_per_kw",
    "capex_construction_finance_factor",
    "fuel_cost_per_mwh",
    "heat_rate_mmbtu_per_mwh",
    "heat_rate_penalty",
    "levelized_cost_of_energy_per_mwh",
    "net_output_penalty",
    "opex_fixed_per_kw",
    "opex_variable_per_mwh",
    "wacc_real",
    "fixed_charge_rate",
]

# Carriers ATB publishes no financing for (no fixed charge rate and, for batteries, no
# WACC) borrow the WACC and project finance factor of an ATB technology that claims
# the same tax credit. Batteries claim the 48E ITC with its technology-neutral
# phase-down, which is how ATB treats geothermal; wind and solar lose theirs earlier.
FINANCE_PROXY = {f"{h}hr_battery_storage": "geothermal" for h in (2, 4, 6, 8, 10)}

# Rates keep more digits than the 3 decimals of every other cost parameter
RATE_PARAMETERS = ["capital_charge_rate", "fixed_charge_rate", "ptc_per_mwh", "itc_effective"]


def build_aeo_fuel_costs(api: str, tech_year: int, aeo_scenario: str, dollar_year: int) -> pd.DataFrame:
    """
    Loads AEO fuel cost data, applies tech mappings, returns long-format frame.

    The fuel costs are the AEO2026 electric power prices of the tech year (see
    ``eia.ProjectedFuelCost``) in $/MMBtu of the dollar year named in their
    unit, converted to $/MWh_th of the model's ``dollar_year``. Years outside
    the AEO years take the price of the nearest year.
    """
    rows = []
    for name, fuel in {"natural_gas": "gas", "coal": "coal", "distillate_fuel_oil": "oil"}.items():
        df = ProjectedFuelCost(fuel, "power", api, aeo_scenario).get_data()
        units = df.units.unique().tolist()
        if len(units) != 1:
            raise ValueError(f"AEO {fuel} prices mix units: {units}")
        source_year, unit = parse_unit_year(units[0])
        if unit != "$/MMBtu":
            raise ValueError(f"Expected AEO {fuel} prices in $/MMBtu, got {units[0]}")
        year = min(df.index, key=lambda x: abs(x - tech_year))
        if year != tech_year:
            logger.warning(f"No AEO2026 {fuel} price for {tech_year}; using {year}")
        rows.append(
            {
                "pypsa-name": name,
                "parameter": "fuel_cost_real_per_mwhth",
                "value": df.value.at[year] * deflator(source_year, dollar_year) * 3.412,
            },
        )
    aeo = pd.DataFrame(rows)

    tech_fuel_map = {
        "CCGT": "natural_gas",
        "OCGT": "natural_gas",
        "CCGT-95CCS": "natural_gas",
        "CCGT-97CCS": "natural_gas",
        "coal-95CCS": "coal",
        "coal-99CCS": "coal",
        "oil": "distillate_fuel_oil",
    }
    tech_fuels = pd.DataFrame(
        [
            {
                "pypsa-name": new_name,
                "parameter": "fuel_cost_real_per_mwhth",
                "value": aeo.loc[aeo["pypsa-name"] == source_name, "value"].values[0],
            }
            for new_name, source_name in tech_fuel_map.items()
        ],
    )
    return pd.concat([aeo, tech_fuels], ignore_index=True)


def complete_atb_slice(pudl_atb_year: pd.DataFrame, atb_scenario: str, atb_model_case: str) -> pd.DataFrame:
    """Rows of one (atb_scenario, model_case) slice, completed from its fallback case.

    Every carrier ATB covers in ``atb_scenario`` must end up in the slice: one left
    out would reach ``load_costs`` without capex and be zero-filled there. Returns an
    empty frame when ATB does not publish the case for this scenario at all.
    """
    in_scenario = pudl_atb_year[pudl_atb_year.scenario_atb == atb_scenario]
    sub = in_scenario[in_scenario.model_case_nrelatb == atb_model_case]
    if sub.empty:
        return sub

    fallback = ATB_MODEL_CASE_FALLBACK.get(atb_model_case)
    if fallback is not None:
        fill = in_scenario[
            (in_scenario.model_case_nrelatb == fallback) & ~in_scenario["pypsa-name"].isin(sub["pypsa-name"])
        ]
        if not fill.empty:
            logger.info(
                f"ATB {atb_scenario} / {atb_model_case} is not published for "
                f"{sorted(fill['pypsa-name'].unique())}; using {fallback}",
            )
            sub = pd.concat([sub, fill], ignore_index=True)

    missing = set(in_scenario["pypsa-name"]) - set(sub["pypsa-name"])
    if missing:
        raise ValueError(f"ATB {atb_scenario} / {atb_model_case} has no data for {sorted(missing)}")
    return sub


def build_hydrogen_turbines(pivot_atb: pd.DataFrame) -> list[pd.DataFrame]:
    """Hydrogen turbines (OCHT, CCHT) from their natural gas counterparts (OCGT, CCGT).

    Per ReEDS, H2-CT and H2-CC keep the heat rate and O&M of the gas plant at a 10%
    higher overnight capital cost. The grid connection and construction financing
    costs (``capex_construction_finance_factor``, USD/kW in the ATB) of the gas
    plant are added as they are.
    https://reeds-model.github.io/ReEDS/model_documentation.html#hydrogen

    The fuel is a drop-in at 20 USD/MMBtu, the ReEDS default for when hydrogen
    production is not modelled. With the H sector enabled, ``build_hydrogen``
    replaces the turbines by links drawing from the state hydrogen buses.
    """
    turbines = []
    for h2_carrier, gas_carrier in (("OCHT", "OCGT"), ("CCHT", "CCGT")):
        df = pivot_atb[pivot_atb["pypsa-name"] == gas_carrier].copy()
        df["pypsa-name"] = h2_carrier
        grid = df["capex_grid_connection_per_kw"].fillna(0)
        df["capex_overnight_per_kw"] *= 1.1
        df["capex_per_kw"] = df["capex_overnight_per_kw"] + grid + df["capex_construction_finance_factor"]
        df["fuel_cost_real_per_mwhth"] = 20 * 3.412  # 20 USD/MMBtu * 3.412 MMBtu/MWh_th
        df["co2_emissions"] = 0
        turbines.append(df)
    return turbines


def get_beccs_data(dollar_year: int) -> pd.Series:
    """``BECCS_DATA`` with its costs in US dollars of ``dollar_year``."""
    data = pd.Series(BECCS_DATA)
    costs = ["capcost", "fom", "vom"]
    data[costs] = to_dollars(data[costs], year=BECCS_DOLLAR_YEAR, to_year=dollar_year)
    return data


def build_beccs(pivot_atb: pd.DataFrame, beccs: pd.Series) -> pd.DataFrame:
    """
    Biomass power with 95% carbon capture (biomass-95CCS) from dedicated biomass power (ATB Biopower).

    It takes the capital cost, O&M and heat rate of ``get_beccs_data`` and the rest
    of the biomass plant: its fuel cost per MWh of biomass, WACC, fixed charge rate, lifetime,
    cost recovery period and construction financing. The capital cost is an overnight cost that already
    holds the grid connection. The construction financing cost
    (``capex_construction_finance_factor``, USD/kW in the ATB) keeps its share of
    the overnight and grid connection costs of biomass.
    Every MWh of biomass burnt removes ``constants.BECCS_CO2_REMOVAL`` of CO2.
    """
    df = pivot_atb[pivot_atb["pypsa-name"] == "biomass"].copy()
    if df.empty:
        return df
    df["pypsa-name"] = "biomass-95CCS"
    financing_share = df["capex_construction_finance_factor"] / (
        df["capex_overnight_per_kw"] + df["capex_grid_connection_per_kw"].fillna(0)
    )
    df["capex_overnight_per_kw"] = beccs.capcost
    df["capex_grid_connection_per_kw"] = 0.0
    df["capex_construction_finance_factor"] = financing_share * beccs.capcost
    df["capex_per_kw"] = df["capex_overnight_per_kw"] + df["capex_construction_finance_factor"]
    df["opex_fixed_per_kw"] = beccs.fom
    df["opex_variable_per_mwh"] = beccs.vom
    df["heat_rate_mmbtu_per_mwh"] = beccs.heatrate
    df["co2_emissions"] = -const.BECCS_CO2_REMOVAL
    # ATB figures of the biomass plant that do not hold for it
    df[["fuel_cost_per_mwh", "capacity_factor", "levelized_cost_of_energy_per_mwh", "ptc_per_mwh"]] = np.nan
    return df


def get_gas_ccs_retrofit_cost(gas_ccs_retrofit_costs: str, year: int, dollar_year: int) -> float:
    """
    ReEDS overnight cost of retrofitting carbon capture to a gas plant in ``year``, in USD/kW of ``dollar_year``.

    Linearly interpolated between the ReEDS years and held constant outside them.
    """
    df = pd.read_csv(gas_ccs_retrofit_costs, index_col="t").sort_index()
    cost = float(np.interp(year, df.index, df.capcost))
    return to_dollars(cost, year=GAS_CCS_RETROFIT_DOLLAR_YEAR, to_year=dollar_year)


def build_retrofits(pivot_atb: pd.DataFrame, ccs_retrofit_cost: float) -> pd.DataFrame:
    """
    Overnight cost of retrofitting an existing gas plant (``retrofit_capex_per_kw``, USD/kW).

    As the ReEDS upgrades (cost_upgrade in reeds/core/setup/b_inputs.gms), set on
    the technology retrofitted to: the hydrogen retrofits cost a share of the
    overnight cost of the new gas plant (``H2_RETROFIT_COST_SHARES``), the carbon
    capture retrofit ``ccs_retrofit_cost`` (``get_gas_ccs_retrofit_cost``).

    ReEDS has no separate heat rate or O&M for retrofitted carbon capture: it
    uses those of the new CCS plant (Gas-CC-CCS_mod) at the lower capture rate of
    upgrades (GSw_CCS_Rate_Upgrade_mod). CCGT-90CCS is therefore a copy of
    CCGT-95CCS.
    """
    ccs = pivot_atb[pivot_atb["pypsa-name"] == "CCGT-95CCS"].assign(**{"pypsa-name": "CCGT-90CCS"})
    pivot_atb = pd.concat([pivot_atb, ccs], ignore_index=True)
    overnight = pivot_atb.set_index("pypsa-name").capex_overnight_per_kw
    cost = {target: share * overnight[source] for target, (source, share) in H2_RETROFIT_COST_SHARES.items()}
    cost["CCGT-90CCS"] = ccs_retrofit_cost
    pivot_atb["retrofit_capex_per_kw"] = pivot_atb["pypsa-name"].map(cost)
    return pivot_atb


def get_hydrogen_costs(hydrogen_costs: str, year: int, dollar_year: int) -> pd.DataFrame:
    """Hydrogen supply chain costs for one cost year, in the long format of the tech costs.

    ``hydrogen_costs`` holds values in model units (HHV), with its costs in
    ``HYDROGEN_DOLLAR_YEAR`` dollars, which are converted to ``dollar_year``.
    Year dependent parameters are linearly interpolated to ``year`` (and held
    constant outside the years given); the investment is annualized with the
    technology's discount rate and lifetime, plus fixed O&M.
    """
    df = pd.read_csv(hydrogen_costs)
    is_cost = df["parameter"].isin(HYDROGEN_COST_PARAMETERS)
    df.loc[is_cost, "value"] = to_dollars(df.loc[is_cost, "value"], year=HYDROGEN_DOLLAR_YEAR, to_year=dollar_year)

    def interpolate(group: pd.DataFrame) -> float:
        if group.year.isna().all():
            return group.value.iloc[0]
        group = group.sort_values("year")
        return float(np.interp(year, group.year, group.value))

    data = df.groupby(["technology", "parameter"])[["year", "value"]].apply(interpolate).unstack("parameter")

    r = data["discount-rate"]
    none = pd.Series(0.0, index=data.index)
    replacement = data.get("stack-replacement", none).fillna(0)
    replacement_year = data.get("stack-replacement-year", none).fillna(0)
    investment = data["investment"] * (1 + replacement / (1 + r) ** replacement_year)
    data["annualized_capex_fom"] = calculate_annuity(data["lifetime"], r) * investment + data["fixed-om"]

    result = data.rename_axis(index="pypsa-name", columns=None).reset_index()
    result = result.melt(id_vars="pypsa-name", var_name="parameter", value_name="value").dropna(subset="value")
    result["atb_scenario"] = pd.NA
    result["atb_model_case"] = pd.NA
    return result.reset_index(drop=True)


def levelized_ptc(atb: pd.DataFrame) -> pd.Series:
    """
    Production tax credit per MWh, levelized over the cost recovery period, of each ATB row.

    ATB folds the PTC into the LCOE only, as a levelized deduction:
    ``LCOE = (FCR * capex + FOM) / (HOURS_PER_YEAR * CF) + VOM + fuel - PTC``. Solving that for
    the PTC recovers the credit of the commercial operation year and the case, which is
    zero once the credit has expired. Rows whose ``model_tax_credit_case_nrelatb``
    names no PTC (the ITC carriers and every case without tax credits) get zero.
    Real USD/MWh of the ATB dollar year.
    """
    ptc = (
        (atb["fixed_charge_rate"] * atb["capex_per_kw"] + atb["opex_fixed_per_kw"])
        * 1e3
        / (const.HOURS_PER_YEAR * atb["capacity_factor"])
    )
    ptc = (
        ptc
        + atb["opex_variable_per_mwh"].fillna(0)
        + atb["fuel_cost_per_mwh"].fillna(0)
        - atb["levelized_cost_of_energy_per_mwh"]
    )
    label = atb.get("model_tax_credit_case_nrelatb", pd.Series(pd.NA, index=atb.index))
    claims_ptc = label.fillna("").str.contains("PTC")
    return ptc.clip(lower=0).where(claims_ptc, 0.0)


def project_finance_factor(atb: pd.DataFrame) -> pd.Series:
    """ATB project finance factor: the fixed charge rate over the capital recovery factor of the WACC.

    It holds the taxes, depreciation and ITC of ATB's financing, the WACC aside.
    """
    return atb["fixed_charge_rate"] / calculate_annuity(atb["cost_recovery_period_years"], atb["wacc_real"])


def implied_itc(atb: pd.DataFrame, base: pd.DataFrame | None) -> pd.Series:
    """
    Effective ITC each ATB row holds: the share of its capital charge the credit pays back.

    ``base`` holds the rows of the matching case without tax credits (``R&D`` for
    ``R&D + TC``). A ``+ TC`` case changes the WACC of every technology as well, so
    the credit is read off the project finance factor, which leaves the WACC out:
    ``1 - factor / factor(base)``. Rows whose ``model_tax_credit_case_nrelatb`` names
    no ITC, and every row without ``base``, hold none.
    """
    if base is None or base.empty:
        return pd.Series(0.0, index=atb.index)
    base_factor = project_finance_factor(base).groupby(base["pypsa-name"]).last()
    itc = 1 - project_finance_factor(atb) / atb["pypsa-name"].map(base_factor)
    label = atb.get("model_tax_credit_case_nrelatb", pd.Series(pd.NA, index=atb.index))
    claims_itc = label.fillna("").str.contains("ITC")
    return itc.clip(lower=0, upper=1).where(claims_itc, 0.0).fillna(0.0)


def apply_finance_proxies(pivot_atb: pd.DataFrame) -> pd.DataFrame:
    """
    Give each ``FINANCE_PROXY`` carrier the WACC and project finance factor of its proxy.

    The project finance factor (fixed charge rate over capital recovery factor) holds
    the taxes, depreciation and tax credit of ATB's financing and does not depend on
    the cost recovery period, so the carrier's fixed charge rate is the capital
    recovery factor of its own cost recovery period at the proxy's WACC times the
    proxy's project finance factor.
    """
    pivot_atb = pivot_atb.set_index("pypsa-name")
    for carrier, proxy in FINANCE_PROXY.items():
        if carrier not in pivot_atb.index:
            continue
        if proxy not in pivot_atb.index or pd.isna(pivot_atb.at[proxy, "fixed_charge_rate"]):
            logger.warning(f"No ATB fixed charge rate of {proxy}; {carrier} is annualized at its WACC alone")
            continue
        wacc = pivot_atb.at[proxy, "wacc_real"]
        finance_factor = pivot_atb.at[proxy, "fixed_charge_rate"] / calculate_annuity(
            pivot_atb.at[proxy, "cost_recovery_period_years"],
            wacc,
        )
        pivot_atb.at[carrier, "wacc_real"] = wacc
        pivot_atb.at[carrier, "fixed_charge_rate"] = (
            calculate_annuity(pivot_atb.at[carrier, "cost_recovery_period_years"], wacc) * finance_factor
        )
        if "itc_effective" in pivot_atb.columns:
            # the finance factor carries the proxy's ITC
            pivot_atb.at[carrier, "itc_effective"] = pivot_atb.at[proxy, "itc_effective"]
    return pivot_atb.reset_index()


#: First projection year ATB publishes the floating offshore wind classes for
OFFWIND_FLOATING_FIRST_YEAR = 2030

# Financing of an ATB row: published per technology, so the same for fixed-bottom
# and floating offshore wind, together with the tax credit the row claims
ATB_FINANCE_COLS = ["wacc_real", "fixed_charge_rate", "model_tax_credit_case_nrelatb"]


def offwind_floating_before_first_year(pudl_atb: pd.DataFrame, tech_year: int) -> pd.DataFrame:
    """
    ATB rows of ``offwind_floating`` for a cost year ATB has no floating classes for.

    Cost and performance are those of the first year ATB publishes
    (``OFFWIND_FLOATING_FIRST_YEAR``). The financing is that of ``tech_year``, taken
    from fixed-bottom ``offwind`` of the same scenario and case: the WACC, the fixed
    charge rate and the tax credit label. The financing of the first published year
    would price a plant built in ``tech_year`` without the ITC that fixed-bottom
    offshore wind gets in that year. A scenario and case with no ``offwind`` row in
    ``tech_year`` keeps the financing of the first published year.
    """
    floating = pudl_atb[
        (pudl_atb["pypsa-name"] == "offwind_floating") & (pudl_atb.projection_year == OFFWIND_FLOATING_FIRST_YEAR)
    ].copy()
    fixed = pudl_atb[(pudl_atb["pypsa-name"] == "offwind") & (pudl_atb.projection_year == tech_year)]
    keys = ["scenario_atb", "model_case_nrelatb", "cost_recovery_period_years"]
    finance_cols = [col for col in ATB_FINANCE_COLS if col in pudl_atb.columns]
    finance = fixed.drop_duplicates(keys).set_index(keys)[finance_cols]

    slices = pd.MultiIndex.from_frame(floating[keys])
    has_fixed = slices.isin(finance.index)
    for col in finance_cols:
        floating[col] = floating[col].where(~has_fixed, finance[col].reindex(slices).to_numpy())
    return floating


def capital_charge_rate(pivot_atb: pd.DataFrame) -> pd.Series:
    """
    Share of capex charged per year: the ATB fixed charge rate, else the capital recovery factor.

    The fixed charge rate is ATB's capital recovery factor times its project finance
    factor, so it carries the taxes, depreciation and, in the ``+ TC`` cases, the ITC of
    the commercial operation year with the tax-equity financing that comes with it.
    Rows ATB publishes no fixed charge rate for (AEO-fuelled thermal plants and the
    hydrogen turbines and retrofits derived from them, transmission) fall back to the
    capital recovery factor of their WACC.
    """
    crf = calculate_annuity(pivot_atb["cost_recovery_period_years"], pivot_atb["wacc_real"])
    return pivot_atb["fixed_charge_rate"].fillna(crf)


def process_atb_scenario(
    pudl_atb_sub: pd.DataFrame,
    aeo: pd.DataFrame,
    beccs: pd.Series | None = None,
    ccs_retrofit_cost: float | None = None,
    base_sub: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Run the full cost pipeline for one (atb_scenario, model_case) slice.

    Concatenates static data (emissions, transmission, lifetime, AEO fuels), takes the
    ATB fuel costs of nuclear, SMR and biomass, derives biomass-95CCS from ``beccs``
    (``get_beccs_data``) if given, pivots,
    derives the hydrogen turbines, the retrofit costs of existing gas plants if
    ``ccs_retrofit_cost`` (``get_gas_ccs_retrofit_cost``) is given, marginal cost,
    annualized capex etc., and returns a long-form
    DataFrame with columns [pypsa-name, parameter, value] for this scenario+case.

    Capex is annualized at ``capital_charge_rate``, so the ITC of a ``+ TC`` case lowers
    the capital cost of the carriers that claim it, and ``ptc_per_mwh`` holds the
    levelized PTC (``levelized_ptc``) that ``add_extra_components`` takes off the
    marginal cost of new builds. ``itc_effective`` holds the ITC in that rate
    (``implied_itc``, against ``base_sub``, the rows of the case without tax credits),
    which an explicit ``costs: itc_modifier`` replaces (``tax_credits``).
    """
    pudl_atb_sub = pudl_atb_sub.assign(
        ptc_per_mwh=levelized_ptc(pudl_atb_sub),
        itc_effective=implied_itc(pudl_atb_sub, base_sub),
    )
    pudl_atb = pudl_atb_sub.melt(
        id_vars="pypsa-name",
        value_vars=[*ATB_VALUE_COLS, "ptc_per_mwh", "itc_effective"],
        var_name="parameter",
        value_name="value",
    )

    pudl_atb = pd.concat(
        [
            pudl_atb,
            pd.DataFrame(EMISSIONS_DATA),
            pd.DataFrame(TRANSMISSION_DATA),
            pd.DataFrame(LIFETIME_DATA),
        ],
        ignore_index=True,
    )
    pudl_atb = pudl_atb.drop_duplicates(
        subset=["pypsa-name", "parameter"],
        keep="last",
    )

    pudl_atb = pd.concat([pudl_atb, aeo], ignore_index=True)

    pivot_atb = pudl_atb.pivot(
        index="pypsa-name",
        columns="parameter",
        values="value",
    ).reset_index()

    # ATB fuel costs are per MWh of electricity
    atb_fuel = pivot_atb["pypsa-name"].isin(ATB_FUEL_CARRIERS)
    pivot_atb.loc[atb_fuel, "fuel_cost_real_per_mwhth"] = (
        pivot_atb.loc[atb_fuel, "fuel_cost_per_mwh"] * 3.412 / pivot_atb.loc[atb_fuel, "heat_rate_mmbtu_per_mwh"]
    )

    if beccs is not None:
        pivot_atb = pd.concat([pivot_atb, build_beccs(pivot_atb, beccs)], ignore_index=True)

    pivot_atb = pd.concat([pivot_atb, *build_hydrogen_turbines(pivot_atb)], ignore_index=True)
    if ccs_retrofit_cost is not None:
        pivot_atb = build_retrofits(pivot_atb, ccs_retrofit_cost)

    pivot_atb["efficiency"] = 3.412 / pivot_atb["heat_rate_mmbtu_per_mwh"]
    pivot_atb["fuel_cost"] = pivot_atb["fuel_cost_real_per_mwhth"] / pivot_atb["efficiency"]
    pivot_atb["marginal_cost"] = pivot_atb["opex_variable_per_mwh"] + pivot_atb["fuel_cost"]

    batteries = pivot_atb["pypsa-name"].str.endswith("hr_battery_storage")
    pivot_atb.loc[batteries, "efficiency"] = 0.85  # 2023 ATB

    # Battery WACC and fixed charge rate from FINANCE_PROXY
    pivot_atb = apply_finance_proxies(pivot_atb)
    pivot_atb["capital_charge_rate"] = capital_charge_rate(pivot_atb)

    pivot_atb["annualized_capex_per_mw"] = pivot_atb["capital_charge_rate"] * pivot_atb["capex_per_kw"] * 1e3

    pivot_atb["annualized_capex_per_mw_km"] = pivot_atb["capital_charge_rate"] * pivot_atb["capex_per_mw_km"]

    # Grid interconnection costs per MW-KM
    # Land-based: 1 mile of spur line; offshore: 30 km of subsea cable
    pivot_atb["capex_grid_connection_per_kw_km"] = pivot_atb["capex_grid_connection_per_kw"] / 1.609
    pivot_atb.loc[
        pivot_atb["pypsa-name"].str.contains("offshore"),
        "capex_grid_connection_per_kw_km",
    ] = pivot_atb["capex_grid_connection_per_kw"] / 30

    pivot_atb["annualized_connection_capex_per_mw_km"] = (
        pivot_atb["capital_charge_rate"] * pivot_atb["capex_grid_connection_per_kw_km"]
    )

    pivot_atb["annualized_capex_fom"] = pivot_atb["annualized_capex_per_mw"] + (pivot_atb["opex_fixed_per_kw"] * 1e3)
    result = pivot_atb.melt(
        id_vars=["pypsa-name"],
        value_vars=pivot_atb.columns.difference(["pypsa-name"]),
        var_name="parameter",
        value_name="value",
    )
    result = result.reset_index(drop=True)
    rates = result["parameter"].isin(RATE_PARAMETERS)
    result["value"] = result["value"].round(3).where(~rates, result["value"].round(6))
    return result


if __name__ == "__main__":
    if "snakemake" not in globals():
        from _helpers import mock_snakemake

        snakemake = mock_snakemake("build_cost_data", year=2030)
        rootpath = ".."
    else:
        rootpath = "."

    aeo_params = snakemake.params.aeo or {}
    dollar_year = dollar_year_from_config(snakemake.config)

    tech_year = snakemake.wildcards.year
    if int(tech_year) < 2024:
        logger.warning(
            "Minimum cost year supported is 2024, using 2024 expansion costs.",
        )
    years = range(2024, 2051)
    tech_year = min(years, key=lambda x: abs(x - int(tech_year)))

    # Path to parquet files
    parquet_path = snakemake.params.pudl_path

    # Import PUDLs ATB data
    pudl_atb = load_pudl_atb_data(parquet_path)

    # Allow config to override the ATB resource class used for onwind
    # (e.g. "Class10" to use Technology 4 low-wind-speed turbine costs)
    atb_mapper = {k: dict(v) for k, v in const.ATB_TECH_MAPPER.items()}
    onwind_class = snakemake.params.get("onwind_atb_class", None)
    if onwind_class:
        logger.info(f"Overriding onwind ATB class: {atb_mapper['onwind']['techdetail']} → {onwind_class}")
        atb_mapper["onwind"]["techdetail"] = onwind_class
        atb_mapper["onwind"]["display_name"] = f"Land-Based Wind - {onwind_class}"

    pudl_atb["pypsa-name"] = pudl_atb.apply(
        match_technology,
        axis=1,
        tech_dict=atb_mapper,
    )
    pudl_atb = pudl_atb[pudl_atb["pypsa-name"].notnull()]

    # Group by pypsa-name and filter for correct cost recovery period
    pudl_atb = (
        pudl_atb.groupby("pypsa-name")[pudl_atb.columns]
        .apply(
            lambda x: x[x["cost_recovery_period_years"] == atb_mapper[x.name].get("crp", 30)],
        )
        .reset_index(drop=True)
    )

    # Filter to the requested projection year (with 2030 fallback for offwind_floating)
    pudl_atb_filt = pudl_atb[pudl_atb.projection_year == tech_year]
    if tech_year < OFFWIND_FLOATING_FIRST_YEAR:
        logger.warning(
            "Using 2030 ATB cost and performance for offwind_floating, with the "
            f"{tech_year} financing of offwind; earlier data not available.",
        )
        pudl_atb_year = pd.concat(
            [pudl_atb_filt, offwind_floating_before_first_year(pudl_atb, tech_year)],
            ignore_index=True,
        )
    else:
        pudl_atb_year = pudl_atb_filt

    # Build AEO fuel cost data once — independent of ATB scenario / case
    aeo = build_aeo_fuel_costs(
        snakemake.params.eia_api,
        tech_year,
        aeo_params.get("scenario", "reference"),
        dollar_year,
    )

    # BECCS costs and performance, independent of ATB scenario / case
    beccs = get_beccs_data(dollar_year)
    ccs_retrofit_cost = get_gas_ccs_retrofit_cost(
        snakemake.input.gas_ccs_retrofit_costs,
        tech_year,
        dollar_year,
    )

    # Iterate over every (atb_scenario, model_case) so that the final CSV holds
    # the entire ATB scenario grid; downstream selects the correct slice via
    # `costs.atb.scenario`/`model_case` (with optional per-carrier overrides).
    scenarios = pudl_atb_year.scenario_atb.dropna().unique()
    cases = pudl_atb_year.model_case_nrelatb.dropna().unique()
    logger.info(
        f"Building costs for {len(scenarios)} scenarios x {len(cases)} model cases "
        f"= {len(scenarios) * len(cases)} ATB combinations",
    )

    scenario_results = []
    for atb_scenario in scenarios:
        for atb_model_case in cases:
            sub = complete_atb_slice(pudl_atb_year, atb_scenario, atb_model_case)
            if sub.empty:
                continue
            base_case = base_model_case(atb_model_case)
            base_sub = (
                complete_atb_slice(pudl_atb_year, atb_scenario, base_case) if base_case != atb_model_case else None
            )
            result = process_atb_scenario(sub, aeo, beccs, ccs_retrofit_cost=ccs_retrofit_cost, base_sub=base_sub)
            result["atb_scenario"] = atb_scenario
            result["atb_model_case"] = atb_model_case
            scenario_results.append(result)

    pudl_atb = pd.concat(scenario_results, ignore_index=True)

    # EGS costs do not vary with ATB scenario; tag as NA so the loader applies them universally
    egs_costs = pd.read_csv(snakemake.input.egs_costs)
    egs_costs = egs_costs.query("investment_horizon == @tech_year").drop(
        columns="investment_horizon",
    )
    egs_costs["atb_scenario"] = pd.NA
    egs_costs["atb_model_case"] = pd.NA
    pudl_atb = pd.concat([pudl_atb, egs_costs], ignore_index=True)

    # Hydrogen supply chain costs do not vary with ATB scenario either
    hydrogen_costs = get_hydrogen_costs(snakemake.input.hydrogen_costs, tech_year, dollar_year)
    pudl_atb = pd.concat([pudl_atb, hydrogen_costs], ignore_index=True)

    pudl_atb.to_csv(snakemake.output.tech_costs, index=False)

    # sector costs
    sector_costs = get_sector_costs(
        snakemake.input.efs_tech_costs,
        snakemake.input.efs_icev_costs,
        snakemake.input.eia_tech_costs,
        tech_year,
        dollar_year,
        snakemake.input.additional_costs,
    )
    sector_costs.to_csv(snakemake.output.sector_costs, index=False)
