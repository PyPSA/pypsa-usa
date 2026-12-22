"""Module for holding global constant values."""

from enum import Enum

###########################################
# Constants for GIS Coordinate Reference Systems
###########################################


MEASUREMENT_CRS = "EPSG:5070"
GPS_CRS = "EPSG:4326"

#: Earth radius for great-circle distances on lon/lat coordinates, as in ``pypsa.geo.haversine``.
EARTH_RADIUS_KM = 6371.0

###################
# General Constants
###################

# number of hours in a non-leap year
HOURS_PER_YEAR = 8760

###########################################
# Renewable resource datasets (renewable.dataset)
###########################################
# Read at parse time by the rule files, so keep this module free of heavy imports.

#: Sources of wind/solar capacity factors accepted by ``renewable.dataset``.
RENEWABLE_DATASETS = ("atlite", "godeeep", "reeds")

#: Weather years published in the NREL ReEDS hourly wind/solar capacity-factor
#: tables (``cf_profile_<year>`` blocks; 2014-2015 are not published).
#: ``renewable.dataset: reeds`` only works for these years.
REEDS_VRE_WEATHER_YEARS = (2007, 2008, 2009, 2010, 2011, 2012, 2013, 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023)

#: Technologies ReEDS supply curves cover (the offshore curve serves both
#: fixed-bottom and floating wind).
REEDS_VRE_CARRIERS = ("onwind", "solar", "offwind", "offwind_floating")

#: ArcGIS feature layer of the HIFLD "Electric Power Transmission Lines" layer that
#: ``rule retrieve_hifld_transmission_lines`` downloads: Esri's public archive of the
#: last HIFLD Open version (data updated 2024-09-30, 94,619 records). HIFLD Open
#: itself was shut down on 2025-08-26.
HIFLD_TRANSMISSION_LINES_URL = (
    "https://services2.arcgis.com/FiaPA4ga0iQKduv3/arcgis/rest/services/"
    "US_Electric_Power_Transmission_Lines/FeatureServer/0"
)

#: reV land-access scenarios ReEDS publishes a supply curve and CF table for; the
#: same scenarios ``renewable_land_access`` selects.
REEDS_LAND_ACCESS = ("reference", "limited", "open")

#: Zenodo record of each ReEDS VRE resource (one file per land-access scenario).
REEDS_VRE_RECORDS = {
    "onwind": "18827074",
    "solar": "18826700",
    "offwind": "18826680",
}

#: File names inside each ReEDS VRE record (``sc`` supply curve, ``cf`` hourly
#: capacity factors, ``sitemap`` site coordinates). Fixed-bottom and floating
#: offshore wind share the ``offwind`` curve.
REEDS_VRE_FILES = {
    "onwind": {"sc": "sc_wind-ons_{access}.csv", "cf": "cf_wind-ons_{access}.h5", "sitemap": "sitemap.csv"},
    "solar": {"sc": "sc_upv_{access}.csv", "cf": "cf_upv_{access}.h5", "sitemap": "sitemap.csv"},
    "offwind": {"sc": "sc_wind-ofs_{access}.csv", "cf": "cf_wind-ofs_{access}.h5", "sitemap": "sitemap_offshore.csv"},
}

#: ReEDS ``cf_profile_<year>`` values are stored as integers x 1e4.
REEDS_CF_SCALE = 1e-4

#: ReEDS UPV profiles are MW_AC (grid) per MW_DC (array); the supply-curve
#: capacity, its ``cf`` column and the ATB capex are per MW_AC. Site profiles are
#: multiplied by this inverter loading ratio and clipped at 1. Checked against
#: the published data: raw profiles peak at 0.746 = 1/1.34, and the scaled site
#: means match the supply-curve ``cf`` (median ratio 0.998).
REEDS_SOLAR_INVERTER_LOADING_RATIO = 1.34

#: Depth (m) dividing ReEDS's shared offshore curve into fixed and floating sites
#: when the technology config sets no depth bound.
REEDS_DEFAULT_FLOATING_DEPTH_M = 60.0

#: Columns of the ReEDS interconnection tables summed into the per-site
#: interconnection cost of each technology: spur line and point of
#: interconnection, plus the export cable offshore. Offshore takes the radial
#: export option, which assumes no meshed offshore grid.
REEDS_INTERCONNECTION_COST_FIELDS = {
    "onwind": ["cost_spur_usd_per_mw", "cost_poi_usd_per_mw"],
    "solar": ["cost_spur_usd_per_mw", "cost_poi_usd_per_mw"],
    "offwind": ["cost_spur_usd_per_mw", "cost_poi_usd_per_mw", "cost_export_usd_per_mw|radial"],
    "offwind_floating": ["cost_spur_usd_per_mw", "cost_poi_usd_per_mw", "cost_export_usd_per_mw|radial"],
}

#: Network-reinforcement column of the ReEDS interconnection tables: reV's
#: estimate of upgrading the existing network between the point of
#: interconnection and a load centre. It stands in for transmission a zonal
#: model cannot see; ReEDS drops it at county resolution, where that
#: transmission is an explicit investment. Added to the fields above where
#: ``costs: regional: renewable_interconnection_costs: reinforcement_component``
#: resolves to true (``regional_cost.resolve_interconnection_reinforcement``).
REEDS_INTERCONNECTION_REINFORCEMENT_FIELD = "cost_reinforcement_usd_per_mw"

#: Profile variable and Generator column holding the ReEDS interconnection cost of
#: wind/solar: overnight USD per MW in ``costs: dollar_year``, capacity-weighted
#: per bus. NaN where no ReEDS site falls in the bus region. On a generator that
#: clustering merged it is the mean over the whole capacity, with the members that
#: have no site counted as zero; :data:`RENEWABLE_INTERCONNECTION_SHARE_COL` says
#: how much of the capacity it covers.
RENEWABLE_INTERCONNECTION_COL = "interconnection_capex_per_mw"

#: Generator column: share of the capacity that carries a ReEDS interconnection
#: cost. 1 or 0 per bus, in between once clustering merges generators with and
#: without a ReEDS site. Only that share swaps the ATB grid connection for the
#: ReEDS cost; the rest keeps the ATB cost.
RENEWABLE_INTERCONNECTION_SHARE_COL = "interconnection_share"

#: Generator column holding the ReEDS county overnight-capex multiplier (``1 + x``)
#: ``add_electricity`` priced the generator with; a carrier's generators either all
#: carry it or none do. Clustering takes its capacity-weighted mean over the merged
#: generators, so ``add_extra_components`` prices every vintage with the multiplier
#: ``capital_cost`` already holds.
REGIONAL_MULTIPLIER_COL = "regional_capex_multiplier"

#: pypsa clustering strategy of the generator columns that regional capital costs
#: are rebuilt from: the one pypsa applies to ``capital_cost``, which is linear in
#: each of them, so the merged ``capital_cost`` and these columns stay consistent.
#: The weighted sum skips NaN, i.e. counts a member without a value as zero, which
#: is why the interconnection cost needs its share column. Without a strategy
#: pypsa's default "consense" raises when merged generators differ.
GENERATOR_CAPEX_STRATEGIES = {
    RENEWABLE_INTERCONNECTION_COL: "capacity_weighted_average",
    RENEWABLE_INTERCONNECTION_SHARE_COL: "capacity_weighted_average",
    REGIONAL_MULTIPLIER_COL: "capacity_weighted_average",
}

#: pypsa clustering strategy of the StorageUnit vintage. pypsa's one-port default
#: gives a merged unit build_year 0 and lifetime inf, so it would never retire.
STORAGE_UNIT_VINTAGE_STRATEGIES = {
    "build_year": "capacity_weighted_average",
    "lifetime": "capacity_weighted_average",
}

# energy content of natural gas
# Assumes national averages for the conversion
# https://www.eia.gov/naturalgas/monthly/pdf/table_25.pdf
# (1036 BTU / CF) * (0.293 Wh / 1 BTU) * (1 MWh / 1,000,000 Wh) * (1,000,000 CF / 1 MMCF) = 303.5 MWh / MMCF

NG_MWH_2_MMCF = 303.5  # MWh / MMCF

# $/MMBtu * (1 MMBtu / 0.293 MWh) = $/MWh_thermal
NG_Dol_MMBTU_2_MWH = 3.4129

# CO2 removed by biomass power with 95% carbon capture (biomass-95CCS) per MWh of biomass:
# Sargent & Lundy for the EIA (2024), Case 8, captures 95% of a base CO2 rate of 206 lb/MMBtu
# (40 CFR 98 Subpart C, Table C-1); the biogenic CO2 burnt is taken up again by the feedstock
BECCS_CO2_REMOVAL = 206 * 0.95 * 0.45359237 / 1000 * 3.412  # tCO2/MWh_th

# underground gas storage charge (injection) capacity as a share of its discharge
# (withdrawal) capacity. EIA-191 reports only the maximum daily delivery, so the
# injection rate is scaled from it by the ratio of the largest weekly net injection
# (132 Bcf) to the largest weekly net withdrawal (359 Bcf) in the Lower 48 storage
# history: https://www.eia.gov/dnav/ng/hist/nw2_epg0_swo_r48_bcfw.htm
NG_STORAGE_CHARGE_DISCHARGE_RATIO = 132 / 359

# technologies existing gas plants can be retrofitted to (electricity: retrofit),
# and the technology of the plants they are retrofitted from
RETROFITS = {"OCHT": "OCGT", "CCHT": "CCGT", "CCGT-90CCS": "CCGT"}

# Prime mover of the temperature-dependent forced outage curve
# (conventional: ambient_derate, Murphy et al. 2019) each generator carrier takes,
# following primemover2techgroup of ReEDS reeds/input_processing/outage_rates.py:
# GAS_CC -> combined_cycle, GAS_CT and H2_COMBUSTION (H2-CT and H2-CC) ->
# combustion_turbine, OGS -> diesel, COAL and BIO -> steam, NUCLEAR (with
# Nuclear-SMR) -> nuclear. Carriers left out keep their p_max_pu: hydro (its
# p_max_pu is the inflow profile), geothermal and EGS (no curve), renewables.
AMBIENT_DERATE_PRIME_MOVER = {
    "CCGT": "combined_cycle",
    "CCGT-90CCS": "combined_cycle",
    "CCGT-95CCS": "combined_cycle",
    "CCGT-97CCS": "combined_cycle",
    "OCGT": "combustion_turbine",
    "OCHT": "combustion_turbine",
    "CCHT": "combustion_turbine",  # ReEDS puts H2-CC with the hydrogen turbines
    "oil": "diesel",
    "coal": "steam",
    "coal-95CCS": "steam",
    "coal-99CCS": "steam",
    "biomass": "steam",
    "biomass-95CCS": "steam",
    "waste": "steam",
    "nuclear": "nuclear",
    "SMR": "nuclear",  # small modular reactor
}

# ReEDS caps the extrapolated forced outage rate at 0.4, the 60 % capacity credit
# PJM gives gas combustion turbines
AMBIENT_DERATE_MAX_FORCED_OUTAGE = 0.4

LBS_TON = 2000  # lbs/ short ton
COAL_BTU_LB = 9396  # BTU/lb - EIA US AVERAGE TODO: differentiate between coal types
MMBTU_MWHthemal = 3.4129  # MMBTU to MWh_thermal
COAL_dol_ton_2_MWHthermal = LBS_TON**-1 * COAL_BTU_LB * 1000**-1 * MMBTU_MWHthemal  # $/ton * ton/BTU * BTU/MWh_thermal

# (TBTU) (1e6 MMBTU / TBTU) (MWh / MMBTU)
TBTU_2_MWH = 1e6 * (1 / MMBTU_MWHthemal)

# name suffixes of the two links that model one bidirectional connection,
# optionally followed by a vintage: `<name>_fwd` / `<name>_rev_2040`
FWD_SUFFIX = "_fwd"
REV_SUFFIX = "_rev"


###############################
# Constants for Region Mappings
###############################

# Extract only the continental united states
STATES_TO_REMOVE = [
    "Hawaii",
    "Alaska",
    "Commonwealth of the Northern Mariana Islands",
    "United States Virgin Islands",
    "Guam",
    "Puerto Rico",
    "American Samoa",
]

NERC_REGION_MAPPER = {
    "WECC": "western",
    "TRE": "texas",
    "SERC": "eastern",
    "RFC": "eastern",
    "NPCC": "eastern",
    "MRO": "eastern",
}

EIA_930_REGION_MAPPER = {
    "CAL": "western",
    "CAR": "eastern",
    "CENT": "eastern",
    "FLA": "eastern",
    "MIDA": "eastern",
    "MIDW": "eastern",
    "NW": "western",
    "NE": "eastern",
    "NY": "eastern",
    "SE": "eastern",
    "SW": "western",
    "TEN": "eastern",
    "TEX": "texas",
}

EIA_BA_2_REGION = {
    "AEC": "SE",
    "AECI": "MIDW",
    "AVA": "NW",
    "AVRN": "NW",
    "AZPS": "SW",
    "BANC": "CAL",
    "BPAT": "NW",
    "CHPD": "NW",
    "CISO": "CAL",
    "CPLE": "CAR",
    "CPLW": "CAR",
    "DEAA": "SW",
    "DOPD": "NW",
    "DUK": "CAR",
    "EEI": "MIDW",
    "EPE": "SW",
    "ERCO": "TEX",
    "FMPP": "FLA",
    "FPC": "FLA",
    "FPL": "FLA",
    "GCPD": "NW",
    "GRID": "NW",
    "GRIF": "SW",
    "GVL": "FLA",
    "GWA": "NW",
    "HGMA": "SW",
    "HST": "FLA",
    "IID": "CAL",
    "IPCO": "NW",
    "ISNE": "NE",
    "JEA": "FLA",
    "LDWP": "CAL",
    "LGEE": "MIDW",
    "MISO": "MIDW",
    "NEVP": "NW",
    "NSB": "FLA",
    "NWMT": "NW",
    "NYIS": "NY",
    "PACE": "NW",
    "PACW": "NW",
    "PGE": "NW",
    "PJM": "MIDA",
    "PNM": "SW",
    "PSCO": "NW",
    "PSEI": "NW",
    "SC": "CAR",
    "SCEG": "CAR",
    "SCL": "NW",
    "SEC": "FLA",
    "SEPA": "SE",
    "SOCO": "SE",
    "SPA": "CENT",
    "SRP": "SW",
    "SWPP": "CENT",
    "TAL": "FLA",
    "TEC": "FLA",
    "TEPC": "SW",
    "TIDC": "CAL",
    "TPWR": "NW",
    "TVA": "TEN",
    "WACM": "NW",
    "WALC": "SW",
    "WAUW": "NW",
    "WWA": "NW",
    "YAD": "CAR",
}

STATES_INTERCONNECT_MAPPER = {
    "AL": "eastern",
    "AK": None,
    "AZ": "western",
    "AR": "eastern",
    "AS": None,
    "CA": "western",
    "CO": "western",
    "CT": "eastern",
    "DE": "eastern",
    "DC": "eastern",
    "FL": "eastern",
    "GA": "eastern",
    "GU": None,
    "HI": None,
    "ID": "western",
    "IL": "eastern",
    "IN": "eastern",
    "IA": "eastern",
    "KS": "eastern",
    "KY": "eastern",
    "LA": "eastern",
    "ME": "eastern",
    "MD": "eastern",
    "MA": "eastern",
    "MI": "eastern",
    "MN": "eastern",
    "MS": "eastern",
    "MO": "eastern",
    "MT": "western",
    "NE": "eastern",
    "NV": "western",
    "NH": "eastern",
    "NJ": "eastern",
    "NM": "western",
    "NY": "eastern",
    "NC": "eastern",
    "ND": "eastern",
    "MP": None,
    "OH": "eastern",
    "OK": "eastern",
    "OR": "western",
    "PA": "eastern",
    "PR": None,
    "RI": "eastern",
    "SC": "eastern",
    "SD": "eastern",
    "TN": "eastern",
    "TX": "texas",
    "TT": None,
    "UT": "western",
    "VT": "eastern",
    "VA": "eastern",
    "VI": "eastern",
    "WA": "western",
    "WV": "eastern",
    "WI": "eastern",
    "WY": "western",
    "AB": "canada",
    "BC": "canada",
    "MB": "canada",
    "NB": "canada",
    "NL": "canada",
    "NT": "canada",
    "NS": "canada",
    "NU": "canada",
    "ON": "canada",
    "PE": "canada",
    "QC": "canada",
    "SK": "canada",
    "YT": "canada",
    "MX": "mexico",
}
EMPTY_STATES = [x for x, y in STATES_INTERCONNECT_MAPPER.items() if not y]

STATES_CENSUS_MAPPER = {
    "AL": "south",
    "AK": "pacific",
    "AZ": "west",
    "AR": "south",
    "AS": None,
    "CA": "west",
    "CO": "west",
    "CT": "northeast",
    "DE": "south",
    "DC": "south",
    "FL": "south",
    "GA": "south",
    "GU": None,
    "HI": "pacific",
    "ID": "west",
    "IL": "midwest",
    "IN": "midwest",
    "IA": "midwest",
    "KS": "midwest",
    "KY": "south",
    "LA": "south",
    "ME": "northeast",
    "MD": "south",
    "MA": "northeast",
    "MI": "midwest",
    "MN": "midwest",
    "MS": "south",
    "MO": "midwest",
    "MT": "west",
    "NE": "midwest",
    "NV": "west",
    "NH": "northeast",
    "NJ": "northeast",
    "NM": "west",
    "NY": "northeast",
    "NC": "south",
    "ND": "midwest",
    "MP": None,
    "OH": "midwest",
    "OK": "south",
    "OR": "west",
    "PA": "northeast",
    "PR": None,
    "RI": "northeast",
    "SC": "south",
    "SD": "midwest",
    "TN": "south",
    "TX": "south",
    "TT": None,
    "UT": "west",
    "VT": "northeast",
    "VA": "south",
    "VI": None,
    "WA": "west",
    "WV": "south",
    "WI": "midwest",
    "WY": "west",
}

STATES_CENSUS_DIVISION_MAPPER = {
    "AL": "east_south_central",
    "AK": "pacific",
    "AZ": "mountain",
    "AR": "west_south_central",
    "AS": None,
    "CA": "pacific",
    "CO": "mountain",
    "CT": "new_england",
    "DE": "south_atlantic",
    "DC": "south_atlantic",
    "FL": "south_atlantic",
    "GA": "south_atlantic",
    "GU": None,
    "HI": "pacific",
    "ID": "mountain",
    "IL": "east_north_central",
    "IN": "east_north_central",
    "IA": "west_north_central",
    "KS": "west_north_central",
    "KY": "east_south_central",
    "LA": "west_south_central",
    "ME": "new_england",
    "MD": "south_atlantic",
    "MA": "new_england",
    "MI": "east_north_central",
    "MN": "west_north_central",
    "MS": "east_south_central",
    "MO": "west_north_central",
    "MT": "mountain",
    "NE": "west_north_central",
    "NV": "mountain",
    "NH": "new_england",
    "NJ": "mid_atlantic",
    "NM": "mountain",
    "NY": "mid_atlantic",
    "NC": "south_atlantic",
    "ND": "west_north_central",
    "MP": None,
    "OH": "east_north_central",
    "OK": "west_south_central",
    "OR": "pacific",
    "PA": "mid_atlantic",
    "PR": None,
    "RI": "new_england",
    "SC": "south_atlantic",
    "SD": "west_north_central",
    "TN": "east_south_central",
    "TX": "west_south_central",
    "TT": None,
    "UT": "mountain",
    "VT": "new_england",
    "VA": "south_atlantic",
    "VI": None,
    "WA": "pacific",
    "WV": "south_atlantic",
    "WI": "east_north_central",
    "WY": "mountain",
}

STATE_2_CODE = {
    # United States
    "Alabama": "AL",
    "Alaska": "AK",
    "Arizona": "AZ",
    "Arkansas": "AR",
    "American Samoa": "AS",
    "California": "CA",
    "Colorado": "CO",
    "Connecticut": "CT",
    "Delaware": "DE",
    "District of Columbia": "DC",
    "Florida": "FL",
    "Georgia": "GA",
    "Guam": "GU",
    "Hawaii": "HI",
    "Idaho": "ID",
    "Illinois": "IL",
    "Indiana": "IN",
    "Iowa": "IA",
    "Kansas": "KS",
    "Kentucky": "KY",
    "Louisiana": "LA",
    "Maine": "ME",
    "Maryland": "MD",
    "Massachusetts": "MA",
    "Michigan": "MI",
    "Minnesota": "MN",
    "Mississippi": "MS",
    "Missouri": "MO",
    "Montana": "MT",
    "Nebraska": "NE",
    "Nevada": "NV",
    "New Hampshire": "NH",
    "New Jersey": "NJ",
    "New Mexico": "NM",
    "New York": "NY",
    "North Carolina": "NC",
    "North Dakota": "ND",
    "Northern Mariana Islands": "MP",
    "Ohio": "OH",
    "Oklahoma": "OK",
    "Oregon": "OR",
    "Pennsylvania": "PA",
    "Puerto Rico": "PR",
    "Rhode Island": "RI",
    "South Carolina": "SC",
    "South Dakota": "SD",
    "Tennessee": "TN",
    "Texas": "TX",
    "Trust Territories": "TT",
    "Utah": "UT",
    "Vermont": "VT",
    "Virginia": "VA",
    "Virgin Islands": "VI",
    "Washington": "WA",
    "West Virginia": "WV",
    "Wisconsin": "WI",
    "Wyoming": "WY",
    # Canada
    "Alberta": "AB",
    "British Columbia": "BC",
    "Manitoba": "MB",
    "New Brunswick": "NB",
    "Newfoundland and Labrador": "NL",
    "Northwest Territories": "NT",
    "Nova Scotia": "NS",
    "Nunavut": "NU",
    "Ontario": "ON",
    "Prince Edward Island": "PE",
    "Quebec": "QC",
    "Saskatchewan": "SK",
    "Yukon": "YT",
    # Mexico
    "Mexico": "MX",
}

CODE_2_STATE = {value: key for key, value in STATE_2_CODE.items()}

#: Two-digit state FIPS code to upper-case state name, for the 50 states and DC
# https://transition.fcc.gov/oet/info/maps/census/fips/fips.txt
FIPS_2_STATE = {
    "01": "ALABAMA",
    "02": "ALASKA",
    "04": "ARIZONA",
    "05": "ARKANSAS",
    "06": "CALIFORNIA",
    "08": "COLORADO",
    "09": "CONNECTICUT",
    "10": "DELAWARE",
    "11": "DISTRICT OF COLUMBIA",
    "12": "FLORIDA",
    "13": "GEORGIA",
    "15": "HAWAII",
    "16": "IDAHO",
    "17": "ILLINOIS",
    "18": "INDIANA",
    "19": "IOWA",
    "20": "KANSAS",
    "21": "KENTUCKY",
    "22": "LOUISIANA",
    "23": "MAINE",
    "24": "MARYLAND",
    "25": "MASSACHUSETTS",
    "26": "MICHIGAN",
    "27": "MINNESOTA",
    "28": "MISSISSIPPI",
    "29": "MISSOURI",
    "30": "MONTANA",
    "31": "NEBRASKA",
    "32": "NEVADA",
    "33": "NEW HAMPSHIRE",
    "34": "NEW JERSEY",
    "35": "NEW MEXICO",
    "36": "NEW YORK",
    "37": "NORTH CAROLINA",
    "38": "NORTH DAKOTA",
    "39": "OHIO",
    "40": "OKLAHOMA",
    "41": "OREGON",
    "42": "PENNSYLVANIA",
    "44": "RHODE ISLAND",
    "45": "SOUTH CAROLINA",
    "46": "SOUTH DAKOTA",
    "47": "TENNESSEE",
    "48": "TEXAS",
    "49": "UTAH",
    "50": "VERMONT",
    "51": "VIRGINIA",
    "53": "WASHINGTON",
    "54": "WEST VIRGINIA",
    "55": "WISCONSIN",
    "56": "WYOMING",
}

_UPPER_STATE_2_CODE = {state.upper(): code for state, code in STATE_2_CODE.items()}

#: Two-digit state FIPS code to postal code, derived from ``FIPS_2_STATE`` and ``STATE_2_CODE``
STATE_FIPS_2_CODE = {fips: _UPPER_STATE_2_CODE[state] for fips, state in FIPS_2_STATE.items()}

REEDS_NERC_INTERCONNECT_MAPPER = {
    "WECC_CA": "western",
    "WECC_NWPP": "western",
    "WECC_SRSG": "western",
    "PJM": "eastern",
    "SERC": "eastern",
    "MISO": "eastern",
    "NPCC_NY": "eastern",
    "NPCC_NE": "eastern",
    "SPP": "eastern",
    "ERCOT": "texas",
}


REC_TRADING_ZONE_MAPPER = {
    "CA": "WREGIS",
    "OR": "WREGIS",
    "AZ": "WREGIS",
    "WA": "WREGIS",
    "NM": "WREGIS",
    "UT": "WREGIS",
    "CO": "WREGIS",
    "NV": "WREGIS",
    "ID": "WREGIS",
    "WY": "WREGIS",
    "MT": "WREGIS",
    "ND": "MRETS",
    "SD": "MRETS",
    "MN": "MRETS",
    "IA": "MRETS",
    "WI": "MRETS",
    "MI": "MIRECS",
    "MO": "NAR",
    "KS": "NAR",
    "IL": "MRETS",
    "IN": "MRETS",
    "OH": "MRETS",
    "KY": "PJM-GATS",
    "VA": "PJM-GATS",
    "WV": "PJM-GATS",
    "MD": "PJM-GATS",
    "DE": "PJM-GATS",
    "NJ": "PJM-GATS",
    "PA": "PJM-GATS",
    "NY": "NYGATS",
    "CT": "NEPOOL",
    "RI": "NEPOOL",
    "MA": "NEPOOL",
    "NH": "NEPOOL",
    "ME": "NEPOOL",
    "VT": "NEPOOL",
    "NC": "NC-RETS",
    "TX": "ERCOT",
}
################################
# Constants for NREL ATB mapping
################################
"""
If you want to use the default ATB technology, the minimum must be defined: pypsa-name, technology, crp.
If a default classificiation is not defined by ATB, then the remaining fields will be used to extract data from the ATB.
pypsa-name:{
    "display_name": "Utility-Scale Battery Storage - 4Hr",
    "crp":  ATB Capital Recovery Period value,
    "technology": ATB Technology Name- In most cases technology name is embedded in the display name preceeding ' - ', for example "Biopower - Dedicated" has a technology name of "Biopower". In the cases of Coal and Natural gas this is not true, so the technology name must be defined. If adding new technologies- keep an eye on the logger.warnings and check the ATB directly.
    "scenario": ATB Technology Cost Scenario- "Moderate" used if not defined,
    "core_metric_case": ATB Core Metric Case- "Market" used if not defined,
    }
"""
ATB_TECH_MAPPER = {
    "biomass": {
        "display_name": "Biopower - Dedicated",
        "technology": "Biopower",
        "techdetail": "Dedicated",
        "crp": 30,
    },
    "coal": {
        "display_name": "Coal-new",
        "technology": "Coal_FE",
        "techdetail2": "New",
        "crp": 30,
    },
    "coal-95CCS": {
        "display_name": "Coal-95%-CCS",
        "technology": "Coal_FE",
        "techdetail2": "95%-CCS",
        "crp": 30,
    },
    "coal-99CCS": {
        "display_name": "Coal-99%-CCS",
        "technology": "Coal_FE",
        "techdetail2": "99%-CCS",
        "crp": 30,
    },
    "geothermal": {
        "display_name": "Geothermal - Hydro / Flash",
        "technology": "Geothermal",
        "techdetail": "HydroFlash",
        "crp": 30,
    },
    "hydro": {  # dammed hydro
        "display_name": "Hydropower - NPD 1",
        "technology": "Hydropower",
        "techdetail": "NPD1",
        "crp": 100,
    },
    "ror": {  # run of river
        "display_name": "Hydropower - NSD 1",
        "technology": "Hydropower",
        "techdetail": "NSD1",
        "crp": 100,
    },
    "CCGT": {  # natural gas
        "display_name": "NG Combined Cycle (F-Frame)",
        "technology": "NaturalGas_FE",
        "techdetail2": "F-Frame CC",
        "crp": 30,
    },
    "OCGT": {  # natural gas
        "display_name": "NG Combustion Turbine (F-Frame)",
        "technology": "NaturalGas_FE",
        "techdetail2": "F-Frame CT",
        "crp": 30,
    },
    "CCGT-95CCS": {  # natural gas
        "display_name": "NG Combined Cycle (F-Frame) 95% CCS",
        "technology": "NaturalGas_FE",
        "techdetail2": "F-Frame CC 95% CCS",
        "crp": 30,
    },
    "CCGT-97CCS": {  # natural gas
        "display_name": "NG Combined Cycle (F-Frame) 97% CCS",
        "technology": "NaturalGas_FE",
        "techdetail2": "F-Frame CC 97% CCS",
        "crp": 30,
    },
    "nuclear": {  # large scale nuclear
        "display_name": "Nuclear - AP1000",
        "technology": "Nuclear",
        "techdetail": "Nuclear - Large",
        "crp": 60,
    },
    "SMR": {  # small modular reactor
        "display_name": "Nuclear - Small Modular Reactor",
        "technology": "Nuclear",
        "techdetail": "Nuclear - Small",
        "crp": 60,
    },
    "onwind": {
        "display_name": "Land-Based Wind - Class 4 - Technology 1",
        "technology": "LandbasedWind",
        "techdetail": "Class4",
        # "techdetail2": "Wind Turbine Technology 1",
        "crp": 30,
    },
    "offwind": {
        "display_name": "Offshore Wind - Class 5",
        "technology": "OffShoreWind",
        "techdetail": "Class5",
        "crp": 30,
    },
    "offwind_floating": {
        "display_name": "Offshore Wind - Class 13",
        "technology": "OffShoreWind",
        "techdetail": "Class13",
        "crp": 30,
    },
    "solar": {
        "display_name": "Utility PV - Class 5",
        "technology": "UtilityPV",
        "techdetail": "Class5",
        "crp": 30,
    },
    "2hr_battery_storage": {
        "display_name": "Utility-Scale Battery Storage - 2Hr",
        "technology": "Utility-Scale Battery Storage",
        "techdetail": "2Hr Battery Storage",
        "crp": 20,
    },
    "4hr_battery_storage": {
        "display_name": "Utility-Scale Battery Storage - 4Hr",
        "technology": "Utility-Scale Battery Storage",
        "techdetail": "4Hr Battery Storage",
        "crp": 20,
    },
    "6hr_battery_storage": {
        "display_name": "Utility-Scale Battery Storage - 6Hr",
        "technology": "Utility-Scale Battery Storage",
        "techdetail": "6Hr Battery Storage",
        "crp": 20,
    },
    "8hr_battery_storage": {
        "display_name": "Utility-Scale Battery Storage - 8Hr",
        "technology": "Utility-Scale Battery Storage",
        "techdetail": "8Hr Battery Storage",
        "crp": 20,
    },
    "10hr_battery_storage": {
        "display_name": "Utility-Scale Battery Storage - 10Hr",
        "technology": "Utility-Scale Battery Storage",
        "techdetail": "10Hr Battery Storage",
        "crp": 20,
    },
    "Pumped-Storage-Hydro-bicharger": {
        "display_name": "Pumped Storage Hydropower - National Class 1",
        "technology": "PumpedStorageHydro",
        "techdetail": "NatlClass1",
        "crp": 100,
    },
    "EGS": {
        "display_name": "Geothermal - Hydro / Flash",
        "crp": 30,
    },
    "8hr_PHS": {  # Costs replaced with location specific data in workflow
        "display_name": "Pumped Storage Hydropower - National Class 1",
        "technology": "PumpedStorageHydro",
        "techdetail": "NatlClass1",
        "crp": 100,
    },
    "10hr_PHS": {  # Costs replaced with location specific data in workflow
        "display_name": "Pumped Storage Hydropower - National Class 1",
        "technology": "PumpedStorageHydro",
        "techdetail": "NatlClass1",
        "crp": 100,
    },
    "12hr_PHS": {  # Costs replaced with location specific data in workflow
        "display_name": "Pumped Storage Hydropower - National Class 1",
        "technology": "PumpedStorageHydro",
        "techdetail": "NatlClass1",
        "crp": 100,
    },
}

###########################################
# Constants for NREL Locational Multipliers
###########################################

# {pypsa-name: csv-name}
CAPEX_LOCATIONAL_MULTIPLIER = {
    "nuclear": "nuclear-1117mw",
    "CCGT": "natural-gas-430mw-90ccs",
    "OCGT": "natural-gas-430mw-90ccs",
    "coal": "coal-ultra-supercritical-90ccs",
    "geothermal": "geothermal-50mw",
    "solar": "spv-150mw",
    "onwind": "onshore-wind-200mw",
    "hydro": "hydro-100mw",
}

###########################################
# Constants for NREL Locational Multipliers
###########################################

EIA_FUEL_MAPPER_2 = {
    "Coal": "coal",
    "Geothermal": "geothermal",
    "Hydroelectric Conventional": "hydro",
    "Natural Gas": "Natural gas",
    "Nuclear": "Nuclear",
    "Other": "other",
    "Other Biomass": "biomass",
    "Other Gases": "other",
    "Petroleum": "oil",
    "Pumped Storage": "hydro",
    "Solar Thermal and Photovoltaic": "solar",
    "Wind": "onwind",
    "Wood and Wood Derived Fuels": "biomass",
}

###########################################
# Constants for EIA Powerplant Mappings
###########################################

# EIA Technology to PyPSA Carrier mapping
EIA_TECH_MAP = {
    "Technology": [
        "Petroleum Liquids",
        "Onshore Wind Turbine",
        "Conventional Hydroelectric",
        "Natural Gas Steam Turbine",
        "Conventional Steam Coal",
        "Natural Gas Fired Combined Cycle",
        "Natural Gas Fired Combustion Turbine",
        "Nuclear",
        "Hydroelectric Pumped Storage",
        "Natural Gas Internal Combustion Engine",
        "Solar Photovoltaic",
        "Geothermal",
        "Landfill Gas",
        "Batteries",
        "Wood/Wood Waste Biomass",
        "Coal Integrated Gasification Combined Cycle",
        "Other Gases",
        "Petroleum Coke",
        "Municipal Solid Waste",
        "Natural Gas with Compressed Air Storage",
        "All Other",
        "Other Waste Biomass",
        "Solar Thermal without Energy Storage",
        "Other Natural Gas",
        "Solar Thermal with Energy Storage",
        "Flywheels",
        "Offshore Wind Turbine",
    ],
    "tech_type": [
        "oil",
        "onwind",
        "hydro",
        "OCGT",
        "coal",
        "CCGT",
        "OCGT",
        "nuclear",
        "hydro",
        "OCGT",
        "solar",
        "geothermal",
        "biomass",
        "battery",
        "biomass",
        "coal",
        "other",
        "oil",
        "waste",
        "other",
        "other",
        "biomass",
        "solar",
        "other",
        "solar",
        "other",
        "offwind",
    ],
}

# EIA Fuel Source to PyPSA Fuel Type mapping
EIA_FUEL_MAP = {
    "Energy Source 1": [
        "ANT",
        "BIT",
        "LIG",
        "SGC",
        "SUB",
        "WC",
        "RC",
        "DFO",
        "JF",
        "KER",
        "PC",
        "PG",
        "RFO",
        "SGP",
        "WO",
        "BFG",
        "NG",
        "H2",
        "OG",
        "AB",
        "MSW",
        "OBS",
        "WDS",
        "OBL",
        "SLW",
        "BLQ",
        "WDL",
        "LFG",
        "OBG",
        "SUN",
        "WND",
        "GEO",
        "WAT",
        "NUC",
        "PUR",
        "WH",
        "TDF",
        "MWH",
        "OTH",
    ],
    "fuel_type": [
        "coal",
        "coal",
        "coal",
        "coal",
        "coal",
        "coal",
        "coal",
        "oil",
        "oil",
        "oil",
        "oil",
        "oil",
        "oil",
        "oil",
        "oil",
        "gas",
        "gas",
        "gas",
        "gas",
        "waste",
        "waste",
        "waste",
        "waste",
        "biomass",
        "biomass",
        "biomass",
        "biomass",
        "biomass",
        "biomass",
        "solar",
        "wind",
        "geothermal",
        "hydro",
        "nuclear",
        "other",
        "other",
        "other",
        "battery",
        "other",
    ],
    "fuel_name": [
        "Anthracite Coal",
        "Bituminous Coal",
        "Lignite Coal",
        "Coal-Derived Synthesis Gas",
        "Subbituminous Coal",
        "Waste/Other Coal",
        "Refined Coal",
        "Distillate Fuel Oil",
        "Jet Fuel",
        "Kerosene",
        "Petroleum Coke",
        "Gaseous Propane",
        "Residual Fuel Oil",
        "Synthesis Gas from Petroleum Coke",
        "Waste/Other Oil",
        "Blast Furnace Gas",
        "Natural Gas",
        "Hydrogen",
        "Other Gas",
        "Agricultural By-Products",
        "Municipal Solid Waste",
        "Other Biomass Solids",
        "Wood/Wood Waste Solids",
        "Other Biomass Liquids",
        "Sludge Waste",
        "Black Liquor",
        "Wood Waste Liquids excluding Black Liquor",
        "Landfill Gas",
        "Other Biomass Gas",
        "Solar",
        "Wind",
        "Geothermal",
        "Water",
        "Nuclear",
        "Purchased Steam",
        "Waste heat not directly attributed to a fuel source (undetermined)",
        "Tire-derived Fuels",
        "Energy Storage",
        "Other",
    ],
}

# EIA Prime Mover to PyPSA Prime Mover mapping
EIA_PRIMEMOVER_MAP = {
    "Prime Mover": [
        "BA",
        "CE",
        "CP",
        "FW",
        "PS",
        "ES",
        "ST",
        "GT",
        "IC",
        "CA",
        "CT",
        "CS",
        "CC",
        "HA",
        "HB",
        "HK",
        "HY",
        "BT",
        "PV",
        "WT",
        "WS",
        "FC",
        "OT",
    ],
    "prime_mover": [
        "Energy Storage, Battery",
        "Energy Storage, Compressed Air",
        "Energy Storage, Concentrated Solar Power",
        "Energy Storage, Flywheel",
        "Energy Storage, Reversible Hydraulic Turbine (Pumped Storage)",
        "Energy Storage, Other",
        "Steam Turbine, including nuclear, geothermal and solar steam (does NOT include combined cycle)",
        "Combustion (Gas) Turbine",
        "Internal Combustion Engine",
        "Combined Cycle Steam Part",
        "Combined Cycle Combustion Turbine Part",
        "Combined Cycle Single Shaft",
        "Combined Cycle Total Unit (planned undetermined plants)",
        "Hydrokinetic, Axial Flow Turbine",
        "Hydrokinetic, Wave Buoy",
        "Hydrokinetic, Other",
        "Hydroelectric Turbine",
        "Turbines Used in a Binary Cycle (including those used for geothermal applications)",
        "Photovoltaic",
        "Wind Turbine, Onshore",
        "Wind Turbine, Offshore",
        "Fuel Cell",
        "Other",
    ],
}

#####################
# Constants for dates
#####################

# Simplified dictionary to map states to their primary time zones.
# Note: This does not account for states with multiple time zones or specific exceptions.
STATE_2_TIMEZONE = {
    "AL": "US/Central",
    "AK": "US/Alaska",
    "AZ": "US/Mountain",
    "AR": "US/Central",
    "CA": "US/Pacific",
    "CO": "US/Mountain",
    "CT": "US/Eastern",
    "DE": "US/Eastern",
    "FL": "US/Eastern",
    "GA": "US/Eastern",
    "HI": "Pacific/Honolulu",
    "ID": "US/Mountain",
    "IL": "US/Central",
    "IN": "US/Eastern",
    "IA": "US/Central",
    "KS": "US/Central",
    "KY": "US/Eastern",
    "LA": "US/Central",
    "ME": "US/Eastern",
    "MD": "US/Eastern",
    "MA": "US/Eastern",
    "MI": "US/Eastern",
    "MN": "US/Central",
    "MS": "US/Central",
    "MO": "US/Central",
    "MT": "US/Mountain",
    "NE": "US/Central",
    "NV": "US/Pacific",
    "NH": "US/Eastern",
    "NJ": "US/Eastern",
    "NM": "US/Mountain",
    "NY": "US/Eastern",
    "NC": "US/Eastern",
    "ND": "US/Central",
    "OH": "US/Eastern",
    "OK": "US/Central",
    "OR": "US/Pacific",
    "PA": "US/Eastern",
    "RI": "US/Eastern",
    "SC": "US/Eastern",
    "SD": "US/Central",
    "TN": "US/Central",
    "TX": "US/Central",
    "UT": "US/Mountain",
    "VT": "US/Eastern",
    "VA": "US/Eastern",
    "WA": "US/Pacific",
    "WV": "US/Eastern",
    "WI": "US/Central",
    "WY": "US/Mountain",
}

#: Hours each timezone's standard time runs behind UTC. Snapshots are UTC with
#: no daylight saving, so a reader holding local-standard-time data rolls it
#: forward by this many hours.
UTC_OFFSET_HOURS: dict[str, int] = {
    "US/Eastern": 5,
    "US/Central": 6,
    "US/Mountain": 7,
    "US/Pacific": 8,
    "US/Alaska": 9,
    "Pacific/Honolulu": 10,
}


class Month(Enum):
    """Enums for Month of Year."""

    JANUARY = 1
    FEBRUARY = 2
    MARCH = 3
    APRIL = 4
    MAY = 5
    JUNE = 6
    JULY = 7
    AUGUST = 8
    SEPTEMBER = 9
    OCTOBER = 10
    NOVEMBER = 11
    DECEMBER = 12
