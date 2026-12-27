(data-generators)=
# Generators & Storage Units

PyPSA-USA utilizes the [Public Utility Data Liberation (PUDL)](https://catalystcoop-pudl.readthedocs.io/en/latest/index.html) project database as the core source for generator and storage device data. The PUDL database aggregates and cleans data from various agencies, including the Energy Information Administration (EIA), Federal Energy Regulatory Commission (FERC), and the National Renewable Energy Laboratory (NREL). This integration supports reproducibility and ensures continuity as new reports are released. The PUDL data is supplemented with data from the WECC Anchor Data Set (ADS) as well as the EIA API.

## Modeling Generators and Energy Storage

PyPSA-USA provides unit-level generator data on heat rates, plant fuel costs, seasonal derating, power and energy capacities, fuel types, and more. While generator data is input at an EIA unit level, the model clusters generators by their technology type (named `carrier`) to reduce the computational cost of optimization models. PyPSA-USA generators are clustered to Combined-Cycle Gas Turbines (CCGT), Open-Cycle Gas Turbines (OCGT), coal, CCGTs with Carbon Capture and Storage (CCS), coal with CCS, oil, Hydrogen Combustion Turbines, Nuclear (large-scale AP1000), Small Modular Reactor Nuclear, biomass, traditional geothermal, waste, hydro, utility-scale solar, onshore wind, fixed-bottom offshore wind, floating offshore wind, and Enhanced Geothermal Systems (EGS). Storage Units include Li-ion battery energy storage systems (2-10 hour storage capacity) and Pumped-Hydro Storage (8-12 hour storage capacity). Users have control over the clustering settings using the configuration settings described in the [configuration section](./config-configuration.md).

## Fuel Costs and Heat-rates

In production cost-minimizing optimization models, a generator’s marginal cost to produce electricity is a primary driver of dispatch decisions and electricity prices. However, generator fuel prices and efficiencies are not uniformly available across the United States, and generators often enter into bilateral contracts that are not directly correlated with wholesale fuel prices. To address these challenges, PyPSA-USA provides a few options for the source of generator fuel prices. Generator heat-rates are also assimilated from multiple data sources by selecting the highest-quality available data source for a given generation unit before falling back to coarser data.

- **Fuel Price Integration**:
    - Fuel prices are collected and overlaid to select the highest resolution available, defaulting to coarser data if necessary.
    - Single-point unit-level generator fuel efficiencies are sourced from a CEMS-based dataset [D. Suri et. al.](https://arxiv.org/pdf/2408.05209).
    - Monthly unit-level fuel prices and additional plant efficiencies are collected via PUDL EIA-923.

- **Data Imputation**:
    - Missing data is imputed using capacity-weighted averages calculated by NERC region and unit technology type.
    - Wholesale daily natural gas prices for fuel regions across the WECC are imputed using CAISO OASIS data.
    - Monthly fuel prices for coal and natural gas, spatially resolved by state, are supplemented by data from the EIA.
    - For technologies like biomass and nuclear, where fuel prices are not available from other sources, the fuel costs of the NREL ATB are used (see below).

- **Future Fuel Costs**:
    - By default, gas, coal and oil plants, existing and new, pay the electric power prices of the EIA's [Annual Energy Outlook 2026](https://www.eia.gov/outlooks/aeo/) Table 3 (Energy Prices by Sector and Source, United States) for natural gas, steam coal and distillate fuel oil, in the AEO case set by `costs: aeo: scenario` (`reference` is the Counterfactual Baseline). Each investment period gets the price of its year, or of the nearest AEO year outside 2025-2050, converted from 2025 to 2023 dollars. Nuclear, small modular reactor, biomass and biomass with carbon capture plants, existing and new, pay the ATB fuel cost of their ATB scenario (the ATB fuel cost per MWh of electricity over the ATB heat rate, per MWh of fuel). The plant level and historical prices above are used instead when `conventional: dynamic_fuel_price: enable` is true.

(remote_contracted_resources)=
## Out-of-State Contracted Resources (California)

A California-scoped run (`model_topology: include: reeds_state: ['CA']`) attaches only the
plants that fall inside the model footprint, so every resource that is *physically* outside
California is dropped by `filter_plants_by_region` — including roughly 11.2 GW (75 rows,
11,173 MW of `capmax_mw`) that the CPUC ledger attributes to California load regions and that
genuinely serves California load: SCE's 635 MW share of Palo Verde, LADWP's 1,185 MW of Intermountain and 566 MW of Apex, the Hoover
entitlements, and about 2 GW of Arizona and Nevada solar and battery contracts.

Setting `electricity: remote_contracted_resources: enable: true` adds them back. For each row
of `workflow/repo_data/CPUC/servm_out_of_state_units.csv`, `add_electricity` looks the unit's
`eia_plant_id` up in the same PUDL fleet build that supplies the rest of the model (captured
*before* the regional filter runs, so the plant is still present), and attaches a single
generator — or a StorageUnit for battery contracts — at a California bus:

- **Capacity** is the *contracted* MW (`capmax_mw`), capped at the live capacity the physical
  plant actually has. Retirement and vintage filtering is respected: a contract whose plant has
  no live units at the first investment period is skipped.
- **Bus** is the max-LAF bus of the row's SERVM region, taken from the same
  `build_servm_load_weights` table the demand path uses. This is why the option requires
  `demand: profile: servm`.
- **Techno-economics** (heat rate, efficiency, marginal cost, ramp rates, seasonal derates,
  unit-commitment parameters) are capacity-weighted over the plant's constituent units, so a
  contract inherits the same data the physical fleet carries. Generators are named
  `R <cpuc_unit_name>`, mirroring the `C` prefix on the conventional fleet, and are attached
  **non-extendable**: they are existing contracts, not expansion candidates.

Four simplifications are deliberate and worth knowing before reading results:

1. **Remote wind and solar borrow the capacity-factor profile of their California attachment
   bus**, not of their physical location. Desert-southwest solar is in reality better
   correlated with CAISO's own solar than this implies. If the attachment bus has no profile
   for that carrier, the network mean profile for the carrier is used; if the network has no
   such profile at all the contract is dropped rather than given an implicit 100 % capacity
   factor.
2. **Remote hydro (the Hoover entitlements) is attached as a firm, energy-unlimited
   generator** carrying only the EIA-860 seasonal derate. CRSP hydrology, Lake Mead elevation
   and the monthly energy schedules that actually bound those entitlements are not modelled.
3. **Rows with no `eia_plant_id` are skipped** — nine rows, 2,210 MW in total: Mexicali
   TDM/LR2, Powerex/BC, the ESJ Baja wind contracts, a few pure entitlement rows (1,931 MW
   together) and the three `TAHOE_2_THOBT1/2/3` rows (60, 109 and 110 MW). They have no PUDL
   techno-economics to inherit and remain in import-machinery territory; the run logs a single
   summary warning naming them and their MW.
4. **The CPUC baseline benchmark keeps scoring these units on its `EXCLUDED` row**, because it
   reads `powerplants.csv` rather than the network. When this option is on, the MW on that row
   is what has been added back into the model.

## Renewable Resources

(renewable_cfs)=
### Renewable Capacity Factors

PyPSA-USA provides two sources for solar and wind capacity-factor time series, selected via
`renewable.dataset` in the configuration (`godeeep` by default). They are interchangeable from
the perspective of downstream rules (both produce the same `profile_{technology}_s{simpl}.nc`
output schema), but they originate from different upstream datasets and embody different
exclusion assumptions.

#### GODEEEP (default)

The default capacity-factor source (`renewable.dataset: godeeep`) is the [GODEEEP](https://www.pnnl.gov/projects/godeeep) dataset — regional-climate-model capacity factors developed at Pacific Northwest National Laboratory under the Grid Operations, Decarbonization, Environmental and Energy Equity Platform. Designed for multi-year climate-change scenario studies, GODEEEP provides hourly solar PV and 100 m / 125 m hub-height wind capacity factors on a 12 km Lambert Conformal grid for:

- **A historical period** (1980–2022) calibrated against observed weather.
- **Four future climate scenarios** — `rcp45hotter`, `rcp45cooler`, `rcp85hotter`, `rcp85cooler` — under the RCP4.5 and RCP8.5 emissions pathways, downscaled with two GCM ensemble members per pathway.
- **Three planning horizons** (2030, 2040, 2050) per future scenario, drawn from contiguous 20-year (wind) or 40-year (solar) windows. Under a climate scenario the profile year is the `planning_horizons` wildcard, not `renewable_weather_years`.

The raw GODEEEP files are large (~4.4 GB per `(tech, scenario, year)` triple). PyPSA-USA consumes a uint8-quantized + zlib-compressed variant (~350 MB for solar, ~800 MB for wind). Each compressed file is placed by `rule retrieve_godeeep_cf` from the sources declared in the `godeeep_cf_registry` config block — a local mirror of the full 1980–2022 historical archive at both hub heights, active once its root is set as `godeeep_cf_registry: local_root:` in `workflow/config/config.site.yaml`, and Zenodo records keyed by `(tech, scenario)`. Only part of the matrix is on Zenodo; see [`renewable: godeeep`](godeeep_cf) for exactly which `(dataset, year)` pairs each source holds.

GODEEEP capacity factors are re-aggregated to PyPSA-USA bus polygons using a runtime weighting step:

1. **Per-cell availability raster** — a fraction in [0, 1] for each 12 km GODEEEP cell, derived from NREL reV supply-curve availability scenarios. Three access scenarios are supported, ordered from most to least restrictive: `limited` (the tightest siting regime, and the closest of the three to the Atlite+CORINE baseline), `reference` (NREL's intermediate regime, and the workflow's usual choice — it admits roughly two to three times the onshore land that `limited` does), and `open` (the most permissive, for sensitivity studies). Optional overlays apply the California Energy Commission Wind/Solar BaseScreen (`_cec`, CA-only) and BOEM offshore wind planning areas (`_boem`, offshore).
2. **Cell→bus mapping** computed once per bus layout from a county-level shapefile (cached on disk; ~14 min per interconnect at county resolution).
3. **Per-bus rollup** of `weight`, `p_nom_max`, `potential`, `average_distance`, and (for offshore) `underwater_fraction` from NREL supply-curve site locations within each bus polygon.

The availability rasters and per-bus capacity rollups are published as a separate Zenodo record ([10.5281/zenodo.20316475](https://doi.org/10.5281/zenodo.20316475)) and downloaded on first run.

(godeeep_leap_years)=
##### Leap weather years

Each raw GODEEEP file holds 8,760 hourly steps of the real calendar. Solar files are
hour-ending, so a leap-year file runs from Jan 1 01:00 to Dec 31 00:00; wind files are
hour-beginning and a leap-year file runs from Jan 1 00:00 to Dec 30 23:00. Either way it holds
all 24 hours of Feb 29 and none of Dec 31 in the model's hour-beginning convention.
`fix_godeeep_time` (`workflow/scripts/nrel_exclusion/aggregate_godeeep_weighted.py`) shifts
hour-ending labels back one hour and puts every year on the 365-day calendar the model snapshots
use.

It does this **by position**, the rule every weather-driven input follows
(`_helpers.weather_year_hours`; see {ref}`the SERVM calendar caveats <servm-demand>` in the
demand docs): hour *i* of the model year reads hour *i* of the weather year. Weather-year Feb 29
takes the 1 March label, every later hour moves one day later, and the Dec 31 label holds
weather-year Dec 30. Non-leap weather years keep every hour on its own date. Tests:
`workflow/scripts/test/test_godeeep_leap_alignment.py` (the two 8,760-step file layouts) and
`workflow/scripts/test/test_leap_weather_year.py` (the same rule across every input).

(godeeep_weather_years)=
##### Historical weather-year availability

With `renewable_scenarios: ["historical"]` the profile year is `renewable_weather_years[0]`.
Every historical year flows through the same screened NREL land-access path; what differs is
which registry **source** holds the compressed per-cell file:

| Source (first match wins) | Solar | Wind 100 m | Wind 125 m |
| --- | --- | --- | --- |
| Local mirror (`local_root`), SHA256-verified | **1980-2022** | **1980-2022** | **1980-2022** |
| Zenodo records | 2012 | — | 2012 |

A `(dataset, year)` combination no configured source declares fails at snakemake parse time with
the available years listed — there is no fallback, no default hub height, and no nearest-year
substitution. (The unscreened bus-aggregated archives that briefly served other years are
retired; [issue #803](https://github.com/PyPSA/pypsa-usa/issues/803) is resolved by the mirror.)

See [`renewable: godeeep`](godeeep_cf) under Model Configuration for the full set of config
knobs, and the [California model](california-model.md) page for how the two paths interact with a
CPUC SERVM demand year.

#### Atlite (legacy alternative)

As an alternative (`renewable.dataset: atlite`), PyPSA-USA leverages the [Atlite](https://atlite.readthedocs.io) tool to compute capacity factors at runtime from decades of weather data. Atlite estimates hourly renewable resource availability across the United States from ERA5 reanalysis data, typically at a spatial resolution of 30 km² cells. Within PyPSA-USA, users can configure:

- **Weather Year**
- **Turbine Type**
- **Solar Array Type**
- **Land-Use Parameters**
- **Availability Simulation Parameters**

The hourly renewable capacity factors calculated by Atlite are weighted based on land-use
availability factors. This ensures that areas unsuitable for specific technology types do not
disproportionately affect the renewable resource capacity assigned to each node. Profiles are
computed directly at the model's `{simpl}` cluster resolution: `build_renewable_profiles`
consumes the clustered bus regions (`regions_onshore_s{simpl}.geojson` /
`regions_offshore_s{simpl}.geojson`) and the `busmap_s{simpl}.csv` mapping, and writes one
profile per technology to `resources/profiles/{interconnect}/profile_{technology}_s{simpl}.nc`.

**Enhanced Geothermal (EGS) and Pumped Hydro Storage (PHS)**: These resources require more complex modeling due to subsurface and surface characteristics. Regional supply curves for these resources, including capital costs and technical capacity, are incorporated from specialized datasets.

- **PHS**: Uses data from the [NREL Closed-Loop PHS dataset](https://www2.nrel.gov/gis/psh-supply-curves). Existing pumped hydro (EIA prime mover `PS`) takes the storage duration of its county in the ReEDS fleet data (`repo_data/psh/cap_existing_psh.csv`, from ORNL HydroSource), max energy over operational capacity; durations range from 4 h to over 100 h. Plants without ReEDS data keep 24 h.
- **EGS**: Availability data is sourced from [FGEM](https://fgem.readthedocs.io/en/latest/), with further details to be provided in a forthcoming paper.

### Hydropower
Existing capacity, locations and build years come from [EIA-860](https://www.eia.gov/electricity/data/eia860/)
(via PUDL), (prime mover `HY`), as the thermal fleet does. The units on a
`{simpl}` bus form one `hydro` generator with their summed capacity and their
capacity-weighted build year. Hydro has no lifetime in the cost data, so it does not retire.
Pumped storage units (prime mover `PS`) are attached separately, as `PHS` storage units.

The hourly availability (`p_max_pu`) comes from the 2016 [Breakthrough Energy hydro profiles](https://zenodo.org/records/4538590).
Each EIA unit takes the profile of the nearest Breakthrough site (the Breakthrough
plants on one substation) divided by the site's capacity and capped at 1, and the bus takes
the capacity-weighted mean. Breakthrough lists pumped storage plants as hydro, with a generic
profile. In the Eastern interconnection, the plants on PreREISE's `hps_plants_eastern` list are
not used; elsewhere, sites closer to an EIA pumped storage plant than to any conventional hydro
plant are not used. Breakthrough normalized each Western state's profile by the state's
EIA-860 2016 hydro capacity, pumped storage included, so outside the Eastern interconnection the
shapes are scaled by that capacity over the conventional (`HY`) part of it, both from
EIA-860 2016 as published by PUDL. The 2016 profile is used for every weather year, laid on the
model calendar as the other weather-year inputs are.


## Data
```{eval-rst}
.. csv-table::
   :header-rows: 1
   :widths: 22,22,22,22
   :file: datatables/generators.csv
```
Renewables Data:
```{eval-rst}
.. csv-table::
   :header-rows: 1
   :widths: 22,22,22,22
   :file: datatables/renewables.csv
```
