(data-demand)=
# Electricity Demand

PyPSA-USA reads hourly electricity demand from historical records or from forecasts.
`electricity: demand: profile:` selects the source. Every profile is moved onto the model's
UTC snapshots, which carry no daylight-saving transition (see
[Temporal structure](./model-components.md#temporal-structure)), and is then spread across
the network buses (see [Demand Disaggregation](#demand-disaggregation)).

## Demand sources

**Historical demand**

```{list-table}
:header-rows: 1
:stub-columns: 1

* - `profile`
  - Source
  - Footprint
  - Reported by
  - Years
* - [`eia`](#eia-930-profile-eia)
  - EIA-930 metered demand
  - Contiguous US
  - Balancing area
  - July 2018 to June 2024
```

**Forecast demand**

```{list-table}
:header-rows: 1
:stub-columns: 1

* - `profile`
  - Source
  - Footprint
  - Reported by
  - Years
  - Scenarios
* - [`efs`](#nrel-efs-profile-efs) (default)
  - NREL Electrification Futures Study (2018)
  - Contiguous US
  - State
  - 2018, 2020, 2024, 2030, 2040, 2050
  - 9
* - [`eer`](#eer-profile-eer)
  - Evolved Energy Research 2025
  - Contiguous US
  - State
  - 2021, then every 5 years from 2025 to 2050
  - 3
* - [`servm`](#cpuc-servm-profile-servm)
  - CPUC SERVM hourly load, 2026 IRP cycle
  - California
  - Six load regions
  - 2026, 2028, 2030, 2032, 2035, 2037, 2040, 2042, 2045
  - 1
```

## Historical Demand

### EIA-930 (`profile: eia`)

Historical demand is the hourly demand each balancing authority reports to the EIA on Form
EIA-930, taken from the cleaned archive of the
[GridEmissions](https://github.com/jdechalendar/gridemissions) project.

- **Coverage.** The contiguous US, by balancing area. The archive runs from July 2018 to June
  2024. `profile: eia` takes the year of `snapshots: start:` as the demand year and accepts
  2018 to 2023; of these, 2018 has no data before July.
- **Basis.** Metered demand at the balancing-area level, so it includes the losses between
  the meter and the end use. The forecast sources below are built up from end uses and do not.
- **Weather.** The weather of the demand year. Load and renewable profiles share their weather
  only if that year is also the one in `renewable_weather_years`; a mismatch logs a warning.
- **Future planning horizons.** The historical profile is scaled by the national growth in
  electricity between the demand year and the planning horizon in the reference case of the
  EIA Annual Energy Outlook 2023. The hourly shape does not change.
- **Clock.** Timestamps are already UTC and are used as is.

## Forecasted Demand

Three forecast sources are available. The figure compares the annual energy and the
coincident peak of the contiguous-US total for the two national ones, EFS and EER. Each series is read with the reader `build_demand.py` uses, moved
to UTC, and summed over states before the peak hour is taken, so the peak is the coincident
national peak, not the sum of state peaks. SERVM is left out because it covers California
only.

:::{figure} _static/generated/demand_sources_national.png
:width: 100%
Annual electricity demand (top) and coincident peak (bottom) of the contiguous US. Left: the
nine NREL EFS scenarios, with colour for the electrification level and line type for the speed
of technology advancement. Right: the three EER scenarios, drawn for weather year 2019, with a band
for the range over all 15 weather years.
:::

National totals in 2050 (EER values for weather year 2019):

| Source | Scenario | Annual demand (TWh) | Coincident peak (GW) |
| --- | --- | --- | --- |
| EFS | Reference electrification, slow | 4,841 | 873 |
| EFS | Reference electrification, moderate | 4,788 | 852 |
| EFS | Reference electrification, rapid | 4,760 | 843 |
| EFS | Medium electrification, slow | 6,028 | 1,184 |
| EFS | Medium electrification, moderate | 5,799 | 1,103 |
| EFS | Medium electrification, rapid | 5,655 | 1,061 |
| EFS | High electrification, slow | 7,062 | 1,396 |
| EFS | High electrification, moderate | 6,699 | 1,279 |
| EFS | High electrification, rapid | 6,462 | 1,215 |
| EER | `Baseline_AEO2023` | 5,519 | 900 |
| EER | `IRAlow` | 6,481 | 1,014 |
| EER | `100by2050` | 8,073 | 1,266 |

For comparison, EIA-930 demand was between 3,887 TWh (2020) and 4,143 TWh (2022) over
2019-2023, with a coincident peak between 698 GW and 744 GW. The projections start below
that: EER gives 3,856 TWh for 2021 (weather year 2019) against 4,010 TWh metered, about 4%
less. The EER scenarios also reach a given energy with a lower peak than EFS: `100by2050` has
about 20% more energy in 2050 than the EFS high, moderate case and about the same peak. Within
EFS, slower technology advancement means more demand: end-use equipment is less efficient, so
the same electrification needs more electricity.

The weather year matters more as electrification grows. For `IRAlow` in 2035 the peak ranges
from 812 GW (weather years 2013 and 2020) to 856 GW (2022). For `100by2050` in 2050 it ranges
from 1,194 GW to 1,344 GW, a 13% spread, while the annual energy varies by 3%. A single
weather year therefore understates or overstates the peak the system has to meet; see
[Historical weather-year availability](godeeep_weather_years) for the years the renewable
profiles can match.

:::{note}
The figure is rendered by `snakemake docs_figures_demand` from the files the retrieve rules
download.
:::

The sources also differ in how they handle the weather year and planning horizons that fall
between the years they publish:

```{list-table} How each forecast source behaves in a run
:header-rows: 1
:stub-columns: 1

* - `profile`
  - Weather in the load shape
  - Tied to `renewable_weather_years`
  - Planning horizon that is not a published year
  - Native clock
* - `efs`
  - One synthetic year built on 2012 weather
  - No
  - Latest EFS year at or before the first horizon, scaled by the national EFS total interpolated between EFS years
  - Local standard time of each state
* - `eer`
  - One of 15 weather years (2007-2013, 2016-2023)
  - Yes, enforced
  - Not supported
  - Fixed CST (UTC-6)
* - `servm`
  - One of 25 weather years (2000-2024), set by `servm_weather_years`
  - Recommended; a mismatch logs a warning
  - Not supported
  - Fixed PST (UTC-8)
```

`eer` and `servm` are the only forecasts tied to a weather year. With `efs`, the load shape
comes from 2012 weather whatever `renewable_weather_years` is set to, so load and wind and
solar output are not correlated hour by hour.

### NREL EFS (`profile: efs`)

The NREL Electrification Futures Study (EFS, 2018) gives hourly demand by state for the contiguous US in 2018, 2020, 2024, 2030,
2040 and 2050. It is the default profile. The files are retrieved from Catalyst Cooperative's
[Zenodo archive](https://doi.org/10.5281/zenodo.15295016) of the NREL EFS data.

- **Scenarios.** Nine, from three levels of electrification (`efs_case`: reference, medium,
  high) and three speeds of technology advancement (`efs_speed`: slow, moderate, rapid).
- **Sector detail.** Demand is split into residential, commercial, industrial and transport
  subsectors. The electricity-only model sums them to one load per bus.
- **Weather.** One synthetic year built on 2012 weather, the same in every scenario and year.
- **Other planning horizons.** The model takes the latest EFS year at or before the first
  planning horizon and scales it by the national EFS total, interpolated linearly between EFS
  years. The hourly shape is that of the EFS year used.
- **Clock and calendar.** EFS hours are in local standard time and are moved forward by each
  state's UTC offset. EFS lays every year on one synthetic calendar whose January 1 is a
  Saturday; the electricity profile keeps that calendar, so its weekends do not follow those
  of the weather year (`renewable_weather_years`). A state takes the single timezone listed
  in `STATE_2_TIMEZONE`, so a state that spans two timezones (Tennessee, Kentucky, Indiana,
  Florida, Idaho, Oregon, the Dakotas, ...) is up to an hour off in its minority part.

### EER (`profile: eer`)

The EER profiles are the Evolved Energy Research 2025 hourly demand projections that ReEDS
uses as its default load. They are retrieved automatically from
[Zenodo](https://zenodo.org/records/18435264) and give demand by state for the contiguous US.

- **Scenarios.** Three files, chosen with `eer_file`: `demand_EER2025_Baseline_AEO2023`,
  `demand_EER2025_IRAlow` (the ReEDS default) and `demand_EER2025_100by2050` (the PyPSA-USA
  default).
- **Years.** Model years 2021, 2025, 2030, 2035, 2040, 2045 and 2050. A planning horizon that
  is not one of these raises an error; there is no interpolation.
- **Weather.** Each model year is published for 15 historical weather years (2007-2013 and
  2016-2023). The model uses the one in `renewable_weather_years`, which must hold exactly one
  of those years, so load and renewable profiles always share their weather.
- **Sector detail.** None: one total per state.
- **Clock.** Timestamps are fixed CST (UTC-6, no daylight saving) and are rolled forward 6
  hours.

(servm-demand)=
### CPUC SERVM (`profile: servm`)

`profile: servm` uses the hourly load forecast the California Public Utilities Commission
publishes for its 2026 Integrated Resource Planning cycle, produced with the SERVM
production-cost model. It is a **California-only** dataset — use it with a footprint scoped
to California (`model_topology: include: reeds_state: ['CA']`); the maintained entry point is
`workflow/repo_data/config/config.california.yaml`. The [California model](california-model.md)
page is the full reference for that configuration — every dataset that goes into it, the
weather-year options, and the caveats.

The workflow retrieves one CSV per forecast year from

```
https://files.cpuc.ca.gov/energy/modeling/2026_servm_updates/HourlyLoad_CA_Regions_V2025E_2224_Mon_{year}.csv
```

(~118 MB each, via `retrieve_cpuc_servm_load`). **Nine forecast years are published: 2026,
2028, 2030, 2032, 2035, 2037, 2040, 2042, and 2045.** Unlike EFS, SERVM demand is *not*
interpolated or AEO-scaled between published years, so `scenario: planning_horizons` must be
drawn from that set — any other year raises in `ReadServm`.

#### Regions

SERVM reports six California load regions. Each maps onto the balancing areas PyPSA-USA
carries on its buses (`workflow/repo_data/CPUC/servm_region_map.csv`):

| SERVM region | PyPSA-USA balancing area(s) | Notes |
| --- | --- | --- |
| `PGE` | `CISO-PGAE` | PG&E CAISO footprint |
| `SCE` | `CISO-SCE` | Includes Valley Electric Association's California load, per the CPUC data dictionary |
| `SDGE` | `CISO-SDGE` | San Diego Gas & Electric |
| `IID` | `IID` | Imperial Irrigation District |
| `LADWP` | `LDWP` | Los Angeles Department of Water and Power |
| `NCNC` | `BANC` + `TIDC` | Northern California non-CAISO: Balancing Authority of Northern California and Turlock Irrigation District |

Four balancing areas carry a deliberately **empty** region in the mapping file, so their
(small) load shares are dropped with a log message, while any *unknown* balancing area
introduced by upstream relabeling still hard-fails: `CISO-VEA` (Valley Electric Association, a
Nevada footprint) and the California slivers served by `PACW` (Siskiyou/Del Norte/Modoc, whose
load lives in CPUC's non-CA PACW region file), `WALC` (WAPA Desert Southwest, Colorado River)
and `NEVP` (NV Energy, Tahoe/CalNeva) — none of which the CPUC California-region files cover.

Because the SERVM regions are balancing areas rather than states, the demand is disaggregated
with a purpose-built weights table (`build_servm_load_weights`) instead of the generic
state/BA path: a cluster bus can straddle two SERVM regions (Los Angeles County holds both
`LDWP` and `CISO-SCE` buses), so a bus receives the sum of its share of every region it
overlaps. The underlying per-bus weights are still the `bus_allocation` weights described
below.

The same weights table also places California's *out-of-state contracted supply*: with
`electricity: remote_contracted_resources: enable: true`, each resource the CPUC ledger
attributes to a SERVM region is attached at that region's max-LAF bus. See
[Out-of-State Contracted Resources](remote_contracted_resources) under Generators & Storage
Units.

#### Components

Each file publishes several load components per region (`Load`, `BTMPV`, `EV`, `DATA_CEN`, ...)
alongside `Net Load`. **Only `Net Load` is dispatched against by the model** — it is what
remains after behind-the-meter PV and other embedded resources. Every published component is
nonetheless carried through on the `subsector` index level and written to the zonal artifact
`resources/<run>/demand/{interconnect}/power_zonal_components_s{simpl}.parquet`, so the
component split stays available for reporting. Components that exist for only some regions
(`EV` and friends are published for PGE/SCE/SDGE only) align to `NaN` there.

#### Weather years

Each forecast-year file stacks 25 weather years (2000-2024) of a full hourly year.
`electricity: demand: scenario: servm_weather_years:` selects which one to use. It takes a
list with **exactly one** entry; multiple entries are reserved for stochastic scenarios
(phase 3) and currently raise `NotImplementedError`, because the demand output path is not
weather-year specific.

**Set `servm_weather_years` equal to the top-level `renewable_weather_years`.** Drawing load
and wind/solar profiles from different weather years decorrelates them and will understate
both the peak-net-load and the flexibility need. A mismatch is permitted but logs a warning.

Not every SERVM weather year has a matching renewable profile: which years the GODEEEP dataset
can supply, and at what cost in land screening, is tabulated under
[Historical weather-year availability](godeeep_weather_years) and summarised for California on
the [California model](california-model.md) page.

#### Timezone and calendar caveats

SERVM strips are in **fixed Pacific Standard Time (UTC−8) with no daylight-saving
transition**. This is not stated in the source files; it was verified empirically from the
behind-the-meter PV solar-noon centroid, which sits at hour 12.52 in December and 12.68 in
July — a DST-observing series would move by a full hour between the two. The strips are
rolled forward 8 hours to UTC before being attached.

Two calendar misalignments are accepted, and are immaterial for an hourly
capacity-expansion model, but matter if you compare hour-for-hour against another source:

1. **Monday-start synthetic calendar.** SERVM lays each year's 8760 hours on a synthetic
   calendar that starts on a Monday, so weekday-versus-weekend hours do not line up with the
   real weekdays of the planning horizon.
2. **Leap weather years.** For a leap *weather* year the SERVM strip contains February 29 and
   omits December 31, while PyPSA-USA's snapshots do the opposite (`get_snapshots` drops
   February 29 from leap planning horizons). Every hour from February 29 on therefore lands one
   calendar day later than it sat in the source file: February 29 takes the 1 March label, and
   December 30 takes the December 31 label. Every weather-driven input follows this one rule
   (`_helpers.weather_year_hours`), so the same weather hour sits on the same snapshot
   everywhere: EER demand, EIA and FERC historical demand, GODEEEP and atlite capacity factors,
   the temperature and heat-pump COP profiles built from the cutout, and the Breakthrough hydro
   profile.

The strip is mapped **positionally** onto the network's own per-period snapshots rather than
onto a synthesised `date_range` — the latter would run a day short of December 31 for the
leap planning horizons (2028, 2032, 2040). As a consequence each planning horizon must carry
exactly 8760 snapshots; a truncated snapshot window cannot be used with `profile: servm`.

## Demand Disaggregation

All of the demand sources above arrive at a coarser resolution than the network: EIA930
historical demand is reported per balancing area, while EFS and EER forecasts are reported per
state. `add_demand` distributes each zone's hourly profile across the network buses within that
zone using load-allocation factors. Every bus carries a demand weight (`load_weight`) assigned
in `build_base_network`, and `electricity: demand: bus_allocation:` selects how that weight is
computed:

- **`population`** (the default) weights each bus by 2020 Decennial Census county population.
  A county's population is split evenly across the substations in that county, and each
  substation's share is then split evenly across its buses (`build_bus_population.py`), so a
  multi-bus substation does not absorb a multiple of a single-bus substation's weight. Buses
  with no county assignment (offshore, unmapped) get weight 0.
- **`breakthrough`** reproduces the legacy behaviour by using the nominal-demand column (`Pd`)
  inherited from the 2016-vintage Breakthrough Energy base network.

Either way, a bus's allocation factor is its share of the summed weight in its state or
balancing area (state-level factors, `LAF_state`, are precomputed in `build_base_network` so
that states split across interconnects are handled consistently; balancing-area factors,
`LAF_ba`, are precomputed over the buses of the interconnect before the model footprint is cut
out, so a balancing area that the footprint cuts brings in only the share of its EIA demand
that lies inside, and a run of a whole interconnect brings in all of it). These weights are summed as
the network is aggregated to substations and clustered to `{simpl}` resolution, so demand is
allocated at the same resolution the rest of the model is built at: `add_demand` reads
`elec_s{simpl}.nc` and writes `elec_s{simpl}_dem.nc` before generators are attached in
`add_electricity`. The county-level 2020 Decennial Census population data shown below is the
same source that underpins the population layers used elsewhere in the workflow, including the
urban/rural splits used in sector-coupling studies.

:::{figure} _static/pop_layout/population.png
:width: 90%
Resident population by county from the 2020 Decennial Census (DEC Demographic and Housing
Characteristics). Demand within each state or balancing area is allocated to buses in
proportion to the population they serve.
:::

:::{figure} _static/pop_layout/urban.png
:width: 90%
Urban share of housing units by county from the 2020 Decennial Census. Urban/rural population
splits drive the disaggregation of building demands in sector-coupling studies.
:::

## Usage

The user determines whether to use historical demand years via a combination of the planning
horizons setting, and the electricity demand setting. If conducting historical simulations, the
user must select a planning horizon in the past (2018-2023) and set `profile: eia`.

If conducting forward-looking planning cases the user must set a future planning horizon —
2030, 2040, or 2050 with `profile: efs`; any of 2021, 2025, 2030, 2035, 2040, 2045, and
2050 with `profile: eer`; or any of 2026, 2028, 2030, 2032, 2035, 2037, 2040, 2042, and 2045
with `profile: servm` (California only).

For planning horizons between the EFS data years, PyPSA-USA implements a scaling factor that
interpolates between future years or scales historical demand using forecasts from the Annual
Energy Outlook (AEO).

```
scenario:
  planning_horizons: [] # Historical (2018-2023) or future year(s)

electricity:
  demand:
    profile: efs # efs, eia, eer, servm
    scenario:
      efs_case: reference # reference, medium, high
      efs_speed: moderate # slow, moderate, rapid
      eer_file: demand_EER2025_100by2050.h5 # used when profile: eer
      servm_weather_years: [2019] # used when profile: servm; exactly one year, 2000-2024
      aeo: reference
```

### Data
```{eval-rst}
.. csv-table::
   :header-rows: 1
   :widths: 22,22,22,22
   :file: datatables/demand.csv
```
