(config)=
# Configuration

## How configuration is layered

`workflow/Snakefile` loads its whole base out of the tracked
`workflow/repo_data/config/` templates, in this order:

| file | holds |
| --- | --- |
| `config.slurm.yaml` | HPC scheduler settings and the per-rule `walltime:` block |
| `config.common.yaml` | renewable/atlite plumbing that rarely changes per scenario |
| `config.plotting.yaml` | figure styling |
| `config.api.yaml` | API-key placeholders |
| `config.sector.yaml` | sector-coupling defaults |
| `config.default.yaml` | the scenario base — every user-facing knob, with defaults |

Three optional per-user overlays follow (`config/config.api.yaml`,
`config/config.slurm.yaml`, `config/config.sector.yaml`, seeded by `init_pypsa_usa.sh`), then
`config/config.site.yaml` if it exists, and whatever you pass with `--configfile` is merged last.

`config/config.site.yaml` holds paths that belong to one machine, not to a scenario, such as
the root of a local GODEEEP capacity-factor mirror (`godeeep_cf_registry: local_root:`, see
[below](godeeep_cf)). It is not seeded; copy
`workflow/repo_data/config/config.site.example.yaml`. Like everything under `workflow/config/`,
it is gitignored, so the tracked configs carry no site paths.

Because `config.default.yaml` is itself a loaded layer, **your scenario config is
an overlay, not a fork**: it only needs the keys it actually changes. Nested
mappings merge key by key; lists and scalars are replaced wholesale, so a list
you change must be restated in full.

Every top-level key is owned by exactly one file — nothing is defined twice
across layers.

The one value that does not come from a file at all is the EIA API key: `workflow/Snakefile`
reads `$EIA_API_KEY` from the environment and it takes precedence over `api: eia:` in
`config/config.api.yaml`, which keeps the secret out of the checkout entirely. The key is
optional: a default power-only run never calls the EIA API. It is only required for dynamic
fuel prices (`conventional: dynamic_fuel_price: enable: true`), sector-coupled/AEO-scaled
demand, trade cost lookups and the validation plots.

## Validation

The merged configuration is checked against `workflow/schemas/config.schema.yaml`
at parse time. The check covers the top-level structure, the enum-typed knobs
(`foresight`, `electricity: retirement`, `renewable: dataset`, clustering
algorithms, ATB scenario/model case, solver names, ...) and closes the
well-bounded sections such as `electricity:` and `model_topology:` against
unknown keys — so a misspelling like `retirment:` fails immediately instead of
silently falling back to a default several rules later. The top level itself
stays open, since Snakemake and the scenarios feature inject keys there.

(run_cf)=
## `run`

It is common conduct to analyse energy system optimisation models for **multiple scenarios** for a variety of reasons,
e.g. assessing their sensitivity towards changing the temporal and/or geographical resolution or investigating how
investment changes as more ambitious greenhouse-gas emission reduction targets are applied.

The `run` section is used for running and storing scenarios with different configurations which are not covered by [wildcards](#wildcards). It determines the path at which resources, networks and results are stored. Therefore the user can run different configurations within the same directory.

```{eval-rst}
.. literalinclude:: ../../workflow/repo_data/config/config.default.yaml
   :language: yaml
   :start-after: # docs : RUN
   :end-before: # docs :

.. csv-table::
   :header-rows: 1
   :widths: 22,7,22,33
   :file: configtables/run.csv
```


(scenario_cf)=
## `scenario`

The `scenario` section is used for setting the wildcards and defining planning horizon settings. All configurations within this section are described in [wildcards](#wildcards) with the exception of planning_horizons and foresight.

Planning horizons determines which year(s) of future demand forecast to use for your planning model. To build a multi-investment period model set multiple `planning_horizons:` years. The `foresight:` option specifies whether perfect foresight or myopic foresight optimization model is developed. In perfect foresight, a monolithic model is developed where all `planning_horizons` specified are optimized at once, e.g. future horizon values of costs and demand are incorporated into decisions made in earlier planning horizons. Myopic optimization solves each planning horizon sequentially, and passes the results forward.

```{eval-rst}
.. literalinclude:: ../../workflow/repo_data/config/config.default.yaml
   :language: yaml
   :start-after: # docs : SCENARIO
   :end-before: # docs :

.. csv-table::
   :header-rows: 1
   :widths: 22,7,22,33
   :file: configtables/scenario.csv
```

(model_topology_cf)=
## `model_topology`

The `model_topology` section selects the transmission backbone and the spatial zones the final
network is aggregated to. `transmission_network` chooses between the ReEDS zonal backbone, the
TAMU synthetic nodal network and a nodal network built from the HIFLD transmission lines; `topological_boundaries` sets the zone type used after clustering
(county, REeDS zone, state, or balancing area). Use `include` to subset the modeled footprint to
specific zones, states, or balancing authorities (mixed zone types are not supported), and
`aggregate` to pre-aggregate buses into larger regions. `interface_transmission_limits` switches
on the aggregate inter-regional transfer limits read from
`electricity: transmission_interface_limits` and requires the ReEDS backbone; the limits are
applied in `solve_network` as a per-snapshot cap on the total flow across each interface, and
constrain only the import/export links, so they are inert unless `electricity: imports` or
`electricity: exports` is enabled. See {ref}`spatial` for a worked California example
(`workflow/repo_data/config/config.california.yaml`) at both REeDS-zone and county resolution.

```{eval-rst}
.. literalinclude:: ../../workflow/repo_data/config/config.default.yaml
   :language: yaml
   :start-after: # docs : MODEL_TOPOLOGY
   :end-before: # docs :
```

(enable_cf)=
## `enable`

Top-level feature flags. `build_cutout` switches between consuming the prebuilt atlite cutouts
downloaded from Zenodo (the default) and building a fresh cutout from raw ERA5 data, which is slow
and requires a CDS API key. The optional `custom_busmap` flag makes `cluster_network` read a
user-provided busmap from `data/{interconnect}/custom_busmap_{clusters}.csv` instead of computing
one; custom busmaps must key on the bus IDs produced by the `cluster_resources` stage.

```{eval-rst}
.. literalinclude:: ../../workflow/repo_data/config/config.default.yaml
   :language: yaml
   :start-after: # docs : ENABLE
   :end-before: # docs :
```

(pudl_cf)=
## `pudl_path`

Points the build scripts at a versioned release of the [PUDL](https://catalyst.coop/pudl/)
(Public Utility Data Liberation) parquet outputs, which supply the EIA-860, EIA-923, and CEMS
tables used to build powerplants and fuel prices. Bump the version tag to pull fresher data, or
point it at a local `file://` mirror for offline runs. This key lives in `config.common.yaml`
since it rarely changes per scenario.

```{eval-rst}
.. literalinclude:: ../../workflow/repo_data/config/config.common.yaml
   :language: yaml
   :start-after: # docs : PUDL
   :end-before: # docs :
```

(snapshots_cf)=
## `snapshots`

Specifies the temporal range to build an energy system model for as arguments to [`pandas.date_range`](https://pandas.pydata.org/pandas-docs/stable/reference/api/pandas.date_range.html)

```{eval-rst}
.. literalinclude:: ../../workflow/repo_data/config/config.default.yaml
   :language: yaml
   :start-after: # docs : SNAPSHOTS
   :end-before: # docs :

.. csv-table::
   :header-rows: 1
   :widths: 22,7,22,33
   :file: configtables/snapshots.csv
```

(renewable_weather_years_cf)=
## `renewable_weather_years`

Sets the weather year(s) the renewable capacity-factor time series are built for. With
`renewable.dataset: atlite` any year with a matching cutout works; with `godeeep` this key is only
used when `renewable_scenarios` is `historical` — for future climate scenarios the year is taken
from `planning_horizons` instead. With `reeds` it must hold exactly one year in 2007-2013 or
2016-2023, the years ReEDS publishes (see [`renewable: reeds`](reeds_cf)); the workflow stops at
parse time otherwise. The optional commented `renewable_weather_years_by_horizon`
mapping assigns a different weather year to each planning horizon in multi-horizon atlite runs.

```{eval-rst}
.. literalinclude:: ../../workflow/repo_data/config/config.default.yaml
   :language: yaml
   :start-after: # docs : RENEWABLE_WEATHER_YEARS
   :end-before: # docs :
```

(renewable_scenarios_cf)=
## `renewable_scenarios`

Selects the GODEEEP climate scenario used for renewable capacity factors — one historical record
or four future climate projections. Only consumed when `renewable.dataset: godeeep`; see
[`renewable: godeeep`](#godeeep_cf) for how scenarios, years, and snapshots interact.

```{eval-rst}
.. literalinclude:: ../../workflow/repo_data/config/config.default.yaml
   :language: yaml
   :start-after: # docs : RENEWABLE_SCENARIOS
   :end-before: # docs :
```

(renewable_snapshots_cf)=
## `renewable_snapshots`

Sets the month/day window sampled within each weather year for GODEEEP-based runs. In
multi-horizon godeeep models the year itself comes from each planning horizon automatically, so
these knobs only control how much of the 8760-hour capacity-factor series is used;
`end_inclusive: true` keeps the full end day rather than stopping at midnight.

```{eval-rst}
.. literalinclude:: ../../workflow/repo_data/config/config.default.yaml
   :language: yaml
   :start-after: # docs : RENEWABLE_SNAPSHOTS
   :end-before: # docs :
```

(atlite_cf)=
## `atlite`

Define and specify the `atlite.Cutout` used for calculating renewable potentials and time-series. All options except for `features` are directly used as [`cutout parameters`](https://atlite.readthedocs.io/en/latest/ref_api.html#cutout)

```{eval-rst}
.. literalinclude:: ../../workflow/repo_data/config/config.common.yaml
   :language: yaml
   :start-after: # docs : ATLITE
   :end-before: # docs :

.. csv-table::
   :header-rows: 1
   :widths: 22,7,22,33
   :file: configtables/atlite.csv
```

(electricity_cf)=
## `electricity`

Specifies the types of generators that are included in the network, which are extendable, and the CO2 base for which the optimized reduction is relative to.

```{eval-rst}
.. literalinclude:: ../../workflow/repo_data/config/config.default.yaml
   :language: yaml
   :start-after: # docs : ELECTRICITY
   :end-before: # docs :

.. csv-table::
   :header-rows: 1
   :widths: 22,7,22,33
   :file: configtables/electricity.csv
```

(renewable_cf)=
## `renewable`

Per-technology resource and land-availability settings live in `config.common.yaml` and feed
`build_renewable_profiles`. Note that when `renewable.dataset: godeeep` is selected, the
`corine`, `natura`, and `cec` land screens below are bypassed in favor of the NREL reV
`renewable_land_access` exclusions (see [`renewable: godeeep`](#godeeep_cf)).

### `solar`
```{eval-rst}
.. literalinclude:: ../../workflow/repo_data/config/config.common.yaml
   :language: yaml
   :start-after: # docs : SOLAR
   :end-before: # docs :

.. csv-table::
   :header-rows: 1
   :widths: 22,7,22,33
   :file: configtables/solar.csv
```

### `onwind`
```{eval-rst}
.. literalinclude:: ../../workflow/repo_data/config/config.common.yaml
   :language: yaml
   :start-after: # docs : ONWIND
   :end-before: # docs :

.. csv-table::
   :header-rows: 1
   :widths: 22,7,22,33
   :file: configtables/onwind.csv
```

### `offwind`

Fixed-bottom offshore wind, screened to water depths up to `max_depth` (60 m by default) within
the configured shore-distance band.

```{eval-rst}
.. literalinclude:: ../../workflow/repo_data/config/config.common.yaml
   :language: yaml
   :start-after: # docs : OFFWIND
   :end-before: # docs :

.. csv-table::
   :header-rows: 1
   :widths: 22,7,22,33
   :file: configtables/offwind.csv
```

### `offwind_floating`

Floating offshore wind, screened to the depth band between `min_depth` and `max_depth`
(60–1300 m by default, following NREL fy22osti/83650) within the configured shore-distance band.
The BOEM offshore-wind planning-area screen (`boem_screen`) is on by default for floating sites.
The same option keys as fixed-bottom `offwind` apply.

```{eval-rst}
.. literalinclude:: ../../workflow/repo_data/config/config.common.yaml
   :language: yaml
   :start-after: # docs : OFFWIND_FLOATING
   :end-before: # docs :
```

### `hydro`

Configures the hydro fleet attached from EIA-860 capacity and atlite inflow time series.
`carriers` selects which hydro types are modeled: `ror` (run-of-river), `PHS` (pumped hydro
storage), and `hydro` (reservoir hydro). The optional commented `PHS_max_hours` overrides the
pumped-storage duration that otherwise comes from the cost tables.

```{eval-rst}
.. literalinclude:: ../../workflow/repo_data/config/config.common.yaml
   :language: yaml
   :start-after: # docs : HYDRO
   :end-before: # docs :
```

### `EGS`

Options for Enhanced Geothermal Systems supply curves (used when `EGS` is listed under
`electricity: extendable_carriers: Generator`). `dispatch` selects baseload (constant output) or
flexible (dispatchable) operation, `drilling_cost` picks the `base` or `advanced` drilling-cost
column of the EGS supply curves, and `seismic_exclusion` applies the seismic-risk mask to
candidate sites. The underlying supply-curve and profile methodology is to be detailed in a
forthcoming publication.

```{eval-rst}
.. literalinclude:: ../../workflow/repo_data/config/config.common.yaml
   :language: yaml
   :start-after: # docs : EGS
   :end-before: # docs :
```

(godeeep_cf)=
### `renewable: godeeep`

PyPSA-USA supports three sources for renewable capacity-factor time series, selected via `renewable.dataset` in `config.common.yaml` (the third, `reeds`, is described in [`renewable: reeds`](reeds_cf)):

- `atlite` — runtime computation of capacity factors from ERA5 cutouts, weighted by Copernicus / CORINE land-use exclusions (the legacy default; see [Renewable Capacity Factors](renewable_cfs) under Model Data).
- `godeeep` — pre-computed regional climate-model capacity factors from the [GODEEEP](https://www.pnnl.gov/projects/godeeep) (Grid Operations, Decarbonization, Environmental and Energy Equity Platform) dataset, weighted at runtime by NREL reV land-access exclusions.

The `godeeep` path consumes two file families:

- **Compressed GODEEEP capacity factors** — per-cell hourly capacity factors on the GODEEEP Lambert Conformal grid, uint8-quantized and zlib-compressed (~12× smaller than the raw aggregated files; ~350 MB per solar year, ~800 MB per wind year). One file per `(tech, hub height, scenario, year)`, retrieved by `rule retrieve_godeeep_cf` from the sources declared in `godeeep_cf_registry` (see below).
- **NREL land-access artifacts** ([10.5281/zenodo.20127899](https://doi.org/10.5281/zenodo.20127899)) — `avail_{tech}_{access}[_cec|_boem].nc` per-cell availability rasters and `caps_{tech}_{access}[_cec|_boem].nc` per-bus rollups (`weight`, `p_nom_max`, `potential`, `average_distance`, and `underwater_fraction` for offshore).

#### How capacity-factor files are retrieved

Capacity-factor files are no longer downloaded from inside `build_renewable_profiles`. A dedicated
rule, `retrieve_godeeep_cf`, places each file, driven by the `godeeep_cf_registry` block of
`config.common.yaml`. The registry is an *ordered* list of sources — a local mirror and Zenodo —
and each source declares exactly which `(dataset key, year)` pairs it holds. The first source
declaring the requested pair wins.

There are **no fallback paths**: no default hub height, no nearest-year substitution, no swap to an
unscreened variant. A request for a dataset or year that no source declares fails at snakemake
parse time with an error naming the dataset key, the requested year and the years available from
each source. Local hits are symlinked into the run's `data/` directory (set `copy_local: true` to
copy instead) and verified against the mirror's `SHA256SUMS` manifest before use.

#### Which data is available

Dataset keys are `{tech}{wind_height}_{scenario}_compressed`. The shipped registry lists a
`local` mirror first and Zenodo second. The local source has no path in the tracked config: it
takes `godeeep_cf_registry: local_root:`, which you set in `workflow/config/config.site.yaml`
(see [How configuration is layered](config)):

```yaml
godeeep_cf_registry:
  local_root: /path/to/GoDEEEP_Capacity_Factors_compressed
```

A leading `~` is expanded, and a relative path is resolved against the directory snakemake runs
in (`workflow/`). When `local_root` is unset, the `GODEEEP_LOCAL_ROOT` environment variable is
read instead, which serves checkouts that have no site file (a fresh clone, a git worktree):

```console
export GODEEEP_LOCAL_ROOT=/path/to/GoDEEEP_Capacity_Factors_compressed
```

With neither set the local source is inactive: requests fall through to Zenodo, and a year only
the mirror holds fails at parse time with a message saying to set `local_root`. A `local` source
that sets its own `root:` uses it and ignores both.

A year that both sources declare (historical 2012) is then taken from Zenodo, with a warning,
because the Zenodo file is not guaranteed to match the mirror's: the 2012 files are not
byte-identical. The resolved source is a parameter of `retrieve_godeeep_cf`, so snakemake
retrieves the file again once you set the root. Under `--rerun-triggers mtime` (the default of
`run_slurm_weather_years.sh`) parameters are ignored: delete
`workflow/data/godeeep/<scenario>/<file>` to switch source.

| Dataset key | `godeeep_wind_height` | Local mirror | Zenodo |
|---|---|---|---|
| `solar_historical_compressed` | — | 1980–2022 | 2012 only ([20127513](https://doi.org/10.5281/zenodo.20127513)) |
| `wind_100m_historical_compressed` | `"_100m"` | 1980–2022 | not published |
| `wind_125m_historical_compressed` | `"_125m"` | 1980–2022 | 2012 only ([20127520](https://doi.org/10.5281/zenodo.20127520)) |
| `solar_rcp45hotter_compressed` | — | — | 2030 / 2040 / 2050 ([20127523](https://doi.org/10.5281/zenodo.20127523)) |
| `solar_rcp45cooler_compressed` | — | — | 2030 / 2040 / 2050 ([20127562](https://doi.org/10.5281/zenodo.20127562)) |
| `solar_rcp85hotter_compressed` | — | — | 2030 / 2040 / 2050 ([20127589](https://doi.org/10.5281/zenodo.20127589)) |
| `solar_rcp85cooler_compressed` | — | — | 2030 / 2040 / 2050 ([20127633](https://doi.org/10.5281/zenodo.20127633)) |
| `wind_125m_rcp45hotter_compressed` | `"_125m"` | — | **not published** (record 20127545 returns HTTP 404) |
| `wind_125m_rcp45cooler_compressed` | `"_125m"` | — | 2030 / 2040 / 2050 ([20127572](https://doi.org/10.5281/zenodo.20127572)) |
| `wind_125m_rcp85hotter_compressed` | `"_125m"` | — | 2030 / 2040 / 2050 ([20127604](https://doi.org/10.5281/zenodo.20127604)) |
| `wind_125m_rcp85cooler_compressed` | `"_125m"` | — | 2030 / 2040 / 2050 ([20127645](https://doi.org/10.5281/zenodo.20127645)) |

Notable gaps:

- **Full historical coverage (1980–2022) requires the local mirror.** From Zenodo the historical
  scenario is a single year, 2012.
- **100 m hub-height wind exists only on the local mirror.** Zenodo publishes 125 m only.
- **`rcp45hotter` is solar-only.** The corresponding 125 m wind record was never registered, so the
  registry declares it with an empty year list; requesting it fails with `available years: (none)`
  rather than silently downloading nothing.

The full GODEEEP archive also has an 80 m wind set (1980–2022, sha256-verified alongside the rest), but
it is not yet wired into `godeeep_cf_registry` and the workflow accepts only `"_100m"` and
`"_125m"` for `godeeep_wind_height`. (`"_80m"` was the silent default behind
[#803](https://github.com/PyPSA/pypsa-usa/issues/803) and is now rejected.)

```{eval-rst}
.. literalinclude:: ../../workflow/repo_data/config/config.common.yaml
   :language: yaml
   :start-after: # docs : GODEEEP_CF_REGISTRY
   :end-before: # docs :
```

#### Configuring a godeeep run

A complete godeeep configuration requires four config blocks beyond the standard `electricity:` / `clustering:` settings:

1. **Dataset selection** (`config.common.yaml`):

   ```yaml
   renewable:
     dataset: godeeep    # set to atlite for the ERA5 + CORINE workflow
   ```

2. **Scenario and year selection**. The GODEEEP dataset has a historical scenario and four future
   climate scenarios (`rcp45hotter`, `rcp45cooler`, `rcp85hotter`, `rcp85cooler`) at planning
   horizons 2030 / 2040 / 2050. Historical years run 1980–2022 via the local mirror; from Zenodo only
   2012 is available. Any `(scenario, year)` outside the table above fails at parse time.

   ```yaml
   renewable_scenarios: ["rcp45cooler"]   # one of: historical | rcp45hotter | rcp45cooler | rcp85hotter | rcp85cooler
   renewable_weather_years: [2012]        # used only when scenario == historical
   ```

   Future-scenario years come from the `planning_horizons` wildcard (under `scenario:`); the historical year comes from `renewable_weather_years`.

   Wind runs must also set the hub height, which has **no default** — leaving it unset fails the
   run:

   ```yaml
   godeeep_wind_height: "_125m"   # "_100m" (local mirror only) | "_125m" (local mirror + Zenodo)
   ```

3. **Snapshots** — the temporal slice within the chosen year. For godeeep this controls how much of the 8760-hour GODEEEP CF is sampled:

   ```yaml
   renewable_snapshots:
     start_month: 1
     start_day: 1
     end_month: 12
     end_day: 31
     end_inclusive: true    # include the full end day, not just up to 00:00
   ```

4. **NREL land-access exclusions** (required when `renewable.dataset: godeeep`; the workflow raises if `renewable_land_access` is unset):

```{eval-rst}
.. literalinclude:: ../../workflow/repo_data/config/config.common.yaml
   :language: yaml
   :start-after: # docs : NREL_EXCLUSION
   :end-before: # docs :

.. csv-table::
   :header-rows: 1
   :widths: 22,7,22,33
   :file: configtables/nrel_exclusion.csv
```

The `_cec` and `_boem` variants overlay additional regulatory screens on top of the base NREL availability raster: California Energy Commission Wind/Solar BaseScreen for onshore solar/wind in CA, and BOEM offshore wind planning areas for offshore. Outside their applicable region the variant equals the base.

(reeds_cf)=
### `renewable: reeds`

`renewable.dataset: reeds` builds the onshore wind, offshore wind (fixed and floating) and utility PV
profiles from the NREL ReEDS supply curves and hourly capacity factors (Zenodo records 18827074,
18826700 and 18826680, fetched by `rule retrieve_reeds_vre_file`):

- **Sites and capacity** — every ReEDS supply-curve site is placed in the `s{simpl}` bus region that
  contains it; `p_nom_max` is the sum of the site capacities and the bus profile their
  capacity-weighted mean. The supply-curve and CF variant follows `renewable_land_access`
  (`reference` | `limited` | `open`). Fixed-bottom and floating offshore wind share ReEDS's offshore
  curve and are split at the `max_depth` / `min_depth` of `renewable: offwind` /
  `offwind_floating` (60 m) using GEBCO.
- **Weather years** — only one year, from 2007-2013 or 2016-2023 (the years ReEDS publishes, the same
  rule as EER demand). The profile is reused for every planning horizon.
- **Time zone** — ReEDS time stamps carry explicit UTC offsets and are converted to the model's naive
  UTC snapshots; the published tables are UTC (solar output peaks at solar noon in UTC), so no
  hours move. A table at another offset would be rolled onto the UTC hours of the year, as the EER
  demand reader rolls its CST data. Leap weather years hold 8760 hours (1 January to 30 December):
  their Feb 29 hours take the 1 March labels, as for GODEEEP and EER demand.
- **Solar** — ReEDS UPV profiles are per MW DC; each site's profile is multiplied by the inverter
  loading ratio 1.34 and clipped at 1, giving the per MW AC basis of the capacity and the ATB costs.

The land screens of `renewable: onwind/solar/offwind` (`corine`, `natura`, `cec`, `boem_screen`,
depth and shore distances) do not apply; ReEDS's supply curves carry their own reV exclusions.

(offshore_shape_cf)=
## `offshore_shape`

Selects the offshore region polygons used to delineate offshore wind resource areas: `eez` uses
the federal Exclusive Economic Zone shapes (the default, covering all coasts), while `ca_osw`
restricts offshore development to the California offshore wind areas.

```{eval-rst}
.. literalinclude:: ../../workflow/repo_data/config/config.common.yaml
   :language: yaml
   :start-after: # docs : OFFSHORE_SHAPE
   :end-before: # docs :
```

(offshore_network_cf)=
## `offshore_network`

Controls the density of the synthetic offshore network: `bus_spacing` sets the distance in meters
between adjacent offshore buses, which determines how many offshore wind connection points are
created along the offshore shapes.

```{eval-rst}
.. literalinclude:: ../../workflow/repo_data/config/config.common.yaml
   :language: yaml
   :start-after: # docs : OFFSHORE_NETWORK
   :end-before: # docs :
```

(conventional_cf)=
## `conventional`

Options for existing conventional (thermal) generators: unit commitment, must-run minimum loading and time-varying fuel prices. All of them are off by default.

```{eval-rst}
.. literalinclude:: ../../workflow/repo_data/config/config.default.yaml
   :language: yaml
   :start-after: # docs : CONVENTIONAL
   :end-before: # docs :

.. csv-table::
   :header-rows: 1
   :widths: 22,7,22,33
   :file: configtables/conventional.csv
```

(lines_cf)=
## `lines`
```{eval-rst}
.. literalinclude:: ../../workflow/repo_data/config/config.default.yaml
   :language: yaml
   :start-after: # docs : LINES
   :end-before: # docs :

.. csv-table::
   :header-rows: 1
   :widths: 22,7,22,33
   :file: configtables/lines.csv
```

(links_cf)=
## `links`

```{eval-rst}
.. literalinclude:: ../../workflow/repo_data/config/config.default.yaml
   :language: yaml
   :start-after: # docs : LINKS
   :end-before: # docs :

.. csv-table::
   :header-rows: 1
   :widths: 22,7,22,33
   :file: configtables/links.csv
```

(co2_cf)=
## `co2`

The `co2` section specifies whether the model may use underground storage to sequester captured CO2 or not. In case underground storage is specified, each node (composing the network) has a specific storage potential and a cost associated with it. The storage potential (in tonnes) is calculated by aggregating all the underlying storage potentials of the U.S. counties encompassed in the node's geographical area. Counties that are only partially covered by the node's geographical area have their potential fractionated accordingly. The storage cost (in $/tonne) is calculated by weighting the potential with the cost of each county encompassed. The dataset containing information about underground CO2 storage potentials and costs at a county level (and used in PyPSA-USA) was provided by Edna Calzado at The University of Texas (Austin), which was derived from the Roads to Removal project (https://roads2removal.org). To get an illustration, enabling underground co2 storage for a sector-less network will render its topography similar to <a href = "_static/CCTS/pypsa-usa_sector-less_with_underground_co2_storage.svg" target = "_blank">this</a>, while for a sector-based network will render its topography similar to <a href = "_static/CCTS/pypsa-usa_sector-based_with_underground_co2_storage.svg" target = "_blank">this</a>. As a reference, disabling underground co2 storage (i.e. no CCTS), a sector-less network has a topography similar to <a href = "_static/CCTS/pypsa-usa_sector-less_without_CCTS.svg" target = "_blank">this</a>, while a sector-based network has a topography similar to <a href = "_static/CCTS/pypsa-usa_sector-based_without_CCTS.svg" target = "_blank">this</a>.

:::{figure} _static/CCTS/pypsa-usa_sector-less_with_underground_co2_storage.svg
:width: 90%
:alt: Sector-less network topology with underground CO2 storage

Sector-less network with underground CO2 storage enabled.
:::

:::{figure} _static/CCTS/pypsa-usa_sector-based_with_underground_co2_storage.svg
:width: 90%
:alt: Sector-based network topology with underground CO2 storage

Sector-based network with underground CO2 storage enabled.
:::

:::{figure} _static/CCTS/pypsa-usa_sector-less_without_CCTS.svg
:width: 90%
:alt: Sector-less network topology without CCTS

Reference: sector-less network without CCTS.
:::

:::{figure} _static/CCTS/pypsa-usa_sector-based_without_CCTS.svg
:width: 90%
:alt: Sector-based network topology without CCTS

Reference: sector-based network without CCTS.
:::

In addition, the section specifies whether the model may transport captured CO2 between nodes or not. In case transportation is specified, a network of CO2 pipelines is built based on the electricity grid layout represented in PyPSA-USA to determine where/how to build pipelines to connect nodes. To get an illustration, enabling co2 transport for a sector-less network will render its topography similar to <a href = "_static/CCTS/pypsa-usa_sector-less_with_underground_co2_storage_and_co2_transport.svg" target = "_blank">this</a>, while for a sector-based network will render its topography similar to <a href = "_static/CCTS/pypsa-usa_sector-based_with_underground_co2_storage_and_co2_transport.svg" target = "_blank">this</a>.

:::{figure} _static/CCTS/pypsa-usa_sector-less_with_underground_co2_storage_and_co2_transport.svg
:width: 90%
:alt: Sector-less network topology with CO2 storage and transport

Sector-less network with underground CO2 storage and CO2 transport.
:::

:::{figure} _static/CCTS/pypsa-usa_sector-based_with_underground_co2_storage_and_co2_transport.svg
:width: 90%
:alt: Sector-based network topology with CO2 storage and transport

Sector-based network with underground CO2 storage and CO2 transport.
:::

```{eval-rst}
.. literalinclude:: ../../workflow/repo_data/config/config.default.yaml
   :language: yaml
   :start-after: # docs : CO2
   :end-before: # docs :

.. csv-table::
   :header-rows: 1
   :widths: 22,7,22,33
   :file: configtables/co2.csv
```

(dac_cf)=
## `dac`

The `dac` section specifies whether the model should use Direct Air Capture (DAC) or not to capture emitted CO2. DAC may operate in a multitude of scenarios depending on different granularities (or scopes) and whether the model is based on sectors or not.

For a sector-less model:

   - When `granularity` is set to `node`, each node (composing the network) has a specific "air atmosphere" into which all the processes belonging to the node emit CO2. For each node, DAC is built to capture CO2 from its "air atmosphere". To get an illustration, setting `granularity` to `node` will render the topography of a sector-less network similar to <a href = "_static/CCTS/pypsa-usa_sector-less_with_underground_co2_storage_and_co2_transport_and_dac_node-based.svg" target = "_blank">this</a>.

   - When `granularity` is set to `state`, each U.S. state (represented in the network) has a specific "air atmosphere" into which all the processes of the nodes belonging to the state emit CO2. For each node, DAC is built to capture CO2 from the state "air atmosphere" it belongs to. To get an illustration, setting `granularity` to `state` will render the topography of a sector-less network similar to <a href = "_static/CCTS/pypsa-usa_sector-less_with_underground_co2_storage_and_co2_transport_and_dac_state-based.svg" target = "_blank">this</a>.

   - When `granularity` is set to `nation`, the model only has one single "air atmosphere" into which all the processes of all the nodes emit CO2. For each node, DAC is built to capture CO2 from this "air atmosphere". To get an illustration, setting `granularity` to `nation` will render the topography of a sector-less network similar to <a href = "_static/CCTS/pypsa-usa_sector-less_with_underground_co2_storage_and_co2_transport_and_dac_nation-based.svg" target = "_blank">this</a>.

:::{figure} _static/CCTS/pypsa-usa_sector-less_with_underground_co2_storage_and_co2_transport_and_dac_node-based.svg
:width: 90%
:alt: Sector-less network with node-granularity DAC

Sector-less network with DAC at `node` granularity.
:::

:::{figure} _static/CCTS/pypsa-usa_sector-less_with_underground_co2_storage_and_co2_transport_and_dac_state-based.svg
:width: 90%
:alt: Sector-less network with state-granularity DAC

Sector-less network with DAC at `state` granularity.
:::

:::{figure} _static/CCTS/pypsa-usa_sector-less_with_underground_co2_storage_and_co2_transport_and_dac_nation-based.svg
:width: 90%
:alt: Sector-less network with nation-granularity DAC

Sector-less network with DAC at `nation` granularity.
:::

For a sector-based model:

   - When `granularity` is set to `node`, each sector/node pair has a specific "air atmosphere" into which all the processes belonging to the sector/node pair emit CO2. For each sector/node pair, DAC is built to capture CO2 from its "air atmosphere". To get an illustration, setting `granularity` to `node` will render the topography of a sector-based network similar to <a href = "_static/CCTS/pypsa-usa_sector-based_with_underground_co2_storage_and_co2_transport_and_dac_node-based.svg" target = "_blank">this</a>.

   - When `granularity` is set to `state`, each sector/U.S. state pair has a specific "air atmosphere" into which all the processes of the nodes belonging to the state emit CO2. For each sector/node pair, DAC is built to capture CO2 from the sector/state pair's "air atmosphere" it belongs to. To get an illustration, setting `granularity` to `state` will render the topography of a sector-based network similar to <a href = "_static/CCTS/pypsa-usa_sector-based_with_underground_co2_storage_and_co2_transport_and_dac_state-based.svg" target = "_blank">this</a>.

   - Given that a `granularity` set to `nation` does not make sense in a sector-based model, it defaults to `node` in this case.

:::{figure} _static/CCTS/pypsa-usa_sector-based_with_underground_co2_storage_and_co2_transport_and_dac_node-based.svg
:width: 90%
:alt: Sector-based network with node-granularity DAC

Sector-based network with DAC at `node` granularity.
:::

:::{figure} _static/CCTS/pypsa-usa_sector-based_with_underground_co2_storage_and_co2_transport_and_dac_state-based.svg
:width: 90%
:alt: Sector-based network with state-granularity DAC

Sector-based network with DAC at `state` granularity.
:::

```{eval-rst}
.. literalinclude:: ../../workflow/repo_data/config/config.default.yaml
   :language: yaml
   :start-after: # docs : DAC
   :end-before: # docs :

.. csv-table::
   :header-rows: 1
   :widths: 22,7,22,33
   :file: configtables/dac.csv
```

(costs_cf)=
## `costs`

Selects the capital- and operating-cost assumptions: the NREL Annual Technology Baseline (ATB)
scenario used for capex/FOM, the EIA Annual Energy Outlook (AEO) case used for fuel-price
escalation, and policy incentives (tax credits of the ATB model case, optionally overridden per
carrier and build year; emission prices; per-carrier availability years and build-rate caps).
Processed cost tables are written to `resources/costs/costs_{year}.csv`.

```{eval-rst}
.. literalinclude:: ../../workflow/repo_data/config/config.default.yaml
   :language: yaml
   :start-after: # docs : COSTS
   :end-before: # docs :

.. csv-table::
   :header-rows: 1
   :widths: 22,7,22,33
   :file: configtables/costs.csv
```

(ucap_cf)=
## `ucap`

The `ucap` section applies an Unforced Capacity (UCAP) derate to conventional generators for
resource-adequacy accounting: each carrier's capacity is derated by its Forced Outage Rate (FOR),
implemented as `p_max_pu = 1 - FOR`. Enable it when reserve-margin constraints should be met with
outage-derated rather than installed capacity. Rates are given in percent per carrier.

```{eval-rst}
.. literalinclude:: ../../workflow/repo_data/config/config.common.yaml
   :language: yaml
   :start-after: # docs : UCAP
   :end-before: # docs :
```

(sector_cf)=
## `sector`

Sector-coupling options (natural gas, heating, service, transport, and industrial demand) are
documented on the dedicated [sector configuration page](#sectors).

(clustering_cf)=
## `clustering`


Each clustering and interconnection option will have a different number of minimum nodes which can be clustered to, an error will be thrown in `cluster_network` notifying you of that number if you have selected a value too low.

Cleaned and labeled REeDs Shapes are pulled from this github repository: https://github.com/pandaanson/NYU-law-work

Note the naming trap: the `simplify_network:` config block feeds the rule named `cluster_resources`
(the historical rule name `simplify_network` no longer exists), while `cluster_network:` feeds the
rule of the same name. The `temporal:` block is the primary temporal-resolution knob for solved
networks.

```{eval-rst}
.. literalinclude:: ../../workflow/repo_data/config/config.default.yaml
   :language: yaml
   :start-after: # docs : CLUSTERING
   :end-before: # docs :

.. csv-table::
   :header-rows: 1
   :widths: 22,7,22,33
   :file: configtables/clustering.csv
```

(solving_cf)=
## `solving`

```{eval-rst}
.. literalinclude:: ../../workflow/repo_data/config/config.default.yaml
   :language: yaml
   :start-after: # docs : SOLVING
   :end-before: # docs :

.. csv-table::
   :header-rows: 1
   :widths: 22,7,22,33
   :file: configtables/solving.csv
```

### Tracing large solver bounds

If HiGHS reports large bounds, set `solving.options.report_bounds_above` to
`1000000` in the scenario overlay and inspect the solve log. For each variable
lower or upper bound and constraint right-hand side (RHS) that meets the
threshold in absolute value, the log gives the group count and the signed
value and coordinates of its largest example. For instance, an entry for
`Generator-fix-p-upper` points to a dispatch limit, whereas `Generator-p_nom`
is a capacity variable. Check the units and the underlying data before
changing the formulation. A large value alone does not establish a problem.

The scan runs after the scenario constraints are added, before solver
presolve. It ignores unbounded and masked entries and changes neither
the model nor solver tolerances. Omit the option to skip the scan.

(solver_blocks)=
### Choosing a solver options block

`solving: solver: options` names one block of `solver_options`; the block is passed to the
solver as it is. The shipped blocks, and what a benchmark on a US-wide electricity model
(134 zones, one investment period, 8 CPUs; issue #1014) says about them:

| block | solver and method | use it for |
|---|---|---|
| `gurobi-default` | Gurobi barrier, no crossover | the default with a Gurobi licence, at any size |
| `gurobi-pdhg` | Gurobi PDHG (first order) on CPU | opt-in; faster than barrier only at mid size (5 M rows), slower or not converging at other sizes |
| `gurobi-pdhg-gpu` | Gurobi PDHG on one NVIDIA GPU | large LPs when a GPU is available: 48 min against 3 h 45 min for barrier on a 41 M-row LP |
| `highs-default` | HiGHS HiPO (parallel interior point) with crossover | the default without a commercial licence |
| `highs-ipx` | HiGHS IPX with crossover, the default before HiPO | environments without `highspy-extras`; single-threaded (`threads: 1`), and it did not finish a 5 M-row LP in 2 h |
| `highs-pdlp`, `highs-hipdlp` | HiGHS first-order solvers | experimental; neither converged on any benchmark model, the tutorial included |

- **Change `name` and `options` together.** The block is passed to the solver named in
  `solving: solver: name`, so switching solver means setting both, for example
  `solving: {solver: {name: highs, options: highs-default}}`. Setting only `name: highs`
  leaves `options: gurobi-default` selected, and the configuration check stops the run:
  it refuses a block whose name starts with another solver's name. (HiGHS would
  otherwise skip Gurobi's option names with a warning and solve with its own defaults.)
- **HiPO needs `highspy-extras`.** It is installed with the environment
  (`highspy[extras]`). Selecting `highs-default` without it fails in HiGHS; use `highs-ipx`.
  On Linux systems older than glibc 2.24 (RHEL or CentOS 7, for example) there is no
  prebuilt `highspy` 1.16 wheel and both packages are built from source; see
  {ref}`install_highs_source` for what that build needs.
- **`threads` is capped at the job's cores.** The block's `threads` sets how many cores the
  solve rule asks Snakemake for. When Snakemake gives the rule fewer (a smaller
  `--cores`/`-j`), `solve_network` lowers the solver's `threads` to match and logs it. A block without a `threads` entry is not capped: the rule asks for 4 cores and the solver uses its own default.
- **PDHG gives a looser solution than barrier.** At the shipped tolerances (1e-4) the
  objective was within 2e-4 of the barrier objective and a few hundred MW of capacity moved
  between near-equivalent options. It applies to LPs only (no unit commitment with integer
  variables) and returns no basic solution. Tighten `PDHGConvTol`, `PDHGRelTol` and
  `PDHGAbsTol` if capacities must be closer.
- **`gurobi-pdhg-gpu` needs Gurobi's GPU build.** The PyPI `gurobipy` has no GPU support:
  download the GPU build of the same major version from the Gurobi download centre
  ("Gurobi Optimizer for GPUs"; the Python wheel is named `gurobipy-<version>+cu<cuda>`) and
  install it over the pinned `gurobipy`. It needs an NVIDIA GPU with CUDA compute capability
  7.0 or higher and a current driver, not a CUDA toolkit. With the PyPI wheel, or without a
  usable GPU, Gurobi prints `Not a GPU build - running on CPU instead` or
  `GPU not found - running on CPU instead` and solves on the CPU without failing, so check
  the solver log for `Start PDHG on GPU`.
- **Memory.** In the benchmark the peak of a solve job was the model build, not the
  solver, for Gurobi (5 GB at 5 M rows, 35 GB at 41 M rows); PDHG did not lower it.

(walltime_cf)=
## `walltime`

Per-rule wall-time overrides consumed as Snakemake `walltime` resources and forwarded to
`sbatch --time` by `workflow/run_slurm.sh` (through `workflow/slurm_submit.sh`). This is the single source for per-rule wall times;
it lives in `config.slurm.yaml` (renamed from `config.cluster.yaml`, whose name collided with
the `{clusters}` wildcard and the `clustering:` section). Rules not listed here fall back to
per-rule defaults defined in the workflow. Local runs ignore these values.

Not to be confused with `solving: walltime:`, which caps the *solver*, not the scheduler job.

```{eval-rst}
.. literalinclude:: ../../workflow/repo_data/config/config.slurm.yaml
   :language: yaml
   :start-after: # docs : WALLTIME
   :end-before: # docs :
```

(custom_files_cf)=
## `custom_files`

Bring-your-own network or cost inputs. When `activate: true`, `prepare_network` loads
`network_name` from `files_path` in place of the `cluster_network` output (and expects a
`costs_2030.csv` alongside it), letting you solve an externally-modified network with the standard
solve pipeline.

```{eval-rst}
.. literalinclude:: ../../workflow/repo_data/config/config.default.yaml
   :language: yaml
   :start-after: # docs : CUSTOM_FILES
   :end-before: # docs :
```

(plotting_cf)=
## `plotting`

```{eval-rst}
.. literalinclude:: ../../workflow/repo_data/config/config.plotting.yaml
   :language: yaml

.. csv-table::
   :header-rows: 1
   :widths: 22,7,22,33
   :file: configtables/plotting.csv
```
