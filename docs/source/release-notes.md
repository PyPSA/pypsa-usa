(release-notes)=
# Release Notes

## Upcoming release (in development)

### Breaking changes

- **`costs: regional_multipliers` is now `costs: regional`.** The block is split by what each
  setting does, and the multiplier source is named:

  ```yaml
  costs:
    regional:
      capex_multipliers:                 # scale overnight capex by location
        source: reeds_county             # reeds_county | eia_state | none
        column_to_tech: {...}            # used by reeds_county
      renewable_interconnection_costs:   # ReEDS per-site cost for wind and solar
        enable: false
        reinforcement_component: auto    # auto | true | false
  ```

  | Old key under `costs: regional_multipliers` | New key under `costs: regional` |
  |---|---|
  | `enable: true` | `capex_multipliers: source: reeds_county` |
  | `enable: false` | `capex_multipliers: source: eia_state` |
  | `column_to_tech` | `capex_multipliers: column_to_tech` |
  | `renewable_interconnection` | `renewable_interconnection_costs: enable` |
  | `renewable_interconnection_reinforcement` | `renewable_interconnection_costs: reinforcement_component` |

  A config that still has `costs: regional_multipliers` stops when it is read, with this
  mapping in the error. Translated this way a config gives the same results, with one
  exception: the interconnection cost no longer needs the county multipliers. With
  `enable: false` the old `renewable_interconnection: true` was ignored; set
  `renewable_interconnection_costs: enable: false` to keep it off. Two settings are new:
  `source: none` applies no regional capex multiplier at all (the EIA state multipliers could
  not be turned off before), and the interconnection cost can be used with `source: eia_state`
  or `none`.
- **`costs: ptc_modifier` is grossed up by the tax rate, as ATB and ReEDS do.**
  A production tax credit set through the override was levelized as
  `credit * CRF(recovery period) / CRF(10 years)`; ATB, the source of the
  default `ptc_per_mwh`, divides the same expression by `1 - tax rate`
  (25.74%), because a credit comes off the tax bill while the marginal cost it
  lowers is pre-tax revenue. `tax_credits.levelize_ptc` now applies it, so any
  scenario with `ptc_modifier` set sees a credit 34.7% larger than before, and
  entering ATB's own credit (33 USD/MWh less its 3% transfer discount)
  reproduces ATB's value. Enter the credit as received, after any transfer or
  tax-equity discount. The rate is the new `costs: ptc_tax_rate` (default
  0.2574), applied to every carrier with a `ptc_modifier`; `0` restores the
  earlier values. The default config (`ptc_modifier: null`) is unchanged.
- **A `ptc_modifier` on a carrier without a cost recovery period is levelized
  over its lifetime.** It was applied un-levelized for the whole operating
  life. `load_costs` now warns and uses the lifetime, and raises if the cost
  table gives neither.

### New features

- **`clustering.resolution` sets the spatial resolution of each asset class.** A new block
  sets, per asset class (thermal, renewable, hydro, storage) and per axis (`existing`,
  `new_build`), whether assets keep their own row (`base`), are merged per `{simpl}` region
  (`resource_region`) or per cluster bus (`cluster`); see {ref}`clustering-resolution`.
  Invalid cells are rejected when the workflow starts, each with the reason.
  - **Results do not move by default.** The default block is what a plain integer
    `{clusters}` always meant (formerly `m`): existing thermal plants and storage merged per
    cluster bus, renewables per `{simpl}` region, hydro per `{simpl}` bus. `all` still keeps every
    row on a network that keeps its lines, and still merges every asset class per zone on a
    transport model (`transmission_network: reeds`).
  - **The letters `m`/`s`/`c`/`a` are deprecated** for one release: each is translated into
    a fixed block, with a warning. A lettered `scenario: clusters` entry together with a
    non-default block is an error; a lettered network outside `scenario: clusters` (as
    `docs_figures` builds) takes the block of its letter.
    `clustering: cluster_network: exclude_carriers` is deprecated the same way (each generator
    carrier becomes an override at its native level; a storage carrier listed there follows
    `existing.storage`, as storage always did). One edge case changed: with `N` equal to the
    number of `{simpl}` buses and no generator carrier left to merge (`Na`, for one), storage
    is now merged per bus, where clustering used to be skipped.
  - New thermal capacity is still a copy of each existing extendable thermal row, so with
    `existing.thermal: base` the copies are per unit; a warning says so.
  - `cluster_network` writes the resolved block into `n.meta["clustering_resolution"]` and
    records it next to the network (`elec_s{simpl}_c{clusters}.resolution.yaml`); a stamp file
    per block among its inputs makes a changed block rebuild the clustered network even under
    `--rerun-triggers mtime`, while a dry run with another block leaves a finished run up to
    date;
    `add_extra_components` refuses a network clustered under another block. The first run
    after this change rebuilds `cluster_network` once in every existing run directory.
  - Generators and storage units carry three new string columns, `resource_region`,
    `region_level` and `cf_source`, naming the `{simpl}` region and the capacity-factor rows
    of each row ({doc}`model-components`). No value the model reads changes.
  - The tutorial merges every asset class per cluster bus (an explicit block, the former
    `4s`), which makes its network smaller than before: renewables are merged per cluster
    bus instead of being kept per `{simpl}` region.

### Correctness fixes

These change results for the runs they affect.

- **The ReEDS wind and solar interconnection cost leaves out network reinforcement on
  county networks** (issue #1015). With
  `costs: regional: renewable_interconnection_costs: enable: true` the per-site cost was
  ReEDS's total, which includes network reinforcement: upgrades of the existing grid between
  the point of interconnection and a load centre. On a network with
  `model_topology: topological_boundaries: county` the model's own expandable lines already
  represent those upgrades, so the cost was counted twice; ReEDS drops it at county
  resolution for the same reason. The new
  `reinforcement_component: auto | true | false` (default `auto`) decides:
  `auto` leaves reinforcement out with `county` boundaries (spur line + point of
  interconnection, plus the radial export cable offshore) and keeps it with `reeds_zone` and
  `state`, where no model line covers upgrades inside a zone; `true` and `false` override
  this. Results therefore change only for county runs, or with an explicit `false`: with
  the default `topological_boundaries: reeds_zone` the cost is the ReEDS total, as before.
  On land reinforcement is most of the total: without it the median site falls from about
  453,000 to 63,000 USD/MW (2023 USD). An explicit `true` while the interconnection cost is
  off is rejected when the config is read. Snakemake's default rerun triggers rebuild every
  `profile_{tech}_s{simpl}.nc` once (the rule has a new param and its script changed).
  Under `--rerun-triggers mtime` existing profiles are kept; `add_electricity` then stops
  with an error if a profile's interconnection cost was built with the other reinforcement
  setting, until `build_renewable_profiles` is rerun.
- **A balancing area cut by the model footprint brings in only its share of EIA demand**
  (`electricity: demand: profile: eia`). Each balancing area's demand was spread over its
  buses inside the footprint, so a footprint holding a small part of an area (PACW and WALC
  in a California run) received all of that area's demand. `build_base_network` now sets a
  per-bus `LAF_ba`, the bus's share of its balancing area's load weight over the buses of
  the interconnect before the footprint is cut out, and `build_demand` weights by it. Runs
  whose footprint holds whole balancing areas of their interconnect, such as a run of a
  whole interconnect, are unchanged. A base network built before this release has no
  `LAF_ba` and keeps the old weights, with only a warning in the `build_electrical_demand`
  log; rebuild `elec_base_network.nc` to pick up the fix.
### Workflow

- **The plotting rules run under PyPSA 1.3** (#891). `plot_network_maps` passed
  `color_geomap`, `flow` and `line_norm` to `n.plot()`, which PyPSA 1.x rejects, and
  the plural names (`bus_sizes`, `line_widths`, ...) it deprecates; they are now
  `geomap_color`, `line_flow`, `line_cmap_norm` and the singular names, also in
  `plot_docs_figures`. `export_statistics` no longer fails on the curtailment of a
  multi-period network (`groupby` given as a list of keys), and `plot_statistics` reads
  the constraint and generator names under the index name `name` that PyPSA 1.x uses.
  A carrier without a `tech_colors` entry is drawn in grey instead of failing the chart,
  and `unspecified_imports` and `load` (load shedding) have a colour and a nice name.
### Correctness fixes

- **EGS vintages are bound by the land-use limit.** With several investment
  periods, the EGS rows added per period had no `land_region`, so the land-use
  constraint skipped them and each vintage could build the full potential of
  its site again. They now share one land region per site and quality tier
  (`"<land_region> EGS Q<q>"`). Multi-period runs with EGS can build less EGS.
  With a single investment period the EGS rows keep the same per-tier land
  region; before, all quality tiers at a bus shared the bus as land region and
  were capped together at the largest tier's potential, so single-period runs
  with several `renewable: EGS: quality` tiers can build more EGS.
- **The statistics tables of a myopic run report each period's own capacity.** Each myopic solve
  overwrites `p_nom_opt` of earlier rows (economic and forced retirement), and
  the per-period network files `plot_statistics` looked for were never
  written, so Optimal Capacity, Capital Expenditure, Capacity Factor and
  Curtailment of every period came from the end-of-horizon capacity.
  `solve_network` now records `p_nom_opt_<year>` (`s_nom_opt_<year>` on lines,
  `e_nom_opt_<year>` on stores) after each period, and `plot_statistics`
  recomputes those statistics per period from them. The capacity plots and
  maps still use the end-of-horizon capacity. The "existing" capacity
  baseline reads `p_nom_initial`, and the disaggregated curtailment no longer
  fails on a multi-period network. Rows not active in a horizon carry NaN in
  its column.
- **The multi-period curtailment correction reaches the summary statistics
  table.** The curtailment recomputed over the generators active in each
  period was indexed by carrier while the table is indexed by the carrier's
  nice name, so for every carrier with a nice name the summary table kept
  PyPSA's uncorrected value. The
  `statistics_summary` Curtailment of multi-period runs changes accordingly.
- **A zero national CO2 cap that cannot be met fails before the solve.** With
  `REM`, a horizon whose `all` limit is 0 is checked for active emitting
  generators that cannot shed capacity and must produce (`p_min_pu > 0` in a
  solved snapshot, not committable); the solve raises naming them instead of
  failing as infeasible at that horizon. An active negative-emission
  generator switches the check off only if it can produce (standing capacity
  or room to build, and `p_max_pu > 0`).
- **A network without links solves again.** `add_bidirectional_link_constraints` used `.str` on
  the link index, which is not a string index when the network has no links, so every solve of
  such a network (for example ERCOT alone) failed with an `AttributeError` before reaching the
  solver.
- **A myopic run with custom global constraints solves past its first period.**
  With `assign_all_duals` (the default), pypsa keeps the dual of each custom
  `GlobalConstraint-<name>` constraint (`REM` regional CO2 limits, `TCT`
  targets, RPS and CES, `ERM` reserve margins) in a global constraint whose bus
  is None, and the next period's solve stopped on a `ConsistencyError` naming
  them. `solve_network` now gives those rows an empty bus after each period;
  their shadow prices are kept.

## v1.1.0 (2026-12-05)

v1.1.0 adds a hydrogen sector, gas-plant retrofits, ReEDS renewable resources and regional
costs, and moves the cost inputs to the 2025 NREL ATB, AEO2026 and PUDL `v2026.10.0`. It
also fixes a large set of bugs found since v1.0.0, several of which change results. If you
are migrating a configuration from v1.0.0, start with the breaking changes below: a few
values that v1.0.0 accepted now fail schema validation when the config is parsed.

### Breaking changes

- **`costs: atb: model_case` takes the 2025 ATB cases.** Valid values are `R&D`,
  `R&D + TC`, `Exp` and `Exp + TC` (`TC` = with tax credits). `Market` is no longer
  published and now fails validation. The default is `R&D + TC`. See {doc}`data-costs`.
- **`costs: aeo: scenario` takes AEO2026 case names.** `reference` is kept (it maps to the
  AEO2026 Counterfactual Baseline); `high` and `low` are replaced by the AEO2026 cases, such
  as `high_oil_and_gas_supply` and `low_oil_and_gas_supply`.
- **Tax credits come from the ATB case by default.** The shipped `itc_modifier` and
  `ptc_modifier` tables (30% ITC, 27.50 USD/MWh PTC) are gone; both default to `null`, and a
  `+ TC` case carries ATB's ITC and levelized PTC. Either key can still be set per carrier,
  now as one number or as `{build year: value}` per vintage. A positive value you set
  replaces the ATB credits for that carrier.
- **`hydrogen_ct` is replaced by `OCHT` and `CCHT`** (hydrogen-fired combustion turbine and
  combined cycle). Rename it in `electricity: extendable_carriers: Generator` and in
  `costs: min_year`.
- **ReEDS RPS and CES files must be in long format.** The bundled
  `policy_constraints/reeds/` files are updated to ReEDS release `2026.09.21`. A custom
  `rps_fraction.csv` or `ces_fraction.csv` in the old wide layout (`st, 2010, ..., 2050`)
  now raises an error; convert it to the `t,st,...` layout of the bundled files.
- **`sector: service_sector: water_heating` (`simple_storage`, `n_hours`) was removed.**
  Storage water heaters are now always modelled as a heater charging a tank sized by the
  unit's energy-to-power ratio. Delete the block.

### New features

- **Hydrogen sector (`H` in the `sector` wildcard: `E-H`, `E-G-H`).** State hydrogen buses
  with EER ADP 2024 non-power demand (`sector: hydrogen: demand_scenario`), electrolysis and
  SMR with and without CCS, new underground storage and pipelines between states, and
  optional retrofits of gas pipelines and storage to hydrogen
  (`sector: natural_gas: retrofit`). See {doc}`data-hydrogen`.
- **Gas-plant retrofits** (`electricity: retrofit`): existing OCGT to OCHT, CCGT to CCHT or
  to 90% carbon capture (`CCGT-90CCS`). Off by default.
- **ReEDS renewable resources** (`renewable: dataset: reeds`): onshore wind, offshore wind
  and solar from the ReEDS supply curves and hourly capacity factors, for one weather year in
  2007-2013 or 2016-2023. The land-access variant follows `renewable_land_access`.
- **Regional capital costs from ReEDS** (`costs: regional_multipliers`, on by default):
  new generators and storage take the ReEDS county overnight-capex multipliers. The optional
  `renewable_interconnection` switch prices wind and solar grid connection per site; it is
  off by default until the supply curves are binned (issue #849).
- **Regional transmission costs** (`lines: regional_costs`, on by default): new AC lines and
  HVDC links are priced by the ReEDS county-pair route cost instead of one national cost per
  km. `lines: voltage_factor` optionally scales AC costs by voltage class.
- **A base grid built from HIFLD** (`model_topology: transmission_network: hifld`): a
  power-flow grid like `tamu`, built from HIFLD's surveyed transmission lines instead of the
  synthetic TAMU corridors. It is not calibrated to the ReEDS interface capacities. See
  {doc}`data-transmission`.
- **Biomass with 95% carbon capture** (`biomass-95CCS`).
- **One dollar year for all costs** (`costs: dollar_year: 2023`). Inputs in other dollar
  years or currencies are converted on the way in.

### Data updates

- **2025 NREL ATB and PUDL `v2026.10.0`** for candidate-resource costs; nuclear, SMR and
  biomass fuel costs now come from the ATB as well.
- **AEO2026 fuel prices for every gas, coal and oil plant**, existing and new, per
  investment period (replacing the plant-level EIA-923 fuel costs, unless
  `conventional: dynamic_fuel_price` is on). Gas production is priced at the AEO2026 Lower 48
  supply price.
- **Natural gas supply chain**: production and pipeline losses, fixed O&M, optional
  economic retirement (`sector: natural_gas: economic_retirement`), underground storage sized
  from EIA-191 reservoir capacities, and linepack sized per pipeline class (new
  `sector: natural_gas: linepack` settings). See {doc}`data-naturalgas`.
- **EFS demand profiles are downloaded from the Zenodo archive** of the NREL EFS data,
  because the NREL data catalog is offline. Extraction no longer needs `unzip` or `tar`.
- **ReEDS state policy inputs** updated to release `2026.09.21`.

### Correctness fixes

These change results for the runs they affect.

- **`eia` and `ferc` demand growth was double-counted.** The AEO scaler summed two AEO
  editions; demand growth from 2022 to 2050 falls from 2.70x to 1.22x.
- **States split across interconnects now get only their share of demand**, instead of the
  whole state's demand in each interconnect.
- **RPS and CES constraints are weighted by `snapshot_weightings`**, so they hold for
  energy under time aggregation, and a zone's RPS and CES in one year are now separate
  constraints instead of colliding. When several standards were collapsed together, one
  could overwrite another's requirement (a CA RPS could take a TX CES requirement); each
  now keeps its own.
- **CO2 and fuel supply limits apply per investment period** in multi-period runs, not to
  all periods combined. This also fixes a `REM` `KeyError` in multi-period runs.
- **Existing batteries retire.** Clustered storage units now keep their build year and
  lifetime, and new batteries and later generator vintages use technical lifetimes rather
  than cost-recovery periods.
- **Investment period weightings survive `average_every_nhours`** (the `Nh` option), so
  discounting is correct in resampled multi-period runs.
- **Merged renewables are no longer frozen by clustering.** Generators without a ramp
  limit got a ramp limit of 0 when merged, which fixed their output; a missing limit now
  counts as unlimited in the capacity-weighted mean.
- **Renewables without resource sites are no longer offered at every bus** with unlimited
  potential; nuclear is no longer offered twice at buses with an existing plant.
- **Transmission costs**: DC link pairs pay the corridor cost once instead of twice, and
  ReEDS backfill lines are priced per MW.
- **TAMU transformer impedances** are now on the transformer's own rating.
- **CEMS heat rates are screened for outliers** before they replace the PUDL heat rates.
- **Generator VOM is the plant value**, and new builds take ATB parameters.
- **CCS plants keep their names and capital costs** with CO2 storage, so RPS, CES and
  capacity targets still count them, and `co2: storage: true` runs under PyPSA 1.x.
- **Sector models**: the `E-G` build and sector CO2 limits run under PyPSA 1.x and
  pandas 3; service-sector heating and cooling loads are converted to useful energy; sector
  demand profiles are aligned in time (UTC); heating, cooling and water-heater costs are
  corrected; natural gas trade limits are scaled to the modelled hours.
- **Leap years** are laid onto the model calendar the same way for every input.

### Workflow

- **Clustering no longer needs Gurobi or Ipopt.** Clusters are distributed among regions
  with a linopy quadratic program, so a `uv` install with HiGHS can cluster.
- **`{clusters}` equal to the bus count now merges generators** per bus (unless the `a`
  suffix is used), shrinking the model.
- **HiGHS runs crossover by default** (`run_crossover: "on"`), fixing `unknown` statuses on
  sector networks and negative dispatch in the production chart.
- **Inland footprints build**: an empty offshore region no longer fails clustering or
  profile building, and `topological_boundaries: state` works with regional constraints and
  `plot_statistics`.
- **`demand: profile: eia` builds again** after substation aggregation.
- **`simpl: county` splits clusters at interconnection seams**, so `usa` runs cluster.
- **Parse-time warnings for carriers in the wrong `extendable_carriers` list.**
- **`config.sector.yaml` is seeded by `init_pypsa_usa.sh`** and loaded as a per-user
  overlay, like `config.api.yaml` and `config.slurm.yaml`.
- **The Slurm driver is site-agnostic.** `run_slurm.sh` takes ordinary snakemake arguments,
  and account, partition and mail come from `SBATCH_ACCOUNT`, `SBATCH_PARTITION` and
  `SBATCH_MAIL_USER`. See "Running on HPC Cluster" in {doc}`about-usage`.
- Emission charts draw one panel per investment period, and `add_demand` requests far less
  memory.

### Documentation

- The ERL transmission paper is now the recommended citation.
- New and restructured pages on electricity demand ({doc}`data-demand`), hydrogen
  ({doc}`data-hydrogen`), the conventional config section, and AI use in contributions
  ({doc}`ai-use`).

## v1.0.0 (2026-10-05)

v1.0.0 restructures the workflow around **early spatial
aggregation** ("simplify-early") and modernizes the repository layout. If you are
migrating a workflow or custom configuration from v0.9.0 or an earlier checkout, these
are the changes you will notice:

### Workflow restructuring

- **`simplify_network` was split and the DAG reordered.** The old single rule became
  `aggregate_to_substations` (topology-only reduction to substations) followed by
  `cluster_resources` (kmeans/modularity clustering to `{simpl}` zones). Renewable
  profiles, demand construction, and `add_electricity` now run *after* clustering, at
  `{simpl}` resolution instead of nodal resolution. This cuts peak memory of the
  heavy rules several-fold and speeds up the data pipeline substantially. See
  {doc}`model-workflow`.
- **HAC clustering was removed.** Supported clustering algorithms are `kmeans` and
  `modularity`. The config section `clustering: simplify_network:` keeps its
  historical name but feeds the `cluster_resources` rule.
- **EGS supply curves are remapped through the cluster busmap.** A new
  `aggregate_egs` rule converts substation-keyed NREL EGS supply curves to cluster
  buses (capacity-weighted means for intensive quantities, sums for extensive ones).

### Repository layout

- **`resources/` is organized category-first**: `networks/`, `busmaps/`, `profiles/`,
  `geospatial/`, `costs/`, `prices/`, `demand/`, `powerplants/`, ... — instead of
  per-interconnect flat folders. File names are unchanged.
- Unused config keys and never-read rule parameters were removed. The canonical config
  templates live in `workflow/repo_data/config/` and the workflow loads its whole layered
  base from there; `workflow/config/` is untracked and holds only the per-user files
  (`config.api.yaml`, `config.slurm.yaml`, your own scenario configs) seeded by
  `init_pypsa_usa.sh`.
- **`config.cluster.yaml` was renamed `config.slurm.yaml`.** The old name collided with the
  `{clusters}` wildcard and the `clustering:` section while only ever describing the job
  scheduler. Its dead per-rule `{rule}: {walltime: ...}` blocks are gone; the single
  top-level `walltime:` block is the one the rules actually read. Rename your copy under
  `workflow/config/` to keep your account and partition settings.
- **Scenario configs are overlays, not forks.** `config.default.yaml` is itself a loaded
  layer, so a `--configfile` only needs the keys it changes, and every top-level key is now
  owned by exactly one layered file. A full copy still works — it simply overrides every key
  it repeats. See {doc}`config-configuration`.
- **The merged configuration is validated** against `workflow/schemas/config.schema.yaml` at
  parse time. A misspelled key inside a closed section (`electricity:`, `model_topology:`,
  `clustering:`, `solving:`, ...) now fails immediately instead of silently falling back to a
  default several rules later.
- **The EIA API key can be supplied as `$EIA_API_KEY`**, which takes precedence over
  `config/config.api.yaml` and keeps the key out of your files entirely.
- **`renewable_land_access` now defaults to `reference`.** The shipped templates previously
  paired `renewable.dataset: godeeep` with a null land-access setting, a combination
  `build_renewable_profiles` rejects — no shipped config could build renewable profiles from a
  clean checkout. The default is NREL's central land-access assumption; expect
  `retrieve_nrel_exclusion_artifact` jobs in every godeeep DAG. Null remains valid only with
  `dataset: atlite`.

### Correctness fixes validated by an equivalence harness

The refactor was validated by a pipeline-equivalence harness comparing the
restructured DAG against the pre-refactor baseline on a California test system. The
harness caught and the line fixes four real bugs, all of which also affected the old
pipeline or would have silently shifted results:

- Demand disaggregation conservation error (state totals now conserved exactly).
- Hydro plants dropped during attachment under some clusterings.
- Transmission `length_factor` applied twice in capital costs.
- Empty renewable profiles attached as zero-output generators.

The full engineering change-log, including per-change expected effects on model
results, is maintained in the repository at
[`docs/CHANGELOG-v1-epic.md`](https://github.com/PyPSA/pypsa-usa/blob/develop/docs/CHANGELOG-v1-epic.md).

### California / CPUC SERVM

- **New demand source `electricity: demand: profile: servm`** — CPUC SERVM 2026 IRP hourly
  load for the six California load regions (PGE, SCE, SDGE, IID, LADWP, NCNC), retrieved
  per forecast year from files.cpuc.ca.gov. Nine forecast years are published (2026, 2028,
  2030, 2032, 2035, 2037, 2040, 2042, 2045) and `planning_horizons` is restricted to them.
  `electricity: demand: scenario: servm_weather_years` picks one weather year out of the
  stacked 2000-2024 record. Only `Net Load` is dispatched; the full component split is
  written to a new component-resolved zonal artifact
  (`power_zonal_components_s{simpl}.parquet`), which is now produced for every demand
  profile. See {ref}`servm-demand`.
- **SERVM load-allocation weights** — a new `build_servm_load_weights` rule composes the
  base→substation→cluster busmaps into a fractional `(SERVM region, bus)` table, so a cluster
  that straddles two regions (Los Angeles County holds both LDWP and CISO-SCE buses) receives
  the sum of its share of each.
- **Interface transmission limits are live.** `model_topology: interface_transmission_limits`
  and `electricity: transmission_interface_limits` were previously dead keys. They now apply
  the RESOLVE interface table as a per-snapshot cap on the *aggregate* flow across each
  interface. The constraint scopes to the import/export links, so it is inert when trade is
  disabled; the resulting understatement for `region_2` entries inside the footprint (notably
  `p8` in California-only runs) is documented in {doc}`data-transmission`.
- **New maintained config `config.california.yaml`** — a runnable California-only model on
  SERVM demand with the CAISO interface caps and imports/exports enabled, at REeDS-zone
  resolution (`clusters: 4`) with a commented county-resolution alternative
  (`clusters: 58`, `simpl: county`).
- **Phase-2 hook `conventional: ambient_derate`** — reserved for CPUC SERVM unit-specific
  ambient-temperature derates. It is not implemented; enabling it raises `NotImplementedError`
  in `add_electricity`. When it lands it replaces the EIA-860 seasonal derate rather than
  stacking on it.

### Documentation

- New Model Description section ({doc}`model-workflow`, {doc}`model-components`,
  {doc}`model-constraints`, {doc}`model-network-schema`).
- Configuration-reference pages are regenerated from the live config templates and
  guarded by tests; both workflow DAG diagrams were regenerated from the current
  rule graph.

### Breaking changes since 2026-08-31

- **The GenX-style operational reserve constraint was removed** (`6eacc8cc`).
  `add_operational_reserve_margin` and its `Generator-p` reserve bound are gone from
  `opts/reserves.py`, along with the call in `solve_network`, the
  `electricity: operational_reserve` block in `config.default.yaml`, its schema entry and
  its config-table rows. The formulation was never verified against its implementation. No
  `{opts}` token was involved — it was triggered by
  `electricity: operational_reserve: activate: true` — so **a config that still carries an
  `electricity: operational_reserve:` block now fails schema validation at parse time**
  (`electricity:` is a closed section); delete the block. The energy reserve margin
  (`ERM` token, `add_ERM_constraints`) is unchanged and is the active resource-adequacy
  mechanism.

### Correctness fixes since 2026-08-31

- **Portfolio standards (`RPS`) worked at all only in the unit tests** (`7da43cb1`).
  `add_RPS_constraints` read `snakemake.params.planning_horizons`, which `rule
  solve_network` never declared, so the `RPS` token raised `AttributeError` in the
  workflow; the horizons now come from `n.investment_periods`, which is also correct under
  `foresight: myopic`.
- **ReEDS CES trajectories were silently dropped** (`bc2131d4`). `ces_fraction.csv` is
  wide (`st, 2010, ..., 2050`); after melting, its `planning_horizon` values were strings
  and were filtered out against integer horizons, so 0 of 359 CES rows survived and no
  ReEDS CES target was ever enforced. RPS rows, already long with integer years, were
  unaffected. Expect CES targets to start binding.
- **One empty RPS zone no longer cancels the remaining RPS constraints** (`6b1732ee`). A
  zone with no eligible generators returned from the whole function, dropping every
  remaining (zone, horizon, carrier) constraint; it now logs a warning and continues.
- **Land-use limits subtract existing and frozen capacity from the potential**
  (`46be26d7`, `43096a8a`). `p_nom_max` from `build_renewable_profiles` is a *gross*
  land potential, and nothing was subtracted from it. Under `foresight: myopic`,
  `freeze_prior_periods` makes each horizon's builds non-extendable, so those MW left the
  constraint's left-hand side while the right-hand side kept the full potential and the
  same land could be built on again every horizon. The right-hand side is now the group
  potential net of the non-extendable capacity of the same carrier and land region that is
  active in the period (peak across the modelled periods), clipped at zero, and exhausted
  groups are named in a warning. **This changes results for myopic multi-horizon runs**
  (less renewable headroom in later horizons); perfect-foresight runs whose
  `land_region` generators are all extendable are unchanged. See
  [Land-use limits](model-constraints.md#land-use-limits).
- **Vintaged bidirectional links are now coupled** (`e4305b15`). `add_itls` names
  future-horizon interface links `<interface>_fwd_<year>` / `<interface>_rev_<year>`, but
  the pairing regex was anchored on `_fwd`/`_rev` at the end of the name, so those links
  were made extendable without the equal-expansion constraint and a multi-horizon solve
  could build one direction only, at half the capital cost of a line. Pairing now happens
  within a vintage.
- **Heat-pump cooling links are back in the dispatch constraint** (`b6607b0d`,
  sector studies only). The selection looked for a `-cooling` suffix while
  `build_heat` names the links `<heating link>-cool`, so it matched nothing and the
  dispatch constraint collapsed into PyPSA's own capacity bound — heating and cooling could
  each run at full capacity in the same snapshot although they are one physical unit.
- **`electricity: transmission_interface_limits` is now actually read** (`4754bc5b`).
  `solve_network` and `solve_network_validation` hard-coded the interface-limits CSV path,
  so pointing the key at another file had no effect. The shipped default path is unchanged,
  so existing configs resolve the same file and results are unaffected.

### Trade with external regions

- **Generator-based imports and boundary-metered CPUC contracted resources**
  ([#810](https://github.com/PyPSA/pypsa-usa/pull/810)). A new
  `electricity: imports: representation` key selects how the world outside the footprint is
  represented. `store` (the default) is the previous behaviour: a bottomless `Store` on each
  external bus feeding priced links into the footprint. `generator` instead puts a priced
  import generator (carrier `unspecified_imports`, rated at the zone's inbound interface
  capacity) on the external bus and leaves the links into the footprint unpriced, and it
  attaches California's CPUC-contracted out-of-state units at that external bus — *behind*
  the model boundary — so their deliveries are metered against the import volume and
  interface caps instead of looking like in-state generation. Import CO2 moves onto the
  `unspecified_imports` carrier. The external-region code moved out of
  `add_extra_components.py` into a new `workflow/scripts/external_regions.py`.
  `config.california.yaml` ships `representation: generator` and prices imports at a flat
  `costs: 60` \$/MWh, because the EIA `wholesale` series is retail-priced
  ([#807](https://github.com/PyPSA/pypsa-usa/issues/807)). See {doc}`california-model`.

### Performance, environment and tooling

- **EIA API responses are cached on disk** (`8443b1be`). `DataExtractor._request_eia_data`
  memoises every response under `$EIA_CACHE_DIR` (default `data/eia/cache`, relative to
  `workflow/`, already gitignored), keyed on the API-key-stripped, parameter-sorted URL, so
  the key never lands in a cache file and the directory is shareable. Every EIA consumer
  (fuel costs, demand, trade, emissions, ...) benefits; cache failures are logged and never
  fatal, and non-200 responses are not cached.
- **`build_fuel_prices` only calls the EIA API when dynamic fuel pricing is on**
  (`b8eca6d3`). A default power-only run has
  `conventional: dynamic_fuel_price: enable: false` and never reads the state gas/coal price
  tables, but the script fetched them anyway whenever a key was present. The EIA key is
  therefore no longer needed for a default run; {doc}`about-install` lists the features that
  do need it.
- **The unused `AC_exp` carrier was dropped** (`b68d2502`) along with `add_itls`' ignored
  `expansion` argument and the carrier's colour entries in two validation maps. No link,
  constraint or figure changes.
- **Benchmark directives on every rule, plus Slurm resource tooling**
  ([#809](https://github.com/PyPSA/pypsa-usa/pull/809)). Eleven rules — including
  `cluster_resources` and `add_extra_components` — had no `benchmark:` directive, so
  snakemake recorded no wall time or peak RSS for them. Benchmark paths mirror each rule's
  log path and carry every wildcard. `run_slurm.sh` now takes a list of overlay configs and
  runs each as its own `snakemake --cluster` invocation; `slurm_submit.sh` wraps `sbatch`
  because several rules compute a float `mem_mb`, which `sbatch --mem` rejects;
  `collect_benchmarks.sh` and `report_benchmarks.py` turn the results into per-rule memory
  and walltime recommendations.
- **The conda environment was re-pinned so it solves again**
  ([#802](https://github.com/PyPSA/pypsa-usa/pull/802)). After the PyPSA v1 migration
  bumped pandas to 3.0.5 and geopandas to 1.1.4, `workflow/envs/environment.yaml` no longer
  solved on conda-forge and micromamba died at environment-creation time. pytables, lxml,
  python, rasterio, dask, tsam and others are re-pinned against pyproject; `numpy` stays at
  1.26.0. The uv/`pyproject.toml` path was never affected.

### Documentation since 2026-08-31

- Every custom constraint in {doc}`model-constraints` was rewritten in a uniform
  *let / s.t.* form and corrected against the implementation; the Operational reserves
  section was removed with the constraint. The default technology-capacity targets and the
  REC trading zones are now mapped, and the `{simpl}`/`{clusters}` figures were regenerated.

## Earlier releases

For changes prior to the v1 line, see the
[GitHub releases page](https://github.com/PyPSA/pypsa-usa/releases).
