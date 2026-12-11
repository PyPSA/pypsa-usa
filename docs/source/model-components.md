(model-components)=
# Networks & Components

A PyPSA-USA model is a [PyPSA](https://pypsa.readthedocs.io/en/latest/) network. PyPSA
defines the component classes — buses, generators, lines, links, storage — and their
optimization semantics; PyPSA-USA populates them with US data and conventions. This
page explains how each component is used here and how the model's spatial and temporal
resolution is put together. The authoritative reference for component attributes and
equations is the
[PyPSA components documentation](https://pypsa.readthedocs.io/en/latest/user-guide/components.html);
the custom columns PyPSA-USA adds on top are cataloged in {doc}`model-network-schema`.

## How PyPSA components are used

| PyPSA component | Use in PyPSA-USA |
|-----------------|------------------|
| `Bus` | A network zone (a clustered group of substations). Every bus carries geographic memberships — state, county, balancing authority, REeDS zone, NERC region — that policy constraints and reporting aggregate over. |
| `Carrier` | Technology/fuel labels (`solar`, `onwind`, `OCGT`, `coal`, `battery` durations, ...) plus emissions intensities used by CO2 accounting. |
| `Generator` | The existing thermal, hydro, and renewable fleet (from PUDL/EIA data) and candidate expansion capacity (`extendable_carriers`). Variable renewables carry per-snapshot capacity-factor profiles (`p_max_pu`); fuel-burning units carry marginal costs built from fuel prices and heat rates. |
| `Line` | AC transmission between zones, with impedance and thermal ratings aggregated through clustering. Expansion is controlled by the `{ll}` wildcard. |
| `Link` | HVDC ties in the power model; in sector-coupled runs, also every conversion process (heat pumps, electrolysis, EV charging, gas furnaces, ...). |
| `StorageUnit` | Power-sector storage with fixed energy/power ratio: battery storage at 2-10 hour durations and pumped hydro at 8-12 hours. |
| `Store` | Sector-coupled energy carriers (natural gas storage, CO2 accounting, fuel inventories) where energy and power are sized independently. |
| `Load` | Zonal electricity demand (and sector demands in sector-coupled runs), attached per bus and snapshot. |
| `GlobalConstraint` | System-wide limits such as emissions caps produced by the `{opts}` tokens and policy constraints ({doc}`model-constraints`). |

## Spatial structure

PyPSA-USA models one of four footprints, chosen by the `{interconnect}` wildcard:
`western`, `eastern`, `texas`, or `usa`. Within that footprint the model resolves
space at two configurable levels:

1. **`{simpl}` — the data resolution.** The nodal transmission network (~3,000-80,000
   buses depending on interconnect) is aggregated to substations and then clustered to
   `{simpl}` zones early in the pipeline. Renewable profiles, demand, and the
   generator fleet are all built at this resolution ({doc}`model-workflow`).
2. **`{clusters}` — the transmission resolution.** The final clustering step reduces
   the network to `{clusters}` zones, which is what the optimization sees. Which assets
   are merged onto the cluster buses is set per asset class by the
   `clustering: resolution` block: each of existing thermal, renewable, hydro and storage
   is kept per unit (`base`), merged per `{simpl}` region (`resource_region`) or merged per
   cluster bus (`cluster`). The default merges existing thermal plants and storage per
   cluster bus, keeps hydro plants, and keeps renewable generators on the cluster bus with
   their distinct `{simpl}`-level resource zones. The suffix letters `m`/`s`/`c`/`a` that
   used to encode this are deprecated and stand for fixed blocks (`m` is the default).
   See {ref}`clustering-resolution`.

:::{figure} _static/generated/network_aggregation.png
:width: 100%
:alt: The same network at nodal, simpl, and clusters resolution

The two-stage spatial aggregation on a California test system: the nodal base network
(left) is clustered to 20 `{simpl}` zones (center), at which resolution demand,
renewable profiles, and generators are built, and finally to 4 `{clusters}` zones
(right) for the optimization. Regenerate with `snakemake docs_figures`.
:::

:::{figure} _static/generated/cluster_suffixes.png
:width: 100%
:alt: The same clustered network with each of the four clusters-wildcard suffixes, generators drawn as markers

What the `{clusters}` suffix changes. All four panels are the same `{simpl}` network
reduced to the same cluster buses and branches; only the generators differ. Each marker
is one generator, coloured by whether its carrier is conventional or renewable/other and
sized by `p_nom`. An aggregated carrier has one generator per cluster bus and is drawn
there; a carrier that was not aggregated keeps one generator per `{simpl}` resource zone
(its `land_region`) and is drawn at that zone, even though it is electrically attached to
the cluster bus. The panels are the plain integer, which takes the
`clustering.resolution` block of the config (the tutorial's merges every asset class per
cluster bus), and the blocks of the deprecated letters `m`, `c` and `a`, which
`docs_figures` builds whatever the configured block is. `m` is the default block: the
renewables stay spread over their 74 `{simpl}` zones while the conventional plants
collapse; `c` is the mirror image; `a` keeps every generator below the cluster bus.
Regenerate with `snakemake docs_figures`.
:::

:::{figure} _static/generated/simpl_resolutions.png
:width: 100%
:alt: The same footprint at numeric, county and identity simpl resolution, each clustered with the a suffix

What the `{simpl}` value changes, with `a` clustering so nothing is aggregated and every
generator sits at its `{simpl}` zone. A number (left) k-means the substation network to
that many resource zones (75 requested, 74 delivered here). `county` (centre) uses the
county FIPS partition as the busmap — one zone per county — and requires
`model_topology: topological_boundaries: county`, which in turn pins `{clusters}` to one
per county (58 in California), so this panel is `58a`. The empty string (right) is the
identity pass-through: every substation bus is its own resource zone (1,976 here), the
finest resolution the workflow supports. Regenerate with `snakemake docs_simpl_resolutions`;
the county panel is picked up from a sibling run named `<run.name>County` built with the
county boundaries, and is omitted if none exists.
:::

Clustering respects administrative boundaries: with
`model_topology: topological_boundaries` set to `county`, `reeds_zone`, or `state`, no
cluster crosses a boundary of that type. This is what lets
state-level policies (RPS, emissions caps) and zonal interface limits stay well-defined
on the clustered network: every bus belongs unambiguously to a state, REeDS zone, and
balancing authority, recorded as bus attributes ({doc}`model-network-schema`).

Every generator and storage unit also says where it sits below its cluster bus, in three
string columns (`workflow/scripts/resource_region.py`). `resource_region` is the `{simpl}`
bus id of the region the row keeps (empty when the row was merged per cluster bus, is a
cluster-level candidate, or sits behind the model boundary); `region_level` is `simpl`,
`cluster` or `external` (import generators and remote contracted units); `cf_source`
(generators only) names the capacity-factor rows its `p_max_pu` comes from — its own
`{simpl}` bus for a weather carrier, the borrowed bus (or `__mean__`) for a remote VRE unit,
empty otherwise. The ids are opaque `{simpl}` bus names. The columns only describe the rows;
no constraint, cost or aggregation reads them, and they are separate from `land_region`,
which groups land-use limits.

## Temporal structure

- **Snapshots.** A model year is an hourly (8,760-snapshot) series, configured under
  `snapshots:`. Weather- and demand-data years are aligned by configuration
  (`renewable_weather_years`, demand profile selection — {doc}`data-demand`).
- **Clock.** Snapshots are in UTC with no daylight-saving transition, the
  convention of the ERA5 weather data behind the renewable and heat-pump
  profiles. Every time series is moved onto that clock before it is attached;
  each source's native clock is documented with the source: electricity demand
  ({doc}`data-demand`), buildings ({doc}`data-services`), industry
  ({doc}`data-industrial`) and road transport ({doc}`data-transportation`).
  Hour-of-day plots therefore show UTC hours.
- **Weekdays.** Snapshot dates are labelled in the planning horizon, but the
  weather behind them is the weather year's, so weekdays and weekends follow
  the weather year's calendar. Demand profiles driven by activity rather than
  weather (EFS road transport, EPRI industrial shapes) are aligned to it;
  weather-year demand (EIA-930, FERC 714, EER) already carries it, SERVM keeps
  its own weather-year dates, and the electricity-only EFS profile keeps EFS's
  synthetic calendar.
- **Temporal resolution.** Hourly snapshots can be coarsened — averaged to n-hourly
  (`3h`) or clustered into representative segments (`nSEG`) — either via
  `clustering: temporal:` in configuration or per-run with `{opts}` tokens
  ({doc}`config-wildcards`).
- **Planning horizons and foresight.** `scenario: planning_horizons:` selects the
  investment year(s). A single horizon gives a static expansion plan; multiple
  horizons run either with perfect foresight (one optimization over all years) or
  myopically (sequential years, each seeing only itself), set by `foresight:`
  ({doc}`config-configuration`).

## Investment and dispatch

In capacity-expansion mode, carriers listed under `electricity: extendable_carriers`
may build new capacity (`p_nom_opt` ≥ existing), with annualized capital costs from
the NREL ATB ({doc}`data-costs`) and operating costs from fuel prices and heat rates.
Everything else is dispatch-only.

New thermal capacity is one generic candidate per (cluster bus, extendable thermal
carrier, investment period), named `"{bus} {carrier}_{year}"`, at every bus of the
footprint whether or not it has plants of that carrier. A candidate takes its capital
cost (with the ReEDS regional multiplier of its bus where enabled), marginal cost,
efficiency and lifetime from the cost table of its period, and its availability from the
capacity-weighted mean `p_max_pu` of the carrier's existing in-footprint units (1 where there are none). Its
unit-commitment data are per-carrier defaults (`unit_commitment_defaults.py`) for a
reference unit of the size listed in `repo_data/unit_commitment/candidate_units.csv`
(column `unit_size_mw`); it is committable only with `conventional: unit_commitment: true`,
and otherwise carries no minimum loading. Existing plants get no expansion copy of their
own: with `retirement: economic` an extendable plant becomes `"<name> existing"`, priced at
its fixed O&M, and may only retire; with `retirement: technical` it keeps its name and is
fixed until the end of its lifetime. Renewables are expanded per resource region, from
their own rows and profiles.

In production-cost mode no investment is allowed and
the existing fleet is dispatched against demand. The optimization itself — objective,
nodal balance, flow physics — is standard PyPSA; PyPSA-USA's additions are the custom
constraints documented in {doc}`model-constraints`.
