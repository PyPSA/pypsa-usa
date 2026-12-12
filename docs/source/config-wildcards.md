(wildcards)=
# Wildcards

It is easy to run PyPSA-USA for multiple scenarios using the wildcards feature of `snakemake`.
Wildcards generalise a rule to produce all files that follow a regular expression pattern
which e.g. defines one particular scenario. One can think of a wildcard as a parameter that shows
up in the input/output file names of the `Snakefile` and thereby determines which rules to run,
what data to retrieve and what files to produce.

```{note}
Detailed explanations of how wildcards work in `snakemake` can be found in the
relevant section of the [snakemake documentation](https://snakemake.readthedocs.io/en/stable/snakefiles/rules.html#wildcards).
```

(interconnect)=
## The `{interconnect}` wildcard

The `{interconnect}` wildcard sets the geographic scope of the model run. Models
can be run for the `western`, `eastern`, `texas`, or `usa` grid. The interconnects
follow the representation described by [Breakthrough Energy](https://breakthroughenergy.org/).

A visual representation of each `{interconnect}` is shown below:

```{eval-rst}
.. image:: _static/cutouts/cutouts.png
    :scale: 100 %
```

(simpl)=
## The `{simpl}` wildcard

The `{simpl}` wildcard specifies the number of buses the substation-level network is
pre-clustered to in the rule `cluster_resources` (which runs directly after
`aggregate_to_substations`, before any per-bus data is built).

Under the simplify-early architecture, `{simpl}` is the resolution at which the model's
data layers are **built**: demand disaggregation, renewable resource profiles and their
land-use potentials, and generator placement all operate on the `{simpl}`-bus network
(`elec_s{simpl}.nc`) produced by `cluster_resources`. The rule `cluster_network` then reduces
the network further to the final `{clusters}` transmission resolution. `{simpl}` therefore
controls the *resource* resolution, while `{clusters}` controls the *transmission*
resolution — see the {ref}`spatial configuration page <spatial>` for how the two interact.

(clusters)=
## The `{clusters}` wildcard

The `{clusters}` wildcard specifies the number of buses the `{simpl}`-level network is
reduced to in the rule `cluster_network`. The number of clusters must be lower than the
number of `{simpl}` buses and at least the number of balancing authorities (or, for the
ReEDS networks, the zone counts listed on the
{ref}`spatial configuration page <spatial>` — `cluster_network` reports the correct
minimum if the value is infeasible).

A `{clusters}` value is an integer (e.g. `33`) or `all` (one cluster per `{simpl}` bus).
*Which* assets are merged onto the clustered buses is not part of the wildcard: it is set per
asset class by the `clustering: resolution` block. The default block is what a plain integer
has always meant: existing thermal plants and storage are merged per clustered bus, while
renewable generators are moved to the clustered buses but keep their distinct `{simpl}`-level
resource zones, so a clustered bus may host several wind or solar generators with different
profiles and potentials. This preserves resource quality on a coarser transmission grid
instead of averaging the best and worst sites of a zone into one profile.

(clustering-resolution)=
### Spatial resolution of each asset class: `clustering.resolution`

The block has two axes, `existing` (capacity that is already there) and `new_build`
(candidates the optimisation may build), and maps each asset class to a *level*:

- `base` — the asset's own row: an EIA unit (thermal, storage), or the hydro generator of a
  `{simpl}` bus (hydro is attached as one row per bus, so for hydro `base` and
  `resource_region` give the same rows);
- `resource_region` — one row per (`{simpl}` region, carrier);
- `cluster` — one row per (`{clusters}` bus, carrier).

```yaml
clustering:
  resolution:
    existing:
      thermal:   cluster           # base | resource_region | cluster
      renewable: resource_region   # resource_region | cluster
      hydro:     base              # base | resource_region | cluster
      storage:   cluster           # base | resource_region | cluster
    new_build:
      thermal:   cluster           # cluster: a copy of each existing extendable thermal row; new carriers and nuclear at every bus
      renewable: resource_region   # must equal existing.renewable
      storage:   cluster           # cluster: one candidate per cluster bus
    load:        cluster           # fixed: loads on one bus are one load
    overrides: {}                  # {carrier: {existing: <level>, new_build: <level>}}, either key optional
```

These are the defaults (`config.default.yaml`); a partial block in a scenario config merges
over them. Classes: `storage` is every StorageUnit; `hydro` is the Generator carrier `hydro`;
`renewable` is `electricity.renewable_carriers` minus `hydro`, plus `onwind`, `offwind`,
`offwind_floating`, `solar` and `EGS`; `thermal` is every other Generator carrier (CCGT, OCGT,
the CCS variants, coal, nuclear, oil, biomass, waste, geothermal). `overrides` sets either
axis for one carrier, e.g. `overrides: {battery: {existing: base}}` keeps existing batteries
per unit while PHS is merged per cluster bus.

Not every cell is meaningful. The schema accepts the three level names everywhere; the
cells below are rejected when the workflow starts, with a message naming the cell and the reason:

| class | `existing` allowed | `new_build` allowed | reason for the rejected cells |
|---|---|---|---|
| thermal | `base`, `resource_region`, `cluster` | `cluster` | a candidate has no unit identity (`base`); candidates on one cluster bus that differ only in a `{simpl}` label are a degenerate LP (`resource_region`) |
| renewable | `resource_region`, `cluster` | must equal `existing.renewable` | profiles and `p_nom_max` exist per `{simpl}` region only (use `{simpl}: all` for substation resolution); one generator row carries a region's existing capacity and its potential until `add_extra_components` splits them, so the two axes cannot differ |
| hydro | `base`, `resource_region`, `cluster` | — (no key: hydro is not extendable) | |
| storage | `base`, `resource_region`, `cluster` | `cluster` | as for thermal candidates |
| load | `cluster` only | — | several loads on one bus are mathematically one load |

What the levels do in `cluster_network`: a carrier at its native level (thermal, hydro,
storage `base`; renewable `resource_region`) keeps its rows and only moves to the cluster bus;
a thermal, hydro or storage carrier at `resource_region` is first merged per (`{simpl}` bus,
carrier), with the configured `aggregation_strategies` (remote contracted units behind the
model boundary are left out), then passed through; a carrier at `cluster` is merged per
(cluster bus, carrier) by the PyPSA clustering (and `consider_efficiency_classes` applies
only to these). Carriers that keep a `{simpl}`-level row keep their `land_region`, so
land-use limits stay at `{simpl}` resolution.

```{note}
**New thermal capacity is a copy of the existing rows.** `add_extra_components` offers new
thermal capacity as a copy of each existing extendable thermal row, so `new_build.thermal`
has one allowed value, `cluster`, which is what it means with the default block. With
`existing.thermal: base` (or a thermal override at `base`, or the `c` / `a` letters, or
`all`) those copies are per unit, not one candidate per cluster bus. This is a known issue,
to be fixed by generic thermal candidates; the workflow logs a warning when it applies.
```

A thermal carrier that is only extendable (listed under `extendable_carriers: Generator` but
not under `conventional_carriers`) but has EIA plants gets 0 MW per-plant rows from
`add_electricity`. The block classes it as thermal, so it follows `existing.thermal`: with the
default block those rows are merged per cluster bus, where the former wildcard parsing kept
them per plant. No carrier of the default configuration is affected.

`all` with the default block keeps every asset class at its native level (thermal, hydro and
storage per unit, renewables per `{simpl}` region): the clustering is the identity, as
before. `all` with a non-default block is honoured as written, merging the `cluster`-level
classes per bus.

On a transport model (`model_topology: transmission_network: reeds`) the buses are always
merged into zones, so `all` never was the identity there: with the default block it merges
every asset class per zone, as it did before the block existed (the former `s`). To keep
units or `{simpl}` regions inside the zones, write a block that differs from the default
(the default block written out counts as the default), or give `{clusters}` as the number
of zones.

`cluster_network` stores the resolved block in the network's `meta["clustering_resolution"]`,
and `add_extra_components` refuses a network clustered under a different block. A changed
block re-runs `cluster_network` (and everything downstream) even under
`--rerun-triggers mtime`. The rule writes the block it clustered with next to its network
(`elec_s{simpl}_c{clusters}.resolution.yaml`) and reads a stamp file of the resolved block
(`elec_s{simpl}_c{clusters}.resolution_stamp.<hash>.yaml`, one per block). The stamp is written
anew, which makes the rule due, whenever the recorded block is not the resolved one. A dry run
with another block therefore lists the re-run and writes only that block's stamp: the finished
run stays up to date. With `run.shared_resources: true` two runs with different blocks rebuild
each other's clustered networks.

(clusters-letters)=
### Deprecated: suffix letters

For one release `{clusters}` still accepts `<int>` followed by `m`, `s`, `c` or `a`. The letter
is translated into the block below and a deprecation warning is logged. A lettered entry of
`scenario: clusters` together with a `clustering.resolution` block that differs from the default
is an error ("set either the suffix or `clustering.resolution`"). A lettered network that is not
in `scenario: clusters` (a target named on the command line, or the `<N>m`, `<N>c` and `<N>a`
networks that `docs_figures` builds) takes the block of its letter, whatever the configured
block is; the warning says so.

| letter | existing thermal / renewable / hydro / storage | new_build thermal / renewable / storage |
|---|---|---|
| `m` | cluster / resource_region / base / cluster | cluster / resource_region / cluster (the default block) |
| `s` | cluster / cluster / cluster / cluster | cluster / cluster / cluster |
| `c` | base / cluster / cluster / cluster | cluster / cluster / cluster |
| `a` | base / resource_region / base / cluster | cluster / resource_region / cluster |

Storage is merged per cluster bus under every letter, as it always was. One edge case moved:
with `N` equal to the number of `{simpl}` buses and no generator carrier left to merge (`Na`, or
every merged carrier listed in `exclude_carriers`), clustering used to be skipped and every
storage unit kept; storage is now merged per bus there too.

`clustering: cluster_network: exclude_carriers` is deprecated too: each listed generator carrier
becomes an override at its native level (a carrier both listed there and in `overrides` is an
error). A listed storage carrier (`battery`, `PHS`, `<n>hr_battery_storage`, `<n>hr_PHS`) gets no
override: the list chose which generator carriers were merged, and storage units follow
`existing.storage` whether listed or not. To keep a storage carrier per unit, write
`overrides: {battery: {existing: base}}`.

(ll)=
## The `{ll}` wildcard

The `{ll}` wildcard specifies what limits on transmission expansion are set for the
optimisation model. It is handled in the rule `prepare_network`.

The wildcard consists of a type letter followed by a factor, e.g. `v1.25`, `copt`:

- **`v` (volume):** limits the total *volume* of line expansion — capacity increases
  weighted by line length (MW·km) — across AC lines and AC/DC links.
- **`c` (cost):** limits the total *cost* of line expansion — capacity increases weighted
  by capital cost — across AC lines and AC/DC links.

After the type letter you can specify:

- a float, e.g. `v1.25`: branches become extendable and total expansion is limited to
  25 % above today's length- (or cost-) weighted capacity. A factor of exactly `1.0`
  (e.g. `v1.0`) keeps branches non-extendable, i.e. fixed at today's capacities.
- `opt`, e.g. `vopt` or `copt`: branches become extendable and expansion is optimised
  purely on capital cost, with no global cap (only per-branch `s_nom_max`/`p_nom_max`
  bounds apply).

We recommend using the line-volume limit (`v...`) for constraining transmission expansion.

```{note}
In result filenames the wildcard is preceded by the letter `l`
(e.g. `elec_s75_c33_ec_lv1.0_...`): the `l` is part of the filename pattern, while the
wildcard value itself starts with `v` or `c`. A bare `all` is accepted by the wildcard
pattern but is not currently handled by `prepare_network`.
```

(opts)=
## The `{opts}` wildcard

The `{opts}` wildcard triggers optional constraints and temporal settings, which are
activated in either the `prepare_network` or the `solve_network` step. It may hold
multiple triggers separated by `-`, i.e. `REM-3h` contains the `REM` regional emissions
limit trigger and the `3h` temporal averaging switch. In sector-coupled runs the same
tokens apply, with `RPS` and `REM` dispatching their sector-specific variants.

The mathematical formulation of every constraint token, its configuration keys, and its
source code location are documented on the {ref}`custom constraints page <model-constraints>`.

The regions for `REM`, `ERM`, and `RPS` can be defined using either the ReEDS zone name
(`p##`), the state code (e.g. TX, CA, MT), the PyPSA-USA interconnect name
(`western`, `eastern`, `texas`, `usa`), or the NERC region name.

```{warning}
TCT targets can only be used with renewable generators and utility scale batteries in
sector studies.
```

There are currently:

```{eval-rst}
.. csv-table::
   :header-rows: 1
   :widths: 10,20,10,10
   :file: configtables/opts.csv
```

### Energy Reserve Margin (ERM) Configuration

The ERM constraint ensures that each region has sufficient firm capacity to meet demand plus
a reserve margin at every timestep. Unlike traditional planning reserve margins that only
consider peak demand, ERM enforces the constraint across all snapshots.

**Key Features:**
- Resources must be "energy-backed" - storage devices must have sufficient state of charge to contribute to the reserve
- Supports multiple non-overlapping regions with different reserve margins
- Defaults to 15% reserve margin for all regions if not specified

**Configuration:**

To enable ERM, add `ERM` to the `opts` wildcard in your scenario configuration:

```yaml
scenario:
  opts: [ERM-3h]  # or [REM-ERM-3h] to combine with other opts
```

To customize the ERM values per region, add an `erm` section under `electricity` in your config file:

```yaml
electricity:
  erm:
    all: 0.15        # 15% reserve margin for all regions (default)
    # Or specify per region:
    # western: 0.15
    # SPP: 0.12
    # CISO: 0.17
```

If no `erm` configuration is provided, a default of `{'all': 0.15}` (15% reserve margin for all regions) is used.

**Valid region identifiers:**
- `all` - applies to all buses in the network
- State codes: `TX`, `CA`, `MT`, etc.
- Interconnect names: `western`, `eastern`, `texas`
- NERC region names
- ReEDS zone names: `p1`, `p2`, etc.

(sector)=
## The `{sector}` wildcard

The `{sector}` wildcard specifies which sectors to include. In the configuration it is set
via `scenario: sector:`; an empty string (`sector: ""`, the default) runs an
electricity-only study. The `Snakefile` normalises the value automatically: electricity is
always included, so `""` becomes `E` and `G` becomes `E-G`. The wildcard itself must match
`([EG]-)*[EG]`, i.e. dash-separated sector codes.

| Sector      | Code | Description                                    | Status      |
|-------------|------|------------------------------------------------|-------------|
| Electricity | E    | Electrical sector. Will always be run.         | Runs        |
| Natural Gas | G    | All sectors added                              | Development |


(cutout_wc)=
## Atlite cutout files

There is no `{cutout}` wildcard among the workflow's global wildcard constraints. Weather
cutouts enter the workflow as **files** named `cutouts/{interconnect}_{cutout}.nc`, where
the cutout identifier takes the form `{dataset}_{year}` (e.g. `era5_2019`) as configured
under `atlite: cutouts:`. They are built by the rule `build_cutout` only when
`enable: build_cutout: true` is set; otherwise a prepared cutout is expected on disk.

Valid dataset names include: `era5`. Valid years range from `1940` to `2022`.

```{note}
Under the default renewable dataset (`renewable: dataset: godeeep`), renewable profiles
are taken from the GODEEEP dataset and atlite cutouts are not used. Cutouts are only
required when `renewable: dataset: atlite` is selected. Data for `era5_2019` has been
prepared and is downloaded automatically during the workflow; other years require the
user to prepare the cutout themselves.
```
