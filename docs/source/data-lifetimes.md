(data-lifetimes)=
# Generator Lifetimes

A generator's `lifetime` decides in which investment periods it exists: a unit
built in `build_year` is active in period `p` when
`build_year <= p < build_year + lifetime`. For existing units the lifetime is
therefore the retirement rule. This page lists every lifetime the model uses,
says which ones rest on evidence, and documents how the evidence-based ones are
derived.

## Lifetime versus cost recovery period

The `lifetime` attribute of every component is the **technical lifetime**.
The cost table's `cost_recovery_period_years` (CRP) is a financial period and is
used **only** to annualize capital cost (`annualized_capex_fom`, the
`capital_cost` of candidates). Per-period vintage copies of extendable
generators (`add_extra_components.attach_multihorizon_existing_generators`) and
battery storage candidates (`add_extra_components.attach_storageunits`) take
the cost-table `lifetime`. EGS candidates (`add_electricity.attach_egs`) keep
two separate values, `egs_lifetime` and `egs_capital_recovery_period`, both
25 y after Aljubran et al. (2024).

Every candidate that reads the cost table (vintage copies, battery candidates,
candidates of carriers new to the network in
`attach_multihorizon_new_generators`, and the first-period expansion copies of
`split_retirement_gens`) goes through `unit_lifetimes.cost_lifetime`, so a
blank, zero or NaN cost-table lifetime gives an infinite lifetime, never 0.
EGS reads no cost-table lifetime; it uses its constant.

## Where lifetimes come from

- **Cost table.** `build_cost_data.LIFETIME_DATA` sets one lifetime per carrier;
  it overrides the ATB value and reaches every unit through
  `resources/costs/costs_{year}.csv`. New builds always take this value.
- **Per EIA technology, existing units.** `add_electricity` gives an existing
  unit the lifetime of its EIA `technology_description` from
  `workflow/repo_data/unit_lifetimes/eia_unit_lifetimes.csv` when the table
  covers that technology, and the cost-table lifetime of its carrier otherwise
  (`workflow/scripts/unit_lifetimes.py`).
- **No cost-table lifetime.** A carrier whose cost-table lifetime is blank
  (`hydro`) arrives as 0 after `load_costs`. Existing conventional hydro is
  attached with an infinite lifetime. Remote contracted units
  (`electricity: remote_contracted_resources`, including the Hoover
  entitlements) treat a missing, NaN or non-positive lifetime as infinite, so
  they are active in every period.

## Lifetimes in `LIFETIME_DATA`

| carrier | lifetime (y) | status |
|---|---|---|
| CCGT | 55 | evidence-based: US median survival not reached for gas combined cycle, prior value kept |
| OCGT | 53 | evidence-based: US median survival age of gas combustion turbines (new builds); existing OCGT units use the per-technology values below |
| oil | 55 | inherited: former gas-CT value, not re-estimated |
| waste | 55 | inherited: former gas-CT value, not re-estimated |
| coal | 70 | inherited hard-coded value |
| coal-95CCS, coal-99CCS | 70 | inherited hard-coded value |
| CCGT-95CCS, CCGT-97CCS | 55 | inherited hard-coded value |
| geothermal | 70 | inherited hard-coded value |
| nuclear | 60 | inherited hard-coded value |
| SMR | 40 | inherited hard-coded value |
| biomass | 45 | inherited hard-coded value |
| onwind, offwind, offwind_floating | 30 | inherited hard-coded value |
| solar | 30 | inherited hard-coded value |
| 2hr - 10hr battery storage | 20 | inherited hard-coded value |

"Inherited" means the value predates this analysis and its source is not
recorded per value; the list as a whole cites the ReEDS `maxage.csv`.
The hydrogen turbines `OCHT` and `CCHT` are derived from the OCGT and CCGT cost
rows and so take 53 y and 55 y.

## Evidence-based gas lifetimes

### Method

- **Data:** EIA-860 through PUDL, table `out_eia__yearly_generators`, the latest
  report of each generator (`plant_id_eia`, `generator_id`), restricted to the
  four natural-gas technologies below. The checked-in table was computed from
  a PUDL `pudl.sqlite` dated 2025-02-11, EIA-860 report year 2024 (see
  [Data vintage](#data-vintage)).
- **Survival curve:** for each age `a`, only units old enough to have reached
  it are eligible (operating year <= last report year - `a`). `S(a)` is the
  share of eligible capacity (MW) that had not retired before age `a`. Ages with
  less than 500 MW of eligible capacity are skipped.
- **Median survival age:** the first age with `S(a) <= 50 %`.
- **Decision rule:** the lifetime is the US median survival age where the curve
  crosses 50 %; where it does not (the fleet is too young to tell), the prior
  value of 55 y is kept.

An average over retired units alone is biased low: it ignores every unit still
operating, which for most gas technologies is most of the capacity. The
capacity-weighted mean age at retirement of retired US units is 27 y for
combined cycle, 32 y for combustion turbines, 33 y for internal combustion
engines and 49 y for steam turbines, far below what the survival curves show.

### Results and decision

| EIA technology | carrier | lifetime (y) | US median survival age | US surviving at 40 y | US surviving at 55 y | CA median survival age |
|---|---|---|---|---|---|---|
| Natural Gas Fired Combined Cycle | CCGT | 55 | not reached | 83 % | 88 % | 37 |
| Natural Gas Fired Combustion Turbine | OCGT | 53 | 53 | 89 % | 29 % | 49 |
| Natural Gas Steam Turbine | OCGT | 64 | 64 | 94 % | 71 % | 63 |
| Natural Gas Internal Combustion Engine | OCGT | 55 | not reached | 91 % | 81 % | not reached |

Unit counts and capacities are in `eia_unit_lifetimes.csv`.

**Decision:** use the US medians, per EIA technology, for
existing units, and the same values as the cost-table lifetime of new builds
of the carrier (OCGT 53 y, CCGT 55 y). Existing OCGT units whose EIA technology
is not in the table take the cost-table OCGT lifetime, 53 y.

:::{figure} _static/lifetimes/gas_lifetimes.png
:name: gas-lifetimes
:width: 800px
:alt: Capacity-weighted survival of US and California gas units

Capacity-weighted survival of gas units in the US and in California
(EIA-860 via PUDL), with the California fleet's active capacity under three
retirement rules. The figure predates the decision: its "model lifetime 55 y"
line is the value in force before it.
:::

### Data vintage

The table is a recorded decision, not a workflow output: no rule regenerates
it, so a newer PUDL release changes the model only when the table is rewritten
by hand. Run on PUDL `v2026.10.0`, the release `pudl_path` points to, the
command in [Regenerating the table](#regenerating-the-table) gives different
medians, because one more report year moves the older cohorts:

| EIA technology | lifetime in the table (y), report year 2024 | rule applied to PUDL `v2026.10.0` (y) |
|---|---|---|
| Natural Gas Fired Combined Cycle | 55 (median not reached) | 68 |
| Natural Gas Fired Combustion Turbine | 53 | 54 |
| Natural Gas Steam Turbine | 64 | 62 |
| Natural Gas Internal Combustion Engine | 55 (median not reached) | 55 (median not reached) |

In that release 88 % of eligible combined-cycle capacity is still operating at
55 y, and the curve first reaches 50 % at 68 y. The checked-in values are kept
until a decision to adopt the newer ones.

### Caveats

- **Survivorship.** Survival is measured on units that appear in EIA-860;
  units retired before EIA's coverage are missing, which biases survival up.
- **Units that stop reporting.** The latest report of a generator is used. A
  unit that is not marked retired but whose latest report predates the last
  report year (937 units, 60.9 GW: 136 CC, 265 CT, 242 steam, 294 ICE) is
  counted as operating to the last report year, which biases survival up.
  Treated as observed only up to their last report (censored), the medians
  are CT 51 y and steam 62 y; treated as retired at their last report, CT 50 y
  and steam 59 y. Combined cycle and internal combustion engines do not cross
  50 % under either treatment, so they stay at 55 y. The decided values (CT 53,
  steam 64) use the uncensored curve.
- **Repowering.** US combined-cycle survival is likely inflated by old steam
  units repowered as combined cycle, which carry their original operating date.
- **California.** CA's own old combined-cycle cohort (1.2 GW, 24 units aged
  40 y or more) has a 37 y median. With a 40 y CCGT lifetime the existing CA
  CCGT active in 2045 would be 9.0 GW instead of 23.7 GW.
- **Announced retirements** from EIA are honoured only at the first investment
  period (`load_powerplants`); later announced dates are not applied.
- **Clustering.** Where existing units are merged into one generator per
  cluster, their `build_year` and `lifetime` are aggregated, so per-technology
  lifetimes within the OCGT carrier are blended.
- **Not re-estimated:** oil, nuclear, wind, solar, battery, biomass, coal and
  geothermal keep their inherited values.

## Regenerating the table

`eia_unit_survival.py` is a command-line script, not a snakemake rule. From
`workflow/`, with `--pudl` the PUDL parquet prefix of `pudl_path` (or a
`pudl.sqlite` file). On `v2026.10.0` it writes the values of the right-hand
column in [Data vintage](#data-vintage), not the checked-in ones:

```bash
python scripts/eia_unit_survival.py \
    --pudl s3://pudl.catalyst.coop/v2026.10.0 \
    --out repo_data/unit_lifetimes/eia_unit_lifetimes.csv \
    --figure eia_unit_survival.png
```

If a regenerated value changes, update the matching `LIFETIME_DATA` entries in
`build_cost_data.py` too; `test_unit_lifetimes.py` checks that OCGT and CCGT
agree with the table.
