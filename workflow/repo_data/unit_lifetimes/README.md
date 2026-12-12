# Unit lifetimes

`eia_unit_lifetimes.csv` holds evidence-based lifetimes for existing generators,
one row per EIA `technology_description`. `add_electricity` (via
`scripts/unit_lifetimes.py`) gives an existing unit the lifetime of its
technology when the table covers it, and the cost-table lifetime of its carrier
otherwise. The OCGT and CCGT entries of `build_cost_data.LIFETIME_DATA` (new
builds) are kept equal to the combustion-turbine and combined-cycle rows.

**Rule:** the lifetime is the US capacity-weighted median
survival age from EIA-860 (PUDL `out_eia__yearly_generators`, latest report per
generator) where the survival curve crosses 50 %; where it does not, the prior
value of 55 y is kept. The `basis` column says which case applies; the other
columns carry the supporting numbers and a California median for comparison.

**Data vintage.** The checked-in values were computed from a PUDL
`pudl.sqlite` dated 2025-02-11 (EIA-860 report year 2024; `data_source`
column). The table is a recorded decision and is not regenerated
automatically. The command below, on PUDL `v2026.10.0`, gives combined cycle
68, combustion turbine 54, steam turbine 62 and internal combustion engine 55;
adopting those values is a separate decision.

**Regenerate** from `workflow/` (`--pudl` takes the PUDL parquet prefix of
`pudl_path`, or a `pudl.sqlite` file):

```bash
python scripts/eia_unit_survival.py \
    --pudl s3://pudl.catalyst.coop/v2026.10.0 \
    --out repo_data/unit_lifetimes/eia_unit_lifetimes.csv \
    --figure eia_unit_survival.png
```

Method, results and caveats: `docs/source/data-lifetimes.md`.
