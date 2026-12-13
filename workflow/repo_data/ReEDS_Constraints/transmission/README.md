# ReEDS transmission inputs

Tables copied or derived from the [ReEDS](https://github.com/NREL/ReEDS-2.0) model inputs.

## Interface transfer limits (ITLs)

The four `itl_NARIS_*.csv` tables hold the initial AC transfer limit of every interface between two zones, in MW, forward (`r` to `rr`) and reverse. ReEDS calculates them from the NARIS nodal network with the method of [Brown et al. 2023](https://arxiv.org/abs/2308.03612) and [Sergi et al. 2024](https://research-hub.nrel.gov/en/publications/transmission-interface-limits-for-high-spatial-resolution-capacit).

| | |
|---|---|
| ReEDS release | tag `2026.11.22`, commit `0fcbcf23d5e74900614166d03bdae4b24b844af3` |
| Downloaded | 2026-12-03 |
| ReEDS source | `inputs/transmission/itl_NARIS.csv`, resolved through `inputs/zones/<zone set>/` |

| table | ReEDS zone set | zones | interfaces | replaces |
|---|---|---|---|---|
| `itl_NARIS_ba.csv` | `z134` | ReEDS balancing areas (`p1`) | 299 | `transmission_capacity_init_AC_ba_NARIS2024.csv` |
| `itl_NARIS_county.csv` | `z3109` | counties (`p01001`) | 6,864 | `transmission_capacity_init_AC_county_NARIS2024.csv` |
| `itl_NARIS_state.csv` | `z48` | states (`AL`) | 94 | `transmission_capacity_init_AC_state_NARIS2024.csv` |
| `itl_NARIS_transgrp.csv` | `z134`, level `transgrp` | transmission groups (`CAISO`) | 26 | `transmission_capacity_init_AC_transgrp_NARIS2024.csv` |

To regenerate them from a ReEDS checkout:

```bash
git clone --branch 2026.11.22 https://github.com/NREL/ReEDS-2.0 /path/to/ReEDS
python workflow/repo_data/ReEDS_Constraints/transmission/convert_reeds_itls.py /path/to/ReEDS
```

The script needs only pandas. It mirrors `reeds.inputs.get_itls`: ReEDS keys `itl_NARIS.csv` by the md5 hash of the sorted county FIPS codes of each zone, and each zone set lists its interfaces (`interfaces_r.csv`, `interfaces_transgrp.csv`) and zone hashes (`zonehash.csv`).

Things to know when reading the tables:

- `MW_f0` is the limit from `r` to `rr` and `MW_r0` the limit back. ReEDS publishes one limit per direction, calculated with n-1 contingency flows. The `MW_f1` / `MW_r1` columns of the previous tables held a second contingency level that ReEDS no longer publishes; they were dropped.
- An interface appears once, with the lower zone first (`p9||p10`, as in the previous tables; ReEDS itself writes `p10~~p9`, and the converter swaps the two limits with the zones). Interfaces are never listed in both directions.
- ReEDS calculates no AC limit across the interconnection seams. The state table therefore has no interface between Texas and its neighbours, or across the eastern-western seam.
- Zones without an interface are absent. `p19` has none in the BA table (`cluster_network.py` adds a `p19`-`p20` link by hand). 110 of the 3,108 counties have none in the county table, and 8 more have only 0 MW interfaces: the nodal network ReEDS uses has no node there. They are not isolated in reality, so at county resolution `cluster_network.py` ties each of them to an adjacent county (`isolated_zone_ties`, using `r_rr_adj_county.csv`).

## Other files

These are older copies of ReEDS inputs and are not covered by the release above.

1. *cost_hurdle_country.csv*: Hurdle rate for transmission flows between USA/Canada and USA/Mexico. **Unknown source.**
1. *r_rr_adj_{ba,county}.csv*: Set of zones that are adjacent to each other, including Canada/Mexico zones.
1. *rev_transmission_basecost.csv*: Base transmission costs (before terrain multipliers) used in reV. Sources for numeric values are:
    1. TEPPC: https://www.wecc.org/Administrative/TEPPC_TransCapCostCalculator_E3_2019_Update.xlsx
    1. SCE: http://www.caiso.com/Documents/SCE2019DraftPerUnitCostGuide.xlsx
    1. MISO: https://cdn.misoenergy.org/Transmission%20Cost%20Estimation%20Guide%20for%20MTEP22337433.pdf
    1. Southeast: **Unknown source**
1. *transmission_capacity_future_{ba,county}_baseline.csv*: Historically installed (since 2010) and currently planned transmission capacity additions. **Many unknown sources.**
1. *transmission_capacity_future_ba_{scenario}.csv*: Available future routes for transmission capacity in the ReEDS scenario of that name.
1. *transmission_capacity_init_AC_ba_REFS2009.csv*: Initial AC transmission capacities between 134 US ReEDS zones. Calculated for https://www.nrel.gov/analysis/re-futures.html.
1. *transmission_capacity_init_nonAC_{ba,county}.csv*: Initial DC transmission capacities between zones. **Many unknown sources.**
1. *transmission_distance_cost_500kVac_{ba,county,state}.csv*: Distance and cost for a representative transmission route between each pair of zones, assuming a 500 kV single-circuit line. Routes are determined by the reV model using a least-cost-path algorithm accounting for terrain and land type multipliers. Endpoints represent a point within the largest urban area in each zone.
1. *transmission_distance_cost_500kVdc_{ba,county}.csv*: Same as the 500 kV AC tables, assuming a 500 kV bipole DC line.
