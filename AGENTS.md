# AGENTS.md

Guidance for coding agents (Claude Code, Codex, Cursor, Copilot, ...) working in this repository. `CLAUDE.md` only imports this file; edit here.

## What this is

PyPSA-USA is a Snakemake-orchestrated PyPSA workflow for capacity expansion, production-cost simulation, and power-flow analysis of the US bulk transmission system. Configuration is layered YAML; intermediate and final artifacts are netCDF/CSV/GeoJSON files produced by rules in `workflow/rules/*.smk` and Python scripts in `workflow/scripts/`.

## Branch policy: work against `develop`, not `master`

`develop` is the integration branch and is often well ahead of `master`. Any work on the model — code changes, config changes, reviews, audits, or analysis of "current state" — MUST reference `origin/develop`, not `master` or whatever the working tree happens to have checked out. Before drawing conclusions about how something works or proposing changes, run `git fetch origin develop` and check the file's state on `origin/develop` (`git show origin/develop:<path>` or check out a branch based on it). Base all feature branches and PRs on `develop`; never target `master` directly.

## Further reading (read when relevant, not up front)

Living references — kept current; update them in the same PR as the change they describe:
- Domain terms (baseline, delta, waiver, hot-fix, CA/USA harness, Tier A/B/C): `CONTEXT.md`. Its branch/hot-fix terms mirror a maintainer "project brain" (`memory/PROJECT.md`) that is **not** in this repo; treat the repo copy as authoritative here, and if you change a term, tell the user so the external copy can be updated.
- Equivalence harness (`tests/equivalence/`): design, running it on Sherlock, reading its output, attributing a difference: `docs/equivalence.md`.
- Accepted result deltas (DL-N rows, signed): `docs/deltas-ledger.md`. Every row pairs with a waiver in `tests/equivalence/waivers.yaml`; add/update both in the PR that introduces the delta. Hot-fixes (HF-N) are in `tests/equivalence/hotfixes.yaml` (the prose hot-fix ledger lives in the external project brain).
- Custom component columns added by PyPSA-USA scripts: `docs/network-schema.md`.
- PyPSA v1 / linopy / pandas 3 migration notes: `docs/pypsa-v1-migration.md`.
- Code change-log for the v1 work relative to `develop`: `docs/CHANGELOG-v1-epic.md`.
- Published user docs (Sphinx): `docs/source/`; config tables in `docs/source/configtables/` are generated from `workflow/repo_data/config/`.

Historical records — true as of their date, may be out of date; verify against `origin/develop` before relying on them:
- Design specs and implementation plans: `docs/superpowers/specs/`, `docs/superpowers/plans/`.
- Audits (docs, Slurm/HPC execution): `docs/audits/`. Reports: `docs/reports/`.
- Commit-sha map for the 2026-09-17 history rewrite (resolve old shas cited in records): `docs/history-rewrite-20260917/`.

## Running the workflow

**All `snakemake` invocations run from `workflow/`** — `cd workflow/` first. `workflow/Snakefile` auto-loads the whole layered base out of the tracked templates: `repo_data/config/config.{slurm,common,plotting,api,sector,default}.yaml`, then the optional per-user overlays `config/config.{api,slurm,sector,site}.yaml`, then whatever is passed via `--configfile`. Because `config.default.yaml` is a loaded layer, a scenario config is a sparse **overlay** — it only needs the keys it changes (nested mappings merge; lists and scalars are replaced wholesale).

```bash
cd workflow
uv run snakemake -j1 --configfile config/config.default.yaml --scheduler-ilp-solver GUROBI_CMD
# or under mamba: snakemake -j1 --configfile config/config.default.yaml
```

Useful targets:
- `rule data_model` — build everything up to the assembled-but-unsolved network (no solver).
- `rule all` — full pipeline including solve and figures.
- `--until <rule>` to stop early, `-R <rule>` to force re-execution.
- Tutorial config (`repo_data/config/config.tutorial.yaml`, CA only, simpl=75, clusters=4, 2050) is the smallest meaningful end-to-end run.

HPC: `bash workflow/run_slurm.sh <snakemake args>` runs the scheduler (inside a Slurm job, not on a login node) and submits each rule through `workflow/slurm_submit.sh`, with `workflow/slurm_status.sh` reporting killed jobs. Site settings are the `SBATCH_ACCOUNT` / `SBATCH_PARTITION` / `SBATCH_MAIL_USER` env vars (the first two read by sbatch, mail passed on by `slurm_submit.sh`), never hard-coded in the scripts. Per-rule wall times: `walltime:` in `config.slurm.yaml`. How-to: "Running on HPC Cluster" in `docs/source/about-usage.md`. The CA weather-year campaign driver is `workflow/run_slurm_weather_years.sh`.

On a Slurm cluster, read `docs/source/about-slurm.md` before running, submitting, sizing or debugging anything. In short: read the site's policy file (`PYPSAUSA_SITE_POLICY`) first; on a login node only edit, inspect, submit and check; `source workflow/slurm_env.sh` in every job script and interactive shell; write jobs from `workflow/job_template.sbatch` (or use `/hpc-submit` and `/hpc-status`); submit without asking only within the site profile's `PYPSAUSA_SUBMIT_*` ceiling. Every cluster-specific value lives in the gitignored site profile `workflow/config/site_env.sh` (example: `workflow/repo_data/site/site_env.example.sh`), never in the tracked scripts.

## Tests and lint

- Unit tests live in `workflow/scripts/test/` (covers constraint/helper logic only — `test_land.py`, `test_policy.py`, `test_reserves.py`). They are not end-to-end pipeline tests.
  ```bash
  cd workflow/scripts && pytest test/
  pytest test/test_policy.py::test_name  # single test
  ```
- `conftest.py` provides a `base_network` PyPSA fixture (3-bus network with wind/solar/gas) — extend it rather than building fresh networks per test.
- Pre-commit hooks (snakefmt, ruff, ruff format, blackdoc, pyupgrade, pretty-format-yaml, add-trailing-comma, jupyter-notebook-cleanup) run on `git commit`. Hooks modify files on first run; re-stage and re-commit. **Do not bypass with `--no-verify`.**
- `.github/workflows/main.yml` runs two jobs on every push/PR to `master`/`develop`/`v1-epic`: `fast-tests` (`pytest -m fast`, Tier A static checks) and `e2e-tests` (`pytest -m integration`, Tier B build under micromamba with cached `data/` and `cutouts/`). A scheduled Tuesday job (`upstream-regression`) re-runs the whole suite against upstream PyPSA/atlite/linopy master.

## Pull requests: how to open one

Follow the PR skill, `.claude/skills/pr/SKILL.md`; agents without skill support should read the file and follow its steps. It covers the base branch, checks, PR body, and issue linking. Only the user invoking `/pr` gives its standing permissions; otherwise get the user's approval before pushing, opening the PR, or posting comments.

While making the change, follow `docs/source/ai-use.md`: one issue per PR, simple code, and docs updated in the same PR. Leave requesting a reviewer, approving, and merging to the user.

## Pull requests: show what changed in the numbers

When a PR changes values the pipeline produces (anything written under `resources/` or `results/`: heat rates, costs, capacities, demand, profiles, cluster counts, constraint bounds, solved results), post a PR comment with plots of the change. Tests show the code runs; the plots show reviewers how much the data moved. A PR that changes no produced value (refactor, docs, tests, logging) needs no plots: say "no change in produced values" in the PR body and how you checked.

- **Compare the same inputs under both versions.** Run the changed step on the base (`origin/develop`) and on the PR head with real data, not test fixtures. Run the smallest step that shows the change (the changed function or rule), and go further downstream only as far as you can afford. Say where you stopped.
- **Plot the change itself, with units.** Typical figures: before/after distribution of the changed quantity by carrier, technology or region; a before-vs-after scatter of the rows that changed; counts and MW (or MWh, $) affected. Two to four figures. Leave out a figure that shows nothing.
- **Lead with numbers.** Open the comment with one or two sentences on the measured impact and a small table (rows changed out of the total, MW affected, largest change, weighted-mean change).
- **Say how it was produced.** Inputs and their vintage, the config, the base and head commit shas, and what was not covered.
- **Host the images on a fork, never in this repo.** `gh` cannot attach images. Push the PNGs to a `pr-figures` branch of your (or the user's) fork under `pr-<number>/`, and link them by commit sha: `https://raw.githubusercontent.com/<owner>/pypsa-usa/<sha>/pr-<number>/<file>.png`. Check that each link loads before posting.
- **One comment per PR.** When the PR changes, edit that comment (`gh pr comment --edit-last`) instead of adding another.
- If the comparison cannot be run (inputs missing, step too expensive), say so in the PR body with what is missing. Never plot synthetic data in its place.

## Architecture: the DAG and the resources/ layout

The workflow was recently refactored (the "simplify-early" stack) so that topology aggregation and `{simpl}` kmeans clustering happen **before** the per-bus heavy rules. The clustered network is the input to demand/RE/electricity assembly, not the substation-level network. This is the load-bearing fact about the rule graph:

```
build_base_network → build_bus_regions
  → aggregate_to_substations (elec_b.nc, busmap_b.csv)        # topology only
  → cluster_resources            (elec_s{simpl}.nc, regions_*_s{simpl}.geojson, busmap_s{simpl}.csv)
  → build_renewable_profiles (profile_{tech}_s{simpl}.nc)
  → build_*_demand           (demand outputs keyed to cluster bus)
  → add_demand               (elec_s{simpl}_dem.nc)
  → add_electricity          (elec_s{simpl}_l_pp.pkl)         # dill pickle
  → cluster_network          (elec_s{simpl}_c{clusters}.nc)
  → add_extra_components → prepare_network
  → add_sectors              (elec_s{simpl}_c{clusters}_ec_l{ll}_{opts}_{sector}.nc)
  → solve_network
```

`add_sectors` runs for every `{sector}`; with `E` alone it writes the network out unchanged.

EGS gets a parallel `aggregate_egs` rule (gated on `EGS in extendable_carriers.Generator`) that remaps NREL substation-keyed supply curves through `busmap_s{simpl}.csv` before they reach `add_electricity`. HAC clustering has been removed entirely; only `kmeans` and `modularity` are supported in `cluster_network`.

### Category-first resources/ layout

`workflow/Snakefile` defines category constants — **always use them, never hard-code `RESOURCES + "{interconnect}/foo.nc"`**:

| Constant | Path | What goes here |
|----------|------|----------------|
| `NETWORKS` | `resources/networks/` | `.nc` and `.pkl` networks (`elec_base_network.nc`, `elec_b.nc`, `elec_s{simpl}.nc`, `elec_s{simpl}_dem.nc`, `elec_s{simpl}_l_pp.pkl`, `elec_s{simpl}_c{clusters}.nc`) |
| `BUSMAPS` | `resources/busmaps/` | `bus2sub.csv`, `sub.csv`, `busmap_b.csv`, `busmap_s{simpl}.csv`, `busmap_s{simpl}_{clusters}.csv`, `linemap_*.csv` |
| `PROFILES` | `resources/profiles/` | `profile_{tech}_s{simpl}.nc`, `specs_EGS_s{simpl}.nc`, `profile_EGS_s{simpl}.nc`, NREL mapping cache |
| `GEOSPATIAL` | `resources/geospatial/` | All `*_shapes.geojson`, `regions_*.geojson`, `reeds_shapes.geojson` |
| `COSTS` | `resources/costs/` | `costs_{year}.csv`, `sector_costs_{year}.csv` |
| `PRICES` | `resources/prices/` | Fuel-price CSVs |
| `DEMAND` | `resources/demand/` | Per-end-use demand CSVs and pickles |
| `POWERPLANTS` | `resources/powerplants/` | `powerplants.csv` (literal path, not under `RDIR`, intentionally shared across runs) |
| `HEATING_COP`, `TEMPERATURE`, `POPULATION`, `CO2` | similarly named subdirs | Sector-coupling intermediates |

`RESOURCES` itself = `resources/` + `RDIR` (where `RDIR = run.name + "/"` unless `shared_resources: true`).

### Wildcards

Defined in `workflow/Snakefile`:
- `interconnect`: `usa | texas | western | eastern`
- `simpl`: alphanumeric or `all` — pre-clustering granularity
- `clusters`: integer optionally suffixed with `m`/`s`/`a`/`c`, or `all` — final cluster count. A plain integer (and `m`) aggregates only conventional generators, keeping renewable resource zones at `{simpl}` resolution; `s` ("small") aggregates every carrier; `a` aggregates none. Do not add `m` to new configs — it is the default.
- `ll`: `v|c` + number/`opt`/`all` — line-limit scenario
- `opts`: dash/plus-separated options string (transmission, horizon discretization, etc.)
- `sector`: `E`, `E-G`, `E-H` or `E-G-H` (pattern `E(-G)?(-H)?`; a `scenario.sector` without `E` gets it prepended). `G` is natural gas plus the end-use sectors (heating, transport, industry), `H` is hydrogen. Anything but `E` alone is a sector-coupled model. In rules, test it with `sector_on` / `gas_sector_on` / `hydrogen_sector_on` from `rules/common.smk`.

### Script conventions

- Scripts in `workflow/scripts/` access inputs/outputs/params/config via the `snakemake` global (`snakemake.input.X`, `snakemake.output.X`, `snakemake.params.X`, `snakemake.config[...]`). Paths are passed in by the rule — scripts are layout-agnostic.
- `_helpers.py` is the shared utility module; many scripts add `..` to `sys.path` and import from it.
- Networks are loaded with `pypsa.Network(path)` for `.nc` and `dill.load(open(path, "rb"))` for `.pkl` (the `add_electricity` output is pickled).

## Configs

- `workflow/repo_data/config/` is canonical and is what the Snakefile loads. It is also the source for `docs/source/configtables/` documentation.
- `repo_data/config/config.default.yaml` — the scenario base layer: every user-facing knob, with defaults. Auto-loaded, and also the file users copy as a starting scenario.
- `repo_data/config/config.tutorial.yaml`, `config.test.yaml` — sparse overlays (only keys that differ from the base). `config.equivalence*.yaml` are deliberately self-contained because the Tier C harness replays them against the `master-benchmark` baseline, whose Snakefile does not load the base.
- `workflow/config/` is untracked and holds only per-user files, seeded by `init_pypsa_usa.sh`: `config.default.yaml` (your scenario starting point), `config.slurm.yaml`, `config.sector.yaml` (the last two are auto-loaded overlays). It may also hold two files that are not seeded: `config.site.yaml` (copy `repo_data/config/config.site.example.yaml`), an auto-loaded overlay for machine-specific paths such as `godeeep_cf_registry.local_root` (the `GODEEEP_LOCAL_ROOT` environment variable is read when that key is unset), and `site_env.sh`, the Slurm site profile you create. Tracked configs carry no site paths. Do not add other layered configs back into it.
- The EIA API key lives in the gitignored `.env` at the repository root (template `repo_data/config/.env.example`, seeded by `init_pypsa_usa.sh`). Never read, print or copy `.env`; if a run needs the key, ask the user to set it.
- `policy_constraints/` CSVs are read straight from `repo_data/config/policy_constraints/`.
- The merged config is validated against `workflow/schemas/config.schema.yaml` at parse time (`snakemake.utils.validate`, `set_default=False`). The top level is open (snakemake/scenarios inject keys) but `electricity:`, `model_topology:`, `clustering:`, `solving:` etc. are closed, so a typo'd key fails loudly. Adding a config key means adding it to the schema.

## Things to know before changing rules

- The `{simpl}` wildcard is now load-bearing on most rule outputs downstream of `cluster_resources`. Adding a new per-bus rule? Its inputs and outputs should both carry `_s{simpl}` and consume `NETWORKS + "{interconnect}/elec_s{simpl}.nc"` (or `_dem.nc` / `_l_pp.pkl` depending on stage), not `elec_base_network.nc`.
- When adding precomputed substation-level data (like EGS), pattern after `aggregate_egs`: take the rule's input keyed by `sub_id`, remap through `busmap_s{simpl}.csv` (capacity-weighted means for intensive quantities, sums for extensive), output keyed by cluster bus.
- `bus_strategies` for clustering: `Pd` sums, `reeds_zone`/`county`/`balancing_area` take `first` of the cluster (representative). If new downstream code needs the full many-to-one mapping, read `busmap_*.csv` directly rather than relying on the representative attribute.
- Custom busmaps must now key on `cluster_resources`-output bus IDs, not raw substation IDs.

## Environment

- `pypsa==1.3.0`, `linopy==0.9.1`, `pandas==3.0.5`, `xarray==2026.7.0`, `geopandas==1.1.4`, `atlite==0.3.0`, numpy held at `1.26.0` (rasterio/atlite ABI), Python `>=3.11, <3.12` (conda) / `>=3.11` (uv). Dependency pins in both `pyproject.toml` and `workflow/envs/environment.yaml` — keep them in sync if you bump. Migration notes: `docs/pypsa-v1-migration.md`.
- Gurobi is the default ILP scheduler. `highspy` is in deps as a fallback solver.
