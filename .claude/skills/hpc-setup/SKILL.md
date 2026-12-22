---
name: hpc-setup
description: First-time setup of a PyPSA-USA checkout on a Slurm cluster or a laptop, covering per-user config files, the site profile, tjob, an optional shared data cache, and the uv environment built on a compute node. Checks each step and does only what is missing. Use when the user types /hpc-setup.
disable-model-invocation: true
---

# /hpc-setup: bring a checkout to a working state

Every step checks first and acts only when something is missing. Report what
was already in place. Background: `docs/source/about-slurm.md`. This skill
changes no git remote and pushes nothing.

## Step 0: Where am I?

```bash
hostname; echo "job: ${SLURM_JOB_ID:-none}"
git rev-parse --show-toplevel
```

Run everything below from the repository root. With no `SLURM_JOB_ID` on a
cluster you are on a login node: steps 1 to 4 are fine there, step 5 is not.

## Step 1: Per-user config files

```bash
ls workflow/config/
bash init_pypsa_usa.sh       # seeds the missing files, keeps existing ones, arms the git hooks
```

`workflow/config/` and `.env` are gitignored. `.env` holds the EIA key, needed only
for some data sources. Do not read it; ask the user to fill it in if they need the key.

## Step 2: The site profile

Skip on a laptop and tell the user to export `PYPSAUSA_SITE_ENV=none`.

```bash
ls workflow/config/site_env.sh "${PYPSAUSA_SITE_ENV:-}" 2>/dev/null
```

If there is none, copy the template and ask the user for each value; do not
invent them. As copied, every variable is commented out: uncomment only the
ones the user gives a value for.

```bash
cp workflow/repo_data/site/site_env.example.sh workflow/config/site_env.sh
```

- modules to load and their order (`module spider <name>` shows what exists);
- `PYPSAUSA_CACHE_ROOT`, off a small `$HOME`;
- `SBATCH_PARTITION`, and `SBATCH_ACCOUNT` if the site uses accounts;
- the submit ceiling `PYPSAUSA_SUBMIT_MAX_CPUS`, `_MEM`, `_TIME` and
  `PYPSAUSA_SUBMIT_PARTITIONS`; leave them unset if the user wants to confirm
  every job;
- `PYPSAUSA_SITE_POLICY`, if the site publishes rules for automated tools;
- `SSL_CERT_FILE` and `GRB_LICENSE_FILE`, if needed.

Keep every line an assignment of the form `export VAR="${VAR:-value}"`;
without `export` the value never reaches `sbatch`, Python or the solver. The
`PYPSAUSA_MODULES` array is the one exception (bash cannot export an array).
Check it:

```bash
bash -n workflow/config/site_env.sh
```

## Step 3: tjob

```bash
command -v tjob || { mkdir -p ~/.local/bin && ln -sf "$PWD/workflow/bin/tjob" ~/.local/bin/tjob; }
tjob -h
```

If `~/.local/bin` is not on `PATH`, tell the user; do not edit their shell
start-up files.

## Step 4: Shared data cache (optional)

`workflow/data/` and `workflow/cutouts/` hold tens of GB of downloaded inputs.
Ask the user whether their group keeps a shared copy, and where. If so, and the
paths do not exist yet:

```bash
ln -s <cache>/data    workflow/data
ln -s <cache>/cutouts workflow/cutouts
```

Both paths are gitignored. Without a cache, the retrieve rules download on the
first run.

## Step 5: The environment (compute node only)

Decide the location first: the repository's `.venv` for a main checkout, or
`PYPSAUSA_VENV=<path outside the checkout>` for a worktree, exported before
every `source workflow/slurm_env.sh`. Follow the site's rules on where
environments may live.

On a cluster, these lines run on a compute node. As an agent, put them in a
job written with `/hpc-submit` (4 CPU / 16 GB / 1 h) unless you are already inside
an allocation (`SLURM_JOB_ID` is set). Do not run `tjob start` yourself: it
waits for the job without a time limit and then attaches a terminal, which an
agent does not have. `tjob start -n setup -c 4 -m 16G -t 1:00:00` is for a
person at a terminal, who then runs the lines inside the session:

```bash
source workflow/slurm_env.sh
uv sync --frozen --extra dev
python -c "import pypsa, snakemake; print(pypsa.__version__, snakemake.__version__)"
```

On a laptop, run the same lines directly.

## Step 6: Verify

In an allocation, or on a laptop:

```bash
source workflow/slurm_env.sh
cd workflow && snakemake -n data_model --configfile repo_data/config/config.tutorial.yaml
```

A dry run that lists jobs and exits 0 is the finish line.

## Report

What was found and what was done at each step, the site profile's path, the
environment's path and the versions printed in step 5, and the dry-run result.
