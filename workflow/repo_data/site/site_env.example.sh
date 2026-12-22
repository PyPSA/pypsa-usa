# shellcheck shell=bash
# PyPSA-USA site profile: template. Copy it and fill in your cluster's values:
#
#   cp workflow/repo_data/site/site_env.example.sh workflow/config/site_env.sh
#
# A site profile holds every value that is specific to one cluster, so that the
# Slurm layer itself (workflow/slurm_env.sh, workflow/bin/tjob,
# workflow/job_template.sbatch, the /hpc-submit skill) carries none.
# workflow/config/ is gitignored, so your copy (with your group's partition,
# cache path and licence) never reaches git. To keep the profile elsewhere,
# export PYPSAUSA_SITE_ENV=/path/to/site_env.sh; PYPSAUSA_SITE_ENV=none means
# "this machine needs no profile".
#
# Every variable is optional, and every one below is commented out: as copied,
# this file sets nothing. Uncomment and fill in the ones your cluster needs;
# your site's user documentation has the values.
#
# Rules for this file:
#   - Assignments only: no commands, no module loads, no output. It is sourced
#     by workflow/slurm_env.sh, by tjob on a login node and by agents reading
#     the submit ceiling, so sourcing it must be cheap and side-effect free.
#   - Write each value as export VAR="${VAR:-value}": the environment
#     overrides it, and `export` is what lets sbatch, Python and the solver
#     see it. PYPSAUSA_MODULES is the exception: bash cannot export an array.
#   - It must survive `set -euo pipefail`: give every variable you read a
#     default, e.g. ${SCRATCH:-$HOME}.

# --- Identity ------------------------------------------------------------------
# A short name for the cluster, for logs and messages.
# export PYPSAUSA_SITE_NAME="${PYPSAUSA_SITE_NAME:-mycluster}"

# The site's own rules for automated tools (coding agents), read before any
# work on the cluster. Leave unset when the site publishes none.
# export PYPSAUSA_SITE_POLICY="${PYPSAUSA_SITE_POLICY:-/path/to/site/AGENTS.md}"

# Shell glob matched against `hostname`: a match with no $SLURM_JOB_ID is a
# login node, where only editing, inspection and job submission happen.
# export PYPSAUSA_LOGIN_HOST_PATTERN="${PYPSAUSA_LOGIN_HOST_PATTERN:-login*}"

# --- Modules -------------------------------------------------------------------
# Loaded in this order by workflow/slurm_env.sh, one `module load` per entry;
# an entry may hold several words. An entry that fails to load is reported and
# skipped. `module spider <name>` lists what your site has. Typical needs: uv,
# a git new enough for `git -C` and worktrees, and optionally gh (the GitHub
# CLI). If a module pulls in a compiler that breaks a source build, load the
# compiler you want last.
# if [ -z "${PYPSAUSA_MODULES+set}" ]; then
#     PYPSAUSA_MODULES=(
#         "uv"
#         "git"
#     )
# fi

# --- Caches --------------------------------------------------------------------
# uv, pip, XDG and matplotlib caches go under this root instead of $HOME, which
# often has a small quota. Caches are regenerable, so purged scratch space is
# fine. A group-shared root lets the uv cache be reused across checkouts.
# export PYPSAUSA_CACHE_ROOT="${PYPSAUSA_CACHE_ROOT:-${SCRATCH:-$HOME}/.cache/pypsa-usa}"

# --- TLS -----------------------------------------------------------------------
# Only if downloads in the retrieve_* rules fail with CERTIFICATE_VERIFY_FAILED:
# point the uv-managed Python at the system CA bundle. Never disable
# verification instead.
# export SSL_CERT_FILE="${SSL_CERT_FILE:-/path/to/ca-bundle.crt}"

# --- Solver licence ------------------------------------------------------------
# A site Gurobi licence, if your cluster provides one. Its major version must
# match the gurobipy pin in pyproject.toml. Not needed with HiGHS.
# export GRB_LICENSE_FILE="${GRB_LICENSE_FILE:-/path/to/gurobi.lic}"

# --- Scheduler -----------------------------------------------------------------
# sbatch reads these itself when the matching flag is absent (man sbatch, "INPUT
# ENVIRONMENT VARIABLES"), and workflow/run_slurm.sh passes them on to every rule
# job. Leave SBATCH_PARTITION unset where the scheduler routes jobs by size, and
# SBATCH_ACCOUNT unset where the site has no accounts. `sinfo -s` lists the
# partitions.
# export SBATCH_PARTITION="${SBATCH_PARTITION:-<partition>}"
# export SBATCH_ACCOUNT="${SBATCH_ACCOUNT:-<account>}"
# export SBATCH_MAIL_USER="${SBATCH_MAIL_USER:-<address>}"   # read by workflow/slurm_submit.sh

# The largest single job an agent may submit without asking first. Above any of
# these, on a partition not listed, or with no ceiling defined at all, the
# agent shows the #SBATCH header and asks. Memory is in sbatch syntax (G/M);
# time is [D-]HH:MM:SS.
# export PYPSAUSA_SUBMIT_MAX_CPUS="${PYPSAUSA_SUBMIT_MAX_CPUS:-8}"
# export PYPSAUSA_SUBMIT_MAX_MEM="${PYPSAUSA_SUBMIT_MAX_MEM:-64G}"
# export PYPSAUSA_SUBMIT_MAX_TIME="${PYPSAUSA_SUBMIT_MAX_TIME:-04:00:00}"
# export PYPSAUSA_SUBMIT_PARTITIONS="${PYPSAUSA_SUBMIT_PARTITIONS:-<partition> <partition>}"

# --- tjob ----------------------------------------------------------------------
# Where tjob writes its session logs; its partition defaults to SBATCH_PARTITION.
# export TJOB_LOGDIR="${TJOB_LOGDIR:-${SCRATCH:-$HOME}/tjob}"
