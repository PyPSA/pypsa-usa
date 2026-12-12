# shellcheck shell=bash
# PyPSA-USA site profile -- worked example for Stanford's Sherlock cluster.
#
# A site profile holds every value that is specific to one cluster, so that the
# Slurm layer itself (workflow/slurm_env.sh, workflow/bin/tjob,
# workflow/job_template.sbatch, the /submit skill) carries none. Copy this file
# and edit the copy:
#
#   cp workflow/repo_data/site/site_env.sherlock.sh workflow/config/site_env.sh
#
# workflow/config/ is gitignored, so your copy (with your group's partition,
# cache path and licence) never reaches git. To keep the profile elsewhere,
# export PYPSAUSA_SITE_ENV=/path/to/site_env.sh; PYPSAUSA_SITE_ENV=none means
# "this machine needs no profile".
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
#
# Other clusters: copy this file to site_env.<cluster>.sh, keep the variable
# names, change the values. Every variable is optional.

# --- Identity ------------------------------------------------------------------
export PYPSAUSA_SITE_NAME="${PYPSAUSA_SITE_NAME:-sherlock}"

# The site's own rules for automated tools, read before any work on the
# cluster. Empty when the site publishes none.
export PYPSAUSA_SITE_POLICY="${PYPSAUSA_SITE_POLICY:-/etc/agents/AGENTS.md}"

# Shell glob matched against `hostname`: a match with no $SLURM_JOB_ID is a
# login node, where only editing, inspection and job submission happen.
export PYPSAUSA_LOGIN_HOST_PATTERN="${PYPSAUSA_LOGIN_HOST_PATTERN:-*-ln*}"

# --- Modules -------------------------------------------------------------------
# Loaded in this order by workflow/slurm_env.sh, one `module load` per entry; an
# entry that fails to load is reported and skipped. Check versions with
# `ml spider <name>`. On Sherlock the uv and gh modules pull in a newer gcc, and
# gcc 14 fails the source build of one dependency (datrie), so gcc is loaded
# LAST. The system git is 1.8, too old for `git -C` and worktrees. gh (the
# GitHub CLI) is optional; the /pr skill uses it. Sherlock runs CentOS 7
# (glibc 2.17), for which highspy 1.16 has no wheel, so `uv sync` builds highspy
# and highspy-extras from source: that build needs cmake, and git plus network
# access to GitHub (it fetches OpenBLAS). That build was checked with gcc 14.2
# and cmake 3.31.4 in a compute-node job, not with the gcc 12.4.0 loaded here.
if [ -z "${PYPSAUSA_MODULES+set}" ]; then
    PYPSAUSA_MODULES=(
        "devel uv/0.10.8"
        "system git/2.45.1"
        "devel gh/2.88.1"
        "devel cmake/3.31.4"
        "gcc/12.4.0"
    )
fi

# --- Caches --------------------------------------------------------------------
# uv, pip, XDG and matplotlib caches go under this root instead of $HOME, which
# has a small quota. Caches are regenerable, so purged scratch space is fine.
# A group-shared root (e.g. under $GROUP_SCRATCH) lets the uv cache be reused
# across checkouts.
export PYPSAUSA_CACHE_ROOT="${PYPSAUSA_CACHE_ROOT:-${SCRATCH:-$HOME}/.cache/pypsa-usa}"

# --- TLS -----------------------------------------------------------------------
# The uv-managed CPython looks for /etc/ssl/cert.pem, which CentOS 7 does not
# have, so urllib downloads in the retrieve_* rules fail with
# CERTIFICATE_VERIFY_FAILED. Point it at the system store; never disable
# verification instead.
export SSL_CERT_FILE="${SSL_CERT_FILE:-/etc/pki/tls/certs/ca-bundle.crt}"

# --- Solver licence ------------------------------------------------------------
# Sherlock's site Gurobi licence. Pick the directory whose major version matches
# the gurobipy pin in pyproject.toml (13.x when this was written; list them with
# ls /share/software/user/restricted/gurobi/). Harmless when the solver is
# HiGHS. Leave unset on a laptop with its own licence.
export GRB_LICENSE_FILE="${GRB_LICENSE_FILE:-/share/software/user/restricted/gurobi/13.0.1/licenses/gurobi.lic}"

# --- Scheduler -----------------------------------------------------------------
# sbatch reads these itself when the matching flag is absent (man sbatch, "INPUT
# ENVIRONMENT VARIABLES"), and workflow/run_slurm.sh passes them on to every rule
# job. `normal` is Sherlock's public partition; replace it with your group's
# partition if you have one. Sherlock has no accounts: leave SBATCH_ACCOUNT
# unset. Check partitions and their limits with `sh_part`.
export SBATCH_PARTITION="${SBATCH_PARTITION:-normal}"
# export SBATCH_ACCOUNT="${SBATCH_ACCOUNT:-}"
# export SBATCH_MAIL_USER="${SBATCH_MAIL_USER:-}"   # read by workflow/slurm_submit.sh

# The largest single job an agent may submit without asking first. Above any of
# these, on a partition not listed, or with no ceiling defined at all, the
# agent shows the #SBATCH header and asks. Memory is in sbatch syntax (G/M);
# time is [D-]HH:MM:SS.
export PYPSAUSA_SUBMIT_MAX_CPUS="${PYPSAUSA_SUBMIT_MAX_CPUS:-8}"
export PYPSAUSA_SUBMIT_MAX_MEM="${PYPSAUSA_SUBMIT_MAX_MEM:-64G}"
export PYPSAUSA_SUBMIT_MAX_TIME="${PYPSAUSA_SUBMIT_MAX_TIME:-04:00:00}"
export PYPSAUSA_SUBMIT_PARTITIONS="${PYPSAUSA_SUBMIT_PARTITIONS:-normal dev}"

# --- tjob ----------------------------------------------------------------------
# Where tjob writes its session logs; its partition defaults to SBATCH_PARTITION.
export TJOB_LOGDIR="${TJOB_LOGDIR:-${SCRATCH:-$HOME}/tjob}"
