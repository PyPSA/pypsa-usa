#!/bin/bash
# PyPSA-USA job template: one Slurm job that runs one piece of work (a build or
# solve, the tests, lint). Copy it, edit the copy, submit from the repository
# root so that $SLURM_SUBMIT_DIR is the checkout:
#
#   mkdir -p "${SCRATCH:-$HOME}/jobs"
#   cp workflow/job_template.sbatch "${SCRATCH:-$HOME}/jobs/my_run.sbatch"
#   bash -n "${SCRATCH:-$HOME}/jobs/my_run.sbatch"
#   sbatch "${SCRATCH:-$HOME}/jobs/my_run.sbatch"
#
# Keep the copy you submitted: it is the record of what ran.
#
# Sizing: read the last comparable job first,
#   sacct -j <id> --format=JobID,JobName,State,Elapsed,MaxRSS,ReqMem,TotalCPU,AllocCPUS
# and request about 1.8x its peak MaxRSS, the cores the work can use and about
# 1.5x its Elapsed. The partition is not set here: sbatch takes it from
# SBATCH_PARTITION in the shell that runs sbatch, else the cluster default.
# The site profile exports it, but only once that shell has sourced the
# profile (or workflow/slurm_env.sh); the `source` in section 2 below runs
# inside the job, after the partition is chosen. Add `#SBATCH --partition=...`
# to fix it in the script. See docs/source/about-slurm.md.
#
#SBATCH --job-name=pypsa-usa
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=%x-%j.out
#
# Slurm does not create the --output directory; a missing one kills the job at
# launch without a message. The relative path above lands in the submit
# directory, which exists.

set -euo pipefail

# --- 1. The repository ---------------------------------------------------------
# sbatch runs a spooled copy of this file, so its own path is useless here.
# The directory you ran sbatch from wins when it is a checkout, so a job
# submitted from a worktree runs that worktree even if the submitting shell
# exported another checkout's PYPSAUSA_REPO (slurm_env.sh exports it and sbatch
# passes the environment on). PYPSAUSA_REPO is the fallback.
REPO="${SLURM_SUBMIT_DIR:-$PWD}"
if [ ! -f "$REPO/workflow/Snakefile" ] && [ -n "${PYPSAUSA_REPO:-}" ]; then
    REPO="$PYPSAUSA_REPO"
fi
if [ ! -f "$REPO/workflow/Snakefile" ]; then
    echo "ERROR: $REPO is not a PyPSA-USA checkout; submit from the repository root or set PYPSAUSA_REPO" >&2
    exit 1
fi
cd "$REPO"

# --- 2. Environment ------------------------------------------------------------
# A worktree or a shared environment: export PYPSAUSA_VENV=/path/to/venv here.
source workflow/slurm_env.sh
echo "host=$(hostname) job=${SLURM_JOB_ID:-none} repo=$REPO venv=$UV_PROJECT_ENVIRONMENT"
echo "sha=$(git rev-parse --short HEAD) dirty_files=$(git status --porcelain | wc -l)"
# A dirty tree is allowed, but it is on the record. sed reads its whole input:
# `head` would close the pipe early and, under pipefail, kill the job here.
git --no-pager status --short | sed -n '1,20p'

# --- 3. Work: keep exactly one block -------------------------------------------
# (a) Build or solve one config inside this job. The target goes BEFORE
#     --configfile, which takes several values and would swallow it.
cd workflow
snakemake -j "${SLURM_CPUS_PER_TASK:-1}" data_model \
    --configfile repo_data/config/config.tutorial.yaml \
    --rerun-incomplete --printshellcmds

# (b) The fast tests, as CI runs them. Full output to the log, never `| tail`.
# python -m pytest -m fast -rfE

# (c) Lint at the versions CI uses (ruff, snakefmt; .pre-commit-config.yaml).
#     The ruff in the dev extra is older than that pin.
# pre-commit run --all-files
