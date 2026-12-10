---
name: submit
description: Write a Slurm job script from workflow/job_template.sbatch for one piece of work (tests, lint, a config build or solve, a script), size it from the last comparable job, check it against the site profile's submit ceiling, submit it and report the job id. Use when the user types /submit or asks to run something as a Slurm job.
---

# /submit: one piece of work as one Slurm job

One job, one script, one `sbatch`. The script is the record of what ran: write
it to a file, check it with `bash -n`, keep it, and never replace it with a
long `srun ... bash -c` one-liner. Background: `docs/source/about-slurm.md`.

## Arguments

`/submit <what>`, for example `/submit tests`, `/submit lint`,
`/submit tutorial data_model`, `/submit config/config.my_scenario.yaml all`,
`/submit workflow/scripts/foo.py`.

## Step 1: Read the site

Run these from the repository root:

```bash
hostname; echo "job: ${SLURM_JOB_ID:-none}"
( set +u; profile="${PYPSAUSA_SITE_ENV:-workflow/config/site_env.sh}"
  [ "$profile" != none ] && [ -f "$profile" ] && . "$profile"
  env | grep -E '^(PYPSAUSA_|SBATCH_)' | sort )
```

- If `PYPSAUSA_SITE_POLICY` names a file, read it before anything else. It wins
  over this skill.
- No profile: there is no ceiling, so every submission is shown to the user
  and confirmed (step 4). Suggest `/setup`.

## Step 2: Turn `<what>` into a work block

| argument | work block (from the repository root) | default size |
|---|---|---|
| `tests` | `python -m pytest -m fast -rfE` | 4 CPU / 16 GB / 1 h |
| `tests integration` | `python -m pytest -m integration -rfE` (needs `workflow/data/` and `workflow/cutouts/`) | 8 CPU / 32 GB / 3 h |
| `lint` | `pre-commit run --all-files` | 1 CPU / 4 GB / 30 min |
| `tutorial [target]` | `cd workflow && snakemake -j "$SLURM_CPUS_PER_TASK" <target> --configfile repo_data/config/config.tutorial.yaml --rerun-incomplete` | 4 CPU / 16 GB / 2 h |
| `<config>.yaml [target]` | the same with that config; the target defaults to `data_model` and goes before `--configfile` | from step 3 |
| a script path | `python <path> [args]` or `bash <path> [args]` | from step 3, or ask |
| anything else | ask the user for the command; do not guess | |

A whole-USA run, several values of a wildcard, sector coupling or a campaign of
configurations is not one job: it is `workflow/run_slurm.sh`, one job per rule
(see the doc). Its driver is itself a small, long job; submitting it goes
through step 4 like any other.

## Step 3: Size it

```bash
sacct -u "$USER" -S "$(date -d '-14 days' +%F)" -X \
    --format=JobID,JobName%30,State,Elapsed,MaxRSS,ReqMem,AllocCPUS | grep -i <keyword>
sacct -j <id> --format=JobID,JobName,State,Elapsed,MaxRSS,ReqMem,TotalCPU,AllocCPUS
```

From the last comparable job's `.batch` step: about 1.8 times its `MaxRSS`, the
cores the work uses (Snakemake's `-j`, a solver's `threads`) and about 1.5 times
its `Elapsed`. With no comparable job, use the table default. Say which job the
numbers came from. Always set `--time`.

## Step 4: Check the ceiling

The job may be submitted without asking only if all of these hold:

- the profile defines `PYPSAUSA_SUBMIT_MAX_CPUS`, `PYPSAUSA_SUBMIT_MAX_MEM` and
  `PYPSAUSA_SUBMIT_MAX_TIME`, and the request is at or below each;
- the partition (`--partition`, else `SBATCH_PARTITION`) is listed in
  `PYPSAUSA_SUBMIT_PARTITIONS`, and the time fits that partition's own limit
  (`scontrol show partition <name>`, `MaxTime`).

Otherwise show the user the `#SBATCH` header and the work block and ask. Never
raise a limit to make a job fit.

## Step 5: Write the script

Copy `workflow/job_template.sbatch` to `${SCRATCH:-$HOME}/jobs/<name>.sbatch`
with a short, dated name (`tests-20261210`, `tutorial-20261210`). Set the
`#SBATCH` lines from step 3 and keep exactly one work block. Keep
`set -euo pipefail`, the `REPO` lines and `source workflow/slurm_env.sh`. For a
worktree, add `export PYPSAUSA_VENV=<its environment>` before the `source` line.
Test output goes to the log in full: `-rfE`, never `| tail`.

```bash
mkdir -p "${SCRATCH:-$HOME}/jobs"
bash -n "${SCRATCH:-$HOME}/jobs/<name>.sbatch"
```

## Step 6: Submit

From the repository root, so that `$SLURM_SUBMIT_DIR` is the checkout:

```bash
sbatch "${SCRATCH:-$HOME}/jobs/<name>.sbatch"
sbatch --dependency=afterok:<first id> "${SCRATCH:-$HOME}/jobs/<second>.sbatch"   # a chain
```

Submit a second stage at once with `--dependency=afterok:<id>` rather than
waiting for the first. To block until a job ends, use `sbatch --wait`. From now
until the job ends, the checkout it reads is read-only.

## Step 7: Report

- the job id, the script path, the log path (`<repository root>/<job-name>-<id>.out`
  with the template's `--output`), the `#SBATCH` header and the job that sized it;
- one `squeue --me -j <id>` line.

After that, wait at least 60 seconds between scheduler checks and never poll in
a loop. If the job fails, diagnose it with `/job-status <id>` before submitting
anything again; never resubmit a failed job without knowing why it failed, and
never submit a duplicate of a pending job.
