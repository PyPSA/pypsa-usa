---
name: hpc-status
description: Read the Slurm queue, or one job's log in a fixed order (environment failure, then Snakemake no-op, then Snakemake errors, then sacct/seff accounting), and report a one-line verdict with the request to use next time. Use when the user types /hpc-status or asks how a job went.
---

# /hpc-status: the queue, or one job

Safe on a login node: it only runs `squeue`, `sacct`, `seff`, `scontrol` and
reads logs. One look per invocation. If the user wants to keep watching, wait
at least 60 seconds between checks, never in a loop, and suggest
`sbatch --wait` or `--dependency` instead. Background:
`docs/source/about-slurm.md`. If the site profile names a policy file
(`PYPSAUSA_SITE_POLICY`), its rules win over this skill.

## Arguments

`/hpc-status` for your whole queue, `/hpc-status <jobid>` for one job.

## Step 1: The queue

```bash
squeue --me -o "%.10i %.20j %.9P %.2t %.10M %.10L %.4C %.8m %R"
```

One line per job: id, name, state, elapsed, and the reason if pending.
`Priority` and `Resources` mean it is waiting its turn. A limit reason (for
example `QOSMaxJobsPerUserLimit`) means a policy limit was reached. Neither is
a reason to submit another copy.

## Step 2: Find the log

```bash
sacct -j <id> --format=JobID,JobName%30,State,Elapsed,Timelimit,MaxRSS,ReqMem,AllocCPUS,ExitCode,WorkDir%60
scontrol show job <id> | grep -E 'StdOut|StdErr'      # while the job is still known to Slurm
```

A job from `workflow/job_template.sbatch` writes `<job-name>-<id>.out` in the
directory it was submitted from.

## Step 3: Read the log in this order

1. **Environment failure.** The first 20 lines. A template job prints
   `host= job= repo= venv=` and `sha=` first. If those are missing, or you see
   `command not found`, `bad interpreter`, `No module named`, `is not a
   PyPSA-USA checkout` or `CERTIFICATE_VERIFY_FAILED`, the work never ran: the
   script must `source workflow/slurm_env.sh`, the environment must exist, and
   the site profile must be right.
   ```bash
   grep -n 'command not found\|bad interpreter\|No module named\|FileNotFoundError\|not installed\|CERTIFICATE_VERIFY_FAILED' <log>
   ```
   Test failures that are all in tests spawning `snakemake` or `git` (such as
   `tests/static/test_dag_dryrun.py`) mean those were not on `PATH`.
   `Solver ... not installed` failures in `workflow/scripts/test/` mean the
   solver is missing on that machine. Say "environment" before "regression".
2. **Snakemake did nothing.** `Nothing to be done`, or a build that finished in
   seconds after a code change. Under `--rerun-triggers mtime` a code change
   reruns nothing. Compare `Elapsed` with what the stage normally takes; the
   cure is `--forcerun <rule>`.
3. **Snakemake failed.**
   ```bash
   grep -n 'Error in rule\|MissingOutputException\|IncompleteFilesException' <log>
   ```
   Then read that rule's log under `workflow/logs/`. After an interrupted run,
   `--rerun-incomplete` deals with `IncompleteFilesException`.
4. **The summary line** in the last 40 lines: `N passed, M failed`, or
   Snakemake's `... of ... steps (100%) done`.

## Step 4: Accounting

```bash
seff <id>
sacct -j <id> --format=JobID,State,Elapsed,MaxRSS,ReqMem,TotalCPU,AllocCPUS
```

`OUT_OF_MEMORY` and `TIMEOUT` are states, not exit codes. Compare `MaxRSS`
(on the `.batch` step) with `ReqMem`, and `TotalCPU` with `Elapsed` times
`AllocCPUS`. Next time request about 1.8 times the peak `MaxRSS`, the cores the
job used and about 1.5 times its `Elapsed`. A rule whose memory does not grow
with `attempt` will run out of memory again on retry.

## Step 5: Report

- the state and, if finished, a one-line verdict (passed, failed, environment
  failure, no-op, out of memory, timed out) with the log path;
- the deciding lines quoted from the log, not paraphrased;
- `MaxRSS`, `Elapsed`, CPU efficiency, and the request they suggest next time.

Do not resubmit a failed job until the cause is found and fixed. Then the next
submission goes through `/hpc-submit`.
