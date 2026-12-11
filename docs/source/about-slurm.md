(slurm)=
# Running on a Slurm Cluster

This page is for people, and for coding agents, who run PyPSA-USA on a shared
Slurm cluster. It covers the one-time setup of a cluster *site profile*, the
three ways to run the workflow and how to choose between them, how to size a
job, and how to read a job's log. How `workflow/run_slurm.sh` submits one job
per rule is described in {ref}`usage` under "Running on HPC Cluster".

Your cluster's own rules come first. If it publishes rules for automated tools,
name that file in the site profile (`PYPSAUSA_SITE_POLICY`) and read it before
any work on the cluster.

## The pieces

| file | what it is |
|---|---|
| `workflow/slurm_env.sh` | The environment prelude. `source` it at the top of every job script and interactive shell. It reads the site profile, loads its modules, moves caches under its cache root, puts the uv environment's `bin/` and `workflow/bin/` first on `PATH` and selects the non-interactive matplotlib backend. |
| `workflow/config/site_env.sh` | Your **site profile** (gitignored, you create it). Every value that is specific to one cluster lives here: modules, cache root, TLS bundle, solver licence, default partition, submit ceiling. |
| `workflow/repo_data/site/site_env.sherlock.sh` | A worked example of a site profile, for Stanford's Sherlock. Copy it and change the values. |
| `workflow/job_template.sbatch` | A job script for one piece of work (a build, a solve, the tests, lint). |
| `workflow/bin/tjob` | Runs a tmux session inside a Slurm batch job, for interactive work that survives a dropped connection. |
| `workflow/run_slurm.sh` | Runs Snakemake so that each rule becomes its own Slurm job. |
| `.claude/skills/{setup,submit,job-status}` | The `/setup`, `/submit` and `/job-status` commands for Claude Code. Other agents can read and follow the same files. |

## Set up once

1. **Seed the per-user files.** From the repository root, `bash init_pypsa_usa.sh`.

2. **Write the site profile.**

   ```console
   cp workflow/repo_data/site/site_env.sherlock.sh workflow/config/site_env.sh
   ```

   Edit the copy. It must contain assignments only, written as
   `export VAR="${VAR:-value}"`: the environment can override each one, and
   `export` is what lets `sbatch`, Python and the solver see the value. The
   one exception is the `PYPSAUSA_MODULES` array, which bash cannot export.
   Every variable is optional:

   | variable | meaning |
   |---|---|
   | `PYPSAUSA_MODULES` | bash array of `module load` arguments, loaded in order |
   | `PYPSAUSA_CACHE_ROOT` | root of the uv, pip, XDG and matplotlib caches; keep it off a small `$HOME` |
   | `SSL_CERT_FILE` | CA bundle, if the uv-managed Python cannot find the system one |
   | `GRB_LICENSE_FILE` | Gurobi licence, if your site provides one |
   | `SBATCH_PARTITION`, `SBATCH_ACCOUNT`, `SBATCH_MAIL_USER` | read by `sbatch` itself and by `workflow/slurm_submit.sh` (see {ref}`usage`) |
   | `PYPSAUSA_SUBMIT_MAX_CPUS`, `_MEM`, `_TIME` | the largest single job an agent may submit without asking |
   | `PYPSAUSA_SUBMIT_PARTITIONS` | the partitions that ceiling applies to, space-separated |
   | `PYPSAUSA_SITE_POLICY` | the site's rules for automated tools, if it publishes any |
   | `PYPSAUSA_LOGIN_HOST_PATTERN` | shell glob for login-node hostnames |
   | `TJOB_LOGDIR` | where `tjob` writes its logs |

   To keep the profile somewhere else, export `PYPSAUSA_SITE_ENV=/path/to/site_env.sh`.
   On a machine that needs none, `PYPSAUSA_SITE_ENV=none`.

3. **Build the environment on a compute node.** The build compiles a few
   packages, so it does not belong on a login node. Inside an allocation:

   ```console
   source workflow/slurm_env.sh
   uv sync --frozen --extra dev
   python -c "import pypsa, snakemake"
   ```

   On a cluster whose nodes run glibc older than 2.24 (RHEL or CentOS 7; check with
   `ldd --version`), `uv sync` builds `highspy` and `highspy-extras` from source. That
   needs a C/C++ compiler, CMake 3.15 or newer, and network access to GitHub from the
   compute node; put the compiler and CMake modules in `PYPSAUSA_MODULES`
   ({ref}`install_highs_source`).

   The environment is the repository's `.venv` unless you export `PYPSAUSA_VENV`.
   Give each git worktree its own `PYPSAUSA_VENV`, outside the checkout, and
   export it before every `source workflow/slurm_env.sh`.

4. **Make `tjob` callable before the prelude is sourced** (optional):

   ```console
   mkdir -p ~/.local/bin && ln -sf "$PWD/workflow/bin/tjob" ~/.local/bin/tjob
   ```

5. **Share the data cache** (optional). `workflow/data/` and `workflow/cutouts/`
   hold tens of GB of downloaded inputs. If your group keeps a copy, link it
   instead of downloading again; both paths are gitignored:

   ```console
   ln -s /path/to/shared/cache/data    workflow/data
   ln -s /path/to/shared/cache/cutouts workflow/cutouts
   ```

## Find out where you are

```console
hostname; echo "job: ${SLURM_JOB_ID:-none}"
```

No `SLURM_JOB_ID` and a hostname that matches `PYPSAUSA_LOGIN_HOST_PATTERN`
means a **login node**. There, edit files, inspect them, submit jobs and check
on them. Python, pytest, Snakemake, `uv sync` and solvers run inside a job.
With `SLURM_JOB_ID` set you are inside an allocation, and its CPUs and memory
are yours to use (`scontrol show job $SLURM_JOB_ID` shows its limits and time
left).

## Three ways to run

| | interactive allocation | one job runs the workflow | one job per rule |
|---|---|---|---|
| entry point | `tjob start`, then `snakemake` by hand | `workflow/job_template.sbatch` | `workflow/run_slurm.sh` |
| Snakemake runs in | your tmux session | the job | a small driver job |
| rules run in | the same allocation | the same job | a separate Slurm job each |
| per-rule memory in `sacct` | no | no | yes |

Choose by where the time and memory go:

- **Interactive** for an edit-and-test loop, a small configuration (the
  tutorial, one interconnect at coarse resolution) or when you want to see a
  traceback as it happens. An agent that faces more than two or three compute
  steps should suggest one.
- **One job** for a single configuration whose rules need similar resources,
  and for comparing two code versions, which needs one identical environment
  for both.
- **One job per rule** for the whole USA, several values of a wildcard, sector
  coupling, a campaign of many configurations, anything larger than one node,
  and any memory profiling, which needs each rule's `MaxRSS`.

### Interactive: `tjob`

`tjob` holds a Slurm batch job with a detached tmux session in it. Unlike an
`salloc` shell, the allocation survives closing your laptop: disconnecting ends
only the attach. The job ends when you exit the last shell in the session, or
at its time limit.

```console
tjob start -c 8 -m 32G -t 2:00:00              # submit, wait until it runs, attach
tjob start -n ca -c 16 -m 64G -t 8:00:00 -N    # a second, named session; -N: submit only
tjob attach -n ca                              # later, from any login node
tjob status                                    # your sessions, elapsed and remaining time
tjob stop -n ca                                # cancel it
```

Inside the session (`Ctrl-b d` detaches):

```console
source workflow/slurm_env.sh
cd workflow
snakemake -j8 data_model --configfile repo_data/config/config.tutorial.yaml
```

A session is billed for its whole lifetime, so size it for the work and
`exit` when you are done. To run a coding agent inside it, start the agent
after sourcing the prelude; the agent then runs Python and tests directly.

### One job

```console
mkdir -p "${SCRATCH:-$HOME}/jobs"
cp workflow/job_template.sbatch "${SCRATCH:-$HOME}/jobs/tutorial.sbatch"   # edit the copy
bash -n "${SCRATCH:-$HOME}/jobs/tutorial.sbatch"
source workflow/slurm_env.sh                                               # once per shell
sbatch "${SCRATCH:-$HOME}/jobs/tutorial.sbatch"                            # from the repository root
```

`sbatch` chooses the partition and account when you submit, from
`SBATCH_PARTITION` and `SBATCH_ACCOUNT` in the submitting shell. Sourcing the
prelude (or the site profile) there first is what puts the profile's values
in place; without it the job goes to the cluster's default partition unless
the script has its own `#SBATCH --partition=` line. The job runs the checkout
you submit from.

The template prints the host, job id, commit and whether the checkout is
dirty, then runs one block of work. Snakemake's `-j` is
`$SLURM_CPUS_PER_TASK`, so the `#SBATCH` header sizes both. Chain stages with
`sbatch --dependency=afterok:<jobid>` rather than watching a log.

### One job per rule

Follow "Running on HPC Cluster" in {ref}`usage`. Source `workflow/slurm_env.sh`
in the driver job before calling `run_slurm.sh`: the rule jobs inherit the
driver's environment, including `SBATCH_PARTITION` from the site profile.

## Size a request

Clusters bill and schedule by what you request, not what you use, and many
bill memory as well as CPUs. Before repeating a job, read the last comparable
one:

```console
sacct -j <jobid> --format=JobID,JobName,State,Elapsed,MaxRSS,ReqMem,TotalCPU,AllocCPUS
seff <jobid>
```

Request about 1.8 times its peak `MaxRSS` (the `.batch` step for a single job),
the cores it can use (a solver's `threads`, Snakemake's `-j`) and about 1.5
times its `Elapsed`. Every job states `--time`. Without a comparable job,
start small and measure.

For one job per rule, memory and threads come from each rule's `resources`
and `threads`. A rule whose memory does not grow with `attempt` will run out
of memory again on retry; raise it instead of resubmitting.

## Where things go

| what | where |
|---|---|
| code, configs, the environment | a filesystem meant for small files and kept long term, such as your home or group home directory |
| `workflow/data/`, `workflow/cutouts/` | the checkout, or a shared cache linked into it |
| `resources/`, `results/`, `logs/`, `benchmarks/` | inside `workflow/`, per `run: name:`; copy what must be kept to long-term storage |
| caches | `PYPSAUSA_CACHE_ROOT`; they are regenerable |
| job scripts you submitted | a jobs folder (`$SCRATCH/jobs` on many sites); keep the script of a run you will cite |
| Slurm logs | the submit directory (`%x-%j.out`, gitignored) or the job script's `--output` |

Scratch filesystems are often purged. Never keep the only copy of something
you need there.

## Read a job's log, in this order

1. **Environment failure.** The first lines of a job written from the template
   print `host= job= repo= venv=` and `sha=`. If they are missing, or the log
   shows `command not found`, `bad interpreter`, `No module named` or
   `is not a PyPSA-USA checkout`, the work never started: the script must
   `source workflow/slurm_env.sh` and the environment must exist. A test run
   whose failures are all in tests that spawn `snakemake` or `git` (such as
   `tests/static/test_dag_dryrun.py`) is an environment failure until shown
   otherwise: `snakemake` or a modern `git` was not on `PATH`. So are
   `Solver ... not installed` failures in `workflow/scripts/test/` on a machine
   without that solver.
2. **Snakemake did nothing.** A build that ends with `Nothing to be done`, or
   finishes in seconds after you changed code, ran nothing. With
   `--rerun-triggers mtime` a code change does not rerun anything. Force the
   changed rule with `--forcerun <rule>` (it propagates downstream) and compare
   the job's `Elapsed` with what the stage normally takes.
3. **Snakemake failed.** Search for `Error in rule`, `MissingOutputException`
   and `IncompleteFilesException`, then read that rule's own log under
   `workflow/logs/`.
4. **Accounting.** `sacct` and `seff` as above. `OUT_OF_MEMORY` and `TIMEOUT`
   are job states, not exit codes. Compare `MaxRSS` with `ReqMem` to size the
   next request.

## Rules for coding agents

1. Read the site policy (`PYPSAUSA_SITE_POLICY`) at the start of a session,
   and find out where you are before running anything.
2. On a login node, only edit, inspect, submit and check. Everything that
   computes goes in a job or an interactive allocation.
3. Write the job script to a file, check it with `bash -n`, then submit it.
   Keep the full test output in the log (`pytest -rfE`), never `| tail`.
4. Submit without asking only within the site's ceiling
   (`PYPSAUSA_SUBMIT_MAX_CPUS`, `_MEM`, `_TIME`) and on a partition in
   `PYPSAUSA_SUBMIT_PARTITIONS`. Above it, or when the site defines no ceiling,
   show the `#SBATCH` header and ask. Cancelling your own job needs no
   confirmation.
5. Wait at least 60 seconds between scheduler checks, never in a loop. Prefer
   `--dependency=afterok:<id>` or `sbatch --wait`.
6. Never resubmit a failed job before finding the cause (read its log in the
   order above). Never submit a duplicate of a job that is pending.
7. From `sbatch` until the job ends, treat the checkout it reads as read-only.
   Do other work in a separate worktree with its own `PYPSAUSA_VENV`.
8. Do not run two Snakemake drivers on one working directory unless every
   configuration has its own `run: name:`.

## Example site: Sherlock

Stanford's Sherlock cluster. The values below are what the example profile,
`workflow/repo_data/site/site_env.sherlock.sh`, encodes; checked on
2026-12-10.

- **Policy for agents.** `/etc/agents/AGENTS.md`, installed on every node, with
  topic files next to it. Read it at the start of every session; it wins over
  this page.
- **Where you are.** Login nodes have `-ln` in the hostname. `sh_dev` opens a
  short interactive shell on a compute node.
- **Partitions and hardware.** `sh_part` lists partitions with their limits and
  load, `sh_node_feat` the node features for `-C`. Sherlock has no accounts:
  leave `SBATCH_ACCOUNT` unset. `normal` is the public partition and `dev`
  allows at most 2 hours; groups may have their own.
- **Billing.** `scontrol show partition normal` reports
  `TRESBillingWeights=CPU=1,Mem=0.25G`: each GB of memory held bills a quarter
  of a CPU, so an idle memory reservation costs fair-share for every job of
  the group. Size from `sacct`.
- **Modules.** The example loads uv, a modern git (the system git is 1.8),
  the GitHub CLI and gcc 12, in that order: the uv and gh modules pull in
  gcc 14, which fails one dependency's source build.
- **TLS and Gurobi.** `SSL_CERT_FILE` points the uv-managed Python at the
  system CA bundle. The site Gurobi licence is under
  `/share/software/user/restricted/gurobi/<version>/licenses/`; pick the
  version whose major number matches the `gurobipy` pin in `pyproject.toml`.
- **Storage and purge.** Files in `$SCRATCH` and `$GROUP_SCRATCH` that are not
  modified for 90 days are deleted. Never refresh files to avoid that; move
  what must be kept to `$GROUP_HOME` or long-term storage. Put Python
  environments in `$GROUP_HOME` or `$HOME`, not in `$SCRATCH`.
- **Support.** An agent never contacts Research Computing for you. If the
  cluster looks broken, it stops and drafts a message with the hostname, time
  and job id, which you may send to `srcc-support@stanford.edu` yourself.
