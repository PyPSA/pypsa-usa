#!/bin/bash
# Re-solve the 260908 runs with the current code (per-period p_nom_opt_{year} columns).
# Submits one lightweight snakemake driver job per config; each driver submits that
# run's solve_network / export_statistics / plot jobs via config/260908_config/config.cluster.yaml.
# Each run has its own resources/ dir (shared_resources: false), so the drivers can run in parallel.
#
# Usage (from workflow/):  bash run_slurm_260908.sh            # all runs below
#                          bash run_slurm_260908.sh <run> ...  # only the named runs
# Q12 is excluded: it was solved Sep 23 and its per-period capacities were backfilled Sep 30.

set -euo pipefail
cd /oak/stanford/groups/iazevedo/henry/pypsa-usa/workflow

RUNS=(
    egs_conus_z134_bau_260908
    egs_conus_z134_nz2050_260908
    egs_conus_z134_nz2050_rtc_260908
    no_egs_conus_z134_bau_260908
    no_egs_conus_z134_nz2050_260908
)
if [ $# -gt 0 ]; then RUNS=("$@"); fi

mkdir -p logs/run_slurm

for run in "${RUNS[@]}"; do
    cfg=config/260908_config/config.${run}.yaml
    [ -f "$cfg" ] || { echo "missing $cfg" >&2; exit 1; }
    # Driver runs on serc (7-day limit) rather than service (2-day): if the driver dies
    # while solve_network is still running, the next snakemake call would resubmit the
    # ~1-day solve from scratch.
    sbatch <<EOF
#!/bin/bash
#SBATCH -A iazevedo
#SBATCH -p serc
#SBATCH --job-name=smk-${run}
#SBATCH --time=6-23:59:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH -o logs/run_slurm/smk-driver-${run}-%j.out
#SBATCH -e logs/run_slurm/smk-driver-${run}-%j.err
#SBATCH --mail-type=FAIL
#SBATCH --mail-user=hdaniels@stanford.edu

set -euo pipefail
cd /oak/stanford/groups/iazevedo/henry/pypsa-usa/workflow
export GRB_LICENSE_FILE=/share/software/user/restricted/gurobi/11.0.2/licenses/gurobi.lic

/home/groups/iazevedo/henry/miniforge3/bin/mamba run -n pypsa-usa \\
  snakemake --cluster "sbatch -A {cluster.account} --mail-type ALL --mail-user {cluster.email} -p {cluster.partition} -o {cluster.output} -e {cluster.error} -c {threads} --mem {resources.mem_mb} --time {cluster.walltime}" \\
    --cluster-config config/260908_config/config.cluster.yaml \\
    --jobs 40 --latency-wait 60 --rerun-incomplete \\
    --configfile ${cfg} \\
    --set-resources add_electricity:mem_mb=200000
EOF
    echo "  ^ ${run}"
done
