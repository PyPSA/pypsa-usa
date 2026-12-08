#!/bin/bash
#SBATCH -A iazevedo
#SBATCH -p normal
#SBATCH --job-name=jupyter
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH -o logs/jupyter/jupyter-%j.out
#SBATCH -e logs/jupyter/jupyter-%j.err

cd /oak/stanford/groups/iazevedo/henry/pypsa-usa/workflow

echo "NODE: $(hostname)"

/home/groups/iazevedo/henry/miniforge3/bin/mamba run -n pypsa-usa \
    jupyter notebook --no-browser --port=8889 --ip=0.0.0.0
