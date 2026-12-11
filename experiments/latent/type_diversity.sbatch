#!/bin/bash
#SBATCH --job-name=type_diversity
#SBATCH --account=isaac-utk0533
#SBATCH --partition=campus
#SBATCH --qos=campus
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --constraint=intel
#SBATCH --output=/lustre/isaac24/proj/UTK0533/pmedm_vb_runs/latent/logs/slurm-%j.log

# PLAN_generative.md version 13: household type diversity, reported only (experiments/latent/type_diversity.py).
#
#   R=/lustre/isaac24/proj/UTK0533/pmedm_vb_runs
#   A="--config experiments/embed/stage1_v2.json --run $R/embed/stage1_v2/d16_g0.5_r0.01
#      --step1 $R/latent/step1_sigma --step3b $R/latent/step3b --inputs $R/latent/step6/inputs
#      --puma 4701502 --all-problem $R/latent/step6/sigma_check/4701502/problem_all
#      --out $R/latent/generative"
#   PMEDM_VB_REPO=$PWD sbatch experiments/latent/type_diversity.sbatch $A --seed 2 \
#       --report $HOME/gen_types.txt

set -eo pipefail
REPO=${PMEDM_VB_REPO:-/lustre/isaac24/proj/UTK0533/pmedm_vb_embed}

module purge
source /sw/isaac/applications/anaconda3/2024.06/rhel8_cascadelake_binary/anaconda3-2024.06/etc/profile.d/conda.sh
conda activate "${PMEDM_VB_ENV:-/lustre/isaac24/proj/UTK0533/envs/pmedm_vb}"
# After activation, and essential: the environment's editable install points at
# the other clone, so the package must come from this one's src/.
export PYTHONPATH=$REPO/src
set -u
export PMEDM_VB_DATA=${PMEDM_VB_DATA:-/lustre/isaac24/scratch/$USER/pmedm_vb_paper_data}
export PMEDM_VB_OFFLINE=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

PY=$CONDA_PREFIX/bin/python
case "$($PY -c 'import sys; print(sys.executable)')" in
    "$CONDA_PREFIX"/*) ;;
    *) echo "ERROR: python is not the pmedm_vb environment's" >&2; exit 1 ;;
esac
case "$($PY -c 'import pmedm_vb; print(pmedm_vb.__file__)')" in
    "$REPO"/src/*) ;;
    *) echo "ERROR: pmedm_vb is not imported from $REPO/src" >&2; exit 1 ;;
esac

cd "$REPO"
echo "node $(hostname), commit $(git rev-parse --short HEAD), $(date)"
$PY -u experiments/latent/type_diversity.py "$@"
echo "done $(date)"
