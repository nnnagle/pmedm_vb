#!/bin/bash
#SBATCH --job-name=s6-profile
#SBATCH --account=isaac-utk0533
#SBATCH --partition=campus
#SBATCH --qos=campus
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=/lustre/isaac24/proj/UTK0533/pmedm_vb_runs/latent/logs/slurm-profile-%j.log

# Profile one step 6 stage 2 unit on CPU (experiments/profile/step6_profile.py),
# BLAS threads = --cpus-per-task. Arguments go to the script: its own, then --
# and the driver's. One run per thread count, each with its own --out, e.g.
#
#   P=$R/latent/step6/profile
#   for c in 1 4 8; do
#     sbatch --cpus-per-task=$c experiments/profile/step6_profile.sbatch --profile-out $P/t$c -- \
#       $A --out $P/t$c --phase final --final-c 2 --final-tau 2 --draws 4 --rounds 2 --unit 0
#   done
#
# The last --out wins over $A's. Not part of the runs: it lives outside
# experiments/latent/, so it does not change the units' provenance.

set -eo pipefail
REPO=${PMEDM_VB_REPO:-/lustre/isaac24/proj/UTK0533/pmedm_vb_embed}

module purge
source /sw/isaac/applications/anaconda3/2024.06/rhel8_cascadelake_binary/anaconda3-2024.06/etc/profile.d/conda.sh
conda activate "${PMEDM_VB_ENV:-/lustre/isaac24/proj/UTK0533/envs/pmedm_vb}"
export PYTHONPATH=$REPO/src
set -u
export PMEDM_VB_DATA=${PMEDM_VB_DATA:-/lustre/isaac24/scratch/$USER/pmedm_vb_paper_data}
export PMEDM_VB_OFFLINE=1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK}

PY=$CONDA_PREFIX/bin/python
case "$($PY -c 'import pmedm_vb; print(pmedm_vb.__file__)')" in
    "$REPO"/src/*) ;;
    *) echo "ERROR: pmedm_vb is not imported from $REPO/src" >&2; exit 1 ;;
esac

cd "$REPO"
echo "node $(hostname), ${SLURM_CPUS_PER_TASK} threads, commit $(git rev-parse --short HEAD), $(date)"
lscpu | grep -E "Model name|^CPU\(s\)" || true
$PY -u experiments/profile/step6_profile.py "$@"
echo "done $(date)"
