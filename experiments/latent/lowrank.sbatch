#!/bin/bash
#SBATCH --job-name=latent-lr
#SBATCH --account=isaac-utk0533
#SBATCH --partition=campus
#SBATCH --qos=campus
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=24:00:00
#SBATCH --output=/lustre/isaac24/proj/UTK0533/pmedm_vb_runs/latent/logs/slurm-%j.log

# Stage 2 low-rank models on CPU; arguments go to experiments/latent/lowrank.py:
#
#   sbatch experiments/latent/lowrank.sbatch --config experiments/embed/stage1_v2.json \
#       --regions experiments/latent/regions_tn.json \
#       --run /lustre/isaac24/proj/UTK0533/pmedm_vb_runs/embed/stage1_v2/d16_g0.5_r0.01 \
#       --out /lustre/isaac24/proj/UTK0533/pmedm_vb_runs/latent/lowrank \
#       --theta-from /lustre/isaac24/proj/UTK0533/pmedm_vb_runs/latent/regional --workers 8
#
# Configurations with a done.json are skipped, so a timed-out job
# can be resubmitted unchanged. The output directory for the log
# (pmedm_vb_runs/latent) must exist before submitting.
# PMEDM_VB_REPO, PMEDM_VB_ENV and PMEDM_VB_DATA override the defaults below.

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
# One BLAS thread per process: the configurations run in --workers parallel processes.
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
echo "node $(hostname), ${SLURM_CPUS_PER_TASK} cores, commit $(git rev-parse --short HEAD), $(date)"
$PY -u experiments/latent/lowrank.py "$@"
echo "done $(date)"
