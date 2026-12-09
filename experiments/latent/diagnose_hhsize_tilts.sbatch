#!/bin/bash
#SBATCH --job-name=latent-s5tilt
#SBATCH --account=isaac-utk0533
#SBATCH --partition=campus
#SBATCH --qos=campus
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=/lustre/isaac24/proj/UTK0533/pmedm_vb_runs/latent/logs/slurm-%j.log

# The household-size tilts diagnostic: the cause (U refitted with one fitted
# table left out at a time) and a fix (household-size indicators added to the
# deviation basis), on replicate 0 of every region; arguments go to
# experiments/latent/diagnose_hhsize_tilts.py:
#
#   R=/lustre/isaac24/proj/UTK0533/pmedm_vb_runs
#   sbatch experiments/latent/diagnose_hhsize_tilts.sbatch \
#       --config experiments/embed/stage1_v2.json \
#       --regions experiments/latent/regions_tn.json \
#       --run $R/embed/stage1_v2/d16_g0.5_r0.01 --step1 $R/latent/step1_sigma \
#       --step3 $R/latent/step3 --step3b $R/latent/step3b --step4 $R/latent/step4 \
#       --step4c $R/latent/step4c --step5 $R/latent/step5 \
#       --out $R/latent/step5/diagnose_tilts --unit-replicates 0 --threads 16
#
# About 13 MAP fits of U per unit (one per variant) at about 30-60 s each:
# roughly 1.5-3 hours for the 13 units (projected). The summary is printed
# to the log and written to $R/latent/step5/diagnose_tilts/summary.txt. No
# numba needed: the default environment below works, and so does the numba
# environment if PMEDM_VB_ENV points to it. The output directory for the log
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
THREADS=${SLURM_CPUS_PER_TASK:-16}
for ((i = 1; i <= $#; i++)); do
    if [ "${!i}" = "--threads" ]; then j=$((i + 1)); THREADS=${!j}; fi
done
export OMP_NUM_THREADS=$THREADS
export OPENBLAS_NUM_THREADS=$THREADS
export MKL_NUM_THREADS=$THREADS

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
echo "environment: $CONDA_PREFIX; node $(hostname), ${SLURM_CPUS_PER_TASK} cores, $THREADS threads, commit $(git rev-parse --short HEAD), $(date)"
$PY -u experiments/latent/diagnose_hhsize_tilts.py "$@"
echo "done $(date)"
