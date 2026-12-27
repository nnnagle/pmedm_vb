#!/bin/bash
#SBATCH --job-name=pmedm-rate
#SBATCH --account=acf-utk0011
#SBATCH --partition=campus
#SBATCH --qos=campus
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=06:00:00
#SBATCH --output=/lustre/isaac24/proj/UTK0496/pmedm_vb_runs/slurm-%A_%a.log
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=nnagle@utk.edu

# Fits for the learning rate's calibration (repeat_acs.py). One array task is one
# simulated survey of one PUMA, fitted at every rate in turn, without and then with
# known address counts:
#
#   sbatch --array=0-23 --export=ALL,TRUTHS=<folder>,FIRST=1,RATES="1 0.7 0.5" \
#       experiments/run_calibrate.sbatch
#
# TRUTHS holds one folder per PUMA. Task k takes PUMA k mod 6 and survey
# FIRST + k / 6. RATES are for both models; RATES_ADDRESSES overrides them for the
# one with address counts. Fits that exist are skipped, so a task can be run again.

set -eo pipefail
REPO=/lustre/isaac24/proj/UTK0496/pmedm_vb

module purge
source /sw/isaac/applications/anaconda3/2024.06/rhel8_cascadelake_binary/anaconda3-2024.06/etc/profile.d/conda.sh
conda activate /lustre/isaac24/proj/UTK0496/envs/pmedm_vb
set -u
export PMEDM_VB_OFFLINE=1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK}

PY=$CONDA_PREFIX/bin/python
case "$($PY -c 'import sys; print(sys.executable)')" in
    "$CONDA_PREFIX"/*) ;;
    *) echo "ERROR: python is not the pmedm_vb environment's" >&2; exit 1 ;;
esac

cd "$REPO"
PUMAS=("${TRUTHS:?set TRUTHS to the folder of truths}"/*/truth.json)
TASK=${SLURM_ARRAY_TASK_ID:?submit as an array}
FOLDER=$(dirname "${PUMAS[TASK % ${#PUMAS[@]}]}")
SURVEY=$(( ${FIRST:-1} + TASK / ${#PUMAS[@]} ))
RATES=${RATES:-1 0.7 0.5}
echo "node $(hostname), commit $(git rev-parse --short HEAD), $FOLDER survey $SURVEY, $(date)"

fit() {
    $PY -u -W ignore experiments/repeat_acs.py fit --survey followup --out "$FOLDER" \
        --first "$SURVEY" --samples "$SURVEY" "$@"
}
for rate in $RATES; do fit --rate "$rate"; done
for rate in ${RATES_ADDRESSES:-$RATES}; do fit --rate "$rate" --addresses; done
echo "done $(date)"
