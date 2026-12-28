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
# simulated survey of one PUMA under one model, fitted at every rate in turn:
#
#   sbatch --array=0-95 --export=ALL,TRUTHS=<folder>,FIRST=1 experiments/run_calibrate.sbatch
#
# TRUTHS holds one folder per PUMA, made by prepare_truths.sbatch. DESIGN is the simulated
# survey: weighted, the paper's, or followup, with a model of nonresponse. A model is
# alpha:dims, dims 0 being the plain base weights. With P PUMAs and M models, task k
# takes PUMA k mod P, model k / P mod M and survey FIRST + k / (P M), so with the
# defaults (6 PUMAs, 4 models) every 24 tasks are one survey of every PUMA under every
# model. RATES_ADDRESSES adds fits with known address counts at those rates (followup
# only). CASES=1 also keeps each fit's multipliers and compares fractional, rounded and
# swapped populations from them (the cases step); it cannot use a fit made without it.
# Fits that exist are skipped, so a task can be run again. Then, for each model,
#
#   python experiments/repeat_acs.py calibrate --survey weighted --out <folder> --alpha 1 --dims 3
#
# chooses the rate on survey 1. To test it, fit later surveys at that rate (MODELS=1:3,
# FIRST=2, RATES=<rate>) and run calibrate again.

set -eo pipefail
REPO=${REPO:-/lustre/isaac24/proj/UTK0496/pmedm_vb}
DESIGN=${DESIGN:-weighted}

if [ -z "${PY:-}" ]; then
    module purge
    source /sw/isaac/applications/anaconda3/2024.06/rhel8_cascadelake_binary/anaconda3-2024.06/etc/profile.d/conda.sh
    conda activate /lustre/isaac24/proj/UTK0496/envs/pmedm_vb
    PY=$CONDA_PREFIX/bin/python
    case "$($PY -c 'import sys; print(sys.executable)')" in
        "$CONDA_PREFIX"/*) ;;
        *) echo "ERROR: python is not the pmedm_vb environment's" >&2; exit 1 ;;
    esac
fi
set -u
export PMEDM_VB_OFFLINE=1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
export OPENBLAS_NUM_THREADS=$OMP_NUM_THREADS MKL_NUM_THREADS=$OMP_NUM_THREADS

cd "$REPO"
PUMAS=("${TRUTHS:?set TRUTHS to the folder of truths}"/*/truth.json)
read -ra MODELS <<< "${MODELS:-1:3 0.1:3 1:0 0.1:0}"
TASK=${SLURM_ARRAY_TASK_ID:?submit as an array}
P=${#PUMAS[@]} M=${#MODELS[@]}
FOLDER=$(dirname "${PUMAS[TASK % P]}")
MODEL=${MODELS[TASK / P % M]}
ALPHA=${MODEL%:*} DIMS=${MODEL#*:}
SURVEY=$(( ${FIRST:-1} + TASK / (P * M) ))
RATES=${RATES:-1 0.7 0.5 1.4}
echo "node $(hostname), commit $(git rev-parse --short HEAD), $FOLDER $DESIGN survey $SURVEY," \
     "alpha $ALPHA, $DIMS dimensions, $(date)"

run() {
    local step=$1; shift
    $PY -u -W ignore experiments/repeat_acs.py "$step" --survey "$DESIGN" --out "$FOLDER" \
        --first "$SURVEY" --samples "$SURVEY" --alpha "$ALPHA" --dims "$DIMS" "$@"
}
for rate in $RATES; do
    run fit --rate "$rate" ${CASES:+--keep-states}
    if [ -n "${CASES:-}" ]; then run cases --rate "$rate"; fi
done
for rate in ${RATES_ADDRESSES:-}; do run fit --rate "$rate" --addresses; done
echo "done $(date)"
