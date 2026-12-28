#!/bin/bash
#SBATCH --job-name=pmedm-truth
#SBATCH --account=acf-utk0011
#SBATCH --partition=campus
#SBATCH --qos=campus
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=/lustre/isaac24/proj/UTK0496/pmedm_vb_runs/slurm-%A_%a.log
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=nnagle@utk.edu

# The simulated populations of the calibration (repeat_acs.py), from the published files
# to a folder per PUMA that run_calibrate.sbatch can fit. Compute nodes cannot reach
# census.gov, so download first, from a login or data transfer node:
#
#   bash experiments/prepare_truths.sbatch prefetch
#
# then one array task per PUMA:
#
#   sbatch --array=0-5 --export=ALL,TRUTHS=<folder> experiments/prepare_truths.sbatch
#
# Per PUMA: its inputs and held-out tables; a population fitted to all its published
# tables, in <folder>_sizes, which gives the group quarters' sizes and the vacant units;
# the truth, of whole households from similar PUMAs; the weighted survey's scale; and the
# neighbourhood dimensions. Steps already done are skipped.

set -eo pipefail
REPO=${REPO:-/lustre/isaac24/proj/UTK0496/pmedm_vb}
AREAS=("plainfield 34 039 3401903" "eastbaltimore 24 510 2400804" "sampsonduplin 37 163 3703900"
       "chattanooga 47 065 4703401" "irving 48 113 4802321" "chinatown 06 075 0607509")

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
export PMEDM_VB_DATA=${PMEDM_VB_DATA:-/lustre/isaac24/scratch/$USER/pmedm_vb_data}
cd "$REPO"

if [ "${1:-}" = prefetch ]; then
    for area in "${AREAS[@]}"; do
        read -r NAME STATE COUNTY PUMA <<< "$area"
        $PY experiments/run_map.py prefetch --name "$NAME" --state "$STATE" --county "$COUNTY" --tables all
    done
    exit
fi

export PMEDM_VB_OFFLINE=1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
export OPENBLAS_NUM_THREADS=$OMP_NUM_THREADS MKL_NUM_THREADS=$OMP_NUM_THREADS
read -r NAME STATE COUNTY PUMA <<< "${AREAS[${SLURM_ARRAY_TASK_ID:?submit as an array}]}"
OUT=${TRUTHS:?set TRUTHS to the folder for the truths}/$PUMA
SIZES=${TRUTHS%/}_sizes/$PUMA
INPUTS=$PMEDM_VB_DATA/processed/inputs/$NAME-2024-5yr/$PUMA
echo "node $(hostname), commit $(git rev-parse --short HEAD), $NAME $PUMA, $(date)"

for step in assemble heldout; do
    $PY -W ignore experiments/run_map.py $step --name "$NAME" --state "$STATE" --county "$COUNTY" \
        --tables all --puma "$PUMA"
done
repeat() { $PY -u -W ignore experiments/repeat_acs.py "$@"; }
area=(--name "$NAME" --state "$STATE" --puma "$PUMA")
[ -f "$SIZES/truth.json" ] || repeat truth "${area[@]}" --inputs "$INPUTS" --match all --out "$SIZES"
[ -f "$SIZES/vacant.npy" ] || repeat vacant "${area[@]}" --out "$SIZES"
[ -f "$OUT/truth.json" ] || repeat truth "${area[@]}" --inputs "$INPUTS" --source donors \
    --sizes "$SIZES" --out "$OUT"
cp "$SIZES/vacant.npy" "$OUT/"
[ -f "$OUT/scale.json" ] || repeat scale "${area[@]}" --out "$OUT"
[ -f "$OUT/dimensions.npz" ] || repeat dimensions "${area[@]}" --out "$OUT"
echo "done $(date)"
