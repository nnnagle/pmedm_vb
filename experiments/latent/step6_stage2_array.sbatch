#!/bin/bash
#SBATCH --job-name=latent-s6st2a
#SBATCH --account=isaac-utk0533
#SBATCH --partition=campus
#SBATCH --qos=campus
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=04:00:00
#SBATCH --output=/lustre/isaac24/proj/UTK0533/pmedm_vb_runs/latent/logs/slurm-%A_%a.log

# Step 6's stage 2 (PLAN_latent_step6.md section 24) as a job array: each
# task runs --units-per-task units side by side (step6_stage2.py --unit
# $SLURM_ARRAY_TASK_ID --workers $SLURM_CPUS_PER_TASK), so give sbatch
# --cpus-per-task=k and --mem=k*8G for k units per task. Without --array it
# runs the arguments as given (the choose step). Small, short tasks fit
# backfill; step6_stage2.sbatch runs a phase as one job instead. The campus
# QOS allows 96 submitted jobs per user (48 running): 100 selection units go
# as 50 tasks of 2.
#
#   R=/lustre/isaac24/proj/UTK0533/pmedm_vb_runs
#   A="--config experiments/embed/stage1_v2.json --run $R/embed/stage1_v2/d16_g0.5_r0.01
#      --step1 $R/latent/step1_sigma --step3b $R/latent/step3b --inputs $R/latent/step6/inputs
#      --puma 4701502 --all-problem $R/latent/step6/sigma_check/4701502/problem_all
#      --out $R/latent/step6/stage2 --c-grid 0.125 0.25 0.5 1 2 4"   # 16 rounds, damping 0.5 by default
#   python experiments/latent/step6_stage2.py $A --phase select --list-units   # indices
#   # 1. the real data (30 units, one per task):
#   J=$(sbatch --parsable --array=0-29 experiments/latent/step6_stage2_array.sbatch $A --phase select)
#   sbatch --dependency=afterany:$J experiments/latent/step6_stage2_array.sbatch $A --phase choose
#   # 2. SBG-M at a setting (90 units, 2 per task), then choose with both kinds:
#   M="--sources sbgm --true-c <c> --true-tau <m>"
#   J=$(sbatch --parsable --array=0-44 --cpus-per-task=2 --mem=16G \
#         experiments/latent/step6_stage2_array.sbatch $A $M --phase select --units-per-task 2)
#   sbatch --dependency=afterany:$J experiments/latent/step6_stage2_array.sbatch $A $M --phase choose
#   # 3. the final phase per kind: real (1 unit), SBG-M (20 units)
#   sbatch --array=0 experiments/latent/step6_stage2_array.sbatch $A --phase final \
#         --final-c 2 --final-tau 2     # the real data's pair set by the user (§26)
#   sbatch --array=0-19 experiments/latent/step6_stage2_array.sbatch $A $M --phase final
#   # §27: SBG-M's final phase at its true pair (20 units per setting)
#   sbatch --array=0-19 --time=08:00:00 experiments/latent/step6_stage2_array.sbatch $A $M --phase final --final-at-truth
#   # with 8 threads per unit for the draws (any phase):
#   PMEDM_VB_THREADS=8 sbatch --array=0-19 --cpus-per-task=8 --mem=16G --time=08:00:00 \
#         experiments/latent/step6_stage2_array.sbatch $A $M --phase final --final-at-truth
#   # §28 item 1: the oracle arms (after step6_oracle_sigma.sbatch at the setting)
#   PMEDM_VB_THREADS=8 sbatch --array=0-19 --cpus-per-task=8 --mem=16G --time=08:00:00 \
#         --constraint=intel experiments/latent/step6_stage2_array.sbatch $A $M --phase final \
#         --final-at-truth --arms oracle oracle-block --oracle $R/latent/step6/oracle
#
# --array=0-49%N caps the tasks running at once. A failed or timed-out task is
# rerun by its index alone (--array=I, the same --units-per-task). A unit is skipped only if its
# done.json has this run's code commit and settings; otherwise it is rerun.
# The choose step stops with an error if any (c, tau) pair lacks units with
# this run's commit and settings. Do not run this alongside
# step6_stage2.sbatch on the
# same phase: the check happens when a task starts.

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

# PMEDM_VB_THREADS (default 1) threads per unit for the draws' sparse
# products; the units side by side are --cpus-per-task / PMEDM_VB_THREADS.
THREADS=${PMEDM_VB_THREADS:-1}
WORKERS=$(( SLURM_CPUS_PER_TASK / THREADS ))
[ "$WORKERS" -ge 1 ] || { echo "ERROR: PMEDM_VB_THREADS exceeds --cpus-per-task" >&2; exit 1; }

cd "$REPO"
echo "threads per unit $THREADS, units side by side $WORKERS"
echo "node $(hostname), task ${SLURM_ARRAY_TASK_ID:-none}, ${SLURM_CPUS_PER_TASK} cores, commit $(git rev-parse --short HEAD), $(date)"
if [ -n "${SLURM_ARRAY_TASK_ID:-}" ]; then
    $PY -u experiments/latent/step6_stage2.py "$@" --unit "$SLURM_ARRAY_TASK_ID" \
        --workers "$WORKERS" --threads "$THREADS"
else
    $PY -u experiments/latent/step6_stage2.py "$@"
fi
echo "done $(date)"
