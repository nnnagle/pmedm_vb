#!/bin/bash
#SBATCH --job-name=latent-s6orc
#SBATCH --account=isaac-utk0533
#SBATCH --partition=campus
#SBATCH --qos=campus
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=/lustre/isaac24/proj/UTK0533/pmedm_vb_runs/latent/logs/slurm-%A_%a.log

# §28 item 1 (PLAN_latent_step6.md): the oracle Sigma's redraws
# (step6_oracle_sigma.py) on --cpus-per-task processes. In a job array, task
# I does replicate I alone (--replicate I); otherwise every replicate of the
# setting in turn. Arguments: step6_stage2.py's (with --phase final --sources
# sbgm --true-c --true-tau), --oracle and --redraws.
#
#   M="--sources sbgm --true-c 2 --true-tau 2"
#   O="--oracle $R/latent/step6/oracle --redraws 400"
#   sbatch --constraint=intel experiments/latent/step6_oracle_sigma.sbatch $A $M --phase final $O

set -eo pipefail
REPO=${PMEDM_VB_REPO:-/lustre/isaac24/proj/UTK0533/pmedm_vb_embed}

module purge
source /sw/isaac/applications/anaconda3/2024.06/rhel8_cascadelake_binary/anaconda3-2024.06/etc/profile.d/conda.sh
conda activate "${PMEDM_VB_ENV:-/lustre/isaac24/proj/UTK0533/envs/pmedm_vb}"
export PYTHONPATH=$REPO/src
set -u
export PMEDM_VB_DATA=${PMEDM_VB_DATA:-/lustre/isaac24/scratch/$USER/pmedm_vb_paper_data}
export PMEDM_VB_OFFLINE=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

PY=$CONDA_PREFIX/bin/python
case "$($PY -c 'import pmedm_vb; print(pmedm_vb.__file__)')" in
    "$REPO"/src/*) ;;
    *) echo "ERROR: pmedm_vb is not imported from $REPO/src" >&2; exit 1 ;;
esac

cd "$REPO"
echo "node $(hostname), task ${SLURM_ARRAY_TASK_ID:-none}, ${SLURM_CPUS_PER_TASK} cores, commit $(git rev-parse --short HEAD), $(date)"
if [ -n "${SLURM_ARRAY_TASK_ID:-}" ]; then
    $PY -u experiments/latent/step6_oracle_sigma.py "$@" --replicate "$SLURM_ARRAY_TASK_ID" \
        --workers "$SLURM_CPUS_PER_TASK"
else
    $PY -u experiments/latent/step6_oracle_sigma.py "$@" --workers "$SLURM_CPUS_PER_TASK"
fi
echo "done $(date)"
