#!/bin/bash
#SBATCH --job-name=latent-s6s0
#SBATCH --account=isaac-utk0533
#SBATCH --partition=campus
#SBATCH --qos=campus
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --constraint=intel
#SBATCH --output=/lustre/isaac24/proj/UTK0533/pmedm_vb_runs/latent/slurm-%A_%a.log

# Section 29's stage S0 (PLAN_latent_step6.md): DGP-A with the Gaussian
# survey, components C4-C10, one (setting, replicate) per array task
# (step6_components.py --stage s0 --task $SLURM_ARRAY_TASK_ID). Tasks are
# settings x replicates in the order given, replicate fastest. Without
# --array it runs the arguments as given (the report).
#
#   R=/lustre/isaac24/proj/UTK0533/pmedm_vb_runs
#   A="--config experiments/embed/stage1_v2.json --run $R/embed/stage1_v2/d16_g0.5_r0.01
#      --step1 $R/latent/step1_sigma --step3b $R/latent/step3b --inputs $R/latent/step6/inputs
#      --puma 4701502 --all-problem $R/latent/step6/sigma_check/4701502/problem_all
#      --out $R/latent/step6/stage2"
#   S="--stage s0 --settings 2:2 0.25:2 --replicates 10 --draws 200 --results $R/latent/step6/components"
#   J=$(sbatch --parsable --array=0-19 experiments/latent/step6_components.sbatch $A $S)
#   sbatch --dependency=afterany:$J --cpus-per-task=1 --mem=16G --time=01:00:00 \
#         experiments/latent/step6_components.sbatch $A $S --report $HOME/s6_s0.txt
#
#   # C7's 2x2 split (counts x noise at the truth U and shares): the same with
#   S="--stage s0x --settings 2:2 0.25:2 --replicates 10 --results $R/latent/step6/components"
#   and the report to $HOME/s6_s0x.txt
#
# A failed task is rerun by its index alone (--array=I); it overwrites its
# directory. The report counts the replicates with a done.json.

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

THREADS=${SLURM_CPUS_PER_TASK:-1}
cd "$REPO"
echo "node $(hostname), task ${SLURM_ARRAY_TASK_ID:-none}, $THREADS cores, commit $(git rev-parse --short HEAD), $(date)"
if [ -n "${SLURM_ARRAY_TASK_ID:-}" ]; then
    $PY -u experiments/latent/step6_components.py "$@" --task "$SLURM_ARRAY_TASK_ID" \
        --threads "$THREADS"
else
    $PY -u experiments/latent/step6_components.py "$@"
fi
echo "done $(date)"
