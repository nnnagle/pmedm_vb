#!/bin/bash
#SBATCH --job-name=latent-s5b3
#SBATCH --account=isaac-utk0533
#SBATCH --partition=campus
#SBATCH --qos=campus
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=/lustre/isaac24/proj/UTK0533/pmedm_vb_runs/latent/logs/slurm-%j.log

# Step 5b, phase 3: the regional run of the joint MCMC of U and C given the
# totals (PLAN_latent_step5b.md version 3, section 4 item 3 and section 8's
# settings for phase 3, which are the script's defaults: HMC arm, 4 cold
# chains with 1,500 adapting + 1,000 kept sweeps, 50 totals draws per unit,
# re-burn 150, 4 stored states 20 sweeps apart) on simulation S at step 4c's
# chosen pairs, replicate 0 of every region (--replicates 1); arguments go to
# experiments/latent/step5b_regional.py. One job per region (13 jobs; they can
# run at the same time, one node each):
#
#   R=/lustre/isaac24/proj/UTK0533/pmedm_vb_runs
#   export PMEDM_VB_ENV=/lustre/isaac24/proj/UTK0533/envs/pmedm_vb_numba
#   for r in $(python3 -c 'import json; print(" ".join(x["id"] for x in
#           json.load(open("experiments/latent/regions_tn.json"))["regions"]))'); do
#       sbatch --job-name=s5b3-$r experiments/latent/step5b_regional.sbatch \
#           --config experiments/embed/stage1_v2.json \
#           --regions experiments/latent/regions_tn.json \
#           --run $R/embed/stage1_v2/d16_g0.5_r0.01 --step1 $R/latent/step1_sigma \
#           --step3 $R/latent/step3 --step3b $R/latent/step3b --step4 $R/latent/step4 \
#           --step4c $R/latent/step4c --out $R/latent/step5b --threads 16 \
#           --replicates 1 --region $r
#   done
#
# and, once they are done (any time, for a partial summary), beside the C3
# runs on the same units (cut MAP; fixed covariance, with and without the
# household-size indicators):
#
#   for other in step5 step5_fixedcov step5_fixedcov_aug; do
#       python experiments/latent/collect_step5.py --root $R/latent/step5b \
#           --compare-c3 $R/latent/$other --step4e $R/latent/step4e \
#           --step4d $R/latent/step4d --step4c $R/latent/step4c
#       cp $R/latent/step5b/summary.txt $R/latent/step5b/summary_vs_$other.txt
#   done
#   python experiments/latent/diagnose_step5.py --root $R/latent/step5b --replicates 0
#
# (collect_step5.py rewrites summary.txt on every call, hence the copies; it
# expects 10 replicates per region, so its decision line reads "incomplete
# (13 of 130 units)" for this run, as for the step 5 follow-up runs.)
#
# Resources, projected from the pilot (HMC arm, 16 threads: 0.63 s and 1.09 s
# per joint sweep of 4 chains in knoxville_core (4 zones) and nashville_core
# (6 zones)) with the pilot's cost model (thread-seconds per zone-chain sweep
# constant): cold phase 2,500 sweeps (about 26 and 45 minutes), draw chains
# 50 x 230 sweeps in two batches of 25 (about 30 and 52 minutes), plus the
# unit's set-up (the MAP of U, the fixed-covariance fit, the realized MAP,
# stage 2, the scores; not measured for this driver) and the recording:
# nashville_core, the largest region, about 1.6 hours plus set-up;
# knoxville_core about 0.95 hours plus set-up. Memory: the draw chains'
# kernel tables as step 5's (about 11.2 GB for a --draw-batch of 25 in
# nashville_core). A unit with its done.json is skipped, so a timed-out job
# can be resubmitted unchanged. Progress is logged every --log-every (100)
# sweeps.
#
# PMEDM_VB_ENV MUST point to the numba environment (pmedm_vb_numba: numba,
# arviz, torch); the default environment below has no numba, and the job
# stops if numba cannot be imported. sbatch passes the submitting shell's
# environment to the job, so the export above is enough.
#
# One process; the samplers' numba threads (--threads, default 16) should
# equal --cpus-per-task. NUMBA_NUM_THREADS (the most numba may use) and the
# BLAS threads of the unit's set-up are set from --threads below. CPU only.
# The first run compiles the kernels (a minute or two) and caches them next
# to the source (src/pmedm_vb/latent/__pycache__). The output directory for
# the log (pmedm_vb_runs/latent) must exist before submitting. Offline: the
# Census API is never called (PMEDM_VB_OFFLINE=1).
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
# A per-job cache directory: arviz writes a once-a-day warning stamp under the user's
# cache through a temporary file of fixed name, and jobs starting together raced on it
# (FileNotFoundError on import); platformdirs follows XDG_CACHE_HOME.
export XDG_CACHE_HOME=${TMPDIR:-/tmp}/pmedm_vb_cache_${SLURM_JOB_ID:-$$}
mkdir -p "$XDG_CACHE_HOME"
THREADS=${SLURM_CPUS_PER_TASK:-16}
for ((i = 1; i <= $#; i++)); do
    if [ "${!i}" = "--threads" ]; then j=$((i + 1)); THREADS=${!j}; fi
done
export NUMBA_NUM_THREADS=$THREADS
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
echo "environment: $CONDA_PREFIX (PMEDM_VB_ENV=${PMEDM_VB_ENV:-unset})"
if ! $PY -c 'import numba, arviz; print("numba", numba.__version__, "arviz", arviz.__version__)'; then
    echo "ERROR: importing numba or arviz failed in $CONDA_PREFIX (the error is above)." >&2
    echo "       If this is not the numba environment, export PMEDM_VB_ENV before sbatch." >&2
    exit 1
fi

cd "$REPO"
echo "node $(hostname), ${SLURM_CPUS_PER_TASK} cores, $THREADS numba threads, numba $($PY -c 'import numba; print(numba.__version__, numba.config.THREADING_LAYER)'), commit $(git rev-parse --short HEAD), $(date)"
lscpu | grep -E "^Model name|^CPU\(s\)" || true
# pass the thread count through explicitly (the script's default is 16)
case " $* " in
    *" --threads "*) $PY -u experiments/latent/step5b_regional.py "$@" ;;
    *) $PY -u experiments/latent/step5b_regional.py "$@" --threads "$THREADS" ;;
esac
echo "done $(date)"
