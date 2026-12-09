#!/bin/bash
#SBATCH --job-name=s6-bench-gpu
#SBATCH --account=isaac-utk0533
#SBATCH --partition=campus-gpu
#SBATCH --qos=campus-gpu
#SBATCH --gpus=v100s:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=/lustre/isaac24/proj/UTK0533/pmedm_vb_runs/latent/logs/slurm-bench-gpu-%j.log

# The dense-kernel benchmark of experiments/profile/step6_profile.py (bench
# mode) on a GPU, at a CPU profile's sizes, float64: numpy on this node's 4
# threads, then torch on the GPU.
#
#   sbatch experiments/profile/step6_bench_gpu.sbatch --profile-out $P/gpu --bench $P/t1/sizes.json
#
# campus-gpu with a V100 pinned by type, as main's HMC jobs (the partition
# also has T4s, much slower in float64), on this project's account
# isaac-utk0533 (which also has ai-tenn; isaac-utk0496 does not), and main's
# environment (a CUDA build of torch; bench mode imports no project code).
# ai-tenn needs --partition, --qos and --gpus given on the sbatch line.

set -eo pipefail
REPO=${PMEDM_VB_REPO:-/lustre/isaac24/proj/UTK0533/pmedm_vb_embed}

module purge
source /sw/isaac/applications/anaconda3/2024.06/rhel8_cascadelake_binary/anaconda3-2024.06/etc/profile.d/conda.sh
conda activate "${PMEDM_VB_GPU_ENV:-/lustre/isaac24/proj/UTK0496/envs/pmedm_vb}"
set -u
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK}

PY=$CONDA_PREFIX/bin/python
cd "$REPO"
echo "node $(hostname), commit $(git rev-parse --short HEAD), $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
$PY -c "import torch, sys; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'available', torch.cuda.is_available()); sys.exit(0 if torch.cuda.is_available() else 1)"
$PY -u experiments/profile/step6_profile.py "$@"
echo "done $(date)"
