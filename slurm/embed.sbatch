#!/bin/bash
# Frozen-embedding job on the cradle cluster (reads the packed array, no TIFFs needed).
# Submit from ~/rgv:
#   sbatch -J embed_dinov3 slurm/embed.sbatch --encoder dinov3_sat --packed
# Everything after the script name is passed to src/embed.py unchanged.
#SBATCH -p kimq,gpul40q
#SBATCH --gres=gpu:1
#SBATCH -c 6
#SBATCH --mem=64G
#SBATCH -t 02:00:00
#SBATCH -o logs/%x_%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source .venv/bin/activate
echo "== job $SLURM_JOB_ID ($SLURM_JOB_NAME) on $(hostname), partition $SLURM_JOB_PARTITION, $(date)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
export HF_HUB_OFFLINE=1
# Use only the CPU cores Slurm gave the job (torch would otherwise start one thread per core on the node).
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
python -u src/embed.py "$@"
