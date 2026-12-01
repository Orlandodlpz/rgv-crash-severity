#!/bin/bash
# Fine-tuning job on the cradle cluster. Submit from ~/rgv (the repo copy there):
#   sbatch -J r50_lr1e-4 slurm/finetune.sbatch --encoder resnet50 --lr 1e-4 --seed 0
# Everything after the script name is passed to src/finetune.py unchanged.
# Runs on whichever of kimq or gpul40q has a free GPU first. A requeued job
# resumes from the run's last.pt; a finished run (DONE) exits at once.
#SBATCH -p kimq,gpul40q
#SBATCH --gres=gpu:1
#SBATCH -c 6
#SBATCH --mem=64G
#SBATCH -t 04:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH -o logs/%x_%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source .venv/bin/activate
echo "== job $SLURM_JOB_ID ($SLURM_JOB_NAME) on $(hostname), partition $SLURM_JOB_PARTITION, $(date)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
# Model weights are downloaded on the login node beforehand; compute nodes may have no internet.
export HF_HUB_OFFLINE=1
# Use only the CPU cores Slurm gave the job (torch would otherwise start one thread per core on the node).
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
python -u src/finetune.py "$@"
