#!/bin/bash
# FT-Transformer on the cradle cluster. Submit from ~/rgv (experiments.py does this):
#   sbatch -J ftt_x slurm/ftt.sbatch --name "FT-Transformer no location (seed 477)" --no-location --seed 477
# Everything after the script name is passed to src/train_ftt.py unchanged.
# Results go to results/ftt/<run>/ (DONE marks a finished run); `experiments.py sync`
# copies them to the Mac, where they are scored into results/scores.csv.
# Needs data/features.parquet and data/crashes_clean.csv in ~/rgv.
#SBATCH -p kimq,gpul40q
#SBATCH --gres=gpu:1
#SBATCH -c 6
#SBATCH --mem=32G
#SBATCH -t 06:00:00
#SBATCH --open-mode=append
#SBATCH -o logs/%x_%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source .venv/bin/activate
echo "== job $SLURM_JOB_ID ($SLURM_JOB_NAME) on $(hostname), partition $SLURM_JOB_PARTITION, $(date)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
python -u src/train_ftt.py --device cuda --results-dir results/ftt "$@"
