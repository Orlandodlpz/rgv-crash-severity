#!/bin/bash
# Records-only TabPFN on the cradle cluster. Submit from ~/rgv (experiments.py does this):
#   sbatch -J tabpfn_records slurm/tabpfn.sbatch --name "TabPFN records-only"
# Everything after the script name is passed to src/train_tabpfn.py unchanged.
# Needs data/features.parquet in ~/rgv and the weights downloaded on the login node
# first (python src/train_tabpfn.py --download-only). A finished run (DONE) exits at once.
#SBATCH -p kimq,gpul40q
#SBATCH --gres=gpu:1
#SBATCH -c 6
#SBATCH --mem=64G
#SBATCH -t 02:00:00
#SBATCH --open-mode=append
#SBATCH -o logs/%x_%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source .venv/bin/activate
echo "== job $SLURM_JOB_ID ($SLURM_JOB_NAME) on $(hostname), partition $SLURM_JOB_PARTITION, $(date)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
export HF_HUB_OFFLINE=1
# TabPFN goes online only when its model file is missing (download plus license check).
# The weights are cached on the login node first, so a job never needs the network;
# this makes a job fail at once instead of waiting on a browser login if they are not.
export TABPFN_NO_BROWSER=1
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
python -u src/train_tabpfn.py "$@"
