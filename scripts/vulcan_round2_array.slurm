#!/bin/bash -l
#SBATCH --job-name=eegf_round2_rev
#SBATCH --account=aip-kylemath
#SBATCH --gres=shard:l40s:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=01:45:00
#SBATCH --array=1-6
#SBATCH --output=/scratch/kylemath/EEGFound/logs/r2_%A_%a.out
#SBATCH --error=/scratch/kylemath/EEGFound/logs/r2_%A_%a.err

set -euo pipefail

# CRITICAL ordering rule: load modules BEFORE activating virtualenv
module load StdEnv/2023 python/3.12 cuda/13.2 scipy-stack arrow
source /scratch/kylemath/venv_eegfound/bin/activate

cd /scratch/kylemath/EEGFound

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export EEGF_DATA_ROOT=/scratch/kylemath/EEGFound/data/erp_core
export EEGF_MNE_DATA_ROOT=/scratch/kylemath/EEGFound/data/mne_data
export EEGF_BNCI_ROOT=/scratch/kylemath/EEGFound/data/bnci2014_009
export EEGF_RESULTS_DIR=/scratch/kylemath/EEGFound/results
export HF_HOME=/scratch/kylemath/EEGFound/hf_cache
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONUNBUFFERED=1

echo "=== Starting Round-2 Revision Task $SLURM_ARRAY_TASK_ID on $(hostname) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python3 -u -m benchmark.run_round2_revision --task-id "$SLURM_ARRAY_TASK_ID"
