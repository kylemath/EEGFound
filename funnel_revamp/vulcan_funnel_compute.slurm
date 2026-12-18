#!/bin/bash -l
#SBATCH --job-name=eegf_funnel_v2
#SBATCH --account=aip-kylemath
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:20:00
#SBATCH --array=1-2
#SBATCH --output=/scratch/kylemath/EEGFound/logs/funnel_v2_%A_%a.out
#SBATCH --error=/scratch/kylemath/EEGFound/logs/funnel_v2_%A_%a.err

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

echo "=== Starting Funnel Revamp V2 Task $SLURM_ARRAY_TASK_ID on $(hostname) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

if [ "$SLURM_ARRAY_TASK_ID" -eq 1 ]; then
    python3 -u funnel_revamp/01_compute_neuro_signals.py
elif [ "$SLURM_ARRAY_TASK_ID" -eq 2 ]; then
    python3 -u funnel_revamp/02_run_missing_controls_and_inlp.py
fi
