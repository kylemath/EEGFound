#!/bin/bash -l
#SBATCH --job-name=eegfound_mindeeg
#SBATCH --account=aip-kylemath
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --array=0-3
#SBATCH --output=/scratch/kylemath/EEGFound/logs/mindeeg_%A_%a.out
#SBATCH --error=/scratch/kylemath/EEGFound/logs/mindeeg_%A_%a.err

set -euo pipefail

# CRITICAL ordering rule: load modules BEFORE activating virtualenv
module load StdEnv/2023 python/3.12 cuda/13.2 scipy-stack arrow
source /scratch/kylemath/venv_eegfound/bin/activate

cd /scratch/kylemath/EEGFound

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export EEGF_DATA_ROOT=/scratch/kylemath/EEGFound/data/erp_core
export EEGF_MNE_DATA_ROOT=/scratch/kylemath/EEGFound/data/mne_data
export EEGF_BNCI_ROOT=/scratch/kylemath/EEGFound/data/bnci2014_009
export EEGF_RESULTS_DIR=/scratch/kylemath/EEGFound/results
export HF_HOME=/scratch/kylemath/EEGFound/hf_cache
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONPATH="/scratch/kylemath/EEGFound:${PYTHONPATH:-}"

echo "=== MIND-EEG-Large Task ${SLURM_ARRAY_TASK_ID} on $(hostname) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

STAGES=("stage1" "stage2" "stage3" "stage4")
STAGE="${STAGES[$SLURM_ARRAY_TASK_ID]}"

python3 -u funnel_revamp/28_run_mind_eeg_full_suite.py --stage "${STAGE}"
