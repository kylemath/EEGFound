#!/bin/bash -l
#SBATCH --job-name=eegfound_kappenman
#SBATCH --account=aip-kylemath
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --array=0-6
#SBATCH --output=/scratch/kylemath/EEGFound/logs/kappenman_%A_%a.out
#SBATCH --error=/scratch/kylemath/EEGFound/logs/kappenman_%A_%a.err

set -euo pipefail

module load StdEnv/2023 python/3.12 cuda/13.2 scipy-stack arrow
source /scratch/kylemath/venv_eegfound/bin/activate

cd /scratch/kylemath/EEGFound

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export EEGF_DATA_ROOT=/scratch/kylemath/EEGFound/data/erp_core
export EEGF_RESULTS_DIR=/scratch/kylemath/EEGFound/results
export HF_HOME=/scratch/kylemath/EEGFound/hf_cache
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONPATH="/scratch/kylemath/EEGFound:${PYTHONPATH:-}"

TASKS=("P3" "N170" "N2pc" "ERN" "LRP" "MMN" "N400")
TASK="${TASKS[$SLURM_ARRAY_TASK_ID]}"

echo "=== Kappenman-2021 Gold Audit: ${TASK} on $(hostname) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

python3 -u funnel_revamp/29_run_kappenman_erpcore_gold_audit.py \
  --tasks "${TASK}" \
  --out "funnel_revamp/results/kappenman_gold_${TASK}_v1.json"
