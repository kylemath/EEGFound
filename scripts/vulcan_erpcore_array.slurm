#!/bin/bash -l
#SBATCH --job-name=eegfound_erpcore40
#SBATCH --account=aip-kylemath
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --array=0-6
#SBATCH --output=/scratch/kylemath/EEGFound/logs/slurm_%A_%a.out
#SBATCH --error=/scratch/kylemath/EEGFound/logs/slurm_%A_%a.err

set -euo pipefail

# CRITICAL ordering rule: load modules BEFORE activating virtualenv
module load StdEnv/2023 python/3.12 cuda/13.2 scipy-stack arrow
source /scratch/kylemath/venv_eegfound/bin/activate

cd /scratch/kylemath/EEGFound

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export EEGF_DATA_ROOT=/scratch/kylemath/EEGFound/data/erp_core
export EEGF_RESULTS_DIR=/scratch/kylemath/EEGFound/results
export HF_HOME=/scratch/kylemath/EEGFound/hf_cache
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

TASKS=(P3 N2pc N170 ERN LRP MMN N400)
TASK="${TASKS[$SLURM_ARRAY_TASK_ID]}"

echo "=== Starting SLURM Task $SLURM_ARRAY_TASK_ID: $TASK on $(hostname) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python3 -u -m benchmark.run_vulcan_erpcore_task --task "$TASK" --recompute-probes
