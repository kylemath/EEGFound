#!/bin/bash -l
#SBATCH --job-name=eegfound_mi2026
#SBATCH --account=aip-kylemath
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --array=0-6
#SBATCH --output=/scratch/kylemath/EEGFound/logs/mi_%A_%a.out
#SBATCH --error=/scratch/kylemath/EEGFound/logs/mi_%A_%a.err

set -euo pipefail
module load StdEnv/2023 python/3.12 cuda/13.2 scipy-stack arrow
source /scratch/kylemath/venv_eegfound/bin/activate
cd /scratch/kylemath/EEGFound

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export EEGF_DATA_ROOT=/scratch/kylemath/EEGFound/data/erp_core
export EEGF_RESULTS_DIR=/scratch/kylemath/EEGFound/results
export MI_RESULTS_DIR=/scratch/kylemath/EEGFound/mech_interp/results
export HF_HOME=/scratch/kylemath/EEGFound/hf_cache
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

SCRIPTS=(
  mech_interp/01_weight_spectral_anatomy.py
  mech_interp/02_residual_stream_platonic.py
  mech_interp/03_causal_patching_heads.py
  mech_interp/04_matryoshka_sae_surgery.py
  mech_interp/05_transcoder_attribution_graph.py
  mech_interp/06_cross_model_replication.py
  mech_interp/07_multimodal_ubm_anatomy.py
)
SCRIPT="${SCRIPTS[$SLURM_ARRAY_TASK_ID]}"

echo "=== Starting Mech-Interp Pillar $SLURM_ARRAY_TASK_ID: $SCRIPT on $(hostname) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python3 -u "$SCRIPT"
