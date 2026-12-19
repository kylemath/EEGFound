#!/bin/bash -l
#SBATCH --job-name=eegfound_phase5
#SBATCH --account=aip-kylemath
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --array=0-1
#SBATCH --output=/scratch/kylemath/EEGFound/logs/phase5_%A_%a.out
#SBATCH --error=/scratch/kylemath/EEGFound/logs/phase5_%A_%a.err

set -euo pipefail

# CRITICAL ordering rule: load modules BEFORE activating virtualenv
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

echo "=== Phase 5 Task ${SLURM_ARRAY_TASK_ID} on $(hostname) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

case "${SLURM_ARRAY_TASK_ID}" in
  0)
    # Clear stale Controls 1, 3, and 4 so they genuinely re-run with guard_recordings & LUNA T_max=40 + patience=8
    python3 - <<'PY'
import json
from pathlib import Path
p = Path("funnel_revamp/results/adversarial_hardening_v1.json")
if p.exists():
    d = json.loads(p.read_text())
    for k in [
        "control1_offgrid_substride_shifts",
        "control3_luna_stem_unfrozen_csd_n20",
        "control4_blink_gain_decomposition_and_stat_crosschecks",
    ]:
        d.pop(k, None)
    p.write_text(json.dumps(d, indent=2))
    print("Cleared stale keys for Controls 1, 3, 4; kept cached keys:", list(d.keys()))
PY
    python3 -u funnel_revamp/10_run_adversarial_hardening_controls.py
    ;;
  1)
    # Strict pre-next-tone MMN [0, 0.50 s] (UB, LUNA) + extended C grid (1e-7..10.0) + LaBraM 60 Hz notch fix
    python3 -u funnel_revamp/14_run_mmn_truncated_and_cgrid.py
    ;;
  *)
    echo "Unknown SLURM_ARRAY_TASK_ID=${SLURM_ARRAY_TASK_ID}" >&2
    exit 1
    ;;
esac
