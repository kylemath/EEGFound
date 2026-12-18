#!/usr/bin/env bash
set -euo pipefail

ROOT="/Users/fulkanjou/EEGFound"
PY="${ROOT}/venv/bin/python"
DIR="${ROOT}/inverse_projection"

echo "=== Running Inverse-Projection Feasibility Pipeline (Stages 1-5) ==="
"${PY}" -u "${DIR}/01_extract_nodes_and_eeg_domains.py"
"${PY}" -u "${DIR}/02_inverse_projections_3domain.py"
"${PY}" -u "${DIR}/03_causal_verification_and_reinjection.py"
"${PY}" -u "${DIR}/03b_fix_reinjection_leakfree.py"
"${PY}" -u "${DIR}/05_skeptical_audit_and_uncertainty.py"
"${PY}" -u "${DIR}/04_make_figures.py"
echo "=== Complete! Report: ${DIR}/REPORT.md | Figures: ${DIR}/figures/ ==="
