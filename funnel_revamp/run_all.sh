#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${ROOT}/venv/bin/python"
REVAMP="${ROOT}/funnel_revamp"
export PYTORCH_ENABLE_MPS_FALLBACK=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

RECOMPUTE_ALL=0
if [[ "${1:-}" == "--recompute-all" ]]; then
    RECOMPUTE_ALL=1
fi

echo "=== [1/10] Computing real full-N neurophysiology signals (P3, N170, N2pc, MMN N=40 & EEGBCI N=103) ==="
if [[ "${RECOMPUTE_ALL}" -eq 1 || ! -f "${REVAMP}/results/neuro_signals_v1.npz" ]]; then
    "${PY}" "${REVAMP}/01_compute_neuro_signals.py"
else
    echo "  -> Verified neuro_signals_v1.npz present (pass --recompute-all to rerun)"
fi

echo "=== [2/10] Running complete 5-model random/phase controls & standardized INLP base audit ==="
if [[ "${RECOMPUTE_ALL}" -eq 1 || ! -f "${REVAMP}/results/funnel_controls_and_inlp_v2.json" ]]; then
    "${PY}" "${REVAMP}/02_run_missing_controls_and_inlp.py"
else
    echo "  -> Verified funnel_controls_and_inlp_v2.json present (pass --recompute-all to rerun)"
fi

echo "=== [3/10] Running full N=40 5-fold white-box generalization & zero-overlap MMN/N170 suite ==="
if [[ "${RECOMPUTE_ALL}" -eq 1 || ! -f "${REVAMP}/results/n40_5fold_whitebox_v1.json" ]]; then
    "${PY}" "${REVAMP}/07_run_n40_5fold_whitebox_and_zero_overlap.py"
else
    echo "  -> Verified n40_5fold_whitebox_v1.json present (pass --recompute-all to rerun)"
fi

echo "=== [4/10] Running inference-time sub-patch token stride & real-EEG onset-shift seam causality ==="
if [[ "${RECOMPUTE_ALL}" -eq 1 || ! -f "${REVAMP}/results/subpatch_stride_and_shift_v1.json" ]]; then
    "${PY}" "${REVAMP}/08_run_subpatch_stride_and_onset_shift_causality.py"
else
    echo "  -> Verified subpatch_stride_and_shift_v1.json present (pass --recompute-all to rerun)"
fi

echo "=== [5/10] Running symmetric all-5-FM EOG/CSD-cleaned LoRA & two-phase LP-FT adaptation ==="
if [[ "${RECOMPUTE_ALL}" -eq 1 || ! -f "${REVAMP}/results/all5_cleaned_adaptation_v1.json" ]]; then
    "${PY}" "${REVAMP}/09_run_all5_cleaned_lora_lpft.py"
else
    echo "  -> Verified all5_cleaned_adaptation_v1.json present (pass --recompute-all to rerun)"
fi

echo "=== [6/10] Running adversarial hardening controls (off-grid shifts, head vs LoRA, stem CSD, blink gain, filter SEMs) ==="
if [[ "${RECOMPUTE_ALL}" -eq 1 || ! -f "${REVAMP}/results/adversarial_hardening_v1.json" ]]; then
    "${PY}" "${REVAMP}/10_run_adversarial_hardening_controls.py"
else
    echo "  -> Verified adversarial_hardening_v1.json present (pass --recompute-all to rerun)"
fi

echo "=== [7/12] Computing per-subject Figure 7 3-domain decompositions (N=40) ==="
if [[ "${RECOMPUTE_ALL}" -eq 1 || ! -f "${REVAMP}/results/fig7_per_subject_analysis_v1.json" ]]; then
    "${PY}" "${REVAMP}/11_compute_fig7_per_subject.py"
else
    echo "  -> Verified fig7_per_subject_analysis_v1.json present (pass --recompute-all to rerun)"
fi

echo "=== [8/12] Running Primary Author Custom Cohort adapter (zero-simulation placeholder or live battery) ==="
"${PY}" "${REVAMP}/03_custom_dataset_pipeline.py"

echo "=== [9/12] Generating deterministic LaTeX macros (funnel_macros.tex) & modular Tables T1-T5 ==="
"${PY}" "${REVAMP}/04_build_funnel_macros_and_tables.py"

echo "=== [10/12] Rendering Figures F1-F10 & Supplement S1-S5 (PDF 1.7 TrueType + 300 DPI PNG, atomic replace) ==="
"${PY}" "${REVAMP}/05_make_funnel_figures.py"
"${PY}" "${REVAMP}/12_make_fig7_subject_supplement.py"

echo "=== [11/12] Compiling Individual-Participant Figure 7 Supplement PDF atomically ==="
"${PY}" "${REVAMP}/13_build_fig7_subject_supplement_tex.py"

echo "=== [12/12] Generating modular LaTeX figure/caption templates (F1-F10) & compiling storyboard PDF atomically ==="
"${PY}" "${REVAMP}/06_build_figure_and_table_storyboard.py"

cd "${REVAMP}/tex"
pdflatex -interaction=nonstopmode -jobname=_tmp_funnel_sb funnel_figures_storyboard.tex > /tmp/funnel_sb1.log
pdflatex -interaction=nonstopmode -jobname=_tmp_funnel_sb funnel_figures_storyboard.tex > /tmp/funnel_sb2.log
if grep -iE "undefined|multiply defined|! LaTeX Error|Float too large" /tmp/funnel_sb2.log; then
    echo "ERROR: LaTeX undefined macro, error, or float overflow detected!"
    rm -f _tmp_funnel_sb.*
    exit 1
fi
mv -f _tmp_funnel_sb.pdf funnel_figures_storyboard.pdf
rm -f _tmp_funnel_sb.aux _tmp_funnel_sb.log _tmp_funnel_sb.out
echo "ZERO LaTeX ERRORS, ZERO UNDEFINED MACROS, ZERO FLOAT OVERFLOWS (ATOMIC PDF MOVE COMPLETE)!"
ls -lh "${REVAMP}/tex/funnel_figures_storyboard.pdf"
