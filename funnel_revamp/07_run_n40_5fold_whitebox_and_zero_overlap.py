"""Full N = 40 (5-Fold Out-of-Fold) White-Box Generalization & Zero-Overlap Benchmark Suite.

Breaks the N = 8 holdout bottleneck across all mechanistic & zero-overlap analyses using
100% real empirical BIDS EEG recordings from data/erp_core/ (ZERO simulated or synthetic data).

Executes four strictly leak-free cross-participant analyses:
  1. Full N = 40 5-Fold Cross-Participant Benchmark on Local MMN (N = 40, 39,227 trials) &
     N170 (N = 40, 6,400 trials) for all 0%-overlap pipelines:
       - Classical / Scratch: Raw Univariate ERP, Canonical MVPA (0.1-30 Hz),
         Matched Linear+PSD (0.1-75 Hz), Recentered xDAWN Riemannian, EEGNet Matched (0.1-75 Hz)
       - Zero-Overlap Foundation Models: REVE-Large, LUNA-Huge, CBraMod, LaBraM
       - Plus Universal-Brain clean N = 8 holdout reference (since UB pretrained on 32/40 of MMN & N170)
       - Includes spherical-spline railed-channel guard (> 500 uV SD after mastoid reference) and
         paired t / Wilcoxon / TOST / JZS BF01 tests comparing the top classical baseline vs. each
         zero-overlap FM across all N = 40 participants.
  2. Full N = 40 5-Fold Out-of-Fold Standardized Ocular Erasure (Oblique Mahalanobis LEACE r = 2 vs.
     Standardized INLP r = 2, 8, 16, 32) on P3 (VEOG) across Universal-Brain (768-D),
     REVE-Large (1216-D), and CBraMod (200-D).
  3. Full N = 40 Swap-Controlled Causal Activation Patching Inside Universal-Brain (Blocks 1..12,
     20 counterfactual pairs/subject = 800 balanced pairs total for P300 & VEOG, using out-of-fold
     probes fit strictly on each fold's 32 training participants).
  4. Full N = 40 5-Fold Out-of-Fold 3-Domain Inverse-ICA, Matryoshka SAE Disentanglement (D = 2048,
     zero-peek training-fold latent selection), Dynamic Blink Gating, Fast-vs-Slow RT Gradient CoM,
     Filter-vs.-Pattern Spectral Law, Classical Invertibility Frontier, and Leak-Free Out-of-Fold
     Rank-1 Haufe Surgical Subtraction (vs. 15-Seed Spectrum-Matched Null).

Outputs (strict file isolation):
  - funnel_revamp/results/n40_5fold_whitebox_v1.json
  - funnel_revamp/results/n40_5fold_whitebox_arrays_v1.npz
"""

from __future__ import annotations

import gc
import json
import math
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

import mne
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from pyriemann.estimation import Covariances
from pyriemann.utils.mean import mean_riemann
from scipy import signal, stats
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmark.baselines import (
    _torch_exact_l2_logreg_fit,
    evaluate_eegnet,
    evaluate_feature_matrix,
    evaluate_xdawn_riemannian,
    extract_bandpower_features,
    extract_erpcore_human_epochs,
)
from benchmark.eeg_data import (
    ERP_CORE_CANONICAL,
    NEURALBENCH_TEST_SUBJECTS,
    SubjectRecording,
    load_erpcore_task,
)
from benchmark.foundation_models import (
    FM_SPECS,
    _build_fm_model,
    _preprocess_recording_for_spec,
    _resolve_reve_positions,
    extract_fm_features,
    get_device,
)
from benchmark.run_psychophysiology_expansion import (
    _extract_p3_trial_behavior_and_confounds,
    paired_full_stats,
)
from benchmark.run_vulcan_erpcore_task import _eval_heldout_n8
from mech_interp._mi_utils import (
    _fit_ridge_weight_vec,
    apply_leace_operator,
    extract_eog_ptp_from_bids,
    extract_features_tensor,
    fit_true_mahalanobis_leace_projector,
    gpu_ridge_cv_r2,
    gpu_ridge_fit_predict,
    within_subject_demean,
)

mne.set_log_level("ERROR")

OUT_DIR = ROOT / "funnel_revamp" / "results"
OUT_JSON = OUT_DIR / "n40_5fold_whitebox_v1.json"
OUT_NPZ = OUT_DIR / "n40_5fold_whitebox_arrays_v1.npz"

TFR_CHANNELS = ["Pz", "Cz", "CPz", "Fz", "Fp1", "Fp2", "C3", "C4", "O1", "Oz", "PO8"]
BANDS = [
    ("delta", 0.5, 4.0),
    ("theta", 4.0, 8.0),
    ("alpha", 8.0, 13.0),
    ("beta", 13.0, 30.0),
    ("gamma", 30.0, 75.0),
]


def free_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if hasattr(torch, "mps") and torch.backends.mps.is_available():
        torch.mps.empty_cache()


def _sem(arr: np.ndarray | list[float], axis: int = 0) -> np.ndarray | float:
    a = np.asarray(arr, dtype=np.float64)
    n = a.shape[axis]
    res = np.std(a, axis=axis, ddof=1) / math.sqrt(max(n, 1))
    return float(res) if res.ndim == 0 else res


def _save_checkpoint(obj: dict[str, Any]) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tmp_p = OUT_JSON.with_suffix(".json.tmp")
    tmp_p.write_text(json.dumps(obj, indent=2) + "\n")
    tmp_p.replace(OUT_JSON)


# ---------------------------------------------------------------------------
# Railed-Channel Guard (> 500 uV SD spherical-spline interpolation, matching 01_compute_neuro_signals.py)
# ---------------------------------------------------------------------------

def interpolate_railed_channels_rec(
    rec: SubjectRecording,
    threshold_uv: float = 500.0,
) -> tuple[SubjectRecording, list[str]]:
    """Detect and 3D spherical-spline interpolate railed/disconnected scalp channels (> 500 uV SD).

    Evaluates 0.1 Hz high-passed scalp SD relative to mastoid reference (P9/P10) when >6 unreferenced
    channels exceed threshold due to BioSemi CMS post-session common-mode offset (e.g., N170 sub-035),
    while matching exact unreferenced detection on P3 (sub-009 PO8, sub-030 Fp1, sub-035 PO3, sub-039 Oz)
    and N170 (sub-029 Oz = 20.9 mV -> prevents CAR contamination across all 30 N170 channels!).
    """
    raw = rec.raw_eeg
    raw_hp = raw.copy().filter(0.1, None, verbose=False)
    stds_uv = np.std(raw_hp.get_data(), axis=1) * 1e6
    bads = [ch for ch, sd in zip(raw.ch_names, stds_uv) if sd > threshold_uv and ch not in ("P9", "P10")]

    if len(bads) > 6 and "P9" in raw.ch_names and "P10" in raw.ch_names:
        # Common-mode CMS post-block drift shared across all electrodes; check mastoid-referenced SD
        raw_m = raw.copy().set_eeg_reference(["P9", "P10"], projection=False, verbose=False).filter(0.1, None, verbose=False)
        stds_m = np.std(raw_m.get_data(), axis=1) * 1e6
        bads_m = [ch for ch, sd in zip(raw.ch_names, stds_m) if sd > threshold_uv and ch not in ("P9", "P10")]
        bads = bads_m if len(bads_m) <= 6 else []

    if not bads:
        return rec, []

    raw_fixed = raw.copy()
    raw_fixed.info["bads"] = list(bads)
    raw_fixed.interpolate_bads(reset_bads=True, verbose=False)
    rec_out = SubjectRecording(
        subject_id=rec.subject_id,
        subject_num=rec.subject_num,
        raw_eeg=raw_fixed,
        event_times_s=rec.event_times_s.copy(),
        labels=rec.labels.copy(),
        ch_names=list(rec.ch_names),
        mni_pos=rec.mni_pos.copy(),
        blink_flags=rec.blink_flags.copy() if rec.blink_flags is not None else None,
        meta=dict(rec.meta),
    )
    return rec_out, bads


def guard_recordings(recs: list[SubjectRecording], threshold_uv: float = 500.0) -> tuple[list[SubjectRecording], dict[str, list[str]]]:
    out_recs: list[SubjectRecording] = []
    bads_log: dict[str, list[str]] = {}
    for r in recs:
        rf, bads = interpolate_railed_channels_rec(r, threshold_uv=threshold_uv)
        out_recs.append(rf)
        if bads:
            bads_log[r.subject_id] = bads
    return out_recs, bads_log


# ---------------------------------------------------------------------------
# Unsupervised Per-Participant Riemannian Recentering (matching run_round2_revision.py)
# ---------------------------------------------------------------------------

def _inv_sqrt_spd(M: np.ndarray) -> np.ndarray:
    M_sym = 0.5 * (M + M.T)
    w, V = np.linalg.eigh(M_sym)
    floor = max(1e-10 * float(np.max(w)), 1e-12)
    w_clamped = np.maximum(w, floor)
    return (V * (w_clamped ** -0.5)) @ V.T


def recenter_epochs_per_subject(epochs: np.ndarray, subject_ids: np.ndarray) -> np.ndarray:
    X_out = np.empty_like(epochs, dtype=np.float64)
    for sb in np.unique(subject_ids):
        m = subject_ids == sb
        Xs = epochs[m].astype(np.float64)
        Xs_c = Xs - Xs.mean(axis=-1, keepdims=True)
        covs = Covariances(estimator="oas").transform(Xs_c)
        if len(covs) <= 600:
            try:
                R_bar = mean_riemann(covs, maxiter=50)
            except Exception:
                R_bar = covs.mean(axis=0)
        else:
            try:
                R_bar = mean_riemann(covs[:: max(1, len(covs) // 250)], maxiter=40)
            except Exception:
                R_bar = covs.mean(axis=0)
        W = _inv_sqrt_spd(R_bar)
        X_out[m] = np.einsum("ij,njt->nit", W, Xs)
    return X_out.astype(np.float32)


# ---------------------------------------------------------------------------
# PART 1: Full N = 40 5-Fold Cross-Participant Benchmark on MMN & N170 (Zero-Overlap Pipelines)
# ---------------------------------------------------------------------------

def _eval_logreg_mps(
    X: np.ndarray,
    y: np.ndarray,
    subject_ids: np.ndarray,
    mode: str = "cross_subject",
    n_splits: int = 5,
    cs: tuple[float, ...] = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0),
) -> dict[str, Any]:
    """Memory-lean, GPU/MPS-accelerated exact L2-regularized Logistic Regression with inner GroupKFold(3) C tuning.

    Identical objective and inner-CV grid to `evaluate_feature_matrix(..., classifier='logreg')`,
    but operates in float32 on MPS without duplicating 7-GB float64 numpy copies on 39,227x46,080 matrices.
    """
    device = get_device()

    def _fit_pred_split(tr_idx: np.ndarray, te_idx: np.ndarray) -> np.ndarray:
        mu = X[tr_idx].mean(axis=0, dtype=np.float64).astype(np.float32)
        sd = X[tr_idx].std(axis=0, dtype=np.float64).astype(np.float32)
        sd = np.where(sd < 1e-8, 1.0, sd)

        # Inner 3-fold GroupKFold on training subjects to select C
        tr_subs = subject_ids[tr_idx]
        y_tr = y[tr_idx]
        gkf_in = GroupKFold(n_splits=min(3, len(np.unique(tr_subs))))
        in_splits = list(gkf_in.split(np.zeros(len(y_tr)), y_tr, groups=tr_subs))

        Xtr_t = torch.from_numpy(np.nan_to_num((X[tr_idx] - mu) / sd, nan=0.0, posinf=0.0, neginf=0.0)).to(device)
        ytr_t = torch.from_numpy(y_tr.astype(np.float32)).to(device)

        def _make_sw(yv: np.ndarray) -> torch.Tensor:
            cnt = np.bincount(yv, minlength=2).astype(np.float64)
            w_cls = len(yv) / (2.0 * np.maximum(cnt, 1.0))
            return torch.from_numpy(w_cls[yv].astype(np.float32)).to(device)

        best_c = cs[0]
        best_auc = -1.0
        warm_states: list[tuple[torch.Tensor | None, torch.Tensor | None]] = [(None, None) for _ in in_splits]
        for c in sorted(cs):
            val_scores = np.zeros(len(y_tr), dtype=np.float64)
            for si, (itr, iva) in enumerate(in_splits):
                itr_t = torch.from_numpy(itr).long().to(device)
                iva_t = torch.from_numpy(iva).long().to(device)
                w_prev, b_prev = warm_states[si]
                w_s, b_s = _torch_exact_l2_logreg_fit(
                    Xtr_t.index_select(0, itr_t),
                    ytr_t.index_select(0, itr_t),
                    _make_sw(y_tr[itr]),
                    c=c,
                    w_init=w_prev,
                    b_init=b_prev,
                    max_iter=80,
                )
                warm_states[si] = (w_s, b_s)
                with torch.no_grad():
                    val_scores[iva] = (Xtr_t.index_select(0, iva_t).matmul(w_s) + b_s).cpu().numpy()
                del itr_t, iva_t
            auc = float(roc_auc_score(y_tr, val_scores))
            if auc > best_auc:
                best_auc = auc
                best_c = c
        del warm_states

        w_fin, b_fin = _torch_exact_l2_logreg_fit(Xtr_t, ytr_t, _make_sw(y_tr), c=best_c, max_iter=120)
        del Xtr_t, ytr_t
        free_memory()

        Xte_t = torch.from_numpy(np.nan_to_num((X[te_idx] - mu) / sd, nan=0.0, posinf=0.0, neginf=0.0)).to(device)
        with torch.no_grad():
            sc = (Xte_t.matmul(w_fin) + b_fin).cpu().numpy().astype(np.float64)
        del Xte_t, w_fin, b_fin
        free_memory()
        return sc

    if mode == "heldout_n8":
        test_names = {f"sub-{n:03d}" for n in NEURALBENCH_TEST_SUBJECTS}
        te_mask = np.isin(subject_ids, list(test_names))
        tr_idx = np.where(~te_mask)[0]
        te_idx = np.where(te_mask)[0]
        sc = _fit_pred_split(tr_idx, te_idx)
        y_te = y[te_idx]
        s_te = subject_ids[te_idx]
        per_sub = {
            str(sb): float(roc_auc_score(y_te[s_te == sb], sc[s_te == sb]))
            for sb in sorted(np.unique(s_te))
        }
        return {
            "n_test_subjects": len(per_sub),
            "auroc_mean": float(np.mean(list(per_sub.values()))),
            "auroc_std": float(np.std(list(per_sub.values()), ddof=1)),
            "per_subject_auroc": per_sub,
        }

    gkf = GroupKFold(n_splits=n_splits)
    all_scores = np.zeros(len(y), dtype=np.float64)
    for tr_idx, te_idx in gkf.split(np.zeros(len(y)), y, groups=subject_ids):
        all_scores[te_idx] = _fit_pred_split(tr_idx, te_idx)

    preds = (all_scores >= 0.0).astype(int)
    per_sub_auc: dict[str, float] = {}
    baccs: list[float] = []
    for sb in sorted(np.unique(subject_ids)):
        m = subject_ids == sb
        if len(np.unique(y[m])) == 2:
            per_sub_auc[str(sb)] = float(roc_auc_score(y[m], all_scores[m]))
            tp_r = float((preds[m & (y == 1)] == 1).mean())
            tn_r = float((preds[m & (y == 0)] == 0).mean())
            baccs.append(0.5 * (tp_r + tn_r))
    vals = np.array(list(per_sub_auc.values()), dtype=np.float64)
    return {
        "auroc_mean": float(vals.mean()),
        "auroc_std": float(vals.std(ddof=1)),
        "auroc_pooled": float(roc_auc_score(y, all_scores)),
        "bacc_mean": float(np.mean(baccs)),
        "per_subject_auroc": per_sub_auc,
    }


def _pack_cv_entry(rc: dict[str, Any]) -> dict[str, Any]:
    per_sub = {str(k): float(v) for k, v in sorted(rc["per_subject_auroc"].items())}
    vals = np.array(list(per_sub.values()), dtype=np.float64)
    return {
        "n_subjects": int(len(vals)),
        "auroc_mean": float(vals.mean()),
        "auroc_sd": float(vals.std(ddof=1)),
        "auroc_sem": float(_sem(vals)),
        "auroc_pooled": float(rc.get("auroc_pooled", np.nan)),
        "bacc_mean": float(rc.get("bacc_mean", np.nan)),
        "per_subject_auroc": per_sub,
    }


def run_part1_mmn_n170_n40_zero_overlap(out_obj: dict[str, Any]) -> dict[str, Any]:
    print("\n" + "=" * 78)
    print("PART 1: FULL N = 40 5-FOLD CROSS-PARTICIPANT BENCHMARK ON MMN & N170 (ZERO-OVERLAP)")
    print("=" * 78, flush=True)

    part1_out: dict[str, Any] = out_obj.setdefault("part1_zero_overlap_mmn_n170_n40", {})
    for task in ["MMN", "N170"]:
        if task in part1_out and part1_out[task].get("_complete"):
            print(f"  [Skip] Part 1 {task} already complete in checkpoint.", flush=True)
            continue

        t0 = time.time()
        t_entry: dict[str, Any] = part1_out.setdefault(task, {})
        cfg = ERP_CORE_CANONICAL[task]
        recs_raw = load_erpcore_task(task, subjects=list(range(1, 41)))
        recs, railed_log = guard_recordings(recs_raw, threshold_uv=500.0)
        del recs_raw
        free_memory()
        n_trials_tot = int(sum(len(r.labels) for r in recs))
        t_entry["n_subjects"] = len(recs)
        t_entry["n_trials"] = n_trials_tot
        t_entry["interpolated_railed_channels"] = railed_log
        print(
            f"\n--- [{task}] Loaded N = {len(recs)} subjects ({n_trials_tot:,} trials) | "
            f"Railed channels interpolated: {railed_log} ---",
            flush=True,
        )

        # 1. Classical & Scratch Baselines (all 0% pretraining overlap across all N=40 subjects)
        baselines: dict[str, Any] = t_entry.setdefault("zero_overlap_baselines_5fold_n40", {})
        needed_base = {"Raw_Univariate_ERP", "Canonical_MVPA", "Matched_Linear_PSD", "Recentered_xDAWN", "EEGNet_Matched_0p1_75Hz"}
        if not needed_base.issubset(baselines.keys()):
            hdata = extract_erpcore_human_epochs(recs, task)
            y_h, s_h = hdata["y"], hdata["subject_ids"]
            X_mvpa = hdata["epochs_50"].reshape(len(y_h), -1)

            if "Raw_Univariate_ERP" not in baselines:
                rc_raw_uni = evaluate_feature_matrix(hdata["scalar"], y_h, s_h, mode="cross_subject", classifier="logreg", n_splits=5, seed=42)
                baselines["Raw_Univariate_ERP"] = _pack_cv_entry(rc_raw_uni)
                _save_checkpoint(out_obj)
            print(f"  [Baseline Raw_Univariate_ERP   ] N=40 5-Fold AUROC = {baselines['Raw_Univariate_ERP']['auroc_mean']:.4f} ± {baselines['Raw_Univariate_ERP']['auroc_sem']:.4f}", flush=True)

            if "Canonical_MVPA" not in baselines:
                rc_mvpa = evaluate_feature_matrix(X_mvpa, y_h, s_h, mode="cross_subject", classifier="lda", n_splits=5, seed=42)
                baselines["Canonical_MVPA"] = _pack_cv_entry(rc_mvpa)
                _save_checkpoint(out_obj)
            print(f"  [Baseline Canonical_MVPA       ] N=40 5-Fold AUROC = {baselines['Canonical_MVPA']['auroc_mean']:.4f} ± {baselines['Canonical_MVPA']['auroc_sem']:.4f}", flush=True)
            del hdata, X_mvpa
            free_memory()

            Xl, Xep_m, yl, sl = [], [], [], []
            for r in recs:
                Xs, ys, _ = _preprocess_recording_for_spec(
                    r, FM_SPECS["ub_base"], tmin=cfg["fm_tmin"], duration=cfg["fm_duration"]
                )
                Xep_m.append(Xs.astype(np.float32))
                nb = Xs.shape[-1] // 4
                X50 = Xs[:, :, : nb * 4].reshape(len(ys), Xs.shape[1], nb, 4).mean(-1).reshape(len(ys), -1)
                Xpsd = extract_bandpower_features(Xs, sfreq=200.0)
                Xl.append(np.concatenate([X50, Xpsd], axis=1).astype(np.float32))
                yl.append(ys)
                sl.append(np.full(len(ys), r.subject_id, dtype=object))
            X_mpsd = np.concatenate(Xl, 0)
            X_mep = np.concatenate(Xep_m, 0)
            y_m = np.concatenate(yl, 0)
            s_m = np.concatenate(sl, 0)
            del Xl, Xep_m

            if "Matched_Linear_PSD" not in baselines:
                rc_mpsd = _eval_logreg_mps(X_mpsd, y_m, s_m, mode="cross_subject", n_splits=5)
                baselines["Matched_Linear_PSD"] = _pack_cv_entry(rc_mpsd)
                _save_checkpoint(out_obj)
            print(f"  [Baseline Matched_Linear_PSD   ] N=40 5-Fold AUROC = {baselines['Matched_Linear_PSD']['auroc_mean']:.4f} ± {baselines['Matched_Linear_PSD']['auroc_sem']:.4f}", flush=True)
            del X_mpsd
            free_memory()

            if "Recentered_xDAWN" not in baselines:
                X_mep_rec = recenter_epochs_per_subject(X_mep, s_m)
                rc_rxd = evaluate_xdawn_riemannian(X_mep_rec, y_m, s_m, mode="cross_subject", n_splits=5, seed=42)
                baselines["Recentered_xDAWN"] = _pack_cv_entry(rc_rxd)
                del X_mep_rec
                free_memory()
                _save_checkpoint(out_obj)
            print(f"  [Baseline Recentered_xDAWN     ] N=40 5-Fold AUROC = {baselines['Recentered_xDAWN']['auroc_mean']:.4f} ± {baselines['Recentered_xDAWN']['auroc_sem']:.4f}", flush=True)

            if "EEGNet_Matched_0p1_75Hz" not in baselines:
                rc_eegnet = evaluate_eegnet(X_mep, y_m, s_m, mode="cross_subject", n_splits=5, max_epochs=40, seed=42)
                baselines["EEGNet_Matched_0p1_75Hz"] = _pack_cv_entry(rc_eegnet)
                free_memory()
                _save_checkpoint(out_obj)
            print(f"  [Baseline EEGNet_Matched       ] N=40 5-Fold AUROC = {baselines['EEGNet_Matched_0p1_75Hz']['auroc_mean']:.4f} ± {baselines['EEGNet_Matched_0p1_75Hz']['auroc_sem']:.4f}", flush=True)
            del X_mep
            free_memory()

        # 2. Zero-Overlap Foundation Models across all N = 40 subjects (MPS-probed, zero float64 copies, per-model save!)
        zero_overlap_fms: dict[str, Any] = t_entry.setdefault("zero_overlap_fms_5fold_n40", {})
        for mkey in ["reve_large", "luna_huge", "cbramod", "labram"]:
            if mkey not in zero_overlap_fms:
                bs = 24 if mkey in ("reve_large", "luna_huge") else 32
                fres = extract_fm_features(
                    recs, model_key=mkey, tmin=cfg["fm_tmin"], duration=cfg["fm_duration"], batch_size=bs
                )
                X_st = fres["X_struct"]
                y_st = fres["y"]
                s_st = fres["subject_ids"]
                del fres
                free_memory()

                rc_fm = _eval_logreg_mps(X_st, y_st, s_st, mode="cross_subject", n_splits=5)
                entry_fm = _pack_cv_entry(rc_fm)
                entry_fm["heldout_n8_reference"] = _eval_logreg_mps(X_st, y_st, s_st, mode="heldout_n8")
                del X_st, y_st, s_st
                free_memory()

                zero_overlap_fms[mkey] = entry_fm
                _save_checkpoint(out_obj)
            entry_fm = zero_overlap_fms[mkey]
            print(
                f"  [Zero-Overlap FM {mkey:12s}] N=40 5-Fold AUROC = {entry_fm['auroc_mean']:.4f} ± {entry_fm['auroc_sem']:.4f} "
                f"(prior N=8 ref = {entry_fm['heldout_n8_reference']['auroc_mean']:.4f})",
                flush=True,
            )

        # Universal-Brain clean N = 8 unseen holdout reference
        if "universal_brain_clean_holdout_n8" not in t_entry:
            fres_ub = extract_fm_features(
                recs, model_key="ub_base", tmin=cfg["fm_tmin"], duration=cfg["fm_duration"], batch_size=32
            )
            X_ub_st = fres_ub["X_struct"]
            y_ub_st = fres_ub["y"]
            s_ub_st = fres_ub["subject_ids"]
            del fres_ub
            free_memory()

            ub_n8 = _eval_logreg_mps(X_ub_st, y_ub_st, s_ub_st, mode="heldout_n8")
            del X_ub_st, y_ub_st, s_ub_st
            free_memory()

            ub_n8_vals = np.array(list(ub_n8["per_subject_auroc"].values()), dtype=np.float64)
            t_entry["universal_brain_clean_holdout_n8"] = {
                "pretraining_overlap_note": "Universal-Brain pretrained on 32/40 ERP CORE MMN & N170 subjects; clean evaluation remains N=8 holdout.",
                "n_clean_holdout_subjects": int(len(ub_n8_vals)),
                "auroc_mean": float(ub_n8["auroc_mean"]),
                "auroc_sem": float(_sem(ub_n8_vals)),
                "per_subject_auroc": ub_n8["per_subject_auroc"],
            }
            _save_checkpoint(out_obj)

        del recs
        free_memory()

        # 3. Identify top classical/scratch baseline and top purely classical (non-CNN) baseline, run paired N=40 tests
        top_overall_baseline_key = max(baselines, key=lambda k: baselines[k]["auroc_mean"])
        pure_classical_keys = ["Raw_Univariate_ERP", "Canonical_MVPA", "Matched_Linear_PSD", "Recentered_xDAWN"]
        top_classical_key = max(pure_classical_keys, key=lambda k: baselines[k]["auroc_mean"])

        vs_top_overall: dict[str, Any] = {}
        vs_top_pure_classical: dict[str, Any] = {}
        for mkey, fm_d in zero_overlap_fms.items():
            vs_top_overall[mkey] = paired_full_stats(
                baselines[top_overall_baseline_key]["per_subject_auroc"],
                fm_d["per_subject_auroc"],
                tost_bound=0.02,
            )
            vs_top_pure_classical[mkey] = paired_full_stats(
                baselines[top_classical_key]["per_subject_auroc"],
                fm_d["per_subject_auroc"],
                tost_bound=0.02,
            )
            st = vs_top_overall[mkey]
            print(
                f"    Paired N=40 ({top_overall_baseline_key} - {mkey}): "
                f"Δ={st['diff_mean']:+.4f}, t(39)={st['t_stat']:+.2f}, p_t={st['p_t']:.4g}, p_wilcoxon={st['p_wilcoxon']:.4g}, BF01={st['bf01']:.2f}",
                flush=True,
            )

        t_entry["top_overall_baseline_name"] = top_overall_baseline_key
        t_entry["top_pure_classical_baseline_name"] = top_classical_key
        t_entry["paired_tests_top_overall_baseline_minus_fm_n40"] = vs_top_overall
        t_entry["paired_tests_top_pure_classical_minus_fm_n40"] = vs_top_pure_classical
        t_entry["elapsed_s"] = float(time.time() - t0)
        t_entry["_complete"] = True
        _save_checkpoint(out_obj)

    return part1_out


# ---------------------------------------------------------------------------
# PART 2: Full N = 40 5-Fold Out-of-Fold Standardized Ocular Erasure on P3 (VEOG)
# ---------------------------------------------------------------------------

def fit_inlp_ocular_basis_standardized(
    F_tr: np.ndarray,
    veog_tr: np.ndarray,
    heog_tr: np.ndarray,
    n_iters: int,
    device: torch.device,
    ridge_alpha: float = 5000.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact Standardized Iterative Nullspace Projection (matching 02_run_missing_controls_and_inlp.py)."""
    mu_x = F_tr.mean(axis=0, dtype=np.float64)
    v_ok = np.isfinite(veog_tr) & np.isfinite(heog_tr)
    X_work = torch.from_numpy((F_tr[v_ok] - mu_x).astype(np.float32)).to(device)
    yv = torch.from_numpy(((veog_tr[v_ok] - veog_tr[v_ok].mean()) / (veog_tr[v_ok].std() + 1e-6)).astype(np.float32)).to(device)
    yh = torch.from_numpy(((heog_tr[v_ok] - heog_tr[v_ok].mean()) / (heog_tr[v_ok].std() + 1e-6)).astype(np.float32)).to(device)

    basis_vecs: list[torch.Tensor] = []
    for _ in range(n_iters):
        mu_c = X_work.mean(dim=0, keepdim=True)
        sd_c = X_work.std(dim=0, unbiased=False, keepdim=True).add_(1e-6)
        X_std = (X_work - mu_c) / sd_c
        wv_std = _fit_ridge_weight_vec(X_std, yv, alpha=ridge_alpha)
        wh_std = _fit_ridge_weight_vec(X_std, yh, alpha=ridge_alpha)
        sd_1d = sd_c.squeeze(0)
        del X_std, mu_c, sd_c
        for w_std in (wv_std, wh_std):
            w_cand = w_std / sd_1d
            for _pass in range(2):
                for q in basis_vecs:
                    w_cand = w_cand - torch.dot(w_cand, q) * q
            nrm = w_cand.norm()
            if nrm > 1e-8:
                q_new = w_cand / nrm
                basis_vecs.append(q_new)
                X_work = X_work - (X_work @ q_new).unsqueeze(1) * q_new.unsqueeze(0)

    Q = torch.stack(basis_vecs, dim=1)
    del X_work, yv, yh
    free_memory()
    return mu_x.astype(np.float32), Q.cpu().numpy().astype(np.float32)


def _eval_fold_p3_erasure(
    F_mat: np.ndarray,
    tr_m: np.ndarray,
    te_m: np.ndarray,
    y_p3: np.ndarray,
    s_p3: np.ndarray,
    veog_p3: np.ndarray,
    device: torch.device,
    frozen_pack: tuple[torch.Tensor, np.ndarray, np.ndarray, float, float] | None = None,
) -> tuple[dict[str, Any], tuple[torch.Tensor, np.ndarray, np.ndarray, float, float]]:
    """Evaluate P3 oddball AUROC + 3-probe VEOG R^2 + per-subject out-of-sample VEOG R^2 on one fold (32->8)."""
    # 1. P3 Oddball Classification Probe (exact c=0.01 balanced L2 logreg matching eval_erasure_rigorously)
    Xtr = torch.from_numpy(np.ascontiguousarray(F_mat[tr_m], dtype=np.float32)).to(device)
    Xte = torch.from_numpy(np.ascontiguousarray(F_mat[te_m], dtype=np.float32)).to(device)
    mu = Xtr.mean(dim=0, keepdim=True)
    sd = Xtr.std(dim=0, unbiased=False, keepdim=True).add_(1e-6)
    Xtr.sub_(mu).div_(sd)
    Xte.sub_(mu).div_(sd)
    ytr = torch.from_numpy(y_p3[tr_m].astype(np.float32)).to(device)
    cnt = np.bincount(y_p3[tr_m], minlength=2).astype(np.float64)
    sw = torch.from_numpy(((len(ytr) / (2.0 * cnt))[y_p3[tr_m]]).astype(np.float32)).to(device)
    w_cls, b_cls = _torch_exact_l2_logreg_fit(Xtr, ytr, sw, c=0.01, max_iter=100)
    with torch.no_grad():
        te_sc = (Xte.matmul(w_cls) + b_cls).cpu().numpy()
    del Xtr, Xte, ytr, sw, mu, sd

    sub_aucs = {
        str(sb): float(roc_auc_score(y_p3[te_m][s_p3[te_m] == sb], te_sc[s_p3[te_m] == sb]))
        for sb in sorted(np.unique(s_p3[te_m]))
    }

    # 2. VEOG Three Probes:
    #    - Probe 1: Retrained on erased N=32 training fold -> tested on erased N=8 test fold (source-fold guardedness)
    #    - Probe 2: Frozen unmodified base probe applied to erased N=8 test fold
    #    - Probe 3: Fresh 8-fold LOSO adversarial probe fit directly inside erased N=8 test fold (+ per-subject R^2!)
    vtr = tr_m & np.isfinite(veog_p3)
    vte = te_m & np.isfinite(veog_p3)
    ymu = float(veog_p3[vtr].mean())
    ysd = float(veog_p3[vtr].std() + 1e-6)

    Xtr_v = torch.from_numpy(np.ascontiguousarray(F_mat[vtr], dtype=np.float32)).to(device)
    Xte_v = torch.from_numpy(np.ascontiguousarray(F_mat[vte], dtype=np.float32)).to(device)
    mu_t = Xtr_v.mean(dim=0, keepdim=True)
    sd_t = Xtr_v.std(dim=0, unbiased=False, keepdim=True).add_(1e-6)
    Xtr_v.sub_(mu_t).div_(sd_t)
    Xte_v.sub_(mu_t).div_(sd_t)
    ytr_v = torch.from_numpy(((veog_p3[vtr] - ymu) / ysd).astype(np.float32)).to(device)
    yte_s = (veog_p3[vte] - ymu) / ysd

    w_ret = _fit_ridge_weight_vec(Xtr_v, ytr_v, alpha=5000.0)
    with torch.no_grad():
        pr_ret = Xte_v.matmul(w_ret).cpu().numpy()
    r2_ret = float(r2_score(yte_s, pr_ret))
    per_sub_ret_r2 = {
        str(sb): float(r2_score(yte_s[s_p3[vte] == sb], pr_ret[s_p3[vte] == sb]))
        for sb in sorted(np.unique(s_p3[vte]))
    }

    if frozen_pack is None:
        r2_froz = r2_ret
        pack_out = (w_ret.detach().clone(), mu_t.squeeze(0).cpu().numpy(), sd_t.squeeze(0).cpu().numpy(), ymu, ysd)
    else:
        w_b, mu_b, sd_b, ymu_b, ysd_b = frozen_pack
        Xte_b = torch.from_numpy(np.ascontiguousarray(F_mat[vte], dtype=np.float32)).to(device)
        Xte_b.sub_(torch.from_numpy(mu_b).to(device)).div_(torch.from_numpy(sd_b).to(device))
        with torch.no_grad():
            pr_f = Xte_b.matmul(w_b).cpu().numpy()
        r2_froz = float(r2_score((veog_p3[vte] - ymu_b) / ysd_b, pr_f))
        del Xte_b
        pack_out = frozen_pack

    del Xtr_v, Xte_v, ytr_v, mu_t, sd_t
    free_memory()

    # Probe 3: Fully nested 8-fold LOSO RidgeCV fit inside erased N=8 test fold (alpha selected strictly inside 7->1 split)
    F_te = F_mat[vte]
    tv = veog_p3[vte].astype(np.float64)
    sv = s_p3[vte]
    u_te_subs = sorted(np.unique(sv))
    adv_preds = np.zeros(len(tv), dtype=np.float64)
    adv_alphas: list[float] = []
    for sb in u_te_subs:
        m_sb = sv == sb
        _, a_sb = gpu_ridge_cv_r2(F_te[~m_sb], tv[~m_sb], sv[~m_sb], device=device, n_outer=max(2, len(u_te_subs) - 1))
        adv_alphas.append(float(a_sb))
        adv_preds[m_sb] = gpu_ridge_fit_predict(F_te[~m_sb], tv[~m_sb], F_te[m_sb], alpha=a_sb, device=device)
    r2_adv_fold = float(r2_score(tv, adv_preds))
    adv_alpha = float(np.median(adv_alphas))
    per_sub_adv_r2 = {
        str(sb): float(r2_score(tv[sv == sb], adv_preds[sv == sb]))
        for sb in u_te_subs
    }
    free_memory()

    return {
        "fold_auroc_mean": float(np.mean(list(sub_aucs.values()))),
        "per_subject_auroc": sub_aucs,
        "retrained_train_r2": r2_ret,
        "frozen_base_r2": r2_froz,
        "adversarial_loso_test_r2": r2_adv_fold,
        "adversarial_loso_alpha": adv_alpha,
        "per_subject_retrained_r2": per_sub_ret_r2,
        "per_subject_adversarial_loso_r2": per_sub_adv_r2,
        "adv_oof_preds": adv_preds,
        "adv_oof_targets": tv,
    }, pack_out


def _aggregate_5fold_erasure(fold_entries: list[dict[str, Any]], base_per_sub_auroc: dict[str, float] | None = None) -> dict[str, Any]:
    per_sub_auroc: dict[str, float] = {}
    per_sub_adv_r2: dict[str, float] = {}
    per_sub_ret_r2: dict[str, float] = {}
    fold_ret_r2, fold_froz_r2, fold_adv_r2, fold_aucs = [], [], [], []
    all_adv_preds, all_adv_targets = [], []

    for fe in fold_entries:
        per_sub_auroc.update(fe["per_subject_auroc"])
        per_sub_adv_r2.update(fe["per_subject_adversarial_loso_r2"])
        per_sub_ret_r2.update(fe["per_subject_retrained_r2"])
        fold_ret_r2.append(fe["retrained_train_r2"])
        fold_froz_r2.append(fe["frozen_base_r2"])
        fold_adv_r2.append(fe["adversarial_loso_test_r2"])
        fold_aucs.append(fe["fold_auroc_mean"])
        all_adv_preds.append(fe["adv_oof_preds"])
        all_adv_targets.append(fe["adv_oof_targets"])

    per_sub_auroc = dict(sorted(per_sub_auroc.items()))
    per_sub_adv_r2 = dict(sorted(per_sub_adv_r2.items()))
    per_sub_ret_r2 = dict(sorted(per_sub_ret_r2.items()))

    auc_vals = np.array(list(per_sub_auroc.values()), dtype=np.float64)
    sub_adv_vals = np.array(list(per_sub_adv_r2.values()), dtype=np.float64)
    sub_ret_vals = np.array(list(per_sub_ret_r2.values()), dtype=np.float64)
    pooled_adv_r2 = float(r2_score(np.concatenate(all_adv_targets), np.concatenate(all_adv_preds)))

    res: dict[str, Any] = {
        "n_subjects": int(len(auc_vals)),
        "n_folds": int(len(fold_entries)),
        "p3_auroc_mean": float(auc_vals.mean()),
        "p3_auroc_sd": float(auc_vals.std(ddof=1)),
        "p3_auroc_sem": float(_sem(auc_vals)),
        "per_subject_p3_auroc": per_sub_auroc,
        "veog_adversarial_loso_r2_fold_mean": float(np.mean(fold_adv_r2)),
        "veog_adversarial_loso_r2_fold_sem": float(_sem(fold_adv_r2)),
        "veog_adversarial_loso_r2_folds": [float(x) for x in fold_adv_r2],
        "veog_adversarial_loso_r2_pooled_n40": pooled_adv_r2,
        "veog_adversarial_loso_r2_sub_mean": float(sub_adv_vals.mean()),
        "veog_adversarial_loso_r2_sub_sem": float(_sem(sub_adv_vals)),
        "per_subject_veog_adversarial_loso_r2": per_sub_adv_r2,
        "veog_source_guardedness_r2_fold_mean": float(np.mean(fold_ret_r2)),
        "veog_source_guardedness_r2_fold_sem": float(_sem(fold_ret_r2)),
        "veog_source_guardedness_r2_folds": [float(x) for x in fold_ret_r2],
        "veog_source_guardedness_r2_sub_mean": float(sub_ret_vals.mean()),
        "veog_source_guardedness_r2_sub_sem": float(_sem(sub_ret_vals)),
        "veog_frozen_base_r2_fold_mean": float(np.mean(fold_froz_r2)),
        "veog_frozen_base_r2_fold_sem": float(_sem(fold_froz_r2)),
    }
    if base_per_sub_auroc is not None:
        ks = sorted(per_sub_auroc.keys())
        diffs = np.array([per_sub_auroc[k] - base_per_sub_auroc[k] for k in ks], dtype=np.float64)
        t_st, p_st = stats.ttest_1samp(diffs, 0.0)
        res["p3_auroc_retention_pct"] = float(res["p3_auroc_mean"] / np.mean(list(base_per_sub_auroc.values())) * 100.0)
        res["p3_auroc_delta_vs_base_mean"] = float(diffs.mean())
        res["p3_auroc_delta_vs_base_sem"] = float(_sem(diffs))
        res["p3_auroc_paired_t_vs_base"] = float(t_st)
        res["p3_auroc_paired_p_vs_base"] = float(p_st)
    return res


def run_part2_n40_5fold_ocular_erasure(recs_p3: list[SubjectRecording]) -> dict[str, Any]:
    print("\n" + "=" * 78)
    print("PART 2: FULL N = 40 5-FOLD OUT-OF-FOLD STANDARDIZED OCULAR ERASURE (P3 VEOG)")
    print("=" * 78, flush=True)

    device = get_device()
    veog_p3, heog_p3 = extract_eog_ptp_from_bids(recs_p3, "P3", tmin=0.0, duration=1.0)
    out: dict[str, Any] = {}

    for model_key, width_d in [("ub_base", 768), ("reve_large", 1216), ("cbramod", 200)]:
        t0 = time.time()
        spec = FM_SPECS[model_key]
        fam = spec["family"]

        Xl, yl, sl, pl = [], [], [], []
        for r in recs_p3:
            Xs, ys, _ = _preprocess_recording_for_spec(r, spec, tmin=0.0, duration=1.0)
            ps = _resolve_reve_positions(r.ch_names, r.mni_pos) if fam == "reve" else r.mni_pos.astype(np.float32)
            Xl.append(Xs)
            yl.append(ys)
            sl.append(np.full(len(ys), r.subject_id, dtype=object))
            pl.append(np.repeat(ps[None, :, :], len(ys), axis=0))

        X_p3 = np.concatenate(Xl, 0).astype(np.float32)
        y_p3 = np.concatenate(yl, 0).astype(np.int64)
        s_p3 = np.concatenate(sl, 0)
        p_p3 = np.concatenate(pl, 0).astype(np.float32)

        model, _ = _build_fm_model(model_key, n_chans=X_p3.shape[1], n_times=X_p3.shape[2], device=device)
        model.eval()
        bs = 24 if fam == "reve" else 32
        chunks = []
        with torch.no_grad():
            for i in range(0, len(X_p3), bs):
                xb = torch.from_numpy(X_p3[i : i + bs]).to(device)
                pb = torch.from_numpy(p_p3[i : i + bs]).to(device)
                feat = extract_features_tensor(model, fam, xb, pb).float()
                chunks.append(feat.reshape(xb.shape[0], -1).cpu().numpy().astype(np.float32))
        F_p3 = np.concatenate(chunks, 0)
        del model, X_p3, p_p3, chunks
        free_memory()

        gkf = GroupKFold(n_splits=5)
        base_folds: list[dict[str, Any]] = []
        leace_folds: list[dict[str, Any]] = []
        inlp_folds: dict[str, list[dict[str, Any]]] = {str(rk): [] for rk in (2, 8, 16, 32)}

        for fold_idx, (tr_idx, te_idx) in enumerate(gkf.split(F_p3, y_p3, groups=s_p3)):
            tr_m = np.zeros(len(y_p3), dtype=bool)
            te_m = np.zeros(len(y_p3), dtype=bool)
            tr_m[tr_idx] = True
            te_m[te_idx] = True

            # Unmodified stream
            ev_b, pack_vg = _eval_fold_p3_erasure(F_p3, tr_m, te_m, y_p3, s_p3, veog_p3, device)
            base_folds.append(ev_b)

            # Oblique Mahalanobis LEACE (rank 2: VEOG + HEOG)
            v_ok = tr_m & np.isfinite(veog_p3) & np.isfinite(heog_p3)
            mu_le, W_ob, V_out = fit_true_mahalanobis_leace_projector(
                F_p3[v_ok], np.column_stack([veog_p3[v_ok], heog_p3[v_ok]]), device=device
            )
            F_le = apply_leace_operator(F_p3, mu_le, W_ob, V_out)
            ev_l, _ = _eval_fold_p3_erasure(F_le, tr_m, te_m, y_p3, s_p3, veog_p3, device, frozen_pack=pack_vg)
            leace_folds.append(ev_l)
            del F_le
            free_memory()

            # Standardized INLP (ranks 2, 8, 16, 32)
            mu_inlp, Q_inlp_32 = fit_inlp_ocular_basis_standardized(
                F_p3[tr_m], veog_p3[tr_m], heog_p3[tr_m], n_iters=16, device=device, ridge_alpha=5000.0
            )
            for rk in (2, 8, 16, 32):
                Qr = Q_inlp_32[:, :rk]
                F_in = (F_p3 - ((F_p3 - mu_inlp[None, :]) @ Qr) @ Qr.T).astype(np.float32)
                ev_i, _ = _eval_fold_p3_erasure(F_in, tr_m, te_m, y_p3, s_p3, veog_p3, device, frozen_pack=pack_vg)
                inlp_folds[str(rk)].append(ev_i)
                del F_in
                free_memory()

            print(
                f"  [{model_key:10s} Fold {fold_idx + 1}/5] "
                f"Base VEOG R²={ev_b['adversarial_loso_test_r2']:+.3f} (P3={ev_b['fold_auroc_mean']:.3f}) | "
                f"LEACE(r=2) R²={ev_l['adversarial_loso_test_r2']:+.3f} | "
                f"INLP(r=32) R²={inlp_folds['32'][-1]['adversarial_loso_test_r2']:+.3f} (guard={inlp_folds['32'][-1]['retrained_train_r2']:+.3f})",
                flush=True,
            )

        base_agg = _aggregate_5fold_erasure(base_folds)
        base_subs = base_agg["per_subject_p3_auroc"]
        leace_agg = _aggregate_5fold_erasure(leace_folds, base_per_sub_auroc=base_subs)
        inlp_agg = {rk: _aggregate_5fold_erasure(flist, base_per_sub_auroc=base_subs) for rk, flist in inlp_folds.items()}

        out[model_key] = {
            "encoder_width_d": width_d,
            "base_unmodified": base_agg,
            "oblique_mahalanobis_leace_rank2": leace_agg,
            "standardized_inlp_rank_sweep": inlp_agg,
            "elapsed_s": float(time.time() - t0),
        }
        print(
            f"  >> [{model_key:10s} N=40 Summary] "
            f"Base VEOG R²={base_agg['veog_adversarial_loso_r2_fold_mean']:+.3f}±{base_agg['veog_adversarial_loso_r2_fold_sem']:.3f} (P3={base_agg['p3_auroc_mean']:.4f}) | "
            f"LEACE r=2 R²={leace_agg['veog_adversarial_loso_r2_fold_mean']:+.3f}±{leace_agg['veog_adversarial_loso_r2_fold_sem']:.3f} (P3={leace_agg['p3_auroc_mean']:.4f}) | "
            f"INLP r=32 R²={inlp_agg['32']['veog_adversarial_loso_r2_fold_mean']:+.3f}±{inlp_agg['32']['veog_adversarial_loso_r2_fold_sem']:.3f} "
            f"(guard={inlp_agg['32']['veog_source_guardedness_r2_fold_mean']:+.3f}, P3={inlp_agg['32']['p3_auroc_mean']:.4f})",
            flush=True,
        )
        del F_p3
        free_memory()

    return out


# ---------------------------------------------------------------------------
# PART 3: Full N = 40 Swap-Controlled Causal Activation Patching Inside Universal-Brain (800 Pairs)
# ---------------------------------------------------------------------------

def run_part3_n40_ub_causal_patching(recs_p3: list[SubjectRecording]) -> dict[str, Any]:
    print("\n" + "=" * 78)
    print("PART 3: FULL N = 40 SWAP-CONTROLLED CAUSAL ACTIVATION PATCHING IN UNIVERSAL-BRAIN (800 PAIRS)")
    print("=" * 78, flush=True)

    t0 = time.time()
    device = get_device()
    beh = _extract_p3_trial_behavior_and_confounds(recs_p3)
    veog_all = beh["veog_ptp_uv"].astype(np.float64)
    spec = FM_SPECS["ub_base"]

    X_list, y_list, s_list, pos_list = [], [], [], []
    for r in recs_p3:
        Xs, ys, _ = _preprocess_recording_for_spec(r, spec, tmin=0.0, duration=1.0)
        X_list.append(Xs)
        y_list.append(ys)
        s_list.append(np.full(len(ys), r.subject_id, dtype=object))
        pos_list.append(np.repeat(r.mni_pos.astype(np.float32)[None, :, :], len(ys), axis=0))
    X_all = np.concatenate(X_list, 0).astype(np.float32)
    y_all = np.concatenate(y_list, 0).astype(np.int64)
    s_all = np.concatenate(s_list, 0)
    pos_all = np.concatenate(pos_list, 0).astype(np.float32)

    ub, _ = _build_fm_model("ub_base", n_chans=30, n_times=200, device=device)
    ub.eval()

    chunks = []
    with torch.no_grad():
        for i in range(0, len(X_all), 32):
            xb = torch.from_numpy(X_all[i : i + 32]).to(device)
            pb = torch.from_numpy(pos_all[i : i + 32]).to(device)
            toks = ub(x=xb, channel_positions=pb).float()
            chunks.append(toks.reshape(xb.shape[0], -1).cpu().numpy().astype(np.float32))
    F_all = np.concatenate(chunks, 0)
    del chunks
    free_memory()

    # Construct 20 balanced counterfactual within-subject pairs per participant across all 40 participants (= 800 pairs)
    # Using deterministic per-fold out-of-fold probes (fit strictly on each fold's 32 training participants!)
    gkf = GroupKFold(n_splits=5)
    per_sub_pairs = 20

    # Accumulate per-pair percentage recovery vectors across all 5 folds (800 pairs total)
    results_modes: dict[str, dict[str, Any]] = {}
    for mode in ("p3", "veog"):
        results_modes[mode] = {
            "dn_vecs": {("attn", li): [] for li in range(12)} | {("mlp", li): [] for li in range(12)},
            "ns_vecs": {("attn", li): [] for li in range(12)} | {("mlp", li): [] for li in range(12)},
            "pair_subs": [],
            "fold_gaps": [],
        }

    def _circ_within_sub(idx_arr: np.ndarray) -> np.ndarray:
        out_i = idx_arr.copy()
        subs_i = s_all[idx_arr]
        for sb in np.unique(subs_i):
            pos = np.where(subs_i == sb)[0]
            if len(pos) > 1:
                out_i[pos] = idx_arr[np.roll(pos, max(1, len(pos) // 2))]
        return out_i

    for fold_idx, (tr_idx, te_idx) in enumerate(gkf.split(F_all, y_all, groups=s_all)):
        tr_mask = np.zeros(len(y_all), dtype=bool)
        te_mask = np.zeros(len(y_all), dtype=bool)
        tr_mask[tr_idx] = True
        te_mask[te_idx] = True

        # Fit out-of-fold P3 and VEOG probes strictly on the 32 training subjects of this fold
        Xtr = torch.from_numpy(F_all[tr_mask]).to(device)
        mu = Xtr.mean(dim=0, keepdim=True)
        sd = Xtr.std(dim=0, unbiased=False, keepdim=True).add_(1e-6)
        Xtr_s = (Xtr - mu) / sd
        ytr_t = torch.from_numpy(y_all[tr_mask].astype(np.float32)).to(device)
        cnt = np.bincount(y_all[tr_mask], minlength=2).astype(np.float64)
        sw = torch.from_numpy(((len(ytr_t) / (2.0 * cnt))[y_all[tr_mask]]).astype(np.float32)).to(device)
        w_p3, b_p3 = _torch_exact_l2_logreg_fit(Xtr_s, ytr_t, sw, c=0.01, max_iter=100)

        v_ok = tr_mask & np.isfinite(veog_all)
        Xv = (torch.from_numpy(F_all[v_ok]).to(device) - mu) / sd
        yv_mu = float(veog_all[v_ok].mean())
        yv_sd = float(veog_all[v_ok].std() + 1e-6)
        yv_t = torch.from_numpy(((veog_all[v_ok] - yv_mu) / yv_sd).astype(np.float32)).to(device)
        w_veog = _fit_ridge_weight_vec(Xv, yv_t, alpha=5000.0)
        del Xtr, Xtr_s, Xv, ytr_t, yv_t, sw
        free_memory()

        rng = np.random.default_rng(42 + fold_idx)
        te_subs = sorted(np.unique(s_all[te_mask]))
        p3_cl, p3_co, bl_cl, bl_co = [], [], [], []
        for sb in te_subs:
            m = te_mask & (s_all == sb)
            idx_t = np.where(m & (y_all == 1))[0]
            idx_nt = np.where(m & (y_all == 0))[0]
            k = min(per_sub_pairs, len(idx_t), len(idx_nt))
            p3_cl.extend(rng.choice(idx_t, size=k, replace=False))
            p3_co.extend(rng.choice(idx_nt, size=k, replace=False))

            idx_nt_v = np.where(m & (y_all == 0) & np.isfinite(veog_all))[0]
            order = idx_nt_v[np.argsort(veog_all[idx_nt_v])]
            k2 = min(per_sub_pairs, len(order) // 3)
            bl_co.extend(order[:k2])
            bl_cl.extend(order[-k2:])

        for mode, ic_list, ir_list in [("p3", p3_cl, p3_co), ("veog", bl_cl, bl_co)]:
            ic = np.asarray(ic_list, dtype=np.int64)
            ir = np.asarray(ir_list, dtype=np.int64)
            ic_s = _circ_within_sub(ic)
            ir_s = _circ_within_sub(ir)

            def _score_toks(toks: torch.Tensor) -> np.ndarray:
                fl = (toks.float().reshape(toks.shape[0], -1) - mu) / sd
                if mode == "p3":
                    return (fl.matmul(w_p3) + b_p3).cpu().numpy()
                return fl.matmul(w_veog).cpu().numpy()

            # Process in batch chunks of 32 pairs for strict memory discipline
            n_p = len(ic)
            sc_c = np.zeros(n_p, dtype=np.float64)
            sc_r = np.zeros(n_p, dtype=np.float64)
            cache_c: dict[tuple[int, str], list[torch.Tensor]] = {}
            cache_r: dict[tuple[int, str], list[torch.Tensor]] = {}
            cache_cs: dict[tuple[int, str], list[torch.Tensor]] = {}
            cache_rs: dict[tuple[int, str], list[torch.Tensor]] = {}
            for li in range(12):
                for cn in ("attn", "mlp"):
                    cache_c[(li, cn)] = []
                    cache_r[(li, cn)] = []
                    cache_cs[(li, cn)] = []
                    cache_rs[(li, cn)] = []

            def _capture_batched(idx_vec: np.ndarray, target_cache: dict[tuple[int, str], list[torch.Tensor]]) -> np.ndarray:
                scores_out = np.zeros(len(idx_vec), dtype=np.float64)
                for b0 in range(0, len(idx_vec), 32):
                    slc = idx_vec[b0 : b0 + 32]
                    xb = torch.from_numpy(X_all[slc]).to(device)
                    pb = torch.from_numpy(pos_all[slc]).to(device)
                    hks = []
                    for li in range(12):
                        blk = ub.model.encoder.layers[str(li)]
                        def _mk(l_i: int, cn: str):
                            def _h(_m, _i, o):
                                target_cache[(l_i, cn)].append(o.detach().cpu())
                            return _h
                        hks.append(blk.attention.register_forward_hook(_mk(li, "attn")))
                        hks.append(blk.feed_forward.register_forward_hook(_mk(li, "mlp")))
                    with torch.no_grad():
                        toks = ub(x=xb, channel_positions=pb)
                    for h in hks:
                        h.remove()
                    scores_out[b0 : b0 + 32] = _score_toks(toks)
                return scores_out

            sc_c = _capture_batched(ic, cache_c)
            sc_r = _capture_batched(ir, cache_r)
            _ = _capture_batched(ic_s, cache_cs)
            _ = _capture_batched(ir_s, cache_rs)
            gap = float(sc_c.mean() - sc_r.mean())
            results_modes[mode]["fold_gaps"].append(gap)
            results_modes[mode]["pair_subs"].append(s_all[ic])

            for li in range(12):
                blk = ub.model.encoder.layers[str(li)]
                for comp, mod_ref in [("attn", blk.attention), ("mlp", blk.feed_forward)]:
                    def _patch_batched(idx_vec: np.ndarray, rep_chunks: list[torch.Tensor]) -> np.ndarray:
                        sc_out = np.zeros(len(idx_vec), dtype=np.float64)
                        for chunk_i, b0 in enumerate(range(0, len(idx_vec), 32)):
                            slc = idx_vec[b0 : b0 + 32]
                            xb = torch.from_numpy(X_all[slc]).to(device)
                            pb = torch.from_numpy(pos_all[slc]).to(device)
                            rep_gpu = rep_chunks[chunk_i].to(device)
                            hk = mod_ref.register_forward_hook(lambda _m, _i, _o, rt=rep_gpu: rt)
                            with torch.no_grad():
                                tk = ub(x=xb, channel_positions=pb)
                            hk.remove()
                            sc_out[b0 : b0 + 32] = _score_toks(tk)
                        return sc_out

                    dn_v = ((_patch_batched(ir, cache_c[(li, comp)]) - sc_r) - (_patch_batched(ir, cache_rs[(li, comp)]) - sc_r)) / gap * 100.0
                    ns_v = ((sc_c - _patch_batched(ic, cache_r[(li, comp)])) - (sc_c - _patch_batched(ic, cache_cs[(li, comp)]))) / gap * 100.0
                    results_modes[mode]["dn_vecs"][(comp, li)].append(dn_v)
                    results_modes[mode]["ns_vecs"][(comp, li)].append(ns_v)

            del cache_c, cache_r, cache_cs, cache_rs
            free_memory()

        print(f"  [UB Patching Fold {fold_idx + 1}/5] Evaluated {len(p3_cl)} P3 pairs & {len(bl_cl)} VEOG pairs", flush=True)

    del F_all, ub, X_all, pos_all
    free_memory()

    # Aggregate across all 800 pairs and all N = 40 participants + compute exact paired dissociation p-values
    final_patch: dict[str, Any] = {}
    sub_curves: dict[tuple[str, str, str], np.ndarray] = {}  # (mode, kind, comp) -> (40, 12)

    for mode in ("p3", "veog"):
        pair_subs = np.concatenate(results_modes[mode]["pair_subs"], 0)
        u_subs = sorted(np.unique(pair_subs))
        n_sub = len(u_subs)
        n_pairs = len(pair_subs)

        res_m: dict[str, Any] = {
            "blocks_1idx": list(range(1, 13)),
            "n_pairs": int(n_pairs),
            "n_subjects": int(n_sub),
            "mean_fold_gap": float(np.mean(results_modes[mode]["fold_gaps"])),
            "denoise_net_mean_pct": {"attn": [], "mlp": []},
            "denoise_net_sub_sem_pct": {"attn": [], "mlp": []},
            "denoise_net_pair_sem_pct": {"attn": [], "mlp": []},
            "noise_net_mean_pct": {"attn": [], "mlp": []},
            "noise_net_sub_sem_pct": {"attn": [], "mlp": []},
            "noise_net_pair_sem_pct": {"attn": [], "mlp": []},
            "per_subject_denoise_pct": {"attn": {}, "mlp": {}},
        }

        for comp in ("attn", "mlp"):
            dn_sub_mat = np.zeros((n_sub, 12), dtype=np.float64)
            ns_sub_mat = np.zeros((n_sub, 12), dtype=np.float64)
            for li in range(12):
                dn_all = np.concatenate(results_modes[mode]["dn_vecs"][(comp, li)], 0)
                ns_all = np.concatenate(results_modes[mode]["ns_vecs"][(comp, li)], 0)
                for si, sb in enumerate(u_subs):
                    m_sb = pair_subs == sb
                    dn_sub_mat[si, li] = float(dn_all[m_sb].mean())
                    ns_sub_mat[si, li] = float(ns_all[m_sb].mean())

                res_m["denoise_net_mean_pct"][comp].append(float(dn_sub_mat[:, li].mean()))
                res_m["denoise_net_sub_sem_pct"][comp].append(float(_sem(dn_sub_mat[:, li])))
                res_m["denoise_net_pair_sem_pct"][comp].append(float(_sem(dn_all)))
                res_m["noise_net_mean_pct"][comp].append(float(ns_sub_mat[:, li].mean()))
                res_m["noise_net_sub_sem_pct"][comp].append(float(_sem(ns_sub_mat[:, li])))
                res_m["noise_net_pair_sem_pct"][comp].append(float(_sem(ns_all)))

            for si, sb in enumerate(u_subs):
                res_m["per_subject_denoise_pct"][comp][str(sb)] = [float(x) for x in dn_sub_mat[si]]
            sub_curves[(mode, "denoise", comp)] = dn_sub_mat
            sub_curves[(mode, "noise", comp)] = ns_sub_mat

        final_patch[mode] = res_m

    # Exact N = 40 paired block-dissociation statistical tests
    veog_attn_b11 = sub_curves[("veog", "denoise", "attn")][:, 10]  # Block 11 (1-indexed)
    veog_mlp_b11 = sub_curves[("veog", "denoise", "mlp")][:, 10]
    p3_attn_b11 = sub_curves[("p3", "denoise", "attn")][:, 10]
    p3_mlp_max_per_sub = sub_curves[("p3", "denoise", "mlp")].mean(axis=1)
    p3_attn_mean_per_sub = sub_curves[("p3", "denoise", "attn")].mean(axis=1)

    t_b11_veog_attn_vs_0, p_b11_veog_attn_vs_0 = stats.ttest_1samp(veog_attn_b11, 0.0)
    t_b11_veog_attn_vs_mlp, p_b11_veog_attn_vs_mlp = stats.ttest_rel(veog_attn_b11, veog_mlp_b11)
    t_b11_veog_vs_p3_attn, p_b11_veog_vs_p3_attn = stats.ttest_rel(veog_attn_b11, p3_attn_b11)
    # Double dissociation interaction across N=40: (VEOG_Attn_B11 - VEOG_MLP_B11) vs (P3_Attn_B11 - P3_MLP_B11)
    p3_mlp_b11 = sub_curves[("p3", "denoise", "mlp")][:, 10]
    inter_vec = (veog_attn_b11 - veog_mlp_b11) - (p3_attn_b11 - p3_mlp_b11)
    t_inter, p_inter = stats.ttest_1samp(inter_vec, 0.0)

    final_patch["dissociation_stats_n40"] = {
        "veog_attn_block11_mean_pct": float(veog_attn_b11.mean()),
        "veog_attn_block11_sem_pct": float(_sem(veog_attn_b11)),
        "veog_attn_block11_vs_zero_t": float(t_b11_veog_attn_vs_0),
        "veog_attn_block11_vs_zero_p": float(p_b11_veog_attn_vs_0),
        "veog_block11_attn_vs_mlp_paired_t": float(t_b11_veog_attn_vs_mlp),
        "veog_block11_attn_vs_mlp_paired_p": float(p_b11_veog_attn_vs_mlp),
        "block11_attn_veog_vs_p3_paired_t": float(t_b11_veog_vs_p3_attn),
        "block11_attn_veog_vs_p3_paired_p": float(p_b11_veog_vs_p3_attn),
        "block11_double_dissociation_interaction_t": float(t_inter),
        "block11_double_dissociation_interaction_p": float(p_inter),
        "p3_mlp_mean_across_blocks_pct": float(p3_mlp_max_per_sub.mean()),
        "p3_attn_mean_across_blocks_pct": float(p3_attn_mean_per_sub.mean()),
    }
    final_patch["elapsed_s"] = float(time.time() - t0)

    print(
        f"  >> [UB Patching N=40 (800 pairs)] "
        f"P3 MLP Denoise max={max(final_patch['p3']['denoise_net_mean_pct']['mlp']):.2f}% "
        f"(Noise max={max(final_patch['p3']['noise_net_mean_pct']['mlp']):.2f}%), "
        f"P3 Attn Denoise max={max(final_patch['p3']['denoise_net_mean_pct']['attn']):.2f}% | "
        f"VEOG Block 11 Attn={veog_attn_b11.mean():.2f}% ± {_sem(veog_attn_b11):.2f}% "
        f"(vs 0: p={p_b11_veog_attn_vs_0:.3e}; vs VEOG MLP: p={p_b11_veog_attn_vs_mlp:.3e}; vs P3 Attn: p={p_b11_veog_vs_p3_attn:.3e})",
        flush=True,
    )
    return final_patch


# ---------------------------------------------------------------------------
# PART 4: Full N = 40 5-Fold Out-of-Fold 3-Domain Inverse-ICA, Matryoshka SAE,
#         Dynamic Blink Gating, Filter-vs-Pattern Law & Surgical Rank-1 Subtraction
# ---------------------------------------------------------------------------

class MatryoshkaSAE(nn.Module):
    """Matryoshka BatchTopK+AuxK SAE with IID training-calibrated JumpReLU inference (exact match to 01_extract_nodes)."""

    def __init__(self, d_in: int = 768, prefixes: tuple[int, ...] = (256, 1024, 2048), k: int = 32):
        super().__init__()
        self.d_in = d_in
        self.prefixes = prefixes
        self.d_dict = prefixes[-1]
        self.k = k
        self.b_dec = nn.Parameter(torch.zeros(d_in))
        self.W_enc = nn.Parameter(torch.empty(d_in, self.d_dict))
        self.b_enc = nn.Parameter(torch.zeros(self.d_dict))
        self.W_dec = nn.Parameter(torch.empty(self.d_dict, d_in))
        self.register_buffer("jump_theta", torch.tensor(0.0, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.W_enc, a=math.sqrt(5))
        with torch.no_grad():
            self.W_dec.copy_(self.W_enc.T)
            self.normalize_decoder()

    @torch.no_grad()
    def normalize_decoder(self) -> None:
        self.W_dec.div_(self.W_dec.norm(dim=-1, keepdim=True).clamp_min(1e-8))

    def pre_acts(self, x: torch.Tensor, prefix_m: int | None = None) -> torch.Tensor:
        m = prefix_m if prefix_m is not None else self.d_dict
        return F.relu((x - self.b_dec) @ self.W_enc[:, :m] + self.b_enc[:m])

    def encode_batch_topk(self, x: torch.Tensor, prefix_m: int | None = None, k_override: int | None = None) -> torch.Tensor:
        m = prefix_m if prefix_m is not None else self.d_dict
        k_use = k_override if k_override is not None else self.k
        pre = self.pre_acts(x, m)
        total_k = min(pre.numel(), pre.shape[0] * k_use)
        flat = pre.reshape(-1)
        vals, idx = torch.topk(flat, k=total_k, sorted=False)
        z = torch.zeros_like(flat)
        z.scatter_(0, idx, vals)
        return z.reshape_as(pre)

    def encode_jumprelu(self, x: torch.Tensor, prefix_m: int | None = None) -> torch.Tensor:
        pre = self.pre_acts(x, prefix_m)
        mask = (pre > self.jump_theta).to(pre.dtype)
        return pre * mask

    @torch.no_grad()
    def calibrate_jumprelu(self, X_tr: torch.Tensor, target_l0: float = 32.0, n_sample: int = 32768) -> float:
        idx = torch.randperm(len(X_tr), device=X_tr.device)[: min(n_sample, len(X_tr))]
        pre = self.pre_acts(X_tr[idx])
        k_tot = max(1, min(pre.numel() - 1, int(round(pre.shape[0] * target_l0))))
        vals, _ = torch.topk(pre.reshape(-1), k=k_tot, sorted=True)
        theta = float(vals[-1].item())
        self.jump_theta.fill_(theta)
        return theta

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return z @ self.W_dec[: z.shape[-1]] + self.b_dec


def _train_fold_matryoshka_sae(
    tok_tr: np.ndarray,
    tok_te: np.ndarray,
    s_te: np.ndarray,
    seed: int,
    device: torch.device,
) -> tuple[MatryoshkaSAE, dict[str, Any], np.ndarray, np.ndarray]:
    """Train Matryoshka SAE (D=2048) strictly on fold's 32 training subjects and evaluate on 8 held-out subjects."""
    n_tr, n_tok, d = tok_tr.shape
    flat_tr = tok_tr.reshape(-1, d)
    flat_te = tok_te.reshape(-1, d)

    tok_mean = flat_tr.mean(axis=0, dtype=np.float64).astype(np.float32)
    tok_rms = float(np.sqrt(np.mean((flat_tr - tok_mean) ** 2, dtype=np.float64)) + 1e-6)
    X_tr_n = torch.from_numpy(((flat_tr - tok_mean) / tok_rms).astype(np.float32)).to(device)
    X_te_n = torch.from_numpy(((flat_te - tok_mean) / tok_rms).astype(np.float32)).to(device)

    torch.manual_seed(seed)
    sae = MatryoshkaSAE(d_in=d, prefixes=(256, 1024, 2048), k=32).to(device)
    opt = torch.optim.AdamW(sae.parameters(), lr=1.5e-3, weight_decay=1e-5)

    n_samples = len(X_tr_n)
    batch_sz = 2048
    n_steps = 1200
    last_active = torch.zeros(sae.d_dict, dtype=torch.long, device=device)

    sae.train()
    for step in range(1, n_steps + 1):
        idx = torch.randint(0, n_samples, (batch_sz,), device=device)
        xb = X_tr_n[idx]
        loss_m = 0.0
        for m in sae.prefixes:
            z_m = sae.encode_batch_topk(xb, prefix_m=m, k_override=min(32, m // 8))
            xh_m = sae.decode(z_m)
            loss_m = loss_m + F.mse_loss(xh_m, xb)
        loss_m = loss_m / len(sae.prefixes)

        z_full = sae.encode_batch_topk(xb, prefix_m=sae.d_dict, k_override=32)
        active = (z_full > 0).any(dim=0)
        last_active[active] = step
        dead = (step - last_active) > 80
        loss_aux = torch.tensor(0.0, device=device)
        if dead.any():
            resid = (xb - sae.decode(z_full)).detach()
            pre_dead = sae.pre_acts(xb) * dead.to(xb.dtype)
            k_aux = min(64, int(dead.sum().item()))
            if k_aux > 0:
                vals, didx = torch.topk(pre_dead, k=k_aux, dim=-1)
                z_aux = torch.zeros_like(pre_dead)
                z_aux.scatter_(-1, didx, vals)
                loss_aux = F.mse_loss(z_aux @ sae.W_dec, resid)

        loss = loss_m + 0.03125 * loss_aux
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sae.normalize_decoder()

    sae.eval()
    theta = sae.calibrate_jumprelu(X_tr_n, target_l0=32.0)

    with torch.no_grad():
        Z_tr_mean = np.zeros((n_tr, sae.d_dict), dtype=np.float32)
        for i in range(0, n_tr, 64):
            xb = X_tr_n[i * n_tok : min(n_tr, i + 64) * n_tok]
            zb = sae.encode_jumprelu(xb).reshape(-1, n_tok, sae.d_dict).mean(dim=1)
            Z_tr_mean[i : i + 64] = zb.cpu().numpy()

        n_te = len(tok_te)
        Z_te_mean = np.zeros((n_te, sae.d_dict), dtype=np.float32)
        ss_res_tot, ss_tot_tot, l0_sum = 0.0, 0.0, 0.0
        alive_mask = np.zeros(sae.d_dict, dtype=bool)
        te_mu = X_te_n.mean(dim=0, keepdim=True)

        # Also track per-subject held-out R^2 and L0
        per_sub_r2: dict[str, float] = {}
        per_sub_l0: dict[str, float] = {}
        for i in range(0, n_te, 64):
            i1 = min(n_te, i + 64)
            xb = X_te_n[i * n_tok : i1 * n_tok]
            zb = sae.encode_jumprelu(xb)
            xh = sae.decode(zb)
            ss_res_tot += float(((xb - xh) ** 2).sum().item())
            ss_tot_tot += float(((xb - te_mu) ** 2).sum().item())
            l0_sum += float((zb > 0).float().sum().item())
            alive_mask |= (zb > 0).any(dim=0).cpu().numpy()
            Z_te_mean[i:i1] = zb.reshape(i1 - i, n_tok, sae.d_dict).mean(dim=1).cpu().numpy()

        for sb in sorted(np.unique(s_te)):
            tr_idx_sb = np.where(s_te == sb)[0]
            tok_idx = np.concatenate([np.arange(ti * n_tok, (ti + 1) * n_tok) for ti in tr_idx_sb])
            xb_s = X_te_n[torch.from_numpy(tok_idx).long().to(device)]
            zb_s = sae.encode_jumprelu(xb_s)
            xh_s = sae.decode(zb_s)
            mu_s = xb_s.mean(dim=0, keepdim=True)
            r2_s = 1.0 - float(((xb_s - xh_s) ** 2).sum().item()) / max(float(((xb_s - mu_s) ** 2).sum().item()), 1e-12)
            l0_s = float((zb_s > 0).float().sum().item()) / len(xb_s)
            per_sub_r2[str(sb)] = float(r2_s)
            per_sub_l0[str(sb)] = float(l0_s)

    del X_tr_n, X_te_n
    free_memory()
    stats_d = {
        "d_dict": sae.d_dict,
        "jump_theta": theta,
        "tok_mean": tok_mean,
        "tok_rms": tok_rms,
        "fold_heldout_r2": float(1.0 - ss_res_tot / max(ss_tot_tot, 1e-12)),
        "fold_heldout_l0": float(l0_sum / (n_te * n_tok)),
        "fold_alive_count": int(alive_mask.sum()),
        "fold_alive_frac": float(alive_mask.mean()),
        "per_sub_r2": per_sub_r2,
        "per_sub_l0": per_sub_l0,
    }
    return sae, stats_d, Z_tr_mean, Z_te_mean


def _fit_logreg_probe(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    c: float,
    device: torch.device,
) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    mu = X_tr.mean(axis=0, dtype=np.float64).astype(np.float32)
    sd = (X_tr.std(axis=0, dtype=np.float64) + 1e-6).astype(np.float32)
    X_t = torch.from_numpy(((X_tr - mu) / sd).astype(np.float32)).to(device)
    y_t = torch.from_numpy(y_tr.astype(np.float32)).to(device)
    cnt = np.bincount(y_tr.astype(int), minlength=2).astype(np.float64)
    sw = torch.from_numpy(((len(y_tr) / (2.0 * np.maximum(cnt, 1.0)))[y_tr.astype(int)]).astype(np.float32)).to(device)
    w_t, b_t = _torch_exact_l2_logreg_fit(X_t, y_t, sw, c=c, max_iter=120)
    w_np = w_t.cpu().numpy().astype(np.float32)
    b_fl = float(b_t.item())
    del X_t, y_t, sw, w_t, b_t
    return w_np, b_fl, mu, sd


def _apply_linear_probe(X: np.ndarray, w: np.ndarray, b: float, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    return ((X - mu) / sd) @ w + b


def _vec_ws_corr(Z: np.ndarray, target: np.ndarray, subs: np.ndarray) -> np.ndarray:
    valid = np.isfinite(target)
    Zv = within_subject_demean(Z[valid], subs[valid])
    tv = within_subject_demean(target[valid], subs[valid])
    zn = np.linalg.norm(Zv, axis=0)
    tn = float(np.linalg.norm(tv))
    out = np.zeros(Z.shape[1], dtype=np.float64)
    ok = zn > 1e-9
    out[ok] = (Zv[:, ok].T @ tv) / (zn[ok] * max(tn, 1e-12))
    return out


def _within_sub_corr_per_sub(a: np.ndarray, b: np.ndarray, subs: np.ndarray) -> dict[str, float | None]:
    out: dict[str, float | None] = {}
    for sb in sorted(np.unique(subs)):
        m = (subs == sb) & np.isfinite(a) & np.isfinite(b)
        if m.sum() >= 6 and np.std(a[m]) > 1e-12 and np.std(b[m]) > 1e-12:
            out[str(sb)] = float(np.corrcoef(a[m], b[m])[0, 1])
        else:
            out[str(sb)] = None
    return out


def _extract_aligned_epochs(raw: mne.io.BaseRaw, event_times_s: np.ndarray, tmin: float, duration: float, sfreq: float) -> np.ndarray:
    data = raw.get_data()
    n_ch, n_tot = data.shape
    n_win = int(round(duration * sfreq))
    out = np.zeros((len(event_times_s), n_ch, n_win), dtype=np.float32)
    for i, t_ev in enumerate(event_times_s):
        s0 = int(round((float(t_ev) + tmin) * sfreq))
        s1 = s0 + n_win
        if s0 >= 0 and s1 <= n_tot:
            out[i] = data[:, s0:s1]
        else:
            src0, src1 = max(0, s0), min(n_tot, s1)
            dst0 = src0 - s0
            if src1 > src0:
                out[i, :, dst0 : dst0 + (src1 - src0)] = data[:, src0:src1]
    return out


def _compute_bandpower_features_30ch(X_bb_uv: np.ndarray, sfreq: float = 200.0) -> tuple[np.ndarray, np.ndarray]:
    n_tr, n_ch, n_t = X_bb_uv.shape
    n_bands = len(BANDS)
    bp_mean = np.zeros((n_tr, n_ch, n_bands), dtype=np.float32)
    bp_bins = np.zeros((n_tr, n_ch, n_bands, 10), dtype=np.float32)
    for bi, (_bname, f_lo, f_hi) in enumerate(BANDS):
        sos = signal.butter(4, [f_lo, min(f_hi, sfreq / 2.0 - 1.0)], btype="bandpass", fs=sfreq, output="sos")
        xf = signal.sosfiltfilt(sos, X_bb_uv.astype(np.float64), axis=-1)
        pw = xf ** 2
        bp_mean[:, :, bi] = np.log10(np.maximum(pw.mean(axis=-1), 1e-12)).astype(np.float32)
        pw_bin = pw.reshape(n_tr, n_ch, 10, n_t // 10).mean(axis=-1)
        bp_bins[:, :, bi, :] = np.log10(np.maximum(pw_bin, 1e-12)).astype(np.float32)
    return bp_mean, bp_bins


def _band_filter_epochs(X: np.ndarray, flo: float, fhi: float, btype: str = "bandstop", sfreq: float = 200.0) -> np.ndarray:
    n_t = X.shape[-1]
    freqs = np.fft.rfftfreq(n_t, d=1.0 / sfreq)
    Xf = np.fft.rfft(X.astype(np.float64), axis=-1)
    in_b = (freqs >= flo) & (freqs <= fhi)
    if btype == "bandstop":
        Xf[:, :, in_b] = 0.0
    else:
        Xf[:, :, ~in_b] = 0.0
    return np.fft.irfft(Xf, n=n_t, axis=-1).astype(np.float32)


def _phase_scramble_epochs(X: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n_t = X.shape[-1]
    Xf = np.fft.rfft(X.astype(np.float64), axis=-1)
    amp = np.abs(Xf)
    rph = rng.uniform(0.0, 2.0 * np.pi, size=Xf.shape)
    rph[:, :, 0] = np.angle(Xf[:, :, 0])
    if n_t % 2 == 0:
        rph[:, :, -1] = np.angle(Xf[:, :, -1])
    return np.fft.irfft(amp * np.exp(1j * rph), n=n_t, axis=-1).astype(np.float32)


def _proj_out_rank1(X_arr: np.ndarray, tmpl: np.ndarray, demean_trials: bool = False) -> np.ndarray:
    v = tmpl.reshape(-1).astype(np.float64)
    v /= np.linalg.norm(v) + 1e-12
    Xf = X_arr.reshape(len(X_arr), -1).astype(np.float64)
    if demean_trials:
        mu_x = Xf.mean(axis=0, keepdims=True)
        coeff = (Xf - mu_x) @ v
        return (Xf - np.outer(coeff, v)).reshape(X_arr.shape).astype(np.float32)
    return (Xf - np.outer(Xf @ v, v)).reshape(X_arr.shape).astype(np.float32)


def run_part4_n40_5fold_inverse_ica_and_whitebox(recs_p3: list[SubjectRecording]) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    print("\n" + "=" * 78)
    print("PART 4: FULL N = 40 5-FOLD OUT-OF-FOLD 3-DOMAIN INVERSE-ICA, SAE, BLINK GATING & SURGICAL SUBTRACTION")
    print("=" * 78, flush=True)

    t0 = time.time()
    device = get_device()
    ch_names = list(recs_p3[0].ch_names)
    tfr_ch_idx = [ch_names.index(c) for c in TFR_CHANNELS]
    sfreq = 200.0
    freqs = np.linspace(2.0, 56.0, 55)
    n_cycles = np.clip(freqs * 0.35, 2.0, 8.0)
    times_erp_ms = (np.arange(240) / sfreq - 0.2) * 1000.0  # -200..1000 ms (240 samples)
    times_fm_ms = (np.arange(200) / sfreq) * 1000.0         # 0..1000 ms (200 samples)
    bl_mask_240 = times_erp_ms < 0.0
    bl_mask_tfr = (times_erp_ms >= -180.0) & (times_erp_ms <= -40.0)

    # 1. Extract trial behavior & confounds across all N = 40 subjects (8,000 trials)
    beh = _extract_p3_trial_behavior_and_confounds(recs_p3)
    veog_bids, _ = extract_eog_ptp_from_bids(recs_p3, task="P3", tmin=0.0, duration=1.0)
    rt_all = beh["rt_ms"].astype(np.float64)
    alpha_all = beh["tonic_alpha_log"].astype(np.float64)

    # 2. Extract aligned canonical mastoid-referenced ERP (-200..1000 ms, 0.1-30 Hz), broadband (0.1-75 Hz),
    #    30-ch bandpowers, and FM inputs across all N = 40 subjects.
    #    Note: To keep peak RAM low alongside sibling subagents, we compute Morlet ERSP & ITPC per subject
    #    on the fly during the N=40 3-domain Haufe step rather than holding an 8000x11x55x240 complex tensor in RAM!
    print("  [Step 4.1] Extracting aligned ERP, broadband bandpowers & FM inputs across N = 40...", flush=True)
    erp_full_l, bb_01_l = [], []
    ub_x_l, reve_x_l, cbra_x_l = [], [], []
    pos_ub_l, pos_reve_l = [], []
    y_l, sub_l = [], []

    for r in recs_p3:
        raw_ref = r.raw_eeg.copy().resample(sfreq, verbose=False)
        raw_ref.set_eeg_reference(["P9", "P10"], projection=False, verbose=False)

        raw_30 = raw_ref.copy().filter(0.1, 30.0, verbose=False)
        ep_erp = _extract_aligned_epochs(raw_30, r.event_times_s, tmin=-0.2, duration=1.2, sfreq=sfreq) * 1e6
        ep_erp -= ep_erp[:, :, bl_mask_240].mean(axis=-1, keepdims=True)
        erp_full_l.append(ep_erp)

        raw_bb = raw_ref.copy().filter(0.1, 75.0, verbose=False)
        ep_bb_01 = _extract_aligned_epochs(raw_bb, r.event_times_s, tmin=0.0, duration=1.0, sfreq=sfreq) * 1e6
        bb_01_l.append(ep_bb_01)

        X_ub, ys, _ = _preprocess_recording_for_spec(r, FM_SPECS["ub_base"], tmin=0.0, duration=1.0)
        X_rv, _, _ = _preprocess_recording_for_spec(r, FM_SPECS["reve_large"], tmin=0.0, duration=1.0)
        X_cb, _, _ = _preprocess_recording_for_spec(r, FM_SPECS["cbramod"], tmin=0.0, duration=1.0)
        ub_x_l.append(X_ub)
        reve_x_l.append(X_rv)
        cbra_x_l.append(X_cb)

        pos_u = r.mni_pos.astype(np.float32)
        pos_r = _resolve_reve_positions(r.ch_names, r.mni_pos)
        pos_ub_l.append(np.repeat(pos_u[None, :, :], len(ys), axis=0))
        pos_reve_l.append(np.repeat(pos_r[None, :, :], len(ys), axis=0))
        y_l.append(ys)
        sub_l.append(np.full(len(ys), r.subject_id, dtype=object))

    erp_full_all = np.concatenate(erp_full_l, 0).astype(np.float32)  # (8000, 30, 240)
    erp_01_all = erp_full_all[:, :, 40:240]                          # (8000, 30, 200)
    bb_01_all = np.concatenate(bb_01_l, 0).astype(np.float32)        # (8000, 30, 200)
    X_ub_all = np.concatenate(ub_x_l, 0).astype(np.float32)
    X_reve_all = np.concatenate(reve_x_l, 0).astype(np.float32)
    X_cbra_all = np.concatenate(cbra_x_l, 0).astype(np.float32)
    pos_ub_all = np.concatenate(pos_ub_l, 0).astype(np.float32)
    pos_reve_all = np.concatenate(pos_reve_l, 0).astype(np.float32)
    y_all = np.concatenate(y_l, 0).astype(np.int64)
    s_all = np.concatenate(sub_l, 0)
    n_total = len(y_all)
    del erp_full_l, bb_01_l, ub_x_l, reve_x_l, cbra_x_l, pos_ub_l, pos_reve_l
    free_memory()

    bp_mean_all, bp_bins_all = _compute_bandpower_features_30ch(bb_01_all, sfreq=sfreq)
    del bb_01_all
    free_memory()

    pz_idx = ch_names.index("Pz")
    win_p3_01 = (times_fm_ms >= 300.0) & (times_fm_ms <= 600.0)
    pz_p300_all = erp_01_all[:, pz_idx, :][:, win_p3_01].mean(axis=1)

    gkf = GroupKFold(n_splits=5)
    folds = list(gkf.split(erp_01_all, y_all, groups=s_all))

    # 3. Canonical MVPA: 5-fold cross-participant probes, causal band-stop & leak-free Rank-1 Haufe subtraction
    print("  [Step 4.2] Fitting 5-Fold Canonical MVPA probes, band-stop & surgical subtraction...", flush=True)
    oof_mvpa_z = np.zeros(n_total, dtype=np.float32)
    tr_probes_mvpa: list[dict[str, Any]] = []
    mvpa_bs_z = {b: np.zeros(n_total, dtype=np.float32) for b, _, _ in BANDS}
    mvpa_sub1_z = np.zeros(n_total, dtype=np.float32)
    mvpa_noerp_z = np.zeros(n_total, dtype=np.float32)
    mvpa_spec_null_z = np.zeros((15, n_total), dtype=np.float32)

    for fi, (tr_idx, te_idx) in enumerate(folds):
        w_m, b_m, mu_m, sd_m = _fit_logreg_probe(
            erp_01_all[tr_idx].reshape(len(tr_idx), -1), y_all[tr_idx], c=0.005, device=device
        )
        tr_probes_mvpa.append({"w": w_m, "b": b_m, "mu": mu_m, "sd": sd_m})
        z_tr_m = _apply_linear_probe(erp_01_all[tr_idx].reshape(len(tr_idx), -1), w_m, b_m, mu_m, sd_m)
        oof_mvpa_z[te_idx] = _apply_linear_probe(erp_01_all[te_idx].reshape(len(te_idx), -1), w_m, b_m, mu_m, sd_m)

        for bname, flo, fhi in BANDS:
            X_bs = _band_filter_epochs(erp_01_all[te_idx], flo, fhi, "bandstop")
            mvpa_bs_z[bname][te_idx] = _apply_linear_probe(X_bs.reshape(len(te_idx), -1), w_m, b_m, mu_m, sd_m)

        # Leak-free training-fold Haufe template for MVPA
        z_mv_ws = within_subject_demean(z_tr_m.astype(np.float64), s_all[tr_idx])
        z_mv_ws /= z_mv_ws.std() + 1e-12
        X_mv_ws = within_subject_demean(erp_01_all[tr_idx].reshape(len(tr_idx), -1), s_all[tr_idx]).reshape(erp_01_all[tr_idx].shape)
        haufe_mv_tr = (np.tensordot(z_mv_ws, X_mv_ws, axes=([0], [0])) / len(z_mv_ws)).astype(np.float32)

        X_sub1 = _proj_out_rank1(erp_01_all[te_idx], haufe_mv_tr, demean_trials=False)
        mvpa_sub1_z[te_idx] = _apply_linear_probe(X_sub1.reshape(len(te_idx), -1), w_m, b_m, mu_m, sd_m)
        X_noerp = _band_filter_epochs(erp_01_all[te_idx], 0.5, 6.0, "bandstop")
        mvpa_noerp_z[te_idx] = _apply_linear_probe(X_noerp.reshape(len(te_idx), -1), w_m, b_m, mu_m, sd_m)
        for sk in range(15):
            v_sp = _phase_scramble_epochs(haufe_mv_tr[None, :, :], seed=600 + sk)[0]
            X_sp = _proj_out_rank1(erp_01_all[te_idx], v_sp, demean_trials=True)
            mvpa_spec_null_z[sk, te_idx] = _apply_linear_probe(X_sp.reshape(len(te_idx), -1), w_m, b_m, mu_m, sd_m)

    # 4. Universal-Brain: Extract tokens once (bs=32), fit 5-fold probes, 5-fold Matryoshka SAE (zero test peeking!),
    #    exact out-of-fold input gradients (all 8,000 trials), 5-band causal band-stop, & leak-free Rank-1 Haufe subtraction!
    print("  [Step 4.3] Extracting Universal-Brain tokens, 5-Fold SAE, autograd gradients & surgical subtraction...", flush=True)
    ub, _ = _build_fm_model("ub_base", n_chans=30, n_times=200, device=device)
    ub.eval()
    for p in ub.parameters():
        p.requires_grad_(False)

    ub_toks = np.zeros((n_total, 60, 768), dtype=np.float32)
    with torch.no_grad():
        for i in range(0, n_total, 32):
            xb = torch.from_numpy(X_ub_all[i : i + 32]).to(device)
            pb = torch.from_numpy(pos_ub_all[i : i + 32]).to(device)
            ub_toks[i : i + 32] = ub(x=xb, channel_positions=pb).float().cpu().numpy()
    free_memory()

    ub_flat = ub_toks.reshape(n_total, -1)
    oof_ub_z = np.zeros(n_total, dtype=np.float32)
    oof_sae_blink_z = np.zeros(n_total, dtype=np.float32)
    oof_sae_alpha_z = np.zeros(n_total, dtype=np.float32)
    oof_sae_p300_z = np.zeros(n_total, dtype=np.float32)
    grads_ub_oof = np.zeros_like(X_ub_all, dtype=np.float32)

    ub_bs_z = {b: np.zeros(n_total, dtype=np.float32) for b, _, _ in BANDS}
    ub_sub1_z = np.zeros(n_total, dtype=np.float32)
    ub_sub1_dm_z = np.zeros(n_total, dtype=np.float32)
    ub_noerp_z = np.zeros(n_total, dtype=np.float32)
    ub_spec_null_z = np.zeros((15, n_total), dtype=np.float32)
    ub_rand_null_z = np.zeros((15, n_total), dtype=np.float32)

    sae_fold_meta: list[dict[str, Any]] = []
    sae_per_sub_r2: dict[str, float] = {}
    sae_per_sub_l0: dict[str, float] = {}

    # Also store per-fold training node values for strict out-of-sample variance decomposition per fold!
    fold_train_nodes: list[dict[str, np.ndarray]] = []
    haufe_tr_te_cosines: list[float] = []

    for fi, (tr_idx, te_idx) in enumerate(folds):
        f_t0 = time.time()
        # 4a. Out-of-fold UB P300 probe
        w_u, b_u, mu_u, sd_u = _fit_logreg_probe(ub_flat[tr_idx], y_all[tr_idx], c=0.01, device=device)
        ub_tr_z = _apply_linear_probe(ub_flat[tr_idx], w_u, b_u, mu_u, sd_u)
        oof_ub_z[te_idx] = _apply_linear_probe(ub_flat[te_idx], w_u, b_u, mu_u, sd_u)

        # 4b. Matryoshka SAE (D=2048) fit strictly on this fold's 32 training subjects
        sae, sae_st, Z_sae_tr, Z_sae_te = _train_fold_matryoshka_sae(
            ub_toks[tr_idx], ub_toks[te_idx], s_all[te_idx], seed=42 + fi, device=device
        )
        sae_per_sub_r2.update(sae_st["per_sub_r2"])
        sae_per_sub_l0.update(sae_st["per_sub_l0"])

        # Select top VEOG Blink, Posterior Alpha, and P300 latents strictly on training fold!
        tr_r_p3 = _vec_ws_corr(Z_sae_tr, y_all[tr_idx].astype(np.float64), s_all[tr_idx])
        tr_r_pz = _vec_ws_corr(Z_sae_tr, pz_p300_all[tr_idx], s_all[tr_idx])
        tr_r_veog = _vec_ws_corr(Z_sae_tr, veog_bids[tr_idx], s_all[tr_idx])
        tr_r_alpha = _vec_ws_corr(Z_sae_tr, alpha_all[tr_idx], s_all[tr_idx])
        tr_fire = (Z_sae_tr > 0).mean(axis=0)
        eligible = tr_fire > 0.05

        # Align latent sign on training fold (JumpReLU activations are >=0; selecting max |r| with sign alignment if negative)
        veog_abs_score = np.where(eligible, np.abs(tr_r_veog), -1e9)
        idx_veog = int(np.argmax(veog_abs_score))
        sgn_veog = 1.0 if tr_r_veog[idx_veog] >= 0.0 else -1.0

        alp_mask = eligible & (np.abs(tr_r_veog) < 0.08)
        alp_abs_score = np.where(alp_mask, np.abs(tr_r_alpha), -1e9)
        idx_alpha = int(np.argmax(alp_abs_score))
        sgn_alpha = 1.0 if tr_r_alpha[idx_alpha] >= 0.0 else -1.0

        p3_mask = eligible & (np.abs(tr_r_veog) < 0.08) & (tr_r_p3 > 0) & (tr_r_pz > 0)
        p3_score = np.where(p3_mask, tr_r_p3 + 0.5 * tr_r_pz, -1e9)
        idx_p300 = int(np.argmax(p3_score))

        # Within-fold z-score standardize selected SAE latents using TRAINING fold mean & SD so out-of-fold
        # concatenation across 5 independent SAE dictionaries is scale-consistent and zero-leakage!
        def _align_and_scale_fold(z_tr_1d: np.ndarray, z_te_1d: np.ndarray, sgn: float) -> tuple[np.ndarray, np.ndarray]:
            zt_tr = sgn * z_tr_1d.astype(np.float64)
            zt_te = sgn * z_te_1d.astype(np.float64)
            m_tr = float(zt_tr.mean())
            s_tr = float(zt_tr.std() + 1e-8)
            return ((zt_tr - m_tr) / s_tr).astype(np.float32), ((zt_te - m_tr) / s_tr).astype(np.float32)

        sae_bl_tr, sae_bl_te = _align_and_scale_fold(Z_sae_tr[:, idx_veog], Z_sae_te[:, idx_veog], sgn_veog)
        sae_al_tr, sae_al_te = _align_and_scale_fold(Z_sae_tr[:, idx_alpha], Z_sae_te[:, idx_alpha], sgn_alpha)
        sae_p3_tr, sae_p3_te = _align_and_scale_fold(Z_sae_tr[:, idx_p300], Z_sae_te[:, idx_p300], 1.0)

        oof_sae_blink_z[te_idx] = sae_bl_te
        oof_sae_alpha_z[te_idx] = sae_al_te
        oof_sae_p300_z[te_idx] = sae_p3_te

        sae_fold_meta.append({
            "fold": fi + 1,
            "heldout_r2": sae_st["fold_heldout_r2"],
            "heldout_l0": sae_st["fold_heldout_l0"],
            "alive_count": sae_st["fold_alive_count"],
            "alive_frac": sae_st["fold_alive_frac"],
            "veog_latent_idx": idx_veog,
            "veog_train_r": float(sgn_veog * tr_r_veog[idx_veog]),
            "alpha_latent_idx": idx_alpha,
            "alpha_train_r": float(sgn_alpha * tr_r_alpha[idx_alpha]),
            "p300_latent_idx": idx_p300,
            "p300_train_r": float(tr_r_p3[idx_p300]),
        })

        mv_p = tr_probes_mvpa[fi]
        mv_tr_z = _apply_linear_probe(erp_01_all[tr_idx].reshape(len(tr_idx), -1), mv_p["w"], mv_p["b"], mv_p["mu"], mv_p["sd"])
        fold_train_nodes.append({
            "mvpa_p3": mv_tr_z,
            "ub_p3": ub_tr_z,
            "sae_veog": sae_bl_tr,
            "sae_alpha": sae_al_tr,
            "sae_p300": sae_p3_tr,
        })
        del sae, Z_sae_tr, Z_sae_te
        free_memory()

        # 4c. Exact out-of-fold Input Gradients for held-out subjects in this fold (bs=32)
        w_t = torch.from_numpy(w_u).to(device)
        b_t = float(b_u)
        mu_t = torch.from_numpy(mu_u).to(device)
        sd_t = torch.from_numpy(sd_u).to(device)

        def _ub_fold_logits_t(xb: torch.Tensor, pb: torch.Tensor) -> torch.Tensor:
            toks = ub(x=xb, channel_positions=pb).float().reshape(xb.shape[0], -1)
            return ((toks - mu_t) / sd_t) @ w_t + b_t

        @torch.no_grad()
        def _ub_fold_logits_np(X_arr: np.ndarray, P_arr: np.ndarray) -> np.ndarray:
            out_s = np.zeros(len(X_arr), dtype=np.float32)
            for b0 in range(0, len(X_arr), 32):
                xb = torch.from_numpy(X_arr[b0 : b0 + 32]).to(device)
                pb = torch.from_numpy(P_arr[b0 : b0 + 32]).to(device)
                out_s[b0 : b0 + 32] = _ub_fold_logits_t(xb, pb).cpu().numpy()
            return out_s

        X_te_u = X_ub_all[te_idx]
        P_te_u = pos_ub_all[te_idx]
        g_te = np.zeros_like(X_te_u, dtype=np.float32)
        for b0 in range(0, len(X_te_u), 24):
            xb = torch.from_numpy(X_te_u[b0 : b0 + 24]).to(device).requires_grad_(True)
            pb = torch.from_numpy(P_te_u[b0 : b0 + 24]).to(device)
            z_b = _ub_fold_logits_t(xb, pb)
            g_b = torch.autograd.grad(z_b.sum(), xb)[0]
            g_te[b0 : b0 + 24] = g_b.detach().float().cpu().numpy()
        grads_ub_oof[te_idx] = g_te
        del g_te
        free_memory()

        # 4d. 5-Band Causal Band-Stop on held-out subjects using this fold's probe
        for bname, flo, fhi in BANDS:
            X_bs = _band_filter_epochs(X_te_u, flo, fhi, "bandstop")
            ub_bs_z[bname][te_idx] = _ub_fold_logits_np(X_bs, P_te_u)

        # 4e. Leak-Free Out-of-Fold Rank-1 Haufe Surgical Subtraction (fit strictly on 32 training subjects!)
        z_tr_ws = within_subject_demean(ub_tr_z.astype(np.float64), s_all[tr_idx])
        z_tr_ws /= z_tr_ws.std() + 1e-12
        X_tr_ws = within_subject_demean(X_ub_all[tr_idx].reshape(len(tr_idx), -1), s_all[tr_idx]).reshape(X_ub_all[tr_idx].shape)
        haufe_ub_tr = (np.tensordot(z_tr_ws, X_tr_ws, axes=([0], [0])) / len(z_tr_ws)).astype(np.float32)

        # Also check train-vs-test Haufe cosine similarity per fold
        z_te_ws = within_subject_demean(oof_ub_z[te_idx].astype(np.float64), s_all[te_idx])
        z_te_ws /= z_te_ws.std() + 1e-12
        X_te_ws = within_subject_demean(X_te_u.reshape(len(te_idx), -1), s_all[te_idx]).reshape(X_te_u.shape)
        haufe_ub_te = (np.tensordot(z_te_ws, X_te_ws, axes=([0], [0])) / len(z_te_ws)).astype(np.float32)
        cos_f = float(np.dot(haufe_ub_tr.ravel(), haufe_ub_te.ravel()) / (np.linalg.norm(haufe_ub_tr) * np.linalg.norm(haufe_ub_te) + 1e-12))
        haufe_tr_te_cosines.append(cos_f)

        u_haufe = (haufe_ub_tr / (math.sqrt(float(np.mean(haufe_ub_tr ** 2))) + 1e-12)).astype(np.float32)
        ub_sub1_z[te_idx] = _ub_fold_logits_np(_proj_out_rank1(X_te_u, u_haufe, demean_trials=False), P_te_u)
        ub_sub1_dm_z[te_idx] = _ub_fold_logits_np(_proj_out_rank1(X_te_u, u_haufe, demean_trials=True), P_te_u)
        ub_noerp_z[te_idx] = _ub_fold_logits_np(_band_filter_epochs(X_te_u, 0.5, 6.0, "bandstop"), P_te_u)

        for sk in range(15):
            rk_rng = np.random.default_rng(500 + sk)
            v_rand = rk_rng.standard_normal((30, 200)).astype(np.float32)
            ub_rand_null_z[sk, te_idx] = _ub_fold_logits_np(_proj_out_rank1(X_te_u, v_rand, demean_trials=True), P_te_u)

            v_spec = _phase_scramble_epochs(u_haufe[None, :, :], seed=600 + sk)[0]
            ub_spec_null_z[sk, te_idx] = _ub_fold_logits_np(_proj_out_rank1(X_te_u, v_spec, demean_trials=True), P_te_u)

        del w_t, mu_t, sd_t
        free_memory()
        print(
            f"    [UB Fold {fi + 1}/5] ({time.time() - f_t0:.1f}s) SAE R²={sae_st['fold_heldout_r2']:.4f}, L0={sae_st['fold_heldout_l0']:.2f} | "
            f"Train-Test Haufe cos={cos_f:+.3f}",
            flush=True,
        )

    del ub, ub_toks, ub_flat, X_ub_all, pos_ub_all
    free_memory()

    # 5. REVE-Large: Extract tokens (bs=24), fit 5-fold P3 probes + 5-band causal band-stop
    print("  [Step 4.4] Extracting REVE-Large tokens, 5-Fold probes & causal band-stop...", flush=True)
    reve, _ = _build_fm_model("reve_large", n_chans=30, n_times=200, device=device)
    reve.eval()
    reve_flat = np.zeros((n_total, 30 * 1216), dtype=np.float32)
    actual_reve_dim = None
    with torch.no_grad():
        for i in range(0, n_total, 24):
            xb = torch.from_numpy(X_reve_all[i : i + 24]).to(device)
            pb = torch.from_numpy(pos_reve_all[i : i + 24]).to(device)
            out_r = reve(xb, pos=pb, return_features=True)["features"].reshape(xb.shape[0], -1).float().cpu().numpy()
            if actual_reve_dim is None:
                actual_reve_dim = out_r.shape[1]
                if actual_reve_dim != reve_flat.shape[1]:
                    reve_flat = np.zeros((n_total, actual_reve_dim), dtype=np.float32)
            reve_flat[i : i + 24] = out_r
    free_memory()

    oof_reve_z = np.zeros(n_total, dtype=np.float32)
    reve_bs_z = {b: np.zeros(n_total, dtype=np.float32) for b, _, _ in BANDS}
    for fi, (tr_idx, te_idx) in enumerate(folds):
        w_r, b_r, mu_r, sd_r = _fit_logreg_probe(reve_flat[tr_idx], y_all[tr_idx], c=0.01, device=device)
        rv_tr_z = _apply_linear_probe(reve_flat[tr_idx], w_r, b_r, mu_r, sd_r)
        oof_reve_z[te_idx] = _apply_linear_probe(reve_flat[te_idx], w_r, b_r, mu_r, sd_r)
        fold_train_nodes[fi]["reve_p3"] = rv_tr_z

        wr_t, mur_t, sdr_t = torch.from_numpy(w_r).to(device), torch.from_numpy(mu_r).to(device), torch.from_numpy(sd_r).to(device)
        br_f = float(b_r)
        X_te_r = X_reve_all[te_idx]
        P_te_r = pos_reve_all[te_idx]
        with torch.no_grad():
            for bname, flo, fhi in BANDS:
                X_bs = _band_filter_epochs(X_te_r, flo, fhi, "bandstop")
                sc_b = np.zeros(len(X_bs), dtype=np.float32)
                for b0 in range(0, len(X_bs), 24):
                    xb = torch.from_numpy(X_bs[b0 : b0 + 24]).to(device)
                    pb = torch.from_numpy(P_te_r[b0 : b0 + 24]).to(device)
                    tk = reve(xb, pos=pb, return_features=True)["features"].float().reshape(xb.shape[0], -1)
                    sc_b[b0 : b0 + 24] = (((tk - mur_t) / sdr_t) @ wr_t + br_f).cpu().numpy()
                reve_bs_z[bname][te_idx] = sc_b
        del wr_t, mur_t, sdr_t
        free_memory()

    del reve, reve_flat, X_reve_all, pos_reve_all
    free_memory()

    # 6. CBraMod: Extract tokens (bs=32), fit 5-fold P3 probes + 5-band causal band-stop
    print("  [Step 4.5] Extracting CBraMod tokens, 5-Fold probes & causal band-stop...", flush=True)
    cbra, _ = _build_fm_model("cbramod", n_chans=30, n_times=200, device=device)
    cbra.eval()
    cbra_flat = np.zeros((n_total, 30 * 200), dtype=np.float32)
    with torch.no_grad():
        for i in range(0, n_total, 32):
            xb = torch.from_numpy(X_cbra_all[i : i + 32]).to(device)
            out_c = cbra(xb, return_features=True)
            if isinstance(out_c, dict):
                out_c = out_c["features"]
            cbra_flat[i : i + 32] = out_c.reshape(xb.shape[0], -1).float().cpu().numpy()
    free_memory()

    oof_cbra_z = np.zeros(n_total, dtype=np.float32)
    cbra_bs_z = {b: np.zeros(n_total, dtype=np.float32) for b, _, _ in BANDS}
    for fi, (tr_idx, te_idx) in enumerate(folds):
        w_c, b_c, mu_c, sd_c = _fit_logreg_probe(cbra_flat[tr_idx], y_all[tr_idx], c=0.01, device=device)
        cb_tr_z = _apply_linear_probe(cbra_flat[tr_idx], w_c, b_c, mu_c, sd_c)
        oof_cbra_z[te_idx] = _apply_linear_probe(cbra_flat[te_idx], w_c, b_c, mu_c, sd_c)
        fold_train_nodes[fi]["cbramod_p3"] = cb_tr_z

        wc_t, muc_t, sdc_t = torch.from_numpy(w_c).to(device), torch.from_numpy(mu_c).to(device), torch.from_numpy(sd_c).to(device)
        bc_f = float(b_c)
        X_te_c = X_cbra_all[te_idx]
        with torch.no_grad():
            for bname, flo, fhi in BANDS:
                X_bs = _band_filter_epochs(X_te_c, flo, fhi, "bandstop")
                sc_b = np.zeros(len(X_bs), dtype=np.float32)
                for b0 in range(0, len(X_bs), 32):
                    xb = torch.from_numpy(X_bs[b0 : b0 + 32]).to(device)
                    ft = cbra(xb, return_features=True)
                    if isinstance(ft, dict):
                        ft = ft["features"]
                    tk = ft.float().reshape(xb.shape[0], -1)
                    sc_b[b0 : b0 + 32] = (((tk - muc_t) / sdc_t) @ wc_t + bc_f).cpu().numpy()
                cbra_bs_z[bname][te_idx] = sc_b
        del wc_t, muc_t, sdc_t
        free_memory()

    del cbra, cbra_flat, X_cbra_all
    free_memory()

    # 7. Compute N = 40 3-Domain Haufe Forward Back-Projections (streaming Morlet TFR per subject so RAM stays < 2 GB!)
    print("  [Step 4.6] Computing N = 40 3-Domain Haufe Forward Projections (Time uV/SD, Morlet ERSP dB/SD, 30-ch Topomaps)...", flush=True)
    u_subs = sorted(np.unique(s_all))
    n_sub = len(u_subs)

    oof_nodes = {
        "ub_p3": oof_ub_z,
        "mvpa_p3": oof_mvpa_z,
        "sae_veog": oof_sae_blink_z,
        "sae_alpha": oof_sae_alpha_z,
        "sae_p300": oof_sae_p300_z,
        "reve_p3": oof_reve_z,
        "cbramod_p3": oof_cbra_z,
    }
    proj_target_keys = ["ub_p3", "mvpa_p3", "sae_veog", "sae_alpha"]
    volt_sub_dict = {k: np.zeros((n_sub, 30, 240), dtype=np.float64) for k in proj_target_keys}
    ersp_sub_dict = {k: np.zeros((n_sub, len(TFR_CHANNELS), len(freqs), 240), dtype=np.float64) for k in proj_target_keys}
    itpc_sub_dict = {k: np.zeros((n_sub, len(TFR_CHANNELS), len(freqs), 240), dtype=np.float64) for k in proj_target_keys}
    bp30_sub_dict = {k: np.zeros((n_sub, 30, len(BANDS)), dtype=np.float64) for k in proj_target_keys}

    rec_by_id = {r.subject_id: r for r in recs_p3}
    for si, sb in enumerate(u_subs):
        m = s_all == sb
        r = rec_by_id[str(sb)]
        raw_ref = r.raw_eeg.copy().resample(sfreq, verbose=False)
        raw_ref.set_eeg_reference(["P9", "P10"], projection=False, verbose=False)
        raw_bb = raw_ref.copy().filter(0.1, 75.0, verbose=False)
        ep_pad = _extract_aligned_epochs(raw_bb, r.event_times_s, tmin=-0.6, duration=2.0, sfreq=sfreq) * 1e6
        sub_pad = ep_pad[:, tfr_ch_idx, :].astype(np.float64)
        tfr_c = mne.time_frequency.tfr_array_morlet(
            sub_pad, sfreq=sfreq, freqs=freqs, n_cycles=n_cycles, output="complex", verbose=False
        )[:, :, :, 80:320]  # -200..1000 ms (240 samples)
        pwr = np.abs(tfr_c) ** 2
        bl_pow = np.maximum(pwr[:, :, :, bl_mask_tfr].mean(axis=(0, 3), keepdims=True), 1e-24)
        ersp_db = 10.0 * np.log10(np.maximum(pwr, 1e-24) / bl_pow)
        unit_ph = tfr_c / np.maximum(np.abs(tfr_c), 1e-18)

        Xs = erp_full_all[m].astype(np.float64)
        Xs = Xs - Xs.mean(axis=0, keepdims=True)
        Es = ersp_db - ersp_db.mean(axis=0, keepdims=True)
        Bs = bp_mean_all[m].astype(np.float64) * 10.0
        Bs = Bs - Bs.mean(axis=0, keepdims=True)

        for nk in proj_target_keys:
            zs = oof_nodes[nk][m].astype(np.float64)
            zs = (zs - zs.mean()) / (zs.std() + 1e-12)
            n_m = len(zs)
            volt_sub_dict[nk][si] = np.tensordot(zs, Xs, axes=([0], [0])) / n_m
            ersp_sub_dict[nk][si] = np.tensordot(zs, Es, axes=([0], [0])) / n_m
            bp30_sub_dict[nk][si] = np.tensordot(zs, Bs, axes=([0], [0])) / n_m

            k_q = max(10, n_m // 4)
            order = np.argsort(zs)
            itpc_hi = np.abs(unit_ph[order[-k_q:]].mean(axis=0))
            itpc_lo = np.abs(unit_ph[order[:k_q]].mean(axis=0))
            itpc_sub_dict[nk][si] = itpc_hi - itpc_lo

        del raw_ref, raw_bb, ep_pad, sub_pad, tfr_c, pwr, ersp_db, unit_ph

    npz_arrays: dict[str, np.ndarray] = {
        "ch_names": np.asarray(ch_names),
        "tfr_ch_names": np.asarray(TFR_CHANNELS),
        "times_erp_ms": times_erp_ms.astype(np.float32),
        "times_fm_ms": times_fm_ms.astype(np.float32),
        "freqs_hz": freqs.astype(np.float32),
    }

    haufe_3domain_metrics: dict[str, Any] = {}
    win_p3_240 = (times_erp_ms >= 300.0) & (times_erp_ms <= 600.0)
    pre_m_240 = times_erp_ms < 0.0
    post_m_240 = times_erp_ms >= 0.0
    fft_f = np.fft.rfftfreq(200, d=1.0 / sfreq)

    for nk in proj_target_keys:
        v_sub = volt_sub_dict[nk]
        e_sub = ersp_sub_dict[nk]
        i_sub = itpc_sub_dict[nk]
        b_sub = bp30_sub_dict[nk]

        v_mean = v_sub.mean(axis=0)
        v_sem = _sem(v_sub, axis=0)
        e_mean = e_sub.mean(axis=0)
        e_sem = _sem(e_sub, axis=0)
        i_mean = i_sub.mean(axis=0)
        b_mean = b_sub.mean(axis=0)
        b_sem = _sem(b_sub, axis=0)

        npz_arrays[f"haufe_{nk}_volt_mean"] = v_mean.astype(np.float32)
        npz_arrays[f"haufe_{nk}_volt_sem"] = np.asarray(v_sem, dtype=np.float32)
        npz_arrays[f"haufe_{nk}_ersp_mean"] = e_mean.astype(np.float32)
        npz_arrays[f"haufe_{nk}_ersp_sem"] = np.asarray(e_sem, dtype=np.float32)
        npz_arrays[f"haufe_{nk}_itpc_mean"] = i_mean.astype(np.float32)
        npz_arrays[f"haufe_{nk}_bp30_mean"] = b_mean.astype(np.float32)
        npz_arrays[f"haufe_{nk}_bp30_sem"] = np.asarray(b_sem, dtype=np.float32)
        npz_arrays[f"haufe_{nk}_topo_evoked_300_600"] = v_mean[:, win_p3_240].mean(axis=1).astype(np.float32)
        npz_arrays[f"haufe_{nk}_topo_evoked_0_1000"] = v_mean[:, post_m_240].mean(axis=1).astype(np.float32)

        pre_rms = float(np.sqrt(np.mean(v_mean[:, pre_m_240] ** 2)))
        post_rms = float(np.sqrt(np.mean(v_mean[:, post_m_240] ** 2)))

        v_post = v_sub[:, :, post_m_240].reshape(n_sub, -1)
        loso_cos = []
        for si in range(n_sub):
            other = np.delete(v_post, si, axis=0).mean(axis=0)
            denom = float(np.linalg.norm(v_post[si]) * np.linalg.norm(other))
            if denom > 1e-12:
                loso_cos.append(float(np.dot(v_post[si], other) / denom))

        v_01 = v_mean[:, post_m_240]
        psd_v = np.mean(np.abs(np.fft.rfft(v_01, axis=-1)) ** 2, axis=0)
        tot_psd = float(np.sum(psd_v[fft_f >= 0.5]) + 1e-12)
        evoked_band_frac = {bname: float(np.sum(psd_v[(fft_f >= flo) & (fft_f < fhi)]) / tot_psd) for bname, flo, fhi in BANDS}
        bp_abs = np.sqrt(np.mean(b_mean ** 2, axis=0))
        induced_band_frac = {BANDS[bi][0]: float(bp_abs[bi] / (bp_abs.sum() + 1e-12)) for bi in range(len(BANDS))}

        pz_sub_300_600 = v_sub[:, pz_idx, :][:, win_p3_240].mean(axis=1)
        fp1_idx = ch_names.index("Fp1")
        oz_idx = ch_names.index("Oz")

        haufe_3domain_metrics[nk] = {
            "n_subjects": n_sub,
            "pre_stim_rms_uv": pre_rms,
            "post_stim_rms_uv": post_rms,
            "post_to_pre_snr": float(post_rms / max(pre_rms, 1e-8)),
            "cross_subject_loso_cosine": float(np.mean(loso_cos)),
            "pz_300_600_uv_mean": float(pz_sub_300_600.mean()),
            "pz_300_600_uv_sem": float(_sem(pz_sub_300_600)),
            "fp1_peak_uv": float(v_mean[fp1_idx].max()),
            "oz_max_abs_uv": float(np.max(np.abs(v_mean[oz_idx]))),
            "pz_ersp_delta_theta_db": float(
                e_mean[TFR_CHANNELS.index("Pz"), (freqs >= 2) & (freqs <= 7), :][:, (times_erp_ms >= 250) & (times_erp_ms <= 650)].mean()
            ),
            "pz_ersp_alpha_beta_db": float(
                e_mean[TFR_CHANNELS.index("Pz"), (freqs >= 8) & (freqs <= 25), :][:, (times_erp_ms >= 350) & (times_erp_ms <= 800)].mean()
            ),
            "evoked_band_frac": evoked_band_frac,
            "induced_band_frac": induced_band_frac,
        }
        print(
            f"    Haufe N=40 [{nk:10s}]: Pz(300-600)={haufe_3domain_metrics[nk]['pz_300_600_uv_mean']:+.2f}±{haufe_3domain_metrics[nk]['pz_300_600_uv_sem']:.2f} uV | "
            f"Fp1 peak={haufe_3domain_metrics[nk]['fp1_peak_uv']:+.1f} uV | SNR={haufe_3domain_metrics[nk]['post_to_pre_snr']:.2f}x | "
            f"LOSO cos={haufe_3domain_metrics[nk]['cross_subject_loso_cosine']:+.3f}",
            flush=True,
        )

    # 8. Out-of-Sample Classical EEG Variance Decomposition across all N = 40 participants (5-fold OOF)
    print("  [Step 4.7] Computing N = 40 Out-of-Sample Classical EEG Variance Decomposition...", flush=True)
    var_decomp_keys = ["mvpa_p3", "ub_p3", "reve_p3", "cbramod_p3", "sae_veog", "sae_alpha"]
    r2v_per_sub: dict[str, dict[str, float]] = {k: {} for k in var_decomp_keys}
    r2c_per_sub: dict[str, dict[str, float]] = {k: {} for k in var_decomp_keys}

    for fi, (tr_idx, te_idx) in enumerate(folds):
        s_tr, s_te = s_all[tr_idx], s_all[te_idx]
        X_v_tr = within_subject_demean(erp_01_all[tr_idx].reshape(len(tr_idx), -1), s_tr).astype(np.float32)
        X_v_te = within_subject_demean(erp_01_all[te_idx].reshape(len(te_idx), -1), s_te).astype(np.float32)
        X_p_tr = within_subject_demean(bp_bins_all[tr_idx].reshape(len(tr_idx), -1), s_tr).astype(np.float32)
        X_p_te = within_subject_demean(bp_bins_all[te_idx].reshape(len(te_idx), -1), s_te).astype(np.float32)
        X_c_tr = np.concatenate([X_v_tr, X_p_tr], axis=1)
        X_c_te = np.concatenate([X_v_te, X_p_te], axis=1)

        u_tr_f = np.unique(s_tr)
        val_m = np.isin(s_tr, u_tr_f[-8:])
        itr_m = ~val_m

        for nk in var_decomp_keys:
            y_tr_d = within_subject_demean(fold_train_nodes[fi][nk].astype(np.float64), s_tr)
            y_te_d = within_subject_demean(oof_nodes[nk][te_idx].astype(np.float64), s_te)
            tr_node_sd = float(y_tr_d.std() + 1e-12)
            y_tr_s = (y_tr_d / tr_node_sd).astype(np.float32)
            # CRITICAL: scale held-out y_te_d by the SAME training-fold SD (tr_node_sd), NOT y_te_d.std()!
            # Dividing y_te_d by y_te_d.std() injects a global fold-scale mismatch whenever a test fold has a higher-amplitude subject!
            y_te_s = (y_te_d / tr_node_sd).astype(np.float32)

            def _fit_pred_fold(Xtr_m: np.ndarray, Xte_m: np.ndarray) -> np.ndarray:
                best_a, best_v = 5000.0, -1e9
                for a in (100.0, 1000.0, 5000.0, 25000.0, 100000.0):
                    pr_v = gpu_ridge_fit_predict(Xtr_m[itr_m], y_tr_s[itr_m], Xtr_m[val_m], alpha=a, device=device)
                    sc = float(r2_score(y_tr_s[val_m], pr_v))
                    if sc > best_v:
                        best_v, best_a = sc, a
                return gpu_ridge_fit_predict(Xtr_m, y_tr_s, Xte_m, alpha=best_a, device=device)

            pv = _fit_pred_fold(X_v_tr, X_v_te)
            pc = _fit_pred_fold(X_c_tr, X_c_te)
            for sb in sorted(np.unique(s_te)):
                m_sb = s_te == sb
                rv = float(r2_score(y_te_s[m_sb], pv[m_sb]))
                rc = float(r2_score(y_te_s[m_sb], pc[m_sb]))
                r2v_per_sub[nk][str(sb)] = rv
                r2c_per_sub[nk][str(sb)] = rc

        del X_v_tr, X_v_te, X_p_tr, X_p_te, X_c_tr, X_c_te
        free_memory()

    var_decomp_n40: dict[str, Any] = {}
    for nk in var_decomp_keys:
        rv_arr = np.array([r2v_per_sub[nk][sb] for sb in u_subs], dtype=np.float64)
        rc_arr = np.array([r2c_per_sub[nk][sb] for sb in u_subs], dtype=np.float64)
        nl_arr = 1.0 - rc_arr
        var_decomp_n40[nk] = {
            "n_subjects": n_sub,
            "volt_sub_mean": float(rv_arr.mean()),
            "volt_sub_sem": float(_sem(rv_arr)),
            "comb_sub_mean": float(rc_arr.mean()),
            "comb_sub_sem": float(_sem(rc_arr)),
            "nonl_sub_mean": float(nl_arr.mean()),
            "nonl_sub_sem": float(_sem(nl_arr)),
            "per_subject_volt_r2": {sb: float(r2v_per_sub[nk][sb]) for sb in u_subs},
            "per_subject_comb_r2": {sb: float(r2c_per_sub[nk][sb]) for sb in u_subs},
        }
        print(
            f"    VarDecomp N=40 [{nk:10s}]: Volt R²={rv_arr.mean()*100:.1f}±{_sem(rv_arr)*100:.1f}% | "
            f"Comb R²={rc_arr.mean()*100:.1f}±{_sem(rc_arr)*100:.1f}% | "
            f"Nonlinear Resid={nl_arr.mean()*100:.1f}±{_sem(nl_arr)*100:.1f}%",
            flush=True,
        )

    # 9. State-Dependent Spatial Reweighting During Eye Blinks & Fast-vs-Slow RT Gradient CoM (N = 40)
    print("  [Step 4.8] Computing N = 40 State-Dependent Blink Spatial Reweighting & Fast/Slow RT Gradient CoM...", flush=True)
    rois = [
        ("prefrontal", ["Fp1", "Fp2"]),
        ("frontal", ["F3", "Fz", "F4"]),
        ("central", ["C3", "Cz", "C4"]),
        ("parietal", ["P3", "Pz", "P4"]),
        ("occipital", ["O1", "Oz", "O2"]),
    ]
    roi_lo_sub = np.zeros((n_sub, len(rois)), dtype=np.float64)
    roi_hi_sub = np.zeros((n_sub, len(rois)), dtype=np.float64)
    fp_ch = [ch_names.index(c) for c in ["Fp1", "Fp2"]]
    pz_ch_grp = [ch_names.index(c) for c in ["Pz", "CPz", "Cz"]]
    ratio_lo, ratio_hi = [], []
    lo_blink_topos, hi_blink_topos = [], []

    fast_curves, slow_curves = [], []
    fast_peaks, slow_peaks = [], []
    rt_included_subs = []
    p_ch_rt = [ch_names.index(c) for c in ["Pz", "CPz", "Cz", "P3", "P4"]]
    w_lat = (times_fm_ms >= 200.0) & (times_fm_ms <= 800.0)
    t_w = times_fm_ms[w_lat]

    # Also per-subject Filter-vs-Pattern spectral shares for Universal-Brain across N = 40
    h_ev_sub = np.zeros((n_sub, 5), dtype=np.float64)
    h_in_sub = np.zeros((n_sub, 5), dtype=np.float64)
    g_b_sub = np.zeros((n_sub, 5), dtype=np.float64)

    for si, sb in enumerate(u_subs):
        m = s_all == sb
        gs = grads_ub_oof[m].astype(np.float64)

        # Blink quartiles within subject
        v = veog_bids[m]
        fin_v = np.isfinite(v)
        gv = gs[fin_v]
        vv = v[fin_v]
        q25, q75 = np.percentile(vv, [25, 75])
        t_lo_raw = np.sqrt(np.mean(gv[vv <= q25] ** 2, axis=(0, 2)))
        t_hi_raw = np.sqrt(np.mean(gv[vv >= q75] ** 2, axis=(0, 2)))
        ratio_lo.append(float(t_lo_raw[fp_ch].mean() / (t_lo_raw[pz_ch_grp].mean() + 1e-12)))
        ratio_hi.append(float(t_hi_raw[fp_ch].mean() / (t_hi_raw[pz_ch_grp].mean() + 1e-12)))

        t_lo = t_lo_raw / (t_lo_raw.mean() + 1e-12)
        t_hi = t_hi_raw / (t_hi_raw.mean() + 1e-12)
        lo_blink_topos.append(t_lo)
        hi_blink_topos.append(t_hi)
        for ri, (_, rchs) in enumerate(rois):
            cidx = [ch_names.index(c) for c in rchs]
            roi_lo_sub[si, ri] = float(t_lo[cidx].mean())
            roi_hi_sub[si, ri] = float(t_hi[cidx].mean())

        # Fast vs Slow RT tertiles on Target trials within subject
        m_rt = m & (y_all == 1) & np.isfinite(rt_all) & (rt_all > 150.0) & (rt_all < 1200.0)
        if m_rt.sum() >= 12:
            rts = rt_all[m_rt]
            q33, q67 = np.percentile(rts, [33.3, 66.7])
            idx_rt = np.where(m_rt)[0]
            i_fast = idx_rt[rts <= q33]
            i_slow = idx_rt[rts >= q67]
            c_fast = np.sqrt(np.mean(grads_ub_oof[i_fast][:, p_ch_rt, :].astype(np.float64) ** 2, axis=(0, 1)))
            c_slow = np.sqrt(np.mean(grads_ub_oof[i_slow][:, p_ch_rt, :].astype(np.float64) ** 2, axis=(0, 1)))
            com_fast = float(np.sum(t_w * c_fast[w_lat]) / np.sum(c_fast[w_lat]))
            com_slow = float(np.sum(t_w * c_slow[w_lat]) / np.sum(c_slow[w_lat]))
            fast_curves.append(c_fast / (c_fast.mean() + 1e-12))
            slow_curves.append(c_slow / (c_slow.mean() + 1e-12))
            fast_peaks.append(com_fast)
            slow_peaks.append(com_slow)
            rt_included_subs.append(str(sb))

        # Per-subject UB Haufe Evoked, Haufe Induced, and Exact Input Gradient spectral shares
        # Note: in numpy, indexing [si, :, bool_mask] puts the masked axis FIRST -> (200, 30), so slice [si][:, post_m_240] -> (30, 200)!
        hv = volt_sub_dict["ub_p3"][si][:, post_m_240]
        psd_v = np.mean(np.abs(np.fft.rfft(hv, axis=-1)) ** 2, axis=0)
        tot_v = float(psd_v[(fft_f >= 0.5) & (fft_f < 75.0)].sum() + 1e-12)
        for bi, (_, flo, fhi) in enumerate(BANDS):
            h_ev_sub[si, bi] = psd_v[(fft_f >= flo) & (fft_f < fhi)].sum() / tot_v

        hbp = bp30_sub_dict["ub_p3"][si]
        bp_rms = np.sqrt(np.mean(hbp ** 2, axis=0))
        h_in_sub[si] = bp_rms / (bp_rms.sum() + 1e-12)

        psd_g = np.mean(np.abs(np.fft.rfft(gs, axis=-1)) ** 2, axis=(0, 1))
        tot_g = float(psd_g[(fft_f >= 0.5) & (fft_f < 75.0)].sum() + 1e-12)
        for bi, (_, flo, fhi) in enumerate(BANDS):
            g_b_sub[si, bi] = psd_g[(fft_f >= flo) & (fft_f < fhi)].sum() / tot_g

    # Persist 40 x 5 per-subject spectral shares for exact paired t(39) Delta-vs-Gradient tests
    npz_arrays["f8a_h_ev_sub_40x5"] = h_ev_sub.astype(np.float32)
    npz_arrays["f8a_h_in_sub_40x5"] = h_in_sub.astype(np.float32)
    npz_arrays["f8a_g_b_sub_40x5"] = g_b_sub.astype(np.float32)

    fast_arr = np.asarray(fast_curves, dtype=np.float64)
    slow_arr = np.asarray(slow_curves, dtype=np.float64)
    npz_arrays["ns_fast_rt_curve_mean"] = fast_arr.mean(axis=0).astype(np.float32)
    npz_arrays["ns_fast_rt_curve_sem"] = np.asarray(_sem(fast_arr, axis=0), dtype=np.float32)
    npz_arrays["ns_slow_rt_curve_mean"] = slow_arr.mean(axis=0).astype(np.float32)
    npz_arrays["ns_slow_rt_curve_sem"] = np.asarray(_sem(slow_arr, axis=0), dtype=np.float32)
    npz_arrays["ns_lo_blink_topo"] = np.mean(lo_blink_topos, axis=0).astype(np.float32)
    npz_arrays["ns_hi_blink_topo"] = np.mean(hi_blink_topos, axis=0).astype(np.float32)
    npz_arrays["ns_fast_com_per_sub"] = np.asarray(fast_peaks, dtype=np.float32)
    npz_arrays["ns_slow_com_per_sub"] = np.asarray(slow_peaks, dtype=np.float32)

    t_bl_ratio, p_bl_ratio = stats.ttest_rel(ratio_hi, ratio_lo)
    w_bl_ratio = stats.wilcoxon(np.asarray(ratio_hi) - np.asarray(ratio_lo))
    t_rt_shift, p_rt_shift = stats.ttest_rel(slow_peaks, fast_peaks)

    blink_roi_stats = {}
    for ri, (rname, _) in enumerate(rois):
        lo_v = roi_lo_sub[:, ri]
        hi_v = roi_hi_sub[:, ri]
        tr_s = stats.ttest_rel(hi_v, lo_v)
        blink_roi_stats[rname] = {
            "lo_mean": float(lo_v.mean()),
            "lo_sem": float(_sem(lo_v)),
            "hi_mean": float(hi_v.mean()),
            "hi_sem": float(_sem(hi_v)),
            "delta_hi_minus_lo": float((hi_v - lo_v).mean()),
            "n_subs_hi_lt_lo": int(np.sum(hi_v < lo_v)),
            "paired_t": float(tr_s.statistic),
            "paired_p": float(tr_s.pvalue),
            "per_sub_lo": lo_v.tolist(),
            "per_sub_hi": hi_v.tolist(),
        }

    nonstationarity_n40 = {
        "n_subjects_blink": n_sub,
        "blink_rois": blink_roi_stats,
        "lo_blink_fp_to_pz_ratio_mean": float(np.mean(ratio_lo)),
        "lo_blink_fp_to_pz_ratio_sem": float(_sem(ratio_lo)),
        "hi_blink_fp_to_pz_ratio_mean": float(np.mean(ratio_hi)),
        "hi_blink_fp_to_pz_ratio_sem": float(_sem(ratio_hi)),
        "fp_to_pz_ratio_drop_pct": float((1.0 - np.mean(ratio_hi) / np.mean(ratio_lo)) * 100.0),
        "fp_to_pz_ratio_paired_t": float(t_bl_ratio),
        "fp_to_pz_ratio_paired_p": float(p_bl_ratio),
        "fp_to_pz_ratio_wilcoxon_p": float(w_bl_ratio.pvalue),
        "n_subs_fp_pz_ratio_dropped": int(np.sum(np.asarray(ratio_hi) < np.asarray(ratio_lo))),
        "n_subjects_rt": int(len(fast_peaks)),
        "fast_rt_grad_com_ms_mean": float(np.mean(fast_peaks)),
        "fast_rt_grad_com_ms_sem": float(_sem(fast_peaks)),
        "slow_rt_grad_com_ms_mean": float(np.mean(slow_peaks)),
        "slow_rt_grad_com_ms_sem": float(_sem(slow_peaks)),
        "slow_minus_fast_com_ms_mean": float(np.mean(np.asarray(slow_peaks) - np.asarray(fast_peaks))),
        "slow_minus_fast_com_ms_sem": float(_sem(np.asarray(slow_peaks) - np.asarray(fast_peaks))),
        "rt_shift_paired_t": float(t_rt_shift),
        "rt_shift_paired_p": float(p_rt_shift),
    }
    print(
        f"    Blink Reweighting N=40: Prefrontal Lo={blink_roi_stats['prefrontal']['lo_mean']:.3f}±{blink_roi_stats['prefrontal']['lo_sem']:.3f} "
        f"-> Hi={blink_roi_stats['prefrontal']['hi_mean']:.3f}±{blink_roi_stats['prefrontal']['hi_sem']:.3f} "
        f"({blink_roi_stats['prefrontal']['n_subs_hi_lt_lo']}/40 subs dropped, p={blink_roi_stats['prefrontal']['paired_p']:.3e}) | "
        f"Fp/Pz ratio {np.mean(ratio_lo):.3f}->{np.mean(ratio_hi):.3f} (-{nonstationarity_n40['fp_to_pz_ratio_drop_pct']:.1f}%, p={p_bl_ratio:.3e})",
        flush=True,
    )
    print(
        f"    RT Patch-Seam Invariance N={len(fast_peaks)}: Fast CoM={np.mean(fast_peaks):.2f}±{_sem(fast_peaks):.2f} ms vs "
        f"Slow CoM={np.mean(slow_peaks):.2f}±{_sem(slow_peaks):.2f} ms (Δ={nonstationarity_n40['slow_minus_fast_com_ms_mean']:+.2f} ms, p={p_rt_shift:.4f})",
        flush=True,
    )

    # 10. Filter-vs.-Pattern Spectral Alignment across N = 40 & Cross-Architecture Band-Stop Drops
    def _eval_oof_bandstop(z_base: np.ndarray, bs_dict: dict[str, np.ndarray]) -> dict[str, Any]:
        auc_sub = np.array([roc_auc_score(y_all[s_all == sb], z_base[s_all == sb]) for sb in u_subs], dtype=np.float64)
        gap_sub = np.array(
            [z_base[(s_all == sb) & (y_all == 1)].mean() - z_base[(s_all == sb) & (y_all == 0)].mean() for sb in u_subs],
            dtype=np.float64,
        )
        mean_gap = float(gap_sub.mean())
        bs_drop_sub = np.zeros((n_sub, 5), dtype=np.float64)
        for bi, (bname, _, _) in enumerate(BANDS):
            zb = bs_dict[bname]
            g_b = np.array(
                [zb[(s_all == sb) & (y_all == 1)].mean() - zb[(s_all == sb) & (y_all == 0)].mean() for sb in u_subs],
                dtype=np.float64,
            )
            bs_drop_sub[:, bi] = (gap_sub - g_b) / max(abs(mean_gap), 1e-8)
        return {
            "n_subjects": n_sub,
            "auroc_sub_mean": float(auc_sub.mean()),
            "auroc_sub_sem": float(_sem(auc_sub)),
            "per_subject_auroc": {sb: float(auc_sub[i]) for i, sb in enumerate(u_subs)},
            "bandstop_gap_drop_mean": bs_drop_sub.mean(axis=0).tolist(),
            "bandstop_gap_drop_sem": _sem(bs_drop_sub, axis=0).tolist(),
        }

    arch_bandstop = {
        "mvpa_p3": _eval_oof_bandstop(oof_mvpa_z, mvpa_bs_z),
        "ub_p3": _eval_oof_bandstop(oof_ub_z, ub_bs_z),
        "reve_p3": _eval_oof_bandstop(oof_reve_z, reve_bs_z),
        "cbramod_p3": _eval_oof_bandstop(oof_cbra_z, cbra_bs_z),
    }

    gt_ub_5 = np.array(arch_bandstop["ub_p3"]["bandstop_gap_drop_mean"], dtype=np.float64)
    hev_5 = h_ev_sub.mean(axis=0)
    hin_5 = h_in_sub.mean(axis=0)
    gr_5 = g_b_sub.mean(axis=0)

    filter_vs_pattern_n40 = {
        "bands": [b for b, _, _ in BANDS],
        "ub_causal_bandstop_drop_pct_mean": (gt_ub_5 * 100.0).tolist(),
        "ub_causal_bandstop_drop_pct_sem": (np.array(arch_bandstop["ub_p3"]["bandstop_gap_drop_sem"]) * 100.0).tolist(),
        "ub_haufe_evoked_share_pct_mean": (hev_5 * 100.0).tolist(),
        "ub_haufe_evoked_share_pct_sem": (_sem(h_ev_sub, axis=0) * 100.0).tolist(),
        "ub_haufe_induced_share_pct_mean": (hin_5 * 100.0).tolist(),
        "ub_haufe_induced_share_pct_sem": (_sem(h_in_sub, axis=0) * 100.0).tolist(),
        "ub_input_gradient_share_pct_mean": (gr_5 * 100.0).tolist(),
        "ub_input_gradient_share_pct_sem": (_sem(g_b_sub, axis=0) * 100.0).tolist(),
        "spectral_pearson_r_vs_causal_bandstop": {
            "haufe_evoked_voltage": float(stats.pearsonr(hev_5, gt_ub_5).statistic),
            "haufe_induced_ersp": float(stats.pearsonr(hin_5, gt_ub_5).statistic),
            "raw_input_gradient": float(stats.pearsonr(gr_5, gt_ub_5).statistic),
        },
        "spectral_spearman_rho_vs_causal_bandstop": {
            "haufe_evoked_voltage": float(stats.spearmanr(hev_5, gt_ub_5).statistic),
            "haufe_induced_ersp": float(stats.spearmanr(hin_5, gt_ub_5).statistic),
            "raw_input_gradient": float(stats.spearmanr(gr_5, gt_ub_5).statistic),
        },
        "cross_architecture_oof_bandstop": arch_bandstop,
    }
    print(
        f"    Filter-vs-Pattern N=40 (UB): Causal Delta drop={gt_ub_5[0]*100:.1f}±{arch_bandstop['ub_p3']['bandstop_gap_drop_sem'][0]*100:.1f}% | "
        f"Spectral r: Haufe-Evoked={filter_vs_pattern_n40['spectral_pearson_r_vs_causal_bandstop']['haufe_evoked_voltage']:+.3f}, "
        f"Haufe-Induced={filter_vs_pattern_n40['spectral_pearson_r_vs_causal_bandstop']['haufe_induced_ersp']:+.3f}, "
        f"Raw-Grad={filter_vs_pattern_n40['spectral_pearson_r_vs_causal_bandstop']['raw_input_gradient']:+.3f}",
        flush=True,
    )

    # 11. Leak-Free Out-of-Fold Rank-1 Haufe Surgical Subtraction across all N = 40 participants
    def _sub_aucs_vec(z_vec: np.ndarray) -> np.ndarray:
        return np.array([roc_auc_score(y_all[s_all == sb], z_vec[s_all == sb]) for sb in u_subs], dtype=np.float64)

    ub_intact_aucs = _sub_aucs_vec(oof_ub_z)
    ub_rank1_aucs = _sub_aucs_vec(ub_sub1_z)
    ub_rank1_dm_aucs = _sub_aucs_vec(ub_sub1_dm_z)
    ub_noerp_aucs = _sub_aucs_vec(ub_noerp_z)
    ub_spec_seed_sub = np.array([_sub_aucs_vec(ub_spec_null_z[sk]) for sk in range(15)], dtype=np.float64)  # (15, 40)
    ub_rand_seed_sub = np.array([_sub_aucs_vec(ub_rand_null_z[sk]) for sk in range(15)], dtype=np.float64)  # (15, 40)
    ub_spec_per_sub = ub_spec_seed_sub.mean(axis=0)

    mv_intact_aucs = _sub_aucs_vec(oof_mvpa_z)
    mv_rank1_aucs = _sub_aucs_vec(mvpa_sub1_z)
    mv_noerp_aucs = _sub_aucs_vec(mvpa_noerp_z)
    mv_spec_seed_sub = np.array([_sub_aucs_vec(mvpa_spec_null_z[sk]) for sk in range(15)], dtype=np.float64)
    mv_spec_per_sub = mv_spec_seed_sub.mean(axis=0)

    t_ub_int_vs_r1 = stats.ttest_rel(ub_intact_aucs, ub_rank1_aucs)
    t_ub_null_vs_r1 = stats.ttest_rel(ub_spec_per_sub, ub_rank1_aucs)
    t_mv_int_vs_r1 = stats.ttest_rel(mv_intact_aucs, mv_rank1_aucs)

    surgical_subtraction_n40 = {
        "haufe_train_vs_test_fold_cosines": haufe_tr_te_cosines,
        "haufe_train_vs_test_cosine_mean": float(np.mean(haufe_tr_te_cosines)),
        "ub_p3": {
            "n_subjects": n_sub,
            "intact_mean": float(ub_intact_aucs.mean()),
            "intact_sem": float(_sem(ub_intact_aucs)),
            "rank1_train_haufe_sub_mean": float(ub_rank1_aucs.mean()),
            "rank1_train_haufe_sub_sem": float(_sem(ub_rank1_aucs)),
            "rank1_train_haufe_demeaned_mean": float(ub_rank1_dm_aucs.mean()),
            "rank1_train_haufe_demeaned_sem": float(_sem(ub_rank1_dm_aucs)),
            "bandstop_0p5_6hz_mean": float(ub_noerp_aucs.mean()),
            "bandstop_0p5_6hz_sem": float(_sem(ub_noerp_aucs)),
            "specmatched_15seed_null_mean": float(ub_spec_per_sub.mean()),
            "specmatched_15seed_null_sub_sem": float(_sem(ub_spec_per_sub)),
            "specmatched_15seed_null_seed_sd": float(np.std(ub_spec_seed_sub.mean(axis=1), ddof=1)),
            "random_15seed_null_mean": float(ub_rand_seed_sub.mean()),
            "random_15seed_null_seed_sd": float(np.std(ub_rand_seed_sub.mean(axis=1), ddof=1)),
            "paired_t_intact_vs_rank1": float(t_ub_int_vs_r1.statistic),
            "paired_p_intact_vs_rank1": float(t_ub_int_vs_r1.pvalue),
            "paired_t_specnull_vs_rank1": float(t_ub_null_vs_r1.statistic),
            "paired_p_specnull_vs_rank1": float(t_ub_null_vs_r1.pvalue),
            "per_subject_intact": {sb: float(ub_intact_aucs[i]) for i, sb in enumerate(u_subs)},
            "per_subject_rank1_sub": {sb: float(ub_rank1_aucs[i]) for i, sb in enumerate(u_subs)},
            "per_subject_specnull": {sb: float(ub_spec_per_sub[i]) for i, sb in enumerate(u_subs)},
        },
        "canonical_mvpa": {
            "n_subjects": n_sub,
            "intact_mean": float(mv_intact_aucs.mean()),
            "intact_sem": float(_sem(mv_intact_aucs)),
            "rank1_train_haufe_sub_mean": float(mv_rank1_aucs.mean()),
            "rank1_train_haufe_sub_sem": float(_sem(mv_rank1_aucs)),
            "bandstop_0p5_6hz_mean": float(mv_noerp_aucs.mean()),
            "bandstop_0p5_6hz_sem": float(_sem(mv_noerp_aucs)),
            "specmatched_15seed_null_mean": float(mv_spec_per_sub.mean()),
            "specmatched_15seed_null_sub_sem": float(_sem(mv_spec_per_sub)),
            "paired_t_intact_vs_rank1": float(t_mv_int_vs_r1.statistic),
            "paired_p_intact_vs_rank1": float(t_mv_int_vs_r1.pvalue),
        },
    }
    print(
        f"    Surgical Rank-1 Haufe Subtraction N=40 (UB): Intact={ub_intact_aucs.mean():.4f}±{_sem(ub_intact_aucs):.4f} "
        f"-> Rank-1 Subtracted={ub_rank1_aucs.mean():.4f}±{_sem(ub_rank1_aucs):.4f} (p={t_ub_int_vs_r1.pvalue:.3e}) | "
        f"15-Seed Spec-Matched Null={ub_spec_per_sub.mean():.4f}±{_sem(ub_spec_per_sub):.4f}",
        flush=True,
    )

    # 12. Summarize 5-Fold Matryoshka SAE held-out performance & zero-peek latent correlations across all N = 40 subjects
    sae_r2_vals = np.array([sae_per_sub_r2[sb] for sb in u_subs], dtype=np.float64)
    sae_l0_vals = np.array([sae_per_sub_l0[sb] for sb in u_subs], dtype=np.float64)
    blink_r_veog_sub = _within_sub_corr_per_sub(oof_sae_blink_z, veog_bids, s_all)
    alpha_r_alp_sub = _within_sub_corr_per_sub(oof_sae_alpha_z, alpha_all, s_all)
    alpha_r_veog_sub = _within_sub_corr_per_sub(oof_sae_alpha_z, veog_bids, s_all)
    p300_r_pz_sub = _within_sub_corr_per_sub(oof_sae_p300_z, pz_p300_all, s_all)

    bl_rv_arr = np.array([blink_r_veog_sub[sb] for sb in u_subs if blink_r_veog_sub[sb] is not None], dtype=np.float64)
    al_ra_arr = np.array([alpha_r_alp_sub[sb] for sb in u_subs if alpha_r_alp_sub[sb] is not None], dtype=np.float64)
    al_rv_arr = np.array([alpha_r_veog_sub[sb] for sb in u_subs if alpha_r_veog_sub[sb] is not None], dtype=np.float64)

    # Pooled within-subject demeaned correlations across all 8,000 OOF trials (comparable to 01_stage1_summary.json)
    def _pooled_ws_r(a: np.ndarray, b: np.ndarray) -> float:
        ok = np.isfinite(a) & np.isfinite(b)
        ad = within_subject_demean(a[ok], s_all[ok])
        bd = within_subject_demean(b[ok], s_all[ok])
        return float(np.dot(ad, bd) / (np.linalg.norm(ad) * np.linalg.norm(bd) + 1e-12))

    sae_summary_n40 = {
        "d_dict": 2048,
        "n_folds": 5,
        "n_heldout_subjects_total": n_sub,
        "n_heldout_trials_total": n_total,
        "heldout_r2_fold_mean": float(np.mean([f["heldout_r2"] for f in sae_fold_meta])),
        "heldout_r2_fold_sem": float(_sem([f["heldout_r2"] for f in sae_fold_meta])),
        "heldout_r2_sub_mean": float(sae_r2_vals.mean()),
        "heldout_r2_sub_sem": float(_sem(sae_r2_vals)),
        "heldout_l0_fold_mean": float(np.mean([f["heldout_l0"] for f in sae_fold_meta])),
        "heldout_l0_sub_mean": float(sae_l0_vals.mean()),
        "heldout_l0_sub_sem": float(_sem(sae_l0_vals)),
        "heldout_alive_frac_fold_mean": float(np.mean([f["alive_frac"] for f in sae_fold_meta])),
        "veog_blink_latent": {
            "pooled_ws_r_veog": _pooled_ws_r(oof_sae_blink_z, veog_bids),
            "sub_mean_r_veog": float(bl_rv_arr.mean()),
            "sub_sem_r_veog": float(_sem(bl_rv_arr)),
            "sub_t_vs_zero": float(stats.ttest_1samp(bl_rv_arr, 0.0).statistic),
            "sub_p_vs_zero": float(stats.ttest_1samp(bl_rv_arr, 0.0).pvalue),
            "per_subject_r_veog": blink_r_veog_sub,
        },
        "posterior_alpha_latent": {
            "pooled_ws_r_alpha": _pooled_ws_r(oof_sae_alpha_z, alpha_all),
            "sub_mean_r_alpha": float(al_ra_arr.mean()),
            "sub_sem_r_alpha": float(_sem(al_ra_arr)),
            "sub_t_vs_zero": float(stats.ttest_1samp(al_ra_arr, 0.0).statistic),
            "sub_p_vs_zero": float(stats.ttest_1samp(al_ra_arr, 0.0).pvalue),
            "pooled_ws_r_veog_leakage": _pooled_ws_r(oof_sae_alpha_z, veog_bids),
            "sub_mean_r_veog_leakage": float(al_rv_arr.mean()),
            "sub_sem_r_veog_leakage": float(_sem(al_rv_arr)),
            "per_subject_r_alpha": alpha_r_alp_sub,
        },
        "p300_latent": {
            "pooled_ws_r_pz": _pooled_ws_r(oof_sae_p300_z, pz_p300_all),
            "sub_mean_r_pz": float(np.mean(list(p300_r_pz_sub.values()))),
        },
        "folds": sae_fold_meta,
    }
    print(
        f"    Matryoshka SAE N=40: Held-out R²={sae_summary_n40['heldout_r2_fold_mean']*100:.2f}% (sub {sae_r2_vals.mean()*100:.2f}±{_sem(sae_r2_vals)*100:.2f}%), "
        f"L0={sae_summary_n40['heldout_l0_fold_mean']:.2f} | "
        f"Blink latent VEOG r={sae_summary_n40['veog_blink_latent']['pooled_ws_r_veog']:.3f} (sub {bl_rv_arr.mean():.3f}±{_sem(bl_rv_arr):.3f}, p={sae_summary_n40['veog_blink_latent']['sub_p_vs_zero']:.2e}) | "
        f"Alpha latent r={sae_summary_n40['posterior_alpha_latent']['pooled_ws_r_alpha']:.3f} (sub {al_ra_arr.mean():.3f}±{_sem(al_ra_arr):.3f}, p={sae_summary_n40['posterior_alpha_latent']['sub_p_vs_zero']:.2e}, VEOG r={sae_summary_n40['posterior_alpha_latent']['pooled_ws_r_veog_leakage']:+.3f})",
        flush=True,
    )

    part4_json = {
        "n_subjects": n_sub,
        "n_trials": n_total,
        "oof_decision_probes_n40": {
            mk: {
                "auroc_mean": arch_bandstop[mk]["auroc_sub_mean"],
                "auroc_sem": arch_bandstop[mk]["auroc_sub_sem"],
                "per_subject_auroc": arch_bandstop[mk]["per_subject_auroc"],
            }
            for mk in ("mvpa_p3", "ub_p3", "reve_p3", "cbramod_p3")
        },
        "sae_matryoshka_5fold_n40": sae_summary_n40,
        "haufe_3domain_n40": haufe_3domain_metrics,
        "classical_variance_decomposition_n40": var_decomp_n40,
        "state_dependent_nonstationarity_n40": nonstationarity_n40,
        "filter_vs_pattern_spectral_law_n40": filter_vs_pattern_n40,
        "surgical_rank1_haufe_subtraction_n40": surgical_subtraction_n40,
        "elapsed_s": float(time.time() - t0),
    }
    return part4_json, npz_arrays


def _verify_no_nans(obj: Any, path: str = "root") -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            _verify_no_nans(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for idx, v in enumerate(obj):
            _verify_no_nans(v, f"{path}[{idx}]")
    elif isinstance(obj, (float, np.floating)):
        if not math.isfinite(float(obj)):
            raise ValueError(f"Non-finite float detected at {path}: {obj}")


def main() -> None:
    t_all = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_obj: dict[str, Any] = json.loads(OUT_JSON.read_text()) if OUT_JSON.exists() else {}

    # Part 1: Full N = 40 5-Fold Zero-Overlap Benchmark on MMN & N170 (per-model checkpointing)
    p1_existing = out_obj.get("part1_zero_overlap_mmn_n170_n40", {})
    if not (p1_existing.get("MMN", {}).get("_complete") and p1_existing.get("N170", {}).get("_complete")):
        out_obj["part1_zero_overlap_mmn_n170_n40"] = run_part1_mmn_n170_n40_zero_overlap(out_obj)
        _verify_no_nans(out_obj["part1_zero_overlap_mmn_n170_n40"], "part1")
        _save_checkpoint(out_obj)
        free_memory()

    # Load and apply railed-channel guard (> 500 uV SD spherical-spline interpolation) to all N = 40 P3 subjects
    recs_p3_raw = load_erpcore_task("P3", subjects=list(range(1, 41)))
    recs_p3, p3_railed_log = guard_recordings(recs_p3_raw, threshold_uv=500.0)
    del recs_p3_raw
    free_memory()
    out_obj["p3_railed_channels_interpolated"] = p3_railed_log
    print(f"\nLoaded N = {len(recs_p3)} P3 subjects (railed channels interpolated: {p3_railed_log})", flush=True)

    # Part 2: Full N = 40 5-Fold Out-of-Fold Standardized Ocular Erasure on P3 (VEOG)
    if "part2_standardized_ocular_erasure_5fold_n40" not in out_obj:
        out_obj["part2_standardized_ocular_erasure_5fold_n40"] = run_part2_n40_5fold_ocular_erasure(recs_p3)
        _verify_no_nans(out_obj["part2_standardized_ocular_erasure_5fold_n40"], "part2")
        _save_checkpoint(out_obj)
        free_memory()

    # Part 3: Full N = 40 Swap-Controlled Causal Activation Patching Inside Universal-Brain (800 Pairs)
    if "part3_ub_causal_patching_n40_800pairs" not in out_obj:
        out_obj["part3_ub_causal_patching_n40_800pairs"] = run_part3_n40_ub_causal_patching(recs_p3)
        _verify_no_nans(out_obj["part3_ub_causal_patching_n40_800pairs"], "part3")
        _save_checkpoint(out_obj)
        free_memory()

    # Part 4: Full N = 40 5-Fold Out-of-Fold 3-Domain Inverse-ICA, SAE, Blink Gating & Filter-vs-Pattern Law
    if "part4_inverse_ica_sae_blink_and_subtraction_n40" not in out_obj or not OUT_NPZ.exists():
        p4_json, p4_arrays = run_part4_n40_5fold_inverse_ica_and_whitebox(recs_p3)
        _verify_no_nans(p4_json, "part4")
        for ak, av in p4_arrays.items():
            if np.issubdtype(av.dtype, np.floating) and not np.all(np.isfinite(av)):
                raise ValueError(f"Non-finite entries in NPZ array {ak}")
        np.savez_compressed(OUT_NPZ, **p4_arrays)
        out_obj["part4_inverse_ica_sae_blink_and_subtraction_n40"] = p4_json
        _save_checkpoint(out_obj)
        free_memory()

    out_obj["total_elapsed_seconds"] = float(time.time() - t_all)
    _verify_no_nans(out_obj)
    _save_checkpoint(out_obj)
    print(f"\nALL 4 PARTS COMPLETE & VERIFIED ZERO-NaN in {out_obj['total_elapsed_seconds']:.1f}s!")
    print(f"  JSON: {OUT_JSON}")
    print(f"  NPZ : {OUT_NPZ}", flush=True)


if __name__ == "__main__":
    main()
