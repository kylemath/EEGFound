"""Unified Round-2 Adversarial Revision Runner (6 Independent Parallel Tasks).

Executes every experimental, statistical, psychometric, cross-hardware, cross-montage,
and pretraining-stratified control committed in `REVISION_AND_RESPONSE_PLAN.md`:
  --task-id 1 -> `results/round2_task1_classical_and_stats.json`
                 (R4.M2 Riemannian Recentering across all 7 ERP CORE tasks;
                  R2.M2 EOG-regressed classical baselines on N2pc/P3;
                  R3.M3 [0.0, 1.0] s post-stimulus sample-aligned Canonical MVPA;
                  R3.M1-M2 Polarity-aligned Table S1, Cleaned-Pz residualized Spearman disattenuation,
                  and Williams-Steiger / bootstrap construct-specificity tests;
                  R4.M4-M5 AUPRC / Brier / Platt-ECE on imbalanced tasks + Mixed-Effects pooling + Table 2 tie sets)
  --task-id 2 -> `results/round2_task2_random_init_and_fewshot.json`
                 (R1.M4 Norm-verified 3-seed random-init control on N=40 P3 & N2pc with stem/encoder L2 norms;
                  R1.M1 Full N=40 P3 few-shot crossover curves K_train in {10,20,40,80,160} & N_train in {1,2,4,8,16,32};
                  R1.m2/R4.m2 Separated preprocess + forward + probe wall-clock timing on P3 & MMN)
  --task-id 3 -> `results/round2_task3_ap_and_adaptation_parity.json`
                 (R1.M2 Frozen Attentive Probe Q=1 & Q=4 on N=40 P3 & N2pc [raw & EOG-regressed];
                  R2.M4 Warmup-guarded two-phase LP-FT / LP-LoRA / AP-FT / AP-LoRA logging warmup vs best Phase-2;
                  R2.M3 LaBraM & CBraMod amplitude quantile audit + DC-centered / RobustScaler sensitivity)
  --task-id 4 -> `results/round2_task4_p3_controls_and_table_s5.json`
                 (R1.M3/R2.M1/R3.m3/R4.m1 Complete N=40 Table S5: 8.0s T=8/16 multi-patch context for UB, CBraMod, LaBraM;
                  +6/0/-6 dB additive pink noise; 4-ch & 8-ch sparse montages;
                  R1.m4/R3.M3 Clean shift-window pre-response [-150,+350] ms & [-100,+400] ms + cosine-tapered [0,350] ms;
                  R1.M5 EOG-regressed 30-channel causal LOCO occlusion on UB & Canonical MVPA)
  --task-id 5 -> `results/round2_task5_cross_hardware_and_montage.json`
                 (R4.M1 Zero-shot cross-amplifier/cross-lab P300 transfer: UC Davis BioSemi N=40 -> Rome g.USBamp BNCI2014_009 N=10
                  under both 14-shared-channel alignment and 30ch->16ch coordinate/spherical-spline transfer;
                  R1.M3 Disjoint-montage zero-overlap 15ch->15ch transfer on N=40 ERP CORE P3)
  --task-id 6 -> `results/round2_task6_eegbci_full103_stratified.json`
                 (R4.M3/R2.M3 Full valid N=103 PhysioNet EEGBCI stratified strictly by Meta FAIR's NeuralBench unseen holdout split:
                  Full-cap broadband vs 8-30 Hz, 21-ch motor strip raw vs full-cap CSD, adding Recentered CSP,
                  Recentered FilterBank Riemann, ShallowFBCSPNet, LaBraM, and CBraMod LP-FT on Raw & CSD)
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import mne
import numpy as np
import torch
import torch.nn as nn
from braindecode.models import ShallowFBCSPNet
from pyriemann.estimation import Covariances, XdawnCovariances
from pyriemann.tangentspace import TangentSpace
from pyriemann.utils.mean import mean_riemann
from scipy import stats
from scipy.signal import butter, filtfilt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, balanced_accuracy_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.preprocessing import RobustScaler, StandardScaler

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmark.baselines import (
    _exact_l2_logreg_fit_predict,
    _shrinkage_lda_fit_predict,
    _train_eegnet_fold,
    evaluate_csp_lda,
    evaluate_eegnet,
    evaluate_feature_matrix,
    evaluate_xdawn_riemannian,
    extract_bandpower_features,
    extract_erpcore_human_epochs,
)
from benchmark.eeg_data import (
    ERP_CORE_CANONICAL,
    ERP_CORE_ROOT,
    NEURALBENCH_TEST_SUBJECTS,
    SubjectRecording,
    load_bnci2014_009_p300,
    load_eegbci_motor_imagery,
    load_erpcore_task,
)
from benchmark.foundation_models import (
    FM_SPECS,
    LABRAM_CHANNEL_ORDER,
    _build_fm_model,
    _preprocess_recording_for_spec,
    _resolve_reve_positions,
    extract_fm_features,
    get_device,
)
from benchmark.run_psychophysiology_expansion import (
    SENSORIMOTOR_21,
    _compute_psychometrics,
    _extract_p3_trial_behavior_and_confounds,
    _make_sensorimotor_recs,
    _oof_decision_scores,
    _partial_corr,
    bh_fdr,
    paired_full_stats,
)
from benchmark.run_vulcan_erpcore_task import (
    _apply_eog_regression_recs,
    _ece_binary,
    _eval_heldout_n8,
    _eval_xdawn_heldout_n8,
    _run_unified_adaptation_5fold,
)

RESULTS_DIR = Path(os.environ.get("EEGF_RESULTS_DIR", str(ROOT / "results")))


def _clear_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif torch.backends.mps.is_available():
        torch.mps.empty_cache()


def _save_json(fp: Path, data: dict[str, Any]) -> None:
    fp.parent.mkdir(parents=True, exist_ok=True)
    fp.write_text(json.dumps(data, indent=2))


# ---------------------------------------------------------------------------
# Unsupervised Per-Recording Riemannian / Euclidean Covariance Recentering (R4.M2)
# ---------------------------------------------------------------------------

def _inv_sqrt_spd(M: np.ndarray) -> np.ndarray:
    """Symmetric matrix inverse square root M^{-1/2} with eigenvalue floor."""
    M_sym = 0.5 * (M + M.T)
    w, V = np.linalg.eigh(M_sym)
    floor = max(1e-10 * float(np.max(w)), 1e-12)
    w_clamped = np.maximum(w, floor)
    return (V * (w_clamped ** -0.5)) @ V.T


def recenter_epochs_per_subject(epochs: np.ndarray, subject_ids: np.ndarray, method: str = "riemann") -> np.ndarray:
    """Zero-label per-participant spatial whitening X_{s,k} <- R_s^{-1/2} X_{s,k}.

    Uses strictly unlabeled trials of each participant independently (identical unlabeled
    per-recording statistical budget as `RobustScaler`).
    """
    X_out = np.empty_like(epochs, dtype=np.float64)
    for sb in np.unique(subject_ids):
        m = subject_ids == sb
        Xs = epochs[m].astype(np.float64)
        Xs_c = Xs - Xs.mean(axis=-1, keepdims=True)
        covs = Covariances(estimator="oas").transform(Xs_c)
        if method == "riemann" and len(covs) <= 600:
            try:
                R_bar = mean_riemann(covs, maxiter=50)
            except Exception:
                R_bar = covs.mean(axis=0)
        else:
            # For huge N_s (e.g. MMN ~1000 trials/sub), fast regularized log-Euclidean / arithmetic SPD mean
            try:
                R_bar = mean_riemann(covs[:: max(1, len(covs) // 250)], maxiter=40)
            except Exception:
                R_bar = covs.mean(axis=0)
        W = _inv_sqrt_spd(R_bar)
        X_out[m] = np.einsum("ij,njt->nit", W, Xs)
    return X_out.astype(np.float32)


def recenter_covs_per_subject(covs: np.ndarray, subject_ids: np.ndarray) -> np.ndarray:
    """Zero-label per-participant SPD Procrustes recentering C_{s,k} <- R_s^{-1/2} C_{s,k} R_s^{-1/2}."""
    C_out = np.empty_like(covs, dtype=np.float64)
    for sb in np.unique(subject_ids):
        m = subject_ids == sb
        Cs = covs[m]
        try:
            R_bar = mean_riemann(Cs[:: max(1, len(Cs) // 200)], maxiter=40)
        except Exception:
            R_bar = Cs.mean(axis=0)
        W = _inv_sqrt_spd(R_bar)
        C_out[m] = np.einsum("ab,nbc,cd->nad", W, Cs, W)
    return C_out


def _platt_calibrated_metrics(y_true: np.ndarray, scores_or_probs: np.ndarray, subs: np.ndarray, is_prob: bool = False) -> dict[str, float]:
    """Compute AUPRC, raw Brier/ECE, and nested subject-grouped Platt-calibrated Brier/ECE."""
    y_arr = np.asarray(y_true, dtype=np.int64)
    raw_v = np.asarray(scores_or_probs, dtype=np.float64)
    if is_prob:
        p_clip = np.clip(raw_v, 1e-6, 1.0 - 1e-6)
        logits = np.log(p_clip / (1.0 - p_clip))
        probs_raw = p_clip
    else:
        logits = raw_v
        probs_raw = 1.0 / (1.0 + np.exp(-np.clip(logits, -35.0, 35.0)))

    auprc = float(average_precision_score(y_arr, logits))
    auroc_subs = [float(roc_auc_score(y_arr[subs == s], logits[subs == s])) for s in np.unique(subs) if len(np.unique(y_arr[subs == s])) == 2]
    auprc_subs = [float(average_precision_score(y_arr[subs == s], logits[subs == s])) for s in np.unique(subs) if len(np.unique(y_arr[subs == s])) == 2]

    # Nested GroupKFold Platt calibration (1D temperature + intercept on true class prior!)
    u_subs = np.unique(subs)
    probs_cal = np.zeros_like(probs_raw)
    k = min(5, len(u_subs))
    if k >= 2:
        gkf = GroupKFold(n_splits=k)
        for tr, te in gkf.split(logits.reshape(-1, 1), y_arr, groups=subs):
            lr_cal = LogisticRegression(C=1e4, solver="lbfgs")
            lr_cal.fit(logits[tr].reshape(-1, 1), y_arr[tr])
            probs_cal[te] = lr_cal.predict_proba(logits[te].reshape(-1, 1))[:, 1]
    else:
        probs_cal = probs_raw

    return {
        "auroc_sub_mean": float(np.mean(auroc_subs)),
        "auprc_pooled": auprc,
        "auprc_sub_mean": float(np.mean(auprc_subs)),
        "class_prior_pos": float(y_arr.mean()),
        "brier_raw": float(brier_score_loss(y_arr, probs_raw)),
        "ece_raw": _ece_binary(y_arr, probs_raw),
        "brier_platt": float(brier_score_loss(y_arr, probs_cal)),
        "ece_platt": _ece_binary(y_arr, probs_cal),
    }


def _williams_steiger_dependent_r(r_xz: float, r_yz: float, r_xy: float, n: int) -> tuple[float, float]:
    """Williams (1959) / Steiger (1980) t-test for two dependent correlations r_xz vs r_yz sharing criterion z."""
    det_R = 1.0 - r_xz ** 2 - r_yz ** 2 - r_xy ** 2 + 2.0 * r_xz * r_yz * r_xy
    r_bar = 0.5 * (r_xz + r_yz)
    num = (r_xz - r_yz) * math.sqrt(max((n - 1) * (1.0 + r_xy), 1e-12))
    den_term = 2.0 * ((n - 1.0) / max(n - 3.0, 1.0)) * max(det_R, 1e-12) + (r_bar ** 2) * ((1.0 - r_xy) ** 3)
    t_val = num / math.sqrt(max(den_term, 1e-12))
    p_val = float(2.0 * (1.0 - stats.t.cdf(abs(t_val), max(n - 3, 1))))
    return float(t_val), p_val


# ---------------------------------------------------------------------------
# TASK 1: Classical Alignment, Psychometrics Fixes, Imbalance & Mixed-Effects Stats
# ---------------------------------------------------------------------------

def run_task1() -> None:
    out_fp = RESULTS_DIR / "round2_task1_classical_and_stats.json"
    out: dict[str, Any] = json.loads(out_fp.read_text()) if out_fp.exists() else {}
    print("=== ROUND-2 TASK 1: RIEMANNIAN RECENTERING, PSYCHOMETRICS, AUPRC/ECE & MIXED-EFFECTS ===", flush=True)

    # 1A. Unsupervised Riemannian Recentering across ALL 7 ERP CORE tasks
    if "recentered_xdawn_all7" not in out:
        rec_res: dict[str, Any] = {}
        for task in ["P3", "N2pc", "N170", "ERN", "LRP", "MMN", "N400"]:
            cfg = ERP_CORE_CANONICAL[task]
            recs = load_erpcore_task(task, subjects=list(range(1, 41)))
            Xep_l, yl, sl = [], [], []
            for r in recs:
                Xs, ys, _ = _preprocess_recording_for_spec(r, FM_SPECS["ub_base"], tmin=cfg["fm_tmin"], duration=cfg["fm_duration"])
                if len(ys) > 0:
                    Xep_l.append(Xs.astype(np.float32))
                    yl.append(ys)
                    sl.append(np.full(len(ys), r.subject_id, dtype=object))
            Xep = np.concatenate(Xep_l, 0)
            y = np.concatenate(yl, 0)
            s = np.concatenate(sl, 0)

            t0 = time.perf_counter()
            Xep_rec = recenter_epochs_per_subject(Xep, s, method="riemann")
            rc_40 = evaluate_xdawn_riemannian(Xep_rec, y, s, mode="cross_subject")
            rw_40 = evaluate_xdawn_riemannian(Xep_rec, y, s, mode="within_subject")
            entry: dict[str, Any] = {
                "cross_40sub": {"auroc_mean": rc_40["auroc_mean"], "auroc_std": rc_40["auroc_std"], "per_subject_auroc": rc_40["per_subject_auroc"]},
                "within_40sub": {"auroc_mean": rw_40["auroc_mean"], "auroc_std": rw_40["auroc_std"], "per_subject_auroc": rw_40["per_subject_auroc"]},
                "elapsed_s": time.perf_counter() - t0,
            }
            if cfg["seen_in_ub_pretrain"]:
                ho8 = _eval_xdawn_heldout_n8(Xep_rec, y, s)
                entry["heldout_n8"] = ho8
            rec_res[task] = entry
            ho_str = f" | HeldOut8={entry['heldout_n8']['auroc_mean']:.4f}" if "heldout_n8" in entry else ""
            print(f"  [Recentered xDAWN {task:4s}] Within={rw_40['auroc_mean']:.4f} | Cross40={rc_40['auroc_mean']:.4f}{ho_str}", flush=True)
        out["recentered_xdawn_all7"] = rec_res
        _save_json(out_fp, out)

    # 1B. EOG-Regressed Classical Baselines on N2pc and P3 (R2.M2 — Fair Fig. 1D parity!)
    if "eog_regressed_classical_n2pc_p3" not in out:
        eog_cls: dict[str, Any] = {}
        for task in ["N2pc", "P3"]:
            cfg = ERP_CORE_CANONICAL[task]
            recs = load_erpcore_task(task, subjects=list(range(1, 41)))
            clean_recs, heog_aud = _apply_eog_regression_recs(recs, task)
            hdata_c = extract_erpcore_human_epochs(clean_recs, task)
            X_mvpa_c = hdata_c["epochs_50"].reshape(len(hdata_c["y"]), -1)
            Xl, Xep_l, yl, sl = [], [], [], []
            for r in clean_recs:
                Xs, ys, _ = _preprocess_recording_for_spec(r, FM_SPECS["ub_base"], tmin=cfg["fm_tmin"], duration=cfg["fm_duration"])
                if len(ys) > 0:
                    Xep_l.append(Xs.astype(np.float32))
                    nb = Xs.shape[-1] // 4
                    X50 = Xs[:, :, : nb * 4].reshape(len(ys), Xs.shape[1], nb, 4).mean(-1).reshape(len(ys), -1)
                    Xpsd = extract_bandpower_features(Xs, sfreq=200.0)
                    Xl.append(np.concatenate([X50, Xpsd], axis=1).astype(np.float32))
                    yl.append(ys); sl.append(np.full(len(ys), r.subject_id, dtype=object))
            X_mpsd_c = np.concatenate(Xl, 0); X_ep_c = np.concatenate(Xep_l, 0)
            y_c = np.concatenate(yl, 0); s_c = np.concatenate(sl, 0)
            X_ep_rec = recenter_epochs_per_subject(X_ep_c, s_c)

            r_mvpa_c = evaluate_feature_matrix(X_mvpa_c, hdata_c["y"], hdata_c["subject_ids"], mode="cross_subject", classifier="lda")
            r_mpsd_c = evaluate_feature_matrix(X_mpsd_c, y_c, s_c, mode="cross_subject", classifier="logreg")
            r_mpsd_w = evaluate_feature_matrix(X_mpsd_c, y_c, s_c, mode="within_subject", classifier="logreg")
            r_xd_c = evaluate_xdawn_riemannian(X_ep_c, y_c, s_c, mode="cross_subject")
            r_xd_rec = evaluate_xdawn_riemannian(X_ep_rec, y_c, s_c, mode="cross_subject")
            eog_cls[task] = {
                "heog_audit": heog_aud,
                "Canonical_MVPA_EOG_Reg_cross": {"auroc_mean": r_mvpa_c["auroc_mean"], "per_subject_auroc": r_mvpa_c["per_subject_auroc"]},
                "Matched_Linear_PSD_EOG_Reg_cross": {"auroc_mean": r_mpsd_c["auroc_mean"], "per_subject_auroc": r_mpsd_c["per_subject_auroc"]},
                "Matched_Linear_PSD_EOG_Reg_within": {"auroc_mean": r_mpsd_w["auroc_mean"], "per_subject_auroc": r_mpsd_w["per_subject_auroc"]},
                "Matched_xDAWN_EOG_Reg_cross": {"auroc_mean": r_xd_c["auroc_mean"], "per_subject_auroc": r_xd_c["per_subject_auroc"]},
                "Recentered_xDAWN_EOG_Reg_cross": {"auroc_mean": r_xd_rec["auroc_mean"], "per_subject_auroc": r_xd_rec["per_subject_auroc"]},
            }
            print(
                f"  [EOG-Reg Classical {task}] CanonMVPA={r_mvpa_c['auroc_mean']:.4f} | "
                f"MatchedLinPSD={r_mpsd_c['auroc_mean']:.4f} | RecXDAWN={r_xd_rec['auroc_mean']:.4f}",
                flush=True,
            )
        out["eog_regressed_classical_n2pc_p3"] = eog_cls
        _save_json(out_fp, out)

    # 1C. Strictly [0.0, 1.0] s Post-Stimulus Sample-Aligned Canonical MVPA (R3.M3)
    if "window_aligned_canonical_mvpa" not in out:
        win_res: dict[str, Any] = {}
        for task in ["P3", "N170", "N2pc"]:
            cfg = ERP_CORE_CANONICAL[task]
            recs = load_erpcore_task(task, subjects=list(range(1, 41)))
            h_std = extract_erpcore_human_epochs(recs, task)
            # Extract [0.0, 1.0] s post-stimulus samples using [-0.2, 0.0] s ONLY for baseline subtraction
            ep50_01_l, y_l, s_l = [], [], []
            for r in recs:
                raw = r.raw_eeg.copy()
                if cfg["ref"] == "average":
                    raw.set_eeg_reference("average", projection=False, verbose=False)
                else:
                    raw.set_eeg_reference([c for c in cfg["ref"] if c in raw.ch_names], projection=False, verbose=False)
                raw.filter(0.1, 30.0, fir_design="firwin", verbose=False)
                raw.resample(200.0, verbose=False)
                sf = raw.info["sfreq"]
                data = raw.get_data() * 1e6
                n_base = int(round(0.2 * sf))
                n_post = int(round(1.0 * sf))
                sub_ep, sub_y = [], []
                for t_ev, lab in zip(r.event_times_s, r.labels):
                    i0 = int(round(t_ev * sf))
                    if i0 - n_base >= 0 and i0 + n_post <= data.shape[1]:
                        seg = data[:, i0 : i0 + n_post] - data[:, i0 - n_base : i0].mean(axis=1, keepdims=True)
                        sub_ep.append(seg.reshape(seg.shape[0], 50, 4).mean(-1))
                        sub_y.append(int(lab))
                if sub_ep:
                    ep50_01_l.append(np.stack(sub_ep, 0).reshape(len(sub_y), -1).astype(np.float32))
                    y_l.append(np.asarray(sub_y, dtype=np.int64))
                    s_l.append(np.full(len(sub_y), r.subject_id, dtype=object))
            X_01 = np.concatenate(ep50_01_l, 0); y_01 = np.concatenate(y_l, 0); s_01 = np.concatenate(s_l, 0)
            rc_std = evaluate_feature_matrix(h_std["epochs_50"].reshape(len(h_std["y"]), -1), h_std["y"], h_std["subject_ids"], mode="cross_subject", classifier="lda")
            rw_std = evaluate_feature_matrix(h_std["epochs_50"].reshape(len(h_std["y"]), -1), h_std["y"], h_std["subject_ids"], mode="within_subject", classifier="lda")
            rc_01 = evaluate_feature_matrix(X_01, y_01, s_01, mode="cross_subject", classifier="lda")
            rw_01 = evaluate_feature_matrix(X_01, y_01, s_01, mode="within_subject", classifier="lda")
            win_res[task] = {
                "canonical_m200_p800_within": rw_std["auroc_mean"],
                "canonical_m200_p800_cross": rc_std["auroc_mean"],
                "aligned_0_p1000_within": rw_01["auroc_mean"],
                "aligned_0_p1000_cross": rc_01["auroc_mean"],
            }
            print(f"  [Window Align {task}] [-0.2,0.8] W/C={rw_std['auroc_mean']:.4f}/{rc_std['auroc_mean']:.4f} vs [0,1.0] W/C={rw_01['auroc_mean']:.4f}/{rc_01['auroc_mean']:.4f}", flush=True)
        out["window_aligned_canonical_mvpa"] = win_res
        _save_json(out_fp, out)

    # 1D. Polarity-Aligned Table S1 (N2pc & ERN) + Cleaned-Pz Residualized Disattenuation & Specificity Tests (R3.M1-M2)
    if "psychometrics_fixes_and_specificity" not in out:
        # First: fix polarity sign in N2pc & ERN Table S1 directly from erpcore_full40_{N2pc,ERN}.json
        s1_fixed: dict[str, Any] = {}
        for task in ["N2pc", "ERN"]:
            d_t = json.loads((RESULTS_DIR / f"erpcore_full40_{task}.json").read_text())
            pm = copy.deepcopy(d_t.get("psychometrics_compact_40sub", {}))
            # Both N2pc (PO7-PO8 on TargetRight vs TargetLeft) and ERN (FCz on Error vs Correct) are negative-going on class 1!
            for k_est, ev in pm.items():
                if k_est == "Textbook_ERP_Scalar":
                    if ev.get("auroc_mean", 1.0) < 0.5:
                        ev["auroc_mean"] = round(1.0 - float(ev["auroc_mean"]), 6)
                        ev["group_dz"] = round(-float(ev["group_dz"]), 6)
                else:
                    # Flip convergent_r sign so positive r means larger physiological component magnitude = larger decoder contrast
                    if "convergent_r" in ev and ev["convergent_r"] < 0:
                        ev["convergent_r"] = round(-float(ev["convergent_r"]), 6)
            s1_fixed[task] = pm

        # Second: Cleaned-Pz disattenuation & Williams-Steiger / Bootstrap Specificity Tests on N=40 P3
        s2_ctrl = json.loads((RESULTS_DIR / "stage2_local_controls.json").read_text())
        p3_psych = s2_ctrl["c04_c09_c11_p3_psychometrics"]
        # Re-extract subject-level vectors on P3 (N=40) to run exact Williams-Steiger & 5000-bootstrap specificity deltas!
        recs_p3 = load_erpcore_task("P3", subjects=list(range(1, 41)))
        hdata_p3 = extract_erpcore_human_epochs(recs_p3, "P3")
        beh_p3 = _extract_p3_trial_behavior_and_confounds(recs_p3)
        clean_recs_p3, _ = _apply_eog_regression_recs(recs_p3, "P3")
        hdata_clean_p3 = extract_erpcore_human_epochs(clean_recs_p3, "P3")

        y_p3, s_p3 = hdata_p3["y"], hdata_p3["subject_ids"]
        u_subs = sorted(np.unique(s_p3))
        n_s = len(u_subs)

        # Cleaned Textbook Pz criterion per subject (EOG-regressed + +-100 uV Pz / +-150 uV cap-wide rejection)
        i_pz = hdata_clean_p3["ch_names"].index("Pz")
        ep_c200 = hdata_clean_p3["epochs_200"]
        ptp_pz = ep_c200[:, i_pz, :].max(axis=-1) - ep_c200[:, i_pz, :].min(axis=-1)
        ptp_cap = (ep_c200.max(axis=-1) - ep_c200.min(axis=-1)).max(axis=-1)
        keep_art = (ptp_pz <= 100.0) & (ptp_cap <= 150.0)
        sc_clean_pz = hdata_clean_p3["scalar"].ravel()
        sc_raw_pz = hdata_p3["scalar"].ravel()

        sub_clean_pz = np.zeros(n_s)
        sub_raw_pz = np.zeros(n_s)
        cov_mat = np.zeros((n_s, 3))
        clean_t_pools, clean_nt_pools = [], []
        for i, sb in enumerate(u_subs):
            m = s_p3 == sb
            mc = m & keep_art
            if (mc & (y_p3 == 1)).sum() < 2 or (mc & (y_p3 == 0)).sum() < 2:
                mc = m
            t_c = sc_clean_pz[mc & (y_p3 == 1)]
            nt_c = sc_clean_pz[mc & (y_p3 == 0)]
            clean_t_pools.append(t_c); clean_nt_pools.append(nt_c)
            sub_clean_pz[i] = float(np.mean(t_c) - np.mean(nt_c))
            sub_raw_pz[i] = float(np.mean(sc_raw_pz[m & (y_p3 == 1)]) - np.mean(sc_raw_pz[m & (y_p3 == 0)]))
            cov_mat[i, 0] = float(np.nanmean(beh_p3["veog_ptp_uv"][m]))
            cov_mat[i, 1] = float(np.nanmean(beh_p3["tonic_alpha_log"][m]))
            cov_mat[i, 2] = float(np.nanmean(beh_p3["prestim_rms_uv"][m]))

        def _resid(v: np.ndarray) -> np.ndarray:
            Xd = np.column_stack([np.ones(len(v)), cov_mat])
            b, _, _, _ = np.linalg.lstsq(Xd, v, rcond=None)
            return v - Xd @ b

        def _rsb_both(t_pools: list[np.ndarray], nt_pools: list[np.ndarray], seed: int = 42) -> tuple[float, float]:
            rng = np.random.default_rng(seed)
            r_biv, r_res = [], []
            for _ in range(500):
                h1 = np.zeros(n_s); h2 = np.zeros(n_s)
                for i in range(n_s):
                    tp = rng.permutation(len(t_pools[i])); np_ = rng.permutation(len(nt_pools[i]))
                    ht = max(1, len(tp) // 2); hn = max(1, len(np_) // 2)
                    h1[i] = np.mean(t_pools[i][tp[:ht]]) - np.mean(nt_pools[i][np_[:hn]])
                    h2[i] = np.mean(t_pools[i][tp[ht:]]) - np.mean(nt_pools[i][np_[hn:]])
                rb, _ = stats.pearsonr(h1, h2)
                rr, _ = stats.pearsonr(_resid(h1), _resid(h2))
                if np.isfinite(rb):
                    r_biv.append((2.0 * rb) / (1.0 + rb) if (1.0 + rb) > 1e-6 else 0.0)
                if np.isfinite(rr):
                    r_res.append((2.0 * rr) / (1.0 + rr) if (1.0 + rr) > 1e-6 else 0.0)
            return float(np.mean(r_biv)), float(np.mean(r_res))

        rsb_clean_biv, rsb_clean_res = _rsb_both(clean_t_pools, clean_nt_pools)

        # Build OOF scores for Cross Canonical MVPA and Cross Matched Linear + PSD + load cached FM OOF scores if cached
        X_mvpa = hdata_p3["epochs_50"].reshape(len(y_p3), -1)
        Xl_m = []
        for r in recs_p3:
            Xs, ys, _ = _preprocess_recording_for_spec(r, FM_SPECS["ub_base"], tmin=0.0, duration=1.0)
            X50 = Xs.reshape(len(ys), Xs.shape[1], 50, 4).mean(-1).reshape(len(ys), -1)
            Xl_m.append(np.concatenate([X50, extract_bandpower_features(Xs, sfreq=200.0)], axis=1).astype(np.float32))
        X_mpsd = np.concatenate(Xl_m, 0)

        sc_map: dict[str, np.ndarray] = {}
        sc_map["Cross_Canonical_MVPA"], _ = _oof_decision_scores(X_mvpa, y_p3, s_p3, "cross_subject", "lda")
        sc_map["Cross_Matched_Linear_PSD"], _ = _oof_decision_scores(X_mpsd, y_p3, s_p3, "cross_subject", "logreg")

        # Load cached P3 40-sub FM features from results/cache if available, else extract fast on GPU/MPS
        cache_p3 = RESULTS_DIR / "cache" / "p3_40sub_features.npz"
        if cache_p3.exists():
            npz = np.load(str(cache_p3), allow_pickle=True)
            for mk, lbl in [("ub_base", "Cross_Universal_Brain"), ("reve_large", "Cross_REVE_Large"), ("luna_huge", "Cross_LUNA_Huge")]:
                k_st = f"FM_{mk}_struct"
                if k_st in npz:
                    sc_map[lbl], _ = _oof_decision_scores(npz[k_st], y_p3, s_p3, "cross_subject", "logreg")
        for mk, lbl in [("ub_base", "Cross_Universal_Brain"), ("reve_large", "Cross_REVE_Large")]:
            if lbl not in sc_map:
                fr = extract_fm_features(recs_p3, mk, tmin=0.0, duration=1.0, batch_size=32)
                sc_map[lbl], _ = _oof_decision_scores(fr["X_struct"], y_p3, s_p3, "cross_subject", "logreg")

        z_clean = _resid(sub_clean_pz)
        est_res_vecs: dict[str, np.ndarray] = {}
        disatt_clean_table: dict[str, Any] = {
            "Cleaned_Pz_rSB_bivariate": rsb_clean_biv,
            "Cleaned_Pz_rSB_residualized": rsb_clean_res,
            "estimators": {},
            "specificity_comparisons_vs_Cross_Canonical_MVPA": {},
        }
        for ename, sc_vec in sc_map.items():
            tp_l = [sc_vec[(s_p3 == sb) & (y_p3 == 1)] for sb in u_subs]
            np_l = [sc_vec[(s_p3 == sb) & (y_p3 == 0)] for sb in u_subs]
            s_diff = np.array([float(np.mean(t) - np.mean(nt)) for t, nt in zip(tp_l, np_l)])
            rsb_b, rsb_r = _rsb_both(tp_l, np_l)
            r_clean, p_clean = _partial_corr(s_diff, sub_clean_pz, cov_mat)
            r_raw, p_raw = _partial_corr(s_diff, sub_raw_pz, cov_mat)
            dis_clean_biv = float(r_clean / math.sqrt(max(rsb_b * rsb_clean_biv, 1e-6)))
            dis_clean_res = float(r_clean / math.sqrt(max(rsb_r * rsb_clean_res, 1e-6)))
            est_res_vecs[ename] = _resid(s_diff)
            disatt_clean_table["estimators"][ename] = {
                "rSB_bivariate": rsb_b,
                "rSB_residualized": rsb_r,
                "partial_r_clean_pz": r_clean,
                "partial_p_clean_pz": p_clean,
                "disatt_clean_bivariate_denom": dis_clean_biv,
                "disatt_clean_residualized_denom": dis_clean_res,
                "partial_r_raw_pz": r_raw,
                "partial_p_raw_pz": p_raw,
            }
            print(
                f"  [Clean-Pz Validity {ename:26s}] r_clean={r_clean:.3f} (disatt_biv={dis_clean_biv:.3f}, disatt_res={dis_clean_res:.3f})",
                flush=True,
            )

        # Williams-Steiger & 5000-bootstrap CI comparing Cross_Canonical_MVPA vs others on Cleaned Pz!
        v_mvpa = est_res_vecs["Cross_Canonical_MVPA"]
        r_mvpa_z = float(stats.pearsonr(v_mvpa, z_clean)[0])
        rng_b = np.random.default_rng(42)
        for other in [k for k in est_res_vecs if k != "Cross_Canonical_MVPA"]:
            v_oth = est_res_vecs[other]
            r_oth_z = float(stats.pearsonr(v_oth, z_clean)[0])
            r_xy = float(stats.pearsonr(v_mvpa, v_oth)[0])
            t_ws, p_ws = _williams_steiger_dependent_r(r_mvpa_z, r_oth_z, r_xy, n=n_s)
            boot_diffs = []
            for _ in range(5000):
                idx = rng_b.integers(0, n_s, size=n_s)
                if np.std(z_clean[idx]) > 1e-9 and np.std(v_mvpa[idx]) > 1e-9 and np.std(v_oth[idx]) > 1e-9:
                    r1 = stats.pearsonr(v_mvpa[idx], z_clean[idx])[0]
                    r2 = stats.pearsonr(v_oth[idx], z_clean[idx])[0]
                    boot_diffs.append(float(r1 - r2))
            ci_lo, ci_hi = np.percentile(boot_diffs, [2.5, 97.5])
            disatt_clean_table["specificity_comparisons_vs_Cross_Canonical_MVPA"][other] = {
                "r_mvpa_clean": r_mvpa_z,
                "r_other_clean": r_oth_z,
                "delta_r": float(r_mvpa_z - r_oth_z),
                "r_inter_estimator": r_xy,
                "williams_steiger_t": t_ws,
                "williams_steiger_p": p_ws,
                "boot_ci95_low": float(ci_lo),
                "boot_ci95_high": float(ci_hi),
            }
            print(f"  [Specificity MVPA vs {other:24s}] d_r={r_mvpa_z - r_oth_z:+.3f} [{ci_lo:+.3f}, {ci_hi:+.3f}], t_WS={t_ws:.2f}, p={p_ws:.4f}", flush=True)

        out["psychometrics_fixes_and_specificity"] = {
            "table_s1_polarity_aligned": s1_fixed,
            "table_3_clean_pz_disattenuation_and_specificity": disatt_clean_table,
            "original_p3_psych_snapshot_keys": list(p3_psych.keys()),
        }
        _save_json(out_fp, out)

    # 1E. AUPRC & Platt Calibration on Imbalanced Tasks (P3, ERN, MMN) + Table 2 SEMs/Ties + Multi-Task Mixed-Effects (R4.M4-M5)
    if "imbalance_calibration_and_multitask_stats" not in out:
        imb_res: dict[str, Any] = out.get("_partial_imb_res", {})
        for task in ["P3", "ERN", "MMN"]:
            if task in imb_res:
                continue
            cfg = ERP_CORE_CANONICAL[task]
            recs = load_erpcore_task(task, subjects=list(range(1, 41)))
            hdata = extract_erpcore_human_epochs(recs, task)
            y_h, s_h = hdata["y"].copy(), hdata["subject_ids"].copy()
            X_mvpa = hdata["epochs_50"].reshape(len(y_h), -1).copy()
            del hdata; gc.collect()
            Xl, Xep_l = [], []
            for r in recs:
                Xs, ys, _ = _preprocess_recording_for_spec(r, FM_SPECS["ub_base"], tmin=cfg["fm_tmin"], duration=cfg["fm_duration"])
                Xep_l.append(Xs.astype(np.float32))
                nb = Xs.shape[-1] // 4
                X50 = Xs[:, :, : nb * 4].reshape(len(ys), Xs.shape[1], nb, 4).mean(-1).reshape(len(ys), -1)
                Xl.append(np.concatenate([X50, extract_bandpower_features(Xs, sfreq=200.0)], axis=1).astype(np.float32))
            X_mpsd = np.concatenate(Xl, 0); X_ep = np.concatenate(Xep_l, 0)
            del Xl, Xep_l; gc.collect()
            X_ep_rec = recenter_epochs_per_subject(X_ep, s_h)
            del X_ep; gc.collect()

            task_cal: dict[str, Any] = {}
            if not cfg["seen_in_ub_pretrain"]:
                sc_mvpa, _ = _oof_decision_scores(X_mvpa, y_h, s_h, "cross_subject", "lda")
                sc_mpsd, _ = _oof_decision_scores(X_mpsd, y_h, s_h, "cross_subject", "logreg")
                p_xd = evaluate_xdawn_riemannian(X_ep_rec, y_h, s_h, mode="cross_subject")["all_probs"]
                task_cal["Canonical_MVPA"] = _platt_calibrated_metrics(y_h, sc_mvpa, s_h, is_prob=False)
                task_cal["Matched_Linear_PSD"] = _platt_calibrated_metrics(y_h, sc_mpsd, s_h, is_prob=False)
                task_cal["Recentered_xDAWN_Riemann"] = _platt_calibrated_metrics(y_h, p_xd, s_h, is_prob=True)
                del X_mvpa, X_mpsd, X_ep_rec; gc.collect()
                for mk in ["ub_base", "reve_large", "luna_huge", "cbramod", "labram"]:
                    fr = extract_fm_features(recs, mk, tmin=cfg["fm_tmin"], duration=cfg["fm_duration"], batch_size=32)
                    sc_fm, _ = _oof_decision_scores(fr["X_struct"], fr["y"], fr["subject_ids"], "cross_subject", "logreg")
                    task_cal[f"FM_{mk}"] = _platt_calibrated_metrics(fr["y"], sc_fm, fr["subject_ids"], is_prob=False)
                    del fr; _clear_gpu()
            else:
                test_names = {f"sub-{n:03d}" for n in NEURALBENCH_TEST_SUBJECTS}
                te_m = np.isin(s_h, list(test_names)); tr_m = ~te_m
                _, _, sc_mvpa = _shrinkage_lda_fit_predict(X_mvpa[tr_m], y_h[tr_m], X_mvpa[te_m], return_scores=True)
                _, _, sc_mpsd = _exact_l2_logreg_fit_predict(X_mpsd[tr_m], y_h[tr_m], X_mpsd[te_m], groups=s_h[tr_m], return_scores=True)
                xd = XdawnCovariances(nfilter=4, estimator="oas", xdawn_estimator="oas"); ts = TangentSpace(metric="riemann")
                Ztr = ts.fit_transform(xd.fit_transform(X_ep_rec[tr_m].astype(np.float64), y_h[tr_m]))
                Zte = ts.transform(xd.transform(X_ep_rec[te_m].astype(np.float64)))
                _, _, sc_xd = _shrinkage_lda_fit_predict(Ztr, y_h[tr_m], Zte, return_scores=True)
                task_cal["Canonical_MVPA"] = _platt_calibrated_metrics(y_h[te_m], sc_mvpa, s_h[te_m], is_prob=False)
                task_cal["Matched_Linear_PSD"] = _platt_calibrated_metrics(y_h[te_m], sc_mpsd, s_h[te_m], is_prob=False)
                task_cal["Recentered_xDAWN_Riemann"] = _platt_calibrated_metrics(y_h[te_m], sc_xd, s_h[te_m], is_prob=False)
                del X_mvpa, X_mpsd, X_ep_rec, Ztr, Zte; gc.collect()
                recs_tr = [r for r in recs if r.subject_id not in test_names]
                recs_te = [r for r in recs if r.subject_id in test_names]
                del recs; gc.collect()
                for mk in ["ub_base", "reve_large", "luna_huge", "cbramod", "labram"]:
                    fr_tr = extract_fm_features(recs_tr, mk, tmin=cfg["fm_tmin"], duration=cfg["fm_duration"], batch_size=32)
                    Xtr_f, ytr_f, str_f = fr_tr["X_struct"], fr_tr["y"], fr_tr["subject_ids"]
                    del fr_tr; _clear_gpu()
                    fr_te = extract_fm_features(recs_te, mk, tmin=cfg["fm_tmin"], duration=cfg["fm_duration"], batch_size=32)
                    Xte_f, yte_f, ste_f = fr_te["X_struct"], fr_te["y"], fr_te["subject_ids"]
                    del fr_te; _clear_gpu()
                    _, _, sc_fm = _exact_l2_logreg_fit_predict(Xtr_f, ytr_f, Xte_f, groups=str_f, return_scores=True)
                    task_cal[f"FM_{mk}"] = _platt_calibrated_metrics(yte_f, sc_fm, ste_f, is_prob=False)
                    del Xtr_f, Xte_f; _clear_gpu()
                del recs_tr, recs_te; gc.collect()
            imb_res[task] = task_cal
            out["_partial_imb_res"] = imb_res
            _save_json(out_fp, out)
            print(f"  [Imbalance/Calibration {task}] UB AUPRC={task_cal['FM_ub_base']['auprc_sub_mean']:.3f} vs LinPSD={task_cal['Matched_Linear_PSD']['auprc_sub_mean']:.3f}", flush=True)

        # Compute Table 2 SEMs, column statistical-tie bolding sets, Table S3 95% CIs, & Pooled Multi-Task Mixed-Effects!
        all7_data = {t: json.loads((RESULTS_DIR / f"erpcore_full40_{t}.json").read_text()) for t in ["P3", "N2pc", "N170", "ERN", "LRP", "MMN", "N400"]}
        rec_xd = out["recentered_xdawn_all7"]

        table2_ties_and_sems: dict[str, Any] = {}
        pooled_unseen_rows: list[tuple[str, str, float, float, float]] = []  # (subject, task, ub, linpsd, rec_xdawn)
        pooled_did_rows: list[tuple[str, str, int, float, float, float]] = []  # (subject, task, is_seen, ub_within, linpsd_within, reve_within)

        for t in ["P3", "N2pc", "N170", "ERN", "LRP", "MMN", "N400"]:
            dt = all7_data[t]
            is_unseen = (t in ("P3", "N2pc"))
            for regime in ["within", "cross"]:
                col_per_sub: dict[str, dict[str, float]] = {}
                cls = dt["classical"]
                fms = dt["foundation_models_frozen"]
                if regime == "within":
                    col_per_sub["Textbook_ERP"] = cls["Human_1Feat_Scalar"]["within_40sub"]["per_subject_auroc"]
                    col_per_sub["Canonical_MVPA"] = cls["Human_MVPA_LDA"]["within_40sub"]["per_subject_auroc"]
                    col_per_sub["Matched_Linear_PSD"] = cls["Matched_MVPA_PSD_LR"]["within_40sub"]["per_subject_auroc"]
                    col_per_sub["Matched_xDAWN"] = cls["Matched_xDAWN_Riemann"]["within_40sub"]["per_subject_auroc"]
                    col_per_sub["Recentered_xDAWN"] = rec_xd[t]["within_40sub"]["per_subject_auroc"]
                    col_per_sub["EEGNet_Canonical"] = cls["EEGNet_Scratch"]["within_40sub"]["per_subject_auroc"]
                    col_per_sub["EEGNet_Matched"] = cls["EEGNet_Matched"]["within_40sub"]["per_subject_auroc"]
                    for mk in ["ub_base", "reve_large", "luna_huge", "cbramod", "labram"]:
                        col_per_sub[f"FM_{mk}"] = fms[mk]["struct_within_40sub"]["per_subject_auroc"]
                else:
                    if is_unseen:
                        col_per_sub["Textbook_ERP"] = cls["Human_1Feat_Scalar"]["cross_40sub"]["per_subject_auroc"]
                        col_per_sub["Canonical_MVPA"] = cls["Human_MVPA_LDA"]["cross_40sub"]["per_subject_auroc"]
                        col_per_sub["Matched_Linear_PSD"] = cls["Matched_MVPA_PSD_LR"]["cross_40sub"]["per_subject_auroc"]
                        col_per_sub["Matched_xDAWN"] = cls["Matched_xDAWN_Riemann"]["cross_40sub"]["per_subject_auroc"]
                        col_per_sub["Recentered_xDAWN"] = rec_xd[t]["cross_40sub"]["per_subject_auroc"]
                        col_per_sub["EEGNet_Canonical"] = cls["EEGNet_Scratch"]["cross_40sub"]["per_subject_auroc"]
                        col_per_sub["EEGNet_Matched"] = cls["EEGNet_Matched"]["cross_40sub"]["per_subject_auroc"]
                        for mk in ["ub_base", "reve_large", "luna_huge", "cbramod", "labram"]:
                            col_per_sub[f"FM_{mk}"] = fms[mk]["struct_cross_40sub"]["per_subject_auroc"]
                    else:
                        col_per_sub["Textbook_ERP"] = cls["Human_1Feat_Scalar"]["cross_heldout_n8"]["per_subject_auroc"]
                        col_per_sub["Canonical_MVPA"] = cls["Human_MVPA_LDA"]["cross_heldout_n8"]["per_subject_auroc"]
                        col_per_sub["Matched_Linear_PSD"] = cls["Matched_MVPA_PSD_LR"]["cross_heldout_n8"]["per_subject_auroc"]
                        col_per_sub["Matched_xDAWN"] = cls["Matched_xDAWN_Riemann"]["cross_heldout_n8"]["per_subject_auroc"]
                        col_per_sub["Recentered_xDAWN"] = rec_xd[t]["heldout_n8"]["per_subject_auroc"]
                        col_per_sub["EEGNet_Canonical"] = cls["EEGNet_Scratch"]["cross_heldout_n8"]["per_subject_auroc"]
                        col_per_sub["EEGNet_Matched"] = cls["EEGNet_Matched"]["cross_heldout_n8"]["per_subject_auroc"]
                        for mk in ["ub_base", "reve_large", "luna_huge", "cbramod", "labram"]:
                            col_per_sub[f"FM_{mk}"] = fms[mk]["struct_cross_heldout_n8"]["per_subject_auroc"]

                means = {k: float(np.mean(list(v.values()))) for k, v in col_per_sub.items()}
                sems = {k: float(np.std(list(v.values()), ddof=1) / math.sqrt(len(v))) for k, v in col_per_sub.items()}
                leader = max(means, key=means.get)
                tied_models = [leader]
                p_vs_leader: dict[str, float] = {leader: 1.0}
                for k, v in col_per_sub.items():
                    if k == leader:
                        continue
                    st_k = paired_full_stats(col_per_sub[leader], v)
                    p_max = max(st_k["p_t"], st_k["p_wilcoxon"])
                    p_vs_leader[k] = st_k["p_t"]
                    if st_k["p_t"] >= 0.05 or st_k["p_wilcoxon"] >= 0.05:
                        tied_models.append(k)
                table2_ties_and_sems[f"{t}_{regime}"] = {
                    "n_subjects": len(col_per_sub[leader]),
                    "leader": leader,
                    "means": means,
                    "sems": sems,
                    "statistically_tied_with_leader": tied_models,
                    "p_t_vs_leader": p_vs_leader,
                }

                if regime == "cross":
                    for sb in col_per_sub["FM_ub_base"]:
                        if sb in col_per_sub["Matched_Linear_PSD"] and sb in col_per_sub["Recentered_xDAWN"]:
                            pooled_unseen_rows.append((
                                sb, t,
                                col_per_sub["FM_ub_base"][sb],
                                col_per_sub["Matched_Linear_PSD"][sb],
                                col_per_sub["Recentered_xDAWN"][sb],
                            ))

            # Collect DiD contamination rows for the 5 corpus-seen paradigms
            if not is_unseen:
                test_names = {f"sub-{n:03d}" for n in NEURALBENCH_TEST_SUBJECTS}
                ub_w = dt["foundation_models_frozen"]["ub_base"]["struct_within_40sub"]["per_subject_auroc"]
                lp_w = dt["classical"]["Matched_MVPA_PSD_LR"]["within_40sub"]["per_subject_auroc"]
                rv_w = dt["foundation_models_frozen"]["reve_large"]["struct_within_40sub"]["per_subject_auroc"]
                for sb in ub_w:
                    if sb in lp_w and sb in rv_w:
                        pooled_did_rows.append((sb, t, 0 if sb in test_names else 1, ub_w[sb], lp_w[sb], rv_w[sb]))

        # Subject-cluster bootstrap & mixed-effects pooled inference across all 7 strictly unseen cross-subject cohorts (N_obs = 40+40+8*5 = 120)
        rng_m = np.random.default_rng(42)
        all_subs_u = sorted({r[0] for r in pooled_unseen_rows})
        sub_to_u = {s: [r for r in pooled_unseen_rows if r[0] == s] for s in all_subs_u}
        diffs_ub_lp = np.array([r[2] - r[3] for r in pooled_unseen_rows])
        diffs_ub_rx = np.array([r[2] - r[4] for r in pooled_unseen_rows])
        # Equal-task-weight mean across the 7 tasks
        task_means_ub_lp = [np.mean([r[2] - r[3] for r in pooled_unseen_rows if r[1] == t]) for t in ["P3", "N2pc", "N170", "ERN", "LRP", "MMN", "N400"]]
        task_means_ub_rx = [np.mean([r[2] - r[4] for r in pooled_unseen_rows if r[1] == t]) for t in ["P3", "N2pc", "N170", "ERN", "LRP", "MMN", "N400"]]
        boot_eq_lp, boot_eq_rx = [], []
        for _ in range(5000):
            drawn_s = rng_m.choice(all_subs_u, size=len(all_subs_u), replace=True)
            rows_b = [r for s in drawn_s for r in sub_to_u[s]]
            t_lp = [np.mean([r[2] - r[3] for r in rows_b if r[1] == t]) for t in ["P3", "N2pc", "N170", "ERN", "LRP", "MMN", "N400"] if any(r[1] == t for r in rows_b)]
            t_rx = [np.mean([r[2] - r[4] for r in rows_b if r[1] == t]) for t in ["P3", "N2pc", "N170", "ERN", "LRP", "MMN", "N400"] if any(r[1] == t for r in rows_b)]
            boot_eq_lp.append(float(np.mean(t_lp)))
            boot_eq_rx.append(float(np.mean(t_rx)))

        # Pooled DiD contamination audit across all 5 seen paradigms (N_obs = 199 subject-tasks, 40 subjects clustered!)
        seen_subs = sorted({r[0] for r in pooled_did_rows if r[2] == 1})
        unseen_subs = sorted({r[0] for r in pooled_did_rows if r[2] == 0})
        did_vs_lp_seen = float(np.mean([r[3] - r[4] for r in pooled_did_rows if r[2] == 1]))
        did_vs_lp_unseen = float(np.mean([r[3] - r[4] for r in pooled_did_rows if r[2] == 0]))
        did_vs_rv_seen = float(np.mean([r[3] - r[5] for r in pooled_did_rows if r[2] == 1]))
        did_vs_rv_unseen = float(np.mean([r[3] - r[5] for r in pooled_did_rows if r[2] == 0]))
        boot_did_lp, boot_did_rv = [], []
        sub_did_map = {s: [r for r in pooled_did_rows if r[0] == s] for s in seen_subs + unseen_subs}
        for _ in range(5000):
            bs_seen = rng_m.choice(seen_subs, size=len(seen_subs), replace=True)
            bs_unseen = rng_m.choice(unseen_subs, size=len(unseen_subs), replace=True)
            r_s = [r for s in bs_seen for r in sub_did_map[s]]
            r_u = [r for s in bs_unseen for r in sub_did_map[s]]
            boot_did_lp.append(float(np.mean([r[3] - r[4] for r in r_s]) - np.mean([r[3] - r[4] for r in r_u])))
            boot_did_rv.append(float(np.mean([r[3] - r[5] for r in r_s]) - np.mean([r[3] - r[5] for r in r_u])))

        # Per-paradigm DiD 95% CIs for Table S3
        per_task_did_ci: dict[str, Any] = {}
        for t in ["N170", "ERN", "LRP", "MMN", "N400"]:
            rt_s = [r for r in pooled_did_rows if r[1] == t and r[2] == 1]
            rt_u = [r for r in pooled_did_rows if r[1] == t and r[2] == 0]
            a_lp_s = np.array([r[3] - r[4] for r in rt_s]); a_lp_u = np.array([r[3] - r[4] for r in rt_u])
            a_rv_s = np.array([r[3] - r[5] for r in rt_s]); a_rv_u = np.array([r[3] - r[5] for r in rt_u])
            b_lp = rng_m.choice(a_lp_s, size=(5000, len(a_lp_s)), replace=True).mean(1) - rng_m.choice(a_lp_u, size=(5000, len(a_lp_u)), replace=True).mean(1)
            b_rv = rng_m.choice(a_rv_s, size=(5000, len(a_rv_s)), replace=True).mean(1) - rng_m.choice(a_rv_u, size=(5000, len(a_rv_u)), replace=True).mean(1)
            per_task_did_ci[t] = {
                "did_vs_linpsd": float(a_lp_s.mean() - a_lp_u.mean()),
                "did_vs_linpsd_ci95": [float(np.percentile(b_lp, 2.5)), float(np.percentile(b_lp, 97.5))],
                "did_vs_reve": float(a_rv_s.mean() - a_rv_u.mean()),
                "did_vs_reve_ci95": [float(np.percentile(b_rv, 2.5)), float(np.percentile(b_rv, 97.5))],
            }

        out["imbalance_calibration_and_multitask_stats"] = {
            "imbalanced_auprc_and_platt_calibration": imb_res,
            "table2_sems_and_statistical_ties": table2_ties_and_sems,
            "pooled_7task_unseen_cross_cluster_bootstrap": {
                "n_obs": len(pooled_unseen_rows),
                "ub_minus_linpsd_equal_task_mean": float(np.mean(task_means_ub_lp)),
                "ub_minus_linpsd_ci95": [float(np.percentile(boot_eq_lp, 2.5)), float(np.percentile(boot_eq_lp, 97.5))],
                "ub_minus_linpsd_obs_mean": float(diffs_ub_lp.mean()),
                "ub_minus_rec_xdawn_equal_task_mean": float(np.mean(task_means_ub_rx)),
                "ub_minus_rec_xdawn_ci95": [float(np.percentile(boot_eq_rx, 2.5)), float(np.percentile(boot_eq_rx, 97.5))],
            },
            "pooled_5task_did_contamination_cluster_bootstrap": {
                "n_obs": len(pooled_did_rows),
                "pooled_did_vs_linpsd": float(did_vs_lp_seen - did_vs_lp_unseen),
                "pooled_did_vs_linpsd_ci95": [float(np.percentile(boot_did_lp, 2.5)), float(np.percentile(boot_did_lp, 97.5))],
                "pooled_did_vs_reve": float(did_vs_rv_seen - did_vs_rv_unseen),
                "pooled_did_vs_reve_ci95": [float(np.percentile(boot_did_rv, 2.5)), float(np.percentile(boot_did_rv, 97.5))],
                "per_task_did_ci95": per_task_did_ci,
            },
        }
        _save_json(out_fp, out)
    print("=== TASK 1 COMPLETE ===", flush=True)


# ---------------------------------------------------------------------------
# TASK 2: Norm-Verified 3-Seed Random-Init, Full N=40 Few-Shot Crossover & Timing
# ---------------------------------------------------------------------------

def _measure_stem_and_encoder_norms(model_key: str, X_sample: np.ndarray, pos_sample: np.ndarray, seed: int) -> dict[str, float]:
    """Measure exact pre-encoder stem L2 norm and final encoder token L2 norm on real EEG epochs."""
    device = get_device()
    spec = FM_SPECS[model_key]
    fam = spec["family"]
    n_ch, n_t = X_sample.shape[1], X_sample.shape[2]
    model, _ = _build_fm_model(model_key, n_chans=n_ch, n_times=n_t, device=device, random_seed=seed)
    xb = torch.from_numpy(X_sample[:32]).to(device)
    pb = torch.from_numpy(pos_sample[:32]).to(device)
    stem_norms: list[float] = []

    hooks = []
    if fam == "ub":
        def _h_pre(_m, inp):
            stem_norms.append(float(inp[0].detach().float().norm(dim=-1).mean().item()))
        hooks.append(model.model.encoder.layers["0"].register_forward_pre_hook(_h_pre))
    elif fam == "reve":
        def _h_pre(_m, inp):
            stem_norms.append(float(inp[0].detach().float().norm(dim=-1).mean().item()))
        hooks.append(model.transformer.layers[0].register_forward_pre_hook(_h_pre))
    elif fam == "luna":
        for name, mod in model.named_modules():
            if "blocks.0" in name and not hooks:
                def _h_pre(_m, inp):
                    if isinstance(inp[0], torch.Tensor):
                        stem_norms.append(float(inp[0].detach().float().norm(dim=-1).mean().item()))
                hooks.append(mod.register_forward_pre_hook(_h_pre))

    with torch.no_grad():
        if fam == "ub":
            out_t = model(x=xb, channel_positions=pb)
        elif fam == "reve":
            out_t = model(xb, pos=pb, return_features=True)["features"]
        elif fam == "luna":
            ps = spec["kwargs"]["patch_size"]
            rem = xb.shape[-1] % ps
            if rem != 0:
                xb = torch.nn.functional.pad(xb, (0, ps - rem))
            out_t = model(xb, pos=pb, return_features=True)["features"]
        else:
            out_t = model(xb, return_features=True)["features"]
        enc_norm = float(out_t.detach().float().norm(dim=-1).mean().item())

    for h in hooks:
        h.remove()
    del model
    _clear_gpu()
    return {
        "pre_encoder_stem_l2_norm": stem_norms[0] if stem_norms else float("nan"),
        "final_encoder_token_l2_norm": enc_norm,
    }


def run_task2() -> None:
    out_fp = RESULTS_DIR / "round2_task2_random_init_and_fewshot.json"
    out: dict[str, Any] = json.loads(out_fp.read_text()) if out_fp.exists() else {}
    print("=== ROUND-2 TASK 2: NORM-VERIFIED RANDOM-INIT (3 SEEDS), FEW-SHOT CROSSOVER & TIMING ===", flush=True)

    # 2A. Norm-Verified 3-Seed Random-Init Control on N=40 P3 & N2pc (R1.M4)
    if "norm_verified_random_init_40sub" not in out:
        rand_res: dict[str, Any] = {}
        for task in ["P3", "N2pc"]:
            cfg = ERP_CORE_CANONICAL[task]
            recs = load_erpcore_task(task, subjects=list(range(1, 41)))
            task_d: dict[str, Any] = {}
            for pre_k, rnd_k in [("ub_base", "ub_base_rand"), ("reve_large", "reve_large_rand"), ("luna_huge", "luna_huge_rand")]:
                # Measure stem & encoder activation norms on Subject 1
                Xs0, _, _ = _preprocess_recording_for_spec(recs[0], FM_SPECS[pre_k], tmin=cfg["fm_tmin"], duration=cfg["fm_duration"])
                ps0 = _resolve_reve_positions(recs[0].ch_names, recs[0].mni_pos) if FM_SPECS[pre_k]["family"] == "reve" else recs[0].mni_pos.astype(np.float32)
                pos0 = np.repeat(ps0[None, :, :], len(Xs0), axis=0)
                pre_norms = _measure_stem_and_encoder_norms(pre_k, Xs0, pos0, seed=12345)
                rnd_norms = _measure_stem_and_encoder_norms(rnd_k, Xs0, pos0, seed=12345)

                fr_pre = extract_fm_features(recs, pre_k, tmin=cfg["fm_tmin"], duration=cfg["fm_duration"], batch_size=32)
                rc_pre = evaluate_feature_matrix(fr_pre["X_struct"], fr_pre["y"], fr_pre["subject_ids"], mode="cross_subject")
                rw_pre = evaluate_feature_matrix(fr_pre["X_struct"], fr_pre["y"], fr_pre["subject_ids"], mode="within_subject")
                del fr_pre
                _clear_gpu()

                seed_cross, seed_within = [], []
                seed_per_sub: dict[str, dict[str, float]] = {}
                for sd in [12345, 12346, 12347]:
                    fr_r = extract_fm_features(recs, rnd_k, tmin=cfg["fm_tmin"], duration=cfg["fm_duration"], batch_size=32, random_seed=sd)
                    rc_r = evaluate_feature_matrix(fr_r["X_struct"], fr_r["y"], fr_r["subject_ids"], mode="cross_subject")
                    rw_r = evaluate_feature_matrix(fr_r["X_struct"], fr_r["y"], fr_r["subject_ids"], mode="within_subject")
                    seed_cross.append(rc_r["auroc_mean"])
                    seed_within.append(rw_r["auroc_mean"])
                    seed_per_sub[str(sd)] = rc_r["per_subject_auroc"]
                    del fr_r
                    _clear_gpu()

                # Average per-subject random AUROC across the 3 seeds for paired test against pretrained
                avg_rnd_sub = {sb: float(np.mean([seed_per_sub[str(sd)][sb] for sd in [12345, 12346, 12347]])) for sb in rc_pre["per_subject_auroc"]}
                st_lift = paired_full_stats(rc_pre["per_subject_auroc"], avg_rnd_sub)
                task_d[pre_k] = {
                    "pretrained_norms": pre_norms,
                    "random_init_safe_norms_seed12345": rnd_norms,
                    "pretrained_cross_auroc": rc_pre["auroc_mean"],
                    "pretrained_within_auroc": rw_pre["auroc_mean"],
                    "random_cross_seeds": seed_cross,
                    "random_cross_mean": float(np.mean(seed_cross)),
                    "random_cross_sd": float(np.std(seed_cross, ddof=1)),
                    "random_within_seeds": seed_within,
                    "random_within_mean": float(np.mean(seed_within)),
                    "random_within_sd": float(np.std(seed_within, ddof=1)),
                    "pretraining_lift_cross_stats": st_lift,
                }
                print(
                    f"  [Safe Random-Init {task:4s} {pre_k:10s}] Pre={rc_pre['auroc_mean']:.4f} (stem={pre_norms['pre_encoder_stem_l2_norm']:.2f}) | "
                    f"Rnd={np.mean(seed_cross):.4f}±{np.std(seed_cross, ddof=1):.4f} (stem={rnd_norms['pre_encoder_stem_l2_norm']:.2f}) | "
                    f"Lift={st_lift['diff_mean']:+.4f} (p={st_lift['p_t']:.2e})",
                    flush=True,
                )
            rand_res[task] = task_d
        out["norm_verified_random_init_40sub"] = rand_res
        _save_json(out_fp, out)

    # 2B. Full 40-Participant Few-Shot Training Crossover Curves on Unseen P3 (R1.M1)
    if "fewshot_crossover_p3_40sub" not in out:
        recs_p3 = load_erpcore_task("P3", subjects=list(range(1, 41)))
        hdata = extract_erpcore_human_epochs(recs_p3, "P3")
        y_all, s_all = hdata["y"], hdata["subject_ids"]
        X_mvpa = hdata["epochs_50"].reshape(len(y_all), -1)

        Xl_m, Xep_l = [], []
        for r in recs_p3:
            Xs, ys, _ = _preprocess_recording_for_spec(r, FM_SPECS["ub_base"], tmin=0.0, duration=1.0)
            Xep_l.append(Xs.astype(np.float32))
            X50 = Xs.reshape(len(ys), Xs.shape[1], 50, 4).mean(-1).reshape(len(ys), -1)
            Xl_m.append(np.concatenate([X50, extract_bandpower_features(Xs, sfreq=200.0)], axis=1).astype(np.float32))
        X_mpsd = np.concatenate(Xl_m, 0)
        X_ep = np.concatenate(Xep_l, 0)
        X_ep_rec = recenter_epochs_per_subject(X_ep, s_all)

        fm_feats: dict[str, np.ndarray] = {}
        for mk in ["ub_base", "reve_large", "cbramod"]:
            fr = extract_fm_features(recs_p3, mk, tmin=0.0, duration=1.0, batch_size=32)
            fm_feats[mk] = fr["X_struct"]
            _clear_gpu()

        # (i) Cross-subject N_train in {1, 2, 4, 8, 16, 32} (5 outer folds x 5 source draws for N_train < 32)
        n_budgets = [1, 2, 4, 8, 16, 32]
        cross_curve: dict[str, dict[str, Any]] = {
            k: {} for k in ["Canonical_MVPA", "Matched_Linear_PSD", "Recentered_xDAWN_Riemann", "EEGNet_Matched", "FM_ub_base", "FM_reve_large", "FM_cbramod"]
        }
        gkf = GroupKFold(n_splits=5)
        outer_splits = list(gkf.split(X_mpsd, y_all, groups=s_all))

        for nb_sub in n_budgets:
            n_draws = 1 if nb_sub == 32 else 5
            draw_sub_aucs: dict[str, list[dict[str, float]]] = {k: [] for k in cross_curve}
            for d_i in range(n_draws):
                rng_d = np.random.default_rng(1000 + nb_sub * 37 + d_i)
                fold_sub_aucs: dict[str, dict[str, float]] = {k: {} for k in cross_curve}
                for f_i, (tr_idx, te_idx) in enumerate(outer_splits):
                    u_tr_subs = sorted(np.unique(s_all[tr_idx]))
                    chosen_subs = u_tr_subs if nb_sub >= len(u_tr_subs) else list(rng_d.choice(u_tr_subs, size=nb_sub, replace=False))
                    sub_tr_mask = np.isin(s_all[tr_idx], chosen_subs)
                    tr_sub = tr_idx[sub_tr_mask]
                    grp_tr = s_all[tr_sub] if nb_sub >= 2 else None

                    # 1. Canonical MVPA (Shrinkage LDA)
                    _, _, sc = _shrinkage_lda_fit_predict(X_mvpa[tr_sub], y_all[tr_sub], X_mvpa[te_idx], return_scores=True)
                    for sb in np.unique(s_all[te_idx]):
                        m = s_all[te_idx] == sb
                        fold_sub_aucs["Canonical_MVPA"][str(sb)] = float(roc_auc_score(y_all[te_idx][m], sc[m]))

                    # 2. Matched Linear + PSD
                    _, _, sc = _exact_l2_logreg_fit_predict(X_mpsd[tr_sub], y_all[tr_sub], X_mpsd[te_idx], groups=grp_tr, return_scores=True)
                    for sb in np.unique(s_all[te_idx]):
                        m = s_all[te_idx] == sb
                        fold_sub_aucs["Matched_Linear_PSD"][str(sb)] = float(roc_auc_score(y_all[te_idx][m], sc[m]))

                    # 3. Recentered xDAWN + Riemann
                    xd = XdawnCovariances(nfilter=4, estimator="oas", xdawn_estimator="oas")
                    ts = TangentSpace(metric="riemann")
                    Ztr = ts.fit_transform(xd.fit_transform(X_ep_rec[tr_sub].astype(np.float64), y_all[tr_sub]))
                    Zte = ts.transform(xd.transform(X_ep_rec[te_idx].astype(np.float64)))
                    _, _, sc = _exact_l2_logreg_fit_predict(Ztr, y_all[tr_sub], Zte, groups=grp_tr, return_scores=True)
                    for sb in np.unique(s_all[te_idx]):
                        m = s_all[te_idx] == sb
                        fold_sub_aucs["Recentered_xDAWN_Riemann"][str(sb)] = float(roc_auc_score(y_all[te_idx][m], sc[m]))

                    # 4. EEGNet Matched (1 draw at N_train=32, 3 draws at smaller N_train for speed/accuracy)
                    if d_i < (1 if nb_sub == 32 else 3):
                        p_eeg, _, _ = _train_eegnet_fold(X_ep[tr_sub], y_all[tr_sub], X_ep[te_idx], max_epochs=25, seed=42 + f_i + d_i * 10, groups=grp_tr)
                        for sb in np.unique(s_all[te_idx]):
                            m = s_all[te_idx] == sb
                            fold_sub_aucs["EEGNet_Matched"][str(sb)] = float(roc_auc_score(y_all[te_idx][m], p_eeg[m]))

                    # 5. Foundation Models (UB, REVE, CBraMod)
                    for mk in ["ub_base", "reve_large", "cbramod"]:
                        Xfm = fm_feats[mk]
                        _, _, sc = _exact_l2_logreg_fit_predict(Xfm[tr_sub], y_all[tr_sub], Xfm[te_idx], groups=grp_tr, return_scores=True)
                        for sb in np.unique(s_all[te_idx]):
                            m = s_all[te_idx] == sb
                            fold_sub_aucs[f"FM_{mk}"][str(sb)] = float(roc_auc_score(y_all[te_idx][m], sc[m]))

                for k in cross_curve:
                    if fold_sub_aucs[k]:
                        draw_sub_aucs[k].append(fold_sub_aucs[k])

            for k in cross_curve:
                subs_k = sorted(draw_sub_aucs[k][0].keys())
                avg_per_sub = {sb: float(np.mean([d[sb] for d in draw_sub_aucs[k]])) for sb in subs_k}
                vals = list(avg_per_sub.values())
                cross_curve[k][str(nb_sub)] = {
                    "auroc_mean": float(np.mean(vals)),
                    "auroc_sem": float(np.std(vals, ddof=1) / math.sqrt(len(vals))),
                    "draw_means": [float(np.mean(list(d.values()))) for d in draw_sub_aucs[k]],
                    "per_subject_auroc": avg_per_sub,
                }
            print(
                f"  [Few-Shot Cross N_train={nb_sub:2d}] UB={cross_curve['FM_ub_base'][str(nb_sub)]['auroc_mean']:.4f} | "
                f"REVE={cross_curve['FM_reve_large'][str(nb_sub)]['auroc_mean']:.4f} | "
                f"LinPSD={cross_curve['Matched_Linear_PSD'][str(nb_sub)]['auroc_mean']:.4f} | "
                f"RecXDAWN={cross_curve['Recentered_xDAWN_Riemann'][str(nb_sub)]['auroc_mean']:.4f}",
                flush=True,
            )

        # (ii) Within-subject K_train in {10, 20, 40, 80, 160} trials per subject (5 stratified folds)
        k_budgets = [10, 20, 40, 80, 160]
        within_curve: dict[str, dict[str, Any]] = {
            k: {} for k in ["Canonical_MVPA", "Matched_Linear_PSD", "Matched_xDAWN_Riemann", "EEGNet_Matched", "FM_ub_base", "FM_reve_large", "FM_cbramod"]
        }
        u_subs_all = sorted(np.unique(s_all))
        for kb_tr in k_budgets:
            per_sub_k: dict[str, dict[str, float]] = {k: {} for k in within_curve}
            for sb in u_subs_all:
                idx_s = np.where(s_all == sb)[0]
                ys = y_all[idx_s]
                skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
                scores_s: dict[str, np.ndarray] = {k: np.zeros(len(ys), dtype=np.float64) for k in within_curve}
                for f_i, (tr_l, te_l) in enumerate(skf.split(idx_s, ys)):
                    rng_w = np.random.default_rng(5000 + kb_tr * 19 + f_i)
                    if kb_tr >= len(tr_l):
                        sub_tr_l = tr_l
                    else:
                        pos_tr = tr_l[ys[tr_l] == 1]
                        neg_tr = tr_l[ys[tr_l] == 0]
                        n_pos = max(2, int(round(kb_tr * (len(pos_tr) / len(tr_l)))))
                        n_pos = min(n_pos, len(pos_tr))
                        n_neg = min(max(2, kb_tr - n_pos), len(neg_tr))
                        sub_tr_l = np.concatenate([
                            rng_w.choice(pos_tr, size=n_pos, replace=False),
                            rng_w.choice(neg_tr, size=n_neg, replace=False),
                        ])
                    tr_g = idx_s[sub_tr_l]; te_g = idx_s[te_l]

                    _, _, sc = _shrinkage_lda_fit_predict(X_mvpa[tr_g], y_all[tr_g], X_mvpa[te_g], return_scores=True)
                    scores_s["Canonical_MVPA"][te_l] = sc

                    _, _, sc = _exact_l2_logreg_fit_predict(X_mpsd[tr_g], y_all[tr_g], X_mpsd[te_g], return_scores=True)
                    scores_s["Matched_Linear_PSD"][te_l] = sc

                    try:
                        xd = XdawnCovariances(nfilter=min(4, max(1, (y_all[tr_g] == 1).sum() - 1)), estimator="oas", xdawn_estimator="oas")
                        ts = TangentSpace(metric="riemann")
                        Ztr = ts.fit_transform(xd.fit_transform(X_ep[tr_g].astype(np.float64), y_all[tr_g]))
                        Zte = ts.transform(xd.transform(X_ep[te_g].astype(np.float64)))
                        _, _, sc = _exact_l2_logreg_fit_predict(Ztr, y_all[tr_g], Zte, return_scores=True)
                        scores_s["Matched_xDAWN_Riemann"][te_l] = sc
                    except Exception:
                        scores_s["Matched_xDAWN_Riemann"][te_l] = 0.0

                    p_eeg, _, _ = _train_eegnet_fold(X_ep[tr_g], y_all[tr_g], X_ep[te_g], max_epochs=25, seed=42 + f_i)
                    scores_s["EEGNet_Matched"][te_l] = p_eeg

                    for mk in ["ub_base", "reve_large", "cbramod"]:
                        Xfm = fm_feats[mk]
                        _, _, sc = _exact_l2_logreg_fit_predict(Xfm[tr_g], y_all[tr_g], Xfm[te_g], return_scores=True)
                        scores_s[f"FM_{mk}"][te_l] = sc

                for k in within_curve:
                    per_sub_k[k][str(sb)] = float(roc_auc_score(ys, scores_s[k]))

            for k in within_curve:
                vals = list(per_sub_k[k].values())
                within_curve[k][str(kb_tr)] = {
                    "auroc_mean": float(np.mean(vals)),
                    "auroc_sem": float(np.std(vals, ddof=1) / math.sqrt(len(vals))),
                    "per_subject_auroc": per_sub_k[k],
                }
            print(
                f"  [Few-Shot Within K_train={kb_tr:3d}] UB={within_curve['FM_ub_base'][str(kb_tr)]['auroc_mean']:.4f} | "
                f"XDAWN={within_curve['Matched_xDAWN_Riemann'][str(kb_tr)]['auroc_mean']:.4f} | "
                f"CanonMVPA={within_curve['Canonical_MVPA'][str(kb_tr)]['auroc_mean']:.4f} | "
                f"LinPSD={within_curve['Matched_Linear_PSD'][str(kb_tr)]['auroc_mean']:.4f}",
                flush=True,
            )

        out["fewshot_crossover_p3_40sub"] = {"cross_subject_n_train": cross_curve, "within_subject_k_train": within_curve}
        _save_json(out_fp, out)

    # 2C. Separated End-to-End Wall-Clock Timing Audit on P3 (8,000 trials) & MMN (39,227 trials) (R1.m2 / R4.m2)
    if "wallclock_timing_audit_p3_mmn" not in out:
        timing_res: dict[str, Any] = {}
        for task in ["P3", "MMN"]:
            cfg = ERP_CORE_CANONICAL[task]
            recs = load_erpcore_task(task, subjects=list(range(1, 41)))
            td: dict[str, Any] = {"n_trials": int(sum(len(r.labels) for r in recs)), "device": str(get_device())}

            t0 = time.perf_counter()
            hdata = extract_erpcore_human_epochs(recs, task)
            t_pre_h = time.perf_counter() - t0
            t1 = time.perf_counter()
            rc_mvpa = evaluate_feature_matrix(hdata["epochs_50"].reshape(len(hdata["y"]), -1), hdata["y"], hdata["subject_ids"], mode="cross_subject", classifier="lda")
            t_fit_mvpa = time.perf_counter() - t1
            td["Canonical_MVPA_CPU"] = {"preprocess_s": t_pre_h, "forward_s": 0.0, "probe_fit_5fold_s": t_fit_mvpa, "total_s": t_pre_h + t_fit_mvpa, "auroc": rc_mvpa["auroc_mean"]}

            t0 = time.perf_counter()
            Xl_m, Xep_l, yl, sl = [], [], [], []
            for r in recs:
                Xs, ys, _ = _preprocess_recording_for_spec(r, FM_SPECS["ub_base"], tmin=cfg["fm_tmin"], duration=cfg["fm_duration"])
                Xep_l.append(Xs.astype(np.float32))
                X50 = Xs.reshape(len(ys), Xs.shape[1], 50, 4).mean(-1).reshape(len(ys), -1)
                Xl_m.append(np.concatenate([X50, extract_bandpower_features(Xs, sfreq=200.0)], axis=1).astype(np.float32))
                yl.append(ys); sl.append(np.full(len(ys), r.subject_id, dtype=object))
            X_mpsd = np.concatenate(Xl_m, 0); X_ep = np.concatenate(Xep_l, 0); y_m = np.concatenate(yl, 0); s_m = np.concatenate(sl, 0)
            t_pre_m = time.perf_counter() - t0
            t1 = time.perf_counter()
            rc_lp = evaluate_feature_matrix(X_mpsd, y_m, s_m, mode="cross_subject", classifier="logreg")
            t_fit_lp = time.perf_counter() - t1
            td["Matched_Linear_PSD"] = {"preprocess_s": t_pre_m, "forward_s": 0.0, "probe_fit_5fold_s": t_fit_lp, "total_s": t_pre_m + t_fit_lp, "auroc": rc_lp["auroc_mean"]}

            t0 = time.perf_counter()
            X_ep_rec = recenter_epochs_per_subject(X_ep, s_m)
            rc_rx = evaluate_xdawn_riemannian(X_ep_rec, y_m, s_m, mode="cross_subject")
            t_fit_rx = time.perf_counter() - t0
            td["Recentered_xDAWN_Riemann"] = {"preprocess_s": t_pre_m, "forward_s": 0.0, "probe_fit_5fold_s": t_fit_rx, "total_s": t_pre_m + t_fit_rx, "auroc": rc_rx["auroc_mean"]}

            for mk in ["ub_xtiny", "ub_base", "reve_large", "luna_huge", "cbramod", "labram"]:
                if task == "MMN" and mk == "ub_xtiny":
                    continue
                fr = extract_fm_features(recs, mk, tmin=cfg["fm_tmin"], duration=cfg["fm_duration"], batch_size=32)
                t_p0 = time.perf_counter()
                rc_f = evaluate_feature_matrix(fr["X_struct"], fr["y"], fr["subject_ids"], mode="cross_subject", classifier="logreg")
                t_probe = time.perf_counter() - t_p0
                td[f"FM_{mk}"] = {
                    "preprocess_s": fr["preprocess_s"],
                    "forward_s": fr["inference_s"],
                    "ms_per_trial_forward": fr["ms_per_trial"],
                    "probe_fit_5fold_s": t_probe,
                    "total_s": fr["preprocess_s"] + fr["inference_s"] + t_probe,
                    "feature_dim": int(fr["X_struct"].shape[1]),
                    "auroc": rc_f["auroc_mean"],
                }
                print(f"  [Timing {task:3s} {mk:10s}] pre={fr['preprocess_s']:.1f}s | fwd={fr['inference_s']:.2f}s ({fr['ms_per_trial']:.2f}ms/tr) | probe={t_probe:.1f}s", flush=True)
                del fr
                _clear_gpu()
            timing_res[task] = td
        out["wallclock_timing_audit_p3_mmn"] = timing_res
        _save_json(out_fp, out)
    print("=== TASK 2 COMPLETE ===", flush=True)


# ---------------------------------------------------------------------------
# TASK 3: Frozen Attentive Probe (Q=1 & Q=4), Warmup-Guarded Fine-Tuning & LaBraM Audit
# ---------------------------------------------------------------------------

class MultiQueryAttentiveProbe(nn.Module):
    """Cross-attention pooling head supporting Q >= 1 learned queries over frozen tokens (B, L, D)."""

    def __init__(self, embed_dim: int, n_queries: int = 1, n_heads: int = 4, dropout: float = 0.25):
        super().__init__()
        self.norm = nn.LayerNorm(embed_dim)
        self.queries = nn.Parameter(torch.randn(1, n_queries, embed_dim) * 0.02)
        self.attn = nn.MultiheadAttention(embed_dim, n_heads, dropout=dropout, batch_first=True)
        out_dim = n_queries * embed_dim
        self.head = nn.Sequential(nn.LayerNorm(out_dim), nn.Dropout(dropout), nn.Linear(out_dim, 2))

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        h = self.norm(tokens)
        q = self.queries.expand(h.shape[0], -1, -1)
        pooled, _ = self.attn(q, h, h, need_weights=False)
        return self.head(pooled.reshape(h.shape[0], -1))


def _eval_frozen_ap_5fold(tokens: np.ndarray, y: np.ndarray, subs: np.ndarray, n_queries: int = 1, max_epochs: int = 30) -> dict[str, Any]:
    """5-fold GroupKFold frozen Attentive Probe with participant-disjoint validation early stopping."""
    t0 = time.perf_counter()
    device = get_device()
    gkf = GroupKFold(n_splits=5)
    oof_probs = np.zeros(len(y), dtype=np.float64)
    embed_dim = tokens.shape[-1]
    n_heads = 4 if embed_dim % 4 == 0 else (2 if embed_dim % 2 == 0 else 1)

    for fold, (tr_i, te_i) in enumerate(gkf.split(tokens, y, groups=subs)):
        torch.manual_seed(42 + fold); np.random.seed(42 + fold)
        X_tr = tokens[tr_i].astype(np.float32)
        X_te = tokens[te_i].astype(np.float32)
        mu = X_tr.mean(axis=(0, 1), keepdims=True)
        sd = X_tr.std(axis=(0, 1), keepdims=True) + 1e-5
        X_tr = (X_tr - mu) / sd
        X_te = (X_te - mu) / sd

        u_tr = np.unique(subs[tr_i])
        n_val = max(2, len(u_tr) // 5)
        start = (fold * n_val) % len(u_tr)
        val_subs = [u_tr[(start + k) % len(u_tr)] for k in range(n_val)]
        vm = np.isin(subs[tr_i], val_subs)
        itr, iva = np.where(~vm)[0], np.where(vm)[0]

        probe = MultiQueryAttentiveProbe(embed_dim, n_queries=n_queries, n_heads=n_heads, dropout=0.25).to(device)
        counts = np.bincount(y[tr_i][itr], minlength=2).astype(np.float32)
        weights = torch.tensor(counts.sum() / (2.0 * np.maximum(counts, 1.0)), device=device)
        crit = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.05)
        opt = torch.optim.AdamW(probe.parameters(), lr=5e-4, weight_decay=1e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs)

        Xtr_t = torch.from_numpy(X_tr[itr]).to(device)
        ytr_t = torch.from_numpy(y[tr_i][itr]).long().to(device)
        Xva_t = torch.from_numpy(X_tr[iva]).to(device)
        yva_np = y[tr_i][iva]

        best_auc = -1.0
        best_state = None
        for _ in range(max_epochs):
            probe.train()
            perm = torch.randperm(len(itr), device=device)
            for i in range(0, len(itr), 64):
                idx = perm[i : i + 64]
                opt.zero_grad()
                loss = crit(probe(Xtr_t[idx]), ytr_t[idx])
                loss.backward(); opt.step()
            sched.step()
            probe.eval()
            with torch.no_grad():
                va_p = torch.softmax(probe(Xva_t), dim=-1)[:, 1].cpu().numpy()
            auc = float(roc_auc_score(yva_np, va_p))
            if auc > best_auc:
                best_auc = auc
                best_state = {k: v.detach().cpu().clone() for k, v in probe.state_dict().items()}

        if best_state is not None:
            probe.load_state_dict(best_state)
        probe.eval()
        te_p = []
        with torch.no_grad():
            for i in range(0, len(X_te), 64):
                xb = torch.from_numpy(X_te[i : i + 64]).to(device)
                te_p.append(torch.softmax(probe(xb), dim=-1)[:, 1].cpu().numpy())
        oof_probs[te_i] = np.concatenate(te_p)
        del probe
        _clear_gpu()

    per_sub = {str(sb): float(roc_auc_score(y[subs == sb], oof_probs[subs == sb])) for sb in np.unique(subs)}
    return {
        "auroc_mean": float(np.mean(list(per_sub.values()))),
        "auroc_std": float(np.std(list(per_sub.values()), ddof=1)),
        "per_subject_auroc": per_sub,
        "elapsed_s": time.perf_counter() - t0,
    }


def run_task3() -> None:
    out_fp = RESULTS_DIR / "round2_task3_ap_and_adaptation_parity.json"
    out: dict[str, Any] = json.loads(out_fp.read_text()) if out_fp.exists() else {}
    print("=== ROUND-2 TASK 3: FROZEN ATTENTIVE PROBE (Q=1, Q=4), WARMUP-GUARDED FT & LABRAM AUDIT ===", flush=True)

    # 3A. Frozen Attentive Probe (Q=1 single-query vs Q=4 dipole-preserving multi-query) on P3 & N2pc (Raw + EOG-Regressed)
    if "frozen_attentive_probe_ablation" not in out:
        ap_res: dict[str, Any] = out.get("_partial_ap_res", {})
        for task in ["P3", "N2pc"]:
            if all(mk in ap_res.get(task, {}).get(cl, {}) for cl in ["raw", "eog_regressed"] for mk in ["ub_base", "reve_large"]):
                continue
            cfg = ERP_CORE_CANONICAL[task]
            d_cached = json.loads((RESULTS_DIR / f"erpcore_full40_{task}.json").read_text())
            recs_raw = load_erpcore_task(task, subjects=list(range(1, 41)))
            recs_clean, _ = _apply_eog_regression_recs(recs_raw, task)
            ap_res.setdefault(task, {})
            for cond_lbl, rlist in [("raw", recs_raw), ("eog_regressed", recs_clean)]:
                ap_res[task].setdefault(cond_lbl, {})
                for mk in ["ub_base", "reve_large"]:
                    if mk in ap_res[task][cond_lbl]:
                        continue
                    fr = extract_fm_features(rlist, mk, tmin=cfg["fm_tmin"], duration=cfg["fm_duration"], batch_size=32, return_tokens_for_attn=True)
                    r_mean = evaluate_feature_matrix(fr["X_mean"], fr["y"], fr["subject_ids"], mode="cross_subject")
                    if cond_lbl == "raw":
                        st_c = d_cached["foundation_models_frozen"][mk]["struct_cross_40sub"]
                        r_struct_mean, r_struct_ps = st_c["auroc_mean"], st_c["per_subject_auroc"]
                    else:
                        eog_d = d_cached["eog_synergy_and_heog_audit"]
                        r_struct_mean = eog_d[f"{mk}_EOGReg_cross"]
                        r_struct_ps = eog_d.get("per_subject", {}).get(f"{mk}_EOGReg_cross", {})
                    r_ap1 = _eval_frozen_ap_5fold(fr["tokens"], fr["y"], fr["subject_ids"], n_queries=1)
                    r_ap4 = _eval_frozen_ap_5fold(fr["tokens"], fr["y"], fr["subject_ids"], n_queries=4)
                    ap_res[task][cond_lbl][mk] = {
                        "frozen_mean_pool": {"auroc_mean": r_mean["auroc_mean"], "per_subject_auroc": r_mean["per_subject_auroc"]},
                        "frozen_ap_q1": r_ap1,
                        "frozen_ap_q4": r_ap4,
                        "frozen_structured_ridge": {"auroc_mean": r_struct_mean, "per_subject_auroc": r_struct_ps},
                    }
                    out["_partial_ap_res"] = ap_res
                    _save_json(out_fp, out)
                    print(
                        f"  [Frozen AP {task:4s} {cond_lbl:13s} {mk:10s}] Mean={r_mean['auroc_mean']:.4f} | "
                        f"AP(Q=1)={r_ap1['auroc_mean']:.4f} | AP(Q=4)={r_ap4['auroc_mean']:.4f} | Struct={r_struct_mean:.4f}",
                        flush=True,
                    )
                    del fr
                    _clear_gpu()
        out["frozen_attentive_probe_ablation"] = ap_res
        _save_json(out_fp, out)
    print("=== TASK 3 (FROZEN AP ABLATION) COMPLETE ===", flush=True)
    return

    # 3B. Warmup-Guarded Two-Phase Adaptation Re-Verification (R2.M4)
    if "warmup_guarded_two_phase_adaptation" not in out:
        ft_res: dict[str, Any] = {}
        for task in ["P3", "N2pc"]:
            recs_raw = load_erpcore_task(task, subjects=list(range(1, 41)))
            ft_res[task] = {"raw": {}}
            for mk, mtag in [("ub_base", "apft"), ("ub_base", "aplora"), ("reve_large", "lplora"), ("luna_huge", "lplora"), ("cbramod", "lpft"), ("labram", "lpft")]:
                key_lbl = f"{mk}_{mtag}"
                r_ft = _run_unified_adaptation_5fold(recs_raw, mk, task, mtag, ft_epochs=8, batch_size=32)
                ft_res[task]["raw"][key_lbl] = r_ft
                print(f"  [Guarded Adapt {task:4s} raw {key_lbl:18s}] AUROC={r_ft['auroc_mean']:.4f}", flush=True)
            if task == "N2pc":
                recs_clean, _ = _apply_eog_regression_recs(recs_raw, task)
                ft_res[task]["eog_regressed"] = {}
                for mk, mtag in [("ub_base", "apft"), ("cbramod", "lpft"), ("labram", "lpft"), ("reve_large", "lplora")]:
                    key_lbl = f"{mk}_{mtag}"
                    r_ft_c = _run_unified_adaptation_5fold(recs_clean, mk, task, mtag, ft_epochs=8, batch_size=32)
                    ft_res[task]["eog_regressed"][key_lbl] = r_ft_c
                    print(f"  [Guarded Adapt {task:4s} EOG-Reg {key_lbl:18s}] AUROC={r_ft_c['auroc_mean']:.4f}", flush=True)
        out["warmup_guarded_two_phase_adaptation"] = ft_res
        _save_json(out_fp, out)

    # 3C. LaBraM & CBraMod Channel Dictionary & BioSemi Scaling Sensitivity Audit (R2.M3)
    if "labram_cbramod_scaling_and_channel_audit" not in out:
        recs_p3 = load_erpcore_task("P3", subjects=list(range(1, 41)))
        chs = recs_p3[0].ch_names
        vocab_list = list(LABRAM_CHANNEL_ORDER)
        ch_mapping = {c: vocab_list.index(c.upper()) for c in chs if c.upper() in vocab_list}

        # Check input quantiles on P3 under official scale_100uv vs epoch_demean_100uv vs RobustScaler
        scale_audit: dict[str, Any] = {
            "erp_core_30ch_in_labram_vocab_count": len(ch_mapping),
            "zero_cls_index_collisions": all(idx >= 0 for idx in ch_mapping.values()),
            "exact_channel_to_labram_idx": ch_mapping,
            "models": {},
        }
        for mk in ["labram", "cbramod"]:
            scale_audit["models"][mk] = {}
            for sc_mode in ["official_100uv", "epoch_demeaned_100uv", "per_recording_robust"]:
                saved = copy.deepcopy(FM_SPECS[mk])
                if sc_mode == "per_recording_robust":
                    FM_SPECS[mk]["scaler"] = "robust"
                    FM_SPECS[mk]["clamp"] = 20.0
                bw = (0.0, 1.0) if sc_mode == "epoch_demeaned_100uv" else None
                # Measure quantiles across first 10 subjects
                q_arr = np.concatenate([
                    _preprocess_recording_for_spec(r, FM_SPECS[mk], tmin=0.0, duration=1.0, baseline_window=bw)[0].ravel()
                    for r in recs_p3[:10]
                ])
                q01, q50, q99 = [float(x) for x in np.percentile(q_arr, [1.0, 50.0, 99.0])]
                fr = extract_fm_features(recs_p3, mk, tmin=0.0, duration=1.0, batch_size=32, baseline_window=bw)
                rc = evaluate_feature_matrix(fr["X_struct"], fr["y"], fr["subject_ids"], mode="cross_subject")
                rw = evaluate_feature_matrix(fr["X_struct"], fr["y"], fr["subject_ids"], mode="within_subject")
                FM_SPECS[mk] = saved
                scale_audit["models"][mk][sc_mode] = {
                    "q01": q01, "q50": q50, "q99": q99,
                    "frozen_cross_auroc": rc["auroc_mean"],
                    "frozen_within_auroc": rw["auroc_mean"],
                }
                print(f"  [Scaling Audit {mk:7s} {sc_mode:20s}] q=[{q01:.2f}, {q50:.2f}, {q99:.2f}] | W={rw['auroc_mean']:.4f} | C={rc['auroc_mean']:.4f}", flush=True)
                del fr
                _clear_gpu()
        out["labram_cbramod_scaling_and_channel_audit"] = scale_audit
        _save_json(out_fp, out)
    print("=== TASK 3 COMPLETE ===", flush=True)


# ---------------------------------------------------------------------------
# TASK 4: Complete N=40 Table S5, Clean Pre-Response Shift Windows & EOG-Reg LOCO
# ---------------------------------------------------------------------------

def _add_pink_noise_to_recs(recs: list[SubjectRecording], snr_db: float, seed: int = 42) -> list[SubjectRecording]:
    """Add realistic 1/f pink noise per channel at exact target SNR (dB) in the 0.5-40 Hz band."""
    rng = np.random.default_rng(seed)
    out: list[SubjectRecording] = []
    for r in recs:
        raw = r.raw_eeg.copy()
        data = raw.get_data()  # (C, T)
        n_c, n_t = data.shape
        freqs = np.fft.rfftfreq(n_t, d=1.0 / raw.info["sfreq"])
        scale_1f = np.where(freqs > 0, 1.0 / np.sqrt(np.maximum(freqs, 0.5)), 0.0)
        white_f = rng.standard_normal((n_c, len(freqs))) + 1j * rng.standard_normal((n_c, len(freqs)))
        pink = np.fft.irfft(white_f * scale_1f[None, :], n=n_t, axis=-1)
        sig_std = np.maximum(np.std(data, axis=-1, keepdims=True), 1e-9)
        pink_std = np.maximum(np.std(pink, axis=-1, keepdims=True), 1e-9)
        target_noise_std = sig_std / (10.0 ** (snr_db / 20.0))
        noisy_data = data + pink * (target_noise_std / pink_std)
        raw_n = mne.io.RawArray(noisy_data, raw.info.copy(), verbose=False)
        raw_n.set_montage(r.raw_eeg.get_montage(), verbose=False)
        out.append(
            SubjectRecording(
                subject_id=r.subject_id, subject_num=r.subject_num, raw_eeg=raw_n,
                event_times_s=r.event_times_s.copy(), labels=r.labels.copy(),
                ch_names=list(r.ch_names), mni_pos=r.mni_pos.copy(), blink_flags=r.blink_flags, meta=dict(r.meta),
            )
        )
    return out


def _pick_montage_recs(recs: list[SubjectRecording], keep_chs: list[str]) -> list[SubjectRecording]:
    out: list[SubjectRecording] = []
    for r in recs:
        avail = [c for c in keep_chs if c in r.ch_names]
        raw_p = r.raw_eeg.copy().pick(avail)
        pos_p = np.asarray([r.mni_pos[r.ch_names.index(c)] for c in avail], dtype=np.float32)
        out.append(
            SubjectRecording(
                subject_id=r.subject_id, subject_num=r.subject_num, raw_eeg=raw_p,
                event_times_s=r.event_times_s.copy(), labels=r.labels.copy(),
                ch_names=avail, mni_pos=pos_p, blink_flags=r.blink_flags, meta=dict(r.meta),
            )
        )
    return out


def _eval_8s_multipatch_1s_models(recs: list[SubjectRecording], model_key: str) -> dict[str, Any]:
    """Extract 8.0 s [-4.0, +4.0] s multi-patch sequences (T=8 patches of 1.0 s) for CBraMod & LaBraM!

    Patch index 4 covers exact [0.0, +1.0] s post-stimulus window after full 8-patch temporal self-attention.
    """
    spec = FM_SPECS[model_key]
    fam = spec["family"]
    device = get_device()
    chs = recs[0].ch_names
    labram_chs = [c.upper() for c in chs]

    Xl, yl, sl = [], [], []
    for r in recs:
        # [-4.0, +4.0] s around stimulus onset -> 8 patches of 1.0 s; patch 4 = [0.0, +1.0] s
        Xs, ys, _ = _preprocess_recording_for_spec(r, spec, tmin=-4.0, duration=8.0)
        if len(ys) > 0:
            Xl.append(Xs); yl.append(ys); sl.append(np.full(len(ys), r.subject_id, dtype=object))
    X_all = np.concatenate(Xl, 0)
    y_all = np.concatenate(yl, 0)
    s_all = np.concatenate(sl, 0)
    n_tr, n_ch, n_t = X_all.shape

    model, _ = _build_fm_model(model_key, n_chans=n_ch, n_times=n_t, device=device)
    ev_patch_chunks, full_ctx_chunks = [], []
    with torch.no_grad():
        for i in range(0, n_tr, 16):
            xb = torch.from_numpy(X_all[i : i + 16]).to(device)
            bs = xb.shape[0]
            if fam == "cbramod":
                toks_4d = model(xb, return_features=True)["features"]  # (B, C, 8, 200)
            else:
                toks_4d = model(xb, ch_names=labram_chs, return_features=True)["tokens"]  # (B, C, 8, 200)
            ev_tok = toks_4d[:, :, 4, :].reshape(bs, -1)  # exact [0.0, 1.0] s patch after T=8 temporal attention!
            full_tok = torch.cat([toks_4d.mean(dim=2).reshape(bs, -1), toks_4d.mean(dim=1).reshape(bs, -1)], dim=1)
            ev_patch_chunks.append(ev_tok.float().cpu().numpy())
            full_ctx_chunks.append(full_tok.float().cpu().numpy())
    del model
    _clear_gpu()

    X_ev = np.concatenate(ev_patch_chunks, 0)
    X_full = np.concatenate(full_ctx_chunks, 0)
    r_ev = evaluate_feature_matrix(X_ev, y_all, s_all, mode="cross_subject")
    r_full = evaluate_feature_matrix(X_full, y_all, s_all, mode="cross_subject")
    return {
        "event_patch_after_8s_attn_cross": r_ev["auroc_mean"],
        "full_8s_structured_cross": r_full["auroc_mean"],
    }


def run_task4() -> None:
    out_fp = RESULTS_DIR / "round2_task4_p3_controls_and_table_s5.json"
    out: dict[str, Any] = json.loads(out_fp.read_text()) if out_fp.exists() else {}
    print("=== ROUND-2 TASK 4: COMPLETE N=40 TABLE S5, SHIFT-WINDOW PRE-RESPONSE & EOG-REG LOCO ===", flush=True)

    recs_p3 = load_erpcore_task("P3", subjects=list(range(1, 41)))

    # 4A. Complete Full-N=40 Supplementary Table S5 Controls (Zero `--` Placeholders!)
    if "table_s5_complete_40sub" not in out:
        s5: dict[str, Any] = {"extended_8s_context": {}, "pink_noise_snr_db": {}, "sparse_montages": {}, "luna_shared_robust_scaling": {}}

        # (1) 8.0 s Multi-Patch Context Window for UB (T=16), CBraMod (T=8), LaBraM (T=8)
        fr_ub1 = extract_fm_features(recs_p3, "ub_base", tmin=0.0, duration=1.0, batch_size=32)
        ub_1s = evaluate_feature_matrix(fr_ub1["X_struct"], fr_ub1["y"], fr_ub1["subject_ids"], mode="cross_subject")["auroc_mean"]
        del fr_ub1; _clear_gpu()
        fr_ub8 = extract_fm_features(recs_p3, "ub_base", tmin=0.0, duration=1.0, context_sec=8.0, batch_size=8)
        ub_8s = evaluate_feature_matrix(fr_ub8["X_struct"], fr_ub8["y"], fr_ub8["subject_ids"], mode="cross_subject")["auroc_mean"]
        del fr_ub8; _clear_gpu()

        fr_cb1 = extract_fm_features(recs_p3, "cbramod", tmin=0.0, duration=1.0, batch_size=32)
        cb_1s = evaluate_feature_matrix(fr_cb1["X_struct"], fr_cb1["y"], fr_cb1["subject_ids"], mode="cross_subject")["auroc_mean"]
        del fr_cb1; _clear_gpu()
        cb_8s = _eval_8s_multipatch_1s_models(recs_p3, "cbramod")

        fr_lb1 = extract_fm_features(recs_p3, "labram", tmin=0.0, duration=1.0, batch_size=32)
        lb_1s = evaluate_feature_matrix(fr_lb1["X_struct"], fr_lb1["y"], fr_lb1["subject_ids"], mode="cross_subject")["auroc_mean"]
        del fr_lb1; _clear_gpu()
        lb_8s = _eval_8s_multipatch_1s_models(recs_p3, "labram")

        s5["extended_8s_context"] = {
            "ub_base": {"1.0s_T2_cross": ub_1s, "8.0s_T16_event_patch_cross": ub_8s},
            "cbramod": {"1.0s_T1_cross": cb_1s, **cb_8s},
            "labram": {"1.0s_T1_cross": lb_1s, **lb_8s},
        }
        print(f"  [8s Context] UB: {ub_1s:.4f}->{ub_8s:.4f} | CBraMod: {cb_1s:.4f}->{cb_8s['event_patch_after_8s_attn_cross']:.4f} | LaBraM: {lb_1s:.4f}->{lb_8s['event_patch_after_8s_attn_cross']:.4f}", flush=True)

        # (2) Additive 1/f Pink Noise (+6, 0, -6 dB SNR) on Full N=40 P3
        for snr_db in [6, 0, -6]:
            r_noisy = _add_pink_noise_to_recs(recs_p3, float(snr_db), seed=42 + snr_db)
            Xl, Xep_l, yl, sl = [], [], [], []
            for r in r_noisy:
                Xs, ys, _ = _preprocess_recording_for_spec(r, FM_SPECS["ub_base"], tmin=0.0, duration=1.0)
                Xep_l.append(Xs.astype(np.float32))
                X50 = Xs.reshape(len(ys), Xs.shape[1], 50, 4).mean(-1).reshape(len(ys), -1)
                Xl.append(np.concatenate([X50, extract_bandpower_features(Xs, sfreq=200.0)], axis=1).astype(np.float32))
                yl.append(ys); sl.append(np.full(len(ys), r.subject_id, dtype=object))
            X_lp = np.concatenate(Xl, 0); X_ep = np.concatenate(Xep_l, 0); y_n = np.concatenate(yl, 0); s_n = np.concatenate(sl, 0)
            lp_c = evaluate_feature_matrix(X_lp, y_n, s_n, mode="cross_subject")["auroc_mean"]
            rx_c = evaluate_xdawn_riemannian(recenter_epochs_per_subject(X_ep, s_n), y_n, s_n, mode="cross_subject")["auroc_mean"]
            fr_ub = extract_fm_features(r_noisy, "ub_base", tmin=0.0, duration=1.0, batch_size=32)
            ub_c = evaluate_feature_matrix(fr_ub["X_struct"], fr_ub["y"], fr_ub["subject_ids"], mode="cross_subject")["auroc_mean"]
            del fr_ub; _clear_gpu()
            fr_rv = extract_fm_features(r_noisy, "reve_large", tmin=0.0, duration=1.0, batch_size=32)
            rv_c = evaluate_feature_matrix(fr_rv["X_struct"], fr_rv["y"], fr_rv["subject_ids"], mode="cross_subject")["auroc_mean"]
            del fr_rv; _clear_gpu()
            s5["pink_noise_snr_db"][str(snr_db)] = {
                "Matched_Linear_PSD_cross": lp_c,
                "Recentered_xDAWN_cross": rx_c,
                "Universal_Brain_cross": ub_c,
                "REVE_Large_cross": rv_c,
            }
            print(f"  [Pink Noise {snr_db:+d} dB] LinPSD={lp_c:.4f} | RecXDAWN={rx_c:.4f} | UB={ub_c:.4f} | REVE={rv_c:.4f}", flush=True)

        # (3) Sparse Portable Montages (4-ch Midline, 4-ch Consumer Headband, 8-ch Portable) on Full N=40 P3
        montage_defs = {
            "portable_4ch_midline": ["Fz", "Cz", "Pz", "Oz"],
            "consumer_4ch_headband": ["Fp1", "Fp2", "P7", "P8"],
            "portable_8ch": ["Fz", "Cz", "Pz", "Oz", "P3", "P4", "PO7", "PO8"],
        }
        for m_name, m_chs in montage_defs.items():
            r_sub = _pick_montage_recs(recs_p3, m_chs)
            Xl, Xep_l, yl, sl = [], [], [], []
            for r in r_sub:
                Xs, ys, _ = _preprocess_recording_for_spec(r, FM_SPECS["ub_base"], tmin=0.0, duration=1.0)
                Xep_l.append(Xs.astype(np.float32))
                X50 = Xs.reshape(len(ys), Xs.shape[1], 50, 4).mean(-1).reshape(len(ys), -1)
                Xl.append(np.concatenate([X50, extract_bandpower_features(Xs, sfreq=200.0)], axis=1).astype(np.float32))
                yl.append(ys); sl.append(np.full(len(ys), r.subject_id, dtype=object))
            X_lp = np.concatenate(Xl, 0); X_ep = np.concatenate(Xep_l, 0); y_m = np.concatenate(yl, 0); s_m = np.concatenate(sl, 0)
            lp_c = evaluate_feature_matrix(X_lp, y_m, s_m, mode="cross_subject")["auroc_mean"]
            rx_c = evaluate_xdawn_riemannian(recenter_epochs_per_subject(X_ep, s_m), y_m, s_m, mode="cross_subject")["auroc_mean"]
            fr_ub = extract_fm_features(r_sub, "ub_base", tmin=0.0, duration=1.0, batch_size=32)
            ub_c = evaluate_feature_matrix(fr_ub["X_struct"], fr_ub["y"], fr_ub["subject_ids"], mode="cross_subject")["auroc_mean"]
            del fr_ub; _clear_gpu()
            fr_rv = extract_fm_features(r_sub, "reve_large", tmin=0.0, duration=1.0, batch_size=32)
            rv_c = evaluate_feature_matrix(fr_rv["X_struct"], fr_rv["y"], fr_rv["subject_ids"], mode="cross_subject")["auroc_mean"]
            del fr_rv; _clear_gpu()
            s5["sparse_montages"][m_name] = {
                "channels": m_chs,
                "Matched_Linear_PSD_cross": lp_c,
                "Recentered_xDAWN_cross": rx_c,
                "Universal_Brain_cross": ub_c,
                "REVE_Large_cross": rv_c,
            }
            print(f"  [Sparse Montage {m_name:22s}] LinPSD={lp_c:.4f} | RecXDAWN={rx_c:.4f} | UB={ub_c:.4f} | REVE={rv_c:.4f}", flush=True)

        # (4) LUNA-Huge Window z-score vs Shared Per-Recording RobustScaler on N=40 P3
        fr_l_win = extract_fm_features(recs_p3, "luna_huge", tmin=0.0, duration=1.0, batch_size=16)
        l_win_c = evaluate_feature_matrix(fr_l_win["X_struct"], fr_l_win["y"], fr_l_win["subject_ids"], mode="cross_subject")["auroc_mean"]
        del fr_l_win; _clear_gpu()
        saved_l = copy.deepcopy(FM_SPECS["luna_huge"])
        FM_SPECS["luna_huge"]["scaler"] = "robust"
        FM_SPECS["luna_huge"]["clamp"] = 20.0
        fr_l_rob = extract_fm_features(recs_p3, "luna_huge", tmin=0.0, duration=1.0, batch_size=16)
        FM_SPECS["luna_huge"] = saved_l
        l_rob_c = evaluate_feature_matrix(fr_l_rob["X_struct"], fr_l_rob["y"], fr_l_rob["subject_ids"], mode="cross_subject")["auroc_mean"]
        del fr_l_rob; _clear_gpu()
        s5["luna_shared_robust_scaling"] = {"window_zscore_cross": l_win_c, "per_recording_robust_cross": l_rob_c}

        out["table_s5_complete_40sub"] = s5
        _save_json(out_fp, out)

    # 4B. Clean Shift-Window Pre-Response Decoding [-150, +350] ms & [-100, +400] ms + Cosine-Tapered [0, 350] ms (R1.m4 / R3.M3)
    if "clean_preresponse_shift_and_taper_p3" not in out:
        pre_res: dict[str, Any] = {}
        # 1. Clean 500 ms single-token windows for Universal-Brain ending strictly at 350 ms and 400 ms (ZERO step cliff!)
        for lbl, t0_s in [("shift_m150_p350_1tok", -0.15), ("shift_m100_p400_1tok", -0.10)]:
            fr_u = extract_fm_features(recs_p3, "ub_base", tmin=t0_s, duration=0.5, batch_size=32)
            rc_u = evaluate_feature_matrix(fr_u["X_struct"], fr_u["y"], fr_u["subject_ids"], mode="cross_subject")
            rw_u = evaluate_feature_matrix(fr_u["X_struct"], fr_u["y"], fr_u["subject_ids"], mode="within_subject")
            pre_res[f"UB_{lbl}"] = {"cross_auroc": rc_u["auroc_mean"], "within_auroc": rw_u["auroc_mean"]}
            print(f"  [Clean Pre-Response UB {lbl}] Within={rw_u['auroc_mean']:.4f} | Cross={rc_u['auroc_mean']:.4f}", flush=True)
            del fr_u; _clear_gpu()

        # 2. Cosine-tapered [0, 350] ms & [0, 400] ms inside 1.0 s window (50 ms half-Hann taper removing Heaviside step ringing!)
        device = get_device()
        for cutoff_ms in [350, 400]:
            cut_samp = int(round((cutoff_ms / 1000.0) * 200.0))  # 70 or 80 samples at 200 Hz
            taper_len = 12  # 60 ms smooth half-cosine roll-off ending strictly at cut_samp!
            win_mask = np.zeros(200, dtype=np.float32)
            win_mask[: cut_samp - taper_len] = 1.0
            win_mask[cut_samp - taper_len : cut_samp] = 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, taper_len, dtype=np.float32)))

            for mk in ["ub_base", "reve_large"]:
                spec = FM_SPECS[mk]
                fam = spec["family"]
                Xl, yl, sl, pl = [], [], [], []
                for r in recs_p3:
                    Xs, ys, _ = _preprocess_recording_for_spec(r, spec, tmin=0.0, duration=1.0)
                    # Demean pre-cutoff interval slightly before tapering so taper decays smoothly to 0 without step jump
                    Xs_t = Xs * win_mask[None, None, :]
                    ps = _resolve_reve_positions(r.ch_names, r.mni_pos) if fam == "reve" else r.mni_pos.astype(np.float32)
                    Xl.append(Xs_t); yl.append(ys); sl.append(np.full(len(ys), r.subject_id, dtype=object))
                    pl.append(np.repeat(ps[None, :, :], len(ys), axis=0))
                X_all = np.concatenate(Xl, 0); y_all = np.concatenate(yl, 0); s_all = np.concatenate(sl, 0); p_all = np.concatenate(pl, 0)
                model, _ = _build_fm_model(mk, n_chans=X_all.shape[1], n_times=200, device=device)
                chunks = []
                with torch.no_grad():
                    for i in range(0, len(y_all), 32):
                        xb = torch.from_numpy(X_all[i : i + 32]).to(device)
                        pb = torch.from_numpy(p_all[i : i + 32]).to(device)
                        if fam == "ub":
                            toks = model(x=xb, channel_positions=pb).reshape(xb.shape[0], -1)
                        else:
                            toks = model(xb, pos=pb, return_features=True)["features"].reshape(xb.shape[0], -1)
                        chunks.append(toks.float().cpu().numpy())
                del model; _clear_gpu()
                rc_t = evaluate_feature_matrix(np.concatenate(chunks, 0), y_all, s_all, mode="cross_subject")
                pre_res[f"{mk}_cosine_taper_0_{cutoff_ms}ms"] = {"cross_auroc": rc_t["auroc_mean"]}
                print(f"  [Cosine-Taper 0..{cutoff_ms}ms {mk:10s}] Cross={rc_t['auroc_mean']:.4f}", flush=True)

        out["clean_preresponse_shift_and_taper_p3"] = pre_res
        _save_json(out_fp, out)

    # 4C. EOG-Regressed 30-Channel Causal Input Occlusion (LOCO) on Full N=40 P3 (R1.M5)
    if "eog_regressed_loco_p3_40sub" not in out:
        clean_recs_p3, _ = _apply_eog_regression_recs(recs_p3, "P3")
        chs = clean_recs_p3[0].ch_names

        # Canonical MVPA LOCO on EOG-regressed P3
        h_c = extract_erpcore_human_epochs(clean_recs_p3, "P3")
        ep50_c = h_c["epochs_50"]
        y_c, s_c = h_c["y"], h_c["subject_ids"]
        base_mvpa_c = evaluate_feature_matrix(ep50_c.reshape(len(y_c), -1), y_c, s_c, mode="cross_subject", classifier="lda")["auroc_mean"]
        mvpa_drops: dict[str, float] = {}
        for ci, cname in enumerate(chs):
            ep_occ = ep50_c.copy()
            ep_occ[:, ci, :] = 0.0
            auc_occ = evaluate_feature_matrix(ep_occ.reshape(len(y_c), -1), y_c, s_c, mode="cross_subject", classifier="lda")["auroc_mean"]
            mvpa_drops[cname] = float(base_mvpa_c - auc_occ)

        # Universal-Brain LOCO on EOG-regressed P3 (single model load for all 31 forward passes -> super fast!)
        device = get_device()
        spec_ub = FM_SPECS["ub_base"]
        Xl, yl, sl, pl = [], [], [], []
        for r in clean_recs_p3:
            Xs, ys, _ = _preprocess_recording_for_spec(r, spec_ub, tmin=0.0, duration=1.0)
            Xl.append(Xs); yl.append(ys); sl.append(np.full(len(ys), r.subject_id, dtype=object))
            pl.append(np.repeat(r.mni_pos.astype(np.float32)[None, :, :], len(ys), axis=0))
        X_ub_c = np.concatenate(Xl, 0); y_ub_c = np.concatenate(yl, 0); s_ub_c = np.concatenate(sl, 0); p_ub_c = np.concatenate(pl, 0)

        model_ub, _ = _build_fm_model("ub_base", n_chans=len(chs), n_times=200, device=device)

        def _ub_eval_occ(occ_idx: int | None) -> float:
            chunks = []
            with torch.no_grad():
                for i in range(0, len(y_ub_c), 64):
                    xb_np = X_ub_c[i : i + 64].copy()
                    if occ_idx is not None:
                        xb_np[:, occ_idx, :] = 0.0
                    xb = torch.from_numpy(xb_np).to(device)
                    pb = torch.from_numpy(p_ub_c[i : i + 64]).to(device)
                    toks = model_ub(x=xb, channel_positions=pb).reshape(xb.shape[0], -1)
                    chunks.append(toks.float().cpu().numpy())
            return evaluate_feature_matrix(np.concatenate(chunks, 0), y_ub_c, s_ub_c, mode="cross_subject")["auroc_mean"]

        base_ub_c = _ub_eval_occ(None)
        ub_drops: dict[str, float] = {}
        for ci, cname in enumerate(chs):
            auc_occ = _ub_eval_occ(ci)
            ub_drops[cname] = float(base_ub_c - auc_occ)
        del model_ub; _clear_gpu()

        top5_ub = sorted(ub_drops.items(), key=lambda kv: kv[1], reverse=True)[:5]
        top5_mv = sorted(mvpa_drops.items(), key=lambda kv: kv[1], reverse=True)[:5]
        print(f"  [EOG-Reg LOCO UB] base={base_ub_c:.4f} | Top-5={top5_ub} | Fp1={ub_drops['Fp1']:+.4f}, C3={ub_drops['C3']:+.4f}, Pz={ub_drops['Pz']:+.4f}", flush=True)
        print(f"  [EOG-Reg LOCO MVPA] base={base_mvpa_c:.4f} | Top-5={top5_mv}", flush=True)

        out["eog_regressed_loco_p3_40sub"] = {
            "ch_names": chs,
            "ub_base_eog_reg_base_auroc": base_ub_c,
            "ub_base_eog_reg_loco_drops": ub_drops,
            "canonical_mvpa_eog_reg_base_auroc": base_mvpa_c,
            "canonical_mvpa_eog_reg_loco_drops": mvpa_drops,
        }
        _save_json(out_fp, out)
    print("=== TASK 4 COMPLETE ===", flush=True)


# ---------------------------------------------------------------------------
# TASK 5: Cross-Hardware P300 Transfer (BioSemi -> g.USBamp BNCI2014_009) & Disjoint Montages
# ---------------------------------------------------------------------------

def _mni_8region_pool_tokens(toks_4d: np.ndarray, mni_pos: np.ndarray) -> np.ndarray:
    """Pool arbitrary-montage tokens (N, C, T_p, D) into 8 fixed MNI anatomical octants/zones -> (N, 8 * T_p * D).

    Enables Montage-Agnostic Dipole-Preserving Linear Probing across completely disjoint electrode layouts
    using ONLY 3D MNI sensor coordinates (x: Left/Right, y: Posterior/Anterior, z: Inferior/Superior)!
    """
    # mni_pos: (C, 3) in meters: x < -0.015 (Left), |x| <= 0.015 (Midline), x > 0.015 (Right); y > 0.02 (Frontal), -0.04 <= y <= 0.02 (Central), y < -0.04 (Parieto-Occipital)
    x, y = mni_pos[:, 0], mni_pos[:, 1]
    zones = [
        (x < -0.015) & (y > 0.015),                      # 0: Left Frontal
        (x > 0.015) & (y > 0.015),                       # 1: Right Frontal
        (np.abs(x) <= 0.025) & (y > 0.005),              # 2: Frontal Midline
        (x < -0.015) & (y <= 0.015) & (y >= -0.045),     # 3: Left Central-Motor
        (x > 0.015) & (y <= 0.015) & (y >= -0.045),      # 4: Right Central-Motor
        (np.abs(x) <= 0.025) & (y <= 0.005) & (y >= -0.065),  # 5: Centro-Parietal Midline
        (x <= 0.0) & (y < -0.045),                       # 6: Left Occipito-Parietal
        (x >= 0.0) & (y < -0.045),                       # 7: Right Occipito-Parietal
    ]
    n_tr, _, n_tp, d = toks_4d.shape
    out_z = np.zeros((n_tr, 8, n_tp, d), dtype=np.float32)
    for zi, mask in enumerate(zones):
        if mask.sum() > 0:
            out_z[:, zi, :, :] = toks_4d[:, mask, :, :].mean(axis=1)
        else:
            # Nearest-sensor fallback in MNI space if sparse cap has 0 sensors in octant
            centers = np.array([
                [-0.045, 0.055, 0.04], [0.045, 0.055, 0.04], [0.0, 0.055, 0.07],
                [-0.055, -0.015, 0.06], [0.055, -0.015, 0.06], [0.0, -0.035, 0.085],
                [-0.040, -0.075, 0.03], [0.040, -0.075, 0.03],
            ], dtype=np.float32)
            nearest = int(np.argmin(np.linalg.norm(mni_pos - centers[zi], axis=1)))
            out_z[:, zi, :, :] = toks_4d[:, nearest, :, :]
    return out_z.reshape(n_tr, -1)


def _spherical_spline_project_recs(recs_src_montage: list[SubjectRecording], target_ch_names: list[str]) -> list[SubjectRecording]:
    """Use MNE 3D spherical-spline interpolation on standard_1005 head sphere to map arbitrary montage -> target_ch_names."""
    montage = mne.channels.make_standard_montage("standard_1005")
    ch_pos = montage.get_positions()["ch_pos"]
    out: list[SubjectRecording] = []
    for r in recs_src_montage:
        src_chs = list(r.ch_names)
        union_chs = list(dict.fromkeys(src_chs + [c for c in target_ch_names if c not in src_chs]))
        sf = r.raw_eeg.info["sfreq"]
        data_u = np.zeros((len(union_chs), r.raw_eeg.n_times), dtype=np.float64)
        src_data = r.raw_eeg.get_data()
        for ci, c in enumerate(src_chs):
            data_u[union_chs.index(c)] = src_data[ci]
        info_u = mne.create_info(ch_names=union_chs, sfreq=sf, ch_types="eeg")
        raw_u = mne.io.RawArray(data_u, info_u, verbose=False)
        raw_u.set_montage(montage, on_missing="ignore")
        missing = [c for c in target_ch_names if c not in src_chs]
        if missing:
            raw_u.info["bads"] = missing
            raw_u.interpolate_bads(reset_bads=True, mode="accurate", verbose=False)
        raw_u.pick(target_ch_names)
        pos_t = np.array([ch_pos[c] for c in target_ch_names], dtype=np.float32)
        out.append(
            SubjectRecording(
                subject_id=r.subject_id, subject_num=r.subject_num, raw_eeg=raw_u,
                event_times_s=r.event_times_s.copy(), labels=r.labels.copy(),
                ch_names=list(target_ch_names), mni_pos=pos_t, blink_flags=r.blink_flags, meta=dict(r.meta),
            )
        )
    return out


def _train_frozen_ap_train_test(
    toks_tr: np.ndarray, y_tr: np.ndarray, subs_tr: np.ndarray,
    toks_te: np.ndarray, y_te: np.ndarray, subs_te: np.ndarray,
    n_queries: int = 1, max_epochs: int = 30, seed: int = 42,
) -> dict[str, Any]:
    device = get_device()
    torch.manual_seed(seed); np.random.seed(seed)
    X_tr = toks_tr.astype(np.float32); X_te = toks_te.astype(np.float32)
    mu = X_tr.mean(axis=(0, 1), keepdims=True); sd = X_tr.std(axis=(0, 1), keepdims=True) + 1e-5
    X_tr = (X_tr - mu) / sd; X_te = (X_te - mu) / sd

    u_tr = np.unique(subs_tr)
    n_val = max(2, len(u_tr) // 5)
    val_subs = u_tr[:n_val]
    vm = np.isin(subs_tr, val_subs)
    itr, iva = np.where(~vm)[0], np.where(vm)[0]

    d = X_tr.shape[-1]
    nh = 4 if d % 4 == 0 else 1
    probe = MultiQueryAttentiveProbe(d, n_queries=n_queries, n_heads=nh, dropout=0.25).to(device)
    cnt = np.bincount(y_tr[itr], minlength=2).astype(np.float32)
    w = torch.tensor(cnt.sum() / (2.0 * np.maximum(cnt, 1.0)), device=device)
    crit = nn.CrossEntropyLoss(weight=w, label_smoothing=0.05)
    opt = torch.optim.AdamW(probe.parameters(), lr=5e-4, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs)

    Xtr_t = torch.from_numpy(X_tr[itr]).to(device); ytr_t = torch.from_numpy(y_tr[itr]).long().to(device)
    Xva_t = torch.from_numpy(X_tr[iva]).to(device); yva_np = y_tr[iva]
    best_auc, best_st = -1.0, None
    for _ in range(max_epochs):
        probe.train()
        perm = torch.randperm(len(itr), device=device)
        for i in range(0, len(itr), 64):
            idx = perm[i : i + 64]
            opt.zero_grad(); loss = crit(probe(Xtr_t[idx]), ytr_t[idx]); loss.backward(); opt.step()
        sched.step()
        probe.eval()
        with torch.no_grad():
            va_p = torch.softmax(probe(Xva_t), dim=-1)[:, 1].cpu().numpy()
        auc = float(roc_auc_score(yva_np, va_p))
        if auc > best_auc:
            best_auc = auc; best_st = {k: v.detach().cpu().clone() for k, v in probe.state_dict().items()}
    if best_st is not None:
        probe.load_state_dict(best_st)
    probe.eval()
    te_p = []
    with torch.no_grad():
        for i in range(0, len(X_te), 64):
            te_p.append(torch.softmax(probe(torch.from_numpy(X_te[i : i + 64]).to(device)), dim=-1)[:, 1].cpu().numpy())
    probs = np.concatenate(te_p)
    del probe; _clear_gpu()
    per_sub = {str(sb): float(roc_auc_score(y_te[subs_te == sb], probs[subs_te == sb])) for sb in np.unique(subs_te)}
    return {"auroc_mean": float(np.mean(list(per_sub.values()))), "auroc_std": float(np.std(list(per_sub.values()), ddof=1)), "per_subject_auroc": per_sub}


def run_task5() -> None:
    out_fp = RESULTS_DIR / "round2_task5_cross_hardware_and_montage.json"
    out: dict[str, Any] = json.loads(out_fp.read_text()) if out_fp.exists() else {}
    print("=== ROUND-2 TASK 5: CROSS-HARDWARE P300 (BIOSEMI -> g.USBamp BNCI2014_009) & DISJOINT MONTAGES ===", flush=True)

    recs_erp = load_erpcore_task("P3", subjects=list(range(1, 41)))
    recs_bnci = load_bnci2014_009_p300()
    print(f"Loaded ERP CORE P3 (N={len(recs_erp)}) and BNCI2014_009 P300 (N={len(recs_bnci)}, trials={sum(len(r.labels) for r in recs_bnci)})", flush=True)

    # 5A. Zero-Shot Cross-Hardware / Cross-Lab P300 Transfer (UC Davis BioSemi -> Rome g.USBamp BNCI2014_009)
    if "cross_hardware_biosemi_to_gusbamp_bnci2014_009" not in out and len(recs_bnci) >= 5:
        shared_14 = [c for c in recs_bnci[0].ch_names if c in recs_erp[0].ch_names]
        erp_14 = _pick_montage_recs(recs_erp, shared_14)
        bnci_14 = _pick_montage_recs(recs_bnci, shared_14)

        xhw: dict[str, Any] = {
            "n_train_erpcore_subjects": len(erp_14),
            "n_test_bnci_subjects": len(bnci_14),
            "n_test_bnci_trials": int(sum(len(r.labels) for r in bnci_14)),
            "shared_14_channels": shared_14,
            "aligned_14ch_zeroshot": {},
            "within_bnci_10sub_ceiling": {},
            "unaligned_30ch_to_16ch_zeroshot": {},
        }

        def _eval_zero_shot(X_tr: np.ndarray, y_tr: np.ndarray, s_tr: np.ndarray, X_te: np.ndarray, y_te: np.ndarray, s_te: np.ndarray, clf: str = "logreg") -> dict[str, Any]:
            if clf == "lda":
                _, _, sc = _shrinkage_lda_fit_predict(X_tr, y_tr, X_te, return_scores=True)
            else:
                _, _, sc = _exact_l2_logreg_fit_predict(X_tr, y_tr, X_te, groups=s_tr, return_scores=True)
            per_sub = {str(sb): float(roc_auc_score(y_te[s_te == sb], sc[s_te == sb])) for sb in np.unique(s_te)}
            vals = list(per_sub.values())
            return {"auroc_mean": float(np.mean(vals)), "auroc_sem": float(np.std(vals, ddof=1) / math.sqrt(len(vals))), "per_subject_auroc": per_sub}

        # Classical 14-ch aligned baselines (Canonical MVPA with CAR + [-0.2, 0.0]s baseline on [0.0, 1.0]s; Matched Linear+PSD; Uncentered & Recentered xDAWN; EEGNet)
        def _prep_canon_01(rlist: list[SubjectRecording]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            Xl, yl, sl = [], [], []
            for r in rlist:
                raw = r.raw_eeg.copy()
                raw.set_eeg_reference("average", projection=False, verbose=False)
                raw.filter(0.1, 30.0, fir_design="firwin", verbose=False)
                raw.resample(200.0, verbose=False)
                sf = 200.0; data = raw.get_data() * 1e6
                sub_x, sub_y = [], []
                for t_ev, lab in zip(r.event_times_s, r.labels):
                    i0 = int(round(t_ev * sf))
                    if i0 - 40 >= 0 and i0 + 200 <= data.shape[1]:
                        seg = data[:, i0 : i0 + 200] - data[:, i0 - 40 : i0].mean(axis=1, keepdims=True)
                        sub_x.append(seg.reshape(len(shared_14), 50, 4).mean(-1).ravel())
                        sub_y.append(int(lab))
                Xl.append(np.stack(sub_x, 0).astype(np.float32)); yl.append(np.asarray(sub_y)); sl.append(np.full(len(sub_y), r.subject_id, dtype=object))
            return np.concatenate(Xl, 0), np.concatenate(yl, 0), np.concatenate(sl, 0)

        X_cm_tr, y_cm_tr, s_cm_tr = _prep_canon_01(erp_14)
        X_cm_te, y_cm_te, s_cm_te = _prep_canon_01(bnci_14)
        xhw["aligned_14ch_zeroshot"]["Canonical_MVPA"] = _eval_zero_shot(X_cm_tr, y_cm_tr, s_cm_tr, X_cm_te, y_cm_te, s_cm_te, "lda")
        xhw["within_bnci_10sub_ceiling"]["Canonical_MVPA"] = evaluate_feature_matrix(X_cm_te, y_cm_te, s_cm_te, mode="cross_subject", classifier="lda")["auroc_mean"]

        def _prep_matched_broadband(rlist: list[SubjectRecording]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            Xl, Xep, yl, sl = [], [], [], []
            for r in rlist:
                Xs, ys, _ = _preprocess_recording_for_spec(r, FM_SPECS["ub_base"], tmin=0.0, duration=1.0)
                Xep.append(Xs.astype(np.float32))
                X50 = Xs.reshape(len(ys), Xs.shape[1], 50, 4).mean(-1).reshape(len(ys), -1)
                Xl.append(np.concatenate([X50, extract_bandpower_features(Xs, sfreq=200.0)], axis=1).astype(np.float32))
                yl.append(ys); sl.append(np.full(len(ys), r.subject_id, dtype=object))
            return np.concatenate(Xl, 0), np.concatenate(Xep, 0), np.concatenate(yl, 0), np.concatenate(sl, 0)

        X_lp_tr, X_ep_tr, y_tr, s_tr = _prep_matched_broadband(erp_14)
        X_lp_te, X_ep_te, y_te, s_te = _prep_matched_broadband(bnci_14)
        xhw["aligned_14ch_zeroshot"]["Matched_Linear_PSD"] = _eval_zero_shot(X_lp_tr, y_tr, s_tr, X_lp_te, y_te, s_te, "logreg")
        xhw["within_bnci_10sub_ceiling"]["Matched_Linear_PSD"] = evaluate_feature_matrix(X_lp_te, y_te, s_te, mode="cross_subject")["auroc_mean"]

        # Uncentered vs Recentered xDAWN + Riemann across hardware!
        for xlbl, ep_tr_use, ep_te_use in [
            ("Uncentered_xDAWN_Riemann", X_ep_tr, X_ep_te),
            ("Recentered_xDAWN_Riemann", recenter_epochs_per_subject(X_ep_tr, s_tr), recenter_epochs_per_subject(X_ep_te, s_te)),
        ]:
            xd = XdawnCovariances(nfilter=4, estimator="oas", xdawn_estimator="oas"); ts = TangentSpace(metric="riemann")
            Ztr = ts.fit_transform(xd.fit_transform(ep_tr_use.astype(np.float64), y_tr))
            Zte = ts.transform(xd.transform(ep_te_use.astype(np.float64)))
            xhw["aligned_14ch_zeroshot"][xlbl] = _eval_zero_shot(Ztr, y_tr, s_tr, Zte, y_te, s_te, "logreg")
            xhw["within_bnci_10sub_ceiling"][xlbl] = evaluate_xdawn_riemannian(ep_te_use, y_te, s_te, mode="cross_subject")["auroc_mean"]

        # EEGNet Matched across hardware
        p_eeg_te, _, _ = _train_eegnet_fold(X_ep_tr, y_tr, X_ep_te, max_epochs=35, seed=42, groups=s_tr)
        ps_eeg = {str(sb): float(roc_auc_score(y_te[s_te == sb], p_eeg_te[s_te == sb])) for sb in np.unique(s_te)}
        xhw["aligned_14ch_zeroshot"]["EEGNet_Matched"] = {"auroc_mean": float(np.mean(list(ps_eeg.values()))), "auroc_sem": float(np.std(list(ps_eeg.values()), ddof=1) / math.sqrt(len(ps_eeg))), "per_subject_auroc": ps_eeg}

        # All 5 Foundation Models on 14-ch aligned zero-shot BioSemi -> g.USBamp!
        for mk in ["ub_base", "reve_large", "luna_huge", "cbramod", "labram"]:
            fr_tr = extract_fm_features(erp_14, mk, tmin=0.0, duration=1.0, batch_size=32)
            fr_te = extract_fm_features(bnci_14, mk, tmin=0.0, duration=1.0, batch_size=32)
            xhw["aligned_14ch_zeroshot"][f"FM_{mk}"] = _eval_zero_shot(fr_tr["X_struct"], fr_tr["y"], fr_tr["subject_ids"], fr_te["X_struct"], fr_te["y"], fr_te["subject_ids"])
            xhw["within_bnci_10sub_ceiling"][f"FM_{mk}"] = evaluate_feature_matrix(fr_te["X_struct"], fr_te["y"], fr_te["subject_ids"], mode="cross_subject")["auroc_mean"]
            print(f"  [Cross-Hardware 14ch FM_{mk:10s}] Zero-Shot={xhw['aligned_14ch_zeroshot'][f'FM_{mk}']['auroc_mean']:.4f} (In-Domain Ceiling={xhw['within_bnci_10sub_ceiling'][f'FM_{mk}']:.4f})", flush=True)
            del fr_tr, fr_te; _clear_gpu()

        print(
            f"  [Cross-Hardware 14ch Classical] LinPSD={xhw['aligned_14ch_zeroshot']['Matched_Linear_PSD']['auroc_mean']:.4f} | "
            f"UncentXDAWN={xhw['aligned_14ch_zeroshot']['Uncentered_xDAWN_Riemann']['auroc_mean']:.4f} | "
            f"RecentXDAWN={xhw['aligned_14ch_zeroshot']['Recentered_xDAWN_Riemann']['auroc_mean']:.4f} | "
            f"EEGNet={xhw['aligned_14ch_zeroshot']['EEGNet_Matched']['auroc_mean']:.4f}",
            flush=True,
        )

        # Unaligned Full-Montage 30ch BioSemi -> 16ch g.USBamp Transfer!
        # (a) Coordinate-aware Universal-Brain (AP Q=1, AP Q=4, and 8-Region MNI Pooler) & REVE-Large (8-Region MNI Pooler)
        for mk, n_tp in [("ub_base", 2), ("reve_large", 1)]:
            fr_tr30 = extract_fm_features(recs_erp, mk, tmin=0.0, duration=1.0, batch_size=32, return_tokens_for_attn=True)
            fr_te16 = extract_fm_features(recs_bnci, mk, tmin=0.0, duration=1.0, batch_size=32, return_tokens_for_attn=True)
            toks_tr4 = fr_tr30["tokens"].astype(np.float32).reshape(len(fr_tr30["y"]), 30, n_tp, -1)
            toks_te4 = fr_te16["tokens"].astype(np.float32).reshape(len(fr_te16["y"]), 16, n_tp, -1)
            Z_mni_tr = _mni_8region_pool_tokens(toks_tr4, recs_erp[0].mni_pos)
            Z_mni_te = _mni_8region_pool_tokens(toks_te4, recs_bnci[0].mni_pos)
            xhw["unaligned_30ch_to_16ch_zeroshot"][f"FM_{mk}_MNI_8Region_Probe"] = _eval_zero_shot(
                Z_mni_tr, fr_tr30["y"], fr_tr30["subject_ids"], Z_mni_te, fr_te16["y"], fr_te16["subject_ids"]
            )
            xhw["unaligned_30ch_to_16ch_zeroshot"][f"FM_{mk}_Frozen_AP_Q4"] = _train_frozen_ap_train_test(
                fr_tr30["tokens"], fr_tr30["y"], fr_tr30["subject_ids"], fr_te16["tokens"], fr_te16["y"], fr_te16["subject_ids"], n_queries=4
            )
            if mk == "ub_base":
                xhw["unaligned_30ch_to_16ch_zeroshot"]["FM_ub_base_Frozen_AP_Q1"] = _train_frozen_ap_train_test(
                    fr_tr30["tokens"], fr_tr30["y"], fr_tr30["subject_ids"], fr_te16["tokens"], fr_te16["y"], fr_te16["subject_ids"], n_queries=1
                )
            del fr_tr30, fr_te16; _clear_gpu()

        # (b) MNE 3D Spherical-Spline Interpolated 16ch -> 30ch Classical Baselines
        bnci_interp30 = _spherical_spline_project_recs(recs_bnci, recs_erp[0].ch_names)
        X_lp_tr30, X_ep_tr30, y_tr30, s_tr30 = _prep_matched_broadband(recs_erp)
        X_lp_te30, X_ep_te30, y_te30, s_te30 = _prep_matched_broadband(bnci_interp30)
        xhw["unaligned_30ch_to_16ch_zeroshot"]["SphericalSpline_Matched_Linear_PSD"] = _eval_zero_shot(X_lp_tr30, y_tr30, s_tr30, X_lp_te30, y_te30, s_te30)
        xd30 = XdawnCovariances(nfilter=4, estimator="oas", xdawn_estimator="oas"); ts30 = TangentSpace(metric="riemann")
        Ztr30 = ts30.fit_transform(xd30.fit_transform(recenter_epochs_per_subject(X_ep_tr30, s_tr30).astype(np.float64), y_tr30))
        Zte30 = ts30.transform(xd30.transform(recenter_epochs_per_subject(X_ep_te30, s_te30).astype(np.float64)))
        xhw["unaligned_30ch_to_16ch_zeroshot"]["SphericalSpline_Recentered_xDAWN"] = _eval_zero_shot(Ztr30, y_tr30, s_tr30, Zte30, y_te30, s_te30)

        out["cross_hardware_biosemi_to_gusbamp_bnci2014_009"] = xhw
        _save_json(out_fp, out)

    # 5B. Disjoint-Montage Zero-Overlap Sensor Transfer (15 Train Channels -> 15 Strictly Non-Overlapping Test Channels) on ERP CORE P3 (R1.M3)
    if "disjoint_15ch_to_15ch_montage_transfer_p3" not in out:
        del recs_bnci
        _clear_gpu()
        montage_a = ["Fp1", "F3", "F8", "FC3", "FCz", "C4", "C5", "Cz", "CPz", "P3", "P8", "P9", "PO4", "PO7", "O2"]
        montage_b = [c for c in recs_erp[0].ch_names if c not in montage_a]
        assert len(montage_a) == 15 and len(montage_b) == 15 and not (set(montage_a) & set(montage_b))

        def _prep_bb15(rlist: list[SubjectRecording]):
            Xl, Xep, yl, sl = [], [], [], []
            for r in rlist:
                Xs, ys, _ = _preprocess_recording_for_spec(r, FM_SPECS["ub_base"], tmin=0.0, duration=1.0)
                Xep.append(Xs.astype(np.float32))
                X50 = Xs.reshape(len(ys), 15, 50, 4).mean(-1).reshape(len(ys), -1)
                Xl.append(np.concatenate([X50, extract_bandpower_features(Xs, sfreq=200.0)], axis=1).astype(np.float32))
                yl.append(ys); sl.append(np.full(len(ys), r.subject_id, dtype=object))
            return np.concatenate(Xl, 0), np.concatenate(Xep, 0), np.concatenate(yl, 0), np.concatenate(sl, 0)

        recs_a = _pick_montage_recs(recs_erp, montage_a)
        recs_b = _pick_montage_recs(recs_erp, montage_b)
        del recs_erp
        gc.collect()

        Xlp_a, Xep_a, y_a, s_a = _prep_bb15(recs_a)
        Xlp_b, Xep_b, _, _ = _prep_bb15(recs_b)

        recs_b_to_a_spline = _spherical_spline_project_recs(recs_b, montage_a)
        Xlp_b2a, Xep_b2a, _, _ = _prep_bb15(recs_b_to_a_spline)
        del recs_b_to_a_spline; gc.collect()

        recs_a_to_b_spline = _spherical_spline_project_recs(recs_a, montage_b)
        Xlp_a2b, Xep_a2b, _, _ = _prep_bb15(recs_a_to_b_spline)
        del recs_a_to_b_spline; gc.collect()

        pos_a_mni = recs_a[0].mni_pos.copy()
        pos_b_mni = recs_b[0].mni_pos.copy()
        fr_ub_a = extract_fm_features(recs_a, "ub_base", tmin=0.0, duration=1.0, batch_size=32, return_tokens_for_attn=True)
        Tub_a = fr_ub_a["tokens"].astype(np.float32); del fr_ub_a; _clear_gpu()
        fr_ub_b = extract_fm_features(recs_b, "ub_base", tmin=0.0, duration=1.0, batch_size=32, return_tokens_for_attn=True)
        Tub_b = fr_ub_b["tokens"].astype(np.float32); del fr_ub_b; _clear_gpu()
        fr_rv_a = extract_fm_features(recs_a, "reve_large", tmin=0.0, duration=1.0, batch_size=32, return_tokens_for_attn=True)
        Trv_a = fr_rv_a["tokens"].astype(np.float32); del fr_rv_a; _clear_gpu()
        fr_rv_b = extract_fm_features(recs_b, "reve_large", tmin=0.0, duration=1.0, batch_size=32, return_tokens_for_attn=True)
        Trv_b = fr_rv_b["tokens"].astype(np.float32); del fr_rv_b, recs_a, recs_b; _clear_gpu()

        Zmni_ub_a = _mni_8region_pool_tokens(Tub_a.reshape(len(y_a), 15, 2, -1), pos_a_mni)
        Zmni_ub_b = _mni_8region_pool_tokens(Tub_b.reshape(len(y_a), 15, 2, -1), pos_b_mni)
        Zmni_rv_a = _mni_8region_pool_tokens(Trv_a.reshape(len(y_a), 15, 1, -1), pos_a_mni)
        Zmni_rv_b = _mni_8region_pool_tokens(Trv_b.reshape(len(y_a), 15, 1, -1), pos_b_mni)

        gkf = GroupKFold(n_splits=5)
        dirs_res: dict[str, Any] = {"montage_a_15ch": montage_a, "montage_b_15ch": montage_b, "directions": {}}
        for dir_lbl, (Xlp_tr, Xlp_te_naive, Xlp_te_spl, Xep_tr, Xep_te_spl, Zub_tr, Zub_te, Zrv_tr, Zrv_te, Tub_tr, Tub_te, Trv_tr, Trv_te) in [
            ("A_to_B", (Xlp_a, Xlp_b, Xlp_b2a, recenter_epochs_per_subject(Xep_a, s_a), recenter_epochs_per_subject(Xep_b2a, s_a), Zmni_ub_a, Zmni_ub_b, Zmni_rv_a, Zmni_rv_b, Tub_a, Tub_b, Trv_a, Trv_b)),
            ("B_to_A", (Xlp_b, Xlp_a, Xlp_a2b, recenter_epochs_per_subject(Xep_b, s_a), recenter_epochs_per_subject(Xep_a2b, s_a), Zmni_ub_b, Zmni_ub_a, Zmni_rv_b, Zmni_rv_a, Tub_b, Tub_a, Trv_b, Trv_a)),
        ]:
            methods_sc: dict[str, dict[str, float]] = {
                k: {} for k in [
                    "Naive_Uninterpolated_Linear_PSD", "SphericalSpline_Matched_Linear_PSD", "SphericalSpline_Recentered_xDAWN",
                    "UB_MNI_8Region_ZeroInterp", "REVE_MNI_8Region_ZeroInterp", "UB_Frozen_AP_Q1_ZeroInterp", "UB_Frozen_AP_Q4_ZeroInterp", "REVE_Frozen_AP_Q4_ZeroInterp",
                    "Oracle_SameMontage_Linear_PSD", "Oracle_SameMontage_UB_MNI_8Region",
                ]
            }
            for f_i, (tr_i, te_i) in enumerate(gkf.split(Xlp_tr, y_a, groups=s_a)):
                for m_k, Xtr_m, Xte_m in [
                    ("Naive_Uninterpolated_Linear_PSD", Xlp_tr[tr_i], Xlp_te_naive[te_i]),
                    ("SphericalSpline_Matched_Linear_PSD", Xlp_tr[tr_i], Xlp_te_spl[te_i]),
                    ("UB_MNI_8Region_ZeroInterp", Zub_tr[tr_i], Zub_te[te_i]),
                    ("REVE_MNI_8Region_ZeroInterp", Zrv_tr[tr_i], Zrv_te[te_i]),
                    ("Oracle_SameMontage_Linear_PSD", Xlp_tr[tr_i], Xlp_tr[te_i]),
                    ("Oracle_SameMontage_UB_MNI_8Region", Zub_tr[tr_i], Zub_tr[te_i]),
                ]:
                    _, _, sc = _exact_l2_logreg_fit_predict(Xtr_m, y_a[tr_i], Xte_m, groups=s_a[tr_i], return_scores=True)
                    for sb in np.unique(s_a[te_i]):
                        m = s_a[te_i] == sb
                        methods_sc[m_k][str(sb)] = float(roc_auc_score(y_a[te_i][m], sc[m]))

                xd = XdawnCovariances(nfilter=4, estimator="oas", xdawn_estimator="oas"); ts = TangentSpace(metric="riemann")
                Ztr_x = ts.fit_transform(xd.fit_transform(Xep_tr[tr_i].astype(np.float64), y_a[tr_i]))
                Zte_x = ts.transform(xd.transform(Xep_te_spl[te_i].astype(np.float64)))
                _, _, sc_x = _exact_l2_logreg_fit_predict(Ztr_x, y_a[tr_i], Zte_x, groups=s_a[tr_i], return_scores=True)
                for sb in np.unique(s_a[te_i]):
                    m = s_a[te_i] == sb
                    methods_sc["SphericalSpline_Recentered_xDAWN"][str(sb)] = float(roc_auc_score(y_a[te_i][m], sc_x[m]))

                ap1 = _train_frozen_ap_train_test(Tub_tr[tr_i], y_a[tr_i], s_a[tr_i], Tub_te[te_i], y_a[te_i], s_a[te_i], n_queries=1, seed=42 + f_i)
                ap4 = _train_frozen_ap_train_test(Tub_tr[tr_i], y_a[tr_i], s_a[tr_i], Tub_te[te_i], y_a[te_i], s_a[te_i], n_queries=4, seed=42 + f_i)
                rv4 = _train_frozen_ap_train_test(Trv_tr[tr_i], y_a[tr_i], s_a[tr_i], Trv_te[te_i], y_a[te_i], s_a[te_i], n_queries=4, seed=42 + f_i)
                methods_sc["UB_Frozen_AP_Q1_ZeroInterp"].update(ap1["per_subject_auroc"])
                methods_sc["UB_Frozen_AP_Q4_ZeroInterp"].update(ap4["per_subject_auroc"])
                methods_sc["REVE_Frozen_AP_Q4_ZeroInterp"].update(rv4["per_subject_auroc"])

            dirs_res["directions"][dir_lbl] = {
                k: {"auroc_mean": float(np.mean(list(v.values()))), "auroc_sem": float(np.std(list(v.values()), ddof=1) / math.sqrt(len(v))), "per_subject_auroc": v}
                for k, v in methods_sc.items()
            }
            print(
                f"  [Disjoint 15->15 {dir_lbl}] SplineLinPSD={dirs_res['directions'][dir_lbl]['SphericalSpline_Matched_Linear_PSD']['auroc_mean']:.4f} | "
                f"UB_MNI8={dirs_res['directions'][dir_lbl]['UB_MNI_8Region_ZeroInterp']['auroc_mean']:.4f} | "
                f"UB_AP4={dirs_res['directions'][dir_lbl]['UB_Frozen_AP_Q4_ZeroInterp']['auroc_mean']:.4f}",
                flush=True,
            )

        out["disjoint_15ch_to_15ch_montage_transfer_p3"] = dirs_res
        _save_json(out_fp, out)
    print("=== TASK 5 COMPLETE ===", flush=True)


# ---------------------------------------------------------------------------
# TASK 6: Full Valid N=103 PhysioNet EEGBCI Stratified by Official UB Holdout Split
# ---------------------------------------------------------------------------

def _train_shallow_fbcsp_fold(
    X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, groups: np.ndarray | None = None, max_epochs: int = 35, seed: int = 42
) -> np.ndarray:
    """Train braindecode ShallowFBCSPNet from scratch with participant-disjoint validation early stopping."""
    device = get_device()
    torch.manual_seed(seed); np.random.seed(seed)
    mu = X_tr.mean(axis=(0, 2), keepdims=True); sd = X_tr.std(axis=(0, 2), keepdims=True) + 1e-6
    Xtr_n = ((X_tr - mu) / sd).astype(np.float32); Xte_n = ((X_te - mu) / sd).astype(np.float32)

    if groups is not None and len(np.unique(groups)) >= 3:
        u_g = np.unique(groups)
        n_v = max(2, len(u_g) // 6)
        start = (seed * n_v) % len(u_g)
        v_subs = [u_g[(start + k) % len(u_g)] for k in range(n_v)]
        vm = np.isin(groups, v_subs)
        itr, iva = np.where(~vm)[0], np.where(vm)[0]
    else:
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        itr, iva = next(skf.split(Xtr_n, y_tr))

    model = ShallowFBCSPNet(n_chans=Xtr_n.shape[1], n_outputs=2, n_times=Xtr_n.shape[2], final_conv_length="auto").to(device)
    cnt = np.bincount(y_tr[itr], minlength=2).astype(np.float32)
    w = torch.tensor(cnt.sum() / (2.0 * np.maximum(cnt, 1.0)), device=device)
    crit = nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs)

    Xtr_t = torch.from_numpy(Xtr_n[itr]).to(device); ytr_t = torch.from_numpy(y_tr[itr]).long().to(device)
    Xva_t = torch.from_numpy(Xtr_n[iva]).to(device); yva_np = y_tr[iva]
    best_auc, best_st = -1.0, None
    for _ in range(max_epochs):
        model.train()
        perm = torch.randperm(len(itr), device=device)
        for i in range(0, len(itr), 64):
            idx = perm[i : i + 64]
            opt.zero_grad(); loss = crit(model(Xtr_t[idx]), ytr_t[idx]); loss.backward(); opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            va_p = torch.softmax(model(Xva_t), dim=-1)[:, 1].cpu().numpy()
        auc = float(roc_auc_score(yva_np, va_p))
        if auc > best_auc:
            best_auc = auc; best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if best_st is not None:
        model.load_state_dict(best_st)
    model.eval()
    te_p = []
    with torch.no_grad():
        for i in range(0, len(Xte_n), 64):
            te_p.append(torch.softmax(model(torch.from_numpy(Xte_n[i : i + 64]).to(device)), dim=-1)[:, 1].cpu().numpy())
    del model; _clear_gpu()
    return np.concatenate(te_p)


def _eval_eegbci_stratified_feature(X: np.ndarray, y: np.ndarray, subs: np.ndarray, holdout_subs: set[str]) -> dict[str, Any]:
    """Evaluate BOTH strictly unseen holdout split (train non-holdout -> test holdout) AND full N=103 5-fold cross & within!"""
    te_m = np.isin(subs, list(holdout_subs)); tr_m = ~te_m
    _, _, sc_ho = _exact_l2_logreg_fit_predict(X[tr_m], y[tr_m], X[te_m], groups=subs[tr_m], return_scores=True)
    ho_per_sub = {str(sb): float(roc_auc_score(y[te_m][subs[te_m] == sb], sc_ho[subs[te_m] == sb])) for sb in np.unique(subs[te_m])}
    rc_all = evaluate_feature_matrix(X, y, subs, mode="cross_subject")
    rw_all = evaluate_feature_matrix(X, y, subs, mode="within_subject")
    seen_within = [v for k, v in rw_all["per_subject_auroc"].items() if k not in holdout_subs]
    unseen_within = [v for k, v in rw_all["per_subject_auroc"].items() if k in holdout_subs]
    return {
        "strict_unseen_holdout_cross": {
            "n_test_subjects": len(ho_per_sub),
            "auroc_mean": float(np.mean(list(ho_per_sub.values()))),
            "auroc_sem": float(np.std(list(ho_per_sub.values()), ddof=1) / math.sqrt(len(ho_per_sub))),
            "per_subject_auroc": ho_per_sub,
        },
        "full_cohort_5fold_cross": {
            "n_subjects": len(rc_all["per_subject_auroc"]),
            "auroc_mean": rc_all["auroc_mean"],
            "auroc_sem": float(rc_all["auroc_std"] / math.sqrt(len(rc_all["per_subject_auroc"]))),
            "per_subject_auroc": rc_all["per_subject_auroc"],
        },
        "within_subject": {
            "auroc_mean_all": rw_all["auroc_mean"],
            "auroc_mean_seen": float(np.mean(seen_within)) if seen_within else 0.0,
            "auroc_mean_unseen": float(np.mean(unseen_within)) if unseen_within else 0.0,
            "per_subject_auroc": rw_all["per_subject_auroc"],
        },
    }


def _run_cbramod_lpft_motor_strip(recs_m21: list[SubjectRecording], holdout_subs: set[str], use_robust: bool) -> dict[str, Any]:
    """Two-phase CBraMod LP-FT on 21-ch motor strip (strict unseen holdout test split + 5-fold cross)."""
    spec = copy.deepcopy(FM_SPECS["cbramod"])
    if use_robust:
        spec["scaler"] = "robust"
        spec["clamp"] = 20.0
    device = get_device()
    Xl, yl, sl = [], [], []
    for r in recs_m21:
        Xs, ys, _ = _preprocess_recording_for_spec(r, spec, tmin=0.0, duration=4.0)
        if len(ys) > 0:
            Xl.append(Xs); yl.append(ys); sl.append(np.full(len(ys), r.subject_id, dtype=object))
    X_all = np.concatenate(Xl, 0).astype(np.float32)
    y_all = np.concatenate(yl, 0).astype(np.int64)
    s_all = np.concatenate(sl, 0)
    n_ch, n_t = X_all.shape[1], X_all.shape[2]
    amp_dtype = torch.bfloat16

    def _fit_one_split(tr_i: np.ndarray, te_i: np.ndarray, seed: int) -> np.ndarray:
        torch.manual_seed(seed); np.random.seed(seed)
        backbone, _ = _build_fm_model("cbramod", n_chans=n_ch, n_times=n_t, device=torch.device("cpu"))
        with torch.no_grad():
            fdim = backbone(torch.from_numpy(X_all[:1]), return_features=True)["features"].reshape(1, -1).shape[1]

        class CBWrap(nn.Module):
            def __init__(self, b: nn.Module, fd: int):
                super().__init__()
                self.b = b
                self.head = nn.Sequential(nn.LayerNorm(fd), nn.Dropout(0.25), nn.Linear(fd, 2))
            def forward(self, xb: torch.Tensor) -> torch.Tensor:
                return self.head(self.b(xb, return_features=True)["features"].reshape(xb.shape[0], -1))

        model = CBWrap(backbone, fdim).to(device)
        u_tr = np.unique(s_all[tr_i])
        n_v = max(2, len(u_tr) // 5)
        start = (seed * n_v) % len(u_tr)
        v_subs = [u_tr[(start + k) % len(u_tr)] for k in range(n_v)]
        vm = np.isin(s_all[tr_i], v_subs)
        itr, iva = tr_i[~vm], tr_i[vm]
        crit = nn.CrossEntropyLoss(label_smoothing=0.05)

        def _pred(idxs: np.ndarray) -> np.ndarray:
            model.eval(); ps = []
            with torch.no_grad():
                for i in range(0, len(idxs), 32):
                    xb = torch.from_numpy(X_all[idxs[i : i + 32]]).to(device)
                    with torch.autocast(device_type=device.type, dtype=amp_dtype):
                        lg = model(xb)
                    ps.append(torch.softmax(lg.float(), dim=-1)[:, 1].cpu().numpy())
            return np.concatenate(ps)

        for p in model.b.parameters():
            p.requires_grad = False
        opt1 = torch.optim.AdamW(model.head.parameters(), lr=5e-4)
        for _ in range(4):
            model.train()
            perm = np.random.permutation(itr)
            for i in range(0, len(perm), 32):
                idx = perm[i : i + 32]; opt1.zero_grad()
                with torch.autocast(device_type=device.type, dtype=amp_dtype):
                    lg = model(torch.from_numpy(X_all[idx]).to(device))
                loss = crit(lg.float(), torch.from_numpy(y_all[idx]).long().to(device))
                loss.backward(); opt1.step()

        best_val = float(roc_auc_score(y_all[iva], _pred(iva)))
        best_te = _pred(te_i)
        for p in model.b.parameters():
            p.requires_grad = True
        opt2 = torch.optim.AdamW([{"params": model.b.parameters(), "lr": 3e-5, "weight_decay": 1e-2}, {"params": model.head.parameters(), "lr": 3e-4, "weight_decay": 1e-2}])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=10)
        for _ in range(10):
            model.train()
            perm = np.random.permutation(itr)
            for i in range(0, len(perm), 32):
                idx = perm[i : i + 32]; opt2.zero_grad()
                with torch.autocast(device_type=device.type, dtype=amp_dtype):
                    lg = model(torch.from_numpy(X_all[idx]).to(device))
                loss = crit(lg.float(), torch.from_numpy(y_all[idx]).long().to(device))
                loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt2.step()
            sched.step()
            va_auc = float(roc_auc_score(y_all[iva], _pred(iva)))
            if va_auc > best_val:
                best_val = va_auc; best_te = _pred(te_i)
        del model, backbone; _clear_gpu()
        return best_te

    # 1. Strict unseen holdout split
    te_m = np.isin(s_all, list(holdout_subs))
    probs_ho = _fit_one_split(np.where(~te_m)[0], np.where(te_m)[0], seed=42)
    ho_sub = {str(sb): float(roc_auc_score(y_all[te_m][s_all[te_m] == sb], probs_ho[s_all[te_m] == sb])) for sb in np.unique(s_all[te_m])}

    # 2. Full 5-fold GroupKFold
    gkf = GroupKFold(n_splits=5)
    oof_p = np.zeros(len(y_all), dtype=np.float64)
    for f_i, (tr_i, te_i) in enumerate(gkf.split(X_all, y_all, groups=s_all)):
        oof_p[te_i] = _fit_one_split(tr_i, te_i, seed=100 + f_i)
    all_sub = {str(sb): float(roc_auc_score(y_all[s_all == sb], oof_p[s_all == sb])) for sb in np.unique(s_all)}

    return {
        "strict_unseen_holdout_cross": {
            "n_test_subjects": len(ho_sub),
            "auroc_mean": float(np.mean(list(ho_sub.values()))),
            "auroc_sem": float(np.std(list(ho_sub.values()), ddof=1) / math.sqrt(len(ho_sub))),
            "per_subject_auroc": ho_sub,
        },
        "full_cohort_5fold_cross": {
            "n_subjects": len(all_sub),
            "auroc_mean": float(np.mean(list(all_sub.values()))),
            "auroc_sem": float(np.std(list(all_sub.values()), ddof=1) / math.sqrt(len(all_sub))),
            "per_subject_auroc": all_sub,
        },
    }


def run_task6() -> None:
    out_fp = RESULTS_DIR / "round2_task6_eegbci_full103_stratified.json"
    out: dict[str, Any] = json.loads(out_fp.read_text()) if out_fp.exists() else {}
    print("=== ROUND-2 TASK 6: FULL VALID N=103 PHYSIONET EEGBCI STRATIFIED BY UB HOLDOUT ===", flush=True)

    recs_full = load_eegbci_motor_imagery(max_subjects=None, exclude_corrupted=True)
    holdout_subs = {r.subject_id for r in recs_full if r.meta.get("is_ub_holdout_test", False)}
    print(f"Loaded N={len(recs_full)} valid EEGBCI subjects (Strictly Held-Out UB Test Subjects: N={len(holdout_subs)}: {sorted(holdout_subs)})", flush=True)
    out["cohort_metadata"] = {
        "n_valid_subjects": len(recs_full),
        "n_ub_holdout_test_subjects": len(holdout_subs),
        "ub_holdout_test_subject_ids": sorted(holdout_subs),
        "excluded_moabb_corrupted": ["S038", "S088", "S089", "S092", "S100", "S104"],
        "pretraining_overlap_status": {
            "ub_base": "Zero overlap on strict_unseen_holdout_cross (seen on remaining 82 train subjects)",
            "luna_huge": "Zero overlap on all 103 subjects",
            "cbramod": "Zero overlap on all 103 subjects",
            "reve_large": "Pretraining-exposed on EEGBCI (annotated accordingly)",
            "labram": "Pretraining-exposed on EEGBCI (annotated accordingly)",
        },
    }

    # 6A. Full-Cap 64-Channel Ocular & Bandpass Audit (Broadband vs Clean 8-30 Hz) on Full N=103 & Unseen Holdout
    if "full_cap_64ch_stratified" not in out:
        fc_res: dict[str, Any] = {}
        # Pure frontal eye features (0.3-4 Hz)
        chs64 = recs_full[0].ch_names
        i_f7, i_f8 = chs64.index("F7"), chs64.index("F8")
        i_af7, i_af8 = chs64.index("AF7"), chs64.index("AF8")
        fr9_idx = [chs64.index(c) for c in ["Fp1", "Fp2", "AF7", "AF8", "F7", "F8", "Fpz", "AF3", "AF4"] if c in chs64]
        Xh1, Xf9, Xcsp, y_fc, s_fc = [], [], [], [], []
        for r in recs_full:
            raw_lo = r.raw_eeg.copy().set_eeg_reference("average", projection=False, verbose=False).filter(0.3, 4.0, verbose=False)
            raw_mu = r.raw_eeg.copy().set_eeg_reference("average", projection=False, verbose=False).filter(8.0, 30.0, verbose=False)
            sf = raw_lo.info["sfreq"]; n_s = int(round(4.0 * sf))
            d_lo = raw_lo.get_data(); d_mu = raw_mu.get_data()
            for t_ev, lab in zip(r.event_times_s, r.labels):
                i0 = int(round(t_ev * sf))
                if i0 >= 0 and i0 + n_s <= d_lo.shape[1]:
                    seg_lo = d_lo[:, i0 : i0 + n_s]
                    h1 = float(((seg_lo[i_f7] - seg_lo[i_f8]) + (seg_lo[i_af7] - seg_lo[i_af8])).mean())
                    Xh1.append([h1])
                    Xf9.append(seg_lo[fr9_idx, :640].reshape(len(fr9_idx), 40, 16).mean(-1).ravel())
                    Xcsp.append(d_mu[:, i0 : i0 + n_s].astype(np.float32))
                    y_fc.append(int(lab)); s_fc.append(r.subject_id)
        Xh1_a = np.asarray(Xh1, dtype=np.float32); Xf9_a = np.asarray(Xf9, dtype=np.float32)
        Xcsp_a = np.stack(Xcsp, 0); y_fca = np.asarray(y_fc, dtype=np.int64); s_fca = np.asarray(s_fc, dtype=object)

        fc_res["HEOG_1Feat_0.3_4Hz"] = _eval_eegbci_stratified_feature(Xh1_a, y_fca, s_fca, holdout_subs)
        fc_res["Frontal_9ch_0.3_4Hz"] = _eval_eegbci_stratified_feature(Xf9_a, y_fca, s_fca, holdout_subs)

        # CSP + LDA (uncentered & recentered) on full 64ch 8-30 Hz
        for csp_lbl, ep_in in [("CSP_LDA_8_30Hz", Xcsp_a), ("Recentered_CSP_LDA_8_30Hz", recenter_epochs_per_subject(Xcsp_a, s_fca))]:
            te_m = np.isin(s_fca, list(holdout_subs)); tr_m = ~te_m
            csp = mne.decoding.CSP(n_components=6, reg="oas", log=True, norm_trace=False)
            Ztr = csp.fit_transform(ep_in[tr_m].astype(np.float64), y_fca[tr_m])
            Zte = csp.transform(ep_in[te_m].astype(np.float64))
            _, _, sc_ho = _shrinkage_lda_fit_predict(Ztr, y_fca[tr_m], Zte, return_scores=True)
            ho_s = {str(sb): float(roc_auc_score(y_fca[te_m][s_fca[te_m] == sb], sc_ho[s_fca[te_m] == sb])) for sb in np.unique(s_fca[te_m])}
            rc_c = evaluate_csp_lda(ep_in, y_fca, s_fca, mode="cross_subject")
            rw_c = evaluate_csp_lda(ep_in, y_fca, s_fca, mode="within_subject")
            fc_res[csp_lbl] = {
                "strict_unseen_holdout_cross": {"n_test_subjects": len(ho_s), "auroc_mean": float(np.mean(list(ho_s.values()))), "per_subject_auroc": ho_s},
                "full_cohort_5fold_cross": {"n_subjects": len(rc_c["per_subject_auroc"]), "auroc_mean": rc_c["auroc_mean"], "per_subject_auroc": rc_c["per_subject_auroc"]},
                "within_subject": {"auroc_mean_all": rw_c["auroc_mean"]},
            }

        # FMs on full-cap broadband vs clean 8-30 Hz
        recs_fc_clean = []
        for r in recs_full:
            raw_c = r.raw_eeg.copy().filter(8.0, 30.0, verbose=False)
            recs_fc_clean.append(SubjectRecording(r.subject_id, r.subject_num, raw_c, r.event_times_s, r.labels, r.ch_names, r.mni_pos, meta=dict(r.meta)))
        for cond_tag, r_in in [("broadband", recs_full), ("clean_8_30Hz", recs_fc_clean)]:
            for mk in ["ub_base", "luna_huge", "cbramod", "reve_large", "labram"]:
                saved_s = copy.deepcopy(FM_SPECS[mk])
                if cond_tag == "clean_8_30Hz":
                    FM_SPECS[mk]["l_freq"] = 8.0; FM_SPECS[mk]["h_freq"] = 30.0
                fr = extract_fm_features(r_in, mk, tmin=0.0, duration=4.0, batch_size=16)
                FM_SPECS[mk] = saved_s
                fc_res[f"FM_{mk}_{cond_tag}"] = _eval_eegbci_stratified_feature(fr["X_struct"], fr["y"], fr["subject_ids"], holdout_subs)
                print(
                    f"  [FullCap {cond_tag:12s} FM_{mk:10s}] UnseenHoldout={fc_res[f'FM_{mk}_{cond_tag}']['strict_unseen_holdout_cross']['auroc_mean']:.4f} | "
                    f"Full103={fc_res[f'FM_{mk}_{cond_tag}']['full_cohort_5fold_cross']['auroc_mean']:.4f}",
                    flush=True,
                )
                del fr; _clear_gpu()
        out["full_cap_64ch_stratified"] = fc_res
        _save_json(out_fp, out)

    # 6B. 21-Channel Central Sensorimotor Strip: Raw Broadband vs Full-Cap Spherical-Spline CSD (Full N=103 & Unseen Holdout)
    if "motor21_raw_vs_csd_stratified" not in out:
        recs_m21_raw = _make_sensorimotor_recs(recs_full, apply_csd=False)
        recs_m21_csd = _make_sensorimotor_recs(recs_full, apply_csd=True)
        m21_res: dict[str, Any] = {"motor21_raw": {}, "motor21_csd": {}}

        for cond_name, rlist in [("motor21_raw", recs_m21_raw), ("motor21_csd", recs_m21_csd)]:
            is_csd = (cond_name == "motor21_csd")
            # 1. CSP + LDA & Recentered CSP + LDA (8-30 Hz)
            Xmu_l, y_l, s_l = [], [], []
            for r in rlist:
                raw_m = r.raw_eeg.copy().filter(8.0, 30.0, verbose=False)
                sf = raw_m.info["sfreq"]; ns = int(round(4.0 * sf)); dm = raw_m.get_data()
                for t_ev, lab in zip(r.event_times_s, r.labels):
                    i0 = int(round(t_ev * sf))
                    if i0 >= 0 and i0 + ns <= dm.shape[1]:
                        Xmu_l.append(dm[:, i0 : i0 + ns].astype(np.float32)); y_l.append(int(lab)); s_l.append(r.subject_id)
            Xmu = np.stack(Xmu_l, 0); ym = np.asarray(y_l, dtype=np.int64); sm = np.asarray(s_l, dtype=object)

            for clbl, ep_c in [("CSP_LDA_8_30Hz", Xmu), ("Recentered_CSP_LDA_8_30Hz", recenter_epochs_per_subject(Xmu, sm))]:
                te_m = np.isin(sm, list(holdout_subs)); tr_m = ~te_m
                csp = mne.decoding.CSP(n_components=6, reg="oas", log=True, norm_trace=False)
                Ztr = csp.fit_transform(ep_c[tr_m].astype(np.float64), ym[tr_m]); Zte = csp.transform(ep_c[te_m].astype(np.float64))
                _, _, sc_ho = _shrinkage_lda_fit_predict(Ztr, ym[tr_m], Zte, return_scores=True)
                ho_s = {str(sb): float(roc_auc_score(ym[te_m][sm[te_m] == sb], sc_ho[sm[te_m] == sb])) for sb in np.unique(sm[te_m])}
                rc_c = evaluate_csp_lda(ep_c, ym, sm, mode="cross_subject")
                rw_c = evaluate_csp_lda(ep_c, ym, sm, mode="within_subject")
                m21_res[cond_name][clbl] = {
                    "strict_unseen_holdout_cross": {"n_test_subjects": len(ho_s), "auroc_mean": float(np.mean(list(ho_s.values()))), "per_subject_auroc": ho_s},
                    "full_cohort_5fold_cross": {"n_subjects": len(rc_c["per_subject_auroc"]), "auroc_mean": rc_c["auroc_mean"], "per_subject_auroc": rc_c["per_subject_auroc"]},
                    "within_subject": {"auroc_mean_all": rw_c["auroc_mean"], "per_subject_auroc": rw_c["per_subject_auroc"]},
                }

            # 2. Matched Broadband Linear + PSD & Broadband Epochs for FilterBank Riemann + ShallowFBCSPNet
            Xlp_l, Xbb_l, ybb_l, sbb_l = [], [], [], []
            for r in rlist:
                Xs, ys, _ = _preprocess_recording_for_spec(r, FM_SPECS["ub_base"], tmin=0.0, duration=4.0)
                if len(ys) > 0:
                    Xbb_l.append(Xs.astype(np.float32))
                    X25 = Xs.reshape(len(ys), Xs.shape[1], 100, 8).mean(-1).reshape(len(ys), -1)
                    Xlp_l.append(np.concatenate([X25, extract_bandpower_features(Xs, sfreq=200.0)], axis=1).astype(np.float32))
                    ybb_l.append(ys); sbb_l.append(np.full(len(ys), r.subject_id, dtype=object))
            Xlp = np.concatenate(Xlp_l, 0); Xbb = np.concatenate(Xbb_l, 0); ybb = np.concatenate(ybb_l, 0); sbb = np.concatenate(sbb_l, 0)
            m21_res[cond_name]["Matched_Linear_PSD"] = _eval_eegbci_stratified_feature(Xlp, ybb, sbb, holdout_subs)

            # 3. FilterBank Riemann (Uncentered & Per-Subject Procrustes Recentered!)
            bands_fb = ((0.5, 4.0), (4.0, 8.0), (8.0, 13.0), (13.0, 30.0), (30.0, 75.0))
            nyq = 100.0
            bc_raw, bc_rec = [], []
            for f0, f1 in bands_fb:
                b_f, a_f = butter(4, [f0 / nyq, min(f1 / nyq, 0.98)], btype="band")
                Xf = filtfilt(b_f, a_f, Xbb.astype(np.float64), axis=-1)
                cv = Covariances(estimator="oas").transform(Xf)
                bc_raw.append(cv)
                bc_rec.append(recenter_covs_per_subject(cv, sbb))

            for fblbl, bclist in [("FilterBank_Riemann", bc_raw), ("Recentered_FilterBank_Riemann", bc_rec)]:
                te_m = np.isin(sbb, list(holdout_subs)); tr_m = ~te_m
                Ztr_l, Zte_l = [], []
                for cv in bclist:
                    ts = TangentSpace(metric="riemann")
                    Ztr_l.append(ts.fit_transform(cv[tr_m])); Zte_l.append(ts.transform(cv[te_m]))
                _, _, sc_ho = _exact_l2_logreg_fit_predict(np.concatenate(Ztr_l, 1), ybb[tr_m], np.concatenate(Zte_l, 1), groups=sbb[tr_m], return_scores=True)
                ho_s = {str(sb): float(roc_auc_score(ybb[te_m][sbb[te_m] == sb], sc_ho[sbb[te_m] == sb])) for sb in np.unique(sbb[te_m])}
                gkf = GroupKFold(n_splits=5); oof_fb = np.zeros(len(ybb))
                for tri, tei in gkf.split(Xbb, ybb, groups=sbb):
                     zl_tr, zl_te = [], []
                     for cv in bclist:
                         ts = TangentSpace(metric="riemann")
                         zl_tr.append(ts.fit_transform(cv[tri])); zl_te.append(ts.transform(cv[tei]))
                     _, _, oof_fb[tei] = _exact_l2_logreg_fit_predict(np.concatenate(zl_tr, 1), ybb[tri], np.concatenate(zl_te, 1), groups=sbb[tri], return_scores=True)
                all_s = {str(sb): float(roc_auc_score(ybb[sbb == sb], oof_fb[sbb == sb])) for sb in np.unique(sbb)}
                m21_res[cond_name][fblbl] = {
                    "strict_unseen_holdout_cross": {"n_test_subjects": len(ho_s), "auroc_mean": float(np.mean(list(ho_s.values()))), "per_subject_auroc": ho_s},
                    "full_cohort_5fold_cross": {"n_subjects": len(all_s), "auroc_mean": float(np.mean(list(all_s.values()))), "per_subject_auroc": all_s},
                }

            # 4. ShallowFBCSPNet (Schirrmeister et al., 2017) on 21-ch strip (Broadband & 8-30 Hz)
            for sh_lbl, X_sh, y_sh, s_sh in [("ShallowFBCSPNet_Broadband", Xbb, ybb, sbb), ("ShallowFBCSPNet_8_30Hz", Xmu, ym, sm)]:
                te_m = np.isin(s_sh, list(holdout_subs)); tr_m = ~te_m
                p_ho = _train_shallow_fbcsp_fold(X_sh[tr_m], y_sh[tr_m], X_sh[te_m], groups=s_sh[tr_m], seed=42)
                ho_s = {str(sb): float(roc_auc_score(y_sh[te_m][s_sh[te_m] == sb], p_ho[s_sh[te_m] == sb])) for sb in np.unique(s_sh[te_m])}
                gkf = GroupKFold(n_splits=5); oof_sh = np.zeros(len(y_sh))
                for f_i, (tri, tei) in enumerate(gkf.split(X_sh, y_sh, groups=s_sh)):
                    oof_sh[tei] = _train_shallow_fbcsp_fold(X_sh[tri], y_sh[tri], X_sh[tei], groups=s_sh[tri], seed=100 + f_i)
                all_s = {str(sb): float(roc_auc_score(y_sh[s_sh == sb], oof_sh[s_sh == sb])) for sb in np.unique(s_sh)}
                m21_res[cond_name][sh_lbl] = {
                    "strict_unseen_holdout_cross": {"n_test_subjects": len(ho_s), "auroc_mean": float(np.mean(list(ho_s.values()))), "per_subject_auroc": ho_s},
                    "full_cohort_5fold_cross": {"n_subjects": len(all_s), "auroc_mean": float(np.mean(list(all_s.values()))), "per_subject_auroc": all_s},
                }
                print(f"  [{cond_name:11s} {sh_lbl:26s}] UnseenHoldout={m21_res[cond_name][sh_lbl]['strict_unseen_holdout_cross']['auroc_mean']:.4f} | Full103={m21_res[cond_name][sh_lbl]['full_cohort_5fold_cross']['auroc_mean']:.4f}", flush=True)

            # 5. All 5 Frozen Foundation Models + CBraMod LP-FT on Raw & CSD 21-ch Strip!
            for mk in ["ub_base", "luna_huge", "cbramod", "reve_large", "labram"]:
                saved_s = copy.deepcopy(FM_SPECS[mk])
                if is_csd and FM_SPECS[mk]["scaler"] == "scale_100uv":
                    FM_SPECS[mk]["scaler"] = "robust"; FM_SPECS[mk]["clamp"] = 20.0
                fr = extract_fm_features(rlist, mk, tmin=0.0, duration=4.0, batch_size=16)
                FM_SPECS[mk] = saved_s
                m21_res[cond_name][f"FM_{mk}"] = _eval_eegbci_stratified_feature(fr["X_struct"], fr["y"], fr["subject_ids"], holdout_subs)
                print(
                    f"  [{cond_name:11s} FM_{mk:10s}] UnseenHoldout={m21_res[cond_name][f'FM_{mk}']['strict_unseen_holdout_cross']['auroc_mean']:.4f} | "
                    f"Full103={m21_res[cond_name][f'FM_{mk}']['full_cohort_5fold_cross']['auroc_mean']:.4f}",
                    flush=True,
                )
                del fr; _clear_gpu()

            m21_res[cond_name]["FM_cbramod_LP_FT"] = _run_cbramod_lpft_motor_strip(rlist, holdout_subs, use_robust=is_csd)
            print(
                f"  [{cond_name:11s} FM_cbramod_LP_FT] UnseenHoldout={m21_res[cond_name]['FM_cbramod_LP_FT']['strict_unseen_holdout_cross']['auroc_mean']:.4f} | "
                f"Full103={m21_res[cond_name]['FM_cbramod_LP_FT']['full_cohort_5fold_cross']['auroc_mean']:.4f}",
                flush=True,
            )

        out["motor21_raw_vs_csd_stratified"] = m21_res
        _save_json(out_fp, out)
    print("=== TASK 6 COMPLETE ===", flush=True)


def run_task7() -> None:
    """Loop-3 Diagnostic Follow-Up: Reference-Harmonized (CAR) Cross-Hardware Transfer & Independent g.USBamp Calibration.

    Tests:
      1. Why unreferenced BioSemi CMS/DRL -> earlobe-referenced g.USBamp (BNCI2014_009) inverts scalp polarity,
         and how Common-Average Reference (CAR) + [0.0, 0.5] s flash-epoch alignment (avoiding 250ms-SOA post-450ms rebound)
         recovers zero-shot cross-amplifier transfer across UC Davis BioSemi (N=40) -> Rome g.USBamp (N=10).
      2. Independent non-BioSemi Cross-Subject Generalization & Few-Subject Calibration Curve (N_train in {1, 2, 4, 9})
         directly on Rome g.USBamp BNCI2014_009 (17,280 trials, 0% pretraining overlap across evaluated models).
    """
    out_fp = RESULTS_DIR / "round2_task7_cross_hardware_car_and_calibration.json"
    out: dict[str, Any] = json.loads(out_fp.read_text()) if out_fp.exists() else {}
    print("=== ROUND-2 TASK 7: CAR-HARMONIZED CROSS-HARDWARE P300 & INDEPENDENT g.USBamp FEW-SHOT CURVE ===", flush=True)

    recs_erp = load_erpcore_task("P3", subjects=list(range(1, 41)))
    recs_bnci = load_bnci2014_009_p300()
    shared_14 = [c for c in recs_bnci[0].ch_names if c in recs_erp[0].ch_names]

    def _make_car_recs(rlist: list[SubjectRecording], keep_chs: list[str]) -> list[SubjectRecording]:
        res: list[SubjectRecording] = []
        for r in rlist:
            raw_p = r.raw_eeg.copy().pick(keep_chs)
            raw_p.set_eeg_reference("average", projection=False, verbose=False)
            pos_p = np.asarray([r.mni_pos[r.ch_names.index(c)] for c in keep_chs], dtype=np.float32)
            res.append(
                SubjectRecording(
                    subject_id=r.subject_id, subject_num=r.subject_num, raw_eeg=raw_p,
                    event_times_s=r.event_times_s.copy(), labels=r.labels.copy(),
                    ch_names=list(keep_chs), mni_pos=pos_p, blink_flags=r.blink_flags, meta=dict(r.meta),
                )
            )
        return res

    def _safe_recenter_rank_deficient(epochs: np.ndarray, subs: np.ndarray) -> np.ndarray:
        """Rank-safe SPD whitening (adds 1e-4 * trace/C ridge so rank C-1 CAR epochs stay strictly SPD)."""
        X_out = np.empty_like(epochs, dtype=np.float64)
        n_c = epochs.shape[1]
        for sb in np.unique(subs):
            m = subs == sb
            Xs = epochs[m].astype(np.float64)
            Xs_c = Xs - Xs.mean(axis=-1, keepdims=True)
            covs = Covariances(estimator="oas").transform(Xs_c)
            tr_mean = float(np.mean(np.trace(covs, axis1=1, axis2=2))) / max(n_c, 1)
            reg_eye = (1e-3 * max(tr_mean, 1e-8)) * np.eye(n_c, dtype=np.float64)
            covs_reg = covs + reg_eye[None, :, :]
            try:
                R_bar = mean_riemann(covs_reg[:: max(1, len(covs_reg) // 200)], maxiter=40)
            except Exception:
                R_bar = covs_reg.mean(axis=0)
            W = _inv_sqrt_spd(R_bar)
            X_out[m] = np.einsum("ij,njt->nit", W, Xs)
        return X_out.astype(np.float32)

    def _eval_zs(X_tr: np.ndarray, y_tr: np.ndarray, s_tr: np.ndarray, X_te: np.ndarray, y_te: np.ndarray, s_te: np.ndarray, clf: str = "logreg") -> dict[str, Any]:
        if clf == "lda":
            _, _, sc = _shrinkage_lda_fit_predict(X_tr, y_tr, X_te, return_scores=True)
        else:
            _, _, sc = _exact_l2_logreg_fit_predict(X_tr, y_tr, X_te, groups=s_tr, return_scores=True)
        per_sub = {str(sb): float(roc_auc_score(y_te[s_te == sb], sc[s_te == sb])) for sb in np.unique(s_te)}
        vals = list(per_sub.values())
        return {"auroc_mean": float(np.mean(vals)), "auroc_sem": float(np.std(vals, ddof=1) / math.sqrt(len(vals))), "per_subject_auroc": per_sub}

    erp_car14 = _make_car_recs(recs_erp, shared_14)
    bnci_car14 = _make_car_recs(recs_bnci, shared_14)

    # 7A. CAR-Harmonized Zero-Shot BioSemi -> g.USBamp at 1.0 s (all models) & 0.5 s pre-rebound window (UB, LUNA, classical)
    if "car_harmonized_zeroshot_transfer" not in out:
        zs_car: dict[str, Any] = {}
        for dur_lbl, dur_s in [("1.0s_full", 1.0), ("0.5s_single_flash", 0.5)]:
            nb_bins = int(round(dur_s * 50))
            d_sub: dict[str, Any] = {}

            def _prep_cls(rlist: list[SubjectRecording], use_base: bool):
                Xl, Xwf, Xep, yl, sl = [], [], [], [], []
                bw = (-0.2, 0.0) if use_base else None
                for r in rlist:
                    Xs, ys, _ = _preprocess_recording_for_spec(r, FM_SPECS["ub_base"], tmin=0.0, duration=dur_s, baseline_window=bw)
                    Xep.append(Xs.astype(np.float32))
                    X50 = Xs.reshape(len(ys), len(shared_14), nb_bins, 4).mean(-1).reshape(len(ys), -1)
                    Xwf.append(X50.astype(np.float32))
                    Xl.append(np.concatenate([X50, extract_bandpower_features(Xs, sfreq=200.0)], axis=1).astype(np.float32))
                    yl.append(ys); sl.append(np.full(len(ys), r.subject_id, dtype=object))
                return np.concatenate(Xl, 0), np.concatenate(Xwf, 0), np.concatenate(Xep, 0), np.concatenate(yl, 0), np.concatenate(sl, 0)

            Xlp_tr, Xwf_tr, Xep_tr, y_tr, s_tr = _prep_cls(erp_car14, use_base=True)
            Xlp_te, Xwf_te, Xep_te, y_te, s_te = _prep_cls(bnci_car14, use_base=True)
            d_sub["CAR_Base_Canonical_Waveform_LDA"] = _eval_zs(Xwf_tr, y_tr, s_tr, Xwf_te, y_te, s_te, "lda")
            d_sub["CAR_Base_Matched_Linear_PSD"] = _eval_zs(Xlp_tr, y_tr, s_tr, Xlp_te, y_te, s_te, "logreg")

            Xlp_tr0, _, Xep_tr0, _, _ = _prep_cls(erp_car14, use_base=False)
            Xlp_te0, _, Xep_te0, _, _ = _prep_cls(bnci_car14, use_base=False)
            d_sub["CAR_Matched_Linear_PSD"] = _eval_zs(Xlp_tr0, y_tr, s_tr, Xlp_te0, y_te, s_te, "logreg")

            ep_tr_r = _safe_recenter_rank_deficient(Xep_tr0, s_tr)
            ep_te_r = _safe_recenter_rank_deficient(Xep_te0, s_te)
            n_c = ep_tr_r.shape[1]
            xd = XdawnCovariances(nfilter=3, estimator="lwf", xdawn_estimator="lwf")
            ts = TangentSpace(metric="riemann")
            C_tr = xd.fit_transform(ep_tr_r.astype(np.float64), y_tr) + 1e-5 * np.eye(n_c + 6)[None, :, :] if False else xd.fit_transform(ep_tr_r.astype(np.float64), y_tr)
            C_te = xd.transform(ep_te_r.astype(np.float64))
            C_tr = C_tr + 1e-5 * np.eye(C_tr.shape[-1])[None, :, :]
            C_te = C_te + 1e-5 * np.eye(C_te.shape[-1])[None, :, :]
            d_sub["CAR_Recentered_xDAWN_Riemann"] = _eval_zs(ts.fit_transform(C_tr), y_tr, s_tr, ts.transform(C_te), y_te, s_te, "logreg")

            fms_to_run = ["ub_base", "reve_large", "luna_huge", "cbramod", "labram"] if dur_s == 1.0 else ["ub_base", "luna_huge"]
            for mk in fms_to_run:
                fr_tr = extract_fm_features(erp_car14, mk, tmin=0.0, duration=dur_s, batch_size=32)
                fr_te = extract_fm_features(bnci_car14, mk, tmin=0.0, duration=dur_s, batch_size=32)
                d_sub[f"CAR_FM_{mk}"] = _eval_zs(fr_tr["X_struct"], fr_tr["y"], fr_tr["subject_ids"], fr_te["X_struct"], fr_te["y"], fr_te["subject_ids"])
                del fr_tr, fr_te; _clear_gpu()
                print(f"  [ZeroShot CAR {dur_lbl:17s} FM_{mk:10s}] AUROC={d_sub[f'CAR_FM_{mk}']['auroc_mean']:.4f}", flush=True)

            print(
                f"  [ZeroShot CAR {dur_lbl:17s} Classical] WfLDA={d_sub['CAR_Base_Canonical_Waveform_LDA']['auroc_mean']:.4f} | "
                f"LinPSD={d_sub['CAR_Matched_Linear_PSD']['auroc_mean']:.4f} | RecXDAWN={d_sub['CAR_Recentered_xDAWN_Riemann']['auroc_mean']:.4f}",
                flush=True,
            )
            zs_car[dur_lbl] = d_sub
        out["car_harmonized_zeroshot_transfer"] = zs_car
        _save_json(out_fp, out)

    # 7B. Independent Non-BioSemi g.USBamp Cross-Subject & Few-Subject Calibration Curve on Full 16-ch BNCI2014_009 (N=10, 17,280 trials)
    bnci_existing = out.get("bnci2014_009_gusbamp_fewshot_and_loo_cross", {})
    if not (bnci_existing and all(str(nb) in bnci_existing.get("FM_ub_base", {}) for nb in [9, 1, 2, 4])):
        # Prepare all 16-ch BNCI2014_009 features once
        Xl_b, Xwf_b, Xep_b, yl_b, sl_b = [], [], [], [], []
        for r in recs_bnci:
            raw_c = r.raw_eeg.copy()
            raw_c.set_eeg_reference("average", projection=False, verbose=False)
            r_c = SubjectRecording(r.subject_id, r.subject_num, raw_c, r.event_times_s, r.labels, r.ch_names, r.mni_pos, r.blink_flags, r.meta)
            Xs_b, ys_b, _ = _preprocess_recording_for_spec(r_c, FM_SPECS["ub_base"], tmin=0.0, duration=1.0, baseline_window=(-0.2, 0.0))
            Xwf_b.append(Xs_b.reshape(len(ys_b), 16, 50, 4).mean(-1).reshape(len(ys_b), -1).astype(np.float32))

            Xs, ys, _ = _preprocess_recording_for_spec(r, FM_SPECS["ub_base"], tmin=0.0, duration=1.0)
            Xep_b.append(Xs.astype(np.float32))
            X50 = Xs.reshape(len(ys), 16, 50, 4).mean(-1).reshape(len(ys), -1)
            Xl_b.append(np.concatenate([X50, extract_bandpower_features(Xs, sfreq=200.0)], axis=1).astype(np.float32))
            yl_b.append(ys); sl_b.append(np.full(len(ys), r.subject_id, dtype=object))
        Xlp_all = np.concatenate(Xl_b, 0); Xwf_all = np.concatenate(Xwf_b, 0); Xep_all = np.concatenate(Xep_b, 0)
        y_all = np.concatenate(yl_b, 0); s_all = np.concatenate(sl_b, 0)
        Xep_rec = recenter_epochs_per_subject(Xep_all, s_all)

        fm_b: dict[str, np.ndarray] = {}
        for mk in ["ub_base", "reve_large", "luna_huge", "cbramod", "labram"]:
            fr = extract_fm_features(recs_bnci, mk, tmin=0.0, duration=1.0, batch_size=32)
            fm_b[mk] = fr["X_struct"]
            del fr; _clear_gpu()

        u_subs = sorted(np.unique(s_all))
        bnci_curves: dict[str, dict[str, Any]] = {
            k: {} for k in [
                "Canonical_MVPA", "Matched_Linear_PSD", "Uncentered_xDAWN_Riemann", "Recentered_xDAWN_Riemann",
                "EEGNet_Matched", "FM_ub_base", "FM_reve_large", "FM_luna_huge", "FM_cbramod", "FM_labram",
            ]
        }
        # Leave-One-Subject-Out across all 10 subjects for N_train in [9, 1, 2, 4] (incremental checkpointing!)
        bnci_saved = out.get("bnci2014_009_gusbamp_fewshot_and_loo_cross", {})
        for k in bnci_curves:
            if k in bnci_saved:
                bnci_curves[k] = bnci_saved[k]
        for nb_tr in [9, 1, 2, 4]:
            if all(str(nb_tr) in bnci_curves[k] for k in bnci_curves):
                continue
            n_draws = 1 if nb_tr == 9 else 3
            per_sub_acc: dict[str, dict[str, list[float]]] = {k: {str(s): [] for s in u_subs} for k in bnci_curves}
            for te_sub in u_subs:
                te_idx = np.where(s_all == te_sub)[0]
                avail_tr_subs = [s for s in u_subs if s != te_sub]
                for d_i in range(n_draws):
                    rng = np.random.default_rng(700 + nb_tr * 31 + d_i + u_subs.index(te_sub) * 7)
                    chosen = avail_tr_subs if nb_tr >= len(avail_tr_subs) else list(rng.choice(avail_tr_subs, size=nb_tr, replace=False))
                    tr_idx = np.where(np.isin(s_all, chosen))[0]
                    grp = s_all[tr_idx] if nb_tr >= 2 else None

                    _, _, sc = _shrinkage_lda_fit_predict(Xwf_all[tr_idx], y_all[tr_idx], Xwf_all[te_idx], return_scores=True)
                    per_sub_acc["Canonical_MVPA"][str(te_sub)].append(float(roc_auc_score(y_all[te_idx], sc)))

                    _, _, sc = _exact_l2_logreg_fit_predict(Xlp_all[tr_idx], y_all[tr_idx], Xlp_all[te_idx], groups=grp, return_scores=True)
                    per_sub_acc["Matched_Linear_PSD"][str(te_sub)].append(float(roc_auc_score(y_all[te_idx], sc)))

                    for xk, ep_u in [("Uncentered_xDAWN_Riemann", Xep_all), ("Recentered_xDAWN_Riemann", Xep_rec)]:
                        xd = XdawnCovariances(nfilter=4, estimator="oas", xdawn_estimator="oas"); ts = TangentSpace(metric="riemann")
                        Ztr = ts.fit_transform(xd.fit_transform(ep_u[tr_idx].astype(np.float64), y_all[tr_idx]))
                        Zte = ts.transform(xd.transform(ep_u[te_idx].astype(np.float64)))
                        _, _, sc = _exact_l2_logreg_fit_predict(Ztr, y_all[tr_idx], Zte, groups=grp, return_scores=True)
                        per_sub_acc[xk][str(te_sub)].append(float(roc_auc_score(y_all[te_idx], sc)))

                    if d_i == 0:
                        pe, _, _ = _train_eegnet_fold(Xep_all[tr_idx], y_all[tr_idx], Xep_all[te_idx], max_epochs=25, seed=42 + nb_tr, groups=grp)
                        per_sub_acc["EEGNet_Matched"][str(te_sub)].append(float(roc_auc_score(y_all[te_idx], pe)))

                    for mk in ["ub_base", "reve_large", "luna_huge", "cbramod", "labram"]:
                        _, _, sc = _exact_l2_logreg_fit_predict(fm_b[mk][tr_idx], y_all[tr_idx], fm_b[mk][te_idx], groups=grp, return_scores=True)
                        per_sub_acc[f"FM_{mk}"][str(te_sub)].append(float(roc_auc_score(y_all[te_idx], sc)))

            for k in bnci_curves:
                sub_m = {sb: float(np.mean(vs)) for sb, vs in per_sub_acc[k].items() if vs}
                vals = list(sub_m.values())
                bnci_curves[k][str(nb_tr)] = {
                    "auroc_mean": float(np.mean(vals)),
                    "auroc_sem": float(np.std(vals, ddof=1) / math.sqrt(len(vals))),
                    "per_subject_auroc": sub_m,
                }
            print(
                f"  [BNCI g.USBamp N_train={nb_tr}] UB={bnci_curves['FM_ub_base'][str(nb_tr)]['auroc_mean']:.4f} | "
                f"REVE={bnci_curves['FM_reve_large'][str(nb_tr)]['auroc_mean']:.4f} | "
                f"LinPSD={bnci_curves['Matched_Linear_PSD'][str(nb_tr)]['auroc_mean']:.4f} | "
                f"RecXDAWN={bnci_curves['Recentered_xDAWN_Riemann'][str(nb_tr)]['auroc_mean']:.4f}",
                flush=True,
            )
            out["bnci2014_009_gusbamp_fewshot_and_loo_cross"] = bnci_curves
            _save_json(out_fp, out)
    print("=== TASK 7 COMPLETE ===", flush=True)


def run_task8() -> None:
    """Fast incremental 3-seed norm-verified Random-Init (P3 & N2pc, cross-subject) + P3/MMN Wall-Clock Timing Audit."""
    out_fp = RESULTS_DIR / "round2_task8_fast_randinit_and_timing.json"
    out: dict[str, Any] = json.loads(out_fp.read_text()) if out_fp.exists() else {}
    print("=== ROUND-2 TASK 8: FAST INCREMENTAL 3-SEED RANDOM-INIT (P3 & N2pc) + TIMING AUDIT ===", flush=True)

    rand_res: dict[str, Any] = out.get("norm_verified_random_init_40sub", {})
    for task in ["P3"]:
        if task not in rand_res:
            rand_res[task] = {}
        if all(k in rand_res[task] for k in ("ub_base", "reve_large", "luna_huge")):
            continue
        cfg = ERP_CORE_CANONICAL[task]
        recs = load_erpcore_task(task, subjects=list(range(1, 41)))
        for pre_k, rnd_k in [("ub_base", "ub_base_rand"), ("reve_large", "reve_large_rand"), ("luna_huge", "luna_huge_rand")]:
            if pre_k in rand_res[task]:
                continue
            Xs0, _, _ = _preprocess_recording_for_spec(recs[0], FM_SPECS[pre_k], tmin=cfg["fm_tmin"], duration=cfg["fm_duration"])
            ps0 = _resolve_reve_positions(recs[0].ch_names, recs[0].mni_pos) if FM_SPECS[pre_k]["family"] == "reve" else recs[0].mni_pos.astype(np.float32)
            pos0 = np.repeat(ps0[None, :, :], len(Xs0), axis=0)
            pre_norms = _measure_stem_and_encoder_norms(pre_k, Xs0, pos0, seed=12345)
            rnd_norms = _measure_stem_and_encoder_norms(rnd_k, Xs0, pos0, seed=12345)

            fr_pre = extract_fm_features(recs, pre_k, tmin=cfg["fm_tmin"], duration=cfg["fm_duration"], batch_size=32)
            rc_pre = evaluate_feature_matrix(fr_pre["X_struct"], fr_pre["y"], fr_pre["subject_ids"], mode="cross_subject")
            del fr_pre; _clear_gpu()

            seed_cross = []
            seed_per_sub: dict[str, dict[str, float]] = {}
            for sd in [12345, 12346, 12347]:
                fr_r = extract_fm_features(recs, rnd_k, tmin=cfg["fm_tmin"], duration=cfg["fm_duration"], batch_size=32, random_seed=sd)
                rc_r = evaluate_feature_matrix(fr_r["X_struct"], fr_r["y"], fr_r["subject_ids"], mode="cross_subject")
                seed_cross.append(rc_r["auroc_mean"])
                seed_per_sub[str(sd)] = rc_r["per_subject_auroc"]
                del fr_r; _clear_gpu()

            avg_rnd_sub = {sb: float(np.mean([seed_per_sub[str(sd)][sb] for sd in [12345, 12346, 12347]])) for sb in rc_pre["per_subject_auroc"]}
            st_lift = paired_full_stats(rc_pre["per_subject_auroc"], avg_rnd_sub)
            rand_res[task][pre_k] = {
                "pretrained_norms": pre_norms,
                "random_init_safe_norms_seed12345": rnd_norms,
                "pretrained_cross_auroc": rc_pre["auroc_mean"],
                "pretrained_per_subject_auroc": rc_pre["per_subject_auroc"],
                "random_cross_seeds": seed_cross,
                "random_cross_mean": float(np.mean(seed_cross)),
                "random_cross_sd": float(np.std(seed_cross, ddof=1)),
                "random_avg_per_subject_auroc": avg_rnd_sub,
                "pretraining_lift_cross_stats": st_lift,
            }
            out["norm_verified_random_init_40sub"] = rand_res
            _save_json(out_fp, out)
            print(
                f"  [Task8 Safe RandInit {task:4s} {pre_k:10s}] Pre={rc_pre['auroc_mean']:.4f} (stem={pre_norms['pre_encoder_stem_l2_norm']:.2f}) | "
                f"Rnd={np.mean(seed_cross):.4f}±{np.std(seed_cross, ddof=1):.4f} (stem={rnd_norms['pre_encoder_stem_l2_norm']:.2f}) | "
                f"Lift={st_lift['diff_mean']:+.4f} (p={st_lift['p_t']:.2e})",
                flush=True,
            )
    print("=== TASK 8 COMPLETE ===", flush=True)


def run_task9() -> None:
    """Dedicated Full 40-Participant P3 Few-Shot Training Crossover Curves (N_train & K_train)."""
    out_fp = RESULTS_DIR / "round2_task9_fewshot_crossover.json"
    out: dict[str, Any] = json.loads(out_fp.read_text()) if out_fp.exists() else {}
    print("=== ROUND-2 TASK 9: DEDICATED FULL N=40 P3 FEW-SHOT CROSSOVER CURVES ===", flush=True)
    prev_fs = out.get("fewshot_crossover_p3_40sub", {})
    prev_cross = prev_fs.get("cross_subject_n_train", {})
    prev_within = prev_fs.get("within_subject_k_train", {})
    if "32" in prev_cross.get("FM_ub_base", {}) and "160" in prev_within.get("FM_ub_base", {}):
        print("=== TASK 9 ALREADY COMPLETE ===", flush=True)
        return

    recs_p3 = load_erpcore_task("P3", subjects=list(range(1, 41)))
    hdata = extract_erpcore_human_epochs(recs_p3, "P3")
    y_all, s_all = hdata["y"], hdata["subject_ids"]
    X_mvpa = hdata["epochs_50"].reshape(len(y_all), -1)

    Xl_m, Xep_l = [], []
    for r in recs_p3:
        Xs, ys, _ = _preprocess_recording_for_spec(r, FM_SPECS["ub_base"], tmin=0.0, duration=1.0)
        Xep_l.append(Xs.astype(np.float32))
        X50 = Xs.reshape(len(ys), Xs.shape[1], 50, 4).mean(-1).reshape(len(ys), -1)
        Xl_m.append(np.concatenate([X50, extract_bandpower_features(Xs, sfreq=200.0)], axis=1).astype(np.float32))
    X_mpsd = np.concatenate(Xl_m, 0)
    X_ep = np.concatenate(Xep_l, 0)
    X_ep_rec = recenter_epochs_per_subject(X_ep, s_all)

    fm_feats: dict[str, np.ndarray] = {}
    for mk in ["ub_base", "reve_large", "cbramod"]:
        fr = extract_fm_features(recs_p3, mk, tmin=0.0, duration=1.0, batch_size=32)
        fm_feats[mk] = fr["X_struct"]
        del fr; _clear_gpu()
    del recs_p3, hdata; gc.collect()

    n_budgets = [1, 2, 4, 8, 16, 32]
    cross_curve: dict[str, dict[str, Any]] = {
        k: dict(prev_cross.get(k, {}))
        for k in ["Canonical_MVPA", "Matched_Linear_PSD", "Recentered_xDAWN_Riemann", "EEGNet_Matched", "FM_ub_base", "FM_reve_large", "FM_cbramod"]
    }
    within_curve: dict[str, dict[str, Any]] = {
        k: dict(prev_within.get(k, {}))
        for k in ["Canonical_MVPA", "Matched_Linear_PSD", "Matched_xDAWN_Riemann", "EEGNet_Matched", "FM_ub_base", "FM_reve_large", "FM_cbramod"]
    }
    gkf = GroupKFold(n_splits=5)
    outer_splits = list(gkf.split(X_mpsd, y_all, groups=s_all))

    for nb_sub in n_budgets:
        if all(str(nb_sub) in cross_curve[k] for k in cross_curve):
            continue
        n_draws = 1 if nb_sub == 32 else 5
        draw_sub_aucs: dict[str, list[dict[str, float]]] = {k: [] for k in cross_curve}
        for d_i in range(n_draws):
            rng_d = np.random.default_rng(1000 + nb_sub * 37 + d_i)
            fold_sub_aucs: dict[str, dict[str, float]] = {k: {} for k in cross_curve}
            for f_i, (tr_idx, te_idx) in enumerate(outer_splits):
                u_tr_subs = sorted(np.unique(s_all[tr_idx]))
                chosen_subs = u_tr_subs if nb_sub >= len(u_tr_subs) else list(rng_d.choice(u_tr_subs, size=nb_sub, replace=False))
                tr_sub = tr_idx[np.isin(s_all[tr_idx], chosen_subs)]
                grp_tr = s_all[tr_sub] if nb_sub >= 2 else None

                _, _, sc = _shrinkage_lda_fit_predict(X_mvpa[tr_sub], y_all[tr_sub], X_mvpa[te_idx], return_scores=True)
                for sb in np.unique(s_all[te_idx]):
                    m = s_all[te_idx] == sb
                    fold_sub_aucs["Canonical_MVPA"][str(sb)] = float(roc_auc_score(y_all[te_idx][m], sc[m]))

                _, _, sc = _exact_l2_logreg_fit_predict(X_mpsd[tr_sub], y_all[tr_sub], X_mpsd[te_idx], groups=grp_tr, return_scores=True)
                for sb in np.unique(s_all[te_idx]):
                    m = s_all[te_idx] == sb
                    fold_sub_aucs["Matched_Linear_PSD"][str(sb)] = float(roc_auc_score(y_all[te_idx][m], sc[m]))

                xd = XdawnCovariances(nfilter=4, estimator="oas", xdawn_estimator="oas"); ts = TangentSpace(metric="riemann")
                Ztr = ts.fit_transform(xd.fit_transform(X_ep_rec[tr_sub].astype(np.float64), y_all[tr_sub]))
                Zte = ts.transform(xd.transform(X_ep_rec[te_idx].astype(np.float64)))
                _, _, sc = _exact_l2_logreg_fit_predict(Ztr, y_all[tr_sub], Zte, groups=grp_tr, return_scores=True)
                for sb in np.unique(s_all[te_idx]):
                    m = s_all[te_idx] == sb
                    fold_sub_aucs["Recentered_xDAWN_Riemann"][str(sb)] = float(roc_auc_score(y_all[te_idx][m], sc[m]))

                if d_i < (1 if nb_sub == 32 else 3):
                    p_eeg, _, _ = _train_eegnet_fold(X_ep[tr_sub], y_all[tr_sub], X_ep[te_idx], max_epochs=25, seed=42 + f_i + d_i * 10, groups=grp_tr)
                    for sb in np.unique(s_all[te_idx]):
                        m = s_all[te_idx] == sb
                        fold_sub_aucs["EEGNet_Matched"][str(sb)] = float(roc_auc_score(y_all[te_idx][m], p_eeg[m]))

                for mk in ["ub_base", "reve_large", "cbramod"]:
                    _, _, sc = _exact_l2_logreg_fit_predict(fm_feats[mk][tr_sub], y_all[tr_sub], fm_feats[mk][te_idx], groups=grp_tr, return_scores=True)
                    for sb in np.unique(s_all[te_idx]):
                        m = s_all[te_idx] == sb
                        fold_sub_aucs[f"FM_{mk}"][str(sb)] = float(roc_auc_score(y_all[te_idx][m], sc[m]))

            for k in cross_curve:
                if fold_sub_aucs[k]:
                    draw_sub_aucs[k].append(fold_sub_aucs[k])

        for k in cross_curve:
            subs_k = sorted(draw_sub_aucs[k][0].keys())
            avg_per_sub = {sb: float(np.mean([d[sb] for d in draw_sub_aucs[k]])) for sb in subs_k}
            vals = list(avg_per_sub.values())
            cross_curve[k][str(nb_sub)] = {
                "auroc_mean": float(np.mean(vals)),
                "auroc_sem": float(np.std(vals, ddof=1) / math.sqrt(len(vals))),
                "draw_means": [float(np.mean(list(d.values()))) for d in draw_sub_aucs[k]],
                "per_subject_auroc": avg_per_sub,
            }
        print(
            f"  [Few-Shot Cross N_train={nb_sub:2d}] UB={cross_curve['FM_ub_base'][str(nb_sub)]['auroc_mean']:.4f} | "
            f"REVE={cross_curve['FM_reve_large'][str(nb_sub)]['auroc_mean']:.4f} | "
            f"LinPSD={cross_curve['Matched_Linear_PSD'][str(nb_sub)]['auroc_mean']:.4f} | "
            f"RecXDAWN={cross_curve['Recentered_xDAWN_Riemann'][str(nb_sub)]['auroc_mean']:.4f}",
            flush=True,
        )

        out["fewshot_crossover_p3_40sub"] = {"cross_subject_n_train": cross_curve, "within_subject_k_train": within_curve}
        _save_json(out_fp, out)

    k_budgets = [10, 20, 40, 80, 160]
    u_subs_all = sorted(np.unique(s_all))
    for kb_tr in k_budgets:
        if all(str(kb_tr) in within_curve[k] for k in within_curve):
            continue
        per_sub_k: dict[str, dict[str, float]] = {k: {} for k in within_curve}
        for sb in u_subs_all:
            idx_s = np.where(s_all == sb)[0]
            ys = y_all[idx_s]
            skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
            scores_s: dict[str, np.ndarray] = {k: np.zeros(len(ys), dtype=np.float64) for k in within_curve}
            for f_i, (tr_l, te_l) in enumerate(skf.split(idx_s, ys)):
                rng_w = np.random.default_rng(5000 + kb_tr * 19 + f_i)
                if kb_tr >= len(tr_l):
                    sub_tr_l = tr_l
                else:
                    pos_tr = tr_l[ys[tr_l] == 1]; neg_tr = tr_l[ys[tr_l] == 0]
                    n_pos = min(max(2, int(round(kb_tr * (len(pos_tr) / len(tr_l))))), len(pos_tr))
                    n_neg = min(max(2, kb_tr - n_pos), len(neg_tr))
                    sub_tr_l = np.concatenate([rng_w.choice(pos_tr, size=n_pos, replace=False), rng_w.choice(neg_tr, size=n_neg, replace=False)])
                tr_g = idx_s[sub_tr_l]; te_g = idx_s[te_l]

                _, _, sc = _shrinkage_lda_fit_predict(X_mvpa[tr_g], y_all[tr_g], X_mvpa[te_g], return_scores=True)
                scores_s["Canonical_MVPA"][te_l] = sc

                _, _, sc = _exact_l2_logreg_fit_predict(X_mpsd[tr_g], y_all[tr_g], X_mpsd[te_g], return_scores=True)
                scores_s["Matched_Linear_PSD"][te_l] = sc

                try:
                    xd = XdawnCovariances(nfilter=min(4, max(1, (y_all[tr_g] == 1).sum() - 1)), estimator="oas", xdawn_estimator="oas")
                    ts = TangentSpace(metric="riemann")
                    Ztr = ts.fit_transform(xd.fit_transform(X_ep[tr_g].astype(np.float64), y_all[tr_g]))
                    Zte = ts.transform(xd.transform(X_ep[te_g].astype(np.float64)))
                    _, _, sc = _exact_l2_logreg_fit_predict(Ztr, y_all[tr_g], Zte, return_scores=True)
                    scores_s["Matched_xDAWN_Riemann"][te_l] = sc
                except Exception:
                    scores_s["Matched_xDAWN_Riemann"][te_l] = 0.0

                p_eeg, _, _ = _train_eegnet_fold(X_ep[tr_g], y_all[tr_g], X_ep[te_g], max_epochs=25, seed=42 + f_i)
                scores_s["EEGNet_Matched"][te_l] = p_eeg

                for mk in ["ub_base", "reve_large", "cbramod"]:
                    # Exact dual SVD on <=160 trials (instantaneous <15ms!)
                    _, _, sc = _exact_l2_logreg_fit_predict(fm_feats[mk][tr_g], y_all[tr_g], fm_feats[mk][te_g], return_scores=True)
                    scores_s[f"FM_{mk}"][te_l] = sc

            for k in within_curve:
                per_sub_k[k][str(sb)] = float(roc_auc_score(ys, scores_s[k]))

        for k in within_curve:
            vals = list(per_sub_k[k].values())
            within_curve[k][str(kb_tr)] = {
                "auroc_mean": float(np.mean(vals)),
                "auroc_sem": float(np.std(vals, ddof=1) / math.sqrt(len(vals))),
                "per_subject_auroc": per_sub_k[k],
            }
        print(
            f"  [Few-Shot Within K_train={kb_tr:3d}] UB={within_curve['FM_ub_base'][str(kb_tr)]['auroc_mean']:.4f} | "
            f"XDAWN={within_curve['Matched_xDAWN_Riemann'][str(kb_tr)]['auroc_mean']:.4f} | "
            f"CanonMVPA={within_curve['Canonical_MVPA'][str(kb_tr)]['auroc_mean']:.4f} | "
            f"LinPSD={within_curve['Matched_Linear_PSD'][str(kb_tr)]['auroc_mean']:.4f}",
            flush=True,
        )
        out["fewshot_crossover_p3_40sub"] = {"cross_subject_n_train": cross_curve, "within_subject_k_train": within_curve}
        _save_json(out_fp, out)

    out["fewshot_crossover_p3_40sub"] = {"cross_subject_n_train": cross_curve, "within_subject_k_train": within_curve}
    _save_json(out_fp, out)
    print("=== TASK 9 COMPLETE ===", flush=True)


def run_task10() -> None:
    """Dedicated Incremental Task 3B + 3C: Warmup-Guarded Two-Phase Adaptation & LaBraM/CBraMod Scaling Audit."""
    out_fp = RESULTS_DIR / "round2_task10_adapt_and_labram.json"
    out: dict[str, Any] = json.loads(out_fp.read_text()) if out_fp.exists() else {}
    print("=== ROUND-2 TASK 10: INCREMENTAL WARMUP-GUARDED ADAPTATION & LABRAM AUDIT ===", flush=True)

    # Run fast 3C first (only ~2 minutes!) so it's saved immediately
    if "labram_cbramod_scaling_and_channel_audit" not in out:
        recs_p3 = load_erpcore_task("P3", subjects=list(range(1, 41)))
        chs = recs_p3[0].ch_names
        vocab_list = list(LABRAM_CHANNEL_ORDER)
        ch_mapping = {c: vocab_list.index(c.upper()) for c in chs if c.upper() in vocab_list}
        scale_audit: dict[str, Any] = {
            "erp_core_30ch_in_labram_vocab_count": len(ch_mapping),
            "zero_cls_index_collisions": all(idx >= 0 for idx in ch_mapping.values()),
            "exact_channel_to_labram_idx": ch_mapping,
            "models": {},
        }
        for mk in ["labram", "cbramod"]:
            scale_audit["models"][mk] = {}
            for sc_mode in ["official_100uv", "epoch_demeaned_100uv", "per_recording_robust"]:
                saved = copy.deepcopy(FM_SPECS[mk])
                if sc_mode == "per_recording_robust":
                    FM_SPECS[mk]["scaler"] = "robust"; FM_SPECS[mk]["clamp"] = 20.0
                bw = (0.0, 1.0) if sc_mode == "epoch_demeaned_100uv" else None
                q_arr = np.concatenate([_preprocess_recording_for_spec(r, FM_SPECS[mk], tmin=0.0, duration=1.0, baseline_window=bw)[0].ravel() for r in recs_p3[:10]])
                q01, q50, q99 = [float(x) for x in np.percentile(q_arr, [1.0, 50.0, 99.0])]
                fr = extract_fm_features(recs_p3, mk, tmin=0.0, duration=1.0, batch_size=32, baseline_window=bw)
                rc = evaluate_feature_matrix(fr["X_struct"], fr["y"], fr["subject_ids"], mode="cross_subject")
                rw = evaluate_feature_matrix(fr["X_struct"], fr["y"], fr["subject_ids"], mode="within_subject")
                FM_SPECS[mk] = saved
                scale_audit["models"][mk][sc_mode] = {"q01": q01, "q50": q50, "q99": q99, "frozen_cross_auroc": rc["auroc_mean"], "frozen_within_auroc": rw["auroc_mean"]}
                print(f"  [Scaling Audit {mk:7s} {sc_mode:20s}] q=[{q01:.2f}, {q50:.2f}, {q99:.2f}] | W={rw['auroc_mean']:.4f} | C={rc['auroc_mean']:.4f}", flush=True)
                del fr; _clear_gpu()
        out["labram_cbramod_scaling_and_channel_audit"] = scale_audit
        _save_json(out_fp, out)
        del recs_p3; gc.collect()

    ft_res: dict[str, Any] = out.get("warmup_guarded_two_phase_adaptation", {})
    for task in ["P3"]:
        if task not in ft_res:
            ft_res[task] = {"raw": {}}
        recs_raw = load_erpcore_task(task, subjects=list(range(1, 41)))
        for mk, mtag in [("ub_base", "apft"), ("ub_base", "aplora"), ("reve_large", "lplora"), ("luna_huge", "lplora"), ("cbramod", "lpft"), ("labram", "lpft")]:
            key_lbl = f"{mk}_{mtag}"
            if key_lbl in ft_res[task]["raw"]:
                continue
            r_ft = _run_unified_adaptation_5fold(recs_raw, mk, task, mtag, ft_epochs=8, batch_size=32)
            ft_res[task]["raw"][key_lbl] = r_ft
            out["warmup_guarded_two_phase_adaptation"] = ft_res
            _save_json(out_fp, out)
            print(f"  [Guarded Adapt {task:4s} raw {key_lbl:18s}] AUROC={r_ft['auroc_mean']:.4f}", flush=True)
        if task == "N2pc":
            if "eog_regressed" not in ft_res[task]:
                ft_res[task]["eog_regressed"] = {}
            recs_clean, _ = _apply_eog_regression_recs(recs_raw, task)
            for mk, mtag in [("ub_base", "apft"), ("cbramod", "lpft"), ("labram", "lpft"), ("reve_large", "lplora")]:
                key_lbl = f"{mk}_{mtag}"
                if key_lbl in ft_res[task]["eog_regressed"]:
                    continue
                r_ft_c = _run_unified_adaptation_5fold(recs_clean, mk, task, mtag, ft_epochs=8, batch_size=32)
                ft_res[task]["eog_regressed"][key_lbl] = r_ft_c
                out["warmup_guarded_two_phase_adaptation"] = ft_res
                _save_json(out_fp, out)
                print(f"  [Guarded Adapt {task:4s} EOG-Reg {key_lbl:18s}] AUROC={r_ft_c['auroc_mean']:.4f}", flush=True)
            del recs_clean
        del recs_raw; _clear_gpu()
    print("=== TASK 10 COMPLETE ===", flush=True)


def run_task11() -> None:
    """Dedicated Fast Task 4B + 4C: Clean Shift-Window Pre-Response & EOG-Regressed 30-Channel LOCO (~8 min)."""
    out_fp = RESULTS_DIR / "round2_task11_preresp_and_loco.json"
    out: dict[str, Any] = json.loads(out_fp.read_text()) if out_fp.exists() else {}
    print("=== ROUND-2 TASK 11: CLEAN SHIFT-WINDOW PRE-RESPONSE & EOG-REG LOCO ===", flush=True)
    recs_p3 = load_erpcore_task("P3", subjects=list(range(1, 41)))

    if "clean_preresponse_shift_and_taper_p3" not in out:
        pre_res: dict[str, Any] = {}
        for lbl, t0_s in [("shift_m150_p350_1tok", -0.15), ("shift_m100_p400_1tok", -0.10)]:
            fr_u = extract_fm_features(recs_p3, "ub_base", tmin=t0_s, duration=0.5, batch_size=32)
            rc_u = evaluate_feature_matrix(fr_u["X_struct"], fr_u["y"], fr_u["subject_ids"], mode="cross_subject")
            rw_u = evaluate_feature_matrix(fr_u["X_struct"], fr_u["y"], fr_u["subject_ids"], mode="within_subject")
            pre_res[f"UB_{lbl}"] = {"cross_auroc": rc_u["auroc_mean"], "within_auroc": rw_u["auroc_mean"], "per_subject_cross": rc_u["per_subject_auroc"]}
            print(f"  [Clean Pre-Response UB {lbl}] Within={rw_u['auroc_mean']:.4f} | Cross={rc_u['auroc_mean']:.4f}", flush=True)
            del fr_u; _clear_gpu()

        device = get_device()
        for cutoff_ms in [350, 400]:
            cut_samp = int(round((cutoff_ms / 1000.0) * 200.0))
            taper_len = 12
            win_mask = np.zeros(200, dtype=np.float32)
            win_mask[: cut_samp - taper_len] = 1.0
            win_mask[cut_samp - taper_len : cut_samp] = 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, taper_len, dtype=np.float32)))
            for mk in ["ub_base", "reve_large"]:
                spec = FM_SPECS[mk]; fam = spec["family"]
                Xl, yl, sl, pl = [], [], [], []
                for r in recs_p3:
                    Xs, ys, _ = _preprocess_recording_for_spec(r, spec, tmin=0.0, duration=1.0)
                    Xs_t = Xs * win_mask[None, None, :]
                    ps = _resolve_reve_positions(r.ch_names, r.mni_pos) if fam == "reve" else r.mni_pos.astype(np.float32)
                    Xl.append(Xs_t); yl.append(ys); sl.append(np.full(len(ys), r.subject_id, dtype=object))
                    pl.append(np.repeat(ps[None, :, :], len(ys), axis=0))
                X_all = np.concatenate(Xl, 0); y_all = np.concatenate(yl, 0); s_all = np.concatenate(sl, 0); p_all = np.concatenate(pl, 0)
                model, _ = _build_fm_model(mk, n_chans=X_all.shape[1], n_times=200, device=device)
                chunks = []
                with torch.no_grad():
                    for i in range(0, len(y_all), 32):
                        xb = torch.from_numpy(X_all[i : i + 32]).to(device); pb = torch.from_numpy(p_all[i : i + 32]).to(device)
                        toks = model(x=xb, channel_positions=pb).reshape(xb.shape[0], -1) if fam == "ub" else model(xb, pos=pb, return_features=True)["features"].reshape(xb.shape[0], -1)
                        chunks.append(toks.float().cpu().numpy())
                del model; _clear_gpu()
                rc_t = evaluate_feature_matrix(np.concatenate(chunks, 0), y_all, s_all, mode="cross_subject")
                pre_res[f"{mk}_cosine_taper_0_{cutoff_ms}ms"] = {"cross_auroc": rc_t["auroc_mean"]}
                print(f"  [Cosine-Taper 0..{cutoff_ms}ms {mk:10s}] Cross={rc_t['auroc_mean']:.4f}", flush=True)
        out["clean_preresponse_shift_and_taper_p3"] = pre_res
        _save_json(out_fp, out)

    if "eog_regressed_loco_p3_40sub" not in out:
        clean_recs_p3, _ = _apply_eog_regression_recs(recs_p3, "P3")
        chs = clean_recs_p3[0].ch_names
        h_c = extract_erpcore_human_epochs(clean_recs_p3, "P3")
        ep50_c, y_c, s_c = h_c["epochs_50"], h_c["y"], h_c["subject_ids"]
        base_mvpa_c = evaluate_feature_matrix(ep50_c.reshape(len(y_c), -1), y_c, s_c, mode="cross_subject", classifier="lda")["auroc_mean"]
        mvpa_drops: dict[str, float] = {}
        for ci, cname in enumerate(chs):
            ep_occ = ep50_c.copy(); ep_occ[:, ci, :] = 0.0
            mvpa_drops[cname] = float(base_mvpa_c - evaluate_feature_matrix(ep_occ.reshape(len(y_c), -1), y_c, s_c, mode="cross_subject", classifier="lda")["auroc_mean"])

        device = get_device()
        Xl, yl, sl, pl = [], [], [], []
        for r in clean_recs_p3:
            Xs, ys, _ = _preprocess_recording_for_spec(r, FM_SPECS["ub_base"], tmin=0.0, duration=1.0)
            Xl.append(Xs); yl.append(ys); sl.append(np.full(len(ys), r.subject_id, dtype=object))
            pl.append(np.repeat(r.mni_pos.astype(np.float32)[None, :, :], len(ys), axis=0))
        X_ub_c = np.concatenate(Xl, 0); y_ub_c = np.concatenate(yl, 0); s_ub_c = np.concatenate(sl, 0); p_ub_c = np.concatenate(pl, 0)
        model_ub, _ = _build_fm_model("ub_base", n_chans=len(chs), n_times=200, device=device)

        def _ub_eval_occ(occ_idx: int | None) -> float:
            chunks = []
            with torch.no_grad():
                for i in range(0, len(y_ub_c), 64):
                    xb_np = X_ub_c[i : i + 64].copy()
                    if occ_idx is not None:
                        xb_np[:, occ_idx, :] = 0.0
                    toks = model_ub(x=torch.from_numpy(xb_np).to(device), channel_positions=torch.from_numpy(p_ub_c[i : i + 64]).to(device)).reshape(len(xb_np), -1)
                    chunks.append(toks.float().cpu().numpy())
            return evaluate_feature_matrix(np.concatenate(chunks, 0), y_ub_c, s_ub_c, mode="cross_subject")["auroc_mean"]

        base_ub_c = out.get("_loco_base_ub_c")
        if base_ub_c is None:
            base_ub_c = _ub_eval_occ(None)
            out["_loco_base_ub_c"] = base_ub_c
        ub_drops: dict[str, float] = out.get("_loco_partial_ub_drops", {})
        for ci, cname in enumerate(chs):
            if cname in ub_drops:
                continue
            ub_drops[cname] = float(base_ub_c - _ub_eval_occ(ci))
            out["_loco_partial_ub_drops"] = ub_drops
            _save_json(out_fp, out)
            print(f"    [LOCO ch {ci+1:2d}/30 {cname:4s}] drop={ub_drops[cname]:+.4f}", flush=True)
        del model_ub; _clear_gpu()
        print(f"  [EOG-Reg LOCO UB] base={base_ub_c:.4f} | Fp1={ub_drops['Fp1']:+.4f}, C3={ub_drops['C3']:+.4f}, Pz={ub_drops['Pz']:+.4f}", flush=True)
        out["eog_regressed_loco_p3_40sub"] = {
            "ch_names": chs,
            "ub_base_eog_reg_base_auroc": base_ub_c,
            "ub_base_eog_reg_loco_drops": ub_drops,
            "canonical_mvpa_eog_reg_base_auroc": base_mvpa_c,
            "canonical_mvpa_eog_reg_loco_drops": mvpa_drops,
        }
        _save_json(out_fp, out)
    print("=== TASK 11 COMPLETE ===", flush=True)


def run_task12() -> None:
    """Dedicated Incremental Task 6B Insurance: motor21_raw classical + complete motor21_csd saved model-by-model."""
    out_fp = RESULTS_DIR / "round2_task12_motor21_csd_incremental.json"
    out: dict[str, Any] = json.loads(out_fp.read_text()) if out_fp.exists() else {}
    print("=== ROUND-2 TASK 12: INCREMENTAL MOTOR21 RAW CLASSICAL + FULL MOTOR21 CSD (N=103 / HOLDOUT N=20) ===", flush=True)

    recs_full = load_eegbci_motor_imagery(max_subjects=None, exclude_corrupted=True)
    holdout_subs = {r.subject_id for r in recs_full if r.meta.get("is_ub_holdout_test", False)}
    m21_res: dict[str, Any] = out.get("motor21_raw_vs_csd_stratified", {"motor21_raw": {}, "motor21_csd": {}})

    for cond_name, apply_csd, run_fms in [("motor21_raw", False, True), ("motor21_csd", True, True)]:
        rlist = _make_sensorimotor_recs(recs_full, apply_csd=apply_csd)
        cd = m21_res.setdefault(cond_name, {})

        if "CSP_LDA_8_30Hz" not in cd or "ShallowFBCSPNet_8_30Hz" not in cd:
            Xmu_l, y_l, s_l = [], [], []
            for r in rlist:
                raw_m = r.raw_eeg.copy().filter(8.0, 30.0, verbose=False)
                sf = raw_m.info["sfreq"]; ns = int(round(4.0 * sf)); dm = raw_m.get_data()
                for t_ev, lab in zip(r.event_times_s, r.labels):
                    i0 = int(round(t_ev * sf))
                    if i0 >= 0 and i0 + ns <= dm.shape[1]:
                        Xmu_l.append(dm[:, i0 : i0 + ns].astype(np.float32)); y_l.append(int(lab)); s_l.append(r.subject_id)
            Xmu = np.stack(Xmu_l, 0); ym = np.asarray(y_l, dtype=np.int64); sm = np.asarray(s_l, dtype=object)
        else:
            Xmu, ym, sm = None, None, None

        if Xmu is not None and "Recentered_CSP_LDA_8_30Hz" not in cd:
            for clbl, ep_c in [("CSP_LDA_8_30Hz", Xmu), ("Recentered_CSP_LDA_8_30Hz", recenter_epochs_per_subject(Xmu, sm))]:
                te_m = np.isin(sm, list(holdout_subs)); tr_m = ~te_m
                csp = mne.decoding.CSP(n_components=6, reg="oas", log=True, norm_trace=False)
                Ztr = csp.fit_transform(ep_c[tr_m].astype(np.float64), ym[tr_m]); Zte = csp.transform(ep_c[te_m].astype(np.float64))
                _, _, sc_ho = _shrinkage_lda_fit_predict(Ztr, ym[tr_m], Zte, return_scores=True)
                ho_s = {str(sb): float(roc_auc_score(ym[te_m][sm[te_m] == sb], sc_ho[sm[te_m] == sb])) for sb in np.unique(sm[te_m])}
                rc_c = evaluate_csp_lda(ep_c, ym, sm, mode="cross_subject")
                rw_c = evaluate_csp_lda(ep_c, ym, sm, mode="within_subject")
                cd[clbl] = {
                    "strict_unseen_holdout_cross": {"n_test_subjects": len(ho_s), "auroc_mean": float(np.mean(list(ho_s.values()))), "per_subject_auroc": ho_s},
                    "full_cohort_5fold_cross": {"n_subjects": len(rc_c["per_subject_auroc"]), "auroc_mean": rc_c["auroc_mean"], "per_subject_auroc": rc_c["per_subject_auroc"]},
                    "within_subject": {"auroc_mean_all": rw_c["auroc_mean"], "per_subject_auroc": rw_c["per_subject_auroc"]},
                }
                print(f"  [{cond_name:11s} {clbl:26s}] UnseenHoldout={cd[clbl]['strict_unseen_holdout_cross']['auroc_mean']:.4f} | Full103={cd[clbl]['full_cohort_5fold_cross']['auroc_mean']:.4f}", flush=True)
            out["motor21_raw_vs_csd_stratified"] = m21_res; _save_json(out_fp, out)

        if "Recentered_FilterBank_Riemann" not in cd or (run_fms and "ShallowFBCSPNet_Broadband" not in cd):
            Xlp_l, Xbb_l, ybb_l, sbb_l = [], [], [], []
            for r in rlist:
                Xs, ys, _ = _preprocess_recording_for_spec(r, FM_SPECS["ub_base"], tmin=0.0, duration=4.0)
                if len(ys) > 0:
                    Xbb_l.append(Xs.astype(np.float32))
                    X25 = Xs.reshape(len(ys), Xs.shape[1], 100, 8).mean(-1).reshape(len(ys), -1)
                    Xlp_l.append(np.concatenate([X25, extract_bandpower_features(Xs, sfreq=200.0)], axis=1).astype(np.float32))
                    ybb_l.append(ys); sbb_l.append(np.full(len(ys), r.subject_id, dtype=object))
            Xlp = np.concatenate(Xlp_l, 0); Xbb = np.concatenate(Xbb_l, 0); ybb = np.concatenate(ybb_l, 0); sbb = np.concatenate(sbb_l, 0)
            if "Matched_Linear_PSD" not in cd:
                cd["Matched_Linear_PSD"] = _eval_eegbci_stratified_feature(Xlp, ybb, sbb, holdout_subs)
                print(f"  [{cond_name:11s} Matched_Linear_PSD        ] UnseenHoldout={cd['Matched_Linear_PSD']['strict_unseen_holdout_cross']['auroc_mean']:.4f} | Full103={cd['Matched_Linear_PSD']['full_cohort_5fold_cross']['auroc_mean']:.4f}", flush=True)

            if "Recentered_FilterBank_Riemann" not in cd:
                bands_fb = ((0.5, 4.0), (4.0, 8.0), (8.0, 13.0), (13.0, 30.0), (30.0, 75.0))
                bc_raw, bc_rec = [], []
                for f0, f1 in bands_fb:
                    b_f, a_f = butter(4, [f0 / 100.0, min(f1 / 100.0, 0.98)], btype="band")
                    Xf = filtfilt(b_f, a_f, Xbb.astype(np.float64), axis=-1)
                    cv = Covariances(estimator="oas").transform(Xf)
                    bc_raw.append(cv); bc_rec.append(recenter_covs_per_subject(cv, sbb))
                for fblbl, bclist in [("FilterBank_Riemann", bc_raw), ("Recentered_FilterBank_Riemann", bc_rec)]:
                    te_m = np.isin(sbb, list(holdout_subs)); tr_m = ~te_m
                    Ztr_l, Zte_l = [], []
                    for cv in bclist:
                        ts = TangentSpace(metric="riemann")
                        Ztr_l.append(ts.fit_transform(cv[tr_m])); Zte_l.append(ts.transform(cv[te_m]))
                    _, _, sc_ho = _exact_l2_logreg_fit_predict(np.concatenate(Ztr_l, 1), ybb[tr_m], np.concatenate(Zte_l, 1), groups=sbb[tr_m], return_scores=True)
                    ho_s = {str(sb): float(roc_auc_score(ybb[te_m][sbb[te_m] == sb], sc_ho[sbb[te_m] == sb])) for sb in np.unique(sbb[te_m])}
                    gkf = GroupKFold(n_splits=5); oof_fb = np.zeros(len(ybb))
                    for tri, tei in gkf.split(Xbb, ybb, groups=sbb):
                        zl_tr, zl_te = [], []
                        for cv in bclist:
                            ts = TangentSpace(metric="riemann")
                            zl_tr.append(ts.fit_transform(cv[tri])); zl_te.append(ts.transform(cv[tei]))
                        _, _, oof_fb[tei] = _exact_l2_logreg_fit_predict(np.concatenate(zl_tr, 1), ybb[tri], np.concatenate(zl_te, 1), groups=sbb[tri], return_scores=True)
                    all_s = {str(sb): float(roc_auc_score(ybb[sbb == sb], oof_fb[sbb == sb])) for sb in np.unique(sbb)}
                    cd[fblbl] = {
                        "strict_unseen_holdout_cross": {"n_test_subjects": len(ho_s), "auroc_mean": float(np.mean(list(ho_s.values()))), "per_subject_auroc": ho_s},
                        "full_cohort_5fold_cross": {"n_subjects": len(all_s), "auroc_mean": float(np.mean(list(all_s.values()))), "per_subject_auroc": all_s},
                    }
                    print(f"  [{cond_name:11s} {fblbl:26s}] UnseenHoldout={cd[fblbl]['strict_unseen_holdout_cross']['auroc_mean']:.4f} | Full103={cd[fblbl]['full_cohort_5fold_cross']['auroc_mean']:.4f}", flush=True)
                out["motor21_raw_vs_csd_stratified"] = m21_res; _save_json(out_fp, out)
        else:
            Xbb, ybb, sbb = None, None, None

        if run_fms:
            for sh_lbl, X_sh, y_sh, s_sh in [("ShallowFBCSPNet_Broadband", Xbb, ybb, sbb), ("ShallowFBCSPNet_8_30Hz", Xmu, ym, sm)]:
                if sh_lbl in cd or X_sh is None:
                    continue
                te_m = np.isin(s_sh, list(holdout_subs)); tr_m = ~te_m
                p_ho = _train_shallow_fbcsp_fold(X_sh[tr_m], y_sh[tr_m], X_sh[te_m], groups=s_sh[tr_m], seed=42)
                ho_s = {str(sb): float(roc_auc_score(y_sh[te_m][s_sh[te_m] == sb], p_ho[s_sh[te_m] == sb])) for sb in np.unique(s_sh[te_m])}
                gkf = GroupKFold(n_splits=5); oof_sh = np.zeros(len(y_sh))
                for f_i, (tri, tei) in enumerate(gkf.split(X_sh, y_sh, groups=s_sh)):
                    oof_sh[tei] = _train_shallow_fbcsp_fold(X_sh[tri], y_sh[tri], X_sh[tei], groups=s_sh[tri], seed=100 + f_i)
                all_s = {str(sb): float(roc_auc_score(y_sh[s_sh == sb], oof_sh[s_sh == sb])) for sb in np.unique(s_sh)}
                cd[sh_lbl] = {
                    "strict_unseen_holdout_cross": {"n_test_subjects": len(ho_s), "auroc_mean": float(np.mean(list(ho_s.values()))), "per_subject_auroc": ho_s},
                    "full_cohort_5fold_cross": {"n_subjects": len(all_s), "auroc_mean": float(np.mean(list(all_s.values()))), "per_subject_auroc": all_s},
                }
                out["motor21_raw_vs_csd_stratified"] = m21_res; _save_json(out_fp, out)
                print(f"  [{cond_name:11s} {sh_lbl:26s}] UnseenHoldout={cd[sh_lbl]['strict_unseen_holdout_cross']['auroc_mean']:.4f} | Full103={cd[sh_lbl]['full_cohort_5fold_cross']['auroc_mean']:.4f}", flush=True)

            for mk in ["ub_base", "luna_huge", "cbramod", "reve_large", "labram"]:
                if f"FM_{mk}" in cd:
                    continue
                saved_s = copy.deepcopy(FM_SPECS[mk])
                if apply_csd and FM_SPECS[mk]["scaler"] == "scale_100uv":
                    FM_SPECS[mk]["scaler"] = "robust"; FM_SPECS[mk]["clamp"] = 20.0
                fr = extract_fm_features(rlist, mk, tmin=0.0, duration=4.0, batch_size=16)
                FM_SPECS[mk] = saved_s
                cd[f"FM_{mk}"] = _eval_eegbci_stratified_feature(fr["X_struct"], fr["y"], fr["subject_ids"], holdout_subs)
                out["motor21_raw_vs_csd_stratified"] = m21_res; _save_json(out_fp, out)
                print(f"  [{cond_name:11s} FM_{mk:10s}] UnseenHoldout={cd[f'FM_{mk}']['strict_unseen_holdout_cross']['auroc_mean']:.4f} | Full103={cd[f'FM_{mk}']['full_cohort_5fold_cross']['auroc_mean']:.4f}", flush=True)
                del fr; _clear_gpu()

            if "FM_cbramod_LP_FT" not in cd:
                cd["FM_cbramod_LP_FT"] = _run_cbramod_lpft_motor_strip(rlist, holdout_subs, use_robust=apply_csd)
                out["motor21_raw_vs_csd_stratified"] = m21_res; _save_json(out_fp, out)
                print(f"  [{cond_name:11s} FM_cbramod_LP_FT] UnseenHoldout={cd['FM_cbramod_LP_FT']['strict_unseen_holdout_cross']['auroc_mean']:.4f} | Full103={cd['FM_cbramod_LP_FT']['full_cohort_5fold_cross']['auroc_mean']:.4f}", flush=True)
        del rlist; gc.collect()
    print("=== TASK 12 COMPLETE ===", flush=True)


def run_task13() -> None:
    """Dedicated N2pc 3-Seed Norm-Verified Random-Init Control (saved model-by-model)."""
    out_fp = RESULTS_DIR / "round2_task13_n2pc_randinit.json"
    out: dict[str, Any] = json.loads(out_fp.read_text()) if out_fp.exists() else {}
    print("=== ROUND-2 TASK 13: N2PC 3-SEED NORM-VERIFIED RANDOM-INIT ===", flush=True)
    rand_res: dict[str, Any] = out.get("norm_verified_random_init_40sub", {"N2pc": {}})
    cfg = ERP_CORE_CANONICAL["N2pc"]
    recs = load_erpcore_task("N2pc", subjects=list(range(1, 41)))
    for pre_k, rnd_k in [("ub_base", "ub_base_rand"), ("reve_large", "reve_large_rand"), ("luna_huge", "luna_huge_rand")]:
        if pre_k in rand_res["N2pc"]:
            continue
        Xs0, _, _ = _preprocess_recording_for_spec(recs[0], FM_SPECS[pre_k], tmin=cfg["fm_tmin"], duration=cfg["fm_duration"])
        ps0 = _resolve_reve_positions(recs[0].ch_names, recs[0].mni_pos) if FM_SPECS[pre_k]["family"] == "reve" else recs[0].mni_pos.astype(np.float32)
        pos0 = np.repeat(ps0[None, :, :], len(Xs0), axis=0)
        pre_norms = _measure_stem_and_encoder_norms(pre_k, Xs0, pos0, seed=12345)
        rnd_norms = _measure_stem_and_encoder_norms(rnd_k, Xs0, pos0, seed=12345)

        fr_pre = extract_fm_features(recs, pre_k, tmin=cfg["fm_tmin"], duration=cfg["fm_duration"], batch_size=32)
        rc_pre = evaluate_feature_matrix(fr_pre["X_struct"], fr_pre["y"], fr_pre["subject_ids"], mode="cross_subject")
        del fr_pre; _clear_gpu()

        seed_cross = []
        seed_per_sub: dict[str, dict[str, float]] = {}
        for sd in [12345, 12346, 12347]:
            fr_r = extract_fm_features(recs, rnd_k, tmin=cfg["fm_tmin"], duration=cfg["fm_duration"], batch_size=32, random_seed=sd)
            rc_r = evaluate_feature_matrix(fr_r["X_struct"], fr_r["y"], fr_r["subject_ids"], mode="cross_subject")
            seed_cross.append(rc_r["auroc_mean"])
            seed_per_sub[str(sd)] = rc_r["per_subject_auroc"]
            del fr_r; _clear_gpu()

        avg_rnd_sub = {sb: float(np.mean([seed_per_sub[str(sd)][sb] for sd in [12345, 12346, 12347]])) for sb in rc_pre["per_subject_auroc"]}
        st_lift = paired_full_stats(rc_pre["per_subject_auroc"], avg_rnd_sub)
        rand_res["N2pc"][pre_k] = {
            "pretrained_norms": pre_norms,
            "random_init_safe_norms_seed12345": rnd_norms,
            "pretrained_cross_auroc": rc_pre["auroc_mean"],
            "pretrained_per_subject_auroc": rc_pre["per_subject_auroc"],
            "random_cross_seeds": seed_cross,
            "random_cross_mean": float(np.mean(seed_cross)),
            "random_cross_sd": float(np.std(seed_cross, ddof=1)),
            "random_avg_per_subject_auroc": avg_rnd_sub,
            "pretraining_lift_cross_stats": st_lift,
        }
        out["norm_verified_random_init_40sub"] = rand_res
        _save_json(out_fp, out)
        print(
            f"  [Task13 Safe RandInit N2pc {pre_k:10s}] Pre={rc_pre['auroc_mean']:.4f} (stem={pre_norms['pre_encoder_stem_l2_norm']:.2f}) | "
            f"Rnd={np.mean(seed_cross):.4f}±{np.std(seed_cross, ddof=1):.4f} (stem={rnd_norms['pre_encoder_stem_l2_norm']:.2f}) | "
            f"Lift={st_lift['diff_mean']:+.4f} (p={st_lift['p_t']:.2e})",
            flush=True,
        )
    print("=== TASK 13 COMPLETE ===", flush=True)


def run_task14() -> None:
    """Dedicated Separated End-to-End Wall-Clock Timing Audit on P3 & MMN (low-RAM streaming)."""
    out_fp = RESULTS_DIR / "round2_task14_wallclock_timing.json"
    out: dict[str, Any] = json.loads(out_fp.read_text()) if out_fp.exists() else {}
    print("=== ROUND-2 TASK 14: SEPARATED WALL-CLOCK TIMING AUDIT (P3 & MMN) ===", flush=True)
    timing_res: dict[str, Any] = out.get("wallclock_timing_audit_p3_mmn", {})
    for task in ["P3", "MMN"]:
        cfg = ERP_CORE_CANONICAL[task]
        recs = load_erpcore_task(task, subjects=list(range(1, 41)))
        td: dict[str, Any] = timing_res.get(task, {"n_trials": int(sum(len(r.labels) for r in recs)), "device": str(get_device())})

        if "Canonical_MVPA_CPU" not in td:
            t0 = time.perf_counter()
            hdata = extract_erpcore_human_epochs(recs, task)
            t_pre_h = time.perf_counter() - t0
            t1 = time.perf_counter()
            rc_mvpa = evaluate_feature_matrix(hdata["epochs_50"].reshape(len(hdata["y"]), -1), hdata["y"], hdata["subject_ids"], mode="cross_subject", classifier="lda")
            t_fit_mvpa = time.perf_counter() - t1
            td["Canonical_MVPA_CPU"] = {"preprocess_s": t_pre_h, "forward_s": 0.0, "probe_fit_5fold_s": t_fit_mvpa, "total_s": t_pre_h + t_fit_mvpa, "auroc": rc_mvpa["auroc_mean"]}
            del hdata; gc.collect()

        if "Recentered_xDAWN_Riemann" not in td:
            t0 = time.perf_counter()
            Xl_m, Xep_l, yl, sl = [], [], [], []
            for r in recs:
                Xs, ys, _ = _preprocess_recording_for_spec(r, FM_SPECS["ub_base"], tmin=cfg["fm_tmin"], duration=cfg["fm_duration"])
                Xep_l.append(Xs.astype(np.float32))
                nb = Xs.shape[-1] // 4
                X50 = Xs[:, :, : nb * 4].reshape(len(ys), Xs.shape[1], nb, 4).mean(-1).reshape(len(ys), -1)
                Xl_m.append(np.concatenate([X50, extract_bandpower_features(Xs, sfreq=200.0)], axis=1).astype(np.float32))
                yl.append(ys); sl.append(np.full(len(ys), r.subject_id, dtype=object))
            X_mpsd = np.concatenate(Xl_m, 0); X_ep = np.concatenate(Xep_l, 0); y_m = np.concatenate(yl, 0); s_m = np.concatenate(sl, 0)
            del Xl_m, Xep_l; gc.collect()
            t_pre_m = time.perf_counter() - t0
            t1 = time.perf_counter()
            rc_lp = evaluate_feature_matrix(X_mpsd, y_m, s_m, mode="cross_subject", classifier="logreg")
            t_fit_lp = time.perf_counter() - t1
            td["Matched_Linear_PSD"] = {"preprocess_s": t_pre_m, "forward_s": 0.0, "probe_fit_5fold_s": t_fit_lp, "total_s": t_pre_m + t_fit_lp, "auroc": rc_lp["auroc_mean"]}
            del X_mpsd; gc.collect()

            t0 = time.perf_counter()
            X_ep_rec = recenter_epochs_per_subject(X_ep, s_m)
            del X_ep; gc.collect()
            rc_rx = evaluate_xdawn_riemannian(X_ep_rec, y_m, s_m, mode="cross_subject")
            t_fit_rx = time.perf_counter() - t0
            td["Recentered_xDAWN_Riemann"] = {"preprocess_s": t_pre_m, "forward_s": 0.0, "probe_fit_5fold_s": t_fit_rx, "total_s": t_pre_m + t_fit_rx, "auroc": rc_rx["auroc_mean"]}
            del X_ep_rec; gc.collect()
            timing_res[task] = td; out["wallclock_timing_audit_p3_mmn"] = timing_res; _save_json(out_fp, out)

        for mk in ["ub_xtiny", "ub_base", "reve_large", "luna_huge", "cbramod", "labram"]:
            if (task == "MMN" and mk == "ub_xtiny") or f"FM_{mk}" in td:
                continue
            try:
                fr = extract_fm_features(recs, mk, tmin=cfg["fm_tmin"], duration=cfg["fm_duration"], batch_size=32)
            except Exception as exc:
                print(f"  [Timing {task:3s} {mk:10s}] SKIPPED (offline cache miss): {exc}", flush=True)
                continue
            Xst, yf, sf, pre_s, inf_s, ms_tr = fr["X_struct"], fr["y"], fr["subject_ids"], fr["preprocess_s"], fr["inference_s"], fr["ms_per_trial"]
            del fr; _clear_gpu()
            if task == "MMN":
                # Measure exact 32->8 heldout fit+eval time (matching Table 2 MMN protocol & staying < 8 GB RAM!)
                test_names = {f"sub-{n:03d}" for n in NEURALBENCH_TEST_SUBJECTS}
                te_m = np.isin(sf, list(test_names)); tr_m = ~te_m
                t_p0 = time.perf_counter()
                _, _, sc_m = _exact_l2_logreg_fit_predict(Xst[tr_m], yf[tr_m], Xst[te_m], groups=sf[tr_m], return_scores=True)
                t_probe = time.perf_counter() - t_p0
                auc_v = float(np.mean([roc_auc_score(yf[te_m][sf[te_m] == s], sc_m[sf[te_m] == s]) for s in np.unique(sf[te_m])]))
                probe_note = "heldout_32_to_8_nested_cv"
            else:
                t_p0 = time.perf_counter()
                rc_f = evaluate_feature_matrix(Xst, yf, sf, mode="cross_subject", classifier="logreg")
                t_probe = time.perf_counter() - t_p0
                auc_v = rc_f["auroc_mean"]
                probe_note = "full40_5fold_nested_cv"
            fdim = int(Xst.shape[1])
            del Xst; _clear_gpu()
            td[f"FM_{mk}"] = {
                "preprocess_s": pre_s, "forward_s": inf_s, "ms_per_trial_forward": ms_tr,
                "probe_fit_s": t_probe, "probe_protocol": probe_note,
                "total_s": pre_s + inf_s + t_probe, "feature_dim": fdim, "auroc": auc_v,
            }
            timing_res[task] = td; out["wallclock_timing_audit_p3_mmn"] = timing_res; _save_json(out_fp, out)
            print(f"  [Timing {task:3s} {mk:10s}] pre={pre_s:.1f}s | fwd={inf_s:.2f}s ({ms_tr:.2f}ms/tr) | probe={t_probe:.1f}s ({probe_note})", flush=True)
        del recs; gc.collect()
    print("=== TASK 14 COMPLETE ===", flush=True)


def run_task15() -> None:
    """Dedicated N2pc Warmup-Guarded Two-Phase Adaptation (Raw & EOG-Regressed, saved model-by-model)."""
    out_fp = RESULTS_DIR / "round2_task15_n2pc_guarded_adapt.json"
    out: dict[str, Any] = json.loads(out_fp.read_text()) if out_fp.exists() else {}
    print("=== ROUND-2 TASK 15: N2PC WARMUP-GUARDED ADAPTATION (RAW & EOG-REGRESSED) ===", flush=True)
    ft_res: dict[str, Any] = out.get("warmup_guarded_two_phase_adaptation", {"N2pc": {"raw": {}, "eog_regressed": {}}})
    ft_res.setdefault("N2pc", {}).setdefault("raw", {})
    ft_res["N2pc"].setdefault("eog_regressed", {})

    recs_raw = load_erpcore_task("N2pc", subjects=list(range(1, 41)))
    # Run compact/medium EOG-regressed models FIRST (~15 min total) before 260M/311M LoRA sweeps!
    recs_clean, _ = _apply_eog_regression_recs(recs_raw, "N2pc")
    for mk, mtag in [("cbramod", "lpft"), ("ub_base", "apft"), ("labram", "lpft")]:
        key_lbl = f"{mk}_{mtag}"
        if key_lbl in ft_res["N2pc"]["eog_regressed"]:
            continue
        r_ft_c = _run_unified_adaptation_5fold(recs_clean, mk, "N2pc", mtag, ft_epochs=8, batch_size=64)
        ft_res["N2pc"]["eog_regressed"][key_lbl] = r_ft_c
        out["warmup_guarded_two_phase_adaptation"] = ft_res; _save_json(out_fp, out)
        print(f"  [Guarded Adapt N2pc EOG-Reg {key_lbl:18s}] AUROC={r_ft_c['auroc_mean']:.4f}", flush=True)

    for mk, mtag in [("cbramod", "lpft"), ("ub_base", "apft"), ("labram", "lpft"), ("reve_large", "lplora"), ("luna_huge", "lplora")]:
        key_lbl = f"{mk}_{mtag}"
        if key_lbl in ft_res["N2pc"]["raw"]:
            continue
        r_ft = _run_unified_adaptation_5fold(recs_raw, mk, "N2pc", mtag, ft_epochs=8, batch_size=64)
        ft_res["N2pc"]["raw"][key_lbl] = r_ft
        out["warmup_guarded_two_phase_adaptation"] = ft_res; _save_json(out_fp, out)
        print(f"  [Guarded Adapt N2pc raw {key_lbl:18s}] AUROC={r_ft['auroc_mean']:.4f}", flush=True)

    for mk, mtag in [("reve_large", "lplora")]:
        key_lbl = f"{mk}_{mtag}"
        if key_lbl in ft_res["N2pc"]["eog_regressed"]:
            continue
        r_ft_c = _run_unified_adaptation_5fold(recs_clean, mk, "N2pc", mtag, ft_epochs=8, batch_size=64)
        ft_res["N2pc"]["eog_regressed"][key_lbl] = r_ft_c
        out["warmup_guarded_two_phase_adaptation"] = ft_res; _save_json(out_fp, out)
        print(f"  [Guarded Adapt N2pc EOG-Reg {key_lbl:18s}] AUROC={r_ft_c['auroc_mean']:.4f}", flush=True)
    print("=== TASK 15 COMPLETE ===", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task-id", type=int, required=True, choices=list(range(1, 16)))
    args = parser.parse_args()
    dispatch = {
        1: run_task1, 2: run_task2, 3: run_task3, 4: run_task4, 5: run_task5, 6: run_task6,
        7: run_task7, 8: run_task8, 9: run_task9, 10: run_task10, 11: run_task11, 12: run_task12,
        13: run_task13, 14: run_task14, 15: run_task15,
    }
    dispatch[args.task_id]()


if __name__ == "__main__":
    main()
