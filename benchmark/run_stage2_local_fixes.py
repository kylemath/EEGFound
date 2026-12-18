"""Stage 2 Local Fixes Runner (C01, C04, C05-EEGBCI, C09, C10, C11, C15, C16, C18).

Runs all local CPU/MPS updates cleanly and idempotently:
  1. C01 + C15: Fix CBraMod CSD scaling ("scale_100uv" -> RobustScaler) on N=30 motor21_csd
     and run 21-ch motor-strip 0.3-8 Hz vs 8-30 Hz band-decomposition control (raw vs CSD).
  2. C05 (Fig. 6A): Upgrade full-cap EEGBCI Motor Imagery broadband vs clean 8-30 Hz vs EOG-regressed
     audit to N=30 (exact same 30 subjects as Part B), saving per-subject AUROCs.
  3. C04 + C09 + C10 + C11 + C16 + C18 (P3 N=40):
     - Recompute Part C psychometrics with exact decision_function() (zero 1e-6 clipping),
       Fisher-z + BH-FDR for RT rho, Cleaned Textbook ERP (EOG-regressed + +-100 uV rejection),
       and Spearman disattenuated convergent/discriminant validity.
     - C11 Within-Subject Validity Trap controls: fixed C=0.1 and unit-L2-norm projection.
     - C10 P3 Motor-Response / RT Confound controls: pre-response (0..350 ms & 0..400 ms)
       and 1:1 RT-matched Target vs Standard trial subsets.
"""

from __future__ import annotations

import copy
import gc
import json
import math
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import mne
import numpy as np
import pandas as pd
import torch
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from benchmark.baselines import (
    _exact_l2_logreg_fit_predict,
    _shrinkage_lda_fit_predict,
    evaluate_csp_lda,
    evaluate_feature_matrix,
    extract_bandpower_features,
    extract_erpcore_human_epochs,
)
from benchmark.eeg_data import ERP_CORE_ROOT, SubjectRecording, load_eegbci_motor_imagery, load_erpcore_task
from benchmark.foundation_models import FM_SPECS, _preprocess_recording_for_spec, extract_fm_features
from benchmark.run_non_erp import _extract_clean_epochs
from benchmark.run_psychophysiology_expansion import (
    OUT_PATH as PSYCH_PATH,
    _compute_psychometrics,
    _extract_p3_trial_behavior_and_confounds,
    _get_or_cache_p3_40sub_features,
    _oof_decision_scores,
    _partial_corr,
    _make_sensorimotor_recs,
    bh_fdr,
    paired_full_stats,
)
from benchmark.run_vulcan_erpcore_task import _apply_eog_regression_recs

RESULTS_DIR = Path("/Users/fulkanjou/EEGFound/results")
STAGE2_PATH = RESULTS_DIR / "stage2_local_controls.json"


def _clear_mps() -> None:
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def _load_stage2() -> dict[str, Any]:
    return json.loads(STAGE2_PATH.read_text()) if STAGE2_PATH.exists() else {}


def _save_stage2(d: dict[str, Any]) -> None:
    STAGE2_PATH.write_text(json.dumps(d, indent=2))


def run_c01_and_c15_eegbci_csd(s2: dict[str, Any]) -> None:
    """Fix CBraMod CSD scaling (C01) and run 0.3-8 vs 8-30 Hz CSD band decomposition (C15) on N=30."""
    psych = json.loads(PSYCH_PATH.read_text()) if PSYCH_PATH.exists() else {}
    recs = load_eegbci_motor_imagery(max_subjects=30)

    if "c01_cbramod_csd_fixed" not in s2:
        print("\n=== C01: Re-running CBraMod on motor21_csd (N=30) with fixed RobustScaler ===")
        recs_csd = _make_sensorimotor_recs(recs, apply_csd=True)
        saved_spec = copy.deepcopy(FM_SPECS["cbramod"])
        FM_SPECS["cbramod"]["scaler"] = "robust"
        FM_SPECS["cbramod"]["clamp"] = 20.0
        fres = extract_fm_features(recs_csd, model_key="cbramod", tmin=0.0, duration=4.0, batch_size=16)
        FM_SPECS["cbramod"] = saved_spec
        rc = evaluate_feature_matrix(fres["X_struct"], fres["y"], fres["subject_ids"], mode="cross_subject")
        rw = evaluate_feature_matrix(fres["X_struct"], fres["y"], fres["subject_ids"], mode="within_subject")
        fixed_entry = {
            "cross": rc["auroc_mean"],
            "cross_std": rc["auroc_std"],
            "within": rw["auroc_mean"],
            "within_std": rw["auroc_std"],
            "cross_per_sub": rc["per_subject_auroc"],
            "within_per_sub": rw["per_subject_auroc"],
        }
        s2["c01_cbramod_csd_fixed"] = fixed_entry
        if "partB_eegbci_motor_strip_controls" in psych and "motor21_csd" in psych["partB_eegbci_motor_strip_controls"]:
            psych["partB_eegbci_motor_strip_controls"]["motor21_csd"]["FM_cbramod"] = fixed_entry
            PSYCH_PATH.write_text(json.dumps(psych, indent=2))
        _save_stage2(s2)
        print(f"  [C01 FIXED CBraMod motor21_csd] Cross={rc['auroc_mean']:.4f} | Within={rw['auroc_mean']:.4f}")
        _clear_mps()

    if "c15_csd_band_decomposition" not in s2:
        print("\n=== C15: 21-ch Motor Strip Band Decomposition (0.3-8 Hz vs 8-30 Hz, Raw vs CSD, N=30) ===")
        recs_raw = _make_sensorimotor_recs(recs, apply_csd=False)
        recs_csd = _make_sensorimotor_recs(recs, apply_csd=True)
        decomp: dict[str, Any] = {}
        for cond_name, rlist in [("motor21_raw", recs_raw), ("motor21_csd", recs_csd)]:
            decomp[cond_name] = {}
            for band_name, lf, hf in [("low_0.3_8Hz", 0.3, 8.0), ("mu_beta_8_30Hz", 8.0, 30.0)]:
                ep, y, s, _ = _extract_clean_epochs(rlist, lf, hf, 160.0, tmin=0.0, duration=4.0, avg_ref=False)
                # Downsample to 20 Hz spatiotemporal + bandpower
                ep20 = ep.reshape(len(y), ep.shape[1], 80, 8).mean(-1).reshape(len(y), -1)
                bp = extract_bandpower_features(ep, sfreq=160.0, bands=((lf, hf),))
                X = np.concatenate([ep20, bp], axis=1).astype(np.float32)
                rc = evaluate_feature_matrix(X, y, s, mode="cross_subject")
                rw = evaluate_feature_matrix(X, y, s, mode="within_subject")
                decomp[cond_name][band_name] = {
                    "cross": rc["auroc_mean"],
                    "cross_std": rc["auroc_std"],
                    "within": rw["auroc_mean"],
                    "within_std": rw["auroc_std"],
                    "cross_per_sub": rc["per_subject_auroc"],
                    "within_per_sub": rw["per_subject_auroc"],
                }
                print(f"  [C15 {cond_name:11s} {band_name:14s}] Cross={rc['auroc_mean']:.4f} | Within={rw['auroc_mean']:.4f}")
        # Add paired raw vs CSD stats
        decomp["paired_raw_vs_csd"] = {}
        for band_name in ["low_0.3_8Hz", "mu_beta_8_30Hz"]:
            decomp["paired_raw_vs_csd"][f"{band_name}_cross"] = paired_full_stats(
                decomp["motor21_csd"][band_name]["cross_per_sub"],
                decomp["motor21_raw"][band_name]["cross_per_sub"],
            )
        s2["c15_csd_band_decomposition"] = decomp
        _save_stage2(s2)


def run_c05_eegbci_n30_audit(s2: dict[str, Any]) -> None:
    """Upgrade Fig. 6A EEGBCI full-cap broadband vs clean 8-30 Hz audit to N=30 (C05, C16, C24)."""
    if "c05_eegbci_n30_audit" in s2:
        print("Skipping c05_eegbci_n30_audit (already saved).")
        return

    print("\n=== C05: Full-Cap EEGBCI Motor Imagery Audit at N=30 (Broadband vs Clean 8-30 Hz) ===")
    recs = load_eegbci_motor_imagery(max_subjects=30)
    out: dict[str, Any] = {"n_subjects": len(recs), "broadband_vs_clean_8_30Hz": {}}

    # 1. Pure HEOG / slow potential baselines (0.3-4 Hz)
    ep_low, y, s, chs = _extract_clean_epochs(recs, 0.3, 4.0, 160.0, tmin=0.0, duration=4.0, avg_ref=True)
    i_f7, i_f8 = chs.index("F7"), chs.index("F8")
    i_af7, i_af8 = chs.index("AF7"), chs.index("AF8")
    heog_1feat = ((ep_low[:, i_f7, :] - ep_low[:, i_f8, :]) + (ep_low[:, i_af7, :] - ep_low[:, i_af8, :])).mean(-1, keepdims=True)
    ep_low10 = ep_low.reshape(len(y), len(chs), 40, 16).mean(-1)
    frontal_idx = [chs.index(c) for c in ["Fp1", "Fp2", "AF7", "AF8", "F7", "F8", "Fpz", "AF3", "AF4"] if c in chs]

    for nm, X in [
        ("HEOG_1Feat_0.3_4Hz", heog_1feat),
        ("Frontal_9ch_0.3_4Hz", ep_low10[:, frontal_idx, :].reshape(len(y), -1)),
        ("All_64ch_0.3_4Hz", ep_low10.reshape(len(y), -1)),
    ]:
        rc = evaluate_feature_matrix(X, y, s, mode="cross_subject")
        rw = evaluate_feature_matrix(X, y, s, mode="within_subject")
        out["broadband_vs_clean_8_30Hz"][nm] = {
            "cross": rc["auroc_mean"],
            "cross_std": rc["auroc_std"],
            "within": rw["auroc_mean"],
            "within_std": rw["auroc_std"],
            "cross_per_sub": rc["per_subject_auroc"],
            "within_per_sub": rw["per_subject_auroc"],
        }
        print(f"  [HEOG N=30] {nm:24s} | Cross={rc['auroc_mean']:.4f} | Within={rw['auroc_mean']:.4f}")

    # 2. Clean 8-30 Hz classical references (CSP+LDA & BandPower)
    ep_mu, y_mu, s_mu, _ = _extract_clean_epochs(recs, 8.0, 30.0, 160.0, tmin=0.0, duration=4.0, avg_ref=True)
    csp_c = evaluate_csp_lda(ep_mu, y_mu, s_mu, mode="cross_subject")
    csp_w = evaluate_csp_lda(ep_mu, y_mu, s_mu, mode="within_subject")
    bp_X = extract_bandpower_features(ep_mu, sfreq=160.0, bands=((8, 12), (12, 20), (20, 30)))
    bp_c = evaluate_feature_matrix(bp_X, y_mu, s_mu, mode="cross_subject")
    bp_w = evaluate_feature_matrix(bp_X, y_mu, s_mu, mode="within_subject")
    out["csp_lda_8_30Hz_cross"] = csp_c["auroc_mean"]
    out["csp_lda_8_30Hz_cross_std"] = csp_c["auroc_std"]
    out["csp_lda_8_30Hz_within"] = csp_w["auroc_mean"]
    out["csp_lda_8_30Hz_cross_per_sub"] = csp_c["per_subject_auroc"]
    out["bandpower_8_30Hz_cross"] = bp_c["auroc_mean"]
    out["bandpower_8_30Hz_within"] = bp_w["auroc_mean"]
    print(f"  [REF N=30] CSP+LDA Cross={csp_c['auroc_mean']:.4f} | BandPower Within={bp_w['auroc_mean']:.4f}")

    # 3. Clean 8-30 Hz bandpassed recordings
    recs_clean = []
    for rec in recs:
        r_copy = rec.raw_eeg.copy()
        r_copy.filter(8.0, 30.0, fir_design="firwin", verbose=False)
        recs_clean.append(replace(rec, raw_eeg=r_copy))

    # 4. All 5 FMs: Broadband vs Clean 8-30 Hz on exact same N=30 subjects
    for mkey in ["ub_base", "reve_large", "luna_huge", "cbramod", "labram"]:
        fres_bb = extract_fm_features(recs, model_key=mkey, tmin=0.0, duration=4.0, batch_size=16)
        rc_bb = evaluate_feature_matrix(fres_bb["X_struct"], fres_bb["y"], fres_bb["subject_ids"], mode="cross_subject")
        rw_bb = evaluate_feature_matrix(fres_bb["X_struct"], fres_bb["y"], fres_bb["subject_ids"], mode="within_subject")
        _clear_mps()

        orig_lf, orig_hf = FM_SPECS[mkey]["l_freq"], FM_SPECS[mkey]["h_freq"]
        FM_SPECS[mkey]["l_freq"] = 8.0
        FM_SPECS[mkey]["h_freq"] = 30.0
        fres_cl = extract_fm_features(recs_clean, model_key=mkey, tmin=0.0, duration=4.0, batch_size=16)
        FM_SPECS[mkey]["l_freq"], FM_SPECS[mkey]["h_freq"] = orig_lf, orig_hf
        rc_cl = evaluate_feature_matrix(fres_cl["X_struct"], fres_cl["y"], fres_cl["subject_ids"], mode="cross_subject")
        rw_cl = evaluate_feature_matrix(fres_cl["X_struct"], fres_cl["y"], fres_cl["subject_ids"], mode="within_subject")
        _clear_mps()

        st_drop = paired_full_stats(rc_cl["per_subject_auroc"], rc_bb["per_subject_auroc"])
        out["broadband_vs_clean_8_30Hz"][f"FM_{mkey}_struct"] = {
            "broadband_cross": rc_bb["auroc_mean"],
            "broadband_cross_std": rc_bb["auroc_std"],
            "broadband_cross_per_sub": rc_bb["per_subject_auroc"],
            "clean_8_30Hz_cross": rc_cl["auroc_mean"],
            "clean_8_30Hz_cross_std": rc_cl["auroc_std"],
            "clean_8_30Hz_cross_per_sub": rc_cl["per_subject_auroc"],
            "drop_cross": rc_cl["auroc_mean"] - rc_bb["auroc_mean"],
            "paired_drop_stats": st_drop,
            "broadband_within": rw_bb["auroc_mean"],
            "clean_8_30Hz_within": rw_cl["auroc_mean"],
        }
        print(
            f"  [FM N=30] {mkey:12s} | BB={rc_bb['auroc_mean']:.4f} -> 8-30Hz={rc_cl['auroc_mean']:.4f} "
            f"(Δ={rc_cl['auroc_mean']-rc_bb['auroc_mean']:+.4f}, p={st_drop['p_t']:.3g})"
        )

    # Save both to eegbci_heog_audit.json and stage2_local_controls.json
    (RESULTS_DIR / "eegbci_heog_audit.json").write_text(json.dumps(out, indent=2))
    s2["c05_eegbci_n30_audit"] = out
    _save_stage2(s2)


def _compute_cleaned_textbook_erp_p3(recs: list[SubjectRecording]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """C09: Cleaned Textbook ERP (EOG-regressed + +-100 uV peak-to-peak rejection on Pz 300-600 ms)."""
    clean_recs, _ = _apply_eog_regression_recs(recs, "P3")
    h_clean = extract_erpcore_human_epochs(clean_recs, "P3")
    ep200 = h_clean["epochs_200"]  # (N, 30, 200) in Volts, [-0.2, 0.8] s
    y = h_clean["y"]
    subs = h_clean["subject_ids"]
    ch_names = h_clean["ch_names"]
    pz_idx = ch_names.index("Pz") if "Pz" in ch_names else 0
    # Peak-to-peak amplitude on Pz and across scalp (< 100 uV on Pz & < 150 uV max across cap)
    pz_ptp_uv = (ep200[:, pz_idx, :].max(axis=-1) - ep200[:, pz_idx, :].min(axis=-1)) * 1e6
    cap_ptp_uv = (ep200.max(axis=-1) - ep200.min(axis=-1)).max(axis=-1) * 1e6
    keep_mask = (pz_ptp_uv <= 100.0) & (cap_ptp_uv <= 150.0)
    # Guarantee at least 15 target & 30 nontarget trials per subject (fallback to lowest 85% ptp if noisy subject)
    for sb in np.unique(subs):
        m = subs == sb
        if (keep_mask & m & (y == 1)).sum() < 15 or (keep_mask & m & (y == 0)).sum() < 30:
            thr = np.percentile(pz_ptp_uv[m], 85.0)
            keep_mask[m] = pz_ptp_uv[m] <= thr
    return h_clean["scalar"].ravel().astype(np.float64), keep_mask, y, subs


def _oof_within_controlled(
    X: np.ndarray,
    y: np.ndarray,
    subs: np.ndarray,
    clf: str = "logreg",
    fixed_c: float = 0.1,
    unit_norm: bool = False,
) -> tuple[np.ndarray, dict[str, float]]:
    """C11: Within-subject OOF scores with fixed C=0.1 and optional unit-L2-norm linear weight projection."""
    scores = np.zeros(len(y), dtype=np.float64)
    for sb in np.unique(subs):
        idx = np.where(subs == sb)[0]
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        for tr_l, te_l in skf.split(idx, y[idx]):
            tr_g, te_g = idx[tr_l], idx[te_l]
            scaler = StandardScaler()
            X_tr_s = np.nan_to_num(scaler.fit_transform(X[tr_g]), nan=0.0, posinf=0.0, neginf=0.0)
            X_te_s = np.nan_to_num(scaler.transform(X[te_g]), nan=0.0, posinf=0.0, neginf=0.0)
            n_tr, d = X_tr_s.shape
            if clf == "lda":
                from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
                m = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto", priors=[0.5, 0.5])
                m.fit(X_tr_s, y[tr_g])
                w = m.coef_.ravel()
                b = float(m.intercept_.ravel()[0])
                if unit_norm:
                    wn = float(np.linalg.norm(w)) + 1e-12
                    scores[te_g] = X_te_s @ (w / wn)
                else:
                    scores[te_g] = X_te_s @ w + b
            else:
                if d > n_tr:
                    U, S, Vt = np.linalg.svd(X_tr_s, full_matrices=False)
                    keep = S > 1e-8 * (S[0] if len(S) > 0 else 1.0)
                    Z_tr = U[:, keep] * S[keep]
                    Z_te = X_te_s @ Vt[keep].T
                    m = LogisticRegression(C=fixed_c, class_weight="balanced", max_iter=1000, random_state=42)
                    m.fit(Z_tr, y[tr_g])
                    w_z = m.coef_.ravel()
                    b = float(m.intercept_.ravel()[0])
                    if unit_norm:
                        # Orthonormal Vt[keep] preserves L2 norm identically: ||Vt.T @ w_z|| == ||w_z||
                        wn = float(np.linalg.norm(w_z)) + 1e-12
                        scores[te_g] = Z_te @ (w_z / wn)
                    else:
                        scores[te_g] = Z_te @ w_z + b
                else:
                    m = LogisticRegression(C=fixed_c, class_weight="balanced", max_iter=1000, random_state=42)
                    m.fit(X_tr_s, y[tr_g])
                    w = m.coef_.ravel()
                    b = float(m.intercept_.ravel()[0])
                    if unit_norm:
                        wn = float(np.linalg.norm(w)) + 1e-12
                        scores[te_g] = X_te_s @ (w / wn)
                    else:
                        scores[te_g] = X_te_s @ w + b
    per_sub = {str(sb): float(roc_auc_score(y[subs == sb], scores[subs == sb])) for sb in np.unique(subs)}
    return scores, per_sub


def run_c04_c09_c11_c16_c18_p3_psychometrics(s2: dict[str, Any]) -> None:
    """Recompute P3 N=40 psychometrics with exact decision_function, Cleaned Textbook ERP, C11 controls & disattenuation."""
    if "c04_c09_c11_p3_psychometrics" in s2:
        print("Skipping c04_c09_c11_p3_psychometrics (already saved).")
        return

    print("\n=== C04 + C09 + C11 + C16 + C18: P3 N=40 Psychometrics, Cleaned ERP & Validity Trap Controls ===")
    recs = load_erpcore_task("P3", subjects=list(range(1, 41)))
    feats = _get_or_cache_p3_40sub_features(recs)
    beh = _extract_p3_trial_behavior_and_confounds(recs)
    y = feats["y"]
    subs = feats["subject_ids"]
    canon_scalar = feats["X_human_1feat"].ravel()

    # C09: Cleaned Textbook ERP (EOG-regressed + +-100 uV rejection)
    cleaned_scalar, keep_mask, _, _ = _compute_cleaned_textbook_erp_p3(recs)
    pct_retained = float(100.0 * keep_mask.mean())
    print(f"  [C09] Cleaned Textbook ERP retained {pct_retained:.1f}% of trials ({int(keep_mask.sum())}/{len(keep_mask)})")

    # Compute subject-level cleaned Pz P300 amplitude (for validity comparisons against cleaned criterion!)
    unique_subs = sorted(np.unique(subs))
    sub_cleaned_pz = np.array([
        float(np.mean(cleaned_scalar[(subs == sb) & keep_mask & (y == 1)]) - np.mean(cleaned_scalar[(subs == sb) & keep_mask & (y == 0)]))
        for sb in unique_subs
    ])
    sub_veog = np.array([float(np.nanmean(beh["veog_ptp_uv"][subs == sb])) for sb in unique_subs])
    sub_alpha = np.array([float(np.nanmean(beh["tonic_alpha_log"][subs == sb])) for sb in unique_subs])
    sub_rms = np.array([float(np.nanmean(beh["prestim_rms_uv"][subs == sb])) for sb in unique_subs])
    covs = np.column_stack([sub_veog, sub_alpha, sub_rms])

    # Compute Cleaned Textbook ERP psychometrics on kept trials
    beh_clean = {k: v[keep_mask] for k, v in beh.items()}
    pm_cleaned_erp = _compute_psychometrics(
        cleaned_scalar[keep_mask], y[keep_mask], subs[keep_mask], cleaned_scalar[keep_mask], beh_clean
    )
    pm_cleaned_erp["auroc_mean"] = float(
        np.mean([roc_auc_score(y[(subs == sb) & keep_mask], cleaned_scalar[(subs == sb) & keep_mask]) for sb in unique_subs])
    )
    pm_cleaned_erp["auroc_std"] = float(
        np.std([roc_auc_score(y[(subs == sb) & keep_mask], cleaned_scalar[(subs == sb) & keep_mask]) for sb in unique_subs], ddof=1)
    )
    pm_cleaned_erp["pct_trials_retained"] = pct_retained
    print(
        f"  [C09 Cleaned_Textbook_ERP] AUROC={pm_cleaned_erp['auroc_mean']:.4f} | r_SB={pm_cleaned_erp['r_sb_mean']:.3f} | "
        f"dz={pm_cleaned_erp['group_dz']:.2f} | SNR/SME={pm_cleaned_erp['snr_over_sme']:.2f}"
    )

    # All main estimators using exact decision_function() (C04)
    estimators: dict[str, tuple[np.ndarray, dict[str, float]]] = {}
    per_sub_1f = {str(sb): float(roc_auc_score(y[subs == sb], canon_scalar[subs == sb])) for sb in unique_subs}
    estimators["Human_1Feat_Scalar"] = (canon_scalar, per_sub_1f)
    estimators["Within_Human_MVPA_LDA"] = _oof_decision_scores(feats["X_human_mvpa"], y, subs, mode="within_subject", clf="lda")
    estimators["Within_Matched_MVPA_PSD"] = _oof_decision_scores(feats["X_matched_psd"], y, subs, mode="within_subject", clf="logreg")
    estimators["Within_UB_Base"] = _oof_decision_scores(feats["X_ub_base_struct"], y, subs, mode="within_subject", clf="logreg")
    estimators["Within_REVE_Large"] = _oof_decision_scores(feats["X_reve_large_struct"], y, subs, mode="within_subject", clf="logreg")
    estimators["Cross_Human_MVPA_LDA"] = _oof_decision_scores(feats["X_human_mvpa"], y, subs, mode="cross_subject", clf="lda")
    estimators["Cross_Matched_MVPA_PSD"] = _oof_decision_scores(feats["X_matched_psd"], y, subs, mode="cross_subject", clf="logreg")
    estimators["Cross_UB_Base"] = _oof_decision_scores(feats["X_ub_base_struct"], y, subs, mode="cross_subject", clf="logreg")
    estimators["Cross_REVE_Large"] = _oof_decision_scores(feats["X_reve_large_struct"], y, subs, mode="cross_subject", clf="logreg")
    estimators["Cross_LUNA_Huge"] = _oof_decision_scores(feats["X_luna_huge_struct"], y, subs, mode="cross_subject", clf="logreg")

    # C11: Fixed-C and Unit-Norm Within-Subject Validity Trap Controls
    c11_controls: dict[str, tuple[np.ndarray, dict[str, float]]] = {
        "Within_FixedC_Human_MVPA_LDA": _oof_within_controlled(feats["X_human_mvpa"], y, subs, clf="lda", unit_norm=False),
        "Within_UnitNorm_Human_MVPA_LDA": _oof_within_controlled(feats["X_human_mvpa"], y, subs, clf="lda", unit_norm=True),
        "Within_FixedC_Matched_MVPA_PSD": _oof_within_controlled(feats["X_matched_psd"], y, subs, clf="logreg", fixed_c=0.1, unit_norm=False),
        "Within_UnitNorm_Matched_MVPA_PSD": _oof_within_controlled(feats["X_matched_psd"], y, subs, clf="logreg", fixed_c=0.1, unit_norm=True),
        "Within_FixedC_UB_Base": _oof_within_controlled(feats["X_ub_base_struct"], y, subs, clf="logreg", fixed_c=0.1, unit_norm=False),
        "Within_UnitNorm_UB_Base": _oof_within_controlled(feats["X_ub_base_struct"], y, subs, clf="logreg", fixed_c=0.1, unit_norm=True),
        "Within_FixedC_REVE_Large": _oof_within_controlled(feats["X_reve_large_struct"], y, subs, clf="logreg", fixed_c=0.1, unit_norm=False),
        "Within_UnitNorm_REVE_Large": _oof_within_controlled(feats["X_reve_large_struct"], y, subs, clf="logreg", fixed_c=0.1, unit_norm=True),
    }

    partC_new: dict[str, Any] = {
        "n_subjects": 40,
        "n_trials": int(len(y)),
        "psychometrics": {},
        "c11_within_validity_controls": {},
        "tost_and_fdr": {},
    }
    partC_new["psychometrics"]["Cleaned_Textbook_ERP"] = pm_cleaned_erp

    # Evaluate main estimators + disattenuation (C18) + validity against cleaned Pz (C09)
    rsb_raw_pz = None
    rsb_clean_pz = pm_cleaned_erp["r_sb_mean"]

    raw_rt_ps, raw_rt_keys = [], []
    for name, (sc, per_sub) in estimators.items():
        pm = _compute_psychometrics(sc, y, subs, canon_scalar, beh)
        pm["auroc_mean"] = float(np.mean(list(per_sub.values())))
        pm["auroc_std"] = float(np.std(list(per_sub.values()), ddof=1))
        if name == "Human_1Feat_Scalar":
            rsb_raw_pz = pm["r_sb_mean"]
        # Convergent & partial r vs Cleaned Pz P300
        sub_diff = np.array([
            float(np.mean(sc[(subs == sb) & (y == 1)]) - np.mean(sc[(subs == sb) & (y == 0)]))
            for sb in unique_subs
        ])
        rc_cl, pc_cl = stats.pearsonr(sub_diff, sub_cleaned_pz)
        rp_cl, pp_cl = _partial_corr(sub_diff, sub_cleaned_pz, covs)
        pm["convergent_r_vs_cleaned_pz"] = float(rc_cl)
        pm["convergent_p_vs_cleaned_pz"] = float(pc_cl)
        pm["partial_r_vs_cleaned_pz"] = float(rp_cl)
        pm["partial_p_vs_cleaned_pz"] = float(pp_cl)
        partC_new["psychometrics"][name] = pm
        raw_rt_ps.append(pm["single_trial_rt_p"])
        raw_rt_keys.append(name)

    # Apply BH-FDR to single-trial RT rho p-values (C16) and add Spearman disattenuation (C18)
    for kname, q_rt in zip(raw_rt_keys, bh_fdr(raw_rt_ps)):
        pm = partC_new["psychometrics"][kname]
        pm["single_trial_rt_q_fdr"] = float(q_rt)
        rsb_est = max(pm["r_sb_mean"], 1e-6)
        denom_raw = math.sqrt(max(rsb_est * max(rsb_raw_pz or 1e-6, 1e-6), 1e-6))
        denom_cln = math.sqrt(max(rsb_est * max(rsb_clean_pz, 1e-6), 1e-6))
        pm["disattenuated_r_vs_raw_pz"] = float(pm["convergent_r"] / denom_raw)
        pm["disattenuated_partial_r_vs_raw_pz"] = float(pm["discriminant_partial_r"] / denom_raw)
        pm["disattenuated_r_vs_cleaned_pz"] = float(pm["convergent_r_vs_cleaned_pz"] / denom_cln)
        pm["disattenuated_partial_r_vs_cleaned_pz"] = float(pm["partial_r_vs_cleaned_pz"] / denom_cln)
        print(
            f"  [{kname:25s}] AUROC={pm['auroc_mean']:.4f} | r_SB={pm['r_sb_mean']:.3f} | "
            f"dz={pm['group_dz']:.2f} | SNR/SME={pm['snr_over_sme']:.2f} | "
            f"part_r(raw)={pm['discriminant_partial_r']:.3f} (disatt={pm['disattenuated_partial_r_vs_raw_pz']:.2f}) | "
            f"part_r(cln)={pm['partial_r_vs_cleaned_pz']:.3f} | RT_rho={pm['single_trial_rt_rho_mean']:+.3f} (q={q_rt:.3g})"
        )

    # Evaluate C11 controls
    for cname, (sc, per_sub) in c11_controls.items():
        pm = _compute_psychometrics(sc, y, subs, canon_scalar, beh)
        pm["auroc_mean"] = float(np.mean(list(per_sub.values())))
        sub_diff = np.array([
            float(np.mean(sc[(subs == sb) & (y == 1)]) - np.mean(sc[(subs == sb) & (y == 0)]))
            for sb in unique_subs
        ])
        rc_cl, pc_cl = stats.pearsonr(sub_diff, sub_cleaned_pz)
        rp_cl, pp_cl = _partial_corr(sub_diff, sub_cleaned_pz, covs)
        pm["convergent_r_vs_cleaned_pz"] = float(rc_cl)
        pm["partial_r_vs_cleaned_pz"] = float(rp_cl)
        pm["partial_p_vs_cleaned_pz"] = float(pp_cl)
        partC_new["c11_within_validity_controls"][cname] = pm
        print(
            f"  [C11 {cname:32s}] AUROC={pm['auroc_mean']:.4f} | r_SB={pm['r_sb_mean']:.3f} | "
            f"part_r(raw)={pm['discriminant_partial_r']:.3f} | part_r(cln)={rp_cl:.3f}"
        )

    # TOST + FDR + BF01 pairs
    pairs = [
        ("Within_UB_Base_vs_Matched_MVPA_PSD", "Within_UB_Base", "Within_Matched_MVPA_PSD"),
        ("Within_UB_Base_vs_Human_MVPA_LDA", "Within_UB_Base", "Within_Human_MVPA_LDA"),
        ("Within_REVE_Large_vs_Matched_MVPA_PSD", "Within_REVE_Large", "Within_Matched_MVPA_PSD"),
        ("Cross_UB_Base_vs_Matched_MVPA_PSD", "Cross_UB_Base", "Cross_Matched_MVPA_PSD"),
        ("Cross_REVE_Large_vs_Matched_MVPA_PSD", "Cross_REVE_Large", "Cross_Matched_MVPA_PSD"),
        ("Cross_LUNA_Huge_vs_Matched_MVPA_PSD", "Cross_LUNA_Huge", "Cross_Matched_MVPA_PSD"),
    ]
    raw_ps = []
    for pname, k1, k2 in pairs:
        st_d = paired_full_stats(estimators[k1][1], estimators[k2][1], tost_bound=0.02)
        partC_new["tost_and_fdr"][pname] = st_d
        raw_ps.append(st_d["p_t"])
    for (pname, _, _), qv in zip(pairs, bh_fdr(raw_ps)):
        partC_new["tost_and_fdr"][pname]["q_fdr"] = qv

    # Patch psychophysiology_expansion.json cleanly (preserving physiological_rt_latency_decoding)
    psych = json.loads(PSYCH_PATH.read_text()) if PSYCH_PATH.exists() else {}
    if "partC_p3_40sub_psychometrics" in psych and "physiological_rt_latency_decoding" in psych["partC_p3_40sub_psychometrics"]:
        partC_new["physiological_rt_latency_decoding"] = psych["partC_p3_40sub_psychometrics"]["physiological_rt_latency_decoding"]
    psych["partC_p3_40sub_psychometrics"] = partC_new
    PSYCH_PATH.write_text(json.dumps(psych, indent=2))

    s2["c04_c09_c11_p3_psychometrics"] = partC_new
    _save_stage2(s2)


def run_c10_p3_motor_confound_controls(s2: dict[str, Any]) -> None:
    """C10: P3 Active Oddball Motor-Response / +54 ms RT Confound Controls (Pre-response & RT-matched)."""
    if "c10_p3_motor_confound" in s2:
        print("Skipping c10_p3_motor_confound (already saved).")
        return

    print("\n=== C10: P3 Motor-Response & +54 ms RT Confound Controls (N=40) ===")
    recs = load_erpcore_task("P3", subjects=list(range(1, 41)))
    feats = _get_or_cache_p3_40sub_features(recs)
    beh = _extract_p3_trial_behavior_and_confounds(recs)
    y = feats["y"]
    subs = feats["subject_ids"]
    rt = beh["rt_ms"]

    out: dict[str, Any] = {"rt_summary": {}, "rt_matched_subset": {}, "preresponse_windows": {}}
    rt_t = rt[(y == 1) & np.isfinite(rt)]
    rt_nt = rt[(y == 0) & np.isfinite(rt)]
    out["rt_summary"] = {
        "target_median_ms": float(np.median(rt_t)),
        "standard_median_ms": float(np.median(rt_nt)),
        "median_diff_ms": float(np.median(rt_t) - np.median(rt_nt)),
        "target_mean_ms": float(np.mean(rt_t)),
        "standard_mean_ms": float(np.mean(rt_nt)),
    }
    print(f"  [C10 RT] Target median={out['rt_summary']['target_median_ms']:.1f} ms vs Standard={out['rt_summary']['standard_median_ms']:.1f} ms")

    # 1. 1:1 RT-matched Target vs Standard trial subsets per participant (within +-30 ms)
    keep_idx = []
    matched_diffs = []
    for sb in sorted(np.unique(subs)):
        t_idx = np.where((subs == sb) & (y == 1) & np.isfinite(rt))[0]
        nt_idx = np.where((subs == sb) & (y == 0) & np.isfinite(rt))[0]
        used_nt: set[int] = set()
        for ti in t_idx:
            # Find closest unused standard within 30 ms
            dists = np.abs(rt[nt_idx] - rt[ti])
            order = np.argsort(dists)
            for oi in order:
                cand = int(nt_idx[oi])
                if cand not in used_nt and dists[oi] <= 30.0:
                    used_nt.add(cand)
                    keep_idx.extend([int(ti), cand])
                    matched_diffs.append(float(rt[ti] - rt[cand]))
                    break
    keep_arr = np.asarray(sorted(keep_idx), dtype=np.int64)
    out["rt_matched_subset"]["n_trials"] = int(len(keep_arr))
    out["rt_matched_subset"]["mean_abs_rt_diff_ms"] = float(np.mean(np.abs(matched_diffs)))
    out["rt_matched_subset"]["models"] = {}

    for mname, Xm, clf in [
        ("Canonical_MVPA", feats["X_human_mvpa"], "lda"),
        ("Matched_Linear_PSD", feats["X_matched_psd"], "logreg"),
        ("UB_Base", feats["X_ub_base_struct"], "logreg"),
        ("REVE_Large", feats["X_reve_large_struct"], "logreg"),
    ]:
        rc = evaluate_feature_matrix(Xm[keep_arr], y[keep_arr], subs[keep_arr], mode="cross_subject", classifier=clf)
        rw = evaluate_feature_matrix(Xm[keep_arr], y[keep_arr], subs[keep_arr], mode="within_subject", classifier=clf)
        out["rt_matched_subset"]["models"][mname] = {
            "cross_auroc": rc["auroc_mean"],
            "cross_std": rc["auroc_std"],
            "within_auroc": rw["auroc_mean"],
            "within_std": rw["auroc_std"],
            "cross_per_sub": rc["per_subject_auroc"],
        }
        print(f"  [C10 RT-Matched | {mname:20s}] Cross={rc['auroc_mean']:.4f} | Within={rw['auroc_mean']:.4f}")

    # Paired UB vs Matched_Linear_PSD on RT-matched subset
    out["rt_matched_subset"]["ub_vs_matched_psd_cross"] = paired_full_stats(
        out["rt_matched_subset"]["models"]["UB_Base"]["cross_per_sub"],
        out["rt_matched_subset"]["models"]["Matched_Linear_PSD"]["cross_per_sub"],
    )

    # 2. Pre-response window truncation (0..350 ms and 0..400 ms)
    # Zero out post-cutoff samples inside the 1.0 s epoch so FMs & classical models see ZERO post-response activity
    for cut_ms in [350, 400]:
        cut_s = cut_ms / 1000.0
        tag = f"pre_{cut_ms}ms"
        out["preresponse_windows"][tag] = {}

        # Canonical MVPA: epochs_50 is [-0.2, 0.8] s (50 bins of 20 ms); keep [-0.2, cut_s]
        n_bins_keep = int(round((cut_s + 0.2) / 0.02))
        X_mvpa_pre = feats["X_human_epochs"][:, :, :n_bins_keep].reshape(len(y), -1)
        rc_mv = evaluate_feature_matrix(X_mvpa_pre, y, subs, mode="cross_subject", classifier="lda")
        out["preresponse_windows"][tag]["Canonical_MVPA"] = {
            "cross_auroc": rc_mv["auroc_mean"], "cross_std": rc_mv["auroc_std"], "cross_per_sub": rc_mv["per_subject_auroc"]
        }

        # Matched Linear+PSD on [0, cut_s] (zeroing > cut_s inside 1.0 s window)
        Xl = []
        n_samp_keep = int(round(cut_s * 200.0))
        for r in recs:
            Xs, ys, _ = _preprocess_recording_for_spec(r, FM_SPECS["ub_base"], tmin=0.0, duration=1.0)
            Xs_pre = Xs[:, :, :n_samp_keep]
            nb = Xs_pre.shape[-1] // 4
            X50 = Xs_pre[:, :, : nb * 4].reshape(len(ys), Xs_pre.shape[1], nb, 4).mean(-1).reshape(len(ys), -1)
            Xpsd = extract_bandpower_features(Xs_pre, sfreq=200.0)
            Xl.append(np.concatenate([X50, Xpsd], axis=1).astype(np.float32))
        X_mpsd_pre = np.concatenate(Xl, 0)
        rc_mp = evaluate_feature_matrix(X_mpsd_pre, y, subs, mode="cross_subject")
        out["preresponse_windows"][tag]["Matched_Linear_PSD"] = {
            "cross_auroc": rc_mp["auroc_mean"], "cross_std": rc_mp["auroc_std"], "cross_per_sub": rc_mp["per_subject_auroc"]
        }

        # FMs (UB-Base & REVE-Large) on [0, cut_s] zero-padded to 1.0 s so post-response motor signals are strictly absent
        # We construct masked recordings by zeroing post-cutoff time inside each trial window
        masked_recs = []
        for r in recs:
            raw_m = r.raw_eeg.copy()
            sf = raw_m.info["sfreq"]
            S = raw_m.get_data().copy()
            for t_ev in r.event_times_s:
                i_cut = int(round((t_ev + cut_s) * sf))
                i_end = int(round((t_ev + 1.0) * sf))
                if 0 <= i_cut < S.shape[1]:
                    S[:, i_cut : min(i_end, S.shape[1])] = 0.0
            raw_z = mne.io.RawArray(S, raw_m.info.copy(), verbose=False)
            raw_z.set_montage(r.raw_eeg.get_montage(), verbose=False)
            masked_recs.append(replace(r, raw_eeg=raw_z))

        for mkey, mlabel in [("ub_base", "UB_Base"), ("reve_large", "REVE_Large")]:
            fpre = extract_fm_features(masked_recs, model_key=mkey, tmin=0.0, duration=1.0, batch_size=24)
            rc_f = evaluate_feature_matrix(fpre["X_struct"], fpre["y"], fpre["subject_ids"], mode="cross_subject")
            out["preresponse_windows"][tag][mlabel] = {
                "cross_auroc": rc_f["auroc_mean"], "cross_std": rc_f["auroc_std"], "cross_per_sub": rc_f["per_subject_auroc"]
            }
            _clear_mps()

        out["preresponse_windows"][tag]["ub_vs_matched_psd_cross"] = paired_full_stats(
            out["preresponse_windows"][tag]["UB_Base"]["cross_per_sub"],
            out["preresponse_windows"][tag]["Matched_Linear_PSD"]["cross_per_sub"],
        )
        print(
            f"  [C10 {tag}] MVPA={out['preresponse_windows'][tag]['Canonical_MVPA']['cross_auroc']:.4f} | "
            f"Matched={out['preresponse_windows'][tag]['Matched_Linear_PSD']['cross_auroc']:.4f} | "
            f"UB={out['preresponse_windows'][tag]['UB_Base']['cross_auroc']:.4f} | "
            f"REVE={out['preresponse_windows'][tag]['REVE_Large']['cross_auroc']:.4f}"
        )

    s2["c10_p3_motor_confound"] = out
    _save_stage2(s2)


def main() -> None:
    s2 = _load_stage2()
    run_c01_and_c15_eegbci_csd(s2)
    run_c05_eegbci_n30_audit(s2)
    run_c04_c09_c11_c16_c18_p3_psychometrics(s2)
    run_c10_p3_motor_confound_controls(s2)
    print("\n=== ALL STAGE 2 LOCAL CONTROLS COMPLETE ->", STAGE2_PATH, "===")


if __name__ == "__main__":
    main()
