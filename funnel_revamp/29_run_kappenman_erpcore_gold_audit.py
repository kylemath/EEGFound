"""Kappenman et al. (2021) Gold-Standard Human ERP CORE Audit Across All 7 Paradigms (N = 40).

Compares the full published ERP CORE human psychophysiology pipeline (256 Hz FastICA ocular
correction, canonical Kappenman referencing/filtering/baselining, 200-ms moving-window
peak-to-peak artifact rejection, and N2pc 100-ms HEOG step-function saccade rejection) against:
  - Raw Univariate ERP (single canonical electrode/window, all trials)
  - Kappenman-2021 Cleaned Univariate ERP (single canonical electrode/window, cleaned trials)
  - Kappenman-2021 Cleaned Spatial-ROI ERP (canonical multi-electrode cluster, 0 ML params)
  - Kappenman-2021 Cleaned Multi-Bin ROI LDA (canonical electrodes x latency bins, cross)
  - Kappenman-2021 Cleaned Canonical MVPA (0.1-30 Hz baselined 50 Hz shrinkage LDA, within & cross)
  - Kappenman-2021 Cleaned Recentered xDAWN Riemannian (within & cross, matching Tables T1 & T3)
  - Frozen Foundation Models evaluated on the EXACT SAME ICA-cleaned & artifact-rejected trials:
      * Universal-Brain (85.4M; strictly unseen N=40 on P3/N2pc, N=8 holdout on N170-N400)
      * REVE-Large (390.1M; strictly zero-overlap N=40 across all 7 tasks)
      * MIND-EEG-Large (108.2M, 800,000 h; strictly zero-overlap N=40 across all 7 tasks)

Computes the complete human psychophysiology & psychometric battery on ALL SEVEN tasks:
  - Single-trial AUROC (mean +/- SEM)
  - Trial-averaged Group Effect Size (Cohen's d_z)
  - Standardized Measurement Precision (SNR / SME, Luck et al., 2021 — analytic & 1000-boot)
  - Split-Half Internal Consistency (odd-even, chronological, & 200-iter random Spearman-Brown r_SB)
  - Small-Sample Statistical Power (N = 12, K = 10 & K = 20 trials/condition)
  - Construct Specificity vs. Kappenman-2021 Cleaned Univariate ERP across N = 40:
      * Raw Pearson r (and p)
      * Confound-controlled partial r (controlling for subject-mean VEOG, prestimulus RMS, tonic alpha)

Usage:
    python3 funnel_revamp/29_run_kappenman_erpcore_gold_audit.py
    python3 funnel_revamp/29_run_kappenman_erpcore_gold_audit.py --max-subjects 5 --tasks P3
"""

from __future__ import annotations

import argparse
import dataclasses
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
from pyriemann.estimation import XdawnCovariances
from pyriemann.tangentspace import TangentSpace
from scipy import stats
from scipy.signal import welch
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmark.baselines import _torch_exact_l2_logreg_fit, extract_erpcore_human_epochs
from benchmark.eeg_data import (
    ERP_CORE_CANONICAL,
    ERP_CORE_ROOT,
    NEURALBENCH_TEST_SUBJECTS,
    SubjectRecording,
    load_erpcore_task,
)
from benchmark.foundation_models import extract_fm_features, get_device
from benchmark.run_round2_revision import recenter_epochs_per_subject

mne.set_log_level("ERROR")
OUT_PATH = ROOT / "funnel_revamp" / "results" / "kappenman_erpcore_gold_7task_v1.json"

# Canonical multi-electrode ROI clusters for Kappenman-2021 Cleaned Spatial-ROI ERP (0 ML params)
ROI_CLUSTERS: dict[str, list[str] | tuple[list[str], list[str]]] = {
    "P3": ["Pz", "CPz", "P3", "P4"],
    "N170": ["PO8", "P8", "O2", "PO7", "P7"],
    "ERN": ["FCz", "Cz", "Fz"],
    "LRP": (["C3", "C5", "FC3"], ["C4", "C6", "FC4"]),       # contralateral-minus-ipsilateral cluster
    "N2pc": (["PO7", "P7", "O1"], ["PO8", "P8", "O2"]),      # contralateral-minus-ipsilateral cluster
    "MMN": ["FCz", "Fz", "Cz"],
    "N400": ["CPz", "Pz", "Cz", "P3", "P4"],
}


def _free_mem() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        torch.mps.empty_cache()


def _sanitize_json(obj: Any) -> Any:
    """Convert non-finite floats to None for strictly RFC-8259 compliant JSON."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, (np.floating,)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return obj


def _save_json(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(_sanitize_json(obj), indent=2, allow_nan=False))
    tmp.replace(path)


def _moving_window_ptp(ep_uv: np.ndarray, sf: float, win_s: float = 0.20, step_s: float = 0.05) -> np.ndarray:
    """Exact ERPLAB/Kappenman moving-window peak-to-peak amplitude (uV). Input: (N, ..., T)."""
    w = max(2, int(round(win_s * sf)))
    st = max(1, int(round(step_s * sf)))
    T = ep_uv.shape[-1]
    max_ptp = np.zeros(ep_uv.shape[:-1], dtype=np.float64)
    for i0 in range(0, max(1, T - w + 1), st):
        seg = ep_uv[..., i0 : i0 + w]
        ptp = seg.max(axis=-1) - seg.min(axis=-1)
        max_ptp = np.maximum(max_ptp, ptp)
    return max_ptp


def _heog_step_function(heog_uv: np.ndarray, sf: float, win_s: float = 0.10, step_s: float = 0.01) -> np.ndarray:
    """Exact ERPLAB/Kappenman step-function saccade detector on bipolar HEOG (uV). Input: (N, T)."""
    hw = max(1, int(round((win_s / 2.0) * sf)))
    st = max(1, int(round(step_s * sf)))
    T = heog_uv.shape[-1]
    max_step = np.zeros(heog_uv.shape[0], dtype=np.float64)
    for center in range(hw, max(hw + 1, T - hw), st):
        diff = np.abs(heog_uv[:, center : center + hw].mean(axis=-1) - heog_uv[:, center - hw : center].mean(axis=-1))
        max_step = np.maximum(max_step, diff)
    return max_step


def _partial_corr(x: np.ndarray, y: np.ndarray, covs: np.ndarray) -> tuple[float, float]:
    """OLS residualized partial Pearson correlation controlling for subject-level confounds."""
    Z = np.column_stack([np.ones(len(x)), covs])
    bx, *_ = np.linalg.lstsq(Z, x, rcond=None)
    by, *_ = np.linalg.lstsq(Z, y, rcond=None)
    rx = x - Z @ bx
    ry = y - Z @ by
    if np.std(rx) < 1e-12 or np.std(ry) < 1e-12:
        return float("nan"), float("nan")
    r, p = stats.pearsonr(rx, ry)
    return float(r), float(p)


def apply_kappenman_ica_and_rejection(
    recs: list[SubjectRecording],
    task: str,
    data_root: Path,
) -> tuple[list[SubjectRecording], list[SubjectRecording], np.ndarray, dict[str, dict[str, float]], dict[str, Any]]:
    """Run Kappenman et al. (2021) 256 Hz FastICA ocular correction + moving-window artifact rejection.

    Also extracts per-subject confound covariates (mean VEOG ptp, prestimulus RMS, tonic alpha)
    from the raw recording so partial correlations match Table T3 across all 7 tasks.
    """
    cfg = ERP_CORE_CANONICAL[task]
    folder_task = "ERN" if task == "LRP" else task

    ica_recs_all: list[SubjectRecording] = []
    ica_recs_kept: list[SubjectRecording] = []
    keep_masks: list[np.ndarray] = []
    n_ic_removed: list[int] = []
    per_sub_ret: dict[str, float] = {}
    sub_confounds: dict[str, dict[str, float]] = {}

    for rec in recs:
        set_fp = data_root / folder_task / rec.subject_id / "eeg" / f"{rec.subject_id}_task-{folder_task}_eeg.set"
        raw_full = mne.io.read_raw_eeglab(str(set_fp), preload=True, verbose=False)
        raw_eog_f = raw_full.copy().filter(1.0, 30.0, verbose=False)
        ch_up = {c.upper(): c for c in raw_eog_f.ch_names}

        heog_sig, veog_sig = None, None
        if "HEOG_LEFT" in ch_up and "HEOG_RIGHT" in ch_up:
            heog_sig = raw_eog_f.get_data(picks=[ch_up["HEOG_LEFT"]])[0] - raw_eog_f.get_data(picks=[ch_up["HEOG_RIGHT"]])[0]
        if "VEOG_LOWER" in ch_up and "FP2" in ch_up:
            veog_sig = raw_eog_f.get_data(picks=[ch_up["FP2"]])[0] - raw_eog_f.get_data(picks=[ch_up["VEOG_LOWER"]])[0]

        # Extract subject-level physiological confounds (VEOG ptp, prestimulus RMS, tonic alpha)
        orig_sf = float(raw_full.info["sfreq"])
        veog_ptp_list = []
        if veog_sig is not None:
            veog_uv_1_30 = veog_sig * 1e6
            i_pre_v = int(round(-cfg["tmin"] * orig_sf))
            i_post_v = int(round(cfg["tmax"] * orig_sf))
            for tev in rec.event_times_s:
                ic_v = int(round(float(tev) * orig_sf))
                s0_v, s1_v = max(0, ic_v - i_pre_v), min(len(veog_uv_1_30), ic_v + i_post_v)
                if s1_v > s0_v:
                    seg_v = veog_uv_1_30[s0_v:s1_v]
                    veog_ptp_list.append(float(seg_v.max() - seg_v.min()))
        mean_veog_ptp = float(np.mean(veog_ptp_list)) if veog_ptp_list else 0.0

        # Tonic alpha (8-12 Hz log PSD at posterior scalp) + prestimulus RMS on raw 0.1-30 Hz EEG
        raw_conf = rec.raw_eeg.copy().filter(0.1, 30.0, fir_design="firwin", verbose=False)
        raw_conf.resample(200.0, verbose=False)
        sf_c = float(raw_conf.info["sfreq"])
        dat_conf_uv = raw_conf.get_data() * 1e6
        post_idx = [raw_conf.ch_names.index(c) for c in ("Pz", "Oz", "O1", "O2", "PO7", "PO8") if c in raw_conf.ch_names]
        if not post_idx:
            post_idx = list(range(dat_conf_uv.shape[0]))
        freqs_w, psd_w = welch(dat_conf_uv[post_idx], fs=sf_c, nperseg=min(512, dat_conf_uv.shape[1]), axis=-1)
        alpha_m = (freqs_w >= 8.0) & (freqs_w <= 12.0)
        tonic_alpha = float(np.log10(np.maximum(psd_w[:, alpha_m].mean(), 1e-12)))

        b0_c = int(round((cfg["baseline"][0]) * sf_c))
        b1_c = int(round((cfg["baseline"][1]) * sf_c))
        pre_rms_list = []
        for tev in rec.event_times_s:
            ic_c = int(round(float(tev) * sf_c))
            s0_c, s1_c = max(0, ic_c + b0_c), min(dat_conf_uv.shape[1], ic_c + b1_c)
            if s1_c > s0_c:
                seg_b = dat_conf_uv[:, s0_c:s1_c]
                seg_b = seg_b - seg_b.mean(axis=1, keepdims=True)
                pre_rms_list.append(float(np.sqrt(np.mean(seg_b ** 2))))
        prestim_rms = float(np.mean(pre_rms_list)) if pre_rms_list else 0.0
        sub_confounds[rec.subject_id] = {
            "veog_ptp_uv": mean_veog_ptp,
            "tonic_alpha_log": tonic_alpha,
            "prestim_rms_uv": prestim_rms,
        }
        del raw_conf

        # 1. FastICA ocular correction (fit at 256 Hz via decim=4 on 1-30 Hz EEG, apply to broadband EEG)
        raw_clean = rec.raw_eeg.copy()
        removed = 0
        try:
            raw_ica_fit = raw_clean.copy().filter(1.0, 30.0, verbose=False)
            decim = max(1, int(round(orig_sf / 256.0)))
            ica = mne.preprocessing.ICA(n_components=15, method="fastica", max_iter=300, random_state=42, verbose=False)
            ica.fit(raw_ica_fit, decim=decim, verbose=False)
            sources = ica.get_sources(raw_ica_fit).get_data()  # (15, T)
            excl: list[tuple[float, int]] = []
            for ci in range(sources.shape[0]):
                s_c = sources[ci]
                r_max = 0.0
                for esig in (veog_sig, heog_sig):
                    if esig is not None:
                        tm = min(len(s_c), len(esig))
                        rv = abs(float(np.corrcoef(s_c[:tm], esig[:tm])[0, 1]))
                        if np.isfinite(rv):
                            r_max = max(r_max, rv)
                if r_max > 0.30:
                    excl.append((r_max, ci))
            excl.sort(reverse=True)
            ica.exclude = [ci for _, ci in excl[:3]]
            removed = len(ica.exclude)
            if removed > 0:
                ica.apply(raw_clean, verbose=False)
        except Exception:
            removed = 0
        n_ic_removed.append(removed)

        # 2. Moving-window peak-to-peak artifact rejection on canonical 0.1-30 Hz re-referenced epochs
        raw_eval = raw_clean.copy()
        if cfg["ref"] == "average":
            raw_eval.set_eeg_reference("average", projection=False, verbose=False)
        else:
            ref_chs = [c for c in cfg["ref"] if c in raw_eval.ch_names]
            raw_eval.set_eeg_reference(ref_chs, projection=False, verbose=False)
        raw_eval.filter(0.1, 30.0, fir_design="firwin", verbose=False)
        raw_eval.resample(200.0, verbose=False)

        sf = float(raw_eval.info["sfreq"])
        dat_uv = raw_eval.get_data() * 1e6
        n_pre = int(round(-cfg["tmin"] * sf))
        n_post = int(round(cfg["tmax"] * sf))
        eps = []
        valid_ev = []
        for idx_e, tev in enumerate(rec.event_times_s):
            ic = int(round(float(tev) * sf))
            if ic - n_pre >= 0 and ic + n_post <= dat_uv.shape[1]:
                seg = dat_uv[:, ic - n_pre : ic + n_post]
                b0 = int(round((cfg["baseline"][0] - cfg["tmin"]) * sf))
                b1 = int(round((cfg["baseline"][1] - cfg["tmin"]) * sf))
                seg = seg - seg[:, max(0, b0) : max(1, b1)].mean(axis=1, keepdims=True)
                eps.append(seg)
                valid_ev.append(idx_e)
        ep_arr = np.stack(eps, axis=0)  # (N_sub, C, T)
        y_sub = rec.labels[valid_ev]

        # Canonical measurement channel(s)
        sc_spec = cfg["scalar_ch"]
        if "-" in sc_spec:
            c1, c2 = sc_spec.split("-")
            meas_idx = [raw_eval.ch_names.index(c) for c in (c1, c2) if c in raw_eval.ch_names]
        else:
            meas_idx = [raw_eval.ch_names.index(sc_spec)] if sc_spec in raw_eval.ch_names else [0]

        mw_ptp = _moving_window_ptp(ep_arr, sf, win_s=0.20, step_s=0.05)  # (N_sub, C)
        meas_ptp = mw_ptp[:, meas_idx].max(axis=1)
        cap_ptp = mw_ptp.max(axis=1)
        km = (meas_ptp <= 100.0) & (cap_ptp <= 150.0)

        # On N2pc, also apply Kappenman's 100-ms HEOG step-function saccade rejection (0-350 ms, threshold 32 uV)
        if task == "N2pc" and heog_sig is not None:
            h_raw = raw_full.copy().filter(0.1, 30.0, verbose=False)
            h_ch_up = {c.upper(): c for c in h_raw.ch_names}
            heog_uv_cont = (h_raw.get_data(picks=[h_ch_up["HEOG_LEFT"]])[0] - h_raw.get_data(picks=[h_ch_up["HEOG_RIGHT"]])[0]) * 1e6
            h_eps = []
            w0_h = int(round(0.0 * orig_sf))
            w1_h = int(round(0.35 * orig_sf))
            for idx_e in valid_ev:
                ic_h = int(round(float(rec.event_times_s[idx_e]) * orig_sf))
                s0_h, s1_h = max(0, ic_h + w0_h), min(len(heog_uv_cont), ic_h + w1_h)
                seg_h = np.zeros(w1_h - w0_h, dtype=np.float64)
                seg_h[: s1_h - s0_h] = heog_uv_cont[s0_h:s1_h]
                h_eps.append(seg_h)
            step_uv = _heog_step_function(np.stack(h_eps, axis=0), orig_sf, win_s=0.10, step_s=0.01)
            km = km & (step_uv <= 32.0)

        # Minimum per-class retention floor (avoid empty subject)
        min_cls = 6 if task == "ERN" else 15
        if (km & (y_sub == 1)).sum() < min_cls or (km & (y_sub == 0)).sum() < min_cls:
            thr = np.percentile(meas_ptp, 85.0)
            km = meas_ptp <= thr
            if (km & (y_sub == 1)).sum() < 4 or (km & (y_sub == 0)).sum() < 4:
                km = np.ones(len(y_sub), dtype=bool)

        per_sub_ret[rec.subject_id] = float(100.0 * km.mean())
        keep_masks.append(km)

        ev_valid = rec.event_times_s[valid_ev]
        lab_valid = rec.labels[valid_ev]
        blink_valid = rec.blink_flags[valid_ev] if rec.blink_flags is not None else None

        ica_recs_all.append(
            dataclasses.replace(
                rec,
                raw_eeg=raw_clean,
                event_times_s=ev_valid,
                labels=lab_valid,
                blink_flags=blink_valid,
            )
        )
        # Pre-filtered recordings for FM extraction (exact same continuous raw_eeg scaling, skips rejected trials)
        ica_recs_kept.append(
            dataclasses.replace(
                rec,
                raw_eeg=raw_clean,
                event_times_s=ev_valid[km],
                labels=lab_valid[km],
                blink_flags=blink_valid[km] if blink_valid is not None else None,
            )
        )
        del raw_full, raw_eog_f, raw_eval

    full_keep = np.concatenate(keep_masks, axis=0)
    audit_info = {
        "mean_ica_ocular_comps_removed": float(np.mean(n_ic_removed)),
        "mean_trials_retained_pct": float(100.0 * full_keep.mean()),
        "n_trials_total": int(len(full_keep)),
        "n_trials_retained": int(full_keep.sum()),
        "per_subject_retained_pct": per_sub_ret,
    }
    return ica_recs_all, ica_recs_kept, full_keep, sub_confounds, audit_info


def _compute_roi_scalar(ep200: np.ndarray, ch_names: list[str], times: np.ndarray, task: str) -> np.ndarray:
    cfg = ERP_CORE_CANONICAL[task]
    w0, w1 = cfg["scalar_win"]
    tm = (times >= w0) & (times <= w1)
    spec = ROI_CLUSTERS[task]
    if isinstance(spec, tuple):
        left_i = [ch_names.index(c) for c in spec[0] if c in ch_names]
        right_i = [ch_names.index(c) for c in spec[1] if c in ch_names]
        val = ep200[:, left_i, :][:, :, tm].mean(axis=(1, 2)) - ep200[:, right_i, :][:, :, tm].mean(axis=(1, 2))
    else:
        idx = [ch_names.index(c) for c in spec if c in ch_names]
        val = ep200[:, idx, :][:, :, tm].mean(axis=(1, 2))
    return val.astype(np.float64)


def _cv_scores_lda(X: np.ndarray, y: np.ndarray, subs: np.ndarray, mode: str = "cross_subject") -> np.ndarray:
    scores = np.zeros(len(y), dtype=np.float64)
    if mode == "cross_subject":
        gkf = GroupKFold(n_splits=min(5, len(np.unique(subs))))
        for tr, te in gkf.split(X, y, groups=subs):
            sc = StandardScaler().fit(X[tr])
            clf = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto", priors=[0.5, 0.5]).fit(
                sc.transform(X[tr]), y[tr]
            )
            scores[te] = clf.decision_function(sc.transform(X[te]))
    else:
        for sb in np.unique(subs):
            idx = np.where(subs == sb)[0]
            k = min(5, int(np.bincount(y[idx]).min()))
            if k < 2:
                continue
            skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=42)
            for tr_l, te_l in skf.split(X[idx], y[idx]):
                tr, te = idx[tr_l], idx[te_l]
                sc = StandardScaler().fit(X[tr])
                clf = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto", priors=[0.5, 0.5]).fit(
                    sc.transform(X[tr]), y[tr]
                )
                scores[te] = clf.decision_function(sc.transform(X[te]))
    return scores


def _cv_scores_rec_xdawn(ep200: np.ndarray, y: np.ndarray, subs: np.ndarray, mode: str = "cross_subject") -> np.ndarray:
    """Exact Riemannian-recentered xDAWN + TangentSpace pipeline matching Tables T1 and T3."""
    scores = np.zeros(len(y), dtype=np.float64)
    if mode == "cross_subject":
        X_rec = recenter_epochs_per_subject(ep200, subs, method="riemann").astype(np.float64)
        gkf = GroupKFold(n_splits=min(5, len(np.unique(subs))))
        for tr, te in gkf.split(X_rec, y, groups=subs):
            xd = XdawnCovariances(nfilter=4, estimator="oas", xdawn_estimator="oas")
            ts = TangentSpace(metric="riemann")
            F_tr = ts.fit_transform(xd.fit_transform(X_rec[tr], y[tr]))
            F_te = ts.transform(xd.transform(X_rec[te]))
            sc = StandardScaler().fit(F_tr)
            clf = LogisticRegression(C=0.1, class_weight="balanced", max_iter=500).fit(sc.transform(F_tr), y[tr])
            scores[te] = clf.decision_function(sc.transform(F_te))
    else:
        X_ep = ep200.astype(np.float64)
        for sb in np.unique(subs):
            idx = np.where(subs == sb)[0]
            k = min(5, int(np.bincount(y[idx]).min()))
            if k < 2:
                continue
            skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=42)
            for tr_l, te_l in skf.split(X_ep[idx], y[idx]):
                tr, te = idx[tr_l], idx[te_l]
                xd = XdawnCovariances(nfilter=4, estimator="oas", xdawn_estimator="oas")
                ts = TangentSpace(metric="riemann")
                F_tr = ts.fit_transform(xd.fit_transform(X_ep[tr], y[tr]))
                F_te = ts.transform(xd.transform(X_ep[te]))
                sc = StandardScaler().fit(F_tr)
                clf = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto", priors=[0.5, 0.5]).fit(
                    sc.transform(F_tr), y[tr]
                )
                scores[te] = clf.decision_function(sc.transform(F_te))
    return scores


def _cv_scores_logreg_nested_gpu(
    X: np.ndarray,
    y: np.ndarray,
    subs: np.ndarray,
    device: torch.device,
    holdout_subs: set[str] | None = None,
) -> np.ndarray:
    """Warm-started exact GPU L2 logistic regression OOF decision scores (matching EEGFound)."""
    scores = np.full(len(y), np.nan, dtype=np.float64)
    c_grid = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0)

    def _make_sw(yv: np.ndarray) -> torch.Tensor:
        cnt = np.bincount(yv, minlength=2).astype(np.float64)
        w_cls = len(yv) / (2.0 * np.maximum(cnt, 1.0))
        return torch.as_tensor(w_cls[yv], device=device, dtype=torch.float32)

    def _fit_pred(tr: np.ndarray, te: np.ndarray) -> np.ndarray:
        Xtr = X[tr].astype(np.float32)
        Xte = X[te].astype(np.float32)
        mu = Xtr.mean(axis=0, dtype=np.float64).astype(np.float32)
        sd = np.maximum(Xtr.std(axis=0, dtype=np.float64), 1e-6).astype(np.float32)
        Xtr_s = np.nan_to_num((Xtr - mu) / sd, nan=0.0, posinf=0.0, neginf=0.0)
        Xte_s = np.nan_to_num((Xte - mu) / sd, nan=0.0, posinf=0.0, neginf=0.0)

        Xtr_t = torch.from_numpy(Xtr_s).to(device)
        ytr_t = torch.from_numpy(y[tr].astype(np.float32)).to(device)
        Xte_t = torch.from_numpy(Xte_s).to(device)

        u_tr = np.unique(subs[tr])
        inner_splits = list(GroupKFold(n_splits=min(3, len(u_tr))).split(Xtr_s, y[tr], groups=subs[tr]))
        warm_states: list[tuple[torch.Tensor | None, torch.Tensor | None]] = [(None, None) for _ in inner_splits]
        best_c, best_auc = 1e-3, -1.0

        for c_val in c_grid:
            val_scores = np.zeros(len(tr), dtype=np.float64)
            for s_i, (itr, iva) in enumerate(inner_splits):
                w_p, b_p = warm_states[s_i]
                w, b = _torch_exact_l2_logreg_fit(
                    Xtr_t[itr], ytr_t[itr], _make_sw(y[tr][itr]), c=c_val, w_init=w_p, b_init=b_p
                )
                warm_states[s_i] = (w, b)
                with torch.no_grad():
                    val_scores[iva] = (Xtr_t[iva] @ w + b).cpu().numpy()
            auc = float(roc_auc_score(y[tr], val_scores))
            if auc > best_auc:
                best_auc = auc
                best_c = c_val

        w_fin, b_fin = _torch_exact_l2_logreg_fit(Xtr_t, ytr_t, _make_sw(y[tr]), c=best_c, max_iter=120)
        with torch.no_grad():
            out = (Xte_t @ w_fin + b_fin).cpu().numpy().astype(np.float64)
        del Xtr_t, ytr_t, Xte_t, w_fin, b_fin, warm_states
        _free_mem()
        return out

    if holdout_subs is not None:
        te_m = np.isin(subs, list(holdout_subs))
        scores[te_m] = _fit_pred(np.where(~te_m)[0], np.where(te_m)[0])
    else:
        gkf = GroupKFold(n_splits=min(5, len(np.unique(subs))))
        for tr, te in gkf.split(X, y, groups=subs):
            scores[te] = _fit_pred(tr, te)
    return scores


def _psychometric_battery(
    scores: np.ndarray,
    y: np.ndarray,
    subs: np.ndarray,
    anchor_sub_diffs: dict[str, float] | None = None,
    sub_confounds: dict[str, dict[str, float]] | None = None,
    is_anchor: bool = False,
    n_rsb_iter: int = 200,
    n_sme_boot: int = 1000,
    n_pow_boot: int = 400,
) -> dict[str, Any]:
    """Complete human psychophysiology psychometric battery (AUROC, d_z, SNR/SME, r_SB, Power, Specificity)."""
    valid = np.isfinite(scores)
    scores, y, subs = scores[valid], y[valid], subs[valid]
    u_subs = sorted(np.unique(subs))

    per_sub_auc: dict[str, float] = {}
    per_sub_diff: dict[str, float] = {}
    per_sub_sme: dict[str, float] = {}
    oe_h1, oe_h2 = [], []
    ch_h1, ch_h2 = [], []
    boot_vars = []
    rng = np.random.default_rng(42)

    for sb in u_subs:
        m = subs == sb
        sc_m, y_m = scores[m], y[m]
        if len(np.unique(y_m)) < 2:
            continue
        s1, s0 = sc_m[y_m == 1], sc_m[y_m == 0]
        if len(s1) < 2 or len(s0) < 2:
            continue
        per_sub_auc[str(sb)] = float(roc_auc_score(y_m, sc_m))
        per_sub_diff[str(sb)] = float(s1.mean() - s0.mean())
        per_sub_sme[str(sb)] = float(np.sqrt(s1.var(ddof=1) / len(s1) + s0.var(ddof=1) / len(s0)))
        oe_h1.append(float(s1[::2].mean() - s0[::2].mean()))
        oe_h2.append(float(s1[1::2].mean() - s0[1::2].mean()))

        # Chronological split-half (first half vs second half of session)
        mid = len(sc_m) // 2
        idx_l = np.arange(len(sc_m))
        m1f, m0f = (idx_l < mid) & (y_m == 1), (idx_l < mid) & (y_m == 0)
        m1s, m0s = (idx_l >= mid) & (y_m == 1), (idx_l >= mid) & (y_m == 0)
        if m1f.any() and m0f.any() and m1s.any() and m0s.any():
            ch_h1.append(float(sc_m[m1f].mean() - sc_m[m0f].mean()))
            ch_h2.append(float(sc_m[m1s].mean() - sc_m[m0s].mean()))

        # 1000-iter bootstrap SME variance
        b1 = rng.choice(s1, size=(n_sme_boot, len(s1)), replace=True).mean(axis=1)
        b0 = rng.choice(s0, size=(n_sme_boot, len(s0)), replace=True).mean(axis=1)
        boot_vars.append(float(np.var(b1 - b0, ddof=1)))

    aucs = np.array(list(per_sub_auc.values()), dtype=np.float64)
    diffs = np.array(list(per_sub_diff.values()), dtype=np.float64)
    smes = np.array(list(per_sub_sme.values()), dtype=np.float64)

    dz = float(diffs.mean() / max(1e-12, diffs.std(ddof=1))) if len(diffs) > 1 else float("nan")
    rms_sme = float(np.sqrt(np.mean(smes ** 2))) if len(smes) > 0 else float("nan")
    snr_over_sme = float(diffs.mean() / max(1e-12, rms_sme)) if np.isfinite(rms_sme) else float("nan")
    rms_sme_boot = float(np.sqrt(np.mean(boot_vars))) if boot_vars else float("nan")
    snr_over_sme_boot = float(diffs.mean() / max(1e-12, rms_sme_boot)) if np.isfinite(rms_sme_boot) else float("nan")

    def _sb(rv: float) -> float:
        return float(2.0 * rv / (1.0 + rv)) if (np.isfinite(rv) and rv > -0.99) else float("nan")

    r_oe = float(np.corrcoef(oe_h1, oe_h2)[0, 1]) if len(oe_h1) >= 4 else float("nan")
    rsb_oe = _sb(r_oe)
    r_ch = float(np.corrcoef(ch_h1, ch_h2)[0, 1]) if len(ch_h1) >= 4 else float("nan")
    rsb_ch = _sb(r_ch)

    # 200-iter random split-half Spearman-Brown
    rsb_rand_list = []
    if len(per_sub_auc) >= 5:
        sub_arrays = [(scores[(subs == sb) & (y == 1)], scores[(subs == sb) & (y == 0)]) for sb in sorted(per_sub_auc)]
        for _ in range(n_rsb_iter):
            h1, h2 = [], []
            for s1, s0 in sub_arrays:
                p1, p0 = rng.permutation(len(s1)), rng.permutation(len(s0))
                h1.append(float(s1[p1[::2]].mean() - s0[p0[::2]].mean()))
                h2.append(float(s1[p1[1::2]].mean() - s0[p0[1::2]].mean()))
            rv = float(np.corrcoef(h1, h2)[0, 1])
            if np.isfinite(rv) and rv > -0.99:
                rsb_rand_list.append(2.0 * rv / (1.0 + rv))

    # 400-iter bootstrap power at N=12, K=10 and K=20
    pow_n12: dict[str, float] = {}
    if len(per_sub_auc) >= 12:
        sub_keys = sorted(per_sub_auc)
        sub_map = {sb: (scores[(subs == sb) & (y == 1)], scores[(subs == sb) & (y == 0)]) for sb in sub_keys}
        for K in (10, 20):
            hits = 0
            for _ in range(n_pow_boot):
                chosen = rng.choice(sub_keys, size=12, replace=True)
                ds = []
                for sb in chosen:
                    s1, s0 = sub_map[sb]
                    k1, k0 = min(K, len(s1)), min(K, len(s0))
                    ds.append(float(rng.choice(s1, k1, replace=False).mean() - rng.choice(s0, k0, replace=False).mean()))
                _, pv = stats.ttest_1samp(ds, 0.0)
                if np.isfinite(pv) and pv < 0.05 and float(np.mean(ds)) > 0:
                    hits += 1
            pow_n12[f"K{K}"] = round(100.0 * hits / n_pow_boot, 1)

    # Construct specificity vs. Kappenman-2021 Cleaned Univariate ERP anchor (raw r & partial r)
    spec_r, spec_p = (1.0, 0.0) if is_anchor else (float("nan"), float("nan"))
    part_r, part_p = (1.0, 0.0) if is_anchor else (float("nan"), float("nan"))
    if (not is_anchor) and anchor_sub_diffs is not None:
        shared = sorted(set(per_sub_diff) & set(anchor_sub_diffs))
        if len(shared) >= 5:
            xa = np.array([per_sub_diff[k] for k in shared])
            ya = np.array([anchor_sub_diffs[k] for k in shared])
            rv, pv = stats.pearsonr(xa, ya)
            spec_r, spec_p = float(rv), float(pv)
            if sub_confounds is not None and len(shared) >= 7:
                cov_mat = np.array(
                    [
                        [
                            sub_confounds[k]["veog_ptp_uv"],
                            sub_confounds[k]["tonic_alpha_log"],
                            sub_confounds[k]["prestim_rms_uv"],
                        ]
                        for k in shared
                    ],
                    dtype=np.float64,
                )
                part_r, part_p = _partial_corr(xa, ya, cov_mat)

    return {
        "n_subjects": len(per_sub_auc),
        "auroc_mean": float(aucs.mean()) if len(aucs) else float("nan"),
        "auroc_sem": float(aucs.std(ddof=1) / np.sqrt(len(aucs))) if len(aucs) > 1 else 0.0,
        "cohen_dz": dz,
        "snr_over_sme": snr_over_sme,
        "snr_over_sme_boot1000": snr_over_sme_boot,
        "r_sb_oddeven": rsb_oe,
        "r_sb_chronological": rsb_ch,
        "r_sb_random_med": float(np.median(rsb_rand_list)) if rsb_rand_list else float("nan"),
        "power_n12": pow_n12,
        "r_vs_kappenman_cleaned_erp": spec_r,
        "p_vs_kappenman_cleaned_erp": spec_p,
        "partial_r_vs_kappenman_cleaned_erp": part_r,
        "partial_p_vs_kappenman_cleaned_erp": part_p,
        "per_subject_diff": per_sub_diff,
        "per_subject_auroc": per_sub_auc,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", nargs="+", default=list(ERP_CORE_CANONICAL.keys()))
    parser.add_argument("--max-subjects", type=int, default=None)
    parser.add_argument("--data-root", type=Path, default=Path(os.environ.get("EEGF_DATA_ROOT", str(ERP_CORE_ROOT))))
    parser.add_argument("--out", type=Path, default=OUT_PATH)
    args = parser.parse_args()
    out_path = args.out

    t_all = time.perf_counter()
    device = get_device()
    print(f"=== Kappenman-2021 Gold-Standard 7-Task ERP CORE Audit (device={device}) ===", flush=True)

    subs = list(range(1, args.max_subjects + 1)) if args.max_subjects else None
    n8_set = {f"sub-{i:03d}" for i in NEURALBENCH_TEST_SUBJECTS}
    results: dict[str, Any] = {"device": str(device), "tasks": {}}

    for task in args.tasks:
        t0 = time.perf_counter()
        print(f"\n[{task}] Loading raw BIDS + applying Kappenman-2021 FastICA (256 Hz) & artifact rejection...", flush=True)
        recs_raw = load_erpcore_task(task, subjects=subs, data_root=args.data_root, guard_railed_channels=True)
        # Skip ERN sub-005 (only 2 error trials) matching ERP CORE benchmark
        if task == "ERN":
            recs_raw = [r for r in recs_raw if (r.labels == 1).sum() >= 8]

        # 1. Raw Univariate ERP (all trials, uncleaned)
        h_raw = extract_erpcore_human_epochs(recs_raw, task)
        raw_sc = h_raw["scalar"].ravel().astype(np.float64)
        raw_diff_sign = 1.0 if raw_sc[h_raw["y"] == 1].mean() >= raw_sc[h_raw["y"] == 0].mean() else -1.0
        raw_sc = raw_sc * raw_diff_sign

        # 2. Kappenman-2021 FastICA + moving-window artifact rejection
        t_ica0 = time.perf_counter()
        recs_ica_all, recs_ica_kept, keep_mask, sub_confounds, clean_audit = apply_kappenman_ica_and_rejection(
            recs_raw, task, args.data_root
        )
        t_ica = time.perf_counter() - t_ica0
        clean_audit["ica_and_rejection_s"] = round(t_ica, 1)
        print(
            f"  [{task}] ICA removed avg {clean_audit['mean_ica_ocular_comps_removed']:.2f} comps; "
            f"retained {clean_audit['mean_trials_retained_pct']:.1f}% "
            f"({clean_audit['n_trials_retained']}/{clean_audit['n_trials_total']}) trials in {t_ica:.1f}s",
            flush=True,
        )

        h_clean = extract_erpcore_human_epochs(recs_ica_all, task)
        y_all = h_clean["y"]
        s_all = h_clean["subject_ids"]
        assert len(y_all) == len(keep_mask), f"Alignment mismatch: {len(y_all)} vs {len(keep_mask)}"
        km = keep_mask

        y_c = y_all[km]
        s_c = s_all[km]
        ep200_c = h_clean["epochs_200"][km]
        ep50_c = h_clean["epochs_50"][km].reshape(int(km.sum()), -1)
        roi_bins_c = h_clean["roi"][km]

        # Kappenman Cleaned Univariate ERP (anchor for construct specificity!)
        kap_uni = h_clean["scalar"].ravel().astype(np.float64)[km] * raw_diff_sign
        kap_uni_stats = _psychometric_battery(kap_uni, y_c, s_c, is_anchor=True)
        anchor_diffs = kap_uni_stats["per_subject_diff"]

        # Raw Univariate ERP
        raw_uni_stats = _psychometric_battery(
            raw_sc, h_raw["y"], h_raw["subject_ids"], anchor_sub_diffs=anchor_diffs, sub_confounds=sub_confounds
        )

        # Kappenman Cleaned Spatial-ROI ERP (0 ML params)
        roi_sc = _compute_roi_scalar(ep200_c, h_clean["ch_names"], h_clean["times_200"], task)
        roi_sign = 1.0 if roi_sc[y_c == 1].mean() >= roi_sc[y_c == 0].mean() else -1.0
        kap_roi_stats = _psychometric_battery(
            roi_sc * roi_sign, y_c, s_c, anchor_sub_diffs=anchor_diffs, sub_confounds=sub_confounds
        )

        # Kappenman Cleaned Multi-Bin ROI LDA (canonical electrodes x latency bins, cross)
        sc_roibin_c = _cv_scores_lda(roi_bins_c, y_c, s_c, mode="cross_subject")
        roibin_c_stats = _psychometric_battery(
            sc_roibin_c, y_c, s_c, anchor_sub_diffs=anchor_diffs, sub_confounds=sub_confounds
        )

        # Kappenman Cleaned Canonical MVPA (Within & Cross)
        sc_mvpa_w = _cv_scores_lda(ep50_c, y_c, s_c, mode="within_subject")
        sc_mvpa_c = _cv_scores_lda(ep50_c, y_c, s_c, mode="cross_subject")
        mvpa_w_stats = _psychometric_battery(
            sc_mvpa_w, y_c, s_c, anchor_sub_diffs=anchor_diffs, sub_confounds=sub_confounds
        )
        mvpa_c_stats = _psychometric_battery(
            sc_mvpa_c, y_c, s_c, anchor_sub_diffs=anchor_diffs, sub_confounds=sub_confounds
        )

        # Kappenman Cleaned Recentered xDAWN Riemannian (Within & Cross)
        t_xd0 = time.perf_counter()
        sc_xd_w = _cv_scores_rec_xdawn(ep200_c, y_c, s_c, mode="within_subject")
        sc_xd_c = _cv_scores_rec_xdawn(ep200_c, y_c, s_c, mode="cross_subject")
        xd_w_stats = _psychometric_battery(
            sc_xd_w, y_c, s_c, anchor_sub_diffs=anchor_diffs, sub_confounds=sub_confounds
        )
        xd_c_stats = _psychometric_battery(
            sc_xd_c, y_c, s_c, anchor_sub_diffs=anchor_diffs, sub_confounds=sub_confounds
        )
        print(f"  [{task}] Classical human & Riemannian pipelines done in {time.perf_counter()-t_xd0:.1f}s (xDAWN)", flush=True)

        task_out: dict[str, Any] = {
            "cleaning_audit": clean_audit,
            "polarity_signs": {"univariate_sign": raw_diff_sign, "spatial_roi_sign": roi_sign},
            "estimators": {
                "Raw_Univariate_ERP": raw_uni_stats,
                "Kappenman_Cleaned_Univariate_ERP": kap_uni_stats,
                "Kappenman_Cleaned_ROI_ERP": kap_roi_stats,
                "Kappenman_Cleaned_MultiBin_ROI_Cross": roibin_c_stats,
                "Kappenman_Cleaned_MVPA_Within": mvpa_w_stats,
                "Kappenman_Cleaned_MVPA_Cross": mvpa_c_stats,
                "Kappenman_Cleaned_RecXDAWN_Within": xd_w_stats,
                "Kappenman_Cleaned_RecXDAWN_Cross": xd_c_stats,
            },
        }

        # 3. Frozen Foundation Models on the EXACT SAME ICA-cleaned & artifact-rejected trials
        cfg = ERP_CORE_CANONICAL[task]
        tmin, dur = float(cfg["fm_tmin"]), float(cfg["fm_duration"])
        for fm_key, fm_label in (
            ("ub_base", "Universal_Brain_Cleaned_Cross"),
            ("reve_large", "REVE_Large_Cleaned_Cross"),
            ("mind_eeg_large", "MINDEEG_Large_Cleaned_Cross"),
        ):
            t_fm0 = time.perf_counter()
            print(f"  [{task}] Extracting {fm_key} on {len(y_c)} ICA-cleaned retained trials...", flush=True)
            f_fm = extract_fm_features(recs_ica_kept, fm_key, tmin=tmin, duration=dur, batch_size=32)
            X_fm_c = f_fm["X_struct"]
            y_fm_c = f_fm["y"]
            s_fm_c = f_fm["subject_ids"]
            assert len(y_fm_c) == len(y_c) and np.array_equal(y_fm_c, y_c), (
                f"FM trial mismatch on {task} {fm_key}: {len(y_fm_c)} vs {len(y_c)}"
            )

            sc_fm = _cv_scores_logreg_nested_gpu(X_fm_c, y_fm_c, s_fm_c, device)
            task_out["estimators"][fm_label] = _psychometric_battery(
                sc_fm, y_fm_c, s_fm_c, anchor_sub_diffs=anchor_diffs, sub_confounds=sub_confounds
            )
            if fm_key == "ub_base" and task in ("N170", "ERN", "LRP", "MMN", "N400") and args.max_subjects is None:
                sc_fm_n8 = _cv_scores_logreg_nested_gpu(X_fm_c, y_fm_c, s_fm_c, device, holdout_subs=n8_set)
                task_out["estimators"]["Universal_Brain_Cleaned_HoldoutN8"] = _psychometric_battery(
                    sc_fm_n8, y_fm_c, s_fm_c, anchor_sub_diffs=anchor_diffs, sub_confounds=sub_confounds
                )
            print(
                f"    [{task}] {fm_label} done in {time.perf_counter()-t_fm0:.1f}s "
                f"(AUC={task_out['estimators'][fm_label]['auroc_mean']:.3f}, "
                f"partR={task_out['estimators'][fm_label]['partial_r_vs_kappenman_cleaned_erp']:+.3f})",
                flush=True,
            )
            del f_fm, X_fm_c
            _free_mem()

        # Print compact comparison table for this task
        print(f"  === {task} Summary (Elapsed {time.perf_counter()-t0:.1f}s) ===", flush=True)
        for ename, est in task_out["estimators"].items():
            p10 = est["power_n12"].get("K10", float("nan"))
            p20 = est["power_n12"].get("K20", float("nan"))
            print(
                f"    {ename:38s} | AUC={est['auroc_mean']:.3f} | dz={est['cohen_dz']:.2f} | "
                f"SNR/SME={est['snr_over_sme']:.2f} | rSB_oe/ch={est['r_sb_oddeven']:.2f}/{est['r_sb_chronological']:.2f} | "
                f"Pow10/20={p10:.0f}/{p20:.0f}% | r/pr={est['r_vs_kappenman_cleaned_erp']:+.3f}/{est['partial_r_vs_kappenman_cleaned_erp']:+.3f}",
                flush=True,
            )

        results["tasks"][task] = task_out
        _save_json(out_path, results)
        del recs_raw, recs_ica_all, recs_ica_kept, h_raw, h_clean
        _free_mem()

    results["total_elapsed_s"] = round(time.perf_counter() - t_all, 2)
    _save_json(out_path, results)
    print(f"\nSaved complete Kappenman-2021 gold audit to {out_path} in {results['total_elapsed_s']} s!", flush=True)


if __name__ == "__main__":
    main()
