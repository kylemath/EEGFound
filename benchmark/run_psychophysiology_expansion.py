"""Psychophysiology journal expansion suite (zero-leakage, idempotent per-part checkpointing).

Runs four high-leverage domain experiments on cached multi-subject data:
  Part A: 2x2x2 Preprocessing Factorial (Baseline x Low-Pass 30/75 Hz x RobustScaler)
          on full N=40 ERP CORE P3 (8,000 trials) and N=16 N170.
  Part B: N=30 PhysioNet EEGBCI Motor Imagery 21-ch Sensorimotor Strip Controls:
          Broadband Filter-Bank Riemannian (0.3-75 Hz) + Matched MVPA+PSD +
          Surface Laplacian (CSD) before classical & FM decoders (CBraMod, LUNA, UB, REVE).
  Part C: Full N=40 ERP CORE P3 Psychometrics, Statistical Power, Equivalence (TOST/FDR/BF01),
          Convergent & Discriminant Validity (partial r controlling for VEOG, alpha, RMS),
          Single-Trial RT Coupling, and Real Physiological Fast-vs-Slow RT Latency Tracking.
  Part D: Full N=40 ERP CORE P3 Temporal Generalization Matrix (TGM, 25 ms steps) and
          30-Channel Scalp Attribution Topomaps (Classical MVPA vs. UB-Base vs. REVE-Large).

Saves incrementally to /Users/fulkanjou/EEGFound/results/psychophysiology_expansion.json.
"""

from __future__ import annotations

import copy
import gc
import json
import math
import time
from pathlib import Path
from typing import Any

import mne
import numpy as np
import pandas as pd
import torch
from pyriemann.estimation import Covariances
from pyriemann.tangentspace import TangentSpace
from scipy import integrate, stats
from scipy.signal import butter, filtfilt
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.preprocessing import RobustScaler, StandardScaler

from .baselines import (
    _exact_l2_logreg_fit_predict,
    _shrinkage_lda_fit_predict,
    evaluate_csp_lda,
    evaluate_feature_matrix,
    evaluate_xdawn_riemannian,
    extract_bandpower_features,
    extract_erpcore_human_epochs,
)
from .eeg_data import ERP_CORE_CANONICAL, ERP_CORE_ROOT, SubjectRecording, load_eegbci_motor_imagery, load_erpcore_task
from .foundation_models import FM_SPECS, _preprocess_recording_for_spec, extract_fm_features

RESULTS_DIR = Path("/Users/fulkanjou/EEGFound/results")
CACHE_DIR = RESULTS_DIR / "cache"
OUT_PATH = RESULTS_DIR / "psychophysiology_expansion.json"

SENSORIMOTOR_21 = {
    "FC5", "FC3", "FC1", "FCz", "FC2", "FC4", "FC6",
    "C5", "C3", "C1", "Cz", "C2", "C4", "C6",
    "CP5", "CP3", "CP1", "CPz", "CP2", "CP4", "CP6",
}


def _save_json(data: dict[str, Any]) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(data, indent=2))


def _load_json() -> dict[str, Any]:
    if OUT_PATH.exists():
        return json.loads(OUT_PATH.read_text())
    return {}


def _clear_mps() -> None:
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


# ---------------------------------------------------------------------------
# Statistical helpers: TOST, Bootstrap CI, FDR, JZS Bayes Factor (BF01)
# ---------------------------------------------------------------------------

def jzs_bf01_paired(diffs: np.ndarray, r_scale: float = 0.70710678) -> float:
    """Exact Rouder et al. (2009) one-sample/paired JZS Bayes Factor BF_01 (evidence for null)."""
    diffs = np.asarray(diffs, dtype=np.float64)
    n = len(diffs)
    sd = float(np.std(diffs, ddof=1))
    if n < 3 or sd < 1e-12:
        return 1.0
    t_val = float(np.mean(diffs) / (sd / math.sqrt(n)))
    df = n - 1
    num = (1.0 + (t_val ** 2) / df) ** (-(df + 1) / 2.0)

    def _integrand(g: float) -> float:
        a = (1.0 + n * g) ** (-0.5)
        b = (1.0 + (t_val ** 2) / ((1.0 + n * g) * df)) ** (-(df + 1) / 2.0)
        prior = (r_scale / math.sqrt(2.0 * math.pi)) * (g ** (-1.5)) * math.exp(-(r_scale ** 2) / (2.0 * g))
        return a * b * prior

    den, _ = integrate.quad(_integrand, 1e-12, np.inf, limit=200)
    if den <= 0:
        return 1.0
    return float(num / den)


def paired_full_stats(
    a_dict: dict[str, float],
    b_dict: dict[str, float],
    tost_bound: float = 0.02,
    n_boot: int = 5000,
    seed: int = 42,
) -> dict[str, float]:
    """Comprehensive paired stats for A - B across shared subjects."""
    keys = sorted(set(a_dict.keys()) & set(b_dict.keys()))
    a = np.array([a_dict[k] for k in keys], dtype=np.float64)
    b = np.array([b_dict[k] for k in keys], dtype=np.float64)
    d = a - b
    n = len(d)
    mean_d = float(np.mean(d))
    sd_d = float(np.std(d, ddof=1))
    se_d = sd_d / math.sqrt(n)
    dz = mean_d / (sd_d + 1e-12)

    t_stat, p_t = stats.ttest_rel(a, b)
    try:
        _, p_w = stats.wilcoxon(d)
    except ValueError:
        p_w = 1.0

    # TOST equivalence test against [-tost_bound, +tost_bound]
    df = n - 1
    t_low = (mean_d - (-tost_bound)) / (se_d + 1e-12)
    t_high = (mean_d - tost_bound) / (se_d + 1e-12)
    p_low = float(1.0 - stats.t.cdf(t_low, df))
    p_high = float(stats.t.cdf(t_high, df))
    p_tost = max(p_low, p_high)

    # 95% subject-bootstrap CI
    rng = np.random.default_rng(seed)
    boot_means = rng.choice(d, size=(n_boot, n), replace=True).mean(axis=1)
    ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])

    bf01 = jzs_bf01_paired(d)

    return {
        "n": int(n),
        "mean_a": float(np.mean(a)),
        "mean_b": float(np.mean(b)),
        "diff_mean": mean_d,
        "diff_sd": sd_d,
        "dz": float(dz),
        "ci95_low": float(ci_low),
        "ci95_high": float(ci_high),
        "t_stat": float(t_stat),
        "p_t": float(p_t),
        "p_wilcoxon": float(p_w),
        "tost_bound": float(tost_bound),
        "p_tost": float(p_tost),
        "equivalent_at_005": bool(p_tost < 0.05),
        "bf01": float(bf01),
    }


def bh_fdr(p_vals: list[float]) -> list[float]:
    """Benjamini-Hochberg FDR-adjusted q-values."""
    m = len(p_vals)
    order = np.argsort(p_vals)
    q = np.empty(m, dtype=np.float64)
    prev = 1.0
    for rank in range(m - 1, -1, -1):
        idx = order[rank]
        val = min(prev, p_vals[idx] * m / (rank + 1))
        q[idx] = val
        prev = val
    return [float(x) for x in q]


def _partial_corr(x: np.ndarray, y: np.ndarray, covs: np.ndarray) -> tuple[float, float]:
    """Partial Pearson r between x and y controlling for matrix covs (n, k)."""
    X_design = np.column_stack([np.ones(len(x)), covs])
    bx, _, _, _ = np.linalg.lstsq(X_design, x, rcond=None)
    by, _, _, _ = np.linalg.lstsq(X_design, y, rcond=None)
    rx = x - X_design @ bx
    ry = y - X_design @ by
    r, _ = stats.pearsonr(rx, ry)
    df = len(x) - covs.shape[1] - 2
    t_val = r * math.sqrt(max(df, 1) / max(1.0 - r * r, 1e-12))
    p_val = float(2.0 * (1.0 - stats.t.cdf(abs(t_val), max(df, 1))))
    return float(r), p_val


# ---------------------------------------------------------------------------
# PART A: 2x2x2 Preprocessing Factorial (Baseline x Low-Pass x RobustScaler)
# ---------------------------------------------------------------------------

def _extract_factorial_features(
    recs: list[SubjectRecording],
    task: str,
    baseline_on: bool,
    h_freq: float,
    robust_scaler_on: bool,
    sfreq_target: float = 200.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract matched 50 Hz waveform + 6-band Welch PSD under exact 2x2x2 cell settings."""
    cfg = ERP_CORE_CANONICAL[task]
    Xl, yl, sl = [], [], []

    for r in recs:
        raw = r.raw_eeg.copy()
        if abs(raw.info["sfreq"] - sfreq_target) > 0.5:
            raw.resample(sfreq_target, verbose=False)
        raw.filter(0.1, h_freq, fir_design="firwin", verbose=False)
        if h_freq >= 60.0:
            raw.notch_filter([60.0], verbose=False)

        # Canonical reference for ERP CORE (mastoids P9/P10 for P3, average for N170)
        if cfg["ref"] == "average":
            raw.set_eeg_reference("average", projection=False, verbose=False)
        elif isinstance(cfg["ref"], list):
            avail = [c for c in cfg["ref"] if c in raw.ch_names]
            if avail:
                raw.set_eeg_reference(avail, projection=False, verbose=False)

        data = raw.get_data()  # (C, T)
        if robust_scaler_on:
            data = RobustScaler().fit_transform(data.T).T
            data = np.clip(data, -20.0, 20.0)

        sf = raw.info["sfreq"]
        n_samp = int(round(1.0 * sf))  # 0..1.0 s window (exact FM window)
        n_base = int(round(0.2 * sf))  # -0.2..0.0 s pre-stimulus baseline
        T_total = data.shape[1]

        sub_X, sub_y = [], []
        for t_ev, lab in zip(r.event_times_s, r.labels):
            i0 = int(round(t_ev * sf))
            if i0 - n_base < 0 or i0 + n_samp > T_total:
                continue
            ep = data[:, i0 : i0 + n_samp].copy()
            if baseline_on:
                bmean = data[:, i0 - n_base : i0].mean(axis=1, keepdims=True)
                ep -= bmean
            sub_X.append(ep.astype(np.float32))
            sub_y.append(int(lab))

        if sub_X:
            Xarr = np.stack(sub_X, axis=0)
            # 50 Hz waveform (4-sample average from 200 Hz -> 50 bins) + 6-band PSD
            nb = Xarr.shape[-1] // 4
            X50 = Xarr[:, :, : nb * 4].reshape(len(sub_y), Xarr.shape[1], nb, 4).mean(-1).reshape(len(sub_y), -1)
            Xpsd = extract_bandpower_features(Xarr, sfreq=sf)
            Xl.append(np.concatenate([X50, Xpsd], axis=1).astype(np.float32))
            yl.append(np.asarray(sub_y, dtype=np.int64))
            sl.append(np.full(len(sub_y), r.subject_id, dtype=object))

    return np.concatenate(Xl, axis=0), np.concatenate(yl, axis=0), np.concatenate(sl, axis=0)


def run_partA_factorial_2x2x2() -> dict[str, Any]:
    print("\n" + "=" * 72 + "\nPART A: 2x2x2 PREPROCESSING FACTORIAL (P3 N=40 & N170 N=16)\n" + "=" * 72)
    out: dict[str, Any] = {}

    for task, sub_list in [("P3", list(range(1, 41))), ("N170", list(range(1, 17)))]:
        recs = load_erpcore_task(task, subjects=sub_list)
        cells: dict[str, Any] = {}
        print(f"\n--- {task} (N={len(recs)} subjects) ---")

        for base_on in [False, True]:
            for h_freq in [30.0, 75.0]:
                for rob_on in [False, True]:
                    tag = f"Base{'1' if base_on else '0'}_LP{int(h_freq)}_Rob{'1' if rob_on else '0'}"
                    t0 = time.perf_counter()
                    X, y, s = _extract_factorial_features(recs, task, base_on, h_freq, rob_on)
                    rc = evaluate_feature_matrix(X, y, s, mode="cross_subject")
                    rw = evaluate_feature_matrix(X, y, s, mode="within_subject")
                    cells[tag] = {
                        "baseline_on": base_on,
                        "h_freq": h_freq,
                        "robust_scaler_on": rob_on,
                        "cross_auroc": rc["auroc_mean"],
                        "cross_std": rc["auroc_std"],
                        "cross_per_sub": rc["per_subject_auroc"],
                        "within_auroc": rw["auroc_mean"],
                        "within_std": rw["auroc_std"],
                        "within_per_sub": rw["per_subject_auroc"],
                        "elapsed_s": time.perf_counter() - t0,
                    }
                    print(f"  [{tag}] Within={rw['auroc_mean']:.4f} | Cross={rc['auroc_mean']:.4f} ({cells[tag]['elapsed_s']:.1f}s)")

        # Compute exact factorial main effects & two-way interactions
        def _mean_where(metric: str, **conds: Any) -> float:
            vals = [v[metric] for v in cells.values() if all(v[k] == val for k, val in conds.items())]
            return float(np.mean(vals))

        main_cross = {
            "baseline_corr": _mean_where("cross_auroc", baseline_on=True) - _mean_where("cross_auroc", baseline_on=False),
            "lowpass_75_vs_30": _mean_where("cross_auroc", h_freq=75.0) - _mean_where("cross_auroc", h_freq=30.0),
            "robust_scaler": _mean_where("cross_auroc", robust_scaler_on=True) - _mean_where("cross_auroc", robust_scaler_on=False),
        }
        main_within = {
            "baseline_corr": _mean_where("within_auroc", baseline_on=True) - _mean_where("within_auroc", baseline_on=False),
            "lowpass_75_vs_30": _mean_where("within_auroc", h_freq=75.0) - _mean_where("within_auroc", h_freq=30.0),
            "robust_scaler": _mean_where("within_auroc", robust_scaler_on=True) - _mean_where("within_auroc", robust_scaler_on=False),
        }
        # Paired subject-level t-tests for each main effect (averaging each subject's 4 cells on vs 4 cells off)
        subs = sorted(next(iter(cells.values()))["cross_per_sub"].keys())
        main_stats: dict[str, Any] = {}
        for mode_name, pkey in [("cross", "cross_per_sub"), ("within", "within_per_sub")]:
            main_stats[mode_name] = {}
            for fname, fkey, on_v, off_v in [
                ("baseline_corr", "baseline_on", True, False),
                ("lowpass_75_vs_30", "h_freq", 75.0, 30.0),
                ("robust_scaler", "robust_scaler_on", True, False),
            ]:
                a_sub = {sb: float(np.mean([c[pkey][sb] for c in cells.values() if c[fkey] == on_v])) for sb in subs}
                b_sub = {sb: float(np.mean([c[pkey][sb] for c in cells.values() if c[fkey] == off_v])) for sb in subs}
                main_stats[mode_name][fname] = paired_full_stats(a_sub, b_sub, tost_bound=0.01)

        out[f"{task}_{len(recs)}sub"] = {
            "n_subjects": len(recs),
            "cells": cells,
            "main_effects_cross": main_cross,
            "main_effects_within": main_within,
            "main_effect_stats": main_stats,
            "best_cross_auroc": max(c["cross_auroc"] for c in cells.values()),
            "best_within_auroc": max(c["within_auroc"] for c in cells.values()),
        }
        print(f"  >> {task} Main Effects Cross:  { {k: round(v, 4) for k, v in main_cross.items()} }")
        print(f"  >> {task} Main Effects Within: { {k: round(v, 4) for k, v in main_within.items()} }")

    return out


# ---------------------------------------------------------------------------
# PART B: N=30 EEGBCI Motor-Strip Dissection (Filter-Bank Riemann + CSD)
# ---------------------------------------------------------------------------

def _make_sensorimotor_recs(recs: list[SubjectRecording], apply_csd: bool = False) -> list[SubjectRecording]:
    """Optionally apply Surface Laplacian CSD on full 64-ch montage, then restrict to 21 sensorimotor channels."""
    out: list[SubjectRecording] = []
    for r in recs:
        raw = r.raw_eeg.copy()
        orig_names = list(r.ch_names)
        if apply_csd:
            # Compute CSD on full 64-ch cap FIRST (accurate spherical spline!) before cropping to 21 motor channels
            raw_csd = mne.preprocessing.compute_current_source_density(raw, verbose=False)
            # Wrap CSD array into a clean 'eeg'-typed RawArray so downstream MNE filters & FM pipelines handle it seamlessly
            info_eeg = mne.create_info(ch_names=list(raw_csd.ch_names), sfreq=raw_csd.info["sfreq"], ch_types="eeg")
            raw = mne.io.RawArray(raw_csd.get_data(), info_eeg, verbose=False)
        keep = [c for c in raw.ch_names if c in SENSORIMOTOR_21]
        if len(keep) < 15:
            continue
        raw.pick(keep)
        pos = np.asarray([r.mni_pos[orig_names.index(c)] for c in raw.ch_names], dtype=np.float32)
        out.append(
            SubjectRecording(
                subject_id=r.subject_id,
                subject_num=r.subject_num,
                raw_eeg=raw,
                event_times_s=r.event_times_s.copy(),
                labels=r.labels.copy(),
                ch_names=list(raw.ch_names),
                mni_pos=pos,
                meta=dict(r.meta),
            )
        )
    return out


def _evaluate_filterbank_riemannian(
    recs: list[SubjectRecording],
    tmin: float = 0.0,
    duration: float = 4.0,
    sfreq: float = 160.0,
    bands: tuple[tuple[float, float], ...] = (
        (0.5, 4.0),
        (4.0, 8.0),
        (8.0, 13.0),
        (13.0, 30.0),
        (30.0, 75.0),
    ),
) -> dict[str, Any]:
    """Zero-pretraining Broadband Filter-Bank Covariance + Riemannian Tangent Space + L2 LR (strictly fold-nested)."""
    # Extract epochs at 160 Hz (0.3-75 Hz)
    Xl, yl, sl = [], [], []
    n_samp = int(round(duration * sfreq))
    for r in recs:
        raw = r.raw_eeg.copy()
        if abs(raw.info["sfreq"] - sfreq) > 0.5:
            raw.resample(sfreq, verbose=False)
        data = raw.get_data()
        # Robust per-recording scaling to match broadband FM scaling
        data = RobustScaler().fit_transform(data.T).T
        data = np.clip(data, -20.0, 20.0)
        sub_X, sub_y = [], []
        for t_ev, lab in zip(r.event_times_s, r.labels):
            i0 = int(round((t_ev + tmin) * sfreq))
            if i0 < 0 or i0 + n_samp > data.shape[1]:
                continue
            sub_X.append(data[:, i0 : i0 + n_samp].astype(np.float64))
            sub_y.append(int(lab))
        if sub_X:
            Xl.append(np.stack(sub_X, axis=0))
            yl.append(np.asarray(sub_y, dtype=np.int64))
            sl.append(np.full(len(sub_y), r.subject_id, dtype=object))

    X_all = np.concatenate(Xl, axis=0)
    y_all = np.concatenate(yl, axis=0)
    s_all = np.concatenate(sl, axis=0)

    # Precompute band-filtered trial covariance matrices (zero label leakage; each trial filtered independently)
    band_covs: list[np.ndarray] = []
    nyq = sfreq / 2.0
    for f_lo, f_hi in bands:
        b, a = butter(4, [f_lo / nyq, min(f_hi / nyq, 0.99)], btype="band")
        Xf = filtfilt(b, a, X_all, axis=-1)
        cov = Covariances(estimator="oas").transform(Xf)
        band_covs.append(cov)

    def _run_cv(mode: str) -> dict[str, Any]:
        if mode == "cross_subject":
            gkf = GroupKFold(n_splits=5)
            probs = np.zeros(len(y_all), dtype=np.float64)
            for tr, te in gkf.split(X_all, y_all, s_all):
                Z_tr_list, Z_te_list = [], []
                for cov in band_covs:
                    ts = TangentSpace(metric="riemann")
                    Z_tr_list.append(ts.fit_transform(cov[tr]))
                    Z_te_list.append(ts.transform(cov[te]))
                Z_tr = np.concatenate(Z_tr_list, axis=1)
                Z_te = np.concatenate(Z_te_list, axis=1)
                probs[te], _ = _exact_l2_logreg_fit_predict(Z_tr, y_all[tr], Z_te)
            per_sub = {}
            for sb in np.unique(s_all):
                m = s_all == sb
                if len(np.unique(y_all[m])) == 2:
                    per_sub[str(sb)] = float(roc_auc_score(y_all[m], probs[m]))
            return {"auroc_mean": float(np.mean(list(per_sub.values()))), "auroc_std": float(np.std(list(per_sub.values()), ddof=1)), "per_subject_auroc": per_sub}
        else:
            per_sub = {}
            for sb in np.unique(s_all):
                m = np.where(s_all == sb)[0]
                ys = y_all[m]
                if len(np.unique(ys)) < 2 or min(np.bincount(ys)) < 5:
                    continue
                skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
                ps = np.zeros(len(m), dtype=np.float64)
                for tr_l, te_l in skf.split(m, ys):
                    tr_g, te_g = m[tr_l], m[te_l]
                    Z_tr_list, Z_te_list = [], []
                    for cov in band_covs:
                        ts = TangentSpace(metric="riemann")
                        Z_tr_list.append(ts.fit_transform(cov[tr_g]))
                        Z_te_list.append(ts.transform(cov[te_g]))
                    ps[te_l], _ = _exact_l2_logreg_fit_predict(np.concatenate(Z_tr_list, 1), y_all[tr_g], np.concatenate(Z_te_list, 1))
                per_sub[str(sb)] = float(roc_auc_score(ys, ps))
            return {"auroc_mean": float(np.mean(list(per_sub.values()))), "auroc_std": float(np.std(list(per_sub.values()), ddof=1)), "per_subject_auroc": per_sub}

    return {"cross": _run_cv("cross_subject"), "within": _run_cv("within_subject")}


def _evaluate_broadband_mvpa_psd(recs: list[SubjectRecording], duration: float = 4.0) -> dict[str, Any]:
    Xl, yl, sl = [], [], []
    for r in recs:
        Xs, ys, _ = _preprocess_recording_for_spec(r, FM_SPECS["ub_base"], tmin=0.0, duration=duration)
        if len(ys) == 0:
            continue
        # 25 Hz coarse waveform (8-sample bins from 200 Hz -> 100 bins over 4 s) + 6-band PSD
        nb = Xs.shape[-1] // 8
        X25 = Xs[:, :, : nb * 8].reshape(len(ys), Xs.shape[1], nb, 8).mean(-1).reshape(len(ys), -1)
        Xpsd = extract_bandpower_features(Xs, sfreq=200.0)
        Xl.append(np.concatenate([X25, Xpsd], axis=1).astype(np.float32))
        yl.append(ys)
        sl.append(np.full(len(ys), r.subject_id, dtype=object))
    X = np.concatenate(Xl, 0); y = np.concatenate(yl, 0); s = np.concatenate(sl, 0)
    return {
        "cross": evaluate_feature_matrix(X, y, s, mode="cross_subject"),
        "within": evaluate_feature_matrix(X, y, s, mode="within_subject"),
    }


def run_partB_eegbci_motor_strip_controls() -> dict[str, Any]:
    print("\n" + "=" * 72 + "\nPART B: N=30 EEGBCI 21-CH MOTOR STRIP (FILTER-BANK RIEMANN + CSD)\n" + "=" * 72)
    recs_full = load_eegbci_motor_imagery(max_subjects=30)
    print(f"Loaded {len(recs_full)} EEGBCI subjects.")

    recs_m21 = _make_sensorimotor_recs(recs_full, apply_csd=False)
    recs_m21_csd = _make_sensorimotor_recs(recs_full, apply_csd=True)

    out: dict[str, Any] = {"n_subjects": len(recs_m21), "motor21_broadband": {}, "motor21_csd": {}}

    # 1. Classical baselines on 21-ch motor strip (Broadband Raw & CSD)
    for cond_name, rlist in [("motor21_broadband", recs_m21), ("motor21_csd", recs_m21_csd)]:
        print(f"\n--- {cond_name} ---")
        # CSP+LDA (8-30 Hz)
        Xc_l, yc_l, sc_l = [], [], []
        for r in rlist:
            raw = r.raw_eeg.copy().filter(8.0, 30.0, verbose=False)
            sf = raw.info["sfreq"]
            n_samp = int(round(4.0 * sf))
            data = raw.get_data()
            sx, sy = [], []
            for t_ev, lab in zip(r.event_times_s, r.labels):
                i0 = int(round(t_ev * sf))
                if i0 >= 0 and i0 + n_samp <= data.shape[1]:
                    sx.append(data[:, i0 : i0 + n_samp])
                    sy.append(int(lab))
            if sx:
                Xc_l.append(np.stack(sx, 0)); yc_l.append(np.asarray(sy)); sc_l.append(np.full(len(sy), r.subject_id, dtype=object))
        Xc = np.concatenate(Xc_l, 0); yc = np.concatenate(yc_l, 0); sc = np.concatenate(sc_l, 0)
        csp_c = evaluate_csp_lda(Xc, yc, sc, mode="cross_subject")
        csp_w = evaluate_csp_lda(Xc, yc, sc, mode="within_subject")
        out[cond_name]["CSP_LDA_8_30Hz"] = {"cross": csp_c["auroc_mean"], "within": csp_w["auroc_mean"], "cross_per_sub": csp_c["per_subject_auroc"]}
        print(f"  CSP+LDA (8-30 Hz)         : Cross={csp_c['auroc_mean']:.4f} | Within={csp_w['auroc_mean']:.4f}")

        # Broadband Filter-Bank Riemannian (0.5-75 Hz)
        fbr = _evaluate_filterbank_riemannian(rlist, duration=4.0)
        out[cond_name]["FilterBank_Riemann_Broadband"] = {
            "cross": fbr["cross"]["auroc_mean"],
            "within": fbr["within"]["auroc_mean"],
            "cross_per_sub": fbr["cross"]["per_subject_auroc"],
        }
        print(f"  FilterBank Riemann (0.5-75): Cross={fbr['cross']['auroc_mean']:.4f} | Within={fbr['within']['auroc_mean']:.4f}")

        # Matched Broadband MVPA+PSD
        mpsd = _evaluate_broadband_mvpa_psd(rlist, duration=4.0)
        out[cond_name]["Matched_MVPA_PSD_Broadband"] = {
            "cross": mpsd["cross"]["auroc_mean"],
            "within": mpsd["within"]["auroc_mean"],
            "cross_per_sub": mpsd["cross"]["per_subject_auroc"],
        }
        print(f"  Matched MVPA+PSD (0.1-75) : Cross={mpsd['cross']['auroc_mean']:.4f} | Within={mpsd['within']['auroc_mean']:.4f}")

        # FMs on exact same 21-ch strip (note: for CSD, raw values are V/m^2 ~1e-3..1e-1, so use RobustScaler for CBraMod/LaBraM on CSD so fixed 1e4 scaling doesn't overflow!)
        for mkey in ["cbramod", "luna_huge", "ub_base", "reve_large"]:
            saved_spec = copy.deepcopy(FM_SPECS[mkey])
            if cond_name == "motor21_csd" and FM_SPECS[mkey]["scaler"] == "scale_100uv":
                # CSD units are V/m^2, not Volts; per-recording RobustScaler keeps CSD in-distribution for CBraMod
                FM_SPECS[mkey]["scaler"] = "robust"
                FM_SPECS[mkey]["clamp"] = 20.0
            fres = extract_fm_features(rlist, model_key=mkey, tmin=0.0, duration=4.0, batch_size=16)
            FM_SPECS[mkey] = saved_spec
            rc = evaluate_feature_matrix(fres["X_struct"], fres["y"], fres["subject_ids"], mode="cross_subject")
            rw = evaluate_feature_matrix(fres["X_struct"], fres["y"], fres["subject_ids"], mode="within_subject")
            out[cond_name][f"FM_{mkey}"] = {
                "cross": rc["auroc_mean"],
                "within": rw["auroc_mean"],
                "cross_per_sub": rc["per_subject_auroc"],
            }
            print(f"  FM {mkey:12s}           : Cross={rc['auroc_mean']:.4f} | Within={rw['auroc_mean']:.4f}")
            _clear_mps()

    return out


# ---------------------------------------------------------------------------
# PART C & D: Full N=40 ERP CORE P3 Psychometrics, Power, RT Coupling, TGM & Topomaps
# ---------------------------------------------------------------------------

def _extract_p3_trial_behavior_and_confounds(recs: list[SubjectRecording]) -> dict[str, np.ndarray]:
    """Extract exact single-trial RT (ms), accuracy, VEOG peak-to-peak, tonic alpha, and pre-stim RMS for all P3 trials."""
    rt_all, acc_all, veog_all, alpha_all, rms_all = [], [], [], [], []

    for r in recs:
        ev_fp = ERP_CORE_ROOT / "P3" / r.subject_id / "eeg" / f"{r.subject_id}_task-P3_events.tsv"
        df = pd.read_csv(ev_fp, sep="\t")
        stim_rows = df[df["trial_type"] == "stimulus"].reset_index(drop=True)
        resp_rows = df[df["trial_type"] == "response"].reset_index(drop=True)
        resp_onsets = resp_rows["onset"].to_numpy(dtype=np.float64)
        resp_vals = resp_rows["value"].to_numpy()

        # Match each event_time_s in r.event_times_s to the closest stimulus and next response
        sub_rt = np.full(len(r.event_times_s), np.nan, dtype=np.float64)
        sub_acc = np.zeros(len(r.event_times_s), dtype=np.int64)
        for i, t_ev in enumerate(r.event_times_s):
            idx = np.searchsorted(resp_onsets, t_ev + 0.10)  # response at least 100 ms post-stim
            if idx < len(resp_onsets):
                dt = (resp_onsets[idx] - t_ev) * 1000.0
                if 150.0 <= dt <= 1500.0:
                    sub_rt[i] = dt
                    sub_acc[i] = 1 if int(resp_vals[idx]) == 201 else 0

        # Compute pre-stimulus RMS noise and tonic alpha power (8-12 Hz) from scalp EEG + VEOG from raw BIDS file
        raw_s = r.raw_eeg.copy()
        sf = raw_s.info["sfreq"]
        data_s = raw_s.get_data()  # Volts
        n_pre = int(round(0.5 * sf))
        n_post = int(round(1.0 * sf))

        # Load VEOG bipolar directly from BIDS .set for exact ocular amplitude covariate
        set_fp = ERP_CORE_ROOT / "P3" / r.subject_id / "eeg" / f"{r.subject_id}_task-P3_eeg.set"
        raw_full = mne.io.read_raw_eeglab(str(set_fp), preload=True, verbose=False)
        raw_full.filter(0.5, 15.0, verbose=False)
        sf_f = raw_full.info["sfreq"]
        if "VEOG_lower" in raw_full.ch_names and "FP2" in raw_full.ch_names:
            veog_sig = raw_full.get_data(picks=["FP2"])[0] - raw_full.get_data(picks=["VEOG_lower"])[0]
        elif "VEOG_lower" in raw_full.ch_names and "Fp2" in raw_full.ch_names:
            veog_sig = raw_full.get_data(picks=["Fp2"])[0] - raw_full.get_data(picks=["VEOG_lower"])[0]
        else:
            veog_sig = np.zeros(raw_full.n_times)

        sub_veog, sub_alpha, sub_rms = [], [], []
        freqs = np.fft.rfftfreq(n_pre, d=1.0 / sf)
        alpha_mask = (freqs >= 8.0) & (freqs <= 12.0)

        for t_ev in r.event_times_s:
            i0 = int(round(t_ev * sf))
            if i0 - n_pre >= 0 and i0 + n_post <= data_s.shape[1]:
                pre = data_s[:, i0 - n_pre : i0]
                sub_rms.append(float(np.sqrt(np.mean(pre ** 2)) * 1e6))
                psd = np.abs(np.fft.rfft(pre, axis=-1)) ** 2
                sub_alpha.append(float(np.log10(np.mean(psd[:, alpha_mask]) + 1e-20)))
            else:
                sub_rms.append(np.nan)
                sub_alpha.append(np.nan)

            j0 = int(round(t_ev * sf_f))
            j1 = j0 + int(round(1.0 * sf_f))
            if j0 >= 0 and j1 <= len(veog_sig):
                seg = veog_sig[j0:j1] * 1e6
                sub_veog.append(float(np.max(seg) - np.min(seg)))
            else:
                sub_veog.append(np.nan)

        rt_all.append(sub_rt)
        acc_all.append(sub_acc)
        veog_all.append(np.asarray(sub_veog))
        alpha_all.append(np.asarray(sub_alpha))
        rms_all.append(np.asarray(sub_rms))

    return {
        "rt_ms": np.concatenate(rt_all),
        "acc": np.concatenate(acc_all),
        "veog_ptp_uv": np.concatenate(veog_all),
        "tonic_alpha_log": np.concatenate(alpha_all),
        "prestim_rms_uv": np.concatenate(rms_all),
    }


def _oof_decision_scores(X: np.ndarray, y: np.ndarray, subs: np.ndarray, mode: str, clf: str = "logreg") -> tuple[np.ndarray, dict[str, float]]:
    """Return strictly out-of-fold continuous decision scores (exact decision_function) + per-subject AUROC."""
    scores = np.zeros(len(y), dtype=np.float64)
    if mode == "cross_subject":
        gkf = GroupKFold(n_splits=5)
        for tr, te in gkf.split(X, y, subs):
            if clf == "lda":
                _, _, sc = _shrinkage_lda_fit_predict(X[tr], y[tr], X[te], return_scores=True)
            else:
                _, _, sc = _exact_l2_logreg_fit_predict(X[tr], y[tr], X[te], groups=subs[tr], return_scores=True)
            scores[te] = sc
    else:
        for sb in np.unique(subs):
            idx = np.where(subs == sb)[0]
            skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
            for tr_l, te_l in skf.split(idx, y[idx]):
                tr_g, te_g = idx[tr_l], idx[te_l]
                if clf == "lda":
                    _, _, sc = _shrinkage_lda_fit_predict(X[tr_g], y[tr_g], X[te_g], return_scores=True)
                else:
                    _, _, sc = _exact_l2_logreg_fit_predict(X[tr_g], y[tr_g], X[te_g], return_scores=True)
                scores[te_g] = sc

    per_sub = {}
    for sb in np.unique(subs):
        m = subs == sb
        per_sub[str(sb)] = float(roc_auc_score(y[m], scores[m]))
    return scores, per_sub


def _compute_psychometrics(
    scores: np.ndarray,
    y: np.ndarray,
    subs: np.ndarray,
    canon_scalar: np.ndarray,
    beh: dict[str, np.ndarray],
    seed: int = 42,
) -> dict[str, Any]:
    """Compute r_SB split-half reliability, Luck SME & SNR, N x K 80% power contours, convergent/discriminant validity, and RT coupling."""
    rng = np.random.default_rng(seed)
    unique_subs = sorted(np.unique(subs))
    n_subs = len(unique_subs)

    # 1. Subject-level condition effect (Target - NonTarget mean), SME (bootstrapped SE of difference), and per-subject trial pools
    sub_diff = np.zeros(n_subs)
    sub_sme = np.zeros(n_subs)
    sub_canon = np.zeros(n_subs)
    sub_veog = np.zeros(n_subs)
    sub_alpha = np.zeros(n_subs)
    sub_rms = np.zeros(n_subs)
    sub_rt_r = []
    sub_t_scores: list[np.ndarray] = []
    sub_nt_scores: list[np.ndarray] = []

    for i, sb in enumerate(unique_subs):
        m = subs == sb
        t_sc = scores[m & (y == 1)]
        nt_sc = scores[m & (y == 0)]
        sub_t_scores.append(t_sc)
        sub_nt_scores.append(nt_sc)
        sub_diff[i] = float(np.mean(t_sc) - np.mean(nt_sc))
        # Analytic SME for difference of independent trial means: sqrt(s_t^2/n_t + s_nt^2/n_nt) (Luck et al. 2021)
        sub_sme[i] = float(math.sqrt(np.var(t_sc, ddof=1) / len(t_sc) + np.var(nt_sc, ddof=1) / len(nt_sc)))
        sub_canon[i] = float(np.mean(canon_scalar[m & (y == 1)]) - np.mean(canon_scalar[m & (y == 0)]))
        sub_veog[i] = float(np.nanmean(beh["veog_ptp_uv"][m]))
        sub_alpha[i] = float(np.nanmean(beh["tonic_alpha_log"][m]))
        sub_rms[i] = float(np.nanmean(beh["prestim_rms_uv"][m]))

        # Single-trial RT Spearman correlation on Target trials (valid RTs)
        mt = m & (y == 1) & np.isfinite(beh["rt_ms"])
        if mt.sum() >= 10:
            r_val, _ = stats.spearmanr(scores[mt], beh["rt_ms"][mt])
            if np.isfinite(r_val):
                sub_rt_r.append(float(r_val))

    # 2. Split-half internal consistency (Spearman-Brown corrected r_SB over 500 random odd/even-style trial splits)
    n_splits = 500
    rsb_vals = []
    for _ in range(n_splits):
        h1 = np.zeros(n_subs)
        h2 = np.zeros(n_subs)
        for i in range(n_subs):
            tp = rng.permutation(len(sub_t_scores[i]))
            np_ = rng.permutation(len(sub_nt_scores[i]))
            ht = len(tp) // 2
            hn = len(np_) // 2
            h1[i] = np.mean(sub_t_scores[i][tp[:ht]]) - np.mean(sub_nt_scores[i][np_[:hn]])
            h2[i] = np.mean(sub_t_scores[i][tp[ht:]]) - np.mean(sub_nt_scores[i][np_[hn:]])
        r_raw, _ = stats.pearsonr(h1, h2)
        if np.isfinite(r_raw):
            rsb = (2.0 * r_raw) / (1.0 + r_raw) if (1.0 + r_raw) > 1e-6 else 0.0
            rsb_vals.append(float(rsb))

    # 3. Group effect size dz and RMS(SME) / SNR
    group_dz = float(np.mean(sub_diff) / (np.std(sub_diff, ddof=1) + 1e-12))
    rms_sme = float(np.sqrt(np.mean(sub_sme ** 2)))
    snr_sme = float(abs(np.mean(sub_diff)) / (rms_sme + 1e-12))

    # 4. Empirical N x K Bootstrap Statistical Power Contours (alpha=0.05, two-sided paired t-test > 0)
    N_grid = [8, 12, 16, 24, 32, 40]
    K_grid = [10, 20, 40, 80, 150]  # total trials/sub (20% target, 80% nontarget matching oddball ratio)
    power_grid: dict[str, dict[str, float]] = {}
    n_boot_pw = 400
    for N_s in N_grid:
        power_grid[str(N_s)] = {}
        for K_t in K_grid:
            k_tar = max(2, int(round(0.2 * K_t)))
            k_nt = max(4, K_t - k_tar)
            hits = 0
            for _ in range(n_boot_pw):
                chosen = rng.choice(n_subs, size=N_s, replace=True)
                ds = np.empty(N_s)
                for j, si in enumerate(chosen):
                    ds[j] = np.mean(rng.choice(sub_t_scores[si], size=k_tar, replace=True)) - np.mean(rng.choice(sub_nt_scores[si], size=k_nt, replace=True))
                _, pv = stats.ttest_1samp(ds, 0.0)
                if np.isfinite(pv) and pv < 0.05 and np.mean(ds) > 0:
                    hits += 1
            power_grid[str(N_s)][str(K_t)] = float(hits / n_boot_pw)

    # 5. Convergent & Discriminant Validity (zero-order r and partial r controlling for VEOG, alpha, RMS)
    r_conv, p_conv = stats.pearsonr(sub_diff, sub_canon)
    covs = np.column_stack([sub_veog, sub_alpha, sub_rms])
    r_part, p_part = _partial_corr(sub_diff, sub_canon, covs)

    # 6. Single-trial RT coupling stats across subjects (Fisher-z transformed t-test per C16)
    rt_arr = np.asarray(sub_rt_r, dtype=np.float64)
    rt_z = np.arctanh(np.clip(rt_arr, -0.9999, 0.9999))
    rt_mean = float(np.tanh(np.mean(rt_z)))
    rt_raw_mean = float(np.mean(rt_arr))
    rt_t, rt_p = stats.ttest_1samp(rt_z, 0.0)

    return {
        "r_sb_mean": float(np.mean(rsb_vals)),
        "r_sb_ci95": [float(np.percentile(rsb_vals, 2.5)), float(np.percentile(rsb_vals, 97.5))],
        "group_dz": group_dz,
        "rms_sme": rms_sme,
        "snr_over_sme": snr_sme,
        "convergent_r": float(r_conv),
        "convergent_p": float(p_conv),
        "discriminant_partial_r": float(r_part),
        "discriminant_partial_p": float(p_part),
        "single_trial_rt_rho_mean": rt_mean,
        "single_trial_rt_rho_arith_mean": rt_raw_mean,
        "single_trial_rt_t_fisherz": float(rt_t),
        "single_trial_rt_p": float(rt_p),
        "power_grid_NxK": power_grid,
    }


def _get_or_cache_p3_40sub_features(recs: list[SubjectRecording]) -> dict[str, Any]:
    """Load or extract N=40 P3 features for classical baselines + UB-Base, REVE-Large, LUNA-Huge."""
    cache_fp = CACHE_DIR / "p3_40sub_psych_features.npz"
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if cache_fp.exists():
        print("Loading cached N=40 P3 features from", cache_fp)
        z = np.load(cache_fp, allow_pickle=True)
        return {k: z[k] for k in z.files}

    print("Extracting N=40 P3 human & FM features (caching to disk)...")
    hdata = extract_erpcore_human_epochs(recs, "P3")
    # Matched broadband MVPA+PSD
    Xl, yl, sl = [], [], []
    for r in recs:
        Xs, ys, _ = _preprocess_recording_for_spec(r, FM_SPECS["ub_base"], tmin=0.0, duration=1.0)
        nb = Xs.shape[-1] // 4
        X50 = Xs[:, :, : nb * 4].reshape(len(ys), 30, nb, 4).mean(-1).reshape(len(ys), -1)
        Xpsd = extract_bandpower_features(Xs, sfreq=200.0)
        Xl.append(np.concatenate([X50, Xpsd], axis=1).astype(np.float32))
        yl.append(ys); sl.append(np.full(len(ys), r.subject_id, dtype=object))

    out = {
        "y": hdata["y"],
        "subject_ids": hdata["subject_ids"],
        "X_human_1feat": hdata["scalar"],
        "X_human_mvpa": hdata["epochs_50"].reshape(len(hdata["y"]), -1),
        "X_human_epochs": hdata["epochs_50"],  # (N, 30, 50) at 50 Hz [-0.2, 0.8s]
        "X_matched_psd": np.concatenate(Xl, 0),
    }

    for mkey in ["ub_base", "reve_large", "luna_huge"]:
        fres = extract_fm_features(recs, model_key=mkey, tmin=0.0, duration=1.0, batch_size=24)
        out[f"X_{mkey}_struct"] = fres["X_struct"].astype(np.float32)
        out[f"X_{mkey}_tokens"] = fres["X_tokens"].astype(np.float32) if "X_tokens" in fres else np.zeros((1,), dtype=np.float32)
        _clear_mps()

    np.savez(cache_fp, **out)
    return out


def run_partC_and_D_p3_40sub() -> tuple[dict[str, Any], dict[str, Any]]:
    print("\n" + "=" * 72 + "\nPART C & D: FULL N=40 P3 PSYCHOMETRICS, RT LATENCY, TGM & TOPOMAPS\n" + "=" * 72)
    recs = load_erpcore_task("P3", subjects=list(range(1, 41)))
    feats = _get_or_cache_p3_40sub_features(recs)
    beh = _extract_p3_trial_behavior_and_confounds(recs)

    y = feats["y"]
    subs = feats["subject_ids"]
    canon_scalar = feats["X_human_1feat"].ravel()

    # Check alignment
    assert len(y) == len(beh["rt_ms"]), f"Length mismatch: {len(y)} vs {len(beh['rt_ms'])}"

    # Compute out-of-fold continuous scores for all key estimators
    estimators: dict[str, tuple[np.ndarray, dict[str, float]]] = {}
    # 1. Zero-fitting textbook scalar
    per_sub_1f = {str(sb): float(roc_auc_score(y[subs == sb], canon_scalar[subs == sb])) for sb in np.unique(subs)}
    estimators["Human_1Feat_Scalar"] = (canon_scalar, per_sub_1f)

    # 2. Within-subject OOF
    estimators["Within_Human_MVPA_LDA"] = _oof_decision_scores(feats["X_human_mvpa"], y, subs, mode="within_subject", clf="lda")
    estimators["Within_Matched_MVPA_PSD"] = _oof_decision_scores(feats["X_matched_psd"], y, subs, mode="within_subject", clf="logreg")
    estimators["Within_UB_Base"] = _oof_decision_scores(feats["X_ub_base_struct"], y, subs, mode="within_subject", clf="logreg")
    estimators["Within_REVE_Large"] = _oof_decision_scores(feats["X_reve_large_struct"], y, subs, mode="within_subject", clf="logreg")

    # 3. Cross-subject OOF transfer
    estimators["Cross_Human_MVPA_LDA"] = _oof_decision_scores(feats["X_human_mvpa"], y, subs, mode="cross_subject", clf="lda")
    estimators["Cross_Matched_MVPA_PSD"] = _oof_decision_scores(feats["X_matched_psd"], y, subs, mode="cross_subject", clf="logreg")
    estimators["Cross_UB_Base"] = _oof_decision_scores(feats["X_ub_base_struct"], y, subs, mode="cross_subject", clf="logreg")
    estimators["Cross_REVE_Large"] = _oof_decision_scores(feats["X_reve_large_struct"], y, subs, mode="cross_subject", clf="logreg")
    estimators["Cross_LUNA_Huge"] = _oof_decision_scores(feats["X_luna_huge_struct"], y, subs, mode="cross_subject", clf="logreg")

    partC: dict[str, Any] = {"n_subjects": 40, "n_trials": int(len(y)), "psychometrics": {}, "tost_and_fdr": {}, "physiological_rt_latency_decoding": {}}

    for name, (sc, per_sub) in estimators.items():
        pm = _compute_psychometrics(sc, y, subs, canon_scalar, beh)
        pm["auroc_mean"] = float(np.mean(list(per_sub.values())))
        pm["auroc_std"] = float(np.std(list(per_sub.values()), ddof=1))
        partC["psychometrics"][name] = pm
        print(
            f"  [{name:25s}] AUROC={pm['auroc_mean']:.4f} | r_SB={pm['r_sb_mean']:.3f} | "
            f"dz={pm['group_dz']:.2f} | SNR/SME={pm['snr_over_sme']:.2f} | "
            f"conv_r={pm['convergent_r']:.3f} (part_r={pm['discriminant_partial_r']:.3f}) | RT_rho={pm['single_trial_rt_rho_mean']:+.3f} (p={pm['single_trial_rt_p']:.4g})"
        )

    # TOST equivalence + FDR + Bayes Factors (BF01) on full N=40 P3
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
        partC["tost_and_fdr"][pname] = st_d
        raw_ps.append(st_d["p_t"])
    q_vals = bh_fdr(raw_ps)
    for (pname, _, _), qv in zip(pairs, q_vals):
        partC["tost_and_fdr"][pname]["q_fdr"] = qv
        sd = partC["tost_and_fdr"][pname]
        print(
            f"  [STAT {pname:38s}] Δ={sd['diff_mean']:+.4f} [{sd['ci95_low']:+.4f},{sd['ci95_high']:+.4f}] "
            f"p={sd['p_t']:.4g} q_FDR={qv:.4g} p_TOST={sd['p_tost']:.4g} BF01={sd['bf01']:.2f}"
        )

    # Real Physiological RT-Quartile Latency Decoding (Fastest 33% vs Slowest 33% Target trials per subject!)
    print("\n--- Real Physiological Fast-RT vs. Slow-RT Target Decoding (N=40) ---")
    rt_mask = np.zeros(len(y), dtype=bool)
    rt_label = np.zeros(len(y), dtype=np.int64)
    rt_gaps = []
    for sb in np.unique(subs):
        idx = np.where((subs == sb) & (y == 1) & np.isfinite(beh["rt_ms"]))[0]
        if len(idx) < 18:
            continue
        rts = beh["rt_ms"][idx]
        q33, q67 = np.percentile(rts, [33.3, 66.7])
        fast = idx[rts <= q33]
        slow = idx[rts >= q67]
        if len(fast) >= 5 and len(slow) >= 5:
            rt_mask[fast] = True; rt_label[fast] = 0
            rt_mask[slow] = True; rt_label[slow] = 1
            rt_gaps.append(float(np.mean(beh["rt_ms"][slow]) - np.mean(beh["rt_ms"][fast])))

    partC["physiological_rt_latency_decoding"]["mean_rt_gap_ms"] = float(np.mean(rt_gaps))
    for label_m, Xm, clf in [
        ("Human_MVPA_LDA_50Hz", feats["X_human_mvpa"], "lda"),
        ("Matched_MVPA_PSD", feats["X_matched_psd"], "logreg"),
        ("LUNA_Huge_156ms", feats["X_luna_huge_struct"], "logreg"),
        ("UB_Base_500ms", feats["X_ub_base_struct"], "logreg"),
        ("REVE_Large_1000ms", feats["X_reve_large_struct"], "logreg"),
    ]:
        rc = evaluate_feature_matrix(Xm[rt_mask], rt_label[rt_mask], subs[rt_mask], mode="cross_subject", classifier=clf)
        rw = evaluate_feature_matrix(Xm[rt_mask], rt_label[rt_mask], subs[rt_mask], mode="within_subject", classifier=clf)
        partC["physiological_rt_latency_decoding"][label_m] = {
            "cross_auroc": rc["auroc_mean"],
            "within_auroc": rw["auroc_mean"],
            "cross_per_sub": rc["per_subject_auroc"],
        }
        print(f"  [Fast vs Slow RT | {label_m:20s}] Cross={rc['auroc_mean']:.4f} | Within={rw['auroc_mean']:.4f}")

    # PART D: Temporal Generalization Matrix (TGM, 25 ms bins on N=40 P3) & 30-Ch Scalp Attribution Topomaps
    print("\n--- Part D: N=40 Temporal Generalization Matrix & 30-Ch Scalp Attribution Topomaps ---")
    X_ep = feats["X_human_epochs"]  # (N, 30, 50) at 50 Hz -> 20 ms bins over [-0.2, +0.8 s]
    n_times = X_ep.shape[2]
    times_ms = np.linspace(-200.0, 800.0, n_times, endpoint=False) + 10.0

    # Cross-subject TGM (5-fold GroupKFold): train at time t_tr, test at all t_te
    tgm = np.zeros((n_times, n_times), dtype=np.float64)
    gkf = GroupKFold(n_splits=5)
    for t_tr in range(n_times):
        probs_mat = np.zeros((len(y), n_times), dtype=np.float64)
        for tr, te in gkf.split(X_ep, y, subs):
            scaler = StandardScaler()
            Xtr = scaler.fit_transform(X_ep[tr, :, t_tr])
            # Fit Shrinkage LDA once at t_tr
            from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
            lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
            lda.fit(Xtr, y[tr])
            for t_te in range(n_times):
                Xte = scaler.transform(X_ep[te, :, t_te])
                probs_mat[te, t_te] = lda.predict_proba(Xte)[:, 1]
        for t_te in range(n_times):
            tgm[t_tr, t_te] = float(roc_auc_score(y, probs_mat[:, t_te]))

    # 30-channel leave-one-channel-out / single-channel scalp attribution topomap (fast exact single-channel AUROC across 30 channels)
    ch_names = recs[0].ch_names
    topo: dict[str, dict[str, float]] = {"Human_MVPA_ch_auroc": {}, "Matched_PSD_ch_auroc": {}, "UB_Base_ch_auroc": {}, "REVE_Large_ch_auroc": {}}

    # Human MVPA single-channel cross-subject AUROC
    for ci, ch in enumerate(ch_names):
        r_ch = evaluate_feature_matrix(X_ep[:, ci, :], y, subs, mode="cross_subject", classifier="lda")
        topo["Human_MVPA_ch_auroc"][ch] = r_ch["auroc_mean"]

    # UB-Base & REVE-Large channel attribution: struct feature vector is (C * D_per_ch)
    # Verify divisibility by n_ch=30
    for key_t, mat in [
        ("UB_Base_ch_auroc", feats["X_ub_base_struct"]),
        ("REVE_Large_ch_auroc", feats["X_reve_large_struct"]),
    ]:
        n_ch = len(ch_names)
        if mat.shape[1] % n_ch == 0:
            d_ch = mat.shape[1] // n_ch
            for ci, ch in enumerate(ch_names):
                sub_feat = mat[:, ci * d_ch : (ci + 1) * d_ch]
                r_ch = evaluate_feature_matrix(sub_feat, y, subs, mode="cross_subject", classifier="logreg")
                topo[key_t][ch] = r_ch["auroc_mean"]
            top3 = sorted(topo[key_t].items(), key=lambda kv: -kv[1])[:3]
            print(f"  [{key_t:22s}] Top-3 electrodes: {[(k, round(v, 4)) for k, v in top3]}")

    top3_h = sorted(topo["Human_MVPA_ch_auroc"].items(), key=lambda kv: -kv[1])[:3]
    print(f"  [Human_MVPA_ch_auroc   ] Top-3 electrodes: {[(k, round(v, 4)) for k, v in top3_h]}")

    partD = {
        "n_subjects": 40,
        "times_ms": [float(t) for t in times_ms],
        "tgm_cross_auroc": tgm.tolist(),
        "tgm_diag_auroc": np.diag(tgm).tolist(),
        "ch_names": ch_names,
        "scalp_topomaps": topo,
    }
    return partC, partD


def main() -> None:
    all_res = _load_json()

    if "partA_factorial_2x2x2" not in all_res:
        all_res["partA_factorial_2x2x2"] = run_partA_factorial_2x2x2()
        _save_json(all_res)
    else:
        print("Skipping partA_factorial_2x2x2 (already saved).")

    if "partB_eegbci_motor_strip_controls" not in all_res:
        all_res["partB_eegbci_motor_strip_controls"] = run_partB_eegbci_motor_strip_controls()
        _save_json(all_res)
    else:
        print("Skipping partB_eegbci_motor_strip_controls (already saved).")

    if "partC_p3_40sub_psychometrics" not in all_res or "partD_p3_40sub_tgm_topomaps" not in all_res:
        partC, partD = run_partC_and_D_p3_40sub()
        all_res["partC_p3_40sub_psychometrics"] = partC
        all_res["partD_p3_40sub_tgm_topomaps"] = partD
        _save_json(all_res)
    else:
        print("Skipping partC & partD (already saved).")

    print("\nALL PSYCHOPHYSIOLOGY EXPANSION BENCHMARKS SAVED ->", OUT_PATH)


if __name__ == "__main__":
    main()
