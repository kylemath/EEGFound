"""Table T3 Psychometric Upgrades, F2C Taper SEM, and Table S6 EEGNet Timing (Local MPS/CPU).

Resolves:
  1. K-M4.3, K-M6, H-M9.4 (Table T3):
     - Adds Cross Recentered xDAWN + Riemann and Cross Canonical MVPA [0.0, 1.0] s
     - Evaluates matched 85%-clean-trial mask across all estimators vs. Cleaned Pz
     - Computes chronological split-half r_SB (first half vs. second half of trials)
     - Computes 1000-iteration bootstrap SME (RMS) & SNR/SME
     - Computes 1000-iteration bootstrap 95% CIs for Δr (partial r vs. Cleaned Pz) vs. Canonical MVPA
  2. K-fig (F2C):
     - 60 ms half-cosine-tapered [0, 350] ms and [0, 400] ms P3 (N = 40) cross AUROC mean ± SEM
       for Universal-Brain and REVE-Large (exact same taper window as run_round2_revision.py)
  3. K-m11 (Table S6):
     - EEGNet (Matched 0.1-75 Hz) 5-fold wall-clock timing on P3 (8000 trials) on local device

Writes strictly RFC-8259 JSON to:
  funnel_revamp/results/table_t3_f2c_eegnet_v1.json
"""

from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import mne
import numpy as np
import torch
from scipy import stats
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from benchmark.baselines import (
    _torch_exact_l2_logreg_fit,
    evaluate_eegnet,
    evaluate_feature_matrix,
    extract_erpcore_human_epochs,
)
from benchmark.eeg_data import load_erpcore_task
from benchmark.foundation_models import (
    FM_SPECS,
    _build_fm_model,
    _preprocess_recording_for_spec,
    get_device,
)
from benchmark.run_round2_revision import _resolve_reve_positions, recenter_epochs_per_subject
from benchmark.run_stage2_local_fixes import (
    _compute_cleaned_textbook_erp_p3,
    _extract_p3_trial_behavior_and_confounds,
    _get_or_cache_p3_40sub_features,
)

from pyriemann.estimation import XdawnCovariances
from pyriemann.tangentspace import TangentSpace

mne.set_log_level("ERROR")
OUT_JSON = ROOT / "funnel_revamp" / "results" / "table_t3_f2c_eegnet_v1.json"


def _free_mem() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        torch.mps.empty_cache()


def _partial_corr(x: np.ndarray, y: np.ndarray, covs: np.ndarray) -> tuple[float, float]:
    Z = np.column_stack([np.ones(len(x)), covs])
    bx, *_ = np.linalg.lstsq(Z, x, rcond=None)
    by, *_ = np.linalg.lstsq(Z, y, rcond=None)
    rx = x - Z @ bx
    ry = y - Z @ by
    r, p = stats.pearsonr(rx, ry)
    return float(r), float(p)


def _spearman_brown(r: float) -> float:
    return float((2.0 * r) / (1.0 + r)) if (1.0 + r) > 1e-12 else 0.0


def _chronological_and_oddeven_rsb(
    scores: np.ndarray, y: np.ndarray, subs: np.ndarray, mask: np.ndarray | None = None
) -> dict[str, float]:
    unique_subs = sorted(np.unique(subs))
    oe_a, oe_b = [], []
    ch_a, ch_b = [], []
    for sb in unique_subs:
        m = (subs == sb) if mask is None else ((subs == sb) & mask)
        idx = np.where(m)[0]
        # Preserve within-subject temporal order (idx is already ordered)
        s_sb, y_sb = scores[idx], y[idx]
        # Odd/even within each class
        i1 = np.where(y_sb == 1)[0]
        i0 = np.where(y_sb == 0)[0]
        if len(i1) >= 4 and len(i0) >= 4:
            oe_a.append(float(s_sb[i1[::2]].mean() - s_sb[i0[::2]].mean()))
            oe_b.append(float(s_sb[i1[1::2]].mean() - s_sb[i0[1::2]].mean()))
            # Chronological split: first half vs second half of the session
            mid = len(idx) // 2
            m1_f = (np.arange(len(idx)) < mid) & (y_sb == 1)
            m0_f = (np.arange(len(idx)) < mid) & (y_sb == 0)
            m1_s = (np.arange(len(idx)) >= mid) & (y_sb == 1)
            m0_s = (np.arange(len(idx)) >= mid) & (y_sb == 0)
            if m1_f.any() and m0_f.any() and m1_s.any() and m0_s.any():
                ch_a.append(float(s_sb[m1_f].mean() - s_sb[m0_f].mean()))
                ch_b.append(float(s_sb[m1_s].mean() - s_sb[m0_s].mean()))
    r_oe = float(stats.pearsonr(oe_a, oe_b)[0])
    r_ch = float(stats.pearsonr(ch_a, ch_b)[0])
    return {
        "r_sb_odd_even": _spearman_brown(r_oe),
        "r_sb_chronological": _spearman_brown(r_ch),
        "r_raw_chronological": r_ch,
        "n_subs": int(len(ch_a)),
    }


def _bootstrap_sme(
    scores: np.ndarray, y: np.ndarray, subs: np.ndarray, mask: np.ndarray | None = None,
    n_boot: int = 1000, seed: int = 42,
) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    unique_subs = sorted(np.unique(subs))
    diffs, boot_vars = [], []
    for sb in unique_subs:
        m = (subs == sb) if mask is None else ((subs == sb) & mask)
        s1 = scores[m & (y == 1)]
        s0 = scores[m & (y == 0)]
        diffs.append(float(s1.mean() - s0.mean()))
        b1 = rng.choice(s1, size=(n_boot, len(s1)), replace=True).mean(axis=1)
        b0 = rng.choice(s0, size=(n_boot, len(s0)), replace=True).mean(axis=1)
        boot_vars.append(float(np.var(b1 - b0, ddof=1)))
    diffs_arr = np.asarray(diffs, dtype=np.float64)
    rms_sme = float(np.sqrt(np.mean(boot_vars)))
    mean_diff = float(np.mean(diffs_arr))
    dz = float(mean_diff / (np.std(diffs_arr, ddof=1) + 1e-12))
    # Analytic 2-sample SME for direct comparison
    ana_vars = []
    for sb in unique_subs:
        m = (subs == sb) if mask is None else ((subs == sb) & mask)
        s1 = scores[m & (y == 1)]
        s0 = scores[m & (y == 0)]
        ana_vars.append(float(np.var(s1, ddof=1) / len(s1) + np.var(s0, ddof=1) / len(s0)))
    rms_sme_ana = float(np.sqrt(np.mean(ana_vars)))
    return {
        "group_dz": dz,
        "mean_diff": mean_diff,
        "rms_sme_boot1000": rms_sme,
        "snr_over_sme_boot1000": float(abs(mean_diff) / (rms_sme + 1e-12)),
        "rms_sme_analytic": rms_sme_ana,
        "snr_over_sme_analytic": float(abs(mean_diff) / (rms_sme_ana + 1e-12)),
    }


def _cv_scores_lda(X: np.ndarray, y: np.ndarray, subs: np.ndarray, n_splits: int = 5) -> np.ndarray:
    gkf = GroupKFold(n_splits=n_splits)
    scores = np.zeros(len(y), dtype=np.float64)
    for tr, te in gkf.split(X, y, subs):
        sc = StandardScaler().fit(X[tr])
        Xtr, Xte = sc.transform(X[tr]), sc.transform(X[te])
        clf = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(Xtr, y[tr])
        scores[te] = clf.decision_function(Xte)
    return scores


def _cv_scores_logreg_nested(X: np.ndarray, y: np.ndarray, subs: np.ndarray, n_splits: int = 5) -> np.ndarray:
    device = get_device()
    gkf = GroupKFold(n_splits=n_splits)
    scores = np.zeros(len(y), dtype=np.float64)
    c_grid = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2]
    for fold, (tr, te) in enumerate(gkf.split(X, y, subs)):
        mu = X[tr].mean(axis=0, dtype=np.float64).astype(np.float32)
        sd = (X[tr].std(axis=0, dtype=np.float64) + 1e-6).astype(np.float32)
        Xtr_s = ((X[tr] - mu) / sd).astype(np.float32)
        Xte_s = ((X[te] - mu) / sd).astype(np.float32)
        # Inner 3-fold GroupKFold on GPU via fast exact L2 logistic regression
        inner = GroupKFold(n_splits=3)
        best_c, best_auc = 1e-4, -1.0
        for c in c_grid:
            ip = np.zeros(len(tr), dtype=np.float64)
            for itr, iva in inner.split(Xtr_s, y[tr], subs[tr]):
                yt = y[tr][itr]
                cnt = np.bincount(yt, minlength=2).astype(np.float64)
                sw = ((len(yt) / (2.0 * np.maximum(cnt, 1.0)))[yt]).astype(np.float32)
                w_t, b_t = _torch_exact_l2_logreg_fit(
                    torch.from_numpy(Xtr_s[itr]).to(device),
                    torch.from_numpy(yt.astype(np.float32)).to(device),
                    torch.from_numpy(sw).to(device),
                    c=c,
                )
                ip[iva] = (torch.from_numpy(Xtr_s[iva]).to(device) @ w_t + b_t).cpu().numpy().astype(np.float64)
            auc = float(roc_auc_score(y[tr], ip))
            if auc > best_auc:
                best_auc, best_c = auc, c
        yt_full = y[tr]
        cnt_f = np.bincount(yt_full, minlength=2).astype(np.float64)
        sw_f = ((len(yt_full) / (2.0 * np.maximum(cnt_f, 1.0)))[yt_full]).astype(np.float32)
        w_t, b_t = _torch_exact_l2_logreg_fit(
            torch.from_numpy(Xtr_s).to(device),
            torch.from_numpy(yt_full.astype(np.float32)).to(device),
            torch.from_numpy(sw_f).to(device),
            c=best_c,
        )
        scores[te] = (torch.from_numpy(Xte_s).to(device) @ w_t + b_t).cpu().numpy().astype(np.float64)
        print(f"    [UB fold {fold+1}/5] best_c={best_c:.0e} (val={best_auc:.4f})", flush=True)
    return scores


def _cv_scores_recentered_xdawn(Xep: np.ndarray, y: np.ndarray, subs: np.ndarray, n_splits: int = 5) -> np.ndarray:
    Xrec = recenter_epochs_per_subject(Xep, subs, method="riemann")
    gkf = GroupKFold(n_splits=n_splits)
    scores = np.zeros(len(y), dtype=np.float64)
    for tr, te in gkf.split(Xrec, y, subs):
        xd = XdawnCovariances(nfilter=4, estimator="oas", xdawn_estimator="oas")
        ts = TangentSpace(metric="riemann")
        Ztr = ts.fit_transform(xd.fit_transform(Xrec[tr], y[tr]))
        Zte = ts.transform(xd.transform(Xrec[te]))
        sc = StandardScaler().fit(Ztr)
        Ztr_s, Zte_s = sc.transform(Ztr), sc.transform(Zte)
        clf = LogisticRegression(C=0.1, class_weight="balanced", max_iter=500).fit(Ztr_s, y[tr])
        scores[te] = clf.decision_function(Zte_s)
    return scores


def _sub_diffs(scores: np.ndarray, y: np.ndarray, subs: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    out = []
    for sb in sorted(np.unique(subs)):
        m = (subs == sb) if mask is None else ((subs == sb) & mask)
        out.append(float(scores[m & (y == 1)].mean() - scores[m & (y == 0)].mean()))
    return np.asarray(out, dtype=np.float64)


def _boot_delta_r_ci(
    x_ref: np.ndarray, x_other: np.ndarray, y_crit: np.ndarray, covs: np.ndarray,
    n_boot: int = 1000, seed: int = 123,
) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    n = len(y_crit)
    r_ref, p_ref = _partial_corr(x_ref, y_crit, covs)
    r_oth, p_oth = _partial_corr(x_other, y_crit, covs)
    deltas = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        rr, _ = _partial_corr(x_ref[idx], y_crit[idx], covs[idx])
        ro, _ = _partial_corr(x_other[idx], y_crit[idx], covs[idx])
        deltas[b] = rr - ro
    return {
        "r_ref": r_ref,
        "p_ref": p_ref,
        "r_other": r_oth,
        "p_other": p_oth,
        "delta_r": float(r_ref - r_oth),
        "boot1000_ci95_low": float(np.percentile(deltas, 2.5)),
        "boot1000_ci95_high": float(np.percentile(deltas, 97.5)),
    }


def _extract_canonical_mvpa_0_1s(recs: list[Any]) -> np.ndarray:
    """Same 0.1-30 Hz, 50 Hz resampled pipeline as extract_erpcore_human_epochs, but window [0.0, 1.0] s."""
    chunks = []
    for r in recs:
        raw = r.raw_eeg.copy()
        raw.filter(0.1, 30.0, fir_design="firwin", verbose=False)
        sf = float(raw.info["sfreq"])
        data_all = raw.get_data()
        n_pre = int(round(0.2 * sf))
        n_post = int(round(1.0 * sf))
        n_tot = n_pre + n_post
        step = max(1, int(round(sf / 50.0)))
        sub_eps = []
        for t_ev in r.event_times_s:
            ic = int(round(float(t_ev) * sf))
            if ic - n_pre >= 0 and ic + n_post <= data_all.shape[1]:
                seg = data_all[:, ic - n_pre : ic + n_post]
                seg = seg - seg[:, :n_pre].mean(axis=1, keepdims=True)
                # Downsample post-stimulus [0.0, 1.0] s to 50 samples at 50 Hz
                post = seg[:, n_pre::step][:, :50]
                sub_eps.append(post.reshape(-1).astype(np.float32))
        chunks.append(np.stack(sub_eps, axis=0))
    return np.concatenate(chunks, axis=0)


def main() -> None:
    t0 = time.perf_counter()
    device = get_device()
    print(f"=== Script 16: Table T3 Upgrades + F2C Taper SEM + Table S6 EEGNet Timing (device={device}) ===", flush=True)
    out: dict[str, Any] = {"device": str(device)}

    print("\n[Load] ERP CORE P3 (N=40)...", flush=True)
    recs_p3 = load_erpcore_task("P3", subjects=list(range(1, 41)))
    feats = _get_or_cache_p3_40sub_features(recs_p3)
    beh = _extract_p3_trial_behavior_and_confounds(recs_p3)
    y = feats["y"]
    subs = feats["subject_ids"]
    unique_subs = sorted(np.unique(subs))

    cleaned_scalar, keep_mask, _, _ = _compute_cleaned_textbook_erp_p3(recs_p3)
    pct_retained = float(100.0 * keep_mask.mean())
    print(f"  Cleaned Pz mask retained {pct_retained:.1f}% ({int(keep_mask.sum())}/{len(keep_mask)})", flush=True)

    # Subject-level covariates & cleaned Pz criterion
    sub_clean_pz = _sub_diffs(cleaned_scalar, y, subs, keep_mask)
    sub_veog = np.array([float(np.nanmean(beh["veog_ptp_uv"][subs == sb])) for sb in unique_subs])
    sub_alpha = np.array([float(np.nanmean(beh["tonic_alpha_log"][subs == sb])) for sb in unique_subs])
    sub_rms = np.array([float(np.nanmean(beh["prestim_rms_uv"][subs == sb])) for sb in unique_subs])
    covs = np.column_stack([sub_veog, sub_alpha, sub_rms])

    # 1. Table T3 upgrades
    print("\n[1/3] Computing Table T3 upgrades...", flush=True)
    h_p3 = extract_erpcore_human_epochs(recs_p3, "P3")
    X_mvpa_m200_800 = h_p3["epochs_50"].reshape(len(y), -1)
    X_mvpa_0_1000 = _extract_canonical_mvpa_0_1s(recs_p3)
    X_lin_psd = feats["X_matched_psd"]
    X_ub = feats["X_ub_base_struct"]

    estimators_scores: dict[str, np.ndarray] = {
        "Raw_Pz": feats["X_human_1feat"].ravel().astype(np.float64),
        "Cleaned_Pz_on_85pct": cleaned_scalar.astype(np.float64),
        "Cross_Canonical_MVPA_m200_800": _cv_scores_lda(X_mvpa_m200_800, y, subs),
        "Cross_Canonical_MVPA_0_1000": _cv_scores_lda(X_mvpa_0_1000, y, subs),
        "Cross_Matched_Linear_PSD": _cv_scores_lda(X_lin_psd, y, subs),
        "Cross_Recentered_xDAWN": _cv_scores_recentered_xdawn(h_p3["epochs_200"], y, subs),
        "Cross_UB_Base": _cv_scores_logreg_nested(X_ub, y, subs),
    }

    t3_out: dict[str, Any] = {
        "pct_clean_trials_retained": pct_retained,
        "estimators_full_trials": {},
        "estimators_matched_85pct_clean_trials": {},
        "boot1000_delta_r_vs_mvpa_m200_800_full": {},
        "boot1000_delta_r_vs_mvpa_m200_800_matched85": {},
    }

    ref_full = _sub_diffs(estimators_scores["Cross_Canonical_MVPA_m200_800"], y, subs, None)
    ref_m85 = _sub_diffs(estimators_scores["Cross_Canonical_MVPA_m200_800"], y, subs, keep_mask)

    for name, sc in estimators_scores.items():
        # Full trials (except Cleaned_Pz which is defined on 85%)
        mask_f = keep_mask if name == "Cleaned_Pz_on_85pct" else None
        aucs_f = [float(roc_auc_score(y[(subs == sb) if mask_f is None else ((subs == sb) & mask_f)],
                                      sc[(subs == sb) if mask_f is None else ((subs == sb) & mask_f)])) for sb in unique_subs]
        rsb_f = _chronological_and_oddeven_rsb(sc, y, subs, mask_f)
        sme_f = _bootstrap_sme(sc, y, subs, mask_f, n_boot=1000, seed=42)
        sd_f = _sub_diffs(sc, y, subs, mask_f)
        pr_f, pp_f = _partial_corr(sd_f, sub_clean_pz, covs)
        t3_out["estimators_full_trials"][name] = {
            "auroc_mean": float(np.mean(aucs_f)),
            "auroc_sem": float(np.std(aucs_f, ddof=1) / np.sqrt(len(aucs_f))),
            **rsb_f, **sme_f,
            "partial_r_vs_cleaned_pz": pr_f,
            "partial_p_vs_cleaned_pz": pp_f,
        }
        # Matched 85% clean trials
        aucs_m = [float(roc_auc_score(y[(subs == sb) & keep_mask], sc[(subs == sb) & keep_mask])) for sb in unique_subs]
        rsb_m = _chronological_and_oddeven_rsb(sc, y, subs, keep_mask)
        sme_m = _bootstrap_sme(sc, y, subs, keep_mask, n_boot=1000, seed=42)
        sd_m = _sub_diffs(sc, y, subs, keep_mask)
        pr_m, pp_m = _partial_corr(sd_m, sub_clean_pz, covs)
        t3_out["estimators_matched_85pct_clean_trials"][name] = {
            "auroc_mean": float(np.mean(aucs_m)),
            "auroc_sem": float(np.std(aucs_m, ddof=1) / np.sqrt(len(aucs_m))),
            **rsb_m, **sme_m,
            "partial_r_vs_cleaned_pz": pr_m,
            "partial_p_vs_cleaned_pz": pp_m,
        }
        if name not in ("Raw_Pz", "Cleaned_Pz_on_85pct", "Cross_Canonical_MVPA_m200_800"):
            t3_out["boot1000_delta_r_vs_mvpa_m200_800_full"][name] = _boot_delta_r_ci(ref_full, sd_f, sub_clean_pz, covs, n_boot=1000, seed=123)
            t3_out["boot1000_delta_r_vs_mvpa_m200_800_matched85"][name] = _boot_delta_r_ci(ref_m85, sd_m, sub_clean_pz, covs, n_boot=1000, seed=123)
        print(f"  [{name:30s}] AUC={np.mean(aucs_f):.4f} | rSB_oe={rsb_f['r_sb_odd_even']:.3f} | rSB_ch={rsb_f['r_sb_chronological']:.3f} | "
              f"SNR_boot={sme_f['snr_over_sme_boot1000']:.2f} | partR_full={pr_f:.3f} | partR_m85={pr_m:.3f}", flush=True)

    out["table_t3_upgrades"] = t3_out

    # 2. F2C 60 ms cosine-taper ± SEM
    print("\n[2/3] Computing F2C 60 ms cosine-taper mean ± SEM (UB & REVE)...", flush=True)
    f2c_out: dict[str, Any] = {}
    for cutoff_ms in [350, 400]:
        cut_samp = int(round((cutoff_ms / 1000.0) * 200.0))
        taper_len = 12
        win_mask = np.zeros(200, dtype=np.float32)
        win_mask[: cut_samp - taper_len] = 1.0
        win_mask[cut_samp - taper_len : cut_samp] = 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, taper_len, dtype=np.float32)))

        for mk in ["ub_base", "reve_large"]:
            spec = FM_SPECS[mk]
            fam = spec["family"]
            Xl, yl, sl, pl = [], [], [], []
            for r in recs_p3:
                Xs, ys, _ = _preprocess_recording_for_spec(r, spec, tmin=0.0, duration=1.0)
                ps = _resolve_reve_positions(r.ch_names, r.mni_pos) if fam == "reve" else r.mni_pos.astype(np.float32)
                Xl.append(Xs * win_mask[None, None, :])
                yl.append(ys)
                sl.append(np.full(len(ys), r.subject_id, dtype=object))
                pl.append(np.repeat(ps[None, :, :], len(ys), axis=0))
            X_all = np.concatenate(Xl, 0)
            y_all = np.concatenate(yl, 0)
            s_all = np.concatenate(sl, 0)
            p_all = np.concatenate(pl, 0)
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
            del model
            _free_mem()
            rc_t = evaluate_feature_matrix(np.concatenate(chunks, 0), y_all, s_all, mode="cross_subject")
            ps_vals = list(rc_t["per_subject_auroc"].values())
            mean_v = float(np.mean(ps_vals))
            sem_v = float(np.std(ps_vals, ddof=1) / np.sqrt(len(ps_vals)))
            f2c_out[f"{mk}_cosine_taper_0_{cutoff_ms}ms"] = {
                "cross_auroc_mean": mean_v,
                "cross_auroc_sem": sem_v,
                "n_subjects": len(ps_vals),
                "per_subject_auroc": {str(k): float(v) for k, v in rc_t["per_subject_auroc"].items()},
            }
            print(f"  [F2C {mk:10s} 0..{cutoff_ms}ms taper] Cross = {mean_v:.4f} ± {sem_v:.4f}", flush=True)
    out["f2c_cosine_taper_sem"] = f2c_out

    # 3. Table S6 EEGNet (Matched 0.1-75 Hz) wall-clock timing on P3
    print("\n[3/3] Timing EEGNet (Matched 0.1-75 Hz) on P3 (8000 trials)...", flush=True)
    t_pre0 = time.perf_counter()
    ep_matched = h_p3["epochs_200"]
    t_pre = time.perf_counter() - t_pre0
    t_fit0 = time.perf_counter()
    eeg_res = evaluate_eegnet(ep_matched, y, subs, mode="cross_subject", n_splits=5, max_epochs=35, seed=42)
    t_fit = time.perf_counter() - t_fit0
    out["table_s6_eegnet_timing_p3"] = {
        "device": str(device),
        "n_trials": int(len(y)),
        "epochs_shape": list(ep_matched.shape),
        "preprocess_s_note": "shared with Matched_Linear_PSD (47.95s on vulcan CPU)",
        "train_eval_5fold_s": float(t_fit),
        "auroc_mean": float(eeg_res["auroc_mean"]),
        "auroc_sem": float(np.std(list(eeg_res["per_subject_auroc"].values()), ddof=1) / np.sqrt(len(unique_subs))),
    }
    print(f"  [EEGNet P3 5-fold] time={t_fit:.2f}s | AUROC={eeg_res['auroc_mean']:.4f}", flush=True)

    out["total_elapsed_s"] = float(time.perf_counter() - t0)
    OUT_JSON.write_text(json.dumps(out, indent=2, allow_nan=False))
    print(f"\nSaved {OUT_JSON} in {out['total_elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
