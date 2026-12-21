"""Full 4-stage integration suite for MIND-EEG-Large (108.2M, 800,000 h pretraining).

Runs the exact EEGFound evaluation protocols for `mind_eeg_large` and `mind_eeg_large_rand`
across all four stages so results merge cleanly into `funnel_revamp/` figures/tables,
`mech_interp/`, `inverse_projection/`, and `paper_v2/`:

  - stage1: Core Stage 1 benchmarks (ERP CORE 7 tasks N=40 & N=8 holdout, 4s/8s ctx,
            disjoint 15-ch montage transfer, few-shot crossover, BNCI2014_009 zero-shot
            & LOO, PhysioNet EEGBCI N=103 & N=20 holdout Raw+CSD [flagged overlapping
            via ds004362]), mean / cls_query_token / struct / attentive-pool + rand-init.
  - stage2: Stage 2 diagnostic controls (P3 psychometrics Table T3, per-trial Fourier
            phase-scrambling, EOG-regressed P3/N2pc, N=40 5-fold oblique LEACE &
            standardized INLP, onset-shift & sub-patch stride causality, 40-way biometric
            persistence P3->N2pc & within-P3 pretrained vs 3-seed random-init).
  - stage3: Stage 3 adaptation (two-phase LP-FT on EOG-regressed P3/N2pc, passive MMN
            N=8 holdout, and 21-ch CSD Motor Imagery N=20 holdout).
  - stage4: Stage 4 white-box mechanistic interpretability (exact CSN HTSR weight
            spectral anatomy, first-layer patch-embedding FFT spectrum, 22-layer residual-
            stream trajectory on P3 + cross-model CKA, 3-domain inverse projection &
            Rank-1 subtraction).

Usage:
    python3 funnel_revamp/28_run_mind_eeg_full_suite.py --stage stage1
    python3 funnel_revamp/28_run_mind_eeg_full_suite.py --stage all --max-subjects 3
"""

from __future__ import annotations

import argparse
import dataclasses
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import mne
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy import stats
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import balanced_accuracy_score, r2_score, roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmark.baselines import evaluate_feature_matrix
from benchmark.eeg_data import (
    ERP_CORE_CANONICAL,
    ERP_CORE_ROOT,
    NEURALBENCH_TEST_SUBJECTS,
    SubjectRecording,
    get_eegbci_ub_holdout_subjects,
    load_bnci2014_009_p300,
    load_eegbci_motor_imagery,
    load_erpcore_task,
)
from benchmark.foundation_models import (
    FM_SPECS,
    _build_fm_model,
    _preprocess_recording_for_spec,
    evaluate_attentive_probe,
    extract_fm_features,
    get_device,
)
from mech_interp._mi_utils import (
    apply_leace_operator,
    debiased_linear_cka,
    extract_eog_ptp_from_bids,
    fit_true_mahalanobis_leace_projector,
    gpu_ridge_cv_r2,
    within_subject_demean,
)

OUT_DIR = ROOT / "funnel_revamp" / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _save_json(path: Path, obj: dict[str, Any]) -> None:
    tmp = path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(obj, indent=2))
    tmp.replace(path)


def _eval_holdout_n8(
    X: np.ndarray,
    y: np.ndarray,
    subs: np.ndarray,
    test_subs: set[str],
) -> dict[str, Any]:
    """Train on non-test subjects (N=32) and evaluate on strictly held-out N=8 subjects."""
    te_mask = np.isin(subs, list(test_subs))
    tr_mask = ~te_mask
    if te_mask.sum() < 4 or tr_mask.sum() < 4:
        return {"mean_auroc": float("nan"), "n_subjects": 0, "per_subject_auroc": {}}

    X_tr, y_tr = X[tr_mask].astype(np.float32), y[tr_mask].astype(np.int64)
    X_te, y_te, s_te = X[te_mask].astype(np.float32), y[te_mask].astype(np.int64), subs[te_mask]

    sc = StandardScaler().fit(X_tr)
    Xtr_s = sc.transform(X_tr)
    Xte_s = sc.transform(X_te)

    # Inner GroupKFold C selection
    c_grid = (1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0)
    u_tr = np.unique(subs[tr_mask])
    k = min(3, len(u_tr))
    best_c, best_auc = 1e-2, -1.0
    if k >= 2:
        gkf = GroupKFold(n_splits=k)
        for c_val in c_grid:
            aucs = []
            for itr, iva in gkf.split(Xtr_s, y_tr, groups=subs[tr_mask]):
                if len(np.unique(y_tr[itr])) < 2 or len(np.unique(y_tr[iva])) < 2:
                    continue
                clf = LogisticRegression(C=c_val, class_weight="balanced", max_iter=500, solver="lbfgs")
                clf.fit(Xtr_s[itr], y_tr[itr])
                p = clf.predict_proba(Xtr_s[iva])[:, 1]
                aucs.append(float(roc_auc_score(y_tr[iva], p)))
            if aucs and float(np.mean(aucs)) > best_auc:
                best_auc = float(np.mean(aucs))
                best_c = c_val

    clf = LogisticRegression(C=best_c, class_weight="balanced", max_iter=1000, solver="lbfgs")
    clf.fit(Xtr_s, y_tr)
    probs = clf.predict_proba(Xte_s)[:, 1]
    per_sub = {}
    for sb in np.unique(s_te):
        m = s_te == sb
        if len(np.unique(y_te[m])) == 2:
            per_sub[str(sb)] = float(roc_auc_score(y_te[m], probs[m]))
    vals = list(per_sub.values())
    return {
        "mean_auroc": float(np.mean(vals)) if vals else float("nan"),
        "sem_auroc": float(np.std(vals, ddof=1) / np.sqrt(len(vals))) if len(vals) > 1 else 0.0,
        "best_c": best_c,
        "n_subjects": len(vals),
        "per_subject_auroc": per_sub,
    }


def _pack_eval(ev: dict[str, Any]) -> dict[str, Any]:
    return {
        "mean_auroc": float(ev.get("auroc_mean", ev.get("mean_auroc", float("nan")))),
        "std_auroc": float(ev.get("auroc_std", ev.get("std_auroc", 0.0))),
        "sem_auroc": float(
            ev.get("auroc_std", 0.0) / np.sqrt(max(1, len(ev.get("per_subject_auroc", {}))))
        ),
        "mean_bacc": float(ev.get("bacc_mean", ev.get("mean_bacc", float("nan")))),
        "n_subjects": len(ev.get("per_subject_auroc", {})),
        "per_subject_auroc": {str(k): float(v) for k, v in ev.get("per_subject_auroc", {}).items()},
    }


def _phase_scramble_recordings(recs: list[SubjectRecording], task: str, seed: int = 12345) -> list[SubjectRecording]:
    """Exact per-trial shared-phase Fourier scrambling preserving per-trial PSD and cross-channel coherence (matches 02_run_missing_controls_and_inlp.py)."""
    rng = np.random.default_rng(seed)
    cfg = ERP_CORE_CANONICAL[task]
    out: list[SubjectRecording] = []
    for r in recs:
        raw = r.raw_eeg.copy()
        sf = float(raw.info["sfreq"])
        S = raw.get_data().copy()
        t0_rel = min(cfg["tmin"], cfg["fm_tmin"])
        t1_rel = max(cfg["tmax"], cfg["fm_tmin"] + cfg["fm_duration"])
        n_win = int(round((t1_rel - t0_rel) * sf))
        for t_ev in r.event_times_s:
            i0 = int(round((t_ev + t0_rel) * sf))
            i1 = i0 + n_win
            if i0 < 0 or i1 > S.shape[1]:
                continue
            seg = S[:, i0:i1]
            F = np.fft.rfft(seg, axis=-1)
            rand_phi = rng.uniform(0.0, 2.0 * np.pi, size=(1, F.shape[1]))
            rand_phi[0, 0] = 0.0
            if n_win % 2 == 0:
                rand_phi[0, -1] = 0.0
            S[:, i0:i1] = np.fft.irfft(F * np.exp(1j * rand_phi), n=n_win, axis=-1)
        raw_scr = mne.io.RawArray(S, raw.info.copy(), verbose=False)
        raw_scr.set_montage(r.raw_eeg.get_montage(), verbose=False)
        out.append(dataclasses.replace(r, raw_eeg=raw_scr))
    return out


def _regress_eog_recordings(recs: list[SubjectRecording], task: str, data_root: Path) -> list[SubjectRecording]:
    """Passband-matched (0.3-30 Hz) OLS bipolar HEOG/VEOG regression matching 09_run_all5_cleaned_lora_lpft.py."""
    folder_task = "ERN" if task == "LRP" else task
    out = []
    for r in recs:
        set_fp = data_root / folder_task / r.subject_id / "eeg" / f"{r.subject_id}_task-{folder_task}_eeg.set"
        raw_clean_base = r.raw_eeg.copy().filter(0.1, None, verbose=False)
        if set_fp.exists():
            raw_full = mne.io.read_raw_eeglab(str(set_fp), preload=True, verbose=False)
            raw_eog = raw_full.copy().filter(0.3, 30.0, verbose=False)
            ch_up = {c.upper(): c for c in raw_eog.ch_names}
            eog_sigs = []
            if "HEOG_LEFT" in ch_up and "HEOG_RIGHT" in ch_up:
                eog_sigs.append(
                    raw_eog.get_data(picks=[ch_up["HEOG_LEFT"]])[0]
                    - raw_eog.get_data(picks=[ch_up["HEOG_RIGHT"]])[0]
                )
            if "VEOG_LOWER" in ch_up and "FP2" in ch_up:
                eog_sigs.append(
                    raw_eog.get_data(picks=[ch_up["FP2"]])[0]
                    - raw_eog.get_data(picks=[ch_up["VEOG_LOWER"]])[0]
                )
            if eog_sigs:
                E = np.vstack(eog_sigs)
                X_fit = r.raw_eeg.copy().filter(0.3, 30.0, verbose=False).get_data()
                X_full = raw_clean_base.get_data()
                t_min = min(E.shape[1], X_fit.shape[1], X_full.shape[1])
                Ec = E[:, :t_min] - E[:, :t_min].mean(axis=1, keepdims=True)
                X_fit_c = X_fit[:, :t_min] - X_fit[:, :t_min].mean(axis=1, keepdims=True)
                beta = np.linalg.lstsq(Ec.T, X_fit_c.T, rcond=None)[0]
                S_clean = X_full[:, :t_min] - beta.T @ Ec
                info_c = raw_clean_base.info.copy()
                raw_clean_base = mne.io.RawArray(S_clean, info_c, verbose=False)
                raw_clean_base.set_montage(r.raw_eeg.get_montage(), verbose=False)
            del raw_full, raw_eog
        out.append(dataclasses.replace(r, raw_eeg=raw_clean_base))
    return out


def _apply_csd_21ch(recs: list[SubjectRecording]) -> list[SubjectRecording]:
    """Compute MNE Surface Laplacian (CSD) and restrict to 21 sensorimotor channels matching EEGFound."""
    motor21 = [
        "FC5", "FC3", "FC1", "FCz", "FC2", "FC4", "FC6",
        "C5", "C3", "C1", "Cz", "C2", "C4", "C6",
        "CP5", "CP3", "CP1", "CPz", "CP2", "CP4", "CP6",
    ]
    out = []
    for rec in recs:
        raw_c = rec.raw_eeg.copy()
        try:
            raw_c.set_eeg_reference("average", projection=False, verbose=False)
            raw_csd = mne.preprocessing.compute_current_source_density(raw_c, verbose=False)
            lower_map = {c.rstrip(".").lower(): c for c in raw_csd.ch_names}
            keep = [lower_map[m.lower()] for m in motor21 if m.lower() in lower_map]
            if len(keep) >= 15:
                keep_idx = [raw_csd.ch_names.index(k) for k in keep]
                raw_csd.pick(keep)
                out.append(
                    dataclasses.replace(
                        rec,
                        raw_eeg=raw_csd,
                        ch_names=keep,
                        mni_pos=rec.mni_pos[keep_idx],
                    )
                )
        except Exception:
            continue
    return out


def _csn_powerlaw_alpha(ev_desc: np.ndarray) -> tuple[float, float, int]:
    """Exact Clauset-Shalizi-Newman (2009) power-law tail exponent alpha (matches mech_interp/01)."""
    ev = ev_desc[ev_desc > 1e-12]
    n = len(ev)
    if n < 15:
        return float("nan"), float("nan"), 0
    best_ks = float("inf")
    best_alpha = float("nan")
    best_k = 0
    log_ev = np.log(ev)
    for k in range(max(10, int(0.05 * n)), int(0.90 * n)):
        xmin = ev[k - 1]
        tail_log = log_ev[:k]
        denom = float(np.sum(tail_log - np.log(xmin)))
        if denom <= 1e-12:
            continue
        alpha = 1.0 + k / denom
        cdf_emp = np.arange(1, k + 1) / k
        cdf_mod = 1.0 - (ev[:k] / xmin) ** (1.0 - alpha)
        ks = float(np.max(np.abs(cdf_emp - cdf_mod[::-1])))
        if ks < best_ks:
            best_ks = ks
            best_alpha = alpha
            best_k = k
    return float(best_alpha), float(best_ks), int(best_k)


# =============================================================================
# STAGE 1: Core Multi-Cohort Benchmarks
# =============================================================================
def run_stage1(data_root: Path, max_subjects: int | None = None) -> dict[str, Any]:
    t0 = time.perf_counter()
    results: dict[str, Any] = {
        "model": "mind_eeg_large",
        "overlap_audit": {
            "erp_core": "strictly_zero_overlap",
            "bnci2014_009": "strictly_zero_overlap",
            "eegbci": "overlapping_via_ds004362_table9",
        },
        "erp_core": {},
        "disjoint_montage_p3": {},
        "fewshot_p3": {},
        "bnci2014_009": {},
        "eegbci": {},
    }

    subs = list(range(1, max_subjects + 1)) if max_subjects else None
    n8_set = {f"sub-{i:03d}" for i in NEURALBENCH_TEST_SUBJECTS}

    p3_recs_cached: list[SubjectRecording] | None = None
    p3_feats_cached: dict[str, Any] | None = None

    for task_name, cfg in ERP_CORE_CANONICAL.items():
        print(f"[Stage 1] ERP CORE {task_name}...", flush=True)
        recs = load_erpcore_task(task_name, subjects=subs, data_root=data_root, guard_railed_channels=True)
        tmin = float(cfg["fm_tmin"])
        dur = float(cfg["fm_duration"])
        task_res: dict[str, Any] = {}

        for mkey in ("mind_eeg_large", "mind_eeg_large_rand"):
            want_attn = (mkey == "mind_eeg_large") and (task_name in ("P3", "N170", "N2pc", "MMN"))
            feats = extract_fm_features(
                recs, mkey, tmin=tmin, duration=dur, batch_size=32, return_tokens_for_attn=want_attn
            )
            m_entry: dict[str, Any] = {
                "n_params": feats["n_params"],
                "ms_per_trial": feats["ms_per_trial"],
                "inference_s": feats["inference_s"],
                "preprocess_s": feats["preprocess_s"],
                "cross_mean": _pack_eval(
                    evaluate_feature_matrix(feats["X_mean"], feats["y"], feats["subject_ids"], mode="cross_subject")
                ),
                "cross_struct": _pack_eval(
                    evaluate_feature_matrix(feats["X_struct"], feats["y"], feats["subject_ids"], mode="cross_subject")
                ),
                "within_mean": _pack_eval(
                    evaluate_feature_matrix(feats["X_mean"], feats["y"], feats["subject_ids"], mode="within_subject")
                ),
                "within_struct": _pack_eval(
                    evaluate_feature_matrix(feats["X_struct"], feats["y"], feats["subject_ids"], mode="within_subject")
                ),
            }
            if "X_cls" in feats:
                m_entry["cross_cls"] = _pack_eval(
                    evaluate_feature_matrix(feats["X_cls"], feats["y"], feats["subject_ids"], mode="cross_subject")
                )
                m_entry["within_cls"] = _pack_eval(
                    evaluate_feature_matrix(feats["X_cls"], feats["y"], feats["subject_ids"], mode="within_subject")
                )
            if task_name in ("N170", "ERN", "LRP", "MMN", "N400") and max_subjects is None:
                m_entry["holdout_n8_struct"] = _eval_holdout_n8(
                    feats["X_struct"], feats["y"], feats["subject_ids"], n8_set
                )
                m_entry["holdout_n8_mean"] = _eval_holdout_n8(
                    feats["X_mean"], feats["y"], feats["subject_ids"], n8_set
                )
                if "X_cls" in feats:
                    m_entry["holdout_n8_cls"] = _eval_holdout_n8(
                        feats["X_cls"], feats["y"], feats["subject_ids"], n8_set
                    )
            if want_attn and "tokens" in feats:
                attn_ev = evaluate_attentive_probe(
                    feats["tokens"], feats["y"], feats["subject_ids"], mode="cross_subject",
                    max_epochs=10 if max_subjects else 30,
                )
                m_entry["cross_attn"] = _pack_eval(attn_ev)

            task_res[mkey] = m_entry
            print(
                f"  {task_name} {mkey}: cross_mean={m_entry['cross_mean']['mean_auroc']:.3f} "
                f"cross_cls={m_entry.get('cross_cls', {}).get('mean_auroc', float('nan')):.3f} "
                f"cross_struct={m_entry['cross_struct']['mean_auroc']:.3f} "
                f"within_struct={m_entry['within_struct']['mean_auroc']:.3f}",
                flush=True,
            )

            if task_name == "P3" and mkey == "mind_eeg_large":
                p3_feats_cached = feats

        # 3-seed random-init audit on P3 & N2pc
        if task_name in ("P3", "N2pc"):
            seed_aucs = []
            for rseed in (12345, 23456, 34567):
                fr = extract_fm_features(recs, "mind_eeg_large_rand", tmin=tmin, duration=dur, batch_size=32, random_seed=rseed)
                evr = _pack_eval(evaluate_feature_matrix(fr["X_struct"], fr["y"], fr["subject_ids"], mode="cross_subject"))
                seed_aucs.append(evr["mean_auroc"])
            task_res["mind_eeg_large_rand_3seed"] = {
                "seeds": [12345, 23456, 34567],
                "cross_struct_aurocs": seed_aucs,
                "mean_auroc": float(np.mean(seed_aucs)),
                "std_auroc": float(np.std(seed_aucs, ddof=1)),
            }

        # 4.0 s and 8.0 s context on P3
        if task_name == "P3":
            for ctx_s in (4.0, 8.0):
                fc = extract_fm_features(recs, "mind_eeg_large", tmin=tmin, duration=dur, context_sec=ctx_s, batch_size=12)
                task_res[f"mind_eeg_large_ctx{int(ctx_s)}s"] = {
                    "cross_mean": _pack_eval(evaluate_feature_matrix(fc["X_mean"], fc["y"], fc["subject_ids"], mode="cross_subject")),
                    "cross_struct": _pack_eval(evaluate_feature_matrix(fc["X_struct"], fc["y"], fc["subject_ids"], mode="cross_subject")),
                    "cross_cls": _pack_eval(evaluate_feature_matrix(fc["X_cls"], fc["y"], fc["subject_ids"], mode="cross_subject")),
                }
            p3_recs_cached = recs
        else:
            del recs
        results["erp_core"][task_name] = task_res
        _save_json(OUT_DIR / "mind_eeg_stage1_v1.json", results)
        gc.collect()

    # Disjoint 15-ch Montage Transfer (Montage A -> Montage B on P3, Fig F2B)
    if p3_recs_cached is not None and len(p3_recs_cached) >= 2:
        print("[Stage 1] Disjoint 15-ch Montage Transfer on P3...", flush=True)
        ch_all = p3_recs_cached[0].ch_names
        idx_a = list(range(0, len(ch_all), 2))
        idx_b = list(range(1, len(ch_all), 2))
        recs_a, recs_b = [], []
        for rec in p3_recs_cached:
            ra = rec.raw_eeg.copy().pick([ch_all[i] for i in idx_a])
            rb = rec.raw_eeg.copy().pick([ch_all[i] for i in idx_b])
            recs_a.append(dataclasses.replace(rec, raw_eeg=ra, ch_names=[ch_all[i] for i in idx_a], mni_pos=rec.mni_pos[idx_a]))
            recs_b.append(dataclasses.replace(rec, raw_eeg=rb, ch_names=[ch_all[i] for i in idx_b], mni_pos=rec.mni_pos[idx_b]))
        fa = extract_fm_features(recs_a, "mind_eeg_large", tmin=0.0, duration=1.0, batch_size=32)
        fb = extract_fm_features(recs_b, "mind_eeg_large", tmin=0.0, duration=1.0, batch_size=32)
        # Cross-subject A->B using channel-invariant X_mean and X_cls
        for rep_key in ("X_mean", "X_cls"):
            Xa, Xb, yv, sv = fa[rep_key], fb[rep_key], fa["y"], fa["subject_ids"]
            gkf = GroupKFold(n_splits=min(5, len(np.unique(sv))))
            probs_ab = np.zeros(len(yv), dtype=np.float64)
            for tr, te in gkf.split(Xa, yv, groups=sv):
                sc = StandardScaler().fit(Xa[tr])
                clf = LogisticRegression(C=0.01, class_weight="balanced", max_iter=500).fit(sc.transform(Xa[tr]), yv[tr])
                probs_ab[te] = clf.predict_proba(sc.transform(Xb[te]))[:, 1]
            per_sub = {str(sb): float(roc_auc_score(yv[sv == sb], probs_ab[sv == sb])) for sb in np.unique(sv) if len(np.unique(yv[sv == sb])) == 2}
            results["disjoint_montage_p3"][rep_key] = {
                "mean_auroc": float(np.mean(list(per_sub.values()))),
                "per_subject_auroc": per_sub,
            }

    # Few-shot learning curve on P3 (N_train cross-subject, Fig F1D)
    if p3_feats_cached is not None and len(np.unique(p3_feats_cached["subject_ids"])) >= 10:
        print("[Stage 1] Few-shot N_train curve on P3...", flush=True)
        Xs, yv, sv = p3_feats_cached["X_struct"], p3_feats_cached["y"], p3_feats_cached["subject_ids"]
        u_subs = np.unique(sv)
        rng = np.random.default_rng(42)
        few_res = {}
        for n_tr in (2, 4, 8, 16, 32):
            if n_tr >= len(u_subs):
                continue
            rep_aucs = []
            for rep in range(5):
                perm = rng.permutation(u_subs)
                tr_s = set(perm[:n_tr])
                te_s = set(perm[n_tr:])
                tr_m = np.isin(sv, list(tr_s))
                te_m = np.isin(sv, list(te_s))
                sc = StandardScaler().fit(Xs[tr_m])
                clf = LogisticRegression(C=0.001, class_weight="balanced", max_iter=300).fit(sc.transform(Xs[tr_m]), yv[tr_m])
                p = clf.predict_proba(sc.transform(Xs[te_m]))[:, 1]
                s_aucs = [float(roc_auc_score(yv[te_m][sv[te_m] == sb], p[sv[te_m] == sb])) for sb in te_s if len(np.unique(yv[te_m][sv[te_m] == sb])) == 2]
                rep_aucs.append(float(np.mean(s_aucs)))
            few_res[str(n_tr)] = {"mean_auroc": float(np.mean(rep_aucs)), "std_auroc": float(np.std(rep_aucs))}
        results["fewshot_p3"] = few_res

    # BNCI2014_009 (strictly zero-overlap g.USBamp P300: LOO + Zero-Shot from ERP CORE P3)
    try:
        print("[Stage 1] BNCI2014_009 (LOO + Zero-Shot from P3)...", flush=True)
        bnci_recs = load_bnci2014_009_p300()
        if max_subjects:
            bnci_recs = bnci_recs[:max_subjects]
        for car_flag, tag in ((False, "unref"), (True, "car")):
            fb = extract_fm_features(bnci_recs, "mind_eeg_large", tmin=0.0, duration=1.0, batch_size=32, car=car_flag)
            if not car_flag:
                results["bnci2014_009"]["loo_struct"] = _pack_eval(
                    evaluate_feature_matrix(fb["X_struct"], fb["y"], fb["subject_ids"], mode="cross_subject", n_splits=len(bnci_recs))
                )
                results["bnci2014_009"]["loo_mean"] = _pack_eval(
                    evaluate_feature_matrix(fb["X_mean"], fb["y"], fb["subject_ids"], mode="cross_subject", n_splits=len(bnci_recs))
                )
                results["bnci2014_009"]["loo_cls"] = _pack_eval(
                    evaluate_feature_matrix(fb["X_cls"], fb["y"], fb["subject_ids"], mode="cross_subject", n_splits=len(bnci_recs))
                )
            # Zero-shot from ERP CORE P3 (using channel-invariant X_mean & X_cls)
            if p3_recs_cached is not None:
                fp3 = extract_fm_features(p3_recs_cached, "mind_eeg_large", tmin=0.0, duration=1.0, batch_size=32, car=car_flag)
                for rk in ("X_mean", "X_cls"):
                    sc = StandardScaler().fit(fp3[rk])
                    clf = LogisticRegression(C=0.01, class_weight="balanced", max_iter=500).fit(sc.transform(fp3[rk]), fp3["y"])
                    p_zs = clf.predict_proba(sc.transform(fb[rk]))[:, 1]
                    per_s = {str(sb): float(roc_auc_score(fb["y"][fb["subject_ids"] == sb], p_zs[fb["subject_ids"] == sb])) for sb in np.unique(fb["subject_ids"]) if len(np.unique(fb["y"][fb["subject_ids"] == sb])) == 2}
                    results["bnci2014_009"][f"zeroshot_{tag}_{rk}"] = {
                        "mean_auroc": float(np.mean(list(per_s.values()))),
                        "per_subject_auroc": per_s,
                    }
        del bnci_recs
        gc.collect()
    except Exception as e:
        results["bnci2014_009"]["error"] = str(e)

    # PhysioNet EEGBCI (overlapping via ds004362 -> flagged MIND-EEG*)
    try:
        print("[Stage 1] PhysioNet EEGBCI (flagged overlapping via ds004362)...", flush=True)
        eegbci_recs = load_eegbci_motor_imagery(max_subjects=max_subjects or 109, exclude_corrupted=True)
        ho_subs = {f"S{i:03d}" for i in get_eegbci_ub_holdout_subjects()}
        for mkey in ("mind_eeg_large", "mind_eeg_large_rand"):
            fe = extract_fm_features(eegbci_recs, mkey, tmin=0.0, duration=4.0, batch_size=16)
            results["eegbci"][mkey] = {
                "overlap_flag": "overlapping_via_ds004362",
                "full_cross_mean": _pack_eval(evaluate_feature_matrix(fe["X_mean"], fe["y"], fe["subject_ids"], mode="cross_subject")),
                "full_cross_struct": _pack_eval(evaluate_feature_matrix(fe["X_struct"], fe["y"], fe["subject_ids"], mode="cross_subject")),
                "full_cross_cls": _pack_eval(evaluate_feature_matrix(fe["X_cls"], fe["y"], fe["subject_ids"], mode="cross_subject")),
                "full_within_struct": _pack_eval(evaluate_feature_matrix(fe["X_struct"], fe["y"], fe["subject_ids"], mode="within_subject")),
            }
            if max_subjects is None:
                results["eegbci"][mkey]["holdout_n20_struct"] = _eval_holdout_n8(fe["X_struct"], fe["y"], fe["subject_ids"], ho_subs)
                results["eegbci"][mkey]["holdout_n20_mean"] = _eval_holdout_n8(fe["X_mean"], fe["y"], fe["subject_ids"], ho_subs)
        # 21-ch Surface Laplacian CSD
        csd_recs = _apply_csd_21ch(eegbci_recs)
        if len(csd_recs) >= 2:
            f_csd = extract_fm_features(csd_recs, "mind_eeg_large", tmin=0.0, duration=4.0, batch_size=16)
            results["eegbci"]["mind_eeg_large_csd21"] = {
                "full_cross_mean": _pack_eval(evaluate_feature_matrix(f_csd["X_mean"], f_csd["y"], f_csd["subject_ids"], mode="cross_subject")),
                "full_cross_struct": _pack_eval(evaluate_feature_matrix(f_csd["X_struct"], f_csd["y"], f_csd["subject_ids"], mode="cross_subject")),
            }
            if max_subjects is None:
                results["eegbci"]["mind_eeg_large_csd21"]["holdout_n20_struct"] = _eval_holdout_n8(
                    f_csd["X_struct"], f_csd["y"], f_csd["subject_ids"], ho_subs
                )
        del eegbci_recs, csd_recs
        gc.collect()
    except Exception as e:
        results["eegbci"]["error"] = str(e)

    results["elapsed_s"] = round(time.perf_counter() - t0, 2)
    out_path = OUT_DIR / "mind_eeg_stage1_v1.json"
    _save_json(out_path, results)
    print(f"[Stage 1] Saved {out_path} in {results['elapsed_s']} s", flush=True)
    return results


# =============================================================================
# STAGE 2: Diagnostic Controls, Psychometrics, Ocular Erasure, Biometrics
# =============================================================================
def run_stage2(data_root: Path, max_subjects: int | None = None) -> dict[str, Any]:
    t0 = time.perf_counter()
    device = get_device()
    results: dict[str, Any] = {
        "model": "mind_eeg_large",
        "p3_psychometrics": {},
        "phase_scramble": {},
        "eog_regressed": {},
        "leace_inlp_n40": {},
        "onset_shift_p3": {},
        "biometric_persistence": {},
    }
    subs = list(range(1, max_subjects + 1)) if max_subjects else None

    recs_p3 = load_erpcore_task("P3", subjects=subs, data_root=data_root, guard_railed_channels=True)
    recs_n2 = load_erpcore_task("N2pc", subjects=subs, data_root=data_root, guard_railed_channels=True)

    # 1. Phase-scrambling across P3, N170, N2pc, MMN
    p3_feats_int = None
    n2_feats_int = None
    for task_name in ("P3", "N170", "N2pc", "MMN"):
        print(f"[Stage 2] Phase-scrambling on {task_name}...", flush=True)
        cfg = ERP_CORE_CANONICAL[task_name]
        recs = recs_p3 if task_name == "P3" else (recs_n2 if task_name == "N2pc" else load_erpcore_task(task_name, subjects=subs, data_root=data_root, guard_railed_channels=True))
        tmin, dur = float(cfg["fm_tmin"]), float(cfg["fm_duration"])
        fi = extract_fm_features(recs, "mind_eeg_large", tmin=tmin, duration=dur, batch_size=32)
        fs = extract_fm_features(_phase_scramble_recordings(recs, task_name, seed=12345), "mind_eeg_large", tmin=tmin, duration=dur, batch_size=32)
        results["phase_scramble"][task_name] = {
            "intact_cross_struct": _pack_eval(evaluate_feature_matrix(fi["X_struct"], fi["y"], fi["subject_ids"], mode="cross_subject")),
            "scrambled_cross_struct": _pack_eval(evaluate_feature_matrix(fs["X_struct"], fs["y"], fs["subject_ids"], mode="cross_subject")),
            "intact_cross_mean": _pack_eval(evaluate_feature_matrix(fi["X_mean"], fi["y"], fi["subject_ids"], mode="cross_subject")),
            "scrambled_cross_mean": _pack_eval(evaluate_feature_matrix(fs["X_mean"], fs["y"], fs["subject_ids"], mode="cross_subject")),
            "intact_cross_cls": _pack_eval(evaluate_feature_matrix(fi["X_cls"], fi["y"], fi["subject_ids"], mode="cross_subject")),
            "scrambled_cross_cls": _pack_eval(evaluate_feature_matrix(fs["X_cls"], fs["y"], fs["subject_ids"], mode="cross_subject")),
        }
        if task_name == "P3":
            p3_feats_int = fi
        elif task_name == "N2pc":
            n2_feats_int = fi

    # 2. EOG-regressed P3 & N2pc
    for tname, recs in (("P3", recs_p3), ("N2pc", recs_n2)):
        print(f"[Stage 2] EOG-regressed {tname}...", flush=True)
        recs_clean = _regress_eog_recordings(recs, tname, data_root)
        fc = extract_fm_features(recs_clean, "mind_eeg_large", tmin=0.0, duration=1.0, batch_size=32)
        results["eog_regressed"][tname] = {
            "cross_mean": _pack_eval(evaluate_feature_matrix(fc["X_mean"], fc["y"], fc["subject_ids"], mode="cross_subject")),
            "cross_cls": _pack_eval(evaluate_feature_matrix(fc["X_cls"], fc["y"], fc["subject_ids"], mode="cross_subject")),
            "cross_struct": _pack_eval(evaluate_feature_matrix(fc["X_struct"], fc["y"], fc["subject_ids"], mode="cross_subject")),
        }

    # 3. P3 Psychometrics (Table T3: r_SB, d_z, SNR/SME, Power N=12 K=10/20, Partial r vs Pz, RT rho)
    assert p3_feats_int is not None
    print("[Stage 2] P3 Psychometrics (Table T3)...", flush=True)
    Xs, y_p3, s_p3 = p3_feats_int["X_struct"], p3_feats_int["y"], p3_feats_int["subject_ids"]
    u_subs = np.unique(s_p3)
    gkf = GroupKFold(n_splits=min(5, len(u_subs)))
    oof_scores = np.zeros(len(y_p3), dtype=np.float64)
    for tr, te in gkf.split(Xs, y_p3, groups=s_p3):
        sc = StandardScaler().fit(Xs[tr])
        clf = LogisticRegression(C=1e-3, class_weight="balanced", max_iter=500).fit(sc.transform(Xs[tr]), y_p3[tr])
        oof_scores[te] = clf.decision_function(sc.transform(Xs[te]))

    # Compute Pz P300 amplitude (300-600 ms) & RT per trial from BIDS events.tsv
    pz_vals, rt_vals = [], []
    for rec in recs_p3:
        raw_c = rec.raw_eeg.copy().filter(0.1, 30.0, verbose=False)
        sf = float(raw_c.info["sfreq"])
        pz_i = raw_c.ch_names.index("Pz") if "Pz" in raw_c.ch_names else 0
        dat = raw_c.get_data()[pz_i] * 1e6
        ev_fp = data_root / "P3" / rec.subject_id / "eeg" / f"{rec.subject_id}_task-P3_events.tsv"
        resp_onsets = np.array([], dtype=np.float64)
        if ev_fp.exists():
            df_ev = pd.read_csv(ev_fp, sep="\t")
            resp_onsets = df_ev[df_ev["trial_type"] == "response"]["onset"].to_numpy(dtype=np.float64)
        for tev in rec.event_times_s:
            b0, b1 = int((tev - 0.2) * sf), int(tev * sf)
            w0, w1 = int((tev + 0.3) * sf), int((tev + 0.6) * sf)
            base = float(dat[max(0, b0):max(1, b1)].mean()) if b1 > b0 else 0.0
            amp = float(dat[max(0, w0):min(len(dat), w1)].mean()) - base
            pz_vals.append(amp)
            rt_val = float("nan")
            if len(resp_onsets) > 0:
                idx = int(np.searchsorted(resp_onsets, tev + 0.10))
                if idx < len(resp_onsets):
                    dt_r = float(resp_onsets[idx] - tev)
                    if 0.10 <= dt_r <= 1.50:
                        rt_val = dt_r
            rt_vals.append(rt_val)
    pz_arr = np.asarray(pz_vals, dtype=np.float64)
    rt_arr = np.asarray(rt_vals, dtype=np.float64)

    sub_diffs, sub_smes, sub_aucs, sub_pz_diffs, sub_rt_rhos = [], [], [], [], []
    rng = np.random.default_rng(42)
    for sb in u_subs:
        m = s_p3 == sb
        sc_m, y_m, pz_m, rt_m = oof_scores[m], y_p3[m], pz_arr[m], rt_arr[m]
        if len(np.unique(y_m)) < 2:
            continue
        sub_aucs.append(float(roc_auc_score(y_m, sc_m)))
        s1, s0 = sc_m[y_m == 1], sc_m[y_m == 0]
        diff = float(s1.mean() - s0.mean())
        sme = float(np.sqrt(s1.var(ddof=1) / max(1, len(s1)) + s0.var(ddof=1) / max(1, len(s0))))
        sub_diffs.append(diff)
        sub_smes.append(sme)
        sub_pz_diffs.append(float(pz_m[y_m == 1].mean() - pz_m[y_m == 0].mean()))
        tgt_ok = (y_m == 1) & np.isfinite(rt_m) & (rt_m > 0.1) & (rt_m < 1.5)
        if tgt_ok.sum() >= 8:
            rho, _ = stats.spearmanr(sc_m[tgt_ok], rt_m[tgt_ok])
            if np.isfinite(rho):
                sub_rt_rhos.append(float(rho))

    # 500-iter Spearman-Brown split-half reliability
    r_sb_list = []
    if len(u_subs) >= 5:
        for _ in range(200):
            h1, h2 = [], []
            for sb in u_subs:
                m = s_p3 == sb
                s1 = oof_scores[m & (y_p3 == 1)]
                s0 = oof_scores[m & (y_p3 == 0)]
                if len(s1) < 2 or len(s0) < 2:
                    continue
                p1, p0 = rng.permutation(len(s1)), rng.permutation(len(s0))
                h1.append(float(s1[p1[::2]].mean() - s0[p0[::2]].mean()))
                h2.append(float(s1[p1[1::2]].mean() - s0[p0[1::2]].mean()))
            if len(h1) >= 4:
                r_half = float(np.corrcoef(h1, h2)[0, 1])
                if np.isfinite(r_half):
                    r_sb_list.append(2.0 * r_half / (1.0 + r_half))

    # 400-iter bootstrap power at N=12, K=10 and K=20
    pow_res = {}
    if len(u_subs) >= 12:
        for K in (10, 20):
            hits = 0
            for _ in range(400):
                chosen = rng.choice(u_subs, size=12, replace=True)
                ds = []
                for sb in chosen:
                    m = s_p3 == sb
                    s1 = oof_scores[m & (y_p3 == 1)]
                    s0 = oof_scores[m & (y_p3 == 0)]
                    k1, k0 = min(K, len(s1)), min(K, len(s0))
                    ds.append(float(rng.choice(s1, k1, replace=False).mean() - rng.choice(s0, k0, replace=False).mean()))
                _, pv = stats.ttest_1samp(ds, 0.0)
                if np.isfinite(pv) and pv < 0.05 and float(np.mean(ds)) > 0:
                    hits += 1
            pow_res[f"K{K}"] = 100.0 * hits / 400.0

    diffs_arr = np.asarray(sub_diffs)
    dz = float(diffs_arr.mean() / np.maximum(diffs_arr.std(ddof=1), 1e-8)) if len(diffs_arr) > 1 else float("nan")
    snr_sme = float(diffs_arr.mean() / np.maximum(np.sqrt(np.mean(np.asarray(sub_smes) ** 2)), 1e-8)) if sub_smes else float("nan")
    r_raw_pz = float(np.corrcoef(diffs_arr, sub_pz_diffs)[0, 1]) if len(diffs_arr) >= 4 else float("nan")
    results["p3_psychometrics"] = {
        "cross_auroc": float(np.mean(sub_aucs)),
        "split_half_rsb": float(np.median(r_sb_list)) if r_sb_list else float("nan"),
        "cohen_dz": dz,
        "snr_over_sme": snr_sme,
        "power_n12": pow_res,
        "r_vs_raw_pz": r_raw_pz,
        "mean_rt_spearman_rho": float(np.mean(sub_rt_rhos)) if sub_rt_rhos else float("nan"),
        "rt_ttest_p": float(stats.ttest_1samp(sub_rt_rhos, 0.0)[1]) if len(sub_rt_rhos) >= 4 else float("nan"),
    }

    # 4. N=40 5-fold Oblique LEACE (r=2) & Standardized INLP (r=32) on P3
    print("[Stage 2] 5-fold Oblique LEACE (r=2) & Standardized INLP (r=32) on P3...", flush=True)
    try:
        veog_p3, heog_p3 = extract_eog_ptp_from_bids(recs_p3, "P3", tmin=0.0, duration=1.0)
        Z_eog = np.column_stack([veog_p3, heog_p3]).astype(np.float32)
        for rep_key in ("X_mean", "X_cls"):
            X_rep = p3_feats_int[rep_key]
            base_r2, _ = gpu_ridge_cv_r2(X_rep, within_subject_demean(veog_p3, s_p3), s_p3, device)
            # 5-fold out-of-fold LEACE (r=2) and INLP (r=32)
            gkf5 = GroupKFold(n_splits=min(5, len(u_subs)))
            X_leace = np.zeros_like(X_rep)
            X_inlp = np.zeros_like(X_rep)
            for tr, te in gkf5.split(X_rep, y_p3, groups=s_p3):
                mu_x, W_ob, V_out = fit_true_mahalanobis_leace_projector(X_rep[tr], Z_eog[tr], device)
                X_leace[te] = apply_leace_operator(X_rep[te], mu_x, W_ob, V_out)
                # Standardized rank-32 Ridge INLP
                sc = StandardScaler().fit(X_rep[tr])
                Xtr_c = sc.transform(X_rep[tr]).astype(np.float64)
                Xte_c = sc.transform(X_rep[te]).astype(np.float64)
                z_tr = within_subject_demean(veog_p3[tr], s_p3[tr])
                P_cur = np.eye(Xtr_c.shape[1], dtype=np.float64)
                for _ in range(32):
                    w = Ridge(alpha=5000.0).fit(Xtr_c @ P_cur, z_tr).coef_.astype(np.float64)
                    wn = np.linalg.norm(w)
                    if wn < 1e-10:
                        break
                    u = w / wn
                    P_cur = P_cur @ (np.eye(len(u)) - np.outer(u, u))
                X_inlp[te] = (Xte_c @ P_cur).astype(np.float32)
            leace_r2, _ = gpu_ridge_cv_r2(X_leace, within_subject_demean(veog_p3, s_p3), s_p3, device)
            inlp_r2, _ = gpu_ridge_cv_r2(X_inlp, within_subject_demean(veog_p3, s_p3), s_p3, device)
            results["leace_inlp_n40"][rep_key] = {
                "base_veog_r2": float(base_r2),
                "leace_r2_veog_r2": float(leace_r2),
                "inlp_r32_veog_r2": float(inlp_r2),
                "leace_p3_auroc": _pack_eval(evaluate_feature_matrix(X_leace, y_p3, s_p3, mode="cross_subject"))["mean_auroc"],
                "inlp_p3_auroc": _pack_eval(evaluate_feature_matrix(X_inlp, y_p3, s_p3, mode="cross_subject"))["mean_auroc"],
            }
    except Exception as e:
        results["leace_inlp_n40"]["error"] = str(e)

    # 5. Real-EEG Onset-Shift Seam Causality on P3 (Delta_t = 0..250 ms)
    print("[Stage 2] Onset-shift causality on P3...", flush=True)
    for dt_ms in (0, 50, 100, 150, 200, 250):
        f_dt = extract_fm_features(recs_p3, "mind_eeg_large", tmin=dt_ms / 1000.0, duration=1.0, batch_size=32)
        results["onset_shift_p3"][f"{dt_ms}ms"] = _pack_eval(
            evaluate_feature_matrix(f_dt["X_struct"], f_dt["y"], f_dt["subject_ids"], mode="cross_subject")
        )["mean_auroc"]

    # 6. Biometric Persistence (40-way Subject-ID: P3->N2pc cross-session & within-P3 5-fold)
    assert n2_feats_int is not None
    print("[Stage 2] Biometric 40-way Subject-ID persistence...", flush=True)
    if len(u_subs) >= 2:
        for mode_tag, mkey, seeds in (("pretrained", "mind_eeg_large", [12345]), ("random_init_3seed", "mind_eeg_large_rand", [12345, 23456, 34567])):
            within_accs, cross_accs = [], []
            for sd in seeds:
                fp = p3_feats_int if mkey == "mind_eeg_large" else extract_fm_features(recs_p3, mkey, tmin=0.0, duration=1.0, batch_size=32, random_seed=sd)
                fn = n2_feats_int if mkey == "mind_eeg_large" else extract_fm_features(recs_n2, mkey, tmin=0.0, duration=1.0, batch_size=32, random_seed=sd)
                # Within-P3 5-fold stratified Subject-ID on X_mean
                Xp, sp = fp["X_mean"], fp["subject_ids"]
                skf = StratifiedKFold(n_splits=min(5, int(np.min(np.unique(sp, return_counts=True)[1]))), shuffle=True, random_state=42)
                preds_w = np.empty_like(sp)
                for tr, te in skf.split(Xp, sp):
                    sc = StandardScaler().fit(Xp[tr])
                    clf = LogisticRegression(C=1.0, max_iter=500).fit(sc.transform(Xp[tr]), sp[tr])
                    preds_w[te] = clf.predict(sc.transform(Xp[te]))
                within_accs.append(float(100.0 * np.mean(preds_w == sp)))
                # Cross-session P3 -> N2pc Subject-ID
                shared = set(sp) & set(fn["subject_ids"])
                mp = np.isin(sp, list(shared))
                mn = np.isin(fn["subject_ids"], list(shared))
                sc = StandardScaler().fit(Xp[mp])
                clf = LogisticRegression(C=1.0, max_iter=500).fit(sc.transform(Xp[mp]), sp[mp])
                pred_n = clf.predict(sc.transform(fn["X_mean"][mn]))
                cross_accs.append(float(100.0 * np.mean(pred_n == fn["subject_ids"][mn])))
            results["biometric_persistence"][mode_tag] = {
                "within_p3_acc_pct": float(np.mean(within_accs)),
                "cross_p3_to_n2pc_acc_pct": float(np.mean(cross_accs)),
                "within_seeds": within_accs,
                "cross_seeds": cross_accs,
            }

    results["elapsed_s"] = round(time.perf_counter() - t0, 2)
    out_path = OUT_DIR / "mind_eeg_stage2_v1.json"
    _save_json(out_path, results)
    print(f"[Stage 2] Saved {out_path} in {results['elapsed_s']} s", flush=True)
    return results


# =============================================================================
# STAGE 3: Symmetric Cleaned Two-Phase LP-FT Adaptation
# =============================================================================
def _run_lpft_cv(
    recs: list[SubjectRecording],
    tmin: float,
    dur: float,
    device: torch.device,
    holdout_subs: set[str] | None = None,
    epochs: int = 8,
) -> dict[str, Any]:
    spec = FM_SPECS["mind_eeg_large"]
    X_list, y_list, s_list = [], [], []
    ch_names = [c.rstrip(".") for c in recs[0].ch_names]
    for rec in recs:
        Xs, ys, _ = _preprocess_recording_for_spec(rec, spec, tmin=tmin, duration=dur, car=False)
        X_list.append(Xs)
        y_list.append(ys)
        s_list.append(np.full(len(ys), rec.subject_id, dtype=object))
    X_all = np.concatenate(X_list, axis=0)
    y_all = np.concatenate(y_list, axis=0)
    s_all = np.concatenate(s_list, axis=0)

    if holdout_subs is not None:
        te_m = np.isin(s_all, list(holdout_subs))
        splits = [(np.where(~te_m)[0], np.where(te_m)[0])]
    else:
        gkf = GroupKFold(n_splits=min(5, len(np.unique(s_all))))
        splits = list(gkf.split(X_all, y_all, groups=s_all))

    all_probs = np.full(len(y_all), np.nan, dtype=np.float64)
    for fold, (tr, te) in enumerate(splits):
        model, _ = _build_fm_model("mind_eeg_large", n_chans=X_all.shape[1], n_times=X_all.shape[2], device=device)
        for p in model.parameters():
            p.requires_grad = False
        head = nn.Linear(model.embed_dim, 2).to(device)
        counts = np.bincount(y_all[tr], minlength=2).astype(np.float32)
        w_cls = torch.tensor(counts.sum() / (2.0 * np.maximum(counts, 1.0)), device=device)
        crit = nn.CrossEntropyLoss(weight=w_cls)

        # Phase 1: Linear-probe head warmup (3 epochs)
        opt1 = torch.optim.AdamW(head.parameters(), lr=2e-3, weight_decay=1e-2)
        for ep in range(min(3, epochs)):
            model.eval()
            head.train()
            perm = np.random.default_rng(100 * fold + ep).permutation(len(tr))
            for i in range(0, len(tr), 32):
                idx = tr[perm[i : i + 32]]
                xb = torch.from_numpy(X_all[idx]).to(device)
                yb = torch.from_numpy(y_all[idx]).long().to(device)
                if xb.shape[-1] < 200:
                    xb = torch.nn.functional.pad(xb, (0, 200 - xb.shape[-1]))
                with torch.no_grad():
                    feat = model.extract_features(xb, ch_names, pooling="last")
                opt1.zero_grad()
                loss = crit(head(feat), yb)
                loss.backward()
                opt1.step()

        # Phase 2: Unfreeze top 2 transformer blocks + cls_query_token
        for p in model.encoder.transformer.layers[-2:].parameters():
            p.requires_grad = True
        model.cls_query_token.requires_grad = True
        opt2 = torch.optim.AdamW(
            [
                {"params": head.parameters(), "lr": 5e-4},
                {"params": [p for p in model.parameters() if p.requires_grad], "lr": 3e-5},
            ],
            weight_decay=1e-2,
        )
        for ep in range(epochs):
            model.train()
            head.train()
            perm = np.random.default_rng(1000 + 100 * fold + ep).permutation(len(tr))
            for i in range(0, len(tr), 32):
                idx = tr[perm[i : i + 32]]
                xb = torch.from_numpy(X_all[idx]).to(device)
                yb = torch.from_numpy(y_all[idx]).long().to(device)
                if xb.shape[-1] < 200:
                    xb = torch.nn.functional.pad(xb, (0, 200 - xb.shape[-1]))
                opt2.zero_grad()
                feat = model.extract_features(xb, ch_names, pooling="last")
                loss = crit(head(feat), yb)
                loss.backward()
                opt2.step()

        model.eval()
        head.eval()
        pf = []
        with torch.no_grad():
            for i in range(0, len(te), 32):
                xb = torch.from_numpy(X_all[te[i : i + 32]]).to(device)
                if xb.shape[-1] < 200:
                    xb = torch.nn.functional.pad(xb, (0, 200 - xb.shape[-1]))
                feat = model.extract_features(xb, ch_names, pooling="last")
                pf.append(torch.softmax(head(feat), dim=-1)[:, 1].cpu().numpy())
        all_probs[te] = np.concatenate(pf, axis=0)
        del model, head
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    eval_subs = sorted(holdout_subs) if holdout_subs is not None else list(np.unique(s_all))
    per_sub = {}
    for sb in eval_subs:
        m = (s_all == sb) & np.isfinite(all_probs)
        if m.sum() >= 4 and len(np.unique(y_all[m])) == 2:
            per_sub[str(sb)] = float(roc_auc_score(y_all[m], all_probs[m]))
    vals = list(per_sub.values())
    return {
        "mean_auroc": float(np.mean(vals)) if vals else float("nan"),
        "sem_auroc": float(np.std(vals, ddof=1) / np.sqrt(len(vals))) if len(vals) > 1 else 0.0,
        "n_subjects": len(vals),
        "per_subject_auroc": per_sub,
    }


def run_stage3(data_root: Path, max_subjects: int | None = None) -> dict[str, Any]:
    t0 = time.perf_counter()
    device = get_device()
    results: dict[str, Any] = {"model": "mind_eeg_large", "lpft": {}}
    subs = list(range(1, max_subjects + 1)) if max_subjects else None
    ep = 2 if max_subjects else 8

    for tname, use_eogreg, use_n8 in (("P3", True, False), ("N2pc", True, False), ("MMN", False, True)):
        print(f"[Stage 3] LP-FT on {tname} (eogreg={use_eogreg}, holdout_n8={use_n8})...", flush=True)
        recs = load_erpcore_task(tname, subjects=subs, data_root=data_root, guard_railed_channels=True)
        if use_eogreg:
            recs = _regress_eog_recordings(recs, tname, data_root)
        ho = {f"sub-{i:03d}" for i in NEURALBENCH_TEST_SUBJECTS} if (use_n8 and max_subjects is None) else None
        results["lpft"][tname] = _run_lpft_cv(recs, tmin=0.0, dur=1.0, device=device, holdout_subs=ho, epochs=ep)
        print(f"  {tname} LP-FT: {results['lpft'][tname]['mean_auroc']:.3f}", flush=True)
        _save_json(OUT_DIR / "mind_eeg_stage3_v1.json", results)

    # 21-ch CSD Motor Imagery N=20 holdout (flagged overlapping via ds004362)
    try:
        print("[Stage 3] LP-FT on 21-ch CSD Motor Imagery (flagged overlapping via ds004362)...", flush=True)
        eegbci_recs = load_eegbci_motor_imagery(max_subjects=max_subjects or 109, exclude_corrupted=True)
        csd_recs = _apply_csd_21ch(eegbci_recs)
        ho20 = {f"S{i:03d}" for i in get_eegbci_ub_holdout_subjects()} if max_subjects is None else None
        results["lpft"]["motor21_csd"] = _run_lpft_cv(csd_recs, tmin=0.0, dur=4.0, device=device, holdout_subs=ho20, epochs=ep)
        results["lpft"]["motor21_csd"]["overlap_flag"] = "overlapping_via_ds004362"
    except Exception as e:
        results["lpft"]["motor21_csd_error"] = str(e)

    results["elapsed_s"] = round(time.perf_counter() - t0, 2)
    out_path = OUT_DIR / "mind_eeg_stage3_v1.json"
    _save_json(out_path, results)
    print(f"[Stage 3] Saved {out_path} in {results['elapsed_s']} s", flush=True)
    return results


# =============================================================================
# STAGE 4: White-Box Mechanistic Interpretability & 3-Domain Inverse Projection
# =============================================================================
def run_stage4(data_root: Path, max_subjects: int | None = None) -> dict[str, Any]:
    t0 = time.perf_counter()
    device = get_device()
    results: dict[str, Any] = {
        "model": "mind_eeg_large",
        "weight_spectrum": {},
        "first_layer_fft": {},
        "layer_trajectory": [],
        "cross_model_cka": {},
        "inverse_projection_3domain": {},
    }

    model, n_params = _build_fm_model("mind_eeg_large", n_chans=30, n_times=200, device=device)
    results["n_params"] = n_params

    # 1. Weight spectral anatomy (exact CSN HTSR alpha + effective rank + stable rank)
    print("[Stage 4] Weight spectral anatomy (CSN HTSR alpha)...", flush=True)
    per_mat = []
    alphas = []
    for name, p in model.named_parameters():
        if p.ndim == 2 and min(p.shape) >= 64:
            sv = torch.linalg.svdvals(p.detach().float().cpu()).numpy()
            sv2 = sv ** 2
            prob = sv2 / np.maximum(sv2.sum(), 1e-12)
            eff_rank = float(np.exp(-np.sum(prob * np.log(np.maximum(prob, 1e-12)))))
            stable_rank = float(sv2.sum() / np.maximum(sv2[0], 1e-12))
            alpha, ks, k_tail = _csn_powerlaw_alpha(sv2)
            if np.isfinite(alpha):
                alphas.append(alpha)
            per_mat.append(
                {
                    "name": name,
                    "shape": list(p.shape),
                    "csn_alpha": alpha,
                    "csn_ks": ks,
                    "eff_rank": eff_rank,
                    "stable_rank": stable_rank,
                }
            )
    results["weight_spectrum"] = {
        "median_csn_alpha": float(np.median(alphas)) if alphas else float("nan"),
        "mean_csn_alpha": float(np.mean(alphas)) if alphas else float("nan"),
        "n_matrices": len(per_mat),
        "matrices": per_mat,
    }
    print(f"  Median CSN alpha = {results['weight_spectrum']['median_csn_alpha']:.3f} across {len(per_mat)} matrices", flush=True)

    # 2. First-layer patch-embedding FFT spectrum (640 x 200 linear projection at 200 Hz)
    W_patch = model.encoder.to_patch_embedding[0].weight.detach().float().cpu().numpy()  # (640, 200)
    freqs = np.fft.rfftfreq(W_patch.shape[1], d=1.0 / 200.0)
    pwr = np.abs(np.fft.rfft(W_patch, axis=1)) ** 2
    mean_pwr = pwr.mean(axis=0)
    band_fracs = {}
    tot_p = float(mean_pwr[1:].sum()) + 1e-12
    for bname, (f0, f1) in (("delta_0.5_4", (0.5, 4.0)), ("theta_4_8", (4.0, 8.0)), ("alpha_8_13", (8.0, 13.0)), ("beta_13_30", (13.0, 30.0)), ("gamma_30_99", (30.0, 99.5))):
        bm = (freqs >= f0) & (freqs < f1)
        band_fracs[bname] = float(mean_pwr[bm].sum() / tot_p)
    results["first_layer_fft"] = {
        "freqs_hz": [float(f) for f in freqs],
        "mean_power": [float(v) for v in mean_pwr],
        "band_power_fractions": band_fracs,
    }

    # 3. 22-Layer Residual-Stream Trajectory on P3
    print("[Stage 4] 22-layer residual-stream trajectory on P3...", flush=True)
    subs = list(range(1, max_subjects + 1)) if max_subjects else None
    recs = load_erpcore_task("P3", subjects=subs, data_root=data_root, guard_railed_channels=True)
    spec = FM_SPECS["mind_eeg_large"]
    ch_names = [c.rstrip(".") for c in recs[0].ch_names]
    pz_idx = ch_names.index("Pz") if "Pz" in ch_names else 0

    X_list, y_list, s_list = [], [], []
    for rec in recs:
        Xs, ys, _ = _preprocess_recording_for_spec(rec, spec, tmin=0.0, duration=1.0)
        X_list.append(Xs)
        y_list.append(ys)
        s_list.append(np.full(len(ys), rec.subject_id, dtype=object))
    X_all = np.concatenate(X_list, axis=0)
    y_all = np.concatenate(y_list, axis=0)
    s_all = np.concatenate(s_list, axis=0)
    pz_p3 = X_all[:, pz_idx, 60:120].mean(axis=1)  # 300-600 ms at 200 Hz (tmin=0.0)
    veog_p3, _ = extract_eog_ptp_from_bids(recs, "P3", tmin=0.0, duration=1.0)

    from benchmark.mind_eeg.mind import _geometry

    geo = _geometry(tuple(ch_names), "10-5")
    ea = geo.electrode_a_xyz.to(device)
    eb = geo.electrode_b_xyz.to(device)
    ebv = geo.endpoint_b_valid.to(device)
    ra = geo.region_a_membership.to(device)
    rb = geo.region_b_membership.to(device)

    n_layers = len(model.encoder.transformer.layers)
    layer_feats = [[] for _ in range(n_layers + 1)]  # 0 = token embed, 1..22 = transformer blocks

    with torch.no_grad():
        for i in range(0, len(X_all), 32):
            xb = torch.from_numpy(X_all[i : i + 32]).to(device)
            outs = model.encoder(
                eeg=xb,
                electrode_a_xyz=ea,
                electrode_b_xyz=eb,
                endpoint_b_valid=ebv,
                region_a_membership=ra,
                region_b_membership=rb,
                return_output=True,
            )
            for li, t in enumerate(outs):
                layer_feats[li].append(t.detach().mean(dim=1).float().cpu().numpy())

    H_last = None
    for li in range(n_layers + 1):
        H = np.concatenate(layer_feats[li], axis=0)
        auroc = _pack_eval(evaluate_feature_matrix(H, y_all, s_all, mode="cross_subject"))["mean_auroc"]
        pz_r2, _ = gpu_ridge_cv_r2(H, within_subject_demean(pz_p3, s_all), s_all, device)
        veog_r2, _ = gpu_ridge_cv_r2(H, within_subject_demean(veog_p3, s_all), s_all, device)
        results["layer_trajectory"].append(
            {"layer": li, "cross_auroc": float(auroc), "pz_erp_r2": float(pz_r2), "veog_r2": float(veog_r2)}
        )
        print(f"  Layer {li:02d}/{n_layers}: P3_AUROC={auroc:.3f}  Pz_R2={pz_r2:.3f}  VEOG_R2={veog_r2:.3f}", flush=True)
        if li == n_layers:
            H_last = H

    # 4. Cross-Model Platonic CKA (MIND-EEG-Large vs Universal-Brain & REVE-Large on P3)
    assert H_last is not None
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    print("[Stage 4] Cross-model debiased linear CKA vs UB-Base & REVE-Large...", flush=True)
    rng_cka = np.random.default_rng(42)
    sub_idx = rng_cka.choice(len(H_last), size=min(1500, len(H_last)), replace=False)
    for other_k in ("ub_base", "reve_large"):
        try:
            fo = extract_fm_features(recs, other_k, tmin=0.0, duration=1.0, batch_size=32)
            cka_val = float(debiased_linear_cka(H_last[sub_idx], fo["X_mean"][sub_idx]))
            results["cross_model_cka"][f"mind_eeg_large_vs_{other_k}"] = cka_val
            print(f"  CKA(mind_eeg_large, {other_k}) = {cka_val:.4f}", flush=True)
        except Exception as e:
            results["cross_model_cka"][f"mind_eeg_large_vs_{other_k}_error"] = str(e)

    # 5. 3-Domain Inverse Projection (Temporal ERP, Spatial Topo, Spectral PSD) + Rank-1 Subtraction
    print("[Stage 4] 3-Domain Inverse Projection & Rank-1 Subtraction...", flush=True)
    # Build 3 classical EEG target domains on the same trials
    # Temporal: 100 ms binned average across 30 ch -> 300 dims
    dom_temporal = X_all.reshape(len(X_all), X_all.shape[1], 10, 20).mean(axis=-1).reshape(len(X_all), -1)
    # Spatial: P300 window (300-600 ms) topography across 30 ch -> 30 dims
    dom_spatial = X_all[:, :, 60:120].mean(axis=-1)
    # Spectral: log-bandpower (delta/theta/alpha/beta/gamma) across 30 ch -> 150 dims
    psd_f = np.fft.rfftfreq(X_all.shape[-1], d=1.0 / 200.0)
    psd_p = np.abs(np.fft.rfft(X_all, axis=-1)) ** 2
    spec_feats = []
    for f0, f1 in ((0.5, 4), (4, 8), (8, 13), (13, 30), (30, 75)):
        bm = (psd_f >= f0) & (psd_f < f1)
        spec_feats.append(np.log1p(psd_p[:, :, bm].mean(axis=-1)))
    dom_spectral = np.concatenate(spec_feats, axis=1)
    dom_combined = np.concatenate([dom_temporal, dom_spatial, dom_spectral], axis=1)

    inv_res = {}
    gkf5 = GroupKFold(n_splits=min(5, len(np.unique(s_all))))
    for dname, D_mat in (("temporal", dom_temporal), ("spatial", dom_spatial), ("spectral", dom_spectral), ("combined_classical_to_fm", dom_combined)):
        if dname == "combined_classical_to_fm":
            # Forward classical -> FM variance explained (classical invertibility of FM embeddings)
            preds = np.zeros_like(H_last)
            for tr, te in gkf5.split(D_mat, y_all, groups=s_all):
                sc = StandardScaler().fit(D_mat[tr])
                reg = Ridge(alpha=1000.0).fit(sc.transform(D_mat[tr]), H_last[tr])
                preds[te] = reg.predict(sc.transform(D_mat[te]))
            ss_res = float(np.sum((H_last - preds) ** 2))
            ss_tot = float(np.sum((H_last - H_last.mean(axis=0, keepdims=True)) ** 2)) + 1e-12
            inv_res["classical_explains_fm_r2"] = float(1.0 - ss_res / ss_tot)
        else:
            # Inverse FM -> EEG domain reconstruction R^2
            preds = np.zeros_like(D_mat)
            for tr, te in gkf5.split(H_last, y_all, groups=s_all):
                sc = StandardScaler().fit(H_last[tr])
                reg = Ridge(alpha=1000.0).fit(sc.transform(H_last[tr]), D_mat[tr])
                preds[te] = reg.predict(sc.transform(H_last[te]))
            ss_res = float(np.sum((D_mat - preds) ** 2))
            ss_tot = float(np.sum((D_mat - D_mat.mean(axis=0, keepdims=True)) ** 2)) + 1e-12
            inv_res[f"fm_to_{dname}_r2"] = float(1.0 - ss_res / ss_tot)

    # Rank-1 P3-direction subtraction test on H_last (exact frozen-probe & retrained-probe, leak-free)
    base_probs = np.zeros(len(y_all), dtype=np.float64)
    frozen_sub_probs = np.zeros(len(y_all), dtype=np.float64)
    retrained_sub_probs = np.zeros(len(y_all), dtype=np.float64)
    for tr, te in gkf5.split(H_last, y_all, groups=s_all):
        sc = StandardScaler().fit(H_last[tr])
        Xtr_s = sc.transform(H_last[tr])
        Xte_s = sc.transform(H_last[te])
        clf = LogisticRegression(C=0.01, class_weight="balanced", max_iter=500).fit(Xtr_s, y_all[tr])
        base_probs[te] = clf.predict_proba(Xte_s)[:, 1]
        u = clf.coef_[0]
        u = u / (np.linalg.norm(u) + 1e-12)
        Xtr_sub = Xtr_s - np.outer(Xtr_s @ u, u)
        Xte_sub = Xte_s - np.outer(Xte_s @ u, u)
        frozen_sub_probs[te] = clf.predict_proba(Xte_sub)[:, 1]
        clf2 = LogisticRegression(C=0.01, class_weight="balanced", max_iter=500).fit(Xtr_sub, y_all[tr])
        retrained_sub_probs[te] = clf2.predict_proba(Xte_sub)[:, 1]

    def _sub_auc(probs_vec: np.ndarray) -> float:
        vals = [float(roc_auc_score(y_all[s_all == sb], probs_vec[s_all == sb])) for sb in np.unique(s_all) if len(np.unique(y_all[s_all == sb])) == 2]
        return float(np.mean(vals))

    inv_res["rank1_subtraction_base_auroc"] = _sub_auc(base_probs)
    inv_res["rank1_subtraction_frozen_after_auroc"] = _sub_auc(frozen_sub_probs)
    inv_res["rank1_subtraction_retrained_after_auroc"] = _sub_auc(retrained_sub_probs)
    results["inverse_projection_3domain"] = inv_res

    results["elapsed_s"] = round(time.perf_counter() - t0, 2)
    out_path = OUT_DIR / "mind_eeg_stage4_v1.json"
    _save_json(out_path, results)
    print(f"[Stage 4] Saved {out_path} in {results['elapsed_s']} s", flush=True)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("stage1", "stage2", "stage3", "stage4", "all"), default="all")
    parser.add_argument("--max-subjects", type=int, default=None)
    parser.add_argument("--data-root", type=Path, default=Path(os.environ.get("EEGF_DATA_ROOT", str(ERP_CORE_ROOT))))
    args = parser.parse_args()

    if args.stage in ("stage1", "all"):
        run_stage1(args.data_root, max_subjects=args.max_subjects)
    if args.stage in ("stage2", "all"):
        run_stage2(args.data_root, max_subjects=args.max_subjects)
    if args.stage in ("stage3", "all"):
        run_stage3(args.data_root, max_subjects=args.max_subjects)
    if args.stage in ("stage4", "all"):
        run_stage4(args.data_root, max_subjects=args.max_subjects)


if __name__ == "__main__":
    main()
