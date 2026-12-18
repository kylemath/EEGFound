"""Skeptical diagnostic & stress-test suite for EEG foundation models vs human ERP analysis."""

from __future__ import annotations

import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from scipy.stats import mannwhitneyu, ttest_rel, wilcoxon
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold
from universal_brain import load_encoder

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from benchmark.baselines import (
    _exact_l2_logreg_fit_predict,
    _shrinkage_lda_fit_predict,
    evaluate_feature_matrix,
    evaluate_xdawn_riemannian,
    extract_erpcore_human_epochs,
)
from benchmark.eeg_data import ERP_CORE_CANONICAL, NEURALBENCH_TEST_SUBJECTS, load_erpcore_task
from benchmark.foundation_models import (
    FM_SPECS,
    AttentivePoolProbe,
    _preprocess_recording_for_spec,
    extract_fm_features,
    get_device,
)

RESULTS_DIR = Path("/Users/fulkanjou/EEGFound/results")
CACHE_DIR = RESULTS_DIR / "cache"


def _strip(res: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in res.items() if k != "all_probs"}


def _paired(a_dict: dict[str, float], b_dict: dict[str, float]) -> dict[str, float]:
    subs = sorted(set(a_dict) & set(b_dict))
    a = np.array([a_dict[s] for s in subs])
    b = np.array([b_dict[s] for s in subs])
    d = a - b
    t_stat, p_t = ttest_rel(a, b) if len(subs) >= 3 else (np.nan, np.nan)
    try:
        _, p_w = wilcoxon(d) if len(subs) >= 6 and np.any(d != 0) else (np.nan, np.nan)
    except Exception:
        p_w = np.nan
    return {
        "n": len(subs),
        "mean_diff": float(d.mean()),
        "sd_diff": float(d.std(ddof=1)) if len(subs) > 1 else 0.0,
        "t": float(t_stat),
        "p_t": float(p_t),
        "p_w": float(p_w),
    }


def test_s1_random_init_control(task: str = "P3") -> dict[str, Any]:
    """S1: Compare pretrained FMs against exact same architectures with frozen random weights."""
    print(f"\n{'='*72}\nTEST S1: RANDOM-INIT BACKBONE CONTROL (ERP CORE {task})\n{'='*72}")
    recs = load_erpcore_task(task)
    cfg = ERP_CORE_CANONICAL[task]
    base_res = json.loads((RESULTS_DIR / f"erpcore_{task}_results.json").read_text())
    out: dict[str, Any] = {"task": task, "pairs": {}}

    for pretrained_key, rand_key in [
        ("ub_base", "ub_base_rand"),
        ("reve_large", "reve_large_rand"),
        ("luna_huge", "luna_huge_rand"),
    ]:
        print(f"  Extracting random-init {rand_key}...")
        fres = extract_fm_features(recs, model_key=rand_key, tmin=cfg["fm_tmin"], duration=cfg["fm_duration"])
        pair_out: dict[str, Any] = {"n_params": int(fres["n_params"])}
        for rep, Xemb in [("mean", fres["X_mean"]), ("struct", fres["X_struct"])]:
            r_cross = evaluate_feature_matrix(Xemb, fres["y"], fres["subject_ids"], mode="cross_subject")
            r_within = evaluate_feature_matrix(Xemb, fres["y"], fres["subject_ids"], mode="within_subject")
            pre_entry = base_res["models"][f"FM_{pretrained_key}_{rep}"]
            lift_cross = _paired(
                pre_entry["cross_subject"]["per_subject_auroc"], r_cross["per_subject_auroc"]
            )
            lift_within = _paired(
                pre_entry["within_subject"]["per_subject_auroc"], r_within["per_subject_auroc"]
            )
            pair_out[rep] = {
                "pretrained_cross": pre_entry["cross_subject"]["auroc_mean"],
                "random_cross": r_cross["auroc_mean"],
                "lift_cross": lift_cross,
                "pretrained_within": pre_entry["within_subject"]["auroc_mean"],
                "random_within": r_within["auroc_mean"],
                "lift_within": lift_within,
            }
            print(
                f"  [{pretrained_key:10s} {rep:6s}] Cross: Pre={pre_entry['cross_subject']['auroc_mean']:.4f} "
                f"vs Rand={r_cross['auroc_mean']:.4f} (Lift={lift_cross['mean_diff']:+.4f}, p={lift_cross['p_t']:.4g}) | "
                f"Within: Pre={pre_entry['within_subject']['auroc_mean']:.4f} vs Rand={r_within['auroc_mean']:.4f} "
                f"(Lift={lift_within['mean_diff']:+.4f}, p={lift_within['p_t']:.4g})"
            )
        out["pairs"][pretrained_key] = pair_out
    return out


def test_s2_scaling_audit(task: str = "P3") -> dict[str, Any]:
    """S2: Parameter scaling curves (UB xtiny->base, REVE base->large, LUNA base->huge)."""
    print(f"\n{'='*72}\nTEST S2: SCALING LAW REALITY CHECK (ERP CORE {task})\n{'='*72}")
    recs = load_erpcore_task(task)
    cfg = ERP_CORE_CANONICAL[task]
    base_res = json.loads((RESULTS_DIR / f"erpcore_{task}_results.json").read_text())
    out: dict[str, Any] = {"task": task, "models": {}}

    # Pull already-computed large models from base_res, compute smaller siblings fresh
    for mkey in ["ub_xtiny", "ub_tiny", "ub_small", "ub_base", "reve_base", "reve_large", "luna_base", "luna_huge"]:
        if f"FM_{mkey}_struct" in base_res["models"]:
            e_m = base_res["models"][f"FM_{mkey}_mean"]
            e_s = base_res["models"][f"FM_{mkey}_struct"]
            out["models"][mkey] = {
                "n_params": e_s["n_params"],
                "ms_per_trial": e_s["ms_per_trial"],
                "mean_cross": e_m["cross_subject"]["auroc_mean"],
                "mean_cross_std": e_m["cross_subject"]["auroc_std"],
                "mean_within": e_m["within_subject"]["auroc_mean"],
                "struct_cross": e_s["cross_subject"]["auroc_mean"],
                "struct_cross_std": e_s["cross_subject"]["auroc_std"],
                "struct_within": e_s["within_subject"]["auroc_mean"],
            }
        else:
            print(f"  Extracting scaling sibling {mkey}...")
            fres = extract_fm_features(recs, model_key=mkey, tmin=cfg["fm_tmin"], duration=cfg["fm_duration"])
            rm_c = evaluate_feature_matrix(fres["X_mean"], fres["y"], fres["subject_ids"], mode="cross_subject")
            rm_w = evaluate_feature_matrix(fres["X_mean"], fres["y"], fres["subject_ids"], mode="within_subject")
            rs_c = evaluate_feature_matrix(fres["X_struct"], fres["y"], fres["subject_ids"], mode="cross_subject")
            rs_w = evaluate_feature_matrix(fres["X_struct"], fres["y"], fres["subject_ids"], mode="within_subject")
            out["models"][mkey] = {
                "n_params": int(fres["n_params"]),
                "ms_per_trial": float(fres["ms_per_trial"]),
                "mean_cross": rm_c["auroc_mean"],
                "mean_cross_std": rm_c["auroc_std"],
                "mean_within": rm_w["auroc_mean"],
                "struct_cross": rs_c["auroc_mean"],
                "struct_cross_std": rs_c["auroc_std"],
                "struct_within": rs_w["auroc_mean"],
            }
        v = out["models"][mkey]
        print(
            f"  {mkey:12s} ({v['n_params']/1e6:6.2f}M, {v['ms_per_trial']:5.1f}ms/tr) | "
            f"Mean Cross={v['mean_cross']:.4f} | Struct Cross={v['struct_cross']:.4f} | Struct Within={v['struct_within']:.4f}"
        )
    return out


def test_s3_context_window_steelman(task: str = "P3") -> dict[str, Any]:
    """S3: Does feeding Universal-Brain-Base its native 8-second context window improve ERP decoding?"""
    print(f"\n{'='*72}\nTEST S3: 8-SECOND CONTEXT WINDOW STEELMAN (UB-Base on {task})\n{'='*72}")
    recs = load_erpcore_task(task)
    cfg = ERP_CORE_CANONICAL[task]
    base_res = json.loads((RESULTS_DIR / f"erpcore_{task}_results.json").read_text())

    fres8 = extract_fm_features(
        recs, model_key="ub_base", tmin=cfg["fm_tmin"], duration=cfg["fm_duration"], context_sec=8.0, batch_size=8
    )
    out: dict[str, Any] = {"task": task, "ms_per_trial_8s": float(fres8["ms_per_trial"])}
    for rep, Xemb in [("mean", fres8["X_mean"]), ("struct", fres8["X_struct"])]:
        rc = evaluate_feature_matrix(Xemb, fres8["y"], fres8["subject_ids"], mode="cross_subject")
        rw = evaluate_feature_matrix(Xemb, fres8["y"], fres8["subject_ids"], mode="within_subject")
        ref = base_res["models"][f"FM_ub_base_{rep}"]
        diff_c = _paired(rc["per_subject_auroc"], ref["cross_subject"]["per_subject_auroc"])
        diff_w = _paired(rw["per_subject_auroc"], ref["within_subject"]["per_subject_auroc"])
        out[rep] = {
            "ctx1s_cross": ref["cross_subject"]["auroc_mean"],
            "ctx8s_cross": rc["auroc_mean"],
            "diff_cross": diff_c,
            "ctx1s_within": ref["within_subject"]["auroc_mean"],
            "ctx8s_within": rw["auroc_mean"],
            "diff_within": diff_w,
        }
        print(
            f"  [UB-Base {rep:6s}] 1s Cross={ref['cross_subject']['auroc_mean']:.4f} -> "
            f"8s Cross={rc['auroc_mean']:.4f} (Δ={diff_c['mean_diff']:+.4f}, p={diff_c['p_t']:.4g}) | "
            f"Within: {ref['within_subject']['auroc_mean']:.4f} -> {rw['auroc_mean']:.4f}"
        )
    return out


def test_s4_contamination_audit(tasks: tuple[str, ...] = ("N170", "ERN")) -> dict[str, Any]:
    """S4: Compare UB-pretrain-seen subjects vs NeuralBench held-out test subjects."""
    print(f"\n{'='*72}\nTEST S4: PRETRAINING CONTAMINATION / MEMORIZATION AUDIT\n{'='*72}")
    out: dict[str, Any] = {}
    for task in tasks:
        p = RESULTS_DIR / f"erpcore_{task}_results.json"
        if not p.exists():
            continue
        res = json.loads(p.read_text())
        task_out: dict[str, Any] = {}
        print(f"  --- ERP CORE {task} ---")
        for mname in [
            "Human_MVPA_LDA",
            "Human_MVPA_LR",
            "xDAWN_Riemann_LR",
            "Matched_MVPA_PSD_LR",
            "Matched_xDAWN_Riemann",
            "FM_ub_base_mean",
            "FM_ub_base_struct",
            "FM_reve_large_mean",
            "FM_reve_large_struct",
            "FM_luna_huge_struct",
        ]:
            if mname not in res["models"]:
                continue
            row: dict[str, Any] = {}
            for mode in ("cross_subject", "within_subject"):
                ps = res["models"][mname][mode]["per_subject_auroc"]
                seen_vals, heldout_vals = [], []
                for sid, val in ps.items():
                    snum = int(sid.split("-")[1])
                    if snum in NEURALBENCH_TEST_SUBJECTS:
                        heldout_vals.append(val)
                    else:
                        seen_vals.append(val)
                u_stat, p_u = (
                    mannwhitneyu(seen_vals, heldout_vals, alternative="two-sided")
                    if len(seen_vals) >= 3 and len(heldout_vals) >= 3
                    else (np.nan, np.nan)
                )
                row[mode] = {
                    "seen_mean": float(np.mean(seen_vals)),
                    "seen_n": len(seen_vals),
                    "heldout_mean": float(np.mean(heldout_vals)),
                    "heldout_n": len(heldout_vals),
                    "gap_seen_minus_heldout": float(np.mean(seen_vals) - np.mean(heldout_vals)),
                    "p_mwu": float(p_u),
                }
            task_out[mname] = row
            c = row["cross_subject"]
            w = row["within_subject"]
            print(
                f"  {mname:22s} | Cross: Seen={c['seen_mean']:.4f} vs HeldOut={c['heldout_mean']:.4f} "
                f"(Δ={c['gap_seen_minus_heldout']:+.4f}, p={c['p_mwu']:.3f}) | "
                f"Within: Seen={w['seen_mean']:.4f} vs HeldOut={w['heldout_mean']:.4f} (Δ={w['gap_seen_minus_heldout']:+.4f})"
            )
        out[task] = task_out
    return out


def test_s5_few_shot_curves(task: str = "P3") -> dict[str, Any]:
    """S5: Low-data few-shot curves (within-subject trial count & cross-subject subject count)."""
    print(f"\n{'='*72}\nTEST S5: FEW-SHOT / SAMPLE-EFFICIENCY CURVES (ERP CORE {task})\n{'='*72}")
    hcache = np.load(CACHE_DIR / f"erpcore_{task}_human.npz", allow_pickle=True)
    fcache = np.load(CACHE_DIR / f"erpcore_{task}_fm_embeddings.npz", allow_pickle=True)
    y = hcache["y"]
    subs = hcache["subject_ids"]
    times50 = hcache["times_50"]
    ep50 = hcache["ep50_flat"].reshape(len(y), -1, len(times50))
    if task in ("P3", "N170"):
        X_mvpa = ep50[:, :, times50 >= 0.0].reshape(len(y), -1)
    else:
        X_mvpa = hcache["ep50_flat"]

    feature_sets = {
        "Human_1Feat": (hcache["scalar"], "logreg"),
        "Human_ROI_LDA": (hcache["roi"], "lda"),
        "Human_MVPA_LDA": (X_mvpa, "lda"),
        "Matched_MVPA_PSD": (fcache["matched_mvpa_psd"], "logreg"),
        "UB_Base_Struct": (fcache["ub_base_struct"], "logreg"),
        "UB_Base_Mean": (fcache["ub_base_mean"], "logreg"),
        "REVE_Large_Struct": (fcache["reve_large_struct"], "logreg"),
        "LUNA_Huge_Struct": (fcache["luna_huge_struct"], "logreg"),
        "CBraMod_Struct": (fcache["cbramod_struct"], "logreg"),
    }

    # (A) Cross-subject K training subjects (K in {1, 2, 4, 8, 12}) -> test on remaining subjects
    unique_subs = np.unique(subs)
    ks = [k for k in (1, 2, 4, 8, 12) if k < len(unique_subs)]
    rng = np.random.RandomState(42)
    n_repeats = 8
    cross_curves: dict[str, dict[str, Any]] = {name: {} for name in feature_sets}

    for k in ks:
        splits = [rng.choice(unique_subs, size=k, replace=False) for _ in range(n_repeats)]
        for name, (X, clf) in feature_sets.items():
            rep_aucs = []
            for tr_subs in splits:
                tr_m = np.isin(subs, tr_subs)
                te_m = ~tr_m
                if clf == "lda":
                    probs, _ = _shrinkage_lda_fit_predict(X[tr_m], y[tr_m], X[te_m])
                else:
                    probs, _ = _exact_l2_logreg_fit_predict(X[tr_m], y[tr_m], X[te_m], cs=(1e-3, 1e-2, 1e-1, 1.0))
                # Average per-subject AUROC across held-out subjects
                s_aucs = []
                for s in unique_subs:
                    if s in tr_subs:
                        continue
                    sm = subs[te_m] == s
                    if len(np.unique(y[te_m][sm])) == 2:
                        s_aucs.append(roc_auc_score(y[te_m][sm], probs[sm]))
                rep_aucs.append(float(np.mean(s_aucs)))
            cross_curves[name][str(k)] = {
                "mean": float(np.mean(rep_aucs)),
                "std": float(np.std(rep_aucs, ddof=1)),
            }
        print(
            f"  Cross-Sub K={k:2d} subs | "
            + " | ".join(f"{n}={cross_curves[n][str(k)]['mean']:.3f}" for n in ["Human_1Feat", "Human_MVPA_LDA", "UB_Base_Struct", "REVE_Large_Struct", "LUNA_Huge_Struct"])
        )

    # (B) Within-subject N training trials (N in {16, 32, 64, 100, 140}) -> fixed 25% held-out test per subject
    ns = [16, 32, 64, 100, 140]
    within_curves: dict[str, dict[str, Any]] = {name: {} for name in feature_sets}
    for n_tr in ns:
        for name, (X, clf) in feature_sets.items():
            sub_aucs = []
            for s in unique_subs:
                m = subs == s
                Xs, ys = X[m], y[m]
                if len(ys) < n_tr + 20:
                    continue
                skf = StratifiedKFold(n_splits=4, shuffle=True, random_state=42)
                tr_pool, te_idx = next(skf.split(Xs, ys))
                if len(tr_pool) < n_tr:
                    continue
                # Stratified subsample of size n_tr from tr_pool across 3 seeds
                s_rep = []
                for rseed in (0, 1, 2):
                    r_rng = np.random.RandomState(100 + rseed)
                    idx0 = tr_pool[ys[tr_pool] == 0]
                    idx1 = tr_pool[ys[tr_pool] == 1]
                    n1 = max(2, int(round(n_tr * ys[tr_pool].mean())))
                    n1 = min(n1, len(idx1))
                    n0 = min(n_tr - n1, len(idx0))
                    sel = np.concatenate([r_rng.choice(idx0, n0, replace=False), r_rng.choice(idx1, n1, replace=False)])
                    if clf == "lda":
                        probs, _ = _shrinkage_lda_fit_predict(Xs[sel], ys[sel], Xs[te_idx])
                    else:
                        probs, _ = _exact_l2_logreg_fit_predict(Xs[sel], ys[sel], Xs[te_idx], cs=(1e-3, 1e-2, 1e-1, 1.0))
                    s_rep.append(float(roc_auc_score(ys[te_idx], probs)))
                sub_aucs.append(float(np.mean(s_rep)))
            within_curves[name][str(n_tr)] = {
                "mean": float(np.mean(sub_aucs)),
                "std": float(np.std(sub_aucs, ddof=1)) if len(sub_aucs) > 1 else 0.0,
            }
        print(
            f"  Within-Sub N={n_tr:3d} tr  | "
            + " | ".join(f"{n}={within_curves[n][str(n_tr)]['mean']:.3f}" for n in ["Human_1Feat", "Human_MVPA_LDA", "UB_Base_Struct", "REVE_Large_Struct", "LUNA_Huge_Struct"])
        )

    return {"task": task, "cross_subject_k": cross_curves, "within_subject_n": within_curves}


def test_s6_temporal_and_artifact_audits(task: str = "P3") -> dict[str, Any]:
    """S6: Pre-stimulus negative control, Fourier phase-scrambling ERP test, & VEOG blink audit."""
    print(f"\n{'='*72}\nTEST S6: TEMPORAL INTEGRITY, PHASE-SCRAMBLING & VEOG BLINK AUDIT ({task})\n{'='*72}")
    recs = load_erpcore_task(task)
    cfg = ERP_CORE_CANONICAL[task]
    out: dict[str, Any] = {"task": task}

    # --- (A) Clean 0.5-15 Hz VEOG Blink-Free vs Blink-Contaminated Audit ---
    # Recompute exact filtered VEOG blink flags with fixed datasets.py
    hdata = extract_erpcore_human_epochs(recs, task=task)
    blinks = hdata["blink_flags"]
    y = hdata["y"]
    subs = hcache_subs = hdata["subject_ids"]
    print(
        f"  Clean 0.5-15 Hz VEOG blink rate: overall={blinks.mean():.3f} | "
        f"pos={blinks[y==1].mean():.3f} | neg={blinks[y==0].mean():.3f}"
    )

    preds_npz = np.load(CACHE_DIR / f"erpcore_{task}_preds.npz")
    blink_audit: dict[str, Any] = {
        "blink_rate_all": float(blinks.mean()),
        "blink_rate_pos": float(blinks[y == 1].mean()),
        "blink_rate_neg": float(blinks[y == 0].mean()),
        "models": {},
    }
    for mname in [
        "Human_1Feat_Scalar",
        "Human_MVPA_LDA",
        "Human_MVPA_LR",
        "xDAWN_Riemann_LR",
        "Matched_MVPA_PSD_LR",
        "Matched_xDAWN_Riemann",
        "EEGNet_Scratch",
        "FM_ub_base_mean",
        "FM_ub_base_struct",
        "FM_reve_large_mean",
        "FM_reve_large_struct",
        "FM_luna_huge_struct",
        "FM_cbramod_struct",
    ]:
        k = f"{mname}__cross_subject"
        if k not in preds_npz:
            continue
        probs = preds_npz[k]
        m_clean = ~blinks
        m_blink = blinks
        auc_all = float(roc_auc_score(y, probs))
        auc_clean = float(roc_auc_score(y[m_clean], probs[m_clean])) if len(np.unique(y[m_clean])) == 2 else np.nan
        auc_blink = float(roc_auc_score(y[m_blink], probs[m_blink])) if m_blink.sum() > 20 and len(np.unique(y[m_blink])) == 2 else np.nan
        blink_audit["models"][mname] = {
            "pooled_all": auc_all,
            "pooled_clean_no_blink": auc_clean,
            "pooled_blink_only": auc_blink,
            "blink_minus_clean": float(auc_blink - auc_clean) if not (np.isnan(auc_blink) or np.isnan(auc_clean)) else np.nan,
        }
        print(
            f"  [BLINK] {mname:22s} | All={auc_all:.4f} | Clean(no blink)={auc_clean:.4f} | "
            f"Blink-only={auc_blink:.4f} (Δ={auc_blink-auc_clean:+.4f})"
        )
    out["veog_blink_audit"] = blink_audit

    # --- (B) Pre-stimulus negative control [-1.0, 0.0] s (must be ~0.50!) ---
    print("  Running pre-stimulus negative control [-1.0, 0.0] s...")
    prestim_out: dict[str, Any] = {}
    # Human MVPA on [-1.0, 0.0] s
    ep_pre_list, y_pre_list, s_pre_list = [], [], []
    for rec in recs:
        raw = rec.raw_eeg.copy()
        ref_chs = [c for c in cfg["ref"] if c in raw.ch_names] if cfg["ref"] != "average" else "average"
        raw.set_eeg_reference(ref_chs, projection=False, verbose=False)
        raw.filter(0.1, 30.0, fir_design="firwin", verbose=False)
        raw.resample(200.0, verbose=False)
        d = raw.get_data() * 1e6
        eps, ys = [], []
        for t_ev, lbl in zip(rec.event_times_s, rec.labels):
            s0 = int(round((t_ev - 1.0) * 200.0))
            s1 = s0 + 200
            if s0 >= 0 and s1 <= d.shape[1]:
                seg = d[:, s0:s1]
                seg = seg - seg.mean(axis=1, keepdims=True)
                eps.append(seg.reshape(seg.shape[0], 50, 4).mean(-1))
                ys.append(lbl)
        ep_pre_list.append(np.stack(eps, 0))
        y_pre_list.append(np.asarray(ys))
        s_pre_list.append(np.full(len(ys), rec.subject_id, dtype=object))
    X_pre_h = np.concatenate(ep_pre_list, 0).reshape(-1, ep_pre_list[0].shape[1] * 50)
    y_pre_h = np.concatenate(y_pre_list, 0)
    s_pre_h = np.concatenate(s_pre_list, 0)
    r_pre_h = evaluate_feature_matrix(X_pre_h, y_pre_h, s_pre_h, mode="cross_subject", classifier="lda")
    prestim_out["Human_MVPA_LDA"] = r_pre_h["auroc_mean"]
    print(f"  [PRESTIM] Human_MVPA_LDA        | Cross-Sub AUROC={r_pre_h['auroc_mean']:.4f} (expected ~0.50)")

    for mkey in ["ub_base", "reve_large", "luna_huge"]:
        fres_pre = extract_fm_features(recs, model_key=mkey, tmin=-1.0, duration=1.0)
        rc = evaluate_feature_matrix(fres_pre["X_struct"], fres_pre["y"], fres_pre["subject_ids"], mode="cross_subject")
        prestim_out[f"FM_{mkey}_struct"] = rc["auroc_mean"]
        print(f"  [PRESTIM] FM_{mkey:10s}_struct | Cross-Sub AUROC={rc['auroc_mean']:.4f} (expected ~0.50)")
    out["prestimulus_control"] = prestim_out

    # --- (C) Fourier Phase-Scrambled Surrogate (destroys phase-locked ERP, preserves exact power spectrum!) ---
    print("  Running Fourier phase-scrambled ERP surrogate test (exact power spectrum, zero phase-locked ERP)...")
    rng = np.random.RandomState(777)

    def phase_scramble_epochs(X: np.ndarray) -> np.ndarray:
        # X: (N, C, T) -> randomize phases per trial (shared across channels? No, independent per trial
        # preserves single-trial power spectrum & cross-channel phase locking if shared across channels,
        # OR independent per trial shifts each trial's phase randomly, killing trial-locked ERP timing!)
        # Sharing one random phase spectrum across channels per trial preserves spatial covariance & power
        # spectrum of every single trial while completely destroying stimulus-locked ERP timing!
        n, c, t = X.shape
        spec = np.fft.rfft(X, axis=-1)
        rand_phi = rng.uniform(0, 2 * np.pi, size=(n, 1, spec.shape[-1]))
        rand_phi[:, :, 0] = 0.0
        if t % 2 == 0:
            rand_phi[:, :, -1] = 0.0
        spec_scr = spec * np.exp(1j * rand_phi)
        return np.fft.irfft(spec_scr, n=t, axis=-1).astype(np.float32)

    # 1. Human MVPA on phase-scrambled post-stimulus epochs
    ep200_post = hdata["epochs_200"][:, :, hdata["times_200"] >= 0.0]
    ep200_scr = phase_scramble_epochs(ep200_post)
    n_b = ep200_scr.shape[-1] // 4
    ep50_scr = ep200_scr[:, :, : n_b * 4].reshape(len(y), ep200_scr.shape[1], n_b, 4).mean(-1).reshape(len(y), -1)
    r_scr_h = evaluate_feature_matrix(ep50_scr, y, subs, mode="cross_subject", classifier="lda")
    r_scr_xd = evaluate_xdawn_riemannian(ep200_scr, y, subs, mode="cross_subject", nfilter=4)
    phase_out: dict[str, Any] = {
        "Human_MVPA_LDA": r_scr_h["auroc_mean"],
        "xDAWN_Riemann_LR": r_scr_xd["auroc_mean"],
    }
    print(f"  [PHASE-SCR] Human_MVPA_LDA   | Cross-Sub AUROC={r_scr_h['auroc_mean']:.4f}")
    print(f"  [PHASE-SCR] xDAWN_Riemann_LR | Cross-Sub AUROC={r_scr_xd['auroc_mean']:.4f}")

    # 2. Foundation models on phase-scrambled epochs (run through real pretrained encoders!)
    device = get_device()
    from benchmark.foundation_models import _build_fm_model, _resolve_reve_positions

    for mkey in ["ub_base", "reve_large", "luna_huge"]:
        spec = FM_SPECS[mkey]
        fam = spec["family"]
        X_list, y_list, s_list, p_list = [], [], [], []
        for rec in recs:
            Xs, ys, _ = _preprocess_recording_for_spec(rec, spec, tmin=cfg["fm_tmin"], duration=cfg["fm_duration"])
            Xs = phase_scramble_epochs(Xs)
            psub = _resolve_reve_positions(rec.ch_names, rec.mni_pos) if fam == "reve" else rec.mni_pos.astype(np.float32)
            X_list.append(Xs)
            y_list.append(ys)
            s_list.append(np.full(len(ys), rec.subject_id, dtype=object))
            p_list.append(np.repeat(psub[None, :, :], len(ys), axis=0))
        Xa = np.concatenate(X_list, 0)
        ya = np.concatenate(y_list, 0)
        sa = np.concatenate(s_list, 0)
        pa = np.concatenate(p_list, 0)
        model, _ = _build_fm_model(mkey, Xa.shape[1], Xa.shape[2], device)
        chunks_s = []
        bs = 16
        with torch.no_grad():
            for i in range(0, len(Xa), bs):
                xb = torch.from_numpy(Xa[i : i + bs]).to(device)
                pb = torch.from_numpy(pa[i : i + bs]).to(device)
                b = xb.shape[0]
                if fam == "ub":
                    toks = model(x=xb, channel_positions=pb)
                    chunks_s.append(toks.reshape(b, -1).float().cpu().numpy())
                elif fam == "reve":
                    toks = model(xb, pos=pb, return_features=True)["features"]
                    chunks_s.append(toks.reshape(b, -1).float().cpu().numpy())
                elif fam == "luna":
                    ps = spec["kwargs"]["patch_size"]
                    rem = xb.shape[-1] % ps
                    if rem != 0:
                        xb = torch.nn.functional.pad(xb, (0, ps - rem))
                    toks = model(xb, pos=pb, return_features=True)["features"]
                    chunks_s.append(toks.reshape(b, -1).float().cpu().numpy())
        del model
        gc.collect()
        if device.type == "mps":
            torch.mps.empty_cache()
        X_scr_emb = np.concatenate(chunks_s, 0)
        rc = evaluate_feature_matrix(X_scr_emb, ya, sa, mode="cross_subject")
        phase_out[f"FM_{mkey}_struct"] = rc["auroc_mean"]
        print(f"  [PHASE-SCR] FM_{mkey:10s}_struct | Cross-Sub AUROC={rc['auroc_mean']:.4f}")
    out["phase_scrambled_control"] = phase_out
    return out


class LoRALinear(nn.Module):
    """Minimal rank-r LoRA adapter wrapping a frozen nn.Linear."""

    def __init__(self, base: nn.Linear, r: int = 8, alpha: float = 16.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.scale = alpha / r
        self.A = nn.Parameter(torch.randn(r, base.in_features) * (1.0 / math.sqrt(base.in_features)))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + (x @ self.A.t() @ self.B.t()) * self.scale


def _inject_ub_lora(encoder: nn.Module, r: int = 8, alpha: float = 16.0) -> int:
    for p in encoder.parameters():
        p.requires_grad = False
    replaced = 0
    for name, module in list(encoder.named_modules()):
        for child_name, child in list(module.named_children()):
            if child_name in ("wq", "wk", "wv", "wo") and isinstance(child, nn.Linear):
                setattr(module, child_name, LoRALinear(child, r=r, alpha=alpha))
                replaced += 1
    return replaced


def test_s7_lora_finetune_steelman(task: str = "P3") -> dict[str, Any]:
    """S7: End-to-end LoRA (r=8 on wq/wk/wv/wo) + Attentive Pool fine-tuning of Universal-Brain-Base."""
    print(f"\n{'='*72}\nTEST S7: END-TO-END LoRA FINE-TUNING STEELMAN (UB-Base on {task})\n{'='*72}")
    recs = load_erpcore_task(task)
    cfg = ERP_CORE_CANONICAL[task]
    spec = FM_SPECS["ub_base"]
    device = get_device()

    X_list, y_list, s_list, p_list = [], [], [], []
    for rec in recs:
        Xs, ys, _ = _preprocess_recording_for_spec(rec, spec, tmin=cfg["fm_tmin"], duration=cfg["fm_duration"])
        X_list.append(Xs)
        y_list.append(ys)
        s_list.append(np.full(len(ys), rec.subject_id, dtype=object))
        p_list.append(np.repeat(rec.mni_pos.astype(np.float32)[None, :, :], len(ys), axis=0))
    X_all = np.concatenate(X_list, 0)
    y_all = np.concatenate(y_list, 0)
    subs_all = np.concatenate(s_list, 0)
    pos_all = np.concatenate(p_list, 0)

    t0 = time.perf_counter()
    gkf = GroupKFold(n_splits=5)
    all_probs = np.zeros(len(y_all), dtype=np.float64)
    all_preds = np.zeros(len(y_all), dtype=np.int64)
    trainable_params = 0
    total_params = 0

    for fold, (tr_i, te_i) in enumerate(gkf.split(X_all, y_all, groups=subs_all)):
        torch.manual_seed(42 + fold)
        np.random.seed(42 + fold)
        enc = load_encoder("base", device="eeg", progress=False)
        n_rep = _inject_ub_lora(enc, r=8, alpha=16.0)
        head = AttentivePoolProbe(embed_dim=768, n_heads=4, dropout=0.25)

        class UBLoRAModel(nn.Module):
            def __init__(self, e: nn.Module, h: nn.Module):
                super().__init__()
                self.enc = e
                self.head = h

            def forward(self, x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
                toks = self.enc(x=x, channel_positions=pos)
                return self.head(toks)

        model = UBLoRAModel(enc, head).to(device)
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total_params = sum(p.numel() for p in model.parameters())

        # Internal train/val subject split inside fold
        tr_subs = np.unique(subs_all[tr_i])
        val_subs = tr_subs[fold % len(tr_subs) : fold % len(tr_subs) + max(2, len(tr_subs) // 5)]
        val_m = np.isin(subs_all[tr_i], val_subs)
        itr = tr_i[~val_m]
        iva = tr_i[val_m]

        counts = np.bincount(y_all[itr], minlength=2).astype(np.float32)
        weights = torch.tensor(counts.sum() / (2.0 * np.maximum(counts, 1.0)), device=device)
        crit = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.05)
        opt = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad], lr=2e-4, weight_decay=1e-2
        )
        n_epochs = 8
        bs = 24
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_epochs)

        best_auc = -1.0
        best_state = None
        f_t0 = time.perf_counter()

        for ep in range(n_epochs):
            model.train()
            perm = np.random.permutation(itr)
            for i in range(0, len(perm), bs):
                idx = perm[i : i + bs]
                xb = torch.from_numpy(X_all[idx]).to(device)
                pb = torch.from_numpy(pos_all[idx]).to(device)
                yb = torch.from_numpy(y_all[idx]).long().to(device)
                opt.zero_grad()
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16) if device.type == "mps" else torch.no_grad():
                    logits = model(xb, pb)
                loss = crit(logits.float(), yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                opt.step()
            sched.step()

            model.eval()
            va_ps = []
            with torch.no_grad():
                for i in range(0, len(iva), 32):
                    idx = iva[i : i + 32]
                    xb = torch.from_numpy(X_all[idx]).to(device)
                    pb = torch.from_numpy(pos_all[idx]).to(device)
                    with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                        lg = model(xb, pb)
                    va_ps.append(torch.softmax(lg.float(), dim=-1)[:, 1].cpu().numpy())
            va_p = np.concatenate(va_ps)
            auc = float(roc_auc_score(y_all[iva], va_p))
            if auc > best_auc:
                best_auc = auc
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if v.requires_grad or "head." in k or ".A" in k or ".B" in k}

        if best_state is not None:
            model.load_state_dict(best_state, strict=False)
        model.eval()
        te_ps = []
        with torch.no_grad():
            for i in range(0, len(te_i), 32):
                idx = te_i[i : i + 32]
                xb = torch.from_numpy(X_all[idx]).to(device)
                pb = torch.from_numpy(pos_all[idx]).to(device)
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                    lg = model(xb, pb)
                te_ps.append(torch.softmax(lg.float(), dim=-1)[:, 1].cpu().numpy())
        p_fold = np.concatenate(te_ps)
        all_probs[te_i] = p_fold
        all_preds[te_i] = (p_fold >= 0.5).astype(int)
        fold_auc = roc_auc_score(y_all[te_i], p_fold)
        print(
            f"  [LoRA fold {fold+1}/5] adapters={n_rep} trainable={trainable_params/1e6:.2f}M | "
            f"best_val_auc={best_auc:.4f} | test_auc={fold_auc:.4f} ({time.perf_counter()-f_t0:.1f}s)"
        )
        del model, enc, head
        gc.collect()
        if device.type == "mps":
            torch.mps.empty_cache()

    per_sub_auc, per_sub_bacc = {}, {}
    for sub in sorted(set(subs_all)):
        m = subs_all == sub
        per_sub_auc[str(sub)] = float(roc_auc_score(y_all[m], all_probs[m]))
        per_sub_bacc[str(sub)] = float(balanced_accuracy_score(y_all[m], all_preds[m]))

    out = {
        "task": task,
        "total_params": int(total_params),
        "trainable_params": int(trainable_params),
        "auroc_mean": float(np.mean(list(per_sub_auc.values()))),
        "auroc_std": float(np.std(list(per_sub_auc.values()), ddof=1)),
        "auroc_pooled": float(roc_auc_score(y_all, all_probs)),
        "bacc_mean": float(np.mean(list(per_sub_bacc.values()))),
        "per_subject_auroc": per_sub_auc,
        "elapsed_s": time.perf_counter() - t0,
    }
    print(
        f"  [LoRA TOTAL] UB-Base LoRA r=8 | Cross-Sub AUROC={out['auroc_mean']:.4f} "
        f"(±{out['auroc_std']:.4f}) BAcc={out['bacc_mean']:.4f} ({out['elapsed_s']:.1f}s)"
    )
    return out


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    all_out: dict[str, Any] = {}
    all_out["s1_random_init_P3"] = test_s1_random_init_control("P3")
    if (RESULTS_DIR / "erpcore_N170_results.json").exists():
        all_out["s1_random_init_N170"] = test_s1_random_init_control("N170")
    all_out["s2_scaling_P3"] = test_s2_scaling_audit("P3")
    all_out["s3_context8s_P3"] = test_s3_context_window_steelman("P3")
    all_out["s4_contamination"] = test_s4_contamination_audit(("N170", "ERN"))
    all_out["s5_fewshot_P3"] = test_s5_few_shot_curves("P3")
    if (RESULTS_DIR / "erpcore_N170_results.json").exists():
        all_out["s5_fewshot_N170"] = test_s5_few_shot_curves("N170")
    all_out["s6_temporal_blink_P3"] = test_s6_temporal_and_artifact_audits("P3")
    all_out["s7_lora_P3"] = test_s7_lora_finetune_steelman("P3")

    out_path = RESULTS_DIR / "skeptical_stress_tests.json"
    out_path.write_text(json.dumps(all_out, indent=2))
    print(f"\nALL SKEPTICAL STRESS TESTS SAVED -> {out_path}")


if __name__ == "__main__":
    main()
