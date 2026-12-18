"""Paper-matched fairness suite addressing every methodological detail in Banville et al. (2026).

Runs 5 targeted experiments directly mirroring the Universal Brain Model paper & NeuralBench:
  P1: Full 40-subject ERP CORE P3 (~8,000 trials — exact NeuralBench n=8.0K cohort!) on BOTH
      the exact NeuralBench 60/20/20 split (seed=33, 3 finetuning seeds for AP-LoRA & full AP-FT,
      SimpleConvTimeAgg, Deep4Net) AND full 40-subject 5-fold GroupKFold!
  P2: ERP CORE LRP using NeuralBench's exact pre-response window (start=-0.8s, duration=1.0s).
  P3: Meta's own tutorial & multi-device showcase: MNE Sample 4-class (left/right tone/checkerboard)
      on EEG (59 ch), MEG (306 sensors, same UB-Base backbone!), and joint MEG+EEG fusion.
  P4: EEGBCI Motor Imagery cue-delay control (start=+0.5s, testing if NeuralBench's +0.5s offset
      eliminates the HEOG gaze shortcut or if sustained gaze persists).
  P5: Additive Gaussian noise robustness sweep (+6 dB, 0 dB, -6 dB SNR on P3, mirroring Fig. S9b).
"""

from __future__ import annotations

import gc
import json
import math
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import mne
import numpy as np
import torch
import torch.nn as nn
import yaml
from braindecode.models import Deep4Net
from neuraltrain.models.simpleconv import SimpleConvTimeAgg
from pyriemann.estimation import XdawnCovariances
from pyriemann.tangentspace import TangentSpace
from scipy.stats import ttest_rel, wilcoxon
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression, RidgeClassifierCV
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from universal_brain import load_encoder, load_processor

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from benchmark.baselines import (
    _exact_l2_logreg_fit_predict,
    evaluate_feature_matrix,
    evaluate_xdawn_riemannian,
    extract_bandpower_features,
    extract_erpcore_human_epochs,
)
from benchmark.eeg_data import (
    ERP_CORE_CANONICAL,
    MNE_DATA_ROOT,
    NEURALBENCH_TEST_SUBJECTS,
    load_eegbci_motor_imagery,
    load_erpcore_task,
)
from benchmark.foundation_models import (
    FM_SPECS,
    _preprocess_recording_for_spec,
    _reset_weights_randomly,
    extract_fm_features,
    get_device,
)
from benchmark.run_fairness_audit import (
    UBAttentiveClassifier,
    _inject_lora,
)

RESULTS_DIR = Path("/Users/fulkanjou/EEGFound/results")
OUT_PATH = RESULTS_DIR / "paper_matched_suite.json"


def _save_incremental(out: dict[str, Any]) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(out, indent=2))


def _two_phase_lr_scale(step: int, start: int, end: int, pct_start: float = 0.1) -> float:
    """Exact NeuralTrain TwoPhaseCosine shape (warmup + cosine decay)."""
    n_steps = max(1, end - start)
    n_warmup = max(1, round(pct_start * n_steps))
    t = min(max(0, step - start), n_steps)
    if t < n_warmup:
        return (t + 1) / n_warmup
    return 0.5 * (1.0 + math.cos(math.pi * (t - n_warmup) / max(1, n_steps - n_warmup)))


def _neuralbench_p3_split_masks(subject_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact NeuralBench SklearnSplit(split_by='subject', valid=0.2, test=0.2, seed=33) over all 40 subjects."""
    # NeuralSet SklearnSplit sorts subject strings lexicographically (identical order for "1".."40")
    sub_nums = sorted(set(int(str(s).split("-")[1]) for s in subject_ids), key=lambda n: str(n))
    tr_val, test_nums = train_test_split(sub_nums, test_size=0.2, random_state=33, shuffle=True)
    tr_nums, val_nums = train_test_split(tr_val, test_size=0.2 / 0.8, random_state=33, shuffle=True)
    tr_set = {f"sub-{n:03d}" for n in tr_nums}
    va_set = {f"sub-{n:03d}" for n in val_nums}
    te_set = {f"sub-{n:03d}" for n in test_nums}
    return (
        np.isin(subject_ids, list(tr_set)),
        np.isin(subject_ids, list(va_set)),
        np.isin(subject_ids, list(te_set)),
    )


def _eval_split_calibrated(
    probs_val: np.ndarray, y_val: np.ndarray, probs_test: np.ndarray, y_test: np.ndarray, subs_test: np.ndarray
) -> dict[str, Any]:
    ths = np.quantile(probs_val, np.linspace(0.05, 0.95, 91))
    best_th = float(max(ths, key=lambda th: balanced_accuracy_score(y_val, (probs_val >= th).astype(int))))
    bacc_05 = float(balanced_accuracy_score(y_test, (probs_test >= 0.5).astype(int)))
    bacc_cal = float(balanced_accuracy_score(y_test, (probs_test >= best_th).astype(int)))
    auc_pooled = float(roc_auc_score(y_test, probs_test))
    per_sub_auc = {str(s): float(roc_auc_score(y_test[subs_test == s], probs_test[subs_test == s])) for s in sorted(set(subs_test))}
    return {
        "test_bacc_05": bacc_05,
        "test_bacc_cal": bacc_cal,
        "test_auroc_pooled": auc_pooled,
        "test_auroc_sub_mean": float(np.mean(list(per_sub_auc.values()))),
        "per_sub_auroc": per_sub_auc,
    }


def _train_neural_single_split(
    model_fn,
    X_tr: np.ndarray,
    pos_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    pos_va: np.ndarray,
    y_va: np.ndarray,
    X_te: np.ndarray,
    pos_te: np.ndarray,
    y_te: np.ndarray,
    subs_te: np.ndarray,
    lr: float = 1e-3,
    wd: float = 1e-2,
    max_epochs: int = 30,
    patience: int = 8,
    batch_size: int = 64,
    seeds: tuple[int, ...] = (0, 1, 2),
) -> dict[str, Any]:
    device = get_device()
    seed_results = []
    t0 = time.perf_counter()
    n_params = 0

    for seed in seeds:
        torch.manual_seed(seed)
        np.random.seed(seed)
        model = model_fn().to(device)
        n_params = sum(p.numel() for p in model.parameters())
        counts = np.bincount(y_tr, minlength=2).astype(np.float32)
        weights = torch.tensor(counts.sum() / (2.0 * np.maximum(counts, 1.0)), device=device)
        crit = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.1)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs)

        def pred(Xa: np.ndarray, Pa: np.ndarray) -> np.ndarray:
            model.eval()
            ps = []
            with torch.no_grad():
                for i in range(0, len(Xa), 128):
                    xb = torch.from_numpy(Xa[i : i + 128]).to(device)
                    pb = torch.from_numpy(Pa[i : i + 128]).to(device)
                    lg = model(xb, channel_positions=pb) if hasattr(model, "_takes_pos") else model(xb)
                    ps.append(torch.softmax(lg.float(), dim=-1)[:, 1].cpu().numpy())
            return np.concatenate(ps)

        best_val, best_state, no_imp = -1.0, None, 0
        for _ in range(max_epochs):
            model.train()
            perm = np.random.permutation(len(y_tr))
            for i in range(0, len(perm), batch_size):
                idx = perm[i : i + batch_size]
                xb = torch.from_numpy(X_tr[idx]).to(device)
                pb = torch.from_numpy(pos_tr[idx]).to(device)
                yb = torch.from_numpy(y_tr[idx]).long().to(device)
                opt.zero_grad()
                lg = model(xb, channel_positions=pb) if hasattr(model, "_takes_pos") else model(xb)
                loss = crit(lg.float(), yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            sched.step()
            va_p = pred(X_va, pos_va)
            va_bacc = balanced_accuracy_score(y_va, (va_p >= 0.5).astype(int))
            va_auc = roc_auc_score(y_va, va_p)
            sc = 0.5 * va_bacc + 0.5 * va_auc
            if sc > best_val:
                best_val = sc
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                no_imp = 0
            else:
                no_imp += 1
                if no_imp >= patience:
                    break

        if best_state is not None:
            model.load_state_dict(best_state)
        va_p = pred(X_va, pos_va)
        te_p = pred(X_te, pos_te)
        seed_results.append(_eval_split_calibrated(va_p, y_va, te_p, y_te, subs_te))
        del model, best_state
        gc.collect()
        if device.type == "mps":
            torch.mps.empty_cache()

    return {
        "n_params": int(n_params),
        "test_bacc_05_mean": float(np.mean([r["test_bacc_05"] for r in seed_results])),
        "test_bacc_05_std": float(np.std([r["test_bacc_05"] for r in seed_results], ddof=1)) if len(seed_results) > 1 else 0.0,
        "test_bacc_cal_mean": float(np.mean([r["test_bacc_cal"] for r in seed_results])),
        "test_auroc_pooled_mean": float(np.mean([r["test_auroc_pooled"] for r in seed_results])),
        "test_auroc_sub_mean": float(np.mean([r["test_auroc_sub_mean"] for r in seed_results])),
        "seeds": seed_results,
        "elapsed_s": time.perf_counter() - t0,
    }


def _train_ub_single_split(
    strategy: str,
    X_tr: np.ndarray,
    pos_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    pos_va: np.ndarray,
    y_va: np.ndarray,
    X_te: np.ndarray,
    pos_te: np.ndarray,
    y_te: np.ndarray,
    subs_te: np.ndarray,
    seeds: tuple[int, ...] = (0, 1, 2),
    tag: str = "P3-40",
) -> dict[str, Any]:
    """Exact NeuralBench 3-seed AP-frozen / AP-LoRA / AP-FT / AP-FT-scratch with TwoPhaseCosine & batch_size=64."""
    device = get_device()
    seed_results = []
    t0 = time.perf_counter()
    trainable_params = 0
    batch_size = 64  # Exact NeuralBench default (defaults/config.yaml)

    for seed in seeds:
        torch.manual_seed(seed)
        np.random.seed(seed)
        s_t0 = time.perf_counter()
        enc = load_encoder("base", device="eeg", progress=False)
        if strategy == "ap_ft_scratch":
            _reset_weights_randomly(enc, seed=2000 + seed)
        model = UBAttentiveClassifier(enc, emb_dim=768, num_heads=8, n_classes=2).to(device)
        counts = np.bincount(y_tr, minlength=2).astype(np.float32)
        weights = torch.tensor(counts.sum() / (2.0 * np.maximum(counts, 1.0)), device=device)
        crit = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.1)

        def pred(Xa: np.ndarray, Pa: np.ndarray) -> np.ndarray:
            model.eval()
            ps = []
            with torch.no_grad():
                for i in range(0, len(Xa), 64):
                    xb = torch.from_numpy(Xa[i : i + 64]).to(device)
                    pb = torch.from_numpy(Pa[i : i + 64]).to(device)
                    with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                        lg = model(xb, pb)
                    ps.append(torch.softmax(lg.float(), dim=-1)[:, 1].cpu().numpy())
            return np.concatenate(ps)

        steps_per_ep = max(1, math.ceil(len(y_tr) / batch_size))
        best_val, best_state, no_imp = -1.0, None, 0

        def snapshot_state() -> dict[str, torch.Tensor]:
            return {
                k: v.detach().cpu().clone()
                for k, v in model.state_dict().items()
                if strategy not in ("ap_lora", "ap_frozen") or ("pool." in k or "head." in k or ".A" in k or ".B" in k)
            }

        # PHASE 1: Frozen-backbone AttentivePool warmup (3 epochs for LP-FT/LP-LoRA, 12 epochs for AP-frozen)
        if strategy != "ap_ft_scratch":
            for p in model.encoder.parameters():
                p.requires_grad = False
            probe_p = list(model.pool.parameters()) + list(model.head.parameters())
            trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            p1_epochs = 12 if strategy == "ap_frozen" else 3
            p1_total_steps = p1_epochs * steps_per_ep
            opt1 = torch.optim.AdamW(probe_p, lr=5e-4, weight_decay=0.0)
            sch1 = torch.optim.lr_scheduler.LambdaLR(
                opt1, lambda st: _two_phase_lr_scale(st, 0, p1_total_steps, pct_start=0.1)
            )
            for ep1 in range(p1_epochs):
                model.train()
                model.encoder.eval()
                perm = np.random.permutation(len(y_tr))
                for i in range(0, len(perm), batch_size):
                    idx = perm[i : i + batch_size]
                    xb = torch.from_numpy(X_tr[idx]).to(device)
                    pb = torch.from_numpy(pos_tr[idx]).to(device)
                    yb = torch.from_numpy(y_tr[idx]).long().to(device)
                    opt1.zero_grad()
                    with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                        lg = model(xb, pb)
                    loss = crit(lg.float(), yb)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(probe_p, 1.0)
                    opt1.step()
                    sch1.step()

                va_p = pred(X_va, pos_va)
                va_bacc = balanced_accuracy_score(y_va, (va_p >= 0.5).astype(int))
                va_auc = roc_auc_score(y_va, va_p)
                if va_bacc > best_val:
                    best_val = va_bacc
                    best_state = snapshot_state()
                    no_imp = 0
                elif strategy == "ap_frozen":
                    no_imp += 1
                    if no_imp >= 5:
                        break
            if strategy != "ap_frozen":
                print(
                    f"    [{tag} {strategy} seed={seed} Phase1-3ep] val_bacc@0.5={va_bacc:.4f} val_auc={va_auc:.4f} ({time.perf_counter()-s_t0:.1f}s)"
                )

        # PHASE 2: Release LoRA (lr=5e-4, wd=0) or Full FT (lr=1e-4, wd=0.05) with exact TwoPhaseCosine warmup+cosine!
        ep_used = 0
        if strategy != "ap_frozen":
            if strategy == "ap_lora":
                _inject_lora(model.encoder, r=8, alpha=16.0, dropout=0.1)
                model.to(device)
                opt_p = [p for p in model.parameters() if p.requires_grad]
                opt2 = torch.optim.AdamW(opt_p, lr=5e-4, weight_decay=0.0)
            else:
                for p in model.parameters():
                    p.requires_grad = True
                opt_p = list(model.parameters())
                opt2 = torch.optim.AdamW(opt_p, lr=1e-4, weight_decay=0.05)

            trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            max_ep, patience = 22, 7
            p2_total_steps = max_ep * steps_per_ep
            sch2 = torch.optim.lr_scheduler.LambdaLR(
                opt2, lambda st: _two_phase_lr_scale(st, 0, p2_total_steps, pct_start=0.1)
            )
            no_imp = 0

            for ep in range(max_ep):
                ep_used = ep + 1
                model.train()
                perm = np.random.permutation(len(y_tr))
                for i in range(0, len(perm), batch_size):
                    idx = perm[i : i + batch_size]
                    xb = torch.from_numpy(X_tr[idx]).to(device)
                    pb = torch.from_numpy(pos_tr[idx]).to(device)
                    yb = torch.from_numpy(y_tr[idx]).long().to(device)
                    opt2.zero_grad()
                    with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                        lg = model(xb, pb)
                    loss = crit(lg.float(), yb)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(opt_p, 1.0)
                    opt2.step()
                    sch2.step()

                va_p = pred(X_va, pos_va)
                va_bacc = balanced_accuracy_score(y_va, (va_p >= 0.5).astype(int))
                va_auc = roc_auc_score(y_va, va_p)
                if va_bacc > best_val:
                    best_val = va_bacc
                    best_state = snapshot_state()
                    no_imp = 0
                else:
                    no_imp += 1
                    if no_imp >= patience:
                        break

        if best_state is not None:
            model.load_state_dict(best_state, strict=False)
        va_p = pred(X_va, pos_va)
        te_p = pred(X_te, pos_te)
        r = _eval_split_calibrated(va_p, y_va, te_p, y_te, subs_te)
        r["best_val_bacc"] = float(best_val)
        r["phase2_epochs"] = int(ep_used)
        seed_results.append(r)
        print(
            f"  [{tag} {strategy:13s} seed={seed}] p2_ep={ep_used:2d} best_val_bacc={best_val:.4f} | "
            f"test_bacc@0.5={r['test_bacc_05']:.4f} bacc_cal={r['test_bacc_cal']:.4f} "
            f"auroc_sub={r['test_auroc_sub_mean']:.4f} auroc_pool={r['test_auroc_pooled']:.4f} ({time.perf_counter()-s_t0:.1f}s)"
        )
        del model, enc, best_state
        gc.collect()
        if device.type == "mps":
            torch.mps.empty_cache()

    return {
        "trainable_params": int(trainable_params),
        "test_bacc_05_mean": float(np.mean([r["test_bacc_05"] for r in seed_results])),
        "test_bacc_05_std": float(np.std([r["test_bacc_05"] for r in seed_results], ddof=1)) if len(seed_results) > 1 else 0.0,
        "test_bacc_cal_mean": float(np.mean([r["test_bacc_cal"] for r in seed_results])),
        "test_auroc_pooled_mean": float(np.mean([r["test_auroc_pooled"] for r in seed_results])),
        "test_auroc_sub_mean": float(np.mean([r["test_auroc_sub_mean"] for r in seed_results])),
        "seeds": seed_results,
        "elapsed_s": time.perf_counter() - t0,
    }


def run_p1_full40_erpcore_p3(master_out: dict[str, Any]) -> dict[str, Any]:
    print("\n" + "=" * 72 + "\nP1: COMPLETE 40-SUBJECT ERP CORE P3 (EXACT NEURALBENCH N=40 COHORT)\n" + "=" * 72)
    recs = load_erpcore_task("P3")
    print(f"Loaded {len(recs)} P3 subjects (complete ERP CORE cohort!)")

    # 1. Human ERP preprocessing (0.1-30 Hz, P9/P10 mastoids, -200..0ms baseline)
    hdata = extract_erpcore_human_epochs(recs, "P3")
    y_h, subs_h = hdata["y"], hdata["subject_ids"]
    X_h50 = hdata["epochs_50"][:, :, hdata["times_50"] >= 0.0].reshape(len(y_h), -1)

    # 2. Exact UB-matched preprocessing (0.1-75 Hz, 200 Hz, RobustScaler, [0, 1s])
    X_l, y_l, s_l, p_l = [], [], [], []
    for rec in recs:
        Xs, ys, _ = _preprocess_recording_for_spec(rec, FM_SPECS["ub_base"], tmin=0.0, duration=1.0)
        X_l.append(Xs); y_l.append(ys)
        s_l.append(np.full(len(ys), rec.subject_id, dtype=object))
        p_l.append(np.repeat(rec.mni_pos.astype(np.float32)[None, :, :], len(ys), axis=0))
    X200 = np.concatenate(X_l, 0)
    y = np.concatenate(y_l, 0)
    subs = np.concatenate(s_l, 0)
    pos = np.concatenate(p_l, 0)
    X50_m = X200.reshape(len(y), 30, 50, 4).mean(-1).reshape(len(y), -1)
    Xbp_m = extract_bandpower_features(X200, sfreq=200.0)
    X_matched_psd = np.concatenate([X50_m, Xbp_m], axis=1)

    m_tr, m_va, m_te = _neuralbench_p3_split_masks(subs)
    mh_tr, mh_va, mh_te = _neuralbench_p3_split_masks(subs_h)
    print(
        f"Total trials: {len(y)} | Exact NeuralBench seed=33 split: "
        f"train={m_tr.sum()} ({len(set(subs[m_tr]))} subs), val={m_va.sum()} ({len(set(subs[m_va]))} subs), "
        f"test={m_te.sum()} ({len(set(subs[m_te]))} subs: {sorted(set(subs[m_te]))})"
    )

    out: dict[str, Any] = {
        "n_subjects": len(recs),
        "n_trials": int(len(y)),
        "nb_test_subjects": sorted(set(subs[m_te])),
        "full40_5fold_cross": {},
        "full40_within": {},
        "nb_seed33_split": {},
        "full40_sparse_montages": {},
    }
    master_out["p1_full40_erpcore_p3"] = out

    # --- 5-Fold GroupKFold & Within-Subject across ALL 40 SUBJECTS ---
    for name, arr, yy, ss, clf in [
        ("Human_1Feat_Scalar", hdata["scalar"], y_h, subs_h, "logreg"),
        ("Human_MVPA_LDA", X_h50, y_h, subs_h, "lda"),
        ("Matched_MVPA_PSD_LR", X_matched_psd, y, subs, "logreg"),
    ]:
        rc = evaluate_feature_matrix(arr, yy, ss, mode="cross_subject", classifier=clf)
        rw = evaluate_feature_matrix(arr, yy, ss, mode="within_subject", classifier=clf)
        out["full40_5fold_cross"][name] = {"auroc_mean": rc["auroc_mean"], "auroc_std": rc["auroc_std"], "bacc_mean": rc["bacc_mean"], "per_subject_auroc": rc["per_subject_auroc"]}
        out["full40_within"][name] = {"auroc_mean": rw["auroc_mean"], "auroc_std": rw["auroc_std"], "per_subject_auroc": rw["per_subject_auroc"]}
        print(f"  [40-SUB BASE] {name:24s} | 5F-Cross AUROC={rc['auroc_mean']:.4f} (±{rc['auroc_std']:.4f}) | Within={rw['auroc_mean']:.4f}")

    # Matched xDAWN + Riemannian (exact NeuralBench green bar!) on full 40 subjects
    rxd_c = evaluate_xdawn_riemannian(X200, y, subs, mode="cross_subject", nfilter=4)
    rxd_w = evaluate_xdawn_riemannian(X200, y, subs, mode="within_subject", nfilter=4)
    out["full40_5fold_cross"]["Matched_xDAWN_Riemann"] = {"auroc_mean": rxd_c["auroc_mean"], "auroc_std": rxd_c["auroc_std"], "bacc_mean": rxd_c["bacc_mean"], "per_subject_auroc": rxd_c["per_subject_auroc"]}
    out["full40_within"]["Matched_xDAWN_Riemann"] = {"auroc_mean": rxd_w["auroc_mean"], "auroc_std": rxd_w["auroc_std"], "per_subject_auroc": rxd_w["per_subject_auroc"]}
    print(f"  [40-SUB BASE] {'Matched_xDAWN_Riemann':24s} | 5F-Cross AUROC={rxd_c['auroc_mean']:.4f} (±{rxd_c['auroc_std']:.4f}) BAcc={rxd_c['bacc_mean']:.4f} | Within={rxd_w['auroc_mean']:.4f}")

    # Frozen Foundation Models across ALL 40 SUBJECTS
    fm_embs = {}
    for mkey in ["ub_base", "reve_large", "luna_huge"]:
        fres = extract_fm_features(recs, model_key=mkey, tmin=0.0, duration=1.0)
        fm_embs[mkey] = fres
        for tag, Xemb in [("mean", fres["X_mean"]), ("struct", fres["X_struct"])]:
            nm = f"FM_{mkey}_{tag}"
            rc = evaluate_feature_matrix(Xemb, fres["y"], fres["subject_ids"], mode="cross_subject")
            rw = evaluate_feature_matrix(Xemb, fres["y"], fres["subject_ids"], mode="within_subject")
            out["full40_5fold_cross"][nm] = {"auroc_mean": rc["auroc_mean"], "auroc_std": rc["auroc_std"], "bacc_mean": rc["bacc_mean"], "per_subject_auroc": rc["per_subject_auroc"]}
            out["full40_within"][nm] = {"auroc_mean": rw["auroc_mean"], "auroc_std": rw["auroc_std"], "per_subject_auroc": rw["per_subject_auroc"]}
            print(f"  [40-SUB FM]   {nm:24s} | 5F-Cross AUROC={rc['auroc_mean']:.4f} (±{rc['auroc_std']:.4f}) | Within={rw['auroc_mean']:.4f}")

    # Paired stats across all 40 subjects
    print("\n  --- Full 40-Subject Paired Stats (Cross-Subject & Within-Subject) ---")
    paired_stats = {}
    for mode_key, ref_name in [("full40_5fold_cross", "Matched_MVPA_PSD_LR"), ("full40_5fold_cross", "Matched_xDAWN_Riemann"), ("full40_within", "Matched_xDAWN_Riemann")]:
        ref = out[mode_key][ref_name]["per_subject_auroc"]
        for m in ["FM_ub_base_struct", "FM_reve_large_struct", "FM_luna_huge_struct"]:
            cur = out[mode_key][m]["per_subject_auroc"]
            ss = sorted(set(ref) & set(cur))
            a = np.array([cur[s] for s in ss]); b = np.array([ref[s] for s in ss])
            t, pt = ttest_rel(a, b); _, pw = wilcoxon(a - b)
            paired_stats[f"{mode_key}__{m}_vs_{ref_name}"] = {"delta": float(np.mean(a - b)), "t": float(t), "p_t": float(pt), "p_w": float(pw)}
            print(f"  [{mode_key}] {m:22s} vs {ref_name:22s}: {a.mean():.4f} vs {b.mean():.4f} | Δ={np.mean(a-b):+.4f} (t={t:+.2f}, p_t={pt:.4g}, p_w={pw:.4g})")
    out["paired_stats_40sub"] = paired_stats
    _save_incremental(master_out)

    # --- SPARSE MONTAGES (4ch & 8ch) ON FULL 40-SUBJECT P3 ---
    print("\n  --- Sparse-Montage Robustness on Complete 40-Subject P3 (Fig. S9c check) ---")
    subsets = {
        "4ch_midline": ["Fz", "Cz", "Pz", "Oz"],
        "4ch_muse_like": ["Fp1", "Fp2", "P7", "P8"],
        "8ch_portable": ["Fz", "Cz", "Pz", "Oz", "C3", "C4", "P7", "P8"],
    }
    for sname, keep_chs in subsets.items():
        sub_recs = []
        for r in recs:
            rc = r.raw_eeg.copy().pick(keep_chs)
            idx = [r.ch_names.index(c) for c in keep_chs]
            sub_recs.append(replace(r, raw_eeg=rc, ch_names=list(rc.ch_names), mni_pos=r.mni_pos[idx]))
        ch_idx = [recs[0].ch_names.index(c) for c in keep_chs]
        Xsub = X200[:, ch_idx, :]
        Xsub50 = Xsub.reshape(len(y), len(keep_chs), 50, 4).mean(-1).reshape(len(y), -1)
        Xsubbp = extract_bandpower_features(Xsub, sfreq=200.0)
        Xsub_psd = np.concatenate([Xsub50, Xsubbp], axis=1)
        r_psd_c = evaluate_feature_matrix(Xsub_psd, y, subs, mode="cross_subject")
        r_psd_w = evaluate_feature_matrix(Xsub_psd, y, subs, mode="within_subject")
        r_xd_c = evaluate_xdawn_riemannian(Xsub, y, subs, mode="cross_subject", nfilter=min(2, len(keep_chs) // 2))
        fres_ub_s = extract_fm_features(sub_recs, model_key="ub_base", tmin=0.0, duration=1.0)
        r_ub_c = evaluate_feature_matrix(fres_ub_s["X_struct"], fres_ub_s["y"], fres_ub_s["subject_ids"], mode="cross_subject")
        r_ub_w = evaluate_feature_matrix(fres_ub_s["X_struct"], fres_ub_s["y"], fres_ub_s["subject_ids"], mode="within_subject")
        fres_rv_s = extract_fm_features(sub_recs, model_key="reve_large", tmin=0.0, duration=1.0)
        r_rv_c = evaluate_feature_matrix(fres_rv_s["X_struct"], fres_rv_s["y"], fres_rv_s["subject_ids"], mode="cross_subject")
        ss = sorted(r_ub_c["per_subject_auroc"].keys())
        a = np.array([r_ub_c["per_subject_auroc"][k] for k in ss])
        b = np.array([r_psd_c["per_subject_auroc"][k] for k in ss])
        t_st, p_t = ttest_rel(a, b); _, p_w = wilcoxon(a - b)
        out["full40_sparse_montages"][sname] = {
            "channels": keep_chs,
            "Matched_MVPA_PSD_cross": r_psd_c["auroc_mean"],
            "Matched_MVPA_PSD_within": r_psd_w["auroc_mean"],
            "Matched_xDAWN_cross": r_xd_c["auroc_mean"],
            "UB_Base_struct_cross": r_ub_c["auroc_mean"],
            "UB_Base_struct_within": r_ub_w["auroc_mean"],
            "REVE_Large_struct_cross": r_rv_c["auroc_mean"],
            "UB_minus_PSD_cross": float(np.mean(a - b)),
            "p_ttest": float(p_t),
            "p_wilcoxon": float(p_w),
        }
        print(
            f"  [40-SUB {sname:13s}] PSD={r_psd_c['auroc_mean']:.4f} | xDAWN={r_xd_c['auroc_mean']:.4f} | "
            f"UB-Base={r_ub_c['auroc_mean']:.4f} (Δ={np.mean(a-b):+.4f}, p={p_t:.4g}) | REVE-L={r_rv_c['auroc_mean']:.4f} | "
            f"Within PSD={r_psd_w['auroc_mean']:.4f} vs UB={r_ub_w['auroc_mean']:.4f}"
        )
    _save_incremental(master_out)

    # --- EXACT NEURALBENCH SEED=33 SINGLE SPLIT (24 train / 8 val / 8 test) ---
    print("\n  --- Exact NeuralBench Split (24 train / 8 val / 8 test, seed=33) ---")
    # Human MVPA LDA on exact seed=33 split
    lda = make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"))
    lda.fit(X_h50[mh_tr], y_h[mh_tr])
    out["nb_seed33_split"]["Human_MVPA_LDA"] = _eval_split_calibrated(
        lda.predict_proba(X_h50[mh_va])[:, 1], y_h[mh_va], lda.predict_proba(X_h50[mh_te])[:, 1], y_h[mh_te], subs_h[mh_te]
    )
    r = out["nb_seed33_split"]["Human_MVPA_LDA"]
    print(f"  [NB-SPLIT] Human_MVPA_LDA        | BAcc@0.5={r['test_bacc_05']:.4f} BAcc_cal={r['test_bacc_cal']:.4f} AUROC={r['test_auroc_sub_mean']:.4f}")

    # Matched xDAWN + Riemannian (exact NeuralBench green bar!) on exact seed=33 split
    xd = XdawnCovariances(nfilter=4, estimator="oas", xdawn_estimator="oas")
    ts = TangentSpace(metric="riemann")
    Z_tr_xd = ts.fit_transform(xd.fit_transform(X200[m_tr].astype(np.float64), y[m_tr]))
    Z_va_xd = ts.transform(xd.transform(X200[m_va].astype(np.float64)))
    Z_te_xd = ts.transform(xd.transform(X200[m_te].astype(np.float64)))
    p_va_xd, _ = _exact_l2_logreg_fit_predict(Z_tr_xd, y[m_tr], Z_va_xd)
    p_te_xd, _ = _exact_l2_logreg_fit_predict(Z_tr_xd, y[m_tr], Z_te_xd)
    out["nb_seed33_split"]["Matched_xDAWN_Riemann"] = _eval_split_calibrated(p_va_xd, y[m_va], p_te_xd, y[m_te], subs[m_te])
    r = out["nb_seed33_split"]["Matched_xDAWN_Riemann"]
    print(f"  [NB-SPLIT] Matched_xDAWN_Riemann | BAcc@0.5={r['test_bacc_05']:.4f} BAcc_cal={r['test_bacc_cal']:.4f} AUROC={r['test_auroc_sub_mean']:.4f}")

    p_va_psd, _ = _exact_l2_logreg_fit_predict(X_matched_psd[m_tr], y[m_tr], X_matched_psd[m_va])
    p_te_psd, _ = _exact_l2_logreg_fit_predict(X_matched_psd[m_tr], y[m_tr], X_matched_psd[m_te])
    out["nb_seed33_split"]["Matched_MVPA_PSD_LR"] = _eval_split_calibrated(p_va_psd, y[m_va], p_te_psd, y[m_te], subs[m_te])
    r = out["nb_seed33_split"]["Matched_MVPA_PSD_LR"]
    print(f"  [NB-SPLIT] Matched_MVPA_PSD_LR   | BAcc@0.5={r['test_bacc_05']:.4f} BAcc_cal={r['test_bacc_cal']:.4f} AUROC={r['test_auroc_sub_mean']:.4f}")

    for mkey in ["ub_base", "reve_large", "luna_huge"]:
        Xemb = fm_embs[mkey]["X_struct"]
        p_va_f, _ = _exact_l2_logreg_fit_predict(Xemb[m_tr], y[m_tr], Xemb[m_va])
        p_te_f, _ = _exact_l2_logreg_fit_predict(Xemb[m_tr], y[m_tr], Xemb[m_te])
        out["nb_seed33_split"][f"FM_{mkey}_struct"] = _eval_split_calibrated(p_va_f, y[m_va], p_te_f, y[m_te], subs[m_te])
        r = out["nb_seed33_split"][f"FM_{mkey}_struct"]
        print(f"  [NB-SPLIT] FM_{mkey:10s}_struct | BAcc@0.5={r['test_bacc_05']:.4f} BAcc_cal={r['test_bacc_cal']:.4f} AUROC={r['test_auroc_sub_mean']:.4f}")
    _save_incremental(master_out)

    # Task-specific top CNNs from Banville et al. Fig. 3a / Fig. S3: SimpleConvTimeAgg & Deep4Net (3 seeds!)
    sc_cfg = yaml.safe_load(
        open("/Users/fulkanjou/EEGFound/venv/lib/python3.12/site-packages/neuralbench/models/simpleconv_time_agg.yaml")
    )["brain_model_config"]

    def make_simpleconv():
        m = SimpleConvTimeAgg(**sc_cfg).build(n_spatial_locations=30, n_outputs=2)
        m._takes_pos = True
        return m

    def make_deep4net():
        return Deep4Net(n_chans=30, n_outputs=2, n_times=200, final_conv_length="auto")

    out["nb_seed33_split"]["SimpleConvTimeAgg"] = _train_neural_single_split(
        make_simpleconv, X200[m_tr], pos[m_tr], y[m_tr], X200[m_va], pos[m_va], y[m_va], X200[m_te], pos[m_te], y[m_te], subs[m_te], lr=3e-4, wd=1e-2
    )
    r = out["nb_seed33_split"]["SimpleConvTimeAgg"]
    print(f"  [NB-SPLIT] SimpleConvTimeAgg (4.2M) | BAcc@0.5={r['test_bacc_05_mean']:.4f}±{r['test_bacc_05_std']:.4f} BAcc_cal={r['test_bacc_cal_mean']:.4f} AUROC={r['test_auroc_sub_mean']:.4f}")

    out["nb_seed33_split"]["Deep4Net"] = _train_neural_single_split(
        make_deep4net, X200[m_tr], pos[m_tr], y[m_tr], X200[m_va], pos[m_va], y[m_va], X200[m_te], pos[m_te], y[m_te], subs[m_te], lr=1e-3, wd=1e-2
    )
    r = out["nb_seed33_split"]["Deep4Net"]
    print(f"  [NB-SPLIT] Deep4Net (200k)          | BAcc@0.5={r['test_bacc_05_mean']:.4f}±{r['test_bacc_05_std']:.4f} BAcc_cal={r['test_bacc_cal_mean']:.4f} AUROC={r['test_auroc_sub_mean']:.4f}")
    _save_incremental(master_out)

    # Exact NeuralBench 3-seed AP-frozen, AP-LoRA, Full AP-FT, and AP-FT from scratch on ALL 40 SUBJECTS!
    for strat in ["ap_frozen", "ap_lora", "ap_ft", "ap_ft_scratch"]:
        out["nb_seed33_split"][f"UB_Base_{strat}"] = _train_ub_single_split(
            strat, X200[m_tr], pos[m_tr], y[m_tr], X200[m_va], pos[m_va], y[m_va], X200[m_te], pos[m_te], y[m_te], subs[m_te], seeds=(0, 1, 2), tag="P3-40"
        )
        r = out["nb_seed33_split"][f"UB_Base_{strat}"]
        print(f"  [NB-SPLIT] UB_Base_{strat:13s} | BAcc@0.5={r['test_bacc_05_mean']:.4f}±{r['test_bacc_05_std']:.4f} BAcc_cal={r['test_bacc_cal_mean']:.4f} AUROC={r['test_auroc_sub_mean']:.4f}")
        _save_incremental(master_out)

    return out


def run_p2_lrp_neuralbench_window() -> dict[str, Any]:
    """P2: ERP CORE LRP with NeuralBench's exact start=-0.8s, duration=1.0s pre-response window."""
    print("\n" + "=" * 72 + "\nP2: ERP CORE LRP WITH EXACT NEURALBENCH WINDOW ([-0.8, +0.2]s)\n" + "=" * 72)
    recs = load_erpcore_task("LRP")
    out: dict[str, Any] = {"window": [-0.8, 0.2], "n_subjects": len(recs), "models": {}}

    # Matched classical on [-0.8, +0.2] s
    X_l, y_l, s_l = [], [], []
    for rec in recs:
        Xs, ys, _ = _preprocess_recording_for_spec(rec, FM_SPECS["ub_base"], tmin=-0.8, duration=1.0)
        X_l.append(Xs); y_l.append(ys); s_l.append(np.full(len(ys), rec.subject_id, dtype=object))
    X200 = np.concatenate(X_l, 0); y = np.concatenate(y_l, 0); s = np.concatenate(s_l, 0)
    X50 = X200.reshape(len(y), 30, 50, 4).mean(-1).reshape(len(y), -1)
    Xbp = extract_bandpower_features(X200, sfreq=200.0)
    X_psd = np.concatenate([X50, Xbp], axis=1)

    for nm, fn in [
        ("Matched_MVPA_PSD_LR", lambda m: evaluate_feature_matrix(X_psd, y, s, mode=m)),
        ("Matched_xDAWN_Riemann", lambda m: evaluate_xdawn_riemannian(X200, y, s, mode=m, nfilter=4)),
    ]:
        rc = fn("cross_subject"); rw = fn("within_subject")
        out["models"][nm] = {"cross_auroc": rc["auroc_mean"], "cross_bacc": rc["bacc_mean"], "within_auroc": rw["auroc_mean"]}
        print(f"  [BASE -0.8..+0.2s] {nm:22s} | Cross AUROC={rc['auroc_mean']:.4f} BAcc={rc['bacc_mean']:.4f} | Within={rw['auroc_mean']:.4f}")

    for mkey in ["ub_base", "reve_large", "luna_huge"]:
        fres = extract_fm_features(recs, model_key=mkey, tmin=-0.8, duration=1.0)
        rc = evaluate_feature_matrix(fres["X_struct"], fres["y"], fres["subject_ids"], mode="cross_subject")
        rw = evaluate_feature_matrix(fres["X_struct"], fres["y"], fres["subject_ids"], mode="within_subject")
        out["models"][f"FM_{mkey}_struct"] = {"cross_auroc": rc["auroc_mean"], "cross_bacc": rc["bacc_mean"], "within_auroc": rw["auroc_mean"]}
        print(f"  [FM   -0.8..+0.2s] {mkey:22s} | Cross AUROC={rc['auroc_mean']:.4f} BAcc={rc['bacc_mean']:.4f} | Within={rw['auroc_mean']:.4f}")
    return out


def run_p3_mne_sample_4class_multimodal() -> dict[str, Any]:
    """P3: Meta's own tutorial & Fig. S3/S4 Audiovisual decoding on EEG, MEG, and Joint MEG+EEG."""
    print("\n" + "=" * 72 + "\nP3: MNE SAMPLE 4-CLASS MULTIMODAL (EEG + MEG + JOINT MEG/EEG)\n" + "=" * 72)
    fif = MNE_DATA_ROOT / "MNE-sample-data" / "MEG" / "sample" / "sample_audvis_raw.fif"
    raw = mne.io.read_raw_fif(str(fif), preload=False, verbose=False)
    events = mne.find_events(raw, stim_channel="STI 014", verbose=False)
    events = events[np.isin(events[:, 2], [1, 2, 3, 4])]
    onsets = (events[:, 0] - raw.first_samp) / raw.info["sfreq"]
    labels = events[:, 2] - 1  # 0=L_tone, 1=R_tone, 2=L_check, 3=R_check
    print(f"4-class trials: {len(labels)}, counts={np.bincount(labels).tolist()}")

    device = get_device()
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)

    def eval_ridge(X: np.ndarray, y_sub: np.ndarray) -> tuple[float, float]:
        accs = []
        for tr, te in skf.split(X, y_sub):
            sc = StandardScaler()
            Xtr = np.nan_to_num(sc.fit_transform(X[tr]), 0.0).astype(np.float64)
            Xte = np.nan_to_num(sc.transform(X[te]), 0.0).astype(np.float64)
            # Exact fast Gram-matrix orthogonal basis when D >> N (bit-exact Ridge!)
            if Xtr.shape[1] > Xtr.shape[0]:
                G = Xtr @ Xtr.T
                eigvals, eigvecs = np.linalg.eigh(G)
                k = eigvals > 1e-8 * eigvals[-1]
                s = np.sqrt(eigvals[k])
                U = eigvecs[:, k]
                # Ztr = U * s, V = Xtr.T @ (U / s), Zte = (Xte @ Xtr.T) @ (U / s)
                Ztr = U * s[None, :]
                Zte = (Xte @ Xtr.T) @ (U / s[None, :])
            else:
                Ztr, Zte = Xtr, Xte
            clf = RidgeClassifierCV(alphas=np.logspace(0, 6, 13))
            clf.fit(Ztr, y_sub[tr])
            accs.append(balanced_accuracy_score(y_sub[te], clf.predict(Zte)))
        return float(np.mean(accs)), float(np.std(accs))

    def eval_xdawn(X_3d_list: list[np.ndarray], y_sub: np.ndarray) -> tuple[float, float]:
        accs = []
        for tr, te in skf.split(X_3d_list[0], y_sub):
            Ztr_parts, Zte_parts = [], []
            for X_3d in X_3d_list:
                X64 = X_3d.astype(np.float64)
                xd = XdawnCovariances(nfilter=4, estimator="oas", xdawn_estimator="oas")
                ts = TangentSpace(metric="riemann")
                Ztr_parts.append(ts.fit_transform(xd.fit_transform(X64[tr], y_sub[tr])))
                Zte_parts.append(ts.transform(xd.transform(X64[te])))
            Ztr = np.concatenate(Ztr_parts, axis=1)
            Zte = np.concatenate(Zte_parts, axis=1)
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000))
            clf.fit(Ztr, y_sub[tr])
            accs.append(balanced_accuracy_score(y_sub[te], clf.predict(Zte)))
        return float(np.mean(accs)), float(np.std(accs))

    out: dict[str, Any] = {"n_trials": int(len(labels)), "models": {}, "subtasks": {}}

    ub_tokens: dict[str, np.ndarray] = {}
    ub_mean: dict[str, np.ndarray] = {}
    raw_sigs: dict[str, np.ndarray] = {}

    for dev_name in ("eeg", "meg"):
        proc = load_processor("base", device=dev_name)
        inp = proc(fif, starts=onsets.tolist(), duration=1.0)
        X_sig = inp["x"].float().numpy()
        raw_sigs[dev_name] = X_sig
        X_sig_flat = X_sig.reshape(len(labels), -1)  # Exact Meta tutorial flattened 200Hz signal!

        bacc_raw_ridge, sd_rr = eval_ridge(X_sig_flat, labels)
        bacc_xdawn, sd_xd = eval_xdawn([X_sig], labels)
        out["models"][f"{dev_name.upper()}_RawSignal_Ridge"] = bacc_raw_ridge
        out["models"][f"{dev_name.upper()}_xDAWN_Riemann"] = bacc_xdawn
        print(f"  [{dev_name.upper()} BASE] RawSignal_Ridge={bacc_raw_ridge:.4f}±{sd_rr:.4f} | xDAWN_Riemann={bacc_xdawn:.4f}±{sd_xd:.4f}")

        enc = load_encoder("base", device=dev_name, progress=False).eval().to(device)
        toks_chunks = []
        with torch.no_grad():
            for i in range(0, len(labels), 16):
                batch_inp = {k: v[i : i + 16].to(device) for k, v in inp.items()}
                toks_chunks.append(enc(**batch_inp).float().cpu().numpy())
        toks = np.concatenate(toks_chunks, 0)  # (N, C*2, 768)
        ub_mean[dev_name] = toks.mean(axis=1)
        ub_tokens[dev_name] = toks.reshape(len(labels), -1)
        bacc_ub_mean, _ = eval_ridge(ub_mean[dev_name], labels)
        bacc_ub_struct, sd_us = eval_ridge(ub_tokens[dev_name], labels)
        out["models"][f"{dev_name.upper()}_UB_Base_mean"] = bacc_ub_mean
        out["models"][f"{dev_name.upper()}_UB_Base_struct"] = bacc_ub_struct
        print(f"  [{dev_name.upper()} UB]   UB_Base_mean={bacc_ub_mean:.4f} | UB_Base_struct={bacc_ub_struct:.4f}±{sd_us:.4f}")

        del enc
        gc.collect()
        if device.type == "mps":
            torch.mps.empty_cache()

    # Joint MEG + EEG fusion (testing Figure S10b multi-device combination!)
    X_joint_raw = np.concatenate(
        [raw_sigs["eeg"].reshape(len(labels), -1), raw_sigs["meg"].reshape(len(labels), -1)], axis=1
    )
    X_joint_ub = np.concatenate([ub_tokens["eeg"], ub_tokens["meg"]], axis=1)
    bacc_joint_raw, _ = eval_ridge(X_joint_raw, labels)
    bacc_joint_xd, _ = eval_xdawn([raw_sigs["eeg"], raw_sigs["meg"]], labels)
    bacc_joint_ub, _ = eval_ridge(X_joint_ub, labels)
    out["models"]["JOINT_MEG_EEG_Raw_Ridge"] = bacc_joint_raw
    out["models"]["JOINT_MEG_EEG_xDAWN_Riemann"] = bacc_joint_xd
    out["models"]["JOINT_MEG_EEG_UB_Base_struct"] = bacc_joint_ub
    print(
        f"  [JOINT]   Raw_MEG+EEG_Ridge={bacc_joint_raw:.4f} | xDAWN_MEG+EEG={bacc_joint_xd:.4f} | "
        f"UB_Base_MEG+EEG_struct={bacc_joint_ub:.4f}"
    )

    # Tutorial subtasks: tone left/right & checkerboard left/right
    for sub_name, mask in [("tone_LR", labels < 2), ("checkerboard_LR", labels >= 2)]:
        ysub = labels[mask]
        sub_d = {}
        for dev in ("eeg", "meg"):
            sub_d[f"{dev.upper()}_Raw_Ridge"] = eval_ridge(raw_sigs[dev][mask].reshape(mask.sum(), -1), ysub)[0]
            sub_d[f"{dev.upper()}_xDAWN"] = eval_xdawn([raw_sigs[dev][mask]], ysub)[0]
            sub_d[f"{dev.upper()}_UB_Base_struct"] = eval_ridge(ub_tokens[dev][mask], ysub)[0]
        sub_d["JOINT_xDAWN"] = eval_xdawn([raw_sigs["eeg"][mask], raw_sigs["meg"][mask]], ysub)[0]
        sub_d["JOINT_UB_Base_struct"] = eval_ridge(X_joint_ub[mask], ysub)[0]
        out["subtasks"][sub_name] = sub_d
        print(f"  [SUBTASK {sub_name:15s}] EEG: Raw={sub_d['EEG_Raw_Ridge']:.3f} xDAWN={sub_d['EEG_xDAWN']:.3f} UB={sub_d['EEG_UB_Base_struct']:.3f} | MEG: Raw={sub_d['MEG_Raw_Ridge']:.3f} xDAWN={sub_d['MEG_xDAWN']:.3f} UB={sub_d['MEG_UB_Base_struct']:.3f}")
    return out


def run_p4_eegbci_cuedelay_test() -> dict[str, Any]:
    """P4: Does NeuralBench's start=+0.5s cue delay remove the EEGBCI HEOG eye-movement shortcut?"""
    print("\n" + "=" * 72 + "\nP4: EEGBCI MOTOR IMAGERY CUE-DELAY (+0.5s) HEOG SHORTCUT CHECK\n" + "=" * 72)
    recs = load_eegbci_motor_imagery(max_subjects=20)
    from benchmark.run_non_erp import _extract_clean_epochs

    # Extract [0.5, 4.0s] (3.5 s strictly after visual cue ERP!)
    ep_low, y, s, chs = _extract_clean_epochs(recs, 0.3, 4.0, 160.0, tmin=0.5, duration=3.5, avg_ref=True)
    i_f7, i_f8 = chs.index("F7"), chs.index("F8")
    i_af7, i_af8 = chs.index("AF7"), chs.index("AF8")
    heog_1 = ((ep_low[:, i_f7, :] - ep_low[:, i_f8, :]) + (ep_low[:, i_af7, :] - ep_low[:, i_af8, :])).mean(-1, keepdims=True)
    frontal_idx = [chs.index(c) for c in ["Fp1", "Fp2", "AF7", "AF8", "F7", "F8", "Fpz", "AF3", "AF4"] if c in chs]
    ep_low_ds = ep_low[:, frontal_idx, :].reshape(len(y), len(frontal_idx), 35, 16).mean(-1).reshape(len(y), -1)

    r_h1 = evaluate_feature_matrix(heog_1, y, s, mode="cross_subject")
    r_f9 = evaluate_feature_matrix(ep_low_ds, y, s, mode="cross_subject")
    print(f"  [t=+0.5..4.0s] HEOG 1-Feat (F7-F8+AF7-AF8, 0.3-4Hz) Cross AUROC={r_h1['auroc_mean']:.4f}")
    print(f"  [t=+0.5..4.0s] Frontal 9ch (0.3-4Hz sustained gaze) Cross AUROC={r_f9['auroc_mean']:.4f}")

    # Compare broadband UB-Base and CBraMod at t=+0.5..3.5s
    out = {
        "window": [0.5, 4.0],
        "HEOG_1Feat_cross": r_h1["auroc_mean"],
        "Frontal_9ch_0.3_4Hz_cross": r_f9["auroc_mean"],
    }
    for mkey in ["ub_base", "cbramod"]:
        fres = extract_fm_features(recs, model_key=mkey, tmin=0.5, duration=3.0, batch_size=16)
        rc = evaluate_feature_matrix(fres["X_struct"], fres["y"], fres["subject_ids"], mode="cross_subject")
        out[f"FM_{mkey}_broadband_delay05_cross"] = rc["auroc_mean"]
        print(f"  [t=+0.5..3.5s] FM_{mkey:10s} broadband Cross AUROC={rc['auroc_mean']:.4f}")
    return out


def run_p5_noise_robustness_p3() -> dict[str, Any]:
    """P5: Additive Gaussian noise sweep on unseen ERP CORE P3 (SNR = +6, 0, -6 dB, mirroring Fig. S9b)."""
    print("\n" + "=" * 72 + "\nP5: ADDITIVE NOISE ROBUSTNESS SWEEP ON UNSEEN P3 (Fig. S9b CHECK)\n" + "=" * 72)
    recs = load_erpcore_task("P3", subjects=list(range(1, 17)))
    out: dict[str, Any] = {}

    for snr_db in [6, 0, -6]:
        rng = np.random.RandomState(100 + snr_db)
        noisy_recs = []
        for r in recs:
            rc = r.raw_eeg.copy()
            d = rc.get_data()
            sig_std = np.std(d, axis=1, keepdims=True)
            noise_scale = sig_std * (10.0 ** (-snr_db / 20.0))
            rc._data = d + rng.randn(*d.shape) * noise_scale
            noisy_recs.append(replace(r, raw_eeg=rc))

        # Matched MVPA+PSD & xDAWN on noisy data
        X_l, y_l, s_l = [], [], []
        for r in noisy_recs:
            Xs, ys, _ = _preprocess_recording_for_spec(r, FM_SPECS["ub_base"], tmin=0.0, duration=1.0)
            X_l.append(Xs); y_l.append(ys); s_l.append(np.full(len(ys), r.subject_id, dtype=object))
        X200 = np.concatenate(X_l, 0); y = np.concatenate(y_l, 0); s = np.concatenate(s_l, 0)
        X50 = X200.reshape(len(y), 30, 50, 4).mean(-1).reshape(len(y), -1)
        Xbp = extract_bandpower_features(X200, sfreq=200.0)
        X_psd = np.concatenate([X50, Xbp], axis=1)

        r_psd = evaluate_feature_matrix(X_psd, y, s, mode="cross_subject")
        r_xd = evaluate_xdawn_riemannian(X200, y, s, mode="cross_subject", nfilter=4)
        fres_ub = extract_fm_features(noisy_recs, model_key="ub_base", tmin=0.0, duration=1.0)
        r_ub = evaluate_feature_matrix(fres_ub["X_struct"], fres_ub["y"], fres_ub["subject_ids"], mode="cross_subject")
        fres_rv = extract_fm_features(noisy_recs, model_key="reve_large", tmin=0.0, duration=1.0)
        r_rv = evaluate_feature_matrix(fres_rv["X_struct"], fres_rv["y"], fres_rv["subject_ids"], mode="cross_subject")

        out[f"snr_{snr_db}dB"] = {
            "Matched_MVPA_PSD_cross": r_psd["auroc_mean"],
            "Matched_xDAWN_cross": r_xd["auroc_mean"],
            "UB_Base_struct_cross": r_ub["auroc_mean"],
            "REVE_Large_struct_cross": r_rv["auroc_mean"],
        }
        print(
            f"  [SNR={snr_db:+3d} dB] PSD={r_psd['auroc_mean']:.4f} | xDAWN={r_xd['auroc_mean']:.4f} | "
            f"UB-Base={r_ub['auroc_mean']:.4f} | REVE-Large={r_rv['auroc_mean']:.4f}"
        )
    return out


def run_p6_n170_ap_ft() -> dict[str, Any]:
    """P6: ERP CORE N170 exact held-out 8 NeuralBench test subjects (AP-FT vs SimpleConvTimeAgg vs Deep4Net vs xDAWN)."""
    print("\n" + "=" * 72 + "\nP6: ERP CORE N170 HELD-OUT NEURALBENCH TEST SUBJECTS (AP-FT vs CNNs vs xDAWN)\n" + "=" * 72)
    recs = load_erpcore_task("N170")
    X_l, y_l, s_l, p_l = [], [], [], []
    for rec in recs:
        Xs, ys, _ = _preprocess_recording_for_spec(rec, FM_SPECS["ub_base"], tmin=0.0, duration=1.0)
        X_l.append(Xs); y_l.append(ys)
        s_l.append(np.full(len(ys), rec.subject_id, dtype=object))
        p_l.append(np.repeat(rec.mni_pos.astype(np.float32)[None, :, :], len(ys), axis=0))
    X200 = np.concatenate(X_l, 0); y = np.concatenate(y_l, 0); subs = np.concatenate(s_l, 0); pos = np.concatenate(p_l, 0)
    te_ids = {f"sub-{n:03d}" for n in NEURALBENCH_TEST_SUBJECTS}
    m_te = np.isin(subs, list(te_ids))
    non_te_subs = sorted(set(subs[~m_te]))
    va_ids = set(non_te_subs[-2:])
    m_va = np.isin(subs, list(va_ids))
    m_tr = (~m_te) & (~m_va)
    print(f"N170 split: train={m_tr.sum()} ({len(set(subs[m_tr]))} subs), val={m_va.sum()} ({len(set(subs[m_va]))} subs), NB-test={m_te.sum()} ({len(set(subs[m_te]))} subs)")

    out: dict[str, Any] = {"n_test_subjects": int(len(set(subs[m_te]))), "models": {}}

    xd = XdawnCovariances(nfilter=4, estimator="oas", xdawn_estimator="oas")
    ts = TangentSpace(metric="riemann")
    Ztr = ts.fit_transform(xd.fit_transform(X200[m_tr].astype(np.float64), y[m_tr]))
    Zva = ts.transform(xd.transform(X200[m_va].astype(np.float64)))
    Zte = ts.transform(xd.transform(X200[m_te].astype(np.float64)))
    pva, _ = _exact_l2_logreg_fit_predict(Ztr, y[m_tr], Zva)
    pte, _ = _exact_l2_logreg_fit_predict(Ztr, y[m_tr], Zte)
    out["models"]["Matched_xDAWN_Riemann"] = _eval_split_calibrated(pva, y[m_va], pte, y[m_te], subs[m_te])
    r = out["models"]["Matched_xDAWN_Riemann"]
    print(f"  [N170-NB] Matched_xDAWN_Riemann | BAcc@0.5={r['test_bacc_05']:.4f} BAcc_cal={r['test_bacc_cal']:.4f} AUROC={r['test_auroc_sub_mean']:.4f}")

    sc_cfg = yaml.safe_load(
        open("/Users/fulkanjou/EEGFound/venv/lib/python3.12/site-packages/neuralbench/models/simpleconv_time_agg.yaml")
    )["brain_model_config"]

    def make_sc():
        m = SimpleConvTimeAgg(**sc_cfg).build(n_spatial_locations=30, n_outputs=2)
        m._takes_pos = True
        return m

    out["models"]["SimpleConvTimeAgg"] = _train_neural_single_split(
        make_sc, X200[m_tr], pos[m_tr], y[m_tr], X200[m_va], pos[m_va], y[m_va], X200[m_te], pos[m_te], y[m_te], subs[m_te], lr=3e-4, wd=1e-2, seeds=(0, 1, 2)
    )
    r = out["models"]["SimpleConvTimeAgg"]
    print(f"  [N170-NB] SimpleConvTimeAgg     | BAcc@0.5={r['test_bacc_05_mean']:.4f}±{r['test_bacc_05_std']:.4f} AUROC={r['test_auroc_sub_mean']:.4f}")

    out["models"]["Deep4Net"] = _train_neural_single_split(
        lambda: Deep4Net(n_chans=30, n_outputs=2, n_times=200, final_conv_length="auto"),
        X200[m_tr], pos[m_tr], y[m_tr], X200[m_va], pos[m_va], y[m_va], X200[m_te], pos[m_te], y[m_te], subs[m_te], lr=1e-3, wd=1e-2, seeds=(0, 1, 2)
    )
    r = out["models"]["Deep4Net"]
    print(f"  [N170-NB] Deep4Net              | BAcc@0.5={r['test_bacc_05_mean']:.4f}±{r['test_bacc_05_std']:.4f} AUROC={r['test_auroc_sub_mean']:.4f}")

    for strat in ["ap_frozen", "ap_lora", "ap_ft"]:
        out["models"][f"UB_Base_{strat}"] = _train_ub_single_split(
            strat, X200[m_tr], pos[m_tr], y[m_tr], X200[m_va], pos[m_va], y[m_va], X200[m_te], pos[m_te], y[m_te], subs[m_te], seeds=(0, 1, 2), tag="N170"
        )
        r = out["models"][f"UB_Base_{strat}"]
        print(f"  [N170-NB] UB_Base_{strat:13s} | BAcc@0.5={r['test_bacc_05_mean']:.4f}±{r['test_bacc_05_std']:.4f} AUROC={r['test_auroc_sub_mean']:.4f}")
    return out


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out: dict[str, Any] = {}

    out["p3_mne_4class_multimodal"] = run_p3_mne_sample_4class_multimodal()
    _save_incremental(out)

    out["p2_lrp_neuralbench_window"] = run_p2_lrp_neuralbench_window()
    _save_incremental(out)

    out["p4_eegbci_cuedelay"] = run_p4_eegbci_cuedelay_test()
    _save_incremental(out)

    out["p5_noise_robustness_p3"] = run_p5_noise_robustness_p3()
    _save_incremental(out)

    run_p1_full40_erpcore_p3(out)
    _save_incremental(out)

    out["p6_n170_ap_ft"] = run_p6_n170_ap_ft()
    _save_incremental(out)

    print(f"\nALL PAPER-MATCHED EXPERIMENTS SAVED -> {OUT_PATH}")


if __name__ == "__main__":
    main()
