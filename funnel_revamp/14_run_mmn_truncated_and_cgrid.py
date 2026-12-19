"""Phase 5 Focused Re-Run: Strictly Truncated Pre-Next-Tone MMN ([0, 0.50] s) + Extended C Grid (1e-7..10.0)
+ LaBraM 60 Hz Notch Fix Verification (N = 40 & UB-Unseen N = 8 Holdout).

Directly resolves:
  - K-M1.2: Strict pre-next-stimulus truncation on passive auditory MMN (median SOA 0.587 s, min 0.523 s)
  - B-M1:   Extended L2 LogReg C grid (1e-7..10.0) logging selected C per fold (no clipping at C = 1e-4)
  - B-M2.1: LaBraM [50.0, 60.0] Hz notch filter on US-recorded ERP CORE

Saves strictly RFC-8259 JSON to:
  funnel_revamp/results/mmn_truncated_cgrid_v1.json
"""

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
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "funnel_revamp"))

from benchmark.eeg_data import load_erpcore_task
from benchmark.foundation_models import extract_fm_features, get_device
import importlib

wb07 = importlib.import_module("07_run_n40_5fold_whitebox_and_zero_overlap")

OUT_JSON = ROOT / "funnel_revamp" / "results" / "mmn_truncated_cgrid_v1.json"
UB_HOLDOUT = {"sub-001", "sub-006", "sub-014", "sub-023", "sub-025", "sub-029", "sub-032", "sub-033"}
C_GRID = (1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0)


def _free_mem() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _fit_logreg_gpu(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, c: float, device: torch.device) -> np.ndarray:
    mu = X_tr.mean(axis=0, keepdims=True)
    sd = X_tr.std(axis=0, keepdims=True) + 1e-6
    Xtr = torch.from_numpy(((X_tr - mu) / sd).astype(np.float32)).to(device)
    Xte = torch.from_numpy(((X_te - mu) / sd).astype(np.float32)).to(device)
    yt = torch.from_numpy(y_tr.astype(np.float32)).to(device)
    n_tr, d = Xtr.shape
    w = torch.zeros(d, dtype=torch.float32, device=device, requires_grad=True)
    b = torch.zeros(1, dtype=torch.float32, device=device, requires_grad=True)
    pos = float((y_tr == 1).sum())
    neg = float((y_tr == 0).sum())
    sw = torch.where(yt == 1, n_tr / (2.0 * max(pos, 1.0)), n_tr / (2.0 * max(neg, 1.0)))
    inv_2nc = 1.0 / (2.0 * n_tr * float(c))
    opt = torch.optim.LBFGS([w, b], lr=1.0, max_iter=80, tolerance_grad=1e-5, tolerance_change=1e-8, history_size=15, line_search_fn="strong_wolfe")

    def closure() -> torch.Tensor:
        opt.zero_grad()
        lg = Xtr.matmul(w) + b
        bce = torch.nn.functional.binary_cross_entropy_with_logits(lg, yt, reduction="none")
        loss = (sw * bce).mean() + inv_2nc * torch.dot(w, w)
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        preds = (Xte.matmul(w) + b).cpu().numpy()
    del Xtr, Xte, yt, w, b, sw
    return preds


def _eval_nested_cgrid_5fold(X: np.ndarray, y: np.ndarray, subs: np.ndarray, device: torch.device) -> dict[str, Any]:
    u_subs = sorted(np.unique(subs))
    sub_to_f = {s: i // 8 for i, s in enumerate(u_subs)}
    folds = np.array([sub_to_f[s] for s in subs], dtype=np.int64)
    oof = np.zeros(len(y), dtype=np.float64)
    selected_cs: list[float] = []

    for fi in range(5):
        tr = folds != fi
        te = folds == fi
        # Inner 3-fold GroupKFold on training subjects
        gkf = GroupKFold(n_splits=3)
        best_c, best_auc = C_GRID[0], -1.0
        for c_val in C_GRID:
            va_scores = []
            for itr, iva in gkf.split(X[tr], y[tr], subs[tr]):
                p_va = _fit_logreg_gpu(X[tr][itr], y[tr][itr], X[tr][iva], c_val, device)
                va_scores.append(roc_auc_score(y[tr][iva], p_va))
            m_va = float(np.mean(va_scores))
            if m_va > best_auc:
                best_auc = m_va
                best_c = float(c_val)
        selected_cs.append(best_c)
        oof[te] = _fit_logreg_gpu(X[tr], y[tr], X[te], best_c, device)
        _free_mem()

    per_sub = {str(s): float(roc_auc_score(y[subs == s], oof[subs == s])) for s in u_subs}
    aucs_40 = np.array([per_sub[str(s)] for s in u_subs], dtype=np.float64)
    aucs_n8 = np.array([per_sub[str(s)] for s in u_subs if str(s) in UB_HOLDOUT], dtype=np.float64)
    return {
        "cross_40sub_mean": float(aucs_40.mean()),
        "cross_40sub_sem": float(np.std(aucs_40, ddof=1) / math.sqrt(len(aucs_40))),
        "heldout_n8_from_5fold_mean": float(aucs_n8.mean()),
        "heldout_n8_from_5fold_sem": float(np.std(aucs_n8, ddof=1) / math.sqrt(len(aucs_n8))),
        "selected_c_per_fold": selected_cs,
        "c_grid": list(C_GRID),
        "per_subject_auroc": per_sub,
    }


def _eval_ub_holdout_split(X: np.ndarray, y: np.ndarray, subs: np.ndarray, device: torch.device) -> dict[str, Any]:
    te = np.array([str(s) in UB_HOLDOUT for s in subs], dtype=bool)
    tr = ~te
    gkf = GroupKFold(n_splits=3)
    best_c, best_auc = C_GRID[0], -1.0
    for c_val in C_GRID:
        va_scores = []
        for itr, iva in gkf.split(X[tr], y[tr], subs[tr]):
            p_va = _fit_logreg_gpu(X[tr][itr], y[tr][itr], X[tr][iva], c_val, device)
            va_scores.append(roc_auc_score(y[tr][iva], p_va))
        m_va = float(np.mean(va_scores))
        if m_va > best_auc:
            best_auc = m_va
            best_c = float(c_val)
    preds = _fit_logreg_gpu(X[tr], y[tr], X[te], best_c, device)
    u_te = sorted(np.unique(subs[te]))
    per_sub = {str(s): float(roc_auc_score(y[te][subs[te] == s], preds[subs[te] == s])) for s in u_te}
    vals = np.array(list(per_sub.values()), dtype=np.float64)
    return {
        "heldout_n8_mean": float(vals.mean()),
        "heldout_n8_sem": float(np.std(vals, ddof=1) / math.sqrt(len(vals))),
        "selected_c": best_c,
        "c_grid": list(C_GRID),
        "per_subject_auroc": per_sub,
    }


def main() -> None:
    t0 = time.perf_counter()
    device = get_device()
    print(f"=== Phase 5 MMN Truncated [0, 0.50 s] & Extended C Grid ({device}) ===", flush=True)
    recs = load_erpcore_task("MMN", subjects=list(range(1, 41)))
    recs, railed = wb07.guard_recordings(recs, threshold_uv=500.0)
    print(f"Loaded MMN N={len(recs)}; railed repaired={railed}", flush=True)

    results: dict[str, Any] = {
        "railed_interpolated": railed,
        "c_grid": list(C_GRID),
        "device": str(device),
        "runs": {},
    }

    # Test strictly truncated [0.0, 0.50] s for models that support 0.5 s natively (UB, LUNA)
    # and [0.0, 1.0] s for 1.0 s patch models (REVE, CBraMod, LaBraM w/ 60 Hz notch fix!) with extended C grid.
    specs = [
        ("ub_base_0p5s", "ub_base", 0.0, 0.50, "holdout_n8"),
        ("luna_huge_0p47s", "luna_huge", 0.0, 0.46875, "5fold"),
        ("reve_large_1p0s", "reve_large", 0.0, 1.00, "5fold"),
        ("cbramod_1p0s", "cbramod", 0.0, 1.00, "5fold"),
        ("labram_1p0s_notch60", "labram", 0.0, 1.00, "5fold"),
    ]
    for run_name, model_key, tmin, dur, eval_mode in specs:
        rt0 = time.perf_counter()
        print(f"\n--- Running {run_name} ({model_key}, [{tmin}, {tmin+dur}] s, {eval_mode}) ---", flush=True)
        out_fm = extract_fm_features(recs, model_key=model_key, tmin=tmin, duration=dur, batch_size=64)
        X = np.nan_to_num(out_fm["X_struct"].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        y = out_fm["y"].astype(np.int64)
        subs = np.asarray(out_fm["subject_ids"])
        if eval_mode == "holdout_n8":
            res = _eval_ub_holdout_split(X, y, subs, device)
            print(f"  {run_name}: N=8 AUROC={res['heldout_n8_mean']:.4f} ± {res['heldout_n8_sem']:.4f}, selected_C={res['selected_c']}", flush=True)
        else:
            res = _eval_nested_cgrid_5fold(X, y, subs, device)
            print(f"  {run_name}: N=40 AUROC={res['cross_40sub_mean']:.4f} ± {res['cross_40sub_sem']:.4f}, N=8={res['heldout_n8_from_5fold_mean']:.4f}, selected_C={res['selected_c_per_fold']}", flush=True)
        res["feature_dim"] = int(X.shape[1])
        res["tmin_s"] = tmin
        res["duration_s"] = dur
        res["elapsed_s"] = float(time.perf_counter() - rt0)
        results["runs"][run_name] = res
        del out_fm, X
        _free_mem()
        OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
        OUT_JSON.write_text(json.dumps(results, indent=2, allow_nan=False))

    results["total_elapsed_s"] = float(time.perf_counter() - t0)
    OUT_JSON.write_text(json.dumps(results, indent=2, allow_nan=False))
    print(f"\nDONE in {results['total_elapsed_s']:.1f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
