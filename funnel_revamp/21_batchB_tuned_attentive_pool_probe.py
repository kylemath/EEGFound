"""Batch B: Tuned Multi-Seed Inner-GroupKFold AttentivePoolProbe Ablation (B-M2.2).

Replaces the single untuned hyperparameter (lr=5e-4, wd=1e-2, drop=0.25) and ~5-subject contiguous
validation block with a strict inner 3-fold GroupKFold sweep over (lr, weight_decay, dropout)
and 3-seed probability ensembling on railed-guarded P3 & N2pc (N = 40) across UB, REVE, and LUNA.

Writes strictly RFC-8259 JSON incrementally to:
  funnel_revamp/results/batchB_tuned_attentive_pool_v1.json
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
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from benchmark.baselines import evaluate_feature_matrix
from benchmark.eeg_data import ERP_CORE_CANONICAL, load_erpcore_task
from benchmark.foundation_models import (
    AttentivePoolProbe,
    evaluate_attentive_probe,
    extract_fm_features,
    get_device,
)

mne.set_log_level("ERROR")
OUT_JSON = ROOT / "funnel_revamp" / "results" / "batchB_tuned_attentive_pool_v1.json"


def _free_mem() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        torch.mps.empty_cache()


def _save(out: dict[str, Any]) -> None:
    OUT_JSON.write_text(json.dumps(out, indent=2, allow_nan=False))


def _train_eval_one(
    X_tr: np.ndarray, y_tr: np.ndarray, X_va: np.ndarray, y_va: np.ndarray, X_te: np.ndarray | None,
    lr: float, wd: float, dropout: float, seed: int, device: torch.device,
    max_epochs: int = 25, batch_size: int = 64,
) -> tuple[float, np.ndarray | None]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    D = X_tr.shape[-1]
    n_heads = 4 if D % 4 == 0 else 1
    model = AttentivePoolProbe(D, n_heads=n_heads, dropout=dropout).to(device)
    cnt = np.bincount(y_tr, minlength=2).astype(np.float32)
    w = torch.tensor(cnt.sum() / (2.0 * np.maximum(cnt, 1.0)), device=device)
    crit = nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs)
    Xtr_t = torch.from_numpy(X_tr).to(device)
    ytr_t = torch.from_numpy(y_tr).long().to(device)
    Xva_t = torch.from_numpy(X_va).to(device)
    best_auc, best_state = -1.0, None
    for _ in range(max_epochs):
        model.train()
        perm = torch.randperm(len(X_tr), device=device)
        for i in range(0, len(X_tr), batch_size):
            idx = perm[i : i + batch_size]
            opt.zero_grad()
            loss = crit(model(Xtr_t[idx]), ytr_t[idx])
            loss.backward()
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            va_p = torch.softmax(model(Xva_t), dim=-1)[:, 1].cpu().numpy()
        auc = float(roc_auc_score(y_va, va_p)) if len(np.unique(y_va)) == 2 else 0.5
        if auc > best_auc:
            best_auc = auc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)
    te_probs = None
    if X_te is not None:
        model.eval()
        chunks = []
        with torch.no_grad():
            for i in range(0, len(X_te), batch_size):
                chunks.append(torch.softmax(model(torch.from_numpy(X_te[i : i + batch_size]).to(device)), dim=-1)[:, 1].cpu().numpy())
        te_probs = np.concatenate(chunks)
    del model, Xtr_t, ytr_t, Xva_t
    return best_auc, te_probs


def _eval_tuned_ap(
    tokens: np.ndarray, y: np.ndarray, subs: np.ndarray, device: torch.device
) -> dict[str, Any]:
    gkf = GroupKFold(n_splits=5)
    grid = [
        (1e-4, 1e-2, 0.25),
        (3e-4, 1e-3, 0.15),
        (3e-4, 1e-2, 0.25),
        (3e-4, 5e-2, 0.35),
        (1e-3, 1e-2, 0.25),
        (1e-3, 5e-2, 0.35),
    ]
    preds = np.zeros(len(y), dtype=np.float64)
    chosen_cfgs = []
    for fold, (tr, te) in enumerate(gkf.split(tokens, y, subs)):
        X_tr = tokens[tr].astype(np.float32)
        X_te = tokens[te].astype(np.float32)
        mu = X_tr.mean(axis=(0, 1), keepdims=True)
        sd = X_tr.std(axis=(0, 1), keepdims=True) + 1e-5
        X_tr = (X_tr - mu) / sd
        X_te = (X_te - mu) / sd
        # Inner 3-fold GroupKFold hyperparameter selection
        inner = GroupKFold(n_splits=3)
        splits_in = list(inner.split(X_tr, y[tr], subs[tr]))
        best_cfg, best_val = grid[2], -1.0
        for lr, wd, dr in grid:
            aucs_in = []
            for itr, iva in splits_in:
                a, _ = _train_eval_one(X_tr[itr], y[tr][itr], X_tr[iva], y[tr][iva], None, lr, wd, dr, 42 + fold, device, max_epochs=20)
                aucs_in.append(a)
            m_auc = float(np.mean(aucs_in))
            if m_auc > best_val:
                best_val, best_cfg = m_auc, (lr, wd, dr)
        chosen_cfgs.append({"fold": fold + 1, "lr": best_cfg[0], "wd": best_cfg[1], "dropout": best_cfg[2], "inner_val_auc": best_val})
        # 3-seed ensemble using outer inner-split val-based early stop across 3 disjoint splits
        seed_probs = []
        for si in range(3):
            itr, iva = splits_in[si % len(splits_in)]
            _, p_te = _train_eval_one(X_tr[itr], y[tr][itr], X_tr[iva], y[tr][iva], X_te, best_cfg[0], best_cfg[1], best_cfg[2], 100 + 10 * fold + si, device, max_epochs=25)
            seed_probs.append(p_te)
        preds[te] = np.mean(seed_probs, axis=0)
        _free_mem()
        print(f"    fold {fold+1}/5 cfg={best_cfg} val={best_val:.4f}", flush=True)
    per_sub = {str(sb): float(roc_auc_score(y[subs == sb], preds[subs == sb])) for sb in sorted(np.unique(subs))}
    vals = list(per_sub.values())
    return {
        "mean": float(np.mean(vals)),
        "sem": float(np.std(vals, ddof=1) / np.sqrt(len(vals))),
        "chosen_cfgs": chosen_cfgs,
    }


def main() -> None:
    t0 = time.perf_counter()
    device = get_device()
    print(f"=== Batch B: Tuned Inner-GroupKFold AttentivePoolProbe (device={device}) ===", flush=True)
    out: dict[str, Any] = {"device": str(device)}
    results: dict[str, Any] = {}

    for task in ("P3", "N2pc"):
        recs = load_erpcore_task(task, subjects=list(range(1, 41)), guard_railed_channels=True)
        cfg = ERP_CORE_CANONICAL[task]
        tres: dict[str, Any] = {}
        for mk in ("ub_base", "reve_large", "luna_huge"):
            print(f"\n[{task} {mk}] Extracting tokens...", flush=True)
            fm = extract_fm_features(recs, mk, tmin=cfg["fm_tmin"], duration=cfg["fm_duration"], batch_size=32, return_tokens_for_attn=True)
            ev_lin = evaluate_feature_matrix(fm["X_struct"], fm["y"], fm["subject_ids"], mode="cross_subject", classifier="logreg")
            ev_def = evaluate_attentive_probe(fm["tokens"], fm["y"], fm["subject_ids"], mode="cross_subject", n_splits=5, max_epochs=25, lr=5e-4, seed=42)
            print(f"  [{task} {mk}] Linear={ev_lin['auroc_mean']:.4f} | DefaultAP={ev_def['auroc_mean']:.4f} | Tuning 3-seed inner-CV AP...", flush=True)
            ev_tun = _eval_tuned_ap(fm["tokens"], fm["y"], fm["subject_ids"], device)
            def_vals = list(ev_def["per_subject_auroc"].values())
            lin_vals = list(ev_lin["per_subject_auroc"].values())
            tres[mk] = {
                "linear_l2_mean": float(np.mean(lin_vals)),
                "linear_l2_sem": float(np.std(lin_vals, ddof=1) / np.sqrt(len(lin_vals))),
                "default_ap_mean": float(np.mean(def_vals)),
                "default_ap_sem": float(np.std(def_vals, ddof=1) / np.sqrt(len(def_vals))),
                "tuned_ap_3seed_mean": ev_tun["mean"],
                "tuned_ap_3seed_sem": ev_tun["sem"],
                "delta_tuned_vs_default": float(ev_tun["mean"] - np.mean(def_vals)),
                "delta_tuned_vs_linear": float(ev_tun["mean"] - np.mean(lin_vals)),
                "chosen_cfgs": ev_tun["chosen_cfgs"],
            }
            print(f"  ==> [{task} {mk}] TunedAP={ev_tun['mean']:.4f} ± {ev_tun['sem']:.4f} (vs def {tres[mk]['delta_tuned_vs_default']:+.4f}, vs lin {tres[mk]['delta_tuned_vs_linear']:+.4f})", flush=True)
            del fm; _free_mem()
            results[task] = tres
            out["results"] = results
            _save(out)
        del recs; _free_mem()

    out["total_elapsed_s"] = float(time.perf_counter() - t0)
    _save(out)
    print(f"\nSaved {OUT_JSON} in {out['total_elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
