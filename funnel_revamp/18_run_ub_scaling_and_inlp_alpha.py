"""UB Scaling Ladder (ub_xtiny -> ub_small -> ub_tiny -> ub_base) + F5D INLP ridge_alpha Sweep
+ Pooled / Fold-Mean / Within-Subject r & rho (B-M2.6, H-M4, B-M4.4).

Writes strictly RFC-8259 JSON to:
  funnel_revamp/results/ub_scaling_and_inlp_alpha_v1.json
"""

from __future__ import annotations

import gc
import importlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import mne
import numpy as np
import torch
from scipy import stats
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "funnel_revamp"))

from benchmark.baselines import evaluate_feature_matrix
from benchmark.eeg_data import ERP_CORE_CANONICAL, load_erpcore_task
from benchmark.foundation_models import extract_fm_features, get_device
from mech_interp._mi_utils import extract_eog_ptp_from_bids

wb07 = importlib.import_module("07_run_n40_5fold_whitebox_and_zero_overlap")
mne.set_log_level("ERROR")

OUT_JSON = ROOT / "funnel_revamp" / "results" / "ub_scaling_and_inlp_alpha_v1.json"


def _free_mem() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        torch.mps.empty_cache()


def _inlp_project_out(X_tr: np.ndarray, z_tr: np.ndarray, max_rank: int = 32, alpha: float = 5000.0) -> list[tuple[int, np.ndarray]]:
    """Standardized Euclidean INLP using Ridge regression against continuous VEOG target."""
    d = X_tr.shape[1]
    P = np.eye(d, dtype=np.float64)
    Xcur = X_tr.astype(np.float64)
    basis: list[np.ndarray] = []
    snaps: list[tuple[int, np.ndarray]] = []
    snap_ranks = {2, 4, 8, 16, 32}
    for r in range(1, max_rank + 1):
        reg = Ridge(alpha=alpha, fit_intercept=True).fit(Xcur, z_tr)
        w = reg.coef_.ravel().astype(np.float64)
        wn = np.linalg.norm(w)
        if wn < 1e-12:
            break
        u = w / wn
        # Gram-Schmidt orthogonalize against existing basis
        for b in basis:
            u = u - np.dot(u, b) * b
        un = np.linalg.norm(u)
        if un < 1e-10:
            break
        u = u / un
        basis.append(u)
        P = P - np.outer(u, u)
        Xcur = X_tr @ P
        if r in snap_ranks:
            snaps.append((r, P.copy()))
    return snaps


def _eval_veog_r2_and_corr(
    X_tr: np.ndarray, z_tr: np.ndarray, X_te: np.ndarray, z_te: np.ndarray, s_te: np.ndarray,
    alphas: tuple[float, ...] = (100.0, 1000.0, 5000.0, 50000.0),
) -> dict[str, Any]:
    """Fit inner Ridge alpha on X_tr -> z_tr and compute R^2, pooled r/rho, and within-sub mean r/rho."""
    best_a, best_r2 = 5000.0, -1e9
    n = len(z_tr)
    cut = int(0.8 * n)
    for a in alphas:
        m = Ridge(alpha=a).fit(X_tr[:cut], z_tr[:cut])
        pr = m.predict(X_tr[cut:])
        ss_res = np.sum((z_tr[cut:] - pr) ** 2)
        ss_tot = np.sum((z_tr[cut:] - z_tr[cut:].mean()) ** 2) + 1e-12
        r2 = 1.0 - ss_res / ss_tot
        if r2 > best_r2:
            best_r2, best_a = float(r2), float(a)
    m = Ridge(alpha=best_a).fit(X_tr, z_tr)
    pred = m.predict(X_te)
    ss_res = np.sum((z_te - pred) ** 2)
    ss_tot = np.sum((z_te - z_te.mean()) ** 2) + 1e-12
    r2_te = float(1.0 - ss_res / ss_tot)
    pr_pool = float(stats.pearsonr(z_te, pred)[0])
    sr_pool = float(stats.spearmanr(z_te, pred)[0])
    ws_r, ws_rho = [], []
    for sb in np.unique(s_te):
        mk = s_te == sb
        if mk.sum() >= 10 and np.std(z_te[mk]) > 1e-9 and np.std(pred[mk]) > 1e-9:
            ws_r.append(float(stats.pearsonr(z_te[mk], pred[mk])[0]))
            ws_rho.append(float(stats.spearmanr(z_te[mk], pred[mk])[0]))
    return {
        "r2": r2_te,
        "pooled_r": pr_pool,
        "pooled_rho": sr_pool,
        "within_sub_r_mean": float(np.mean(ws_r)) if ws_r else 0.0,
        "within_sub_rho_mean": float(np.mean(ws_rho)) if ws_rho else 0.0,
        "selected_alpha": best_a,
    }


def main() -> None:
    t0 = time.perf_counter()
    device = get_device()
    print(f"=== Script 18: UB Scaling Ladder + F5D INLP ridge_alpha Sweep (device={device}) ===", flush=True)
    out: dict[str, Any] = {"device": str(device)}

    # 1. UB scaling ladder across P3 and N2pc (N = 40)
    ub_models = ["ub_xtiny", "ub_tiny", "ub_small", "ub_base"]
    scaling_res: dict[str, Any] = {}
    for task in ("P3", "N2pc"):
        print(f"\n[1/2] Scaling ladder on {task} (N=40)...", flush=True)
        raw_recs = load_erpcore_task(task, subjects=list(range(1, 41)))
        recs, repaired = wb07.guard_recordings(raw_recs)
        cfg = ERP_CORE_CANONICAL[task]
        task_res: dict[str, Any] = {"railed_repaired": repaired}
        ub_base_X = None
        ub_base_y = None
        ub_base_s = None
        for mk in ub_models:
            t_m0 = time.perf_counter()
            fm = extract_fm_features(recs, mk, tmin=cfg["fm_tmin"], duration=cfg["fm_duration"], batch_size=32)
            ev = evaluate_feature_matrix(fm["X_struct"], fm["y"], fm["subject_ids"], mode="cross_subject", classifier="logreg")
            vals = list(ev["per_subject_auroc"].values())
            mean_v = float(np.mean(vals))
            sem_v = float(np.std(vals, ddof=1) / np.sqrt(len(vals)))
            task_res[mk] = {
                "cross_auroc_mean": mean_v,
                "cross_auroc_sem": sem_v,
                "feature_dim": int(fm["X_struct"].shape[1]),
                "elapsed_s": float(time.perf_counter() - t_m0),
                "per_subject_auroc": {str(k): float(v) for k, v in ev["per_subject_auroc"].items()},
            }
            print(f"  [{task} {mk:8s}] dim={fm['X_struct'].shape[1]:6d} | Cross={mean_v:.4f} ± {sem_v:.4f} ({time.perf_counter()-t_m0:.1f}s)", flush=True)
            if task == "P3" and mk == "ub_base":
                ub_base_X = fm["X_struct"].astype(np.float32)
                ub_base_y = fm["y"]
                ub_base_s = fm["subject_ids"]
            del fm
            _free_mem()
        scaling_res[task] = task_res

        # 2. INLP ridge_alpha sweep on P3 ub_base pooled representation (768-D mean across patches/channels)
        if task == "P3" and ub_base_X is not None:
            print("\n[2/2] F5D INLP ridge_alpha sweep on UB-Base P3 (N=40, 5-fold)...", flush=True)
            v_ptp, _ = extract_eog_ptp_from_bids(recs, "P3", tmin=cfg["fm_tmin"], duration=cfg["fm_duration"])
            z_all = v_ptp.astype(np.float64)
            # Reshape flattened (N, 30*2*768) -> mean over (30, 2) -> (N, 768)
            X_768 = ub_base_X.reshape(len(ub_base_y), -1, 768).mean(axis=1)
            gkf = GroupKFold(n_splits=5)
            alpha_grid = [100.0, 1000.0, 5000.0, 50000.0]
            sweep_res: dict[str, Any] = {}
            for inlp_a in alpha_grid:
                by_rank: dict[int, list[dict[str, Any]]] = {r: [] for r in (0, 2, 4, 8, 16, 32)}
                for fold, (tr, te) in enumerate(gkf.split(X_768, ub_base_y, ub_base_s)):
                    sc = StandardScaler().fit(X_768[tr])
                    Xtr_s, Xte_s = sc.transform(X_768[tr]), sc.transform(X_768[te])
                    ztr = (z_all[tr] - z_all[tr].mean()) / (z_all[tr].std() + 1e-12)
                    zte = (z_all[te] - z_all[tr].mean()) / (z_all[tr].std() + 1e-12)
                    by_rank[0].append(_eval_veog_r2_and_corr(Xtr_s, ztr, Xte_s, zte, ub_base_s[te]))
                    snaps = _inlp_project_out(Xtr_s, ztr, max_rank=32, alpha=inlp_a)
                    for r_k, P_k in snaps:
                        by_rank[r_k].append(_eval_veog_r2_and_corr(Xtr_s @ P_k, ztr, Xte_s @ P_k, zte, ub_base_s[te]))
                summary_a: dict[str, Any] = {}
                for r_k, flist in by_rank.items():
                    if not flist:
                        continue
                    summary_a[f"rank_{r_k}"] = {
                        k: float(np.mean([f[k] for f in flist]))
                        for k in ("r2", "pooled_r", "pooled_rho", "within_sub_r_mean", "within_sub_rho_mean")
                    }
                sweep_res[f"inlp_alpha_{int(inlp_a)}"] = summary_a
                print(
                    f"  [INLP alpha={int(inlp_a):5d}] r0 R2={summary_a['rank_0']['r2']:.3f} | "
                    f"r2={summary_a['rank_2']['r2']:.3f} | r8={summary_a['rank_8']['r2']:.3f} | "
                    f"r32={summary_a['rank_32']['r2']:.3f} (pooled_r={summary_a['rank_32']['pooled_r']:.3f}, "
                    f"within_r={summary_a['rank_32']['within_sub_r_mean']:.3f})",
                    flush=True,
                )
            out["f5d_inlp_alpha_sweep_ub_p3"] = sweep_res
            del ub_base_X, X_768
            _free_mem()

        del raw_recs, recs
        _free_mem()

    out["ub_scaling_ladder"] = scaling_res
    out["total_elapsed_s"] = float(time.perf_counter() - t0)
    OUT_JSON.write_text(json.dumps(out, indent=2, allow_nan=False))
    print(f"\nSaved {OUT_JSON} in {out['total_elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
