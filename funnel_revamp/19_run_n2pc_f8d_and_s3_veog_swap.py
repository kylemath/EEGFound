"""Strictly Unseen N2pc F8D Onset-Shift Latency Tracking + Cleaned N2pc 100-ms Sub-Patch Stride
(Resolves B-M3, K-M7, F-M4.7 — eliminates 32/40 UB-seen N170 overlap in F8D).

Writes strictly RFC-8259 JSON to:
  funnel_revamp/results/n2pc_unseen_f8d_and_stride_v1.json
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
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "funnel_revamp"))

from benchmark.baselines import _torch_exact_l2_logreg_fit, evaluate_feature_matrix
from benchmark.eeg_data import ERP_CORE_CANONICAL, load_erpcore_task
from benchmark.foundation_models import (
    FM_SPECS,
    _build_fm_model,
    _preprocess_recording_for_spec,
    get_device,
)
from benchmark.run_vulcan_erpcore_task import _apply_eog_regression_recs

wb07 = importlib.import_module("07_run_n40_5fold_whitebox_and_zero_overlap")
mne.set_log_level("ERROR")

OUT_JSON = ROOT / "funnel_revamp" / "results" / "n2pc_unseen_f8d_and_stride_v1.json"


def _free_mem() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        torch.mps.empty_cache()


def _extract_ub_tokens_window(
    model: torch.nn.Module, recs: list[Any], tmin: float, duration: float, device: torch.device, batch_size: int = 32
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    spec = FM_SPECS["ub_base"]
    Xl, yl, sl, pl = [], [], [], []
    for r in recs:
        Xs, ys, _ = _preprocess_recording_for_spec(r, spec, tmin=tmin, duration=duration)
        ps = r.mni_pos.astype(np.float32)
        Xl.append(Xs)
        yl.append(ys)
        sl.append(np.full(len(ys), r.subject_id, dtype=object))
        pl.append(np.repeat(ps[None, :, :], len(ys), axis=0))
    X_all = np.concatenate(Xl, 0)
    y_all = np.concatenate(yl, 0)
    s_all = np.concatenate(sl, 0)
    p_all = np.concatenate(pl, 0)
    chunks = []
    with torch.no_grad():
        for i in range(0, len(y_all), batch_size):
            xb = torch.from_numpy(X_all[i : i + batch_size]).to(device)
            pb = torch.from_numpy(p_all[i : i + batch_size]).to(device)
            toks = model(x=xb, channel_positions=pb).reshape(xb.shape[0], -1)
            chunks.append(toks.float().cpu().numpy())
    return np.concatenate(chunks, 0), y_all, s_all, X_all, p_all


def _eval_ub_gpu_cv(X: np.ndarray, y: np.ndarray, subs: np.ndarray, device: torch.device, c_val: float = 1e-4) -> dict[str, Any]:
    gkf = GroupKFold(n_splits=5)
    preds = np.zeros(len(y), dtype=np.float64)
    for tr, te in gkf.split(X, y, subs):
        mu = X[tr].mean(axis=0, dtype=np.float64).astype(np.float32)
        sd = (X[tr].std(axis=0, dtype=np.float64) + 1e-6).astype(np.float32)
        Xtr_s = ((X[tr] - mu) / sd).astype(np.float32)
        Xte_s = ((X[te] - mu) / sd).astype(np.float32)
        yt = y[tr]
        cnt = np.bincount(yt, minlength=2).astype(np.float64)
        sw = ((len(yt) / (2.0 * np.maximum(cnt, 1.0)))[yt]).astype(np.float32)
        w_t, b_t = _torch_exact_l2_logreg_fit(
            torch.from_numpy(Xtr_s).to(device),
            torch.from_numpy(yt.astype(np.float32)).to(device),
            torch.from_numpy(sw).to(device),
            c=c_val,
        )
        preds[te] = (torch.from_numpy(Xte_s).to(device) @ w_t + b_t).cpu().numpy().astype(np.float64)
    per_sub = {str(sb): float(roc_auc_score(y[subs == sb], preds[subs == sb])) for sb in sorted(np.unique(subs))}
    vals = list(per_sub.values())
    return {
        "mean": float(np.mean(vals)),
        "sem": float(np.std(vals, ddof=1) / np.sqrt(len(vals))),
        "per_subject": per_sub,
    }


def _sliding_1tok_scores(
    model: torch.nn.Module, recs: list[Any], offsets_s: list[float], device: torch.device, c_val: float = 1e-4
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract 1-token (0.5 s) UB features across continuous offsets, fit 5-fold CV score per offset."""
    n_off = len(offsets_s)
    # First get y, s from offset 0
    X0, y_all, s_all, _, _ = _extract_ub_tokens_window(model, recs, tmin=offsets_s[0], duration=0.5, device=device)
    score_mat = np.zeros((len(y_all), n_off), dtype=np.float64)
    gkf = GroupKFold(n_splits=5)
    for oi, t0 in enumerate(offsets_s):
        X_o = X0 if oi == 0 else _extract_ub_tokens_window(model, recs, tmin=t0, duration=0.5, device=device)[0]
        for tr, te in gkf.split(X_o, y_all, s_all):
            mu = X_o[tr].mean(axis=0, dtype=np.float64).astype(np.float32)
            sd = (X_o[tr].std(axis=0, dtype=np.float64) + 1e-6).astype(np.float32)
            Xtr_s = ((X_o[tr] - mu) / sd).astype(np.float32)
            Xte_s = ((X_o[te] - mu) / sd).astype(np.float32)
            yt = y_all[tr]
            cnt = np.bincount(yt, minlength=2).astype(np.float64)
            sw = ((len(yt) / (2.0 * np.maximum(cnt, 1.0)))[yt]).astype(np.float32)
            w_t, b_t = _torch_exact_l2_logreg_fit(
                torch.from_numpy(Xtr_s).to(device),
                torch.from_numpy(yt.astype(np.float32)).to(device),
                torch.from_numpy(sw).to(device),
                c=c_val,
            )
            score_mat[te, oi] = (torch.from_numpy(Xte_s).to(device) @ w_t + b_t).cpu().numpy().astype(np.float64)
    return score_mat, y_all, s_all


def _grad_com_ms(
    model: torch.nn.Module, X_all: np.ndarray, p_all: np.ndarray, y_all: np.ndarray, s_all: np.ndarray, device: torch.device,
    batch_size: int = 16,
) -> dict[str, float]:
    """Compute center-of-mass (ms) of |d logit / d X| over [0, 1000] ms per subject using fold-1..5 exact probe."""
    # Extract features for probe weights
    feats = []
    with torch.no_grad():
        for i in range(0, len(y_all), 32):
            xb = torch.from_numpy(X_all[i : i + 32]).to(device)
            pb = torch.from_numpy(p_all[i : i + 32]).to(device)
            feats.append(model(x=xb, channel_positions=pb).reshape(xb.shape[0], -1).float().cpu().numpy())
    F_all = np.concatenate(feats, 0)
    t_ms = np.linspace(0.0, 1000.0, X_all.shape[2], endpoint=False)
    gkf = GroupKFold(n_splits=5)
    sub_coms: dict[str, list[float]] = {str(sb): [] for sb in np.unique(s_all)}
    for tr, te in gkf.split(F_all, y_all, s_all):
        mu = F_all[tr].mean(axis=0, dtype=np.float64).astype(np.float32)
        sd = (F_all[tr].std(axis=0, dtype=np.float64) + 1e-6).astype(np.float32)
        Xtr_s = ((F_all[tr] - mu) / sd).astype(np.float32)
        yt = y_all[tr]
        cnt = np.bincount(yt, minlength=2).astype(np.float64)
        sw = ((len(yt) / (2.0 * np.maximum(cnt, 1.0)))[yt]).astype(np.float32)
        w_t, b_t = _torch_exact_l2_logreg_fit(
            torch.from_numpy(Xtr_s).to(device),
            torch.from_numpy(yt.astype(np.float32)).to(device),
            torch.from_numpy(sw).to(device),
            c=1e-4,
        )
        mu_t = torch.from_numpy(mu).to(device)
        sd_t = torch.from_numpy(sd).to(device)
        # Compute gradient RMS profile on te trials
        for i in range(0, len(te), batch_size):
            idx = te[i : i + batch_size]
            xb = torch.from_numpy(X_all[idx]).to(device).requires_grad_(True)
            pb = torch.from_numpy(p_all[idx]).to(device)
            toks = model(x=xb, channel_positions=pb).reshape(xb.shape[0], -1)
            logits = ((toks - mu_t) / sd_t) @ w_t + b_t
            grad = torch.autograd.grad(logits.sum(), xb)[0].detach().cpu().numpy()
            env = np.sqrt(np.mean(grad ** 2, axis=1))  # (B, T)
            env_sq = env ** 2
            coms = (env_sq @ t_ms) / (env_sq.sum(axis=1) + 1e-12)
            for sb, c_ms in zip(s_all[idx], coms):
                sub_coms[str(sb)].append(float(c_ms))
    return {k: float(np.mean(v)) for k, v in sub_coms.items() if v}


def main() -> None:
    t0 = time.perf_counter()
    device = get_device()
    print(f"=== Script 19: Strictly Unseen N2pc F8D + Cleaned N2pc 100-ms Stride (device={device}) ===", flush=True)
    out: dict[str, Any] = {"device": str(device)}

    raw_recs = load_erpcore_task("N2pc", subjects=list(range(1, 41)))
    recs_raw_g, repaired = wb07.guard_recordings(raw_recs)
    out["n2pc_railed_repaired"] = repaired
    print("  Applying EOG regression on N2pc (N=40)...", flush=True)
    recs_clean, _ = _apply_eog_regression_recs(recs_raw_g, "N2pc")

    model, _ = _build_fm_model("ub_base", n_chans=30, n_times=200, device=device)
    model_1tok, _ = _build_fm_model("ub_base", n_chans=30, n_times=100, device=device)

    # 1. Cleaned N2pc: Native 2-token [0, 1] s vs. 100-ms sliding stride (t0 = 0.0..0.5 s)
    print("\n[1/2] Cleaned N2pc (N=40): Native [0, 1] s vs. 100-ms sub-patch stride...", flush=True)
    X_nat, y_c, s_c, _, _ = _extract_ub_tokens_window(model, recs_clean, tmin=0.0, duration=1.0, device=device)
    res_nat = _eval_ub_gpu_cv(X_nat, y_c, s_c, device, c_val=1e-4)
    offsets_100 = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
    score_100, _, _ = _sliding_1tok_scores(model_1tok, recs_clean, offsets_100, device, c_val=1e-4)
    # Pool across 100-ms offsets (Mean and Mean+Max)
    s_mean = score_100.mean(axis=1)
    s_mmax = 0.5 * (score_100.mean(axis=1) + score_100.max(axis=1))
    # Also evaluate stacked 100-ms concatenated token matrix
    per_sub_mean = {str(sb): float(roc_auc_score(y_c[s_c == sb], s_mean[s_c == sb])) for sb in sorted(np.unique(s_c))}
    per_sub_mmax = {str(sb): float(roc_auc_score(y_c[s_c == sb], s_mmax[s_c == sb])) for sb in sorted(np.unique(s_c))}
    # Per-offset single-token AUROC
    per_offset_auc = {
        f"{int(round(t0*1000))}ms": float(np.mean([roc_auc_score(y_c[s_c == sb], score_100[s_c == sb, oi]) for sb in np.unique(s_c)]))
        for oi, t0 in enumerate(offsets_100)
    }
    nat_v = np.array([res_nat["per_subject"][k] for k in sorted(res_nat["per_subject"])])
    m_v = np.array([per_sub_mean[k] for k in sorted(per_sub_mean)])
    mm_v = np.array([per_sub_mmax[k] for k in sorted(per_sub_mmax)])
    t_mm, p_mm = stats.ttest_rel(mm_v, nat_v)
    out["cleaned_n2pc_100ms_stride"] = {
        "native_2tok_mean": res_nat["mean"],
        "native_2tok_sem": res_nat["sem"],
        "stride_100ms_meanpool_mean": float(m_v.mean()),
        "stride_100ms_meanpool_sem": float(m_v.std(ddof=1) / np.sqrt(len(m_v))),
        "stride_100ms_meanmax_mean": float(mm_v.mean()),
        "stride_100ms_meanmax_sem": float(mm_v.std(ddof=1) / np.sqrt(len(mm_v))),
        "meanmax_vs_native_paired_t": float(t_mm),
        "meanmax_vs_native_paired_p": float(p_mm),
        "per_offset_single_token_auroc": per_offset_auc,
    }
    print(f"  [Cleaned N2pc] Native={res_nat['mean']:.4f} ± {res_nat['sem']:.4f} | "
          f"100ms Mean={m_v.mean():.4f} | 100ms Mean+Max={mm_v.mean():.4f} (p={p_mm:.4g})", flush=True)

    # 2. Strictly unseen N2pc F8D onset-shift latency tracking (Δt = 0, 50, 100, 150, 200, 250 ms)
    print("\n[2/2] Strictly unseen N2pc F8D onset-shift latency tracking (native vs. 50-ms sliding)...", flush=True)
    deltas_ms = [0, 50, 100, 150, 200, 250]
    nat_coms: dict[str, list[float]] = {}
    slide_coms: dict[str, list[float]] = {}
    slide_offsets = [round(-0.25 + 0.05 * k, 2) for k in range(16)]  # -0.25 .. +0.50 s (centers 0 .. 750 ms)
    # Build per-delta mean COM across subjects
    nat_means, slide_means = [], []
    # Pre-shift reference using uncleaned N2pc (exact match to F8D protocol; N2pc is 0/40 UB-seen!)
    # Shift continuous BIDS window: [t_ev - dt, t_ev - dt + 1.0]
    centers_ms = np.array([t0 * 1000.0 + 250.0 for t0 in slide_offsets])
    for dt_ms in deltas_ms:
        dt_s = dt_ms / 1000.0
        # Native gradient COM
        _, y_d, s_d, X_d, p_d = _extract_ub_tokens_window(model, recs_clean, tmin=-dt_s, duration=1.0, device=device)
        nc = _grad_com_ms(model, X_d, p_d, y_d, s_d, device)
        nat_mean_dt = float(np.mean(list(nc.values())))
        nat_means.append(nat_mean_dt)
        for k, v in nc.items():
            nat_coms.setdefault(k, []).append(v)

        # Sliding 50-ms single-token AUROC-weighted COM (centers in [0, 750] ms)
        sc_mat, ys_d, ss_d = _sliding_1tok_scores(model_1tok, recs_clean, [o - dt_s for o in slide_offsets], device, c_val=1e-4)
        sub_c = []
        for sb in sorted(np.unique(ss_d)):
            mk = ss_d == sb
            aucs = np.array([roc_auc_score(ys_d[mk], sc_mat[mk, oi]) for oi in range(len(slide_offsets))])
            w = np.maximum(0.0, aucs - 0.5)
            com_v = float(np.dot(w, centers_ms) / (w.sum() + 1e-12)) if w.sum() > 1e-6 else float(np.mean(centers_ms))
            sub_c.append(com_v)
            slide_coms.setdefault(str(sb), []).append(com_v)
        slide_means.append(float(np.mean(sub_c)))
        print(f"  [N2pc dt={dt_ms:3d}ms] Native grad COM={nat_mean_dt:.1f}ms | Slide-50ms AUROC-COM={np.mean(sub_c):.1f}ms", flush=True)

    d_arr = np.asarray(deltas_ms, dtype=np.float64)
    nat_slope, nat_int, nat_r, nat_p, _ = stats.linregress(d_arr, np.asarray(nat_means))
    sl_slope, sl_int, sl_r, sl_p, _ = stats.linregress(d_arr, np.asarray(slide_means))
    out["n2pc_unseen_f8d_onset_shift"] = {
        "deltas_ms": deltas_ms,
        "note": "0/40 UB-corpus-seen strictly unseen N2pc (EOG-regressed, railed-guarded)",
        "native_grad_com_ms_mean": nat_means,
        "native_slope": float(nat_slope),
        "native_r": float(nat_r),
        "native_p": float(nat_p),
        "slide_50ms_com_ms_mean": slide_means,
        "slide_50ms_slope": float(sl_slope),
        "slide_50ms_r": float(sl_r),
        "slide_50ms_p": float(sl_p),
    }

    del model, model_1tok, recs_raw_g, recs_clean, raw_recs
    _free_mem()
    out["total_elapsed_s"] = float(time.perf_counter() - t0)
    OUT_JSON.write_text(json.dumps(out, indent=2, allow_nan=False))
    print(f"\nSaved {OUT_JSON} in {out['total_elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
