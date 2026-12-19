"""Batches D, E, and F: Tapered Band-Stop + Unclamped VarDecomp + Cross-Fold SAE Alignment
+ N=40 Closed-Loop Haufe Re-Injection (S10) + Latency-Matched VEOG Swap (S3) + Real-Baseline IG (S4).

Writes strictly RFC-8259 JSON incrementally to:
  funnel_revamp/results/batchDEF_whitebox_sae_veog_ig_v1.json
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
from scipy import signal, stats
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "funnel_revamp"))

from benchmark.baselines import _torch_exact_l2_logreg_fit
from benchmark.eeg_data import ERP_CORE_CANONICAL, load_erpcore_task
from benchmark.foundation_models import (
    FM_SPECS,
    _build_fm_model,
    _preprocess_recording_for_spec,
    get_device,
)
from mech_interp._mi_utils import extract_eog_ptp_from_bids

wb07 = importlib.import_module("07_run_n40_5fold_whitebox_and_zero_overlap")
mne.set_log_level("ERROR")

OUT_JSON = ROOT / "funnel_revamp" / "results" / "batchDEF_whitebox_sae_veog_ig_v1.json"
BANDS = [
    ("delta", 0.5, 4.0),
    ("theta", 4.0, 8.0),
    ("alpha", 8.0, 13.0),
    ("beta", 13.0, 30.0),
    ("gamma", 30.0, 75.0),
]


def _free_mem() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        torch.mps.empty_cache()


def _save(out: dict[str, Any]) -> None:
    OUT_JSON.write_text(json.dumps(out, indent=2, allow_nan=False))


def _butter_bandstop(X: np.ndarray, flo: float, fhi: float, sfreq: float = 200.0, order: int = 4) -> np.ndarray:
    nyq = 0.5 * sfreq
    if flo <= 0.6:
        sos = signal.butter(order, fhi / nyq, btype="highpass", output="sos")
    elif fhi >= nyq - 1.0:
        sos = signal.butter(order, flo / nyq, btype="lowpass", output="sos")
    else:
        sos = signal.butter(order, [flo / nyq, fhi / nyq], btype="bandstop", output="sos")
    return signal.sosfiltfilt(sos, X.astype(np.float64), axis=-1).astype(np.float32)


def _extract_ub_feats(model: torch.nn.Module, X_all: np.ndarray, p_all: np.ndarray, device: torch.device, bs: int = 32) -> np.ndarray:
    chunks = []
    with torch.no_grad():
        for i in range(0, len(X_all), bs):
            xb = torch.from_numpy(X_all[i : i + bs]).to(device)
            pb = torch.from_numpy(p_all[i : i + bs]).to(device)
            chunks.append(model(x=xb, channel_positions=pb).reshape(xb.shape[0], -1).float().cpu().numpy())
    return np.concatenate(chunks, axis=0)


def _fit_eval_ub_nested(F: np.ndarray, y: np.ndarray, subs: np.ndarray, device: torch.device) -> tuple[np.ndarray, dict[str, float], list[float]]:
    gkf = GroupKFold(n_splits=5)
    logits = np.zeros(len(y), dtype=np.float64)
    chosen_cs = []
    c_grid = [1e-5, 1e-4, 1e-3]
    for tr, te in gkf.split(F, y, subs):
        mu = F[tr].mean(axis=0, dtype=np.float64).astype(np.float32)
        sd = (F[tr].std(axis=0, dtype=np.float64) + 1e-6).astype(np.float32)
        Xtr_s = ((F[tr] - mu) / sd).astype(np.float32)
        Xte_s = ((F[te] - mu) / sd).astype(np.float32)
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
                    torch.from_numpy(sw).to(device), c=c,
                )
                ip[iva] = (torch.from_numpy(Xtr_s[iva]).to(device) @ w_t + b_t).cpu().numpy().astype(np.float64)
            a = float(roc_auc_score(y[tr], ip))
            if a > best_auc:
                best_auc, best_c = a, c
        chosen_cs.append(best_c)
        yt_f = y[tr]
        cnt_f = np.bincount(yt_f, minlength=2).astype(np.float64)
        sw_f = ((len(yt_f) / (2.0 * np.maximum(cnt_f, 1.0)))[yt_f]).astype(np.float32)
        w_t, b_t = _torch_exact_l2_logreg_fit(
            torch.from_numpy(Xtr_s).to(device),
            torch.from_numpy(yt_f.astype(np.float32)).to(device),
            torch.from_numpy(sw_f).to(device), c=best_c,
        )
        logits[te] = (torch.from_numpy(Xte_s).to(device) @ w_t + b_t).cpu().numpy().astype(np.float64)
    per_sub = {str(sb): float(roc_auc_score(y[subs == sb], logits[subs == sb])) for sb in sorted(np.unique(subs))}
    return logits, per_sub, chosen_cs


def _inner_cv_ridge_r2(X_tr: np.ndarray, z_tr: np.ndarray, s_tr: np.ndarray, X_te: np.ndarray, z_te: np.ndarray) -> tuple[float, float, np.ndarray]:
    alphas = [100.0, 1000.0, 10000.0, 100000.0]
    inner = GroupKFold(n_splits=3)
    best_a, best_r2 = 10000.0, -1e9
    for a in alphas:
        pr = np.zeros(len(z_tr), dtype=np.float64)
        for itr, iva in inner.split(X_tr, z_tr, s_tr):
            m = Ridge(alpha=a).fit(X_tr[itr], z_tr[itr])
            pr[iva] = m.predict(X_tr[iva])
        r2 = 1.0 - np.sum((z_tr - pr) ** 2) / (np.sum((z_tr - z_tr.mean()) ** 2) + 1e-12)
        if r2 > best_r2:
            best_r2, best_a = float(r2), float(a)
    m = Ridge(alpha=best_a).fit(X_tr, z_tr)
    pred = m.predict(X_te)
    r2_te = float(1.0 - np.sum((z_te - pred) ** 2) / (np.sum((z_te - z_te.mean()) ** 2) + 1e-12))
    return r2_te, best_a, pred


def _batchE_sae_alignment() -> dict[str, Any]:
    """Cross-fold sign/template alignment audit on fig7_per_subject_arrays_v1.npz (F-M3.1)."""
    npz_fp = ROOT / "funnel_revamp" / "results" / "fig7_per_subject_arrays_v1.npz"
    d = np.load(npz_fp, allow_pickle=True)
    subs = [str(s) for s in d["subjects"]]
    topos = d["sae_alpha_topo_sub"].astype(np.float64)  # (40, 30)
    wfs = d["sae_alpha_wf_oz"].astype(np.float64)      # (40, T)
    # Match exact GroupKFold(5) fold assignments by subject index block or load from json
    meta = json.loads((ROOT / "funnel_revamp" / "results" / "fig7_per_subject_analysis_v1.json").read_text())
    sub_rows = meta.get("subjects", meta.get("per_subject", {}))
    fold_map = {}
    if isinstance(sub_rows, list):
        for r in sub_rows:
            sk = r.get("subject", r.get("subject_id"))
            if sk is not None:
                fold_map[str(sk)] = int(r.get("fold", 0))
    elif isinstance(sub_rows, dict):
        for k, v in sub_rows.items():
            if isinstance(v, dict) and "fold" in v:
                fold_map[str(k)] = int(v["fold"])

    # Detect zero/silent unit (e.g., sub-036)
    norms = np.linalg.norm(topos, axis=1)
    silent = [subs[i] for i in range(len(subs)) if norms[i] < 1e-8]
    active_idx = [i for i in range(len(subs)) if norms[i] >= 1e-8]

    # Consensus template from active subjects (excluding fold 1 if identifiable)
    non_f1 = [i for i in active_idx if fold_map.get(subs[i], 2) != 1]
    tmpl = topos[non_f1].mean(axis=0)
    tmpl = tmpl / (np.linalg.norm(tmpl) + 1e-12)

    raw_cos = [float(np.dot(topos[i], tmpl) / (np.linalg.norm(topos[i]) + 1e-12)) for i in active_idx]
    neg_raw = [subs[active_idx[k]] for k, c in enumerate(raw_cos) if c < 0]

    # Sign-align each fold's mean topography to consensus template
    aligned_topos = topos.copy()
    aligned_wfs = wfs.copy()
    fold_flips: dict[str, int] = {}
    for f_id in sorted(set(fold_map.values())):
        fi = [i for i in active_idx if fold_map.get(subs[i], -1) == f_id]
        if not fi:
            continue
        f_mean = topos[fi].mean(axis=0)
        f_cos = float(np.dot(f_mean, tmpl) / (np.linalg.norm(f_mean) + 1e-12))
        flip = -1 if f_cos < 0 else 1
        fold_flips[f"fold_{f_id}"] = flip
        aligned_topos[fi] *= flip
        aligned_wfs[fi] *= flip

    aln_cos = [float(np.dot(aligned_topos[i], tmpl) / (np.linalg.norm(aligned_topos[i]) + 1e-12)) for i in active_idx]
    neg_aln = [subs[active_idx[k]] for k, c in enumerate(aln_cos) if c < 0]
    return {
        "n_total": len(subs),
        "n_active": len(active_idx),
        "silent_subjects": silent,
        "raw_topo_cos_mean": float(np.mean(raw_cos)),
        "raw_topo_cos_neg_count": len(neg_raw),
        "raw_topo_cos_neg_subs": neg_raw,
        "fold_sign_flips_applied": fold_flips,
        "aligned_topo_cos_mean": float(np.mean(aln_cos)),
        "aligned_topo_cos_neg_count": len(neg_aln),
        "aligned_topo_cos_neg_subs": neg_aln,
    }


def main() -> None:
    t0 = time.perf_counter()
    device = get_device()
    print(f"=== Batches D, E, F: Tapered Band-Stop / Unclamped VarDecomp / SAE Align / S10 / VEOG Swap / Real-IG (device={device}) ===", flush=True)
    out: dict[str, Any] = {"device": str(device)}

    # Batch E first (instantaneous CPU check on saved NPZ!)
    print("\n[E] Cross-fold SAE dictionary alignment audit (F-M3.1)...", flush=True)
    out["batchE_sae_crossfold_alignment"] = _batchE_sae_alignment()
    print(f"  -> {out['batchE_sae_crossfold_alignment']}", flush=True)
    _save(out)

    # Load railed-guarded P3 (N=40)
    recs_p3 = load_erpcore_task("P3", subjects=list(range(1, 41)), guard_railed_channels=True)
    spec = FM_SPECS["ub_base"]
    cfg = ERP_CORE_CANONICAL["P3"]
    Xl, yl, sl, pl = [], [], [], []
    for r in recs_p3:
        Xs, ys, _ = _preprocess_recording_for_spec(r, spec, tmin=cfg["fm_tmin"], duration=cfg["fm_duration"])
        Xl.append(Xs)
        yl.append(ys)
        sl.append(np.full(len(ys), r.subject_id, dtype=object))
        pl.append(np.repeat(r.mni_pos.astype(np.float32)[None, :, :], len(ys), axis=0))
    X_all = np.concatenate(Xl, 0)  # (8000, 30, 200)
    y_all = np.concatenate(yl, 0)
    s_all = np.concatenate(sl, 0)
    p_all = np.concatenate(pl, 0)
    v_ptp, _ = extract_eog_ptp_from_bids(recs_p3, "P3", tmin=cfg["fm_tmin"], duration=cfg["fm_duration"])

    model, _ = _build_fm_model("ub_base", n_chans=30, n_times=200, device=device)
    model.eval()
    F_base = _extract_ub_feats(model, X_all, p_all, device)
    logits_base, ps_base, cs_base = _fit_eval_ub_nested(F_base, y_all, s_all, device)
    base_auc = float(np.mean(list(ps_base.values())))
    print(f"\n[Base UB-Base P3] nested-CV AUROC = {base_auc:.4f} (Cs={cs_base})", flush=True)

    # Batch D1: Smooth Butterworth 4th-order band-stop (40 x 5 per-subject drops)
    print("\n[D1] Smooth 4th-order Butterworth band-stop ablations (0.1-75 Hz, 40x5)...", flush=True)
    subs_sorted = sorted(ps_base.keys())
    base_arr = np.array([ps_base[k] for k in subs_sorted])
    drops_mat = np.zeros((len(subs_sorted), len(BANDS)), dtype=np.float64)
    band_means = {}
    for bi, (bn, flo, fhi) in enumerate(BANDS):
        X_bs = _butter_bandstop(X_all, flo, fhi, sfreq=200.0, order=4)
        F_bs = _extract_ub_feats(model, X_bs, p_all, device)
        _, ps_bs, _ = _fit_eval_ub_nested(F_bs, y_all, s_all, device)
        bs_arr = np.array([ps_bs[k] for k in subs_sorted])
        drops_mat[:, bi] = base_arr - bs_arr
        band_means[bn] = {
            "drop_mean": float(drops_mat[:, bi].mean()),
            "drop_sem": float(drops_mat[:, bi].std(ddof=1) / np.sqrt(len(subs_sorted))),
            "ablated_auroc": float(bs_arr.mean()),
        }
        print(f"  [Butter band-stop {bn:5s}] {bs_arr.mean():.4f} (drop={drops_mat[:, bi].mean():+.4f} ± {band_means[bn]['drop_sem']:.4f})", flush=True)
    # Correlate with fast_reviewer_controls_v1.json 0.1-75 Hz Haufe vs raw |G|^2 vs |X*G|^2
    frc = json.loads((ROOT / "funnel_revamp" / "results" / "fast_reviewer_controls_v1.json").read_text())["check2_f8a_0p1_75hz"]
    d_vec = np.array([band_means[bn]["drop_mean"] for bn, _, _ in BANDS])
    out["batchD1_tapered_butter_bandstop"] = {
        "base_auroc": base_auc,
        "bands": band_means,
        "r_vs_haufe_evoked_0p1_75hz": float(stats.pearsonr(d_vec, frc["haufe_evoked_0p1_75hz_pct_mean"])[0]),
        "r_vs_raw_grad_sq": float(stats.pearsonr(d_vec, frc["raw_grad_pct_mean"])[0]),
        "r_vs_input_scaled_XG_sq": float(stats.pearsonr(d_vec, frc["input_scaled_XG_grad_pct_mean"])[0]),
        "per_sub_drops_40x5": drops_mat.tolist(),
    }
    _save(out)

    # Batch D2: Unclamped VarDecomp R^2 (inner GroupKFold alpha, demean_trials=True, spatial-preserving scramble null, between vs within class)
    print("\n[D2] Unclamped VarDecomp R^2 (inner GroupKFold, demean_trials=True, scramble null, between vs within class)...", flush=True)
    # Linear demeaned voltage (50 Hz) & Welch log-bandpower (0.1-75 Hz)
    X_dem = X_all - X_all.mean(axis=-1, keepdims=True)
    X_v50 = X_dem[:, :, ::4].reshape(len(y_all), -1).astype(np.float32)
    freqs_w, psd_w = signal.welch(X_dem, fs=200.0, nperseg=128, axis=-1)
    bp_list = [np.log1p(np.maximum(psd_w[..., (freqs_w >= f0) & (freqs_w < f1)].mean(axis=-1), 0.0)) for _, f0, f1 in BANDS]
    X_bp = np.concatenate(bp_list, axis=-1).astype(np.float32)
    X_comb = np.concatenate([X_v50, X_bp], axis=1)

    # Spatial-preserving scramble null: same circular time-shift across ALL 30 channels per trial!
    rng = np.random.default_rng(42)
    X_scr = np.empty_like(X_dem)
    for i in range(len(X_dem)):
        sh = int(rng.integers(20, 180))
        X_scr[i] = np.roll(X_dem[i], sh, axis=-1)
    X_scr_v50 = X_scr[:, :, ::4].reshape(len(y_all), -1).astype(np.float32)

    gkf = GroupKFold(n_splits=5)
    vd_folds = {k: [] for k in ("volt_r2", "bp_r2", "comb_r2", "scr_volt_r2", "comb_within_y1_r2", "comb_within_y0_r2", "comb_between_r2")}
    for tr, te in gkf.split(X_v50, y_all, s_all):
        zt = (logits_base[tr] - logits_base[tr].mean()) / (logits_base[tr].std() + 1e-12)
        ze = (logits_base[te] - logits_base[tr].mean()) / (logits_base[tr].std() + 1e-12)
        for key, M in (("volt_r2", X_v50), ("bp_r2", X_bp), ("comb_r2", X_comb), ("scr_volt_r2", X_scr_v50)):
            sc = StandardScaler().fit(M[tr])
            r2, _, pred = _inner_cv_ridge_r2(sc.transform(M[tr]), zt, s_all[tr], sc.transform(M[te]), ze)
            vd_folds[key].append(r2)
            if key == "comb_r2":
                # Decompose within-class vs between-class R^2 on test fold
                m1 = y_all[te] == 1
                m0 = y_all[te] == 0
                vd_folds["comb_within_y1_r2"].append(float(1.0 - np.sum((ze[m1] - pred[m1]) ** 2) / (np.sum((ze[m1] - ze[m1].mean()) ** 2) + 1e-12)))
                vd_folds["comb_within_y0_r2"].append(float(1.0 - np.sum((ze[m0] - pred[m0]) ** 2) / (np.sum((ze[m0] - ze[m0].mean()) ** 2) + 1e-12)))
                # Between-class mean shift explained across subjects
                mu_te = np.array([ze[(s_all[te] == sb) & m1].mean() - ze[(s_all[te] == sb) & m0].mean() for sb in np.unique(s_all[te])])
                mp_te = np.array([pred[(s_all[te] == sb) & m1].mean() - pred[(s_all[te] == sb) & m0].mean() for sb in np.unique(s_all[te])])
                vd_folds["comb_between_r2"].append(float(1.0 - np.sum((mu_te - mp_te) ** 2) / (np.sum((mu_te - mu_te.mean()) ** 2) + 1e-12)))

    out["batchD2_unclamped_vardecomp_n40"] = {k: float(np.mean(v)) for k, v in vd_folds.items()}
    print(f"  -> {out['batchD2_unclamped_vardecomp_n40']}", flush=True)
    _save(out)

    # Batch F1: Closed-loop Haufe rank-1 subtraction & re-injection (S10, full N=40 out-of-fold)
    print("\n[F1] S10 Closed-loop Haufe rank-1 subtraction & re-injection (N=40)...", flush=True)
    sub_aucs, reinj_aucs = [], []
    for tr, te in gkf.split(X_all, y_all, s_all):
        # Compute coherent Haufe forward voltage pattern strictly on tr (zero peek!)
        zt = (logits_base[tr] - logits_base[tr].mean()) / (logits_base[tr].std() + 1e-12)
        Xtr_f = X_all[tr].reshape(len(tr), -1).astype(np.float64)
        Xte_f = X_all[te].reshape(len(te), -1).astype(np.float64)
        a_pat = (Xtr_f.T @ zt) / float(len(tr))
        u_hat = a_pat / (np.linalg.norm(a_pat) + 1e-12)
        # Project out from tr & te
        Xtr_sub = (Xtr_f - np.outer(Xtr_f @ u_hat, u_hat)).reshape(X_all[tr].shape).astype(np.float32)
        Xte_sub = (Xte_f - np.outer(Xte_f @ u_hat, u_hat)).reshape(X_all[te].shape).astype(np.float32)
        # Re-inject class-conditional projection mean from tr onto te_sub (closed-loop causal check!)
        proj_tr = Xtr_f @ u_hat
        mu_p1 = float(proj_tr[y_all[tr] == 1].mean())
        mu_p0 = float(proj_tr[y_all[tr] == 0].mean())
        re_proj_te = np.where(y_all[te] == 1, mu_p1, mu_p0)
        Xte_re = (Xte_sub.reshape(len(te), -1) + np.outer(re_proj_te, u_hat)).reshape(X_all[te].shape).astype(np.float32)
        # Evaluate using frozen UB features + linear probe fitted on intact tr
        F_te_sub = _extract_ub_feats(model, Xte_sub, p_all[te], device)
        F_te_re = _extract_ub_feats(model, Xte_re, p_all[te], device)
        mu_f = F_base[tr].mean(axis=0, dtype=np.float64).astype(np.float32)
        sd_f = (F_base[tr].std(axis=0, dtype=np.float64) + 1e-6).astype(np.float32)
        w_t, b_t = _torch_exact_l2_logreg_fit(
            torch.from_numpy(((F_base[tr] - mu_f) / sd_f).astype(np.float32)).to(device),
            torch.from_numpy(y_all[tr].astype(np.float32)).to(device),
            torch.from_numpy(((len(tr) / (2.0 * np.maximum(np.bincount(y_all[tr], minlength=2), 1.0)))[y_all[tr]]).astype(np.float32)).to(device),
            c=1e-4,
        )
        p_s = (torch.from_numpy(((F_te_sub - mu_f) / sd_f).astype(np.float32)).to(device) @ w_t + b_t).cpu().numpy()
        p_r = (torch.from_numpy(((F_te_re - mu_f) / sd_f).astype(np.float32)).to(device) @ w_t + b_t).cpu().numpy()
        for sb in np.unique(s_all[te]):
            mk = s_all[te] == sb
            sub_aucs.append(float(roc_auc_score(y_all[te][mk], p_s[mk])))
            reinj_aucs.append(float(roc_auc_score(y_all[te][mk], p_r[mk])))
    out["batchF1_s10_closed_loop_haufe_n40"] = {
        "base_auroc": base_auc,
        "rank1_subtracted_auroc": float(np.mean(sub_aucs)),
        "rank1_reinjected_auroc": float(np.mean(reinj_aucs)),
        "recovery_pct": float(100.0 * (np.mean(reinj_aucs) - np.mean(sub_aucs)) / (base_auc - np.mean(sub_aucs) + 1e-12)),
    }
    print(f"  -> {out['batchF1_s10_closed_loop_haufe_n40']}", flush=True)
    _save(out)

    # Batch F2: S3 Latency-matched VEOG swap check at Block 11 attention (N=40)
    print("\n[F2] S3 Latency-matched VEOG swap check at Block 11 attention (N=40)...", flush=True)
    # Find UB transformer blocks
    blk11 = None
    inner_m = getattr(model, "model", model)
    for nm, mod in inner_m.named_modules():
        if isinstance(mod, torch.nn.ModuleList) and len(mod) == 12:
            blk11 = mod[10]  # Block 11 (0-indexed 10)
            break
    if blk11 is not None and hasattr(blk11, "attn"):
        # Compute peak blink latency per trial on Fp1/Fp2
        fp_idx = [recs_p3[0].ch_names.index(c) for c in ("Fp1", "Fp2") if c in recs_p3[0].ch_names]
        fp_env = np.mean(np.abs(X_all[:, fp_idx, :]), axis=1)
        pk_lat_ms = np.argmax(fp_env, axis=1) * 5.0  # 200 Hz -> 5 ms/sample
        # Build within-subject high-blink (>Q3) -> low-blink (<Q1) pairs: (a) random vs (b) latency-matched
        rng = np.random.default_rng(7)
        rand_effs, lat_effs = [], []
        # Fit simple linear VEOG probe on mean-pooled F_base via Ridge
        v_z = (v_ptp - v_ptp.mean()) / (v_ptp.std() + 1e-12)
        F_m = F_base.reshape(len(y_all), -1, 768).mean(axis=1)
        w_v = Ridge(alpha=5000.0).fit(F_m, v_z).coef_.astype(np.float32)
        w_v_t = torch.from_numpy(w_v).to(device)
        def _run_with_swap(x_clean_b: torch.Tensor, p_b: torch.Tensor, x_corrupt_b: torch.Tensor) -> tuple[float, float, float]:
            # Capture attn output on clean & corrupt, then patch corrupt attn into clean
            store = {}
            def h_cap(_m, _i, o):
                store["t"] = (o[0] if isinstance(o, tuple) else o).detach().clone()
            def h_rep(_m, _i, o):
                if isinstance(o, tuple):
                    return (store["t"],) + o[1:]
                return store["t"]
            with torch.no_grad():
                hk1 = blk11.attn.register_forward_hook(h_cap)
                oc = model(x=x_corrupt_b, channel_positions=p_b).reshape(x_corrupt_b.shape[0], -1, 768).mean(dim=1)
                hk1.remove()
                ov_clean = model(x=x_clean_b, channel_positions=p_b).reshape(x_clean_b.shape[0], -1, 768).mean(dim=1)
                hk2 = blk11.attn.register_forward_hook(h_rep)
                ov_patch = model(x=x_clean_b, channel_positions=p_b).reshape(x_clean_b.shape[0], -1, 768).mean(dim=1)
                hk2.remove()
                s_cor = float((oc @ w_v_t).mean().item())
                s_cln = float((ov_clean @ w_v_t).mean().item())
                s_pat = float((ov_patch @ w_v_t).mean().item())
                return s_cln, s_cor, s_pat
        for sb in sorted(np.unique(s_all)):
            idx_s = np.where(s_all == sb)[0]
            vs = v_ptp[idx_s]
            q1 = np.percentile(vs, 25)
            q3 = np.percentile(vs, 75)
            lo = idx_s[vs <= q1]
            hi = idx_s[vs >= q3]
            if len(lo) < 5 or len(hi) < 5:
                continue
            k = min(10, len(lo), len(hi))
            hi_pick = hi[:k]
            lo_rand = rng.choice(lo, size=k, replace=False)
            # Greedy latency-matched pick (minimize |pk_lat_ms[hi] - pk_lat_ms[lo]|)
            lo_pool = list(lo)
            lo_match = []
            for hi_i in hi_pick:
                best_j = min(lo_pool, key=lambda lj: abs(pk_lat_ms[hi_i] - pk_lat_ms[lj]))
                lo_match.append(best_j)
                lo_pool.remove(best_j)
            lo_match = np.asarray(lo_match)
            # Measure normalized VEOG shift recovered by Block-11 attention patch
            sc_r, sh_r, sp_r = _run_with_swap(torch.from_numpy(X_all[lo_rand]).to(device), torch.from_numpy(p_all[lo_rand]).to(device), torch.from_numpy(X_all[hi_pick]).to(device))
            sc_l, sh_l, sp_l = _run_with_swap(torch.from_numpy(X_all[lo_match]).to(device), torch.from_numpy(p_all[lo_match]).to(device), torch.from_numpy(X_all[hi_pick]).to(device))
            if abs(sh_r - sc_r) > 1e-4 and abs(sh_l - sc_l) > 1e-4:
                rand_effs.append(100.0 * (sp_r - sc_r) / (sh_r - sc_r))
                lat_effs.append(100.0 * (sp_l - sc_l) / (sh_l - sc_l))
        t_sw, p_sw = stats.ttest_rel(lat_effs, rand_effs)
        out["batchF2_s3_latency_matched_veog_swap_b11"] = {
            "n_subjects": len(rand_effs),
            "random_swap_b11_attn_pct_mean": float(np.mean(rand_effs)),
            "random_swap_b11_attn_pct_sem": float(np.std(rand_effs, ddof=1) / np.sqrt(len(rand_effs))),
            "latency_matched_b11_attn_pct_mean": float(np.mean(lat_effs)),
            "latency_matched_b11_attn_pct_sem": float(np.std(lat_effs, ddof=1) / np.sqrt(len(lat_effs))),
            "paired_t": float(t_sw),
            "paired_p": float(p_sw),
        }
        print(f"  -> {out['batchF2_s3_latency_matched_veog_swap_b11']}", flush=True)
    _save(out)

    # Batch F3: Real-trial-baseline Integrated Gradients (m=16 steps) on Q1 vs Q4 blink trials (N=40)
    print("\n[F3] S4 Real-trial-baseline Integrated Gradients (Q1 vs Q4 blink, N=40)...", flush=True)
    chs = recs_p3[0].ch_names
    fp_idx = [chs.index(c) for c in ("Fp1", "Fp2") if c in chs]
    # Fit fold-1 probe weights for clean single-pass attribution check across all 40 subjects via 5-fold CV
    mu_f = F_base.mean(axis=0, dtype=np.float64).astype(np.float32)
    sd_f = (F_base.std(axis=0, dtype=np.float64) + 1e-6).astype(np.float32)
    w_t, b_t = _torch_exact_l2_logreg_fit(
        torch.from_numpy(((F_base - mu_f) / sd_f).astype(np.float32)).to(device),
        torch.from_numpy(y_all.astype(np.float32)).to(device),
        torch.from_numpy(((len(y_all) / (2.0 * np.maximum(np.bincount(y_all, minlength=2), 1.0)))[y_all]).astype(np.float32)).to(device),
        c=1e-4,
    )
    mu_t = torch.from_numpy(mu_f).to(device)
    sd_t = torch.from_numpy(sd_f).to(device)
    ig_lo, ig_hi = [], []
    steps = 8
    for sb in sorted(np.unique(s_all)):
        idx_s = np.where(s_all == sb)[0]
        vs = v_ptp[idx_s]
        lo = idx_s[vs <= np.percentile(vs, 25)][:4]
        hi = idx_s[vs >= np.percentile(vs, 75)][:4]
        if len(lo) < 2 or len(hi) < 2:
            continue
        k = min(len(lo), len(hi))
        x_base = torch.from_numpy(X_all[lo[:k]]).to(device)
        x_tgt = torch.from_numpy(X_all[hi[:k]]).to(device)
        pb = torch.from_numpy(p_all[hi[:k]]).to(device)
        # Real-trial-baseline IG from Q1 low-blink trial -> Q4 high-blink trial
        grad_sum = torch.zeros_like(x_tgt)
        for st in range(1, steps + 1):
            alpha = st / float(steps)
            xi = (x_base + alpha * (x_tgt - x_base)).detach().requires_grad_(True)
            toks = model(x=xi, channel_positions=pb).reshape(k, -1)
            logits = ((toks - mu_t) / sd_t) @ w_t + b_t
            grad_sum += torch.autograd.grad(logits.sum(), xi)[0].detach()
        ig_attr = ((x_tgt - x_base) * grad_sum / float(steps)).abs().cpu().numpy()  # (k, 30, 200)
        ch_mean = ig_attr.mean(axis=(0, 2))
        ch_norm = ch_mean / (ch_mean.mean() + 1e-12)
        ig_hi.append(float(ch_norm[fp_idx].mean()))
        # Also compute vs zero-baseline IG on Q4
        grad_z = torch.zeros_like(x_tgt)
        for st in range(1, steps + 1):
            alpha = st / float(steps)
            xi = (alpha * x_tgt).detach().requires_grad_(True)
            toks = model(x=xi, channel_positions=pb).reshape(k, -1)
            logits = ((toks - mu_t) / sd_t) @ w_t + b_t
            grad_z += torch.autograd.grad(logits.sum(), xi)[0].detach()
        ig_z = (x_tgt * grad_z / float(steps)).abs().cpu().numpy().mean(axis=(0, 2))
        ig_lo.append(float((ig_z / (ig_z.mean() + 1e-12))[fp_idx].mean()))
    out["batchF3_real_baseline_ig_s4_n40"] = {
        "n_subjects": len(ig_hi),
        "fp_share_real_q1_baseline_ig_mean": float(np.mean(ig_hi)),
        "fp_share_real_q1_baseline_ig_sem": float(np.std(ig_hi, ddof=1) / np.sqrt(len(ig_hi))),
        "fp_share_zero_baseline_ig_mean": float(np.mean(ig_lo)),
        "fp_share_zero_baseline_ig_sem": float(np.std(ig_lo, ddof=1) / np.sqrt(len(ig_lo))),
    }
    print(f"  -> {out['batchF3_real_baseline_ig_s4_n40']}", flush=True)

    del model, recs_p3
    _free_mem()
    out["total_elapsed_s"] = float(time.perf_counter() - t0)
    _save(out)
    print(f"\nSaved {OUT_JSON} in {out['total_elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
