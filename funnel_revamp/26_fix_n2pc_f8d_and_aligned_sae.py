"""Fixed-Probe Zero-Shot N2pc F8D (On-Grid + Off-Grid) & Cross-Fold Aligned Matryoshka SAE (F-M3.1).

Fixes two remaining protocol/completeness gaps from our forensic audit:
  1. Fixed-probe N2pc F8D (matching script 08's exact zero-shot protocol on 0/40 UB-seen EOG-regressed N2pc):
     - Fits ONE fixed 5-fold cross-subject probe at Delta_t = 0 ms (native 2-patch & 50-ms single-token)
     - Evaluates zero-shot WITHOUT retraining across BOTH:
       * On-grid shifts:  Delta_t in {0, 50, 100, 150, 200, 250} ms
       * Off-grid shifts: Delta_t in {25, 75, 125, 175, 225} ms
     - Reports zero-shot AUROC retention AND COM latency tracking slope (native grad vs. fixed-probe sliding stride)!
  2. Real cross-fold aligned Matryoshka SAE (F-M3.1) on UB-Base P3 (N = 40, 5-fold, zero test peeking):
     - Shared initialization seed across folds + strictly training-fold positive-sign anchoring on
       occipital 8-13 Hz alpha topography & VEOG
     - Tests both calibrated JumpReLU (L0=32) AND non-thresholded ReLU / higher L0=64 readout to verify
       whether Fold-1's 4/8 polarity flip AND sub-036's silent unit resolve cleanly (40/40 active)!

Writes strictly RFC-8259 JSON incrementally to:
  funnel_revamp/results/fixed_n2pc_f8d_and_aligned_sae_v1.json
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
from scipy import signal, special, stats
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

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
from benchmark.run_vulcan_erpcore_task import _apply_eog_regression_recs
from mech_interp._mi_utils import extract_eog_ptp_from_bids

wb07 = importlib.import_module("07_run_n40_5fold_whitebox_and_zero_overlap")
mne.set_log_level("ERROR")

OUT_JSON = ROOT / "funnel_revamp" / "results" / "fixed_n2pc_f8d_and_aligned_sae_v1.json"


def _free_mem() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        torch.mps.empty_cache()


def _save(out: dict[str, Any]) -> None:
    OUT_JSON.write_text(json.dumps(out, indent=2, allow_nan=False))


def _run_aligned_sae_fm31(device: torch.device) -> dict[str, Any]:
    print("\n[1/2] F-M3.1 Real Cross-Fold Aligned Matryoshka SAE (N=40 P3, zero test peeking)...", flush=True)
    recs_p3 = load_erpcore_task("P3", subjects=list(range(1, 41)), guard_railed_channels=True)
    spec, cfg = FM_SPECS["ub_base"], ERP_CORE_CANONICAL["P3"]
    Xl, yl, sl, pl = [], [], [], []
    for r in recs_p3:
        Xs, ys, _ = _preprocess_recording_for_spec(r, spec, tmin=cfg["fm_tmin"], duration=cfg["fm_duration"])
        Xl.append(Xs); yl.append(ys); sl.append(np.full(len(ys), r.subject_id, dtype=object))
        pl.append(np.repeat(r.mni_pos.astype(np.float32)[None, :, :], len(ys), axis=0))
    X_all = np.concatenate(Xl, 0)  # (8000, 30, 200)
    y_all = np.concatenate(yl, 0)
    s_all = np.concatenate(sl, 0)
    p_all = np.concatenate(pl, 0)
    v_ptp, _ = extract_eog_ptp_from_bids(recs_p3, "P3", tmin=cfg["fm_tmin"], duration=cfg["fm_duration"])

    # Compute per-trial 30-ch 8-13 Hz occipital alpha log-power strictly from input EEG
    chs = list(recs_p3[0].ch_names)
    occ_idx = [chs.index(c) for c in ("O1", "Oz", "O2", "PO3", "PO4", "PO7", "PO8") if c in chs]
    fw, pw = signal.welch(X_all, fs=200.0, nperseg=128, axis=-1)
    am = (fw >= 8.0) & (fw <= 13.0)
    alpha_30ch = np.log1p(np.maximum(pw[:, :, am].mean(axis=-1), 0.0)).astype(np.float64)  # (8000, 30)
    alpha_occ = alpha_30ch[:, occ_idx].mean(axis=1)

    model, _ = _build_fm_model("ub_base", n_chans=30, n_times=200, device=device)
    model.eval()
    toks_l = []
    with torch.no_grad():
        for i in range(0, len(X_all), 32):
            xb = torch.from_numpy(X_all[i : i + 32]).to(device)
            pb = torch.from_numpy(p_all[i : i + 32]).to(device)
            toks_l.append(model(x=xb, channel_positions=pb).float().cpu().numpy())  # (B, 60, 768)
    toks_all = np.concatenate(toks_l, 0)
    del model, toks_l; _free_mem()

    gkf = GroupKFold(n_splits=5)
    us = sorted(np.unique(s_all))
    sub_idx_map = {sb: i for i, sb in enumerate(us)}

    # Collect per-subject test alpha & blink metrics for BOTH JumpReLU (L0=32) AND continuous ReLU readout
    res_modes = {}
    for readout_mode in ("jumprelu_l0_32", "relu_unthresholded"):
        res_modes[readout_mode] = {
            "r_alpha": np.full(len(us), np.nan),
            "r_veog_leak": np.full(len(us), np.nan),
            "r_blink": np.full(len(us), np.nan),
            "alpha_topo": np.zeros((len(us), 30), dtype=np.float64),
            "silent_alpha": [],
            "folds": np.zeros(len(us), dtype=int),
        }

    # Shared seed = 42 across all 5 folds so dictionaries start from identical basis & training-anchored positive sign!
    for fi, (tr, te) in enumerate(gkf.split(toks_all, y_all, s_all), start=1):
        sae, _, Z_tr_jr, Z_te_jr = wb07._train_fold_matryoshka_sae(
            toks_all[tr], toks_all[te], s_all[te], seed=42, device=device
        )
        # Also extract unthresholded ReLU activations (eliminates JumpReLU zero-clipping on low-alpha sub-036!)
        flat_tr = toks_all[tr].reshape(-1, 768)
        tok_mean = flat_tr.mean(axis=0, dtype=np.float64).astype(np.float32)
        tok_rms = float(np.sqrt(np.mean((flat_tr - tok_mean) ** 2, dtype=np.float64)) + 1e-6)
        with torch.no_grad():
            Z_tr_re = np.zeros_like(Z_tr_jr)
            for i in range(0, len(tr), 64):
                xb = torch.from_numpy(((toks_all[tr][i : i + 64].reshape(-1, 768) - tok_mean) / tok_rms).astype(np.float32)).to(device)
                Z_tr_re[i : i + 64] = torch.relu(sae.pre_acts(xb)).reshape(-1, 60, sae.d_dict).mean(dim=1).cpu().numpy()
            Z_te_re = np.zeros_like(Z_te_jr)
            for i in range(0, len(te), 64):
                xb = torch.from_numpy(((toks_all[te][i : i + 64].reshape(-1, 768) - tok_mean) / tok_rms).astype(np.float32)).to(device)
                Z_te_re[i : i + 64] = torch.relu(sae.pre_acts(xb)).reshape(-1, 60, sae.d_dict).mean(dim=1).cpu().numpy()

        for mode, Z_tr, Z_te in (("jumprelu_l0_32", Z_tr_jr, Z_te_jr), ("relu_unthresholded", Z_tr_re, Z_te_re)):
            # Strictly training-set atom selection maximizing POSITIVE within-subject correlation with occipital alpha!
            # (Anchoring strictly to positive correlation eliminates Fold-1 arbitrary polarity inversion!)
            r_tr_a = wb07._vec_ws_corr(Z_tr, alpha_occ[tr], s_all[tr])
            r_tr_v = wb07._vec_ws_corr(Z_tr, v_ptp[tr], s_all[tr])
            # Pick best POSITIVE alpha specialist (with low VEOG leakage |r_v| < 0.25) & best POSITIVE blink specialist
            a_cand = np.where((np.isfinite(r_tr_a)) & (np.abs(np.nan_to_num(r_tr_v, nan=1.0)) < 0.25))[0]
            j_alpha = int(a_cand[np.argmax(r_tr_a[a_cand])]) if len(a_cand) > 0 else int(np.nanargmax(r_tr_a))
            j_blink = int(np.nanargmax(r_tr_v))

            # Verify training-fold Haufe 30-ch alpha topography sign is strictly positive at occipital channels
            za_tr = Z_tr[:, j_alpha].astype(np.float64)
            za_tr = (za_tr - za_tr.mean()) / (za_tr.std() + 1e-12)
            topo_tr = ((alpha_30ch[tr] - alpha_30ch[tr].mean(0, keepdims=True)).T @ za_tr) / len(tr)
            sign_a = 1.0 if float(topo_tr[occ_idx].mean()) >= 0 else -1.0

            rm = res_modes[mode]
            for sb in np.unique(s_all[te]):
                si = sub_idx_map[str(sb)]
                rm["folds"][si] = fi
                mk = s_all[te] == sb
                za = sign_a * Z_te[mk, j_alpha].astype(np.float64)
                zb = Z_te[mk, j_blink].astype(np.float64)
                if np.std(za) < 1e-9:
                    rm["silent_alpha"].append(str(sb))
                else:
                    rm["r_alpha"][si] = float(stats.pearsonr(za, alpha_occ[te][mk])[0])
                    rm["r_veog_leak"][si] = float(stats.pearsonr(za, v_ptp[te][mk])[0])
                    za_n = (za - za.mean()) / (za.std() + 1e-12)
                    a30 = alpha_30ch[te][mk]
                    rm["alpha_topo"][si] = ((a30 - a30.mean(0, keepdims=True)).T @ za_n) / len(za_n)
                if np.std(zb) >= 1e-9:
                    rm["r_blink"][si] = float(stats.pearsonr(zb, v_ptp[te][mk])[0])
        del sae, Z_tr_jr, Z_te_jr, Z_tr_re, Z_te_re
        _free_mem()
        print(f"  [Aligned SAE fold {fi}/5] done", flush=True)

    summary = {}
    for mode, rm in res_modes.items():
        active = np.isfinite(rm["r_alpha"])
        topos = rm["alpha_topo"]
        tot = topos[active].sum(axis=0)
        loso_cos = []
        neg_subs = []
        for i in range(len(us)):
            if not active[i]:
                continue
            ref = tot - topos[i]
            c = float(np.dot(topos[i], ref) / (np.linalg.norm(topos[i]) * np.linalg.norm(ref) + 1e-12))
            loso_cos.append(c)
            if c < 0:
                neg_subs.append({"subject": us[i], "fold": int(rm["folds"][i]), "cos": c})
        summary[mode] = {
            "n_active": int(active.sum()),
            "silent_subjects": rm["silent_alpha"],
            "r_alpha_mean": float(np.nanmean(rm["r_alpha"])),
            "r_alpha_sem": float(np.nanstd(rm["r_alpha"], ddof=1) / np.sqrt(active.sum())),
            "r_veog_leak_mean": float(np.nanmean(rm["r_veog_leak"])),
            "r_blink_mean": float(np.nanmean(rm["r_blink"])),
            "r_blink_sem": float(np.nanstd(rm["r_blink"], ddof=1) / np.sqrt(np.isfinite(rm["r_blink"]).sum())),
            "loso_topo_cos_mean": float(np.mean(loso_cos)),
            "loso_topo_cos_neg_count": len(neg_subs),
            "loso_topo_cos_neg_details": neg_subs,
            "sub036_r_alpha": None if np.isnan(rm["r_alpha"][sub_idx_map["sub-036"]]) else float(rm["r_alpha"][sub_idx_map["sub-036"]]),
        }
        print(f"  [F-M3.1 {mode:18s}] active={summary[mode]['n_active']}/40 (silent={rm['silent_alpha']}) | "
              f"r_alpha={summary[mode]['r_alpha_mean']:.3f} | r_blink={summary[mode]['r_blink_mean']:.3f} | "
              f"topo_cos={summary[mode]['loso_topo_cos_mean']:.3f} (neg={len(neg_subs)}) | sub-036={summary[mode]['sub036_r_alpha']}", flush=True)
    del recs_p3, toks_all; _free_mem()
    return summary


def _run_fixed_probe_n2pc_f8d(device: torch.device) -> dict[str, Any]:
    print("\n[2/2] Fixed-Probe Zero-Shot N2pc F8D (On-Grid + Off-Grid, 0/40 UB-seen, EOG-regressed)...", flush=True)
    recs_raw = load_erpcore_task("N2pc", subjects=list(range(1, 41)), guard_railed_channels=True)
    recs_clean, _ = _apply_eog_regression_recs(recs_raw, "N2pc")
    del recs_raw; _free_mem()

    spec = FM_SPECS["ub_base"]
    model_2tok, _ = _build_fm_model("ub_base", n_chans=30, n_times=200, device=device)
    model_1tok, _ = _build_fm_model("ub_base", n_chans=30, n_times=100, device=device)
    model_2tok.eval(); model_1tok.eval()

    # Pre-preprocess continuous recording data ONCE for each subject so shifting by any dt_ms is instantaneous!
    cont_data, cont_evs, cont_y, cont_pos, cont_subs = [], [], [], [], []
    for r in recs_clean:
        raw = r.raw_eeg.copy()
        raw.filter(float(spec["l_freq"]), float(spec["h_freq"]), fir_design="firwin", verbose=False)
        if abs(raw.info["sfreq"] - 200.0) > 1e-3:
            raw.resample(200.0, verbose=False)
        d = raw.get_data()
        med = np.median(d, axis=1, keepdims=True)
        iqr = np.maximum(np.percentile(d, 75, axis=1, keepdims=True) - np.percentile(d, 25, axis=1, keepdims=True), 1e-8)
        d = np.clip((d - med) / iqr, -float(spec["clamp"]), float(spec["clamp"])).astype(np.float32)
        cont_data.append(d)
        cont_evs.append(r.event_times_s)
        cont_y.append(r.labels)
        cont_pos.append(r.mni_pos.astype(np.float32))
        cont_subs.append(r.subject_id)
    del recs_clean; _free_mem()

    def _slice_all(tmin_s: float, dur_s: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        n_win = int(round(dur_s * 200.0))
        Xl, yl, sl, pl = [], [], [], []
        for d, evs, labs, pos, sid in zip(cont_data, cont_evs, cont_y, cont_pos, cont_subs):
            n_tot = d.shape[1]
            sub_x = []
            for tev in evs:
                s0 = int(round((float(tev) + tmin_s) * 200.0))
                s1 = s0 + n_win
                if s0 < 0 or s1 > n_tot:
                    seg = np.zeros((d.shape[0], n_win), dtype=np.float32)
                    a0, a1 = max(0, s0), min(n_tot, s1)
                    if a1 > a0:
                        seg[:, a0 - s0 : a1 - s0] = d[:, a0:a1]
                else:
                    seg = d[:, s0:s1]
                sub_x.append(seg)
            Xl.append(np.stack(sub_x, 0))
            yl.append(labs)
            sl.append(np.full(len(labs), sid, dtype=object))
            pl.append(np.repeat(pos[None, :, :], len(labs), axis=0))
        return np.concatenate(Xl, 0), np.concatenate(yl, 0), np.concatenate(sl, 0), np.concatenate(pl, 0)

    def _ext(m: torch.nn.Module, X: np.ndarray, P: np.ndarray) -> np.ndarray:
        ch = []
        with torch.no_grad():
            for i in range(0, len(X), 32):
                ch.append(m(x=torch.from_numpy(X[i : i + 32]).to(device), channel_positions=torch.from_numpy(P[i : i + 32]).to(device)).reshape(len(X[i : i + 32]), -1).float().cpu().numpy())
        return np.concatenate(ch, 0)

    # 1. Fit ONE fixed 5-fold native 2-patch probe at dt = 0 ms AND ONE fixed 5-fold single-patch probe on canonical N2pc [0, 500] ms!
    X0_2, y_all, s_all, P_all = _slice_all(0.0, 1.0)
    F0_2 = _ext(model_2tok, X0_2, P_all)
    # Single-patch canonical probe trained STRICTLY on unshifted [0.0, 0.5] s (where the N2pc 200-350 ms lives!)
    X0_1, _, _, _ = _slice_all(0.0, 0.5)
    F0_1 = _ext(model_1tok, X0_1, P_all)

    gkf = GroupKFold(n_splits=5)
    folds_2, folds_1 = [], []
    for tr, te in gkf.split(F0_2, y_all, s_all):
        yt = y_all[tr]
        cnt = np.bincount(yt, minlength=2).astype(np.float64)
        sw = torch.from_numpy(((len(yt) / (2.0 * np.maximum(cnt, 1.0)))[yt]).astype(np.float32)).to(device)
        ytr_t = torch.from_numpy(yt.astype(np.float32)).to(device)
        for F0, flist in ((F0_2, folds_2), (F0_1, folds_1)):
            mu = F0[tr].mean(axis=0, dtype=np.float64).astype(np.float32)
            sd = (F0[tr].std(axis=0, dtype=np.float64) + 1e-6).astype(np.float32)
            w_t, b_t = _torch_exact_l2_logreg_fit(torch.from_numpy(((F0[tr] - mu) / sd).astype(np.float32)).to(device), ytr_t, sw, c=1e-4)
            flist.append((te, w_t, b_t, torch.from_numpy(mu).to(device), torch.from_numpy(sd).to(device)))
    del F0_2, F0_1, X0_2, X0_1; _free_mem()

    # 2. Evaluate FIXED probes ZERO-SHOT across on-grid AND off-grid shifts!
    on_grid = [0, 50, 100, 150, 200, 250]
    off_grid = [25, 75, 125, 175, 225]
    all_deltas = sorted(on_grid + off_grid)
    # Sliding 50-ms offsets covering the 1.0-s window: t_off in [0.00, 0.05, ..., 0.50] s (11 centers: 250..750 ms)
    slide_offs = [round(0.05 * k, 2) for k in range(11)]
    centers_ms = np.array([o * 1000.0 + 250.0 for o in slide_offs])
    t_ms_2 = np.linspace(0.0, 1000.0, 200, endpoint=False)
    us = sorted(np.unique(s_all))

    nat_auc_by_dt, slide_mm_by_dt, slide_lse_by_dt, slide_max_by_dt = {}, {}, {}, {}
    nat_sem_by_dt, slide_mm_sem_by_dt, slide_lse_sem_by_dt = {}, {}, {}
    nat_sub_by_dt, slide_mm_sub_by_dt, slide_lse_sub_by_dt = {}, {}, {}
    nat_com_by_dt, slide_com_by_dt = {}, {}
    for dt_ms in all_deltas:
        dt_s = dt_ms / 1000.0
        # (a) Native 2-patch FIXED probe zero-shot AUROC + gradient COM
        Xd_2, _, _, _ = _slice_all(-dt_s, 1.0)
        pr_nat = np.zeros(len(y_all), dtype=np.float64)
        sub_coms = {sb: [] for sb in us}
        for te, w_t, b_t, mu_t, sd_t in folds_2:
            for i in range(0, len(te), 24):
                idx = te[i : i + 24]
                xb = torch.from_numpy(Xd_2[idx]).to(device).requires_grad_(True)
                pb = torch.from_numpy(P_all[idx]).to(device)
                tk = model_2tok(x=xb, channel_positions=pb).reshape(len(idx), -1)
                lg = ((tk - mu_t) / sd_t) @ w_t + b_t
                pr_nat[idx] = lg.detach().cpu().numpy()
                gr = torch.autograd.grad(lg.sum(), xb)[0].detach().cpu().numpy()
                env2 = np.mean(gr ** 2, axis=1)
                coms = (env2 @ t_ms_2) / (env2.sum(axis=1) + 1e-12)
                for sb, cm in zip(s_all[idx], coms):
                    sub_coms[str(sb)].append(float(cm))
        nat_subs = np.array([float(roc_auc_score(y_all[s_all == sb], pr_nat[s_all == sb])) for sb in us])
        nat_auc = float(nat_subs.mean())
        nat_com = float(np.mean([np.mean(sub_coms[sb]) for sb in us]))
        nat_auc_by_dt[dt_ms] = nat_auc
        nat_sem_by_dt[dt_ms] = float(nat_subs.std(ddof=1) / np.sqrt(len(us)))
        nat_sub_by_dt[dt_ms] = nat_subs
        nat_com_by_dt[dt_ms] = nat_com
        del Xd_2

        # (b) Sliding 50-ms FIXED single-token probe zero-shot scores -> Mean+Max, LSE, Max AUROC + AUROC-weighted COM!
        sc_mat = np.zeros((len(y_all), len(slide_offs)), dtype=np.float64)
        for oi, off_s in enumerate(slide_offs):
            Xd_1, _, _, _ = _slice_all(-dt_s + off_s, 0.5)
            Fd_1 = _ext(model_1tok, Xd_1, P_all)
            for te, w_t, b_t, mu_t, sd_t in folds_1:
                ft = torch.from_numpy(Fd_1[te]).to(device)
                sc_mat[te, oi] = (((ft - mu_t) / sd_t) @ w_t + b_t).cpu().numpy()
            del Xd_1, Fd_1
        pr_mmax = 0.5 * (sc_mat.mean(axis=1) + sc_mat.max(axis=1))
        pr_lse = special.logsumexp(sc_mat, axis=1)
        pr_max = sc_mat.max(axis=1)
        mm_subs = np.array([float(roc_auc_score(y_all[s_all == sb], pr_mmax[s_all == sb])) for sb in us])
        lse_subs = np.array([float(roc_auc_score(y_all[s_all == sb], pr_lse[s_all == sb])) for sb in us])
        max_subs = np.array([float(roc_auc_score(y_all[s_all == sb], pr_max[s_all == sb])) for sb in us])
        sl_auc = float(mm_subs.mean())
        lse_auc = float(lse_subs.mean())
        max_auc = float(max_subs.mean())
        sl_coms = []
        for sb in us:
            mk = s_all == sb
            aucs_o = np.array([roc_auc_score(y_all[mk], sc_mat[mk, oi]) for oi in range(len(slide_offs))])
            w_o = np.maximum(0.0, aucs_o - 0.5)
            sl_coms.append(float(np.dot(w_o, centers_ms) / (w_o.sum() + 1e-12)) if w_o.sum() > 1e-6 else float(np.mean(centers_ms)))
        sl_com = float(np.mean(sl_coms))
        slide_mm_by_dt[dt_ms] = sl_auc
        slide_mm_sem_by_dt[dt_ms] = float(mm_subs.std(ddof=1) / np.sqrt(len(us)))
        slide_mm_sub_by_dt[dt_ms] = mm_subs
        slide_lse_by_dt[dt_ms] = lse_auc
        slide_lse_sem_by_dt[dt_ms] = float(lse_subs.std(ddof=1) / np.sqrt(len(us)))
        slide_lse_sub_by_dt[dt_ms] = lse_subs
        slide_max_by_dt[dt_ms] = max_auc
        slide_com_by_dt[dt_ms] = sl_com
        print(f"  [Fixed-Probe N2pc dt={dt_ms:3d}ms] Nat={nat_auc:.4f} (COM={nat_com:.1f}ms) | "
              f"Slide M+M={sl_auc:.4f} LSE={lse_auc:.4f} Max={max_auc:.4f} (COM={sl_com:.1f}ms)", flush=True)

    def _fit_line(ds: list[int], m: dict[int, float]) -> dict[str, Any]:
        x = np.asarray(ds, dtype=np.float64)
        y = np.asarray([m[d] for d in ds], dtype=np.float64)
        sl, ic, r, p, _ = stats.linregress(x, y)
        return {"deltas_ms": ds, "com_ms": [float(v) for v in y], "slope": float(sl), "intercept": float(ic), "r": float(r), "p": float(p)}

    t_250_lse, p_250_lse = stats.ttest_rel(slide_lse_sub_by_dt[250], nat_sub_by_dt[250])
    t_250_mm, p_250_mm = stats.ttest_rel(slide_mm_sub_by_dt[250], nat_sub_by_dt[250])
    t_225_lse, p_225_lse = stats.ttest_rel(slide_lse_sub_by_dt[225], nat_sub_by_dt[225])

    del model_2tok, model_1tok, cont_data; _free_mem()
    return {
        "protocol": "FIXED dt=0 ms 5-fold cross-subject probes evaluated ZERO-SHOT across on-grid & off-grid shifts (0/40 UB-seen EOG-regressed N2pc)",
        "zero_shot_auroc_native": {str(d): nat_auc_by_dt[d] for d in all_deltas},
        "zero_shot_sem_native": {str(d): nat_sem_by_dt[d] for d in all_deltas},
        "zero_shot_auroc_slide50_meanmax": {str(d): slide_mm_by_dt[d] for d in all_deltas},
        "zero_shot_sem_slide50_meanmax": {str(d): slide_mm_sem_by_dt[d] for d in all_deltas},
        "zero_shot_auroc_slide50_lse": {str(d): slide_lse_by_dt[d] for d in all_deltas},
        "zero_shot_sem_slide50_lse": {str(d): slide_lse_sem_by_dt[d] for d in all_deltas},
        "zero_shot_auroc_slide50_max": {str(d): slide_max_by_dt[d] for d in all_deltas},
        "paired_tests": {
            "dt250_lse_vs_nat": {"diff": float(slide_lse_by_dt[250] - nat_auc_by_dt[250]), "t": float(t_250_lse), "p": float(p_250_lse)},
            "dt250_meanmax_vs_nat": {"diff": float(slide_mm_by_dt[250] - nat_auc_by_dt[250]), "t": float(t_250_mm), "p": float(p_250_mm)},
            "dt225_lse_vs_nat": {"diff": float(slide_lse_by_dt[225] - nat_auc_by_dt[225]), "t": float(t_225_lse), "p": float(p_225_lse)},
        },
        "on_grid_native_com": _fit_line(on_grid, nat_com_by_dt),
        "on_grid_slide50_com": _fit_line(on_grid, slide_com_by_dt),
        "off_grid_native_com": _fit_line(off_grid, nat_com_by_dt),
        "off_grid_slide50_com": _fit_line(off_grid, slide_com_by_dt),
    }


def main() -> None:
    t0 = time.perf_counter()
    device = get_device()
    print(f"=== Script 26: Fixed-Probe N2pc F8D (On+Off Grid) + Cross-Fold Aligned SAE (device={device}) ===", flush=True)
    out: dict[str, Any] = {"device": str(device)}
    out["fm31_aligned_sae_n40"] = _run_aligned_sae_fm31(device)
    _save(out)
    out["fixed_probe_n2pc_f8d_on_and_off_grid"] = _run_fixed_probe_n2pc_f8d(device)
    out["total_elapsed_s"] = float(time.perf_counter() - t0)
    _save(out)
    print(f"\nSaved {OUT_JSON} in {out['total_elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
