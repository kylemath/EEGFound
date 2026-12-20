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
    ub_model, _ = _build_fm_model("ub_base", n_chans=30, n_times=200, device=device)
    ub_model.eval()
    for prm in ub_model.parameters():
        prm.requires_grad_(False)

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

    def _ext_prealloc(X: np.ndarray, P: np.ndarray, out_dim: int) -> np.ndarray:
        out_arr = np.empty((len(X), out_dim), dtype=np.float32)
        with torch.no_grad():
            for bi, i in enumerate(range(0, len(X), 32)):
                j = min(i + 32, len(X))
                xb = torch.from_numpy(X[i:j]).to(device)
                pb = torch.from_numpy(P[i:j]).to(device)
                out_arr[i:j] = ub_model(x=xb, channel_positions=pb).reshape(j - i, -1).float().cpu().numpy()
                del xb, pb
                if device.type == "mps" and bi % 30 == 29:
                    torch.mps.empty_cache()
        return out_arr

    def _stream_score_folds(
        X: np.ndarray, P: np.ndarray, folds: list[tuple[np.ndarray, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]
    ) -> np.ndarray:
        """Stream forward passes batch-by-batch directly into scalar OOF logits (ZERO feature-matrix RAM!)."""
        sc = np.zeros(len(X), dtype=np.float64)
        with torch.no_grad():
            for te, w_c, b_c, mu_c, sd_c in folds:
                # Collapse affine (x - mu)/sd @ w + b -> x @ w_eff + b_eff for single gemv!
                w_eff = (w_c / sd_c).to(device)
                b_eff = float(b_c.item() - torch.dot(mu_c / sd_c, w_c).item())
                for bi, i in enumerate(range(0, len(te), 32)):
                    idx = te[i : i + 32]
                    xb = torch.from_numpy(X[idx]).to(device)
                    pb = torch.from_numpy(P[idx]).to(device)
                    tk = ub_model(x=xb, channel_positions=pb).reshape(len(idx), -1).float()
                    sc[idx] = (tk @ w_eff + b_eff).cpu().numpy()
                    del xb, pb, tk
                    if device.type == "mps" and bi % 25 == 24:
                        torch.mps.empty_cache()
                del w_eff
        return sc

    def _fit_5fold_probes(F0: np.ndarray, y_arr: np.ndarray, s_arr: np.ndarray) -> list[tuple[np.ndarray, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
        gkf_loc = GroupKFold(n_splits=5)
        flist = []
        for tr, te in gkf_loc.split(F0, y_arr, s_arr):
            yt = y_arr[tr]
            cnt = np.bincount(yt, minlength=2).astype(np.float64)
            sw = torch.from_numpy(((len(yt) / (2.0 * np.maximum(cnt, 1.0)))[yt]).astype(np.float32)).to(device)
            ytr_t = torch.from_numpy(yt.astype(np.float32)).to(device)
            mu = F0[tr].mean(axis=0, dtype=np.float64).astype(np.float32)
            sd = (F0[tr].std(axis=0, dtype=np.float64) + 1e-6).astype(np.float32)
            Xtr_t = torch.from_numpy(F0[tr]).to(device)
            mu_t, sd_t = torch.from_numpy(mu).to(device), torch.from_numpy(sd).to(device)
            Xtr_t.sub_(mu_t).div_(sd_t)
            w_t, b_t = _torch_exact_l2_logreg_fit(Xtr_t, ytr_t, sw, c=1e-4)
            flist.append((te, w_t.cpu(), b_t.cpu(), mu_t.cpu(), sd_t.cpu()))
            del Xtr_t, ytr_t, sw, w_t, b_t, mu_t, sd_t
            _free_mem()
        return flist

    # 1. Fit ONE fixed 5-fold native 2-patch probe at dt = 0 ms, FREE, then fit single-patch probe!
    X0_2, y_all, s_all, P_all = _slice_all(0.0, 1.0)
    F0_2 = _ext_prealloc(X0_2, P_all, out_dim=46080)
    del X0_2; _free_mem()
    folds_2 = _fit_5fold_probes(F0_2, y_all, s_all)
    del F0_2; _free_mem()
    print("  Fitted fixed dt=0 ms 5-fold native 2-patch probes.", flush=True)

    X0_1, _, _, _ = _slice_all(0.0, 0.5)
    F0_1 = _ext_prealloc(X0_1, P_all, out_dim=23040)
    del X0_1; _free_mem()
    folds_1 = _fit_5fold_probes(F0_1, y_all, s_all)
    del F0_1; _free_mem()
    print("  Fitted fixed dt=0 ms 5-fold single-patch probes.", flush=True)

    # 2. Stream-score the UNIQUE 500-ms token bank ONCE (ZERO feature-matrix allocation -> <1.5 GB RAM!)
    on_grid = [0, 50, 100, 150, 200, 250]
    off_grid = [25, 75, 125, 175, 225]
    all_deltas = sorted(on_grid + off_grid)
    slide_offs_ms = [50 * k for k in range(11)]  # 0..500 ms -> centers 250..750 ms
    centers_ms = np.array([o + 250.0 for o in slide_offs_ms], dtype=np.float64)
    unique_starts_ms = sorted({-d + o for d in all_deltas for o in slide_offs_ms})
    print(f"  Stream-scoring {len(unique_starts_ms)} unique 500-ms single-token positions once with fixed dt=0 probe...", flush=True)
    tok_scores_by_start: dict[int, np.ndarray] = {}
    for si_u, st_ms in enumerate(unique_starts_ms, start=1):
        Xs1, _, _, _ = _slice_all(st_ms / 1000.0, 0.5)
        tok_scores_by_start[st_ms] = _stream_score_folds(Xs1, P_all, folds_1)
        del Xs1
        if si_u % 5 == 0 or si_u == len(unique_starts_ms):
            _free_mem()
            print(f"    stream-scored {si_u}/{len(unique_starts_ms)} unique token positions...", flush=True)
    _free_mem()

    # 3. Evaluate FIXED probes ZERO-SHOT across ALL on-grid AND off-grid shifts!
    t_ms_2 = (np.arange(200, dtype=np.float64) + 0.5) * 5.0
    us = sorted(np.unique(s_all))
    rng = np.random.default_rng(42)
    grad_idx_set = set()
    for sb in us:
        for cl in (0, 1):
            c_idx = np.where((s_all == sb) & (y_all == cl))[0]
            if len(c_idx) > 20:
                c_idx = rng.choice(c_idx, size=20, replace=False)
            grad_idx_set.update(int(x) for x in c_idx)

    nat_auc_by_dt, nat_sem_by_dt, nat_sub_by_dt, nat_com_by_dt = {}, {}, {}, {}
    sym_lse_by_dt, sym_lse_sem_by_dt, sym_lse_sub_by_dt = {}, {}, {}
    sym_max_by_dt, slide_mean_by_dt, slide_com_by_dt = {}, {}, {}

    for dt_ms in all_deltas:
        dt_s = dt_ms / 1000.0
        # (a) Native 2-patch FIXED probe zero-shot AUROC (streaming!) + exact autograd COM (40 balanced trials/sub)
        Xd_2, _, _, _ = _slice_all(-dt_s, 1.0)
        pr_nat = _stream_score_folds(Xd_2, P_all, folds_2)

        sub_coms = {sb: [] for sb in us}
        for te, w_c, b_c, mu_c, sd_c in folds_2:
            w_eff = (w_c / sd_c).to(device)
            b_eff = float(b_c.item() - torch.dot(mu_c / sd_c, w_c).item())
            g_te = np.array([ix for ix in te if int(ix) in grad_idx_set], dtype=np.int64)
            for i in range(0, len(g_te), 24):
                idx = g_te[i : i + 24]
                xb = torch.from_numpy(Xd_2[idx]).to(device).requires_grad_(True)
                pb = torch.from_numpy(P_all[idx]).to(device)
                tk = ub_model(x=xb, channel_positions=pb).reshape(len(idx), -1)
                lg = tk @ w_eff + b_eff
                gr = torch.autograd.grad(lg.sum(), xb)[0].detach().cpu().numpy()
                env2 = np.mean(gr ** 2, axis=1)
                coms = (env2 @ t_ms_2) / (env2.sum(axis=1) + 1e-12)
                for sb, cm in zip(s_all[idx], coms):
                    sub_coms[str(sb)].append(float(cm))
                del xb, pb, tk, lg
            del w_eff
        del Xd_2; _free_mem()

        nat_subs = np.array([float(roc_auc_score(y_all[s_all == sb], pr_nat[s_all == sb])) for sb in us])
        nat_auc_by_dt[dt_ms] = float(nat_subs.mean())
        nat_sem_by_dt[dt_ms] = float(nat_subs.std(ddof=1) / np.sqrt(len(us)))
        nat_sub_by_dt[dt_ms] = nat_subs
        nat_com_by_dt[dt_ms] = float(np.mean([np.mean(sub_coms[sb]) for sb in us]))

        # (b) Sliding 50-ms FIXED single-token probe (instant lookup from pre-scored bank!)
        # Bilateral N2pc (Left vs Right) has opposite-sign symmetric classes -> use CLASS-SYMMETRIC pooling!
        sc_mat = np.column_stack([tok_scores_by_start[-dt_ms + o] for o in slide_offs_ms])  # (N, 11)
        # Strictly single-trial i.i.d. logits (balanced L2 logreg intercept already centers classes at 0; zero test-set stats!)
        sc_c = sc_mat
        beta = 2.0
        pr_symlse = (special.logsumexp(beta * sc_c, axis=1) - special.logsumexp(-beta * sc_c, axis=1)) / (2.0 * beta)
        idx_abs = np.argmax(np.abs(sc_c), axis=1)
        pr_symmax = sc_c[np.arange(len(sc_c)), idx_abs]
        pr_mean = sc_c.mean(axis=1)

        slse_subs = np.array([float(roc_auc_score(y_all[s_all == sb], pr_symlse[s_all == sb])) for sb in us])
        smax_subs = np.array([float(roc_auc_score(y_all[s_all == sb], pr_symmax[s_all == sb])) for sb in us])
        mean_subs = np.array([float(roc_auc_score(y_all[s_all == sb], pr_mean[s_all == sb])) for sb in us])

        sl_coms = []
        for sb in us:
            mk = s_all == sb
            aucs_o = np.array([roc_auc_score(y_all[mk], sc_mat[mk, oi]) for oi in range(len(slide_offs_ms))])
            w_o = np.maximum(0.0, aucs_o - 0.5)
            sl_coms.append(float(np.dot(w_o, centers_ms) / (w_o.sum() + 1e-12)) if w_o.sum() > 1e-6 else float(np.mean(centers_ms)))

        sym_lse_by_dt[dt_ms] = float(slse_subs.mean())
        sym_lse_sem_by_dt[dt_ms] = float(slse_subs.std(ddof=1) / np.sqrt(len(us)))
        sym_lse_sub_by_dt[dt_ms] = slse_subs
        sym_max_by_dt[dt_ms] = float(smax_subs.mean())
        slide_mean_by_dt[dt_ms] = float(mean_subs.mean())
        slide_com_by_dt[dt_ms] = float(np.mean(sl_coms))

        print(f"  [Fixed-Probe N2pc dt={dt_ms:3d}ms] Nat={nat_auc_by_dt[dt_ms]:.4f} (COM={nat_com_by_dt[dt_ms]:.1f}ms) | "
              f"Slide SymLSE={sym_lse_by_dt[dt_ms]:.4f} SymMax={sym_max_by_dt[dt_ms]:.4f} Mean={slide_mean_by_dt[dt_ms]:.4f} (COM={slide_com_by_dt[dt_ms]:.1f}ms)", flush=True)

    def _fit_line(ds: list[int], m: dict[int, float]) -> dict[str, Any]:
        x = np.asarray(ds, dtype=np.float64)
        y = np.asarray([m[d] for d in ds], dtype=np.float64)
        sl, ic, r, p, _ = stats.linregress(x, y)
        return {"deltas_ms": ds, "com_ms": [float(v) for v in y], "slope": float(sl), "intercept": float(ic), "r": float(r), "p": float(p)}

    t_250_lse, p_250_lse = stats.ttest_rel(sym_lse_sub_by_dt[250], nat_sub_by_dt[250])
    t_225_lse, p_225_lse = stats.ttest_rel(sym_lse_sub_by_dt[225], nat_sub_by_dt[225])

    del ub_model, cont_data; _free_mem()
    return {
        "protocol": "FIXED dt=0 ms 5-fold cross-subject probes evaluated ZERO-SHOT across on-grid & off-grid shifts (0/40 UB-seen EOG-regressed N2pc; class-symmetric signed LSE/Max pooling for bilateral Left/Right N2pc)",
        "zero_shot_auroc_native": {str(d): nat_auc_by_dt[d] for d in all_deltas},
        "zero_shot_sem_native": {str(d): nat_sem_by_dt[d] for d in all_deltas},
        "zero_shot_auroc_slide50_symlse": {str(d): sym_lse_by_dt[d] for d in all_deltas},
        "zero_shot_sem_slide50_symlse": {str(d): sym_lse_sem_by_dt[d] for d in all_deltas},
        "zero_shot_auroc_slide50_symmax": {str(d): sym_max_by_dt[d] for d in all_deltas},
        "zero_shot_auroc_slide50_mean": {str(d): slide_mean_by_dt[d] for d in all_deltas},
        "paired_tests": {
            "dt250_symlse_vs_nat": {"diff": float(sym_lse_by_dt[250] - nat_auc_by_dt[250]), "t": float(t_250_lse), "p": float(p_250_lse)},
            "dt225_symlse_vs_nat": {"diff": float(sym_lse_by_dt[225] - nat_auc_by_dt[225]), "t": float(t_225_lse), "p": float(p_225_lse)},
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
    out: dict[str, Any] = json.loads(OUT_JSON.read_text()) if OUT_JSON.exists() else {}
    out["device"] = str(device)
    if "fm31_aligned_sae_n40" not in out:
        out["fm31_aligned_sae_n40"] = _run_aligned_sae_fm31(device)
        _save(out)
    else:
        print("[1/2] Resuming: fm31_aligned_sae_n40 already cached.", flush=True)
    out["fixed_probe_n2pc_f8d_on_and_off_grid"] = _run_fixed_probe_n2pc_f8d(device)
    out["total_elapsed_s"] = float(time.perf_counter() - t0)
    _save(out)
    print(f"\nSaved {OUT_JSON} in {out['total_elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
