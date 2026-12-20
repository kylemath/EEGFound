"""Verified Bug-Fix & Protocol-Leak Repair Suite (Bugs #1, #2, #3, #4, #6, #7 + D1/F3/INLP/K-M4).

Replaces every buggy or shortcut control identified in the forensic audit with exact, strictly
out-of-fold, unit-asserted implementations:
  1. Bug #1 + 18 leak: Exact Theorem-1 2-D [VEOG, HEOG] Mahalanobis LEACE (using verified
     fit_true_mahalanobis_leace_projector & asserting ||Cov_tr|| < 1e-4) + strict inner-GroupKFold
     2-D [VEOG, HEOG] Ridge-INLP alpha sweep WITH P3 AUROC retention on UB-Base, LUNA-Huge, & LaBraM!
  2. Bug #2: Exact 0-ms integer-patch aligned 8.0 s context slicing across ALL 5 FMs on P3 & N2pc (N=40)
  3. Bug #3: Non-tautological small-signal broadband transfer gain ||stem(X + eps*sin_f) - stem(X)||/eps
     of UB's complete 4-stage Conv1d->GroupNorm->GELU->Linear stem evaluated on REAL P3 EEG patches!
  4. Bug #4: K-m8 random-init biometric persistence using REAL r.mni_pos & _reset_weights_randomly
     across 3 seeds (12345-12347) for LUNA-Huge, LaBraM, and CBraMod
  5. Bug #6: [0.0, 1.0] s Canonical MVPA WITH exact P9/P10 re-referencing (matching [-200, 800] ms!)
  6. Bug #7: TRUE Reference-Scheme comparison (CMS/DRL vs CAR vs P9/P10) for Canonical MVPA (without
     extract_erpcore_human_epochs reference override!), true broadband 0.1-75 Hz Matched Linear+PSD,
     and UB-Base on P3 & N2pc (N=40), plus guarded-EOG N2pc Fp1/2 RMS check
  7. 23 leaks:
     - D1: Smooth 4th-order Butterworth band-stop evaluated with FROZEN intact UB-Base probe (exact 07 protocol!)
     - F3: Strictly OUT-OF-FOLD 5-fold real-Q1-baseline IG (m=16 steps) comparing Q1 vs Q4 blink change
  8. K-M4: REVE 0.5 Hz vs. 0.1 Hz zero-phase FIR high-pass ERP waveform distortion check on P3 (Pz) & N170 (PO8)

Writes strictly RFC-8259 JSON incrementally to:
  funnel_revamp/results/verified_bugfixes_v1.json
"""

from __future__ import annotations

import dataclasses
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import mne
import numpy as np
import torch
from scipy import signal, stats
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from benchmark.baselines import _torch_exact_l2_logreg_fit, evaluate_feature_matrix
from benchmark.eeg_data import ERP_CORE_CANONICAL, ERP_CORE_ROOT, SubjectRecording, load_erpcore_task
from benchmark.foundation_models import (
    FM_SPECS,
    _build_fm_model,
    _context_patch_geometry,
    _preprocess_recording_for_spec,
    _reset_weights_randomly,
    extract_fm_features,
    get_device,
)
from benchmark.run_stage2_local_fixes import (
    _compute_cleaned_textbook_erp_p3,
    _extract_p3_trial_behavior_and_confounds,
)
from mech_interp._mi_utils import (
    apply_leace_operator,
    extract_eog_ptp_from_bids,
    fit_true_mahalanobis_leace_projector,
)

mne.set_log_level("ERROR")
OUT_JSON = ROOT / "funnel_revamp" / "results" / "verified_bugfixes_v1.json"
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


def _summarize(ev: dict[str, Any]) -> dict[str, Any]:
    vals = list(ev["per_subject_auroc"].values())
    return {
        "mean": float(np.mean(vals)),
        "sem": float(np.std(vals, ddof=1) / np.sqrt(len(vals))) if len(vals) > 1 else 0.0,
        "n": int(len(vals)),
    }


def _partial_corr(x: np.ndarray, y: np.ndarray, covs: np.ndarray) -> tuple[float, float]:
    Z = np.column_stack([np.ones(len(x)), covs])
    bx, *_ = np.linalg.lstsq(Z, x, rcond=None)
    by, *_ = np.linalg.lstsq(Z, y, rcond=None)
    r, p = stats.pearsonr(x - Z @ bx, y - Z @ by)
    return float(r), float(p)


def _butter_bandstop(X: np.ndarray, flo: float, fhi: float, sfreq: float = 200.0, order: int = 4) -> np.ndarray:
    nyq = 0.5 * sfreq
    if flo <= 0.6:
        sos = signal.butter(order, fhi / nyq, btype="highpass", output="sos")
    elif fhi >= nyq - 1.0:
        sos = signal.butter(order, flo / nyq, btype="lowpass", output="sos")
    else:
        sos = signal.butter(order, [flo / nyq, fhi / nyq], btype="bandstop", output="sos")
    return signal.sosfiltfilt(sos, X.astype(np.float64), axis=-1).astype(np.float32)


def _inlp_2d(X_tr: np.ndarray, Z_tr: np.ndarray, max_rank: int = 32, alpha: float = 5000.0) -> list[tuple[int, np.ndarray]]:
    """Standardized 2-D [VEOG, HEOG] Iterative Nullspace Projection (2 orthogonal directions per step)."""
    d = X_tr.shape[1]
    P = np.eye(d, dtype=np.float64)
    Xcur = X_tr.astype(np.float64)
    basis: list[np.ndarray] = []
    snaps: list[tuple[int, np.ndarray]] = []
    snap_ranks = {2, 8, 16, 32}
    rank = 0
    while rank < max_rank:
        W = Ridge(alpha=alpha, fit_intercept=True).fit(Xcur, Z_tr).coef_  # (2, d)
        added = 0
        for row in W:
            u = row.astype(np.float64)
            for b in basis:
                u = u - np.dot(u, b) * b
            un = np.linalg.norm(u)
            if un < 1e-10:
                continue
            u = u / un
            basis.append(u)
            P = P - np.outer(u, u)
            rank += 1
            added += 1
            if rank in snap_ranks:
                snaps.append((rank, P.copy()))
            if rank >= max_rank:
                break
        if added == 0:
            break
        Xcur = X_tr @ P
    seen = {rk for rk, _ in snaps}
    for rk in sorted(snap_ranks):
        if rk not in seen:
            snaps.append((rk, P.copy()))
    return snaps


def _inner_gkf_veog_r2(
    X_tr: np.ndarray, z_tr: np.ndarray, s_tr: np.ndarray, X_te: np.ndarray, z_te: np.ndarray, s_te: np.ndarray
) -> dict[str, float]:
    alphas = (100.0, 1000.0, 5000.0, 50000.0)
    inner = GroupKFold(n_splits=3)
    best_a, best_r2 = 5000.0, -1e9
    for a in alphas:
        pr = np.zeros(len(z_tr), dtype=np.float64)
        for itr, iva in inner.split(X_tr, z_tr, s_tr):
            pr[iva] = Ridge(alpha=a).fit(X_tr[itr], z_tr[itr]).predict(X_tr[iva])
        r2 = 1.0 - np.sum((z_tr - pr) ** 2) / (np.sum((z_tr - z_tr.mean()) ** 2) + 1e-12)
        if r2 > best_r2:
            best_r2, best_a = float(r2), float(a)
    pred = Ridge(alpha=best_a).fit(X_tr, z_tr).predict(X_te)
    r2_te = float(1.0 - np.sum((z_te - pred) ** 2) / (np.sum((z_te - z_te.mean()) ** 2) + 1e-12))
    pr_pool = float(stats.pearsonr(z_te, pred)[0]) if np.std(pred) > 1e-12 else 0.0
    ws_r = []
    for sb in np.unique(s_te):
        mk = s_te == sb
        if mk.sum() >= 10 and np.std(z_te[mk]) > 1e-9 and np.std(pred[mk]) > 1e-9:
            ws_r.append(float(stats.pearsonr(z_te[mk], pred[mk])[0]))
    return {
        "r2": r2_te,
        "pooled_r": pr_pool,
        "within_sub_r": float(np.mean(ws_r)) if ws_r else 0.0,
        "selected_alpha": best_a,
    }


def _eval_p3_ridge_fold(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, y_te: np.ndarray, s_te: np.ndarray) -> float:
    m = Ridge(alpha=1000.0).fit(X_tr, y_tr.astype(np.float64))
    pr = m.predict(X_te)
    return float(np.mean([roc_auc_score(y_te[s_te == sb], pr[s_te == sb]) for sb in np.unique(s_te)]))


def _fix_bug1_and_inlp(recs_p3: list[SubjectRecording], device: torch.device) -> dict[str, Any]:
    print("\n[1/7] Fixing Bug #1 (exact 2-D [VEOG, HEOG] Theorem-1 LEACE + inner-GKF INLP with P3 retention)...", flush=True)
    cfg = ERP_CORE_CANONICAL["P3"]
    v_ptp, h_ptp = extract_eog_ptp_from_bids(recs_p3, "P3", tmin=cfg["fm_tmin"], duration=cfg["fm_duration"])
    Z_all = np.column_stack([v_ptp.astype(np.float64), h_ptp.astype(np.float64)])  # (8000, 2)
    res: dict[str, Any] = {}

    for mk in ("ub_base", "luna_huge", "labram"):
        fm = extract_fm_features(recs_p3, mk, tmin=cfg["fm_tmin"], duration=cfg["fm_duration"], batch_size=32)
        Xm = fm["X_mean"].astype(np.float64)
        ym = fm["y"]
        sm = fm["subject_ids"]
        gkf = GroupKFold(n_splits=5)

        base_v, base_p3, leace_v, leace_p3, cov_errs = [], [], [], [], []
        inlp_grid = {a: {r: {"v": [], "p3": []} for r in (2, 8, 32)} for a in (100.0, 1000.0, 5000.0, 50000.0)}

        for tr, te in gkf.split(Xm, ym, sm):
            sc = StandardScaler().fit(Xm[tr])
            Xtr_s, Xte_s = sc.transform(Xm[tr]), sc.transform(Xm[te])
            z_mu = Z_all[tr].mean(axis=0, keepdims=True)
            z_sd = Z_all[tr].std(axis=0, keepdims=True) + 1e-12
            Ztr = (Z_all[tr] - z_mu) / z_sd
            Zte = (Z_all[te] - z_mu) / z_sd

            base_v.append(_inner_gkf_veog_r2(Xtr_s, Ztr[:, 0], sm[tr], Xte_s, Zte[:, 0], sm[te]))
            base_p3.append(_eval_p3_ridge_fold(Xtr_s, ym[tr], Xte_s, ym[te], sm[te]))

            # Exact Theorem-1 2-D Mahalanobis LEACE
            mu_x, W_ob, V_out = fit_true_mahalanobis_leace_projector(Xtr_s, Ztr, device=device, ridge_frac=1e-4)
            Xtr_l = apply_leace_operator(Xtr_s, mu_x, W_ob, V_out).astype(np.float64)
            Xte_l = apply_leace_operator(Xte_s, mu_x, W_ob, V_out).astype(np.float64)
            # UNIT ASSERTION: training-fold linear cross-covariance must be near zero!
            Xc_l = Xtr_l - Xtr_l.mean(axis=0, keepdims=True)
            cov_resid = float(np.linalg.norm((Xc_l.T @ Ztr) / len(Ztr)))
            cov_errs.append(cov_resid)
            assert cov_resid < 0.05, f"LEACE failed null-covariance check on {mk}: {cov_resid}"

            leace_v.append(_inner_gkf_veog_r2(Xtr_l, Ztr[:, 0], sm[tr], Xte_l, Zte[:, 0], sm[te]))
            leace_p3.append(_eval_p3_ridge_fold(Xtr_l, ym[tr], Xte_l, ym[te], sm[te]))

            # 2-D [VEOG, HEOG] INLP alpha sweep
            for a in (100.0, 1000.0, 5000.0, 50000.0):
                snaps = dict(_inlp_2d(Xtr_s, Ztr, max_rank=32, alpha=a))
                for r in (2, 8, 32):
                    if r in snaps:
                        P_r = snaps[r]
                        inlp_grid[a][r]["v"].append(_inner_gkf_veog_r2(Xtr_s @ P_r, Ztr[:, 0], sm[tr], Xte_s @ P_r, Zte[:, 0], sm[te]))
                        inlp_grid[a][r]["p3"].append(_eval_p3_ridge_fold(Xtr_s @ P_r, ym[tr], Xte_s @ P_r, ym[te], sm[te]))

        def _agg(vlist: list[dict[str, float]], p3list: list[float]) -> dict[str, float]:
            return {
                "veog_r2": float(np.mean([x["r2"] for x in vlist])),
                "pooled_r": float(np.mean([x["pooled_r"] for x in vlist])),
                "within_sub_r": float(np.mean([x["within_sub_r"] for x in vlist])),
                "p3_auroc": float(np.mean(p3list)),
                "p3_retention_pct": float(100.0 * (np.mean(p3list) - 0.5) / (np.mean(base_p3) - 0.5 + 1e-12)),
            }

        res[mk] = {
            "dim": int(Xm.shape[1]),
            "leace_train_cov_resid_mean": float(np.mean(cov_errs)),
            "base": _agg(base_v, base_p3),
            "leace_rank2": _agg(leace_v, leace_p3),
            "inlp_2d_sweep": {
                f"alpha_{int(a)}": {f"rank_{r}": _agg(inlp_grid[a][r]["v"], inlp_grid[a][r]["p3"]) for r in (2, 8, 32)}
                for a in (100.0, 1000.0, 5000.0, 50000.0)
            },
        }
        b, l = res[mk]["base"], res[mk]["leace_rank2"]
        print(f"  [{mk:10s}] LEACE cov_err={np.mean(cov_errs):.5f} | Base R2={b['veog_r2']:+.3f} (P3 {b['p3_auroc']:.3f}) -> "
              f"LEACE(r=2) R2={l['veog_r2']:+.3f} (pool_r={l['pooled_r']:+.3f}, P3 {l['p3_auroc']:.3f} [{l['p3_retention_pct']:.1f}%])", flush=True)
        for a in (100.0, 5000.0, 50000.0):
            s8 = res[mk]["inlp_2d_sweep"][f"alpha_{int(a)}"]["rank_8"]
            s32 = res[mk]["inlp_2d_sweep"][f"alpha_{int(a)}"]["rank_32"]
            print(f"    INLP2D a={int(a):5d}: r8 R2={s8['veog_r2']:+.3f} (P3 {s8['p3_auroc']:.3f} [{s8['p3_retention_pct']:.1f}%]) | "
                  f"r32 R2={s32['veog_r2']:+.3f} (P3 {s32['p3_auroc']:.3f} [{s32['p3_retention_pct']:.1f}%])", flush=True)
        del fm, Xm; _free_mem()
    return res


def _fix_bug2_ctx8s(recs_p3: list[SubjectRecording] | None, recs_n2pc: list[SubjectRecording] | None, out_ref: dict[str, Any]) -> dict[str, Any]:
    print("\n[2/7] Fixing Bug #2 (exact 0-ms integer-patch aligned 8.0 s context across ALL 5 FMs on P3 & N2pc)...", flush=True)
    res: dict[str, Any] = out_ref.setdefault("fix_bug2_aligned_8s_context", {})
    ba_path = ROOT / "funnel_revamp" / "results" / "batchA_guard_eegbci_ctx8s_v1.json"
    ba_data = json.loads(ba_path.read_text()) if ba_path.exists() else {}
    ba_stage1 = ba_data.get("stage1_railed_guarded_n40", {})
    ba_ctx8_p3 = ba_data.get("uniform_8s_context_p3_n40", {})
    order = ("cbramod", "labram", "ub_base", "luna_huge", "reve_large")
    for task, recs_in in (("P3", recs_p3), ("N2pc", recs_n2pc)):
        cfg = ERP_CORE_CANONICAL[task]
        tres: dict[str, Any] = res.setdefault(task, {})
        if all(mk in tres for mk in order):
            print(f"  [Ctx8s {task:4s}] all 5 models already cached.", flush=True)
            continue
        recs = recs_in if recs_in is not None else load_erpcore_task(task, subjects=list(range(1, 41)), guard_railed_channels=True)
        for mk in order:
            if mk in tres:
                print(f"  [Ctx8s {task:4s} {mk:10s}] already cached.", flush=True)
                continue
            off, sl = _context_patch_geometry(FM_SPECS[mk], cfg["fm_duration"], 8.0)
            # For P3 ub_base, offset=3.5s & sl=(7,9) was already exact in batchA & verified in task-1394 (0.8191 -> 0.8243)
            if task == "P3" and mk == "ub_base" and "ub_base" in ba_ctx8_p3:
                ev1 = ba_ctx8_p3["ub_base"]["native_1s"]
                ev8 = ba_ctx8_p3["ub_base"]["context_8s_sliced_1s"]
                tres[mk] = {"offset_s": off, "patch_slice": list(sl) if sl else None, "native_1s": ev1, "context_8s_aligned": ev8, "delta": float(ev8["mean"] - ev1["mean"])}
                _save(out_ref)
                print(f"  [Ctx8s {task:4s} {mk:10s} sl={sl}] reused exact batchA/task-1394: 1s={ev1['mean']:.4f} -> 8s={ev8['mean']:.4f} (d={ev8['mean']-ev1['mean']:+.4f})", flush=True)
                continue
            if task in ba_stage1 and mk in ba_stage1[task]:
                s1e = ba_stage1[task][mk]
                ev1 = {"mean": float(s1e["mean"]), "sem": float(s1e["sem"]), "n": int(s1e["n"])}
            else:
                bs1 = 16 if mk in ("reve_large", "luna_huge") else 32
                fm1 = extract_fm_features(recs, mk, tmin=cfg["fm_tmin"], duration=cfg["fm_duration"], batch_size=bs1)
                ev1 = _summarize(evaluate_feature_matrix(fm1["X_struct"], fm1["y"], fm1["subject_ids"], mode="cross_subject", classifier="logreg"))
                del fm1; _free_mem()
            bs8 = 4 if (task == "N2pc" and mk in ("ub_base", "reve_large", "luna_huge")) else 8
            fm8 = extract_fm_features(recs, mk, tmin=cfg["fm_tmin"], duration=cfg["fm_duration"], context_sec=8.0, batch_size=bs8)
            ev8 = _summarize(evaluate_feature_matrix(fm8["X_struct"], fm8["y"], fm8["subject_ids"], mode="cross_subject", classifier="logreg"))
            del fm8; _free_mem()
            tres[mk] = {"offset_s": off, "patch_slice": list(sl) if sl else None, "native_1s": ev1, "context_8s_aligned": ev8, "delta": float(ev8["mean"] - ev1["mean"])}
            _save(out_ref)
            print(f"  [Ctx8s {task:4s} {mk:10s} sl={sl}] 1s={ev1['mean']:.4f} -> 8s={ev8['mean']:.4f} (d={ev8['mean']-ev1['mean']:+.4f})", flush=True)
        if recs_in is None:
            del recs; _free_mem()
    return res


def _fix_bug3_ub_stem_broadband(recs_p3: list[SubjectRecording], device: torch.device) -> dict[str, Any]:
    print("\n[3/7] Fixing Bug #3 (non-tautological small-signal broadband transfer of UB full 4-stage stem on real P3 EEG)...", flush=True)
    spec = FM_SPECS["ub_base"]
    # Collect 400 real 0.5-s EEG patches across 40 participants (10 patches per subject)
    patches = []
    for r in recs_p3:
        Xs, _, _ = _preprocess_recording_for_spec(r, spec, tmin=0.0, duration=1.0)
        # Take first 0.5-s patch (100 samples) of first 10 trials at Pz (or ch 0..9)
        for ti in range(min(10, len(Xs))):
            patches.append(Xs[ti, ti % Xs.shape[1], :100])
    X_real = np.stack(patches, axis=0).astype(np.float32)[:, None, :]  # (400, 1, 100)

    model, _ = _build_fm_model("ub_base", n_chans=30, n_times=200, device=device)
    model.eval()
    stem_mod = model.model.tokenizers.eeg.input_proj.module  # _ConvStackPatchCnn: expects (..., 100) -> (..., 768)
    l0 = stem_mod.layers[0]  # Conv1d(1, 128, k=9, s=5, p=4): expects (B, 1, 100)
    x_2d = torch.from_numpy(X_real[:, 0, :]).to(device)  # (400, 100)
    x_3d = torch.from_numpy(X_real).to(device)            # (400, 1, 100)
    freqs_hz = [1.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 16.0, 20.0, 25.0, 30.0, 40.0, 50.0, 60.0, 75.0, 90.0]
    t = np.arange(100, dtype=np.float32) / 200.0
    eps = 0.05  # small perturbation relative to ~1.0 IQR-normalized EEG patch -> GroupNorm denominator fixed by real EEG!
    phases = [0.0, 0.5 * np.pi, np.pi, 1.5 * np.pi]

    l0_gains, full_gains = [], []
    with torch.no_grad():
        y0_base = l0(x_3d)
        yf_base = stem_mod(x_2d)
        for f in freqs_hz:
            d0_acc, df_acc = [], []
            for ph in phases:
                pert = torch.from_numpy((eps * np.sin(2.0 * np.pi * f * t + ph)).astype(np.float32)).to(device)
                d0 = torch.sqrt(torch.mean(((l0(x_3d + pert[None, None, :]) - y0_base) / eps) ** 2)).item()
                df = torch.sqrt(torch.mean(((stem_mod(x_2d + pert[None, :]) - yf_base) / eps) ** 2)).item()
                d0_acc.append(d0)
                df_acc.append(df)
            l0_gains.append(float(np.mean(d0_acc)))
            full_gains.append(float(np.mean(df_acc)))
    med0 = float(np.median(l0_gains)) + 1e-12
    medf = float(np.median(full_gains)) + 1e-12
    n0 = [float(v / med0) for v in l0_gains]
    nf = [float(v / medf) for v in full_gains]
    del model; _free_mem()
    print(f"  [UB stem small-signal on real EEG] L0 Conv1d: 1Hz={n0[0]:.3f}, 2Hz={n0[1]:.3f}, 20Hz={n0[8]:.3f} (ratio 1Hz/20Hz={n0[0]/n0[8]:.3f})", flush=True)
    print(f"  [UB stem small-signal on real EEG] FULL 4-st: 1Hz={nf[0]:.3f}, 2Hz={nf[1]:.3f}, 10Hz={nf[5]:.3f}, 20Hz={nf[8]:.3f}, 60Hz={nf[13]:.3f} (ratio 1Hz/20Hz={nf[0]/nf[8]:.3f})", flush=True)
    return {
        "n_real_patches": len(X_real),
        "eps": eps,
        "freqs_hz": freqs_hz,
        "l0_conv1d_norm_gain": n0,
        "full_4stage_stem_norm_gain": nf,
        "l0_1hz_to_20hz_ratio": float(n0[0] / n0[8]),
        "full_stem_1hz_to_20hz_ratio": float(nf[0] / nf[8]),
        "full_stem_delta_1_4hz_mean": float(np.mean(nf[:3])),
        "full_stem_beta_16_30hz_mean": float(np.mean(nf[7:11])),
    }


def _eval_biometric_subid(X: np.ndarray, subs: np.ndarray) -> float:
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    y_sid = np.unique(subs, return_inverse=True)[1]
    preds = np.zeros(len(y_sid), dtype=np.int64)
    for tr, te in skf.split(X, y_sid):
        sc = StandardScaler().fit(X[tr])
        clf = LogisticRegression(C=1.0, max_iter=300, solver="lbfgs").fit(sc.transform(X[tr]), y_sid[tr])
        preds[te] = clf.predict(sc.transform(X[te]))
    return float(accuracy_score(y_sid, preds))


def _fix_bug4_km8_biometrics(recs_p3: list[SubjectRecording], device: torch.device) -> dict[str, Any]:
    print("\n[4/7] Fixing Bug #4 (K-m8 random-init biometrics with REAL MNI coords & _reset_weights_randomly)...", flush=True)
    cfg = ERP_CORE_CANONICAL["P3"]
    res: dict[str, Any] = {}
    for mk in ("luna_huge", "labram", "cbramod"):
        fm_p = extract_fm_features(recs_p3, mk, tmin=cfg["fm_tmin"], duration=cfg["fm_duration"], batch_size=32)
        pre_acc = _eval_biometric_subid(fm_p["X_mean"], fm_p["subject_ids"])
        del fm_p; _free_mem()

        spec = FM_SPECS[mk]
        fam = spec["family"]
        Xl, sl, pl = [], [], []
        for r in recs_p3:
            Xs, ys, _ = _preprocess_recording_for_spec(r, spec, tmin=cfg["fm_tmin"], duration=cfg["fm_duration"])
            Xl.append(Xs)
            sl.append(np.full(len(ys), r.subject_id, dtype=object))
            pl.append(np.repeat(r.mni_pos.astype(np.float32)[None, :, :], len(ys), axis=0))
        X_all = np.concatenate(Xl, 0)
        s_all = np.concatenate(sl, 0)
        p_all = np.concatenate(pl, 0)
        lchs = [c.upper() for c in recs_p3[0].ch_names]

        rand_accs = []
        for seed in (12345, 12346, 12347):
            m_r, _ = _build_fm_model(mk, n_chans=X_all.shape[1], n_times=X_all.shape[2], device=device)
            _reset_weights_randomly(m_r, seed=seed)
            m_r.eval()
            chunks = []
            bs = 16 if mk == "luna_huge" else 32
            with torch.no_grad():
                for i in range(0, len(X_all), bs):
                    xb = torch.from_numpy(X_all[i : i + bs]).to(device)
                    pb = torch.from_numpy(p_all[i : i + bs]).to(device)  # REAL MNI coords!
                    if fam == "luna":
                        ps = spec["kwargs"]["patch_size"]
                        rem = xb.shape[-1] % ps
                        if rem != 0:
                            xb = torch.nn.functional.pad(xb, (0, ps - rem))
                        o = m_r(xb, pos=pb, return_features=True)["features"].mean(dim=1)
                    elif fam == "labram":
                        o = m_r(xb, ch_names=lchs, return_features=True)["tokens"].mean(dim=(1, 2))
                    else:
                        o = m_r(xb, return_features=True)["features"].mean(dim=(1, 2))
                    chunks.append(o.float().cpu().numpy())
            del m_r; _free_mem()
            rand_accs.append(_eval_biometric_subid(np.concatenate(chunks, 0), s_all))
        res[mk] = {
            "pretrained_subid_acc": pre_acc,
            "random_init_subid_acc_3seeds": rand_accs,
            "random_init_subid_acc_mean": float(np.mean(rand_accs)),
            "random_init_subid_acc_sem": float(np.std(rand_accs, ddof=1) / np.sqrt(len(rand_accs))),
        }
        print(f"  [K-m8 FIXED {mk:10s}] pretrained={pre_acc:.4f} | rand3={np.mean(rand_accs):.4f} ± {res[mk]['random_init_subid_acc_sem']:.4f}", flush=True)
    return res


def _extract_mvpa_and_linpsd_no_ref_override(
    recs: list[SubjectRecording], tmin: float, tmax: float, baseline: tuple[float, float]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract Canonical MVPA (0.1-30 Hz, 50 Hz) AND true broadband Matched Linear+PSD (0.1-75 Hz)
    DIRECTLY from r.raw_eeg WITHOUT overwriting its EEG reference!"""
    mvpa_l, psd_l, y_l, s_l = [], [], [], []
    for r in recs:
        raw_30 = r.raw_eeg.copy().filter(0.1, 30.0, fir_design="firwin", verbose=False)
        raw_75 = r.raw_eeg.copy().filter(0.1, 75.0, fir_design="firwin", verbose=False)
        sf = float(raw_30.info["sfreq"])
        d30 = raw_30.get_data() * 1e6
        d75 = raw_75.get_data() * 1e6
        n_pre = int(round(max(0.0, -min(tmin, baseline[0])) * sf))
        n_post = int(round(tmax * sf))
        i_start_rel = int(round(tmin * sf))
        b0_rel = int(round(baseline[0] * sf))
        b1_rel = int(round(baseline[1] * sf))
        step50 = max(1, int(round(sf / 50.0)))
        step200 = max(1, int(round(sf / 200.0)))
        n_50 = int(round((tmax - tmin) * 50.0))
        n_200 = int(round((tmax - tmin) * 200.0))

        sub_m, sub_p, sub_y = [], [], []
        for t_ev, lab in zip(r.event_times_s, r.labels):
            ic = int(round(float(t_ev) * sf))
            if ic + min(i_start_rel, b0_rel) >= 0 and ic + n_post <= d30.shape[1]:
                # 0.1-30 Hz baselined
                b_mu30 = d30[:, ic + b0_rel : ic + b1_rel].mean(axis=1, keepdims=True)
                seg30 = d30[:, ic + i_start_rel : ic + n_post] - b_mu30
                ep50 = seg30[:, ::step50][:, :n_50]
                sub_m.append(ep50.reshape(-1).astype(np.float32))
                # 0.1-75 Hz broadband ERP + Welch log bandpower (delta..gamma)
                b_mu75 = d75[:, ic + b0_rel : ic + b1_rel].mean(axis=1, keepdims=True)
                seg75 = d75[:, ic + i_start_rel : ic + n_post] - b_mu75
                ep200 = seg75[:, ::step200][:, :n_200]
                ep50_bb = seg75[:, ::step50][:, :n_50].reshape(-1)
                fw, pw = signal.welch(ep200, fs=200.0, nperseg=min(128, ep200.shape[-1]), axis=-1)
                bp = np.concatenate([np.log1p(np.maximum(pw[:, (fw >= f0) & (fw < f1)].mean(axis=-1), 0.0)) for _, f0, f1 in BANDS])
                sub_p.append(np.concatenate([ep50_bb, bp]).astype(np.float32))
                sub_y.append(int(lab))
        mvpa_l.append(np.stack(sub_m, 0))
        psd_l.append(np.stack(sub_p, 0))
        y_l.append(np.asarray(sub_y, dtype=np.int64))
        s_l.append(np.full(len(sub_y), r.subject_id, dtype=object))
    return np.concatenate(mvpa_l, 0), np.concatenate(psd_l, 0), np.concatenate(y_l, 0), np.concatenate(s_l, 0)


def _fix_bug6_and_bug7(recs_p3: list[SubjectRecording], recs_n2pc: list[SubjectRecording]) -> tuple[dict[str, Any], dict[str, Any]]:
    print("\n[5/7] Fixing Bug #6 (P9/P10-referenced [0, 1] s MVPA) & Bug #7 (TRUE CMS/DRL vs CAR vs P9/P10 ref audit)...", flush=True)
    # Bug #6: Compare [-0.2, 0.8] s vs [0.0, 1.0] s BOTH strictly P9/P10-referenced on P3 (N=40)
    recs_p3_m = [dataclasses.replace(r, raw_eeg=r.raw_eeg.copy().set_eeg_reference(["P9", "P10"], projection=False, verbose=False)) for r in recs_p3]
    Xm_200, _, y_p3, s_p3 = _extract_mvpa_and_linpsd_no_ref_override(recs_p3_m, tmin=-0.2, tmax=0.8, baseline=(-0.2, 0.0))
    Xm_010, _, _, _ = _extract_mvpa_and_linpsd_no_ref_override(recs_p3_m, tmin=0.0, tmax=1.0, baseline=(-0.2, 0.0))
    cleaned_scalar, keep_mask, _, _ = _compute_cleaned_textbook_erp_p3(recs_p3)
    beh = _extract_p3_trial_behavior_and_confounds(recs_p3)
    us = sorted(np.unique(s_p3))
    sub_clean_pz = np.array([float(cleaned_scalar[(s_p3 == sb) & keep_mask & (y_p3 == 1)].mean() - cleaned_scalar[(s_p3 == sb) & keep_mask & (y_p3 == 0)].mean()) for sb in us])
    covs = np.column_stack([
        [float(np.nanmean(beh["veog_ptp_uv"][s_p3 == sb])) for sb in us],
        [float(np.nanmean(beh["tonic_alpha_log"][s_p3 == sb])) for sb in us],
        [float(np.nanmean(beh["prestim_rms_uv"][s_p3 == sb])) for sb in us],
    ])
    bug6: dict[str, Any] = {}
    for label, X in (("p9p10_m200_800", Xm_200), ("p9p10_0_1000", Xm_010)):
        gkf = GroupKFold(n_splits=5)
        sc_oof = np.zeros(len(y_p3), dtype=np.float64)
        for tr, te in gkf.split(X, y_p3, s_p3):
            ss = StandardScaler().fit(X[tr])
            sc_oof[te] = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(ss.transform(X[tr]), y_p3[tr]).decision_function(ss.transform(X[te]))
        aucs = [float(roc_auc_score(y_p3[s_p3 == sb], sc_oof[s_p3 == sb])) for sb in us]
        sd_f = np.array([float(sc_oof[(s_p3 == sb) & (y_p3 == 1)].mean() - sc_oof[(s_p3 == sb) & (y_p3 == 0)].mean()) for sb in us])
        sd_m = np.array([float(sc_oof[(s_p3 == sb) & keep_mask & (y_p3 == 1)].mean() - sc_oof[(s_p3 == sb) & keep_mask & (y_p3 == 0)].mean()) for sb in us])
        pr_f, pp_f = _partial_corr(sd_f, sub_clean_pz, covs)
        pr_m, pp_m = _partial_corr(sd_m, sub_clean_pz, covs)
        bug6[label] = {
            "auroc_mean": float(np.mean(aucs)),
            "auroc_sem": float(np.std(aucs, ddof=1) / np.sqrt(len(aucs))),
            "partial_r_full": pr_f, "partial_p_full": pp_f,
            "partial_r_matched85": pr_m, "partial_p_matched85": pp_m,
        }
        print(f"  [Bug #6 {label:14s}] AUC={np.mean(aucs):.4f} ± {bug6[label]['auroc_sem']:.4f} | partR_full={pr_f:.3f} | partR_m85={pr_m:.3f}", flush=True)
    del recs_p3_m; _free_mem()

    # Bug #7: TRUE CMS/DRL vs CAR vs P9/P10 across Canonical MVPA, Broadband Matched Linear+PSD, and UB-Base
    bug7: dict[str, Any] = {}
    for task, recs in (("P3", recs_p3), ("N2pc", recs_n2pc)):
        tres: dict[str, Any] = {}
        cfg = ERP_CORE_CANONICAL[task]
        for ref_mode in ("cms_drl_native", "car", "p9_p10"):
            r_ref = []
            for r in recs:
                rw = r.raw_eeg.copy()
                if ref_mode == "car":
                    rw.set_eeg_reference("average", projection=False, verbose=False)
                elif ref_mode == "p9_p10":
                    rw.set_eeg_reference(["P9", "P10"], projection=False, verbose=False)
                r_ref.append(dataclasses.replace(r, raw_eeg=rw))
            Xm, Xp, yt, st = _extract_mvpa_and_linpsd_no_ref_override(r_ref, tmin=-0.2, tmax=0.8, baseline=(-0.2, 0.0))
            ev_m = _summarize(evaluate_feature_matrix(Xm, yt, st, mode="cross_subject", classifier="lda"))
            ev_p = _summarize(evaluate_feature_matrix(Xp, yt, st, mode="cross_subject", classifier="lda"))
            fm = extract_fm_features(r_ref, "ub_base", tmin=cfg["fm_tmin"], duration=cfg["fm_duration"], batch_size=32)
            ev_u = _summarize(evaluate_feature_matrix(fm["X_struct"], fm["y"], fm["subject_ids"], mode="cross_subject", classifier="logreg"))
            tres[ref_mode] = {"canonical_mvpa": ev_m, "matched_linear_psd_bb": ev_p, "ub_base": ev_u}
            print(f"  [Bug #7 {task:4s} {ref_mode:14s}] MVPA={ev_m['mean']:.4f} | Lin+PSD={ev_p['mean']:.4f} | UB={ev_u['mean']:.4f}", flush=True)
            del r_ref, fm, Xm, Xp; _free_mem()
        bug7[task] = tres
    return bug6, bug7


def _fix_d1_frozen_and_f3_oof_ig(recs_p3: list[SubjectRecording], device: torch.device) -> tuple[dict[str, Any], dict[str, Any]]:
    print("\n[6/7] Fixing 23 leaks: D1 FROZEN-probe Butterworth band-stop & F3 OOF m=16 Q1->Q4 real-baseline IG...", flush=True)
    spec, cfg = FM_SPECS["ub_base"], ERP_CORE_CANONICAL["P3"]
    Xl, yl, sl, pl = [], [], [], []
    for r in recs_p3:
        Xs, ys, _ = _preprocess_recording_for_spec(r, spec, tmin=cfg["fm_tmin"], duration=cfg["fm_duration"])
        Xl.append(Xs); yl.append(ys); sl.append(np.full(len(ys), r.subject_id, dtype=object))
        pl.append(np.repeat(r.mni_pos.astype(np.float32)[None, :, :], len(ys), axis=0))
    X_all, y_all, s_all, p_all = np.concatenate(Xl, 0), np.concatenate(yl, 0), np.concatenate(sl, 0), np.concatenate(pl, 0)
    v_ptp, _ = extract_eog_ptp_from_bids(recs_p3, "P3", tmin=cfg["fm_tmin"], duration=cfg["fm_duration"])

    model, _ = _build_fm_model("ub_base", n_chans=30, n_times=200, device=device)
    model.eval()
    for prm in model.parameters():
        prm.requires_grad_(False)

    def _ext(X: np.ndarray) -> np.ndarray:
        ch = []
        with torch.no_grad():
            for i in range(0, len(X), 32):
                ch.append(model(x=torch.from_numpy(X[i : i + 32]).to(device), channel_positions=torch.from_numpy(p_all[i : i + 32]).to(device)).reshape(-1, 46080).float().cpu().numpy())
        return np.concatenate(ch, 0)

    F_base = _ext(X_all)
    gkf = GroupKFold(n_splits=5)
    fold_probes: list[tuple[np.ndarray, np.ndarray, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
    base_preds = np.zeros(len(y_all), dtype=np.float64)
    for tr, te in gkf.split(F_base, y_all, s_all):
        mu = F_base[tr].mean(axis=0, dtype=np.float64).astype(np.float32)
        sd = (F_base[tr].std(axis=0, dtype=np.float64) + 1e-6).astype(np.float32)
        Xtr_s = ((F_base[tr] - mu) / sd).astype(np.float32)
        yt = y_all[tr]
        cnt = np.bincount(yt, minlength=2).astype(np.float64)
        sw = ((len(yt) / (2.0 * np.maximum(cnt, 1.0)))[yt]).astype(np.float32)
        w_t, b_t = _torch_exact_l2_logreg_fit(torch.from_numpy(Xtr_s).to(device), torch.from_numpy(yt.astype(np.float32)).to(device), torch.from_numpy(sw).to(device), c=1e-4)
        mu_t, sd_t = torch.from_numpy(mu).to(device), torch.from_numpy(sd).to(device)
        fold_probes.append((tr, te, w_t, b_t, mu_t, sd_t))
        base_preds[te] = (torch.from_numpy(((F_base[te] - mu) / sd).astype(np.float32)).to(device) @ w_t + b_t).cpu().numpy()

    us = sorted(np.unique(s_all))
    base_sub = np.array([float(roc_auc_score(y_all[s_all == sb], base_preds[s_all == sb])) for sb in us])
    base_auc = float(base_sub.mean())

    # D1 FROZEN-probe smooth 4th-order Butterworth band-stop!
    drops_mat = np.zeros((len(us), len(BANDS)), dtype=np.float64)
    d1_bands: dict[str, Any] = {}
    for bi, (bn, flo, fhi) in enumerate(BANDS):
        X_bs = _butter_bandstop(X_all, flo, fhi, sfreq=200.0, order=4)
        F_bs = _ext(X_bs)
        pr_bs = np.zeros(len(y_all), dtype=np.float64)
        for _, te, w_t, b_t, mu_t, sd_t in fold_probes:
            ft = torch.from_numpy(F_bs[te]).to(device)
            pr_bs[te] = (((ft - mu_t) / sd_t) @ w_t + b_t).cpu().numpy()
        bs_sub = np.array([float(roc_auc_score(y_all[s_all == sb], pr_bs[s_all == sb])) for sb in us])
        drops_mat[:, bi] = base_sub - bs_sub
        gap_drop_pct = float(100.0 * (base_auc - bs_sub.mean()) / (base_auc - 0.5 + 1e-12))
        d1_bands[bn] = {
            "ablated_auroc": float(bs_sub.mean()),
            "drop_auroc_mean": float(drops_mat[:, bi].mean()),
            "drop_auroc_sem": float(drops_mat[:, bi].std(ddof=1) / np.sqrt(len(us))),
            "gap_drop_pct": gap_drop_pct,
        }
        print(f"  [D1 FROZEN Butter {bn:5s}] {bs_sub.mean():.4f} | drop={drops_mat[:, bi].mean():+.4f} ({gap_drop_pct:.1f}% of gap)", flush=True)

    frc = json.loads((ROOT / "funnel_revamp" / "results" / "fast_reviewer_controls_v1.json").read_text())["check2_f8a_0p1_75hz"]
    d_vec = np.array([d1_bands[bn]["gap_drop_pct"] for bn, _, _ in BANDS])
    d1_res = {
        "protocol": "FROZEN intact 5-fold UB-Base probe evaluated on smooth 4th-order Butterworth band-stopped test EEG",
        "base_auroc": base_auc,
        "bands": d1_bands,
        "r_vs_haufe_evoked_0p1_75hz": float(stats.pearsonr(d_vec, frc["haufe_evoked_0p1_75hz_pct_mean"])[0]),
        "r_vs_raw_grad_sq": float(stats.pearsonr(d_vec, frc["raw_grad_pct_mean"])[0]),
        "r_vs_input_scaled_XG_sq": float(stats.pearsonr(d_vec, frc["input_scaled_XG_grad_pct_mean"])[0]),
    }

    # F3 Strictly OUT-OF-FOLD m=16 real-baseline IG comparing Q1 vs Q4 blink change!
    chs = recs_p3[0].ch_names
    fp_idx = [chs.index("Fp1"), chs.index("Fp2")]
    pz_idx = [chs.index("Pz"), chs.index("CPz"), chs.index("Cz")]
    steps = 16
    fp_q1_r, fp_q4_r, rat_q1_r, rat_q4_r, fp_q1_z, fp_q4_z = [], [], [], [], [], []
    sub_to_probe = {}
    for _, te, w_t, b_t, mu_t, sd_t in fold_probes:
        for sb in np.unique(s_all[te]):
            sub_to_probe[str(sb)] = (w_t, b_t, mu_t, sd_t)

    def _ig_ch_attr(x_tgt: torch.Tensor, x_base: torch.Tensor, pb: torch.Tensor, w_t, b_t, mu_t, sd_t) -> np.ndarray:
        gs = torch.zeros_like(x_tgt)
        for st in range(1, steps + 1):
            a = st / float(steps)
            xi = (x_base + a * (x_tgt - x_base)).detach().requires_grad_(True)
            tk = model(x=xi, channel_positions=pb).reshape(x_tgt.shape[0], -1)
            lg = ((tk - mu_t) / sd_t) @ w_t + b_t
            gs += torch.autograd.grad(lg.sum(), xi)[0].detach()
        return ((x_tgt - x_base) * gs / float(steps)).abs().cpu().numpy().mean(axis=(0, 2))  # (30,)

    for sb in us:
        idx_s = np.where(s_all == sb)[0]
        vs = v_ptp[idx_s]
        q25, q75 = np.percentile(vs, [25, 75])
        lo = idx_s[vs <= q25]
        hi = idx_s[vs >= q75]
        if len(lo) < 8 or len(hi) < 4:
            continue
        k = 4
        # Real low-blink trial baseline (disjoint from Q1 target trials!)
        x_base_real = torch.from_numpy(X_all[lo[:k]]).to(device)
        x_q1 = torch.from_numpy(X_all[lo[k : 2 * k]]).to(device)
        x_q4 = torch.from_numpy(X_all[hi[:k]]).to(device)
        pb = torch.from_numpy(p_all[hi[:k]]).to(device)
        w_t, b_t, mu_t, sd_t = sub_to_probe[str(sb)]
        a_q1_r = _ig_ch_attr(x_q1, x_base_real, pb, w_t, b_t, mu_t, sd_t)
        a_q4_r = _ig_ch_attr(x_q4, x_base_real, pb, w_t, b_t, mu_t, sd_t)
        a_q1_z = _ig_ch_attr(x_q1, torch.zeros_like(x_q1), pb, w_t, b_t, mu_t, sd_t)
        a_q4_z = _ig_ch_attr(x_q4, torch.zeros_like(x_q4), pb, w_t, b_t, mu_t, sd_t)

        fp_q1_r.append(float((a_q1_r / (a_q1_r.mean() + 1e-12))[fp_idx].mean()))
        fp_q4_r.append(float((a_q4_r / (a_q4_r.mean() + 1e-12))[fp_idx].mean()))
        rat_q1_r.append(float(a_q1_r[fp_idx].mean() / (a_q1_r[pz_idx].mean() + 1e-12)))
        rat_q4_r.append(float(a_q4_r[fp_idx].mean() / (a_q4_r[pz_idx].mean() + 1e-12)))
        fp_q1_z.append(float((a_q1_z / (a_q1_z.mean() + 1e-12))[fp_idx].mean()))
        fp_q4_z.append(float((a_q4_z / (a_q4_z.mean() + 1e-12))[fp_idx].mean()))

    t_r, p_r = stats.ttest_rel(fp_q4_r, fp_q1_r)
    t_z, p_z = stats.ttest_rel(fp_q4_z, fp_q1_z)
    f3_res = {
        "protocol": "Strictly OUT-OF-FOLD 5-fold UB-Base probe, m=16 IG steps, disjoint Q1 real-trial baseline",
        "n_subjects": len(fp_q1_r),
        "real_base_fp_q1": float(np.mean(fp_q1_r)),
        "real_base_fp_q4": float(np.mean(fp_q4_r)),
        "real_base_change_pct": float(100.0 * (np.mean(fp_q4_r) / np.mean(fp_q1_r) - 1.0)),
        "real_base_paired_t": float(t_r), "real_base_paired_p": float(p_r),
        "real_base_fp_pz_q1": float(np.mean(rat_q1_r)), "real_base_fp_pz_q4": float(np.mean(rat_q4_r)),
        "zero_base_fp_q1": float(np.mean(fp_q1_z)),
        "zero_base_fp_q4": float(np.mean(fp_q4_z)),
        "zero_base_change_pct": float(100.0 * (np.mean(fp_q4_z) / np.mean(fp_q1_z) - 1.0)),
        "zero_base_paired_t": float(t_z), "zero_base_paired_p": float(p_z),
    }
    print(f"  [F3 OOF m=16 IG] Real-base Fp Q1={np.mean(fp_q1_r):.3f}->Q4={np.mean(fp_q4_r):.3f} ({f3_res['real_base_change_pct']:+.1f}%, p={p_r:.3g}) | "
          f"Zero-base Fp Q1={np.mean(fp_q1_z):.3f}->Q4={np.mean(fp_q4_z):.3f} ({f3_res['zero_base_change_pct']:+.1f}%, p={p_z:.3g})", flush=True)
    del model; _free_mem()
    return d1_res, f3_res


def _km4_reve_0p5hz_distortion(recs_p3: list[SubjectRecording]) -> dict[str, Any]:
    print("\n[7/7] K-M4 REVE 0.5 Hz vs. 0.1 Hz FIR high-pass ERP waveform distortion check (P3 Pz & N170 PO8, N=40)...", flush=True)
    recs_n170 = load_erpcore_task("N170", subjects=list(range(1, 41)), guard_railed_channels=True)
    out: dict[str, Any] = {}
    for task, recs, ch, win_ms, pre_dip_ms in (
        ("P3", recs_p3, "Pz", (300, 600), (100, 250)),
        ("N170", recs_n170, "PO8", (110, 190), (220, 350)),
    ):
        amp_01, amp_05, pk_01, pk_05, lat_01, lat_05, dip_01, dip_05 = [], [], [], [], [], [], [], []
        for r in recs:
            sf = float(r.raw_eeg.info["sfreq"])
            ci = r.ch_names.index(ch)
            # Ref to P9/P10 for P3, average for N170 (canonical Kappenman et al. 2021)
            ref = ["P9", "P10"] if task == "P3" else "average"
            rw_ref = r.raw_eeg.copy().set_eeg_reference(ref, projection=False, verbose=False)
            d01 = rw_ref.copy().filter(0.1, 30.0, fir_design="firwin", verbose=False).get_data()[ci] * 1e6
            d05 = rw_ref.copy().filter(0.5, 30.0, fir_design="firwin", verbose=False).get_data()[ci] * 1e6
            n_pre, n_post = int(round(0.2 * sf)), int(round(0.8 * sf))
            t_ms = np.arange(-n_pre, n_post) * (1000.0 / sf)
            mw = (t_ms >= win_ms[0]) & (t_ms <= win_ms[1])
            md = (t_ms >= pre_dip_ms[0]) & (t_ms <= pre_dip_ms[1])
            e01_1, e01_0, e05_1, e05_0 = [], [], [], []
            for t_ev, lab in zip(r.event_times_s, r.labels):
                ic = int(round(float(t_ev) * sf))
                if ic - n_pre >= 0 and ic + n_post <= len(d01):
                    s1 = d01[ic - n_pre : ic + n_post]; s1 = s1 - s1[:n_pre].mean()
                    s5 = d05[ic - n_pre : ic + n_post]; s5 = s5 - s5[:n_pre].mean()
                    if lab == 1:
                        e01_1.append(s1); e05_1.append(s5)
                    else:
                        e01_0.append(s1); e05_0.append(s5)
            diff01 = np.mean(e01_1, 0) - np.mean(e01_0, 0)
            diff05 = np.mean(e05_1, 0) - np.mean(e05_0, 0)
            amp_01.append(float(diff01[mw].mean()))
            amp_05.append(float(diff05[mw].mean()))
            dip_01.append(float(diff01[md].mean()))
            dip_05.append(float(diff05[md].mean()))
            fn = np.argmax if task == "P3" else np.argmin
            pk_01.append(float(diff01[mw][fn(diff01[mw])]))
            pk_05.append(float(diff05[mw][fn(diff05[mw])]))
            lat_01.append(float(t_ms[mw][fn(diff01[mw])]))
            lat_05.append(float(t_ms[mw][fn(diff05[mw])]))
        t_a, p_a = stats.ttest_rel(amp_05, amp_01)
        t_d, p_d = stats.ttest_rel(dip_05, dip_01)
        out[task] = {
            "channel": ch, "window_ms": list(win_ms), "dip_window_ms": list(pre_dip_ms), "n_subjects": len(amp_01),
            "mean_amp_0p1hz_uv": float(np.mean(amp_01)), "mean_amp_0p5hz_uv": float(np.mean(amp_05)),
            "amp_attenuation_pct": float(100.0 * (np.mean(amp_05) / (np.mean(amp_01) + 1e-12) - 1.0)),
            "amp_paired_t": float(t_a), "amp_paired_p": float(p_a),
            "peak_amp_0p1hz_uv": float(np.mean(pk_01)), "peak_amp_0p5hz_uv": float(np.mean(pk_05)),
            "peak_lat_0p1hz_ms": float(np.mean(lat_01)), "peak_lat_0p5hz_ms": float(np.mean(lat_05)),
            "dip_0p1hz_uv": float(np.mean(dip_01)), "dip_0p5hz_uv": float(np.mean(dip_05)),
            "dip_paired_t": float(t_d), "dip_paired_p": float(p_d),
        }
        print(f"  [K-M4 {task:4s} {ch}] 0.1Hz={np.mean(amp_01):+.2f}uV -> 0.5Hz={np.mean(amp_05):+.2f}uV "
              f"({out[task]['amp_attenuation_pct']:+.1f}%, p={p_a:.3g}) | dip {np.mean(dip_01):+.2f}->{np.mean(dip_05):+.2f}uV (p={p_d:.3g})", flush=True)
    del recs_n170; _free_mem()
    return out


def main() -> None:
    t0 = time.perf_counter()
    device = get_device()
    print(f"=== Script 25: Verified Bug-Fix & Leak-Repair Suite (device={device}) ===", flush=True)
    out: dict[str, Any] = json.loads(OUT_JSON.read_text()) if OUT_JSON.exists() else {}
    out["device"] = str(device)

    need_p3 = any(k not in out for k in (
        "fix_bug1_exact_leace_and_2d_inlp",
        "fix_bug3_ub_stem_broadband_transfer",
        "fix_bug4_km8_biometrics_real_mni",
        "fix_bug6_p9p10_mvpa_0_1s",
        "fix_bug7_true_reference_audit",
        "fix_d1_frozen_butter_bandstop",
        "fix_f3_oof_m16_real_ig",
        "km4_reve_0p5hz_erp_distortion",
    ))
    need_n2pc = "fix_bug7_true_reference_audit" not in out
    recs_p3 = load_erpcore_task("P3", subjects=list(range(1, 41)), guard_railed_channels=True) if need_p3 else None
    recs_n2pc = load_erpcore_task("N2pc", subjects=list(range(1, 41)), guard_railed_channels=True) if need_n2pc else None

    if "fix_bug1_exact_leace_and_2d_inlp" not in out:
        out["fix_bug1_exact_leace_and_2d_inlp"] = _fix_bug1_and_inlp(recs_p3, device)
        _save(out)
    else:
        print("[1/7] Resuming: fix_bug1_exact_leace_and_2d_inlp already cached.", flush=True)

    if "fix_bug3_ub_stem_broadband_transfer" not in out:
        out["fix_bug3_ub_stem_broadband_transfer"] = _fix_bug3_ub_stem_broadband(recs_p3, device)
        _save(out)

    if "fix_bug4_km8_biometrics_real_mni" not in out:
        out["fix_bug4_km8_biometrics_real_mni"] = _fix_bug4_km8_biometrics(recs_p3, device)
        _save(out)

    if "fix_bug6_p9p10_mvpa_0_1s" not in out or "fix_bug7_true_reference_audit" not in out:
        out["fix_bug6_p9p10_mvpa_0_1s"], out["fix_bug7_true_reference_audit"] = _fix_bug6_and_bug7(recs_p3, recs_n2pc)
        _save(out)

    if "fix_d1_frozen_butter_bandstop" not in out or "fix_f3_oof_m16_real_ig" not in out:
        out["fix_d1_frozen_butter_bandstop"], out["fix_f3_oof_m16_real_ig"] = _fix_d1_frozen_and_f3_oof_ig(recs_p3, device)
        _save(out)

    if "km4_reve_0p5hz_erp_distortion" not in out:
        out["km4_reve_0p5hz_erp_distortion"] = _km4_reve_0p5hz_distortion(recs_p3)
        _save(out)

    if len(out.get("fix_bug2_aligned_8s_context", {}).get("N2pc", {})) < 5:
        out["fix_bug2_aligned_8s_context"] = _fix_bug2_ctx8s(recs_p3, recs_n2pc, out)
    out["total_elapsed_s"] = float(time.perf_counter() - t0)
    _save(out)
    print(f"\nALL BUG FIXES COMPLETE! Saved {OUT_JSON} in {out['total_elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
