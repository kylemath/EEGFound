"""Compute Full N = 40 Individual-Subject 3-Domain Inverse-ICA / Haufe Projections
and Quantitative Per-Subject Analysis for Figure F7 (Stage 4B).

Imports the exact railed-channel guard, 5-fold GroupKFold split, Universal-Brain
out-of-fold P300 linear probe, zero-peek Matryoshka SAE (D = 2048, seeds 42..46),
and Morlet wavelet TFR pipeline from `07_run_n40_5fold_whitebox_and_zero_overlap.py`
so that grand averages reproduce `n40_5fold_whitebox_arrays_v1.npz` faithfully while
retaining all N = 40 individual participant 3-domain arrays:
  - Time domain (30-ch & primary channels Pz / Fp1 / Oz, -200..1000 ms, uV/SD)
  - Time-frequency domain (Morlet ERSP at Pz / Fp1 / Oz, 2..56 Hz, -200..1000 ms, dB/SD)
  - Scalp topographies (30-ch Evoked 300-600 ms for P300, Evoked 0-1000 ms for Blink,
    and Induced 8-13 Hz bandpower for Posterior Alpha)

Outputs:
  - funnel_revamp/results/fig7_per_subject_arrays_v1.npz
  - funnel_revamp/results/fig7_per_subject_analysis_v1.json
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

import mne
import numpy as np
import torch
from scipy import signal, stats
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parent.parent
REVAMP = ROOT / "funnel_revamp"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Dynamically import exact helper functions from 07_run_n40_5fold_whitebox_and_zero_overlap.py
_spec07 = importlib.util.spec_from_file_location(
    "wb07", str(REVAMP / "07_run_n40_5fold_whitebox_and_zero_overlap.py")
)
assert _spec07 is not None and _spec07.loader is not None
wb07 = importlib.util.module_from_spec(_spec07)
_spec07.loader.exec_module(wb07)

from benchmark.eeg_data import load_erpcore_task
from benchmark.foundation_models import (
    FM_SPECS,
    _build_fm_model,
    _preprocess_recording_for_spec,
    get_device,
)
from benchmark.run_psychophysiology_expansion import _extract_p3_trial_behavior_and_confounds
from mech_interp._mi_utils import extract_eog_ptp_from_bids, within_subject_demean

mne.set_log_level("ERROR")

RES_DIR = REVAMP / "results"
OUT_NPZ = RES_DIR / "fig7_per_subject_arrays_v1.npz"
OUT_JSON = RES_DIR / "fig7_per_subject_analysis_v1.json"
REF_NPZ = RES_DIR / "n40_5fold_whitebox_arrays_v1.npz"
REF_JSON = RES_DIR / "n40_5fold_whitebox_v1.json"

PRIMARY_CHANNELS = ["Pz", "Fp1", "Oz"]


def _sem(x: np.ndarray) -> float:
    arr = np.asarray(x, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if len(arr) <= 1:
        return 0.0
    return float(np.std(arr, ddof=1) / math.sqrt(len(arr)))


def _loso_cosine(mat: np.ndarray) -> np.ndarray:
    """Leave-one-subject-out cosine similarity for shape (N, D)."""
    n = mat.shape[0]
    flat = mat.reshape(n, -1).astype(np.float64)
    out = np.zeros(n, dtype=np.float64)
    total = flat.sum(axis=0)
    for i in range(n):
        other = (total - flat[i]) / max(n - 1, 1)
        denom = float(np.linalg.norm(flat[i]) * np.linalg.norm(other))
        out[i] = float(np.dot(flat[i], other) / denom) if denom > 1e-12 else 0.0
    return out


def _summary_dist(vals: np.ndarray, test_zero: bool = True, pos_dir: str = "gt") -> dict[str, Any]:
    v = np.asarray(vals, dtype=np.float64)
    fin = v[np.isfinite(v)]
    n = len(fin)
    q25, med, q75 = np.percentile(fin, [25.0, 50.0, 75.0])
    out: dict[str, Any] = {
        "n": int(n),
        "mean": float(fin.mean()),
        "sd": float(np.std(fin, ddof=1)) if n > 1 else 0.0,
        "sem": _sem(fin),
        "median": float(med),
        "q25": float(q25),
        "q75": float(q75),
        "iqr": float(q75 - q25),
        "min": float(fin.min()),
        "max": float(fin.max()),
    }
    if test_zero and n > 1:
        t_res = stats.ttest_1samp(fin, 0.0)
        try:
            w_res = stats.wilcoxon(fin)
            wp = float(w_res.pvalue)
        except Exception:
            wp = 1.0
        n_pos = int(np.sum(fin > 0.0)) if pos_dir == "gt" else int(np.sum(fin < 0.0))
        bp = float(stats.binomtest(n_pos, n, 0.5, alternative="two-sided").pvalue)
        dz = float(fin.mean() / (np.std(fin, ddof=1) + 1e-12))
        out.update(
            {
                "n_consistent": n_pos,
                "consistent_pct": float(100.0 * n_pos / n),
                "t_vs_zero": float(t_res.statistic),
                "p_t_vs_zero": float(t_res.pvalue),
                "p_wilcoxon_vs_zero": wp,
                "p_binom": bp,
                "cohens_dz": dz,
            }
        )
    return out


def main() -> None:
    t0 = time.time()
    print("=" * 78)
    print("COMPUTING INDIVIDUAL-SUBJECT (N = 40) 3-DOMAIN PROJECTIONS FOR FIGURE F7")
    print("=" * 78, flush=True)

    device = get_device()
    print(f"Using device: {device}", flush=True)

    # 1. Load P3 N = 40 with exact railed-channel spherical-spline guard
    recs_p3 = load_erpcore_task("P3")
    recs_p3, railed_interp = wb07.guard_recordings(recs_p3, threshold_uv=500.0)
    print(f"Loaded P3 N={len(recs_p3)}; railed channels interpolated: {railed_interp}", flush=True)

    ch_names = list(recs_p3[0].ch_names)
    prim_ch_idx = [ch_names.index(c) for c in PRIMARY_CHANNELS]
    sfreq = 200.0
    freqs = np.linspace(2.0, 56.0, 55)
    n_cycles = np.clip(freqs * 0.35, 2.0, 8.0)
    times_erp_ms = (np.arange(240) / sfreq - 0.2) * 1000.0
    times_fm_ms = (np.arange(200) / sfreq) * 1000.0
    bl_mask_240 = times_erp_ms < 0.0
    bl_mask_tfr = (times_erp_ms >= -180.0) & (times_erp_ms <= -40.0)

    # 2. Extract trial behavior, VEOG, canonical ERP, broadband bandpowers, and UB inputs
    print("[Step 1/5] Extracting behavior, VEOG, aligned ERP, broadband bandpowers & UB inputs...", flush=True)
    beh = _extract_p3_trial_behavior_and_confounds(recs_p3)
    veog_bids, _ = extract_eog_ptp_from_bids(recs_p3, task="P3", tmin=0.0, duration=1.0)
    alpha_all = beh["tonic_alpha_log"].astype(np.float64)

    erp_full_l, bb_01_l, ub_x_l, pos_ub_l, y_l, sub_l = [], [], [], [], [], []
    for r in recs_p3:
        raw_ref = r.raw_eeg.copy().resample(sfreq, verbose=False)
        raw_ref.set_eeg_reference(["P9", "P10"], projection=False, verbose=False)

        raw_30 = raw_ref.copy().filter(0.1, 30.0, verbose=False)
        ep_erp = wb07._extract_aligned_epochs(raw_30, r.event_times_s, tmin=-0.2, duration=1.2, sfreq=sfreq) * 1e6
        ep_erp -= ep_erp[:, :, bl_mask_240].mean(axis=-1, keepdims=True)
        erp_full_l.append(ep_erp)

        raw_bb = raw_ref.copy().filter(0.1, 75.0, verbose=False)
        ep_bb_01 = wb07._extract_aligned_epochs(raw_bb, r.event_times_s, tmin=0.0, duration=1.0, sfreq=sfreq) * 1e6
        bb_01_l.append(ep_bb_01)

        X_ub, ys, _ = _preprocess_recording_for_spec(r, FM_SPECS["ub_base"], tmin=0.0, duration=1.0)
        ub_x_l.append(X_ub)
        pos_u = r.mni_pos.astype(np.float32)
        pos_ub_l.append(np.repeat(pos_u[None, :, :], len(ys), axis=0))
        y_l.append(ys)
        sub_l.append(np.full(len(ys), r.subject_id, dtype=object))

    erp_full_all = np.concatenate(erp_full_l, 0).astype(np.float32)
    erp_01_all = erp_full_all[:, :, 40:240]
    bb_01_all = np.concatenate(bb_01_l, 0).astype(np.float32)
    X_ub_all = np.concatenate(ub_x_l, 0).astype(np.float32)
    pos_ub_all = np.concatenate(pos_ub_l, 0).astype(np.float32)
    y_all = np.concatenate(y_l, 0).astype(np.int64)
    s_all = np.concatenate(sub_l, 0)
    n_total = len(y_all)
    del erp_full_l, bb_01_l, ub_x_l, pos_ub_l
    wb07.free_memory()

    bp_mean_all, _ = wb07._compute_bandpower_features_30ch(bb_01_all, sfreq=sfreq)
    del bb_01_all
    wb07.free_memory()

    pz_idx = ch_names.index("Pz")
    fp1_idx = ch_names.index("Fp1")
    fp2_idx = ch_names.index("Fp2")
    oz_idx = ch_names.index("Oz")
    win_p3_01 = (times_fm_ms >= 300.0) & (times_fm_ms <= 600.0)
    pz_p300_all = erp_01_all[:, pz_idx, :][:, win_p3_01].mean(axis=1)

    gkf = GroupKFold(n_splits=5)
    folds = list(gkf.split(erp_01_all, y_all, groups=s_all))

    # Map each subject to its test fold (1..5)
    sub_to_fold: dict[str, int] = {}
    for fi, (_, te_idx) in enumerate(folds):
        for sb in np.unique(s_all[te_idx]):
            sub_to_fold[str(sb)] = fi + 1

    # 3. Extract Universal-Brain tokens once
    print("[Step 2/5] Extracting frozen Universal-Brain tokens (8,000 trials)...", flush=True)
    ub, _ = _build_fm_model("ub_base", n_chans=30, n_times=200, device=device)
    ub.eval()
    for p in ub.parameters():
        p.requires_grad_(False)

    ub_toks = np.zeros((n_total, 60, 768), dtype=np.float32)
    with torch.no_grad():
        for i in range(0, n_total, 32):
            xb = torch.from_numpy(X_ub_all[i : i + 32]).to(device)
            pb = torch.from_numpy(pos_ub_all[i : i + 32]).to(device)
            ub_toks[i : i + 32] = ub(x=xb, channel_positions=pb).float().cpu().numpy()
    del ub, X_ub_all, pos_ub_all
    wb07.free_memory()

    # 4. Run exact 5-fold out-of-fold decision probe & Matryoshka SAE (with fold checkpointing)
    print("[Step 3/5] Running 5-fold out-of-fold P300 probe & zero-peek Matryoshka SAE...", flush=True)
    ckpt_path = RES_DIR / ".tmp_fig7_per_subject_folds.npz"
    ub_flat = ub_toks.reshape(n_total, -1)
    oof_ub_z = np.zeros(n_total, dtype=np.float32)
    oof_sae_blink_z = np.zeros(n_total, dtype=np.float32)
    oof_sae_alpha_z = np.zeros(n_total, dtype=np.float32)
    sae_per_sub_r2: dict[str, float] = {}
    sae_per_sub_l0: dict[str, float] = {}
    done_folds: set[int] = set()
    if ckpt_path.exists():
        ck = np.load(ckpt_path, allow_pickle=True)
        oof_ub_z = ck["oof_ub_z"].copy()
        oof_sae_blink_z = ck["oof_sae_blink_z"].copy()
        oof_sae_alpha_z = ck["oof_sae_alpha_z"].copy()
        sae_per_sub_r2 = json.loads(str(ck["sae_per_sub_r2_json"]))
        sae_per_sub_l0 = json.loads(str(ck["sae_per_sub_l0_json"]))
        done_folds = set(int(x) for x in ck["done_folds"])
        print(f"  Resuming from fold checkpoint: done_folds={sorted(done_folds)}", flush=True)

    for fi, (tr_idx, te_idx) in enumerate(folds):
        if fi in done_folds:
            print(f"  [Fold {fi + 1}/5] Loaded from checkpoint.", flush=True)
            continue
        f_t0 = time.time()
        w_u, b_u, mu_u, sd_u = wb07._fit_logreg_probe(ub_flat[tr_idx], y_all[tr_idx], c=0.01, device=device)
        oof_ub_z[te_idx] = wb07._apply_linear_probe(ub_flat[te_idx], w_u, b_u, mu_u, sd_u)

        sae, sae_st, Z_sae_tr, Z_sae_te = wb07._train_fold_matryoshka_sae(
            ub_toks[tr_idx], ub_toks[te_idx], s_all[te_idx], seed=42 + fi, device=device
        )
        sae_per_sub_r2.update(sae_st["per_sub_r2"])
        sae_per_sub_l0.update(sae_st["per_sub_l0"])

        tr_r_veog = wb07._vec_ws_corr(Z_sae_tr, veog_bids[tr_idx], s_all[tr_idx])
        tr_r_alpha = wb07._vec_ws_corr(Z_sae_tr, alpha_all[tr_idx], s_all[tr_idx])
        tr_fire = (Z_sae_tr > 0).mean(axis=0)
        eligible = tr_fire > 0.05

        veog_abs_score = np.where(eligible, np.abs(tr_r_veog), -1e9)
        idx_veog = int(np.argmax(veog_abs_score))
        sgn_veog = 1.0 if tr_r_veog[idx_veog] >= 0.0 else -1.0

        alp_mask = eligible & (np.abs(tr_r_veog) < 0.08)
        alp_abs_score = np.where(alp_mask, np.abs(tr_r_alpha), -1e9)
        idx_alpha = int(np.argmax(alp_abs_score))
        sgn_alpha = 1.0 if tr_r_alpha[idx_alpha] >= 0.0 else -1.0

        def _align_and_scale_fold(z_tr_1d: np.ndarray, z_te_1d: np.ndarray, sgn: float) -> np.ndarray:
            zt_tr = sgn * z_tr_1d.astype(np.float64)
            zt_te = sgn * z_te_1d.astype(np.float64)
            m_tr = float(zt_tr.mean())
            s_tr = float(zt_tr.std() + 1e-8)
            return ((zt_te - m_tr) / s_tr).astype(np.float32)

        oof_sae_blink_z[te_idx] = _align_and_scale_fold(Z_sae_tr[:, idx_veog], Z_sae_te[:, idx_veog], sgn_veog)
        oof_sae_alpha_z[te_idx] = _align_and_scale_fold(Z_sae_tr[:, idx_alpha], Z_sae_te[:, idx_alpha], sgn_alpha)

        done_folds.add(fi)
        np.savez(
            ckpt_path,
            oof_ub_z=oof_ub_z,
            oof_sae_blink_z=oof_sae_blink_z,
            oof_sae_alpha_z=oof_sae_alpha_z,
            sae_per_sub_r2_json=json.dumps(sae_per_sub_r2),
            sae_per_sub_l0_json=json.dumps(sae_per_sub_l0),
            done_folds=np.asarray(sorted(done_folds), dtype=np.int32),
        )

        del sae, Z_sae_tr, Z_sae_te
        wb07.free_memory()
        print(
            f"  [Fold {fi + 1}/5] ({time.time() - f_t0:.1f}s) SAE R²={sae_st['fold_heldout_r2']:.4f}, "
            f"idx_veog={idx_veog}, idx_alpha={idx_alpha}",
            flush=True,
        )

    ckpt_path.unlink(missing_ok=True)

    del ub_toks, ub_flat
    wb07.free_memory()

    # 5. Compute Per-Subject 3-Domain Haufe Forward Back-Projections (N = 40)
    print("[Step 4/5] Computing per-subject 3-domain Haufe projections (Time, Morlet ERSP, 30-ch Topomap)...", flush=True)
    u_subs = sorted(np.unique(s_all))
    n_sub = len(u_subs)
    node_keys = ["ub_p3", "sae_veog", "sae_alpha"]
    oof_nodes = {
        "ub_p3": oof_ub_z,
        "sae_veog": oof_sae_blink_z,
        "sae_alpha": oof_sae_alpha_z,
    }

    volt_sub = {k: np.zeros((n_sub, 30, 240), dtype=np.float64) for k in node_keys}
    ersp_sub = {k: np.zeros((n_sub, len(PRIMARY_CHANNELS), len(freqs), 240), dtype=np.float64) for k in node_keys}
    bp30_sub = {k: np.zeros((n_sub, 30, len(wb07.BANDS)), dtype=np.float64) for k in node_keys}

    rec_by_id = {r.subject_id: r for r in recs_p3}
    for si, sb in enumerate(u_subs):
        m = s_all == sb
        r = rec_by_id[str(sb)]
        raw_ref = r.raw_eeg.copy().resample(sfreq, verbose=False)
        raw_ref.set_eeg_reference(["P9", "P10"], projection=False, verbose=False)
        raw_bb = raw_ref.copy().filter(0.1, 75.0, verbose=False)
        ep_pad = wb07._extract_aligned_epochs(raw_bb, r.event_times_s, tmin=-0.6, duration=2.0, sfreq=sfreq) * 1e6
        sub_pad = ep_pad[:, prim_ch_idx, :].astype(np.float64)
        tfr_c = mne.time_frequency.tfr_array_morlet(
            sub_pad, sfreq=sfreq, freqs=freqs, n_cycles=n_cycles, output="complex", verbose=False
        )[:, :, :, 80:320]
        pwr = np.abs(tfr_c) ** 2
        bl_pow = np.maximum(pwr[:, :, :, bl_mask_tfr].mean(axis=(0, 3), keepdims=True), 1e-24)
        ersp_db = 10.0 * np.log10(np.maximum(pwr, 1e-24) / bl_pow)

        Xs = erp_full_all[m].astype(np.float64)
        Xs = Xs - Xs.mean(axis=0, keepdims=True)
        Es = ersp_db - ersp_db.mean(axis=0, keepdims=True)
        Bs = bp_mean_all[m].astype(np.float64) * 10.0
        Bs = Bs - Bs.mean(axis=0, keepdims=True)

        for nk in node_keys:
            zs = oof_nodes[nk][m].astype(np.float64)
            zs = (zs - zs.mean()) / (zs.std() + 1e-12)
            n_m = len(zs)
            volt_sub[nk][si] = np.tensordot(zs, Xs, axes=([0], [0])) / n_m
            ersp_sub[nk][si] = np.tensordot(zs, Es, axes=([0], [0])) / n_m
            bp30_sub[nk][si] = np.tensordot(zs, Bs, axes=([0], [0])) / n_m

        del raw_ref, raw_bb, ep_pad, sub_pad, tfr_c, pwr, ersp_db
        if (si + 1) % 10 == 0:
            print(f"  Completed Morlet TFR & Haufe projection for {si + 1}/{n_sub} subjects", flush=True)

    # 6. Exact verification against published Fig F7 grand-average arrays
    print("[Step 5/5] Verifying reproduction vs Fig F7 grand-average arrays & computing per-subject stats...", flush=True)
    ref = np.load(REF_NPZ, allow_pickle=True)
    ref_j = json.loads(REF_JSON.read_text())
    ref_p4 = ref_j["part4_inverse_ica_sae_blink_and_subtraction_n40"]

    ref_tfr_chs = [str(c) for c in ref["tfr_ch_names"]]
    repro_checks: dict[str, dict[str, float]] = {}
    for nk, pch in [("ub_p3", "Pz"), ("sae_veog", "Fp1"), ("sae_alpha", "Oz")]:
        v_mean = volt_sub[nk].mean(axis=0)
        v_ref = ref[f"haufe_{nk}_volt_mean"]
        r_v = float(np.corrcoef(v_mean.ravel(), v_ref.ravel())[0, 1])

        p_local = PRIMARY_CHANNELS.index(pch)
        p_ref = ref_tfr_chs.index(pch)
        e_mean = ersp_sub[nk][:, p_local].mean(axis=0)
        e_ref = ref[f"haufe_{nk}_ersp_mean"][p_ref]
        r_e = float(np.corrcoef(e_mean.ravel(), e_ref.ravel())[0, 1])

        b_mean = bp30_sub[nk].mean(axis=0)
        b_ref = ref[f"haufe_{nk}_bp30_mean"]
        r_b = float(np.corrcoef(b_mean.ravel(), b_ref.ravel())[0, 1])

        repro_checks[nk] = {"volt_r": r_v, "ersp_r": r_e, "bp30_r": r_b}
        print(f"  Repro check [{nk:9s}]: volt r={r_v:.6f}, ersp({pch}) r={r_e:.6f}, bp30 r={r_b:.6f}", flush=True)

    # 7. Extract per-subject topographies matching Figure F7
    win_p3_240 = (times_erp_ms >= 300.0) & (times_erp_ms <= 600.0)
    win_p3_peak = (times_erp_ms >= 250.0) & (times_erp_ms <= 700.0)
    pre_m = times_erp_ms < 0.0
    post_m = times_erp_ms >= 0.0

    topo_ub_p3 = volt_sub["ub_p3"][:, :, win_p3_240].mean(axis=2)       # (40, 30) uV/SD Evoked 300-600 ms
    topo_sae_veog = volt_sub["sae_veog"][:, :, post_m].mean(axis=2)     # (40, 30) uV/SD Evoked 0-1000 ms
    topo_sae_alpha = bp30_sub["sae_alpha"][:, :, 2]                      # (40, 30) dB/SD Induced 8-13 Hz

    # Primary channel waveforms (40, 240) & ERSPs (40, 55, 240)
    wf_ub_p3_pz = volt_sub["ub_p3"][:, pz_idx, :]
    wf_sae_veog_fp1 = volt_sub["sae_veog"][:, fp1_idx, :]
    wf_sae_alpha_oz = volt_sub["sae_alpha"][:, oz_idx, :]

    ersp_ub_p3_pz = ersp_sub["ub_p3"][:, 0, :, :]       # Pz
    ersp_sae_veog_fp1 = ersp_sub["sae_veog"][:, 1, :, :]  # Fp1
    ersp_sae_alpha_oz = ersp_sub["sae_alpha"][:, 2, :, :]  # Oz

    # Save compact compressed NPZ with all individual-subject arrays needed for tiling & analysis
    np.savez_compressed(
        OUT_NPZ,
        subjects=np.asarray([str(s) for s in u_subs]),
        ch_names=np.asarray(ch_names),
        primary_ch_names=np.asarray(PRIMARY_CHANNELS),
        times_erp_ms=times_erp_ms.astype(np.float32),
        freqs_hz=freqs.astype(np.float32),
        # Full 30-ch time waveforms per subject (40, 30, 240)
        ub_p3_volt_sub=volt_sub["ub_p3"].astype(np.float32),
        sae_veog_volt_sub=volt_sub["sae_veog"].astype(np.float32),
        sae_alpha_volt_sub=volt_sub["sae_alpha"].astype(np.float32),
        # Primary-channel waveforms (40, 240)
        ub_p3_wf_pz=wf_ub_p3_pz.astype(np.float32),
        sae_veog_wf_fp1=wf_sae_veog_fp1.astype(np.float32),
        sae_alpha_wf_oz=wf_sae_alpha_oz.astype(np.float32),
        # Primary-channel Morlet ERSPs (40, 55, 240)
        ub_p3_ersp_pz=ersp_ub_p3_pz.astype(np.float32),
        sae_veog_ersp_fp1=ersp_sae_veog_fp1.astype(np.float32),
        sae_alpha_ersp_oz=ersp_sae_alpha_oz.astype(np.float32),
        # 30-ch Scalp Topographies per subject (40, 30)
        ub_p3_topo_sub=topo_ub_p3.astype(np.float32),
        sae_veog_topo_sub=topo_sae_veog.astype(np.float32),
        sae_alpha_topo_sub=topo_sae_alpha.astype(np.float32),
        # 30-ch 5-band induced power projections per subject (40, 30, 5)
        ub_p3_bp30_sub=bp30_sub["ub_p3"].astype(np.float32),
        sae_veog_bp30_sub=bp30_sub["sae_veog"].astype(np.float32),
        sae_alpha_bp30_sub=bp30_sub["sae_alpha"].astype(np.float32),
    )
    print(f"Saved individual-subject arrays -> {OUT_NPZ} ({OUT_NPZ.stat().st_size / 1e6:.1f} MB)", flush=True)

    # 8. Rich Quantitative Per-Subject Analysis
    f_dt = (freqs >= 2.0) & (freqs <= 7.0)
    t_dt = (times_erp_ms >= 250.0) & (times_erp_ms <= 650.0)
    f_ab = (freqs >= 8.0) & (freqs <= 25.0)
    t_ab = (times_erp_ms >= 350.0) & (times_erp_ms <= 800.0)
    f_bl = (freqs >= 2.0) & (freqs <= 8.0)
    t_bl = (times_erp_ms >= 250.0) & (times_erp_ms <= 900.0)
    f_al = (freqs >= 8.0) & (freqs <= 13.0)
    t_al_pre = (times_erp_ms >= -200.0) & (times_erp_ms <= 200.0)

    # LOSO cosine similarities across all 3 domains for all 3 nodes
    cos_ub_wf = _loso_cosine(wf_ub_p3_pz[:, post_m])
    cos_ub_30wf = _loso_cosine(volt_sub["ub_p3"][:, :, post_m])
    cos_ub_ersp = _loso_cosine(ersp_ub_p3_pz[:, :, post_m])
    cos_ub_topo = _loso_cosine(topo_ub_p3)

    cos_bl_wf = _loso_cosine(wf_sae_veog_fp1[:, post_m])
    cos_bl_30wf = _loso_cosine(volt_sub["sae_veog"][:, :, post_m])
    cos_bl_ersp = _loso_cosine(ersp_sae_veog_fp1[:, :, post_m])
    cos_bl_topo = _loso_cosine(topo_sae_veog)

    cos_al_wf = _loso_cosine(wf_sae_alpha_oz[:, post_m])
    cos_al_30wf = _loso_cosine(volt_sub["sae_alpha"][:, :, post_m])
    cos_al_ersp = _loso_cosine(ersp_sae_alpha_oz)
    cos_al_topo = _loso_cosine(topo_sae_alpha)

    # Pull existing per-subject blink gating & variance decomposition from ref_p4
    blink_pf = ref_p4["state_dependent_nonstationarity_n40"]["blink_rois"]["prefrontal"]
    pf_lo_arr = np.asarray(blink_pf["per_sub_lo"], dtype=np.float64)
    pf_hi_arr = np.asarray(blink_pf["per_sub_hi"], dtype=np.float64)
    pf_drop_arr = pf_lo_arr - pf_hi_arr

    vd_ub_volt = ref_p4["classical_variance_decomposition_n40"]["ub_p3"]["per_subject_volt_r2"]
    vd_ub_comb = ref_p4["classical_variance_decomposition_n40"]["ub_p3"]["per_subject_comb_r2"]
    vd_bl_comb = ref_p4["classical_variance_decomposition_n40"]["sae_veog"]["per_subject_comb_r2"]
    vd_al_comb = ref_p4["classical_variance_decomposition_n40"]["sae_alpha"]["per_subject_comb_r2"]

    per_subject_rows: list[dict[str, Any]] = []

    ub_auroc_arr = np.zeros(n_sub)
    ub_pz_amp_arr = np.zeros(n_sub)
    ub_pz_peak_uv_arr = np.zeros(n_sub)
    ub_pz_peak_ms_arr = np.zeros(n_sub)
    ub_pz_dt_db_arr = np.zeros(n_sub)
    ub_pz_ab_db_arr = np.zeros(n_sub)
    ub_snr_arr = np.zeros(n_sub)

    bl_r_veog_arr = np.zeros(n_sub)
    bl_fp1_mean_arr = np.zeros(n_sub)
    bl_fp1_peak_arr = np.zeros(n_sub)
    bl_fp1_dt_db_arr = np.zeros(n_sub)
    bl_snr_arr = np.zeros(n_sub)

    al_r_alpha_arr = np.zeros(n_sub)
    al_r_veog_arr = np.zeros(n_sub)
    al_oz_maxabs_uv_arr = np.zeros(n_sub)
    al_oz_bp_maxabs_uv_arr = np.zeros(n_sub)
    al_oz_post_rms_uv_arr = np.zeros(n_sub)
    al_oz_alpha_db_arr = np.zeros(n_sub)
    al_oz_early_alpha_db_arr = np.zeros(n_sub)
    al_topo_oz_db_arr = np.zeros(n_sub)
    al_band_share_arr = np.zeros(n_sub)

    t_peak_grid = times_erp_ms[win_p3_peak]

    for si, sb_obj in enumerate(u_subs):
        sb = str(sb_obj)
        m = s_all == sb
        auc_ub = float(roc_auc_score(y_all[m], oof_ub_z[m]))
        ub_auroc_arr[si] = auc_ub

        # Card A: P300 Decision Node
        pz_300_600 = float(wf_ub_p3_pz[si, win_p3_240].mean())
        pk_i = int(np.argmax(wf_ub_p3_pz[si, win_p3_peak]))
        pz_pk_uv = float(wf_ub_p3_pz[si, win_p3_peak][pk_i])
        pz_pk_ms = float(t_peak_grid[pk_i])
        pz_dt_db = float(ersp_ub_p3_pz[si][np.ix_(f_dt, t_dt)].mean())
        pz_ab_db = float(ersp_ub_p3_pz[si][np.ix_(f_ab, t_ab)].mean())
        pre_rms_u = float(np.sqrt(np.mean(volt_sub["ub_p3"][si, :, pre_m] ** 2)))
        post_rms_u = float(np.sqrt(np.mean(volt_sub["ub_p3"][si, :, post_m] ** 2)))
        snr_u = float(post_rms_u / max(pre_rms_u, 1e-8))

        ub_pz_amp_arr[si] = pz_300_600
        ub_pz_peak_uv_arr[si] = pz_pk_uv
        ub_pz_peak_ms_arr[si] = pz_pk_ms
        ub_pz_dt_db_arr[si] = pz_dt_db
        ub_pz_ab_db_arr[si] = pz_ab_db
        ub_snr_arr[si] = snr_u

        # Card B: SAE Blink Latent
        ok_v = np.isfinite(veog_bids[m])
        r_bl_v = float(np.corrcoef(oof_sae_blink_z[m][ok_v], veog_bids[m][ok_v])[0, 1]) if ok_v.sum() > 3 else 0.0
        fp1_mean = float(wf_sae_veog_fp1[si, post_m].mean())
        fp1_peak = float(wf_sae_veog_fp1[si, post_m].max())
        fp1_dt_db = float(ersp_sae_veog_fp1[si][np.ix_(f_bl, t_bl)].mean())
        pre_rms_b = float(np.sqrt(np.mean(volt_sub["sae_veog"][si, :, pre_m] ** 2)))
        post_rms_b = float(np.sqrt(np.mean(volt_sub["sae_veog"][si, :, post_m] ** 2)))
        snr_b = float(post_rms_b / max(pre_rms_b, 1e-8))

        bl_r_veog_arr[si] = r_bl_v
        bl_fp1_mean_arr[si] = fp1_mean
        bl_fp1_peak_arr[si] = fp1_peak
        bl_fp1_dt_db_arr[si] = fp1_dt_db
        bl_snr_arr[si] = snr_b

        # Card C: SAE Alpha Latent (mask ALL metrics to NaN when latent is silent / zero-variance)
        alpha_active = bool(np.std(oof_sae_alpha_z[m]) > 1e-12)
        if alpha_active:
            ok_a = np.isfinite(alpha_all[m])
            if ok_a.sum() > 3 and np.std(oof_sae_alpha_z[m][ok_a]) > 1e-12 and np.std(alpha_all[m][ok_a]) > 1e-12:
                r_al_a = float(np.corrcoef(oof_sae_alpha_z[m][ok_a], alpha_all[m][ok_a])[0, 1])
            else:
                r_al_a = float("nan")
            if ok_v.sum() > 3 and np.std(oof_sae_alpha_z[m][ok_v]) > 1e-12 and np.std(veog_bids[m][ok_v]) > 1e-12:
                r_al_v = float(np.corrcoef(oof_sae_alpha_z[m][ok_v], veog_bids[m][ok_v])[0, 1])
            else:
                r_al_v = float("nan")
            oz_maxabs = float(np.max(np.abs(wf_sae_alpha_oz[si])))
            sos_alpha = signal.butter(4, [8.0, 13.0], btype="bandpass", fs=200.0, output="sos")
            oz_alpha_bp = signal.sosfiltfilt(sos_alpha, wf_sae_alpha_oz[si].astype(np.float64))
            oz_alpha_bp_maxabs = float(np.max(np.abs(oz_alpha_bp)))
            oz_post_rms = float(np.sqrt(np.mean(wf_sae_alpha_oz[si, post_m] ** 2)))
            oz_al_db = float(ersp_sae_alpha_oz[si][f_al, :].mean())
            oz_early_al_db = float(ersp_sae_alpha_oz[si][np.ix_(f_al, t_al_pre)].mean())
            topo_oz_db = float(topo_sae_alpha[si, oz_idx])
            bp_rms_s = np.sqrt(np.mean(bp30_sub["sae_alpha"][si] ** 2, axis=0))
            al_share = float(bp_rms_s[2] / (bp_rms_s.sum() + 1e-12))
            al_cos_wf_oz = float(cos_al_wf[si])
            al_cos_wf_30 = float(cos_al_30wf[si])
            al_cos_ersp = float(cos_al_ersp[si])
            al_cos_topo = float(cos_al_topo[si])
            al_comb_r2 = float(vd_al_comb[sb])
        else:
            r_al_a = float("nan")
            r_al_v = float("nan")
            oz_maxabs = float("nan")
            oz_alpha_bp_maxabs = float("nan")
            oz_post_rms = float("nan")
            oz_al_db = float("nan")
            oz_early_al_db = float("nan")
            topo_oz_db = float("nan")
            al_share = float("nan")
            al_cos_wf_oz = float("nan")
            al_cos_wf_30 = float("nan")
            al_cos_ersp = float("nan")
            al_cos_topo = float("nan")
            al_comb_r2 = float("nan")
            cos_al_wf[si] = float("nan")
            cos_al_30wf[si] = float("nan")
            cos_al_ersp[si] = float("nan")
            cos_al_topo[si] = float("nan")

        al_r_alpha_arr[si] = r_al_a
        al_r_veog_arr[si] = r_al_v
        al_oz_maxabs_uv_arr[si] = oz_maxabs
        al_oz_bp_maxabs_uv_arr[si] = oz_alpha_bp_maxabs
        al_oz_post_rms_uv_arr[si] = oz_post_rms
        al_oz_alpha_db_arr[si] = oz_al_db
        al_oz_early_alpha_db_arr[si] = oz_early_al_db
        al_topo_oz_db_arr[si] = topo_oz_db
        al_band_share_arr[si] = al_share

        per_subject_rows.append(
            {
                "subject": sb,
                "index": si + 1,
                "fold": sub_to_fold[sb],
                "n_trials": int(m.sum()),
                "railed_interpolated": railed_interp.get(sb, []),
                "sae_heldout_r2": float(sae_per_sub_r2[sb]),
                "sae_heldout_l0": float(sae_per_sub_l0[sb]),
                "ub_p3": {
                    "auroc": auc_ub,
                    "pz_300_600_uv": pz_300_600,
                    "pz_peak_uv": pz_pk_uv,
                    "pz_peak_ms": pz_pk_ms,
                    "pz_ersp_delta_theta_db": pz_dt_db,
                    "pz_ersp_alpha_beta_db": pz_ab_db,
                    "dual_superposition_hit": bool((pz_300_600 > 0.0) and (pz_ab_db < 0.0)),
                    "post_to_pre_snr": snr_u,
                    "loso_cos_wf_pz": float(cos_ub_wf[si]),
                    "loso_cos_wf_30ch": float(cos_ub_30wf[si]),
                    "loso_cos_ersp_pz": float(cos_ub_ersp[si]),
                    "loso_cos_topo": float(cos_ub_topo[si]),
                    "volt_r2": float(vd_ub_volt[sb]),
                    "comb_r2": float(vd_ub_comb[sb]),
                    "blink_pf_drop": float(pf_drop_arr[si]),
                },
                "sae_veog": {
                    "r_veog": r_bl_v,
                    "fp1_mean_0_1000_uv": fp1_mean,
                    "fp1_peak_uv": fp1_peak,
                    "fp1_ersp_2_8hz_db": fp1_dt_db,
                    "post_to_pre_snr": snr_b,
                    "loso_cos_wf_fp1": float(cos_bl_wf[si]),
                    "loso_cos_wf_30ch": float(cos_bl_30wf[si]),
                    "loso_cos_ersp_fp1": float(cos_bl_ersp[si]),
                    "loso_cos_topo": float(cos_bl_topo[si]),
                    "comb_r2": float(vd_bl_comb[sb]),
                },
                "sae_alpha": {
                    "r_alpha": r_al_a,
                    "r_veog_leakage": r_al_v,
                    "oz_max_abs_uv": oz_maxabs,
                    "oz_alpha_bandpassed_max_abs_uv": oz_alpha_bp_maxabs,
                    "oz_post_rms_uv": oz_post_rms,
                    "oz_ersp_8_13hz_db": oz_al_db,
                    "oz_early_8_13hz_db": oz_early_al_db,
                    "topo_oz_8_13hz_db": topo_oz_db,
                    "induced_alpha_share": al_share,
                    "loso_cos_wf_oz": al_cos_wf_oz,
                    "loso_cos_wf_30ch": al_cos_wf_30,
                    "loso_cos_ersp_oz": al_cos_ersp,
                    "loso_cos_topo": al_cos_topo,
                    "comb_r2": al_comb_r2,
                },
            }
        )

    # Individual-differences cross-subject correlations (Pearson & Spearman, finite-masked)
    def _corr_pair(x: np.ndarray, y: np.ndarray) -> dict[str, Any]:
        ok = np.isfinite(x) & np.isfinite(y)
        pr = stats.pearsonr(x[ok], y[ok])
        sr = stats.spearmanr(x[ok], y[ok])
        return {
            "n": int(ok.sum()),
            "pearson_r": float(pr.statistic),
            "pearson_p": float(pr.pvalue),
            "spearman_rho": float(sr.statistic),
            "spearman_p": float(sr.pvalue),
        }

    dual_hits = (ub_pz_amp_arr > 0.0) & (ub_pz_ab_db_arr < 0.0)
    triple_hits = (ub_pz_amp_arr > 0.0) & (ub_pz_dt_db_arr > 0.0) & (ub_pz_ab_db_arr < 0.0)

    # Compare railed-interpolated (n=4) vs non-railed (n=36) subjects on key metrics
    railed_mask = np.array([str(s) in railed_interp for s in u_subs], dtype=bool)
    railed_audit = {
        "n_railed_subs": int(railed_mask.sum()),
        "railed_subjects": sorted(list(railed_interp.keys())),
        "ub_auroc_railed_mean": float(ub_auroc_arr[railed_mask].mean()),
        "ub_auroc_clean_mean": float(ub_auroc_arr[~railed_mask].mean()),
        "ub_topo_cos_railed_mean": float(cos_ub_topo[railed_mask].mean()),
        "ub_topo_cos_clean_mean": float(cos_ub_topo[~railed_mask].mean()),
        "blink_topo_cos_railed_mean": float(cos_bl_topo[railed_mask].mean()),
        "blink_topo_cos_clean_mean": float(cos_bl_topo[~railed_mask].mean()),
        "alpha_topo_cos_railed_mean": float(cos_al_topo[railed_mask].mean()),
        "alpha_topo_cos_clean_mean": float(cos_al_topo[~railed_mask].mean()),
    }

    summary = {
        "n_subjects": n_sub,
        "n_trials": n_total,
        "reproduction_checks_vs_figF7": repro_checks,
        "cardA_ub_p3": {
            "auroc": _summary_dist(ub_auroc_arr, test_zero=False),
            "pz_300_600_uv": _summary_dist(ub_pz_amp_arr, test_zero=True, pos_dir="gt"),
            "pz_peak_uv": _summary_dist(ub_pz_peak_uv_arr, test_zero=True, pos_dir="gt"),
            "pz_peak_ms": _summary_dist(ub_pz_peak_ms_arr, test_zero=False),
            "pz_ersp_delta_theta_db": _summary_dist(ub_pz_dt_db_arr, test_zero=True, pos_dir="gt"),
            "pz_ersp_alpha_beta_db": _summary_dist(ub_pz_ab_db_arr, test_zero=True, pos_dir="lt"),
            "post_to_pre_snr": _summary_dist(ub_snr_arr, test_zero=False),
            "loso_cos_wf_pz": _summary_dist(cos_ub_wf, test_zero=True, pos_dir="gt"),
            "loso_cos_wf_30ch": _summary_dist(cos_ub_30wf, test_zero=True, pos_dir="gt"),
            "loso_cos_ersp_pz": _summary_dist(cos_ub_ersp, test_zero=True, pos_dir="gt"),
            "loso_cos_topo": _summary_dist(cos_ub_topo, test_zero=True, pos_dir="gt"),
            "dual_superposition_n": int(dual_hits.sum()),
            "dual_superposition_pct": float(100.0 * dual_hits.mean()),
            "dual_superposition_binom_p": float(stats.binomtest(int(dual_hits.sum()), n_sub, 0.25, alternative="greater").pvalue),
            "triple_signature_n": int(triple_hits.sum()),
            "triple_signature_pct": float(100.0 * triple_hits.mean()),
        },
        "cardB_sae_veog": {
            "r_veog": _summary_dist(bl_r_veog_arr, test_zero=True, pos_dir="gt"),
            "fp1_mean_0_1000_uv": _summary_dist(bl_fp1_mean_arr, test_zero=True, pos_dir="gt"),
            "fp1_peak_uv": _summary_dist(bl_fp1_peak_arr, test_zero=True, pos_dir="gt"),
            "fp1_ersp_2_8hz_db": _summary_dist(bl_fp1_dt_db_arr, test_zero=True, pos_dir="gt"),
            "post_to_pre_snr": _summary_dist(bl_snr_arr, test_zero=False),
            "loso_cos_wf_fp1": _summary_dist(cos_bl_wf, test_zero=True, pos_dir="gt"),
            "loso_cos_wf_30ch": _summary_dist(cos_bl_30wf, test_zero=True, pos_dir="gt"),
            "loso_cos_ersp_fp1": _summary_dist(cos_bl_ersp, test_zero=True, pos_dir="gt"),
            "loso_cos_topo": _summary_dist(cos_bl_topo, test_zero=True, pos_dir="gt"),
        },
        "cardC_sae_alpha": {
            "r_alpha": _summary_dist(al_r_alpha_arr, test_zero=True, pos_dir="gt"),
            "r_veog_leakage": _summary_dist(al_r_veog_arr, test_zero=True, pos_dir="gt"),
            "oz_max_abs_uv": _summary_dist(al_oz_maxabs_uv_arr, test_zero=False),
            "oz_alpha_bandpassed_max_abs_uv": _summary_dist(al_oz_bp_maxabs_uv_arr, test_zero=False),
            "oz_post_rms_uv": _summary_dist(al_oz_post_rms_uv_arr, test_zero=False),
            "oz_ersp_8_13hz_db": _summary_dist(al_oz_alpha_db_arr, test_zero=True, pos_dir="gt"),
            "oz_early_8_13hz_db": _summary_dist(al_oz_early_alpha_db_arr, test_zero=True, pos_dir="gt"),
            "topo_oz_8_13hz_db": _summary_dist(al_topo_oz_db_arr, test_zero=True, pos_dir="gt"),
            "induced_alpha_share": _summary_dist(al_band_share_arr, test_zero=False),
            "loso_cos_wf_oz": _summary_dist(cos_al_wf, test_zero=True, pos_dir="gt"),
            "loso_cos_wf_30ch": _summary_dist(cos_al_30wf, test_zero=True, pos_dir="gt"),
            "loso_cos_ersp_oz": _summary_dist(cos_al_ersp, test_zero=True, pos_dir="gt"),
            "loso_cos_topo": _summary_dist(cos_al_topo, test_zero=True, pos_dir="gt"),
        },
        "individual_differences_correlations": {
            "ub_auroc_vs_pz_300_600_uv": _corr_pair(ub_auroc_arr, ub_pz_amp_arr),
            "ub_auroc_vs_pz_alpha_beta_erd": _corr_pair(ub_auroc_arr, ub_pz_ab_db_arr),
            "ub_auroc_vs_topo_loso_cos": _corr_pair(ub_auroc_arr, cos_ub_topo),
            "ub_auroc_vs_wf30_loso_cos": _corr_pair(ub_auroc_arr, cos_ub_30wf),
            "ub_auroc_vs_ersp_loso_cos": _corr_pair(ub_auroc_arr, cos_ub_ersp),
            "ub_auroc_vs_blink_pf_drop": _corr_pair(ub_auroc_arr, pf_drop_arr),
            "ub_pz_amp_vs_pz_alpha_beta_erd": _corr_pair(ub_pz_amp_arr, ub_pz_ab_db_arr),
            "sae_blink_r_vs_fp1_peak_uv": _corr_pair(bl_r_veog_arr, bl_fp1_peak_arr),
            "sae_blink_r_vs_topo_loso_cos": _corr_pair(bl_r_veog_arr, cos_bl_topo),
            "sae_alpha_r_vs_oz_ersp_db": _corr_pair(al_r_alpha_arr, al_oz_alpha_db_arr),
            "sae_alpha_r_vs_topo_loso_cos": _corr_pair(al_r_alpha_arr, cos_al_topo),
        },
        "railed_channel_guard_audit": railed_audit,
        "per_subject": per_subject_rows,
        "elapsed_s": float(time.time() - t0),
    }

    # Add Benjamini-Hochberg FDR q-values across the 11 individual-differences correlations
    corr_dict = summary["individual_differences_correlations"]
    corr_keys = list(corr_dict.keys())
    p_vals = np.array([corr_dict[k]["pearson_p"] for k in corr_keys], dtype=np.float64)
    m_tests = len(p_vals)
    order = np.argsort(p_vals)
    q_vals = np.empty(m_tests, dtype=np.float64)
    running_min = 1.0
    for rank_rev in range(m_tests - 1, -1, -1):
        idx_k = order[rank_rev]
        rank_1 = rank_rev + 1
        val = min(running_min, float(p_vals[idx_k]) * m_tests / rank_1)
        running_min = val
        q_vals[idx_k] = min(1.0, val)
    for k, qv in zip(corr_keys, q_vals):
        corr_dict[k]["bh_fdr_q"] = float(qv)

    # Add SAE VEOG double-dissociation paired test (required by 13_build_fig7_subject_supplement_tex.py)
    ok_dd = np.isfinite(bl_r_veog_arr) & np.isfinite(al_r_veog_arr)
    dd_t = stats.ttest_rel(bl_r_veog_arr[ok_dd], al_r_veog_arr[ok_dd])
    dd_w = stats.wilcoxon(bl_r_veog_arr[ok_dd], al_r_veog_arr[ok_dd])
    summary["sae_double_dissociation_veog_test"] = {
        "n": int(ok_dd.sum()),
        "blink_mean": float(bl_r_veog_arr[ok_dd].mean()),
        "alpha_leak_mean": float(al_r_veog_arr[ok_dd].mean()),
        "paired_t": float(dd_t.statistic),
        "paired_p": float(dd_t.pvalue),
        "wilcoxon_p": float(dd_w.pvalue),
        "n_blink_gt_alpha": int(np.sum(bl_r_veog_arr[ok_dd] > al_r_veog_arr[ok_dd])),
    }

    def _sanitize_json(obj: Any) -> Any:
        if isinstance(obj, float):
            return obj if math.isfinite(obj) else None
        if isinstance(obj, dict):
            return {k: _sanitize_json(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_sanitize_json(v) for v in obj]
        return obj

    OUT_JSON.write_text(json.dumps(_sanitize_json(summary), indent=2, allow_nan=False))
    print(f"Saved individual-subject analysis JSON -> {OUT_JSON}", flush=True)

    # Print key headline findings
    cA = summary["cardA_ub_p3"]
    cB = summary["cardB_sae_veog"]
    cC = summary["cardC_sae_alpha"]
    cor = summary["individual_differences_correlations"]
    print("\n=== HEADLINE INDIVIDUAL-SUBJECT FINDINGS (N = 40) ===")
    print(
        f"Card A (P300 Node): Pz 300-600ms > 0 in {cA['pz_300_600_uv']['n_consistent']}/40 "
        f"({cA['pz_300_600_uv']['mean']:+.2f}±{cA['pz_300_600_uv']['sem']:.2f} uV/SD, p={cA['pz_300_600_uv']['p_wilcoxon_vs_zero']:.2e}); "
        f"Pz Alpha/Beta ERD < 0 in {cA['pz_ersp_alpha_beta_db']['n_consistent']}/40 "
        f"({cA['pz_ersp_alpha_beta_db']['mean']:+.2f}±{cA['pz_ersp_alpha_beta_db']['sem']:.2f} dB/SD, p={cA['pz_ersp_alpha_beta_db']['p_wilcoxon_vs_zero']:.2e}); "
        f"Dual superposition (+P300 & -ERD) in {cA['dual_superposition_n']}/40 ({cA['dual_superposition_pct']:.1f}%); "
        f"Topo LOSO cos={cA['loso_cos_topo']['mean']:+.3f}±{cA['loso_cos_topo']['sem']:.3f} ({cA['loso_cos_topo']['n_consistent']}/40 > 0)"
    )
    print(
        f"Card B (SAE Blink): Fp1 mean > 0 in {cB['fp1_mean_0_1000_uv']['n_consistent']}/40 "
        f"(peak {cB['fp1_peak_uv']['mean']:+.1f}±{cB['fp1_peak_uv']['sem']:.1f} uV/SD); "
        f"VEOG r > 0 in {cB['r_veog']['n_consistent']}/40 ({cB['r_veog']['mean']:+.3f}±{cB['r_veog']['sem']:.3f}); "
        f"Topo LOSO cos={cB['loso_cos_topo']['mean']:+.3f}±{cB['loso_cos_topo']['sem']:.3f} ({cB['loso_cos_topo']['n_consistent']}/40 > 0)"
    )
    print(
        f"Card C (SAE Alpha): Oz induced 8-13Hz > 0 in {cC['oz_ersp_8_13hz_db']['n_consistent']}/40 "
        f"({cC['oz_ersp_8_13hz_db']['mean']:+.2f}±{cC['oz_ersp_8_13hz_db']['sem']:.2f} dB/SD); "
        f"Topo 8-13Hz LOSO cos={cC['loso_cos_topo']['mean']:+.3f}±{cC['loso_cos_topo']['sem']:.3f} ({cC['loso_cos_topo']['n_consistent']}/40 > 0) "
        f"vs Linear Voltage 30-ch LOSO cos={cC['loso_cos_wf_30ch']['mean']:+.3f}±{cC['loso_cos_wf_30ch']['sem']:.3f}!"
    )
    print(
        f"Individual-Diff Correlations: AUROC vs Pz300 r={cor['ub_auroc_vs_pz_300_600_uv']['pearson_r']:+.3f} (p={cor['ub_auroc_vs_pz_300_600_uv']['pearson_p']:.3e}), "
        f"AUROC vs TopoCos r={cor['ub_auroc_vs_topo_loso_cos']['pearson_r']:+.3f} (p={cor['ub_auroc_vs_topo_loso_cos']['pearson_p']:.3e}), "
        f"AUROC vs AlphaERD r={cor['ub_auroc_vs_pz_alpha_beta_erd']['pearson_r']:+.3f} (p={cor['ub_auroc_vs_pz_alpha_beta_erd']['pearson_p']:.3e}), "
        f"Alpha-r vs Oz-ERSP r={cor['sae_alpha_r_vs_oz_ersp_db']['pearson_r']:+.3f} (p={cor['sae_alpha_r_vs_oz_ersp_db']['pearson_p']:.3e})"
    )
    print(f"Total elapsed: {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
