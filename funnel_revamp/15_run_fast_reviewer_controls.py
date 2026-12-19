"""Fast Targeted Reviewer Controls (Phases 4-5, Local MPS/CPU).

Directly resolves five concrete reviewer critiques in ~3-5 minutes without clobbering existing caches:
  1. H-M8.3: Label-anchored ERSP cosine check (F7E) using TRUE labels y_i (breaks z_i SNR circularity!)
  2. H-M2:   F8A matched 0.1-75 Hz Haufe evoked FFT + linear-power h_in + input-scaled |X(f)*G(f)|^2
             + linear w_MVPA gradient control + exact paired t(39) Delta-vs-Gradient test
  3. H-M7:   Exact Universal-Brain GroupNorm geometry (GroupNorm(8, 128) after Conv1d(1,128,k=9,s=5))
             + direct post-L1 GroupNorm autograd hook (∂z/∂L1_out) on railed-guarded P3 (N = 40)
  4. K-M8:   EEGBCI 21-ch motor-strip Raw vs. CSD power spectrum (<8 Hz vs 8-30 Hz drop)
  5. B-M2.1: LaBraM [50.0, 60.0] Hz US notch check on frozen P3 & N2pc (N = 40, 5-fold)

Writes strictly RFC-8259 JSON to:
  funnel_revamp/results/fast_reviewer_controls_v1.json
"""

from __future__ import annotations

import gc
import importlib
import json
import math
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

from benchmark.eeg_data import load_eegbci_motor_imagery, load_erpcore_task
from mech_interp._mi_utils import extract_eog_ptp_from_bids
from benchmark.foundation_models import (
    FM_SPECS,
    _build_fm_model,
    _preprocess_recording_for_spec,
    extract_fm_features,
    get_device,
)

wb07 = importlib.import_module("07_run_n40_5fold_whitebox_and_zero_overlap")
mne.set_log_level("ERROR")

OUT_JSON = ROOT / "funnel_revamp" / "results" / "fast_reviewer_controls_v1.json"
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


def _loso_cos(mat: np.ndarray) -> np.ndarray:
    n = mat.shape[0]
    flat = mat.reshape(n, -1).astype(np.float64)
    tot = flat.sum(axis=0)
    out = np.zeros(n, dtype=np.float64)
    for i in range(n):
        ref = tot - flat[i]
        out[i] = float(np.dot(flat[i], ref) / (np.linalg.norm(flat[i]) * np.linalg.norm(ref) + 1e-12))
    return out


def _fit_logreg_gpu(X_tr: np.ndarray, y_tr: np.ndarray, c: float, device: torch.device) -> tuple[torch.Tensor, float, torch.Tensor, torch.Tensor]:
    mu = X_tr.mean(axis=0, dtype=np.float64).astype(np.float32)
    sd = (X_tr.std(axis=0, dtype=np.float64) + 1e-6).astype(np.float32)
    Xtr_t = torch.from_numpy(((X_tr - mu) / sd).astype(np.float32)).to(device)
    ytr_t = torch.from_numpy(y_tr.astype(np.float32)).to(device)
    cnt = np.bincount(y_tr, minlength=2).astype(np.float64)
    sw = torch.from_numpy(((len(y_tr) / (2.0 * np.maximum(cnt, 1.0)))[y_tr]).astype(np.float32)).to(device)
    w = torch.zeros(Xtr_t.shape[1], dtype=torch.float32, device=device, requires_grad=True)
    b = torch.zeros(1, dtype=torch.float32, device=device, requires_grad=True)
    inv_2nc = 1.0 / (2.0 * len(y_tr) * float(c))
    opt = torch.optim.LBFGS([w, b], lr=1.0, max_iter=100, tolerance_grad=1e-5, tolerance_change=1e-8, history_size=15, line_search_fn="strong_wolfe")

    def closure() -> torch.Tensor:
        opt.zero_grad()
        lg = Xtr_t.matmul(w) + b
        bce = torch.nn.functional.binary_cross_entropy_with_logits(lg, ytr_t, reduction="none")
        loss = (sw * bce).mean() + inv_2nc * torch.dot(w, w)
        loss.backward()
        return loss

    opt.step(closure)
    return w.detach(), float(b.item()), torch.from_numpy(mu).to(device), torch.from_numpy(sd).to(device)


def run_check1_f7e_label_anchored(recs_p3: list[Any], j11: dict[str, Any]) -> dict[str, Any]:
    print("\n[1/5] F7E label-anchored Pz ERSP cosine (breaking z_i SNR circularity)...", flush=True)
    sfreq = 200.0
    freqs = np.linspace(2.0, 56.0, 55)
    n_cycles = np.clip(freqs * 0.35, 2.0, 8.0)
    t_ms = (np.arange(240) / sfreq - 0.2) * 1000.0
    bl_m = (t_ms >= -180.0) & (t_ms <= -40.0)

    ersp_lbl = np.zeros((len(recs_p3), len(freqs), 240), dtype=np.float64)
    aucs_ub = np.zeros(len(recs_p3), dtype=np.float64)
    sub_map = {s["subject"]: s for s in j11["per_subject"]}
    u_subs = sorted(r.subject_id for r in recs_p3)
    rec_map = {r.subject_id: r for r in recs_p3}

    for si, sb in enumerate(u_subs):
        r = rec_map[sb]
        raw = r.raw_eeg.copy().resample(sfreq, verbose=False)
        raw.set_eeg_reference(["P9", "P10"], projection=False, verbose=False)
        raw.filter(0.1, 75.0, verbose=False)
        pz = list(raw.ch_names).index("Pz")
        data = raw.get_data()[pz : pz + 1] * 1e6
        ep_pad = np.stack([data[:, int(round((t_s - 0.6) * sfreq)) : int(round((t_s - 0.6) * sfreq)) + 400] for t_s in r.event_times_s])
        pwr = np.abs(mne.time_frequency.tfr_array_morlet(ep_pad, sfreq=sfreq, freqs=freqs, n_cycles=n_cycles, output="complex", verbose=False)[:, 0, :, 80:320]) ** 2
        bl_c = np.maximum(pwr[:, :, bl_m].mean(axis=(0, 2), keepdims=True), 1e-24)
        ersp_db = 10.0 * np.log10(np.maximum(pwr, 1e-24) / bl_c)
        y = np.asarray(r.labels)
        ersp_lbl[si] = ersp_db[y == 1].mean(0) - ersp_db[y == 0].mean(0)
        aucs_ub[si] = float(sub_map[sb]["ub_p3"]["auroc"])

    cos_lbl = _loso_cos(ersp_lbl)
    pr = stats.pearsonr(aucs_ub, cos_lbl)
    sr = stats.spearmanr(aucs_ub, cos_lbl)
    out = {
        "n": int(len(u_subs)),
        "label_anchored_ersp_cos_mean": float(cos_lbl.mean()),
        "label_anchored_ersp_cos_sem": float(np.std(cos_lbl, ddof=1) / math.sqrt(len(cos_lbl))),
        "vs_ub_auroc_pearson_r": float(pr.statistic),
        "vs_ub_auroc_pearson_p": float(pr.pvalue),
        "vs_ub_auroc_spearman_rho": float(sr.statistic),
        "vs_ub_auroc_spearman_p": float(sr.pvalue),
    }
    print(f"  Label-anchored ERSP cos vs UB AUROC: r={out['vs_ub_auroc_pearson_r']:+.3f} (p={out['vs_ub_auroc_pearson_p']:.4g}), rho={out['vs_ub_auroc_spearman_rho']:+.3f} (p={out['vs_ub_auroc_spearman_p']:.4g})", flush=True)
    return out


def run_check2_and_3_f8a_and_groupnorm(recs_p3: list[Any], device: torch.device) -> tuple[dict[str, Any], dict[str, Any]]:
    print("\n[2/5 & 3/5] F8A matched 0.1-75 Hz Haufe FFT + |X*G|^2 + linear MVPA + EXACT post-L1 GroupNorm hook...", flush=True)
    ch_names = list(recs_p3[0].ch_names)
    veog_bids, _ = extract_eog_ptp_from_bids(recs_p3, task="P3", tmin=0.0, duration=1.0)

    X_l, y_l, s_l, p_l = [], [], [], []
    for r in recs_p3:
        Xu, ys, _ = _preprocess_recording_for_spec(r, FM_SPECS["ub_base"], tmin=0.0, duration=1.0)
        X_l.append(Xu)
        y_l.append(ys)
        s_l.append(np.full(len(ys), r.subject_id, dtype=object))
        p_l.append(np.repeat(r.mni_pos.astype(np.float32)[None, :, :], len(ys), axis=0))
    X_ub = np.concatenate(X_l, 0).astype(np.float32)  # exact 0.1-75 Hz UB input!
    y_all = np.concatenate(y_l, 0).astype(np.int64)
    s_all = np.concatenate(s_l, 0)
    P_ub = np.concatenate(p_l, 0).astype(np.float32)
    del X_l, y_l, s_l, p_l
    _free_mem()

    ub, _ = _build_fm_model("ub_base", n_chans=30, n_times=200, device=device)
    ub.eval()
    for prm in ub.parameters():
        prm.requires_grad_(False)

    # Extract UB tokens (N, 60*768)
    n_tot = len(y_all)
    F_tok = np.zeros((n_tot, 60 * 768), dtype=np.float32)
    with torch.no_grad():
        for i in range(0, n_tot, 32):
            xb = torch.from_numpy(X_ub[i : i + 32]).to(device)
            pb = torch.from_numpy(P_ub[i : i + 32]).to(device)
            F_tok[i : i + 32] = ub(x=xb, channel_positions=pb).float().reshape(-1, 60 * 768).cpu().numpy()

    gn_mod = ub.model.tokenizers.eeg.input_proj.module.layers[1]
    gn_info = {
        "layer_path": "model.tokenizers.eeg.input_proj.module.layers[1]",
        "layer_repr": str(gn_mod),
        "num_groups": int(gn_mod.num_groups),
        "num_channels": int(gn_mod.num_channels),
        "preceded_by": str(ub.model.tokenizers.eeg.input_proj.module.layers[0]),
    }

    oof_ub_z = np.zeros(n_tot, dtype=np.float64)
    oof_mvpa_w = np.zeros((5, 30 * 200), dtype=np.float64)
    grads_raw = np.zeros_like(X_ub, dtype=np.float32)
    l1_gn_rms_ch = np.zeros((n_tot, 30), dtype=np.float32)  # exact post-L1 GroupNorm grad RMS per (trial, ch)

    holder: dict[str, torch.Tensor] = {}

    def _fwd_hook(mod: Any, inp: Any, out: torch.Tensor) -> None:
        out.retain_grad()
        holder["l1_out"] = out

    hk = gn_mod.register_forward_hook(_fwd_hook)
    X_flat = X_ub.reshape(n_tot, -1)

    for fi, (tr_idx, te_idx) in enumerate(GroupKFold(n_splits=5).split(F_tok, y_all, groups=s_all)):
        w_t, b_fl, mu_t, sd_t = _fit_logreg_gpu(F_tok[tr_idx], y_all[tr_idx], c=0.01, device=device)
        # Fit matched-input 0.1-75 Hz linear MVPA decoder for apples-to-apples w_MVPA gradient spectrum
        wm_t, _, _, _ = _fit_logreg_gpu(X_flat[tr_idx], y_all[tr_idx], c=1e-4, device=device)
        oof_mvpa_w[fi] = wm_t.cpu().numpy()

        X_te = X_ub[te_idx]
        P_te = P_ub[te_idx]
        for b0 in range(0, len(X_te), 24):
            sl = slice(b0, min(b0 + 24, len(X_te)))
            idx_g = te_idx[sl]
            bs = len(idx_g)
            xb = torch.from_numpy(X_te[sl]).to(device).requires_grad_(True)
            pb = torch.from_numpy(P_te[sl]).to(device)
            tk = ub(x=xb, channel_positions=pb).float().reshape(bs, -1)
            zb = ((tk - mu_t) / sd_t) @ w_t + b_fl
            l1_out = holder["l1_out"]
            zb.sum().backward()
            oof_ub_z[idx_g] = zb.detach().cpu().numpy()
            grads_raw[idx_g] = xb.grad.detach().float().cpu().numpy()
            # l1_out shape: (bs * 30 * 2, 128, 20)
            gl1 = l1_out.grad.detach().float().reshape(bs, 30, 2, 128, 20)
            l1_gn_rms_ch[idx_g] = torch.sqrt((gl1 ** 2).mean(dim=(2, 3, 4))).cpu().numpy()
            holder.clear()
        del w_t, mu_t, sd_t, wm_t
        _free_mem()

    hk.remove()
    del ub, F_tok, P_ub
    _free_mem()

    # Check 2: F8A matched 0.1-75 Hz spectra & paired t(39)
    u_subs = sorted(np.unique(s_all))
    n_s = len(u_subs)
    fft_f = np.fft.rfftfreq(200, d=1.0 / 200.0)
    h_ev75 = np.zeros((n_s, 5), dtype=np.float64)
    g_raw_s = np.zeros((n_s, 5), dtype=np.float64)
    g_xscaled_s = np.zeros((n_s, 5), dtype=np.float64)
    w_mvpa_s = np.zeros((5, 5), dtype=np.float64)

    for fi in range(5):
        wf = oof_mvpa_w[fi].reshape(30, 200)
        pm = np.mean(np.abs(np.fft.rfft(wf, axis=-1)) ** 2, axis=0)
        tm = float(pm[(fft_f >= 0.5) & (fft_f < 75.0)].sum() + 1e-12)
        for bi, (_, flo, fhi) in enumerate(BANDS):
            w_mvpa_s[fi, bi] = pm[(fft_f >= flo) & (fft_f < fhi)].sum() / tm

    for si, sb in enumerate(u_subs):
        m = s_all == sb
        Xs = X_ub[m].astype(np.float64)
        Xs = Xs - Xs.mean(axis=0, keepdims=True)
        zs = oof_ub_z[m].astype(np.float64)
        zs = (zs - zs.mean()) / (zs.std() + 1e-12)
        hv = np.tensordot(zs, Xs, axes=([0], [0])) / len(zs)  # (30, 200) exact 0.1-75 Hz!
        pv = np.mean(np.abs(np.fft.rfft(hv, axis=-1)) ** 2, axis=0)
        tv = float(pv[(fft_f >= 0.5) & (fft_f < 75.0)].sum() + 1e-12)
        gs = grads_raw[m].astype(np.float64)
        pg = np.mean(np.abs(np.fft.rfft(gs, axis=-1)) ** 2, axis=(0, 1))
        tg = float(pg[(fft_f >= 0.5) & (fft_f < 75.0)].sum() + 1e-12)
        # Input-scaled gradient spectrum: |FFT(X) * FFT(G)|^2 (dimensionless)
        fx = np.fft.rfft(Xs, axis=-1)
        fg = np.fft.rfft(gs, axis=-1)
        pxg = np.mean(np.abs(fx * fg) ** 2, axis=(0, 1))
        txg = float(pxg[(fft_f >= 0.5) & (fft_f < 75.0)].sum() + 1e-12)
        for bi, (_, flo, fhi) in enumerate(BANDS):
            bm = (fft_f >= flo) & (fft_f < fhi)
            h_ev75[si, bi] = pv[bm].sum() / tv
            g_raw_s[si, bi] = pg[bm].sum() / tg
            g_xscaled_s[si, bi] = pxg[bm].sum() / txg

    t_dg, p_dg = stats.ttest_rel(h_ev75[:, 0] * 100.0, g_raw_s[:, 0] * 100.0)
    t_dxg, p_dxg = stats.ttest_rel(h_ev75[:, 0] * 100.0, g_xscaled_s[:, 0] * 100.0)

    f8a_res = {
        "bands": [b[0] for b in BANDS],
        "haufe_evoked_0p1_75hz_pct_mean": [float(x) for x in h_ev75.mean(0) * 100.0],
        "haufe_evoked_0p1_75hz_pct_sem": [float(x) for x in np.std(h_ev75 * 100.0, axis=0, ddof=1) / math.sqrt(n_s)],
        "raw_grad_pct_mean": [float(x) for x in g_raw_s.mean(0) * 100.0],
        "input_scaled_XG_grad_pct_mean": [float(x) for x in g_xscaled_s.mean(0) * 100.0],
        "linear_mvpa_0p1_75hz_w_pct_mean": [float(x) for x in w_mvpa_s.mean(0) * 100.0],
        "paired_t39_delta_haufe_vs_raw_grad": {"t": float(t_dg), "p": float(p_dg), "diff_pct": float((h_ev75[:, 0] - g_raw_s[:, 0]).mean() * 100.0)},
        "paired_t39_delta_haufe_vs_XG_grad": {"t": float(t_dxg), "p": float(p_dxg), "diff_pct": float((h_ev75[:, 0] - g_xscaled_s[:, 0]).mean() * 100.0)},
    }
    print("  F8A 0.1-75Hz Haufe evoked %:", np.round(f8a_res["haufe_evoked_0p1_75hz_pct_mean"], 2))
    print("  F8A raw |G|^2 %:            ", np.round(f8a_res["raw_grad_pct_mean"], 2))
    print("  F8A input-scaled |X*G|^2 %: ", np.round(f8a_res["input_scaled_XG_grad_pct_mean"], 2))
    print("  F8A linear w_MVPA %:        ", np.round(f8a_res["linear_mvpa_0p1_75hz_w_pct_mean"], 2))
    print(f"  Paired t(39) Delta Haufe vs raw grad: t={t_dg:.2f}, p={p_dg:.3e}")

    # Check 3: Exact post-L1 GroupNorm grad hook on Q1 vs Q4 blink trials
    fp_ch = [ch_names.index("Fp1"), ch_names.index("Fp2")]
    pz_ch = [ch_names.index("Pz"), ch_names.index("CPz"), ch_names.index("Cz")]
    pf_lo, pf_hi, rat_lo, rat_hi = [], [], [], []
    for sb in u_subs:
        m = (s_all == sb) & np.isfinite(veog_bids)
        vv = veog_bids[m]
        q25, q75 = np.percentile(vv, [25, 75])
        mlo, mhi = vv <= q25, vv >= q75
        gl = l1_gn_rms_ch[m].astype(np.float64)
        tl = gl[mlo].mean(axis=0)
        th = gl[mhi].mean(axis=0)
        tl_n = tl / (tl.mean() + 1e-12)
        th_n = th / (th.mean() + 1e-12)
        pf_lo.append(float(tl_n[fp_ch].mean()))
        pf_hi.append(float(th_n[fp_ch].mean()))
        rat_lo.append(float(tl[fp_ch].mean() / (tl[pz_ch].mean() + 1e-12)))
        rat_hi.append(float(th[fp_ch].mean() / (th[pz_ch].mean() + 1e-12)))
    pf_t, pf_p = stats.ttest_rel(pf_hi, pf_lo)
    rt_t, rt_p = stats.ttest_rel(rat_hi, rat_lo)
    gn_res = {
        "architecture": gn_info,
        "prefrontal_lo_mean": float(np.mean(pf_lo)),
        "prefrontal_hi_mean": float(np.mean(pf_hi)),
        "prefrontal_change_pct": float(100.0 * (np.mean(pf_hi) / np.mean(pf_lo) - 1.0)),
        "prefrontal_n_dropped": int(np.sum(np.array(pf_hi) < np.array(pf_lo))),
        "prefrontal_paired_t": float(pf_t),
        "prefrontal_paired_p": float(pf_p),
        "fp_pz_ratio_lo_mean": float(np.mean(rat_lo)),
        "fp_pz_ratio_hi_mean": float(np.mean(rat_hi)),
        "fp_pz_ratio_change_pct": float(100.0 * (np.mean(rat_hi) / np.mean(rat_lo) - 1.0)),
        "fp_pz_ratio_paired_t": float(rt_t),
        "fp_pz_ratio_paired_p": float(rt_p),
    }
    print(f"  EXACT post-L1 GroupNorm(8,128): pf {gn_res['prefrontal_lo_mean']:.3f}->{gn_res['prefrontal_hi_mean']:.3f} ({gn_res['prefrontal_change_pct']:+.1f}%, p={pf_p:.3e}), Fp/Pz {gn_res['fp_pz_ratio_change_pct']:+.1f}% (p={rt_p:.3e})", flush=True)
    return f8a_res, gn_res


def run_check4_eegbci_spectrum() -> dict[str, Any]:
    print("\n[4/5] EEGBCI 21-ch motor-strip Raw vs. CSD power spectrum (<8 Hz vs 8-30 Hz)...", flush=True)
    recs = load_eegbci_motor_imagery(max_subjects=20, exclude_corrupted=True)
    motor21 = ["FC5", "FC3", "FC1", "FCz", "FC2", "FC4", "FC6", "C5", "C3", "C1", "Cz", "C2", "C4", "C6", "CP5", "CP3", "CP1", "CPz", "CP2", "CP4", "CP6"]
    raw_low, raw_mu, csd_low, csd_mu = [], [], [], []
    for r in recs:
        raw_full = r.raw_eeg.copy().filter(0.5, 45.0, verbose=False)
        csd_full = mne.preprocessing.compute_current_source_density(raw_full.copy(), stiffness=4, lambda2=1e-5, verbose=False)
        picks = [c for c in motor21 if c in raw_full.ch_names]
        d_raw = raw_full.copy().pick(picks).get_data()
        d_csd = csd_full.copy().pick(picks).get_data()
        sf = float(raw_full.info["sfreq"])
        psd_r, fr = mne.time_frequency.psd_array_welch(d_raw, sfreq=sf, fmin=0.5, fmax=40.0, n_fft=512, verbose=False)
        psd_c, _ = mne.time_frequency.psd_array_welch(d_csd, sfreq=sf, fmin=0.5, fmax=40.0, n_fft=512, verbose=False)
        ml = (fr >= 0.5) & (fr < 8.0)
        mm = (fr >= 8.0) & (fr <= 30.0)
        raw_low.append(float(psd_r[:, ml].sum() / (psd_r.sum() + 1e-30)))
        raw_mu.append(float(psd_r[:, mm].sum() / (psd_r.sum() + 1e-30)))
        csd_low.append(float(psd_c[:, ml].sum() / (psd_c.sum() + 1e-30)))
        csd_mu.append(float(psd_c[:, mm].sum() / (psd_c.sum() + 1e-30)))
    out = {
        "n_subjects": len(recs),
        "raw_sub8hz_share_pct": float(np.mean(raw_low) * 100.0),
        "raw_8_30hz_share_pct": float(np.mean(raw_mu) * 100.0),
        "csd_sub8hz_share_pct": float(np.mean(csd_low) * 100.0),
        "csd_8_30hz_share_pct": float(np.mean(csd_mu) * 100.0),
        "sub8hz_to_mu_ratio_raw": float(np.mean(raw_low) / np.mean(raw_mu)),
        "sub8hz_to_mu_ratio_csd": float(np.mean(csd_low) / np.mean(csd_mu)),
    }
    print(f"  Raw: <8Hz={out['raw_sub8hz_share_pct']:.1f}%, 8-30Hz={out['raw_8_30hz_share_pct']:.1f}% | CSD: <8Hz={out['csd_sub8hz_share_pct']:.1f}%, 8-30Hz={out['csd_8_30hz_share_pct']:.1f}%", flush=True)
    return out


def run_check5_labram_notch60(recs_p3: list[Any], device: torch.device) -> dict[str, Any]:
    print("\n[5/5] LaBraM [50, 60] Hz notch fix check on frozen P3 & N2pc (N = 40, 5-fold)...", flush=True)
    res_out: dict[str, Any] = {}
    for task in ["P3", "N2pc"]:
        recs = recs_p3 if task == "P3" else wb07.guard_recordings(load_erpcore_task("N2pc", subjects=list(range(1, 41))), threshold_uv=500.0)[0]
        fe = extract_fm_features(recs, model_key="labram", tmin=0.0, duration=1.0, batch_size=64)
        X = np.nan_to_num(fe["X_struct"].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        y = fe["y"].astype(np.int64)
        subs = np.asarray(fe["subject_ids"])
        u_subs = sorted(np.unique(subs))
        oof = np.zeros(len(y), dtype=np.float64)
        cs_sel = []
        for tr_i, te_i in GroupKFold(n_splits=5).split(X, y, groups=subs):
            best_c, best_a = 1e-4, -1.0
            for cv in (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1):
                itr, iva = next(GroupKFold(n_splits=4).split(X[tr_i], y[tr_i], groups=subs[tr_i]))
                w, b, mu, sd = _fit_logreg_gpu(X[tr_i][itr], y[tr_i][itr], cv, device)
                xt = torch.from_numpy(X[tr_i][iva]).to(device)
                pva = (((xt - mu) / sd) @ w + b).cpu().numpy()
                auc = roc_auc_score(y[tr_i][iva], pva)
                if auc > best_a:
                    best_a, best_c = auc, cv
            cs_sel.append(best_c)
            w, b, mu, sd = _fit_logreg_gpu(X[tr_i], y[tr_i], best_c, device)
            xt = torch.from_numpy(X[te_i]).to(device)
            oof[te_i] = (((xt - mu) / sd) @ w + b).cpu().numpy()
        aucs = [roc_auc_score(y[subs == s], oof[subs == s]) for s in u_subs]
        res_out[task] = {
            "cross_40sub_mean": float(np.mean(aucs)),
            "cross_40sub_sem": float(np.std(aucs, ddof=1) / math.sqrt(len(aucs))),
            "selected_c_per_fold": cs_sel,
        }
        print(f"  LaBraM notch60 {task}: N=40 AUROC={res_out[task]['cross_40sub_mean']:.4f} ± {res_out[task]['cross_40sub_sem']:.4f}, C={cs_sel}", flush=True)
        del fe, X
        _free_mem()
    return res_out


def main() -> None:
    t0 = time.perf_counter()
    device = get_device()
    print(f"=== Running Fast Reviewer Controls on {device} ===", flush=True)
    recs_p3 = load_erpcore_task("P3", subjects=list(range(1, 41)))
    recs_p3, railed = wb07.guard_recordings(recs_p3, threshold_uv=500.0)
    print(f"Loaded railed-guarded P3 N={len(recs_p3)}: {railed}", flush=True)
    j11 = json.loads((ROOT / "funnel_revamp/results/fig7_per_subject_analysis_v1.json").read_text())

    out: dict[str, Any] = {"device": str(device), "p3_railed_repaired": railed}
    out["check1_f7e_label_anchored"] = run_check1_f7e_label_anchored(recs_p3, j11)
    out["check2_f8a_0p1_75hz"], out["check3_exact_post_l1_groupnorm"] = run_check2_and_3_f8a_and_groupnorm(recs_p3, device)
    out["check4_eegbci_raw_vs_csd_spectrum"] = run_check4_eegbci_spectrum()
    out["check5_labram_notch60_p3_n2pc"] = run_check5_labram_notch60(recs_p3, device)
    out["total_elapsed_s"] = float(time.perf_counter() - t0)

    OUT_JSON.write_text(json.dumps(out, indent=2, allow_nan=False))
    print(f"\nALL 5 FAST REVIEWER CONTROLS COMPLETE in {out['total_elapsed_s']:.1f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
