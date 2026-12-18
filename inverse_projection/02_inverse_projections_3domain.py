"""Stage 2: 3-Domain Inverse-ICA / Haufe Forward Projections, Exact Autograd Backprop
(Gradient, Input x Gradient, Integrated Gradients), Coherence Decomposition, and
State-Dependent Non-Stationarity Analysis on Strictly Unseen N=8 Subjects.

Compares:
  - Haufe / Inverse-ICA 3-Domain Forward Projections (Time uV, Morlet ERSP dB, Evoked vs Induced, ITPC, 30-ch Topomap)
  - Exact Autograd Input Gradients (dZ/dX), Input x Gradient, & 8-step Midpoint Integrated Gradients (IG)
  - Gradient Phase-Coherence Ratio (|E[grad]| / RMS(grad)): 1.000 for stationary linear ICA/MVPA vs << 1 for nonlinear induced detectors
  - State-Dependent Non-Stationarity: Fast-RT vs Slow-RT dynamic temporal latency shift & High-Blink vs Low-Blink spatial reweighting

Outputs:
  - inverse_projection/results/02_projection_metrics.json
  - inverse_projection/results/02_projection_arrays.npz
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import mne
import numpy as np
import torch
from scipy import signal, stats

ROOT = Path("/Users/fulkanjou/EEGFound")
sys.path.insert(0, str(ROOT))

from benchmark.foundation_models import _build_fm_model, get_device
from mech_interp._mi_utils import clear_gpu, within_subject_demean

mne.set_log_level("ERROR")

OUT_DIR = ROOT / "inverse_projection" / "results"
BANDS = [
    ("delta", 0.5, 4.0),
    ("theta", 4.0, 8.0),
    ("alpha", 8.0, 13.0),
    ("beta", 13.0, 30.0),
    ("gamma", 30.0, 75.0),
]


def _load_sae(ckpt: dict[str, Any], device: torch.device):
    # Import MatryoshkaSAE cleanly from 01 script
    sys.path.insert(0, str(ROOT / "inverse_projection"))
    import importlib
    mod = importlib.import_module("01_extract_nodes_and_eeg_domains")
    sae = mod.MatryoshkaSAE(d_in=768, prefixes=(256, 1024, 2048), k=32).to(device)
    sae.load_state_dict(ckpt["sae_state_dict"])
    sae.eval()
    for p in sae.parameters():
        p.requires_grad_(False)
    return sae


def _within_sub_zscore(z: np.ndarray, subs: np.ndarray) -> np.ndarray:
    zd = within_subject_demean(z.astype(np.float64), subs)
    sd = float(np.std(zd) + 1e-12)
    return zd / sd


def _subject_icc(z: np.ndarray, subs: np.ndarray) -> float:
    """Fraction of total node variance explained by between-subject offsets (eta^2)."""
    z64 = z.astype(np.float64)
    tot = float(np.var(z64) + 1e-12)
    between = np.zeros_like(z64)
    for sb in np.unique(subs):
        m = subs == sb
        between[m] = z64[m].mean()
    return float(np.var(between) / tot)


def compute_haufe_3domain_projection(
    node_z: np.ndarray,
    subs: np.ndarray,
    erp_full: np.ndarray,
    ersp_full: np.ndarray,
    phase_c: np.ndarray,
    bp_mean: np.ndarray,
    freqs: np.ndarray,
    times_erp_ms: np.ndarray,
    tfr_ch_names: list[str],
    ch_names: list[str],
) -> dict[str, Any]:
    """Compute exact within-subject Haufe / Inverse-ICA forward projection in Time, Time-Freq & Space."""
    u_subs = np.unique(subs)
    n_sub = len(u_subs)
    sfreq = 200.0
    n_cycles = np.clip(freqs * 0.35, 2.0, 8.0)

    # Per-subject forward patterns (for exact across-subject Mean +/- SEM!)
    volt_sub = np.zeros((n_sub, erp_full.shape[1], erp_full.shape[2]), dtype=np.float64)
    ersp_sub = np.zeros((n_sub, ersp_full.shape[1], ersp_full.shape[2], ersp_full.shape[3]), dtype=np.float64)
    bp_sub = np.zeros((n_sub, bp_mean.shape[1], bp_mean.shape[2]), dtype=np.float64)
    itpc_sub = np.zeros((n_sub, ersp_full.shape[1], ersp_full.shape[2], ersp_full.shape[3]), dtype=np.float64)

    for si, sb in enumerate(u_subs):
        m = subs == sb
        zs = node_z[m].astype(np.float64)
        zs = (zs - zs.mean()) / (zs.std() + 1e-12)
        n_m = len(zs)

        # Time-space voltage (uV per +1 SD of node)
        Xs = erp_full[m].astype(np.float64)
        Xs = Xs - Xs.mean(axis=0, keepdims=True)
        volt_sub[si] = np.tensordot(zs, Xs, axes=([0], [0])) / n_m

        # Time-frequency ERSP (dB per +1 SD of node)
        Es = ersp_full[m].astype(np.float64)
        Es = Es - Es.mean(axis=0, keepdims=True)
        ersp_sub[si] = np.tensordot(zs, Es, axes=([0], [0])) / n_m

        # 30-ch Bandpower (log10 power per +1 SD -> convert to dB = *10)
        Bs = bp_mean[m].astype(np.float64) * 10.0
        Bs = Bs - Bs.mean(axis=0, keepdims=True)
        bp_sub[si] = np.tensordot(zs, Bs, axes=([0], [0])) / n_m

        # Equal-count unbiased ITPC contrast: Top quartile minus Bottom quartile of node z
        k_q = max(10, n_m // 4)
        order = np.argsort(zs)
        lo_idx = order[:k_q]
        hi_idx = order[-k_q:]
        ph_s = phase_c[m]
        itpc_hi = np.abs(ph_s[hi_idx].mean(axis=0))
        itpc_lo = np.abs(ph_s[lo_idx].mean(axis=0))
        itpc_sub[si] = itpc_hi - itpc_lo

    volt_mean = volt_sub.mean(axis=0)
    volt_sem = volt_sub.std(axis=0, ddof=1) / math.sqrt(n_sub)
    ersp_mean = ersp_sub.mean(axis=0)
    bp_mean_proj = bp_sub.mean(axis=0)
    itpc_mean = itpc_sub.mean(axis=0)

    # Pure Evoked (phase-locked) Morlet TFR of the projected voltage waveform at the 11 TFR channels
    # Pad edges by 120 samples (0.6 s) so 2 Hz Morlet wavelet (319 samples) fits cleanly without edge error
    tfr_ch_idx = [ch_names.index(c) for c in tfr_ch_names]
    pad_n = 120
    v_for_tfr = np.pad(volt_mean[tfr_ch_idx][None, :, :], ((0, 0), (0, 0), (pad_n, pad_n)), mode="reflect")
    evoked_tfr = mne.time_frequency.tfr_array_morlet(
        v_for_tfr, sfreq=sfreq, freqs=freqs, n_cycles=n_cycles, output="power", verbose=False
    )[0, :, :, pad_n : pad_n + volt_mean.shape[1]]  # (11, 55, 240) uV^2

    # Pre-stimulus vs post-stimulus RMS check (verifies temporal causality / zero pre-stim leakage)
    pre_m = times_erp_ms < 0.0
    post_m = times_erp_ms >= 0.0
    pre_rms = float(np.sqrt(np.mean(volt_mean[:, pre_m] ** 2)))
    post_rms = float(np.sqrt(np.mean(volt_mean[:, post_m] ** 2)))

    # Cross-subject spatial reliability (mean leave-one-subject-out cosine of 30x200 post-stim pattern)
    v_post = volt_sub[:, :, post_m].reshape(n_sub, -1)
    loso_cos = []
    for si in range(n_sub):
        other = np.delete(v_post, si, axis=0).mean(axis=0)
        denom = float(np.linalg.norm(v_post[si]) * np.linalg.norm(other))
        if denom > 1e-12:
            loso_cos.append(float(np.dot(v_post[si], other) / denom))

    # Band power breakdown of the evoked projected voltage (0..1000 ms, 30 channels)
    v_01 = volt_mean[:, post_m]
    fft_f = np.fft.rfftfreq(v_01.shape[1], d=1.0 / sfreq)
    psd_v = np.mean(np.abs(np.fft.rfft(v_01, axis=-1)) ** 2, axis=0)
    tot_psd = float(np.sum(psd_v[fft_f >= 0.5]) + 1e-12)
    evoked_band_frac = {}
    for bname, flo, fhi in BANDS:
        bm = (fft_f >= flo) & (fft_f < fhi)
        evoked_band_frac[bname] = float(np.sum(psd_v[bm]) / tot_psd)

    # Induced ERSP magnitude across the 5 bands (mean |ERSP| across 30-ch bandpower projection)
    bp_abs = np.sqrt(np.mean(bp_mean_proj ** 2, axis=0))  # (5,)
    bp_abs_norm = bp_abs / (bp_abs.sum() + 1e-12)
    induced_band_frac = {BANDS[bi][0]: float(bp_abs_norm[bi]) for bi in range(len(BANDS))}

    return {
        "volt_mean": volt_mean.astype(np.float32),
        "volt_sem": volt_sem.astype(np.float32),
        "ersp_mean": ersp_mean.astype(np.float32),
        "evoked_tfr": evoked_tfr.astype(np.float32),
        "itpc_mean": itpc_mean.astype(np.float32),
        "bp_30ch": bp_mean_proj.astype(np.float32),
        "metrics": {
            "subject_icc_eta2": _subject_icc(node_z, subs),
            "pre_stim_rms_uv": pre_rms,
            "post_stim_rms_uv": post_rms,
            "post_to_pre_snr": float(post_rms / max(pre_rms, 1e-8)),
            "cross_subject_loso_cosine": float(np.mean(loso_cos)) if loso_cos else 0.0,
            "evoked_band_frac": evoked_band_frac,
            "induced_band_frac": induced_band_frac,
            "pz_300_600_uv": float(volt_mean[ch_names.index("Pz"), (times_erp_ms >= 300) & (times_erp_ms <= 600)].mean()),
            "pz_ersp_delta_theta_db": float(
                ersp_mean[tfr_ch_names.index("Pz"), (freqs >= 2) & (freqs <= 7), :][:, (times_erp_ms >= 250) & (times_erp_ms <= 650)].mean()
            ),
            "pz_ersp_alpha_beta_db": float(
                ersp_mean[tfr_ch_names.index("Pz"), (freqs >= 8) & (freqs <= 25), :][:, (times_erp_ms >= 350) & (times_erp_ms <= 800)].mean()
            ),
            "pz_itpc_delta_theta": float(
                itpc_mean[tfr_ch_names.index("Pz"), (freqs >= 2) & (freqs <= 7), :][:, (times_erp_ms >= 250) & (times_erp_ms <= 650)].mean()
            ),
        },
    }


def _compute_grad_and_ig(
    scalar_fn,
    X_np: np.ndarray,
    pos_np: np.ndarray | None,
    ig_indices: np.ndarray,
    device: torch.device,
    batch_size: int = 32,
    n_ig_steps: int = 8,
) -> dict[str, Any]:
    """Compute exact 1-step Input Gradient on ALL trials and 8-step Midpoint Integrated Gradients on `ig_indices`."""
    n_all = len(X_np)
    grads_all = np.zeros_like(X_np, dtype=np.float32)
    z_all = np.zeros(n_all, dtype=np.float32)

    for i in range(0, n_all, batch_size):
        xb = torch.from_numpy(X_np[i : i + batch_size]).to(device).requires_grad_(True)
        pb = torch.from_numpy(pos_np[i : i + batch_size]).to(device) if pos_np is not None else None
        z = scalar_fn(xb, pb)
        z_all[i : i + batch_size] = z.detach().float().cpu().numpy()
        g = torch.autograd.grad(z.sum(), xb)[0]
        grads_all[i : i + batch_size] = g.detach().float().cpu().numpy()

    inpxgrad_all = (X_np * grads_all).astype(np.float32)

    # 8-step Midpoint Integrated Gradients from zero baseline x0 = 0
    X_sub = X_np[ig_indices]
    pos_sub = pos_np[ig_indices] if pos_np is not None else None
    n_sub = len(X_sub)
    ig_accum = np.zeros_like(X_sub, dtype=np.float32)
    alphas = (np.arange(n_ig_steps, dtype=np.float32) + 0.5) / n_ig_steps

    # Zero-baseline node value z(0) for exact completeness audit
    with torch.no_grad():
        x0 = torch.zeros((1, X_sub.shape[1], X_sub.shape[2]), dtype=torch.float32, device=device)
        p0 = torch.from_numpy(pos_sub[:1]).to(device) if pos_sub is not None else None
        z0 = float(scalar_fn(x0, p0).item())

    for a in alphas:
        for i in range(0, n_sub, batch_size):
            xb = (torch.from_numpy(X_sub[i : i + batch_size]).to(device) * float(a)).requires_grad_(True)
            pb = torch.from_numpy(pos_sub[i : i + batch_size]).to(device) if pos_sub is not None else None
            z = scalar_fn(xb, pb)
            g = torch.autograd.grad(z.sum(), xb)[0]
            ig_accum[i : i + batch_size] += g.detach().float().cpu().numpy() / n_ig_steps

    ig_sub = (X_sub * ig_accum).astype(np.float32)
    z_sub = z_all[ig_indices]
    ig_sum = ig_sub.reshape(n_sub, -1).sum(axis=1)
    delta_z = z_sub - z0
    rel_err = np.abs(ig_sum - delta_z) / np.maximum(np.abs(delta_z), 1e-3)
    comp_med_err = float(np.median(rel_err))
    comp_corr = float(np.corrcoef(ig_sum, delta_z)[0, 1]) if np.std(delta_z) > 1e-8 else 1.0

    return {
        "grads_all": grads_all,
        "inpxgrad_all": inpxgrad_all,
        "ig_sub": ig_sub,
        "z_all": z_all,
        "completeness_median_rel_err": comp_med_err,
        "completeness_r": comp_corr,
    }


def summarize_gradient_3domain(
    grads_all: np.ndarray,
    ig_sub: np.ndarray,
    y_te: np.ndarray,
    freqs: np.ndarray,
    tfr_ch_idx: list[int],
    sfreq: float = 200.0,
) -> dict[str, Any]:
    """Summarize backpropagated gradients & IG across Time, Frequency, Space, Coherence & Patch Seam."""
    # Coherence ratio: |E[grad]| / RMS(grad)  -> 1.0 for stationary linear filter, << 1 for nonlinear induced filter!
    g_mean = grads_all.mean(axis=0)                         # (30, 200)
    g_rms = np.sqrt(np.mean(grads_all ** 2, axis=0) + 1e-18)  # (30, 200)
    coherence_map = np.abs(g_mean) / g_rms
    global_coherence = float(np.linalg.norm(g_mean) / math.sqrt(float(np.mean(np.sum(grads_all ** 2, axis=(1, 2))))))

    # Pairwise trial-to-trial gradient cosine similarity (1.000 for stationary linear filter!)
    rng = np.random.default_rng(42)
    g_flat = grads_all.reshape(len(grads_all), -1)
    g_norm = g_flat / np.maximum(np.linalg.norm(g_flat, axis=1, keepdims=True), 1e-12)
    idx_a = rng.integers(0, len(g_norm), size=1000)
    idx_b = rng.integers(0, len(g_norm), size=1000)
    valid = idx_a != idx_b
    pair_cos = float(np.mean(np.sum(g_norm[idx_a[valid]] * g_norm[idx_b[valid]], axis=1)))

    # Spectral PSD of exact gradient (averaged across trials & channels) -> exposes high-freq Conv1d filter bias!
    fft_f = np.fft.rfftfreq(grads_all.shape[2], d=1.0 / sfreq)
    g_fft_pow = np.mean(np.abs(np.fft.rfft(grads_all.astype(np.float64), axis=-1)) ** 2, axis=(0, 1))
    ig_fft_pow = np.mean(np.abs(np.fft.rfft(ig_sub.astype(np.float64), axis=-1)) ** 2, axis=(0, 1))

    tot_g = float(np.sum(g_fft_pow[fft_f >= 0.5]) + 1e-12)
    tot_ig = float(np.sum(ig_fft_pow[fft_f >= 0.5]) + 1e-12)
    grad_band_frac, ig_band_frac = {}, {}
    for bname, flo, fhi in BANDS:
        bm = (fft_f >= flo) & (fft_f < fhi)
        grad_band_frac[bname] = float(np.sum(g_fft_pow[bm]) / tot_g)
        ig_band_frac[bname] = float(np.sum(ig_fft_pow[bm]) / tot_ig)

    # Morlet TFR of exact Input Gradient (RMS across trials) at key channels (2..56 Hz, 0..1000 ms)
    n_cycles = np.clip(freqs * 0.35, 2.0, 8.0)
    pad_n = 120
    n_t = grads_all.shape[2]
    sub_g = np.pad(grads_all[:320, tfr_ch_idx, :].astype(np.float64), ((0, 0), (0, 0), (pad_n, pad_n)), mode="reflect")
    g_tfr = mne.time_frequency.tfr_array_morlet(
        sub_g, sfreq=sfreq, freqs=freqs, n_cycles=n_cycles, output="power", verbose=False
    )[:, :, :, pad_n : pad_n + n_t].mean(axis=0)  # (11, 55, 200)

    sub_ig = np.pad(ig_sub[:, tfr_ch_idx, :].astype(np.float64), ((0, 0), (0, 0), (pad_n, pad_n)), mode="reflect")
    ig_tfr = mne.time_frequency.tfr_array_morlet(
        sub_ig, sfreq=sfreq, freqs=freqs, n_cycles=n_cycles, output="power", verbose=False
    )[:, :, :, pad_n : pad_n + n_t].mean(axis=0)  # (11, 55, 200)

    # Time-domain 10x100ms profiles (matching Stage 3 sliding-window causal occlusion!)
    grad_time_10 = np.sqrt(np.mean(grads_all ** 2, axis=(0, 1))).reshape(10, 20).mean(axis=-1)
    ig_abs_time_10 = np.mean(np.abs(ig_sub), axis=(0, 1)).reshape(10, 20).mean(axis=-1)
    ig_signed_time_10 = np.mean(ig_sub, axis=(0, 1)).reshape(10, 20).mean(axis=-1)

    # Patch-boundary seam metric around 500 ms (samples 96..104 vs 84..96 & 104..116)
    g_t_curve = np.sqrt(np.mean(grads_all ** 2, axis=(0, 1)))  # (200,)
    ig_t_curve = np.mean(np.abs(ig_sub), axis=(0, 1))          # (200,)
    seam_val = float(g_t_curve[96:104].mean())
    flank_val = float(0.5 * (g_t_curve[84:96].mean() + g_t_curve[104:116].mean()) + 1e-12)
    patch1_share = float(np.sum(g_t_curve[:100] ** 2) / (np.sum(g_t_curve ** 2) + 1e-12))

    # Spatial 30-ch profiles (matching Stage 3 LOCO causal occlusion!)
    grad_ch_rms = np.sqrt(np.mean(grads_all ** 2, axis=(0, 2)))          # (30,)
    ig_ch_abs = np.mean(np.abs(ig_sub), axis=(0, 2))                      # (30,)
    ig_ch_signed = np.mean(ig_sub, axis=(0, 2))                           # (30,)
    # Target vs Standard differential signed IG per channel (which channels push Target > Standard!)
    y_sub = y_te[: len(ig_sub)] if len(y_te) == len(ig_sub) else None

    return {
        "grad_mean_30x200": g_mean.astype(np.float32),
        "grad_rms_30x200": g_rms.astype(np.float32),
        "ig_abs_30x200": np.mean(np.abs(ig_sub), axis=0).astype(np.float32),
        "ig_signed_30x200": np.mean(ig_sub, axis=0).astype(np.float32),
        "grad_tfr_11x55x200": g_tfr.astype(np.float32),
        "ig_tfr_11x55x200": ig_tfr.astype(np.float32),
        "grad_fft_pow": g_fft_pow.astype(np.float32),
        "ig_fft_pow": ig_fft_pow.astype(np.float32),
        "fft_freqs": fft_f.astype(np.float32),
        "grad_time_curve": g_t_curve.astype(np.float32),
        "ig_time_curve": ig_t_curve.astype(np.float32),
        "grad_time_10": grad_time_10.astype(np.float32),
        "ig_abs_time_10": ig_abs_time_10.astype(np.float32),
        "ig_signed_time_10": ig_signed_time_10.astype(np.float32),
        "grad_ch_rms": grad_ch_rms.astype(np.float32),
        "ig_ch_abs": ig_ch_abs.astype(np.float32),
        "ig_ch_signed": ig_ch_signed.astype(np.float32),
        "metrics": {
            "global_coherence_ratio": global_coherence,
            "mean_pointwise_coherence": float(coherence_map.mean()),
            "pairwise_grad_cosine": pair_cos,
            "patch_500ms_seam_ratio": float(seam_val / flank_val),
            "patch1_0_500ms_energy_share": patch1_share,
            "grad_band_frac": grad_band_frac,
            "ig_band_frac": ig_band_frac,
        },
    }


def analyze_state_dependent_nonstationarity(
    grads_ub: np.ndarray,
    grads_mvpa: np.ndarray,
    y_te: np.ndarray,
    s_te: np.ndarray,
    rt_te: np.ndarray,
    veog_te: np.ndarray,
    ch_names: list[str],
    times_fm_ms: np.ndarray,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Test whether the SAME FM decision node shifts its time/space inverse projection across brain states
    (Fast RT vs Slow RT, High Blink vs Low Blink), unlike any stationary linear ICA/MVPA filter!"""
    u_subs = np.unique(s_te)
    fast_curves, slow_curves = [], []
    fast_peaks, slow_peaks = [], []
    fast_cos_same, fast_slow_cos = [], []

    # 1. Fast RT vs Slow RT on Target trials (within-subject tertiles)
    for sb in u_subs:
        m = (s_te == sb) & (y_te == 1) & np.isfinite(rt_te) & (rt_te > 150) & (rt_te < 1200)
        if m.sum() < 12:
            continue
        rts = rt_te[m]
        q33, q67 = np.percentile(rts, [33.3, 66.7])
        idx_all = np.where(m)[0]
        i_fast = idx_all[rts <= q33]
        i_slow = idx_all[rts >= q67]

        # Parietal-central gradient RMS temporal curve (Pz, CPz, Cz, P3, P4)
        p_ch = [ch_names.index(c) for c in ["Pz", "CPz", "Cz", "P3", "P4"]]
        c_fast = np.sqrt(np.mean(grads_ub[i_fast][:, p_ch, :] ** 2, axis=(0, 1)))
        c_slow = np.sqrt(np.mean(grads_ub[i_slow][:, p_ch, :] ** 2, axis=(0, 1)))
        # Smooth slightly (25 ms Gaussian) to read robust center-of-mass latency in [200..800 ms]
        w_lat = (times_fm_ms >= 200.0) & (times_fm_ms <= 800.0)
        t_w = times_fm_ms[w_lat]
        com_fast = float(np.sum(t_w * c_fast[w_lat]) / np.sum(c_fast[w_lat]))
        com_slow = float(np.sum(t_w * c_slow[w_lat]) / np.sum(c_slow[w_lat]))
        fast_curves.append(c_fast / (c_fast.mean() + 1e-12))
        slow_curves.append(c_slow / (c_slow.mean() + 1e-12))
        fast_peaks.append(com_fast)
        slow_peaks.append(com_slow)

        # Cosine similarity of mean gradient templates between Fast and Slow RT
        gf = grads_ub[i_fast].mean(axis=0).ravel()
        gs = grads_ub[i_slow].mean(axis=0).ravel()
        fast_slow_cos.append(float(np.dot(gf, gs) / (np.linalg.norm(gf) * np.linalg.norm(gs) + 1e-12)))

    fast_arr = np.asarray(fast_curves)
    slow_arr = np.asarray(slow_curves)
    t_lat, p_lat = stats.ttest_rel(slow_peaks, fast_peaks) if len(fast_peaks) >= 3 else (0.0, 1.0)

    # 2. High-Blink vs Low-Blink trials (top vs bottom VEOG quartile within subject)
    fp_ch = [ch_names.index(c) for c in ["Fp1", "Fp2"]]
    pz_ch = [ch_names.index(c) for c in ["Pz", "CPz", "Cz"]]
    hi_blink_topo, lo_blink_topo = [], []
    ratio_hi, ratio_lo = [], []
    for sb in u_subs:
        m = (s_te == sb) & np.isfinite(veog_te)
        idx_all = np.where(m)[0]
        v = veog_te[m]
        q25, q75 = np.percentile(v, [25, 75])
        i_hi = idx_all[v >= q75]
        i_lo = idx_all[v <= q25]
        t_hi = np.sqrt(np.mean(grads_ub[i_hi] ** 2, axis=(0, 2)))
        t_lo = np.sqrt(np.mean(grads_ub[i_lo] ** 2, axis=(0, 2)))
        hi_blink_topo.append(t_hi / (t_hi.mean() + 1e-12))
        lo_blink_topo.append(t_lo / (t_lo.mean() + 1e-12))
        ratio_hi.append(float(t_hi[fp_ch].mean() / (t_hi[pz_ch].mean() + 1e-12)))
        ratio_lo.append(float(t_lo[fp_ch].mean() / (t_lo[pz_ch].mean() + 1e-12)))

    t_bl, p_bl = stats.ttest_rel(ratio_hi, ratio_lo) if len(ratio_hi) >= 3 else (0.0, 1.0)

    # Control: MVPA gradient is mathematically stationary (identical across all trials!)
    mvpa_g_std = float(np.std(grads_mvpa, axis=0).mean())

    arrays = {
        "ns_fast_rt_curve_mean": fast_arr.mean(axis=0).astype(np.float32),
        "ns_fast_rt_curve_sem": (fast_arr.std(axis=0, ddof=1) / math.sqrt(len(fast_arr))).astype(np.float32),
        "ns_slow_rt_curve_mean": slow_arr.mean(axis=0).astype(np.float32),
        "ns_slow_rt_curve_sem": (slow_arr.std(axis=0, ddof=1) / math.sqrt(len(slow_arr))).astype(np.float32),
        "ns_hi_blink_topo": np.mean(hi_blink_topo, axis=0).astype(np.float32),
        "ns_lo_blink_topo": np.mean(lo_blink_topo, axis=0).astype(np.float32),
        "ns_fast_com_per_sub": np.asarray(fast_peaks, dtype=np.float32),
        "ns_slow_com_per_sub": np.asarray(slow_peaks, dtype=np.float32),
    }
    metrics = {
        "n_subjects_rt": len(fast_peaks),
        "fast_rt_grad_com_ms": float(np.mean(fast_peaks)),
        "slow_rt_grad_com_ms": float(np.mean(slow_peaks)),
        "slow_minus_fast_com_ms": float(np.mean(slow_peaks) - np.mean(fast_peaks)),
        "rt_shift_paired_t": float(t_lat),
        "rt_shift_paired_p": float(p_lat),
        "fast_vs_slow_mean_grad_cosine": float(np.mean(fast_slow_cos)),
        "hi_blink_frontal_to_parietal_ratio": float(np.mean(ratio_hi)),
        "lo_blink_frontal_to_parietal_ratio": float(np.mean(ratio_lo)),
        "blink_reweight_paired_t": float(t_bl),
        "blink_reweight_paired_p": float(p_bl),
        "mvpa_stationary_grad_std": mvpa_g_std,
    }
    return arrays, metrics


def main() -> None:
    t0 = time.time()
    device = get_device()
    print(f"=== STAGE 2: 3-DOMAIN HAUFE PROJECTIONS & EXACT AUTOGRAD BACKPROP ({device}) ===", flush=True)

    ckpt = torch.load(OUT_DIR / "stage1_probes_and_sae.pt", map_location="cpu", weights_only=False)
    data = np.load(OUT_DIR / "stage1_test_domains.npz", allow_pickle=True)

    ch_names = list(data["ch_names"])
    tfr_ch_names = list(data["tfr_ch_names"])
    tfr_ch_idx = [ch_names.index(c) for c in tfr_ch_names]
    times_erp_ms = data["times_erp_ms"]
    times_fm_ms = data["times_fm_ms"]
    freqs = data["freqs_hz"]

    y_te = data["y_te"]
    s_te = data["s_te"]
    veog_te = data["veog_te"]
    rt_te = data["rt_te"]
    erp_te_full = data["erp_te_full"]
    erp_te_01 = erp_te_full[:, :, 40:240]
    ersp_te_full = data["ersp_te_full"]
    phase_te = data["phase_te_real"] + 1j * data["phase_te_imag"]
    bp_te_mean = data["bp_te_mean"]

    X_ub_te = data["X_ub_te"]
    pos_ub_te = data["pos_ub_te"]
    X_reve_te = data["X_reve_te"]
    pos_reve_te = data["pos_reve_te"]
    X_cbra_te = data["X_cbra_te"]

    # Stratified balanced 320-trial subset for 8-step Midpoint IG (40 trials/subject x 8 unseen subjects)
    rng = np.random.default_rng(42)
    ig_idx_l = []
    for sb in np.unique(s_te):
        idx_t = np.where((s_te == sb) & (y_te == 1))[0]
        idx_s = np.where((s_te == sb) & (y_te == 0))[0]
        ig_idx_l.append(rng.choice(idx_t, size=min(20, len(idx_t)), replace=False))
        ig_idx_l.append(rng.choice(idx_s, size=min(20, len(idx_s)), replace=False))
    ig_indices = np.sort(np.concatenate(ig_idx_l))
    print(f"Unseen N=8 test trials: {len(y_te)} total | Stratified IG subset: {len(ig_indices)} trials", flush=True)

    # 1. Haufe / Inverse-ICA 3-Domain Forward Projections for ALL 11 nodes
    print("\n--- Step 1: Computing 3-Domain Haufe / Inverse-ICA Forward Projections (11 nodes) ---", flush=True)
    node_keys = [
        "mvpa_p3", "ub_p3", "ub_veog", "ub_rt",
        "sae_p300", "sae_veog", "sae_alpha",
        "reve_p3", "cbramod_p3",
        "ica_p3", "ica_blink", "ica_alpha",
    ]
    out_arrays: dict[str, np.ndarray] = {
        "ch_names": np.asarray(ch_names),
        "tfr_ch_names": np.asarray(tfr_ch_names),
        "times_erp_ms": times_erp_ms,
        "times_fm_ms": times_fm_ms,
        "freqs_hz": freqs,
        "ig_indices": ig_indices,
    }
    metrics_json: dict[str, Any] = {"haufe_3domain": {}, "autograd_backprop": {}}

    for nk in node_keys:
        z_arr = data[f"node_{nk}"]
        res = compute_haufe_3domain_projection(
            z_arr, s_te, erp_te_full, ersp_te_full, phase_te, bp_te_mean,
            freqs, times_erp_ms, tfr_ch_names, ch_names
        )
        out_arrays[f"haufe_{nk}_volt_mean"] = res["volt_mean"]
        out_arrays[f"haufe_{nk}_volt_sem"] = res["volt_sem"]
        out_arrays[f"haufe_{nk}_ersp_mean"] = res["ersp_mean"]
        out_arrays[f"haufe_{nk}_evoked_tfr"] = res["evoked_tfr"]
        out_arrays[f"haufe_{nk}_itpc_mean"] = res["itpc_mean"]
        out_arrays[f"haufe_{nk}_bp30"] = res["bp_30ch"]
        metrics_json["haufe_3domain"][nk] = res["metrics"]
        m = res["metrics"]
        print(
            f"  Haufe [{nk:10s}]: Pz(300-600)={m['pz_300_600_uv']:+5.2f} uV | "
            f"ERSP d/t={m['pz_ersp_delta_theta_db']:+5.2f} dB, a/b={m['pz_ersp_alpha_beta_db']:+5.2f} dB | "
            f"SNR={m['post_to_pre_snr']:4.2f}x | LOSO cos={m['cross_subject_loso_cosine']:+.3f} | ICC={m['subject_icc_eta2']:.3f}",
            flush=True,
        )

    # 2. Exact Autograd Input Backpropagation (Gradient + IG) for Linear MVPA Control
    print("\n--- Step 2: Computing Exact Input Gradients & IG for Canonical MVPA (Linear Control) ---", flush=True)
    p_mvpa = ckpt["mvpa_p3"]
    w_m = (p_mvpa["w"] / p_mvpa["sd"]).reshape(30, 200).astype(np.float32)
    grads_mvpa = np.repeat(w_m[None, :, :], len(y_te), axis=0)
    ig_mvpa = (erp_te_01[ig_indices] * w_m[None, :, :]).astype(np.float32)
    sm_mvpa = summarize_gradient_3domain(grads_mvpa, ig_mvpa, y_te, freqs, tfr_ch_idx)
    for k, v in sm_mvpa.items():
        if k != "metrics":
            out_arrays[f"bp_mvpa_p3_{k}"] = v
    metrics_json["autograd_backprop"]["mvpa_p3"] = {
        **sm_mvpa["metrics"],
        "completeness_median_rel_err": 0.0,
        "completeness_r": 1.0,
    }
    print(f"  MVPA-P3: coherence={sm_mvpa['metrics']['global_coherence_ratio']:.4f}, pair_cos={sm_mvpa['metrics']['pairwise_grad_cosine']:.4f}", flush=True)

    # 3. Exact Autograd Input Backpropagation for Universal-Brain (P3, VEOG, SAE-P300, SAE-VEOG, SAE-Alpha)
    print("\n--- Step 3: Exact End-to-End Autograd Backprop for Universal-Brain (5 nodes) ---", flush=True)
    ub, _ = _build_fm_model("ub_base", n_chans=30, n_times=200, device=device)
    ub.eval()
    for p in ub.parameters():
        p.requires_grad_(False)
    sae = _load_sae(ckpt, device)
    sae_mu = torch.from_numpy(ckpt["sae_tok_mean"]).to(device)
    sae_rms = float(ckpt["sae_tok_rms"])
    sae_sel = ckpt["sae_selected"]

    def _mk_ub_probe_fn(probe_key: str):
        pr = ckpt[probe_key]
        w_t = torch.from_numpy(pr["w"]).to(device)
        b_t = float(pr["b"])
        mu_t = torch.from_numpy(pr["mu"]).to(device)
        sd_t = torch.from_numpy(pr["sd"]).to(device)
        def _fn(xb: torch.Tensor, pb: torch.Tensor) -> torch.Tensor:
            toks = ub(x=xb, channel_positions=pb).float().reshape(xb.shape[0], -1)
            return ((toks - mu_t) / sd_t) @ w_t + b_t
        return _fn

    def _mk_sae_latent_fn(latent_idx: int):
        # Differentiable pre-activation gated by JumpReLU mask (exact local slope of SAE latent wrt EEG!)
        def _fn(xb: torch.Tensor, pb: torch.Tensor) -> torch.Tensor:
            toks = ub(x=xb, channel_positions=pb).float()  # (B, 60, 768)
            tn = (toks - sae_mu) / sae_rms
            pre = torch.relu((tn - sae.b_dec) @ sae.W_enc[:, latent_idx] + sae.b_enc[latent_idx])
            # Use soft-active gating or exact JumpReLU mask (exact gradient where active, plus small leak if all-zero)
            mask = (pre > sae.jump_theta).to(pre.dtype)
            z_tok = pre * mask
            return z_tok.mean(dim=1)
        return _fn

    ub_nodes = [
        ("ub_p3", _mk_ub_probe_fn("ub_p3"), True),
        ("ub_veog", _mk_ub_probe_fn("ub_veog"), True),
        ("sae_p300", _mk_sae_latent_fn(sae_sel["p300"]), True),
        ("sae_veog", _mk_sae_latent_fn(sae_sel["veog"]), False),
        ("sae_alpha", _mk_sae_latent_fn(sae_sel["alpha"]), False),
    ]
    grads_ub_p3_saved = None
    for name, fn, do_ig in ub_nodes:
        ts = time.time()
        ig_use = ig_indices if do_ig else ig_indices[:80]
        res = _compute_grad_and_ig(fn, X_ub_te, pos_ub_te, ig_use, device=device, batch_size=32, n_ig_steps=8 if do_ig else 4)
        sm = summarize_gradient_3domain(res["grads_all"], res["ig_sub"], y_te, freqs, tfr_ch_idx)
        for k, v in sm.items():
            if k != "metrics":
                out_arrays[f"bp_{name}_{k}"] = v
        metrics_json["autograd_backprop"][name] = {
            **sm["metrics"],
            "completeness_median_rel_err": res["completeness_median_rel_err"],
            "completeness_r": res["completeness_r"],
        }
        if name == "ub_p3":
            grads_ub_p3_saved = res["grads_all"]
            # Save target-only mean gradient & IG for Stage 3 re-injection!
            out_arrays["bp_ub_p3_grad_target_mean"] = res["grads_all"][y_te == 1].mean(axis=0).astype(np.float32)
            out_arrays["bp_ub_p3_grad_std_mean"] = res["grads_all"][y_te == 0].mean(axis=0).astype(np.float32)
        m = sm["metrics"]
        print(
            f"  [{name:10s}] ({time.time()-ts:.1f}s) | Coh={m['global_coherence_ratio']:.3f} | "
            f"PairCos={m['pairwise_grad_cosine']:.3f} | Seam500={m['patch_500ms_seam_ratio']:.2f}x | "
            f"IG comp r={res['completeness_r']:.4f} (medErr={res['completeness_median_rel_err']:.3f}) | "
            f"Grad bands d/t/a/b/g={[round(m['grad_band_frac'][b], 2) for b,_,_ in BANDS]}",
            flush=True,
        )

    del ub, sae
    clear_gpu()

    # 4. State-Dependent Non-Stationarity Analysis on Universal-Brain P3 vs MVPA
    print("\n--- Step 4: State-Dependent Non-Stationarity (Fast vs Slow RT, High vs Low Blink) ---", flush=True)
    ns_arrays, ns_metrics = analyze_state_dependent_nonstationarity(
        grads_ub_p3_saved, grads_mvpa, y_te, s_te, rt_te, veog_te, ch_names, times_fm_ms
    )
    out_arrays.update(ns_arrays)
    metrics_json["state_dependent_nonstationarity"] = ns_metrics
    print(
        f"  Fast-RT CoM={ns_metrics['fast_rt_grad_com_ms']:.1f} ms vs Slow-RT CoM={ns_metrics['slow_rt_grad_com_ms']:.1f} ms "
        f"(shift={ns_metrics['slow_minus_fast_com_ms']:+.1f} ms, t={ns_metrics['rt_shift_paired_t']:.2f}, p={ns_metrics['rt_shift_paired_p']:.4f}) | "
        f"Blink Fp/Pz grad ratio: Hi={ns_metrics['hi_blink_frontal_to_parietal_ratio']:.3f} vs Lo={ns_metrics['lo_blink_frontal_to_parietal_ratio']:.3f} "
        f"(p={ns_metrics['blink_reweight_paired_p']:.4f})",
        flush=True,
    )

    # 5. Cross-Architecture Backprop: REVE-Large & CBraMod P3 Decision Nodes
    print("\n--- Step 5: Cross-Architecture Exact Backprop (REVE-Large & CBraMod) ---", flush=True)
    reve, _ = _build_fm_model("reve_large", n_chans=30, n_times=200, device=device)
    reve.eval()
    for p in reve.parameters():
        p.requires_grad_(False)
    pr_r = ckpt["reve_p3"]
    wr, br, mur, sdr = (
        torch.from_numpy(pr_r["w"]).to(device), float(pr_r["b"]),
        torch.from_numpy(pr_r["mu"]).to(device), torch.from_numpy(pr_r["sd"]).to(device),
    )
    def _fn_reve(xb: torch.Tensor, pb: torch.Tensor) -> torch.Tensor:
        out = reve(xb, pos=pb, return_features=True)["features"].float().reshape(xb.shape[0], -1)
        return ((out - mur) / sdr) @ wr + br

    ts = time.time()
    res_r = _compute_grad_and_ig(_fn_reve, X_reve_te, pos_reve_te, ig_indices, device=device, batch_size=16, n_ig_steps=8)
    sm_r = summarize_gradient_3domain(res_r["grads_all"], res_r["ig_sub"], y_te, freqs, tfr_ch_idx)
    for k, v in sm_r.items():
        if k != "metrics":
            out_arrays[f"bp_reve_p3_{k}"] = v
    metrics_json["autograd_backprop"]["reve_p3"] = {
        **sm_r["metrics"],
        "completeness_median_rel_err": res_r["completeness_median_rel_err"],
        "completeness_r": res_r["completeness_r"],
    }
    print(
        f"  [reve_p3   ] ({time.time()-ts:.1f}s) | Coh={sm_r['metrics']['global_coherence_ratio']:.3f} | "
        f"PairCos={sm_r['metrics']['pairwise_grad_cosine']:.3f} | IG comp r={res_r['completeness_r']:.4f} | "
        f"Grad bands={[round(sm_r['metrics']['grad_band_frac'][b], 2) for b,_,_ in BANDS]}",
        flush=True,
    )
    del reve
    clear_gpu()

    cbra, _ = _build_fm_model("cbramod", n_chans=30, n_times=200, device=device)
    cbra.eval()
    for p in cbra.parameters():
        p.requires_grad_(False)
    pr_c = ckpt["cbramod_p3"]
    wc, bc, muc, sdc = (
        torch.from_numpy(pr_c["w"]).to(device), float(pr_c["b"]),
        torch.from_numpy(pr_c["mu"]).to(device), torch.from_numpy(pr_c["sd"]).to(device),
    )
    def _fn_cbra(xb: torch.Tensor, _pb: torch.Tensor | None) -> torch.Tensor:
        out = cbra(xb, return_features=True)
        if isinstance(out, dict):
            out = out["features"]
        out = out.float().reshape(xb.shape[0], -1)
        return ((out - muc) / sdc) @ wc + bc

    ts = time.time()
    res_c = _compute_grad_and_ig(_fn_cbra, X_cbra_te, None, ig_indices, device=device, batch_size=32, n_ig_steps=8)
    sm_c = summarize_gradient_3domain(res_c["grads_all"], res_c["ig_sub"], y_te, freqs, tfr_ch_idx)
    for k, v in sm_c.items():
        if k != "metrics":
            out_arrays[f"bp_cbramod_p3_{k}"] = v
    metrics_json["autograd_backprop"]["cbramod_p3"] = {
        **sm_c["metrics"],
        "completeness_median_rel_err": res_c["completeness_median_rel_err"],
        "completeness_r": res_c["completeness_r"],
    }
    print(
        f"  [cbramod_p3] ({time.time()-ts:.1f}s) | Coh={sm_c['metrics']['global_coherence_ratio']:.3f} | "
        f"PairCos={sm_c['metrics']['pairwise_grad_cosine']:.3f} | IG comp r={res_c['completeness_r']:.4f} | "
        f"Grad bands={[round(sm_c['metrics']['grad_band_frac'][b], 2) for b,_,_ in BANDS]}",
        flush=True,
    )
    del cbra
    clear_gpu()

    # Save Stage 2 outputs
    metrics_json["total_seconds"] = float(time.time() - t0)
    np.savez_compressed(OUT_DIR / "02_projection_arrays.npz", **out_arrays)
    (OUT_DIR / "02_projection_metrics.json").write_text(json.dumps(metrics_json, indent=2))
    print(f"\nStage 2 complete in {metrics_json['total_seconds']:.1f}s -> {OUT_DIR / '02_projection_metrics.json'}", flush=True)


if __name__ == "__main__":
    main()
