"""Stage 1: Extract Decision Nodes, Monosemantic Matryoshka SAE Latents, Classical ICA,
and Aligned 3-Domain Neuroscience EEG Tensors (Time, Time-Frequency, Space).

Strictly leak-free N=32 train -> N=8 unseen NeuralBench holdout split on real ERP CORE P3 (N=40).
ZERO synthetic or simulated data.

Outputs (saved in inverse_projection/results/):
  - 01_stage1_summary.json          : Held-out N=8 performance & node validation metrics
  - stage1_probes_and_sae.pt        : Exact linear probe weights, SAE weights, ICA matrices
  - stage1_test_domains.npz         : Aligned unseen N=8 EEG (raw uV, FM inputs, Morlet ERSP/phase,
                                      30-ch bandpowers) + scalar activations of every node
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
import torch.nn as nn
import torch.nn.functional as F
from scipy import signal
from sklearn.decomposition import FastICA
from sklearn.metrics import r2_score, roc_auc_score

ROOT = Path("/Users/fulkanjou/EEGFound")
sys.path.insert(0, str(ROOT))

from benchmark.baselines import _torch_exact_l2_logreg_fit
from benchmark.eeg_data import ERP_CORE_ROOT, NEURALBENCH_TEST_SUBJECTS, load_erpcore_task
from benchmark.foundation_models import (
    FM_SPECS,
    _build_fm_model,
    _preprocess_recording_for_spec,
    _resolve_reve_positions,
    get_device,
)
from benchmark.run_psychophysiology_expansion import _extract_p3_trial_behavior_and_confounds
from mech_interp._mi_utils import clear_gpu, extract_eog_ptp_from_bids, within_subject_demean

mne.set_log_level("ERROR")

OUT_DIR = ROOT / "inverse_projection" / "results"
TFR_CHANNELS = ["Pz", "Cz", "CPz", "Fz", "Fp1", "Fp2", "C3", "C4", "O1", "Oz", "PO8"]
BANDS = [
    ("delta", 0.5, 4.0),
    ("theta", 4.0, 8.0),
    ("alpha", 8.0, 13.0),
    ("beta", 13.0, 30.0),
    ("gamma", 30.0, 75.0),
]


class MatryoshkaSAE(nn.Module):
    """Matryoshka BatchTopK+AuxK SAE with IID training-calibrated JumpReLU inference."""

    def __init__(self, d_in: int = 768, prefixes: tuple[int, ...] = (256, 1024, 2048), k: int = 32):
        super().__init__()
        self.d_in = d_in
        self.prefixes = prefixes
        self.d_dict = prefixes[-1]
        self.k = k
        self.b_dec = nn.Parameter(torch.zeros(d_in))
        self.W_enc = nn.Parameter(torch.empty(d_in, self.d_dict))
        self.b_enc = nn.Parameter(torch.zeros(self.d_dict))
        self.W_dec = nn.Parameter(torch.empty(self.d_dict, d_in))
        self.register_buffer("jump_theta", torch.tensor(0.0, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.W_enc, a=math.sqrt(5))
        with torch.no_grad():
            self.W_dec.copy_(self.W_enc.T)
            self.normalize_decoder()

    @torch.no_grad()
    def normalize_decoder(self) -> None:
        self.W_dec.div_(self.W_dec.norm(dim=-1, keepdim=True).clamp_min(1e-8))

    def pre_acts(self, x: torch.Tensor, prefix_m: int | None = None) -> torch.Tensor:
        m = prefix_m if prefix_m is not None else self.d_dict
        return F.relu((x - self.b_dec) @ self.W_enc[:, :m] + self.b_enc[:m])

    def encode_batch_topk(self, x: torch.Tensor, prefix_m: int | None = None, k_override: int | None = None) -> torch.Tensor:
        m = prefix_m if prefix_m is not None else self.d_dict
        k_use = k_override if k_override is not None else self.k
        pre = self.pre_acts(x, m)
        total_k = min(pre.numel(), pre.shape[0] * k_use)
        flat = pre.reshape(-1)
        vals, idx = torch.topk(flat, k=total_k, sorted=False)
        z = torch.zeros_like(flat)
        z.scatter_(0, idx, vals)
        return z.reshape_as(pre)

    def encode_jumprelu(self, x: torch.Tensor, prefix_m: int | None = None) -> torch.Tensor:
        pre = self.pre_acts(x, prefix_m)
        # Differentiable straight-through above threshold (exact gradient for active units)
        mask = (pre > self.jump_theta).to(pre.dtype)
        return pre * mask

    @torch.no_grad()
    def calibrate_jumprelu(self, X_tr: torch.Tensor, target_l0: float = 32.0, n_sample: int = 32768) -> float:
        idx = torch.randperm(len(X_tr), device=X_tr.device)[: min(n_sample, len(X_tr))]
        pre = self.pre_acts(X_tr[idx])
        k_tot = max(1, min(pre.numel() - 1, int(round(pre.shape[0] * target_l0))))
        vals, _ = torch.topk(pre.reshape(-1), k=k_tot, sorted=True)
        theta = float(vals[-1].item())
        self.jump_theta.fill_(theta)
        return theta

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return z @ self.W_dec[: z.shape[-1]] + self.b_dec


def _fit_ridge_weights(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    alpha: float,
    device: torch.device,
) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    """Fit exact standardized Ridge regression strictly on training split."""
    valid = np.isfinite(y_tr)
    X_v = X_tr[valid]
    y_v = y_tr[valid].astype(np.float64)
    mu = X_v.mean(axis=0, dtype=np.float64).astype(np.float32)
    sd = (X_v.std(axis=0, dtype=np.float64) + 1e-6).astype(np.float32)
    X_t = torch.from_numpy(((X_v - mu) / sd).astype(np.float32)).to(device)
    y_mu = float(y_v.mean())
    y_sd = float(y_v.std() + 1e-8)
    y_t = torch.from_numpy(((y_v - y_mu) / y_sd).astype(np.float32)).to(device)

    n, d = X_t.shape
    if d <= n:
        A = X_t.T @ X_t
        A.diagonal().add_(float(alpha))
        w = torch.linalg.solve(A, (X_t.T @ y_t).unsqueeze(1)).squeeze(1)
    else:
        K = X_t @ X_t.T
        K.diagonal().add_(float(alpha))
        dual = torch.linalg.solve(K, y_t.unsqueeze(1)).squeeze(1)
        w = X_t.T @ dual
    w_np = (w.cpu().numpy().astype(np.float64) * y_sd).astype(np.float32)
    del X_t, y_t
    return w_np, y_mu, mu, sd


def _fit_logreg_probe(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    c: float,
    device: torch.device,
) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    """Fit exact standardized class-balanced L2 logistic regression on training split."""
    mu = X_tr.mean(axis=0, dtype=np.float64).astype(np.float32)
    sd = (X_tr.std(axis=0, dtype=np.float64) + 1e-6).astype(np.float32)
    X_t = torch.from_numpy(((X_tr - mu) / sd).astype(np.float32)).to(device)
    y_t = torch.from_numpy(y_tr.astype(np.float32)).to(device)
    cnt = np.bincount(y_tr.astype(int), minlength=2).astype(np.float64)
    sw = torch.from_numpy(((len(y_tr) / (2.0 * np.maximum(cnt, 1.0)))[y_tr.astype(int)]).astype(np.float32)).to(device)
    w_t, b_t = _torch_exact_l2_logreg_fit(X_t, y_t, sw, c=c, max_iter=120)
    w_np = w_t.cpu().numpy().astype(np.float32)
    b_fl = float(b_t.item())
    del X_t, y_t, sw, w_t, b_t
    return w_np, b_fl, mu, sd


def _apply_linear_probe(X: np.ndarray, w: np.ndarray, b: float, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    return ((X - mu) / sd) @ w + b


def _subject_mean_auroc(y: np.ndarray, scores: np.ndarray, subs: np.ndarray) -> float:
    aucs = []
    for sb in np.unique(subs):
        m = subs == sb
        if len(np.unique(y[m])) == 2:
            aucs.append(float(roc_auc_score(y[m], scores[m])))
    return float(np.mean(aucs))


def _within_sub_corr(a: np.ndarray, b: np.ndarray, subs: np.ndarray) -> float:
    valid = np.isfinite(a) & np.isfinite(b)
    if valid.sum() < 10:
        return 0.0
    ad = within_subject_demean(a[valid], subs[valid])
    bd = within_subject_demean(b[valid], subs[valid])
    denom = float(np.linalg.norm(ad) * np.linalg.norm(bd))
    return float(np.dot(ad, bd) / denom) if denom > 1e-12 else 0.0


def _within_sub_cohen_d(a: np.ndarray, y: np.ndarray, subs: np.ndarray) -> float:
    ds = []
    for sb in np.unique(subs):
        m = subs == sb
        x1 = a[m & (y == 1)]
        x0 = a[m & (y == 0)]
        if len(x1) > 2 and len(x0) > 2:
            s_pool = math.sqrt(0.5 * (float(np.var(x1, ddof=1)) + float(np.var(x0, ddof=1))) + 1e-12)
            ds.append(float((x1.mean() - x0.mean()) / s_pool))
    return float(np.mean(ds)) if ds else 0.0


def _extract_aligned_epochs(raw: mne.io.BaseRaw, event_times_s: np.ndarray, tmin: float, duration: float, sfreq: float) -> np.ndarray:
    data = raw.get_data()
    n_ch, n_tot = data.shape
    n_win = int(round(duration * sfreq))
    out = np.zeros((len(event_times_s), n_ch, n_win), dtype=np.float32)
    for i, t_ev in enumerate(event_times_s):
        s0 = int(round((float(t_ev) + tmin) * sfreq))
        s1 = s0 + n_win
        if s0 >= 0 and s1 <= n_tot:
            out[i] = data[:, s0:s1]
        else:
            src0, src1 = max(0, s0), min(n_tot, s1)
            dst0 = src0 - s0
            if src1 > src0:
                out[i, :, dst0 : dst0 + (src1 - src0)] = data[:, src0:src1]
    return out


def _compute_bandpower_features(X_bb_uv: np.ndarray, sfreq: float = 200.0) -> tuple[np.ndarray, np.ndarray]:
    """Compute 30-ch log10 bandpower (epoch-mean AND 10x100ms bins) in 5 canonical bands."""
    n_tr, n_ch, n_t = X_bb_uv.shape
    n_bands = len(BANDS)
    bp_mean = np.zeros((n_tr, n_ch, n_bands), dtype=np.float32)
    bp_bins = np.zeros((n_tr, n_ch, n_bands, 10), dtype=np.float32)
    for bi, (_bname, f_lo, f_hi) in enumerate(BANDS):
        sos = signal.butter(4, [f_lo, min(f_hi, sfreq / 2.0 - 1.0)], btype="bandpass", fs=sfreq, output="sos")
        xf = signal.sosfiltfilt(sos, X_bb_uv.astype(np.float64), axis=-1)
        pw = xf ** 2
        bp_mean[:, :, bi] = np.log10(np.maximum(pw.mean(axis=-1), 1e-12)).astype(np.float32)
        pw_bin = pw.reshape(n_tr, n_ch, 10, n_t // 10).mean(axis=-1)
        bp_bins[:, :, bi, :] = np.log10(np.maximum(pw_bin, 1e-12)).astype(np.float32)
    return bp_mean, bp_bins


def train_matryoshka_sae(
    tok_tr: np.ndarray,
    tok_te: np.ndarray,
    device: torch.device,
) -> tuple[MatryoshkaSAE, dict[str, Any], np.ndarray, np.ndarray]:
    """Train Matryoshka BatchTopK+AuxK SAE strictly on N=32 training tokens; return IID JumpReLU latents."""
    t0 = time.time()
    n_tr, n_tok, d = tok_tr.shape
    flat_tr = tok_tr.reshape(-1, d)
    flat_te = tok_te.reshape(-1, d)

    tok_mean = flat_tr.mean(axis=0, dtype=np.float64).astype(np.float32)
    tok_rms = float(np.sqrt(np.mean((flat_tr - tok_mean) ** 2, dtype=np.float64)) + 1e-6)
    X_tr_n = torch.from_numpy(((flat_tr - tok_mean) / tok_rms).astype(np.float32)).to(device)
    X_te_n = torch.from_numpy(((flat_te - tok_mean) / tok_rms).astype(np.float32)).to(device)

    torch.manual_seed(42)
    sae = MatryoshkaSAE(d_in=d, prefixes=(256, 1024, 2048), k=32).to(device)
    opt = torch.optim.AdamW(sae.parameters(), lr=1.5e-3, weight_decay=1e-5)

    n_samples = len(X_tr_n)
    batch_sz = 2048
    n_steps = 1200
    last_active = torch.zeros(sae.d_dict, dtype=torch.long, device=device)

    sae.train()
    for step in range(1, n_steps + 1):
        idx = torch.randint(0, n_samples, (batch_sz,), device=device)
        xb = X_tr_n[idx]
        loss_m = 0.0
        for m in sae.prefixes:
            z_m = sae.encode_batch_topk(xb, prefix_m=m, k_override=min(32, m // 8))
            xh_m = sae.decode(z_m)
            loss_m = loss_m + F.mse_loss(xh_m, xb)
        loss_m = loss_m / len(sae.prefixes)

        # AuxK dead-latent resurrection
        z_full = sae.encode_batch_topk(xb, prefix_m=sae.d_dict, k_override=32)
        active = (z_full > 0).any(dim=0)
        last_active[active] = step
        dead = (step - last_active) > 80
        loss_aux = torch.tensor(0.0, device=device)
        if dead.any():
            resid = (xb - sae.decode(z_full)).detach()
            pre_dead = sae.pre_acts(xb) * dead.to(xb.dtype)
            k_aux = min(64, int(dead.sum().item()))
            if k_aux > 0:
                vals, didx = torch.topk(pre_dead, k=k_aux, dim=-1)
                z_aux = torch.zeros_like(pre_dead)
                z_aux.scatter_(-1, didx, vals)
                loss_aux = F.mse_loss(z_aux @ sae.W_dec, resid)

        loss = loss_m + 0.03125 * loss_aux
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sae.normalize_decoder()

    sae.eval()
    theta = sae.calibrate_jumprelu(X_tr_n, target_l0=32.0)

    # Evaluate on unseen N=8 & encode trial-level mean-pooled latents
    with torch.no_grad():
        Z_tr_tok = np.zeros((n_tr, n_tok, sae.d_dict), dtype=np.float32)
        for i in range(0, len(X_tr_n), 4096):
            z_b = sae.encode_jumprelu(X_tr_n[i : i + 4096]).cpu().numpy()
            Z_tr_tok.reshape(-1, sae.d_dict)[i : i + 4096] = z_b

        ss_res, ss_tot, l0_sum = 0.0, 0.0, 0.0
        alive_mask = np.zeros(sae.d_dict, dtype=bool)
        Z_te_tok = np.zeros((len(tok_te), n_tok, sae.d_dict), dtype=np.float32)
        te_mu = X_te_n.mean(dim=0, keepdim=True)
        for i in range(0, len(X_te_n), 4096):
            xb = X_te_n[i : i + 4096]
            z_b = sae.encode_jumprelu(xb)
            xh = sae.decode(z_b)
            ss_res += float(((xb - xh) ** 2).sum().item())
            ss_tot += float(((xb - te_mu) ** 2).sum().item())
            l0_sum += float((z_b > 0).float().sum().item())
            alive_mask |= (z_b > 0).any(dim=0).cpu().numpy()
            Z_te_tok.reshape(-1, sae.d_dict)[i : i + 4096] = z_b.cpu().numpy()

    te_r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
    te_l0 = l0_sum / len(X_te_n)
    stats_dict = {
        "d_dict": sae.d_dict,
        "jump_theta": theta,
        "tok_mean": tok_mean,
        "tok_rms": tok_rms,
        "heldout_r2": float(te_r2),
        "heldout_l0": float(te_l0),
        "heldout_alive_frac": float(alive_mask.mean()),
        "heldout_alive_count": int(alive_mask.sum()),
        "train_seconds": float(time.time() - t0),
    }
    print(
        f"  Matryoshka SAE trained in {stats_dict['train_seconds']:.1f}s | "
        f"Held-out N=8 R^2={te_r2:.4f}, L0={te_l0:.2f}, Alive={stats_dict['heldout_alive_count']}/{sae.d_dict}",
        flush=True,
    )
    del X_tr_n, X_te_n
    # Return trial-mean latents (N, d_dict)
    return sae, stats_dict, Z_tr_tok.mean(axis=1), Z_te_tok.mean(axis=1)


def main() -> None:
    t_start = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = get_device()
    print(f"=== STAGE 1: EXTRACTING NODES, SAE LATENTS, ICA & 3-DOMAIN EEG ({device}) ===", flush=True)

    recs = load_erpcore_task("P3", subjects=list(range(1, 41)))
    ch_names = list(recs[0].ch_names)
    test_names = {f"sub-{n:03d}" for n in NEURALBENCH_TEST_SUBJECTS}
    print(f"Loaded N={len(recs)} P3 subjects ({len(ch_names)} channels). Held-out N=8: {sorted(test_names)}", flush=True)

    # 1. Behavioral + exact raw-BIDS VEOG/HEOG
    beh = _extract_p3_trial_behavior_and_confounds(recs)
    veog_bids, heog_bids = extract_eog_ptp_from_bids(recs, task="P3", tmin=0.0, duration=1.0)
    rt_all = beh["rt_ms"].astype(np.float64)
    alpha_all = beh["tonic_alpha_log"].astype(np.float64)

    # 2. Extract canonical mastoid-referenced ERP (-200..1000 ms, 0.1-30 Hz), broadband (0..1000 ms, 0.1-75 Hz),
    #    Morlet TFR (unseen N=8), and FM-preprocessed inputs for UB, REVE-Large, CBraMod.
    sfreq = 200.0
    freqs = np.linspace(2.0, 56.0, 55)
    n_cycles = np.clip(freqs * 0.35, 2.0, 8.0)
    tfr_ch_idx = [ch_names.index(c) for c in TFR_CHANNELS]
    times_erp_ms = (np.arange(240) / sfreq - 0.2) * 1000.0  # -200..1000 ms (240 samples)
    times_fm_ms = (np.arange(200) / sfreq) * 1000.0         # 0..1000 ms (200 samples)
    bl_mask_240 = times_erp_ms < 0.0
    bl_mask_tfr = (times_erp_ms >= -180.0) & (times_erp_ms <= -40.0)

    erp_tr_l, erp_te_l = [], []
    bb_tr_l, bb_te_l = [], []
    ersp_te_l, phase_te_l = [], []
    ub_x_l, reve_x_l, cbra_x_l = [], [], []
    pos_ub_l, pos_reve_l = [], []
    y_l, sub_l = [], []

    print("\n--- Step 1: Extracting aligned EEG time/frequency tensors & FM inputs across N=40 ---", flush=True)
    for idx_r, r in enumerate(recs):
        is_te = r.subject_id in test_names

        # Canonical mastoid-referenced EEG (identical to funnel_revamp neuroscience presentation)
        raw_ref = r.raw_eeg.copy().resample(sfreq, verbose=False)
        raw_ref.set_eeg_reference(["P9", "P10"], projection=False, verbose=False)

        raw_30 = raw_ref.copy().filter(0.1, 30.0, verbose=False)
        ep_erp = _extract_aligned_epochs(raw_30, r.event_times_s, tmin=-0.2, duration=1.2, sfreq=sfreq) * 1e6
        ep_erp -= ep_erp[:, :, bl_mask_240].mean(axis=-1, keepdims=True)

        raw_bb = raw_ref.copy().filter(0.1, 75.0, verbose=False)
        ep_bb_01 = _extract_aligned_epochs(raw_bb, r.event_times_s, tmin=0.0, duration=1.0, sfreq=sfreq) * 1e6

        if is_te:
            erp_te_l.append(ep_erp)
            bb_te_l.append(ep_bb_01)
            # Padded Morlet TFR (-0.6..1.4s -> crop -0.2..1.0s = 240 samples!) for key 11 electrodes
            ep_pad = _extract_aligned_epochs(raw_bb, r.event_times_s, tmin=-0.6, duration=2.0, sfreq=sfreq) * 1e6
            sub_pad = ep_pad[:, tfr_ch_idx, :].astype(np.float64)
            tfr_c = mne.time_frequency.tfr_array_morlet(
                sub_pad, sfreq=sfreq, freqs=freqs, n_cycles=n_cycles, output="complex", verbose=False
            )[:, :, :, 80:320]  # -200..1000 ms (240 samples)
            pwr = np.abs(tfr_c) ** 2
            # Subject-level baseline normalization (exact neuroscience ERSP dB)
            bl_pow = np.maximum(pwr[:, :, :, bl_mask_tfr].mean(axis=(0, 3), keepdims=True), 1e-24)
            ersp_db = (10.0 * np.log10(np.maximum(pwr, 1e-24) / bl_pow)).astype(np.float32)
            unit_ph = (tfr_c / np.maximum(np.abs(tfr_c), 1e-18)).astype(np.complex64)
            ersp_te_l.append(ersp_db)
            phase_te_l.append(unit_ph)
        else:
            erp_tr_l.append(ep_erp[:, :, 40:240])  # 0..1000 ms for MVPA & ICA training
            bb_tr_l.append(ep_bb_01)

        # Model-specific exact NeuralBench preprocessed inputs [0, 1] s
        X_ub, ys, _ = _preprocess_recording_for_spec(r, FM_SPECS["ub_base"], tmin=0.0, duration=1.0)
        X_rv, _, _ = _preprocess_recording_for_spec(r, FM_SPECS["reve_large"], tmin=0.0, duration=1.0)
        X_cb, _, _ = _preprocess_recording_for_spec(r, FM_SPECS["cbramod"], tmin=0.0, duration=1.0)
        ub_x_l.append(X_ub)
        reve_x_l.append(X_rv)
        cbra_x_l.append(X_cb)

        pos_u = r.mni_pos.astype(np.float32)
        pos_r = _resolve_reve_positions(r.ch_names, r.mni_pos)
        pos_ub_l.append(np.repeat(pos_u[None, :, :], len(ys), axis=0))
        pos_reve_l.append(np.repeat(pos_r[None, :, :], len(ys), axis=0))
        y_l.append(ys)
        sub_l.append(np.full(len(ys), r.subject_id, dtype=object))

        if (idx_r + 1) % 10 == 0:
            print(f"  Preprocessed {idx_r + 1}/40 subjects ({time.time() - t_start:.1f}s)", flush=True)

    X_ub_all = np.concatenate(ub_x_l, 0)
    X_reve_all = np.concatenate(reve_x_l, 0)
    X_cbra_all = np.concatenate(cbra_x_l, 0)
    pos_ub_all = np.concatenate(pos_ub_l, 0)
    pos_reve_all = np.concatenate(pos_reve_l, 0)
    y_all = np.concatenate(y_l, 0)
    s_all = np.concatenate(sub_l, 0)

    te_m = np.isin(s_all, list(test_names))
    tr_m = ~te_m
    y_tr, y_te = y_all[tr_m], y_all[te_m]
    s_tr, s_te = s_all[tr_m], s_all[te_m]

    erp_tr_01 = np.concatenate(erp_tr_l, 0)          # (N_tr, 30, 200) uV
    erp_te_full = np.concatenate(erp_te_l, 0)        # (N_te, 30, 240) uV (-200..1000 ms)
    erp_te_01 = erp_te_full[:, :, 40:240]            # (N_te, 30, 200) uV (0..1000 ms)
    bb_tr_01 = np.concatenate(bb_tr_l, 0)            # (N_tr, 30, 200) uV
    bb_te_01 = np.concatenate(bb_te_l, 0)            # (N_te, 30, 200) uV
    ersp_te_full = np.concatenate(ersp_te_l, 0)      # (N_te, 11, 55, 240) dB
    phase_te_full = np.concatenate(phase_te_l, 0)    # (N_te, 11, 55, 240) complex64

    pz_idx = ch_names.index("Pz")
    win_p3 = (times_fm_ms >= 300.0) & (times_fm_ms <= 600.0)
    pz_p300_tr = erp_tr_01[:, pz_idx, :][:, win_p3].mean(axis=1)
    pz_p300_te = erp_te_01[:, pz_idx, :][:, win_p3].mean(axis=1)

    print("\n--- Step 2: Computing 30-channel canonical bandpower envelopes (tr & te) ---", flush=True)
    bp_tr_mean, bp_tr_bins = _compute_bandpower_features(bb_tr_01, sfreq=sfreq)
    bp_te_mean, bp_te_bins = _compute_bandpower_features(bb_te_01, sfreq=sfreq)

    # 3. Canonical MVPA linear baseline (exact control: 30x200 voltage -> 1 decision node)
    print("\n--- Step 3: Fitting Canonical MVPA & Classical FastICA strictly on N=32 ---", flush=True)
    w_mvpa, b_mvpa, mu_mvpa, sd_mvpa = _fit_logreg_probe(
        erp_tr_01.reshape(len(y_tr), -1), y_tr, c=0.005, device=device
    )
    mvpa_tr_z = _apply_linear_probe(erp_tr_01.reshape(len(y_tr), -1), w_mvpa, b_mvpa, mu_mvpa, sd_mvpa)
    mvpa_te_z = _apply_linear_probe(erp_te_01.reshape(len(y_te), -1), w_mvpa, b_mvpa, mu_mvpa, sd_mvpa)
    mvpa_auroc = _subject_mean_auroc(y_te, mvpa_te_z, s_te)
    print(f"  Canonical MVPA Held-Out N=8 P300 sub-mean AUROC = {mvpa_auroc:.4f}", flush=True)

    # Classical EEG FastICA (n=15) fit on N=32 concatenated trials -> literal textbook Inverse-ICA reference
    rng = np.random.default_rng(42)
    ica_sub_idx = rng.choice(len(erp_tr_01), size=min(2500, len(erp_tr_01)), replace=False)
    X_ica_fit = erp_tr_01[ica_sub_idx].transpose(0, 2, 1).reshape(-1, len(ch_names)).astype(np.float64)
    ica = FastICA(n_components=15, random_state=42, max_iter=500, tol=1e-3)
    ica.fit(X_ica_fit)
    ica_W = ica.components_.astype(np.float32)       # (15, 30) unmixing
    ica_A = ica.mixing_.astype(np.float32)           # (30, 15) mixing columns (scalp topomaps!)
    ica_mean = ica.mean_.astype(np.float32)

    def _project_ica_trials(X_ep: np.ndarray) -> np.ndarray:
        # (N, 30, 200) -> (N, 15, 200)
        Xc = X_ep - ica_mean[None, :, None]
        return np.einsum("kc,nct->nkt", ica_W, Xc, optimize=True).astype(np.float32)

    S_ica_tr = _project_ica_trials(erp_tr_01)
    S_ica_te = _project_ica_trials(erp_te_01)
    # Scalar component activities per trial:
    #  - P300 IC: mean in 300-600 ms
    #  - Blink IC: peak-to-peak amplitude in 0-1000 ms
    #  - Alpha IC: log alpha power (8-13 Hz)
    ica_p3_tr = S_ica_tr[:, :, win_p3].mean(axis=-1)
    ica_p3_te = S_ica_te[:, :, win_p3].mean(axis=-1)
    ica_ptp_tr = np.ptp(S_ica_tr, axis=-1)
    ica_ptp_te = np.ptp(S_ica_te, axis=-1)
    sos_a = signal.butter(4, [8.0, 13.0], btype="bandpass", fs=sfreq, output="sos")
    ica_alp_tr = np.log10(np.maximum(signal.sosfiltfilt(sos_a, S_ica_tr.astype(np.float64), axis=-1) ** 2, 1e-12).mean(axis=-1))
    ica_alp_te = np.log10(np.maximum(signal.sosfiltfilt(sos_a, S_ica_te.astype(np.float64), axis=-1) ** 2, 1e-12).mean(axis=-1))

    # Select best P300, Blink, Alpha ICs strictly on N=32!
    ic_p3_scores = [abs(_within_sub_cohen_d(ica_p3_tr[:, k], y_tr, s_tr)) for k in range(15)]
    ic_bl_scores = [abs(_within_sub_corr(ica_ptp_tr[:, k], veog_bids[tr_m], s_tr)) for k in range(15)]
    ic_al_scores = [abs(_within_sub_corr(ica_alp_tr[:, k], alpha_all[tr_m], s_tr)) for k in range(15)]
    idx_ic_blink = int(np.argmax(ic_bl_scores))
    # Ensure P300 IC is distinct from Blink IC
    p3_ord = np.argsort(ic_p3_scores)[::-1]
    idx_ic_p3 = int(next(k for k in p3_ord if k != idx_ic_blink))
    al_ord = np.argsort(ic_al_scores)[::-1]
    idx_ic_alpha = int(next(k for k in al_ord if k not in (idx_ic_blink, idx_ic_p3)))

    # Orient ICA component polarities positively on N=32 training set
    sign_ic_p3 = 1.0 if _within_sub_cohen_d(ica_p3_tr[:, idx_ic_p3], y_tr, s_tr) >= 0 else -1.0
    sign_ic_bl = 1.0 if _within_sub_corr(S_ica_tr[:, idx_ic_blink, :].mean(axis=-1), veog_bids[tr_m], s_tr) >= 0 else -1.0
    ica_p3_node_te = (sign_ic_p3 * ica_p3_te[:, idx_ic_p3]).astype(np.float32)
    ica_blink_node_te = ica_ptp_te[:, idx_ic_blink].astype(np.float32)
    ica_alpha_node_te = ica_alp_te[:, idx_ic_alpha].astype(np.float32)
    print(
        f"  Classical FastICA selected on N=32 -> Unseen N=8: "
        f"IC-P300 #{idx_ic_p3} (d={_within_sub_cohen_d(ica_p3_node_te, y_te, s_te):+.3f}, AUROC={_subject_mean_auroc(y_te, ica_p3_node_te, s_te):.4f}), "
        f"IC-Blink #{idx_ic_blink} (VEOG r={_within_sub_corr(ica_blink_node_te, veog_bids[te_m], s_te):+.3f}), "
        f"IC-Alpha #{idx_ic_alpha} (Alpha r={_within_sub_corr(ica_alpha_node_te, alpha_all[te_m], s_te):+.3f})",
        flush=True,
    )

    # 4. Universal-Brain (ub_base): Extract tokens, fit P3/VEOG/RT probes + Matryoshka SAE
    print("\n--- Step 4: Extracting Universal-Brain tokens, probes & Matryoshka SAE ---", flush=True)
    ub, _ = _build_fm_model("ub_base", n_chans=30, n_times=200, device=device)
    ub.eval()
    ub_toks = np.zeros((len(y_all), 60, 768), dtype=np.float32)
    with torch.no_grad():
        for i in range(0, len(y_all), 64):
            xb = torch.from_numpy(X_ub_all[i : i + 64]).to(device)
            pb = torch.from_numpy(pos_ub_all[i : i + 64]).to(device)
            ub_toks[i : i + 64] = ub(x=xb, channel_positions=pb).float().cpu().numpy()
    del ub
    clear_gpu()

    ub_flat = ub_toks.reshape(len(y_all), -1)
    w_ub_p3, b_ub_p3, mu_ub, sd_ub = _fit_logreg_probe(ub_flat[tr_m], y_tr, c=0.01, device=device)
    ub_p3_te_z = _apply_linear_probe(ub_flat[te_m], w_ub_p3, b_ub_p3, mu_ub, sd_ub)
    ub_p3_tr_z = _apply_linear_probe(ub_flat[tr_m], w_ub_p3, b_ub_p3, mu_ub, sd_ub)

    w_ub_veog, b_ub_veog, mu_ub_v, sd_ub_v = _fit_ridge_weights(ub_flat[tr_m], veog_bids[tr_m], alpha=25000.0, device=device)
    ub_veog_tr_z = _apply_linear_probe(ub_flat[tr_m], w_ub_veog, b_ub_veog, mu_ub_v, sd_ub_v)
    ub_veog_te_z = _apply_linear_probe(ub_flat[te_m], w_ub_veog, b_ub_veog, mu_ub_v, sd_ub_v)

    w_ub_rt, b_ub_rt, mu_ub_rt, sd_ub_rt = _fit_ridge_weights(
        ub_flat[tr_m], within_subject_demean(rt_all[tr_m], s_tr), alpha=50000.0, device=device
    )
    ub_rt_te_z = _apply_linear_probe(ub_flat[te_m], w_ub_rt, b_ub_rt, mu_ub_rt, sd_ub_rt)

    ub_p3_auroc = _subject_mean_auroc(y_te, ub_p3_te_z, s_te)
    ub_veog_r2 = float(r2_score(veog_bids[te_m], ub_veog_te_z))
    ub_veog_r_ws = _within_sub_corr(ub_veog_te_z, veog_bids[te_m], s_te)
    ub_rt_r_ws = _within_sub_corr(ub_rt_te_z, rt_all[te_m], s_te)
    print(
        f"  Universal-Brain Held-Out N=8: P300 sub-mean AUROC={ub_p3_auroc:.4f} | "
        f"VEOG R^2={ub_veog_r2:.4f} (r_ws={ub_veog_r_ws:+.3f}) | RT r_ws={ub_rt_r_ws:+.3f}",
        flush=True,
    )

    # Train Matryoshka SAE strictly on N=32 UB tokens & pick monosemantic latents on N=32
    sae, sae_stats, Z_sae_tr, Z_sae_te = train_matryoshka_sae(ub_toks[tr_m], ub_toks[te_m], device=device)

    # Fast vectorized within-subject correlation on N=32 for all 2048 latents
    def _vec_ws_corr(Z: np.ndarray, target: np.ndarray, subs: np.ndarray) -> np.ndarray:
        valid = np.isfinite(target)
        Zv = within_subject_demean(Z[valid], subs[valid])
        tv = within_subject_demean(target[valid], subs[valid])
        zn = np.linalg.norm(Zv, axis=0)
        tn = float(np.linalg.norm(tv))
        out = np.zeros(Z.shape[1], dtype=np.float64)
        ok = zn > 1e-9
        out[ok] = (Zv[:, ok].T @ tv) / (zn[ok] * max(tn, 1e-12))
        return out

    tr_r_p3 = _vec_ws_corr(Z_sae_tr, y_tr.astype(np.float64), s_tr)
    tr_r_pz = _vec_ws_corr(Z_sae_tr, pz_p300_tr, s_tr)
    tr_r_veog = _vec_ws_corr(Z_sae_tr, veog_bids[tr_m], s_tr)
    tr_r_alpha = _vec_ws_corr(Z_sae_tr, alpha_all[tr_m], s_tr)
    # Require minimum firing frequency on training set so latent is genuinely active
    tr_fire_frac = (Z_sae_tr > 0).mean(axis=0)
    eligible = tr_fire_frac > 0.05

    # Zero-leakage selection strictly on N=32:
    # 1. SAE-P300: strong positive P300 & Pz correlation, minimal ocular leakage
    p3_mask = eligible & (np.abs(tr_r_veog) < 0.08) & (tr_r_p3 > 0) & (tr_r_pz > 0)
    p3_score = np.where(p3_mask, tr_r_p3 + 0.5 * tr_r_pz, -1e9)
    sae_idx_p300 = int(np.argmax(p3_score))

    # 2. SAE-VEOG: highest positive VEOG correlation
    veog_score = np.where(eligible, tr_r_veog, -1e9)
    sae_idx_veog = int(np.argmax(veog_score))

    # 3. SAE-Alpha: highest positive tonic alpha correlation, minimal ocular leakage
    alp_mask = eligible & (np.abs(tr_r_veog) < 0.08)
    alp_score = np.where(alp_mask, tr_r_alpha, -1e9)
    sae_idx_alpha = int(np.argmax(alp_score))

    sae_p300_tr_z = Z_sae_tr[:, sae_idx_p300].astype(np.float32)
    sae_veog_tr_z = Z_sae_tr[:, sae_idx_veog].astype(np.float32)
    sae_alpha_tr_z = Z_sae_tr[:, sae_idx_alpha].astype(np.float32)
    sae_p300_te_z = Z_sae_te[:, sae_idx_p300].astype(np.float32)
    sae_veog_te_z = Z_sae_te[:, sae_idx_veog].astype(np.float32)
    sae_alpha_te_z = Z_sae_te[:, sae_idx_alpha].astype(np.float32)
    print(
        f"  Zero-leakage SAE Latents (selected on N=32 -> unseen N=8):\n"
        f"    SAE-P300  #{sae_idx_p300}: train r_p3={tr_r_p3[sae_idx_p300]:+.3f} -> test d={_within_sub_cohen_d(sae_p300_te_z, y_te, s_te):+.3f}, "
        f"test r_pz={_within_sub_corr(sae_p300_te_z, pz_p300_te, s_te):+.3f}, test r_veog={_within_sub_corr(sae_p300_te_z, veog_bids[te_m], s_te):+.3f}\n"
        f"    SAE-VEOG  #{sae_idx_veog}: train r_veog={tr_r_veog[sae_idx_veog]:+.3f} -> test r_veog={_within_sub_corr(sae_veog_te_z, veog_bids[te_m], s_te):+.3f}, "
        f"test d_p3={_within_sub_cohen_d(sae_veog_te_z, y_te, s_te):+.3f}\n"
        f"    SAE-Alpha #{sae_idx_alpha}: train r_alp={tr_r_alpha[sae_idx_alpha]:+.3f} -> test r_alp={_within_sub_corr(sae_alpha_te_z, alpha_all[te_m], s_te):+.3f}, "
        f"test r_veog={_within_sub_corr(sae_alpha_te_z, veog_bids[te_m], s_te):+.3f}",
        flush=True,
    )
    del ub_toks, ub_flat, Z_sae_tr, Z_sae_te

    # 5. REVE-Large: Extract tokens & fit P3/VEOG probes strictly on N=32
    print("\n--- Step 5: Extracting REVE-Large tokens & probes ---", flush=True)
    reve, _ = _build_fm_model("reve_large", n_chans=30, n_times=200, device=device)
    reve.eval()
    reve_flat = np.zeros((len(y_all), 30 * 1216), dtype=np.float32)
    with torch.no_grad():
        for i in range(0, len(y_all), 32):
            xb = torch.from_numpy(X_reve_all[i : i + 32]).to(device)
            pb = torch.from_numpy(pos_reve_all[i : i + 32]).to(device)
            out = reve(xb, pos=pb, return_features=True)["features"]
            reve_flat[i : i + 32] = out.reshape(xb.shape[0], -1).float().cpu().numpy()
    del reve
    clear_gpu()
    w_reve_p3, b_reve_p3, mu_reve, sd_reve = _fit_logreg_probe(reve_flat[tr_m], y_tr, c=0.01, device=device)
    reve_p3_tr_z = _apply_linear_probe(reve_flat[tr_m], w_reve_p3, b_reve_p3, mu_reve, sd_reve)
    reve_p3_te_z = _apply_linear_probe(reve_flat[te_m], w_reve_p3, b_reve_p3, mu_reve, sd_reve)
    w_reve_veog, b_reve_veog, mu_reve_v, sd_reve_v = _fit_ridge_weights(reve_flat[tr_m], veog_bids[tr_m], alpha=25000.0, device=device)
    reve_veog_te_z = _apply_linear_probe(reve_flat[te_m], w_reve_veog, b_reve_veog, mu_reve_v, sd_reve_v)
    reve_p3_auroc = _subject_mean_auroc(y_te, reve_p3_te_z, s_te)
    reve_veog_r2 = float(r2_score(veog_bids[te_m], reve_veog_te_z))
    print(f"  REVE-Large Held-Out N=8: P300 sub-mean AUROC={reve_p3_auroc:.4f} | VEOG R^2={reve_veog_r2:.4f}", flush=True)
    del reve_flat

    # 6. CBraMod: Extract tokens & fit P3/VEOG probes strictly on N=32
    print("\n--- Step 6: Extracting CBraMod tokens & probes ---", flush=True)
    cbra, _ = _build_fm_model("cbramod", n_chans=30, n_times=200, device=device)
    cbra.eval()
    cbra_flat = np.zeros((len(y_all), 30 * 200), dtype=np.float32)
    with torch.no_grad():
        for i in range(0, len(y_all), 64):
            xb = torch.from_numpy(X_cbra_all[i : i + 64]).to(device)
            out = cbra(xb, return_features=True)
            if isinstance(out, dict):
                out = out["features"]
            cbra_flat[i : i + 64] = out.reshape(xb.shape[0], -1).float().cpu().numpy()
    del cbra
    clear_gpu()
    w_cbra_p3, b_cbra_p3, mu_cbra, sd_cbra = _fit_logreg_probe(cbra_flat[tr_m], y_tr, c=0.01, device=device)
    cbra_p3_tr_z = _apply_linear_probe(cbra_flat[tr_m], w_cbra_p3, b_cbra_p3, mu_cbra, sd_cbra)
    cbra_p3_te_z = _apply_linear_probe(cbra_flat[te_m], w_cbra_p3, b_cbra_p3, mu_cbra, sd_cbra)
    w_cbra_veog, b_cbra_veog, mu_cbra_v, sd_cbra_v = _fit_ridge_weights(cbra_flat[tr_m], veog_bids[tr_m], alpha=5000.0, device=device)
    cbra_veog_te_z = _apply_linear_probe(cbra_flat[te_m], w_cbra_veog, b_cbra_veog, mu_cbra_v, sd_cbra_v)
    cbra_p3_auroc = _subject_mean_auroc(y_te, cbra_p3_te_z, s_te)
    cbra_veog_r2 = float(r2_score(veog_bids[te_m], cbra_veog_te_z))
    print(f"  CBraMod Held-Out N=8: P300 sub-mean AUROC={cbra_p3_auroc:.4f} | VEOG R^2={cbra_veog_r2:.4f}", flush=True)
    del cbra_flat

    # 7. Save all artifacts cleanly
    print("\n--- Step 7: Saving Stage 1 probes, SAE checkpoint & unseen N=8 domain tensors ---", flush=True)
    torch.save(
        {
            "ch_names": ch_names,
            "mvpa_p3": {"w": w_mvpa, "b": b_mvpa, "mu": mu_mvpa, "sd": sd_mvpa},
            "ub_p3": {"w": w_ub_p3, "b": b_ub_p3, "mu": mu_ub, "sd": sd_ub},
            "ub_veog": {"w": w_ub_veog, "b": b_ub_veog, "mu": mu_ub_v, "sd": sd_ub_v},
            "ub_rt": {"w": w_ub_rt, "b": b_ub_rt, "mu": mu_ub_rt, "sd": sd_ub_rt},
            "reve_p3": {"w": w_reve_p3, "b": b_reve_p3, "mu": mu_reve, "sd": sd_reve},
            "reve_veog": {"w": w_reve_veog, "b": b_reve_veog, "mu": mu_reve_v, "sd": sd_reve_v},
            "cbramod_p3": {"w": w_cbra_p3, "b": b_cbra_p3, "mu": mu_cbra, "sd": sd_cbra},
            "cbramod_veog": {"w": w_cbra_veog, "b": b_cbra_veog, "mu": mu_cbra_v, "sd": sd_cbra_v},
            "sae_state_dict": {k: v.cpu() for k, v in sae.state_dict().items()},
            "sae_tok_mean": sae_stats["tok_mean"],
            "sae_tok_rms": sae_stats["tok_rms"],
            "sae_selected": {"p300": sae_idx_p300, "veog": sae_idx_veog, "alpha": sae_idx_alpha},
            "ica": {
                "W": ica_W,
                "A": ica_A,
                "mean": ica_mean,
                "idx_p3": idx_ic_p3,
                "idx_blink": idx_ic_blink,
                "idx_alpha": idx_ic_alpha,
                "sign_p3": sign_ic_p3,
                "sign_blink": sign_ic_bl,
            },
        },
        OUT_DIR / "stage1_probes_and_sae.pt",
    )

    np.savez_compressed(
        OUT_DIR / "stage1_test_domains.npz",
        ch_names=np.asarray(ch_names),
        tfr_ch_names=np.asarray(TFR_CHANNELS),
        times_erp_ms=times_erp_ms.astype(np.float32),
        times_fm_ms=times_fm_ms.astype(np.float32),
        freqs_hz=freqs.astype(np.float32),
        y_te=y_te.astype(np.int64),
        s_te=s_te.astype(str),
        veog_te=veog_bids[te_m].astype(np.float32),
        heog_te=heog_bids[te_m].astype(np.float32),
        rt_te=rt_all[te_m].astype(np.float32),
        alpha_te=alpha_all[te_m].astype(np.float32),
        pz_p300_te=pz_p300_te.astype(np.float32),
        # Aligned EEG representations on unseen N=8
        erp_te_full=erp_te_full.astype(np.float32),        # (N_te, 30, 240) -200..1000 ms uV
        bb_te_01=bb_te_01.astype(np.float32),              # (N_te, 30, 200) 0..1000 ms uV
        ersp_te_full=ersp_te_full.astype(np.float32),      # (N_te, 11, 55, 240) dB
        phase_te_real=phase_te_full.real.astype(np.float32),
        phase_te_imag=phase_te_full.imag.astype(np.float32),
        bp_te_mean=bp_te_mean.astype(np.float32),          # (N_te, 30, 5)
        bp_te_bins=bp_te_bins.astype(np.float32),          # (N_te, 30, 5, 10)
        # Model-specific exact inputs on unseen N=8
        X_ub_te=X_ub_all[te_m].astype(np.float32),
        pos_ub_te=pos_ub_all[te_m].astype(np.float32),
        X_reve_te=X_reve_all[te_m].astype(np.float32),
        pos_reve_te=pos_reve_all[te_m].astype(np.float32),
        X_cbra_te=X_cbra_all[te_m].astype(np.float32),
        # Also save small N=32 summary arrays needed for strict out-of-sample surrogate training in Stage 3
        y_tr=y_tr.astype(np.int64),
        s_tr=s_tr.astype(str),
        erp_tr_01=erp_tr_01.astype(np.float32),
        bp_tr_bins=bp_tr_bins.astype(np.float32),
        ub_p3_tr_z=ub_p3_tr_z.astype(np.float32),
        ub_veog_tr_z=ub_veog_tr_z.astype(np.float32),
        mvpa_tr_z=mvpa_tr_z.astype(np.float32),
        reve_p3_tr_z=reve_p3_tr_z.astype(np.float32),
        cbramod_p3_tr_z=cbra_p3_tr_z.astype(np.float32),
        sae_p300_tr_z=sae_p300_tr_z.astype(np.float32),
        sae_veog_tr_z=sae_veog_tr_z.astype(np.float32),
        sae_alpha_tr_z=sae_alpha_tr_z.astype(np.float32),
        # Scalar node activations on unseen N=8
        node_mvpa_p3=mvpa_te_z.astype(np.float32),
        node_ub_p3=ub_p3_te_z.astype(np.float32),
        node_ub_veog=ub_veog_te_z.astype(np.float32),
        node_ub_rt=ub_rt_te_z.astype(np.float32),
        node_sae_p300=sae_p300_te_z.astype(np.float32),
        node_sae_veog=sae_veog_te_z.astype(np.float32),
        node_sae_alpha=sae_alpha_te_z.astype(np.float32),
        node_reve_p3=reve_p3_te_z.astype(np.float32),
        node_reve_veog=reve_veog_te_z.astype(np.float32),
        node_cbramod_p3=cbra_p3_te_z.astype(np.float32),
        node_cbramod_veog=cbra_veog_te_z.astype(np.float32),
        node_ica_p3=ica_p3_node_te.astype(np.float32),
        node_ica_blink=ica_blink_node_te.astype(np.float32),
        node_ica_alpha=ica_alpha_node_te.astype(np.float32),
    )

    summary = {
        "n_train_subjects": 32,
        "n_test_subjects": 8,
        "n_train_trials": int(tr_m.sum()),
        "n_test_trials": int(te_m.sum()),
        "heldout_test_subjects": sorted(test_names),
        "models_heldout_n8": {
            "canonical_mvpa": {
                "p3_sub_auroc": mvpa_auroc,
                "p3_pooled_auroc": float(roc_auc_score(y_te, mvpa_te_z)),
                "p3_ws_cohen_d": _within_sub_cohen_d(mvpa_te_z, y_te, s_te),
                "veog_ws_r": _within_sub_corr(mvpa_te_z, veog_bids[te_m], s_te),
                "pz_p300_ws_r": _within_sub_corr(mvpa_te_z, pz_p300_te, s_te),
            },
            "universal_brain": {
                "p3_sub_auroc": ub_p3_auroc,
                "p3_pooled_auroc": float(roc_auc_score(y_te, ub_p3_te_z)),
                "p3_ws_cohen_d": _within_sub_cohen_d(ub_p3_te_z, y_te, s_te),
                "p3_veog_ws_r": _within_sub_corr(ub_p3_te_z, veog_bids[te_m], s_te),
                "p3_pz_p300_ws_r": _within_sub_corr(ub_p3_te_z, pz_p300_te, s_te),
                "p3_alpha_ws_r": _within_sub_corr(ub_p3_te_z, alpha_all[te_m], s_te),
                "veog_r2": ub_veog_r2,
                "veog_ws_r": ub_veog_r_ws,
                "rt_ws_r": ub_rt_r_ws,
            },
            "reve_large": {
                "p3_sub_auroc": reve_p3_auroc,
                "p3_pooled_auroc": float(roc_auc_score(y_te, reve_p3_te_z)),
                "p3_ws_cohen_d": _within_sub_cohen_d(reve_p3_te_z, y_te, s_te),
                "p3_pz_p300_ws_r": _within_sub_corr(reve_p3_te_z, pz_p300_te, s_te),
                "veog_r2": reve_veog_r2,
                "veog_ws_r": _within_sub_corr(reve_veog_te_z, veog_bids[te_m], s_te),
            },
            "cbramod": {
                "p3_sub_auroc": cbra_p3_auroc,
                "p3_pooled_auroc": float(roc_auc_score(y_te, cbra_p3_te_z)),
                "p3_ws_cohen_d": _within_sub_cohen_d(cbra_p3_te_z, y_te, s_te),
                "p3_pz_p300_ws_r": _within_sub_corr(cbra_p3_te_z, pz_p300_te, s_te),
                "veog_r2": cbra_veog_r2,
                "veog_ws_r": _within_sub_corr(cbra_veog_te_z, veog_bids[te_m], s_te),
            },
        },
        "sae_matryoshka": {
            "d_dict": sae_stats["d_dict"],
            "heldout_r2": sae_stats["heldout_r2"],
            "heldout_l0": sae_stats["heldout_l0"],
            "heldout_alive_count": sae_stats["heldout_alive_count"],
            "heldout_alive_frac": sae_stats["heldout_alive_frac"],
            "selected_latents": {
                "p300": {
                    "index": sae_idx_p300,
                    "train_r_p3": float(tr_r_p3[sae_idx_p300]),
                    "test_cohen_d": _within_sub_cohen_d(sae_p300_te_z, y_te, s_te),
                    "test_auroc": _subject_mean_auroc(y_te, sae_p300_te_z, s_te),
                    "test_r_pz": _within_sub_corr(sae_p300_te_z, pz_p300_te, s_te),
                    "test_r_veog": _within_sub_corr(sae_p300_te_z, veog_bids[te_m], s_te),
                    "test_r_alpha": _within_sub_corr(sae_p300_te_z, alpha_all[te_m], s_te),
                },
                "veog": {
                    "index": sae_idx_veog,
                    "train_r_veog": float(tr_r_veog[sae_idx_veog]),
                    "test_r_veog": _within_sub_corr(sae_veog_te_z, veog_bids[te_m], s_te),
                    "test_cohen_d_p3": _within_sub_cohen_d(sae_veog_te_z, y_te, s_te),
                },
                "alpha": {
                    "index": sae_idx_alpha,
                    "train_r_alpha": float(tr_r_alpha[sae_idx_alpha]),
                    "test_r_alpha": _within_sub_corr(sae_alpha_te_z, alpha_all[te_m], s_te),
                    "test_r_veog": _within_sub_corr(sae_alpha_te_z, veog_bids[te_m], s_te),
                },
            },
        },
        "classical_ica": {
            "n_components": 15,
            "idx_p3": idx_ic_p3,
            "idx_blink": idx_ic_blink,
            "idx_alpha": idx_ic_alpha,
            "test_ic_p3_auroc": _subject_mean_auroc(y_te, ica_p3_node_te, s_te),
            "test_ic_p3_cohen_d": _within_sub_cohen_d(ica_p3_node_te, y_te, s_te),
            "test_ic_blink_r_veog": _within_sub_corr(ica_blink_node_te, veog_bids[te_m], s_te),
            "test_ic_alpha_r_alpha": _within_sub_corr(ica_alpha_node_te, alpha_all[te_m], s_te),
        },
        "total_seconds": float(time.time() - t_start),
    }
    (OUT_DIR / "01_stage1_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nStage 1 complete in {summary['total_seconds']:.1f}s -> {OUT_DIR / '01_stage1_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
