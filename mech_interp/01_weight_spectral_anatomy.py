"""Pillar 1 (V3 Adversarially Verified): Weight-Space Spectroscopy & HTSR Heavy-Tail Anatomy.

Inspects the actual learned weights of open EEG foundation models vs. properly initialized random baselines:
  1. REVE-Large (390M): Exact one-sided Parseval FFT spectroscopy (interior bins x2, half-open [f0, f1) bands)
     of all 1,216 learned 1.0 s temporal patch filters (to_patch_embedding.0.weight, 1216 x 200 @ 200 Hz).
  2. Universal-Brain (85M):
     - Exact linear FFT of conv0 filter bank (128 x 9, prior to GroupNorm / stride-5 aliasing) vs. random init.
     - Nonlinear full-stem perturbation sensitivity sweep (with safe GroupNorm-preserving random init).
     - Parameter-free 3D Fourier position encoding analytical documentation (non-learned).
  3. CBraMod (4.9M): Direct 0-100 Hz bin L2 norm profile of spectral_proj.0.weight (200 x 101).
  4. Heavy-Tail Self-Regularization (HTSR) Audit (Martin & Mahoney 2021):
     - Splits stacked QKV (chunk 3) and GEGLU (chunk 2) projections into true component matrices before SVD.
     - Uses Clauset-Shalizi-Newman (CSN) KS-optimal lambda_min MLE (no fixed-k bias).
     - Reports Marchenko-Pastur shape-matched delta_norm_eff_rank (removing aspect-ratio Q bias).
     - Includes LUNA-Huge's 24 main attention output projections (`blocks.*.attn.proj`) and separates `cross_attn`.
"""

from __future__ import annotations

import gc
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from benchmark.eeg_data import load_erpcore_task
from benchmark.foundation_models import _build_fm_model
from mech_interp._mi_utils import reset_weights_randomly_safe

OUT_DIR = Path(os.environ.get("MI_RESULTS_DIR", str(ROOT / "mech_interp" / "results")))

# Cache Marchenko-Pastur random-matrix baselines by (min_dim, max_dim) for fast, exact aspect-ratio adjustment
_MP_CACHE: dict[tuple[int, int], tuple[float, float]] = {}


def _mp_baseline(rows: int, cols: int) -> tuple[float, float]:
    """Monte-Carlo (3-seed mean) Marchenko-Pastur baseline (norm_eff_rank, stable_rank) for exact matrix shape."""
    m, n = min(rows, cols), max(rows, cols)
    key = (m, n)
    if key not in _MP_CACHE:
        rng = np.random.default_rng(10000 + m * 31 + n)
        ers, srs = [], []
        for _ in range(3):
            G = rng.standard_normal((m, n))
            s = np.linalg.svd(G, compute_uv=False)
            p = s / np.sum(s)
            er = float(np.exp(-np.sum(p * np.log(p + 1e-15))) / m)
            ev = s ** 2
            sr = float(np.sum(ev) / (ev[0] + 1e-15))
            ers.append(er)
            srs.append(sr)
        _MP_CACHE[key] = (float(np.mean(ers)), float(np.mean(srs)))
    return _MP_CACHE[key]


def _csn_powerlaw_alpha(ev_desc: np.ndarray) -> tuple[float, float, int]:
    """Clauset-Shalizi-Newman (2009) / WeightWatcher KS-optimal Hill MLE for heavy-tail exponent alpha.

    Searches candidate tail sizes k in [min_k, max_k] and picks the lambda_min minimizing the
    Kolmogorov-Smirnov distance D_KS between empirical tail CDF and fitted power law.
    """
    n_ev = len(ev_desc)
    min_k = min(20, max(10, n_ev // 5))
    max_k = min(n_ev - 2, max(min_k + 1, int(0.85 * n_ev)))
    if max_k <= min_k:
        return float("nan"), float("nan"), 0

    # Evaluate grid of up to 80 evenly spaced candidate tail sizes for crisp speed + accuracy
    ks = np.unique(np.linspace(min_k, max_k, num=min(80, max_k - min_k + 1), dtype=int))
    best_ks = float("inf")
    best_alpha = float("nan")
    best_k = 0
    log_ev = np.log(ev_desc + 1e-30)

    for k in ks:
        lam_min_log = log_ev[k - 1]
        diffs = log_ev[:k] - lam_min_log
        denom = float(np.sum(diffs[:-1]))
        if denom <= 1e-12:
            continue
        alpha = 1.0 + (k - 1) / denom
        if not np.isfinite(alpha) or alpha <= 1.01 or alpha > 20.0:
            continue
        # Continuous power-law CDF evaluated on ascending tail: F(x) = 1 - (x / x_min)^(-(alpha - 1))
        # For descending ev[:k], survival prob S_emp(i) = (i + 1) / k vs S_fit(i) = exp(-(alpha - 1) * diffs[i])
        s_fit = np.exp(-(alpha - 1.0) * diffs)
        s_emp = np.arange(1, k + 1, dtype=np.float64) / float(k)
        ks_dist = float(np.max(np.abs(s_emp - s_fit)))
        if ks_dist < best_ks:
            best_ks = ks_dist
            best_alpha = float(alpha)
            best_k = int(k)

    return min(best_alpha, 15.0) if np.isfinite(best_alpha) else float("nan"), best_ks, best_k


def _weight_spectral_metrics(W: np.ndarray) -> dict[str, float]:
    """Compute CSN HTSR alpha, KS fit distance, effective rank, MP-adjusted delta_norm_eff_rank, and stable rank."""
    W2 = W.reshape(W.shape[0], -1).astype(np.float64)
    if min(W2.shape) < 16:
        return {}
    s = np.linalg.svd(W2, compute_uv=False)
    s = s[s > 1e-12]
    if len(s) < 16:
        return {}
    ev = s ** 2
    p = s / np.sum(s)
    eff_rank = float(np.exp(-np.sum(p * np.log(p + 1e-15))))
    norm_eff_rank = eff_rank / float(min(W2.shape))
    stable_rank = float(np.sum(ev) / (ev[0] + 1e-15))
    mp_er, mp_sr = _mp_baseline(W2.shape[0], W2.shape[1])
    alpha, ks_d, n_tail = _csn_powerlaw_alpha(ev)
    return {
        "rows": int(W2.shape[0]),
        "cols": int(W2.shape[1]),
        "aspect_ratio_q": float(max(W2.shape) / min(W2.shape)),
        "alpha": alpha,
        "ks_distance": ks_d,
        "n_tail": n_tail,
        "eff_rank": eff_rank,
        "norm_eff_rank": norm_eff_rank,
        "mp_norm_eff_rank": mp_er,
        "delta_norm_eff_rank": norm_eff_rank - mp_er,
        "stable_rank": stable_rank,
        "mp_stable_rank": mp_sr,
        "stable_rank_ratio_vs_mp": stable_rank / (mp_sr + 1e-12),
        "spectral_norm": float(s[0]),
        "top5_energy": float(np.sum(ev[:5]) / np.sum(ev)),
    }


def _analyze_reve_patch_filters(model: torch.nn.Module) -> dict[str, Any]:
    """Exact one-sided Parseval FFT spectroscopy of REVE-Large's 1,216 x 200 learned temporal patch filters (200 Hz)."""
    W = model.to_patch_embedding[0].weight.detach().cpu().float().numpy()  # (1216, 200)
    freqs = np.fft.rfftfreq(W.shape[1], d=1.0 / 200.0)  # 0..100 Hz (1 Hz bins)
    spec = np.abs(np.fft.rfft(W, axis=1)) ** 2  # (1216, 101)
    # Exact one-sided Parseval weighting: multiply interior bins (1..N/2-1) by 2.0 so DC & Nyquist are NOT 2x inflated!
    spec[:, 1:-1] *= 2.0
    spec_norm = spec / (np.sum(spec, axis=1, keepdims=True) + 1e-12)
    mean_spec = spec_norm.mean(axis=0)
    peak_freqs = freqs[np.argmax(spec[:, 1:], axis=1) + 1]  # exclude DC

    # Disjoint half-open [f0, f1) frequency bands (zero boundary double-counting!)
    bands = [
        ("dc_0", 0.0, 0.5),
        ("delta_0.5_4", 0.5, 4.0),
        ("theta_4_8", 4.0, 8.0),
        ("alpha_8_13", 8.0, 13.0),
        ("beta_13_30", 13.0, 30.0),
        ("low_gamma_30_48", 30.0, 48.0),
        ("line50_48_52", 48.0, 52.0),
        ("mid_gamma_52_58", 52.0, 58.0),
        ("line60_58_62", 58.0, 62.0),
        ("high_gamma_62_95", 62.0, 95.0),
        ("ultra_95_100", 95.0, 100.5),
    ]
    band_energy = {}
    band_peak_frac = {}
    band_mean_pct_per_hz = {}
    for bname, f0, f1 in bands:
        m = (freqs >= f0) & (freqs < f1)
        band_energy[bname] = float(mean_spec[m].sum())
        band_mean_pct_per_hz[bname] = float(mean_spec[m].mean() * 100.0) if m.any() else 0.0
        band_peak_frac[bname] = float(np.mean((peak_freqs >= f0) & (peak_freqs < f1)))

    temp_energy = (W ** 2).mean(axis=0)
    temp_energy = temp_energy / (temp_energy.sum() + 1e-12)

    return {
        "n_filters": int(W.shape[0]),
        "freqs_hz": freqs.tolist(),
        "mean_norm_power_spectrum": mean_spec.tolist(),
        "peak_freq_hist_hz": np.histogram(peak_freqs, bins=np.arange(0, 101, 2))[0].tolist(),
        "peak_freq_bins_hz": np.arange(0, 101, 2).tolist(),
        "band_energy_frac": band_energy,
        "band_mean_pct_per_hz": band_mean_pct_per_hz,
        "band_peak_frac": band_peak_frac,
        "temporal_envelope_200hz": temp_energy.tolist(),
    }


def _analyze_ub_conv_stem(model: torch.nn.Module, device: torch.device) -> dict[str, Any]:
    """Inspect Universal-Brain's EEG Conv1d stem:
      1. Exact linear one-sided Parseval FFT of first-layer conv0 kernels (128 x 9 @ 200 Hz, pre-GroupNorm/pre-aliasing).
      2. Nonlinear full-stem sinusoidal perturbation sensitivity (note: GroupNorm-modulated & stride-5 aliases >20 Hz).
    """
    stem = model.model.tokenizers.eeg.input_proj.module.to(device).eval()
    sfreq = 200.0
    n_t = 100  # 0.5 s patch
    t = np.arange(n_t, dtype=np.float32) / sfreq
    sweep_freqs = np.arange(1.0, 96.0, 1.0)
    waves = []
    for f in sweep_freqs:
        # Remove any half-cycle DC offset on odd frequencies so every test sinusoid is strictly zero-mean & unit-RMS!
        c = np.cos(2.0 * np.pi * f * t); c = (c - c.mean()) / (c.std() + 1e-8)
        s = np.sin(2.0 * np.pi * f * t); s = (s - s.mean()) / (s.std() + 1e-8)
        waves.append(c)
        waves.append(s)
    X = torch.from_numpy(np.stack(waves, axis=0)).float().to(device)
    with torch.no_grad():
        try:
            Y = stem(X.unsqueeze(1))
            y0 = stem(torch.zeros(1, 1, n_t, device=device)).reshape(1, -1).cpu().numpy()
        except Exception:
            Y = stem(X)
            y0 = stem(torch.zeros(1, n_t, device=device)).reshape(1, -1).cpu().numpy()
        Y_np = Y.reshape(len(sweep_freqs), 2, -1).cpu().numpy()

    delta_resp = np.linalg.norm(Y_np - y0[:, None, :], axis=-1).mean(axis=1)
    mean_gain = delta_resp / (delta_resp.sum() + 1e-12)

    # Exact linear conv0 kernels (128, 1, 9) FFT with one-sided Parseval weighting
    c0 = stem.layers[0].weight.detach().cpu().float().numpy()[:, 0, :]  # (128, 9)
    n_fft = 128
    c0_fft = np.abs(np.fft.rfft(c0, n=n_fft, axis=1)) ** 2
    c0_fft[:, 1:-1] *= 2.0
    c0_freqs = np.fft.rfftfreq(n_fft, d=1.0 / 200.0)
    c0_spec = (c0_fft / (c0_fft.sum(axis=1, keepdims=True) + 1e-12)).mean(axis=0)

    return {
        "sweep_freqs_hz": sweep_freqs.tolist(),
        "stem_delta_gain_norm": mean_gain.tolist(),
        "stem_delta_gain_raw": delta_resp.tolist(),
        "mean_output_l2_norm": float(np.linalg.norm(Y_np, axis=-1).mean()),
        "conv0_freqs_hz": c0_freqs.tolist(),
        "conv0_mean_spectrum": c0_spec.tolist(),
        "conv0_dc_bin_frac": float(c0_spec[0]),
        "conv0_delta_0.5_4_mean": float(c0_spec[(c0_freqs >= 0.5) & (c0_freqs < 4.0)].mean()),
        "conv0_theta_4_8_mean": float(c0_spec[(c0_freqs >= 4.0) & (c0_freqs < 8.0)].mean()),
        "conv0_gamma_30_60_mean": float(c0_spec[(c0_freqs >= 30.0) & (c0_freqs < 60.0)].mean()),
        "conv0_high_gamma_62_95_mean": float(c0_spec[(c0_freqs >= 62.0) & (c0_freqs < 95.0)].mean()),
    }


def _analyze_ub_spatial_embeddings(model: torch.nn.Module) -> dict[str, Any]:
    """Document Universal-Brain's PARAMETER-FREE (fixed analytical) 3D Fourier channel position encoding."""
    recs = load_erpcore_task("P3", subjects=[1])
    ch_names = list(recs[0].ch_names)
    pos = torch.from_numpy(recs[0].mni_pos.astype(np.float32)).unsqueeze(0)
    space_mod = model.model.tokenizers.eeg.encoder_pos_embeds.space.cpu().eval()
    n_learnable = sum(p.numel() for p in space_mod.parameters())
    with torch.no_grad():
        angles = 2.0 * math.pi * space_mod.coordinate_scale * pos.unsqueeze(-1) * space_mod.frequencies
        emb_t = torch.cat([angles.sin(), angles.cos()], dim=-1).flatten(2)[..., : space_mod.hidden]
        emb = emb_t.squeeze(0).float().numpy()
    norms = np.linalg.norm(emb, axis=1, keepdims=True) + 1e-12
    cos_sim = (emb / norms) @ (emb / norms).T
    p3d = recs[0].mni_pos.astype(np.float64)
    dists = np.linalg.norm(p3d[:, None, :] - p3d[None, :, :], axis=-1)
    iu = np.triu_indices(len(ch_names), k=1)
    r_geo = float(np.corrcoef(dists[iu], cos_sim[iu])[0, 1])
    pairs = [("Fp1", "Fp2"), ("F3", "F4"), ("F7", "F8"), ("C3", "C4"), ("P3", "P4"), ("P7", "P8"), ("PO7", "PO8"), ("O1", "O2")]
    hom_cos = {f"{a}-{b}": float(cos_sim[ch_names.index(a), ch_names.index(b)]) for a, b in pairs if a in ch_names and b in ch_names}
    return {
        "is_learned": bool(n_learnable > 0),
        "n_learnable_params": int(n_learnable),
        "coordinate_scale": float(space_mod.coordinate_scale),
        "ch_names": ch_names,
        "cosine_sim_matrix": cos_sim.tolist(),
        "dist_vs_cos_corr": r_geo,
        "homologous_pair_cosine": hom_cos,
    }


def _analyze_cbramod_spectral_proj(model: torch.nn.Module) -> dict[str, Any]:
    """Direct 0-100 Hz FFT bin weighting of CBraMod's explicit spectral_proj layer."""
    W = model.patch_embedding.spectral_proj[0].weight.detach().cpu().float().numpy()  # (200, 101)
    col_norms = np.linalg.norm(W, axis=0)
    freqs = np.arange(W.shape[1], dtype=np.float64)
    return {
        "freqs_hz": freqs.tolist(),
        "column_l2_norms": col_norms.tolist(),
        "norm_profile": (col_norms / (col_norms.sum() + 1e-12)).tolist(),
    }


def _split_and_audit_param(name: str, W: np.ndarray, layer_idx: int, role: str, section: str) -> list[dict[str, Any]]:
    """Split stacked QKV (chunk 3) and GEGLU (chunk 2) into true component linear maps before SVD."""
    lname = name.lower()
    sub_mats: list[tuple[str, np.ndarray]] = []
    # Split concatenated QKV matrices (e.g., REVE to_qkv 3648x1216, CBraMod in_proj_weight 300x100, LUNA qkv 3072x1024)
    if role == "attn_qkv" and any(k in lname for k in ("qkv", "in_proj")) and W.shape[0] % 3 == 0 and W.shape[0] // 3 == W.shape[1]:
        for tag, chunk in zip(("q", "k", "v"), np.split(W, 3, axis=0)):
            sub_mats.append((f"{name}[{tag}]", chunk))
    # Split REVE GEGLU first linear (6468 x 1216 -> 3234 value + 3234 gate)
    elif role == "mlp" and ".1.net.1.weight" in lname and W.shape[0] % 2 == 0:
        for tag, chunk in zip(("val", "gate"), np.split(W, 2, axis=0)):
            sub_mats.append((f"{name}[{tag}]", chunk))
    else:
        sub_mats.append((name, W))

    out_rows = []
    for sname, smat in sub_mats:
        met = _weight_spectral_metrics(smat)
        if met:
            met["layer"] = layer_idx
            met["role"] = role
            met["section"] = section
            met["name"] = sname
            out_rows.append(met)
    return out_rows


def _audit_htsr_layers(model: torch.nn.Module, model_key: str) -> list[dict[str, Any]]:
    """Compute shape-matched, component-split CSN HTSR metrics across main Transformer blocks."""
    rows: list[dict[str, Any]] = []
    for name, p in model.named_parameters():
        if p.ndim < 2 or min(p.shape) < 32:
            continue
        lname = name.lower()
        # Separate LUNA's small cross_attn query layers from main Transformer `blocks.*`!
        if "luna" in model_key and "blocks." not in lname:
            continue
        parts = name.split(".")
        layer_idx = -1
        for tok in parts:
            if tok.isdigit():
                layer_idx = int(tok)
                break
        if layer_idx < 0:
            continue
        if any(k in lname for k in ("wq", "wk", "wv", "qkv", "in_proj")):
            role = "attn_qkv"
        elif any(k in lname for k in ("wo", "to_out", "out_proj", "attn.proj")):
            role = "attn_out"
        elif any(k in lname for k in ("feed_forward", "ffn", "linear1", "linear2", "mlp", ".1.net.")):
            role = "mlp"
        else:
            continue
        rows.extend(_split_and_audit_param(name, p.detach().cpu().float().numpy(), layer_idx, role, "main_transformer"))
    return rows


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out: dict[str, Any] = {"version": "v3_adversarial_verified", "device": str(device), "first_layer_spectroscopy": {}, "htsr_weight_audit": {}}

    print("=== PILLAR 1 (V3): WEIGHT-SPACE SPECTROSCOPY & CSN HTSR AUDIT ===")

    # 1. Universal-Brain (Pretrained vs. SAFE Random-Init)
    print("\n--- Universal-Brain (85.4M) ---")
    ub, _ = _build_fm_model("ub_base", n_chans=30, n_times=200, device=torch.device("cpu"))
    out["first_layer_spectroscopy"]["ub_stem_pretrained"] = _analyze_ub_conv_stem(ub, device)
    out["first_layer_spectroscopy"]["ub_spatial_embeddings"] = _analyze_ub_spatial_embeddings(ub)
    out["htsr_weight_audit"]["ub_base_pretrained"] = _audit_htsr_layers(ub, "ub_base")
    al = [r["alpha"] for r in out["htsr_weight_audit"]["ub_base_pretrained"]]
    der = [r["delta_norm_eff_rank"] for r in out["htsr_weight_audit"]["ub_base_pretrained"]]
    print(f"  UB Pre (n={len(al)}): CSN alpha med={np.nanmedian(al):.3f}, delta_norm_eff_rank={np.mean(der):+.4f} | stem_norm={out['first_layer_spectroscopy']['ub_stem_pretrained']['mean_output_l2_norm']:.2f}")

    reset_weights_randomly_safe(ub, seed=12345)
    out["first_layer_spectroscopy"]["ub_stem_random"] = _analyze_ub_conv_stem(ub, device)
    out["htsr_weight_audit"]["ub_base_random"] = _audit_htsr_layers(ub, "ub_base_rand")
    alr = [r["alpha"] for r in out["htsr_weight_audit"]["ub_base_random"]]
    derr = [r["delta_norm_eff_rank"] for r in out["htsr_weight_audit"]["ub_base_random"]]
    print(f"  UB Rand (n={len(alr)}): CSN alpha med={np.nanmedian(alr):.3f}, delta_norm_eff_rank={np.mean(derr):+.4f} | stem_norm={out['first_layer_spectroscopy']['ub_stem_random']['mean_output_l2_norm']:.2f}")
    del ub; gc.collect()

    # 2. REVE-Large (390M, Pretrained vs. SAFE Random-Init)
    print("\n--- REVE-Large (390.1M) ---")
    reve, _ = _build_fm_model("reve_large", n_chans=30, n_times=200, device=torch.device("cpu"))
    out["first_layer_spectroscopy"]["reve_patch_pretrained"] = _analyze_reve_patch_filters(reve)
    out["htsr_weight_audit"]["reve_large_pretrained"] = _audit_htsr_layers(reve, "reve_large")
    al = [r["alpha"] for r in out["htsr_weight_audit"]["reve_large_pretrained"]]
    der = [r["delta_norm_eff_rank"] for r in out["htsr_weight_audit"]["reve_large_pretrained"]]
    print(f"  REVE Pre (n={len(al)}): CSN alpha med={np.nanmedian(al):.3f}, delta_norm_eff_rank={np.mean(der):+.4f}")

    reset_weights_randomly_safe(reve, seed=12345)
    out["first_layer_spectroscopy"]["reve_patch_random"] = _analyze_reve_patch_filters(reve)
    out["htsr_weight_audit"]["reve_large_random"] = _audit_htsr_layers(reve, "reve_large_rand")
    alr = [r["alpha"] for r in out["htsr_weight_audit"]["reve_large_random"]]
    derr = [r["delta_norm_eff_rank"] for r in out["htsr_weight_audit"]["reve_large_random"]]
    print(f"  REVE Rand (n={len(alr)}): CSN alpha med={np.nanmedian(alr):.3f}, delta_norm_eff_rank={np.mean(derr):+.4f}")
    del reve; gc.collect()

    # 3. CBraMod (4.9M)
    print("\n--- CBraMod (4.9M) ---")
    cb, _ = _build_fm_model("cbramod", n_chans=30, n_times=200, device=torch.device("cpu"))
    out["first_layer_spectroscopy"]["cbramod_spectral_proj"] = _analyze_cbramod_spectral_proj(cb)
    out["htsr_weight_audit"]["cbramod_pretrained"] = _audit_htsr_layers(cb, "cbramod")
    al = [r["alpha"] for r in out["htsr_weight_audit"]["cbramod_pretrained"]]
    der = [r["delta_norm_eff_rank"] for r in out["htsr_weight_audit"]["cbramod_pretrained"]]
    print(f"  CBraMod Pre (n={len(al)}): CSN alpha med={np.nanmedian(al):.3f}, delta_norm_eff_rank={np.mean(der):+.4f}")
    del cb; gc.collect()

    # 4. LUNA-Huge (311.8M)
    print("\n--- LUNA-Huge (311.8M) ---")
    luna, _ = _build_fm_model("luna_huge", n_chans=30, n_times=256, device=torch.device("cpu"))
    out["htsr_weight_audit"]["luna_huge_pretrained"] = _audit_htsr_layers(luna, "luna_huge")
    al = [r["alpha"] for r in out["htsr_weight_audit"]["luna_huge_pretrained"]]
    der = [r["delta_norm_eff_rank"] for r in out["htsr_weight_audit"]["luna_huge_pretrained"]]
    print(f"  LUNA Pre (n={len(al)}): CSN alpha med={np.nanmedian(al):.3f}, delta_norm_eff_rank={np.mean(der):+.4f}")
    del luna; gc.collect()

    fp = OUT_DIR / "pillar1_weight_spectral_anatomy.json"
    fp.write_text(json.dumps(out, indent=2))
    print(f"\nSAVED PILLAR 1 (V3) -> {fp}")


if __name__ == "__main__":
    main()
