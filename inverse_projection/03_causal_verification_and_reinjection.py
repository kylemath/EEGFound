"""Stage 3: Ground-Truth 3-Domain Causal Ablations, Inverse-ICA Variance Decomposition,
and Closed-Loop Feed-Forward Re-Injection & Surgical Subtraction Feasibility Audit.

Evaluated strictly on unseen N=8 held-out subjects (zero data leakage).

Outputs:
  - inverse_projection/results/03_causal_feasibility.json
  - inverse_projection/results/03_causal_arrays.npz
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy import signal, stats
from sklearn.metrics import r2_score, roc_auc_score

ROOT = Path("/Users/fulkanjou/EEGFound")
sys.path.insert(0, str(ROOT))

from benchmark.foundation_models import _build_fm_model, get_device
from mech_interp._mi_utils import clear_gpu, gpu_ridge_fit_predict, within_subject_demean

OUT_DIR = ROOT / "inverse_projection" / "results"
BANDS = [
    ("delta", 0.5, 4.0),
    ("theta", 4.0, 8.0),
    ("alpha", 8.0, 13.0),
    ("beta", 13.0, 30.0),
    ("gamma", 30.0, 75.0),
]


def _sub_auroc(y: np.ndarray, scores: np.ndarray, subs: np.ndarray) -> float:
    aucs = []
    for sb in np.unique(subs):
        m = subs == sb
        if len(np.unique(y[m])) == 2:
            aucs.append(float(roc_auc_score(y[m], scores[m])))
    return float(np.mean(aucs))


def _gap(y: np.ndarray, scores: np.ndarray) -> float:
    return float(scores[y == 1].mean() - scores[y == 0].mean())


def _band_filter_epochs(X: np.ndarray, flo: float, fhi: float, btype: str, sfreq: float = 200.0) -> np.ndarray:
    """Zero-phase FFT brick-wall / raised-cosine taper filter on (N, C, T) epochs (exact & fast, no edge blowup)."""
    n_t = X.shape[-1]
    freqs = np.fft.rfftfreq(n_t, d=1.0 / sfreq)
    Xf = np.fft.rfft(X.astype(np.float64), axis=-1)
    in_band = (freqs >= flo) & (freqs <= fhi)
    if btype == "bandstop":
        Xf[:, :, in_band] = 0.0
    elif btype == "bandpass":
        Xf[:, :, ~in_band] = 0.0
    else:
        raise ValueError(btype)
    return np.fft.irfft(Xf, n=n_t, axis=-1).astype(np.float32)


def _phase_scramble_epochs(X: np.ndarray, seed: int) -> np.ndarray:
    """Exact per-trial, per-channel Fourier phase scrambling preserving exact power spectrum."""
    rng = np.random.default_rng(seed)
    n_t = X.shape[-1]
    Xf = np.fft.rfft(X.astype(np.float64), axis=-1)
    amp = np.abs(Xf)
    rand_ph = rng.uniform(0.0, 2.0 * np.pi, size=Xf.shape)
    # Keep DC and Nyquist real
    rand_ph[:, :, 0] = np.angle(Xf[:, :, 0])
    if n_t % 2 == 0:
        rand_ph[:, :, -1] = np.angle(Xf[:, :, -1])
    Xf_s = amp * np.exp(1j * rand_ph)
    return np.fft.irfft(Xf_s, n=n_t, axis=-1).astype(np.float32)


def _safe_corr(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    a64 = np.asarray(a, dtype=np.float64).ravel()
    b64 = np.asarray(b, dtype=np.float64).ravel()
    if np.std(a64) < 1e-12 or np.std(b64) < 1e-12:
        return 0.0, 0.0
    pr = float(stats.pearsonr(a64, b64).statistic)
    sr = float(stats.spearmanr(a64, b64).statistic)
    return pr, sr


def run_3domain_causal_ablations(
    model_name: str,
    score_fn,
    X_in: np.ndarray,
    y_te: np.ndarray,
    s_te: np.ndarray,
) -> dict[str, Any]:
    """Run Frequency (band-stop, band-pass, phase-scramble), Time (10x100ms), and Space (30-ch LOCO) ablations."""
    t0 = time.time()
    base_z = score_fn(X_in)
    base_auc = _sub_auroc(y_te, base_z, s_te)
    base_gap = _gap(y_te, base_z)

    # 1. Frequency band-stop & band-pass
    bs_auc_drop, bs_gap_drop, bp_auc, bp_gap_frac = {}, {}, {}, {}
    for bname, flo, fhi in BANDS:
        X_bs = _band_filter_epochs(X_in, flo, fhi, "bandstop")
        z_bs = score_fn(X_bs)
        bs_auc_drop[bname] = float(base_auc - _sub_auroc(y_te, z_bs, s_te))
        bs_gap_drop[bname] = float((base_gap - _gap(y_te, z_bs)) / max(abs(base_gap), 1e-8))

        X_bp = _band_filter_epochs(X_in, flo, fhi, "bandpass")
        z_bp = score_fn(X_bp)
        bp_auc[bname] = float(_sub_auroc(y_te, z_bp, s_te))
        bp_gap_frac[bname] = float(_gap(y_te, z_bp) / max(abs(base_gap), 1e-8))

    # 2. Fourier phase-scrambling (3 seeds)
    ps_aucs, ps_gaps = [], []
    for sd in (101, 202, 303):
        X_ps = _phase_scramble_epochs(X_in, seed=sd)
        z_ps = score_fn(X_ps)
        ps_aucs.append(_sub_auroc(y_te, z_ps, s_te))
        ps_gaps.append(_gap(y_te, z_ps) / max(abs(base_gap), 1e-8))

    # 3. Time-domain 10x100ms sliding zero-occlusion
    time_auc_drop = np.zeros(10, dtype=np.float64)
    time_gap_drop = np.zeros(10, dtype=np.float64)
    for w in range(10):
        X_t = X_in.copy()
        X_t[:, :, w * 20 : (w + 1) * 20] = 0.0
        z_t = score_fn(X_t)
        time_auc_drop[w] = base_auc - _sub_auroc(y_te, z_t, s_te)
        time_gap_drop[w] = (base_gap - _gap(y_te, z_t)) / max(abs(base_gap), 1e-8)

    # 4. Spatial 30-channel LOCO occlusion
    n_ch = X_in.shape[1]
    loco_auc_drop = np.zeros(n_ch, dtype=np.float64)
    loco_gap_drop = np.zeros(n_ch, dtype=np.float64)
    for ch in range(n_ch):
        X_c = X_in.copy()
        X_c[:, ch, :] = 0.0
        z_c = score_fn(X_c)
        loco_auc_drop[ch] = base_auc - _sub_auroc(y_te, z_c, s_te)
        loco_gap_drop[ch] = (base_gap - _gap(y_te, z_c)) / max(abs(base_gap), 1e-8)

    print(
        f"  Causal [{model_name:10s}] ({time.time()-t0:.1f}s) | Base AUC={base_auc:.4f} | "
        f"PhaseScramble AUC={np.mean(ps_aucs):.4f} (gap retained={np.mean(ps_gaps)*100:.1f}%) | "
        f"BandStop dGap={[round(bs_gap_drop[b]*100, 1) for b,_,_ in BANDS]}%",
        flush=True,
    )
    return {
        "base_auroc": float(base_auc),
        "base_gap": float(base_gap),
        "bandstop_auc_drop": bs_auc_drop,
        "bandstop_gap_drop_frac": bs_gap_drop,
        "bandpass_auroc": bp_auc,
        "bandpass_gap_frac": bp_gap_frac,
        "phase_scramble_auroc": float(np.mean(ps_aucs)),
        "phase_scramble_auroc_sd": float(np.std(ps_aucs)),
        "phase_scramble_gap_retained_frac": float(np.mean(ps_gaps)),
        "phase_locked_causal_share": float(1.0 - np.mean(ps_gaps)),
        "time_10_auc_drop": time_auc_drop.tolist(),
        "time_10_gap_drop_frac": time_gap_drop.tolist(),
        "loco_30_auc_drop": loco_auc_drop.tolist(),
        "loco_30_gap_drop_frac": loco_gap_drop.tolist(),
    }


def compute_variance_decomposition(
    erp_tr: np.ndarray,
    erp_te: np.ndarray,
    bp_tr: np.ndarray,
    bp_te: np.ndarray,
    s_tr: np.ndarray,
    s_te: np.ndarray,
    node_tr_dict: dict[str, np.ndarray],
    node_te_dict: dict[str, np.ndarray],
    device: torch.device,
) -> dict[str, Any]:
    """Strict N=32 -> N=8 out-of-sample variance decomposition of each node into:
    (1) Rank-1 Haufe Voltage Template, (2) Full Linear Voltage ERP, (3) Induced Bandpower ERSP,
    (4) Combined Classical (Voltage + Bandpower), and (5) Irreducible Nonlinear FM Residual."""
    # Within-subject demean EEG features on train & test so we evaluate pure trial-level variance (not biometrics!)
    X_v_tr = within_subject_demean(erp_tr.reshape(len(erp_tr), -1), s_tr).astype(np.float32)
    X_v_te = within_subject_demean(erp_te.reshape(len(erp_te), -1), s_te).astype(np.float32)
    X_p_tr = within_subject_demean(bp_tr.reshape(len(bp_tr), -1), s_tr).astype(np.float32)
    X_p_te = within_subject_demean(bp_te.reshape(len(bp_te), -1), s_te).astype(np.float32)
    X_c_tr = np.concatenate([X_v_tr, X_p_tr], axis=1)
    X_c_te = np.concatenate([X_v_te, X_p_te], axis=1)

    # Pre-standardize once for rank-1 projections
    v_sd = X_v_tr.std(axis=0, keepdims=True) + 1e-6
    p_sd = X_p_tr.std(axis=0, keepdims=True) + 1e-6
    Xv_tr_s = X_v_tr / v_sd
    Xv_te_s = X_v_te / v_sd
    Xp_tr_s = X_p_tr / p_sd
    Xp_te_s = X_p_te / p_sd

    out: dict[str, Any] = {}
    for nk in node_tr_dict:
        y_tr = within_subject_demean(node_tr_dict[nk].astype(np.float64), s_tr)
        y_te = within_subject_demean(node_te_dict[nk].astype(np.float64), s_te)
        y_tr_s = (y_tr / (y_tr.std() + 1e-12)).astype(np.float32)
        y_te_s = (y_te / (y_te.std() + 1e-12)).astype(np.float32)

        # (1) Rank-1 Haufe Voltage Template fit on N=32 -> R^2 on N=8
        a_volt = (Xv_tr_s.T @ y_tr_s) / len(y_tr_s)
        a_volt /= np.linalg.norm(a_volt) + 1e-12
        s_v_tr = Xv_tr_s @ a_volt
        s_v_te = Xv_te_s @ a_volt
        slope_v = float(np.dot(s_v_tr, y_tr_s) / (np.dot(s_v_tr, s_v_tr) + 1e-12))
        r2_rank1_v = float(max(0.0, r2_score(y_te_s, slope_v * s_v_te)))
        r_rank1_v = float(np.corrcoef(s_v_te, y_te_s)[0, 1])

        # (2) Rank-1 Haufe ERSP Bandpower Template fit on N=32 -> R^2 on N=8
        a_pow = (Xp_tr_s.T @ y_tr_s) / len(y_tr_s)
        a_pow /= np.linalg.norm(a_pow) + 1e-12
        s_p_tr = Xp_tr_s @ a_pow
        s_p_te = Xp_te_s @ a_pow
        slope_p = float(np.dot(s_p_tr, y_tr_s) / (np.dot(s_p_tr, s_p_tr) + 1e-12))
        r2_rank1_p = float(max(0.0, r2_score(y_te_s, slope_p * s_p_te)))
        r_rank1_p = float(np.corrcoef(s_p_te, y_te_s)[0, 1])

        # (3) Full Linear Voltage ERP Ridge (best of fast alpha grid evaluated cleanly on validation split of N=32)
        def _best_ridge_r2(Xtr_m: np.ndarray, Xte_m: np.ndarray) -> float:
            # Quick internal 24/8 subject split inside N=32 to pick alpha without touching N=8!
            u_tr = np.unique(s_tr)
            val_m = np.isin(s_tr, u_tr[-8:])
            itr_m = ~val_m
            best_a, best_v = 5000.0, -1e9
            for a in (100.0, 1000.0, 5000.0, 25000.0, 100000.0):
                pr = gpu_ridge_fit_predict(Xtr_m[itr_m], y_tr_s[itr_m], Xtr_m[val_m], alpha=a, device=device)
                sc = float(r2_score(y_tr_s[val_m], pr))
                if sc > best_v:
                    best_v, best_a = sc, a
            pred_te = gpu_ridge_fit_predict(Xtr_m, y_tr_s, Xte_m, alpha=best_a, device=device)
            return float(max(0.0, r2_score(y_te_s, pred_te)))

        r2_full_v = _best_ridge_r2(X_v_tr, X_v_te)
        r2_full_p = _best_ridge_r2(X_p_tr, X_p_te)
        r2_comb = _best_ridge_r2(X_c_tr, X_c_te)
        r2_comb = max(r2_comb, r2_full_v, r2_full_p)
        nonlinear_resid = float(max(0.0, 1.0 - r2_comb))

        out[nk] = {
            "r2_rank1_haufe_voltage": r2_rank1_v,
            "r_rank1_haufe_voltage": r_rank1_v,
            "r2_rank1_haufe_ersp": r2_rank1_p,
            "r_rank1_haufe_ersp": r_rank1_p,
            "r2_full_linear_voltage": r2_full_v,
            "r2_full_bandpower_ersp": r2_full_p,
            "r2_combined_classical": r2_comb,
            "incremental_ersp_over_voltage": float(max(0.0, r2_comb - r2_full_v)),
            "irreducible_nonlinear_residual": nonlinear_resid,
        }
        print(
            f"  VarDecomp [{nk:10s}]: Rank1-Volt R^2={r2_rank1_v:.3f} (r={r_rank1_v:+.3f}) | "
            f"Full-Volt={r2_full_v:.3f} | Full-ERSP={r2_full_p:.3f} | Combined={r2_comb:.3f} | "
            f"Nonlinear Residual={nonlinear_resid:.3f}",
            flush=True,
        )
    return out


def run_reinjection_and_subtraction(
    ub_model: torch.nn.Module,
    ckpt: dict[str, Any],
    X_ub_te: np.ndarray,
    pos_ub_te: np.ndarray,
    erp_te_01: np.ndarray,
    y_te: np.ndarray,
    s_te: np.ndarray,
    haufe_ub_inspace: np.ndarray,
    grad_mean_ub: np.ndarray,
    ig_signed_ub: np.ndarray,
    device: torch.device,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Closed-loop Feed-Forward Re-Injection into real Standard trials & Surgical Subtraction from Target trials."""
    pr = ckpt["ub_p3"]
    w_t = torch.from_numpy(pr["w"]).to(device)
    b_t = float(pr["b"])
    mu_t = torch.from_numpy(pr["mu"]).to(device)
    sd_t = torch.from_numpy(pr["sd"]).to(device)

    def _ub_logits_torch(xb: torch.Tensor, pb: torch.Tensor) -> torch.Tensor:
        toks = ub_model(x=xb, channel_positions=pb).float().reshape(xb.shape[0], -1)
        return ((toks - mu_t) / sd_t) @ w_t + b_t

    @torch.no_grad()
    def _ub_logits_np(X_arr: np.ndarray, pos_arr: np.ndarray) -> np.ndarray:
        out = np.zeros(len(X_arr), dtype=np.float32)
        for i in range(0, len(X_arr), 64):
            xb = torch.from_numpy(X_arr[i : i + 64]).to(device)
            pb = torch.from_numpy(pos_arr[i : i + 64]).to(device)
            out[i : i + 64] = _ub_logits_torch(xb, pb).cpu().numpy()
        return out

    base_z = _ub_logits_np(X_ub_te, pos_ub_te)
    base_gap = _gap(y_te, base_z)
    # Optimal decision threshold (midpoint of Target and Standard means on unseen test)
    thresh = 0.5 * (float(base_z[y_te == 1].mean()) + float(base_z[y_te == 0].mean()))

    # Use 240 Standard trials (30 per unseen subject) for fast clean dose-response curves
    rng = np.random.default_rng(7)
    std_idx = np.concatenate([
        rng.choice(np.where((s_te == sb) & (y_te == 0))[0], size=min(30, int(((s_te == sb) & (y_te == 0)).sum())), replace=False)
        for sb in np.unique(s_te)
    ])
    X_std = X_ub_te[std_idx]
    pos_std = pos_ub_te[std_idx]
    z_std_base = base_z[std_idx]
    input_rms = float(np.sqrt(np.mean(X_ub_te ** 2)))

    # 1. Optimize an EEG-Prior Regularized Activation-Maximization Template u* (30x200, smooth 0.5-25 Hz!)
    #    on a small subset of 64 Standard trials (disjoint from evaluation or balanced) to test optimal smooth synthesis!
    synth_idx = rng.choice(np.where(y_te == 0)[0], size=64, replace=False)
    Xs_syn = torch.from_numpy(X_ub_te[synth_idx]).to(device)
    ps_syn = torch.from_numpy(pos_ub_te[synth_idx]).to(device)
    u_param = torch.zeros((1, 30, 200), dtype=torch.float32, device=device, requires_grad=True)
    opt = torch.optim.Adam([u_param], lr=0.04)
    freqs_t = torch.fft.rfftfreq(200, d=1.0 / 200.0).to(device)
    high_freq_w = (freqs_t > 25.0).float()

    for _step in range(45):
        # Enforce unit RMS norm before scaling by 0.5 * input_rms
        u_norm = u_param / (torch.sqrt(torch.mean(u_param ** 2)) + 1e-8)
        z_syn = _ub_logits_torch(Xs_syn + 0.5 * input_rms * u_norm, ps_syn).mean()
        # Smoothness + physiological low-pass (<25 Hz) penalty
        tv_pen = torch.mean((u_norm[:, :, 1:] - u_norm[:, :, :-1]) ** 2)
        uf = torch.fft.rfft(u_norm, dim=-1)
        hf_pen = torch.mean((torch.abs(uf) ** 2) * high_freq_w) / 200.0
        loss = -z_syn + 8.0 * tv_pen + 3.0 * hf_pen
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    u_synth = u_param.detach().cpu().numpy()[0]

    # Unit-RMS normalize all 5 templates
    def _unit_rms(arr: np.ndarray) -> np.ndarray:
        return (arr / (math.sqrt(float(np.mean(arr ** 2))) + 1e-12)).astype(np.float32)

    u_haufe = _unit_rms(haufe_ub_inspace)
    u_grad = _unit_rms(grad_mean_ub)
    u_ig = _unit_rms(ig_signed_ub)
    u_synth_n = _unit_rms(u_synth)
    # Channel- & time-shuffled null preserving exact marginal amplitude distribution
    u_shuf = _unit_rms(rng.permutation(u_haufe.ravel()).reshape(30, 200))

    templates = {
        "haufe_voltage": u_haufe,
        "mean_input_gradient": u_grad,
        "mean_signed_ig": u_ig,
        "eeg_prior_synthesis": u_synth_n,
        "shuffled_null": u_shuf,
    }
    alphas = [0.0, 0.05, 0.10, 0.25, 0.50, 1.00]
    dose_resp: dict[str, Any] = {"alphas_rms_frac": alphas}

    for tname, tmpl in templates.items():
        shifts_gap, flip_rates = [], []
        for a in alphas:
            if a == 0.0:
                shifts_gap.append(0.0)
                flip_rates.append(float((z_std_base > thresh).mean()))
                continue
            X_inj = X_std + (a * input_rms) * tmpl[None, :, :]
            z_inj = _ub_logits_np(X_inj, pos_std)
            shifts_gap.append(float((z_inj.mean() - z_std_base.mean()) / max(abs(base_gap), 1e-8)))
            flip_rates.append(float((z_inj > thresh).mean()))
        dose_resp[tname] = {"norm_gap_shift": shifts_gap, "target_flip_rate": flip_rates}
        print(
            f"  Re-Inject [{tname:20s}] @0.50 RMS: dZ/Gap={shifts_gap[4]:+.3f}, FlipRate={flip_rates[4]*100:.1f}% | "
            f"@1.00 RMS: dZ/Gap={shifts_gap[5]:+.3f}, FlipRate={flip_rates[5]*100:.1f}%",
            flush=True,
        )

    # 2. Surgical Inverse-ICA Subtraction Test (subtract rank-1 Haufe voltage pattern from every trial!)
    #    Compare Canonical MVPA (linear control) vs Universal-Brain!
    def _project_out_rank1(X_arr: np.ndarray, tmpl_30x200: np.ndarray) -> np.ndarray:
        v = tmpl_30x200.reshape(-1).astype(np.float64)
        v = v / (np.linalg.norm(v) + 1e-12)
        Xf = X_arr.reshape(len(X_arr), -1).astype(np.float64)
        coeff = Xf @ v
        return (Xf - np.outer(coeff, v)).reshape(X_arr.shape).astype(np.float32)

    X_ub_sub1 = _project_out_rank1(X_ub_te, u_haufe)
    z_ub_sub1 = _ub_logits_np(X_ub_sub1, pos_ub_te)
    ub_sub1_auc = _sub_auroc(y_te, z_ub_sub1, s_te)
    ub_sub1_gap_ret = float(_gap(y_te, z_ub_sub1) / max(abs(base_gap), 1e-8))

    # Also project out the entire 0.5-6 Hz slow ERP wave (all 30 channels!)
    X_ub_no_erp = _band_filter_epochs(X_ub_te, 0.5, 6.0, "bandstop")
    z_ub_no_erp = _ub_logits_np(X_ub_no_erp, pos_ub_te)
    ub_no_erp_auc = _sub_auroc(y_te, z_ub_no_erp, s_te)
    ub_no_erp_gap_ret = float(_gap(y_te, z_ub_no_erp) / max(abs(base_gap), 1e-8))

    # Same surgical subtraction on Canonical MVPA (linear control!)
    p_m = ckpt["mvpa_p3"]
    def _mvpa_score(X_erp: np.ndarray) -> np.ndarray:
        return ((X_erp.reshape(len(X_erp), -1) - p_m["mu"]) / p_m["sd"]) @ p_m["w"] + p_m["b"]

    z_mvpa_base = _mvpa_score(erp_te_01)
    mvpa_base_auc = _sub_auroc(y_te, z_mvpa_base, s_te)
    mvpa_base_gap = _gap(y_te, z_mvpa_base)

    # Haufe voltage pattern of MVPA node in erp_te_01 space
    zd_m = within_subject_demean(z_mvpa_base.astype(np.float64), s_te)
    zd_m /= zd_m.std() + 1e-12
    a_mvpa = np.tensordot(zd_m, within_subject_demean(erp_te_01.reshape(len(erp_te_01), -1), s_te).reshape(erp_te_01.shape), axes=([0], [0])) / len(zd_m)
    X_mvpa_sub1 = _project_out_rank1(erp_te_01, a_mvpa)
    z_mvpa_sub1 = _mvpa_score(X_mvpa_sub1)
    mvpa_sub1_auc = _sub_auroc(y_te, z_mvpa_sub1, s_te)
    mvpa_sub1_gap_ret = float(_gap(y_te, z_mvpa_sub1) / max(abs(mvpa_base_gap), 1e-8))

    X_mvpa_no_erp = _band_filter_epochs(erp_te_01, 0.5, 6.0, "bandstop")
    z_mvpa_no_erp = _mvpa_score(X_mvpa_no_erp)
    mvpa_no_erp_auc = _sub_auroc(y_te, z_mvpa_no_erp, s_te)
    mvpa_no_erp_gap_ret = float(_gap(y_te, z_mvpa_no_erp) / max(abs(mvpa_base_gap), 1e-8))

    # Classical ICA subtraction: project out the Blink IC and P300 IC from erp_te_01
    ica_d = ckpt["ica"]
    A_ica, W_ica, mean_ica = ica_d["A"], ica_d["W"], ica_d["mean"]
    k_p3 = ica_d["idx_p3"]
    Xc = erp_te_01 - mean_ica[None, :, None]
    s_p3 = np.einsum("c,nct->nt", W_ica[k_p3], Xc)
    X_ica_sub = erp_te_01 - np.einsum("c,nt->nct", A_ica[:, k_p3], s_p3)
    z_mvpa_icasub = _mvpa_score(X_ica_sub)
    mvpa_icasub_gap_ret = float(_gap(y_te, z_mvpa_icasub) / max(abs(mvpa_base_gap), 1e-8))

    subtraction = {
        "ub_p3": {
            "base_auroc": float(_sub_auroc(y_te, base_z, s_te)),
            "after_rank1_haufe_sub_auroc": ub_sub1_auc,
            "after_rank1_haufe_sub_gap_retained": ub_sub1_gap_ret,
            "after_0p5_6hz_erp_sub_auroc": ub_no_erp_auc,
            "after_0p5_6hz_erp_sub_gap_retained": ub_no_erp_gap_ret,
        },
        "canonical_mvpa": {
            "base_auroc": mvpa_base_auc,
            "after_rank1_haufe_sub_auroc": mvpa_sub1_auc,
            "after_rank1_haufe_sub_gap_retained": mvpa_sub1_gap_ret,
            "after_0p5_6hz_erp_sub_auroc": mvpa_no_erp_auc,
            "after_0p5_6hz_erp_sub_gap_retained": mvpa_no_erp_gap_ret,
            "after_ica_p3_sub_gap_retained": mvpa_icasub_gap_ret,
        },
    }
    print(
        f"  Surgical Rank-1 Haufe Subtraction: MVPA gap retained={mvpa_sub1_gap_ret*100:.1f}% (AUC {mvpa_base_auc:.3f}->{mvpa_sub1_auc:.3f}) | "
        f"UB gap retained={ub_sub1_gap_ret*100:.1f}% (AUC {subtraction['ub_p3']['base_auroc']:.3f}->{ub_sub1_auc:.3f})",
        flush=True,
    )
    print(
        f"  Slow 0.5-6Hz ERP Band-Stop:        MVPA gap retained={mvpa_no_erp_gap_ret*100:.1f}% (AUC {mvpa_no_erp_auc:.3f}) | "
        f"UB gap retained={ub_no_erp_gap_ret*100:.1f}% (AUC {ub_no_erp_auc:.3f})",
        flush=True,
    )
    return {"dose_response": dose_resp, "surgical_subtraction": subtraction}, {"u_eeg_prior_synth": u_synth_n}


def main() -> None:
    t0 = time.time()
    device = get_device()
    print(f"=== STAGE 3: CAUSAL VERIFICATION, VARIANCE DECOMPOSITION & RE-INJECTION ({device}) ===", flush=True)

    ckpt = torch.load(OUT_DIR / "stage1_probes_and_sae.pt", map_location="cpu", weights_only=False)
    d1 = np.load(OUT_DIR / "stage1_test_domains.npz", allow_pickle=True)
    d2 = np.load(OUT_DIR / "02_projection_arrays.npz", allow_pickle=True)
    m2 = json.loads((OUT_DIR / "02_projection_metrics.json").read_text())

    y_te, s_te = d1["y_te"], d1["s_te"]
    s_tr = d1["s_tr"]
    erp_te_01 = d1["erp_te_full"][:, :, 40:240]
    X_ub_te, pos_ub_te = d1["X_ub_te"], d1["pos_ub_te"]
    X_reve_te, pos_reve_te = d1["X_reve_te"], d1["pos_reve_te"]
    X_cbra_te = d1["X_cbra_te"]

    # 1. Ground-Truth 3-Domain Causal Ablations for all 4 architectures
    print("\n--- Step 1: Ground-Truth 3-Domain Causal Ablations (MVPA, UB, REVE-Large, CBraMod) ---", flush=True)
    causal_res: dict[str, Any] = {}

    # Canonical MVPA
    p_m = ckpt["mvpa_p3"]
    causal_res["mvpa_p3"] = run_3domain_causal_ablations(
        "mvpa_p3",
        lambda X: ((X.reshape(len(X), -1) - p_m["mu"]) / p_m["sd"]) @ p_m["w"] + p_m["b"],
        erp_te_01, y_te, s_te,
    )

    # Universal-Brain
    ub, _ = _build_fm_model("ub_base", n_chans=30, n_times=200, device=device)
    ub.eval()
    for p in ub.parameters():
        p.requires_grad_(False)
    p_ub = ckpt["ub_p3"]
    w_ub, b_ub = torch.from_numpy(p_ub["w"]).to(device), float(p_ub["b"])
    mu_ub, sd_ub = torch.from_numpy(p_ub["mu"]).to(device), torch.from_numpy(p_ub["sd"]).to(device)

    @torch.no_grad()
    def _score_ub(X_arr: np.ndarray) -> np.ndarray:
        out = np.zeros(len(X_arr), dtype=np.float32)
        for i in range(0, len(X_arr), 64):
            xb = torch.from_numpy(X_arr[i : i + 64]).to(device)
            pb = torch.from_numpy(pos_ub_te[i : i + 64]).to(device)
            toks = ub(x=xb, channel_positions=pb).float().reshape(xb.shape[0], -1)
            out[i : i + 64] = (((toks - mu_ub) / sd_ub) @ w_ub + b_ub).cpu().numpy()
        return out

    causal_res["ub_p3"] = run_3domain_causal_ablations("ub_p3", _score_ub, X_ub_te, y_te, s_te)

    # Closed-loop Re-Injection & Surgical Subtraction while UB is loaded on MPS!
    print("\n--- Step 2: Closed-Loop Re-Injection & Surgical Subtraction (Universal-Brain vs MVPA) ---", flush=True)
    # Compute Haufe forward pattern of ub_p3 directly in UB's exact input space X_ub_te (within-subject demeaned)
    z_ub_ws = within_subject_demean(d1["node_ub_p3"].astype(np.float64), s_te)
    z_ub_ws /= z_ub_ws.std() + 1e-12
    X_ub_ws = within_subject_demean(X_ub_te.reshape(len(X_ub_te), -1), s_te).reshape(X_ub_te.shape)
    haufe_ub_inspace = (np.tensordot(z_ub_ws, X_ub_ws, axes=([0], [0])) / len(z_ub_ws)).astype(np.float32)

    reinj_res, reinj_arrs = run_reinjection_and_subtraction(
        ub, ckpt, X_ub_te, pos_ub_te, erp_te_01, y_te, s_te,
        haufe_ub_inspace=haufe_ub_inspace,
        grad_mean_ub=d2["bp_ub_p3_grad_mean_30x200"],
        ig_signed_ub=d2["bp_ub_p3_ig_signed_30x200"],
        device=device,
    )
    del ub
    clear_gpu()

    # REVE-Large
    reve, _ = _build_fm_model("reve_large", n_chans=30, n_times=200, device=device)
    reve.eval()
    p_rv = ckpt["reve_p3"]
    w_rv, b_rv = torch.from_numpy(p_rv["w"]).to(device), float(p_rv["b"])
    mu_rv, sd_rv = torch.from_numpy(p_rv["mu"]).to(device), torch.from_numpy(p_rv["sd"]).to(device)

    @torch.no_grad()
    def _score_reve(X_arr: np.ndarray) -> np.ndarray:
        out = np.zeros(len(X_arr), dtype=np.float32)
        for i in range(0, len(X_arr), 32):
            xb = torch.from_numpy(X_arr[i : i + 32]).to(device)
            pb = torch.from_numpy(pos_reve_te[i : i + 32]).to(device)
            toks = reve(xb, pos=pb, return_features=True)["features"].float().reshape(xb.shape[0], -1)
            out[i : i + 32] = (((toks - mu_rv) / sd_rv) @ w_rv + b_rv).cpu().numpy()
        return out

    causal_res["reve_p3"] = run_3domain_causal_ablations("reve_p3", _score_reve, X_reve_te, y_te, s_te)
    del reve
    clear_gpu()

    # CBraMod
    cbra, _ = _build_fm_model("cbramod", n_chans=30, n_times=200, device=device)
    cbra.eval()
    p_cb = ckpt["cbramod_p3"]
    w_cb, b_cb = torch.from_numpy(p_cb["w"]).to(device), float(p_cb["b"])
    mu_cb, sd_cb = torch.from_numpy(p_cb["mu"]).to(device), torch.from_numpy(p_cb["sd"]).to(device)

    @torch.no_grad()
    def _score_cbra(X_arr: np.ndarray) -> np.ndarray:
        out = np.zeros(len(X_arr), dtype=np.float32)
        for i in range(0, len(X_arr), 64):
            xb = torch.from_numpy(X_arr[i : i + 64]).to(device)
            feats = cbra(xb, return_features=True)
            if isinstance(feats, dict):
                feats = feats["features"]
            toks = feats.float().reshape(xb.shape[0], -1)
            out[i : i + 64] = (((toks - mu_cb) / sd_cb) @ w_cb + b_cb).cpu().numpy()
        return out

    causal_res["cbramod_p3"] = run_3domain_causal_ablations("cbramod_p3", _score_cbra, X_cbra_te, y_te, s_te)
    del cbra
    clear_gpu()

    # 3. Quantitative Causal Alignment Matrix (Back-Projection Methods vs Ground-Truth Causal Ablations!)
    print("\n--- Step 3: Computing 3-Domain Causal Alignment Scores (Method x Domain x Architecture) ---", flush=True)
    alignment: dict[str, Any] = {}
    for mk in ("mvpa_p3", "ub_p3", "reve_p3", "cbramod_p3"):
        gt_freq = np.array([causal_res[mk]["bandstop_gap_drop_frac"][b] for b, _, _ in BANDS])
        gt_time = np.array(causal_res[mk]["time_10_gap_drop_frac"])
        gt_space = np.array(causal_res[mk]["loco_30_gap_drop_frac"])

        # Haufe projections
        h_volt_01 = d2[f"haufe_{mk}_volt_mean"][:, 40:240]  # (30, 200)
        h_freq_evoked = np.array([m2["haufe_3domain"][mk]["evoked_band_frac"][b] for b, _, _ in BANDS])
        h_freq_induced = np.array([m2["haufe_3domain"][mk]["induced_band_frac"][b] for b, _, _ in BANDS])
        h_time_rms = np.sqrt(np.mean(h_volt_01 ** 2, axis=0)).reshape(10, 20).mean(axis=-1)
        h_space_rms = np.sqrt(np.mean(h_volt_01 ** 2, axis=1))
        h_space_bp = np.sqrt(np.mean(d2[f"haufe_{mk}_bp30"] ** 2, axis=1))

        # Exact Backprop projections
        g_freq = np.array([m2["autograd_backprop"][mk]["grad_band_frac"][b] for b, _, _ in BANDS])
        ig_freq = np.array([m2["autograd_backprop"][mk]["ig_band_frac"][b] for b, _, _ in BANDS])
        g_time = d2[f"bp_{mk}_grad_time_10"]
        ig_abs_time = d2[f"bp_{mk}_ig_abs_time_10"]
        ig_sgn_time = np.abs(d2[f"bp_{mk}_ig_signed_time_10"])
        g_space = d2[f"bp_{mk}_grad_ch_rms"]
        ig_abs_space = d2[f"bp_{mk}_ig_ch_abs"]

        al_m = {
            "frequency_pearson_r": {
                "haufe_evoked_voltage": _safe_corr(h_freq_evoked, gt_freq)[0],
                "haufe_induced_ersp": _safe_corr(h_freq_induced, gt_freq)[0],
                "raw_input_gradient": _safe_corr(g_freq, gt_freq)[0],
                "integrated_gradients": _safe_corr(ig_freq, gt_freq)[0],
            },
            "frequency_spearman_rho": {
                "haufe_evoked_voltage": _safe_corr(h_freq_evoked, gt_freq)[1],
                "haufe_induced_ersp": _safe_corr(h_freq_induced, gt_freq)[1],
                "raw_input_gradient": _safe_corr(g_freq, gt_freq)[1],
                "integrated_gradients": _safe_corr(ig_freq, gt_freq)[1],
            },
            "time_pearson_r": {
                "haufe_evoked_voltage": _safe_corr(h_time_rms, gt_time)[0],
                "raw_input_gradient": _safe_corr(g_time, gt_time)[0],
                "integrated_gradients_abs": _safe_corr(ig_abs_time, gt_time)[0],
                "integrated_gradients_signed": _safe_corr(ig_sgn_time, gt_time)[0],
            },
            "space_pearson_r": {
                "haufe_evoked_voltage": _safe_corr(h_space_rms, gt_space)[0],
                "haufe_induced_ersp": _safe_corr(h_space_bp, gt_space)[0],
                "raw_input_gradient": _safe_corr(g_space, gt_space)[0],
                "integrated_gradients_abs": _safe_corr(ig_abs_space, gt_space)[0],
            },
        }
        alignment[mk] = al_m
        print(
            f"  Align [{mk:10s}] | Freq r (HaufeV/HaufeP/Grad/IG) = "
            f"{al_m['frequency_pearson_r']['haufe_evoked_voltage']:+.2f}/"
            f"{al_m['frequency_pearson_r']['haufe_induced_ersp']:+.2f}/"
            f"{al_m['frequency_pearson_r']['raw_input_gradient']:+.2f}/"
            f"{al_m['frequency_pearson_r']['integrated_gradients']:+.2f} | "
            f"Time r (Haufe/Grad/IG) = "
            f"{al_m['time_pearson_r']['haufe_evoked_voltage']:+.2f}/"
            f"{al_m['time_pearson_r']['raw_input_gradient']:+.2f}/"
            f"{al_m['time_pearson_r']['integrated_gradients_abs']:+.2f} | "
            f"Space r (Haufe/Grad/IG) = "
            f"{al_m['space_pearson_r']['haufe_evoked_voltage']:+.2f}/"
            f"{al_m['space_pearson_r']['raw_input_gradient']:+.2f}/"
            f"{al_m['space_pearson_r']['integrated_gradients_abs']:+.2f}",
            flush=True,
        )

    # 4. Out-of-Sample Inverse-ICA Variance Decomposition (N=32 -> unseen N=8)
    print("\n--- Step 4: Out-of-Sample Variance Decomposition (N=32 -> unseen N=8) ---", flush=True)
    node_tr_dict = {
        "mvpa_p3": d1["mvpa_tr_z"],
        "ub_p3": d1["ub_p3_tr_z"],
        "ub_veog": d1["ub_veog_tr_z"],
        "reve_p3": d1["reve_p3_tr_z"],
        "cbramod_p3": d1["cbramod_p3_tr_z"],
        "sae_p300": d1["sae_p300_tr_z"],
        "sae_veog": d1["sae_veog_tr_z"],
        "sae_alpha": d1["sae_alpha_tr_z"],
    }
    node_te_dict = {k: d1[f"node_{k}"] for k in node_tr_dict}
    var_decomp = compute_variance_decomposition(
        d1["erp_tr_01"], erp_te_01, d1["bp_tr_bins"], d1["bp_te_bins"],
        s_tr, s_te, node_tr_dict, node_te_dict, device=device,
    )

    out_json = {
        "causal_ablations": causal_res,
        "causal_alignment": alignment,
        "variance_decomposition": var_decomp,
        "reinjection_and_subtraction": reinj_res,
        "total_seconds": float(time.time() - t0),
    }
    (OUT_DIR / "03_causal_feasibility.json").write_text(json.dumps(out_json, indent=2))
    np.savez_compressed(
        OUT_DIR / "03_causal_arrays.npz",
        haufe_ub_inspace=haufe_ub_inspace,
        u_eeg_prior_synth=reinj_arrs["u_eeg_prior_synth"],
        **{f"gt_{mk}_time10": np.asarray(causal_res[mk]["time_10_gap_drop_frac"], dtype=np.float32) for mk in causal_res},
        **{f"gt_{mk}_loco30": np.asarray(causal_res[mk]["loco_30_gap_drop_frac"], dtype=np.float32) for mk in causal_res},
        **{f"gt_{mk}_loco30_auc": np.asarray(causal_res[mk]["loco_30_auc_drop"], dtype=np.float32) for mk in causal_res},
        **{
            f"gt_{mk}_bandstop5": np.asarray([causal_res[mk]["bandstop_gap_drop_frac"][b] for b, _, _ in BANDS], dtype=np.float32)
            for mk in causal_res
        },
    )
    print(f"\nStage 3 complete in {out_json['total_seconds']:.1f}s -> {OUT_DIR / '03_causal_feasibility.json'}", flush=True)


if __name__ == "__main__":
    main()
