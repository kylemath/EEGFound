"""Stage 3b Patch: Strictly leak-free N=32 Haufe template & non-zero-init EEG-Prior Synthesis
for Closed-Loop Re-Injection and Surgical Rank-1 Subtraction.

Updates inverse_projection/results/03_causal_feasibility.json & 03_causal_arrays.npz in place.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

ROOT = Path("/Users/fulkanjou/EEGFound")
sys.path.insert(0, str(ROOT))

from benchmark.eeg_data import NEURALBENCH_TEST_SUBJECTS, load_erpcore_task
from benchmark.foundation_models import FM_SPECS, _build_fm_model, _preprocess_recording_for_spec, get_device
from mech_interp._mi_utils import clear_gpu, within_subject_demean

OUT_DIR = ROOT / "inverse_projection" / "results"


def _sub_auroc(y: np.ndarray, scores: np.ndarray, subs: np.ndarray) -> float:
    return float(np.mean([roc_auc_score(y[subs == sb], scores[subs == sb]) for sb in np.unique(subs)]))


def _gap(y: np.ndarray, scores: np.ndarray) -> float:
    return float(scores[y == 1].mean() - scores[y == 0].mean())


def _band_filter(X: np.ndarray, flo: float, fhi: float, sfreq: float = 200.0) -> np.ndarray:
    n_t = X.shape[-1]
    freqs = np.fft.rfftfreq(n_t, d=1.0 / sfreq)
    Xf = np.fft.rfft(X.astype(np.float64), axis=-1)
    Xf[:, :, (freqs >= flo) & (freqs <= fhi)] = 0.0
    return np.fft.irfft(Xf, n=n_t, axis=-1).astype(np.float32)


def main() -> None:
    t0 = time.time()
    device = get_device()
    print(f"=== STAGE 3b: LEAK-FREE N=32 RE-INJECTION & SURGICAL SUBTRACTION ({device}) ===", flush=True)

    ckpt = torch.load(OUT_DIR / "stage1_probes_and_sae.pt", map_location="cpu", weights_only=False)
    d1 = np.load(OUT_DIR / "stage1_test_domains.npz", allow_pickle=True)
    d2 = np.load(OUT_DIR / "02_projection_arrays.npz", allow_pickle=True)
    j3 = json.loads((OUT_DIR / "03_causal_feasibility.json").read_text())
    a3 = dict(np.load(OUT_DIR / "03_causal_arrays.npz", allow_pickle=True))

    y_te, s_te = d1["y_te"], d1["s_te"]
    s_tr = d1["s_tr"]
    erp_tr_01 = d1["erp_tr_01"]
    erp_te_01 = d1["erp_te_full"][:, :, 40:240]
    X_ub_te, pos_ub_te = d1["X_ub_te"], d1["pos_ub_te"]

    # Compute Haufe forward pattern in UB input space STRICTLY on N=32 training subjects!
    test_names = {f"sub-{n:03d}" for n in NEURALBENCH_TEST_SUBJECTS}
    recs = load_erpcore_task("P3", subjects=list(range(1, 41)))
    X_ub_tr_l = []
    for r in recs:
        if r.subject_id not in test_names:
            Xs, _, _ = _preprocess_recording_for_spec(r, FM_SPECS["ub_base"], tmin=0.0, duration=1.0)
            X_ub_tr_l.append(Xs)
    X_ub_tr = np.concatenate(X_ub_tr_l, 0)
    z_ub_tr_ws = within_subject_demean(d1["ub_p3_tr_z"].astype(np.float64), s_tr)
    z_ub_tr_ws /= z_ub_tr_ws.std() + 1e-12
    X_ub_tr_ws = within_subject_demean(X_ub_tr.reshape(len(X_ub_tr), -1), s_tr).reshape(X_ub_tr.shape)
    haufe_ub_tr = (np.tensordot(z_ub_tr_ws, X_ub_tr_ws, axes=([0], [0])) / len(z_ub_tr_ws)).astype(np.float32)

    # Also compute leak-free N=32 MVPA Haufe voltage pattern
    z_mv_tr_ws = within_subject_demean(d1["mvpa_tr_z"].astype(np.float64), s_tr)
    z_mv_tr_ws /= z_mv_tr_ws.std() + 1e-12
    X_er_tr_ws = within_subject_demean(erp_tr_01.reshape(len(erp_tr_01), -1), s_tr).reshape(erp_tr_01.shape)
    haufe_mvpa_tr = (np.tensordot(z_mv_tr_ws, X_er_tr_ws, axes=([0], [0])) / len(z_mv_tr_ws)).astype(np.float32)
    cos_tr_te = float(
        np.dot(haufe_ub_tr.ravel(), a3["haufe_ub_inspace"].ravel())
        / (np.linalg.norm(haufe_ub_tr) * np.linalg.norm(a3["haufe_ub_inspace"]) + 1e-12)
    )
    print(f"  N=32 Train vs N=8 Test Haufe-UB pattern cosine = {cos_tr_te:+.4f}", flush=True)

    # Load UB model
    ub, _ = _build_fm_model("ub_base", n_chans=30, n_times=200, device=device)
    ub.eval()
    for p in ub.parameters():
        p.requires_grad_(False)
    pr = ckpt["ub_p3"]
    w_t = torch.from_numpy(pr["w"]).to(device)
    b_t = float(pr["b"])
    mu_t = torch.from_numpy(pr["mu"]).to(device)
    sd_t = torch.from_numpy(pr["sd"]).to(device)

    def _ub_logits_torch(xb: torch.Tensor, pb: torch.Tensor) -> torch.Tensor:
        toks = ub(x=xb, channel_positions=pb).float().reshape(xb.shape[0], -1)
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
    base_auc = _sub_auroc(y_te, base_z, s_te)
    base_gap = _gap(y_te, base_z)
    thresh = 0.5 * (float(base_z[y_te == 1].mean()) + float(base_z[y_te == 0].mean()))
    input_rms = float(np.sqrt(np.mean(X_ub_te ** 2)))

    # 1. EEG-Prior Regularized Activation-Maximization Synthesis strictly optimized on N=32 Standard trials!
    rng = np.random.default_rng(7)
    std_tr_idx = rng.choice(np.where(d1["y_tr"] == 0)[0], size=48, replace=False)
    # Build matching pos tensor for N=32 (all ERP CORE P3 subjects share exact 30-ch MNI pos!)
    pos_one = pos_ub_te[0]
    Xs_syn = torch.from_numpy(X_ub_tr[std_tr_idx]).to(device)
    ps_syn = torch.from_numpy(np.repeat(pos_one[None, :, :], len(std_tr_idx), axis=0)).to(device)

    torch.manual_seed(42)
    # Initialize from small smooth noise (fixes 0/0 gradient NaN!)
    u_init = 0.05 * torch.randn((1, 30, 200), dtype=torch.float32, device=device)
    u_param = u_init.clone().detach().requires_grad_(True)
    opt = torch.optim.Adam([u_param], lr=0.05)
    freqs_t = torch.fft.rfftfreq(200, d=1.0 / 200.0).to(device)
    hf_w = (freqs_t > 20.0).float()

    for _step in range(50):
        rms_u = torch.sqrt(torch.mean(u_param ** 2) + 1e-6)
        u_norm = u_param / rms_u
        z_syn = _ub_logits_torch(Xs_syn + 0.35 * input_rms * u_norm, ps_syn).mean()
        tv_pen = torch.mean((u_norm[:, :, 1:] - u_norm[:, :, :-1]) ** 2)
        uf = torch.fft.rfft(u_norm, dim=-1)
        hf_pen = torch.mean((torch.abs(uf) ** 2) * hf_w) / 200.0
        loss = -z_syn + 15.0 * tv_pen + 5.0 * hf_pen
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    u_synth = u_param.detach().cpu().numpy()[0]
    assert np.all(np.isfinite(u_synth)), "u_synth still non-finite!"

    # Also compute leak-free N=32 Mean Input Gradient on 240 balanced N=32 trials!
    grad_tr_idx = np.concatenate([
        rng.choice(np.where(d1["y_tr"] == 1)[0], size=120, replace=False),
        rng.choice(np.where(d1["y_tr"] == 0)[0], size=120, replace=False),
    ])
    g_tr_sum = np.zeros((30, 200), dtype=np.float64)
    for i in range(0, len(grad_tr_idx), 32):
        idx_b = grad_tr_idx[i : i + 32]
        xb = torch.from_numpy(X_ub_tr[idx_b]).to(device).requires_grad_(True)
        pb = torch.from_numpy(np.repeat(pos_one[None, :, :], len(idx_b), axis=0)).to(device)
        z = _ub_logits_torch(xb, pb)
        g = torch.autograd.grad(z.sum(), xb)[0]
        g_tr_sum += g.detach().float().cpu().numpy().sum(axis=0)
    grad_mean_tr = (g_tr_sum / len(grad_tr_idx)).astype(np.float32)

    def _unit_rms(arr: np.ndarray) -> np.ndarray:
        return (arr / (math.sqrt(float(np.mean(arr ** 2))) + 1e-12)).astype(np.float32)

    u_haufe = _unit_rms(haufe_ub_tr)
    u_grad = _unit_rms(grad_mean_tr)
    u_ig = _unit_rms(d2["bp_ub_p3_ig_signed_30x200"])
    u_synth_n = _unit_rms(u_synth)
    u_shuf = _unit_rms(rng.permutation(u_haufe.ravel()).reshape(30, 200))

    # Compare spectral smoothness of the synthesized template vs Haufe vs Raw Gradient
    ff = np.fft.rfftfreq(200, d=1.0 / 200.0)
    def _low_freq_frac(u: np.ndarray) -> float:
        p = np.mean(np.abs(np.fft.rfft(u.astype(np.float64), axis=-1)) ** 2, axis=0)
        return float(p[(ff >= 0.5) & (ff <= 8.0)].sum() / (p[ff >= 0.5].sum() + 1e-12))

    print(
        f"  Delta+Theta (0.5-8 Hz) energy fraction: Haufe={_low_freq_frac(u_haufe)*100:.1f}%, "
        f"EEG-Prior Synth={_low_freq_frac(u_synth_n)*100:.1f}%, Mean Grad={_low_freq_frac(u_grad)*100:.1f}%",
        flush=True,
    )

    # Evaluate dose-response strictly on unseen N=8 Standard trials!
    std_te_idx = np.concatenate([
        rng.choice(np.where((s_te == sb) & (y_te == 0))[0], size=min(30, int(((s_te == sb) & (y_te == 0)).sum())), replace=False)
        for sb in np.unique(s_te)
    ])
    X_std = X_ub_te[std_te_idx]
    pos_std = pos_ub_te[std_te_idx]
    z_std_base = base_z[std_te_idx]

    templates = {
        "haufe_voltage": u_haufe,
        "mean_input_gradient": u_grad,
        "mean_signed_ig": u_ig,
        "eeg_prior_synthesis": u_synth_n,
        "shuffled_null": u_shuf,
    }
    alphas = [0.0, 0.05, 0.10, 0.25, 0.50, 1.00]
    dose_resp: dict = {
        "alphas_rms_frac": alphas,
        "template_delta_theta_frac": {k: _low_freq_frac(v) for k, v in templates.items()},
        "haufe_train_vs_test_cosine": cos_tr_te,
    }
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
            f"  Leak-Free Re-Inject [{tname:20s}] @0.10: dZ/Gap={shifts_gap[2]:+.2f} ({flip_rates[2]*100:4.1f}%) | "
            f"@0.25: {shifts_gap[3]:+.2f} ({flip_rates[3]*100:4.1f}%) | @0.50: {shifts_gap[4]:+.2f} ({flip_rates[4]*100:4.1f}%)",
            flush=True,
        )

    # Leak-free Surgical Rank-1 Subtraction (using strictly N=32 Haufe patterns!)
    def _proj_out(X_arr: np.ndarray, tmpl: np.ndarray) -> np.ndarray:
        v = tmpl.reshape(-1).astype(np.float64)
        v /= np.linalg.norm(v) + 1e-12
        Xf = X_arr.reshape(len(X_arr), -1).astype(np.float64)
        return (Xf - np.outer(Xf @ v, v)).reshape(X_arr.shape).astype(np.float32)

    z_ub_sub1 = _ub_logits_np(_proj_out(X_ub_te, u_haufe), pos_ub_te)
    ub_sub1_auc = _sub_auroc(y_te, z_ub_sub1, s_te)
    ub_sub1_gap = float(_gap(y_te, z_ub_sub1) / max(abs(base_gap), 1e-8))

    z_ub_no_erp = _ub_logits_np(_band_filter(X_ub_te, 0.5, 6.0), pos_ub_te)
    ub_no_erp_auc = _sub_auroc(y_te, z_ub_no_erp, s_te)
    ub_no_erp_gap = float(_gap(y_te, z_ub_no_erp) / max(abs(base_gap), 1e-8))

    p_m = ckpt["mvpa_p3"]
    def _mvpa_score(Xe: np.ndarray) -> np.ndarray:
        return ((Xe.reshape(len(Xe), -1) - p_m["mu"]) / p_m["sd"]) @ p_m["w"] + p_m["b"]

    z_mv_base = _mvpa_score(erp_te_01)
    mv_base_auc = _sub_auroc(y_te, z_mv_base, s_te)
    mv_base_gap = _gap(y_te, z_mv_base)
    z_mv_sub1 = _mvpa_score(_proj_out(erp_te_01, haufe_mvpa_tr))
    mv_sub1_auc = _sub_auroc(y_te, z_mv_sub1, s_te)
    mv_sub1_gap = float(_gap(y_te, z_mv_sub1) / max(abs(mv_base_gap), 1e-8))
    z_mv_no_erp = _mvpa_score(_band_filter(erp_te_01, 0.5, 6.0))
    mv_no_erp_auc = _sub_auroc(y_te, z_mv_no_erp, s_te)
    mv_no_erp_gap = float(_gap(y_te, z_mv_no_erp) / max(abs(mv_base_gap), 1e-8))

    # Classical ICA P3 component subtraction on MVPA & UB
    ica_d = ckpt["ica"]
    k_p3 = ica_d["idx_p3"]
    Xc = erp_te_01 - ica_d["mean"][None, :, None]
    s_p3 = np.einsum("c,nct->nt", ica_d["W"][k_p3], Xc)
    X_ica_sub = erp_te_01 - np.einsum("c,nt->nct", ica_d["A"][:, k_p3], s_p3)
    z_mv_ica = _mvpa_score(X_ica_sub)
    mv_ica_auc = _sub_auroc(y_te, z_mv_ica, s_te)
    mv_ica_gap = float(_gap(y_te, z_mv_ica) / max(abs(mv_base_gap), 1e-8))

    subtraction = {
        "ub_p3": {
            "base_auroc": base_auc,
            "after_rank1_haufe_sub_auroc": ub_sub1_auc,
            "after_rank1_haufe_sub_gap_retained": ub_sub1_gap,
            "after_0p5_6hz_erp_sub_auroc": ub_no_erp_auc,
            "after_0p5_6hz_erp_sub_gap_retained": ub_no_erp_gap,
        },
        "canonical_mvpa": {
            "base_auroc": mv_base_auc,
            "after_rank1_haufe_sub_auroc": mv_sub1_auc,
            "after_rank1_haufe_sub_gap_retained": mv_sub1_gap,
            "after_0p5_6hz_erp_sub_auroc": mv_no_erp_auc,
            "after_0p5_6hz_erp_sub_gap_retained": mv_no_erp_gap,
            "after_ica_p3_sub_auroc": mv_ica_auc,
            "after_ica_p3_sub_gap_retained": mv_ica_gap,
        },
    }
    print(
        f"  Leak-Free Rank-1 Haufe Subtraction (N=32 template -> unseen N=8):\n"
        f"    MVPA: AUC {mv_base_auc:.3f} -> {mv_sub1_auc:.3f} (gap retained={mv_sub1_gap*100:.1f}%)\n"
        f"    UB:   AUC {base_auc:.3f} -> {ub_sub1_auc:.3f} (gap retained={ub_sub1_gap*100:.1f}%)\n"
        f"  Slow 0.5-6Hz Band-Stop:\n"
        f"    MVPA: AUC {mv_no_erp_auc:.3f} (gap retained={mv_no_erp_gap*100:.1f}%)\n"
        f"    UB:   AUC {ub_no_erp_auc:.3f} (gap retained={ub_no_erp_gap*100:.1f}%)",
        flush=True,
    )

    j3["reinjection_and_subtraction"] = {
        "dose_response": dose_resp,
        "surgical_subtraction": subtraction,
    }
    (OUT_DIR / "03_causal_feasibility.json").write_text(json.dumps(j3, indent=2))
    a3["haufe_ub_inspace_tr32"] = haufe_ub_tr
    a3["u_eeg_prior_synth"] = u_synth_n
    a3["grad_mean_ub_tr32"] = grad_mean_tr
    np.savez_compressed(OUT_DIR / "03_causal_arrays.npz", **a3)
    del ub
    clear_gpu()
    print(f"Stage 3b patch complete in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
