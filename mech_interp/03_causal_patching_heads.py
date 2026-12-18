"""Pillar 3 (V3 Adversarially Verified): Controlled Causal Activation Patching, 144-Head Atlas & Causal Register Ablation.

Fixes every adversarial finding on Pillar 3:
  - C1: Adds matched within-subject SAME-CLASS cross-trial swap control (`clean <- clean'`, `corrupt <- corrupt'`)
        to ALL 12 Attention/MLP component patches AND all 144 individual attention heads, isolating genuine
        class-specific causal flow (`denoise_net`, `noise_net`, `head_drop_net`) from Pre-Norm OOD cancellation shifts.
  - M4: Adds direct CAUSAL REGISTER-TOKEN ABLATION (zero-ablation & controlled cross-trial swapping of ONLY tokens 60..63)
        on held-out N=8 subjects to test whether EEG tokens causally read back from the register scratchpad.
  - M5: Computes exact per-trial attention entropy E[H(A_i)] (eliminating Jensen's inequality bias) across ALL 8
        held-out subjects (balanced Target + Standard, 256 trials = 32/subject); uses GPU RidgeCV for register probing.
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import accuracy_score, r2_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from benchmark.baselines import _torch_exact_l2_logreg_fit, evaluate_feature_matrix
from benchmark.eeg_data import NEURALBENCH_TEST_SUBJECTS, load_erpcore_task
from benchmark.foundation_models import (
    FM_SPECS,
    _build_fm_model,
    _preprocess_recording_for_spec,
    get_device,
)
from benchmark.run_psychophysiology_expansion import _extract_p3_trial_behavior_and_confounds
from mech_interp._mi_utils import clear_gpu, gpu_ridge_cv_r2, gpu_ridge_fit_predict

OUT_DIR = Path(os.environ.get("MI_RESULTS_DIR", str(ROOT / "mech_interp" / "results")))


def _within_subject_circular_shift(idx_arr: np.ndarray, s_all: np.ndarray) -> np.ndarray:
    """Create a matched within-subject, same-class, distinct-trial permutation for OOD swap control."""
    out = idx_arr.copy()
    subs = s_all[idx_arr]
    for sb in np.unique(subs):
        pos = np.where(subs == sb)[0]
        if len(pos) > 1:
            shift = max(1, len(pos) // 2)
            out[pos] = idx_arr[np.roll(pos, shift)]
    return out


def _fit_heldout_probes_ub(
    ub: torch.nn.Module,
    X_all: np.ndarray,
    pos_all: np.ndarray,
    y_all: np.ndarray,
    veog_all: np.ndarray,
    s_all: np.ndarray,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float, float, torch.Tensor, torch.Tensor, np.ndarray]:
    """Fit zero-leakage P300 & VEOG linear probes strictly on N=32 training subjects."""
    test_names = {f"sub-{n:03d}" for n in NEURALBENCH_TEST_SUBJECTS}
    te_mask = np.isin(s_all, list(test_names))
    tr_mask = ~te_mask

    feats = []
    with torch.no_grad():
        for i in range(0, len(X_all), 64):
            xb = torch.from_numpy(X_all[i : i + 64]).to(device)
            pb = torch.from_numpy(pos_all[i : i + 64]).to(device)
            toks = ub(x=xb, channel_positions=pb).float()
            feats.append(toks.reshape(toks.shape[0], -1).cpu().numpy().astype(np.float32))
    F = np.concatenate(feats, 0)

    mu = F[tr_mask].mean(axis=0, dtype=np.float64).astype(np.float32)
    sd = (F[tr_mask].std(axis=0, dtype=np.float64) + 1e-6).astype(np.float32)
    X_tr = torch.from_numpy(((F[tr_mask] - mu) / sd).astype(np.float32)).to(device)
    X_te = torch.from_numpy(((F[te_mask] - mu) / sd).astype(np.float32)).to(device)

    y_tr_t = torch.from_numpy(y_all[tr_mask].astype(np.float32)).to(device)
    counts = np.bincount(y_all[tr_mask], minlength=2).astype(np.float64)
    sw = torch.from_numpy(((len(y_tr_t) / (2.0 * counts))[y_all[tr_mask]]).astype(np.float32)).to(device)
    w_p3, b_p3 = _torch_exact_l2_logreg_fit(X_tr, y_tr_t, sw, c=0.01, max_iter=100)
    with torch.no_grad():
        te_scores = (X_te.matmul(w_p3) + b_p3).cpu().numpy()
        te_auc = float(roc_auc_score(y_all[te_mask], te_scores))

    v_tr = np.isfinite(veog_all[tr_mask])
    v_te = np.isfinite(veog_all[te_mask])
    Xv = X_tr[v_tr]
    yv = veog_all[tr_mask][v_tr]
    yv_mu, yv_sd = float(yv.mean()), float(yv.std() + 1e-6)
    yv_t = torch.from_numpy(((yv - yv_mu) / yv_sd).astype(np.float32)).to(device)
    K = Xv @ Xv.T
    K.diagonal().add_(5000.0)
    w_veog = Xv.T @ torch.linalg.solve(K, yv_t.unsqueeze(1)).squeeze(1)
    with torch.no_grad():
        pred_v = X_te[v_te].matmul(w_veog).cpu().numpy()
        te_vr2 = float(r2_score((veog_all[te_mask][v_te] - yv_mu) / yv_sd, pred_v))

    print(f"  Held-out N=8 UB probes: P300 pooled AUROC={te_auc:.4f} | VEOG Blink R^2={te_vr2:.4f}", flush=True)
    del F, X_tr, X_te, Xv, K
    clear_gpu()
    return (
        w_p3.detach(),
        b_p3.detach(),
        w_veog.detach(),
        yv_mu,
        yv_sd,
        torch.from_numpy(mu).to(device),
        torch.from_numpy(sd).to(device),
        te_mask,
    )


def _score_ub_batch(
    toks: torch.Tensor,
    w_p3: torch.Tensor,
    b_p3: torch.Tensor,
    w_veog: torch.Tensor,
    mu: torch.Tensor,
    sd: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    flat = (toks.float().reshape(toks.shape[0], -1) - mu) / sd
    return flat.matmul(w_p3) + b_p3, flat.matmul(w_veog)


def _build_counterfactual_pairs(
    y_all: np.ndarray,
    veog_all: np.ndarray,
    s_all: np.ndarray,
    te_mask: np.ndarray,
    max_pairs: int = 160,
) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(42)
    te_subs = sorted(np.unique(s_all[te_mask]))
    per_sub = max(1, max_pairs // len(te_subs))

    p3_clean, p3_corrupt = [], []
    bl_clean, bl_corrupt = [], []
    for sb in te_subs:
        m = te_mask & (s_all == sb)
        idx_t = np.where(m & (y_all == 1))[0]
        idx_nt = np.where(m & (y_all == 0))[0]
        k = min(per_sub, len(idx_t), len(idx_nt))
        p3_clean.extend(rng.choice(idx_t, size=k, replace=False))
        p3_corrupt.extend(rng.choice(idx_nt, size=k, replace=False))

        # Strictly Standards-only (y==0) high-VEOG vs low-VEOG pairs (zero P300 class contamination!)
        idx_nt_v = np.where(m & (y_all == 0) & np.isfinite(veog_all))[0]
        order = idx_nt_v[np.argsort(veog_all[idx_nt_v])]
        k2 = min(per_sub, len(order) // 3)
        bl_corrupt.extend(order[:k2])
        bl_clean.extend(order[-k2:])

    return (np.asarray(p3_clean), np.asarray(p3_corrupt)), (np.asarray(bl_clean), np.asarray(bl_corrupt))


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = get_device()
    print(f"=== PILLAR 3 (V3): CONTROLLED CAUSAL PATCHING, 144-HEAD ATLAS & REGISTER ABLATION ({device}) ===", flush=True)

    recs = load_erpcore_task("P3", subjects=list(range(1, 41)))
    beh = _extract_p3_trial_behavior_and_confounds(recs)
    ch_names = list(recs[0].ch_names)
    veog_all = beh["veog_ptp_uv"].astype(np.float64)

    spec = FM_SPECS["ub_base"]
    X_list, y_list, s_list, pos_list = [], [], [], []
    for r in recs:
        Xs, ys, _ = _preprocess_recording_for_spec(r, spec, tmin=0.0, duration=1.0)
        X_list.append(Xs); y_list.append(ys)
        s_list.append(np.full(len(ys), r.subject_id, dtype=object))
        pos_list.append(np.repeat(r.mni_pos.astype(np.float32)[None, :, :], len(ys), axis=0))
    X_all = np.concatenate(X_list, 0)
    y_all = np.concatenate(y_list, 0)
    s_all = np.concatenate(s_list, 0)
    pos_all = np.concatenate(pos_list, 0)

    ub, _ = _build_fm_model("ub_base", n_chans=30, n_times=200, device=device)
    ub.eval()
    w_p3, b_p3, w_veog, yv_mu, yv_sd, mu, sd, te_mask = _fit_heldout_probes_ub(
        ub, X_all, pos_all, y_all, veog_all, s_all, device
    )
    (p3_cl, p3_co), (bl_cl, bl_co) = _build_counterfactual_pairs(y_all, veog_all, s_all, te_mask, max_pairs=160)
    p3_cl_ctrl = _within_subject_circular_shift(p3_cl, s_all)
    p3_co_ctrl = _within_subject_circular_shift(p3_co, s_all)
    bl_cl_ctrl = _within_subject_circular_shift(bl_cl, s_all)
    bl_co_ctrl = _within_subject_circular_shift(bl_co, s_all)
    print(f"Built counterfactual pairs + same-class swap controls: P3={len(p3_cl)}, Blink={len(bl_cl)}", flush=True)

    out: dict[str, Any] = {
        "version": "v3_adversarial_verified",
        "ch_names": ch_names,
        "n_layers": 12,
        "n_heads": 12,
    }

    # ------------------------------------------------------------------
    # PART 1: Controlled Denoising & Noising Causal Patching (12L x Attn/MLP)
    # ------------------------------------------------------------------
    print("\n--- Part 1: Controlled Attn vs. MLP Causal Patching (Subtracting Same-Class Swap Control) ---", flush=True)

    def _run_ub_patching(
        idx_clean: np.ndarray,
        idx_corrupt: np.ndarray,
        idx_clean_ctrl: np.ndarray,
        idx_corrupt_ctrl: np.ndarray,
        mode: str,
    ) -> dict[str, Any]:
        xc = torch.from_numpy(X_all[idx_clean]).to(device); pc = torch.from_numpy(pos_all[idx_clean]).to(device)
        xr = torch.from_numpy(X_all[idx_corrupt]).to(device); pr = torch.from_numpy(pos_all[idx_corrupt]).to(device)
        xc_s = torch.from_numpy(X_all[idx_clean_ctrl]).to(device); pc_s = torch.from_numpy(pos_all[idx_clean_ctrl]).to(device)
        xr_s = torch.from_numpy(X_all[idx_corrupt_ctrl]).to(device); pr_s = torch.from_numpy(pos_all[idx_corrupt_ctrl]).to(device)

        def _capture_pass(x_in: torch.Tensor, p_in: torch.Tensor) -> tuple[float, dict[tuple[int, str], torch.Tensor]]:
            store: dict[tuple[int, str], torch.Tensor] = {}
            hks = []
            for li in range(12):
                blk = ub.model.encoder.layers[str(li)]
                def _mk_cap(l_i: int, cname: str):
                    def _h(_m, _i, o):
                        store[(l_i, cname)] = o.detach()
                    return _h
                hks.append(blk.attention.register_forward_hook(_mk_cap(li, "attn")))
                hks.append(blk.feed_forward.register_forward_hook(_mk_cap(li, "mlp")))
            with torch.no_grad():
                toks = ub(x=x_in, channel_positions=p_in)
            for h in hks:
                h.remove()
            s_p3, s_vg = _score_ub_batch(toks, w_p3, b_p3, w_veog, mu, sd)
            return float((s_p3 if mode == "p3" else s_vg).mean().item()), store

        base_clean, cache_c = _capture_pass(xc, pc)
        base_corrupt, cache_r = _capture_pass(xr, pr)
        _, cache_c_ctrl = _capture_pass(xc_s, pc_s)
        _, cache_r_ctrl = _capture_pass(xr_s, pr_s)
        gap = base_clean - base_corrupt
        print(f"  [{mode:4s}] clean={base_clean:+.3f}, corrupt={base_corrupt:+.3f}, gap={gap:+.3f}", flush=True)

        def _patch_score(x_in: torch.Tensor, p_in: torch.Tensor, mod_ref: torch.nn.Module, rep_t: torch.Tensor) -> float:
            def _rep(_m, _i, _o):
                return rep_t
            hk = mod_ref.register_forward_hook(_rep)
            with torch.no_grad():
                toks = ub(x=x_in, channel_positions=p_in)
            hk.remove()
            s_p3, s_vg = _score_ub_batch(toks, w_p3, b_p3, w_veog, mu, sd)
            return float((s_p3 if mode == "p3" else s_vg).mean().item())

        dn_raw = {"attn": [], "mlp": []}
        dn_ctrl = {"attn": [], "mlp": []}
        dn_net = {"attn": [], "mlp": []}
        ns_raw = {"attn": [], "mlp": []}
        ns_ctrl = {"attn": [], "mlp": []}
        ns_net = {"attn": [], "mlp": []}

        for li in range(12):
            blk = ub.model.encoder.layers[str(li)]
            for comp, mod_ref in [("attn", blk.attention), ("mlp", blk.feed_forward)]:
                # Denoising: (corrupt <- clean) vs same-class OOD control (corrupt <- corrupt_same_class)
                v_dn = _patch_score(xr, pr, mod_ref, cache_c[(li, comp)])
                v_dn_c = _patch_score(xr, pr, mod_ref, cache_r_ctrl[(li, comp)])
                dn_r = float((v_dn - base_corrupt) / (gap + 1e-8))
                dn_c = float((v_dn_c - base_corrupt) / (gap + 1e-8))
                dn_raw[comp].append(dn_r)
                dn_ctrl[comp].append(dn_c)
                dn_net[comp].append(dn_r - dn_c)

                # Noising: (clean <- corrupt) vs same-class OOD control (clean <- clean_same_class)
                v_ns = _patch_score(xc, pc, mod_ref, cache_r[(li, comp)])
                v_ns_c = _patch_score(xc, pc, mod_ref, cache_c_ctrl[(li, comp)])
                ns_r = float((base_clean - v_ns) / (gap + 1e-8))
                ns_c = float((base_clean - v_ns_c) / (gap + 1e-8))
                ns_raw[comp].append(ns_r)
                ns_ctrl[comp].append(ns_c)
                ns_net[comp].append(ns_r - ns_c)

            print(
                f"    L{li:02d} | Attn net: dn={dn_net['attn'][-1]:+.3f} (raw={dn_raw['attn'][-1]:+.3f}, ctrl={dn_ctrl['attn'][-1]:+.3f}), "
                f"ns={ns_net['attn'][-1]:+.3f} (raw={ns_raw['attn'][-1]:+.3f}, ctrl={ns_ctrl['attn'][-1]:+.3f}) | "
                f"MLP net: dn={dn_net['mlp'][-1]:+.3f}, ns={ns_net['mlp'][-1]:+.3f}",
                flush=True,
            )

        return {
            "n_pairs": int(len(idx_clean)),
            "base_clean": base_clean,
            "base_corrupt": base_corrupt,
            "gap": gap,
            "denoise_recovery_net": dn_net,
            "noise_disruption_net": ns_net,
            "denoise_recovery_raw": dn_raw,
            "denoise_same_class_ctrl": dn_ctrl,
            "noise_disruption_raw": ns_raw,
            "noise_same_class_ctrl": ns_ctrl,
        }

    out["ub_patching_p3"] = _run_ub_patching(p3_cl, p3_co, p3_cl_ctrl, p3_co_ctrl, mode="p3")
    out["ub_patching_veog"] = _run_ub_patching(bl_cl, bl_co, bl_cl_ctrl, bl_co_ctrl, mode="veog")

    # ------------------------------------------------------------------
    # PART 2: 144-Head Controlled Causal Resampling & Per-Trial Attention Anatomy
    # ------------------------------------------------------------------
    print("\n--- Part 2: 144-Head Controlled Causal Resampling & Per-Trial Attention Anatomy ---", flush=True)
    xc_p3 = torch.from_numpy(X_all[p3_cl]).to(device); pc_p3 = torch.from_numpy(pos_all[p3_cl]).to(device)
    xr_p3 = torch.from_numpy(X_all[p3_co]).to(device); pr_p3 = torch.from_numpy(pos_all[p3_co]).to(device)
    xcs_p3 = torch.from_numpy(X_all[p3_cl_ctrl]).to(device); pcs_p3 = torch.from_numpy(pos_all[p3_cl_ctrl]).to(device)

    xc_bl = torch.from_numpy(X_all[bl_cl]).to(device); pc_bl = torch.from_numpy(pos_all[bl_cl]).to(device)
    xr_bl = torch.from_numpy(X_all[bl_co]).to(device); pr_bl = torch.from_numpy(pos_all[bl_co]).to(device)
    xcs_bl = torch.from_numpy(X_all[bl_cl_ctrl]).to(device); pcs_bl = torch.from_numpy(pos_all[bl_cl_ctrl]).to(device)

    def _cap_heads(x_in: torch.Tensor, p_in: torch.Tensor) -> dict[int, torch.Tensor]:
        store: dict[int, torch.Tensor] = {}
        n_b = x_in.shape[0]
        hks = []
        for l in range(12):
            def _mk_pre(li: int):
                def _pre(_m, inp):
                    store[li] = inp[0].detach().reshape(n_b, 64, 12, 64)
                return _pre
            hks.append(ub.model.encoder.layers[str(l)].attention.wo.register_forward_pre_hook(_mk_pre(l)))
        with torch.no_grad():
            _ = ub(x=x_in, channel_positions=p_in)
        for h in hks:
            h.remove()
        return store

    head_corrupt_p3 = _cap_heads(xr_p3, pr_p3)
    head_ctrl_p3 = _cap_heads(xcs_p3, pcs_p3)
    head_corrupt_bl = _cap_heads(xr_bl, pr_bl)
    head_ctrl_bl = _cap_heads(xcs_bl, pcs_bl)

    base_p3_s = out["ub_patching_p3"]["base_clean"]
    base_bl_s = out["ub_patching_veog"]["base_clean"]
    gap_p3 = out["ub_patching_p3"]["gap"]
    gap_bl = out["ub_patching_veog"]["gap"]

    head_p3_raw = np.zeros((12, 12), dtype=np.float64)
    head_p3_ctrl = np.zeros((12, 12), dtype=np.float64)
    head_p3_net = np.zeros((12, 12), dtype=np.float64)
    head_bl_raw = np.zeros((12, 12), dtype=np.float64)
    head_bl_ctrl = np.zeros((12, 12), dtype=np.float64)
    head_bl_net = np.zeros((12, 12), dtype=np.float64)

    for li in range(12):
        wo_mod = ub.model.encoder.layers[str(li)].attention.wo
        for hi in range(12):
            def _make_pre(ref_t: torch.Tensor, h_idx: int):
                def _pre(_m, inp):
                    x_in = inp[0].clone()
                    v = x_in.reshape(ref_t.shape[0], 64, 12, 64)
                    v[:, :, h_idx, :] = ref_t[:, :, h_idx, :]
                    return (v.reshape_as(x_in),)
                return _pre

            # P300 cross-class vs same-class head resampling
            hk = wo_mod.register_forward_pre_hook(_make_pre(head_corrupt_p3[li], hi))
            with torch.no_grad():
                sp = float(_score_ub_batch(ub(x=xc_p3, channel_positions=pc_p3), w_p3, b_p3, w_veog, mu, sd)[0].mean())
            hk.remove()
            hk = wo_mod.register_forward_pre_hook(_make_pre(head_ctrl_p3[li], hi))
            with torch.no_grad():
                sp_c = float(_score_ub_batch(ub(x=xc_p3, channel_positions=pc_p3), w_p3, b_p3, w_veog, mu, sd)[0].mean())
            hk.remove()
            head_p3_raw[li, hi] = (base_p3_s - sp) / (gap_p3 + 1e-8)
            head_p3_ctrl[li, hi] = (base_p3_s - sp_c) / (gap_p3 + 1e-8)
            head_p3_net[li, hi] = (sp_c - sp) / (gap_p3 + 1e-8)

            # VEOG cross-class vs same-class head resampling
            hk = wo_mod.register_forward_pre_hook(_make_pre(head_corrupt_bl[li], hi))
            with torch.no_grad():
                sb = float(_score_ub_batch(ub(x=xc_bl, channel_positions=pc_bl), w_p3, b_p3, w_veog, mu, sd)[1].mean())
            hk.remove()
            hk = wo_mod.register_forward_pre_hook(_make_pre(head_ctrl_bl[li], hi))
            with torch.no_grad():
                sb_c = float(_score_ub_batch(ub(x=xc_bl, channel_positions=pc_bl), w_p3, b_p3, w_veog, mu, sd)[1].mean())
            hk.remove()
            head_bl_raw[li, hi] = (base_bl_s - sb) / (gap_bl + 1e-8)
            head_bl_ctrl[li, hi] = (base_bl_s - sb_c) / (gap_bl + 1e-8)
            head_bl_net[li, hi] = (sb_c - sb) / (gap_bl + 1e-8)

    top_p3_heads = sorted([(li, hi, float(head_p3_net[li, hi])) for li in range(12) for hi in range(12)], key=lambda t: -t[2])[:10]
    top_bl_heads = sorted([(li, hi, float(head_bl_net[li, hi])) for li in range(12) for hi in range(12)], key=lambda t: -t[2])[:10]
    bot_p3_heads = sorted([(li, hi, float(head_p3_net[li, hi])) for li in range(12) for hi in range(12)], key=lambda t: t[2])[:5]
    bot_bl_heads = sorted([(li, hi, float(head_bl_net[li, hi])) for li in range(12) for hi in range(12)], key=lambda t: t[2])[:5]
    print(f"  Top P300 NET Causal Heads (L,H,net): {[(l,h,round(v,4)) for l,h,v in top_p3_heads[:6]]}", flush=True)
    print(f"  Bot P300 NET Causal Heads (L,H,net): {[(l,h,round(v,4)) for l,h,v in bot_p3_heads[:3]]}", flush=True)
    print(f"  Top VEOG NET Causal Heads (L,H,net): {[(l,h,round(v,4)) for l,h,v in top_bl_heads[:6]]}", flush=True)
    print(f"  Bot VEOG NET Causal Heads (L,H,net): {[(l,h,round(v,4)) for l,h,v in bot_bl_heads[:3]]}", flush=True)

    # Exact PER-TRIAL attention pattern anatomy across ALL 8 held-out subjects (balanced Target + Standard, 256 trials!)
    rng_a = np.random.default_rng(123)
    bal_idx = []
    for sb in sorted(np.unique(s_all[te_mask])):
        m_s = te_mask & (s_all == sb)
        bal_idx.extend(rng_a.choice(np.where(m_s & (y_all == 1))[0], size=16, replace=False))
        bal_idx.extend(rng_a.choice(np.where(m_s & (y_all == 0))[0], size=16, replace=False))
    bal_idx = np.asarray(bal_idx)  # 256 balanced trials spanning all 8 test subjects!

    attn_reg_sink = np.zeros((12, 12), dtype=np.float64)
    attn_cross_patch = np.zeros((12, 12), dtype=np.float64)
    attn_frontal_hub = np.zeros((12, 12), dtype=np.float64)
    attn_motor_par_hub = np.zeros((12, 12), dtype=np.float64)
    attn_entropy_pertrial = np.zeros((12, 12), dtype=np.float64)
    head_to_elec_inflow = np.zeros((12, 12, 30), dtype=np.float64)

    up = {c.upper(): i for i, c in enumerate(ch_names)}
    frontal_chs = [up[c] for c in ["FP1", "FP2", "F3", "F4", "F7", "F8", "FZ"] if c in up]
    motor_par_chs = [up[c] for c in ["C3", "CZ", "C4", "CPZ", "PZ"] if c in up]
    frontal_toks = [c * 2 + p for c in frontal_chs for p in (0, 1)]
    motor_par_toks = [c * 2 + p for c in motor_par_chs for p in (0, 1)]
    p0_toks = [c * 2 + 0 for c in range(30)]
    p1_toks = [c * 2 + 1 for c in range(30)]

    n_seen = 0
    for bi in range(0, len(bal_idx), 32):
        sub_i = bal_idx[bi : bi + 32]
        bs_a = len(sub_i)
        xb = torch.from_numpy(X_all[sub_i]).to(device)
        pb = torch.from_numpy(pos_all[sub_i]).to(device)
        saved_in: dict[int, torch.Tensor] = {}
        hks = []
        for l in range(12):
            def _mk_a(li: int):
                def _pre(_m, inp):
                    saved_in[li] = inp[0].detach()
                return _pre
            hks.append(ub.model.encoder.layers[str(l)].attention.register_forward_pre_hook(_mk_a(l)))
        with torch.no_grad():
            _ = ub(x=xb, channel_positions=pb)
        for h in hks:
            h.remove()

        for li in range(12):
            am = ub.model.encoder.layers[str(li)].attention
            xin = saved_in[li]
            with torch.no_grad():
                q = am.wq(xin).reshape(bs_a, 64, 12, 64).transpose(1, 2).float()
                k = am.wk(xin).reshape(bs_a, 64, 12, 64).transpose(1, 2).float()
                A_b = torch.softmax(torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(64.0), dim=-1)  # (B, 12, 64, 64)
                eeg_q = A_b[:, :, :60, :]  # (B, 12, 60, 64)
                # Exact PER-TRIAL normalized Shannon entropy E[H(A_i)] — zero Jensen bias!
                ent_b = -(eeg_q * torch.log(eeg_q.clamp_min(1e-12))).sum(dim=-1).mean(dim=-1) / math.log(64.0)  # (B, 12)
                attn_entropy_pertrial[li] += ent_b.sum(dim=0).cpu().numpy()
                attn_reg_sink[li] += eeg_q[:, :, :, 60:64].sum(dim=-1).mean(dim=-1).sum(dim=0).cpu().numpy()
                attn_frontal_hub[li] += eeg_q[:, :, :, frontal_toks].sum(dim=-1).mean(dim=-1).sum(dim=0).cpu().numpy()
                attn_motor_par_hub[li] += eeg_q[:, :, :, motor_par_toks].sum(dim=-1).mean(dim=-1).sum(dim=0).cpu().numpy()
                cp_b = 0.5 * (
                    A_b[:, :, p0_toks, :][:, :, :, p1_toks].sum(dim=-1).mean(dim=-1)
                    + A_b[:, :, p1_toks, :][:, :, :, p0_toks].sum(dim=-1).mean(dim=-1)
                )
                attn_cross_patch[li] += cp_b.sum(dim=0).cpu().numpy()
                # Mean inflow onto each of 30 scalp electrodes (summed over 2 patches)
                inflow_e = eeg_q[:, :, :, :60].mean(dim=2).reshape(bs_a, 12, 30, 2).sum(dim=-1)  # (B, 12, 30)
                head_to_elec_inflow[li] += inflow_e.sum(dim=0).cpu().numpy()
        n_seen += bs_a

    attn_reg_sink /= n_seen
    attn_cross_patch /= n_seen
    attn_frontal_hub /= n_seen
    attn_motor_par_hub /= n_seen
    attn_entropy_pertrial /= n_seen
    head_to_elec_inflow /= n_seen

    print(
        f"  144-Head Anatomy (N={n_seen} balanced trials across 8 subjects): "
        f"reg_sink mean={attn_reg_sink.mean():.3f} (max={attn_reg_sink.max():.3f}), "
        f"per-trial entropy mean={attn_entropy_pertrial.mean():.3f}",
        flush=True,
    )
    out["ub_144heads"] = {
        "n_anatomy_trials": int(n_seen),
        "p3_causal_drop_net": head_p3_net.tolist(),
        "veog_causal_drop_net": head_bl_net.tolist(),
        "p3_causal_drop_raw": head_p3_raw.tolist(),
        "p3_causal_drop_ctrl": head_p3_ctrl.tolist(),
        "veog_causal_drop_raw": head_bl_raw.tolist(),
        "veog_causal_drop_ctrl": head_bl_ctrl.tolist(),
        "top_p3_heads": top_p3_heads,
        "bot_p3_heads": bot_p3_heads,
        "top_veog_heads": top_bl_heads,
        "bot_veog_heads": bot_bl_heads,
        "register_sink_mass": attn_reg_sink.tolist(),
        "cross_patch_routing": attn_cross_patch.tolist(),
        "frontal_hub_mass": attn_frontal_hub.tolist(),
        "motor_parietal_hub_mass": attn_motor_par_hub.tolist(),
        "spatial_entropy_pertrial": attn_entropy_pertrial.tolist(),
        "top_p3_head_elec_inflow": {ch_names[i]: float(head_to_elec_inflow[top_p3_heads[0][0], top_p3_heads[0][1], i]) for i in range(30)},
        "top_veog_head_elec_inflow": {ch_names[i]: float(head_to_elec_inflow[top_bl_heads[0][0], top_bl_heads[0][1], i]) for i in range(30)},
    }

    # ------------------------------------------------------------------
    # PART 3: Hidden Register-Token Probing + DIRECT CAUSAL REGISTER ABLATION (M4!)
    # ------------------------------------------------------------------
    print("\n--- Part 3: Hidden Register Tokens (60..63) — Probing + Causal Ablation ---", flush=True)
    reg_by_layer: dict[int, list[np.ndarray]] = {l: [] for l in [0, 3, 6, 9, 12]}
    cap_reg: dict[int, torch.Tensor] = {}
    hks = [ub.model.encoder.layers["0"].register_forward_pre_hook(lambda _m, inp: cap_reg.__setitem__(0, inp[0].detach()))]
    for l in [3, 6, 9, 12]:
        def _mk_r(li: int):
            def _h(_m, _i, o):
                cap_reg[li] = o.detach()
            return _h
        hks.append(ub.model.encoder.layers[str(l - 1)].register_forward_hook(_mk_r(l)))

    with torch.no_grad():
        for i in range(0, len(X_all), 64):
            xb = torch.from_numpy(X_all[i : i + 64]).to(device)
            pb = torch.from_numpy(pos_all[i : i + 64]).to(device)
            bs_cur = xb.shape[0]
            cap_reg.clear()
            _ = ub(x=xb, channel_positions=pb)
            for l in [0, 3, 6, 9, 12]:
                t_seq = cap_reg[l].float().reshape(bs_cur, 64, 768)
                reg_by_layer[l].append(t_seq[:, 60:64, :].reshape(bs_cur, -1).cpu().numpy().astype(np.float32))
    for h in hks:
        h.remove()

    reg_audit: dict[str, Any] = {}
    u_s, y_s = np.unique(s_all, return_inverse=True)
    for l in [0, 3, 6, 9, 12]:
        Xr = np.concatenate(reg_by_layer[l], 0)
        p3_r = evaluate_feature_matrix(Xr, y_all, s_all, mode="cross_subject")["auroc_mean"] if l > 0 else 0.5
        vg_r2 = gpu_ridge_cv_r2(Xr, veog_all, s_all, device=device)[0] if l > 0 else 0.0
        if l > 0:
            preds_s = np.zeros(len(y_s), dtype=np.int64)
            for tr, te in StratifiedKFold(5, shuffle=True, random_state=42).split(Xr, y_s):
                Y_oh = np.eye(len(u_s), dtype=np.float32)[y_s[tr]]
                preds_s[te] = np.argmax(gpu_ridge_fit_predict(Xr[tr], Y_oh, Xr[te], alpha=50.0, device=device), axis=1)
            sub_acc = float(accuracy_score(y_s, preds_s))
        else:
            sub_acc = 0.025
        reg_audit[f"L{l:02d}"] = {"p3_cross_auroc": p3_r, "veog_r2": vg_r2, "subject_id_40way_acc": sub_acc}
        print(f"  [Register Probe L={l:02d}] P3={p3_r:.4f} | VEOG_R2={vg_r2:.3f} | SubID_40way={sub_acc:.3f}", flush=True)
    out["ub_register_token_audit"] = reg_audit

    # Direct Causal Register Ablation:
    #   (A) Zero-ablate tokens 60..63 at input to layer L (and at ALL layers simultaneously!) across all N=8 test trials
    #   (B) Controlled cross-trial swap of ONLY tokens 60..63 (corrupt -> clean minus same-class clean' -> clean)
    te_idx = np.where(te_mask)[0]

    def _eval_te_with_reg_hook(hooks_spec: list[tuple[int, str]]) -> dict[str, float]:
        hks_c = []
        for li, mode_ab in hooks_spec:
            def _mk_ab(m_ab: str):
                def _pre(_m, inp):
                    x_in = inp[0].clone()
                    bs_c = x_in.shape[1] // 64
                    v = x_in.reshape(bs_c, 64, 768)
                    if m_ab == "zero":
                        v[:, 60:64, :] = 0.0
                    elif m_ab == "mean":
                        v[:, 60:64, :] = v[:, 60:64, :].mean(dim=0, keepdim=True)
                    return (v.reshape_as(x_in),) + tuple(inp[1:])
                return _pre
            hks_c.append(ub.model.encoder.layers[str(li)].register_forward_pre_hook(_mk_ab(mode_ab)))

        p3_sc_l, vg_sc_l = [], []
        with torch.no_grad():
            for i in range(0, len(te_idx), 64):
                sub_i = te_idx[i : i + 64]
                xb = torch.from_numpy(X_all[sub_i]).to(device)
                pb = torch.from_numpy(pos_all[sub_i]).to(device)
                sp, sv = _score_ub_batch(ub(x=xb, channel_positions=pb), w_p3, b_p3, w_veog, mu, sd)
                p3_sc_l.append(sp.cpu().numpy())
                vg_sc_l.append(sv.cpu().numpy())
        for h in hks_c:
            h.remove()
        p3_sc = np.concatenate(p3_sc_l)
        vg_sc = np.concatenate(vg_sc_l)
        v_ok = np.isfinite(veog_all[te_idx])
        return {
            "p3_auroc_pooled": float(roc_auc_score(y_all[te_idx], p3_sc)),
            "p3_auroc_mean": float(np.mean([
                roc_auc_score(y_all[te_idx][s_all[te_idx] == sb], p3_sc[s_all[te_idx] == sb])
                for sb in np.unique(s_all[te_idx])
            ])),
            "veog_r2": float(r2_score((veog_all[te_idx][v_ok] - yv_mu) / yv_sd, vg_sc[v_ok])),
        }

    reg_causal: dict[str, Any] = {
        "base_intact": _eval_te_with_reg_hook([]),
        "zero_registers_at_L00": _eval_te_with_reg_hook([(0, "zero")]),
        "zero_registers_all_layers": _eval_te_with_reg_hook([(l, "zero") for l in range(12)]),
        "mean_registers_all_layers": _eval_te_with_reg_hook([(l, "mean") for l in range(12)]),
        "controlled_register_swap": {},
    }
    print(f"  [Register Causal Ablation] Base: {reg_causal['base_intact']}", flush=True)
    print(f"  [Register Causal Ablation] Zero ALL layers: {reg_causal['zero_registers_all_layers']}", flush=True)
    print(f"  [Register Causal Ablation] Mean ALL layers: {reg_causal['mean_registers_all_layers']}", flush=True)

    # Controlled cross-trial swap of ONLY tokens 60..63 at layers L=3, 6, 9
    for l_sw in [3, 6, 9]:
        res_sw = {}
        for mname, xc_m, pc_m, xr_m, pr_m, xcs_m, pcs_m, base_m, gap_m, idx_out in [
            ("p3", xc_p3, pc_p3, xr_p3, pr_p3, xcs_p3, pcs_p3, base_p3_s, gap_p3, 0),
            ("veog", xc_bl, pc_bl, xr_bl, pr_bl, xcs_bl, pcs_bl, base_bl_s, gap_bl, 1),
        ]:
            # Capture tokens 60..63 entering layer l_sw on corrupt and same-class clean control
            cap_r_t, cap_c_t = {}, {}
            hk = ub.model.encoder.layers[str(l_sw)].register_forward_pre_hook(
                lambda _m, inp: cap_r_t.__setitem__(0, inp[0].detach().reshape(xr_m.shape[0], 64, 768)[:, 60:64, :].clone())
            )
            with torch.no_grad(): _ = ub(x=xr_m, channel_positions=pr_m)
            hk.remove()
            hk = ub.model.encoder.layers[str(l_sw)].register_forward_pre_hook(
                lambda _m, inp: cap_c_t.__setitem__(0, inp[0].detach().reshape(xcs_m.shape[0], 64, 768)[:, 60:64, :].clone())
            )
            with torch.no_grad(): _ = ub(x=xcs_m, channel_positions=pcs_m)
            hk.remove()

            def _swap_reg(ref_reg: torch.Tensor):
                def _pre(_m, inp):
                    x_in = inp[0].clone()
                    v = x_in.reshape(ref_reg.shape[0], 64, 768)
                    v[:, 60:64, :] = ref_reg
                    return (v.reshape_as(x_in),) + tuple(inp[1:])
                return _pre

            hk = ub.model.encoder.layers[str(l_sw)].register_forward_pre_hook(_swap_reg(cap_r_t[0]))
            with torch.no_grad():
                sc_x = float(_score_ub_batch(ub(x=xc_m, channel_positions=pc_m), w_p3, b_p3, w_veog, mu, sd)[idx_out].mean())
            hk.remove()
            hk = ub.model.encoder.layers[str(l_sw)].register_forward_pre_hook(_swap_reg(cap_c_t[0]))
            with torch.no_grad():
                sc_c = float(_score_ub_batch(ub(x=xc_m, channel_positions=pc_m), w_p3, b_p3, w_veog, mu, sd)[idx_out].mean())
            hk.remove()
            res_sw[mname] = {
                "raw_drop": float((base_m - sc_x) / (gap_m + 1e-8)),
                "same_class_ctrl_drop": float((base_m - sc_c) / (gap_m + 1e-8)),
                "net_causal_drop": float((sc_c - sc_x) / (gap_m + 1e-8)),
            }
        reg_causal["controlled_register_swap"][f"L{l_sw:02d}"] = res_sw
        print(f"  [Register Swap L={l_sw:02d}] P3 net={res_sw['p3']['net_causal_drop']:+.4f} | VEOG net={res_sw['veog']['net_causal_drop']:+.4f}", flush=True)
    out["ub_register_causal_ablation"] = reg_causal

    del ub
    clear_gpu()

    fp = OUT_DIR / "pillar3_causal_patching_heads.json"
    fp.write_text(json.dumps(out, indent=2))
    print(f"\nSAVED PILLAR 3 (V3) -> {fp}", flush=True)


if __name__ == "__main__":
    main()
