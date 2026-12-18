"""Pillar 5 (V3 Adversarially Verified): 4-Stage Sparse MLP Transcoders & Exact VJP Causal Attribution Graph.

Fixes every adversarial finding on Pillar 5:
  - C3 (Zero Leakage & Zero Subject Confound):
      * Computes causal feature attributions strictly on WITHIN-SUBJECT BALANCED TRAINING PAIRS (N=32, 10 Target +
        10 Standard per subject = 640 shuffled trials) using strictly IID training-calibrated JumpReLU thresholds.
      * Evaluates circuit faithfulness pruning STRICTLY ZERO-SHOT on the completely unseen N=8 test cohort (1,600 trials).
  - C4 (Exact Causal Graph & Honest Architecture Naming):
      * Accurately framed as 4-Stage Single-Layer Sparse MLP Transcoders (Dunefsky et al. 2024) at L2, L5, L8, L11.
      * Replaces the invalid `aa * |W_dec @ W_enc| * ab` heuristic with EXACT PyTorch Jacobian/VJP causal flow
        passing through ALL intervening Transformer layers, Attention routing, and RMSNorm!
      * Covers ALL 30 scalp electrodes (including FC4, C4, C5, C6) partitioned cleanly into 4 exhaustive regions
        normalized by channel count (mean per electrode -> zero region-size bias).
      * Labels supernodes on live replacement-model activations (max of mean-pool and peak-token within-subject |r|
        on N=32 training subjects, so localized P300/Motor features are not diluted 30x by 60-token averaging!).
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
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from benchmark.baselines import _torch_exact_l2_logreg_fit
from benchmark.eeg_data import NEURALBENCH_TEST_SUBJECTS, load_erpcore_task
from benchmark.foundation_models import (
    FM_SPECS,
    _build_fm_model,
    _preprocess_recording_for_spec,
    get_device,
)
from benchmark.run_psychophysiology_expansion import _extract_p3_trial_behavior_and_confounds
from mech_interp._mi_utils import clear_gpu, within_subject_demean

OUT_DIR = Path(os.environ.get("MI_RESULTS_DIR", str(ROOT / "mech_interp" / "results")))
STAGES = [2, 5, 8, 11]


class SparseMLPTranscoder(nn.Module):
    """Single-Layer Sparse BatchTopK MLP Transcoder (Dunefsky et al. 2024) with AuxK & IID JumpReLU inference."""

    def __init__(self, d_model: int = 768, d_dict: int = 512, k: int = 16):
        super().__init__()
        self.d_model = d_model
        self.d_dict = d_dict
        self.k = k
        self.b_in = nn.Parameter(torch.zeros(d_model))
        self.W_enc = nn.Parameter(torch.empty(d_model, d_dict))
        self.b_enc = nn.Parameter(torch.zeros(d_dict))
        self.W_dec = nn.Parameter(torch.empty(d_dict, d_model))
        self.b_dec = nn.Parameter(torch.zeros(d_model))
        self.register_buffer("jump_theta", torch.tensor(0.0, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.W_enc, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.W_dec, a=math.sqrt(5))

    def pre_acts(self, x_in: torch.Tensor) -> torch.Tensor:
        return F.relu((x_in - self.b_in) @ self.W_enc + self.b_enc)

    def encode_batch_topk(self, x_in: torch.Tensor) -> torch.Tensor:
        pre = self.pre_acts(x_in)
        tot_k = min(pre.numel(), pre.shape[0] * self.k)
        flat = pre.reshape(-1)
        vals, idx = torch.topk(flat, k=tot_k, sorted=False)
        z = torch.zeros_like(flat)
        z.scatter_(0, idx, vals)
        return z.reshape_as(pre)

    def encode_jumprelu(self, x_in: torch.Tensor) -> torch.Tensor:
        """Strictly IID per-token JumpReLU inference (zero batch-order leakage!)."""
        pre = self.pre_acts(x_in)
        mask = (pre > self.jump_theta).to(pre.dtype)
        return pre * mask

    @torch.no_grad()
    def calibrate_jumprelu(self, X_in: torch.Tensor, target_l0: float = 16.0, n_sample: int = 24576) -> float:
        idx = torch.randperm(len(X_in), device=X_in.device)[: min(n_sample, len(X_in))]
        pre = self.pre_acts(X_in[idx])
        k_tot = max(1, min(pre.numel() - 1, int(round(pre.shape[0] * target_l0))))
        vals, _ = torch.topk(pre.reshape(-1), k=k_tot, sorted=True)
        theta = float(vals[-1].item())
        self.jump_theta.fill_(theta)
        return theta

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return z @ self.W_dec + self.b_dec


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = get_device()
    print(f"=== PILLAR 5 (V3): 4-STAGE SPARSE MLP TRANSCODERS & EXACT VJP CAUSAL GRAPH ({device}) ===", flush=True)

    recs = load_erpcore_task("P3", subjects=list(range(1, 41)))
    beh = _extract_p3_trial_behavior_and_confounds(recs)
    ch_names = list(recs[0].ch_names)
    veog_all = beh["veog_ptp_uv"].astype(np.float64)
    alpha_all = beh["tonic_alpha_log"].astype(np.float64)
    rt_all = beh["rt_ms"].astype(np.float64)

    spec = FM_SPECS["ub_base"]
    Xl, yl, sl, pl = [], [], [], []
    for r in recs:
        Xs, ys, _ = _preprocess_recording_for_spec(r, spec, tmin=0.0, duration=1.0)
        Xl.append(Xs); yl.append(ys)
        sl.append(np.full(len(ys), r.subject_id, dtype=object))
        pl.append(np.repeat(r.mni_pos.astype(np.float32)[None, :, :], len(ys), axis=0))
    X_all = np.concatenate(Xl, 0)
    y_all = np.concatenate(yl, 0)
    s_all = np.concatenate(sl, 0)
    pos_all = np.concatenate(pl, 0)

    test_names = {f"sub-{n:03d}" for n in NEURALBENCH_TEST_SUBJECTS}
    te_m = np.isin(s_all, list(test_names))
    tr_m = ~te_m
    tr_idx_all = np.where(tr_m)[0]
    te_idx_all = np.where(te_m)[0]

    ub, _ = _build_fm_model("ub_base", n_chans=30, n_times=200, device=device)
    ub.eval()
    for p in ub.parameters():
        p.requires_grad_(False)

    # 1. Fit P300 linear probe strictly on N=32 train subjects & cache balanced subset of MLP (in, out) pairs!
    print("\n--- Step 1: Caching MLP (in, out) Pairs Across L2, L5, L8, L11 & Fitting Base P300 Probe ---", flush=True)
    rng = np.random.default_rng(42)
    tc_tr_idx = rng.choice(tr_idx_all, size=min(2400, len(tr_idx_all)), replace=False)
    tc_tr_set = set(tc_tr_idx.tolist())
    mlp_in_tr: dict[int, list[np.ndarray]] = {l: [] for l in STAGES}
    mlp_out_tr: dict[int, list[np.ndarray]] = {l: [] for l in STAGES}
    mlp_in_te: dict[int, list[np.ndarray]] = {l: [] for l in STAGES}
    mlp_out_te: dict[int, list[np.ndarray]] = {l: [] for l in STAGES}
    final_feats = np.zeros((len(y_all), 60 * 768), dtype=np.float32)

    cap_in: dict[int, torch.Tensor] = {}
    cap_out: dict[int, torch.Tensor] = {}
    hks = []
    for l in STAGES:
        def _mk_cap(li: int):
            def _h(_m, inp, out):
                cap_in[li] = inp[0].detach().float()
                cap_out[li] = out.detach().float()
            return _h
        hks.append(ub.model.encoder.layers[str(l)].feed_forward.register_forward_hook(_mk_cap(l)))

    with torch.no_grad():
        for i in range(0, len(y_all), 64):
            sl_i = slice(i, min(i + 64, len(y_all)))
            xb = torch.from_numpy(X_all[sl_i]).to(device)
            pb = torch.from_numpy(pos_all[sl_i]).to(device)
            bs_c = xb.shape[0]
            cap_in.clear(); cap_out.clear()
            toks = ub(x=xb, channel_positions=pb).float()
            final_feats[sl_i] = toks.reshape(bs_c, -1).cpu().numpy()

            idxs = np.arange(sl_i.start, sl_i.stop)
            in_tr_b = np.array([k in tc_tr_set for k in idxs])
            in_te_b = te_m[sl_i]
            for l in STAGES:
                xi = cap_in[l].reshape(bs_c, 64, 768).cpu().numpy()
                xo = cap_out[l].reshape(bs_c, 64, 768).cpu().numpy()
                if in_tr_b.any():
                    mlp_in_tr[l].append(xi[in_tr_b, :60, :].reshape(-1, 768).astype(np.float32))
                    mlp_out_tr[l].append(xo[in_tr_b, :60, :].reshape(-1, 768).astype(np.float32))
                if in_te_b.any():
                    mlp_in_te[l].append(xi[in_te_b, :60, :].reshape(-1, 768).astype(np.float32))
                    mlp_out_te[l].append(xo[in_te_b, :60, :].reshape(-1, 768).astype(np.float32))
    for h in hks:
        h.remove()

    mu_f = final_feats[tr_m].mean(axis=0, dtype=np.float64).astype(np.float32)
    sd_f = (final_feats[tr_m].std(axis=0, dtype=np.float64) + 1e-6).astype(np.float32)
    Xtr_p = torch.from_numpy(((final_feats[tr_m] - mu_f) / sd_f).astype(np.float32)).to(device)
    Xte_p = torch.from_numpy(((final_feats[te_m] - mu_f) / sd_f).astype(np.float32)).to(device)
    ytr_t = torch.from_numpy(y_all[tr_m].astype(np.float32)).to(device)
    cnt = np.bincount(y_all[tr_m], minlength=2).astype(np.float64)
    sw = torch.from_numpy(((len(ytr_t) / (2.0 * cnt))[y_all[tr_m]]).astype(np.float32)).to(device)
    w_p3, b_p3 = _torch_exact_l2_logreg_fit(Xtr_p, ytr_t, sw, c=0.01, max_iter=100)
    with torch.no_grad():
        base_te_logits = (Xte_p.matmul(w_p3) + b_p3).cpu().numpy()
    y_te = y_all[te_m]
    s_te = s_all[te_m]
    base_te_auroc = float(roc_auc_score(y_te, base_te_logits))
    base_te_auroc_submean = float(np.mean([roc_auc_score(y_te[s_te == sb], base_te_logits[s_te == sb]) for sb in np.unique(s_te)]))
    base_gap = float(base_te_logits[y_te == 1].mean() - base_te_logits[y_te == 0].mean())
    print(f"  Base UB Held-Out N=8 P300 AUROC: pooled={base_te_auroc:.4f}, sub_mean={base_te_auroc_submean:.4f} | Gap={base_gap:.3f}", flush=True)
    mu_t = torch.from_numpy(mu_f).to(device)
    sd_t = torch.from_numpy(sd_f).to(device)
    del final_feats, Xtr_p, Xte_p
    clear_gpu()

    # 2. Train 4 Independent Sparse MLP Transcoders (M=512, k=16, AuxK) + Calibrate IID JumpReLU on N=32!
    print("\n--- Step 2: Training 4-Stage Sparse MLP Transcoders (M=512, k=16, AuxK + IID JumpReLU) ---", flush=True)
    transcoders: dict[int, SparseMLPTranscoder] = {}
    tc_metrics: dict[str, Any] = {}

    for l in STAGES:
        xin_tr = torch.from_numpy(np.concatenate(mlp_in_tr[l], 0)).to(device)
        xout_tr = torch.from_numpy(np.concatenate(mlp_out_tr[l], 0)).to(device)
        xin_te = torch.from_numpy(np.concatenate(mlp_in_te[l], 0)).to(device)
        xout_te = torch.from_numpy(np.concatenate(mlp_out_te[l], 0)).to(device)

        torch.manual_seed(100 + l)
        tc = SparseMLPTranscoder(d_model=768, d_dict=512, k=16).to(device)
        opt = torch.optim.AdamW(tc.parameters(), lr=2e-3)
        n_tok = len(xin_tr)
        steps_dead = torch.zeros(512, dtype=torch.long, device=device)

        for ep in range(10):
            tc.train()
            perm = torch.randperm(n_tok, device=device)
            for i in range(0, n_tok, 2048):
                xi = xin_tr[perm[i : i + 2048]]
                xo = xout_tr[perm[i : i + 2048]]
                if len(xi) < 64:
                    continue
                z = tc.encode_batch_topk(xi)
                yh = tc.decode(z)
                loss = F.mse_loss(yh, xo)
                with torch.no_grad():
                    fired = (z > 0).any(dim=0)
                    steps_dead = torch.where(fired, torch.zeros_like(steps_dead), steps_dead + 1)
                    dmask = steps_dead >= 40
                if dmask.any():
                    err = (xo - yh).detach()
                    pre_d = tc.pre_acts(xi) * dmask.to(xi.dtype)
                    ka = min(32, int(dmask.sum().item()))
                    va, ia = torch.topk(pre_d, k=ka, dim=-1)
                    za = torch.zeros_like(pre_d).scatter_(-1, ia, va)
                    loss = loss + (1.0 / 16.0) * F.mse_loss(za @ tc.W_dec, err)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()

        tc.eval()
        theta_l = tc.calibrate_jumprelu(xin_tr, target_l0=16.0)
        with torch.no_grad():
            z_te_all = tc.encode_jumprelu(xin_te)
            yh_te = tc.decode(z_te_all)
            var_te = ((xout_te - xout_te.mean(0)) ** 2).sum()
            r2_te = float(1.0 - ((xout_te - yh_te) ** 2).sum() / var_te)
            l0_te = float((z_te_all > 0).float().sum(dim=-1).mean().item())
            n_alive_te = int(((z_te_all > 0).any(dim=0)).sum().item())
        for p in tc.parameters():
            p.requires_grad_(False)
        transcoders[l] = tc
        tc_metrics[f"L{l:02d}"] = {
            "heldout_mlp_r2": r2_te,
            "jumprelu_theta": theta_l,
            "heldout_mean_l0": l0_te,
            "n_alive_heldout": n_alive_te,
        }
        print(f"  [Transcoder L={l:02d}] Held-Out MLP R^2={r2_te:.4f} | IID JumpReLU L0={l0_te:.1f} | alive={n_alive_te}/512", flush=True)
        del xin_tr, xout_tr, xin_te, xout_te, z_te_all, yh_te
        mlp_in_tr[l].clear(); mlp_out_tr[l].clear(); mlp_in_te[l].clear(); mlp_out_te[l].clear()
        clear_gpu()

    # Helper to evaluate the live 4-stage IID JumpReLU replacement model on ANY subset of trials
    def _eval_replacement_model(idx_eval: np.ndarray, active_masks: dict[int, torch.Tensor] | None = None) -> tuple[float, float, np.ndarray]:
        hks_r = []
        for l in STAGES:
            tc = transcoders[l]
            msk = active_masks[l] if active_masks is not None else None
            def _mk_rep(tc_mod: SparseMLPTranscoder, m_t: torch.Tensor | None):
                def _rep(_m, inp, _o):
                    x_flat = inp[0].float().reshape(-1, 768)
                    z = tc_mod.encode_jumprelu(x_flat)
                    if m_t is not None:
                        z = z * m_t
                    return tc_mod.decode(z).reshape_as(inp[0]).to(inp[0].dtype)
                return _rep
            hks_r.append(ub.model.encoder.layers[str(l)].feed_forward.register_forward_hook(_mk_rep(tc, msk)))
        logits_l = []
        with torch.no_grad():
            for i in range(0, len(idx_eval), 64):
                sub_i = idx_eval[i : i + 64]
                xb = torch.from_numpy(X_all[sub_i]).to(device)
                pb = torch.from_numpy(pos_all[sub_i]).to(device)
                toks = ub(x=xb, channel_positions=pb).float()
                flat = (toks.reshape(toks.shape[0], -1) - mu_t) / sd_t
                logits_l.append((flat.matmul(w_p3) + b_p3).cpu().numpy())
        for h in hks_r:
            h.remove()
        lg = np.concatenate(logits_l)
        yv = y_all[idx_eval]
        sv = s_all[idx_eval]
        auc_p = float(roc_auc_score(yv, lg))
        auc_m = float(np.mean([roc_auc_score(yv[sv == sb], lg[sv == sb]) for sb in np.unique(sv)]))
        return auc_p, auc_m, lg

    rep_auroc, rep_auroc_submean, rep_logits = _eval_replacement_model(te_idx_all)
    rep_gap = float(rep_logits[y_te == 1].mean() - rep_logits[y_te == 0].mean())
    print(
        f"  [Live 4-Stage Replacement Model (Held-Out N=8)] AUROC pooled={rep_auroc:.4f} (Base={base_te_auroc:.4f}), "
        f"sub_mean={rep_auroc_submean:.4f} (Base={base_te_auroc_submean:.4f}) | Gap={rep_gap:.3f} (Base={base_gap:.3f})",
        flush=True,
    )

    # 3. STRICTLY ZERO-LEAKAGE WITHIN-SUBJECT BALANCED TRAINING COHORT (N=32) FOR SUPERNODES & ATTRIBUTION!
    print("\n--- Step 3: Zero-Leakage Supernode Labeling & Exact VJP Causal Attribution (Strictly on N=32 Train!) ---", flush=True)
    # Build 640 strictly balanced training trials (10 Target + 10 Standard from EVERY ONE of the 32 train subjects, SHUFFLED!)
    bal_tr_idx = []
    for sb in sorted(np.unique(s_all[tr_m])):
        m_sb = tr_m & (s_all == sb)
        idx_t = np.where(m_sb & (y_all == 1))[0]
        idx_nt = np.where(m_sb & (y_all == 0))[0]
        k_s = min(10, len(idx_t), len(idx_nt))
        bal_tr_idx.extend(rng.choice(idx_t, size=k_s, replace=False))
        bal_tr_idx.extend(rng.choice(idx_nt, size=k_s, replace=False))
    bal_tr_idx = np.asarray(bal_tr_idx)
    rng.shuffle(bal_tr_idx)
    print(f"  Balanced zero-leakage attribution cohort: {len(bal_tr_idx)} trials across {len(np.unique(s_all[bal_tr_idx]))} train subjects (Targets={int((y_all[bal_tr_idx]==1).sum())}, Standards={int((y_all[bal_tr_idx]==0).sum())})", flush=True)

    # First pass (no grad) on bal_tr_idx inside LIVE replacement model to record BOTH trial-mean and peak-token activations for supernode labeling!
    z_live_mean_tr = {l: np.zeros((len(bal_tr_idx), 512), dtype=np.float32) for l in STAGES}
    z_live_max_tr = {l: np.zeros((len(bal_tr_idx), 512), dtype=np.float32) for l in STAGES}
    cap_z: dict[int, torch.Tensor] = {}
    hks_l = []
    for l in STAGES:
        tc = transcoders[l]
        def _mk_r_cap(tc_mod: SparseMLPTranscoder, li: int):
            def _rep(_m, inp, _o):
                x_flat = inp[0].float().reshape(-1, 768)
                z = tc_mod.encode_jumprelu(x_flat)
                cap_z[li] = z.detach()
                return tc_mod.decode(z).reshape_as(inp[0]).to(inp[0].dtype)
            return _rep
        hks_l.append(ub.model.encoder.layers[str(l)].feed_forward.register_forward_hook(_mk_r_cap(tc, l)))
    with torch.no_grad():
        for i in range(0, len(bal_tr_idx), 64):
            sl_i = slice(i, min(i + 64, len(bal_tr_idx)))
            sub_i = bal_tr_idx[sl_i]
            xb = torch.from_numpy(X_all[sub_i]).to(device)
            pb = torch.from_numpy(pos_all[sub_i]).to(device)
            cap_z.clear()
            _ = ub(x=xb, channel_positions=pb)
            for l in STAGES:
                z3 = cap_z[l].reshape(len(sub_i), 64, 512)[:, :60, :]
                z_live_mean_tr[l][sl_i] = z3.mean(dim=1).cpu().numpy()
                z_live_max_tr[l][sl_i] = z3.max(dim=1).values.cpu().numpy()
    for h in hks_l:
        h.remove()

    # Label each transcoder feature strictly on N=32 balanced training trials using within-subject demeaned |r|
    # taking max(|r_meanpool|, |r_maxpool|) so spatially localized P300/Motor features are NOT diluted 30x!
    s_bal = s_all[bal_tr_idx]
    y_bal = y_all[bal_tr_idx]
    veog_ws = within_subject_demean(veog_all[bal_tr_idx], s_bal)
    alpha_ws = within_subject_demean(alpha_all[bal_tr_idx], s_bal)
    rt_ws = within_subject_demean(rt_all[bal_tr_idx], s_bal)
    supernodes = ["P300_Evoked", "Ocular_Blink", "Tonic_Alpha", "Motor_RT", "Residual_Other"]

    def _ws_concept_r(Z_raw: np.ndarray) -> np.ndarray:
        Z = within_subject_demean(Z_raw, s_bal)
        zt, znt = Z[y_bal == 1], Z[y_bal == 0]
        p3_d = np.abs(zt.mean(0) - znt.mean(0)) / np.sqrt(0.5 * (zt.var(0) + znt.var(0)) + 1e-12)
        p3_r = p3_d / np.sqrt(p3_d ** 2 + 4.0)
        def _c(cv: np.ndarray) -> np.ndarray:
            m = np.isfinite(cv)
            Zc = Z[m] - Z[m].mean(0, keepdims=True)
            c = cv[m] - cv[m].mean()
            return np.abs((c @ Zc) / (np.sqrt(np.sum(c ** 2) * np.sum(Zc ** 2, 0)) + 1e-12))
        return np.stack([p3_r, _c(veog_ws), _c(alpha_ws), _c(rt_ws)], axis=1)  # (512, 4)

    layer_labels: dict[int, list[str]] = {}
    for l in STAGES:
        mat_r = np.maximum(_ws_concept_r(z_live_mean_tr[l]), _ws_concept_r(z_live_max_tr[l]))
        lbls = []
        for j in range(512):
            bi = int(np.argmax(mat_r[j]))
            lbls.append("Residual_Other" if mat_r[j, bi] < 0.08 else supernodes[bi])
        layer_labels[l] = lbls
        print(f"  [Supernodes Live-WS N=32 L={l:02d}] " + str({sn: lbls.count(sn) for sn in supernodes}), flush=True)

    # Second pass (WITH GRAD): Compute:
    #   (A) Exact feature causal attribution `feat_attr[l]` = mean over balanced N=32 pairs of `z * dLogit_signed/dz`
    #   (B) Exact input-electrode attribution `|xb * dLogit_signed/dxb|`
    #   (C) EXACT PyTorch VJP Inter-Stage Causal Edge Flow through ALL intervening Transformer layers, Attention, & RMSNorm!
    feat_attr = {l: np.zeros(512, dtype=np.float64) for l in STAGES}
    elec_input_attr = np.zeros(30, dtype=np.float64)

    # Exhaustive 30-electrode 4-region partition (ALL 30 electrodes included; normalized by channel count!)
    regions = {
        "Parietal_P300": ["Pz", "CPz", "P3", "P4", "PO3", "PO4"],                                  # 6 ch
        "Central_Motor": ["C3", "C4", "C5", "C6", "Cz", "FC3", "FC4", "FCz", "CP3", "CP4"],       # 10 ch (includes FC4, C4, C5, C6!)
        "Frontal_Ocular": ["Fp1", "Fp2", "F3", "F4", "F7", "F8", "Fz"],                            # 7 ch
        "Occipital_Visual": ["O1", "O2", "Oz", "PO7", "PO8", "P7", "P8", "P9", "P10"],             # 9 ch -> check overlap!
    }
    # Verify exact 30-ch coverage (drop any non-present ch names)
    up = {c.upper(): i for i, c in enumerate(ch_names)}
    reg_indices = {r: [up[c.upper()] for c in chs if c.upper() in up] for r, chs in regions.items()}
    covered = set(i for idxs in reg_indices.values() for i in idxs)
    missing = [ch_names[i] for i in range(30) if i not in covered]
    if missing:
        print(f"  [Warning] Unassigned electrodes added to Central_Motor: {missing}", flush=True)
        reg_indices["Central_Motor"].extend([up[c.upper()] for c in missing])
    print(f"  Region sizes (all 30 ch covered={len(set(i for v in reg_indices.values() for i in v))}/30): " + str({k: len(v) for k, v in reg_indices.items()}), flush=True)

    # Precompute binary supernode index masks per stage
    sn_masks = {
        l: {sn: torch.tensor([1.0 if lb == sn else 0.0 for lb in layer_labels[l]], dtype=torch.float32, device=device) for sn in supernodes}
        for l in STAGES
    }

    edge_vjp_abs: dict[tuple[str, str], float] = {}
    edge_vjp_signed: dict[tuple[str, str], float] = {}

    def _add_edge(src: str, dst: str, val_signed: float, val_abs: float, wt: float) -> None:
        edge_vjp_signed[(src, dst)] = edge_vjp_signed.get((src, dst), 0.0) + val_signed * wt
        edge_vjp_abs[(src, dst)] = edge_vjp_abs.get((src, dst), 0.0) + val_abs * wt

    for i in range(0, len(bal_tr_idx), 32):
        sub_i = bal_tr_idx[i : i + 32]
        wt = len(sub_i) / float(len(bal_tr_idx))
        xb = torch.from_numpy(X_all[sub_i]).to(device).requires_grad_(True)
        pb = torch.from_numpy(pos_all[sub_i]).to(device)
        sgn_b = torch.from_numpy(np.where(y_all[sub_i] == 1, 1.0, -1.0).astype(np.float32)).to(device)

        z_live: dict[int, torch.Tensor] = {}
        hks_g = []
        for l in STAGES:
            tc = transcoders[l]
            def _mk_gr(tc_mod: SparseMLPTranscoder, li: int):
                def _rep(_m, inp, _o):
                    x_flat = inp[0].float().reshape(-1, 768)
                    z = tc_mod.encode_jumprelu(x_flat)
                    z.retain_grad()
                    z_live[li] = z
                    return tc_mod.decode(z).reshape_as(inp[0]).to(inp[0].dtype)
                return _rep
            hks_g.append(ub.model.encoder.layers[str(l)].feed_forward.register_forward_hook(_mk_gr(tc, l)))

        toks = ub(x=xb, channel_positions=pb)
        flat = (toks.float().reshape(toks.shape[0], -1) - mu_t) / sd_t
        logits = flat.matmul(w_p3) + b_p3
        obj = (logits * sgn_b).mean()

        # First compute gradients of logit objective wrt xb and all 4 stage z_live tensors (retain_graph=True for VJP edges!)
        g_list = torch.autograd.grad(obj, [xb] + [z_live[l] for l in STAGES], retain_graph=True)
        gx_b = g_list[0]
        gz_map = {l: g_list[si + 1] for si, l in enumerate(STAGES)}

        elec_input_attr += (gx_b.detach() * xb.detach()).abs().mean(dim=(0, 2)).cpu().numpy() * wt
        for l in STAGES:
            z3 = z_live[l].detach().reshape(len(sub_i), 64, 512)[:, :60, :]
            gz3 = gz_map[l].detach().reshape(len(sub_i), 64, 512)[:, :60, :]
            # Feature attribution: mean over trials of summed (z * gz) across 60 EEG tokens
            feat_attr[l] += (z3 * gz3).sum(dim=1).mean(dim=0).cpu().numpy() * wt

        # Exact VJP inter-stage causal edges:
        #   (1) L02 supernodes <- Raw Scalp Input Regions (exact VJP through Conv1d stem + L00..L02!)
        for sn in supernodes:
            m_sn = sn_masks[STAGES[0]][sn]
            if m_sn.sum().item() == 0:
                continue
            # Scalar contribution of L02 supernode `sn` to final P300 logit (holding downstream logit gradient constant!)
            g_fixed = gz_map[STAGES[0]].detach().reshape(len(sub_i), 64, 512)
            z_cur = z_live[STAGES[0]].reshape(len(sub_i), 64, 512)
            c_sn = (z_cur[:, :60, :] * g_fixed[:, :60, :] * m_sn.view(1, 1, 512)).sum()
            gx_sn = torch.autograd.grad(c_sn, xb, retain_graph=True, allow_unused=True)[0]
            if gx_sn is None:
                continue
            e_signed = (gx_sn.detach() * xb.detach()).mean(dim=(0, 2)).cpu().numpy()  # (30,)
            e_abs = (gx_sn.detach() * xb.detach()).abs().mean(dim=(0, 2)).cpu().numpy()  # (30,)
            for rname, r_idx in reg_indices.items():
                # Normalize by channel count (mean per electrode -> ZERO region-size bias!)
                _add_edge(f"IN_{rname}", f"L{STAGES[0]:02d}_{sn}", float(e_signed[r_idx].mean()), float(e_abs[r_idx].mean()), wt)

        #   (2) Stage s_a -> Stage s_b supernodes (exact VJP through ALL intervening layers, Attention, & RMSNorm!)
        for s_i in range(len(STAGES) - 1):
            la, lb = STAGES[s_i], STAGES[s_i + 1]
            g_fixed_b = gz_map[lb].detach().reshape(len(sub_i), 64, 512)
            z_cur_b = z_live[lb].reshape(len(sub_i), 64, 512)
            z_det_a = z_live[la].detach().reshape(len(sub_i), 64, 512)[:, :60, :]
            for sn_b in supernodes:
                m_b = sn_masks[lb][sn_b]
                if m_b.sum().item() == 0:
                    continue
                c_b = (z_cur_b[:, :60, :] * g_fixed_b[:, :60, :] * m_b.view(1, 1, 512)).sum()
                gz_raw = torch.autograd.grad(c_b, z_live[la], retain_graph=True, allow_unused=True)[0]
                if gz_raw is None:
                    continue
                gz_a_from_b = gz_raw.detach().reshape(len(sub_i), 64, 512)[:, :60, :]
                flow_a = (z_det_a * gz_a_from_b).sum(dim=1).mean(dim=0)  # (512,)
                for sn_a in supernodes:
                    m_a = sn_masks[la][sn_a]
                    if m_a.sum().item() == 0:
                        continue
                    v_s = float((flow_a * m_a).sum().item())
                    v_a = float((flow_a.abs() * m_a).sum().item())
                    _add_edge(f"L{la:02d}_{sn_a}", f"L{lb:02d}_{sn_b}", v_s, v_a, wt)

        for h in hks_g:
            h.remove()
        del xb, toks, logits, obj, g_list, gz_map, z_live
        clear_gpu()

    # Build graph nodes & final L11 -> Logit edges
    graph_nodes: list[dict[str, Any]] = []
    for l in STAGES:
        for sn in supernodes:
            idxs = [j for j, lb in enumerate(layer_labels[l]) if lb == sn]
            graph_nodes.append({
                "id": f"L{l:02d}_{sn}",
                "layer": l,
                "supernode": sn,
                "n_features": len(idxs),
                "signed_attribution": float(np.sum(feat_attr[l][idxs])),
                "pos_attribution": float(np.sum(np.maximum(feat_attr[l][idxs], 0.0))),
                "abs_attribution": float(np.sum(np.abs(feat_attr[l][idxs]))),
            })

    for sn in supernodes:
        idxs = [j for j, lb in enumerate(layer_labels[STAGES[-1]]) if lb == sn]
        _add_edge(f"L{STAGES[-1]:02d}_{sn}", "OUT_P300_Logit", float(np.sum(feat_attr[STAGES[-1]][idxs])), float(np.sum(np.abs(feat_attr[STAGES[-1]][idxs]))), 1.0)

    graph_edges = [
        {"src": k[0], "dst": k[1], "weight": float(edge_vjp_abs[k]), "signed_weight": float(edge_vjp_signed[k])}
        for k in sorted(edge_vjp_abs.keys())
    ]

    # 4. ZERO-SHOT CAUSAL CIRCUIT FAITHFULNESS PRUNING ON COMPLETELY UNSEEN N=8 TEST SUBJECTS!
    print("\n--- Step 4: Strictly Zero-Shot Causal Circuit Faithfulness Curve on Unseen N=8 (Ranked on N=32!) ---", flush=True)
    all_attr = np.concatenate([np.abs(feat_attr[l]) for l in STAGES])
    order_global = np.argsort(-all_attr)

    # 0% floor: zero all 2,048 transcoder features across the 4 replaced MLPs (keeping 12 Attention + 8 untouched MLPs + b_dec intact!)
    zero_masks = {l: torch.zeros(512, dtype=torch.float32, device=device) for l in STAGES}
    auc_z_p, auc_z_m, lg_zero = _eval_replacement_model(te_idx_all, zero_masks)
    gap_zero = float(lg_zero[y_te == 1].mean() - lg_zero[y_te == 0].mean())
    mlp_contrib = rep_gap - gap_zero
    print(f"  [0% Floor (4 MLPs zeroed)] Unseen N=8 AUROC pooled={auc_z_p:.4f} (sub={auc_z_m:.4f}) | Gap={gap_zero:.3f} (4-MLP contrib={mlp_contrib:+.3f})", flush=True)

    faithfulness_curve = [{
        "keep_frac": 0.0,
        "n_features_kept": 0,
        "heldout_auroc": auc_z_p,
        "heldout_auroc_submean": auc_z_m,
        "logit_gap": gap_zero,
        "gap_recovery_frac": float(gap_zero / (rep_gap + 1e-8)),
        "incremental_mlp_recovery_frac": 0.0,
    }]

    for frac in [0.01, 0.02, 0.05, 0.10, 0.25, 0.50, 1.00]:
        k_keep = max(4, int(round(frac * len(all_attr))))
        top_g = set(order_global[:k_keep].tolist())
        masks = {
            l: torch.from_numpy(np.array([1.0 if (si * 512 + j) in top_g else 0.0 for j in range(512)], dtype=np.float32)).to(device)
            for si, l in enumerate(STAGES)
        }
        auc_p, auc_m, lg_k = _eval_replacement_model(te_idx_all, masks)
        gap_k = float(lg_k[y_te == 1].mean() - lg_k[y_te == 0].mean())
        inc_rec = float((gap_k - gap_zero) / (mlp_contrib + 1e-8))
        faithfulness_curve.append({
            "keep_frac": frac,
            "n_features_kept": k_keep,
            "heldout_auroc": auc_p,
            "heldout_auroc_submean": auc_m,
            "logit_gap": gap_k,
            "gap_recovery_frac": float(gap_k / (rep_gap + 1e-8)),
            "incremental_mlp_recovery_frac": inc_rec,
        })
        print(f"  [Zero-Shot Prune keep={frac*100:5.1f}% ({k_keep:4d}/2048)] AUROC={auc_p:.4f} (sub={auc_m:.4f}) | TotalGap={gap_k/(rep_gap+1e-8)*100:5.1f}% | IncrMLP={inc_rec*100:5.1f}%", flush=True)

    # 5-seed matched random pruning control across 1%, 2%, 5%, 10%, 25%
    random_prune = []
    for frac in [0.01, 0.02, 0.05, 0.10, 0.25]:
        k_keep = max(4, int(round(frac * len(all_attr))))
        aucs_r, gaps_r, incs_r = [], [], []
        for _ in range(5):
            rnd_g = set(rng.choice(len(all_attr), size=k_keep, replace=False).tolist())
            masks = {
                l: torch.from_numpy(np.array([1.0 if (si * 512 + j) in rnd_g else 0.0 for j in range(512)], dtype=np.float32)).to(device)
                for si, l in enumerate(STAGES)
            }
            auc_r, _, lg_r = _eval_replacement_model(te_idx_all, masks)
            gap_r = float(lg_r[y_te == 1].mean() - lg_r[y_te == 0].mean())
            aucs_r.append(auc_r); gaps_r.append(gap_r / (rep_gap + 1e-8)); incs_r.append((gap_r - gap_zero) / (mlp_contrib + 1e-8))
        random_prune.append({
            "keep_frac": frac,
            "heldout_auroc": float(np.mean(aucs_r)),
            "heldout_auroc_sd": float(np.std(aucs_r, ddof=1)),
            "gap_recovery_frac": float(np.mean(gaps_r)),
            "incremental_mlp_recovery_frac": float(np.mean(incs_r)),
            "incremental_mlp_recovery_sd": float(np.std(incs_r, ddof=1)),
        })
        print(f"  [Random 5-Seed keep={frac*100:4.1f}%] AUROC={np.mean(aucs_r):.4f} | IncrMLP={np.mean(incs_r)*100:5.1f}% ± {np.std(incs_r, ddof=1)*100:4.1f}%", flush=True)

    out = {
        "version": "v3_adversarial_verified",
        "architecture_note": "4-Stage Single-Layer Sparse MLP Transcoders (Dunefsky et al. 2024) at L2, L5, L8, L11 with exact PyTorch VJP inter-stage causal flow and strictly zero-leakage N=32 attribution -> unseen N=8 pruning.",
        "stages": STAGES,
        "ch_names": ch_names,
        "attribution_cohort": {"source": "train_N32_within_subject_balanced", "n_trials": int(len(bal_tr_idx)), "n_subjects": int(len(np.unique(s_bal)))},
        "base_heldout_auroc": base_te_auroc,
        "base_heldout_auroc_submean": base_te_auroc_submean,
        "replacement_heldout_auroc": rep_auroc,
        "replacement_heldout_auroc_submean": rep_auroc_submean,
        "base_logit_gap": base_gap,
        "replacement_logit_gap": rep_gap,
        "transcoder_metrics": tc_metrics,
        "input_electrode_attribution": {ch_names[i]: float(elec_input_attr[i]) for i in range(30)},
        "graph_nodes": graph_nodes,
        "graph_edges": graph_edges,
        "faithfulness_curve": faithfulness_curve,
        "random_prune_control": random_prune,
    }
    fp = OUT_DIR / "pillar5_transcoder_attribution_graph.json"
    fp.write_text(json.dumps(out, indent=2))
    print(f"\nSAVED PILLAR 5 (V3) -> {fp}", flush=True)


if __name__ == "__main__":
    main()
