"""Pillar 7: Inter-Modal Mechanistic Anatomy of Meta's Universal-Brain (EEG, MEG, iEEG, fMRI, fNIRS).

Dissects how Meta's 5-modality Universal-Brain (`facebook/universal-brain-base`, 85.4M) organizes
cross-modal representations across weights, attention heads, register tokens, and live activations:
  1. 5-Modality Weight & Subspace Geometry (straight from official `model.safetensors`):
     - Exact 5x5 cosine similarity matrix of `encoder_modality_embed (768,)` & alignment with the 4 shared `register_tokens`.
     - Grassmannian principal subspace overlap & principal angles between learned input projection matrices
       (`EEG 768x256`, `MEG 768x256`, `iEEG 768x512`, `fMRI 768x64`, `fNIRS 768x20`) vs. exact random-subspace baseline.
     - 3-Modality Electrophysiology front-end `conv0` Parseval FFT spectroscopy (`EEG` vs `MEG` vs `iEEG`, 128x9 @ 200 Hz).
  2. Weight-Space Modality Selectivity Across ALL 144 Attention Heads & 12 MLPs:
     - Projects all 5 modality embeddings AND top-r modality subspaces through every head's (W_Q, W_K, W_V) and every MLP's (w1, w3),
       identifying "Universal" shared heads vs. Electrophysiology-dedicated vs. Hemodynamic-dedicated heads, and correlates
       against Pillar 3 empirical EEG head roles (`register_sink_mass`, `cross_patch_routing`, `p3_drop_net`, `veog_drop_net`).
  3. Live Causal "Modality-Swap" & Cross-Modal "MEG-Stem" Interventions on Real ERP CORE P3 Scalp EEG (N=40 / Held-Out N=8):
     - Intervention A (Modality-Embedding Swap: e_eeg -> e_meg / e_ieeg / e_fmri / e_fnirs / Zero):
       Measures exact per-head attention Jensen-Shannon Divergence (JSD) across all 144 heads, register-sink shift,
       debiased HSIC_1 Linear CKA vs base EEG, and held-out N=8 P300 AUROC & VEOG R^2 (both frozen EEG probe & retrained probe).
     - Intervention B (Full Cross-Modal Stem Swap: Real ERP CORE EEG fed through Universal-Brain's pretrained MEG ConvStackPatchCnn!):
       Measures zero-shot cross-modal functional transfer (P300 AUROC, VEOG R^2, debiased CKA, and 144-head routing shift).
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
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from sklearn.metrics import r2_score, roc_auc_score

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
from mech_interp._mi_utils import clear_gpu, debiased_linear_cka, gpu_ridge_cv_r2

OUT_DIR = Path(os.environ.get("MI_RESULTS_DIR", str(ROOT / "mech_interp" / "results")))
MODALITIES = ["eeg", "meg", "ieeg", "fmri", "fnirs"]


def _locate_ub_safetensors() -> Path:
    """Locate official `facebook/universal-brain-base/model.safetensors` offline-safely."""
    try:
        fp = hf_hub_download("facebook/universal-brain-base", "model.safetensors", local_files_only=True)
        return Path(fp)
    except Exception:
        pass
    candidates = [
        Path(os.environ.get("HF_HOME", "")) / "hub",
        Path.home() / ".cache" / "huggingface" / "hub",
        ROOT / "hf_cache" / "hub",
    ]
    for base in candidates:
        if base.exists():
            matches = list(base.rglob("*universal-brain-base*/snapshots/*/model.safetensors"))
            if matches:
                return matches[0]
    raise FileNotFoundError("Could not locate cached facebook/universal-brain-base/model.safetensors")


def _subspace_overlap_and_angles(U_a: np.ndarray, U_b: np.ndarray) -> dict[str, float]:
    """Compute Grassmannian subspace overlap (1/min(ka,kb) * ||U_a^T U_b||_F^2) vs random null (max/D) and principal angles."""
    D = U_a.shape[0]
    ka, kb = U_a.shape[1], U_b.shape[1]
    M = U_a.T @ U_b
    sv = np.clip(np.linalg.svd(M, compute_uv=False), 0.0, 1.0)
    overlap = float(np.sum(sv ** 2) / min(ka, kb))
    rand_null = float(max(ka, kb) / D)
    angles_deg = np.degrees(np.arccos(sv))
    return {
        "overlap_norm": overlap,
        "random_null": rand_null,
        "enrichment_vs_null": float(overlap / (rand_null + 1e-12)),
        "mean_cos_principal": float(np.mean(sv)),
        "top5_cos_principal": float(np.mean(sv[: min(5, len(sv))])),
        "min_angle_deg": float(angles_deg[0]),
        "median_angle_deg": float(np.median(angles_deg)),
    }


def _conv0_parseval_fft(W_conv0: np.ndarray) -> dict[str, Any]:
    """Exact one-sided Parseval FFT spectroscopy of 128 x 9 Conv1d kernels (@ 200 Hz)."""
    c0 = W_conv0[:, 0, :].astype(np.float64)  # (128, 9)
    n_fft = 128
    spec = np.abs(np.fft.rfft(c0, n=n_fft, axis=1)) ** 2
    spec[:, 1:-1] *= 2.0
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / 200.0)
    mean_spec = (spec / (spec.sum(axis=1, keepdims=True) + 1e-12)).mean(axis=0)
    return {
        "freqs_hz": freqs.tolist(),
        "mean_spectrum": mean_spec.tolist(),
        "dc_frac": float(mean_spec[0]),
        "delta_0.5_4": float(mean_spec[(freqs >= 0.5) & (freqs < 4.0)].mean()),
        "theta_4_8": float(mean_spec[(freqs >= 4.0) & (freqs < 8.0)].mean()),
        "alpha_8_13": float(mean_spec[(freqs >= 8.0) & (freqs < 13.0)].mean()),
        "beta_13_30": float(mean_spec[(freqs >= 13.0) & (freqs < 30.0)].mean()),
        "gamma_30_60": float(mean_spec[(freqs >= 30.0) & (freqs < 60.0)].mean()),
        "high_gamma_62_95": float(mean_spec[(freqs >= 62.0) & (freqs < 95.0)].mean()),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = get_device()
    print(f"=== PILLAR 7: INTER-MODAL MECHANISTIC ANATOMY OF META UNIVERSAL-BRAIN ({device}) ===", flush=True)

    sf_path = _locate_ub_safetensors()
    print(f"Loaded official 5-modality checkpoint: {sf_path}", flush=True)

    # ------------------------------------------------------------------
    # PART 1: 5-Modality Weight, Embedding, Subspace & Conv0 Spectroscopy
    # ------------------------------------------------------------------
    print("\n--- Part 1: 5-Modality Embedding Geometry, Subspace Overlap & Ephys conv0 FFT ---", flush=True)
    mod_embeds: dict[str, np.ndarray] = {}
    mod_proj_mats: dict[str, np.ndarray] = {}
    mod_bases_full: dict[str, np.ndarray] = {}
    mod_bases_top20: dict[str, np.ndarray] = {}
    ephys_conv0: dict[str, Any] = {}
    meg_stem_state: dict[str, torch.Tensor] = {}

    with safe_open(str(sf_path), framework="pt") as f:
        reg_tokens = f.get_tensor("register_tokens").float().numpy()  # (4, 768)
        for m in MODALITIES:
            mod_embeds[m] = f.get_tensor(f"tokenizers.{m}.encoder_modality_embed").float().numpy()  # (768,)
        # Extract output projection matrix (768, d_m) for every modality!
        mod_proj_mats["eeg"] = f.get_tensor("tokenizers.eeg.input_proj.module.proj.weight").float().numpy()    # (768, 256)
        mod_proj_mats["meg"] = f.get_tensor("tokenizers.meg.input_proj.module.proj.weight").float().numpy()    # (768, 256)
        mod_proj_mats["ieeg"] = f.get_tensor("tokenizers.ieeg.input_proj.module.proj.weight").float().numpy()  # (768, 512)
        mod_proj_mats["fmri"] = f.get_tensor("tokenizers.fmri.input_proj.module.up.weight").float().numpy()    # (768, 64)
        mod_proj_mats["fnirs"] = f.get_tensor("tokenizers.fnirs.input_proj.module.weight").float().numpy()     # (768, 20)

        for em in ["eeg", "meg", "ieeg"]:
            w0 = f.get_tensor(f"tokenizers.{em}.input_proj.module.layers.0.weight").float().numpy()
            ephys_conv0[em] = _conv0_parseval_fft(w0)
            print(
                f"  [{em.upper():4s} conv0 FFT] DC={ephys_conv0[em]['dc_frac']:.4f} | Delta={ephys_conv0[em]['delta_0.5_4']:.4f} | "
                f"Theta={ephys_conv0[em]['theta_4_8']:.4f} | Gamma={ephys_conv0[em]['gamma_30_60']:.4f} | HighGamma={ephys_conv0[em]['high_gamma_62_95']:.4f}",
                flush=True,
            )

        # Save complete MEG ConvStackPatchCnn state dict for live EEG -> MEG stem swap!
        prefix_meg = "tokenizers.meg.input_proj.module."
        for k in f.keys():
            if k.startswith(prefix_meg):
                meg_stem_state[k[len(prefix_meg) :]] = f.get_tensor(k).clone()

    # Orthonormal column bases for each modality's input projection (full column space AND top-20 SVD subspace!)
    proj_ranks: dict[str, dict[str, float]] = {}
    for m in MODALITIES:
        W = mod_proj_mats[m].astype(np.float64)
        U, s, _ = np.linalg.svd(W, full_matrices=False)
        mod_bases_full[m] = U
        mod_bases_top20[m] = U[:, : min(20, U.shape[1])]
        p = s / np.sum(s)
        eff_r = float(np.exp(-np.sum(p * np.log(p + 1e-15))))
        proj_ranks[m] = {
            "in_dim": int(W.shape[1]),
            "eff_rank": eff_r,
            "norm_eff_rank": float(eff_r / W.shape[1]),
            "embed_l2_norm": float(np.linalg.norm(mod_embeds[m])),
            "proj_fro_norm": float(np.linalg.norm(W)),
        }

    # 5x5 Modality Embedding Cosine Matrix & Register-Token Alignment
    E_mat = np.stack([mod_embeds[m] for m in MODALITIES], axis=0)  # (5, 768)
    E_norm = E_mat / (np.linalg.norm(E_mat, axis=1, keepdims=True) + 1e-12)
    embed_cos_5x5 = (E_norm @ E_norm.T).tolist()
    R_norm = reg_tokens / (np.linalg.norm(reg_tokens, axis=1, keepdims=True) + 1e-12)
    reg_vs_mod_cos = (R_norm @ E_norm.T).tolist()  # (4, 5)
    print("\n  [5x5 Modality Embedding Cosine Similarity]", flush=True)
    print("         " + " ".join(f"{m:>7s}" for m in MODALITIES), flush=True)
    for i, m in enumerate(MODALITIES):
        print(f"  {m:6s} " + " ".join(f"{embed_cos_5x5[i][j]:+7.3f}" for j in range(5)), flush=True)
    print(f"  [Embed L2 Norms]: { {m: round(proj_ranks[m]['embed_l2_norm'], 3) for m in MODALITIES} } | Register norms: {[round(float(np.linalg.norm(r)), 3) for r in reg_tokens]}", flush=True)

    # 5x5 Pairwise Grassmannian Subspace Overlap (both full subspace and matched top-20 subspace!)
    subspace_full_5x5: dict[str, dict[str, Any]] = {}
    subspace_top20_5x5: dict[str, dict[str, Any]] = {}
    print("\n  [5x5 Top-20 Principal Subspace Enrichment vs. Random Null (1.0 = random orthogonal, >1 = shared!)]", flush=True)
    print("         " + " ".join(f"{m:>7s}" for m in MODALITIES), flush=True)
    for ma in MODALITIES:
        subspace_full_5x5[ma] = {}
        subspace_top20_5x5[ma] = {}
        row_s = []
        for mb in MODALITIES:
            subspace_full_5x5[ma][mb] = _subspace_overlap_and_angles(mod_bases_full[ma], mod_bases_full[mb])
            subspace_top20_5x5[ma][mb] = _subspace_overlap_and_angles(mod_bases_top20[ma], mod_bases_top20[mb])
            row_s.append(f"{subspace_top20_5x5[ma][mb]['enrichment_vs_null']:7.2f}")
        print(f"  {ma:6s} " + " ".join(row_s), flush=True)

    # ------------------------------------------------------------------
    # PART 2: 144-Head & 12-MLP Weight-Space Modality Specialization
    # ------------------------------------------------------------------
    print("\n--- Part 2: Weight-Space Modality Alignment of All 144 Attention Heads & 12 MLPs ---", flush=True)
    ub, _ = _build_fm_model("ub_base", n_chans=30, n_times=200, device=device)
    ub.eval()

    # For each (L, H) and modality m:
    #   - embed_qkv_norm[m, L, H]: combined norm of [W_Q, W_K, W_V] acting on unit modality embedding e_m
    #   - subspace_qkv_gain[m, L, H]: mean singular gain ||W_{Q,K,V} U_{m,top20}||_F / sqrt(20)
    head_embed_gain = {m: np.zeros((12, 12), dtype=np.float64) for m in MODALITIES}
    head_subspace_gain = {m: np.zeros((12, 12), dtype=np.float64) for m in MODALITIES}
    mlp_subspace_gain = {m: np.zeros(12, dtype=np.float64) for m in MODALITIES}
    mlp_embed_gain = {m: np.zeros(12, dtype=np.float64) for m in MODALITIES}

    E_unit_t = {m: torch.from_numpy((mod_embeds[m] / (np.linalg.norm(mod_embeds[m]) + 1e-12)).astype(np.float32)).to(device) for m in MODALITIES}
    U20_t = {m: torch.from_numpy(mod_bases_top20[m].astype(np.float32)).to(device) for m in MODALITIES}

    with torch.no_grad():
        for li in range(12):
            blk = ub.model.encoder.layers[str(li)]
            # Include input RMSNorm weight gamma so projection respects exact block input scaling!
            g_attn = blk.attention_norm.weight.float()  # (768,)
            Wq = blk.attention.wq.weight.float().reshape(12, 64, 768)
            Wk = blk.attention.wk.weight.float().reshape(12, 64, 768)
            Wv = blk.attention.wv.weight.float().reshape(12, 64, 768)

            g_ffn = blk.ffn_norm.weight.float()
            W1 = blk.feed_forward.w1.weight.float()
            W3 = blk.feed_forward.w3.weight.float()

            for m in MODALITIES:
                em_s = E_unit_t[m] * g_attn
                Um_s = U20_t[m] * g_attn[:, None]  # (768, 20)
                for hi in range(12):
                    nq = (Wq[hi] @ em_s).norm().item()
                    nk = (Wk[hi] @ em_s).norm().item()
                    nv = (Wv[hi] @ em_s).norm().item()
                    head_embed_gain[m][li, hi] = (nq + nk + nv) / 3.0
                    sq = (Wq[hi] @ Um_s).norm().item()
                    sk = (Wk[hi] @ Um_s).norm().item()
                    sv = (Wv[hi] @ Um_s).norm().item()
                    head_subspace_gain[m][li, hi] = (sq + sk + sv) / (3.0 * math.sqrt(Um_s.shape[1]))

                em_f = E_unit_t[m] * g_ffn
                Um_f = U20_t[m] * g_ffn[:, None]
                mlp_embed_gain[m][li] = 0.5 * ((W1 @ em_f).norm().item() + (W3 @ em_f).norm().item())
                mlp_subspace_gain[m][li] = 0.5 * ((W1 @ Um_f).norm().item() + (W3 @ Um_f).norm().item()) / math.sqrt(Um_f.shape[1])

    # Ephys (mean of EEG/MEG/iEEG) vs Hemodynamic (mean of fMRI/fNIRS) preference per head (log ratio!)
    ephys_sub = (head_subspace_gain["eeg"] + head_subspace_gain["meg"] + head_subspace_gain["ieeg"]) / 3.0
    hemo_sub = (head_subspace_gain["fmri"] + head_subspace_gain["fnirs"]) / 2.0
    head_ephys_vs_hemo_ratio = ephys_sub / (hemo_sub + 1e-12)
    head_eeg_vs_meg_ratio = head_subspace_gain["eeg"] / (head_subspace_gain["meg"] + 1e-12)
    print(
        f"  144-Head Weight Subspace Preference (Ephys/Hemo ratio): mean={head_ephys_vs_hemo_ratio.mean():.3f}, "
        f"min={head_ephys_vs_hemo_ratio.min():.3f}, max={head_ephys_vs_hemo_ratio.max():.3f} | "
        f"EEG/MEG ratio: mean={head_eeg_vs_meg_ratio.mean():.3f} [range {head_eeg_vs_meg_ratio.min():.3f}-{head_eeg_vs_meg_ratio.max():.3f}]",
        flush=True,
    )

    # ------------------------------------------------------------------
    # PART 3: Live Causal "Modality-Swap" & Full "EEG -> MEG Stem Swap" on Real ERP CORE P3!
    # ------------------------------------------------------------------
    print("\n--- Part 3: Live Causal Modality-Swap & MEG-Stem Swap on Real ERP CORE P3 (N=40 / Held-Out N=8) ---", flush=True)
    recs_p3 = load_erpcore_task("P3", subjects=list(range(1, 41)))
    beh_p3 = _extract_p3_trial_behavior_and_confounds(recs_p3)
    veog_all = beh_p3["veog_ptp_uv"].astype(np.float64)

    spec = FM_SPECS["ub_base"]
    Xl, yl, sl, pl = [], [], [], []
    for r in recs_p3:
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

    # Balanced 256-trial held-out cohort across all 8 test subjects for exact 144-head attention JSD & CKA!
    rng = np.random.default_rng(42)
    bal_te = []
    for sb in sorted(np.unique(s_all[te_m])):
        m_s = te_m & (s_all == sb)
        bal_te.extend(rng.choice(np.where(m_s & (y_all == 1))[0], size=16, replace=False))
        bal_te.extend(rng.choice(np.where(m_s & (y_all == 0))[0], size=16, replace=False))
    bal_te = np.asarray(bal_te)

    orig_mod_embed = ub.model.tokenizers.eeg.encoder_modality_embed.detach().clone()
    orig_stem_state = {k: v.detach().clone() for k, v in ub.model.tokenizers.eeg.input_proj.module.state_dict().items()}

    def _extract_tokens_and_attn(X_in: np.ndarray, P_in: np.ndarray, attn_sub_idx: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Extract all trial final embeddings (N, 60*768) + exact per-head mean attention maps (12, 12, 60, 64) & register sink on attn_sub_idx."""
        feats = np.empty((len(X_in), 60 * 768), dtype=np.float32)
        with torch.no_grad():
            for i in range(0, len(X_in), 64):
                xb = torch.from_numpy(X_in[i : i + 64]).to(device)
                pb = torch.from_numpy(P_in[i : i + 64]).to(device)
                toks = ub(x=xb, channel_positions=pb).float()
                feats[i : i + len(xb)] = toks.reshape(len(xb), -1).cpu().numpy()

        # Compute exact per-trial attention matrices on the 256 balanced held-out trials!
        attn_mean = np.zeros((12, 12, 60, 64), dtype=np.float64)
        reg_sink = np.zeros((12, 12), dtype=np.float64)
        n_seen = 0
        for bi in range(0, len(attn_sub_idx), 32):
            sub_i = attn_sub_idx[bi : bi + 32]
            bs_a = len(sub_i)
            xb = torch.from_numpy(X_in[sub_i]).to(device)
            pb = torch.from_numpy(P_in[sub_i]).to(device)
            saved_in: dict[int, torch.Tensor] = {}
            hks = []
            for l in range(12):
                def _mk_p(li: int):
                    def _pre(_m, inp): saved_in[li] = inp[0].detach()
                    return _pre
                hks.append(ub.model.encoder.layers[str(l)].attention.register_forward_pre_hook(_mk_p(l)))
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
                    A_b = torch.softmax(torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(64.0), dim=-1)[:, :, :60, :]  # (B, 12, 60, 64)
                    attn_mean[li] += A_b.sum(dim=0).cpu().numpy()
                    reg_sink[li] += A_b[:, :, :, 60:64].sum(dim=-1).mean(dim=-1).sum(dim=0).cpu().numpy()
            n_seen += bs_a
        return feats, attn_mean / n_seen, reg_sink / n_seen

    def _fit_eval_probes(F_mat: np.ndarray, frozen_pack: dict[str, Any] | None = None) -> tuple[dict[str, float], dict[str, Any]]:
        mu = F_mat[tr_m].mean(axis=0, dtype=np.float64).astype(np.float32)
        sd = (F_mat[tr_m].std(axis=0, dtype=np.float64) + 1e-6).astype(np.float32)
        Xtr = torch.from_numpy(((F_mat[tr_m] - mu) / sd).astype(np.float32)).to(device)
        Xte = torch.from_numpy(((F_mat[te_m] - mu) / sd).astype(np.float32)).to(device)
        ytr = torch.from_numpy(y_all[tr_m].astype(np.float32)).to(device)
        cnt = np.bincount(y_all[tr_m], minlength=2).astype(np.float64)
        sw = torch.from_numpy(((len(ytr) / (2.0 * cnt))[y_all[tr_m]]).astype(np.float32)).to(device)
        w_p3, b_p3 = _torch_exact_l2_logreg_fit(Xtr, ytr, sw, c=0.01, max_iter=100)
        with torch.no_grad():
            sc_ret = (Xte.matmul(w_p3) + b_p3).cpu().numpy()

        vtr = tr_m & np.isfinite(veog_all)
        vte = te_m & np.isfinite(veog_all)
        ymu, ysd = float(veog_all[vtr].mean()), float(veog_all[vtr].std() + 1e-6)
        Xv = torch.from_numpy(((F_mat[vtr] - mu) / sd).astype(np.float32)).to(device)
        yv = torch.from_numpy(((veog_all[vtr] - ymu) / ysd).astype(np.float32)).to(device)
        K = Xv @ Xv.T; K.diagonal().add_(5000.0)
        w_vg = Xv.T @ torch.linalg.solve(K, yv.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            pr_vg_ret = torch.from_numpy(((F_mat[vte] - mu) / sd).astype(np.float32)).to(device).matmul(w_vg).cpu().numpy()

        res = {
            "p3_retrained_auroc_pooled": float(roc_auc_score(y_all[te_m], sc_ret)),
            "p3_retrained_auroc_submean": float(np.mean([
                roc_auc_score(y_all[te_m][s_all[te_m] == sb], sc_ret[s_all[te_m] == sb])
                for sb in np.unique(s_all[te_m])
            ])),
            "veog_retrained_r2": float(r2_score((veog_all[vte] - ymu) / ysd, pr_vg_ret)),
        }
        pack = {"w_p3": w_p3.detach().clone(), "b_p3": b_p3.detach().clone(), "w_vg": w_vg.detach().clone(), "mu": mu, "sd": sd, "ymu": ymu, "ysd": ysd}

        if frozen_pack is None:
            res["p3_frozen_eeg_probe_auroc_submean"] = res["p3_retrained_auroc_submean"]
            res["veog_frozen_eeg_probe_r2"] = res["veog_retrained_r2"]
        else:
            Xte_f = torch.from_numpy(((F_mat[te_m] - frozen_pack["mu"]) / frozen_pack["sd"]).astype(np.float32)).to(device)
            with torch.no_grad():
                sc_fr = (Xte_f.matmul(frozen_pack["w_p3"]) + frozen_pack["b_p3"]).cpu().numpy()
                Xve_f = torch.from_numpy(((F_mat[vte] - frozen_pack["mu"]) / frozen_pack["sd"]).astype(np.float32)).to(device)
                pr_fr = Xve_f.matmul(frozen_pack["w_vg"]).cpu().numpy()
            res["p3_frozen_eeg_probe_auroc_submean"] = float(np.mean([
                roc_auc_score(y_all[te_m][s_all[te_m] == sb], sc_fr[s_all[te_m] == sb])
                for sb in np.unique(s_all[te_m])
            ]))
            res["veog_frozen_eeg_probe_r2"] = float(r2_score((veog_all[vte] - frozen_pack["ymu"]) / frozen_pack["ysd"], pr_fr))
            del Xte_f, Xve_f
        del Xtr, Xte, ytr, sw, Xv, yv, K
        clear_gpu()
        return res, pack

    def _jsd_144(A0: np.ndarray, A1: np.ndarray) -> np.ndarray:
        """Per-head Jensen-Shannon Divergence (bits, in [0, 1]) between attention maps A0 and A1 (12, 12, 60, 64)."""
        M = 0.5 * (A0 + A1)
        kl0 = np.sum(A0 * np.log2((A0 + 1e-12) / (M + 1e-12)), axis=-1)
        kl1 = np.sum(A1 * np.log2((A1 + 1e-12) / (M + 1e-12)), axis=-1)
        return (0.5 * (kl0 + kl1)).mean(axis=-1)  # (12, 12)

    # Conditions: Base EEG, Modality-Embed Swaps (MEG, iEEG, fMRI, fNIRS, Zero), + Full MEG Stem Swap!
    conditions = [
        ("base_eeg", "embed", "eeg"),
        ("swap_embed_meg", "embed", "meg"),
        ("swap_embed_ieeg", "embed", "ieeg"),
        ("swap_embed_fmri", "embed", "fmri"),
        ("swap_embed_fnirs", "embed", "fnirs"),
        ("swap_embed_zero", "embed", "zero"),
        ("swap_full_meg_stem", "full_meg", "meg"),
    ]

    swap_results: dict[str, Any] = {}
    base_feats_bal: np.ndarray | None = None
    base_attn: np.ndarray | None = None
    base_reg_sink: np.ndarray | None = None
    base_pack: dict[str, Any] | None = None

    for cname, mode_c, target_m in conditions:
        with torch.no_grad():
            # Restore original stem first
            ub.model.tokenizers.eeg.input_proj.module.load_state_dict(orig_stem_state)
            if mode_c == "full_meg":
                ub.model.tokenizers.eeg.input_proj.module.load_state_dict(meg_stem_state)
            if target_m == "zero":
                ub.model.tokenizers.eeg.encoder_modality_embed.zero_()
            else:
                ub.model.tokenizers.eeg.encoder_modality_embed.copy_(
                    torch.from_numpy(mod_embeds[target_m]).to(device=device, dtype=orig_mod_embed.dtype)
                )

        F_c, A_c, rs_c = _extract_tokens_and_attn(X_all, pos_all, bal_te)
        # Compact channel-averaged (256, 30*768? use 60-token mean (256, 768) AND 6-region dipolar for crisp CKA!)
        F_bal_mean = F_c[bal_te].reshape(len(bal_te), 60, 768).mean(axis=1)
        F_bal_flat = F_c[bal_te]
        if cname == "base_eeg":
            base_feats_bal = F_bal_mean.copy()
            base_feats_bal_flat = F_bal_flat.copy()
            base_attn = A_c.copy()
            base_reg_sink = rs_c.copy()
            ev_c, base_pack = _fit_eval_probes(F_c, frozen_pack=None)
            cka_mean = 1.0
            cka_flat = 1.0
            jsd_144 = np.zeros((12, 12), dtype=np.float64)
            rs_delta = np.zeros((12, 12), dtype=np.float64)
        else:
            ev_c, _ = _fit_eval_probes(F_c, frozen_pack=base_pack)
            cka_mean = debiased_linear_cka(base_feats_bal, F_bal_mean)
            cka_flat = debiased_linear_cka(base_feats_bal_flat, F_bal_flat)
            jsd_144 = _jsd_144(base_attn, A_c)
            rs_delta = rs_c - base_reg_sink

        swap_results[cname] = {
            **ev_c,
            "debiased_cka_mean_vs_eeg": float(cka_mean),
            "debiased_cka_fulltokens_vs_eeg": float(cka_flat),
            "attn_jsd_mean_bits": float(jsd_144.mean()),
            "attn_jsd_max_bits": float(jsd_144.max()),
            "attn_jsd_144": jsd_144.tolist(),
            "register_sink_mean": float(rs_c.mean()),
            "register_sink_delta_mean": float(rs_delta.mean()),
            "register_sink_delta_144": rs_delta.tolist(),
            "top5_modality_switched_heads": [
                {"layer": int(divmod(int(fi), 12)[0]), "head": int(divmod(int(fi), 12)[1]), "jsd_bits": float(jsd_144.ravel()[fi])}
                for fi in np.argsort(-jsd_144.ravel())[:5]
            ],
        }
        print(
            f"  [{cname:20s}] P3 ret={ev_c['p3_retrained_auroc_submean']:.4f} (froz={ev_c['p3_frozen_eeg_probe_auroc_submean']:.4f}) | "
            f"VEOG ret={ev_c['veog_retrained_r2']:+.3f} (froz={ev_c['veog_frozen_eeg_probe_r2']:+.3f}) | "
            f"CKA(mean/tok)={cka_mean:.3f}/{cka_flat:.3f} | Attn JSD mean={jsd_144.mean():.4f} (max={jsd_144.max():.4f}) | RegSink={rs_c.mean():.3f}",
            flush=True,
        )
        del F_c
        clear_gpu()

    # Cross-correlate head modality sensitivity (fMRI swap JSD & weight Ephys/Hemo ratio) against Pillar 3 empirical EEG roles!
    p3_path = OUT_DIR / "pillar3_causal_patching_heads.json"
    head_corrs: dict[str, float] = {}
    if p3_path.exists():
        p3d = json.loads(p3_path.read_text())
        h144 = p3d["ub_144heads"]
        reg_s = np.asarray(h144["register_sink_mass"]).ravel()
        cp_s = np.asarray(h144["cross_patch_routing"]).ravel()
        p3_abs = np.abs(np.asarray(h144["p3_causal_drop_net"]).ravel())
        vg_abs = np.abs(np.asarray(h144["veog_causal_drop_net"]).ravel())
        jsd_fmri = np.asarray(swap_results["swap_embed_fmri"]["attn_jsd_144"]).ravel()
        jsd_meg = np.asarray(swap_results["swap_embed_meg"]["attn_jsd_144"]).ravel()
        eh_w = head_ephys_vs_hemo_ratio.ravel()
        for nm, a, b in [
            ("fmri_jsd_vs_reg_sink", jsd_fmri, reg_s),
            ("fmri_jsd_vs_cross_patch", jsd_fmri, cp_s),
            ("fmri_jsd_vs_p3_causal_abs", jsd_fmri, p3_abs),
            ("fmri_jsd_vs_veog_causal_abs", jsd_fmri, vg_abs),
            ("meg_jsd_vs_reg_sink", jsd_meg, reg_s),
            ("weight_ephys_hemo_vs_reg_sink", eh_w, reg_s),
            ("weight_ephys_hemo_vs_fmri_jsd", eh_w, jsd_fmri),
        ]:
            head_corrs[nm] = float(np.corrcoef(a, b)[0, 1])
        print(f"\n  [144-Head Multimodal Correlations vs Pillar 3 Roles]: { {k: round(v, 3) for k, v in head_corrs.items()} }", flush=True)

    out = {
        "version": "v3_adversarial_verified",
        "modalities": MODALITIES,
        "checkpoint_file": sf_path.name,
        "modality_projection_ranks": proj_ranks,
        "modality_embed_cosine_5x5": embed_cos_5x5,
        "register_vs_modality_embed_cosine_4x5": reg_vs_mod_cos,
        "subspace_overlap_full_5x5": subspace_full_5x5,
        "subspace_overlap_top20_5x5": subspace_top20_5x5,
        "ephys_conv0_spectroscopy": ephys_conv0,
        "head_weight_embed_gain": {m: head_embed_gain[m].tolist() for m in MODALITIES},
        "head_weight_subspace_gain": {m: head_subspace_gain[m].tolist() for m in MODALITIES},
        "head_ephys_vs_hemo_ratio_144": head_ephys_vs_hemo_ratio.tolist(),
        "head_eeg_vs_meg_ratio_144": head_eeg_vs_meg_ratio.tolist(),
        "mlp_weight_embed_gain": {m: mlp_embed_gain[m].tolist() for m in MODALITIES},
        "mlp_weight_subspace_gain": {m: mlp_subspace_gain[m].tolist() for m in MODALITIES},
        "live_modality_swap_interventions": swap_results,
        "head_multimodal_vs_pillar3_correlations": head_corrs,
    }
    fp = OUT_DIR / "pillar7_multimodal_ubm_anatomy.json"
    fp.write_text(json.dumps(out, indent=2))
    print(f"\nSAVED PILLAR 7 -> {fp}", flush=True)


if __name__ == "__main__":
    main()
