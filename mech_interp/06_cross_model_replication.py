"""Pillar 6 (V3 Adversarially Verified): Cross-Model Mechanistic Generalization on REVE-Large (390M) & CBraMod (4.9M).

Tests whether the key mechanistic findings from our deep Universal-Brain (Meta UBM, 85M) analysis generalize
across two independent EEG foundation model architectures, with EVERY adversarial control enforced:
  1. Controlled Dual Causal Activation Patching (Denoising & Noising MINUS matched within-subject same-class
     cross-trial swap control!) across REVE-Large (22L: Attn & MLP) and CBraMod (12L: full Criss-Cross Attn
     via dropout1, Spatial Attn self_attn_s, & MLP) on Standards-only VEOG pairs and Target-vs-Standard P300 pairs.
  2. Exact Per-Trial Attention-Sink & Spatial Entropy Audit WITHOUT Register Tokens across all 8 balanced
     NEURALBENCH_TEST_SUBJECTS (256 trials): REVE-Large (22x19=418 heads) & CBraMod (12x4=48 spatial heads).
  3. True Centered Belrose Oblique Mahalanobis LEACE (r=2) + INLP Rank Sweep (r=2, 8, 16, 32) fit strictly on
     N=32 train subjects and evaluated with THREE probes (retrained guardedness, frozen base probe, and fresh
     8-fold LOSO adversarial test probe) on BOTH P3 VEOG & zero-shot N2pc HEOG, with paired stats across N=8.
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

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from benchmark.baselines import _torch_exact_l2_logreg_fit
from benchmark.eeg_data import NEURALBENCH_TEST_SUBJECTS, load_erpcore_task
from benchmark.foundation_models import (
    FM_SPECS,
    _build_fm_model,
    _preprocess_recording_for_spec,
    _resolve_reve_positions,
    get_device,
)
from benchmark.run_psychophysiology_expansion import _extract_p3_trial_behavior_and_confounds
from mech_interp._mi_utils import (
    apply_leace_operator,
    clear_gpu,
    eval_erasure_rigorously,
    extract_eog_ptp_from_bids,
    extract_features_tensor,
    fit_inlp_ocular_basis,
    fit_true_mahalanobis_leace_projector,
)

OUT_DIR = Path(os.environ.get("MI_RESULTS_DIR", str(ROOT / "mech_interp" / "results")))


def _within_subject_circular_shift(idx_arr: np.ndarray, s_all: np.ndarray) -> np.ndarray:
    out = idx_arr.copy()
    subs = s_all[idx_arr]
    for sb in np.unique(subs):
        pos = np.where(subs == sb)[0]
        if len(pos) > 1:
            out[pos] = idx_arr[np.roll(pos, max(1, len(pos) // 2))]
    return out


def _load_task_arrays(recs: list, model_key: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    spec = FM_SPECS[model_key]
    fam = spec["family"]
    Xl, yl, sl, pl = [], [], [], []
    for r in recs:
        Xs, ys, _ = _preprocess_recording_for_spec(r, spec, tmin=0.0, duration=1.0)
        ps = _resolve_reve_positions(r.ch_names, r.mni_pos) if fam == "reve" else r.mni_pos.astype(np.float32)
        Xl.append(Xs); yl.append(ys)
        sl.append(np.full(len(ys), r.subject_id, dtype=object))
        pl.append(np.repeat(ps[None, :, :], len(ys), axis=0))
    return (
        np.concatenate(Xl, 0).astype(np.float32),
        np.concatenate(yl, 0).astype(np.int64),
        np.concatenate(sl, 0),
        np.concatenate(pl, 0).astype(np.float32),
    )


def _extract_final_flat(
    model: torch.nn.Module,
    fam: str,
    X_all: np.ndarray,
    pos_all: np.ndarray,
    device: torch.device,
    batch_size: int = 32,
) -> np.ndarray:
    chunks = []
    with torch.no_grad():
        for i in range(0, len(X_all), batch_size):
            xb = torch.from_numpy(X_all[i : i + batch_size]).to(device)
            pb = torch.from_numpy(pos_all[i : i + batch_size]).to(device)
            feat = extract_features_tensor(model, fam, xb, pb).float()
            chunks.append(feat.reshape(xb.shape[0], -1).cpu().numpy().astype(np.float32))
    return np.concatenate(chunks, 0)


def _run_model_replication(
    model_key: str,
    recs_p3: list,
    recs_n2: list,
    veog_p3: np.ndarray,
    heog_p3: np.ndarray,
    heog_n2: np.ndarray,
    device: torch.device,
) -> dict[str, Any]:
    spec = FM_SPECS[model_key]
    fam = spec["family"]
    ch_names = list(recs_p3[0].ch_names)
    print(f"\n{'='*76}\nREPLICATING ON {model_key} ({fam})\n{'='*76}", flush=True)

    X_p3, y_p3, s_p3, p_p3 = _load_task_arrays(recs_p3, model_key)
    X_n2, y_n2, s_n2, p_n2 = _load_task_arrays(recs_n2, model_key)
    test_names = {f"sub-{n:03d}" for n in NEURALBENCH_TEST_SUBJECTS}
    te_m = np.isin(s_p3, list(test_names)); tr_m = ~te_m
    te_n2 = np.isin(s_n2, list(test_names)); tr_n2 = ~te_n2

    n_ch, n_t = X_p3.shape[1], X_p3.shape[2]
    model, _ = _build_fm_model(model_key, n_chans=n_ch, n_times=n_t, device=device)
    model.eval()
    bs = 32 if fam == "reve" else 64

    # 1. Extract final features & run Base + Oblique Mahalanobis LEACE (r=2) + INLP (r=2, 8, 16, 32)
    F_p3 = _extract_final_flat(model, fam, X_p3, p_p3, device, batch_size=bs)
    F_n2 = _extract_final_flat(model, fam, X_n2, p_n2, device, batch_size=bs)

    base_eval, pack_vg_base, pack_hg_base = eval_erasure_rigorously(
        F_p3, F_p3, F_n2, F_n2,
        tr_m, te_m, tr_n2, te_n2,
        y_p3, s_p3, y_n2, s_n2, veog_p3, heog_n2, device,
    )
    base_p3_subs = base_eval["P3"]["per_subject_auroc"]
    base_n2_subs = base_eval["N2pc"]["per_subject_auroc"]
    print(
        f"  [Base N=8] P3={base_eval['P3']['auroc_mean']:.4f}±{base_eval['P3']['auroc_sd']:.4f} | "
        f"VEOG (ret={base_eval['P3']['veog']['retrained_train_r2']:.3f}, advLOSO={base_eval['P3']['veog']['adversarial_loso_test_r2']:.3f}) | "
        f"N2pc={base_eval['N2pc']['auroc_mean']:.4f}±{base_eval['N2pc']['auroc_sd']:.4f}, "
        f"HEOG advLOSO={base_eval['N2pc']['heog']['adversarial_loso_test_r2']:.3f}",
        flush=True,
    )

    # Fit Oblique Mahalanobis LEACE (r=2) strictly on N=32!
    v_ok = tr_m & np.isfinite(veog_p3) & np.isfinite(heog_p3)
    mu_le, W_ob, V_out = fit_true_mahalanobis_leace_projector(F_p3[v_ok], np.column_stack([veog_p3[v_ok], heog_p3[v_ok]]), device=device)
    F_p3_le = apply_leace_operator(F_p3, mu_le, W_ob, V_out)
    F_n2_le = apply_leace_operator(F_n2, mu_le, W_ob, V_out)
    ev_le, _, _ = eval_erasure_rigorously(
        F_p3, F_p3_le, F_n2, F_n2_le,
        tr_m, te_m, tr_n2, te_n2, y_p3, s_p3, y_n2, s_n2, veog_p3, heog_n2, device,
        pack_vg_base, pack_hg_base, base_p3_subs, base_n2_subs,
    )
    print(
        f"  [Oblique LEACE r=2] P3={ev_le['P3']['auroc_mean']:.4f} (p={ev_le['P3']['paired_p']:.2f}) | "
        f"VEOG (ret={ev_le['P3']['veog']['retrained_train_r2']:.3f}, froz={ev_le['P3']['veog']['frozen_base_r2']:.3f}, advLOSO={ev_le['P3']['veog']['adversarial_loso_test_r2']:.3f}) | "
        f"N2pc={ev_le['N2pc']['auroc_mean']:.4f}, HEOG advLOSO={ev_le['N2pc']['heog']['adversarial_loso_test_r2']:.3f}",
        flush=True,
    )
    del F_p3_le, F_n2_le
    clear_gpu()

    # INLP rank sweep (r = 2, 8, 16, 32) fit strictly on N=32!
    mu_inlp, Q_inlp_32 = fit_inlp_ocular_basis(F_p3[tr_m], veog_p3[tr_m], heog_p3[tr_m], n_iters=16, device=device)
    inlp_res: dict[str, Any] = {}
    for r_k in [2, 8, 16, 32]:
        Qr = Q_inlp_32[:, :r_k]
        F_p3_in = (F_p3 - ((F_p3 - mu_inlp[None, :]) @ Qr) @ Qr.T).astype(np.float32)
        F_n2_in = (F_n2 - ((F_n2 - mu_inlp[None, :]) @ Qr) @ Qr.T).astype(np.float32)
        ev_in, _, _ = eval_erasure_rigorously(
            F_p3, F_p3_in, F_n2, F_n2_in,
            tr_m, te_m, tr_n2, te_n2, y_p3, s_p3, y_n2, s_n2, veog_p3, heog_n2, device,
            pack_vg_base, pack_hg_base, base_p3_subs, base_n2_subs,
        )
        inlp_res[str(r_k)] = ev_in
        print(
            f"  [INLP r={r_k:2d}] P3={ev_in['P3']['auroc_mean']:.4f} (p={ev_in['P3']['paired_p']:.2f}) | "
            f"VEOG (ret={ev_in['P3']['veog']['retrained_train_r2']:.3f}, froz={ev_in['P3']['veog']['frozen_base_r2']:.3f}, advLOSO={ev_in['P3']['veog']['adversarial_loso_test_r2']:.3f})",
            flush=True,
        )
        del F_p3_in, F_n2_in
        clear_gpu()

    # Fit clean probe weights for live patching (using exact same N=32 train normalization)
    mu_f = F_p3[tr_m].mean(axis=0, dtype=np.float64).astype(np.float32)
    sd_f = (F_p3[tr_m].std(axis=0, dtype=np.float64) + 1e-6).astype(np.float32)
    Xtr_p = torch.from_numpy(((F_p3[tr_m] - mu_f) / sd_f).astype(np.float32)).to(device)
    ytr_t = torch.from_numpy(y_p3[tr_m].astype(np.float32)).to(device)
    cnt = np.bincount(y_p3[tr_m], minlength=2).astype(np.float64)
    sw = torch.from_numpy(((len(ytr_t) / (2.0 * cnt))[y_p3[tr_m]]).astype(np.float32)).to(device)
    w_p3, b_p3 = _torch_exact_l2_logreg_fit(Xtr_p, ytr_t, sw, c=0.01, max_iter=100)
    w_vg, mu_vg_np, sd_vg_np, _, _ = pack_vg_base
    mu_t = torch.from_numpy(mu_f).to(device)
    sd_t = torch.from_numpy(sd_f).to(device)
    mu_vg_t = torch.from_numpy(mu_vg_np).to(device)
    sd_vg_t = torch.from_numpy(sd_vg_np).to(device)
    del F_p3, F_n2, Xtr_p, ytr_t, sw
    clear_gpu()

    # 2. Controlled Dual Causal Activation Patching (Subtracting Within-Subject Same-Class Swap Control!)
    rng = np.random.default_rng(42)
    p3_cl, p3_co, bl_cl, bl_co = [], [], [], []
    for sb in sorted(np.unique(s_p3[te_m])):
        m_sb = te_m & (s_p3 == sb)
        idx_t = np.where(m_sb & (y_p3 == 1))[0]
        idx_nt = np.where(m_sb & (y_p3 == 0))[0]
        k_p = min(20, len(idx_t), len(idx_nt))
        p3_cl.extend(rng.choice(idx_t, size=k_p, replace=False))
        p3_co.extend(rng.choice(idx_nt, size=k_p, replace=False))

        # STRICTLY Standards-only (y==0) VEOG pairs (zero P300 class contamination!)
        idx_v = np.where(m_sb & (y_p3 == 0) & np.isfinite(veog_p3))[0]
        ord_v = idx_v[np.argsort(veog_p3[idx_v])]
        k_v = min(20, len(ord_v) // 3)
        bl_co.extend(ord_v[:k_v])
        bl_cl.extend(ord_v[-k_v:])

    p3_cl, p3_co = np.asarray(p3_cl), np.asarray(p3_co)
    bl_cl, bl_co = np.asarray(bl_cl), np.asarray(bl_co)
    p3_cl_s, p3_co_s = _within_subject_circular_shift(p3_cl, s_p3), _within_subject_circular_shift(p3_co, s_p3)
    bl_cl_s, bl_co_s = _within_subject_circular_shift(bl_cl, s_p3), _within_subject_circular_shift(bl_co, s_p3)

    def _score_batch(X_in: np.ndarray, P_in: np.ndarray, w_vec: torch.Tensor, b_val: float, mu_v: torch.Tensor, sd_v: torch.Tensor, hook_spec=None) -> float:
        vals = []
        h = None
        if hook_spec is not None:
            mod, fn = hook_spec
            h = mod.register_forward_hook(fn)
        try:
            with torch.no_grad():
                for i in range(0, len(X_in), bs):
                    xb = torch.from_numpy(X_in[i : i + bs]).to(device)
                    pb = torch.from_numpy(P_in[i : i + bs]).to(device)
                    feat = extract_features_tensor(model, fam, xb, pb).float()
                    flat = (feat.reshape(xb.shape[0], -1) - mu_v) / sd_v
                    vals.append((flat.matmul(w_vec) + b_val).cpu().numpy())
        finally:
            if h is not None:
                h.remove()
        return float(np.mean(np.concatenate(vals)))

    def _dual_patch_controlled(
        c_idx: np.ndarray, x_idx: np.ndarray, cs_idx: np.ndarray, xs_idx: np.ndarray,
        w_vec: torch.Tensor, b_val: float, mu_v: torch.Tensor, sd_v: torch.Tensor, name: str
    ) -> dict[str, Any]:
        Xc, Pc = X_p3[c_idx], p_p3[c_idx]
        Xx, Px = X_p3[x_idx], p_p3[x_idx]
        Xcs, Pcs = X_p3[cs_idx], p_p3[cs_idx]
        Xxs, Pxs = X_p3[xs_idx], p_p3[xs_idx]
        sc_clean = _score_batch(Xc, Pc, w_vec, b_val, mu_v, sd_v)
        sc_corrupt = _score_batch(Xx, Px, w_vec, b_val, mu_v, sd_v)
        gap = sc_clean - sc_corrupt

        if fam == "reve":
            n_l = len(model.transformer.layers)
            layers_to_test = sorted(set(list(range(0, n_l, 2)) + [n_l - 1]))
            sub_specs = {
                "attn": lambda li: (model.transformer.layers[li][0], False),
                "mlp": lambda li: (model.transformer.layers[li][1], False),
            }
        else:
            n_l = len(model.encoder.layers)
            layers_to_test = list(range(n_l))
            # Patch FULL Criss-Cross SA output (dropout1 = concat(self_attn_s, self_attn_t)), spatial-only self_attn_s, and MLP (linear2)!
            sub_specs = {
                "attn": lambda li: (model.encoder.layers[li].dropout1, False),
                "spatial_attn": lambda li: (model.encoder.layers[li].self_attn_s, True),
                "mlp": lambda li: (model.encoder.layers[li].linear2, False),
            }

        dn_net = {k: [] for k in sub_specs}; ns_net = {k: [] for k in sub_specs}
        dn_raw = {k: [] for k in sub_specs}; ns_raw = {k: [] for k in sub_specs}
        dn_ctrl = {k: [] for k in sub_specs}; ns_ctrl = {k: [] for k in sub_specs}

        for li in layers_to_test:
            for sk, getter in sub_specs.items():
                mod, is_tuple = getter(li)
                c_cache, x_cache, cs_cache, xs_cache = [], [], [], []
                def _rec(dest):
                    def _h(_m, _i, o):
                        dest.append((o[0] if is_tuple else o).detach().cpu())
                    return _h
                _score_batch(Xc, Pc, w_vec, b_val, mu_v, sd_v, (mod, _rec(c_cache)))
                _score_batch(Xx, Px, w_vec, b_val, mu_v, sd_v, (mod, _rec(x_cache)))
                _score_batch(Xcs, Pcs, w_vec, b_val, mu_v, sd_v, (mod, _rec(cs_cache)))
                _score_batch(Xxs, Pxs, w_vec, b_val, mu_v, sd_v, (mod, _rec(xs_cache)))

                def _run_splice(X_in, P_in, cache_list) -> float:
                    ptr = [0]
                    def _sp(_m, _i, o):
                        rep = cache_list[ptr[0]].to(device)
                        ptr[0] += 1
                        return (rep, o[1]) if is_tuple else rep
                    return _score_batch(X_in, P_in, w_vec, b_val, mu_v, sd_v, (mod, _sp))

                v_dn = _run_splice(Xx, Px, c_cache)
                v_dn_c = _run_splice(Xx, Px, xs_cache)
                v_ns = _run_splice(Xc, Pc, x_cache)
                v_ns_c = _run_splice(Xc, Pc, cs_cache)

                dr = float((v_dn - sc_corrupt) / (gap + 1e-8))
                dc = float((v_dn_c - sc_corrupt) / (gap + 1e-8))
                nr = float((sc_clean - v_ns) / (gap + 1e-8))
                nc = float((sc_clean - v_ns_c) / (gap + 1e-8))
                dn_raw[sk].append(dr); dn_ctrl[sk].append(dc); dn_net[sk].append(dr - dc)
                ns_raw[sk].append(nr); ns_ctrl[sk].append(nc); ns_net[sk].append(nr - nc)

            s_str = " | ".join(f"{sk}: dn_net={dn_net[sk][-1]:+.3f}(c={dn_ctrl[sk][-1]:+.2f}), ns_net={ns_net[sk][-1]:+.3f}(c={ns_ctrl[sk][-1]:+.2f})" for sk in sub_specs)
            print(f"  [{model_key} {name:4s} L={li:02d}] {s_str}", flush=True)

        return {
            "layers": layers_to_test,
            "n_pairs": int(len(c_idx)),
            "base_clean": sc_clean,
            "base_corrupt": sc_corrupt,
            "gap": gap,
            "denoise_recovery_net": dn_net,
            "noise_disruption_net": ns_net,
            "denoise_recovery_raw": dn_raw,
            "denoise_same_class_ctrl": dn_ctrl,
            "noise_disruption_raw": ns_raw,
            "noise_same_class_ctrl": ns_ctrl,
        }

    patch_p3 = _dual_patch_controlled(p3_cl, p3_co, p3_cl_s, p3_co_s, w_p3, float(b_p3.item()), mu_t, sd_t, "P300")
    patch_vg = _dual_patch_controlled(bl_cl, bl_co, bl_cl_s, bl_co_s, w_vg, 0.0, mu_vg_t, sd_vg_t, "VEOG")

    # 3. Exact Per-Trial Attention-Sink & Spatial Entropy Audit WITHOUT Register Tokens (256 balanced trials across all 8 test subjects!)
    print(f"  --- Per-Trial Attention-Sink Audit (No Registers, 256 balanced trials across 8 test subjects) ---", flush=True)
    bal_idx = []
    for sb in sorted(np.unique(s_p3[te_m])):
        m_sb = te_m & (s_p3 == sb)
        bal_idx.extend(rng.choice(np.where(m_sb & (y_p3 == 1))[0], size=16, replace=False))
        bal_idx.extend(rng.choice(np.where(m_sb & (y_p3 == 0))[0], size=16, replace=False))
    bal_idx = np.asarray(bal_idx)
    Xa, Pa = X_p3[bal_idx], p_p3[bal_idx]

    if fam == "reve":
        n_l = len(model.transformer.layers)
        n_h = int(model.transformer.layers[0][0].heads)
        inflow_acc = np.zeros((n_l, n_h, n_ch), dtype=np.float64)
        ent_acc = np.zeros((n_l, n_h), dtype=np.float64)
        n_seen = 0
        qkv_cache: dict[int, torch.Tensor] = {}
        hks = []
        for li in range(n_l):
            def _mk_q(idx: int):
                def _h(_m, _i, o): qkv_cache[idx] = o.detach()
                return _h
            hks.append(model.transformer.layers[li][0].to_qkv.register_forward_hook(_mk_q(li)))
        with torch.no_grad():
            for i in range(0, len(Xa), bs):
                xb = torch.from_numpy(Xa[i : i + bs]).to(device)
                pb = torch.from_numpy(Pa[i : i + bs]).to(device)
                qkv_cache.clear()
                _ = extract_features_tensor(model, fam, xb, pb)
                b_cur = xb.shape[0]
                for li in range(n_l):
                    q, k, _ = qkv_cache[li].float().chunk(3, dim=-1)
                    q = q.unflatten(-1, (n_h, -1)).transpose(1, 2)
                    k = k.unflatten(-1, (n_h, -1)).transpose(1, 2)
                    attn = torch.softmax((q @ k.transpose(-2, -1)) / math.sqrt(q.shape[-1]), dim=-1)  # (B, H, 30, 30)
                    inflow_acc[li] += attn.mean(dim=2).sum(dim=0).cpu().numpy()
                    ent = -(attn * torch.log(attn.clamp_min(1e-12))).sum(dim=-1).mean(dim=2) / math.log(n_ch)
                    ent_acc[li] += ent.sum(dim=0).cpu().numpy()
                n_seen += b_cur
        for h in hks:
            h.remove()
    else:
        n_l = len(model.encoder.layers)
        n_h = int(model.encoder.layers[0].self_attn_s.num_heads)  # exact = 4 spatial heads!
        inflow_acc = np.zeros((n_l, n_h, n_ch), dtype=np.float64)
        ent_acc = np.zeros((n_l, n_h), dtype=np.float64)
        n_seen = 0
        xs_cache: dict[int, torch.Tensor] = {}
        hks = []
        for li in range(n_l):
            def _mk_s(idx: int):
                def _pre(_m, inp): xs_cache[idx] = inp[0].detach()
                return _pre
            hks.append(model.encoder.layers[li].self_attn_s.register_forward_pre_hook(_mk_s(li)))
        with torch.no_grad():
            for i in range(0, len(Xa), bs):
                xb = torch.from_numpy(Xa[i : i + bs]).to(device)
                xs_cache.clear()
                _ = extract_features_tensor(model, fam, xb, None)
                b_cur = xb.shape[0]
                for li in range(n_l):
                    xs = xs_cache[li]
                    _, aw = model.encoder.layers[li].self_attn_s(xs, xs, xs, need_weights=True, average_attn_weights=False)
                    aw = aw.float()
                    inflow_acc[li] += aw.mean(dim=2).sum(dim=0).cpu().numpy()
                    ent = -(aw * torch.log(aw.clamp_min(1e-12))).sum(dim=-1).mean(dim=2) / math.log(n_ch)
                    ent_acc[li] += ent.sum(dim=0).cpu().numpy()
                n_seen += b_cur
        for h in hks:
            h.remove()

    inflow = inflow_acc / n_seen
    ent_mat = ent_acc / n_seen
    max_ch_sink = inflow.max(axis=-1)
    top_ch_idx = inflow.argmax(axis=-1)
    global_ch_inflow = inflow.mean(axis=(0, 1))
    top_sink_heads = []
    for flat_i in np.argsort(-max_ch_sink.ravel())[:8]:
        li, hi = divmod(int(flat_i), n_h)
        top_sink_heads.append({
            "layer": li,
            "head": hi,
            "max_electrode": ch_names[int(top_ch_idx[li, hi])],
            "max_sink_mass": float(max_ch_sink[li, hi]),
            "entropy": float(ent_mat[li, hi]),
        })
    print(
        f"  [{model_key} Attention Sinks (No Registers, {n_l}x{n_h}={n_l*n_h} heads)] "
        f"mean_max={max_ch_sink.mean():.4f} (uniform={1.0/n_ch:.4f}), "
        f"max={max_ch_sink.max():.4f} ({top_sink_heads[0]['max_electrode']} @ L{top_sink_heads[0]['layer']}H{top_sink_heads[0]['head']}), "
        f"heads>0.25={(max_ch_sink>0.25).sum()}/{n_l*n_h}, heads>0.50={(max_ch_sink>0.50).sum()}/{n_l*n_h}, "
        f"per-trial entropy={ent_mat.mean():.4f}",
        flush=True,
    )

    del model
    clear_gpu()
    return {
        "n_layers": n_l,
        "n_heads": n_h,
        "ch_names": ch_names,
        "leace_and_inlp_ocular_erasure": {
            "base": base_eval,
            "oblique_mahalanobis_leace_rank2": ev_le,
            "inlp_rank_sweep": inlp_res,
        },
        "dual_patching_p3": patch_p3,
        "dual_patching_veog": patch_vg,
        "attention_sink_audit": {
            "n_trials": int(n_seen),
            "uniform_baseline": float(1.0 / n_ch),
            "mean_max_electrode_sink": float(max_ch_sink.mean()),
            "median_max_electrode_sink": float(np.median(max_ch_sink)),
            "max_single_electrode_sink": float(max_ch_sink.max()),
            "n_heads_gt_025": int((max_ch_sink > 0.25).sum()),
            "n_heads_gt_050": int((max_ch_sink > 0.50).sum()),
            "n_heads_total": int(n_l * n_h),
            "mean_spatial_entropy_pertrial": float(ent_mat.mean()),
            "global_electrode_inflow": {ch_names[i]: float(global_ch_inflow[i]) for i in range(n_ch)},
            "top_sink_heads": top_sink_heads,
            "max_ch_sink_matrix": max_ch_sink.tolist(),
            "entropy_matrix": ent_mat.tolist(),
        },
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = get_device()
    print(f"=== PILLAR 6 (V3): CROSS-MODEL MECHANISTIC GENERALIZATION ({device}) ===", flush=True)
    recs_p3 = load_erpcore_task("P3", subjects=list(range(1, 41)))
    recs_n2 = load_erpcore_task("N2pc", subjects=list(range(1, 41)))
    beh_p3 = _extract_p3_trial_behavior_and_confounds(recs_p3)
    _, heog_p3 = extract_eog_ptp_from_bids(recs_p3, task="P3", tmin=0.0, duration=1.0)
    _, heog_n2 = extract_eog_ptp_from_bids(recs_n2, task="N2pc", tmin=0.0, duration=1.0)
    veog_p3 = beh_p3["veog_ptp_uv"].astype(np.float64)

    out = {
        "version": "v3_adversarial_verified",
        "reve_large": _run_model_replication("reve_large", recs_p3, recs_n2, veog_p3, heog_p3, heog_n2, device),
        "cbramod": _run_model_replication("cbramod", recs_p3, recs_n2, veog_p3, heog_p3, heog_n2, device),
    }
    fp = OUT_DIR / "pillar6_cross_model_replication.json"
    fp.write_text(json.dumps(out, indent=2))
    print(f"\nSAVED PILLAR 6 (V3) -> {fp}", flush=True)


if __name__ == "__main__":
    main()
