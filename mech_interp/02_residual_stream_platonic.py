"""Pillar 2 (V3 Adversarially Verified): Residual Stream Probe Lens, Cross-Task Biometrics & Debiased Platonic CKA.

Fixes every adversarial finding on Pillar 2:
  - C5: Exact Song et al. (2007) / Murphy et al. (ICML 2024) debiased HSIC_1 Linear CKA (eliminates p>>n noise inflation).
  - C6: Uses `build_fm_model_safe` preserving GroupNorm=1.0 & Kaiming Conv1d scales on `ub_base_rand` / `reve_large_rand`.
  - M3: Leak-free inner GroupKFold(3) GPU RidgeCV for VEOG & Pz R^2 (eliminates fixed-alpha dimensionality bias across models);
        8 non-dipole-canceling anatomical scalp regions; [0.0, 1.0] s time-aligned Canonical MVPA for CKA;
        post-RMSNorm final layer (L=12) on UB matching Pillars 3-5.
  - M4: Cross-task Subject ID transfer control (train on P3 run -> test on separate N2pc run of same 40 participants!)
        separating true participant neurophysiology from single-run impedance/drift fingerprinting.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from benchmark.baselines import evaluate_feature_matrix, extract_erpcore_human_epochs
from benchmark.eeg_data import load_erpcore_task
from benchmark.foundation_models import (
    FM_SPECS,
    _preprocess_recording_for_spec,
    _resolve_reve_positions,
    get_device,
)
from benchmark.run_psychophysiology_expansion import _extract_p3_trial_behavior_and_confounds
from mech_interp._mi_utils import (
    build_fm_model_safe,
    clear_gpu,
    debiased_linear_cka,
    extract_features_tensor,
    gpu_ridge_cv_r2,
    gpu_ridge_fit_predict,
)

OUT_DIR = Path(os.environ.get("MI_RESULTS_DIR", str(ROOT / "mech_interp" / "results")))


def _participation_ratio(X: np.ndarray) -> float:
    Xc = X.astype(np.float64) - X.mean(axis=0, keepdims=True)
    s = np.linalg.svd(Xc, compute_uv=False)
    ev = s ** 2
    return float((np.sum(ev) ** 2) / (np.sum(ev ** 2) + 1e-15))


def _subject_id_within_task(X: np.ndarray, subs: np.ndarray, device: torch.device) -> float:
    """5-fold stratified 40-way participant ID accuracy within P3."""
    u_subs, y_sub = np.unique(subs, return_inverse=True)
    n_cls = len(u_subs)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    preds = np.zeros(len(y_sub), dtype=np.int64)
    for tr, te in skf.split(X, y_sub):
        Y_oh = np.eye(n_cls, dtype=np.float32)[y_sub[tr]]
        scores = gpu_ridge_fit_predict(X[tr], Y_oh, X[te], alpha=50.0, device=device)
        preds[te] = np.argmax(scores, axis=1)
    return float(accuracy_score(y_sub, preds))


def _subject_id_cross_task(
    X_p3: np.ndarray,
    s_p3: np.ndarray,
    X_n2: np.ndarray,
    s_n2: np.ndarray,
    device: torch.device,
) -> float:
    """Strict cross-recording-run 40-way participant ID transfer: train on P3 run -> test on separate N2pc run!"""
    u_subs = np.unique(s_p3)
    sub_to_i = {sb: i for i, sb in enumerate(u_subs)}
    y_tr = np.array([sub_to_i[sb] for sb in s_p3], dtype=np.int64)
    keep_te = np.isin(s_n2, u_subs)
    y_te = np.array([sub_to_i[sb] for sb in s_n2[keep_te]], dtype=np.int64)
    Y_oh = np.eye(len(u_subs), dtype=np.float32)[y_tr]
    scores = gpu_ridge_fit_predict(X_p3, Y_oh, X_n2[keep_te], alpha=200.0, device=device)
    return float(accuracy_score(y_te, np.argmax(scores, axis=1)))


def _build_8_anatomical_regions(ch_names: list[str]) -> list[list[int]]:
    """8 non-dipole-canceling anatomical scalp regions preserving anterior-posterior & left-right polarity."""
    regs = [
        ["Fp1", "F3", "F7", "FC3", "FC5", "AF3"],       # Left Frontal
        ["Fp2", "F4", "F8", "FC4", "FC6", "AF4"],       # Right Frontal
        ["Fz", "FCz"],                                   # Frontal Midline (ERN / Frontal P3a)
        ["C3", "C5", "CP3", "CP5", "T7", "TP7"],        # Left Central-Motor
        ["C4", "C6", "CP4", "CP6", "T8", "TP8"],        # Right Central-Motor
        ["Cz", "CPz", "Pz"],                             # Centro-Parietal Midline (Canonical P3b)
        ["P3", "P7", "P9", "PO3", "PO7", "O1"],         # Left Occipito-Parietal
        ["P4", "P8", "P10", "PO4", "PO8", "O2", "Oz"],  # Right/Mid Occipito-Parietal
    ]
    up = {c.upper(): i for i, c in enumerate(ch_names)}
    out_r = []
    for r in regs:
        idxs = [up[c.upper()] for c in r if c.upper() in up]
        if idxs:
            out_r.append(idxs)
    return out_r


def _extract_aligned_mvpa_0_1s(recs: list) -> np.ndarray:
    """Extract [0.0, 1.0] s time-aligned canonical MVPA waveforms (downsampled to 50 Hz -> 30 x 50 = 1500D) for CKA."""
    chunks = []
    for rec in recs:
        raw = rec.raw_eeg.copy()
        raw.filter(0.1, 30.0, verbose=False)
        raw.resample(50.0, verbose=False)
        data = raw.get_data() * 1e6
        sf = float(raw.info["sfreq"])
        n_samp = int(round(1.0 * sf))
        ep_l = []
        for t_ev in rec.event_times_s:
            s0 = max(0, int(round(float(t_ev) * sf)))
            seg = data[:, s0 : s0 + n_samp]
            if seg.shape[1] < n_samp:
                seg = np.pad(seg, ((0, 0), (0, n_samp - seg.shape[1])), mode="edge")
            ep_l.append(seg)
        chunks.append(np.asarray(ep_l, dtype=np.float32))
    return np.concatenate(chunks, 0).reshape(-1, len(recs[0].ch_names) * 50)


def _extract_layer_trajectories(
    recs_p3: list,
    recs_n2: list,
    model_key: str,
    device: torch.device,
    batch_size: int = 64,
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    spec = FM_SPECS[model_key]
    fam = spec["family"]
    ch_names = list(recs_p3[0].ch_names)
    reg_groups = _build_8_anatomical_regions(ch_names)

    def _prep_recs(recs_in: list):
        Xl, yl, sl, pl = [], [], [], []
        for r in recs_in:
            Xs, ys, _ = _preprocess_recording_for_spec(r, spec, tmin=0.0, duration=1.0)
            ps = _resolve_reve_positions(r.ch_names, r.mni_pos) if fam == "reve" else r.mni_pos.astype(np.float32)
            Xl.append(Xs); yl.append(ys)
            sl.append(np.full(len(ys), r.subject_id, dtype=object))
            pl.append(np.repeat(ps[None, :, :], len(ys), axis=0))
        return np.concatenate(Xl, 0), np.concatenate(yl, 0), np.concatenate(sl, 0), np.concatenate(pl, 0)

    X_all, y_all, s_all, pos_all = _prep_recs(recs_p3)
    X_n2, _, s_n2, pos_n2 = _prep_recs(recs_n2)
    n_trials, n_ch, n_t = X_all.shape

    model, _ = build_fm_model_safe(model_key, n_chans=n_ch, n_times=n_t, device=device)
    model.eval()

    captured: dict[int, torch.Tensor] = {}
    hooks = []

    if fam == "ub":
        n_layers = len(model.model.encoder.layers)
        def _pre0(_m, inp):
            captured[0] = inp[0].detach()
        hooks.append(model.model.encoder.layers["0"].register_forward_pre_hook(_pre0))
        for li in range(n_layers):
            def _mk(idx: int):
                def _h(_m, _i, o):
                    captured[idx] = o.detach()
                return _h
            hooks.append(model.model.encoder.layers[str(li)].register_forward_hook(_mk(li + 1)))
        # Capture post-RMSNorm output at final layer L=12 to match Pillars 3-5 identically!
        if hasattr(model.model.encoder, "norm") and model.model.encoder.norm is not None:
            def _h_norm(_m, _i, o):
                captured[n_layers] = o.detach()
            hooks.append(model.model.encoder.norm.register_forward_hook(_h_norm))
    elif fam == "reve":
        n_layers = len(model.transformer.layers)
        def _pre0(_m, inp):
            captured[0] = inp[0].detach()
        hooks.append(model.transformer.layers[0][0].register_forward_pre_hook(_pre0))
        for li in range(n_layers):
            def _mk(idx: int):
                def _h(_m, _i, o):
                    captured[idx] = (_i[0] + o).detach()
                return _h
            hooks.append(model.transformer.layers[li][1].register_forward_hook(_mk(li + 1)))
    elif fam == "cbramod":
        n_layers = len(model.encoder.layers)
        def _pre0(_m, inp):
            captured[0] = inp[0].detach()
        hooks.append(model.encoder.layers[0].register_forward_pre_hook(_pre0))
        for li in range(n_layers):
            def _mk(idx: int):
                def _h(_m, _i, o):
                    captured[idx] = o.detach()
                return _h
            hooks.append(model.encoder.layers[li].register_forward_hook(_mk(li + 1)))
    else:
        raise ValueError(fam)

    mean_chunks: dict[int, list[np.ndarray]] = {li: [] for li in range(n_layers + 1)}
    dip_chunks: dict[int, list[np.ndarray]] = {li: [] for li in range(n_layers + 1)}

    with torch.no_grad():
        for i in range(0, n_trials, batch_size):
            xb = torch.from_numpy(X_all[i : i + batch_size]).to(device)
            pb = torch.from_numpy(pos_all[i : i + batch_size]).to(device)
            bs = xb.shape[0]
            captured.clear()
            _ = extract_features_tensor(model, fam, xb, pb)
            n_p = int(np.ceil(n_t / 100.0)) if fam == "ub" else 1

            for li in range(n_layers + 1):
                t_raw = captured[li].float()
                if fam == "ub":
                    t_seq = t_raw.reshape(bs, -1, t_raw.shape[-1])
                    t4 = t_seq[:, : n_ch * n_p, :].reshape(bs, n_ch, n_p, -1)
                else:
                    t4 = t_raw.reshape(bs, n_ch, n_p, -1)
                mean_chunks[li].append(t4.mean(dim=(1, 2)).cpu().numpy().astype(np.float32))
                reg_vecs = [t4[:, r_idx, :, :].mean(dim=1) for r_idx in reg_groups]
                dip_chunks[li].append(torch.cat(reg_vecs, dim=1).reshape(bs, -1).cpu().numpy().astype(np.float32))

    for h in hooks:
        h.remove()

    # Extract final-layer mean embeddings on separate N2pc recording run for cross-task Subject ID control!
    n2_mean_chunks: list[np.ndarray] = []
    with torch.no_grad():
        for i in range(0, len(X_n2), batch_size):
            xb = torch.from_numpy(X_n2[i : i + batch_size]).to(device)
            pb = torch.from_numpy(pos_n2[i : i + batch_size]).to(device)
            bs = xb.shape[0]
            feat = extract_features_tensor(model, fam, xb, pb).float()
            n_p = int(np.ceil(n_t / 100.0)) if fam == "ub" else 1
            t4 = feat.reshape(bs, n_ch, n_p, -1)
            n2_mean_chunks.append(t4.mean(dim=(1, 2)).cpu().numpy().astype(np.float32))

    del model
    clear_gpu()

    mean_out = {li: np.concatenate(mean_chunks[li], 0) for li in range(n_layers + 1)}
    dip_out = {li: np.concatenate(dip_chunks[li], 0) for li in range(n_layers + 1)}
    n2_mean_fin = np.concatenate(n2_mean_chunks, 0)
    return mean_out, dip_out, y_all, s_all, n2_mean_fin, s_n2


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = get_device()
    print(f"=== PILLAR 2 (V3): RESIDUAL STREAM, CROSS-TASK BIOMETRICS & DEBIASED CKA ({device}) ===", flush=True)

    recs_p3 = load_erpcore_task("P3", subjects=list(range(1, 41)))
    recs_n2 = load_erpcore_task("N2pc", subjects=list(range(1, 41)))
    hdata = extract_erpcore_human_epochs(recs_p3, "P3")
    beh = _extract_p3_trial_behavior_and_confounds(recs_p3)
    y_ref = hdata["y"]
    s_ref = hdata["subject_ids"]
    pz_scalar = hdata["scalar"].ravel().astype(np.float64)
    veog_ptp = beh["veog_ptp_uv"].astype(np.float64)
    rt_ms = beh["rt_ms"].astype(np.float64)

    rt_mask = np.zeros(len(y_ref), dtype=bool)
    rt_lab = np.zeros(len(y_ref), dtype=np.int64)
    for sb in np.unique(s_ref):
        idx = np.where((s_ref == sb) & (y_ref == 1) & np.isfinite(rt_ms))[0]
        if len(idx) < 18:
            continue
        q33, q67 = np.percentile(rt_ms[idx], [33.3, 66.7])
        rt_mask[idx[rt_ms[idx] <= q33]] = True; rt_lab[idx[rt_ms[idx] <= q33]] = 0
        rt_mask[idx[rt_ms[idx] >= q67]] = True; rt_lab[idx[rt_ms[idx] >= q67]] = 1

    rng = np.random.default_rng(42)
    cka_idx = rng.choice(len(y_ref), size=min(2000, len(y_ref)), replace=False)

    # Strictly [0.0, 1.0] s time-aligned canonical MVPA waveforms for fair CKA comparison!
    mvpa_0_1s = _extract_aligned_mvpa_0_1s(recs_p3)
    out: dict[str, Any] = {
        "version": "v3_adversarial_verified",
        "n_subjects": 40,
        "n_trials": int(len(y_ref)),
        "cka_method": "debiased_hsic1_song2007_murphy2024",
        "trajectories": {},
        "cross_task_subject_id_p3_to_n2pc": {},
        "platonic_cka": {},
    }
    cka_bank: dict[str, np.ndarray] = {"Canonical_MVPA": mvpa_0_1s[cka_idx]}

    for mkey in ["ub_base", "ub_base_rand", "reve_large", "reve_large_rand", "cbramod"]:
        print(f"\n--- Extracting & Probing Layer Trajectory: {mkey} ---", flush=True)
        bs = 64 if "reve" not in mkey else 32
        mean_d, dip_d, ym, sm, n2_mean_fin, s_n2 = _extract_layer_trajectories(
            recs_p3, recs_n2, mkey, device=device, batch_size=bs
        )
        assert len(ym) == len(y_ref)
        n_l = max(mean_d.keys())
        eval_layers = list(range(n_l + 1)) if n_l <= 14 else sorted(set(list(range(0, n_l + 1, 2)) + [n_l]))
        traj_rows = []
        for li in eval_layers:
            X_dip = dip_d[li]
            X_mean = mean_d[li]
            p3_auc = evaluate_feature_matrix(X_dip, ym, sm, mode="cross_subject")["auroc_mean"]
            veog_r2, veog_a = gpu_ridge_cv_r2(X_dip, veog_ptp, sm, device=device)
            pz_r2, pz_a = gpu_ridge_cv_r2(X_dip, pz_scalar, sm, device=device)
            rt_auc = evaluate_feature_matrix(X_dip[rt_mask], rt_lab[rt_mask], sm[rt_mask], mode="cross_subject")["auroc_mean"]
            sub_acc = _subject_id_within_task(X_mean, sm, device=device)
            pr_mean = _participation_ratio(X_mean[cka_idx])
            pr_dip = _participation_ratio(X_dip[cka_idx])
            row = {
                "layer": li,
                "depth_frac": float(li / max(n_l, 1)),
                "p3_cross_auroc": p3_auc,
                "veog_blink_r2": veog_r2,
                "veog_ridge_alpha": veog_a,
                "pz_erp_r2": pz_r2,
                "pz_ridge_alpha": pz_a,
                "rt_fast_slow_auroc": rt_auc,
                "subject_id_40way_acc": sub_acc,
                "pr_mean_tokens": pr_mean,
                "pr_dipolar_tokens": pr_dip,
            }
            traj_rows.append(row)
            print(
                f"  [{mkey:15s} L={li:02d}/{n_l:02d}] P3={p3_auc:.4f} | VEOG_R2={veog_r2:.3f}(a={veog_a:.0f}) | "
                f"Pz_R2={pz_r2:.3f}(a={pz_a:.0f}) | RT={rt_auc:.3f} | SubID={sub_acc:.3f} | PR={pr_mean:.1f}",
                flush=True,
            )

        # Cross-task Subject ID transfer (P3 run -> separate N2pc run!)
        xt_acc = _subject_id_cross_task(mean_d[n_l], sm, n2_mean_fin, s_n2, device=device)
        out["cross_task_subject_id_p3_to_n2pc"][mkey] = xt_acc
        print(f"  [{mkey:15s}] Cross-Task 40-Way Subject ID (P3 -> N2pc): {xt_acc:.4f} (within-P3: {traj_rows[-1]['subject_id_40way_acc']:.4f})", flush=True)

        out["trajectories"][mkey] = traj_rows
        mid_l = eval_layers[len(eval_layers) // 2]
        cka_bank[f"{mkey}_L00"] = dip_d[0][cka_idx]
        cka_bank[f"{mkey}_Lmid"] = dip_d[mid_l][cka_idx]
        cka_bank[f"{mkey}_Lfin"] = dip_d[n_l][cka_idx]

        if mkey in ("ub_base", "reve_large"):
            out[f"self_layer_cka_{mkey}"] = {
                "layers": eval_layers,
                "matrix": [[debiased_linear_cka(dip_d[a][cka_idx], dip_d[b][cka_idx]) for b in eval_layers] for a in eval_layers],
            }
        del mean_d, dip_d, n2_mean_fin
        clear_gpu()

    keys = list(cka_bank.keys())
    cka_mat = [[debiased_linear_cka(cka_bank[k1], cka_bank[k2]) for k2 in keys] for k1 in keys]
    out["platonic_cka"] = {"keys": keys, "matrix": cka_mat}
    print("\n--- Debiased Platonic Linear CKA (Final Layers vs Canonical MVPA) ---", flush=True)
    for ki, k in enumerate(keys):
        if k.endswith("_Lfin") or k == "Canonical_MVPA":
            print(f"  {k:22s}: vs MVPA={cka_mat[ki][0]:.3f} | vs UB_fin={cka_mat[ki][keys.index('ub_base_Lfin')]:.3f}", flush=True)

    fp = OUT_DIR / "pillar2_residual_stream_platonic.json"
    fp.write_text(json.dumps(out, indent=2))
    print(f"\nSAVED PILLAR 2 (V3) -> {fp}", flush=True)


if __name__ == "__main__":
    main()
