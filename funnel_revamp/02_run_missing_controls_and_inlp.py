"""Run all missing empirical controls and mathematical fixes identified by the
adversarial critical review (C3, R5, R7), saving verified results to
funnel_revamp/results/funnel_controls_and_inlp_v2.json (without mutating paper/ or mech_interp/).

Executes:
  1. Complete 5-Model Triplet Controls (R5):
     - 3-seed (12345, 12346, 12347) norm-audited Random-Initialization floor (measuring pre-encoder
       stem & final token L2 norms, accounting for LayerNorm sqrt(D) output scaling, cross-subject &
       within-subject AUROC, and paired pretraining lift)
       for CBraMod (4.9M) and LaBraM (5.8M) across all N = 40 participants on P3 and N2pc.
     - Per-trial shared-phase Fourier Phase-Scrambled surrogates (S6) for CBraMod and LaBraM across
       all N = 40 participants on P3 (and N2pc).
  2. Mathematically Fixed Standardized Iterative Nullspace Projection (INLP, r = 2, 8, 16, 32)
     + Exact Centered Oblique Mahalanobis LEACE (r = 2) (C3):
     - Standardizes residual features at every INLP iteration, fits Ridge (alpha = 5000.0 matching
       eval_erasure_rigorously Probe 1), maps functional linear direction w_eff = w_std / sd_cur back
       to raw feature space, Gram-Schmidt orthonormalizes into Q, and applies true Euclidean orthogonal
       projection P = I - Q Q^T across Universal-Brain (768-D), REVE-Large (1280-D), and CBraMod (200-D)
       on N = 32 train -> N = 8 strictly unseen test participants (P3 VEOG & zero-shot N2pc HEOG).
  3. Exact Between-Subject (N = 8) & Between-Pair (N = 160) Uncertainty Intervals (+/- SEM) for
     Swap-Controlled Causal Activation Patching Inside Universal-Brain (Blocks 1..12, P300 & VEOG) (R7).
"""

from __future__ import annotations

import gc
import json
import os
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import mne
import numpy as np
import torch
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from benchmark.baselines import _torch_exact_l2_logreg_fit, evaluate_feature_matrix
from benchmark.eeg_data import (
    ERP_CORE_CANONICAL,
    NEURALBENCH_TEST_SUBJECTS,
    SubjectRecording,
    load_erpcore_task,
)
from benchmark.foundation_models import (
    FM_SPECS,
    LABRAM_CHANNEL_ORDER,
    _build_fm_model,
    _preprocess_recording_for_spec,
    _resolve_reve_positions,
    extract_fm_features,
    get_device,
)
from benchmark.run_psychophysiology_expansion import (
    _extract_p3_trial_behavior_and_confounds,
    paired_full_stats,
)
from mech_interp._mi_utils import (
    _fit_ridge_weight_vec,
    apply_leace_operator,
    clear_gpu,
    eval_erasure_rigorously,
    extract_eog_ptp_from_bids,
    extract_features_tensor,
    fit_true_mahalanobis_leace_projector,
)

mne.set_log_level("ERROR")
OUT_DIR = ROOT / "funnel_revamp" / "results"

# Register norm-preserving random-init variants for CBraMod and LaBraM cleanly at runtime
FM_SPECS["cbramod_rand"] = {
    "family": "cbramod",
    "random_init": True,
    "sfreq": 200.0,
    "l_freq": 0.3,
    "h_freq": 75.0,
    "notch": [50.0, 60.0],
    "scaler": "scale_100uv",
    "clamp": None,
}
FM_SPECS["labram_rand"] = {
    "family": "labram",
    "random_init": True,
    "sfreq": 200.0,
    "l_freq": 0.1,
    "h_freq": 75.0,
    "notch": [50.0],
    "scaler": "scale_100uv",
    "clamp": None,
}


def _phase_scramble_recs(recs: list[SubjectRecording], task: str, seed: int = 12345) -> list[SubjectRecording]:
    """Exact per-trial shared-phase Fourier scrambling preserving PSD and cross-channel coherence."""
    rng = np.random.default_rng(seed)
    cfg = ERP_CORE_CANONICAL[task]
    out: list[SubjectRecording] = []
    for r in recs:
        raw = r.raw_eeg.copy()
        sf = float(raw.info["sfreq"])
        S = raw.get_data().copy()
        t0_rel = min(cfg["tmin"], cfg["fm_tmin"])
        t1_rel = max(cfg["tmax"], cfg["fm_tmin"] + cfg["fm_duration"])
        n_win = int(round((t1_rel - t0_rel) * sf))
        for t_ev in r.event_times_s:
            i0 = int(round((t_ev + t0_rel) * sf))
            i1 = i0 + n_win
            if i0 < 0 or i1 > S.shape[1]:
                continue
            seg = S[:, i0:i1]
            F = np.fft.rfft(seg, axis=-1)
            rand_phi = rng.uniform(0.0, 2.0 * np.pi, size=(1, F.shape[1]))
            rand_phi[0, 0] = 0.0
            if n_win % 2 == 0:
                rand_phi[0, -1] = 0.0
            S[:, i0:i1] = np.fft.irfft(F * np.exp(1j * rand_phi), n=n_win, axis=-1)
        raw_scr = mne.io.RawArray(S, raw.info.copy(), verbose=False)
        raw_scr.set_montage(r.raw_eeg.get_montage(), verbose=False)
        out.append(
            SubjectRecording(
                subject_id=r.subject_id,
                subject_num=r.subject_num,
                raw_eeg=raw_scr,
                event_times_s=r.event_times_s.copy(),
                labels=r.labels.copy(),
                ch_names=list(r.ch_names),
                mni_pos=r.mni_pos.copy(),
                blink_flags=r.blink_flags,
                meta=dict(r.meta),
            )
        )
    return out


def _measure_cbramod_labram_norms(
    model_key: str,
    X_sample: np.ndarray,
    ch_names: list[str],
    seed: int = 12345,
) -> dict[str, float]:
    device = get_device()
    spec = FM_SPECS[model_key]
    fam = spec["family"]
    xs = X_sample[:32].copy()
    labram_chs = None
    if fam == "labram":
        vocab = set(LABRAM_CHANNEL_ORDER)
        keep_idx = [i for i, c in enumerate(ch_names) if c.upper() in vocab]
        labram_chs = [ch_names[i].upper() for i in keep_idx]
        xs = xs[:, keep_idx, :]

    model, _ = _build_fm_model(model_key, n_chans=xs.shape[1], n_times=xs.shape[2], device=device, random_seed=seed)
    xb = torch.from_numpy(xs).to(device)
    stem_norms: list[float] = []
    hooks = []
    for name, mod in model.named_modules():
        if (("encoder.layers.0" in name) or ("blocks.0" in name)) and not hooks:
            def _h_pre(_m, inp):
                if inp and isinstance(inp[0], torch.Tensor):
                    stem_norms.append(float(inp[0].detach().float().norm(dim=-1).mean().item()))
            hooks.append(mod.register_forward_pre_hook(_h_pre))

    with torch.no_grad():
        if fam == "labram":
            out_t = model(xb, ch_names=labram_chs, return_features=True)["tokens"]
        else:
            out_t = model(xb, return_features=True)["features"]
        enc_norm = float(out_t.detach().float().norm(dim=-1).mean().item())

    for h in hooks:
        h.remove()
    del model
    clear_gpu()
    return {
        "pre_encoder_stem_l2_norm": stem_norms[0] if stem_norms else float("nan"),
        "final_encoder_token_l2_norm": enc_norm,
    }


def run_cbramod_labram_controls(recs_p3: list[SubjectRecording], recs_n2: list[SubjectRecording]) -> dict[str, Any]:
    print("\n=== [Part 1/3] Running Complete 3-Seed Random-Init & Fourier Phase-Scrambling for CBraMod & LaBraM (N=40) ===", flush=True)
    out: dict[str, Any] = {"random_init_40sub": {}, "phase_scrambled_40sub": {}}

    for task, recs in [("P3", recs_p3), ("N2pc", recs_n2)]:
        cfg = ERP_CORE_CANONICAL[task]
        out["random_init_40sub"][task] = {}
        out["phase_scrambled_40sub"][task] = {}
        scr_recs = _phase_scramble_recs(recs, task, seed=12345)

        for pre_k, rnd_k in [("cbramod", "cbramod_rand"), ("labram", "labram_rand")]:
            Xs0, _, _ = _preprocess_recording_for_spec(recs[0], FM_SPECS[pre_k], tmin=cfg["fm_tmin"], duration=cfg["fm_duration"])
            pre_norms = _measure_cbramod_labram_norms(pre_k, Xs0, recs[0].ch_names, seed=12345)
            rnd_norms = _measure_cbramod_labram_norms(rnd_k, Xs0, recs[0].ch_names, seed=12345)

            fr_pre = extract_fm_features(recs, pre_k, tmin=cfg["fm_tmin"], duration=cfg["fm_duration"], batch_size=64)
            rc_pre = evaluate_feature_matrix(fr_pre["X_struct"], fr_pre["y"], fr_pre["subject_ids"], mode="cross_subject")
            rw_pre = evaluate_feature_matrix(fr_pre["X_struct"], fr_pre["y"], fr_pre["subject_ids"], mode="within_subject")
            del fr_pre
            clear_gpu()

            seed_cross, seed_within = [], []
            seed_per_sub: dict[str, dict[str, float]] = {}
            for sd in [12345, 12346, 12347]:
                fr_r = extract_fm_features(recs, rnd_k, tmin=cfg["fm_tmin"], duration=cfg["fm_duration"], batch_size=64, random_seed=sd)
                rc_r = evaluate_feature_matrix(fr_r["X_struct"], fr_r["y"], fr_r["subject_ids"], mode="cross_subject")
                rw_r = evaluate_feature_matrix(fr_r["X_struct"], fr_r["y"], fr_r["subject_ids"], mode="within_subject")
                seed_cross.append(float(rc_r["auroc_mean"]))
                seed_within.append(float(rw_r["auroc_mean"]))
                seed_per_sub[str(sd)] = rc_r["per_subject_auroc"]
                del fr_r
                clear_gpu()

            avg_rnd_sub = {
                sb: float(np.mean([seed_per_sub[str(sd)][sb] for sd in [12345, 12346, 12347]]))
                for sb in rc_pre["per_subject_auroc"]
            }
            st_lift = paired_full_stats(rc_pre["per_subject_auroc"], avg_rnd_sub)
            out["random_init_40sub"][task][pre_k] = {
                "pretrained_norms": pre_norms,
                "random_init_safe_norms_seed12345": rnd_norms,
                "pretrained_cross_auroc": float(rc_pre["auroc_mean"]),
                "pretrained_within_auroc": float(rw_pre["auroc_mean"]),
                "random_cross_seeds": seed_cross,
                "random_cross_mean": float(np.mean(seed_cross)),
                "random_cross_sd": float(np.std(seed_cross, ddof=1)),
                "random_within_seeds": seed_within,
                "random_within_mean": float(np.mean(seed_within)),
                "random_within_sd": float(np.std(seed_within, ddof=1)),
                "random_avg_per_subject_auroc": avg_rnd_sub,
                "pretraining_lift_cross_stats": st_lift,
            }
            print(
                f"  [Random-Init {task:4s} {pre_k:8s}] Pre={rc_pre['auroc_mean']:.4f} (enc_norm={pre_norms['final_encoder_token_l2_norm']:.2f}) | "
                f"Rnd={np.mean(seed_cross):.4f}±{np.std(seed_cross, ddof=1):.4f} (enc_norm={rnd_norms['final_encoder_token_l2_norm']:.2f}) | "
                f"Lift={st_lift['diff_mean']:+.4f} (p={st_lift['p_t']:.4g})",
                flush=True,
            )

            # Phase-scrambled surrogate (S6)
            fr_scr = extract_fm_features(scr_recs, pre_k, tmin=cfg["fm_tmin"], duration=cfg["fm_duration"], batch_size=64)
            rc_scr = evaluate_feature_matrix(fr_scr["X_struct"], fr_scr["y"], fr_scr["subject_ids"], mode="cross_subject")
            out["phase_scrambled_40sub"][task][pre_k] = {
                "auroc_mean": float(rc_scr["auroc_mean"]),
                "auroc_std": float(rc_scr["auroc_std"]),
                "per_subject_auroc": rc_scr["per_subject_auroc"],
            }
            del fr_scr
            clear_gpu()
            print(f"  [Phase-Scrambled {task:4s} {pre_k:8s}] Cross40={rc_scr['auroc_mean']:.4f}", flush=True)

    return out


def fit_inlp_ocular_basis_standardized(
    F_tr: np.ndarray,
    veog_tr: np.ndarray,
    heog_tr: np.ndarray,
    n_iters: int,
    device: torch.device,
    ridge_alpha: float = 5000.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Mathematically exact Standardized Iterative Nullspace Projection (Ravfogel et al., 2020).

    At each iteration:
      1. Standardizes the current residual X_work (mu_cur, sd_cur) to match Probe 1 standardization.
      2. Fits standardized Ridge predictors w_std for VEOG and HEOG (alpha = ridge_alpha).
      3. Maps w_std to raw-space effective linear functionals w_eff = w_std / sd_cur so that
         projecting (f - mu_x) orthogonal to q = w_eff / ||w_eff|| zeros w_std^T ((f - mu_x)/sd_cur) EXACTLY!
      4. Orthonormalizes q against basis_vecs via double-pass Modified Gram-Schmidt and updates X_work.
    """
    mu_x = F_tr.mean(axis=0, dtype=np.float64)
    v_ok = np.isfinite(veog_tr) & np.isfinite(heog_tr)
    X_work = torch.from_numpy((F_tr[v_ok] - mu_x).astype(np.float32)).to(device)
    yv = torch.from_numpy(((veog_tr[v_ok] - veog_tr[v_ok].mean()) / (veog_tr[v_ok].std() + 1e-6)).astype(np.float32)).to(device)
    yh = torch.from_numpy(((heog_tr[v_ok] - heog_tr[v_ok].mean()) / (heog_tr[v_ok].std() + 1e-6)).astype(np.float32)).to(device)

    basis_vecs: list[torch.Tensor] = []
    for _ in range(n_iters):
        mu_c = X_work.mean(dim=0, keepdim=True)
        sd_c = X_work.std(dim=0, unbiased=False, keepdim=True).add_(1e-6)
        X_std = (X_work - mu_c) / sd_c
        wv_std = _fit_ridge_weight_vec(X_std, yv, alpha=ridge_alpha)
        wh_std = _fit_ridge_weight_vec(X_std, yh, alpha=ridge_alpha)
        sd_1d = sd_c.squeeze(0)
        del X_std, mu_c, sd_c
        for w_std in (wv_std, wh_std):
            w_cand = w_std / sd_1d
            # Double-pass Modified Gram-Schmidt for float32 numerical orthogonality
            for _pass in range(2):
                for q in basis_vecs:
                    w_cand = w_cand - torch.dot(w_cand, q) * q
            nrm = w_cand.norm()
            if nrm > 1e-8:
                q_new = w_cand / nrm
                basis_vecs.append(q_new)
                X_work = X_work - (X_work @ q_new).unsqueeze(1) * q_new.unsqueeze(0)

    Q = torch.stack(basis_vecs, dim=1)
    del X_work, yv, yh
    clear_gpu()
    return mu_x.astype(np.float32), Q.cpu().numpy().astype(np.float32)


def run_standardized_ocular_erasure(
    recs_p3: list[SubjectRecording],
    recs_n2: list[SubjectRecording],
) -> dict[str, Any]:
    print("\n=== [Part 2/3] Running Standardized INLP (r=2..32) + Oblique LEACE (r=2) Across UB, REVE-Large, CBraMod ===", flush=True)
    device = get_device()
    veog_p3, heog_p3 = extract_eog_ptp_from_bids(recs_p3, "P3", tmin=0.0, duration=1.0)
    _, heog_n2 = extract_eog_ptp_from_bids(recs_n2, "N2pc", tmin=0.0, duration=1.0)
    test_names = {f"sub-{n:03d}" for n in NEURALBENCH_TEST_SUBJECTS}

    out: dict[str, Any] = {}
    for model_key in ["ub_base", "reve_large", "cbramod"]:
        spec = FM_SPECS[model_key]
        fam = spec["family"]

        def _prep_all(recs_in: list[SubjectRecording]):
            Xl, yl, sl, pl = [], [], [], []
            for r in recs_in:
                Xs, ys, _ = _preprocess_recording_for_spec(r, spec, tmin=0.0, duration=1.0)
                ps = _resolve_reve_positions(r.ch_names, r.mni_pos) if fam == "reve" else r.mni_pos.astype(np.float32)
                Xl.append(Xs)
                yl.append(ys)
                sl.append(np.full(len(ys), r.subject_id, dtype=object))
                pl.append(np.repeat(ps[None, :, :], len(ys), axis=0))
            return (
                np.concatenate(Xl, 0).astype(np.float32),
                np.concatenate(yl, 0).astype(np.int64),
                np.concatenate(sl, 0),
                np.concatenate(pl, 0).astype(np.float32),
            )

        X_p3, y_p3, s_p3, p_p3 = _prep_all(recs_p3)
        X_n2, y_n2, s_n2, p_n2 = _prep_all(recs_n2)
        te_m = np.isin(s_p3, list(test_names))
        tr_m = ~te_m
        te_n2 = np.isin(s_n2, list(test_names))
        tr_n2 = ~te_n2

        model, _ = _build_fm_model(model_key, n_chans=X_p3.shape[1], n_times=X_p3.shape[2], device=device)
        model.eval()
        bs = 32 if fam == "reve" else 64

        def _ext(X_arr: np.ndarray, P_arr: np.ndarray) -> np.ndarray:
            chunks = []
            with torch.no_grad():
                for i in range(0, len(X_arr), bs):
                    xb = torch.from_numpy(X_arr[i : i + bs]).to(device)
                    pb = torch.from_numpy(P_arr[i : i + bs]).to(device)
                    feat = extract_features_tensor(model, fam, xb, pb).float()
                    chunks.append(feat.reshape(xb.shape[0], -1).cpu().numpy().astype(np.float32))
            return np.concatenate(chunks, 0)

        F_p3 = _ext(X_p3, p_p3)
        F_n2 = _ext(X_n2, p_n2)
        del model, X_p3, p_p3, X_n2, p_n2
        gc.collect()
        clear_gpu()

        base_ev, pack_vg, pack_hg = eval_erasure_rigorously(
            F_p3, F_p3, F_n2, F_n2, tr_m, te_m, tr_n2, te_n2, y_p3, s_p3, y_n2, s_n2, veog_p3, heog_n2, device
        )
        b_p3_subs = base_ev["P3"]["per_subject_auroc"]
        b_n2_subs = base_ev["N2pc"]["per_subject_auroc"]

        v_ok = tr_m & np.isfinite(veog_p3) & np.isfinite(heog_p3)
        mu_le, W_ob, V_out = fit_true_mahalanobis_leace_projector(
            F_p3[v_ok], np.column_stack([veog_p3[v_ok], heog_p3[v_ok]]), device=device
        )
        F_p3_le = apply_leace_operator(F_p3, mu_le, W_ob, V_out)
        F_n2_le = apply_leace_operator(F_n2, mu_le, W_ob, V_out)
        ev_le, _, _ = eval_erasure_rigorously(
            F_p3, F_p3_le, F_n2, F_n2_le, tr_m, te_m, tr_n2, te_n2, y_p3, s_p3, y_n2, s_n2, veog_p3, heog_n2, device,
            pack_vg, pack_hg, b_p3_subs, b_n2_subs,
        )
        del F_p3_le, F_n2_le
        clear_gpu()

        mu_inlp, Q_inlp_32 = fit_inlp_ocular_basis_standardized(
            F_p3[tr_m], veog_p3[tr_m], heog_p3[tr_m], n_iters=16, device=device, ridge_alpha=5000.0
        )
        inlp_res: dict[str, Any] = {}
        for r_k in [2, 8, 16, 32]:
            Qr = Q_inlp_32[:, :r_k]
            F_p3_in = (F_p3 - ((F_p3 - mu_inlp[None, :]) @ Qr) @ Qr.T).astype(np.float32)
            F_n2_in = (F_n2 - ((F_n2 - mu_inlp[None, :]) @ Qr) @ Qr.T).astype(np.float32)
            ev_in, _, _ = eval_erasure_rigorously(
                F_p3, F_p3_in, F_n2, F_n2_in, tr_m, te_m, tr_n2, te_n2, y_p3, s_p3, y_n2, s_n2, veog_p3, heog_n2, device,
                pack_vg, pack_hg, b_p3_subs, b_n2_subs,
            )
            inlp_res[str(r_k)] = ev_in
            print(
                f"  [{model_key:10s} Standardized INLP r={r_k:2d}] "
                f"P3={ev_in['P3']['auroc_mean']:.4f} | "
                f"VEOG (ret={ev_in['P3']['veog']['retrained_train_r2']:+.3f}, "
                f"froz={ev_in['P3']['veog']['frozen_base_r2']:+.3f}, "
                f"advLOSO={ev_in['P3']['veog']['adversarial_loso_test_r2']:+.3f})",
                flush=True,
            )
            del F_p3_in, F_n2_in
            clear_gpu()

        out[model_key] = {
            "base_unmodified": base_ev,
            "oblique_mahalanobis_leace_rank2": ev_le,
            "standardized_inlp_rank_sweep": inlp_res,
        }
        del F_p3, F_n2
        gc.collect()
        clear_gpu()

    return out


def run_ub_patching_with_uncertainty(recs_p3: list[SubjectRecording]) -> dict[str, Any]:
    """Compute exact 1-indexed Blocks 1..12 swap-controlled causal patching with between-subject (N=8) & between-pair (N=160) SEMs."""
    print("\n=== [Part 3/3] Computing Exact Subject/Pair SEMs for Universal-Brain Blocks 1..12 Causal Patching ===", flush=True)
    from mech_interp._mi_utils import _fit_ridge_weight_vec as _fit_rw

    device = get_device()
    beh = _extract_p3_trial_behavior_and_confounds(recs_p3)
    veog_all = beh["veog_ptp_uv"].astype(np.float64)
    spec = FM_SPECS["ub_base"]

    X_list, y_list, s_list, pos_list = [], [], [], []
    for r in recs_p3:
        Xs, ys, _ = _preprocess_recording_for_spec(r, spec, tmin=0.0, duration=1.0)
        X_list.append(Xs)
        y_list.append(ys)
        s_list.append(np.full(len(ys), r.subject_id, dtype=object))
        pos_list.append(np.repeat(r.mni_pos.astype(np.float32)[None, :, :], len(ys), axis=0))
    X_all = np.concatenate(X_list, 0)
    y_all = np.concatenate(y_list, 0)
    s_all = np.concatenate(s_list, 0)
    pos_all = np.concatenate(pos_list, 0)

    test_names = {f"sub-{n:03d}" for n in NEURALBENCH_TEST_SUBJECTS}
    te_mask = np.isin(s_all, list(test_names))
    tr_mask = ~te_mask

    ub, _ = _build_fm_model("ub_base", n_chans=30, n_times=200, device=device)
    ub.eval()

    chunks = []
    with torch.no_grad():
        for i in range(0, len(X_all), 64):
            xb = torch.from_numpy(X_all[i : i + 64]).to(device)
            pb = torch.from_numpy(pos_all[i : i + 64]).to(device)
            toks = ub(x=xb, channel_positions=pb).float()
            chunks.append(toks.reshape(xb.shape[0], -1).cpu().numpy().astype(np.float32))
    F_all = np.concatenate(chunks, 0)

    Xtr = torch.from_numpy(F_all[tr_mask]).to(device)
    mu = Xtr.mean(dim=0, keepdim=True)
    sd = Xtr.std(dim=0, unbiased=False, keepdim=True).add_(1e-6)
    Xtr_s = (Xtr - mu) / sd
    ytr_t = torch.from_numpy(y_all[tr_mask].astype(np.float32)).to(device)
    cnt = np.bincount(y_all[tr_mask], minlength=2).astype(np.float64)
    sw = torch.from_numpy(((len(ytr_t) / (2.0 * cnt))[y_all[tr_mask]]).astype(np.float32)).to(device)
    w_p3, b_p3 = _torch_exact_l2_logreg_fit(Xtr_s, ytr_t, sw, c=0.01, max_iter=100)

    v_ok = tr_mask & np.isfinite(veog_all)
    Xv = ((torch.from_numpy(F_all[v_ok]).to(device) - mu) / sd)
    yv_mu = float(veog_all[v_ok].mean())
    yv_sd = float(veog_all[v_ok].std() + 1e-6)
    yv_t = torch.from_numpy(((veog_all[v_ok] - yv_mu) / yv_sd).astype(np.float32)).to(device)
    w_veog = _fit_rw(Xv, yv_t, alpha=5000.0)
    del F_all, Xtr, Xtr_s, Xv
    clear_gpu()

    # Exact same seed=42 balanced pair construction as mech_interp/03_causal_patching_heads.py
    rng = np.random.default_rng(42)
    te_subs = sorted(np.unique(s_all[te_mask]))
    per_sub = 160 // len(te_subs)
    p3_cl, p3_co, bl_cl, bl_co = [], [], [], []
    for sb in te_subs:
        m = te_mask & (s_all == sb)
        idx_t = np.where(m & (y_all == 1))[0]
        idx_nt = np.where(m & (y_all == 0))[0]
        k = min(per_sub, len(idx_t), len(idx_nt))
        p3_cl.extend(rng.choice(idx_t, size=k, replace=False))
        p3_co.extend(rng.choice(idx_nt, size=k, replace=False))
        idx_nt_v = np.where(m & (y_all == 0) & np.isfinite(veog_all))[0]
        order = idx_nt_v[np.argsort(veog_all[idx_nt_v])]
        k2 = min(per_sub, len(order) // 3)
        bl_co.extend(order[:k2])
        bl_cl.extend(order[-k2:])

    p3_cl_a, p3_co_a = np.asarray(p3_cl), np.asarray(p3_co)
    bl_cl_a, bl_co_a = np.asarray(bl_cl), np.asarray(bl_co)

    def _circ(idx_arr: np.ndarray) -> np.ndarray:
        out_i = idx_arr.copy()
        subs_i = s_all[idx_arr]
        for sb in np.unique(subs_i):
            pos = np.where(subs_i == sb)[0]
            if len(pos) > 1:
                out_i[pos] = idx_arr[np.roll(pos, max(1, len(pos) // 2))]
        return out_i

    def _eval_mode(ic: np.ndarray, ir: np.ndarray, mode: str) -> dict[str, Any]:
        ic_s, ir_s = _circ(ic), _circ(ir)
        pair_subs = s_all[ic]
        xc = torch.from_numpy(X_all[ic]).to(device)
        pc = torch.from_numpy(pos_all[ic]).to(device)
        xr = torch.from_numpy(X_all[ir]).to(device)
        pr = torch.from_numpy(pos_all[ir]).to(device)
        xc_s = torch.from_numpy(X_all[ic_s]).to(device)
        pc_s = torch.from_numpy(pos_all[ic_s]).to(device)
        xr_s = torch.from_numpy(X_all[ir_s]).to(device)
        pr_s = torch.from_numpy(pos_all[ir_s]).to(device)

        def _score_vec(toks: torch.Tensor) -> np.ndarray:
            fl = (toks.float().reshape(toks.shape[0], -1) - mu) / sd
            if mode == "p3":
                return (fl.matmul(w_p3) + b_p3).cpu().numpy()
            return fl.matmul(w_veog).cpu().numpy()

        def _cap(x_in: torch.Tensor, p_in: torch.Tensor):
            store = {}
            hks = []
            for li in range(12):
                blk = ub.model.encoder.layers[str(li)]
                def _mk(l_i: int, cn: str):
                    def _h(_m, _i, o):
                        store[(l_i, cn)] = o.detach()
                    return _h
                hks.append(blk.attention.register_forward_hook(_mk(li, "attn")))
                hks.append(blk.feed_forward.register_forward_hook(_mk(li, "mlp")))
            with torch.no_grad():
                toks = ub(x=x_in, channel_positions=p_in)
            for h in hks:
                h.remove()
            return _score_vec(toks), store

        sc_c, cache_c = _cap(xc, pc)
        sc_r, cache_r = _cap(xr, pr)
        sc_cs, cache_cs = _cap(xc_s, pc_s)
        sc_rs, cache_rs = _cap(xr_s, pr_s)
        gap = float(sc_c.mean() - sc_r.mean())

        res_m: dict[str, Any] = {
            "blocks_1idx": list(range(1, 13)),
            "n_pairs": int(len(ic)),
            "n_subjects": int(len(np.unique(pair_subs))),
            "gap": gap,
            "denoise_net_mean_pct": {"attn": [], "mlp": []},
            "denoise_net_sub_sem_pct": {"attn": [], "mlp": []},
            "denoise_net_pair_sem_pct": {"attn": [], "mlp": []},
            "noise_net_mean_pct": {"attn": [], "mlp": []},
            "noise_net_sub_sem_pct": {"attn": [], "mlp": []},
            "noise_net_pair_sem_pct": {"attn": [], "mlp": []},
        }

        for li in range(12):
            blk = ub.model.encoder.layers[str(li)]
            for comp, mod_ref in [("attn", blk.attention), ("mlp", blk.feed_forward)]:
                def _ps(x_in: torch.Tensor, p_in: torch.Tensor, rep_t: torch.Tensor) -> np.ndarray:
                    hk = mod_ref.register_forward_hook(lambda _m, _i, _o: rep_t)
                    with torch.no_grad():
                        tk = ub(x=x_in, channel_positions=p_in)
                    hk.remove()
                    return _score_vec(tk)

                # Denoise: patch clean -> corrupt minus same-class corrupt_ctrl -> corrupt
                dn_vec = ((_ps(xr, pr, cache_c[(li, comp)]) - sc_r) - (_ps(xr, pr, cache_rs[(li, comp)]) - sc_r)) / gap * 100.0
                # Noise: patch corrupt -> clean minus same-class clean_ctrl -> clean
                ns_vec = ((sc_c - _ps(xc, pc, cache_r[(li, comp)])) - (sc_c - _ps(xc, pc, cache_cs[(li, comp)]))) / gap * 100.0

                dn_sub = np.array([dn_vec[pair_subs == sb].mean() for sb in sorted(np.unique(pair_subs))])
                ns_sub = np.array([ns_vec[pair_subs == sb].mean() for sb in sorted(np.unique(pair_subs))])

                res_m["denoise_net_mean_pct"][comp].append(float(dn_vec.mean()))
                res_m["denoise_net_sub_sem_pct"][comp].append(float(dn_sub.std(ddof=1) / np.sqrt(len(dn_sub))))
                res_m["denoise_net_pair_sem_pct"][comp].append(float(dn_vec.std(ddof=1) / np.sqrt(len(dn_vec))))
                res_m["noise_net_mean_pct"][comp].append(float(ns_vec.mean()))
                res_m["noise_net_sub_sem_pct"][comp].append(float(ns_sub.std(ddof=1) / np.sqrt(len(ns_sub))))
                res_m["noise_net_pair_sem_pct"][comp].append(float(ns_vec.std(ddof=1) / np.sqrt(len(ns_vec))))

        return res_m

    p3_patch = _eval_mode(p3_cl_a, p3_co_a, "p3")
    vg_patch = _eval_mode(bl_cl_a, bl_co_a, "veog")
    del ub
    clear_gpu()
    print(
        f"  [UB Patching Blocks 1..12] P3 MLP Denoise max={max(p3_patch['denoise_net_mean_pct']['mlp']):.1f}% "
        f"(Noise max={max(p3_patch['noise_net_mean_pct']['mlp']):.1f}%); "
        f"VEOG Attn Block 11={vg_patch['denoise_net_mean_pct']['attn'][10]:.1f}% ± {vg_patch['denoise_net_sub_sem_pct']['attn'][10]:.1f}%",
        flush=True,
    )
    return {"p3": p3_patch, "veog": vg_patch}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "funnel_controls_and_inlp_v2.json"
    out_obj: dict[str, Any] = json.loads(out_path.read_text()) if out_path.exists() else {}

    recs_p3 = load_erpcore_task("P3")
    recs_n2 = load_erpcore_task("N2pc")

    if "cbramod_labram_controls" not in out_obj:
        out_obj["cbramod_labram_controls"] = run_cbramod_labram_controls(recs_p3, recs_n2)
        out_path.write_text(json.dumps(out_obj, indent=2) + "\n")

    if "standardized_ocular_erasure" not in out_obj:
        out_obj["standardized_ocular_erasure"] = run_standardized_ocular_erasure(recs_p3, recs_n2)
        out_path.write_text(json.dumps(out_obj, indent=2) + "\n")

    if "ub_patching_blocks_1to12_with_sem" not in out_obj:
        out_obj["ub_patching_blocks_1to12_with_sem"] = run_ub_patching_with_uncertainty(recs_p3)
        out_path.write_text(json.dumps(out_obj, indent=2) + "\n")

    print(f"Saved {out_path}!")


if __name__ == "__main__":
    main()
