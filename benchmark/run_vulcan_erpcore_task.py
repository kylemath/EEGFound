"""Unified full N=40 ERP CORE benchmark runner for NVIDIA L40S SLURM array on Vulcan.

Runs one ERP CORE component per array task (--task P3|N2pc|N170|ERN|LRP|MMN|N400):
  1. All zero-pretraining classical & input-matched baselines (including EEGNet_Scratch).
  2. All 5 largest open EEG foundation models (UB-Base, REVE-Large, LUNA-Huge, CBraMod, LaBraM):
     - Mean-pool vs. exact spatiotemporal structured linear probes.
     - Pretraining-stratified evaluation:
       * Strictly unseen paradigms (P3, N2pc): full N=40 5-fold cross-subject + within-subject CV.
       * Corpus-seen paradigms (N170, ERN, LRP, MMN, N400): N=40 within-subject, strictly held-out
         N=8 cross-subject test (trained on N=32), and formal N=32 vs N=8 contamination audit.
  3. On strictly unseen P3 & N2pc (full N=40):
     - Unified 5-fold N=40 intended two-phase adaptation (LP-FT for CBraMod/LaBraM, LP-LoRA r=8 for
       LUNA-Huge/REVE-Large, AP-FT & AP-LoRA for UB-Base).
     - Classical ocular synergy (EOG regression -> classical, UB-Base, REVE-Large) + N2pc HEOG audit.
     - Mechanistic replication on N2pc (S1 random-init control + S6 Fourier phase-scrambling).
  4. Psychometrics (r_SB, SME, convergent validity, TOST +-0.02, FDR, BF01, ECE/Brier).

Outputs: results/erpcore_full40_<TASK>.json (idempotent per-section checkpointing).
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import mne
import numpy as np
import torch
import torch.nn as nn
from peft import LoraConfig, get_peft_model
from scipy import stats
from sklearn.metrics import balanced_accuracy_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupKFold

from .baselines import (
    _exact_l2_logreg_fit_predict,
    _shrinkage_lda_fit_predict,
    _train_eegnet_fold,
    evaluate_eegnet,
    evaluate_feature_matrix,
    evaluate_xdawn_riemannian,
    extract_bandpower_features,
    extract_erpcore_human_epochs,
)
from .eeg_data import (
    ERP_CORE_CANONICAL,
    ERP_CORE_ROOT,
    NEURALBENCH_TEST_SUBJECTS,
    SubjectRecording,
    load_erpcore_task,
)
from .foundation_models import (
    FM_SPECS,
    _build_fm_model,
    _preprocess_recording_for_spec,
    _resolve_reve_positions,
    extract_fm_features,
    get_device,
)
from .run_psychophysiology_expansion import bh_fdr, paired_full_stats

RESULTS_DIR = Path(os.environ.get("EEGF_RESULTS_DIR", "/Users/fulkanjou/EEGFound/results"))


def _clear_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif torch.backends.mps.is_available():
        torch.mps.empty_cache()


def _ece_binary(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for b0, b1 in zip(bins[:-1], bins[1:]):
        m = (probs >= b0) & (probs < b1 if b1 < 1.0 else probs <= b1)
        if m.sum() > 0:
            ece += (m.sum() / n) * abs(float(y_true[m].mean()) - float(probs[m].mean()))
    return float(ece)


def _eval_heldout_n8(X: np.ndarray, y: np.ndarray, subs: np.ndarray, classifier: str = "logreg") -> dict[str, Any]:
    """Train strictly on N=32 non-holdout subjects, evaluate on strictly held-out N=8 NeuralBench test subjects."""
    test_names = {f"sub-{n:03d}" for n in NEURALBENCH_TEST_SUBJECTS}
    te_mask = np.isin(subs, list(test_names))
    tr_mask = ~te_mask
    if tr_mask.sum() < 20 or te_mask.sum() < 20:
        return {}
    if classifier == "lda":
        probs, preds, scores = _shrinkage_lda_fit_predict(X[tr_mask], y[tr_mask], X[te_mask], return_scores=True)
    else:
        probs, preds, scores = _exact_l2_logreg_fit_predict(
            X[tr_mask], y[tr_mask], X[te_mask], groups=subs[tr_mask], return_scores=True
        )
    y_te = y[te_mask]
    s_te = subs[te_mask]
    per_sub = {}
    per_bacc = {}
    for sb in np.unique(s_te):
        m = s_te == sb
        if len(np.unique(y_te[m])) == 2:
            per_sub[str(sb)] = float(roc_auc_score(y_te[m], scores[m]))
            per_bacc[str(sb)] = float(balanced_accuracy_score(y_te[m], preds[m]))
    return {
        "n_test_subjects": len(per_sub),
        "auroc_mean": float(np.mean(list(per_sub.values()))),
        "auroc_std": float(np.std(list(per_sub.values()), ddof=1)) if len(per_sub) > 1 else 0.0,
        "bacc_mean": float(np.mean(list(per_bacc.values()))),
        "brier": float(brier_score_loss(y_te, probs)),
        "ece": _ece_binary(y_te, probs),
        "per_subject_auroc": per_sub,
    }


def _eval_xdawn_heldout_n8(epochs: np.ndarray, y: np.ndarray, subs: np.ndarray, nfilter: int = 4) -> dict[str, Any]:
    """Held-out N=8 evaluation for xDAWN + Riemannian TangentSpace + Shrinkage LDA."""
    from pyriemann.estimation import XdawnCovariances
    from pyriemann.tangentspace import TangentSpace
    from sklearn.pipeline import make_pipeline

    test_names = {f"sub-{n:03d}" for n in NEURALBENCH_TEST_SUBJECTS}
    te_mask = np.isin(subs, list(test_names))
    tr_mask = ~te_mask
    if tr_mask.sum() < 20 or te_mask.sum() < 20:
        return {}
    X64 = epochs.astype(np.float64)
    pipe = make_pipeline(XdawnCovariances(nfilter=nfilter, estimator="oas", xdawn_estimator="oas"), TangentSpace(metric="riemann"))
    Z_tr = pipe.fit_transform(X64[tr_mask], y[tr_mask])
    Z_te = pipe.transform(X64[te_mask])
    probs, preds, scores = _shrinkage_lda_fit_predict(Z_tr, y[tr_mask], Z_te, return_scores=True)
    y_te, s_te = y[te_mask], subs[te_mask]
    per_sub, per_bacc = {}, {}
    for sb in np.unique(s_te):
        m = s_te == sb
        if len(np.unique(y_te[m])) == 2:
            per_sub[str(sb)] = float(roc_auc_score(y_te[m], scores[m]))
            per_bacc[str(sb)] = float(balanced_accuracy_score(y_te[m], preds[m]))
    return {
        "n_test_subjects": len(per_sub),
        "auroc_mean": float(np.mean(list(per_sub.values()))),
        "auroc_std": float(np.std(list(per_sub.values()), ddof=1)) if len(per_sub) > 1 else 0.0,
        "bacc_mean": float(np.mean(list(per_bacc.values()))),
        "brier": float(brier_score_loss(y_te, probs)),
        "ece": _ece_binary(y_te, probs),
        "per_subject_auroc": per_sub,
    }


def _eval_eegnet_heldout_n8(epochs: np.ndarray, y: np.ndarray, subs: np.ndarray, max_epochs: int = 40, seed: int = 42) -> dict[str, Any]:
    """Held-out N=8 evaluation for EEGNet trained from scratch on N=32 subjects."""
    test_names = {f"sub-{n:03d}" for n in NEURALBENCH_TEST_SUBJECTS}
    te_mask = np.isin(subs, list(test_names))
    tr_mask = ~te_mask
    if tr_mask.sum() < 20 or te_mask.sum() < 20:
        return {}
    probs, preds, _ = _train_eegnet_fold(
        epochs[tr_mask], y[tr_mask], epochs[te_mask], max_epochs=max_epochs, seed=seed, groups=subs[tr_mask]
    )
    y_te, s_te = y[te_mask], subs[te_mask]
    per_sub, per_bacc = {}, {}
    for sb in np.unique(s_te):
        m = s_te == sb
        if len(np.unique(y_te[m])) == 2:
            per_sub[str(sb)] = float(roc_auc_score(y_te[m], probs[m]))
            per_bacc[str(sb)] = float(balanced_accuracy_score(y_te[m], preds[m]))
    return {
        "n_test_subjects": len(per_sub),
        "auroc_mean": float(np.mean(list(per_sub.values()))),
        "auroc_std": float(np.std(list(per_sub.values()), ddof=1)) if len(per_sub) > 1 else 0.0,
        "bacc_mean": float(np.mean(list(per_bacc.values()))),
        "brier": float(brier_score_loss(y_te, probs)),
        "ece": _ece_binary(y_te, probs),
        "per_subject_auroc": per_sub,
    }


def _apply_eog_regression_recs(recs: list[SubjectRecording], task: str) -> tuple[list[SubjectRecording], dict[str, Any]]:
    """Regress bipolar VEOG & HEOG out of scalp EEG for each subject; also compute pure HEOG decoding AUROC."""
    folder_task = "ERN" if task == "LRP" else task
    cfg = ERP_CORE_CANONICAL[task]
    clean_recs: list[SubjectRecording] = []
    heog_X, heog_y, heog_s = [], [], []

    for r in recs:
        set_fp = ERP_CORE_ROOT / folder_task / r.subject_id / "eeg" / f"{r.subject_id}_task-{folder_task}_eeg.set"
        raw_full = mne.io.read_raw_eeglab(str(set_fp), preload=True, verbose=False)
        sf = raw_full.info["sfreq"]
        raw_eog = raw_full.copy().filter(0.3, 30.0, verbose=False)

        # Build bipolar HEOG (HEOG_left - HEOG_right) and VEOG (FP2 - VEOG_lower)
        ch_up = {c.upper(): c for c in raw_eog.ch_names}
        eog_sigs = []
        heog_sig = None
        if "HEOG_LEFT" in ch_up and "HEOG_RIGHT" in ch_up:
            heog_sig = raw_eog.get_data(picks=[ch_up["HEOG_LEFT"]])[0] - raw_eog.get_data(picks=[ch_up["HEOG_RIGHT"]])[0]
            eog_sigs.append(heog_sig)
        if "VEOG_LOWER" in ch_up and "FP2" in ch_up:
            veog_sig = raw_eog.get_data(picks=[ch_up["FP2"]])[0] - raw_eog.get_data(picks=[ch_up["VEOG_LOWER"]])[0]
            eog_sigs.append(veog_sig)

        raw_clean = r.raw_eeg.copy()
        if eog_sigs:
            E = np.vstack(eog_sigs)  # (K, T)
            # High-pass scalp EEG cleanly at 0.1 Hz before OLS ocular regression so DC drift cannot bias beta
            raw_hp = raw_clean.copy().filter(0.1, None, verbose=False)
            S = raw_hp.get_data()  # (C, T)
            T_min = min(E.shape[1], S.shape[1])
            E = E[:, :T_min]
            S = S[:, :T_min]
            Ec = E - E.mean(axis=1, keepdims=True)
            Sc = S - S.mean(axis=1, keepdims=True)
            cov_ee = Ec @ Ec.T + 1e-12 * np.eye(Ec.shape[0])
            beta = (Sc @ Ec.T) @ np.linalg.inv(cov_ee)
            S_clean = S - beta @ Ec
            info_c = raw_hp.info.copy()
            raw_clean = mne.io.RawArray(S_clean, info_c, verbose=False)
            raw_clean.set_montage(r.raw_eeg.get_montage(), verbose=False)

        if heog_sig is not None:
            # Extract 50 Hz HEOG epochs over [fm_tmin, fm_tmin + fm_duration] to audit pure eye-movement decoding
            n_samp = int(round(cfg["fm_duration"] * sf))
            step = max(1, int(round(sf / 50.0)))
            sub_h, sub_y = [], []
            for t_ev, lab in zip(r.event_times_s, r.labels):
                i0 = int(round((t_ev + cfg["fm_tmin"]) * sf))
                if i0 >= 0 and i0 + n_samp <= len(heog_sig):
                    seg = heog_sig[i0 : i0 + n_samp]
                    nb = len(seg) // step
                    sub_h.append(seg[: nb * step].reshape(nb, step).mean(-1))
                    sub_y.append(int(lab))
            if sub_h:
                heog_X.append(np.stack(sub_h, 0).astype(np.float32))
                heog_y.append(np.asarray(sub_y, dtype=np.int64))
                heog_s.append(np.full(len(sub_y), r.subject_id, dtype=object))

        clean_recs.append(
            SubjectRecording(
                subject_id=r.subject_id,
                subject_num=r.subject_num,
                raw_eeg=raw_clean,
                event_times_s=r.event_times_s.copy(),
                labels=r.labels.copy(),
                ch_names=list(r.ch_names),
                mni_pos=r.mni_pos.copy(),
                blink_flags=r.blink_flags,
                meta=dict(r.meta),
            )
        )

    heog_audit: dict[str, Any] = {}
    if heog_X:
        Xh = np.concatenate(heog_X, 0); yh = np.concatenate(heog_y, 0); sh = np.concatenate(heog_s, 0)
        rc = evaluate_feature_matrix(Xh, yh, sh, mode="cross_subject", classifier="logreg")
        rw = evaluate_feature_matrix(Xh, yh, sh, mode="within_subject", classifier="logreg")
        heog_audit = {"pure_HEOG_cross_auroc": rc["auroc_mean"], "pure_HEOG_within_auroc": rw["auroc_mean"]}
    return clean_recs, heog_audit


def _phase_scramble_recs(recs: list[SubjectRecording], task: str, seed: int = 12345) -> list[SubjectRecording]:
    """Per-trial Fourier phase scrambling inside each epoch window: preserves each trial's exact PSD & cross-channel coherence while destroying phase-locked ERP morphology."""
    rng = np.random.default_rng(seed)
    cfg = ERP_CORE_CANONICAL[task]
    out: list[SubjectRecording] = []
    for r in recs:
        raw = r.raw_eeg.copy()
        sf = raw.info["sfreq"]
        S = raw.get_data().copy()  # (C, T)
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


def _run_unified_adaptation_5fold(
    recs: list[SubjectRecording],
    model_key: str,
    task: str,
    mode_tag: str,
    ft_epochs: int = 10,
    batch_size: int = 32,
) -> dict[str, Any]:
    """Unified 5-fold N=40 cross-subject two-phase adaptation (LP-FT / LP-LoRA / AP-FT / AP-LoRA) on CUDA L40S."""
    t0 = time.perf_counter()
    cfg = ERP_CORE_CANONICAL[task]
    spec = FM_SPECS[model_key]
    fam = spec["family"]
    device = get_device()

    X_list, y_list, s_list, pos_list = [], [], [], []
    for r in recs:
        Xs, ys, _ = _preprocess_recording_for_spec(r, spec, tmin=cfg["fm_tmin"], duration=cfg["fm_duration"])
        if len(ys) == 0:
            continue
        ps = _resolve_reve_positions(r.ch_names, r.mni_pos) if fam == "reve" else r.mni_pos
        X_list.append(Xs); y_list.append(ys)
        s_list.append(np.full(len(ys), r.subject_id, dtype=object))
        pos_list.append(np.repeat(ps[None, :, :], len(ys), axis=0))

    X_all = np.concatenate(X_list, 0).astype(np.float32)
    y_all = np.concatenate(y_list, 0).astype(np.int64)
    subs_all = np.concatenate(s_list, 0)
    pos_all = np.concatenate(pos_list, 0).astype(np.float32)
    n_ch, n_t = X_all.shape[1], X_all.shape[2]
    labram_chs = [c.upper() for c in recs[0].ch_names]

    gkf = GroupKFold(n_splits=5)
    oof_probs = np.zeros(len(y_all), dtype=np.float64)
    amp_dtype = torch.bfloat16

    for fold, (tr_i, te_i) in enumerate(gkf.split(X_all, y_all, subs_all)):
        torch.manual_seed(42 + fold); np.random.seed(42 + fold)
        backbone, _ = _build_fm_model(model_key, n_chans=n_ch, n_times=n_t, device=torch.device("cpu"))

        if fam == "ub":
            embed_dim = backbone.embed_dim if hasattr(backbone, "embed_dim") else 768
            # Attentive Pooling head (exact NeuralBench AP architecture)
            class UBAPWrapper(nn.Module):
                def __init__(self, b: nn.Module, d: int):
                    super().__init__()
                    self.b = b
                    self.norm = nn.LayerNorm(d)
                    self.query = nn.Parameter(torch.randn(1, 1, d) * 0.02)
                    self.attn = nn.MultiheadAttention(d, 4, dropout=0.1, batch_first=True)
                    self.head = nn.Sequential(nn.LayerNorm(d), nn.Dropout(0.2), nn.Linear(d, 2))

                def forward(self, xb: torch.Tensor, pb: torch.Tensor) -> torch.Tensor:
                    toks = self.b(x=xb, channel_positions=pb)
                    h = self.norm(toks)
                    q = self.query.expand(xb.shape[0], -1, -1)
                    pooled, _ = self.attn(q, h, h, need_weights=False)
                    return self.head(pooled.squeeze(1))

            # Infer exact embed_dim cleanly
            with torch.no_grad():
                dummy = backbone(x=torch.zeros(1, n_ch, n_t), channel_positions=torch.zeros(1, n_ch, 3))
                embed_dim = dummy.shape[-1]
            model = UBAPWrapper(backbone, embed_dim).to(device)
        else:
            def _extract_flat(b_mod: nn.Module, xb: torch.Tensor, pb: torch.Tensor) -> torch.Tensor:
                if fam == "cbramod":
                    return b_mod(xb, return_features=True)["features"].reshape(xb.shape[0], -1)
                if fam == "labram":
                    return b_mod(xb, ch_names=labram_chs, return_features=True)["tokens"].reshape(xb.shape[0], -1)
                if fam == "reve":
                    return b_mod(xb, pos=pb, return_features=True)["features"].reshape(xb.shape[0], -1)
                if fam == "luna":
                    ps = spec["kwargs"]["patch_size"]
                    rem = xb.shape[-1] % ps
                    if rem != 0:
                        xb = torch.nn.functional.pad(xb, (0, ps - rem))
                    return b_mod(xb, pos=pb, return_features=True)["features"].reshape(xb.shape[0], -1)
                raise ValueError(fam)

            with torch.no_grad():
                feat_dim = _extract_flat(backbone, torch.from_numpy(X_all[:1]), torch.from_numpy(pos_all[:1])).shape[1]

            class GenericWrapper(nn.Module):
                def __init__(self, b: nn.Module, fdim: int):
                    super().__init__()
                    self.b = b
                    self.head = nn.Sequential(nn.LayerNorm(fdim), nn.Dropout(0.2), nn.Linear(fdim, 2))

                def forward(self, xb: torch.Tensor, pb: torch.Tensor) -> torch.Tensor:
                    return self.head(_extract_flat(self.b, xb, pb))

            model = GenericWrapper(backbone, feat_dim).to(device)

        tr_subs = np.unique(subs_all[tr_i])
        n_val = max(2, len(tr_subs) // 5)
        start = (fold * n_val) % len(tr_subs)
        val_subs = [tr_subs[(start + k) % len(tr_subs)] for k in range(n_val)]
        vm = np.isin(subs_all[tr_i], val_subs)
        itr, iva = tr_i[~vm], tr_i[vm]

        counts = np.bincount(y_all[itr], minlength=2).astype(np.float32)
        weights = torch.tensor(counts.sum() / (2.0 * np.maximum(counts, 1.0)), device=device)
        crit = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.1)

        def _pred(indices: np.ndarray) -> np.ndarray:
            model.eval()
            out_p = []
            with torch.no_grad():
                for i in range(0, len(indices), 64):
                    idx = indices[i : i + 64]
                    xb = torch.from_numpy(X_all[idx]).to(device)
                    pb = torch.from_numpy(pos_all[idx]).to(device)
                    with torch.autocast(device_type=device.type, dtype=amp_dtype):
                        lg = model(xb, pb)
                    out_p.append(torch.softmax(lg.float(), dim=-1)[:, 1].cpu().numpy())
            return np.concatenate(out_p)

        # Phase 1: 3-epoch head warmup (backbone frozen)
        for p in model.b.parameters():
            p.requires_grad = False
        head_params = [p for n, p in model.named_parameters() if not n.startswith("b.")]
        opt1 = torch.optim.AdamW(head_params, lr=5e-4, weight_decay=0.0)
        for _ in range(3):
            model.train()
            perm = np.random.permutation(itr)
            for i in range(0, len(perm), batch_size):
                idx = perm[i : i + batch_size]
                opt1.zero_grad()
                with torch.autocast(device_type=device.type, dtype=amp_dtype):
                    lg = model(torch.from_numpy(X_all[idx]).to(device), torch.from_numpy(pos_all[idx]).to(device))
                loss = crit(lg.float(), torch.from_numpy(y_all[idx]).long().to(device))
                loss.backward(); opt1.step()

        # Phase 2: Unfreeze full backbone (lpft/apft) OR inject LoRA r=8 (lplora/aplora)
        if mode_tag in ("lpft", "apft"):
            for p in model.b.parameters():
                p.requires_grad = True
            opt2 = torch.optim.AdamW(
                [{"params": model.b.parameters(), "lr": 3e-5, "weight_decay": 1e-2}, {"params": head_params, "lr": 3e-4, "weight_decay": 1e-2}]
            )
        else:
            cand_names = [n for n, m in model.b.named_modules() if isinstance(m, nn.Linear)]
            targets = sorted({n.split(".")[-1] for n in cand_names if any(k in n.lower() for k in ("qkv", "wq", "wk", "wv", "wo", "proj", "query", "key", "value", "out_proj", "to_q", "to_kv", "to_out"))})
            if not targets:
                targets = sorted({n.split(".")[-1] for n in cand_names})[:4]
            lcfg = LoraConfig(r=8, lora_alpha=16, target_modules=targets, lora_dropout=0.1, bias="none")
            model.b = get_peft_model(model.b, lcfg).to(device)
            opt2 = torch.optim.AdamW(
                [{"params": [p for p in model.b.parameters() if p.requires_grad], "lr": 1e-4, "weight_decay": 1e-2}, {"params": head_params, "lr": 3e-4, "weight_decay": 1e-2}]
            )

        # Initialize best_val at the end of Phase-1 frozen warmup so Phase-2 unfreezing/LoRA
        # can never overwrite a better warmup checkpoint if small-sample overfitting occurs
        best_val = float(roc_auc_score(y_all[iva], _pred(iva)))
        best_te = _pred(te_i)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=ft_epochs)
        for _ in range(ft_epochs):
            model.train()
            perm = np.random.permutation(itr)
            for i in range(0, len(perm), batch_size):
                idx = perm[i : i + batch_size]
                opt2.zero_grad()
                with torch.autocast(device_type=device.type, dtype=amp_dtype):
                    lg = model(torch.from_numpy(X_all[idx]).to(device), torch.from_numpy(pos_all[idx]).to(device))
                loss = crit(lg.float(), torch.from_numpy(y_all[idx]).long().to(device))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt2.step()
            sched.step()
            va_auc = float(roc_auc_score(y_all[iva], _pred(iva)))
            if va_auc > best_val:
                best_val = va_auc
                best_te = _pred(te_i)

        oof_probs[te_i] = best_te
        del model, backbone
        _clear_gpu()

    per_sub = {}
    for sb in np.unique(subs_all):
        m = subs_all == sb
        if len(np.unique(y_all[m])) == 2:
            per_sub[str(sb)] = float(roc_auc_score(y_all[m], oof_probs[m]))
    return {
        "auroc_mean": float(np.mean(list(per_sub.values()))),
        "auroc_std": float(np.std(list(per_sub.values()), ddof=1)),
        "brier": float(brier_score_loss(y_all, oof_probs)),
        "ece": _ece_binary(y_all, oof_probs),
        "per_subject_auroc": per_sub,
        "elapsed_s": time.perf_counter() - t0,
    }


def run_task(task: str, recompute_probes: bool = False) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_fp = RESULTS_DIR / f"erpcore_full40_{task}.json"
    res: dict[str, Any] = json.loads(out_fp.read_text()) if out_fp.exists() else {"task": task}
    if recompute_probes:
        for k_drop in ("classical", "foundation_models_frozen", "eog_synergy_and_heog_audit", "mechanistic_S1_S6_40sub", "paired_stats_tost_fdr_bf01"):
            res.pop(k_drop, None)
    cfg = ERP_CORE_CANONICAL[task]
    is_unseen = not cfg["seen_in_ub_pretrain"]

    print(f"\n{'='*72}\nVULCAN FULL N=40 ERP CORE: {task} (Unseen={is_unseen}, Device={get_device()})\n{'='*72}")
    recs = load_erpcore_task(task, subjects=list(range(1, 41)))
    res["n_subjects"] = len(recs)
    res["n_trials"] = int(sum(len(r.labels) for r in recs))
    res["is_unseen_all_fms"] = is_unseen
    print(f"Loaded {res['n_subjects']} subjects, {res['n_trials']} trials.")

    # 1. Classical & Input-Matched Baselines
    if "classical" not in res:
        classical: dict[str, Any] = {}
        hdata = extract_erpcore_human_epochs(recs, task)
        y_h, s_h = hdata["y"], hdata["subject_ids"]
        X_mvpa = hdata["epochs_50"].reshape(len(y_h), -1)

        # Matched broadband 0.1-75 Hz RobustScaler (UB native input)
        Xl, Xep_m, yl, sl = [], [], [], []
        for r in recs:
            Xs, ys, _ = _preprocess_recording_for_spec(r, FM_SPECS["ub_base"], tmin=cfg["fm_tmin"], duration=cfg["fm_duration"])
            if len(ys) == 0:
                continue
            Xep_m.append(Xs.astype(np.float32))
            nb = Xs.shape[-1] // 4
            X50 = Xs[:, :, : nb * 4].reshape(len(ys), Xs.shape[1], nb, 4).mean(-1).reshape(len(ys), -1)
            Xpsd = extract_bandpower_features(Xs, sfreq=200.0)
            Xl.append(np.concatenate([X50, Xpsd], axis=1).astype(np.float32))
            yl.append(ys); sl.append(np.full(len(ys), r.subject_id, dtype=object))
        X_mpsd = np.concatenate(Xl, 0); X_mep = np.concatenate(Xep_m, 0); y_m = np.concatenate(yl, 0); s_m = np.concatenate(sl, 0)

        # Factorial winner: 0.1-30 Hz + baseline correction + 50 Hz MVPA + PSD
        X_hpsd = np.concatenate([X_mvpa, extract_bandpower_features(hdata["epochs_200"], sfreq=200.0)], axis=1).astype(np.float32)

        for name, Xmat, yv, sv, clf in [
            ("Human_1Feat_Scalar", hdata["scalar"], y_h, s_h, "logreg"),
            ("Human_ROI_LR", hdata["roi"], y_h, s_h, "logreg"),
            ("Human_MVPA_LDA", X_mvpa, y_h, s_h, "lda"),
            ("Human_Base1_LP30_MVPA_PSD", X_hpsd, y_h, s_h, "logreg"),
            ("Matched_MVPA_PSD_LR", X_mpsd, y_m, s_m, "logreg"),
        ]:
            rc = evaluate_feature_matrix(Xmat, yv, sv, mode="cross_subject", classifier=clf)
            rw = evaluate_feature_matrix(Xmat, yv, sv, mode="within_subject", classifier=clf)
            entry = {
                "cross_40sub": {"auroc_mean": rc["auroc_mean"], "auroc_std": rc["auroc_std"], "bacc_mean": rc["bacc_mean"], "per_subject_auroc": rc["per_subject_auroc"]},
                "within_40sub": {"auroc_mean": rw["auroc_mean"], "auroc_std": rw["auroc_std"], "bacc_mean": rw["bacc_mean"], "per_subject_auroc": rw["per_subject_auroc"]},
            }
            if not is_unseen:
                entry["cross_heldout_n8"] = _eval_heldout_n8(Xmat, yv, sv, classifier=clf)
            classical[name] = entry
            print(f"  [Classical {name:26s}] Within={rw['auroc_mean']:.4f} | Cross40={rc['auroc_mean']:.4f}")

        # xDAWN + Riemannian (Human 0.1-30 Hz & Matched 0.1-75 Hz)
        xd_c = evaluate_xdawn_riemannian(hdata["epochs_200"], y_h, s_h, mode="cross_subject")
        xd_w = evaluate_xdawn_riemannian(hdata["epochs_200"], y_h, s_h, mode="within_subject")
        classical["Human_xDAWN_Riemann"] = {
            "cross_40sub": {"auroc_mean": xd_c["auroc_mean"], "auroc_std": xd_c["auroc_std"], "per_subject_auroc": xd_c["per_subject_auroc"]},
            "within_40sub": {"auroc_mean": xd_w["auroc_mean"], "auroc_std": xd_w["auroc_std"], "per_subject_auroc": xd_w["per_subject_auroc"]},
        }
        if not is_unseen:
            classical["Human_xDAWN_Riemann"]["cross_heldout_n8"] = _eval_xdawn_heldout_n8(hdata["epochs_200"], y_h, s_h)
        print(f"  [Classical Human_xDAWN_Riemann       ] Within={xd_w['auroc_mean']:.4f} | Cross40={xd_c['auroc_mean']:.4f}")

        mxd_c = evaluate_xdawn_riemannian(X_mep, y_m, s_m, mode="cross_subject")
        mxd_w = evaluate_xdawn_riemannian(X_mep, y_m, s_m, mode="within_subject")
        classical["Matched_xDAWN_Riemann"] = {
            "cross_40sub": {"auroc_mean": mxd_c["auroc_mean"], "auroc_std": mxd_c["auroc_std"], "per_subject_auroc": mxd_c["per_subject_auroc"]},
            "within_40sub": {"auroc_mean": mxd_w["auroc_mean"], "auroc_std": mxd_w["auroc_std"], "per_subject_auroc": mxd_w["per_subject_auroc"]},
        }
        if not is_unseen:
            classical["Matched_xDAWN_Riemann"]["cross_heldout_n8"] = _eval_xdawn_heldout_n8(X_mep, y_m, s_m)
        print(f"  [Classical Matched_xDAWN_Riemann     ] Within={mxd_w['auroc_mean']:.4f} | Cross40={mxd_c['auroc_mean']:.4f}")

        # EEGNet Scratch: canonical (0.1-30 Hz) AND input-matched (0.1-75 Hz RobustScaler)
        en_c = evaluate_eegnet(hdata["epochs_200"], y_h, s_h, mode="cross_subject", max_epochs=40)
        en_w = evaluate_eegnet(hdata["epochs_200"], y_h, s_h, mode="within_subject", max_epochs=40)
        classical["EEGNet_Scratch"] = {
            "cross_40sub": {"auroc_mean": en_c["auroc_mean"], "auroc_std": en_c["auroc_std"], "per_subject_auroc": en_c["per_subject_auroc"]},
            "within_40sub": {"auroc_mean": en_w["auroc_mean"], "auroc_std": en_w["auroc_std"], "per_subject_auroc": en_w["per_subject_auroc"]},
        }
        if not is_unseen:
            classical["EEGNet_Scratch"]["cross_heldout_n8"] = _eval_eegnet_heldout_n8(hdata["epochs_200"], y_h, s_h, max_epochs=40)
        print(f"  [Classical EEGNet_Scratch            ] Within={en_w['auroc_mean']:.4f} | Cross40={en_c['auroc_mean']:.4f}")

        enm_c = evaluate_eegnet(X_mep, y_m, s_m, mode="cross_subject", max_epochs=40)
        enm_w = evaluate_eegnet(X_mep, y_m, s_m, mode="within_subject", max_epochs=40)
        classical["EEGNet_Matched"] = {
            "cross_40sub": {"auroc_mean": enm_c["auroc_mean"], "auroc_std": enm_c["auroc_std"], "per_subject_auroc": enm_c["per_subject_auroc"]},
            "within_40sub": {"auroc_mean": enm_w["auroc_mean"], "auroc_std": enm_w["auroc_std"], "per_subject_auroc": enm_w["per_subject_auroc"]},
        }
        if not is_unseen:
            classical["EEGNet_Matched"]["cross_heldout_n8"] = _eval_eegnet_heldout_n8(X_mep, y_m, s_m, max_epochs=40)
        print(f"  [Classical EEGNet_Matched            ] Within={enm_w['auroc_mean']:.4f} | Cross40={enm_c['auroc_mean']:.4f}")
        res["classical"] = classical
        out_fp.write_text(json.dumps(res, indent=2))

    # 2. All 5 Foundation Models (Frozen Mean & Structured Linear Probes)
    if "foundation_models_frozen" not in res:
        res["foundation_models_frozen"] = {}
    for mkey in ["ub_base", "reve_large", "luna_huge", "cbramod", "labram"]:
        if mkey in res["foundation_models_frozen"]:
            continue
        fres = extract_fm_features(recs, model_key=mkey, tmin=cfg["fm_tmin"], duration=cfg["fm_duration"], batch_size=64)
        rc_s = evaluate_feature_matrix(fres["X_struct"], fres["y"], fres["subject_ids"], mode="cross_subject")
        rw_s = evaluate_feature_matrix(fres["X_struct"], fres["y"], fres["subject_ids"], mode="within_subject")
        rc_m = evaluate_feature_matrix(fres["X_mean"], fres["y"], fres["subject_ids"], mode="cross_subject")
        rw_m = evaluate_feature_matrix(fres["X_mean"], fres["y"], fres["subject_ids"], mode="within_subject")
        entry = {
            "n_params": fres["n_params"],
            "inference_s": fres["inference_s"],
            "ms_per_trial": fres["ms_per_trial"],
            "struct_cross_40sub": {"auroc_mean": rc_s["auroc_mean"], "auroc_std": rc_s["auroc_std"], "bacc_mean": rc_s["bacc_mean"], "per_subject_auroc": rc_s["per_subject_auroc"]},
            "struct_within_40sub": {"auroc_mean": rw_s["auroc_mean"], "auroc_std": rw_s["auroc_std"], "bacc_mean": rw_s["bacc_mean"], "per_subject_auroc": rw_s["per_subject_auroc"]},
            "mean_cross_40sub": {"auroc_mean": rc_m["auroc_mean"], "auroc_std": rc_m["auroc_std"]},
            "mean_within_40sub": {"auroc_mean": rw_m["auroc_mean"], "auroc_std": rw_m["auroc_std"]},
        }
        if not is_unseen:
            entry["struct_cross_heldout_n8"] = _eval_heldout_n8(fres["X_struct"], fres["y"], fres["subject_ids"])
        res["foundation_models_frozen"][mkey] = entry
        print(f"  [FM {mkey:12s} Frozen] Struct Within={rw_s['auroc_mean']:.4f} Cross40={rc_s['auroc_mean']:.4f} | Mean Cross40={rc_m['auroc_mean']:.4f}")
        out_fp.write_text(json.dumps(res, indent=2))
        _clear_gpu()

    # 3. Deep Suite on Strictly Unseen Paradigms (P3 & N2pc): Intended Adaptation + EOG Synergy + N2pc S1/S6
    if is_unseen:
        # 3A. EOG Regression Synergy & HEOG Audit (saving per_subject_auroc for C16 paired stats)
        if "eog_synergy_and_heog_audit" not in res:
            print(f"\n--- {task}: EOG Regression Synergy & HEOG Audit (N=40) ---")
            clean_recs, heog_audit = _apply_eog_regression_recs(recs, task)
            eog_res: dict[str, Any] = {"heog_audit": heog_audit, "per_subject": {}}
            print(f"  Pure HEOG decoding: {heog_audit}")
            h_clean = extract_erpcore_human_epochs(clean_recs, task)
            X_hc = np.concatenate([h_clean["epochs_50"].reshape(len(h_clean["y"]), -1), extract_bandpower_features(h_clean["epochs_200"], 200.0)], 1)
            rc_hc = evaluate_feature_matrix(X_hc, h_clean["y"], h_clean["subject_ids"], mode="cross_subject")
            rw_hc = evaluate_feature_matrix(X_hc, h_clean["y"], h_clean["subject_ids"], mode="within_subject")
            eog_res["Classical_EOGReg_cross"] = rc_hc["auroc_mean"]
            eog_res["Classical_EOGReg_within"] = rw_hc["auroc_mean"]
            eog_res["per_subject"]["Classical_EOGReg_cross"] = rc_hc["per_subject_auroc"]
            eog_res["per_subject"]["Classical_EOGReg_within"] = rw_hc["per_subject_auroc"]
            for mkey in ["ub_base", "reve_large"]:
                fc = extract_fm_features(clean_recs, model_key=mkey, tmin=cfg["fm_tmin"], duration=cfg["fm_duration"], batch_size=64)
                rc_fm = evaluate_feature_matrix(fc["X_struct"], fc["y"], fc["subject_ids"], mode="cross_subject")
                rw_fm = evaluate_feature_matrix(fc["X_struct"], fc["y"], fc["subject_ids"], mode="within_subject")
                eog_res[f"{mkey}_EOGReg_cross"] = rc_fm["auroc_mean"]
                eog_res[f"{mkey}_EOGReg_within"] = rw_fm["auroc_mean"]
                eog_res["per_subject"][f"{mkey}_EOGReg_cross"] = rc_fm["per_subject_auroc"]
                eog_res["per_subject"][f"{mkey}_EOGReg_within"] = rw_fm["per_subject_auroc"]
                _clear_gpu()
            res["eog_synergy_and_heog_audit"] = eog_res
            print(f"  EOG Synergy ({task}): {{k: v for k, v in eog_res.items() if k != 'per_subject'}}")
            out_fp.write_text(json.dumps(res, indent=2))

        # 3A-ii (C03): On N2pc, test CBraMod LP-FT and UB AP-FT on EOG-regressed recordings
        if task == "N2pc" and "eog_regressed_adaptation_n2pc" not in res:
            print("\n--- N2pc (C03): EOG-Regressed Two-Phase Adaptation (CBraMod LP-FT & UB AP-FT) ---")
            clean_recs_n2pc, _ = _apply_eog_regression_recs(recs, "N2pc")
            eog_ad: dict[str, Any] = {}
            for mkey, mtag, ep, bs in [("cbramod", "lpft", 12, 64), ("ub_base", "apft", 8, 32)]:
                r_ea = _run_unified_adaptation_5fold(clean_recs_n2pc, mkey, "N2pc", mode_tag=mtag, ft_epochs=ep, batch_size=bs)
                eog_ad[f"{mkey}_{mtag}_eogreg"] = r_ea
                print(f"  [EOG-Reg Adapt N2pc {mkey}_{mtag}] Cross40={r_ea['auroc_mean']:.4f} (±{r_ea['auroc_std']:.4f})")
            res["eog_regressed_adaptation_n2pc"] = eog_ad
            out_fp.write_text(json.dumps(res, indent=2))

        # 3B. Unified 5-Fold N=40 Intended Adaptation (LP-FT / LP-LoRA / AP-FT / AP-LoRA)
        if "intended_adaptation_5fold_40sub" not in res:
            res["intended_adaptation_5fold_40sub"] = {}
        adapt_jobs = [
            ("cbramod", "lpft", 12, 64),
            ("labram", "lpft", 12, 64),
            ("luna_huge", "lplora", 8, 32),
            ("reve_large", "lplora", 6, 32),
            ("ub_base", "aplora", 8, 32),
            ("ub_base", "apft", 8, 32),
        ]
        for mkey, mtag, ep, bs in adapt_jobs:
            kname = f"{mkey}_{mtag}"
            if kname in res["intended_adaptation_5fold_40sub"]:
                continue
            r_ad = _run_unified_adaptation_5fold(recs, mkey, task, mode_tag=mtag, ft_epochs=ep, batch_size=bs)
            res["intended_adaptation_5fold_40sub"][kname] = r_ad
            print(f"  [Adapt {task} {kname:18s}] Cross40={r_ad['auroc_mean']:.4f} (±{r_ad['auroc_std']:.4f}) ({r_ad['elapsed_s']:.1f}s)")
            out_fp.write_text(json.dumps(res, indent=2))

        # 3C. Mechanistic Replication (S1 Random-Init & S6 Phase-Scrambling) on N=40 Unseen Tasks
        if "mechanistic_S1_S6_40sub" not in res:
            print(f"\n--- {task}: Mechanistic S1 Random-Init & S6 Phase-Scrambling (N=40) ---")
            mech: dict[str, Any] = {"s1_random_init": {}, "s6_phase_scrambled": {}, "per_subject": {}}
            for mkey in ["ub_base", "reve_large", "luna_huge"]:
                frnd = extract_fm_features(recs, model_key=f"{mkey}_rand", tmin=cfg["fm_tmin"], duration=cfg["fm_duration"], batch_size=64)
                rc_r = evaluate_feature_matrix(frnd["X_struct"], frnd["y"], frnd["subject_ids"], mode="cross_subject")
                rw_r = evaluate_feature_matrix(frnd["X_struct"], frnd["y"], frnd["subject_ids"], mode="within_subject")
                mech["s1_random_init"][mkey] = {
                    "random_cross": rc_r["auroc_mean"],
                    "random_cross_std": rc_r["auroc_std"],
                    "random_within": rw_r["auroc_mean"],
                    "random_within_std": rw_r["auroc_std"],
                    "per_subject_cross": rc_r["per_subject_auroc"],
                    "per_subject_within": rw_r["per_subject_auroc"],
                }
                print(f"  [S1 Random {mkey:10s}] Cross={rc_r['auroc_mean']:.4f} | Within={rw_r['auroc_mean']:.4f}")
                _clear_gpu()

            scr_recs = _phase_scramble_recs(recs, task)
            h_scr = extract_erpcore_human_epochs(scr_recs, task)
            rc_hscr = evaluate_feature_matrix(
                h_scr["epochs_50"].reshape(len(h_scr["y"]), -1), h_scr["y"], h_scr["subject_ids"], mode="cross_subject", classifier="lda"
            )
            mech["s6_phase_scrambled"]["Human_MVPA_LDA"] = rc_hscr["auroc_mean"]
            mech["per_subject"]["s6_Human_MVPA_LDA"] = rc_hscr["per_subject_auroc"]
            for mkey in ["ub_base", "reve_large", "luna_huge"]:
                fscr = extract_fm_features(scr_recs, model_key=mkey, tmin=cfg["fm_tmin"], duration=cfg["fm_duration"], batch_size=64)
                rc_fscr = evaluate_feature_matrix(fscr["X_struct"], fscr["y"], fscr["subject_ids"], mode="cross_subject")
                mech["s6_phase_scrambled"][mkey] = rc_fscr["auroc_mean"]
                mech["per_subject"][f"s6_{mkey}"] = rc_fscr["per_subject_auroc"]
                _clear_gpu()
            print(f"  [S6 Phase-Scrambled] {mech['s6_phase_scrambled']}")
            res["mechanistic_S1_S6_40sub"] = mech
            out_fp.write_text(json.dumps(res, indent=2))

    # 3D (C14): FM + CAR and FM + Pre-stimulus Baseline (-0.2..0.0 s) sensitivity check on P3 & N170
    if task in ("P3", "N170") and "fm_car_baseline_sensitivity" not in res:
        print(f"\n--- {task} (C14): FM + CAR & Pre-stimulus Baseline Sensitivity (N=40) ---")
        sens: dict[str, Any] = {}
        for mkey in ["ub_base", "reve_large"]:
            for cond_name, use_car, bl_win in [
                ("CAR_only", True, None),
                ("Baseline_only", False, (-0.2, 0.0)),
                ("CAR_and_Baseline", True, (-0.2, 0.0)),
            ]:
                fs = extract_fm_features(
                    recs, model_key=mkey, tmin=cfg["fm_tmin"], duration=cfg["fm_duration"],
                    batch_size=64, car=use_car, baseline_window=bl_win,
                )
                rc_s = evaluate_feature_matrix(fs["X_struct"], fs["y"], fs["subject_ids"], mode="cross_subject")
                rw_s = evaluate_feature_matrix(fs["X_struct"], fs["y"], fs["subject_ids"], mode="within_subject")
                sens[f"{mkey}_{cond_name}"] = {
                    "cross_auroc": rc_s["auroc_mean"],
                    "cross_std": rc_s["auroc_std"],
                    "within_auroc": rw_s["auroc_mean"],
                    "within_std": rw_s["auroc_std"],
                    "per_subject_cross": rc_s["per_subject_auroc"],
                    "per_subject_within": rw_s["per_subject_auroc"],
                }
                print(f"  [C14 {mkey:10s} {cond_name:16s}] Within={rw_s['auroc_mean']:.4f} | Cross={rc_s['auroc_mean']:.4f}")
                _clear_gpu()
        res["fm_car_baseline_sensitivity"] = sens
        out_fp.write_text(json.dumps(res, indent=2))

    # 3E (C17): 3-seed S1 random-init control on P3 (seeds 12345, 12346, 12347)
    if task == "P3" and "s1_multiseed_40sub" not in res:
        print("\n--- P3 (C17): 3-Seed S1 Random-Init Control (N=40) ---")
        ms_out: dict[str, Any] = {}
        for mkey in ["ub_base", "reve_large", "luna_huge"]:
            seeds_res = []
            for sd in [12345, 12346, 12347]:
                fr = extract_fm_features(recs, model_key=f"{mkey}_rand", tmin=cfg["fm_tmin"], duration=cfg["fm_duration"], batch_size=64, random_seed=sd)
                rc_r = evaluate_feature_matrix(fr["X_struct"], fr["y"], fr["subject_ids"], mode="cross_subject")
                rw_r = evaluate_feature_matrix(fr["X_struct"], fr["y"], fr["subject_ids"], mode="within_subject")
                seeds_res.append({"seed": sd, "cross_auroc": rc_r["auroc_mean"], "within_auroc": rw_r["auroc_mean"]})
                _clear_gpu()
            ms_out[mkey] = {
                "seeds": seeds_res,
                "cross_mean": float(np.mean([x["cross_auroc"] for x in seeds_res])),
                "cross_sd_across_seeds": float(np.std([x["cross_auroc"] for x in seeds_res], ddof=1)),
                "within_mean": float(np.mean([x["within_auroc"] for x in seeds_res])),
                "within_sd_across_seeds": float(np.std([x["within_auroc"] for x in seeds_res], ddof=1)),
            }
            print(f"  [C17 3-seed {mkey:10s}] Cross={ms_out[mkey]['cross_mean']:.4f}±{ms_out[mkey]['cross_sd_across_seeds']:.4f}")
        res["s1_multiseed_40sub"] = ms_out
        out_fp.write_text(json.dumps(res, indent=2))

    # 3F (C12): True Leave-One-Channel-Out (LOCO) Input-Channel Occlusion on P3 (N=40)
    if task == "P3" and "loco_channel_occlusion_40sub" not in res:
        print("\n--- P3 (C12): Leave-One-Channel-Out (LOCO) Input-Channel Occlusion (N=40) ---")
        ch_names = list(recs[0].ch_names)
        loco: dict[str, Any] = {"ch_names": ch_names, "models": {}}
        # Canonical MVPA LOCO
        h_loco = extract_erpcore_human_epochs(recs, "P3")
        ep50 = h_loco["epochs_50"]  # (N, C, T)
        y_l, s_l = h_loco["y"], h_loco["subject_ids"]
        base_mvpa = evaluate_feature_matrix(ep50.reshape(len(y_l), -1), y_l, s_l, mode="cross_subject", classifier="lda")["auroc_mean"]
        drops_mvpa = {}
        for ci, cname in enumerate(ch_names):
            ep_occ = ep50.copy()
            ep_occ[:, ci, :] = 0.0
            auc_occ = evaluate_feature_matrix(ep_occ.reshape(len(y_l), -1), y_l, s_l, mode="cross_subject", classifier="lda")["auroc_mean"]
            drops_mvpa[cname] = float(base_mvpa - auc_occ)
        loco["models"]["Canonical_MVPA"] = {"base_auroc": float(base_mvpa), "delta_auroc_drop": drops_mvpa}
        print(f"  [LOCO Canonical_MVPA] base={base_mvpa:.4f}, top3={sorted(drops_mvpa.items(), key=lambda kv: -kv[1])[:3]}")

        for mkey in ["ub_base", "reve_large"]:
            base_auc = float(res["foundation_models_frozen"][mkey]["struct_cross_40sub"]["auroc_mean"])
            drops = {}
            for ci, cname in enumerate(ch_names):
                fo = extract_fm_features(recs, model_key=mkey, tmin=cfg["fm_tmin"], duration=cfg["fm_duration"], batch_size=64, zero_channel_idx=ci)
                auc_occ = evaluate_feature_matrix(fo["X_struct"], fo["y"], fo["subject_ids"], mode="cross_subject")["auroc_mean"]
                drops[cname] = float(base_auc - auc_occ)
                _clear_gpu()
            loco["models"][mkey] = {"base_auroc": base_auc, "delta_auroc_drop": drops}
            print(f"  [LOCO {mkey:12s}] base={base_auc:.4f}, top3={sorted(drops.items(), key=lambda kv: -kv[1])[:3]}")
        res["loco_channel_occlusion_40sub"] = loco
        out_fp.write_text(json.dumps(res, indent=2))

    # 3G (C05): Full N=40 Scaling Curve on P3 (gracefully skipping checkpoints absent from offline hf_cache)
    if task == "P3" and "s2_scaling_40sub" not in res:
        print("\n--- P3 (C05): Full N=40 Scaling Curve ---")
        sc_out: dict[str, Any] = {}
        for mkey in ["ub_xtiny", "ub_tiny", "ub_small", "ub_base", "reve_base", "reve_large", "luna_base", "luna_huge"]:
            if mkey in res.get("foundation_models_frozen", {}):
                fmd = res["foundation_models_frozen"][mkey]
                sc_out[mkey] = {
                    "n_params": fmd["n_params"],
                    "cross_auroc": fmd["struct_cross_40sub"]["auroc_mean"],
                    "cross_std": fmd["struct_cross_40sub"]["auroc_std"],
                    "within_auroc": fmd["struct_within_40sub"]["auroc_mean"],
                    "within_std": fmd["struct_within_40sub"]["auroc_std"],
                }
                continue
            try:
                fsc = extract_fm_features(recs, model_key=mkey, tmin=cfg["fm_tmin"], duration=cfg["fm_duration"], batch_size=64)
                rc_sc = evaluate_feature_matrix(fsc["X_struct"], fsc["y"], fsc["subject_ids"], mode="cross_subject")
                rw_sc = evaluate_feature_matrix(fsc["X_struct"], fsc["y"], fsc["subject_ids"], mode="within_subject")
                sc_out[mkey] = {
                    "n_params": fsc["n_params"],
                    "cross_auroc": rc_sc["auroc_mean"],
                    "cross_std": rc_sc["auroc_std"],
                    "within_auroc": rw_sc["auroc_mean"],
                    "within_std": rw_sc["auroc_std"],
                }
                print(f"  [S2 N=40 {mkey:10s}] Cross={rc_sc['auroc_mean']:.4f} | Within={rw_sc['auroc_mean']:.4f}")
                _clear_gpu()
            except Exception as exc:
                print(f"  [S2 N=40 {mkey:10s}] SKIPPED (offline cache miss): {exc}")
        res["s2_scaling_40sub"] = sc_out
        out_fp.write_text(json.dumps(res, indent=2))

    # 3H (C20): Compact N=40 Psychometric Generalization (r_SB, dz, SNR/SME, convergent r) on N2pc & ERN
    if task in ("N2pc", "ERN") and "psychometrics_compact_40sub" not in res:
        print(f"\n--- {task} (C20): Compact N=40 Psychometrics (r_SB, dz, SNR/SME, convergent r) ---")
        from .run_psychophysiology_expansion import _oof_decision_scores

        h_pm = extract_erpcore_human_epochs(recs, task)
        y_pm, s_pm = h_pm["y"], h_pm["subject_ids"]
        canon_sc = h_pm["scalar"].ravel().astype(np.float64)
        X_mvpa_pm = h_pm["epochs_50"].reshape(len(y_pm), -1)

        def _compact_pm(scores: np.ndarray, yv: np.ndarray, sv: np.ndarray, ref_sc: np.ndarray, seed: int = 42) -> dict[str, Any]:
            rng = np.random.default_rng(seed)
            usubs = sorted(np.unique(sv))
            n_s = len(usubs)
            s_diff = np.zeros(n_s); s_sme = np.zeros(n_s); s_ref = np.zeros(n_s)
            t_pools, nt_pools = [], []
            for i, sb in enumerate(usubs):
                m = sv == sb
                ts, nts = scores[m & (yv == 1)], scores[m & (yv == 0)]
                t_pools.append(ts); nt_pools.append(nts)
                s_diff[i] = float(np.mean(ts) - np.mean(nts))
                s_sme[i] = float(math.sqrt(np.var(ts, ddof=1) / max(len(ts), 1) + np.var(nts, ddof=1) / max(len(nts), 1)))
                s_ref[i] = float(np.mean(ref_sc[m & (yv == 1)]) - np.mean(ref_sc[m & (yv == 0)]))
            rsb = []
            for _ in range(300):
                h1, h2 = np.zeros(n_s), np.zeros(n_s)
                for i in range(n_s):
                    tp = rng.permutation(len(t_pools[i])); np_ = rng.permutation(len(nt_pools[i]))
                    ht, hn = len(tp) // 2, len(np_) // 2
                    h1[i] = np.mean(t_pools[i][tp[:ht]]) - np.mean(nt_pools[i][np_[:hn]])
                    h2[i] = np.mean(t_pools[i][tp[ht:]]) - np.mean(nt_pools[i][np_[hn:]])
                r_raw, _ = stats.pearsonr(h1, h2)
                if np.isfinite(r_raw) and (1.0 + r_raw) > 1e-6:
                    rsb.append(float(2.0 * r_raw / (1.0 + r_raw)))
            r_conv, p_conv = stats.pearsonr(s_diff, s_ref)
            return {
                "auroc_mean": float(np.mean([roc_auc_score(yv[sv == sb], scores[sv == sb]) for sb in usubs])),
                "r_sb_mean": float(np.mean(rsb)),
                "group_dz": float(np.mean(s_diff) / (np.std(s_diff, ddof=1) + 1e-12)),
                "snr_over_sme": float(abs(np.mean(s_diff)) / (math.sqrt(float(np.mean(s_sme ** 2))) + 1e-12)),
                "convergent_r": float(r_conv),
                "convergent_p": float(p_conv),
            }

        pm_out: dict[str, Any] = {}
        pm_out["Textbook_ERP_Scalar"] = _compact_pm(canon_sc, y_pm, s_pm, canon_sc)
        sc_wc, _ = _oof_decision_scores(X_mvpa_pm, y_pm, s_pm, mode="within_subject", clf="lda")
        sc_cc, _ = _oof_decision_scores(X_mvpa_pm, y_pm, s_pm, mode="cross_subject", clf="lda")
        pm_out["Within_Canonical_MVPA"] = _compact_pm(sc_wc, y_pm, s_pm, canon_sc)
        pm_out["Cross_Canonical_MVPA"] = _compact_pm(sc_cc, y_pm, s_pm, canon_sc)
        for mkey in ["ub_base", "reve_large"]:
            fpm = extract_fm_features(recs, model_key=mkey, tmin=cfg["fm_tmin"], duration=cfg["fm_duration"], batch_size=64)
            sc_wf, _ = _oof_decision_scores(fpm["X_struct"], fpm["y"], fpm["subject_ids"], mode="within_subject", clf="logreg")
            sc_cf, _ = _oof_decision_scores(fpm["X_struct"], fpm["y"], fpm["subject_ids"], mode="cross_subject", clf="logreg")
            pm_out[f"Within_{mkey}"] = _compact_pm(sc_wf, fpm["y"], fpm["subject_ids"], canon_sc)
            pm_out[f"Cross_{mkey}"] = _compact_pm(sc_cf, fpm["y"], fpm["subject_ids"], canon_sc)
            _clear_gpu()
        res["psychometrics_compact_40sub"] = pm_out
        print(f"  [C20 {task}] Done: {list(pm_out.keys())}")
        out_fp.write_text(json.dumps(res, indent=2))

    # 4. Paired TOST (+-0.02), FDR & Bayes Factors vs. Best Classical Baseline
    best_cl_within = max(res["classical"].items(), key=lambda kv: kv[1]["within_40sub"]["auroc_mean"])[0]
    best_cl_cross = max(res["classical"].items(), key=lambda kv: kv[1]["cross_40sub"]["auroc_mean"])[0]
    stats_out: dict[str, Any] = {"best_classical_within": best_cl_within, "best_classical_cross": best_cl_cross, "comparisons": {}}
    p_list, k_list = [], []
    for mkey, fmd in res["foundation_models_frozen"].items():
        sw = paired_full_stats(fmd["struct_within_40sub"]["per_subject_auroc"], res["classical"][best_cl_within]["within_40sub"]["per_subject_auroc"])
        sc = paired_full_stats(fmd["struct_cross_40sub"]["per_subject_auroc"], res["classical"][best_cl_cross]["cross_40sub"]["per_subject_auroc"])
        stats_out["comparisons"][f"{mkey}_within_vs_{best_cl_within}"] = sw
        stats_out["comparisons"][f"{mkey}_cross_vs_{best_cl_cross}"] = sc
        p_list.extend([sw["p_t"], sc["p_t"]])
        k_list.extend([f"{mkey}_within_vs_{best_cl_within}", f"{mkey}_cross_vs_{best_cl_cross}"])
    for kname, qv in zip(k_list, bh_fdr(p_list)):
        stats_out["comparisons"][kname]["q_fdr"] = qv
    res["paired_stats_tost_fdr_bf01"] = stats_out
    out_fp.write_text(json.dumps(res, indent=2))

    # Also compute full N=40 N170 2x2x2 factorial once inside P3 job so Figure 2A is 100% N=40 (with per-subject AUROCs for C16/C24)
    fac_fp = RESULTS_DIR / "n170_40sub_factorial.json"
    if task == "P3" and (recompute_probes or not fac_fp.exists()):
        from .run_psychophysiology_expansion import _extract_factorial_features
        r_n170 = load_erpcore_task("N170", subjects=list(range(1, 41)))
        cells = {}
        for b_on in [False, True]:
            for hf in [30.0, 75.0]:
                for r_on in [False, True]:
                    tg = f"Base{'1' if b_on else '0'}_LP{int(hf)}_Rob{'1' if r_on else '0'}"
                    Xf, yf, sf = _extract_factorial_features(r_n170, "N170", b_on, hf, r_on)
                    rc_f = evaluate_feature_matrix(Xf, yf, sf, mode="cross_subject")
                    rw_f = evaluate_feature_matrix(Xf, yf, sf, mode="within_subject")
                    cells[tg] = {
                        "baseline_on": b_on,
                        "h_freq": hf,
                        "robust_scaler_on": r_on,
                        "cross_auroc": rc_f["auroc_mean"],
                        "cross_std": rc_f["auroc_std"],
                        "within_auroc": rw_f["auroc_mean"],
                        "within_std": rw_f["auroc_std"],
                        "per_subject_cross": rc_f["per_subject_auroc"],
                        "per_subject_within": rw_f["per_subject_auroc"],
                    }
        def _mw(metric: str, **conds: Any) -> float:
            return float(np.mean([v[metric] for v in cells.values() if all(v[k] == val for k, val in conds.items())]))
        fac_fp.write_text(json.dumps({
            "n_subjects": len(r_n170),
            "cells": cells,
            "main_effects_cross": {
                "baseline_corr": _mw("cross_auroc", baseline_on=True) - _mw("cross_auroc", baseline_on=False),
                "lowpass_75_vs_30": _mw("cross_auroc", h_freq=75.0) - _mw("cross_auroc", h_freq=30.0),
                "robust_scaler": _mw("cross_auroc", robust_scaler_on=True) - _mw("cross_auroc", robust_scaler_on=False),
            },
            "main_effects_within": {
                "baseline_corr": _mw("within_auroc", baseline_on=True) - _mw("within_auroc", baseline_on=False),
                "lowpass_75_vs_30": _mw("within_auroc", h_freq=75.0) - _mw("within_auroc", h_freq=30.0),
                "robust_scaler": _mw("within_auroc", robust_scaler_on=True) - _mw("within_auroc", robust_scaler_on=False),
            },
        }, indent=2))
        print(f"SAVED N170 N=40 FACTORIAL -> {fac_fp}")

    print(f"DONE {task} -> {out_fp}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True, choices=["P3", "N2pc", "N170", "ERN", "LRP", "MMN", "N400"])
    parser.add_argument("--recompute-probes", action="store_true", help="Recompute frozen/classical probes under exact L-BFGS + grouped inner CV")
    args = parser.parse_args()
    run_task(args.task, recompute_probes=args.recompute_probes)


if __name__ == "__main__":
    main()
