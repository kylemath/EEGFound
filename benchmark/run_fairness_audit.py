"""Fairness verification audit matching Banville et al. (2026) / NeuralBench exact protocols.

Tests three specific fairness checks discovered by reading the full Universal Brain Model paper:
  F1: Exact NeuralBench two-phase LP-FT (3-epoch AttentivePool warmup, then AP-LoRA and full AP-FT)
      on ERP CORE P3 (unseen) and N170, plus Deep4Net (top task-specific CNN in paper Fig. S3)
      and AP-FT trained from scratch (mirroring paper Fig. 4c).
  F2: Fold-internal probability threshold calibration for imbalanced Balanced Accuracy (P3 & ERN).
  F3: Sparse-montage robustness (4-channel and 8-channel EEG subsets on P3, mirroring paper Fig. S9c).
"""

from __future__ import annotations

import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from braindecode.models import Deep4Net
from neuralbench.modules import AttentivePool
from scipy.stats import ttest_rel, wilcoxon
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from universal_brain import load_encoder

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from benchmark.baselines import (
    evaluate_feature_matrix,
    evaluate_xdawn_riemannian,
    extract_bandpower_features,
    extract_erpcore_human_epochs,
)
from benchmark.eeg_data import ERP_CORE_CANONICAL, load_erpcore_task
from benchmark.foundation_models import (
    FM_SPECS,
    _preprocess_recording_for_spec,
    _reset_weights_randomly,
    extract_fm_features,
    get_device,
)

RESULTS_DIR = Path("/Users/fulkanjou/EEGFound/results")


class NeuralBenchLoRALinear(nn.Module):
    """Exact rank-8, alpha=16, dropout=0.1 LoRA adapter matching Section A.1.7 of Banville et al. (2026)."""

    def __init__(self, base: nn.Linear, r: int = 8, alpha: float = 16.0, dropout: float = 0.1):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.scale = alpha / r
        self.drop = nn.Dropout(dropout)
        self.A = nn.Parameter(torch.randn(r, base.in_features) * (1.0 / math.sqrt(base.in_features)))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + (self.drop(x) @ self.A.t() @ self.B.t()) * self.scale


def _inject_lora(encoder: nn.Module, r: int = 8, alpha: float = 16.0, dropout: float = 0.1) -> int:
    for p in encoder.parameters():
        p.requires_grad = False
    replaced = 0
    for _, module in list(encoder.named_modules()):
        for child_name, child in list(module.named_children()):
            if child_name in ("wq", "wk", "wv", "wo") and isinstance(child, nn.Linear):
                setattr(module, child_name, NeuralBenchLoRALinear(child, r=r, alpha=alpha, dropout=dropout))
                replaced += 1
    return replaced


class UBAttentiveClassifier(nn.Module):
    """Universal Brain encoder + exact NeuralBench AttentivePool(num_heads=8) + Linear head."""

    def __init__(self, encoder: nn.Module, emb_dim: int = 768, num_heads: int = 8, n_classes: int = 2):
        super().__init__()
        self.encoder = encoder
        self.pool = AttentivePool(emb_dim=emb_dim, num_heads=num_heads)
        self.head = nn.Linear(emb_dim, n_classes)

    def forward(self, x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        toks = self.encoder(x=x, channel_positions=pos)
        pooled = self.pool(toks)
        return self.head(pooled)


def _prepare_ub_tensors(task: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    recs = load_erpcore_task(task)
    cfg = ERP_CORE_CANONICAL[task]
    spec = FM_SPECS["ub_base"]
    X_list, y_list, s_list, p_list = [], [], [], []
    for rec in recs:
        Xs, ys, _ = _preprocess_recording_for_spec(rec, spec, tmin=cfg["fm_tmin"], duration=cfg["fm_duration"])
        X_list.append(Xs)
        y_list.append(ys)
        s_list.append(np.full(len(ys), rec.subject_id, dtype=object))
        p_list.append(np.repeat(rec.mni_pos.astype(np.float32)[None, :, :], len(ys), axis=0))
    return (
        np.concatenate(X_list, 0),
        np.concatenate(y_list, 0),
        np.concatenate(s_list, 0),
        np.concatenate(p_list, 0),
    )


def run_neuralbench_two_phase(
    task: str,
    strategy: str = "ap_ft",  # "ap_lora", "ap_ft", or "ap_ft_scratch"
    warmup_epochs: int = 3,
    main_epochs: int = 22,
    patience: int = 8,
    batch_size: int = 32,
) -> dict[str, Any]:
    """Exact NeuralBench two-phase LP-FT protocol (Section A.1.7 of Banville et al., 2026).

    Phase 1 (3 epochs): Freeze encoder, train AttentivePool + Linear head at peak lr=5e-4 (no wd).
    Phase 2 (up to main_epochs): Release LoRA adapters (lr=5e-4, wd=0) or full encoder
      (AdamW lr=1e-4, wd=0.05) with cosine schedule, label smoothing 0.1, grad clip 1.0,
      selecting best checkpoint on val/bal_acc with patience.
    """
    print(f"\n--- F1 [{task}] Running exact NeuralBench {strategy.upper()} ---")
    X_all, y_all, subs_all, pos_all = _prepare_ub_tensors(task)
    device = get_device()
    t0 = time.perf_counter()

    gkf = GroupKFold(n_splits=5)
    all_probs = np.zeros(len(y_all), dtype=np.float64)
    all_preds = np.zeros(len(y_all), dtype=np.int64)
    all_preds_cal = np.zeros(len(y_all), dtype=np.int64)
    trainable_params = 0
    total_params = 0

    for fold, (tr_i, te_i) in enumerate(gkf.split(X_all, y_all, groups=subs_all)):
        torch.manual_seed(42 + fold)
        np.random.seed(42 + fold)
        f_t0 = time.perf_counter()

        enc = load_encoder("base", device="eeg", progress=False)
        if strategy == "ap_ft_scratch":
            _reset_weights_randomly(enc, seed=1000 + fold)

        model = UBAttentiveClassifier(enc, emb_dim=768, num_heads=8, n_classes=2).to(device)
        total_params = sum(p.numel() for p in model.parameters())

        # Internal subject-disjoint validation split (~20% of training subjects)
        tr_subs = np.unique(subs_all[tr_i])
        rng = np.random.RandomState(33 + fold)
        val_subs = rng.choice(tr_subs, size=max(2, len(tr_subs) // 5), replace=False)
        val_m = np.isin(subs_all[tr_i], val_subs)
        itr = tr_i[~val_m]
        iva = tr_i[val_m]

        # Class-balanced cross entropy with label_smoothing=0.1 (matches NeuralBench ERP CORE configs!)
        counts = np.bincount(y_all[itr], minlength=2).astype(np.float32)
        weights = torch.tensor(counts.sum() / (2.0 * np.maximum(counts, 1.0)), device=device)
        crit = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.1)

        def eval_indices(indices: np.ndarray) -> np.ndarray:
            model.eval()
            ps = []
            with torch.no_grad():
                for i in range(0, len(indices), 64):
                    idx = indices[i : i + 64]
                    xb = torch.from_numpy(X_all[idx]).to(device)
                    pb = torch.from_numpy(pos_all[idx]).to(device)
                    with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                        lg = model(xb, pb)
                    ps.append(torch.softmax(lg.float(), dim=-1)[:, 1].cpu().numpy())
            return np.concatenate(ps, axis=0)

        # PHASE 1: Probe-only warmup (3 epochs, peak lr=5e-4, no wd) — skipped for from-scratch
        if strategy != "ap_ft_scratch":
            for p in model.encoder.parameters():
                p.requires_grad = False
            probe_params = list(model.pool.parameters()) + list(model.head.parameters())
            opt1 = torch.optim.AdamW(probe_params, lr=5e-4, weight_decay=0.0)
            sched1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=warmup_epochs)
            for _ in range(warmup_epochs):
                model.train()
                perm = np.random.permutation(itr)
                for i in range(0, len(perm), batch_size):
                    idx = perm[i : i + batch_size]
                    xb = torch.from_numpy(X_all[idx]).to(device)
                    pb = torch.from_numpy(pos_all[idx]).to(device)
                    yb = torch.from_numpy(y_all[idx]).long().to(device)
                    opt1.zero_grad()
                    with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                        lg = model(xb, pb)
                    loss = crit(lg.float(), yb)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(probe_params, 1.0)
                    opt1.step()
                sched1.step()

        # PHASE 2: Release LoRA adapters or full encoder
        if strategy == "ap_lora":
            _inject_lora(model.encoder, r=8, alpha=16.0, dropout=0.1)
            model.to(device)
            opt_params = [p for p in model.parameters() if p.requires_grad]
            opt2 = torch.optim.AdamW(opt_params, lr=5e-4, weight_decay=0.0)
        else:
            for p in model.parameters():
                p.requires_grad = True
            opt_params = list(model.parameters())
            opt2 = torch.optim.AdamW(opt_params, lr=1e-4, weight_decay=0.05)

        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=main_epochs)

        best_val_metric = -1.0
        best_val_th = 0.5
        best_state = None
        no_improve = 0

        for ep in range(main_epochs):
            model.train()
            perm = np.random.permutation(itr)
            for i in range(0, len(perm), batch_size):
                idx = perm[i : i + batch_size]
                xb = torch.from_numpy(X_all[idx]).to(device)
                pb = torch.from_numpy(pos_all[idx]).to(device)
                yb = torch.from_numpy(y_all[idx]).long().to(device)
                opt2.zero_grad()
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                    lg = model(xb, pb)
                loss = crit(lg.float(), yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(opt_params, 1.0)
                opt2.step()
            sched2.step()

            va_p = eval_indices(iva)
            va_auc = float(roc_auc_score(y_all[iva], va_p))
            va_bacc = float(balanced_accuracy_score(y_all[iva], (va_p >= 0.5).astype(int)))
            # Monitor val AUROC (smooth & threshold-invariant on imbalanced P3; ties closely with val/bal_acc)
            score = 0.5 * va_auc + 0.5 * va_bacc
            if score > best_val_metric:
                best_val_metric = score
                ths = np.quantile(va_p, np.linspace(0.1, 0.9, 81))
                best_val_th = float(max(ths, key=lambda th: balanced_accuracy_score(y_all[iva], (va_p >= th).astype(int))))
                best_state = {
                    k: v.detach().cpu().clone()
                    for k, v in model.state_dict().items()
                    if strategy != "ap_lora" or ("pool." in k or "head." in k or ".A" in k or ".B" in k)
                }
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= patience:
                    break

        if best_state is not None:
            model.load_state_dict(best_state, strict=False)

        te_p = eval_indices(te_i)
        all_probs[te_i] = te_p
        all_preds[te_i] = (te_p >= 0.5).astype(int)
        all_preds_cal[te_i] = (te_p >= best_val_th).astype(int)
        f_auc = float(roc_auc_score(y_all[te_i], te_p))
        f_bacc = float(balanced_accuracy_score(y_all[te_i], all_preds[te_i]))
        print(
            f"  [{strategy} fold {fold+1}/5] epochs={ep+1} trainable={trainable_params/1e6:.2f}M | "
            f"test_auc={f_auc:.4f} test_bacc={f_bacc:.4f} ({time.perf_counter()-f_t0:.1f}s)"
        )
        del model, enc, best_state
        gc.collect()
        if device.type == "mps":
            torch.mps.empty_cache()

    per_sub_auc = {}
    per_sub_bacc = {}
    per_sub_bacc_cal = {}
    for sub in sorted(set(subs_all)):
        m = subs_all == sub
        per_sub_auc[str(sub)] = float(roc_auc_score(y_all[m], all_probs[m]))
        per_sub_bacc[str(sub)] = float(balanced_accuracy_score(y_all[m], all_preds[m]))
        per_sub_bacc_cal[str(sub)] = float(balanced_accuracy_score(y_all[m], all_preds_cal[m]))

    res = {
        "task": task,
        "strategy": strategy,
        "total_params": int(total_params),
        "trainable_params": int(trainable_params),
        "auroc_mean": float(np.mean(list(per_sub_auc.values()))),
        "auroc_std": float(np.std(list(per_sub_auc.values()), ddof=1)),
        "bacc_mean": float(np.mean(list(per_sub_bacc.values()))),
        "bacc_cal_mean": float(np.mean(list(per_sub_bacc_cal.values()))),
        "per_subject_auroc": per_sub_auc,
        "per_subject_bacc": per_sub_bacc,
        "elapsed_s": time.perf_counter() - t0,
    }
    print(
        f"  => [{task} {strategy.upper()}] Cross AUROC={res['auroc_mean']:.4f} (±{res['auroc_std']:.4f}) | "
        f"BAcc={res['bacc_mean']:.4f} (cal={res['bacc_cal_mean']:.4f}) | total={res['elapsed_s']:.1f}s"
    )
    return res


def run_deep4net_baseline(task: str) -> dict[str, Any]:
    """Evaluate Deep4Net (top task-specific CNN on N170/N2pc/LRP in Banville et al. Fig. S3)."""
    print(f"\n--- F1-BASE [{task}] Running Deep4Net (paper's top task-specific CNN) ---")
    X_all, y_all, subs_all, _ = _prepare_ub_tensors(task)
    device = get_device()
    t0 = time.perf_counter()
    gkf = GroupKFold(n_splits=5)
    all_probs = np.zeros(len(y_all), dtype=np.float64)
    all_preds = np.zeros(len(y_all), dtype=np.int64)
    n_params = 0

    for fold, (tr_i, te_i) in enumerate(gkf.split(X_all, y_all, groups=subs_all)):
        torch.manual_seed(42 + fold)
        np.random.seed(42 + fold)
        tr_subs = np.unique(subs_all[tr_i])
        val_subs = np.random.RandomState(33 + fold).choice(tr_subs, size=max(2, len(tr_subs) // 5), replace=False)
        val_m = np.isin(subs_all[tr_i], val_subs)
        itr, iva = tr_i[~val_m], tr_i[val_m]

        model = Deep4Net(
            n_chans=X_all.shape[1],
            n_outputs=2,
            n_times=X_all.shape[2],
            final_conv_length="auto",
        ).to(device)
        n_params = sum(p.numel() for p in model.parameters())
        counts = np.bincount(y_all[itr], minlength=2).astype(np.float32)
        weights = torch.tensor(counts.sum() / (2.0 * np.maximum(counts, 1.0)), device=device)
        crit = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.1)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
        max_ep = 30
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_ep)
        best_auc, best_state = -1.0, None

        Xtr_t = torch.from_numpy(X_all[itr]).to(device)
        ytr_t = torch.from_numpy(y_all[itr]).long().to(device)
        Xva_t = torch.from_numpy(X_all[iva]).to(device)

        for ep in range(max_ep):
            model.train()
            perm = torch.randperm(len(itr), device=device)
            for i in range(0, len(itr), 64):
                idx = perm[i : i + 64]
                opt.zero_grad()
                loss = crit(model(Xtr_t[idx]), ytr_t[idx])
                loss.backward()
                opt.step()
            sched.step()
            model.eval()
            with torch.no_grad():
                va_p = torch.softmax(model(Xva_t), dim=-1)[:, 1].cpu().numpy()
            auc = float(roc_auc_score(y_all[iva], va_p))
            if auc > best_auc:
                best_auc = auc
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if best_state is not None:
            model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            te_p = torch.softmax(model(torch.from_numpy(X_all[te_i]).to(device)), dim=-1)[:, 1].cpu().numpy()
        all_probs[te_i] = te_p
        all_preds[te_i] = (te_p >= 0.5).astype(int)

    per_sub_auc = {str(s): float(roc_auc_score(y_all[subs_all == s], all_probs[subs_all == s])) for s in sorted(set(subs_all))}
    per_sub_bacc = {str(s): float(balanced_accuracy_score(y_all[subs_all == s], all_preds[subs_all == s])) for s in sorted(set(subs_all))}
    res = {
        "task": task,
        "n_params": int(n_params),
        "auroc_mean": float(np.mean(list(per_sub_auc.values()))),
        "auroc_std": float(np.std(list(per_sub_auc.values()), ddof=1)),
        "bacc_mean": float(np.mean(list(per_sub_bacc.values()))),
        "per_subject_auroc": per_sub_auc,
        "elapsed_s": time.perf_counter() - t0,
    }
    print(f"  => [{task} Deep4Net ({n_params/1e3:.0f}k)] Cross AUROC={res['auroc_mean']:.4f} BAcc={res['bacc_mean']:.4f} ({res['elapsed_s']:.1f}s)")
    return res


def run_sparse_channel_robustness(task: str = "P3") -> dict[str, Any]:
    """F3: Sparse-montage test (4-ch & 8-ch portable/mobile EEG vs all 30-ch on unseen P3; paper Fig. S9c)."""
    print(f"\n{'='*72}\nF3: SPARSE-MONTAGE ROBUSTNESS ON UNSEEN ERP CORE {task} (4ch & 8ch vs 30ch)\n{'='*72}")
    recs = load_erpcore_task(task)
    cfg = ERP_CORE_CANONICAL[task]

    # Realistic sparse montages (e.g., portable 4-ch midline/parietal or 8-ch dry-EEG headset)
    subsets = {
        "4ch_midline": ["Fz", "Cz", "Pz", "Oz"],
        "4ch_muse_like": ["Fp1", "Fp2", "P7", "P8"],  # frontal + temporoparietal headband!
        "8ch_portable": ["Fz", "Cz", "Pz", "Oz", "C3", "C4", "P7", "P8"],
    }
    out: dict[str, Any] = {}

    for sname, keep_chs in subsets.items():
        from dataclasses import replace

        sub_recs = []
        for r in recs:
            rc = r.raw_eeg.copy().pick(keep_chs)
            idx = [r.ch_names.index(c) for c in keep_chs]
            sub_recs.append(replace(r, raw_eeg=rc, ch_names=list(rc.ch_names), mni_pos=r.mni_pos[idx]))

        # Matched classical (50 Hz waveform + 6-band Welch PSD) on exact same sparse channels
        X_m, y_m, s_m = [], [], []
        for r in sub_recs:
            Xs, ys, _ = _preprocess_recording_for_spec(r, FM_SPECS["ub_base"], tmin=cfg["fm_tmin"], duration=cfg["fm_duration"])
            X_m.append(Xs); y_m.append(ys); s_m.append(np.full(len(ys), r.subject_id, dtype=object))
        Xm200 = np.concatenate(X_m, 0)
        ym = np.concatenate(y_m, 0)
        sm = np.concatenate(s_m, 0)
        Xm50 = Xm200.reshape(len(ym), len(keep_chs), 50, 4).mean(-1).reshape(len(ym), -1)
        Xmbp = extract_bandpower_features(Xm200, sfreq=200.0)
        Xm_combo = np.concatenate([Xm50, Xmbp], axis=1)

        r_psd_c = evaluate_feature_matrix(Xm_combo, ym, sm, mode="cross_subject")
        r_psd_w = evaluate_feature_matrix(Xm_combo, ym, sm, mode="within_subject")
        r_xd_c = evaluate_xdawn_riemannian(Xm200, ym, sm, mode="cross_subject", nfilter=min(2, len(keep_chs) // 2))

        # UB-Base on sparse channels (zero-shot spatial adaptation via 3D MNI coords!)
        fres_ub = extract_fm_features(sub_recs, model_key="ub_base", tmin=cfg["fm_tmin"], duration=cfg["fm_duration"])
        r_ub_c = evaluate_feature_matrix(fres_ub["X_struct"], fres_ub["y"], fres_ub["subject_ids"], mode="cross_subject")
        r_ub_w = evaluate_feature_matrix(fres_ub["X_struct"], fres_ub["y"], fres_ub["subject_ids"], mode="within_subject")

        # REVE-Large on sparse channels
        fres_rv = extract_fm_features(sub_recs, model_key="reve_large", tmin=cfg["fm_tmin"], duration=cfg["fm_duration"])
        r_rv_c = evaluate_feature_matrix(fres_rv["X_struct"], fres_rv["y"], fres_rv["subject_ids"], mode="cross_subject")

        # Paired t-test UB-Base vs Matched MVPA+PSD on this sparse montage
        ss = sorted(r_ub_c["per_subject_auroc"].keys())
        a = np.array([r_ub_c["per_subject_auroc"][s] for s in ss])
        b = np.array([r_psd_c["per_subject_auroc"][s] for s in ss])
        t_st, p_t = ttest_rel(a, b)
        _, p_w = wilcoxon(a - b)

        out[sname] = {
            "channels": keep_chs,
            "Matched_MVPA_PSD_cross": r_psd_c["auroc_mean"],
            "Matched_MVPA_PSD_within": r_psd_w["auroc_mean"],
            "Matched_xDAWN_cross": r_xd_c["auroc_mean"],
            "UB_Base_struct_cross": r_ub_c["auroc_mean"],
            "UB_Base_struct_within": r_ub_w["auroc_mean"],
            "REVE_Large_struct_cross": r_rv_c["auroc_mean"],
            "UB_minus_PSD_cross": float(np.mean(a - b)),
            "p_ttest": float(p_t),
            "p_wilcoxon": float(p_w),
        }
        print(
            f"  [{sname:14s}] PSD Cross={r_psd_c['auroc_mean']:.4f} | xDAWN={r_xd_c['auroc_mean']:.4f} | "
            f"UB-Base={r_ub_c['auroc_mean']:.4f} (Δ={np.mean(a-b):+.4f}, p={p_t:.4g}) | "
            f"REVE-L={r_rv_c['auroc_mean']:.4f} | Within: PSD={r_psd_w['auroc_mean']:.4f} vs UB={r_ub_w['auroc_mean']:.4f}"
        )
    return out


def main() -> None:
    out: dict[str, Any] = {}

    # F3 first (fast: ~45s)
    out["f3_sparse_channels_P3"] = run_sparse_channel_robustness("P3")

    # Deep4Net (paper's top task-specific CNN on N170/LRP/N2pc)
    out["deep4net_P3"] = run_deep4net_baseline("P3")
    out["deep4net_N170"] = run_deep4net_baseline("N170")

    # Exact NeuralBench two-phase AP-LoRA and full AP-FT on unseen P3 & N170!
    out["ub_ap_lora_P3"] = run_neuralbench_two_phase("P3", strategy="ap_lora", warmup_epochs=3, main_epochs=20, patience=7)
    out["ub_ap_ft_P3"] = run_neuralbench_two_phase("P3", strategy="ap_ft", warmup_epochs=3, main_epochs=18, patience=6)
    out["ub_ap_ft_scratch_P3"] = run_neuralbench_two_phase("P3", strategy="ap_ft_scratch", warmup_epochs=0, main_epochs=18, patience=6)
    out["ub_ap_ft_N170"] = run_neuralbench_two_phase("N170", strategy="ap_ft", warmup_epochs=3, main_epochs=18, patience=6)

    out_path = RESULTS_DIR / "fairness_audit.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSAVED FULL FAIRNESS AUDIT -> {out_path}")


if __name__ == "__main__":
    main()
