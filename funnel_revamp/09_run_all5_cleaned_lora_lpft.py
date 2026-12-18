"""Eliminate the "Frozen-Backbone Handicap" Objection Across All 5 Foundation Models.

Executes four decisive warmup-guarded two-phase fine-tuning (LoRA r=8 & LP-FT) benchmarks
on 100% real empirical BIDS / PhysioNet EEG recordings with mandatory incremental
checkpointing after EVERY (regime, model) finishes:

  1. Benchmark 1 — Symmetric Railed-Guarded EOG-Regressed N2pc (N = 40, 5-Fold Cross-Participant):
     - Railed-channel guard (>500 uV SD spherical-spline interpolation) + passband-matched 0.3-30 Hz
       OLS VEOG/HEOG regression (from funnel_revamp/01_compute_neuro_signals.py).
     - Symmetric EOG-regressed classical baselines: EEGNet (Matched 0.1-75 Hz), Matched Linear+PSD,
       Recentered xDAWN + Riemann, and Canonical MVPA.
     - Symmetric EOG-regressed frozen structured linear probes for all 5 FMs.
     - Warmup-guarded two-phase adaptation across all 5 FMs:
       * Universal-Brain (`ub_base_aplora`, Q=4 dipole-preserving multi-query cross-attention readout + LoRA r=8)
       * REVE-Large (`reve_large_lplora`, LoRA r=8)
       * LUNA-Huge (`luna_huge_lplora`, LoRA r=8)
       * CBraMod (`cbramod_lpft`, full LP-FT)
       * LaBraM (`labram_lpft`, full LP-FT)

  2. Benchmark 2 — Passive Auditory MMN (39,227 Trials, N = 32 Train -> Strict N = 8 Unseen Holdout):
     - Tests whether warmup-guarded two-phase adaptation (LoRA / LP-FT) rescues foundation models
       on response-free focal transients (FCz 125-225 ms), comparing directly against zero-pretraining
       EEGNet (Matched 0.1-75 Hz), Recentered xDAWN, and Matched Linear+PSD on the exact N = 8 unseen
       participants (0% pretraining leakage across all 5 FMs, including Universal-Brain).

  3. Benchmark 3 — 21-Channel Motor-Strip Surface Laplacian CSD PhysioNet EEGBCI (N = 83 Train -> N = 20 Unseen Holdout):
     - Warmup-guarded two-phase LoRA adaptation (`ub_base_aplora` with Q=4 multi-query readout + LoRA r=8,
       and `luna_huge_lplora` with LoRA r=8) on full-cap spherical-spline CSD cropped to the 21-channel
       sensorimotor strip, testing whether LoRA rescues LUNA-Huge on radial Surface Laplacian signals and
       whether adapted Universal-Brain surpasses Recentered Filter-Bank Riemannian (0.709) & CBraMod LP-FT (0.714/0.715).

  4. Benchmark 4 — Symmetric Railed-Guarded EOG-Regressed P3 (N = 40, 5-Fold Cross-Participant):
     - Warmup-guarded two-phase adaptation (`ub_base_aplora` Q=4 + LoRA, `reve_large_lplora`,
       `luna_huge_lplora`, `cbramod_lpft`, `labram_lpft`), plus symmetric EOG-regressed frozen probes
       and classical baselines (EEGNet Matched, Matched Linear+PSD, Recentered xDAWN).

Output:
  /Users/fulkanjou/EEGFound/funnel_revamp/results/all5_cleaned_adaptation_v1.json
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

import mne
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmark.baselines import (
    evaluate_eegnet,
    evaluate_feature_matrix,
    evaluate_xdawn_riemannian,
    extract_bandpower_features,
    extract_erpcore_human_epochs,
)
from benchmark.eeg_data import (
    ERP_CORE_CANONICAL,
    ERP_CORE_ROOT,
    NEURALBENCH_TEST_SUBJECTS,
    SubjectRecording,
    load_eegbci_motor_imagery,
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
    _make_sensorimotor_recs,
    paired_full_stats,
)
from benchmark.run_round2_revision import (
    MultiQueryAttentiveProbe,
    recenter_epochs_per_subject,
)
from benchmark.run_vulcan_erpcore_task import _ece_binary

mne.set_log_level("ERROR")

OUT_PATH = ROOT / "funnel_revamp" / "results" / "all5_cleaned_adaptation_v1.json"
RESULTS_DIR = ROOT / "results"

# ---------------------------------------------------------------------------
# MPS Compatibility Patch for F.scaled_dot_product_attention with dropout > 0
# (Required ONLY on Apple Silicon MPS during LUNA-Huge training mode where PyTorch's
# native MPS SDPA kernel raises `scaled_dot_product_attention for MPS does not support dropout`.)
# Mathematically exact scaled dot-product attention with dropout.
# ---------------------------------------------------------------------------
_ORIG_SDPA = F.scaled_dot_product_attention


def _mps_safe_sdpa(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attn_mask: torch.Tensor | None = None,
    dropout_p: float = 0.0,
    is_causal: bool = False,
    scale: float | None = None,
    **kwargs: Any,
) -> torch.Tensor:
    if query.device.type == "mps" and dropout_p > 0.0:
        L, S = query.size(-2), key.size(-2)
        scale_factor = (1.0 / math.sqrt(query.size(-1))) if scale is None else scale
        attn_weight = (query @ key.transpose(-2, -1)) * scale_factor
        if is_causal:
            causal_mask = torch.ones(L, S, dtype=torch.bool, device=query.device).tril(diagonal=0)
            attn_weight = attn_weight.masked_fill(~causal_mask, float("-inf"))
        if attn_mask is not None:
            if attn_mask.dtype == torch.bool:
                attn_weight = attn_weight.masked_fill(~attn_mask, float("-inf"))
            else:
                attn_weight = attn_weight + attn_mask
        attn_weight = torch.softmax(attn_weight, dim=-1)
        attn_weight = torch.dropout(attn_weight, dropout_p, train=True)
        return attn_weight @ value
    return _ORIG_SDPA(
        query,
        key,
        value,
        attn_mask=attn_mask,
        dropout_p=dropout_p,
        is_causal=is_causal,
        scale=scale,
        **kwargs,
    )


F.scaled_dot_product_attention = _mps_safe_sdpa


# ---------------------------------------------------------------------------
# Memory & Incremental JSON Checkpointing Utilities
# ---------------------------------------------------------------------------

def clear_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif torch.backends.mps.is_available():
        torch.mps.empty_cache()


def load_checkpoint() -> dict[str, Any]:
    if OUT_PATH.exists():
        return json.loads(OUT_PATH.read_text())
    return {
        "metadata": {
            "script": "funnel_revamp/09_run_all5_cleaned_lora_lpft.py",
            "device": str(get_device()),
            "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
            "zero_simulated_data": True,
        }
    }


def save_checkpoint(data: dict[str, Any]) -> None:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = OUT_PATH.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(data, indent=2) + "\n")
    tmp_path.replace(OUT_PATH)


def _assert_finite_dict(d: dict[str, float], label: str) -> None:
    for k, v in d.items():
        if not np.isfinite(v):
            raise ValueError(f"Non-finite AUROC detected in {label} for subject {k}: {v}")


def _summary_from_per_sub(
    per_sub: dict[str, float],
    elapsed_s: float = 0.0,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    _assert_finite_dict(per_sub, "per_subject_auroc")
    vals = [float(per_sub[k]) for k in sorted(per_sub.keys())]
    n = len(vals)
    sd = float(np.std(vals, ddof=1)) if n > 1 else 0.0
    sem = float(sd / math.sqrt(n)) if n > 1 else 0.0
    res: dict[str, Any] = {
        "n_subjects": n,
        "auroc_mean": float(np.mean(vals)),
        "auroc_std": sd,
        "auroc_sem": sem,
        "elapsed_s": float(elapsed_s),
        "per_subject_auroc": {k: float(per_sub[k]) for k in sorted(per_sub.keys())},
    }
    if extra:
        res.update(extra)
    return res


def _compact_paired_stats(a_sub: dict[str, float], b_sub: dict[str, float]) -> dict[str, Any]:
    keys = sorted(set(a_sub) & set(b_sub))
    vals_a = np.array([a_sub[k] for k in keys], dtype=np.float64)
    vals_b = np.array([b_sub[k] for k in keys], dtype=np.float64)
    n = len(keys)
    if np.allclose(vals_a, vals_b, atol=1e-15):
        return {
            "n": int(n),
            "mean_a": float(np.mean(vals_a)),
            "sem_a": float(np.std(vals_a, ddof=1) / math.sqrt(n)),
            "mean_b": float(np.mean(vals_b)),
            "sem_b": float(np.std(vals_b, ddof=1) / math.sqrt(n)),
            "diff_mean": 0.0,
            "diff_sem": 0.0,
            "dz": 0.0,
            "t_stat": 0.0,
            "p_t": 1.0,
            "p_wilcoxon": 1.0,
            "ci95_low": 0.0,
            "ci95_high": 0.0,
            "bf01_null_over_alt": 1.0,
        }
    st = paired_full_stats(a_sub, b_sub)
    return {
        "n": int(st["n"]),
        "mean_a": float(st["mean_a"]),
        "sem_a": float(np.std(vals_a, ddof=1) / math.sqrt(n)),
        "mean_b": float(st["mean_b"]),
        "sem_b": float(np.std(vals_b, ddof=1) / math.sqrt(n)),
        "diff_mean": float(st["diff_mean"]),
        "diff_sem": float(st["diff_sd"] / math.sqrt(n)),
        "dz": float(st["dz"]),
        "t_stat": float(st["t_stat"]) if math.isfinite(float(st["t_stat"])) else 0.0,
        "p_t": float(st["p_t"]) if math.isfinite(float(st["p_t"])) else 1.0,
        "p_wilcoxon": float(st["p_wilcoxon"]) if math.isfinite(float(st["p_wilcoxon"])) else 1.0,
        "ci95_low": float(st["ci95_low"]),
        "ci95_high": float(st["ci95_high"]),
        "bf01_null_over_alt": float(st["bf01"]) if math.isfinite(float(st["bf01"])) else 1.0,
    }


# ---------------------------------------------------------------------------
# Railed-Channel Guard + Passband-Matched (0.3-30 Hz) OLS EOG Regression
# (Exact neurophysiological cleaning from funnel_revamp/01_compute_neuro_signals.py)
# ---------------------------------------------------------------------------

def _interpolate_railed_channels(
    raw: mne.io.BaseRaw, threshold_uv: float = 500.0
) -> tuple[mne.io.BaseRaw, list[str]]:
    """Detect and 3D spherical-spline interpolate railed/disconnected scalp channels (>500 uV SD)."""
    raw_hp = raw.copy().filter(0.1, None, verbose=False)
    stds_uv = np.std(raw_hp.get_data(), axis=1) * 1e6
    bads = [ch for ch, sd in zip(raw.ch_names, stds_uv) if sd > threshold_uv and ch not in ("P9", "P10")]
    if not bads:
        return raw, []
    out = raw.copy()
    out.info["bads"] = list(bads)
    out.interpolate_bads(reset_bads=True, verbose=False)
    return out, bads


def build_railed_guarded_eog_regressed_recs(
    recs: list[SubjectRecording], task: str
) -> tuple[list[SubjectRecording], dict[str, Any]]:
    """Apply >500 uV SD spherical-spline railed-channel guard + passband-matched 0.3-30 Hz OLS EOG regression."""
    folder_task = "ERN" if task == "LRP" else task
    clean_recs: list[SubjectRecording] = []
    interpolated_log: dict[str, list[str]] = {}

    for r in recs:
        set_fp = ERP_CORE_ROOT / folder_task / r.subject_id / "eeg" / f"{r.subject_id}_task-{folder_task}_eeg.set"
        raw_full = mne.io.read_raw_eeglab(str(set_fp), preload=True, verbose=False)
        raw_eog = raw_full.copy().filter(0.3, 30.0, verbose=False)
        ch_up = {c.upper(): c for c in raw_eog.ch_names}
        eog_sigs = []
        if "HEOG_LEFT" in ch_up and "HEOG_RIGHT" in ch_up:
            eog_sigs.append(
                raw_eog.get_data(picks=[ch_up["HEOG_LEFT"]])[0]
                - raw_eog.get_data(picks=[ch_up["HEOG_RIGHT"]])[0]
            )
        if "VEOG_LOWER" in ch_up and "FP2" in ch_up:
            eog_sigs.append(
                raw_eog.get_data(picks=[ch_up["FP2"]])[0]
                - raw_eog.get_data(picks=[ch_up["VEOG_LOWER"]])[0]
            )

        # 1. Spherical-spline interpolate railed sensors (>500 uV SD, e.g. P3 sub-039 Oz = 8.2 mV, N2pc sub-029/030 F8)
        raw_guarded, bads = _interpolate_railed_channels(r.raw_eeg, threshold_uv=500.0)
        if bads:
            interpolated_log[r.subject_id] = bads

        # 2. Fit OLS EOG regression strictly on passband-matched (0.3-30 Hz) scalp signals, subtract from broadband >=0.1 Hz
        raw_clean_base = raw_guarded.copy().filter(0.1, None, verbose=False)
        if eog_sigs:
            E = np.vstack(eog_sigs)
            X_fit = raw_guarded.copy().filter(0.3, 30.0, verbose=False).get_data()
            X_full = raw_clean_base.get_data()
            t_min = min(E.shape[1], X_fit.shape[1], X_full.shape[1])
            Ec = E[:, :t_min] - E[:, :t_min].mean(axis=1, keepdims=True)
            X_fit_c = X_fit[:, :t_min] - X_fit[:, :t_min].mean(axis=1, keepdims=True)
            beta = np.linalg.lstsq(Ec.T, X_fit_c.T, rcond=None)[0]  # (K, C)
            S_clean = X_full[:, :t_min] - beta.T @ Ec
            info_c = raw_clean_base.info.copy()
            raw_clean_base = mne.io.RawArray(S_clean, info_c, verbose=False)
            raw_clean_base.set_montage(r.raw_eeg.get_montage(), verbose=False)

        clean_recs.append(
            SubjectRecording(
                subject_id=r.subject_id,
                subject_num=r.subject_num,
                raw_eeg=raw_clean_base,
                event_times_s=r.event_times_s.copy(),
                labels=r.labels.copy(),
                ch_names=list(r.ch_names),
                mni_pos=r.mni_pos.copy(),
                blink_flags=r.blink_flags,
                meta=dict(r.meta),
            )
        )
        del raw_full, raw_eog, raw_guarded
    clear_memory()
    return clean_recs, {"interpolated_railed_channels": interpolated_log, "n_interpolated_subjects": len(interpolated_log)}


# ---------------------------------------------------------------------------
# Unified Warmup-Guarded Two-Phase Adaptation Engine (5-Fold CV & Fixed Holdout)
# ---------------------------------------------------------------------------

def _preprocess_dataset_for_fm(
    recs: list[SubjectRecording],
    model_key: str,
    tmin: float,
    duration: float,
    use_robust_for_100uv: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str] | None, dict[str, Any]]:
    spec = copy.deepcopy(FM_SPECS[model_key])
    if use_robust_for_100uv and spec["scaler"] == "scale_100uv":
        spec["scaler"] = "robust"
        spec["clamp"] = 20.0
    fam = spec["family"]

    ch_names = recs[0].ch_names
    labram_keep_idx: list[int] | None = None
    labram_chs: list[str] | None = None
    if fam == "labram":
        vocab = set(LABRAM_CHANNEL_ORDER)
        labram_keep_idx = [i for i, c in enumerate(ch_names) if c.upper() in vocab]
        labram_chs = [ch_names[i].upper() for i in labram_keep_idx]

    X_list, y_list, s_list, pos_list = [], [], [], []
    for r in recs:
        Xs, ys, _ = _preprocess_recording_for_spec(r, spec, tmin=tmin, duration=duration)
        if len(ys) == 0:
            continue
        ps = _resolve_reve_positions(r.ch_names, r.mni_pos) if fam == "reve" else r.mni_pos.astype(np.float32)
        if labram_keep_idx is not None:
            Xs = Xs[:, labram_keep_idx, :]
            ps = ps[labram_keep_idx]
        X_list.append(Xs.astype(np.float32))
        y_list.append(ys.astype(np.int64))
        s_list.append(np.full(len(ys), r.subject_id, dtype=object))
        pos_list.append(np.repeat(ps[None, :, :], len(ys), axis=0).astype(np.float32))

    X_all = np.concatenate(X_list, axis=0)
    y_all = np.concatenate(y_list, axis=0)
    subs_all = np.concatenate(s_list, axis=0)
    pos_all = np.concatenate(pos_list, axis=0)
    del X_list, y_list, s_list, pos_list
    return X_all, y_all, subs_all, pos_all, labram_chs, spec


def _fit_guarded_two_phase_split(
    X_all: np.ndarray,
    y_all: np.ndarray,
    subs_all: np.ndarray,
    pos_all: np.ndarray,
    tr_i: np.ndarray,
    te_i: np.ndarray,
    model_key: str,
    mode_tag: str,
    spec: dict[str, Any],
    labram_chs: list[str] | None,
    ub_queries: int = 4,
    warmup_epochs: int = 3,
    ft_epochs: int = 8,
    micro_bs: int = 16,
    eff_bs: int = 32,
    seed: int = 42,
) -> tuple[np.ndarray, dict[str, float]]:
    """Train one warmup-guarded two-phase split (frozen head warmup -> LoRA r=8 or full LP-FT).

    Uses micro_bs (16 or 24) with exact gradient accumulation to eff_bs (32) so unified memory
    stays low while preserving exact effective batch dynamics.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = get_device()
    fam = spec["family"]
    n_ch, n_t = X_all.shape[1], X_all.shape[2]
    amp_dtype = torch.bfloat16
    grad_accum = max(1, eff_bs // micro_bs)

    backbone, _ = _build_fm_model(model_key, n_chans=n_ch, n_times=n_t, device=torch.device("cpu"))

    if fam == "ub":
        with torch.no_grad():
            dummy = backbone(x=torch.zeros(1, n_ch, n_t), channel_positions=torch.zeros(1, n_ch, 3))
            embed_dim = int(dummy.shape[-1])

        class UBMultiQueryWrapper(nn.Module):
            """Dipole-preserving multi-query (Q=4) cross-attention readout over UB tokens."""

            def __init__(self, b: nn.Module, d: int, q_num: int):
                super().__init__()
                self.b = b
                self.probe = MultiQueryAttentiveProbe(
                    embed_dim=d, n_queries=q_num, n_heads=4, dropout=0.2
                )

            def forward(self, xb: torch.Tensor, pb: torch.Tensor) -> torch.Tensor:
                toks = self.b(x=xb, channel_positions=pb)
                return self.probe(toks)

        model: nn.Module = UBMultiQueryWrapper(backbone, embed_dim, ub_queries).to(device)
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
                    xb = F.pad(xb, (0, ps - rem))
                return b_mod(xb, pos=pb, return_features=True)["features"].reshape(xb.shape[0], -1)
            raise ValueError(f"Unsupported family: {fam}")

        with torch.no_grad():
            feat_dim = int(
                _extract_flat(backbone, torch.from_numpy(X_all[:1]), torch.from_numpy(pos_all[:1])).shape[1]
            )

        class GenericReadoutWrapper(nn.Module):
            def __init__(self, b: nn.Module, fdim: int):
                super().__init__()
                self.b = b
                self.head = nn.Sequential(nn.LayerNorm(fdim), nn.Dropout(0.2), nn.Linear(fdim, 2))

            def forward(self, xb: torch.Tensor, pb: torch.Tensor) -> torch.Tensor:
                return self.head(_extract_flat(self.b, xb, pb))

        model = GenericReadoutWrapper(backbone, feat_dim).to(device)

    # Strict participant-disjoint validation split inside tr_i
    tr_subs = np.unique(subs_all[tr_i])
    n_val = max(2, len(tr_subs) // 5)
    start = ((seed - 42) * n_val) % len(tr_subs)
    val_subs = [tr_subs[(start + k) % len(tr_subs)] for k in range(n_val)]
    vm = np.isin(subs_all[tr_i], val_subs)
    itr, iva = tr_i[~vm], tr_i[vm]

    counts = np.bincount(y_all[itr], minlength=2).astype(np.float32)
    weights = torch.tensor(counts.sum() / (2.0 * np.maximum(counts, 1.0)), device=device)
    crit = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.1)

    eval_bs = min(32, max(16, micro_bs * 2))

    def _pred(indices: np.ndarray) -> np.ndarray:
        model.eval()
        out_p = []
        with torch.no_grad():
            for i in range(0, len(indices), eval_bs):
                idx = indices[i : i + eval_bs]
                xb = torch.from_numpy(X_all[idx]).to(device)
                pb = torch.from_numpy(pos_all[idx]).to(device)
                with torch.autocast(device_type=device.type, dtype=amp_dtype):
                    lg = model(xb, pb)
                out_p.append(torch.softmax(lg.float(), dim=-1)[:, 1].cpu().numpy())
        probs = np.concatenate(out_p, axis=0)
        if not np.all(np.isfinite(probs)):
            probs = np.nan_to_num(probs, nan=0.5, posinf=1.0, neginf=0.0)
        return probs

    # Phase 1: Frozen-backbone head warmup
    for p in model.b.parameters():
        p.requires_grad = False
    head_params = [p for n, p in model.named_parameters() if not n.startswith("b.")]
    opt1 = torch.optim.AdamW(head_params, lr=5e-4, weight_decay=0.0)

    for _ in range(warmup_epochs):
        model.train()
        perm = np.random.permutation(itr)
        opt1.zero_grad()
        n_batches = (len(perm) + micro_bs - 1) // micro_bs
        for b_idx, i in enumerate(range(0, len(perm), micro_bs)):
            idx = perm[i : i + micro_bs]
            xb = torch.from_numpy(X_all[idx]).to(device)
            pb = torch.from_numpy(pos_all[idx]).to(device)
            yb = torch.from_numpy(y_all[idx]).long().to(device)
            with torch.autocast(device_type=device.type, dtype=amp_dtype):
                lg = model(xb, pb)
            loss = crit(lg.float(), yb) / grad_accum
            loss.backward()
            if ((b_idx + 1) % grad_accum == 0) or (b_idx + 1 == n_batches):
                opt1.step()
                opt1.zero_grad()

    warmup_val_auc = float(roc_auc_score(y_all[iva], _pred(iva)))
    best_val = warmup_val_auc
    best_te = _pred(te_i)
    best_epoch = 0

    # Phase 2: Unfreeze full backbone (lpft/apft) OR inject LoRA r=8 (lplora/aplora)
    if mode_tag in ("lpft", "apft"):
        for p in model.b.parameters():
            p.requires_grad = True
        opt2 = torch.optim.AdamW(
            [
                {"params": model.b.parameters(), "lr": 3e-5, "weight_decay": 1e-2},
                {"params": head_params, "lr": 3e-4, "weight_decay": 1e-2},
            ]
        )
    else:
        cand_names = [n for n, m in model.b.named_modules() if isinstance(m, nn.Linear)]
        targets = sorted(
            {
                n.split(".")[-1]
                for n in cand_names
                if any(
                    k in n.lower()
                    for k in (
                        "qkv",
                        "wq",
                        "wk",
                        "wv",
                        "wo",
                        "proj",
                        "query",
                        "key",
                        "value",
                        "out_proj",
                        "to_q",
                        "to_kv",
                        "to_out",
                    )
                )
            }
        )
        if not targets:
            targets = sorted({n.split(".")[-1] for n in cand_names})[:4]
        lcfg = LoraConfig(r=8, lora_alpha=16, target_modules=targets, lora_dropout=0.1, bias="none")
        model.b = get_peft_model(model.b, lcfg).to(device)
        lora_params = [p for p in model.b.parameters() if p.requires_grad]
        opt2 = torch.optim.AdamW(
            [
                {"params": lora_params, "lr": 1e-4, "weight_decay": 1e-2},
                {"params": head_params, "lr": 3e-4, "weight_decay": 1e-2},
            ]
        )

    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=ft_epochs)
    for ep_idx in range(1, ft_epochs + 1):
        model.train()
        perm = np.random.permutation(itr)
        opt2.zero_grad()
        n_batches = (len(perm) + micro_bs - 1) // micro_bs
        for b_idx, i in enumerate(range(0, len(perm), micro_bs)):
            idx = perm[i : i + micro_bs]
            xb = torch.from_numpy(X_all[idx]).to(device)
            pb = torch.from_numpy(pos_all[idx]).to(device)
            yb = torch.from_numpy(y_all[idx]).long().to(device)
            with torch.autocast(device_type=device.type, dtype=amp_dtype):
                lg = model(xb, pb)
            loss = crit(lg.float(), yb) / grad_accum
            loss.backward()
            if ((b_idx + 1) % grad_accum == 0) or (b_idx + 1 == n_batches):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt2.step()
                opt2.zero_grad()
        sched.step()

        va_auc = float(roc_auc_score(y_all[iva], _pred(iva)))
        if va_auc > best_val:
            best_val = va_auc
            best_te = _pred(te_i)
            best_epoch = ep_idx

    diag = {
        "warmup_val_auroc": warmup_val_auc,
        "best_val_auroc": best_val,
        "selected_phase2_epoch": int(best_epoch),
    }
    del model, backbone, opt1, opt2, sched
    clear_memory()
    return best_te, diag


def run_guarded_adaptation_5fold(
    recs: list[SubjectRecording],
    model_key: str,
    tmin: float,
    duration: float,
    mode_tag: str,
    ub_queries: int = 4,
    warmup_epochs: int = 3,
    ft_epochs: int = 8,
    micro_bs: int = 16,
    eff_bs: int = 32,
    use_robust_for_100uv: bool = False,
) -> dict[str, Any]:
    """5-fold GroupKFold warmup-guarded two-phase adaptation across all participants."""
    t0 = time.perf_counter()
    X_all, y_all, subs_all, pos_all, labram_chs, spec = _preprocess_dataset_for_fm(
        recs, model_key, tmin=tmin, duration=duration, use_robust_for_100uv=use_robust_for_100uv
    )
    gkf = GroupKFold(n_splits=5)
    oof_probs = np.zeros(len(y_all), dtype=np.float64)
    fold_diags = []

    for fold, (tr_i, te_i) in enumerate(gkf.split(X_all, y_all, groups=subs_all)):
        f_t0 = time.perf_counter()
        best_te, diag = _fit_guarded_two_phase_split(
            X_all,
            y_all,
            subs_all,
            pos_all,
            tr_i,
            te_i,
            model_key=model_key,
            mode_tag=mode_tag,
            spec=spec,
            labram_chs=labram_chs,
            ub_queries=ub_queries,
            warmup_epochs=warmup_epochs,
            ft_epochs=ft_epochs,
            micro_bs=micro_bs,
            eff_bs=eff_bs,
            seed=42 + fold,
        )
        oof_probs[te_i] = best_te
        fold_aucs = [
            float(roc_auc_score(y_all[te_i][subs_all[te_i] == sb], best_te[subs_all[te_i] == sb]))
            for sb in np.unique(subs_all[te_i])
        ]
        diag["fold"] = fold
        diag["fold_test_auroc_mean"] = float(np.mean(fold_aucs))
        diag["fold_elapsed_s"] = time.perf_counter() - f_t0
        fold_diags.append(diag)
        print(
            f"      [Fold {fold+1}/5 {model_key}_{mode_tag}] val_warm={diag['warmup_val_auroc']:.4f} -> "
            f"val_best={diag['best_val_auroc']:.4f} (ep={diag['selected_phase2_epoch']}) | "
            f"test_mean={diag['fold_test_auroc_mean']:.4f} ({diag['fold_elapsed_s']:.1f}s)",
            flush=True,
        )
        clear_memory()

    per_sub = {}
    for sb in sorted(np.unique(subs_all)):
        m = subs_all == sb
        if len(np.unique(y_all[m])) == 2:
            per_sub[str(sb)] = float(roc_auc_score(y_all[m], oof_probs[m]))

    elapsed = time.perf_counter() - t0
    extra = {
        "brier": float(brier_score_loss(y_all, oof_probs)),
        "ece": float(_ece_binary(y_all, oof_probs)),
        "ub_queries": int(ub_queries) if spec["family"] == "ub" else None,
        "warmup_epochs": int(warmup_epochs),
        "ft_epochs": int(ft_epochs),
        "micro_batch_size": int(micro_bs),
        "effective_batch_size": int(eff_bs),
        "fold_diagnostics": fold_diags,
    }
    del X_all, y_all, subs_all, pos_all
    clear_memory()
    return _summary_from_per_sub(per_sub, elapsed_s=elapsed, extra=extra)


def run_guarded_adaptation_holdout(
    recs: list[SubjectRecording],
    holdout_subject_ids: set[str],
    model_key: str,
    tmin: float,
    duration: float,
    mode_tag: str,
    ub_queries: int = 4,
    warmup_epochs: int = 3,
    ft_epochs: int = 8,
    micro_bs: int = 16,
    eff_bs: int = 32,
    use_robust_for_100uv: bool = False,
) -> dict[str, Any]:
    """Train strictly on non-holdout subjects, evaluate on strictly unseen holdout subjects."""
    t0 = time.perf_counter()
    X_all, y_all, subs_all, pos_all, labram_chs, spec = _preprocess_dataset_for_fm(
        recs, model_key, tmin=tmin, duration=duration, use_robust_for_100uv=use_robust_for_100uv
    )
    te_mask = np.isin(subs_all, list(holdout_subject_ids))
    tr_i = np.where(~te_mask)[0]
    te_i = np.where(te_mask)[0]

    best_te, diag = _fit_guarded_two_phase_split(
        X_all,
        y_all,
        subs_all,
        pos_all,
        tr_i,
        te_i,
        model_key=model_key,
        mode_tag=mode_tag,
        spec=spec,
        labram_chs=labram_chs,
        ub_queries=ub_queries,
        warmup_epochs=warmup_epochs,
        ft_epochs=ft_epochs,
        micro_bs=micro_bs,
        eff_bs=eff_bs,
        seed=42,
    )
    y_te = y_all[te_i]
    s_te = subs_all[te_i]
    per_sub = {}
    for sb in sorted(np.unique(s_te)):
        m = s_te == sb
        if len(np.unique(y_te[m])) == 2:
            per_sub[str(sb)] = float(roc_auc_score(y_te[m], best_te[m]))

    elapsed = time.perf_counter() - t0
    extra = {
        "n_train_subjects": int(len(np.unique(subs_all[tr_i]))),
        "n_train_trials": int(len(tr_i)),
        "n_test_trials": int(len(te_i)),
        "brier": float(brier_score_loss(y_te, best_te)),
        "ece": float(_ece_binary(y_te, best_te)),
        "ub_queries": int(ub_queries) if spec["family"] == "ub" else None,
        "warmup_epochs": int(warmup_epochs),
        "ft_epochs": int(ft_epochs),
        "micro_batch_size": int(micro_bs),
        "effective_batch_size": int(eff_bs),
        "split_diagnostics": diag,
    }
    del X_all, y_all, subs_all, pos_all
    clear_memory()
    return _summary_from_per_sub(per_sub, elapsed_s=elapsed, extra=extra)


# ---------------------------------------------------------------------------
# Symmetric EOG-Regressed Classical Baselines & Frozen Structured Probes
# ---------------------------------------------------------------------------

def run_symmetric_eogreg_classical_and_frozen(
    clean_recs: list[SubjectRecording],
    task: str,
    b_dict: dict[str, Any],
    ckpt: dict[str, Any],
    bench_key: str,
) -> None:
    """Compute symmetric railed-guarded EOG-regressed classical baselines + all 5 frozen FMs."""
    cfg = ERP_CORE_CANONICAL[task]
    cls_sec = b_dict.setdefault("classical_eog_regressed", {})
    frz_sec = b_dict.setdefault("frozen_fms_eog_regressed", {})

    needed_cls = {"EEGNet_Matched", "Matched_Linear_PSD", "Recentered_xDAWN", "Canonical_MVPA"}
    if not needed_cls.issubset(set(cls_sec.keys())):
        print(f"  [{task} EOG-Reg] Running symmetric EOG-regressed classical baselines...", flush=True)
        t_c0 = time.perf_counter()
        hdata_c = extract_erpcore_human_epochs(clean_recs, task)
        X_mvpa_c = hdata_c["epochs_50"].reshape(len(hdata_c["y"]), -1)
        if "Canonical_MVPA" not in cls_sec:
            t0 = time.perf_counter()
            r_mv = evaluate_feature_matrix(
                X_mvpa_c, hdata_c["y"], hdata_c["subject_ids"], mode="cross_subject", classifier="lda"
            )
            cls_sec["Canonical_MVPA"] = _summary_from_per_sub(r_mv["per_subject_auroc"], time.perf_counter() - t0)
            ckpt[bench_key] = b_dict
            save_checkpoint(ckpt)
            print(f"    Canonical_MVPA (EOG-Reg): {cls_sec['Canonical_MVPA']['auroc_mean']:.4f}", flush=True)
        del hdata_c, X_mvpa_c
        clear_memory()

        Xl, Xep_l, yl, sl = [], [], [], []
        for r in clean_recs:
            Xs, ys, _ = _preprocess_recording_for_spec(r, FM_SPECS["ub_base"], tmin=cfg["fm_tmin"], duration=cfg["fm_duration"])
            if len(ys) > 0:
                Xep_l.append(Xs.astype(np.float32))
                nb = Xs.shape[-1] // 4
                X50 = Xs[:, :, : nb * 4].reshape(len(ys), Xs.shape[1], nb, 4).mean(-1).reshape(len(ys), -1)
                Xpsd = extract_bandpower_features(Xs, sfreq=200.0)
                Xl.append(np.concatenate([X50, Xpsd], axis=1).astype(np.float32))
                yl.append(ys)
                sl.append(np.full(len(ys), r.subject_id, dtype=object))
        X_mpsd_c = np.concatenate(Xl, 0)
        X_ep_c = np.concatenate(Xep_l, 0)
        y_c = np.concatenate(yl, 0)
        s_c = np.concatenate(sl, 0)
        del Xl, Xep_l, yl, sl

        if "Matched_Linear_PSD" not in cls_sec:
            t0 = time.perf_counter()
            r_lp = evaluate_feature_matrix(X_mpsd_c, y_c, s_c, mode="cross_subject", classifier="logreg")
            cls_sec["Matched_Linear_PSD"] = _summary_from_per_sub(r_lp["per_subject_auroc"], time.perf_counter() - t0)
            ckpt[bench_key] = b_dict
            save_checkpoint(ckpt)
            print(f"    Matched_Linear_PSD (EOG-Reg): {cls_sec['Matched_Linear_PSD']['auroc_mean']:.4f}", flush=True)
        del X_mpsd_c

        if "Recentered_xDAWN" not in cls_sec:
            t0 = time.perf_counter()
            X_ep_rec = recenter_epochs_per_subject(X_ep_c, s_c)
            r_xd = evaluate_xdawn_riemannian(X_ep_rec, y_c, s_c, mode="cross_subject")
            cls_sec["Recentered_xDAWN"] = _summary_from_per_sub(r_xd["per_subject_auroc"], time.perf_counter() - t0)
            del X_ep_rec
            ckpt[bench_key] = b_dict
            save_checkpoint(ckpt)
            print(f"    Recentered_xDAWN (EOG-Reg): {cls_sec['Recentered_xDAWN']['auroc_mean']:.4f}", flush=True)

        if "EEGNet_Matched" not in cls_sec:
            t0 = time.perf_counter()
            r_en = evaluate_eegnet(X_ep_c, y_c, s_c, mode="cross_subject", max_epochs=40)
            cls_sec["EEGNet_Matched"] = _summary_from_per_sub(r_en["per_subject_auroc"], time.perf_counter() - t0)
            ckpt[bench_key] = b_dict
            save_checkpoint(ckpt)
            print(f"    EEGNet_Matched (EOG-Reg): {cls_sec['EEGNet_Matched']['auroc_mean']:.4f}", flush=True)

        del X_ep_c, y_c, s_c
        clear_memory()
        print(f"  [{task} EOG-Reg] Classical baselines finished in {time.perf_counter() - t_c0:.1f}s", flush=True)

    # All 5 Frozen Foundation Models (Structured Spatiotemporal Ridge/LogReg Probes) on identical cleaned recs
    for mk in ["ub_base", "reve_large", "luna_huge", "cbramod", "labram"]:
        if mk in frz_sec:
            continue
        t0 = time.perf_counter()
        bs_ext = 16 if mk in ("reve_large", "luna_huge") else 24
        fr = extract_fm_features(
            clean_recs,
            model_key=mk,
            tmin=cfg["fm_tmin"],
            duration=cfg["fm_duration"],
            batch_size=bs_ext,
        )
        rc = evaluate_feature_matrix(fr["X_struct"], fr["y"], fr["subject_ids"], mode="cross_subject")
        frz_sec[mk] = _summary_from_per_sub(
            rc["per_subject_auroc"],
            elapsed_s=time.perf_counter() - t0,
            extra={"feature_dim": int(fr["X_struct"].shape[1])},
        )
        del fr
        clear_memory()
        ckpt[bench_key] = b_dict
        save_checkpoint(ckpt)
        print(f"    [Frozen {task} EOG-Reg {mk:10s}] AUROC={frz_sec[mk]['auroc_mean']:.4f}±{frz_sec[mk]['auroc_sem']:.4f}", flush=True)


# ---------------------------------------------------------------------------
# Benchmark 1: Symmetric EOG-Regressed N2pc (N=40, 5-Fold Cross-Participant)
# ---------------------------------------------------------------------------

def run_benchmark_1_n2pc(ckpt: dict[str, Any]) -> None:
    bench_key = "benchmark_1_eog_regressed_n2pc_5fold"
    b1 = ckpt.setdefault(bench_key, {})
    print("\n" + "=" * 78 + "\nBENCHMARK 1: SYMMETRIC RAILED-GUARDED EOG-REGRESSED N2pc (N=40, 5-FOLD)\n" + "=" * 78, flush=True)

    # Reuse uncleaned N2pc baselines & frozen probes from erpcore_full40_N2pc.json & round2_consolidated_audit.json
    if "uncleaned_reference_baselines" not in b1:
        d_n2 = json.loads((RESULTS_DIR / "erpcore_full40_N2pc.json").read_text())
        d_r2 = json.loads((RESULTS_DIR / "round2_consolidated_audit.json").read_text())
        b1["uncleaned_reference_baselines"] = {
            "EEGNet_Matched_raw": _summary_from_per_sub(d_n2["classical"]["EEGNet_Matched"]["cross_40sub"]["per_subject_auroc"]),
            "Matched_Linear_PSD_raw": _summary_from_per_sub(d_n2["classical"]["Matched_MVPA_PSD_LR"]["cross_40sub"]["per_subject_auroc"]),
            "Recentered_xDAWN_raw": _summary_from_per_sub(d_r2["recentered_xdawn_all7"]["N2pc"]["cross_40sub"]["per_subject_auroc"]),
            "frozen_ub_base_raw": _summary_from_per_sub(d_n2["foundation_models_frozen"]["ub_base"]["struct_cross_40sub"]["per_subject_auroc"]),
            "frozen_reve_large_raw": _summary_from_per_sub(d_n2["foundation_models_frozen"]["reve_large"]["struct_cross_40sub"]["per_subject_auroc"]),
            "frozen_luna_huge_raw": _summary_from_per_sub(d_n2["foundation_models_frozen"]["luna_huge"]["struct_cross_40sub"]["per_subject_auroc"]),
            "frozen_cbramod_raw": _summary_from_per_sub(d_n2["foundation_models_frozen"]["cbramod"]["struct_cross_40sub"]["per_subject_auroc"]),
            "frozen_labram_raw": _summary_from_per_sub(d_n2["foundation_models_frozen"]["labram"]["struct_cross_40sub"]["per_subject_auroc"]),
        }
        save_checkpoint(ckpt)

    adapt_jobs = [
        ("cbramod", "lpft", 16),
        ("labram", "lpft", 16),
        ("ub_base", "aplora", 16),
        ("reve_large", "lplora", 16),
        ("luna_huge", "lplora", 16),
    ]
    ad_sec = b1.setdefault("adapted_fms_eog_regressed", {})
    all_done = (
        all(f"{mk}_{mtag}" in ad_sec for mk, mtag, _ in adapt_jobs)
        and len(b1.get("classical_eog_regressed", {})) >= 4
        and len(b1.get("frozen_fms_eog_regressed", {})) >= 5
    )

    if not all_done:
        recs_raw = load_erpcore_task("N2pc", subjects=list(range(1, 41)))
        clean_recs, clean_meta = build_railed_guarded_eog_regressed_recs(recs_raw, "N2pc")
        del recs_raw
        clear_memory()
        b1["cleaning_metadata"] = {
            "n_subjects": len(clean_recs),
            "n_trials": int(sum(len(r.labels) for r in clean_recs)),
            **clean_meta,
        }
        save_checkpoint(ckpt)

        run_symmetric_eogreg_classical_and_frozen(clean_recs, "N2pc", b1, ckpt, bench_key)

        cfg = ERP_CORE_CANONICAL["N2pc"]
        for mk, mtag, mbs in adapt_jobs:
            kname = f"{mk}_{mtag}"
            if kname in ad_sec:
                print(f"  [Skip completed Benchmark 1 {kname}] AUROC={ad_sec[kname]['auroc_mean']:.4f}", flush=True)
                continue
            print(f"  [Benchmark 1 N2pc EOG-Reg] Running {kname} (micro_bs={mbs}, eff_bs=32, Q=4 for UB)...", flush=True)
            res_ad = run_guarded_adaptation_5fold(
                clean_recs,
                model_key=mk,
                tmin=cfg["fm_tmin"],
                duration=cfg["fm_duration"],
                mode_tag=mtag,
                ub_queries=4,
                warmup_epochs=3,
                ft_epochs=8,
                micro_bs=mbs,
                eff_bs=32,
            )
            ad_sec[kname] = res_ad
            ckpt[bench_key] = b1
            save_checkpoint(ckpt)
            print(
                f"  -> [DONE Benchmark 1 {kname:18s}] AUROC={res_ad['auroc_mean']:.4f} ± {res_ad['auroc_sem']:.4f} ({res_ad['elapsed_s']:.1f}s)",
                flush=True,
            )
        del clean_recs
        clear_memory()

    # Exact paired t / Wilcoxon statistical tests vs frozen probes & vs EOG-regressed classical baselines
    paired_tests: dict[str, Any] = {}
    cls_sec = b1["classical_eog_regressed"]
    frz_sec = b1["frozen_fms_eog_regressed"]
    fm_to_frozen = {
        "ub_base_aplora": "ub_base",
        "reve_large_lplora": "reve_large",
        "luna_huge_lplora": "luna_huge",
        "cbramod_lpft": "cbramod",
        "labram_lpft": "labram",
    }
    for kname, fmk in fm_to_frozen.items():
        sub_ad = ad_sec[kname]["per_subject_auroc"]
        paired_tests[kname] = {
            "vs_frozen_structured_probe": _compact_paired_stats(sub_ad, frz_sec[fmk]["per_subject_auroc"]),
            "vs_EEGNet_Matched_EOGReg": _compact_paired_stats(sub_ad, cls_sec["EEGNet_Matched"]["per_subject_auroc"]),
            "vs_Matched_Linear_PSD_EOGReg": _compact_paired_stats(sub_ad, cls_sec["Matched_Linear_PSD"]["per_subject_auroc"]),
            "vs_Recentered_xDAWN_EOGReg": _compact_paired_stats(sub_ad, cls_sec["Recentered_xDAWN"]["per_subject_auroc"]),
        }
    b1["paired_statistical_tests"] = paired_tests
    ckpt[bench_key] = b1
    save_checkpoint(ckpt)


# ---------------------------------------------------------------------------
# Benchmark 2: Passive Auditory MMN (39,227 Trials, N=32 Train -> N=8 Unseen Holdout)
# ---------------------------------------------------------------------------

def run_benchmark_2_mmn(ckpt: dict[str, Any]) -> None:
    bench_key = "benchmark_2_mmn_unseen_holdout_n8"
    b2 = ckpt.setdefault(bench_key, {})
    print("\n" + "=" * 78 + "\nBENCHMARK 2: PASSIVE AUDITORY MMN (39,227 TRIALS, N=32 -> STRICT N=8 HOLDOUT)\n" + "=" * 78, flush=True)

    test_names = {f"sub-{n:03d}" for n in NEURALBENCH_TEST_SUBJECTS}

    if "classical_and_frozen_holdout_n8" not in b2:
        d_mmn = json.loads((RESULTS_DIR / "erpcore_full40_MMN.json").read_text())
        d_r2 = json.loads((RESULTS_DIR / "round2_consolidated_audit.json").read_text())
        b2["protocol"] = {
            "n_total_subjects": 40,
            "n_total_trials": int(d_mmn["n_trials"]),
            "n_train_subjects": 32,
            "n_test_subjects": 8,
            "unseen_holdout_subject_ids": sorted(test_names),
            "pretraining_leakage_pct": 0.0,
        }
        b2["classical_and_frozen_holdout_n8"] = {
            "EEGNet_Matched": _summary_from_per_sub(d_mmn["classical"]["EEGNet_Matched"]["cross_heldout_n8"]["per_subject_auroc"]),
            "EEGNet_Canonical": _summary_from_per_sub(d_mmn["classical"]["EEGNet_Scratch"]["cross_heldout_n8"]["per_subject_auroc"]),
            "Recentered_xDAWN": _summary_from_per_sub(d_r2["recentered_xdawn_all7"]["MMN"]["heldout_n8"]["per_subject_auroc"]),
            "Matched_xDAWN": _summary_from_per_sub(d_mmn["classical"]["Matched_xDAWN_Riemann"]["cross_heldout_n8"]["per_subject_auroc"]),
            "Matched_Linear_PSD": _summary_from_per_sub(d_mmn["classical"]["Matched_MVPA_PSD_LR"]["cross_heldout_n8"]["per_subject_auroc"]),
            "Canonical_MVPA": _summary_from_per_sub(d_mmn["classical"]["Human_MVPA_LDA"]["cross_heldout_n8"]["per_subject_auroc"]),
            "frozen_ub_base": _summary_from_per_sub(d_mmn["foundation_models_frozen"]["ub_base"]["struct_cross_heldout_n8"]["per_subject_auroc"]),
            "frozen_reve_large": _summary_from_per_sub(d_mmn["foundation_models_frozen"]["reve_large"]["struct_cross_heldout_n8"]["per_subject_auroc"]),
            "frozen_luna_huge": _summary_from_per_sub(d_mmn["foundation_models_frozen"]["luna_huge"]["struct_cross_heldout_n8"]["per_subject_auroc"]),
            "frozen_cbramod": _summary_from_per_sub(d_mmn["foundation_models_frozen"]["cbramod"]["struct_cross_heldout_n8"]["per_subject_auroc"]),
            "frozen_labram": _summary_from_per_sub(d_mmn["foundation_models_frozen"]["labram"]["struct_cross_heldout_n8"]["per_subject_auroc"]),
        }
        save_checkpoint(ckpt)

    adapt_jobs = [
        ("cbramod", "lpft", 24, 6),
        ("labram", "lpft", 24, 6),
        ("ub_base", "aplora", 16, 6),
        ("reve_large", "lplora", 16, 6),
        ("luna_huge", "lplora", 16, 6),
    ]
    ad_sec = b2.setdefault("adapted_fms_holdout_n8", {})
    if not all(f"{mk}_{mtag}" in ad_sec for mk, mtag, _, _ in adapt_jobs):
        recs_mmn = load_erpcore_task("MMN", subjects=list(range(1, 41)))
        cfg = ERP_CORE_CANONICAL["MMN"]
        for mk, mtag, mbs, fte in adapt_jobs:
            kname = f"{mk}_{mtag}"
            if kname in ad_sec:
                print(f"  [Skip completed Benchmark 2 {kname}] AUROC={ad_sec[kname]['auroc_mean']:.4f}", flush=True)
                continue
            print(f"  [Benchmark 2 MMN 32->8] Running {kname} (micro_bs={mbs}, eff_bs=32, ft_epochs={fte})...", flush=True)
            res_ad = run_guarded_adaptation_holdout(
                recs_mmn,
                holdout_subject_ids=test_names,
                model_key=mk,
                tmin=cfg["fm_tmin"],
                duration=cfg["fm_duration"],
                mode_tag=mtag,
                ub_queries=4,
                warmup_epochs=3,
                ft_epochs=fte,
                micro_bs=mbs,
                eff_bs=32,
            )
            ad_sec[kname] = res_ad
            ckpt[bench_key] = b2
            save_checkpoint(ckpt)
            print(
                f"  -> [DONE Benchmark 2 {kname:18s}] Holdout8 AUROC={res_ad['auroc_mean']:.4f} ± {res_ad['auroc_sem']:.4f} ({res_ad['elapsed_s']:.1f}s)",
                flush=True,
            )
        del recs_mmn
        clear_memory()

    ref = b2["classical_and_frozen_holdout_n8"]
    fm_to_frozen = {
        "ub_base_aplora": "frozen_ub_base",
        "reve_large_lplora": "frozen_reve_large",
        "luna_huge_lplora": "frozen_luna_huge",
        "cbramod_lpft": "frozen_cbramod",
        "labram_lpft": "frozen_labram",
    }
    paired_tests: dict[str, Any] = {}
    for kname, fk in fm_to_frozen.items():
        sub_ad = ad_sec[kname]["per_subject_auroc"]
        paired_tests[kname] = {
            "vs_frozen_structured_probe": _compact_paired_stats(sub_ad, ref[fk]["per_subject_auroc"]),
            "vs_EEGNet_Matched": _compact_paired_stats(sub_ad, ref["EEGNet_Matched"]["per_subject_auroc"]),
            "vs_Recentered_xDAWN": _compact_paired_stats(sub_ad, ref["Recentered_xDAWN"]["per_subject_auroc"]),
            "vs_Matched_Linear_PSD": _compact_paired_stats(sub_ad, ref["Matched_Linear_PSD"]["per_subject_auroc"]),
        }
    b2["paired_statistical_tests"] = paired_tests
    ckpt[bench_key] = b2
    save_checkpoint(ckpt)


# ---------------------------------------------------------------------------
# Benchmark 3: 21-Channel Motor-Strip Surface Laplacian CSD PhysioNet EEGBCI
# (N=83 Train -> Strict N=20 Unseen Holdout)
# ---------------------------------------------------------------------------

def run_benchmark_3_motor21_csd(ckpt: dict[str, Any]) -> None:
    bench_key = "benchmark_3_motor21_csd_unseen_holdout_n20"
    b3 = ckpt.setdefault(bench_key, {})
    print("\n" + "=" * 78 + "\nBENCHMARK 3: 21-CH MOTOR-STRIP CSD PHYSIONET EEGBCI (N=83 -> N=20 HOLDOUT)\n" + "=" * 78, flush=True)

    d_r2 = json.loads((RESULTS_DIR / "round2_consolidated_audit.json").read_text())
    ee_meta = d_r2["eegbci_stratified_103_and_20holdout"]["cohort_metadata"]
    csd_ref = d_r2["eegbci_stratified_103_and_20holdout"]["motor21_csd"]
    raw_ref = d_r2["eegbci_stratified_103_and_20holdout"]["motor21_raw"]
    holdout_subs = set(ee_meta["ub_holdout_test_subject_ids"])

    if "reference_baselines_holdout_n20" not in b3:
        b3["protocol"] = {
            "n_valid_subjects": int(ee_meta["n_valid_subjects"]),
            "n_train_subjects": int(ee_meta["n_valid_subjects"] - ee_meta["n_ub_holdout_test_subjects"]),
            "n_test_subjects": int(ee_meta["n_ub_holdout_test_subjects"]),
            "unseen_holdout_subject_ids": sorted(holdout_subs),
            "pretraining_overlap_status": ee_meta["pretraining_overlap_status"],
        }
        b3["reference_baselines_holdout_n20"] = {
            "Recentered_FilterBank_Riemann_csd": _summary_from_per_sub(
                csd_ref["Recentered_FilterBank_Riemann"]["strict_unseen_holdout_cross"]["per_subject_auroc"]
            ),
            "Matched_Linear_PSD_csd": _summary_from_per_sub(
                csd_ref["Matched_Linear_PSD"]["strict_unseen_holdout_cross"]["per_subject_auroc"]
            ),
            "ShallowFBCSPNet_8_30Hz_csd": _summary_from_per_sub(
                csd_ref["ShallowFBCSPNet_8_30Hz"]["strict_unseen_holdout_cross"]["per_subject_auroc"]
            ),
            "Recentered_CSP_LDA_8_30Hz_csd": _summary_from_per_sub(
                csd_ref["Recentered_CSP_LDA_8_30Hz"]["strict_unseen_holdout_cross"]["per_subject_auroc"]
            ),
            "FM_cbramod_LP_FT_csd": _summary_from_per_sub(
                csd_ref["FM_cbramod_LP_FT"]["strict_unseen_holdout_cross"]["per_subject_auroc"]
            ),
            "frozen_ub_base_csd": _summary_from_per_sub(
                csd_ref["FM_ub_base"]["strict_unseen_holdout_cross"]["per_subject_auroc"]
            ),
            "frozen_luna_huge_csd": _summary_from_per_sub(
                csd_ref["FM_luna_huge"]["strict_unseen_holdout_cross"]["per_subject_auroc"]
            ),
            "frozen_luna_huge_motor21_raw": _summary_from_per_sub(
                raw_ref["FM_luna_huge"]["strict_unseen_holdout_cross"]["per_subject_auroc"]
            ),
            "frozen_cbramod_csd": _summary_from_per_sub(
                csd_ref["FM_cbramod"]["strict_unseen_holdout_cross"]["per_subject_auroc"]
            ),
        }
        save_checkpoint(ckpt)

    adapt_jobs = [
        ("luna_huge", "lplora", 16, 10),
        ("ub_base", "aplora", 16, 10),
    ]
    ad_sec = b3.setdefault("adapted_fms_holdout_n20", {})
    # Re-use already-computed CBraMod LP-FT on motor21_csd without redundant re-run
    if "cbramod_lpft" not in ad_sec:
        ad_sec["cbramod_lpft"] = _summary_from_per_sub(
            csd_ref["FM_cbramod_LP_FT"]["strict_unseen_holdout_cross"]["per_subject_auroc"],
            extra={"note": "Reused from round2_consolidated_audit.json (exact N=83->N=20 motor21_csd protocol)"},
        )
        ckpt[bench_key] = b3
        save_checkpoint(ckpt)

    if not all(f"{mk}_{mtag}" in ad_sec for mk, mtag, _, _ in adapt_jobs):
        print("  [Benchmark 3] Loading PhysioNet EEGBCI (N=103 valid) and computing full-cap spherical-spline CSD -> 21-ch motor strip...", flush=True)
        recs_full = load_eegbci_motor_imagery(max_subjects=None, exclude_corrupted=True)
        recs_m21_csd = _make_sensorimotor_recs(recs_full, apply_csd=True)
        del recs_full
        clear_memory()

        for mk, mtag, mbs, fte in adapt_jobs:
            kname = f"{mk}_{mtag}"
            if kname in ad_sec:
                print(f"  [Skip completed Benchmark 3 {kname}] AUROC={ad_sec[kname]['auroc_mean']:.4f}", flush=True)
                continue
            print(f"  [Benchmark 3 motor21_csd 83->20] Running {kname} (micro_bs={mbs}, eff_bs=32, ft_epochs={fte})...", flush=True)
            res_ad = run_guarded_adaptation_holdout(
                recs_m21_csd,
                holdout_subject_ids=holdout_subs,
                model_key=mk,
                tmin=0.0,
                duration=4.0,
                mode_tag=mtag,
                ub_queries=4,
                warmup_epochs=4,
                ft_epochs=fte,
                micro_bs=mbs,
                eff_bs=32,
                use_robust_for_100uv=True,
            )
            ad_sec[kname] = res_ad
            ckpt[bench_key] = b3
            save_checkpoint(ckpt)
            print(
                f"  -> [DONE Benchmark 3 {kname:18s}] Holdout20 AUROC={res_ad['auroc_mean']:.4f} ± {res_ad['auroc_sem']:.4f} ({res_ad['elapsed_s']:.1f}s)",
                flush=True,
            )
        del recs_m21_csd
        clear_memory()

    ref = b3["reference_baselines_holdout_n20"]
    paired_tests: dict[str, Any] = {}
    for kname, fk in [
        ("ub_base_aplora", "frozen_ub_base_csd"),
        ("luna_huge_lplora", "frozen_luna_huge_csd"),
        ("cbramod_lpft", "frozen_cbramod_csd"),
    ]:
        sub_ad = ad_sec[kname]["per_subject_auroc"]
        paired_tests[kname] = {
            "vs_frozen_csd": _compact_paired_stats(sub_ad, ref[fk]["per_subject_auroc"]),
            "vs_Recentered_FilterBank_Riemann_csd": _compact_paired_stats(
                sub_ad, ref["Recentered_FilterBank_Riemann_csd"]["per_subject_auroc"]
            ),
            "vs_Matched_Linear_PSD_csd": _compact_paired_stats(
                sub_ad, ref["Matched_Linear_PSD_csd"]["per_subject_auroc"]
            ),
            "vs_FM_cbramod_LP_FT_csd": _compact_paired_stats(
                sub_ad, ref["FM_cbramod_LP_FT_csd"]["per_subject_auroc"]
            ),
        }
    b3["paired_statistical_tests"] = paired_tests
    ckpt[bench_key] = b3
    save_checkpoint(ckpt)


# ---------------------------------------------------------------------------
# Benchmark 4: Symmetric Railed-Guarded EOG-Regressed P3 (N=40, 5-Fold Cross-Participant)
# ---------------------------------------------------------------------------

def run_benchmark_4_p3(ckpt: dict[str, Any]) -> None:
    bench_key = "benchmark_4_eog_regressed_p3_5fold"
    b4 = ckpt.setdefault(bench_key, {})
    print("\n" + "=" * 78 + "\nBENCHMARK 4: SYMMETRIC RAILED-GUARDED EOG-REGRESSED P3 (N=40, 5-FOLD)\n" + "=" * 78, flush=True)

    if "uncleaned_reference_baselines" not in b4:
        d_p3 = json.loads((RESULTS_DIR / "erpcore_full40_P3.json").read_text())
        d_r2 = json.loads((RESULTS_DIR / "round2_consolidated_audit.json").read_text())
        b4["uncleaned_reference_baselines"] = {
            "EEGNet_Matched_raw": _summary_from_per_sub(d_p3["classical"]["EEGNet_Matched"]["cross_40sub"]["per_subject_auroc"]),
            "Matched_Linear_PSD_raw": _summary_from_per_sub(d_p3["classical"]["Matched_MVPA_PSD_LR"]["cross_40sub"]["per_subject_auroc"]),
            "Recentered_xDAWN_raw": _summary_from_per_sub(d_r2["recentered_xdawn_all7"]["P3"]["cross_40sub"]["per_subject_auroc"]),
            "frozen_ub_base_raw": _summary_from_per_sub(d_p3["foundation_models_frozen"]["ub_base"]["struct_cross_40sub"]["per_subject_auroc"]),
            "frozen_reve_large_raw": _summary_from_per_sub(d_p3["foundation_models_frozen"]["reve_large"]["struct_cross_40sub"]["per_subject_auroc"]),
            "frozen_luna_huge_raw": _summary_from_per_sub(d_p3["foundation_models_frozen"]["luna_huge"]["struct_cross_40sub"]["per_subject_auroc"]),
            "frozen_cbramod_raw": _summary_from_per_sub(d_p3["foundation_models_frozen"]["cbramod"]["struct_cross_40sub"]["per_subject_auroc"]),
            "frozen_labram_raw": _summary_from_per_sub(d_p3["foundation_models_frozen"]["labram"]["struct_cross_40sub"]["per_subject_auroc"]),
        }
        save_checkpoint(ckpt)

    adapt_jobs = [
        ("cbramod", "lpft", 16),
        ("labram", "lpft", 16),
        ("ub_base", "aplora", 16),
        ("reve_large", "lplora", 16),
        ("luna_huge", "lplora", 16),
    ]
    ad_sec = b4.setdefault("adapted_fms_eog_regressed", {})
    all_done = (
        all(f"{mk}_{mtag}" in ad_sec for mk, mtag, _ in adapt_jobs)
        and len(b4.get("classical_eog_regressed", {})) >= 4
        and len(b4.get("frozen_fms_eog_regressed", {})) >= 5
    )

    if not all_done:
        recs_raw = load_erpcore_task("P3", subjects=list(range(1, 41)))
        clean_recs, clean_meta = build_railed_guarded_eog_regressed_recs(recs_raw, "P3")
        del recs_raw
        clear_memory()
        b4["cleaning_metadata"] = {
            "n_subjects": len(clean_recs),
            "n_trials": int(sum(len(r.labels) for r in clean_recs)),
            **clean_meta,
        }
        save_checkpoint(ckpt)

        run_symmetric_eogreg_classical_and_frozen(clean_recs, "P3", b4, ckpt, bench_key)

        cfg = ERP_CORE_CANONICAL["P3"]
        for mk, mtag, mbs in adapt_jobs:
            kname = f"{mk}_{mtag}"
            if kname in ad_sec:
                print(f"  [Skip completed Benchmark 4 {kname}] AUROC={ad_sec[kname]['auroc_mean']:.4f}", flush=True)
                continue
            print(f"  [Benchmark 4 P3 EOG-Reg] Running {kname} (micro_bs={mbs}, eff_bs=32, Q=4 for UB)...", flush=True)
            res_ad = run_guarded_adaptation_5fold(
                clean_recs,
                model_key=mk,
                tmin=cfg["fm_tmin"],
                duration=cfg["fm_duration"],
                mode_tag=mtag,
                ub_queries=4,
                warmup_epochs=3,
                ft_epochs=8,
                micro_bs=mbs,
                eff_bs=32,
            )
            ad_sec[kname] = res_ad
            ckpt[bench_key] = b4
            save_checkpoint(ckpt)
            print(
                f"  -> [DONE Benchmark 4 {kname:18s}] AUROC={res_ad['auroc_mean']:.4f} ± {res_ad['auroc_sem']:.4f} ({res_ad['elapsed_s']:.1f}s)",
                flush=True,
            )
        del clean_recs
        clear_memory()

    paired_tests: dict[str, Any] = {}
    cls_sec = b4["classical_eog_regressed"]
    frz_sec = b4["frozen_fms_eog_regressed"]
    fm_to_frozen = {
        "ub_base_aplora": "ub_base",
        "reve_large_lplora": "reve_large",
        "luna_huge_lplora": "luna_huge",
        "cbramod_lpft": "cbramod",
        "labram_lpft": "labram",
    }
    for kname, fmk in fm_to_frozen.items():
        sub_ad = ad_sec[kname]["per_subject_auroc"]
        paired_tests[kname] = {
            "vs_frozen_own_structured_probe": _compact_paired_stats(sub_ad, frz_sec[fmk]["per_subject_auroc"]),
            "vs_frozen_ub_base_structured_ridge": _compact_paired_stats(sub_ad, frz_sec["ub_base"]["per_subject_auroc"]),
            "vs_Matched_Linear_PSD_EOGReg": _compact_paired_stats(sub_ad, cls_sec["Matched_Linear_PSD"]["per_subject_auroc"]),
            "vs_EEGNet_Matched_EOGReg": _compact_paired_stats(sub_ad, cls_sec["EEGNet_Matched"]["per_subject_auroc"]),
            "vs_Recentered_xDAWN_EOGReg": _compact_paired_stats(sub_ad, cls_sec["Recentered_xDAWN"]["per_subject_auroc"]),
        }
    b4["paired_statistical_tests"] = paired_tests
    ckpt[bench_key] = b4
    save_checkpoint(ckpt)


def verify_zero_nans(obj: Any, path: str = "root") -> None:
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"NaN/Inf found at {path}: {obj}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            verify_zero_nans(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for idx, v in enumerate(obj):
            verify_zero_nans(v, f"{path}[{idx}]")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--benchmarks",
        type=int,
        nargs="+",
        default=[1, 4, 3, 2],
        choices=[1, 2, 3, 4],
        help="Which benchmarks to run in order (default: 1 4 3 2).",
    )
    args = parser.parse_args()

    ckpt = load_checkpoint()
    t_start = time.perf_counter()

    dispatch = {
        1: run_benchmark_1_n2pc,
        2: run_benchmark_2_mmn,
        3: run_benchmark_3_motor21_csd,
        4: run_benchmark_4_p3,
    }
    for b_id in args.benchmarks:
        dispatch[b_id](ckpt)

    verify_zero_nans(ckpt)
    ckpt["metadata"]["last_verified_zero_nans"] = True
    ckpt["metadata"]["total_run_wallclock_s"] = time.perf_counter() - t_start
    save_checkpoint(ckpt)
    print(f"\nALL REQUESTED BENCHMARKS ({args.benchmarks}) COMPLETE & VERIFIED ZERO NaNs -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
