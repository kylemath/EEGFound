"""Complementary fairness & preprocessing-algorithms benchmark.

Covers the two dimensions not in run_paper_matched_suite.py:
  1. Classical EEG Preprocessing Algorithms Ladder + Factorial FM x Preprocessing interaction:
     - P1: Raw Minimal (0.1-30 Hz bandpass + 200 Hz resample only; original ref, no baseline, no cleaning)
     - P2: + Canonical Re-Referencing & Pre-Stimulus Baseline Correction (Kappenman et al. 2021)
     - P3: + Broadband 0.1-75 Hz, Notch 50/60, Per-Recording RobustScaler + +-20 IQR Clamp (NeuralSet recipe)
     - P4: + Supervised EOG Regression (OLS subtraction of bipolar VEOG & HEOG from all 30 scalp channels)
     - P5: + Blind-Source-Separation FastICA Ocular Artifact Removal (automated EOG-correlated IC zeroing)
     - P6: + Spherical-Spline Surface Laplacian / Current Source Density (CSD spatial de-blurring)
     - P7: + EOG-Cleaned xDAWN Spatial Filtering + Riemannian Tangent Space
     - Factorial Check: Does feeding EOG-cleaned (P4) or ICA-cleaned (P5) EEG into UB-Base & REVE-Large
       improve or hurt foundation model decoding?
  2. Fair Intended Usage for the Other 4 Foundation Models (CBraMod, LaBraM, LUNA-Huge, REVE-Large):
     - Full 2-Phase LP-FT (3-epoch head warmup -> full backbone fine-tuning) for CBraMod (4.9M) & LaBraM (5.8M)
       on unseen P3 and N170 (matching Wang et al. ICLR 2025 & Jiang et al. ICLR 2024).
     - 2-Phase LP-LoRA (r=8) for REVE-Large (to_qkv, to_out) and LUNA-Huge (qkv_proj, proj) on unseen P3.
     - Shared RobustScaler + clamp 20 rescue test for LUNA-Huge (fixing window_zscore amplitude erasure on P3 & EO/EC),
       CBraMod, and LaBraM (matching neuralbench/defaults/sweep/shared_preprocessing.yaml).
     - Multi-patch 2.0s and 4.0s context window check on P3 for 1000 ms-patch models (REVE-Large, CBraMod, LaBraM).
  3. OOD-Free EEGBCI Motor Imagery HEOG Re-Audit:
     - Broadband 0.3-75 Hz with Frontal Ocular Subspace Regression (removes <6 Hz F7-F8, AF7-AF8, Fp1/Fp2 eye
       movements while preserving full 1/f broadband spectrum and central <8 Hz MRCPs — zero OOD shift!).
     - Broadband 0.3-75 Hz restricted to 21 Central-Parietal Sensorimotor Channels (FC/C/CP strip only).
     - 8-30 Hz + Full LP-FT Fine-Tuning for CBraMod & LaBraM (adapting patch embeddings to 8-30 Hz).
"""

from __future__ import annotations

import copy
import gc
import json
import math
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import mne
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from braindecode.models import CBraMod, LUNA, Labram, REVE
from braindecode.models.labram import LABRAM_CHANNEL_ORDER
from scipy.stats import ttest_rel, wilcoxon
from sklearn.decomposition import FastICA
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from benchmark.baselines import (
    evaluate_cov_riemannian,
    evaluate_csp_lda,
    evaluate_feature_matrix,
    evaluate_xdawn_riemannian,
    extract_bandpower_features,
)
from benchmark.eeg_data import (
    ERP_CORE_CANONICAL,
    ERP_CORE_ROOT,
    SubjectRecording,
    _standardize_eeg_montage,
    load_eegbci_eyes_open_closed,
    load_eegbci_motor_imagery,
    load_erpcore_task,
)
from benchmark.foundation_models import (
    FM_SPECS,
    _preprocess_recording_for_spec,
    _resolve_reve_positions,
    extract_fm_features,
    get_device,
)

RESULTS_DIR = Path("/Users/fulkanjou/EEGFound/results")
OUT_PATH = RESULTS_DIR / "preprocessing_and_other_fms_fairness.json"


def _save(out: dict[str, Any]) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(out, indent=2))


def _load_erpcore_with_eog(task: str, subjects: list[int]) -> list[tuple[SubjectRecording, np.ndarray]]:
    """Load ERP CORE recordings alongside raw 2-channel bipolar [VEOG, HEOG] signals."""
    cfg = ERP_CORE_CANONICAL[task]
    folder_task = "ERN" if task == "LRP" else task
    task_dir = ERP_CORE_ROOT / folder_task
    out = []
    for sub_num in subjects:
        sub_name = f"sub-{sub_num:03d}"
        eeg_dir = task_dir / sub_name / "eeg"
        set_path = eeg_dir / f"{sub_name}_task-{folder_task}_eeg.set"
        ev_path = eeg_dir / f"{sub_name}_task-{folder_task}_events.tsv"
        if not set_path.exists():
            continue
        raw_full = mne.io.read_raw_eeglab(str(set_path), preload=True, verbose=False)
        ev_df = pd.read_csv(ev_path, sep="\t")
        vals = pd.to_numeric(ev_df["value"], errors="coerce")
        onsets = pd.to_numeric(ev_df["onset"], errors="coerce")
        ev_t, lbls = [], []
        if task == "P3":
            t_codes = {11, 22, 33, 44, 55}
            for onset, v in zip(onsets, vals):
                if np.isnan(v) or np.isnan(onset):
                    continue
                vi = int(v)
                if 11 <= vi <= 55 and (vi % 10) in {1, 2, 3, 4, 5} and (vi // 10) in {1, 2, 3, 4, 5}:
                    ev_t.append(float(onset)); lbls.append(1 if vi in t_codes else 0)
        elif task == "N170":
            for onset, v in zip(onsets, vals):
                if np.isnan(v) or np.isnan(onset):
                    continue
                vi = int(v)
                if 1 <= vi <= 40:
                    ev_t.append(float(onset)); lbls.append(1)
                elif 41 <= vi <= 80:
                    ev_t.append(float(onset)); lbls.append(0)
        ev_arr = np.asarray(ev_t, dtype=np.float64)
        lb_arr = np.asarray(lbls, dtype=np.int64)
        dur = raw_full.times[-1]
        valid = (ev_arr >= 2.0) & (ev_arr <= dur - 3.0)
        ev_arr, lb_arr = ev_arr[valid], lb_arr[valid]

        # Bipolar VEOG (VEOG_lower - FP2) and HEOG (HEOG_left - HEOG_right)
        veog = raw_full.get_data(picks=["VEOG_lower"])[0] - raw_full.get_data(picks=["FP2"])[0]
        heog = raw_full.get_data(picks=["HEOG_left"])[0] - raw_full.get_data(picks=["HEOG_right"])[0]
        eog_2ch = np.stack([veog, heog], axis=0)  # (2, T_orig)

        scalp_chs = [c for c in raw_full.ch_names if "EOG" not in c.upper()]
        raw_scalp, mni_pos = _standardize_eeg_montage(raw_full.copy().pick(scalp_chs))
        rec = SubjectRecording(
            subject_id=sub_name,
            subject_num=sub_num,
            raw_eeg=raw_scalp,
            event_times_s=ev_arr,
            labels=lb_arr,
            ch_names=list(raw_scalp.ch_names),
            mni_pos=mni_pos,
            meta={"task": task},
        )
        out.append((rec, eog_2ch))
    return out


def _clean_raw_eog_regression(raw: mne.io.BaseRaw, eog_2ch: np.ndarray) -> mne.io.BaseRaw:
    """OLS ocular artifact regression using high-passed (0.5-15 Hz) bipolar VEOG & HEOG."""
    rc = raw.copy()
    sf = rc.info["sfreq"]
    # High-pass EOG at 0.5-15 Hz so regression removes blinks/saccades without injecting DC drift
    eog_f = mne.filter.filter_data(eog_2ch.astype(np.float64), sfreq=sf, l_freq=0.5, h_freq=15.0, verbose=False)
    eeg_d = rc.get_data()  # (C, T)
    eeg_f = mne.filter.filter_data(eeg_d.astype(np.float64), sfreq=sf, l_freq=0.5, h_freq=15.0, verbose=False)
    # Estimate regression weights B = (eeg_f @ eog_f.T) @ inv(eog_f @ eog_f.T + reg)
    cov_eog = eog_f @ eog_f.T + 1e-12 * np.eye(eog_f.shape[0])
    B = (eeg_f @ eog_f.T) @ np.linalg.inv(cov_eog)
    rc._data = eeg_d - (B @ eog_f)
    return rc


def _clean_raw_fastica(raw: mne.io.BaseRaw, eog_2ch: np.ndarray) -> mne.io.BaseRaw:
    """Automated FastICA ocular artifact removal (fits on 1-40 Hz decimated copy, applies to continuous raw)."""
    rc = raw.copy()
    sf = rc.info["sfreq"]
    step = max(1, int(round(sf / 128.0)))
    eeg_d = rc.get_data()
    eeg_hp = mne.filter.filter_data(eeg_d.astype(np.float64), sfreq=sf, l_freq=1.0, h_freq=40.0, verbose=False)[:, ::step]
    eog_hp = mne.filter.filter_data(eog_2ch.astype(np.float64), sfreq=sf, l_freq=1.0, h_freq=15.0, verbose=False)[:, ::step]

    ica = FastICA(n_components=15, random_state=42, max_iter=300, tol=1e-3)
    S = ica.fit_transform(eeg_hp.T)  # (T_sub, 15)
    # Identify components with |r| > 0.35 correlation with VEOG or HEOG
    bad_ics = []
    for k in range(S.shape[1]):
        sk = S[:, k]
        for j in range(eog_hp.shape[0]):
            r = np.corrcoef(sk, eog_hp[j])[0, 1]
            if abs(r) > 0.35:
                bad_ics.append(k)
                break
    if bad_ics:
        # Project out bad IC columns from continuous full-rate raw data
        # X_centered = S_full @ A.T  =>  S_full = X_centered @ W.T
        mu = ica.mean_[:, None]
        S_full = ica.components_ @ (eeg_d - mu)  # (15, T)
        A = ica.mixing_  # (C, 15)
        artifact = A[:, bad_ics] @ S_full[bad_ics, :]
        rc._data = eeg_d - artifact
    return rc


def run_part1_preprocessing_ladder() -> dict[str, Any]:
    """Compare 7 EEG preprocessing algorithms + test EOG-cleaned inputs on UB-Base & REVE-Large."""
    print("\n" + "=" * 72 + "\nPART 1: 7 EEG PREPROCESSING ALGORITHMS vs FOUNDATION MODELS\n" + "=" * 72)
    out: dict[str, Any] = {}
    p3_subs = list(range(1, 17))
    n170_subs = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 14, 23, 25, 29, 32, 33]

    for task, subs_list in [("P3", p3_subs), ("N170", n170_subs)]:
        print(f"\n--- Preprocessing Ladder on ERP CORE {task} (N={len(subs_list)} subjects) ---")
        cfg = ERP_CORE_CANONICAL[task]
        pairs = _load_erpcore_with_eog(task, subs_list)
        recs_raw = [p[0] for p in pairs]

        t0 = time.perf_counter()
        recs_eogreg = [replace(r, raw_eeg=_clean_raw_eog_regression(r.raw_eeg, eog)) for r, eog in pairs]
        t_eogreg = time.perf_counter() - t0

        t0 = time.perf_counter()
        recs_ica = [replace(r, raw_eeg=_clean_raw_fastica(r.raw_eeg, eog)) for r, eog in pairs]
        t_ica = time.perf_counter() - t0

        def extract_pipeline(
            rec_list: list[SubjectRecording],
            ref_mode: str | None,
            baseline: tuple[float, float] | None,
            use_robust: bool,
            use_csd: bool,
            broadband: bool,
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            X50_l, X200_l, y_l, s_l = [], [], [], []
            for r in rec_list:
                raw = r.raw_eeg.copy()
                if ref_mode == "average":
                    raw.set_eeg_reference("average", projection=False, verbose=False)
                elif ref_mode == "mastoid":
                    raw.set_eeg_reference(["P9", "P10"], projection=False, verbose=False)
                if broadband:
                    raw.notch_filter([50.0, 60.0, 100.0, 120.0, 180.0, 240.0], verbose=False)
                    raw.filter(0.1, 75.0, fir_design="firwin", verbose=False)
                else:
                    raw.filter(0.1, 30.0, fir_design="firwin", verbose=False)
                raw.resample(200.0, verbose=False)
                if use_csd:
                    raw = mne.preprocessing.compute_current_source_density(raw, verbose=False)
                d = raw.get_data()
                if use_robust:
                    med = np.median(d, axis=1, keepdims=True)
                    iqr = np.maximum(np.percentile(d, 75, axis=1, keepdims=True) - np.percentile(d, 25, axis=1, keepdims=True), 1e-8)
                    d = np.clip((d - med) / iqr, -20.0, 20.0)
                else:
                    d = d * 1e6
                eps = []
                for tev in r.event_times_s:
                    s0 = int(round((tev - 0.2) * 200.0))
                    seg = d[:, s0 : s0 + 240].copy()  # [-0.2, +1.0s]
                    if baseline is not None:
                        seg -= seg[:, :40].mean(axis=1, keepdims=True)
                    eps.append(seg[:, 40:])  # [0.0, +1.0s] = 200 samples
                ep200 = np.stack(eps, 0).astype(np.float32)
                ep50 = ep200.reshape(len(ep200), ep200.shape[1], 50, 4).mean(-1).reshape(len(ep200), -1)
                if broadband:
                    bp = extract_bandpower_features(ep200, sfreq=200.0)
                    ep50 = np.concatenate([ep50, bp], axis=1)
                X50_l.append(ep50); X200_l.append(ep200); y_l.append(r.labels)
                s_l.append(np.full(len(r.labels), r.subject_id, dtype=object))
            return np.concatenate(X50_l, 0), np.concatenate(X200_l, 0), np.concatenate(y_l, 0), np.concatenate(s_l, 0)

        canon_ref = "average" if cfg["ref"] == "average" else "mastoid"
        task_res: dict[str, Any] = {"eogreg_time_s": t_eogreg, "ica_time_s": t_ica, "pipelines": {}}

        ladder_specs = [
            ("P1_Raw_Minimal_0.1_30Hz", recs_raw, None, None, False, False, False),
            ("P2_Canonical_Ref_Baseline", recs_raw, canon_ref, (-0.2, 0.0), False, False, False),
            ("P3_Broadband_RobustScaler", recs_raw, None, None, True, False, True),
            ("P4_EOGRegression_Clean", recs_eogreg, canon_ref, (-0.2, 0.0), True, False, True),
            ("P5_FastICA_OcularClean", recs_ica, canon_ref, (-0.2, 0.0), True, False, True),
            ("P6_Surface_Laplacian_CSD", recs_eogreg, canon_ref, (-0.2, 0.0), True, True, True),
        ]

        X200_eog_cache, y_eog_cache, s_eog_cache = None, None, None
        for pname, rlist, rmode, bmode, urob, ucsd, ubb in ladder_specs:
            tp0 = time.perf_counter()
            Xfeat, X200, yy, ss = extract_pipeline(rlist, rmode, bmode, urob, ucsd, ubb)
            if pname == "P4_EOGRegression_Clean":
                X200_eog_cache, y_eog_cache, s_eog_cache = X200, yy, ss
            rc = evaluate_feature_matrix(Xfeat, yy, ss, mode="cross_subject", classifier="logreg")
            rw = evaluate_feature_matrix(Xfeat, yy, ss, mode="within_subject", classifier="logreg")
            task_res["pipelines"][pname] = {
                "cross_auroc": rc["auroc_mean"],
                "cross_bacc": rc["bacc_mean"],
                "within_auroc": rw["auroc_mean"],
                "within_bacc": rw["bacc_mean"],
                "elapsed_s": time.perf_counter() - tp0,
            }
            print(
                f"  [{pname:28s}] Cross AUROC={rc['auroc_mean']:.4f} (BAcc={rc['bacc_mean']:.4f}) | "
                f"Within AUROC={rw['auroc_mean']:.4f}"
            )

        # P7: EOG-Regressed + xDAWN + Riemannian Tangent Space
        rc_xd = evaluate_xdawn_riemannian(X200_eog_cache, y_eog_cache, s_eog_cache, mode="cross_subject", nfilter=4)
        rw_xd = evaluate_xdawn_riemannian(X200_eog_cache, y_eog_cache, s_eog_cache, mode="within_subject", nfilter=4)
        task_res["pipelines"]["P7_EOGReg_xDAWN_Riemann"] = {
            "cross_auroc": rc_xd["auroc_mean"],
            "cross_bacc": rc_xd["bacc_mean"],
            "within_auroc": rw_xd["auroc_mean"],
            "within_bacc": rw_xd["bacc_mean"],
        }
        print(
            f"  [{'P7_EOGReg_xDAWN_Riemann':28s}] Cross AUROC={rc_xd['auroc_mean']:.4f} (BAcc={rc_xd['bacc_mean']:.4f}) | "
            f"Within AUROC={rw_xd['auroc_mean']:.4f}"
        )

        # Factorial: UB-Base & REVE-Large on EOG-Regressed AND FastICA-Cleaned EEG vs Uncleaned Official!
        for mkey in ["ub_base", "reve_large"]:
            for clean_tag, rlist in [("EOGReg", recs_eogreg), ("FastICA", recs_ica)]:
                fres = extract_fm_features(rlist, model_key=mkey, tmin=0.0, duration=1.0)
                rc = evaluate_feature_matrix(fres["X_struct"], fres["y"], fres["subject_ids"], mode="cross_subject")
                rw = evaluate_feature_matrix(fres["X_struct"], fres["y"], fres["subject_ids"], mode="within_subject")
                kname = f"FM_{mkey}_{clean_tag}_struct"
                task_res["pipelines"][kname] = {
                    "cross_auroc": rc["auroc_mean"],
                    "cross_bacc": rc["bacc_mean"],
                    "within_auroc": rw["auroc_mean"],
                }
                print(
                    f"  [{kname:28s}] Cross AUROC={rc['auroc_mean']:.4f} (BAcc={rc['bacc_mean']:.4f}) | "
                    f"Within AUROC={rw['auroc_mean']:.4f}"
                )
        out[task] = task_res
    return out


class LoRALinear(nn.Module):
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


def _disable_mps_sdpa_dropout(module: nn.Module) -> None:
    """Zero out SDPA attention dropout on MPS (PyTorch MPS SDPA raises NotImplementedError if dropout_p > 0)."""
    for m in module.modules():
        if isinstance(m, nn.MultiheadAttention):
            m.dropout = 0.0
        for attr in ("attn_drop", "attention_dropout", "dropout_p"):
            if hasattr(m, attr):
                val = getattr(m, attr)
                if isinstance(val, float) and val > 0:
                    setattr(m, attr, 0.0)
                elif isinstance(val, nn.Dropout) and val.p > 0:
                    val.p = 0.0


def _inject_lora_targets(model: nn.Module, target_names: set[str], r: int = 8) -> int:
    for p in model.parameters():
        p.requires_grad = False
    n = 0
    for mname, mod in list(model.named_modules()):
        if "final_layer" in mname or "decoder" in mname:
            continue
        for cname, child in list(mod.named_children()):
            if cname in target_names and isinstance(child, nn.Linear):
                setattr(mod, cname, LoRALinear(child, r=r, alpha=2.0 * r, dropout=0.1))
                n += 1
    return n


def _run_two_phase_adaptation_cv(
    task_recs: list[SubjectRecording],
    model_key: str,
    mode_tag: str,  # "lpft" (full fine-tune) or "lplora" (LoRA r=8)
    tmin: float = 0.0,
    duration: float = 1.0,
    warmup_epochs: int = 3,
    ft_epochs: int = 12,
    batch_size: int = 32,
) -> dict[str, Any]:
    """Two-phase LP-FT or LP-LoRA across 5-fold GroupKFold for CBraMod, LaBraM, REVE-Large, LUNA-Huge."""
    spec = FM_SPECS[model_key]
    fam = spec["family"]
    device = get_device()
    ch_names = task_recs[0].ch_names
    labram_chs = [c.upper() for c in ch_names]

    X_l, y_l, s_l, p_l = [], [], [], []
    for rec in task_recs:
        Xs, ys, _ = _preprocess_recording_for_spec(rec, spec, tmin=tmin, duration=duration)
        psub = _resolve_reve_positions(rec.ch_names, rec.mni_pos) if fam == "reve" else rec.mni_pos.astype(np.float32)
        X_l.append(Xs); y_l.append(ys)
        s_l.append(np.full(len(ys), rec.subject_id, dtype=object))
        p_l.append(np.repeat(psub[None, :, :], len(ys), axis=0))
    X_all = np.concatenate(X_l, 0); y_all = np.concatenate(y_l, 0)
    subs_all = np.concatenate(s_l, 0); pos_all = np.concatenate(p_l, 0)
    n_chans, n_times = X_all.shape[1], X_all.shape[2]

    t0 = time.perf_counter()
    gkf = GroupKFold(n_splits=5)
    all_probs = np.zeros(len(y_all), dtype=np.float64)
    all_preds_cal = np.zeros(len(y_all), dtype=np.int64)

    for fold, (tr_i, te_i) in enumerate(gkf.split(X_all, y_all, groups=subs_all)):
        torch.manual_seed(42 + fold); np.random.seed(42 + fold)

        if fam == "cbramod":
            backbone = CBraMod.from_pretrained("braindecode/cbramod-pretrained", n_outputs=2, n_chans=n_chans, n_times=n_times)
            feat_dim = n_chans * max(1, n_times // 200) * 200
        elif fam == "labram":
            backbone = Labram.from_pretrained("braindecode/labram-pretrained", n_outputs=0, n_chans=n_chans, n_times=n_times, use_mean_pooling=False)
            feat_dim = n_chans * max(1, n_times // 200) * 200
        elif fam == "reve":
            backbone = REVE.from_pretrained(spec["repo"], n_outputs=2, n_chans=n_chans, n_times=n_times)
            feat_dim = n_chans * max(1, n_times // 200) * 1216
        elif fam == "luna":
            ps = spec["kwargs"]["patch_size"]
            nt_pad = ((n_times + ps - 1) // ps) * ps
            backbone = LUNA.from_pretrained("PulpBio/LUNA", filename=spec["filename"], n_outputs=2, n_chans=n_chans, n_times=nt_pad, **spec["kwargs"])
            feat_dim = (nt_pad // ps) * (spec["kwargs"]["num_queries"] * spec["kwargs"]["embed_dim"])
        else:
            raise ValueError(fam)

        head = nn.Sequential(nn.LayerNorm(feat_dim), nn.Dropout(0.2), nn.Linear(feat_dim, 2))

        class Wrapper(nn.Module):
            def __init__(self, b: nn.Module, h: nn.Module):
                super().__init__()
                self.b = b; self.h = h

            def forward(self, xb: torch.Tensor, pb: torch.Tensor) -> torch.Tensor:
                if fam == "cbramod":
                    f = self.b(xb, return_features=True)["features"].reshape(xb.shape[0], -1)
                elif fam == "labram":
                    f = self.b(xb, ch_names=labram_chs, return_features=True)["tokens"].reshape(xb.shape[0], -1)
                elif fam == "reve":
                    f = self.b(xb, pos=pb, return_features=True)["features"].reshape(xb.shape[0], -1)
                elif fam == "luna":
                    ps = spec["kwargs"]["patch_size"]
                    rem = xb.shape[-1] % ps
                    if rem != 0:
                        xb = torch.nn.functional.pad(xb, (0, ps - rem))
                    f = self.b(xb, pos=pb, return_features=True)["features"].reshape(xb.shape[0], -1)
                return self.h(f)

        model = Wrapper(backbone, head)
        if device.type == "mps":
            _disable_mps_sdpa_dropout(model)
        model = model.to(device)
        tr_subs = np.unique(subs_all[tr_i])
        val_subs = tr_subs[fold % len(tr_subs) : fold % len(tr_subs) + max(2, len(tr_subs) // 5)]
        vm = np.isin(subs_all[tr_i], val_subs)
        itr, iva = tr_i[~vm], tr_i[vm]

        counts = np.bincount(y_all[itr], minlength=2).astype(np.float32)
        weights = torch.tensor(counts.sum() / (2.0 * np.maximum(counts, 1.0)), device=device)
        crit = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.1)

        def pred_idx(indices: np.ndarray) -> np.ndarray:
            model.eval()
            out_p = []
            with torch.no_grad():
                for i in range(0, len(indices), 64):
                    idx = indices[i : i + 64]
                    xb = torch.from_numpy(X_all[idx]).to(device)
                    pb = torch.from_numpy(pos_all[idx]).to(device)
                    with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                        lg = model(xb, pb)
                    out_p.append(torch.softmax(lg.float(), dim=-1)[:, 1].cpu().numpy())
            return np.concatenate(out_p)

        # Phase 1: 3-epoch head-only warmup (backbone frozen!)
        for p in model.b.parameters():
            p.requires_grad = False
        opt1 = torch.optim.AdamW(model.h.parameters(), lr=5e-4, weight_decay=0.0)
        for _ in range(warmup_epochs):
            model.train()
            perm = np.random.permutation(itr)
            for i in range(0, len(perm), batch_size):
                idx = perm[i : i + batch_size]
                opt1.zero_grad()
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                    lg = model(torch.from_numpy(X_all[idx]).to(device), torch.from_numpy(pos_all[idx]).to(device))
                loss = crit(lg.float(), torch.from_numpy(y_all[idx]).long().to(device))
                loss.backward(); opt1.step()

        # Phase 2: Unfreeze full backbone (LP-FT) OR inject LoRA r=8 (LP-LoRA)
        if mode_tag == "lpft":
            for p in model.b.parameters():
                p.requires_grad = True
            ft_lr, ft_wd = 1e-4, 0.05
        else:
            t_set = {"to_qkv", "to_out"} if fam == "reve" else {"qkv_proj", "proj"}
            _inject_lora_targets(model.b, t_set, r=8)
            model.to(device)
            ft_lr, ft_wd = 3e-4, 0.01

        trainable = [p for p in model.parameters() if p.requires_grad]
        opt2 = torch.optim.AdamW(trainable, lr=ft_lr, weight_decay=ft_wd)
        sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=ft_epochs)

        best_auc = -1.0
        best_va_p, best_te_p = pred_idx(iva), pred_idx(te_i)
        best_auc = float(roc_auc_score(y_all[iva], best_va_p))

        for _ in range(ft_epochs):
            model.train()
            perm = np.random.permutation(itr)
            for i in range(0, len(perm), batch_size):
                idx = perm[i : i + batch_size]
                opt2.zero_grad()
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                    lg = model(torch.from_numpy(X_all[idx]).to(device), torch.from_numpy(pos_all[idx]).to(device))
                loss = crit(lg.float(), torch.from_numpy(y_all[idx]).long().to(device))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                opt2.step()
            sched2.step()
            va_p = pred_idx(iva)
            auc = float(roc_auc_score(y_all[iva], va_p))
            if auc > best_auc:
                best_auc = auc
                best_va_p = va_p
                best_te_p = pred_idx(te_i)

        ths = np.quantile(best_va_p, np.linspace(0.05, 0.95, 91))
        th_cal = float(max(ths, key=lambda th: balanced_accuracy_score(y_all[iva], (best_va_p >= th).astype(int))))
        all_probs[te_i] = best_te_p
        all_preds_cal[te_i] = (best_te_p >= th_cal).astype(int)

        del model, backbone, head
        gc.collect()
        if device.type == "mps":
            torch.mps.empty_cache()

    per_sub_auc = {str(s): float(roc_auc_score(y_all[subs_all == s], all_probs[subs_all == s])) for s in sorted(set(subs_all))}
    per_sub_bacc = {str(s): float(balanced_accuracy_score(y_all[subs_all == s], all_preds_cal[subs_all == s])) for s in sorted(set(subs_all))}
    return {
        "auroc_mean": float(np.mean(list(per_sub_auc.values()))),
        "auroc_std": float(np.std(list(per_sub_auc.values()), ddof=1)),
        "bacc_cal_mean": float(np.mean(list(per_sub_bacc.values()))),
        "per_subject_auroc": per_sub_auc,
        "elapsed_s": time.perf_counter() - t0,
    }


def run_part2_other_fms_fairness() -> dict[str, Any]:
    """Test LP-FT / LP-LoRA, shared RobustScaler, and 2s/4s windows on CBraMod, LaBraM, LUNA-Huge, REVE-Large."""
    print("\n" + "=" * 72 + "\nPART 2: INTENDED LP-FT / LP-LoRA, SHARED SCALING & MULTI-PATCH WINDOWS\n" + "=" * 72)
    out: dict[str, Any] = {"lpft_and_lplora": {}, "shared_robust_scaler": {}, "multi_patch_windows_p3": {}}

    p3_recs = load_erpcore_task("P3", subjects=list(range(1, 17)))
    n170_recs = load_erpcore_task("N170")

    # 2A. Full LP-FT for CBraMod & LaBraM (P3 & N170) + 2-phase LP-LoRA for LUNA-Huge & REVE-Large (P3)
    for task_name, recs in [("P3", p3_recs), ("N170", n170_recs)]:
        out["lpft_and_lplora"][task_name] = {}
        for mkey in ["cbramod", "labram"]:
            r = _run_two_phase_adaptation_cv(recs, mkey, mode_tag="lpft", ft_epochs=12, batch_size=32)
            out["lpft_and_lplora"][task_name][f"{mkey}_LP_FT"] = r
            print(f"  [{task_name} {mkey:10s} Full LP-FT] Cross AUROC={r['auroc_mean']:.4f} (±{r['auroc_std']:.4f}) BAcc_cal={r['bacc_cal_mean']:.4f} ({r['elapsed_s']:.1f}s)")

    for mkey, bs, ep in [("luna_huge", 16, 6), ("reve_large", 12, 5)]:
        r = _run_two_phase_adaptation_cv(p3_recs, mkey, mode_tag="lplora", ft_epochs=ep, batch_size=bs)
        out["lpft_and_lplora"]["P3"][f"{mkey}_LP_LoRA_r8"] = r
        print(f"  [P3 {mkey:10s} LP-LoRA r=8] Cross AUROC={r['auroc_mean']:.4f} (±{r['auroc_std']:.4f}) BAcc_cal={r['bacc_cal_mean']:.4f} ({r['elapsed_s']:.1f}s)")

    # 2B. Shared RobustScaler + clamp 20 rescue test (neuralbench/defaults/sweep/shared_preprocessing.yaml)
    print("\n--- Testing Shared RobustScaler + Clamp 20 on LUNA-Huge, CBraMod, LaBraM ---")
    eo_recs = load_eegbci_eyes_open_closed(max_subjects=20)
    for mkey in ["luna_huge", "cbramod", "labram"]:
        saved = copy.deepcopy(FM_SPECS[mkey])
        FM_SPECS[mkey]["scaler"] = "robust"
        FM_SPECS[mkey]["clamp"] = 20.0
        FM_SPECS[mkey]["l_freq"] = 0.1
        FM_SPECS[mkey]["h_freq"] = 75.0
        FM_SPECS[mkey]["notch"] = [50.0, 60.0]

        f_p3 = extract_fm_features(p3_recs, model_key=mkey, tmin=0.0, duration=1.0)
        rc_p3 = evaluate_feature_matrix(f_p3["X_struct"], f_p3["y"], f_p3["subject_ids"], mode="cross_subject")
        rw_p3 = evaluate_feature_matrix(f_p3["X_struct"], f_p3["y"], f_p3["subject_ids"], mode="within_subject")

        res_entry = {"P3_cross": rc_p3["auroc_mean"], "P3_within": rw_p3["auroc_mean"]}
        if mkey == "luna_huge":
            f_eo = extract_fm_features(eo_recs, model_key=mkey, tmin=0.0, duration=2.0, batch_size=24)
            rc_eo = evaluate_feature_matrix(f_eo["X_struct"], f_eo["y"], f_eo["subject_ids"], mode="cross_subject")
            rw_eo = evaluate_feature_matrix(f_eo["X_struct"], f_eo["y"], f_eo["subject_ids"], mode="within_subject")
            res_entry["EO_EC_cross"] = rc_eo["auroc_mean"]
            res_entry["EO_EC_within"] = rw_eo["auroc_mean"]

        FM_SPECS[mkey] = saved
        out["shared_robust_scaler"][mkey] = res_entry
        print(f"  [Shared RobustScaler] {mkey:12s}: {res_entry}")

    # 2C. Multi-patch 2.0s [-0.5, 1.5s] and 4.0s [-1.5, 2.5s] windows on P3 for 1000ms-patch models
    print("\n--- Testing Multi-Second Windows (2.0s & 4.0s -> n_patches=2,4) on P3 ---")
    for win_name, tmin, dur in [("2s_-0.5_to_1.5", -0.5, 2.0), ("4s_-1.5_to_2.5", -1.5, 4.0)]:
        w_dict: dict[str, Any] = {}
        # Input-matched MVPA+PSD on exact same window
        Xl, yl, sl = [], [], []
        for r in p3_recs:
            Xs, ys, _ = _preprocess_recording_for_spec(r, FM_SPECS["ub_base"], tmin=tmin, duration=dur)
            Xl.append(Xs); yl.append(ys); sl.append(np.full(len(ys), r.subject_id, dtype=object))
        X200 = np.concatenate(Xl, 0); yy = np.concatenate(yl, 0); ss = np.concatenate(sl, 0)
        nb = X200.shape[-1] // 4
        X50 = X200[:, :, : nb * 4].reshape(len(yy), 30, nb, 4).mean(-1).reshape(len(yy), -1)
        Xpsd = np.concatenate([X50, extract_bandpower_features(X200, sfreq=200.0)], axis=1)
        w_dict["Matched_MVPA_PSD_cross"] = evaluate_feature_matrix(Xpsd, yy, ss, mode="cross_subject")["auroc_mean"]

        for mkey in ["ub_base", "reve_large", "cbramod", "labram"]:
            fres = extract_fm_features(p3_recs, model_key=mkey, tmin=tmin, duration=dur, batch_size=16)
            w_dict[f"{mkey}_struct_cross"] = evaluate_feature_matrix(fres["X_struct"], fres["y"], fres["subject_ids"], mode="cross_subject")["auroc_mean"]
        out["multi_patch_windows_p3"][win_name] = w_dict
        print(f"  [{win_name}] {w_dict}")
    return out


def run_part3_ood_free_eegbci_heog() -> dict[str, Any]:
    """OOD-Free EEGBCI Motor Imagery HEOG audit (Frontal EOG regression & Sensorimotor strip in 0.3-75 Hz)."""
    print("\n" + "=" * 72 + "\nPART 3: OOD-FREE EEGBCI MOTOR IMAGERY RE-AUDIT (BROADBAND EOG-CLEANED)\n" + "=" * 72)
    recs = load_eegbci_motor_imagery(max_subjects=20)
    out: dict[str, Any] = {}

    # 1. Regress out slow (<6 Hz) frontal ocular subspace [F7-F8, AF7-AF8, Fp1-Fp2, Fp1+Fp2] while keeping 0.3-75 Hz!
    recs_eog_clean = []
    for r in recs:
        rc = r.raw_eeg.copy()
        sf = rc.info["sfreq"]
        chs = r.ch_names
        d = rc.get_data()
        eog_sigs = np.stack(
            [
                d[chs.index("F7")] - d[chs.index("F8")],
                d[chs.index("AF7")] - d[chs.index("AF8")],
                d[chs.index("Fp1")] - d[chs.index("Fp2")],
                0.5 * (d[chs.index("Fp1")] + d[chs.index("Fp2")]),
            ],
            axis=0,
        )
        eog_low = mne.filter.filter_data(eog_sigs.astype(np.float64), sfreq=sf, l_freq=0.3, h_freq=6.0, verbose=False)
        d_low = mne.filter.filter_data(d.astype(np.float64), sfreq=sf, l_freq=0.3, h_freq=6.0, verbose=False)
        B = (d_low @ eog_low.T) @ np.linalg.inv(eog_low @ eog_low.T + 1e-12 * np.eye(4))
        rc._data = d - (B @ eog_low)
        recs_eog_clean.append(replace(r, raw_eeg=rc))

    # 2. Sensorimotor central-parietal strip only (21 FC/C/CP channels — zero frontal electrodes, full 0.3-75 Hz!)
    sm_names = ["FC5", "FC3", "FC1", "FCz", "FC2", "FC4", "FC6", "C5", "C3", "C1", "Cz", "C2", "C4", "C6", "CP5", "CP3", "CP1", "CPz", "CP2", "CP4", "CP6"]
    recs_sm = []
    for r in recs:
        keep = [c for c in sm_names if c in r.ch_names]
        idx = [r.ch_names.index(c) for c in keep]
        rc = r.raw_eeg.copy().pick(keep)
        recs_sm.append(replace(r, raw_eeg=rc, ch_names=keep, mni_pos=r.mni_pos[idx]))

    out["broadband_eog_regressed"] = {}
    out["broadband_sensorimotor_21ch"] = {}
    for mkey in ["ub_base", "reve_large", "luna_huge", "cbramod", "labram"]:
        f1 = extract_fm_features(recs_eog_clean, model_key=mkey, tmin=0.0, duration=4.0, batch_size=16)
        rc1 = evaluate_feature_matrix(f1["X_struct"], f1["y"], f1["subject_ids"], mode="cross_subject")["auroc_mean"]
        rw1 = evaluate_feature_matrix(f1["X_struct"], f1["y"], f1["subject_ids"], mode="within_subject")["auroc_mean"]
        out["broadband_eog_regressed"][mkey] = {"cross": rc1, "within": rw1}

        f2 = extract_fm_features(recs_sm, model_key=mkey, tmin=0.0, duration=4.0, batch_size=16)
        rc2 = evaluate_feature_matrix(f2["X_struct"], f2["y"], f2["subject_ids"], mode="cross_subject")["auroc_mean"]
        rw2 = evaluate_feature_matrix(f2["X_struct"], f2["y"], f2["subject_ids"], mode="within_subject")["auroc_mean"]
        out["broadband_sensorimotor_21ch"][mkey] = {"cross": rc2, "within": rw2}
        print(f"  [EEGBCI OOD-Free] {mkey:10s} | EOG-Regressed Cross={rc1:.4f} Within={rw1:.4f} | SM-21ch Cross={rc2:.4f} Within={rw2:.4f}")

    # Classical CSP+LDA on the exact same 21 sensorimotor channels (8-30 Hz)
    from benchmark.run_non_erp import _extract_clean_epochs

    ep_sm, y_sm, s_sm, _ = _extract_clean_epochs(recs_sm, 8.0, 30.0, 160.0, tmin=0.0, duration=4.0)
    out["CSP_LDA_sensorimotor_21ch"] = {
        "cross": evaluate_csp_lda(ep_sm, y_sm, s_sm, mode="cross_subject", n_components=6)["auroc_mean"],
        "within": evaluate_csp_lda(ep_sm, y_sm, s_sm, mode="within_subject", n_components=6)["auroc_mean"],
    }
    print(f"  [EEGBCI OOD-Free] CSP+LDA 21ch | Cross={out['CSP_LDA_sensorimotor_21ch']['cross']:.4f} Within={out['CSP_LDA_sensorimotor_21ch']['within']:.4f}")

    # 3. End-to-end LP-FT on 8-30 Hz for CBraMod (allows patch embeddings to adapt to 8-30 Hz!)
    recs_8_30 = []
    for r in recs:
        rc = r.raw_eeg.copy(); rc.filter(8.0, 30.0, fir_design="firwin", verbose=False)
        recs_8_30.append(replace(r, raw_eeg=rc))
    saved_cb = copy.deepcopy(FM_SPECS["cbramod"])
    FM_SPECS["cbramod"]["l_freq"], FM_SPECS["cbramod"]["h_freq"] = 8.0, 30.0
    r_cb_ft = _run_two_phase_adaptation_cv(recs_8_30, "cbramod", mode_tag="lpft", duration=4.0, ft_epochs=12, batch_size=24)
    FM_SPECS["cbramod"] = saved_cb
    out["cbramod_8_30Hz_LP_FT_cross"] = r_cb_ft["auroc_mean"]
    print(f"  [EEGBCI 8-30Hz LP-FT] CBraMod Cross AUROC={r_cb_ft['auroc_mean']:.4f} ({r_cb_ft['elapsed_s']:.1f}s)")
    return out


def run_part4_ub_paper_matched_completion() -> dict[str, Any]:
    """Complete exact NeuralBench seed=33 40-subject P3 (AP-LoRA, Full AP-FT, SimpleConvTimeAgg, Deep4Net) & sparse montages."""
    print("\n" + "=" * 72 + "\nPART 4: FULL 40-SUB P3 EXACT NEURALBENCH SPLIT (AP-FT, AP-LoRA, CNNs) & SPARSE MONTAGES\n" + "=" * 72)
    import yaml
    from braindecode.models import Deep4Net
    from neuraltrain.models.simpleconv import SimpleConvTimeAgg
    from pyriemann.estimation import XdawnCovariances
    from pyriemann.tangentspace import TangentSpace
    from sklearn.model_selection import train_test_split
    from universal_brain import load_encoder
    from benchmark.baselines import _exact_l2_logreg_fit_predict
    from benchmark.run_fairness_audit import UBAttentiveClassifier, _inject_lora

    recs = load_erpcore_task("P3")  # loads all 40 subjects!
    print(f"Loaded {len(recs)} P3 subjects for full-cohort NeuralBench evaluation")
    X_l, y_l, s_l, p_l = [], [], [], []
    for rec in recs:
        Xs, ys, _ = _preprocess_recording_for_spec(rec, FM_SPECS["ub_base"], tmin=0.0, duration=1.0)
        X_l.append(Xs); y_l.append(ys)
        s_l.append(np.full(len(ys), rec.subject_id, dtype=object))
        p_l.append(np.repeat(rec.mni_pos.astype(np.float32)[None, :, :], len(ys), axis=0))
    X200 = np.concatenate(X_l, 0); y = np.concatenate(y_l, 0); subs = np.concatenate(s_l, 0); pos = np.concatenate(p_l, 0)
    X50 = X200.reshape(len(y), 30, 50, 4).mean(-1).reshape(len(y), -1)
    X_psd = np.concatenate([X50, extract_bandpower_features(X200, sfreq=200.0)], axis=1)

    sub_nums = sorted(set(int(str(s).split("-")[1]) for s in subs), key=lambda n: str(n))
    tr_val, test_nums = train_test_split(sub_nums, test_size=0.2, random_state=33, shuffle=True)
    tr_nums, val_nums = train_test_split(tr_val, test_size=0.2 / 0.8, random_state=33, shuffle=True)
    m_tr = np.isin(subs, [f"sub-{n:03d}" for n in tr_nums])
    m_va = np.isin(subs, [f"sub-{n:03d}" for n in val_nums])
    m_te = np.isin(subs, [f"sub-{n:03d}" for n in test_nums])

    def eval_cal(p_va: np.ndarray, p_te: np.ndarray) -> dict[str, Any]:
        ths = np.quantile(p_va, np.linspace(0.05, 0.95, 91))
        th = float(max(ths, key=lambda t: balanced_accuracy_score(y[m_va], (p_va >= t).astype(int))))
        ps_auc = {str(s): float(roc_auc_score(y[m_te][subs[m_te] == s], p_te[subs[m_te] == s])) for s in sorted(set(subs[m_te]))}
        return {
            "bacc_05": float(balanced_accuracy_score(y[m_te], (p_te >= 0.5).astype(int))),
            "bacc_cal": float(balanced_accuracy_score(y[m_te], (p_te >= th).astype(int))),
            "auroc_sub_mean": float(np.mean(list(ps_auc.values()))),
            "per_sub_auroc": ps_auc,
        }

    out: dict[str, Any] = {"n_subjects": len(recs), "nb_seed33_split": {}, "sparse_montages_16sub": {}}

    # Classical baselines on exact seed=33 24/8/8 split
    pva, _ = _exact_l2_logreg_fit_predict(X_psd[m_tr], y[m_tr], X_psd[m_va])
    pte, _ = _exact_l2_logreg_fit_predict(X_psd[m_tr], y[m_tr], X_psd[m_te])
    out["nb_seed33_split"]["Matched_MVPA_PSD_LR"] = eval_cal(pva, pte)

    xd = XdawnCovariances(nfilter=4, estimator="oas", xdawn_estimator="oas")
    ts = TangentSpace(metric="riemann")
    Ztr = ts.fit_transform(xd.fit_transform(X200[m_tr].astype(np.float64), y[m_tr]))
    Zva = ts.transform(xd.transform(X200[m_va].astype(np.float64)))
    Zte = ts.transform(xd.transform(X200[m_te].astype(np.float64)))
    pva_x, _ = _exact_l2_logreg_fit_predict(Ztr, y[m_tr], Zva)
    pte_x, _ = _exact_l2_logreg_fit_predict(Ztr, y[m_tr], Zte)
    out["nb_seed33_split"]["Matched_xDAWN_Riemann"] = eval_cal(pva_x, pte_x)
    print(f"  [NB-40] Matched_MVPA_PSD_LR   : { {k: round(v,4) for k,v in out['nb_seed33_split']['Matched_MVPA_PSD_LR'].items() if k!='per_sub_auroc'} }")
    print(f"  [NB-40] Matched_xDAWN_Riemann : { {k: round(v,4) for k,v in out['nb_seed33_split']['Matched_xDAWN_Riemann'].items() if k!='per_sub_auroc'} }")

    device = get_device()
    counts = np.bincount(y[m_tr], minlength=2).astype(np.float32)
    weights = torch.tensor(counts.sum() / (2.0 * np.maximum(counts, 1.0)), device=device)
    crit = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.1)

    # SimpleConvTimeAgg & Deep4Net on exact seed=33 24/8/8 split
    sc_cfg = yaml.safe_load(open("/Users/fulkanjou/EEGFound/venv/lib/python3.12/site-packages/neuralbench/models/simpleconv_time_agg.yaml"))["brain_model_config"]
    for cnn_name, make_fn, lr, takes_pos in [
        ("SimpleConvTimeAgg", lambda: SimpleConvTimeAgg(**sc_cfg).build(n_spatial_locations=30, n_outputs=2), 3e-4, True),
        ("Deep4Net", lambda: Deep4Net(n_chans=30, n_outputs=2, n_times=200, final_conv_length="auto"), 1e-3, False),
    ]:
        torch.manual_seed(33); np.random.seed(33)
        m = make_fn().to(device)
        opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=25)
        Xtr_s, Xva_s, Xte_s = X200[m_tr], X200[m_va], X200[m_te]
        ptr_s, pva_s, pte_s = pos[m_tr], pos[m_va], pos[m_te]
        ytr_s = y[m_tr]

        def pred_cnn(Xa, Pa):
            m.eval(); ps = []
            with torch.no_grad():
                for i in range(0, len(Xa), 128):
                    xb = torch.from_numpy(Xa[i:i+128]).to(device)
                    pb = torch.from_numpy(Pa[i:i+128]).to(device)
                    lg = m(xb, channel_positions=pb) if takes_pos else m(xb)
                    ps.append(torch.softmax(lg.float(), dim=-1)[:, 1].cpu().numpy())
            return np.concatenate(ps)

        best_a, b_va, b_te = -1.0, None, None
        for _ in range(25):
            m.train()
            perm = np.random.permutation(len(ytr_s))
            for i in range(0, len(perm), 64):
                idx = perm[i:i+64]; opt.zero_grad()
                xb = torch.from_numpy(Xtr_s[idx]).to(device); pb = torch.from_numpy(ptr_s[idx]).to(device)
                lg = m(xb, channel_positions=pb) if takes_pos else m(xb)
                loss = crit(lg.float(), torch.from_numpy(ytr_s[idx]).long().to(device))
                loss.backward(); opt.step()
            sched.step()
            pv = pred_cnn(Xva_s, pva_s)
            a = float(roc_auc_score(y[m_va], pv))
            if a > best_a:
                best_a = a; b_va = pv; b_te = pred_cnn(Xte_s, pte_s)
        out["nb_seed33_split"][cnn_name] = eval_cal(b_va, b_te)
        print(f"  [NB-40] {cnn_name:22s}: { {k: round(v,4) for k,v in out['nb_seed33_split'][cnn_name].items() if k!='per_sub_auroc'} }")
        del m

    # Exact NeuralBench Two-Phase UB-Base: AP-Frozen, AP-LoRA (r=8), and Full AP-FT (85.4M all unfrozen!)
    for strat in ["ap_frozen", "ap_lora", "ap_ft"]:
        torch.manual_seed(33); np.random.seed(33)
        enc = load_encoder("base", device="eeg", progress=False)
        model = UBAttentiveClassifier(enc, emb_dim=768, num_heads=8, n_classes=2)
        if device.type == "mps":
            _disable_mps_sdpa_dropout(model)
        model = model.to(device)

        def pred_ub(Xa, Pa):
            model.eval(); ps = []
            with torch.no_grad():
                for i in range(0, len(Xa), 64):
                    xb = torch.from_numpy(Xa[i:i+64]).to(device); pb = torch.from_numpy(Pa[i:i+64]).to(device)
                    with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                        lg = model(xb, pb)
                    ps.append(torch.softmax(lg.float(), dim=-1)[:, 1].cpu().numpy())
            return np.concatenate(ps)

        # Phase 1: 3-epoch AttentivePool + head warmup (5e-4, wd=0)
        for p in model.encoder.parameters():
            p.requires_grad = False
        head_params = list(model.pool.parameters()) + list(model.head.parameters())
        opt1 = torch.optim.AdamW(head_params, lr=5e-4, weight_decay=0.0)
        n_w = 18 if strat == "ap_frozen" else 3
        best_a, b_va, b_te = -1.0, None, None
        for _ in range(n_w):
            model.train()
            perm = np.random.permutation(int(m_tr.sum()))
            Xtr_s, ptr_s, ytr_s = X200[m_tr], pos[m_tr], y[m_tr]
            for i in range(0, len(perm), 32):
                idx = perm[i:i+32]; opt1.zero_grad()
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                    lg = model(torch.from_numpy(Xtr_s[idx]).to(device), torch.from_numpy(ptr_s[idx]).to(device))
                loss = crit(lg.float(), torch.from_numpy(ytr_s[idx]).long().to(device))
                loss.backward(); opt1.step()
            pv = pred_ub(X200[m_va], pos[m_va])
            a = float(roc_auc_score(y[m_va], pv))
            if a > best_a:
                best_a = a; b_va = pv; b_te = pred_ub(X200[m_te], pos[m_te])

        if strat != "ap_frozen":
            if strat == "ap_lora":
                _inject_lora(model.encoder, r=8, alpha=16.0, dropout=0.1)
                model.to(device)
                ft_lr, ft_wd = 3e-4, 0.0
            else:
                for p in model.encoder.parameters():
                    p.requires_grad = True
                ft_lr, ft_wd = 1e-4, 0.05
            trainable = [p for p in model.parameters() if p.requires_grad]
            opt2 = torch.optim.AdamW(trainable, lr=ft_lr, weight_decay=ft_wd)
            sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=10)
            for _ in range(10):
                model.train()
                perm = np.random.permutation(int(m_tr.sum()))
                Xtr_s, ptr_s, ytr_s = X200[m_tr], pos[m_tr], y[m_tr]
                for i in range(0, len(perm), 32):
                    idx = perm[i:i+32]; opt2.zero_grad()
                    with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                        lg = model(torch.from_numpy(Xtr_s[idx]).to(device), torch.from_numpy(ptr_s[idx]).to(device))
                    loss = crit(lg.float(), torch.from_numpy(ytr_s[idx]).long().to(device))
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                    opt2.step()
                sched2.step()
                pv = pred_ub(X200[m_va], pos[m_va])
                a = float(roc_auc_score(y[m_va], pv))
                if a > best_a:
                    best_a = a; b_va = pv; b_te = pred_ub(X200[m_te], pos[m_te])

        out["nb_seed33_split"][f"UB_Base_{strat}"] = eval_cal(b_va, b_te)
        print(f"  [NB-40] UB_Base_{strat:14s}: { {k: round(v,4) for k,v in out['nb_seed33_split'][f'UB_Base_{strat}'].items() if k!='per_sub_auroc'} }")
        del model, enc
        gc.collect()
        if device.type == "mps":
            torch.mps.empty_cache()

    # Sparse 4-ch & 8-ch portable EEG montages (16 subjects, 5-fold GroupKFold, mirroring Paper Fig. S9c)
    recs16 = recs[:16]
    for sname, keep_chs in [
        ("4ch_midline", ["Fz", "Cz", "Pz", "Oz"]),
        ("4ch_muse_like", ["Fp1", "Fp2", "P7", "P8"]),
        ("8ch_portable", ["Fz", "Cz", "Pz", "Oz", "C3", "C4", "P7", "P8"]),
    ]:
        sub_recs = []
        for r in recs16:
            rc = r.raw_eeg.copy().pick(keep_chs)
            idx = [r.ch_names.index(c) for c in keep_chs]
            sub_recs.append(replace(r, raw_eeg=rc, ch_names=list(rc.ch_names), mni_pos=r.mni_pos[idx]))
        m16 = np.isin(subs, [r.subject_id for r in recs16])
        ch_idx = [recs[0].ch_names.index(c) for c in keep_chs]
        Xsub = X200[m16][:, ch_idx, :]
        Xsub_psd = np.concatenate([Xsub.reshape(len(Xsub), len(keep_chs), 50, 4).mean(-1).reshape(len(Xsub), -1), extract_bandpower_features(Xsub, sfreq=200.0)], axis=1)
        r_psd = evaluate_feature_matrix(Xsub_psd, y[m16], subs[m16], mode="cross_subject")["auroc_mean"]
        f_ub = extract_fm_features(sub_recs, model_key="ub_base", tmin=0.0, duration=1.0)
        r_ub = evaluate_feature_matrix(f_ub["X_struct"], f_ub["y"], f_ub["subject_ids"], mode="cross_subject")["auroc_mean"]
        out["sparse_montages_16sub"][sname] = {"Matched_MVPA_PSD_cross": r_psd, "UB_Base_struct_cross": r_ub}
        print(f"  [Sparse {sname:13s}] Matched_MVPA_PSD={r_psd:.4f} vs UB-Base={r_ub:.4f} (Δ={r_ub-r_psd:+.4f})")

    return out


def main() -> None:
    out: dict[str, Any] = json.loads(OUT_PATH.read_text()) if OUT_PATH.exists() else {}
    if "part1_preprocessing_ladder" not in out:
        out["part1_preprocessing_ladder"] = run_part1_preprocessing_ladder()
        _save(out)
    else:
        print("Skipping part1_preprocessing_ladder (already saved in JSON).")
    if "part2_other_fms_fairness" not in out:
        out["part2_other_fms_fairness"] = run_part2_other_fms_fairness()
        _save(out)
    else:
        print("Skipping part2_other_fms_fairness (already saved in JSON).")
    if "part3_ood_free_eegbci" not in out:
        out["part3_ood_free_eegbci"] = run_part3_ood_free_eegbci_heog()
        _save(out)
    else:
        print("Skipping part3_ood_free_eegbci (already saved in JSON).")
    if "part4_ub_paper_matched_completion" not in out:
        out["part4_ub_paper_matched_completion"] = run_part4_ub_paper_matched_completion()
        _save(out)
    else:
        print("Skipping part4_ub_paper_matched_completion (already saved in JSON).")
    print(f"\nALL COMPLEMENTARY FAIRNESS & PREPROCESSING BENCHMARKS SAVED -> {OUT_PATH}")


if __name__ == "__main__":
    main()
