"""Batch A Compute Suite (Local MPS/CPU):
  1. K-M2.1 / B-M6: Uniform >500 uV railed-channel audit across all ERP CORE tasks
     + railed-guarded Stage-1 P3 & N2pc (N=40) benchmark delta audit across classical + 5 FMs
  2. B-M2.1: LaBraM [50, 60] Hz US notch check on EEGBCI 21-ch Raw & CSD (N=20 holdout)
  3. B-M2.5: X_mean vs. X_struct MI flattening check on EEGBCI 21-ch Raw & CSD (all 5 FMs)
  4. B-M2.4: Uniform 8.0 s context slicing (central 1.0 s patch) across ALL 5 FMs on P3 (N=40)

Writes strictly RFC-8259 JSON incrementally to:
  funnel_revamp/results/batchA_guard_eegbci_ctx8s_v1.json
"""

from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import mne
import numpy as np
import torch
from scipy.signal import welch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from benchmark.baselines import evaluate_feature_matrix, evaluate_xdawn_riemannian, extract_erpcore_human_epochs
from benchmark.eeg_data import (
    ERP_CORE_CANONICAL,
    get_eegbci_ub_holdout_subjects,
    load_eegbci_motor_imagery,
    load_erpcore_task,
)
from benchmark.foundation_models import extract_fm_features, get_device
from benchmark.run_round2_revision import recenter_epochs_per_subject

mne.set_log_level("ERROR")
OUT_JSON = ROOT / "funnel_revamp" / "results" / "batchA_guard_eegbci_ctx8s_v1.json"


def _free_mem() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        torch.mps.empty_cache()


def _save(out: dict[str, Any]) -> None:
    OUT_JSON.write_text(json.dumps(out, indent=2, allow_nan=False))


def _summarize(ev: dict[str, Any]) -> dict[str, Any]:
    vals = list(ev["per_subject_auroc"].values())
    return {
        "mean": float(np.mean(vals)),
        "sem": float(np.std(vals, ddof=1) / np.sqrt(len(vals))) if len(vals) > 1 else 0.0,
        "n": int(len(vals)),
    }


def _extract_psd_features(ep_200: np.ndarray, sfreq: float = 200.0) -> np.ndarray:
    """Simple matched log-bandpower (delta/theta/alpha/beta/gamma) + 50 Hz ERP features."""
    bands = [(1, 4), (4, 8), (8, 13), (13, 30), (30, 75)]
    freqs, psd = welch(ep_200, fs=sfreq, nperseg=min(128, ep_200.shape[-1]), axis=-1)
    bp = []
    for f0, f1 in bands:
        m = (freqs >= f0) & (freqs < f1)
        bp.append(np.log1p(np.maximum(psd[..., m].mean(axis=-1), 0.0)))
    return np.concatenate(bp, axis=-1).astype(np.float32)


def main() -> None:
    t0 = time.perf_counter()
    device = get_device()
    print(f"=== Batch A: Uniform Guard / EEGBCI LaBraM + X_struct / Uniform 8s Context (device={device}) ===", flush=True)
    out: dict[str, Any] = json.loads(OUT_JSON.read_text()) if OUT_JSON.exists() else {"device": str(device)}
    fms = ["ub_base", "reve_large", "luna_huge", "cbramod", "labram"]
    p3_recs = None

    # 1. Railed-channel audit across all ERP CORE tasks (skip if already checkpointed)
    if "railed_channel_audit_all_tasks" not in out:
        print("\n[1/4] Auditing uniform >500 uV railed channels across ERP CORE...", flush=True)
        railed_audit: dict[str, Any] = {}
        n2pc_recs = None
        for task in ("P3", "N2pc", "N170", "MMN", "ERN", "LRP", "N400"):
            try:
                recs = load_erpcore_task(task, subjects=list(range(1, 41)), guard_railed_channels=True)
                rep = {r.subject_id: r.meta.get("railed_channels_repaired", []) for r in recs if r.meta.get("railed_channels_repaired")}
                railed_audit[task] = {"n_subjects_loaded": len(recs), "railed_repaired": rep}
                print(f"  [{task:4s}] n={len(recs)} | repaired={rep}", flush=True)
                if task == "P3":
                    p3_recs = recs
                elif task == "N2pc":
                    n2pc_recs = recs
                else:
                    del recs
            except Exception as exc:
                railed_audit[task] = {"error": str(exc)}
                print(f"  [{task:4s}] ERROR: {exc}", flush=True)
        out["railed_channel_audit_all_tasks"] = railed_audit
        _save(out)
    else:
        print("\n[1/4] Loaded checkpointed railed_channel_audit_all_tasks.", flush=True)

    # 2. Railed-guarded Stage-1 P3 & N2pc (skip if already checkpointed)
    if "stage1_railed_guarded_n40" in out:
        print("[2/4] Loaded checkpointed stage1_railed_guarded_n40.", flush=True)
        stage1_guarded = out["stage1_railed_guarded_n40"]
    else:
        print("\n[2/4] Railed-guarded Stage-1 P3 & N2pc (N=40)...", flush=True)
        stage1_guarded = {}
        if p3_recs is None:
            p3_recs = load_erpcore_task("P3", subjects=list(range(1, 41)), guard_railed_channels=True)
        n2pc_recs = load_erpcore_task("N2pc", subjects=list(range(1, 41)), guard_railed_channels=True)
        for task, recs in (("P3", p3_recs), ("N2pc", n2pc_recs)):
            cfg = ERP_CORE_CANONICAL[task]
            tres: dict[str, Any] = {}
            h = extract_erpcore_human_epochs(recs, task)
            X_mvpa = h["epochs_50"].reshape(len(h["y"]), -1)
            tres["Canonical_MVPA"] = _summarize(evaluate_feature_matrix(X_mvpa, h["y"], h["subject_ids"], mode="cross_subject", classifier="lda"))
            X_psd = _extract_psd_features(h["epochs_200"])
            tres["Matched_Linear_PSD"] = _summarize(evaluate_feature_matrix(np.concatenate([X_mvpa, X_psd], axis=1), h["y"], h["subject_ids"], mode="cross_subject", classifier="lda"))
            X_rec = recenter_epochs_per_subject(h["epochs_200"], h["subject_ids"], method="riemann")
            tres["Recentered_xDAWN"] = _summarize(evaluate_xdawn_riemannian(X_rec, h["y"], h["subject_ids"], mode="cross_subject"))
            for mk in fms:
                fm = extract_fm_features(recs, mk, tmin=cfg["fm_tmin"], duration=cfg["fm_duration"], batch_size=32)
                ev = evaluate_feature_matrix(fm["X_struct"], fm["y"], fm["subject_ids"], mode="cross_subject", classifier="logreg")
                tres[mk] = _summarize(ev)
                del fm; _free_mem()
            stage1_guarded[task] = tres
            out["stage1_railed_guarded_n40"] = stage1_guarded
            _save(out)

    # 3. EEGBCI 21-ch Raw & CSD: LaBraM 60Hz notch + X_mean vs X_struct for ALL 5 FMs (N=20 unseen holdout)
    print("\n[3/4] EEGBCI 21-ch Raw & CSD: X_mean vs X_struct (all 5 FMs, incl. LaBraM 60Hz notch)...", flush=True)
    holdout_nums = get_eegbci_ub_holdout_subjects()
    motor21_chs = ["FC5", "FC3", "FC1", "FCz", "FC2", "FC4", "FC6", "C5", "C3", "C1", "Cz", "C2", "C4", "C6", "CP5", "CP3", "CP1", "CPz", "CP2", "CP4", "CP6"]
    mi_res: dict[str, Any] = {"n_holdout_target": len(holdout_nums)}
    recs_mi_all = [r for r in load_eegbci_motor_imagery(max_subjects=None) if r.subject_num in holdout_nums]
    print(f"  Loaded {len(recs_mi_all)} unseen EEGBCI holdout subjects.", flush=True)
    for mode_label, use_csd in (("21ch_raw", False), ("21ch_csd", True)):
        recs_mi = recs_mi_all
        # Crop to 21 central sensorimotor channels after optional full-cap spherical-spline CSD
        proc_mi = []
        for r in recs_mi:
            rw = r.raw_eeg.copy()
            if use_csd:
                rw = mne.preprocessing.compute_current_source_density(rw, stiffness=4, lambda2=1e-5, verbose=False)
            keep = [c for c in motor21_chs if c in rw.ch_names]
            rw.pick(keep)
            pos_map = {c: r.mni_pos[i] for i, c in enumerate(r.ch_names)}
            new_pos = np.stack([pos_map[c] for c in rw.ch_names], axis=0).astype(np.float32)
            import dataclasses
            proc_mi.append(dataclasses.replace(r, raw_eeg=rw, ch_names=list(rw.ch_names), mni_pos=new_pos))

        m_out: dict[str, Any] = {"n_subjects": len(proc_mi)}
        for mk in fms:
            fm = extract_fm_features(proc_mi, mk, tmin=0.0, duration=4.0, batch_size=16)
            ev_mean = evaluate_feature_matrix(fm["X_mean"], fm["y"], fm["subject_ids"], mode="cross_subject", classifier="logreg")
            ev_str = evaluate_feature_matrix(fm["X_struct"], fm["y"], fm["subject_ids"], mode="cross_subject", classifier="logreg")
            m_out[mk] = {
                "X_mean_dim": int(fm["X_mean"].shape[1]),
                "X_mean": _summarize(ev_mean),
                "X_struct_dim": int(fm["X_struct"].shape[1]),
                "X_struct": _summarize(ev_str),
            }
            print(f"  [EEGBCI {mode_label:8s} {mk:10s}] X_mean={m_out[mk]['X_mean']['mean']:.4f} | X_struct={m_out[mk]['X_struct']['mean']:.4f}", flush=True)
            del fm; _free_mem()
        mi_res[mode_label] = m_out
        del proc_mi; _free_mem()
        out["eegbci_21ch_xmean_vs_xstruct_and_labram_notch"] = mi_res
        _save(out)

    del recs_mi_all; _free_mem()

    # 4. Uniform 8.0 s context slicing (central 1.0 s patch) across ALL 5 FMs on P3 (N=40)
    print("\n[4/4] Uniform 8.0 s context slicing across all 5 FMs on P3 (N=40)...", flush=True)
    if p3_recs is None:
        p3_recs = load_erpcore_task("P3", subjects=list(range(1, 41)), guard_railed_channels=True)
    ctx_res: dict[str, Any] = {}
    if p3_recs is not None:
        cfg = ERP_CORE_CANONICAL["P3"]
        for mk in fms:
            fm_1s = stage1_guarded["P3"][mk]
            fm_8 = extract_fm_features(p3_recs, mk, tmin=cfg["fm_tmin"], duration=cfg["fm_duration"], context_sec=8.0, batch_size=16)
            ev_8 = evaluate_feature_matrix(fm_8["X_struct"], fm_8["y"], fm_8["subject_ids"], mode="cross_subject", classifier="logreg")
            s8 = _summarize(ev_8)
            ctx_res[mk] = {
                "native_1s": fm_1s,
                "context_8s_sliced_1s": s8,
                "delta": float(s8["mean"] - fm_1s["mean"]),
            }
            print(f"  [Ctx8s P3 {mk:10s}] 1s={fm_1s['mean']:.4f} -> 8s_slice={s8['mean']:.4f} (d={s8['mean']-fm_1s['mean']:+.4f})", flush=True)
            del fm_8; _free_mem()
            out["uniform_8s_context_p3_n40"] = ctx_res
            _save(out)

    out["total_elapsed_s"] = float(time.perf_counter() - t0)
    _save(out)
    print(f"\nSaved {OUT_JSON} in {out['total_elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
