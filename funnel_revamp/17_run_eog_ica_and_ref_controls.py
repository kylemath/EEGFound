"""Passband-Matched EOG Regression, Blink-Window OLS, ICA Comparator, Saccade-Rejected N2pc,
and Reference-Scheme Comparison Table (P9/P10 vs. CAR vs. CMS/DRL) on ERP CORE P3 & N2pc (N = 40).

Resolves reviewer critiques K-M3, K-M5.3, and B-M6 cleanly into a standalone JSON:
  funnel_revamp/results/eog_ica_saccade_ref_v1.json
"""

from __future__ import annotations

import dataclasses
import gc
import importlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import mne
import numpy as np
import torch
from scipy import stats
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "funnel_revamp"))

from benchmark.baselines import evaluate_feature_matrix, extract_erpcore_human_epochs
from benchmark.eeg_data import ERP_CORE_CANONICAL, ERP_CORE_ROOT, SubjectRecording, load_erpcore_task
from benchmark.foundation_models import extract_fm_features, get_device

wb07 = importlib.import_module("07_run_n40_5fold_whitebox_and_zero_overlap")
mne.set_log_level("ERROR")

OUT_JSON = ROOT / "funnel_revamp" / "results" / "eog_ica_saccade_ref_v1.json"


def _free_mem() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        torch.mps.empty_cache()


def _clone_rec(r: SubjectRecording, raw_new: mne.io.BaseRaw) -> SubjectRecording:
    return dataclasses.replace(r, raw_eeg=raw_new, ch_names=list(raw_new.ch_names))


def _load_bipolar_eog(task: str, r: SubjectRecording, l_freq: float, h_freq: float | None) -> tuple[np.ndarray | None, np.ndarray | None]:
    folder_task = "ERN" if task == "LRP" else task
    set_fp = ERP_CORE_ROOT / folder_task / r.subject_id / "eeg" / f"{r.subject_id}_task-{folder_task}_eeg.set"
    raw_full = mne.io.read_raw_eeglab(str(set_fp), preload=True, verbose=False)
    raw_f = raw_full.copy().filter(l_freq, h_freq, fir_design="firwin", verbose=False)
    ch_up = {c.upper(): c for c in raw_f.ch_names}
    heog = None
    veog = None
    if "HEOG_LEFT" in ch_up and "HEOG_RIGHT" in ch_up:
        heog = raw_f.get_data(picks=[ch_up["HEOG_LEFT"]])[0] - raw_f.get_data(picks=[ch_up["HEOG_RIGHT"]])[0]
    if "VEOG_LOWER" in ch_up and "FP2" in ch_up:
        veog = raw_f.get_data(picks=[ch_up["FP2"]])[0] - raw_f.get_data(picks=[ch_up["VEOG_LOWER"]])[0]
    return heog, veog


def _regress_eog_mode(
    recs: list[SubjectRecording], task: str,
    eeg_l: float, eeg_h: float | None,
    eog_l: float, eog_h: float | None,
    blink_window_only: bool = False,
) -> list[SubjectRecording]:
    out_recs = []
    for r in recs:
        heog, veog = _load_bipolar_eog(task, r, eog_l, eog_h)
        raw_s = r.raw_eeg.copy().filter(eeg_l, eeg_h, fir_design="firwin", verbose=False)
        S = raw_s.get_data()
        eogs = [e for e in (heog, veog) if e is not None]
        if eogs:
            T = min(S.shape[1], min(len(e) for e in eogs))
            S = S[:, :T]
            E = np.vstack([e[:T] for e in eogs])
            Ec = E - E.mean(axis=1, keepdims=True)
            Sc = S - S.mean(axis=1, keepdims=True)
            if blink_window_only:
                z = np.max(np.abs(Ec) / (Ec.std(axis=1, keepdims=True) + 1e-12), axis=0)
                mask = z > 2.5
                if mask.sum() < 500:
                    mask = np.ones(T, dtype=bool)
                Efit = Ec[:, mask]
                Sfit = Sc[:, mask]
            else:
                Efit, Sfit = Ec, Sc
            cov_ee = Efit @ Efit.T + 1e-12 * np.eye(Efit.shape[0])
            beta = (Sfit @ Efit.T) @ np.linalg.inv(cov_ee)
            S_clean = S - beta @ Ec
            info_c = raw_s.info.copy()
            raw_clean = mne.io.RawArray(S_clean, info_c, verbose=False)
            raw_clean.set_montage(r.raw_eeg.get_montage(), verbose=False)
        else:
            raw_clean = raw_s
        out_recs.append(_clone_rec(r, raw_clean))
    return out_recs


def _ica_clean_recs(recs: list[SubjectRecording], task: str) -> tuple[list[SubjectRecording], float]:
    out_recs = []
    n_excl_all = []
    for r in recs:
        heog, veog = _load_bipolar_eog(task, r, 1.0, 40.0)
        raw_fit = r.raw_eeg.copy().filter(1.0, 40.0, fir_design="firwin", verbose=False)
        raw_apply = r.raw_eeg.copy().filter(0.1, 75.0, fir_design="firwin", verbose=False)
        ica = mne.preprocessing.ICA(n_components=15, method="fastica", random_state=42, max_iter=300)
        ica.fit(raw_fit, decim=4, verbose=False)
        srcs = ica.get_sources(raw_fit).get_data()
        excl = []
        for eog in (heog, veog):
            if eog is None:
                continue
            T = min(srcs.shape[1], len(eog))
            e = eog[:T] - eog[:T].mean()
            en = np.linalg.norm(e) + 1e-12
            for ci in range(srcs.shape[0]):
                sc = srcs[ci, :T] - srcs[ci, :T].mean()
                r_val = abs(float(np.dot(sc, e) / (np.linalg.norm(sc) * en + 1e-12)))
                if r_val > 0.35 and ci not in excl:
                    excl.append(ci)
        ica.exclude = excl
        n_excl_all.append(len(excl))
        raw_clean = ica.apply(raw_apply, verbose=False)
        out_recs.append(_clone_rec(r, raw_clean))
    return out_recs, float(np.mean(n_excl_all))


def _fp_blink_and_pz_metrics(recs: list[SubjectRecording], task: str) -> dict[str, float]:
    h = extract_erpcore_human_epochs(recs, task)
    ep = h["epochs_200"]
    y = h["y"]
    subs = h["subject_ids"]
    chs = recs[0].ch_names
    fp_idx = [chs.index(c) for c in ("Fp1", "Fp2") if c in chs]
    fp_rms = float(np.mean(np.sqrt(np.mean(ep[:, fp_idx, :] ** 2, axis=(1, 2)))))
    out = {"fp12_rms_uv": fp_rms}
    if task == "P3" and "Pz" in chs:
        pz = chs.index("Pz")
        w = slice(100, 160)  # 300..600 ms at 200 Hz starting at -0.2 s
        diffs = [float((ep[(subs == sb) & (y == 1)][:, pz, w].mean() - ep[(subs == sb) & (y == 0)][:, pz, w].mean())) for sb in sorted(np.unique(subs))]
        out["pz_300_600_diff_uv_mean"] = float(np.mean(diffs))
        out["pz_300_600_diff_uv_sem"] = float(np.std(diffs, ddof=1) / np.sqrt(len(diffs)))
    return out


def _eval_mvpa_and_ub(recs: list[SubjectRecording], task: str, run_ub: bool = True) -> dict[str, Any]:
    h = extract_erpcore_human_epochs(recs, task)
    mvpa = evaluate_feature_matrix(h["epochs_50"].reshape(len(h["y"]), -1), h["y"], h["subject_ids"], mode="cross_subject", classifier="lda")
    m_vals = list(mvpa["per_subject_auroc"].values())
    res: dict[str, Any] = {
        "canonical_mvpa_cross_mean": float(np.mean(m_vals)),
        "canonical_mvpa_cross_sem": float(np.std(m_vals, ddof=1) / np.sqrt(len(m_vals))),
    }
    if run_ub:
        cfg = ERP_CORE_CANONICAL[task]
        fm = extract_fm_features(recs, "ub_base", tmin=cfg["fm_tmin"], duration=cfg["fm_duration"], batch_size=32)
        ub = evaluate_feature_matrix(fm["X_struct"], fm["y"], fm["subject_ids"], mode="cross_subject", classifier="logreg")
        u_vals = list(ub["per_subject_auroc"].values())
        res["ub_base_cross_mean"] = float(np.mean(u_vals))
        res["ub_base_cross_sem"] = float(np.std(u_vals, ddof=1) / np.sqrt(len(u_vals)))
        _free_mem()
    return res


def _reref_recs(recs: list[SubjectRecording], ref_mode: str) -> list[SubjectRecording]:
    out_recs = []
    for r in recs:
        raw = r.raw_eeg.copy()
        if ref_mode == "cms_drl_native":
            pass
        elif ref_mode == "car":
            raw.set_eeg_reference("average", projection=False, verbose=False)
        elif ref_mode == "p9_p10":
            raw.set_eeg_reference(["P9", "P10"], projection=False, verbose=False)
        else:
            raise ValueError(ref_mode)
        out_recs.append(_clone_rec(r, raw))
    return out_recs


def _saccade_rejected_n2pc(recs_n2pc: list[SubjectRecording]) -> dict[str, Any]:
    """Check |HEOG| < 16 uV and |HEOG| < 32 uV on N2pc [-200, 600] ms (uncleaned EEG)."""
    cfg = ERP_CORE_CANONICAL["N2pc"]
    per_rec_max_heog: list[np.ndarray] = []
    heog_X, heog_y, heog_s = [], [], []
    for r in recs_n2pc:
        heog, _ = _load_bipolar_eog("N2pc", r, 0.1, 30.0)
        sf = r.raw_eeg.info["sfreq"]
        i_pre = int(round(0.2 * sf))
        i_post = int(round(0.6 * sf))
        i_fm = int(round(cfg["fm_duration"] * sf))
        step = max(1, int(round(sf / 50.0)))
        max_abs = []
        valid_idx = []
        for idx_ev, (t_ev, lab) in enumerate(zip(r.event_times_s, r.labels)):
            ic = int(round(t_ev * sf))
            if heog is not None and ic - i_pre >= 0 and ic + i_post <= len(heog):
                seg = heog[ic - i_pre : ic + i_post] * 1e6
                seg = seg - seg[:i_pre].mean()
                max_abs.append(float(np.max(np.abs(seg))))
                if ic + i_fm <= len(heog):
                    heog_X.append(heog[ic : ic + i_fm : step][:50].astype(np.float32))
                    heog_y.append(int(lab))
                    heog_s.append(r.subject_id)
                valid_idx.append(idx_ev)
            else:
                max_abs.append(0.0)
        per_rec_max_heog.append(np.asarray(max_abs, dtype=np.float32))

    all_max = np.concatenate(per_rec_max_heog)
    all_y = np.concatenate([r.labels for r in recs_n2pc])
    all_s = np.concatenate([np.full(len(r.labels), r.subject_id, dtype=object) for r in recs_n2pc])

    # Extract Canonical MVPA and UB features once on full N2pc
    h = extract_erpcore_human_epochs(recs_n2pc, "N2pc")
    X_mvpa = h["epochs_50"].reshape(len(h["y"]), -1)
    fm = extract_fm_features(recs_n2pc, "ub_base", tmin=cfg["fm_tmin"], duration=cfg["fm_duration"], batch_size=32)
    X_ub = fm["X_struct"]
    _free_mem()

    # Align masks by event counts (all_max matches recs_n2pc order; extract_erpcore_human_epochs uses same valid epochs)
    results: dict[str, Any] = {}
    for thresh_label, thresh_uv in [("all_trials", 1e9), ("heog_lt_32uv", 32.0), ("heog_lt_16uv", 16.0)]:
        keep = all_max < thresh_uv
        if len(keep) != len(h["y"]):
            # Fallback if any edge event dropped
            results[thresh_label] = {"error": f"len mismatch {len(keep)} vs {len(h['y'])}"}
            continue
        pct_kept = float(100.0 * keep.mean())
        mvpa_r = evaluate_feature_matrix(X_mvpa[keep], h["y"][keep], h["subject_ids"][keep], mode="cross_subject", classifier="lda")
        ub_r = evaluate_feature_matrix(X_ub[keep], fm["y"][keep], fm["subject_ids"][keep], mode="cross_subject", classifier="logreg")
        # HEOG AUROC on kept trials
        heog_keep_mask = np.ones(len(heog_y), dtype=bool)
        if len(heog_y) == len(keep):
            heog_keep_mask = keep
        heog_auc = np.nan
        if heog_keep_mask.sum() > 200:
            hX = np.asarray(heog_X)[heog_keep_mask]
            hy = np.asarray(heog_y)[heog_keep_mask]
            hs = np.asarray(heog_s)[heog_keep_mask]
            hr = evaluate_feature_matrix(hX, hy, hs, mode="cross_subject", classifier="lda")
            heog_auc = float(hr["auroc_mean"])
        mv_vals = list(mvpa_r["per_subject_auroc"].values())
        uv_vals = list(ub_r["per_subject_auroc"].values())
        results[thresh_label] = {
            "pct_trials_retained": pct_kept,
            "n_trials": int(keep.sum()),
            "n_subjects": int(len(mv_vals)),
            "canonical_mvpa_cross_mean": float(np.mean(mv_vals)),
            "canonical_mvpa_cross_sem": float(np.std(mv_vals, ddof=1) / np.sqrt(len(mv_vals))),
            "ub_base_cross_mean": float(np.mean(uv_vals)),
            "ub_base_cross_sem": float(np.std(uv_vals, ddof=1) / np.sqrt(len(uv_vals))),
            "pure_heog_cross_auroc": heog_auc if np.isfinite(heog_auc) else None,
        }
        print(f"  [N2pc {thresh_label:12s}] kept={pct_kept:5.1f}% ({int(keep.sum()):5d}) | MVPA={np.mean(mv_vals):.4f} | UB={np.mean(uv_vals):.4f} | HEOG={heog_auc:.4f}", flush=True)
    return results


def main() -> None:
    t0 = time.perf_counter()
    print(f"=== Script 17: Passband EOG / ICA / Saccade-Rejected N2pc / Reference Table (device={get_device()}) ===", flush=True)
    out: dict[str, Any] = {"device": str(get_device())}

    for task in ("P3", "N2pc"):
        print(f"\n--- Loading & guarding {task} (N=40) ---", flush=True)
        raw_recs = load_erpcore_task(task, subjects=list(range(1, 41)))
        recs, repaired = wb07.guard_recordings(raw_recs)
        out[f"{task}_railed_repaired"] = repaired

        modes: dict[str, Any] = {}
        # 1. Uncleaned
        print(f"  [{task}] uncleaned...", flush=True)
        modes["uncleaned"] = {**_fp_blink_and_pz_metrics(recs, task), **_eval_mvpa_and_ub(recs, task, run_ub=True)}
        print(f"    -> {modes['uncleaned']}", flush=True)

        # 2. Original 0.3-30 EOG on 0.1+ EEG
        print(f"  [{task}] eog_reg_0p3_30_orig...", flush=True)
        r_orig = _regress_eog_mode(recs, task, 0.1, None, 0.3, 30.0, blink_window_only=False)
        modes["eog_reg_0p3_30_orig"] = {**_fp_blink_and_pz_metrics(r_orig, task), **_eval_mvpa_and_ub(r_orig, task, run_ub=False)}
        print(f"    -> {modes['eog_reg_0p3_30_orig']}", flush=True)
        del r_orig; _free_mem()

        # 3. Passband-matched 0.1-30 Hz continuous
        print(f"  [{task}] eog_reg_0p1_30_matched...", flush=True)
        r_30 = _regress_eog_mode(recs, task, 0.1, 30.0, 0.1, 30.0, blink_window_only=False)
        modes["eog_reg_0p1_30_matched"] = {**_fp_blink_and_pz_metrics(r_30, task), **_eval_mvpa_and_ub(r_30, task, run_ub=False)}
        print(f"    -> {modes['eog_reg_0p1_30_matched']}", flush=True)
        del r_30; _free_mem()

        # 4. Passband-matched 0.1-75 Hz continuous
        print(f"  [{task}] eog_reg_0p1_75_matched_cont...", flush=True)
        r_75 = _regress_eog_mode(recs, task, 0.1, 75.0, 0.1, 75.0, blink_window_only=False)
        modes["eog_reg_0p1_75_matched_cont"] = {**_fp_blink_and_pz_metrics(r_75, task), **_eval_mvpa_and_ub(r_75, task, run_ub=True)}
        print(f"    -> {modes['eog_reg_0p1_75_matched_cont']}", flush=True)
        del r_75; _free_mem()

        # 5. Passband-matched 0.1-75 Hz blink-window-only
        print(f"  [{task}] eog_reg_0p1_75_matched_blinkwin...", flush=True)
        r_bw = _regress_eog_mode(recs, task, 0.1, 75.0, 0.1, 75.0, blink_window_only=True)
        modes["eog_reg_0p1_75_matched_blinkwin"] = {**_fp_blink_and_pz_metrics(r_bw, task), **_eval_mvpa_and_ub(r_bw, task, run_ub=True)}
        print(f"    -> {modes['eog_reg_0p1_75_matched_blinkwin']}", flush=True)
        del r_bw; _free_mem()

        # 6. ICA comparator
        print(f"  [{task}] ica_fastica_eog...", flush=True)
        r_ica, mean_excl = _ica_clean_recs(recs, task)
        modes["ica_fastica_eog"] = {"mean_components_excluded": mean_excl, **_fp_blink_and_pz_metrics(r_ica, task), **_eval_mvpa_and_ub(r_ica, task, run_ub=True)}
        print(f"    -> {modes['ica_fastica_eog']}", flush=True)
        del r_ica; _free_mem()

        out[f"{task}_ocular_cleaning_comparison"] = modes
        OUT_JSON.write_text(json.dumps(out, indent=2, allow_nan=False))

        # Reference scheme table
        print(f"  [{task}] reference scheme comparison (CMS/DRL vs CAR vs P9/P10)...", flush=True)
        ref_res: dict[str, Any] = {}
        for ref_mode in ("cms_drl_native", "car", "p9_p10"):
            r_ref = _reref_recs(recs, ref_mode)
            ref_res[ref_mode] = _eval_mvpa_and_ub(r_ref, task, run_ub=True)
            print(f"    [{task} {ref_mode:14s}] MVPA={ref_res[ref_mode]['canonical_mvpa_cross_mean']:.4f} | UB={ref_res[ref_mode]['ub_base_cross_mean']:.4f}", flush=True)
            del r_ref; _free_mem()
        out[f"{task}_reference_comparison"] = ref_res

        if task == "N2pc":
            print("\n  [N2pc] Saccade-rejected |HEOG| < 32 / 16 uV...", flush=True)
            out["n2pc_saccade_rejected"] = _saccade_rejected_n2pc(recs)

        del raw_recs, recs; _free_mem()

    out["total_elapsed_s"] = float(time.perf_counter() - t0)
    OUT_JSON.write_text(json.dumps(out, indent=2, allow_nan=False))
    print(f"\nSaved {OUT_JSON} in {out['total_elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
