"""Archive the two inline neurophysiology sensitivity checks (F-M2.4 & F-Q4/Q7) to RFC-8259 JSON.

Recomputes directly from raw ERP CORE P3 BIDS recordings (N = 40, uniform >500 uV railed guard):
  1. Common-baseline and evoked-subtracted (induced) Morlet TFR at Pz (F3B sensitivity check):
     - Condition-specific baseline total ERSP (baseline: [-180, -40] ms)
     - Common-baseline total ERSP
     - Common-baseline evoked-subtracted (induced) ERSP
  2. Individual raw target-minus-standard Pz ERPs (300-600 ms, P9/P10 ref, 0.1-30 Hz, -200..0 ms baseline)
     and single-trial raw Pz AUROC + trial SD for sub-006, sub-009, and sub-040 (plus full N = 40 table).

Writes: funnel_revamp/results/inline_tfr_and_subject_erp_checks_v1.json
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import mne
import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "funnel_revamp"))

from benchmark.eeg_data import load_erpcore_task

mne.set_log_level("ERROR")
OUT_JSON = ROOT / "funnel_revamp" / "results" / "inline_tfr_and_subject_erp_checks_v1.json"


def _extract_epochs(raw: mne.io.BaseRaw, event_times_s: np.ndarray, tmin: float, tmax: float, sfreq: float) -> tuple[np.ndarray, np.ndarray]:
    data = raw.get_data()
    n_tot = data.shape[1]
    n_pre = int(round(-tmin * sfreq))
    n_post = int(round(tmax * sfreq))
    eps, v_idx = [], []
    for i, t_ev in enumerate(event_times_s):
        ic = int(round(float(t_ev) * sfreq))
        if ic - n_pre >= 0 and ic + n_post <= n_tot:
            eps.append(data[:, ic - n_pre : ic + n_post])
            v_idx.append(i)
    return np.stack(eps, axis=0), np.asarray(v_idx, dtype=np.int64)


def main() -> None:
    t0 = time.perf_counter()
    recs = load_erpcore_task("P3", subjects=list(range(1, 41)), guard_railed_channels=True)
    sfreq = 200.0
    tmin_erp, tmax_erp = -0.2, 1.0
    tmin_pad, tmax_pad = -0.6, 1.4
    times_ms = np.arange(int(round((tmax_erp - tmin_erp) * sfreq))) * (1000.0 / sfreq) + tmin_erp * 1000.0
    pad_crop_start = int(round((tmin_erp - tmin_pad) * sfreq))
    pad_crop_end = pad_crop_start + len(times_ms)
    freqs = np.linspace(2.0, 56.0, 28)
    n_cycles = np.clip(0.35 * freqs, 2.0, 8.0)

    bl_erp = (times_ms >= -200.0) & (times_ms <= 0.0)
    win_p3 = (times_ms >= 300.0) & (times_ms <= 600.0)
    bl_tf = (times_ms >= -180.0) & (times_ms <= -40.0)
    f_low = (freqs >= 2.0) & (freqs <= 7.0)
    t_low = (times_ms >= 250.0) & (times_ms <= 650.0)
    f_ab = (freqs >= 8.0) & (freqs <= 25.0)
    t_ab = (times_ms >= 350.0) & (times_ms <= 750.0)

    cond_low, cond_ab = [], []
    comm_low, comm_ab = [], []
    ind_low, ind_ab = [], []
    per_sub_erp: dict[str, dict[str, float]] = {}

    for r in recs:
        raw_erp = r.raw_eeg.copy().resample(sfreq, verbose=False)
        raw_erp.set_eeg_reference(["P9", "P10"], projection=False, verbose=False)
        pz_idx = raw_erp.ch_names.index("Pz")

        # 1. Raw Pz ERP (0.1-30 Hz, -200..0 ms baseline)
        raw_30 = raw_erp.copy().filter(0.1, 30.0, verbose=False)
        ep30, v30 = _extract_epochs(raw_30, r.event_times_s, tmin_erp, tmax_erp, sfreq)
        y30 = r.labels[v30]
        pz_uv = ep30[:, pz_idx, :] * 1e6
        pz_uv = pz_uv - pz_uv[:, bl_erp].mean(axis=1, keepdims=True)
        trial_p3 = pz_uv[:, win_p3].mean(axis=1)
        diff_uv = float(trial_p3[y30 == 1].mean() - trial_p3[y30 == 0].mean())
        auc_pz = float(roc_auc_score(y30, trial_p3))
        sd_pz = float(trial_p3.std(ddof=1))
        per_sub_erp[r.subject_id] = {
            "pz_300_600_diff_uv": diff_uv,
            "pz_raw_auroc": auc_pz,
            "pz_trial_sd_uv": sd_pz,
        }

        # 2. Morlet TFR sensitivity check (0.1-75 Hz broadband)
        raw_bb = raw_erp.copy().filter(0.1, 75.0, verbose=False)
        ep_pad, v_pad = _extract_epochs(raw_bb, r.event_times_s, tmin_pad, tmax_pad, sfreq)
        y_pad = r.labels[v_pad]
        pz_pad = ep_pad[:, [pz_idx], :]

        # Total power (evoked ERP retained)
        tfr_tot = mne.time_frequency.tfr_array_morlet(
            pz_pad, sfreq=sfreq, freqs=freqs, n_cycles=n_cycles, output="complex", verbose=False
        )[:, 0, :, pad_crop_start:pad_crop_end]
        p_tot = np.abs(tfr_tot) ** 2

        # Condition-specific baseline
        bt = p_tot[y_pad == 1][:, :, bl_tf].mean(axis=(0, 2), keepdims=True)[0]
        bs = p_tot[y_pad == 0][:, :, bl_tf].mean(axis=(0, 2), keepdims=True)[0]
        d_cond = 10.0 * np.log10(np.maximum(p_tot[y_pad == 1].mean(0), 1e-24) / np.maximum(bt, 1e-24)) - 10.0 * np.log10(
            np.maximum(p_tot[y_pad == 0].mean(0), 1e-24) / np.maximum(bs, 1e-24)
        )
        cond_low.append(float(d_cond[f_low][:, t_low].mean()))
        cond_ab.append(float(d_cond[f_ab][:, t_ab].mean()))

        # Common baseline (all trials)
        bc = p_tot[:, :, bl_tf].mean(axis=(0, 2), keepdims=True)[0]
        d_comm = 10.0 * np.log10(np.maximum(p_tot[y_pad == 1].mean(0), 1e-24) / np.maximum(bc, 1e-24)) - 10.0 * np.log10(
            np.maximum(p_tot[y_pad == 0].mean(0), 1e-24) / np.maximum(bc, 1e-24)
        )
        comm_low.append(float(d_comm[f_low][:, t_low].mean()))
        comm_ab.append(float(d_comm[f_ab][:, t_ab].mean()))

        # Evoked-subtracted (induced) power with common baseline
        pz_ind = pz_pad.copy()
        pz_ind[y_pad == 1] -= pz_pad[y_pad == 1].mean(axis=0, keepdims=True)
        pz_ind[y_pad == 0] -= pz_pad[y_pad == 0].mean(axis=0, keepdims=True)
        tfr_ind = mne.time_frequency.tfr_array_morlet(
            pz_ind, sfreq=sfreq, freqs=freqs, n_cycles=n_cycles, output="complex", verbose=False
        )[:, 0, :, pad_crop_start:pad_crop_end]
        p_ind = np.abs(tfr_ind) ** 2
        bc_i = p_ind[:, :, bl_tf].mean(axis=(0, 2), keepdims=True)[0]
        d_ind = 10.0 * np.log10(np.maximum(p_ind[y_pad == 1].mean(0), 1e-24) / np.maximum(bc_i, 1e-24)) - 10.0 * np.log10(
            np.maximum(p_ind[y_pad == 0].mean(0), 1e-24) / np.maximum(bc_i, 1e-24)
        )
        ind_low.append(float(d_ind[f_low][:, t_low].mean()))
        ind_ab.append(float(d_ind[f_ab][:, t_ab].mean()))

    def _stat(vals: list[float]) -> dict[str, float]:
        arr = np.asarray(vals, dtype=np.float64)
        t, p = stats.ttest_1samp(arr, 0.0)
        return {"mean_db": float(arr.mean()), "sem_db": float(arr.std(ddof=1) / np.sqrt(len(arr))), "t": float(t), "p": float(p)}

    out = {
        "n_subjects": len(recs),
        "tfr_pz_sensitivity_check": {
            "total_condition_specific_baseline": {"delta_theta_2_7hz": _stat(cond_low), "alpha_beta_8_25hz": _stat(cond_ab)},
            "total_common_baseline": {"delta_theta_2_7hz": _stat(comm_low), "alpha_beta_8_25hz": _stat(comm_ab)},
            "induced_evoked_subtracted_common_baseline": {"delta_theta_2_7hz": _stat(ind_low), "alpha_beta_8_25hz": _stat(ind_ab)},
            "evoked_fraction_of_2_7hz_pct": float(100.0 * (1.0 - np.mean(ind_low) / (np.mean(comm_low) + 1e-12))),
        },
        "focal_subjects_raw_pz_erp": {k: per_sub_erp[k] for k in ("sub-006", "sub-009", "sub-040")},
        "all_40_subjects_raw_pz_erp": per_sub_erp,
        "elapsed_s": float(time.perf_counter() - t0),
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, allow_nan=False))
    print("Saved", OUT_JSON)
    print("TFR check:", json.dumps(out["tfr_pz_sensitivity_check"], indent=2))
    print("Focal ERPs:", json.dumps(out["focal_subjects_raw_pz_erp"], indent=2))


if __name__ == "__main__":
    main()
