"""Breadth benchmark on 4 non-ERP EEG paradigms: EEGBCI MI, EEGBCI EO/EC, MNE Sample, SSVEP."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy.signal import welch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from benchmark.baselines import (
    evaluate_cov_riemannian,
    evaluate_csp_lda,
    evaluate_eegnet,
    evaluate_feature_matrix,
    evaluate_xdawn_riemannian,
    extract_bandpower_features,
)
from benchmark.eeg_data import (
    SubjectRecording,
    load_eegbci_eyes_open_closed,
    load_eegbci_motor_imagery,
    load_mne_sample_audvis,
    load_ssvep_dataset,
)
from benchmark.foundation_models import extract_fm_features

RESULTS_DIR = Path("/Users/fulkanjou/EEGFound/results")


def _strip_large(res: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in res.items() if k != "all_probs"}


def _extract_clean_epochs(
    recordings: list[SubjectRecording],
    l_freq: float,
    h_freq: float,
    sfreq: float,
    tmin: float,
    duration: float,
    baseline: tuple[float, float] | None = None,
    avg_ref: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    all_ep, all_y, all_s = [], [], []
    n_win = int(round(duration * sfreq))
    for rec in recordings:
        raw = rec.raw_eeg.copy()
        if avg_ref:
            raw.set_eeg_reference("average", projection=False, verbose=False)
        raw.filter(l_freq, min(h_freq, raw.info["sfreq"] / 2.0 - 0.5), fir_design="firwin", verbose=False)
        if abs(raw.info["sfreq"] - sfreq) > 1e-3:
            raw.resample(sfreq, verbose=False)
        data = raw.get_data() * 1e6
        n_samp = data.shape[1]
        eps, ys = [], []
        for t_ev, lbl in zip(rec.event_times_s, rec.labels):
            s0 = int(round((t_ev + tmin) * sfreq))
            s1 = s0 + n_win
            if s0 >= 0 and s1 <= n_samp:
                seg = data[:, s0:s1].copy()
                if baseline is not None:
                    b0 = max(0, int(round((baseline[0] - tmin) * sfreq)))
                    b1 = min(n_win, int(round((baseline[1] - tmin) * sfreq)))
                    if b1 > b0:
                        seg -= seg[:, b0:b1].mean(axis=1, keepdims=True)
                eps.append(seg)
                ys.append(lbl)
        all_ep.append(np.stack(eps, axis=0).astype(np.float32))
        all_y.append(np.asarray(ys, dtype=np.int64))
        all_s.append(np.full(len(ys), rec.subject_id, dtype=object))
    return (
        np.concatenate(all_ep, axis=0),
        np.concatenate(all_y, axis=0),
        np.concatenate(all_s, axis=0),
        recordings[0].ch_names,
    )


def run_all_non_erp() -> dict[str, Any]:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {}
    fm_keys = ["ub_base", "reve_large", "luna_huge", "cbramod", "labram"]

    # 1. EEGBCI Motor Imagery (20 subjects, 64 ch, 4s, Left vs Right imagined fist)
    print("\n" + "=" * 72 + "\nNON-ERP 1: EEGBCI Motor Imagery (20 subjects, 64-ch, 4s)\n" + "=" * 72)
    recs_mi = load_eegbci_motor_imagery(max_subjects=20)
    ep_mi, y_mi, s_mi, ch_mi = _extract_clean_epochs(recs_mi, 8.0, 30.0, 160.0, tmin=0.0, duration=4.0)
    bp_mi = extract_bandpower_features(ep_mi, sfreq=160.0, bands=((8, 12), (12, 16), (16, 22), (22, 30)))
    # Human 1-feature C3 - C4 mu/beta power lateralization
    i_c3, i_c4 = ch_mi.index("C3"), ch_mi.index("C4")
    _, psd_mi = welch(ep_mi[:, [i_c3, i_c4], :], fs=160.0, nperseg=256, axis=-1)
    h1_mi = (np.log10(psd_mi[:, 0].mean(-1) + 1e-12) - np.log10(psd_mi[:, 1].mean(-1) + 1e-12))[:, None]

    mi_res: dict[str, Any] = {"n_subjects": len(recs_mi), "n_trials": int(len(y_mi)), "models": {}}
    for name, fn in [
        ("Human_1Feat_C3C4_MuBeta", lambda m: evaluate_feature_matrix(h1_mi, y_mi, s_mi, mode=m)),
        ("BandPower_PSD_LR", lambda m: evaluate_feature_matrix(bp_mi, y_mi, s_mi, mode=m)),
        ("CSP_LDA", lambda m: evaluate_csp_lda(ep_mi, y_mi, s_mi, mode=m, n_components=6)),
        ("Cov_Riemann_LR", lambda m: evaluate_cov_riemannian(ep_mi, y_mi, s_mi, mode=m)),
        ("EEGNet_Scratch", lambda m: evaluate_eegnet(ep_mi[:, :, ::2], y_mi, s_mi, mode=m, max_epochs=35)),
    ]:
        entry = {"category": "human_classical"}
        for mode in ("cross_subject", "within_subject"):
            entry[mode] = _strip_large(fn(mode))
        mi_res["models"][name] = entry
        print(f"  [BASE] {name:24s} | Cross={entry['cross_subject']['auroc_mean']:.4f} | Within={entry['within_subject']['auroc_mean']:.4f}")

    for mkey in fm_keys:
        fres = extract_fm_features(recs_mi, model_key=mkey, tmin=0.0, duration=4.0, batch_size=16)
        for tag, Xemb in [("mean", fres["X_mean"]), ("struct", fres["X_struct"])]:
            nm = f"FM_{mkey}_{tag}"
            entry = {"category": "foundation_model", "n_params": fres["n_params"], "ms_per_trial": fres["ms_per_trial"]}
            for mode in ("cross_subject", "within_subject"):
                entry[mode] = _strip_large(evaluate_feature_matrix(Xemb, fres["y"], fres["subject_ids"], mode=mode))
            mi_res["models"][nm] = entry
            print(f"  [FM]   {nm:24s} ({fres['n_params']/1e6:5.1f}M) | Cross={entry['cross_subject']['auroc_mean']:.4f} | Within={entry['within_subject']['auroc_mean']:.4f}")
    summary["EEGBCI_MI"] = mi_res

    # 2. EEGBCI Eyes Open vs Closed (20 subjects, 64 ch, 2s — classic Berger alpha effect!)
    print("\n" + "=" * 72 + "\nNON-ERP 2: EEGBCI Eyes Open vs Closed (20 subjects, 64-ch, 2s)\n" + "=" * 72)
    recs_eo = load_eegbci_eyes_open_closed(max_subjects=20)
    ep_eo, y_eo, s_eo, ch_eo = _extract_clean_epochs(recs_eo, 1.0, 45.0, 160.0, tmin=0.0, duration=2.0)
    bp_eo = extract_bandpower_features(ep_eo, sfreq=160.0)
    i_oz = ch_eo.index("Oz")
    freqs_eo, psd_oz = welch(ep_eo[:, i_oz, :], fs=160.0, nperseg=256, axis=-1)
    alpha_mask = (freqs_eo >= 8.0) & (freqs_eo <= 13.0)
    h1_eo = np.log10(psd_oz[:, alpha_mask].mean(axis=-1, keepdims=True) + 1e-12)

    eo_res: dict[str, Any] = {"n_subjects": len(recs_eo), "n_trials": int(len(y_eo)), "models": {}}
    for name, fn in [
        ("Human_1Feat_Oz_Alpha", lambda m: evaluate_feature_matrix(h1_eo, y_eo, s_eo, mode=m)),
        ("BandPower_PSD_LR", lambda m: evaluate_feature_matrix(bp_eo, y_eo, s_eo, mode=m)),
        ("Cov_Riemann_LR", lambda m: evaluate_cov_riemannian(ep_eo, y_eo, s_eo, mode=m)),
    ]:
        entry = {"category": "human_classical"}
        for mode in ("cross_subject", "within_subject"):
            entry[mode] = _strip_large(fn(mode))
        eo_res["models"][name] = entry
        print(f"  [BASE] {name:24s} | Cross={entry['cross_subject']['auroc_mean']:.4f} | Within={entry['within_subject']['auroc_mean']:.4f}")

    for mkey in fm_keys:
        fres = extract_fm_features(recs_eo, model_key=mkey, tmin=0.0, duration=2.0, batch_size=24)
        for tag, Xemb in [("mean", fres["X_mean"]), ("struct", fres["X_struct"])]:
            nm = f"FM_{mkey}_{tag}"
            entry = {"category": "foundation_model", "n_params": fres["n_params"], "ms_per_trial": fres["ms_per_trial"]}
            for mode in ("cross_subject", "within_subject"):
                entry[mode] = _strip_large(evaluate_feature_matrix(Xemb, fres["y"], fres["subject_ids"], mode=mode))
            eo_res["models"][nm] = entry
            print(f"  [FM]   {nm:24s} ({fres['n_params']/1e6:5.1f}M) | Cross={entry['cross_subject']['auroc_mean']:.4f} | Within={entry['within_subject']['auroc_mean']:.4f}")
    summary["EEGBCI_EO_EC"] = eo_res

    # 3. MNE Sample Auditory vs Visual (within-subject 59-ch EEG, Meta's own demo dataset!)
    print("\n" + "=" * 72 + "\nNON-ERP 3: MNE Sample Auditory vs Visual (59-ch EEG, 289 trials)\n" + "=" * 72)
    recs_mne = load_mne_sample_audvis()
    ep_mne, y_mne, s_mne, _ = _extract_clean_epochs(
        recs_mne, 0.1, 30.0, 200.0, tmin=-0.2, duration=1.0, baseline=(-0.2, 0.0), avg_ref=True
    )
    ep_mne_post = ep_mne[:, :, 40:]  # [0.0, 0.8s]
    ep_mne_50 = ep_mne_post.reshape(len(y_mne), ep_mne_post.shape[1], 40, 4).mean(-1).reshape(len(y_mne), -1)

    mne_res: dict[str, Any] = {"n_subjects": 1, "n_trials": int(len(y_mne)), "models": {}}
    for name, fn in [
        ("Human_MVPA_LDA", lambda: evaluate_feature_matrix(ep_mne_50, y_mne, s_mne, mode="within_subject", classifier="lda")),
        ("Human_MVPA_LR", lambda: evaluate_feature_matrix(ep_mne_50, y_mne, s_mne, mode="within_subject", classifier="logreg")),
        ("xDAWN_Riemann_LR", lambda: evaluate_xdawn_riemannian(ep_mne_post, y_mne, s_mne, mode="within_subject", nfilter=4)),
        ("EEGNet_Scratch", lambda: evaluate_eegnet(ep_mne_post, y_mne, s_mne, mode="within_subject", max_epochs=35)),
    ]:
        r = _strip_large(fn())
        mne_res["models"][name] = {"category": "human_classical", "within_subject": r}
        print(f"  [BASE] {name:24s} | Within AUROC={r['auroc_mean']:.4f} BAcc={r['bacc_mean']:.4f}")

    # Note: MNE sample has custom EEG 001..060 channel names -> LaBraM cannot run on it!
    for mkey in ["ub_base", "reve_large", "luna_huge", "cbramod"]:
        fres = extract_fm_features(recs_mne, model_key=mkey, tmin=0.0, duration=1.0, batch_size=24)
        for tag, Xemb in [("mean", fres["X_mean"]), ("struct", fres["X_struct"])]:
            nm = f"FM_{mkey}_{tag}"
            r = _strip_large(evaluate_feature_matrix(Xemb, fres["y"], fres["subject_ids"], mode="within_subject"))
            mne_res["models"][nm] = {
                "category": "foundation_model",
                "n_params": fres["n_params"],
                "ms_per_trial": fres["ms_per_trial"],
                "within_subject": r,
            }
            print(f"  [FM]   {nm:24s} ({fres['n_params']/1e6:5.1f}M) | Within AUROC={r['auroc_mean']:.4f} BAcc={r['bacc_mean']:.4f}")
    summary["MNE_Sample_AudVis"] = mne_res

    # 4. SSVEP 12 Hz vs 15 Hz (2 subjects, 32 ch, 4s)
    print("\n" + "=" * 72 + "\nNON-ERP 4: SSVEP 12 Hz vs 15 Hz (2 subjects, 32-ch, 4s)\n" + "=" * 72)
    recs_ss = load_ssvep_dataset()
    ep_ss, y_ss, s_ss, ch_ss = _extract_clean_epochs(recs_ss, 1.0, 45.0, 200.0, tmin=0.0, duration=4.0)
    freqs_ss, psd_ss = welch(ep_ss, fs=200.0, nperseg=800, axis=-1)
    # 1-feature human FFT ratio at Oz: log(P_15Hz + P_30Hz) - log(P_12Hz + P_24Hz)
    i_oz_ss = ch_ss.index("Oz") if "Oz" in ch_ss else 0
    f12 = (freqs_ss >= 11.5) & (freqs_ss <= 12.5)
    f15 = (freqs_ss >= 14.5) & (freqs_ss <= 15.5)
    f24 = (freqs_ss >= 23.5) & (freqs_ss <= 24.5)
    f30 = (freqs_ss >= 29.5) & (freqs_ss <= 30.5)
    p12 = psd_ss[:, :, f12].mean(-1) + psd_ss[:, :, f24].mean(-1)
    p15 = psd_ss[:, :, f15].mean(-1) + psd_ss[:, :, f30].mean(-1)
    h1_ss = (np.log10(p15[:, i_oz_ss] + 1e-12) - np.log10(p12[:, i_oz_ss] + 1e-12))[:, None]
    nb_ss = np.concatenate([np.log10(p12 + 1e-12), np.log10(p15 + 1e-12)], axis=1)

    ss_res: dict[str, Any] = {"n_subjects": len(recs_ss), "n_trials": int(len(y_ss)), "models": {}}
    for name, fn in [
        ("Human_1Feat_Oz_12v15Hz", lambda: evaluate_feature_matrix(h1_ss, y_ss, s_ss, mode="within_subject")),
        ("Human_Harmonic_PSD_LR", lambda: evaluate_feature_matrix(nb_ss, y_ss, s_ss, mode="within_subject")),
        ("Cov_Riemann_LR", lambda: evaluate_cov_riemannian(ep_ss, y_ss, s_ss, mode="within_subject")),
    ]:
        r = _strip_large(fn())
        ss_res["models"][name] = {"category": "human_classical", "within_subject": r}
        print(f"  [BASE] {name:24s} | Within AUROC={r['auroc_mean']:.4f} BAcc={r['bacc_mean']:.4f}")

    for mkey in fm_keys:
        fres = extract_fm_features(recs_ss, model_key=mkey, tmin=0.0, duration=4.0, batch_size=16)
        for tag, Xemb in [("mean", fres["X_mean"]), ("struct", fres["X_struct"])]:
            nm = f"FM_{mkey}_{tag}"
            r = _strip_large(evaluate_feature_matrix(Xemb, fres["y"], fres["subject_ids"], mode="within_subject"))
            ss_res["models"][nm] = {
                "category": "foundation_model",
                "n_params": fres["n_params"],
                "ms_per_trial": fres["ms_per_trial"],
                "within_subject": r,
            }
            print(f"  [FM]   {nm:24s} ({fres['n_params']/1e6:5.1f}M) | Within AUROC={r['auroc_mean']:.4f} BAcc={r['bacc_mean']:.4f}")
    summary["SSVEP_12_15Hz"] = ss_res

    out_path = RESULTS_DIR / "non_erp_results.json"
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"\nSaved non-ERP results -> {out_path}")
    return summary


if __name__ == "__main__":
    run_all_non_erp()
