"""Audit the PhysioNet EEGBCI Motor Imagery HEOG saccade shortcut vs clean 8-30 Hz motor rhythms."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from benchmark.baselines import evaluate_cov_riemannian, evaluate_csp_lda, evaluate_feature_matrix
from benchmark.eeg_data import load_eegbci_motor_imagery
from benchmark.foundation_models import FM_SPECS, extract_fm_features
from benchmark.run_non_erp import _extract_clean_epochs

RESULTS_DIR = Path("/Users/fulkanjou/EEGFound/results")


def main() -> None:
    print("=" * 72 + "\nEEGBCI MOTOR IMAGERY: HEOG SHORTCUT vs CLEAN 8-30 Hz AUDIT\n" + "=" * 72)
    recs = load_eegbci_motor_imagery(max_subjects=30)
    out: dict[str, Any] = {"n_subjects": len(recs), "broadband_vs_clean_8_30Hz": {}}

    # 1. Pure HEOG / slow potential baselines (0.3-4 Hz)
    ep_low, y, s, chs = _extract_clean_epochs(recs, 0.3, 4.0, 160.0, tmin=0.0, duration=4.0, avg_ref=True)
    i_f7, i_f8 = chs.index("F7"), chs.index("F8")
    i_af7, i_af8 = chs.index("AF7"), chs.index("AF8")
    heog_1feat = ((ep_low[:, i_f7, :] - ep_low[:, i_f8, :]) + (ep_low[:, i_af7, :] - ep_low[:, i_af8, :])).mean(-1, keepdims=True)
    ep_low10 = ep_low.reshape(len(y), len(chs), 40, 16).mean(-1)
    frontal_idx = [chs.index(c) for c in ["Fp1", "Fp2", "AF7", "AF8", "F7", "F8", "Fpz", "AF3", "AF4"] if c in chs]

    for nm, X in [
        ("HEOG_1Feat_0.3_4Hz", heog_1feat),
        ("Frontal_9ch_0.3_4Hz", ep_low10[:, frontal_idx, :].reshape(len(y), -1)),
        ("All_64ch_0.3_4Hz", ep_low10.reshape(len(y), -1)),
    ]:
        rc = evaluate_feature_matrix(X, y, s, mode="cross_subject")
        rw = evaluate_feature_matrix(X, y, s, mode="within_subject")
        out["broadband_vs_clean_8_30Hz"][nm] = {
            "cross": rc["auroc_mean"],
            "cross_std": rc["auroc_std"],
            "within": rw["auroc_mean"],
        }
        print(f"  [HEOG] {nm:24s} | Cross={rc['auroc_mean']:.4f} | Within={rw['auroc_mean']:.4f}")

    # 2. Load broadband FM scores from non_erp_results.json
    ne = json.loads((RESULTS_DIR / "non_erp_results.json").read_text())["EEGBCI_MI"]["models"]

    # 3. Clean 8-30 Hz bandpassed recordings (removes horizontal saccade HEOG!)
    recs_clean = []
    for rec in recs:
        r_copy = rec.raw_eeg.copy()
        r_copy.filter(8.0, 30.0, fir_design="firwin", verbose=False)
        from dataclasses import replace

        recs_clean.append(replace(rec, raw_eeg=r_copy))

    # Re-evaluate all 5 foundation models on clean 8-30 Hz motor imagery (override spec l_freq/h_freq to 8-30!)
    orig_specs = {}
    for mkey in ["ub_base", "reve_large", "luna_huge", "cbramod", "labram"]:
        orig_specs[mkey] = (FM_SPECS[mkey]["l_freq"], FM_SPECS[mkey]["h_freq"])
        FM_SPECS[mkey]["l_freq"] = 8.0
        FM_SPECS[mkey]["h_freq"] = 30.0
        fres = extract_fm_features(recs_clean, model_key=mkey, tmin=0.0, duration=4.0, batch_size=16)
        FM_SPECS[mkey]["l_freq"], FM_SPECS[mkey]["h_freq"] = orig_specs[mkey]

        rc_s = evaluate_feature_matrix(fres["X_struct"], fres["y"], fres["subject_ids"], mode="cross_subject")
        rw_s = evaluate_feature_matrix(fres["X_struct"], fres["y"], fres["subject_ids"], mode="within_subject")
        rc_m = evaluate_feature_matrix(fres["X_mean"], fres["y"], fres["subject_ids"], mode="cross_subject")
        bb_cross = ne[f"FM_{mkey}_struct"]["cross_subject"]["auroc_mean"]
        bb_within = ne[f"FM_{mkey}_struct"]["within_subject"]["auroc_mean"]

        out["broadband_vs_clean_8_30Hz"][f"FM_{mkey}_struct"] = {
            "broadband_cross": bb_cross,
            "clean_8_30Hz_cross": rc_s["auroc_mean"],
            "drop_cross": rc_s["auroc_mean"] - bb_cross,
            "broadband_within": bb_within,
            "clean_8_30Hz_within": rw_s["auroc_mean"],
            "clean_8_30Hz_mean_cross": rc_m["auroc_mean"],
        }
        print(
            f"  [FM 8-30Hz] {mkey:12s} | Broadband Cross={bb_cross:.4f} -> Clean 8-30Hz Cross={rc_s['auroc_mean']:.4f} "
            f"(Δ={rc_s['auroc_mean']-bb_cross:+.4f}) | Clean Within={rw_s['auroc_mean']:.4f}"
        )

    out["csp_lda_8_30Hz_cross"] = ne["CSP_LDA"]["cross_subject"]["auroc_mean"]
    out["csp_lda_8_30Hz_within"] = ne["CSP_LDA"]["within_subject"]["auroc_mean"]
    out["bandpower_8_30Hz_within"] = ne["BandPower_PSD_LR"]["within_subject"]["auroc_mean"]
    print(
        f"  [REF 8-30Hz] CSP_LDA Cross={out['csp_lda_8_30Hz_cross']:.4f} | "
        f"BandPower Within={out['bandpower_8_30Hz_within']:.4f}"
    )

    out_path = RESULTS_DIR / "eegbci_heog_audit.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
