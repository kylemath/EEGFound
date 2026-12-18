"""Run full ERP CORE benchmark (human ERP baselines vs largest EEG foundation models)."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import ttest_rel, wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from benchmark.baselines import (
    compute_time_resolved_erp_mvpa,
    evaluate_eegnet,
    evaluate_feature_matrix,
    evaluate_xdawn_riemannian,
    extract_bandpower_features,
    extract_erpcore_human_epochs,
)
from benchmark.eeg_data import ERP_CORE_CANONICAL, load_erpcore_task
from benchmark.foundation_models import (
    FM_SPECS,
    _preprocess_recording_for_spec,
    evaluate_attentive_probe,
    extract_fm_features,
)

RESULTS_DIR = Path("/Users/fulkanjou/EEGFound/results")
CACHE_DIR = RESULTS_DIR / "cache"


def _strip_large(res: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in res.items() if k != "all_probs"}


def paired_stats(scores_a: dict[str, float], scores_b: dict[str, float]) -> dict[str, float]:
    common = sorted(set(scores_a) & set(scores_b))
    a = np.array([scores_a[s] for s in common])
    b = np.array([scores_b[s] for s in common])
    diff = a - b
    t_stat, p_t = ttest_rel(a, b) if len(common) >= 3 else (np.nan, np.nan)
    try:
        _, p_w = wilcoxon(diff) if len(common) >= 6 and np.any(diff != 0) else (np.nan, np.nan)
    except Exception:
        p_w = np.nan
    d = float(diff.mean() / (diff.std(ddof=1) + 1e-12)) if len(common) >= 2 else np.nan
    return {
        "n_subjects": len(common),
        "mean_diff": float(diff.mean()),
        "sd_diff": float(diff.std(ddof=1)) if len(common) >= 2 else 0.0,
        "cohens_dz": d,
        "t_stat": float(t_stat),
        "p_ttest": float(p_t),
        "p_wilcoxon": float(p_w),
    }


def run_task(task: str, models: list[str], run_attn: bool = True) -> dict[str, Any]:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    cfg = ERP_CORE_CANONICAL[task]
    print(f"\n{'='*72}\nERP CORE TASK: {task} (seen_in_ub_pretrain={cfg['seen_in_ub_pretrain']})\n{'='*72}")
    recordings = load_erpcore_task(task)
    print(f"Loaded {len(recordings)} subjects: {[r.subject_id for r in recordings]}")

    # 1. Human ERP Analysis Preprocessing
    hdata = extract_erpcore_human_epochs(recordings, task=task, target_sfreq=200.0)
    y = hdata["y"]
    subs = hdata["subject_ids"]
    blinks = hdata["blink_flags"]
    ep200 = hdata["epochs_200"]
    ep50 = hdata["epochs_50"]
    n_trials = len(y)
    print(
        f"Trials: {n_trials} | pos_rate={y.mean():.3f} | blink_rate={blinks.mean():.3f} "
        f"(pos={blinks[y==1].mean():.3f}, neg={blinks[y==0].mean():.3f}) | human_preproc={hdata['preprocess_s']:.1f}s"
    )

    # Grand-average canonical ERP waveforms for plotting
    sc_ch = cfg["scalar_ch"]
    if sc_ch == "C3-C4":
        i_c3, i_c4 = hdata["ch_names"].index("C3"), hdata["ch_names"].index("C4")
        wave = ep200[:, i_c3, :] - ep200[:, i_c4, :]
    else:
        wave = ep200[:, hdata["ch_names"].index(sc_ch), :]

    ga_sub_0, ga_sub_1 = [], []
    for s in sorted(set(subs)):
        m = subs == s
        ga_sub_0.append(wave[m & (y == 0)].mean(axis=0))
        ga_sub_1.append(wave[m & (y == 1)].mean(axis=0))
    ga_sub_0 = np.stack(ga_sub_0, axis=0)
    ga_sub_1 = np.stack(ga_sub_1, axis=0)

    # Time-resolved human ERP MVPA decoding curve (every 20 ms!)
    tr_mvpa_cross = compute_time_resolved_erp_mvpa(ep50, y, subs, mode="cross_subject")
    tr_mvpa_within = compute_time_resolved_erp_mvpa(ep50, y, subs, mode="within_subject")

    # Save grand-average & human arrays for figures and downstream audits
    np.savez_compressed(
        CACHE_DIR / f"erpcore_{task}_human.npz",
        y=y,
        subject_ids=subs,
        blink_flags=blinks,
        is_nb_test=hdata["is_nb_test"],
        is_ub_seen=hdata["is_ub_seen"],
        times_200=hdata["times_200"],
        times_50=hdata["times_50"],
        ga_sub_0=ga_sub_0,
        ga_sub_1=ga_sub_1,
        tr_mvpa_cross=tr_mvpa_cross,
        tr_mvpa_within=tr_mvpa_within,
        scalar=hdata["scalar"],
        roi=hdata["roi"],
        ep50_flat=ep50.reshape(n_trials, -1),
    )

    results: dict[str, Any] = {
        "task": task,
        "n_subjects": len(recordings),
        "subjects": [r.subject_id for r in recordings],
        "n_trials": int(n_trials),
        "pos_rate": float(y.mean()),
        "blink_rate_all": float(blinks.mean()),
        "blink_rate_pos": float(blinks[y == 1].mean()),
        "blink_rate_neg": float(blinks[y == 0].mean()),
        "seen_in_ub_pretrain": cfg["seen_in_ub_pretrain"],
        "models": {},
    }

    # --- HUMAN & CLASSICAL BASELINES ---
    X_flat50 = ep50.reshape(n_trials, -1)
    # Post-stimulus-only 50 Hz epochs for P3/N170, full epoch for ERN/LRP (since LRP is pre-response)
    if task in ("P3", "N170"):
        post_mask_50 = hdata["times_50"] >= 0.0
        post_mask_200 = hdata["times_200"] >= 0.0
        X_flat50_dec = ep50[:, :, post_mask_50].reshape(n_trials, -1)
        ep_dec = ep200[:, :, post_mask_200]
    else:
        X_flat50_dec = X_flat50
        ep_dec = ep200

    # Also construct exact FM-input-matched classical features (same 0.1-75 Hz, RobustScaler, exact FM window!)
    X_m_list, y_m_list, s_m_list = [], [], []
    for rec in recordings:
        Xs, ys, _ = _preprocess_recording_for_spec(
            rec, FM_SPECS["ub_base"], tmin=cfg["fm_tmin"], duration=cfg["fm_duration"]
        )
        X_m_list.append(Xs)
        y_m_list.append(ys)
        s_m_list.append(np.full(len(ys), rec.subject_id, dtype=object))
    X_matched_200 = np.concatenate(X_m_list, axis=0)
    y_matched = np.concatenate(y_m_list, axis=0)
    s_matched = np.concatenate(s_m_list, axis=0)
    n_b_m = X_matched_200.shape[-1] // 4
    X_matched_50 = (
        X_matched_200[:, :, : n_b_m * 4]
        .reshape(len(y_matched), X_matched_200.shape[1], n_b_m, 4)
        .mean(axis=-1)
        .reshape(len(y_matched), -1)
    )
    X_matched_bp = extract_bandpower_features(X_matched_200, sfreq=200.0)
    X_matched_combo = np.concatenate([X_matched_50, X_matched_bp], axis=1)

    baseline_jobs = [
        ("Human_1Feat_Scalar", "feat", hdata["scalar"], y, subs, "logreg", 1),
        ("Human_ROI_LDA", "feat", hdata["roi"], y, subs, "lda", hdata["roi"].shape[1]),
        ("Human_ROI_LR", "feat", hdata["roi"], y, subs, "logreg", hdata["roi"].shape[1]),
        ("Human_MVPA_LDA", "feat", X_flat50_dec, y, subs, "lda", X_flat50_dec.shape[1]),
        ("Human_MVPA_LR", "feat", X_flat50_dec, y, subs, "logreg", X_flat50_dec.shape[1]),
        ("xDAWN_Riemann_LR", "xdawn", ep_dec, y, subs, None, 0),
        ("Matched_MVPA_PSD_LR", "feat", X_matched_combo, y_matched, s_matched, "logreg", X_matched_combo.shape[1]),
        ("Matched_xDAWN_Riemann", "xdawn", X_matched_200, y_matched, s_matched, None, 0),
        ("EEGNet_Scratch", "eegnet", X_matched_200, y_matched, s_matched, None, 2500),
    ]

    all_probs_store: dict[str, np.ndarray] = {}

    for name, kind, arr, yy, ss, clf, n_params in baseline_jobs:
        entry: dict[str, Any] = {"category": "human_classical", "n_params": int(n_params)}
        for mode in ("cross_subject", "within_subject"):
            if kind == "feat":
                r = evaluate_feature_matrix(arr, yy, ss, mode=mode, classifier=clf)
            elif kind == "xdawn":
                r = evaluate_xdawn_riemannian(arr, yy, ss, mode=mode, nfilter=4)
            elif kind == "eegnet":
                r = evaluate_eegnet(arr, yy, ss, mode=mode, max_epochs=18)
                entry["n_params"] = int(r.get("n_params", n_params))
            entry[mode] = _strip_large(r)
            all_probs_store[f"{name}__{mode}"] = r["all_probs"]
        results["models"][name] = entry
        print(
            f"  [BASE] {name:24s} | Cross-Sub AUROC={entry['cross_subject']['auroc_mean']:.4f} "
            f"(±{entry['cross_subject']['auroc_std']:.4f}) BAcc={entry['cross_subject']['bacc_mean']:.4f} | "
            f"Within-Sub AUROC={entry['within_subject']['auroc_mean']:.4f} "
            f"({entry['cross_subject']['elapsed_s']:.1f}s)"
        )

    # --- LARGEST FOUNDATION MODELS ---
    fm_cache_dict: dict[str, np.ndarray] = {}
    for mkey in models:
        want_attn = run_attn and mkey in ("ub_base", "reve_large", "luna_huge")
        print(f"\n  Extracting {mkey} (tmin={cfg['fm_tmin']}s, dur={cfg['fm_duration']}s)...")
        fres = extract_fm_features(
            recordings,
            model_key=mkey,
            tmin=cfg["fm_tmin"],
            duration=cfg["fm_duration"],
            return_tokens_for_attn=want_attn,
        )
        fm_cache_dict[f"{mkey}_mean"] = fres["X_mean"]
        fm_cache_dict[f"{mkey}_struct"] = fres["X_struct"]

        # Evaluate BOTH global mean-pool AND structured spatiotemporal probe!
        for rep_tag, X_emb in [("mean", fres["X_mean"]), ("struct", fres["X_struct"])]:
            full_name = f"FM_{mkey}_{rep_tag}"
            entry = {
                "category": "foundation_model",
                "model_key": mkey,
                "readout": rep_tag,
                "n_params": int(fres["n_params"]),
                "preprocess_s": float(fres["preprocess_s"]),
                "inference_s": float(fres["inference_s"]),
                "ms_per_trial": float(fres["ms_per_trial"]),
            }
            for mode in ("cross_subject", "within_subject"):
                r = evaluate_feature_matrix(X_emb, fres["y"], fres["subject_ids"], mode=mode, classifier="logreg")
                entry[mode] = _strip_large(r)
                all_probs_store[f"{full_name}__{mode}"] = r["all_probs"]
            results["models"][full_name] = entry
            print(
                f"  [FM]   {full_name:24s} ({fres['n_params']/1e6:5.1f}M, {fres['ms_per_trial']:5.1f}ms/tr) | "
                f"Cross-Sub AUROC={entry['cross_subject']['auroc_mean']:.4f} (±{entry['cross_subject']['auroc_std']:.4f}) "
                f"BAcc={entry['cross_subject']['bacc_mean']:.4f} | "
                f"Within-Sub AUROC={entry['within_subject']['auroc_mean']:.4f}"
            )

        # NeuralBench-style Attentive Pool Probe on full token grid!
        if want_attn and "tokens" in fres:
            full_name = f"FM_{mkey}_attn"
            entry = {
                "category": "foundation_model",
                "model_key": mkey,
                "readout": "attentive_pool",
                "n_params": int(fres["n_params"]),
                "inference_s": float(fres["inference_s"]),
                "ms_per_trial": float(fres["ms_per_trial"]),
            }
            for mode in ("cross_subject", "within_subject"):
                r = evaluate_attentive_probe(
                    fres["tokens"], fres["y"], fres["subject_ids"], mode=mode, max_epochs=20, batch_size=128
                )
                entry[mode] = _strip_large(r)
                all_probs_store[f"{full_name}__{mode}"] = r["all_probs"]
            results["models"][full_name] = entry
            print(
                f"  [ATTN] {full_name:24s} | Cross-Sub AUROC={entry['cross_subject']['auroc_mean']:.4f} "
                f"(±{entry['cross_subject']['auroc_std']:.4f}) BAcc={entry['cross_subject']['bacc_mean']:.4f} | "
                f"Within-Sub AUROC={entry['within_subject']['auroc_mean']:.4f}"
            )

    # Save cached FM embeddings & fold predictions for post-hoc blink/contamination/few-shot analyses
    fm_cache_dict["matched_mvpa_psd"] = X_matched_combo.astype(np.float32)
    np.savez_compressed(CACHE_DIR / f"erpcore_{task}_fm_embeddings.npz", **fm_cache_dict)
    np.savez_compressed(CACHE_DIR / f"erpcore_{task}_preds.npz", **all_probs_store)

    # Compute paired stats vs best human/classical baseline
    best_human_name = max(
        [k for k, v in results["models"].items() if v["category"] == "human_classical"],
        key=lambda k: results["models"][k]["cross_subject"]["auroc_mean"],
    )
    results["best_human_cross_subject"] = best_human_name
    results["paired_vs_best_human_cross"] = {}
    ref_scores = results["models"][best_human_name]["cross_subject"]["per_subject_auroc"]
    for k, v in results["models"].items():
        if k != best_human_name:
            results["paired_vs_best_human_cross"][k] = paired_stats(
                v["cross_subject"]["per_subject_auroc"], ref_scores
            )

    out_json = RESULTS_DIR / f"erpcore_{task}_results.json"
    out_json.write_text(json.dumps(results, indent=2))
    print(f"\nSaved results -> {out_json}")
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True, choices=["P3", "N170", "ERN", "LRP"])
    parser.add_argument(
        "--models",
        nargs="+",
        default=["ub_base", "reve_large", "luna_huge", "cbramod", "labram"],
    )
    parser.add_argument("--no-attn", action="store_true")
    args = parser.parse_args()
    run_task(args.task, args.models, run_attn=not args.no_attn)


if __name__ == "__main__":
    main()
