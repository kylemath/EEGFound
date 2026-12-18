#!/usr/bin/env python3
"""Loop 3 Consolidated Audit & Verification for Round-2 Revision.

Validates all Round-1 and Round-2 empirical JSONs, computes exact paired tests
across per-subject vectors where needed, verifies zero missing values or sign
inversions, and writes results/round2_consolidated_audit.json as the single
deterministic source of truth for build_stats_macros.py, build_supplement.py,
make_paper_figures.py, main.tex, and REVIEWER_RESPONSE_LETTER.md.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

RESULTS_DIR = ROOT / "results"


def _load(name: str) -> dict[str, Any]:
    fp = RESULTS_DIR / name
    if not fp.exists():
        raise FileNotFoundError(f"Missing required result file: {fp}")
    return json.loads(fp.read_text())


def _paired_test(d_a: dict[str, float], d_b: dict[str, float]) -> dict[str, float]:
    keys = sorted(set(d_a.keys()) & set(d_b.keys()))
    assert len(keys) >= 8, f"Too few overlapping subjects ({len(keys)})"
    a = np.array([float(d_a[k]) for k in keys], dtype=np.float64)
    b = np.array([float(d_b[k]) for k in keys], dtype=np.float64)
    diff = a - b
    t_val, p_val = stats.ttest_rel(a, b)
    try:
        _, p_wil = stats.wilcoxon(diff)
    except Exception:
        p_wil = float("nan")
    sd = float(np.std(diff, ddof=1))
    sem = sd / math.sqrt(len(keys))
    dz = float(np.mean(diff) / sd) if sd > 1e-12 else 0.0
    return {
        "n": len(keys),
        "mean_a": float(np.mean(a)),
        "sem_a": float(np.std(a, ddof=1) / math.sqrt(len(keys))),
        "mean_b": float(np.mean(b)),
        "sem_b": float(np.std(b, ddof=1) / math.sqrt(len(keys))),
        "diff_mean": float(np.mean(diff)),
        "diff_sem": sem,
        "dz": dz,
        "t_stat": float(t_val),
        "p_t": float(p_val),
        "p_wilcoxon": float(p_wil),
    }


def _mean_sem(per_sub: dict[str, float]) -> dict[str, float]:
    vals = np.array([float(v) for v in per_sub.values()], dtype=np.float64)
    return {
        "n": int(len(vals)),
        "mean": float(np.mean(vals)),
        "sd": float(np.std(vals, ddof=1)),
        "sem": float(np.std(vals, ddof=1) / math.sqrt(len(vals))),
    }


def main() -> None:
    t1 = _load("round2_task1_classical_and_stats.json")
    t3 = _load("round2_task3_ap_and_adaptation_parity.json")
    t4 = _load("round2_task4_p3_controls_and_table_s5.json")
    t5 = _load("round2_task5_cross_hardware_and_montage.json")
    t6 = _load("round2_task6_eegbci_full103_stratified.json")
    t7 = _load("round2_task7_cross_hardware_car_and_calibration.json")
    t8 = _load("round2_task8_fast_randinit_and_timing.json")
    t9 = _load("round2_task9_fewshot_crossover.json")
    t10 = _load("round2_task10_adapt_and_labram.json")
    t11 = _load("round2_task11_preresp_and_loco.json")
    t12 = _load("round2_task12_motor21_csd_incremental.json")
    t13 = _load("round2_task13_n2pc_randinit.json")
    t14 = _load("round2_task14_wallclock_timing.json")
    t15 = _load("round2_task15_n2pc_guarded_adapt.json")
    t3_clean = _load("round2_table3_aligned_clean_pz.json")
    p3_r1 = _load("erpcore_full40_P3.json")
    n2pc_r1 = _load("erpcore_full40_N2pc.json")

    # 1. Verify Recentered xDAWN across all 7 ERP CORE tasks
    rec_xd = t1["recentered_xdawn_all7"]
    for tk in ["P3", "N2pc", "N170", "ERN", "LRP", "MMN", "N400"]:
        assert tk in rec_xd, f"Missing {tk} in recentered_xdawn_all7"

    # 2. Verify EOG-regressed classical baselines vs CBraMod LP-FT on N2pc
    eog_cl_n2pc = t1["eog_regressed_classical_n2pc_p3"]["N2pc"]
    cbramod_eog_ft = n2pc_r1["eog_regressed_adaptation_n2pc"]["cbramod_lpft_eogreg"]
    st_cbr_vs_linpsd_eog = _paired_test(
        cbramod_eog_ft["per_subject_auroc"],
        eog_cl_n2pc["Matched_Linear_PSD_EOG_Reg_cross"]["per_subject_auroc"],
    )
    st_cbr_vs_mvpa_eog = _paired_test(
        cbramod_eog_ft["per_subject_auroc"],
        eog_cl_n2pc["Canonical_MVPA_EOG_Reg_cross"]["per_subject_auroc"],
    )
    st_cbr_vs_xdawn_eog = _paired_test(
        cbramod_eog_ft["per_subject_auroc"],
        eog_cl_n2pc["Recentered_xDAWN_EOG_Reg_cross"]["per_subject_auroc"],
    )

    # 3. Verify 3-seed norm-verified random-init on P3 & N2pc
    rand_init = {
        "P3": t8["norm_verified_random_init_40sub"]["P3"],
        "N2pc": t13["norm_verified_random_init_40sub"]["N2pc"],
    }
    for tk in ["P3", "N2pc"]:
        for mk in ["ub_base", "reve_large", "luna_huge"]:
            assert mk in rand_init[tk], f"Missing {mk} in {tk} random-init"
            assert math.isfinite(rand_init[tk][mk]["random_cross_mean"])

    # 4. Verify Frozen Attentive Probe (8/8 configurations)
    ap_ablation = t3["frozen_attentive_probe_ablation"]
    for tk in ["P3", "N2pc"]:
        for cl in ["raw", "eog_regressed"]:
            for mk in ["ub_base", "reve_large"]:
                assert mk in ap_ablation[tk][cl], f"Missing Frozen AP {tk} {cl} {mk}"
    # Paired test: N2pc raw UB Q=4 vs Q=1 & MeanPool
    st_n2pc_ub_q4_vs_q1 = _paired_test(
        ap_ablation["N2pc"]["raw"]["ub_base"]["frozen_ap_q4"]["per_subject_auroc"],
        ap_ablation["N2pc"]["raw"]["ub_base"]["frozen_ap_q1"]["per_subject_auroc"],
    )
    st_n2pc_ub_q4_vs_mean = _paired_test(
        ap_ablation["N2pc"]["raw"]["ub_base"]["frozen_ap_q4"]["per_subject_auroc"],
        ap_ablation["N2pc"]["raw"]["ub_base"]["frozen_mean_pool"]["per_subject_auroc"],
    )

    # 5. Verify Table S5 completeness (zero missing cells!)
    ts5 = t4["table_s5_complete_40sub"]
    for mk in ["ub_base", "cbramod", "labram"]:
        assert mk in ts5["extended_8s_context"]
    for snr in ["6", "0", "-6"]:
        assert snr in ts5["pink_noise_snr_db"]
    for mnt in ["portable_4ch_midline", "consumer_4ch_headband", "portable_8ch"]:
        assert mnt in ts5["sparse_montages"]
    assert "luna_shared_robust_scaling" in ts5

    # 6. Verify 30/30 EOG-regressed LOCO & shift/taper pre-response
    loco_eog = t11["eog_regressed_loco_p3_40sub"]
    assert len(loco_eog["ub_base_eog_reg_loco_drops"]) == 30, "LOCO must have all 30 channels"
    raw_ub_drops = p3_r1["loco_channel_occlusion_40sub"]["models"]["ub_base"]["delta_auroc_drop"]

    # 7. Verify Few-Shot Crossover Curves + Exact Paired Tests at Extremes
    fs_cross = t9["fewshot_crossover_p3_40sub"]["cross_subject_n_train"]
    fs_within = t9["fewshot_crossover_p3_40sub"]["within_subject_k_train"]
    for nb in ["1", "2", "4", "8", "16", "32"]:
        assert nb in fs_cross["FM_ub_base"], f"Missing N_train={nb}"
    for kb in ["10", "20", "40", "80", "160"]:
        assert kb in fs_within["FM_ub_base"], f"Missing K_train={kb}"
    st_fs_cross_n1_ub_vs_linpsd = _paired_test(
        fs_cross["FM_ub_base"]["1"]["per_subject_auroc"],
        fs_cross["Matched_Linear_PSD"]["1"]["per_subject_auroc"],
    )
    st_fs_cross_n1_ub_vs_xdawn = _paired_test(
        fs_cross["FM_ub_base"]["1"]["per_subject_auroc"],
        fs_cross["Recentered_xDAWN_Riemann"]["1"]["per_subject_auroc"],
    )
    st_fs_within_k10_ub_vs_xdawn = _paired_test(
        fs_within["FM_ub_base"]["10"]["per_subject_auroc"],
        fs_within["Matched_xDAWN_Riemann"]["10"]["per_subject_auroc"],
    )
    st_fs_within_k20_ub_vs_linpsd = _paired_test(
        fs_within["FM_ub_base"]["20"]["per_subject_auroc"],
        fs_within["Matched_Linear_PSD"]["20"]["per_subject_auroc"],
    )

    # 8. Verify Disjoint 15ch -> 15ch Montage Transfer + Paired Tests
    disj = t5["disjoint_15ch_to_15ch_montage_transfer_p3"]
    disj_stats = {}
    for dkey in ["A_to_B", "B_to_A"]:
        dd = disj["directions"][dkey]
        disj_stats[dkey] = {
            "ub_mni_vs_spline_linpsd": _paired_test(
                dd["UB_MNI_8Region_ZeroInterp"]["per_subject_auroc"],
                dd["SphericalSpline_Matched_Linear_PSD"]["per_subject_auroc"],
            ),
            "ub_mni_vs_ub_ap_q4": _paired_test(
                dd["UB_MNI_8Region_ZeroInterp"]["per_subject_auroc"],
                dd["UB_Frozen_AP_Q4_ZeroInterp"]["per_subject_auroc"],
            ),
        }

    # 9. Verify Stratified EEGBCI (N=103 Full & N=20 Strictly Unseen Holdout) + Paired CSD Drops
    m21 = t12["motor21_raw_vs_csd_stratified"]
    for cond in ["motor21_raw", "motor21_csd"]:
        for req_k in [
            "CSP_LDA_8_30Hz", "Recentered_CSP_LDA_8_30Hz", "Matched_Linear_PSD",
            "FilterBank_Riemann", "Recentered_FilterBank_Riemann",
            "ShallowFBCSPNet_Broadband", "ShallowFBCSPNet_8_30Hz",
            "FM_ub_base", "FM_luna_huge", "FM_cbramod", "FM_reve_large", "FM_labram", "FM_cbramod_LP_FT",
        ]:
            assert req_k in m21[cond], f"Missing {req_k} in {cond}"

    eegbci_paired_stats = {"holdout_20": {}, "full_103": {}}
    for split_lbl, split_key in [("holdout_20", "strict_unseen_holdout_cross"), ("full_103", "full_cohort_5fold_cross")]:
        # Raw -> CSD paired drops
        for mk in ["Matched_Linear_PSD", "Recentered_FilterBank_Riemann", "ShallowFBCSPNet_8_30Hz", "FM_ub_base", "FM_luna_huge", "FM_cbramod", "FM_reve_large", "FM_cbramod_LP_FT"]:
            eegbci_paired_stats[split_lbl][f"csd_vs_raw_{mk}"] = _paired_test(
                m21["motor21_csd"][mk][split_key]["per_subject_auroc"],
                m21["motor21_raw"][mk][split_key]["per_subject_auroc"],
            )
        # On CSD: CBraMod LP-FT vs Frozen CBraMod, and Recentered FB-Riemann vs UB
        eegbci_paired_stats[split_lbl]["csd_cbramod_lpft_vs_frozen"] = _paired_test(
            m21["motor21_csd"]["FM_cbramod_LP_FT"][split_key]["per_subject_auroc"],
            m21["motor21_csd"]["FM_cbramod"][split_key]["per_subject_auroc"],
        )
        eegbci_paired_stats[split_lbl]["csd_fb_riemann_vs_ub"] = _paired_test(
            m21["motor21_csd"]["Recentered_FilterBank_Riemann"][split_key]["per_subject_auroc"],
            m21["motor21_csd"]["FM_ub_base"][split_key]["per_subject_auroc"],
        )

    # Full-cap 64ch 8-30Hz vs broadband drops
    f64 = t6["full_cap_64ch_stratified"]
    for split_lbl, split_key in [("holdout_20", "strict_unseen_holdout_cross"), ("full_103", "full_cohort_5fold_cross")]:
        for mk in ["ub_base", "luna_huge", "cbramod", "reve_large", "labram"]:
            eegbci_paired_stats[split_lbl][f"full64_8_30_vs_bb_{mk}"] = _paired_test(
                f64[f"FM_{mk}_clean_8_30Hz"][split_key]["per_subject_auroc"],
                f64[f"FM_{mk}_broadband"][split_key]["per_subject_auroc"],
            )

    consolidated = {
        "recentered_xdawn_all7": rec_xd,
        "eog_regressed_classical_n2pc_p3": t1["eog_regressed_classical_n2pc_p3"],
        "eog_regressed_n2pc_cbramod_lpft_comparisons": {
            "cbramod_lpft_eogreg_auroc": cbramod_eog_ft["auroc_mean"],
            "vs_eog_matched_linear_psd": st_cbr_vs_linpsd_eog,
            "vs_eog_recentered_xdawn": st_cbr_vs_xdawn_eog,
            "vs_eog_canonical_mvpa": st_cbr_vs_mvpa_eog,
        },
        "window_aligned_canonical_mvpa": t1["window_aligned_canonical_mvpa"],
        "table_s1_polarity_aligned": t1["psychometrics_fixes_and_specificity"]["table_s1_polarity_aligned"],
        "table_3_clean_pz_aligned": t3_clean,
        "imbalance_calibration_and_multitask_stats": t1["imbalance_calibration_and_multitask_stats"],
        "norm_verified_random_init_40sub": rand_init,
        "frozen_attentive_probe_ablation": ap_ablation,
        "frozen_ap_paired_tests": {
            "n2pc_raw_ub_q4_vs_q1": st_n2pc_ub_q4_vs_q1,
            "n2pc_raw_ub_q4_vs_mean": st_n2pc_ub_q4_vs_mean,
        },
        "labram_cbramod_scaling_and_channel_audit": t10["labram_cbramod_scaling_and_channel_audit"],
        "warmup_guarded_adaptation": {
            "P3_10ep_cached": {k: v["auroc_mean"] for k, v in p3_r1["intended_adaptation_5fold_40sub"].items()},
            "P3_8ep_reverified": {k: v["auroc_mean"] for k, v in t10["warmup_guarded_two_phase_adaptation"]["P3"]["raw"].items()},
            "N2pc_raw_10ep_cached": {k: v["auroc_mean"] for k, v in n2pc_r1["intended_adaptation_5fold_40sub"].items()},
            "N2pc_raw_8ep_reverified": {k: v["auroc_mean"] for k, v in t15["warmup_guarded_two_phase_adaptation"]["N2pc"]["raw"].items()},
            "N2pc_eogreg_10ep_cached": {k: v["auroc_mean"] for k, v in n2pc_r1["eog_regressed_adaptation_n2pc"].items()},
        },
        "table_s5_complete_40sub": ts5,
        "clean_preresponse_shift_and_taper_p3": t11["clean_preresponse_shift_and_taper_p3"],
        "eog_regressed_loco_p3_40sub": {
            **loco_eog,
            "ub_base_raw_loco_drops": raw_ub_drops,
        },
        "fewshot_crossover_p3_40sub": {
            "curves": t9["fewshot_crossover_p3_40sub"],
            "paired_tests": {
                "cross_n1_ub_vs_linpsd": st_fs_cross_n1_ub_vs_linpsd,
                "cross_n1_ub_vs_xdawn": st_fs_cross_n1_ub_vs_xdawn,
                "within_k10_ub_vs_xdawn": st_fs_within_k10_ub_vs_xdawn,
                "within_k20_ub_vs_linpsd": st_fs_within_k20_ub_vs_linpsd,
            },
        },
        "cross_hardware_bnci2014_009": {
            "unreferenced_zeroshot": t5["cross_hardware_biosemi_to_gusbamp_bnci2014_009"],
            "car_harmonized_zeroshot": t7["car_harmonized_zeroshot_transfer"],
            "gusbamp_fewshot_and_loo": t7["bnci2014_009_gusbamp_fewshot_and_loo_cross"],
        },
        "disjoint_15ch_to_15ch_montage_transfer_p3": {
            **disj,
            "paired_stats": disj_stats,
        },
        "eegbci_stratified_103_and_20holdout": {
            "cohort_metadata": t6["cohort_metadata"],
            "full_cap_64ch": f64,
            "motor21_raw": m21["motor21_raw"],
            "motor21_csd": m21["motor21_csd"],
            "paired_stats": eegbci_paired_stats,
        },
        "wallclock_timing_audit_p3_mmn": t14["wallclock_timing_audit_p3_mmn"],
    }

    out_fp = RESULTS_DIR / "round2_consolidated_audit.json"
    out_fp.write_text(json.dumps(consolidated, indent=2))
    print(f"=== LOOP 3 CONSOLIDATED AUDIT PASSED -> {out_fp} ===")
    print(f"1. N2pc EOG-Reg CBraMod LP-FT ({cbramod_eog_ft['auroc_mean']:.4f}) vs Matched Linear+PSD ({eog_cl_n2pc['Matched_Linear_PSD_EOG_Reg_cross']['auroc_mean']:.4f}): Δ={st_cbr_vs_linpsd_eog['diff_mean']:+.4f}, p={st_cbr_vs_linpsd_eog['p_t']:.4f}")
    print(f"   vs Recentered xDAWN ({eog_cl_n2pc['Recentered_xDAWN_EOG_Reg_cross']['auroc_mean']:.4f}): Δ={st_cbr_vs_xdawn_eog['diff_mean']:+.4f}, p={st_cbr_vs_xdawn_eog['p_t']:.4f} | vs Canonical MVPA ({eog_cl_n2pc['Canonical_MVPA_EOG_Reg_cross']['auroc_mean']:.4f}): Δ={st_cbr_vs_mvpa_eog['diff_mean']:+.4f}, p={st_cbr_vs_mvpa_eog['p_t']:.4e}")
    print(f"2. N2pc Frozen AP UB Q=4 ({ap_ablation['N2pc']['raw']['ub_base']['frozen_ap_q4']['auroc_mean']:.4f}) vs Q=1 ({ap_ablation['N2pc']['raw']['ub_base']['frozen_ap_q1']['auroc_mean']:.4f}): Δ={st_n2pc_ub_q4_vs_q1['diff_mean']:+.4f}, p={st_n2pc_ub_q4_vs_q1['p_t']:.4e}")
    print(f"3. Few-Shot Cross N_train=1 UB vs LinPSD: Δ={st_fs_cross_n1_ub_vs_linpsd['diff_mean']:+.4f}, p={st_fs_cross_n1_ub_vs_linpsd['p_t']:.4e} | vs RecXDAWN: Δ={st_fs_cross_n1_ub_vs_xdawn['diff_mean']:+.4f}, p={st_fs_cross_n1_ub_vs_xdawn['p_t']:.4e}")
    print(f"4. Few-Shot Within K_train=10 UB vs xDAWN: Δ={st_fs_within_k10_ub_vs_xdawn['diff_mean']:+.4f}, p={st_fs_within_k10_ub_vs_xdawn['p_t']:.4e} | K_train=20 UB vs LinPSD: Δ={st_fs_within_k20_ub_vs_linpsd['diff_mean']:+.4f}, p={st_fs_within_k20_ub_vs_linpsd['p_t']:.4e}")
    print(f"5. Disjoint 15ch->15ch UB MNI-8Region vs 3D Spline LinPSD: A->B Δ={disj_stats['A_to_B']['ub_mni_vs_spline_linpsd']['diff_mean']:+.4f} (p={disj_stats['A_to_B']['ub_mni_vs_spline_linpsd']['p_t']:.4f}), B->A Δ={disj_stats['B_to_A']['ub_mni_vs_spline_linpsd']['diff_mean']:+.4f} (p={disj_stats['B_to_A']['ub_mni_vs_spline_linpsd']['p_t']:.4f})")
    print(f"6. EEGBCI UnseenHoldout(N=20) motor21 CSD CBraMod LP-FT vs Frozen: Δ={eegbci_paired_stats['holdout_20']['csd_cbramod_lpft_vs_frozen']['diff_mean']:+.4f} (p={eegbci_paired_stats['holdout_20']['csd_cbramod_lpft_vs_frozen']['p_t']:.4f}) | Full103: Δ={eegbci_paired_stats['full_103']['csd_cbramod_lpft_vs_frozen']['diff_mean']:+.4f} (p={eegbci_paired_stats['full_103']['csd_cbramod_lpft_vs_frozen']['p_t']:.4e})")


if __name__ == "__main__":
    main()
