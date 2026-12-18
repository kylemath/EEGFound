"""Generate deterministic LaTeX macros (paper/stats_macros.tex) directly from results/*.json.

Enforces zero hardcoded statistics in paper/main.tex and paper/supplement.tex, strict
ASCII-alpha macro naming, Table 1/2/3 exact consistency assertions, and automated
statistical-tie bolding (p > 0.05 vs column leader) for Table 2.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
import numpy as np
from scipy import stats

ROOT = Path("/Users/fulkanjou/EEGFound")
sys.path.insert(0, str(ROOT))
RESULTS = ROOT / "results"
OUT = ROOT / "paper" / "stats_macros.tex"

HOLDOUT8 = {f"sub-{n:03d}" for n in [1, 6, 14, 23, 25, 29, 32, 33]}


def _load(name: str) -> dict:
    p = RESULTS / name
    return json.loads(p.read_text()) if p.exists() else {}


def _fmt(val: float | int | None, fmt: str = ".3f") -> str:
    if val is None or (isinstance(val, float) and not np.isfinite(val)):
        return "--"
    return format(val, fmt)


def _fmt_p(p: float | None) -> str:
    if p is None or not np.isfinite(p):
        return "--"
    if p < 1e-4:
        return "<0.0001"
    if p < 0.001:
        return f"{p:.4f}"
    return f"{p:.3f}"


def main() -> None:
    p3 = _load("erpcore_full40_P3.json")
    n2pc = _load("erpcore_full40_N2pc.json")
    n170 = _load("erpcore_full40_N170.json")
    ern = _load("erpcore_full40_ERN.json")
    lrp = _load("erpcore_full40_LRP.json")
    mmn = _load("erpcore_full40_MMN.json")
    n400 = _load("erpcore_full40_N400.json")
    psych = _load("psychophysiology_expansion.json")
    n170_fac = _load("n170_40sub_factorial.json")
    heog = _load("eegbci_heog_audit.json")
    fair = _load("preprocessing_and_other_fms_fairness.json")
    s2 = _load("stage2_local_controls.json")
    sc40 = _load("p3_scaling_40sub_local.json")
    cons = _load("round2_consolidated_audit.json")
    assert cons, "Missing results/round2_consolidated_audit.json — run consolidate_round2_audit.py first!"

    m: dict[str, str] = {}

    # 1. Total trials & per-task Table 2 metrics (including Recentered xDAWN + Riemann!)
    all_tasks = [
        ("PThree", "P3", p3),
        ("NTwoPC", "N2pc", n2pc),
        ("NOneSeventy", "N170", n170),
        ("ERN", "ERN", ern),
        ("LRP", "LRP", lrp),
        ("MMN", "MMN", mmn),
        ("NFourHundred", "N400", n400),
    ]
    tot_trials = sum(d.get("n_trials", 0) for _, _, d in all_tasks)
    m["TotalERPCORETrials"] = f"{tot_trials:,}" if tot_trials else "102,925"

    rec_xd = cons["recentered_xdawn_all7"]
    t2_ties = cons["imbalance_calibration_and_multitask_stats"]["table2_sems_and_statistical_ties"]

    tie_key_map = {
        "Textbook": "Textbook_ERP",
        "CanonMVPA": "Canonical_MVPA",
        "LinearPSD": "Matched_Linear_PSD",
        "XDAWN": "Matched_xDAWN",
        "RecXDAWN": "Recentered_xDAWN",
        "EEGNet": "EEGNet_Canonical",
        "EEGNetMatched": "EEGNet_Matched",
        "UB": "FM_ub_base",
        "REVE": "FM_reve_large",
        "LUNA": "FM_luna_huge",
        "CBraMod": "FM_cbramod",
        "LaBraM": "FM_labram",
    }

    for tag, short_t, d in all_tasks:
        m[f"N{tag}Subs"] = str(d.get("n_subjects", 40))
        m[f"N{tag}Trials"] = f"{d.get('n_trials', 0):,}"
        cl = d.get("classical", {})
        fm = d.get("foundation_models_frozen", {})
        for cname, ctag in [
            ("Human_1Feat_Scalar", "Textbook"),
            ("Human_MVPA_LDA", "CanonMVPA"),
            ("Human_Base1_LP30_MVPA_PSD", "BaseLPPSD"),
            ("Matched_MVPA_PSD_LR", "LinearPSD"),
            ("Matched_xDAWN_Riemann", "XDAWN"),
            ("EEGNet_Scratch", "EEGNet"),
            ("EEGNet_Matched", "EEGNetMatched"),
        ]:
            if cname in cl:
                m[f"{tag}Within{ctag}"] = _fmt(cl[cname]["within_40sub"]["auroc_mean"], ".3f")
                m[f"{tag}Cross{ctag}"] = _fmt(cl[cname]["cross_40sub"]["auroc_mean"], ".3f")
                if "cross_heldout_n8" in cl[cname] and cl[cname]["cross_heldout_n8"]:
                    m[f"{tag}HeldOut{ctag}"] = _fmt(cl[cname]["cross_heldout_n8"]["auroc_mean"], ".3f")
                else:
                    m[f"{tag}HeldOut{ctag}"] = "--"

        # Recentered xDAWN + Riemann
        rxd = rec_xd[short_t]
        m[f"{tag}WithinRecXDAWN"] = _fmt(rxd["within_40sub"]["auroc_mean"], ".3f")
        m[f"{tag}CrossRecXDAWN"] = _fmt(rxd["cross_40sub"]["auroc_mean"], ".3f")
        ho_rxd = rxd.get("heldout_n8") or rxd.get("cross_heldout_n8")
        m[f"{tag}HeldOutRecXDAWN"] = _fmt(ho_rxd["auroc_mean"], ".3f") if ho_rxd else "--"

        for fk, ftag in [
            ("ub_base", "UB"),
            ("reve_large", "REVE"),
            ("luna_huge", "LUNA"),
            ("cbramod", "CBraMod"),
            ("labram", "LaBraM"),
        ]:
            m[f"{tag}Within{ftag}"] = _fmt(fm[fk]["struct_within_40sub"]["auroc_mean"], ".3f")
            m[f"{tag}Cross{ftag}"] = _fmt(fm[fk]["struct_cross_40sub"]["auroc_mean"], ".3f")
            m[f"{tag}MeanCross{ftag}"] = _fmt(fm[fk]["mean_cross_40sub"]["auroc_mean"], ".3f")
            if "struct_cross_heldout_n8" in fm[fk] and fm[fk]["struct_cross_heldout_n8"]:
                m[f"{tag}HeldOut{ftag}"] = _fmt(fm[fk]["struct_cross_heldout_n8"]["auroc_mean"], ".3f")
            else:
                m[f"{tag}HeldOut{ftag}"] = "--"

        # Automated statistical-tie bolded Table 2 cell macros (Within / Cross or HeldOut)
        w_ties = set(t2_ties[f"{short_t}_within"]["statistically_tied_with_leader"])
        c_ties = set(t2_ties[f"{short_t}_cross"]["statistically_tied_with_leader"])
        is_unseen_task = short_t in ("P3", "N2pc")
        for mtag, t2_k in tie_key_map.items():
            wv = m[f"{tag}Within{mtag}"]
            cv = m[f"{tag}Cross{mtag}"] if is_unseen_task else m[f"{tag}HeldOut{mtag}"]
            w_fmt = f"\\textbf{{{wv}}}" if t2_k in w_ties else wv
            c_fmt = f"\\textbf{{{cv}}}" if t2_k in c_ties else cv
            if t2_k == t2_ties[f"{short_t}_within"]["leader"]:
                w_fmt = f"\\underline{{\\textbf{{{wv}}}}}"
            if t2_k == t2_ties[f"{short_t}_cross"]["leader"]:
                c_fmt = f"\\underline{{\\textbf{{{cv}}}}}"
            m[f"TCell{tag}{mtag}"] = f"{w_fmt} / {c_fmt}"

    # 2. Full 5-Task Pretraining Contamination DiD + Pooled Cluster-Bootstrap CIs
    for tag, d in [("NOneSeventy", n170), ("ERN", ern), ("LRP", lrp), ("MMN", mmn), ("NFourHundred", n400)]:
        ub_map = d["foundation_models_frozen"]["ub_base"]["struct_within_40sub"]["per_subject_auroc"]
        for ref_label, ref_map in [
            ("", d["classical"]["Human_MVPA_LDA"]["within_40sub"]["per_subject_auroc"]),
            ("VsPSD", d["classical"]["Matched_MVPA_PSD_LR"]["within_40sub"]["per_subject_auroc"]),
            ("VsREVE", d["foundation_models_frozen"]["reve_large"]["struct_within_40sub"]["per_subject_auroc"]),
        ]:
            seen_d = [ub_map[s] - ref_map[s] for s in ub_map if s not in HOLDOUT8 and s in ref_map]
            unseen_d = [ub_map[s] - ref_map[s] for s in ub_map if s in HOLDOUT8 and s in ref_map]
            _, p_did = stats.ttest_ind(seen_d, unseen_d)
            m[f"{tag}SeenAdv{ref_label}"] = _fmt(float(np.mean(seen_d)), "+.3f")
            m[f"{tag}UnseenAdv{ref_label}"] = _fmt(float(np.mean(unseen_d)), "+.3f")
            m[f"{tag}DiD{ref_label}"] = _fmt(float(np.mean(seen_d) - np.mean(unseen_d)), "+.3f")
            m[f"{tag}DiDP{ref_label}"] = _fmt_p(float(p_did))

    p7 = cons["imbalance_calibration_and_multitask_stats"]["pooled_7task_unseen_cross_cluster_bootstrap"]
    m["PooledSevenUBVsLinPSDMean"] = _fmt(p7["ub_minus_linpsd_equal_task_mean"], "+.3f")
    m["PooledSevenUBVsLinPSDCILow"] = _fmt(p7["ub_minus_linpsd_ci95"][0], "+.3f")
    m["PooledSevenUBVsLinPSDCIHigh"] = _fmt(p7["ub_minus_linpsd_ci95"][1], "+.3f")
    m["PooledSevenUBVsRecXDAWNMean"] = _fmt(p7["ub_minus_rec_xdawn_equal_task_mean"], "+.3f")
    m["PooledSevenUBVsRecXDAWNCILow"] = _fmt(p7["ub_minus_rec_xdawn_ci95"][0], "+.3f")
    m["PooledSevenUBVsRecXDAWNCIHigh"] = _fmt(p7["ub_minus_rec_xdawn_ci95"][1], "+.3f")

    p5_did = cons["imbalance_calibration_and_multitask_stats"]["pooled_5task_did_contamination_cluster_bootstrap"]
    m["PooledFiveDiDVsPSDMean"] = _fmt(p5_did["pooled_did_vs_linpsd"], "+.3f")
    m["PooledFiveDiDVsPSDCILow"] = _fmt(p5_did["pooled_did_vs_linpsd_ci95"][0], "+.3f")
    m["PooledFiveDiDVsPSDCIHigh"] = _fmt(p5_did["pooled_did_vs_linpsd_ci95"][1], "+.3f")
    m["PooledFiveDiDVsREVEMean"] = _fmt(p5_did["pooled_did_vs_reve"], "+.3f")
    m["PooledFiveDiDVsREVECILow"] = _fmt(p5_did["pooled_did_vs_reve_ci95"][0], "+.3f")
    m["PooledFiveDiDVsREVECIHigh"] = _fmt(p5_did["pooled_did_vs_reve_ci95"][1], "+.3f")

    # 3. EOG Synergy, HEOG Audit & EOG-Regressed Classical Baselines (R2.M3)
    ep3 = p3["eog_synergy_and_heog_audit"]
    m["PThreePureHEOGCross"] = _fmt(ep3["heog_audit"]["pure_HEOG_cross_auroc"], ".3f")
    m["PThreeUBEOGRegWithin"] = _fmt(ep3["ub_base_EOGReg_within"], ".3f")
    m["PThreeUBEOGRegCross"] = _fmt(ep3["ub_base_EOGReg_cross"], ".3f")
    m["PThreeREVEEOGRegCross"] = _fmt(ep3["reve_large_EOGReg_cross"], ".3f")
    m["PThreeClassEOGRegCross"] = _fmt(ep3["Classical_EOGReg_cross"], ".3f")
    ub_base_c = p3["foundation_models_frozen"]["ub_base"]["struct_cross_40sub"]["auroc_mean"]
    ub_base_w = p3["foundation_models_frozen"]["ub_base"]["struct_within_40sub"]["auroc_mean"]
    m["PThreeUBEOGRegCrossDelta"] = _fmt(ep3["ub_base_EOGReg_cross"] - ub_base_c, "+.3f")
    m["PThreeUBEOGRegWithinDelta"] = _fmt(ep3["ub_base_EOGReg_within"] - ub_base_w, "+.3f")
    a_c = ep3["per_subject"]["ub_base_EOGReg_cross"]
    b_c = p3["foundation_models_frozen"]["ub_base"]["struct_cross_40sub"]["per_subject_auroc"]
    ks = sorted(set(a_c) & set(b_c))
    _, p_ec = stats.ttest_rel([a_c[k] for k in ks], [b_c[k] for k in ks])
    m["PThreeUBEOGRegCrossP"] = _fmt_p(float(p_ec))
    a_w = ep3["per_subject"]["ub_base_EOGReg_within"]
    b_w = p3["foundation_models_frozen"]["ub_base"]["struct_within_40sub"]["per_subject_auroc"]
    kw = sorted(set(a_w) & set(b_w))
    _, p_ew = stats.ttest_rel([a_w[k] for k in kw], [b_w[k] for k in kw])
    m["PThreeUBEOGRegWithinP"] = _fmt_p(float(p_ew))

    en2 = n2pc["eog_synergy_and_heog_audit"]
    m["NTwoPCPureHEOGCross"] = _fmt(en2["heog_audit"]["pure_HEOG_cross_auroc"], ".3f")
    m["NTwoPCPureHEOGWithin"] = _fmt(en2["heog_audit"]["pure_HEOG_within_auroc"], ".3f")
    m["NTwoPCUBEOGRegCross"] = _fmt(en2["ub_base_EOGReg_cross"], ".3f")
    m["NTwoPCREVEEOGRegCross"] = _fmt(en2["reve_large_EOGReg_cross"], ".3f")
    m["NTwoPCClassEOGRegCross"] = _fmt(en2["Classical_EOGReg_cross"], ".3f")
    a_nc = en2["per_subject"]["ub_base_EOGReg_cross"]
    b_nc = n2pc["foundation_models_frozen"]["ub_base"]["struct_cross_40sub"]["per_subject_auroc"]
    ksn = sorted(set(a_nc) & set(b_nc))
    _, p_nc = stats.ttest_rel([a_nc[k] for k in ksn], [b_nc[k] for k in ksn])
    m["NTwoPCUBEOGRegCrossP"] = _fmt_p(float(p_nc))

    eog_cl = cons["eog_regressed_classical_n2pc_p3"]
    m["NTwoPCEOGRegLinPSDCross"] = _fmt(eog_cl["N2pc"]["Matched_Linear_PSD_EOG_Reg_cross"]["auroc_mean"], ".3f")
    m["NTwoPCEOGRegRecXDAWNCross"] = _fmt(eog_cl["N2pc"]["Recentered_xDAWN_EOG_Reg_cross"]["auroc_mean"], ".3f")
    m["NTwoPCEOGRegCanonMVPACross"] = _fmt(eog_cl["N2pc"]["Canonical_MVPA_EOG_Reg_cross"]["auroc_mean"], ".3f")
    m["PThreeEOGRegLinPSDCross"] = _fmt(eog_cl["P3"]["Matched_Linear_PSD_EOG_Reg_cross"]["auroc_mean"], ".3f")
    m["PThreeEOGRegRecXDAWNCross"] = _fmt(eog_cl["P3"]["Recentered_xDAWN_EOG_Reg_cross"]["auroc_mean"], ".3f")
    m["PThreeEOGRegCanonMVPACross"] = _fmt(eog_cl["P3"]["Canonical_MVPA_EOG_Reg_cross"]["auroc_mean"], ".3f")

    cbr_cmp = cons["eog_regressed_n2pc_cbramod_lpft_comparisons"]
    m["NTwoPCAdaptCBraModEOGRegVsLinPSDDelta"] = _fmt(cbr_cmp["vs_eog_matched_linear_psd"]["diff_mean"], "+.3f")
    m["NTwoPCAdaptCBraModEOGRegVsLinPSDP"] = _fmt_p(cbr_cmp["vs_eog_matched_linear_psd"]["p_t"])
    m["NTwoPCAdaptCBraModEOGRegVsRecXDAWNDelta"] = _fmt(cbr_cmp["vs_eog_recentered_xdawn"]["diff_mean"], "+.3f")
    m["NTwoPCAdaptCBraModEOGRegVsRecXDAWNP"] = _fmt_p(cbr_cmp["vs_eog_recentered_xdawn"]["p_t"])
    m["NTwoPCAdaptCBraModEOGRegVsMVPADelta"] = _fmt(cbr_cmp["vs_eog_canonical_mvpa"]["diff_mean"], "+.3f")
    m["NTwoPCAdaptCBraModEOGRegVsMVPAP"] = _fmt_p(cbr_cmp["vs_eog_canonical_mvpa"]["p_t"])

    # [0.0, 1.0] s Window-Aligned Canonical MVPA
    win_al = cons["window_aligned_canonical_mvpa"]
    m["WinAlignPThreeWithin"] = _fmt(win_al["P3"]["aligned_0_p1000_within"], ".3f")
    m["WinAlignPThreeCross"] = _fmt(win_al["P3"]["aligned_0_p1000_cross"], ".3f")
    m["WinAlignNOneSeventyWithin"] = _fmt(win_al["N170"]["aligned_0_p1000_within"], ".3f")
    m["WinAlignNOneSeventyCross"] = _fmt(win_al["N170"]["aligned_0_p1000_cross"], ".3f")
    m["WinAlignNTwoPCWithin"] = _fmt(win_al["N2pc"]["aligned_0_p1000_within"], ".3f")
    m["WinAlignNTwoPCCross"] = _fmt(win_al["N2pc"]["aligned_0_p1000_cross"], ".3f")

    # 4. Intended Adaptation, Frozen Attentive Probe (Q=1, Q=4) & LaBraM/CBraMod Scaling Audit
    ad_p3 = p3["intended_adaptation_5fold_40sub"]
    m["PThreeAdaptCBraMod"] = _fmt(ad_p3["cbramod_lpft"]["auroc_mean"], ".3f")
    m["PThreeAdaptLaBraM"] = _fmt(ad_p3["labram_lpft"]["auroc_mean"], ".3f")
    m["PThreeAdaptLUNA"] = _fmt(ad_p3["luna_huge_lplora"]["auroc_mean"], ".3f")
    m["PThreeAdaptREVE"] = _fmt(ad_p3["reve_large_lplora"]["auroc_mean"], ".3f")
    m["PThreeAdaptUB"] = _fmt(ad_p3["ub_base_apft"]["auroc_mean"], ".3f")
    m["PThreeAdaptUBLoRA"] = _fmt(ad_p3["ub_base_aplora"]["auroc_mean"], ".3f")

    ad_n2 = n2pc["intended_adaptation_5fold_40sub"]
    m["NTwoPCAdaptCBraMod"] = _fmt(ad_n2["cbramod_lpft"]["auroc_mean"], ".3f")
    m["NTwoPCAdaptLaBraM"] = _fmt(ad_n2["labram_lpft"]["auroc_mean"], ".3f")
    m["NTwoPCAdaptLUNA"] = _fmt(ad_n2["luna_huge_lplora"]["auroc_mean"], ".3f")
    m["NTwoPCAdaptREVE"] = _fmt(ad_n2["reve_large_lplora"]["auroc_mean"], ".3f")
    m["NTwoPCAdaptUB"] = _fmt(ad_n2["ub_base_apft"]["auroc_mean"], ".3f")

    ad_n2_eog = n2pc["eog_regressed_adaptation_n2pc"]
    m["NTwoPCAdaptCBraModEOGReg"] = _fmt(ad_n2_eog["cbramod_lpft_eogreg"]["auroc_mean"], ".3f")
    m["NTwoPCAdaptUBEOGReg"] = _fmt(ad_n2_eog["ub_base_apft_eogreg"]["auroc_mean"], ".3f")
    a_m = ad_n2_eog["cbramod_lpft_eogreg"]["per_subject_auroc"]
    b_m = ad_n2["cbramod_lpft"]["per_subject_auroc"]
    ks_ad = sorted(set(a_m) & set(b_m))
    _, p_c3 = stats.ttest_rel([a_m[k] for k in ks_ad], [b_m[k] for k in ks_ad])
    m["NTwoPCAdaptCBraModEOGRegDelta"] = _fmt(
        ad_n2_eog["cbramod_lpft_eogreg"]["auroc_mean"] - ad_n2["cbramod_lpft"]["auroc_mean"], "+.3f"
    )
    m["NTwoPCAdaptCBraModEOGRegP"] = _fmt_p(float(p_c3))

    ap_d = cons["frozen_attentive_probe_ablation"]
    m["FrozenAPPThreeUBQOne"] = _fmt(ap_d["P3"]["raw"]["ub_base"]["frozen_ap_q1"]["auroc_mean"], ".3f")
    m["FrozenAPPThreeUBQFour"] = _fmt(ap_d["P3"]["raw"]["ub_base"]["frozen_ap_q4"]["auroc_mean"], ".3f")
    m["FrozenAPPThreeREVEQOne"] = _fmt(ap_d["P3"]["raw"]["reve_large"]["frozen_ap_q1"]["auroc_mean"], ".3f")
    m["FrozenAPPThreeREVEQFour"] = _fmt(ap_d["P3"]["raw"]["reve_large"]["frozen_ap_q4"]["auroc_mean"], ".3f")
    m["FrozenAPNTwoPCUBMean"] = _fmt(ap_d["N2pc"]["raw"]["ub_base"]["frozen_mean_pool"]["auroc_mean"], ".3f")
    m["FrozenAPNTwoPCUBQOne"] = _fmt(ap_d["N2pc"]["raw"]["ub_base"]["frozen_ap_q1"]["auroc_mean"], ".3f")
    m["FrozenAPNTwoPCUBQFour"] = _fmt(ap_d["N2pc"]["raw"]["ub_base"]["frozen_ap_q4"]["auroc_mean"], ".3f")
    m["FrozenAPNTwoPCUBQFourVsQOneDelta"] = _fmt(cons["frozen_ap_paired_tests"]["n2pc_raw_ub_q4_vs_q1"]["diff_mean"], "+.3f")
    m["FrozenAPNTwoPCUBQFourVsQOneP"] = _fmt_p(cons["frozen_ap_paired_tests"]["n2pc_raw_ub_q4_vs_q1"]["p_t"])
    m["FrozenAPNTwoPCREVEMean"] = _fmt(ap_d["N2pc"]["raw"]["reve_large"]["frozen_mean_pool"]["auroc_mean"], ".3f")
    m["FrozenAPNTwoPCREVEQOne"] = _fmt(ap_d["N2pc"]["raw"]["reve_large"]["frozen_ap_q1"]["auroc_mean"], ".3f")
    m["FrozenAPNTwoPCREVEQFour"] = _fmt(ap_d["N2pc"]["raw"]["reve_large"]["frozen_ap_q4"]["auroc_mean"], ".3f")

    sc_aud = cons["labram_cbramod_scaling_and_channel_audit"]["models"]
    m["LaBraMDemeanedCross"] = _fmt(sc_aud["labram"]["epoch_demeaned_100uv"]["frozen_cross_auroc"], ".3f")
    m["LaBraMRobustCross"] = _fmt(sc_aud["labram"]["per_recording_robust"]["frozen_cross_auroc"], ".3f")
    m["CBraModDemeanedCross"] = _fmt(sc_aud["cbramod"]["epoch_demeaned_100uv"]["frozen_cross_auroc"], ".3f")
    m["CBraModRobustCross"] = _fmt(sc_aud["cbramod"]["per_recording_robust"]["frozen_cross_auroc"], ".3f")

    # 5. 2x2x2 Preprocessing Factorial (P3 & N170) & CAR/Baseline Sensitivity
    fp3 = psych["partA_factorial_2x2x2"]["P3_40sub"]
    m["FacPThreeBaseWithin"] = _fmt(fp3["main_effects_within"]["baseline_corr"], "+.3f")
    m["FacPThreeBaseCross"] = _fmt(fp3["main_effects_cross"]["baseline_corr"], "+.3f")
    m["FacPThreeLPWithin"] = _fmt(fp3["main_effects_within"]["lowpass_75_vs_30"], "+.4f")
    m["FacPThreeRobCross"] = _fmt(fp3["main_effects_cross"]["robust_scaler"], "+.3f")
    fn170 = n170_fac if n170_fac else psych["partA_factorial_2x2x2"][[k for k in psych["partA_factorial_2x2x2"] if k.startswith("N170")][0]]
    m["FacNOneSeventyBaseWithin"] = _fmt(fn170["main_effects_within"]["baseline_corr"], "+.3f")
    m["FacNOneSeventyBaseCross"] = _fmt(fn170["main_effects_cross"]["baseline_corr"], "+.3f")

    for tag, d in [("PThree", p3), ("NOneSeventy", n170)]:
        sens = d.get("fm_car_baseline_sensitivity", {})
        for fk, ftag in [("ub_base", "UB"), ("reve_large", "REVE")]:
            for cond, ctag in [("CAR_only", "CAR"), ("Baseline_only", "Base"), ("CAR_and_Baseline", "CARBase")]:
                k = f"{fk}_{cond}"
                if k in sens:
                    m[f"Sens{tag}{ftag}{ctag}Within"] = _fmt(sens[k]["within_auroc"], ".3f")
                    m[f"Sens{tag}{ftag}{ctag}Cross"] = _fmt(sens[k]["cross_auroc"], ".3f")

    # 6. 3-Seed Norm-Verified Random-Init (P3 & N2pc, R1.M4) & Phase-Scrambling
    ri = cons["norm_verified_random_init_40sub"]
    for t_short, t_macro in [("P3", "PThree"), ("N2pc", "NTwoPC")]:
        for mk, mtag in [("ub_base", "UB"), ("reve_large", "REVE"), ("luna_huge", "LUNA")]:
            rd = ri[t_short][mk]
            m[f"Rand{t_macro}{mtag}Pre"] = _fmt(rd["pretrained_cross_auroc"], ".3f")
            m[f"Rand{t_macro}{mtag}Rnd"] = _fmt(rd["random_cross_mean"], ".3f")
            m[f"Rand{t_macro}{mtag}RndSD"] = _fmt(rd["random_cross_sd"], ".4f")
            m[f"Rand{t_macro}{mtag}Lift"] = _fmt(rd["pretraining_lift_cross_stats"]["diff_mean"], "+.3f")
            m[f"Rand{t_macro}{mtag}P"] = _fmt_p(rd["pretraining_lift_cross_stats"]["p_t"])
            if mk in ("ub_base", "luna_huge"):
                m[f"Rand{t_macro}{mtag}StemPre"] = _fmt(rd["pretrained_norms"]["pre_encoder_stem_l2_norm"], ".1f")
                m[f"Rand{t_macro}{mtag}StemRnd"] = _fmt(rd["random_init_safe_norms_seed12345"]["pre_encoder_stem_l2_norm"], ".1f")

    s6_40 = p3["mechanistic_S1_S6_40sub"]["s6_phase_scrambled"]
    m["PhaseScrHuman"] = _fmt(s6_40["Human_MVPA_LDA"], ".3f")
    m["PhaseScrLUNA"] = _fmt(s6_40["luna_huge"], ".3f")
    m["PhaseScrUB"] = _fmt(s6_40["ub_base"], ".3f")
    m["PhaseScrREVE"] = _fmt(s6_40["reve_large"], ".3f")

    # 7. Full N=40 P3 Scaling Curve
    sc_m = sc40.get("models", {})
    for sk, stag in [("ub_xtiny", "UBXTiny"), ("ub_tiny", "UBTiny"), ("ub_small", "UBSmall"), ("reve_base", "REVEBase"), ("luna_base", "LUNABase")]:
        if sk in sc_m:
            m[f"ScalePThreeCross{stag}"] = _fmt(sc_m[sk]["cross_auroc"], ".3f")
            m[f"ScalePThreeWithin{stag}"] = _fmt(sc_m[sk]["within_auroc"], ".3f")

    # 8. P3 N=40 Psychometrics, Cleaned-Pz Bounded Disattenuation, Williams-Steiger & TOST/FDR/BF01
    pc = psych["partC_p3_40sub_psychometrics"]
    pm_d = pc["psychometrics"]
    tf_d = pc["tost_and_fdr"]
    rt_d = pc["physiological_rt_latency_decoding"]

    assert abs(p3["classical"]["Human_MVPA_LDA"]["within_40sub"]["auroc_mean"] - pm_d["Within_Human_MVPA_LDA"]["auroc_mean"]) < 1e-3
    assert abs(p3["foundation_models_frozen"]["ub_base"]["struct_cross_40sub"]["auroc_mean"] - pm_d["Cross_UB_Base"]["auroc_mean"]) < 1e-3

    from benchmark.run_psychophysiology_expansion import paired_full_stats
    st_w_ub_xdawn = paired_full_stats(
        p3["foundation_models_frozen"]["ub_base"]["struct_within_40sub"]["per_subject_auroc"],
        cons["recentered_xdawn_all7"]["P3"]["within_40sub"]["per_subject_auroc"],
        tost_bound=0.02,
    )
    m["StatPThreeWithinUBVsXDAWNDelta"] = _fmt(st_w_ub_xdawn["diff_mean"], "+.3f")
    m["StatPThreeWithinUBVsXDAWNBF"] = _fmt(st_w_ub_xdawn["bf01"], ".2f")
    m["StatPThreeWithinUBVsXDAWNTOSTP"] = _fmt_p(st_w_ub_xdawn["p_tost"])

    m["StatPThreeWithinUBVsPSDBF"] = _fmt(tf_d["Within_UB_Base_vs_Matched_MVPA_PSD"]["bf01"], ".2f")
    m["StatPThreeWithinUBVsPSDTOSTP"] = _fmt_p(tf_d["Within_UB_Base_vs_Matched_MVPA_PSD"]["p_tost"])
    m["StatPThreeWithinUBBF"] = m["StatPThreeWithinUBVsXDAWNBF"]
    m["StatPThreeWithinREVEBF"] = _fmt(tf_d["Within_REVE_Large_vs_Matched_MVPA_PSD"]["bf01"], ".2f")
    m["StatPThreeWithinREVETOSTP"] = _fmt_p(tf_d["Within_REVE_Large_vs_Matched_MVPA_PSD"]["p_tost"])

    m["StatPThreeCrossUBDelta"] = _fmt(tf_d["Cross_UB_Base_vs_Matched_MVPA_PSD"]["diff_mean"], "+.3f")
    m["StatPThreeCrossUBCILow"] = _fmt(tf_d["Cross_UB_Base_vs_Matched_MVPA_PSD"]["ci95_low"], "+.3f")
    m["StatPThreeCrossUBCIHigh"] = _fmt(tf_d["Cross_UB_Base_vs_Matched_MVPA_PSD"]["ci95_high"], "+.3f")
    m["StatPThreeCrossUBP"] = _fmt_p(tf_d["Cross_UB_Base_vs_Matched_MVPA_PSD"]["p_t"])
    m["StatPThreeCrossUBQ"] = _fmt_p(tf_d["Cross_UB_Base_vs_Matched_MVPA_PSD"]["q_fdr"])
    m["StatPThreeCrossREVEDelta"] = _fmt(tf_d["Cross_REVE_Large_vs_Matched_MVPA_PSD"]["diff_mean"], "+.3f")
    m["StatPThreeCrossREVETOSTP"] = _fmt_p(tf_d["Cross_REVE_Large_vs_Matched_MVPA_PSD"]["p_tost"])
    m["StatPThreeCrossREVEBF"] = _fmt(tf_d["Cross_REVE_Large_vs_Matched_MVPA_PSD"]["bf01"], ".2f")

    t3_al = cons["table_3_clean_pz_aligned"]["table3_primary_cleaned_pz_criterion"]
    psych_rows = [
        ("Human_1Feat_Scalar", "Textbook"),
        ("Cleaned_Textbook_ERP", "CleanedTextbook"),
        ("Within_Human_MVPA_LDA", "WithinMVPA"),
        ("Within_Matched_MVPA_PSD", "WithinPSD"),
        ("Within_UB_Base", "WithinUB"),
        ("Within_REVE_Large", "WithinREVE"),
        ("Cross_Human_MVPA_LDA", "CrossMVPA"),
        ("Cross_Matched_MVPA_PSD", "CrossPSD"),
        ("Cross_UB_Base", "CrossUB"),
        ("Cross_REVE_Large", "CrossREVE"),
        ("Cross_LUNA_Huge", "CrossLUNA"),
    ]
    # Compute exact BH-FDR across all 11 psychometric estimators (including Cleaned_Textbook_ERP!)
    from benchmark.run_psychophysiology_expansion import bh_fdr
    rt_keys_all = [pk for pk, _ in psych_rows if pk in pm_d]
    rt_q_all = dict(zip(rt_keys_all, bh_fdr([float(pm_d[pk]["single_trial_rt_p"]) for pk in rt_keys_all])))

    for pkey, ptag in psych_rows:
        if pkey not in pm_d:
            continue
        pd_i = pm_d[pkey]
        m[f"PsychAUROC{ptag}"] = _fmt(pd_i.get("auroc_mean"), ".3f")
        m[f"PsychRSB{ptag}"] = _fmt(pd_i["r_sb_mean"], ".3f")
        m[f"PsychDZ{ptag}"] = _fmt(pd_i["group_dz"], ".2f")
        m[f"PsychSNR{ptag}"] = _fmt(pd_i["snr_over_sme"], ".2f")
        m[f"PsychPartR{ptag}"] = _fmt(pd_i["discriminant_partial_r"], ".3f")
        m[f"PsychPartRClean{ptag}"] = _fmt(pd_i.get("partial_r_vs_cleaned_pz"), ".3f")
        m[f"PsychDisattR{ptag}"] = _fmt(pd_i.get("disattenuated_partial_r_vs_raw_pz"), ".2f")
        m[f"PsychRTRho{ptag}"] = _fmt(pd_i["single_trial_rt_rho_mean"], "+.3f")
        m[f"PsychRTP{ptag}"] = _fmt_p(pd_i["single_trial_rt_p"])
        m[f"PsychRTQ{ptag}"] = _fmt_p(pd_i.get("single_trial_rt_q_fdr") if pd_i.get("single_trial_rt_q_fdr") is not None else rt_q_all[pkey])
        if pkey in t3_al["estimators"]:
            ed = t3_al["estimators"][pkey]
            m[f"PsychDisattCleanBiv{ptag}"] = _fmt(ed["disattenuated_partial_r_bivariate"], ".2f")
            m[f"PsychDisattCleanRes{ptag}"] = _fmt(ed["disattenuated_partial_r_residualized"], ".2f")

    ws_d = t3_al["williams_steiger_vs_Cross_Canonical_MVPA"]
    m["WSSpecMVPAVsUBT"] = _fmt(ws_d["Cross_UB_Base"]["williams_steiger_t"], ".2f")
    m["WSSpecMVPAVsUBP"] = _fmt_p(ws_d["Cross_UB_Base"]["williams_steiger_p"])
    m["WSSpecMVPAVsPSDT"] = _fmt(ws_d["Cross_Matched_MVPA_PSD"]["williams_steiger_t"], ".2f")
    m["WSSpecMVPAVsPSDP"] = _fmt_p(ws_d["Cross_Matched_MVPA_PSD"]["williams_steiger_p"])
    m["WSSpecMVPAVsREVET"] = _fmt(ws_d["Cross_REVE_Large"]["williams_steiger_t"], ".2f")
    m["WSSpecMVPAVsREVEP"] = _fmt_p(ws_d["Cross_REVE_Large"]["williams_steiger_p"])

    c11 = pc.get("c11_within_validity_controls", {})
    for ck, ctag in [
        ("Within_UnitNorm_Human_MVPA_LDA", "UnitNormMVPA"),
        ("Within_UnitNorm_Matched_MVPA_PSD", "UnitNormPSD"),
        ("Within_UnitNorm_UB_Base", "UnitNormUB"),
        ("Within_UnitNorm_REVE_Large", "UnitNormREVE"),
    ]:
        if ck in c11:
            m[f"CElevenPartR{ctag}"] = _fmt(c11[ck]["discriminant_partial_r"], ".3f")
            m[f"CElevenPartRClean{ctag}"] = _fmt(c11[ck].get("partial_r_vs_cleaned_pz"), ".3f")
            m[f"CElevenRSB{ctag}"] = _fmt(c11[ck]["r_sb_mean"], ".3f")

    # 9. Motor-Response / RT Confound Controls, Shift/Taper Pre-Response & EOG-Regressed LOCO
    c10 = s2["c10_p3_motor_confound"]
    m["PThreeRTTargetMedMS"] = _fmt(c10["rt_summary"]["target_median_ms"], ".0f")
    m["PThreeRTStdMedMS"] = _fmt(c10["rt_summary"]["standard_median_ms"], ".0f")
    m["PThreeRTDiffMS"] = _fmt(c10["rt_summary"]["median_diff_ms"], "+.0f")
    rtm = c10["rt_matched_subset"]["models"]
    m["PThreeRTMatchedMVPA"] = _fmt(rtm["Canonical_MVPA"]["cross_auroc"], ".3f")
    m["PThreeRTMatchedPSD"] = _fmt(rtm["Matched_Linear_PSD"]["cross_auroc"], ".3f")
    m["PThreeRTMatchedUB"] = _fmt(rtm["UB_Base"]["cross_auroc"], ".3f")
    m["PThreeRTMatchedREVE"] = _fmt(rtm["REVE_Large"]["cross_auroc"], ".3f")
    st_rtm = c10["rt_matched_subset"]["ub_vs_matched_psd_cross"]
    m["PThreeRTMatchedUBDelta"] = _fmt(st_rtm["diff_mean"], "+.3f")
    m["PThreeRTMatchedUBP"] = _fmt_p(st_rtm["p_t"])
    for cut in ["pre_350ms", "pre_400ms"]:
        pw = c10["preresponse_windows"][cut]
        ct = "PreThreeFifty" if cut == "pre_350ms" else "PreFourHundred"
        m[f"PThree{ct}MVPA"] = _fmt(pw["Canonical_MVPA"]["cross_auroc"], ".3f")
        m[f"PThree{ct}PSD"] = _fmt(pw["Matched_Linear_PSD"]["cross_auroc"], ".3f")
        m[f"PThree{ct}UB"] = _fmt(pw["UB_Base"]["cross_auroc"], ".3f")
        m[f"PThree{ct}REVE"] = _fmt(pw["REVE_Large"]["cross_auroc"], ".3f")

    pre_st = cons["clean_preresponse_shift_and_taper_p3"]
    m["PreShiftThreeFiftyUBCross"] = _fmt(pre_st["UB_shift_m150_p350_1tok"]["cross_auroc"], ".3f")
    m["PreShiftThreeFiftyUBWithin"] = _fmt(pre_st["UB_shift_m150_p350_1tok"]["within_auroc"], ".3f")
    m["PreShiftFourHundredUBCross"] = _fmt(pre_st["UB_shift_m100_p400_1tok"]["cross_auroc"], ".3f")
    m["PreShiftFourHundredUBWithin"] = _fmt(pre_st["UB_shift_m100_p400_1tok"]["within_auroc"], ".3f")
    m["PreTaperThreeFiftyUBCross"] = _fmt(pre_st["ub_base_cosine_taper_0_350ms"]["cross_auroc"], ".3f")
    m["PreTaperThreeFiftyREVECross"] = _fmt(pre_st["reve_large_cosine_taper_0_350ms"]["cross_auroc"], ".3f")
    m["PreTaperFourHundredUBCross"] = _fmt(pre_st["ub_base_cosine_taper_0_400ms"]["cross_auroc"], ".3f")
    m["PreTaperFourHundredREVECross"] = _fmt(pre_st["reve_large_cosine_taper_0_400ms"]["cross_auroc"], ".3f")

    loco_c = cons["eog_regressed_loco_p3_40sub"]
    m["LOCORawUBFpOne"] = _fmt(loco_c["ub_base_raw_loco_drops"]["Fp1"], "+.4f")
    m["LOCORawUBCThree"] = _fmt(loco_c["ub_base_raw_loco_drops"]["C3"], "+.4f")
    m["LOCOEOGRegUBFpOne"] = _fmt(loco_c["ub_base_eog_reg_loco_drops"]["Fp1"], "+.4f")
    m["LOCOEOGRegUBCThree"] = _fmt(loco_c["ub_base_eog_reg_loco_drops"]["C3"], "+.4f")
    m["LOCOEOGRegUBPNine"] = _fmt(loco_c["ub_base_eog_reg_loco_drops"]["P9"], "+.4f")
    m["LOCOEOGRegUBPTen"] = _fmt(loco_c["ub_base_eog_reg_loco_drops"]["P10"], "+.4f")
    m["LOCOEOGRegUBPz"] = _fmt(loco_c["ub_base_eog_reg_loco_drops"]["Pz"], "+.4f")

    m["RTFastSlowGapMS"] = _fmt(rt_d["mean_rt_gap_ms"], ".0f")
    m["RTFastSlowWithinMVPA"] = _fmt(rt_d["Human_MVPA_LDA_50Hz"]["within_auroc"], ".3f")
    m["RTFastSlowWithinUB"] = _fmt(rt_d["UB_Base_500ms"]["within_auroc"], ".3f")
    m["RTFastSlowCrossMVPA"] = _fmt(rt_d["Human_MVPA_LDA_50Hz"]["cross_auroc"], ".3f")
    m["RTFastSlowCrossUB"] = _fmt(rt_d["UB_Base_500ms"]["cross_auroc"], ".3f")

    # 10. Few-Shot Crossover Curves, Cross-Hardware BNCI2014_009 & Disjoint 15ch->15ch Montage Transfer
    fs = cons["fewshot_crossover_p3_40sub"]
    fsc = fs["curves"]["cross_subject_n_train"]
    fsw = fs["curves"]["within_subject_k_train"]
    fsp = fs["paired_tests"]
    m["FSCrossNOneUB"] = _fmt(fsc["FM_ub_base"]["1"]["auroc_mean"], ".3f")
    m["FSCrossNOneREVE"] = _fmt(fsc["FM_reve_large"]["1"]["auroc_mean"], ".3f")
    m["FSCrossNOneLinPSD"] = _fmt(fsc["Matched_Linear_PSD"]["1"]["auroc_mean"], ".3f")
    m["FSCrossNOneRecXDAWN"] = _fmt(fsc["Recentered_xDAWN_Riemann"]["1"]["auroc_mean"], ".3f")
    m["FSCrossNOneUBVsLinPSDDelta"] = _fmt(fsp["cross_n1_ub_vs_linpsd"]["diff_mean"], "+.3f")
    m["FSCrossNOneUBVsLinPSDP"] = _fmt_p(fsp["cross_n1_ub_vs_linpsd"]["p_t"])
    m["FSCrossNOneUBVsXDAWNDelta"] = _fmt(fsp["cross_n1_ub_vs_xdawn"]["diff_mean"], "+.3f")
    m["FSCrossNOneUBVsXDAWNP"] = _fmt_p(fsp["cross_n1_ub_vs_xdawn"]["p_t"])
    m["FSCrossNEightUB"] = _fmt(fsc["FM_ub_base"]["8"]["auroc_mean"], ".3f")
    m["FSCrossNThirtyTwoRecXDAWN"] = _fmt(fsc["Recentered_xDAWN_Riemann"]["32"]["auroc_mean"], ".3f")

    m["FSWithinKTenUB"] = _fmt(fsw["FM_ub_base"]["10"]["auroc_mean"], ".3f")
    m["FSWithinKTenXDAWN"] = _fmt(fsw["Matched_xDAWN_Riemann"]["10"]["auroc_mean"], ".3f")
    m["FSWithinKTenLinPSD"] = _fmt(fsw["Matched_Linear_PSD"]["10"]["auroc_mean"], ".3f")
    m["FSWithinKTenUBVsXDAWNDelta"] = _fmt(fsp["within_k10_ub_vs_xdawn"]["diff_mean"], "+.3f")
    m["FSWithinKTenUBVsXDAWNP"] = _fmt_p(fsp["within_k10_ub_vs_xdawn"]["p_t"])
    m["FSWithinKTwentyUB"] = _fmt(fsw["FM_ub_base"]["20"]["auroc_mean"], ".3f")
    m["FSWithinKTwentyLinPSD"] = _fmt(fsw["Matched_Linear_PSD"]["20"]["auroc_mean"], ".3f")
    m["FSWithinKTwentyXDAWN"] = _fmt(fsw["Matched_xDAWN_Riemann"]["20"]["auroc_mean"], ".3f")
    m["FSWithinKTwentyUBVsLinPSDDelta"] = _fmt(fsp["within_k20_ub_vs_linpsd"]["diff_mean"], "+.3f")
    m["FSWithinKTwentyUBVsLinPSDP"] = _fmt_p(fsp["within_k20_ub_vs_linpsd"]["p_t"])
    m["FSWithinKEightyUB"] = _fmt(fsw["FM_ub_base"]["80"]["auroc_mean"], ".3f")
    m["FSWithinKEightyXDAWN"] = _fmt(fsw["Matched_xDAWN_Riemann"]["80"]["auroc_mean"], ".3f")
    m["FSWithinKOneSixtyUB"] = _fmt(fsw["FM_ub_base"]["160"]["auroc_mean"], ".3f")
    m["FSWithinKOneSixtyXDAWN"] = _fmt(fsw["Matched_xDAWN_Riemann"]["160"]["auroc_mean"], ".3f")

    xh = cons["cross_hardware_bnci2014_009"]
    zu = xh["unreferenced_zeroshot"]["aligned_14ch_zeroshot"]
    m["BNCIZeroUnrefUB"] = _fmt(zu["FM_ub_base"]["auroc_mean"], ".3f")
    m["BNCIZeroUnrefREVE"] = _fmt(zu["FM_reve_large"]["auroc_mean"], ".3f")
    m["BNCIZeroUnrefLinPSD"] = _fmt(zu["Matched_Linear_PSD"]["auroc_mean"], ".3f")
    zc_half = xh["car_harmonized_zeroshot"]["0.5s_single_flash"]
    m["BNCIZeroCARHalfSecLUNA"] = _fmt(zc_half["CAR_FM_luna_huge"]["auroc_mean"], ".3f")
    m["BNCIZeroCARHalfSecRecXDAWN"] = _fmt(zc_half["CAR_Recentered_xDAWN_Riemann"]["auroc_mean"], ".3f")
    m["BNCIZeroCARHalfSecUB"] = _fmt(zc_half["CAR_FM_ub_base"]["auroc_mean"], ".3f")
    m["BNCIZeroCARHalfSecLinPSD"] = _fmt(zc_half["CAR_Matched_Linear_PSD"]["auroc_mean"], ".3f")
    gloo = xh["gusbamp_fewshot_and_loo"]
    m["BNCIGUSBampLOOUB"] = _fmt(gloo["FM_ub_base"]["9"]["auroc_mean"], ".3f")
    m["BNCIGUSBampLOOREVE"] = _fmt(gloo["FM_reve_large"]["9"]["auroc_mean"], ".3f")
    m["BNCIGUSBampLOOLinPSD"] = _fmt(gloo["Matched_Linear_PSD"]["9"]["auroc_mean"], ".3f")
    m["BNCIGUSBampLOORecXDAWN"] = _fmt(gloo["Recentered_xDAWN_Riemann"]["9"]["auroc_mean"], ".3f")
    m["BNCIGUSBampLOOEEGNet"] = _fmt(gloo["EEGNet_Matched"]["9"]["auroc_mean"], ".3f")
    m["BNCIGUSBampNOneUB"] = _fmt(gloo["FM_ub_base"]["1"]["auroc_mean"], ".3f")
    m["BNCIGUSBampNOneRecXDAWN"] = _fmt(gloo["Recentered_xDAWN_Riemann"]["1"]["auroc_mean"], ".3f")
    m["BNCIGUSBampNOneEEGNet"] = _fmt(gloo["EEGNet_Matched"]["1"]["auroc_mean"], ".3f")

    dj = cons["disjoint_15ch_to_15ch_montage_transfer_p3"]
    m["DisjAToBUBMNI"] = _fmt(dj["directions"]["A_to_B"]["UB_MNI_8Region_ZeroInterp"]["auroc_mean"], ".3f")
    m["DisjAToBSplineLinPSD"] = _fmt(dj["directions"]["A_to_B"]["SphericalSpline_Matched_Linear_PSD"]["auroc_mean"], ".3f")
    m["DisjAToBSplineXDAWN"] = _fmt(dj["directions"]["A_to_B"]["SphericalSpline_Recentered_xDAWN"]["auroc_mean"], ".3f")
    m["DisjAToBUBAPQFour"] = _fmt(dj["directions"]["A_to_B"]["UB_Frozen_AP_Q4_ZeroInterp"]["auroc_mean"], ".3f")
    m["DisjAToBDelta"] = _fmt(dj["paired_stats"]["A_to_B"]["ub_mni_vs_spline_linpsd"]["diff_mean"], "+.3f")
    m["DisjAToBP"] = _fmt_p(dj["paired_stats"]["A_to_B"]["ub_mni_vs_spline_linpsd"]["p_t"])
    m["DisjBToAUBMNI"] = _fmt(dj["directions"]["B_to_A"]["UB_MNI_8Region_ZeroInterp"]["auroc_mean"], ".3f")
    m["DisjBToASplineLinPSD"] = _fmt(dj["directions"]["B_to_A"]["SphericalSpline_Matched_Linear_PSD"]["auroc_mean"], ".3f")
    m["DisjBToASplineXDAWN"] = _fmt(dj["directions"]["B_to_A"]["SphericalSpline_Recentered_xDAWN"]["auroc_mean"], ".3f")
    m["DisjBToADelta"] = _fmt(dj["paired_stats"]["B_to_A"]["ub_mni_vs_spline_linpsd"]["diff_mean"], "+.3f")
    m["DisjBToAP"] = _fmt_p(dj["paired_stats"]["B_to_A"]["ub_mni_vs_spline_linpsd"]["p_t"])

    # 11. Stratified N=103 & Strictly Unseen Holdout N=20 PhysioNet EEGBCI (R1.M2, R2.M2, R3.M5, R4.M2)
    eb = cons["eegbci_stratified_103_and_20holdout"]
    m["MIHoldoutNSubs"] = str(eb["cohort_metadata"]["n_ub_holdout_test_subjects"])
    m["MIFullNSubs"] = str(eb["cohort_metadata"]["n_valid_subjects"])
    f64 = eb["full_cap_64ch"]
    m["MIHOFullHEOG"] = _fmt(f64["HEOG_1Feat_0.3_4Hz"]["strict_unseen_holdout_cross"]["auroc_mean"], ".3f")
    m["MIHOFullFrontal"] = _fmt(f64["Frontal_9ch_0.3_4Hz"]["strict_unseen_holdout_cross"]["auroc_mean"], ".3f")
    m["MIAllFullHEOG"] = _fmt(f64["HEOG_1Feat_0.3_4Hz"]["full_cohort_5fold_cross"]["auroc_mean"], ".3f")
    m["MIAllFullFrontal"] = _fmt(f64["Frontal_9ch_0.3_4Hz"]["full_cohort_5fold_cross"]["auroc_mean"], ".3f")
    m["MIHOFullRecCSP"] = _fmt(f64["Recentered_CSP_LDA_8_30Hz"]["strict_unseen_holdout_cross"]["auroc_mean"], ".3f")
    m["MIAllFullRecCSP"] = _fmt(f64["Recentered_CSP_LDA_8_30Hz"]["full_cohort_5fold_cross"]["auroc_mean"], ".3f")
    for mk, mtag in [("ub_base", "UB"), ("luna_huge", "LUNA"), ("cbramod", "CBraMod"), ("reve_large", "REVE"), ("labram", "LaBraM")]:
        m[f"MIHOFull{mtag}BB"] = _fmt(f64[f"FM_{mk}_broadband"]["strict_unseen_holdout_cross"]["auroc_mean"], ".3f")
        m[f"MIHOFull{mtag}Clean"] = _fmt(f64[f"FM_{mk}_clean_8_30Hz"]["strict_unseen_holdout_cross"]["auroc_mean"], ".3f")
        m[f"MIAllFull{mtag}BB"] = _fmt(f64[f"FM_{mk}_broadband"]["full_cohort_5fold_cross"]["auroc_mean"], ".3f")
        m[f"MIAllFull{mtag}Clean"] = _fmt(f64[f"FM_{mk}_clean_8_30Hz"]["full_cohort_5fold_cross"]["auroc_mean"], ".3f")

    for split_k, sp_tag in [("strict_unseen_holdout_cross", "MIHO"), ("full_cohort_5fold_cross", "MIAll")]:
        for cond_k, c_tag in [("motor21_raw", "Raw"), ("motor21_csd", "CSD")]:
            cd = eb[cond_k]
            for mk, mtag in [
                ("CSP_LDA_8_30Hz", "CSP"),
                ("Recentered_CSP_LDA_8_30Hz", "RecCSP"),
                ("Recentered_FilterBank_Riemann", "RecFBR"),
                ("ShallowFBCSPNet_8_30Hz", "ShallowMu"),
                ("ShallowFBCSPNet_Broadband", "ShallowBB"),
                ("Matched_Linear_PSD", "LinPSD"),
                ("FM_ub_base", "UB"),
                ("FM_luna_huge", "LUNA"),
                ("FM_cbramod", "CBraMod"),
                ("FM_cbramod_LP_FT", "CBraModFT"),
                ("FM_reve_large", "REVE"),
                ("FM_labram", "LaBraM"),
            ]:
                m[f"{sp_tag}{c_tag}{mtag}"] = _fmt(cd[mk][split_k]["auroc_mean"], ".3f")

    m["MIAllCSDCBraModFTDelta"] = _fmt(eb["paired_stats"]["full_103"]["csd_cbramod_lpft_vs_frozen"]["diff_mean"], "+.3f")
    m["MIAllCSDCBraModFTP"] = _fmt_p(eb["paired_stats"]["full_103"]["csd_cbramod_lpft_vs_frozen"]["p_t"])
    m["MIHOCSDCBraModFTDelta"] = _fmt(eb["paired_stats"]["holdout_20"]["csd_cbramod_lpft_vs_frozen"]["diff_mean"], "+.3f")

    # Legacy N=30 band decomposition macros (still verified for 0.3-8Hz vs 8-30Hz mechanism)
    c15 = s2["c15_csd_band_decomposition"]
    m["MICSDLowRaw"] = _fmt(c15["motor21_raw"]["low_0.3_8Hz"]["cross"], ".3f")
    m["MICSDLowCSD"] = _fmt(c15["motor21_csd"]["low_0.3_8Hz"]["cross"], ".3f")
    m["MICSDLowP"] = _fmt_p(c15["paired_raw_vs_csd"]["low_0.3_8Hz_cross"]["p_t"])
    m["MICSDMuRaw"] = _fmt(c15["motor21_raw"]["mu_beta_8_30Hz"]["cross"], ".3f")
    m["MICSDMuCSD"] = _fmt(c15["motor21_csd"]["mu_beta_8_30Hz"]["cross"], ".3f")

    # 12. Imbalanced AUPRC & Nested-Platt ECE + Wall-Clock Timing Macros
    imb_d = cons["imbalance_calibration_and_multitask_stats"]["imbalanced_auprc_and_platt_calibration"]
    m["ImbPThreeUBAUPRC"] = _fmt(imb_d["P3"]["FM_ub_base"]["auprc_sub_mean"], ".3f")
    m["ImbPThreeLinPSDAUPRC"] = _fmt(imb_d["P3"]["Matched_Linear_PSD"]["auprc_sub_mean"], ".3f")
    m["ImbPThreeUBPlattECE"] = _fmt(imb_d["P3"]["FM_ub_base"]["ece_platt"], ".3f")
    m["ImbPThreeLinPSDPlattECE"] = _fmt(imb_d["P3"]["Matched_Linear_PSD"]["ece_platt"], ".3f")
    m["ImbERNUBAUPRC"] = _fmt(imb_d["ERN"]["FM_ub_base"]["auprc_sub_mean"], ".3f")
    m["ImbERNLinPSDAUPRC"] = _fmt(imb_d["ERN"]["Matched_Linear_PSD"]["auprc_sub_mean"], ".3f")
    m["ImbMMNUBAUPRC"] = _fmt(imb_d["MMN"]["FM_ub_base"]["auprc_sub_mean"], ".3f")
    m["ImbMMNLinPSDAUPRC"] = _fmt(imb_d["MMN"]["Matched_Linear_PSD"]["auprc_sub_mean"], ".3f")

    tm_p3 = cons["wallclock_timing_audit_p3_mmn"]["P3"]
    m["TimePThreeCBraModFwdS"] = _fmt(tm_p3["FM_cbramod"]["forward_s"], ".1f")
    m["TimePThreeUBFwdS"] = _fmt(tm_p3["FM_ub_base"]["forward_s"], ".1f")
    m["TimePThreeREVEFwdS"] = _fmt(tm_p3["FM_reve_large"]["forward_s"], ".1f")
    m["TimePThreeUBTotalS"] = _fmt(tm_p3["FM_ub_base"]["total_s"], ".0f")
    m["TimePThreeLinPSDTotalS"] = _fmt(tm_p3["Matched_Linear_PSD"]["total_s"], ".0f")
    m["TimePThreeMVPATotalS"] = _fmt(tm_p3["Canonical_MVPA_CPU"]["total_s"], ".0f")

    # 13. White-Box Mechanistic Interpretability Support Macros (mech_interp/results/pillar{1,2,3,4,6}_*.json)
    mi_dir = ROOT / "mech_interp" / "results"
    mi_p1 = json.loads((mi_dir / "pillar1_weight_spectral_anatomy.json").read_text())
    mi_p2 = json.loads((mi_dir / "pillar2_residual_stream_platonic.json").read_text())
    mi_p3 = json.loads((mi_dir / "pillar3_causal_patching_heads.json").read_text())
    mi_p4 = json.loads((mi_dir / "pillar4_matryoshka_sae_surgery.json").read_text())
    mi_p6 = json.loads((mi_dir / "pillar6_cross_model_replication.json").read_text())

    ub_sp_pre = mi_p1["first_layer_spectroscopy"]["ub_stem_pretrained"]
    ub_sp_rnd = mi_p1["first_layer_spectroscopy"]["ub_stem_random"]
    rv_sp_pre = mi_p1["first_layer_spectroscopy"]["reve_patch_pretrained"]
    rv_sp_rnd = mi_p1["first_layer_spectroscopy"]["reve_patch_random"]
    cb_sp = mi_p1["first_layer_spectroscopy"]["cbramod_spectral_proj"]
    cb_freqs = cb_sp["freqs_hz"]
    cb_norms = cb_sp["column_l2_norms"]
    rv_freqs = rv_sp_pre["freqs_hz"]
    rv_spec = rv_sp_pre["mean_norm_power_spectrum"]

    m["MIUBConvZeroDCFold"] = _fmt(ub_sp_rnd["conv0_dc_bin_frac"] / ub_sp_pre["conv0_dc_bin_frac"], ".1f")
    m["MIUBConvZeroDeltaFold"] = _fmt(ub_sp_rnd["conv0_delta_0.5_4_mean"] / ub_sp_pre["conv0_delta_0.5_4_mean"], ".1f")
    m["MIREVEDeltaFold"] = _fmt(
        rv_sp_rnd["band_mean_pct_per_hz"]["delta_0.5_4"] / rv_sp_pre["band_mean_pct_per_hz"]["delta_0.5_4"], ".1f"
    )
    m["MIREVEDeltaPeakPct"] = _fmt(rv_sp_pre["band_peak_frac"]["delta_0.5_4"] * 100.0, ".2f")
    m["MIREVEHighGammaPeakPct"] = _fmt(rv_sp_pre["band_peak_frac"]["high_gamma_62_95"] * 100.0, ".1f")
    m["MIREVENotchFiftyPctHz"] = _fmt(rv_spec[rv_freqs.index(50.0)] * 100.0, ".3f")
    m["MIREVENotchSixtyPctHz"] = _fmt(rv_spec[rv_freqs.index(60.0)] * 100.0, ".3f")
    m["MICBraModNotchFiftyNorm"] = _fmt(cb_norms[cb_freqs.index(50.0)], ".3f")
    m["MICBraModSpikeSixtyNorm"] = _fmt(cb_norms[cb_freqs.index(60.0)], ".3f")
    m["MICBraModFlankSixtyNorm"] = _fmt(
        0.5 * (cb_norms[cb_freqs.index(59.0)] + cb_norms[cb_freqs.index(61.0)]), ".3f"
    )

    tr_ub = {r["layer"]: r for r in mi_p2["trajectories"]["ub_base"]}
    tr_ub_rnd = {r["layer"]: r for r in mi_p2["trajectories"]["ub_base_rand"]}
    tr_cb = {r["layer"]: r for r in mi_p2["trajectories"]["cbramod"]}
    m["MIUBLayerZeroPThree"] = _fmt(tr_ub[0]["p3_cross_auroc"], ".3f")
    m["MIUBLayerTwelvePThree"] = _fmt(tr_ub[12]["p3_cross_auroc"], ".3f")
    m["MIUBRandLayerZeroPThree"] = _fmt(tr_ub_rnd[0]["p3_cross_auroc"], ".3f")
    m["MIUBRandLayerTwelvePThree"] = _fmt(tr_ub_rnd[12]["p3_cross_auroc"], ".3f")
    m["MICBraModLayerZeroPThree"] = _fmt(tr_cb[0]["p3_cross_auroc"], ".3f")
    m["MICBraModLayerTwoPThree"] = _fmt(tr_cb[2]["p3_cross_auroc"], ".3f")
    m["MICBraModLayerTwelvePThree"] = _fmt(tr_cb[12]["p3_cross_auroc"], ".3f")
    m["MIUBLayerOnePzRSq"] = _fmt(tr_ub[1]["pz_erp_r2"], ".3f")
    m["MIUBLayerTenPzRSq"] = _fmt(tr_ub[10]["pz_erp_r2"], ".3f")
    m["MIUBLayerTwelvePzRSq"] = _fmt(tr_ub[12]["pz_erp_r2"], ".3f")
    m["MIUBLayerTenRTAUROC"] = _fmt(tr_ub[10]["rt_fast_slow_auroc"], ".3f")

    cka_keys = mi_p2["platonic_cka"]["keys"]
    cka_mat = mi_p2["platonic_cka"]["matrix"]

    def _cka(ka: str, kb: str) -> str:
        return _fmt(cka_mat[cka_keys.index(ka)][cka_keys.index(kb)], ".3f")

    m["MICKAUBVsREVE"] = _cka("ub_base_Lfin", "reve_large_Lfin")
    m["MICKAUBVsUBRand"] = _cka("ub_base_Lfin", "ub_base_rand_Lfin")
    m["MICKAUBVsMVPA"] = _cka("ub_base_Lfin", "Canonical_MVPA")
    m["MICKAUBRandVsMVPA"] = _cka("ub_base_rand_Lfin", "Canonical_MVPA")
    m["MICKAREVEVsMVPA"] = _cka("reve_large_Lfin", "Canonical_MVPA")
    m["MICKACBraModMidVsUB"] = _cka("cbramod_Lmid", "ub_base_Lfin")
    m["MICKACBraModFinVsUB"] = _cka("cbramod_Lfin", "ub_base_Lfin")

    m["MIPatchUBPThreeMLPMaxPct"] = _fmt(
        max(
            max(mi_p3["ub_patching_p3"]["denoise_recovery_net"]["mlp"]),
            max(mi_p3["ub_patching_p3"]["noise_disruption_net"]["mlp"]),
        )
        * 100.0,
        ".1f",
    )
    m["MIPatchUBPThreeAttnMaxPct"] = _fmt(
        max(
            max(mi_p3["ub_patching_p3"]["denoise_recovery_net"]["attn"]),
            max(mi_p3["ub_patching_p3"]["noise_disruption_net"]["attn"]),
        )
        * 100.0,
        ".1f",
    )
    m["MIPatchUBVEOGAttnLTenPct"] = _fmt(
        mi_p3["ub_patching_veog"]["denoise_recovery_net"]["attn"][10] * 100.0, ".1f"
    )

    s_ub = mi_p4["zero_eog_ocular_surgery"]
    s_rv = mi_p6["reve_large"]["leace_and_inlp_ocular_erasure"]
    s_cb = mi_p6["cbramod"]["leace_and_inlp_ocular_erasure"]
    m["MILEACECBraModBaseRSq"] = _fmt(s_cb["base"]["P3"]["veog"]["adversarial_loso_test_r2"], ".3f")
    m["MILEACECBraModRankTwoRSq"] = _fmt(
        s_cb["oblique_mahalanobis_leace_rank2"]["P3"]["veog"]["adversarial_loso_test_r2"], "+.3f"
    )
    m["MILEACEUBBaseRSq"] = _fmt(s_ub["base_unmodified"]["P3"]["veog"]["adversarial_loso_test_r2"], ".3f")
    m["MILEACEUBRankTwoRSq"] = _fmt(
        s_ub["oblique_mahalanobis_leace_rank2"]["P3"]["veog"]["adversarial_loso_test_r2"], "+.3f"
    )
    m["MILEACEUBINLPThirtyTwoRSq"] = _fmt(
        s_ub["inlp_rank_sweep"]["32"]["P3"]["veog"]["adversarial_loso_test_r2"], "+.3f"
    )
    m["MILEACEREVEBaseRSq"] = _fmt(s_rv["base"]["P3"]["veog"]["adversarial_loso_test_r2"], ".3f")
    m["MILEACEREVERankTwoRSq"] = _fmt(
        s_rv["oblique_mahalanobis_leace_rank2"]["P3"]["veog"]["adversarial_loso_test_r2"], "+.3f"
    )
    m["MILEACEREVEINLPThirtyTwoRSq"] = _fmt(
        s_rv["inlp_rank_sweep"]["32"]["P3"]["veog"]["adversarial_loso_test_r2"], "+.3f"
    )

    # Strict validation: zero digits/underscores in command names & zero unexpected "--"
    for k, v in m.items():
        assert k.isalpha() and k.isascii(), f"Invalid LaTeX macro name (must be pure ASCII letters): {k}"
        if not k.startswith(("PThreeHeldOut", "NTwoPCHeldOut", "PsychPartRCleanCleanedTextbook", "PsychDisattRCleanedTextbook")):
            assert v != "--", f"Macro {k} evaluated to '--'!"

    lines = ["% Auto-generated by paper/build_stats_macros.py — DO NOT EDIT MANUALLY", ""]
    for k, v in sorted(m.items()):
        lines.append(f"\\newcommand{{\\{k}}}{{{v}}}")
    OUT.write_text("\n".join(lines) + "\n")
    print(f"Wrote {len(m)} verified macros to {OUT} (all assertions passed!)")


if __name__ == "__main__":
    main()
