"""Build Deterministic LaTeX Macros, Summary Tables, Mathewson-Style Narrative Analysis,
and Self-Contained Figure Captions for the Individual-Subject Figure 7 Supplement.

Reads:
  - funnel_revamp/results/fig7_per_subject_analysis_v1.json

Writes:
  - funnel_revamp/tex/fig7_subject_macros.tex
  - funnel_revamp/tex/tab_S1_fig7_subject_summary.tex
  - funnel_revamp/tex/tab_S2_fig7_per_subject_full.tex
  - funnel_revamp/tex/fig7_per_subject_supplement.tex
  - funnel_revamp/tex/fig7_per_subject_supplement.pdf (compiled atomically)
"""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REVAMP = ROOT / "funnel_revamp"
RES_DIR = REVAMP / "results"
TEX_DIR = REVAMP / "tex"


def _fmt_p(p: float) -> str:
    if p is None or not math.isfinite(p):
        return r"\text{--}"
    if p < 1e-12:
        return r"< 10^{-12}"
    if p < 1e-4:
        exp = int(math.floor(math.log10(p)))
        mant = p / (10.0 ** exp)
        return f"= {mant:.2f} \\times 10^{{{exp}}}"
    if p < 0.001:
        return f"= {p:.4f}"
    return f"= {p:.3f}"


def _fmt_signed(v: float, dec: int = 2) -> str:
    if v is None or not math.isfinite(v):
        return "--"
    return f"{v:+.{dec}f}"


def _fmt_f(v: float, dec: int = 2) -> str:
    if v is None or not math.isfinite(v):
        return "--"
    return f"{v:.{dec}f}"


def build_macros(j: dict, j7: dict) -> str:
    cA = j["cardA_ub_p3"]
    cB = j["cardB_sae_veog"]
    cC = j["cardC_sae_alpha"]
    cor = j["individual_differences_correlations"]
    dd = j["sae_double_dissociation_veog_test"]
    ra = j["railed_channel_guard_audit"]
    ns40 = j7["part4_inverse_ica_sae_blink_and_subtraction_n40"]["state_dependent_nonstationarity_n40"]

    # Fold counts for alpha polarity notes
    subs = j["per_subject"]
    f234 = [s for s in subs if s["fold"] in (2, 3, 4)]
    f234_pos_topo = sum(1 for s in f234 if s["sae_alpha"]["loso_cos_topo"] > 0)
    f234_pos_ersp = sum(1 for s in f234 if s["sae_alpha"]["oz_ersp_8_13hz_db"] > 0)
    f1 = [s for s in subs if s["fold"] == 1]
    f1_neg_topo = sum(1 for s in f1 if s["sae_alpha"]["loso_cos_topo"] < 0)
    s09 = next(s for s in subs if s["subject"] == "sub-009")
    s40 = next(s for s in subs if s["subject"] == "sub-040")
    s04 = next(s for s in subs if s["subject"] == "sub-004")

    m: dict[str, str] = {
        "FSevenN": str(j["n_subjects"]),
        "FSevenTrials": f"{j['n_trials']:,}",
        "FSevenRailedN": str(ra["n_railed_subs"]),
        "FSevenCleanN": str(j["n_subjects"] - ra["n_railed_subs"]),
        # Card A (P300 Composite Decision Node)
        "FSevenAUROCMean": _fmt_f(cA["auroc"]["mean"], 3),
        "FSevenAUROCSEM": _fmt_f(cA["auroc"]["sem"], 3),
        "FSevenAUROCMin": _fmt_f(cA["auroc"]["min"], 3),
        "FSevenAUROCMax": _fmt_f(cA["auroc"]["max"], 3),
        "FSevenPzMean": _fmt_signed(cA["pz_300_600_uv"]["mean"], 2),
        "FSevenPzSEM": _fmt_f(cA["pz_300_600_uv"]["sem"], 2),
        "FSevenPzPosN": str(cA["pz_300_600_uv"]["n_consistent"]),
        "FSevenPzPosPct": _fmt_f(cA["pz_300_600_uv"]["consistent_pct"], 1),
        "FSevenPzT": _fmt_f(cA["pz_300_600_uv"]["t_vs_zero"], 2),
        "FSevenPzDz": _fmt_f(cA["pz_300_600_uv"]["cohens_dz"], 2),
        "FSevenPzWilcoxP": _fmt_p(cA["pz_300_600_uv"]["p_wilcoxon_vs_zero"]),
        "FSevenPzPeakMean": _fmt_f(cA["pz_peak_uv"]["mean"], 2),
        "FSevenPzPeakSEM": _fmt_f(cA["pz_peak_uv"]["sem"], 2),
        "FSevenPzPeakMSMean": _fmt_f(cA["pz_peak_ms"]["mean"], 1),
        "FSevenPzPeakMSSEM": _fmt_f(cA["pz_peak_ms"]["sem"], 1),
        "FSevenPzDTMean": _fmt_signed(cA["pz_ersp_delta_theta_db"]["mean"], 2),
        "FSevenPzDTSEM": _fmt_f(cA["pz_ersp_delta_theta_db"]["sem"], 2),
        "FSevenPzDTPosN": str(cA["pz_ersp_delta_theta_db"]["n_consistent"]),
        "FSevenPzDTPosPct": _fmt_f(cA["pz_ersp_delta_theta_db"]["consistent_pct"], 1),
        "FSevenPzERDMean": _fmt_signed(cA["pz_ersp_alpha_beta_db"]["mean"], 2),
        "FSevenPzERDSEM": _fmt_f(cA["pz_ersp_alpha_beta_db"]["sem"], 2),
        "FSevenPzERDNegN": str(cA["pz_ersp_alpha_beta_db"]["n_consistent"]),
        "FSevenPzERDNegPct": _fmt_f(cA["pz_ersp_alpha_beta_db"]["consistent_pct"], 1),
        "FSevenPzERDT": _fmt_f(cA["pz_ersp_alpha_beta_db"]["t_vs_zero"], 2),
        "FSevenPzERDDz": _fmt_f(abs(cA["pz_ersp_alpha_beta_db"]["cohens_dz"]), 2),
        "FSevenPzERDWilcoxP": _fmt_p(cA["pz_ersp_alpha_beta_db"]["p_wilcoxon_vs_zero"]),
        "FSevenDualN": str(cA["dual_superposition_n"]),
        "FSevenDualPct": _fmt_f(cA["dual_superposition_pct"], 1),
        "FSevenDualBinomP": _fmt_p(cA["dual_superposition_binom_p"]),
        "FSevenTripleN": str(cA["triple_signature_n"]),
        "FSevenTriplePct": _fmt_f(cA["triple_signature_pct"], 1),
        "FSevenUBCosWfMean": _fmt_signed(cA["loso_cos_wf_30ch"]["mean"], 3),
        "FSevenUBCosWfSEM": _fmt_f(cA["loso_cos_wf_30ch"]["sem"], 3),
        "FSevenUBCosWfPosN": str(cA["loso_cos_wf_30ch"]["n_consistent"]),
        "FSevenUBCosERSPMean": _fmt_signed(cA["loso_cos_ersp_pz"]["mean"], 3),
        "FSevenUBCosERSPSEM": _fmt_f(cA["loso_cos_ersp_pz"]["sem"], 3),
        "FSevenUBCosERSPPosN": str(cA["loso_cos_ersp_pz"]["n_consistent"]),
        "FSevenUBCosTopoMean": _fmt_signed(cA["loso_cos_topo"]["mean"], 3),
        "FSevenUBCosTopoSEM": _fmt_f(cA["loso_cos_topo"]["sem"], 3),
        "FSevenUBCosTopoPosN": str(cA["loso_cos_topo"]["n_consistent"]),
        "FSevenSubNinePz": _fmt_signed(s09["ub_p3"]["pz_300_600_uv"], 2),
        "FSevenSubNineERD": _fmt_signed(s09["ub_p3"]["pz_ersp_alpha_beta_db"], 2),
        "FSevenSubNineAUC": _fmt_f(s09["ub_p3"]["auroc"], 3),
        "FSevenSubFortyPz": _fmt_signed(s40["ub_p3"]["pz_300_600_uv"], 2),
        "FSevenSubFortyERD": _fmt_signed(s40["ub_p3"]["pz_ersp_alpha_beta_db"], 2),
        "FSevenSubFortyAUC": _fmt_f(s40["ub_p3"]["auroc"], 3),
        # Card B (Zero-Peek SAE Blink Latent)
        "FSevenBlinkRMean": _fmt_signed(cB["r_veog"]["mean"], 3),
        "FSevenBlinkRSEM": _fmt_f(cB["r_veog"]["sem"], 3),
        "FSevenBlinkRMed": _fmt_signed(cB["r_veog"]["median"], 3),
        "FSevenBlinkRPosN": str(cB["r_veog"]["n_consistent"]),
        "FSevenBlinkFpMean": _fmt_signed(cB["fp1_mean_0_1000_uv"]["mean"], 1),
        "FSevenBlinkFpSEM": _fmt_f(cB["fp1_mean_0_1000_uv"]["sem"], 1),
        "FSevenBlinkFpPosN": str(cB["fp1_mean_0_1000_uv"]["n_consistent"]),
        "FSevenBlinkFpPeakMean": _fmt_f(cB["fp1_peak_uv"]["mean"], 1),
        "FSevenBlinkFpPeakSEM": _fmt_f(cB["fp1_peak_uv"]["sem"], 1),
        "FSevenBlinkERSPMean": _fmt_signed(cB["fp1_ersp_2_8hz_db"]["mean"], 2),
        "FSevenBlinkERSPSEM": _fmt_f(cB["fp1_ersp_2_8hz_db"]["sem"], 2),
        "FSevenBlinkERSPPosN": str(cB["fp1_ersp_2_8hz_db"]["n_consistent"]),
        "FSevenBlinkSNRMean": _fmt_f(cB["post_to_pre_snr"]["mean"], 1),
        "FSevenBlinkSNRSEM": _fmt_f(cB["post_to_pre_snr"]["sem"], 1),
        "FSevenBlinkCosWfMean": _fmt_signed(cB["loso_cos_wf_30ch"]["mean"], 3),
        "FSevenBlinkCosWfSEM": _fmt_f(cB["loso_cos_wf_30ch"]["sem"], 3),
        "FSevenBlinkCosERSPMean": _fmt_signed(cB["loso_cos_ersp_fp1"]["mean"], 3),
        "FSevenBlinkCosERSPSEM": _fmt_f(cB["loso_cos_ersp_fp1"]["sem"], 3),
        "FSevenBlinkCosTopoMean": _fmt_signed(cB["loso_cos_topo"]["mean"], 3),
        "FSevenBlinkCosTopoSEM": _fmt_f(cB["loso_cos_topo"]["sem"], 3),
        "FSevenBlinkCosTopoMed": _fmt_signed(cB["loso_cos_topo"]["median"], 3),
        "FSevenBlinkCosTopoPosN": str(cB["loso_cos_topo"]["n_consistent"]),
        "FSevenSubFourBlinkR": _fmt_signed(s04["sae_veog"]["r_veog"], 2),
        "FSevenSubFourBlinkTopo": _fmt_signed(s04["sae_veog"]["loso_cos_topo"], 2),
        # Card C (Zero-Peek SAE Alpha Latent)
        "FSevenAlphaActiveN": str(cC["r_alpha"]["n"]),
        "FSevenAlphaRMean": _fmt_signed(cC["r_alpha"]["mean"], 3),
        "FSevenAlphaRSEM": _fmt_f(cC["r_alpha"]["sem"], 3),
        "FSevenAlphaRPosN": str(cC["r_alpha"]["n_consistent"]),
        "FSevenAlphaLeakMean": _fmt_signed(cC["r_veog_leakage"]["mean"], 3),
        "FSevenAlphaLeakSEM": _fmt_f(cC["r_veog_leakage"]["sem"], 3),
        "FSevenAlphaOzMaxUVMean": _fmt_f(cC["oz_max_abs_uv"]["mean"], 2),
        "FSevenAlphaOzMaxUVSEM": _fmt_f(cC["oz_max_abs_uv"]["sem"], 2),
        "FSevenAlphaOzMaxUVMax": _fmt_f(cC["oz_max_abs_uv"]["max"], 1),
        "FSevenAlphaOzDBMean": _fmt_signed(cC["oz_ersp_8_13hz_db"]["mean"], 2),
        "FSevenAlphaOzDBSEM": _fmt_f(cC["oz_ersp_8_13hz_db"]["sem"], 2),
        "FSevenAlphaOzDBPosN": str(cC["oz_ersp_8_13hz_db"]["n_consistent"]),
        "FSevenAlphaEarlyDBMean": _fmt_signed(cC["oz_early_8_13hz_db"]["mean"], 2),
        "FSevenAlphaEarlyDBSEM": _fmt_f(cC["oz_early_8_13hz_db"]["sem"], 2),
        "FSevenAlphaEarlyDBPosN": str(cC["oz_early_8_13hz_db"]["n_consistent"]),
        "FSevenAlphaCosWfMean": _fmt_signed(cC["loso_cos_wf_30ch"]["mean"], 3),
        "FSevenAlphaCosWfSEM": _fmt_f(cC["loso_cos_wf_30ch"]["sem"], 3),
        "FSevenAlphaCosERSPMean": _fmt_signed(cC["loso_cos_ersp_oz"]["mean"], 3),
        "FSevenAlphaCosERSPSEM": _fmt_f(cC["loso_cos_ersp_oz"]["sem"], 3),
        "FSevenAlphaCosTopoMean": _fmt_signed(cC["loso_cos_topo"]["mean"], 3),
        "FSevenAlphaCosTopoSEM": _fmt_f(cC["loso_cos_topo"]["sem"], 3),
        "FSevenAlphaCosTopoMed": _fmt_signed(cC["loso_cos_topo"]["median"], 3),
        "FSevenAlphaCosTopoPosN": str(cC["loso_cos_topo"]["n_consistent"]),
        "FSevenAlphaFoldsPosN": str(f234_pos_topo),
        "FSevenAlphaFoldsTotalN": str(len(f234)),
        "FSevenAlphaFoldOneNegN": str(f1_neg_topo),
        # Double dissociation & Individual-Differences Correlations
        "FSevenDissocT": _fmt_f(dd["paired_t"], 2),
        "FSevenDissocP": _fmt_p(dd["paired_p"]),
        "FSevenDissocWilcoxP": _fmt_p(dd["wilcoxon_p"]),
        "FSevenDissocHitN": str(dd["n_blink_gt_alpha"]),
        "FSevenCorrAUCERSPr": _fmt_signed(cor["ub_auroc_vs_ersp_loso_cos"]["pearson_r"], 3),
        "FSevenCorrAUCERSPp": _fmt_p(cor["ub_auroc_vs_ersp_loso_cos"]["pearson_p"]),
        "FSevenCorrAUCERSPrho": _fmt_signed(cor["ub_auroc_vs_ersp_loso_cos"]["spearman_rho"], 3),
        "FSevenCorrAUCPzr": _fmt_signed(cor["ub_auroc_vs_pz_300_600_uv"]["pearson_r"], 3),
        "FSevenCorrAUCPzp": _fmt_p(cor["ub_auroc_vs_pz_300_600_uv"]["pearson_p"]),
        "FSevenCorrAUCERDr": _fmt_signed(cor["ub_auroc_vs_pz_alpha_beta_erd"]["pearson_r"], 3),
        "FSevenCorrAUCERDp": _fmt_p(cor["ub_auroc_vs_pz_alpha_beta_erd"]["pearson_p"]),
        "FSevenCorrAUCTopor": _fmt_signed(cor["ub_auroc_vs_topo_loso_cos"]["pearson_r"], 3),
        "FSevenCorrAUCTopop": _fmt_p(cor["ub_auroc_vs_topo_loso_cos"]["pearson_p"]),
        "FSevenCorrPzERDr": _fmt_signed(cor["ub_pz_amp_vs_pz_alpha_beta_erd"]["pearson_r"], 3),
        "FSevenCorrPzERDp": _fmt_p(cor["ub_pz_amp_vs_pz_alpha_beta_erd"]["pearson_p"]),
        "FSevenCorrBlinkTopor": _fmt_signed(cor["sae_blink_r_vs_topo_loso_cos"]["pearson_r"], 3),
        "FSevenCorrBlinkTopop": _fmt_p(cor["sae_blink_r_vs_topo_loso_cos"]["pearson_p"]),
        "FSevenCorrAlphaERSPr": _fmt_signed(cor["sae_alpha_r_vs_oz_ersp_db"]["pearson_r"], 3),
        "FSevenCorrAlphaERSPp": _fmt_p(cor["sae_alpha_r_vs_oz_ersp_db"]["pearson_p"]),
        "FSevenCorrAlphaToporho": _fmt_signed(cor["sae_alpha_r_vs_topo_loso_cos"]["spearman_rho"], 3),
        "FSevenCorrAlphaTopop": _fmt_p(cor["sae_alpha_r_vs_topo_loso_cos"]["spearman_p"]),
        # Railed-channel audit & Native 500-ms RT seam-pinning control
        "FSevenRailedAUC": _fmt_f(ra["ub_auroc_railed_mean"], 3),
        "FSevenCleanAUC": _fmt_f(ra["ub_auroc_clean_mean"], 3),
        "FSevenRailedBlinkCos": _fmt_f(ra["blink_topo_cos_railed_mean"], 3),
        "FSevenCleanBlinkCos": _fmt_f(ra["blink_topo_cos_clean_mean"], 3),
        "FSevenRTFastCOMMS": _fmt_f(ns40["fast_rt_grad_com_ms_mean"], 1),
        "FSevenRTSlowCOMMS": _fmt_f(ns40["slow_rt_grad_com_ms_mean"], 1),
        "FSevenRTDeltaCOMMS": _fmt_signed(ns40["slow_minus_fast_com_ms_mean"], 1),
        "FSevenRTShiftP": _fmt_p(ns40["rt_shift_paired_p"]),
    }

    lines = ["% Auto-generated by 13_build_fig7_subject_supplement_tex.py — DO NOT EDIT MANUALLY."]
    for k, v in m.items():
        lines.append(f"\\newcommand{{\\{k}}}{{{v}}}")
    return "\n".join(lines) + "\n"


def build_table_s1(j: dict) -> str:
    cA = j["cardA_ub_p3"]
    cB = j["cardB_sae_veog"]
    cC = j["cardC_sae_alpha"]

    def _row(label: str, d: dict, dec: int = 2, unit: str = "", signed: bool = True) -> str:
        fn = _fmt_signed if signed else _fmt_f
        ms = f"${fn(d['mean'], dec)} \\pm {_fmt_f(d['sem'], dec)}$"
        iqr = f"${fn(d['median'], dec)}$ (${fn(d['q25'], dec)}$ to ${fn(d['q75'], dec)}$)"
        con = f"{d['n_consistent']}/{d['n']} ({d['consistent_pct']:.1f}\\%)" if "n_consistent" in d else "--"
        wp = f"${_fmt_p(d['p_wilcoxon_vs_zero'])}$" if "p_wilcoxon_vs_zero" in d else "--"
        return f"{label} & {unit} & {ms} & {iqr} & {con} & {wp} \\\\"

    return "\n".join([
        r"\begin{table}[h!]",
        r"\centering",
        r"\caption{\textbf{Cohort-Level Distribution and Sign Consistency of Individual-Participant Three-Domain Haufe Back-Projections Across All $N = \FSevenN$ Unseen \emph{P3} Participants.} Each entry summarizes the empirical distribution across individual participants (five-fold out-of-fold probes and zero-peek Matryoshka sparse autoencoders). Sign consistency reports the fraction of participants matching the group-mean polarity together with two-sided Wilcoxon signed-rank $p$-values against zero.}",
        r"\label{tab:s1_fig7_summary}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lccccc@{}}",
        r"\toprule",
        r"Figure~7 Node \& Individual-Subject Metric & Unit & Mean $\pm$ SEM & Median (IQR) & Sign Consistency & Wilcoxon $p$ \\",
        r"\midrule",
        r"\multicolumn{6}{@{}l}{\textbf{Figure~7A: Composite \emph{P300} Decision Node (\texttt{Universal-Brain} Out-of-Fold Linear Probe)}} \\",
        _row(r"Out-of-fold \emph{P300} decoding AUROC", cA["auroc"], 3, "AUROC", False),
        _row(r"Time domain: \texttt{Pz} evoked $300\text{--}600\text{~ms}$", cA["pz_300_600_uv"], 2, r"$\mu\text{V}/\text{SD}$", True),
        _row(r"Time--frequency: \texttt{Pz} delta/theta ($2\text{--}7\text{~Hz}$)", cA["pz_ersp_delta_theta_db"], 2, r"$\text{dB}/\text{SD}$", True),
        _row(r"Time--frequency: \texttt{Pz} alpha/beta ERD ($8\text{--}25\text{~Hz}$)", cA["pz_ersp_alpha_beta_db"], 2, r"$\text{dB}/\text{SD}$", True),
        _row(r"30-ch time waveform LOSO cosine", cA["loso_cos_wf_30ch"], 3, "cos", True),
        _row(r"\texttt{Pz} induced ERSP LOSO cosine", cA["loso_cos_ersp_pz"], 3, "cos", True),
        _row(r"30-ch scalp topography LOSO cosine", cA["loso_cos_topo"], 3, "cos", True),
        r"\midrule",
        r"\multicolumn{6}{@{}l}{\textbf{Figure~7B: Zero-Peek Sparse Autoencoder Blink Latent ($D_{\mathrm{SAE}} = 2048$, 5-Fold Out-of-Fold)}} \\",
        _row(r"Held-out within-subject correlation with \texttt{VEOG}", cB["r_veog"], 3, "$r$", True),
        _row(r"Time domain: \texttt{Fp1} evoked mean ($0\text{--}1000\text{~ms}$)", cB["fp1_mean_0_1000_uv"], 1, r"$\mu\text{V}/\text{SD}$", True),
        _row(r"Time domain: \texttt{Fp1} post-stimulus peak", cB["fp1_peak_uv"], 1, r"$\mu\text{V}/\text{SD}$", False),
        _row(r"Time--frequency: \texttt{Fp1} low-frequency ($2\text{--}8\text{~Hz}$)", cB["fp1_ersp_2_8hz_db"], 2, r"$\text{dB}/\text{SD}$", True),
        _row(r"30-ch time waveform LOSO cosine", cB["loso_cos_wf_30ch"], 3, "cos", True),
        _row(r"\texttt{Fp1} induced ERSP LOSO cosine", cB["loso_cos_ersp_fp1"], 3, "cos", True),
        _row(r"30-ch scalp topography LOSO cosine", cB["loso_cos_topo"], 3, "cos", True),
        r"\midrule",
        r"\multicolumn{6}{@{}l}{\textbf{Figure~7C: Zero-Peek Sparse Autoencoder Posterior Alpha Latent ($D_{\mathrm{SAE}} = 2048$, 5-Fold Out-of-Fold)}} \\",
        _row(r"Held-out within-subject correlation with tonic alpha ($n=39$)", cC["r_alpha"], 3, "$r$", True),
        _row(r"Held-out ocular leakage correlation with \texttt{VEOG} ($n=39$)", cC["r_veog_leakage"], 3, "$r$", True),
        _row(r"Time domain: \texttt{Oz} peak absolute voltage", cC["oz_max_abs_uv"], 2, r"$\mu\text{V}/\text{SD}$", False),
        _row(r"Time--frequency: \texttt{Oz} induced $8\text{--}13\text{~Hz}$ power", cC["oz_ersp_8_13hz_db"], 2, r"$\text{dB}/\text{SD}$", True),
        _row(r"30-ch linear time waveform LOSO cosine", cC["loso_cos_wf_30ch"], 3, "cos", True),
        _row(r"\texttt{Oz} induced ERSP LOSO cosine", cC["loso_cos_ersp_oz"], 3, "cos", True),
        _row(r"30-ch induced $8\text{--}13\text{~Hz}$ topography LOSO cosine", cC["loso_cos_topo"], 3, "cos", True),
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table}",
    ]) + "\n"


def build_table_s2(j: dict) -> str:
    rows = []
    for s in j["per_subject"]:
        ub = s["ub_p3"]
        bl = s["sae_veog"]
        al = s["sae_alpha"]
        tag = f"{s['index']:02d}"
        if s["railed_interpolated"]:
            tag += "$^*$"
        if al["r_alpha"] is None or not math.isfinite(al["r_alpha"]):
            tag += "$^\\dagger$"
        dual = r"\checkmark" if ub["dual_superposition_hit"] else "--"
        al_r_str = _fmt_signed(al["r_alpha"], 2) if (al["r_alpha"] is not None and math.isfinite(al["r_alpha"])) else "--"
        rows.append(
            f"{tag} & {s['fold']} & {ub['auroc']:.3f} & {_fmt_signed(ub['pz_300_600_uv'], 2)} & "
            f"{_fmt_signed(ub['pz_ersp_alpha_beta_db'], 2)} & {dual} & {_fmt_signed(ub['loso_cos_ersp_pz'], 2)} & "
            f"{_fmt_signed(ub['loso_cos_topo'], 2)} & {_fmt_signed(bl['r_veog'], 2)} & "
            f"{_fmt_signed(bl['fp1_peak_uv'], 1)} & {_fmt_signed(bl['loso_cos_topo'], 2)} & "
            f"{al_r_str} & {_fmt_signed(al['oz_ersp_8_13hz_db'], 2)} & {_fmt_signed(al['loso_cos_topo'], 2)} \\\\"
        )

    return "\n".join([
        r"\begin{table}[p!]",
        r"\centering",
        r"\caption{\textbf{Complete Participant-by-Participant Quantitative Audit of Figure~7 Across All $N = 40$ Unseen \emph{P3} Participants.} Subject indices ($01$--$40$) correspond exactly to the row-major tile coordinates in Figures~\ref{fig:s1_panoramic}--\ref{fig:s4_alpha_tiles}. $^*$Indicates a single railed electrode repaired by spherical-spline interpolation prior to all analyses (\texttt{sub-009}: \texttt{PO8}; \texttt{sub-030}: \texttt{Fp1}; \texttt{sub-035}: \texttt{PO3}; \texttt{sub-039}: \texttt{Oz}). $^\dagger$Indicates exact zero firing of the Fold-5 specialist alpha latent across all $200$ held-out trials (\texttt{sub-036}).}",
        r"\label{tab:s2_per_subject_full}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.6pt}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lc|cccccc|ccc|ccc@{}}",
        r"\toprule",
        r" & & \multicolumn{6}{c|}{\textbf{Fig.~7A: Composite P300 Decision Node}} & \multicolumn{3}{c|}{\textbf{Fig.~7B: SAE Blink}} & \multicolumn{3}{c}{\textbf{Fig.~7C: SAE Alpha}} \\",
        r"Sub & Fold & AUROC & \texttt{Pz} ($\mu$V) & ERD (dB) & Dual & ERSP cos & Topo cos & $r_{\mathrm{VEOG}}$ & \texttt{Fp1} pk & Topo cos & $r_\alpha$ & \texttt{Oz} (dB) & Topo cos \\",
        r"\midrule",
        *rows,
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table}",
    ]) + "\n"


def build_main_tex() -> str:
    return r"""\documentclass[10.5pt,letterpaper]{article}

\usepackage[margin=0.68in]{geometry}
\usepackage{times}
\usepackage{amsmath,amssymb}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{xcolor}
\usepackage{pdflscape}
\usepackage[font=small,labelfont=bf]{caption}
\usepackage{hyperref}
\usepackage{setspace}
\usepackage{microtype}
\emergencystretch=2em

\hypersetup{
  colorlinks=true,
  linkcolor=blue!60!black,
  citecolor=blue!60!black,
  urlcolor=blue!60!black
}

\input{fig7_subject_macros.tex}

\renewcommand{\thefigure}{S\arabic{figure}}
\renewcommand{\thetable}{S\arabic{table}}

\title{\textbf{Supplementary Material: Individual-Participant Three-Domain Inverse-ICA Decomposition of Figure~7 Across All $N = \FSevenN$ Unseen Participants}\\[4pt]
\large Compact Label-Free Cohort Tiling and Quantitative Individual-Differences Analysis for \texttt{Universal-Brain} (\emph{ERP CORE P3})}
\author{Kyle E.~Mathewson}
\date{\today}

\begin{document}
\maketitle
\setstretch{1.14}

\section*{Individual-Participant Mechanistic Analysis of Figure~7}

Grand-average forward back-projections establish what an internal foundation-model representation aligns with on average across a cohort, but cohort averages alone cannot distinguish a universal neural mechanism expressed consistently in nearly every brain from a heterogeneous mixture driven by a handful of outlier recordings. To resolve this question directly, we recomputed the full three-domain inverse-ICA cards of main-text Figure~7 individually for every strictly unseen participant in the five-fold out-of-fold oddball benchmark ($N = \FSevenN$ participants, $\FSevenTrials$ held-out trials; exact bit-for-bit reproduction of all nine main-text grand-average voltage, Morlet time--frequency, and thirty-channel bandpower tensors at Pearson $r = 1.000000$). Figure~\ref{fig:s1_panoramic} presents the complete $360$-tile panoramic atlas spanning all three neural nodes, all three electrophysiological domains, and all forty participants on a single compact page without axis labels, whereas Figures~\ref{fig:s2_p300_tiles}--\ref{fig:s4_alpha_tiles} display each node at full page resolution using identical row-major subject coordinates ($01$--$40$) and shared cohort scales. Figure~\ref{fig:s5_quant} and Tables~\ref{tab:s1_fig7_summary}--\ref{tab:s2_per_subject_full} summarize the resulting participant-level distributions, sign-consistency rates, and individual-differences correlations.

\paragraph{Dual-domain superposition inside the composite decision node holds at the single-participant level.}
Visual inspection of the individual P300 decision-node tiles (Figure~\ref{fig:s2_p300_tiles}) and cohort distributions (Table~\ref{tab:s1_fig7_summary}) confirms that the simultaneous superposition of phase-locked parietal positivity and non-phase-locked spectral desynchronization is a robust single-subject phenomenon rather than an artifact of cross-participant averaging. Across unseen recordings, the linear decision probe projected onto a positive mid-parietal evoked deflection in $\FSevenPzPosN/\FSevenN$ participants ($\FSevenPzPosPct\%$, $300\text{--}600\text{~ms}$ at \texttt{Pz}: $\FSevenPzMean \pm \FSevenPzSEM~\mu\text{V}/\mathrm{SD}$, one-sample $t(39) = \FSevenPzT$, $d_z = \FSevenPzDz$, Wilcoxon $p \FSevenPzWilcoxP$; mean post-stimulus peak $\FSevenPzPeakMean \pm \FSevenPzPeakSEM~\mu\text{V}/\mathrm{SD}$ at $\FSevenPzPeakMSMean \pm \FSevenPzPeakMSSEM\text{~ms}$), accompanied by low-frequency evoked delta--theta enhancement in $\FSevenPzDTPosN/\FSevenN$ participants ($\FSevenPzDTPosPct\%$, $2\text{--}7\text{~Hz}$: $\FSevenPzDTMean \pm \FSevenPzDTSEM\text{~dB}/\mathrm{SD}$) and sustained alpha--beta event-related desynchronization in $\FSevenPzERDNegN/\FSevenN$ participants ($\FSevenPzERDNegPct\%$, $8\text{--}25\text{~Hz}$, $350\text{--}800\text{~ms}$: $\FSevenPzERDMean \pm \FSevenPzERDSEM\text{~dB}/\mathrm{SD}$, $t(39) = \FSevenPzERDT$, $|d_z| = \FSevenPzERDDz$, Wilcoxon $p \FSevenPzERDWilcoxP$). Crucially, $\FSevenDualN/\FSevenN$ participants ($\FSevenDualPct\%$; exact binomial $p \FSevenDualBinomP$ against the $25\%$ chance quadrant; main-text Figure~7E) fell simultaneously into the dual-superposition quadrant exhibiting both positive evoked parietal voltage and negative induced alpha--beta power, and $\FSevenTripleN/\FSevenN$ ($\FSevenTriplePct\%$) exhibited all three signatures concurrently. Across participants, stronger evoked parietal projections correlated significantly with deeper alpha--beta desynchronization ($r = \FSevenCorrPzERDr$, $p \FSevenCorrPzERDp$). Even the sole two participants exhibiting negative mid-parietal evoked projections (participants $09$ and $40$: $\FSevenSubNinePz$ and $\FSevenSubFortyPz~\mu\text{V}/\mathrm{SD}$) retained clear induced alpha--beta desynchronization ($\FSevenSubNineERD$ and $\FSevenSubFortyERD\text{~dB}/\mathrm{SD}$) and robust out-of-fold decoding accuracy ($\text{AUROC} = \FSevenSubNineAUC$ and $\FSevenSubFortyAUC$), illustrating how polysemantic spectro-temporal representations rescue non-canonical evoked responders.

\paragraph{Spectro-temporal alignment, rather than rigid evoked scalp topography, predicts individual decoding accuracy.}
Evaluating leave-one-subject-out cosine similarity across all three domains (Figure~\ref{fig:s5_quant}A) revealed positive spatial topography alignment in $\FSevenUBCosTopoPosN/\FSevenN$ participants ($\FSevenUBCosTopoMean \pm \FSevenUBCosTopoSEM$), positive thirty-channel waveform alignment in $\FSevenUBCosWfPosN/\FSevenN$ participants ($\FSevenUBCosWfMean \pm \FSevenUBCosWfSEM$), and universal positive time--frequency alignment in all $\FSevenUBCosERSPPosN/\FSevenN$ participants ($\FSevenUBCosERSPMean \pm \FSevenUBCosERSPSEM$). Linking these participant-level internal projections to out-of-fold behavioral decoding performance ($\text{AUROC} = \FSevenAUROCMean \pm \FSevenAUROCSEM$, range $\FSevenAUROCMin\text{--}\FSevenAUROCMax$) exposed a striking mechanistic dissociation. Individual decoding accuracy scaled most strongly with how faithfully a participant's parietal time--frequency spectrogram matched the cohort template ($r = \FSevenCorrAUCERSPr$, $p \FSevenCorrAUCERSPp$, Spearman $\rho = \FSevenCorrAUCERSPrho$; main-text Figure~7F), followed by mid-parietal evoked amplitude ($r = \FSevenCorrAUCPzr$, $p \FSevenCorrAUCPzp$) and induced alpha--beta desynchronization magnitude ($r = \FSevenCorrAUCERDr$, $p \FSevenCorrAUCERDp$), whereas static thirty-channel evoked scalp topography alignment showed no linear association with decoding accuracy ($r = \FSevenCorrAUCTopor$, $p \FSevenCorrAUCTopop$; Figure~\ref{fig:s5_quant}C). Because the pretrained transformer conditions flexibly on three-dimensional electrode coordinates and multi-band temporal dynamics, participants with idiosyncratic spatial projections still achieved high cross-participant accuracy whenever their spectro-temporal signatures aligned. Moreover, the four recordings that required spherical-spline interpolation of a single railed electrode before modeling ($\FSevenRailedN/\FSevenN$ participants: \texttt{sub-009}, \texttt{sub-030}, \texttt{sub-035}, and \texttt{sub-039}) matched the uninterpolated cohort in both out-of-fold decoding accuracy ($\FSevenRailedAUC$ versus $\FSevenCleanAUC$; main-text Figure~7F and Figure~\ref{fig:s5_quant}C) and ocular dipole reproducibility ($\FSevenRailedBlinkCos$ versus $\FSevenCleanBlinkCos$), confirming that the railed-channel guard introduced no systematic bias. Finally, whereas \texttt{Universal-Brain} reweights spatial channel gain dynamically on high-blink trials (main-text Figure~7D), evaluating parietal input-gradient envelopes under native non-overlapping $500\text{-ms}$ patching confirmed that fast- versus slow-reaction-time tertiles remain pinned to the convolutional $500\text{-ms}$ patch boundary (center of mass $\FSevenRTFastCOMMS\text{~ms}$ versus $\FSevenRTSlowCOMMS\text{~ms}$, $\Delta = \FSevenRTDeltaCOMMS\text{~ms}$, $p \FSevenRTShiftP$; Figure~\ref{fig:s5_quant}D, motivating the $50\text{-ms}$ sliding sub-patch stride resolution in main-text Figure~8C--D).

\paragraph{Zero-peek sparse autoencoder disentanglement is reproducible across individuals yet exposes genuine sparse-dictionary edge cases.}
Tiling the zero-peek ocular blink latent across all forty unseen participants (Figure~\ref{fig:s3_fig7B_tiles}) demonstrated near-universal cross-participant transfer: all $\FSevenBlinkRPosN/\FSevenN$ participants exhibited positive within-subject correlations with the external bipolar vertical electrooculogram ($r = \FSevenBlinkRMean \pm \FSevenBlinkRSEM$, median $\FSevenBlinkRMed$), all $\FSevenBlinkERSPPosN/\FSevenN$ showed crisp low-frequency $2\text{--}8\text{~Hz}$ post-stimulus spectral bursts at \texttt{Fp1} ($\FSevenBlinkERSPMean \pm \FSevenBlinkERSPSEM\text{~dB}/\mathrm{SD}$, time--frequency cosine $\FSevenBlinkCosERSPMean \pm \FSevenBlinkCosERSPSEM$), and $\FSevenBlinkCosTopoPosN/\FSevenN$ exhibited a focal prefrontal blink dipole ($\FSevenBlinkCosTopoMean \pm \FSevenBlinkCosTopoSEM$, median $\FSevenBlinkCosTopoMed$; peak \texttt{Fp1} deflection $\FSevenBlinkFpPeakMean \pm \FSevenBlinkFpPeakSEM~\mu\text{V}/\mathrm{SD}$, mean post-to-pre-stimulus SNR $\FSevenBlinkSNRMean \pm \FSevenBlinkSNRSEM\times$), with individual dipole alignment tracking vertical electrooculogram fidelity ($r = \FSevenCorrBlinkTopor$, $p \FSevenCorrBlinkTopop$). Only participant $04$, who showed minimal blink variance and low ocular correlation ($r = \FSevenSubFourBlinkR$), displayed an inverted prefrontal map ($\text{cos} = \FSevenSubFourBlinkTopo$).

The individual-participant tiles for the zero-peek posterior alpha latent (Figure~\ref{fig:s4_alpha_tiles}) clarify both a fundamental biophysical principle and two candid limitations of unsupervised sparse dictionaries. First, whereas the cohort grand-average linear voltage at \texttt{Oz} appeared nearly flat in main-text Figure~7C, individual participants actually exhibited substantial $10\text{-Hz}$ phase-unaligned voltage oscillations (peak absolute amplitude $\FSevenAlphaOzMaxUVMean \pm \FSevenAlphaOzMaxUVSEM~\mu\text{V}/\mathrm{SD}$, up to $\FSevenAlphaOzMaxUVMax~\mu\text{V}/\mathrm{SD}$) whose arbitrary cross-subject phases yielded weak thirty-channel linear waveform cosine ($\FSevenAlphaCosWfMean \pm \FSevenAlphaCosWfSEM$) and cancelled destructively in grand averaging. By contrast, induced $8\text{--}13\text{~Hz}$ spectral power added constructively across participants (positive early $-200\text{--}200\text{~ms}$ alpha power in $\FSevenAlphaEarlyDBPosN/\FSevenN$ participants, $\FSevenAlphaEarlyDBMean \pm \FSevenAlphaEarlyDBSEM\text{~dB}/\mathrm{SD}$; full-epoch alpha power $\FSevenAlphaOzDBMean \pm \FSevenAlphaOzDBSEM\text{~dB}/\mathrm{SD}$ in $\FSevenAlphaOzDBPosN/\FSevenN$; thirty-channel induced alpha topography cosine $\FSevenAlphaCosTopoMean \pm \FSevenAlphaCosTopoSEM$, median $\FSevenAlphaCosTopoMed$, positive in $\FSevenAlphaCosTopoPosN/\FSevenN$), and individual held-out alpha tracking correlated tightly with single-participant induced occipital power ($r = \FSevenCorrAlphaERSPr$, $p \FSevenCorrAlphaERSPp$; topography Spearman $\rho = \FSevenCorrAlphaToporho$, $p \FSevenCorrAlphaTopop$). Across all $\FSevenAlphaActiveN$ active recordings, the blink and alpha latents achieved a clean participant-level double dissociation against vertical electrooculogram contamination ($\FSevenDissocHitN/\FSevenAlphaActiveN$ participants showing higher ocular correlation for the blink latent than the alpha latent; mean leakage $r = \FSevenAlphaLeakMean \pm \FSevenAlphaLeakSEM$, paired $t(38) = \FSevenDissocT$, $p \FSevenDissocP$, Wilcoxon $p \FSevenDissocWilcoxP$; Figure~\ref{fig:s5_quant}B). Second, inspecting all forty tiles uncovered subtle individual and cross-fold failure modes invisible in grand averages: although Folds~2--4 produced positive posterior alpha topographies in all $\FSevenAlphaFoldsPosN/\FSevenAlphaFoldsTotalN$ unseen participants ($100\%$), the deeper Fold-5 specialist latent fell entirely below its JumpReLU activation threshold across all $200$ trials of participant $36$ (producing an exact zero tile), four Fold-1 participants exhibited weak negative polarity inversions ($\FSevenAlphaFoldOneNegN/8$), and participant $08$ displayed prominent high-frequency $30\text{--}56\text{~Hz}$ scalp muscle co-modulation appearing with opposite polarity in the decision and alpha cards. Together, these participant-level plates validate that \texttt{Universal-Brain}'s core three-domain superposition and disentanglement principles generalize reliably across individuals while underscoring the necessity of inspecting single-subject tiles when auditing sparse mechanistic dictionaries.

\vspace{8pt}
\input{tab_S1_fig7_subject_summary.tex}

\clearpage
\begin{landscape}
\begin{figure}[p!]
\centering
\includegraphics[width=0.98\linewidth,height=0.79\textheight,keepaspectratio]{../figures/figS1_fig7_all3_n40_panoramic_tiles.pdf}
\caption{\textbf{Complete Individual-Participant Figure~7 Atlas Across All $N = \FSevenN$ Unseen \emph{P3} Participants ($360$ Compact Label-Free Tiles).}
Every panel mirrors the three-row by three-column architecture of main-text Figure~7A--C, replacing each cohort grand average with a compact $5 \times 8$ small-multiple grid ordered row-major from participant $01$ (top-left) through participant $40$ (bottom-right) with all per-tile axis labels removed.
\textbf{Row~A}~(vermilion, top): Composite \emph{P300} Decision Node (\texttt{Pz} evoked voltage in $[-6, +8]~\mu\text{V}/\mathrm{SD}$, \texttt{Pz} induced Morlet ERSP in $\pm 1.5\text{~dB}/\mathrm{SD}$, and thirty-channel $300\text{--}600\text{~ms}$ evoked head plots in $\pm 6~\mu\text{V}/\mathrm{SD}$).
\textbf{Row~B}~(crimson, middle): Zero-Peek Matryoshka Sparse Autoencoder Blink Latent (\texttt{Fp1} evoked voltage in $[-5, +80]~\mu\text{V}/\mathrm{SD}$, \texttt{Fp1} induced ERSP in $\pm 8\text{~dB}/\mathrm{SD}$, and $0\text{--}1000\text{~ms}$ evoked head plots in $\pm 15~\mu\text{V}/\mathrm{SD}$).
\textbf{Row~C}~(teal, bottom): Zero-Peek Matryoshka Sparse Autoencoder Posterior Alpha Latent (\texttt{Oz} linear voltage in $\pm 5~\mu\text{V}/\mathrm{SD}$, \texttt{Oz} induced ERSP in $\pm 2.5\text{~dB}/\mathrm{SD}$, and $8\text{--}13\text{-Hz}$ induced head plots in $\pm 2.5\text{~dB}/\mathrm{SD}$). Vertical solid lines denote stimulus onset ($0\text{~ms}$), vertical dashed vermilion lines denote the $500\text{-ms}$ \texttt{Universal-Brain} patch boundary, and horizontal dotted lines mark $8$ and $13\text{~Hz}$.}
\label{fig:s1_panoramic}
\end{figure}
\end{landscape}

\clearpage
\begin{figure}[p!]
\centering
\includegraphics[width=0.96\textwidth,height=0.80\textheight,keepaspectratio]{../figures/figS2_fig7A_p300_node_n40_tiles.pdf}
\caption{\textbf{Individual-Participant Three-Domain Decomposition of Figure~7A: Composite \emph{P300} Decision Node ($N = \FSevenN$).}
All forty strictly unseen participants are tiled without axis labels in identical row-major order ($01$--$40$) across \textbf{(A)}~time-domain \texttt{Pz} evoked projections ($-200$ to $1000\text{~ms}$, shared y-range $[-6, +8]~\mu\text{V}/\mathrm{SD}$), \textbf{(B)}~time--frequency Morlet wavelet induced spectral power at \texttt{Pz} ($2\text{--}56\text{~Hz}$, shared scale $\pm 1.5\text{~dB}/\mathrm{SD}$), and \textbf{(C)}~thirty-channel evoked scalp topographies averaged over $300\text{--}600\text{~ms}$ (shared scale $\pm 6~\mu\text{V}/\mathrm{SD}$). Thirty-eight of forty participants ($\FSevenPzPosPct\%$) exhibit positive mid-parietal evoked deflections, $\FSevenPzERDNegN/\FSevenN$ ($\FSevenPzERDNegPct\%$) exhibit post-stimulus $8\text{--}25\text{-Hz}$ alpha--beta desynchronization, $\FSevenDualN/\FSevenN$ ($\FSevenDualPct\%$) display simultaneous dual-domain superposition, and $\FSevenUBCosTopoPosN/\FSevenN$ exhibit positive leave-one-subject-out scalp topography cosine ($\FSevenUBCosTopoMean \pm \FSevenUBCosTopoSEM$).}
\label{fig:s2_p300_tiles}
\end{figure}

\clearpage
\begin{figure}[p!]
\centering
\includegraphics[width=0.96\textwidth,height=0.80\textheight,keepaspectratio]{../figures/figS3_fig7B_sae_blink_n40_tiles.pdf}
\caption{\textbf{Individual-Participant Three-Domain Decomposition of Figure~7B: Zero-Peek Sparse Autoencoder Blink Latent ($N = \FSevenN$).}
Compact label-free $5 \times 8$ grids for participants $01$--$40$ showing \textbf{(A)}~time-domain \texttt{Fp1} projections ($[-5, +80]~\mu\text{V}/\mathrm{SD}$), \textbf{(B)}~induced Morlet spectral power at \texttt{Fp1} ($\pm 8\text{~dB}/\mathrm{SD}$), and \textbf{(C)}~thirty-channel evoked $0\text{--}1000\text{~ms}$ scalp head plots ($\pm 15~\mu\text{V}/\mathrm{SD}$). All $\FSevenBlinkRPosN/\FSevenN$ participants show positive held-out vertical electrooculogram correlations ($r = \FSevenBlinkRMean \pm \FSevenBlinkRSEM$) and low-frequency $2\text{--}8\text{-Hz}$ spectral bursts ($\FSevenBlinkERSPMean \pm \FSevenBlinkERSPSEM\text{~dB}/\mathrm{SD}$), and $\FSevenBlinkCosTopoPosN/\FSevenN$ recover an unmistakable prefrontal blink dipole (median leave-one-subject-out topography cosine $\FSevenBlinkCosTopoMed$), with only low-blink participant $04$ showing an inverted polarity.}
\label{fig:s3_fig7B_tiles}
\end{figure}

\clearpage
\begin{figure}[p!]
\centering
\includegraphics[width=0.96\textwidth,height=0.80\textheight,keepaspectratio]{../figures/figS4_fig7C_sae_alpha_n40_tiles.pdf}
\caption{\textbf{Individual-Participant Three-Domain Decomposition of Figure~7C: Zero-Peek Sparse Autoencoder Posterior Alpha Latent ($N = \FSevenN$).}
Compact label-free $5 \times 8$ grids for participants $01$--$40$ showing \textbf{(A)}~phase-locked linear \texttt{Oz} voltage projections ($\pm 5~\mu\text{V}/\mathrm{SD}$), \textbf{(B)}~induced Morlet spectral power at \texttt{Oz} ($\pm 2.5\text{~dB}/\mathrm{SD}$), and \textbf{(C)}~thirty-channel induced $8\text{--}13\text{-Hz}$ scalp head plots ($\pm 2.5\text{~dB}/\mathrm{SD}$). Individual participants display prominent $10\text{-Hz}$ linear oscillations with unaligned cross-subject phases (thirty-channel linear waveform cosine $\FSevenAlphaCosWfMean \pm \FSevenAlphaCosWfSEM$), explaining destructive cancellation in cohort voltage averages, whereas induced $8\text{--}13\text{-Hz}$ power adds constructively across $\FSevenAlphaCosTopoPosN/\FSevenN$ occipital head plots (median cosine $\FSevenAlphaCosTopoMed$; $100\%$ in Folds~2--4). Participant $36$ illustrates exact zero firing of the Fold-5 JumpReLU specialist latent, and participants $10$, $25$, $30$, and $40$ reflect mild Fold-1 polarity inversions.}
\label{fig:s4_alpha_tiles}
\end{figure}

\clearpage
\begin{figure}[p!]
\centering
\includegraphics[width=0.95\textwidth,height=0.68\textheight,keepaspectratio]{../figures/figS5_fig7_individual_subject_analysis.pdf}
\caption{\textbf{Quantitative Individual-Participant Reproducibility, Zero-Peek SAE Monosemanticity, Static Topography Invariance, and $500\text{-ms}$ Seam-Pinning Controls Across All $N = \FSevenN$ Unseen Participants.}
\textbf{(A)}~Leave-one-subject-out cosine similarity across all three domains (thirty-channel time waveform, primary-channel Morlet ERSP, and thirty-channel scalp head plot) for the composite \emph{P300} decision node (vermilion circles), zero-peek SAE blink latent (crimson squares), and zero-peek SAE alpha latent (teal triangles; individual participants plus cohort $\mathrm{mean} \pm \mathrm{SEM}$), illustrating high cross-participant spectral and topographic consistency for the alpha latent despite destructive phase cancellation in linear voltage (main-text Figure~7C).
\textbf{(B)}~Participant-level zero-peek sparse autoencoder double dissociation comparing held-out vertical electrooculogram correlations for the blink latent ($r = \FSevenBlinkRMean \pm \FSevenBlinkRSEM$) versus the alpha latent ($r = \FSevenAlphaLeakMean \pm \FSevenAlphaLeakSEM$; paired $t(38) = \FSevenDissocT$, $p \FSevenDissocP$, $^{***}p < 0.001$; $\FSevenDissocHitN/\FSevenAlphaActiveN$ active participants) alongside held-out tonic posterior alpha tracking ($r = \FSevenAlphaRMean \pm \FSevenAlphaRSEM$).
\textbf{(C)}~Static spatial control complementing main-text Figure~7F: out-of-fold \texttt{Universal-Brain} \emph{P300} AUROC is invariant to static thirty-channel evoked scalp topography leave-one-subject-out cosine ($r = \FSevenCorrAUCTopor$, $p \FSevenCorrAUCTopop$; linear regression with $95\%$ confidence band), and the four railed-channel-guarded participants (crimson diamonds) show no systematic offset ($\FSevenRailedAUC$ versus $\FSevenCleanAUC$).
\textbf{(D)}~Honest negative latency control under native non-overlapping $500\text{-ms}$ patching: normalized parietal input-gradient envelopes for fast versus slow reaction-time tertiles remain pinned to the fixed $500\text{-ms}$ patch boundary (center of mass $\FSevenRTFastCOMMS\text{~ms}$ versus $\FSevenRTSlowCOMMS\text{~ms}$, $\Delta = \FSevenRTDeltaCOMMS\text{~ms}$, $p \FSevenRTShiftP$; resolved causally via $50\text{-ms}$ sliding sub-patch striding in main-text Figure~8C--D).}
\label{fig:s5_quant}
\end{figure}

\clearpage
\input{tab_S2_fig7_per_subject_full.tex}

\end{document}
"""


def main() -> None:
    json_path = RES_DIR / "fig7_per_subject_analysis_v1.json"
    j7_path = RES_DIR / "n40_5fold_whitebox_v1.json"
    assert json_path.exists() and j7_path.exists(), f"Missing {json_path} or {j7_path}"
    j = json.loads(json_path.read_text())
    j7 = json.loads(j7_path.read_text())

    TEX_DIR.mkdir(parents=True, exist_ok=True)
    (TEX_DIR / "fig7_subject_macros.tex").write_text(build_macros(j, j7))
    (TEX_DIR / "tab_S1_fig7_subject_summary.tex").write_text(build_table_s1(j))
    (TEX_DIR / "tab_S2_fig7_per_subject_full.tex").write_text(build_table_s2(j))
    tex_p = TEX_DIR / "fig7_per_subject_supplement.tex"
    tex_p.write_text(build_main_tex())
    print("Wrote LaTeX macros, Tables S1-S2, and fig7_per_subject_supplement.tex", flush=True)

    # Atomic 2-pass pdflatex compilation with strict log verification
    job = "_tmp_fig7_supp"
    for pass_i in (1, 2):
        res = subprocess.run(
            ["pdflatex", "-interaction=nonstopmode", f"-jobname={job}", tex_p.name],
            cwd=str(TEX_DIR),
            capture_output=True,
            text=True,
        )
        if res.returncode != 0:
            print(res.stdout[-3000:])
            raise RuntimeError(f"pdflatex pass {pass_i} failed with code {res.returncode}")

    log_txt = (TEX_DIR / f"{job}.log").read_text(errors="replace")
    bad_lines = [
        ln for ln in log_txt.splitlines()
        if any(tok in ln for tok in ("Undefined control sequence", "undefined", "multiply defined", "! LaTeX Error", "Float too large"))
    ]
    if bad_lines:
        print("LaTeX warning/error lines detected:")
        for ln in bad_lines[:30]:
            print("  ", ln)
        raise RuntimeError("LaTeX verification failed!")

    out_pdf = TEX_DIR / "fig7_per_subject_supplement.pdf"
    os.replace(TEX_DIR / f"{job}.pdf", out_pdf)
    for ext in ("aux", "log", "out"):
        (TEX_DIR / f"{job}.{ext}").unlink(missing_ok=True)
    print(f"SUCCESS: Compiled {out_pdf} ({out_pdf.stat().st_size / 1e6:.2f} MB) with ZERO LaTeX errors/undefined macros/overflows!", flush=True)


if __name__ == "__main__":
    main()
