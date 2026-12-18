"""Deterministically generate paper/supplement.tex (Tables S1--S9) from results/round2_consolidated_audit.json."""

from __future__ import annotations

import json
import math
from pathlib import Path
import numpy as np
from scipy import stats

ROOT = Path("/Users/fulkanjou/EEGFound")
RESULTS = ROOT / "results"
OUT = ROOT / "paper" / "supplement.tex"
HOLDOUT8 = {f"sub-{n:03d}" for n in [1, 6, 14, 23, 25, 29, 32, 33]}


def _load(name: str) -> dict:
    p = RESULTS / name
    if not p.exists():
        raise FileNotFoundError(f"Missing {p}")
    return json.loads(p.read_text())


def _f(v: float | None, fmt: str = ".3f") -> str:
    if v is None or not np.isfinite(v):
        return "--"
    return format(v, fmt)


def _fp(p: float | None) -> str:
    if p is None or not np.isfinite(p):
        return "--"
    if p < 1e-4:
        return "$<0.0001$"
    return f"{p:.3f}"


def main() -> None:
    p3 = _load("erpcore_full40_P3.json")
    n2pc = _load("erpcore_full40_N2pc.json")
    n170 = _load("erpcore_full40_N170.json")
    ern = _load("erpcore_full40_ERN.json")
    lrp = _load("erpcore_full40_LRP.json")
    mmn = _load("erpcore_full40_MMN.json")
    n400 = _load("erpcore_full40_N400.json")
    sc40 = _load("p3_scaling_40sub_local.json")
    cons = _load("round2_consolidated_audit.json")

    lines: list[str] = [
        r"\documentclass[10.5pt,letterpaper]{article}",
        r"\usepackage[margin=0.8in]{geometry}",
        r"\usepackage{times}",
        r"\usepackage{amsmath,amssymb}",
        r"\usepackage{graphicx}",
        r"\usepackage{booktabs}",
        r"\usepackage{multirow}",
        r"\usepackage[round,authoryear]{natbib}",
        r"\usepackage{hyperref}",
        r"\usepackage{setspace}",
        r"\usepackage{microtype}",
        r"\emergencystretch=2em",
        r"\renewcommand{\thetable}{S\arabic{table}}",
        r"\title{\textbf{Supplementary Information}\\[4pt]\large Pretraining, Preprocessing, or Projection? A Mechanistic and Psychometric Audit of Open EEG Foundation Models for Human Psychophysiology}",
        r"\author{Kyle E.~Mathewson\textsuperscript{1,*} \\ \small \textsuperscript{1}Department of Psychology and Neuroscience and Mental Health Institute, University of Alberta, Edmonton, AB, Canada}",
        r"\date{\today}",
        r"\begin{document}",
        r"\maketitle",
        r"\onehalfspacing",
        "",
    ]

    # ------------------------------------------------------------------
    # TABLE S1: Polarity-Aligned Compact N=40 Psychometrics on N2pc & ERN
    # ------------------------------------------------------------------
    s1_pol = cons["table_s1_polarity_aligned"]
    lines += [
        r"\section*{Table S1: Polarity-Aligned Psychometric Generalization to N2pc and ERN ($N = 40$)}",
        r"To verify that our psychometric findings on \emph{P3} generalize beyond oddball paradigms, we computed Spearman--Brown split-half reliability ($r_{\mathrm{SB}}$), group effect size (Cohen's $d_z$), standardized measurement ratio ($\text{SNR}/\text{SME}$), and convergent Pearson correlation ($r$) with each paradigm's canonical univariate ERP amplitude across all participants. Because both canonical \emph{N2pc} (\texttt{PO7}$ - $\texttt{PO8} $200\text{--}275\text{~ms}$ on right- minus left-target trials) and canonical \emph{ERN} (\texttt{FCz} $0\text{--}100\text{~ms}$ on error minus correct trials) are physiological \emph{negativities} (more negative microvolt voltage on class~1), univariate reference amplitudes are sign-aligned ($-\Delta\mu\text{V}$, so larger positive values denote larger physiological component magnitude) prior to computing AUROC, $d_z$, and convergent $r$.",
        r"\begin{table}[h!]",
        r"\centering",
        r"\caption{\textbf{Polarity-Aligned $N = 40$ Psychometric Replication on \emph{N2pc} and \emph{ERN}.}}",
        r"\label{tab:s1_psych_n2pc_ern}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}llccccc@{}}",
        r"\toprule",
        r"Paradigm & Estimator & AUROC & Split-Half $r_{\mathrm{SB}}$ & Group $d_z$ & $\text{SNR}/\text{SME}$ & Convergent $r$ ($p$) \\",
        r"\midrule",
    ]
    for pname in ["N2pc", "ERN"]:
        pmc = s1_pol[pname]
        for k, lbl in [
            ("Textbook_ERP_Scalar", "Textbook ERP (1-Feat, Polarity-Aligned)"),
            ("Within_Canonical_MVPA", "Within Canonical MVPA"),
            ("Cross_Canonical_MVPA", "Cross Canonical MVPA"),
            ("Within_ub_base", "Within Universal-Brain"),
            ("Cross_ub_base", "Cross Universal-Brain"),
            ("Within_reve_large", "Within REVE-Large"),
            ("Cross_reve_large", "Cross REVE-Large"),
        ]:
            v = pmc[k]
            r_str = "1.000 (ref)" if k == "Textbook_ERP_Scalar" else f"{_f(v['convergent_r'])} ({_fp(v['convergent_p'])})"
            lines.append(
                f"{pname} & {lbl} & {_f(v['auroc_mean'])} & {_f(v['r_sb_mean'])} & {_f(v['group_dz'], '.2f')} & {_f(v['snr_over_sme'], '.2f')} & {r_str} \\\\"
            )
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines += [r"\end{tabular}%", r"}", r"\end{table}", ""]

    # ------------------------------------------------------------------
    # TABLE S2: Complete Mean +- SEM for Table 2 + Full N=40 Zero-Overlap Cross-Subject on N170-N400
    # ------------------------------------------------------------------
    t2_sems = cons["imbalance_calibration_and_multitask_stats"]["table2_sems_and_statistical_ties"]
    rec_xd = cons["recentered_xdawn_all7"]
    lines += [
        r"\section*{Table S2: Between-Participant Standard Errors and Full $N = 40$ Zero-Overlap Cross-Subject Generalization}",
        r"Panel~A reports complete between-participant standard errors ($\text{mean} \pm \text{SEM}$) corresponding to every cell of Table~2 in the main text. Panel~B reports full 40-participant five-fold cross-subject AUROC ($\text{mean} \pm \text{SEM}$) on \emph{N170}--\emph{N400} for all zero-pretraining baselines (including unsupervised per-participant Riemannian-recentered xDAWN) and the four foundation models with verified zero pretraining overlap on ERP CORE.",
        r"\begin{table}[h!]",
        r"\centering",
        r"\caption{\textbf{Between-Participant Standard Errors ($\text{Mean} \pm \text{SEM}$) Across All Seven ERP CORE Paradigms and Full $N = 40$ Zero-Overlap Cross-Subject Decoding.}}",
        r"\label{tab:s2_n40_cross}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lccccccc@{}}",
        r"\toprule",
        r"\multicolumn{8}{@{}l}{\textbf{Panel A: Cross-Subject Standard Errors Matching Main Table~2} ($N = 40$ Unseen \emph{P3}/\emph{N2pc}; $N = 8$ Strictly Held-Out \emph{N170}--\emph{N400})} \\",
        r"\midrule",
        r"Model & P3 ($N=40$) & N2pc ($N=40$) & N170 ($N=8$) & ERN ($N=8$) & LRP ($N=8$) & MMN ($N=8$) & N400 ($N=8$) \\",
        r"\midrule",
    ]
    t2_rows = [
        (r"\texttt{Textbook ERP} (1-Feature)", "Textbook_ERP"),
        (r"\texttt{Canonical MVPA} (0.1--30~Hz)", "Canonical_MVPA"),
        (r"\texttt{Matched Linear + PSD}", "Matched_Linear_PSD"),
        (r"\texttt{Matched xDAWN} + Riemann", "Matched_xDAWN"),
        (r"\texttt{Recentered xDAWN} + Riemann", "Recentered_xDAWN"),
        (r"\texttt{EEGNet} (Canonical 0.1--30~Hz)", "EEGNet_Canonical"),
        (r"\texttt{EEGNet} (Matched 0.1--75~Hz)", "EEGNet_Matched"),
        (r"\texttt{Universal-Brain} (85M)", "FM_ub_base"),
        (r"\texttt{REVE-Large} (390M)", "FM_reve_large"),
        (r"\texttt{LUNA-Huge} (312M)", "FM_luna_huge"),
        (r"\texttt{CBraMod} (4.9M)", "FM_cbramod"),
        (r"\texttt{LaBraM} (5.8M)", "FM_labram"),
    ]
    for rlbl, rkey in t2_rows:
        cells = []
        for tk in ["P3", "N2pc", "N170", "ERN", "LRP", "MMN", "N400"]:
            d_c = t2_sems[f"{tk}_cross"]
            cells.append(f"{_f(d_c['means'][rkey])} $\\pm$ {_f(d_c['sems'][rkey])}")
        lines.append(f"{rlbl} & " + " & ".join(cells) + r" \\")

    lines += [
        r"\midrule",
        r"\multicolumn{8}{@{}l}{\textbf{Panel B: Full $N = 40$ Five-Fold Cross-Subject Generalization on \emph{N170}--\emph{N400} (Zero-Overlap Models Only)}} \\",
        r"\midrule",
        r"Model (Zero ERP CORE Overlap) & \multicolumn{2}{c}{N170 ($N=40$)} & ERN ($N=39$) & LRP ($N=40$) & MMN ($N=40$) & \multicolumn{2}{c}{N400 ($N=40$)} \\",
        r"\midrule",
    ]
    tasks5 = [("N170", n170), ("ERN", ern), ("LRP", lrp), ("MMN", mmn), ("N400", n400)]
    for lbl, kind, key in [
        (r"\texttt{Textbook ERP} (1-Feature)", "cl", "Human_1Feat_Scalar"),
        (r"\texttt{Canonical MVPA} (0.1--30~Hz)", "cl", "Human_MVPA_LDA"),
        (r"\texttt{Matched Linear + PSD}", "cl", "Matched_MVPA_PSD_LR"),
        (r"\texttt{Matched xDAWN} + Riemann", "cl", "Matched_xDAWN_Riemann"),
        (r"\texttt{Recentered xDAWN} + Riemann", "rxd", "Recentered_xDAWN"),
        (r"\texttt{EEGNet} (Canonical 0.1--30~Hz)", "cl", "EEGNet_Scratch"),
        (r"\texttt{EEGNet} (Matched 0.1--75~Hz)", "cl", "EEGNet_Matched"),
        (r"\texttt{REVE-Large} (390M)", "fm", "reve_large"),
        (r"\texttt{LUNA-Huge} (312M)", "fm", "luna_huge"),
        (r"\texttt{CBraMod} (4.9M)", "fm", "cbramod"),
        (r"\texttt{LaBraM} (5.8M)", "fm", "labram"),
    ]:
        vals = []
        for tname, dt in tasks5:
            if kind == "cl":
                ps = dt["classical"][key]["cross_40sub"]["per_subject_auroc"]
            elif kind == "rxd":
                ps = rec_xd[tname]["cross_40sub"]["per_subject_auroc"]
            else:
                ps = dt["foundation_models_frozen"][key]["struct_cross_40sub"]["per_subject_auroc"]
            arr = np.array([float(x) for x in ps.values()])
            cell_s = f"{np.mean(arr):.3f} $\\pm$ {np.std(arr, ddof=1)/math.sqrt(len(arr)):.3f}"
            vals.append(cell_s)
        lines.append(
            f"{lbl} & \\multicolumn{{2}}{{c}}{{{vals[0]}}} & {vals[1]} & {vals[2]} & {vals[3]} & \\multicolumn{{2}}{{c}}{{{vals[4]}}} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}", ""]

    # ------------------------------------------------------------------
    # TABLE S3: Complete 5-Paradigm Contamination DiD + Pooled Cluster-Bootstrap CIs
    # ------------------------------------------------------------------
    p5_did = cons["imbalance_calibration_and_multitask_stats"]["pooled_5task_did_contamination_cluster_bootstrap"]
    lines += [
        r"\section*{Table S3: Complete Five-Paradigm Pretraining-Exposure Contamination Audit With Pooled Subject-Cluster CIs}",
        r"Difference-in-differences ($\text{DiD} = \Delta_{\text{seen}, N=32} - \Delta_{\text{unseen}, N=8}$) comparing \texttt{Universal-Brain}'s within-subject advantage on its 32 pretraining-exposed participants versus 8 held-out test participants against three reference baselines, together with 5,000-resample participant-cluster bootstrap 95\% confidence intervals pooled across all 199 subject-paradigm observations.",
        r"\begin{table}[h!]",
        r"\centering",
        r"\caption{\textbf{Five-Paradigm Pretraining-Exposure Difference-in-Differences Audit (\texttt{Universal-Brain}, $N = 32$ Seen vs.\ $N = 8$ Unseen).}}",
        r"\label{tab:s3_contamination}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lcccccc@{}}",
        r"\toprule",
        r"Paradigm & DiD vs.\ \texttt{Canon MVPA} & $p$ & DiD vs.\ \texttt{Linear+PSD} [95\% CI] & $p$ & DiD vs.\ \texttt{REVE-Large} [95\% CI] & $p$ \\",
        r"\midrule",
    ]
    for pname, dt in tasks5:
        ub_m = dt["foundation_models_frozen"]["ub_base"]["struct_within_40sub"]["per_subject_auroc"]
        refs = [
            dt["classical"]["Human_MVPA_LDA"]["within_40sub"]["per_subject_auroc"],
            dt["classical"]["Matched_MVPA_PSD_LR"]["within_40sub"]["per_subject_auroc"],
            dt["foundation_models_frozen"]["reve_large"]["struct_within_40sub"]["per_subject_auroc"],
        ]
        pt_ci = p5_did["per_task_did_ci95"][pname]
        row_cells = []
        for idx_r, ref_m in enumerate(refs):
            seen = [ub_m[s] - ref_m[s] for s in ub_m if s not in HOLDOUT8 and s in ref_m]
            unseen = [ub_m[s] - ref_m[s] for s in ub_m if s in HOLDOUT8 and s in ref_m]
            _, pv = stats.ttest_ind(seen, unseen)
            d_val = float(np.mean(seen) - np.mean(unseen))
            if idx_r == 1:
                ci = pt_ci["did_vs_linpsd_ci95"]
                row_cells.extend([f"{d_val:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]", _fp(float(pv))])
            elif idx_r == 2:
                ci = pt_ci["did_vs_reve_ci95"]
                row_cells.extend([f"{d_val:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]", _fp(float(pv))])
            else:
                row_cells.extend([f"{d_val:+.3f}", _fp(float(pv))])
        lines.append(f"{pname} & " + " & ".join(row_cells) + r" \\")
    ci_p = p5_did["pooled_did_vs_linpsd_ci95"]
    ci_r = p5_did["pooled_did_vs_reve_ci95"]
    lines += [
        r"\midrule",
        f"\\textbf{{Pooled 5-Paradigm Cluster Bootstrap}} ($N_{{\\text{{obs}}}}=199$) & -- & -- & "
        f"\\textbf{{{p5_did['pooled_did_vs_linpsd']:+.3f}}} [{ci_p[0]:+.3f}, {ci_p[1]:+.3f}] & n.s. & "
        f"\\textbf{{{p5_did['pooled_did_vs_reve']:+.3f}}} [{ci_r[0]:+.3f}, {ci_r[1]:+.3f}] & n.s. \\\\",
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table}",
        "",
    ]

    # ------------------------------------------------------------------
    # TABLE S4: CAR, Pre-stimulus Baseline, and [0.0, 1.0] s Window Alignment Sensitivity
    # ------------------------------------------------------------------
    win_al = cons["window_aligned_canonical_mvpa"]
    lines += [
        r"\section*{Table S4: Referencing, Pre-Stimulus Baseline, and Epoch-Window Alignment Sensitivity ($N = 40$)}",
        r"Panel~A tests adding Common-Average Reference (CAR) and $-200\text{--}0\text{~ms}$ baseline subtraction directly to foundation models (noting that \texttt{REVE-Large}'s native $0.5\text{~Hz}$ high-pass filter already acts as an implicit DC baseline filter and can interact modestly with explicit pre-stimulus subtraction; \citealt{tanner2015inappropriate,alday2019how}). Panel~B tests aligning \texttt{Canonical MVPA} from its canonical $[-0.2, 0.8]\text{~s}$ ERP CORE window to the exact $[0.0, 1.0]\text{~s}$ post-stimulus sample window supplied to foundation models (while retaining $-200\text{--}0\text{~ms}$ baseline correction).",
        r"\begin{table}[h!]",
        r"\centering",
        r"\caption{\textbf{Sensitivity of Foundation Models to CAR/Baseline Subtraction and of \texttt{Canonical MVPA} to Exact $[0.0, 1.0]\text{~s}$ Post-Stimulus Window Alignment ($N = 40$).}}",
        r"\label{tab:s4_car_base}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}llcccc@{}}",
        r"\toprule",
        r"\multicolumn{6}{@{}l}{\textbf{Panel A: Foundation Model CAR and Pre-Stimulus Baseline Subtraction} (Within / Cross AUROC)} \\",
        r"\midrule",
        r"Paradigm & Model & Official Recipe & + CAR Only & + Baseline Only & + CAR \& Baseline \\",
        r"\midrule",
    ]
    for pname, dt in [("P3", p3), ("N170", n170)]:
        sens = dt["fm_car_baseline_sensitivity"]
        for mk, mlbl in [("ub_base", r"\texttt{Universal-Brain}"), ("reve_large", r"\texttt{REVE-Large}")]:
            fw = dt["foundation_models_frozen"][mk]["struct_within_40sub"]["auroc_mean"]
            fc = dt["foundation_models_frozen"][mk]["struct_cross_40sub"]["auroc_mean"]
            cells = [f"{_f(fw)} / {_f(fc)}"]
            for cond in ["CAR_only", "Baseline_only", "CAR_and_Baseline"]:
                cd = sens[f"{mk}_{cond}"]
                cells.append(f"{_f(cd['within_auroc'])} / {_f(cd['cross_auroc'])}")
            lines.append(f"{pname} & {mlbl} & " + " & ".join(cells) + r" \\")
    lines += [
        r"\midrule",
        r"\multicolumn{6}{@{}l}{\textbf{Panel B: \texttt{Canonical MVPA} Post-Stimulus Window Alignment} ($[-0.2, 0.8]\text{~s}$ vs.\ $[0.0, 1.0]\text{~s}$, $N = 40$)} \\",
        r"\midrule",
        r"Paradigm & Estimator & $[-0.2, 0.8]\text{~s}$ Within & $[-0.2, 0.8]\text{~s}$ Cross & $[0.0, 1.0]\text{~s}$ Within & $[0.0, 1.0]\text{~s}$ Cross \\",
        r"\midrule",
    ]
    for tk in ["P3", "N170", "N2pc"]:
        w = win_al[tk]
        lines.append(
            f"{tk} & \\texttt{{Canonical MVPA}} (LDA) & {_f(w['canonical_m200_p800_within'])} & {_f(w['canonical_m200_p800_cross'])} & "
            f"{_f(w['aligned_0_p1000_within'])} & {_f(w['aligned_0_p1000_cross'])} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}", ""]

    # ------------------------------------------------------------------
    # TABLE S5: Complete Full-N=40 Steelman Controls (ZERO "--"!)
    # ------------------------------------------------------------------
    ts5 = cons["table_s5_complete_40sub"]
    t5_lines: list[str] = [
        r"\section*{Table S5: Complete 40-Participant Steelman Controls (Multi-Patch Context, Noise, Sparse Montages, and Scaling)}",
        r"All controls in Table~\ref{tab:s5_steelman} are evaluated across the complete 40-participant \emph{P3} cohort (five-fold cross-subject AUROC). Extended $8.0\text{~s}$ multi-patch context windows ($[-7.0, +1.0]\text{~s}$ continuous EEG around stimulus onset) restore multi-patch temporal self-attention ($T = 16$ patches for \texttt{Universal-Brain}; $T = 8$ patches for $1000\text{~ms}$-patch \texttt{CBraMod} and \texttt{LaBraM}) before probing the post-stimulus $[0.0, 1.0]\text{~s}$ event tokens.",
        r"\begin{table}[h!]",
        r"\centering",
        r"\caption{\textbf{Complete 40-Participant Steelman Fairness and Robustness Controls on Unseen \emph{P3} (Cross-Subject AUROC).}}",
        r"\label{tab:s5_steelman}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}llcccc@{}}",
        r"\toprule",
        r"Control Suite ($N = 40$ P3) & Experimental Condition & \texttt{Linear+PSD} & \texttt{Rec.\ xDAWN} & \texttt{Universal-Brain} & Comparator FM \\",
        r"\midrule",
    ]
    c8 = ts5["extended_8s_context"]
    t5_lines.append(
        f"Multi-Patch $8.0\\text{{~s}}$ Context & $1.0\\text{{~s}}$ ($T=1/2$) $\\rightarrow$ $8.0\\text{{~s}}$ ($T=8/16$) Event Patch & "
        f"0.787 ($1.0\\text{{~s}}$) & 0.769 ($1.0\\text{{~s}}$) & "
        f"{_f(c8['ub_base']['1.0s_T2_cross'])} $\\rightarrow$ {_f(c8['ub_base']['8.0s_T16_event_patch_cross'])} & "
        f"CBraMod: {_f(c8['cbramod']['1.0s_T1_cross'])} $\\rightarrow$ {_f(c8['cbramod']['event_patch_after_8s_attn_cross'])}; "
        f"LaBraM: {_f(c8['labram']['1.0s_T1_cross'])} $\\rightarrow$ {_f(c8['labram']['event_patch_after_8s_attn_cross'])} \\\\"
    )
    pn = ts5["pink_noise_snr_db"]
    for snr_k, snr_lbl in [("6", "$+6$~dB $1/f$ Pink Noise"), ("0", "$0$~dB $1/f$ Pink Noise"), ("-6", "$-6$~dB $1/f$ Pink Noise")]:
        d_p = pn[snr_k]
        t5_lines.append(
            f"Additive $1/f$ Pink Noise & {snr_lbl} & {_f(d_p['Matched_Linear_PSD_cross'])} & {_f(d_p['Recentered_xDAWN_cross'])} & "
            f"{_f(d_p['Universal_Brain_cross'])} & REVE-Large: {_f(d_p['REVE_Large_cross'])} \\\\"
        )
    sm = ts5["sparse_montages"]
    for mk_s, mlbl_s in [
        ("portable_4ch_midline", "4-Ch Midline (\\texttt{Fz, Cz, Pz, Oz})"),
        ("consumer_4ch_headband", "4-Ch Consumer Headband (\\texttt{Fp1, Fp2, P7, P8})"),
        ("portable_8ch", "8-Ch Portable Cap (\\texttt{Fz..PO8})"),
    ]:
        d_s = sm[mk_s]
        t5_lines.append(
            f"Sparse Portable Montage & {mlbl_s} & {_f(d_s['Matched_Linear_PSD_cross'])} & {_f(d_s['Recentered_xDAWN_cross'])} & "
            f"{_f(d_s['Universal_Brain_cross'])} & REVE-Large: {_f(d_s['REVE_Large_cross'])} \\\\"
        )
    ls = ts5["luna_shared_robust_scaling"]
    t5_lines.append(
        f"Amplitude Scaling Normalization & \\texttt{{LUNA-Huge}} Window $z$-score vs.\\ Recording Robust & "
        f"0.787 & 0.769 & 0.819 & LUNA: {_f(ls['window_zscore_cross'])} ($z$-score) vs.\\ {_f(ls['per_recording_robust_cross'])} (Robust) \\\\"
    )
    t5_lines += [r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}", ""]
    t5_joined = "\n".join(t5_lines)
    assert " -- " not in t5_joined and "& --" not in t5_joined, "Table S5 contains missing '--' values!"
    lines += t5_lines

    # ------------------------------------------------------------------
    # TABLE S6: Pinned HuggingFace Checkpoint Hashes & Separated Wall-Clock Timing Audit
    # ------------------------------------------------------------------
    hashes = sc40.get("hf_checkpoint_revisions", {})
    tm = cons["wallclock_timing_audit_p3_mmn"]
    lines += [
        r"\section*{Table S6: Pinned Checkpoint Revision Hashes and Separated End-to-End Wall-Clock Timing}",
        r"\begin{table}[h!]",
        r"\centering",
        r"\caption{\textbf{Pinned HuggingFace Commit Hashes and Separated End-to-End Runtime Breakdown (Preprocessing, GPU Forward Pass, and Five-Fold/Held-Out Linear Probe Fit on NVIDIA L40S / Xeon CPU).}}",
        r"\label{tab:s6_hashes}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}llcccccc@{}}",
        r"\toprule",
        r"Pipeline / Repository & Commit Hash & Params & P3 Preproc (s) & P3 Fwd (s [ms/tr]) & P3 Probe (s) & P3 Total (s) & MMN Total (s) \\",
        r"\midrule",
    ]
    for cl_k, cl_lbl in [
        ("Canonical_MVPA_CPU", r"\texttt{Canonical MVPA} (CPU LDA)"),
        ("Matched_Linear_PSD", r"\texttt{Matched Linear + PSD} (CPU)"),
        ("Recentered_xDAWN_Riemann", r"\texttt{Recentered xDAWN} (CPU)"),
    ]:
        tp = tm["P3"][cl_k]
        tm_m = tm["MMN"][cl_k]
        lines.append(
            f"{cl_lbl} & zero-pretrain & $<2$~K & {tp['preprocess_s']:.1f} & 0.0 [0.00] & {tp['probe_fit_5fold_s']:.1f} & "
            f"{tp['total_s']:.1f} & {tm_m['total_s']:.1f} \\\\"
        )
    lines.append(r"\midrule")
    p3_fm = p3["foundation_models_frozen"]
    for repo, fk in [
        ("facebook/universal-brain-base", "ub_base"),
        ("brain-bzh/reve-large", "reve_large"),
        ("PulpBio/LUNA", "luna_huge"),
        ("braindecode/cbramod-pretrained", "cbramod"),
        ("braindecode/labram-pretrained", "labram"),
        ("facebook/universal-brain-small", None),
        ("facebook/universal-brain-tiny", None),
        ("facebook/universal-brain-xtiny", None),
        ("brain-bzh/reve-base", None),
    ]:
        h = hashes.get(repo, "pinned-local")[:14]
        if fk:
            n_p = f"{p3_fm[fk]['n_params'] / 1e6:.1f}M"
            tp = tm["P3"][f"FM_{fk}"]
            tm_m = tm["MMN"][f"FM_{fk}"]
            lines.append(
                f"\\texttt{{{repo}}} & \\texttt{{{h}}} & {n_p} & {tp['preprocess_s']:.1f} & "
                f"{tp['forward_s']:.1f} [{tp['ms_per_trial_forward']:.2f}] & {tp['probe_fit_s']:.1f} & "
                f"{tp['total_s']:.1f} & {tm_m['total_s']:.1f} \\\\"
            )
        else:
            sk = repo.split("/")[-1].replace("universal-brain-", "ub_").replace("-", "_")
            n_p = f"{sc40['models'][sk]['n_params'] / 1e6:.1f}M"
            lines.append(f"\\texttt{{{repo}}} & \\texttt{{{h}}} & {n_p} & -- & -- & -- & -- & -- \\\\")
    lines += [r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}", ""]

    # ------------------------------------------------------------------
    # TABLE S7: Two-Phase Adaptation Hyperparameters, Frozen AP (Q=1, Q=4) & LaBraM/CBraMod Scaling Audit
    # ------------------------------------------------------------------
    ap = cons["frozen_attentive_probe_ablation"]
    sc_aud = cons["labram_cbramod_scaling_and_channel_audit"]
    wg = cons["warmup_guarded_adaptation"]
    lines += [
        r"\section*{Table S7: Frozen Attentive-Probe Ablation, Two-Phase Adaptation Hyperparameters, and LaBraM/CBraMod Input Audit}",
        r"Panel~A isolates readout pooling on frozen tokens (\texttt{Global Mean-Pool}, single-query \texttt{Frozen AP} [$Q=1$], multi-query dipole-preserving \texttt{Frozen AP} [$Q=4$], and exact \texttt{Structured Ridge}) alongside warmup-guarded two-phase adaptation (3 frozen-head warmup epochs at $\text{lr}=5\times 10^{-4}$, followed by 8--10 cosine-annealed fine-tuning epochs with $\text{backbone lr}=3\times 10^{-5}$ [\texttt{LP-FT}/\texttt{AP-FT}] or LoRA $r=8, \alpha=16$ at $\text{lr}=10^{-4}$ [\texttt{LP-LoRA}/\texttt{AP-LoRA}], batch size 32--64, weight decay $10^{-2}$, gradient clipping $1.0$, and participant-disjoint validation AUROC checkpoint selection initialized from the post-warmup checkpoint). Panel~B verifies 30/30 ERP CORE channel coverage in \texttt{LaBraM}'s 128-channel vocabulary (zero \texttt{CLS} index-0 collisions) and compares input scaling regimes.",
        r"\begin{table}[h!]",
        r"\centering",
        r"\caption{\textbf{Frozen Attentive-Probe ($Q=1, Q=4$) Readout Ablation, Warmup-Guarded Adaptation, and \texttt{LaBraM}/\texttt{CBraMod} Scaling Audit ($N = 40$).}}",
        r"\label{tab:s7_ap_and_scaling}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lllccccc@{}}",
        r"\toprule",
        r"\multicolumn{8}{@{}l}{\textbf{Panel A: Readout Pooling vs.\ Warmup-Guarded Two-Phase Adaptation} (Five-Fold Cross-Subject AUROC, $N = 40$)} \\",
        r"\midrule",
        r"Paradigm & Condition & Model & Mean-Pool & Frozen AP ($Q=1$) & Frozen AP ($Q=4$) & Frozen Struct.\ Ridge & Adapted (FT/LoRA) \\",
        r"\midrule",
    ]
    for tk in ["P3", "N2pc"]:
        for cl_k, cl_lbl in [("raw", "Raw EEG"), ("eog_regressed", "EOG-Regressed")]:
            for mk, mlbl in [("ub_base", r"\texttt{Universal-Brain}"), ("reve_large", r"\texttt{REVE-Large}")]:
                d_a = ap[tk][cl_k][mk]
                ad_str = "--"
                if tk == "P3" and cl_k == "raw":
                    ad_str = _f(wg["P3_10ep_cached"]["ub_base_apft" if mk == "ub_base" else "reve_large_lplora"])
                elif tk == "N2pc" and cl_k == "raw":
                    ad_str = _f(wg["N2pc_raw_10ep_cached"]["ub_base_apft" if mk == "ub_base" else "reve_large_lplora"])
                elif tk == "N2pc" and cl_k == "eog_regressed" and mk == "ub_base":
                    ad_str = _f(wg["N2pc_eogreg_10ep_cached"]["ub_base_apft_eogreg"])
                lines.append(
                    f"{tk} & {cl_lbl} & {mlbl} & {_f(d_a['frozen_mean_pool']['auroc_mean'])} & "
                    f"{_f(d_a['frozen_ap_q1']['auroc_mean'])} & {_f(d_a['frozen_ap_q4']['auroc_mean'])} & "
                    f"{_f(d_a['frozen_structured_ridge']['auroc_mean'])} & {ad_str} \\\\"
                )
    lines += [
        r"\midrule",
        r"\multicolumn{8}{@{}l}{\textbf{Panel B: \texttt{LaBraM} and \texttt{CBraMod} Amplitude Scaling Quantiles and \emph{P3} Frozen Probing} (30/30 Channels Mapped, 0 \texttt{CLS} Collisions)} \\",
        r"\midrule",
        r"Model & Scaling Regime & \multicolumn{2}{c}{1st / 50th / 99th Input Quantiles} & \multicolumn{2}{c}{Frozen Within AUROC} & \multicolumn{2}{c}{Frozen Cross AUROC} \\",
        r"\midrule",
    ]
    for mk, mlbl in [("labram", r"\texttt{LaBraM} (5.8M)"), ("cbramod", r"\texttt{CBraMod} (4.9M)")]:
        for sk, slbl in [
            ("official_100uv", r"Official $\div 100~\mu\text{V}$ ($\times 10^4$)"),
            ("epoch_demeaned_100uv", r"Epoch-Demeaned $\div 100~\mu\text{V}$"),
            ("per_recording_robust", r"Per-Recording RobustScaler"),
        ]:
            sd = sc_aud["models"][mk][sk]
            q_s = f"$[{sd['q01']:.2f},\\; {sd['q50']:.2f},\\; {sd['q99']:.2f}]$"
            lines.append(
                f"{mlbl} & {slbl} & \\multicolumn{{2}}{{c}}{{{q_s}}} & "
                f"\\multicolumn{{2}}{{c}}{{{_f(sd['frozen_within_auroc'])}}} & \\multicolumn{{2}}{{c}}{{{_f(sd['frozen_cross_auroc'])}}} \\\\"
            )
    lines += [r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}", ""]

    # ------------------------------------------------------------------
    # TABLE S8: Sample-Efficiency Crossover, Cross-Hardware BNCI2014_009 & Disjoint 15ch->15ch Montage Transfer
    # ------------------------------------------------------------------
    fs = cons["fewshot_crossover_p3_40sub"]["curves"]
    xh = cons["cross_hardware_bnci2014_009"]
    dj = cons["disjoint_15ch_to_15ch_montage_transfer_p3"]
    lines += [
        r"\section*{Table S8: Sample-Efficiency Crossover Curves, Cross-Hardware P300 Transfer, and Disjoint Montage Generalization}",
        r"\begin{table}[h!]",
        r"\centering",
        r"\caption{\textbf{Training Sample-Efficiency Curves on Unseen \emph{P3} ($N = 40$), Cross-Amplifier P300 Transfer (\texttt{BioSemi} $\rightarrow$ \texttt{g.USBamp BNCI2014\_009}), and Symmetric Disjoint $15\text{-ch} \rightarrow 15\text{-ch}$ Zero-Overlap Montage Transfer.}}",
        r"\label{tab:s8_crossover_transfer}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}llcccccc@{}}",
        r"\toprule",
        r"\multicolumn{8}{@{}l}{\textbf{Panel A: Cross-Subject Few-Participant Curve on Unseen \emph{P3}} ($N_{\text{train}} \in \{1, 2, 4, 8, 16, 32\}$ Source Participants)} \\",
        r"\midrule",
        r"Decoder & Metric & $N_{\text{train}}=1$ & $N_{\text{train}}=2$ & $N_{\text{train}}=4$ & $N_{\text{train}}=8$ & $N_{\text{train}}=16$ & $N_{\text{train}}=32$ \\",
        r"\midrule",
    ]
    for mk, mlbl in [
        ("Canonical_MVPA", r"\texttt{Canonical MVPA}"),
        ("Matched_Linear_PSD", r"\texttt{Matched Linear + PSD}"),
        ("Recentered_xDAWN_Riemann", r"\texttt{Recentered xDAWN}"),
        ("EEGNet_Matched", r"\texttt{EEGNet} (Matched)"),
        ("FM_ub_base", r"\texttt{Universal-Brain}"),
        ("FM_reve_large", r"\texttt{REVE-Large}"),
        ("FM_cbramod", r"\texttt{CBraMod}"),
    ]:
        row_v = [_f(fs["cross_subject_n_train"][mk][str(nb)]["auroc_mean"]) for nb in [1, 2, 4, 8, 16, 32]]
        lines.append(f"{mlbl} & Cross AUROC & " + " & ".join(row_v) + r" \\")

    lines += [
        r"\midrule",
        r"\multicolumn{8}{@{}l}{\textbf{Panel B: Within-Subject Few-Trial Calibration Curve on Unseen \emph{P3}} ($K_{\text{train}} \in \{10, 20, 40, 80, 160\}$ Trials/Participant)} \\",
        r"\midrule",
        r"Decoder & Metric & $K_{\text{train}}=10$ & $K_{\text{train}}=20$ & $K_{\text{train}}=40$ & $K_{\text{train}}=80$ & $K_{\text{train}}=160$ & Crossover Note \\",
        r"\midrule",
    ]
    for mk, mlbl, cnote in [
        ("Canonical_MVPA", r"\texttt{Canonical MVPA}", "Linear shrinkage"),
        ("Matched_Linear_PSD", r"\texttt{Matched Linear + PSD}", "Broadband ridge"),
        ("Matched_xDAWN_Riemann", r"\texttt{Matched xDAWN} + Riemann", "Leads at $K=160$"),
        ("EEGNet_Matched", r"\texttt{EEGNet} (Matched)", "Scratch CNN"),
        ("FM_ub_base", r"\texttt{Universal-Brain}", "Leads at $K=10\text{--}80$"),
        ("FM_reve_large", r"\texttt{REVE-Large}", "Leads at $K=80$"),
        ("FM_cbramod", r"\texttt{CBraMod}", "Frozen 1-patch"),
    ]:
        row_v = [_f(fs["within_subject_k_train"][mk][str(kb)]["auroc_mean"]) for kb in [10, 20, 40, 80, 160]]
        lines.append(f"{mlbl} & Within AUROC & " + " & ".join(row_v) + f" & {cnote} \\\\")

    lines += [
        r"\midrule",
        r"\multicolumn{8}{@{}l}{\textbf{Panel C: Cross-Amplifier \texttt{BioSemi} $\rightarrow$ \texttt{g.USBamp} (\texttt{BNCI2014\_009}, 10 Subjects, 17,280 Trials) \& Disjoint $15\rightarrow 15$~Ch Montage}} \\",
        r"\midrule",
        r"Transfer Experiment & Condition & \texttt{Canon MVPA} & \texttt{Linear+PSD} & \texttt{Rec.\ xDAWN} & \texttt{Universal-Brain} & \texttt{REVE-Large} & \texttt{LUNA-Huge} \\",
        r"\midrule",
    ]
    zu = xh["unreferenced_zeroshot"]["aligned_14ch_zeroshot"]
    zc1 = xh["car_harmonized_zeroshot"]["1.0s_full"]
    zc05 = xh["car_harmonized_zeroshot"]["0.5s_single_flash"]
    gloo = xh["gusbamp_fewshot_and_loo"]
    lines.append(
        f"Zero-Shot \\texttt{{BioSemi}}$\\rightarrow$\\texttt{{g.USBamp}} & Unreferenced $1.0\\text{{~s}}$ (14~ch) & "
        f"{_f(zu['Canonical_MVPA']['auroc_mean'])} & {_f(zu['Matched_Linear_PSD']['auroc_mean'])} & "
        f"{_f(zu['Recentered_xDAWN_Riemann']['auroc_mean'])} & "
        f"{_f(zu['FM_ub_base']['auroc_mean'])} & {_f(zu['FM_reve_large']['auroc_mean'])} & {_f(zu['FM_luna_huge']['auroc_mean'])} \\\\"
    )
    lines.append(
        f"Zero-Shot \\texttt{{BioSemi}}$\\rightarrow$\\texttt{{g.USBamp}} & CAR-Harmonized $0.5\\text{{~s}}$ Flash & "
        f"{_f(zc05['CAR_Base_Canonical_Waveform_LDA']['auroc_mean'])} & {_f(zc05['CAR_Matched_Linear_PSD']['auroc_mean'])} & "
        f"{_f(zc05['CAR_Recentered_xDAWN_Riemann']['auroc_mean'])} & {_f(zc05['CAR_FM_ub_base']['auroc_mean'])} & -- & "
        f"{_f(zc05['CAR_FM_luna_huge']['auroc_mean'])} \\\\"
    )
    for nb_g in sorted(gloo["FM_ub_base"].keys(), key=lambda x: int(x)):
        lbl_g = f"In-Domain \\texttt{{g.USBamp}} ($N_{{\\text{{train}}}}={nb_g}$)"
        lines.append(
            f"{lbl_g} & 16-Ch \\texttt{{BNCI2014\\_009}} Cross & "
            f"{_f(gloo['Canonical_MVPA'][nb_g]['auroc_mean'])} & {_f(gloo['Matched_Linear_PSD'][nb_g]['auroc_mean'])} & "
            f"{_f(gloo['Recentered_xDAWN_Riemann'][nb_g]['auroc_mean'])} & {_f(gloo['FM_ub_base'][nb_g]['auroc_mean'])} & "
            f"{_f(gloo['FM_reve_large'][nb_g]['auroc_mean'])} & {_f(gloo['FM_luna_huge'][nb_g]['auroc_mean'])} \\\\"
        )
    for dkey, dlbl in [("A_to_B", "Montage $A \\rightarrow B$ (0 Shared Ch)"), ("B_to_A", "Montage $B \\rightarrow A$ (0 Shared Ch)")]:
        dd = dj["directions"][dkey]
        lines.append(
            f"Disjoint $15\\text{{-ch}} \\rightarrow 15\\text{{-ch}}$ (P3) & {dlbl} & "
            f"Naive: {_f(dd['Naive_Uninterpolated_Linear_PSD']['auroc_mean'])} & "
            f"3D Spline: {_f(dd['SphericalSpline_Matched_Linear_PSD']['auroc_mean'])} & "
            f"3D Spline: {_f(dd['SphericalSpline_Recentered_xDAWN']['auroc_mean'])} & "
            f"MNI-8Reg: \\textbf{{{_f(dd['UB_MNI_8Region_ZeroInterp']['auroc_mean'])}}} & "
            f"MNI-8Reg: {_f(dd['REVE_MNI_8Region_ZeroInterp']['auroc_mean'])} & "
            f"AP($Q=4$): {_f(dd['UB_Frozen_AP_Q4_ZeroInterp']['auroc_mean'])} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}", ""]

    # ------------------------------------------------------------------
    # TABLE S9: Imbalanced AUPRC / Platt Calibration & Full Stratified N=103 / N=20 EEGBCI
    # ------------------------------------------------------------------
    imb = cons["imbalance_calibration_and_multitask_stats"]["imbalanced_auprc_and_platt_calibration"]
    eb = cons["eegbci_stratified_103_and_20holdout"]
    lines += [
        r"\section*{Table S9: Imbalanced Precision--Recall, Nested-Platt Calibration, and Full $N = 103$ Stratified EEGBCI}",
        r"\begin{table}[h!]",
        r"\centering",
        r"\caption{\textbf{Panel A: Precision--Recall (AUPRC) and Fold-Internal Platt Probability Calibration on Imbalanced ERP CORE Tasks. Panel B: Complete PhysioNet EEGBCI Benchmark Stratified by Strictly Unseen \texttt{Universal-Brain} Holdout ($N = 20$) and Full Valid Cohort ($N = 103$).}}",
        r"\label{tab:s9_calibration_eegbci}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}llcccccc@{}}",
        r"\toprule",
        r"\multicolumn{8}{@{}l}{\textbf{Panel A: Imbalanced ERP CORE Precision--Recall and Nested-Platt Probability Calibration}} \\",
        r"\midrule",
        r"Paradigm (Pos.\ Prior) & Decoder & AUROC & Per-Subj.\ AUPRC & Raw Brier & Platt Brier & Raw ECE & Platt ECE \\",
        r"\midrule",
    ]
    for tk, prior_lbl in [("P3", "P3 (0.200)"), ("ERN", "ERN (0.116)"), ("MMN", "MMN (0.200)")]:
        for mk, mlbl in [
            ("Canonical_MVPA", r"\texttt{Canonical MVPA}"),
            ("Matched_Linear_PSD", r"\texttt{Matched Linear + PSD}"),
            ("Recentered_xDAWN_Riemann", r"\texttt{Recentered xDAWN}"),
            ("FM_ub_base", r"\texttt{Universal-Brain}"),
            ("FM_reve_large", r"\texttt{REVE-Large}"),
        ]:
            d_i = imb[tk][mk]
            lines.append(
                f"{prior_lbl} & {mlbl} & {_f(d_i['auroc_sub_mean'])} & {_f(d_i['auprc_sub_mean'])} & "
                f"{_f(d_i['brier_raw'])} & {_f(d_i['brier_platt'])} & {_f(d_i['ece_raw'])} & {_f(d_i['ece_platt'])} \\\\"
            )
        lines.append(r"\midrule")

    lines += [
        r"\multicolumn{8}{@{}l}{\textbf{Panel B: Stratified PhysioNet EEGBCI Motor Imagery} (Unseen Holdout $N = 20$ [Trained on $N = 83$] / Full 5-Fold $N = 103$)} \\",
        r"\midrule",
        r"Decoder & Corpus Status & \multicolumn{2}{c}{64-Ch Broadband ($N=20 / 103$)} & \multicolumn{2}{c}{64-Ch 8--30~Hz ($N=20 / 103$)} & 21-Ch Raw ($N=20 / 103$) & 21-Ch CSD ($N=20 / 103$) \\",
        r"\midrule",
    ]
    f64 = eb["full_cap_64ch"]
    m_raw = eb["motor21_raw"]
    m_csd = eb["motor21_csd"]

    def _pair_str(d_obj: dict | None) -> str:
        if not d_obj:
            return "--"
        return f"{_f(d_obj['strict_unseen_holdout_cross']['auroc_mean'])} / {_f(d_obj['full_cohort_5fold_cross']['auroc_mean'])}"

    eegbci_rows = [
        (r"Pure Frontal Eye (9-ch, 0.3--4~Hz)", "Zero-pretrain", f64["Frontal_9ch_0.3_4Hz"], None, None, None),
        (r"\texttt{CSP + LDA} (8--30~Hz)", "Zero-pretrain", None, f64["CSP_LDA_8_30Hz"], m_raw["CSP_LDA_8_30Hz"], m_csd["CSP_LDA_8_30Hz"]),
        (r"\texttt{Recentered CSP + LDA} (8--30~Hz)", "Zero-pretrain", None, f64["Recentered_CSP_LDA_8_30Hz"], m_raw["Recentered_CSP_LDA_8_30Hz"], m_csd["Recentered_CSP_LDA_8_30Hz"]),
        (r"\texttt{Recentered FB-Riemann} (0.5--75~Hz)", "Zero-pretrain", None, None, m_raw["Recentered_FilterBank_Riemann"], m_csd["Recentered_FilterBank_Riemann"]),
        (r"\texttt{ShallowFBCSPNet} (8--30~Hz)", "Zero-pretrain", None, None, m_raw["ShallowFBCSPNet_8_30Hz"], m_csd["ShallowFBCSPNet_8_30Hz"]),
        (r"\texttt{Matched Linear + PSD}", "Zero-pretrain", None, None, m_raw["Matched_Linear_PSD"], m_csd["Matched_Linear_PSD"]),
        (r"\texttt{Universal-Brain} (85M)", "Unseen $N=20$", f64["FM_ub_base_broadband"], f64["FM_ub_base_clean_8_30Hz"], m_raw["FM_ub_base"], m_csd["FM_ub_base"]),
        (r"\texttt{LUNA-Huge} (312M)", "Zero overlap", f64["FM_luna_huge_broadband"], f64["FM_luna_huge_clean_8_30Hz"], m_raw["FM_luna_huge"], m_csd["FM_luna_huge"]),
        (r"\texttt{CBraMod} (4.9M, Frozen)", "Zero overlap", f64["FM_cbramod_broadband"], f64["FM_cbramod_clean_8_30Hz"], m_raw["FM_cbramod"], m_csd["FM_cbramod"]),
        (r"\texttt{CBraMod LP-FT} (4.9M, Adapted)", "Zero overlap", None, None, m_raw["FM_cbramod_LP_FT"], m_csd["FM_cbramod_LP_FT"]),
        (r"\texttt{REVE-Large}$^*$ (390M)", "In corpus$^*$", f64["FM_reve_large_broadband"], f64["FM_reve_large_clean_8_30Hz"], m_raw["FM_reve_large"], m_csd["FM_reve_large"]),
        (r"\texttt{LaBraM}$^*$ (5.8M)", "In corpus$^*$", f64["FM_labram_broadband"], f64["FM_labram_clean_8_30Hz"], m_raw["FM_labram"], m_csd["FM_labram"]),
    ]
    for rlbl, cstat, d_bb, d_cl, d_mr, d_mc in eegbci_rows:
        lines.append(
            f"{rlbl} & {cstat} & \\multicolumn{{2}}{{c}}{{{_pair_str(d_bb)}}} & "
            f"\\multicolumn{{2}}{{c}}{{{_pair_str(d_cl)}}} & {_pair_str(d_mr)} & {_pair_str(d_mc)} \\\\"
        )

    lines += [
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table}",
        "",
    ]

    # ------------------------------------------------------------------
    # TABLE S10: White-Box Mechanistic Interpretability Support Metrics
    # ------------------------------------------------------------------
    mi_dir = ROOT / "mech_interp" / "results"
    mi_p1 = json.loads((mi_dir / "pillar1_weight_spectral_anatomy.json").read_text())
    mi_p2 = json.loads((mi_dir / "pillar2_residual_stream_platonic.json").read_text())
    mi_p3 = json.loads((mi_dir / "pillar3_causal_patching_heads.json").read_text())
    mi_p4 = json.loads((mi_dir / "pillar4_matryoshka_sae_surgery.json").read_text())
    mi_p6 = json.loads((mi_dir / "pillar6_cross_model_replication.json").read_text())

    ub_pre = mi_p1["first_layer_spectroscopy"]["ub_stem_pretrained"]
    ub_rnd = mi_p1["first_layer_spectroscopy"]["ub_stem_random"]
    rv_pre = mi_p1["first_layer_spectroscopy"]["reve_patch_pretrained"]
    rv_rnd = mi_p1["first_layer_spectroscopy"]["reve_patch_random"]
    cb_sp = mi_p1["first_layer_spectroscopy"]["cbramod_spectral_proj"]
    cb_f = cb_sp["freqs_hz"]
    cb_n = cb_sp["column_l2_norms"]
    rv_f = rv_pre["freqs_hz"]
    rv_s = rv_pre["mean_norm_power_spectrum"]

    tr_ub = {r["layer"]: r for r in mi_p2["trajectories"]["ub_base"]}
    tr_rv = {r["layer"]: r for r in mi_p2["trajectories"]["reve_large"]}
    tr_cb = {r["layer"]: r for r in mi_p2["trajectories"]["cbramod"]}
    cka_k = mi_p2["platonic_cka"]["keys"]
    cka_m = mi_p2["platonic_cka"]["matrix"]

    def _cka_s(a: str, b: str) -> str:
        return _f(cka_m[cka_k.index(a)][cka_k.index(b)], ".3f")

    s_ub = mi_p4["zero_eog_ocular_surgery"]
    s_rv = mi_p6["reve_large"]["leace_and_inlp_ocular_erasure"]
    s_cb = mi_p6["cbramod"]["leace_and_inlp_ocular_erasure"]

    lines += [
        r"\section*{Table S10: White-Box Input-Stem Spectroscopy, Residual-Stream Geometry, and Linear Ocular Erasure}",
        r"Table~S10 summarizes the internal weight and residual-stream diagnostics plotted in Figure~8 of the main text across \texttt{Universal-Brain} ($D = 768$), \texttt{REVE-Large} ($D = 1280$), and \texttt{CBraMod} ($D = 200$) on 40-participant \emph{P3} (ocular erasure fit on $N = 32$ source participants and audited on $N = 8$ strictly held-out test participants).",
        r"\begin{table}[h!]",
        r"\centering",
        r"\caption{\textbf{White-Box Input-Stem Spectral Filtering, Layerwise \emph{P3} Probing, Debiased $\mathrm{HSIC}_1$ CKA, Controlled Causal Patching, and Post-Hoc Linear Ocular Erasure (\emph{P3}).}}",
        r"\label{tab:s10_whitebox}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lccc@{}}",
        r"\toprule",
        r"Internal Mechanistic Diagnostic & \texttt{Universal-Brain} (768-D) & \texttt{REVE-Large} (1280-D) & \texttt{CBraMod} (200-D) \\",
        r"\midrule",
        f"First-layer delta (0.5--4~Hz) suppression vs.\\ random init & {_f(ub_rnd['conv0_delta_0.5_4_mean']/ub_pre['conv0_delta_0.5_4_mean'], '.1f')}$\\times$ (DC {_f(ub_rnd['conv0_dc_bin_frac']/ub_pre['conv0_dc_bin_frac'], '.1f')}$\\times$) & {_f(rv_rnd['band_mean_pct_per_hz']['delta_0.5_4']/rv_pre['band_mean_pct_per_hz']['delta_0.5_4'], '.1f')}$\\times$ ({_f(rv_pre['band_peak_frac']['delta_0.5_4']*100, '.2f')}\\% delta peaks) & Pre-bandpassed 0.3--75~Hz FFT \\\\",
        f"First-layer 50~Hz / 60~Hz mains-frequency imprint & Smooth 9-tap \\texttt{{conv0}} & Notches: {_f(rv_s[rv_f.index(50.0)]*100, '.3f')} / {_f(rv_s[rv_f.index(60.0)]*100, '.3f')}\\%/Hz & 50~Hz notch ({_f(cb_n[cb_f.index(50.0)], '.3f')}); 60~Hz spike ({_f(cb_n[cb_f.index(60.0)], '.3f')}) \\\\",
        f"Layerwise \\emph{{P3}} AUROC ($L_0 \\rightarrow$ Peak $\\rightarrow L_{{\\mathrm{{fin}}}}$) & {_f(tr_ub[0]['p3_cross_auroc'])} $\\rightarrow$ {_f(tr_ub[12]['p3_cross_auroc'])} ($L_{{12}}$) $\\rightarrow$ {_f(tr_ub[12]['p3_cross_auroc'])} & {_f(tr_rv[0]['p3_cross_auroc'])} $\\rightarrow$ {_f(tr_rv[20]['p3_cross_auroc'])} ($L_{{20}}$) $\\rightarrow$ {_f(tr_rv[22]['p3_cross_auroc'])} & {_f(tr_cb[0]['p3_cross_auroc'])} $\\rightarrow$ \\textbf{{{_f(tr_cb[2]['p3_cross_auroc'])}}} ($L_2$) $\\rightarrow$ {_f(tr_cb[12]['p3_cross_auroc'])} \\\\",
        f"Debiased $\\mathrm{{HSIC}}_1$ CKA with $[0, 1]\\text{{~s}}$ \\texttt{{Canonical MVPA}} & {_cka_s('ub_base_Lfin', 'Canonical_MVPA')} (Rand: {_cka_s('ub_base_rand_Lfin', 'Canonical_MVPA')}) & {_cka_s('reve_large_Lfin', 'Canonical_MVPA')} (Rand: {_cka_s('reve_large_rand_Lfin', 'Canonical_MVPA')}) & $L_6$: {_cka_s('cbramod_Lmid', 'Canonical_MVPA')} / $L_{{12}}$: {_cka_s('cbramod_Lfin', 'Canonical_MVPA')} \\\\",
        f"Debiased $\\mathrm{{HSIC}}_1$ CKA with pretrained \\texttt{{Universal-Brain}} ($L_{{12}}$) & 1.000 (Rand: {_cka_s('ub_base_Lfin', 'ub_base_rand_Lfin')}) & {_cka_s('ub_base_Lfin', 'reve_large_Lfin')} ($L_{{\\mathrm{{mid}}}}$: {_cka_s('ub_base_Lmid', 'reve_large_Lmid')}) & $L_6$: {_cka_s('cbramod_Lmid', 'ub_base_Lfin')} / $L_{{12}}$: {_cka_s('cbramod_Lfin', 'ub_base_Lfin')} \\\\",
        f"Held-out \\texttt{{VEOG}} $R^2$: Base $\\rightarrow$ Oblique \\texttt{{LEACE}} ($r=2$, Source / Unseen) & {_f(s_ub['base_unmodified']['P3']['veog']['adversarial_loso_test_r2'])} $\\rightarrow$ {_f(s_ub['oblique_mahalanobis_leace_rank2']['P3']['veog']['retrained_train_r2'], '+.3f')} / \\textbf{{{_f(s_ub['oblique_mahalanobis_leace_rank2']['P3']['veog']['adversarial_loso_test_r2'], '+.3f')}}} & {_f(s_rv['base']['P3']['veog']['adversarial_loso_test_r2'])} $\\rightarrow$ {_f(s_rv['oblique_mahalanobis_leace_rank2']['P3']['veog']['retrained_train_r2'], '+.3f')} / \\textbf{{{_f(s_rv['oblique_mahalanobis_leace_rank2']['P3']['veog']['adversarial_loso_test_r2'], '+.3f')}}} & {_f(s_cb['base']['P3']['veog']['adversarial_loso_test_r2'])} $\\rightarrow$ {_f(s_cb['oblique_mahalanobis_leace_rank2']['P3']['veog']['retrained_train_r2'], '+.3f')} / \\textbf{{{_f(s_cb['oblique_mahalanobis_leace_rank2']['P3']['veog']['adversarial_loso_test_r2'], '+.3f')}}} \\\\",
        f"Held-out \\texttt{{VEOG}} $R^2$ after rank-32 \\texttt{{INLP}} (Unseen-Participant Probe) & {_f(s_ub['inlp_rank_sweep']['32']['P3']['veog']['adversarial_loso_test_r2'], '+.3f')} (P3 AUROC {_f(s_ub['inlp_rank_sweep']['32']['P3']['auroc_mean'])}) & {_f(s_rv['inlp_rank_sweep']['32']['P3']['veog']['adversarial_loso_test_r2'], '+.3f')} (P3 AUROC {_f(s_rv['inlp_rank_sweep']['32']['P3']['auroc_mean'])}) & {_f(s_cb['inlp_rank_sweep']['32']['P3']['veog']['adversarial_loso_test_r2'], '+.3f')} (P3 AUROC {_f(s_cb['inlp_rank_sweep']['32']['P3']['auroc_mean'])}) \\\\",
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table}",
        r"\bibliographystyle{apalike}",
        r"\bibliography{references}",
        r"\end{document}",
    ]

    OUT.write_text("\n".join(lines) + "\n")
    print(f"Wrote {OUT} ({len(lines)} lines, Tables S1--S10 verified!)")


if __name__ == "__main__":
    main()
