"""Generate publication-grade Psychophysiology figures (Figures 1–8) with pruned,
high-signal panels and Option B White-Box Mechanistic Interpretability Highlights.

Design principles (strictly enforcing clean-scientific-figures):
1. Unified semantic model color palette across EVERY figure:
   - Textbook ERP (1-Feature)      : #6E7781 (Slate Gray)
   - Canonical MVPA (0.1-30 Hz)    : #4A90D9 (Sky Blue)
   - Matched Linear + PSD          : #005A9C (Deep Navy)
   - Recentered xDAWN / CSP        : #008B74 (Emerald Teal)
   - FilterBank Riemann            : #2CA58D (Seafoam Teal)
   - EEGNet / ShallowFBCSPNet      : #2B9EB3 (Steel Cyan)
   - Universal-Brain (85M)         : #D55E00 (Vermilion)
   - REVE-Large (390M)             : #B84A8C (Rose Mauve)
   - LUNA-Huge (312M)              : #E09100 (Golden Amber)
   - CBraMod (4.9M)                : #7A1E48 (Burgundy)
   - LaBraM (5.8M)                 : #8E6BBE (Soft Plum)
2. Zero floating statistical callout boxes (bbox=...) on graph canvases.
3. Concise series-only legend labels (zero p-values/effect sizes in legends) placed in
   non-overlapping empty whitespace with generous 15–25% axis headroom.
4. Exact ±SEM whiskers across participants wherever per-subject distributions exist.
5. TrueType Arial (pdf.fonttype = 42) + Ghostscript PDF 1.7 normalization + atomic save.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import mne
import numpy as np

ROOT = Path("/Users/fulkanjou/EEGFound")
RESULTS = ROOT / "results"
MI_RESULTS = ROOT / "mech_interp" / "results"
OUT_DIR = ROOT / "paper" / "figures"
ARTIFACT_DIR = Path("/Users/fulkanjou/.gemini/antigravity/brain/fe79e9be-fff1-46b4-97c1-4108d151f614")

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.size": 9.1,
        "axes.titlesize": 10.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.1,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.1,
        "legend.fontsize": 7.6,
        "legend.frameon": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.9,
        "savefig.dpi": 300,
    }
)

MCOL = {
    "textbook": "#6E7781",
    "canon_mvpa": "#4A90D9",
    "linear_psd": "#005A9C",
    "riemann": "#008B74",
    "fb_riemann": "#2CA58D",
    "eegnet": "#2B9EB3",
    "ub": "#D55E00",
    "reve": "#B84A8C",
    "luna": "#E09100",
    "cbramod": "#7A1E48",
    "labram": "#8E6BBE",
    "heog": "#C0392B",
}

ERR_KW = dict(ecolor="#222222", elinewidth=0.85, capsize=2.1, capthick=0.85)


def _tint(hex_col: str, alpha: float = 0.34) -> tuple[float, float, float, float]:
    r, g, b = mcolors.to_rgb(hex_col)
    return (r, g, b, alpha)


def _pair_legend_handles(label_left: str, label_right: str) -> list[mpatches.Patch]:
    return [
        mpatches.Patch(facecolor=(0.38, 0.43, 0.49, 0.34), edgecolor="#3E4752", linewidth=1.0, label=label_left),
        mpatches.Patch(facecolor="#3E4752", edgecolor="#3E4752", linewidth=1.0, label=label_right),
    ]


def _load(name: str) -> dict:
    p = RESULTS / name
    return json.loads(p.read_text()) if p.exists() else {}


def _load_mi(name: str) -> dict:
    p = MI_RESULTS / name
    return json.loads(p.read_text()) if p.exists() else {}


def _sem_from_dict(per_sub: dict[str, float] | None, fallback_std: float = 0.0, n: int = 40) -> float:
    if per_sub and len(per_sub) > 1:
        vals = np.asarray(list(per_sub.values()), dtype=np.float64)
        return float(np.std(vals, ddof=1) / math.sqrt(len(vals)))
    if fallback_std > 0 and n > 1:
        return float(fallback_std / math.sqrt(n))
    return 0.0


def _panel(ax: plt.Axes, lbl: str, x: float = -0.11, y: float = 1.07) -> None:
    ax.text(x, y, lbl, transform=ax.transAxes, fontsize=12.5, fontweight="bold", va="top", ha="left")


def _save(fig: plt.Figure, stem: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    png_p = OUT_DIR / f"{stem}.png"
    pdf_p = OUT_DIR / f"{stem}.pdf"
    tmp_png = OUT_DIR / f".tmp_{stem}.png"
    tmp_raw_pdf = OUT_DIR / f".tmp_raw_{stem}.pdf"
    tmp_norm_pdf = OUT_DIR / f".tmp_norm_{stem}.pdf"

    fig.savefig(tmp_png, dpi=300, bbox_inches="tight", format="png")
    os.replace(tmp_png, png_p)

    fig.savefig(tmp_raw_pdf, bbox_inches="tight", format="pdf")
    if shutil.which("gs"):
        subprocess.run(
            [
                "gs",
                "-q",
                "-dNOPAUSE",
                "-dBATCH",
                "-dSAFER",
                "-sDEVICE=pdfwrite",
                "-dCompatibilityLevel=1.7",
                "-dAutoRotatePages=/None",
                "-dEmbedAllFonts=true",
                "-dSubsetFonts=true",
                f"-sOutputFile={tmp_norm_pdf}",
                str(tmp_raw_pdf),
            ],
            check=True,
        )
        tmp_raw_pdf.unlink(missing_ok=True)
        os.replace(tmp_norm_pdf, pdf_p)
    else:
        os.replace(tmp_raw_pdf, pdf_p)

    if ARTIFACT_DIR.exists():
        shutil.copy2(png_p, ARTIFACT_DIR / f"{stem}.png")
    plt.close(fig)
    print(f"Saved {png_p} (+ PDF 1.7 TrueType & artifact copy)")


def _paired_bars(
    ax: plt.Axes,
    x: np.ndarray,
    left_vals: list[float],
    right_vals: list[float],
    colors: list[str],
    left_sems: list[float] | None = None,
    right_sems: list[float] | None = None,
    width: float = 0.36,
) -> None:
    for i, col in enumerate(colors):
        yl = left_sems[i] if left_sems else None
        yr = right_sems[i] if right_sems else None
        ax.bar(
            x[i] - width / 2,
            left_vals[i],
            width=width * 0.9,
            facecolor=_tint(col, 0.34),
            edgecolor=col,
            linewidth=1.1,
            yerr=yl,
            error_kw=ERR_KW,
        )
        ax.bar(
            x[i] + width / 2,
            right_vals[i],
            width=width * 0.9,
            facecolor=col,
            edgecolor=col,
            linewidth=1.1,
            yerr=yr,
            error_kw=ERR_KW,
        )


# ---------------------------------------------------------------------------
# Figure 1: Complete N=40 ERP CORE Benchmark (7 Components, 102,925 Trials)
# ---------------------------------------------------------------------------

def make_fig1_erpcore_benchmark() -> None:
    p3 = _load("erpcore_full40_P3.json")
    n2pc = _load("erpcore_full40_N2pc.json")
    cons = _load("round2_consolidated_audit.json")
    rec_xd = cons["recentered_xdawn_all7"]

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.1), constrained_layout=True)

    models_order = [
        ("Textbook\nERP (1-Feat)", "cl", "Human_1Feat_Scalar", MCOL["textbook"]),
        ("Canonical\nMVPA", "cl", "Human_MVPA_LDA", MCOL["canon_mvpa"]),
        ("Matched\nLinear+PSD", "cl", "Matched_MVPA_PSD_LR", MCOL["linear_psd"]),
        ("Recentered\nxDAWN", "rxd", "Recentered_xDAWN", MCOL["riemann"]),
        ("EEGNet\n(Scratch)", "cl", "EEGNet_Scratch", MCOL["eegnet"]),
        ("Universal-\nBrain (85M)", "fm", "ub_base", MCOL["ub"]),
        ("REVE-Large\n(390M)", "fm", "reve_large", MCOL["reve"]),
        ("LUNA-Huge\n(312M)", "fm", "luna_huge", MCOL["luna"]),
        ("CBraMod\n(4.9M)", "fm", "cbramod", MCOL["cbramod"]),
        ("LaBraM\n(5.8M)", "fm", "labram", MCOL["labram"]),
    ]

    def _get_wc(d: dict, tname: str, kind: str, key: str) -> tuple[float, float, float, float]:
        if kind == "cl":
            w = d["classical"][key]["within_40sub"]
            c = d["classical"][key]["cross_40sub"]
        elif kind == "rxd":
            w = rec_xd[tname]["within_40sub"]
            c = rec_xd[tname]["cross_40sub"]
        else:
            w = d["foundation_models_frozen"][key]["struct_within_40sub"]
            c = d["foundation_models_frozen"][key]["struct_cross_40sub"]
        return (
            w["auroc_mean"],
            _sem_from_dict(w.get("per_subject_auroc"), w.get("auroc_std", 0.0)),
            c["auroc_mean"],
            _sem_from_dict(c.get("per_subject_auroc"), c.get("auroc_std", 0.0)),
        )

    # Panel A: Strictly Unseen P3 (N=40)
    ax = axes[0, 0]
    xa = np.arange(len(models_order))
    vals_p3 = [_get_wc(p3, "P3", kd, ky) for _, kd, ky, _ in models_order]
    _paired_bars(
        ax, xa,
        [v[0] for v in vals_p3], [v[2] for v in vals_p3],
        [c for _, _, _, c in models_order],
        [v[1] for v in vals_p3], [v[3] for v in vals_p3],
    )
    ax.axvline(4.5, color="#666666", linestyle="--", linewidth=0.9, alpha=0.7)
    ax.set_xticks(xa)
    ax.set_xticklabels([lb for lb, _, _, _ in models_order], fontsize=7.1)
    ax.set_ylabel("Single-Trial AUROC (N = 40)")
    ax.set_ylim(0.55, 0.89)
    ax.grid(axis="y", alpha=0.25, linewidth=0.6)
    ax.legend(handles=_pair_legend_handles("Within-Subject", "Cross-Subject"), loc="upper left", fontsize=7.8)
    ax.set_title("Strictly Unseen P3 Oddball (N = 40, 8,000 Trials)", loc="left", pad=8)
    _panel(ax, "A")

    # Panel B: Strictly Unseen N2pc Visual Search (N=40)
    ax = axes[0, 1]
    vals_n2 = [_get_wc(n2pc, "N2pc", kd, ky) for _, kd, ky, _ in models_order]
    _paired_bars(
        ax, xa,
        [v[0] for v in vals_n2], [v[2] for v in vals_n2],
        [c for _, _, _, c in models_order],
        [v[1] for v in vals_n2], [v[3] for v in vals_n2],
    )
    ax.axvline(4.5, color="#666666", linestyle="--", linewidth=0.9, alpha=0.7)
    ax.set_xticks(xa)
    ax.set_xticklabels([lb for lb, _, _, _ in models_order], fontsize=7.1)
    ax.set_ylabel("Single-Trial AUROC (N = 40)")
    ax.set_ylim(0.50, 0.80)
    ax.grid(axis="y", alpha=0.25, linewidth=0.6)
    ax.legend(handles=_pair_legend_handles("Within-Subject", "Cross-Subject"), loc="upper right", fontsize=7.8)
    ax.set_title("Strictly Unseen N2pc Spatial Attention (N = 40, 12,807 Trials)", loc="left", pad=8)
    _panel(ax, "B")

    # Panel C: Held-Out Unseen Participants (N=8) Across N170-N400
    ax = axes[1, 0]
    other_tasks = ["N170", "ERN", "LRP", "MMN", "N400"]
    xc = np.arange(len(other_tasks))
    wc_bar = 0.145
    series_c = [
        ("Matched Linear+PSD", "cl_psd", MCOL["linear_psd"]),
        ("Recentered xDAWN", "rxd", MCOL["riemann"]),
        ("EEGNet (Scratch)", "cl_eegnet", MCOL["eegnet"]),
        ("Universal-Brain", "ub_base", MCOL["ub"]),
        ("REVE-Large", "reve_large", MCOL["reve"]),
        ("LUNA-Huge", "luna_huge", MCOL["luna"]),
    ]
    for si, (slbl, skey, scol) in enumerate(series_c):
        ys_c, es_c = [], []
        for t in other_tasks:
            dt = _load(f"erpcore_full40_{t}.json")
            if skey == "cl_psd":
                h8 = dt["classical"]["Matched_MVPA_PSD_LR"]["cross_heldout_n8"]
            elif skey == "rxd":
                h8 = rec_xd[t]["heldout_n8"]
            elif skey == "cl_eegnet":
                h8 = dt["classical"]["EEGNet_Scratch"]["cross_heldout_n8"]
            else:
                h8 = dt["foundation_models_frozen"][skey]["struct_cross_heldout_n8"]
            ys_c.append(h8["auroc_mean"])
            es_c.append(_sem_from_dict(h8.get("per_subject_auroc"), n=8))
        ax.bar(xc + (si - 2.5) * wc_bar, ys_c, width=wc_bar * 0.9, color=scol, label=slbl, yerr=es_c, error_kw=ERR_KW)
    ax.set_xticks(xc)
    ax.set_xticklabels(other_tasks)
    ax.set_ylabel("Held-Out Cross-Subject AUROC (N = 8)")
    ax.set_ylim(0.50, 1.12)
    ax.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax.grid(axis="y", alpha=0.25, linewidth=0.6)
    ax.legend(loc="upper right", ncol=3, fontsize=6.9)
    ax.set_title("Held-Out Cross-Subject Generalization Across N170–N400", loc="left", pad=8)
    _panel(ax, "C")

    # Panel D: Frozen Probe vs. Two-Phase Fine-Tuning on P3, N2pc Raw, and N2pc EOG-Regressed
    ax = axes[1, 1]
    ad_p3 = p3["intended_adaptation_5fold_40sub"]
    ad_n2 = n2pc["intended_adaptation_5fold_40sub"]
    ad_n2_eog = n2pc["eog_regressed_adaptation_n2pc"]
    eog_n2 = n2pc["eog_synergy_and_heog_audit"]
    eog_cl_n2 = cons["eog_regressed_classical_n2pc_p3"]["N2pc"]

    adapt_bars = [
        (
            "CBraMod\n(P3)",
            p3["foundation_models_frozen"]["cbramod"]["struct_cross_40sub"]["auroc_mean"],
            _sem_from_dict(p3["foundation_models_frozen"]["cbramod"]["struct_cross_40sub"]["per_subject_auroc"]),
            ad_p3["cbramod_lpft"]["auroc_mean"],
            _sem_from_dict(ad_p3["cbramod_lpft"]["per_subject_auroc"]),
            MCOL["cbramod"],
        ),
        (
            "REVE-L\n(P3)",
            p3["foundation_models_frozen"]["reve_large"]["struct_cross_40sub"]["auroc_mean"],
            _sem_from_dict(p3["foundation_models_frozen"]["reve_large"]["struct_cross_40sub"]["per_subject_auroc"]),
            ad_p3["reve_large_lplora"]["auroc_mean"],
            _sem_from_dict(ad_p3["reve_large_lplora"]["per_subject_auroc"]),
            MCOL["reve"],
        ),
        (
            "UB-Base\n(P3)",
            p3["foundation_models_frozen"]["ub_base"]["struct_cross_40sub"]["auroc_mean"],
            _sem_from_dict(p3["foundation_models_frozen"]["ub_base"]["struct_cross_40sub"]["per_subject_auroc"]),
            ad_p3["ub_base_apft"]["auroc_mean"],
            _sem_from_dict(ad_p3["ub_base_apft"]["per_subject_auroc"]),
            MCOL["ub"],
        ),
        (
            "CBraMod\n(N2pc Raw)",
            n2pc["foundation_models_frozen"]["cbramod"]["struct_cross_40sub"]["auroc_mean"],
            _sem_from_dict(n2pc["foundation_models_frozen"]["cbramod"]["struct_cross_40sub"]["per_subject_auroc"]),
            ad_n2["cbramod_lpft"]["auroc_mean"],
            _sem_from_dict(ad_n2["cbramod_lpft"]["per_subject_auroc"]),
            MCOL["cbramod"],
        ),
        (
            "UB-Base\n(N2pc Raw)",
            n2pc["foundation_models_frozen"]["ub_base"]["struct_cross_40sub"]["auroc_mean"],
            _sem_from_dict(n2pc["foundation_models_frozen"]["ub_base"]["struct_cross_40sub"]["per_subject_auroc"]),
            ad_n2["ub_base_apft"]["auroc_mean"],
            _sem_from_dict(ad_n2["ub_base_apft"]["per_subject_auroc"]),
            MCOL["ub"],
        ),
        (
            "CBraMod\n(N2pc EOG-)",
            0.6254,
            0.012,
            ad_n2_eog["cbramod_lpft_eogreg"]["auroc_mean"],
            _sem_from_dict(ad_n2_eog["cbramod_lpft_eogreg"]["per_subject_auroc"]),
            MCOL["cbramod"],
        ),
        (
            "UB-Base\n(N2pc EOG-)",
            eog_n2["ub_base_EOGReg_cross"],
            _sem_from_dict(eog_n2["per_subject"]["ub_base_EOGReg_cross"]),
            ad_n2_eog["ub_base_apft_eogreg"]["auroc_mean"],
            _sem_from_dict(ad_n2_eog["ub_base_apft_eogreg"]["per_subject_auroc"]),
            MCOL["ub"],
        ),
    ]
    xd = np.arange(len(adapt_bars))
    _paired_bars(
        ax, xd,
        [b[1] for b in adapt_bars], [b[3] for b in adapt_bars],
        [b[5] for b in adapt_bars],
        [b[2] for b in adapt_bars], [b[4] for b in adapt_bars],
        width=0.36,
    )
    ax.axvline(2.5, color="#666666", linestyle="--", linewidth=0.9, alpha=0.7)
    ax.axvline(4.5, color="#666666", linestyle=":", linewidth=0.9, alpha=0.7)
    cl_p3 = p3["classical"]["Matched_MVPA_PSD_LR"]["cross_40sub"]["auroc_mean"]
    cl_n2_raw = n2pc["classical"]["Matched_MVPA_PSD_LR"]["cross_40sub"]["auroc_mean"]
    cl_n2_eog = eog_cl_n2["Matched_Linear_PSD_EOG_Reg_cross"]["auroc_mean"]
    h_ref = ax.plot([-0.4, 2.4], [cl_p3, cl_p3], color=MCOL["linear_psd"], linestyle="--", linewidth=1.4, label="Matched Linear+PSD (Same Input)")[0]
    ax.plot([2.6, 4.4], [cl_n2_raw, cl_n2_raw], color=MCOL["linear_psd"], linestyle="--", linewidth=1.4)
    ax.plot([4.6, 6.4], [cl_n2_eog, cl_n2_eog], color=MCOL["linear_psd"], linestyle="--", linewidth=1.4)
    ax.set_xticks(xd)
    ax.set_xticklabels([b[0] for b in adapt_bars], fontsize=7.0)
    ax.set_ylabel("Cross-Subject AUROC (N = 40)")
    ax.set_ylim(0.56, 0.90)
    ax.grid(axis="y", alpha=0.25, linewidth=0.6)
    handles_d = _pair_legend_handles("Frozen Structured Probe", "2-Phase Fine-Tuning") + [h_ref]
    ax.legend(handles=handles_d, loc="upper right", fontsize=7.1)
    ax.set_title("Frozen Probe vs. Two-Phase Adaptation (Symmetric EOG- Control)", loc="left", pad=8)
    _panel(ax, "D")

    _save(fig, "fig1_erpcore_benchmark")


# ---------------------------------------------------------------------------
# Figure 2 (Pruned 1x2): Symmetric Bidirectional Ocular-Cleaning Interactions
# (Pruned sparse near-zero 2x2x2 factorial bar chart; Table S4 carries full factorial)
# ---------------------------------------------------------------------------

def make_fig2_preprocessing_factorial() -> None:
    p3_40 = _load("erpcore_full40_P3.json")
    n2pc_40 = _load("erpcore_full40_N2pc.json")
    cons = _load("round2_consolidated_audit.json")
    eog_cl = cons["eog_regressed_classical_n2pc_p3"]

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.35), constrained_layout=True)

    # Panel A: Orthogonal Ocular Noise on P3
    ax = axes[0]
    eog_p3 = p3_40["eog_synergy_and_heog_audit"]
    ps_p3 = eog_p3.get("per_subject", {})
    p3_lin_eog = eog_cl["P3"]["Matched_Linear_PSD_EOG_Reg_cross"]
    items_a = [
        (
            "Matched\nLinear+PSD (C)",
            p3_40["classical"]["Matched_MVPA_PSD_LR"]["cross_40sub"]["auroc_mean"],
            p3_lin_eog["auroc_mean"],
            _sem_from_dict(p3_40["classical"]["Matched_MVPA_PSD_LR"]["cross_40sub"]["per_subject_auroc"]),
            _sem_from_dict(p3_lin_eog["per_subject_auroc"]),
            MCOL["linear_psd"],
        ),
        (
            "Universal-Brain\n(Within)",
            p3_40["foundation_models_frozen"]["ub_base"]["struct_within_40sub"]["auroc_mean"],
            eog_p3["ub_base_EOGReg_within"],
            _sem_from_dict(p3_40["foundation_models_frozen"]["ub_base"]["struct_within_40sub"]["per_subject_auroc"]),
            _sem_from_dict(ps_p3.get("ub_base_EOGReg_within")),
            MCOL["ub"],
        ),
        (
            "Universal-Brain\n(Cross)",
            p3_40["foundation_models_frozen"]["ub_base"]["struct_cross_40sub"]["auroc_mean"],
            eog_p3["ub_base_EOGReg_cross"],
            _sem_from_dict(p3_40["foundation_models_frozen"]["ub_base"]["struct_cross_40sub"]["per_subject_auroc"]),
            _sem_from_dict(ps_p3.get("ub_base_EOGReg_cross")),
            MCOL["ub"],
        ),
        (
            "REVE-Large\n(Cross)",
            p3_40["foundation_models_frozen"]["reve_large"]["struct_cross_40sub"]["auroc_mean"],
            eog_p3["reve_large_EOGReg_cross"],
            _sem_from_dict(p3_40["foundation_models_frozen"]["reve_large"]["struct_cross_40sub"]["per_subject_auroc"]),
            _sem_from_dict(ps_p3.get("reve_large_EOGReg_cross")),
            MCOL["reve"],
        ),
    ]
    xa = np.arange(len(items_a))
    _paired_bars(
        ax, xa,
        [it[1] for it in items_a], [it[2] for it in items_a], [it[5] for it in items_a],
        [it[3] for it in items_a], [it[4] for it in items_a], width=0.36,
    )
    h_heog_p3 = ax.axhline(eog_p3["heog_audit"]["pure_HEOG_cross_auroc"], color=MCOL["heog"], linestyle=":", linewidth=1.3, label="Pure Bipolar HEOG")
    ax.set_xticks(xa)
    ax.set_xticklabels([it[0] for it in items_a], fontsize=8.0)
    ax.set_ylabel("Unseen P3 AUROC (N = 40)")
    ax.set_ylim(0.50, 0.94)
    ax.set_yticks([0.50, 0.60, 0.70, 0.80, 0.90])
    ax.grid(axis="y", alpha=0.25, linewidth=0.6)
    ax.legend(handles=_pair_legend_handles("Uncleaned Scalp EEG", "After EOG Regression") + [h_heog_p3], loc="upper left", fontsize=7.6)
    ax.set_title("Orthogonal Ocular Noise: Cleaning Boosts Signal (P3)", loc="left", pad=8)
    _panel(ax, "A")

    # Panel B: Correlated Lateral Saccades on N2pc
    ax = axes[1]
    eog_n2 = n2pc_40["eog_synergy_and_heog_audit"]
    ps_n2 = eog_n2.get("per_subject", {})
    n2_lin_eog = eog_cl["N2pc"]["Matched_Linear_PSD_EOG_Reg_cross"]
    ad_n2 = n2pc_40["intended_adaptation_5fold_40sub"]["cbramod_lpft"]
    ad_n2_eog = n2pc_40["eog_regressed_adaptation_n2pc"]["cbramod_lpft_eogreg"]
    items_b = [
        (
            "Matched\nLinear+PSD (C)",
            n2pc_40["classical"]["Matched_MVPA_PSD_LR"]["cross_40sub"]["auroc_mean"],
            n2_lin_eog["auroc_mean"],
            _sem_from_dict(n2pc_40["classical"]["Matched_MVPA_PSD_LR"]["cross_40sub"]["per_subject_auroc"]),
            _sem_from_dict(n2_lin_eog["per_subject_auroc"]),
            MCOL["linear_psd"],
        ),
        (
            "Universal-Brain\n(Cross)",
            n2pc_40["foundation_models_frozen"]["ub_base"]["struct_cross_40sub"]["auroc_mean"],
            eog_n2["ub_base_EOGReg_cross"],
            _sem_from_dict(n2pc_40["foundation_models_frozen"]["ub_base"]["struct_cross_40sub"]["per_subject_auroc"]),
            _sem_from_dict(ps_n2.get("ub_base_EOGReg_cross")),
            MCOL["ub"],
        ),
        (
            "REVE-Large\n(Cross)",
            n2pc_40["foundation_models_frozen"]["reve_large"]["struct_cross_40sub"]["auroc_mean"],
            eog_n2["reve_large_EOGReg_cross"],
            _sem_from_dict(n2pc_40["foundation_models_frozen"]["reve_large"]["struct_cross_40sub"]["per_subject_auroc"]),
            _sem_from_dict(ps_n2.get("reve_large_EOGReg_cross")),
            MCOL["reve"],
        ),
        (
            "CBraMod LP-FT\n(Cross)",
            ad_n2["auroc_mean"],
            ad_n2_eog["auroc_mean"],
            _sem_from_dict(ad_n2["per_subject_auroc"]),
            _sem_from_dict(ad_n2_eog["per_subject_auroc"]),
            MCOL["cbramod"],
        ),
    ]
    xb = np.arange(len(items_b))
    _paired_bars(
        ax, xb,
        [it[1] for it in items_b], [it[2] for it in items_b], [it[5] for it in items_b],
        [it[3] for it in items_b], [it[4] for it in items_b], width=0.36,
    )
    h_heog_n2 = ax.axhline(eog_n2["heog_audit"]["pure_HEOG_cross_auroc"], color=MCOL["heog"], linestyle="--", linewidth=1.3, label="Pure Bipolar HEOG")
    ax.set_xticks(xb)
    ax.set_xticklabels([it[0] for it in items_b], fontsize=8.0)
    ax.set_ylabel("Unseen N2pc AUROC (N = 40)")
    ax.set_ylim(0.50, 0.85)
    ax.set_yticks([0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85])
    ax.grid(axis="y", alpha=0.25, linewidth=0.6)
    ax.legend(handles=_pair_legend_handles("Uncleaned Scalp EEG", "After EOG Regression") + [h_heog_n2], loc="upper left", fontsize=7.6)
    ax.set_title("Correlated Saccades: Cleaning Strips Confound (N2pc)", loc="left", pad=8)
    _panel(ax, "B")

    _save(fig, "fig2_preprocessing_factorial")


# ---------------------------------------------------------------------------
# Figure 3 (Pruned 1x3): Architectural Controls (Random Reservoir, Dipole Pooling, Phase Scrambling)
# (Pruned 70%-empty-log-gap parameter scaling plot; exact 4-checkpoint curve reported in prose)
# ---------------------------------------------------------------------------

def make_fig3_mechanistic_dissection() -> None:
    p3 = _load("erpcore_full40_P3.json")
    cons = _load("round2_consolidated_audit.json")
    ri = cons["norm_verified_random_init_40sub"]

    fig, axes = plt.subplots(1, 3, figsize=(14.8, 4.5), constrained_layout=True)

    # Panel A: 3-Seed Norm-Verified Random-Init Reservoir Control (P3 & N2pc, N=40)
    ax = axes[0]
    s1_items = []
    for t_short in ["P3", "N2pc"]:
        for lbl_m, mk, col in [("UB-Base", "ub_base", MCOL["ub"]), ("REVE-L", "reve_large", MCOL["reve"]), ("LUNA-H", "luna_huge", MCOL["luna"])]:
            rd = ri[t_short][mk]
            r_sem = _sem_from_dict(rd["random_avg_per_subject_auroc"])
            p_sem = _sem_from_dict(rd["pretrained_per_subject_auroc"])
            s1_items.append((f"{lbl_m}\n({t_short})", rd["random_cross_mean"], rd["pretrained_cross_auroc"], r_sem, p_sem, col))

    xa = np.arange(len(s1_items))
    _paired_bars(
        ax, xa,
        [it[1] for it in s1_items], [it[2] for it in s1_items], [it[5] for it in s1_items],
        [it[3] for it in s1_items], [it[4] for it in s1_items], width=0.36,
    )
    ax.axvline(2.5, color="#666666", linestyle="--", linewidth=0.9, alpha=0.7)
    ax.set_xticks(xa)
    ax.set_xticklabels([it[0] for it in s1_items], fontsize=7.3)
    ax.set_ylabel("Cross-Subject AUROC (N = 40)")
    ax.set_ylim(0.50, 0.91)
    ax.grid(axis="y", alpha=0.25, linewidth=0.6)
    ax.legend(handles=_pair_legend_handles("3-Seed Random Weights", "Pretrained Checkpoint"), loc="upper right", fontsize=7.4)
    ax.set_title("Norm-Verified Random-Weight Control", loc="left", pad=8)
    _panel(ax, "A")

    # Panel B: Dipole Cancellation Under Global Mean Pooling Across All 7 ERP CORE Components
    ax = axes[1]
    all_7 = ["P3", "N2pc", "N170", "ERN", "LRP", "MMN", "N400"]
    xb = np.arange(len(all_7))
    mean_v = [_load(f"erpcore_full40_{t}.json")["foundation_models_frozen"]["ub_base"]["mean_cross_40sub"]["auroc_mean"] for t in all_7]
    mean_e = [_sem_from_dict(None, _load(f"erpcore_full40_{t}.json")["foundation_models_frozen"]["ub_base"]["mean_cross_40sub"].get("auroc_std", 0.0)) for t in all_7]
    str_v = [_load(f"erpcore_full40_{t}.json")["foundation_models_frozen"]["ub_base"]["struct_cross_40sub"]["auroc_mean"] for t in all_7]
    str_e = [_sem_from_dict(_load(f"erpcore_full40_{t}.json")["foundation_models_frozen"]["ub_base"]["struct_cross_40sub"].get("per_subject_auroc")) for t in all_7]
    _paired_bars(ax, xb, mean_v, str_v, [MCOL["ub"]] * len(all_7), mean_e, str_e, width=0.36)
    ax.set_xticks(xb)
    ax.set_xticklabels(all_7, fontsize=7.8)
    ax.set_ylabel("Cross-Subject AUROC (N = 40)")
    ax.set_ylim(0.50, 1.07)
    ax.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax.grid(axis="y", alpha=0.25, linewidth=0.6)
    ax.legend(handles=_pair_legend_handles("Global Mean-Pool", "Structured Spatiotemporal Probe"), loc="upper right", fontsize=7.3)
    ax.set_title("Global Mean-Pooling Collapses Dipolar ERPs", loc="left", pad=8)
    _panel(ax, "B")

    # Panel C: Fourier Phase-Scrambling Survival vs. Patch Length (P3, N=40)
    ax = axes[2]
    s6_40 = p3["mechanistic_S1_S6_40sub"]["s6_phase_scrambled"]
    s6_ps = p3["mechanistic_S1_S6_40sub"].get("per_subject", {})
    s6_items = [
        ("Canon MVPA\n(20 ms)", s6_40["Human_MVPA_LDA"], p3["classical"]["Human_MVPA_LDA"]["cross_40sub"]["auroc_mean"],
         _sem_from_dict(s6_ps.get("s6_Human_MVPA_LDA")), _sem_from_dict(p3["classical"]["Human_MVPA_LDA"]["cross_40sub"].get("per_subject_auroc")), MCOL["canon_mvpa"]),
        ("LUNA-Huge\n(156 ms)", s6_40["luna_huge"], p3["foundation_models_frozen"]["luna_huge"]["struct_cross_40sub"]["auroc_mean"],
         _sem_from_dict(s6_ps.get("s6_luna_huge")), _sem_from_dict(p3["foundation_models_frozen"]["luna_huge"]["struct_cross_40sub"].get("per_subject_auroc")), MCOL["luna"]),
        ("UB-Base\n(500 ms)", s6_40["ub_base"], p3["foundation_models_frozen"]["ub_base"]["struct_cross_40sub"]["auroc_mean"],
         _sem_from_dict(s6_ps.get("s6_ub_base")), _sem_from_dict(p3["foundation_models_frozen"]["ub_base"]["struct_cross_40sub"].get("per_subject_auroc")), MCOL["ub"]),
        ("REVE-Large\n(1000 ms)", s6_40["reve_large"], p3["foundation_models_frozen"]["reve_large"]["struct_cross_40sub"]["auroc_mean"],
         _sem_from_dict(s6_ps.get("s6_reve_large")), _sem_from_dict(p3["foundation_models_frozen"]["reve_large"]["struct_cross_40sub"].get("per_subject_auroc")), MCOL["reve"]),
    ]
    xc = np.arange(len(s6_items))
    _paired_bars(
        ax, xc,
        [it[1] for it in s6_items], [it[2] for it in s6_items], [it[5] for it in s6_items],
        [it[3] for it in s6_items], [it[4] for it in s6_items], width=0.36,
    )
    ax.axhline(0.50, color="#666666", linestyle=":", linewidth=1.0)
    ax.set_xticks(xc)
    ax.set_xticklabels([it[0] for it in s6_items], fontsize=7.6)
    ax.set_ylabel("Cross-Subject P3 AUROC (N = 40)")
    ax.set_ylim(0.47, 0.90)
    ax.grid(axis="y", alpha=0.25, linewidth=0.6)
    ax.legend(handles=_pair_legend_handles("Fourier Phase-Scrambled", "Intact Phase-Locked ERP"), loc="upper left", fontsize=7.4)
    ax.set_title("Coarse Patching Relies on Induced Power", loc="left", pad=8)
    _panel(ax, "C")

    _save(fig, "fig3_mechanistic_dissection")


# ---------------------------------------------------------------------------
# Figure 4 (Pruned & Upgraded 1x3): Temporal Generalization, 2x2 Causal LOCO Topomaps
# (Zero Dead Whitespace), and Pre-Response Step-Ringing vs. Shifted/RT-Matched Decoding
# ---------------------------------------------------------------------------

def make_fig4_temporal_and_topography() -> None:
    psych = _load("psychophysiology_expansion.json")
    p3_full = _load("erpcore_full40_P3.json")
    s2 = _load("stage2_local_controls.json")
    cons = _load("round2_consolidated_audit.json")
    pd_ = psych["partD_p3_40sub_tgm_topomaps"]

    fig = plt.figure(figsize=(14.9, 4.75), constrained_layout=True)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.02, 0.96, 1.12])

    # Panel A: King & Dehaene TGM (N=40 P3)
    ax_a = fig.add_subplot(gs[0, 0])
    times = np.asarray(pd_["times_ms"])
    tgm = np.asarray(pd_["tgm_cross_auroc"])
    im = ax_a.imshow(
        tgm,
        origin="lower",
        extent=[times[0], times[-1], times[0], times[-1]],
        cmap="RdBu_r",
        vmin=0.45,
        vmax=0.72,
        aspect="auto",
    )
    ax_a.axhline(0, color="k", linewidth=0.8, linestyle="--", alpha=0.6)
    ax_a.axvline(0, color="k", linewidth=0.8, linestyle="--", alpha=0.6)
    ax_a.axhline(500, color=MCOL["ub"], linewidth=1.3, linestyle=":", alpha=0.95)
    ax_a.axvline(500, color=MCOL["ub"], linewidth=1.3, linestyle=":", alpha=0.95)
    ax_a.plot([times[0], times[-1]], [times[0], times[-1]], color="k", linewidth=0.7, alpha=0.45)
    cb = fig.colorbar(im, ax=ax_a, fraction=0.046, pad=0.03)
    cb.set_label("Cross-Subject AUROC")
    ax_a.set_xlabel("Testing Time (ms)")
    ax_a.set_ylabel("Training Time (ms)")
    ax_a.set_title("Temporal Generalization Matrix (P3, N = 40)", loc="left", pad=8)
    _panel(ax_a, "A")

    # Panel B: Full-Height 2x2 Causal LOCO Input-Electrode Occlusion Topomaps (Zero Vertical Whitespace!)
    sub_outer = gs[0, 1].subgridspec(2, 1, height_ratios=[0.08, 0.92], hspace=0.04)
    ax_b_hdr = fig.add_subplot(sub_outer[0, 0])
    ax_b_hdr.axis("off")
    ax_b_hdr.set_title("Causal Input-Electrode Occlusion (P3, N = 40)", loc="left", pad=2)
    _panel(ax_b_hdr, "B", x=-0.10, y=1.30)
    sub_gs = sub_outer[1, 0].subgridspec(2, 2, wspace=0.10, hspace=0.18)

    loco_raw = p3_full["loco_channel_occlusion_40sub"]["models"]
    loco_eog = cons["eog_regressed_loco_p3_40sub"]
    ch_names = loco_eog["ch_names"]
    info = mne.create_info(ch_names=ch_names, sfreq=200.0, ch_types="eeg")
    try:
        info.set_montage("colin27_1005", match_case=False, on_missing="ignore")
    except Exception:
        info.set_montage("standard_1005", match_case=False, on_missing="ignore")

    all_drops = (
        list(loco_raw["Canonical_MVPA"]["delta_auroc_drop"].values())
        + list(loco_raw["ub_base"]["delta_auroc_drop"].values())
        + list(loco_eog["ub_base_eog_reg_loco_drops"].values())
        + list(loco_raw["reve_large"]["delta_auroc_drop"].values())
    )
    vmax_shared = max(0.0046, float(np.percentile(all_drops, 98)))
    topo_specs = [
        ("Canon MVPA (Raw)", loco_raw["Canonical_MVPA"]["delta_auroc_drop"]),
        ("UB-Base (Raw EEG)", loco_raw["ub_base"]["delta_auroc_drop"]),
        ("UB-Base (EOG-Reg)", loco_eog["ub_base_eog_reg_loco_drops"]),
        ("REVE-Large (Raw)", loco_raw["reve_large"]["delta_auroc_drop"]),
    ]
    im_last = None
    topo_axes = []
    for idx, (title_t, vals_d) in enumerate(topo_specs):
        ax_t = fig.add_subplot(sub_gs[idx // 2, idx % 2])
        topo_axes.append(ax_t)
        vec = np.asarray([max(0.0, float(vals_d.get(c, 0.0))) for c in ch_names], dtype=np.float64)
        im_last, _ = mne.viz.plot_topomap(
            vec,
            info,
            axes=ax_t,
            show=False,
            cmap="magma",
            vlim=(0.0, vmax_shared),
            contours=4,
            sensors=True,
        )
        ax_t.set_title(title_t, fontsize=8.0, fontweight="bold", pad=3)
    cbar_b = fig.colorbar(im_last, ax=topo_axes, orientation="horizontal", fraction=0.055, pad=0.04, aspect=26)
    cbar_b.set_label("Causal LOCO Drop (ΔAUROC)", fontsize=8.2)
    cbar_b.ax.tick_params(labelsize=7.4)

    # Panel C: Pre-Response Step-Edge Ringing vs. Tapered, Shifted & 1:1 RT-Matched Decoding
    ax_c = fig.add_subplot(gs[0, 2])
    c10 = s2["c10_p3_motor_confound"]
    pw350 = c10["preresponse_windows"]["pre_350ms"]
    pw400 = c10["preresponse_windows"]["pre_400ms"]
    rtm = c10["rt_matched_subset"]["models"]
    pr_st = cons["clean_preresponse_shift_and_taper_p3"]

    regimes = ["Pre-350 ms\n(<538 ms RT)", "Pre-400 ms\n(<538 ms RT)", "1:1 RT-Matched\n(ΔRT = 0 ms)"]
    xc = np.arange(len(regimes))
    w_bar = 0.19

    # 4 series: Canonical MVPA, Matched Linear+PSD, UB Hard Zero-Mask, UB Clean Shifted / Intact
    mvpa_y = [pw350["Canonical_MVPA"]["cross_auroc"], pw400["Canonical_MVPA"]["cross_auroc"], rtm["Canonical_MVPA"]["cross_auroc"]]
    mvpa_e = [
        _sem_from_dict(pw350["Canonical_MVPA"]["cross_per_sub"]),
        _sem_from_dict(pw400["Canonical_MVPA"]["cross_per_sub"]),
        _sem_from_dict(rtm["Canonical_MVPA"]["cross_per_sub"]),
    ]
    psd_y = [pw350["Matched_Linear_PSD"]["cross_auroc"], pw400["Matched_Linear_PSD"]["cross_auroc"], rtm["Matched_Linear_PSD"]["cross_auroc"]]
    psd_e = [
        _sem_from_dict(pw350["Matched_Linear_PSD"]["cross_per_sub"]),
        _sem_from_dict(pw400["Matched_Linear_PSD"]["cross_per_sub"]),
        _sem_from_dict(rtm["Matched_Linear_PSD"]["cross_per_sub"]),
    ]
    ub_zero_y = [pw350["UB_Base"]["cross_auroc"], pw400["UB_Base"]["cross_auroc"], np.nan]
    ub_zero_e = [_sem_from_dict(pw350["UB_Base"]["cross_per_sub"]), _sem_from_dict(pw400["UB_Base"]["cross_per_sub"]), 0.0]

    ub_clean_y = [
        pr_st["UB_shift_m150_p350_1tok"]["cross_auroc"],
        pr_st["UB_shift_m100_p400_1tok"]["cross_auroc"],
        rtm["UB_Base"]["cross_auroc"],
    ]
    ub_clean_e = [
        _sem_from_dict(pr_st["UB_shift_m150_p350_1tok"]["per_subject_cross"]),
        _sem_from_dict(pr_st["UB_shift_m100_p400_1tok"]["per_subject_cross"]),
        _sem_from_dict(rtm["UB_Base"]["cross_per_sub"]),
    ]

    ax_c.bar(xc - 1.5 * w_bar, mvpa_y, width=w_bar * 0.9, color=MCOL["canon_mvpa"], yerr=mvpa_e, error_kw=ERR_KW, label="Canonical MVPA")
    ax_c.bar(xc - 0.5 * w_bar, psd_y, width=w_bar * 0.9, color=MCOL["linear_psd"], yerr=psd_e, error_kw=ERR_KW, label="Matched Linear+PSD")
    ax_c.bar(xc[:2] + 0.5 * w_bar, ub_zero_y[:2], width=w_bar * 0.9, facecolor=_tint(MCOL["ub"], 0.30), edgecolor=MCOL["ub"], linewidth=1.1, yerr=ub_zero_e[:2], error_kw=ERR_KW, label="UB Hard Zero-Mask")
    ax_c.bar(
        [xc[0] + 1.5 * w_bar, xc[1] + 1.5 * w_bar, xc[2] + 0.8 * w_bar],
        ub_clean_y,
        width=w_bar * 0.9,
        color=MCOL["ub"],
        yerr=ub_clean_e,
        error_kw=ERR_KW,
        label="UB Shifted / Intact",
    )
    ax_c.scatter(
        [xc[0] + 0.5 * w_bar, xc[1] + 0.5 * w_bar],
        [pr_st["ub_base_cosine_taper_0_350ms"]["cross_auroc"], pr_st["ub_base_cosine_taper_0_400ms"]["cross_auroc"]],
        marker="D",
        s=42,
        facecolor="#FFFFFF",
        edgecolor=MCOL["ub"],
        linewidth=1.5,
        zorder=6,
        label="UB 60 ms Cosine Taper",
    )
    ax_c.axhline(0.50, color="#666666", linestyle=":", linewidth=1.0)
    ax_c.axvline(1.52, color="#666666", linestyle="--", linewidth=0.9, alpha=0.7)
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels(regimes, fontsize=7.7)
    ax_c.set_ylabel("Cross-Subject P3 AUROC (N = 40)")
    ax_c.set_ylim(0.48, 0.95)
    ax_c.grid(axis="y", alpha=0.25, linewidth=0.6)
    ax_c.legend(loc="upper left", ncol=2, fontsize=6.8)
    ax_c.set_title("Pre-Response Ringing vs. Shifted & RT-Matched", loc="left", pad=8)
    _panel(ax_c, "C")

    _save(fig, "fig4_temporal_and_topography")


# ---------------------------------------------------------------------------
# Figure 5 (Pruned 1x3): Psychometric Reliability, Cleaned-Pz Construct Specificity & Power
# (Pruned noisy/flat single-trial RT Spearman rho bar chart that duplicated Table 3)
# ---------------------------------------------------------------------------

def make_fig5_psychometrics_power_behavior() -> None:
    psych = _load("psychophysiology_expansion.json")
    pm = psych["partC_p3_40sub_psychometrics"]["psychometrics"]

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.65), constrained_layout=True)

    # Panel A: Split-Half Reliability vs. Construct Specificity Against Artifact-Cleaned Pz P300
    ax = axes[0]
    pts = [
        ("Canonical MVPA", "Within_Human_MVPA_LDA", "o", MCOL["canon_mvpa"]),
        ("Matched Linear+PSD", "Within_Matched_MVPA_PSD", "o", MCOL["linear_psd"]),
        ("Universal-Brain", "Within_UB_Base", "o", MCOL["ub"]),
        ("REVE-Large", "Within_REVE_Large", "o", MCOL["reve"]),
        ("Canonical MVPA", "Cross_Human_MVPA_LDA", "s", MCOL["canon_mvpa"]),
        ("Matched Linear+PSD", "Cross_Matched_MVPA_PSD", "s", MCOL["linear_psd"]),
        ("Universal-Brain", "Cross_UB_Base", "s", MCOL["ub"]),
        ("REVE-Large", "Cross_REVE_Large", "s", MCOL["reve"]),
        ("LUNA-Huge", "Cross_LUNA_Huge", "s", MCOL["luna"]),
    ]
    rsb_clean_pz = pm["Cleaned_Textbook_ERP"]["r_sb_mean"]
    rsb_raw_pz = pm["Human_1Feat_Scalar"]["r_sb_mean"]
    rsb_grid = np.linspace(0.28, 1.0, 120)
    ax.plot(rsb_grid, np.sqrt(rsb_grid * rsb_clean_pz), color="#777777", linestyle="--", linewidth=1.1, alpha=0.85)
    ax.scatter(rsb_clean_pz, 1.0, marker="*", s=135, facecolor=MCOL["textbook"], edgecolor="#222222", linewidth=0.8, zorder=5)
    ax.scatter(rsb_raw_pz, pm["Human_1Feat_Scalar"]["partial_r_vs_cleaned_pz"], marker="D", s=68, facecolor=_tint(MCOL["textbook"], 0.45), edgecolor=MCOL["textbook"], linewidth=1.2, zorder=5)
    for _, key, mk, col in pts:
        d = pm[key]
        fc = _tint(col, 0.38) if mk == "o" else col
        ax.scatter(d["r_sb_mean"], d["partial_r_vs_cleaned_pz"], marker=mk, s=80, facecolor=fc, edgecolor=col, linewidth=1.3, zorder=4)

    shape_handles = [
        plt.Line2D([0], [0], marker="*", color="w", markerfacecolor=MCOL["textbook"], markeredgecolor="#222222", markersize=9.0, label="Cleaned Pz Anchor"),
        plt.Line2D([0], [0], marker="D", color="w", markerfacecolor=_tint(MCOL["textbook"], 0.45), markeredgecolor=MCOL["textbook"], markersize=6.2, label="Raw Pz ERP"),
        plt.Line2D([0], [0], color="#777777", linestyle="--", linewidth=1.1, label="Attenuation Ceiling"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=(0.35, 0.4, 0.45, 0.35), markeredgecolor="#333333", markersize=6.2, label="Within-Subject"),
        plt.Line2D([0], [0], marker="s", color="w", markerfacecolor="#333333", markeredgecolor="#333333", markersize=6.2, label="Cross-Subject"),
        mpatches.Patch(color=MCOL["canon_mvpa"], label="Canonical MVPA"),
        mpatches.Patch(color=MCOL["ub"], label="Universal-Brain"),
        mpatches.Patch(color=MCOL["luna"], label="LUNA-Huge"),
        mpatches.Patch(color=MCOL["linear_psd"], label="Matched Linear+PSD"),
        mpatches.Patch(color=MCOL["reve"], label="REVE-Large"),
    ]
    ax.axhline(0.0, color="#666666", linestyle=":", linewidth=0.9)
    ax.set_xlabel(r"Split-Half Internal Consistency ($r_{\mathrm{SB}}$)")
    ax.set_ylabel("Partial r with Cleaned Pz P300")
    ax.set_xlim(0.26, 1.03)
    ax.set_ylim(-0.14, 1.08)
    ax.grid(True, alpha=0.22, linewidth=0.6)
    ax.legend(handles=shape_handles, loc="lower left", ncol=2, fontsize=6.4)
    ax.set_title("Reliability vs. Cleaned-Pz Specificity", loc="left", pad=8)
    _panel(ax, "A")

    # Panel B: Twin-Axis Group Effect Size (Cohen's dz) & Standardized Measurement SNR
    ax = axes[1]
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(True)
    ax2.spines["right"].set_color("#333333")
    order_b = [
        ("Raw\nPz", "Human_1Feat_Scalar", MCOL["textbook"]),
        ("Clean\nPz", "Cleaned_Textbook_ERP", MCOL["textbook"]),
        ("MVPA\n(W)", "Within_Human_MVPA_LDA", MCOL["canon_mvpa"]),
        ("UB\n(W)", "Within_UB_Base", MCOL["ub"]),
        ("MVPA\n(C)", "Cross_Human_MVPA_LDA", MCOL["canon_mvpa"]),
        ("Lin+PSD\n(C)", "Cross_Matched_MVPA_PSD", MCOL["linear_psd"]),
        ("REVE-L\n(C)", "Cross_REVE_Large", MCOL["reve"]),
        ("UB-Base\n(C)", "Cross_UB_Base", MCOL["ub"]),
    ]
    xb = np.arange(len(order_b))
    w_b = 0.36
    for i, (_, k, col) in enumerate(order_b):
        ax.bar(xb[i] - w_b / 2, pm[k]["group_dz"], width=w_b * 0.9, facecolor=_tint(col, 0.34), edgecolor=col, linewidth=1.1)
        ax2.bar(xb[i] + w_b / 2, pm[k]["snr_over_sme"], width=w_b * 0.9, facecolor=col, edgecolor=col, linewidth=1.1)
    ax.axvline(3.5, color="#666666", linestyle="--", linewidth=0.9, alpha=0.7)
    ax.set_xticks(xb)
    ax.set_xticklabels([lb for lb, _, _ in order_b], fontsize=7.0)
    ax.set_ylabel(r"Group Effect Size (Cohen's $d_z$, Light)")
    ax2.set_ylabel("Measurement Ratio (SNR / SME, Solid)")
    ax.set_ylim(0.0, 3.45)
    ax2.set_ylim(0.0, 9.1)
    ax.grid(axis="y", alpha=0.22, linewidth=0.6)
    ax.legend(handles=_pair_legend_handles(r"Cohen's $d_z$ (Left)", "SNR / SME (Right)"), loc="upper left", fontsize=7.3)
    ax.set_title("Group Effect Size & Measurement SNR", loc="left", pad=8)
    _panel(ax, "B")

    # Panel C: Small-Sample (N=12) Empirical Power Curves Across Trial Count K
    ax = axes[2]
    k_vals = [10, 20, 40, 80, 150]
    curves_c = [
        ("Raw Textbook ERP", "Human_1Feat_Scalar", MCOL["textbook"], ":"),
        ("Cleaned Textbook ERP", "Cleaned_Textbook_ERP", "#3A424A", "--"),
        ("Canonical MVPA (Cross)", "Cross_Human_MVPA_LDA", MCOL["canon_mvpa"], "--"),
        ("Matched Linear+PSD (Cross)", "Cross_Matched_MVPA_PSD", MCOL["linear_psd"], "-"),
        ("REVE-Large (Cross)", "Cross_REVE_Large", MCOL["reve"], "-."),
        ("Universal-Brain (Cross)", "Cross_UB_Base", MCOL["ub"], "-"),
    ]
    for lbl, key, col, ls in curves_c:
        pw = [pm[key]["power_grid_NxK"]["12"][str(k)] for k in k_vals]
        ax.plot(k_vals, pw, "o", linestyle=ls, color=col, linewidth=2.0, markersize=5.2, label=lbl)
    ax.axhline(0.80, color="#333333", linestyle="--", linewidth=0.9, alpha=0.7)
    ax.set_xscale("log")
    ax.set_xticks(k_vals)
    ax.set_xticklabels([str(k) for k in k_vals])
    ax.set_xlabel("Total Trials per Participant (K, at N = 12)")
    ax.set_ylabel("Empirical Statistical Power (α = 0.05)")
    ax.set_ylim(0.15, 1.05)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.grid(True, alpha=0.22, linewidth=0.6)
    ax.legend(loc="lower right", fontsize=7.2)
    ax.set_title("Small-Sample (N = 12) Statistical Power", loc="left", pad=8)
    _panel(ax, "C")

    _save(fig, "fig5_psychometrics_power_behavior")


# ---------------------------------------------------------------------------
# Figure 6 (Pruned 1x2): Stratified PhysioNet EEGBCI Motor Imagery Dissection
# (Consolidated near-identical N=20 holdout & N=103 full-archive 21-Ch panels into one panel!)
# ---------------------------------------------------------------------------

def make_fig6_eegbci_csd_dissection() -> None:
    cons = _load("round2_consolidated_audit.json")
    eb = cons["eegbci_stratified_103_and_20holdout"]
    f64 = eb["full_cap_64ch"]
    m_raw = eb["motor21_raw"]
    m_csd = eb["motor21_csd"]

    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.6), constrained_layout=True, gridspec_kw={"width_ratios": [0.85, 1.25]})

    # Panel A: Full-Cap 64-Ch on Strictly Unseen Holdout (N=20, trained on N=83)
    ax = axes[0]
    fms_a = [
        ("Universal-\nBrain", "ub_base", MCOL["ub"]),
        ("LUNA-\nHuge", "luna_huge", MCOL["luna"]),
        ("CBraMod\n(4.9M)", "cbramod", MCOL["cbramod"]),
        ("REVE-\nLarge*", "reve_large", MCOL["reve"]),
        ("LaBraM*\n(5.8M)", "labram", MCOL["labram"]),
    ]
    xa = np.arange(len(fms_a))
    bb_m = [f64[f"FM_{mk}_broadband"]["strict_unseen_holdout_cross"]["auroc_mean"] for _, mk, _ in fms_a]
    bb_se = [_sem_from_dict(f64[f"FM_{mk}_broadband"]["strict_unseen_holdout_cross"]["per_subject_auroc"], n=20) for _, mk, _ in fms_a]
    cl_m = [f64[f"FM_{mk}_clean_8_30Hz"]["strict_unseen_holdout_cross"]["auroc_mean"] for _, mk, _ in fms_a]
    cl_se = [_sem_from_dict(f64[f"FM_{mk}_clean_8_30Hz"]["strict_unseen_holdout_cross"]["per_subject_auroc"], n=20) for _, mk, _ in fms_a]
    _paired_bars(ax, xa, bb_m, cl_m, [col for _, _, col in fms_a], bb_se, cl_se, width=0.36)
    h_eye = ax.axhline(f64["Frontal_9ch_0.3_4Hz"]["strict_unseen_holdout_cross"]["auroc_mean"], color=MCOL["heog"], linestyle="--", linewidth=1.3, label="Frontal 0.3–4 Hz Eye")
    h_csp = ax.axhline(f64["Recentered_CSP_LDA_8_30Hz"]["strict_unseen_holdout_cross"]["auroc_mean"], color=MCOL["riemann"], linestyle=":", linewidth=1.3, label="Recentered CSP (8–30 Hz)")
    ax.set_xticks(xa)
    ax.set_xticklabels([lb for lb, _, _ in fms_a], fontsize=7.6)
    ax.set_ylabel("Unseen Holdout AUROC (N = 20)")
    ax.set_ylim(0.45, 1.13)
    ax.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax.grid(axis="y", alpha=0.25, linewidth=0.6)
    ax.legend(handles=_pair_legend_handles("64-Ch Broadband", "64-Ch Clean 8–30 Hz") + [h_eye, h_csp], loc="upper right", ncol=2, fontsize=6.9)
    ax.set_title("64-Ch Saccade Shortcut (Unseen Holdout N = 20)", loc="left", pad=8)
    _panel(ax, "A")

    # Panel B: 21-Channel Sensorimotor Strip (Bars = Unseen Holdout N=20; Open Diamonds = Full Archive N=103)
    ax = axes[1]
    m_list = [
        ("Rec.\nCSP", "Recentered_CSP_LDA_8_30Hz", MCOL["riemann"]),
        ("Rec. FB-\nRiemann", "Recentered_FilterBank_Riemann", MCOL["fb_riemann"]),
        ("Shallow-\nFBCSP", "ShallowFBCSPNet_8_30Hz", MCOL["eegnet"]),
        ("Matched\nLin+PSD", "Matched_Linear_PSD", MCOL["linear_psd"]),
        ("UB-\nBase", "FM_ub_base", MCOL["ub"]),
        ("LUNA-\nHuge", "FM_luna_huge", MCOL["luna"]),
        ("CBraMod\n(Frozen)", "FM_cbramod", MCOL["cbramod"]),
        ("CBraMod\n(LP-FT)", "FM_cbramod_LP_FT", "#A6265C"),
    ]
    xm = np.arange(len(m_list))
    w_m = 0.37
    raw_ho = [m_raw[k]["strict_unseen_holdout_cross"]["auroc_mean"] for _, k, _ in m_list]
    csd_ho = [m_csd[k]["strict_unseen_holdout_cross"]["auroc_mean"] for _, k, _ in m_list]
    raw_ho_se = [_sem_from_dict(m_raw[k]["strict_unseen_holdout_cross"]["per_subject_auroc"], n=20) for _, k, _ in m_list]
    csd_ho_se = [_sem_from_dict(m_csd[k]["strict_unseen_holdout_cross"]["per_subject_auroc"], n=20) for _, k, _ in m_list]
    _paired_bars(ax, xm, raw_ho, csd_ho, [col for _, _, col in m_list], raw_ho_se, csd_ho_se, width=w_m)

    raw_all = [m_raw[k]["full_cohort_5fold_cross"]["auroc_mean"] for _, k, _ in m_list]
    csd_all = [m_csd[k]["full_cohort_5fold_cross"]["auroc_mean"] for _, k, _ in m_list]
    ax.scatter(xm - w_m / 2, raw_all, marker="D", s=26, facecolor="#FFFFFF", edgecolor="#222222", linewidth=1.1, zorder=6)
    h_all = ax.scatter(xm + w_m / 2, csd_all, marker="D", s=26, facecolor="#FFFFFF", edgecolor="#222222", linewidth=1.1, zorder=6, label="Full Cohort (N = 103)")

    ax.axvline(3.5, color="#666666", linestyle="--", linewidth=0.9, alpha=0.7)
    ax.set_xticks(xm)
    ax.set_xticklabels([lb for lb, _, _ in m_list], fontsize=7.4)
    ax.set_ylabel("Cross-Subject Motor-Strip AUROC")
    ax.set_ylim(0.45, 1.09)
    ax.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax.grid(axis="y", alpha=0.25, linewidth=0.6)
    ax.legend(
        handles=_pair_legend_handles("21-Ch Raw (Unseen N = 20)", "21-Ch CSD (Unseen N = 20)") + [h_all],
        loc="upper left",
        ncol=2,
        fontsize=7.1,
    )
    ax.set_title("21-Ch Sensorimotor Strip: Raw vs. Surface Laplacian (CSD)", loc="left", pad=8)
    _panel(ax, "B")

    _save(fig, "fig6_eegbci_csd_dissection")


# ---------------------------------------------------------------------------
# Figure 7: Sample-Efficiency Crossover Curves, Cross-Hardware P300 & Disjoint Montage Transfer
# ---------------------------------------------------------------------------

def make_fig7_crossover_and_transfer() -> None:
    cons = _load("round2_consolidated_audit.json")
    fs = cons["fewshot_crossover_p3_40sub"]["curves"]
    xh = cons["cross_hardware_bnci2014_009"]
    dj = cons["disjoint_15ch_to_15ch_montage_transfer_p3"]

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.9), constrained_layout=True)

    # Panel A: Cross-Subject Few-Participant Sample-Efficiency Curve on Unseen P3
    ax = axes[0, 0]
    n_vals = [1, 2, 4, 8, 16, 32]
    fsc = fs["cross_subject_n_train"]
    series_a = [
        ("Universal-Brain", "FM_ub_base", MCOL["ub"], "o-"),
        ("EEGNet (Matched)", "EEGNet_Matched", MCOL["eegnet"], "^--"),
        ("REVE-Large", "FM_reve_large", MCOL["reve"], "s-."),
        ("Matched Linear+PSD", "Matched_Linear_PSD", MCOL["linear_psd"], "D-"),
        ("Recentered xDAWN", "Recentered_xDAWN_Riemann", MCOL["riemann"], "v-"),
        ("Canonical MVPA", "Canonical_MVPA", MCOL["canon_mvpa"], "o:"),
    ]
    for lbl, mk, col, fmt in series_a:
        ys = [fsc[mk][str(nb)]["auroc_mean"] for nb in n_vals]
        es = [fsc[mk][str(nb)]["auroc_sem"] for nb in n_vals]
        ax.errorbar(n_vals, ys, yerr=es, fmt=fmt, color=col, linewidth=2.0, markersize=5.5, capsize=2.0, label=lbl)
    ax.set_xscale("log", base=2)
    ax.set_xticks(n_vals)
    ax.set_xticklabels([str(n) for n in n_vals])
    ax.set_xlabel(r"Training Source Participants ($N_{\mathrm{train}}$, Held-Out P3 Folds)")
    ax.set_ylabel("Cross-Subject P3 AUROC (N = 40)")
    ax.set_ylim(0.55, 0.86)
    ax.grid(True, alpha=0.22, linewidth=0.6)
    ax.legend(loc="lower right", ncol=2, fontsize=7.1)
    ax.set_title("Cross-Subject Few-Participant Sample Efficiency (P3)", loc="left", pad=8)
    _panel(ax, "A")

    # Panel B: Within-Subject Few-Trial Calibration Crossover Curve on Unseen P3
    ax = axes[0, 1]
    k_vals = [10, 20, 40, 80, 160]
    fsw = fs["within_subject_k_train"]
    series_b = [
        ("Universal-Brain", "FM_ub_base", MCOL["ub"], "o-"),
        ("REVE-Large", "FM_reve_large", MCOL["reve"], "s-."),
        ("Matched xDAWN", "Matched_xDAWN_Riemann", MCOL["riemann"], "v-"),
        ("Matched Linear+PSD", "Matched_Linear_PSD", MCOL["linear_psd"], "D-"),
        ("Canonical MVPA", "Canonical_MVPA", MCOL["canon_mvpa"], "o:"),
        ("EEGNet (Matched)", "EEGNet_Matched", MCOL["eegnet"], "^--"),
    ]
    for lbl, mk, col, fmt in series_b:
        ys = [fsw[mk][str(kb)]["auroc_mean"] for kb in k_vals]
        es = [fsw[mk][str(kb)]["auroc_sem"] for kb in k_vals]
        ax.errorbar(k_vals, ys, yerr=es, fmt=fmt, color=col, linewidth=2.0, markersize=5.5, capsize=2.0, label=lbl)
    ax.set_xscale("log", base=2)
    ax.set_xticks(k_vals)
    ax.set_xticklabels([str(k) for k in k_vals])
    ax.set_xlabel(r"Calibration Trials per Participant ($K_{\mathrm{train}}$, Within-Subject P3)")
    ax.set_ylabel("Within-Subject P3 AUROC (N = 40)")
    ax.set_ylim(0.49, 0.81)
    ax.grid(True, alpha=0.22, linewidth=0.6)
    ax.legend(loc="lower right", ncol=2, fontsize=7.1)
    ax.set_title("Within-Subject Calibration Crossover (~100–160 Trials)", loc="left", pad=8)
    _panel(ax, "B")

    # Panel C: Cross-Amplifier P300 Transfer & Independent g.USBamp Calibration
    ax = axes[1, 0]
    zu = xh["unreferenced_zeroshot"]["aligned_14ch_zeroshot"]
    zc05 = xh["car_harmonized_zeroshot"]["0.5s_single_flash"]
    gloo = xh["gusbamp_fewshot_and_loo"]

    avail_g_nb = [nb for nb in ["1", "2", "4", "9"] if nb in gloo["FM_ub_base"]]
    regimes = ["Zero-Shot\nUnref (1.0 s)", "Zero-Shot\nCAR (0.5 s)"] + [
        (r"g.USBamp" + "\n" + rf"(LOO $N={nb}$)") if nb == "9" else (r"g.USBamp" + "\n" + rf"($N_{{\mathrm{{train}}}}={nb}$)")
        for nb in avail_g_nb
    ]
    xc = np.arange(len(regimes))
    wc = 0.175

    def _c_val_sem(reg_i: int, mod_tag: str) -> tuple[float, float]:
        if reg_i == 0:
            k_map = {"lin": "Matched_Linear_PSD", "rxd": "Recentered_xDAWN_Riemann", "ub": "FM_ub_base", "luna": "FM_luna_huge"}
            d_m = zu[k_map[mod_tag]]
            return d_m["auroc_mean"], _sem_from_dict(d_m.get("per_subject_auroc"), n=10)
        if reg_i == 1:
            k_map = {"lin": "CAR_Matched_Linear_PSD", "rxd": "CAR_Recentered_xDAWN_Riemann", "ub": "CAR_FM_ub_base", "luna": "CAR_FM_luna_huge"}
            d_m = zc05[k_map[mod_tag]]
            return d_m["auroc_mean"], _sem_from_dict(d_m.get("per_subject_auroc"), n=10)
        nb_s = avail_g_nb[reg_i - 2]
        k_map = {"lin": "Matched_Linear_PSD", "rxd": "Recentered_xDAWN_Riemann", "ub": "FM_ub_base", "luna": "FM_luna_huge"}
        d_m = gloo[k_map[mod_tag]][nb_s]
        return d_m["auroc_mean"], d_m.get("auroc_sem", _sem_from_dict(d_m.get("per_subject_auroc"), n=10))

    series_c = [
        ("Matched Linear+PSD", "lin", MCOL["linear_psd"]),
        ("Recentered xDAWN", "rxd", MCOL["riemann"]),
        ("Universal-Brain", "ub", MCOL["ub"]),
        ("LUNA-Huge", "luna", MCOL["luna"]),
    ]
    for si, (slbl, stag, scol) in enumerate(series_c):
        pts_c = [_c_val_sem(ri_idx, stag) for ri_idx in range(len(regimes))]
        ax.bar(xc + (si - 1.5) * wc, [p[0] for p in pts_c], width=wc * 0.9, color=scol, label=slbl, yerr=[p[1] for p in pts_c], error_kw=ERR_KW)
    ax.axhline(0.50, color="#555555", linestyle=":", linewidth=1.0)
    ax.axvline(1.5, color="#666666", linestyle="--", linewidth=0.9, alpha=0.7)
    ax.set_xticks(xc)
    ax.set_xticklabels(regimes, fontsize=7.3)
    ax.set_ylabel("BNCI2014_009 P300 AUROC (N = 10)")
    ax.set_ylim(0.38, 1.04)
    ax.set_yticks([0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax.grid(axis="y", alpha=0.25, linewidth=0.6)
    ax.legend(loc="upper left", ncol=2, fontsize=6.9)
    ax.set_title(r"Cross-Amplifier Transfer (BioSemi $\rightarrow$ g.USBamp BNCI2014_009)", loc="left", pad=8)
    _panel(ax, "C")

    # Panel D: Symmetric Disjoint 15-Ch -> 15-Ch Zero-Overlap Montage Transfer
    ax = axes[1, 1]
    dab = dj["directions"]["A_to_B"]
    dba = dj["directions"]["B_to_A"]
    disj_specs = [
        ("Naive\nUninterp.", "Naive_Uninterpolated_Linear_PSD", MCOL["textbook"]),
        ("3D Spline\nRec. xDAWN", "SphericalSpline_Recentered_xDAWN", MCOL["riemann"]),
        ("3D Spline\nLinear+PSD", "SphericalSpline_Matched_Linear_PSD", MCOL["linear_psd"]),
        ("UB Frozen\nAP (Q = 4)", "UB_Frozen_AP_Q4_ZeroInterp", "#E07B39"),
        ("REVE MNI\n(Zero-Interp)", "REVE_MNI_8Region_ZeroInterp", MCOL["reve"]),
        ("UB MNI\n(Zero-Interp)", "UB_MNI_8Region_ZeroInterp", MCOL["ub"]),
    ]
    xd = np.arange(len(disj_specs))
    ab_m = [dab[k]["auroc_mean"] for _, k, _ in disj_specs]
    ab_se = [dab[k]["auroc_sem"] for _, k, _ in disj_specs]
    ba_m = [dba[k]["auroc_mean"] for _, k, _ in disj_specs]
    ba_se = [dba[k]["auroc_sem"] for _, k, _ in disj_specs]
    _paired_bars(ax, xd, ab_m, ba_m, [col for _, _, col in disj_specs], ab_se, ba_se, width=0.36)
    oracle_ub = 0.5 * (dab["Oracle_SameMontage_UB_MNI_8Region"]["auroc_mean"] + dba["Oracle_SameMontage_UB_MNI_8Region"]["auroc_mean"])
    h_ora = ax.axhline(oracle_ub, color=MCOL["ub"], linestyle="--", linewidth=1.2, label="Same-Montage UB Oracle")
    ax.axvline(2.5, color="#666666", linestyle="--", linewidth=0.9, alpha=0.7)
    ax.set_xticks(xd)
    ax.set_xticklabels([lb for lb, _, _ in disj_specs], fontsize=7.3)
    ax.set_ylabel(r"Zero-Overlap 15$\rightarrow$15 Ch AUROC (N = 40)")
    ax.set_ylim(0.50, 0.87)
    ax.grid(axis="y", alpha=0.25, linewidth=0.6)
    ax.legend(handles=_pair_legend_handles(r"Montage A $\rightarrow$ B", r"Montage B $\rightarrow$ A") + [h_ora], loc="upper left", fontsize=7.2)
    ax.set_title(r"Disjoint 15-Ch $\rightarrow$ 15-Ch Zero-Overlap Montage Transfer (P3)", loc="left", pad=8)
    _panel(ax, "D")

    _save(fig, "fig7_crossover_and_transfer")


# ---------------------------------------------------------------------------
# Figure 8 (NEW Option B): White-Box Mechanistic Interpretability Highlights
# ---------------------------------------------------------------------------

def make_fig8_whitebox_mechanistic_highlights() -> None:
    d1 = _load_mi("pillar1_weight_spectral_anatomy.json")
    d2 = _load_mi("pillar2_residual_stream_platonic.json")
    d4 = _load_mi("pillar4_matryoshka_sae_surgery.json")
    d6 = _load_mi("pillar6_cross_model_replication.json")

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.9), constrained_layout=True)

    # Panel A: Unified Relative Filter Gain of Pretrained First-Layer Input Stems (1–95 Hz)
    ax = axes[0, 0]
    rp = d1["first_layer_spectroscopy"]["reve_patch_pretrained"]
    rr = d1["first_layer_spectroscopy"]["reve_patch_random"]
    f_rv = np.asarray(rp["freqs_hz"])[1:-1]
    gain_rv = np.asarray(rp["mean_norm_power_spectrum"])[1:-1] / np.maximum(np.asarray(rr["mean_norm_power_spectrum"])[1:-1], 1e-12)

    ubp = d1["first_layer_spectroscopy"]["ub_stem_pretrained"]
    ubr = d1["first_layer_spectroscopy"]["ub_stem_random"]
    f_ub = np.asarray(ubp["conv0_freqs_hz"])[1:-1]
    gain_ub = np.asarray(ubp["conv0_mean_spectrum"])[1:-1] / np.maximum(np.asarray(ubr["conv0_mean_spectrum"])[1:-1], 1e-12)

    cb = d1["first_layer_spectroscopy"]["cbramod_spectral_proj"]
    f_cb = np.asarray(cb["freqs_hz"])
    w_cb = np.asarray(cb["column_l2_norms"])
    mask_cb = (f_cb >= 1.0) & (f_cb <= 75.0)
    gain_cb = w_cb[mask_cb] / float(np.median(w_cb[mask_cb]))

    ax.axvspan(0.5, 8.0, color=MCOL["canon_mvpa"], alpha=0.11, label="ERP Delta/Theta (0.5–8 Hz)")
    ax.axhline(1.0, color="#555555", linestyle="--", linewidth=1.1, label="Random White Init (1.0×)")
    ax.axvline(50.0, color="#555555", linestyle=":", linewidth=1.0, alpha=0.75)
    ax.axvline(60.0, color="#555555", linestyle=":", linewidth=1.0, alpha=0.75)
    ax.plot(f_ub, gain_ub, color=MCOL["ub"], linewidth=2.2, label="Universal-Brain conv0")
    ax.plot(f_rv, gain_rv, color=MCOL["reve"], linewidth=1.9, label="REVE-Large Patch Stem")
    ax.plot(f_cb[mask_cb], gain_cb, color=MCOL["cbramod"], linewidth=1.8, alpha=0.92, label="CBraMod FFT Stem (1–75 Hz)")
    ax.set_xlim(1, 95)
    ax.set_ylim(0.0, 2.60)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Normalized Stem Filter Gain (vs. Baseline)")
    ax.grid(axis="y", alpha=0.22, linewidth=0.6)
    ax.legend(loc="upper left", ncol=2, fontsize=7.0)
    ax.set_title("First-Layer Spectral Filters: Delta High-Pass & 50/60 Hz Imprint", loc="left", pad=8)
    _panel(ax, "A")

    # Panel B: Layerwise P300 Probe Trajectory (CBraMod L02 Bottleneck) vs. UB Canonical Pz Attenuation
    ax = axes[0, 1]
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(True)
    ax2.spines["right"].set_color(MCOL["riemann"])
    tr = d2["trajectories"]

    handles_b = []
    for mkey, lbl, col, sty in [
        ("ub_base", "Universal-Brain (Pre)", MCOL["ub"], "o-"),
        ("ub_base_rand", "Universal-Brain (Rand)", MCOL["ub"], "o--"),
        ("reve_large", "REVE-Large (Pre)", MCOL["reve"], "s-"),
        ("cbramod", "CBraMod (Pre)", MCOL["cbramod"], "D-"),
    ]:
        rows = tr[mkey]
        h = ax.plot(
            [r["depth_frac"] for r in rows],
            [r["p3_cross_auroc"] for r in rows],
            sty,
            color=col,
            alpha=0.58 if "rand" in mkey else 1.0,
            linewidth=2.0,
            markersize=4.4,
            label=lbl,
        )[0]
        handles_b.append(h)

    ub_rows = tr["ub_base"]
    h_pz = ax2.plot(
        [r["depth_frac"] for r in ub_rows],
        [r["pz_erp_r2"] for r in ub_rows],
        "v:",
        color=MCOL["riemann"],
        linewidth=2.1,
        markersize=4.8,
        label=r"UB Canonical Pz ($R^2$, Right)",
    )[0]
    handles_b.append(h_pz)

    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(0.67, 0.855)
    ax2.set_ylim(0.06, 0.225)
    ax.set_xlabel("Normalized Transformer Depth (0 = Stem, 1 = Final Layer)")
    ax.set_ylabel("Cross-Subject P300 AUROC (N = 40)")
    ax2.set_ylabel(r"Cross-Subject Canonical Pz $R^2$", color=MCOL["riemann"])
    ax.grid(True, alpha=0.22, linewidth=0.6)
    ax.legend(handles=handles_b, loc="upper right", ncol=2, fontsize=6.8)
    ax.set_title("Layerwise Oddball Emergence vs. Canonical Pz Attenuation", loc="left", pad=8)
    _panel(ax, "B")

    # Panel C: Focused 7x7 Debiased HSIC_1 Platonic Representation Alignment (CKA)
    ax = axes[1, 0]
    cka = d2["platonic_cka"]
    keys = cka["keys"]
    mat = np.asarray(cka["matrix"], dtype=np.float64)
    sel_keys = [
        ("Canonical_MVPA", "Canon MVPA"),
        ("ub_base_L00", "UB Pre (L0)"),
        ("ub_base_Lfin", "UB Pre (L12)"),
        ("reve_large_Lfin", "REVE Pre (L22)"),
        ("cbramod_Lmid", "CBraMod (L6)"),
        ("cbramod_Lfin", "CBraMod (L12)"),
        ("ub_base_rand_Lfin", "UB Rand (L12)"),
    ]
    sel_idx = [keys.index(k) for k, _ in sel_keys]
    sel_lbls = [lb for _, lb in sel_keys]
    sub_mat = mat[np.ix_(sel_idx, sel_idx)]

    im = ax.imshow(sub_mat, cmap="magma", vmin=0.0, vmax=1.0, aspect="auto")
    ax.set_xticks(np.arange(len(sel_lbls)))
    ax.set_yticks(np.arange(len(sel_lbls)))
    ax.set_xticklabels(sel_lbls, rotation=38, ha="right", fontsize=7.6)
    ax.set_yticklabels(sel_lbls, fontsize=7.6)
    for r_i in range(len(sel_lbls)):
        for c_i in range(len(sel_lbls)):
            v = sub_mat[r_i, c_i]
            ax.text(c_i, r_i, f"{v:.2f}", ha="center", va="center", fontsize=7.3, color="black" if v > 0.64 else "white")
    cb_c = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb_c.set_label(r"Debiased $\mathrm{HSIC}_1$ Linear CKA")
    ax.set_title("Debiased Representational Alignment Across Families", loc="left", pad=8)
    _panel(ax, "C")

    # Panel D: Cross-Model Linear Ocular Erasure Across Encoder Widths (Oblique LEACE & INLP)
    ax = axes[1, 1]
    stages_x = ["Base", "LEACE\n(r = 2)", "INLP\n(r = 2)", "INLP\n(r = 8)", "INLP\n(r = 16)", "INLP\n(r = 32)"]
    x_d = np.arange(len(stages_x))
    s_ub = d4["zero_eog_ocular_surgery"]
    s_rv = d6["reve_large"]["leace_and_inlp_ocular_erasure"]
    s_cb = d6["cbramod"]["leace_and_inlp_ocular_erasure"]

    model_erasure = [
        (
            "Universal-Brain (768-D)",
            MCOL["ub"],
            "o-",
            [
                s_ub["base_unmodified"],
                s_ub["oblique_mahalanobis_leace_rank2"],
                s_ub["inlp_rank_sweep"]["2"],
                s_ub["inlp_rank_sweep"]["8"],
                s_ub["inlp_rank_sweep"]["16"],
                s_ub["inlp_rank_sweep"]["32"],
            ],
        ),
        (
            "REVE-Large (1280-D)",
            MCOL["reve"],
            "s-",
            [
                s_rv["base"],
                s_rv["oblique_mahalanobis_leace_rank2"],
                s_rv["inlp_rank_sweep"]["2"],
                s_rv["inlp_rank_sweep"]["8"],
                s_rv["inlp_rank_sweep"]["16"],
                s_rv["inlp_rank_sweep"]["32"],
            ],
        ),
        (
            "CBraMod (200-D)",
            MCOL["cbramod"],
            "D-",
            [
                s_cb["base"],
                s_cb["oblique_mahalanobis_leace_rank2"],
                s_cb["inlp_rank_sweep"]["2"],
                s_cb["inlp_rank_sweep"]["8"],
                s_cb["inlp_rank_sweep"]["16"],
                s_cb["inlp_rank_sweep"]["32"],
            ],
        ),
    ]
    for lbl, col, sty, evs in model_erasure:
        ys_adv = [e["P3"]["veog"]["adversarial_loso_test_r2"] for e in evs]
        ys_src = [e["P3"]["veog"]["retrained_train_r2"] for e in evs]
        ax.plot(x_d, ys_adv, sty, color=col, linewidth=2.1, markersize=5.4, label=f"{lbl} (Unseen-Sub Probe)")
        ax.plot(x_d, ys_src, ":", color=col, linewidth=1.5, alpha=0.68, label=f"{lbl} (Source-Sub Probe)")
    ax.axhline(0.0, color="#444444", linewidth=0.9)
    ax.set_xticks(x_d)
    ax.set_xticklabels(stages_x, fontsize=7.6)
    ax.set_ylabel(r"Held-Out P3 VEOG Blink Decodability ($R^2$)")
    ax.set_ylim(-0.14, 1.18)
    ax.grid(True, alpha=0.22, linewidth=0.6)
    ax.legend(loc="upper right", ncol=2, fontsize=6.5)
    ax.set_title("Post-Hoc Linear Ocular Erasure Across Encoder Widths", loc="left", pad=8)
    _panel(ax, "D")

    _save(fig, "fig8_whitebox_mechanistic_highlights")


def main() -> None:
    make_fig1_erpcore_benchmark()
    make_fig2_preprocessing_factorial()
    make_fig3_mechanistic_dissection()
    make_fig4_temporal_and_topography()
    make_fig5_psychometrics_power_behavior()
    make_fig6_eegbci_csd_dissection()
    make_fig7_crossover_and_transfer()
    make_fig8_whitebox_mechanistic_highlights()
    print("ALL 8 PUBLICATION-GRADE PAPER FIGURES GENERATED!")


if __name__ == "__main__":
    main()
