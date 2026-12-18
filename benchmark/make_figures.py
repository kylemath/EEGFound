"""Generate clean, publication-grade scientific figures for the EEG Foundation Model skeptical audit.

Strictly adheres to clean-scientific-figures design standards:
- Zero floating text boxes or statistical callouts inside plot canvases.
- Concise series-name-only legends positioned with zero data overlap and generous headroom.
- Despined axes, colorblind-safe palette, 300 DPI PNG + vector PDF outputs.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RESULTS_DIR = Path("/Users/fulkanjou/EEGFound/results")
CACHE_DIR = RESULTS_DIR / "cache"
FIG_DIR = RESULTS_DIR / "figures"
ARTIFACT_DIR = Path("/Users/fulkanjou/.gemini/antigravity/brain/32b2c19b-ebaa-4786-8651-cc80fad9b34a")

# Clean publication styling
plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.2,
        "legend.frameon": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.9,
        "savefig.dpi": 300,
    }
)

# Colorblind-safe palette
COL = {
    "human_1": "#8C8C8C",
    "human_mvpa": "#1F77B4",
    "matched_psd": "#0072B2",
    "xdawn": "#009E73",
    "eegnet": "#56B4E9",
    "ub": "#D55E00",
    "reve": "#CC79A7",
    "luna": "#E69F00",
    "cbramod": "#882255",
    "labram": "#AA4499",
    "rand": "#BBBBBB",
    "scr": "#D55E00",
    "pre": "#999999",
}


def add_panel_label(ax: plt.Axes, letter: str) -> None:
    ax.text(
        -0.13,
        1.08,
        letter,
        transform=ax.transAxes,
        fontsize=12,
        fontweight="bold",
        va="top",
        ha="left",
    )


def save_fig(fig: plt.Figure, stem: str) -> Path:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    png_path = FIG_DIR / f"{stem}.png"
    pdf_path = FIG_DIR / f"{stem}.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    # Also copy PNG to artifact directory so it can be embedded directly in markdown artifacts
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(png_path, ARTIFACT_DIR / f"{stem}.png")
    plt.close(fig)
    print(f"Saved {png_path} (+ PDF & artifact copy)")
    return png_path


def make_fig1_erpcore_overview() -> None:
    tasks = ["P3", "N170", "ERN", "LRP"]
    task_labels = ["P3 (Unseen)", "N170", "ERN", "LRP"]
    data = {t: json.loads((RESULTS_DIR / f"erpcore_{t}_results.json").read_text()) for t in tasks}

    model_order = [
        ("Human_1Feat_Scalar", "Human 1-Feat", COL["human_1"]),
        ("Human_MVPA_LDA", "Human MVPA", COL["human_mvpa"]),
        ("Matched_MVPA_PSD_LR", "Matched MVPA+PSD", COL["matched_psd"]),
        ("Matched_xDAWN_Riemann", "xDAWN+Riemann", COL["xdawn"]),
        ("EEGNet_Scratch", "EEGNet (2.5k)", COL["eegnet"]),
        ("FM_ub_base_struct", "UB-Base (85M)", COL["ub"]),
        ("FM_reve_large_struct", "REVE-Large (390M)", COL["reve"]),
        ("FM_luna_huge_struct", "LUNA-Huge (312M)", COL["luna"]),
        ("FM_cbramod_struct", "CBraMod (4.9M)", COL["cbramod"]),
        ("FM_labram_struct", "LaBraM (5.8M)", COL["labram"]),
    ]

    fig = plt.figure(figsize=(13.5, 9.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1.0], hspace=0.38, wspace=0.28)

    # Panel A & B: Cross-Subject and Within-Subject AUROC across all 4 ERP CORE tasks
    for panel_idx, (mode, title, letter) in enumerate(
        [
            ("cross_subject", "Cross-Subject Decoding (Unseen Participants)", "A"),
            ("within_subject", "Within-Subject Decoding (5-Fold Stratified CV)", "B"),
        ]
    ):
        ax = fig.add_subplot(gs[0, panel_idx])
        x = np.arange(len(tasks))
        n_m = len(model_order)
        width = 0.82 / n_m
        for j, (mkey, mlabel, mcol) in enumerate(model_order):
            vals = [data[t]["models"][mkey][mode]["auroc_mean"] for t in tasks]
            stds = [data[t]["models"][mkey][mode]["auroc_std"] / np.sqrt(data[t]["n_subjects"]) for t in tasks]
            offs = x - 0.41 + (j + 0.5) * width
            hatch = "//" if mkey.startswith("FM_") else None
            ax.bar(
                offs,
                vals,
                width=width * 0.9,
                yerr=stds,
                color=mcol,
                edgecolor="white",
                linewidth=0.4,
                hatch=hatch,
                error_kw={"elinewidth": 0.7, "ecolor": "#333333", "capsize": 1.2},
                label=mlabel if panel_idx == 0 else None,
                alpha=0.92,
            )
        ax.axhline(0.5, color="#888888", linestyle=":", linewidth=0.9)
        ax.set_xticks(x)
        ax.set_xticklabels(task_labels)
        ax.set_ylabel("Single-Trial AUROC")
        ax.set_ylim(0.45, 1.04)
        ax.set_title(title, loc="left", pad=8)
        ax.grid(axis="y", alpha=0.25, linewidth=0.6)
        add_panel_label(ax, letter)

    # Shared clean legend above Panels A & B (zero overlap with bars!)
    handles, labels = fig.axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.995),
        ncol=5,
        columnspacing=1.1,
        handletextpad=0.45,
        frameon=False,
    )

    # Panel C: Readout Sensitivity (Mean-Pool vs Attentive-Pool vs Structured Probe) on P3 & N170
    ax_c = fig.add_subplot(gs[1, 0])
    fm_pairs = [
        ("P3\nUB-Base", "P3", "ub_base"),
        ("P3\nREVE-L", "P3", "reve_large"),
        ("P3\nLUNA-H", "P3", "luna_huge"),
        ("N170\nUB-Base", "N170", "ub_base"),
        ("N170\nREVE-L", "N170", "reve_large"),
        ("N170\nLUNA-H", "N170", "luna_huge"),
    ]
    xc = np.arange(len(fm_pairs))
    w_c = 0.25
    mean_v = [data[t]["models"][f"FM_{m}_mean"]["cross_subject"]["auroc_mean"] for _, t, m in fm_pairs]
    attn_v = [data[t]["models"][f"FM_{m}_attn"]["cross_subject"]["auroc_mean"] for _, t, m in fm_pairs]
    str_v = [data[t]["models"][f"FM_{m}_struct"]["cross_subject"]["auroc_mean"] for _, t, m in fm_pairs]

    ax_c.bar(xc - w_c, mean_v, width=w_c * 0.9, color="#BBBBBB", label="Global Mean-Pool")
    ax_c.bar(xc, attn_v, width=w_c * 0.9, color="#56B4E9", label="Attentive-Pool Probe")
    ax_c.bar(xc + w_c, str_v, width=w_c * 0.9, color="#D55E00", label="Spatiotemporal Struct Probe")
    ax_c.axhline(0.5, color="#888888", linestyle=":", linewidth=0.9)
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels([lbl for lbl, _, _ in fm_pairs], fontsize=8.0)
    ax_c.set_ylabel("Cross-Subject AUROC")
    ax_c.set_ylim(0.48, 0.92)
    ax_c.set_title("Foundation Model Readout Collapse Under Pooling", loc="left", pad=8)
    ax_c.grid(axis="y", alpha=0.25, linewidth=0.6)
    ax_c.legend(loc="upper right", ncol=1)
    add_panel_label(ax_c, "C")

    # Panel D: Human ERP Interpretability — Grand-Average P3 Difference & Time-Resolved MVPA
    ax_d = fig.add_subplot(gs[1, 1])
    hc_p3 = np.load(CACHE_DIR / "erpcore_P3_human.npz", allow_pickle=True)
    t200 = hc_p3["times_200"] * 1000.0
    t50 = hc_p3["times_50"] * 1000.0
    diff_wave = hc_p3["ga_sub_1"] - hc_p3["ga_sub_0"]  # Target - NonTarget at Pz (uV)
    diff_mu = diff_wave.mean(axis=0)
    diff_se = diff_wave.std(axis=0, ddof=1) / np.sqrt(diff_wave.shape[0])

    ax_d.axvspan(300, 600, color="#009E73", alpha=0.10, ymax=0.72, label="Canonical P300 Window")
    ax_d.axvline(0, color="#444444", linestyle="--", linewidth=0.8, ymax=0.72)
    ax_d.axvline(500, color="#D55E00", linestyle=":", linewidth=0.9, ymax=0.72, label="UB 500 ms Patch Edge")
    ax_d.plot(t200, diff_mu, color="#1F77B4", linewidth=1.8, label="Pz Target − NonTarget (µV)")
    ax_d.fill_between(t200, diff_mu - diff_se, diff_mu + diff_se, color="#1F77B4", alpha=0.20)
    ax_d.set_xlabel("Time Relative to Stimulus Onset (ms)")
    ax_d.set_ylabel("ERP Difference Amplitude (µV)", color="#1F77B4")
    ax_d.tick_params(axis="y", labelcolor="#1F77B4")
    ax_d.set_xlim(-200, 800)
    ax_d.set_ylim(-2.5, 13.5)
    ax_d.set_yticks([-2, 0, 2, 4, 6, 8, 10])

    ax_d2 = ax_d.twinx()
    ax_d2.spines["top"].set_visible(False)
    ax_d2.plot(
        t50, hc_p3["tr_mvpa_within"], color="#D55E00", linewidth=1.7, linestyle="-", label="Time-Resolved MVPA AUROC"
    )
    ax_d2.axhline(0.5, color="#999999", linestyle=":", linewidth=0.7)
    ax_d2.set_ylabel("Within-Subject MVPA AUROC", color="#D55E00")
    ax_d2.tick_params(axis="y", labelcolor="#D55E00")
    ax_d2.set_ylim(0.44, 0.96)
    ax_d2.set_yticks([0.5, 0.6, 0.7, 0.8])

    # Combined legend in clean top headroom band (zero line overlap!)
    h1, lb1 = ax_d.get_legend_handles_labels()
    h2, lb2 = ax_d2.get_legend_handles_labels()
    ax_d.legend(h1 + h2, lb1 + lb2, loc="upper center", ncol=2, fontsize=7.3, columnspacing=0.9)
    ax_d.set_title("Physiological Timing: P3 ERP & 20 ms MVPA", loc="left", pad=8)
    add_panel_label(ax_d, "D")

    fig.subplots_adjust(top=0.90)
    save_fig(fig, "fig1_erpcore_overview")


def make_fig2_skeptical_audits() -> None:
    st = json.loads((RESULTS_DIR / "skeptical_stress_tests.json").read_text())
    p3 = json.loads((RESULTS_DIR / "erpcore_P3_results.json").read_text())

    fig, axes = plt.subplots(2, 2, figsize=(13.0, 9.0))
    plt.subplots_adjust(hspace=0.38, wspace=0.28)

    # Panel A: Test S1 — Pretrained vs Frozen Random Weights (P3 & N170 Cross-Subject & Within-Subject)
    ax = axes[0, 0]
    items = [
        ("P3 Cross\nUB-Base", "s1_random_init_P3", "ub_base", "cross"),
        ("P3 Within\nUB-Base", "s1_random_init_P3", "ub_base", "within"),
        ("P3 Cross\nREVE-L", "s1_random_init_P3", "reve_large", "cross"),
        ("P3 Within\nREVE-L", "s1_random_init_P3", "reve_large", "within"),
        ("N170 Cross\nREVE-L", "s1_random_init_N170", "reve_large", "cross"),
        ("N170 Cross\nUB-Base", "s1_random_init_N170", "ub_base", "cross"),
        ("P3 Cross\nLUNA-H", "s1_random_init_P3", "luna_huge", "cross"),
    ]
    x = np.arange(len(items))
    w = 0.36
    pre_vals = [st[sk]["pairs"][mk]["struct"][f"pretrained_{md}"] for _, sk, mk, md in items]
    rnd_vals = [st[sk]["pairs"][mk]["struct"][f"random_{md}"] for _, sk, mk, md in items]

    ax.bar(x - w / 2, rnd_vals, width=w * 0.92, color="#BDBDBD", label="Frozen Random Weights")
    ax.bar(x + w / 2, pre_vals, width=w * 0.92, color="#D55E00", label="Pretrained Foundation Model")
    ax.axhline(
        p3["models"]["Matched_MVPA_PSD_LR"]["cross_subject"]["auroc_mean"],
        color="#0072B2",
        linestyle="--",
        linewidth=1.1,
        label="Matched MVPA+PSD (P3 Cross)",
    )
    ax.set_xticks(x)
    ax.set_xticklabels([lb for lb, _, _, _ in items], fontsize=7.8)
    ax.set_ylabel("Single-Trial AUROC (Struct Probe)")
    ax.set_ylim(0.55, 0.92)
    ax.grid(axis="y", alpha=0.25, linewidth=0.6)
    ax.legend(loc="upper right", fontsize=7.8)
    ax.set_title("Random-Init Control: Pretraining vs. Random Projection", loc="left", pad=8)
    add_panel_label(ax, "A")

    # Panel B: Test S2 — Parameter Scaling Curves (8.5 Orders of Magnitude on Unseen ERP CORE P3)
    ax = axes[0, 1]
    sc = st["s2_scaling_P3"]["models"]
    ub_k = ["ub_xtiny", "ub_tiny", "ub_small", "ub_base"]
    reve_k = ["reve_base", "reve_large"]
    luna_k = ["luna_base", "luna_huge"]

    ax.plot(
        [sc[k]["n_params"] for k in ub_k],
        [sc[k]["struct_cross"] for k in ub_k],
        "o-",
        color=COL["ub"],
        linewidth=2.0,
        markersize=6.5,
        label="Universal Brain (Cross)",
    )
    ax.plot(
        [sc[k]["n_params"] for k in ub_k],
        [sc[k]["struct_within"] for k in ub_k],
        "o--",
        color=COL["ub"],
        linewidth=1.4,
        markersize=5.5,
        alpha=0.75,
        label="Universal Brain (Within)",
    )
    ax.plot(
        [sc[k]["n_params"] for k in reve_k],
        [sc[k]["struct_cross"] for k in reve_k],
        "s-",
        color=COL["reve"],
        linewidth=2.0,
        markersize=6.5,
        label="REVE (Cross)",
    )
    ax.plot(
        [sc[k]["n_params"] for k in luna_k],
        [sc[k]["struct_cross"] for k in luna_k],
        "^-",
        color=COL["luna"],
        linewidth=2.0,
        markersize=6.5,
        label="LUNA (Cross)",
    )
    # Classical baselines on the same parameter axis
    ax.scatter(
        [1],
        [p3["models"]["Human_1Feat_Scalar"]["cross_subject"]["auroc_mean"]],
        marker="D",
        s=55,
        color=COL["human_1"],
        zorder=5,
        label="Human 1-Feat (1 param)",
    )
    ax.scatter(
        [1680],
        [p3["models"]["Matched_MVPA_PSD_LR"]["cross_subject"]["auroc_mean"]],
        marker="*",
        s=110,
        color=COL["matched_psd"],
        zorder=6,
        label="Matched MVPA+PSD (1.7k)",
    )
    ax.axhline(
        p3["models"]["Matched_MVPA_PSD_LR"]["cross_subject"]["auroc_mean"],
        color=COL["matched_psd"],
        linestyle=":",
        linewidth=1.0,
        alpha=0.7,
    )
    ax.set_xscale("log")
    ax.set_xlim(0.5, 1.2e9)
    ax.set_ylim(0.58, 0.87)
    ax.set_xlabel("Model Parameters (Log Scale)")
    ax.set_ylabel("Unseen ERP CORE P3 AUROC")
    ax.grid(True, which="major", alpha=0.22, linewidth=0.6)
    ax.legend(loc="upper left", ncol=2, fontsize=7.5)
    ax.set_title("Scaling Across 8.5 Orders of Magnitude (Unseen P3)", loc="left", pad=8)
    add_panel_label(ax, "B")

    # Panel C: Test S6 — Real ERP vs Fourier Phase-Scrambled (Zero ERP!) vs Pre-Stimulus Negative Control
    ax = axes[1, 0]
    s6 = st["s6_temporal_blink_P3"]
    ps_models = [
        ("Human MVPA\n(0.1-30 Hz)", "Human_MVPA_LDA", p3["models"]["Human_MVPA_LDA"]["cross_subject"]["auroc_mean"]),
        ("xDAWN+\nRiemann", "xDAWN_Riemann_LR", p3["models"]["xDAWN_Riemann_LR"]["cross_subject"]["auroc_mean"]),
        ("LUNA-Huge\n(156 ms patch)", "FM_luna_huge_struct", p3["models"]["FM_luna_huge_struct"]["cross_subject"]["auroc_mean"]),
        ("UB-Base\n(500 ms patch)", "FM_ub_base_struct", p3["models"]["FM_ub_base_struct"]["cross_subject"]["auroc_mean"]),
        ("REVE-Large\n(1000 ms patch)", "FM_reve_large_struct", p3["models"]["FM_reve_large_struct"]["cross_subject"]["auroc_mean"]),
    ]
    xc = np.arange(len(ps_models))
    wc = 0.25
    real_v = [v for _, _, v in ps_models]
    scr_v = [s6["phase_scrambled_control"][k] for _, k, _ in ps_models]
    pre_v = [s6["prestimulus_control"].get(k, np.nan) for _, k, _ in ps_models]

    ax.bar(xc - wc, real_v, width=wc * 0.9, color="#0072B2", label="Intact ERP Signal")
    ax.bar(xc, scr_v, width=wc * 0.9, color="#E69F00", label="Phase-Scrambled (Zero ERP)")
    # Plot pre-stimulus control bars where measured
    pre_x = [i + wc for i, v in enumerate(pre_v) if not np.isnan(v)]
    pre_y = [v for v in pre_v if not np.isnan(v)]
    ax.bar(pre_x, pre_y, width=wc * 0.9, color="#BBBBBB", label="Pre-Stimulus [-1, 0 s]")
    ax.axhline(0.5, color="#555555", linestyle="--", linewidth=0.9)
    ax.set_xticks(xc)
    ax.set_xticklabels([lb for lb, _, _ in ps_models], fontsize=8.0)
    ax.set_ylabel("Cross-Subject AUROC (P3)")
    ax.set_ylim(0.42, 0.90)
    ax.grid(axis="y", alpha=0.25, linewidth=0.6)
    ax.legend(loc="upper left", ncol=1, fontsize=7.8)
    ax.set_title("Phase-Scrambling Audit: ERP vs. Spectral Shortcuts", loc="left", pad=8)
    add_panel_label(ax, "C")

    # Panel D: Compute Time vs Accuracy Frontier on Unseen ERP CORE P3 (including 813s LoRA!)
    ax = axes[1, 1]
    pts = [
        ("Human 1-Feat", 0.1, p3["models"]["Human_1Feat_Scalar"]["cross_subject"]["auroc_mean"], COL["human_1"], "D"),
        ("Human MVPA (LDA)", 0.6, p3["models"]["Human_MVPA_LDA"]["cross_subject"]["auroc_mean"], COL["human_mvpa"], "o"),
        ("Matched MVPA+PSD", 2.3, p3["models"]["Matched_MVPA_PSD_LR"]["cross_subject"]["auroc_mean"], COL["matched_psd"], "*"),
        ("xDAWN+Riemann", 5.1, p3["models"]["Matched_xDAWN_Riemann"]["cross_subject"]["auroc_mean"], COL["xdawn"], "s"),
        ("EEGNet (2.5k)", 24.1, p3["models"]["EEGNet_Scratch"]["cross_subject"]["auroc_mean"], COL["eegnet"], "P"),
        (
            "UB-Base Struct",
            p3["models"]["FM_ub_base_struct"]["inference_s"] + p3["models"]["FM_ub_base_struct"]["cross_subject"]["elapsed_s"],
            p3["models"]["FM_ub_base_struct"]["cross_subject"]["auroc_mean"],
            COL["ub"],
            "o",
        ),
        (
            "REVE-Large Struct",
            p3["models"]["FM_reve_large_struct"]["inference_s"] + p3["models"]["FM_reve_large_struct"]["cross_subject"]["elapsed_s"],
            p3["models"]["FM_reve_large_struct"]["cross_subject"]["auroc_mean"],
            COL["reve"],
            "s",
        ),
        (
            "LUNA-Huge Struct",
            p3["models"]["FM_luna_huge_struct"]["inference_s"] + p3["models"]["FM_luna_huge_struct"]["cross_subject"]["elapsed_s"],
            p3["models"]["FM_luna_huge_struct"]["cross_subject"]["auroc_mean"],
            COL["luna"],
            "^",
        ),
        (
            "UB-Base LoRA (r=8)",
            st["s7_lora_P3"]["elapsed_s"],
            st["s7_lora_P3"]["auroc_mean"],
            "#000000",
            "X",
        ),
    ]
    for lbl, sec, auc, c, mk in pts:
        sz = 120 if mk == "*" else 72
        ax.scatter([sec], [auc], color=c, marker=mk, s=sz, zorder=5, label=lbl)
    ax.set_xscale("log")
    ax.set_xlim(0.06, 2000)
    ax.set_ylim(0.60, 0.85)
    ax.set_xlabel("Total Wall-Clock Runtime on Apple M4 Pro (Seconds, Log)")
    ax.set_ylabel("Cross-Subject AUROC (P3)")
    ax.grid(True, which="major", alpha=0.22, linewidth=0.6)
    ax.legend(loc="lower right", ncol=2, fontsize=7.3)
    ax.set_title("Compute-Accuracy Frontier Including LoRA Fine-Tuning", loc="left", pad=8)
    add_panel_label(ax, "D")

    save_fig(fig, "fig2_skeptical_audits")


def make_fig3_fewshot_and_breadth() -> None:
    st = json.loads((RESULTS_DIR / "skeptical_stress_tests.json").read_text())
    ne = json.loads((RESULTS_DIR / "non_erp_results.json").read_text())
    heog_path = RESULTS_DIR / "eegbci_heog_audit.json"
    heog = json.loads(heog_path.read_text()) if heog_path.exists() else None

    fig, axes = plt.subplots(2, 2, figsize=(13.0, 9.0))
    plt.subplots_adjust(hspace=0.38, wspace=0.28)

    # Panel A: Few-Shot Within-Subject Trials on Unseen P3
    ax = axes[0, 0]
    wc = st["s5_fewshot_P3"]["within_subject_n"]
    ns = [int(k) for k in wc["UB_Base_Struct"].keys()]
    series = [
        ("Human_1Feat", "Human 1-Feat", COL["human_1"], ":"),
        ("Human_MVPA_LDA", "Human MVPA", COL["xdawn"], "--"),
        ("Matched_MVPA_PSD", "Matched MVPA+PSD", COL["matched_psd"], "-"),
        ("UB_Base_Struct", "UB-Base (85M)", COL["ub"], "-"),
        ("REVE_Large_Struct", "REVE-Large (390M)", COL["reve"], "-"),
        ("LUNA_Huge_Struct", "LUNA-Huge (312M)", COL["luna"], "-."),
    ]
    for k, lbl, c, ls in series:
        ys = [wc[k][str(n)]["mean"] for n in ns]
        ax.plot(ns, ys, marker="o", markersize=4.8, linewidth=1.8, linestyle=ls, color=c, label=lbl)
    ax.set_xlabel("Labeled Training Trials per Subject")
    ax.set_ylabel("Within-Subject AUROC (P3)")
    ax.set_ylim(0.55, 0.89)
    ax.grid(alpha=0.22, linewidth=0.6)
    ax.legend(loc="upper left", ncol=2, fontsize=7.5)
    ax.set_title("Within-Subject Few-Shot Efficiency (Unseen P3)", loc="left", pad=8)
    add_panel_label(ax, "A")

    # Panel B: Few-Shot Cross-Subject Calibration Subjects on Unseen P3
    ax = axes[0, 1]
    cc = st["s5_fewshot_P3"]["cross_subject_k"]
    ks = [int(k) for k in cc["UB_Base_Struct"].keys()]
    for k, lbl, c, ls in series:
        ys = [cc[k][str(kv)]["mean"] for kv in ks]
        ax.plot(ks, ys, marker="s", markersize=4.8, linewidth=1.8, linestyle=ls, color=c, label=lbl)
    ax.set_xlabel("Number of Labeled Training Subjects")
    ax.set_ylabel("Cross-Subject AUROC (P3)")
    ax.set_xticks(ks)
    ax.set_ylim(0.55, 0.85)
    ax.grid(alpha=0.22, linewidth=0.6)
    ax.legend(loc="upper left", ncol=2, fontsize=7.5)
    ax.set_title("Cross-Subject Few-Shot Transfer (Unseen P3)", loc="left", pad=8)
    add_panel_label(ax, "B")

    # Panel C: Non-ERP Breadth (EEGBCI EO/EC, MNE Sample AudVis, SSVEP 12 vs 15 Hz)
    ax = axes[1, 0]
    breadth_tasks = [
        ("EO vs EC\n(Cross, N=20)", "EEGBCI_EO_EC", "cross_subject", "BandPower_PSD_LR", "Cov_Riemann_LR"),
        ("MNE AudVis\n(Within, N=1)", "MNE_Sample_AudVis", "within_subject", "Human_MVPA_LR", "xDAWN_Riemann_LR"),
        ("SSVEP 12/15Hz\n(Within, N=2)", "SSVEP_12_15Hz", "within_subject", "Human_Harmonic_PSD_LR", "Cov_Riemann_LR"),
    ]
    xb = np.arange(len(breadth_tasks))
    groups = [
        ("Best Human / PSD", COL["matched_psd"], None),
        ("Riemannian", COL["xdawn"], None),
        ("UB-Base (85M)", COL["ub"], "//"),
        ("REVE-Large (390M)", COL["reve"], "//"),
        ("LUNA-Huge (312M)", COL["luna"], "//"),
        ("CBraMod (4.9M)", COL["cbramod"], "//"),
    ]
    wb = 0.82 / len(groups)
    for j, (glbl, gcol, ghatch) in enumerate(groups):
        vals = []
        for _, tkey, md, hkey, rkey in breadth_tasks:
            ms = ne[tkey]["models"]
            if j == 0:
                vals.append(ms[hkey][md]["auroc_mean"])
            elif j == 1:
                vals.append(ms[rkey][md]["auroc_mean"])
            elif j == 2:
                vals.append(ms["FM_ub_base_struct"][md]["auroc_mean"])
            elif j == 3:
                vals.append(ms["FM_reve_large_struct"][md]["auroc_mean"])
            elif j == 4:
                vals.append(ms["FM_luna_huge_struct"][md]["auroc_mean"])
            elif j == 5:
                vals.append(ms["FM_cbramod_struct"][md]["auroc_mean"])
        offs = xb - 0.41 + (j + 0.5) * wb
        ax.bar(offs, vals, width=wb * 0.9, color=gcol, hatch=ghatch, edgecolor="white", linewidth=0.4, label=glbl)
    ax.axhline(0.5, color="#888888", linestyle=":", linewidth=0.9)
    ax.set_xticks(xb)
    ax.set_xticklabels([lb for lb, _, _, _, _ in breadth_tasks], fontsize=8.3)
    ax.set_ylabel("AUROC")
    ax.set_ylim(0.45, 1.18)
    ax.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax.grid(axis="y", alpha=0.25, linewidth=0.6)
    ax.legend(loc="upper right", ncol=2, fontsize=7.4)
    ax.set_title("Non-ERP EEG Paradigms: Oscillations, Evoked & SSVEP", loc="left", pad=8)
    add_panel_label(ax, "C")

    # Panel D: EEGBCI Motor Imagery HEOG Eye-Movement Shortcut Audit
    ax = axes[1, 1]
    if heog is not None:
        hdict = heog["broadband_vs_clean_8_30Hz"]
        fm_list = [
            ("UB-Base", "FM_ub_base_struct"),
            ("REVE-L", "FM_reve_large_struct"),
            ("LUNA-H", "FM_luna_huge_struct"),
            ("CBraMod", "FM_cbramod_struct"),
            ("LaBraM", "FM_labram_struct"),
        ]
        xd = np.arange(len(fm_list))
        wd = 0.35
        bb_v = [hdict[k]["broadband_cross"] for _, k in fm_list]
        cl_v = [hdict[k]["clean_8_30Hz_cross"] for _, k in fm_list]
        ax.bar(xd - wd / 2, bb_v, width=wd * 0.9, color="#D55E00", label="Broadband (Includes HEOG)")
        ax.bar(xd + wd / 2, cl_v, width=wd * 0.9, color="#009E73", label="Clean 8–30 Hz (No HEOG)")
        ax.axhline(
            hdict["Frontal_9ch_0.3_4Hz"]["cross"],
            color="#882255",
            linestyle="--",
            linewidth=1.2,
            label="Frontal 9ch 0.3–4 Hz (Eye)",
        )
        ax.axhline(
            heog["csp_lda_8_30Hz_cross"],
            color="#0072B2",
            linestyle=":",
            linewidth=1.3,
            label="CSP+LDA (Clean 8–30 Hz)",
        )
        ax.set_xticks(xd)
        ax.set_xticklabels([lb for lb, _ in fm_list])
        ax.set_ylabel("Cross-Subject AUROC (EEGBCI MI)")
        ax.set_ylim(0.45, 1.07)
        ax.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
        ax.grid(axis="y", alpha=0.25, linewidth=0.6)
        ax.legend(loc="upper right", ncol=2, fontsize=7.2)
        ax.set_title("EEGBCI Shortcut Audit: Broadband vs. Clean 8–30 Hz", loc="left", pad=8)
    add_panel_label(ax, "D")

    save_fig(fig, "fig3_fewshot_and_breadth")


def make_fig4_fairness_and_preprocessing() -> None:
    """Figure 4: 4-panel fairness & preprocessing audit (clean scientific style)."""
    fair = json.loads((RESULTS_DIR / "preprocessing_and_other_fms_fairness.json").read_text())
    pm = json.loads((RESULTS_DIR / "paper_matched_suite.json").read_text())
    heog = json.loads((RESULTS_DIR / "eegbci_heog_audit.json").read_text())
    p3_v1 = json.loads((RESULTS_DIR / "erpcore_P3_results.json").read_text())

    fig, axes = plt.subplots(2, 2, figsize=(13.0, 9.2), constrained_layout=True)

    # Panel A: 7-Stage Preprocessing Ladder vs. FMs on P3 (Within & Cross)
    ax = axes[0, 0]
    p1 = fair["part1_preprocessing_ladder"]["P3"]["pipelines"]
    stages = [
        ("P1 Raw\n0.1-30Hz", p1["P1_Raw_Minimal_0.1_30Hz"]["within_auroc"], p1["P1_Raw_Minimal_0.1_30Hz"]["cross_auroc"]),
        ("P2 Ref+\nBaseline", p1["P2_Canonical_Ref_Baseline"]["within_auroc"], p1["P2_Canonical_Ref_Baseline"]["cross_auroc"]),
        ("P3 Robust\nScaler", p1["P3_Broadband_RobustScaler"]["within_auroc"], p1["P3_Broadband_RobustScaler"]["cross_auroc"]),
        ("P4 EOG\nRegress", p1["P4_EOGRegression_Clean"]["within_auroc"], p1["P4_EOGRegression_Clean"]["cross_auroc"]),
        ("P5 FastICA\nClean", p1["P5_FastICA_OcularClean"]["within_auroc"], p1["P5_FastICA_OcularClean"]["cross_auroc"]),
        ("P6 CSD\nLaplacian", p1["P6_Surface_Laplacian_CSD"]["within_auroc"], p1["P6_Surface_Laplacian_CSD"]["cross_auroc"]),
        ("UB-Base\nRaw", p3_v1["models"]["FM_ub_base_struct"]["within_subject"]["auroc_mean"], p3_v1["models"]["FM_ub_base_struct"]["cross_subject"]["auroc_mean"]),
        ("UB-Base\n+EOGReg", p1["FM_ub_base_EOGReg_struct"]["within_auroc"], p1["FM_ub_base_EOGReg_struct"]["cross_auroc"]),
    ]
    xa = np.arange(len(stages))
    wa = 0.36
    ax.bar(xa - wa / 2, [s[1] for s in stages], width=wa * 0.9, color="#0072B2", label="Within-Subject")
    ax.bar(xa + wa / 2, [s[2] for s in stages], width=wa * 0.9, color="#D55E00", label="Cross-Subject")
    ax.axvline(5.5, color="#555555", linestyle="--", linewidth=0.9, alpha=0.7)
    ax.set_xticks(xa)
    ax.set_xticklabels([s[0] for s in stages], fontsize=7.6)
    ax.set_ylabel("Unseen ERP CORE P3 AUROC")
    ax.set_ylim(0.64, 0.84)
    ax.set_yticks([0.65, 0.70, 0.75, 0.80])
    ax.grid(axis="y", alpha=0.25, linewidth=0.6)
    ax.legend(loc="upper left", fontsize=7.8)
    ax.set_title("7-Stage Preprocessing Ladder vs. FMs (P3)", loc="left", pad=8)
    add_panel_label(ax, "A")

    # Panel B: Intended Adaptation (LP-FT / LP-LoRA / AP-FT) vs. Frozen Probes
    ax = axes[0, 1]
    p2 = fair["part2_other_fms_fairness"]["lpft_and_lplora"]["P3"]
    p4_s33 = fair["part4_ub_paper_matched_completion"]["nb_seed33_split"]
    models_b = [
        ("CBraMod\n(LP-FT)", p3_v1["models"]["FM_cbramod_struct"]["cross_subject"]["auroc_mean"], p2["cbramod_LP_FT"]["auroc_mean"]),
        ("LaBraM\n(LP-FT)", p3_v1["models"]["FM_labram_struct"]["cross_subject"]["auroc_mean"], p2["labram_LP_FT"]["auroc_mean"]),
        ("LUNA-H\n(LP-LoRA)", p3_v1["models"]["FM_luna_huge_struct"]["cross_subject"]["auroc_mean"], p2["luna_huge_LP_LoRA_r8"]["auroc_mean"]),
        ("REVE-L\n(LP-LoRA)", p3_v1["models"]["FM_reve_large_struct"]["cross_subject"]["auroc_mean"], p2["reve_large_LP_LoRA_r8"]["auroc_mean"]),
        ("UB-Base*\n(AP-FT)", p4_s33["UB_Base_ap_frozen"]["auroc_sub_mean"], p4_s33["UB_Base_ap_ft"]["auroc_sub_mean"]),
    ]
    xb = np.arange(len(models_b))
    wb = 0.35
    ax.bar(xb - wb / 2, [m[1] for m in models_b], width=wb * 0.9, color="#8DA0CB", label="Frozen Probe")
    ax.bar(xb + wb / 2, [m[2] for m in models_b], width=wb * 0.9, color="#009E73", label="Intended Adaptation")
    ax.axhline(p1["P3_Broadband_RobustScaler"]["cross_auroc"], color=COL["matched_psd"], linestyle="--", linewidth=1.2, label="Matched MVPA+PSD (16-sub)")
    ax.axhline(p4_s33["Matched_MVPA_PSD_LR"]["auroc_sub_mean"], color="#444444", linestyle=":", linewidth=1.2, label="Matched MVPA+PSD (Seed-33*)")
    ax.set_xticks(xb)
    ax.set_xticklabels([m[0] for m in models_b], fontsize=8.0)
    ax.set_ylabel("Cross-Subject P3 AUROC")
    ax.set_ylim(0.55, 0.83)
    ax.set_yticks([0.55, 0.60, 0.65, 0.70, 0.75, 0.80])
    ax.grid(axis="y", alpha=0.25, linewidth=0.6)
    ax.legend(loc="upper left", ncol=2, fontsize=7.2)
    ax.set_title("Frozen Probe vs. Intended LP-FT / LP-LoRA / AP-FT", loc="left", pad=8)
    add_panel_label(ax, "B")

    # Panel C: OOD-Free EEGBCI Motor Imagery Audit
    ax = axes[1, 0]
    p3_ood = fair["part3_ood_free_eegbci"]
    hdict = heog["broadband_vs_clean_8_30Hz"]
    fms_c = [
        ("UB-Base", "ub_base", "FM_ub_base_struct"),
        ("REVE-L", "reve_large", "FM_reve_large_struct"),
        ("LUNA-H", "luna_huge", "FM_luna_huge_struct"),
        ("CBraMod", "cbramod", "FM_cbramod_struct"),
        ("LaBraM", "labram", "FM_labram_struct"),
    ]
    xc = np.arange(len(fms_c))
    wc = 0.20
    ax.bar(xc - 1.5 * wc, [hdict[hk]["broadband_cross"] for _, _, hk in fms_c], width=wc * 0.9, color="#D55E00", label="Broadband Raw")
    ax.bar(xc - 0.5 * wc, [p3_ood["broadband_eog_regressed"][k]["cross"] for _, k, _ in fms_c], width=wc * 0.9, color="#E69F00", label="Broadband EOG-Reg")
    ax.bar(xc + 0.5 * wc, [p3_ood["broadband_sensorimotor_21ch"][k]["cross"] for _, k, _ in fms_c], width=wc * 0.9, color="#0072B2", label="Broadband 21ch Motor")
    ax.bar(xc + 1.5 * wc, [hdict[hk]["clean_8_30Hz_cross"] for _, _, hk in fms_c], width=wc * 0.9, color="#009E73", label="Clean 8-30 Hz")
    ax.axhline(p3_ood["CSP_LDA_sensorimotor_21ch"]["cross"], color="#333333", linestyle="--", linewidth=1.2, label="CSP+LDA (21ch Motor)")
    ax.set_xticks(xc)
    ax.set_xticklabels([lb for lb, _, _ in fms_c])
    ax.set_ylabel("Cross-Subject AUROC (EEGBCI MI)")
    ax.set_ylim(0.45, 1.02)
    ax.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax.grid(axis="y", alpha=0.25, linewidth=0.6)
    ax.legend(loc="upper left", ncol=2, fontsize=7.0)
    ax.set_title("OOD-Free EEGBCI Audit: Frontal HEOG vs. Motor Strip", loc="left", pad=8)
    add_panel_label(ax, "C")

    # Panel D: Paper-Matched Suite (Full 40-Sub P3, Multimodal MEG+EEG, Noise Sweep)
    ax = axes[1, 1]
    p40 = pm["p1_full40_erpcore_p3"]
    mm = pm["p3_mne_4class_multimodal"]["models"]
    ns = pm["p5_noise_robustness_p3"]
    cats_d = [
        ("40-Sub P3\nWithin", p40["full40_within"]["Matched_xDAWN_Riemann"]["auroc_mean"], p40["full40_within"]["FM_ub_base_struct"]["auroc_mean"]),
        ("40-Sub P3\nCross", p40["full40_5fold_cross"]["Matched_MVPA_PSD_LR"]["auroc_mean"], p40["full40_5fold_cross"]["FM_ub_base_struct"]["auroc_mean"]),
        ("MNE 4-Cls\nEEG", mm["EEG_xDAWN_Riemann"], mm["EEG_UB_Base_struct"]),
        ("MNE 4-Cls\nMEG", mm["MEG_xDAWN_Riemann"], mm["MEG_UB_Base_struct"]),
        ("MNE 4-Cls\nJoint", mm["JOINT_MEG_EEG_xDAWN_Riemann"], mm["JOINT_MEG_EEG_UB_Base_struct"]),
        ("P3 Noise\n0 dB", ns["snr_0dB"]["Matched_MVPA_PSD_cross"], ns["snr_0dB"]["UB_Base_struct_cross"]),
        ("P3 Noise\n-6 dB", ns["snr_-6dB"]["Matched_MVPA_PSD_cross"], ns["snr_-6dB"]["UB_Base_struct_cross"]),
    ]
    xd = np.arange(len(cats_d))
    wd = 0.36
    ax.bar(xd - wd / 2, [c[1] for c in cats_d], width=wd * 0.9, color="#0072B2", label="Best Classical Baseline")
    ax.bar(xd + wd / 2, [c[2] for c in cats_d], width=wd * 0.9, color=COL["ub"], label="Universal-Brain-Base")
    ax.set_xticks(xd)
    ax.set_xticklabels([c[0] for c in cats_d], fontsize=7.6)
    ax.set_ylabel("AUROC (or 4-Class Accuracy)")
    ax.set_ylim(0.45, 1.03)
    ax.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax.grid(axis="y", alpha=0.25, linewidth=0.6)
    ax.legend(loc="upper right", fontsize=7.8)
    ax.set_title("Paper-Matched Suite: 40-Sub P3, MEG+EEG & Noise", loc="left", pad=8)
    add_panel_label(ax, "D")

    save_fig(fig, "fig4_fairness_and_preprocessing")


def main() -> None:
    make_fig1_erpcore_overview()
    make_fig2_skeptical_audits()
    make_fig3_fewshot_and_breadth()
    make_fig4_fairness_and_preprocessing()
    print("ALL FIGURES GENERATED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
