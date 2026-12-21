"""Generate the Consolidated, Adversarially Verified 4-Stage Progressive Funnel Figure Set
(Figures F1–F9) for funnel_revamp/ (PDF 1.7 TrueType + 300 DPI PNG).

Integrates:
  1. All 33 agreed improvements from MENTOR_AUTHOR_REVIEW_SCRIPT.md.
  2. Agent 1 (`n40_5fold_whitebox_v1.json` / `.npz`): Full N = 40 (5-fold out-of-fold, 8,000 held-out
     P3 trials) white-box generalization across F5D (LEACE vs. Std. INLP +/- SEM), F6D (800-pair
     Block 1–12 causal activation patching), F7 (N = 40 3-Domain Inverse-ICA Superposition Cards,
     zero-peek Matryoshka SAE, 40/40 participant dynamic blink gating, and RT seam control), and
     F8A–B (N = 40 Filter-vs.-Pattern spectral law and 3.4x tighter Accuracy-vs.-Invertibility frontier).
  3. Agent 2 (`subpatch_stride_and_shift_v1.json` / `.npz`): Inference-time 50/100-ms sliding sub-patch
     token stride rescue on N2pc/N170/MMN (F2D) and controlled real-EEG onset-shift seam-crossing
     generalization & linear latency tracking slope resolving F7E's 500-ms seam pinning (F8C–D).
  4. Agent 3 (`all5_cleaned_adaptation_v1.json`): Symmetric railed-guarded EOG/CSD-cleaned LoRA &
     two-phase LP-FT across all 5 foundation models on P3, N2pc, passive MMN (F2D), and 21-channel
     Surface Laplacian CSD motor imagery (F4D).
  5. Turnkey zero-simulation Primary Author Custom Cohort Blueprint (F9).
"""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import mne
import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
REVAMP = ROOT / "funnel_revamp"
sys.path.insert(0, str(REVAMP))

from style_registry import CONCEPT_COLORS, MODELS, tint

RESULTS = ROOT / "results"
MI_RESULTS = ROOT / "mech_interp" / "results"
REVAMP_RES = REVAMP / "results"
OUT_DIR = REVAMP / "figures"

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.size": 8.4,
        "axes.titlesize": 9.3,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.4,
        "xtick.labelsize": 7.4,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 6.6,
        "legend.frameon": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.85,
        "savefig.dpi": 300,
    }
)


def _load(path: Path) -> dict:
    assert path.exists(), f"Missing required empirical artifact: {path}"
    return json.loads(path.read_text())


def _sem_from_dict(per_sub: dict[str, float] | None, fallback_std: float = 0.0, n: int = 40) -> float:
    if per_sub and len(per_sub) > 1:
        vals = np.asarray(list(per_sub.values()), dtype=np.float64)
        return float(np.std(vals, ddof=1) / math.sqrt(len(vals)))
    if fallback_std > 0 and n > 1:
        return float(fallback_std / math.sqrt(n))
    return 0.0


def _panel(ax: plt.Axes, lbl: str, x: float = -0.10, y: float = 1.09) -> None:
    ax.text(x, y, lbl, transform=ax.transAxes, fontsize=12.0, fontweight="bold", va="top", ha="left")


def _make_mne_info(ch_names: list[str]) -> mne.Info:
    info = mne.create_info(ch_names=ch_names, sfreq=200.0, ch_types="eeg")
    try:
        info.set_montage("colin27_1005", match_case=False, on_missing="ignore")
    except Exception:
        info.set_montage("standard_1005", match_case=False, on_missing="ignore")
    return info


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
                "gs", "-q", "-dNOPAUSE", "-dBATCH", "-dSAFER",
                "-sDEVICE=pdfwrite", "-dCompatibilityLevel=1.7",
                "-dAutoRotatePages=/None", "-dEmbedAllFonts=true", "-dSubsetFonts=true",
                f"-sOutputFile={tmp_norm_pdf}", str(tmp_raw_pdf),
            ],
            check=True,
        )
        tmp_raw_pdf.unlink(missing_ok=True)
        os.replace(tmp_norm_pdf, pdf_p)
    else:
        os.replace(tmp_raw_pdf, pdf_p)
    plt.close(fig)
    print(f"Saved {png_p} (+ PDF 1.7 TrueType)")


def _draw_slope_pair(
    ax: plt.Axes,
    x0: float,
    x1: float,
    map_left: dict[str, float],
    map_right: dict[str, float],
    style_left,
    style_right,
    line_color: str = "#8C96A0",
) -> None:
    keys = sorted(set(map_left) & set(map_right))
    y_l = np.asarray([map_left[k] for k in keys], dtype=np.float64)
    y_r = np.asarray([map_right[k] for k in keys], dtype=np.float64)
    for a, b in zip(y_l, y_r):
        ax.plot([x0, x1], [a, b], color=line_color, alpha=0.22, linewidth=0.72, zorder=1)
    ax.scatter(
        np.full_like(y_l, x0), y_l,
        s=14, marker=style_left.marker, facecolor=tint(style_left.color, 0.35),
        edgecolor=style_left.color, linewidth=0.55, zorder=2,
    )
    ax.scatter(
        np.full_like(y_r, x1), y_r,
        s=14, marker=style_right.marker, facecolor=tint(style_right.color, 0.35),
        edgecolor=style_right.color, linewidth=0.55, zorder=2,
    )
    ml, sel = float(y_l.mean()), float(y_l.std(ddof=1) / math.sqrt(len(y_l)))
    mr, ser = float(y_r.mean()), float(y_r.std(ddof=1) / math.sqrt(len(y_r)))
    ax.plot([x0, x1], [ml, mr], color="#222222", linewidth=2.0, zorder=4)
    for xv, mv, sev, st in [(x0, ml, sel, style_left), (x1, mr, ser, style_right)]:
        ax.errorbar(
            [xv], [mv], yerr=[sev], fmt=st.marker, color=st.color,
            markeredgecolor="#222222", markeredgewidth=0.85, markersize=7.2,
            ecolor="#222222", elinewidth=1.15, capsize=2.6, zorder=5,
        )


# ---------------------------------------------------------------------------
# FIGURE F1 (Stage 1A): 7-Paradigm Hierarchy, Slopegraphs & Crossovers
# ---------------------------------------------------------------------------

def make_figF1_stage1a_benchmark_and_crossovers() -> None:
    p3 = _load(RESULTS / "erpcore_full40_P3.json")
    n2pc = _load(RESULTS / "erpcore_full40_N2pc.json")
    cons = _load(RESULTS / "round2_consolidated_audit.json")
    cust = _load(REVAMP_RES / "custom_cohort_results.json")
    rxd = cons["recentered_xdawn_all7"]
    fs = cons["fewshot_crossover_p3_40sub"]["curves"]
    t2 = cons["imbalance_calibration_and_multitask_stats"]["table2_sems_and_statistical_ties"]

    fig, axes = plt.subplots(2, 2, figsize=(14.2, 7.6), constrained_layout=True)

    ax = axes[0, 0]
    st_rxd = MODELS["recentered_xdawn"]
    st_psd = MODELS["matched_linear_psd"]
    st_eeg = MODELS["eegnet"]
    st_ub = MODELS["universal_brain"]

    centers = [0.0, 1.45, 3.15, 4.60]
    dx = 0.29
    _draw_slope_pair(
        ax, centers[0] - dx, centers[0] + dx,
        rxd["P3"]["within_40sub"]["per_subject_auroc"],
        p3["foundation_models_frozen"]["ub_base"]["struct_within_40sub"]["per_subject_auroc"],
        st_rxd, st_ub,
    )
    _draw_slope_pair(
        ax, centers[1] - dx, centers[1] + dx,
        p3["classical"]["Matched_MVPA_PSD_LR"]["cross_40sub"]["per_subject_auroc"],
        p3["foundation_models_frozen"]["ub_base"]["struct_cross_40sub"]["per_subject_auroc"],
        st_psd, st_ub,
    )
    _draw_slope_pair(
        ax, centers[2] - dx, centers[2] + dx,
        rxd["N2pc"]["within_40sub"]["per_subject_auroc"],
        n2pc["foundation_models_frozen"]["ub_base"]["struct_within_40sub"]["per_subject_auroc"],
        st_rxd, st_ub,
    )
    _draw_slope_pair(
        ax, centers[3] - dx, centers[3] + dx,
        n2pc["classical"]["Matched_MVPA_PSD_LR"]["cross_40sub"]["per_subject_auroc"],
        n2pc["foundation_models_frozen"]["ub_base"]["struct_cross_40sub"]["per_subject_auroc"],
        st_psd, st_ub,
    )
    eeg_n2 = t2["N2pc_cross"]["means"]["EEGNet_Matched"]
    eeg_n2_se = t2["N2pc_cross"]["sems"]["EEGNet_Matched"]
    ax.errorbar(
        [centers[3] - dx - 0.14], [eeg_n2], yerr=[eeg_n2_se], fmt=st_eeg.marker, color=st_eeg.color,
        markeredgecolor="#222222", markeredgewidth=0.85, markersize=7.0, ecolor="#222222", capsize=2.4, zorder=6,
    )
    ax.axvline(2.30, color="#666666", linestyle="--", linewidth=0.85, alpha=0.7)
    ax.axhline(0.50, color="#666666", linestyle=":", linewidth=0.85)
    ax.set_xticks(centers)
    ax.set_xticklabels([
        "P3 Oddball\nWithin-Participant",
        "P3 Oddball\nCross-Participant",
        "N2pc Attention\nWithin-Participant",
        "N2pc Attention\nCross-Participant",
    ], fontsize=7.3)
    ax.set_ylabel("Single-Trial Area Under Curve (N = 40)")
    ax.set_xlim(-0.62, 5.22)
    ax.set_ylim(0.45, 1.16)
    ax.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax.grid(axis="y", alpha=0.20, linewidth=0.6)
    leg_a = [
        plt.Line2D([0], [0], marker=st_rxd.marker, color="w", markerfacecolor=st_rxd.color, markeredgecolor="#222222", markersize=7.0, label=st_rxd.full_name),
        plt.Line2D([0], [0], marker=st_psd.marker, color="w", markerfacecolor=st_psd.color, markeredgecolor="#222222", markersize=7.0, label=st_psd.full_name),
        plt.Line2D([0], [0], marker=st_eeg.marker, color="w", markerfacecolor=st_eeg.color, markeredgecolor="#222222", markersize=7.0, label="EEGNet (Matched 0.1–75 Hz, Group Mean ± SEM)"),
        plt.Line2D([0], [0], marker=st_ub.marker, color="w", markerfacecolor=st_ub.color, markeredgecolor="#222222", markersize=7.0, label=st_ub.full_name),
    ]
    ax.legend(handles=leg_a, loc="upper center", ncol=2, fontsize=6.2)
    ax.set_title("Unseen-Paradigm Participant Trajectories (P3 and N2pc, N = 40)", loc="left", pad=6)
    _panel(ax, "A")

    ax = axes[0, 1]
    ms1_p = REVAMP_RES / "mind_eeg_stage1_v1.json"
    ms1 = _load(ms1_p) if ms1_p.exists() else None
    tasks_order = [
        ("Passive MMN (N = 8)", "MMN_cross"),
        ("N2pc Attention (N = 40)", "N2pc_cross"),
        ("N170 Faces (N = 8)", "N170_cross"),
        ("N400 Semantics (N = 8)", "N400_cross"),
        ("P3 Oddball (N = 40)", "P3_cross"),
        ("LRP Motor Prep (N = 8)", "LRP_cross"),
        ("ERN Error Mon. (N = 8)", "ERN_cross"),
    ]
    model_dots = [
        ("recentered_xdawn", "Recentered_xDAWN", -0.22),
        ("matched_linear_psd", "Matched_Linear_PSD", -0.11),
        ("eegnet", "EEGNet_Matched", 0.00),
        ("reve_large", "FM_reve_large", +0.11),
        ("mind_eeg_large", "FM_mind_eeg_large", +0.22),
        ("universal_brain", "FM_ub_base", +0.33),
    ]
    y_labels = ["Primary Author Cohort\n(Integration Slot)"] + [t[0] for t in tasks_order]
    for row_i, (_, tkey) in enumerate(tasks_order, start=1):
        means = t2[tkey]["means"]
        sems = t2[tkey]["sems"]
        t_short = tkey.split("_")[0]
        for skey, jkey, dy in model_dots:
            st = MODELS[skey]
            lbl = ("EEGNet (Matched 0.1–75 Hz)" if skey == "eegnet" else st.full_name) if row_i == 1 else None
            if skey == "mind_eeg_large":
                if ms1 is None:
                    continue
                md = ms1["erp_core"][t_short]["mind_eeg_large"]
                sub_d = md["cross_struct"] if t_short in ("P3", "N2pc") else md["holdout_n8_struct"]
                m_val, s_val = sub_d["mean_auroc"], sub_d.get("sem_auroc", 0.0)
            else:
                m_val, s_val = means[jkey], sems[jkey]
            ax.errorbar(
                [m_val], [row_i + dy], xerr=[s_val], fmt=st.marker, color=st.color,
                markeredgecolor="#222222", markeredgewidth=0.65, markersize=5.6,
                elinewidth=0.95, capsize=1.8, label=lbl, zorder=4,
            )
    ax.axhline(0.50, color=CONCEPT_COLORS["placeholder_border"], linestyle="--", linewidth=0.85, alpha=0.7)
    if cust["status"] == "live_verified":
        s1c = cust["stage1_decoding"]
        for skey, ckey, semkey, dy in [
            ("recentered_xdawn", "recentered_xdawn_cross", "recentered_xdawn_cross_sem", -0.18),
            ("matched_linear_psd", "matched_linear_psd_cross", "matched_linear_psd_cross_sem", -0.06),
            ("reve_large", "reve_large_cross", "reve_large_cross_sem", +0.10),
            ("universal_brain", "universal_brain_cross", "universal_brain_cross_sem", +0.24),
        ]:
            if s1c.get(ckey) is not None:
                st = MODELS[skey]
                ax.errorbar(
                    [s1c[ckey]], [0.0 + dy], xerr=[s1c.get(semkey) or 0.0], fmt=st.marker, color=st.color,
                    markeredgecolor="#222222", markeredgewidth=0.65, markersize=5.8,
                    elinewidth=0.95, capsize=1.8, zorder=5,
                )
    else:
        ax.plot([0.55, 0.96], [0.0, 0.0], color=CONCEPT_COLORS["placeholder_border"], linestyle=":", linewidth=1.2, alpha=0.75)
    ax.set_yticks(np.arange(len(y_labels)))
    ax.set_yticklabels(y_labels, fontsize=7.0)
    ax.set_xlabel("Cross-Participant Single-Trial Area Under Curve")
    ax.set_xlim(0.52, 1.00)
    ax.set_ylim(-0.55, len(y_labels) + 0.55)
    ax.grid(axis="x", alpha=0.20, linewidth=0.6)
    ax.legend(loc="upper left", ncol=1, fontsize=6.1)
    ax.set_title("Complete Seven-Paradigm ERP CORE Hierarchy (Including Passive MMN)", loc="left", pad=6)
    _panel(ax, "B")

    ax = axes[1, 0]
    k_vals = [10, 20, 40, 80, 160]
    fsw = fs["within_subject_k_train"]
    for skey, dkey in [
        ("universal_brain", "FM_ub_base"),
        ("reve_large", "FM_reve_large"),
        ("matched_xdawn", "Matched_xDAWN_Riemann"),
        ("matched_linear_psd", "Matched_Linear_PSD"),
        ("canonical_mvpa", "Canonical_MVPA"),
        ("eegnet", "EEGNet_Matched"),
    ]:
        st = MODELS[skey]
        ys = [fsw[dkey][str(kb)]["auroc_mean"] for kb in k_vals]
        es = [fsw[dkey][str(kb)]["auroc_sem"] for kb in k_vals]
        lbl = "EEGNet (Matched 0.1–75 Hz)" if skey == "eegnet" else st.full_name
        ax.errorbar(
            k_vals, ys, yerr=es, marker=st.marker, linestyle=st.linestyle, color=st.color,
            linewidth=1.9, markersize=5.5, capsize=2.0, label=lbl,
        )
    ax.set_xscale("log", base=2)
    ax.set_xticks(k_vals)
    ax.set_xticklabels([str(k) for k in k_vals])
    ax.set_xlabel("Calibration Trials per Participant (P3 Oddball)")
    ax.set_ylabel("Within-Participant Area Under Curve (N = 40)")
    ax.set_ylim(0.49, 0.84)
    ax.grid(True, alpha=0.20, linewidth=0.6)
    ax.legend(loc="lower right", ncol=1, fontsize=6.3)
    ax.set_title("Within-Participant Calibration Crossover Across Trial Budgets", loc="left", pad=6)
    _panel(ax, "C")

    ax = axes[1, 1]
    n_vals = [1, 2, 4, 8, 16, 32]
    fsc = fs["cross_subject_n_train"]
    for skey, dkey in [
        ("universal_brain", "FM_ub_base"),
        ("reve_large", "FM_reve_large"),
        ("matched_linear_psd", "Matched_Linear_PSD"),
        ("eegnet", "EEGNet_Matched"),
        ("recentered_xdawn", "Recentered_xDAWN_Riemann"),
        ("canonical_mvpa", "Canonical_MVPA"),
    ]:
        st = MODELS[skey]
        ys = [fsc[dkey][str(nb)]["auroc_mean"] for nb in n_vals]
        es = [fsc[dkey][str(nb)]["auroc_sem"] for nb in n_vals]
        lbl = "EEGNet (Matched 0.1–75 Hz)" if skey == "eegnet" else st.full_name
        ax.errorbar(
            n_vals, ys, yerr=es, marker=st.marker, linestyle=st.linestyle, color=st.color,
            linewidth=1.9, markersize=5.5, capsize=2.0, label=lbl,
        )
    if ms1 is not None and "fewshot_p3" in ms1:
        st = MODELS["mind_eeg_large"]
        m_nvals = [2, 4, 8, 16, 32]
        m_ys = [ms1["fewshot_p3"][str(nb)]["mean_auroc"] for nb in m_nvals]
        m_es = [ms1["fewshot_p3"][str(nb)]["std_auroc"] / np.sqrt(5.0) for nb in m_nvals]
        ax.errorbar(
            m_nvals, m_ys, yerr=m_es, marker=st.marker, linestyle=st.linestyle, color=st.color,
            linewidth=1.9, markersize=6.2, capsize=2.0, label=st.full_name,
        )
    ax.set_xscale("log", base=2)
    ax.set_xticks(n_vals)
    ax.set_xticklabels([str(n) for n in n_vals])
    ax.set_xlabel("Training Source Participants (Held-Out P3 Oddball Folds)")
    ax.set_ylabel("Cross-Participant Area Under Curve (N = 40)")
    ax.set_ylim(0.55, 0.87)
    ax.grid(True, alpha=0.20, linewidth=0.6)
    ax.legend(loc="lower right", ncol=1, fontsize=6.3)
    ax.set_title("Cross-Participant Sample Efficiency Across Source Cohort Sizes", loc="left", pad=6)
    _panel(ax, "D")

    _save(fig, "figF1_stage1a_benchmark_and_crossovers")


# ---------------------------------------------------------------------------
# FIGURE F2 (Stage 1B): Montage, Hardware, Timing, Sub-Patch Stride & 5-FM Adaptation
# ---------------------------------------------------------------------------

def _plot_contiguous_segments(ax: plt.Axes, entries: list[dict | None], idx_range: list[int], st, label: str | None) -> bool:
    used_lbl = False
    seg_x, seg_y, seg_e = [], [], []
    for idx in idx_range + [-1]:
        e = entries[idx] if idx >= 0 else None
        if e is not None:
            seg_x.append(idx)
            seg_y.append(e["auroc_mean"])
            seg_e.append(e.get("auroc_sem", 0.0))
        else:
            if seg_x:
                ax.errorbar(
                    seg_x, seg_y, yerr=seg_e, marker=st.marker,
                    linestyle=st.linestyle if len(seg_x) > 1 else "none",
                    color=st.color, linewidth=1.8, markersize=5.4, capsize=1.8,
                    label=(label if not used_lbl else None),
                )
                used_lbl = True
                seg_x, seg_y, seg_e = [], [], []
    return used_lbl


def make_figF2_stage1b_hardware_montage_timing() -> None:
    p3 = _load(RESULTS / "erpcore_full40_P3.json")
    n2pc = _load(RESULTS / "erpcore_full40_N2pc.json")
    cons = _load(RESULTS / "round2_consolidated_audit.json")
    s2 = _load(RESULTS / "stage2_local_controls.json")
    j8 = _load(REVAMP_RES / "subpatch_stride_and_shift_v1.json")
    j9 = _load(REVAMP_RES / "all5_cleaned_adaptation_v1.json")
    j10 = _load(REVAMP_RES / "adversarial_hardening_v1.json")

    dj = cons["disjoint_15ch_to_15ch_montage_transfer_p3"]
    xh = cons["cross_hardware_bnci2014_009"]
    ap_d = cons["frozen_attentive_probe_ablation"]
    eog_cl = cons["eog_regressed_classical_n2pc_p3"]
    b1 = j9["benchmark_1_eog_regressed_n2pc_5fold"]
    b2 = j9["benchmark_2_mmn_unseen_holdout_n8"]
    b4 = j9["benchmark_4_eog_regressed_p3_5fold"]

    fig = plt.figure(figsize=(14.2, 7.7), constrained_layout=True)
    gs = fig.add_gridspec(2, 2)

    # Panel A: Disjoint 15-Sensor Scalp Layout + Symmetric Transfer
    sub_a = gs[0, 0].subgridspec(1, 2, width_ratios=[0.90, 1.36], wspace=0.18)
    ax_map = fig.add_subplot(sub_a[0, 0])
    mon_a = dj["montage_a_15ch"]
    mon_b = dj["montage_b_15ch"]
    all_chs = mon_a + mon_b
    info_30 = _make_mne_info(all_chs)
    from mne.channels.layout import _find_topomap_coords
    pos_2d = _find_topomap_coords(info_30, picks="eeg")
    rad = float(np.max(np.linalg.norm(pos_2d, axis=1))) * 1.24
    theta = np.linspace(0, 2 * np.pi, 240)
    ax_map.plot(rad * np.cos(theta), rad * np.sin(theta), color="#333333", linewidth=1.1)
    ax_map.plot([-rad * 0.13, 0.0, rad * 0.13], [rad * 0.99, rad * 1.13, rad * 0.99], color="#333333", linewidth=1.1)
    idx_a = [all_chs.index(c) for c in mon_a]
    idx_b = [all_chs.index(c) for c in mon_b]
    ax_map.scatter(pos_2d[idx_a, 0], pos_2d[idx_a, 1], s=18, marker="o", color=CONCEPT_COLORS["montage_a"], edgecolor="#FFFFFF", linewidth=0.50, zorder=4, label="Montage A (15 Sensors)")
    ax_map.scatter(pos_2d[idx_b, 0], pos_2d[idx_b, 1], s=21, marker="^", color=CONCEPT_COLORS["montage_b"], edgecolor="#FFFFFF", linewidth=0.50, zorder=4, label="Montage B (15 Sensors)")

    # Explicit per-channel (dx, dy, ha, va) in head-radius units for zero overlap
    label_layout = {
        "Fp1": (0.00, +0.080, "center", "bottom"),
        "Fp2": (0.00, +0.080, "center", "bottom"),
        "F7":  (-0.080, +0.055, "right", "bottom"),
        "F3":  (0.00, +0.080, "center", "bottom"),
        "Fz":  (0.00, +0.080, "center", "bottom"),
        "F4":  (0.00, +0.080, "center", "bottom"),
        "F8":  (+0.080, +0.055, "left", "bottom"),
        "FC3": (-0.080, +0.010, "right", "center"),
        "FCz": (0.00, +0.068, "center", "bottom"),
        "FC4": (+0.080, +0.010, "left", "center"),
        "C5":  (-0.080, 0.000, "right", "center"),
        "C3":  (+0.080, 0.000, "left", "center"),
        "Cz":  (0.00, +0.068, "center", "bottom"),
        "C4":  (-0.080, 0.000, "right", "center"),
        "C6":  (+0.080, 0.000, "left", "center"),
        "CPz": (0.00, +0.068, "center", "bottom"),
        "P7":  (-0.080, +0.025, "right", "center"),
        "P3":  (0.00, +0.080, "center", "bottom"),
        "Pz":  (0.00, +0.068, "center", "bottom"),
        "P4":  (0.00, +0.080, "center", "bottom"),
        "P8":  (+0.080, +0.025, "left", "center"),
        "P9":  (-0.075, -0.050, "right", "top"),
        "P10": (+0.075, -0.050, "left", "top"),
        "PO7": (-0.070, -0.060, "right", "top"),
        "PO3": (-0.055, +0.062, "center", "bottom"),
        "PO4": (+0.055, +0.062, "center", "bottom"),
        "PO8": (+0.070, -0.060, "left", "top"),
        "O1":  (-0.030, -0.080, "right", "top"),
        "Oz":  (0.00, -0.080, "center", "top"),
        "O2":  (+0.030, -0.080, "left", "top"),
    }
    for i, ch in enumerate(all_chs):
        dx_f, dy_f, ha, va = label_layout.get(ch, (0.0, 0.08, "center", "bottom"))
        ax_map.text(
            pos_2d[i, 0] + dx_f * rad, pos_2d[i, 1] + dy_f * rad, ch,
            ha=ha, va=va, fontsize=4.6, color="#222222", zorder=6,
        )
    ax_map.set_aspect("equal")
    ax_map.set_xlim(-rad * 1.32, rad * 1.32)
    ax_map.set_ylim(-rad * 1.54, rad * 1.28)
    ax_map.axis("off")
    ax_map.legend(loc="lower center", ncol=1, fontsize=6.1)
    ax_map.set_title("Disjoint Fifteen-Sensor Layout", loc="left", fontsize=8.6, pad=8)
    ax_map.text(-0.16, 1.10, "A", transform=ax_map.transAxes, fontsize=12.0, fontweight="bold", va="top", ha="left")

    ax_tr = fig.add_subplot(sub_a[0, 1])
    dab = dj["directions"]["A_to_B"]
    dba = dj["directions"]["B_to_A"]
    tr_specs = [
        ("Naive Uninterpolated\nMatched Linear & Spectral", "Naive_Uninterpolated_Linear_PSD", MODELS["textbook_raw"]),
        ("Spherical Spline\nRecentered xDAWN", "SphericalSpline_Recentered_xDAWN", MODELS["recentered_xdawn"]),
        ("Spherical Spline\nMatched Linear & Spectral", "SphericalSpline_Matched_Linear_PSD", MODELS["matched_linear_psd"]),
        ("REVE-Large\nZero Interpolation", "REVE_MNI_8Region_ZeroInterp", MODELS["reve_large"]),
        ("Universal-Brain\nZero Interpolation", "UB_MNI_8Region_ZeroInterp", MODELS["universal_brain"]),
    ]
    for i, (_, dk, st) in enumerate(tr_specs):
        va, sa = dab[dk]["auroc_mean"], dab[dk]["auroc_sem"]
        vb, sb = dba[dk]["auroc_mean"], dba[dk]["auroc_sem"]
        ax_tr.plot([va, vb], [i, i], color=st.color, linewidth=1.7, alpha=0.65, zorder=2)
        ax_tr.errorbar([va], [i - 0.11], xerr=[sa], fmt="o", color=st.color, markerfacecolor="#FFFFFF", markeredgewidth=1.3, markersize=5.8, capsize=1.8, zorder=4)
        ax_tr.errorbar([vb], [i + 0.11], xerr=[sb], fmt="^", color=st.color, markerfacecolor=st.color, markeredgecolor="#222222", markeredgewidth=0.65, markersize=6.0, capsize=1.8, zorder=4)
    oracle_ub = 0.5 * (dab["Oracle_SameMontage_UB_MNI_8Region"]["auroc_mean"] + dba["Oracle_SameMontage_UB_MNI_8Region"]["auroc_mean"])
    h_or = ax_tr.axvline(oracle_ub, color=MODELS["universal_brain"].color, linestyle="--", linewidth=1.1, label="Same-Montage Ceiling")
    h_ab = plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#FFFFFF", markeredgecolor="#333333", markeredgewidth=1.3, markersize=5.8, label="Montage A to Montage B")
    h_ba = plt.Line2D([0], [0], marker="^", color="w", markerfacecolor="#333333", markeredgecolor="#222222", markersize=6.0, label="Montage B to Montage A")
    ax_tr.set_yticks(np.arange(len(tr_specs)))
    ax_tr.set_yticklabels([s[0] for s in tr_specs], fontsize=6.6)
    ax_tr.set_xlabel("Zero-Overlap Cross-Participant Area Under Curve")
    ax_tr.set_xlim(0.62, 0.835)
    ax_tr.set_ylim(-0.60, len(tr_specs) + 1.05)
    ax_tr.grid(axis="x", alpha=0.20, linewidth=0.6)
    ax_tr.legend(handles=[h_ab, h_ba, h_or], loc="upper left", fontsize=6.1)
    ax_tr.set_title("Zero-Overlap Transfer (N = 40)", loc="left", fontsize=8.4, pad=8)

    # Panel B: Disconnected Zero-Shot vs. In-Domain Cross-Amplifier P300 Transfer
    ax = fig.add_subplot(gs[0, 1])
    zu = xh["unreferenced_zeroshot"]["aligned_14ch_zeroshot"]
    zc1 = xh["car_harmonized_zeroshot"]["1.0s_full"]
    zc = xh["car_harmonized_zeroshot"]["0.5s_single_flash"]
    gl = xh["gusbamp_fewshot_and_loo"]
    bnci_series = [
        ("universal_brain", [zu.get("FM_ub_base"), zc1.get("CAR_FM_ub_base"), zc.get("CAR_FM_ub_base"), gl["FM_ub_base"]["1"], gl["FM_ub_base"]["2"], gl["FM_ub_base"]["9"]]),
        ("reve_large", [zu.get("FM_reve_large"), zc1.get("CAR_FM_reve_large"), None, gl["FM_reve_large"]["1"], gl["FM_reve_large"]["2"], gl["FM_reve_large"]["9"]]),
        ("luna_huge", [zu.get("FM_luna_huge"), zc1.get("CAR_FM_luna_huge"), zc.get("CAR_FM_luna_huge"), gl["FM_luna_huge"]["1"], gl["FM_luna_huge"]["2"], gl["FM_luna_huge"]["9"]]),
        ("recentered_xdawn", [zu.get("Recentered_xDAWN_Riemann"), zc1.get("CAR_Recentered_xDAWN_Riemann"), zc.get("CAR_Recentered_xDAWN_Riemann"), gl["Recentered_xDAWN_Riemann"]["1"], gl["Recentered_xDAWN_Riemann"]["2"], gl["Recentered_xDAWN_Riemann"]["9"]]),
        ("matched_linear_psd", [zu.get("Matched_Linear_PSD"), zc1.get("CAR_Matched_Linear_PSD"), zc.get("CAR_Matched_Linear_PSD"), gl["Matched_Linear_PSD"]["1"], gl["Matched_Linear_PSD"]["2"], gl["Matched_Linear_PSD"]["9"]]),
        ("eegnet", [zu.get("EEGNet_Matched"), None, None, gl["EEGNet_Matched"]["1"], gl["EEGNet_Matched"]["2"], gl["EEGNet_Matched"]["9"]]),
    ]
    for skey, entries in bnci_series:
        st = MODELS[skey]
        lbl = "EEGNet (Matched 0.1–75 Hz)" if skey == "eegnet" else st.full_name
        used = _plot_contiguous_segments(ax, entries, [0, 1, 2], st, lbl)
        _plot_contiguous_segments(ax, entries, [3, 4, 5], st, None if used else lbl)
    ax.axvline(2.5, color="#666666", linestyle="--", linewidth=0.95, alpha=0.8)
    ax.axhline(0.50, color="#666666", linestyle=":", linewidth=0.85)
    ax.set_xticks(np.arange(6))
    ax.set_xticklabels([
        "Zero-Shot\nUnref. 1.0 s",
        "Zero-Shot\nCAR 1.0 s",
        "Zero-Shot\nCAR 0.5 s",
        "In-Domain\n1 Sub.",
        "In-Domain\n2 Subs.",
        "In-Domain\n9 Subs.",
    ], fontsize=6.6)
    ax.set_ylabel("g.USBamp Speller Area Under Curve (N = 10)")
    ax.set_ylim(0.38, 0.96)
    ax.grid(True, alpha=0.20, linewidth=0.6)
    ax.legend(loc="lower right", ncol=1, fontsize=6.0)
    ax.set_title("Cross-Amplifier P300 Polarity Inversion and CAR Rescue (BNCI2014_009)", loc="left", pad=6)
    _panel(ax, "B")

    # Panel C: Pre-Response Step-Ringing vs. Cosine Taper (Column 0!), Shifted 500-ms Tokens & +/- SEM
    ax = fig.add_subplot(gs[1, 0])
    c10 = s2["c10_p3_motor_confound"]
    pr = cons["clean_preresponse_shift_and_taper_p3"]
    rtm = c10["rt_matched_subset"]["models"]
    pw350 = c10["preresponse_windows"]["pre_350ms"]
    pw400 = c10["preresponse_windows"]["pre_400ms"]

    x_c = np.arange(4)
    w_bar = 0.24
    c_vals_mvpa = [
        pw350["Canonical_MVPA"]["cross_auroc"],
        pw400["Canonical_MVPA"]["cross_auroc"],
        rtm["Canonical_MVPA"]["cross_auroc"],
        p3["classical"]["Human_MVPA_LDA"]["cross_40sub"]["auroc_mean"],
    ]
    c_sems_mvpa = [
        _sem_from_dict(pw350["Canonical_MVPA"].get("cross_per_sub")),
        _sem_from_dict(pw400["Canonical_MVPA"].get("cross_per_sub")),
        _sem_from_dict(rtm["Canonical_MVPA"].get("cross_per_sub")),
        _sem_from_dict(p3["classical"]["Human_MVPA_LDA"]["cross_40sub"].get("per_subject_auroc")),
    ]
    c_vals_psd = [
        pw350["Matched_Linear_PSD"]["cross_auroc"],
        pw400["Matched_Linear_PSD"]["cross_auroc"],
        rtm["Matched_Linear_PSD"]["cross_auroc"],
        p3["classical"]["Matched_MVPA_PSD_LR"]["cross_40sub"]["auroc_mean"],
    ]
    c_sems_psd = [
        _sem_from_dict(pw350["Matched_Linear_PSD"].get("cross_per_sub")),
        _sem_from_dict(pw400["Matched_Linear_PSD"].get("cross_per_sub")),
        _sem_from_dict(rtm["Matched_Linear_PSD"].get("cross_per_sub")),
        _sem_from_dict(p3["classical"]["Matched_MVPA_PSD_LR"]["cross_40sub"].get("per_subject_auroc")),
    ]
    c_vals_ub = [
        pw350["UB_Base"]["cross_auroc"],
        pw400["UB_Base"]["cross_auroc"],
        rtm["UB_Base"]["cross_auroc"],
        p3["foundation_models_frozen"]["ub_base"]["struct_cross_40sub"]["auroc_mean"],
    ]
    c_sems_ub = [
        _sem_from_dict(pw350["UB_Base"].get("cross_per_sub")),
        _sem_from_dict(pw400["UB_Base"].get("cross_per_sub")),
        _sem_from_dict(rtm["UB_Base"].get("cross_per_sub")),
        _sem_from_dict(p3["foundation_models_frozen"]["ub_base"]["struct_cross_40sub"].get("per_subject_auroc")),
    ]
    ekw = {"elinewidth": 0.95, "capsize": 2.0, "ecolor": "#222222"}
    for off, skey, vals, sems, lbl_ov in [
        (-w_bar, "canonical_mvpa", c_vals_mvpa, c_sems_mvpa, "Canonical MVPA ([0, Cutoff] ms)"),
        (0.0, "matched_linear_psd", c_vals_psd, c_sems_psd, "Matched Linear & Spectral ([0, Cutoff] ms)"),
        (+w_bar, "universal_brain", c_vals_ub, c_sems_ub, "Universal-Brain (0–Cutoff Zero-Mask)"),
    ]:
        st = MODELS[skey]
        ax.bar(
            x_c + off, vals, yerr=sems, width=w_bar * 0.92,
            color=tint(st.color, 0.80), edgecolor="#222222", linewidth=0.7,
            error_kw=ekw, label=lbl_ov, zorder=2,
        )
    # Overlay UB shifted 500-ms single-token markers (± SEM) and 60-ms cosine taper diamonds (± SEM from script 16)
    j16_fp = REVAMP_RES / "table_t3_f2c_eegnet_v1.json"
    j16 = _load(j16_fp) if j16_fp.exists() else {}
    taper_d = j16.get("f2c_cosine_taper_sem", {})
    t350_m = taper_d.get("ub_base_cosine_taper_0_350ms", {}).get("cross_auroc_mean", pr["ub_base_cosine_taper_0_350ms"]["cross_auroc"])
    t350_s = taper_d.get("ub_base_cosine_taper_0_350ms", {}).get("cross_auroc_sem", 0.0)
    t400_m = taper_d.get("ub_base_cosine_taper_0_400ms", {}).get("cross_auroc_mean", pr["ub_base_cosine_taper_0_400ms"]["cross_auroc"])
    t400_s = taper_d.get("ub_base_cosine_taper_0_400ms", {}).get("cross_auroc_sem", 0.0)
    ax.errorbar(
        [0 + w_bar - 0.06, 1 + w_bar - 0.06],
        [pr["UB_shift_m150_p350_1tok"]["cross_auroc"], pr["UB_shift_m100_p400_1tok"]["cross_auroc"]],
        yerr=[
            _sem_from_dict(pr["UB_shift_m150_p350_1tok"].get("per_subject_cross")),
            _sem_from_dict(pr["UB_shift_m100_p400_1tok"].get("per_subject_cross")),
        ],
        fmt="s", markersize=5.4, color=MODELS["universal_brain"].color,
        markerfacecolor=tint(MODELS["universal_brain"].color, 0.35),
        markeredgecolor=MODELS["universal_brain"].color, markeredgewidth=1.3,
        ecolor="#222222", elinewidth=0.95, capsize=2.0, zorder=5,
        label="UB Shifted 500-ms Token (± SEM)",
    )
    ax.errorbar(
        [0 + w_bar + 0.06, 1 + w_bar + 0.06],
        [t350_m, t400_m],
        yerr=[t350_s, t400_s],
        fmt="D", markersize=5.6, color=MODELS["universal_brain"].color,
        markerfacecolor="#FFFFFF", markeredgecolor=MODELS["universal_brain"].color, markeredgewidth=1.5,
        ecolor="#222222", elinewidth=0.95, capsize=2.0, zorder=5,
        label="UB 60-ms Cosine Taper (± SEM)",
    )
    ax.axhline(0.50, color="#666666", linestyle=":", linewidth=0.85)
    ax.set_xticks(x_c)
    ax.set_xticklabels([
        "≤350 ms Cutoff\n(vs. [0, 350] ms)",
        "≤400 ms Cutoff\n(vs. [0, 400] ms)",
        "1:1 RT-Matched\n(ΔRT = 0 ms)",
        "Full [0, 1000] ms\nEpoch",
    ], fontsize=6.9)
    ax.set_ylabel("Cross-Participant P3 Area Under Curve (± SEM)")
    ax.set_ylim(0.46, 0.96)
    ax.grid(axis="y", alpha=0.20, linewidth=0.6)
    ax.legend(loc="upper left", ncol=2, fontsize=5.6)
    ax.set_title("Pre-Response Step-Ringing Resolution and 1:1 Reaction-Time Matching", loc="left", pad=6)
    _panel(ax, "C")

    # Panel D: Multi-Query Pooling, 100-ms Sub-Patch Stride & Symmetric 5-FM Cleaned LoRA/LP-FT (P3 | N2pc | MMN)
    ax = fig.add_subplot(gs[1, 1])
    series_d = [
        (
            "EEGNet (Matched 0.1–75 Hz)",
            MODELS["eegnet"].marker, "--", MODELS["eegnet"].color, MODELS["eegnet"].color, 1.7,
            [
                (0, b4["classical_eog_regressed"]["EEGNet_Matched"]["auroc_mean"], b4["classical_eog_regressed"]["EEGNet_Matched"]["auroc_sem"]),
                (1, n2pc["classical"]["EEGNet_Matched"]["cross_40sub"]["auroc_mean"], _sem_from_dict(n2pc["classical"]["EEGNet_Matched"]["cross_40sub"].get("per_subject_auroc"))),
                (2, b1["classical_eog_regressed"]["EEGNet_Matched"]["auroc_mean"], b1["classical_eog_regressed"]["EEGNet_Matched"]["auroc_sem"]),
                (3, b2["classical_and_frozen_holdout_n8"]["EEGNet_Matched"]["auroc_mean"], b2["classical_and_frozen_holdout_n8"]["EEGNet_Matched"]["auroc_sem"]),
            ],
        ),
        (
            "Matched Linear and Spectral Power",
            MODELS["matched_linear_psd"].marker, "--", MODELS["matched_linear_psd"].color, MODELS["matched_linear_psd"].color, 1.7,
            [
                (0, b4["classical_eog_regressed"]["Matched_Linear_PSD"]["auroc_mean"], b4["classical_eog_regressed"]["Matched_Linear_PSD"]["auroc_sem"]),
                (1, n2pc["classical"]["Matched_MVPA_PSD_LR"]["cross_40sub"]["auroc_mean"], _sem_from_dict(n2pc["classical"]["Matched_MVPA_PSD_LR"]["cross_40sub"].get("per_subject_auroc"))),
                (2, b1["classical_eog_regressed"]["Matched_Linear_PSD"]["auroc_mean"], b1["classical_eog_regressed"]["Matched_Linear_PSD"]["auroc_sem"]),
                (3, b2["classical_and_frozen_holdout_n8"]["Matched_Linear_PSD"]["auroc_mean"], b2["classical_and_frozen_holdout_n8"]["Matched_Linear_PSD"]["auroc_sem"]),
            ],
        ),
        (
            "Universal-Brain (Frozen L2 Logistic Probe)",
            "o", "-", MODELS["universal_brain"].color, MODELS["universal_brain"].color, 2.0,
            [
                (0, b4["frozen_fms_eog_regressed"]["ub_base"]["auroc_mean"], b4["frozen_fms_eog_regressed"]["ub_base"]["auroc_sem"]),
                (1, n2pc["foundation_models_frozen"]["ub_base"]["struct_cross_40sub"]["auroc_mean"], _sem_from_dict(n2pc["foundation_models_frozen"]["ub_base"]["struct_cross_40sub"].get("per_subject_auroc"))),
                (2, b1["frozen_fms_eog_regressed"]["ub_base"]["auroc_mean"], b1["frozen_fms_eog_regressed"]["ub_base"]["auroc_sem"]),
                (3, b2["classical_and_frozen_holdout_n8"]["frozen_ub_base"]["auroc_mean"], b2["classical_and_frozen_holdout_n8"]["frozen_ub_base"]["auroc_sem"]),
            ],
        ),
        (
            "Universal-Brain (Multi-Query LoRA, Q = 4)",
            "*", ":", MODELS["universal_brain"].color, "#FFFFFF", 1.5,
            [
                (0, b4["adapted_fms_eog_regressed"]["ub_base_aplora"]["auroc_mean"], b4["adapted_fms_eog_regressed"]["ub_base_aplora"]["auroc_sem"]),
                (2, b1["adapted_fms_eog_regressed"]["ub_base_aplora"]["auroc_mean"], b1["adapted_fms_eog_regressed"]["ub_base_aplora"]["auroc_sem"]),
                (3, b2["adapted_fms_holdout_n8"]["ub_base_aplora"]["auroc_mean"], b2["adapted_fms_holdout_n8"]["ub_base_aplora"]["auroc_sem"]),
            ],
        ),
        (
            "CBraMod (Frozen L2 Logistic Probe)",
            MODELS["cbramod"].marker, ":", MODELS["cbramod"].color, "#FFFFFF", 1.5,
            [
                (0, b4["frozen_fms_eog_regressed"]["cbramod"]["auroc_mean"], b4["frozen_fms_eog_regressed"]["cbramod"]["auroc_sem"]),
                (1, n2pc["foundation_models_frozen"]["cbramod"]["struct_cross_40sub"]["auroc_mean"], _sem_from_dict(n2pc["foundation_models_frozen"]["cbramod"]["struct_cross_40sub"].get("per_subject_auroc"))),
                (2, b1["frozen_fms_eog_regressed"]["cbramod"]["auroc_mean"], b1["frozen_fms_eog_regressed"]["cbramod"]["auroc_sem"]),
                (3, b2["classical_and_frozen_holdout_n8"]["frozen_cbramod"]["auroc_mean"], b2["classical_and_frozen_holdout_n8"]["frozen_cbramod"]["auroc_sem"]),
            ],
        ),
        (
            "CBraMod Fine-Tuned (Two-Phase LP-FT)",
            MODELS["cbramod_ft"].marker, "-", MODELS["cbramod_ft"].color, MODELS["cbramod_ft"].color, 2.0,
            [
                (0, b4["adapted_fms_eog_regressed"]["cbramod_lpft"]["auroc_mean"], b4["adapted_fms_eog_regressed"]["cbramod_lpft"]["auroc_sem"]),
                (1, n2pc["intended_adaptation_5fold_40sub"]["cbramod_lpft"]["auroc_mean"], _sem_from_dict(n2pc["intended_adaptation_5fold_40sub"]["cbramod_lpft"].get("per_subject_auroc"))),
                (2, b1["adapted_fms_eog_regressed"]["cbramod_lpft"]["auroc_mean"], b1["adapted_fms_eog_regressed"]["cbramod_lpft"]["auroc_sem"]),
                (3, b2["adapted_fms_holdout_n8"]["cbramod_lpft"]["auroc_mean"], b2["adapted_fms_holdout_n8"]["cbramod_lpft"]["auroc_sem"]),
            ],
        ),
    ]
    dodge_x = np.linspace(-0.22, 0.22, len(series_d))
    for s_idx, (lbl, mk, ls, col, mfc, lw, pts) in enumerate(series_d):
        ms_sz = 7.6 if mk == "*" else 5.8
        dx = float(dodge_x[s_idx])
        for standalone_x in (0, 3):
            px = [pt for pt in pts if pt[0] == standalone_x]
            if px:
                ax.errorbar(
                    [px[0][0] + dx], [px[0][1]], yerr=[px[0][2]], marker=mk, linestyle="none",
                    color=col, markerfacecolor=mfc, markeredgewidth=1.25, markersize=ms_sz, capsize=1.9, elinewidth=0.95,
                )
        pn = [pt for pt in pts if pt[0] in (1, 2)]
        ax.errorbar(
            [pt[0] for pt in pn], [pt[1] for pt in pn], yerr=[pt[2] for pt in pn],
            marker=mk, linestyle=(ls if len(pn) > 1 else "none"),
            color=col, markerfacecolor=mfc, markeredgewidth=1.25, linewidth=lw,
            markersize=ms_sz, capsize=1.9, elinewidth=0.95, label=lbl,
        )
    # Overlay Agent 2's N2pc 100-ms Sub-Patch Stride & Control 2's Exact-L2-Initialized LoRA on cleaned P3!
    ub_s100 = j8["experiment1_focal_transients"]["N2pc"]["universal_brain"]["dense_stride_100ms_7offsets_30ch"]["cross_40sub"]
    ax.errorbar(
        [1.14], [ub_s100["auroc_mean"]], yerr=[ub_s100["auroc_sem"]],
        marker="D", linestyle="none", color=MODELS["universal_brain"].color,
        markerfacecolor="#FFF3E0", markeredgecolor="#222222", markeredgewidth=1.1,
        markersize=6.2, capsize=1.9, elinewidth=0.95, zorder=6,
        label="Universal-Brain (100-ms Sub-Patch Stride)",
    )
    ub_ex_lora = j10["control2_head_vs_lora_ablation_p3_eogreg"]["exact_l2_init_plus_lora"]
    ax.errorbar(
        [0.30], [ub_ex_lora["auroc_mean"]], yerr=[ub_ex_lora["auroc_sem"]],
        marker="P", linestyle="none", color=MODELS["universal_brain"].color,
        markerfacecolor="#FFFFFF", markeredgecolor=MODELS["universal_brain"].color, markeredgewidth=1.35,
        markersize=6.4, capsize=1.9, elinewidth=0.95, zorder=6,
        label="Universal-Brain (Closed-Form L2 Init + LoRA)",
    )
    ax.axvline(0.50, color="#666666", linestyle="--", linewidth=0.9, alpha=0.8)
    ax.axvline(2.50, color="#666666", linestyle="--", linewidth=0.9, alpha=0.8)
    ax.set_xticks([0, 1, 2, 3])
    ax.set_xticklabels([
        "P3 Oddball\n(EOG-Regressed)",
        "N2pc Attention\n(Uncleaned)",
        "N2pc Attention\n(EOG-Regressed)",
        "Passive MMN\n(N = 8 Holdout)",
    ], fontsize=6.6)
    ax.set_ylabel("Cross-Participant Area Under Curve (± SEM)")
    ax.set_xlim(-0.38, 3.40)
    ax.set_ylim(0.56, 0.90)
    ax.grid(True, alpha=0.20, linewidth=0.6)
    ax.legend(loc="upper right", ncol=1, fontsize=5.8, handletextpad=0.7)
    ax.set_title("Cleaned Fine-Tuning, L2 Logistic Probing, and Sub-Patch Stride", loc="left", pad=6)
    _panel(ax, "D")

    _save(fig, "figF2_stage1b_hardware_montage_timing")


# ---------------------------------------------------------------------------
# FIGURE F3 (Stage 2A): Real Full-N=40 ERPs, Time-Frequency & Specificity
# ---------------------------------------------------------------------------

def make_figF3_stage2a_erp_timefreq_psychometrics() -> None:
    npz = np.load(REVAMP_RES / "neuro_signals_v1.npz")
    psych = _load(RESULTS / "psychophysiology_expansion.json")
    pm = psych["partC_p3_40sub_psychometrics"]["psychometrics"]

    fig = plt.figure(figsize=(14.2, 7.7), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.0])

    sub_a = gs[0, 0].subgridspec(3, 1, hspace=0.22)
    t_p3 = npz["p3_times_ms"]

    ax1 = fig.add_subplot(sub_a[0, 0])
    ax1.axvspan(0, 500, color=CONCEPT_COLORS["patch_500ms"], alpha=0.07)
    ax1.axvspan(500, 800, color=CONCEPT_COLORS["patch_1000ms"], alpha=0.05)
    ax1.axvspan(300, 600, color=CONCEPT_COLORS["target"], alpha=0.11, label="P3 (300–600 ms)")
    for m_a, se_a, col, ls, lbl in [
        (npz["p3_pz_std_mean"], npz["p3_pz_std_sem"], CONCEPT_COLORS["standard"], "--", "Standard"),
        (npz["p3_pz_target_mean"], npz["p3_pz_target_sem"], CONCEPT_COLORS["target"], "-", "Target"),
        (npz["p3_pz_diff_mean"], npz["p3_pz_diff_sem"], CONCEPT_COLORS["difference"], "-", "Difference"),
    ]:
        ax1.plot(t_p3, m_a, color=col, linestyle=ls, linewidth=1.5, label=lbl)
        ax1.fill_between(t_p3, m_a - se_a, m_a + se_a, color=col, alpha=0.17)
    ax1.axhline(0.0, color="#444444", linewidth=0.6)
    ax1.axvline(0.0, color="#222222", linewidth=0.8)
    ax1.axvline(500.0, color=CONCEPT_COLORS["patch_500ms"], linestyle="--", linewidth=1.1)
    ax1.set_xlim(-200, 800)
    ax1.set_ylim(-3.5, 25.5)
    ax1.set_ylabel("P3 at Pz (μV)", fontsize=7.3)
    ax1.set_xticklabels([])
    ax1.legend(loc="upper left", ncol=4, fontsize=5.3)
    ax1.set_title("Full-Cohort Waveforms Versus 500-ms Patch Boundary (All N = 40)", loc="left", pad=6)
    ax1.text(-0.11, 1.28, "A", transform=ax1.transAxes, fontsize=12.0, fontweight="bold", va="top", ha="left")

    ax2 = fig.add_subplot(sub_a[1, 0])
    t_n170 = npz["n170_times_ms"]
    ax2.axvspan(110, 150, color=CONCEPT_COLORS["contralateral"], alpha=0.14, label="N170 (110–150 ms; pk 155 ms)")
    for m_a, se_a, col, ls, lbl in [
        (npz["n170_po8_car_mean"], npz["n170_po8_car_sem"], CONCEPT_COLORS["standard"], "--", "Car"),
        (npz["n170_po8_face_mean"], npz["n170_po8_face_sem"], CONCEPT_COLORS["contralateral"], "-", "Face"),
        (npz["n170_po8_diff_mean"], npz["n170_po8_diff_sem"], CONCEPT_COLORS["difference"], "-", "Face − Car"),
    ]:
        ax2.plot(t_n170, m_a, color=col, linestyle=ls, linewidth=1.5, label=lbl)
        ax2.fill_between(t_n170, m_a - se_a, m_a + se_a, color=col, alpha=0.17)
    ax2.axhline(0.0, color="#444444", linewidth=0.6)
    ax2.axvline(0.0, color="#222222", linewidth=0.8)
    ax2.axvline(500.0, color=CONCEPT_COLORS["patch_500ms"], linestyle="--", linewidth=1.1)
    ax2.set_xlim(-200, 800)
    ymin_n170 = min(-19.5, float(np.min(npz["n170_po8_face_mean"] - npz["n170_po8_face_sem"])) - 2.0)
    ymax_n170 = max(14.5, float(np.max(npz["n170_po8_face_mean"] + npz["n170_po8_face_sem"])) + 3.5)
    ax2.set_ylim(ymin_n170, ymax_n170)
    ax2.set_ylabel("N170 PO8 (μV)", fontsize=7.3)
    ax2.set_xticklabels([])
    ax2.legend(loc="lower left", ncol=2, fontsize=5.6)

    ax3 = fig.add_subplot(sub_a[2, 0])
    if "mmn_times_ms" in npz:
        t_mmn = npz["mmn_times_ms"]
        ax3.axvspan(125, 225, color="#8E6BBE", alpha=0.15, label="MMN (125–225 ms)")
        for m_a, se_a, col, ls, lbl in [
            (npz["mmn_fcz_std_mean"], npz["mmn_fcz_std_sem"], CONCEPT_COLORS["standard"], "--", "Standard"),
            (npz["mmn_fcz_dev_mean"], npz["mmn_fcz_dev_sem"], "#8E6BBE", "-", "Deviant"),
            (npz["mmn_fcz_diff_mean"], npz["mmn_fcz_diff_sem"], CONCEPT_COLORS["difference"], "-", "Deviant − Std"),
        ]:
            ax3.plot(t_mmn, m_a, color=col, linestyle=ls, linewidth=1.5, label=lbl)
            ax3.fill_between(t_mmn, m_a - se_a, m_a + se_a, color=col, alpha=0.17)
        ax3.set_ylim(-4.6, 4.7)
        ax3.set_ylabel("MMN FCz (μV)", fontsize=7.3)
    ax3.axhline(0.0, color="#444444", linewidth=0.6)
    ax3.axvline(0.0, color="#222222", linewidth=0.8)
    ax3.axvline(500.0, color=CONCEPT_COLORS["patch_500ms"], linestyle="--", linewidth=1.1)
    ax3.axvline(587.0, color="#8E6BBE", linestyle=":", linewidth=1.15, alpha=0.9)
    ax3.text(594.0, 3.85, "Next tone\n(~587 ms)", fontsize=5.0, color="#6A4C93", va="top", ha="left")
    ax3.set_xlim(-200, 800)
    ax3.set_xlabel("Time Relative to Stimulus Onset (ms)")
    ax3.legend(loc="lower right", ncol=2, fontsize=5.5)

    ax = fig.add_subplot(gs[0, 1])
    freqs = npz["p3_tfr_freqs_hz"]
    ersp = npz["p3_ersp_diff_mean"]
    vlim_e = float(np.max(np.abs(ersp)))
    im_e = ax.imshow(
        ersp, origin="lower", aspect="auto", cmap="RdBu_r", vmin=-vlim_e, vmax=vlim_e,
        extent=[t_p3[0], t_p3[-1], freqs[0], freqs[-1]],
    )
    ax.axvline(0.0, color="#111111", linestyle="-", linewidth=0.9)
    ax.axvline(500.0, color=CONCEPT_COLORS["patch_500ms"], linestyle="--", linewidth=1.2)
    ax.axhline(8.0, color="#222222", linestyle=":", linewidth=0.9, alpha=0.75)
    cb_e = fig.colorbar(im_e, ax=ax, fraction=0.045, pad=0.03)
    cb_e.set_label("Target Minus Standard Power (Decibels)")
    ax.set_xlim(-200, 800)
    ax.set_xlabel("Time Relative to Stimulus Onset (ms)")
    ax.set_ylabel("Frequency (Hz)")
    ax.set_title("Total Morlet Power at Pz (N = 40; Evoked ERP Retained)", loc="left", pad=6)
    _panel(ax, "B")

    ax = fig.add_subplot(gs[1, 0])
    itpc = npz["p3_itpc_diff_mean"]
    vlim_i = float(np.max(np.abs(itpc)))
    im_i = ax.imshow(
        itpc, origin="lower", aspect="auto", cmap="RdBu_r", vmin=-vlim_i, vmax=vlim_i,
        extent=[t_p3[0], t_p3[-1], freqs[0], freqs[-1]],
    )
    ax.axvline(0.0, color="#111111", linestyle="-", linewidth=0.9)
    ax.axvline(500.0, color=CONCEPT_COLORS["patch_500ms"], linestyle="--", linewidth=1.2)
    ax.axhline(8.0, color="#222222", linestyle=":", linewidth=0.9, alpha=0.75)
    cb_i = fig.colorbar(im_i, ax=ax, fraction=0.045, pad=0.03)
    cb_i.set_label("Target Minus Standard Phase Coherence")
    ax.set_xlim(-200, 800)
    ax.set_xlabel("Time Relative to Stimulus Onset (ms)")
    ax.set_ylabel("Frequency (Hz)")
    ax.set_title("Unbiased Equal-Trial Inter-Trial Phase Coherence at Pz (N = 40)", loc="left", pad=6)
    _panel(ax, "C")

    ax = fig.add_subplot(gs[1, 1])
    rsb_clean = pm["Cleaned_Textbook_ERP"]["r_sb_mean"]
    rsb_grid = np.linspace(0.65, 1.0, 100)
    ax.plot(rsb_grid, np.sqrt(rsb_grid * rsb_clean), color="#555555", linestyle="--", linewidth=1.1, label="Independent-Error Attenuation Bound")
    ax.axvline(rsb_clean, color=MODELS["textbook_cleaned"].color, linestyle=":", linewidth=1.3, label="Cleaned Univariate Pz Anchor")

    st_raw = MODELS["textbook_raw"]
    ax.scatter(
        pm["Human_1Feat_Scalar"]["r_sb_mean"], pm["Human_1Feat_Scalar"]["partial_r_vs_cleaned_pz"],
        marker=st_raw.marker, s=68, facecolor=tint(st_raw.color, 0.45), edgecolor=st_raw.color,
        linewidth=1.3, zorder=5, label="Raw Univariate Pz (Shared-Electrode Trials)",
    )

    scatter_specs = [
        ("canonical_mvpa", "Within_Human_MVPA_LDA", False, -0.007),
        ("matched_linear_psd", "Within_Matched_MVPA_PSD", False, +0.007),
        ("universal_brain", "Within_UB_Base", False, 0.0),
        ("reve_large", "Within_REVE_Large", False, 0.0),
        ("canonical_mvpa", "Cross_Human_MVPA_LDA", True, 0.0),
        ("matched_linear_psd", "Cross_Matched_MVPA_PSD", True, 0.0),
        ("universal_brain", "Cross_UB_Base", True, 0.0),
        ("reve_large", "Cross_REVE_Large", True, 0.0),
        ("luna_huge", "Cross_LUNA_Huge", True, 0.0),
    ]
    seen_leg = set()
    for skey, pkey, is_cross, dx_j in scatter_specs:
        st = MODELS[skey]
        d = pm[pkey]
        fc = st.color if is_cross else "#FFFFFF"
        lbl = st.full_name if (is_cross and skey not in seen_leg) else None
        if lbl:
            seen_leg.add(skey)
        ax.scatter(
            d["r_sb_mean"] + dx_j, d["partial_r_vs_cleaned_pz"],
            marker=st.marker, s=78, facecolor=fc, edgecolor=st.color, linewidth=1.5, zorder=4, label=lbl,
        )
    ms2_p = REVAMP_RES / "mind_eeg_stage2_v1.json"
    if ms2_p.exists():
        t3m = _load(ms2_p).get("p3_psychometrics_t3_exact")
        if t3m is not None:
            st_m = MODELS["mind_eeg_large"]
            ax.scatter(
                t3m["r_sb_odd_even"], t3m["partial_r_vs_cleaned_pz_full"],
                marker=st_m.marker, s=110, color=st_m.color, linewidth=2.2, zorder=5,
                label=f"{st_m.full_name} (800k h)",
            )
    ax.axhline(0.0, color="#666666", linestyle=":", linewidth=0.85)
    h_w = plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#FFFFFF", markeredgecolor="#333333", markeredgewidth=1.4, markersize=6.0, label="Open Symbol: Within-Participant")
    h_c = plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#333333", markeredgecolor="#333333", markersize=6.0, label="Filled Symbol: Cross-Participant")
    hd_d, _ = ax.get_legend_handles_labels()
    hd_d.extend([h_w, h_c])
    ax.set_xlabel("Split-Half Internal Consistency (Spearman–Brown Reliability)")
    ax.set_ylabel("Partial Correlation with Cleaned Electrode Pz P300")
    ax.set_xlim(0.26, 1.03)
    ax.set_ylim(-0.16, 0.92)
    ax.grid(True, alpha=0.20, linewidth=0.6)
    ax.legend(handles=hd_d, loc="lower left", ncol=1, fontsize=5.9)
    ax.set_title("Reliability Versus Parietal P300 Construct Specificity (N = 40)", loc="left", pad=6)
    _panel(ax, "D")

    _save(fig, "figF3_stage2a_erp_timefreq_psychometrics")


# ---------------------------------------------------------------------------
# FIGURE F4 (Stage 2B): Spatial Ocular Shortcuts & Surface Laplacian Filtering (+ LoRA CSD!)
# ---------------------------------------------------------------------------

def make_figF4_stage2b_spatial_ocular_csd() -> None:
    npz = np.load(REVAMP_RES / "neuro_signals_v1.npz")
    p3 = _load(RESULTS / "erpcore_full40_P3.json")
    n2pc = _load(RESULTS / "erpcore_full40_N2pc.json")
    cons = _load(RESULTS / "round2_consolidated_audit.json")
    j9 = _load(REVAMP_RES / "all5_cleaned_adaptation_v1.json")
    j10 = _load(REVAMP_RES / "adversarial_hardening_v1.json")
    eb = cons["eegbci_stratified_103_and_20holdout"]
    eog_cl = cons["eog_regressed_classical_n2pc_p3"]
    b3_csd = j9["benchmark_3_motor21_csd_unseen_holdout_n20"]["adapted_fms_holdout_n20"]
    luna_stem_csd = j10["control3_luna_stem_unfrozen_csd_n20"]["luna_stem_unfrozen_plus_lora"]

    fig = plt.figure(figsize=(14.2, 7.7), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.04, 1.0])

    sub_a_out = gs[0, 0].subgridspec(2, 1, height_ratios=[0.08, 0.92], hspace=0.05)
    ax_a_hdr = fig.add_subplot(sub_a_out[0, 0])
    ax_a_hdr.axis("off")
    ax_a_hdr.set_title("Scalp Ocular Blink Leakage Versus P300 Preservation (N = 40)", loc="left", pad=2)
    _panel(ax_a_hdr, "A", x=-0.08, y=1.35)
    sub_a = sub_a_out[1, 0].subgridspec(2, 3, width_ratios=[1.0, 1.0, 0.055], wspace=0.22, hspace=0.28)

    ch_p3 = [str(c) for c in npz["p3_ch_names"]]
    info_p3 = _make_mne_info(ch_p3)
    bl_raw = npz["p3_blink_topo_raw"]
    bl_cln = npz["p3_blink_topo_clean"]
    p3_raw = npz["p3_erp_topo_raw"]
    p3_cln = npz["p3_erp_topo_clean"]

    vmax_bl = float(max(np.max(bl_raw), np.max(bl_cln)))
    vmax_p3 = float(max(np.max(np.abs(p3_raw)), np.max(np.abs(p3_cln))))

    ax_bl1 = fig.add_subplot(sub_a[0, 0])
    im_bl, _ = mne.viz.plot_topomap(np.maximum(0.0, bl_raw), info_p3, axes=ax_bl1, show=False, cmap="YlOrRd", vlim=(0.0, vmax_bl), contours=4, sensors=True)
    ax_bl1.set_title("Blink: Uncleaned", fontsize=7.6, fontweight="bold", pad=3)

    ax_bl2 = fig.add_subplot(sub_a[0, 1])
    mne.viz.plot_topomap(np.maximum(0.0, bl_cln), info_p3, axes=ax_bl2, show=False, cmap="YlOrRd", vlim=(0.0, vmax_bl), contours=4, sensors=True)
    ax_bl2.set_title("Blink: EOG-Regressed", fontsize=7.6, fontweight="bold", pad=3)
    cax_bl = fig.add_subplot(sub_a[0, 2])
    cb_bl = fig.colorbar(im_bl, cax=cax_bl)
    cb_bl.set_label("Blink ΔRMS (μV)", fontsize=7.1)

    ax_p1 = fig.add_subplot(sub_a[1, 0])
    im_p3, _ = mne.viz.plot_topomap(p3_raw, info_p3, axes=ax_p1, show=False, cmap="RdBu_r", vlim=(-vmax_p3, vmax_p3), contours=4, sensors=True)
    ax_p1.set_title("P300: Uncleaned", fontsize=7.6, fontweight="bold", pad=3)

    ax_p2 = fig.add_subplot(sub_a[1, 1])
    mne.viz.plot_topomap(p3_cln, info_p3, axes=ax_p2, show=False, cmap="RdBu_r", vlim=(-vmax_p3, vmax_p3), contours=4, sensors=True)
    ax_p2.set_title("P300: EOG-Regressed", fontsize=7.6, fontweight="bold", pad=3)
    cax_p3 = fig.add_subplot(sub_a[1, 2])
    cb_p3 = fig.colorbar(im_p3, cax=cax_p3)
    cb_p3.set_label("P300 (μV)", fontsize=7.1)

    ax = fig.add_subplot(gs[0, 1])
    st_psd = MODELS["matched_linear_psd"]
    st_ub = MODELS["universal_brain"]
    st_cbft = MODELS["cbramod_ft"]
    eog_p3 = p3["eog_synergy_and_heog_audit"]["per_subject"]
    eog_n2 = n2pc["eog_synergy_and_heog_audit"]["per_subject"]

    c_b = [0.0, 1.35, 3.05, 4.40, 5.75]
    dx = 0.27
    _draw_slope_pair(
        ax, c_b[0] - dx, c_b[0] + dx,
        p3["classical"]["Matched_MVPA_PSD_LR"]["cross_40sub"]["per_subject_auroc"],
        eog_cl["P3"]["Matched_Linear_PSD_EOG_Reg_cross"]["per_subject_auroc"],
        st_psd, st_psd,
    )
    _draw_slope_pair(
        ax, c_b[1] - dx, c_b[1] + dx,
        p3["foundation_models_frozen"]["ub_base"]["struct_cross_40sub"]["per_subject_auroc"],
        eog_p3["ub_base_EOGReg_cross"],
        st_ub, st_ub,
    )
    _draw_slope_pair(
        ax, c_b[2] - dx, c_b[2] + dx,
        n2pc["classical"]["Matched_MVPA_PSD_LR"]["cross_40sub"]["per_subject_auroc"],
        eog_cl["N2pc"]["Matched_Linear_PSD_EOG_Reg_cross"]["per_subject_auroc"],
        st_psd, st_psd,
    )
    _draw_slope_pair(
        ax, c_b[3] - dx, c_b[3] + dx,
        n2pc["foundation_models_frozen"]["ub_base"]["struct_cross_40sub"]["per_subject_auroc"],
        eog_n2["ub_base_EOGReg_cross"],
        st_ub, st_ub,
    )
    _draw_slope_pair(
        ax, c_b[4] - dx, c_b[4] + dx,
        n2pc["intended_adaptation_5fold_40sub"]["cbramod_lpft"]["per_subject_auroc"],
        n2pc["eog_regressed_adaptation_n2pc"]["cbramod_lpft_eogreg"]["per_subject_auroc"],
        st_cbft, st_cbft,
    )
    ax.axvline(2.20, color="#666666", linestyle="--", linewidth=0.85, alpha=0.7)
    h_heog_p3 = ax.plot([-0.5, 2.05], [p3["eog_synergy_and_heog_audit"]["heog_audit"]["pure_HEOG_cross_auroc"]] * 2, color=MODELS["eog_confound"].color, linestyle=":", linewidth=1.4, label="Pure Bipolar HEOG Reference (P3)")[0]
    h_heog_n2 = ax.plot([2.35, 6.25], [n2pc["eog_synergy_and_heog_audit"]["heog_audit"]["pure_HEOG_cross_auroc"]] * 2, color=MODELS["eog_confound"].color, linestyle="--", linewidth=1.4, label="Pure Bipolar HEOG Reference (N2pc)")[0]
    ax.set_xticks(c_b)
    ax.set_xticklabels([
        "Matched Linear\nand Spectral\n(P3 Cross)",
        "Universal-\nBrain\n(P3 Cross)",
        "Matched Linear\nand Spectral\n(N2pc Cross)",
        "Universal-\nBrain\n(N2pc Cross)",
        "CBraMod\nFine-Tuned\n(N2pc Cross)",
    ], fontsize=6.5)
    ax.set_ylabel("Cross-Participant Area Under Curve (Left: Raw, Right: Cleaned)")
    ax.set_xlim(-0.55, 6.30)
    ax.set_ylim(0.45, 1.09)
    ax.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax.grid(axis="y", alpha=0.20, linewidth=0.6)
    ax.legend(handles=[h_heog_p3, h_heog_n2], loc="upper right", fontsize=6.4)
    ax.set_title("Bipolar HEOG + VEOG Regression (0.3–30 Hz, N = 40)", loc="left", pad=6)
    _panel(ax, "B")

    sub_c_out = gs[1, 0].subgridspec(2, 1, height_ratios=[0.10, 0.90], hspace=0.05)
    ax_c_hdr = fig.add_subplot(sub_c_out[0, 0])
    ax_c_hdr.axis("off")
    ax_c_hdr.set_title("Sixty-Four-Channel Motor-Imagery Topographies (PhysioNet, N = 103)", loc="left", pad=2)
    _panel(ax_c_hdr, "C", x=-0.08, y=1.35)
    sub_c = sub_c_out[1, 0].subgridspec(1, 2, wspace=0.18)

    ch_mi = [str(c) for c in npz["eegbci_ch_names"]]
    info_mi = _make_mne_info(ch_mi)
    mi_raw_low = npz["eegbci_raw_low_left_minus_right_uv"]
    mi_csd_mu = npz["eegbci_csd_mu_left_minus_right_db"]

    ax_m1 = fig.add_subplot(sub_c[0, 0])
    v_ml = float(np.max(np.abs(mi_raw_low)))
    im_m1, _ = mne.viz.plot_topomap(mi_raw_low, info_mi, axes=ax_m1, show=False, cmap="RdBu_r", vlim=(-v_ml, v_ml), contours=4, sensors=True)
    ax_m1.set_title("Raw 0.3–4 Hertz Potential\n(Frontal Saccade Dipole)", fontsize=7.8, fontweight="bold", pad=4)
    cb_m1 = fig.colorbar(im_m1, ax=ax_m1, orientation="horizontal", fraction=0.06, pad=0.05, aspect=20)
    cb_m1.set_label("Left Minus Right Imagery (Microvolts)", fontsize=7.1)

    ax_m2 = fig.add_subplot(sub_c[0, 1])
    v_mc = float(np.max(np.abs(mi_csd_mu)))
    im_m2, _ = mne.viz.plot_topomap(mi_csd_mu, info_mi, axes=ax_m2, show=False, cmap="RdBu_r", vlim=(-v_mc, v_mc), contours=4, sensors=True)
    ax_m2.set_title("Surface Laplacian 8–30 Hertz Power\n(Radial C3/C4 Sensorimotor Rhythms)", fontsize=7.8, fontweight="bold", pad=4)
    cb_m2 = fig.colorbar(im_m2, ax=ax_m2, orientation="horizontal", fraction=0.06, pad=0.05, aspect=20)
    cb_m2.set_label("Left Minus Right Power (Decibels)", fontsize=7.1)

    # Panel D: 21-Ch Motor Strip Raw vs Surface Laplacian Slopegraphs + Two-Phase LoRA CSD Verification!
    ax = fig.add_subplot(gs[1, 1])
    m_raw = eb["motor21_raw"]
    m_csd = eb["motor21_csd"]
    specs_d = [
        ("Recentered_FilterBank_Riemann", MODELS["recentered_fb_riemann"]),
        ("FM_ub_base", MODELS["universal_brain"]),
        ("FM_luna_huge", MODELS["luna_huge"]),
        ("FM_cbramod_LP_FT", MODELS["cbramod_ft"]),
    ]
    c_d = [0.0, 1.45, 2.90, 4.35]
    dx = 0.27
    for i, (mkey, st) in enumerate(specs_d):
        _draw_slope_pair(
            ax, c_d[i] - dx, c_d[i] + dx,
            m_raw[mkey]["strict_unseen_holdout_cross"]["per_subject_auroc"],
            m_csd[mkey]["strict_unseen_holdout_cross"]["per_subject_auroc"],
            st, st,
        )
        ax.scatter(
            [c_d[i] - dx, c_d[i] + dx],
            [m_raw[mkey]["full_cohort_5fold_cross"]["auroc_mean"], m_csd[mkey]["full_cohort_5fold_cross"]["auroc_mean"]],
            marker="D", s=30, facecolor="#FFFFFF", edgecolor="#111111", linewidth=1.1, zorder=6,
        )
    # Overlay Agent 3's Two-Phase LoRA CSD + Control 3's Stem-Unfrozen + LoRA CSD on LUNA-Huge (N = 20 unseen holdout)
    for col_idx, lkey, st in [(1, "ub_base_aplora", MODELS["universal_brain"]), (2, "luna_huge_lplora", MODELS["luna_huge"])]:
        ax.errorbar(
            [c_d[col_idx] + dx + 0.14], [b3_csd[lkey]["auroc_mean"]], yerr=[b3_csd[lkey]["auroc_sem"]],
            marker="*", linestyle="none", color=st.color, markerfacecolor="#FFFFFF",
            markeredgecolor="#111111", markeredgewidth=1.0, markersize=8.5, capsize=2.0, elinewidth=1.0, zorder=7,
        )
    ax.errorbar(
        [c_d[2] + dx + 0.30], [luna_stem_csd["auroc_mean"]], yerr=[luna_stem_csd["auroc_sem"]],
        marker="P", linestyle="none", color=MODELS["luna_huge"].color, markerfacecolor=MODELS["luna_huge"].color,
        markeredgecolor="#111111", markeredgewidth=0.9, markersize=6.8, capsize=2.0, elinewidth=1.0, zorder=7,
    )
    ax.axvline(0.72, color="#666666", linestyle="--", linewidth=0.85, alpha=0.7)
    ax.axhline(0.50, color="#666666", linestyle=":", linewidth=0.85)
    ax.set_xticks(c_d)
    ax.set_xticklabels([st.multiline_name for _, st in specs_d], fontsize=7.1)
    ax.set_ylabel("Motor-Strip Area Under Curve (Left: Raw, Right: Surface Laplacian)")
    ax.set_xlim(-0.58, 5.06)
    ax.set_ylim(0.32, 1.12)
    ax.set_yticks([0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax.grid(axis="y", alpha=0.20, linewidth=0.6)
    leg_d = [
        plt.Line2D([0], [0], marker="o", color="#222222", markerfacecolor="#555555", markersize=6.0, linewidth=1.6, label="Unseen Holdout Mean (N = 20)"),
        plt.Line2D([0], [0], marker="*", color="w", markerfacecolor="#FFFFFF", markeredgecolor="#111111", markeredgewidth=1.0, markersize=8.0, label="Attention LoRA Adapted CSD (N = 20)"),
        plt.Line2D([0], [0], marker="P", color="w", markerfacecolor=MODELS["luna_huge"].color, markeredgecolor="#111111", markeredgewidth=0.9, markersize=6.6, label="LUNA Stem-Unfrozen + LoRA CSD (N = 20)"),
        plt.Line2D([0], [0], marker="D", color="w", markerfacecolor="#FFFFFF", markeredgecolor="#111111", markeredgewidth=1.1, markersize=5.8, label="Full Valid Archive Mean (N = 103)"),
        plt.Line2D([0], [0], color="#8C96A0", alpha=0.55, linewidth=1.1, label="Individual Unseen Participant"),
    ]
    ax.legend(handles=leg_d, loc="lower left", fontsize=6.1)
    ax.set_title("Twenty-One-Channel Motor Strip: Raw Versus Surface Laplacian", loc="left", pad=6)
    _panel(ax, "D")

    _save(fig, "figF4_stage2b_spatial_ocular_csd")


# ---------------------------------------------------------------------------
# FIGURE F5 (Stage 3): Between All Five Foundation Models (Upgraded to Full N = 40 in F5D!)
# ---------------------------------------------------------------------------

def make_figF5_stage3_between_five_fms() -> None:
    p3 = _load(RESULTS / "erpcore_full40_P3.json")
    cons = _load(RESULTS / "round2_consolidated_audit.json")
    fctrl = _load(REVAMP_RES / "funnel_controls_and_inlp_v2.json")
    j7 = _load(REVAMP_RES / "n40_5fold_whitebox_v1.json")
    j10 = _load(REVAMP_RES / "adversarial_hardening_v1.json")
    d1 = _load(MI_RESULTS / "pillar1_weight_spectral_anatomy.json")
    d2 = _load(MI_RESULTS / "pillar2_residual_stream_platonic.json")

    fig, axes = plt.subplots(2, 2, figsize=(14.2, 7.6), constrained_layout=True)

    # Panel A: First-Layer Pretrained Spectral Filter Imprints WITH Exact Vertical Error Bars (± SEM)!
    ax = axes[0, 0]
    c5 = j10["control5_first_layer_filter_sems"]
    f_ub = np.asarray(c5["ub_conv0"]["freqs_hz"], dtype=np.float64)
    gain_ub = np.asarray(c5["ub_conv0"]["gain_mean"], dtype=np.float64)
    sem_ub = np.asarray(c5["ub_conv0"]["gain_sem"], dtype=np.float64)

    f_rv = np.asarray(c5["reve_patch"]["freqs_hz"], dtype=np.float64)
    gain_rv = np.asarray(c5["reve_patch"]["gain_mean"], dtype=np.float64)
    sem_rv = np.asarray(c5["reve_patch"]["gain_sem"], dtype=np.float64)

    f_cb = np.asarray(c5["cbramod_spectral_proj"]["freqs_hz"], dtype=np.float64)
    gain_cb = np.asarray(c5["cbramod_spectral_proj"]["gain_mean"], dtype=np.float64)
    sem_cb = np.asarray(c5["cbramod_spectral_proj"]["gain_sem"], dtype=np.float64)

    ax.axvspan(0.5, 8.0, color=MODELS["canonical_mvpa"].color, alpha=0.11, label="Delta and Theta Band (0.5–8 Hz)")
    ax.axhline(1.0, color="#555555", linestyle="--", linewidth=1.0, label="Unity Reference (Ratio / Median = 1.0)")
    ax.axvline(50.0, color="#555555", linestyle=":", linewidth=0.95, alpha=0.75)
    ax.axvline(60.0, color="#555555", linestyle=":", linewidth=0.95, alpha=0.75)

    # Smooth transfer curve for 9-tap UB conv0 (22.2 Hz Rayleigh resolution -> mark 5 independent knots!)
    ax.fill_between(f_ub, gain_ub - sem_ub, gain_ub + sem_ub, color=MODELS["universal_brain"].color, alpha=0.13, linewidth=0.0, zorder=2)
    h_ub = ax.plot(f_ub, gain_ub, color=MODELS["universal_brain"].color, linewidth=2.0, label="Universal-Brain 9-Tap Conv. / Random (N = 128)", zorder=3)[0]
    knot_freqs = np.array([1.5625, 22.2, 44.4, 66.7, 88.9])
    knot_idx = [int(np.argmin(np.abs(f_ub - kf))) for kf in knot_freqs]
    ax.errorbar(
        f_ub[knot_idx], gain_ub[knot_idx], yerr=sem_ub[knot_idx],
        fmt="o", markersize=4.4, color=MODELS["universal_brain"].color,
        elinewidth=1.0, capsize=2.0, capthick=0.9, zorder=4,
        label="UB Independent Rayleigh Knots (Δf = 22.2 Hz)",
    )

    # REVE-Large 1,216 linear patch kernels / random init
    ax.fill_between(f_rv, gain_rv - sem_rv, gain_rv + sem_rv, color=MODELS["reve_large"].color, alpha=0.14, linewidth=0.0, zorder=2)
    ax.errorbar(
        f_rv, gain_rv, yerr=sem_rv, color=MODELS["reve_large"].color, linewidth=1.65,
        elinewidth=0.65, capsize=1.2, capthick=0.65, alpha=0.93,
        label="REVE-Large Patch Stem / Random (N = 1,216, Left)", zorder=3,
    )

    # CBraMod Fourier stem on twin right axis (median-normalized L2 norm != Pretrained/Random ratio!)
    ax_cb = ax.twinx()
    ax_cb.spines["top"].set_visible(False)
    ax_cb.spines["right"].set_visible(True)
    ax_cb.spines["right"].set_color(MODELS["cbramod"].color)
    ax_cb.fill_between(f_cb, gain_cb - sem_cb, gain_cb + sem_cb, color=MODELS["cbramod"].color, alpha=0.12, linewidth=0.0, zorder=1)
    h_cb = ax_cb.errorbar(
        f_cb, gain_cb, yerr=sem_cb, color=MODELS["cbramod"].color, linewidth=1.55, linestyle="--",
        elinewidth=0.65, capsize=1.2, capthick=0.65, alpha=0.90,
        label="CBraMod Fourier Stem / Median (N = 200, Right)", zorder=3,
    )
    ax_cb.set_ylim(0.0, 2.95)
    ax_cb.set_ylabel("CBraMod ||Col||$_2$ / Median (± SEM)", color=MODELS["cbramod"].color, fontsize=7.5)
    ax_cb.tick_params(axis="y", colors=MODELS["cbramod"].color, labelsize=7.0)

    ax.set_xlim(1, 95)
    ax.set_ylim(0.0, 2.95)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Pretrained / Random Filter Gain (± SEM)")
    ax.grid(axis="y", alpha=0.20, linewidth=0.6)
    hd_a, lb_a = ax.get_legend_handles_labels()
    hd_cb, lb_cb = ax_cb.get_legend_handles_labels()
    ax.legend(hd_a + hd_cb, lb_a + lb_cb, loc="upper left", ncol=2, fontsize=5.3)
    ax.set_title("First-Layer Spectral Imprints (3/6 Encoders; Twin Axis for CBraMod)", loc="left", pad=6)
    _panel(ax, "A")

    ax = axes[0, 1]
    ri_p3 = dict(cons["norm_verified_random_init_40sub"]["P3"])
    ri_p3.update(fctrl["cbramod_labram_controls"]["random_init_40sub"]["P3"])

    s6_40 = dict(p3["mechanistic_S1_S6_40sub"]["s6_phase_scrambled"])
    s6_ps = dict(p3["mechanistic_S1_S6_40sub"].get("per_subject", {}))
    for mk, vd in fctrl["cbramod_labram_controls"]["phase_scrambled_40sub"]["P3"].items():
        s6_40[mk] = vd["auroc_mean"]
        s6_ps[f"s6_{mk}"] = vd["per_subject_auroc"]

    ms1_p = REVAMP_RES / "mind_eeg_stage1_v1.json"
    ms2_p = REVAMP_RES / "mind_eeg_stage2_v1.json"
    ms4_p = REVAMP_RES / "mind_eeg_stage4_v1.json"
    ms1 = _load(ms1_p) if ms1_p.exists() else None
    ms2 = _load(ms2_p) if ms2_p.exists() else None
    ms4 = _load(ms4_p) if ms4_p.exists() else None

    fm_p3 = p3["foundation_models_frozen"]
    fm_specs = [
        ("LUNA-Huge\n(156 ms)", "luna_huge", MODELS["luna_huge"]),
        ("Universal-Brain\n(500 ms)", "ub_base", MODELS["universal_brain"]),
        ("REVE-Large\n(1000 ms)", "reve_large", MODELS["reve_large"]),
        ("MIND-EEG-Large\n(1000 ms, 800k h)", "mind_eeg_large", MODELS["mind_eeg_large"]),
        ("CBraMod\n(1000 ms)", "cbramod", MODELS["cbramod"]),
        ("LaBraM\n(1000 ms)", "labram", MODELS["labram"]),
    ]
    x_b = np.arange(len(fm_specs))
    for i, (_, mk, st) in enumerate(fm_specs):
        if mk == "mind_eeg_large" and ms1 is not None and ms2 is not None:
            m_p3 = ms1["erp_core"]["P3"]
            v_int = m_p3["mind_eeg_large"]["cross_struct"]["mean_auroc"]
            se_int = m_p3["mind_eeg_large"]["cross_struct"]["sem_auroc"]
            v_rnd = m_p3["mind_eeg_large_rand_3seed"]["mean_auroc"]
            se_rnd = m_p3["mind_eeg_large_rand"]["cross_struct"]["sem_auroc"]
            v_scr = ms2["phase_scramble"]["P3"]["scrambled_cross_struct"]["mean_auroc"]
            se_scr = ms2["phase_scramble"]["P3"]["scrambled_cross_struct"]["sem_auroc"]
        else:
            v_int = fm_p3[mk]["struct_cross_40sub"]["auroc_mean"]
            se_int = _sem_from_dict(fm_p3[mk]["struct_cross_40sub"].get("per_subject_auroc"))
            v_rnd = ri_p3[mk]["random_cross_mean"]
            se_rnd = _sem_from_dict(ri_p3[mk]["random_avg_per_subject_auroc"])
            v_scr = s6_40[mk]
            se_scr = _sem_from_dict(s6_ps.get(f"s6_{mk}"))
        v_lo, v_hi = min(v_int, v_rnd, v_scr), max(v_int, v_rnd, v_scr)

        ax.plot([i, i], [v_lo, v_hi], color=st.color, linewidth=1.8, alpha=0.52, zorder=2)
        if st.marker == "+":
            ax.errorbar([i - 0.06], [v_rnd], yerr=[se_rnd], fmt="o", color=st.color, markerfacecolor=tint(st.color, 0.36), markeredgecolor=st.color, markeredgewidth=1.3, markersize=6.8, capsize=2.2, zorder=4)
            ax.errorbar([i + 0.06], [v_scr], yerr=[se_scr], fmt="o", color=st.color, markerfacecolor="#FFFFFF", markeredgecolor=st.color, markeredgewidth=1.5, markersize=6.8, capsize=2.2, zorder=4)
            ax.errorbar([i], [v_int], yerr=[se_int], fmt=st.marker, color=st.color, markeredgewidth=2.2, markersize=9.2, capsize=2.2, zorder=5)
        else:
            ax.errorbar([i - 0.06], [v_rnd], yerr=[se_rnd], fmt=st.marker, color=st.color, markerfacecolor=tint(st.color, 0.36), markeredgecolor=st.color, markeredgewidth=1.3, markersize=7.2, capsize=2.2, zorder=4)
            ax.errorbar([i + 0.06], [v_scr], yerr=[se_scr], fmt=st.marker, color=st.color, markerfacecolor="#FFFFFF", markeredgecolor=st.color, markeredgewidth=1.5, markersize=7.2, capsize=2.2, zorder=4)
            ax.errorbar([i], [v_int], yerr=[se_int], fmt=st.marker, color=st.color, markerfacecolor=st.color, markeredgecolor="#222222", markeredgewidth=0.85, markersize=7.8, capsize=2.2, zorder=5)

    ax.axhline(0.50, color="#666666", linestyle=":", linewidth=0.9)
    ax.set_xticks(x_b)
    ax.set_xticklabels([s[0] for s in fm_specs], fontsize=6.5)
    ax.set_ylabel("Cross-Participant P3 Area Under Curve (30-Sensor Probe)")
    ax.set_ylim(0.45, 0.89)
    ax.grid(axis="y", alpha=0.20, linewidth=0.6)
    leg_b = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#333333", markeredgecolor="#222222", markersize=6.8, label="Filled: Pretrained Intact Waveform"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=(0.35, 0.35, 0.35, 0.35), markeredgecolor="#333333", markeredgewidth=1.2, markersize=6.8, label="Tinted: Norm-Audited Random Weights (3 Seeds)"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#FFFFFF", markeredgecolor="#333333", markeredgewidth=1.4, markersize=6.8, label="Open: Fourier Phase-Scrambled Surrogate"),
    ]
    ax.legend(handles=leg_b, loc="lower left", fontsize=6.3)
    ax.set_title("Complete Six-Model Patch Duration, Random Floor, and Phase Sensitivity", loc="left", pad=6)
    _panel(ax, "B")

    ax = axes[1, 0]
    tr = d2["trajectories"]
    for mkey, st, ls, alpha, lbl in [
        ("ub_base", MODELS["universal_brain"], "-", 1.0, "Universal-Brain (8-Region Frozen Probe)"),
        ("ub_base_rand", MODELS["universal_brain"], "--", 0.55, "Universal-Brain (Randomly Initialized Weights)"),
        ("reve_large", MODELS["reve_large"], "-.", 1.0, "REVE-Large (8-Region Frozen Probe)"),
        ("cbramod", MODELS["cbramod"], "-", 1.0, "CBraMod (8-Region Frozen Probe)"),
    ]:
        rows = tr[mkey]
        ax.plot([r["depth_frac"] for r in rows], [r["p3_cross_auroc"] for r in rows], marker=st.marker, linestyle=ls, color=st.color, alpha=alpha, linewidth=1.9, markersize=4.6, label=lbl)
    if ms4 is not None and "layer_trajectory" in ms4:
        st_m = MODELS["mind_eeg_large"]
        m_rows = ms4["layer_trajectory"]
        n_l = max(1, len(m_rows) - 1)
        ax.plot(
            [r["layer"] / n_l for r in m_rows],
            [r["cross_auroc"] for r in m_rows],
            marker=st_m.marker, linestyle="-", color=st_m.color, linewidth=1.8, markersize=5.2,
            label="MIND-EEG-Large (Mean-Pooled 22 Blocks)",
        )
    cb_ft = p3["intended_adaptation_5fold_40sub"]["cbramod_lpft"]["auroc_mean"]
    ax.scatter([1.0], [cb_ft], marker=MODELS["cbramod_ft"].marker, s=110, facecolor=MODELS["cbramod_ft"].color, edgecolor="#222222", linewidth=0.9, zorder=6, label="CBraMod Fine-Tuned (30-Sensor End-to-End LP-FT)")
    ax.annotate("", xy=(1.0, cb_ft - 0.004), xytext=(1.0, tr["cbramod"][-1]["p3_cross_auroc"] + 0.004), arrowprops=dict(arrowstyle="->", color=MODELS["cbramod_ft"].color, lw=1.5))
    ax.set_xlim(-0.04, 1.06)
    ax.set_ylim(0.64, 0.85)
    ax.set_xlabel("Normalized Transformer Depth (0: Input Stem, 1: Final Transformer Block)")
    ax.set_ylabel("Cross-Participant P3 Area Under Curve (8-Region / Pooled Probe)")
    ax.grid(True, alpha=0.20, linewidth=0.6)
    ax.legend(loc="lower center", ncol=1, fontsize=5.8, framealpha=0.92)
    ax.set_title("Layerwise Oddball Emergence and Masked-Reconstruction Compression", loc="left", pad=6)
    _panel(ax, "C")

    # Panel D: Full N = 40 (5-Fold Out-of-Fold, +/- SEM!) Oblique LEACE vs. Standardized INLP Width Law!
    ax = axes[1, 1]
    soe40 = j7["part2_standardized_ocular_erasure_5fold_n40"]
    x_leace = np.array([0.0, 1.0])
    x_inlp = np.array([2.2, 3.2, 4.2, 5.2, 6.2])
    for mk, st, dim_txt in [
        ("ub_base", MODELS["universal_brain"], "768 Dimensions"),
        ("reve_large", MODELS["reve_large"], "1216 Dimensions"),
        ("cbramod", MODELS["cbramod"], "200 Dimensions"),
    ]:
        ev_b = soe40[mk]["base_unmodified"]
        ev_l = soe40[mk]["oblique_mahalanobis_leace_rank2"]
        ev_i = [soe40[mk]["standardized_inlp_rank_sweep"][rk] for rk in ["2", "8", "16", "32"]]

        ax.errorbar(
            x_leace,
            [ev_b["veog_adversarial_loso_r2_fold_mean"], ev_l["veog_adversarial_loso_r2_fold_mean"]],
            yerr=[ev_b["veog_adversarial_loso_r2_fold_sem"], ev_l["veog_adversarial_loso_r2_fold_sem"]],
            marker=st.marker, linestyle="-", color=st.color, linewidth=2.0, markersize=5.4, capsize=2.0,
            label=f"{st.full_name} ({dim_txt})",
        )
        ax.plot(x_leace, [ev_b["veog_source_guardedness_r2_fold_mean"], ev_l["veog_source_guardedness_r2_fold_mean"]], linestyle=":", color=st.color, linewidth=1.3, alpha=0.65)

        ax.errorbar(
            x_inlp,
            [ev_b["veog_adversarial_loso_r2_fold_mean"]] + [e["veog_adversarial_loso_r2_fold_mean"] for e in ev_i],
            yerr=[ev_b["veog_adversarial_loso_r2_fold_sem"]] + [e["veog_adversarial_loso_r2_fold_sem"] for e in ev_i],
            marker=st.marker, linestyle="-", color=st.color, linewidth=2.0, markersize=5.4, capsize=2.0,
        )
        ax.plot(x_inlp, [ev_b["veog_source_guardedness_r2_fold_mean"]] + [e["veog_source_guardedness_r2_fold_mean"] for e in ev_i], linestyle=":", color=st.color, linewidth=1.3, alpha=0.65)

    ax.axvline(1.60, color="#666666", linestyle="--", linewidth=0.9, alpha=0.75)
    ax.axhline(0.0, color="#444444", linewidth=0.85)
    h_sol = plt.Line2D([0], [0], color="#333333", linestyle="-", linewidth=1.9, label="Solid: Unseen-Participant 5-Fold Probe (± SEM)")
    h_dot = plt.Line2D([0], [0], color="#333333", linestyle=":", linewidth=1.4, label="Dotted: Retrained Train→Test OOF Guardedness")
    hd_d, _ = ax.get_legend_handles_labels()
    hd_d.extend([h_sol, h_dot])
    ax.set_xticks([0.0, 1.0, 2.2, 3.2, 4.2, 5.2, 6.2])
    ax.set_xticklabels([
        "Unmodified\nStream",
        "Oblique LEACE\n(Rank 2)",
        "Unmodified\nStream",
        "Std. INLP\n(Rank 2)",
        "Std. INLP\n(Rank 8)",
        "Std. INLP\n(Rank 16)",
        "Std. INLP\n(Rank 32)",
    ], fontsize=6.4)
    ax.set_ylabel("Held-Out Vertical Electrooculogram R² (N = 40, ± SEM)")
    ax.set_ylim(-0.18, 1.24)
    ax.grid(True, alpha=0.20, linewidth=0.6)
    ax.legend(handles=hd_d, loc="upper right", ncol=1, fontsize=6.0)
    ax.set_title("Post-Hoc Linear Ocular Erasure Across Pretrained Residual Streams (N = 40)", loc="left", pad=6)
    _panel(ax, "D")

    _save(fig, "figF5_stage3_between_five_fms")


# ---------------------------------------------------------------------------
# FIGURE F6 (Stage 4A): Deep-Dive Inside Universal-Brain (Upgraded to Full N = 40, 800 Pairs in F6D!)
# ---------------------------------------------------------------------------

def make_figF6_stage4_universal_brain_deepdive() -> None:
    psych = _load(RESULTS / "psychophysiology_expansion.json")
    p3 = _load(RESULTS / "erpcore_full40_P3.json")
    cons = _load(RESULTS / "round2_consolidated_audit.json")
    j7 = _load(REVAMP_RES / "n40_5fold_whitebox_v1.json")
    d2 = _load(MI_RESULTS / "pillar2_residual_stream_platonic.json")
    pd_ = psych["partD_p3_40sub_tgm_topomaps"]

    fig = plt.figure(figsize=(14.2, 7.7), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.02, 1.0])

    ax_cka = fig.add_subplot(gs[0, 0])
    cka_keys = d2["platonic_cka"]["keys"]
    cka_mat = np.asarray(d2["platonic_cka"]["matrix"])
    def _cka(k1: str, k2: str) -> float:
        return float(cka_mat[cka_keys.index(k1), cka_keys.index(k2)])
    cka_pairs = [
        ("Universal-Brain vs.\nCanonical MVPA", _cka("ub_base_Lfin", "Canonical_MVPA"), MODELS["canonical_mvpa"].color),
        ("Random Universal-Brain\nvs. Canonical MVPA", _cka("ub_base_rand_Lfin", "Canonical_MVPA"), "#8C96A0"),
        ("Universal-Brain vs.\nRandom Universal-Brain", _cka("ub_base_Lfin", "ub_base_rand_Lfin"), tint(MODELS["universal_brain"].color, 0.55)),
        ("Universal-Brain vs.\nCBraMod (Mid Block)", _cka("ub_base_Lfin", "cbramod_Lmid"), MODELS["cbramod"].color),
        ("Universal-Brain vs.\nREVE-Large (Final)", _cka("ub_base_Lfin", "reve_large_Lfin"), MODELS["reve_large"].color),
    ]
    ms4_p = REVAMP_RES / "mind_eeg_stage4_v1.json"
    if ms4_p.exists():
        m_cka = _load(ms4_p).get("cross_model_cka", {})
        if "mind_eeg_large_vs_ub_base" in m_cka:
            cka_pairs.append(("MIND-EEG-Large vs.\nUniversal-Brain (Final)", float(m_cka["mind_eeg_large_vs_ub_base"]), tint(MODELS["mind_eeg_large"].color, 0.65)))
        if "mind_eeg_large_vs_reve_large" in m_cka:
            cka_pairs.append(("MIND-EEG-Large vs.\nREVE-Large (Final)", float(m_cka["mind_eeg_large_vs_reve_large"]), MODELS["mind_eeg_large"].color))
    y_ck = np.arange(len(cka_pairs))
    for yi, (_, val, col) in enumerate(cka_pairs):
        ax_cka.barh(yi, val, height=0.60, color=col, edgecolor="#222222", linewidth=0.65)
    ax_cka.set_yticks(y_ck)
    ax_cka.set_yticklabels([p[0] for p in cka_pairs], fontsize=6.8)
    ax_cka.set_xlabel(r"Debiased Linear CKA ($\mathrm{HSIC}_1$, P3)")
    ax_cka.set_xlim(0.0, 0.90)
    ax_cka.grid(axis="x", alpha=0.20, linewidth=0.6)
    ax_cka.set_title("Debiased Platonic CKA Alignment Inside Universal-Brain", loc="left", pad=6)
    _panel(ax_cka, "A")

    sub_b_out = gs[0, 1].subgridspec(2, 1, height_ratios=[0.10, 0.90], hspace=0.05)
    ax_b_hdr = fig.add_subplot(sub_b_out[0, 0])
    ax_b_hdr.axis("off")
    ax_b_hdr.set_title("Unclipped Causal Leave-One-Channel-Out Occlusion (P3, N = 40)", loc="left", pad=2)
    _panel(ax_b_hdr, "B", x=-0.08, y=1.35)
    sub_b = sub_b_out[1, 0].subgridspec(1, 3, wspace=0.14)

    loco_raw = p3["loco_channel_occlusion_40sub"]["models"]
    loco_eog = cons["eog_regressed_loco_p3_40sub"]
    ch_names = loco_eog["ch_names"]
    info_30 = _make_mne_info(ch_names)
    all_drops = (
        list(loco_raw["Canonical_MVPA"]["delta_auroc_drop"].values())
        + list(loco_raw["ub_base"]["delta_auroc_drop"].values())
        + list(loco_eog["ub_base_eog_reg_loco_drops"].values())
    )
    vmax_true = float(max(abs(v) for v in all_drops)) * 1.02
    topo_specs = [
        ("Canonical Multivariate\nPattern Analysis", loco_raw["Canonical_MVPA"]["delta_auroc_drop"]),
        ("Universal-Brain\nUncleaned Scalp", loco_raw["ub_base"]["delta_auroc_drop"]),
        ("Universal-Brain\nEOG-Regressed", loco_eog["ub_base_eog_reg_loco_drops"]),
    ]
    topo_axes = []
    im_last = None
    for idx, (ttl, vd) in enumerate(topo_specs):
        ax_t = fig.add_subplot(sub_b[0, idx])
        topo_axes.append(ax_t)
        vec = np.asarray([float(vd.get(c, 0.0)) for c in ch_names], dtype=np.float64)
        im_last, _ = mne.viz.plot_topomap(vec, info_30, axes=ax_t, show=False, cmap="RdBu_r", vlim=(-vmax_true, vmax_true), contours=4, sensors=True)
        ax_t.set_title(ttl, fontsize=7.6, fontweight="bold", pad=4)
    cb_b = fig.colorbar(im_last, ax=topo_axes, orientation="horizontal", fraction=0.06, pad=0.06, aspect=28)
    cb_b.set_label("Unclipped Causal Occlusion Change (ΔAUROC; Positive = Accuracy Drop)", fontsize=7.3)

    ax = fig.add_subplot(gs[1, 0])
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(True)
    ax2.spines["right"].set_color(CONCEPT_COLORS["pz_waveform"])
    ub_rows = d2["trajectories"]["ub_base"]
    ls_ub = [r["layer"] for r in ub_rows]
    h1 = ax.plot(ls_ub, [r["p3_cross_auroc"] for r in ub_rows], marker="o", linestyle="-", color=MODELS["universal_brain"].color, linewidth=2.0, markersize=5.0, label="P3 Oddball Target AUROC (8-Region, Left Axis)")[0]
    h2 = ax.plot(ls_ub, [r["rt_fast_slow_auroc"] for r in ub_rows], marker="s", linestyle="-", color=CONCEPT_COLORS["motor_rt"], linewidth=1.9, markersize=4.8, label="Fast vs. Slow Reaction-Time AUROC (Left Axis)")[0]
    h3 = ax2.plot(ls_ub, [r["pz_erp_r2"] for r in ub_rows], marker="v", linestyle=":", color=CONCEPT_COLORS["pz_waveform"], linewidth=2.0, markersize=5.2, label="Pz 300–600 ms Mean Amplitude R² (Right Axis)")[0]
    ax.set_xticks(ls_ub)
    ax.set_xticklabels(["Stem"] + [str(b) for b in range(1, 13)], fontsize=7.1)
    ax.set_xlabel("Universal-Brain Representation Stage (Stem and Transformer Blocks 1–12)")
    ax.set_ylabel("Cross-Participant Group-Mean AUROC (N = 40)")
    ax2.set_ylabel("Pz 300–600 ms Mean Amplitude R²", color=CONCEPT_COLORS["pz_waveform"])
    ax.set_ylim(0.58, 0.85)
    ax2.set_ylim(0.00, 0.24)
    ax.grid(True, alpha=0.20, linewidth=0.6)
    ax.legend(handles=[h1, h2, h3], loc="lower left", fontsize=6.4)
    ax.set_title("Block-by-Block Multi-Concept Divergence Inside Universal-Brain", loc="left", pad=6)
    _panel(ax, "C")

    # Panel D: Full N = 40 (800 Balanced Counterfactual Pairs!) Swap-Controlled Causal Patching
    ax = fig.add_subplot(gs[1, 1])
    ubp40 = j7["part3_ub_causal_patching_n40_800pairs"]
    blks = np.asarray(ubp40["p3"]["blocks_1idx"], dtype=np.int64)
    for m_arr, se_arr, col, mk_s, ls_s, lbl in [
        (ubp40["p3"]["denoise_net_mean_pct"]["mlp"], ubp40["p3"]["denoise_net_sub_sem_pct"]["mlp"], MODELS["matched_linear_psd"].color, "o", "-", "P300 Oddball: Multilayer Perceptron (Denoise ± SEM)"),
        (ubp40["p3"]["denoise_net_mean_pct"]["attn"], ubp40["p3"]["denoise_net_sub_sem_pct"]["attn"], MODELS["canonical_mvpa"].color, "o", "--", "P300 Oddball: Spatial Self-Attention (Denoise ± SEM)"),
        (ubp40["veog"]["denoise_net_mean_pct"]["attn"], ubp40["veog"]["denoise_net_sub_sem_pct"]["attn"], CONCEPT_COLORS["veog"], "D", "-", "VEOG Blink: Spatial Self-Attention (Denoise ± SEM)"),
        (ubp40["veog"]["denoise_net_mean_pct"]["mlp"], ubp40["veog"]["denoise_net_sub_sem_pct"]["mlp"], "#E67E22", "D", "--", "VEOG Blink: Multilayer Perceptron (Denoise ± SEM)"),
    ]:
        ym = np.asarray(m_arr, dtype=np.float64)
        yse = np.asarray(se_arr, dtype=np.float64)
        ax.plot(blks, ym, marker=mk_s, linestyle=ls_s, color=col, linewidth=2.0, markersize=5.0, label=lbl)
        ax.fill_between(blks, ym - yse, ym + yse, color=col, alpha=0.16)
    ax.axhline(0.0, color="#444444", linewidth=0.85)
    ax.set_xticks(blks)
    ax.set_xlabel("Universal-Brain Transformer Block (1–12)")
    ax.set_ylabel("Controlled Net Causal Recovery (% of Gap ± SEM, N = 40)")
    ax.set_ylim(-5.0, 23.5)
    ax.grid(axis="y", alpha=0.20, linewidth=0.6)
    ax.legend(loc="upper left", ncol=1, fontsize=6.3)
    ax.set_title("Swap-Controlled Causal Circuit Dissociation (N = 40, 800 Pairs)", loc="left", pad=6)
    _panel(ax, "D")

    _save(fig, "figF6_stage4_universal_brain_deepdive")


# ---------------------------------------------------------------------------
# FIGURE F7 (Stage 4B): Full N = 40 (5-Fold Out-of-Fold) 3-Domain Inverse-ICA Cards & 40/40 Blink Gating
# ---------------------------------------------------------------------------

def make_figF7_stage4b_superposition_sae_and_blink_gating() -> None:
    d40 = np.load(REVAMP_RES / "n40_5fold_whitebox_arrays_v1.npz", allow_pickle=True)
    dsub = np.load(REVAMP_RES / "fig7_per_subject_arrays_v1.npz", allow_pickle=True)
    j7 = _load(REVAMP_RES / "n40_5fold_whitebox_v1.json")
    j11 = _load(REVAMP_RES / "fig7_per_subject_analysis_v1.json")
    p4 = j7["part4_inverse_ica_sae_blink_and_subtraction_n40"]
    subs = j11["per_subject"]

    times = d40["times_erp_ms"]
    freqs = d40["freqs_hz"]
    ch_names = [str(c) for c in d40["ch_names"]]
    tfr_chs = [str(c) for c in d40["tfr_ch_names"]]
    info = _make_mne_info(ch_names)

    col_ub = MODELS["universal_brain"].color
    col_mvpa = MODELS["canonical_mvpa"].color
    col_blink = MODELS["eog_confound"].color
    col_alpha = "#008B74"
    col_dark = "#22272E"
    col_gray = "#6E7781"

    fig = plt.figure(figsize=(14.2, 10.1))
    outer = gridspec.GridSpec(2, 1, figure=fig, height_ratios=[2.22, 1.06], hspace=0.35)
    top_gs = gridspec.GridSpecFromSubplotSpec(
        3, 3, subplot_spec=outer[0], hspace=0.45, wspace=0.29, width_ratios=[1.15, 1.15, 0.72]
    )
    bot_gs = gridspec.GridSpecFromSubplotSpec(
        1, 2, subplot_spec=outer[1], wspace=0.28, width_ratios=[1.05, 1.0]
    )

    rows = [
        ("A", "ub_p3", "ub_p3_wf_pz", "Pz", "Composite Decision Node (P300, N = 40)", col_ub, "evoked", (-4.8, 6.4)),
        ("B", "sae_veog", "sae_veog_wf_fp1", "Fp1", "Zero-Peek SAE Blink Latent (5-Fold N = 40)", col_blink, "blink", (-5.0, 56.0)),
        ("C", "sae_alpha", "sae_alpha_wf_oz", "Oz", "Global/Posterior Tonic Alpha Latent (n = 39 Active)", col_alpha, "alpha", (-3.2, 3.8)),
    ]
    for r_i, (plbl, key, sub_wf_key, ch, title_row, col, topo_mode, wf_ylim) in enumerate(rows):
        ci = ch_names.index(ch)
        ctfr = tfr_chs.index(ch)

        ax0 = fig.add_subplot(top_gs[r_i, 0])
        _panel(ax0, plbl, x=-0.16, y=1.20)
        vm = d40[f"haufe_{key}_volt_mean"][ci]
        vs = d40[f"haufe_{key}_volt_sem"][ci]
        wf_sub = dsub[sub_wf_key]
        ax0.axvline(0, color=col_dark, lw=0.8, zorder=1)
        ax0.axvline(500, color=col_ub, lw=0.95, ls="--", alpha=0.85, zorder=1)
        ax0.axhline(0, color=col_gray, lw=0.65, zorder=1)
        for si in range(wf_sub.shape[0]):
            ax0.plot(times, wf_sub[si], color=col, lw=0.52, alpha=0.15, zorder=2)
        ax0.fill_between(times, vm - vs, vm + vs, color=tint(col, 0.30), lw=0, zorder=3)
        ax0.plot(times, vm, color=col, lw=2.05, zorder=4)
        ax0.set_xlim(-200, 1000)
        ax0.set_ylim(*wf_ylim)
        ax0.set_ylabel(f"{ch} (μV/SD)")
        ax0.set_title(f"{title_row}: Time ({ch})", fontsize=8.7)
        if r_i == 0:
            leg_wf = [
                plt.Line2D([0], [0], color=col, lw=0.9, alpha=0.45, label="Individual Participants (N = 40)"),
                plt.Line2D([0], [0], color=col, lw=2.05, label="Cohort Mean ± SEM"),
            ]
            ax0.legend(handles=leg_wf, loc="upper left", ncol=1, fontsize=5.8, handlelength=1.45)
        if r_i == 2:
            ax0.set_xlabel("Time Relative to Stimulus Onset (Milliseconds)")

        ax1 = fig.add_subplot(top_gs[r_i, 1])
        ersp = d40[f"haufe_{key}_ersp_mean"][ctfr]
        vl = max(0.55, round(float(np.percentile(np.abs(ersp), 99)), 2))
        im = ax1.pcolormesh(times, freqs, ersp, shading="auto", cmap="RdBu_r", vmin=-vl, vmax=vl)
        ax1.axvline(0, color=col_dark, lw=0.8)
        ax1.axvline(500, color=col_ub, lw=0.95, ls="--", alpha=0.85)
        ax1.axhline(8.0, color=col_dark, lw=0.65, ls=":")
        ax1.axhline(13.0, color=col_dark, lw=0.65, ls=":")
        ax1.set_xlim(-200, 1000)
        ax1.set_ylim(2, 56)
        ax1.set_ylabel("Frequency (Hz)")
        ax1.set_title(f"Morlet Time–Frequency Power ({ch})", fontsize=8.7)
        cb = fig.colorbar(im, ax=ax1, pad=0.02, aspect=16)
        cb.set_label("dB/SD", fontsize=7.3)
        if r_i == 2:
            ax1.set_xlabel("Time Relative to Stimulus Onset (Milliseconds)")

        ax2 = fig.add_subplot(top_gs[r_i, 2])
        if topo_mode == "evoked":
            tp = d40[f"haufe_{key}_topo_evoked_300_600"]
            t_lbl = "Evoked 300–600 ms (μV/SD)"
        elif topo_mode == "blink":
            tp = d40[f"haufe_{key}_topo_evoked_0_1000"]
            t_lbl = "Evoked 0–1000 ms (μV/SD)"
        else:
            tp = d40[f"haufe_{key}_bp30_mean"][:, 2]
            t_lbl = "Total 8–13 Hz (dB/SD)"
        vmt = float(np.abs(tp).max())
        im_t, _ = mne.viz.plot_topomap(tp, info, axes=ax2, show=False, cmap="RdBu_r", vlim=(-vmt, vmt), contours=5, sensors=True)
        ax2.set_title(t_lbl, fontsize=8.2)
        cb_t = fig.colorbar(im_t, ax=ax2, fraction=0.06, pad=0.04)
        cb_t.ax.tick_params(labelsize=6.8)

    # Panel D (ex-E): Single-Subject Dual-Domain Superposition Inside P300 Decision Node (N = 40)
    # (Old F7D GroupNorm 1/sigma scaling moved to Supplementary Figure figS_groupnorm_blink_scaling)
    axE = fig.add_subplot(bot_gs[0, 0])
    _panel(axE, "D", x=-0.14, y=1.14)
    pz_uv = np.array([s["ub_p3"]["pz_300_600_uv"] for s in subs], dtype=np.float64)
    pz_erd = np.array([s["ub_p3"]["pz_ersp_alpha_beta_db"] for s in subs], dtype=np.float64)
    auroc = np.array([s["ub_p3"]["auroc"] for s in subs], dtype=np.float64)

    axE.axvline(0.0, color=col_gray, lw=0.8, ls="--", zorder=1)
    axE.axhline(0.0, color=col_gray, lw=0.8, ls="--", zorder=1)
    xmax_e = max(float(pz_uv.max()) * 1.12, 9.0)
    xmin_e = min(float(pz_uv.min()) * 1.22, -2.3)
    ymax_e = max(float(pz_erd.max()) * 1.55, 0.40)
    ymin_e = min(float(pz_erd.min()) * 1.15, -0.96)
    axE.axvspan(0.0, xmax_e, ymin=0.0, ymax=(0.0 - ymin_e) / (ymax_e - ymin_e), color=tint(col_ub, 0.07), zorder=0)

    sc_e = axE.scatter(
        pz_uv, pz_erd, c=auroc, cmap="viridis",
        vmin=float(np.percentile(auroc, 5)), vmax=float(np.percentile(auroc, 95)),
        s=36, edgecolor=col_dark, lw=0.52, zorder=4,
    )
    mx, sx = float(pz_uv.mean()), float(np.std(pz_uv, ddof=1) / math.sqrt(len(pz_uv)))
    my, sy = float(pz_erd.mean()), float(np.std(pz_erd, ddof=1) / math.sqrt(len(pz_erd)))
    axE.errorbar(
        [mx], [my], xerr=[sx], yerr=[sy], fmt="D", color=col_ub,
        markeredgecolor=col_dark, markeredgewidth=0.85, markersize=6.6,
        ecolor=col_dark, elinewidth=1.15, capsize=2.6, label="Cohort Mean ± SEM", zorder=6,
    )
    cbE = fig.colorbar(sc_e, ax=axE, pad=0.022, fraction=0.044)
    cbE.set_label("Out-of-Fold AUROC", fontsize=7.4)
    cbE.ax.tick_params(labelsize=6.8)
    axE.set_xlim(xmin_e, xmax_e)
    axE.set_ylim(ymin_e, ymax_e)
    axE.set_xlabel("Pz Evoked 300–600 ms (μV/SD)")
    axE.set_ylabel("Pz Total 8–25 Hz Power (dB/SD)")
    axE.set_title("Single-Subject Dual-Domain Superposition (N = 40)", fontsize=8.8)
    axE.legend(loc="upper right", fontsize=6.4)
    # Annotate the two negative-evoked Pz responders (sub-009* railed PO8 repaired, sub-040)
    for sid_lbl, display_lbl, dxy in [("sub-009", "sub-009*", (-0.25, 0.14)), ("sub-040", "sub-040", (-0.30, -0.18))]:
        hit = [s for s in subs if s["subject"] == sid_lbl]
        if hit:
            sx_pt = hit[0]["ub_p3"]["pz_300_600_uv"]
            sy_pt = hit[0]["ub_p3"]["pz_ersp_alpha_beta_db"]
            axE.annotate(
                display_lbl, xy=(sx_pt, sy_pt), xytext=(sx_pt + dxy[0], sy_pt + dxy[1]),
                fontsize=5.8, color=col_dark, ha="center",
                arrowprops=dict(arrowstyle="-", color=col_gray, lw=0.6),
            )

    # Panel E (ex-F): Spectro-Temporal Alignment Predicts Individual Cross-Participant P300 Decoding (N = 40)
    axF = fig.add_subplot(bot_gs[0, 1])
    _panel(axF, "E", x=-0.14, y=1.14)
    ersp_cos = np.array([s["ub_p3"]["loso_cos_ersp_pz"] for s in subs], dtype=np.float64)
    railed_flag = np.array([len(s["railed_interpolated"]) > 0 for s in subs], dtype=bool)

    slope, intercept, _, _, _ = stats.linregress(ersp_cos, auroc)
    xg = np.linspace(float(ersp_cos.min()) - 0.03, float(ersp_cos.max()) + 0.03, 120)
    yg = slope * xg + intercept
    n_f = len(ersp_cos)
    resid = auroc - (slope * ersp_cos + intercept)
    s_err = math.sqrt(float(np.sum(resid ** 2)) / max(n_f - 2, 1))
    t_crit = float(stats.t.ppf(0.975, df=max(n_f - 2, 1)))
    se_line = s_err * np.sqrt(1.0 / n_f + (xg - ersp_cos.mean()) ** 2 / np.sum((ersp_cos - ersp_cos.mean()) ** 2))

    axF.fill_between(xg, yg - t_crit * se_line, yg + t_crit * se_line, color=tint(col_ub, 0.16), lw=0, zorder=1)
    axF.plot(xg, yg, color=col_ub, lw=1.75, label="Linear Trend (95% CI)", zorder=2)
    axF.scatter(
        ersp_cos[~railed_flag], auroc[~railed_flag],
        s=34, color=col_mvpa, edgecolor=col_dark, lw=0.52, alpha=0.88,
        label="Uninterpolated (n = 36)", zorder=4,
    )
    if railed_flag.any():
        axF.scatter(
            ersp_cos[railed_flag], auroc[railed_flag],
            s=48, marker="D", color=col_blink, edgecolor=col_dark, lw=0.62, alpha=0.95,
            label="Railed Guarded (n = 4)", zorder=5,
        )
    axF.set_xlim(float(ersp_cos.min()) - 0.05, float(ersp_cos.max()) + 0.06)
    axF.set_ylim(0.50, 1.07)
    axF.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    axF.set_xlabel("Pz Total ERSP LOSO Cosine")
    axF.set_ylabel("Out-of-Fold P300 AUROC")
    axF.set_title("Spectro-Temporal Alignment vs. Decoding (N = 40)", fontsize=8.8)
    axF.legend(loc="upper left", fontsize=6.4)

    _save(fig, "figF7_stage4b_superposition_sae_and_blink_gating")


# ---------------------------------------------------------------------------
# FIGURE F8 (Stage 4C): Full N = 40 Filter-vs-Pattern, Invertibility Frontier & Sub-Patch Seam Resolution!
# ---------------------------------------------------------------------------

def make_figF8_stage4c_filter_vs_pattern_and_invertibility() -> None:
    j7 = _load(REVAMP_RES / "n40_5fold_whitebox_v1.json")
    j8 = _load(REVAMP_RES / "subpatch_stride_and_shift_v1.json")
    j10 = _load(REVAMP_RES / "adversarial_hardening_v1.json")
    p4 = j7["part4_inverse_ica_sae_blink_and_subtraction_n40"]
    fvp = p4["filter_vs_pattern_spectral_law_n40"]
    vd40 = p4["classical_variance_decomposition_n40"]
    oof40 = p4["oof_decision_probes_n40"]

    e2_p3 = j8["experiment2_onset_shift_causality"]["P3"]
    e2_n170 = j8["experiment2_onset_shift_causality"]["N170"]

    col_ub = MODELS["universal_brain"].color
    col_reve = MODELS["reve_large"].color
    col_cbra = MODELS["cbramod"].color
    col_mvpa = MODELS["canonical_mvpa"].color
    col_ica = "#008B74"
    col_purple = "#6C5CE7"
    col_dark = "#22272E"
    col_gray = "#6E7781"

    fig, axes = plt.subplots(2, 2, figsize=(14.2, 7.6), constrained_layout=True)

    # Panel A: Full N = 40 Nonlinear Filter-Versus-Pattern Spectral Law
    axA = axes[0, 0]
    _panel(axA, "A")
    band_labels = [
        "Delta\n(0.5–4 Hz)",
        "Theta\n(4–8 Hz)",
        "Alpha\n(8–13 Hz)",
        "Beta\n(13–30 Hz)",
        "Gamma\n(30–75 Hz)",
    ]
    gt_m = np.asarray(fvp["ub_causal_bandstop_drop_pct_mean"], dtype=np.float64)
    gt_se = np.asarray(fvp["ub_causal_bandstop_drop_pct_sem"], dtype=np.float64)
    hev_m = np.asarray(fvp["ub_haufe_evoked_share_pct_mean"], dtype=np.float64)
    hev_se = np.asarray(fvp["ub_haufe_evoked_share_pct_sem"], dtype=np.float64)
    hin_m = np.asarray(fvp["ub_haufe_induced_share_pct_mean"], dtype=np.float64)
    hin_se = np.asarray(fvp["ub_haufe_induced_share_pct_sem"], dtype=np.float64)
    gr_m = np.asarray(fvp["ub_input_gradient_share_pct_mean"], dtype=np.float64)
    gr_se = np.asarray(fvp["ub_input_gradient_share_pct_sem"], dtype=np.float64)

    x = np.arange(len(band_labels))
    w = 0.20
    ekw = {"elinewidth": 1.0, "capsize": 2.2, "ecolor": col_dark}
    axA.axhline(0, color=col_gray, lw=0.75)
    axA.bar(x - 1.5 * w, gt_m, yerr=gt_se, width=w, color=col_dark, error_kw=ekw, label="Ground-Truth Causal Band-Stop (% Gap Drop)")
    axA.bar(x - 0.5 * w, hev_m, yerr=hev_se, width=w, color=col_ub, error_kw=ekw, label="Haufe Forward Evoked Voltage (% Share)")
    axA.bar(x + 0.5 * w, hin_m, yerr=hin_se, width=w, color=col_ica, error_kw=ekw, label="Haufe Forward Total Power (% Share)")
    axA.bar(x + 1.5 * w, gr_m, yerr=gr_se, width=w, color=col_reve, error_kw=ekw, label="Exact Backpropagated Gradient (% Share)")
    axA.set_xticks(x)
    axA.set_xticklabels(band_labels, fontsize=7.5)
    axA.set_ylim(-8, 102)
    axA.set_ylabel("Spectral Share or Causal Gap Drop (% ± SEM)")
    axA.grid(axis="y", alpha=0.20, linewidth=0.6)
    axA.set_title("Nonlinear Filter-Versus-Pattern Spectral Law (N = 40)", loc="left", pad=6)
    axA.legend(loc="upper right", ncol=1, fontsize=6.3)

    # Panel B: Full N = 40 Cross-Architecture Decoding Accuracy Versus Classical Invertibility Frontier
    axB = axes[0, 1]
    _panel(axB, "B")
    archs = [
        ("mvpa_p3", MODELS["canonical_mvpa"].full_name, col_mvpa, MODELS["canonical_mvpa"].marker),
        ("ub_p3", MODELS["universal_brain"].full_name, col_ub, MODELS["universal_brain"].marker),
        ("reve_p3", MODELS["reve_large"].full_name, col_reve, MODELS["reve_large"].marker),
        ("cbramod_p3", MODELS["cbramod"].full_name, col_cbra, MODELS["cbramod"].marker),
    ]
    for ak, lbl, col, mk in archs:
        x_val = vd40[ak]["comb_sub_mean"] * 100.0
        x_err = vd40[ak]["comb_sub_sem"] * 100.0
        x_volt = vd40[ak]["volt_sub_mean"] * 100.0
        y_val = oof40[ak]["auroc_mean"]
        y_err = oof40[ak]["auroc_sem"]
        if x_val - x_volt > 0.6:
            axB.plot([x_volt, x_val], [y_val, y_val], color=col, lw=1.6, ls="--", zorder=2)
            axB.scatter([x_volt], [y_val], s=46, marker=mk, facecolor="#FFFFFF", edgecolor=col, lw=1.4, zorder=3)
        axB.errorbar(
            [x_val], [y_val], xerr=[x_err], yerr=[y_err], fmt="none",
            ecolor=col, elinewidth=1.4, capsize=3.0, alpha=0.90, zorder=3,
        )
        axB.scatter([x_val], [y_val], s=84, marker=mk, color=col, edgecolor=col_dark, lw=0.85, label=lbl, zorder=4)

    axB.scatter([], [], s=46, marker="o", facecolor="#FFFFFF", edgecolor=col_dark, lw=1.35, label="Open Symbol: Linear Phase-Locked Voltage Alone")
    axB.scatter([], [], s=68, marker="o", color=col_dark, label="Filled Symbol: Voltage + Total Spectral Power (± SEM)")
    axB.set_xlim(18, 106)
    axB.set_ylim(0.64, 0.84)
    axB.set_xlabel("Participant-Mean Classical EEG Variance Explained (R², % ± SEM)")
    axB.set_ylabel("Five-Fold Out-of-Fold P300 AUROC (N = 40, ± SEM)")
    axB.grid(True, alpha=0.20, linewidth=0.6)
    axB.set_title("Decoding Accuracy Versus Classical Invertibility Frontier (N = 40)", loc="left", pad=6)
    axB.legend(loc="upper right", ncol=1, fontsize=6.2)

    # Panel C: Zero-Shot Real-EEG Onset-Shift Generalization Across the 500-ms Patch Seam (P3, N = 40)
    axC = axes[1, 0]
    _panel(axC, "C")
    sh_ms = np.asarray(e2_p3["shifts_ms"], dtype=np.float64)
    ub_sc = e2_p3["universal_brain_shift_and_attribution"]["shift_curves"]
    cl_sc = e2_p3["classical_shift_curves"]
    lr_sc = e2_p3["luna_and_reve_shift_curves"]

    shift_series = [
        (ub_sc["UB_DenseStride_50ms_SinglePatch_LSE_Detector"], "Universal-Brain 50-ms Stride (Single-Patch LSE)", col_ica, "D", "-", 2.1),
        (ub_sc["UB_DenseStride_50ms_ShiftInvariant_MeanMaxPool"], "Universal-Brain 50-ms Stride (Mean+Max Pool)", col_ub, "s", "--", 1.9),
        (ub_sc["UB_Native_500ms_T2"], "Universal-Brain Native (500-ms Non-Overlapping)", col_ub, "o", "-", 2.0),
        (lr_sc["REVE_Large_1000ms"], "REVE-Large Native (1000-ms Patch)", col_reve, MODELS["reve_large"].marker, "-.", 1.7),
        (cl_sc["Canonical_MVPA"], "Canonical MVPA (Phase-Locked Template)", col_mvpa, MODELS["canonical_mvpa"].marker, ":", 1.7),
    ]
    axC.axhline(0.50, color=col_gray, lw=0.85, ls=":")
    axC.axvspan(100, 150, color=tint(col_ub, 0.10), zorder=0, label="P300 Peak Crosses 500-ms Patch Seam")
    for d_s, lbl, col, mk, ls, lw in shift_series:
        ym = np.asarray(d_s["cross_40sub_auroc_mean_curve"], dtype=np.float64)
        ys = np.asarray(d_s["cross_40sub_auroc_sem_curve"], dtype=np.float64)
        axC.errorbar(sh_ms, ym, yerr=ys, marker=mk, linestyle=ls, color=col, linewidth=lw, markersize=5.2, capsize=2.0, label=lbl)
    axC.set_xticks(sh_ms)
    axC.set_xlabel("Real-EEG Pre-Stimulus Onset Shift (+Δt Milliseconds)")
    axC.set_ylabel("Zero-Shot Cross-Participant P3 AUROC (N = 40)")
    axC.set_xlim(-10, 260)
    axC.set_ylim(0.45, 0.87)
    axC.grid(True, alpha=0.20, linewidth=0.6)
    axC.legend(loc="lower left", ncol=1, fontsize=5.9)
    axC.set_title("Sub-Patch Stride Rescues 500-ms Seam-Crossing Generalization", loc="left", pad=6)

    # Panel D: Causal Resolution of 500-ms Seam Pinning — On-Grid & Off-Grid Sub-Patch Latency Tracking!
    axD = axes[1, 1]
    _panel(axD, "D")
    t_p3 = e2_p3["universal_brain_shift_and_attribution"]["temporal_attribution_latency_tracking"]
    t_n170 = e2_n170["universal_brain_shift_and_attribution"]["temporal_attribution_latency_tracking"]
    c1_off = j10["control1_offgrid_substride_shifts"]
    sh_off = np.asarray(c1_off["P3"]["shifts_ms"], dtype=np.float64)

    axD.plot(sh_ms, sh_ms, color="#444444", linestyle="--", linewidth=1.2, label="Ideal 1:1 Linear Latency Tracking")

    lat_series = [
        (sh_off, c1_off["P3"]["offgrid_unwindowed_com_tracking"], "P300 Off-Grid (+25..225 ms): 50-ms Stride COM", col_ica, "D", "--", 1.9, "#FFFFFF"),
        (sh_ms, t_p3["sliding_50ms_unwindowed_500ms_token_com"], "P300 On-Grid (+0..250 ms): 50-ms Stride COM", col_ica, "o", "-", 2.0, col_ica),
        (sh_off, c1_off["N170"]["offgrid_cosine_com_tracking"], "N170* Off-Grid (+25..225 ms; 32/40 UB-seen)", col_purple, "^", "--", 1.8, "#FFFFFF"),
        (sh_ms, t_n170["sliding_50ms_subpatch_cosine_token_com"], "N170* On-Grid (+0..250 ms; 32/40 UB-seen)", col_purple, "s", "-.", 1.7, col_purple),
        (sh_ms, t_p3["native_500ms_input_gradient_window_com"], "P300 Native 500-ms Gradient COM", col_ub, "o", ":", 1.9, col_ub),
        (sh_ms, t_n170["native_500ms_input_gradient_window_com"], "N170* Native 500-ms Grad. COM (32/40 UB-seen)", MODELS["eog_confound"].color, "D", ":", 1.8, MODELS["eog_confound"].color),
    ]
    for xs_arr, td, lbl, col, mk, ls, lw, mfc in lat_series:
        cm = np.asarray(td["com_mean_ms"], dtype=np.float64)
        cs = np.asarray(td["com_sem_ms"], dtype=np.float64)
        d_cm = cm - cm[0]
        axD.errorbar(
            xs_arr, d_cm, yerr=cs, marker=mk, linestyle=ls, color=col, markerfacecolor=mfc,
            markeredgewidth=1.2, linewidth=lw, markersize=4.8, capsize=2.0, label=lbl,
        )

    axD.set_xticks([0, 25, 50, 75, 100, 125, 150, 175, 200, 225, 250])
    axD.set_xticklabels(["0", "25", "50", "75", "100", "125", "150", "175", "200", "225", "250"], fontsize=6.8)
    axD.set_xlabel("True Real-EEG Neural Latency Shift (+Δt Milliseconds: On-Grid & Off-Grid)")
    axD.set_ylabel("Tracked Attribution Latency Shift (Δms ± SEM)")
    axD.set_xlim(-10, 260)
    axD.set_ylim(-18, 265)
    axD.grid(True, alpha=0.20, linewidth=0.6)
    axD.legend(loc="upper left", ncol=1, fontsize=5.6)
    axD.set_title("On-Grid & Off-Grid Sub-Patch Stride Resolves 500-ms Seam Blindness", loc="left", pad=6)

    _save(fig, "figF8_stage4c_filter_vs_pattern_and_invertibility")


# ---------------------------------------------------------------------------
# FIGURE F9 (Custom Cohort Integration Slot — Zero Simulated Data + Full Live Rendering!)
# ---------------------------------------------------------------------------

def make_figF9_custom_cohort_integration() -> None:
    cust = _load(REVAMP_RES / "custom_cohort_results.json")
    fig, axes = plt.subplots(2, 2, figsize=(14.2, 7.2), constrained_layout=True)

    if cust["status"] == "pending_data":
        pending_configs = [
            (
                axes[0, 0], "A", "Grand-Average Waveform and Scalp Topography",
                "Time Relative to Stimulus Onset (Milliseconds)", "Electrode Potential (Microvolts)",
                (-200, 800), (-8, 12), [-200, 0, 200, 400, 500, 600, 800], None,
            ),
            (
                axes[0, 1], "B", "Participant-Level Classical Versus Foundation Slopegraphs",
                "Evaluation Regime (Within and Cross-Participant)", "Single-Trial Area Under Curve",
                (-0.6, 3.6), (0.45, 1.0), [0, 1, 2, 3],
                ["Within:\nRec. xDAWN", "Within:\nUniversal-Brain", "Cross:\nLinear+PSD", "Cross:\nUniversal-Brain"],
            ),
            (
                axes[1, 0], "C", "Symmetric Ocular Regression and Surface Laplacian Audit",
                "Artifact-Cleaning Stage (Uncleaned Versus Cleaned)", "Cross-Participant Area Under Curve",
                (-0.6, 3.6), (0.45, 1.0), [0, 1, 2, 3],
                ["Uncleaned:\nRec. xDAWN", "EOG / CSD:\nRec. xDAWN", "Uncleaned:\nUniversal-Brain", "EOG / CSD:\nUniversal-Brain"],
            ),
            (
                axes[1, 1], "D", "Calibration Sample Efficiency and Mechanistic Controls",
                "Calibration Trials per Participant (Log Scale)", "Area Under Curve / Reliability",
                (8, 180), (0.45, 1.0), [10, 20, 40, 80, 160], ["10", "20", "40", "80", "160"],
            ),
        ]
        for ax, ltr, ttl, xl, yl, xlim, ylim, xticks, xticklabels in pending_configs:
            for sp in ("bottom", "left"):
                ax.spines[sp].set_color(CONCEPT_COLORS["placeholder_border"])
                ax.spines[sp].set_linestyle("--")
            if ltr == "D":
                ax.set_xscale("log", base=2)
            ax.set_xlim(*xlim)
            ax.set_ylim(*ylim)
            ax.set_xticks(xticks)
            if xticklabels is not None:
                ax.set_xticklabels(xticklabels, fontsize=7.1)
            ax.set_xlabel(xl)
            ax.set_ylabel(yl)
            ax.grid(True, linestyle=":", alpha=0.25)
            ax.set_title(f"{ttl} [Integration Slot]", loc="left", pad=6, color="#5A3E00")
            ax.text(
                0.5, 0.5,
                "AWAITING PRIMARY AUTHOR RECORDINGS\n"
                "(Drop .set / .fif / .vhdr / .edf / .npz into data/custom_cohort/)\n"
                "ZERO SIMULATED OR SYNTHETIC DATA PLOTTED",
                transform=ax.transAxes, ha="center", va="center",
                fontsize=8.5, fontweight="bold", color="#8A5200", alpha=0.85,
            )
            _panel(ax, ltr)
    else:
        s1 = cust["stage1_decoding"]
        s2_c = cust["stage2_neurophysiology_and_cleaning"]
        s3_c = cust["stage3_mechanistic_controls"]

        ax_a = axes[0, 0]
        sig_p = Path(s2_c["signals_npz_path"]) if s2_c.get("signals_npz_path") else (REVAMP_RES / "custom_cohort_signals.npz")
        if sig_p.exists():
            sig = np.load(sig_p, allow_pickle=True)
            t_ms = sig["times_ms"]
            erp_ch = str(sig["erp_channel"])
            for m_v, s_v, col, ls, lbl in [
                (sig["std_mean"], sig["std_sem"], CONCEPT_COLORS["standard"], "--", "Standard"),
                (sig["target_mean"], sig["target_sem"], CONCEPT_COLORS["target"], "-", "Target"),
                (sig["diff_mean"], sig["diff_sem"], CONCEPT_COLORS["difference"], "-", "Difference"),
            ]:
                ax_a.plot(t_ms, m_v, color=col, ls=ls, lw=1.7, label=lbl)
                ax_a.fill_between(t_ms, m_v - s_v, m_v + s_v, color=col, alpha=0.18)
            ax_a.axhline(0.0, color="#444444", lw=0.7)
            ax_a.axvline(0.0, color="#222222", lw=0.85)
            ax_a.set_xlim(float(t_ms[0]), float(t_ms[-1]))
            ax_a.set_xlabel("Time Relative to Stimulus Onset (Milliseconds)")
            ax_a.set_ylabel(f"Potential at {erp_ch} (μV)")
            ax_a.legend(loc="upper left", ncol=3, fontsize=6.3)
            chs_c = [str(c) for c in sig["ch_names"]]
            if len(chs_c) >= 4:
                ax_ins = ax_a.inset_axes([0.70, 0.50, 0.28, 0.46])
                info_c = _make_mne_info(chs_c)
                tp_c = sig["topo_mean"]
                vm_c = max(float(np.abs(tp_c).max()), 1e-6)
                mne.viz.plot_topomap(tp_c, info_c, axes=ax_ins, show=False, cmap="RdBu_r", vlim=(-vm_c, vm_c), contours=3, sensors=True)
        ax_a.set_title(f"Grand-Average Waveform and Topography (N = {cust['n_subjects']})", loc="left", pad=6)
        _panel(ax_a, "A")

        ax_b = axes[0, 1]
        ps_map = s1.get("per_subject_auroc", {})
        c_b = [0.0, 1.5]
        dx = 0.28
        if ps_map.get("recentered_xdawn_within") and ps_map.get("universal_brain_within"):
            _draw_slope_pair(ax_b, c_b[0] - dx, c_b[0] + dx, ps_map["recentered_xdawn_within"], ps_map["universal_brain_within"], MODELS["recentered_xdawn"], MODELS["universal_brain"])
        if ps_map.get("matched_linear_psd_cross") and ps_map.get("universal_brain_cross"):
            _draw_slope_pair(ax_b, c_b[1] - dx, c_b[1] + dx, ps_map["matched_linear_psd_cross"], ps_map["universal_brain_cross"], MODELS["matched_linear_psd"], MODELS["universal_brain"])
        ax_b.axvline(0.75, color="#666666", ls="--", lw=0.85, alpha=0.7)
        ax_b.axhline(0.50, color="#666666", ls=":", lw=0.85)
        ax_b.set_xticks(c_b)
        ax_b.set_xticklabels(["Within-Participant\n(xDAWN vs. UB)", "Cross-Participant\n(Linear+PSD vs. UB)"])
        ax_b.set_ylim(0.45, 1.05)
        ax_b.set_ylabel("Single-Trial Area Under Curve")
        ax_b.set_title("Participant-Level Classical Versus Foundation Slopegraphs", loc="left", pad=6)
        _panel(ax_b, "B")

        ax_c = axes[1, 0]
        cln_ps = s2_c.get("cleaned_per_subject_auroc", {})
        c_c = [0.0, 1.5]
        if ps_map.get("recentered_xdawn_cross") and cln_ps.get("recentered_xdawn_cross"):
            _draw_slope_pair(ax_c, c_c[0] - dx, c_c[0] + dx, ps_map["recentered_xdawn_cross"], cln_ps["recentered_xdawn_cross"], MODELS["recentered_xdawn"], MODELS["recentered_xdawn"])
        if ps_map.get("universal_brain_cross") and cln_ps.get("universal_brain_cross"):
            _draw_slope_pair(ax_c, c_c[1] - dx, c_c[1] + dx, ps_map["universal_brain_cross"], cln_ps["universal_brain_cross"], MODELS["universal_brain"], MODELS["universal_brain"])
        ax_c.axvline(0.75, color="#666666", ls="--", lw=0.85, alpha=0.7)
        ax_c.axhline(0.50, color="#666666", ls=":", lw=0.85)
        ax_c.set_xticks(c_c)
        ax_c.set_xticklabels(["Recentered xDAWN\n(Uncleaned → Cleaned)", "Universal-Brain\n(Uncleaned → Cleaned)"])
        ax_c.set_ylim(0.45, 1.05)
        ax_c.set_ylabel("Cross-Participant Area Under Curve")
        ax_c.set_title(f"Symmetric Artifact Audit ({s2_c.get('cleaning_mode', 'EOG / CSD')})", loc="left", pad=6)
        _panel(ax_c, "C")

        ax_d = axes[1, 1]
        wk = s1.get("within_k_curves", {})
        for skey, wkey in [("universal_brain", "universal_brain"), ("matched_linear_psd", "matched_linear_psd")]:
            cd = wk.get(wkey, {})
            if cd:
                ks = sorted(int(k) for k in cd)
                st = MODELS[skey]
                ax_d.errorbar(ks, [cd[str(k)]["auroc_mean"] for k in ks], yerr=[cd[str(k)]["auroc_sem"] for k in ks], marker=st.marker, ls=st.linestyle, color=st.color, lw=1.9, capsize=2.0, label=st.full_name)
        if s3_c.get("ub_random_init_cross") is not None:
            ax_d.axhline(s3_c["ub_random_init_cross"], color=MODELS["universal_brain"].color, ls="--", lw=1.1, label="UB 3-Seed Random-Init Cross")
        if s3_c.get("ub_phase_scrambled_cross") is not None:
            ax_d.axhline(s3_c["ub_phase_scrambled_cross"], color=MODELS["universal_brain"].color, ls=":", lw=1.1, label="UB Phase-Scrambled Cross")
        if s2_c.get("split_half_rsb_ub_cross") is not None:
            ax_d.axhline(s2_c["split_half_rsb_ub_cross"], color="#008B74", ls="-.", lw=1.2, label=rf"UB Cross Split-Half $r_{{\mathrm{{SB}}}} = {s2_c['split_half_rsb_ub_cross']:.3f}$")
        ax_d.set_xscale("log", base=2)
        ax_d.set_xticks([10, 20, 40, 80, 160])
        ax_d.set_xticklabels(["10", "20", "40", "80", "160"])
        ax_d.set_ylim(0.45, 1.02)
        ax_d.set_xlabel("Calibration Trials per Participant")
        ax_d.set_ylabel("Area Under Curve / Reliability")
        ax_d.legend(loc="lower right", fontsize=6.1)
        ax_d.set_title("Calibration Efficiency, Reliability, and Mechanistic Controls", loc="left", pad=6)
        _panel(ax_d, "D")

    _save(fig, "figF9_custom_cohort_integration")


# ---------------------------------------------------------------------------
# FIGURE F10 (Operational Decision Flowchart — Modern Visual Replacement for Table 5)
# ---------------------------------------------------------------------------

def make_figF10_operational_decision_flowchart() -> None:
    """Modern, planar, zero-crossing operational decision flowchart transforming Table 5
    into an interactive-feeling diagnostic tree with an aligned log-scale compute bar chart.

    Every wall-clock compute measurement is read live from results/round2_task14_wallclock_timing.json
    and results/round2_task10_adapt_and_labram.json (multi-core CPU & 1x NVIDIA L40S GPU).
    Zero simulated data; strict 1-to-1 palette/marker continuity with style_registry.py.
    """
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, PathPatch, Rectangle
    from matplotlib.path import Path as MplPath

    wc = _load(RESULTS / "round2_task14_wallclock_timing.json")["wallclock_timing_audit_p3_mmn"]
    t10 = _load(RESULTS / "round2_task10_adapt_and_labram.json")["warmup_guarded_two_phase_adaptation"]
    cust = _load(REVAMP_RES / "custom_cohort_results.json")

    t_mvpa_p3 = float(wc["P3"]["Canonical_MVPA_CPU"]["total_s"])
    t_rxd_p3 = float(wc["P3"]["Recentered_xDAWN_Riemann"]["total_s"])
    t_ub_fwd = float(wc["P3"]["FM_ub_base"]["forward_s"])
    t_ub_tot = float(wc["P3"]["FM_ub_base"]["total_s"])
    t_mmn_min = float(wc["MMN"]["Canonical_MVPA_CPU"]["total_s"])
    t_mmn_max = float(wc["MMN"]["Recentered_xDAWN_Riemann"]["total_s"])
    t_stride_lo = 7.0 * t_ub_fwd
    t_stride_hi = 13.0 * t_ub_fwd

    adapt_s = [
        float(v["elapsed_s"])
        for task_d in t10.values()
        for cond_d in task_d.values()
        for v in cond_d.values()
        if isinstance(v, dict) and "elapsed_s" in v
    ]
    t_adapt_lo = min(adapt_s)
    t_adapt_hi = max(adapt_s)

    # Palette constants anchored strictly to style_registry.py
    c_start = "#1E293B"
    c_slate = "#334155"
    c_muted = "#64748B"
    c_border = "#CBD5E1"
    c_card_bg = "#F8FAFC"
    c_line = "#94A3B8"
    c_mvpa = MODELS["canonical_mvpa"].color       # #4A90D9
    c_rxd = MODELS["recentered_xdawn"].color      # #008B74
    c_fbr = MODELS["recentered_fb_riemann"].color # #006D5B
    c_eeg = MODELS["eegnet"].color                # #2B9EB3
    c_ub = MODELS["universal_brain"].color        # #D55E00
    c_cbft = MODELS["cbramod_ft"].color           # #A6265C
    c_amber = CONCEPT_COLORS["placeholder_border"] # #B86B00
    c_gold = "#E09100"

    fig = plt.figure(figsize=(14.6, 9.0), facecolor="#FFFFFF")
    # Main canvas for the planar decision tree & aligned columns [x in 0..100, y in 0..100]
    ax = fig.add_axes([0.008, 0.015, 0.984, 0.970])
    ax.set_xlim(0.0, 100.0)
    ax.set_ylim(0.0, 100.0)
    ax.axis("off")

    # ---- Helper drawing primitives (clean editorial card style, zero floating plot boxes) ----
    def _card(
        x: float, y: float, w: float, h: float, *,
        fc: str = "#FFFFFF", ec: str = c_border, lw: float = 0.85,
        ls: str = "-", r: float = 0.75, accent: str | None = None,
        accent_w: float = 0.52, zorder: int = 3,
    ) -> None:
        box = FancyBboxPatch(
            (x, y), w, h,
            boxstyle=f"round,pad=0,rounding_size={r}",
            facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder,
        )
        ax.add_patch(box)
        if accent is not None:
            stripe = FancyBboxPatch(
                (x + 0.05, y + 0.08), accent_w, h - 0.16,
                boxstyle=f"round,pad=0,rounding_size={min(0.28, accent_w * 0.45)}",
                facecolor=accent, edgecolor="none", zorder=zorder + 1,
            )
            ax.add_patch(stripe)

    def _ortho_path(
        pts: list[tuple[float, float]], *,
        color: str = c_line, lw: float = 1.15, ls: str = "-",
        rad: float = 0.75, arrow: bool = True, zorder: int = 2,
    ) -> None:
        if len(pts) == 2:
            if arrow:
                ax.add_patch(FancyArrowPatch(
                    pts[0], pts[1], arrowstyle="-|>,head_length=3.6,head_width=2.2",
                    color=color, linewidth=lw, linestyle=ls, mutation_scale=1.0,
                    shrinkA=0.0, shrinkB=0.0, zorder=zorder,
                ))
            else:
                ax.plot([pts[0][0], pts[1][0]], [pts[0][1], pts[1][1]], color=color, lw=lw, ls=ls, zorder=zorder)
            return

        verts = [pts[0]]
        codes = [MplPath.MOVETO]
        for i in range(1, len(pts) - 1):
            p_prev, p_cur, p_next = np.array(pts[i - 1]), np.array(pts[i]), np.array(pts[i + 1])
            v1 = p_cur - p_prev
            v2 = p_next - p_cur
            l1, l2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
            rc = min(rad, 0.42 * l1, 0.42 * l2)
            if rc > 1e-3:
                a = p_cur - (v1 / l1) * rc
                b = p_cur + (v2 / l2) * rc
                verts.extend([(a[0], a[1]), (p_cur[0], p_cur[1]), (b[0], b[1])])
                codes.extend([MplPath.LINETO, MplPath.CURVE3, MplPath.CURVE3])
            else:
                verts.append((p_cur[0], p_cur[1]))
                codes.append(MplPath.LINETO)
        verts.append(pts[-1])
        codes.append(MplPath.LINETO)
        ax.add_patch(PathPatch(
            MplPath(verts, codes), facecolor="none", edgecolor=color,
            linewidth=lw, linestyle=ls, capstyle="round", joinstyle="round", zorder=zorder,
        ))
        if arrow:
            p_prev, p_end = pts[-2], pts[-1]
            # Tiny crisp arrow tip at the exact end segment
            ax.add_patch(FancyArrowPatch(
                (p_end[0] - 0.55 * (1.0 if p_end[0] > p_prev[0] else (-1.0 if p_end[0] < p_prev[0] else 0.0)),
                 p_end[1] - 0.55 * (1.0 if p_end[1] > p_prev[1] else (-1.0 if p_end[1] < p_prev[1] else 0.0))),
                p_end,
                arrowstyle="-|>,head_length=3.6,head_width=2.2",
                color=color, linewidth=lw, mutation_scale=1.0,
                shrinkA=0.0, shrinkB=0.0, zorder=zorder,
            ))

    # ---- Subtle Header Strip ----
    ax.text(
        1.2, 96.4,
        "Operational Decision Guide: Choosing the Right EEG Pipeline",
        fontsize=14.2, fontweight="bold", color=c_start, va="center", ha="left",
    )
    ax.text(
        1.2, 93.3,
        "Evidence-based routing across validated classical leaders, frozen & sub-patch-strided foundation models, and two-phase fine-tuning",
        fontsize=8.3, color=c_muted, va="center", ha="left",
    )
    ax.plot([1.2, 98.8], [91.3, 91.3], color="#E2E8F0", lw=1.0)

    # Column zone headers (clean uppercase editorial labels)
    zone_headers = [
        (8.0,  "1 · START & PRE-FLIGHT"),
        (23.8, "2 · PRIMARY GOAL"),
        (37.5, "3 · PARADIGM / REGIME"),
        (55.4, "4 · RECOMMENDED PIPELINE"),
        (75.5, "5 · MANDATORY CONTROLS"),
        (92.2, "6 · MEASURED COMPUTE (LOG SCALE)"),
    ]
    for zx, zlbl in zone_headers:
        ax.text(zx, 89.8, zlbl, fontsize=6.55, fontweight="bold", color=c_muted, ha="center", va="center")

    # Row vertical centers (9 rows shifted slightly upward so ax_bar ticks never crowd bottom key strip)
    ys = [82.8, 74.0, 65.2, 56.4, 47.6, 38.8, 30.0, 21.2, 10.6]
    y_hub_b = ys[4] + (ys[3] - ys[4]) * 0.5  # exact center of Rows 1..6 = 52.0
    rh = 6.7
    r_half = rh / 2.0

    # Faint alternating horizontal guide bands behind columns 4..6 only for effortless eye-tracking
    for ri, yr in enumerate(ys):
        if ri == 8:
            ax.add_patch(Rectangle((44.9, yr - r_half - 0.55), 54.0, rh + 1.1, facecolor="#FFFDF7", edgecolor="none", zorder=0))
        elif ri % 2 == 1:
            ax.add_patch(Rectangle((44.9, yr - r_half - 0.42), 54.0, rh + 0.84, facecolor="#F8FAFC", edgecolor="none", zorder=0))

    # Whisper-thin dashed separator above Custom Cohort onboarding track
    ax.plot([1.2, 98.8], [15.85, 15.85], color="#D6B07A", lw=0.85, ls="--", alpha=0.85, zorder=1)

    # ---- Zone 1: Start Node & Mandatory Pre-Flight Gate (centered cleanly on Hub B y=52.0!) ----
    x_s, w_s = 1.2, 13.6
    _card(x_s, 65.2, w_s, 10.6, fc=c_start, ec=c_start, lw=0.0, r=1.1, zorder=4)
    ax.text(x_s + w_s / 2, 72.1, "NEW HUMAN", fontsize=8.0, fontweight="bold", color="#FFFFFF", ha="center", va="center", zorder=5)
    ax.text(x_s + w_s / 2, 69.6, "EEG STUDY", fontsize=8.0, fontweight="bold", color="#FFFFFF", ha="center", va="center", zorder=5)
    ax.text(x_s + w_s / 2, 67.1, "Any montage or amp", fontsize=6.4, color="#CBD5E1", ha="center", va="center", zorder=5)

    # Arrow Start -> Pre-Flight
    _ortho_path([(x_s + w_s / 2, 65.2), (x_s + w_s / 2, 60.5)], color=c_slate, lw=1.35, arrow=True)

    # Pre-Flight Guard Rail card (centered at y = y_hub_b = 52.0 for straight horizontal spine!)
    pf_h = 17.0
    pf_y0 = y_hub_b - pf_h / 2.0
    _card(x_s, pf_y0, w_s, pf_h, fc="#F1F5F9", ec="#94A3B8", lw=0.9, r=0.85, accent=c_rxd, accent_w=0.48, zorder=4)
    ax.text(x_s + 1.15, pf_y0 + 14.4, "Universal Pre-Flight", fontsize=7.4, fontweight="bold", color=c_start, ha="left", va="center", zorder=5)
    ax.text(x_s + 1.15, pf_y0 + 12.0, "Required for every path", fontsize=5.8, style="italic", color=c_muted, ha="left", va="center", zorder=5)
    pf_items = [
        "• Explicit ref. (CAR / polarity)",
        "• Railed-sensor spline (>500 µV)",
        "• Bipolar HEOG / VEOG audit",
        "• Leakage-free participant folds",
        "• Match preprocessing & passband",
    ]
    for pi, ptxt in enumerate(pf_items):
        ax.text(x_s + 1.05, pf_y0 + 9.3 - pi * 2.0, ptxt, fontsize=5.9, color=c_slate, ha="left", va="center", zorder=5)

    # Subtle editorial note under Pre-Flight (no box)
    ax.text(
        x_s + w_s / 2, 35.8,
        "Key Empirical Principle\nNo single encoder wins\nevery EEG regime:\nroute by construct, signal\nduration, and calibration N.",
        fontsize=6.05, color=c_muted, ha="center", va="center", linespacing=1.44, style="italic",
    )

    # ---- Zone 2: Level 1 Primary Goal Hubs (4 clean nodes, planar zero-crossing routing!) ----
    x_g1, w_g1 = 17.9, 11.7
    hubs = [
        ("A", ys[0],   7.2, "#EFF6FF", c_mvpa,   "Pure Construct\nSpecificity",   "Individual diffs. (P3b)"),
        ("B", y_hub_b, 11.2, "#F1F5F9", c_slate, "Event-Related\nDecoding &\nLatency", "Active, passive, transfer"),
        ("C", ys[7],   7.2, "#FDF2F7", c_cbft,   "Lateralized or\nRadial CSD",    "N2pc / motor imagery"),
        ("D", ys[8],   6.3, "#FFF9EE", c_amber,  "Onboard New\nLab Cohort",      "data/custom_cohort/"),
    ]

    x_trunk1 = 16.35
    y_pf_out = y_hub_b  # dead-straight horizontal spine into Hub B!
    for hid, hy, hh, hfc, hec, htitle, hsub in hubs:
        is_dash = (hid == "D")
        _card(x_g1, hy - hh / 2, w_g1, hh, fc=hfc, ec=hec, lw=1.15 if hid != "B" else 1.25, ls=("--" if is_dash else "-"), r=0.85, zorder=4)
        if hid == "B":
            ax.text(x_g1 + w_g1 / 2, hy + 1.45, htitle, fontsize=7.0, fontweight="bold", color=c_start, ha="center", va="center", linespacing=1.18, zorder=5)
            ax.text(x_g1 + w_g1 / 2, hy - 3.65, hsub, fontsize=5.75, color=c_muted, ha="center", va="center", zorder=5)
        else:
            ax.text(x_g1 + w_g1 / 2, hy + 1.05, htitle, fontsize=6.9, fontweight="bold", color=c_start, ha="center", va="center", linespacing=1.18, zorder=5)
            ax.text(x_g1 + w_g1 / 2, hy - 2.15, hsub, fontsize=5.65, color=c_muted, ha="center", va="center", zorder=5)
        if abs(hy - y_pf_out) < 1e-6:
            _ortho_path([(x_s + w_s, y_pf_out), (x_g1, hy)], color=hec, lw=1.25, arrow=True)
        else:
            _ortho_path(
                [(x_s + w_s, y_pf_out), (x_trunk1, y_pf_out), (x_trunk1, hy), (x_g1, hy)],
                color=(c_amber if is_dash else hec), lw=1.15, ls=("--" if is_dash else "-"), rad=0.8, arrow=True,
            )

    # ---- Zone 3: Level 2 Paradigm & Data-Regime Gates (Rows 1..6 branch cleanly from Hub B!) ----
    x_g2, w_g2 = 31.8, 11.4
    x_trunk2 = 30.7

    # Subtle vertical bracket framing Active Sustained ERP group (Rows 3, 4, 5)
    ax.add_patch(FancyBboxPatch(
        (x_g2 - 0.35, ys[5] - 3.15), w_g2 + 0.70, (ys[3] - ys[5]) + 6.3,
        boxstyle="round,pad=0,rounding_size=0.65",
        facecolor="#FFF7F1", edgecolor=tint(c_ub, 0.36), linewidth=0.75, linestyle="-", zorder=1,
    ))
    ax.text(x_g2 + w_g2 / 2, ys[3] + 3.45, "ACTIVE SUSTAINED ERP", fontsize=5.15, fontweight="bold", color=c_ub, ha="center", va="bottom", zorder=2)

    g2_specs = [
        (1, c_rxd, "#F0FAF8", "Within-Subject ERP",      "K ≥ 100 trials / person"),
        (2, c_eeg, "#F0F9FB", "Passive Transient",       "e.g., MMN, zero response"),
        (3, c_ub,  "#FFFFFF", "Ultra-Brief Calibration", "K ≤ 20 trials or N ≤ 8"),
        (4, c_ub,  "#FFFFFF", "Cross-Sub. Group Power",  "Active oddball / biomarker"),
        (5, c_ub,  "#FFFFFF", "New Montage or Amp",      "Disjoint / cross-hardware"),
        (6, c_gold,"#FFFBF0", "Jittered Onset / Time",   "Single-trial latency (N170/P3)"),
    ]
    for ri, gc_col, gfc, gtitle, gsub in g2_specs:
        yr = ys[ri]
        gh = 5.4
        _card(x_g2, yr - gh / 2, w_g2, gh, fc=gfc, ec=gc_col, lw=0.95, r=0.70, accent=gc_col, accent_w=0.38, zorder=4)
        ax.text(x_g2 + 0.90, yr + 0.95, gtitle, fontsize=6.45, fontweight="bold", color=c_start, ha="left", va="center", zorder=5)
        ax.text(x_g2 + 0.90, yr - 1.15, gsub, fontsize=5.65, color=c_muted, ha="left", va="center", zorder=5)
        _ortho_path(
            [(x_g1 + w_g1, y_hub_b), (x_trunk2, y_hub_b), (x_trunk2, yr), (x_g2, yr)],
            color=gc_col, lw=1.05, rad=0.65, arrow=True,
        )

    # ---- Zone 4: Recommended Pipeline Outcome Cards (All 9 Regimes, matching style_registry glyphs!) ----
    x_p, w_p = 45.4, 20.1
    pipeline_rows = [
        (0, c_mvpa, "#FFFFFF", False, [("canonical_mvpa", 0.0)],
         "Canonical MVPA (0.1–30 Hz)",
         "Fixed cross-subject hyperplane (never per-sub. C)"),
        (1, c_rxd,  "#FFFFFF", False, [("recentered_xdawn", 0.0), ("canonical_mvpa", 1.55)],
         "Recentered xDAWN or MVPA",
         "Baseline-corr. 0.1–30 Hz · EOG-regressed"),
        (2, c_eeg,  "#FFFFFF", False, [("eegnet", 0.0), ("recentered_xdawn", 1.55)],
         "EEGNet or Recentered xDAWN",
         "0.1–30 Hz zero-pretraining domain leaders"),
        (3, c_ub,   "#FFFFFF", False, [("universal_brain", 0.0)],
         "Universal-Brain (Frozen)",
         "EOG-reg. · Closed-form L2 logistic (beats SGD)"),
        (4, c_ub,   "#FFFFFF", False, [("universal_brain", 0.0)],
         "Universal-Brain (Frozen)",
         "EOG-reg. · L2 logistic spatiotemporal probe"),
        (5, c_ub,   "#FFFFFF", False, [("universal_brain", 0.0)],
         "CAR + Universal-Brain",
         "MNI-region readout · Zero interpolation"),
        (6, c_ub,   "#FFFFFF", False, [("universal_brain", 0.0)],
         "Universal-Brain + Sub-Patch Stride",
         "50–100 ms sliding window · Zero retraining"),
        (7, c_cbft, "#FFFFFF", False, [("universal_brain", 0.0), ("recentered_fb_riemann", 1.45), ("cbramod_ft", 2.90)],
         "100-ms UB · FB-Riemann · CBraMod",
         "EOG-reg. / CSD (skip attn-only LUNA CSD)"),
        (8, c_amber,"#FFFBF2", True,  [],
         "Automated Funnel Adapter",
         "03_custom_dataset_pipeline.py · Zero-sim slot"),
    ]

    for ri, acol, cfc, is_d, mspecs, ptitle, psub in pipeline_rows:
        yr = ys[ri]
        ch = 5.85
        _card(x_p, yr - ch / 2, w_p, ch, fc=cfc, ec=(c_amber if is_d else tint(acol, 0.55)),
              lw=1.05 if not is_d else 1.15, ls=("--" if is_d else "-"), r=0.70, accent=acol, accent_w=0.46, zorder=4)

        gx_start = x_p + 1.55
        if mspecs:
            for mk_key, dx in mspecs:
                st = MODELS[mk_key]
                ax.scatter(
                    [gx_start + dx], [yr + 1.05], marker=st.marker, s=34,
                    color=st.color, edgecolor="#222222", linewidth=0.60, zorder=6,
                )
            if ri == 6:
                ax.scatter(
                    [gx_start], [yr + 1.05], marker="o", s=74,
                    facecolor="none", edgecolor=c_gold, linewidth=1.25, zorder=5,
                )
            text_x = gx_start + mspecs[-1][1] + 1.25
        else:
            ax.scatter(
                [gx_start], [yr + 1.05], marker="D", s=34,
                facecolor="#FFF3DC", edgecolor=c_amber, linewidth=1.15, zorder=6,
            )
            text_x = gx_start + 1.25

        ax.text(text_x, yr + 1.05, ptitle, fontsize=6.55, fontweight="bold", color=c_start, ha="left", va="center", zorder=5)
        ax.text(x_p + 1.10, yr - 1.20, psub, fontsize=5.60, color="#475569", ha="left", va="center", zorder=5)

        if ri in (0, 7, 8):
            _ortho_path([(x_g1 + w_g1, yr), (x_p, yr)], color=acol, lw=1.15, ls=("--" if is_d else "-"), arrow=True)
        else:
            _ortho_path([(x_g2 + w_g2, yr), (x_p, yr)], color=acol, lw=1.15, arrow=True)

    # ---- Zone 5: Mandatory Methodological Controls ----
    x_c, w_c = 66.8, 17.4
    controls_rows = [
        ("Cleaned-Pz partial r · Disattenuation",  "Williams–Steiger specificity test"),
        ("Bipolar HEOG / VEOG audit",              "Railed-sensor spline check"),
        ("Truncate ≤500 ms (pre-next tone)",       "Heavy-shrinkage Ridge only ties EEGNet"),
        ("Crossover curve vs. xDAWN",              "Prefer closed-form L2 over SGD head"),
        ("Matched Linear+PSD baseline",            "1:1 RT match · Shifted pre-resp."),
        ("Reference-polarity CAR check",           "vs. 3D spherical-spline baseline"),
        ("COM slope vs. 500-ms seam",              "Note LSE unshifted precision trade-off"),
        ("HEOG / frontal saccade audit",           "Symmetric cleaned baselines (EOG/CSD)"),
        ("Zero-sim · 3-seed norm rand-init",       "Phase-scramble · EOG / CSD check"),
    ]
    for ri, (c1, c2) in enumerate(controls_rows):
        yr = ys[ri]
        ch = 5.55
        is_d = (ri == 8)
        _card(x_c, yr - ch / 2, w_c, ch, fc=("#FFFBF2" if is_d else "#F8FAFC"),
              ec=("#DFBE86" if is_d else "#CBD5E1"), lw=0.75, ls=("--" if is_d else "-"), r=0.65, zorder=3)
        ax.text(x_c + 0.85, yr + 0.95, c1, fontsize=5.85, fontweight="bold", color="#334155", ha="left", va="center", zorder=4)
        ax.text(x_c + 0.85, yr - 1.10, c2, fontsize=5.60, color=c_muted, ha="left", va="center", zorder=4)
        ax.plot([x_p + w_p, x_c], [yr, yr], color="#CBD5E1", lw=0.95, ls=("--" if is_d else "-"), zorder=2)

    # ---- Zone 6: Real Embedded Logarithmic Wall-Clock Compute Bar Axis ----
    y_bar_lo = ys[8] - r_half - 0.55
    y_bar_hi = ys[0] + r_half + 0.45
    ax_pos = ax.get_position()
    fx0 = ax_pos.x0 + (85.6 / 100.0) * ax_pos.width
    fw = (13.1 / 100.0) * ax_pos.width
    fy0 = ax_pos.y0 + (y_bar_lo / 100.0) * ax_pos.height
    fh = ((y_bar_hi - y_bar_lo) / 100.0) * ax_pos.height

    ax_bar = fig.add_axes([fx0, fy0, fw, fh], facecolor="none")
    ax_bar.set_xscale("log")
    ax_bar.set_xlim(10.0, 5000.0)
    ax_bar.set_ylim(y_bar_lo, y_bar_hi)
    ax_bar.spines["top"].set_visible(False)
    ax_bar.spines["right"].set_visible(False)
    ax_bar.spines["left"].set_color("#CBD5E1")
    ax_bar.spines["left"].set_linewidth(0.8)
    ax_bar.spines["bottom"].set_color("#94A3B8")
    ax_bar.spines["bottom"].set_linewidth(0.85)
    ax_bar.set_yticks([])
    ax_bar.set_xticks([15, 60, 300, 1800])
    ax_bar.set_xticklabels(["15s", "1m", "5m", "30m"], fontsize=6.15, color=c_slate)
    ax_bar.tick_params(axis="x", which="major", length=3.0, pad=2.5, colors="#64748B")
    ax_bar.tick_params(axis="x", which="minor", length=0)
    ax_bar.grid(axis="x", which="major", color="#E2E8F0", lw=0.75, zorder=0)

    bar_h = 2.05
    compute_specs = [
        (0, t_mvpa_p3, None,          c_mvpa, f"{t_mvpa_p3:.0f} s (CPU)", "total"),
        (1, t_mvpa_p3, t_rxd_p3,      c_rxd,  f"{t_mvpa_p3:.0f}–{t_rxd_p3:.0f} s (CPU)", "range"),
        (2, t_mmn_min, t_mmn_max,     c_eeg,  f"{t_mmn_min:.0f}–{t_mmn_max:.0f} s (CPU/GPU)", "range"),
        (3, t_ub_fwd,  t_ub_tot,      c_ub,   f"{t_ub_fwd:.1f} s fwd · {t_ub_tot:.0f} s tot.", "fwd_total"),
        (4, t_ub_fwd,  t_ub_tot,      c_ub,   f"{t_ub_fwd:.1f} s fwd · {t_ub_tot:.0f} s tot.", "fwd_total"),
        (5, t_ub_fwd,  None,          c_ub,   f"{t_ub_fwd:.1f} s GPU fwd", "total"),
        (6, t_stride_lo, t_stride_hi, c_ub,   f"{t_stride_lo/60:.1f}–{t_stride_hi/60:.1f} min fwd (0 retrain)", "range"),
        (7, t_adapt_lo, t_adapt_hi,   c_cbft, f"{t_adapt_lo/60:.0f}–{t_adapt_hi/60:.0f} min (LP-FT GPU)", "range"),
    ]
    for ri, v0, v1, col, lbl, mode in compute_specs:
        yr = ys[ri]
        by = yr - 1.15
        if mode == "total":
            ax_bar.barh(by, v0 - 10.0, left=10.0, height=bar_h, color=col, edgecolor="none", alpha=0.92, zorder=3)
            ax_bar.plot([v0], [by], marker="o", ms=3.3, color=col, markeredgecolor="#FFFFFF", markeredgewidth=0.45, zorder=4)
        elif mode == "fwd_total":
            ax_bar.barh(by, v1 - 10.0, left=10.0, height=bar_h, color=tint(col, 0.24), edgecolor=col, linewidth=0.55, zorder=2)
            ax_bar.barh(by, v0 - 10.0, left=10.0, height=bar_h, color=col, edgecolor="none", alpha=0.96, zorder=3)
            ax_bar.plot([v1], [by], marker="|", ms=6.0, color=col, markeredgewidth=1.2, zorder=4)
        elif mode == "range":
            ax_bar.plot([10.0, v0], [by, by], color=tint(col, 0.22), lw=1.2, ls=":", zorder=2)
            ax_bar.barh(by, v1 - v0, left=v0, height=bar_h, color=tint(col, 0.78), edgecolor=col, linewidth=0.85, zorder=3)
            ax_bar.plot([v0, v1], [by, by], marker="o", ms=2.8, ls="none", color=col, markeredgecolor="#FFFFFF", markeredgewidth=0.35, zorder=4)
        ax_bar.text(11.4, by + 1.55, lbl, fontsize=5.45, fontweight="bold", color="#334155", va="bottom", ha="left", zorder=5)

    # Row 8 Custom Cohort onboarding badge (Rectangle — clean on log axes, zero fabricated runtime!)
    status_txt = "Live Verified" if cust["status"] == "live_verified" else "Automated Pipeline"
    status_col = c_rxd if cust["status"] == "live_verified" else c_amber
    status_bg = "#ECFDF5" if cust["status"] == "live_verified" else "#FFF3DC"
    ax_bar.add_patch(Rectangle(
        (13.0, ys[8] - 1.55), 3400.0, 3.1,
        facecolor=status_bg, edgecolor=status_col, linewidth=0.85, linestyle="--", zorder=3,
    ))
    ax_bar.text(215.0, ys[8], status_txt, fontsize=5.9, fontweight="bold", color=status_col, ha="center", va="center", zorder=4)

    for ri in range(9):
        ax.plot([x_c + w_c, 85.6], [ys[ri], ys[ri]], color="#E2E8F0", lw=0.75, zorder=1)

    # ---- Clean Bottom Editorial Key Strip (ample headroom below ax_bar ticks!) ----
    ax.plot([1.2, 98.8], [3.55, 3.55], color="#E2E8F0", lw=0.9)
    key_items = [
        (1.6,  c_rxd,   "o", "Classical CPU Leaders", False),
        (16.4, c_ub,    "o", "Frozen / Strided Universal-Brain", False),
        (36.2, c_cbft,  "o", "Two-Phase LP-FT / CSD Hybrid", False),
        (55.2, c_amber, "D", "Custom Cohort Slot (Zero-Sim)", True),
    ]
    for kx, kcol, kmk, klbl, kdash in key_items:
        ax.scatter([kx], [1.75], marker=kmk, s=26, color=("#FFF3DC" if kdash else kcol),
                   edgecolor=(kcol if kdash else "#222222"), linewidth=(1.0 if kdash else 0.5), zorder=5)
        ax.text(kx + 0.9, 1.75, klbl, fontsize=5.85, color=c_slate, va="center", ha="left")

    ax_bar_key_x = 71.2
    ax.add_patch(Rectangle((ax_bar_key_x, 1.35), 1.6, 0.80, facecolor=c_ub, edgecolor="none"))
    ax.text(ax_bar_key_x + 2.0, 1.75, "Fwd / total", fontsize=5.6, color=c_slate, va="center", ha="left")
    ax.add_patch(Rectangle((ax_bar_key_x + 8.1, 1.35), 1.6, 0.80, facecolor=tint(c_ub, 0.25), edgecolor=c_ub, lw=0.6))
    ax.text(ax_bar_key_x + 10.1, 1.75, "Total / range", fontsize=5.6, color=c_slate, va="center", ha="left")
    ax.text(98.8, 1.75, "CPU / 1× NVIDIA L40S", fontsize=5.55, color=c_muted, style="italic", va="center", ha="right")

    _save(fig, "figF10_operational_decision_flowchart")


def make_figS_denoise_noise_validation() -> None:
    """Supplementary Figure: Full N = 40 (800 pairs) Denoise vs. Noise causal patching validation."""
    j7 = _load(REVAMP_RES / "n40_5fold_whitebox_v1.json")
    ubp = j7["part3_ub_causal_patching_n40_800pairs"]
    blks = np.asarray(ubp["p3"]["blocks_1idx"], dtype=np.int64)

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.4), constrained_layout=True)
    specs = [
        (axes[0], "A", "p3", "P300 Oddball Causal Patching: Denoise vs. Noise (N = 40, 800 Pairs)", MODELS["matched_linear_psd"].color, MODELS["canonical_mvpa"].color),
        (axes[1], "B", "veog", "VEOG Blink Causal Patching: Denoise vs. Noise (N = 40, 800 Pairs)", "#E67E22", CONCEPT_COLORS["veog"]),
    ]
    for ax, plbl, key, ttl, c_mlp, c_att in specs:
        d = ubp[key]
        for mode, lbl_mode, ls in [("denoise", "Denoise", "-"), ("noise", "Noise", "--")]:
            for comp, lbl_c, col, mk in [("mlp", "MLP", c_mlp, "o"), ("attn", "Attn", c_att, "D")]:
                ym = np.asarray(d[f"{mode}_net_mean_pct"][comp], dtype=np.float64)
                yse = np.asarray(d[f"{mode}_net_sub_sem_pct"][comp], dtype=np.float64)
                ax.plot(blks, ym, marker=mk, linestyle=ls, color=col, linewidth=1.85, markersize=4.5, label=f"{lbl_c} ({lbl_mode} ± SEM)")
                ax.fill_between(blks, ym - yse, ym + yse, color=col, alpha=0.12)
        ax.axhline(0.0, color="#444444", linewidth=0.85)
        ax.set_xticks(blks)
        ax.set_xlabel("Universal-Brain Transformer Block (1–12)")
        ax.set_ylabel("Controlled Net Causal Effect (% of Gap ± SEM)")
        if key == "p3":
            ax.set_ylim(-5.2, 19.5)
        else:
            ax.set_ylim(-9.2, 21.5)
        ax.grid(axis="y", alpha=0.20, linewidth=0.6)
        ax.legend(loc="upper left", ncol=2, fontsize=6.4)
        ax.set_title(ttl, loc="left", pad=6)
        _panel(ax, plbl)
    _save(fig, "figS_denoise_noise_validation")


def make_figS_groupnorm_blink_scaling() -> None:
    """Supplementary Figure (ex-F7D): Compositional-closure gradient vs. post-GroupNorm 1/sigma scaling."""
    j7 = _load(REVAMP_RES / "n40_5fold_whitebox_v1.json")
    j10 = _load(REVAMP_RES / "adversarial_hardening_v1.json")
    r_dat = j7["part4_inverse_ica_sae_blink_and_subtraction_n40"]["state_dependent_nonstationarity_n40"]["blink_rois"]
    bg = j10["control4_blink_gain_decomposition_and_stat_crosschecks"]["blink_gain_decomposition_n40"]
    raw_pf = bg["raw_input_gradient_dlogit_dX"]
    post_pf = bg["post_groupnorm_scale_compensated_dlogit_dXhat"]

    col_mvpa = MODELS["canonical_mvpa"].color
    col_blink = MODELS["eog_confound"].color
    col_dark = "#22272E"
    col_gray = "#6E7781"

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.5), constrained_layout=True, gridspec_kw={"width_ratios": [1.35, 0.9]})
    # Panel A: 5-ROI Compositional-Closure Normalized Input Gradient
    axD = axes[0]
    _panel(axD, "A")
    rois_meta = [
        ("prefrontal", "Prefrontal\n(Fp1/Fp2)"),
        ("frontal", "Frontal\n(F3/Fz/F4)"),
        ("central", "Central\n(C3/Cz/C4)"),
        ("parietal", "Parietal\n(P3/Pz/P4)"),
        ("occipital", "Occipital\n(O1/Oz/O2)"),
    ]
    x_r = np.arange(len(rois_meta))
    w_r = 0.34
    ekw = {"elinewidth": 1.05, "capsize": 2.2, "ecolor": col_dark}
    lo_m = [r_dat[k]["lo_mean"] for k, _ in rois_meta]
    lo_s = [r_dat[k]["lo_sem"] for k, _ in rois_meta]
    hi_m = [r_dat[k]["hi_mean"] for k, _ in rois_meta]
    hi_s = [r_dat[k]["hi_sem"] for k, _ in rois_meta]
    axD.axhline(1.0, color=col_gray, lw=0.8, ls=":")
    axD.bar(x_r - w_r / 2, lo_m, yerr=lo_s, width=w_r, color=tint(col_mvpa, 0.72), edgecolor=col_mvpa, lw=0.85, error_kw=ekw, label="Low-Blink Trials (Q1)", zorder=2)
    axD.bar(x_r + w_r / 2, hi_m, yerr=hi_s, width=w_r, color=tint(col_blink, 0.72), edgecolor=col_blink, lw=0.85, error_kw=ekw, label="High-Blink Trials (Q4)", zorder=2)
    for ri, (rk, _) in enumerate(rois_meta):
        p_lo, p_hi = r_dat[rk]["per_sub_lo"], r_dat[rk]["per_sub_hi"]
        for a, b in zip(p_lo, p_hi):
            axD.plot([x_r[ri] - w_r / 2, x_r[ri] + w_r / 2], [a, b], color=col_dark, alpha=0.14, lw=0.52, zorder=3)
        axD.scatter(np.full(len(p_lo), x_r[ri] - w_r / 2), p_lo, s=9, color=col_mvpa, edgecolor="#FFFFFF", lw=0.22, alpha=0.85, zorder=4)
        axD.scatter(np.full(len(p_hi), x_r[ri] + w_r / 2), p_hi, s=9, color=col_blink, edgecolor="#FFFFFF", lw=0.22, alpha=0.85, zorder=4)
    axD.set_xticks(x_r)
    axD.set_xticklabels([lbl for _, lbl in rois_meta], fontsize=7.4)
    axD.set_ylim(0, 2.35)
    axD.set_ylabel("Spatial-Mean-Normalized |∂logit/∂X|")
    axD.set_title("Spatial-Mean-Normalized Gradient Sensitivity (Closure = 1.0, N = 40)", loc="left", pad=6)
    axD.legend(loc="upper right", fontsize=6.8)

    # Panel B: Prefrontal Raw Input vs. Post-GroupNorm Scale-Compensated Sensitivity
    axB = axes[1]
    _panel(axB, "B")
    xb = np.array([0.0, 1.0])
    wb = 0.32
    lo_vals = [raw_pf["prefrontal_lo_mean"], post_pf["prefrontal_lo_mean"]]
    hi_vals = [raw_pf["prefrontal_hi_mean"], post_pf["prefrontal_hi_mean"]]
    lo_errs = [r_dat["prefrontal"]["lo_sem"], post_pf["prefrontal_lo_sem"]]
    hi_errs = [r_dat["prefrontal"]["hi_sem"], post_pf["prefrontal_hi_sem"]]
    axB.axhline(1.0, color=col_gray, lw=0.8, ls=":")
    axB.bar(xb - wb / 2, lo_vals, yerr=lo_errs, width=wb, color=tint(col_mvpa, 0.72), edgecolor=col_mvpa, lw=0.85, error_kw=ekw, label="Low-Blink (Q1)")
    axB.bar(xb + wb / 2, hi_vals, yerr=hi_errs, width=wb, color=tint(col_blink, 0.72), edgecolor=col_blink, lw=0.85, error_kw=ekw, label="High-Blink (Q4)")
    axB.set_xticks(xb)
    axB.set_xticklabels(["Raw Input\n|∂logit/∂X| (Pre-GN)", "Post-GroupNorm\nσ·|∂logit/∂X| (Scaled)"], fontsize=7.6)
    axB.set_ylim(0, 2.25)
    axB.set_ylabel("Prefrontal Sensitivity Ratio (Mean ± SEM)")
    axB.set_title("Mechanical Patch-GroupNorm 1/σ Scaling", loc="left", pad=6)
    axB.legend(loc="upper left", fontsize=6.8)
    _save(fig, "figS_groupnorm_blink_scaling")


def main() -> None:
    make_figF1_stage1a_benchmark_and_crossovers()
    make_figF2_stage1b_hardware_montage_timing()
    make_figF3_stage2a_erp_timefreq_psychometrics()
    make_figF4_stage2b_spatial_ocular_csd()
    make_figF5_stage3_between_five_fms()
    make_figF6_stage4_universal_brain_deepdive()
    make_figF7_stage4b_superposition_sae_and_blink_gating()
    make_figF8_stage4c_filter_vs_pattern_and_invertibility()
    make_figF9_custom_cohort_integration()
    make_figF10_operational_decision_flowchart()
    make_figS_denoise_noise_validation()
    make_figS_groupnorm_blink_scaling()
    print("ALL 10 FUNNEL FIGURES (F1–F10) + 2 SUPPLEMENTARY FIGURES GENERATED!")


if __name__ == "__main__":
    main()
