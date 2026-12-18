"""Generate 7 rich, publication-grade Mechanistic Interpretability figures (MI-Fig 1 to MI-Fig 7)
directly from adversarially verified V3 `mech_interp/results/pillar{1..6}_*.json`.

Strictly follows clean-scientific-figures design guidelines:
  - Unified semantic palette across all 7 figures
  - Zero floating bbox callout rectangles over plotted data
  - Concise, non-overlapping legends with explicit axis margin headroom
  - Pure matplotlib mathtext glyphs (zero missing Helvetica Unicode glyphs)
  - Symmetric diverging heatmaps centered at 0 where signed effects exist
  - Despined axes, crisp 300 DPI PNG + vector PDF outputs
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import mne
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
MI_DIR = ROOT / "mech_interp"
RES_DIR = MI_DIR / "results"
FIG_DIR = MI_DIR / "figures"

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 9.0,
        "axes.titlesize": 10.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.0,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "legend.fontsize": 7.4,
        "legend.frameon": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.9,
        "savefig.dpi": 300,
    }
)

COL = {
    "ub": "#D55E00",
    "reve": "#B84A8C",
    "luna": "#E09100",
    "cbramod": "#7A1E48",
    "mvpa": "#005A9C",
    "p300": "#0072B2",
    "veog": "#C0392B",
    "heog": "#E67E22",
    "alpha": "#008B74",
    "rt": "#6C5CE7",
    "subid": "#2D3436",
    "rand": "#7F8C8D",
}


def _load(name: str) -> dict[str, Any]:
    p = RES_DIR / name
    return json.loads(p.read_text()) if p.exists() else {}


def _panel(ax: plt.Axes, lbl: str, x: float = -0.11, y: float = 1.07) -> None:
    ax.text(x, y, lbl, transform=ax.transAxes, fontsize=12.5, fontweight="bold", va="top", ha="left")


def _save(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    png_p = FIG_DIR / f"{stem}.png"
    pdf_p = FIG_DIR / f"{stem}.pdf"
    fig.savefig(png_p, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_p, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {png_p} (+ PDF)")


def _make_mne_info(ch_names: list[str]) -> mne.Info:
    info = mne.create_info(ch_names=ch_names, sfreq=200.0, ch_types="eeg")
    try:
        info.set_montage("colin27_1005", match_case=False, on_missing="ignore")
    except Exception:
        info.set_montage("standard_1005", match_case=False, on_missing="ignore")
    return info


# ---------------------------------------------------------------------------
# MI-Fig 1: Weight-Space Spectroscopy & Shape-Adjusted CSN HTSR Audit (V3)
# ---------------------------------------------------------------------------

def make_mi_fig1() -> None:
    d = _load("pillar1_weight_spectral_anatomy.json")
    if not d:
        return

    fig, axes = plt.subplots(2, 2, figsize=(13.4, 8.9), constrained_layout=True)

    # Panel A: REVE-Large One-Sided Parseval FFT Spectrum vs. Random-Init
    ax = axes[0, 0]
    rp = d["first_layer_spectroscopy"]["reve_patch_pretrained"]
    rr = d["first_layer_spectroscopy"]["reve_patch_random"]
    f = np.asarray(rp["freqs_hz"])[1:-1]
    sp_p = np.asarray(rp["mean_norm_power_spectrum"])[1:-1] * 100.0
    sp_r = np.asarray(rr["mean_norm_power_spectrum"])[1:-1] * 100.0
    ax.axvspan(0.5, 8.0, color=COL["p300"], alpha=0.10, label="ERP Delta/Theta (0.5–8 Hz)")
    ax.axvspan(62.0, 95.0, color=COL["veog"], alpha=0.09, label="EMG High-Gamma (62–95 Hz)")
    ax.plot(f, sp_r, color=COL["rand"], linestyle="--", linewidth=1.4, label="Random Init (Flat White)")
    ax.plot(f, sp_p, color=COL["reve"], linewidth=2.0, label="REVE-Large Pretrained (1,216 Filters)")
    ax.set_xlim(1, 98)
    ax.set_ylim(0.0, max(float(sp_p.max()), float(sp_r.max())) * 1.40)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Mean Parseval Filter Power (%/Hz)")
    ax.grid(axis="y", alpha=0.22, linewidth=0.6)
    ax.legend(loc="upper left", ncol=2, fontsize=7.1)
    ax.set_title("REVE-Large First-Layer Filter Spectroscopy (Parseval)", loc="left", pad=8)
    _panel(ax, "A")

    # Panel B: Universal-Brain Linear conv0 FFT (Pre vs Rand) & CBraMod Explicit 0-100 Hz spectral_proj
    ax = axes[0, 1]
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(True)
    ubp = d["first_layer_spectroscopy"]["ub_stem_pretrained"]
    ubr = d["first_layer_spectroscopy"]["ub_stem_random"]
    f_c0 = np.asarray(ubp["conv0_freqs_hz"])[1:-1]
    c0_pre = np.asarray(ubp["conv0_mean_spectrum"])[1:-1] * 100.0
    c0_rnd = np.asarray(ubr["conv0_mean_spectrum"])[1:-1] * 100.0
    cb = d["first_layer_spectroscopy"]["cbramod_spectral_proj"]
    f_cb = np.asarray(cb["freqs_hz"])
    w_cb = np.asarray(cb["column_l2_norms"])

    l1 = ax.plot(f_c0, c0_pre, color=COL["ub"], linewidth=2.1, label="UB Linear conv0 Pretrained")[0]
    l2 = ax.plot(f_c0, c0_rnd, color=COL["ub"], linestyle="--", alpha=0.62, linewidth=1.5, label="UB Linear conv0 Random Init")[0]
    l3 = ax2.plot(f_cb, w_cb, color=COL["cbramod"], linewidth=1.9, alpha=0.92, label="CBraMod spectral_proj L2 Norm")[0]
    ax2.axvline(50.0, color="#2C3E50", linestyle=":", linewidth=1.1, alpha=0.7)
    ax2.axvline(60.0, color=COL["veog"], linestyle=":", linewidth=1.1, alpha=0.7)
    ax.set_xlim(0, 98)
    ax.set_ylim(0.0, max(float(c0_pre.max()), float(c0_rnd.max())) * 1.38)
    ax2.set_ylim(0.15, float(w_cb.max()) * 1.18)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("UB conv0 Mean Power (%/bin)", color=COL["ub"])
    ax2.set_ylabel("CBraMod Spectral Weight L2 Norm", color=COL["cbramod"])
    ax.grid(axis="y", alpha=0.20, linewidth=0.6)
    ax.legend(handles=[l1, l2, l3], loc="upper left", fontsize=7.1)
    ax.set_title("UB Linear conv0 Whitening & CBraMod 50/60 Hz Imprint", loc="left", pad=8)
    _panel(ax, "B")

    # Panel C: Component-Split CSN KS-Optimal HTSR alpha Across Normalized Depth
    ax = axes[1, 0]
    htsr = d["htsr_weight_audit"]
    ax.axhspan(2.0, 4.0, color=COL["alpha"], alpha=0.11, label=r"Heavy-Tail Regime ($\alpha \in [2, 4]$)")
    for mkey, lbl, col, ls in [
        ("ub_base_pretrained", "Universal-Brain (85M)", COL["ub"], "-"),
        ("reve_large_pretrained", "REVE-Large (390M, Split)", COL["reve"], "-"),
        ("luna_huge_pretrained", "LUNA-Huge (312M, Main)", COL["luna"], "-"),
        ("cbramod_pretrained", "CBraMod (4.9M, Split)", COL["cbramod"], "-"),
        ("ub_base_random", "UB Random Init", COL["rand"], "--"),
    ]:
        rows = htsr.get(mkey, [])
        if not rows:
            continue
        layers = sorted({r["layer"] for r in rows})
        max_l = max(layers) if layers else 1
        xs = [l / max(max_l, 1) for l in layers]
        ys = [float(np.nanmedian([r["alpha"] for r in rows if r["layer"] == l])) for l in layers]
        ax.plot(xs, ys, marker="o", markersize=4.3, linestyle=ls, color=col, linewidth=1.9, label=lbl)
    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(1.2, 18.8)
    ax.set_xlabel("Normalized Transformer Layer Depth")
    ax.set_ylabel(r"Median CSN Power-Law Exponent ($\alpha$)")
    ax.grid(True, alpha=0.22, linewidth=0.6)
    ax.legend(loc="upper center", ncol=2, fontsize=6.9)
    ax.set_title("Component-Split CSN Heavy-Tail Regularization", loc="left", pad=8)
    _panel(ax, "C")

    # Panel D: Marchenko-Pastur Shape-Adjusted Effective Rank Compression (delta_norm_eff_rank)
    ax = axes[1, 1]
    ax.axhline(0.0, color="#444444", linestyle=":", linewidth=1.1, label="Exact Marchenko–Pastur Baseline (0.0)")
    for mkey, lbl, col, ls in [
        ("ub_base_pretrained", "Universal-Brain (85M)", COL["ub"], "-"),
        ("reve_large_pretrained", "REVE-Large (390M)", COL["reve"], "-"),
        ("luna_huge_pretrained", "LUNA-Huge (312M)", COL["luna"], "-"),
        ("cbramod_pretrained", "CBraMod (4.9M)", COL["cbramod"], "-"),
        ("ub_base_random", "UB Random Init", COL["rand"], "--"),
        ("reve_large_random", "REVE Random Init", "#95A5A6", ":"),
    ]:
        rows = htsr.get(mkey, [])
        if not rows:
            continue
        layers = sorted({r["layer"] for r in rows})
        max_l = max(layers) if layers else 1
        xs = [l / max(max_l, 1) for l in layers]
        ys = [float(np.nanmean([r["delta_norm_eff_rank"] for r in rows if r["layer"] == l])) for l in layers]
        ax.plot(xs, ys, marker="s", markersize=4.0, linestyle=ls, color=col, linewidth=1.9, label=lbl)
    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(-0.40, 0.06)
    ax.set_xlabel("Normalized Transformer Layer Depth")
    ax.set_ylabel(r"Shape-Adjusted $\Delta$ Norm. Eff. Rank (vs. MP)")
    ax.grid(True, alpha=0.22, linewidth=0.6)
    ax.legend(loc="lower center", ncol=2, fontsize=6.9)
    ax.set_title("Marchenko–Pastur Adjusted Rank Compression", loc="left", pad=8)
    _panel(ax, "D")

    _save(fig, "mi_fig1_weight_spectroscopy_htsr")


# ---------------------------------------------------------------------------
# MI-Fig 2: Residual Stream Probe Lens, Cross-Task Biometrics & Debiased CKA
# ---------------------------------------------------------------------------

def make_mi_fig2() -> None:
    d = _load("pillar2_residual_stream_platonic.json")
    if not d:
        return

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.2), constrained_layout=True)
    tr = d["trajectories"]

    # Panel A: Layerwise P300 Cross-Subject AUROC (Pretrained vs Safe Random Init)
    ax = axes[0, 0]
    for mkey, lbl, col, ls in [
        ("ub_base", "Universal-Brain (Pretrained)", COL["ub"], "-"),
        ("ub_base_rand", "Universal-Brain (Safe Random)", COL["ub"], "--"),
        ("reve_large", "REVE-Large (Pretrained)", COL["reve"], "-"),
        ("reve_large_rand", "REVE-Large (Safe Random)", COL["reve"], "--"),
        ("cbramod", "CBraMod (Pretrained)", COL["cbramod"], "-"),
    ]:
        if mkey not in tr:
            continue
        xs = [r["depth_frac"] for r in tr[mkey]]
        ys = [r["p3_cross_auroc"] for r in tr[mkey]]
        ax.plot(xs, ys, marker="o", markersize=4.3, linestyle=ls, color=col, alpha=0.65 if "rand" in mkey else 1.0, linewidth=2.0, label=lbl)
    ax.set_xlim(-0.03, 1.03)
    all_p3 = [r["p3_cross_auroc"] for rows in tr.values() for r in rows]
    ax.set_ylim(max(0.55, min(all_p3) - 0.04), min(0.92, max(all_p3) + 0.04))
    ax.set_xlabel("Normalized Transformer Depth (0 = Stem, 1 = Final Layer)")
    ax.set_ylabel("Cross-Subject P300 AUROC (N = 40)")
    ax.grid(True, alpha=0.22, linewidth=0.6)
    ax.legend(loc="lower right", fontsize=7.2)
    ax.set_title("Residual Stream Probe Lens: Pretrained vs. Safe Random", loc="left", pad=8)
    _panel(ax, "A")

    # Panel B: Multi-Concept Emergence Inside Universal-Brain (with RidgeCV & Cross-Task SubID marker!)
    ax = axes[0, 1]
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(True)
    ub_rows = tr["ub_base"]
    ls_ub = [r["layer"] for r in ub_rows]
    h1 = ax.plot(ls_ub, [r["p3_cross_auroc"] for r in ub_rows], "o-", color=COL["p300"], linewidth=2.1, label="P300 Target (AUROC)")[0]
    h2 = ax.plot(ls_ub, [r["rt_fast_slow_auroc"] for r in ub_rows], "s-", color=COL["rt"], linewidth=1.9, label="Motor RT Tertile (AUROC)")[0]
    h3 = ax.plot(ls_ub, [r["subject_id_40way_acc"] for r in ub_rows], "^-", color=COL["subid"], linewidth=1.9, label="40-Way SubID Within-P3")[0]
    handles_b = [h1, h2, h3]
    xt = d.get("cross_task_subject_id_p3_to_n2pc", {}).get("ub_base")
    if xt is not None:
        h_xt = ax.scatter([12.0], [xt], marker="*", s=130, color=COL["ub"], edgecolor="#222222", linewidth=0.8, zorder=6, label=r"Cross-Task SubID (P3$\to$N2pc)")
        handles_b.append(h_xt)
    h4 = ax2.plot(ls_ub, [r["veog_blink_r2"] for r in ub_rows], "D--", color=COL["veog"], linewidth=1.9, label=r"VEOG Blink (RidgeCV $R^2$)")[0]
    h5 = ax2.plot(ls_ub, [r["pz_erp_r2"] for r in ub_rows], "v--", color=COL["alpha"], linewidth=1.9, label=r"Canonical Pz P300 ($R^2$)")[0]
    handles_b.extend([h4, h5])
    ax.set_xticks(ls_ub)
    ax.set_ylim(0.42, 1.08)
    ax2.set_ylim(-0.04, 0.96)
    ax.set_xlabel("Universal-Brain Transformer Layer")
    ax.set_ylabel("Classification AUROC / 40-Way Accuracy")
    ax2.set_ylabel(r"Cross-Subject RidgeCV $R^2$")
    ax.grid(axis="y", alpha=0.20, linewidth=0.6)
    ax.legend(handles=handles_b, loc="lower right", ncol=2, fontsize=6.6, frameon=True, facecolor="white", framealpha=0.92, edgecolor="none")
    ax.set_title("Multi-Concept Emergence in Universal-Brain (RidgeCV)", loc="left", pad=8)
    _panel(ax, "B")

    # Panel C: Intrinsic Dimensionality (Participation Ratio) Across Depth
    ax = axes[1, 0]
    for mkey, lbl, col, ls in [
        ("ub_base", "Universal-Brain (Pre)", COL["ub"], "-"),
        ("ub_base_rand", "Universal-Brain (Rand)", COL["ub"], "--"),
        ("reve_large", "REVE-Large (Pre)", COL["reve"], "-"),
        ("reve_large_rand", "REVE-Large (Rand)", COL["reve"], "--"),
        ("cbramod", "CBraMod (Pre)", COL["cbramod"], "-"),
    ]:
        if mkey not in tr:
            continue
        xs = [r["depth_frac"] for r in tr[mkey]]
        ys = [r["pr_mean_tokens"] for r in tr[mkey]]
        ax.plot(xs, ys, marker="o", markersize=4.1, linestyle=ls, color=col, alpha=0.65 if "rand" in mkey else 1.0, linewidth=1.9, label=lbl)
    ax.set_xlim(-0.03, 1.03)
    ax.set_xlabel("Normalized Transformer Depth")
    ax.set_ylabel("Intrinsic Dimensionality (Participation Ratio)")
    ax.grid(True, alpha=0.22, linewidth=0.6)
    ax.legend(loc="upper left", fontsize=7.2)
    ax.set_title("Residual Stream Dimensionality Expansion", loc="left", pad=8)
    _panel(ax, "C")

    # Panel D: Debiased HSIC_1 Platonic Representation CKA Matrix (aligned [0, 1] s MVPA)
    ax = axes[1, 1]
    cka = d["platonic_cka"]
    keys = cka["keys"]
    mat = np.asarray(cka["matrix"], dtype=np.float64)
    keep_i = [i for i, k in enumerate(keys) if k == "Canonical_MVPA" or k.endswith("_L00") or k.endswith("_Lfin")]
    sub_mat = mat[np.ix_(keep_i, keep_i)]
    pretty = {
        "Canonical_MVPA": "MVPA [0–1s]",
        "ub_base_L00": "UB Pre (L0)", "ub_base_Lfin": "UB Pre (L12)",
        "ub_base_rand_L00": "UB Rand (L0)", "ub_base_rand_Lfin": "UB Rand (L12)",
        "reve_large_L00": "REVE Pre (L0)", "reve_large_Lfin": "REVE Pre (L22)",
        "reve_large_rand_L00": "REVE Rand (L0)", "reve_large_rand_Lfin": "REVE Rand (L22)",
        "cbramod_L00": "CBraMod (L0)", "cbramod_Lfin": "CBraMod (L12)",
    }
    lbls = [pretty.get(keys[i], keys[i]) for i in keep_i]
    im = ax.imshow(sub_mat, cmap="magma", vmin=0.0, vmax=1.0, aspect="auto")
    ax.set_xticks(np.arange(len(lbls)))
    ax.set_yticks(np.arange(len(lbls)))
    ax.set_xticklabels(lbls, rotation=45, ha="right", fontsize=7.1)
    ax.set_yticklabels(lbls, fontsize=7.1)
    for r_i in range(len(lbls)):
        for c_i in range(len(lbls)):
            v = sub_mat[r_i, c_i]
            ax.text(c_i, r_i, f"{v:.2f}", ha="center", va="center", fontsize=5.9, color="black" if v > 0.65 else "white")
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label(r"Debiased $\mathrm{HSIC}_1$ Linear CKA")
    ax.set_title("Debiased Platonic Representation Audit (CKA)", loc="left", pad=8)
    _panel(ax, "D")

    _save(fig, "mi_fig2_residual_stream_platonic")


# ---------------------------------------------------------------------------
# MI-Fig 3: Controlled Causal Patching, Diverging 144-Head Atlas & Causal Register Ablation
# ---------------------------------------------------------------------------

def make_mi_fig3() -> None:
    d = _load("pillar3_causal_patching_heads.json")
    if not d:
        return

    fig = plt.figure(figsize=(13.8, 9.4), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.0], width_ratios=[1.15, 1.0])

    # Panel A: Controlled NET Dual Causal Patching (Denoising & Noising minus Same-Class Swap Control!)
    sub_a = gs[0, 0].subgridspec(2, 1, hspace=0.10)
    ls = np.arange(12)
    p3_dn = d["ub_patching_p3"]["denoise_recovery_net"]
    vg_dn = d["ub_patching_veog"]["denoise_recovery_net"]
    p3_ns = d["ub_patching_p3"]["noise_disruption_net"]
    vg_ns = d["ub_patching_veog"]["noise_disruption_net"]

    ax_a1 = fig.add_subplot(sub_a[0, 0])
    ax_a1.plot(ls, p3_dn["attn"], "o-", color=COL["p300"], linewidth=1.9, markersize=4.4, label="P300: Attn")
    ax_a1.plot(ls, p3_dn["mlp"], "s--", color=COL["p300"], alpha=0.68, linewidth=1.6, markersize=3.8, label="P300: MLP")
    ax_a1.plot(ls, vg_dn["attn"], "D-", color=COL["veog"], linewidth=1.9, markersize=4.4, label="VEOG: Attn")
    ax_a1.plot(ls, vg_dn["mlp"], "^--", color=COL["veog"], alpha=0.68, linewidth=1.6, markersize=3.8, label="VEOG: MLP")
    ax_a1.axhline(0.0, color="#444444", linewidth=0.8)
    ax_a1.set_xticks(ls); ax_a1.set_xticklabels([])
    ax_a1.set_ylabel("Net Denoising\n(Sufficiency)", fontsize=8.0)
    y1_all = p3_dn["attn"] + p3_dn["mlp"] + vg_dn["attn"] + vg_dn["mlp"]
    ax_a1.set_ylim(min(min(y1_all) - 0.05, -0.08), max(max(y1_all) + 0.14, 0.28))
    ax_a1.grid(axis="y", alpha=0.22, linewidth=0.6)
    ax_a1.legend(loc="upper right", ncol=4, fontsize=6.5, columnspacing=0.8, handlelength=1.5)
    ax_a1.set_title("Controlled Causal Patching (Net of Same-Class Swap)", loc="left", pad=8)
    ax_a1.text(-0.11, 1.18, "A", transform=ax_a1.transAxes, fontsize=12.5, fontweight="bold", va="top", ha="left")

    ax_a2 = fig.add_subplot(sub_a[1, 0])
    ax_a2.plot(ls, p3_ns["attn"], "o-", color=COL["p300"], linewidth=1.9, markersize=4.4)
    ax_a2.plot(ls, p3_ns["mlp"], "s--", color=COL["p300"], alpha=0.68, linewidth=1.6, markersize=3.8)
    ax_a2.plot(ls, vg_ns["attn"], "D-", color=COL["veog"], linewidth=1.9, markersize=4.4)
    ax_a2.plot(ls, vg_ns["mlp"], "^--", color=COL["veog"], alpha=0.68, linewidth=1.6, markersize=3.8)
    ax_a2.axhline(0.0, color="#444444", linewidth=0.8)
    ax_a2.set_xticks(ls)
    ax_a2.set_xlabel("Universal-Brain Transformer Layer")
    ax_a2.set_ylabel("Net Noising\n(Necessity)", fontsize=8.0)
    y2_all = p3_ns["attn"] + p3_ns["mlp"] + vg_ns["attn"] + vg_ns["mlp"]
    ax_a2.set_ylim(min(min(y2_all) - 0.05, -0.08), max(max(y2_all) + 0.07, 0.25))
    ax_a2.grid(axis="y", alpha=0.22, linewidth=0.6)

    # Panel B: Symmetric Diverging 12x12 Net Head Knockout Heatmaps (Exposing Negative Suppressor Heads!)
    sub_b = gs[0, 1].subgridspec(1, 2, wspace=0.16)
    h144 = d["ub_144heads"]
    p3_h = np.asarray(h144["p3_causal_drop_net"])
    vg_h = np.asarray(h144["veog_causal_drop_net"])
    vlim_p3 = max(float(np.percentile(np.abs(p3_h), 99)), 0.06)
    vlim_vg = max(float(np.percentile(np.abs(vg_h), 99)), 0.06)

    for idx, (mat_h, ttl, vlim) in enumerate([
        (p3_h, "P300 Net Head Drop (Diverging)", vlim_p3),
        (vg_h, "VEOG Net Head Drop (Diverging)", vlim_vg),
    ]):
        ax_h = fig.add_subplot(sub_b[0, idx])
        im = ax_h.imshow(mat_h, origin="lower", cmap="RdBu_r", vmin=-vlim, vmax=vlim, aspect="auto")
        ax_h.set_xlabel("Attention Head Index")
        if idx == 0:
            ax_h.set_ylabel("Layer Index")
            ax_h.text(-0.26, 1.13, "B", transform=ax_h.transAxes, fontsize=12.5, fontweight="bold", va="top", ha="left")
        ax_h.set_xticks([0, 3, 6, 9, 11]); ax_h.set_yticks([0, 3, 6, 9, 11])
        ax_h.set_title(ttl, fontsize=8.8, fontweight="bold", pad=6)
        cb = fig.colorbar(im, ax=ax_h, fraction=0.055, pad=0.04)
        cb.ax.tick_params(labelsize=6.9)

    # Panel C: 144-Head Specialization Scatter (Register Sink vs Cross-Patch Routing; Size = |Net Causal|)
    ax = fig.add_subplot(gs[1, 0])
    reg_sink = np.asarray(h144["register_sink_mass"]).ravel()
    cross_p = np.asarray(h144["cross_patch_routing"]).ravel()
    layers_f = np.repeat(np.arange(12), 12)
    sz = 24.0 + 900.0 * np.maximum(np.abs(p3_h.ravel()), np.abs(vg_h.ravel()))
    sc = ax.scatter(reg_sink, cross_p, c=layers_f, s=sz, cmap="viridis", alpha=0.84, edgecolors="#222222", linewidths=0.5)
    cb = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label("Transformer Layer")
    ax.set_xlabel("Register-Token Attention Sink Mass (Tokens 60–63)")
    ax.set_ylabel(r"Cross-Patch Routing Mass (0–500 ms $\leftrightarrow$ 500–1000 ms)")
    ax.set_xlim(-0.04, 1.03)
    ax.set_ylim(-0.02, max(float(cross_p.max()) * 1.18, 0.55))
    ax.grid(True, alpha=0.22, linewidth=0.6)
    ax.set_title("144-Head Specialization (N = 256 Balanced Trials)", loc="left", pad=8)
    _panel(ax, "C")

    # Panel D: Hidden Register Scratchpad Probing + Direct Causal Register Ablation
    sub_d = gs[1, 1].subgridspec(1, 2, width_ratios=[1.25, 1.0], wspace=0.28)
    ax_d1 = fig.add_subplot(sub_d[0, 0])
    ra = d["ub_register_token_audit"]
    rl_keys = sorted(ra.keys(), key=lambda s: int(s[1:]))
    rl_x = np.arange(len(rl_keys))
    w = 0.26
    ax_d1.bar(rl_x - w, [ra[k]["subject_id_40way_acc"] for k in rl_keys], width=w * 0.9, color=COL["subid"], label="SubID")
    ax_d1.bar(rl_x, [ra[k]["veog_r2"] for k in rl_keys], width=w * 0.9, color=COL["veog"], label=r"VEOG $R^2$")
    ax_d1.bar(rl_x + w, [ra[k]["p3_cross_auroc"] for k in rl_keys], width=w * 0.9, color=COL["p300"], label="P3 AUROC")
    ax_d1.set_xticks(rl_x); ax_d1.set_xticklabels([f"L{int(k[1:])}" for k in rl_keys], fontsize=7.6)
    ax_d1.set_ylabel("Register Probe Score")
    ax_d1.set_ylim(0.0, 1.18)
    ax_d1.grid(axis="y", alpha=0.22, linewidth=0.6)
    ax_d1.legend(loc="upper left", ncol=3, fontsize=6.4, columnspacing=0.6, handlelength=1.0)
    ax_d1.set_title("Register Scratchpad Probes", fontsize=8.8, fontweight="bold", pad=6)
    ax_d1.text(-0.22, 1.12, "D", transform=ax_d1.transAxes, fontsize=12.5, fontweight="bold", va="top", ha="left")

    ax_d2 = fig.add_subplot(sub_d[0, 1])
    rc = d["ub_register_causal_ablation"]
    ab_keys = ["base_intact", "zero_registers_at_L00", "zero_registers_all_layers", "mean_registers_all_layers"]
    ab_lbls = ["Base\nIntact", "Zero\nL00", "Zero\nAll L", "Mean\nAll L"]
    xa = np.arange(len(ab_keys))
    wa = 0.35
    ax_d2.bar(xa - wa / 2, [rc[k]["p3_auroc_mean"] for k in ab_keys], width=wa * 0.9, color=COL["p300"], label="P3 AUROC")
    ax_d2.bar(xa + wa / 2, [rc[k]["veog_r2"] for k in ab_keys], width=wa * 0.9, color=COL["veog"], label=r"VEOG $R^2$")
    ax_d2.set_xticks(xa); ax_d2.set_xticklabels(ab_lbls, fontsize=7.2)
    ax_d2.set_ylim(0.0, 1.08)
    ax_d2.grid(axis="y", alpha=0.22, linewidth=0.6)
    ax_d2.legend(loc="upper right", fontsize=6.4)
    ax_d2.set_title("Causal Register Ablation", fontsize=8.8, fontweight="bold", pad=6)

    _save(fig, "mi_fig3_causal_patching_heads")


# ---------------------------------------------------------------------------
# MI-Fig 4: Matryoshka SAE (AuxK + JumpReLU) Zero-Leakage Monosemantic Atlas
# ---------------------------------------------------------------------------

def make_mi_fig4() -> None:
    d = _load("pillar4_matryoshka_sae_surgery.json")
    if not d:
        return

    fig = plt.figure(figsize=(13.6, 9.4), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.08])

    # Panel A: Unbiased Top-100 Matched & Full-Distribution Within-Subject Purity
    ax = fig.add_subplot(gs[0, 0])
    mr = d["monosemanticity_raw_neurons_within_subject"]
    ms = d["monosemanticity_matryoshka_sae_within_subject"]
    hier = d["matryoshka_prefix_hierarchy_within_subject"]
    groups = ["Raw Neurons\n(768 dims)", "Matryoshka SAE\n(All Active)", "Prefix Tier\n(0–256)", "Mid Tier\n(256–1024)", "Fine Tier\n(1024–4096)"]
    dicts = [mr, ms, hier["prefix_0_256"], hier["tier_256_1024"], hier["tier_1024_4096"]]
    x = np.arange(len(groups))
    w = 0.27
    ax.bar(x - w, [g["mean_purity_all"] for g in dicts], width=w * 0.9, color=COL["rand"], alpha=0.85, label="All Active Purity")
    ax.bar(x, [g["mean_purity_top100"] for g in dicts], width=w * 0.9, color=COL["p300"], label="Top-100 Matched Purity")
    ax.bar(x + w, [g["mean_purity_selective"] for g in dicts], width=w * 0.9, color=COL["alpha"], label=r"Selective ($|r|\geq 0.15$)")
    ax.axvline(0.5, color="#666666", linestyle="--", linewidth=0.9, alpha=0.7)
    ax.set_xticks(x); ax.set_xticklabels(groups, fontsize=7.4)
    ax.set_ylabel("Within-Subject Concept Purity (Unseen N = 8)")
    ax.set_ylim(0.0, 0.85)
    ax.grid(axis="y", alpha=0.22, linewidth=0.6)
    ax.legend(loc="upper right", ncol=3, fontsize=6.7, columnspacing=0.8)
    ax.set_title("Unbiased Within-Subject Monosemanticity (AuxK + JumpReLU)", loc="left", pad=8)
    _panel(ax, "A")

    # Panel B: 2D Neurophysiological Atlas of Active IID JumpReLU SAE Latents
    ax = fig.add_subplot(gs[0, 1])
    atl = d["latent_atlas_4096"]
    act = np.asarray(atl["active"], dtype=bool)
    p3_r = np.abs(np.asarray(atl["p3_r"]))[act]
    vg_r = np.abs(np.asarray(atl["veog_r"]))[act]
    al_r = np.abs(np.asarray(atl["alpha_r"]))[act]
    cols_pt = []
    for i in range(len(p3_r)):
        if vg_r[i] >= max(p3_r[i], al_r[i], 0.20):
            cols_pt.append(COL["veog"])
        elif p3_r[i] >= max(vg_r[i], al_r[i], 0.14):
            cols_pt.append(COL["p300"])
        elif al_r[i] >= max(p3_r[i], vg_r[i], 0.18):
            cols_pt.append(COL["alpha"])
        else:
            cols_pt.append("#B2BEC3")
    ax.scatter(vg_r, p3_r, c=cols_pt, s=12, alpha=0.62, edgecolors="none")
    handles_b = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=COL["veog"], markersize=6.5, label="VEOG Blink-Selective"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=COL["p300"], markersize=6.5, label="P300 Target-Selective"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=COL["alpha"], markersize=6.5, label="Tonic Alpha-Selective"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#B2BEC3", markersize=6.5, label="Subject ID / Other"),
    ]
    ax.set_xlabel(r"Unseen Within-Subject VEOG Blink ($|r_{\mathrm{ws}}|$)")
    ax.set_ylabel(r"Unseen Within-Subject P300 Target ($|r_{\mathrm{pb}}|$)")
    ax.set_xlim(-0.02, max(float(vg_r.max()) * 1.08, 0.88))
    ax.set_ylim(-0.01, max(float(p3_r.max()) * 1.30, 0.36))
    ax.grid(True, alpha=0.22, linewidth=0.6)
    ax.legend(handles=handles_b, loc="upper right", fontsize=7.1)
    ax.set_title(f"Within-Subject Atlas ({int(act.sum())} Active JumpReLU Latents)", loc="left", pad=8)
    _panel(ax, "B")

    # Panel C: 4 Strictly Zero-Leakage (N=32 Selected -> Unseen N=8 Mapped) Prototype Topomaps
    sub_c = gs[1, 0].subgridspec(1, 4, wspace=0.14)
    ch_names = d["ch_names"]
    info = _make_mne_info(ch_names)
    protos = d["top_prototypes"]
    proto_specs = [
        ("pure_veog_blink", f"VEOG Blink\n(#{protos['pure_veog_blink']['latent_idx']})", "Reds"),
        ("pure_p300", f"P300 Target\n(#{protos['pure_p300']['latent_idx']})", "Blues"),
        ("pure_tonic_alpha", f"Tonic Alpha\n(#{protos['pure_tonic_alpha']['latent_idx']})", "Greens"),
        ("pure_subject_id", f"Subject ID\n(#{protos['pure_subject_id']['latent_idx']})", "Purples"),
    ]
    for idx, (pkey, ptitle, cmap_p) in enumerate(proto_specs):
        ax_t = fig.add_subplot(sub_c[0, idx])
        vec = 0.5 * (np.asarray(protos[pkey]["patch0_30ch_map"]) + np.asarray(protos[pkey]["patch1_30ch_map"]))
        mne.viz.plot_topomap(vec, info, axes=ax_t, show=False, cmap=cmap_p, contours=3, sensors=True)
        ax_t.set_title(ptitle, fontsize=8.0, fontweight="bold", pad=4)
        if idx == 0:
            ax_t.text(-0.32, 1.24, "C", transform=ax_t.transAxes, fontsize=12.5, fontweight="bold", va="top", ha="left")

    # Panel D: Zero-Leakage Concept Selectivity Fingerprints Evaluated on Strictly Unseen N = 8
    ax = fig.add_subplot(gs[1, 1])
    c_keys = ["target_p3_d", "veog_r", "heog_r", "alpha_r", "subject_id_eta"]
    c_lbls = ["P300\nTarget", "VEOG\nBlink", "HEOG\nSaccade", "Tonic\nAlpha", "Subject\n" + r"ID ($\eta$)"]
    xp = np.arange(len(c_keys))
    wp = 0.19
    for pi, (pkey, plbl, pcol) in enumerate([
        ("pure_veog_blink", "Blink Latent", COL["veog"]),
        ("pure_p300", "P300 Latent", COL["p300"]),
        ("pure_tonic_alpha", "Alpha Latent", COL["alpha"]),
        ("pure_subject_id", "Subject ID Latent", COL["subid"]),
    ]):
        sc_raw = protos[pkey]["scores"]
        sc_ws = protos[pkey]["scores_within_subject"]
        vals = []
        for ck in c_keys:
            v = abs(sc_raw[ck] if ck == "subject_id_eta" else sc_ws[ck])
            if ck == "target_p3_d":
                v = v / math.sqrt(v * v + 4.0)
            vals.append(v)
        ax.bar(xp + (pi - 1.5) * wp, vals, width=wp * 0.9, color=pcol, label=plbl)
    ax.set_xticks(xp); ax.set_xticklabels(c_lbls, fontsize=7.6)
    ax.set_ylabel(r"Unseen N=8 Association ($|r_{\mathrm{ws}}|$ or $\eta$)")
    ax.set_ylim(0.0, 1.18)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.grid(axis="y", alpha=0.22, linewidth=0.6)
    ax.legend(loc="upper left", ncol=2, fontsize=7.1)
    ax.set_title("Zero-Leakage Prototype Fingerprints (Selected N=32)", loc="left", pad=8)
    _panel(ax, "D")

    _save(fig, "mi_fig4_matryoshka_sae_atlas")


# ---------------------------------------------------------------------------
# MI-Fig 5: Rigorous 3-Probe Ocular Surgery (SAE Clamp vs. Oblique LEACE vs. INLP)
# ---------------------------------------------------------------------------

def make_mi_fig5() -> None:
    d = _load("pillar4_matryoshka_sae_surgery.json")
    if not d:
        return

    surg = d["zero_eog_ocular_surgery"]
    base = surg["base_unmodified"]
    le = surg["oblique_mahalanobis_leace_rank2"]
    inlp = surg["inlp_rank_sweep"]
    oc = surg["ocular_clamp"]
    rn = surg["random_clamp_control"]

    fig, axes = plt.subplots(1, 3, figsize=(14.8, 4.7), constrained_layout=True)

    # Panel A: 3-Probe Adversarial Audit of VEOG R^2 across Base, SAE K=128, Oblique LEACE r=2, & INLP r=2..32
    ax = axes[0]
    cats = ["Base", "SAE\nK=128", "Rand\nK=128", "LEACE\nr=2", "INLP\nr=2", "INLP\nr=8", "INLP\nr=16", "INLP\nr=32"]
    evs = [base, oc["128"], rn["128"], le, inlp["2"], inlp["8"], inlp["16"], inlp["32"]]
    x = np.arange(len(cats))
    w = 0.27
    ax.bar(x - w, [e["P3"]["veog"]["retrained_train_r2"] for e in evs], width=w * 0.9, color=COL["p300"], alpha=0.88, label="Retrained Train Probe")
    ax.bar(x, [e["P3"]["veog"]["frozen_base_r2"] for e in evs], width=w * 0.9, color=COL["heog"], alpha=0.88, label="Frozen Base Probe")
    ax.bar(x + w, [e["P3"]["veog"]["adversarial_loso_test_r2"] for e in evs], width=w * 0.9, color=COL["veog"], label="Adversarial LOSO Test Probe")
    ax.axhline(0.0, color="#444444", linewidth=0.8)
    ax.set_xticks(x); ax.set_xticklabels(cats, fontsize=7.0)
    ax.set_ylabel(r"Held-Out P3 VEOG Decodability ($R^2$)")
    ax.set_ylim(-0.18, 1.05)
    ax.grid(axis="y", alpha=0.22, linewidth=0.6)
    ax.legend(loc="upper right", fontsize=6.6)
    ax.set_title("3-Probe Ocular Erasure Audit (Guarded vs. Adversarial)", loc="left", pad=8)
    _panel(ax, "A")

    # Panel B: P3 Target AUROC (mean ± SE across N=8) Across Interventions
    ax = axes[1]
    means_p3 = [e["P3"]["auroc_mean"] for e in evs]
    ses_p3 = [e["P3"]["auroc_sd"] / math.sqrt(8.0) for e in evs]
    bar_cols = [COL["mvpa"], COL["ub"], COL["rand"], COL["alpha"], "#2E86C1", "#2874A6", "#21618C", "#1B4F72"]
    ax.bar(x, means_p3, yerr=ses_p3, capsize=3, width=0.62, color=bar_cols, edgecolor="#222222", linewidth=0.7)
    ax.axhline(base["P3"]["auroc_mean"], color="#444444", linestyle="--", linewidth=0.9)
    ax.set_xticks(x); ax.set_xticklabels(cats, fontsize=7.0)
    ax.set_ylabel(r"Held-Out P3 Target AUROC (Mean $\pm$ SE, N=8)")
    ax.set_ylim(max(0.55, min(means_p3) - 0.08), min(0.90, max(means_p3) + 0.08))
    ax.grid(axis="y", alpha=0.22, linewidth=0.6)
    ax.set_title("Cognitive P300 Signal Preservation Across Erasers", loc="left", pad=8)
    _panel(ax, "B")

    # Panel C: Zero-Shot N2pc Transfer (AUROC + Measured N2pc HEOG Adversarial LOSO R^2!)
    ax = axes[2]
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False); ax2.spines["right"].set_visible(True)
    means_n2 = [e["N2pc"]["auroc_mean"] for e in evs]
    heog_adv = [e["N2pc"]["heog"]["adversarial_loso_test_r2"] for e in evs]
    heog_froz = [e["N2pc"]["heog"]["frozen_base_r2"] for e in evs]
    l1 = ax.plot(x, means_n2, "o-", color=COL["ub"], linewidth=2.1, markersize=5.5, label="N2pc AUROC (Left)")[0]
    l2 = ax2.plot(x, heog_adv, "D--", color=COL["veog"], linewidth=1.9, markersize=5.0, label=r"N2pc HEOG Adv-LOSO $R^2$ (Right)")[0]
    l3 = ax2.plot(x, heog_froz, "s:", color=COL["heog"], linewidth=1.7, markersize=4.5, label=r"N2pc HEOG Frozen $R^2$ (Right)")[0]
    ax.set_xticks(x); ax.set_xticklabels(cats, fontsize=7.0)
    ax.set_ylabel("Zero-Shot Held-Out N2pc AUROC", color=COL["ub"])
    ax2.set_ylabel(r"Zero-Shot N2pc HEOG Decodability ($R^2$)", color=COL["veog"])
    ax.set_ylim(max(0.50, min(means_n2) - 0.06), min(0.82, max(means_n2) + 0.08))
    ax2.set_ylim(min(min(heog_adv), min(heog_froz), -0.05) - 0.08, max(max(heog_adv), max(heog_froz)) + 0.25)
    ax.grid(axis="y", alpha=0.20, linewidth=0.6)
    ax.legend(handles=[l1, l2, l3], loc="upper right", fontsize=6.5)
    ax.set_title("Zero-Shot N2pc Transfer & Measured HEOG Erasure", loc="left", pad=8)
    _panel(ax, "C")

    _save(fig, "mi_fig5_sae_ocular_surgery")


# ---------------------------------------------------------------------------
# MI-Fig 6: 4-Stage Sparse MLP Transcoders & Exact VJP Attribution Graph
# ---------------------------------------------------------------------------

def make_mi_fig6() -> None:
    d = _load("pillar5_transcoder_attribution_graph.json")
    if not d:
        return

    fig = plt.figure(figsize=(13.8, 9.4), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.0])

    # Panel A: 4-Stage Single-Layer Sparse MLP Transcoder R^2 & Unseen AUROC
    ax = fig.add_subplot(gs[0, 0])
    tcm = d["transcoder_metrics"]
    st_keys = sorted(tcm.keys(), key=lambda s: int(s[1:]))
    x_a = np.arange(len(st_keys) + 2)
    vals_a = [tcm[k]["heldout_mlp_r2"] for k in st_keys] + [d["base_heldout_auroc"], d["replacement_heldout_auroc"]]
    cols_a = [COL["ub"]] * len(st_keys) + [COL["mvpa"], COL["alpha"]]
    ax.bar(x_a, vals_a, width=0.58, color=cols_a, edgecolor="#222222", linewidth=0.8)
    ax.axvline(len(st_keys) - 0.5, color="#666666", linestyle="--", linewidth=0.9, alpha=0.7)
    ax.set_xticks(x_a)
    ax.set_xticklabels([f"{k}\n" + r"MLP $R^2$" for k in st_keys] + ["Base UB\nAUROC", "4-Stage\nAUROC"], fontsize=7.6)
    ax.set_ylabel(r"Unseen N=8 $R^2$ / P300 AUROC (IID JumpReLU)")
    ax.set_ylim(0.0, 1.05)
    ax.grid(axis="y", alpha=0.22, linewidth=0.6)
    ax.set_title("4-Stage Sparse MLP Transcoder Replacement Faithfulness", loc="left", pad=8)
    _panel(ax, "A")

    # Panel B: Exact PyTorch VJP Causal Attribution Graph (N=32 Balanced -> All 30 Electrodes Normalized)
    ax = fig.add_subplot(gs[0, 1])
    stages = d["stages"]
    supernodes = ["P300_Evoked", "Motor_RT", "Tonic_Alpha", "Ocular_Blink", "Residual_Other"]
    sn_cols = {
        "P300_Evoked": COL["p300"],
        "Motor_RT": COL["rt"],
        "Tonic_Alpha": COL["alpha"],
        "Ocular_Blink": COL["veog"],
        "Residual_Other": COL["rand"],
    }
    in_regs = ["Parietal_P300", "Central_Motor", "Occipital_Visual", "Frontal_Ocular"]
    in_cols = {"Parietal_P300": COL["p300"], "Central_Motor": COL["rt"], "Occipital_Visual": COL["alpha"], "Frontal_Ocular": COL["veog"]}

    pos_map: dict[str, tuple[float, float]] = {}
    ys_sn = [4.0, 3.0, 2.0, 1.0, 0.0]
    ys_in = [3.5, 2.5, 1.5, 0.5]
    for r, yv in zip(in_regs, ys_in):
        pos_map[f"IN_{r}"] = (0.0, yv)
    for si, l in enumerate(stages):
        for sn, yv in zip(supernodes, ys_sn):
            pos_map[f"L{l:02d}_{sn}"] = (float(si + 1), yv)
    pos_map["OUT_P300_Logit"] = (5.0, 2.0)

    edges = d["graph_edges"]
    by_col: dict[float, list[dict]] = {}
    for e in edges:
        if e["src"] in pos_map and e["dst"] in pos_map:
            by_col.setdefault(pos_map[e["src"]][0], []).append(e)
    for cx, elist in by_col.items():
        wmax = max((e["weight"] for e in elist), default=1.0) + 1e-12
        for e in elist:
            wn = e["weight"] / wmax
            if wn < 0.08:
                continue
            x0, y0 = pos_map[e["src"]]
            x1, y1 = pos_map[e["dst"]]
            src_sn = e["src"].split("_", 1)[1]
            ecol = sn_cols.get(src_sn, in_cols.get(src_sn, "#666666"))
            ax.plot([x0, x1], [y0, y1], color=ecol, linewidth=0.5 + 3.6 * wn, alpha=0.18 + 0.62 * wn, zorder=1)

    node_attr = {n["id"]: n["abs_attribution"] for n in d["graph_nodes"]}
    max_na = max(node_attr.values(), default=1.0) + 1e-12
    for nid, (xv, yv) in pos_map.items():
        if nid.startswith("IN_"):
            rname = nid[3:]
            ax.scatter(xv, yv, s=160, color=in_cols[rname], edgecolor="#222222", linewidth=1.0, zorder=3)
            ax.text(xv - 0.14, yv, rname.replace("_", "\n"), ha="right", va="center", fontsize=6.8, fontweight="bold")
        elif nid == "OUT_P300_Logit":
            ax.scatter(xv, yv, s=220, marker="D", color=COL["ub"], edgecolor="#222222", linewidth=1.1, zorder=4)
            ax.text(xv + 0.14, yv, "P300\nLogit", ha="left", va="center", fontsize=7.4, fontweight="bold")
        else:
            sn = nid.split("_", 1)[1]
            sz = 65.0 + 210.0 * (node_attr.get(nid, 0.0) / max_na)
            ax.scatter(xv, yv, s=sz, color=sn_cols[sn], edgecolor="#222222", linewidth=0.9, zorder=3)

    ax.set_xlim(-1.08, 5.75)
    ax.set_ylim(-0.65, 5.20)
    ax.set_xticks([0, 1, 2, 3, 4, 5])
    ax.set_xticklabels(["Scalp\nInput", "L02\nMLP", "L05\nMLP", "L08\nMLP", "L11\nMLP", "Probe\nLogit"], fontsize=7.6)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    leg_sn = [mpatches.Patch(color=sn_cols[k], label=k.replace("_", " ")) for k in supernodes]
    ax.legend(handles=leg_sn, loc="upper center", ncol=3, fontsize=6.6, columnspacing=0.9)
    ax.set_title(r"Exact VJP Attribution Graph (N=32 Balanced $\to$ Logit)", loc="left", pad=8)
    _panel(ax, "B")

    # Panel C: Input Electrode Attribution Topomap (Strictly N=32 Balanced Cohort)
    ax = fig.add_subplot(gs[1, 0])
    ch_names = d["ch_names"]
    info = _make_mne_info(ch_names)
    e_attr = np.asarray([d["input_electrode_attribution"][c] for c in ch_names], dtype=np.float64)
    im_e, _ = mne.viz.plot_topomap(e_attr, info, axes=ax, show=False, cmap="magma", contours=4, sensors=True)
    cb = fig.colorbar(im_e, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label(r"Mean Input $|\nabla_x \mathrm{Logit} \odot x|$")
    ax.set_title("Replacement-Model Input Electrode Attribution", loc="left", pad=8)
    _panel(ax, "C")

    # Panel D: Strictly Zero-Shot Unseen-N=8 Circuit Faithfulness Curve (0% Floor to 100%)
    ax = fig.add_subplot(gs[1, 1])
    fc = d["faithfulness_curve"]
    rp = d["random_prune_control"]
    fracs = [0.35 if r["keep_frac"] == 0.0 else r["keep_frac"] * 100.0 for r in fc]
    recs = [r["incremental_mlp_recovery_frac"] * 100.0 for r in fc]
    aucs = [r["heldout_auroc"] for r in fc]
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False); ax2.spines["right"].set_visible(True)
    l1 = ax.plot(fracs, recs, "o-", color=COL["ub"], linewidth=2.2, markersize=5.8, label="Zero-Shot Attributed: 4-MLP Recovery (%)")[0]
    l2 = ax2.plot(fracs, aucs, "s--", color=COL["p300"], linewidth=1.9, markersize=5.2, label="Zero-Shot Attributed: Unseen AUROC")[0]
    rp_x = [r["keep_frac"] * 100.0 for r in rp]
    rp_y = [r["incremental_mlp_recovery_frac"] * 100.0 for r in rp]
    rp_sd = [r.get("incremental_mlp_recovery_sd", 0.0) * 100.0 for r in rp]
    l3 = ax.errorbar(rp_x, rp_y, yerr=rp_sd, fmt="X", markersize=7.5, color=COL["rand"], capsize=3, zorder=5, label=r"Random 5-Seed Control (Mean $\pm$ SD)")
    ax.axhline(100.0, color="#666666", linestyle=":", linewidth=0.9)
    ax.axhline(0.0, color="#888888", linestyle="-", linewidth=0.7, alpha=0.6)
    ax.set_xscale("log")
    ax.set_xticks([0.35, 1, 2, 5, 10, 25, 50, 100])
    ax.set_xticklabels(["0%\n(Floor)", "1%", "2%", "5%", "10%", "25%", "50%", "100%"])
    ax.set_xlabel("Percentage of 4-Stage Transcoder Features Kept (Log Scale)")
    ax.set_ylabel("Zero-Shot 4-MLP Circuit Recovery (%)", color=COL["ub"])
    ax2.set_ylabel("Unseen N=8 P300 AUROC", color=COL["p300"])
    ymin_r = min(min(recs), min(rp_y), -5.0)
    ymax_r = max(max(recs), 112.0)
    ax.set_ylim(ymin_r - 14.0, ymax_r + 18.0)
    ax2.set_ylim(min(aucs) - 0.05, max(aucs) + 0.05)
    ax.grid(True, alpha=0.22, linewidth=0.6)
    ax.legend(handles=[l1, l2, l3], loc="lower right", fontsize=6.7)
    ax.set_title("Zero-Shot Causal Circuit Faithfulness (Ranked N=32)", loc="left", pad=8)
    _panel(ax, "D")

    _save(fig, "mi_fig6_transcoder_attribution_graph")


# ---------------------------------------------------------------------------
# MI-Fig 7: Cross-Model Mechanistic Generalization (UB vs. REVE-Large vs. CBraMod)
# ---------------------------------------------------------------------------

def make_mi_fig7() -> None:
    d6 = _load("pillar6_cross_model_replication.json")
    d4 = _load("pillar4_matryoshka_sae_surgery.json")
    d3 = _load("pillar3_causal_patching_heads.json")
    if not d6:
        return

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.0), constrained_layout=True)

    # Panel A: Cross-Model Adversarial LOSO VEOG R^2 Across Oblique LEACE & INLP Rank Sweep
    ax = axes[0, 0]
    stages_x = ["Base", "LEACE\nr=2", "INLP\nr=2", "INLP\nr=8", "INLP\nr=16", "INLP\nr=32"]
    x_a = np.arange(len(stages_x))
    model_sources = []
    if d4:
        s4 = d4["zero_eog_ocular_surgery"]
        model_sources.append(("Universal-Brain (85M)", COL["ub"], "o-", [
            s4["base_unmodified"], s4["oblique_mahalanobis_leace_rank2"],
            s4["inlp_rank_sweep"]["2"], s4["inlp_rank_sweep"]["8"], s4["inlp_rank_sweep"]["16"], s4["inlp_rank_sweep"]["32"],
        ]))
    for mk, lbl, col, sty in [("reve_large", "REVE-Large (390M)", COL["reve"], "s-"), ("cbramod", "CBraMod (4.9M)", COL["cbramod"], "D-")]:
        if mk in d6:
            sm = d6[mk]["leace_and_inlp_ocular_erasure"]
            model_sources.append((lbl, col, sty, [
                sm["base"], sm["oblique_mahalanobis_leace_rank2"],
                sm["inlp_rank_sweep"]["2"], sm["inlp_rank_sweep"]["8"], sm["inlp_rank_sweep"]["16"], sm["inlp_rank_sweep"]["32"],
            ]))
    for lbl, col, sty, evlist in model_sources:
        ys_adv = [e["P3"]["veog"]["adversarial_loso_test_r2"] for e in evlist]
        ys_froz = [e["P3"]["veog"]["frozen_base_r2"] for e in evlist]
        ax.plot(x_a, ys_adv, sty, color=col, linewidth=2.1, markersize=5.5, label=f"{lbl} (Adv-LOSO)")
        ax.plot(x_a, ys_froz, ":", color=col, linewidth=1.4, alpha=0.65, label=f"{lbl} (Frozen)")
    ax.axhline(0.0, color="#444444", linewidth=0.8)
    ax.set_xticks(x_a); ax.set_xticklabels(stages_x, fontsize=7.6)
    ax.set_ylabel(r"Held-Out P3 VEOG Decodability ($R^2$)")
    ax.set_ylim(-0.18, 1.05)
    ax.grid(True, alpha=0.22, linewidth=0.6)
    ax.legend(loc="upper right", ncol=2, fontsize=6.4)
    ax.set_title("Cross-Model Linear Ocular Dimensionality (LEACE & INLP)", loc="left", pad=8)
    _panel(ax, "A")

    # Panel B: REVE-Large Controlled Net Causal Patching (22 Layers: P300 vs VEOG)
    ax = axes[0, 1]
    rv = d6["reve_large"]
    ls_rv = rv["dual_patching_p3"]["layers"]
    ax.plot(ls_rv, rv["dual_patching_p3"]["denoise_recovery_net"]["attn"], "o-", color=COL["p300"], linewidth=1.9, markersize=4.5, label="P300: Net Denoise Attn")
    ax.plot(ls_rv, rv["dual_patching_p3"]["noise_disruption_net"]["attn"], "o--", color=COL["p300"], alpha=0.65, linewidth=1.6, markersize=4.0, label="P300: Net Noise Attn")
    ax.plot(ls_rv, rv["dual_patching_veog"]["denoise_recovery_net"]["attn"], "D-", color=COL["veog"], linewidth=1.9, markersize=4.5, label="VEOG: Net Denoise Attn")
    ax.plot(ls_rv, rv["dual_patching_veog"]["noise_disruption_net"]["attn"], "D--", color=COL["veog"], alpha=0.65, linewidth=1.6, markersize=4.0, label="VEOG: Net Noise Attn")
    ax.axhline(0.0, color="#444444", linewidth=0.8)
    ax.set_xticks(ls_rv)
    ax.set_xlabel("REVE-Large Transformer Layer (0–21)")
    ax.set_ylabel("Controlled Net Causal Effect (Frac. of Gap)")
    ax.set_ylim(-0.10, 0.175)
    ax.grid(axis="y", alpha=0.22, linewidth=0.6)
    ax.legend(loc="upper left", ncol=2, fontsize=6.8)
    ax.set_title("REVE-Large Controlled Net Attention Patching", loc="left", pad=8)
    _panel(ax, "B")

    # Panel C: CBraMod Controlled Net Causal Patching (12 Criss-Cross Layers: Full Attn vs MLP)
    ax = axes[1, 0]
    cb = d6["cbramod"]
    ls_cb = cb["dual_patching_p3"]["layers"]
    ax.plot(ls_cb, cb["dual_patching_p3"]["denoise_recovery_net"]["attn"], "o-", color=COL["p300"], linewidth=1.9, markersize=4.5, label="P300: Net Denoise Attn")
    ax.plot(ls_cb, cb["dual_patching_p3"]["noise_disruption_net"]["attn"], "o--", color=COL["p300"], alpha=0.65, linewidth=1.6, markersize=4.0, label="P300: Net Noise Attn")
    ax.plot(ls_cb, cb["dual_patching_veog"]["denoise_recovery_net"]["attn"], "D-", color=COL["veog"], linewidth=1.9, markersize=4.5, label="VEOG: Net Denoise Attn")
    ax.plot(ls_cb, cb["dual_patching_veog"]["noise_disruption_net"]["attn"], "D--", color=COL["veog"], alpha=0.65, linewidth=1.6, markersize=4.0, label="VEOG: Net Noise Attn")
    ax.axhline(0.0, color="#444444", linewidth=0.8)
    ax.set_xticks(ls_cb)
    ax.set_xlabel("CBraMod Criss-Cross Transformer Layer (0–11)")
    ax.set_ylabel("Controlled Net Causal Effect (Frac. of Gap)")
    ax.set_ylim(-0.35, 0.31)
    ax.grid(axis="y", alpha=0.22, linewidth=0.6)
    ax.legend(loc="upper left", ncol=2, fontsize=6.8)
    ax.set_title("CBraMod Controlled Net Criss-Cross Patching", loc="left", pad=8)
    _panel(ax, "C")

    # Panel D: Register-Token vs. No-Register Attention-Sink Distributions (UB vs. REVE vs. CBraMod)
    ax = axes[1, 1]
    bins = np.linspace(0.0, 1.0, 26)
    if d3:
        ub_sinks = np.asarray(d3["ub_144heads"]["register_sink_mass"]).ravel()
        ax.hist(ub_sinks, bins=bins, density=True, alpha=0.45, color=COL["ub"], edgecolor=COL["ub"], linewidth=1.2, label=f"UB 4-Register Sink (144 H, max={ub_sinks.max():.2f})")
    rv_sinks = np.asarray(rv["attention_sink_audit"]["max_ch_sink_matrix"]).ravel()
    cb_sinks = np.asarray(cb["attention_sink_audit"]["max_ch_sink_matrix"]).ravel()
    ax.hist(rv_sinks, bins=bins, density=True, alpha=0.45, color=COL["reve"], edgecolor=COL["reve"], linewidth=1.2, label=f"REVE Max-Electrode Sink (418 H, max={rv_sinks.max():.2f})")
    ax.hist(cb_sinks, bins=bins, density=True, alpha=0.45, color=COL["cbramod"], edgecolor=COL["cbramod"], linewidth=1.2, label=f"CBraMod Max-Electrode Sink (48 H, max={cb_sinks.max():.2f})")
    ax.axvline(1.0 / 30.0, color="#444444", linestyle=":", linewidth=1.1, label="Uniform 30-Electrode Floor (0.033)")
    ax.set_xlabel("Per-Head Maximum Sink Attention Mass")
    ax.set_ylabel("Head Density")
    ax.set_xlim(0.0, 1.02)
    ax.grid(axis="y", alpha=0.22, linewidth=0.6)
    ax.legend(loc="upper right", fontsize=6.8)
    ax.set_title("Attention Sinks: Hidden Registers vs. Naked Electrodes", loc="left", pad=8)
    _panel(ax, "D")

    _save(fig, "mi_fig7_cross_model_generalization")


# ---------------------------------------------------------------------------
# MI-Fig 8: Inter-Modal Mechanistic Anatomy of Meta's 5-Modality Universal-Brain
# ---------------------------------------------------------------------------

def make_mi_fig8() -> None:
    d = _load("pillar7_multimodal_ubm_anatomy.json")
    if not d:
        return

    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.2), constrained_layout=True)
    mods = d["modalities"]
    mlbls = [m.upper() if m != "fmri" else "fMRI" for m in mods]
    mlbls = ["fNIRS" if x == "FNIRS" else ("iEEG" if x == "IEEG" else x) for x in mlbls]

    # Panel A: 5x5 Top-20 Principal Subspace Enrichment vs Random Null (annotated with Embed Cosine in parens!)
    ax = axes[0, 0]
    sub20 = d["subspace_overlap_top20_5x5"]
    ecos = np.asarray(d["modality_embed_cosine_5x5"], dtype=np.float64)
    mat_enr = np.zeros((5, 5), dtype=np.float64)
    for i, ma in enumerate(mods):
        for j, mb in enumerate(mods):
            mat_enr[i, j] = sub20[ma][mb]["enrichment_vs_null"]
    # Mask diagonal for color scaling so off-diagonal cross-modal enrichments pop cleanly
    off_vals = mat_enr[~np.eye(5, dtype=bool)]
    vmax_a = max(float(off_vals.max()) * 1.15, 3.0)
    disp = mat_enr.copy()
    np.fill_diagonal(disp, np.nan)
    cmap_a = plt.cm.viridis.copy()
    cmap_a.set_bad(color="#ECEFF1")
    im = ax.imshow(disp, cmap=cmap_a, vmin=0.0, vmax=vmax_a, aspect="auto")
    ax.set_xticks(range(5)); ax.set_yticks(range(5))
    ax.set_xticklabels(mlbls, fontsize=8.2, fontweight="bold")
    ax.set_yticklabels(mlbls, fontsize=8.2, fontweight="bold")
    for i in range(5):
        for j in range(5):
            if i == j:
                ax.text(j, i, "Self\n(1.00)", ha="center", va="center", fontsize=6.6, color="#333333", fontweight="bold")
            else:
                v = mat_enr[i, j]
                c_txt = "black" if v > vmax_a * 0.60 else "white"
                ax.text(j, i, f"{v:.2f}x\n(cos {ecos[i,j]:+.2f})", ha="center", va="center", fontsize=6.5, color=c_txt)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label("Subspace Enrichment vs. Random (1.0x = Orthog.)")
    ax.set_title("5-Modality Input Subspace Overlap & Embed Cosine", loc="left", pad=8)
    _panel(ax, "A")

    # Panel B: 3-Modality Electrophysiology Linear conv0 Parseval FFT (EEG vs MEG vs iEEG)
    ax = axes[0, 1]
    ec0 = d["ephys_conv0_spectroscopy"]
    ax.axvspan(0.5, 8.0, color=COL["p300"], alpha=0.10, label="ERP Delta/Theta (0.5–8 Hz)")
    ax.axvspan(62.0, 95.0, color=COL["veog"], alpha=0.09, label="High-Gamma (62–95 Hz)")
    for em, lbl, col, ls in [
        ("eeg", "UB EEG conv0 (128x9)", COL["ub"], "-"),
        ("meg", "UB MEG conv0 (128x9)", COL["p300"], "--"),
        ("ieeg", "UB iEEG conv0 (128x9)", COL["alpha"], "-."),
    ]:
        f = np.asarray(ec0[em]["freqs_hz"])[1:-1]
        sp = np.asarray(ec0[em]["mean_spectrum"])[1:-1] * 100.0
        ax.plot(f, sp, linestyle=ls, color=col, linewidth=2.1, label=lbl)
    ax.set_xlim(1, 98)
    ax.set_ylim(0.0, max(max(ec0[m]["mean_spectrum"][1:-1]) for m in ("eeg", "meg", "ieeg")) * 138.0)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Mean Linear conv0 Power (%/bin)")
    ax.grid(axis="y", alpha=0.22, linewidth=0.6)
    ax.legend(loc="lower right", ncol=2, fontsize=6.9)
    ax.set_title("Shared Inverse-1/f Whitening Across Ephys Stems", loc="left", pad=8)
    _panel(ax, "B")

    # Panel C: 144-Head Attention Routing Shift (JSD Bits): e_fMRI Embed Swap vs. Full MEG-Stem Swap!
    sub_c = axes[1, 0].get_subplotspec().subgridspec(1, 2, wspace=0.22)
    axes[1, 0].remove()
    sw = d["live_modality_swap_interventions"]
    jsd_fmri = np.asarray(sw["swap_embed_fmri"]["attn_jsd_144"]) * 1e4  # x10^-4 bits (tiny embed effect!)
    jsd_mstem = np.asarray(sw["swap_full_meg_stem"]["attn_jsd_144"])    # bits (up to 0.50 bits!)
    for idx, (jm, ttl, cbl) in enumerate([
        (jsd_fmri, r"e_fMRI Swap ($\times 10^{-4}$ bits)", r"JSD ($\times 10^{-4}$ bits)"),
        (jsd_mstem, r"Full MEG-Stem Swap (bits)", "JSD (bits)"),
    ]):
        ax_j = fig.add_subplot(sub_c[0, idx])
        im_j = ax_j.imshow(jm, origin="lower", cmap="inferno", vmin=0.0, vmax=float(jm.max()) * 1.02, aspect="auto")
        ax_j.set_xlabel("Attention Head Index")
        if idx == 0:
            ax_j.set_ylabel("Layer Index")
            ax_j.text(-0.26, 1.13, "C", transform=ax_j.transAxes, fontsize=12.5, fontweight="bold", va="top", ha="left")
        ax_j.set_xticks([0, 3, 6, 9, 11]); ax_j.set_yticks([0, 3, 6, 9, 11])
        ax_j.set_title(ttl, fontsize=8.6, fontweight="bold", pad=6)
        cb_j = fig.colorbar(im_j, ax=ax_j, fraction=0.055, pad=0.04)
        cb_j.ax.tick_params(labelsize=6.7)

    # Panel D: Live Causal Modality-Swap & Full MEG-Stem Transfer on Real ERP CORE P3 (Unseen N=8)
    ax = axes[1, 1]
    cond_keys = ["base_eeg", "swap_embed_meg", "swap_embed_ieeg", "swap_embed_fmri", "swap_embed_fnirs", "swap_embed_zero", "swap_full_meg_stem"]
    cond_lbls = ["Base\nEEG", "e_MEG\nSwap", "e_iEEG\nSwap", "e_fMRI\nSwap", "e_fNIRS\nSwap", "Zero\nEmbed", "Full MEG\nStem"]
    xd = np.arange(len(cond_keys))
    wd = 0.27
    ax.bar(xd - wd, [sw[k]["p3_retrained_auroc_submean"] for k in cond_keys], width=wd * 0.9, color=COL["p300"], label="Retrained P3 AUROC")
    ax.bar(xd, [sw[k]["p3_frozen_eeg_probe_auroc_submean"] for k in cond_keys], width=wd * 0.9, color=COL["ub"], label="Frozen EEG-Probe P3 AUROC")
    ax.bar(xd + wd, [sw[k]["debiased_cka_mean_vs_eeg"] for k in cond_keys], width=wd * 0.9, color=COL["alpha"], label=r"Debiased $\mathrm{HSIC}_1$ CKA")
    ax.axhline(0.5, color="#666666", linestyle=":", linewidth=0.9)
    ax.set_xticks(xd); ax.set_xticklabels(cond_lbls, fontsize=7.1)
    ax.set_ylabel("Unseen N=8 AUROC / Debiased CKA")
    ax.set_ylim(0.0, 1.18)
    ax.grid(axis="y", alpha=0.22, linewidth=0.6)
    ax.legend(loc="upper right", ncol=3, fontsize=6.4, columnspacing=0.6)
    ax.set_title("Live Causal Modality-Swap & MEG-Stem Transfer (P3)", loc="left", pad=8)
    _panel(ax, "D")

    _save(fig, "mi_fig8_multimodal_ubm_anatomy")


# ---------------------------------------------------------------------------
# MI-Fig 9: Patching Controls (OOD Artifact vs Net), Cross-Model MLP Dominance & Scalp Routing
# ---------------------------------------------------------------------------

def make_mi_fig9() -> None:
    d3 = _load("pillar3_causal_patching_heads.json")
    d6 = _load("pillar6_cross_model_replication.json")
    if not d3 or not d6:
        return

    fig = plt.figure(figsize=(14.2, 9.5), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.05])

    # Panel A: Why Same-Class Swap Controls Matter — Raw vs Same-Class Control vs Net (UB Attn P300 & VEOG)
    sub_a = gs[0, 0].subgridspec(2, 1, hspace=0.14)
    ls = np.arange(12)
    p3 = d3["ub_patching_p3"]
    vg = d3["ub_patching_veog"]

    ax1 = fig.add_subplot(sub_a[0, 0])
    ax1.plot(ls, p3["denoise_recovery_raw"]["attn"], "o--", color=COL["rand"], linewidth=1.6, markersize=4.0, label="Raw Denoise")
    ax1.plot(ls, p3["denoise_same_class_ctrl"]["attn"], "^:", color=COL["heog"], linewidth=1.7, markersize=4.2, label="Same-Class OOD Ctrl")
    ax1.plot(ls, p3["denoise_recovery_net"]["attn"], "s-", color=COL["p300"], linewidth=2.2, markersize=4.6, label="Controlled Net Effect")
    ax1.axhline(0.0, color="#444444", linewidth=0.8)
    ax1.set_xticks(ls); ax1.set_xticklabels([])
    ax1.set_ylabel("P300 Attn\n(Frac. Gap)", fontsize=8.0)
    ax1.set_ylim(-0.12, 0.42)
    ax1.grid(axis="y", alpha=0.22, linewidth=0.6)
    ax1.legend(loc="upper left", ncol=3, fontsize=6.7, columnspacing=0.8)
    ax1.set_title("Same-Class Swap Control Dissects OOD Artifacts from True Circuits", loc="left", pad=8)
    ax1.text(-0.11, 1.18, "A", transform=ax1.transAxes, fontsize=12.5, fontweight="bold", va="top", ha="left")

    ax2 = fig.add_subplot(sub_a[1, 0])
    ax2.plot(ls, vg["denoise_recovery_raw"]["attn"], "o--", color=COL["rand"], linewidth=1.6, markersize=4.0, label="Raw Denoise")
    ax2.plot(ls, vg["denoise_same_class_ctrl"]["attn"], "^:", color=COL["heog"], linewidth=1.7, markersize=4.2, label="Same-Class OOD Ctrl")
    ax2.plot(ls, vg["denoise_recovery_net"]["attn"], "D-", color=COL["veog"], linewidth=2.2, markersize=4.6, label="Controlled Net Effect")
    ax2.axhline(0.0, color="#444444", linewidth=0.8)
    ax2.set_xticks(ls)
    ax2.set_xlabel("Universal-Brain Transformer Layer")
    ax2.set_ylabel("VEOG Attn\n(Frac. Gap)", fontsize=8.0)
    ax2.set_ylim(-0.10, 0.34)
    ax2.grid(axis="y", alpha=0.22, linewidth=0.6)
    ax2.legend(loc="upper left", ncol=3, fontsize=6.7, columnspacing=0.8)

    # Panel B: Cross-Architecture MLP Dominance (Net Denoising & Noising Across UB, REVE-Large, CBraMod)
    ax = fig.add_subplot(gs[0, 1])
    x_ub = np.arange(12) / 11.0
    rv = d6["reve_large"]
    cb = d6["cbramod"]
    x_rv = np.asarray(rv["dual_patching_p3"]["layers"]) / float(rv["n_layers"] - 1)
    x_cb = np.asarray(cb["dual_patching_p3"]["layers"]) / float(cb["n_layers"] - 1)

    ax.plot(x_ub, p3["denoise_recovery_net"]["mlp"], "o-", color=COL["ub"], linewidth=2.0, markersize=4.5, label="UB P300 MLP (Net Denoise)")
    ax.plot(x_ub, p3["noise_disruption_net"]["mlp"], "o--", color=COL["ub"], alpha=0.55, linewidth=1.5, markersize=3.8, label="UB P300 MLP (Net Noise)")
    ax.plot(x_rv, rv["dual_patching_p3"]["denoise_recovery_net"]["mlp"], "s-", color=COL["reve"], linewidth=2.0, markersize=4.5, label="REVE-Large P300 MLP (Denoise)")
    ax.plot(x_rv, rv["dual_patching_p3"]["noise_disruption_net"]["mlp"], "s--", color=COL["reve"], alpha=0.55, linewidth=1.5, markersize=3.8, label="REVE-Large P300 MLP (Noise)")
    ax.plot(x_cb, cb["dual_patching_p3"]["denoise_recovery_net"]["mlp"], "D-", color=COL["cbramod"], linewidth=2.0, markersize=4.5, label="CBraMod P300 MLP (Denoise)")
    ax.plot(x_cb, cb["dual_patching_p3"]["noise_disruption_net"]["mlp"], "D--", color=COL["cbramod"], alpha=0.55, linewidth=1.5, markersize=3.8, label="CBraMod P300 MLP (Noise)")
    ax.axhline(0.0, color="#444444", linewidth=0.8)
    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(-0.24, 1.08)
    ax.set_xlabel("Normalized Transformer Layer Depth (0 = Layer 0, 1 = Final Layer)")
    ax.set_ylabel("Controlled Net MLP Causal Effect (Frac. Gap)")
    ax.grid(True, alpha=0.22, linewidth=0.6)
    ax.legend(loc="upper right", ncol=2, fontsize=6.6)
    ax.set_title("Cross-Model MLP Dominance for P300 (REVE & CBraMod L00 > 86%)", loc="left", pad=8)
    _panel(ax, "B")

    # Panel C: 4 Scalp Attention-Inflow Topomaps (UB Top P3 Head, UB Top VEOG Head, REVE Global, CBraMod Global)
    sub_c = gs[1, 0].subgridspec(1, 4, wspace=0.14)
    ch_names = d3["ch_names"]
    info = _make_mne_info(ch_names)
    h144 = d3["ub_144heads"]
    t_p3 = h144["top_p3_heads"][0]
    t_vg = h144["top_veog_heads"][0]
    topo_specs = [
        ([h144["top_p3_head_elec_inflow"][c] for c in ch_names], f"UB Top P300\nL{t_p3[0]}H{t_p3[1]} (+{t_p3[2]*100:.1f}%)", "Blues"),
        ([h144["top_veog_head_elec_inflow"][c] for c in ch_names], f"UB Top VEOG\nL{t_vg[0]}H{t_vg[1]} (+{t_vg[2]*100:.1f}%)", "Reds"),
        ([rv["attention_sink_audit"]["global_electrode_inflow"][c] for c in ch_names], "REVE-Large\nGlobal (418H)", "Purples"),
        ([cb["attention_sink_audit"]["global_electrode_inflow"][c] for c in ch_names], "CBraMod\nGlobal (48H)", "YlOrBr"),
    ]
    for idx, (vec_l, ttl, cmap_t) in enumerate(topo_specs):
        ax_t = fig.add_subplot(sub_c[0, idx])
        mne.viz.plot_topomap(np.asarray(vec_l, dtype=np.float64), info, axes=ax_t, show=False, cmap=cmap_t, contours=3, sensors=True)
        ax_t.set_title(ttl, fontsize=7.8, fontweight="bold", pad=4)
        if idx == 0:
            ax_t.text(-0.34, 1.24, "C", transform=ax_t.transAxes, fontsize=12.5, fontweight="bold", va="top", ha="left")

    # Panel D: Layerwise Per-Trial Spatial Attention Entropy Across Depth (UB vs REVE-Large vs CBraMod)
    ax = fig.add_subplot(gs[1, 1])
    ub_ent = np.asarray(h144["spatial_entropy_pertrial"])  # (12, 12)
    rv_ent = np.asarray(rv["attention_sink_audit"]["entropy_matrix"])  # (22, 19)
    cb_ent = np.asarray(cb["attention_sink_audit"]["entropy_matrix"])  # (12, 4)

    for xs_e, mat_e, lbl, col in [
        (np.linspace(0, 1, ub_ent.shape[0]), ub_ent, "Universal-Brain (12L x 12H, +4 Regs)", COL["ub"]),
        (np.linspace(0, 1, rv_ent.shape[0]), rv_ent, "REVE-Large (22L x 19H, No Regs)", COL["reve"]),
        (np.linspace(0, 1, cb_ent.shape[0]), cb_ent, "CBraMod (12L x 4H Spatial, No Regs)", COL["cbramod"]),
    ]:
        mu_e = mat_e.mean(axis=1)
        sd_e = mat_e.std(axis=1)
        ax.plot(xs_e, mu_e, "o-", color=col, linewidth=2.0, markersize=4.2, label=lbl)
        ax.fill_between(xs_e, mu_e - sd_e, mu_e + sd_e, color=col, alpha=0.14)
    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(0.35, 1.05)
    ax.set_xlabel("Normalized Transformer Layer Depth")
    ax.set_ylabel(r"Normalized Per-Trial Attention Entropy ($\mathbb{E}[H(A_i)] / \log N$)")
    ax.grid(True, alpha=0.22, linewidth=0.6)
    ax.legend(loc="lower right", fontsize=7.1)
    ax.set_title("Per-Trial Spatial Attention Entropy Across Depth (Mean ± SD)", loc="left", pad=8)
    _panel(ax, "D")

    _save(fig, "mi_fig9_patching_controls_and_anatomy")


# ---------------------------------------------------------------------------
# MI-Fig 10: Deep 5-Modality Weight Specialization (Heads, MLPs, & Shared Registers)
# ---------------------------------------------------------------------------

def make_mi_fig10() -> None:
    d7 = _load("pillar7_multimodal_ubm_anatomy.json")
    d3 = _load("pillar3_causal_patching_heads.json")
    if not d7:
        return

    fig = plt.figure(figsize=(14.0, 9.4), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.05])
    mods = d7["modalities"]
    m_cols = {"eeg": COL["ub"], "meg": COL["p300"], "ieeg": COL["alpha"], "fmri": COL["reve"], "fnirs": COL["luna"]}
    m_lbls = {"eeg": "EEG", "meg": "MEG", "ieeg": "iEEG", "fmri": "fMRI", "fnirs": "fNIRS"}

    # Panel A: 12x12 Weight-Space Ephys/Hemodynamic Subspace Preference Ratio Across All 144 Heads
    ax = fig.add_subplot(gs[0, 0])
    eh = np.asarray(d7["head_ephys_vs_hemo_ratio_144"], dtype=np.float64)
    log2_eh = np.log2(np.clip(eh, 1e-4, 1e4))
    vlim_e = max(float(np.abs(log2_eh).max()), 0.15)
    im = ax.imshow(log2_eh, origin="lower", cmap="PuOr_r", vmin=-vlim_e, vmax=vlim_e, aspect="auto")
    ax.set_xticks([0, 3, 6, 9, 11]); ax.set_yticks([0, 3, 6, 9, 11])
    ax.set_xlabel("Attention Head Index")
    ax.set_ylabel("Universal-Brain Layer Index")
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label(r"$\log_2(\mathrm{Ephys} / \mathrm{Hemo})$ Weight Subspace Gain")
    ax.set_title("144-Head Weight Specialization: Ephys vs. Hemodynamics", loc="left", pad=8)
    _panel(ax, "A")

    # Panel B: Layerwise 5-Modality Input Subspace Gain Through UB's 12 MLPs & 12 Attention Blocks
    ax = fig.add_subplot(gs[0, 1])
    ls = np.arange(12)
    h_sub = d7["head_weight_subspace_gain"]
    m_sub = d7["mlp_weight_subspace_gain"]
    for m in mods:
        # Plot normalized gain relative to layer-mean across all 5 modalities so curves compare cleanly
        ax.plot(ls, np.asarray(h_sub[m]).mean(axis=1), "o-", color=m_cols[m], linewidth=2.0, markersize=4.2, label=f"{m_lbls[m]} Attn")
        ax.plot(ls, np.asarray(m_sub[m]), "s--", color=m_cols[m], alpha=0.58, linewidth=1.4, markersize=3.4, label=f"{m_lbls[m]} MLP")
    ax.set_xticks(ls)
    ax.set_ylim(0.05, 1.85)
    ax.set_xlabel("Universal-Brain Transformer Layer")
    ax.set_ylabel(r"Mean RMSNorm-Scaled Subspace Gain ($\|W U_m\|_F / \sqrt{k}$)")
    ax.grid(True, alpha=0.22, linewidth=0.6)
    ax.legend(loc="center", bbox_to_anchor=(0.50, 0.37), ncol=5, fontsize=6.3, columnspacing=0.6, handlelength=1.4)
    ax.set_title("5-Modality Input Subspace Coupling Across Depth (Attn & MLP)", loc="left", pad=8)
    _panel(ax, "B")

    # Panel C: Shared Register-Token Alignment with 5 Modalities & Live Register-Sink Shift Under Swaps
    sub_c = gs[1, 0].subgridspec(1, 2, width_ratios=[1.0, 1.25], wspace=0.28)
    ax_c1 = fig.add_subplot(sub_c[0, 0])
    rm_cos = np.asarray(d7["register_vs_modality_embed_cosine_4x5"], dtype=np.float64)
    vlim_r = max(float(np.abs(rm_cos).max()), 0.20)
    im_r = ax_c1.imshow(rm_cos, cmap="RdBu_r", vmin=-vlim_r, vmax=vlim_r, aspect="auto")
    ax_c1.set_xticks(range(5)); ax_c1.set_xticklabels([m_lbls[m] for m in mods], rotation=35, ha="right", fontsize=7.4)
    ax_c1.set_yticks(range(4)); ax_c1.set_yticklabels([f"Reg {i}" for i in range(4)], fontsize=7.6)
    for r_i in range(4):
        for c_i in range(5):
            v = rm_cos[r_i, c_i]
            ax_c1.text(c_i, r_i, f"{v:+.2f}", ha="center", va="center", fontsize=6.4, color="white" if abs(v) > vlim_r * 0.6 else "black")
    ax_c1.set_title("Register–Modality Cosine", fontsize=8.8, fontweight="bold", pad=6)
    ax_c1.text(-0.28, 1.13, "C", transform=ax_c1.transAxes, fontsize=12.5, fontweight="bold", va="top", ha="left")

    ax_c2 = fig.add_subplot(sub_c[0, 1])
    sw = d7["live_modality_swap_interventions"]
    sw_keys = ["base_eeg", "swap_embed_meg", "swap_embed_ieeg", "swap_embed_fmri", "swap_embed_fnirs", "swap_embed_zero", "swap_full_meg_stem"]
    sw_lbls = ["EEG", "e_MEG", "e_iEEG", "e_fMRI", "e_fNIRS", "Zero", "MEG\nStem"]
    rs_vals = [sw[k]["register_sink_mean"] for k in sw_keys]
    vg_froz = [sw[k]["veog_frozen_eeg_probe_r2"] for k in sw_keys]
    xc2 = np.arange(len(sw_keys))
    ax_c2.bar(xc2, rs_vals, width=0.58, color=[COL["ub"], COL["p300"], COL["alpha"], COL["reve"], COL["luna"], COL["rand"], "#2E4053"], edgecolor="#222222", linewidth=0.7)
    ax_c2.axhline(rs_vals[0], color="#444444", linestyle="--", linewidth=0.9)
    ax_c2.set_xticks(xc2); ax_c2.set_xticklabels(sw_lbls, fontsize=6.8)
    ax_c2.set_ylabel("Mean 144-Head Register Sink Mass")
    ax_c2.set_ylim(0.0, max(rs_vals) * 1.25)
    ax_c2.grid(axis="y", alpha=0.22, linewidth=0.6)
    ax_c2.set_title("Live Register Sink Under Swaps", fontsize=8.8, fontweight="bold", pad=6)

    # Panel D: 144-Head Multimodal Switch Scatter (EEG->fMRI Attention JSD vs Pillar 3 Register Sink Mass)
    ax = fig.add_subplot(gs[1, 1])
    jsd_fmri = np.asarray(sw["swap_embed_fmri"]["attn_jsd_144"]).ravel()
    jsd_meg = np.asarray(sw["swap_embed_meg"]["attn_jsd_144"]).ravel()
    layers_f = np.repeat(np.arange(12), 12)
    if d3:
        reg_s = np.asarray(d3["ub_144heads"]["register_sink_mass"]).ravel()
        sc = ax.scatter(reg_s, jsd_fmri, c=layers_f, s=30 + 600 * jsd_meg, cmap="viridis", alpha=0.84, edgecolors="#222222", linewidths=0.5)
        ax.set_xlabel("Empirical EEG Register-Token Sink Mass (Pillar 3)")
    else:
        sc = ax.scatter(jsd_meg, jsd_fmri, c=layers_f, s=42, cmap="viridis", alpha=0.84, edgecolors="#222222", linewidths=0.5)
        ax.set_xlabel(r"EEG $\to$ MEG Attention JSD (bits)")
    cb = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label("Transformer Layer")
    ax.set_ylabel(r"EEG $\to$ fMRI Modality-Swap Attention JSD (bits)")
    ax.grid(True, alpha=0.22, linewidth=0.6)
    ax.set_title("Modality-Gated Switch Heads vs. Register Sinks (Size = MEG JSD)", loc="left", pad=8)
    _panel(ax, "D")

    _save(fig, "mi_fig10_multimodal_heads_mlps_registers")


# ---------------------------------------------------------------------------
# MI-Fig 11: Cross-Model Trajectories, Cross-Task Biometrics, Self-CKA & SAE/VJP Details
# ---------------------------------------------------------------------------

def make_mi_fig11() -> None:
    d2 = _load("pillar2_residual_stream_platonic.json")
    d4 = _load("pillar4_matryoshka_sae_surgery.json")
    d5 = _load("pillar5_transcoder_attribution_graph.json")
    if not d2:
        return

    fig = plt.figure(figsize=(14.4, 9.6), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.05])
    tr = d2["trajectories"]

    # Panel A: Cross-Model VEOG Blink & Canonical Pz P300 RidgeCV R^2 Across All 5 Models
    ax = fig.add_subplot(gs[0, 0])
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False); ax2.spines["right"].set_visible(True)
    handles_a = []
    for mk, lbl, col, ls in [
        ("ub_base", "UB Pre", COL["ub"], "-"),
        ("ub_base_rand", "UB Rand", COL["ub"], "--"),
        ("reve_large", "REVE Pre", COL["reve"], "-"),
        ("reve_large_rand", "REVE Rand", COL["reve"], "--"),
        ("cbramod", "CBraMod", COL["cbramod"], "-"),
    ]:
        if mk not in tr:
            continue
        xs = [r["depth_frac"] for r in tr[mk]]
        a_v = 0.55 if "rand" in mk else 1.0
        h_v = ax.plot(xs, [r["veog_blink_r2"] for r in tr[mk]], marker="o", markersize=3.8, linestyle=ls, color=col, alpha=a_v, linewidth=1.9, label=f"{lbl} (VEOG)")[0]
        ax2.plot(xs, [r["pz_erp_r2"] for r in tr[mk]], marker="v", markersize=3.5, linestyle=":", color=col, alpha=a_v * 0.85, linewidth=1.4)
        handles_a.append(h_v)
    handles_a.append(plt.Line2D([0], [0], color="#333333", linestyle=":", marker="v", markersize=4, label=r"Dotted = Pz $R^2$ (Right)"))
    ax.set_xlim(-0.03, 1.03); ax.set_ylim(0.0, 0.98)
    ax2.set_ylim(-0.02, 0.45)
    ax.set_xlabel("Normalized Transformer Depth")
    ax.set_ylabel(r"Cross-Subject VEOG Blink RidgeCV $R^2$ (Solid/Dashed)")
    ax2.set_ylabel(r"Canonical Pz P300 RidgeCV $R^2$ (Dotted)")
    ax.grid(axis="y", alpha=0.22, linewidth=0.6)
    ax.legend(handles=handles_a, loc="lower left", ncol=2, fontsize=6.6, frameon=True, facecolor="white", framealpha=0.90, edgecolor="none")
    ax.set_title("Cross-Model Ocular & Canonical Pz Trajectories (RidgeCV)", loc="left", pad=8)
    _panel(ax, "A")

    # Panel B: Within-Task (P3) vs. Cross-Task (P3 -> N2pc) 40-Way Biometric Transfer Across All 5 Models
    ax = fig.add_subplot(gs[0, 1])
    xt_map = d2.get("cross_task_subject_id_p3_to_n2pc", {})
    m_order = [m for m in ["ub_base", "ub_base_rand", "reve_large", "reve_large_rand", "cbramod"] if m in tr]
    m_names = {"ub_base": "UB\nPre", "ub_base_rand": "UB\nRand", "reve_large": "REVE\nPre", "reve_large_rand": "REVE\nRand", "cbramod": "CBraMod\nPre"}
    xb = np.arange(len(m_order))
    wb = 0.36
    within_v = [tr[m][-1]["subject_id_40way_acc"] for m in m_order]
    cross_v = [xt_map.get(m, 0.0) for m in m_order]
    ax.bar(xb - wb / 2, within_v, width=wb * 0.9, color=COL["subid"], label="Within-Run P3 (5-Fold)")
    ax.bar(xb + wb / 2, cross_v, width=wb * 0.9, color=COL["ub"], label=r"Cross-Run Transfer (P3 $\to$ N2pc)")
    ax.axhline(1.0 / 40.0, color="#666666", linestyle=":", linewidth=1.0, label="40-Way Chance (2.5%)")
    ax.set_xticks(xb); ax.set_xticklabels([m_names[m] for m in m_order], fontsize=7.8)
    ax.set_ylabel("40-Way Participant Identification Accuracy")
    ax.set_ylim(0.0, 1.15)
    ax.grid(axis="y", alpha=0.22, linewidth=0.6)
    ax.legend(loc="upper right", fontsize=7.1)
    ax.set_title("Biometric Persistence: Within-Run vs. Cross-Task Transfer", loc="left", pad=8)
    _panel(ax, "B")

    # Panel C: Self-Layer Representation Drift (Debiased HSIC_1 Layer x Layer CKA for UB & REVE-Large)
    sub_c = gs[1, 0].subgridspec(1, 2, wspace=0.22)
    for idx, (skey, ttl) in enumerate([("self_layer_cka_ub_base", "UB Self-Layer CKA"), ("self_layer_cka_reve_large", "REVE Self-Layer CKA")]):
        ax_s = fig.add_subplot(sub_c[0, idx])
        sd_cka = d2.get(skey, {})
        if sd_cka:
            mat_s = np.asarray(sd_cka["matrix"], dtype=np.float64)
            ls_s = sd_cka["layers"]
            im_s = ax_s.imshow(mat_s, origin="lower", cmap="magma", vmin=0.0, vmax=1.0, aspect="auto")
            t_pos = np.linspace(0, len(ls_s) - 1, min(5, len(ls_s)), dtype=int)
            ax_s.set_xticks(t_pos); ax_s.set_xticklabels([f"L{ls_s[i]}" for i in t_pos], fontsize=7.0)
            ax_s.set_yticks(t_pos); ax_s.set_yticklabels([f"L{ls_s[i]}" for i in t_pos], fontsize=7.0)
            ax_s.set_xlabel("Layer")
            if idx == 0:
                ax_s.set_ylabel("Layer")
                ax_s.text(-0.28, 1.13, "C", transform=ax_s.transAxes, fontsize=12.5, fontweight="bold", va="top", ha="left")
            ax_s.set_title(ttl, fontsize=8.8, fontweight="bold", pad=6)
            cb_s = fig.colorbar(im_s, ax=ax_s, fraction=0.055, pad=0.04)
            cb_s.ax.tick_params(labelsize=6.8)

    # Panel D: SAE Ocular Clamp Dose-Response Curve (K = 0..128) + Signed Stagewise Transcoder Supernodes
    sub_d = gs[1, 1].subgridspec(1, 2, wspace=0.30)
    ax_d1 = fig.add_subplot(sub_d[0, 0])
    if d4:
        s4 = d4["zero_eog_ocular_surgery"]
        ks = [0, 8, 16, 32, 64, 128]
        b0 = s4["base_unmodified"]["P3"]["veog"]
        oc_f = [b0["frozen_base_r2"]] + [s4["ocular_clamp"][str(k)]["P3"]["veog"]["frozen_base_r2"] for k in ks[1:]]
        oc_a = [b0["adversarial_loso_test_r2"]] + [s4["ocular_clamp"][str(k)]["P3"]["veog"]["adversarial_loso_test_r2"] for k in ks[1:]]
        rn_a = [b0["adversarial_loso_test_r2"]] + [s4["random_clamp_control"][str(k)]["P3"]["veog"]["adversarial_loso_test_r2"] for k in ks[1:]]
        ax_d1.plot(ks, oc_a, "o-", color=COL["veog"], linewidth=2.0, markersize=4.5, label="Ocular Adv-LOSO")
        ax_d1.plot(ks, oc_f, "s-", color=COL["heog"], linewidth=1.8, markersize=4.2, label="Ocular Frozen")
        ax_d1.plot(ks, rn_a, "^--", color=COL["rand"], linewidth=1.5, markersize=4.0, label="Rand Adv-LOSO")
        ax_d1.set_xlabel("Clamped SAE Latents (K)")
        ax_d1.set_ylabel(r"P3 VEOG $R^2$")
        ax_d1.set_ylim(min(min(oc_f), min(oc_a), min(rn_a)) - 0.12, max(max(oc_a), max(rn_a)) + 0.08)
        ax_d1.grid(True, alpha=0.22, linewidth=0.6)
        ax_d1.legend(loc="lower left", fontsize=6.2)
    ax_d1.set_title("SAE Clamp Dose–Response", fontsize=8.8, fontweight="bold", pad=6)
    ax_d1.text(-0.28, 1.13, "D", transform=ax_d1.transAxes, fontsize=12.5, fontweight="bold", va="top", ha="left")

    ax_d2 = fig.add_subplot(sub_d[0, 1])
    if d5:
        stages = d5["stages"]
        sn_list = ["P300_Evoked", "Motor_RT", "Tonic_Alpha", "Ocular_Blink"]
        sn_cols = {"P300_Evoked": COL["p300"], "Motor_RT": COL["rt"], "Tonic_Alpha": COL["alpha"], "Ocular_Blink": COL["veog"]}
        nmap = {n["id"]: n.get("signed_attribution", 0.0) for n in d5["graph_nodes"]}
        xs_s = np.arange(len(stages))
        ws = 0.20
        for si, sn in enumerate(sn_list):
            vals = [nmap.get(f"L{l:02d}_{sn}", 0.0) * 1000.0 for l in stages]
            ax_d2.bar(xs_s + (si - 1.5) * ws, vals, width=ws * 0.9, color=sn_cols[sn], label=sn.split("_")[0])
        ax_d2.axhline(0.0, color="#444444", linewidth=0.8)
        ax_d2.set_xticks(xs_s); ax_d2.set_xticklabels([f"L{l:02d}" for l in stages], fontsize=7.6)
        ax_d2.set_ylabel(r"Signed Attribution ($\times 10^{-3}$)")
        ax_d2.set_ylim(-3.35, 2.70)
        ax_d2.grid(axis="y", alpha=0.22, linewidth=0.6)
        ax_d2.legend(loc="lower right", ncol=2, fontsize=6.0, columnspacing=0.6)
    ax_d2.set_title("Signed Stagewise Supernodes", fontsize=8.8, fontweight="bold", pad=6)

    _save(fig, "mi_fig11_cross_model_trajectories_and_sae_curves")


def main() -> None:
    make_mi_fig1()
    make_mi_fig2()
    make_mi_fig3()
    make_mi_fig4()
    make_mi_fig5()
    make_mi_fig6()
    make_mi_fig7()
    make_mi_fig8()
    make_mi_fig9()
    make_mi_fig10()
    make_mi_fig11()
    print("DONE GENERATING ALL 11 V3 MECH-INTERP FIGURES!")


if __name__ == "__main__":
    main()
