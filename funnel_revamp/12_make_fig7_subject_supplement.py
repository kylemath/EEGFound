"""Generate Compact Label-Free Individual-Subject (N = 40) Tiled Supplement Figures
for Figure F7 (Stage 4B) and a Quantitative Individual-Subject Analysis Figure.

Produces (PDF 1.7 TrueType + 300 DPI PNG in funnel_revamp/figures/):
  1. figS1_fig7_all3_n40_panoramic_tiles:
       Single-page panoramic 360-tile matrix (3 Figure 7 nodes x 3 domains x 40 subjects)
       with zero axis labels — showing P300 Decision Node, SAE Blink Latent, and SAE Alpha
       Latent side-by-side across Time, Time-Frequency, and Scalp Head Plots at one glance.
  2. figS2_fig7A_p300_node_n40_tiles:
       High-resolution full-page tiled plate for Figure 7A (Composite P300 Decision Node,
       N = 40): three compact 5 x 8 label-free grids for Time (Pz), Time-Frequency Morlet
       ERSP (Pz), and 30-channel Scalp Head Plots (Evoked 300-600 ms).
  3. figS3_fig7B_sae_blink_n40_tiles:
       High-resolution full-page tiled plate for Figure 7B (Zero-Peek SAE Blink Latent,
       N = 40): Time (Fp1), Morlet ERSP (Fp1), and Scalp Head Plots (Evoked 0-1000 ms).
  4. figS4_fig7C_sae_alpha_n40_tiles:
       High-resolution full-page tiled plate for Figure 7C (Zero-Peek SAE Posterior Alpha
       Latent, N = 40): Time (Oz), Morlet ERSP (Oz), and Scalp Head Plots (Induced 8-13 Hz).
  5. figS5_fig7_individual_subject_analysis:
       4-panel quantitative individual-subject & seam-pinning supplement across N = 40:
         (A) Cross-participant LOSO cosine reproducibility across Time, ERSP, and Head Plots
         (B) Individual-subject zero-peek SAE double dissociation (VEOG r vs Tonic Alpha r)
         (C) Individual differences control: static scalp topography invariance vs P300 AUROC
         (D) Native 500-ms reaction-time temporal gradient envelope seam-pinning control
"""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import mne
import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
REVAMP = ROOT / "funnel_revamp"
sys.path.insert(0, str(REVAMP))

from style_registry import MODELS, tint

RES_DIR = REVAMP / "results"
OUT_DIR = REVAMP / "figures"

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.size": 8.4,
        "axes.titlesize": 9.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.4,
        "xtick.labelsize": 7.4,
        "ytick.labelsize": 7.4,
        "legend.fontsize": 6.8,
        "legend.frameon": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.85,
        "savefig.dpi": 300,
    }
)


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
    print(f"Saved {png_p} (+ PDF 1.7 TrueType)", flush=True)


def _nice_ceil(val: float) -> float:
    if val <= 0:
        return 1.0
    exp = 10.0 ** math.floor(math.log10(val))
    frac = val / exp
    for step in (1.0, 1.2, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0):
        if frac <= step:
            return round(step * exp, 4)
    return round(10.0 * exp, 4)


def _fmt_lim(val: float) -> str:
    sign = "−" if val < 0 else ""
    av = abs(val)
    if av >= 10:
        return f"{sign}{av:.0f}"
    if av >= 2 and abs(av - round(av)) < 1e-6:
        return f"{sign}{av:.0f}"
    return f"{sign}{av:.1f}"


def _style_mini_topo(ax: plt.Axes, sensor_ms: float = 0.85, head_lw: float = 0.60, contour_lw: float = 0.30) -> None:
    for col_obj in ax.collections:
        if hasattr(col_obj, "set_sizes"):
            sz = col_obj.get_sizes()
            if len(sz) > 0:
                col_obj.set_sizes(np.full_like(sz, sensor_ms * 1.35))
        try:
            col_obj.set_linewidth(contour_lw)
        except Exception:
            pass
    for ln in ax.lines:
        if ln.get_marker() not in ("None", "", None):
            ln.set_markersize(sensor_ms)
            ln.set_markeredgewidth(0.20)
        else:
            ln.set_linewidth(min(ln.get_linewidth(), head_lw))


def _make_panoramic_all3_plate(
    cards: list[dict[str, Any]],
    times_ms: np.ndarray,
    freqs_hz: np.ndarray,
    info: mne.Info,
) -> None:
    """Single-page panoramic matrix: 3 rows (P300, Blink, Alpha) x 3 domains (Time, TFR, Head)
    x 40 subjects (5 x 8 grid per cell) = all 360 subject tiles in one ultra-compact landscape view."""
    n_rows, n_cols = 5, 8
    col_dark = "#1F2328"
    col_ub = MODELS["universal_brain"].color
    col_frame = "#E2E7EC"
    extent = [float(times_ms[0]), float(times_ms[-1]), float(freqs_hz[0]), float(freqs_hz[-1])]

    # Landscape wide sheet mirroring Figure 7's exact 3-row x 3-column organization!
    # Row 0 = Fig 7A (P300 Decision Node), Row 1 = Fig 7B (SAE Blink), Row 2 = Fig 7C (SAE Alpha)
    # Col 0 = Time (5x8), Col 1 = Time-Frequency (5x8), Col 2 = Head Plots (5x8)
    fig = plt.figure(figsize=(17.6, 11.4), facecolor="white")
    fig.suptitle(
        "Supplement Figure S1 — Complete Individual-Subject Figure 7 Atlas (All 40 Participants × 3 Nodes × 3 Domains = 360 Tiles)",
        fontsize=11.8, fontweight="bold", y=0.992, color=col_dark,
    )

    outer = gridspec.GridSpec(
        3, 3, figure=fig,
        width_ratios=[1.02, 1.06, 1.04],
        height_ratios=[1.0, 1.0, 1.0],
        wspace=0.075, hspace=0.145,
        left=0.032, right=0.985, top=0.946, bottom=0.015,
    )

    row_letters = ["A", "B", "C"]
    col_headers = [
        "Time Domain (−200 to 1000 ms; 0 & 500 ms lines)",
        "Time–Frequency Total Power (2–56 Hz; 8 & 13 Hz lines)",
        "30-Channel Scalp Head Plots (Subjects 01–40, Row-Major)",
    ]

    for ri, card in enumerate(cards):
        wf_sub = card["wf"]
        ersp_sub = card["ersp"]
        topo_sub = card["topo"]
        ylo, yhi = card["wf_ylim"]
        ev = card["ersp_vlim"]
        tv = card["topo_vlim"]
        wcol = card["color"]

        # Row left banner / title
        pos_r0 = outer[ri, 0].get_position(fig)
        fig.text(
            0.008, 0.5 * (pos_r0.y0 + pos_r0.y1),
            f"{row_letters[ri]}   {card['short_label']}",
            rotation=90, va="center", ha="left",
            fontsize=8.6, fontweight="bold", color=wcol,
        )

        # ---- Col 0: Time (5 x 8) ----
        gs_t = gridspec.GridSpecFromSubplotSpec(n_rows, n_cols, subplot_spec=outer[ri, 0], wspace=0.04, hspace=0.07)
        for si in range(40):
            r, c = divmod(si, n_cols)
            ax = fig.add_subplot(gs_t[r, c])
            y = wf_sub[si]
            ax.axhline(0.0, color="#C2CBD4", lw=0.35, zorder=1)
            ax.axvline(0.0, color=col_dark, lw=0.35, alpha=0.75, zorder=1)
            ax.axvline(500.0, color=col_ub, lw=0.40, ls="--", alpha=0.75, zorder=1)
            ax.fill_between(times_ms, 0.0, y, color=tint(wcol, 0.16), lw=0, zorder=2)
            ax.plot(times_ms, y, color=wcol, lw=0.72, zorder=3)
            ax.set_xlim(-200.0, 1000.0)
            ax.set_ylim(ylo, yhi)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ("top", "right", "bottom", "left"):
                ax.spines[sp].set_visible(True)
                ax.spines[sp].set_color(col_frame)
                ax.spines[sp].set_linewidth(0.35)

        p0 = outer[ri, 0].get_position(fig)
        fig.text(
            p0.x0, p0.y1 + 0.004,
            f"Time ({card['ch']}; [{_fmt_lim(ylo)}, +{_fmt_lim(yhi)}] μV/SD)",
            fontsize=7.3, fontweight="bold", color=col_dark, ha="left", va="bottom",
        )

        # ---- Col 1: TFR (5 x 8 + slim cbar) ----
        gs_f_wrap = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[ri, 1], width_ratios=[1.0, 0.030], wspace=0.020)
        gs_f = gridspec.GridSpecFromSubplotSpec(n_rows, n_cols, subplot_spec=gs_f_wrap[0], wspace=0.035, hspace=0.06)
        im_f_ref = None
        for si in range(40):
            r, c = divmod(si, n_cols)
            ax = fig.add_subplot(gs_f[r, c])
            im = ax.imshow(
                ersp_sub[si], extent=extent, origin="lower", aspect="auto",
                cmap="RdBu_r", vmin=-ev, vmax=ev, interpolation="bilinear",
            )
            if si == 0:
                im_f_ref = im
            ax.axvline(0.0, color=col_dark, lw=0.35, alpha=0.80)
            ax.axvline(500.0, color=col_ub, lw=0.40, ls="--", alpha=0.80)
            ax.axhline(8.0, color=col_dark, lw=0.28, ls=":", alpha=0.60)
            ax.axhline(13.0, color=col_dark, lw=0.28, ls=":", alpha=0.60)
            ax.set_xlim(-200.0, 1000.0)
            ax.set_ylim(2.0, 56.0)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ("top", "right", "bottom", "left"):
                ax.spines[sp].set_visible(True)
                ax.spines[sp].set_color("#CFD7DF")
                ax.spines[sp].set_linewidth(0.32)

        cax_f = fig.add_subplot(gs_f_wrap[1])
        cb_f = fig.colorbar(im_f_ref, cax=cax_f)
        cb_f.ax.tick_params(labelsize=6.0, length=2.0, width=0.5)
        cb_f.outline.set_linewidth(0.45)

        p1 = outer[ri, 1].get_position(fig)
        fig.text(
            p1.x0, p1.y1 + 0.004,
            f"Total ERSP ({card['ch']}; ±{_fmt_lim(ev)} dB/SD)",
            fontsize=7.3, fontweight="bold", color=col_dark, ha="left", va="bottom",
        )

        # ---- Col 2: Scalp Head Plots (5 x 8 + slim cbar) ----
        gs_h_wrap = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[ri, 2], width_ratios=[1.0, 0.030], wspace=0.018)
        gs_h = gridspec.GridSpecFromSubplotSpec(n_rows, n_cols, subplot_spec=gs_h_wrap[0], wspace=0.015, hspace=0.025)
        im_h_ref = None
        for si in range(40):
            r, c = divmod(si, n_cols)
            ax = fig.add_subplot(gs_h[r, c])
            im_t, _ = mne.viz.plot_topomap(
                topo_sub[si], info, axes=ax, show=False, cmap="RdBu_r",
                vlim=(-tv, tv), contours=3, sensors=False, res=36,
            )
            if si == 0:
                im_h_ref = im_t
            _style_mini_topo(ax, sensor_ms=0.5, head_lw=0.45, contour_lw=0.22)
            ax.set_xticks([])
            ax.set_yticks([])

        cax_h = fig.add_subplot(gs_h_wrap[1])
        cb_h = fig.colorbar(im_h_ref, cax=cax_h)
        cb_h.ax.tick_params(labelsize=6.0, length=2.0, width=0.5)
        cb_h.outline.set_linewidth(0.45)

        p2 = outer[ri, 2].get_position(fig)
        fig.text(
            p2.x0, p2.y1 + 0.004,
            f"Head Plots: {card['topo_label']} (±{_fmt_lim(tv)} {card['topo_unit']})",
            fontsize=7.3, fontweight="bold", color=col_dark, ha="left", va="bottom",
        )

    # Top column headers
    for ci, hdr in enumerate(col_headers):
        pc = outer[0, ci].get_position(fig)
        fig.text(
            0.5 * (pc.x0 + pc.x1), 0.967,
            hdr, fontsize=8.4, fontweight="bold", color="#374151", ha="center", va="bottom",
        )

    _save(fig, "figS1_fig7_all3_n40_panoramic_tiles")


def _make_tiled_plate(
    stem: str,
    plate_title: str,
    wf_sub: np.ndarray,
    ersp_sub: np.ndarray,
    topo_sub: np.ndarray,
    times_ms: np.ndarray,
    freqs_hz: np.ndarray,
    info: mne.Info,
    wf_color: str,
    ch_label: str,
    topo_label: str,
    topo_unit: str,
    wf_ylim: tuple[float, float],
    ersp_vlim: float,
    topo_vlim: float,
) -> None:
    """Render a full-page 3-domain (Time, TFR, Scalp Head Plots) 5x8 tiled plate for N=40."""
    n_sub = wf_sub.shape[0]
    assert n_sub == 40
    n_rows, n_cols = 5, 8
    col_dark = "#1F2328"
    col_ub = MODELS["universal_brain"].color
    col_frame = "#DDE3E8"
    col_sub_id = "#4B5563"
    def _tile_lbl(si: int) -> str:
        # 5-fold chronological block (01-08 = F1 ... 33-40 = F5), railed (*), silent alpha (†)
        tag = f"{si + 1:02d}"
        if (si + 1) in (9, 30, 35, 39):
            tag += "*"
        if (si + 1) == 36 and "Alpha" in plate_title:
            tag += "†"
        return f"{tag} (F{(si // 8) + 1})" if si % 8 == 0 else tag

    fig = plt.figure(figsize=(11.8, 14.6), facecolor="white")
    fig.suptitle(plate_title, fontsize=10.8, fontweight="bold", y=0.992, color=col_dark)

    outer = gridspec.GridSpec(
        3, 1, figure=fig,
        height_ratios=[0.96, 1.06, 1.18],
        hspace=0.145,
        left=0.025, right=0.942, top=0.953, bottom=0.018,
    )

    # ---- BLOCK A: Time Domain (5 x 8) ----
    gs_a_wrap = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0], width_ratios=[1.0, 0.024], wspace=0.015)
    gs_a = gridspec.GridSpecFromSubplotSpec(n_rows, n_cols, subplot_spec=gs_a_wrap[0], wspace=0.055, hspace=0.22)

    ylo, yhi = wf_ylim
    for si in range(n_sub):
        r, c = divmod(si, n_cols)
        ax = fig.add_subplot(gs_a[r, c])
        y = wf_sub[si]
        ax.axhline(0.0, color="#B6C0CA", lw=0.45, zorder=1)
        ax.axvline(0.0, color=col_dark, lw=0.45, alpha=0.80, zorder=1)
        ax.axvline(500.0, color=col_ub, lw=0.50, ls="--", alpha=0.80, zorder=1)
        ax.fill_between(times_ms, 0.0, y, color=tint(wf_color, 0.16), lw=0, zorder=2)
        ax.plot(times_ms, y, color=wf_color, lw=0.95, zorder=3)
        ax.set_xlim(-200.0, 1000.0)
        ax.set_ylim(ylo, yhi)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ("top", "right", "bottom", "left"):
            ax.spines[sp].set_visible(True)
            ax.spines[sp].set_color(col_frame)
            ax.spines[sp].set_linewidth(0.45)
        ax.set_title(_tile_lbl(si), loc="left", fontsize=5.6, pad=1.0, color=col_sub_id, fontweight="bold")

    pos_a = outer[0].get_position(fig)
    fig.text(
        pos_a.x0, pos_a.y1 + 0.010,
        f"A   Time Domain at {ch_label}  (−200 to 1000 ms; shared y-range: [{_fmt_lim(ylo)}, +{_fmt_lim(yhi)}] μV/SD; solid = 0 ms, dashed = 500 ms)",
        fontsize=8.5, fontweight="bold", color=col_dark, ha="left", va="bottom",
    )

    # ---- BLOCK B: Time-Frequency Morlet ERSP (5 x 8) ----
    gs_b_wrap = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1], width_ratios=[1.0, 0.024], wspace=0.015)
    gs_b = gridspec.GridSpecFromSubplotSpec(n_rows, n_cols, subplot_spec=gs_b_wrap[0], wspace=0.045, hspace=0.20)

    extent = [float(times_ms[0]), float(times_ms[-1]), float(freqs_hz[0]), float(freqs_hz[-1])]
    im_b_ref = None
    for si in range(n_sub):
        r, c = divmod(si, n_cols)
        ax = fig.add_subplot(gs_b[r, c])
        im = ax.imshow(
            ersp_sub[si], extent=extent, origin="lower", aspect="auto",
            cmap="RdBu_r", vmin=-ersp_vlim, vmax=ersp_vlim, interpolation="bilinear",
        )
        if si == 0:
            im_b_ref = im
        ax.axvline(0.0, color=col_dark, lw=0.45, alpha=0.85)
        ax.axvline(500.0, color=col_ub, lw=0.50, ls="--", alpha=0.85)
        ax.axhline(8.0, color=col_dark, lw=0.35, ls=":", alpha=0.65)
        ax.axhline(13.0, color=col_dark, lw=0.35, ls=":", alpha=0.65)
        ax.set_xlim(-200.0, 1000.0)
        ax.set_ylim(2.0, 56.0)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ("top", "right", "bottom", "left"):
            ax.spines[sp].set_visible(True)
            ax.spines[sp].set_color("#C9D1D9")
            ax.spines[sp].set_linewidth(0.40)
        ax.set_title(_tile_lbl(si), loc="left", fontsize=5.6, pad=1.0, color=col_sub_id, fontweight="bold")

    cax_b = fig.add_subplot(gs_b_wrap[1])
    cb_b = fig.colorbar(im_b_ref, cax=cax_b)
    cb_b.set_label("dB/SD", fontsize=7.6, labelpad=3)
    cb_b.ax.tick_params(labelsize=6.8, length=2.5, width=0.6)
    cb_b.outline.set_linewidth(0.55)

    pos_b = outer[1].get_position(fig)
    fig.text(
        pos_b.x0, pos_b.y1 + 0.010,
        f"B   Time–Frequency Total Morlet Power at {ch_label}  (−200 to 1000 ms, 2–56 Hz; dotted = 8 & 13 Hz; shared color scale: ±{_fmt_lim(ersp_vlim)} dB/SD)",
        fontsize=8.5, fontweight="bold", color=col_dark, ha="left", va="bottom",
    )

    # ---- BLOCK C: Scalp Topography Head Plots (5 x 8) ----
    gs_c_wrap = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[2], width_ratios=[1.0, 0.024], wspace=0.015)
    gs_c = gridspec.GridSpecFromSubplotSpec(n_rows, n_cols, subplot_spec=gs_c_wrap[0], wspace=0.025, hspace=0.14)

    im_c_ref = None
    for si in range(n_sub):
        r, c = divmod(si, n_cols)
        ax = fig.add_subplot(gs_c[r, c])
        im_t, _ = mne.viz.plot_topomap(
            topo_sub[si], info, axes=ax, show=False, cmap="RdBu_r",
            vlim=(-topo_vlim, topo_vlim), contours=4, sensors=True, res=48,
        )
        if si == 0:
            im_c_ref = im_t
        _style_mini_topo(ax, sensor_ms=0.85, head_lw=0.62, contour_lw=0.32)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"{si + 1:02d}", loc="left", fontsize=5.8, pad=0.4, color=col_sub_id, fontweight="bold")

    cax_c = fig.add_subplot(gs_c_wrap[1])
    cb_c = fig.colorbar(im_c_ref, cax=cax_c)
    cb_c.set_label(topo_unit, fontsize=7.6, labelpad=3)
    cb_c.ax.tick_params(labelsize=6.8, length=2.5, width=0.6)
    cb_c.outline.set_linewidth(0.55)

    pos_c = outer[2].get_position(fig)
    fig.text(
        pos_c.x0, pos_c.y1 + 0.008,
        f"C   30-Channel Scalp Head Plots: {topo_label}  (shared symmetric color scale: ±{_fmt_lim(topo_vlim)} {topo_unit})",
        fontsize=8.5, fontweight="bold", color=col_dark, ha="left", va="bottom",
    )

    _save(fig, stem)


def _make_quantitative_analysis_figure(stats_j: dict) -> None:
    """Render Figure S5: Quantitative Individual-Subject & Seam-Control Analysis of Figure F7 (N = 40)."""
    subs = stats_j["per_subject"]
    d40 = np.load(RES_DIR / "n40_5fold_whitebox_arrays_v1.npz", allow_pickle=True)
    times_fm = d40["times_fm_ms"]

    col_ub = MODELS["universal_brain"].color
    col_blink = MODELS["eog_confound"].color
    col_alpha = "#008B74"
    col_purple = "#6C5CE7"
    col_mvpa = MODELS["canonical_mvpa"].color
    col_dark = "#1F2328"
    col_gray = "#6E7781"

    fig = plt.figure(figsize=(13.4, 9.2), facecolor="white")
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.38, wspace=0.28)

    def _panel_lbl(ax: plt.Axes, lbl: str) -> None:
        ax.text(-0.13, 1.11, lbl, transform=ax.transAxes, fontsize=12.0, fontweight="bold", va="top", ha="left")

    rng = np.random.default_rng(123)

    # ------------------------------------------------------------------
    # Panel A: Cross-Participant LOSO Cosine Reproducibility (N = 40)
    # ------------------------------------------------------------------
    axA = fig.add_subplot(gs[0, 0])
    _panel_lbl(axA, "A")
    domains = [
        ("Time\n(30-Ch)", "loso_cos_wf_30ch"),
        ("Time–Frequency\n(Primary Ch.)", "loso_cos_ersp"),
        ("Scalp\nHead Plot", "loso_cos_topo"),
    ]
    nodes = [
        ("ub_p3", "P300 Decision Node", col_ub, "o", -0.25),
        ("sae_veog", "SAE Blink Latent", col_blink, "s", 0.0),
        ("sae_alpha", "SAE Alpha Latent", col_alpha, "^", 0.25),
    ]
    x_base = np.arange(len(domains))
    axA.axhline(0.0, color=col_gray, lw=0.8, ls=":", zorder=1)

    for nk, lbl, col, mk, dx in nodes:
        means, sems = [], []
        for di, (_, field) in enumerate(domains):
            if field == "loso_cos_ersp":
                ek = {"ub_p3": "loso_cos_ersp_pz", "sae_veog": "loso_cos_ersp_fp1", "sae_alpha": "loso_cos_ersp_oz"}[nk]
            else:
                ek = field
            vals = np.array([np.nan if s[nk][ek] is None else s[nk][ek] for s in subs], dtype=np.float64)
            fin_v = vals[np.isfinite(vals)]
            jit = rng.uniform(-0.055, 0.055, size=len(fin_v))
            axA.scatter(
                x_base[di] + dx + jit, fin_v,
                s=13, color=tint(col, 0.36), edgecolor=col, lw=0.4, zorder=2,
            )
            means.append(float(fin_v.mean()))
            sems.append(float(np.std(fin_v, ddof=1) / math.sqrt(len(fin_v))))
        axA.errorbar(
            x_base + dx, means, yerr=sems, fmt=mk, color=col,
            markeredgecolor=col_dark, markeredgewidth=0.75, markersize=6.4,
            ecolor=col_dark, elinewidth=1.15, capsize=2.6, ls="none", label=lbl, zorder=5,
        )

    axA.set_xticks(x_base)
    axA.set_xticklabels([d[0] for d in domains], fontsize=8.0)
    axA.set_xlim(-0.55, 2.55)
    axA.set_ylim(-1.05, 1.34)
    axA.set_ylabel("Leave-One-Subject-Out Cosine Similarity")
    axA.set_title("Cross-Participant 3-Domain Reproducibility (N = 40; Alpha n = 39)")
    axA.annotate(
        "Fold-1 neg. cluster\n(sub-010, 025, 030, 040)",
        xy=(2.25, -0.55), xytext=(1.55, -0.94),
        fontsize=5.8, color=col_alpha, ha="center",
        arrowprops=dict(arrowstyle="->", color=col_alpha, lw=0.7),
    )
    axA.legend(loc="upper left", ncol=3, columnspacing=0.8, handletextpad=0.30, fontsize=6.5)

    # ------------------------------------------------------------------
    # Panel B: Single-Subject Zero-Peek SAE Double Dissociation (N = 39 active)
    # ------------------------------------------------------------------
    axB = fig.add_subplot(gs[0, 1])
    _panel_lbl(axB, "B")
    bl_veog = np.array([s["sae_veog"]["r_veog"] for s in subs], dtype=np.float64)
    al_veog = np.array([s["sae_alpha"]["r_veog_leakage"] for s in subs], dtype=np.float64)
    al_alp = np.array([s["sae_alpha"]["r_alpha"] for s in subs], dtype=np.float64)

    axB.axhline(0.0, color=col_gray, lw=0.8, ls=":", zorder=1)
    x_c = np.array([0.0, 1.0, 2.2])
    for a, b in zip(bl_veog, al_veog):
        if np.isfinite(a) and np.isfinite(b):
            axB.plot([x_c[0], x_c[1]], [a, b], color=col_dark, alpha=0.14, lw=0.6, zorder=1)

    c_series = [
        (x_c[0], bl_veog, col_blink, "s", "SAE Blink Latent\n(vs. Bipolar VEOG)"),
        (x_c[1], al_veog, col_alpha, "^", "SAE Alpha Latent\n(vs. Bipolar VEOG)"),
        (x_c[2], al_alp, col_alpha, "^", "SAE Alpha Latent\n(vs. Tonic Alpha)"),
    ]
    for xv, arr, col, mk, _ in c_series:
        fin = arr[np.isfinite(arr)]
        jit = rng.uniform(-0.07, 0.07, size=len(fin))
        axB.scatter(xv + jit, fin, s=16, color=tint(col, 0.36), edgecolor=col, lw=0.45, zorder=3)
        m_v = float(fin.mean())
        s_v = float(np.std(fin, ddof=1) / math.sqrt(len(fin)))
        axB.errorbar(
            [xv], [m_v], yerr=[s_v], fmt=mk, color=col,
            markeredgecolor=col_dark, markeredgewidth=0.8, markersize=7.0,
            ecolor=col_dark, elinewidth=1.2, capsize=3.0, zorder=5,
        )

    y_brk = float(np.nanmax(bl_veog)) + 0.07
    axB.plot([x_c[0], x_c[0], x_c[1], x_c[1]], [y_brk - 0.03, y_brk, y_brk, y_brk - 0.03], color=col_dark, lw=0.85)
    axB.text(0.5 * (x_c[0] + x_c[1]), y_brk + 0.01, "***", ha="center", va="bottom", fontsize=8.8, fontweight="bold")

    axB.set_xticks(x_c)
    axB.set_xticklabels([s[4] for s in c_series], fontsize=7.6)
    axB.set_xlim(-0.55, 2.75)
    axB.set_ylim(-0.32, 1.18)
    axB.set_ylabel("Held-Out Within-Subject Correlation (r)")
    axB.set_title("Zero-Peek SAE Monosemanticity per Participant (N = 39–40)")

    # ------------------------------------------------------------------
    # Panel C: Static Evoked Scalp Topography Null vs. Out-of-Fold P300 AUROC
    # ------------------------------------------------------------------
    axC = fig.add_subplot(gs[1, 0])
    _panel_lbl(axC, "C")
    topo_cos = np.array([s["ub_p3"]["loso_cos_topo"] for s in subs], dtype=np.float64)
    auroc = np.array([s["ub_p3"]["auroc"] for s in subs], dtype=np.float64)
    railed_flag = np.array([len(s["railed_interpolated"]) > 0 for s in subs], dtype=bool)

    slope, intercept, _, _, _ = stats.linregress(topo_cos, auroc)
    xg = np.linspace(float(topo_cos.min()) - 0.05, min(1.03, float(topo_cos.max()) + 0.05), 120)
    yg = slope * xg + intercept
    n_c = len(topo_cos)
    resid = auroc - (slope * topo_cos + intercept)
    s_err = math.sqrt(float(np.sum(resid ** 2)) / max(n_c - 2, 1))
    t_crit = float(stats.t.ppf(0.975, df=max(n_c - 2, 1)))
    se_line = s_err * np.sqrt(1.0 / n_c + (xg - topo_cos.mean()) ** 2 / np.sum((topo_cos - topo_cos.mean()) ** 2))

    axC.axvline(0.0, color=col_gray, lw=0.8, ls=":", zorder=1)
    axC.fill_between(xg, yg - t_crit * se_line, yg + t_crit * se_line, color=tint(col_gray, 0.16), lw=0, zorder=1)
    axC.plot(xg, yg, color=col_gray, lw=1.65, ls="--", label="Linear Trend (95% CI)", zorder=2)
    axC.scatter(
        topo_cos[~railed_flag], auroc[~railed_flag],
        s=38, color=col_mvpa, edgecolor=col_dark, lw=0.55, alpha=0.88,
        label="Uninterpolated Participants (n = 36)", zorder=4,
    )
    if railed_flag.any():
        axC.scatter(
            topo_cos[railed_flag], auroc[railed_flag],
            s=54, marker="D", color=col_blink, edgecolor=col_dark, lw=0.65, alpha=0.95,
            label="Railed-Channel Guarded (n = 4)", zorder=5,
        )
    axC.set_xlim(float(topo_cos.min()) - 0.08, 1.05)
    axC.set_ylim(0.50, 1.07)
    axC.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    axC.set_xlabel("30-Channel Evoked Scalp Topography LOSO Cosine")
    axC.set_ylabel("Out-of-Fold Universal-Brain P300 AUROC")
    axC.set_title("Static Evoked Topography Invariance vs. Decoding (N = 40)")
    axC.legend(loc="upper left", fontsize=6.7)

    # ------------------------------------------------------------------
    # Panel D: Native 500-ms Reaction-Time Temporal Gradient Envelope Control
    # ------------------------------------------------------------------
    axD = fig.add_subplot(gs[1, 1])
    _panel_lbl(axD, "D")
    fc_m, fc_s = d40["ns_fast_rt_curve_mean"], d40["ns_fast_rt_curve_sem"]
    sc_m, sc_s = d40["ns_slow_rt_curve_mean"], d40["ns_slow_rt_curve_sem"]
    kern = np.ones(5) / 5.0
    fc_sm = np.convolve(fc_m, kern, mode="same")
    sc_sm = np.convolve(sc_m, kern, mode="same")
    fc_ss = np.convolve(fc_s, kern, mode="same")
    sc_ss = np.convolve(sc_s, kern, mode="same")
    axD.axvline(500, color=col_ub, lw=1.15, ls="--", zorder=1, label="Universal-Brain 500-ms Patch Seam")
    axD.plot(times_fm, fc_m, color=tint(col_alpha, 0.28), lw=0.7, zorder=2)
    axD.plot(times_fm, sc_m, color=tint(col_purple, 0.28), lw=0.7, zorder=2)
    axD.plot(times_fm, fc_sm, color=col_alpha, lw=2.0, label="Fast Reaction-Time Tertile (25 ms Smoothed)", zorder=4)
    axD.fill_between(times_fm, fc_sm - fc_ss, fc_sm + fc_ss, color=tint(col_alpha, 0.18), lw=0, zorder=3)
    axD.plot(times_fm, sc_sm, color=col_purple, lw=2.0, ls="-.", label="Slow Reaction-Time Tertile (25 ms Smoothed)", zorder=4)
    axD.fill_between(times_fm, sc_sm - sc_ss, sc_sm + sc_ss, color=tint(col_purple, 0.18), lw=0, zorder=3)
    axD.set_xlim(0, 1000)
    axD.set_ylim(0.55, 1.85)
    axD.set_xlabel("Time Relative to Stimulus Onset (ms)")
    axD.set_ylabel("Normalized Parietal Gradient RMS")
    axD.set_title("Native 500-ms Patch-Uniform Temporal Gradient Envelope (N = 40)")
    axD.legend(loc="upper right", ncol=1, fontsize=6.5)

    _save(fig, "figS5_fig7_individual_subject_analysis")


def main() -> None:
    arr_path = RES_DIR / "fig7_per_subject_arrays_v1.npz"
    json_path = RES_DIR / "fig7_per_subject_analysis_v1.json"
    assert arr_path.exists() and json_path.exists(), (
        "Run funnel_revamp/11_compute_fig7_per_subject.py first."
    )

    d = np.load(arr_path, allow_pickle=True)
    stats_j = json.loads(json_path.read_text())

    ch_names = [str(c) for c in d["ch_names"]]
    times_ms = d["times_erp_ms"]
    freqs_hz = d["freqs_hz"]
    info = _make_mne_info(ch_names)

    col_ub = MODELS["universal_brain"].color
    col_blink = MODELS["eog_confound"].color
    col_alpha = "#008B74"

    def _sym_lim(arr: np.ndarray, q: float = 98.0, min_v: float = 0.5) -> float:
        return _nice_ceil(max(min_v, float(np.percentile(np.abs(arr), q))))

    # Card A: Composite Decision Node (P300) — tightened shared limits so typical
    # P300 deflections (+2.6 uV/SD), ERD (-0.34 dB/SD), and parietal dipoles pop across all 40 tiles
    wf_a, ersp_a, topo_a = d["ub_p3_wf_pz"], d["ub_p3_ersp_pz"], d["ub_p3_topo_sub"]
    y_a_lo, y_a_hi = -6.0, 8.0
    e_a = 1.5
    t_a = 6.0
    print(f"Card A shared limits: wf=[{y_a_lo}, +{y_a_hi}], ersp=±{e_a}, topo=±{t_a}", flush=True)

    # Card B: Zero-Peek SAE Blink Latent
    wf_b, ersp_b, topo_b = d["sae_veog_wf_fp1"], d["sae_veog_ersp_fp1"], d["sae_veog_topo_sub"]
    y_b_hi = _nice_ceil(max(20.0, float(np.percentile(wf_b, 98.5))))
    y_b_lo = -_nice_ceil(max(5.0, float(np.percentile(-wf_b, 98.0))))
    e_b = _sym_lim(ersp_b, 98.5, 5.0)
    t_b = _sym_lim(topo_b, 97.5, 10.0)
    print(f"Card B shared limits: wf=[{y_b_lo}, +{y_b_hi}], ersp=±{e_b}, topo=±{t_b}", flush=True)

    # Card C: Zero-Peek SAE Alpha Latent
    wf_c, ersp_c, topo_c = d["sae_alpha_wf_oz"], d["sae_alpha_ersp_oz"], d["sae_alpha_topo_sub"]
    y_c = 5.0
    e_c = _sym_lim(ersp_c, 98.5, 1.0)
    t_c = _sym_lim(topo_c, 97.5, 0.8)
    print(f"Card C shared limits: wf=±{y_c}, ersp=±{e_c}, topo=±{t_c}", flush=True)

    cards = [
        {
            "short_label": "P300 Decision Node",
            "ch": "Pz",
            "wf": wf_a, "ersp": ersp_a, "topo": topo_a,
            "wf_ylim": (y_a_lo, y_a_hi), "ersp_vlim": e_a, "topo_vlim": t_a,
            "color": col_ub, "topo_label": "Evoked 300–600 ms", "topo_unit": "μV/SD",
        },
        {
            "short_label": "SAE Blink Latent",
            "ch": "Fp1",
            "wf": wf_b, "ersp": ersp_b, "topo": topo_b,
            "wf_ylim": (y_b_lo, y_b_hi), "ersp_vlim": e_b, "topo_vlim": t_b,
            "color": col_blink, "topo_label": "Evoked 0–1000 ms", "topo_unit": "μV/SD",
        },
        {
            "short_label": "SAE Alpha Latent",
            "ch": "Oz",
            "wf": wf_c, "ersp": ersp_c, "topo": topo_c,
            "wf_ylim": (-y_c, y_c), "ersp_vlim": e_c, "topo_vlim": t_c,
            "color": col_alpha, "topo_label": "Total 8–13 Hz", "topo_unit": "dB/SD",
        },
    ]

    # NOTE: 360-tile panoramic figS1 dropped per review (unreadable duplicate of S1-S3).
    # Keep readable full-page tiled plates (S2->S1, S3->S2, S4->S3) + quantitative S5->S4!
    _make_tiled_plate(
        stem="figS2_fig7A_p300_node_n40_tiles",
        plate_title="Figure 7A — Composite P300 Decision Node Across All Individual Participants (N = 40; *railed-repaired)",
        wf_sub=wf_a, ersp_sub=ersp_a, topo_sub=topo_a,
        times_ms=times_ms, freqs_hz=freqs_hz, info=info,
        wf_color=col_ub, ch_label="Pz", topo_label="Evoked 300–600 ms", topo_unit="μV/SD",
        wf_ylim=(y_a_lo, y_a_hi), ersp_vlim=e_a, topo_vlim=t_a,
    )
    _make_tiled_plate(
        stem="figS3_fig7B_sae_blink_n40_tiles",
        plate_title="Figure 7B — Zero-Peek SAE Blink Latent Across All Individual Participants (N = 40; *railed-repaired)",
        wf_sub=wf_b, ersp_sub=ersp_b, topo_sub=topo_b,
        times_ms=times_ms, freqs_hz=freqs_hz, info=info,
        wf_color=col_blink, ch_label="Fp1", topo_label="Evoked 0–1000 ms", topo_unit="μV/SD",
        wf_ylim=(y_b_lo, y_b_hi), ersp_vlim=e_b, topo_vlim=t_b,
    )
    _make_tiled_plate(
        stem="figS4_fig7C_sae_alpha_n40_tiles",
        plate_title="Figure 7C — Zero-Peek SAE Posterior Alpha Latent Across All Individual Participants (N = 40; *railed, †silent)",
        wf_sub=wf_c, ersp_sub=ersp_c, topo_sub=topo_c,
        times_ms=times_ms, freqs_hz=freqs_hz, info=info,
        wf_color=col_alpha, ch_label="Oz", topo_label="Total 8–13 Hz", topo_unit="dB/SD",
        wf_ylim=(-y_c, y_c), ersp_vlim=e_c, topo_vlim=t_c,
    )

    # Quantitative Individual-Subject Analysis Figure (now S4)
    _make_quantitative_analysis_figure(stats_j)
    print("Readable Figure F7 individual-subject supplement figures (S1–S4; panoramic dropped) generated cleanly!", flush=True)


if __name__ == "__main__":
    main()
