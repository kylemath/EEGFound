"""Single source of truth for colors, marker icons, line styles, and unabbreviated
canonical model & condition names across the consolidated 4-stage progressive funnel revamp.

Adversarially audited rules enforced globally:
  1. STRICT 1-TO-1 UNIQUENESS: Every distinct estimator has a unique (color, marker, linestyle)
     visual signature (eliminating previous collisions among Recentered xDAWN, Matched xDAWN,
     Recentered Filter-Bank Riemannian, EEGNet, and Shallow Filter-Bank Network).
  2. Zero cryptic abbreviations in legends, titles, axis labels, or LaTeX figure captions.
  3. Exact same canonical names imported by figure builders, macro/table builders, and captions.
"""

from __future__ import annotations

from dataclasses import dataclass
import matplotlib.colors as mcolors


@dataclass(frozen=True)
class ModelStyle:
    key: str
    full_name: str
    multiline_name: str
    color: str
    marker: str
    linestyle: str = "-"


MODELS: dict[str, ModelStyle] = {
    "textbook_raw": ModelStyle(
        key="textbook_raw",
        full_name="Raw Univariate Event-Related Potential",
        multiline_name="Raw Univariate\nPotential",
        color="#76808A",
        marker="d",
        linestyle=":",
    ),
    "textbook_cleaned": ModelStyle(
        key="textbook_cleaned",
        full_name="Cleaned Univariate Event-Related Potential",
        multiline_name="Cleaned Univariate\nPotential",
        color="#2F3740",
        marker="*",
        linestyle="--",
    ),
    "canonical_mvpa": ModelStyle(
        key="canonical_mvpa",
        full_name="Canonical Multivariate Pattern Analysis",
        multiline_name="Canonical\nMultivariate",
        color="#4A90D9",
        marker="p",
        linestyle="--",
    ),
    "matched_linear_psd": ModelStyle(
        key="matched_linear_psd",
        full_name="Matched Linear and Spectral Power",
        multiline_name="Matched Linear\nand Spectral",
        color="#005A9C",
        marker="P",
        linestyle="-",
    ),
    "recentered_xdawn": ModelStyle(
        key="recentered_xdawn",
        full_name="Recentered xDAWN Riemannian",
        multiline_name="Recentered xDAWN\nRiemannian",
        color="#008B74",
        marker="v",
        linestyle="-",
    ),
    "matched_xdawn": ModelStyle(
        key="matched_xdawn",
        full_name="Matched xDAWN Riemannian",
        multiline_name="Matched xDAWN\nRiemannian",
        color="#2E8B57",
        marker="<",
        linestyle="-.",
    ),
    "recentered_fb_riemann": ModelStyle(
        key="recentered_fb_riemann",
        full_name="Recentered Filter-Bank Riemannian",
        multiline_name="Recentered Filter-Bank\nRiemannian",
        color="#006D5B",
        marker=">",
        linestyle="-",
    ),
    "eegnet": ModelStyle(
        key="eegnet",
        full_name="EEGNet",
        multiline_name="EEGNet",
        color="#2B9EB3",
        marker="h",
        linestyle="--",
    ),
    "shallow_fbcsp": ModelStyle(
        key="shallow_fbcsp",
        full_name="Shallow Filter-Bank Network",
        multiline_name="Shallow Filter-Bank\nNetwork",
        color="#1D7888",
        marker="H",
        linestyle=":",
    ),
    "universal_brain": ModelStyle(
        key="universal_brain",
        full_name="Universal-Brain",
        multiline_name="Universal-\nBrain",
        color="#D55E00",
        marker="o",
        linestyle="-",
    ),
    "reve_large": ModelStyle(
        key="reve_large",
        full_name="REVE-Large",
        multiline_name="REVE-\nLarge",
        color="#B84A8C",
        marker="s",
        linestyle="-.",
    ),
    "luna_huge": ModelStyle(
        key="luna_huge",
        full_name="LUNA-Huge",
        multiline_name="LUNA-\nHuge",
        color="#E09100",
        marker="^",
        linestyle="-",
    ),
    "cbramod": ModelStyle(
        key="cbramod",
        full_name="CBraMod",
        multiline_name="CBraMod",
        color="#7A1E48",
        marker="D",
        linestyle="-",
    ),
    "cbramod_ft": ModelStyle(
        key="cbramod_ft",
        full_name="CBraMod Fine-Tuned",
        multiline_name="CBraMod\nFine-Tuned",
        color="#A6265C",
        marker="8",
        linestyle="-",
    ),
    "labram": ModelStyle(
        key="labram",
        full_name="LaBraM",
        multiline_name="LaBraM",
        color="#8E6BBE",
        marker="X",
        linestyle="-",
    ),
    "mind_eeg_large": ModelStyle(
        key="mind_eeg_large",
        full_name="MIND-EEG-Large",
        multiline_name="MIND-EEG-\nLarge",
        color="#1B7F3A",
        marker="+",
        linestyle="-",
    ),
    "eog_confound": ModelStyle(
        key="eog_confound",
        full_name="Bipolar Electrooculogram",
        multiline_name="Bipolar\nElectrooculogram",
        color="#C0392B",
        marker="x",
        linestyle="--",
    ),
}

# Semantic colors for physiological concepts (Stage 2 & Stage 4)
CONCEPT_COLORS = {
    "target": "#005A9C",
    "standard": "#6E7781",
    "difference": "#D55E00",
    "contralateral": "#008B74",
    "ipsilateral": "#6E7781",
    "veog": "#C0392B",
    "pz_waveform": "#008B74",
    "motor_rt": "#6C5CE7",
    "patch_500ms": "#D55E00",
    "patch_1000ms": "#B84A8C",
    "montage_a": "#005A9C",
    "montage_b": "#D55E00",
    "placeholder_border": "#B86B00",
}

# Canonical condition labels (unabbreviated)
CONDITIONS = {
    "within": "Within-Participant",
    "cross": "Cross-Participant",
    "uncleaned": "Uncleaned Scalp Electroencephalography",
    "eog_regressed": "Electrooculogram-Regressed",
    "raw_broadband": "Raw Broadband Potential",
    "surface_laplacian": "Surface Laplacian Current Source Density",
    "pretrained": "Pretrained Weights",
    "random_init": "Randomly Initialized Weights",
    "intact": "Intact Phase-Locked Waveform",
    "phase_scrambled": "Fourier Phase-Scrambled Surrogate",
    "unseen_probe": "Out-of-Participant Probe",
    "source_probe": "Source-Participant Probe",
}


def tint(hex_col: str, alpha: float = 0.34) -> tuple[float, float, float, float]:
    r, g, b = mcolors.to_rgb(hex_col)
    return (r, g, b, alpha)
