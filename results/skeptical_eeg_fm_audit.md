# Pretraining, Preprocessing, or Projection? Complete Mechanistic & Psychometric Audit of Open EEG Foundation Models

**Compiled Manuscript & Blueprint:** [main.pdf](file:///Users/fulkanjou/EEGFound/paper/main.pdf) · [main.tex](file:///Users/fulkanjou/EEGFound/paper/main.tex) · [OUTLINE.md](file:///Users/fulkanjou/EEGFound/paper/OUTLINE.md) · [stats_macros.tex](file:///Users/fulkanjou/EEGFound/paper/stats_macros.tex) · [make_paper_figures.py](file:///Users/fulkanjou/EEGFound/paper/make_paper_figures.py)

> [!IMPORTANT]
> **Executive Takeaway Across 102,925 ERP CORE Trials (`N = 40 × 7` Paradigms) & `N = 30` Motor-Imagery CSD Dissection:**
> 1. **Within-Subject Equivalence / Classical Lead:** On strictly unseen `P3` (`N = 40`, 8,000 trials) and `N2pc` (`N = 40`, 12,807 trials), zero-pretraining `Matched xDAWN` and `Canonical MVPA` match or outperform all five foundation models (`0.770` vs. `REVE-Large` `0.768` and `Universal-Brain` `0.761` on `P3`, `BF_01 = 3.50`; `0.710` vs. `0.690` and `0.684` on `N2pc`) in seconds on CPU while preserving millisecond timing and dipolar posterior scalp topographies.
> 2. **Selective Cross-Subject Lift + Classical Ocular Synergy:** `Universal-Brain (85M)` achieves a genuine cross-subject win on strictly unseen `P3` (`0.808` vs. `Matched Linear + PSD` `0.783`, `Δ = +0.025`, `q_FDR = 0.0027`, rising to **`0.814`** when paired with classical EOG regression) and a modest edge on held-out `N400` (`0.770` vs. `0.732`), while tying or trailing zero-pretraining baselines on unseen `N2pc` (`0.711` vs. `0.712`), held-out `N170` (`0.745` vs. `0.748`), `ERN`, `LRP`, and `MMN` (39,227 trials).
> 3. **Four Leaderboard Confounds Exposed:** Unmatched broadband/scaling preprocessing (`2 × 2 × 2` factorial), random-weight high-dimensional reservoir projection (`REVE-Large` random weights reach `0.768` vs. `0.787` pretrained on `P3` and `0.703` vs. `0.704` on `N2pc`), pretraining-subject overlap (`+0.038` `N170` inflation on `Universal-Brain`'s 32 corpus-seen subjects, `p = 0.036`), and far-field volume-conducted frontal eye dipoles exposed by spherical-spline Surface Laplacian (`CSD`) filtering.

---

## Unified Condition Names & Semantic Color System

Every figure in [paper/figures/](file:///Users/fulkanjou/EEGFound/paper/figures) uses a single semantic color palette where each model owns a fixed signature color across all panels, and paired manipulations (Within vs. Cross, Raw vs. EOG-Cleaned / `CSD`, Frozen vs. Fine-Tuned, Random vs. Pretrained) compare a **34% tinted fill with solid outline** against a **100% solid fill** of that model's color:

| Condition Name | Category & Input Specification | Signature Color |
| :--- | :--- | :--- |
| `Textbook ERP` | Single canonical electrode & time-window mean amplitude (1 parameter) | Slate Gray (`#6E7781`) |
| `Canonical MVPA` | `0.1–30 Hz`, `-200..0 ms` baseline, `50 Hz` waveform + Ledoit–Wolf LDA | Sky Blue (`#4A90D9`) |
| `Matched Linear + PSD` | Input-matched `0.1–75 Hz`, `RobustScaler`, `50 Hz` waveform + 6-band Welch PSD | Deep Navy (`#005A9C`) |
| `Matched xDAWN` / `CSP+LDA` | Input-matched xDAWN Riemannian (`ERP`) or `8–30 Hz` Common Spatial Patterns (`MI`) | Emerald Teal (`#008B74`) |
| `FB-Riemann` / `EEGNet` | Broadband 5-band Riemannian (`#2CA58D`) / 2.5k-param scratch CNN (`#2B9EB3`) | Seafoam / Steel Cyan |
| `Universal-Brain (85M)` | `universal-brain-base`, `200 Hz`, `0.1–75 Hz`, `RobustScaler`, `500 ms` patch | Vermilion (`#D55E00`) |
| `REVE-Large (390M)` | `brain-bzh/reve-large`, `200 Hz`, `0.5–95 Hz`, z-score, `1000 ms` patch | Rose Mauve (`#B84A8C`) |
| `LUNA-Huge (312M)` | `PulpBio/LUNA` (`huge`), `256 Hz`, `0.1–75 Hz`, window z-score, `156 ms` patch | Golden Amber (`#E09100`) |
| `CBraMod (4.9M)` | `cbramod-pretrained`, `200 Hz`, `0.3–75 Hz`, `100 µV` scale, `1000 ms` patch | Burgundy (`#7A1E48`) |
| `LaBraM (5.8M)` | `labram-pretrained`, `200 Hz`, `0.1–75 Hz`, `100 µV` scale, `1000 ms` patch | Soft Plum (`#8E6BBE`) |

---

## 1. Complete 40-Participant, 7-Component ERP CORE Benchmark (`102,925` Trials)

![Figure 1: Complete 40-Participant ERP CORE Benchmark](/Users/fulkanjou/.gemini/antigravity/brain/32b2c19b-ebaa-4786-8651-cc80fad9b34a/fig1_erpcore_benchmark.png)

Cells report **Within-Subject (`N = 40`) / Cross-Subject AUROC**. For strictly unseen `P3` and `N2pc`, Cross-Subject uses 5-fold subject-disjoint CV across all 40 participants; for `N170–N400` (where 32/40 subjects were in `Universal-Brain` pretraining), Cross-Subject is evaluated strictly on the **8 held-out test participants** trained on the remaining 32 participants:

| Model | `P3` (Unseen) | `N2pc` (Unseen) | `N170` (Held-Out) | `ERN` (Held-Out) | `LRP` (Held-Out) | `MMN` (Held-Out) | `N400` (Held-Out) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Textbook ERP` (1-Feature) | 0.629 / 0.648 | 0.546 / 0.567 | 0.562 / 0.560 | 0.703 / 0.679 | 0.708 / 0.724 | 0.548 / 0.561 | 0.675 / 0.666 |
| `Canonical MVPA` (`0.1–30 Hz`) | 0.740 / 0.739 | 0.671 / 0.693 | 0.840 / 0.736 | 0.937 / 0.929 | 0.829 / 0.850 | **0.603** / **0.619** | 0.700 / 0.719 |
| `Matched Linear + PSD` | 0.751 / 0.783 | 0.677 / **0.712** | 0.771 / 0.742 | 0.923 / 0.934 | 0.802 / 0.838 | 0.566 / 0.615 | 0.693 / 0.732 |
| `Matched xDAWN` + Riemann | **0.770** / 0.764 | **0.710** / 0.707 | 0.837 / — | 0.938 / — | **0.871** / — | 0.579 / — | 0.718 / — |
| `EEGNet` (Scratch CNN) | 0.684 / 0.779 | 0.652 / 0.710 | 0.605 / — | 0.923 / — | 0.795 / — | 0.567 / — | 0.679 / — |
| `Universal-Brain` (85M) | 0.761 / **0.808** | 0.690 / 0.711 | *0.869*\* / **0.745** | 0.938 / 0.948 | 0.841 / **0.857** | 0.575 / 0.599 | 0.717 / **0.770** |
| `REVE-Large` (390M) | 0.768 / 0.787 | 0.684 / 0.704 | 0.829 / 0.717 | **0.941** / **0.949** | 0.850 / 0.851 | 0.557 / 0.612 | **0.722** / 0.752 |
| `LUNA-Huge` (312M) | 0.741 / 0.766 | 0.622 / 0.639 | 0.763 / 0.698 | 0.903 / 0.920 | 0.693 / 0.730 | 0.557 / 0.584 | 0.690 / 0.680 |
| `CBraMod` (4.9M) | 0.695 / 0.722 | 0.627 / 0.663 | 0.731 / 0.670 | 0.879 / 0.898 | 0.736 / 0.779 | 0.526 / 0.585 | 0.692 / 0.703 |
| `LaBraM` (5.8M) | 0.619 / 0.652 | 0.576 / 0.608 | 0.699 / 0.635 | 0.838 / 0.856 | 0.661 / 0.720 | 0.513 / 0.546 | 0.613 / 0.632 |

*\*Note on `N170` Pretraining-Exposure Inflation:* Splitting `N170` into `Universal-Brain`'s 32 corpus-seen vs. 8 strictly unseen participants reveals a `+0.037` advantage on pretraining-seen subjects versus `−0.001` on unseen subjects (`DiD = +0.038, p = 0.036`). Intended two-phase fine-tuning (`LP-FT`, Panel D) rescues `CBraMod` (`0.722 → 0.781`) and `LaBraM` (`0.652 → 0.691`) on unseen `P3`, confirming frozen probing understates smaller encoders, yet still lands at or below zero-pretraining `Matched Linear + PSD` (`0.783`).

---

## 2. `2 × 2 × 2` Preprocessing Factorial & Bidirectional Ocular Cleaning (`N = 40`)

![Figure 2: Preprocessing Factorial and Bidirectional Ocular Cleaning](/Users/fulkanjou/.gemini/antigravity/brain/32b2c19b-ebaa-4786-8651-cc80fad9b34a/fig2_preprocessing_factorial.png)

- **Baseline Subtraction Dominates Within-Subject Accuracy:** Across 40-participant `P3` and `N170`, `-200..0 ms` baseline subtraction contributes `+0.035` and `+0.042` within-subject AUROC (`+0.004` and `+0.005` cross-subject), `75 vs. 30 Hz` low-pass has zero effect (`+0.0001`), and per-subject `RobustScaler` drives cross-subject transfer (`+0.003` on `P3`, `+0.011` on `N170`).
- **Two-Sided Ocular Duality:** When blinks are orthogonal to centrally presented stimuli (`P3`, pure bipolar `HEOG = 0.532`), EOG regression acts as variance suppression and lifts `Universal-Brain` to **`0.774` within / `0.814` cross**. When targets are spatially lateralized (`N2pc`, pure bipolar `HEOG = 0.682` cross / `0.694` within), EOG regression strips systematic horizontal eye-movement confounds (`Universal-Brain` `0.711 → 0.674`, `REVE-Large` `0.704 → 0.666`).

---

## 3. Mechanistic Dissection: Random Projections, Dipole Cancellation & Spectral Shortcuts

![Figure 3: Mechanistic Dissection](/Users/fulkanjou/.gemini/antigravity/brain/32b2c19b-ebaa-4786-8651-cc80fad9b34a/fig3_mechanistic_dissection.png)

- **Random-Weight Reservoir Control (`N = 40`):** Frozen randomly initialized `REVE-Large` (`36,480`-dim projection) already reaches `0.768` vs. `0.787` pretrained on `P3` and `0.703` vs. `0.704` pretrained on `N2pc`, whereas `Universal-Brain` shows genuine representation lift over random weights (`0.766 → 0.808` on `P3`; `0.688 → 0.711` on `N2pc`).
- **Dipole Cancellation Under Global Mean-Pooling:** Averaging across electrode tokens collapses dipolar ERPs across all 7 ERP CORE tasks (`−0.121` on `N2pc`, `−0.202` on `LRP`, `−0.115` on `N170`); preserving spatiotemporal tokens is mandatory.
- **Fourier Phase-Scrambling Staircase (`N = 40`):** Destroying phase-locked ERPs while preserving exact single-trial power spectra collapses `20 ms Canonical MVPA` to chance (`0.496`) but leaves `500 ms Universal-Brain` (`0.608`) and `1000 ms REVE-Large` (`0.631`) retaining ~50% of their signal via non-phase-locked spectral power.

---

## 4. Millisecond Temporal Fidelity & Scalp Attribution Topomaps (`P3`, `N = 40`)

![Figure 4: Temporal Generalization and Scalp Topographies](/Users/fulkanjou/.gemini/antigravity/brain/32b2c19b-ebaa-4786-8651-cc80fad9b34a/fig4_temporal_and_topography.png)

- **Temporal Generalization vs. Patch Edges:** Classical `20 ms` TGM separates the transient diagonal N2 (`~220 ms`) from the sustained P300 memory-updating plateau (`320–620 ms`), which `Universal-Brain`'s `500 ms` token boundary slices directly in half.
- **Scalp Attribution Divergence:** Single-channel attribution topomaps show `Canonical MVPA` localizing cleanly to posterior-parietal P300 sites (`PO3 = 0.673`, `Pz = 0.668`), whereas global self-attention shifts token attribution onto left central motor cortex in `Universal-Brain` (`C3 = 0.764`, `FCz = 0.762`, reflecting button-press dynamics) and anterior sites in `REVE-Large` (`Fz/Fp2 = 0.746`). Because `Universal-Brain` recruits broadband motor/post-response dynamics, it decodes Fast-RT vs. Slow-RT target trials (`182 ms` behavioral gap) more strongly than narrowband `Canonical MVPA` (`0.716` vs. `0.621` within; `0.683` vs. `0.633` cross).

---

## 5. Psychometric Reliability, Statistical Power & The Within-Subject Validity Trap (`P3`, `N = 40`)

![Figure 5: Psychometric Reliability, Power, and Behavioral Coupling](/Users/fulkanjou/.gemini/antigravity/brain/32b2c19b-ebaa-4786-8651-cc80fad9b34a/fig5_psychometrics_power_behavior.png)

- **Within-Subject Validity Trap:** Fitting classifiers *within* each participant achieves high split-half consistency (`r_SB = 0.85–0.95`) but near-zero across-subject construct validity with canonical `Pz` P300 after controlling for `VEOG`, tonic alpha, and pre-stimulus RMS noise (`partial r = 0.08–0.12`).
- **Cross-Subject Hyperplane Advantage:** Projecting participants onto a fixed *cross-subject* hyperplane simultaneously achieves high internal consistency (`r_SB = 0.79–0.88`), strong discriminant-controlled P300 construct validity (`partial r = 0.43–0.52`), 3–4× higher measurement `SNR / SME` (`4.53–7.03` vs. `1.84` univariate `Pz`), >85% statistical power at `N = 12` with only `K = 10` trials, and significant single-trial reaction-time coupling (`ρ = +0.073` to `+0.119`, all `p < 0.025`). Zero-pretraining `Matched Linear + PSD` captures 77% of `Universal-Brain`'s `SNR / SME` gain while retaining slightly higher P300 specificity (`partial r = 0.495` vs. `0.434`).

---

## 6. Non-ERP Motor Imagery Dissection: Volume Conduction vs. Surface Laplacian `CSD` (`N = 30`)

![Figure 6: PhysioNet Motor Imagery Surface Laplacian CSD Dissection](/Users/fulkanjou/.gemini/antigravity/brain/32b2c19b-ebaa-4786-8651-cc80fad9b34a/fig6_eegbci_csd_dissection.png)

- Even after physically removing all frontal electrodes (`21-Ch` central `FC/C/CP` sensorimotor strip), raw broadband `Matched Linear + PSD` (`0.823`), `CBraMod` (`0.795`), and `LUNA-Huge` (`0.763`) appear to beat narrowband `8–30 Hz CSP + LDA` (`0.684`).
- Applying full-cap spherical-spline **Surface Laplacian (`CSD`)** to remove far-field volume conduction while sharpening local radial cortical currents *improves* `CSP + LDA` (`0.684 → 0.698` cross; `0.609 → 0.632` within) while collapsing `Matched Linear + PSD` (`0.642`), `CBraMod` (`0.628`), `REVE-Large` (`0.620`), and `LUNA-Huge` (`0.570`), demonstrating that raw motor-strip broadband gains rode volume-conducted frontal eye dipoles. Once volume conduction is removed, zero-pretraining `CSP + LDA` leads every foundation model both within and across participants.
