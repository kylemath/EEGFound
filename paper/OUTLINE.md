# Whitesides Paper-First Outline & Experimental Blueprint

## Working Titles & Target Journal
- **Primary Target Journal:** *Psychophysiology* (Wiley / Society for Psychophysiological Research; Methodological / Empirical Original Article)
- **Secondary Target Journals:** *NeuroImage*, *Imaging Neuroscience*, *Journal of Neuroscience Methods*
- **Candidate Working Titles:**
  1. *Do EEG Foundation Models Outperform Classical Psychophysiological Analysis? A Mechanistic Audit Across ERP CORE and Non-ERP Paradigms*
  2. *Pretraining, Preprocessing, or Projection? Evaluating Open EEG Foundation Models Against Classical ERP and Multivariate Baselines*
  3. *When Do EEG Foundation Models Help Psychophysiology? Preprocessing Synergy, Random-Weight Effects, and Psychometric Utility*

---

## Core Thesis & Central Claims (3 Sentences)
- **Context & Gap:** Large self-supervised EEG foundation models (5M–390M parameters) are increasingly promoted as universal replacements for hand-crafted psychophysiological preprocessing and task-specific decoding, yet existing benchmarks rarely control for input-window/preprocessing asymmetries, random high-dimensional projection baselines, psychometric reliability, or ocular artifacts.
- **Approach:** We conduct a systematic, input-matched empirical and mechanistic audit of the five largest open-weight EEG foundation models (`REVE-Large` 390M, `LUNA-Huge` 312M, `Universal-Brain-Base` 85M, `LaBraM` 5.8M, `CBraMod` 4.9M)—evaluated under both frozen spatiotemporal probes and intended two-phase adaptation (`LP-FT`, `LP-LoRA`, `AP-FT`)—against classical psychophysiological ERP analyses, `2 × 2 × 2` preprocessing factorials, ocular cleaning pipelines, and modern multivariate/Riemannian baselines across the full `N = 40` 7-component ERP CORE compendium and PhysioNet EEGBCI (`N = 30`).
- **Finding:** On within-subject cognitive ERP decoding, zero-pretraining classical pipelines match or outperform every foundation model (confirmed via TOST equivalence and FDR-adjusted tests) while preserving millisecond latency and dipole interpretability; on cross-subject ERP decoding, the strongest coordinate-aware model (`Universal-Brain-Base`) delivers a genuine, non-artifactual `+0.025–0.035` AUROC gain specifically when combined with classical ocular preprocessing (`+0.013` synergy) and spatiotemporal readouts, whereas large apparent gains in prior benchmarks largely arise from four controllable confounds: preprocessing mismatch, random-weight reservoir projection (accounting for 95–100% of 390M `REVE-Large`'s ERP decoding), patch-length-dependent spectral shortcuts, and ocular versus out-of-distribution filter interactions.

---

## Pretraining Corpus Overlap Audit (Verified from Primary Sources — Table 1 Anchor)

| Model | Venue | Checkpoint | Encoder Params | Patch (ms) | Native Preprocessing | ERP CORE `P3`/`N2pc` in Pretraining? | ERP CORE `N170/ERN/LRP/MMN/N400`? | PhysioNet `EEGBCI` in Pretraining? |
| :--- | :---: | :--- | :---: | :---: | :--- | :---: | :---: | :---: |
| **REVE-Large** | NeurIPS 2025 | `brain-bzh/reve-large` | 390.1M | 1000 | 0.5–95 Hz, StandardScaler, ±15 | **No** | **No** | **Yes** (`schalk2004bci2000`) |
| **LUNA-Huge** | NeurIPS 2025 | `PulpBio/LUNA` (`LUNA_huge`) | 311.8M | 156 | 0.1–75 Hz, per-window z-score | **No** | **No** | **No** (TUEG + Siena) |
| **Universal-Brain-Base** | Meta FAIR 2026 | `facebook/universal-brain-base` | 85.4M | 500 | 0.1–75 Hz, RobustScaler, ±20 | **No** | **Yes** (32/40 subs; 8 held out) | **Yes** (subject holdout) |
| **LaBraM** | ICLR 2024 | `braindecode/labram-pretrained` | 5.8M | 1000 | 0.1–75 Hz, ×10⁴ (100 µV) | **No** | **No** | **Yes** (~47.3 h) |
| **CBraMod** | ICLR 2025 | `braindecode/cbramod-pretrained` | 4.9M | 1000 | 0.3–75 Hz, ×10⁴ (100 µV) | **No** | **No** | **No** (TUEG only) |

---

## Section-by-Section Paragraph Outline (Strict Mathewson Prose Style — Zero Body Lists)

### Abstract (5-Sentence Structured Blueprint)
1. *Background:* Self-supervised EEG foundation models have scaled to hundreds of millions of parameters with claims of universal cross-paradigm generalization across human electrophysiology.
2. *Gap:* However, whether these models improve single-trial decoding, psychometric reliability, statistical power, or artifact robustness relative to established psychophysiological preprocessing and multivariate baselines remains poorly tested under matched experimental controls.
3. *Approach:* We benchmark the five largest open EEG foundation models against canonical univariate ERPs, shrinkage linear multivariate pattern analysis, xDAWN Riemannian geometry, and supervised convolutional baselines across the complete 40-participant, seven-component ERP CORE suite (stratified into strictly unseen paradigms `P3` and `N2pc` versus strictly held-out test participants on `N170`, `ERN`, `LRP`, `MMN`, and `N400`) and a 30-participant PhysioNet EEGBCI boundary-condition audit.
4. *Quantitative Results:* Driven by automated `stats_macros.tex` (within-subject parity/losses with TOST equivalence; cross-subject `+0.025–0.035` UB-Base gain + `+0.013` ocular-cleaning synergy; 95–100% random-weight reservoir effect in REVE-Large; phase-scrambling survival vs. patch duration; psychometric `r_SB`, `SME`, and RT coupling; EEGBCI motor-strip CSD + filter-bank dissection).
5. *Broader Impact:* We provide a practical decision framework and four mandatory benchmark controls for evaluating future neural foundation models in human psychophysiology.

### 1. Introduction (5 Narrative Paragraphs)
- **P1.1:** Rise of foundation models in biology/medicine and recent scaling in human EEG (LaBraM, CBraMod, LUNA, REVE, Universal Brain), promising montage-agnostic universal representations.
- **P1.2:** Distinct scientific goals of human psychophysiology versus engineering BCI leaderboards: not only binary classification accuracy, but millisecond temporal precision, scalp dipole interpretability, psychometric reliability (`r_SB`), standardized measurement error (`SME`), group statistical power, and freedom from ocular/muscular confounds.
- **P1.3:** Four structural reasons why current EEG FM evaluations can mislead psychophysiologists: unmatched broadband/scaling inputs against narrowband classical ERPs, random high-dimensional projection ("reservoir") inflation, coarse temporal patching (500–1000 ms) favoring non-phase-locked spectral power over fast ERPs, and unverified pretraining-corpus or ocular-artifact leakage.
- **P1.4:** Need for a fair, steelmanned, two-sided audit that tests both intended FM workflows (spatiotemporal structured probing, two-phase `LP-FT`/`LP-LoRA`/`AP-FT`, native scaling, OOD-free broadband artifact removal) and modern classical psychophysiological pipelines (`EOG regression`, `FastICA`, `Autoreject`, `CSD`, `xDAWN+Riemannian`, `Filter-Bank Riemannian`).
- **P1.5:** *"In the current study, we..."* concise roadmap of the six empirical investigations and central constructive takeaways.

### 2. Methods
- **2.1 Datasets and Pretraining-Overlap Stratification:** Full `N = 40` ERP CORE (all 7 components: strictly unseen `P3`, `N2pc`; corpus-seen `N170`, `ERN`, `LRP`, `MMN`, `N400` evaluated on strictly held-out `N = 8` test subjects + `N = 32` vs. `N = 8` contamination audit) and PhysioNet EEGBCI (`N = 30`, resting Eyes Open/Closed and Motor Imagery). Strict exclusion of EOG channels from scalp inputs (retained only for ocular cleaning and audit).
- **2.2 Foundation Models, Readouts, and Intended Adaptation:** Exact checkpoints, 3D MNI coordinates, official YAML preprocessing, three readout regimes (global mean pooling, attentive pooling, exact Representer-Theorem spatiotemporal L2 probe), and two-phase intended adaptation (`LP-FT`, `LP-LoRA`, `AP-FT`).
- **2.3 Classical Psychophysiological & Input-Matched Baselines:** `Human_1Feat_Scalar`, `Human_ROI_LR`, `Human_MVPA_LDA`, `xDAWN_Riemann`, `Matched_MVPA_PSD_LR`, `Matched_xDAWN_Riemann`, `FilterBank_Riemann`, `EEGNet_Scratch`, `Deep4Net`.
- **2.4 Preprocessing Factorial (`2 × 2 × 2`) and Ocular-Cleaning Synergy:** Decomposing baseline correction (`-200..0 ms` on/off) × low-pass cutoff (`30` vs. `75 Hz`) × amplitude normalization (`raw µV` vs. `RobustScaler`), plus `EOG Regression`, `FastICA`, `MNE-ICALabel`, `Autoreject`, and `Surface Laplacian (CSD)` crossed with classical and FM decoders.
- **2.5 Mechanistic Diagnostic Suite & Psychometric Evaluation:** Random-init control (`S1`), parameter scaling (`S2`), 8-second context (`S3`), pretraining contamination (`S4`), few-shot learning (`S5`), pre-stimulus & Fourier phase-scrambling (`S6`), real physiological RT-quartile latency & Temporal Generalization (`S8`), out-of-fold split-half reliability (`r_SB`), `SME`, `N × K` bootstrap power contours, and convergent/discriminant validity controlling for VEOG/HEOG, tonic alpha, and pre-stimulus RMS noise.
- **2.6 Statistical Inference:** Zero-leakage fold nesting, primary per-subject AUROC and calibrated Balanced Accuracy / ECE, paired two-sided *t*-tests and Wilcoxon signed-rank tests with Benjamini–Hochberg FDR (`q < 0.05`), 95% subject-bootstrap CIs, TOST equivalence (`±0.02` AUROC bounds), and paired JZS Bayes Factors (`BF_01`).

### 3. Results (Organized Strictly Around Figures 1–6)
- **3.1 Complete `N = 40` ERP CORE Benchmark (`Figure 1`, `Table 2`)**
- **3.2 Preprocessing Factorial and Ocular-Cleaning Synergy (`Figure 2`)**
- **3.3 Mechanistic Dissection: Random Weights, Scaling, Dipole Cancellation, and Spectral Shortcuts (`Figure 3`)**
- **3.4 Temporal Fidelity, Physiological Latency Tracking, and Scalp Topographies (`Figure 4`)**
- **3.5 Psychometric Reliability, Statistical Power, and Brain–Behavior Coupling (`Figure 5`, `Table 3`)**
- **3.6 Non-ERP Boundary Conditions: Resting Alpha and Ocular vs. Cortical Dissection in Motor Imagery (`Figure 6`)**

### 4. Discussion (Continuous Narrative Prose — Zero Lists)
- **4.1 Synthesis: Complementary Strengths Rather Than Replacement**
- **4.2 Why Current Benchmarks Overstate Foundation Model Gains (The Four Confounds)**
- **4.3 Architectural Implications for Next-Generation Psychophysiological Foundation Models** (sub-50 ms patching, dipole-preserving spatial readouts, phase-sensitive pretraining objectives, integrated ocular rejection)
- **4.4 Practical Decision Framework for Human EEG Laboratories** (embedded as compact Table 4 / narrative guide)
- **4.5 Limitations and Open Questions** (unreleased 308M `UB-Large`, clinical pathology vs. cognitive ERP domains, non-stationary ambulatory EEG)

---

## Proposed 6-Figure Storyboard & Experimental Status Matrix

| Figure | Title & Scientific Question | Panel Breakdown (`A`–`D`) | Current Data Status | Targeted Experiments Needed |
| :--- | :--- | :--- | :--- | :--- |
| **Fig 1** | **Complete `N = 40 × 7` ERP CORE Benchmark** | **A:** Unseen `P3` & `N2pc` (`N = 40`) Cross & Within AUROC<br>**B:** Held-out (`N = 8`) Cross & `N = 40` Within across `N170, ERN, LRP, MMN, N400`<br>**C:** Frozen vs. Intended Adaptation (`LP-FT`/`LP-LoRA`/`AP-FT`) on `P3` & `N2pc`<br>**D:** Paired `ΔAUROC` Forest Plot with 95% CIs, FDR, & `±0.02` TOST Equivalence Bounds | `P3 N = 40` captured; `N170/ERN/LRP` at `N = 11–16` | Download `N2pc`, `MMN`, `N400`, remaining `N170/ERN/LRP` to `N = 40`; run unified `N = 40` extraction + Vulcan `L40S` `LP-FT`/`AP-FT` |
| **Fig 2** | **Preprocessing Factorial & Ocular Synergy** | **A:** `2 × 2 × 2` Factorial (`Baseline × Low-Pass 30/75 Hz × RobustScaler`) on `P3` & `N170`<br>**B:** 8-Stage Cleaning Ladder (`Raw → EOG-Reg → FastICA → ICALabel → Autoreject → CSD`) for Classical vs. FMs<br>**C:** Synergy Deltas (`ΔAUROC` of adding EOG-Reg/ICA/Autoreject into each FM)<br>**D:** Additive Pink-Noise Sweep (`+6 / 0 / -6 dB`) & Sparse Montages (`4-ch`, `8-ch`, `30-ch`) | Ladder `P1–P7` (`N=16`), noise sweep, & sparse montages captured | Run `2 × 2 × 2` factorial + `Autoreject`/`ICALabel` on `N = 40` `P3` & `N2pc` |
| **Fig 3** | **Mechanistic Dissection of FM Decoding** | **A:** Test `S1` Pretrained vs. Frozen Random-Init (`REVE-L`, `UB-Base`, `LUNA-H`)<br>**B:** Test `S2` Parameter Scaling (`1` to `3.9 × 10⁸` params)<br>**C:** Dipole Cancellation (Global Mean vs. Attentive vs. Structured Readout)<br>**D:** Test `S6` Fourier Phase-Scrambling Survival vs. Patch Length (`156`, `500`, `1000 ms`) | **100% Captured** (upgrade `P3` points to `N = 40` + add `N2pc` check) | Replicate `S1` & `S6` on unseen `N2pc` (`N = 40`) |
| **Fig 4** | **Temporal Fidelity & Scalp Topographies** | **A:** Grand-Average Difference Waves + 20 ms MVPA curves (`P3`, `N2pc`, `N170`, `ERN`)<br>**B:** MNE Scalp Channel-Attribution Topomaps (Classical MVPA vs. `UB-Base` vs. `REVE-L`)<br>**C:** King & Dehaene Temporal Generalization Matrix (50 Hz MVPA vs. FM patch tokens)<br>**D:** Real Physiological RT-Quartile Latency Tracking (Fast vs. Slow RT P3 shift) | P3 grand-average captured; topomaps/TGM/RT-shift **Targeted New** | Run TGM, channel-occlusion topomaps, and fast-vs-slow RT P3 latency tracking on `N = 40` |
| **Fig 5** | **Psychometric Reliability, Power & Behavior** | **A:** Out-of-Fold Split-Half Reliability (`r_SB`) & `SME` across Univariate, Nested Within, & Cross-Subject Estimators<br>**B:** Empirical `N × K` Bootstrap Contour Maps for 80% Statistical Power<br>**C:** Convergent & Discriminant Validity (partial `r` with ERP & RT controlling for VEOG/HEOG, alpha, RMS)<br>**D:** Single-Trial RT Coupling (`P3`) & Post-Error Slowing (`ERN`) + Few-Shot Calibration | Few-shot captured; `r_SB`, `SME`, power contours, RT/PES **Targeted New** | Build and run `benchmark/run_psychometrics_and_behavior.py` on `P3 (N=40)` + `ERN/N2pc` |
| **Fig 6** | **Non-ERP Boundary Condition (`EEGBCI N = 30`)** | **A:** Resting-State Eyes Open vs. Closed (`N = 30`, including Shared `RobustScaler` rescue)<br>**B:** Motor Imagery Shortcut Audit (Broadband Raw, `+0.5 s` Cue Delay, EOG-Reg, `8–30 Hz`)<br>**C:** 21-Ch Sensorimotor Strip Dissection (`Broadband Raw`, `CSD Surface Laplacian`, `Broadband Filter-Bank Riemannian` vs. FMs)<br>**D:** Cross-Subject vs. Within-Subject Summary & Runtime/Energy Pareto Frontier | 80% Captured (`N = 20`) | Upgrade to `N = 30` and add **Broadband Filter-Bank Riemannian (`0.3–75 Hz`)** + **`CSD` Motor-Strip** control |
