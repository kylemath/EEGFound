# EEGFound

**Pretraining, Preprocessing, or Projection? A Mechanistic and Psychometric Audit of Open EEG Foundation Models for Human Psychophysiology**

<p align="center">
  <img src="screenshot.png" alt="EEGFound: Mechanistic and Psychometric Audit of Open EEG Foundation Models" width="720" />
</p>

---

## Project Goal

Self-supervised electroencephalography (EEG) foundation models have scaled from 5M to nearly 400M parameters with broad claims of universal, montage-agnostic representation learning across human electrophysiology. However, clinical pathology leaderboards rarely test the scientific criteria that matter for **human cognitive, affective, and sensorimotor psychophysiology**: single-trial decoding under matched signal conditioning, millisecond temporal precision, dipolar scalp interpretability, sample efficiency across realistic participant and trial budgets, psychometric reliability and construct specificity, and robustness to volume-conducted ocular artifacts.

The goal of **EEGFound** is to provide a reproducible, steelmanned **empirical, mechanistic, and psychometric audit** of the six largest open-weight continuous EEG foundation models (up to 390M parameters and 800,000 hours of pretraining) against modern zero-pretraining psychophysiological pipelines—replacing all-or-nothing claims with an empirically calibrated division of labor and mandatory benchmark controls.

Specifically, the project investigates four linked research pillars:

1. **Matched Psychophysiological Benchmarking (`benchmark/`, `paper_v2/`):** Compare six open-weight EEG foundation models (under frozen structured spatiotemporal probes, multi-query attentive pooling, and warmup-guarded two-phase fine-tuning/LoRA) against canonical univariate ERPs, baseline-corrected Ledoit–Wolf shrinkage MVPA, unsupervised Riemannian-recentered xDAWN and filter-bank tangent-space classifiers, and compact convolutional networks (`EEGNet`, `ShallowFBCSPNet`) across three public human EEG cohorts with strict pretraining-corpus overlap stratification.
2. **Progressive Four-Stage Funnel & Operational Decision Framework (`funnel_revamp/`):** Consolidate empirical decoding, sample-efficiency crossovers, cross-hardware/disjoint-montage transfer, three-domain neurophysiological signals, white-box controls, and a turnkey zero-overlap laboratory cohort adapter into a unified figure/table storyboard and practical decision guide for human EEG labs.
3. **White-Box Mechanistic Interpretability (`mech_interp/`):** Look directly inside pretrained input stems, transformer residual streams, attention heads, register tokens, Matryoshka sparse autoencoders (SAEs), MLP transcoders, and multimodal tokenizers to explain *why* EEG foundation models behave as they do (spectral high-pass filtering, heavy-tailed weight spectra, cross-session biometric manifolds, P300-MLP vs. ocular-attention double dissociation, and linear ocular erasure limits).
4. **Three-Domain "Inverse ICA" Back-Projection Feasibility (`inverse_projection/`):** Test whether single scalar decision nodes and monosemantic SAE latents in nonlinear EEG foundation models can be faithfully projected back onto scalp EEG across **Time** (evoked voltage), **Frequency/Time–Frequency** (induced Morlet ERSP and ITPC), and **Space** (30-channel topographies), verified by closed-loop re-injection and surgical subtraction.

---

## Key Findings at a Glance

- **Within-subject parity & speed:** At standard session lengths ($\ge 100$ trials), zero-pretraining Riemannian-recentered xDAWN and shrinkage MVPA pipelines match or outperform every 5M–390M foundation model in seconds on CPUs while preserving millisecond onset latency, localized dipolar scalp topographies, and construct specificity for canonical components (e.g., parietal P3b).
- **Where foundation models genuinely help:** Coordinate-aware pretraining (`Universal-Brain`, 85M) and ocular-cleaned compact fine-tuning (`CBraMod LP-FT`, 4.9M) deliver reproducible gains in four concrete regimes:
  1. **Cross-subject active oddball transfer** (`Universal-Brain` P3 AUROC `0.819` vs. `0.787` input-matched `Linear + PSD`, $\Delta = +0.031$, $q_{\mathrm{FDR}} = 0.0004$).
  2. **Low-budget calibration**—few-participant ($N_{\mathrm{train}} = 1\text{--}8$, $\sim 4\times$ participant multiplier) and ultra-low-trial ($K_{\mathrm{train}} = 10\text{--}20$) regimes prior to the Riemannian covariance crossover at $K \approx 100\text{--}160$ trials.
  3. **Zero-interpolation disjoint-montage transfer** across completely non-overlapping 15-channel layouts ($A \cap B = \emptyset$) via MNI cortical-region pooling ($\Delta = +0.016$, $p = 0.018$ over 3D spherical-spline interpolation).
  4. **Ocular-cleaned compact adaptation**, where `CBraMod LP-FT` surpasses EOG-regressed classical baselines on lateralized `N2pc` ($p = 0.004$) and matches Riemannian decoding on surface-Laplacian (`CSD`) motor imagery.
- **Four resolved benchmark confounds:**
  1. *Preprocessing asymmetries* rooted in hard-coded high-pass drift suppression and mains notches inside pretrained first-layer weights.
  2. *Random-weight reservoir projection*, requiring 3-seed activation-norm-verified random-initialization controls.
  3. *Coarse-patch & readout bottlenecks*, including dipolar cancellation under single-query/mean pooling, non-phase-locked spectral shortcuts on brief passive transients (`MMN`), and Heaviside step-edge ringing under naive pre-response zero-masking.
  4. *Ocular shortcuts & amplifier reference polarity*, including volume-conducted eye movements that survive post-hoc linear erasure (`LEACE`/`INLP`) in wide 768–1280-D residual streams (requiring input-space EOG regression or surface Laplacian `CSD`) and BioSemi CMS/DRL vs. earlobe-referenced `g.USBamp` polarity inversions resolved by common-average referencing (CAR).

---

## Evaluated Models & Cohorts

### Open-Weight EEG Foundation Models

| Model | Venue | Checkpoint | Params | Patch ($T_{1\mathrm{s}}$) | Native Signal Conditioning |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **REVE-Large** | NeurIPS 2025 | `brain-bzh/reve-large` | 390.1M | 1000 ms ($T=1$) | 0.5–95 Hz, z-score, $\pm 15$ |
| **LUNA-Huge** | NeurIPS 2025 | `PulpBio/LUNA` (`huge`) | 311.8M | 156 ms ($T=7$) | 0.1–75 Hz, window z-score |
| **MIND-EEG-Large** | arXiv 2026 | `OrangeJuicy/mind-eeg` (`large`, 800k h) | 108.2M | 1000 ms ($T=1$, stride 900 ms) | 0.5–99.5 Hz, z-score, $\pm 15$ |
| **Universal-Brain** | Meta FAIR 2026 | `universal-brain-base` | 85.4M | 500 ms ($T=2$) | 0.1–75 Hz, RobustScaler, $\pm 20$ |
| **LaBraM** | ICLR 2024 | `labram-pretrained` | 5.8M | 1000 ms ($T=1$) | 0.1–75 Hz, $\div 100\;\mu\text{V}$ |
| **CBraMod** | ICLR 2025 | `cbramod-pretrained` | 4.9M | 1000 ms ($T=1$) | 0.3–75 Hz, $\div 100\;\mu\text{V}$ |

### Human EEG Datasets

- **ERP CORE** ([Kappenman et al., 2021](https://doi.org/10.18115/D5JW4R)): Complete 40-participant, 7-paradigm compendium (**102,925 trials**, 30 BioSemi ActiveTwo scalp channels + reserved bipolar EOG)—strictly unseen `P3` and `N2pc`, plus overlap-stratified `N170`, `ERN`, `LRP`, `MMN`, and `N400` ($N=8$ strict holdout for `Universal-Brain`, full $N=40$ 5-fold CV for zero-overlap encoders).
- **BNCI2014_009** ([Aricò et al., 2014](https://doi.org/10.1088/1741-2560/11/3/035008)): 10-participant visual P300 speller cohort (**17,280 trials**) recorded on an independent 16-channel earlobe-referenced g.tec `g.USBamp` amplifier (zero overlap across all six models).
- **PhysioNet EEGBCI** ([Schalk et al., 2004](https://physionet.org/content/eegmmidb/)): Complete valid **103-participant** left- vs. right-fist motor imagery archive, stratified onto `Universal-Brain`'s strictly unseen $N=20$ holdout cohort with full-cap broadband vs. 21-channel central motor-strip surface Laplacian (`CSD`) controls.
- **Custom Laboratory Cohort Adapter (`funnel_revamp/custom_dataset_spec.json`):** Drop-in pipeline for evaluating zero-overlap primary lab recordings (`.set`, `.fif`, `.vhdr`, `.edf`, `.bdf`, `.npz`) alongside the public cohorts.

---

## Repository Structure

```text
EEGFound/
├── benchmark/             # Core dataset loaders, baselines, FM wrappers, and benchmark/audit runners
├── paper/                 # Manuscript LaTeX source (main.tex, supplement.tex), automated stats macros, and figures
├── funnel_revamp/         # Progressive 4-stage figure/table revamp, hardening controls, and custom-cohort pipeline
├── mech_interp/           # Standalone 7-pillar mechanistic interpretability atlas & report (mech_interp/REPORT.md)
├── inverse_projection/    # Standalone 3-domain Haufe / Inverse-ICA feasibility study & report (inverse_projection/REPORT.md)
├── scripts/               # SLURM array job scripts for Digital Research Alliance of Canada (PAICE/Vulcan) GPUs
├── results/               # Verified JSON benchmark metrics and summary audits (large embedding caches gitignored)
├── data/                  # Local storage for downloaded public EEG cohorts (gitignored)
└── demo/                  # Minimal smoke-test scripts
```

Key entry-point documents inside the repository:
- Manuscript source & compiled PDF: [paper_v2/main.tex](paper_v2/main.tex), [paper_v2/supplement.tex](paper_v2/supplement.tex)
- Mechanistic interpretability report (7 pillars, 11 figures): [mech_interp/REPORT.md](mech_interp/REPORT.md) and [mech_interp/ADVERSARIAL_AUDIT.md](mech_interp/ADVERSARIAL_AUDIT.md)
- Three-domain inverse-projection feasibility report (5 figures): [inverse_projection/REPORT.md](inverse_projection/REPORT.md)
- Funnel revamp review guide & runner: [funnel_revamp/run_all.sh](funnel_revamp/run_all.sh)

---

## Quickstart & Reproducibility

### 1. Download Data & Verify Model Checkpoints

```bash
# Activate project virtual environment
source venv/bin/activate

# Download the ERP CORE compendium into data/erp_core/
python benchmark/download_erpcore.py

# Verify open-weight EEG foundation model checkpoints and coordinates
python benchmark/verify_models.py
```

### 2. Run Core Benchmarks & Manuscript Build

```bash
# Run ERP CORE and non-ERP (PhysioNet EEGBCI) suites (or submit via scripts/vulcan_*.slurm on HPC)
python benchmark/run_erpcore.py
python benchmark/run_non_erp.py
python benchmark/run_round2_revision.py

# Regenerate deterministic LaTeX stats macros, figures, and supplement
python paper/build_stats_macros.py
python paper/make_paper_figures.py
python paper/build_supplement.py
```

### 3. Run the Funnel Revamp, Mechanistic Interpretability, or Inverse-Projection Pipelines

```bash
# Progressive 4-stage funnel figures, tables, and storyboard PDF (pass --recompute-all to rerun compute stages)
./funnel_revamp/run_all.sh

# Standalone 3-domain Inverse-ICA back-projection study (Stages 1–5 + figures)
./inverse_projection/run_all.sh

# Standalone 7-pillar Mechanistic Interpretability Atlas (local or via mech_interp/vulcan_mi_array.slurm)
python mech_interp/01_weight_spectral_anatomy.py
# ... through 07_multimodal_ubm_anatomy.py, followed by:
python mech_interp/make_mi_figures.py
```

---

## Author & Contact

**Kyle E. Mathewson**  
Department of Psychology & Neuroscience and Mental Health Institute  
University of Alberta, Edmonton, AB, Canada  
Email: `kyle.mathewson@ualberta.ca`
