# Author Response to Reviewers (Round 2 Package — `paper_v2`)

**Manuscript:** *Big Weights, Small Gains? Where EEG Foundation Models Actually Beat Classical Psychophysiology*  
**Revised Package:** `paper_v2/main.pdf` (`1.7 MB`, 0 LaTeX errors/warnings), `paper_v2/supplement.pdf` (`4.9 MB`, 0 LaTeX errors/warnings), `funnel_revamp/tex/fig7_per_subject_supplement.pdf` (`4.79 MB`), regenerated figures in `funnel_revamp/figures/`, updated `paper_v2/references.bib`, and staged compute-heavy checklist in `paper_v2/TODO_RERUNS.md`.

We thank all four reviewers (Dr. Emily S. Kappenman, Dr. Hubert Banville, Dr. Kara D. Federmeier, and Prof. Stefan Haufe) for an extraordinarily sharp, code-level, and constructive Round-1 review. Below we respond point by point, clearly separating **Resolved in this Revision (Phases 1–4, zero GPU re-run)** from **Acknowledged & Queued for Compute-Heavy Re-Run (Phase 5 in `paper_v2/TODO_RERUNS.md`)**.

---

## 1. Response to Dr. Emily S. Kappenman

### Major Concerns
- **K-M1 (`MMN` next-stimulus/sequence leakage):**
  - *Completed now:* Ran a cohort-wide SOA & transition-rule audit across all `N = 40` ERP CORE `MMN` recordings (`39,195` intervals): median SOA = `0.587 s`, min = `0.523 s`, `p10 = 0.547 s`, `p90 = 0.627 s`, **`0.00%` deviant→deviant (`0/7,956`)** vs. **`25.50%` standard→deviant (`7,967/31,239`)**. Relabeled `[500, 1000] ms` as *next-stimulus / sequence-contaminated* in `main.tex`, `tab_T5`, and `figF10` (`"Truncate ≤500 ms (pre-next tone)"`), and added a `"Next tone (~587 ms)"` marker to `figF3A` bottom row.
  - *Queued (Phase 5, `TODO_RERUNS.md` §1):* Full re-run of classical, `EEGNet`, and all 5 FMs strictly truncated to `[0, 450]` / `[0, 500] ms`.
- **K-M2 (Inconsistent `>500 µV` railed-channel guard & `main.tex:118` mixed macros):**
  - *Completed now:* Fixed `main.tex` line 118 so guarded `CBraMod LP-FT` (`0.687`) is compared strictly to matched guarded `Matched Linear + PSD` (`0.674`, `Δ = +0.013`, `t = 2.64`, `p = 0.012`, Wilcoxon `p = 0.019`) and guarded `EEGNet Matched` (`0.678`, `Δ = +0.008`, `p = 0.092`, `BF01 = 1.51`) from `all5_cleaned_adaptation_v1.json`. Added `N170 sub-029 Oz` (`20.9 mV`) and `sub-009` railed `PO8` disclosures in `main.tex`.
  - *Queued (Phase 5, `TODO_RERUNS.md` §1):* Move `guard_recordings` into `benchmark/eeg_data.py` and re-run Stage 1 (`Table T2`, `Table T3`, `Table S2`, `Table S4`, `Table S7`, `F1`, `F4B`).
- **K-M3 (EOG regression passband mismatch & `FP2` self-regression):**
  - *Completed now:* Removed every `"passband-matched"` claim describing the current `0.3–30 Hz` bipolar EOG regression on `0.1 Hz`–Nyquist EEG across `main.tex` and `figF4A`; renamed `figF4B` title to `"Bipolar HEOG + VEOG Regression (0.3–30 Hz, N = 40)"` and `"Pure Bipolar HEOG Reference"`.
  - *Queued (Phase 5, `TODO_RERUNS.md` §1):* True passband-matched `0.1–30` / `0.1–75 Hz` blink-window regression, ICA blink-removal comparator, and saccade-rejected `N2pc` (`|HEOG| < 16/32 µV`).
- **K-M4 (High-pass filters, Widmann citation, `Canonical MVPA` window & `CAR + baseline`):**
  - *Completed now:* Cited `widmann2015digital` (plus `gramfort2013meg`, `jas2017autoreject`) in Methods and disclosed MNE FIR filtering, Morlet cycle schedule (`n_cycles = clip(0.35f, 2, 8)`), `0.1–75 Hz` unbaselined TFR vs. `0.1–30 Hz` baselined ERP voltage, and `Table S4A`'s `CAR + baseline` `Universal-Brain = 0.781` within-subject `P3` score.
  - *Queued (Phase 5, `TODO_RERUNS.md` §1–3):* `REVE 0.5 Hz` high-pass waveform distortion diagnostic and `[0.0, 1.0] s`-aligned `Canonical MVPA` column/row in `Table T2/T3`.
- **K-M5 (`sub-005` `ERN`, `85.0%` retention, `P9/P10`):**
  - *Completed now:* Explicitly named `sub-005` (`n_err = 2`) for `ERN` exclusion in Methods and `Table T5`.
  - *Queued (Phase 5, `TODO_RERUNS.md` §1):* `P9/P10` vs. `CAR` vs. `CMS/DRL` comparison table on `P3` and `N2pc`.
- **K-M6 (`Table T3` psychometrics, SME formula, `85.0%` retention, `Williams–Steiger`):**
  - *Completed now:* Disclosed `85.0%` trial retention for `Cleaned Univariate ERP (Pz)`, wrote out the analytic `SME` formula and stratified `r_SB` caveat in Methods, and added BH-FDR `q`-values across all three `Table T3` Williams–Steiger comparisons (`UB q_BH = 0.049`, `Linear+PSD q_BH = 0.002`, `REVE-Large q_BH = 0.001` — all survive!).
  - *Queued (Phase 5, `TODO_RERUNS.md` §3):* Add `Recentered xDAWN`, `[0.0, 1.0] s` `Canonical MVPA`, matched `85%` clean-trials check, chronological split-half `r_SB`, and 1000-iter bootstrap `SME` + `Δr` CIs.
- **K-M7 (`F5` title & `F8D` `N170` overlap):**
  - *Completed now:* Annotated `F5` caption & `F5A` title with `(3/5 Encoders in A, C, D; 5/5 in B)` (retaining the main title per author decision until Phase 5 completes `LUNA`/`LaBraM`). Visibly badged `N170* (32/40 UB-seen)` on `figF8D` legend and `main.tex`.
  - *Queued (Phase 5, `TODO_RERUNS.md` §2):* Complete `LUNA-Huge`/`LaBraM` in `F5A/C/D` & `Table T4A`; replace `N170` with unseen `N2pc` in `F8D`.
- **K-M8 (`EEGBCI` `21-ch CSD` drops, MNE CSD params & `LUNA` chance):**
  - *Completed now:* Reported MNE CSD spline parameters (`m = 4, lambda = 1e-5`) and `kayser2006principal` in Methods. Updated Results (`main.tex`) to highlight broad broadband CSD drops (`Matched Linear+PSD −0.170`, `CBraMod LP-FT −0.211`) and `LUNA-Huge` falling to pure chance (`0.492`) on `64-ch 8–30 Hz`.
  - *Queued (Phase 5, `TODO_RERUNS.md` §1):* `21-ch Raw` vs. `CSD` power spectrum check.

### Minor Concerns & Figures
- **Resolved:** `sub-036` `n = 39` (`+0.234 ± 0.030`) standardized everywhere; hardcoded `+39.6%`, `q_BH`, `82.6%`, `32.1%` macro-wired; Spearman `ρ = +0.516` reported for `F7E`; `supplement.tex` `S4` (`figS_groupnorm_blink_scaling`) Panel B caption reconciled (`1.05 → 1.39` prefrontal vs. `+39.6%` `Fp/Pz` ratio + Q1 `2.10` outlier); `S8C` (`figS5C`) caption clarified (`0.180` vs. `0.668` railed topo cosine); `sub-009` railed `PO8` noted; `Raw Univariate ERP` polarity alignment clarified; `Table T4A` `CBraMod` random-init biometric footnote added; `Table S7` `CBraMod`/`LaBraM` demeaning lifts noted; `widmann2015digital`/`bae2018dissociable` cited; `figF2A` nudges enlarged; `figF3A` `P3 (300–600 ms)` bar, `N170` `155 ms` note, `MMN ~587 ms` line, `Total Morlet Power`, aligned `800 ms` axes; `figF4A` `"Blink ΔRMS (µV)"`; `figF7C` `"Global/Posterior Tonic Alpha Latent (n = 39 Active)"`; `figF7D` `sub-009*`/`sub-040` annotated; `figF10` `MMN` row updated.
- **Note on `F2C` / `F1A` / `F1C` / `Table S6` `EEGNet` runtime / `[PendingData]`:** `F1B`/`T2` retain `[PendingData]` per author decision while lab recordings are actively underway; `EEGNet` timing & `F2C` taper `± SEM` are queued in `TODO_RERUNS.md` §3.

---

## 2. Response to Dr. Hubert Banville

### Major Concerns
- **B-M1 (`MMN` `C >= 1e-4` clipping & Ridge ties):**
  - *Completed now:* Softened `main.tex` `MMN` headline to `"every multivariate zero-pretraining baseline"` under the standard nested-CV `L2` logistic probe, and explicitly reported **both** `REVE-Large` Ridge (`0.623` on `N=40`; `0.625` on unseen `N=8`) **and** `Universal-Brain` Ridge (`0.620` native / `0.629` 1-patch on unseen `N=8`), stating clearly that heavy-shrinkage Ridge statistically **ties** (not loses to) `EEGNet` (`p = 0.793`).
  - *Queued (Phase 5, `TODO_RERUNS.md` §1):* Extend `C` grid down to `1e-7` in `baselines.py`/`07` and log selected `C` per fold across `MMN` (`N=8` & `N=40`).
- **B-M2 (FM fairness upgrades):**
  - *Completed now:* Disclosed in `Table S7` Panel A caption that `Frozen AP` used a single untuned hyperparameter configuration and small `~5`-subject contiguous validation block.
  - *Queued (Phase 5, `TODO_RERUNS.md` §1–2):* `LaBraM` `60 Hz` notch fix (`benchmark/foundation_models.py:40`), tuned `AttentivePoolProbe`, `LUNA-Huge` CSD stem-unfreezing re-run past epoch-10 wall (`T_max = 30–50`, LR sweep), uniform `8.0 s` context slicing across all 5 FMs, `X_struct` MI flattening check, and `Universal-Brain` scaling ladder (`xtiny/tiny/small/base`).
- **B-M3 (`F8D` `N170` overlap & `S9B` `N=103`):**
  - *Completed now:* Badged `N170* (32/40 UB-seen)` directly in `figF8D` legend and `main.tex`; explicitly noted in `Table S9` Panel B caption that `N = 103` columns include in-corpus subjects (`UB 83/103`, `REVE*`, `LaBraM*`).
  - *Queued (Phase 5, `TODO_RERUNS.md` §2):* Cleaned `N2pc` `100-ms` stride and replacing `N170` in `F8D` with strictly unseen `N2pc`.
- **B-M4 (`F5A` units, `F5` 3/5 label, `F5B` below-random, `F5D` guardedness):**
  - *Completed now:* Fixed `main.tex` `CBraMod` `F5A` text to report plotted median-normalized gains **`0.700` / `2.142`** (noting raw column `L2` norms `0.279` / `0.855` parenthetically), clarified `REVE` `%/Hz` vs. ratio-to-random (`0.665` / `0.469`), labeled `F5A` twin axis `"CBraMod ||Col||_2 / Median (± SEM)"` with mathtext, shortened `"Milliseconds"` → `"ms"` in `F5B`, noted `(3/5 Encoders; Twin Axis for CBraMod)` / `(3/5 in A, C, D; 5/5 in B)`, explicitly discussed frozen `CBraMod (−0.022)` and `LaBraM (−0.066)` falling below random-init baselines on `P3`, and relabeled `F5D` dotted curve `"Retrained Train→Test OOF Guardedness"`.
  - *Queued (Phase 5, `TODO_RERUNS.md` §2–3):* `INLP` `ridge_alpha` sweep, `UB` multi-layer stem transfer function, `LUNA`/`LaBraM` `F5A/C/D`.
- **B-M5 (Title framing & out-of-scope FM regimes):**
  - *Completed now:* Retained the author-chosen title (*"Big Weights, Small Gains? ..."*) while sharpening the Abstract with concrete effect anchors (`+0.031 AUROC`, `~4×` participant multiplier) and adding a dedicated paragraph in Limitations explicitly scoping out continuous long-context tasks, clinical pathology screening, zero-shot multi-dataset/multi-modal transfer, and within-family parameter scaling (`ub_xtiny → base`).
- **B-M6 (Broken Supplementary Figure refs & minor fixes):**
  - *Completed now:* Fixed **every** off-by-2 Supplementary Figure reference in `main.tex` (`S5→S3`, `S6→S4`, `S7–S10→S5–S8`), fixed `DisjBToA` (`p = 0.115` directional individually), fixed `"solely because of reference-polarity inversion"` → `"reference-scheme mismatch and partial polarity inversion"`, noted `N170 sub-029 Oz`, quoted `-0.038` (`Mean+Max`) and `-0.098` (`LSE`) unshifted `0 ms` stride penalties in `main.tex` and `Table T5`, and macro-wired hardcoded numbers.

---

## 3. Response to Dr. Kara D. Federmeier

### Major Concerns
- **F-M1 (Cognitive constructs — `N400`, `ERN`/`LRP`, `P3b` confounds, `Target RT ρ` paradox):**
  - *Completed now:* Added dedicated construct discussion in Discussion covering **`N400`** (`+0.038` UB vs. Linear+PSD gap on unseen `N=8`, balanced 50/50 semantic task, `Table S3` DiD `−0.055` anomaly), **`ERN`/`LRP`** (response-locked + `Table S1` `ERN` replication + `sub-005`), **`P3b` rarity/motor/RT confounds**, and the **`Table T3` `Target RT ρ` paradox** (`+0.073` to `+0.116` multivariate vs. `−0.004` univariate `Pz`). Added `N400`/`ERN`/`LRP` row to `Table T5`.
- **F-M2 (Evoked vs. induced vs. total power):**
  - *Completed now:* Scrubbed all 5 residual `"induced"` labels in `tab_S1_fig7_subject_summary.tex` and `12_make_fig7_subject_supplement.py` → `"total"`. Reworded `"true zero-phase 8–13-Hz carrier ripples"` → `"zero-phase-filtered (forward–backward Butterworth) 8–13 Hz carrier oscillations"`. Nuanced `"phase-locked 2–7-Hz power"` in `main.tex` to distinguish broad slow evoked `P3b` energy from phase-reset oscillations. Disclosed `0.1–75 Hz` unbaselined TFR vs. `0.1–30 Hz` baselined voltage in Methods. Relabeled `F3B` `"Total Morlet Power at Pz (N = 40; Evoked ERP Retained)"`.
  - *Queued (Phase 5, `TODO_RERUNS.md` §3):* Pooled all-trial common-baseline and evoked-subtracted (induced) TFR sensitivity check in `01_compute_neuro_signals.py`.
- **F-M3 (Single-participant findings, Fold-1 SAE inversion, outliers & `w_i/C_i` math):**
  - *Completed now:* Documented Fold-1 SAE alpha inversion (`5/8` neg `oz_dB`, `4/8` neg `topo_cos`, `0/32` neg in Folds 2–5 due to independent per-fold dictionaries) in `main.tex` and annotated the cluster directly in `figS5A`; noted `sub-009` railed `PO8` and `sub-006` (`0.530`); clarified `figS5C` caption (`0.180` vs. `0.668` railed topo cosine); disclosed `sub-008` broadband EMG, `sub-030` clipping, and `sub-039` alpha ringing in `main.tex` & `supplement.tex`; explained mathematically why participant-specific `w_i, C_i` collapse to near-zero between-participant construct specificity; added Williams–Steiger test for `F7E` (`ERSP cos +0.494` vs. `topo cos −0.019`, `r_kh = +0.138`, `t(37) = 2.72, p = 0.010`).
  - *Queued (Phase 5, `TODO_RERUNS.md` §2–3):* Cross-fold aligned SAE dictionary and raw `sub-006/009/040` Pz ERP checks.
- **F-M4 (`F7A–C`, `F4D`, `F8B–D`, binomial null):**
  - *Completed now:* Discussed `F7A` prefrontal negativity & late `800–1000 ms` `Pz` undershoot, `F7B` post-decision blink release (`450–550 ms`), `F7C` global/posterior tonic alpha, `F4D` broad CSD drops, `F8B` rank-1 `0.498` vs. `60.6%` residual reconciliation, `F8C` `−0.098` `LSE` unshifted penalty, `F8D` `N170* (32/40 UB-seen)` badge, and `F7D` conservative binomial `p_0 = 0.50` (`34/40`, `p = 4.18 × 10⁻⁶`).
- **F-M5 (Prose pacing, archival hygiene & classic citations):**
  - *Completed now:* Split dense 180–280 word Results paragraphs into short thematic paragraphs; anchored Abstract with `+0.031 AUROC` / `4×` and plain phrasing; scrubbed internal paths (`TODO_RERUNS.md`, `funnel_revamp/...`, `data/custom_cohort/`) from archival text/tables/captions; fixed `Table T4` Panel B self-ref (`"see Supplementary Fig. S9"`); fixed APA `p`-values (`Table S1` `0.000→<0.001`, `Table S3` `-0.000→0.000`, `n.s.→CI spans 0`); harmonized `"Raw Univariate ERP"`; fixed broken `tab_S2` `\ref` labels; **removed wrong baked-in `"Supplement Figure S1/S3"` headers** from `figS2`/`figS4` and added `F1–F5` / `*` / `†` tile badges; added all classic citations (`Kutas & Hillyard 1980`, `Kutas & Federmeier 2011`, `Federmeier 2022`, `Donchin & Coles 1988`, `O'Connell 2012`, `Twomey 2015`, `Tallon-Baudry & Bertrand 1999`, `Makeig 1993/2004`, `Pfurtscheller & Lopes da Silva 1999`, `Klimesch 1999`, `Grandchamp & Delorme 2011`, `Cohen 2014`, `Mathewson 2009`, `Luck & Hillyard 1994`, `Bentin 1996`, `Näätänen 2007`, `Falkenstein 1991`, `Coles 1989`) and integrated previously uncited entries already in `references.bib`.

---

## 4. Response to Prof. Stefan Haufe

### Major Concerns
- **H-M1 (`"Inverse-ICA"` nomenclature):**
  - *Completed now:* Replaced `"Inverse-ICA"` throughout `main.tex`, `supplement.tex`, `tab_T4`, and `13_build_fig7_subject_supplement_tex.py` with `"Three-domain linear covariance back-projection (Haufe-style activation maps)"`.
- **H-M2 (`F8A` `0.1–30 Hz` vs. `0.1–75 Hz` passband, units, tapered band-stop):**
  - *Completed now:* Explicitly flagged in `main.tex` that `ub_haufe_evoked_share_pct` (`\InvUBDeltaHaufeEvokedPct = 82.6%`) was computed on `0.1–30 Hz` ERP input pending matched `0.1–75 Hz` recomputation, and macro-wired both delta shares.
  - *Queued (Phase 5, `TODO_RERUNS.md` §3):* Recompute `h_ev_sub` on matched `0.1–75 Hz`, replace dB-RMS `h_in_sub` with consistent linear-power metric, add input-scaled gradient `|X(f)·G(f)|` and linear `w_MVPA` gradient controls, replace brick-wall FFT zeroing with smooth tapered FIR/IIR band-stop, and save `40 × 5` shares for paired `t(39)` Delta-vs-Gradient test.
- **H-M3 (`F8B` clamps, `u_tr_f[-8:]`, rank-1 vs. `60.6%`):**
  - *Completed now:* Explained the reconciliation between rank-1 `0.498` collapse (removes the *shared* class-separating axis) and `60.6%` residual (high-dimensional variance unexplained by linear `0.1–30 Hz` + coarse 10-bin power).
  - *Queued (Phase 5, `TODO_RERUNS.md` §3):* Remove `max(0, rv)`/`max(rv, rc)` clamps, replace `u_tr_f[-8:]` with inner `GroupKFold`, match `demean_trials=True` in `_proj_out_rank1` + shared-phase spatial-preserving scramble null, separate between-class vs. within-class `R²`.
- **H-M4 (`F5D` `"Source-Fold Guardedness"`, `adv_alpha`, `INLP`):**
  - *Completed now:* Relabeled `F5D` dotted line `"Retrained Train→Test OOF Guardedness"`.
  - *Queued (Phase 5, `TODO_RERUNS.md` §3):* Nest `adv_alpha` inside each `7→1` split (`07:684–687`), sweep `ridge_alpha ∈ {100, 1000, 5000, 50000}`, report pooled/fold/within-subject `r`/`ρ`.
- **H-M5 (`S3` denoise/noise asymmetry & 12-block BH-FDR):**
  - *Completed now:* Rewrote `S3` (`figS_denoise_noise_validation`) caption honestly: `P300` MLP converges (`0.92%` max gap), whereas `VEOG` shows `2.4–3.1×` early-MLP asymmetry and negative `Attn` noise flips (`−5.8%`, `−6.7%`, `−4.2%`, `−4.8%`). Computed and reported 12-block BH-FDR for `F6D` 2×2 interaction: **Block 11 `t = +11.98, p = 1.20 × 10⁻¹⁴, q_BH = 1.44 × 10⁻¹³`** (`10/12` blocks survive `q_BH < 0.05`). Harmonized `S3` legend strings `mlp`/`attn` → `MLP`/`Attn`.
  - *Queued (Phase 5, `TODO_RERUNS.md` §3):* Latency-matched `VEOG` swap check.
- **H-M6 (Nested `C` in `07` & `11`):**
  - *Queued (Phase 5, `TODO_RERUNS.md` §1):* Replace hardcoded `c = 0.01` / `alpha = 5000` with inner `GroupKFold` to close the `0.819` vs. `0.785` gap.
- **H-M7 (Exact post-`GroupNorm` autograd hook & `guard_recordings` in `10`):**
  - *Queued (Phase 5, `TODO_RERUNS.md` §3):* Verify `num_groups`, hook `torch.autograd.grad` directly post-`GroupNorm`, and add `guard_recordings` to Controls 1 & 4.
- **H-M8 (`sub-036` `n = 39` masking & `F7E` label-anchored check):**
  - *Completed now:* Masked ALL 12 remaining zero-filled `sae_alpha` metrics to `null`/`None` for `sub-036` in `fig7_per_subject_analysis_v1.json` and `11_compute_fig7_per_subject.py` (`cardC_sae_alpha` now aggregates strictly over **`n = 39`**), and harmonized `main.tex` to report `n = 39` (`+0.234 ± 0.030`) consistently.
  - *Queued (Phase 5, `TODO_RERUNS.md` §3):* Label-anchored ERSP cosine check (`y_i` instead of `z_i`).
- **H-M9 (Binomial null, BH-FDR families, Williams–Steiger):**
  - *Completed now:* Added conservative `p_0 = 0.50` binomial (`34/40`, `p = 4.18 × 10⁻⁶`), BH-FDR across `Table T3` Williams–Steiger tests (`UB q_BH = 0.049`, `Linear+PSD q_BH = 0.002`, `REVE q_BH = 0.001`), global 11-pair BH-FDR in `fig7_per_subject_analysis_v1.json` (with within-card families audited in prose), and `F7E` Williams–Steiger (`t(37) = 2.72, p = 0.010`).
- **H-M10 (LaTeX collisions, `xr-hyper`, off-by-2 refs):**
  - *Completed now:* Switched `fig7_subject_macros.tex` to `\providecommand` (**eliminated all 29 macro collisions**), added `\usepackage{xr-hyper}` + `\externaldocument{main}` in `supplement.tex` (**resolved all 5 cross-doc `\ref`s**), and fixed all off-by-2 `main.tex` Supplementary Figure refs. Both `main.pdf` and `supplement.pdf` compile with **0 errors and 0 warnings**.
- **Minor (`H-m5`):** Added verified **Murphy, Zylberberg, & Fyshe (2024)** (`ICLR 2024 Re-Align Workshop`, `arXiv:2405.01012`) alongside `song2012feature`.

---

## Addendum: Completion of All Deferred Phase-5 Compute Audits & Forensic Bug-Fix Pass

Following Round-2 reviews, we completed **100%** of the deferred empirical compute audits (`funnel_revamp/15`–`26`) at full $N = 40$ five-fold out-of-fold scale and ran an adversarial forensic code audit that caught and resolved seven subtle implementation/protocol bugs:

1. **Exact Theorem-1 2-D `[VEOG, HEOG]` `LEACE` & `2-D INLP` With `P3` Retention (`B-M5`, `H-M4`, `Tables S14B, S18C`):** Fixed a transposed outer product in the initial `LUNA`/`LaBraM` `LEACE` extension (`||Cov_tr|| ≤ 1.0e-5`). Exact rank-2 Mahalanobis `LEACE` collapses source-fold linear `VEOG` $R^2$ to `-0.052` while retaining **99.5%–100.4%** of `P3` accuracy across `UB-Base`, `LUNA-Huge`, and `LaBraM`, whereas heavily regularized 2-D `Ridge-INLP` (`α = 5k–50k, r = 32`) erodes `P3` retention to `79.5%–93.7%`.
2. **Exact `0-ms` Integer-Patch-Aligned `8.0-s` Context Across All 5 FMs (`B-M2.4`, `Table S16C`):** Fixed a `+500 ms` patch-slice rounding offset on `1.0-s`-patch encoders in `benchmark/foundation_models.py::_context_patch_geometry`. Properly aligned `8.0-s` context modestly lifts 4/5 models on `P3` (`+0.002` to `+0.031`) and stays flat-to-positive on `N2pc` (`-0.001` to `+0.013`), while `LUNA-Huge` dips slightly (`-0.020` / `-0.003`) from `8-s` window z-scoring; rankings are unchanged.
3. **Non-Tautological `UB` 4-Stage Stem Transfer & Real-MNI `K-m8` Biometrics (`H-m2`, `K-m8`, `Table S18A/D`, `Table T4`):** Replaced the single-tone `GroupNorm` sweep with small-signal perturbation (`ε = 0.05`, 4 phases) atop 400 real `P3` EEG patches, confirming persistent low-frequency attenuation through all 4 stem stages (`1 Hz/20 Hz = 0.424`, tracking `L0 Conv1d`'s `0.364`). Re-ran `K-m8` random-init biometrics with true MNI coordinates and full parameter reset (`_reset_weights_randomly`, 3 seeds): `LUNA` `54.2% ± 1.3%`, `CBraMod` `49.4% ± 0.4%`, `LaBraM` `37.3% ± 1.6%` (vs. pretrained `70.4%–76.3%`).
4. **True Un-Overridden Reference Audit, `P9/P10 [0,1] s MVPA`, `Table T3` Upgrade, and `K-M4` `REVE 0.5 Hz` Distortion (`K-M3`, `K-M4`, `K-M6`, `Table T3`, `Table S13B–C`):** Added `Cross Recentered xDAWN` (`AUROC 0.753`, `part_r = 0.473 / 0.514`) and strictly `P9/P10`-referenced `[0, 1] s` `Canonical MVPA` (`AUROC 0.755`, `part_r = 0.404 / 0.548`) directly into `Table T3`. Verified un-overridden `CMS/DRL` vs. `CAR` vs. `P9/P10` across `MVPA`, broadband `Lin+PSD`, and `UB-Base` on `P3` and `N2pc`. Confirmed `REVE`'s `0.5 Hz` FIR high-pass attenuates `P3 Pz` by `-7.6%` (`p = 0.0174`) and induces a pre-peak dip (`p = 0.0038`) while leaving `N170 PO8` unaffected (`-0.2%`, `p = 0.959`).
5. **Strictly OOF / Frozen-Probe Stage-4 Upgrades (`H-M2`, `H-M5.2`, `H-M7`, `F-M3.1`, `Table S19`):**
   - *Frozen-probe smooth 4th-order Butterworth band-stop (`D1`):* Delta drop `+0.134 ± 0.009` (`42.1%` gap vs. beta `0.8%`, gamma `0.9%`), correlating `r = +0.992` with `0.1–75 Hz` Haufe evoked (`r = -0.620` with raw `|G|^2`).
   - *Strictly OOF + `C1` same-class swap latency-matched `VEOG` patching (`S3`, Blocks `3, 4, 9, 11, 12`, `N = 40`):* Early Blocks 3–4 negative noising dips (`-9.0% / -18.6%`) invert to positive (`+18.3% / +9.4%`, `p = 0.0029 / 0.0142`) under `17 ms` latency matching, while Block 11's attention surge stays completely latency-invariant (Denoise `p = 0.406`, Noise `p = 0.975`).
   - *Strictly OOF `m = 16` real-`Q1`-baseline `IG` (`S4`):* Flat `Q1 → Q4` prefrontal share (`0.962 → 1.009`, `p = 0.338`; zero-base `p = 0.590`).
   - *Full `N = 40` 4-register-sink clamping (`S9`, reproducible on-disk script `24`, `reg_slice = [60:64]`):* Mean-clamping leaves `P3` (`Δ = -0.0006`) and `VEOG R²` (`Δ = +0.0027`) unchanged.
   - *Real cross-fold aligned Matryoshka SAE (`F-M3.1`, `26`):* Shared seed + training-fold positive-sign anchoring eliminates Fold-1's 4/8 polarity flip (`JumpReLU` `topo_cos` `0.719 → 0.845`, `38/39` positive), while continuous `ReLU` activates all `40/40` participants (`r_alpha = 0.488`) and confirms `sub-036` has near-zero single-trial alpha modulation (`r_alpha = +0.013`).
6. **Fixed-Probe Zero-Shot On-Grid & Off-Grid `N2pc` `F8D` (`B-M3`, `K-M7`, `F-M4.7`, `Table S15`, `26`):** Evaluated ONE fixed `dt = 0 ms` 5-fold probe zero-shot on strictly unseen `0/40` EOG-regressed `N2pc` with class-symmetric `SymLSE` pooling: native 2-patch AUROC collapses to chance (`0.675 → 0.503` at `+225 ms`, `0.488` at `+250 ms`), while `Slide-50ms SymLSE` stays shift-invariant (`0.560 → 0.563`, `p = 3.16e-7` at `+250 ms`, `p = 3.15e-6` at `+225 ms`), and sliding-stride COM tracks latency `9.5–9.8×` steeper on both on-grid (`0.504` vs. `0.052 ms/ms`) and off-grid (`0.504` vs. `0.053 ms/ms`) shifts.
7. **Visual, Macro & Editorial Polish:** Regenerated and visually verified `figF2` (clean 30-sensor layout, `60 ms` taper `± SEM` error bars, fixed `CBraMod` legend font); scrubbed every residual `"Inverse-ICA"` across all active `.tex` files and figures; harmonized `\FSevenDualBinomFiftyP`; rewrote `main.tex` Limitations and Code Availability cleanly; only Section 4 (`F9` / `data/custom_cohort/`) remains `[PendingData]` pending user lab recordings.

---

## Round-3 Camera-Ready Closeout (4/4 Accept Pending Minor Edits)

Following unanimous Round-3 acceptance from all four reviewers (`review_*_r3.md`), we resolved every remaining minor camera-ready item:
- Archived the two inline neurophysiology sensitivity checks (induced TFR and raw `sub-006/009/040` Pz ERPs) via `funnel_revamp/27_archive_inline_checks_json.py` → `funnel_revamp/results/inline_tfr_and_subject_erp_checks_v1.json` and synced `main.tex` to those exact archived numbers (`+0.487 → -0.038 dB` / `-0.924 → -1.011 dB`; `sub-009 +9.19`, `sub-040 +13.12`, `sub-006 -1.70 µV`).
- Updated `inverse_projection/04_make_figures.py` (`S10` Panel A legends: `"Incremental Total Spectral Power"` & `"Unexplained Residual Variance"`), repointed `\InvSAEAlphaTestVEOG` (`04_build_funnel_macros_and_tables.py`) to `j11` (`n = 39`), and added the `Table T3` full-vs.-matched-85% note and `Table T5` `N2pc SymLSE` `0-ms` trade-off note.
- Cleaned the remaining stale parenthetical at `main.tex:80`, split dense Results paragraphs cleanly across Stages 1–4, disclosed aligned SAE `r_veog_leak = -0.131 / -0.113` and `ReLU` `2/40` neg cosines, added `figF8`'s pointer to `Table S19A–B`, noted `24`'s `768-D` pooled readout & Block-4 denoise flip in `Table S19D`, clarified `0.648` vs. `0.646` guarded `LaBraM notch60 P3` and `(Ridge pipeline)` for uncleaned `N2pc` stride, and noted local full-40 task counts in `Table S16A`.
