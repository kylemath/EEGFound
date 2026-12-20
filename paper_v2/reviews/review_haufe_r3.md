# Round-3 Adversarial Peer Review — Simulated Reviewer: Prof. Stefan Haufe

- **Reviewer Persona:** Prof. Stefan Haufe (TU Berlin & Physikalisch-Technische Bundesanstalt)
- **Manuscript:** *Big Weights, Small Gains? Where EEG Foundation Models Actually Beat Classical Psychophysiology* (`paper_v2/main.pdf`, `paper_v2/supplement.pdf`, `paper_v2/reviews/response_to_reviewers.md`)
- **Round-3 Editorial Decision:** **Accept Pending Minor Edits** *(Section 4 / `F9` intentionally scoped as an open `[PendingData]` slot awaiting live laboratory recordings)*
- **Date:** December 2026

---

## 1. Overall Verdict

I conducted a strict, independent Round-3 forensic audit directly against the Python scripts (`24`, `25`, `04`), RFC-8259 JSON outputs (`fast_reviewer_controls_v1.json`, `verified_bugfixes_v1.json`, `batchDEF_whitebox_sae_veog_ig_v1.json`, `final_s3_s9_sae_n40_v1.json`, `fixed_n2pc_f8d_and_aligned_sae_v1.json`, `table_t3_f2c_eegnet_v1.json`), macro files, `.tex` sources, build logs, and regenerated PNGs.

Every **major mathematical, statistical, causal, leakage, and LaTeX defect** I raised in Rounds 1 and 2 has now been **substantively resolved and independently verified on disk**. The authors also deserve credit for reporting *unflattering* audit outcomes candidly—for example, showing that removing the `VarDecomp` clamp drops `R²` from `+0.417` (voltage) to `+0.377` (combined) because 1,500 noisy bandpower bins hurt out-of-sample generalization, and showing that exact post-`GroupNorm(8,128)` hooked gradients stay flat-to-negative (`-4.2%`) rather than reproducing the raw `σ·|∂z/∂X|` surge (`+31.9%`). That level of empirical integrity is rare.

Only **four minor reporting/caption synchronization edits** remain before camera-ready publication (none require re-running GPU experiments).

---

## 2. Independent Verification Matrix (Round 1 & Round 2 → Round 3)

| ID | Item Verified | Verified On-Disk Status | Exact Independent Check |
|---|---|---|---|
| **H-M1** | Zero `"Inverse-ICA"` & macro harmonization | **VERIFIED** | `0` hits in all `.tex` files (`paper_v2/`, `funnel_revamp/tex/`); visually verified regenerated `fig3_reinjection_and_variance_decomposition.png` (`S10`) has zero `"Inverse-ICA"`. `0` duplicate macro value mismatches; `\FSevenDualBinomFiftyP = = 4.18 \times 10^{-6}` in both macro files. |
| **H-M2** | `F8A` `0.1–75 Hz` Haufe FFT, `|X·G|²`, `w_MVPA`, frozen Butterworth band-stop | **VERIFIED** | `fast_reviewer_controls_v1.json`: `0.1–75 Hz` Haufe `[79.8, 6.9, 7.8, 3.7, 1.8]%`, raw `|G|²` `[3.0, 8.9, 16.8, 50.0, 21.3]%` ($t_{39}=33.64, p=2.00\times 10^{-30}$), `|X·G|²` `[32.1, 18.9, 29.1, 18.6, 1.3]%` ($t_{39}=26.88, p=8.83\times 10^{-27}$), `w_MVPA` `[64.9, 14.7, 8.8, 7.0, 4.5]%`. `verified_bugfixes_v1.json` frozen intact-probe smooth 4th-order Butterworth: delta `+0.134 ± 0.009` (`42.1%` gap) vs. beta `0.8%`, gamma `0.9%` (`r = +0.992 / -0.620 / +0.613`). |
| **H-M3** | Unclamped inner-`GroupKFold` `VarDecomp`, circ-shift null, within/between `R²` | **VERIFIED** | `batchDEF_whitebox_sae_veog_ig_v1.json`: `volt R² = +0.417`, `bp R² = -0.039`, `comb R² = +0.377`, `circ-shift null = -0.038`, `within y1/y0 = +0.304 / +0.218`, `between = -1.920` (shrinkage). Clamps removed cleanly. |
| **H-M4** | Exact Theorem-1 2-D `[VEOG, HEOG]` `LEACE` vs. 2-D `Ridge-INLP` `α` sweep w/ `P3` retention | **VERIFIED** | `25_fix_bugs_1_to_7_and_leaks.py` (`ridge_frac=1e-4`) + `verified_bugfixes_v1.json`: `cov_resid = 1.03e-5` (UB), `1.04e-5` (LUNA), `3.09e-6` (LaBraM). `LEACE r=2`: `veog_r2 = -0.052` (intercept floor), `ws_r = +0.008 / +0.065 / -0.016`, `P3` ret `100.4% / 100.2% / 99.5%`. `INLP α∈{100..50k}` `r=32`: erodes `P3` to `79.5%–93.7%` at `α≥5k`. `main.tex:173,246` accurately separates source-fold guardedness (`-0.052`) from wide-stream held-out-cohort LOSO re-probing (`+0.303 / +0.176`). |
| **H-M5.2** | Strictly OOF + `C1` latency-matched `VEOG` swap (`Blocks 3,4,9,11,12`) & `S9` registers | **VERIFIED** | `24_finish_s3_veog_swap_and_s9_n40.py` + `final_s3_s9_sae_n40_v1.json`: B3/B4 noise `-9.0%/-18.6% → +18.3%/+9.4%` (`p = 0.0029/0.0142`, gap `256.9 → 17.1 ms`); B11 latency-invariant (denoise `p = 0.406`, noise `p = 0.975`). `S9` `reg_slice=slice(60,64)` (`c_tail=1.000`, `c_head=-0.058`): mean-clamping `ΔP3 = -0.0006`, `ΔR²_VEOG = +0.0027`; zero-ablation `-0.0035 / -0.0145`. |
| **H-M6** | Nested inner-`GroupKFold` `C` & extended `C` grid | **VERIFIED** | Extended down to `1e-7`; all new Phase-5 audits (`15`–`26`) use nested inner-`GroupKFold` (closing the frozen-probe `0.819` baseline across `D1`, `S9`, `S10`). |
| **H-M7** | Exact hooked post-`L1 GroupNorm(8,128)` gradient & OOF `m=16` real-`Q1`-baseline `IG` | **VERIFIED** | `fast_reviewer_controls_v1.json`: hooked `layers[1]` `GroupNorm(8,128,eps=1e-5)` gives `1.037 → 0.994` (`-4.2%`, `t=-2.31, p=0.026`; `Fp/Pz -4.1%, p=0.060`). `verified_bugfixes_v1.json`: OOF `m=16` real-`Q1`-baseline IG `Fp 0.962 → 1.009` (`+4.9%, p=0.338`); zero-base `p=0.590`. Both transparently reported in `main.tex:205,218,252` & `supplement.tex:75`. |
| **H-M8.3** | Label-anchored `F7E` ERSP cosine | **VERIFIED** | `fast_reviewer_controls_v1.json`: `r = +0.479 (p = 0.0018)`, `ρ = +0.480 (p = 0.0017)`, ruling out pure SNR circularity. |
| **H-m2 / S10** | Non-tautological `UB` 4-stage stem & `S10` causal-sufficiency scoping | **VERIFIED** | `verified_bugfixes_v1.json`: `ε = 0.05` perturbation on 400 real `P3` patches yields `L0 1/20 = 0.364`, `full4 1/20 = 0.424`. `S10` scoped explicitly as *causal sufficiency* class-mean re-injection (`0.819 → 0.576 → 0.700`, `51.0%`). |
| **H-M9.4 / F-M3.1** | `Table T3` upgrades (`xDAWN` + `P9/P10 [0,1]s MVPA`) & aligned SAE | **VERIFIED** | `tab_T3_psychometrics_power_specificity.tex` includes both rows (`Bug #6` `P9/P10 [0,1]s MVPA`: `0.755`, `part_r = 0.404 / 0.548`). `fixed_n2pc_f8d_and_aligned_sae_v1.json`: `JumpReLU cos = 0.845` (`38/39` pos, `r_α = 0.465 ± 0.040`), `ReLU 40/40` (`r_α = 0.488 ± 0.041`, `sub-036 = +0.013`). |
| **H-M10** | Clean LaTeX builds | **VERIFIED** | `main.pdf` (`1.80 MB`): **0 errors, 0 undef/mult refs**, 2 trivial warnings (`microtype footnote`, `!h -> !ht`). `supplement.pdf` (`5.25 MB`): **0 errors, 0 undef/mult refs**, 12 harmless warnings. |
| **F8D (N2pc)** | Zero-overlap `0/40` UB-seen `N2pc` fixed-probe shifts | **VERIFIED** | `fixed_n2pc_f8d_and_aligned_sae_v1.json`: native `0.675 → 0.503 (+225) / 0.488 (+250)` vs. `Slide-50ms SymLSE 0.560 → 0.563` (`p = 3.15e-6 / 3.16e-7`); COM slopes `0.504` vs. `0.052/0.053`. |

*(Note: `pdftotext` is not installed in this environment, so PDF body text inspection relied on source `.tex`, build logs, and visual PNG inspection of regenerated `fig3_reinjection_and_variance_decomposition.png`.)*

---

## 3. Minor Camera-Ready Polish Items (Non-Blocking)

1. **`figF8` Panels A–B vs. updated text (`main.tex:218` / `Table S19A–B`):** The prose and `Table S19A–B` now report the matched `0.1–75 Hz` Haufe FFT (`79.8%`), frozen Butterworth band-stop (`42.1%`), and unclamped inner-`GroupKFold` `VarDecomp` (`+0.417` / `+0.377`), while rendered `figF8` Panels A–B still plot the legacy `07` run (`82.6%` `0.1–30 Hz` evoked, dB-RMS `32.1%`, `60.9%` FFT band-stop, clamped `39.4%`). Add a one-sentence pointer in `figF8`'s caption (*"Matched `0.1–75 Hz`, frozen Butterworth, and unclamped inner-CV verification values appear in Supplementary Table S19A–B"*)—or replot Panels A–B directly from the Phase-5 JSONs—for visual consistency.
2. **Three small details in `Table S19D`:**
   - Note that script `24` (`S3` latency-matched swap) uses a **`mean-pooled 768-D` VEOG probe** (explaining why B11 is `+5.6%` here vs. `+15.8%` for the `46,080-D` token probe in `F6D`), and briefly mention B4's denoise flip (`+18.1% → -17.8%`, `p = 0.0086`) alongside B3's (`+30.6% → -2.5%`).
   - Report the aligned `JumpReLU` SAE's slightly larger magnitude VEOG correlation (`r_veog_leak_mean = -0.131` in `fixed_n2pc_f8d_and_aligned_sae_v1.json`) right beside `r_α = 0.465` and `cos = 0.845` (vs. `+0.003` in the unaligned run).
3. **Minor wording/plumbing cleanup:**
   - Soften the grey legend label `"Irreducible Nonlinear Residual"` in `fig3_reinjection_and_variance_decomposition.png` (`S10`, Panel A) to `"Unexplained Residual"` when next regenerated.
   - Repoint `\InvSAEAlphaTestVEOG` in `04_build_funnel_macros_and_tables.py:556` from `07` (`sub-036 = 0.0`) to `11` (`n = 39`; both round to `+0.003`, so purely code-hygiene).
   - Remove or fulfill the stale Round-2 claim in `response_to_reviewers.md:109` regarding separate Card A/B/C BH-FDR + Spearman `q`-values inside `fig7_per_subject_analysis_v1.json` (only the single 11-test Pearson `bh_fdr_q` key is present on disk).

---

## 4. Final Recommendation

**Accept Pending Minor Edits.** The four items in Section 3 are quick editorial/caption clarifications requiring zero additional GPU compute. This manuscript now represents a rigorously verified, mathematically sound, and transparently self-audited benchmark that will serve the EEG and psychophysiology communities exceptionally well.
