# Round-3 Adversarial Peer Review: *Big Weights, Small Gains? Where EEG Foundation Models Actually Beat Classical Psychophysiology*

**Reviewer:** Dr. Emily S. Kappenman (simulated)  
**Affiliation:** Department of Psychology, San Diego State University  
**Reviewed Package:** `paper_v2/reviews/response_to_reviewers.md` (Addendum), `paper_v2/main.tex` & `main.log`, `paper_v2/supplement.tex` & `supplement.log`, `paper_v2/TODO_RERUNS.md`, `benchmark/eeg_data.py`, `funnel_revamp/tex/tab_T3_psychometrics_power_specificity.tex`, `funnel_revamp/tex/tab_T4_whitebox_and_controls.tex`, regenerated `figF2_stage1b_hardware_montage_timing.png`, and underlying Phase-5 JSONs (`verified_bugfixes_v1.json`, `eog_ica_saccade_ref_v1.json`, `table_t3_f2c_eegnet_v1.json`, `fixed_n2pc_f8d_and_aligned_sae_v1.json`).

---

## 1. Editorial Decision

**Decision: Accept Pending Minor Editorial Revisions** *(no additional compute runs required)*

This is a remarkably thorough, transparent, and self-critical Round-3 submission. Every single empirical, ERP-protocol, artifact-correction, psychometric, and figure blocker from my Round-1 and Round-2 reviews has now been genuinely executed on disk—not merely deferred or hand-waved—and every number I spot-checked across `verified_bugfixes_v1.json`, `eog_ica_saccade_ref_v1.json`, `table_t3_f2c_eegnet_v1.json`, and `fixed_n2pc_f8d_and_aligned_sae_v1.json` matches the manuscript tables verbatim.

The forensic bug-fix pass (fixing the transposed `LEACE` outer product, `+500 ms` `8.0-s` context offset, single-tone `GroupNorm` stem tautology, `K-m8` real-MNI random resets, `Bug #6` `P9/P10`-referenced `[0, 1] s` `Canonical MVPA`, and `Bug #7` un-overridden `CMS/DRL` vs. `CAR` vs. `P9/P10` reference audit) substantially strengthens both the scientific validity and the trustworthiness of the paper. The `K-M4` `0.5 Hz` high-pass distortion check (`P3 Pz` `-7.6%, p = 0.0174`; pre-peak dip `p = 0.0038`; `N170 PO8` `-0.2%, p = 0.959`) is textbook Tanner et al. (2015) psychophysiology. The strictly unseen `N2pc` fixed-probe onset-shift replication (`Table S15`, `0/40 UB`-seen) cleanly resolves the `N170` corpus-overlap caveat. And the regenerated `figF2` PNG resolves every remaining visual defect.

Only **three minor text-only polish items** (no re-runs) warrant attention at copy-editing/final revision (listed in §3). I view Section 4 (`F9` / `data/custom_cohort/`) as appropriately scoped as an open `[PendingData]` integration slot awaiting live lab recordings.

---

## 2. Independent Round-1 & Round-2 Verification Matrix

| Item | Concern | Round-3 Status | Independent On-Disk Verification |
|---|---|---|---|
| **K-M1** | `MMN` 1.0 s next-stimulus & sequence leakage (`0.587 s` SOA, `0%` vs `25.5%`) | **Verified Resolved** | `main.tex:103` reports cohort-wide audit plus strict pre-next-tone truncation (`Canonical MVPA [0,450] ms = 0.618`, `[500,1000] ms = 0.521`; `UB [0,0.50] s = 0.630 ± 0.017`, `C=1e-5` unseen `N=8`; `LUNA [0,0.47] s = 0.597` `N=40`). Extended `C` grid down to `1e-7` confirmed `C=1e-4` clipping drove the apparent `MMN` gap; classical pipelines still *match or slightly edge* FMs. |
| **K-M2** | Uniform `>500 µV` railed-channel guard & `main.tex` mixed macros | **Verified Resolved** | Inspected `benchmark/eeg_data.py:221–222, 366–391`: exact `0.1 Hz` high-passed spherical-spline guard with `P9/P10` common-mode-drift fallback (`len(bads) > 6`) is now default-on in `load_erpcore_task`. Stage-1 `P3`/`N2pc` rankings unchanged (`Δ ≤ 0.006`, `Table S16A`). Mixed macros in `main.tex:122` remain cleanly fixed. |
| **K-M3** | Passband-matched EOG regression, ICA, saccade-rejected `N2pc` | **Verified Resolved** | Verified verbatim against `eog_ica_saccade_ref_v1.json` and `Table S13A–B`: `0.1–30`/`0.1–75 Hz` continuous, blink-window (`>2.5 SD`), and `FastICA` (`1.975` comps excl.) all replicate (`P3 UB`: `0.816–0.817` reg / `0.806` ICA vs `0.819`; `N2pc UB`: `0.677–0.678` reg / `0.669` ICA vs `0.719`). Saccade-rejected `N2pc` (`|HEOG| < 16 µV`, `20.4%` kept, `2,612` trials) drops `HEOG` to `0.558` while `UB` retains `0.628` vs `MVPA 0.567`. |
| **K-M4** | `0.5 Hz` high-pass distortion, `P9/P10` `[0,1] s MVPA`, `CMS/DRL` vs `CAR` vs `P9/P10` | **Verified Resolved** | Verified verbatim against `verified_bugfixes_v1.json` (`km4_reve_0p5hz_erp_distortion`, `fix_bug6_p9p10_mvpa_0_1s`, `fix_bug7_true_reference_audit`) and `Table S13B–C`: `REVE 0.5 Hz` attenuates `P3 Pz` `-7.56%` (`+6.13 → +5.67 µV`, `t = -2.48, p = 0.0174`) and shifts `100–250 ms` dip (`+0.59 → +0.29 µV`, `t = -3.08, p = 0.0038`), leaving `N170 PO8` intact (`-0.20%, p = 0.959`). Un-overridden `CMS/DRL / CAR / P9–P10` confirms `Δ_UB ≤ 0.003` on `P3` and mild `-0.011` dip at `P9/P10` on `N2pc`. |
| **K-M5** | `ERN sub-005` (`n_err = 2`), reference poles | **Verified Resolved** | Explicitly named in `main.tex:62` & `tab_T5:12`; `P9/P10` vs `CAR` vs `CMS/DRL` quantified in `Table S13B`. |
| **K-M6** | `Table T3`: `Recentered xDAWN`, matched `85%` trials, chrono `r_SB`, boot `SME`, SME formula | **Verified Resolved** | Verified verbatim against `table_t3_f2c_eegnet_v1.json` and `tab_T3:24–27`: `Cross Recentered xDAWN` (`AUROC 0.753`, `r_SB` odd–even `0.816` / chrono `0.745`, boot `SNR/SME 5.46` vs analytic `5.36`, `part_r = 0.473 / 0.514`, `p = 0.0020 / 0.0007`) and guarded `P9/P10 [0,1] s Canonical MVPA` (`0.755`, `0.404 / 0.548`, `p = 0.0098 / 0.0003`) added. `main.tex:84` now gives the exact 2-sample SME formula $\sqrt{s_T^2/n_T + s_{NT}^2/n_{NT}}$. |
| **K-M7** | `F5` completeness, `Table T4A` `K-m8` biometrics, unseen `N2pc` `F8D` | **Verified Resolved** | `Table S18` completes `LUNA`/`LaBraM` `F5A/C/D` & `UB` 4-stage small-signal stem (`1/20 Hz = 0.424`). `Table T4A` matches `fix_bug4_km8_biometrics_real_mni` verbatim (`LUNA 0.747 / 0.542±0.013`, `LaBraM 0.763 / 0.373±0.016`, `CBraMod 0.704 / 0.494±0.004`). `Table S15` matches `fixed_n2pc_f8d_and_aligned_sae_v1.json` verbatim (`0/40 UB`-seen, fixed-probe native collapse `0.675 → 0.503 / 0.488`, `Slide-50ms SymLSE 0.560 → 0.563`, `p ≤ 3.15e-6`, `9.5–9.8×` steeper COM slope `0.504` vs `0.052–0.053 ms/ms`). |
| **K-M8** | `EEGBCI` `21-ch CSD` drops, `LUNA` stem rerun, power spectra | **Verified Resolved** | Documented in `TODO_RERUNS.md §1` & `Table S16B` (`LUNA` early-stopped at ep 19, `best ep 11`, test `0.575 ± 0.027`; `<8 Hz` share drops `73.7% → 52.9%` under CSD; `X_struct` beats `X_mean` across all 5 FMs). |
| **R2-1** | `main.tex:205` `+32.4` printed twice | **Verified Resolved** | Now uses `\InvSAEBlinkFpOnePeakUV` (`+32.4` grand-avg) and `\FSevenBlinkFpPeakMean \pm \FSevenBlinkFpPeakSEM` (`42.2 ± 4.0` mean individual peak). |
| **R2-2** | `tab_T4:3` legacy `"Inverse-ICA"` & `main.tex:197` `"Posterior Alpha"` | **Verified Resolved** | `grep` confirms **zero** residual `"Inverse-ICA"` across `main.tex`, `supplement.tex`, and `tab_*.tex`; `main.tex:197` updated to `"Global/Posterior Tonic Alpha latent (n = 39 active)"`. |
| **R2-3** | `Table S6` `EEGNet` wall-clock timing | **Verified Resolved** | `supplement.tex:301` adds `EEGNet Matched (0.1–75 Hz, MPS†)`: `47.9 s` CPU preproc + `107.2 s` train/eval = `155.1 s` total (`AUROC 0.776 ± 0.015`). |
| **R2-4** | `figF2` visual fixes (`F2A` labels, `F2C` taper `± SEM`, `F2D` `CBraMod` font) | **Verified Resolved** | Visually inspected regenerated `figF2_stage1b_hardware_montage_timing.png`: all 30 labels in `F2A` are crisp and completely non-overlapping; both `60-ms` cosine taper diamonds in `F2C` display `± SEM` error bars; `CBraMod` renders cleanly in both `F2D` legend lines. |
| **R2-5** | Aligned SAE (`F-M3.1`) | **Verified Resolved** | Verified verbatim against `fixed_n2pc_f8d_and_aligned_sae_v1.json`: `JumpReLU` `topo_cos` lifts `0.719 → 0.845` (`38/39` positive, only `sub-040` negative), `r_alpha = 0.465 ± 0.040`; unthresholded `ReLU` activates `40/40` (`r_alpha = 0.488 ± 0.041`, `cos = 0.809`, `sub-036 r_alpha = +0.013`). |

---

## 3. Minor Text-Only Items Remaining (No Re-Runs Needed)

1. **`Table T3` guarded vs. unguarded nuance (1-sentence clarification):**
   - `tab_T3_psychometrics_power_specificity.tex` rows 10–22 retain the legacy unguarded baseline metrics (`Cross Canonical MVPA = 0.739`, `part_r = 0.509`; `Cross UB = 0.819`, `part_r = 0.329`), while the new `†` rows 24–25 use the uniformly guarded loader (`Recentered xDAWN = 0.753`, `part_r = 0.473 / 0.514`; `[0,1] s P9/P10 MVPA = 0.755`, `part_r = 0.404 / 0.548`; vs. `[-0.2, 0.8] s P9/P10 MVPA = 0.738`, `part_r = 0.447 / 0.590`).
   - Add one crisp sentence to the `Table T3` footnote explicitly noting that on *uniformly guarded full trials*, `Cross Recentered xDAWN` (`0.473`) slightly edges `Cross Canonical MVPA` (`0.447` / `0.404`), whereas `Canonical MVPA` remains the construct-specificity leader on *matched 85% clean trials* (`0.590` / `0.548` vs. `0.514` for `Recentered xDAWN` and `0.381` for `Universal-Brain`).
2. **Tiny `0.002` guarded/unguarded label mismatch for `LaBraM notch60 P3`:**
   - `main.tex:103` states `60-Hz-notched LaBraM` on `P3` was `0.648 ± 0.013`, whereas `Table S16A` (`supplement.tex:584`) lists `P3 Guarded LaBraM (notch60)` as `0.646 ± 0.013`. Match them (or clarify `(0.646 guarded)` in `main.tex:103`).
3. **Readability split on `main.tex:103` & minor `supplement.log` cleanliness:**
   - `main.tex:103` is now a single ~430-word paragraph packing `P3`/`N2pc`, the scaling ladder, the shared loader guard, `8.0-s` context alignment, the `MMN` SOA/sequence audit, the `C`-grid unclipping, and the `LaBraM` notch audit. Splitting it into two or three short thematic paragraphs will dramatically improve readability.
   - `main.log` has **0 fatal errors, 0 undefined references, and only benign float/microtype warnings**; `supplement.log` likewise has 0 fatal errors/undefined refs (plus a harmless `Empty thebibliography` warning because no `\cite` appears in `supplement.tex`).
   - Note that the `Table S15` `Slide-50ms SymLSE` shift-invariance comes with a substantial unshifted `0-ms` penalty (`0.675 → 0.560`, `−0.115`) on the brief `N2pc` transient—this is already candidly acknowledged in `main.tex:220`, and I encourage echoing that exact trade-off concisely if summarized in `Table T5` or the Discussion.

---

## Final Note

This manuscript is now a **model of rigorous, self-correcting psychophysiological benchmarking**. I particularly appreciate the authors' intellectual honesty throughout—reporting the `MMN` `C = 10⁻⁵` reversal, the exact hooked `GroupNorm` gradient result (`−4.2%` vs. raw `σ`-scaled `+31.9%`), the `sub-009/040` positive raw `P300` check, the unshifted `SymLSE` trade-off, and the un-overridden reference audit without spin. Subject to the minor text-only edits in §3, **I recommend acceptance**.
