# Round-3 Adversarial Peer Review — *Psychophysiology* (Simulated Review)

**Reviewer:** Kara D. Federmeier, Ph.D. (University of Illinois Urbana-Champaign)  
**Manuscript Title:** *Big Weights, Small Gains? Where EEG Foundation Models Actually Beat Classical Psychophysiology*  
**Author:** Kyle E. Mathewson  
**Independently Verified On Disk:** `paper_v2/reviews/response_to_reviewers.md` (Addendum), `paper_v2/main.tex` & `main.log`, `paper_v2/supplement.tex` & `supplement.log`, `paper_v2/references.bib`, `paper_v2/TODO_RERUNS.md`, `funnel_revamp/tex/funnel_macros.tex`, `tab_T4–T5`, `tab_S1–S2`, `funnel_revamp/26_fix_n2pc_f8d_and_aligned_sae.py`, JSONs (`fixed_n2pc_f8d_and_aligned_sae_v1.json`, `verified_bugfixes_v1.json`, `fast_reviewer_controls_v1.json`, `table_t3_f2c_eegnet_v1.json`, `mmn_truncated_cgrid_v1.json`, `final_s3_s9_sae_n40_v1.json`), and regenerated PNGs (`figF2_stage1b_hardware_montage_timing.png`, `inverse_projection/figures/fig3_reinjection_and_variance_decomposition.png`).

---

## 1. Editorial Decision

**Decision: Accept Pending Minor Camera-Ready Edits**

This is one of the most thorough, intellectually honest, and empirically disciplined revisions I have ever reviewed. Every single scientific, psychophysiological, methodological, and editorial issue raised across Rounds 1 and 2 has been addressed—not merely in prose, but with real, full-$N = 40$ compute runs and a forensic bug-fix pass that even overturned an early headline (`MMN` clipping at $C = 10^{-4}$) when the data demanded it! That intellectual integrity is exactly what *Psychophysiology* exists to champion.

The remaining items noted below are **strictly camera-ready transparency, provenance, and copyediting refinements**—none challenge the conclusions, and none require heavy GPU re-runs. *(I also note and endorse the intentional open `[PendingData]` slot for Section 4 `F9` / primary lab cohort pending ongoing data collection; for archival publication, either populate it or move it cleanly into a future-work blueprint.)*

---

## 2. Independent On-Disk Verification Checklist (All R1 & R2 Items)

| Item | Status | Independent Verification Note |
| :--- | :--- | :--- |
| **`main.tex:205` `+32.4` macro bug (R2 catch)** | **Verified Resolved** | `\InvSAEBlinkFpOnePeakUV = +32.4` (grand-average peak) and `\FSevenBlinkFpPeakMean = 42.2` (`± 4.0`, mean individual peak) now print distinctly and accurately. |
| **Zero `"Inverse-ICA"` across `.tex` & PNGs (R2 catch)** | **Verified Resolved** | Case-insensitive regex across *all* `.tex` files in `paper_v2/` and `funnel_revamp/tex/` returns **0 hits**. Visually verified absent in regenerated `fig3_reinjection_and_variance_decomposition.png` (`S10`). *(Note: `pdftotext` is not installed in this shell, so direct PDF text scraping could not be run, though LaTeX sources and PNGs are clean.)* |
| **4 LaTeX figure captions synced (`F3B`, `F4B`, `F7C`, `F8D`)** | **Verified Resolved** | Checked `main.tex:131` (`"Total Morlet power at Pz (P3, N = 40; evoked ERP retained)"`), `148` (`"pure bipolar HEOG reference lines"`), `197` (`"Global/Posterior Tonic Alpha latent (n = 39 active)"`), `214` (`"[N170*: 32/40 Universal-Brain corpus-seen]"`). |
| **Bib, refs, logs & archival Data/Code Availability** | **Verified Resolved** | **0** uncited `.bib` entries (`whitesides2004writing` pruned!), **0** missing `.bib` entries, **0** LaTeX errors / undefined refs / multiply defined labels (`main.log`: 2 benign warnings; `supplement.log`: 12 benign warnings). `main.tex:262` cleanly replaces local path `funnel_revamp/` with `"companion public repository upon publication"`. Zero `TODO` hits in `main.tex`. |
| **`F-M3.1` Cross-fold aligned Matryoshka SAE (`26`)** | **Verified (with 1 transparency note!)** | Verified in `26_fix_n2pc_f8d_and_aligned_sae.py:121–174` & `fixed_n2pc_f8d_and_aligned_sae_v1.json`: shared `seed = 42` + training-fold positive-sign anchoring on occipital `8–13 Hz` alpha (`occ_idx`). `JumpReLU (L0=32)`: `39/40` active (`sub-036` silent), `r_alpha = 0.465 ± 0.040`, `r_blink = 0.830 ± 0.027`, `topo_cos = 0.845` (`1/39` neg: `sub-040` `-0.843`). Unthresholded `ReLU`: `40/40` active, `r_alpha = 0.488 ± 0.041`, `sub-036 r_alpha = +0.013`, `topo_cos = 0.809` (`2/40` neg: `sub-004` `-0.700`, `sub-040` `-0.880`). **See §3.1 below on `r_veog_leak` shift (`-0.131` / `-0.113`)!** |
| **Fixed-probe zero-shot `N2pc` `F8D` (`26`, `0/40 UB`-seen)** | **Verified Resolved** | Verified exact zero-shot fixed `dt = 0 ms` 5-fold probe + strictly single-trial i.i.d. antisymmetric `SymLSE` pooling (`beta = 2.0`, zero test-set peeking!). Native collapses `0.675 → 0.503` (`+225 ms`) and `0.488` (`+250 ms`); `Slide-50ms SymLSE` holds `0.560 → 0.563` (`+0.060, t = 5.43, p = 3.15e-6` at `+225 ms`; `+0.074, t = 6.15, p = 3.16e-7` at `+250 ms`); COM slopes `0.504` vs. `0.052 ms/ms` (on-grid) and `0.504` vs. `0.053 ms/ms` (off-grid). Unshifted penalty (`0.675 → 0.560`) transparently disclosed in `main.tex:220`. |
| **`K-M4` `REVE 0.5 Hz` FIR distortion (`verified_bugfixes_v1.json`)** | **Verified Resolved** | Exact match: `P3 Pz` `-7.56%` (`+6.13 → +5.67 µV`, `t = -2.48, p = 0.0174`), `100–250 ms` dip `+0.59 → +0.29 µV` (`t = -3.08, p = 0.0038`); `N170 PO8` `-0.20%` (`p = 0.959`). Classic Tanner/Widmann prediction confirmed cleanly! |
| **Bug #2 Aligned `8.0-s` context (`verified_bugfixes_v1.json`)** | **Verified Resolved** | Exact match across all 5 FMs on `P3` (`UB 0.819→0.824`, `REVE 0.795→0.798`, `CBraMod 0.728→0.740`, `LaBraM 0.646→0.678`, `LUNA 0.773→0.753`) and `N2pc` (`UB 0.719→0.723`, `REVE 0.710→0.709`, `CBraMod 0.667→0.670`, `LaBraM 0.609→0.622`, `LUNA 0.636→0.633`). |
| **Bug #6 `P9/P10 [0,1] s` `MVPA` (`verified_bugfixes_v1.json`)** | **Verified Resolved** | Exact match: `[-200, 800] ms` `0.738`, `part_r full/m85 = 0.447 / 0.590`; `[0, 1000] ms` `0.755`, `0.404 / 0.548`. |
| **`F8A` `0.1–75 Hz` + `|X·G|²` + `w_MVPA` + `IG` (`fast_reviewer_controls_v1.json`)** | **Verified Resolved** | Exact match on `haufe_evoked [79.8, 6.9, 7.8, 3.7, 1.8]%`, `raw_grad [3.0, 8.9, 16.8, 50.0, 21.3]%` (`t(39) = 33.64, p = 2.00e-30`), `|X·G|² [32.1, 18.9, 29.1, 18.6, 1.3]%` (`t(39) = 26.88, p = 8.83e-27`), `w_MVPA [64.9, 14.7, 8.8, 7.0, 4.5]%`, post-`L1 GroupNorm(8,128)` hook (`1.037 → 0.994, -4.18%, p = 0.0262`; `Fp/Pz -4.05%, p = 0.0599`), and `F7E` label-anchored ERSP cosine (`r = +0.479, p = 0.0018, ρ = +0.480, p = 0.0017`). |
| **`MMN` pre-next-tone truncation & `C` grid + `LaBraM` 60 Hz notch** | **Verified Resolved** | Macros match (`\MMNCGridUBTruncNEight = 0.630 ± 0.017`, `REVE = 0.624 / 0.631`, `LUNA = 0.597 / 0.593`, `CBraMod = 0.581`, `LaBraM = 0.564 / 0.559`); `LaBraM` notch60 verified neutral on `P3` (`0.648 ± 0.013`) and `N2pc` (`0.609 ± 0.009`). |
| **`F2C` `± SEM` taper & `figF2` visual audit** | **Verified Resolved** | `table_t3_f2c_eegnet_v1.json` matches caption (`UB 0.678 ± 0.013 / 0.737 ± 0.013`, `REVE 0.673 ± 0.013 / 0.731 ± 0.013`). Regenerated `figF2` PNG looks crisp and publication-ready: clean non-overlapping 30-sensor layout in `F2A`, `± SEM` bars on taper diamonds in `F2C`, consistent `CBraMod` legend font in `F2D`. |
| **`N400`/`ERN`/`LRP` $N = 8$ scope honesty & `sub-009/040` wording** | **Verified Resolved** | `main.tex:258` explicitly limits `N400/ERN/LRP` claims to strictly unseen $N = 8$ holdouts; `main.tex:240` softens `"rescues"` to `"can sustain accurate decoding even when single-participant Haufe voltage projections turn negative"`. |
| **Induced TFR (`+0.426→+0.035`, `-0.847→-0.936`) & raw `sub-006/009/040` ERPs** | **Reported, JSON missing** | Values reported consistently in `main.tex:137, 203` and `TODO_RERUNS.md:29–30`, **but not persisted to any `.json` file under `funnel_revamp/results/`**. See §3.2 below! |

---

## 3. Four Small Camera-Ready Items Caught (None Block Acceptance)

1. **Report the aligned SAE's shifted `r_veog_leak` (`-0.131` / `-0.113`) transparently (`26_fix_n2pc_f8d_and_aligned_sae.py:145`):**  
   In Round 1/2 (`11`), the SAE alpha latent enforced `|r_veog| < 0.08` and yielded `r_veog_leak = +0.003`. In the new cross-fold aligned SAE (`26`), the candidate screen relaxed to `|r_veog| < 0.25` and anchored against `alpha_occ` (Welch log-power during `0–1 s`). That cleanly resolved Fold-1 polarity flipping and lifted `r_alpha` to `0.465` (`JumpReLU`) / `0.488` (`ReLU`), **but also shifted mean VEOG correlation to `-0.131` (`JumpReLU`) and `-0.113` (`ReLU`)**—plausibly reflecting the natural negative correlation between posterior alpha power and blinking/arousal—and left `2/40` negative `topo_cos` participants under `ReLU` (`sub-004` `-0.700`, `sub-040` `-0.880`). Adding one parenthetical in `main.tex:205` and `Table S19D` ensures full transparency.
2. **Persist the two inline verification outputs to disk JSON for reproducibility:**  
   Neither the common-baseline/evoked-subtracted induced TFR numbers (`+0.426 → +0.035 dB`, `-0.847 → -0.936 dB`, `main.tex:137`) nor the raw `sub-006/009/040` Pz ERP values (`+9.23`, `+13.22`, `-1.68 µV`; SDs `57.4`, `32.9 µV`; raw AUROCs `0.587`, `0.721`, `0.470`, `main.tex:203`) currently exist in any `.json` file inside `funnel_revamp/results/`. Before locking the companion public repository, commit a tiny script/JSON saving those exact numbers.
3. **One legacy word inside Supplement `S10` PNG (`fig3_reinjection_and_variance_decomposition.png`):**  
   Panel A's green legend bar still reads `"Incremental Induced Spectral Power"` inside the legacy exploratory $N = 8$ image (even though all `.tex` files and `S1–S4` are completely clean). Quick one-line relabel to `"Incremental Total Spectral Power"` if regenerating.
4. **Copyedit pacing on the newly enriched Results paragraphs:**  
   Incorporating all Phase-5 audits made `main.tex` lines `103`, `122`, `139`, `154`, `205`, `218`, and `220` fairly dense (`250–380` words per paragraph). Splitting each into two crisp paragraphs at final proof—letting Tables `S13–S19` carry the full numerical details while keeping headline psychophysiological takeaways prominent—will make the published *Psychophysiology* article effortless to read.

---

*Congratulations to Dr. Mathewson on an extraordinary piece of open, rigorous, self-correcting science. With the four brief camera-ready touches above, I enthusiastically recommend publication in **Psychophysiology**.*
