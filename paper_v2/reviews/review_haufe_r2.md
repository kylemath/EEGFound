# Round-2 Peer Review Report — Simulated Reviewer: Prof. Stefan Haufe

- **Reviewer Persona:** Prof. Stefan Haufe (TU Berlin & Physikalisch-Technische Bundesanstalt)
- **Manuscript:** *Big Weights, Small Gains? Where EEG Foundation Models Actually Beat Classical Psychophysiology* (`paper_v2/main.pdf`, `paper_v2/supplement.pdf`, `paper_v2/reviews/response_to_reviewers.md`)
- **Round-2 Recommendation:** **Major Revision (Pending Phase 5 Code/Compute Fixes)**
- **Date:** December 2026

---

## 1. Editorial Summary & Decision

I thank the authors for a disciplined, transparent, and technically responsive Round-2 package. Rather than papering over compute-heavy defects, you have cleanly resolved the presentation, LaTeX, cross-referencing, caption, and `sub-036` (`n = 39`) masking issues while staging the deeper `07`/`10` code rewrites in `paper_v2/TODO_RERUNS.md`. That honesty is commendable.

However, from the standpoint of mathematical and statistical validity, **this manuscript cannot yet move to Minor Revision or Acceptance** until the core empirical/code fixes in Phase 5 (`H-M2`, `H-M3`, `H-M4`, `H-M6`, `H-M7`, and the `H-M8` label-anchored ERSP check) are actually executed and reflected in the figures and tables. I also found **three minor discrepancies between `response_to_reviewers.md` and the actual files on disk**, plus one rounded-macro arithmetic slip (`+32.4%` vs. exact `+31.5%`) in Supplementary Figure `S4`'s caption, all easily fixed in minutes.

---

## 2. Status Table of Round-1 Concerns (Independently Verified on Disk)

| ID | Round-1 Concern | Round-2 Status | Verification Notes |
|---|---|---|---|
| **H-M1** | Nonlinear Haufe scope & `"Inverse-ICA"` naming | **Partially Resolved** | Cleaned from `main.tex`, `supplement.tex`, and `13_build_fig7_subject_supplement_tex.py`. **Still present** in `tab_T4_whitebox_and_controls.tex:3` (which is `\input` directly into `supplement.tex`), `fig_F7_stage4b_superposition_sae_and_blink_gating.tex:4`, and `funnel_figures_storyboard.tex:35`. |
| **H-M2** | `F8A` `0.1–30` vs. `0.1–75 Hz` mismatch, dB-RMS units, brick-wall band-stop, `n = 5` `df = 3` | **Still Open (Phase 5)** | Transparently flagged in `main.tex:218` and queued in `TODO_RERUNS.md` §3. Gating blocker until recomputed on matched `0.1–75 Hz`, consistent power units, tapered band-stop, input-scaled gradient control, and `40×5` paired $t_{39}$. |
| **H-M3** | `F8B` clamps, `u_tr_f[-8:]`, rank-1 `0.498` vs. `60.6%` residual | **Partially Resolved / Open (Phase 5)** | Reconciliation prose added to `main.tex:218` (good, though `60.6%` is hardcoded instead of `\InvUBVarNonlinPct\%`). Clamps, inner `GroupKFold`, matched `demean_trials`, and shared-phase null remain queued in `TODO_RERUNS.md` §3. |
| **H-M4** | `F5D` `"Source-Fold Guardedness"`, `adv_alpha` leakage, `INLP` `α=5000`, `sub_mean R² = -3.44..-4.48` | **Partially Resolved / Open (Phase 5)** | `figF5D` legend nicely relabeled `"Retrained Train→Test OOF Guardedness"`. However, `main.tex:173` still states `"nonlinearly entangled"` without noting the negative within-subject `R²` / Fold-2 negative caveat; nested `adv_alpha`, `INLP` `α` sweep, and `r`/`ρ` remain queued in `TODO_RERUNS.md` §3. |
| **H-M5** | `S3` VEOG denoise/noise asymmetry & post-hoc Block-11 interaction | **Verified Resolved** *(swap check queued)* | `supplement.tex:67` caption honestly documents `0.92%` P300 MLP convergence vs. `2–3×` early-MLP divergence and negative `Attn` noise flips (`-5.8%..-4.8%`); `MLP`/`Attn` labels harmonized; 12-block BH-FDR reported (`Block 11 q_BH = 1.44e-13`, `10/12` survive). Latency-matched VEOG swap check properly queued. |
| **H-M6** | Hardcoded `c = 0.01` / `α = 5000` in `07` & `11` (`0.819` → `0.785` drop) | **Still Open (Phase 5)** | Properly queued in `TODO_RERUNS.md` §1. Major gating blocker for Stage 3–4 consistency. |
| **H-M7** | Exact post-`GroupNorm` autograd hook & missing `guard_recordings` in `10` | **Still Open (Phase 5)** | Properly queued in `TODO_RERUNS.md` §3. |
| **H-M8** | `sub-036` `n = 39` masking & `F7E` SNR circularity | **Mostly Resolved** *(check queued)* | **Verified on disk:** all 14 `sub-036` `sae_alpha` fields are `null` in `fig7_per_subject_analysis_v1.json`, all `cardC_sae_alpha` stats are `n = 39`, and `main.tex:205` now prints `\FSevenAlphaRMean` (`+0.234 ± 0.030`). Minor plumbing note: `04` still pulls `\InvSAEAlphaTestVEOG` from `07` instead of `11`. Label-anchored ERSP cosine check properly queued. |
| **H-M9** | Binomial null (`p=0.50`), BH-FDR families, Williams–Steiger | **Partially Resolved** | Exact `p_0 = 0.50` binomial (`34/40`, `p = 4.18×10^{-6}` — independently verified!), `Table T3` Williams–Steiger BH-FDR, and `F7E` Williams–Steiger (`t(37)=2.72, p=0.010`) are verified. **Gap vs. response letter:** `fig7_per_subject_analysis_v1.json` still contains **only** the single 11-test Pearson `bh_fdr_q` key—separate Card A/B/C families and Spearman `q`-values claimed in `response_to_reviewers.md` are **not** present on disk. |
| **H-M10** | 29 duplicate `\FSeven*` macros, 5 unresolved `\ref`s, off-by-2 `S*` refs | **Verified Resolved** *(minor warnings remain)* | `fig7_subject_macros.tex` cleanly uses `\providecommand` (`131`, `0` `\newcommand`); `xr-hyper` resolves all 5 cross-doc `\ref`s; **0 LaTeX errors and 0 undefined/multiply-defined refs** in both logs; all `main.tex` `S3`, `S4`, `S5–S8` refs match `supplement.tex` figure order. |
| **H-m5** | `Murphy et al. (2024)` citation | **Verified Resolved** | Verified `murphy2024correcting` in `references.bib` and cited in `main.tex`. |

---

## 3. New / Remaining Issues Found on Disk

1. **Discrepancy — `"0 LaTeX errors/warnings"` overstated in `response_to_reviewers.md`:** Both PDFs compile cleanly with **0 errors and 0 undefined/multiply-defined references**, which is excellent—but `main.log` still emits **6 warnings** (including `LaTeX Warning: Label(s) may have changed. Rerun to get cross-references right.`) and `supplement.log` emits **12 warnings** (including `Package natbib Warning: Empty thebibliography environment on input line 3.`). Run one extra `pdflatex` pass and update the claim accurately.
2. **Arithmetic rounding slip in `supplement.tex` `S4` caption (`+32.4%` vs. exact `+31.5%`):** Line 75 reports `(+32.4% prefrontal mean)` derived from the rounded macros `1.39 / 1.05`, whereas the exact unrounded values in `adversarial_hardening_v1.json` (`1.3854 / 1.0533`) yield **`+31.5%`**. Wire this to a macro rather than hand-dividing rounded displays.
3. **Three residual items missed by `response_to_reviewers.md`:**
   - **H-M1:** `"Inverse-ICA"` still appears in `tab_T4_whitebox_and_controls.tex:3` (inside `supplement.pdf`), `fig_F7_stage4b_superposition_sae_and_blink_gating.tex:4`, and `funnel_figures_storyboard.tex:35`.
   - **H-M9:** Separate Card A/B/C BH-FDR families and Spearman `q`-values are claimed in `response_to_reviewers.md` line 109, but `11_compute_fig7_per_subject.py` and `fig7_per_subject_analysis_v1.json` have no `q_family` or `spearman_bh_fdr_q` keys yet.
   - **Macro hygiene:** `\FSevenDualBinomFiftyP` is defined as `<0.0001` in `funnel_macros.tex` vs. `= 4.18 \times 10^{-6}` in `fig7_subject_macros.tex`; `04_build_funnel_macros_and_tables.py:556` still reads `\InvSAEAlphaTestVEOG` from `07` (`sub-036 = 0.0`) rather than `11` (`n = 39`, happens to round identically to `+0.003`); `main.tex:173` hardcodes `-0.022`/`-0.066` and `main.tex:218` hardcodes `60.6%`.
4. **Remaining wording polish:** `main.tex:258` still refers to `"passband-matched broadband ocular regression"`, and `F5A` / `main.tex:171` still leaves CBraMod's `60 Hz` beta/gamma band-stop quirk (`-5.2%` / `+6.6%`) unexplained.

---

## 4. Top Remaining Gating Blockers for Acceptance (Phase 5)

1. **`H-M2` (`07` `F8A`):** Recompute Haufe evoked FFT on matched **`0.1–75 Hz`** input, replace dB-RMS `h_in_sub` with consistent power units, add an input-scaled gradient (`|X(f)·G(f)|`) and linear `w_MVPA` gradient comparison, swap brick-wall FFT zeroing for smooth tapered band-stop, and save the `40×5` shares for a paired $t_{39}$ Delta-vs-Gradient test.
2. **`H-M6` & `H-M3` (`07`/`11` nested `C` + `VarDecomp` hygiene):** Replace hardcoded `c = 0.01`/`α = 5000` with inner `GroupKFold` (closing the `0.819` vs. `0.785` discrepancy across Stage 3–4), remove `R²` clamps (`max(0, rv)`, `max(rv, rc)`), replace `u_tr_f[-8:]` with inner `GroupKFold`, and separate between-class vs. within-class `R²`.
3. **`H-M4` & `H-M7` (`07` `F5D` + `10` Controls 1 & 4):** Nest `adv_alpha` inside each `7→1` split, run the `INLP` `ridge_alpha` sweep, report pooled/fold/within-subject `r`/`ρ` (addressing `-3.44..-4.48` `sub_mean R²`), hook `torch.autograd.grad` directly post-`GroupNorm`, and add `guard_recordings` to `10` Controls 1 & 4.

---

*Once the Phase 5 items above are executed and the three minor response-letter/caption discrepancies are tidied, I expect this paper to be an exemplary, high-impact methodological benchmark.*
