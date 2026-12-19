# Round-2 Peer Review: *Big Weights, Small Gains? Where EEG Foundation Models Actually Beat Classical Psychophysiology*

**Reviewer:** Dr. Emily S. Kappenman (simulated)  
**Affiliation:** Department of Psychology, San Diego State University  
**Reviewed Package:** `paper_v2/reviews/response_to_reviewers.md`, `paper_v2/main.tex` & `main.log`, `paper_v2/supplement.tex` & `supplement.log`, `paper_v2/TODO_RERUNS.md`, `funnel_revamp/tex/tab_T1`–`tab_T5`, `tab_S1`, `funnel_macros.tex`, and updated rendered PNGs (`figF2`, `figF3`, `figF4`, `figF7`, `figF10`, `figS_groupnorm_blink_scaling`, `figS5`).

---

## 1. Updated Editorial Recommendation

**Recommendation: Major Revision (Pending Phase 5 Compute Re-Runs)**

I want to commend the authors for an exceptionally candid, disciplined, and thorough zero-re-run revision pass. Every prose, citation, statistical-reporting, macro-consistency, and caption fix that could be completed without GPU/L40S re-runs was executed carefully, and deferred compute runs are honestly staged in `TODO_RERUNS.md` rather than hand-waved. In particular, the new **cohort-wide `N = 40` `MMN` SOA audit** (`39,195` intervals: median `0.587 s`, min `0.523 s`, `0.00%` deviant→deviant vs. `25.50%` standard→deviant), the fixed `main.tex:122` guarded `N2pc` comparison (`CBraMod LP-FT 0.687` vs. `Matched Linear+PSD 0.674, p = 0.012`; tying `EEGNet Matched 0.678, p = 0.092, BF01 = 1.51`), the `Table T3` BH-FDR Williams–Steiger `q`-values (`0.049`, `0.002`, `0.001`), and the figure polish on `figF3`, `figF4`, `figF7`, `figS_groupnorm_blink_scaling`, and `figS5` are all major improvements.

**Why this remains Major Revision rather than Minor Revision:** Because the core *empirical* ERP-protocol fixes remain queued in Phase 5 (`TODO_RERUNS.md`), I cannot sign off on acceptance until the paper's primary numbers are free of known confounds. Specifically, **three headline blockers** keep this at Major Revision:
1. **`MMN` truncated re-run (`[0, 450]` / `[0, 500] ms`):** With `0/7,956` deviant→deviant transitions verified across all 40 participants, *every* current `MMN` AUROC in `Table T2`/`S2` still reflects next-stimulus and sequence-probability contamination.
2. **Unified `>500 µV` railed-channel guard in `benchmark/eeg_data.py` + Stage 1 / `Table T3` re-run:** `Table T2`, `Table T3`, `Table S2`, `Table S4`, `Table S7`, `F1`, and `F4B` still run on unrepaired railed channels (`sub-009 PO8`, `sub-030 Fp1`, `sub-035 PO3`, `sub-039 Oz`, `N170 sub-029 Oz`), and `figF2D` vs. `figF4B` still plot guarded vs. unguarded EOG-regressed scores (`0.825` vs. `0.821` on `P3`; `0.680` vs. `0.678` on `N2pc`).
3. **Passband-matched EOG regression + ICA / saccade-rejected `N2pc` (`K-M3`), plus `Table T3` completeness (`Recentered xDAWN` & `[0.0, 1.0] s` `Canonical MVPA`):** The manuscript still cannot show whether its flagship classical winner (`Recentered xDAWN`) beats or trails `Canonical MVPA` on construct specificity, nor whether `N2pc` / `P3` conclusions hold under true passband-matched EOG regression, ICA, or `|HEOG|` saccade rejection.

---

## 2. Round-1 Concern Status Table

| ID | Round-1 Concern | Status | Verification Notes |
|---|---|---|---|
| **K-M1** | `MMN` 1.0 s epoch next-stimulus & sequence leakage | **Partially Resolved (Re-run in Phase 5)** | Cohort-wide `N = 40` SOA/transition stats verified in `main.tex:103` (`0.587 s`, `0.00%` vs `25.50%`), `tab_T5:11`, `figF10`, and `figF3A` (`"Next tone (~587 ms)"`). Full `[0, 450/500] ms` truncated re-run still open (`TODO_RERUNS.md §1`). |
| **K-M2** | Inconsistent `>500 µV` railed-channel guard & `main.tex:118` mixed macros | **Partially Resolved (Re-run in Phase 5)** | Mixed-macro bug cleanly fixed in `main.tex:122` (`0.687` vs `0.674`, `p=0.012`; ties `EEGNet 0.678`, `p=0.092`, `BF01=1.51`). `sub-029 Oz` & `sub-009 PO8` disclosed. Shared loader unification & Stage 1/`T3`/`F4B` re-runs still open (`TODO_RERUNS.md §1`). |
| **K-M3** | EOG regression passband mismatch & `FP2` self-regression | **Partially Resolved (Re-run in Phase 5)** | `"passband-matched"` claim scrubbed from `main.tex:154` and `figF4A`; `figF4B` retitled accurately to `"Bipolar HEOG + VEOG Regression (0.3–30 Hz, N = 40)"`. True `0.1–30/75 Hz` blink-window regression, ICA comparator, and saccade-rejected `N2pc` still open (`TODO_RERUNS.md §1`). |
| **K-M4** | High-pass filters, `widmann2015digital`, `Canonical MVPA` window & `UB CAR+base` | **Partially Resolved (Re-run in Phase 5)** | `widmann2015digital` cited, MNE FIR/Morlet parameters disclosed, `UB CAR+base = 0.781` noted (`main.tex:78`). `REVE 0.5 Hz` waveform distortion test and `[0.0, 1.0] s`-aligned `Canonical MVPA` in `T2/T3` still open (`TODO_RERUNS.md §1–3`). |
| **K-M5** | `ERN sub-005`, artifact rejection & `P9/P10` reference poles | **Partially Resolved (Re-run in Phase 5)** | `sub-005` (`n_err = 2`) explicitly named in `main.tex:62` & `tab_T5:12`. `P9/P10` vs. `CAR` vs. `CMS/DRL` table still open (`TODO_RERUNS.md §1`). |
| **K-M6** | `Table T3`: missing `Recentered xDAWN`, `85.0%` retention, SME formula, Williams–Steiger | **Partially Resolved (Re-run in Phase 5)** | `85.0%` retention disclosed, BH-FDR `q`-values added (`0.049/0.002/0.001`), stratified `r_SB` caveat noted. **Note:** written SME formula in `main.tex:84` needs exact 2-sample correction (see §3 below). Adding `Recentered xDAWN`, matched `85%` clean trials, chronological `r_SB`, and bootstrap `SME` / `Δr` CIs remain open (`TODO_RERUNS.md §3`). |
| **K-M7** | `F5` `"All Five"` title & `F8D` `N170` overlap | **Partially Resolved (Re-run in Phase 5)** | `F5` caption honestly adds `(3/5 Encoders in A, C, D; 5/5 in B)`; `N170` overlap (`32/40`) noted in `main.tex:220` & `F8D`. Completing `LUNA`/`LaBraM` in `F5/T4A` and replacing `N170` with unseen `N2pc` in `F8D` remain open (`TODO_RERUNS.md §2`). |
| **K-M8** | `EEGBCI` `21-ch CSD` drops, CSD params & `LUNA` chance | **Verified Resolved (spectrum check queued)** | MNE CSD parameters (`m = 4, λ = 1e-5`) and `kayser2006principal` added (`main.tex:78`). Broad CSD drops (`−0.170`, `−0.211`) and `LUNA 64-ch 8–30 Hz = 0.492` highlighted (`main.tex:156`). Power-spectrum check queued (`§1`). |
| **Minor** | `r_alpha` (`n=39` `+0.234`), hardcoded numbers, `F7E ρ`, `S5C`, `sub-009`, `T4A†`, `S7` | **Verified Resolved (3 tiny leftovers below)** | `sub-036` masked to `n = 39` (`+0.234 ± 0.030`); `ρ = +0.516` added; `S4`/`S5C` captions clarified; `tab_T4` `CBraMod†` footnote and `tab_S7` demeaning lifts added. |
| **Figs** | `figF3`, `figF4`, `figF7`, `figF10`, `figS4`, `figS5` | **Verified Resolved** | `figF3A` (`P3` bar, `N170 pk 155 ms`, `MMN ~587 ms`), `figF4A–B` (`Blink ΔRMS`, `Bipolar HEOG+VEOG`), `figF7C–D` (`Global/Posterior Tonic Alpha`, `sub-009*/040`), `figS5A` (Fold-1 cluster annotation), `figF10` (`MMN` row) all verified visually. |
| **Figs** | `figF2A` label overlaps & `figF2D` `CB[aMod` artifact | **Still Open (Minor Visual)** | Confirmed in updated `figF2` PNG (details in §3). |
| **Tables** | `Table S6` `EEGNet` runtime, `F2C` taper `± SEM`, `[PendingData]` | **Still Open in Phase 5** | Honestly retained/tracked in `TODO_RERUNS.md §3–4`. |

---

## 3. New & Remaining Factual, Code, or Visual Issues Found in Round 2

1. **Macro bug in `main.tex:205` (`+32.4` printed twice!):**
   - `main.tex` line 205 reads: `grand-average peak Fp1 +32.4~\mu\text{V}/\mathrm{SD}, mean individual peak \InvSAEBlinkFpOnePeakUV~\mu\text{V}/\mathrm{SD}`.
   - Checking `funnel_macros.tex` confirms **`\InvSAEBlinkFpOnePeakUV` = `+32.4`**, so the compiled text contradicts itself (*"grand-average peak +32.4, mean individual peak +32.4"*). `Table S11` line 22 correctly lists `42.2 ± 4.0` (cf. grand avg. `+32.4`). Replace with the per-subject mean macro (`42.2 ± 4.0`).
2. **Imprecise difference-wave SME formula in `main.tex:84`:**
   - Currently reads `$\text{SME} = \mathrm{SD}_{\text{trials}}/\sqrt{n_{\text{trials}}}$ per condition difference`.
   - The actual computation in `benchmark/run_psychophysiology_expansion.py:703` is the standard two-sample difference-wave SME: $\mathrm{SME} = \sqrt{s_T^2 / n_T + s_{NT}^2 / n_{NT}}$ (for independent Target and NonTarget trial means, Luck et al. 2021). Update the equation verbatim.
3. **Three missed legacy labels:**
   - `funnel_revamp/tex/tab_T4_whitebox_and_controls.tex:3` still writes `"closed-loop Inverse-ICA bounds"` (missed in the H-M1 rename).
   - `paper_v2/main.tex:197` (`figF7` caption) still reads `"Zero-Peek SAE Posterior Alpha latent"` (whereas the `figF7C` PNG and body line 205 read `"Global/Posterior Tonic Alpha Latent"`).
   - `paper_v2/supplement.tex:101` (`figS4` caption) and `tab_S1_fig7_subject_summary.tex:28` still read `"Posterior Alpha Latent"`.
4. **Remaining minor visual defects in `figF2` PNG:**
   - **`figF2A` scalp layout:** Middle electrodes improved, but outer labels still touch/overlap (`Fp1`/`F3`, `Fp2`/`F4`, `CPz`/`Cz` marker, `PO3`/`PO7`, `PO4`/`PO8`). Consider radial leader lines or a slightly wider subplot box.
   - **`figF2D` legend:** Both `CBraMod` legend entries still exhibit a minor font-hinting/kerning glitch that renders `CBraMod` visually like **`CB[aMod`**.
5. **Minor archival hygiene & log overstatement:**
   - `figF10` bottom-right box still displays the internal filename **`Auto · run_all.sh`**.
   - `response_to_reviewers.md:4,111` states `"0 LaTeX errors/warnings"`. Actual logs show **0 fatal errors and 0 undefined references** (excellent!), alongside minor non-fatal warnings in `main.log` (`!h -> !ht`, `Text page 11 contains only floats`, `Label(s) may have changed. Rerun...`—needs one extra `pdflatex` pass) and `supplement.log` (`Empty thebibliography environment`).

---

## Bottom Line

This revision dramatically elevates the rigor, honesty, and clarity of the manuscript. Fixing the 5 small leftovers in §3 immediately (10 minutes of edits + one `pdflatex` rerun) and executing the core Phase 5 empirical checks—especially **`MMN` pre-next-stimulus truncation**, **unified `>500 µV` railed-channel repair across Stage 1/`Table T3`**, **passband-matched EOG regression / ICA / saccade-rejected `N2pc`**, and **`Recentered xDAWN` in `Table T3`**—will make this an outstanding, publication-ready contribution.
