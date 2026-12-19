# Round-2 Peer Review Report — *Psychophysiology* (Simulated Review)

**Reviewer:** Kara D. Federmeier, Ph.D. (University of Illinois Urbana-Champaign)  
**Manuscript Title:** *Big Weights, Small Gains? Where EEG Foundation Models Actually Beat Classical Psychophysiology*  
**Author:** Kyle E. Mathewson  
**Re-Submission Package Verified:** `paper_v2/reviews/response_to_reviewers.md`, `paper_v2/main.tex` / `main.log`, `paper_v2/supplement.tex` / `supplement.log`, `paper_v2/references.bib`, `paper_v2/TODO_RERUNS.md`, `funnel_revamp/tex/tab_T4–T5`, `tab_S1–S2`, `funnel_macros.tex`, `fig7_per_subject_analysis_v1.json`, and updated PNGs (`figF3`, `figF4`, `figF7`, `figF8`, `figS2`, `figS4`, `figS5`).

---

## 1. Updated Editorial Recommendation

**Recommendation: Minor Revisions (Pending Staged Phase-5 Empirical Re-Runs)**

This is an exemplary Round-1-to-Round-2 revision. The author engaged seriously, transparently, and constructively with every single cognitive-neuroscience, time–frequency, single-participant, and editorial critique—never hand-waving away empirical gaps, clearly separating zero-re-run fixes from compute-heavy Phase-5 items staged in `TODO_RERUNS.md`. The manuscript now reads far more like a flagship *Psychophysiology* paper: the Abstract is concretely anchored (`+0.031 AUROC`, `~4×` participant efficiency), the Results prose is broken into clean digestible paragraphs, the Discussion directly engages N400, ERN/LRP, P3b construct debates, and the Table `T3` `Target RT ρ` paradox, all classic psychophysiology references are integrated (only `whitesides2004writing` remains uncited), every Supplementary Figure cross-reference in `main.tex` is corrected, the wrong baked-in `"Supplement Figure S1/S3"` headers on `figS2`/`figS4` are fixed with crisp `F1–F5` / `*` / `†` badges, and `figS5A` clearly highlights the Fold-1 negative alpha cluster.

I cannot recommend outright **Accept** yet for two reasons: (a) **honestly staged Phase-5 empirical checks**—above all, the evoked-subtracted (induced) + common-baseline TFR check, cross-fold aligned SAE dictionary, raw `sub-006`/`sub-009`/`sub-040` ERP checks, `MMN` pre-next-tone truncation, and `N170→N2pc` overlap fix in `F8D`—remain open before final publication; and (b) my independent verification on disk caught **one factual macro error in `main.tex` line 205** (`mean individual peak` prints `+32.4` instead of `+42.2`), **one residual `"Inverse-ICA"` in `tab_T4`**, and **four minor figure-caption sync misses** where the updated PNG titles/labels weren't mirrored in the LaTeX captions.

---

## 2. Round-1 Concern Status Table

| ID | Round-1 Concern | Status | Verification Note (Checked on Disk) |
| :--- | :--- | :--- | :--- |
| **F-M1** | Cognitive constructs (`N400`, `ERN`/`LRP`, `P3b` confounds, `Target RT ρ` paradox) | **Verified Resolved** *(prose/tables)* | Discussion line 230 adds balanced `N400` (`+0.038` gap, `Table S3` DiD `-0.055`), `ERN`/`LRP`, `P3b` debates (Donchin & Coles, Verleger, Polich, O'Connell, Twomey, Mathewson), and `Target RT ρ` paradox (`+0.073–0.116` vs. `-0.004`). `Table T5` adds `N400`/`ERN`/`LRP` row. |
| **F-M2** | Evoked vs. induced vs. total power slippage & TFR baseline/filtering | **Partially Resolved** *(Phase 5 open)* | `tab_S1` and `figS2`/`figS4` scrubbed of `"induced"` → `"total"` (zero regex hits in `main`, `supp`, `tab_S1–S2`, `tab_T4–T5`). `"zero-phase-filtered (forward–backward Butterworth)"` fixed (`main.tex:205`). Methods discloses `0.1–75 Hz` unbaselined TFR vs. `0.1–30 Hz` baselined ERP & Morlet `n_cycles`. `F3B` PNG retitled `"Total Morlet Power at Pz (N = 40; Evoked ERP Retained)"`. **Still open:** `F3B` LaTeX caption (`main.tex:131`) not synced; `main.tex:137` still says `"non-phase-locked 8–25-Hz"` on total power; Phase-5 common-baseline & evoked-subtracted (induced) TFR check queued in `TODO_RERUNS.md §3`. |
| **F-M3** | Single-participant findings, Fold-1 SAE inversion, `sub-009`/`sub-040`, `sub-008` EMG, `w_i/C_i` math, `F7E` Williams–Steiger | **Partially Resolved** *(Phase 5 open)* | Fold-1 inversion (`4/8` neg `topo_cos`, `0/32` Folds 2–5) documented in `main.tex:205` & annotated on `figS5A`. `sub-036` masked to `null`/`None` across all 14 JSON keys (`cardC` `n = 39` verified). `figS5C` caption corrected (`0.180` vs. `0.668` railed topo cosine). `sub-008` EMG, `sub-030` clipping, `sub-039` alpha ringing, and `sub-006` (`0.530`) all noted. `w_i, C_i` math explained cleanly (`main.tex:238`). `F7E` Williams–Steiger added (`t(37) = 2.72, p = 0.010, r_kh = +0.138`). **Still open:** `main.tex:240` retains `"rescues accurate decoding in non-canonical evoked responders"` before checking raw ERPs & classical baselines for `sub-009`/`sub-040`, and cross-fold SAE alignment is queued in `TODO_RERUNS.md §2–3`. |
| **F-M4** | `F7A–C` features, `F4D` broad CSD drops, `F8B–D`, binomial null | **Partially Resolved** *(minor caption sync + Phase 5)* | `main.tex` now notes `F7A` prefrontal negativity & late `Pz` undershoot, `F7B` post-decision blink release (`450–550 ms`), `F7C` global/posterior tonic alpha, `F4D` broad CSD drops (`Linear+PSD -0.170`, `CBraMod LP-FT -0.211`, `LUNA 64-ch 8–30 Hz 0.492`), `F8B` rank-1 vs. `60.6%` residual, `F8C` `-0.038`/`-0.098` unshifted stride penalties, `F8D` `N170* (32/40 UB-seen)` badge in PNG & body text, and conservative `p_0 = 0.50` binomial (`<0.0001`). **Still open:** `F4B`/`F7C`/`F8D` LaTeX captions not fully synced; Phase-5 `N170→N2pc` replacement & `LUNA`/`LaBraM` `F5A/C/D` remain queued. |
| **F-M5** | Prose pacing, archival hygiene, classic citations, cross-refs, `figS2`/`figS4` headers | **Verified Resolved** *(2 tiny leftovers)* | Results paragraphs split cleanly; Abstract concretely anchored; `TODO_RERUNS.md`/`run_all.sh`/`03_custom` scrubbed from `main.tex`/`tab_T5` (`supplement.tex:56,59` clean wording, no file path); all classic N400/P3b/TFR refs added and 14/15 previously uncited `.bib` entries now cited; all `main.tex` `S`-fig refs fixed (`S1, S3, S4, S5–S8`); `tab_S2` `\ref` keys fixed; `figS2`/`figS4` PNG titles fixed with `F1–F5`/`*`/`†` badges; APA `p < 0.001` in `Table S1`, `0.000` & `CI spans 0` in `Table S3`; `"Raw Univariate ERP"` harmonized. **Tiny leftovers:** `whitesides2004writing` uncited in `.bib`; `tab_T4:3` still says `"Inverse-ICA"`; `main.tex:262` still mentions local path `funnel_revamp/`. |
| **Minor** | `InvSAEBlinkFpOnePeakUV` peak-of-avg vs. mean-of-peaks, `main.tex` hardcoded macros | **BUG INTRODUCED** | `main.tex:205` distinguishes grand-avg vs. mean individual peak **but uses `\InvSAEBlinkFpOnePeakUV` (`+32.4`) for the mean individual peak**—so it prints `+32.4` twice instead of `+42.2`! (`tab_S1:22` correctly says `42.2 ± 4.0`.) |

---

## 3. Remaining Issues Caught in Round-2 Verification

### Immediate Zero-Compute Fixes (Do Before Camera-Ready / Phase 5)
1. **Fix `main.tex` line 205 duplicate `+32.4` macro bug:** Currently renders *"grand-average peak Fp1 `+32.4 µV/SD`, mean individual peak `+32.4 µV/SD`"*. Bind the mean individual peak to a dedicated macro returning `+42.2` (matching `tab_S1:22` and `fig7_per_subject_analysis_v1.json`) and keep `+32.4` for the grand-average peak.
2. **Scrub final residual `"Inverse-ICA"` in `tab_T4_whitebox_and_controls.tex` line 3** (still reads *"closed-loop Inverse-ICA bounds"*).
3. **Sync four LaTeX figure captions in `main.tex` to their updated PNGs:**
   - `F3B` (`main.tex:131`): update `"Condition-baselined Morlet ERSP"` → `"Total Morlet power (evoked ERP retained)"`.
   - `F4B` (`main.tex:148`): update `"pure bipolar EOG shortcut ceilings"` → `"pure bipolar HEOG reference baselines"`.
   - `F7C` (`main.tex:197`): update to `"Global/Posterior Tonic Alpha latent (n = 39 active)"`.
   - `F8D` (`main.tex:214`): add `"[N170*: 32/40 Universal-Brain corpus-seen]"` directly in the caption.
4. **Minor cleanup:** Prune uncited `whitesides2004writing` from `references.bib`; replace `main.tex:262` `\texttt{funnel\_revamp/}` with a public repo/OSF/Zenodo placeholder at submission; soften `"rescues accurate decoding in non-canonical evoked responders"` (`main.tex:240`) to *"retains above-chance decoding..."* until raw ERPs and classical baselines for `sub-009`/`sub-040` are checked; and note that the response letter's `"0 LaTeX warnings"` slightly overstates cleanliness (there are 6 benign `microtype`/float-specifier notices in `main.log` and 12 in `supplement.log`, with **0 errors, 0 undefined refs, and 0 citation warnings**).

### Open Phase-5 Empirical Blockers (Properly Queued in `TODO_RERUNS.md`)
1. **Evoked-subtracted (induced) + common-baseline TFR sensitivity check (`F-M2.4`):** Needed to substantiate `8–25 Hz` non-phase-locked ERD and `F7A/C` cleanly against `2 Hz` wavelet smearing and condition-specific `[-180, -40] ms` baselining.
2. **Cross-fold aligned SAE dictionary (`F-M3.1`) + raw `sub-006`/`sub-009`/`sub-040` ERP & classical-baseline checks (`F-Q4/Q7`):** Directly resolves the Fold-1 `4/8` polarity flip, silent `sub-036`, and the `"rescue"` claim.
3. **Unseen-cohort completeness (`MMN ≤500 ms` truncation, `F8D` `N170 → N2pc`, `LUNA`/`LaBraM` `F5A/C/D`, unified `>500 µV` guard, `Table T3` `Recentered xDAWN`):** Completing these removes the last structural caveats before final acceptance at *Psychophysiology*.

---

*Substantively, this is now a thoughtful, balanced, and deeply transparent revision—I commend the author for the speed and rigor of the response. Fix the `main.tex:205` `+32.4` macro slip, `tab_T4` wording, and four caption syncs immediately, execute the core Phase-5 checks, and this manuscript will be an outstanding contribution to *Psychophysiology*.*
