# Round-3 Adversarial Re-Review — Simulated Reviewer: Dr. Hubert Banville

**Reviewer persona:** Dr. Hubert Banville (Meta FAIR / Inria alum; lead author of *Universal-Brain*, Banville et al., 2026).  
**Independently verified on disk:** `paper_v2/reviews/response_to_reviewers.md` (Addendum), `paper_v2/main.tex` & `main.log`, `paper_v2/supplement.tex` & `supplement.log`, `paper_v2/TODO_RERUNS.md`, `benchmark/foundation_models.py`, `funnel_revamp/tex/tab_T4_whitebox_and_controls.tex`, `funnel_revamp/tex/funnel_macros.tex`, `funnel_revamp/figures/figF2_stage1b_hardware_montage_timing.png`, and raw result JSONs (`mmn_truncated_cgrid_v1.json`, `batchA_guard_eegbci_ctx8s_v1.json`, `batchB_tuned_attentive_pool_v1.json`, `batchC_5model_f5acd_stem_v1.json`, `ub_scaling_and_inlp_alpha_v1.json`, `fast_reviewer_controls_v1.json`, `verified_bugfixes_v1.json`, `fixed_n2pc_f8d_and_aligned_sae_v1.json`).

---

## 1. Editorial Decision

**Decision: Accept pending minor edits.**

I have independently checked every single gating item from Rounds 1 and 2 against the source code, raw JSON result files, rebuilt LaTeX logs, tables, macros, and regenerated figures — taking nothing in the Addendum on faith. The authors executed **every** deferred Phase-5 compute audit honestly, caught and repaired subtle downstream bugs in their own scripts (Bugs #1–#7), propagated every corrected value cleanly into the tables and macros without leaving stale pre-fix numbers behind, and resolved the remaining visual/build artifacts.

There are **zero remaining methodological, fairness, or compute blockers** for publication (with Section 4 / `F9` / `data/custom_cohort/` appropriately scoped as an open `[PendingData]` integration slot awaiting live lab recordings). I am particularly impressed by the rigor of:
- Unclipping the `MMN` `C` grid (`1e-7..10.0`) *and* truncating pre-next-tone (`≤ 500 ms`), which overturned the apparent `MMN` loss for *Universal-Brain* (`0.630`, `N=8`) and *REVE-Large* (`0.624`, `N=40`).
- Fixing `_context_patch_geometry` so `8.0-s` context slicing aligns to `0 ms` across all five model families on both *P3* and *N2pc*.
- Delivering the *Universal-Brain* `xtiny → tiny → small → base` scaling ladder (`P3` climbs monotonically `0.803 → 0.819` while `N2pc` stays flat `0.719–0.725`), which directly and cleanly separates representation scale from patch-duration bottlenecks.
- Delivering the fixed-probe zero-shot strictly unseen `N2pc` `F8D` replication (`0/40 UB-seen`, `SymLSE`, on-grid and off-grid).
- Replacing the buggy single-tone stem sweep and transposed outer-product `LEACE` with the small-signal 4-stage stem transfer (`0.424`) and exact Theorem-1 rank-2 `LEACE` (`cov_resid ≤ 1.04e-5`, `R² = -0.052`, `99.5%–100.4%` `P3` retention).

Only **one stale sentence** (`main.tex:80`) and a handful of **optional one-line copy-edits** remain before camera-ready acceptance.

---

## 2. Independent Verification Matrix (Round-1 & Round-2 Items)

| ID | Concern | Round-3 Status | Independent Disk Verification |
|---|---|---|---|
| **B-M1 / K-M1.2** | `MMN` dual fix (`≤ 500 ms` truncation + `C` grid `1e-7..10.0`) | **Verified Resolved** | `mmn_truncated_cgrid_v1.json`: `c_grid = [1e-7..10.0]`; `ub_base_0p5s = 0.6295 ± 0.0166` (`C = 1e-5`); `reve_large_1p0s = 0.6240` (`N=40`), `0.6308` (`N=8`, `C = 1e-5` all 5 folds); `luna_huge_0p47s = 0.5967` (`C = 1e-4`); `cbramod_1p0s = 0.5811` (`C = 1e-4`); `labram_1p0s_notch60 = 0.5635` (`C = 1e-5`). Zero clipping at `1e-7`. Matches `main.tex:103`. |
| **B-M2.1** | `LaBraM` `60.0 Hz` notch fix on US cohorts | **Verified Resolved** | `benchmark/foundation_models.py:40` confirmed `"notch": [50.0, 60.0]`. Verified in `mmn_truncated_cgrid_v1.json` (`0.5635` `N=40`) and `fast_reviewer_controls_v1.json` / `main.tex:103` (`P3 = 0.648`, `N2pc = 0.609` — isolating `C = 1e-5` unclipping as the `MMN` driver). |
| **B-M2.2** | Tuned `AttentivePoolProbe` (`GroupKFold` + 3-seed) | **Verified Resolved** | `batchB_tuned_attentive_pool_v1.json`: tuning lifts AP by `+0.012` to `+0.018` in 6/6 cells (`UB P3 0.782→0.800`, `REVE P3 0.764→0.779`, `LUNA P3 0.683→0.696`, etc.), while closed-form `L2` linear still leads in 6/6 (`+0.014` to `+0.077`). Reported in `main.tex:122` & `Table S17`. |
| **B-M2.3** | `LUNA-Huge` CSD stem-unfreezing past epoch-10 ceiling | **Verified Resolved** | Extended 40-epoch run (patience 8, early stop ep 19, best val ep 11 at `0.593`) verified in `funnel_macros.tex:992-995` (`\AdaptCSDLUNAStem = 0.575`, `\AdaptCSDLUNAStemVsFBRDiff = -0.134`, `p = 0.003`; `vs. frozen p = 0.060`). Paired cleanly with `fast_reviewer_controls_v1.json` spectrum check (`<8 Hz` `73.7% → 52.9%`, `8–30 Hz` `22.9% → 35.6%`, ratio `3.22 → 1.49`). |
| **B-M2.4 / Bug #2** | Exact `0-ms` integer-patch-aligned `8.0-s` context across all 5 FMs | **Verified Resolved** | `benchmark/foundation_models.py:100-120` (`_context_patch_geometry`) verified and invoked for **all 5** families (`lines 363, 380, 402, 426, 441, 459`). `verified_bugfixes_v1.json:668-853` matches `main.tex:103` verbatim (`P3`: `UB +0.005`, `REVE +0.002`, `CBraMod +0.012`, `LaBraM +0.031`, `LUNA -0.020`; `N2pc`: `-0.003` to `+0.013`). |
| **B-M2.5** | `X_struct` vs. `X_mean` on MI (`EEGBCI` 21-ch) | **Verified Resolved** | `batchA_guard_eegbci_ctx8s_v1.json:166-250` confirms `X_struct` beats `X_mean` across all 5 FMs; reported in `Table S16B`. |
| **B-M2.6** | `Universal-Brain` scaling ladder (`xtiny/tiny/small/base`) | **Verified Resolved** | `ub_scaling_and_inlp_alpha_v1.json` matches `main.tex:103` & `Table S14A` verbatim (`P3`: `0.803 → 0.808 → 0.815 → 0.819`; `N2pc`: `0.725, 0.719, 0.725, 0.719`). Excellent empirical test of scale vs. patching. |
| **B-M3** | Strictly unseen `N2pc` `F8D` (fixed probe, on/off-grid) & cleaned `N2pc` stride | **Verified Resolved** | `fixed_n2pc_f8d_and_aligned_sae_v1.json:50-225` matches `Table S15` verbatim: native `0.675 → 0.503 (+225 ms) / 0.488 (+250 ms)` vs. `Slide-50ms SymLSE` `0.560 → 0.563` (`p = 3.16e-7` at `+250 ms`, `3.15e-6` at `+225 ms`); COM slope `0.504` vs. `0.052` (on-grid) and `0.504` vs. `0.053` (off-grid). |
| **B-M4 / Bugs #1, #3, #4** | 5-model `F5A/C/D`, exact Theorem-1 `LEACE`/`2-D INLP`, `UB` 4-stage stem, real-MNI biometrics | **Verified Resolved** *(1 stale line in `main.tex:80`)* | Checked `verified_bugfixes_v1.json` vs. `batchC_5model_f5acd_stem_v1.json`: **zero stale pre-bugfix values** (`1.135`, `0.562`, `0.413`, `0.479`) leaked into `main.tex`, `supplement.tex`, or `tab_T4`! Exact `LEACE` (`cov_resid ≤ 1.04e-5`, `R² = -0.052`, `P3` ret `99.5%–100.4%`), small-signal stem (`0.424` vs. `L0 0.364`), real-MNI 3-seed biometrics (`54.2% / 37.3% / 49.4%`), `conv0` `22.2 Hz` single-lobe caveat (`main.tex:171`), and `F5D` negative `R²` caption note (`main.tex:167`) all verified live! |
| **B-M5 / B-M6** | Scope limits, uniform guard, Bug #7 ref audit, `"Inverse-ICA"` scrub, LaTeX logs | **Verified Resolved** | `verified_bugfixes_v1.json:453-560` matches `main.tex:154`. Zero `"Inverse-ICA"` hits across `main.tex`, `supplement.tex`, and `tab_T*.tex` (`tab_T4:3` fixed!). `main.log` & `supplement.log` show **zero errors, zero undefined refs, zero rerun warnings**. |
| **Visual polish** | `figF2` Panel A labels, Panel C taper `± SEM`, Panel D `"CBraMod"` font | **Verified Resolved** | Visually inspected regenerated `figF2_stage1b_hardware_montage_timing.png`: **all three fixed cleanly!** Panel A scalp labels are crisp and separated; Panel C taper diamonds have `± SEM` bars; Panel D `"CBraMod"` legend kerning is spotless. |

---

## 3. Remaining Minor Copy-Edits (Non-Blocking)

1. **`main.tex:80` (stale parenthetical — please fix before camera-ready):** Still reads *"(LUNA-Huge and LaBraM spectral audits remain for future replication)"*. Update to *"(LUNA-Huge and LaBraM extensions reported in Supplementary Table~S18)"*.
2. **`main.tex:43` (Abstract, very minor):** Consider adding a brief clause clarifying that on strictly truncated passive *MMN*, unclipped heavy regularization ($C = 10^{-5}$ / Ridge) allows the strongest FMs to *tie* (not lose to) classical leaders (`UB 0.630` on `N=8`, `REVE 0.624` on `N=40`), keeping the Abstract fully synchronized with the updated Results line 103.
3. **`main.tex:122` (very minor):** Add a 2-word parenthetical `(Ridge pipeline)` beside the `0.721 → 0.728` uncleaned `N2pc` stride quote to distinguish it cleanly from Table `T2`'s LogReg `0.720`.
4. **`Table S16A` note (transparency check):** In `batchA_guard_eegbci_ctx8s_v1.json`, `n_subjects_loaded` is `40` for `P3`, `N2pc`, `N170`, and `MMN`, while local disk subsets were `ERN=11`, `LRP=12`, and `N400=0`. Ensure `Table S16A` clearly states that uniform-guard re-verification covers `P3`/`N2pc`/`N170`/`MMN` ($N = 40$) rather than implying all 7 tasks were re-loaded locally.
5. **Minor note on `main.tex:163` (`F5` caption):** Already honestly states `(3/5 Encoders in A, C, D; 5/5 in B)` and points to `Supplementary Table~S18`; optionally reference `Table~S18` directly in the bold header sentence too so readers skimming figures see all five models are now audited.

---

*End of Round-3 final review — Dr. Hubert Banville persona. Congratulations to the author on a remarkably thorough, honest, and reproducible benchmark paper.*
