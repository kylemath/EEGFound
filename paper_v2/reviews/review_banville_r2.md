# Round-2 Peer Review — Simulated Reviewer: Dr. Hubert Banville

**Reviewer persona:** Dr. Hubert Banville (Meta FAIR / Inria alum; lead author of *Universal-Brain*, Banville et al., 2026).  
**Package verified on disk:** `paper_v2/reviews/response_to_reviewers.md`, `paper_v2/main.tex` & `main.pdf` (`main.log`), `paper_v2/supplement.tex` & `supplement.pdf` (`supplement.log`), `paper_v2/TODO_RERUNS.md`, `funnel_revamp/tex/tab_T1`–`T5`, and regenerated figures `figF1`, `figF2`, `figF5`, `figF6`, `figF8`, `figF10`.

---

## 1. Updated Editorial Recommendation

**Recommendation: Major Revision (Pending Gating Phase 5 Re-Runs).**

This is an impressively responsive, honest, and disciplined zero-re-run revision. The authors did not sweep a single critique under the rug, did not fabricate or overclaim deferred results, fixed nearly every prose, framing, cross-reference, unit-label, and figure-annotation defect, and surfaced the `MMN` SOA/sequence-leakage discovery cleanly. On **transparency and scientific framing**, this manuscript is already near-acceptance quality.

However, as a peer reviewer auditing foundation-model fairness, **I cannot recommend Minor Revision or Accept until the core Phase 5 empirical fixes actually run and update the headline numbers.** Disclosure is necessary, but it does not substitute for fixing a clipped regularization grid (`C >= 1e-4`), a missing 60-Hz US mains notch on `LaBraM`, an optimization loop halted at epoch 10/10 while still climbing (`LUNA-Huge` CSD stem unfreezing), an unflagged-until-now `32/40` UB-seen `N170` curve in `F8D`, and an `[0, 1000] ms` `MMN` epoch containing a second tone at `~587 ms`. Once those gating Phase 5 re-runs land cleanly, I expect this to move directly to Accept (or very minor polish).

### Top 3 Gating Phase 5 Blockers for Acceptance
1. **`MMN` Dual Fix — Truncation (`≤ 500 ms`) + Extended `C` Grid (`1e-7..10.0`) (`B-M1`, `K-M1.2`):** The current `MMN` table (`tab_T2`) mixes next-stimulus/sequence leakage (`median SOA 0.587 s`, `0.00%` dev→dev) with lower-boundary `C = 1e-4` clipping (~25× weaker than Ridge `α ≤ 2.5e5`). Re-running `MMN` strictly truncated to `≤ 500 ms` with nested `C` extended to `1e-7` (logging selected `C` per fold) is mandatory before finalizing any claim about passive transients vs. FMs.
2. **Hard FM Fairness Bugs — `LaBraM` 60-Hz Notch, `LUNA-Huge` CSD Epoch Ceiling, & `AttentivePoolProbe` (`B-M2.1–B-M2.3`):** `labram` still runs without a `60.0 Hz` notch on US cohorts; `LUNA-Huge` CSD stem-unfreezing still stops at `selected_phase2_epoch = 10` of `range(1, 11)` while climbing (`0.549 → 0.582`); and `Frozen AP` remains an untuned single config with a ~5-subject contiguous val block. At minimum, the `LaBraM` notch and `LUNA` `T_max = 30–50` re-runs must be executed — and **until then, `main.tex:156` must note the epoch-10 ceiling inline**.
3. **Zero-Overlap `F8D` (`N170` → `N2pc`) & Complete 5-Model `F5A/C/D` (`B-M3`, `B-M4`):** Badging `N170* (32/40 UB-seen)` in `figF8D` and `(3/5 Encoders)` in `figF5A` is great stopgap hygiene, but camera-ready acceptance requires replacing `N170` in `F8D` with strictly unseen `N2pc` ($N = 40$) (plus EOG-regressed `N2pc` `100-ms` stride) and either completing `LUNA-Huge`/`LaBraM` in `F5A/C/D` & `T4A` or retitling `F5` permanently.

*(Secondary, non-blocking nice-to-haves already staged well in `TODO_RERUNS.md`: `ub_xtiny/tiny/small` scaling ladder, uniform `8.0 s` context slicing for all 5 FMs, `INLP` `ridge_alpha` sweep, full UB multi-layer stem transfer function, and `X_struct` MI flattening check.)*

---

## 2. Status Table of Every Round-1 Concern

| ID | Round-1 Concern | Status | Verification on Disk |
|---|---|---|---|
| **B-M1** | `MMN` `C >= 1e-4` clipping & unreported `UB`/`REVE` Ridge ties; `N2pc` LogReg/Ridge drift | **Partially Resolved** (prose ✓; re-run open) | `main.tex:103` softened to *"every multivariate zero-pretraining baseline"* and now reports **both** `REVE` Ridge (`0.623` `N=40`; `0.625` `N=8`) and `UB` Ridge (`0.620` native / `0.629` 1-patch `N=8`). `tab_T5` & `figF10` updated. **Open:** Phase 5 `C` grid extension (`1e-7..10.0`) + truncation; `main.tex:122` still compares Ridge `0.721` vs. Table `T2` LogReg `0.720` on `N2pc`. |
| **B-M2.1** | `LaBraM` missing `60.0 Hz` notch on US cohorts (`foundation_models.py:40`) | **Still Open (Phase 5)** | Staged in `TODO_RERUNS.md` §1 (`line 8`). No code re-run claimed. |
| **B-M2.2** | `AttentivePoolProbe` untuned hyperparams & ~5-subject contiguous val block | **Partially Resolved** (disclosed ✓; re-run open) | Verified on disk in `supplement.tex:315` (Table S7 caption). Tuned re-run staged in `TODO_RERUNS.md` §2 (`line 14`). |
| **B-M2.3** | `LUNA-Huge` CSD stem-unfreezing hit epoch-10 ceiling (`0.549 → 0.582`) | **Still Open (Phase 5)** | Staged in `TODO_RERUNS.md` §1 (`line 9`). **Note:** `main.tex:156` does *not* yet warn readers inline that epoch 10 was the ceiling! |
| **B-M2.4** | Asymmetric `8.0 s` context (`ctx_patch_slice` UB-only) | **Still Open (Phase 5)** | Staged in `TODO_RERUNS.md` §2 (`line 15`). |
| **B-M2.5** | Asymmetric `X_struct` pooling on `n_chans > 32` / `n_tp > 2` (MI) | **Still Open (Phase 5)** | Staged in `TODO_RERUNS.md` §2 (`line 16`). |
| **B-M2.6** | Unreported `UB` scaling ladder (`ub_xtiny/tiny/small/base`) | **Still Open (Phase 5)** | Explicitly scoped as limitation in `main.tex:258` and staged in `TODO_RERUNS.md` §2 (`line 16`). |
| **B-M3** | `F8D` `N170` `32/40` UB-seen overlap; `S9B` `N=103` mix; uncleaned `N2pc` stride | **Partially Resolved** (labeled ✓; re-run open) | Verified visibly in `figF8_stage4c_filter_vs_pattern_and_invertibility.png` Panel D (`N170* ... 32/40 UB-seen`), `main.tex:220`, and `supplement.tex:400` (Table S9B `83/103`). **Open:** replacing `N170` with unseen `N2pc` and cleaned `N2pc` stride (`TODO_RERUNS.md` §2). |
| **B-M4** | `F5A` CBraMod unit mismatch (`0.279/0.855` vs `0.700/2.142`), `F5` `3/5` title, `F5B` below-random, `F5D` guardedness | **Verified Resolved** (prose/fig ✓; `LUNA`/`LaBraM` + `INLP` sweep open) | Verified in `main.tex:171,173` and `figF5_stage3_between_five_fms.png`: twin axis labeled `CBraMod ||Col||_2 / Median (± SEM)`, `0.700/2.142` & `0.665/0.469` reconciled, `(3/5 Encoders)` labeled, `"ms"` shortened, below-random `CBraMod (−0.022)` / `LaBraM (−0.066)` discussed, `F5D` dotted line relabeled `"Retrained Train→Test OOF Guardedness"`. **Open:** `conv0` 22.2-Hz single-lobe caveat (`main.tex:171`), negative LEACE `R²` note in `F5D` caption, `INLP` `ridge_alpha` sweep, `LUNA`/`LaBraM` completion. |
| **B-M5** | Title framing & out-of-scope FM regimes | **Verified Resolved** (with nuance) | Title kept per author choice; Abstract (`main.tex:43`) anchored with `+0.031 AUROC` and `~4×` multiplier; dedicated out-of-scope paragraph added at `main.tex:258` covering continuous long-context, clinical pathology, zero-shot multi-dataset/multi-modal transfer, and within-family scaling. |
| **B-M6** | Broken Supplement refs, `EOG` passband, railed-sensor guard, hardcoded stats, `Rec. xDAWN` in `T3` | **Verified Resolved** (zero-re-run fixes ✓) | All off-by-2 refs verified fixed (`main.tex:80,184,188,194,205`: `S3`, `S4`, `S5–S8`). `sub-029 Oz` disclosed (`main.tex:78`). `"passband-matched"` scrubbed. Unshifted `-0.038`/`-0.098` stride penalties quoted in `main.tex:220` & `tab_T5:13`. `Rec. xDAWN` in `T3` & unified `0.1–75 Hz` EOG/guard staged in `TODO_RERUNS.md`. |
| **Minor 1–7** | `MMN` multivariate wording, `DisjBToA` `p=0.115`, CAR polarity phrasing, `Inverse-ICA`, `Table T4` self-ref | **Mostly Resolved** | Verified `main.tex:103,120,246` and `tab_T4:18` fixed. **1 straggler found** (`tab_T4:3`, see below). |

---

## 3. New / Remaining Discrepancies Caught on Disk

1. **`main.log` still has an unresolved-rerun warning (minor build hygiene):** The response letter states *"0 LaTeX errors/warnings"*, but `paper_v2/main.log` actually contains:
   `LaTeX Warning: Label(s) may have changed. Rerun to get cross-references right.`
   (plus routine `!h -> !ht` and float-page notices). One additional `pdflatex` pass clears the rerun warning. No undefined refs or macro collisions remain — great work fixing `\providecommand` and `xr-hyper`!
2. **One leftover `"Inverse-ICA"` straggler (`funnel_revamp/tex/tab_T4_whitebox_and_controls.tex`, line 3):** The caption still says *"and full $N = 40$ closed-loop Inverse-ICA bounds inside Universal-Brain"* (even though Panel B header line 18 was updated to `"Linear Back-Projection Controls"`). Update `"Inverse-ICA"` → `"linear back-projection"`.
3. **Inline caveat missing for `LUNA-Huge` CSD epoch-10 ceiling (`main.tex:156`):** Because the Phase 5 re-run is deferred, `main.tex:156` currently reads *"unfreezing all 52 front-end stem tensors alongside LoRA recovered only partially to `0.583`"* with **no inline disclosure** that `selected_phase2_epoch = 10` hit the `T_max = 10` ceiling while validation AUROC was still rising (`0.549 → 0.582`). Add a brief parenthetical right there (and mirror in `main.tex:246`).
4. **Hardcoded `MMN` Ridge numbers (`main.tex:103`):** `0.625`, `0.620`, and `0.629` are currently typed as literals rather than macros (likely waiting on Phase 5 re-run). Flag them to be macro-wired when Phase 5 lands so they cannot drift from `tab_T2`.
5. **Subtle Abstract vs. Results tension on *MMN* (`main.tex:43`):** The Abstract still groups *"brief passive auditory responses"* under *"lightweight CPU-only classical pipelines match or outperform every pretrained encoder"*, which is technically defensible (`match or outperform` includes the Ridge tie!) — still, adding a brief clause noting *"(tying under heavy-shrinkage Ridge)"* or noting the `≤ 500 ms` next-tone caveat keeps Abstract and Results 100% aligned.
6. **`conv0` Rayleigh single-lobe caveat (`main.tex:171`):** Line 171 still cites *"suppresses DC by `5.4×` and delta by `4.4×`"* as two separate metrics without noting they share a single main lobe below the `22.2 Hz` Rayleigh knot. One short clause fixes this cleanly.
7. **`figF2_stage1b_hardware_montage_timing.png` visual polish (two tiny holdovers):**
   - **Panel A (scalp plot):** `Fp1`/`F3` and `P3`/`PO3`/`PO4` labels still touch slightly; a modest outward radial nudge will make it crisp.
   - **Panel D (legend):** Inspecting the PNG closely, both `"CBraMod"` legend text strings still show a tiny vertical clipping/kerning artifact touching the `"r"` (looks identical to Round 1 — check the vector PDF or font rendering in `05_make_funnel_figures.py`!).
8. **`figF5_stage3_between_five_fms.png` Panel D caption:** Still lacks one phrase explaining why the dotted `Retrained Train→Test OOF Guardedness` line for `Oblique LEACE (Rank 2)` dips slightly below `0` (negative out-of-sample CV $R^2$ when the true signal is nulled — expected, not a plotting bug).
9. **`main.tex:122` (`N2pc` Ridge vs. LogReg):** Explicitly note that the `0.721 → 0.728` stride result comes from the Ridge-probed pipeline (`08`) rather than Table `T2`'s LogReg entry (`0.720`).

---

*End of Round-2 review — Dr. Hubert Banville persona.*
