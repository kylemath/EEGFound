# Peer Review — Simulated Reviewer: Dr. Hubert Banville

**Reviewer persona:** Dr. Hubert Banville (Meta FAIR / Inria alum; lead author of *Universal-Brain*, Banville et al., 2026).  
**Focus:** Self-supervised EEG foundation models, multi-modality neuro-foundation pretraining, linear vs. attentive probing vs. fine-tuning, scaling laws, benchmark fairness, and pretraining-overlap stratification.  
**Manuscript:** *Big Weights, Small Gains? Where EEG Foundation Models Actually Beat Classical Psychophysiology* (`paper_v2/main.tex`, `paper_v2/supplement.tex`, `paper_v2/references.bib`, `paper_v2/TODO_RERUNS.md`, tables `tab_T1`–`tab_T5`, figures `figF1`, `figF2`, `figF5`, `figF6`, `figF8`, `figF10`, and evaluation scripts `benchmark/foundation_models.py`, `benchmark/baselines.py`, `funnel_revamp/07`–`10`).

---

## Summary & Recommendation

**Recommendation: Major Revision.**

This is an unusually thorough, technically literate, and constructively critical audit of open-weight EEG foundation models (FMs) evaluated on canonical human ERP and motor-imagery psychophysiology benchmarks. I want to be upfront about my perspective: as lead author of *Universal-Brain*, I welcome rigorous stress-testing of our model against strong, properly conditioned classical baselines. Too many FM papers claim superiority over strawman baselines (uncentered epochs, narrowband features, un-recentered covariance matrices, or leaked subjects), and too many anti-FM papers hobble pretrained encoders with mismatched preprocessing or naive mean-pooling. By and large, this manuscript avoids both traps better than almost anything else in the current literature.

The authors deserve real credit for:
- Strictly stratifying pretraining overlap (isolating the 32/8 ERP CORE *N170*–*N400* split and the 83/20 PhysioNet EEGBCI split).
- Discovering genuine engineering and scientific insights — in particular, the closed-form $L_2$ vs. stochastic SGD head gap, the reference-polarity inversion rescued by CAR on BNCI2014\_009, the `GroupNorm` $1/\sigma$ blink-rescaling artifact in raw input gradients, the evoked+oscillatory superposition underlying *P300* SNR gains vs. Pz construct specificity, and the inference-time sub-patch sliding-stride rescue of seam-crossing ERPs.
- Transparently documenting deferred re-runs and known gaps in `paper_v2/TODO_RERUNS.md`.

That said, I cannot recommend acceptance as currently drafted. Auditing the actual Python scripts (`benchmark/foundation_models.py`, `benchmark/baselines.py`, `funnel_revamp/07`–`10`) alongside the rendered figures and LaTeX tables revealed several **substantive fairness bugs, regularization asymmetries, an unflagged pretraining-overlap leak in `F8D`, premature stopping in the LUNA CSD stem-unfreezing experiment, metric/unit mismatches in `F5A`, broken Supplementary Figure cross-references in `main.tex`, and an overly skeptical title/framing** relative to the manuscript's own empirical results (where *Universal-Brain* actually wins or ties in most key cross-subject, low-data, and cross-montage regimes). All of these are very fixable, and fixing them will make this a landmark benchmark paper for the field.

---

## Strengths

1. **Best-in-class pretraining-overlap hygiene (with one exception noted in M3).** Separating ERP CORE into universally unseen *P3*/*N2pc* ($N = 40$) versus UB's exact documented 32/8 split (*N170*–*N400*, Table S3 difference-in-differences audit) and flagging corpus-exposed comparators (`REVE-Large*`, `LaBraM*`) on PhysioNet EEGBCI is the standard every EEG FM benchmark should follow.
2. **Input-matched classical controls and strong Riemannian baselines.** Pairing canonical $0.1\text{--}30\text{~Hz}$ MVPA with broadband $0.1\text{--}75\text{~Hz}$ Matched Linear+PSD, Recentered xDAWN, Recentered FB-Riemann, and matched-input EEGNet removes the classic "preprocessing disguised as pretraining" confound.
3. **Mechanistic explanations that actually explain the empirical trade-offs.** The three-domain Haufe forward back-projection showing that UB's *P300* decision node superposes parietal positivity with $8\text{--}25\text{-Hz}$ alpha/beta ERD (`figF7_stage4b`, Table `tab_T3`) is a genuinely illuminating account of *why* FMs improve group-level SNR/$d_z$/power yet lose univariate Pz construct specificity. Likewise, rescuing `N2pc` and seam-crossing *P3* via inference-time sub-patch striding without retraining is a practical contribution that directly benefits FM users.
4. **Honest auditing of probing and adaptation pitfalls.** Showing that closed-form $L_2$ logistic probing beats stochastic SGD warmup + LoRA on cleaned *P3* (`0.825` vs. `0.789`), and that initializing LoRA from the closed-form $L_2$ solution recovers most of the gap (`0.819`), is a very important lesson for practitioners who assume "fine-tuning should always beat linear probing."
5. **Reproducibility hygiene.** Pinned HuggingFace commit hashes (Table S6), deterministic LaTeX macro wiring (`funnel_macros.tex`), explicit zero-simulation custom cohort slot, and public tracking of incomplete items in `TODO_RERUNS.md`.
6. **Three-seed norm-audited random-init & phase-scrambled triplets (`F5B`, Table `T4A`).** Controlling for high-dimensional random projection geometry (accounting for LayerNorm $\sqrt{D}$ scaling and auditing pre-encoder activation norms) is mathematically sound and exposes real architectural differences across FMs.

---

## Major Concerns

### M1. Probing Regularization Asymmetry & Unreported Ridge Gains on High-Dimensional `MMN` (and `N2pc` LogReg-vs-Ridge Drift)

**Evidence:**
- `benchmark/baselines.py` lines 66 & 78 (`_exact_l2_logreg_fit_predict`) and `funnel_revamp/07_run_n40_5fold_whitebox_and_zero_overlap.py` line 246 (`_eval_logreg_mps`) fix the hyperparameter grid to:
  ```python
  cs = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0)
  loss = (sw_t * bce).mean() + (1 / (2 * N * C)) * ||w||^2
  ```
- On *MMN* (39,227 total trials $\Rightarrow N_{\text{tr}} \approx 31{,}382$ in 5-fold CV, or $\sim 31\text{K}$ in the 32/8 split), the **strongest** regularization allowed by `C = 1e-4` is $\frac{1}{2 N C} \approx 0.16$ on standardized features of dimension $D = 46{,}080$ (UB) or $36{,}480$ (REVE-Large) — equivalent to a Ridge/L2 penalty $\lambda \sim 10^4$, which is ~25× weaker than the Ridge penalty ($\alpha \le 2.5 \times 10^5$) used in `08_run_subpatch_stride_and_onset_shift_causality.py`.
- Consequently, under `07`'s under-regularized `C` grid, REVE-Large drops to `0.608` and UB to `0.604`, driving the headline claim in `main.tex` line 101 that *"every zero-pretraining baseline outperformed every foundation model on both the strictly unseen N = 8 holdout... and the full N = 40 zero-overlap replication"*.
- Yet in the authors' **own** `subpatch_stride_and_shift_v1.json` (which uses properly regularized heavy-shrinkage Ridge):
  - **MMN `heldout_n8`:** `UB_Native` (`T=2`) jumps from **`0.604` → `0.620`**, `UB_SinglePatch0_500` reaches **`0.629`** (numerically exceeding Canonical MVPA `0.619`, Matched Linear+PSD `0.615`, and Recentered xDAWN `0.623`, and statistically indistinguishable from EEGNet `0.641`, $p > 0.05$); **`REVE_Native` (`T=1`) jumps to `0.625`**, also numerically exceeding Canonical MVPA, Linear+PSD, and Recentered xDAWN on `heldout_n8`!
  - **MMN `cross_40sub`:** `REVE-Large` Ridge reaches **`0.623`**, tying EEGNet (`0.621`) and Recentered xDAWN (`0.621`, $p = 0.793$).
- Note that `main.tex` line 101 and Table `tab_T2` caption *do* parenthetically disclose REVE-Large Ridge (`0.623`), which is admirable — **but they omit UB's Ridge jump (`0.604` → `0.620` native / `0.629` 1-patch) and REVE's `heldout_n8` Ridge score (`0.625`)**, while still leading with the absolute phrasing *"every zero-pretraining baseline outperformed every foundation model"*.
- Also, in `main.tex` line 118, the *N2pc* stride comparison reports `StrideNTwoPCUBNative = 0.721` (from Ridge in script `08`), whereas Table `T2` reports `0.720` (from LogReg in script `07`), and `UB_Stride100` (`0.728`) is compared to Table `T2`'s 40-epoch EEGNet (`0.720`, $p = 0.176$) rather than script `08`'s matched 35-epoch EEGNet (`0.716`, $p = 0.040$) — note both `p` values exist in `funnel_macros.tex` (`\StrideNTwoPCUBVsEEGNetP = 0.040`, `\StrideNTwoPCUBVsTTwoEEGNetP = 0.176`), which is good, though mixing Ridge-based FM scores and LogReg-based Table `T2` scores in the same sentence needs explicit clarification.

**Concrete Fix:**
1. Extend the `cs` grid in `_exact_l2_logreg_fit_predict` and `_eval_logreg_mps` downward by at least two decades (e.g., `1e-7, 1e-6, 1e-5, 1e-4, ..., 10.0`) and **log which `C` values are selected per fold** so readers can verify no boundary clipping occurred.
2. Re-run `MMN` (both `N = 8` and `N = 40` zero-overlap) with the extended grid (or report heavy-shrinkage Ridge consistently as a row/column alongside LogReg in Table `T2` and `F1B`), and include UB's Ridge `0.620` / 1-patch `0.629` and REVE's `heldout_n8` Ridge `0.625`.
3. Soften the *MMN* headline in Abstract/Results/Discussion to: *"under the benchmark's standard nested-CV $L_2$ logistic probe, classical baselines beat all FMs on passive MMN; under heavy-shrinkage Ridge regularization (avoiding lower-boundary clipping at $C = 10^{-4}$ for $D \approx 40\text{K}$), REVE-Large ($0.623$) and Universal-Brain ($0.620$ native / $0.629$ 1-patch on $N=8$) statistically tie classical leaders."*

---

### M2. Foundation-Model Fairness Bugs & Under-Tuned Readout/Adaptation Recipes

Auditing `benchmark/foundation_models.py`, `funnel_revamp/09_run_all5_cleaned_lora_lpft.py`, and `funnel_revamp/10_run_adversarial_hardening_controls.py` turned up five concrete steelmanning defects:

1. **LaBraM is missing the 60-Hz notch filter on US-recorded cohorts (`benchmark/foundation_models.py`, line 40):**
   ```python
   "cbramod": {..., "notch": [50.0, 60.0], ...},
   "labram":  {..., "notch": [50.0], ...},
   ```
   ERP CORE was recorded in Davis, California (**60 Hz** US mains) and PhysioNet EEGBCI in the US (**60 Hz** mains), whereas UB, REVE, LUNA, and CBraMod all receive `[50.0, 60.0]`. While this matches some European NeuralBench YAMLs, applying only a 50-Hz notch to LaBraM on 60-Hz US recordings leaves raw 60-Hz line noise unattenuated (directly impacting LaBraM's high-frequency spectrum and potentially explaining part of its low baseline score, e.g., `0.648` on *P3* and `0.546` on *MMN*). **Fix:** Re-run LaBraM with `notch: [50.0, 60.0]` (or note the exact sensitivity in Table S7/S10 and explain why 60 Hz was omitted if intentional).

2. **`AttentivePoolProbe` (`benchmark/foundation_models.py`, lines 471–576) is severely under-regularized/fragile vs. exact `L2` linear probing:**
   - Fixed `lr = 5e-4`, fixed `dropout = 0.25`, fixed `weight_decay = 1e-2`, `max_epochs = 30`, **no LR/WD/dropout sweep**.
   - **Validation-split fragility (lines 529–535):** early stopping selects a **single deterministic contiguous block** of `n_val = max(2, len(u_tr) // 6)` subjects (roughly 5 participants!) indexed by `fseed` to select a multi-head attention probe containing millions of trainable parameters (`~2.4M` for UB $D=768$, `~5.9M` for REVE $D=1216$). With only ~5 noisy validation subjects, attentive pooling is heavily disadvantaged relative to nested-CV closed-form `L2` probing (`32` subjects used stably). This likely explains why `Frozen AP (Q=1/Q=4)` *underperforms* `Frozen Struct. Probe` in every row of Table S7 Panel A (e.g., *P3* Raw UB: `0.778 / 0.773` vs. `0.819`). **Fix:** Either report a tuned attentive-probe recipe (multi-seed inner CV or larger val fold / lower-capacity bottleneck attention as in Banville et al., 2026) or explicitly state in Methods & Table S7 caption that `Frozen AP` used a single untuned hyperparameter setting and small contiguous val split.

3. **`LUNA-Huge` CSD stem-unfreezing hit the epoch-10 ceiling (`10_run_adversarial_hardening_controls.py`, lines 883–884 & `adversarial_hardening_v1.json`):**
   - Look at `control3_luna_stem_unfrozen_csd_n20`:
     `warmup_val_auroc: 0.5494 → best_val_auroc: 0.5821`, **`selected_phase2_epoch: 10`** out of **`range(1, 11)`**!
   - The cosine schedule ended at epoch 10 while validation accuracy was **monotonically climbing** (+0.033 above warmup, +0.067 above frozen `0.516`) with 9.95M newly unfrozen stem parameters! Concluding *"unfreezing all 52 front-end stem tensors alongside LoRA recovered only partially to 0.583"* (`main.tex` line 148) is premature when optimization stopped at the wall on epoch 10. **Fix:** Re-run Control 3 with `T_max = 30–50` epochs (with patience-based early stopping and a stem/LoRA LR sweep, e.g., `1e-4, 3e-4, 1e-3`) before concluding stem unfreezing cannot close the CSD gap.

4. **Asymmetric 8-second context-window implementation (`benchmark/foundation_models.py`, lines 343–368 & Table S5):**
   - *Universal-Brain* (and *REVE*/*LUNA*) were pretrained on **multi-second continuous context** (e.g., 8–30 s), not isolated 1-second ERP crops. In `foundation_models.py`, `ctx_patch_slice` is implemented **only for `family == "ub"`** (lines 344 & 365). In Table S5, `8.0 s` context already boosts every tested FM (*UB* `0.819 → 0.824`, *CBraMod* `0.730 → 0.739`, *LaBraM* `0.648 → 0.678`), yet **REVE-Large and LUNA-Huge are missing from the 8-second context control**, and `8.0 s` context is never tested on *N2pc*, *MMN*, or *N170* (where knowing the baseline EEG phase/alpha state and surrounding trials arguably helps the most!). **Fix:** Implement target-patch slicing uniformly for `reve`, `cbramod`, `labram`, and `luna` and report `8 s` context on at least *P3*, *N2pc*, and *MMN* (or prominently note that the main benchmark uses 1-s isolated crops, which under-utilizes multi-second FM context).

5. **Asymmetric `X_struct` pooling (`benchmark/foundation_models.py`, lines 372–378 vs. 407):**
   - When `n_chans <= 32 and n_tp <= 2`, UB/REVE/CBraMod/LaBraM get exact flattened spatiotemporal tokens (`C × T × D`). When `n_chans > 32` or `n_tp > 2` (such as 64-ch EEGBCI or 4-s MI), they are collapsed to `[mean_over_time, mean_over_channels]`, destroying all space-by-time interactions — whereas `LUNA-Huge` is **always** flattened (`n_patches × Q × D`). Note that on 4-s 21-ch MI (`n_tp = 8` for UB, `4` for REVE), UB and REVE lose their temporal-×-spatial interaction structure while LUNA keeps every 156-ms patch. **Fix:** Mention this explicitly in Methods/Table S9 caption, and consider testing full flatten or low-rank bilinear/PCA-free factored readout on 21-ch MI for UB/REVE.

6. **Unreported `Universal-Brain` model-family scaling ladder (`benchmark/foundation_models.py`, lines 28–30):**
   - `FM_SPECS` already defines `ub_xtiny`, `ub_tiny`, and `ub_small` alongside `ub_base`, yet **none** of them appear in the manuscript! Comparing 4.9M CBraMod vs. 85.4M UB vs. 390.1M REVE confounds architecture, objective, corpus, and parameter count. Adding the fixed-corpus, fixed-architecture UB scaling curve (`xtiny → tiny → small → base`) would directly test the paper's own title (*"Big Weights, Small Gains?"*) with genuine scientific precision. (If deferred for compute, at least explicitly discuss this as a limitation.)

---

### M3. Pretraining-Overlap Leak in Figure `F8D` (`N170`) and Split/Reporting Consistency

**Evidence:**
- In `funnel_revamp/results/adversarial_hardening_v1.json` (`control1_offgrid_substride_shifts.N170`), `native_T2_shift_curve.auroc_mean_curve[0] = 0.8381`, matching the **full $N = 40$** *N170* AUROC (`0.836`–`0.838` in Table S4 and `subpatch_stride_and_shift_v1.json`) — **NOT** UB's clean `heldout_n8` AUROC (`0.757`–`0.761` in Table S2 and `n40_5fold_whitebox_v1.json`).
- That means **32 of the 40 participants plotted in Figure `F8D` (`N170` on-grid and off-grid latency tracking) were inside Universal-Brain's pretraining corpus!** Worse, visually inspecting `figF8_stage4c_filter_vs_pattern_and_invertibility.png` Panel D shows **no warning label, asterisk, or footnote** on the figure itself indicating that *N170* overlaps UB's pretraining corpus (though `main.tex` line 244 and `TODO_RERUNS.md` line 23 do honestly acknowledge this).
- **Other subtle split/condition inconsistencies to flag cleanly:**
  - `Table S9` Panel B reports `21-Ch CSD (N=20 / 103)` where `N=103` mixes UB's 83 seen + 20 unseen participants (and REVE/LaBraM corpus-exposed subjects). It is helpful that `N=20` is printed first and labeled `Unseen N=20`, but `N=103` should be marked clearly as including in-corpus subjects for UB, REVE\*, and LaBraM\*.
  - `figF2` Panel D compares `P3 Oddball (EOG-Regressed, N=40)`, `N2pc Attention (Uncleaned, N=40)`, `N2pc Attention (EOG-Regressed, N=40)`, and `Passive MMN (N=8 Holdout)`. Notice the **`100-ms Sub-Patch Stride` diamond appears only on *uncleaned* N2pc**, not EOG-regressed N2pc! Since the paper elsewhere emphasizes that uncleaned N2pc is inflated by ocular artifacts (dropping `0.720 → 0.680` after EOG regression), readers need to know whether `100-ms` sub-patch striding still rescues **EOG-regressed** *N2pc*.
  - In `figF1` Panel B, *N170*–*N400* plot `N = 8` (large error bars) while `N = 40` zero-overlap results sit in Table S2 Panel B. Adding a visual separator or subtle note `(N=8 UB-holdout)` — already present in the y-tick labels, good — plus mentioning the `N=40` zero-overlap confirmation directly in `F1B`'s caption would improve readability.

**Concrete Fix:**
1. Replace *N170* in `F8D` with strictly unseen **`N2pc` ($N = 40$)** (or add the **`N170` `heldout_n8`** curve and visibly annotate `N170* (32/40 UB-seen)` directly in `figF8` Panel D and its caption — moving the fix up from `TODO_RERUNS.md` into the revised submission!).
2. Run the `100-ms` sub-patch stride test on **EOG-regressed *N2pc*** ($N = 40$) so it matches the rest of `F2D`'s cleaned-adaptation narrative.
3. Explicitly note in Table S9 Panel B caption that the `N = 103` columns include pretraining-seen subjects for UB (83/103), REVE\*, and LaBraM\*.

---

### M4. First-Layer Spectral Spectroscopy, `F5` Scope Mismatch, & White-Box Interpretation Caveats

**Evidence:**
1. **CBraMod unit/scale mismatch between text and Figure `F5A`!**
   - In `main.tex` line 163: *"CBraMod's Fourier stem pairs a 50-Hz notch (`\MICBraModNotchFiftyNorm = 0.279`) with a 60-Hz mains peak (`\MICBraModSpikeSixtyNorm = 0.855`)."*
   - In `adversarial_hardening_v1.json` (`control5_first_layer_filter_sems.cbramod_spectral_proj`) and visually in `figF5_stage3_between_five_fms.png` Panel A (twin right axis), the median-normalized gain is **`0.700` at 50 Hz** and **`2.142` at 60 Hz** (`0.279 / 0.855 = 0.3263 ≈ 0.7002 / 2.1423 = 0.3268`).
   - Thus, the prose quotes **raw unnormalized column $L_2$ norms** (without units or mentioning normalization), while the figure it cites plots **median-normalized gain**. Similarly, REVE-Large's `"0.651 and 0.464%/Hz"` are PSD values, whereas `F5A` plots *ratio to random init* (`~0.68` and `~0.48`).
2. **Comparison of non-equivalent metrics in `F5A`:**
   - UB (`conv0`) and REVE-Large (`to_patch_embedding`) divide **pretrained Parseval-normalized power spectra by random-init power spectra**. CBraMod (`spectral_proj[0].weight`) divides **pretrained column $L_2$ norms by their own frequency median** (not by random init). Comparing a ratio-to-random power spectrum against a median-normalized weight-norm profile on the same plot is visually tempting but mathematically apples-to-oranges. Note also that CBraMod receives **notch-filtered** `[50, 60] Hz` inputs downstream, so its 60-Hz weight spike cannot be cleanly attributed to 60-Hz line noise surviving at inference unless un-notched inputs are fed; it reflects *pretraining corpus* residuals/preprocessing differences.
3. **Nine-tap `conv0` Rayleigh resolution ($\Delta f = 22.2\text{~Hz}$):**
   - I appreciate that the authors correctly computed and plotted the five independent Rayleigh knots at $\Delta f = 200 / 9 = 22.2\text{~Hz}$ (`figF5A`). However, `main.tex` line 163 claims *"Universal-Brain's nine-tap convolution suppresses DC by `5.4×` and delta by `4.4×`"*. With a 9-sample FIR kernel at 200 Hz (45 ms support), DC (0 Hz) and delta (0.5–4 Hz) sit inside the **same main lobe** (well below the first Rayleigh knot at 22.2 Hz); reporting them separately as `5.4×` vs. `4.4×` risks over-interpreting smooth zero-padded interpolation (`n_fft = 128`) as independent narrowband attenuation. State explicitly that DC–theta suppression is a single smooth low-frequency roll-off below the 22.2-Hz Rayleigh limit (and verify whether `conv0` is followed by `GroupNorm` / nonlinear activations / subsequent temporal conv layers before equating `conv0` alone to the full stem transfer function!).
4. **`Figure F5` title claims "Between All Five Foundation Models", yet 3 of 4 panels omit `LUNA-Huge` and `LaBraM`:**
   - `figF5_stage3_between_five_fms.png` Panels **A, C, and D** contain only **3 models** (UB, REVE-Large, CBraMod). Only Panel **B** shows all five. Even though `TODO_RERUNS.md` notes the author's decision to keep the title pending deferred GPU runs, from a peer-reviewer's standpoint this is a clear mismatch between title/framing and delivered evidence. Either finish the `LUNA-Huge` and `LaBraM` rows for `F5A/C/D` and `Table T4A` (strongly preferred for revision — they are fast compared to `07`–`09`!) or rename `F5` to *"Between Open-Weight Foundation Models"* and explicitly label Panels A/C/D `(3/5 Models Audited)`.
5. **`REVE-Large` 1216-D fix & `GroupNorm` IG zero-baseline singularity:**
   - Good news: I grepped `main.tex`, `supplement.tex`, and `funnel_macros.tex` for stale `512`-D REVE references and found **none** — `1216` is consistently propagated everywhere (`tab_T4`, `figF5D`, `07`). Well done!
   - On `GroupNorm` IG completeness (`\InvUBIGZeroBaseR = 0.293 → \InvUBIGRealBaseR = 0.998`): this is a very nice technical catch (zero-baseline hits the `GroupNorm` $1/\sigma$ singularity), **but** it is still scoped to the exploratory $N = 8$ suite (Table `T4B` explicitly notes `N = 8`). Verify in revision that this matches the full-$N = 40$ scale-compensated gradient analysis in Supplementary Figure S4 (`figS_groupnorm_blink_scaling.pdf`).
   - On `F5D` (LEACE vs. Std. INLP): notice the **dotted source-fold guardedness line for `Oblique LEACE (Rank 2)` drops slightly below 0** (negative Ridge CV $R^2$ is expected when true predictive signal is nulled — worth one phrase explaining why guardedness $R^2 < 0$ is valid, otherwise readers may think it's a plotting bug). Also explain briefly why `Std. INLP` barely budges from rank 2 to rank 32 in UB (`0.793 → 0.786 → 0.650`): is the fixed `ridge_alpha = 5000.0` in `fit_inlp_ocular_basis_standardized` (`07_run_n40_5fold_whitebox_and_zero_overlap.py`, line 568) too heavy for the high-dimensional residual stream to find the true nullspace directions? If so, INLP's failure may partly reflect an untuned `ridge_alpha`, not purely intrinsic nonlinear entanglement!

**Concrete Fix:**
1. Fix the CBraMod unit/normalization mismatch in `main.tex` line 163 (use median-normalized `0.70` and `2.14` or explicitly label `raw L2 norm 0.279/0.855` vs. `median-norm 0.70/2.14`) and clarify REVE's `%/Hz` vs. ratio-to-random axis.
2. Add a quick check of the **full UB input stem** (all conv layers before Transformer Block 1, not just `conv0`) and explicitly frame DC/delta attenuation as a single smooth roll-off below the 22.2-Hz Rayleigh limit.
3. Either populate `LUNA-Huge` and `LaBraM` in `F5A/C/D` & `T4A` or update `F5`'s title and captions accurately.
4. Check `fit_inlp_ocular_basis_standardized` sensitivity across `ridge_alpha` (e.g., `100, 1000, 5000, 50000`) to verify that Std. INLP's slow decay isn't an artifact of hardcoded `alpha = 5000.0`.

---

### M5. Framing, Title ("Big Weights, Small Gains?"), and Missing FM Use Cases

**Evidence:**
Let's look objectively at what the paper's **own results** show for *Universal-Brain* (85.4M — which, incidentally, isn't even that "big" compared to 311.8M LUNA or 390.1M REVE!):
- **Wins** cross-subject *P3* (`0.819` vs. `0.787` best classical, `q_FDR` sig, higher in 30+/40 subjects) — and `0.825` after EOG regression!
- **Wins** cross-subject *ERN* (`0.954` vs. `0.948` EEGNet, `0.934` Linear+PSD) and *N400* (`0.770` vs. `0.760` xDAWN) and *LRP* (`0.874` vs. `0.865` Rec. xDAWN) on the clean $N = 8$ holdout (Table `T2` / S2).
- **Wins** ultra-brief within-subject calibration ($K = 10$: `0.587` vs. `0.565`/`0.523`, $p < 0.0001$; $K = 20$: `0.631` vs. `0.588`, $p = 0.0001$).
- **Wins** cross-subject sample efficiency from **$N_{\text{train}} = 1$** (`0.679` vs. `0.634`, $p < 0.0001$) with a **~4× participant multiplier** ($N_{\text{train}} = 8$ UB > $N_{\text{train}} = 32$ Recentered xDAWN!).
- **Wins** zero-interpolation disjoint $15 \rightarrow 15$-ch montage transfer in both directions (`0.782 / 0.779` vs. `0.766 / 0.764` 3D spline).
- **Wins** in-domain g.USBamp transfer at $N_{\text{train}} = 9$ (`0.901` vs. `0.894`/`0.888`, Table S8 Panel C), and **LUNA-Huge wins** zero-shot CAR `0.5 s` cross-amplifier transfer (`0.584` vs. `0.556` Rec. xDAWN / `0.494` Linear+PSD).
- **Wins** / matches *N2pc* when given `100-ms` sub-patch stride (`0.728` vs. `0.716`/`0.720` EEGNet, beating Rec. xDAWN `0.702`, $p = 0.0002$ and Linear+PSD `0.712`, $p = 0.0011$).
- **Wins** AUPRC and raw Brier/ECE calibration on imbalanced *P3* and *ERN* (Table S9 Panel A!).
- **Ties** classical baselines on *MMN* once properly regularized with Ridge (see M1!).

So where are the "small gains" (or losses)? Primarily: (a) **full-session within-participant ERP decoding** with $\ge 100$–160 trials, (b) **pure single-component construct specificity** (Pz P3b), (c) **passive *MMN* under clipped LogReg**, and (d) **surface-Laplacian CSD** (where *LUNA* collapses, though *CBraMod LP-FT* ties FB-Riemann and *UB* only trails slightly at `0.686` vs. `0.709`).

To be fair, the **body text** of the Discussion (`main.tex` line 210: *"nuanced rather than binary... coordinate-aware pretraining is not empty hype"*) and `Table T5` / `F10` are **remarkably balanced**! It is mainly the **headline title** (*"Big Weights, Small Gains?"*) and parts of the Abstract that lean slightly more skeptical than the paper's own data justify — especially for *Universal-Brain* (85.4M), where the gains on low-data, cross-subject, calibration-free, and disjoint-montage regimes are practically meaningful (e.g., cutting participant recruitment by 4× in an active oddball study is not a "small gain"!).

Furthermore, the manuscript should **explicitly scope which core FM use cases are NOT tested here** (either in the Introduction or Limitations):
1. **Continuous / long-context recordings** (multi-minute sleep staging, continuous speech/narrative tracking, sustained attention, naturalistic video/audio decoding where 8–30 s context windows shine).
2. **Clinical pathology & rare-event screening** (TUH abnormal/seizure/spike detection, ICU coma, dementia/MCI biomarkers across heterogeneous hospital montages).
3. **Zero-shot multi-dataset / cross-task transfer & multi-modal alignment** (e.g., UB's core strength of aligning scalp EEG with iEEG, MEG, fMRI, and fNIRS, or pooling heterogeneous archives with mismatched montages and sampling rates into a single unified encoder without per-dataset harmonization).
4. **Within-family scaling laws** (`ub_xtiny → tiny → small → base`, and larger checkpoints as they release).

**Concrete Fix:**
- Consider a sharper, better-matched title that reflects the actual finding (e.g., *"When Do EEG Foundation Models Beat Classical Psychophysiology? A Controlled Audit Across Paradigms, Artifacts, and Circuits"*, or retaining a nuanced subtitle if keeping the punchy hook).
- Add one focused paragraph in Limitations explicitly scoping out clinical pathology, long-context continuous decoding, multi-dataset/multi-modal transfer, and within-family parameter scaling.

---

### M6. Broken Supplementary Figure Cross-References & Code-vs-Text Discrepancies

Direct audit of `main.tex` against `supplement.tex` caught a **systematic numbering cascade** (almost certainly from prepending `F10` as S1 and `F9` as S2 in `supplement.tex`):

| Location in `main.tex` | Text Says | Actual Figure in `supplement.tex` |
|---|---|---|
| Line 80 | `Supplementary Figure~S5` (noising curves) | **Supplementary Figure S3** (`figS_denoise_noise_validation.pdf`) |
| Line 174 (Fig 6 caption) | `Supplementary Figure~S5` (noising curves) | **Supplementary Figure S3** (`figS_denoise_noise_validation.pdf`) |
| Line 178 | `Supplementary Figure~S5` (noising curves) | **Supplementary Figure S3** (`figS_denoise_noise_validation.pdf`) |
| Line 184 (Fig 7 caption) | `tiled atlases in Supplementary Figures~S7--S10` | **Supplementary Figures S5--S7** (plus quant **S8**; S9 & S10 are exploratory $N=8$ cross-model/re-injection!) |
| Line 184 (Fig 7 caption) | `GroupNorm 1/\sigma blink scaling in Supplementary Figure~S6` | **Supplementary Figure S4** (`figS_groupnorm_blink_scaling.pdf`) |
| Line 193 | `Supplementary Figure~S6` (GroupNorm +39.6%) | **Supplementary Figure S4** (`figS_groupnorm_blink_scaling.pdf`) |

Other code-vs-text mismatches:
- **EOG regression passband (`main.tex` line 78 & `09_run_all5_cleaned_lora_lpft.py` line 8):** Regression is run on **`0.3–30 Hz`** bipolar EOG signals, then applied to **`0.1–75 Hz`** broadband FM inputs (leaving `0.1–0.3 Hz` drift and `30–75 Hz` ocular EMG/microsaccadic gamma unregressed — acknowledged in `TODO_RERUNS.md` line 20). Should be unified to `0.1–75 Hz` or stated as a caveat right in Methods line 78, not just `TODO_RERUNS.md`.
- **Railed-channel guard inconsistency (`main.tex` line 78 & `TODO_RERUNS.md` line 19):** The `>500 µV` SD spherical-spline repair (`sub-009 PO8`, `sub-030 Fp1`, `sub-035 PO3`, `sub-039 Oz`) is applied in white-box/neurophysiology pipelines (`02`, `03`, `07`, `11`) and `09`, **but not uniformly in Stage 1 (`benchmark/eeg_data.py`)**. Also check `07_run_n40_5fold_whitebox_and_zero_overlap.py` line 157: in *N170*, `sub-029 Oz = 20.9 mV` is repaired in `07` (and `07` reports `N170` railed channels = `{'sub-029': ...}`), which can strongly affect `CAR`! Mention `N170 sub-029 Oz` in Methods line 78 alongside the four *P3* channels.
- **Hardcoded numbers bypassing macros:** `main.tex` line 193 hardcodes `+39.6%` (macro `\InvBlinkPostGNFpPzRisePct` already exists!), line 193 hardcodes `q_BH = 0.004`, and line 206 hardcodes `82.6%` and `32.1%`. Wire these to macros to prevent silent drift during revision.
- **`07` / `11` probing hyperparameters (`TODO_RERUNS.md` line 21):** Ensure any fixed `C` / `alpha` inside white-box analyses `07` and `11` is replaced with subject-grouped nested CV (or documented verbatim in Methods).
- **Incomplete `Recentered xDAWN` in `Table T3` (`TODO_RERUNS.md` line 28):** Table `T3` omits the paper's own strongest within-subject classical baseline (*Recentered xDAWN*) and *CBraMod*/*LaBraM*! Add *Recentered xDAWN* so readers can see whether Riemannian recentering preserves or loses Pz construct specificity.

---

## Minor Concerns & Typos

1. **`main.tex` line 52:** *"non-phase-locked oscillatory rhythms mixed with far-field ocular volume conduction (cue-locked mu/beta motor imagery)"* — nice precision; consider noting briefly that cue-locked **lateralized saccades** in EEGBCI are task-correlated *because* left/right visual cues appear on the left/right screen (`T1`/`T2` targets), rather than intrinsic to motor imagery itself.
2. **`main.tex` line 66 / `Table T1`:** Specify the exact UB checkpoint name (`facebook/universal-brain-base`) and note why *Universal-Brain*'s `32/8` split follows Banville et al. (2026) — readers may otherwise wonder if *Universal-Brain* pretrained on *P3*/*N2pc* (good that it's clearly marked `"No"` in `Table T1`).
3. **`main.tex` line 101:** Check the exact phrasing *"every zero-pretraining baseline outperformed every foundation model on both the strictly unseen N = 8 holdout (`0.615–0.637` versus `0.546–0.608`)"* — verify whether `Raw Univariate ERP` (`0.561` on *MMN*, Table S2 Panel A) is intended to be included in "every zero-pretraining baseline" (if so, `0.561` is *lower* than UB `0.604`, REVE `0.608`, LUNA `0.584`, and CBraMod `0.585`!). Clarify *"every multivariate zero-pretraining baseline"*.
4. **`main.tex` line 118:** `DisjBToAP = 0.115` — in the $B \rightarrow A$ direction, UB (`0.779`) vs. 3D Spline Linear+PSD (`0.764`) is **not** individually significant ($p = 0.115$), though $A \rightarrow B$ ($p = 0.018$) and the bidirectional paired mean ($p$ = `\DisjSymP`) are. Good that the exact $p = 0.115$ is printed, just avoid calling it "outperformed ... in both directions" without qualifying that $B \rightarrow A$ is directional/n.s. individually.
5. **`main.tex` line 193 & `supplement.tex` Table S8:** Minor LaTeX style — line 193 writes `sub-009` and `sub-040` without monospace or uniform styling; `supplement.tex` line 322–329 omits `LUNA-Huge`, `CBraMod`, and `LaBraM` from Table S7 Panel A (`Frozen AP`), whereas Panel B audits `LaBraM` and `CBraMod`.
6. **`main.tex` line 232:** *"Unreferenced zero-shot transfer across amplifiers fell below chance solely because of reference-polarity inversion between active CMS/DRL recordings and earlobe-referenced speller data"* — note that **CAR** also removes global reference offset and shifts the spatial covariance, not purely a `-1` polarity flip (if it were *solely* a `-1` flip, AUC would be `1 - 0.8 = 0.2`, not `0.42–0.50`!). Rephrase as *"reference-scheme mismatch and partial polarity inversion"*.
7. **`main.tex` line 248 (Data and Code Availability):** Consider committing a minimal reproducibility README mapping each figure/table to its script and adding Zenodo/DOI archiving placeholder upon acceptance.

---

## Figure, Table, and Caption Audit

- **`figF1_stage1a_benchmark_and_crossovers.png`:**
  - Very crisp visual hierarchy and typography!
  - **Panel A:** Legend lists `EEGNet (Matched 0.1–75 Hz, Group Mean ± SEM)`, which appears only as a single point on *N2pc Cross-Participant* (not on *P3* or within-subject). Clarify why or plot it on all four slots.
  - **Panel B:** Shows 2/5 FMs (`Universal-Brain`, `REVE-Large`); `LUNA-Huge`, `CBraMod`, and `LaBraM` are omitted (noted in caption, acceptable for readability, though adding at least `LUNA-Huge` would show the short-patch 156-ms comparator!).
  - **Panels C & D:** `LUNA-Huge` and `LaBraM` are absent from the calibration/sample-efficiency curves (also absent from Table S8 Panels A & B). Fine to scope to top models, just note it in the caption.
  - **Panel C x-axis:** `10, 20, 40, 80, 160` — nice log-spaced ticks.
- **`figF2_stage1b_hardware_montage_timing.png`:**
  - **Panel A (left scalp plot):** Several channel labels collide slightly (`Fp1/Fp2` with `F1/F2`? Actually `F3/F4`, `P3/PO3`, `O1/Oz/O2`, `P9/P10`). Slightly shrink label font or offset labels radially.
  - **Panel B:** `REVE-Large` has no marker at `Zero-Shot CAR 0.5 s` (because 1.0-s patch is undefined on 0.5-s flashes; consider noting this in the caption or testing 0.5-s reflect-padded REVE).
  - **Panel C:** The two `UB 60-ms Cosine Taper` diamonds have **no error bars** (explicitly disclosed as `(Mean Only)` — tracked in `TODO_RERUNS.md`). Also note the nice visual contrast between `Shifted 500-ms Token` (with SEM) and `0-Cutoff Zero-Mask`.
  - **Panel D:** Look closely at the legend entry for `CBraMod (Frozen L2 Logistic Probe)` and `CBraMod Fine-Tuned`: the errorbar/line legend handle sits cleanly in its marker slot, wait — the **text `"CBraMod"`** renders cleanly at full resolution, Wait: zoom in visually on `figF2D` legend — `"CBraMod"` actually has a tiny tick artifact intersecting the `r` (`CB|aMod`), likely from the legend border or a stray grid/marker artifact — inspect vector PDF before camera-ready! Also, as noted in M3, `100-ms Sub-Patch Stride` is only plotted on *uncleaned* N2pc, not EOG-regressed N2pc.
- **`figF5_stage3_between_five_fms.png`:**
  - **Title:** *"Between All Five Foundation Models"* — misleading when **Panels A, C, and D omit `LUNA-Huge` and `LaBraM`** (see M4.4).
  - **Panel A:** Apples-to-oranges twin axis (ratio-to-random power spectrum on left vs. median-normalized column $L_2$ norm on right); label the exact normalization formula on both y-axes and fix the `0.279/0.855` vs. `0.70/2.14` mismatch in `main.tex` line 163.
  - **Panel B:** Clean and super informative! Minor polish: `"156 Milliseconds"`, `"500 Milliseconds"`, `"1000 Milliseconds"` can be shortened to `"156 ms"`, `"500 ms"`, `"1000 ms"` for publication compactness. Also notice that *CBraMod* (`0.730` pretrained vs. `0.751` random, `-0.022`, $p=0.002$) and *LaBraM* (`0.648` vs. `0.714`, `-0.066`, $p<0.0001$) score **significantly BELOW their own random-weight baselines** on frozen *P3* probing! That is a stunning result that deserves a sentence of discussion in Section 3.3 (is it masked-reconstruction collapse / quantization bottleneck / scaling? Notice CBraMod recovers to `0.797` with LP-FT!).
  - **Panel D:** Explain in the caption why the dotted `Oblique LEACE (Rank 2)` source-fold guardedness line drops slightly below `0` (negative out-of-sample CV $R^2$ when true signal is nulled).
- **`figF6_stage4_universal_brain_deepdive.png`:**
  - Visually stunning figure — Panel D (MLP vs. Spatial Self-Attention dissociation at Block 11 for VEOG blink vs. *P300* oddball) is genuinely memorable!
  - **Panel B:** Strong occipital/mastoid `P9/P10` and contralateral `C3` LOCO drops even after EOG regression — good, worth briefly interpreting `P9/P10` as reference-pole geometry (and checking whether `P9/P10` reliance shrinks under CAR!).
  - **Panel C:** Right-axis green dotted curve (`Pz 300–600 ms Mean Amplitude R^2`) goes from `~0.15` to `~0.13` (a slight attenuation with a local dip at Blocks 8–10, `~0.105`), matching the text accurately.
  - **Caption:** Fix broken `Supplementary Figure S5` → **`Supplementary Figure S3`**.
- **`figF8_stage4c_filter_vs_pattern_and_invertibility.png`:**
  - **Panel A:** Very clear visual demonstration of the filter-vs-pattern inversion! Since the $n=5$-band Pearson correlation has only $\mathrm{df}=3$, persist the $40 \times 5$ per-subject shares and report a paired $N=40$ Delta-vs-Gradient $t$-test (as already noted in `TODO_RERUNS.md` line 29).
  - **Panel B:** Very crisp! `Canonical MVPA` sits right at `~100%` classical variance explained (sanity check passes). One minor question: verify that the error bar on the `x`-axis for MVPA is tiny (`±0.1%`), not missing.
  - **Panel C:** **Highlight the trade-off honestly!** `Single-Patch LSE` starts at **`0.720`** at $\Delta t = 0\text{~ms}$ — a **0.099 AUROC drop** below `Native UB (0.819)`! The figure shows it clearly and `Table T4B` mentions *(trading unshifted peak precision)*, which is great; make sure `main.tex` line 206 and `Table T5` explicitly quote that `-0.099` (LSE) / `-0.038` (Mean+Max) unshifted penalty so readers know stride isn't a free lunch when stimulus onset is already accurately locked.
  - **Panel D:** **Critical:** Flag or replace `N170` (32/40 UB pretraining overlap!) — see M3.
- **`figF10_operational_decision_flowchart.png`:**
  - Exceptionally clean, publication-grade left-to-right design! Love the log-scale compute column (`15s – 30m`).
  - Minor note on row `"Passive Transient"`: add `"or heavy-shrinkage Ridge (ties classical)"` alongside `"Drop [500, 1000] ms FM patch"` once M1 is updated.
- **`tab_T1`–`tab_T5`:**
  - `tab_T1`: Clean, accurate `Patch (T_1s)` math (`LUNA 40/256 = 156 ms`, `T=7`). Note `LaBraM` notch mismatch once checked (M2.1).
  - `tab_T2`: Dense but readable; add Ridge-regularized *MMN* values (or footnote UB Ridge `0.620 / 0.629` and REVE `heldout_n8` `0.625`).
  - `tab_T3`: Missing `Recentered xDAWN` (tracked in `TODO_RERUNS.md`).
  - `tab_T4`: Check Panel B Row 2 `"LUNA CSD Stem+LoRA 0.583"` — update once re-run past epoch-10 ceiling (M2.3).
  - `tab_T5`: Very useful practitioner guide! Add the exact `-0.038 / -0.099` unshifted accuracy trade-off under the sub-patch stride row.

---

## Questions for the Authors

1. **MMN regularization ceiling (M1):** On *MMN* ($N_{\text{tr}} \approx 31\text{K}, D \approx 36\text{K}\text{--}46\text{K}$), what fraction of folds in `07_run_n40_5fold_whitebox_and_zero_overlap.py` hit the lower boundary `C = 1e-4`? What are the exact 5-fold `N = 40` and `heldout_n8` scores for *all five* FMs when `C` extends down to `1e-7` (matching Ridge $\alpha \approx 2.5 \times 10^5$)?
2. **LaBraM 60-Hz notch (M2.1):** Was omitting the 60-Hz notch for `labram` in `benchmark/foundation_models.py` line 40 deliberate (mirroring a specific published recipe), and how much do *P3*, *N2pc*, *MMN*, and *EEGBCI* change when `60.0` Hz is included?
3. **Universal-Brain scaling ladder (M2.6):** Since `ub_xtiny`, `ub_tiny`, and `ub_small` are already wired in `benchmark/foundation_models.py`, can you add a within-family scaling curve on *P3* and *N2pc* (and `MMN` holdout) to separate **model scale** from **architecture/corpus/objective** differences?
4. **LUNA-Huge CSD stem unfreezing (M2.3):** Why was `T_max` capped at 10 epochs in Control 3 when validation AUROC was still rising sharply (`0.549 → 0.582`, best epoch = 10/10)? Does longer training (30–50 epochs with tuned stem LR) close more of the gap to Recentered FB-Riemann (`0.709`)?
5. **EOG-regressed `N2pc` sub-patch stride (M3):** Does `100-ms` sub-patch striding still lift *Universal-Brain* above classical baselines after **symmetric EOG regression** on *N2pc*, or is part of the `0.721 → 0.728` gain coming from sharper sampling of residual saccadic potentials?
6. **Below-random frozen *P3* scores for CBraMod and LaBraM (`F5B`, Table `T4A`):** Frozen CBraMod (`0.730`) and LaBraM (`0.648`) score **significantly below** their own three-seed random-weight initializations (`0.751`, `p = 0.002`; `0.714`, `p < 0.0001`). Do you attribute this purely to final-layer masked-reconstruction compression (as shown in `F5C` for CBraMod), and does *LaBraM* exhibit the same Block-2 peak / top-block drop?
7. **INLP regularization (`F5D`):** In `fit_inlp_ocular_basis_standardized`, `ridge_alpha = 5000.0` is hardcoded. Does sweeping `ridge_alpha` allow Std. INLP to approach LEACE's erasure rate, or does the gap persist across regularization strengths?
8. **Multi-second context & CAR reference poles (`M2.4`, `F6B`):** In `F6B`, UB shows strong LOCO reliance on mastoid/reference-pole sensors `P9/P10` even after EOG regression. Does switching ERP CORE from linked/BioSemi reference to CAR eliminate `P9/P10` reliance and narrow the gap to `P3`? And when *all* five FMs are given uniform 8-s context windows (with target-patch slicing), how much do the *N2pc*, *MMN*, and *N170* rankings shift?
9. **Multi-query attentive probing (M2.2):** In Banville et al. (2026), careful attentive-pooling regularization and early stopping across proper validation splits often outperform frozen linear probes when aggregating heterogeneous tokens. How sensitive are Table S7 Panel A's `Frozen AP` numbers to validation-set size, learning rate, and weight decay?
10. **Practical takeaway for *Universal-Brain*:** Given that *Universal-Brain* leads cross-subject *P3* (`0.819/0.825`), *ERN* (`0.954`), *N400* (`0.770`), *LRP* (`0.874`), low-trial ($K = 10\text{--}20$) calibration, 4× participant efficiency, disjoint 15-ch montages, in-domain g.USBamp ($N=9$), and imbalanced AUPRC/ECE — and matches *N2pc* with striding — do you agree that the title phrase *"Small Gains?"* risks underselling the exact regimes where the data show large, practically decisive gains?

---

*End of simulated review — Dr. Hubert Banville persona.*
