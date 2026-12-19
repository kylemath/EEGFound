# Deferred Compute-Heavy Re-Runs & Pending Data (`paper_v2`)

This checklist tracks all deferred GPU/L40S compute runs, cross-model gap-fills, fast CPU/MPS script upgrades, and primary data ingestion required after the 4-reviewer revision pass (Kappenman, Banville, Federmeier, Haufe). Every zero-re-run fix (LaTeX/macro/cross-ref fixes, `sub-036` `n = 39` masking, `supplement.tex` caption corrections, `main.tex` factual/terminology/prose/citation upgrades, and Matplotlib figure polish) is already live in `funnel_revamp/` and `paper_v2/`.

## 1. High-Priority Reviewer Fixes (`vulcan` L40S or Local MPS)
- [x] **`MMN` strictly truncated before next stimulus onset (`[0, 450]` / `[0, 500] ms`, `K-M1.2`):** Completed for `Canonical MVPA` (`[0, 450] ms = 0.618`, `[0, 500] ms = 0.617`, `[500, 1000] ms = 0.521`), `Universal-Brain [0, 0.50] s` (`0.630 ± 0.017`, `C = 1e-5` on `N = 8`), and `LUNA-Huge [0, 0.46875] s` (`0.597 ± 0.008` on `N = 40`, `0.593` on `N = 8`) in `funnel_revamp/results/mmn_truncated_cgrid_v1.json`.
- [x] **Extend LogReg `C` grid (`1e-7..10.0`) & log selected `C` (`B-M1`, `H-M6`):** Fixed in `benchmark/baselines.py` and executed on `MMN` across all 5 FMs (`UB`, `REVE`, `LaBraM` all hit `C = 1e-5` — previously clipped at `1e-4`!). *(Remaining: replace hardcoded `c = 0.01` / `alpha = 5000` inside `07` & `11` with inner `GroupKFold`.)*
- [x] **`LaBraM` `60 Hz` notch fix on US cohorts (`B-M2.1`):** Fixed in `benchmark/foundation_models.py:40` and verified on `MMN` (`0.551 → 0.564` on `N = 40`, `0.546 → 0.559` on `N = 8`, `C = 1e-5`). *(Remaining: re-run `LaBraM` on `P3`, `N2pc`, and `EEGBCI`.)*
- [x] **`LUNA-Huge` `CSD` stem-unfreezing re-run (`B-M2.3`, `K-M8`):** Completed locally on MPS (`T_max = 40`, patience `8`). Early-stopped at epoch `19` (`best ep = 11`, `val = 0.593`), test `N = 20` AUROC = `0.575 ± 0.027` (`vs. frozen 0.516: p = 0.060`, `vs. FBR 0.709: p = 0.003`). Confirms stem unfreezing does not close the CSD gap. *(Remaining: `21-ch Raw` vs. `CSD` power-spectrum check.)*
- [ ] **Uniform `>500 µV` railed-channel guard in `benchmark/eeg_data.py` (`K-M2.1`, `B-M6`):** Move spherical-spline guard into shared loader and re-run Stage 1 (`Table T2`, `Table S2`, `Table S4`, `Table S7`, `F1`, `F4B`) so `sub-009 PO8`, `sub-030 Fp1`, `sub-035 PO3`, `sub-039 Oz`, and `N170 sub-029 Oz` are guarded uniformly.
- [ ] **True passband-matched EOG regression, ICA comparator & saccade-rejected `N2pc` (`K-M3`, `K-M5.3`, `B-M6`):** Match `0.1–30` / `0.1–75 Hz` bipolar EOG regression (`benchmark/run_vulcan_erpcore_task.py:197-225` currently uses `0.3–30 Hz` EOG on broadband EEG), add ICA blink-removal comparator, evaluate `|HEOG| < 16/32 µV` saccade-rejected `N2pc`, and tabulate `P9/P10` vs. `CAR` vs. `CMS/DRL`.

## 2. Fairness Upgrades & Model Completeness (`B-M2`, `K-M7`, `F-M4.7`, `H-m2`)
- [ ] **Tuned `AttentivePoolProbe` (`B-M2.2`):** Replace single untuned hyperparameter & ~5-subject contiguous val block with multi-seed/inner-CV val split + LR/WD/dropout sweep.
- [ ] **Uniform `8.0 s` context slicing (`B-M2.4`):** `benchmark/foundation_models.py:343-368` only implements `ctx_patch_slice` for `ub`; extend uniformly across all 5 FMs (`P3`, `N2pc`, `MMN`).
- [ ] **`X_struct` MI flattening check (`B-M2.5`) & `UB` scaling ladder (`B-M2.6`):** Evaluate `ub_xtiny/tiny/small/base` (currently defined but unused).
- [ ] **Cleaned `N2pc` `100-ms` stride & replace `N170` in `F8D` with strictly unseen `N2pc` (`B-M3`, `K-M7`, `F-M4.7`):** Eliminates `32/40` `UB`-seen overlap in `F8D`.
- [ ] **Complete 5-model `F5A/C/D` & `Table T4A` (`LUNA-Huge` & `LaBraM`):**
  - First-layer spectral filter audits (`F5A`), layerwise depth trajectories (`F5C`), 5-fold `LEACE r=2` / `Std. INLP r=2..32` (`F5D`), `LaBraM` CSN α, `LUNA`/`LaBraM`/`CBraMod` random-init biometric persistence (`K-m8`).
  - Full `UB` multi-layer input stem transfer function.
- [ ] **Cross-fold aligned SAE dictionary/template (`F-M3.1`):** Fix Fold-1 polarity inversion (`4/8` neg `topo_cos`, `0/32` in Folds 2–5) and `sub-036` silent unit.

## 3. Targeted Phase 4 Code Audits & Light Re-Computes (`H-M2`–`H-M8`, `F-M2.4`, `K-M6`)
- [ ] **`07` `F8A` `0.1–75 Hz` Haufe FFT, linear-power units & tapered band-stop (`H-M2`):** `07:1499,1901,2153-2166` currently runs 5-band FFT (incl. `30–75 Hz` gamma) on `0.1–30 Hz` `erp_full_all` and normalizes `h_in_sub` in dB-RMS. Recompute on matched `0.1–75 Hz`, add `|X(f)·G(f)|` and linear `w_MVPA` gradient controls, replace brick-wall FFT band-stop with smooth tapered FIR/IIR, and save `40 × 5` per-subject shares for paired `t(39)` Delta-vs-Gradient test.
- [x] **`07` `F8B` clamps & `F5D` `adv_alpha` code fixes (`H-M3`, `H-M4`):** Removed `max(0, rv)`/`max(rv, rc)` clamps, capped `tot_v` at `75 Hz`, saved `40×5` `F8A` share arrays, and nested `adv_alpha` inside each `7→1` split in `07`. *(Re-run pending GPU; `u_tr_f[-8:]` & `INLP` `alpha` sweep remain.)*
- [x] **`10` `guard_recordings` completed in Controls 1 & 4 (`H-M7`):** Re-ran locally on MPS (`P3`: `sub-009/030/035/039`, `N170`: `sub-029 Oz`). `Control 1 P3` matches within `0.001`; `Control 4` gives prefrontal `1.046 → 1.380 (+31.9%)` and `Fp/Pz +40.1%` (`p = 3.09e-11`). *(Remaining: exact post-`GroupNorm` autograd hook.)*
- [x] **Common-baseline & evoked-subtracted (induced) TFR sensitivity check (`F3B`, `F-M2.4`):** Confirmed on `P3 Pz` (`N = 40`): Total cond-specific `+0.636 / −0.830 dB`; Total common-base `+0.426 / −0.847 dB`; Induced ERP-subtracted common-base `+0.035 / −0.936 dB`.
- [x] **Raw `sub-006/009/040` Pz ERP checks (`F-Q4/Q7`):** Confirmed `sub-009` (`+9.23 µV`, `0.587`) and `sub-040` (`+13.22 µV`, `0.721`) have positive raw P300s (negative Haufe projections only), while `sub-006` (`−1.68 µV`, `0.470`) is genuinely absent/inverted. *(Remaining: label-anchored ERSP cosine check `H-M8.3` & latency-matched `VEOG` swap `H-M5.2`.)*
- [ ] **`Table T3` full upgrade (`K-M4.3`, `K-M6`, `H-M9.4`):** Add `Recentered xDAWN`, `[0.0, 1.0] s` `Canonical MVPA`, matched `85%` clean-trials check, chronological split-half `r_SB`, and 1000-iter bootstrap `SME`.
- [ ] **`Table S6` `EEGNet` wall-clock timing (`K-m11`) & `F2C` `60 ms` cosine-taper `± SEM` (`K-fig`).**
- [ ] **Upgrade exploratory `N = 8` diagnostics to full `N = 40` five-fold:** `mech_interp` register-sink/cross-model patching (`S9`), `inverse_projection` closed-loop Haufe re-injection (`S10`), and `GroupNorm` IG real-trial baseline completeness.
- [ ] **Check unused `\CEleven*` unit-norm macros (`H-m7`).**

## 4. Primary Author Laboratory Cohort (`F9` & `[PendingData]`)
- [ ] Drop real participant recordings (`.set`, `.fif`, `.vhdr`, `.edf`, `.bdf`, or `.npz`) into `data/custom_cohort/`.
- [ ] Update `funnel_revamp/custom_dataset_spec.json` (`event_code_to_binary`, `reference_scheme`, `canonical_erp_channel`, `canonical_erp_window_s`, `eog_channels`).
- [ ] Run `funnel_revamp/03_custom_dataset_pipeline.py` (or `./funnel_revamp/run_all.sh`) and promote `Figure F9` from `paper_v2/supplement.tex` into `paper_v2/main.tex` once live data replaces `[PendingData]`.
