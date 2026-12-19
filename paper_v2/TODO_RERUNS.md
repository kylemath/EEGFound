# Deferred Compute-Heavy Re-Runs & Pending Data (`paper_v2`)

This checklist tracks all deferred GPU/MPS compute runs, cross-model gap-fills, and primary data ingestion deferred from the immediate no-re-run audit pass on branch `spine-v2`. Every item already fixed without re-running models (bug fixes, macro bindings, figure/caption corrections, `paper_v2/` LaTeX spine, and promoted supplement panels) is already live in `funnel_revamp/` and `paper_v2/`.

## 1. Setting Up & Running `LUNA-Huge` and `LaBraM` (`F5A`, `F5C`, `F5D`, `T4A`)
Per author decision, **`Figure F5`'s title ("Stage 3 — Between All Five Foundation Models") is kept**, and the remaining encoder audits are queued here:
- [ ] **First-layer spectral filter audits (`F5A`):** Implement and run Parseval / Fourier stem filter spectroscopy for `LUNA-Huge` (learned patch embedding / query-unification stem vs. 3-seed random init) and `LaBraM` (neural tokenizer conv stem vs. 3-seed random init) in `mech_interp/` and `funnel_revamp/10_run_adversarial_hardening.py` Control 5.
- [ ] **Layerwise depth trajectories (`F5C`):** Run the uniform 8-region anatomical linear probe across normalized depth for `LUNA-Huge` and `LaBraM` on *P3* ($N = 40$) so all five encoders appear alongside `Universal-Brain`, `REVE-Large`, and `CBraMod`.
- [ ] **Five-fold out-of-fold standardized ocular erasure (`F5D` & `Table T4A`):** Add `luna_huge` ($Q \times D = 8 \times 128 = 1024$) and `labram` ($D = 200$) to `funnel_revamp/07_run_n40_5fold_whitebox_and_zero_overlap.py` Part 2 (`LEACE r=2` and standardized `INLP r=2..32` on *P3* `VEOG`, $N = 40$).
- [ ] **HTSR weight spectroscopy & biometric ID (`Table T4A`):** Fill missing `LaBraM` CSN $\alpha$ and `LUNA-Huge`/`LaBraM` *P3* $\rightarrow$ *N2pc* 40-way biometric persistence cells.

## 2. Primary Author Laboratory Cohort (`F9` & `[PendingData]`)
Per author decision, primary data collection is underway; `03_custom_dataset_pipeline.py` API/crash bugs are fixed so the pipeline is ready on arrival:
- [ ] Drop real participant recordings (`.set`, `.fif`, `.vhdr`, `.edf`, `.bdf`, or `.npz`) into `data/custom_cohort/`.
- [ ] Update `funnel_revamp/custom_dataset_spec.json` (`event_code_to_binary`, `reference_scheme`, `canonical_erp_channel`, `canonical_erp_window_s`, `eog_channels`).
- [ ] Run `funnel_revamp/03_custom_dataset_pipeline.py` (or `./funnel_revamp/run_all.sh`) and promote `Figure F9` from `paper_v2/supplement.tex` into `paper_v2/main.tex` as Figure 9 once live empirical data replaces `[PendingData]`.

## 3. Pipeline Unification & Full-$N=40$ Upgrades (Phases C & D)
- [ ] **Uniform `>500 µV` railed-channel guard across Stages 1–3:** Move the spherical-spline `>500 µV` SD detector into `benchmark/eeg_data.py` so `sub-009 PO8`, `sub-030 Fp1`, `sub-035 PO3`, and `sub-039 Oz` are guarded identically in Stage 1, Stage 2, and Stage 3 (currently applied in `02`, `03`, `07`, `11`).
- [ ] **Passband-matched `0.1–75 Hz` EOG regression unification:** Re-run `N2pc` and `P3` EOG-regression audits comparing `0.3–30 Hz` vs. `0.1–75 Hz` regression residuals so high-frequency EMG/gamma is identically handled before broadband FMs.
- [ ] **Nested-CV regularization `C` inside `07` and `11`:** Replace fixed probe hyperparameters (if any) in `07_run_n40_5fold_whitebox_and_zero_overlap.py` and `11_compute_fig7_per_subject.py` with inner subject-grouped `GroupKFold` `C` tuning.
- [ ] **Re-run `11_compute_fig7_per_subject.py` end-to-end:** Already patched to write `sae_double_dissociation_veog_test`, BH-FDR `q`, `oz_alpha_bandpassed_max_abs_uv`, and RFC-8259 `null` instead of `NaN`; re-running from scratch after any `07` update regenerates identical NPZ/JSON cleanly.
- [ ] **Replace `Universal-Brain`-overlapping `N170` in `F8D` with strictly unseen `N2pc`:** `08_run_subpatch_stride_and_onset_shift_causality.py` currently evaluates `Universal-Brain` on all $N = 40$ `N170` subjects (32 seen in pretraining). Re-run on strictly unseen `N2pc` ($N = 40$) and/or report `N170` `heldout_n8` separately.
- [ ] **Add per-subject `± SEM` for `60 ms` cosine-taper diamonds in `F2C`:** Save `per_subject_cross` for `ub_base_cosine_taper_0_350ms` and `0_400ms` so those two diamonds carry error bars matching the shifted `500 ms` token markers.
- [ ] **Upgrade exploratory $N = 8$ diagnostics to full $N = 40$ five-fold:**
  - `mech_interp` register-sink ablations & cross-model patching (`mi_fig7_cross_model_generalization.pdf`).
  - `inverse_projection` closed-loop Haufe re-injection (`fig3_reinjection_and_variance_decomposition.pdf`) and `GroupNorm` IG real-trial baseline completeness (`N=8 / n=32` $\rightarrow$ `N=40`).
- [ ] **Add `Recentered xDAWN` to `Table T3` (`paper_v2/main.tex`):** Compute `r_SB`, `d_z`, `SNR/SME`, $N = 12$ bootstrap power, cleaned-`Pz` partial $r$, and target RT Spearman $\rho$ for `Recentered xDAWN` alongside the existing 11 estimators in `Table T3`.
- [ ] **Save per-subject frequency-band shares in `07` Part 4 (`F8A`):** Persist the $40 \times 5$ per-subject Haufe evoked/total-power and gradient shares so `F8A` reports an exact paired Delta-vs-Gradient $t$-test ($N = 40$, $\mathrm{df} = 39$) directly from disk instead of relying on the $n = 5$-band correlation ($\mathrm{df} = 3$).
