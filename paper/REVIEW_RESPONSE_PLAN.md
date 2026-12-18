# Unified Point-by-Point Critique & Revision Plan

**Manuscript:** *Pretraining, Preprocessing, or Projection? A Mechanistic and Psychometric Audit of Open EEG Foundation Models Across ERP CORE and Non-ERP Paradigms*  
**Sources Consolidated:**
1. Simulated Adversarial Peer Review (*Psychophysiology* — Reviewers **R1**, **R2**, **R3**)
2. Pre-Submission Senior Mentor Audit ([EEG Paper Submission Mentor](conversation://cca92925-f50e-4d40-98f9-7fc01eaf17c7) — **Mentor**)

**Key Workspace Files:** [main.tex](file:///Users/fulkanjou/EEGFound/paper/main.tex) · [references.bib](file:///Users/fulkanjou/EEGFound/paper/references.bib) · [build_stats_macros.py](file:///Users/fulkanjou/EEGFound/paper/build_stats_macros.py) · [make_paper_figures.py](file:///Users/fulkanjou/EEGFound/paper/make_paper_figures.py) · [baselines.py](file:///Users/fulkanjou/EEGFound/benchmark/baselines.py) · [foundation_models.py](file:///Users/fulkanjou/EEGFound/benchmark/foundation_models.py) · [run_psychophysiology_expansion.py](file:///Users/fulkanjou/EEGFound/benchmark/run_psychophysiology_expansion.py) · [run_vulcan_erpcore_task.py](file:///Users/fulkanjou/EEGFound/benchmark/run_vulcan_erpcore_task.py) · [run_eegbci_heog_audit.py](file:///Users/fulkanjou/EEGFound/benchmark/run_eegbci_heog_audit.py)

---

## Master Triage Matrix (25 Itemized Issues)

| ID | Source | Issue Summary | Stance | Priority |
| :--- | :---: | :--- | :--- | :---: |
| **C01** | Mentor | `CBraMod` CSD string typo (`"mul_1e4"` vs. `"scale_100uv"`) causing 600× amplitude explosion in Fig. 6B–C | **Accept — Full Fix** | P0 (Bug) |
| **C02** | R2, Mentor, Audit | Silent `TruncatedSVD(512)` fallback ($N_{\text{tr}}>4{,}000$) + `StratifiedKFold` inner CV in probe, `EEGNet` & attentive probe | **Accept — Full Fix** | P0 (Bug) |
| **C03** | R2, Mentor | Omission of `N2pc` two-phase fine-tuning (`CBraMod LP-FT = 0.730` > `Matched Linear+PSD = 0.712`) | **Accept — Full Fix** | P0 (Reporting) |
| **C04** | R3, Mentor | Table 1 vs. Table 2 *P3* mismatch (`0.740` vs. `0.725`) caused by `1e-6` `predict_proba` clipping | **Accept — Full Fix** | P0 (Bug) |
| **C05** | R3, Mentor | Sample-size mixing in Fig. 6A (`N = 20`) vs. Fig. 6B–C (`N = 30`) and Fig. 3D (`N = 15` vs. `N = 40`) | **Accept — Full Fix** | P0 (Reporting) |
| **C06** | R3 | Misattributed `\StatPThreeWithinUBBF` (`3.50`) & overstated TOST equivalence (`p_tost > 0.05`) | **Accept — Full Fix** | P0 (Stats) |
| **C07** | Mentor | Wrong `Universal Brain Model` citation (`Banville et al., 2026`, not `{Meta FAIR Brain & AI Team}`) | **Accept — Full Fix** | P0 (Citation) |
| **C08** | R2, R3, Mentor | `EEGNet` input-matching text error + missing Held-Out `N = 8` (`--`) for `xDAWN`/`EEGNet` + orphan `0.748`/`0.734`/`+0.048` | **Accept — Full Fix** | P0 (Reporting) |
| **C09** | R1 | Uncleaned `Textbook ERP` strawman ($r_{\mathrm{SB}}=0.327$, $48.8\,\mu\text{V}$ trial SD) in Fig. 5 / Table 2 | **Accept — Full Fix** | P1 (Domain) |
| **C10** | Mentor | `P3` active oddball motor-response / `+54 ms` RT confound driving `C3/FCz` peak & positive RT $\rho$ | **Accept — Full Fix** | P1 (Domain) |
| **C11** | R1 | Variable nested `C` + unbounded log-odds confound in the "Within-Subject Validity Trap" | **Accept — Full Fix** | P1 (Domain) |
| **C12** | R1, Mentor | Post-attention token probing mislabeled as electrode attribution + mismatched colorbars (Fig. 4C) | **Accept — Full Fix** | P1 (Method) |
| **C13** | Mentor | Fragile `N170` contamination DiD (`p = 0.036` vs. `CanonMVPA`, `p = 0.661` vs. `Matched Linear+PSD`) | **Accept — Reframe** | P1 (Stats) |
| **C14** | R1, Mentor | BioSemi CMS/DRL referencing & baseline-window asymmetry (`[-0.2, 0.8]` vs. `[0.0, 1.0] s`) | **Partial — Sensitivity Check + Defense** | P1 (Fairness) |
| **C15** | R2 | EEGBCI CSD OOD shift & omission of `Universal-Brain` resilience (`0.695 -> 0.690`) + `FB-Riemann` | **Accept — Control + Reframe** | P1 (Fairness) |
| **C16** | R3 | Missing paired stats (factorial/EOG/CSD), Fisher-$z$ for RT $\rho$, and `N = 8` vs. `N = 40` non-UB | **Partial — Full Stats + Defense of UB `N=8`** | P1 (Stats) |
| **C17** | R2, Mentor | `S1` random-init reset thoroughness & multi-seed check + `S6` "spectral shortcut" reframing | **Accept — Control + Reframe** | P2 (Control) |
| **C18** | Mentor | Spearman disattenuation ceiling & circular `Pz` anchor in Fig. 5A + mixed y-axis in Fig. 5B | **Accept — Full Fix** | P2 (Psychometrics) |
| **C19** | Mentor | Fine-tuning budget / `AP-FT` bottleneck explanation & surfacing already-run FM steelman controls | **Accept — Supplement + Text** | P2 (Fairness) |
| **C20** | R1 (Minor) | Generalizing psychometric/behavioral metrics beyond *P3* (*N2pc* / *ERN*) | **Partial — Compact Supplement** | P2 (Scope) |
| **C21** | R1 (Minor), Audit | Clarify unsupervised per-recording EOG regression, `REVE` `0.5 Hz` HPF interaction, and `1–45 Hz` Welch PSD bands | **Accept — Text Edit** | P2 (Clarity) |
| **C22** | Mentor | Expand skeletal 3-paragraph Discussion (Architectural Roadmap, Decision Table 4, Limitations, Boilerplate) | **Accept — Full Fix** | P2 (Writing) |
| **C23** | Mentor, Audit | Build missing Supplementary PDF, expand `references.bib` (19 → ~50), log HF hashes & clean public repo | **Accept — Full Fix** | P2 (Packaging) |
| **C24** | Mentor | Figure polish: `±SEM` whiskers on all panels + replace `max(classical)` in Fig. 1C with fixed baseline | **Accept — Full Fix** | P2 (Figures) |
| **C25** | Mentor | Title tightening, venue selection (*Imaging Neuroscience* vs. *Psychophysiology*), preprint & author outreach | **Accept — Strategic Plan** | P3 (Strategy) |

---

## Section 1 — Critical Code Bugs, Statistical Errors & Selective Reporting (P0)

### C01 — `CBraMod` CSD Scaling Typo (`"mul_1e4"` vs. `"scale_100uv"`) *(Mentor)*
- **Critique:** In [run_psychophysiology_expansion.py](file:///Users/fulkanjou/EEGFound/benchmark/run_psychophysiology_expansion.py#L535-L543), the safeguard to switch `CBraMod` to `RobustScaler` on CSD units ($\text{V/m}^2$) checks `FM_SPECS[mkey]["scaler"] == "mul_1e4"`, whereas [foundation_models.py](file:///Users/fulkanjou/EEGFound/benchmark/foundation_models.py#L39) defines it as `"scale_100uv"`. The safeguard never triggered, multiplying CSD values by $10^4$ (`SD ≈ 277.4` vs. raw EEG `0.46`)—a ~600× OOD explosion that invalidates `CBraMod`'s CSD bar in Figure 6B–C.
- **Stance:** **Accept — Full Fix.** Unambiguous code bug; must be fixed before any preprint or submission.
- **Plan:** Change `"mul_1e4"` to `"scale_100uv"` in [run_psychophysiology_expansion.py](file:///Users/fulkanjou/EEGFound/benchmark/run_psychophysiology_expansion.py#L538), re-run `CBraMod` on `motor21_csd` (takes ~2–3 min locally), and update `psychophysiology_expansion.json`, `stats_macros.tex`, Figure 6B–C, and Section 3.6.

---

### C02 — Silent `TruncatedSVD(512)` Fallback & Non-Grouped Inner CV in Probe, `EEGNet` & Attentive Probe *(R2, Mentor, Pre-Flight Audit)*
- **Critique:** [main.tex](file:///Users/fulkanjou/EEGFound/paper/main.tex#L84) claims *"an exact Representer-Theorem $L_2$-regularized spatiotemporal linear probe... selecting the optimal ridge penalty via nested subject-grouped cross-validation."* In [baselines.py](file:///Users/fulkanjou/EEGFound/benchmark/baselines.py#L48-L78), however: (1) whenever $N_{\text{tr}} > 4{,}000$ (true for 6 of 7 cross-subject ERP CORE tasks: *P3*, *N2pc*, *N170*, *ERN*, *LRP*, *MMN*), the code drops into lossy `TruncatedSVD(n_components=512)`, bottlenecking high-dim FMs (`7k–46k` dims) while leaving `Matched Linear + PSD` (`1,680` dims) untruncated; (2) inner CV uses trial-level `StratifiedKFold`, not subject-level `GroupKFold`, leaking subject identity into `C` selection; and (3) `_train_eegnet_fold` ([baselines.py](file:///Users/fulkanjou/EEGFound/benchmark/baselines.py#L540-L542)) and `evaluate_attentive_probe` ([foundation_models.py](file:///Users/fulkanjou/EEGFound/benchmark/foundation_models.py#L480)) also use trial-level `StratifiedKFold` for early stopping inside cross-subject outer folds, unlike fine-tuned FMs ([run_vulcan_erpcore_task.py](file:///Users/fulkanjou/EEGFound/benchmark/run_vulcan_erpcore_task.py#L339-L344)) which properly hold out whole validation subjects (`val_subs`).
- **Stance:** **Accept — Full Fix.** Eliminates both the PCA bottleneck against FMs and every inner-CV/early-stopping asymmetry across linear probes, `EEGNet`, and fine-tuned FMs.
- **Plan:**
  1. Replace the `TruncatedSVD(512)` branch in [baselines.py](file:///Users/fulkanjou/EEGFound/benchmark/baselines.py#L48-L78) with a **warm-started convex exact primal L-BFGS $L_2$ logistic regression solver in PyTorch (GPU/CPU)** (solving even 31,381 × 46,080 *MMN* to machine precision in seconds with zero PCA truncation, while retaining exact thin SVD when $d > N_{\text{tr}} \le 4{,}000$).
  2. Pass `groups=subject_ids[tr_idx]` into `_exact_l2_logreg_fit_predict`, `_train_eegnet_fold`, and `evaluate_attentive_probe` so all cross-subject outer folds use strict subject-grouped (`GroupKFold` / `val_subs`) inner CV and early stopping.
  3. Re-run frozen cross-subject probing + `EEGNet` across all 7 ERP CORE tasks and `S1` random-init on Vulcan L40S, updating Table 1, Figures 1 & 3A, and `stats_macros.tex`.

---

### C03 — Unreported `N2pc` Intended Fine-Tuning (`CBraMod LP-FT = 0.730` Wins!) *(R2, Mentor)*
- **Critique:** Methods promises unified two-phase fine-tuning on both *P3* and *N2pc*, yet Results (line 136) and Figure 1D report only *P3* and claim full fine-tuning stayed at or below `Matched Linear + PSD`. Meanwhile, `results/erpcore_full40_N2pc.json` shows `CBraMod LP-FT = 0.730` and `Universal-Brain AP-FT = 0.717` beating `Matched Linear + PSD` (`0.712`) and `EEGNet` (`0.710`).
- **Stance:** **Accept — Full Fix.** Never omit a pre-specified result that cuts against a headline claim.
- **Plan:**
  1. Report *N2pc* two-phase adaptation alongside *P3* in Figure 1D and Section 3.1.
  2. Run `CBraMod LP-FT` and `Universal-Brain AP-FT` on **EOG-regressed *N2pc*** on Vulcan L40S. If `CBraMod LP-FT` drops after EOG regression, we prove end-to-end fine-tuning amplifies saccade shortcuts; if it stays ahead, we gain a high-credibility positive finding for small spatiotemporal encoders.

---

### C04 — Table 1 vs. Table 2 *P3* Discrepancy (`0.740` vs. `0.725`) & `predict_proba` Clipping *(R3, Mentor)*
- **Critique:** On identical `N = 40` *P3* data, `Within Canonical MVPA` is `0.740` in Table 1 and `0.725` in Table 2 (`Universal-Brain`: `0.761` vs. `0.762`). In [run_psychophysiology_expansion.py](file:///Users/fulkanjou/EEGFound/benchmark/run_psychophysiology_expansion.py#L648-L658), clipping `LDA` probabilities to `[1e-6, 1 - 1e-6]` before taking the logit creates saturation ties that depress AUROC and distort `SME` and $r_{\mathrm{SB}}$.
- **Stance:** **Accept — Full Fix.** Clear bug in `_oof_decision_scores`.
- **Plan:** Replace `log(clip(p)/(1-clip(p)))` with exact `lda.decision_function()` / `logreg.decision_function()`, compute Table 2 from the exact same canonical *P3* feature cache and fold splits as Table 1, and assert `abs(tab1 - tab2) < 1e-4` in [build_stats_macros.py](file:///Users/fulkanjou/EEGFound/paper/build_stats_macros.py).

---

### C05 — Sample-Size Mixing in Figure 6 (`N = 20` vs. `N = 30`) & Figure 3D (`N = 15` vs. `N = 40`) *(R3, Mentor)*
- **Critique:** Figure 6A (`eegbci_heog_audit.json`, `preprocessing_and_other_fms_fairness.json`) uses `N = 20` while Figures 6B–C use `N = 30`, yet Section 3.6 presents the whole section as `N = 30`. Similarly, Figure 3D plots `N = 15` scaling data (`UB-Base` ~0.77 instead of 0.808).
- **Stance:** **Accept — Full Fix.**
- **Plan:** Upgrade [run_eegbci_heog_audit.py](file:///Users/fulkanjou/EEGFound/benchmark/run_eegbci_heog_audit.py#L24) and full-cap EOG-regressed EEGBCI to `max_subjects=30` (exact same 30 subjects as Part B) locally, and upgrade the `S2` scaling curve (`ub_xtiny/tiny/small/base`, `reve_base/large`, `luna_base/huge`) to full `N = 40` *P3* (first verifying/syncing those smaller checkpoints into `/scratch/kylemath/EEGFound/hf_cache` on Vulcan since SLURM runs with `HF_HUB_OFFLINE=1`, or running locally on *P3* where all 40 subjects are present).

---

### C06 — Misattributed `\StatPThreeWithinUBBF` (`3.50`) & Overstated TOST Equivalence *(R3)*
- **Critique:** Line 107 prints `BF_01 = 3.50` next to `Matched xDAWN` (`0.770`) vs. `Universal-Brain` (`0.761`), but [build_stats_macros.py](file:///Users/fulkanjou/EEGFound/paper/build_stats_macros.py#L166) pulls `3.50` from `UB` vs. `Matched Linear+PSD` (`xDAWN` vs. `UB` is `BF_01 = 3.97`). Moreover, neither within-subject `UB` comparison passes $\pm 0.02$ TOST (`p_tost = 0.135` and `0.188`); only `REVE-Large` passes TOST (`0.0186` within, `0.0065` cross).
- **Stance:** **Accept — Full Fix.**
- **Plan:** Wire exact macros directly from `erpcore_full40_P3.json` (post-`C02` re-run), report exact $p_{\mathrm{TOST}}$ values, and restrict "statistically equivalent ($\pm 0.02$ TOST)" strictly to pairs with $p_{\mathrm{TOST}} < 0.05$.

---

### C07 — Wrong `Universal Brain Model` Citation in `references.bib` *(Mentor)*
- **Critique:** [references.bib](file:///Users/fulkanjou/EEGFound/paper/references.bib#L169-L174) cites `{Meta FAIR Brain & AI Team}` with a wrong title. The actual paper (`paper/universal_brain_model.txt`) is **"Universal Brain Model: a unified architecture to scale with human brain activity"** by **Banville, d'Ascoli, Dahan, Gadonneix, Aristimunha, ..., Delorme, & King (2026)**.
- **Stance:** **Accept — Full Fix.** Critical scholarly accuracy fix (especially since Delorme and King are both senior authors and cited elsewhere in the paper).
- **Plan:** Update `@article{meta2026universalbrain}` (or rename key to `banville2026universal`) with the exact title and author list from `paper/universal_brain_model.txt`.

---

### C08 — `EEGNet` Input-Matching Text Error, Missing Held-Out `N = 8` Cells & Orphan Numbers *(R2, R3, Mentor)*
- **Critique:** (1) [main.tex](file:///Users/fulkanjou/EEGFound/paper/main.tex#L86) states `EEGNet` received the `0.1–75 Hz` robustly scaled `1.0 s` epochs given to `Universal-Brain`, but [run_vulcan_erpcore_task.py](file:///Users/fulkanjou/EEGFound/benchmark/run_vulcan_erpcore_task.py#L511-L512) passed `hdata["epochs_200"]` (`0.1–30 Hz`, re-referenced, baseline-corrected `−0.2..+0.8 s`); (2) Table 1 has `--` for `Matched xDAWN` and `EEGNet` on Held-Out `N = 8` (*N170*–*N400*); (3) line 136 cites `0.748` and `0.734` (`Human_Base1_LP30_MVPA_PSD`, absent from Table 1), and line 225 cites `+0.035–0.048` instead of `+0.035–0.042`.
- **Stance:** **Accept — Full Fix.**
- **Plan:** Run `EEGNet` on matched `X_mep` (or report both canonical and input-matched `EEGNet`), add `32 -> 8` held-out evaluation for `Matched xDAWN` and `EEGNet` on Vulcan, add `Human_Base1_LP30_MVPA_PSD` to Table 1 (or compare strictly to `Matched Linear + PSD`), and enforce a **zero-hardcoded-numbers policy** in `main.tex` (every number via `stats_macros.tex`).

---

## Section 2 — Core Psychophysiological & Foundation-Model Methodological Critiques (P1)

### C09 — Uncleaned `Textbook ERP` Strawman ($r_{\mathrm{SB}} = 0.327$) in Figure 5 & Table 2 *(R1)*
- **Critique:** `Textbook ERP` (`Pz` 300–600 ms) was computed on raw, unrejected BIDS epochs (single-trial target SDs up to $48.8\,\mu\text{V}$), yielding an artificially dismal $r_{\mathrm{SB}} = 0.327$ and $\text{SNR}/\text{SME} = 1.84$ compared to robustly clipped/multivariate models.
- **Stance:** **Accept — Full Fix.** Essential for credibility with *Psychophysiology* reviewers.
- **Plan:** Add a `Cleaned Textbook ERP` row (EOG-regressed + $\pm 100\,\mu\text{V}$ peak-to-peak / blink-flag rejection, matching Kappenman et al., 2021) to `partC` of [run_psychophysiology_expansion.py](file:///Users/fulkanjou/EEGFound/benchmark/run_psychophysiology_expansion.py), Table 2, and Figure 5A–C alongside the raw `Textbook ERP` baseline.

---

### C10 — `P3` Active Oddball Motor-Response / `+54 ms` RT Latency Confound *(Mentor)*
- **Critique:** In ERP CORE *P3*, Targets (`201`) and Standards (`202`) require different right-hand button presses and Targets are `+54 ms` slower (`421 ms` vs. `367 ms` median). `Universal-Brain`'s `0..1000 ms` window extends 200 ms deeper post-response than `Canonical MVPA`, peaks over `C3/FCz`, has lower `partial r` with `Pz` P300 (`0.434`), and yields a *positive* single-trial Target-score vs. RT correlation (`+0.073` to `+0.119`, consistent with "later button press = Target"), whereas `UB` loses on passive `MMN` (zero button press).
- **Stance:** **Accept — Full Fix (High-Impact Scientific Upgrade).** Naming and testing this directly turns a potential reviewer ambush into one of the most compelling mechanistic findings in the paper.
- **Plan:** Add a targeted *P3* motor-confound control: (1) evaluate `UB`, `REVE`, `Matched Linear+PSD`, and `Canonical MVPA` on a **pre-response window (`0..350 ms` or `0..400 ms`)**, and (2) evaluate on **RT-matched Target/Standard trial subsets** per participant. Report how much of `UB`'s `+0.025` cross-subject *P3* lead and positive RT $\rho$ stems from motor/response-timing dynamics vs. cognitive P300.

---

### C11 — Variable Nested `C` & Unbounded Log-Odds Confound in the "Within-Subject Validity Trap" *(R1)*
- **Critique:** Tuning `C` independently per subject (`1e-4` to `10.0`) and outputting unbounded log-odds arbitrarily rescales each subject's Target–NonTarget separation, potentially exaggerating the near-zero across-subject `partial r` (`0.053–0.119`) with `Pz` P300.
- **Stance:** **Accept — Full Fix.**
- **Plan:** Add two within-subject controls in `partC`: (a) fixed `C = 0.1` across all participants, and (b) unit-$L_2$-norm linear projection $(\mathbf{w}_s / \|\mathbf{w}_s\|_2)^\top \mathbf{x}$, evaluated against *cleaned* `Pz` P300 amplitude and *within-subject* `Pz` SNR. Report whether the validity trap persists under fixed-norm projection.

---

### C12 — Post-Attention Token Probing vs. Input-Channel Attribution & Mismatched Colorbars (Fig. 4C) *(R1, Mentor)*
- **Critique:** Probing single post-self-attention output tokens does not identify causal *input* electrodes (Haufe et al., 2014)—after 12–24 attention layers, every token mixes the entire montage (`REVE-Large` spans only `0.712–0.746`, with `P8 = 0.742` tied with `Fz/Fp2 = 0.746`). Plotting the three topomaps on mismatched `vlim` ranges (`0.55–0.68`, `0.71–0.77`, `0.70–0.75`) exaggerates tiny spatial differences.
- **Stance:** **Accept — Full Fix.**
- **Plan:** Run true **leave-one-channel-out (LOCO) input-channel occlusion** (masking/zeroing each raw input electrode prior to encoding on $N = 40$ *P3*) for `Canonical MVPA`, `Universal-Brain`, and `REVE-Large` on Vulcan L40S. Plot Figure 4C on a harmonized/matched dynamic range, and explicitly contrast input-level occlusion against post-attention global token mixing.

---

### C13 — Fragile `N170` Pretraining Contamination DiD (`p = 0.036`) *(Mentor)*
- **Critique:** `N170` `UB − CanonMVPA` yields `DiD = +0.038 (p = 0.036)`, but against input-matched `Matched Linear + PSD` it is `+0.010 (p = 0.661)` and against unseen `REVE-Large` it is `+0.024 (p = 0.193)`, while *ERN*, *LRP*, *MMN*, and *N400* show zero positive contamination DiD (`p = 0.34–0.98`). Hanging a headline claim of "critical contamination" on one uncorrected 1-of-5 contrast against a non-input-matched baseline is fragile.
- **Stance:** **Accept — Reframe & Report Full 5-Task Audit.**
- **Plan:** Report the complete 5-paradigm contamination DiD table (against `Canonical MVPA`, `Matched Linear+PSD`, and unseen `REVE-Large`) in the Supplement, tone down the *N170* claim from "critical contamination" to *"suggestive, baseline-sensitive exposure inflation on N170 that does not generalize uniformly across all five seen paradigms given limited $N = 8$ holdout power,"* and keep the structural mandate that pretraining-overlap holdout audits are required regardless (also noting whether `Kappenman2021ErpN170` appeared in UB's supervised vs. self-supervised pretraining).

---

### C14 — BioSemi CMS/DRL Referencing & Baseline-Window Asymmetry *(R1, Mentor)*
- **Critique:** Classical pipelines apply offline mastoid/CAR re-referencing and `−200..0 ms` baseline subtraction (`[−0.2, 0.8] s`), whereas FMs receive un-referenced BioSemi CMS/DRL EEG over `[0.0, 1.0] s` without baseline subtraction.
- **Stance:** **Partial — Targeted Sensitivity Check + Principled Defense.**
  - *Where we push back:* We should **not** alter the primary FM evaluation away from each model's official NeuralBench YAML recipe (`baseline: null`, no explicit re-referencing), because `Matched Linear + PSD` and `Matched xDAWN` are already 100% matched to that exact FM input.
  - *What we accept:* Running a compact `FM + CAR` and `FM + Pre-stimulus Baseline (−200..0 ms)` sensitivity check on *P3* and *N170* ($N = 40$) directly answers whether classical referencing/baseline preprocessing rescues FM within-subject accuracy.
- **Plan:** Add a fast `FM + CAR` and `FM + Baseline` ablation on *P3* & *N170* on Vulcan, report in Section 3.2 / Supplement, and state explicitly in Methods that `Matched Linear + PSD` and `Matched xDAWN` share the exact FM window, reference, passband, and scaling.

---

### C15 — EEGBCI CSD OOD Shift & Omission of `Universal-Brain` Resilience (`0.695 -> 0.690`) *(R2)*
- **Critique:** (1) Line 219 omits `Universal-Brain` (which survived 21-ch CSD at `0.695 -> 0.690`, tying `CSP+LDA` `0.698` cross-subject) and omits `FilterBank_Riemann_Broadband` (`0.634 -> 0.635`); (2) CSD ($\text{V/m}^2$) is OOD for scalp-potential FMs, so FM drops could partly reflect spatial-Laplacian domain shift rather than ocular removal.
- **Stance:** **Accept — Band-Decomposition Control + Transparent Reporting.** Note that zero-pretraining `Matched Linear + PSD` (which has zero pretraining OOD shift) *also* collapsed (`0.823 -> 0.642`), already ruling out pure OOD shift, and fixing `C01` gives the true `CBraMod` CSD score.
- **Plan:**
  1. Explicitly report `Universal-Brain` (`0.695 -> 0.690` cross; `0.576 -> 0.573` within), `FilterBank_Riemann_Broadband`, and the fixed `CBraMod` CSD result (`C01`) in Section 3.6, documenting `CBraMod`'s unit-normalization under CSD.
  2. Add a 21-ch motor-strip frequency decomposition (`0.3–8 Hz` vs. `8–30 Hz`, raw vs. CSD) demonstrating that the broadband drop comes specifically from `<8 Hz` volume-conducted ocular dipoles rather than `8–30 Hz` Laplacian distortion.

---

### C16 — Missing Paired Inferential Stats, Fisher-$z$ for RT $\rho$, & `N = 8` vs. `N = 40` Non-UB Splits *(R3)*
- **Critique:** (1) Missing paired $t$, $p$, $q_{\mathrm{FDR}}$, and 95% CIs for factorial main effects, EOG regression deltas (and disambiguating `+0.006` cross vs. `+0.013` within on *P3*), `N2pc` EOG drop, and CSD drops; (2) single-trial RT $\rho$ tests should use Fisher-$z$ + BH-FDR; (3) restricting *N170*–*N400* cross-subject comparisons to `N = 8` underpowers the four zero-overlap FMs (`REVE`, `LUNA`, `CBraMod`, `LaBraM`).
- **Stance:** **Partial — Full Stats + Supplementary `N = 40` Non-UB Table; Push Back on `UB` `N = 8`.**
  - *Where we push back:* For `Universal-Brain`, `N = 8` on *N170*–*N400* is mandated by Meta FAIR's own 32/8 pretraining split; evaluating `UB` on the 32 seen subjects would leak pretraining data. We therefore retain `N = 8` strictly for `UB` (with Wilcoxon tests, CIs, and an explicit low-power caveat) while using `P3` and `N2pc` (`N = 40` unseen by all 5 FMs) as our primary high-powered benchmarks.
- **Plan:** Export all factorial/EOG/CSD paired stats into `stats_macros.tex`, switch RT $\rho$ inference in [run_psychophysiology_expansion.py](file:///Users/fulkanjou/EEGFound/benchmark/run_psychophysiology_expansion.py#L761-L764) to Fisher-$z$ + BH-FDR, and add a Supplementary Table reporting full **`N = 40` 5-fold cross-subject CV** on *N170*–*N400* for all zero-overlap FMs and classical/CNN baselines (already saved in `results/erpcore_full40_*.json`).

---

## Section 3 — Secondary Controls, Psychometric Refinements, Discussion & Packaging (P2–P3)

### C17 — `S1` Random-Init Reset Thoroughness / Multi-Seed & `S6` "Spectral Shortcut" Framing *(R2, Mentor)*
- **Critique:** (1) Verify `_reset_weights_randomly` resets all buffers/positional embeddings and run 3 seeds (`12345–12347`) to rule out seed luck; (2) phase-scrambling survival (`0.608–0.631`) reflects real non-phase-locked induced oscillations (alpha ERD / theta ERS), so "spectral shortcut" is overly pejorative.
- **Stance:** **Accept — Control + Terminology Refinement.**
- **Plan:** Audit `_reset_weights_randomly` in [foundation_models.py](file:///Users/fulkanjou/EEGFound/benchmark/foundation_models.py#L50-L66) (ensuring `RevePositionBank` and all custom linear/attention layers reset cleanly), run 3 seeds on *P3* (post-`C02`), and reframe "spectral shortcuts" to **"reliance on non-phase-locked spectral power"** (acknowledging induced oscillations are real neurophysiology while noting coarse patches cannot separate evoked ERPs from induced power).

---

### C18 — Spearman Disattenuation Ceiling (Fig. 5A) & Mixed Y-Axis (Fig. 5B) *(Mentor)*
- **Critique:** Plotting `Textbook ERP (Pz)` at `partial r = 1.000` is circular, and low `Pz` $r_{\mathrm{SB}}$ imposes a Spearman attenuation ceiling ($\sqrt{r_{\mathrm{SB,Pz}} \cdot r_{\mathrm{SB,est}}}$)—meaning `Cross MVPA/Linear+PSD/REVE` (`0.495–0.517`) actually approach disattenuated $r \approx 0.90\text{--}0.95$ with latent P300! Also, Figure 5B mixes Cohen's $d_z$ and $\text{SNR}/\text{SME}$ on one y-axis.
- **Stance:** **Accept — Full Fix.**
- **Plan:** Report disattenuated correlations (for both raw and cleaned `Pz` criterion from `C09`), visually flag `Pz` as the reference anchor rather than a competing point in Figure 5A, and split Figure 5B onto clean twin axes (left: Cohen's $d_z$; right: $\text{SNR}/\text{SME}$).

---

### C19 — Fine-Tuning Budget / `AP-FT` Bottleneck & Surfacing Already-Run Steelman Controls *(Mentor)*
- **Critique:** Explain why single-query attentive-pooling `AP-FT` (`0.789`) trailed frozen spatiotemporal probing (`0.808`) on *P3* (1-query spatial bottleneck + small-$N$ overfitting over 6–12 epochs), and surface the already-computed 8-s context (`s3_context8s_P3`), 2s/4s windows, Shared RobustScaler for `LUNA` (rescuing resting EO/EC), and few-shot learning curves (`s5_fewshot`).
- **Stance:** **Accept — Text + Supplement.** Zero new compute required—these results are already in `results/skeptical_stress_tests.json` and `results/preprocessing_and_other_fms_fairness.json`!
- **Plan:** Add a brief mechanistic explanation of `AP-FT` vs. structured probing in Section 3.1/Discussion, and tabulate all existing steelman fairness controls in the Supplementary Information.

---

### C20 — Generalizing Psychometrics Beyond *P3* *(R1 Minor)*
- **Critique:** Psychometrics ($r_{\mathrm{SB}}$, $\text{SNR}/\text{SME}$, construct validity) are evaluated only on *P3*.
- **Stance:** **Partial — Compact Supplementary Table (Push Back on Full 7-Task Duplication).** Repeating the entire 4-panel psychometric + TGM + topomap suite 7 times would bloat the manuscript without changing conclusions, so we keep *P3* as the main-text deep dive and add a compact Supplementary Table (Table S1) replicating $r_{\mathrm{SB}}$, $d_z$, and $\text{SNR}/\text{SME}$ on *N2pc* and *ERN*.
- **Plan:** Compute $r_{\mathrm{SB}}$, $d_z$, $\text{SNR}/\text{SME}$, and construct validity on *N2pc* (`PO7−PO8`) and *ERN* (`FCz`) locally (~3 min CPU) and include as Table S1.

---

### C21 — Unsupervised EOG Regression, `REVE` `0.5 Hz` HPF & `1–45 Hz` Welch PSD Precision *(R1 Minor, Pre-Flight Audit)*
- **Critique:** Clarify that continuous OLS EOG regression uses zero class labels; note `REVE-Large`'s `0.5 Hz` high-pass already attenuates slow `0.3–0.5 Hz` blink drift relative to `0.1 Hz` `Universal-Brain`; and state explicitly that `extract_bandpower_features` ([baselines.py](file:///Users/fulkanjou/EEGFound/benchmark/baselines.py#L675)) computes six canonical bands spanning **1–45 Hz** (`1–4, 4–8, 8–12, 12–20, 20–30, 30–45 Hz`, cleanly avoiding 50/60 Hz line-noise notches) rather than implying PSD integration up to 75 Hz.
- **Stance:** **Accept — Text Edit.**
- **Plan:** Add these clarifications in Methods (Sections 2.2–2.3) and Results (Section 3.2).

---

### C22 — Expand Skeletal 3-Paragraph Discussion *(Mentor)*
- **Critique:** [main.tex](file:///Users/fulkanjou/EEGFound/paper/main.tex#L221-L228) has only ~480 words of Discussion, omitting key planned sections from [OUTLINE.md](file:///Users/fulkanjou/EEGFound/paper/OUTLINE.md#L64-L70).
- **Stance:** **Accept — Full Fix.**
- **Plan:** Expand Discussion (strict continuous prose, zero bullet lists in body) to include:
  1. **Architectural Roadmap for Next-Gen Psychophysiological FMs** (sub-50 ms / multi-scale patching, dipole-preserving spatial readouts, phase-sensitive pretraining objectives, native pre-stimulus baseline & ocular subspace handling).
  2. **Compact Practical Decision Table (Table 4)** mapping Research Goal → Recommended Pipeline → Mandatory Control → Compute Cost (using logged `ms_per_trial` CPU vs. GPU timings).
  3. **Dedicated Limitations & Boundary Conditions** (explicitly scoping conclusions to brief cognitive ERPs + MI rather than clinical pathology, sleep staging, speech/video decoding, or cross-montage zero-shot transfer; noting unreleased `UB-Large` 308M, fixed fine-tuning budgets, and `N = 8` holdout power on *N170*–*N400*).
  4. **Mandatory Journal Statements** (Data & Code Availability with checkpoint hashes, Ethics/IRB, Conflicts of Interest, Funding, Author Contributions).

---

### C23 — Build Missing Supplementary PDF, Expand `references.bib` & Public Repo Hygiene *(Mentor, Pre-Flight Audit)*
- **Critique:** Line 149 references *"Supplementary stress tests"* that do not yet exist as a compiled Supplement; [references.bib](file:///Users/fulkanjou/EEGFound/paper/references.bib) has only 19 citations; and public release requires pinned checkpoint revision hashes and clean repo hygiene.
- **Stance:** **Accept — Full Fix.**
- **Plan:**
  1. Assemble `paper/supplement.tex` / `supplement.pdf` from existing + updated JSONs (full 7-task TOST/FDR/BF/ECE/Brier table, `2×2×2` factorial cell tables, preprocessing ladder `P1–P7`, FM steelman controls from `C19`, `N = 40` non-UB *N170*–*N400* cross-subject table, 5-task contamination audit, pink-noise & sparse-montage sweeps, *N2pc*/*ERN* psychometrics, and exact HuggingFace checkpoint commit hashes).
  2. Expand [references.bib](file:///Users/fulkanjou/EEGFound/paper/references.bib) to ~45–55 balanced references across EEG methods (Perrin 1989; Kayser & Tenke 2006/2015; Gratton 1983; Schlögl 2007; Haufe 2014; Rouder 2009; Benjamini & Hochberg 1995; Blankertz 2008/2011; Gramfort 2013; MOABB) and EEG FMs / ML (Banville et al. 2026; BENDR; BIOT; EEGPT; NeuroLM; Kumar 2022 LP-FT; Hu 2022 LoRA; Rahimi & Recht 2007).
  3. Before publishing the companion GitHub repo, exclude unrelated workspace files (e.g., [kyle_reply_yuri_hotelling.md](file:///Users/fulkanjou/EEGFound/kyle_reply_yuri_hotelling.md)) and include pinned environment metadata (`requirements.txt` / checkpoint hashes).

---

### C24 — Figure Polish: Universal `±SEM` Whiskers & Fixed Classical Baseline in Fig. 1C *(Mentor)*
- **Critique:** Several panels lack `±SEM` whiskers (Figs. 2A–C, 3A–C, 4D within, 6A, 6C), and Figure 1C plots `max(classical)` across baselines, which a sharp reviewer will call cherry-picking.
- **Stance:** **Accept — Full Fix.**
- **Plan:** Save `per_subject_auroc` everywhere, add `±SEM` error bars consistently across all bar panels in [make_paper_figures.py](file:///Users/fulkanjou/EEGFound/paper/make_paper_figures.py), and replace `Best Classical (max)` in Figure 1C with a fixed named zero-pretraining baseline (`Matched Linear + PSD`, plus `EEGNet` once `C08` is complete).

---

### C25 — Title Tightening, Venue Selection & Pre-Submission Outreach *(Mentor)*
- **Critique:** Tighten the vague title tail (*"Across ERP CORE and Non-ERP Paradigms"* → *"Pretraining, Preprocessing, or Projection? A Mechanistic and Psychometric Audit of Open EEG Foundation Models"*), target ***Imaging Neuroscience*** (diamond/low-APC OA, bridges EEG + NeuroAI) or ***Psychophysiology*** paired with a simultaneous **bioRxiv + arXiv (`q-bio.NC` / `cs.LG`)** preprint, and send a polite pre-submission heads-up to the checkpoint authors (`Banville/King`, `REVE`, `LUNA`, `CBraMod`, `LaBraM`).
- **Stance:** **Accept — Strategic Plan.**
- **Plan:** Adopt the tightened title after P0–P2 fixes are complete, compile preprint + Supplement, send collegial verification emails to the five FM author teams, and submit to *Imaging Neuroscience* or *Psychophysiology*.

---

## Execution Roadmap & Compute Split (3 Stages)

> **Data Locality Note:** Locally, only *P3* has all 40 subjects (*N2pc*: 34, *N170*: 16, *ERN*: 12; *MMN*/*N400* reside on Vulcan `/scratch/kylemath/EEGFound/data/erp_core`). Stage 1 (Vulcan L40S) and Stage 2 (Local CPU/MPS) will therefore run **in parallel**.

1. **Stage 1 — P0/P1 Code Fixes & Vulcan L40S Array Submission:**
   - Patch `C02` (exact PyTorch GPU/CPU primal L-BFGS $L_2$ logistic regression replacing `TruncatedSVD(512)` + strict subject-grouped inner CV in `_exact_l2_logreg_fit_predict`, `_train_eegnet_fold`, and `evaluate_attentive_probe`).
   - Patch `C08` (`EEGNet` input-matched + `N = 8` held-out `Matched xDAWN` and `EEGNet`), `C03` (`CBraMod LP-FT` & `UB AP-FT` on EOG-regressed *N2pc*), `C12` (30-ch LOCO input-channel occlusion on *P3*), `C14` (`FM + CAR` & `FM + Pre-stimulus Baseline` on *P3* and *N170*), `C17` (reset audit + 3-seed `S1` random-init), `C05` (`N = 40` *P3* scaling curve—after verifying smaller checkpoints in Vulcan's offline `hf_cache`), and `C20` (compact *N2pc*/*ERN* psychometric summary).
   - Sync code to Vulcan (`/scratch/kylemath/EEGFound`) and launch the SLURM L40S jobs (`scripts/vulcan_erpcore_array.slurm` + follow-up job).
2. **Stage 2 — Local EEGBCI `N = 30` & `P3` Psychophysiology Runs (Parallel with Stage 1):**
   - Fix `C01` (`"mul_1e4"` → `"scale_100uv"` for `CBraMod` on `motor21_csd`), `C05` (upgrade Fig. 6A full-cap EEGBCI audit to `N = 30`), and `C15` (21-ch `0.3–8 Hz` vs. `8–30 Hz` CSD band decomposition).
   - Fix `C04` (`decision_function()` replacing `1e-6` `predict_proba` clipping + unified *P3* canonical cache), `C09` (`Cleaned Textbook ERP` baseline), `C10` (`P3` pre-response `0..350/400 ms` & RT-matched controls), `C11` (unit-norm fixed-$C$ within-subject control), `C16` (Fisher-$z$ RT $\rho$ + BH-FDR + full paired stats), and `C18` (Spearman disattenuation).
3. **Stage 3 — Sync Results, Macros, Figures, Manuscript & Supplement:**
   - Retrieve updated JSONs from Vulcan; update [build_stats_macros.py](file:///Users/fulkanjou/EEGFound/paper/build_stats_macros.py) (`C06`, `C08`, assert Table 1 == Table 2 on *P3*, zero hardcoded numbers in `main.tex`).
   - Regenerate Figures 1–6 via [make_paper_figures.py](file:///Users/fulkanjou/EEGFound/paper/make_paper_figures.py) (`C18` twin-axis Fig. 5B, `C24` universal `±SEM` whiskers & fixed Fig. 1C baseline, `C12` harmonized LOCO topomaps, `C03` *N2pc* + *P3* Fig. 1D).
   - Update [references.bib](file:///Users/fulkanjou/EEGFound/paper/references.bib) (`C07`, `C23`), expand [main.tex](file:///Users/fulkanjou/EEGFound/paper/main.tex) (`C13`, `C19`, `C21`, `C22`, `C25`), compile `paper/main.pdf` and `paper/supplement.pdf` (`C23`), and audit public repo cleanliness (`C23`).
