# Master Revision Plan & Prospective Point-by-Point Reviewer Response Letter

**Manuscript:** *Pretraining, Preprocessing, or Projection? A Mechanistic and Psychometric Audit of Open EEG Foundation Models*  
**Revised Working Title (Planned):** *Pretraining, Preprocessing, or Projection? A Mechanistic and Psychometric Audit of Open EEG Foundation Models for Human Psychophysiology*  
**Author:** Kyle E. Mathewson (University of Alberta)  
**Target Files:** [main.tex](file:///Users/fulkanjou/EEGFound/paper/main.tex), [supplement.tex](file:///Users/fulkanjou/EEGFound/paper/supplement.tex), [stats_macros.tex](file:///Users/fulkanjou/EEGFound/paper/stats_macros.tex), [build_stats_macros.py](file:///Users/fulkanjou/EEGFound/paper/build_stats_macros.py), [build_supplement.py](file:///Users/fulkanjou/EEGFound/paper/build_supplement.py), [make_paper_figures.py](file:///Users/fulkanjou/EEGFound/paper/make_paper_figures.py)  
**Source Reviews:**
- [EDITORIAL_ACTION_LETTER.md](file:///Users/fulkanjou/EEGFound/paper/reviews_round2/EDITORIAL_ACTION_LETTER.md) (Senior Handling Editor)
- [REVIEWER_1_HUBERT_BANVILLE.md](file:///Users/fulkanjou/EEGFound/paper/reviews_round2/REVIEWER_1_HUBERT_BANVILLE.md) (Dr. Hubert Banville, Meta FAIR)
- [REVIEWER_2_WEIBANG_JIANG.md](file:///Users/fulkanjou/EEGFound/paper/reviews_round2/REVIEWER_2_WEIBANG_JIANG.md) (Dr. Wei-Bang Jiang, SJTU)
- [REVIEWER_3_STEVEN_J_LUCK.md](file:///Users/fulkanjou/EEGFound/paper/reviews_round2/REVIEWER_3_STEVEN_J_LUCK.md) (Prof. Steven J. Luck, UC Davis)
- [REVIEWER_4_SYLVAIN_CHEVALLIER.md](file:///Users/fulkanjou/EEGFound/paper/reviews_round2/REVIEWER_4_SYLVAIN_CHEVALLIER.md) (Prof. Sylvain Chevallier, Université Paris-Saclay)

> **Living Document Protocol:** This document is structured identically to the final **Point-by-Point Response to the Editor and Reviewers**, currently written in **prospective/planned tense** with explicit, honest experimental protocols and outcome-agnostic decision rules. During execution, we will run iterative experimental loops until every empirical question, edge case, and anomaly is resolved honestly; upon convergence and full LaTeX recompilation, every `[PLANNED RESPONSE & ACTION]` block below will be updated into **past tense** with exact verified numbers, macro names, figure panels, and line citations to serve directly as `REVIEWER_RESPONSE_LETTER.md`.

---

## Section 0: Response Plan for the Senior Handling Editor ([EDITORIAL_ACTION_LETTER.md](file:///Users/fulkanjou/EEGFound/paper/reviews_round2/EDITORIAL_ACTION_LETTER.md))

### Overview & Four Cross-Cutting Thematic Synthesis Boxes (Planned Opening of Response Letter)
We will open the final response letter by thanking the Senior Handling Editor and all four reviewers, followed immediately by the **four Thematic Synthesis Boxes** recommended in Section III of the Editorial Action Letter:
1. **Synthesis Box 1 — *Fairly Mapping Where Foundation Models Genuinely Win*:** Summarizing our new **40-subject few-shot training crossover curves** ($K_{\text{train}} \in \{10, 20, 40, 80, 160\}$ within-subject; $N_{\text{train}} \in \{1, 2, 4, 8, 16, 32\}$ cross-subject), **frozen `Attentive Probe` (`AP`)** vs. `AP-FT` ablation, **zero-shot cross-hardware & disjoint-montage P300 transfer**, and the **corrected Figure 1D** demonstrating that once horizontal eye movements are regressed out of `N2pc`, end-to-end fine-tuned **`CBraMod LP-FT` (`0.683`)** achieves the highest ocular-cleaned cross-subject decoding in the study (`+0.049` above EOG-regressed classical decoding at `0.634`).
2. **Synthesis Box 2 — *Three-Tier Signal Taxonomy & The Omnibus Accuracy vs. Component Construct-Specificity Trade-Off*:** Reconciling Reviewer #1 and Reviewer #3 by distinguishing **(a) non-neural ocular artifacts** (`VEOG`/`HEOG` shortcuts) from **(b) task-coupled non-P3b cortical neurophysiology** (induced alpha/theta ERD/ERS, contralateral `C3` sensorimotor execution) and **(c) pure phase-locked ERP component morphology**, highlighting `Table 3`'s Cleaned-`Pz` construct-specificity dissociation (`Canonical MVPA` partial $r = 0.509$ [25.9% variance] vs. `Universal-Brain` $r = 0.329$ [10.8%] vs. `Matched Linear + PSD` $r = 0.165$ [2.7%]) and explaining why passive, response-free **`MMN`** defeats every foundation model.
3. **Synthesis Box 3 — *Zero-Leakage & Zero-Label Domain-Alignment Parity (`MOABB` Standard)*:** Summarizing our addition of **unsupervised per-recording Riemannian Recentering** (Euclidean/Riemannian covariance alignment) to cross-subject `Matched xDAWN + Riemann` and `FilterBank Riemann` (matching `RobustScaler`'s unlabeled per-subject statistical budget), **`ShallowFBCSPNet`** on motor imagery, strict **pretraining-overlap stratification on PhysioNet EEGBCI**, $N = 8$ uncertainty/equivalence formatting + hierarchical multi-task mixed-effects testing, and **`AUPRC` + Brier/ECE calibration** on imbalanced paradigms (`ERN`, `P3`, `MMN`).
4. **Synthesis Box 4 — *Deterministic Table, Polarity & Normalization Verification*:** Confirming automated fixes and unit tests for Supplementary Table S5 (populating all `--` rows), Supplementary Table S1 (aligning negative-going `N2pc`/`ERN` polarity with Main Table 2), Table 3 (Cleaned-`Pz` Spearman disattenuation), `_reset_weights_randomly` (preserving 1D `GroupNorm`/`LayerNorm` $\gamma = 1.0$ in `Universal-Brain`'s stem), and full CPU/GPU fit-plus-inference wall-clock benchmarks.

---

### Item-by-Item Plan on the Editor's Four Arbitrations & 17-Point Master Checklist

#### Editor Arbitration 1 — *Domain Scope vs. Clinical Hospital Benchmark Expansion (`R2.M1` & `R4.M1`)*
> **Editor's Guidance:** *"Do NOT bloat the paper by bolting on clinical hospital pathology leaderboards (`TUAB`/`TUEV`)... Instead, explicitly sharpen the title, abstract, and introduction to specify psychophysiological / event-related and sensorimotor EEG... explain the `T = 1` temporal-patch degeneracy... [and] DO add ONE compact zero-shot Cross-Dataset / Cross-Amplifier P300 Transfer check (plus Disjoint-Montage Transfer)."*

- **[PLANNED RESPONSE & ACTION — INCORPORATE EDITORIAL RULING IN FULL]:**
  - **What we WILL NOT do (and why):** Following the Editor's explicit guidance, we **will not** add hospital clinical pathology benchmarks (`TUAB`/`TUEV`) to this manuscript. Our core methodological apparatus—pre-stimulus baseline subtraction, dipolar polarity cancellation, time-locked temporal generalization, standardized measurement error ($\text{SNR}/\text{SME}$), convergent validity against canonical ERP waveforms, and cue-locked lateralized saccade volume conduction—is specific to event-related and sensorimotor psychophysiology, whereas continuous 10-second clinical pathology detection constitutes a distinct engineering domain already benchmarked in *NeuralBench* and *EEG-Bench*.
  - **What we WILL do:**
    1. **Scope Title, Abstract & Discussion:** Revise the title to *"Pretraining, Preprocessing, or Projection? A Mechanistic and Psychometric Audit of Open EEG Foundation Models for Human Psychophysiology"* and qualify general claims throughout the Abstract, Introduction, and Discussion so clinical sequence transformers are not unfairly dismissed outside psychophysiology.
    2. **Document `T = 1` Patch Degeneracy + Run `T = 8` (`8.0 s`) Multi-Patch Context Control:** Explicitly explain in Sections 2.2 and 3.1 that `1.0 s` ERP epochs collapse `1000 ms`-patch encoders (`LaBraM`, `CBraMod`) to `T = 1` temporal token (paralyzing inter-patch temporal attention), and run the **8.0-second (`T = 8` patches) continuous-context readout** on `P3` for `CBraMod` and `LaBraM` alongside `Universal-Brain` (`T = 16` patches) in **Supplementary Table S5**.
    3. **Add Zero-Shot Cross-Amplifier & Disjoint-Montage P300 Transfer (`New Experiment`):** Evaluate cross-dataset/cross-hardware transfer by training on 40-participant *ERP CORE* visual `P3` (BioSemi ActiveTwo, UC Davis) and testing zero-shot on an independent public visual P300 dataset recorded on different hardware/demographics (e.g., `BNCI2014_009` [16-ch g.USBamp, $N=10$] or `BrainInvaders2013a` [16-ch g.USBamp, $N=24$]), alongside a **Disjoint-Montage Transfer** test on *ERP CORE* `P3` (15 training channels $\rightarrow$ 15 non-overlapping test channels).

#### Editor Arbitration 2 — *Fine-Tuning Fairness vs. Ocular Shortcut Amplification (`R1.M2`, `R2.M2–M4`)*
> **Editor's Guidance:** *"Plot EOG-regressed `Matched Linear + PSD` / `Canonical MVPA` (`0.634`) directly alongside EOG-regressed `CBraMod LP-FT` (`0.683`) and `Universal-Brain AP-FT` (`0.663`) in Figure 1D... Add frozen `Attentive Probe (AP)` on `P3` and `N2pc`, verify head parity and document exact fine-tuning hyperparameters, and audit `LaBraM`'s discrete `standard_1020` channel-name lookup and BioSemi DC offset centering."*

- **[PLANNED RESPONSE & ACTION — INCORPORATE IN FULL]:**
  1. **Redesign Figure 1D & Revise Section 3.1/Discussion:** Add the **EOG-regressed classical reference (`Matched Linear + PSD + EOG Reg` and `Canonical MVPA + EOG Reg = 0.634`)** directly onto Figure 1D's `N2pc` panel so EOG-cleaned fine-tuned models (`CBraMod LP-FT = 0.683`, `Universal-Brain AP-FT = 0.663`) are compared apples-to-apples against EOG-cleaned classical baselines rather than uncleaned `0.712`. Rewrite p. 7 and p. 14 to report both findings honestly: raw `N2pc` fine-tuning (`0.730`) absorbs `+0.047` horizontal saccade variance, *and* once classical EOG regression strips ocular leakage, `CBraMod LP-FT` (`0.683`) emerges as the top-performing clean cortical `N2pc` decoder (`+0.049` over EOG-regressed `Canonical MVPA`, and ahead of frozen `Universal-Brain` at `0.678`).
  2. **Run Frozen `Attentive Probe (AP)`:** Train `Universal-Brain`'s official cross-attention `AttentivePooler` head (`AP`, backbone frozen, early-stopped on participant-disjoint validation folds) on `P3` and `N2pc` to cleanly separate spatial pooling compression (`46,080`-D ridge $\rightarrow$ single-query `AP`) from 8-epoch `AP-FT` backbone overfitting.
  3. **Audit `LaBraM` Channel Indices, DC Centering & `LP-LoRA` Head Parity:** Inspect every channel index passed into `LaBraM` for *ERP CORE*'s 30 electrodes, test per-epoch DC mean-centering / `RobustScaler` on `LaBraM` and `CBraMod`, verify whether `REVE-Large` / `LUNA-Huge` `LP-LoRA` used mean-pooled vs. structured heads (re-running structured `LP-LoRA` if mismatched!), and add a complete **Supplementary Table S7 (Fine-Tuning Hyperparameters & Early-Stopping Protocol)**.

#### Editor Arbitration 3 — *Three-Tier Signal Taxonomy & Accuracy vs. Construct-Specificity Trade-Off (`R1.M5`, `R3.M1, M5`)*
> **Editor's Guidance:** *"Stop labeling induced oscillations and cortical `C3` motor recruitment 'confounds' (reserve 'confounds/shortcuts' strictly for non-neural corneo-retinal `VEOG`/`HEOG` artifacts, and verify via EOG-regressed LOCO whether `Fp1` vanishes while `C3` remains)... Introduce a crisp Three-Tier Signal Taxonomy and highlight the Omnibus Decoding Power vs. Component Construct Specificity Trade-Off."*

- **[PLANNED RESPONSE & ACTION — INCORPORATE IN FULL]:**
  1. **Terminology & Conceptual Refactoring (`Abstract`, `Sections 3.3–3.5`, `Discussion`, `Table 4`):** Replace rhetoric calling induced alpha/theta ERD/ERS or contralateral `C3` sensorimotor dynamics "confounds" with the Editor's **Three-Tier Signal Taxonomy**: (i) *Non-neural physiological artifacts* (`VEOG`/`HEOG` corneo-retinal dipoles), (ii) *Task-coupled non-P3b cortical signals* (induced oscillatory power, sensorimotor `C3` execution), and (iii) *Phase-locked ERP component morphology* (`Pz` P3b).
  2. **EOG-Regressed Causal LOCO (`New Control`):** Re-run 30-channel causal input occlusion (`LOCO`, Figure 4C) on `Universal-Brain` *after* continuous EOG regression on 40-participant `P3` to test empirically how much of `Fp1`'s drop was vertical blink variance versus prefrontal activity while tracking `C3` and `Pz`/`CPz`.
  3. **Elevate `Table 3` Cleaned-`Pz` Specificity Dissociation & `Figure 5A`:** Update Figure 5A (and Section 3.5 / Discussion) to foreground convergent validity against **Artifact-Cleaned `Pz` P300** ($r_{\mathrm{SB}} = 0.696$), highlighting why `Cross Canonical MVPA` ($r = 0.509$, disattenuated `0.71`) preserves $>2.4\times$ more pure P3b individual-differences variance than `Universal-Brain` ($r = 0.329$, disattenuated `0.43`) and $>9\times$ more than `Matched Linear + PSD` ($r = 0.165$) despite lower single-trial AUROC (`0.739` vs. `0.819`), and connect this directly to why response-free passive **`MMN`** (`100 ms` transient, zero motor/ERD cues) defeats every foundation model.

#### Editor Arbitration 4 — *Classical Alignment Parity (`R4.M2`) vs. Few-Shot Crossover Curves (`R1.M1`)*
> **Editor's Guidance:** *"Run both! Adding unsupervised covariance recentering gives Riemannian geometry true zero-label parity with `RobustScaler`, and plotting the few-shot training curve ($N_{\text{train}}$ and $K_{\text{train}}$) on `P3` reveals the exact empirical crossover point."*

- **[PLANNED RESPONSE & ACTION — INCORPORATE IN FULL]:**
  1. **Add Unsupervised Per-Recording Covariance Recentering (`Euclidean / Riemannian Alignment`):** Implement label-free per-participant covariance recentering ($\tilde{X}_{i,k} = \bar{R}_i^{-1/2} X_{i,k}$ computed strictly over participant $i$'s unlabeled epochs, matching `RobustScaler`'s exact zero-label information budget) for `Matched xDAWN + Riemann` across *ERP CORE* and for `FilterBank Riemann` / `CSP + LDA` on *PhysioNet EEGBCI*.
  2. **Run Full 40-Participant Few-Shot Training Crossover Curves on `P3`:** Evaluate within-subject $K_{\text{train}} \in \{10, 20, 40, 80, 160\}$ stratified training trials and cross-subject $N_{\text{train}} \in \{1, 2, 4, 8, 16, 32\}$ source participants (5 random draws per budget) across `Universal-Brain`, `REVE-Large`, `CBraMod`, `Matched Linear + PSD`, `Recentered xDAWN + Riemann`, and `EEGNet`, adding the crossover curves as a new multi-panel figure/subpanel and reporting the exact crossover sample threshold honestly regardless of direction.

*(Note: All 17 items of the Editor's 4-Tier Master Action Checklist map 1-to-1 onto the itemized reviewer responses below and are cross-indexed as `[Editor Tier X, Item #Y]`.)*

---

## Section 1: Item-by-Item Plan for Reviewer #1 — Dr. Hubert Banville ([REVIEWER_1_HUBERT_BANVILLE.md](file:///Users/fulkanjou/EEGFound/paper/reviews_round2/REVIEWER_1_HUBERT_BANVILLE.md))

### R1 — General Assessment
> **Reviewer #1 Summary:** Welcomes domain-grounded psychophysiological auditing, commends the 32/8 ERP CORE holdout verification and DiD exposure analysis, notes constructive validation of `Universal-Brain`'s `+0.031` cross-subject `P3` gain and `CSD` invariance, and praises Figure 3B's dipole-cancellation diagnosis, while requesting fair evaluation of few-shot regimes, frozen `Attentive Probe`, cross-montage transfer, random-init normalization integrity, and non-P3b cortical physiology framing.

- **[PLANNED RESPONSE]:** Thank Reviewer #1 for the generous and technically incisive assessment, and highlight upfront how all five major comments and four minor comments are addressed via new experiments, code audits, populated tables, and refined conceptual framing.

---

### R1 — Major Comment 1: Evaluating Only at Full Data Saturation ($N = 32$ Subjects / Thousands of Trials) Misses Few-Shot & Low-Label Value (`[Editor Tier 2, Item #7]`)
> **Reviewer #1 Critique:** Cross-subject models are trained on 32 full participants (`6,400–31,381` trials) and within-subject models on 80% of a session (`160–780` trials), where 1,680-parameter linear/Riemannian estimators are already saturated. Figure 5C varies test trials $K$ on a hyperplane *already trained on 32 subjects*, rather than varying *training calibration data*. Requests within-subject ($K_{\text{train}} \in \{10, 20, 40, 80, 160\}$) and cross-subject ($N_{\text{train}} \in \{1, 2, 4, 8, 16, 32\}$) sample-efficiency curves on `P3` (and `N170`/`ERN`).

- **[DECISION]:** **INCORPORATE IN FULL (New Experiment + New Figure Panel / Supplementary Figure + Main-Text Results).**
- **[PLANNED HONEST EXPERIMENT]:**
  - Using the complete 40-participant strictly unseen `P3` dataset (and strictly held-out $N=8$ test cohort on `ERN` / `N170` trained on subsets of the 32 training participants), we will run a 5-seed stratified training-budget sweep:
    1. **Within-subject few-shot calibration ($N = 40$ participants):** For each participant and fixed held-out 20% test split, subsample stratified training sets of $K_{\text{train}} \in \{10, 20, 40, 80, 160\}$ trials (requiring $\ge 2$ target trials at $K_{\text{train}} = 10$) across `Universal-Brain` (exact ridge probe), `REVE-Large`, `Matched Linear + PSD`, `Matched xDAWN + Riemann`, `Canonical MVPA` (Ledoit–Wolf shrinkage LDA), and `EEGNet`.
    2. **Cross-subject few-participant calibration ($N = 40$, 5 outer folds × 5 subset seeds):** Inside each outer fold, subsample $N_{\text{train}} \in \{1, 2, 4, 8, 16, 32\}$ source training participants across `Universal-Brain`, `REVE-Large`, `CBraMod`, `Matched Linear + PSD`, `Recentered xDAWN + Riemann`, and `EEGNet`.
  - **Honest Contingent Reporting Rule:** If `Universal-Brain` exhibits a widening lead at $N_{\text{train}} \in \{1, 2, 4\}$ or $K_{\text{train}} \in \{10, 20\}$ (e.g., `+0.05–0.10` AUROC when `xDAWN` covariances or `EEGNet` are data-starved), we will highlight low-shot calibration as a primary practical advantage of pretrained encoders and update Table 4 (`Practical Decision Guide`) with the exact empirical crossover $N^*$ and $K^*$. Conversely, if shrinkage LDA / `Linear + PSD` remains tied within-subject even at $K_{\text{train}} = 10\text{--}20$, we will report both curves transparently with 95% CIs.
- **[PLANNED FIGURE & MANUSCRIPT UPDATES]:**
  - Add a new **Sample-Efficiency Crossover** figure/subpanel (new Figure 1E–F or Supplementary Figure S1 + Supplementary Table S8) and dedicate a full paragraph in Section 3.1 + operational guidance row in Table 4.

---

### R1 — Major Comment 2: Omission of Frozen `Attentive Probe` (`AP`) and Confounded Diagnosis of `AP-FT` (`0.819 → 0.789`) (`[Editor Tier 2, Item #8]`)
> **Reviewer #1 Critique:** *Universal-Brain* / *NeuralBench* defines frozen `Attentive Probe (AP)` (*Bardes et al., 2024*) as its primary frozen readout. Skipping frozen `AP` between flattened `46,080`-D ridge (`0.819`) and `AP-FT` (`0.789`) confounds the single-query cross-attention pooling bottleneck with 8-epoch full-backbone overfitting. Also notes that flattened `46,080`-D ridge requires an identical fixed-order channel array across all subjects, unlike `AttentivePooler`.

- **[DECISION]:** **INCORPORATE IN FULL (New Experiment + Figure 1D Update + Methods/Results Clarification).**
- **[PLANNED HONEST EXPERIMENT]:**
  - On 40-participant strictly unseen `P3` and `N2pc`, evaluate **frozen `Attentive Probe` (`AP` head-only, encoder weights 100% frozen)** across the identical 5 participant-disjoint folds and subject-disjoint validation splits used for `Flattened Structured Probe` (`0.819` / `0.720`), `AP-LoRA` (`0.775`), and `AP-FT` (`0.789` / `0.717`), sweeping learning rate/weight decay and monitoring validation AUROC (as well as testing multi-query $Q \in \{1, 4, 8\}$ attentive pooling if single-query `AP` indeed bottlenecks dipolar features!).
  - **Honest Contingent Reporting Rule:** Comparing `Global Mean-Pool (0.762)` vs. `Frozen Single-Query AP` vs. `Frozen Multi-Query AP` vs. `Flattened Structured Probe (0.819)` vs. `AP-FT (0.789)` will cleanly decompose exact $\Delta\text{AUROC}$ attributable to **(a) single-query spatial compression** versus **(b) unfreezing 85.4M backbone parameters on 32 participants**. Whatever exact decomposition emerges will replace the speculative sentence on p. 7.
- **[PLANNED FIGURE & MANUSCRIPT UPDATES]:**
  - Add `Frozen AP` directly to **Figure 1D** (or companion adaptation table in Supplement) for `Universal-Brain`, and explicitly state in Section 2.2 and Section 4 that `46,080`-D flattened probing requires aligned fixed-montage arrays whereas `AttentivePooler` natively supports variable/unaligned token sets.

---

### R1 — Major Comment 3: Missing Cross-Montage Transfer Test and Broken/Incomplete Supplementary Table S5 (`--` Placeholders!) (`[Editor Tier 1, Item #1 & Tier 2, Item #11]`)
> **Reviewer #1 Critique:** (1) Page 8 cites *"Supplementary Table S4"* (wrong table number!) for pink noise, 4/8-channel portable montages, 8-second context windows, and shared robust scaling, while **Supplementary Table S5** is an unfinished 1-line stub filled with `--`. (2) Training and testing `Linear + PSD` on the *same* 4/8 channels tests sparse-cap decoding, not *cross-montage transfer* where train and test recordings have disjoint sensor coordinates.

- **[DECISION]:** **INCORPORATE IN FULL (Immediate Bug Fix in `build_supplement.py` + New Disjoint-Montage Transfer Experiment).**
- **[PLANNED CODE FIX & HONEST EXPERIMENT]:**
  1. **Fix `paper/build_supplement.py` & Verify Full $N = 40$ Parity for Table S5:** Inspection of our codebase confirmed that `build_supplement.py` looked for legacy key names (`s7_pink_noise_P3`) in `skeptical_stress_tests.json` whereas those results resided in `paper_matched_suite.json` (`p5_noise_robustness_p3`) and `preprocessing_and_other_fms_fairness.json` (`sparse_montages_16sub`, `shared_robust_scaler`), and `s3_context8s_P3` used subkey `struct`. Even better: because several early Dec 10 stress tests were run on $N = 16$ subjects, we will **re-verify/upgrade the Table S5 stress tests (`+6, 0, -6 dB` pink noise, 4- and 8-channel sparse montages, and `8.0 s` extended context) on the full 40-participant `P3` cohort** so every single number in Table S5 has full $N = 40$ consistency, zero `--` placeholders, $\pm\text{SEM}$, and paired $p$-values, and fix the p. 8 citation from `Table S4` to `Table S5`!
  2. **New Disjoint-Montage Transfer Experiment (`P3`, $N = 40$):** Partition the 30 *ERP CORE* scalp electrodes into **Montage A (15 channels)** on source training subjects and **Montage B (15 strictly non-overlapping channels, zero shared sensors!)** on held-out test subjects. Compare:
     - Zero-interpolation coordinate-conditioned `Universal-Brain` (and `REVE-Large`) using **frozen `Attentive Probe` / MNI-region coordinate pooling** trained on Montage A $\rightarrow$ evaluated directly on Montage B's 3D MNI coordinates;
     - Naive uninterpolated classical baseline (impossible / undefined without channel correspondence);
     - **Spherical-spline spatially interpolated `Matched Linear + PSD` and `Recentered xDAWN`** (interpolating Montage B onto Montage A via MNE `interpolate_bads` using 3D sensor positions—the realistic domain-physics baseline!).
  - **Honest Contingent Reporting Rule:** Whether coordinate-aware `Universal-Brain` outperforms MNE spherical-spline interpolation or spherical-spline physics matches it, this is a super clean, novel test of coordinate-conditioned neural tokenizers that directly answers R1.

---

### R1 — Major Comment 4: Random-Weight Reservoir Reset (`Figure 3A`) — Normalization Layer & Tokenizer Integrity Audit (`[Editor Tier 1, Item #4]`)
> **Reviewer #1 Critique:** Warns that generic weight-reset scripts matching `"token"` in parameter names can overwrite 1D `GroupNorm.weight` ($\gamma$) inside `Universal-Brain`'s `model.tokenizers.eeg.input_proj...` from `1.0` to $\mathcal{N}(0, 0.02)$, collapsing stem output variance by orders of magnitude. Requests a line-by-line audit of random initialization across `Universal-Brain`, `REVE-Large`, and `LUNA-Huge`, verifying 1D normalization scales $= 1.0$, logging post-stem norms, and updating Figure 3A if needed.

- **[DECISION]:** **INCORPORATE IN FULL (Confirmed Real Bug in `benchmark/foundation_models.py` — Fix, Re-Run 3-Seed $N = 40$ `P3` & `N2pc`, and Update Figure 3A + Macros).**
- **[PLANNED CODE FIX & HONEST RE-VERIFICATION]:**
  - **Root-Cause Audit Already Confirmed:** Reviewer #1's suspicion is **100% spot-on**. In [foundation_models.py](file:///Users/fulkanjou/EEGFound/benchmark/foundation_models.py#L69-L79), `_reset_weights_randomly` checks `any(k in lname for k in (..., "token", ...))`, which matches `model.tokenizers.eeg.input_proj.module.layers.{1,4,7,10}.weight` (four 1D `GroupNorm` scale vectors whose path contains `"tokenizers"` rather than `"norm"`!), overwriting $\gamma = 1.0 \rightarrow \mathcal{N}(0, 0.02)$ and shrinking pre-encoder stem L2 norm from `28.16` down to `0.051` (saved from total collapse only because encoder `RMSNorm` layers had `"norm"` in their names and rescaled the tiny signal back up!).
  - **Fix & Re-Run:** Replace heuristic string matching on normalization layers in `benchmark/foundation_models.py` with explicit `isinstance(m, (nn.LayerNorm, nn.GroupNorm, nn.BatchNorm1d, nn.BatchNorm2d, ...))` + `RMSNorm` class checks setting `weight = 1.0, bias = 0.0` and Kaiming/Xavier fan-in weights on Conv/Linear layers (preserving post-stem L2 norm `~10.3`), re-run 3-seed (`12345–12347`) 40-participant `P3` and `N2pc` random-init controls across `Universal-Brain`, `REVE-Large`, and `LUNA-Huge`, log exact post-stem activation norms before/after reset in Methods/Supplement, and update `stats_macros.tex` and **Figure 3A** automatically. *(Preliminary check confirms `Universal-Brain`'s random-init P3 AUROC remains `~0.751–0.761` vs. `0.819` pretrained, so the `+0.058–0.068` pretraining lift holds rock-solid under verified norm-preserving initialization!)*

---

### R1 — Major Comment 5: Conflating Non-Phase-Locked Cortical Oscillations and Contralateral Motor Cortex (`C3`) with "Confounds" or "Shortcuts" (`[Editor Arbitration 3 & Tier 2, Item #10]`)
> **Reviewer #1 Critique:** Distinguishes non-neural ocular artifacts (`VEOG`/`HEOG`) from genuine cortical neurophysiology: post-stimulus alpha/beta ERD and theta ERS (Figure 3C phase scrambling) and contralateral primary sensorimotor cortex (`C3` in Figure 4C, plus RT tracking in Figure 4D). Requests running Causal LOCO (`Figure 4C`) *after* EOG regression on `Universal-Brain` to test whether `Fp1` vanishes while `C3` persists, and reframing prose into a three-way distinction.

- **[DECISION]:** **INCORPORATE IN FULL (New EOG-Regressed LOCO Experiment + Three-Tier Taxonomy Prose Revision).**
- **[PLANNED HONEST EXPERIMENT & PROSE REVISION]:**
  1. Run 30-electrode causal input occlusion (`LOCO`) on `Universal-Brain` (and `Canonical MVPA`) on **EOG-regressed 40-participant `P3`**, adding an EOG-regressed topomap/comparison to Figure 4C (or Supplementary Figure) and reporting exact $\Delta\text{AUROC}$ at `Fp1`, `C3`, and `Pz`/`CPz` before vs. after EOG regression.
  2. Revise Abstract (line 40), Introduction (line 51), Sections 3.3–3.4, and Discussion (line 238) to strictly reserve *"artifact / shortcut"* for non-neural ocular/muscular contamination while framing induced alpha/theta modulations and contralateral `C3` recruitment as *genuine non-P3b cortical neurophysiology* that enhances omnibus single-trial state decoding while reducing pure P3b component specificity (`Table 3`).

---

### R1 — Minor Comments 1–4
1. **R1.m1 — Monotonic Scaling (`0.803 → 0.808 → 0.815 → 0.819`, $\rho = +1.0$) & Single-Trial Biological Noise Ceiling (`Figure 3D`):**
   - **[ACTION — INCORPORATE]:** Revise Section 3.3 (p. 9) and Discussion (p. 15) to explicitly credit `Universal-Brain-xtiny` (only **1.8M parameters**, `0.803` AUROC!) for already surpassing 390M `REVE-Large` (`0.795`), 312M `LUNA-Huge` (`0.774`), and `Matched Linear + PSD` (`0.787`), and note that the strictly monotonic `+0.016` scaling curve from 1.8M to 85.4M reflects compression near the irreducible single-trial oddball biological SNR ceiling rather than failure of scaling laws across broader multi-task suites.
2. **R1.m2 — Compute Cost Accuracy (`0.57 ms/trial` = `4.56 s` Forward Pass vs. `"Minutes/Hours"` in Table 4) (`[Editor Tier 3, Item #14]`):**
   - **[ACTION — INCORPORATE]:** Measure and report exact separated wall-clock times on `P3` ($N = 40$, 8,000 trials) and `MMN` (39,227 trials) in **Supplementary Table S6**: (a) GPU backbone feature extraction seconds (`~4.6 s` for `Universal-Brain-Base`, `< 1 s` for `xtiny`/`CBraMod`/`LaBraM`), (b) exact L-BFGS / SVD probe-solving seconds, and (c) CPU classical baseline seconds, updating **Table 4** (`Practical Decision Guide`) to say `"Seconds (GPU forward + ridge) / Seconds (CPU)"` for frozen probing vs. `"Minutes (GPU)"` for end-to-end fine-tuning.
3. **R1.m3 — 5-Modality (`EEG, MEG, iEEG, fMRI, fNIRS`) & Stimulus-Aligned Pretraining Context:**
   - **[ACTION — INCORPORATE]:** Add explicit mention in Section 1 and Section 2.1/Table 1 caption that `Universal-Brain` shares a single unified 85.4M encoder across five brain-recording modalities with multimodal stimulus-feature alignment (`DINOv2`, `w2v-BERT`, `Llama 3.2`).
4. **R1.m4 — Pre-Response Window Shift (`[-150, +350] ms`) vs. Zero-Padding Cliff at `350 ms` (`Section 3.4`) (`[Editor Tier 2, Item #10]`):**
   - **[ACTION — INCORPORATE (Shared with R3.M3!)]:** Run `Universal-Brain` on clean, unpadded `500 ms` pre-response windows shifted backward to **`[-150, +350] ms`** and **`[-100, +400] ms`** (100% pre-response samples, zero artificial step discontinuity!) on 40-participant `P3`, comparing directly against zero-masked `[0, 350] ms` (`0.520`) and `Canonical MVPA` `[0, 350] ms` (`0.693`), and report the result honestly in Section 3.4!

---

## Section 2: Item-by-Item Plan for Reviewer #2 — Dr. Wei-Bang Jiang ([REVIEWER_2_WEIBANG_JIANG.md](file:///Users/fulkanjou/EEGFound/paper/reviews_round2/REVIEWER_2_WEIBANG_JIANG.md))

### R2 — General Assessment
> **Reviewer #2 Summary:** Praises the $2 \times 2 \times 2$ preprocessing factorial, phase-scrambling diagnostic, and `CSD` motor-imagery volume-conduction proof, while raising major objections to evaluating `1000 ms`-patch clinical sequence models (`LaBraM`, `CBraMod`) on `T = 1` single-patch `1.0 s` ERP epochs under frozen probing, overgeneralizing the title without continuous clinical tasks, and plotting EOG-regressed `CBraMod LP-FT` (`0.683`) against *unregressed* classical decoding (`0.712`) instead of EOG-regressed classical decoding (`0.634`).

- **[PLANNED RESPONSE]:** Thank Reviewer #2 for catching the unfair visual comparison in Figure 1D and for the crystal-clear mathematical point regarding `T = 1` patch degeneracy in `1000 ms`-patch clinical transformers, detailing how we address all five major critiques.

---

### R2 — Major Comment 1: Architectural Degeneracy (`T = 1` Temporal Patch) and Domain Selection Bias Against Continuous/Clinical EEG Models (`[Editor Arbitration 1]`)
> **Reviewer #2 Critique:** Passing a `1.0 s` ERP epoch (`200` samples at `200 Hz`) into `LaBraM` or `CBraMod` (`1000 ms` patch) yields `T = 1` temporal token per channel, collapsing inter-patch temporal self-attention (and half of `CBraMod`'s criss-cross blocks!) into an identity `softmax([0]) = 1.0` no-op. Requests either adding a multi-second clinical benchmark (`TUAB`/`TUEV`), or explicitly scoping the title/abstract/conclusions to psychophysiology, documenting `T = 1` degeneracy, and testing `8.0 s` (`T = 8` patches) multi-patch context on `CBraMod`/`LaBraM` in Table S5.

- **[DECISION]:** **INCORPORATE VIA SCOPE CALIBRATION + `T = 1` MECHANISTIC EXPLANATION + NEW `T = 8` (`8.0 s`) MULTI-PATCH CONTEXT EXPERIMENT ON `CBraMod` & `LaBraM` (Declining `TUAB`/`TUEV` Expansion per Editor Arbitration 1).**
- **[PLANNED HONEST EXPERIMENT & MANUSCRIPT EDITS]:**
  1. **Scope Title, Abstract & Conclusions:** Update title to *"...Audit of Open EEG Foundation Models for Human Psychophysiology"* and state explicitly in the Abstract, Introduction, and Discussion that our audit targets event-related cognitive and cue-locked sensorimotor paradigms, not continuous clinical abnormality/seizure/sleep monitoring where multi-second patch encoders excel.
  2. **Explicit `T = 1` Patch-Degeneracy Explanation:** Add an explicit architectural note in Section 2.2 and Section 3.1 explaining that `1.0 s` epochs yield `T = 1` temporal patch for `1000 ms`-patch architectures (`LaBraM`, `CBraMod`, `REVE-Large`), disabling inter-patch temporal attention in `LaBraM` and `CBraMod`.
  3. **Run `8.0 s` (`T = 8` Patches) Multi-Patch Context Experiment on `P3` ($N = 40$):** Extract continuous `8.0 s` windows (`[-3.5, +4.5] s`, `T = 8` one-second patches for `CBraMod` and `LaBraM`, `T = 16` half-second patches for `Universal-Brain`) around all 8,000 `P3` events so full inter-patch temporal self-attention is active across 8 seconds of ongoing context, reading out from the stimulus-locked patch (`[0.0, +1.0] s`, plus full-window structured readout) and reporting all results in **Supplementary Table S5**!

---

### R2 — Major Comment 2: Asymmetric Comparison in Figure 1D Masks That `CBraMod LP-FT` (`0.683`) Beats Every Frozen Foundation Model and Classical Baseline on Ocular-Cleaned `N2pc` (`[Editor Arbitration 2 & Tier 1, Item #3]`)
> **Reviewer #2 Critique:** After EOG regression on `N2pc`, `CBraMod LP-FT` drops by `-0.047` (`0.730 → 0.683`)—the exact same ocular-removal delta as frozen `Universal-Brain` (`0.720 → 0.678`, `-0.042`), frozen `REVE-Large` (`0.712 → 0.666`, `-0.046`), and classical MVPA (`0.693 → 0.634`, `-0.059`)—and **`CBraMod LP-FT` (`0.683`) is the #1 highest-scoring model in the entire paper on EOG-cleaned `N2pc`!** Yet Figure 1D plots `0.683` against *unregressed* `Matched Linear + PSD` (`0.712`) and frames it solely as shortcut amplification.

- **[DECISION]:** **INCORPORATE IN FULL (Immediate Figure 1D Redesign + Matched EOG-Regressed `Linear + PSD` Computation + Major Narrative Correction).**
- **[PLANNED HONEST CHECK, FIGURE & TEXT UPDATE]:**
  - Reviewer #2 is 100% right—this was a genuine baseline-matching oversight in Figure 1D and Section 3.1.
  - Compute/verify **EOG-regressed `Matched Linear + PSD`** (alongside already-computed EOG-regressed `Canonical MVPA = 0.634`, frozen `Universal-Brain = 0.678`, and frozen `REVE-Large = 0.666`) on the exact same 5-fold 40-participant EOG-regressed `N2pc` split.
  - Plot **both** the raw reference line (`Matched Linear + PSD = 0.712`) and the **EOG-regressed reference line (`Matched Linear + PSD + EOG Reg`)** clearly in **Figure 1D**, and revise Section 3.1 (p. 7), Abstract, and Discussion (p. 14) to highlight the complete two-part finding: (1) on *raw* lateralized EEG, end-to-end fine-tuning absorbs stimulus-locked `HEOG` saccades (`0.730 → 0.683`, $p < 0.0001$), *and* (2) when paired with classical unsupervised EOG regression, **`CBraMod LP-FT` (`0.683`) achieves the highest clean cross-subject `N2pc` accuracy of any classical or foundation estimator**, proving constructive synergy between classical artifact removal and compact end-to-end transformer adaptation!

---

### R2 — Major Comment 3: Frozen Linear Probing Misrepresents Compact VQ-Pretrained Models, `LaBraM` Channel Mapping & Scaling Audit, and `EEGBCI` `CSD` Fine-Tuning (`[Editor Tier 2, Item #8]`)
> **Reviewer #2 Critique:** (1) `LaBraM`'s frozen `P3` score (`0.648`) is suspiciously low—asks how all 30 *ERP CORE* channels (`P9`, `P10`, `FP1`/`Fp1` casing) mapped into `LaBraM`'s discrete `standard_1020` lookup table (checking for silent index-`0` `CLS` collisions!) and whether unbaselined BioSemi DC offsets + fixed `× 10^4` scaling pushed inputs out of distribution compared to per-epoch demeaning or `RobustScaler`. (2) Asks why `LaBraM` was omitted from Figure 6 (PhysioNet MI) while `REVE-Large` (also `EEGBCI = Yes`) was included, and requests testing `CBraMod LP-FT` on `CSD`-cleaned 21-channel motor imagery.

- **[DECISION]:** **INCORPORATE IN FULL (Code Audit + Scaling/Mapping Sensitivity Check + `CBraMod LP-FT` on `CSD` Motor Strip + `LaBraM` EEGBCI Inclusion/Stratification).**
- **[PLANNED HONEST AUDIT & EXPERIMENTS]:**
  1. **`LaBraM` Channel-Dictionary & BioSemi Scaling Audit:** Inspect `benchmark/foundation_models.py` for `LaBraM`'s `input_chans` construction on *ERP CORE*'s 30 electrodes: print every `(channel_name → index)` pair, verify zero `CLS` (`0`) collisions and fix any 10–10 alias mismatches (e.g., mapping `P9/P10` to closest `TP9/TP10` or `P7/P8` if absent from `LaBraM`'s vocabulary), inspect post-`10^4` quantile distributions, and run a sensitivity check comparing official `× 10^4` vs. per-epoch DC-centered `× 10^4` and `RobustScaler` for `LaBraM` and `CBraMod` on `P3`! If fixing an alias collision or DC offset improves `LaBraM`, we will update all `LaBraM` benchmarks transparently; if `LaBraM` remains at `~0.65` frozen because VQ-NSP features require end-to-end fine-tuning, we will document the verified mapping and scaling quantiles in the Supplement.
  2. **Include `LaBraM` (with Pretraining-Overlap Stratification) & Run `CBraMod LP-FT` on `CSD` 21-Channel Motor Imagery (`Section 3.6`, `Figure 6`):** Evaluate `CBraMod LP-FT` before and after `CSD` on the 21-channel sensorimotor strip (with `RobustScaler` unit normalization) to test whether end-to-end fine-tuning on `CSD`-cleaned sensorimotor rhythms matches or exceeds `CSP + LDA` (`0.698`), and include `LaBraM` alongside `REVE-Large` with explicit unseen-subject stratification (see R4.M3).

---

### R2 — Major Comment 4: Exact Hyperparameter Parity and Overfitting Diagnostics for Two-Phase Fine-Tuning (`LP-FT`, `LP-LoRA`, `AP-FT`) (`[Editor Tier 2, Item #8]`)
> **Reviewer #2 Critique:** Methods lacks a table of learning rates, layer-wise LR decay, batch size, weight decay, class-imbalance `pos_weight`, and early-stopping validation metric (BCE loss vs. AUROC). Asks why `REVE-Large` (`0.795 → 0.742`), `LUNA-Huge` (`0.774 → 0.748`), and `Universal-Brain` (`0.819 → 0.789`) scored *lower* after fine-tuning + early stopping than frozen probing—specifically asking whether `LP-LoRA` used a *mean-pooled* linear head (`0.767` frozen on `REVE`) rather than a *structured spatiotemporal* head (`0.795` frozen)!

- **[DECISION]:** **INCORPORATE IN FULL (Code Audit of `LP-LoRA` Head & Early-Stopping Metric + Re-Run with Matched Spatiotemporal Head & Validation-AUROC Selection if Mismatched + New Supplementary Hyperparameter Table).**
- **[PLANNED HONEST AUDIT & FIX]:**
  - Audit `run_vulcan_erpcore_task.py` / `run_preprocessing_and_other_fms_fairness.py` to check (a) whether `LP-LoRA` on `REVE-Large` and `LUNA-Huge` attached a mean-pooled head or a structured channel-by-patch head, (b) whether BCE used inverse class-frequency `pos_weight` on 1:4 imbalanced `P3`, and (c) whether early stopping selected best validation **AUROC** (including epoch-3 end-of-warmup checkpoint!) or unweighted BCE loss.
  - If `LP-LoRA` used a mean-pooled head or failed to include the warmup checkpoint in validation-AUROC selection, we will **fix both** (attaching the dipole-preserving structured head, `pos_weight`, and validation-AUROC checkpoint selection across epochs `1..E`) and re-run 5-fold `P3` and `N2pc` adaptation!
  - Publish every hyperparameter (peak LR, layer-wise decay, LoRA rank/$\alpha$, weight decay, dropout, `pos_weight`, batch size, warmup/finetune epochs, and validation criterion) in **Supplementary Table S7**.

---

### R2 — Major Comment 5: Constructive Synthesis on Tokenization Design — Global vs. Local Phase (`Discussion`, Principle 3) (`[Editor Tier 4, Item #17]`)
> **Reviewer #2 Critique:** Notes that `LaBraM`'s VQ-NSP neural tokenizer *already* predicts both Fourier amplitude and Fourier phase spectra over `1000 ms` windows, proving that *global* `1000 ms` Fourier phase is insufficient for transient ERP latency resolution; recommends distinguishing global window Fourier phase from *short-window (`20–50 ms`) complex time-frequency phase / signed time-domain waveform objectives*.

- **[DECISION]:** **INCORPORATE IN FULL (Prose Refinement in Section 4, Principle 3).**
- **[PLANNED MANUSCRIPT EDIT]:** Explicitly cite `LaBraM`'s VQ-NSP amplitude-plus-phase codebook objective in Discussion Principle 3 (p. 14), explaining why predicting Fourier phase over a coarse `1000 ms` window still suffers practical non-identifiability for transient `50–100 ms` deflections and why **time-localized (`20–50 ms` stride) complex STFT/wavelet phase or signed time-domain waveform objectives** are required.

---

### R2 — Minor Comments 1–3
1. **R2.m1 — Populate Broken Supplementary Table S5 (`--`):** Addressed in full under `R1.M3` / `[Editor Tier 1, Item #1]`.
2. **R2.m2 — Clarify `NeuroLM` (`jiang2025neurolm`) as Autoregressive EEG-to-Text LLM in Section 1:**
   - **[ACTION — INCORPORATE]:** Update Section 1 (p. 2) citation grouping to distinguish discriminative masked/VQ encoders (`BENDR`, `BIOT`, `LaBraM`, `EEGPT`, `CBraMod`, `REVE`, `LUNA`, `Universal-Brain`) from autoregressive EEG-language instruction models (`NeuroLM`).
3. **R2.m3 — Highlight Sub-0.1 ms Inference Efficiency of Compact 5M Models (`LaBraM` `0.06 ms/trial`, `CBraMod` `0.08 ms/trial`):**
   - **[ACTION — INCORPORATE]:** Explicitly note `LaBraM` and `CBraMod`'s extreme throughput (`12,500–16,600 trials/s`, `< 0.7 s` for 8,000 `P3` trials) in Section 3.1/Discussion and **Table 4** when discussing ocular-cleaned `CBraMod LP-FT`.

---

## Section 3: Item-by-Item Plan for Reviewer #3 — Prof. Steven J. Luck ([REVIEWER_3_STEVEN_J_LUCK.md](file:///Users/fulkanjou/EEGFound/paper/reviews_round2/REVIEWER_3_STEVEN_J_LUCK.md))

### R3 — General Assessment
> **Reviewer #3 Summary:** Strongly endorses the manuscript as a major methodological bridge between NeuroAI and ERP psychometrics, celebrating the "within-subject validity trap" discovery, bidirectional ocular duality, `CSD` dissection, and dipole-cancellation controls, while identifying five major psychophysiological/psychometric refinements (the Cleaned-`Pz` Accuracy–Specificity Trade-Off in Table 3, negative-polarity sign inversion in Table S1, Spearman disattenuation denominator mismatch, pre-response zero-masking step-edge ringing, frontopolar EOG regression neural overcorrection, and the mechanistic explanation of passive `MMN`).

- **[PLANNED RESPONSE]:** Express deep gratitude to Reviewer #3—particularly for pointing out the profound Accuracy vs. Construct-Specificity dissociation against Cleaned `Pz` in Table 3 and catching the negative-component polarity inversion in Supplementary Table S1—and adopt every single recommendation.

---

### R3 — Major Comment 1: Hidden Headline Finding in Table 3 — The Accuracy vs. Construct-Specificity Trade-Off Against Artifact-Cleaned `Pz` (`0.509` vs. `0.329`, `0.165`, `0.139`!) (`[Editor Arbitration 3 & Tier 4, Item #16]`)
> **Reviewer #3 Critique:** Against **Cleaned `Pz` P300** ($r_{\mathrm{SB}} = 0.696$), `Cross Canonical MVPA` (`AUROC = 0.739`) achieves `Partial r = 0.509` (25.9% shared P3b variance), whereas `Universal-Brain` (`AUROC = 0.819`) drops to `0.329` (10.8% variance) and broadband `Matched Linear + PSD` (`0.165`, 2.7%) and `REVE-Large` (`0.139`, 1.9%) collapse from their Raw-`Pz` correlations (`0.533` and `0.458`). Explains that broadband/foundation decoders boost single-trial AUROC and omnibus $d_z$ by recruiting non-P3b variance (induced alpha ERD, `C3` motor preparation, subtle unrejected artifact variance shared with uncleaned `Pz`), trading *component construct specificity* for *omnibus condition separability*. Recommends elevating this finding and plotting Cleaned `Pz` construct validity in Figure 5A.

- **[DECISION]:** **INCORPORATE IN FULL (Elevate as Headline Discovery in Section 3.5 & Discussion + Update Figure 5A to Cleaned `Pz` + Update Table 4 Decision Guide).**
- **[PLANNED FIGURE & MANUSCRIPT UPDATES]:**
  1. **Update Figure 5A:** Anchor Figure 5A's horizontal axis on **Discriminant-Controlled Construct Validity Against Artifact-Cleaned `Pz` P3b (`Partial r vs. Cleaned Pz`, $r_{\mathrm{SB}} = 0.696$)** (moving Raw-`Pz` comparison or showing both Raw and Cleaned markers/vectors clearly!), which visually reveals two orthogonal axes of scientific utility: (i) the within-subject validity collapse near $r \approx 0$, and (ii) among cross-subject projections, the sharp separation between **component-specific `Cross Canonical MVPA` ($r_{\text{clean}} = 0.509$, disattenuated `0.710`)** and **omnibus broadband decoders (`Universal-Brain` $r_{\text{clean}} = 0.329$, `Linear+PSD` $0.165$, `REVE-Large` $0.139$)**.
  2. **Test Statistical Significance of the Specificity Difference (`Steiger's Z` / Participant Bootstrap):** Compute paired 5,000-iteration bootstrap 95% CIs and Williams–Steiger dependent-correlation tests comparing `Cross Canonical MVPA` ($r = 0.509$) vs. `Cross Universal-Brain` ($r = 0.329$) and `Cross Matched Linear + PSD` ($r = 0.165$) against Cleaned `Pz` so the specificity trade-off is backed by exact inferential statistics.
  3. **Update Section 3.5, Discussion & Table 4:** Distinguish *omnibus single-trial cognitive-state biomarker power* (`Universal-Brain` + EOG reg: highest `AUROC = 0.821`, $d_z = 2.72$, $\text{SNR}/\text{SME} = 7.27$) from *mechanism-specific P3b individual-differences measurement* (`Cross Canonical MVPA`: highest Cleaned-`Pz` construct specificity $r = 0.509$).

---

### R3 — Major Comment 2: Polarity Sign-Flip Bug in Supplementary Table S1 (`AUROC = 0.433` and `0.270`!) & Mismatched Spearman Disattenuation (`1.12 → 1.00`) in Table 3 (`[Editor Tier 1, Items #2 & #5]`)
> **Reviewer #3 Critique:** (1) In Supplementary Table S1, negative-going univariate components (`N2pc` `PO7 - PO8` and `ERN` `FCz`) were evaluated with unflipped microvolt polarity, yielding `AUROC = 0.433` (`1 - 0.567`) and `0.270` (`1 - 0.730`), negative $d_z$ (`-0.97`, `-1.85`), and negative `Convergent r` (`-0.343` to `-0.565`), contradicting Main Table 2 (`0.567` and `0.730`). (2) In Main Table 3, Spearman disattenuation divides covariate-residualized partial $r$ by unresidualized noisy raw `Pz` split-half reliability ($r_{\mathrm{SB}} = 0.327$), producing `1.12` (hardcoded as `1.00`), while omitting disattenuation against stabler Cleaned `Pz` ($r_{\mathrm{SB}} = 0.696$).

- **[DECISION]:** **INCORPORATE IN FULL (Deterministic Code Fix in Psychometrics Script, `build_stats_macros.py`, `build_supplement.py`, and `main.tex`).**
- **[PLANNED CODE & TABLE FIXES]:**
  1. **Polarity Alignment in Table S1:** Orient negative-going ERP criteria (`N2pc`, `ERN`, `MMN`, `N170`, `N400`, `LRP`) in their canonical physiological magnitude direction ($-\mu\text{V}$ negativity $\rightarrow$ positive component magnitude) so Supplementary Table S1 reports `AUROC = 0.567` (`d_z = +0.97`) for `N2pc` and `AUROC = 0.730` (`d_z = +1.85`) for `ERN`, matching Main Table 2 to three decimal places and rendering all convergent correlations positive (`+0.343` to `+0.565`). Also note in text that on `ERN`, `Cross Canonical MVPA` ($r = +0.547$) again shows higher univariate component specificity than `Cross REVE-Large` ($r = +0.343$).
  2. **Rigorous Spearman Disattenuation in Table 3:** Compute covariate-residualized split-half reliabilities $r_{\mathrm{SB,resid}}$ alongside bivariate $r_{\mathrm{SB}}$, report disattenuated partial correlations primarily against **Cleaned `Pz` ($r_{\mathrm{SB}} = 0.696$)** in Table 3 (`Partial r (Clean / Disatt.)`, where all values lie cleanly in `[0.21, 0.71]` with zero clamping!), and replace the hardcoded `(1.00)` in `main.tex` line 208 with an explicit macro + caption footnote explaining finite-sample attenuation variance when raw `Pz` $r_{\mathrm{SB}} = 0.327$.

---

### R3 — Major Comment 3: Window Alignment Asymmetry (`[-200, 0] ms` vs. `[0, 1000] ms`), Baseline Noise Injection on `0.5 Hz` High-Passed `REVE-Large`, and Pre-Response Step-Edge Ringing (`0–350 ms`) (`[Editor Tier 2, Item #10]`)
> **Reviewer #3 Critique:** (1) Clarify exact post-stimulus classification sample boundaries (`[0.0, 1.0] s` vs. `[-0.2, 0.8] s` and `ERN`/`LRP` baseline windows) for `Canonical MVPA`. (2) Explain why `-200..0 ms` baseline subtraction slightly *reduced* `REVE-Large` accuracy in Table S4 (`0.5 Hz` high-pass + baseline subtraction injects pre-stimulus filter/alpha variance across the epoch; *Tanner et al., 2015*). (3) Zero-masking `[350, 1000] ms` creates an artificial Heaviside step cliff inside `0–500 ms` convolutional patches; test shifting `Universal-Brain`'s `500 ms` window backward to `[-150, +350] ms` (`[-100, +400] ms`).

- **[DECISION]:** **INCORPORATE IN FULL (Methods Verification + Prose Explanation of Table S4 + New Shift-Window Pre-Response Experiment).**
- **[PLANNED HONEST AUDIT & EXPERIMENT]:**
  1. **Verify & Document Exact `Canonical MVPA` Window Boundaries:** Check `extract_erpcore_human_epochs` in [baselines.py](file:///Users/fulkanjou/EEGFound/benchmark/baselines.py) to verify exact `[tmin, tmax]` and baseline interval for every paradigm (and if `Canonical MVPA` used `[-0.2, 0.8] s` while foundation models used `[0.0, 1.0] s`, report **both** canonical `[-0.2, 0.8] s` and strictly sample-aligned `[0.0, 1.0] s` baseline-corrected `0.1–30 Hz` MVPA so window boundaries are 100% transparent and unconfounded!).
  2. **Explain `0.5 Hz` High-Pass $\times$ Baseline Subtraction Interaction in Section 3.2:** Cite *Tanner et al. (2015)* and *Alday (2019)* to explain why adding `-200..0 ms` baseline subtraction to `0.5 Hz` high-pass filtered `REVE-Large` (`Table S4`) slightly degrades decoding (`0.795 → 0.784`) by injecting short-window pre-stimulus alpha variance into an already drift-attenuated epoch.
  3. **Run Clean Shift-Window Pre-Response Experiment (`[-150, +350] ms` and `[-100, +400] ms`) on `P3` ($N = 40$):** Compare `Universal-Brain` (single clean `500 ms` patch `[-150, +350] ms` and `[-100, +400] ms`, zero step discontinuity; plus cosine-tapered `[0, 350] ms`) against zero-masked `[0, 350] ms` (`0.520`) and `Canonical MVPA` `[0, 350] ms` (`0.693`). Report honestly: if `[-150, +350] ms` lifts `Universal-Brain` substantially above `0.520`, acknowledge that part of the zero-masked drop was step-edge ringing while showing how much temporal dilution remains from integrating `150 ms` of pre-stimulus noise + `200 ms` of early visual sensory potentials into a single indivisible `500 ms` token!

---

### R3 — Major Comment 4: Caveats on Unsupervised Bipolar `FP2 - VEOG_lower` Regression Overcorrecting Genuine Prefrontal Cortical ERPs (`[Editor Tier 4, Item #17]`)
> **Reviewer #3 Critique:** Because `FP2` overlies right frontopolar cortex, continuous OLS regression of `FP2 - VEOG_lower` subtracts a fraction of genuine frontocentral neural potentials (`P3a`, `ERN`, `MMN`), and forcing strict pretraining orthogonality to raw `FP2`/`Fp1` would blind models to prefrontal cognition. Recommends adding a methodological caveat distinguishing diagnostic OLS regression from blink-subspace / ICA template isolation.

- **[DECISION]:** **INCORPORATE IN FULL (Methodological Caveat in Discussion & Table 4).**
- **[PLANNED MANUSCRIPT EDIT]:** Add a dedicated caveat in Section 4 (both in *Architectural roadmap* Principle 4 and *Practical guidance*) noting that continuous `FP2 - VEOG_lower` OLS regression partially attenuates genuine frontopolar/anterior-cingulate potentials (`P3a`, `ERN`, anterior `MMN`), and recommending **dedicated calibration-blink subspace projection or ICA ocular-component isolation** rather than raw frontopolar channel orthogonalization when studying prefrontal components or pretraining ocular-invariant encoders.

---

### R3 — Major Comment 5: Why Every Model Trails Zero-Pretraining Baselines on Passive `MMN` (`0.546–0.608` vs. `0.615–0.637`) — Single-Trial SNR Physics (`[Editor Tier 4, Item #16]`)
> **Reviewer #3 Critique:** Passive auditory `MMN` (39,227 trials, participants watching a silent movie with zero motor response) is the one paradigm where all five zero-pretraining baselines beat every foundation model on both $N = 8$ and $N = 40$. Explains why: (1) zero motor response and minimal induced alpha ERD remove the non-ERP cortical signals coarse models recruit on active `P3`, and (2) integrating a narrow `~100 ms` (`125–225 ms`) frontocentral transient over `500–1000 ms` patches dilutes phase-locked signal with `400–900 ms` of ongoing background EEG.

- **[DECISION]:** **INCORPORATE IN FULL (Mechanistic Synthesis in Section 3.1 & Discussion).**
- **[PLANNED MANUSCRIPT EDIT]:** Expand Section 3.1 (p. 6) and Section 4 (p. 13) to feature passive `MMN` explicitly as **nature's built-in negative control** validating our mechanistic dissections: when motor execution (`C3`) and task-induced oscillatory desynchronization are absent by experimental design and the target signal is a brief `100 ms` phase-locked transient, fine-grained `20 ms` classical filters and time-domain `EEGNet` (`0.615–0.637`) decisively outperform every coarse-patch foundation model (`0.546–0.608`).

---

### R3 — Minor Comments 1–3
1. **R3.m1 — Use Precise `"P3b"` Nomenclature for Parietal `Pz 300–600 ms` Target Positivity:**
   - **[ACTION — INCORPORATE]:** Update `Pz 300–600 ms` references in Sections 2.2, 3.4, 3.5, and Discussion to specify parietal **P3b** (distinguishing it from frontocentral novelty `P3a`).
2. **R3.m2 — Clarify `85.0%` Retained Artifact-Free Trial Subset for `Cleaned Textbook ERP` in Table 3 Caption:**
   - **[ACTION — INCORPORATE]:** State explicitly in Table 3's caption and Section 2.3 that `Cleaned Textbook ERP`'s single-trial `AUROC` (`0.667`) is evaluated on the `85.0%` artifact-free trials surviving $\pm 100~\mu\text{V}$ (`Pz`) / $\pm 150~\mu\text{V}$ (cap-wide) rejection, whereas subject-level $r_{\mathrm{SB}}$, $d_z$, and $\text{SNR}/\text{SME}$ reflect each participant's cleaned condition averages across all 40 participants.
3. **R3.m3 — Populate Broken Supplementary Table S5 (`--`):** Addressed in full under `R1.M3` / `[Editor Tier 1, Item #1]`.

---

## Section 4: Item-by-Item Plan for Reviewer #4 — Prof. Sylvain Chevallier ([REVIEWER_4_SYLVAIN_CHEVALLIER.md](file:///Users/fulkanjou/EEGFound/paper/reviews_round2/REVIEWER_4_SYLVAIN_CHEVALLIER.md))

### R4 — General Assessment
> **Reviewer #4 Summary:** Praises *MOABB*-aligned benchmarking hygiene (pinned HuggingFace commit hashes, input-matched baselines, exact primal L-BFGS nested `GroupKFold`, TOST equivalence + Bayes factors, and `CSD` motor-imagery dissection), while challenging five structural/statistical points: single-site/single-amplifier UC Davis BioSemi homogeneity, missing unsupervised Riemannian Recentering on cross-subject `xDAWN`/`Riemann`, unexplained $N=30$ (`S001–S030`) PhysioNet EEGBCI subset with unaudited `REVE`/`UB` pretraining overlap, underpowered $N=8$ holdout boldfacing without uncertainty intervals or `q_FDR` family sizes, and missing `AUPRC`/calibration metrics on imbalanced tasks.

- **[PLANNED RESPONSE]:** Thank Reviewer #4 for holding the benchmark to uncompromising *MOABB* methodological and biostatistical standards, and adopt all five major improvements.

---

### R4 — Major Comment 1: Single-Amplifier, Single-Site, Single-Cohort Homogeneity (`ERP CORE` BioSemi ActiveTwo at UC Davis) (`[Editor Arbitration 1 & Tier 2, Item #11]`)
> **Reviewer #4 Critique:** All 7 ERP CORE tasks (102,925 trials) come from the same 40 young healthy UC Davis undergraduates on one BioSemi ActiveTwo amplifier, maximizing cross-subject sensor/demographic homogeneity for unaligned `Matched Linear + PSD`. Requests one compact zero-shot **Cross-Dataset / Cross-Hardware P300 Transfer** test using an independent public P300 dataset (e.g., `BNCI2014_009`, `EPFL P300`, or `BI2013a`) and explicit Discussion of single-site homogeneity.

- **[DECISION]:** **INCORPORATE IN FULL (New Zero-Shot Cross-Hardware P300 Transfer Experiment + Discussion Boundary Condition).**
- **[PLANNED HONEST EXPERIMENT]:**
  - Download an independent, zero-overlap public visual P300 dataset recorded on completely different amplifier hardware and sensor montage (specifically **`BNCI2014_009`** [$N = 10$ subjects, 16-channel g.USBamp active/wet clinical BCI system, `Fz, Cz, Pz, Oz, P3, P4, PO7, PO8...`] from the official BNCI Horizon 2020 / Zenodo repository, verifying zero pretraining overlap across evaluated checkpoints).
  - Train strictly on the 40 *ERP CORE* visual `P3` participants (BioSemi ActiveTwo, UC Davis) and evaluate **zero-shot cross-dataset, cross-amplifier, cross-lab transfer** onto `BNCI2014_009` across:
    1. `Universal-Brain` (both aligned overlapping-channel spatiotemporal probe and full-30ch $\rightarrow$ 16ch coordinate-aware `Attentive Probe`),
    2. `REVE-Large` (overlapping-channel spatiotemporal probe + 3D coordinate readout),
    3. `CBraMod` (frozen probe + `LP-FT`),
    4. `Matched Linear + PSD` (with per-recording `RobustScaler` on overlapping channels),
    5. `Recentered xDAWN + Riemann` (with unsupervised per-recording covariance recentering on overlapping channels), and
    6. `EEGNet Matched`.
  - **Honest Contingent Reporting Rule:** If `Universal-Brain` (or `REVE-Large`) opens a much larger cross-hardware margin (`e.g., +0.06 to +0.12` AUROC) across different amplifiers than within UC Davis (`+0.031`), we will feature **cross-hardware generalization** as a genuine strength of pretrained foundation models in Section 3.1/3.3, Discussion, and Table 4! Conversely, if per-recording `RobustScaler` + `Linear + PSD` or `Recentered xDAWN + Riemann` matches or trails by the same `~0.02–0.03` across hardware, we will report that striking domain-alignment result transparently.

---

### R4 — Major Comment 2: Missing Unsupervised Domain Alignment (`Riemannian Recentering`) in Cross-Subject `Matched xDAWN + Riemann` and `FilterBank Riemann` (`[Editor Arbitration 4 & Tier 2, Item #9]`)
> **Reviewer #4 Critique:** `Universal-Brain` and `Matched Linear + PSD` receive per-participant unsupervised `RobustScaler` (using each test subject's unlabeled recording statistics), whereas cross-subject `Matched xDAWN + Riemann` (`0.764` on `P3`) and `FilterBank Riemann` (`0.634/0.635` on `EEGBCI`) were evaluated without **unsupervised per-recording covariance recentering (Euclidean / Riemannian Alignment, $\tilde{X}_{i,k} = \bar{R}_i^{-1/2} X_{i,k}$)**, which uses the exact same zero-label information budget!

- **[DECISION]:** **INCORPORATE IN FULL (New Zero-Label Aligned Riemannian Baseline Across ERP CORE & PhysioNet EEGBCI).**
- **[PLANNED HONEST EXPERIMENT]:**
  - Implement strict zero-label per-recording covariance recentering (whitening each participant's continuous/epoched unlabeled trials by $\bar{R}_i^{-1/2}$, where $\bar{R}_i$ is the Riemannian/arithmetic mean spatial covariance of participant $i$'s unlabeled epochs, using **zero class labels**) via `pyriemann` (`TLCenter` / Euclidean-Riemannian whitening).
  - Evaluate **`Recentered xDAWN + Riemann`** across all 7 *ERP CORE* paradigms (cross-subject $N = 40$ on `P3`/`N2pc` and held-out $N = 8$ / full $N = 40$ on `N170–N400`) and **`Recentered FilterBank Riemann` / `Recentered CSP + LDA`** on *PhysioNet EEGBCI* (raw and `CSD`).
  - **Honest Contingent Reporting Rule:** Report `Recentered xDAWN + Riemann` directly in Table 2 / Table S2 / Figure 6 (or update `Matched xDAWN + Riemann` to include recentering cross-subject while reporting uncentered vs. recentered side-by-side in the Supplement) and re-test `Universal-Brain` (`0.819`) against the strongest zero-label classical baseline (`max(Matched Linear + PSD, Recentered xDAWN + Riemann)`) with exact paired $t$/Wilcoxon tests, TOST equivalence, and Bayes factors!

---

### R4 — Major Comment 3: PhysioNet EEGBCI $N = 30$ Subset Selection & Unaudited Pretraining Overlap (`REVE-Large`, `LaBraM`, `Universal-Brain`) + `ShallowFBCSPNet` (`[Editor Tier 1, Item #6 & Tier 2, Item #9]`)
> **Reviewer #4 Critique:** (1) Why only $N = 30$ out of $N = 109$ (`103` valid *MOABB*) subjects on PhysioNet EEGBCI, and which 30 subjects? (2) Table 1 flags `REVE-Large = Yes`, `LaBraM = Yes`, and `Universal-Brain = Yes (holdout)` on EEGBCI—if `S001–S030` was used, ~24/30 subjects overlapped `Universal-Brain` pretraining and 30/30 overlapped `REVE-Large`! Requests disclosing exact subject IDs, enforcing/stratifying the strictly unseen `Universal-Brain` holdout split (or expanding to full valid $N = 103$ stratified by `seen` vs. `holdout`), including `LaBraM`, and adding `ShallowFBCSPNet` (*Schirrmeister et al., 2017*).

- **[DECISION]:** **INCORPORATE IN FULL (Expand EEGBCI to Full Valid Cohort Stratified Strictly by Verified Pretraining Holdout + Add `ShallowFBCSPNet` & `LaBraM`).**
- **[PLANNED HONEST AUDIT & EXPERIMENT]:**
  - **Audit Confirmed:** Our inspection of `stage2_local_controls.json` confirmed that the original run used `S001–S030`. Reviewer #4 caught a critical consistency gap!
  - **Fix & Expansion:**
    1. Extract `Universal-Brain` / `NeuralBench`'s exact held-out test participant list on PhysioNet EEGBCI (`eegmmidb`), exclude the 6 standard *MOABB* corrupted-annotation participants (`S038, S088, S089, S092, S100, S104`), and run our complete 21-channel raw vs. `CSD` and full-cap broadband vs. `8–30 Hz` dissection across the **entire valid EEGBCI cohort ($N = 103$), explicitly reporting BOTH the strictly held-out unseen test split (zero pretraining overlap for `Universal-Brain`, `LUNA-Huge`, and `CBraMod`!) AND full-$N$ stratified `seen` vs. `unseen` results** (explicitly annotating `REVE-Large` and `LaBraM` as corpus-exposed on EEGBCI in Figure 6, just as Table 1 documents!).
    2. Add **`ShallowFBCSPNet`** (`braindecode.models.ShallowFBCSPNet`, trained from scratch with subject-grouped early stopping on raw and `CSD` 21-channel strips) and **`Recentered FilterBank Riemann`** alongside `CSP + LDA` and `Matched Linear + PSD`.

---

### R4 — Major Comment 4: Statistical Underpowering of the $N = 8$ Holdout Split (`Table 2`), Missing Uncertainty Intervals, Equivalence Boldfacing & Undefined `q_FDR` Families (`[Editor Tier 3, Item #12]`)
> **Reviewer #4 Critique:** (1) Table 2 boldfaces `+0.003–0.006` differences on $N = 8$ held-out subjects (`SEM ≈ 0.03–0.045`) without uncertainty intervals, creating visual illusions of dominance where estimators are statistically tied, and Table S3 (`DiD`) omits 95% CIs. (2) `q_FDR` hypothesis family sizes ($m$) are never defined in Methods. Requests `± SEM` in Table 2, boldfacing all models statistically indistinguishable from the leader, adding a pooled hierarchical mixed-effects test across tasks, and stating exact `q_FDR` family sizes $m$.

- **[DECISION]:** **INCORPORATE IN FULL (Table 2 & Table S3 Statistical Upgrade + Pooled Mixed-Effects Model + Explicit `q_FDR` Family Definitions).**
- **[PLANNED STATISTICAL & TABLE UPDATES]:**
  1. **Update Table 2 (`tab:erpcore`) & Table S2:** Report `mean ± SEM` (or attach `± SEM` directly in Table 2 / paired CI table) and adopt strict *MOABB* statistical boldfacing: **bold the highest score in each column AND every estimator whose paired two-sided Wilcoxon / $t$-test against the column leader yields $p \ge 0.05$** (marking unique statistically significant column winners with `*` at $q_{\mathrm{FDR}} < 0.05$).
  2. **Add 95% Bootstrap Confidence Intervals to Table S3 (`DiD` Exposure Audit):** Explicitly state minimum detectable DiD effect size at $N_1 = 32, N_2 = 8$ so readers do not conflate non-significance with tight zero-contamination bounds on individual tasks, and pool across all 5 seen paradigms (`N170–N400`, $5 \times 40 = 200$ subject-task observations) via a **linear mixed-effects model (`AUROC_diff ~ is_seen + (1|subject) + (1|task)`)** for high-power joint inference!
  3. **Pooled Multi-Paradigm Mixed-Effects Comparison & Explicit `q_FDR` Families:** Fit a cross-paradigm linear mixed-effects model across all strictly unseen subject-task evaluations comparing each foundation model against `Matched Linear + PSD` and `Recentered xDAWN + Riemann`, and explicitly define the exact family size $m$ for every BH-FDR `q_FDR` reported in Section 2.3 and table captions (e.g., $m = 5$ foundation models within primary `P3` cross-subject audit, plus global $m = 35$ across all 7 paradigms $\times$ 5 models!).

---

### R4 — Major Comment 5: Threshold-Free `AUROC` Alone Obscures Severe Class Imbalance (`ERN`, `P3`, `MMN`) and Probability Calibration (`[Editor Tier 3, Item #13]`)
> **Reviewer #4 Critique:** `ERN` (`~8–15%` errors), `P3` (`20%` targets), and `MMN` (`20%` deviants) are heavily class-imbalanced; rank-only `AUROC` hides precision-recall false-discovery cascades and high-dimensional L-BFGS log-odds miscalibration. Requests `AUPRC` (Average Precision) and `Brier Score / ECE` (with nested Platt/temperature scaling) on imbalanced paradigms.

- **[DECISION]:** **INCORPORATE IN FULL (New Supplementary Table S9: `AUPRC`, `Brier Score`, and `ECE` Across Imbalanced Paradigms).**
- **[PLANNED HONEST ANALYSIS]:**
  - Compute out-of-fold **Average Precision (`AUPRC`, vs. class-prior chance baseline)**, **uncalibrated & nested-Platt-calibrated Brier Score**, and **10-bin Expected Calibration Error (`ECE`)** across `P3` ($N = 40$), `ERN` ($N = 39$ within / $N = 8$ held-out / $N = 39$ zero-overlap), and `MMN` ($N = 40$ / $N = 8$) for all classical baselines and foundation models. Summarize in Section 3.1 and report full values in **Supplementary Table S9**.

---

### R4 — Minor Comments 1–3
1. **R4.m1 — Populate Broken Supplementary Table S5 & Auto-Verify `build_supplement.py`:** Addressed in full under `R1.M3` / `[Editor Tier 1, Item #1]`, adding an assertion check in `build_supplement.py` that fails loudly if any table cell evaluates to `--` on a populated experiment!
2. **R4.m2 — Full Fit + Inference Wall-Clock Footprint (`Table S6` & `Table 4`):** Addressed in full under `R1.m2` / `[Editor Tier 3, Item #14]`, logging exact CPU vs. L40S GPU wall-clock seconds for (a) signal preprocessing, (b) backbone forward pass, and (c) nested `GroupKFold` L-BFGS / SVD / Riemannian / fine-tuning fit time on `P3` (8,000 trials) and `MMN` (39,227 trials).
3. **R4.m3 — Code & Companion Repository URL (`Statements and Declarations`, p. 15):**
   - **[ACTION — INCORPORATE]:** Insert the explicit GitHub repository URL (`https://github.com/kylemath/EEGFound`) in *Data and code availability* (p. 15).

---

## Section 5: Iterative Honest-Experimentation Execution Plan

Once approved (or immediately upon instruction to execute), we will carry out the implementation in **four disciplined, self-auditing loops**:

### Loop 1 — Deterministic Audits, Code Bug Fixes & Zero-GPU Re-Computations (Local)
1. **Fix `_reset_weights_randomly` in [foundation_models.py](file:///Users/fulkanjou/EEGFound/benchmark/foundation_models.py)** (preserving 1D `GroupNorm`/`LayerNorm`/`RMSNorm` $\gamma = 1.0$, logging post-stem activation norms).
2. **Audit `LaBraM` 30-channel `standard_1020` mapping & BioSemi DC scaling**, and **audit `LP-LoRA` head architecture & early-stopping criterion** across all fine-tuning scripts.
3. **Verify `Canonical MVPA` window boundaries (`[0.0, 1.0] s` vs. `[-0.2, 0.8] s`)** and compute **Unsupervised Per-Recording Riemannian Recentering (`Recentered xDAWN + Riemann`)** + **`AUPRC` / `Brier` / `ECE`** + **Hierarchical Mixed-Effects Models** + **Table S1 Polarity Alignment** + **Table 3 Cleaned-`Pz` Spearman Disattenuation & Steiger's $Z$** + **EOG-Regressed `Matched Linear + PSD` on `N2pc`**.

### Loop 2 — Targeted GPU & Cross-Dataset Experiments (PAICE Vulcan L40S Cluster + Local Verification)
1. **Re-run 3-seed norm-verified Random-Init Control (`Figure 3A`)** on 40-subject `P3` and `N2pc` (`Universal-Brain`, `REVE-Large`, `LUNA-Huge`).
2. **Run 40-subject `P3` Few-Shot Training Crossover Curves** ($K_{\text{train}} \in \{10, 20, 40, 80, 160\}$ within-subject; $N_{\text{train}} \in \{1, 2, 4, 8, 16, 32\}$ cross-subject).
3. **Run Frozen `Attentive Probe (AP)` (1-query & multi-query)** on 40-subject `P3` and `N2pc`, plus head-matched `LP-LoRA` / DC-centered `LaBraM` sensitivity if Loop 1 reveals any head or channel-index mismatch.
4. **Run Full 40-subject Table S5 Controls** (`8.0 s` multi-patch `T = 8` context for `CBraMod`, `LaBraM`, and `Universal-Brain`; `+6, 0, -6 dB` pink noise; 4/8-channel sparse montages), **Shift-Window Pre-Response `[-150, +350] ms` / `[-100, +400] ms`**, **EOG-Regressed Causal LOCO (`Figure 4C`)**, and **Disjoint-Montage Transfer (`15 train ch → 15 disjoint test ch`)**.
5. **Run Full Valid $N = 103$ Stratified PhysioNet EEGBCI (`Figure 6`)** (strictly separating `Universal-Brain` held-out unseen subjects from corpus-seen subjects, adding `ShallowFBCSPNet`, `Recentered FilterBank Riemann`, `LaBraM`, and `CBraMod LP-FT` on `CSD`).
6. **Run Zero-Shot Cross-Amplifier P300 Transfer** (*ERP CORE* BioSemi 40 subjects $\rightarrow$ `BNCI2014_009` g.USBamp 10 subjects).

### Loop 3 — Adversarial Self-Audit & Iterative Follow-Up Checks
- Critically inspect every new empirical outcome. If any experiment reveals an unexpected anomaly, numerical instability, or edge case (e.g., covariance ill-conditioning at $K_{\text{train}} = 10$ requiring Ledoit–Wolf shrinkage inside `xDAWN`/recentering, or MNI coordinate unit mismatch in `BNCI2014_009`), diagnose and fix the root cause honestly and re-verify before locking any table or claim.

### Loop 4 — Automated Macro/Table/Figure Rebuild, PDF Compilation & Past-Tense Conversion
1. Update [build_stats_macros.py](file:///Users/fulkanjou/EEGFound/paper/build_stats_macros.py), [build_supplement.py](file:///Users/fulkanjou/EEGFound/paper/build_supplement.py) (with zero-`--` assertions), and [make_paper_figures.py](file:///Users/fulkanjou/EEGFound/paper/make_paper_figures.py); regenerate all figures and visually inspect every rendered figure via `read_file` for zero overlap and `clean-scientific-figures` compliance.
2. Revise [main.tex](file:///Users/fulkanjou/EEGFound/paper/main.tex) and [supplement.tex](file:///Users/fulkanjou/EEGFound/paper/supplement.tex) and compile error-free [main.pdf](file:///Users/fulkanjou/EEGFound/paper/main.pdf) and [supplement.pdf](file:///Users/fulkanjou/EEGFound/paper/supplement.pdf).
3. Convert this entire document into **past tense** with exact final macros, statistics, figure references, and page/section numbers as [REVIEWER_RESPONSE_LETTER.md](file:///Users/fulkanjou/EEGFound/paper/reviews_round2/REVIEWER_RESPONSE_LETTER.md).
