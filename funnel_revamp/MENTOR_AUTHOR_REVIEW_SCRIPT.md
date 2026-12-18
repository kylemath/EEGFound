# THE FUNNEL AUDIT: A LIVE MENTOR–AUTHOR DEEP-DIVE REVIEW SESSION

**Scope:** Complete empirical, mathematical, code, LaTeX, and visual audit of `/Users/fulkanjou/EEGFound/funnel_revamp/`
**Coverage:** All 5 Modular Tables (`T1`–`T5`) and All 28 Figure Panels (`F1A`–`F7D`), Step by Step, Zero Skips
**Cast:**
- **AUTHOR (STUDENT)** — Lead doctoral researcher who architected and executed the consolidated four-stage progressive funnel revamp (`funnel_revamp/`). Sharp, deeply invested, proud of the engineering rigor, quietly bracing for the one edge case they hope won't get caught.
- **MENTOR** — Senior computational neuroscientist and psychophysiologist. Warm, razor-sharp, allergic to hand-waving, unimpressed by pretty plots until the code, math, macros, and physics all agree to three decimal places.

---

# ACT I — THE TABULAR BACKBONE (TABLES T1 THROUGH T5)

### SCENE 1: SETTING THE STAGE & TABLE T1 — MODELS, COHORTS, AND OVERLAP STRATIFICATION

**SETTING:** *Late Thursday afternoon, 4:45 PM, in a cluttered cognitive neuroscience lab office. Weak autumn sunlight slants across a desk crowded with two 27-inch monitors, an EEG cap resting on a styrofoam head, two chipped mugs of cooling coffee, and a whiteboard covered in half-erased block diagrams of transformer residual streams and scalp dipole arrows. The left monitor displays `funnel_revamp/tex/funnel_figures_storyboard.pdf` at 125% zoom; the right monitor runs VS Code with `funnel_revamp/04_build_funnel_macros_and_tables.py`, `funnel_revamp/tex/funnel_macros.tex`, and `funnel_revamp/run_all.sh` open in split panes.*

*(AUTHOR sits forward with a wireless mouse in hand, clicking to Page 1 of the compiled storyboard PDF. MENTOR leans back in a squeaky ergonomic chair, reading glasses perched low on their nose, holding a red Pentel pen over a legal pad.)*

**MENTOR:** *(tapping the legal pad)* Alright. Before we touch a single prose paragraph of the manuscript, we are going to walk through `funnel_revamp/` like hostile reviewers who have root access to your repo. Every table, every figure panel, one by one. No skipping, no "same as above." Show me the hypothesis, show me the code that built it, read me the exact numbers, give me your interpretation, and then let me try to break it. Deal?

**AUTHOR (STUDENT):** *(exhales, half-smiling)* Deal. And honestly, I'd rather you break it now than Reviewer 2 six months from now. Let's start with **Table T1** (`tab_T1_models_and_cohorts.tex`).

*(Subtext: Author feels confident about T1—it's the clean architectural registry that frames the entire paper—and hopes a smooth start sets a good rhythm.)*

[INNER MONOLOGUE — AUTHOR]
*Okay, T1 is clean. Every checkpoint is verified, all five models are laid out side by side, and the pretraining-overlap stratification is airtight. Let's walk through it cleanly and establish credibility right out of the gate.*

**AUTHOR (STUDENT):** **1. Hypothesis and Design.** Table T1 establishes the experimental foundation for the entire four-stage funnel. Our hypothesis for the benchmark design is that comparing EEG foundation models without stratifying by *architectural patch geometry*, *native signal conditioning*, and *pretraining-corpus overlap* leads to confounded conclusions—especially when evaluating `Universal-Brain` on ERP CORE tasks or `REVE-Large`/`LaBraM` on PhysioNet EEGBCI. So T1 maps all five open-weight foundation models against four distinct empirical regimes: strictly unseen ERP CORE (`P3`, `N2pc`), overlap-stratified ERP CORE (`N170`–`N400`, with a strict $N = 8$ holdout), cross-amplifier `BNCI2014_009`, PhysioNet `EEGBCI` (stratified onto `Universal-Brain`'s unseen $N = 20$ holdout), and our turnkey `Primary Author Laboratory Cohort` with verified 0% pretraining overlap.

**AUTHOR (STUDENT):** **2. Implementation Walkthrough.** *(switches focus to the right monitor, scrolling `funnel_revamp/04_build_funnel_macros_and_tables.py` lines 71–90)* Table T1 is emitted programmatically by `_write_tables()` in `04_build_funnel_macros_and_tables.py` into `tex/tab_T1_models_and_cohorts.tex`. The dynamic cohort counts and custom-cohort status are injected via `funnel_macros.tex`—specifically `\TotalERPCORETrials`, `\MIFullNSubs`, `\MIHoldoutNSubs`, and `\CustomCohortStatusText`, populated in `main()` lines 289–441 from `paper/stats_macros.tex`, `funnel_stats.json`, and `custom_cohort_results.json`.

**AUTHOR (STUDENT):** **3. Output and Verified Stats.** *(gestures to Table T1 on the left monitor)* Looking at the rendered table:
- `REVE-Large` (NeurIPS 2025, `brain-bzh/reve-large`): `390.1M` parameters, `1000 ms (T=1)` patch, `0.5–95 Hz, z-score, ±15`, overlap `No` on P3/N2pc, `No` on N170–N400, `No` on BNCI2014_009, `Yes*` on PhysioNet EEGBCI.
- `LUNA-Huge` (NeurIPS 2025, `PulpBio/LUNA (huge)`): `311.8M` parameters, `156 ms (T=7)` patch, `0.1–75 Hz, window z-score`, zero overlap across all cohorts.
- `Universal-Brain` (Meta FAIR 2026, `universal-brain-base`): `85.4M` parameters, `500 ms (T=2)` patch, `0.1–75 Hz, RobustScaler, ±20`, `No` on P3/N2pc, `Yes (32/40; N=8 Holdout)` on N170–N400, `No` on BNCI2014_009, `Holdout (N=20)` on PhysioNet EEGBCI.
- `LaBraM` (ICLR 2024, `labram-pretrained`): `5.8M` parameters, `1000 ms (T=1)` patch, `0.1–75 Hz, ÷100 μV`, `Yes*` on PhysioNet EEGBCI.
- `CBraMod` (ICLR 2025, `cbramod-pretrained`): `4.9M` parameters, `1000 ms (T=1)` patch, `0.3–75 Hz, ÷100 μV`, zero overlap across all cohorts.
And the caption expands `\TotalERPCORETrials` = `102,925` trials, `\MIFullNSubs` = `103`, `\MIHoldoutNSubs` = `20`, and `\CustomCohortStatusText` = `Awaiting Primary Recordings (Zero Simulated Data)`.

**AUTHOR (STUDENT):** **4. Caption Summary and Interpretation.** The caption frames T1 as the transparent provenance ledger: readers immediately see that encoder scale spans nearly two orders of magnitude (`4.9M` to `390.1M`), temporal granularity spans `156 ms` to `1000 ms`, and every downstream comparison respects strict participant-level holdouts where pretraining overlap exists.

*(MENTOR leans in, squinting at the left monitor, then points the red pen directly at the `PhysioNet EEGBCI` column.)*

[INNER MONOLOGUE — MENTOR]
*Clean layout, good provenance discipline... wait. Hold on. There's a superscript asterisk on `Yes*` for REVE-Large and LaBraM, and I don't see a footnote anywhere below `\bottomrule`. And wait—is `17,280` hardcoded in the caption? Let's check.*

**MENTOR:** **5. Critical Interrogation.** Two catches right out of the gate. First, look at `REVE-Large` and `LaBraM` under `PhysioNet EEGBCI`: both say `Yes*`. Where is the footnote explaining what the asterisk means?

**AUTHOR (STUDENT):** *(blinks, scans the bottom of Table T1 on the PDF, then checks line 86 of `04_build_funnel_macros_and_tables.py`)* Oh—shoot. In the older draft, `*` explained that PhysioNet EEGBCI was in their public pretraining corpus, whereas `Universal-Brain` had a known 20-subject holdout split. When I refactored `_write_tables()`, I dropped the `\footnotesize $^*$...` note below `\bottomrule`.

**MENTOR:** Second, look at your caption on line 74: you macro-expanded `\TotalERPCORETrials`, `\MIFullNSubs`, and `\MIHoldoutNSubs`, which is great—but `N = 40`, `N = 10`, and `17{,}280` for `BNCI2014_009` are hardcoded literals. Also, check `LUNA-Huge`'s `156 ms (T=7)`: at 200 Hz or 256 Hz, `7 × 156 ms = 1092 ms`. A reader will ask how you get `T=7` patches in a `1.0-second` epoch—is it 40-sample patches at 256 Hz with padding/overlap, or 1.0 s padded to 1.09 s? State the native sampling rate (`fs`) in the `Native Signal Conditioning` column so `T_{1s}` is self-evident!

**AUTHOR (STUDENT):** *(scribbling a note)* That's a great catch—`LUNA-Huge` runs at 256 Hz with 40-sample (`156.25 ms`) patches, so a 256-sample 1-second window yields `ceil(256/40) = 7` patches. Including the native sampling rate in Column 6 makes the arithmetic transparent.

**MENTOR:** **6. Agreed Changes for T1.**
1. Add an explicit table footnote below `\bottomrule` defining `Yes*` (included in public pretraining corpus without an official participant-level holdout list).
2. Add native sampling rate (`200 Hz` / `256 Hz`) to the `Native Signal Conditioning` column so `Patch (T_{1s})` is mathematically self-consistent.
3. Macro-ize `BNCI2014_009` cohort size (`N = 10`, `17,280` trials) in `04_build_funnel_macros_and_tables.py` so zero empirical counts remain hardcoded.

**AUTHOR (STUDENT):** Agreed. Moving to **Table T2**.

---

### SCENE 2: TABLE T2 — COMPLETE SEVEN-PARADIGM ERP CORE BENCHMARK, CROSS-AMPLIFIER TRANSFER, AND CUSTOM COHORT SLOT

**SETTING:** *AUTHOR scrolls the PDF to Table T2 (`tab_T2_erpcore_7task_and_custom.tex`) and opens `04_build_funnel_macros_and_tables.py` lines 92–118 alongside `tex/funnel_macros.tex` lines 886–969.*

**AUTHOR (STUDENT):** **1. Hypothesis and Design.** Table T2 is the complete Stage 1 empirical scoreboard. Our central hypothesis is that EEG foundation models do **not** enjoy a universal advantage over classical psychophysiological pipelines; instead, their performance is governed by a regime-dependent hierarchy: (i) within participants, regularized Riemannian geometry (`Recentered xDAWN Riemannian`) should match or beat frozen FMs; (ii) across participants, `Universal-Brain` should lead on sustained, high-amplitude active potentials like `P3`, tie on other active tasks (`ERN`, `LRP`, `N400`, `N170`, `N2pc`), and *fail* to beat classical/CNN baselines on brief, passive, response-free transients (`MMN`) due to coarse-patch dilution. T2 also embeds the cross-amplifier `g.USBamp` transfer column and the reserved `Primary Author Cohort` column.

**AUTHOR (STUDENT):** **2. Implementation Walkthrough.** `_write_tables()` writes `tab_T2_erpcore_7task_and_custom.tex` with 12 rows (7 zero-pretraining baselines + 5 frozen FMs) and 9 data columns. Every ERP CORE cell uses a pre-formatted macro `\TCell<Task><Model>` inherited from `paper/stats_macros.tex` (e.g., `\TCellPThreeUB` = `\textbf{0.761} / \underline{\textbf{0.819}}`), where underline-bold marks the column leader and bold marks models statistically indistinguishable from the leader ($p > 0.05$, two-sided paired $t$-test). The rightmost column binds `\CustomRecXDAWNWithin`, `\CustomUBCross`, etc., which expand to `\CustomPendingBadge` (`[PendingData]`) whenever `custom_cohort_results.json` has `status == "pending_data"`.

**AUTHOR (STUDENT):** **3. Output and Verified Stats.** Reading directly from `funnel_macros.tex`:
- **P3 ($N = 40$ Within / Cross):** `Recentered xDAWN` leads within-participant at **0.775** (cross `0.769`); `Universal-Brain` leads cross-participant at **0.819** (within `0.761`, statistically tied with xDAWN), ahead of `REVE-Large` (`0.768 / 0.795`), `Matched Linear+PSD` (`0.751 / 0.787`), `EEGNet Matched` (`0.655 / 0.778`), `LUNA-Huge` (`0.741 / 0.774`), `CBraMod` (`0.695 / 0.730`), and `LaBraM` (`0.619 / 0.648`).
- **N2pc ($N = 40$):** `Recentered xDAWN` leads within (`0.712 / 0.703`); `EEGNet Matched` (`0.643 / 0.720`) and `Universal-Brain` (`0.690 / 0.720`) tie cross-participant, alongside `Matched Linear+PSD` (`0.677 / 0.712`) and `REVE-Large` (`0.684 / 0.712`).
- **N170 ($N = 8$ holdout cross):** `Universal-Brain` leads within (`0.869 / 0.759`), tying `Matched xDAWN` (`0.837 / 0.759`) on cross-participant holdout, with `Matched Linear+PSD` (`0.752`), `EEGNet` (`0.750`), and `Recentered xDAWN` (`0.749`) all statistically tied.
- **ERN ($N = 8$):** `Recentered xDAWN` leads within (`0.941 / 0.932`), `Universal-Brain` leads cross (`0.939 / 0.954`), statistically tied with `REVE-Large` (`0.951`), `EEGNet` (`0.948`), and `Matched Linear+PSD` (`0.934`).
- **LRP ($N = 8$):** `Recentered xDAWN` leads within (`0.874 / 0.865`), `Universal-Brain` leads cross (`0.841 / 0.874`), tied with `REVE-Large` (`0.871`), `Recentered xDAWN` (`0.865`), and `EEGNet` (`0.863`).
- **Passive MMN ($N = 8$, `39,227` trials):** `Canonical MVPA` leads within (`0.603 / 0.619`), `EEGNet Canonical` leads cross (`0.567 / 0.637`), followed by `EEGNet Matched` (`0.635`), `Recentered xDAWN` (`0.623`), `Matched xDAWN` (`0.623`), `Canonical MVPA` (`0.619`), and `Matched Linear+PSD` (`0.615`)—every single one beating ALL five FMs (`REVE-Large` `0.608`, `Universal-Brain` `0.604`, `CBraMod` `0.585`, `LUNA-Huge` `0.584`, `LaBraM` `0.546`)!
- **N400 ($N = 8$):** `REVE-Large` leads within (`0.722 / 0.752`), `Universal-Brain` leads cross (`0.717 / 0.770`), tied with `Matched xDAWN` (`0.760`).
- **g.USBamp (`BNCI2014_009`, Unref → CAR 0.5 s / LOO):** `Universal-Brain` (`0.463 → 0.543 / 0.901`), `REVE-Large` (`0.437 → -- / 0.898`), `LUNA-Huge` (`-- → 0.584 / --`), `Recentered xDAWN` (`-- → 0.556 / 0.888`), `Matched Linear+PSD` (`0.422 → 0.494 / 0.894`), `EEGNet Matched` (`-- → -- / 0.897`).

**AUTHOR (STUDENT):** **4. Caption Summary and Interpretation.** The caption highlights the exact double dissociation: foundation models are neither magic bullets nor useless. On sustained active oddball `P3`, `Universal-Brain` earns a real cross-participant lead; on passive auditory `MMN` with zero motor response, every classical and scratch-CNN baseline beats every FM.

*(MENTOR taps the `g.USBamp` column of Table T2, frowning slightly.)*

[INNER MONOLOGUE — MENTOR]
*Wait a second. Look at `LUNA-Huge` in the `g.USBamp` column of Table T2: `-- -> 0.584 / --`. But I'm pretty sure Figure F2B plots LUNA-Huge at Unref 1.0 s AND at In-Domain 9 Subs (LOO)! Why are those dashes in Table T2 when the numbers exist in `round2_consolidated_audit.json`?*

**MENTOR:** **5. Critical Interrogation.** Hold on. Look at the `g.USBamp` column in Table T2 for `LUNA-Huge` (`-- → 0.584 / --`), `Recentered xDAWN` (`-- → 0.556 / 0.888`), and `EEGNet Matched` (`-- → -- / 0.897`). Didn't you run `LUNA-Huge` on `Unref 1.0 s` and `In-Domain LOO`? And didn't you run `Recentered xDAWN` on `Unref 1.0 s`? Because if they're in `round2_consolidated_audit.json` and plotted in Figure F2B, putting `--` in Table T2 makes the table look incomplete and inconsistent with Figure F2B!

**AUTHOR (STUDENT):** *(quickly opens `05_make_funnel_figures.py` lines 448–455)* Oh! You're completely right! In `make_figF2`, `bnci_series` loads `zu.get("FM_luna_huge")`, `gl["FM_luna_huge"]["9"]`, `zu.get("Recentered_xDAWN_Riemann")`, and `zu.get("EEGNet_Matched")` directly from `round2_consolidated_audit.json`! They just weren't wired into `paper/stats_macros.tex` originally, so Table T2 still had `--` in those slots.

**MENTOR:** And one more subtle thing in T2's caption: for `N170`, `ERN`, `LRP`, `MMN`, and `N400`, the column header says `N170 (N=8)`, while the caption says `Within-Participant (N = 40) / Cross-Participant ... strictly held-out N = 8`. Make sure the reader knows that the *first* number in `N170 (N=8)` is still $N = 40$ within-participant (or $N = 39$ for `ERN`, since `\NERNSubs` is `39`!), and only the *second* number is the $N = 8$ unseen holdout! Speaking of which, `ERN` has $N = 39$ participants, not 40—mention that explicitly in the caption!

**AUTHOR (STUDENT):** **6. Agreed Changes for T2.**
1. Export the missing `g.USBamp` macros (`LUNA-Huge` Unref & LOO, `Recentered xDAWN` Unref, `EEGNet` Unref) in `04_build_funnel_macros_and_tables.py` so Table T2 matches Figure F2B 1-to-1 with zero spurious `--` cells.
2. Clarify in the T2 caption and column headers that Within-Participant uses all valid subjects ($N = 40$; $N = 39$ for `ERN`), while Cross-Participant uses $N = 40$ on `P3`/`N2pc` and the strictly unseen $N = 8$ holdout on `N170`–`N400`.

---

### SCENE 3: TABLE T3 — PSYCHOMETRICS, POWER, CONSTRUCT SPECIFICITY, AND REACTION-TIME COUPLING

**SETTING:** *AUTHOR advances the storyboard PDF to Page 2, zooming into Table T3 (`tab_T3_psychometrics_power_specificity.tex`), while displaying `04_build_funnel_macros_and_tables.py` lines 120–146 and 378–396 on the right monitor.*

**AUTHOR (STUDENT):** **1. Hypothesis and Design.** Table T3 addresses the core psychophysiological question: *If a foundation model achieves higher single-trial AUROC, does it actually give a cognitive neuroscientist a better measurement of the P300 construct?* We hypothesized a **reliability–specificity dissociation**: cross-participant FMs should boost group effect size ($d_z$), standardized measurement precision (`SNR/SME`), and small-sample statistical power ($N = 12, K = 10/20$), *but* because they pool broadband non-P300 variance (motor prep, ocular, spectral), their individual-differences construct specificity against artifact-cleaned midline `Pz` P300 should lag behind a fixed cross-participant `Canonical MVPA` hyperplane—and within-participant decoders should collapse in construct specificity because per-subject hyperplane calibration removes between-subject amplitude scaling.

**AUTHOR (STUDENT):** **2. Implementation Walkthrough.** `_write_tables()` generates `tab_T3_psychometrics_power_specificity.tex` with 11 rows: 2 univariate `Pz` anchors (`Raw` and `Cleaned`), 4 Within-Participant estimators, and 5 Cross-Participant estimators. Most psychometric macros (`\PsychAUROC*`, `\PsychRSB*`, `\PsychDZ*`, `\PsychSNR*`, `\PsychPartRClean*`, `\PsychDisattCleanBiv*`, `\PsychDisattCleanRes*`, `\PsychRTRho*`, `\PsychRTQ*`) come from `paper/stats_macros.tex`, while the small-sample power cells (`\PsychPowTen*`, `\PsychPowTwenty*`) are computed in `04_build_funnel_macros_and_tables.py` lines 379–395 directly from `results/psychophysiology_expansion.json` (`power_grid_NxK["12"]["10"]` and `["12"]["20"]`).

**AUTHOR (STUDENT):** **3. Output and Verified Stats.** Quoting exact macro values from `funnel_macros.tex`:
- **Anchors:** `Raw Univariate ERP (Pz)`: AUROC `0.648`, $r_{\mathrm{SB}}$ `0.327`, $d_z$ `1.51`, `SNR/SME` `1.84`, Power `43% / 55%`, Partial $r$ vs. Cleaned `Pz` `0.686` (`[shared-Pz trials]`), Target RT $\rho = -0.033$ ($q = 0.338$). `Cleaned Univariate ERP (Pz)`: AUROC `0.667`, $r_{\mathrm{SB}}$ `0.696`, $d_z$ `1.43`, `SNR/SME` `2.57`, Power `54% / 79%`, Target RT $\rho = -0.004$ ($q = 0.879$).
- **Within-Participant (all collapse in construct specificity):** `Within Canonical MVPA` ($r_{\mathrm{SB}} = 0.950$, partial $r$ vs. Cleaned `Pz` $= -0.051$), `Within Matched Linear+PSD` ($r_{\mathrm{SB}} = 0.949$, partial $r = -0.054$), `Within Universal-Brain` ($r_{\mathrm{SB}} = 0.901$, partial $r = 0.080$), `Within REVE-Large` ($r_{\mathrm{SB}} = 0.918$, partial $r = 0.084$, RT $\rho = +0.096, q = 0.008$).
- **Cross-Participant:**
  - `Cross Universal-Brain` leads AUROC (`0.819`), $d_z$ (`2.72`), `SNR/SME` (`7.27`), and Power (`98% / 100%`), with $r_{\mathrm{SB}} = 0.863$, Partial $r$ vs. Cleaned `Pz` $= 0.329$ (`[0.42 / 0.45]` disattenuated), RT $\rho = +0.073$ ($q = 0.026$).
  - `Cross Canonical MVPA` leads **Construct Specificity** against both Raw `Pz` (`0.552`) and Cleaned `Pz` (`0.509`, disattenuated `[0.71 / 0.79]`), despite lower AUROC (`0.739`) and Power (`83% / 95%`).
  - `Cross Matched Linear+PSD` leads cross-participant $r_{\mathrm{SB}}$ (`0.893`), Power `95% / 100%`, but drops to `0.165` (`[0.21 / 0.22]`) against Cleaned `Pz`.
  - `Cross REVE-Large` leads Target RT coupling ($\rho = +0.116, q = 0.007$), Power `98% / 100%`, but has the lowest cross-participant Cleaned-`Pz` specificity (`0.139`, `[0.18 / 0.19]`).
  - `Cross LUNA-Huge`: AUROC `0.774`, $r_{\mathrm{SB}} = 0.873$, Power `95% / 100%`, Cleaned-`Pz` partial $r = 0.223$ (`[0.29 / 0.30]`), RT $\rho = +0.088$ ($q = 0.008$).

**AUTHOR (STUDENT):** **4. Caption Summary and Interpretation.** Table T3 proves our hypothesis with surgical precision: `Universal-Brain` is a powerhouse for *group-level detection* (`98%` power at $N=12, K=10$ vs. `43%` for raw univariate `Pz`), yet if your scientific goal is *individual-differences measurement of parietal P3b*, fixed cross-participant `Canonical MVPA` (`r = 0.509`, disattenuated `0.71–0.79`) is the clear winner, and within-participant decoding is actively fatal (`r ≈ 0`) to between-subject construct validity.

*(MENTOR taps the Target RT $\rho$ column and raises an eyebrow.)*

[INNER MONOLOGUE — MENTOR]
*Look at the sign of Target RT $\rho$: `+0.116` for REVE-Large, `+0.114` for Cross MVPA, `+0.073` for Cross UB. Wait—is a positive $\rho$ meaning higher P3 decoder score = SLOWER reaction time? Or faster? Readers ALWAYS misread the sign of RT correlations unless you state the direction in the caption. And wait—why is `Recentered xDAWN` missing from Table T3?*

**MENTOR:** **5. Critical Interrogation.** Two sharp questions on Table T3. First, why is `Recentered xDAWN Riemannian`—your within-participant leader in Table T2—missing from Table T3? Reviewers will ask whether Riemannian geometry shares the same construct-specificity profile as `Canonical MVPA` or `Matched Linear+PSD`. Second, look at the rightmost column, `Target RT ρ`: all five cross-participant decoders have *positive* Spearman correlations (`+0.073` to `+0.116`), whereas univariate `Pz` is `-0.033` / `-0.004`. What does a *positive* $\rho$ mean biologically? Higher decoder decision logit on *slower* target trials? Because in oddball tasks, slower target RTs often have larger late P3b / sustained motor-monitoring potentials or post-stimulus drift—if you don't state the sign convention in the caption, readers will assume positive means "faster" or "better."

**AUTHOR (STUDENT):** *(nods briskly)* Yes! Positive $\rho$ means higher single-trial target decision score correlates with *longer* (slower) target reaction time—reflecting late sustained decision/motor-execution components within the `[0, 1000] ms` epoch. And adding `Recentered xDAWN` to the psychometric expansion is super clean to note. Also, notice in row 139–140: we bolded `Power (98% / 100%)` on `Cross Universal-Brain`, even though `Cross REVE-Large` ALSO achieves `98% / 100%`! We should bold both ties consistently.

**MENTOR:** Good eye catching your own bolding inconsistency! **6. Agreed Changes for T3.**
1. Bold `Cross REVE-Large`'s `98% / 100%` power cell to match `Cross Universal-Brain` (both tie at `98% / 100%`).
2. Explicitly state the sign convention of `Target RT ρ` in the T3 caption (positive $\rho$ = higher decoder target score on slower-RT trials).
3. Add a brief note explaining why Table T3 evaluates the 11 linear/FM estimators from the psychometric battery (and schedule `Recentered xDAWN` for the next expansion run if reviewers request it).

---

### SCENE 4: TABLE T4 — CONSOLIDATED MECHANISTIC CONTROLS & WHITE-BOX AUDIT

**SETTING:** *AUTHOR scrolls to Table T4 (`tab_T4_whitebox_and_controls.tex`) and opens `04_build_funnel_macros_and_tables.py` lines 148–178 and `02_run_missing_controls_and_inlp.py` lines 187–258.*

**AUTHOR (STUDENT):** **1. Hypothesis and Design.** Table T4 is the unified Stage 3 + Stage 4 mechanistic ledger. Panel A tests all five foundation models on the same P3 ($N = 40$) mechanistic triplet—pretrained intact waveforms, 3-seed random-initialization floor, and per-trial Fourier phase-scrambled surrogates—paired with heavy-tailed weight spectroscopy (CSN $\alpha$), cross-session 40-way biometric participant identification (`P3 → N2pc`), and held-out unseen-participant ocular erasure (`LEACE r=2` vs. `Std. INLP r=32`). Panel B consolidates the five targeted white-box causal interventions inside `Universal-Brain`: pre-response edge ringing, 1:1 RT matching, dipole-preserving multi-query readouts, hidden register-token causal ablations, and 5-modality `EEG → MEG` stem transfer.

**AUTHOR (STUDENT):** **2. Implementation Walkthrough.** In `04_build_funnel_macros_and_tables.py`, Panel A merges previously computed `LUNA-Huge`, `Universal-Brain`, and `REVE-Large` random/phase controls from `paper/stats_macros.tex` with the newly executed `CBraMod` and `LaBraM` 3-seed controls and standardized `INLP`/`LEACE` sweeps from `funnel_revamp/02_run_missing_controls_and_inlp.py` (`funnel_controls_and_inlp_v2.json`, lines 346–364). Panel B pulls HTSR $\alpha$, biometric ID, register ablation, and multimodal stem-swap macros from `mech_interp/results/pillar{1,2,3,7}_*.json` (lines 397–430).

**AUTHOR (STUDENT):** **3. Output and Verified Stats.** Reading directly from `funnel_macros.tex`:
- **Panel A (P3 Pretrained / Random-Init / Lift / Phase-Scrambled / CSN $\alpha$ / 40-Way ID / Unmod VEOG $R^2$ / LEACE $r=2$ & Std. INLP $r=32$):**
  - `LUNA-Huge` ($D=128$, 156 ms): `0.774` / `0.722` / `+0.053` ($p < 0.0001$) / `0.564` / $\alpha = 3.10$ / `--` / `--` / `--`.
  - `Universal-Brain` ($D=768$, 500 ms): `0.819` / `0.755` / `+0.064` ($p < 0.0001$) / `0.600` / $\alpha = 3.86$ / `89.7%` (rand `18.1%`) / `0.841` / `+0.436` / `+0.786`.
  - `REVE-Large` ($D=1280$, 1000 ms): `0.795` / `0.770` / `+0.025` ($p < 0.0001$) / `0.627` / $\alpha = 2.68$ / `87.4%` (rand `18.8%`) / `0.821` / `+0.304` / `+0.597`.
  - `CBraMod` ($D=200$, 1000 ms): `0.730` / `0.751` / **$-0.022$** ($p = 0.002$) / `0.608` / $\alpha = 2.31$ / `33.0%` / `0.856` / **$-0.008$** / `+0.497`.
  - `LaBraM` ($D=200$, 1000 ms): `0.648` / `0.714` / **$-0.066$** ($p < 0.0001$) / `0.541` / `--` / `--` / `--` / `--`.
- **Panel B (`Universal-Brain` Controls):**
  - Pre-Response (`0–350 ms`, before `421 ms` median RT): Hard Zero-Mask `0.520` → Cosine Taper `0.679` → Shifted `[-150, +350] ms` `0.715`.
  - 1:1 RT-Matched ($\Delta\mathrm{RT} = 0\text{ ms}$): `Universal-Brain` `0.788` vs. `Matched Linear+PSD` `0.759` ($\Delta = +0.029, p = 0.0008$).
  - Multi-Query Cross-Attention (`N2pc`): Global Mean `0.585` → $Q=1$ `0.674` → $Q=4$ `0.710` ($p = 0.0002$; Ridge `0.720`).
  - Hidden Register Tokens (`Tokens 60..63`, $N = 8$ Holdout): Intact `0.758` → Mean-Clamped `0.756` ($\Delta = -0.0023$) vs. Zero-Ablated `0.739` (attention-sink mass up to `96.1%`).
  - Five-Modality Subspace & `EEG → MEG` Stem Swap: `EEG ↔ MEG` `14.54×` enrichment vs. `EEG ↔ fNIRS` `1.04×`; full MEG stem swap yields `CKA = 0.938`, P3 `0.752` vs. `0.758` (`99.2%` retention).

**AUTHOR (STUDENT):** **4. Caption Summary and Interpretation.** Table T4 reveals two dramatic results: first, pretraining is not monotonically beneficial for frozen linear probing—on `CBraMod` (`-0.022, p = 0.002`) and `LaBraM` (`-0.066, p < 0.0001`), masked-reconstruction pretraining actually *reduces* frozen linear P3 probeability below a randomly initialized reservoir! Second, width controls ocular linear erasability: rank-2 oblique `LEACE` completely erases unseen-participant VEOG in narrow `CBraMod` (`-0.008`), yet leaves `+0.436` in `Universal-Brain` and `+0.304` in `REVE-Large`.

*(MENTOR leans forward sharply, tapping line 172 of `04_build_funnel_macros_and_tables.py` AND pulling up the terminal output from `funnel_controls_and_inlp_v2.json`.)*

[INNER MONOLOGUE — MENTOR]
*Two things immediately jump out. First, `96.1\%` on line 172 is hardcoded! Second—and WAY more important scientifically—let's check the L2 norms of `CBraMod` and `LaBraM` random init! The table caption says "three-seed norm-verified randomly initialized weights", yet I just saw `cbramod` stem norm `0.127` vs `cbramod_rand` stem norm `8.89`—a 70-fold mismatch!*

**MENTOR:** **5. Critical Interrogation.** Stop right there! First, quick hygiene check: on line 172 of `04_build_funnel_macros_and_tables.py`, `(up to $96.1\%$ mass)` is hardcoded in the LaTeX string instead of coming from `pillar3_causal_patching_heads.json`. Fix that. Second—and this is a *major* scientific check—your caption calls the Panel A random-init column *"three-seed norm-verified randomly initialized weights."* Let's inspect `funnel_controls_and_inlp_v2.json` for `CBraMod` and `LaBraM`. Look at `pretrained_norms` vs. `random_init_safe_norms_seed12345`:
- For `CBraMod`: pretrained stem L2 norm is `0.127` and final token L2 norm is `1.33`; random-init stem norm is `8.89` and final token norm is `14.22`! That's a **70-fold** stem norm difference and **10.7-fold** final-token norm difference!
- For `LaBraM`: pretrained final token norm is `54.13`, random-init is `14.14`—a **3.8-fold** difference!
Now, your downstream Ridge probe standardizes features (`(X - mu) / sd`), so raw scale at the final layer cancels in the linear probe, *meaning* the negative pretraining lift (`-0.022` for `CBraMod`, `-0.066` for `LaBraM`) is likely still real (driven by masked-reconstruction top-layer compression, as you show in F5C)—**but** you cannot call `CBraMod` and `LaBraM` "norm-matched" or "norm-verified" without disclosing that their random-init activations are finite and non-exploding (hence "norm-audited"), not matched 1:1 to pretrained norms!

**AUTHOR (STUDENT):** *(eyes widening slightly, checking the JSON numbers)* Whoa—you caught a real distinction. For `Universal-Brain` (`35.0` vs. `28.5`) and `LUNA-Huge` (`25.3` vs. `24.8`), the stem norms were closely matched, whereas for `CBraMod` and `LaBraM` we *measured* the norms to verify zero exploding/vanishing activations (`14.22` and `14.14`—unit-variance LayerNorm outputs of `sqrt(200) = 14.14`!), rather than rescaling them to match pretrained weights. Saying "norm-audited (non-degenerate, verified finite LayerNorm scale)" instead of "norm-verified" is way more accurate and defensible!

**MENTOR:** Exactly! `sqrt(200) = 14.142`—that's literally standard LayerNorm with unit $\gamma$ on $D=200$, which proves the random init is numerically healthy, NOT collapsed! Explaining *why* `final_encoder_token_l2_norm = 14.14` is actually a huge strength if you phrase it accurately. Also, why do `LUNA-Huge` and `LaBraM` have `--` for CSN $\alpha$, Biometric ID, and Ocular Erasure? State in the caption that white-box spectroscopy/erasure focused on the three primary architectures (`Universal-Brain`, `REVE-Large`, `CBraMod`, plus `LUNA-Huge` for CSN $\alpha$) so those dashes look intentional rather than forgotten.

**AUTHOR (STUDENT):** **6. Agreed Changes for T4.**
1. Macro-ize `96.1%` register attention-sink mass from `pillar3_causal_patching_heads.json` in `04_build_funnel_macros_and_tables.py`.
2. Reword "norm-verified" to "norm-audited (verified non-degenerate finite activation norms)" and report the exact `CBraMod`/`LaBraM` stem & final token norms (noting $\sqrt{200} = 14.14$ LayerNorm scale) in the supplementary audit or caption.
3. Explicitly note in the T4 caption the exact subset of encoders included in the white-box biometric/erasure pillars so `--` entries in `LUNA-Huge` and `LaBraM` are transparently scoped.

---

### SCENE 5: TABLE T5 — OPERATIONAL DECISION GUIDE FOR HUMAN PSYCHOPHYSIOLOGY

**SETTING:** *AUTHOR scrolls to Table T5 (`tab_T5_practical_decision_guide.tex`) and opens `04_build_funnel_macros_and_tables.py` lines 180–201.*

**AUTHOR (STUDENT):** **1. Hypothesis and Design.** Table T5 translates our entire empirical and white-box audit into an actionable decision guide for cognitive neuroscientists and BCI engineers. Instead of declaring a single "best model," T5 maps eight concrete experimental regimes (within-participant ERP, brief passive transients like `MMN`, ultra-brief calibration, cross-participant P300 group power, individual-differences construct specificity, disjoint-montage/cross-amplifier transfer, lateralized `N2pc`/motor imagery, and integrating a new laboratory cohort) to a recommended pipeline, a mandatory methodological control, and a measured compute cost.

**AUTHOR (STUDENT):** **2. Implementation Walkthrough.** `_write_tables()` emits `tab_T5_practical_decision_guide.tex` as a 4-column table referencing `\NPThreeTrials` (`8,000`), `\TimePThreeMVPATotalS` (`42`), `\TimePThreeUBFwdS` (`21.8`), and `\TimePThreeUBTotalS` (`233`) from `funnel_macros.tex`.

**AUTHOR (STUDENT):** **3. Output and Verified Stats.**
- Within-participant ERP ($\ge 100$ trials): `Recentered xDAWN` or `Canonical MVPA`, `42–87 s total (CPU only)`.
- Brief passive transients (`MMN`): `EEGNet` or `Recentered xDAWN`, `75–336 s total (CPU / lightweight GPU)`.
- Ultra-brief calibration ($K_{\mathrm{train}} \le 20$ or $N_{\mathrm{train}} \le 8$) & Cross-participant active P300 group power: EOG-regressed EEG + frozen `Universal-Brain` structured spatiotemporal ridge, `21.8 s GPU forward (233 s total)`.
- Individual-differences construct specificity: Fixed cross-participant `Canonical MVPA` hyperplane, `42 s total (CPU only)`.
- Disjoint-montage / cross-amplifier P300: Common-average-referenced EEG + `Universal-Brain` MNI-region readout, `21.8 s GPU forward`.
- Lateralized `N2pc` or sensorimotor imagery: EOG-regressed / full-cap Surface Laplacian `CSD` + `Rec. FB-Riemann` or `CBraMod Fine-Tuned`, `Seconds (CPU) / 10–25 min (GPU FT)`.
- Integrating a new lab cohort: `03_custom_dataset_pipeline.py` via `./funnel_revamp/run_all.sh`, `Automated end-to-end`.

**AUTHOR (STUDENT):** **4. Caption Summary and Interpretation.** Table T5 serves as the practical takeaway card for the Discussion: a researcher can look up their experimental regime and immediately see both the highest-validity pipeline and the exact control required to keep themselves honest.

*(MENTOR circles three numbers on the legal pad with the red pen.)*

[INNER MONOLOGUE — MENTOR]
*Hardcoded timings again: `87`, `75--336`, `10--25 min`. And wait—Row 8 tells the reader that `03_custom_dataset_pipeline.py` runs "3-seed norm-checked rand-init, EOG/CSD" automatically end-to-end! We will definitely audit `03_custom_dataset_pipeline.py` when we get to Figure F7, because I want to verify whether it actually does all that!*

**MENTOR:** **5. Critical Interrogation.** Look at the `Measured Compute Cost` column in Table T5: you macro-ized `\TimePThreeMVPATotalS` (`42`), `\TimePThreeUBFwdS` (`21.8`), and `\TimePThreeUBTotalS` (`233`), yet `--87~s total`, `75--336~s total`, and `10--25~min` are hardcoded literals! Worse, what hardware were those measured on—Apple MPS, an NVIDIA L40S on Vulcan, or CPU? A compute cost without specifying the hardware device is uninformative. And flag Row 8 (`03_custom_dataset_pipeline.py` claiming `3-seed norm-checked rand-init, EOG/CSD`)—we are going to check that exact code in Act VIII!

**AUTHOR (STUDENT):** *(winces slightly, already remembering `03_custom_dataset_pipeline.py`)* Fair—and let's definitely audit `03_custom_dataset_pipeline.py` line by line in Act VIII. For Table T5 right now, I'll macro-ize the remaining timings and state the exact hardware specification in the T5 caption.

**MENTOR:** **6. Agreed Changes for T5.**
1. Macro-ize `87 s` (xDAWN total) and `75–336 s` (`EEGNet` / `Recentered xDAWN`) from timing logs in `04_build_funnel_macros_and_tables.py` so zero compute numbers are hardcoded.
2. Specify the exact compute hardware (CPU + GPU model) in the Table T5 caption.
3. Align Row 8's `Mandatory Methodological Control` wording with the actual verified capabilities of `03_custom_dataset_pipeline.py` once audited in Act VIII.

*(End of Act I. AUTHOR takes a sip of coffee and scrolls the storyboard PDF to Page 3: Figure F1.)*


---

# ACT II — FIGURE F1 (STAGE 1A: BENCHMARK HIERARCHY & CALIBRATION CROSSOVERS)

**SETTING:** *The left monitor displays `figures/figF1_stage1a_benchmark_and_crossovers.png` (2×2 layout, 300 DPI) alongside `tex/fig_F1_stage1a_benchmark_and_crossovers.tex`. The right monitor shows `funnel_revamp/05_make_funnel_figures.py` lines 171–365 and `style_registry.py`.*

### SCENE 1: PANEL F1A — UNSEEN-PARADIGM PARTICIPANT TRAJECTORIES (P3 AND N2PC, N = 40)

**AUTHOR (STUDENT):** **1. Hypothesis and Design.** Panel F1A tests whether group-mean differences between classical domain leaders and frozen `Universal-Brain` on the two strictly unseen ERP CORE paradigms (`P3` and `N2pc`, $N = 40$) hold consistently across individual participants, and whether within-participant vs. cross-participant regimes flip the winner.

**AUTHOR (STUDENT):** **2. Implementation Walkthrough.** In `05_make_funnel_figures.py`, `make_figF1_stage1a_benchmark_and_crossovers()` (lines 186–248) calls `_draw_slope_pair()` (lines 135–168) four times:
- `P3 Within`: `Recentered xDAWN` (`cons["recentered_xdawn_all7"]["P3"]["within_40sub"]`) vs. `Universal-Brain` (`p3["foundation_models_frozen"]["ub_base"]["struct_within_40sub"]`).
- `P3 Cross`: `Matched Linear and Spectral Power` (`p3["classical"]["Matched_MVPA_PSD_LR"]["cross_40sub"]`) vs. `Universal-Brain` (`struct_cross_40sub`).
- `N2pc Within`: `Recentered xDAWN` vs. `Universal-Brain`.
- `N2pc Cross`: `Matched Linear and Spectral Power` vs. `Universal-Brain`, plus an offset teal hexagon (`centers[3] - dx - 0.14`) disclosing `EEGNet` (Matched) from `t2["N2pc_cross"]["means"]["EEGNet_Matched"]`.
Every estimator pulls its unique `(color, marker, linestyle)` signature from `style_registry.py`: `Recentered xDAWN` (`#008B74`, downward triangle `v`), `Matched Linear+PSD` (`#005A9C`, plus `P`), `EEGNet` (`#2B9EB3`, hexagon `h`), and `Universal-Brain` (`#D55E00`, circle `o`).

**AUTHOR (STUDENT):** **3. Output and Verified Stats.** Visually, F1A shows 40 gray paired trajectory lines per column with bold black mean connectors and SEM error bars, plus generous headroom (`ylim = 0.45..1.16`) so the 2×2 legend sits cleanly above `1.0` without touching a single point. Exact verified macro values:
- `P3 Within`: `Recentered xDAWN` `0.775` vs. `Universal-Brain` `0.761` (`Universal-Brain` higher in `17 / 40` participants, $\mathrm{BF}_{01} = 2.72$).
- `P3 Cross`: `Universal-Brain` `0.819` vs. `Matched Linear+PSD` `0.787` ($\Delta = +0.031, q_{\mathrm{FDR}} = 0.0004$, `Universal-Brain` higher in `31 / 40` participants).
- `N2pc Within`: `Recentered xDAWN` `0.712` vs. `Universal-Brain` `0.690` (`Universal-Brain` higher in `14 / 40`).
- `N2pc Cross`: `EEGNet Matched` (`0.720`, teal hexagon) and `Universal-Brain` (`0.720`) tie, with `Matched Linear+PSD` at `0.712` (`Universal-Brain` higher than linear-spectral in `22 / 40`).

**AUTHOR (STUDENT):** **4. Caption Summary and Interpretation.** The caption emphasizes that `Universal-Brain`'s cross-participant advantage on `P3` (`31 / 40` participants) is real and consistent, *not* driven by two outliers, whereas within participants (`17 / 40` on `P3`, `14 / 40` on `N2pc`) and on cross-participant `N2pc` (`22 / 40`, tied with scratch `EEGNet`), classical and lightweight CNN baselines match or outperform it.

*(MENTOR squints closely at the rightmost cluster of Panel F1A on the left monitor.)*

[INNER MONOLOGUE — MENTOR]
*Nice headroom, zero legend collisions, clean slopegraphs. Wait—look at that lone teal hexagon for `EEGNet` on `N2pc Attention Cross-Participant`. It's floating slightly to the left of `Matched Linear and Spectral Power` with no per-subject dots and no connecting lines, and the legend just says `EEGNet` (not `EEGNet Matched`)!*

**MENTOR:** **5. Critical Interrogation.** Panel F1A is very clean—love the 40 individual trajectories and the headroom above `1.0`. Two small precision points: first, why does the legend say `EEGNet` when Table T2 has *two* `EEGNet` variants (`Canonical 0.1–30 Hz` at `0.704` vs. `Matched 0.1–75 Hz` at `0.720`) and you plotted `EEGNet_Matched`? Second, visually, that lone teal `EEGNet` hexagon at `centers[3] - dx - 0.14` looks slightly orphaned because it has only a mean ± SEM errorbar while the other two have 40 faint dots and slope lines—make sure the caption explicitly notes that `EEGNet` is plotted as group mean ± SEM (to avoid tri-node line clutter). Also, notice `y = 1.16` leaves blank white space above `1.0`—which is actually helpful for the legend, and you properly restricted `yticks` to `[0.5..1.0]` so no impossible `1.1` AUROC tick appears!

**AUTHOR (STUDENT):** **6. Agreed Changes for F1A.**
1. Clarify in the F1A legend/caption that the teal hexagon is `EEGNet (Matched 0.1–75 Hz)` plotted as group mean ± SEM alongside the paired `Matched Linear+PSD` vs. `Universal-Brain` participant trajectories.

---

### SCENE 2: PANEL F1B — COMPLETE SEVEN-PARADIGM ERP CORE HIERARCHY (INCLUDING PASSIVE MMN)

**AUTHOR (STUDENT):** **1. Hypothesis and Design.** Panel F1B generalizes Stage 1A beyond `P3` and `N2pc` to all seven ERP CORE paradigms (`ERN`, `LRP`, `P3`, `N400`, `N170`, `N2pc`, and passive `MMN`) plus the reserved integration row for the `Primary Author Cohort`. The hypothesis is that active, motor-linked, or sustained paradigms favor or tie `Universal-Brain`, whereas passive, brief, response-free auditory `MMN` exposes coarse-patch dilution across all foundation models.

**AUTHOR (STUDENT):** **2. Implementation Walkthrough.** Lines 250–302 of `05_make_funnel_figures.py` plot a horizontal forest plot (`ax.errorbar`) ordered from `Passive MMN` (row 1) to `ERN Error Mon.` (row 7), with row 0 reserved below a dashed orange divider (`y = 0.50`) for `Primary Author Cohort (Integration Slot)`. It plots 5 models per task from `t2[tkey]["means"]` and `["sems"]`: `Recentered xDAWN`, `Matched Linear+PSD`, `EEGNet_Matched`, `REVE-Large`, and `Universal-Brain`. When `cust["status"] == "pending_data"`, row 0 displays an orange dotted guide line from `0.55` to `0.96` with zero simulated markers.

**AUTHOR (STUDENT):** **3. Output and Verified Stats.** Reading from Panel F1B and `funnel_macros.tex`:
- `ERN (N=8)`: `Universal-Brain` `0.954`, `REVE-Large` `0.951`, `EEGNet Matched` `0.946`, `Matched Linear+PSD` `0.934`, `Recentered xDAWN` `0.932`.
- `LRP (N=8)`: `Universal-Brain` `0.874`, `REVE-Large` `0.871`, `Recentered xDAWN` `0.865`, `EEGNet Matched` `0.852`, `Matched Linear+PSD` `0.838`.
- `P3 (N=40)`: `Universal-Brain` `0.819` cleanly separates above `REVE-Large` (`0.795`), `Matched Linear+PSD` (`0.787`), `EEGNet Matched` (`0.778`), and `Recentered xDAWN` (`0.769`).
- `N400 (N=8)`: `Universal-Brain` `0.770`, `REVE-Large` `0.752`, `EEGNet Matched` `0.745`, `Matched Linear+PSD` `0.732`, `Recentered xDAWN` `0.728`.
- `N170 (N=8)`: `Universal-Brain` `0.759`, `Matched Linear+PSD` `0.752`, `Recentered xDAWN` `0.749`, `EEGNet Matched` `0.747`, `REVE-Large` `0.733` (wide overlapping SEMs on $N=8$).
- `N2pc (N=40)`: Tight cluster around `0.703–0.720`.
- `Passive MMN (N=8)`: Every plotted classical/CNN baseline (`EEGNet Matched` `0.635`, `Recentered xDAWN` `0.623`, `Matched Linear+PSD` `0.615`) sits right of both plotted FMs (`REVE-Large` `0.608`, `Universal-Brain` `0.604`).

**AUTHOR (STUDENT):** **4. Caption Summary and Interpretation.** F1B visually anchors the whole Stage 1 story: `P3` is the *only* paradigm where `Universal-Brain` pulls decisively ahead of classical baselines with tight $N=40$ error bars, while `Passive MMN` flips the hierarchy completely in favor of zero-pretraining domain models.

*(MENTOR points at the bottom of Panel F1B, right above the legend.)*

[INNER MONOLOGUE — MENTOR]
*Aha! Two catches here. First, the legend sits in the `lower right` and its box overlaps the orange dotted placeholder line on row 0 (`Primary Author Cohort`)! Look closely—the dotted orange line runs right behind the legend entries for `REVE-Large` and `Universal-Brain`! Second, the caption says "every foundation model (0.546–0.608)", yet F1B only plots 2 of the 5 FMs (omitting `LUNA-Huge`, `CBraMod`, `LaBraM`). And third, look at `N170 Faces (N = 8)`—the error bars are huge, which is honest, good!*

**MENTOR:** **5. Critical Interrogation.** Look closely at the bottom-right corner of Panel F1B: your orange dotted placeholder line (`ax.plot([0.55, 0.96], [0.0, 0.0])`) cuts right *through* the legend in the `lower right`! Shorten that dotted line to `[0.55, 0.78]` or move the legend to `upper left` (where `ERN` and `LRP` are way over at `0.85–0.96`, leaving a huge empty quadrant from `x = 0.52..0.78, y = 4.5..7.5`!). Also, your caption cites `\MMNHeldOutLaBraM` (`0.546`) through `\MMNHeldOutREVE` (`0.608`), even though `LaBraM`, `LUNA-Huge`, and `CBraMod` aren't plotted in F1B—just add "(all five FMs in Table T2; top two FMs shown in Panel B)" so nobody hunts for a purple `X` that isn't there! And in the live custom-cohort branch (lines 282–291), you only plot 3 models without error bars—wire `reve_large` and `eegnet` plus SEMs there too.

**AUTHOR (STUDENT):** *(zooming in on the lower right of F1B)* Oh, you're totally right—the `upper left` of Panel B is completely empty white space! Moving the legend to `upper left` fixes that overlap instantly.

**MENTOR:** **6. Agreed Changes for F1B.**
1. Move the F1B legend from `lower right` to the empty `upper left` quadrant so it never intersects the `Primary Author Cohort` row.
2. Clarify in the F1B caption that Panel B plots the five representative leaders (3 domain baselines + top 2 FMs), with all 12 pipelines in Table T2.
3. Add `REVE-Large` and SEM error bars to the `live_verified` custom-cohort branch (lines 282–291).

---

### SCENE 3: PANEL F1C — WITHIN-PARTICIPANT CALIBRATION CROSSOVER ACROSS TRIAL BUDGETS

**AUTHOR (STUDENT):** **1. Hypothesis and Design.** Panel F1C tests our **sample-efficiency crossover hypothesis**: within a single participant on `P3` ($N = 40$), frozen foundation models should outperform covariance-hungry classical pipelines (`Matched xDAWN Riemannian`) when calibration data are rank-starved ($K_{\mathrm{train}} = 10$–$20$ trials), but once enough trials accumulate to estimate a stable within-subject spatial covariance matrix ($K_{\mathrm{train}} = 80$–$160$), `Matched xDAWN Riemannian` should cross ahead.

**AUTHOR (STUDENT):** **2. Implementation Walkthrough.** Lines 304–332 of `05_make_funnel_figures.py` plot `fs["within_subject_k_train"]` from `round2_consolidated_audit.json` across `k_vals = [10, 20, 40, 80, 160]` on a log-2 x-axis (`ax.set_xscale("log", base=2)`). Six estimators are plotted with strictly unique `style_registry.py` signatures: `Universal-Brain` (vermilion solid circles), `REVE-Large` (magenta dash-dot squares), `Matched xDAWN Riemannian` (forest-green dash-dot left triangles), `Matched Linear and Spectral Power` (navy solid crosses), `Canonical MVPA` (sky-blue dashed pentagons), and `EEGNet` (teal dashed hexagons).

**AUTHOR (STUDENT):** **3. Output and Verified Stats.** Visually, the crossover is unmistakable:
- At $K = 10$ trials: `Universal-Brain` leads at `0.587` vs. `Matched Linear+PSD` `0.565` and `Matched xDAWN Riemannian` `0.523` ($\Delta = +0.064, p < 0.0001$).
- At $K = 20$ trials: `Universal-Brain` leads at `0.631` vs. `Matched xDAWN` `0.596` and `Matched Linear+PSD` `0.588` ($\Delta = +0.043, p = 0.0001$).
- At $K = 40$–$80$ trials: `Canonical MVPA`, `Universal-Brain`, `REVE-Large`, and `Matched xDAWN` converge tightly (`K=80`: `Universal-Brain` `0.714` vs. `Matched xDAWN` `0.712`).
- At $K = 160$ trials: `Matched xDAWN Riemannian` crosses ahead to `0.770` vs. `Universal-Brain` `0.761`, while scratch `EEGNet` lags throughout (`~0.55 → 0.64`) due to small-sample deep overfitting.

**AUTHOR (STUDENT):** **4. Caption Summary and Interpretation.** F1C resolves an apparent paradox in the EEG literature: foundation models aren't "better" or "worse" within-subject—they have a flatter, higher-intercept learning curve. They win in ultra-brief calibration ($\le 20$ trials), and lose to Riemannian geometry at standard laboratory session lengths ($160$ trials).

*(MENTOR nods approvingly, checking the legend and the crossover point.)*

[INNER MONOLOGUE — MENTOR]
*Honestly, F1C is one of the best plots in the whole paper. Every style is distinct, the log2 axis is clean, the legend sits cleanly in the lower right. One subtle question: why `Matched xDAWN` here instead of `Recentered xDAWN`? Oh—within a single participant, Euclidean/Riemannian recentering to the identity is just a fixed congruence transform within one subject, wait—is it?*

**MENTOR:** **5. Critical Interrogation.** Very clean panel. One quick conceptual check for your caption: Panel F1A and F1D use `Recentered xDAWN Riemannian`, while Panel F1C uses `Matched xDAWN Riemannian`. A sharp reader will notice the name switch! Why `Matched xDAWN` in F1C? Because within a single participant, all trials come from the same subject's covariance distribution, so cross-subject Riemannian recentering is a no-op (only relevant across subjects in F1D), whereas in `within_40sub` Table T2 `Recentered xDAWN` (`0.775`) and `Matched xDAWN` (`0.770`) differ slightly due to fold-wise recentering! Add a single parenthetical phrase in the F1C caption explaining why `Matched xDAWN` is the within-participant Riemannian curve here.

**AUTHOR (STUDENT):** **6. Agreed Changes for F1C.**
1. Add one brief parenthetical in the F1C caption clarifying why `Matched xDAWN Riemannian` (no cross-subject recentering needed within a single participant) is plotted in F1C versus `Recentered xDAWN Riemannian` in cross-participant F1D.

---

### SCENE 4: PANEL F1D — CROSS-PARTICIPANT SAMPLE EFFICIENCY ACROSS SOURCE COHORT SIZES

**AUTHOR (STUDENT):** **1. Hypothesis and Design.** Panel F1D tests the cross-participant analogue of F1C: how many training source participants ($N_{\mathrm{train}} = 1, 2, 4, 8, 16, 32$) does each pipeline need to generalize to unseen test participants on `P3`? We hypothesized that `Universal-Brain`'s pretrained representations provide an immediate low-$N$ multiplier.

**AUTHOR (STUDENT):** **2. Implementation Walkthrough.** Lines 334–362 of `05_make_funnel_figures.py` plot `fs["cross_subject_n_train"]` across `n_vals = [1, 2, 4, 8, 16, 32]` on a log-2 x-axis for the same six model families (using `Recentered_xDAWN_Riemann` with its unique dark-teal downward triangle `v` and solid line).

**AUTHOR (STUDENT):** **3. Output and Verified Stats.** Visually, `Universal-Brain` (vermilion solid circles) dominates every single cohort size from $N_{\mathrm{train}} = 1$ to $32$ with zero crossovers:
- At $N_{\mathrm{train}} = 1$: `Universal-Brain` `0.679` vs. `REVE-Large` `0.646`, `Matched Linear+PSD` `0.634` ($\Delta = +0.046, p < 0.0001$), and `Recentered xDAWN` `0.609` ($\Delta = +0.070, p < 0.0001$).
- At $N_{\mathrm{train}} = 8$: `Universal-Brain` reaches `0.777`, already surpassing 32-participant `Recentered xDAWN Riemannian` (`0.769`)—a **4× participant multiplier**.
- At $N_{\mathrm{train}} = 32$: `Universal-Brain` reaches `0.819`, ahead of `REVE-Large` (`0.795`), `Matched Linear+PSD` (`0.787`), `EEGNet` (`0.778`), `Recentered xDAWN` (`0.769`), and `Canonical MVPA` (`0.739`).

**AUTHOR (STUDENT):** **4. Caption Summary and Interpretation.** Pairing F1C and F1D completes Stage 1A: foundation models do not beat Riemannian geometry in high-trial within-subject sessions, *but* in cross-participant transfer on active oddball `P3`, `Universal-Brain` delivers a genuine ~4× cohort-size efficiency gain.

**MENTOR:** **5. Critical Interrogation.** Super crisp, visually balanced, zero overlaps. One tiny check: at $N_{\mathrm{train}} = 1, 2, 4, 8, 16$, how were the source subsets sampled—averaged over how many random draws per fold? Adding `(averaged over R random source draws per fold)` in the caption (or methods pointer) preempts the standard reviewer question "is $N_{\mathrm{train}} = 1$ just one lucky participant?"

**AUTHOR (STUDENT):** Good point—it was averaged across multiple random source draws per fold inside `round2_consolidated_audit.json`. I'll verify the exact draw count and add it to the caption.

**MENTOR:** **6. Agreed Changes for F1D.**
1. State the exact number of random source-participant subsampling draws per fold in the F1D caption so the low-$N_{\mathrm{train}}$ stability is transparent.

*(End of Act II. AUTHOR clicks to Page 4 of the storyboard PDF: Figure F2.)*


---

# ACT III — FIGURE F2 (STAGE 1B: SPATIAL, HARDWARE, TIMING & READOUT BOUNDARY CONDITIONS)

**SETTING:** *The left monitor displays `figures/figF2_stage1b_hardware_montage_timing.png` and `tex/fig_F2_stage1b_hardware_montage_timing.tex`. The right monitor shows `05_make_funnel_figures.py` lines 368–597. MENTOR leans noticeably closer to the screen—this is the figure with the sharpest practical engineering claims.*

### SCENE 1: PANEL F2A — DISJOINT FIFTEEN-SENSOR MONTAGE TRANSFER (A → B AND B → A)

**AUTHOR (STUDENT):** **1. Hypothesis and Design.** Panel F2A tests whether coordinate-aware 3D MNI positional encoding in `Universal-Brain` and `REVE-Large` genuinely enables **zero-overlap sensor-montage transfer**—training on 15 electrodes (`Montage A`) and testing on 15 completely disjoint electrodes (`Montage B`, $A \cap B = \emptyset$), and symmetrically $B \rightarrow A$—without spherical-spline interpolation.

**AUTHOR (STUDENT):** **2. Implementation Walkthrough.** Lines 384–440 of `05_make_funnel_figures.py` split `gs[0, 0]` into a `1×2` subgridspec: left (`ax_map`) uses `mne.channels.layout._find_topomap_coords` on `colin27_1005` to plot the 15 navy circles (`Montage A`) and 15 vermilion triangles (`Montage B`); right (`ax_tr`) plots horizontal paired intervals (`A→B` open circles, `B→A` filled triangles, mean ± SEM) for five pipelines from `cons["disjoint_15ch_to_15ch_montage_transfer_p3"]["directions"]`, plus a vertical dashed vermilion line for `Same-Montage Ceiling` (`Oracle_SameMontage_UB_MNI_8Region`). The bidirectional paired $t$-test is computed in `04_build_funnel_macros_and_tables.py` lines 296–309 (`DisjSymUBMean`, `DisjSymSplineLinPSDMean`, `DisjSymDelta`, `DisjSymP`).

**AUTHOR (STUDENT):** **3. Output and Verified Stats.** From `funnel_macros.tex`:
- `Universal-Brain Zero Interpolation`: `A → B` = `0.782` vs. `Spherical Spline Matched Linear+PSD` `0.766` ($\Delta = +0.016, p = 0.018$); `B → A` = `0.779` vs. `0.764` ($\Delta = +0.014, p = 0.115$); bidirectional paired mean = **`0.780`** vs. **`0.765`** ($\Delta = +0.015, p = 0.026$), nearly matching the same-montage ceiling (`~0.795`).
- `REVE-Large Zero Interpolation` sits around `0.76`, `Spherical Spline Recentered xDAWN` at `0.761 / 0.749`, and `Naive Uninterpolated Matched Linear+PSD` collapses to `~0.67–0.69`.

**AUTHOR (STUDENT):** **4. Caption Summary and Interpretation.** F2A proves that 3D MNI positional attention is not marketing fluff: `Universal-Brain` transfers across zero-overlap electrode caps significantly better than 3D spherical-spline interpolation ($p = 0.026$ bidirectional), and reporting both `A → B` ($p = 0.018$) and `B → A` ($p = 0.115$) keeps the statistical transparency 100% honest.

*(MENTOR zooms in on the scalp layout on the left of Panel F2A.)*

[INNER MONOLOGUE — MENTOR]
*The right-hand dot plot is awesome—transparent, both directions shown, oracle ceiling clear. Look at the left-hand scalp map though: `C5` and `C3` touch, `PO3` overlaps `Pz`, `Fp1`/`Fp2` sit right on the head circle!*

**MENTOR:** **5. Critical Interrogation.** The statistics and bidirectional symmetry test on the right are rock-solid—kudos for reporting the non-significant `B → A` ($p = 0.115$) right alongside the significant bidirectional mean ($p = 0.026$). Visually, though, look at the 15-sensor head diagram on the left (`ax_map`, lines 401–404): `C5`/`C3`, `C4`/`C6`, `P9`/`PO7`, `PO3`/`PO4`, and `Fp1`/`Fp2` text labels crowd their markers and the head outline! A tiny per-electrode label offset dictionary (or slightly smaller head radius / radially outward offsets for edge sensors like `Fp1`, `Fp2`, `P9`, `P10`) will make that scalp diagram publication-pristine.

**AUTHOR (STUDENT):** **6. Agreed Changes for F2A.**
1. Add clean radial/per-channel label nudges in `ax_map` (lines 401–404) so zero channel names (`Fp1`, `Fp2`, `C5`/`C3`, `PO3`/`PO4`, `P9`/`P10`) touch markers or the head circle.

---

### SCENE 2: PANEL F2B — CROSS-AMPLIFIER P300 POLARITY INVERSION AND CAR RESCUE (`BNCI2014_009`)

**AUTHOR (STUDENT):** **1. Hypothesis and Design.** Panel F2B tests whether a P300 classifier trained on UC Davis BioSemi active oddball ($N = 40$) transfers zero-shot to a completely different amplifier, laboratory, reference scheme, and paradigm—the Rome earlobe-referenced `g.USBamp` visual speller (`BNCI2014_009`, $N = 10, 17{,}280$ trials). We hypothesized that hardware reference-polarity inversion (BioSemi CMS/DRL vs. physical earlobe) would invert zero-shot transfer below chance (`< 0.50`), and that Common-Average Referencing (`CAR`) on a single-flash `0.5 s` window would rescue positive zero-shot transfer.

**AUTHOR (STUDENT):** **2. Implementation Walkthrough.** Lines 442–478 of `05_make_funnel_figures.py` plot six series across six discrete x-axis regimes (`Zero-Shot Unref. 1.0 s`, `Zero-Shot CAR 1.0 s`, `Zero-Shot CAR 0.5 s` | dashed vertical divider at `x = 2.5` | `In-Domain 1 Sub.`, `In-Domain 2 Subs.`, `In-Domain 9 Subs.`) from `cons["cross_hardware_bnci2014_009"]`.

**AUTHOR (STUDENT):** **3. Output and Verified Stats.** From `funnel_macros.tex` and the rendered PNG:
- `Zero-Shot Unref. 1.0 s`: ALL models invert below `0.50` (`Universal-Brain` `0.463`, `REVE-Large` `0.437`, `Matched Linear+PSD` `0.422`, `EEGNet` `~0.495`).
- `Zero-Shot CAR 0.5 s`: positive rescue led by `LUNA-Huge` (`0.584`), `Recentered xDAWN` (`0.556`), and `Universal-Brain` (`0.543`), while `Matched Linear+PSD` stays at `0.494`.
- `In-Domain 9 Subs. (LOO)`: rapid convergence near `0.90` (`Universal-Brain` `0.901`, `REVE-Large` `0.898`, `EEGNet` `0.897`, `Matched Linear+PSD` `0.894`, `Recentered xDAWN` `0.888`, `LUNA-Huge` `~0.84`).

**AUTHOR (STUDENT):** **4. Caption Summary and Interpretation.** F2B demonstrates a critical real-world deployment lesson: zero-shot cross-hardware transfer fails catastrophically without reference harmonization (`< 0.50`), `CAR` + single-flash `0.5 s` windowing restores above-chance transfer (with short-patch `LUNA-Huge` leading at `0.584`), and even 1 in-domain calibration participant jumps every pipeline to `~0.78–0.81`.

*(MENTOR points sharply at the teal dashed line and magenta dash-dot line cutting diagonally across the middle of Panel F2B.)*

[INNER MONOLOGUE — MENTOR]
*WHOA! Look at lines 450, 454, and 458–461! Because `EEGNet` has `None` at x=1 and x=2, and `REVE-Large` has `None` at x=2, filtering `xs_v = [idx for idx, e in enumerate(entries) if e is not None]` connects `x=0` straight to `x=3` with a giant straight diagonal line across the `Zero-Shot | In-Domain` boundary!*

**MENTOR:** **5. Critical Interrogation.** Freeze! Look at the teal dashed line (`EEGNet`) and the magenta dash-dot line (`REVE-Large`) in Panel F2B! Because `EEGNet` has `None` at `CAR 1.0 s` and `CAR 0.5 s` (line 454), your code `xs_v = [idx for idx, e in enumerate(entries) if e is not None]` draws a straight diagonal line from `x = 0` (`Zero-Shot Unref. 1.0 s`) all the way across the vertical dashed regime divider (`x = 2.5`) to `x = 3` (`In-Domain 1 Sub.`)! Visually, it makes `EEGNet` look like it achieves `0.70` at `Zero-Shot CAR 0.5 s`, when in reality it wasn't even evaluated there! And the same thing happens for `REVE-Large` jumping from `x = 1` to `x = 3`! Worse, *none* of the lines should even connect across the `Zero-Shot | In-Domain` vertical divider (`x = 2.5`)—those are two qualitatively different regimes, not a continuous x-axis!

**AUTHOR (STUDENT):** *(staring at the screen, genuinely embarrassed)* Oh!! That is a **huge** catch. Connecting across `None` AND connecting across the `Zero-Shot` vs. `In-Domain` boundary at `x = 2.5` is a classic matplotlib pitfall. If I plot `[0, 1, 2]` (Zero-Shot) and `[3, 4, 5]` (In-Domain) as two *disconnected* segments—just like I already did for `LEACE` vs. `INLP` in Figure F5D!—and never bridge across `None`, `EEGNet` won't falsely cut across the middle of the chart at `0.70`!

**MENTOR:** Exactly! Disconnect at `x = 2.5` AND break lines at any `None`. **6. Agreed Changes for F2B.**
1. Split `bnci_series` plotting into two disconnected segments: Zero-Shot (`x = 0, 1, 2`) and In-Domain (`x = 3, 4, 5`), never connecting across `x = 2.5` or bridging over `None` entries.
2. Note in the F2B caption why `REVE-Large` (`1000 ms` fixed patch) has no `0.5 s` single-flash point and why `EEGNet` was evaluated on Unref `1.0 s` and In-Domain LOO.

---

### SCENE 3: PANEL F2C — PRE-RESPONSE STEP-RINGING RESOLUTION AND 1:1 REACTION-TIME MATCHING

**AUTHOR (STUDENT):** **1. Hypothesis and Design.** Panel F2C tests two motor-confound hypotheses on `P3` ($N = 40$, where median target RT is `421 ms` vs. standard `367 ms`, $\Delta = +54\text{ ms}$): (i) Does `Universal-Brain`'s collapse under `0–350 ms` hard zero-masking (`0.520`) mean it relies exclusively on post-response motor artifacts, or is it a signal-processing artifact of Heaviside step-edge convolutional ringing? (ii) Does `Universal-Brain`'s cross-participant lead survive exact 1:1 reaction-time matching ($\Delta\mathrm{RT} = 0\text{ ms}$)?

**AUTHOR (STUDENT):** **2. Implementation Walkthrough.** Lines 480–540 of `05_make_funnel_figures.py` plot a grouped bar chart across 5 conditions for `Canonical MVPA`, `Matched Linear+PSD`, and `Universal-Brain` using `s2["c10_p3_motor_confound"]` and `cons["clean_preresponse_shift_and_taper_p3"]`, with open vermilion diamonds overlaid at `x = 1 + w_bar` and `x = 2 + w_bar` for `Universal-Brain (60 ms Cosine Taper)`.

**AUTHOR (STUDENT):** **3. Output and Verified Stats.** From `funnel_macros.tex`:
- `0–350 ms Hard Zero-Mask`: `Canonical MVPA` `0.693`, `Matched Linear+PSD` `0.674`, `Universal-Brain` collapses to `0.520`.
- `Cosine Taper (60 ms)`: `Universal-Brain` jumps to `0.679` (`0–350 ms`) and `0.739` (`0–400 ms`).
- `Shifted 500 ms Single Token`: `Universal-Brain` reaches `0.715` (`[-150, +350] ms`) and `0.769` (`[-100, +400] ms`), beating `Canonical MVPA` (`0.693` / `0.722`) and `Matched Linear+PSD` (`0.674` / `0.738`).
- `1:1 RT-Matched (ΔRT = 0 ms)`: `Universal-Brain` `0.788` vs. `Matched Linear+PSD` `0.759` ($\Delta = +0.029, p = 0.0008$) and `Canonical MVPA` `0.711`.
- `Full [0, 1000] ms Epoch`: `Universal-Brain` `0.819`, `Matched Linear+PSD` `0.787`, `Canonical MVPA` `0.739`.

**AUTHOR (STUDENT):** **4. Caption Summary and Interpretation.** F2C completely demolishes the naive "motor-only" critique: the `0.520` collapse was Heaviside step-edge ringing in `Universal-Brain`'s stem convolution; smoothing the edge (`0.679`) or shifting a clean 500 ms token to `[-150, +350] ms` (`0.715`) immediately restores pre-response decoding, and strict 1:1 RT matching preserves a statistically significant `+0.029` lead ($p = 0.0008$).

*(MENTOR points the red pen directly at lines 491–504 and 520–525 of `05_make_funnel_figures.py` on the right monitor.)*

[INNER MONOLOGUE — MENTOR]
*Aha!! Caught two subtle bugs right in the bar arrays! Look at lines 492–493: `pw350["Canonical_MVPA"]["cross_auroc"]` is repeated TWICE, and `pw350["Matched_Linear_PSD"]["cross_auroc"]` is repeated TWICE—at `x=0` (`0-350 ms Hard Zero-Mask`) AND `x=1` (`[-150, +350] ms Shifted 500 ms`)! AND look at lines 520–525: the `0-350 ms` cosine-taper diamond is plotted at `x = 1 + w_bar` (`[-150, +350] ms`), NOT at `x = 0 + w_bar` (`0-350 ms`)! Plus zero error bars!*

**MENTOR:** **5. Critical Interrogation.** Hold everything! Look at lines 491–504 of `05_make_funnel_figures.py`!
1. You duplicated `pw350["Canonical_MVPA"]["cross_auroc"]` (`0.693`) and `pw350["Matched_Linear_PSD"]["cross_auroc"]` (`0.674`) in BOTH column 0 (`0–350 ms Hard Zero-Mask`) and column 1 (`[-150, +350] ms Shifted 500 ms`)! Classical linear models don't have Heaviside step-edge ringing—they were evaluated on `[0, 350] ms` and `[0, 400] ms`, NOT on `[-150, +350] ms`! Putting identical duplicated bars under `[-150, +350] ms Shifted 500 ms` mislabels the classical bars' actual time window!
2. Even worse, look at the two white diamonds (`Universal-Brain 60 ms Cosine Taper`): `ub_base_cosine_taper_0_350ms` (`0.679`) is a `[0, 350] ms` tapered window, yet you placed it inside column 1 (`[-150, +350] ms`) instead of column 0 (`0–350 ms`)! And where are the `± SEM` error bars on F2C? Every other panel in F1 and F2 has SEM error bars, yet F2C has bare flat-top bars!

**AUTHOR (STUDENT):** *(sighs, nodding emphatically)* Busted—and I am *so* glad you checked lines 491–525. Putting the `[0, 350] ms` cosine-taper diamond (`0.679`) directly above the `0–350 ms Hard Zero-Mask` vermilion bar (`0.520`) makes the vertical jump from `0.520 → 0.679` visually electric! And labeling columns 1 & 2 cleanly as `Pre-350 ms (UB Shifted [-150,+350])` and `Pre-400 ms (UB Shifted [-100,+400])`—or adding a tiny hatched/distinct styling + caption note that classical baselines use `[0, 350]` / `[0, 400]` ms—plus pulling per-subject SEMs from `stage2_local_controls.json` / `round2_consolidated_audit.json` will make F2C airtight!

**MENTOR:** **6. Agreed Changes for F2C.**
1. Move the `0–350 ms` cosine-taper diamond (`0.679`) onto column 0 (`0–350 ms`) so it directly contrasts against `0.520` hard zero-masking; clearly label columns 0–2 so classical `[0, 350]`/`[0, 400] ms` bars are never silently mislabeled as shifted `[-150, +350] ms` windows.
2. Add `± SEM` error bars across all 5 timing conditions in F2C.

---

### SCENE 4: PANEL F2D — DIPOLE-PRESERVING MULTI-QUERY POOLING AND OCULAR-CLEANED FINE-TUNING

**AUTHOR (STUDENT):** **1. Hypothesis and Design.** Panel F2D tests two architectural adaptation hypotheses across `P3 Uncleaned`, `N2pc Uncleaned`, and `N2pc EOG-Regressed` ($N = 40$): (i) Does single-query cross-attention pooling ($Q = 1$) suffer lateralized dipole cancellation on `N2pc` that multi-query pooling ($Q = 4$) rescues? (ii) Does two-phase fine-tuning (`CBraMod LP-FT`) retain a genuine cortical advantage over classical baselines even *after* strict EOG regression on `N2pc`?

**AUTHOR (STUDENT):** **2. Implementation Walkthrough.** Lines 542–595 of `05_make_funnel_figures.py` plot six lines across `x_d = [0, 1, 2]` (`P3 Uncleaned`, `N2pc Uncleaned`, `N2pc EOG-Regressed`) from `erpcore_full40_{P3,N2pc}.json`, `round2_consolidated_audit.json` (`frozen_attentive_probe_ablation` and `eog_regressed_classical_n2pc_p3`).

**AUTHOR (STUDENT):** **3. Output and Verified Stats.** From `funnel_macros.tex`:
- On `N2pc Uncleaned`: `Universal-Brain` Global Mean is `0.585`, Single-Query $Q=1$ is `0.674`, Multi-Query $Q=4$ jumps to `0.710` ($\Delta = +0.035, p = 0.0002$), nearly matching full Spatiotemporal Ridge (`0.720`).
- On `N2pc EOG-Regressed`: `CBraMod Fine-Tuned (LP-FT)` leads at **`0.683`** (down from `0.730` uncleaned, $\Delta = -0.047, p < 0.0001$), significantly beating EOG-regressed `Matched Linear+PSD` (`0.669`, $p = 0.004$) and `Universal-Brain` frozen Ridge (`0.678`).

**AUTHOR (STUDENT):** **4. Caption Summary and Interpretation.** F2D shows that readout geometry matters for lateralized dipoles ($Q = 4$ rescues $Q = 1$ on `N2pc`), and that warmup-guarded `LP-FT` fine-tuning of lightweight `CBraMod` (`4.9M`) achieves the highest cleaned `N2pc` accuracy (`0.683`), outperforming EOG-regressed linear-spectral baselines ($p = 0.004$).

*(MENTOR taps line 569 of `05_make_funnel_figures.py` with the red pen.)*

[INNER MONOLOGUE — MENTOR]
*WAIT A SECOND! Line 569: `cb_froz = [..., ..., 0.638]`! A literal hardcoded `0.638` sitting right in the code! Even though line 580 slices `cb_froz[:2]`, that dead hardcoded number is a ticking landmine in an "adversarially audited zero-hardcode" script! Plus—where are the error bars, and why connect `P3` to `N2pc` with continuous lines?*

**MENTOR:** **5. Critical Interrogation.** Three quick catches on F2D!
1. Look at line 569 of `05_make_funnel_figures.py`: `0.638` is hardcoded inside `cb_froz`! Yes, line 580 slices `cb_froz[:2]` so it isn't plotted, *but* leaving a hardcoded dead float in a zero-hardcode pipeline is asking for trouble. Delete it (`cb_froz = [p3..., n2pc...]`).
2. Why are `P3 Oddball` (`x = 0`) and `N2pc Attention` (`x = 1`) connected by continuous lines? `P3` and `N2pc` are completely different tasks! Connecting `x = 1` (`N2pc Uncleaned`) → `x = 2` (`N2pc EOG-Regressed`) makes total sense as a pre/post cleaning trajectory, whereas `x = 0` (`P3`) should be separated by a vertical dashed task divider with disconnected markers (or grouped bars/dots with `± SEM`)!
3. Add `± SEM` error bars (just like F1 and F2A/B) so the reader can visually judge the `0.683` vs. `0.678` vs. `0.669` separation on `N2pc EOG-Regressed`.

**AUTHOR (STUDENT):** **6. Agreed Changes for F2D.**
1. Delete the dead hardcoded `0.638` on line 569 of `05_make_funnel_figures.py`.
2. Add a vertical dashed divider between `P3 Oddball` (`x = 0`) and `N2pc` (`x = 1, 2`), disconnecting the line across tasks while keeping the `N2pc Uncleaned → EOG-Regressed` trajectory connected.
3. Add `± SEM` error bars to all six series in F2D.

*(End of Act III. AUTHOR switches the PDF to Page 5: Figure F3.)*


---

# ACT IV — FIGURE F3 (STAGE 2A: TIME, TIME–FREQUENCY & PSYCHOMETRIC CONSTRUCT SPECIFICITY)

**SETTING:** *The left monitor displays `figures/figF3_stage2a_erp_timefreq_psychometrics.png` and `tex/fig_F3_stage2a_erp_timefreq_psychometrics.tex`. The right monitor shows `01_compute_neuro_signals.py` lines 90–493 and `05_make_funnel_figures.py` lines 600–768.*

### SCENE 1: PANEL F3A — FULL-COHORT GRAND-AVERAGE ERP WAVEFORMS VERSUS 500-MS PATCH BOUNDARY (ALL N = 40)

**AUTHOR (STUDENT):** **1. Hypothesis and Design.** Panel F3A grounds the entire Stage 1 benchmark in real human neurophysiology across all $N = 40$ ERP CORE participants. Our hypothesis is that the temporal geometry of canonical human ERPs directly explains FM performance: `P3` is a broad, sustained positivity (`300–600 ms`) that spans `Universal-Brain`'s `500 ms` patch boundary; `N170` is a sharp early face-selective negativity (`110–150 ms`); and passive auditory `MMN` is a brief `~100 ms` frontocentral deflection (`125–225 ms`) that gets diluted inside `500–1000 ms` foundation-model patches.

**AUTHOR (STUDENT):** **2. Implementation Walkthrough.** In `01_compute_neuro_signals.py`, `compute_p3_erp_tfr_and_eog_topomaps()` (lines 90–217), `compute_n170_erp_waveform()` (lines 319–374), and `compute_n2pc_and_mmn_waveforms()` (lines 377–492) load all $N = 40$ raw EEGLAB `.set` files, apply `_interpolate_railed_channels(threshold_uv=500.0)` (catching 4 railed sensors across the P3 cohort: `sub-009 PO8`, `sub-030 Fp1`, `sub-035 PO3`, `sub-039 Oz`), resample to `200 Hz`, apply canonical referencing (mastoids `P9/P10` for `P3`/`N2pc`/`MMN`; common-average reference for `N170`), bandpass filter `0.1–30 Hz`, epoch `[-0.2, +0.8] s`, and baseline-correct `[-200, 0] ms`. `05_make_funnel_figures.py` lines 612–677 stack the three `mean ± SEM` ribbons (`P3 at Pz`, `N170 at PO8`, `MMN at FCz`) with a vertical dashed vermilion line at `500 ms`.

**AUTHOR (STUDENT):** **3. Output and Verified Stats.** From `funnel_stats.json` and `funnel_macros.tex`:
- **P3 at `Pz` ($N = 40$):** `300–600 ms` Target − Standard = **`+6.11 ± 0.64 μV`** ($t = 9.54, p < 0.0001$); peak **`+7.37 μV` at `415 ms`**, plateau visibly bisected at `500 ms`.
- **N170 at `PO8` ($N = 40$, canonical `110–150 ms`):** Face − Car = **`-1.78 ± 0.36 μV`** ($t = -4.91, p < 0.0001$); trough **`-4.66 μV` at `155 ms`**. Notice the y-axis auto-expands (`ymin_n170` down to `-19.5 μV`, unclipped!) so the post-500 ms CAR deflection is fully visible.
- **MMN at `FCz` ($N = 40$, canonical `125–225 ms`):** Deviant − Standard = **`-2.26 ± 0.23 μV`** ($t = -9.71, p < 0.0001$); trough **`-3.38 μV` at `190 ms`**, returning cleanly to baseline well before `300 ms`.
- (Caption also cites full-cohort `N2pc` $N = 40$, `200–275 ms` Contra − Ipsi = `-0.83 ± 0.14 μV`, $p < 0.0001$, trough `-1.86 μV` at `280 ms`.)

**AUTHOR (STUDENT):** **4. Caption Summary and Interpretation.** F3A visually proves why passive `MMN` (`-3.38 μV` brief transient at `190 ms`, flat after `300 ms`) suffers coarse-patch dilution in `500–1000 ms` encoders, whereas sustained `P3` (`+7.37 μV` plateau across `300–650 ms`) fills both `Universal-Brain` patches.

*(MENTOR zooms into the bottom subplot of F3A (`MMN FCz`) and also glances at `01_compute_neuro_signals.py` line 144.)*

[INNER MONOLOGUE — MENTOR]
*Two things! Visually, in the `MMN FCz` subplot, the upper-right legend (`Standard`, `Deviant`, `Deviant - Std`) sits right on top of the post-500 ms waveform traces! And in `01_compute_neuro_signals.py` line 144–165, `pz_target_all` is extracted from `raw_erp` (railed-interpolated, NOT EOG-regressed), which is totally fine—just be transparent about it! Also look at line 228: `np.argmax(grand_diff * win_p3)`—works only because P3 is positive.*

**MENTOR:** **5. Critical Interrogation.** Gorgeous real grand-average waveforms—and thank you for unclipping `N170` and using Kappenman et al. (2021)'s exact `110–150 ms` window! Two small fixes:
1. Visually, in the bottom subplot (`MMN FCz`), the legend at `loc="upper right"` overlaps the `Standard` and `Deviant` traces between `550` and `800 ms`! Move that legend to `loc="lower right"` (where the traces stay above `0 μV` from `500–800 ms`, leaving `-4.0` to `-0.5 μV` wide open!).
2. In `01_compute_neuro_signals.py` line 228, `peak_idx = int(np.argmax(grand_diff * win_p3))` only works because `grand_diff` is positive; replace with `np.argmax(np.where(win_p3, grand_diff, -1e9))` to match the defensive `np.where(..., 1e9)` pattern you used for `N170`/`N2pc`/`MMN`.

**AUTHOR (STUDENT):** **6. Agreed Changes for F3A.**
1. Move the `MMN FCz` legend in `05_make_funnel_figures.py` line 676 from `upper right` to `lower right` so it never touches the waveform.
2. Replace `grand_diff * win_p3` on line 228 of `01_compute_neuro_signals.py` with `np.where(win_p3, grand_diff, -1e9)`.

---

### SCENE 2: PANEL F3B — CONDITION-BASELINED MORLET ERSP AT PZ (N = 40)

**AUTHOR (STUDENT):** **1. Hypothesis and Design.** Panel F3B decomposes the `P3` signal at `Pz` into time–frequency power (`2–56 Hz`) to test whether `P3` carries robust *induced* (non-phase-locked) oscillatory power differences—specifically `8–25 Hz` alpha/beta event-related desynchronization (ERD)—that coarse-patch foundation models can exploit even when phase is scrambled!

**AUTHOR (STUDENT):** **2. Implementation Walkthrough.** In `01_compute_neuro_signals.py` lines 188–206, broadband `0.1–75 Hz` padded epochs (`[-0.6, +1.2] s`, avoiding Morlet edge artifacts) are transformed via `mne.time_frequency.tfr_array_morlet` across 55 linearly spaced frequencies (`2–56 Hz`, `n_cycles = np.clip(freqs * 0.35, 2.0, 8.0)`), cropped to `[-200, +800] ms`, and condition-specifically dB-normalized against `[-180, -40] ms` before subtracting `ersp_t - ersp_s`. `05_make_funnel_figures.py` lines 678–695 render the symmetric `RdBu_r` heatmap with a horizontal dotted line at `8 Hz` and vertical dashed line at `500 ms`.

**AUTHOR (STUDENT):** **3. Output and Verified Stats.** From `funnel_stats.json` and `funnel_macros.tex`:
- Low-frequency `2–7 Hz` (`250–650 ms`): **`+0.53 ± 0.26 dB`** ($t = 2.06, p = 0.046$).
- Alpha/beta `8–25 Hz` (`350–750 ms`): strong desynchronization **`-0.89 ± 0.15 dB`** ($t = -6.11, p < 0.0001$, exact $p = 3.63 \times 10^{-7}$), appearing as a deep blue trough spanning `400–750 ms` across `8–20 Hz`, straddling the `500 ms` patch boundary.

**AUTHOR (STUDENT):** **4. Caption Summary and Interpretation.** F3B directly explains *why* phase-scrambled surrogates in Stage 3 still decode `P3` well above chance (`0.600–0.627`): targets evoke a massive, sustained `-0.89 dB` alpha/beta power suppression ($p < 0.0001$) that survives Fourier phase scrambling!

**MENTOR:** **5. Critical Interrogation.** Super clean TFR—and thank you for using padded epochs (`-0.6..+1.2 s`) and condition-specific `[-180, -40] ms` baselining so pre-stimulus edge leakage doesn't bleed into the baseline! One subtle visual detail: your caption quotes two specific time–frequency windows (`2–7 Hz, 250–650 ms` and `8–25 Hz, 350–750 ms`), yet the plot only draws a horizontal line at `8 Hz` and vertical line at `500 ms`—adding faint dashed white/black ROI boxes (or keeping the plot ultra-clean and explicitly stating both time ranges `250–650 ms` and `350–750 ms` in the caption!) makes the exact statistical integration windows immediately verifiable. Check the F3B caption right now—lines 49 of `06_build_figure_and_table_storyboard.py` omitted the time ranges (`250–650 ms` and `350–750 ms`)!

**AUTHOR (STUDENT):** *(checks line 49 of `06_build_figure_and_table_storyboard.py`)* Oh, good catch! It states `2–7 Hz` and `8–25 Hz` but didn't print `(250–650 ms)` and `(350–750 ms)`. Adding both exact time windows to the F3B and F3C captions makes them 100% reproducible from the caption alone.

**MENTOR:** **6. Agreed Changes for F3B.**
1. Explicitly add the exact statistical integration time windows (`250–650 ms` for `2–7 Hz`; `350–750 ms` for `8–25 Hz`) to the F3B caption.

---

### SCENE 3: PANEL F3C — UNBIASED EQUAL-TRIAL INTER-TRIAL PHASE COHERENCE AT PZ (N = 40)

**AUTHOR (STUDENT):** **1. Hypothesis and Design.** Panel F3C complements F3B by dissociating *evoked phase-locked* activity (below `8 Hz`) from *induced non-phase-locked* activity (`8–25 Hz`). Because standard ITPC has a notorious sample-size bias ($1/\sqrt{N_{\mathrm{trials}}}$) when targets (20%) have 4× fewer trials than standards (80%), we hypothesized that equal-trial-count resampling is mandatory for an unbiased Target − Standard ITPC comparison.

**AUTHOR (STUDENT):** **2. Implementation Walkthrough.** In `01_compute_neuro_signals.py` lines 207–213, `n_m = min(len(idx_t), len(idx_s))`, `itpc_t = np.abs(unit_phase[idx_t[:n_m]].mean(axis=0))`, and `itpc_s` averages 20 without-replacement random draws (`rng = np.random.default_rng(42 + r.subject_num)`) of size `n_m` from `idx_s`. `05_make_funnel_figures.py` lines 697–713 plot `p3_itpc_diff_mean` with symmetric `RdBu_r` (`±vlim_i`).

**AUTHOR (STUDENT):** **3. Output and Verified Stats.** From `funnel_stats.json` and `funnel_macros.tex`:
- Low-frequency `2–7 Hz` (`250–650 ms`): strong stimulus-locked phase alignment **`+0.053 ± 0.014`** ($t = 3.89, p = 0.0004$).
- Alpha/beta `8–25 Hz` (`350–750 ms`): dead-zero phase locking **`-0.001 ± 0.004`** ($t = -0.29, p = 0.773$).

**AUTHOR (STUDENT):** **4. Caption Summary and Interpretation.** Together, F3B and F3C establish the exact biophysical duality of the human P300: below `8 Hz` it is phase-locked (`ITPC = +0.053, p = 0.0004`), whereas across `8–25 Hz` it is purely induced non-phase-locked ERD (`ERSP = -0.89 dB, p < 0.0001`; `ITPC = -0.001, p = 0.773`).

**MENTOR:** **5. Critical Interrogation.** Textbook-quality psychophysiology! Equal-trial-count 20-draw ITPC is exactly how you kill the 4:1 oddball trial-count bias. One tiny code hygiene check in `01_compute_neuro_signals.py` line 211: `idx_t[:n_m]` works here because targets are always the minority class (`len(idx_t) < len(idx_s)`), *but* if anyone reuses this function on a balanced or inverted-ratio paradigm, taking the first `n_m` trials deterministically would be asymmetric—better to resample whichever class is larger (or assert `len(idx_t) <= len(idx_s)`). And add the `(250–650 ms)` / `(350–750 ms)` integration windows to the F3C caption just like F3B.

**AUTHOR (STUDENT):** **6. Agreed Changes for F3C.**
1. Explicitly state the `(250–650 ms)` and `(350–750 ms)` integration windows in the F3C caption.
2. Guard `01_compute_neuro_signals.py` line 211 so both classes are symmetrically handled if `len(idx_t) > len(idx_s)`.

---

### SCENE 4: PANEL F3D — RELIABILITY VERSUS PARIETAL P300 CONSTRUCT SPECIFICITY (N = 40)

**AUTHOR (STUDENT):** **1. Hypothesis and Design.** Panel F3D visualizes the Table T3 reliability–specificity dissociation: plotting Spearman–Brown split-half reliability ($r_{\mathrm{SB}}$, x-axis) against partial Pearson correlation with artifact-cleaned `Pz` P300 (y-axis, controlling for VEOG, tonic alpha, and baseline RMS), bounded by the classical independent-error attenuation ceiling $\sqrt{r_{\mathrm{SB},X} \cdot r_{\mathrm{SB,clean}}}$.

**AUTHOR (STUDENT):** **2. Implementation Walkthrough.** Lines 715–765 of `05_make_funnel_figures.py` plot the attenuation bound (`rsb_clean = 0.696`), the vertical dotted anchor at `r_SB = 0.696`, `Raw Univariate Pz` (gray diamond at `0.327, 0.686`), 4 open within-participant markers (with explicit `±0.007` horizontal jitter on `Within_Human_MVPA_LDA` and `Within_Matched_MVPA_PSD` at `0.950, -0.051` / `0.949, -0.054`), and 5 filled cross-participant markers.

**AUTHOR (STUDENT):** **3. Output and Verified Stats.** Visually, every single point sits cleanly below the dashed attenuation curve *except* `Raw Univariate Pz` (`0.327, 0.686`), which is explicitly labeled `(Shared-Electrode Trials)` because it shares single-trial background EEG noise with cleaned `Pz`. All four open within-participant markers hug `y ≈ 0` (`-0.054` to `+0.084`) despite sky-high reliability (`0.901–0.950`). Among cross-participant decoders, `Canonical MVPA` (filled blue pentagon) stands clearly highest at **`(0.740, 0.509)`**, significantly above `Universal-Brain` (`0.863, 0.329`, Williams–Steiger $t = 2.04, p = 0.049$), `LUNA-Huge` (`0.873, 0.223`), `Matched Linear+PSD` (`0.893, 0.165`, $t = 3.56, p = 0.001$), and `REVE-Large` (`0.886, 0.139`, $t = 3.96, p = 0.0004$).

**AUTHOR (STUDENT):** **4. Caption Summary and Interpretation.** F3D is the psychometric punchline of Stage 2A: high split-half reliability does *not* guarantee construct validity! Within-participant decoders achieve `r_SB > 0.90` while measuring almost zero between-participant parietal P300 variance, and cross-participant FMs trade away construct specificity for broadband discriminative power.

*(MENTOR points at the legend in the lower-left corner of Panel F3D.)*

[INNER MONOLOGUE — MENTOR]
*Aha! Line 720: `r_SB = 0.696` has a raw ASCII underscore `r_SB` instead of math-mode `$r_{\mathrm{SB}}$`! And the legend has 10 entries stacked vertically—very clean, doesn't hit any points, EXCEPT `REVE-Large` (magenta square) sits right on the horizontal dotted line `y = 0.0`? No, wait—that's the legend icon for `REVE-Large` sitting right over the `y = 0.0` gridline, which is totally fine. Also disclose the `±0.007` jitter in the caption!*

**MENTOR:** **5. Critical Interrogation.** Super insightful plot—and resolving the "above-ceiling paradox" by plotting the `Cleaned Univariate Pz Anchor` (`0.696`) and labeling `Raw Univariate Pz` as `(Shared-Electrode Trials)` is textbook-level psychometric rigor! Two small polish items:
1. On line 720 of `05_make_funnel_figures.py`, format `r_SB` in math mode (`$r_{\mathrm{SB}} = 0.696$`) instead of raw ASCII `r_SB = 0.696`.
2. Disclose the `±0.007` horizontal visual jitter applied to the two overlapping open markers (`Within Canonical MVPA` and `Within Matched Linear+PSD` at `r_SB = 0.950 / 0.949`) in the F3D caption for complete visual transparency.

**AUTHOR (STUDENT):** **6. Agreed Changes for F3D.**
1. Render `$r_{\mathrm{SB}}$` in LaTeX math mode in the F3D legend (line 720).
2. Add a brief parenthetical in the F3D caption noting the `±0.007` horizontal visual offset separating the two overlapping within-participant classical markers.

*(End of Act IV. AUTHOR clicks to Page 6: Figure F4.)*


---

# ACT V — FIGURE F4 (STAGE 2B: SPATIAL OCULAR SHORTCUTS & SURFACE LAPLACIAN FILTERING)

**SETTING:** *The left monitor displays `figures/figF4_stage2b_spatial_ocular_csd.png` and `tex/fig_F4_stage2b_spatial_ocular_csd.tex`. The right monitor shows `01_compute_neuro_signals.py` lines 77–187 and 495–556, alongside `05_make_funnel_figures.py` lines 774–954.*

### SCENE 1: PANEL F4A — SCALP OCULAR BLINK LEAKAGE VERSUS P300 PRESERVATION (N = 40)

**AUTHOR (STUDENT):** **1. Hypothesis and Design.** Panel F4A validates our railed-sensor-guarded, passband-matched (`0.3–30 Hz`) OLS electrooculogram regression across all $N = 40$ `P3` participants. Our hypothesis is that proper OLS EOG regression should strip prefrontal blink leakage (`Fp1`/`Fp2`) by `> 80%` with zero posterior occipital leakage injection (`Oz`), while fully preserving the canonical midline parietal P300 topography (`Pz`, `300–600 ms`).

**AUTHOR (STUDENT):** **2. Implementation Walkthrough.** In `01_compute_neuro_signals.py` lines 77–187, `_interpolate_railed_channels(threshold_uv=500.0)` first 3D spherical-spline interpolates disconnected sensors (`sub-009 PO8`, `sub-030 Fp1`, `sub-035 PO3`, `sub-039 Oz`—preventing `sub-039`'s `8.2 mV` railed `Oz` channel from corrupting OLS regression weights!). Then `beta` is fit strictly on passband-matched `0.3–30 Hz` centered scalp and bipolar `HEOG`/`VEOG` signals (`np.linalg.lstsq`), and subtracted from `0.1 Hz` high-passed scalp EEG before `P9/P10` mastoid re-referencing and `30 Hz` low-passing. Blink leakage is quantified as top-quartile minus bottom-quartile VEOG trial RMS (`0–800 ms`). `05_make_funnel_figures.py` lines 785–824 render the `2×2` topomaps with dedicated right-side colorbar axes (`sub_a[0, 2]` and `sub_a[1, 2]`).

**AUTHOR (STUDENT):** **3. Output and Verified Stats.** From `funnel_stats.json` and `funnel_macros.tex`:
- **Prefrontal Blink RMS (`Fp1`/`Fp2`):** attenuated by **`84.0%`** (`53.07 → 8.49 μV`, $t = 8.72, p < 0.0001$).
- **Occipital Control (`Oz`):** **`2.29 → 2.59 μV`** (zero fake posterior blink injection!).
- **Midline Parietal P300 (`Pz`, `300–600 ms`):** fully preserved—in fact slightly cleaner—at **`+6.11 → +6.55 μV`**.

**AUTHOR (STUDENT):** **4. Caption Summary and Interpretation.** F4A proves that our EOG regression is physically clean and unbiased: it removes 84% of prefrontal blink energy without introducing posterior artifacts or attenuating the true parietal P300 generator.

*(MENTOR squints closely at the top two dark-purple/black `magma` heads in Panel F4A and checks lines 804 & 808 of `05_make_funnel_figures.py`.)*

[INNER MONOLOGUE — MENTOR]
*Awesome fix on `sub-039 Oz`—that completely eliminated the posterior artifact! Look at lines 804 and 808 though: `np.maximum(0.0, bl_raw)` and `np.maximum(0.0, bl_cln)` clip negative RMS differences to 0.0, AND because `magma` goes to pure black at 0.0, the entire posterior half of `Blink: EOG-Regressed` is a solid black circle where the black electrode dots disappear!*

**MENTOR:** **5. Critical Interrogation.** Catching `sub-039`'s railed `Oz` channel and fitting OLS strictly on `0.3–30 Hz` passband-matched signals is *textbook* psychophysiology—well done! Two subtle visual/code checks on F4A:
1. On lines 804 and 808, you clip `np.maximum(0.0, bl_raw)` and `np.maximum(0.0, bl_cln)` to force a sequential `0..vmax` colormap. Did any channels actually go slightly negative after EOG regression? Even if tiny (`-0.2 μV`), mention the non-negative display floor (or use a light-background sequential colormap like `YlOrRd` / `Reds`!)—because right now, on `magma`, the entire posterior scalp of `Blink: EOG-Regressed` turns pitch black and swallows the black electrode dots!
2. Also, in your caption line 59, you mention `interpolating disconnected sensor Oz in sub-039`, whereas `funnel_stats.json` actually interpolated **4** railed channels (`sub-009 PO8`, `sub-030 Fp1`, `sub-035 PO3`, `sub-039 Oz`)! Reporting all 4 (`4 disconnected channels across 4 participants, including sub-039 Oz`) is more accurate and transparent.

**AUTHOR (STUDENT):** **6. Agreed Changes for F4A.**
1. Switch the Blink topomap colormap from `magma` to a light-background sequential colormap (e.g., `YlOrRd` or `inferno_r`) so sensor dots remain crisp and legible over the clean posterior scalp.
2. Update the F4A caption to report all 4 interpolated railed channels (`sub-009 PO8`, `sub-030 Fp1`, `sub-035 PO3`, `sub-039 Oz`) rather than only `sub-039 Oz`.

---

### SCENE 2: PANEL F4B — CROSS-PARTICIPANT BIDIRECTIONAL ELECTROOCULOGRAM REGRESSION (N = 40)

**AUTHOR (STUDENT):** **1. Hypothesis and Design.** Panel F4B tests our **bidirectional ocular-confound hypothesis** strictly within the cross-participant regime ($N = 40$): on centrally presented `P3` (where blinks are orthogonal noise, pure bipolar EOG = `0.532`), EOG regression should preserve or slightly improve decoding; on lateralized `N2pc` (where target hemifield induces correlated lateral saccades, pure bipolar EOG = `0.682`), EOG regression should strip ocular inflation symmetrically across classical, frozen FM, and fine-tuned FM pipelines.

**AUTHOR (STUDENT):** **2. Implementation Walkthrough.** Lines 825–883 of `05_make_funnel_figures.py` plot five 100% cross-participant paired slopegraphs (`_draw_slope_pair`, left node = Raw, right node = EOG-Regressed): `Matched Linear+PSD (P3 Cross)`, `Universal-Brain (P3 Cross)` | dashed vertical divider | `Matched Linear+PSD (N2pc Cross)`, `Universal-Brain (N2pc Cross)`, and `CBraMod Fine-Tuned (N2pc Cross)`, overlaid with horizontal red reference lines for pure bipolar EOG on `P3` (`0.532`, dotted) and `N2pc` (`0.682`, dashed).

**AUTHOR (STUDENT):** **3. Output and Verified Stats.** From `funnel_macros.tex`:
- **P3 Cross (pure EOG = `0.532`):** `Matched Linear+PSD` rises `0.787 → 0.796`; `Universal-Brain` rises `0.819 → 0.821` ($\Delta = +0.002, p = 0.615$, higher in `22 / 40` participants; caption also discloses within-participant `0.761 → 0.774, p = 0.002`).
- **N2pc Cross (pure EOG = `0.682`):** ALL pipelines drop symmetrically when saccades are removed: `Matched Linear+PSD` `0.712 → 0.669`; `Universal-Brain` `0.720 → 0.678` ($p < 0.0001$, dropping in `32 / 40` participants); `CBraMod Fine-Tuned` `0.730 → 0.683` ($p < 0.0001$, still outperforming cleaned `Matched Linear+PSD` `0.669`, $p = 0.004$).

**AUTHOR (STUDENT):** **4. Caption Summary and Interpretation.** F4B resolves the ocular-shortcut debate cleanly: EOG is a *nuisance* on central `P3` (cleaning helps or preserves accuracy) and a *stimulus-locked shortcut* on lateralized `N2pc` (cleaning strips `~4–5` AUROC points symmetrically across both classical and foundation models).

**MENTOR:** **5. Critical Interrogation.** Bravo on enforcing 100% cross-participant regime parity here—comparing raw cross vs. cleaned cross eliminates any apples-to-oranges confusion. One sharp question: on `N2pc`, notice that *after* EOG regression, `Universal-Brain` (`0.678`), `Matched Linear+PSD` (`0.669`), and `CBraMod Fine-Tuned` (`0.683`) sit almost *right on top of* the dashed red `Bipolar Electrooculogram (N2pc Attention)` line (`0.682`)! A reader might glance at the plot and think *"Wait—if cleaned EEG is 0.678 and pure HEOG is 0.682, is cleaned EEG still just residual eye movement?"* Make sure the caption explicitly explains that `0.682` is the *uncleaned* pure-HEOG upper bound (demonstrating how strong the lateral saccade confound is *before* regression), not a residual floor *after* regression!

**AUTHOR (STUDENT):** **6. Agreed Changes for F4B.**
1. Add one clarifying phrase to the F4B caption explicitly labeling the dashed red `0.682` line as the *uncleaned* bipolar EOG shortcut ceiling so readers do not confuse it with post-regression residual ocular leakage.

---

### SCENE 3: PANEL F4C — SIXTY-FOUR-CHANNEL MOTOR-IMAGERY TOPOGRAPHIES (PHYSIONET, N = 103)

**AUTHOR (STUDENT):** **1. Hypothesis and Design.** Panel F4C extends the spatial-shortcut audit to the complete valid PhysioNet Motor Imagery archive ($N = 103$, runs `R04` + `R08`, Left vs. Right hand imagery). We hypothesized that raw low-frequency (`0.3–4 Hz`) potentials are dominated by a volume-conducted anterior frontal saccade dipole (`F7 − F8`), whereas spherical-spline Surface Laplacian Current Source Density (`CSD`, `8–30 Hz` log-power) isolates genuine radial contralateral sensorimotor mu/beta desynchronization over `C3`/`C4`.

**AUTHOR (STUDENT):** **2. Implementation Walkthrough.** In `01_compute_neuro_signals.py` lines 495–555, `compute_eegbci_topomaps()` loads all `N = 103` valid subjects (`exclude_corrupted=True`), computes (a) `0.3–4 Hz` raw Left − Right potential (`0.5–3.5 s` minus `0.0–0.2 s` mean), and (b) `mne.preprocessing.compute_current_source_density` followed by `8–30 Hz` filtering and `10 log10(var_left) - 10 log10(var_right)` in `0.5–3.5 s`. `05_make_funnel_figures.py` lines 885–911 plot both 64-channel topomaps side by side with horizontal colorbars.

**AUTHOR (STUDENT):** **3. Output and Verified Stats.** From `funnel_stats.json` and `funnel_macros.tex`:
- **Raw `0.3–4 Hz` Frontal Saccade Dipole (`F7 − F8`, $N = 103$):** **`23.47 ± 3.56 μV`** ($t = 6.59, p < 0.0001$), glowing intensely red on left frontal (`~+12 μV`) and deep blue on right frontal (`~-11 μV`).
- **Surface Laplacian `CSD 8–30 Hz` Sensorimotor ERD (`C3 − C4`, $N = 103$):** **`1.06 ± 0.13 dB`** ($t = 8.02, p < 0.0001$), showing a razor-sharp radial dipolar pair directly over `C3` (red) and `C4` (blue) with zero frontal contamination.

**AUTHOR (STUDENT):** **4. Caption Summary and Interpretation.** F4C is visual proof of why raw motor-imagery benchmarks on PhysioNet EEGBCI are dangerously confounded by cue-locked lateral eye movements, and why full-cap Surface Laplacian `CSD` recovers true radial sensorimotor cortex rhythms.

*(MENTOR taps line 515 of `01_compute_neuro_signals.py` on the right monitor.)*

[INNER MONOLOGUE — MENTOR]
*Wait a second! Look at line 511 and 515 of `01_compute_neuro_signals.py`: `_extract_epochs_from_raw(raw_low, r.event_times_s, 0.0, 3.5, sf)` and then subtracting `ep_low[:, :, :int(round(0.2 * sf))].mean()`! That's a `0.0–0.2 s` POST-cue baseline, not a pre-cue baseline! Why? Because PhysioNet runs sometimes have events starting near `t=0`! That's totally defensible for a slow saccade (`0.5–3.5 s` relative to cue onset `0.0–0.2 s`), as long as it's documented.*

**MENTOR:** **5. Critical Interrogation.** Visually, F4C is a knockout—that frontal dipole vs. radial `C3`/`C4` contrast will make every EEG reviewer smile. One sharp methods check on `01_compute_neuro_signals.py` line 515: you epoched `[0.0, 3.5] s` and baselined `0.5–3.5 s` against `0.0–0.2 s` *post-cue* (rather than `-0.2–0.0 s` pre-cue). Also, notice your colorbar on the left topomap spans roughly `±13 μV` while the caption quotes `F7 minus F8 = 23.47 μV`—which is totally consistent (`+12` minus `-11 ≈ 23`), just add a tiny note `(signed F7 − F8 difference across the bilateral dipole)` so nobody thinks `23.47 μV` exceeds the `±13 μV` colorbar!

**AUTHOR (STUDENT):** **6. Agreed Changes for F4C.**
1. Document the `0.5–3.5 s` imagery window (and `0.0–0.2 s` cue-onset baseline for raw `0.3–4 Hz`) plus clarify that `23.47 μV` is the bilateral `F7 − F8` difference across the `±13 μV` dipole in the F4C caption/methods.

---

### SCENE 4: PANEL F4D — TWENTY-ONE-CHANNEL MOTOR STRIP: RAW VERSUS SURFACE LAPLACIAN

**AUTHOR (STUDENT):** **1. Hypothesis and Design.** Panel F4D tests how classical Riemannian vs. foundation models behave when we restrict to the 21-channel sensorimotor strip and apply Surface Laplacian `CSD` on PhysioNet EEGBCI—stratified onto `Universal-Brain`'s strictly unseen $N = 20$ holdout (trained on $N = 83$) and overlaid with the full $N = 103$ archive 5-fold means. We hypothesized that `Recentered Filter-Bank Riemannian` would remain invariant to `CSD`, whereas any foundation model leaning on volume-conducted frontal saccades (`LUNA-Huge`) would collapse once `CSD` strips tangential volume conduction.

**AUTHOR (STUDENT):** **2. Implementation Walkthrough.** Lines 912–953 of `05_make_funnel_figures.py` plot four paired slopegraphs (`_draw_slope_pair`) on the $N = 20$ strictly unseen holdout from `cons["eegbci_stratified_103_and_20holdout"]` (`motor21_raw` vs. `motor21_csd`): `Recentered Filter-Bank Riemannian` | dashed divider | `Universal-Brain`, `LUNA-Huge`, `CBraMod Fine-Tuned`, with open white diamonds showing the full $N = 103$ archive 5-fold cross-validation means.

**AUTHOR (STUDENT):** **3. Output and Verified Stats.** From `funnel_macros.tex`:
- `Recentered Filter-Bank Riemannian`: invariant on holdout (`0.722 → 0.709`) and full archive (`0.767 → 0.754`).
- `Universal-Brain`: retains cortical accuracy on holdout (`0.779 → 0.686`) and full archive (`0.777 → 0.740`).
- `LUNA-Huge`: collapses near chance on holdout (**`0.869 → 0.516`**, dropping in **`20 / 20`** unseen participants!) and full archive (`0.798 → 0.567`).
- `CBraMod Fine-Tuned`: drops from inflated raw (`0.925 → 0.714` holdout; `0.893 → 0.747` full archive) yet adapts strongly on clean `CSD` signals.

**AUTHOR (STUDENT):** **4. Caption Summary and Interpretation.** F4D delivers a devastating empirical lesson: raw motor-imagery benchmarks can make `LUNA-Huge` look like a superstar (`0.869`), when in fact `20 / 20` unseen participants collapse to chance (`0.516`) the instant Surface Laplacian `CSD` removes volume-conducted frontal saccades—whereas `Recentered Filter-Bank Riemannian` (`0.754` full / `0.709` holdout), `CBraMod Fine-Tuned` (`0.747` / `0.714`), and `Universal-Brain` (`0.740` / `0.686`) preserve genuine radial motor-cortex decoding.

**MENTOR:** **5. Critical Interrogation.** That `20 / 20` collapse on `LUNA-Huge` is unforgettable. One minor visual/caption question: why did `REVE-Large` and `LaBraM` (which are in Table T1 and `funnel_macros.tex`: `MIHOCSDREVE = 0.654`, `MIHOCSDLaBraM = 0.640`) get omitted from F4D? Because of pretraining overlap (`Yes*` in Table T1)! Say that explicitly in the F4D caption (*"excluding `REVE-Large` and `LaBraM` due to unstratified EEGBCI pretraining overlap; full archive numbers in `funnel_macros.tex`"*) so readers appreciate why those exact four pipelines were chosen!

**AUTHOR (STUDENT):** **6. Agreed Changes for F4D.**
1. Add one sentence to the F4D caption explaining that F4D focuses on the overlap-free/holdout-stratified pipelines (`Recentered Filter-Bank Riemannian`, `Universal-Brain`, `LUNA-Huge`, `CBraMod Fine-Tuned`), excluding `REVE-Large` and `LaBraM` due to unstratified PhysioNet EEGBCI pretraining overlap.

*(End of Act V. AUTHOR clicks to Page 7: Figure F5.)*


---

# ACT VI — FIGURE F5 (STAGE 3: BETWEEN ALL FIVE FOUNDATION MODELS)

**SETTING:** *The left monitor displays `figures/figF5_stage3_between_five_fms.png` and `tex/fig_F5_stage3_between_five_fms.tex`. The right monitor shows `02_run_missing_controls_and_inlp.py` lines 187–422 and `05_make_funnel_figures.py` lines 960–1122. Dusk has settled outside the lab window; the glow of the two monitors sharpens every curve on screen.*

### SCENE 1: PANEL F5A — FIRST-LAYER PRETRAINED SPECTRAL FILTER IMPRINTS

**AUTHOR (STUDENT):** **1. Hypothesis and Design.** Panel F5A begins Stage 3 (comparing between foundation models) by auditing the *first-layer input stems* directly in the frequency domain (`1–95 Hz`). We hypothesized that large-scale pretraining hard-codes distinct spectral inductive biases—including low-frequency delta/DC suppression and spontaneous `50`/`60 Hz` mains-line imprints—directly into the input weights before any transformer self-attention occurs.

**AUTHOR (STUDENT):** **2. Implementation Walkthrough.** Lines 970–1002 of `05_make_funnel_figures.py` load `mech_interp/results/pillar1_weight_spectral_anatomy.json` (`first_layer_spectroscopy`). For `Universal-Brain` (9-tap `conv0`) and `REVE-Large` (`1,216` linear patch filters), it plots the ratio of pretrained mean normalized filter spectrum to randomly initialized spectrum (`gain_ub`, `gain_rv`). For `CBraMod` (explicit Fourier stem `1–75 Hz`), it plots `w_cb[mask_cb] / np.median(w_cb[mask_cb])`. Dotted vertical guides mark `50 Hz` and `60 Hz`, and a shaded band marks `0.5–8 Hz` delta/theta.

**AUTHOR (STUDENT):** **3. Output and Verified Stats.** From `funnel_macros.tex` and the rendered PNG:
- `Universal-Brain` (vermilion): strong low-frequency differentiation—**`5.4×` DC** and **`4.4×` delta (`0.5–4 Hz`) suppression** relative to random weights, smoothly flattening near `1.0–1.15` above `15 Hz`.
- `REVE-Large` (magenta): **`2.1×` delta suppression** plus two razor-sharp spontaneous power-line notches at `50 Hz` (`0.651 %/Hz`) and `60 Hz` (`0.464 %/Hz`).
- `CBraMod` (burgundy, `1–75 Hz`): a `50 Hz` notch (`norm = 0.279`) paired with a huge **`60 Hz` clinical mains resonance spike** (`norm = 0.855`, > `2.1×` its median!).

**AUTHOR (STUDENT):** **4. Caption Summary and Interpretation.** F5A proves that pretraining corpora leave forensic spectral fingerprints in the very first layer: `Universal-Brain` learns a smooth high-pass differentiator, `REVE-Large` learns dual 50/60 Hz line-noise rejection, and `CBraMod` (trained heavily on 60 Hz North American clinical TUEG recordings) actually *amplifies* 60 Hz mains!

*(MENTOR taps lines 982–986 of `05_make_funnel_figures.py` with the red pen.)*

[INNER MONOLOGUE — MENTOR]
*Hold on! Look at lines 975, 980, and 986: `gain_rv` and `gain_ub` are divided by `random_init` spectra, so `y = 1.0` literally means "equal to random initialization." `gain_cb` (`CBraMod`), however, is divided by `np.median(w_cb[mask_cb])`—its own median! That's a normalization mismatch against the dashed line labeled `Randomly Initialized Baseline`!*

**MENTOR:** **5. Critical Interrogation.** Super compelling spectroscopy—that `60 Hz` spike in `CBraMod` is pure gold. One mathematical precision catch on lines 982–986: `Universal-Brain` and `REVE-Large` are normalized relative to their *randomly initialized* filter spectra (`pretrained / random`), whereas `CBraMod` is normalized relative to its *own median* (`w_cb / median(w_cb)`). Putting all three against a single horizontal dashed line labeled `Randomly Initialized Baseline` is slightly imprecise for `CBraMod`—state explicitly in the F5A caption (and legend, e.g., `CBraMod Fourier Stem (Median-Normalized)`) that `CBraMod`'s explicit FFT projection is median-normalized across `1–75 Hz`! Also note briefly why `LUNA-Huge` and `LaBraM` aren't overlaid here (their stems are patch-embedding / temporal-conv blocks not included in Pillar 1's FFT stem ratio).

**AUTHOR (STUDENT):** **6. Agreed Changes for F5A.**
1. Label `CBraMod` explicitly as `CBraMod Fourier Stem (1–75 Hz, Median-Normalized)` in the F5A legend and caption so the normalization difference from `UB`/`REVE` (ratio vs. random init) is 100% transparent.

---

### SCENE 2: PANEL F5B — COMPLETE FIVE-MODEL PATCH DURATION, RANDOM FLOOR, AND PHASE SENSITIVITY

**AUTHOR (STUDENT):** **1. Hypothesis and Design.** Panel F5B tests all five foundation models ordered by temporal patch duration (`156 ms` → `500 ms` → `1000 ms`) on two mechanistic hypotheses on `P3` ($N = 40$, 30-sensor probe): (i) Do longer temporal patches increase reliance on non-phase-locked spectral power (measured by Fourier phase-scrambled surrogates)? (ii) How much of each encoder's frozen P3 decoding comes from *pretraining* versus *architecture alone* (measured against 3-seed randomly initialized weights)?

**AUTHOR (STUDENT):** **2. Implementation Walkthrough.** In `02_run_missing_controls_and_inlp.py` lines 100–258, `run_cbramod_labram_controls()` runs 3-seed (`12345, 12346, 12347`) random-init evaluations and per-trial shared-phase Fourier scrambling (`_phase_scramble_recs`) for `CBraMod` and `LaBraM` on all $N = 40$ participants, saving to `funnel_controls_and_inlp_v2.json`. `05_make_funnel_figures.py` lines 1004–1051 merge those with `LUNA-Huge`, `Universal-Brain`, and `REVE-Large` from `round2_consolidated_audit.json` and `erpcore_full40_P3.json`, plotting vertical triplets (`Filled` = Pretrained Intact, `Tinted` = Random Weights, `Open` = Phase-Scrambled, all with `± SEM`).

**AUTHOR (STUDENT):** **3. Output and Verified Stats.** Reading directly from `funnel_macros.tex` and `funnel_controls_and_inlp_v2.json`:
- `LUNA-Huge` (`156 ms`): Pretrained **`0.774`**, Random **`0.722 ± 0.0056`** ($\Delta = +0.053, p < 0.0001$), Phase-Scrambled **`0.564`**.
- `Universal-Brain` (`500 ms`): Pretrained **`0.819`**, Random **`0.755 ± 0.0067`** ($\Delta = +0.064, p < 0.0001$), Phase-Scrambled **`0.600`**.
- `REVE-Large` (`1000 ms`): Pretrained **`0.795`**, Random **`0.770 ± 0.0032`** ($\Delta = +0.025, p < 0.0001$), Phase-Scrambled **`0.627`**.
- `CBraMod` (`1000 ms`): Pretrained **`0.730`**, Random **`0.751 ± 0.0107`** (**$\Delta = -0.022, p = 0.002$**!), Phase-Scrambled **`0.608`**.
- `LaBraM` (`1000 ms`): Pretrained **`0.648`**, Random **`0.714 ± 0.0098`** (**$\Delta = -0.066, p < 0.0001$**!), Phase-Scrambled **`0.541`**.

**AUTHOR (STUDENT):** **4. Caption Summary and Interpretation.** F5B is a showstopper: first, phase-scrambled accuracy climbs monotonically with patch duration among the top encoders (`LUNA` `0.564` → `UB` `0.600` → `REVE` `0.627` / `CBraMod` `0.608`); second, pretraining lift is sharply architecture-dependent—strongly positive in `Universal-Brain` (`+0.064`) and `LUNA-Huge` (`+0.053`), modest in `REVE-Large` (`+0.025`), and **significantly negative** in `CBraMod` (`-0.022, p = 0.002`) and `LaBraM` (`-0.066, p < 0.0001`)!

*(MENTOR smiles—genuinely impressed by the empirical result—then glances back at the legend.)*

**MENTOR:** **5. Critical Interrogation.** Completing all five triplets here is *huge*—seeing random `CBraMod` (`0.751`) and random `LaBraM` (`0.714`) beat their own pretrained checkpoints on frozen P3 probing is the kind of honest, falsifiable result that makes a paper famous! Two quick checks:
1. Just as we agreed for Table T4, change the legend text on line 1046 from `Tinted: Norm-Verified Random Weights` to `Tinted: Norm-Audited Random Weights (3 Seeds)`.
2. Look at `LaBraM`'s phase-scrambled score (`0.541`)—it's lower than `LUNA` (`0.564`) despite having a `1000 ms` patch, simply because `LaBraM`'s overall frozen P3 score is weak (`0.648`), yet as a *fraction of above-chance accuracy* (`(0.541-0.5)/(0.648-0.5) = 27.7%`), it still retains substantial non-phase-locked variance! Mentioning that nuance in one clause makes the patch-duration interpretation bulletproof.

**AUTHOR (STUDENT):** **6. Agreed Changes for F5B.**
1. Update the F5B legend and caption from "Norm-Verified" to "Norm-Audited (3 Seeds)" to align with Table T4.
2. Add one clarifying phrase in the F5B caption noting `LaBraM`'s lower absolute phase-scrambled score (`0.541`) reflects its lower frozen intact baseline (`0.648`), while `REVE-Large` (`0.627`) and `CBraMod` (`0.608`) show the highest absolute phase-scrambled decoding among `1000 ms` encoders.

---

### SCENE 3: PANEL F5C — LAYERWISE ODDBALL EMERGENCE AND MASKED-RECONSTRUCTION COMPRESSION

**AUTHOR (STUDENT):** **1. Hypothesis and Design.** Panel F5C directly explains *why* `CBraMod` had negative frozen pretraining lift in F5B! Our hypothesis is that masked-autoencoder / reconstruction objectives compress linear probeability in the final transformer blocks (forcing representations back toward low-level input patch reconstruction), whereas `Universal-Brain` and `REVE-Large` monotonically build linearly separable P300 features across depth.

**AUTHOR (STUDENT):** **2. Implementation Walkthrough.** Lines 1053–1074 of `05_make_funnel_figures.py` plot `mech_interp/results/pillar2_residual_stream_platonic.json` (`trajectories`) across normalized depth `0.0..1.0` (`Input Stem` → `Final Block`) using an 8-region non-dipole-canceling anatomical probe (holding probe dimensionality uniform across architectures and layers) for `Universal-Brain` (pretrained & random), `REVE-Large`, and `CBraMod`. At `x = 1.0`, lines 1064–1066 overlay `CBraMod Fine-Tuned (Two-Phase LP-FT)` (`0.781`) with an upward burgundy arrow from `CBraMod`'s final block (`0.721`).

**AUTHOR (STUDENT):** **3. Output and Verified Stats.** From `funnel_macros.tex`:
- `Universal-Brain` climbs smoothly from `0.776` (Stem) to **`0.807`** (Block 12), while random `Universal-Brain` stays flat (`0.751 → 0.751`).
- `REVE-Large` climbs steadily from `~0.745` to `~0.792`.
- `CBraMod` rises from `0.762` (Stem) to a peak of **`0.771`** at Block 2, then **collapses** across Blocks 8–12 down to **`0.721`**—and two-phase `LP-FT` fine-tuning rescues it to **`0.781`**.

**AUTHOR (STUDENT):** **4. Caption Summary and Interpretation.** F5C provides the exact mechanistic explanation for F5B's negative lift in `CBraMod`: the information is present in early blocks (`0.771` at Block 2), gets compressed by masked-reconstruction top blocks (`0.721` at Block 12), and is unlocked by `LP-FT` fine-tuning (`0.781`).

*(MENTOR taps lines 1064–1070 of `05_make_funnel_figures.py` with the red pen.)*

[INNER MONOLOGUE — MENTOR]
*WAIT A SECOND! Look at the y-axis label on line 1070: `Cross-Participant P3 Area Under Curve (8-Region Probe)`. Every single trajectory point is evaluated with the **8-region anatomical probe**. Yet line 1064 overlays `cb_ft = p3["intended_adaptation_5fold_40sub"]["cbramod_lpft"]["auroc_mean"]` (`0.781`), which is an end-to-end **30-sensor** fine-tuned model—NOT an 8-region probe!*

**MENTOR:** **5. Critical Interrogation.** Sharp catch on line 1064! Look at your y-axis label: `Cross-Participant P3 Area Under Curve (8-Region Probe)`. Every trajectory curve uses the 8-region anatomical probe (notice `Universal-Brain` ends at `0.807` instead of `0.819`, and `CBraMod` ends at `0.721` instead of `0.730`). Yet your overlaid `CBraMod Fine-Tuned` octagon (`0.781`) comes from the **30-sensor** end-to-end `LP-FT` model (`p3["intended_adaptation_5fold_40sub"]["cbramod_lpft"]`)! That's a `~0.009` readout-resolution offset (`0.721` 8-region vs. `0.730` 30-sensor). It doesn't change the qualitative story at all (`0.730 → 0.781` is still a massive `+0.051` rescue!), *but* you MUST disclose in the legend and caption that the `CBraMod Fine-Tuned` marker is the full 30-sensor `LP-FT` readout (`0.730 → 0.781`), not an 8-region linear probe!

**AUTHOR (STUDENT):** *(nodding immediately)* Yes! Adding `(30-Sensor End-to-End LP-FT)` to that legend entry and explicitly noting the 8-region (`0.721`) vs. 30-sensor (`0.730 → 0.781`) probe distinction in the F5C caption makes it 100% rigorous.

**MENTOR:** **6. Agreed Changes for F5C.**
1. Clarify in the F5C legend and caption that `CBraMod Fine-Tuned` (`0.781`) is the full 30-sensor end-to-end `LP-FT` readout (lifting frozen 30-sensor `CBraMod` from `0.730 → 0.781`), overlaid for reference at depth `1.0` alongside the 8-region layerwise probe trajectories.

---

### SCENE 4: PANEL F5D — ENCODER-WIDTH LAW: OBLIQUE LEACE VERSUS STANDARDIZED NULLSPACE SWEEP

**AUTHOR (STUDENT):** **1. Hypothesis and Design.** Panel F5D tests whether ocular blink variance (`VEOG`) can be erased *post-hoc* from frozen foundation-model representations via linear concept erasure—comparing closed-form rank-2 covariance-whitened oblique `LEACE` against mathematically fixed Standardized Iterative Nullspace Projection (`Std. INLP`, ranks `2, 8, 16, 32`) on strictly unseen `P3` participants ($N = 8$, fit on $N = 32$). We hypothesized an **encoder-width entanglement law**: narrow encoders ($D = 200$, `CBraMod`) store VEOG linearly and can be completely erased by rank-2 oblique `LEACE`, whereas wide encoders ($D = 768$ `Universal-Brain`, $D = 1280$ `REVE-Large`) nonlinearly entangle blink variance across many dimensions, resisting even rank-32 Euclidean `INLP` and leaving substantial unseen-participant leakage after `LEACE`.

**AUTHOR (STUDENT):** **2. Implementation Walkthrough.** In `02_run_missing_controls_and_inlp.py` lines 261–421, `fit_inlp_ocular_basis_standardized()` fixes the classic standardization-mismatch bug by standardizing `X_work` at each iteration, fitting Ridge (`alpha = 5000.0`, matching `eval_erasure_rigorously` Probe 1), mapping `w_eff = w_std / sd_1d` back to raw space, applying double-pass Modified Gram-Schmidt for float32 orthogonality, and projecting `X_work` orthogonally across 16 iterations (`r = 2..32`). `05_make_funnel_figures.py` lines 1076–1119 intentionally **disconnect** the left segment (`Unmodified → Oblique LEACE Rank 2`) from the right segment (`Unmodified → Std. INLP Ranks 2, 8, 16, 32`) across a vertical dashed divider (`x = 1.60`), plotting solid lines for the unseen-participant adversarial LOSO probe and dotted lines for source-participant guardedness.

**AUTHOR (STUDENT):** **3. Output and Verified Stats.** From `funnel_controls_and_inlp_v2.json` and `funnel_macros.tex`:
- **Oblique Mahalanobis LEACE (Rank 2):** nulls source-participant guardedness across all three encoders (`-0.017`, `-0.016`, `-0.016`), completely erases unseen-participant VEOG in narrow `CBraMod` (**`0.856 → -0.008`**), yet leaves substantial unseen-participant VEOG $R^2$ in wide `Universal-Brain` (**`0.841 → +0.436`**) and `REVE-Large` (**`0.821 → +0.304`**)—while preserving P3 decoding (`UB`: `0.7595 → 0.7593`, `CBraMod`: `0.6461 → 0.6493`).
- **Standardized Euclidean INLP (Ranks 2 → 32):** decays gradually without nulling source guardedness by rank 32: `CBraMod` `0.856 → 0.833 (r=2) → 0.497 (r=32)` (source `+0.233`), `REVE-Large` `0.821 → 0.818 → 0.597` (source `+0.622`), `Universal-Brain` `0.841 → 0.840 → 0.786` (source `+0.688`).

**AUTHOR (STUDENT):** **4. Caption Summary and Interpretation.** F5D provides both a theoretical and practical punchline: post-hoc linear erasure is *not* a substitute for pre-encoding physical EOG regression in wide foundation models—even exact covariance-whitened `LEACE` leaves `+0.304` to `+0.436` unseen-participant blink $R^2$ in `REVE-Large` and `Universal-Brain`, while Euclidean `INLP` barely dents correlated multi-sensor tokens even after removing 32 orthogonal directions!

*(MENTOR leans in, squinting at the orange dotted line on the far right of Panel F5D.)*

[INNER MONOLOGUE — MENTOR]
*WAIT A MINUTE! Look at the orange dotted line (`Universal-Brain` Source-Participant Guardedness) between `Std. INLP (Rank 16)` and `Std. INLP (Rank 32)`! It dips to `0.670` at Rank 16 and then goes UP slightly to `0.688` at Rank 32! Why would removing MORE directions make the Ridge probe's training-set guardedness $R^2$ go UP?! Because `eval_erasure_rigorously` re-standardizes the residual features (`(X - mu)/sd`) with fixed `alpha = 5000.0`, so shrinking the variance of correlated ocular dimensions changes the effective regularization ratio!*

**MENTOR:** **5. Critical Interrogation.** First, disconnecting `Oblique LEACE` from `Std. INLP` across the dashed divider is *magnificent*—zero false continuity! Second, look like a hawk at the orange dotted line (`Universal-Brain`, Source-Participant Guardedness) between `Rank 16` (`0.6702`) and `Rank 32` (`0.6877`)—and the magenta dotted line (`REVE-Large`) from `Unmodified` (`0.7512`) to `Rank 8` (`0.7704`). Why does source-participant `retrained_train_r2` tick *slightly upward* before dropping? Because `INLP` projects orthogonally in raw feature space while the evaluation probe re-standardizes residual coordinates with fixed `alpha = 5000.0`—as high-variance ocular directions are removed, re-standardization amplifies remaining correlated directions relative to fixed `alpha`! A mathematically sharp reviewer *will* spot that slight uptick on the orange dotted line—adding one crisp sentence in the methods/caption explaining why re-standardized fixed-`alpha` Ridge can be mildly non-monotonic under Euclidean `INLP` (unlike exact covariance-whitened `LEACE`) turns a potential "Wait, is there a bug?" into a masterclass in linear algebra!

**AUTHOR (STUDENT):** *(grinning in genuine awe)* I didn't even notice that `+0.670 → +0.688` micro-rebound until you zoomed right into the orange dotted line! That explanation—re-standardization interacting with fixed Ridge `alpha = 5000.0` under Euclidean projection—is 100% exact and actually reinforces *why* covariance-whitened `LEACE` is mathematically superior to Euclidean `INLP`!

**MENTOR:** **6. Agreed Changes for F5D.**
1. Add one brief technical note in the F5D caption/methods explaining that slight non-monotonicity of dotted source-guardedness curves under Euclidean `Std. INLP` (`UB` `r=16 → 32`: `+0.670 → +0.688`) arises from post-projection feature re-standardization under fixed Ridge `alpha = 5000.0`, contrasting with exact Mahalanobis-whitened `LEACE`.

*(End of Act VI. AUTHOR clicks to Page 8: Figure F6.)*


---

# ACT VII — FIGURE F6 (STAGE 4: DEEP-DIVE INSIDE FLAGSHIP UNIVERSAL-BRAIN)

**SETTING:** *The left monitor displays `figures/figF6_stage4_universal_brain_deepdive.png` and `tex/fig_F6_stage4_universal_brain_deepdive.tex`. The right monitor shows `05_make_funnel_figures.py` lines 1125–1263 and `02_run_missing_controls_and_inlp.py` lines 424–602.*

### SCENE 1: PANEL F6A — TEMPORAL GENERALIZATION MATRIX (P3) AND DEBIASED PLATONIC CKA

**AUTHOR (STUDENT):** **1. Hypothesis and Design.** Panel F6A opens Stage 4 (inside flagship `Universal-Brain`) by pairing two geometric lenses on `P3` ($N = 40$): (i) a cross-participant King & Dehaene temporal generalization matrix (`TGM`, `20 ms` bins) testing whether the human P300 is a sustained square plateau bisected by `Universal-Brain`'s `500 ms` patch boundary; and (ii) unbiased `HSIC_1` debiased linear `CKA` testing whether pretrained EEG foundation models converge to a shared "Platonic" representation while rotating away from narrowband `Canonical MVPA`.

**AUTHOR (STUDENT):** **2. Implementation Walkthrough.** Lines 1139–1179 of `05_make_funnel_figures.py` split `gs[0, 0]` into a `1×2` subgridspec: left (`ax_a`) renders `pd_["tgm_cross_auroc"]` from `results/psychophysiology_expansion.json` using `imshow(cmap="RdBu_r", vmin=0.45, vmax=0.72, aspect="auto")` with dotted vermilion lines at `500 ms`; right (`ax_cka`) plots five horizontal bars from `mech_interp/results/pillar2_residual_stream_platonic.json` (`platonic_cka`).

**AUTHOR (STUDENT):** **3. Output and Verified Stats.** From `funnel_macros.tex` and the rendered PNG:
- **Left (TGM):** resolves a brief diagonal early `N2` dynamic (`~220 ms`) followed by a bright red sustained square `P300` plateau (`320–620 ms`) sliced right through its center by the dotted vermilion `500 ms` patch boundary.
- **Right (Debiased Linear CKA):**
  - `Universal-Brain vs. REVE-Large (Final)`: **`0.736`** (strong cross-architecture Platonic convergence!)
  - `Universal-Brain vs. CBraMod (Mid Block)`: **`0.524`**
  - `Universal-Brain vs. Random Universal-Brain`: **`0.306`**
  - `Random Universal-Brain vs. Canonical MVPA`: **`0.222`**
  - `Universal-Brain vs. Canonical MVPA`: **`0.086`** (active rotation *away* from narrowband `Canonical MVPA` during pretraining!)

**AUTHOR (STUDENT):** **4. Caption Summary and Interpretation.** F6A visually reconciles Stage 1, Stage 2, and Stage 3: `Universal-Brain` and `REVE-Large` converge to a shared `0.736` CKA representation that actively rotates *away* from `Canonical MVPA` (`0.222 → 0.086`), which explains why they excel on sustained broadband `P3` while losing construct specificity to univariate `Pz`!

*(MENTOR squints at the TGM colorbar on the left of Panel F6A, then taps line 1144 of `05_make_funnel_figures.py`.)*

[INNER MONOLOGUE — MENTOR]
*WAIT A SECOND! Look at line 1144: `cmap="RdBu_r", vmin=0.45, vmax=0.72, aspect="auto"`! A diverging `RdBu_r` colormap puts pure WHITE at `(0.45 + 0.72) / 2 = 0.585`, NOT at chance `0.50`! So chance (`0.50`) is painted dark blue, and `0.585` (well above chance!) is painted white! AND `aspect="auto"` squishes a square time-by-time matrix into a tall skinny rectangle!*

**MENTOR:** **5. Critical Interrogation.** Two classic visualization catches on the left half of Panel F6A (`ax_a`, line 1144)!
1. Look at your diverging `RdBu_r` colormap: `vmin = 0.45, vmax = 0.72`. Because `RdBu_r` places its neutral white midpoint at `(0.45 + 0.72) / 2 = 0.585`, **chance-level `0.50` is rendered dark blue**, and **`0.585` (meaningful above-chance decoding!) is rendered white**! Use `matplotlib.colors.TwoSlopeNorm(vmin=0.45, vcenter=0.50, vmax=0.72)` (or a sequential colormap like `viridis`/`magma` starting at `0.50`) so neutral white sits *strictly* at chance `0.50`!
2. You set `aspect="auto"`, which stretches a square `[-200..800] × [-200..800] ms` temporal generalization matrix into a tall skinny rectangle! A King & Dehaene TGM should ALWAYS be `aspect="equal"` so the 45° diagonal is truly 45°!

**AUTHOR (STUDENT):** *(slaps forehead lightly, laughing)* `TwoSlopeNorm(vmin=0.45, vcenter=0.50, vmax=0.72)` + `aspect="equal"`! That will make the `320–620 ms` square P300 plateau look *literally* square and put neutral white squarely at chance `0.50`!

**MENTOR:** **6. Agreed Changes for F6A.**
1. Replace linear `vmin=0.45, vmax=0.72` on the TGM with `TwoSlopeNorm(vmin=0.45, vcenter=0.50, vmax=0.72)` so white = chance `0.50`.
2. Change `aspect="auto"` to `aspect="equal"` in `ax_a.imshow` (line 1144) so the time-by-time TGM is geometrically square.

---

### SCENE 2: PANEL F6B — UNCLIPPED CAUSAL LEAVE-ONE-CHANNEL-OUT OCCLUSION (P3, N = 40)

**AUTHOR (STUDENT):** **1. Hypothesis and Design.** Panel F6B asks *which scalp electrodes causally drive decoding* on `P3` ($N = 40$) using Leave-One-Channel-Out (`LOCO`) input occlusion—comparing `Canonical MVPA`, `Universal-Brain Uncleaned`, and `Universal-Brain EOG-Regressed` on a single unclipped diverging scale. We hypothesized that `Canonical MVPA` focuses tightly on midline parietal `Pz`, whereas uncleaned `Universal-Brain` recruits both contralateral motor `C3` and prefrontal ocular `Fp1`, and unsupervised EOG regression should slash `Fp1` reliance while preserving `C3`, `P9`/`P10`, and `Pz`.

**AUTHOR (STUDENT):** **2. Implementation Walkthrough.** Lines 1180–1214 of `05_make_funnel_figures.py` load `p3["loco_channel_occlusion_40sub"]["models"]` and `cons["eog_regressed_loco_p3_40sub"]`, compute `vmax_true = float(max(all_drops)) * 1.02` (eliminating 98th-percentile clipping!), and plot all three 30-channel topomaps on `vlim=(-vmax_true, vmax_true)` with a shared horizontal colorbar.

**AUTHOR (STUDENT):** **3. Output and Verified Stats.** From `funnel_macros.tex` and the rendered PNG:
- `Canonical MVPA`: sharp focal red hotspot over midline parietal `Pz` (`P8`, `CPz`), with a notable dark blue negative patch over left temporal `T7`/`TP7` (occluding noisy left temporal sensors slightly improves linear MVPA).
- `Universal-Brain Uncleaned`: strong hotspots at contralateral motor `C3` (**`+0.0058`**) and prefrontal ocular `Fp1` (**`+0.0038`**), plus `P9`/`P10`.
- `Universal-Brain EOG-Regressed`: prefrontal `Fp1` drops **55%** (`+0.0038 → +0.0017`), while genuine cortical recruitment persists at `C3` (`+0.0045`), `P9` (`+0.0042`), `P10` (`+0.0034`), and `Pz` (`+0.0024`).

**AUTHOR (STUDENT):** **4. Caption Summary and Interpretation.** F6B explains *both* why `Universal-Brain` leads on `P3` (it integrates distributed motor `C3`, ventral `P9`/`P10`, and parietal `Pz` signals) *and* why EOG regression is mandatory (it cuts prefrontal `Fp1` blink reliance in half without hurting genuine cortical channels).

*(MENTOR points at line 1198 of `05_make_funnel_figures.py` and line 82 of `06_build_figure_and_table_storyboard.py`.)*

[INNER MONOLOGUE — MENTOR]
*Two crisp catches! First, line 1198: `vmax_true = float(max(all_drops)) * 1.02`—if the most negative value (that deep dark blue blob on left temporal in `Canonical MVPA`) exceeds `+0.0059` in magnitude, it clips on the negative side! Should be `max(abs(x) for x in all_drops)`! Second, look at the F6B caption (line 82): `± 0.0059` and `55%` are BOTH hardcoded literals instead of macros!*

**MENTOR:** **5. Critical Interrogation.** Two quick audit catches on F6B:
1. On line 1198 of `05_make_funnel_figures.py`, you wrote `vmax_true = float(max(all_drops)) * 1.02` without `abs()`. Look at the left temporal edge of `Canonical MVPA`—it's saturated dark blue! Using `max(abs(v) for v in all_drops) * 1.02` guarantees *both* positive and negative extrema are strictly unclipped!
2. In `06_build_figure_and_table_storyboard.py` line 82, both `± 0.0059` and `55%` (`(1 - 0.0017/0.0038) * 100 = 55.3%`) are hardcoded directly in the LaTeX caption! Export `\LOCOMaxAbsScale` and `\LOCOEOGRegFpOneRedPct` from `04_build_funnel_macros_and_tables.py` so the zero-hardcode rule is 100% unbroken.

**AUTHOR (STUDENT):** **6. Agreed Changes for F6B.**
1. Change `max(all_drops)` on line 1198 to `max(abs(v) for v in all_drops)` for true symmetric unclipped scaling.
2. Macro-ize `±0.0059` (`\LOCOMaxAbsScale`) and `55%` (`\LOCOEOGRegFpOneRedPct`) in `04_build_funnel_macros_and_tables.py` and wire them into `fig_F6`.

---

### SCENE 3: PANEL F6C — BLOCK-BY-BLOCK MULTI-CONCEPT DIVERGENCE INSIDE UNIVERSAL-BRAIN

**AUTHOR (STUDENT):** **1. Hypothesis and Design.** Panel F6C tracks three distinct neural concepts across `Universal-Brain`'s input stem (`Stem`) and Transformer Blocks `1–12` ($N = 40$, 8-region anatomical probe): (i) `P3` oddball target AUROC, (ii) Fast vs. Slow reaction-time tertile AUROC, and (iii) linear reconstruction $R^2$ of the canonical univariate `Pz` P300 waveform. We hypothesized that deeper transformer blocks actively transform the representation *away* from raw univariate `Pz` amplitude toward integrated decision and motor-readiness features.

**AUTHOR (STUDENT):** **2. Implementation Walkthrough.** Lines 1215–1236 of `05_make_funnel_figures.py` plot `d2["trajectories"]["ub_base"]` on a dual-axis chart with x-ticks `["Stem", "1", ..., "12"]`, left axis `0.58–0.85` (vermilion `P3 AUROC` and purple `RT AUROC`), and right axis `0.00–0.24` (teal dotted `Pz R²`, strictly zero-anchored so the mild attenuation isn't visually exaggerated!).

**AUTHOR (STUDENT):** **3. Output and Verified Stats.** From `funnel_macros.tex` and the rendered PNG:
- `P3 Oddball Target AUROC`: climbs steadily from `0.776` (Stem) → `0.807` (Block 12).
- `Fast vs. Slow RT AUROC`: dips slightly at Block 2 (`~0.659`), then climbs to peak at **`0.699`** in Block 10.
- `Canonical Electrode Pz Waveform R²`: peaks early at **`0.156`** (Block 1), gently attenuates to **`0.108`** (Block 10), and rebounds slightly to **`0.135`** (Block 12)—honestly displayed against a `0.00` baseline.

**AUTHOR (STUDENT):** **4. Caption Summary and Interpretation.** F6C shows the exact internal representation trajectory inside `Universal-Brain`: early blocks preserve univariate `Pz` waveform fidelity (`R² = 0.156`), while deeper blocks (`Blocks 5–12`) abstract away from raw `Pz` (`0.108–0.135`) as they build stronger `P3` (`0.807`) and reaction-time (`0.699`) representations.

**MENTOR:** **5. Critical Interrogation.** Thank you for zero-anchoring the right-hand `Pz R²` axis at `0.00`—that makes the `0.156 → 0.108 → 0.135` dip completely honest rather than melodramatic! One small check: you have `N = 40` participants, yet none of the three curves in F6C carry `± SEM` ribbons (unlike F6D right next to it). If per-subject values are stored in `pillar2_residual_stream_platonic.json`, adding light `± SEM` shading (or noting in the caption that trajectories show $N = 40$ group means from Pillar 2) keeps visual consistency with F6D!

**AUTHOR (STUDENT):** **6. Agreed Changes for F6C.**
1. Add light `± SEM` ribbons to F6C if per-subject trajectories are present in `pillar2_residual_stream_platonic.json`; otherwise explicitly state "group-mean trajectories across $N = 40$ participants" in the F6C caption.

---

### SCENE 4: PANEL F6D — SWAP-CONTROLLED CAUSAL CIRCUIT DISSOCIATION ACROSS BLOCKS 1–12

**AUTHOR (STUDENT):** **1. Hypothesis and Design.** Panel F6D is the causal climax of Stage 4: using **same-class swap-controlled activation patching** across Transformer Blocks `1–12` (1-indexed, aligned directly with Panel F6C!) on $N = 8$ unseen `P3` participants (`160` balanced counterfactual pairs), we test whether cognitive `P300` target discrimination and `VEOG` ocular blink variance route through *dissociable transformer sub-circuits*—specifically per-token Multilayer Perceptrons (`MLP`) versus spatial Self-Attention (`Attn`).

**AUTHOR (STUDENT):** **2. Implementation Walkthrough.** In `02_run_missing_controls_and_inlp.py` lines 424–601, `run_ub_patching_with_uncertainty()` constructs `160` balanced within-subject pairs (`20` pairs/subject across the `8` unseen test subjects: `Target vs. Standard` for `P3`, and top-VEOG vs. bottom-VEOG *within non-targets only* for `VEOG` so target class is held constant!), computes same-class circular-shift controls (`_circ`), and measures net causal recovery `(patch(clean→corrupt) - patch(corrupt_ctrl→corrupt)) / gap * 100%` (Denoise) and noising disruption (Noise) for `blk.attention` and `blk.feed_forward` across Blocks `1–12`, computing between-subject ($N = 8$) SEMs. `05_make_funnel_figures.py` lines 1238–1260 plot the four Denoise curves with `± SEM` ribbons.

**AUTHOR (STUDENT):** **3. Output and Verified Stats.** From `funnel_controls_and_inlp_v2.json` and `funnel_macros.tex`:
- **P300 Oddball — MLP (solid navy):** strong causal recovery across nearly every block, peaking at **`14.4%`** (Block 2, `± 4.27%`), `14.2%` (Block 7, `± 2.32%`), and `13.7%` (Block 1, `± 2.98%`); Noise disruption peaks at **`17.3%`** (Block 5).
- **P300 Oddball — Spatial Self-Attention (dashed sky-blue):** stays flat near zero across all 12 blocks (**`≤ 3.8%`** max at Block 10).
- **VEOG Blink — Spatial Self-Attention (solid crimson):** stays low through Blocks 1–7, then surges sharply at **Transformer Block 11** to **`19.6 ± 2.5%`** net causal recovery (`19.63 ± 2.46%`), dropping back to `-1.6%` at Block 12!
- **VEOG Blink — MLP (dashed orange):** modest distributed contribution (`0.6%` to `7.7%`, peaking at Block 1 `7.71 ± 0.66%`).

**AUTHOR (STUDENT):** **4. Caption Summary and Interpretation.** F6D delivers a clean double dissociation inside `Universal-Brain`: cognitive `P300` evidence propagates predominantly through per-token `MLPs` (up to `14.4%` Denoise / `17.3%` Noise, vs. `≤ 3.8%` Attention), whereas vertical ocular blink variance routes selectively through late **Spatial Self-Attention peaking sharply at Block 11** (`19.6 ± 2.5%`)—biophysically sensible because a blink is a *global spatial dipole* across frontal electrodes that spatial self-attention pools across channels!

*(MENTOR smiles warmly—then taps two subtle points in the F6D caption and JSON.)*

[INNER MONOLOGUE — MENTOR]
*What a gorgeous closing mechanistic plot! Look at two small precision checks: first, the caption quotes `17.3% net noising disruption`, which is NOT plotted on Panel D (Panel D plots Denoise curves only)—so clarify `(not plotted)` or `(noising disruption curve in JSON/supplement)` so readers don't hunt for `17.3%` on the blue curve (which peaks at `14.4%`). Second, notice `VEOG MLP` in `funnel_controls_and_inlp_v2.json` has `denoise = 7.7%` at Block 1 (and `noise = 16.3%` at Block 1)—acknowledging that early-block MLPs carry modest local frontal VEOG amplitude (`≤ 7.7%` denoise) while late spatial self-attention uniquely spikes at Block 11 (`19.6 ± 2.5%`) makes the interpretation even more bulletproof!*

**MENTOR:** **5. Critical Interrogation.** Visually and scientifically, F6D is phenomenal—1-indexed alignment with F6C, between-subject `± SEM` ribbons, same-class swap controls, and a razor-sharp Block 11 `VEOG` attention spike (`19.6 ± 2.5%`). Two tiny precision refinements:
1. Your F6D caption cites `17.3% net noising disruption`, which isn't plotted on Panel D (Panel D plots the four Denoise curves, where `P300 MLP` peaks at `14.4%`). Add `(noising disruption peak 17.3% in Block 5; denoising curves plotted)` so no reviewer stares at the navy peak at `14.4%` wondering where `17.3%` went!
2. Also mention the dashed orange curve (`VEOG MLP`, `≤ 7.7%` denoise) in one clause of the F6D caption—right now the caption mentions P300 MLP, P300 Attention, and VEOG Attention, leaving the fourth plotted curve (`VEOG MLP`) undescribed in prose!

**AUTHOR (STUDENT):** **6. Agreed Changes for F6D.**
1. Clarify in the F6D caption that Panel D plots the four **Denoise** recovery curves (with `P300 MLP` Denoise peaking at `14.4%` in Block 2 and complementary Noise disruption peaking at `17.3%` in Block 5).
2. Explicitly describe the fourth plotted curve (`VEOG MLP`, dashed orange, `≤ 7.7%` across blocks) in the F6D caption so every plotted trace is accounted for.

*(End of Act VII. AUTHOR exhales—only Figure F7 left—and clicks to Page 9 of the storyboard PDF.)*


---

# ACT VIII — FIGURE F7 (PRIMARY AUTHOR CUSTOM COHORT INTEGRATION BLUEPRINT)

**SETTING:** *The left monitor displays `figures/figF7_custom_cohort_integration.png` (four clean orange-dashed wireframe panels stamped `AWAITING PRIMARY AUTHOR RECORDINGS / ZERO SIMULATED OR SYNTHETIC DATA PLOTTED`) and `tex/fig_F7_custom_cohort_integration.tex`. The right monitor shows `03_custom_dataset_pipeline.py` (all 272 lines), `custom_dataset_spec.json`, and `05_make_funnel_figures.py` lines 1269–1327.*

*(AUTHOR shifts slightly in their chair—this is the moment MENTOR promised to audit back in Act I Scene 5.)*

[INNER MONOLOGUE — AUTHOR]
*Okay, here we go. The zero-simulation discipline is 100% real—zero fake data anywhere. I just hope my live-mode scaffolding in `03_custom_dataset_pipeline.py` and `05_make_funnel_figures.py` holds up under their magnifying glass... wait, I already know I left a few `None` stubs in `_run_live_custom_battery()`. Better be upfront when they spot them.*

### SCENE 1: PANEL F7A — GRAND-AVERAGE WAVEFORM AND SCALP TOPOGRAPHY [INTEGRATION SLOT]

**AUTHOR (STUDENT):** **1. Hypothesis and Design.** Panel F7A is the Stage 2A/2B neurophysiology integration slot for our upcoming Primary Author Laboratory Cohort (`data/custom_cohort/`, verified 0% pretraining overlap across all five foundation models). The design guarantees that zero simulated or synthetic waveforms are ever substituted while awaiting primary recordings; once recordings are dropped in, F7A is designed to render the canonical grand-average ERP waveform and 2D scalp topography.

**AUTHOR (STUDENT):** **2. Implementation Walkthrough.** `03_custom_dataset_pipeline.py` reads `custom_dataset_spec.json` (`canonical_erp_channel = "Pz"`, `canonical_erp_window_s = [0.30, 0.60]`, `epoch_window_s = [-0.2, 0.8]`), discovers recordings in `data/custom_cohort/`, writes `status = "pending_data"` to `custom_cohort_results.json` when empty, or executes `_run_live_custom_battery()` (lines 189–215) to compute `erp_diff_uv_mean`, `erp_diff_uv_sem`, and `erp_p`. `05_make_funnel_figures.py` lines 1269–1326 draw the orange-dashed `pending_data` wireframe (`xlim = -200..800 ms, ylim = -8..12 μV`) when pending.

**AUTHOR (STUDENT):** **3. Output and Verified Stats.** Verified from `results/custom_cohort_results.json`: `status = "pending_data"`, `simulated_data_used = false`, `n_subjects = null`, `n_trials = null`, `n_channels = null`, `verified_zero_pretraining_overlap = true`. In `funnel_macros.tex`, `\CustomCohortNSubs` and `\CustomCohortNTrials` both expand to `\CustomPendingBadge` (`[PendingData]`).

**AUTHOR (STUDENT):** **4. Caption Summary and Interpretation.** The F7 caption explicitly enforces our zero-fabrication policy and specifies that dropping participant recordings into `data/custom_cohort/` and running `./funnel_revamp/run_all.sh` automatically populates Panel A with grand-average waveforms and 2D scalp topographies.

*(MENTOR scrolls slowly down `03_custom_dataset_pipeline.py` lines 189–254 and `05_make_funnel_figures.py` lines 1300–1325, red pen tapping rhythmically.)*

[INNER MONOLOGUE — MENTOR]
*Aha! I KNEW we needed to check `03_custom_dataset_pipeline.py` and the `else:` branch of `make_figF7`! Look at `03_custom_dataset_pipeline.py` lines 189–245: it never saves the waveform array or scalp topography to disk! It uses `recs[0].ch_names.index(ch_t)` for EVERY subject without re-referencing or railed-channel guarding! AND in `05_make_funnel_figures.py` lines 1300–1325, the `else:` (live) branch doesn't plot ANYTHING in Panel A!*

**MENTOR:** **5. Critical Interrogation.** I love the zero-simulation ethics—never fabricating a placeholder curve is 100% the right standard. *However*, your caption promises that dropping recordings into `data/custom_cohort/` and running `./funnel_revamp/run_all.sh` **"automatically populates (A) canonical grand-average event-related waveforms and two-dimensional scalp topographies."** Look at your code:
1. In `03_custom_dataset_pipeline.py` lines 189–245, `_run_live_custom_battery()` computes `diff_arr`, takes the scalar `sub_amp.mean()`, and **throws away the waveform time-series and 30-channel topography**—nothing is saved to an `.npz` for plotting!
2. Line 191 indexes `ch_i = recs[0].ch_names.index(ch_t)` once and applies that integer index to *every* subject `r in recs` without checking channel ordering, without applying `_interpolate_railed_channels()`, and without re-referencing (`reference_scheme` in `custom_dataset_spec.json` is never even read!).
3. In `05_make_funnel_figures.py` lines 1300–1325, when `cust["status"] != "pending_data"`, `axes[0, 0]` (Panel A) is left **completely blank**!

**AUTHOR (STUDENT):** *(exhales, nodding with total honesty)* Guilty as charged—I built the `pending_data` contract and scalar live summary first, and left Panel A's live waveform/topomap persistence and rendering unfinished. I'll save `custom_cohort_signals.npz` (grand-average Target/Standard/Diff ± SEM + 2D scalp topography) with per-subject channel lookup, railed-channel interpolation, and explicit referencing, and wire Panel A's `else:` branch to plot it!

**MENTOR:** **6. Agreed Changes for F7A.**
1. In `03_custom_dataset_pipeline.py`, apply railed-channel interpolation, configurable referencing (`spec["reference_scheme"]`), and per-subject channel lookup, and save grand-average waveforms + scalp topography to `results/custom_cohort_signals.npz`.
2. Implement full live plotting in Panel F7A's `else:` branch in `05_make_funnel_figures.py` so dropping real recordings genuinely auto-populates Panel A.

---

### SCENE 2: PANEL F7B — PARTICIPANT-LEVEL CLASSICAL VERSUS FOUNDATION SLOPEGRAPHS [INTEGRATION SLOT]

**AUTHOR (STUDENT):** **1. Hypothesis and Design.** Panel F7B is the Stage 1A decoding integration slot for our custom cohort: paired participant-level slopegraphs comparing `Recentered xDAWN Riemannian` and `Matched Linear and Spectral Power` against frozen `Universal-Brain` and all four comparator foundation models (`REVE-Large`, `LUNA-Huge`, `CBraMod`, `LaBraM`) in both within- and cross-participant regimes.

**AUTHOR (STUDENT):** **2. Implementation Walkthrough.** In `03_custom_dataset_pipeline.py`, `_discover_custom_recordings()` (lines 52–120) loads either `.npz` files (`d["raw_volts"]`, `event_times_s`, `labels`, `ch_names`, `sfreq`) or standard raw EEG formats (`.set`, `.fif`, `.vhdr`, `.edf`, `.bdf`) using `cls_map = spec.get("event_code_to_binary", {})`, then `_run_live_custom_battery()` (lines 173–185) evaluates `Matched Linear+PSD`, `Recentered xDAWN`, and all 5 frozen FMs. In `05_make_funnel_figures.py`, pending mode draws the wireframe (`xlim = 0..3, ylim = 0.45..1.0`), and live mode (lines 1303–1318) draws a 7-bar cross-participant chart.

**AUTHOR (STUDENT):** **3. Output and Verified Stats.** Currently `pending_data`: all 10 Stage 1 custom macros (`\CustomRecXDAWNWithin` through `\CustomLaBraMCross`) expand to `\CustomPendingBadge` (`[PendingData]`).

**AUTHOR (STUDENT):** **4. Caption Summary and Interpretation.** F7B ensures our zero-overlap laboratory cohort is evaluated with the exact same Stage 1A protocol as ERP CORE, seamlessly filling both Table T2's rightmost column and Figure F7B.

*(MENTOR points straight at `custom_dataset_spec.json` and `03_custom_dataset_pipeline.py` lines 64 and 95.)*

[INNER MONOLOGUE — MENTOR]
*OH!! WHAT A MASSIVE BUG CATCH IN `03_custom_dataset_pipeline.py`! Look at line 95: `cls_map = spec.get("event_code_to_binary", {})`. Now look at `custom_dataset_spec.json`—there is NO `"event_code_to_binary"` key anywhere in `custom_dataset_spec.json`! If the student drops 40 real `.set` or `.vhdr` files into `data/custom_cohort/` tomorrow, `cls_map` will be `{}`, `ev_labels` will be `[]`, `_discover_custom_recordings()` will silently return `[]`, and the entire pipeline will stay stuck in `pending_data`!*

**MENTOR:** **5. Critical Interrogation.** STOP AND LOOK AT LINE 95 OF `03_custom_dataset_pipeline.py`!
1. Line 95 reads `cls_map = spec.get("event_code_to_binary", {})`, and line 104 checks `if cls_map and name in cls_map:`. Now look at `custom_dataset_spec.json`—**there is NO `"event_code_to_binary"` key in `custom_dataset_spec.json`!** If you drop real `.set`, `.fif`, `.vhdr`, `.edf`, or `.bdf` recordings into `data/custom_cohort/` tomorrow, `cls_map` will evaluate to `{}` and `_discover_custom_recordings()` will **silently skip every single file** and emit `pending_data`!
2. Look at line 64 for `.npz` files: the docstring (line 11) says `.npz with X, y, ch_names, sfreq`, comment line 58 says `X_volts or raw_volts`, yet line 64 hard-reads `d["raw_volts"]` only!
3. Look at the wireframe Panel F7B on screen: its x-axis ticks are generic floats `0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0`! And in the live `else:` branch (lines 1303–1318), it plots a bare 7-bar cross-participant chart—NOT the "within-participant and cross-participant paired trajectories" promised by the title and caption—because `per_subject_auroc` wasn't saved to `custom_cohort_results.json`!

**AUTHOR (STUDENT):** *(jaw literally drops, staring at `custom_dataset_spec.json`)* Oh my gosh—you just saved me a two-hour debugging headache on data-arrival day! Adding `"event_code_to_binary": {}` with an explicit loud `ValueError` if raw files exist when `event_code_to_binary` is unconfigured, supporting `raw_volts`/`X_volts`, saving `per_subject_auroc` for slopegraphs, and replacing `0.0..3.0` on the wireframe x-axis with clean categorical regime ticks (`Within: Classical vs. UB`, `Cross: Classical vs. UB`) fixes every single one of those!

**MENTOR:** **6. Agreed Changes for F7B.**
1. Add `"event_code_to_binary"` to `custom_dataset_spec.json` and raise an explicit error (never silently fall back to `pending_data`!) if raw EEG files exist in `data/custom_cohort/` without an event mapping.
2. Harmonize `.npz` key handling (`raw_volts` / `X_volts`) with the docstring in `03_custom_dataset_pipeline.py`.
3. Save `per_subject_auroc` in `custom_cohort_results.json`, wire live Panel F7B to call `_draw_slope_pair()`, and replace numeric `0.0..3.0` ticks on the pending wireframe with clean categorical labels.

---

### SCENE 3: PANEL F7C — SYMMETRIC OCULAR REGRESSION AND SURFACE LAPLACIAN AUDIT [INTEGRATION SLOT]

**AUTHOR (STUDENT):** **1. Hypothesis and Design.** Panel F7C is the Stage 2B spatial-confound integration slot: verifying symmetrically on the custom cohort whether EOG regression or Surface Laplacian `CSD` alters decoding in `Universal-Brain` and `Recentered xDAWN`.

**AUTHOR (STUDENT):** **2. Implementation Walkthrough.** `03_custom_dataset_pipeline.py` defines `stage2_neurophysiology_and_cleaning` keys `csd_or_eog_cleaned_ub_cross` and `csd_or_eog_cleaned_xdawn_cross` (lines 153–154 and 246–247), while `05_make_funnel_figures.py` renders the pending wireframe (`xlim = 0..3, ylim = 0.45..1.0`).

**AUTHOR (STUDENT):** **3. Output and Verified Stats.** Both keys are `null` in `results/custom_cohort_results.json` (`status = "pending_data"`).

**AUTHOR (STUDENT):** **4. Caption Summary and Interpretation.** F7C guarantees that our primary cohort undergoes the exact same ocular/CSD shortcut audit as ERP CORE and PhysioNet before any decoding claim is made.

**MENTOR:** **5. Critical Interrogation.** Same two structural gaps here, right on lines 246–247 of `03_custom_dataset_pipeline.py` and lines 1319–1325 of `05_make_funnel_figures.py`: even in `_run_live_custom_battery()`, `csd_or_eog_cleaned_ub_cross` and `csd_or_eog_cleaned_xdawn_cross` are hardcoded to `None` (neither EOG regression nor CSD is actually executed yet!), Panel C's live branch is blank, and the pending wireframe shows numeric `0.0..3.0` x-ticks! Wire the actual passband-matched EOG regression (when `eog_channels` are present) or `mne.preprocessing.compute_current_source_density` fallback into `_run_live_custom_battery()` so Table T5 Row 8 and the F7C caption are 100% truthful!

**AUTHOR (STUDENT):** **6. Agreed Changes for F7C.**
1. Implement real passband-matched EOG regression / Surface Laplacian `CSD` evaluation inside `_run_live_custom_battery()` (`03_custom_dataset_pipeline.py` lines 246–247) so those fields populate with real numbers (and per-subject maps) when data arrive.
2. Implement live slopegraph rendering in Panel F7C's `else:` branch and replace `0.0..3.0` ticks on the pending wireframe with categorical `Uncleaned` / `EOG-Regressed / CSD` ticks.

---

### SCENE 4: PANEL F7D — CALIBRATION SAMPLE EFFICIENCY AND SPLIT-HALF RELIABILITY [INTEGRATION SLOT]

**AUTHOR (STUDENT):** **1. Hypothesis and Design.** Panel F7D is the Stage 1A/2A/3 integration slot: measuring within-participant calibration sample efficiency (`10–160` trials), Spearman–Brown split-half reliability ($r_{\mathrm{SB}}$), and mechanistic random-init / phase-scrambled controls on the custom cohort.

**AUTHOR (STUDENT):** **2. Implementation Walkthrough.** `03_custom_dataset_pipeline.py` runs `ub_base_rand` (line 186, `random_seed=12345`), defines `split_half_rsb_ub_cross` (line 248) and `ub_phase_scrambled_cross` (line 252), and `05_make_funnel_figures.py` renders the pending wireframe (`xlim = 10..160, ylim = 0.45..1.0`).

**AUTHOR (STUDENT):** **3. Output and Verified Stats.** All Stage 2/3 custom metrics are `null` in `results/custom_cohort_results.json` (`status = "pending_data"`).

**AUTHOR (STUDENT):** **4. Caption Summary and Interpretation.** F7D closes the custom-cohort blueprint by ensuring sample efficiency, psychometric reliability, and mechanistic controls are automatically verified on the zero-overlap laboratory cohort.

**MENTOR:** **5. Critical Interrogation.** Final audit check on `03_custom_dataset_pipeline.py` lines 186 and 248–252:
1. Table T5 Row 8 and the docstring (line 20) promise **"3-seed norm-checked rand-init and Per-Trial Fourier Phase-Scrambled surrogate controls,"** yet line 186 only runs **1 seed** (`12345`) without checking norms, and line 252 hardcodes `ub_phase_scrambled_cross = None`!
2. Line 248 hardcodes `split_half_rsb_ub_cross = None`, calibration curves (`10..160` trials) aren't computed yet, and Panel F7D's live branch in `05_make_funnel_figures.py` is blank!
Wire 3 seeds (`12345, 12346, 12347`), import `_phase_scramble_recs` from `02`, compute split-half $r_{\mathrm{SB}}$ + within-$K$ crossover curves, and plot them in Panel F7D's live branch!

**AUTHOR (STUDENT):** **6. Agreed Changes for F7D.**
1. Upgrade `03_custom_dataset_pipeline.py` `_run_live_custom_battery()` to run all 3 random-init seeds (`12345, 12346, 12347`) with norm checks, per-trial Fourier phase scrambling, Spearman–Brown split-half reliability ($r_{\mathrm{SB}}$), and calibration crossover curves (`K = 10..160`).
2. Implement live rendering in Panel F7D's `else:` branch in `05_make_funnel_figures.py`.

---

# ACT IX — CLOSING SCENE & CONSOLIDATED AGREED ACTION LEDGER

**SETTING:** *6:25 PM. Outside, the campus lights have flickered on. Both coffee mugs are empty. MENTOR's legal pad has three neat pages of red-ink notes; AUTHOR's VS Code terminal has a fresh scratch checklist open. The mood in the room has shifted from nervous tension to focused, quiet pride.*

*(MENTOR takes off their reading glasses, folds them onto the legal pad, and leans back.)*

**MENTOR:** Take a breath. You know what just happened? We audited **five tables** and **twenty-eight individual figure panels** straight through—code, JSONs, macros, captions, and rendered pixels—and the *scientific backbone* of this paper didn't crack once. Not once! Your `P3` vs. `MMN` double dissociation, your `N=40` railed-guarded neurophysiology, your `20/20` `LUNA-Huge` CSD collapse, your negative frozen pretraining lift on `CBraMod` and `LaBraM`, your covariance-whitened `LEACE` vs. Euclidean `Std. INLP` width law, and your Block 11 `VEOG` self-attention vs. `P300` MLP causal dissociation—every single one of those findings is rock-solid.

**AUTHOR (STUDENT):** *(smiling, visibly relieved)* And every catch you made—the `F2B` cross-regime connecting lines over `None`, the `F2C` duplicated classical bar and shifted cosine-taper diamond, the `F2D` dead `0.638`, the `F5A` CBraMod normalization label, the `F5C` 8-region vs. 30-sensor probe disclosure, the `F6A` `TwoSlopeNorm(vcenter=0.50)` and `aspect="equal"`, the `F6B` `abs()` scale and hardcoded `55%`, and the `03_custom_dataset_pipeline.py` missing `"event_code_to_binary"` key—those are *all* surgical, fixable-in-an-afternoon upgrades that will make this pipeline genuinely bulletproof.

[INNER MONOLOGUE — MENTOR]
*This is how good science gets built. Not by hiding imperfections, and not by tearing someone down—by sitting side by side, checking every line of code against every pixel on screen, and leaving zero soft spots for the world to poke at.*

[INNER MONOLOGUE — AUTHOR]
*Every single one of those catches would have stung coming from Reviewer 2. Coming from here, it just feels like sharpening a blade before stepping into the ring.*

**MENTOR:** Let's lock the **Consolidated Agreed Action Ledger** right now before we head out, so tomorrow morning you can knock out every item cleanly and re-run `./funnel_revamp/run_all.sh`.

---

## CONSOLIDATED AGREED ACTION LEDGER (INDEXED BY TABLE & PANEL ID)

| ID | Target File(s) | Exact Issue Caught During Audit | Concrete Agreed Improvement |
| :--- | :--- | :--- | :--- |
| **T1** | `04_build_funnel_macros_and_tables.py` (`tab_T1`) | Missing footnote defining `Yes*` on `REVE-Large`/`LaBraM`; `BNCI2014_009` counts (`N=10, 17,280`) hardcoded; native `fs` omitted (making `LUNA` `156 ms, T=7` arithmetic implicit). | Add `\footnotesize $^*$...` footnote below `\bottomrule`; macro-ize `BNCI` $N$ & trials; add native sampling rate (`200`/`256 Hz`) to Column 6. |
| **T2** | `04_build_funnel_macros_and_tables.py` (`tab_T2`) | Spurious `--` in `g.USBamp` column for `LUNA-Huge`, `Recentered xDAWN`, and `EEGNet` despite data existing in JSON & Fig F2B; `ERN` has $N=39$ within-subject, not 40. | Export missing `g.USBamp` macros to match F2B 1-to-1; clarify in caption that Within uses full valid cohort ($N=40$, `ERN` $N=39$) while Cross uses $N=8$ holdout on `N170`–`N400`. |
| **T3** | `04_build_funnel_macros_and_tables.py` (`tab_T3`) | `Cross REVE-Large` Power (`98% / 100%`) ties bolded `Cross UB` but wasn't bolded; `Target RT ρ` sign convention unstated; `Recentered xDAWN` absent without scope note. | Bold `Cross REVE-Large` power tie; state positive $\rho$ = higher decoder target score on slower-RT trials; note 11-estimator psychometric scope in caption. |
| **T4** | `04_build_funnel_macros_and_tables.py` (`tab_T4`), `02_run_missing_controls_and_inlp.py` | `96.1%` register attention-sink mass hardcoded; "norm-verified" implies 1:1 norm matching despite `CBraMod` (`0.13` vs `8.89` stem) & `LaBraM` (`54.1` vs `14.1` final, $\sqrt{200}$ LayerNorm) differing in scale; `--` cells in `LUNA`/`LaBraM` unscoped. | Macro-ize `96.1%` from `pillar3`; reword to "norm-audited (verified non-degenerate finite activation norms)" and document $\sqrt{200}=14.14$ LayerNorm scale; scope white-box encoder subset in caption. |
| **T5** | `04_build_funnel_macros_and_tables.py` (`tab_T5`) | Hardcoded timings (`87 s`, `75–336 s`, `10–25 min`); hardware device unspecified; Row 8 overstates current live `03_custom_dataset_pipeline.py` scope. | Macro-ize remaining compute timings; specify exact CPU/GPU hardware in caption; align Row 8 with upgraded `03_custom_dataset_pipeline.py`. |
| **F1A** | `05_make_funnel_figures.py`, `06_...` (`fig_F1`) | Legend says `EEGNet` instead of `EEGNet (Matched 0.1–75 Hz)`; lone group mean ± SEM hexagon on `N2pc Cross` lacks caption note explaining absence of per-subject dots. | Clarify `EEGNet (Matched)` and group mean ± SEM display in F1A legend/caption. |
| **F1B** | `05_make_funnel_figures.py`, `06_...` (`fig_F1`) | `lower right` legend overlaps orange dotted `Primary Author Cohort` placeholder line; caption quotes 5 FMs while plot shows 2 FMs; live custom branch omits `REVE-Large` and SEMs. | Move legend to empty `upper left`; note 5 representative leaders plotted (all 12 in Table T2); add `REVE-Large` + SEMs to live custom branch. |
| **F1C** | `06_build_figure_and_table_storyboard.py` (`fig_F1`) | Uses `Matched xDAWN` while F1A/F1D use `Recentered xDAWN` without explaining why. | Add brief parenthetical in F1C caption explaining within-participant covariance requires no cross-subject recentering. |
| **F1D** | `06_build_figure_and_table_storyboard.py` (`fig_F1`) | Low-$N_{\mathrm{train}}$ subsampling draw count per fold unstated in caption. | Add exact number of random source-participant draws per fold to F1D caption. |
| **F2A** | `05_make_funnel_figures.py` | Scalp map labels (`Fp1`/`Fp2`, `C5`/`C3`, `PO3`/`PO4`, `P9`/`P10`) slightly crowd markers and head outline. | Add per-channel radial label nudges in `ax_map` (lines 401–404) for zero label crowding. |
| **F2B** | `05_make_funnel_figures.py`, `06_...` (`fig_F2`) | Plotting skips `None` and draws straight diagonal lines (`EEGNet`, `REVE-Large`) across missing regimes AND across the `Zero-Shot | In-Domain` divider (`x = 2.5`). | Split `bnci_series` into disconnected Zero-Shot (`0..2`) and In-Domain (`3..5`) segments; never connect across `None` or `x = 2.5`; explain missing `0.5 s` points in caption. |
| **F2C** | `05_make_funnel_figures.py` | Classical `[0, 350] ms` bars duplicated identically into `[-150, +350] ms` column; `0–350 ms` cosine-taper diamond (`0.679`) placed on column 1 instead of column 0; missing `± SEM` error bars. | Move `0–350 ms` cosine-taper diamond to column 0 (directly contrasting `0.520 → 0.679`); label classical `[0, 350]`/`[0, 400] ms` windows honestly; add `± SEM` error bars. |
| **F2D** | `05_make_funnel_figures.py` | Dead hardcoded `0.638` on line 569; continuous lines connect `P3` (`x=0`) across tasks to `N2pc` (`x=1`); missing `± SEM` error bars. | Delete dead `0.638`; add vertical dashed divider disconnecting `P3` from `N2pc` (keeping `N2pc Raw → Cleaned` connected); add `± SEM` error bars. |
| **F3A** | `05_make_funnel_figures.py`, `01_compute_neuro_signals.py` | `MMN FCz` `upper right` legend overlaps waveform at `550–800 ms`; line 228 uses `grand_diff * win_p3` instead of defensive `np.where`. | Move `MMN` legend to empty `lower right`; switch line 228 to `np.where(win_p3, grand_diff, -1e9)`. |
| **F3B** | `06_build_figure_and_table_storyboard.py` (`fig_F3`) | Caption omits the exact time-integration windows (`250–650 ms` for `2–7 Hz`, `350–750 ms` for `8–25 Hz`). | Add both exact time windows to F3B caption. |
| **F3C** | `06_...` (`fig_F3`), `01_compute_neuro_signals.py` | Caption omits exact time windows; line 211 assumes `len(idx_t) <= len(idx_s)` implicitly. | Add exact time windows to F3C caption; guard line 211 symmetrically if `len(idx_t) > len(idx_s)`. |
| **F3D** | `05_make_funnel_figures.py`, `06_...` (`fig_F3`) | Raw ASCII `r_SB` in legend (line 720); `±0.007` visual jitter on overlapping open markers undisclosed in caption. | Format `$r_{\mathrm{SB}}$` in math mode; disclose `±0.007` horizontal visual offset in F3D caption. |
| **F4A** | `05_make_funnel_figures.py`, `06_...` (`fig_F4`) | `magma` colormap turns clean posterior scalp pitch-black, hiding black electrode dots; caption mentions only `sub-039 Oz` when 4 channels were interpolated. | Switch Blink topomaps to light-background sequential colormap (`YlOrRd`); report all 4 interpolated channels (`sub-009 PO8`, `sub-030 Fp1`, `sub-035 PO3`, `sub-039 Oz`) in caption. |
| **F4B** | `06_build_figure_and_table_storyboard.py` (`fig_F4`) | Dashed red `0.682` `N2pc` pure-HEOG line sits near post-regression EEG scores and could be misread as post-regression residual leakage. | Explicitly clarify in F4B caption that `0.682` is the *uncleaned* pure-HEOG shortcut ceiling. |
| **F4C** | `06_build_figure_and_table_storyboard.py` (`fig_F4`) | Post-cue `0.0–0.2 s` baseline for raw `0.3–4 Hz` and bilateral `F7 − F8` (`23.47 μV` vs `±13 μV` colorbar) unstated in caption. | Document `0.5–3.5 s` imagery window (`0.0–0.2 s` cue-onset baseline) and clarify bilateral `F7 − F8` sum across the `±13 μV` dipole. |
| **F4D** | `06_build_figure_and_table_storyboard.py` (`fig_F4`) | Exclusion of `REVE-Large` and `LaBraM` from F4D unexplained in caption. | Note in F4D caption that F4D focuses on overlap-free/holdout-stratified pipelines (excluding unstratified-overlap `REVE-Large` & `LaBraM`). |
| **F5A** | `05_make_funnel_figures.py`, `06_...` (`fig_F5`) | `CBraMod` is self-median normalized while `UB`/`REVE` are divided by random-init spectra, yet all share the `Randomly Initialized Baseline = 1.0` reference line. | Explicitly label `CBraMod Fourier Stem (1–75 Hz, Median-Normalized)` in legend and caption. |
| **F5B** | `05_make_funnel_figures.py`, `06_...` (`fig_F5`) | Legend says "Norm-Verified" (align with T4); `LaBraM` low absolute phase-scrambled score (`0.541`) benefits from baseline-ratio context. | Update legend/caption to "Norm-Audited (3 Seeds)"; add one-clause context on `LaBraM`'s lower intact baseline (`0.648`). |
| **F5C** | `05_make_funnel_figures.py`, `06_...` (`fig_F5`) | Overlays 30-sensor `CBraMod Fine-Tuned` (`0.781`) onto an 8-region anatomical probe y-axis (`0.721`) without disclosing the 8-region vs. 30-sensor distinction. | Label legend/caption as `CBraMod Fine-Tuned (30-Sensor End-to-End LP-FT)` and note `0.730 → 0.781` 30-sensor vs. `0.721` 8-region probe reference. |
| **F5D** | `06_build_figure_and_table_storyboard.py` (`fig_F5`) | Slight non-monotonic uptick of `UB` dotted source guardedness (`+0.670 → +0.688`, `r=16 → 32`) under Euclidean `Std. INLP` unexplained. | Add one sentence explaining post-projection feature re-standardization interacting with fixed Ridge `alpha = 5000.0` under Euclidean `INLP` (contrasting with exact Mahalanobis `LEACE`). |
| **F6A** | `05_make_funnel_figures.py` | TGM `RdBu_r` (`0.45..0.72`) puts white at `0.585` instead of chance `0.50`; `aspect="auto"` stretches square TGM into a narrow rectangle. | Apply `TwoSlopeNorm(vmin=0.45, vcenter=0.50, vmax=0.72)` and `aspect="equal"` on `ax_a.imshow` (line 1144). |
| **F6B** | `05_make_funnel_figures.py`, `04_...`, `06_...` (`fig_F6`) | `vmax_true` uses `max(all_drops)` without `abs()`, risking negative clipping on `Canonical MVPA` left temporal; `±0.0059` and `55%` hardcoded in caption. | Use `max(abs(v) for v in all_drops) * 1.02`; macro-ize `\LOCOMaxAbsScale` and `\LOCOEOGRegFpOneRedPct`. |
| **F6C** | `05_make_funnel_figures.py`, `06_...` (`fig_F6`) | Curves omit `± SEM` shading across $N=40$ (unlike F6D). | Add `± SEM` ribbons if per-subject trajectories exist in `pillar2`, or explicitly label as $N=40$ group-mean trajectories in caption. |
| **F6D** | `06_build_figure_and_table_storyboard.py` (`fig_F6`) | Caption quotes `17.3%` Noise peak (not plotted on Panel D) and omits prose description of the fourth plotted curve (`VEOG MLP`, dashed orange, `≤ 7.7%`). | Clarify Panel D plots the four Denoise curves (with complementary Block-5 Noise peak `17.3%`); explicitly describe `VEOG MLP` (`≤ 7.7%`) in caption. |
| **F7A** | `03_custom_dataset_pipeline.py`, `05_make_funnel_figures.py` | Live mode drops waveform/topomap arrays, omits railed-channel guard & referencing, uses `recs[0]` channel index for all subjects, and leaves Panel A blank. | Save `custom_cohort_signals.npz` with railed-channel guard, configurable referencing, and per-subject channel lookup; implement live Panel A plotting. |
| **F7B** | `custom_dataset_spec.json`, `03_custom_dataset_pipeline.py`, `05_make_funnel_figures.py` | Missing `"event_code_to_binary"` key in spec causes silent fallback to `pending_data` for all raw files; `.npz` key mismatch (`raw_volts` vs docstring); live mode plots bars instead of slopegraphs; wireframe has numeric `0..3` ticks. | Add `"event_code_to_binary"` + loud error if unconfigured; harmonize `.npz` keys; save `per_subject_auroc` and plot live slopegraphs; replace wireframe `0..3` ticks with categorical labels. |
| **F7C** | `03_custom_dataset_pipeline.py`, `05_make_funnel_figures.py` | `csd_or_eog_cleaned_*` hardcoded to `None` even in live mode; live Panel C blank; wireframe has numeric `0..3` ticks. | Implement live passband-matched EOG regression / `CSD` evaluation in `03`; wire live Panel C slopegraphs; fix wireframe x-ticks. |
| **F7D** | `03_custom_dataset_pipeline.py`, `05_make_funnel_figures.py` | Live mode runs only 1 random seed (no norm audit), hardcodes `split_half_rsb_ub_cross` and `ub_phase_scrambled_cross` to `None`, omits calibration crossover curves, and leaves live Panel D blank. | Wire 3-seed norm-audited random init, Fourier phase scrambling, split-half $r_{\mathrm{SB}}$, and within-$K$ crossover curves into `03` and live Panel D rendering. |

---

*(LIGHTS FADE on the two glowing monitors as AUTHOR saves the checklist and MENTOR caps the red Pentel pen.)*

**END OF SCRIPT.**
