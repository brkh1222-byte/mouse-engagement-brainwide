# Pre-registration: brain-wide pre-stimulus signatures of latent engagement states

**Project:** Where in the brain is "zoning out"? Pre-stimulus signatures of GLM-HMM engagement states in the IBL Brain-Wide Map, with replication in Steinmetz et al. (2019)
**Authors:** [AUTHORS — TBD]
**Repository:** github.com/brkh1222-byte/mouse-engagement-brainwide (this file's commit hash and timestamp serve as the registration record)
**Status:** registered by the first git commit that contains this file (approved by the researcher on 2 December 2026). It is not edited after that commit; changes go in dated amendments at the end.
**Code version frozen with this file:** `src/` at the same commit (decoder `src/decode.py`, null `src/decode.py` + `src/nulls.py`, covariates `src/covariates.py`, features `src/spikes.py`, constants `src/config.py`).

---

## 1. Question

After accounting for the block prior, movement and time in session, which brain regions' **pre-stimulus** population activity distinguishes trials in which a mouse is in an **engaged** latent state from trials in which it is **disengaged**? Here states are inferred from choices alone with a GLM-HMM (Ashwood et al., 2022). Does the resulting region map agree with an independent dataset recorded in a different lab (Steinmetz et al., 2019)?

## 2. Hypotheses

All three are confirmatory. The primary analysis for each is stated in §8.

- **H1 (decodability).** In at least one Beryl region, engagement state can be decoded from pre-stimulus activity above the session-permutation null **after the covariates in §6 are regressed out** (Model B). Test: region-level Fisher-combined p, Benjamini–Hochberg FDR q < 0.05 across regions.
- **H2 (anatomical pattern; directional).** Model B decodability is higher in a pre-listed midbrain/arousal + frontal/motor group than in a pre-listed primary sensory group:
  - Group H: MRN, SCm, PAG, MOs, ACAd
  - Group S (sensory cortex): every Beryl region whose acronym starts with VIS (except VISa, which is posterior parietal association cortex, and VISC, which is visceral cortex), AUD or SSp-, plus SSs.
  - Group S was widened from primary areas only (VISp, AUDp, SSp-*) after the unit metadata showed that the primary areas alone give 18 region × session units. No neural activity was used for this choice.

  Test: one-sided mixed-model contrast (§8.3), p < 0.05.
- **H3 (cross-lab replication).** Across Beryl regions present in both datasets, the IBL region effect sizes correlate positively with the Steinmetz effect sizes. Test: Spearman ρ, one-sided region-label permutation p < 0.05.

Exploratory, with no confirmatory claims:
- E1: compare with the block-prior map (Findling et al., 2025).
- E2: decoder output aligned to state switches (abrupt vs. gradual change).
- E3: Model A (no covariate removal) versus Model B: how much of each region's effect remains after controls.

## 3. Data

| Dataset | Access | Content used |
|---|---|---|
| IBL Brain-Wide Map (2024_Q2 / 2026_Q2 aggregate release; CC BY 4.0) | public AWS bucket `ibl-brain-wide-map-public`; OpenAlyx (ONE-api) | 459 sessions, 139 mice, 12 labs, 295,920 trials. Per-mouse full training histories (`_ibl_subjectTrials.table`) for the GLM-HMM. Spike sorting, wheel, left-camera motion energy |
| Steinmetz et al. 2019 (CC BY 4.0) | DANDI 000017 (NWB) | 10 mice, 39 sessions, 10,050 trials; behaviour, spikes, wheel, face motion energy |

## 4. Engagement labels (behaviour only; already fitted, see §11)

### 4.1 Model
- A Bernoulli GLM-HMM (Ashwood et al., 2022), fitted by MAP-EM (`src/glmhmm.py`). Priors: Gaussian N(0, 2²) on the weights; Dirichlet(α = 2) on each transition row.
- **Inputs**, design "P":
  - stimulus: signed contrast, right minus left, z-scored over the dataset;
  - previous valid choice;
  - win-stay/lose-switch;
  - block prior: log-odds of a Bayes observer's p(stimulus right), using a constant-hazard (1/60) approximation of the IBL block process; 0 during the first 90 trials; scaled to [−1, 1];
  - bias.
- **Data:** for each BWM mouse, all biasedChoiceWorld and ephysChoiceWorld sessions. BWM recording sessions are taken from the BWM aggregate trials table, so trial indices match the neural data.
- **No-go trials:** masked out of the likelihood, but they still receive state posteriors.

### 4.2 Fitting protocol and number of states
1. Global fit pooled over all mice, for K = 1–5. There are 20 initialisations each (GLM weights plus noise, sticky transitions). Every initialisation runs 100 EM iterations, and the best 3 are run to convergence (relative change in log posterior < 1e-7). Cross-validation folds use 3 initialisations with the same scheme.
2. 5-fold session-level cross-validation. Folds are assigned within each mouse, with a fixed seed.
3. Per-mouse MAP fits initialised from the global fit. For cross-validation, each fold is initialised from that same fold's global fit, so no test data leak in. The fold's global fit is scored on the same held-out sessions.
4. **Parameter family.** Per-mouse fits and global (pooled) parameters are compared on mean held-out log-likelihood across the 114 mice with ≥ 2 sessions. The better family labels the trials. **Result: per-mouse fits** (better at every K; for example 0.4996 against 0.4920 bits per trial at K = 4).
5. **K is chosen by the 1-SE rule** within that family: the smallest K whose mean held-out log-likelihood is within one standard error of the best K, using the paired per-mouse difference. **Result: K = 4** (best mean at K = 5: 0.5000 bits per trial; K = 4: 0.4996; K = 3: 0.4942).

### 4.3 State identity and labels
- **Engaged states:** the global-fit states are sorted by stimulus weight and split at the largest gap in log stimulus weight. The high group is *engaged*; the rest are *disengaged* and pooled. States with a stimulus weight ≤ 0 are always disengaged. Per-mouse states are aligned to the global states (Hungarian matching on weights), so every mouse uses the same state indices.
  - The rule has no free parameter and is used unchanged for Steinmetz and for the K ± 1 checks.
  - **Result at K = 4:** two engaged states (stimulus weights 7.93 and 6.98, biases −1.19 and +0.84) and two disengaged states (stimulus weights 0.83 and 1.16, biases −1.28 and +2.03). Expected dwell times are 26, 29, 11 and 19 trials.
  - This rule was set after seeing behaviour-only fits and before any neural analysis.
- **Labels:** a trial is *engaged* if the smoothed posterior p(engaged) — the summed posterior of the engaged states — is > 0.8, *disengaged* if p(engaged) < 0.2, and *unlabelled* otherwise.
- The label file is frozen and committed with this pre-registration: `results/glmhmm_states.parquet` (BWM trials only), SHA-256 `b1b89377bc2e02e5464cd485a8ef09f242216acd161e01efc8e3ef6c83c37854`.
- **Resulting labels:** 77.8% of BWM trials are engaged, 4.4% disengaged and 17.8% unlabelled. The disengaged fraction is the same in left-likely, right-likely and unbiased blocks (5.5%, 5.2%, 5.4% of labelled trials), so the labels do not track block side.
- **Sanity check, already done:** the Ashwood-style replication (design "A90": first 90 unbiased trials, no prior input) reproduced Ashwood's pattern at K = 3 in the pooled fit: one engaged state (stimulus weight 7.4, bias 0.0) and biased-left and biased-right states (stimulus weights 1.5 and 1.4, biases −1.7 and +2.1), with expected dwell times of 31, 13.5 and 14.5 trials.

## 5. Trials, sessions, regions

- **Trials:** every trial of a BWM session with a finite `stimOn_times`. A trial is excluded if the probe saturated in the window (`saturation_stim_minus04_minus01`; for the secondary window, `saturation_stim_minus06_minus01`). There is **no** reaction-time or bwm_include filter, because disengaged trials are often slow or no-go.
- **Session inclusion (behaviour only; fixed now):**
  - ≥ 400 trials;
  - ≥ 30 engaged and ≥ 30 disengaged labelled usable trials;
  - left-camera motion energy available and passing the check in `src/covariates.video_ok` (lengths match, < 10% missing).

  Behaviour-only result: **137 of 459 sessions (71 mice) pass the label rule.** The limiting factor is disengaged trials: the median included session has 57 disengaged and 390 engaged labelled trials. With thresholds 0.7 or 0.9 the counts would be 160 or 92 sessions; with filtered labels, 84; with a minimum of 20 per class, 180.

  From unit metadata only, the 137 sessions contain 539 region × session units with ≥ 10 good units, covering 107 Beryl regions with ≥ 2 sessions. From dataset metadata only, 128 of the 137 sessions (69 mice) also have `leftCamera.ROIMotionEnergy.npy`. These 128 contain 517 region × session units and 103 regions with ≥ 2 sessions. For H2 they give 54 units in group H (MRN 19, SCm 14, PAG 10, ACAd 6, MOs 5) and 31 in group S (11 regions; the largest are SSp-bfd 7 and VISp 6). The video quality check is applied mechanically during the run, and the final counts will be reported.
- **Region × session unit:** a Beryl region with ≥ 10 good units (IBL `label == 1`) in that session, pooled across probes. Units in void/root are dropped.
- **Region-level tests:** need ≥ 2 included sessions.

## 6. Features and covariates

- **Features:** spike counts per good unit in **[−0.4, −0.1] s** before stimulus onset (primary). This lies inside the IBL's enforced wheel-quiescence period, so it is free of task-evoked activity. The secondary window is [−0.6, −0.1] s (Findling et al., 2025). Counts are transformed as sqrt(count + 3/8).
- **Covariates (Model B), all in the same window:**
  - block prior (as in §4.1);
  - mean |wheel velocity|;
  - mean left-camera whisker-pad ROI motion energy, z-scored within session;
  - trial-index cubic B-spline (4 basis functions);
  - cumulative reward fraction (satiety).

  Robustness only: true block side; lick counts; pupil diameter (on QC-passing sessions).

## 7. Decoder and null

### 7.1 Decoder
- One decoder per region × session (`src/decode.decode_auc`): L2 logistic regression with `class_weight='balanced'`.
- Cross-validation: 5 outer **class-wise contiguous** folds over the labelled trials (`src/decode.make_folds`). The trials of each class are cut, in time order, into 5 consecutive groups; fold *i* is group *i* of the engaged trials together with group *i* of the disengaged trials. 3 inner folds of the same kind choose C from {1e-4, 1e-3, 1e-2, 0.1, 1, 10} by inner ROC-AUC.
- **Why not plain contiguous folds:** disengaged trials pile up late in a session. With 5 plain contiguous folds, 6 of the 137 included sessions have all their disengaged trials in one fold and cannot be decoded, and 33 have a training fold with fewer than 10 disengaged trials. On simulated neural data the class-wise folds kept the false-positive rate at the nominal level and gave about three times the session-level power (`notes/decisions.md` D27). The null in §7.2 is decoded with the same folds, so slow drift shared by neighbouring trials raises real and null AUCs alike.
- Features are z-scored with training-fold statistics.
- **Model B:** before z-scoring, each feature is residualised on the covariates by OLS fitted on the training fold only.
- **Model A:** the same decoder without residualisation.
- **Statistic:** ROC-AUC of the pooled out-of-fold decision values.

### 7.2 Primary null: session permutation
- The session's real neural data are decoded against the engagement label sequences of **200 other included BWM sessions from other mice**. The same pipeline, trials and covariates are used.
- **Alignment:** each donor sequence is resampled to the target session's length by relative position in the session (nearest neighbour), so session start maps to start and end to end.
- **Donors:** sessions whose length is within a factor of 2 of the target's. If fewer than 100 qualify, the length restriction is dropped. Donors are drawn without replacement when possible, with a fixed seed per session.
- p = (1 + #{null ≥ real}) / (1 + number of valid null decodes). Corrected effect = real AUC − median null AUC.
- **Undefined decodes:** if a decode has no AUC (a training fold lacks a class), a null decode is left out of the count, and a real decode gives no p-value and no effect; that region × session unit is dropped. With class-wise folds this cannot happen for a session that passes the inclusion rule, but the rule is stated because usable-trial masks differ between regions.
- **Why this null:** it keeps the real slow structure of engagement sequences. In these data, the disengaged fraction rises from about 3–5% for most of a session to 13% in the last tenth. A naive trial shuffle would destroy this (Harris, 2020), and aligning by trial index would misplace it.

### 7.3 Secondary null: pseudo-sessions
- 100 per session, Model B only (`src/nulls.py`).
- Pseudo stimulus sequences are drawn from the IBL generative process. Choices are simulated from the mouse's own GLM-HMM, and states are then re-inferred from those choices.

## 8. Analysis plan

### 8.1 Region level (H1)
- For each region, Fisher-combine the session p-values (Model B, primary null). Then apply Benjamini–Hochberg across all tested regions at q < 0.05.
- **H1 is supported** if at least one region survives.
- Effect size per region: the median corrected AUC across sessions, with a bootstrap 95% CI over sessions.

### 8.2 Model A versus Model B (E3)
- The same procedure is run for Model A. For regions significant in A, report the fraction of the effect retained in B (median corrected AUC B / A).

### 8.3 H2
- Fit a linear mixed model over region × session rows in Groups H and S: corrected AUC (Model B) ~ group + (1 | mouse) + (1 | session), using statsmodels MixedLM with session as a variance component.
- One-sided test that the group H coefficient > 0, at p < 0.05.
- If the model fails to converge, use a one-sided Welch t-test on the region-level median effects (fallback).

### 8.4 H3 (replication)
- **Steinmetz labels (behaviour only; already fitted, see §11):**
  - A 3-outcome (left / right / no-go) multinomial GLM-HMM (`src/glmhmm_mn.py`), with inputs contrast left, contrast right, previous choice, win-stay/lose-switch and bias. There is no block prior, because that task has no blocks. Priors are as in §4. Each fit uses 20 random initialisations run to convergence (5 per cross-validation fold).
  - One pooled fit over the 10 mice (39 sessions, 10,050 trials). There are no per-mouse fits, because each mouse has only 1–7 sessions.
  - K is chosen by the same session-level 5-fold CV and 1-SE rule across mice. **Result: K = 5** (held-out bits per trial for K = 1–5: 0.370, 0.534, 0.550, 0.567, 0.574).
  - Stimulus sensitivity of a state = (weight of left contrast on left choices) + (weight of right contrast on right choices). Engaged and disengaged states are split by the same largest-gap rule as in §4.3.
  - **Result:** four engaged states (sensitivities 21.5, 11.8, 10.9, 6.9) and one disengaged state (2.9) with a strong no-go bias. Labels: 85.2% engaged, 8.8% disengaged, 6.0% unlabelled. Of the labelled trials that Steinmetz et al. themselves excluded as disengaged, 98.6% fall in the disengaged state, against 4.3% of the trials they kept.
  - The Steinmetz label file is frozen and committed with this pre-registration: `results/steinmetz_states.parquet`, SHA-256 `a033f82a27ad6ef54723467954b7e5254014742b0b82a1fa8ad22ff734f40014`.
- **Steinmetz session inclusion:** ≥ 20 engaged and ≥ 20 disengaged labelled trials. **22 of 39 sessions (9 mice) pass.**
  - The threshold is lower than for IBL (30) because Steinmetz sessions are much shorter (median 252 trials against 601). With 30, only 8 sessions (5 mice) would pass.
  - This was fixed from behaviour alone, before any Steinmetz neural data were read.
- **Steinmetz decoding:** the same window, decoder and Model B as for IBL.
  - Covariates: wheel speed, face motion energy, trial spline and cumulative reward fraction (no prior).
  - Null: session permutation within Steinmetz, using every included session of the other mice once (position-warped, no length restriction). With about 20 donors the session p-values are coarse. H3 does not use them; it uses effect sizes only.
- **Region effects:**
  - Allen areas are mapped to Beryl. Each region's effect is the median corrected AUC (real AUC − median null AUC) over its sessions.
  - H3 test: Spearman ρ between IBL and Steinmetz region effects, over regions with ≥ 2 included sessions in **both** datasets.
  - One-sided p from 10,000 region-label permutations, with a bootstrap 95% CI.
- **Secondary replication analysis (reported, not confirmatory):** the same decoding with Steinmetz-style labels — Go versus Miss on trials with a stimulus, within the trials Steinmetz et al. kept. 26 sessions have ≥ 20 trials of each.
- **If H3 cannot be tested:** if fewer than 8 regions are shared, H3 is declared untestable, not failed.
- **Power note:** with about 20–30 shared regions, ρ ≈ 0.45–0.55 is needed for 80% power. A non-significant H3 will be reported as inconclusive unless the CI excludes moderate positive ρ.

### 8.5 Calibration and power of the H1 test (simulated neural data only)
- **Method** (`scripts/study_power.py`, `scripts/study_null_reps.py`): for each of the 129 included sessions that have a region with ≥ 10 good units, and each of their 539 region × session units, Poisson units with slow drift were simulated (as many as the region really has, capped at 200) and decoded exactly as in §7 against the session's real label sequence and 200 donor sequences. An effect was added as a log-rate change with unit-specific random weights (gains 0, 0.2, 0.3, 0.5). No real neural data were used.
- **Calibration at zero effect** (six realisations of the whole study, 3,234 unit decodes): p ≤ 0.05 in 5.1% of region × session units (95% CI over sessions 4.2–6.0%). Regions with a Fisher p ≤ 0.05: 3.8%. Probability that Benjamini–Hochberg rejects any region when no region has an effect: about 1% (nominal ≤ 5%). The smallest possible p-value, 1/201, occurred in 0.96% of decodes against a nominal 0.50%. Most of this excess comes from the first realisation; the five later ones give 0.74% (95% CI 0.42–1.10%). It does not raise the region-level or study-level error rates above nominal.
- **Power.** The gains correspond to a median decoding AUC of 0.58, 0.63 and 0.72 for a region × session unit (corrected AUC +0.07, +0.13, +0.22). If 10% of regions carry the effect and the others none:

  | Median AUC | Detected, per true region | Regions with 2–3 sessions (57) | 4–7 sessions (33) | ≥ 8 sessions (17) | H1 supported |
  |---|---|---|---|---|---|
  | 0.58 | 15% | 4% | 20% | 47% | 76% |
  | 0.63 | 62% | 38% | 90% | 100% | 99% |
  | 0.72 | 84% | 73% | 96% | 100% | 100% |

  The mean false-discovery proportion in these scenarios is below 2%.
- **Consequence for interpretation:** the study can detect a moderate effect (AUC ≈ 0.63 or more) in regions with ≥ 4 sessions. For the 57 regions with 2–3 sessions, and for small effects (AUC < 0.6) anywhere, a non-significant result is **inconclusive, not evidence of absence**; it will be reported with its confidence interval and described in those words.
- These numbers depend on the simulation's assumptions (independent Poisson units, linear drift plus a random walk, effect spread over all units of a region). Real power may be lower or higher.

### 8.6 Robustness (reported; do not change confirmatory conclusions)
- Posterior thresholds 0.7 and 0.9.
- Filtered posteriors instead of smoothed.
- Past-only (predictive) posteriors, p(state at trial t | choices before t). These labels cannot depend on the current trial's choice. If a region in the H1 set loses significance under these labels, it is flagged as possibly choice-related, not engagement-related.
- The secondary window.
- K ± 1.
- The secondary (pseudo-session) null.
- Stouffer combination instead of Fisher.
- Mixed models with mouse and lab random intercepts on session effects.
- Adding true block side, licks and pupil to the covariates.
- Neuron-matched decoding: 10 random units per region × session, 10 repeats.

A result is called "robust" if the H1 region set changes by less than one third across these checks.

## 9. Outcomes and interpretation (fixed in advance)

| Outcome | Interpretation |
|---|---|
| H1 + H2 + H3 supported | Specific, anatomically structured, replicable pre-stimulus engagement signal |
| H1 in Model A only (fails B) | Engagement-related activity is explained by movement, prior or time in session ("embodied") |
| H1 supported, H2 not | Engagement signal is distributed, not concentrated in arousal/motor regions |
| H1 supported, H3 not | Map does not generalise across labs/tasks, or H3 is underpowered (judged by CI) |
| H1 not supported | No region carries detectable pre-stimulus engagement information beyond controls; reported with per-region CIs |

All outcomes will be written up. Per-region effects are reported for every tested region, not only the significant ones.

## 10. Compute and data handling

- CPU only. The run streams session by session (`src/run_decoding.py`): download, extract counts and covariates, cache them, delete raw files; the cached sessions are then decoded. It is resumable and uses ≤ 40 GB of disk, ≤ 4 GB of RAM per job, wrapped in `caffeinate -i nice`. Sessions are split over several worker processes; random seeds are fixed per session, so the number of workers does not change any result.
- **All eligible sessions are analysed; there is no subsampling.**
- Only `spikes.times` and `spikes.clusters` are downloaded per probe. Unit quality labels and atlas locations come from the BWM aggregate clusters table.
- Estimated cost: about 0.25 s per decode on an idle core, so about 100 s per region × session (Models A and B, 200 nulls each), plus the secondary null. For about 520 units this is roughly one CPU-day, and longer on a shared machine.

## 11. Data already seen at registration (honest disclosure)

- **All behaviour:** BWM and per-mouse trial tables, the GLM-HMM fits (both designs), the engagement labels, and the per-session label counts used for the inclusion rule.
- **The BWM clusters aggregate table:** unit metadata such as region and QC label. It was used only to count units per region and session (the counts in §5); no activity was related to behaviour.
- **Steinmetz behaviour:** the trials tables of all 39 sessions, read by streaming from the NWB files. No Steinmetz spike data were read.
- **One session's spike-sorting files:** eid `004d8fd5-41e7-4f1b-a45b-0d4ad76fe446` (692 trials, 116 good units). These were downloaded only to check file formats and the loader (`src/spikes.py`). No engagement-related or behaviour-related statistic was computed on them.
- **Published results the authors know:** the IBL Brain-Wide Map and prior-encoding maps (IBL et al., 2025; Findling et al., 2025), and the Steinmetz et al. (2019) engagement results. H2's region groups were partly motivated by these. H3's IBL side has not been computed.
- **Simulated calibration and power analyses** (`scripts/power_sim.py`, `scripts/cv_scheme_sim.py`, `scripts/study_power.py`, `scripts/calib_diag.py`, `scripts/study_null_reps.py`; results in §8.5): simulated neurons driven by the real label sequences. They use no real neural data. Two things were changed because of them, before any real neural data were analysed: the fold scheme (§7.1) and the rule for undefined decodes (§7.2).
- **No neural decoding** of engagement has been run on real data. The pipeline was developed and tested on simulated data only (`src/simulate.py`, `tests/`).

## 12. Related work and overlap risk

- **Closest prior work:**
  - Steinmetz et al. (2019): pre-stimulus engagement signals across 42 regions, defined by task epoch rather than a GLM-HMM.
  - Yin, Melin et al. (2025) and Mohammadi, Pillow, Pinto & Glaser (2026, bioRxiv): GLM-HMM states versus dorsal-cortex widefield imaging.
  - Zhang et al. (2026): IBL brain-wide state-space decoding.

  None maps GLM-HMM engagement onto Neuropixels activity across the brain with block and movement controls, or tests that map across labs (competition check 2026-11-24, `notes/competition.md`).
- **Possible overlap:** the IBL database holds an unpublished, non-public dataset tag "2026_Q2_Melin_et_al" ("manually extracted trials and camera datasets"). Its topic is unknown. If an overlapping paper appears, this plan stays unchanged. The work will then be framed as an independent, pre-registered analysis and cross-lab replication. Any such paper and its date will be recorded in an amendment, and comparisons with it will be labelled exploratory.

## 13. Amendments

(none)
