# Pre-registration

> **Approved by the student with recommended defaults on 2026-12-07; frozen at commit.**
> Drafted by Claude on 2026-12-05 and reviewed by the student. No engagement decoding may be run before this file is committed.
> After the commit, never edit this file. Add dated amendments in `preregistration/amendments.md`.

**Title:** Brain-wide pre-stimulus signatures of latent engagement states in the IBL Brain-Wide Map, with replication in Steinmetz et al. (2019)
**Author:** Berkh. **Mentor:** to be confirmed; will be recorded in `preregistration/amendments.md`.
**Date of registration:** 2026-12-07 (the timestamp of the commit that adds this file)

## 0. What was already known/done before registration (transparency)

* Behaviour only: GLM-HMMs were fitted to all IBL BWM sessions and all Steinmetz sessions (src/glmhmm.py, src/steinmetz.py). The state descriptions, occupancy and the number of sessions passing the inclusion rule below were seen before registration. They come from behaviour alone (results/glmhmm_summary.json, results/steinmetz_glmhmm_summary.json).
* Neural feature extraction (src/spikes.py, src/covariates.py, src/run_features.py) was run on all 459 IBL sessions, and pre-stimulus spike counts and covariates were cached. Covariate availability was counted (§5). **No neural data were related to engagement labels in any way** (no decoding, no correlations, no plots of activity by state).
* Competition check: notes/competition.md.

## 1. Hypotheses

* **H1 (confirmatory):** In at least one brain region, pre-stimulus population activity decodes the GLM-HMM engagement state (engaged vs disengaged) better than the session-permutation null. This must hold after FDR correction across regions and with block prior and movement controlled.
* **H2 (directional, exploratory):** Decodability is higher in midbrain/arousal-related and frontal/motor regions than in primary sensory cortex.
  * Group A: Beryl regions MRN, SCm, SCs, PAG, APN, MOs, MOp, ACAd, ACAv, PL, ILA, ORBl, ORBm, ORBvl.
  * Group B: VISp, AUDp, SSp-bfd, SSp-ul, SSp-ll, SSp-m, SSp-n, SSp-tr, SSp-un.
  * These lists are fixed. They follow the PROPOSAL (MRN, SCm, MOs) and the standard Beryl acronyms, and fixing them now is what makes H2 a real test.
* **H3 (confirmatory):** Across regions present in both datasets, the IBL region effect sizes correlate positively (Spearman) with the Steinmetz region effect sizes.

## 2. Data

* **IBL:** all sessions tagged `Brainwidemap` on openalyx (459 sessions, 699 probes, 139 mice). Trials from `_ibl_trials.table.pqt`. Spike sorting from `alf/<probe>/pykilosort`, or `iblsorter` if present, with the collection name recorded per unit.
* **Revisions:** spike sorting uses revision 2024-05-06 (pinned in the BWM code), or the latest if that revision is missing. The revision is recorded per unit. Trial tables use the current default revision (2025-03-03), not the BWM paper's "before 2024-07-10" version. Reason: in a 3-session check, choices, contrasts, feedback and blocks were identical, and only a few event times were corrected (notes/plan_changes.md #26).
* **Steinmetz 2019:** DANDI 000017 (39 sessions, 10 mice). Trials and units are read from the NWB files.
* **Good units:** IBL `clusters.metrics.label == 1`. Steinmetz: units with the dataset's own good/quality flag (the NWB field name is confirmed when the neural loading is built). If no such flag exists, all units with firing rate ≥ 0.1 Hz are used. This fallback is fixed now, so checking the NWB field later cannot become a hidden analysis choice.
* **Regions:** Allen CCF ids mapped to Beryl acronyms (iblatlas). Units in `root`/`void` or fibre tracts are excluded. Steinmetz region acronyms are mapped to Beryl via iblatlas (acronym → id → Beryl). Regions that cannot be mapped are reported and excluded.

## 3. Engagement labels (behaviour; already computed)

* **IBL primary:** 3-state GLM-HMM, Ashwood et al. 2022 design. Inputs: z-scored signed contrast, previous choice, win-stay/lose-switch, bias. No-go trials are excluded. Global fit, then per-mouse MAP fits (Gaussian weight prior σ = 2, Dirichlet transition prior α = 2). States are named by their weights: engaged = largest stimulus weight; biased-left/right = the other two, by sign of the bias weight.
  * engaged: P(engaged) > 0.8; disengaged: P(engaged) < 0.2; other trials are unlabelled and excluded from decoding.
* **Behaviour results already seen (IBL, main design):**
  * global weights: engaged stimulus 8.5; biased-left stimulus 1.8, bias −1.8; biased-right stimulus 1.8, bias +1.8.
  * expected dwell: 30 / 18 / 18 trials.
  * labels: 54% engaged, 18% disengaged, 29% unlabelled.
  * held-out gain vs K=1: 0.057 (K=2), 0.084 (K=3), 0.095 (K=4) bits/trial.
  * K=3 stays primary. **S7: K=4 model** (2 engaged + 2 disengaged states, as in Mohammadi et al. 2025) is a sensitivity analysis, reported **next to** the H1 result rather than in a supplement. Reasons: K=3 was fixed before seeing data and keeps 368 sessions (K=4: 215). But the behaviour-only K=4 check gives only κ = 0.55 vs K=3, and ~55% of K=3 "disengaged" trials become "engaged but block-biased" under K=4 (results/glmhmm_summary_k4.json, notes/methods_explained.md §7). If a region survives only under K=3, it may reflect the block prior rather than engagement.
* **IBL sensitivity (S1):** same model plus a block-side input (−1 left block, 0 neutral, +1 right block). "Disengaged" must then mean biased beyond the block.
* **Steinmetz:** 3-state, 3-choice (left/right/no-go) GLM-HMM. Inputs: z-scored left and right contrast, previous choice, wsls, bias. Same fitting procedure. The behaviour fit (already run) gave three states:
  * state 0: engaged; 82% correct; 57% of trials.
  * state 1: responds well to high contrast but often misses low contrast; 68% correct; 28% of trials.
  * state 2: mostly no-go ("checked out"); 21% correct; 80% no-go; 15% of trials. 99.4% of the trials that Steinmetz flagged `included == False` are labelled disengaged.
  * States 0 and 1 often alternate quickly within sessions, so the 0-vs-1 boundary is less reliable.
  * **Steinmetz labels:** engaged = P(state 0) > 0.8; disengaged = P(state 2) > 0.8 (the clear no-go state); state-1 trials are excluded. Reason: state 2 is the only state that is clearly "checked out" (80% no-go; it covers 99.4% of Steinmetz's own excluded end-of-session trials), and states 0/1 flicker too fast to separate reliably.
  * The alternative rule (disengaged = P(state 0) < 0.2, which matches the IBL rule more closely but mixes state 1 into "disengaged") is reported as sensitivity analysis S8.
  * Note: the IBL "disengaged" states are *biased* states, whereas the Steinmetz one is a *no-go* state. They are not the same behaviour. H3 tests whether the brain-wide *engagement axis* is shared, and this difference must be stated as a limitation.
* **Steinmetz sensitivity (S2):** disengaged = trials inside runs of ≥ 3 consecutive misses (no-go when a stimulus was shown), or trials after Steinmetz's `included == False` cut-off; engaged = all other trials with a response. S2 is kept. It is a model-free definition close to Steinmetz et al. 2019's own, so it shows that H3 does not depend on the GLM-HMM.

## 4. Inclusion rules

* **Trials:** valid `stimOn_times`; choice ≠ 0 (IBL); a confident label (above). For IBL, trials whose first movement falls inside the pre-stimulus window are excluded (this should be rare because of the quiescence rule).
* **Sessions:** ≥ 20 engaged **and** ≥ 20 disengaged labelled trials. Behaviour-only counts are already known: IBL 368 / 459 sessions (block-aware variant: 366); Steinmetz 23 / 39 sessions with the chosen state-0 vs state-2 rule (32 / 39 with the S8 rule). The region × session counts will be lower and are not known yet.
* **Region × session:** ≥ 5 good units of that region in that session (pooled across probes).
* **Region (for aggregation and FDR):** ≥ 3 qualifying sessions, for IBL and Steinmetz alike. Reason: Steinmetz has only 39 sessions, so 5 would leave very few shared regions for H3, while Stouffer pooling already down-weights regions with few sessions.
* **If fewer than 30 IBL sessions qualify:** relax to ≥ 10/10 trials and report both. This rule is fixed now, before any decoding.

## 5. Neural features and covariates

* **Window:** spike counts in [−0.4, −0.1] s relative to `stimOn_times` (300 ms, ending 100 ms before stimulus onset).
* **Features:** per region × session, the vector of good-unit counts, square-root transformed, then z-scored within the training fold.
* **Nuisance covariates (same window), primary model:** block prior (one-hot 0.2/0.5/0.8; IBL only), wheel speed, left-camera whisker-pad motion energy. For Steinmetz: wheel speed and face motion energy.
* **Missing movement covariates:**
  * Availability across all 459 IBL sessions (a covariate counts as available if it is non-missing in >90% of trials): wheel 100%; left-camera motion energy 95.2%; licks 96.5%; right-camera motion energy 94.1%; pupil 90.8%; wheel + left-camera motion energy 95.2%; all five 89.5%.
  * The primary model uses block + wheel + left-camera motion energy. IBL sessions without left-camera motion energy (4.8%) are left out of the primary analysis and reported in a wheel-only sensitivity analysis (S10).
  * Sensitivity analysis S9 adds right-camera motion energy and licks (Steinmetz: licks) in the sessions that have them.
  * Reason: pre-stimulus wheel speed is near zero by design, so wheel alone is too weak a movement control to count as "controlled for movement".
* **Not controlled in the primary analysis:** trial number (the session-permutation null handles slow drift) and pupil diameter (pupil-linked arousal may be part of engagement). Both are added in sensitivity analysis S3. Reason: regressing out pupil could remove the arousal signal that engagement is partly made of, and slow drift is handled by the null.

## 6. Decoder

* For each region × session: neural features are first **residualised on the nuisance covariates**. A linear regression per unit is fitted on training trials only and applied to test trials. Engagement (binary) is then decoded from the residuals with **L2-regularised logistic regression** (class-weight balanced).
* **Nested cross-validation:** outer 5-fold stratified folds give the score. Inner 3-fold selects C ∈ {10⁻³, …, 10³} (13 log-spaced values).
* **Score:** ROC AUC on outer test folds, pooled over folds.
* **Covariate-only check (reported, not a test):** AUC of a decoder that uses only the covariates. It shows how much of engagement is predictable from movement and prior alone.

## 7. Null distribution and statistics

* **Session-permutation null:** for each region × session, the same neural data (and the same residualisation and decoder) are used to decode **engagement labels from other qualifying sessions**. A donor session's labels are taken from trial 1 onward and truncated to the target's number of trials. Only donor sessions with at least as many trials are used, and the truncated donor labels must still meet the 20/20 rule. Donors come from other mice. Up to 200 donors are used; if fewer exist, all are used.
  * This keeps the slow within-session time structure of the labels, so slow neural drift cannot create a false positive.
* **Session p-value:** p = (1 + #{null AUC ≥ real AUC}) / (1 + n_null).
* **Region statistic:** Stouffer z = Σ Φ⁻¹(1 − p_s) / √n_sessions (one-sided).
  * Region effect size = mean over sessions of (real AUC − median null AUC).
* **Multiple comparisons:** Benjamini–Hochberg FDR at q = 0.05 across all regions that pass the inclusion rule (IBL primary analysis). Steinmetz is analysed the same way, with a separate FDR.
* **H1 test:** supported if ≥ 1 IBL region has q < 0.05.
* **H2 test:** one-sided Mann–Whitney U on region effect sizes, Group A > Group B (regions passing inclusion only). α = 0.05. Exploratory.
* **H3 test:** Spearman ρ between IBL and Steinmetz region effect sizes, over regions passing inclusion in both datasets. One-sided permutation test (10,000 permutations of region labels), α = 0.05. If fewer than 8 shared regions, H3 is reported as underpowered and descriptive only.

## 8. Sensitivity analyses (reported regardless of outcome)

* **S1:** block-aware IBL labels.
* **S2:** Steinmetz miss-run labels.
* **S3:** add trial number and pupil to the covariates.
* **S4:** posterior thresholds 0.7 and 0.9.
* **S5:** decode within the 50/50 block plus a single block side only, to rule out block-prior confound by design.
* **S6:** decoding with a pseudo-session null that runs each mouse's fitted GLM-HMM generatively on the session's real stimulus sequence (the IBL "pseudo-session" approach) instead of donor sessions.
* **S7:** K=4 GLM-HMM labels (IBL), reported next to H1.
* **S8:** Steinmetz labels with disengaged = P(state 0) < 0.2.
* **S9:** add right-camera motion energy and licks to the covariates where available.
* **S10:** wheel-only movement control, including the sessions without left-camera data.

## 9. What would count as deviation

Any change to the windows, thresholds, inclusion rules, decoder, null, or tests after the commit. Deviations are written up in `preregistration/amendments.md` with date and reason, and reported in the paper.

## 10. Stopping rule / data

All qualifying sessions are analysed; there is no optional stopping. The data already exist (secondary analysis of public data). IBL pre-stimulus features have been extracted for all 459 sessions but not analysed. Steinmetz neural data have not been loaded.
