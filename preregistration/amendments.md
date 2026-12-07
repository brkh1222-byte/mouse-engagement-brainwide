# Amendments to the pre-registration

The pre-registration (`prereg.md`, commit 14f3621, 2026-12-07) is never edited. Every
interpretation, clarification or deviation is recorded here with date and reason.
"Clarification" = a detail the prereg does not specify, fixed before seeing any decoding
result for that analysis. "Deviation" = a change to something the prereg does specify.

## 2026-12-07: implementation clarifications for T3.1 (fixed before the 10-session test was inspected)

A1. **Clarification. Donor-label alignment (§7).** "Trials" in the donor rule means the session's
    GLM-HMM trial sequence (all trials with a choice, choice ≠ 0, in order). The donor's label
    sequence (engaged / disengaged / unlabelled, same threshold as the analysis) is laid over the
    target's sequence position by position, from trial 1, and cut to the target's length. Then the
    target's own trial exclusions are applied (stimOn invalid, first movement in window, missing
    covariate). The null decoder uses the target's neural data and covariates on the trials that are
    usable in the target and confidently labelled by the donor. So the null uses the same pipeline and
    the same neural data, but a slightly different subset of trials than the real decode. Reason: this
    is the literal reading of "taken from trial 1 onward and truncated to the target's number of
    trials", and it keeps each label at the same position in the session as in the donor.

A2. **Clarification. Donor pool.** Donors are all sessions (from other mice) whose full label
    sequence has ≥ 20 engaged and ≥ 20 disengaged trials under the same label set and threshold.
    Donor sessions do not need neural data or covariates, because only their labels are used.
    The 20/20 check after truncation is made on the target's usable trials. If more than 200 donors
    qualify, 200 are drawn at random (random generator seeded from the target eid, so the draw is
    reproducible).

A3. **Clarification. Missing covariate values at trial level.** On top of the session rule (§5: a
    covariate must be non-missing in > 90% of a session's trials), single trials with a missing value
    in any covariate used by the analysis are dropped. Reason: the regression cannot use missing values,
    and imputing would be an extra modelling choice.

A4. **Clarification. Session 20/20 rule (§4)** is counted on usable trials, i.e. after the
    trial exclusions.

A5. **Clarification. Decoder details (§6).**
    * Block prior is coded as two indicators (0.2 and 0.8; 0.5 is the reference). The residualisation regression has an intercept.
    * Within each training set, each unit's sqrt counts are regressed on the covariates by ordinary least squares, then z-scored with the training mean and SD. The same coefficients and scaling are applied to the test trials. This happens inside the inner folds as well as the outer folds.
    * C is the value with the highest mean ROC AUC over the 3 inner folds; ties go to the smaller C.
    * Outer and inner folds are stratified, shuffled with a fixed seed (config RANDOM_SEED), and the same seed is used for the real and the null decodes.
    * sklearn `LogisticRegression` (lbfgs, `class_weight="balanced"`, max_iter 2000). Inner-fold fits are warm-started along the C grid, which affects speed only.
    * Covariate-only AUC: the same nested CV on the z-scored covariates alone (no residualisation).

A6. **Clarification. Effect size and p-value.** Effect = real AUC − median of that pair's null AUCs.
    Session p as in §7. A region × session with no qualifying donor gets no p-value and is reported.

A7. **Observation (not a change). First-movement exclusion.** §4 expected trials with a first
    movement inside the pre-stimulus window to be rare. Over all labelled-sequence trials, 3.2% are
    excluded (per-session median 2.2%, maximum 20.5%). The rule is applied as registered.

## 2026-12-07: S5 interpretation (written before S5 was implemented or run)

A8. **Clarification. S5 ("decode within the 50/50 block plus a single block side only").**
    * S5 is run twice per session, each time with the unchanged primary pipeline (labels, covariates, donor null, inclusion rules, applied to the subset):
      * **S5-left:** trials from the 50/50 block plus the left-likely blocks (P(left) = 0.8) only;
      * **S5-right:** trials from the 50/50 block plus the right-likely blocks (P(left) = 0.2) only.
    * Each run gets its own region aggregation (Stouffer + FDR). A region "survives S5" if it is significant in both.
    * Reason: within one block side, a "biased" state cannot be the mouse following the opposite block's prior. Running both sides uses all the data and avoids choosing a side after seeing results.
    * The 20/20 session rule is applied within the subset. Donor labels are laid over the target's full sequence as in A1, then restricted to the subset.

## 2026-12-07: S6 implementation details

A9. **Clarification. S6 pseudo-session null.**
    * For each target session, the mouse's own per-mouse GLM-HMM (main design; weights and transition matrix from `results/glmhmm_per_mouse.csv`) is run forward on the session's real stimulus sequence:
      * hidden states follow the Markov chain;
      * each choice is drawn from the state's logistic model;
      * prev_choice and win-stay/lose-switch are built from the *simulated* choices and their feedback (correct = choice on the stimulus side; this rule reproduces the real feedbackType on 100% of trials).
    * The simulated choices are then labelled exactly like the real ones: posterior P(engaged) from the same mouse model, thresholds 0.2/0.8.
    * Pseudo-sessions whose labels do not meet 20/20 on the target's usable trials are discarded. Up to 200 qualifying ones are used (at most 2,000 simulated). Seeded per eid.
    * The per-mouse initial-state probabilities were not saved, so the stationary distribution of the mouse's transition matrix is used. Check on 60 real sessions (44,882 trials): this reproduces the stored posteriors with mean absolute difference 0.0005. Differences > 0.05 occur only in the first ~20 trials of a session, and 99.89% of labels agree.
    * Everything else (trials, covariates, decoder, p-value) is as in the primary analysis.

## 2026-12-07: coarse Steinmetz region labels (decided under the student's delegated authority; written before any IBL primary result existed)

A10. **Deviation (adds a pooling rule for H3, S2 and S8 only).**
    * **Problem:** some Steinmetz units carry an Allen label that is coarser than the Beryl level (e.g. "ACA", "LS"). Beryl maps these to root, so under §2 they would be excluded, and with them possibly shared regions for H3.
    * **Rule:** for H3, S2 and S8 only:
      * Every Steinmetz Allen label whose Beryl mapping is root/void, but which is itself an Allen region other than root/void, is a "coarse label".
      * For each coarse label, all Beryl regions that are its descendants in the Allen hierarchy are pooled into that parent label, in **both** datasets. Example: IBL ACAd + ACAv → ACA.
      * Steinmetz units with a Beryl-level label that falls under a coarse label are pooled into it too, so each dataset has one region "ACA".
      * The rule is applied to every coarse label found, generally, not only to hand-picked ones.
    * **IBL effect sizes for pooled regions:** IBL region effects for the pooled regions are recomputed with the same per-session pipeline: same trials, labels, covariates, decoder, donor null and p-value. The input is the union of the session's good units in the pooled Beryl regions, with ≥ 5 units. The results are then aggregated with the same Stouffer + BH-FDR. These pooled IBL effects are used only for the H3 comparison.
      * Reason: combining the separate Beryl-level session p-values of one session (e.g. ACAd and ACAv) would count the same session twice. Decoding the pooled units gives exactly one p-value per session, as for every other region.
      * **Note:** the coordinator's instruction said "recompute from the per-session outputs". This amendment fixes the more specific procedure above. If the student prefers combining the existing per-session outputs instead, that must be decided before the pooled decode is run.
    * **Unchanged:** the IBL primary analysis (H1, H2) and its FDR stay on Beryl regions.
    * **The list of coarse labels** is fixed from the Steinmetz extraction's label counts only (no decoding results). It is recorded below as A10-list once the extraction finishes.
