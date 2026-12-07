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
