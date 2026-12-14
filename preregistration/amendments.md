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

## 2026-12-10: A10-list (coarse labels fixed; scope clarified by the student)

A10-list. **The coarse-label list, plus two rule changes the student decided on 2026-12-10.**
    * **Source:** Steinmetz unit label counts from the finished extraction (39 sessions, 33,997 good units) and IBL unit label counts only. No decoding result of either dataset was used. Generated by `src/region_pooling.py` → `results/region_pooling_A10.csv` (sha256 `7311640675a732d1459acf640b8ec43e76312bc5fd078e6ab0a02d3200dfdaac`; script sha256 `6458cd3e3a3abff5ffacae25799d7935617443c3f3954de0049e9c50972233e4`). An earlier version of the CSV, made on 2026-12-07 before extraction had finished, listed only ACA, TH and LS. It is kept as `results/region_pooling_A10.partial_2026-12-07.csv` and is replaced by this one.
    * **Timing, stated honestly:** the IBL primary aggregate (`results/region_summary.json`) has existed since 2026-12-08 04:00. Its file access time is 2026-12-09 18:04, so some process read it then. Neither the coordinator writing this nor the student looked at the primary results before this list was fixed.
    * **Unmapped Steinmetz units:** 6,765 of 33,997 (19.9%) have an Allen label above Beryl level. Another 4,305 are labelled root and stay excluded (§2).
    * **Coarse labels** (Steinmetz units / sessions; pooled Beryl regions; IBL units / sessions in those regions):

      | Label | Steinmetz units / sessions | Pooled Beryl regions | IBL units / sessions |
      |---|---|---|---|
      | TH | 1257 / 8 | 44 thalamic regions (list in CSV) | 11218 / 172 |
      | MB | 874 / 6 | 38 midbrain regions (list in CSV) | 9041 / 172 |
      | ACA | 841 / 11 | ACAd ACAv | 560 / 25 |
      | ORB | 813 / 5 | ORBl ORBm ORBvl | 1179 / 19 |
      | RSP | 770 / 9 | RSPagl RSPd RSPv | 1156 / 46 |
      | SSp | 515 / 5 | SSp-bfd SSp-ll SSp-m SSp-n SSp-tr SSp-ul SSp-un | 1612 / 74 |
      | LS | 405 / 3 | LSc LSr LSv | 1431 / 34 |
      | COA | 316 / 1 | COAa COAp | 137 / 17 |
      | OLF | 263 / 3 | AOB AON DP MOB NLOT PAA PIR TR | 1656 / 61 |
      | AUD | 246 / 1 | AUDd AUDp AUDpo AUDv | 596 / 12 |
      | CA | 193 / 1 | CA1 CA2 CA3 | 2797 / 154 |
      | TT | 181 / 4 | TTd TTv | 270 / 12 |
      | EP | 91 / 1 | EPd EPv | 324 / 24 |

    * **Change 1: pools are additive (replaces "pooled into that parent label" in A10).** With the full list, the literal rule would merge about 40 thalamic and 38 midbrain Beryl regions into single regions TH and MB, which would remove most fine-grained H3 comparisons. Instead:
      * every Beryl region stays in H3, S2 and S8 exactly as under §2;
      * each coarse label is added as **one extra pooled region**. In both datasets it contains the units with that coarse label plus the units in its pooled Beryl regions (≥ 5 units per session, decoded as in A10).
      * **Consequence:** a unit in a pooled Beryl region (e.g. VPM) counts in both its fine region and its pool (TH). The pooled comparisons are therefore not independent of the fine ones. H3 reports fine and pooled regions in separate rows, and any count of agreeing regions is reported both with and without the pools.
    * **Change 2: nested labels go to the smallest pool.** COA (COAa, COAp) and TT (TTd, TTv) lie inside OLF. A Beryl region goes only to the most specific coarse label that contains it, so OLF pools AOB AON DP MOB NLOT PAA PIR TR (plus OLF-labelled units), not COAa, COAp, TTd or TTv.
    * **Unchanged:** IBL H1/H2 and their FDR (Beryl only); the decoder, donor null, p-values and Stouffer + BH-FDR for the pools as in A10. The FDR family for H3 now includes the 13 pooled regions.

## 2026-12-14: Steinmetz decoding details (clarifications; written before any Steinmetz decode was run)

A11. **Clarifications for the Steinmetz analysis (H3, S2, S8), decided under the student's delegated authority.** None of these was chosen after seeing a Steinmetz neural result: no Steinmetz decode existed when this was written. The IBL primary and A10_pooled aggregates exist on disk. They are used only as fixed inputs to the H3 correlation and played no part in these choices.
    * **Code:** `src/decode_steinmetz.py` reuses the IBL decoder functions unchanged (`nested_cv_auc`: residualisation, z-scoring, nested 5×3 CV, C grid, balanced L2 logistic, seed). Aggregation uses the same `aggregate.py` functions (Stouffer, ≥ 3 sessions, BH-FDR q = 0.05), with a **separate FDR family for Steinmetz** (§7).
    * **Trials:** all trials of the session in order, *including no-go trials*. No-go is a valid response in this task, and the disengaged state is the no-go state (§3), so no-go trials are not dropped. No first-movement exclusion: §4 states it for IBL only. A trial is usable if `visual_stimulus_time` is finite, the covariates are finite and spike counts exist.
    * **Covariates:** wheel speed and face motion energy (§5; no block). The §5 availability rule (> 90% non-missing) is applied to each of them. Steinmetz S9 (licks added) and S3 (trial number and pupil added) are defined in the code as `ST_S9` and `ST_S3`, and are run after the primary, S2 and S8.
    * **Labels:**
      * primary: engaged = P(state 0) > 0.8, disengaged = P(state 2) > 0.8, others unlabelled (§3);
      * S8: engaged = P(state 0) > 0.8, disengaged = P(state 0) < 0.2.
      * State indices are used as fitted. In one mouse the per-mouse refit makes a state other than 0 the most accurate (`steinmetz_glmhmm_summary.json`). §3 defines the labels by state index, so this mouse is not relabelled.
      * Behaviour-only check reproduces the §4 counts: 23 / 39 sessions qualify under the primary rule and 32 / 39 under S8.
    * **S2 (miss-run labels):**
      * A *miss* is a no-go trial with a stimulus shown (left or right contrast > 0).
      * Disengaged = trials inside runs of ≥ 3 consecutive misses, plus the trials after the `included == False` cut-off.
      * The *cut-off* is read literally: it exists only if the session ends with `included == False`. It is the first trial of that final block, which runs to the session end. In 28 / 39 sessions `included == False` also occurs in short blocks mid-session. Those trials are not counted as disengaged on that ground, because §3 says "after the cut-off".
      * Engaged = all other trials with a left or right response. Remaining trials (correct no-go on zero contrast, isolated misses, misses in runs of 1–2) are unlabelled.
    * **Null:** the donor rule of §7, A1 and A2 within Steinmetz. Donors are sessions from *other mice* whose full label sequence (under the same rule) meets 20/20 and is at least as long as the target. The truncated labels must meet 20/20 on the target's usable trials. All qualifying donors are used (fewer than 200 exist). A pair with no qualifying donor gets no p-value and is reported (A6).
    * **Regions (A10 and A10-list):** Beryl regions with ≥ 5 good units (root, void and `unmapped:*` excluded), plus each of the 13 coarse-label pools. A pool contains the units labelled with that coarse label plus the units in its Beryl children (after the smallest-pool rule), with ≥ 5 units. All are in one Steinmetz FDR family, with pooled regions marked.
    * **H3:**
      * IBL effect sizes: from `region_effects.csv` (primary) for Beryl regions and from `region_effects_A10_pooled.csv` for pools. Steinmetz effects from the matching Steinmetz analysis.
      * Shared regions: included (≥ 3 sessions) in both datasets.
      * Spearman ρ with a one-sided permutation test (10,000 permutations of region labels, seed `RANDOM_SEED`).
      * The confirmatory H3 uses fine and pooled regions together. As A10-list requires, the same test is also reported on Beryl regions only. Fewer than 8 shared regions → descriptive only (§7).
      * S2 and S8 repeat H3 with the Steinmetz effects from those analyses.

## 2026-12-14: simulated-label null for Steinmetz (decided by the student; written before any Steinmetz decode was run)

A12. **Addition (does not replace the pre-registered null).**
    * **Problem found before any Steinmetz decode:** with 39 sessions from 10 mice, the §7 donor rule leaves few donors per session (behaviour-only count over qualifying sessions): primary rule median 2 (min 0, max 5); S8 median 8 (0–16); S2 median 1 (0–3). The smallest possible session p is then about 0.33 (S2: 0.5). The effect sizes (real AUC − median null AUC) rest on 1–2 null decodes.
    * **Decision (the student, 2026-12-14):** the donor-null analyses (`ST_primary`, `ST_S8`, `ST_S2`) run exactly as pre-registered and stay **the confirmatory Steinmetz results**, H3 included. Next to them, the same analyses are run with a simulated-label null (`ST_primary_pseudo`, `ST_S8_pseudo`, `ST_S2_pseudo`), in the same way as IBL S6 (A9). Both are reported, with the donor counts.
    * **Simulated-label null:**
      * Each mouse's own 3-choice GLM-HMM is run forward on the session's real stimuli, 200 qualifying sequences per session (at most 2,000 drawn; seeded per session).
      * Hidden states follow the Markov chain. Choices are drawn from the state's softmax model. prev_choice and wsls come from the simulated choices and simulated feedback. The reward rule is: L > R → left; R > L → right; both zero → no-go; equal non-zero → left/right rewarded with p = 0.5, no-go not rewarded. On real data this rule reproduces feedback on 100% of the 9,378 determined trials; on the 672 equal non-zero trials, 52.9% of left/right choices were rewarded and no-go never was.
      * The simulated choices are labelled like the real ones: posteriors from the same mouse model, same rule. For S2, the miss-run rule is applied to the simulated choices, while the *real* `included == False` cut-off is kept. That makes the null share real label information, so it is conservative.
      * Sequences that do not meet 20/20 on the target's usable trials are discarded.
    * **Per-mouse parameters:** steinmetz.py had not saved the weights. `src/steinmetz_refit_params.py` repeats the original fit (same code, seed and order of random draws) and writes `results/steinmetz_glmhmm_params.npz`. The refitted models reproduce the stored posteriors exactly (max difference 0 in all 39 sessions). The saved initial-state distribution is used, so A9's stationary-distribution approximation is not needed.
    * **Behaviour-only check of the simulator** (200 simulations per session, all 39 sessions): mean no-go rate real 0.343 vs simulated 0.334; accuracy on determined trials 0.697 vs 0.700.
    * **Everything else** (trials, labels, covariates, regions incl. A10 pools, decoder, p-value, Stouffer, Steinmetz FDR, H3 test) is as in A11.

## 2026-12-15: mid-p session p-values for the Stouffer step (post-hoc correction of a formula defect; written before any corrected aggregation was computed)

A13. **Deviation (changes the session p-value of §7; everything else unchanged).**
    * **Timing, stated honestly.** This amendment is written **after** the registered results were
      seen: H1 not supported (0 of 168 IBL regions with q < 0.05, smallest q 0.181), H2 and H3 not
      supported, S7 MD q = 0.009, and the exploratory checks of plan_changes #41–42
      (`results/exploratory/posthoc_checks.json`), which include a per-region t-test on session
      effects (0 regions with q < 0.05 in primary; smallest q 0.07, CP). The defect below was found
      while drafting and plotting those results. It is therefore a **post-hoc correction**. It is
      not a change chosen for its result: the corrected aggregation has **not** been computed for
      any analysis when this is committed (the per-pair null files it needs are on iMac A and are not
      on this machine), and its outcome is unknown to the student and to Claude.
    * **The defect.** §7 sets the session p = (1 + #{null AUC ≥ real AUC}) / (1 + n_null) and the
      region z = Σ Φ⁻¹(1 − p_s) / √n. When the real AUC is at or below every null AUC, p_s = 1 and
      Φ⁻¹(0) = −∞. One such session then sets the region's z to −∞ (p_region = 1, q = 1), however
      the region's other sessions behave. This is a property of the formula, not of the data: with
      n_null donors and no true effect, each session has probability about 1/(n_null + 1) of p = 1,
      so the chance of a veto grows with the number of sessions. It hits the best-sampled regions:
      26 of 168 primary IBL regions (MRN 74 sessions, CA1 67, CP 49, DG 48, CA3 33, PAG 30, …),
      17–27 regions in every other IBL analysis, and 13 of 24 regions in ST_primary (where sessions
      have 1–5 donors). The prereg's intention ("Stouffer z across sessions", one-sided) cannot be
      met by a statistic that is −∞ for a region because of one session.
    * **The fix: Lancaster's mid-p.** For each region × session with n_null ≥ 1:

      p_mid = ( #{null AUC > real AUC} + 0.5 · #{null AUC = real AUC} + 0.5 ) / ( n_null + 1 )

      * Read as a permutation p-value, the registered p counts the real AUC itself as one of the
        n_null + 1 values and asks "what fraction are ≥ the real one". The mid-p counts values that
        are strictly larger in full and values that are exactly equal (the real one itself, and any
        exact ties) by half. This is the standard mid-p correction for discrete p-values
        (Lancaster, H. O. 1961, "Significance tests in discrete distributions", *Journal of the
        American Statistical Association* 56, 223–234; citation checked against zbMATH and
        reference lists on 2026-12-15, the issue number is not yet checked).
      * It always lies strictly between 0 and 1: smallest 0.5/(n_null + 1), largest
        (n_null + 0.5)/(n_null + 1). So Φ⁻¹(1 − p_mid) is always finite and no session can veto a
        region.
      * With no true effect and no ties, p_mid takes the values 0.5/(n+1), 1.5/(n+1), …,
        (n+0.5)/(n+1) with equal probability. That set is symmetric around 0.5, so the session z has
        mean exactly 0, as Stouffer's method assumes. (The registered p has mean (n+2)/(2(n+1)) > 0.5.)
      * The discrete session z has variance slightly below 1 (strongly so when n_null is 1–2, e.g.
        Steinmetz donor nulls: with 1 donor the session z is ±0.67). The Stouffer test is therefore
        somewhat conservative, never anti-conservative, under this correction. Low-donor Steinmetz
        analyses remain weak tests.
      * The registered p and p_mid differ only by 0.5/(n_null + 1) when there are no exact ties
        (p_mid = p − 0.5/(n_null + 1)). For n_null = 200 that is 0.0025.
    * **Alternatives considered and rejected:**
      * Dropping sessions with p = 1: removes exactly the sessions that count against an effect, so
        it is biased towards significance.
      * Ad-hoc shrinkage such as (1 + #≥)/(2 + n_null): avoids −∞ but has no standard justification
        and keeps the upward bias of the registered p.
      * Another combination rule (Fisher, mean z, a t-test of effects): changes more than the defect
        requires. The t-test has already been looked at (exploratory), so it must not become primary.
    * **Unchanged (identical to §7, A6, A10, A11):** pairs with n_null = 0 are excluded; the ≥ 3
      session inclusion rule; Stouffer's formula (one-sided, unweighted); p_region = 1 − Φ(z);
      BH-FDR at q = 0.05 over included regions, with the same families (IBL per analysis; Steinmetz
      separate); the H1 rule (≥ 1 IBL region with q < 0.05); region effect sizes; H2; H3. Ties are
      compared with exact equality, as the registered "≥" is. Null AUCs that are NaN (none are
      expected) are treated as in the registered formula (they count in n_null but are never > or
      = the real AUC), and their number is reported. A NaN real AUC stops the run.
    * **Status (decided by the student, conveyed by the coordinator on 2026-12-15):**
      * The A13 (mid-p) aggregation is the **primary** analysis for **H1** and for **every FDR-based
        result**: all IBL sensitivity analyses (S1, S3, S4 0.7 and 0.9, S5 left and right, S6, S7,
        S9, S10), A10_pooled and all Steinmetz analyses (ST_primary, ST_S8, ST_S2, their `_pseudo`
        versions, ST_S9, ST_S3). This replaces the earlier suggestion in `notes/next_steps.md` §2a
        that the registered result stays primary.
      * The registered-formula results are **always reported alongside** (same tables and figures,
        or directly next to them), with the number of vetoed regions.
      * The paper must call A13 a post-hoc correction made after the results were seen, and give
        both H1 outcomes. If they disagree, both are stated, and neither is hidden.
      * **H2 and H3 are unchanged.** They use region effect sizes and the inclusion flag, which do not
        depend on the session p. The driver checks this (below); if any of their inputs differed,
        H3 would be recomputed and reported as an A13 variant next to the registered one.
    * **Procedure, fixed now:**
      * Code: `src/aggregate.py --p-method a13_midp` (the default stays the registered formula, so the
        committed outputs remain reproducible). The mid-p is computed from the per-pair null AUCs in
        `<eid>_null.npz` and the real AUC in `<eid>.parquet`.
      * Driver: `src/run_a13.py`. Before any corrected aggregation it checks, for every analysis,
        that (a) the copied per-session files cover exactly the sessions marked done in the committed
        `results/decode/<analysis>/sessions.csv`, (b) the registered p recomputed from the null `.npz`
        files equals the p stored in the `.parquet` files, and (c) the registered aggregation of the
        copied files reproduces the committed `results/region_effects*.csv` (every cell, as written
        at 6 significant digits). If any check fails, it stops without writing A13 outputs.
      * **Outputs to be regenerated (new files; no committed file is overwritten):**
        * `results/region_effects_A13.csv`, `results/region_summary_A13.json` (IBL primary);
        * `results/region_effects_<a>_A13.csv`, `results/region_summary_<a>_A13.json` for
          a ∈ {S1_block_labels, S3_trialnum_pupil, S4_thr07, S4_thr09, S5_left, S5_right,
          S6_pseudo_null, S7_k4, S9_right_me_licks, S10_wheel_only, A10_pooled, ST_primary, ST_S8,
          ST_S2, ST_primary_pseudo, ST_S8_pseudo, ST_S2_pseudo, ST_S9, ST_S3};
        * `results/h1_h2_summary_A13.json` (H1 under A13, registered H1 next to it, H2 recomputed
          and checked to be unchanged, S7 next to H1);
        * `results/a13_comparison.csv` and `results/a13_run_report.json` (per analysis: regions
          tested, vetoed under the registered formula, significant under each formula, the
          verification results, and whether the H3 inputs changed);
        * `results/h3_summary_A13.json` and `results/h3_pairs_A13.csv` only if an H3 input changed;
        * `results/figures/brainmap_engagement_A13.png` and
          `results/figures/sensitivity_overview_A13.png`.
