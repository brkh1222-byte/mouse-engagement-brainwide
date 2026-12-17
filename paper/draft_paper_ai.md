# Pre-stimulus brain-wide activity and latent engagement states in the IBL Brain-Wide Map: a pre-registered test, with replication in Steinmetz et al. (2019)

[Author name], [school / affiliation]. Mentor: [name, to be confirmed]. Draft of 15 December 2026.

> **AI-drafted manuscript: read before using.** An AI assistant (Claude, Anthropic) wrote this draft at the author's request, from the project's own code, pre-registration, logs and result files. The project rules (CLAUDE.md) say the student writes the paper; the author waived this for this draft only. It is a starting point, not a finished paper. Before this text is submitted anywhere (a competition, school, journal or preprint server):
> (1) check that venue's rules on AI-written text and disclose AI use as it requires;
> (2) make sure you understand and can defend every sentence, and rewrite the text in your own words;
> (3) check every number against `paper/numbers_provenance.md` and the result files it names.
> All 14 references were checked against Crossref, DataCite or the publisher's page on 15 December 2026. For reference [13] only the bibliographic record could be confirmed, not the abstract, so it is cited for its topic only. "Confirmatory" means pre-registered (commit 14f3621, 7 December 2026) or fixed in a dated amendment before the analysis ran. "Exploratory" means chosen or interpreted after seeing results.

**Abstract.** Mice doing perceptual decision tasks switch between hidden strategies. A hidden Markov model with a choice model in each state (GLM-HMM) can infer these states from behaviour alone. Here we asked whether pre-stimulus activity in individual brain regions predicts the GLM-HMM engagement state across the International Brain Laboratory (IBL) Brain-Wide Map, after controlling for the block prior and movement. We also asked whether the region ranking replicates in an independent dataset (Steinmetz et al., 2019). Hypotheses, decoder, null distribution and tests were pre-registered before any neural data were related to the labels. In each region and session, an L2-regularised logistic decoder was trained on pre-stimulus spike counts ([−0.4, −0.1] s before stimulus onset), with block prior, wheel speed and whisker motion energy regressed out. Each result was compared with a session-permutation null that keeps the slow time structure of the labels. In the primary IBL analysis (342 sessions, 118 mice, 168 regions), no region passed false-discovery-rate correction (smallest q = 0.18; H1 not supported). In the pre-registered four-state sensitivity analysis, which separates "engaged but block-biased" trials from disengaged ones, one region passed: the mediodorsal thalamus (MD; 9 sessions, q = 0.009). Effect sizes in midbrain/frontal regions were no larger than in primary sensory cortex (Mann–Whitney p = 0.63; H2 not supported). IBL and Steinmetz region effects did not correlate positively (Spearman ρ = −0.20 over 24 shared regions, p = 0.83; H3 not supported). Across all 16 replication variants, ρ ranged from −0.58 to +0.16 (all p ≥ 0.28). The dorsal retrosplenial cortex was the most consistent region: it ranked first in the primary analysis and passed correction in 4 of 10 sensitivity analyses, but not in the primary one. We also report a property of the pre-registered aggregation rule that biases it against well-sampled regions. Our results do not support a robust, replicable region-level map of pre-stimulus engagement signals once block prior, movement and slow drift are controlled.

## 1. Introduction

Animals do not attend to a task uniformly. In the IBL visual decision task, mice alternate between an "engaged" strategy, in which choices follow the stimulus, and "biased" strategies, in which they mostly favour one side. These states last tens of trials and can be inferred from choices with a GLM-HMM [3]. Brain-wide, task engagement and spontaneous movement both modulate neural activity strongly [4, 5]. In a related task, Steinmetz et al. [4] found engagement-related activity in many regions. In an auditory task, Yin et al. [6] showed with widefield imaging that the relationship between spontaneous movements and cortical activity changes with latent engagement state.

The IBL Brain-Wide Map [1] now provides Neuropixels recordings across the whole brain in a single standardised task [8]. This makes it possible to ask region by region whether activity *before* the stimulus carries information about the GLM-HMM state. Three confounds make this harder than it looks.

- **The block prior.** IBL mice see blocks in which the stimulus appears on one side 80% of the time, and the prior is itself represented brain-wide, including before the stimulus [2]. The "biased" GLM-HMM states partly track the block [7].
- **Movement.** Movement drives brain-wide activity [5].
- **Slow drift.** Engagement changes slowly within a session, and neural activity also drifts slowly. A decoder can then appear to work just by reading the time in the session [9].

We pre-registered three hypotheses:

- **H1 (confirmatory):** pre-stimulus population activity in at least one region decodes engaged vs disengaged better than a session-permutation null, after FDR correction across regions, with block prior and movement controlled.
- **H2 (directional, exploratory):** decodability is higher in a fixed set of midbrain/arousal and frontal/motor regions (Group A) than in primary sensory cortex (Group B).
- **H3 (confirmatory):** across regions present in both datasets, IBL region effect sizes correlate positively with those in Steinmetz et al. [4].

## 2. Methods

All choices below were fixed in the pre-registration (`preregistration/prereg.md`, commit 14f3621, 7 December 2026) or in dated amendments A1–A12 (`preregistration/amendments.md`), each written before the analysis it concerns was run. Section 2.9 lists the deviations.

### 2.1 Data

**IBL.** All 459 sessions tagged `Brainwidemap` (139 mice, 699 probe insertions) were accessed through ONE [1]. Good units were those with `clusters.metrics.label == 1`, from spike sorting revision 2024-05-06. Units were assigned to Beryl regions of the Allen Common Coordinate Framework [12]; root, void and fibre tracts were excluded. Trial tables were the current default revision (2025-03-03).

**Steinmetz.** All 39 sessions (10 mice) were streamed from DANDI 000017 [14]. Good units were those with `phy_annotations >= 2`. Each unit's region was the Allen label of its peak channel, mapped to Beryl.

### 2.2 Engagement labels (behaviour only)

**IBL model.** A three-state GLM-HMM [3] was fitted to all IBL trials with a choice (294,938 trials). Its inputs were z-scored signed contrast, previous choice, win-stay/lose-switch and a bias term. We first fitted a global model, then per-mouse MAP fits (Gaussian weight prior σ = 2, Dirichlet transition prior α = 2). The fit used our own tested numpy implementation; a parameter-recovery test on simulated data is in the repository.

**IBL states.** The engaged state had the largest stimulus weight (global weight 8.53). The two others had stimulus weights of 1.76 and 1.78 and bias weights of −1.77 and +1.79 ("biased left/right"; Fig. 1). Expected dwell times were 29.6, 17.6 and 17.6 trials. A trial was labelled engaged if P(engaged) > 0.8 and disengaged if P(engaged) < 0.2; other trials were left unlabelled. This gave 53.7% engaged, 17.7% disengaged and 28.6% unlabelled trials.

**IBL model size.** On held-out sessions, K = 4 predicted choices better than K = 3 (0.095 vs 0.084 bits/trial over K = 1). K = 3 was kept as primary, as pre-registered, and K = 4 was pre-registered as sensitivity analysis S7, to be reported next to H1. Under K = 4, 42% of K = 3 "disengaged" trials (55% of those that K = 4 labels at all) fall into high-stimulus-weight, block-biased states. Agreement between the two labellings was only moderate (Cohen's κ = 0.55).

**Steinmetz model.** No-go is a valid response in the Steinmetz task, so we fitted a three-state, three-choice (left/right/no-go) GLM-HMM (Fig. 2). State 0 was engaged (82% correct). State 1 often missed low-contrast stimuli (68% correct). State 2 was mostly no-go (80% no-go, 21% correct) and contained 99.4% of the end-of-session trials that Steinmetz et al. had excluded. Labels: engaged = P(state 0) > 0.8; disengaged = P(state 2) > 0.8.

**The two definitions differ.** IBL "disengaged" trials are *biased* trials, whereas Steinmetz "disengaged" trials are *no-go* trials. H3 therefore tests whether a brain-wide engagement axis is shared, not whether identical behaviours have identical correlates.

![Figure 1](../results/figures/glmhmm_ibl.png)

**Figure 1.** IBL behaviour: three-state GLM-HMM (459 sessions, 139 mice, 294,938 trials). (a) Held-out gain over K = 1 for K = 1–4 (grey: folds; black: mean). (b) GLM weights (thick: global; thin: each mouse). (c) Psychometric curve per state. (d) State occupancy by block. The biased states follow the block. (e) Posterior state probabilities in an example session. (f) Engaged vs disengaged trial counts per session; 368 of 459 sessions pass the 20/20 rule. Source: `results/figures/glmhmm_ibl.png`.

![Figure 2](../results/figures/glmhmm_steinmetz.png)

**Figure 2.** Steinmetz behaviour: three-state, three-choice GLM-HMM (39 sessions, 10 mice, 10,050 trials). (a) Held-out gain over K = 1. (b) No-go rate by state and stimulus. (c) Accuracy by state. (d) Posterior state probabilities in an example session; grey shading marks the trials Steinmetz et al. excluded (`included == False`). Source: `results/figures/glmhmm_steinmetz.png`.

### 2.3 Inclusion

- **Trials:** a valid stimulus time and a confident label. IBL only: a choice, and no first movement inside the pre-stimulus window.
- **Sessions:** ≥ 20 engaged and ≥ 20 disengaged usable trials.
- **Region × session pairs:** ≥ 5 good units.
- **Regions (for aggregation):** ≥ 3 qualifying sessions.
- **IBL primary analysis:** also required left-camera whisker-pad motion energy. The 22 sessions without it were analysed in sensitivity analysis S10.

### 2.4 Features, covariates and decoder

**Features and covariates.** For each unit, spikes were counted in [−0.4, −0.1] s relative to stimulus onset and square-root transformed. The nuisance covariates, taken from the same window, were:
- IBL: block prior (indicators for 0.2 and 0.8), wheel speed and left-camera whisker-pad motion energy;
- Steinmetz: wheel speed and face motion energy.

**Residualisation.** Within each training fold, each unit's counts were regressed on the covariates by ordinary least squares and the residuals were z-scored. The same coefficients and scaling were then applied to the test trials.

**Decoder.** Engagement was decoded from the residuals by class-balanced L2 logistic regression [11] with nested cross-validation: 5 outer folds, and 3 inner folds to choose C from 13 log-spaced values between 10⁻³ and 10³. The score was the ROC AUC pooled over outer test folds. A covariate-only decoder, using no neurons, was run as a reference.

### 2.5 Null distribution and statistics

**Session-permutation null.** For each region × session, the identical pipeline was run on the same neural data, with the label sequences of other mice's sessions laid over the session from trial 1 onward. This uses up to 200 donor sessions that still met the 20/20 rule after truncation. These donor labels share the slow time structure of real engagement but have no link to this brain [9].

**Session statistics.**
- Session p = (1 + #{null AUC ≥ real AUC}) / (1 + n_null).
- Effect size = real AUC − median null AUC.

**Region statistics.**
- Sessions were combined by Stouffer's method: z = Σ Φ⁻¹(1 − p_s)/√n.
- Benjamini–Hochberg FDR [10] at q = 0.05 was applied across included regions, separately for each dataset.
- The region effect was the mean session effect.

**Tests.**
- H1: supported if any IBL region has q < 0.05.
- H2: one-sided Mann–Whitney U on region effects. Group A = MRN, SCm, SCs, PAG, APN, MOs, MOp, ACAd, ACAv, PL, ILA, ORBl, ORBm, ORBvl. Group B = VISp, AUDp, SSp-bfd, SSp-ul, SSp-ll, SSp-m, SSp-n, SSp-tr, SSp-un.
- H3: one-sided Spearman ρ between IBL and Steinmetz region effects, with a permutation p from 10,000 permutations of region labels. H3 was to be treated as descriptive only if fewer than 8 regions were shared.

### 2.6 Shared regions for H3 (Amendments A10, A10-list)

About a fifth of Steinmetz units carry Allen labels coarser than Beryl, such as "ACA". Under the original rule these would have been excluded. Before any Steinmetz decoding, we added 13 pooled regions (TH, MB, ACA, ORB, RSP, SSp, LS, COA, OLF, AUD, CA, TT, EP) to the H3 comparison. These were added to, not substituted for, the Beryl regions. Each pool was decoded in both datasets as the union of its units. H3 is reported for Beryl + pooled regions (confirmatory, A11) and for Beryl regions only.

### 2.7 Sensitivity analyses

All were pre-registered and are reported regardless of outcome.

- **S1:** labels from a block-aware GLM-HMM (block side as an input).
- **S3:** trial number and pupil diameter added as covariates.
- **S4:** posterior thresholds of 0.7 and 0.9.
- **S5:** decoding within the 50/50 block plus one block side, run once for each side. A region "survives" only if it is significant on both sides (A8).
- **S6:** a pseudo-session null, in which each mouse's own GLM-HMM is run generatively on the session's real stimuli (A9).
- **S7:** K = 4 labels.
- **S8 (Steinmetz):** disengaged = P(state 0) < 0.2.
- **S2 (Steinmetz):** a model-free definition based on runs of ≥ 3 misses, plus trials after the end-of-session cut-off.
- **S9:** right-camera motion energy and licks added.
- **S10:** wheel speed as the only movement covariate, including sessions without left-camera data.

Steinmetz versions of S9 and S3 were also run (A11).

### 2.8 Additional Steinmetz null (Amendment A12)

With 39 sessions from 10 mice, the donor rule leaves few donors in Steinmetz (median 2 per session in the primary analysis). The smallest attainable session p is then about 0.33. Before any Steinmetz decoding, we therefore added a simulated-label null in the style of S6, run *next to* the pre-registered donor null. Each mouse's three-choice GLM-HMM was run forward on the real stimuli, 200 sequences per session. The donor-null analyses remain the confirmatory Steinmetz results.

### 2.9 Deviations from the pre-registration

- **A10 / A10-list (deviation):** pooled coarse regions for H3 only. The pools are additive, and nested labels go to the smallest pool. The IBL primary aggregate file existed when the list was fixed; this is recorded in A10-list.
- **A12 (addition):** the simulated-label Steinmetz null.
- **A1–A9 and A11 (clarifications):** details the pre-registration did not specify, fixed before the relevant runs. Examples: donor alignment; dropping single trials with missing covariates; the two-sided run of S5; using the stationary distribution as the initial state in S6; and keeping no-go trials in Steinmetz decoding.
- **Sessions without a donor:** these got no p-value. That was 2 IBL primary sessions, 5 of 23 Steinmetz primary sessions and 10 of 21 Steinmetz S2 sessions.
- **H2 p-value:** computed with the exact Mann–Whitney distribution. The pre-registration did not specify exact or asymptotic; the normal approximation gives 0.636 instead of 0.633.
- **Steinmetz data version:** the data were streamed from the DANDI draft version of dandiset 000017.
- **Extra H3 rows:** H3 rows for Steinmetz S9, S3 and the A12 null are additional and were not named in the pre-registration.

## 3. Results

### 3.1 H1: no region passes FDR correction in the primary analysis

**Sample.** In the primary IBL analysis, 344 sessions (118 mice) met the inclusion rules. Of the 115 excluded sessions, 90 failed the 20/20 rule on usable trials, 22 lacked left-camera data and 3 had no region with ≥ 5 units. Two sessions had no qualifying donor, which left 342 sessions, 1,880 region × session pairs and 168 regions with ≥ 3 sessions.

**AUCs.** Averaged over pairs, the real AUC was 0.668 and the median null AUC was 0.636, a mean effect of +0.031. The null sat well above 0.5, as expected from slow drift. A decoder using only the covariates reached a median region-mean AUC of 0.729.

**H1 result.** No region had q < 0.05 (Table 1), so **H1 was not supported**. The smallest q was 0.181, shared by the dorsal retrosplenial cortex (RSPd; 16 sessions, z = 3.04, effect +0.086) and the medial septum (MS; 3 sessions, z = 2.86, effect +0.200). Twenty-eight regions had uncorrected p < 0.05. Descriptively, 138 of 168 regions had a positive mean effect. No test of this was pre-registered, and regions share sessions, so it should not be read as evidence.

**S7 (K = 4), reported next to H1 as pre-registered.** With K = 4 labels, 195 sessions (90 mice) and 127 regions qualified. **One region passed correction: MD** (9 sessions, 8 mice, z = 3.80, q = 0.009, effect +0.146 ± 0.019 SEM; real AUC 0.818 vs null median 0.672). In the primary analysis MD had q = 0.238 and effect +0.054. The K = 4 labels give a cleaner engagement contrast, because they move "engaged but block-biased" trials out of the disengaged class. But this result rests on 9 sessions from a sensitivity analysis, and it does not change the H1 verdict.

**Table 1.** Top regions in the primary IBL analysis (by p), and MD, with the same regions under S7 (K = 4). n: sessions; effect: mean (AUC − median null AUC); q = 1.000 with a positive effect means z = −∞ (Section 3.2). "–": not included in S7 (< 3 sessions). Sources: `results/region_effects.csv`, `results/region_effects_S7_k4.csv`; re-checked by `paper/verify_results.py`.

| Region | n | z | q | effect | S7 n | S7 q | S7 effect |
|---|---|---|---|---|---|---|---|
| RSPd | 16 | 3.04 | 0.181 | 0.086 | 11 | 1.000 | 0.066 |
| MS | 3 | 2.86 | 0.181 | 0.200 | – | – | – |
| IRN | 22 | 2.33 | 0.238 | 0.050 | 13 | 0.259 | 0.056 |
| AId | 7 | 2.29 | 0.238 | 0.086 | 5 | 1.000 | 0.078 |
| IP | 20 | 2.28 | 0.238 | 0.057 | 13 | 0.251 | 0.051 |
| SGN | 7 | 2.26 | 0.238 | 0.081 | 6 | 0.334 | 0.057 |
| MEA | 8 | 2.25 | 0.238 | 0.062 | 6 | 0.233 | 0.056 |
| NOD | 4 | 2.22 | 0.238 | 0.101 | – | – | – |
| MD | 14 | 1.91 | 0.238 | 0.054 | 9 | **0.009** | 0.146 |

![Figure 3](../results/figures/brainmap_engagement.png)

**Figure 3.** Brain map of region effect sizes (mean over sessions of real AUC − median session-permutation null AUC) on a Swanson flatmap, Beryl regions, block prior and movement regressed out. (A) Primary K = 3 analysis: 168 regions tested, none with q < 0.05; the six highest-z regions are labelled (smallest q = 0.18). (B) S7, K = 4, reported next to H1: 127 regions tested; one, MD, has q < 0.05 (q = 0.009, 9 sessions). Grey: not tested. (C) K = 3 vs K = 4 effects for the 125 regions in both (Spearman ρ = 0.44); the two analyses share neurons and partly overlapping labels, so they are not independent.

### 3.2 A property of the pre-registered aggregation: z = −∞

**The problem.** The session p-value can equal exactly 1, when every null AUC is at least as high as the real one. Then Φ⁻¹(1 − p) = −∞, and a single such session makes the region's Stouffer z equal to −∞ (q = 1), whatever its other sessions show.

**How often it happens.** In the primary analysis this affected 26 of 168 included regions (558 of 1,787 included pairs). These included the most heavily sampled regions: MRN (74 sessions), CA1 (67), CP (49), DG (48), CA3 (33) and the Group-A region PAG (30). It happened in every analysis: 17–27 regions per IBL run and 13 of 24 regions in the Steinmetz primary analysis.

**Consequences.** The rule follows the pre-registration literally. It makes the H1 test conservative, and it is biased against regions recorded in many sessions. H2 and H3 use effect sizes, so they are not affected. A corrected aggregation would be a post-hoc deviation, and it was not run for this draft.

### 3.3 Sensitivity analyses

**Table 2.** IBL sensitivity analyses. Sessions: sessions with ≥ 1 scored pair. Regions: regions with ≥ 3 sessions. H2: one-sided Mann–Whitney U and p (Group A > Group B). Sources: `results/region_summary*.json`, `results/region_effects*.csv`.

| Analysis | Sessions | Regions | Regions with q < 0.05 | min q | H2 U, p |
|---|---|---|---|---|---|
| Primary | 342 | 168 | none | 0.181 | 44, 0.633 |
| S1 block-aware labels | 342 | 164 | RSPd, MRN | 0.036 | 53, 0.192 |
| S3 + trial number, pupil | 331 | 167 | none | 0.076 | 62, 0.153 |
| S4 threshold 0.7 | 364 | 173 | MS, IP, RSPd | 0.037 | 54, 0.339 |
| S4 threshold 0.9 | 279 | 155 | none | 0.058 | 45, 0.418 |
| S5 50/50 + left blocks | 286 | 152 | RSPd | 0.016 | 55, 0.042 |
| S5 50/50 + right blocks | 268 | 151 | none | 0.159 | 54, 0.339 |
| S6 pseudo-session null | 344 | 168 | APN, IRN, AId, RSPd, LSr | 0.027 | 63, 0.135 |
| S7 K = 4 | 195 | 127 | MD | 0.009 | 13, 0.848 |
| S9 + right-camera ME, licks | 336 | 167 | none | 0.157 | 39, 0.764 |
| S10 wheel only | 360 | 174 | none | 0.080 | 53, 0.592 |

**Which analyses produced significant regions.** Five of the ten IBL sensitivity runs found at least one region with q < 0.05: S1, S4 at 0.7, S5-left, S6 and S7. The regions differed between runs. Separately, the pooled IBL analysis used only for H3 (A10) found one significant pool, MB (q = 0.009).

**RSPd.** RSPd was the most consistent region. It ranked first in the primary, S5-left and S9 analyses, and passed correction in S1, S4 (0.7), S5-left and S6, with effects of +0.06 to +0.10. It failed in S5-right (q = 0.41), so by the pre-registered S5 rule **no region survived S5**.

**MRN.** MRN passed only in S1. In the primary analysis its z was −∞ (Section 3.2).

**Trial number and pupil (S3).** Adding trial number and pupil reduced the mean pair effect from 0.031 to 0.012 and raised the covariate-only AUC to 0.819. Much of what the neurons share with the labels is thus also shared with time in session and pupil-linked arousal.

### 3.4 H2: midbrain/frontal regions are not more informative than primary sensory cortex

Twelve Group-A and eight Group-B regions passed inclusion. Their median effects were almost identical: 0.031 for Group A and 0.032 for Group B (U = 44, one-sided p = 0.633). **H2 was not supported.** Across sensitivity analyses, p < 0.05 occurred only in S5-left (p = 0.042, with 6 Group-B regions); in all others p ≥ 0.135. Under K = 4 the direction reversed (median A 0.038, median B 0.062).

### 3.5 Steinmetz et al. (2019)

**Donor null (confirmatory).** Twenty-three Steinmetz sessions (9 mice) met the inclusion rule; 5 had no donor from another mouse. The donor-null analysis therefore used 18 sessions, 176 pairs and 24 regions. **No Steinmetz region passed correction** in the primary analysis, in S8 (31 sessions, 34 regions; smallest q = 0.099, MOs) or in S2 (11 sessions, 13 regions). With a median of 2 donors per session, this analysis had little power: 13 of 24 regions had z = −∞.

**Simulated-label null (A12, additional).** With this null, 22 of 31 regions passed correction in the primary analysis, 13 of 36 in S8 and 21 of 27 in S2. The largest effects were in the thalamic (+0.166) and midbrain (+0.132) pools. These numbers should be read with care (Section 4).

**Table 3.** Steinmetz region-level results. Sources: `results/region_summary_ST_*.json`, `results/decode/ST_*/sessions.csv`.

| Analysis | Null | Sessions | Regions | Regions with q < 0.05 | Mean pair effect |
|---|---|---|---|---|---|
| Primary | donor (median 2 donors) | 18 | 24 | 0 | 0.079 |
| Primary | simulated (A12) | 23 | 31 | 22 | 0.108 |
| S8 | donor (median 8) | 31 | 34 | 0 | 0.094 |
| S8 | simulated (A12) | 32 | 36 | 13 | 0.063 |
| S2 | donor (median 1) | 11 | 13 | 0 | 0.078 |
| S2 | simulated (A12) | 21 | 27 | 21 | 0.119 |
| S9 (+ licks) | donor | 18 | 24 | 0 | 0.072 |
| S3 (+ trial number, pupil) | donor | 18 | 24 | 0 | 0.028 |

### 3.6 H3: IBL and Steinmetz region effects do not agree

**Confirmatory test.** Over the 24 regions included in both the IBL primary analysis and the Steinmetz primary (donor-null) analysis (16 Beryl regions + 8 pools), Spearman ρ = −0.20 (one-sided permutation p = 0.83). **H3 was not supported.**

**All variants.** No H3 variant showed a positive association (Table 4, Fig. 4). ρ ranged from −0.58 to +0.16 and all p ≥ 0.28. Every comparison had at least 10 shared regions, so none falls under the pre-registered "underpowered" rule.

**Table 4.** H3: Spearman ρ between IBL and Steinmetz region effects, with one-sided permutation p (10,000 permutations). "All" = Beryl + pooled regions (confirmatory set, A11); "Beryl" = Beryl regions only. "Additional" rows were not named as H3 tests in the pre-registration; S9 and S3 rows compare the Steinmetz S9/S3 effects with the IBL *primary* effects. Source: `results/h3_summary.json`.

| Steinmetz analysis | Status | n (all) | ρ (all) | p (all) | n (Beryl) | ρ (Beryl) | p (Beryl) |
|---|---|---|---|---|---|---|---|
| **Primary (donor null)** | confirmatory | 24 | −0.200 | 0.831 | 16 | −0.132 | 0.693 |
| S8 (donor) | pre-registered variant | 34 | −0.352 | 0.981 | 24 | −0.581 | 0.999 |
| S2 (donor) | pre-registered variant | 13 | −0.357 | 0.887 | 10 | −0.333 | 0.830 |
| Primary (simulated null) | additional (A12) | 31 | −0.266 | 0.926 | 22 | −0.331 | 0.933 |
| S8 (simulated) | additional (A12) | 36 | −0.155 | 0.818 | 26 | −0.203 | 0.848 |
| S2 (simulated) | additional (A12) | 27 | −0.196 | 0.841 | 20 | −0.194 | 0.802 |
| S9 (donor) | additional | 24 | −0.076 | 0.648 | 16 | −0.041 | 0.570 |
| S3 (donor) | additional | 24 | 0.046 | 0.407 | 16 | 0.156 | 0.281 |

![Figure 4](../results/figures/h3_ibl_vs_steinmetz.png)

**Figure 4.** IBL vs Steinmetz region effect sizes. (A) Confirmatory H3 set, 16 Beryl regions plus 8 A10 pooled labels (*): ρ = −0.20, one-sided permutation p = 0.83. (B) Beryl regions only: ρ = −0.13, p = 0.69, 16 regions. (C) ρ for all eight Steinmetz analyses, fine + pooled and Beryl-only; none is positive and significant. Pooled labels share units with their Beryl children, so panel A points are not independent.

## 4. Discussion

**Main finding.** With block prior and movement regressed out, and with a null that keeps slow label structure, we found no region whose pre-stimulus activity decoded GLM-HMM engagement after FDR correction in the pre-registered analysis. The region ranking did not replicate across labs, and the predicted midbrain/frontal advantage over sensory cortex did not appear.

**What the null result does and does not mean.** It is not evidence that engagement is invisible in pre-stimulus activity. Real AUCs averaged 0.67 and most regions had small positive effects over the null. But the null itself averaged 0.64, and covariates alone reached about 0.73. Most of what pre-stimulus activity shares with the labels is therefore also shared with slow drift, the block prior and movement. What is left is small relative to session-to-session variability.

**Labels and aggregation.** Two more factors weaken the test.
- The labels are model-dependent. K = 3 and K = 4 labels agree only moderately (κ = 0.55), and 42% of K = 3 "disengaged" trials are engaged-type under K = 4 (cf. [7]). The only region to pass correction in the S7 analysis (MD) did so with the cleaner K = 4 contrast.
- The pre-registered Stouffer rule assigns z = −∞ to any region with one session at p = 1. This removed many well-sampled regions, including MRN, from contention.

A future pre-registered study could use K = 4 labels and an aggregation that handles p = 1 (for example (1 + #)/(2 + n), or a mean-z rule) to test MD and RSPd as specific hypotheses.

**RSPd.** Dorsal retrosplenial cortex was the most consistent region across analyses. But it never passed in the primary analysis and failed the pre-registered S5 survival rule, so we treat it as a candidate, not a finding. The midbrain reticular formation, which motivated part of Group A, has recently been studied in contextual control of perceptual decisions [13]. In our data MRN passed only in the block-aware analysis, and its primary statistic was undefined (z = −∞).

**Cross-lab replication.** The H3 failure has several possible causes that this design cannot separate:
- The two "disengaged" states are different behaviours: biased choices in IBL, no-go in Steinmetz.
- The Steinmetz donor null had very few donors.
- Steinmetz disengagement is concentrated at the end of sessions.

**The Steinmetz simulated-label null.** The A12 null found many significant Steinmetz regions, but it is probably anti-conservative. The simulator draws states from a stationary Markov chain, so simulated disengagement is spread across the session, whereas real disengagement piles up at the session end. A decoder that reads slow drift can then beat the simulated null without any engagement signal. Consistent with this, trial number and pupil alone predicted Steinmetz labels with a median covariate-only AUC of 0.88 (Steinmetz S3). We therefore do not interpret the A12 significance as replication of engagement coding.

**Limitations.**
1. IBL and Steinmetz "disengaged" states are different behaviours (biased vs no-go).
2. Engagement labels depend on the number of GLM-HMM states.
3. The session-permutation null is conservative, and the pre-registered Stouffer rule is undefined (−∞) when a session has p = 1.
4. Region effects for small regions rest on few sessions. MS (3 sessions) and MD under K = 4 (9 sessions) are examples.
5. Movement controls are limited to wheel, whisker-pad or face motion energy and licks. Other body movements are not captured.
6. The Steinmetz dataset is small (39 sessions, 10 mice), so the donor null has few donors.
7. Pooled coarse regions (A10) were added after the IBL primary aggregate existed. This affects H3 only, and H3 was null with and without pools.
8. Positive descriptive trends (138/168 positive effects) are not tests.

## 5. Pre-registration, data and code availability

**Pre-registration and amendments.** The pre-registration was committed on 7 December 2026 (commit 14f3621) before any neural data were related to labels. Amendments A1–A12 are dated and were committed before the runs they concern. All changes are logged in `notes/plan_changes.md`.

**Code and results.** Code: github.com/brkh1222-byte/mouse-engagement-brainwide (MIT licence). Derived region-level results and per-session tables are in `results/`. The per-pair decoder outputs and null files are kept on the analysis machine. `paper/verify_results.py` re-derives every test reported here from the committed region-level files. All compute ran on CPU (8-core iMac).

**Data.** IBL data are CC BY 4.0 [1]. Steinmetz data are CC0 [4, 14].

## Use of AI tools

An AI assistant (Claude, Anthropic) helped write the analysis code and ran the computations under the author's supervision and delegated decisions. It also drafted the pre-registration text, which the author reviewed and approved. It drafted this manuscript at the author's request, and checked the references against Crossref, DataCite and publisher records. The author is responsible for checking, understanding and rewriting the text before any submission.

## References

[1] International Brain Laboratory et al. A brain-wide map of neural activity during complex behaviour. *Nature* 645, 177–191 (2025). doi:10.1038/s41586-025-09235-0

[2] Findling, C., Hubert, F., International Brain Laboratory et al. Brain-wide representations of prior information in mouse decision-making. *Nature* 645, 192–200 (2025). doi:10.1038/s41586-025-09226-1

[3] Ashwood, Z. C., Roy, N. A., Stone, I. R., The International Brain Laboratory, Urai, A. E., Churchland, A. K., Pouget, A. & Pillow, J. W. Mice alternate between discrete strategies during perceptual decision-making. *Nat. Neurosci.* 25, 201–212 (2022). doi:10.1038/s41593-021-01007-z

[4] Steinmetz, N. A., Zatka-Haas, P., Carandini, M. & Harris, K. D. Distributed coding of choice, action and engagement across the mouse brain. *Nature* 576, 266–273 (2019). doi:10.1038/s41586-019-1787-x

[5] Stringer, C., Pachitariu, M., Steinmetz, N., Reddy, C. B., Carandini, M. & Harris, K. D. Spontaneous behaviors drive multidimensional, brainwide activity. *Science* 364, eaav7893 (2019). doi:10.1126/science.aav7893

[6] Yin, C., Melin, M. D., Rojas-Bowe, G., Sun, X. R., Couto, J., Gluf, S., Kostiuk, A., Musall, S. & Churchland, A. K. Spontaneous movements and their relationship to neural activity fluctuate with latent engagement states. *Neuron* 113, 3048–3063.e5 (2025). doi:10.1016/j.neuron.2025.06.001

[7] Mohammadi, Z., Ashwood, Z. C., The International Brain Laboratory & Pillow, J. W. Identifying the factors governing internal state switches during nonstationary sensory decision-making. *Nat. Commun.* 16, 11684 (2025). doi:10.1038/s41467-025-66738-0

[8] The International Brain Laboratory et al. Standardized and reproducible measurement of decision-making in mice. *eLife* 10, e63711 (2021). doi:10.7554/eLife.63711

[9] Harris, K. D. Nonsense correlations in neuroscience. *bioRxiv* (2020). doi:10.1101/2020.11.29.402719

[10] Benjamini, Y. & Hochberg, Y. Controlling the false discovery rate: a practical and powerful approach to multiple testing. *J. R. Stat. Soc. B* 57, 289–300 (1995). doi:10.1111/j.2517-6161.1995.tb02031.x

[11] Pedregosa, F. et al. Scikit-learn: machine learning in Python. *J. Mach. Learn. Res.* 12, 2825–2830 (2011).

[12] Wang, Q. et al. The Allen Mouse Brain Common Coordinate Framework: a 3D reference atlas. *Cell* 181, 936–953.e20 (2020). doi:10.1016/j.cell.2020.04.007

[13] Shaker, J. R., Schroeter, J. N., Birman, D. & Steinmetz, N. A. The midbrain reticular formation in contextual control of perceptual decisions. *Neuron* 114, 3459–3479.e15 (2026). doi:10.1016/j.neuron.2026.04.003 *(bibliographic record verified; abstract not accessed)*

[14] Steinmetz, N., Zatka-Haas, P., Carandini, M. & Harris, K. Distributed coding of choice, action and engagement across the mouse brain (dataset). DANDI Archive, dandiset 000017, version 0.240329.1926 (2024). doi:10.48324/dandi.000017/0.240329.1926 *(the analysis streamed the draft version in December 2026)*
