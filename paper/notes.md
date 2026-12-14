# Results notes (T5.1): bullets only, not paper text

These are raw result bullets for the student to work from. Compiled by Claude on 2026-12-15 from the
committed result files. **The student writes the paper personally** (CLAUDE.md); an AI-drafted
manuscript exists at the student's explicit request (`paper/draft_paper_ai.md`), marked as such.
"PC n" = item n in `notes/plan_changes.md`; "A n" = amendment n in `preregistration/amendments.md`.
Every number below is traced in `paper/numbers_provenance.md`. Derived numbers (q-values recomputed,
counts, H2 exact p, z = −inf counts) come from `paper/verify_results.py` → `paper/verify_results_output.txt`.

## 0. Setup facts
- IBL Brain-Wide Map: 459 sessions, 139 mice, 294,938 trials in the GLM-HMM (`results/glmhmm_summary.json`).
- Steinmetz 2019 (DANDI 000017): 39 sessions, 10 mice, 10,050 trials (`results/steinmetz_glmhmm_summary.json`).
- Behaviour-only results were known before the prereg (prereg §0, §3). The neural data had not been related to labels before then.
- IBL 3-state GLM-HMM (Ashwood design):
  - global stimulus weights: engaged 8.53, biased-left 1.76, biased-right 1.78;
  - bias weights: −1.77 and +1.79;
  - dwell times 29.6 / 17.6 / 17.6 trials;
  - labels 53.7% engaged, 17.7% disengaged, 28.6% unlabelled;
  - 368/459 sessions pass the 20/20 rule (behaviour only).
- Held-out gain over K=1, IBL: K=2 0.057, K=3 0.084, K=4 0.095 bits/trial. Steinmetz: K=2 0.180, K=3 0.191, K=4 0.216 bits/trial (5-fold means).
- Biased states follow the block (rows = state, fraction in left vs right blocks): biased-left 0.204 vs 0.098; biased-right 0.086 vs 0.161.
  - In the block-aware model: 0.171 vs 0.136 and 0.094 vs 0.115.
- K=4 vs K=3 labels: κ = 0.551 on 190,609 trials.
  - 22,069 of the 52,269 K=3 "disengaged" trials are "engaged" under K=4 (42%). PC 19 / methods_explained §7 say "about 55%". That figure is the share among trials labelled under K=4: 22,069 / (22,069 + 17,785) = 55%. Both numbers are correct; the paper must say which denominator it uses.
  - 215 sessions pass 20/20 under K=4.
- Steinmetz 3-choice GLM-HMM:
  - state 0 (engaged): 82.1% correct, 57% of trials (argmax);
  - state 1: 67.5% correct, 28%;
  - state 2 (no-go): 21.1% correct, 80.2% no-go, 15%;
  - 99.4% of `included == False` trials are labelled disengaged.

## 1. FROZEN / CONFIRMATORY results (prereg §7, applied exactly)
- **IBL primary decode:**
  - 459 sessions attempted, 344 done (118 mice). Skipped: 90 failed 20/20 on usable trials, 22 had no left-camera motion energy, 3 had no region with ≥ 5 units.
  - 2 done sessions had no qualifying donor, so 342 sessions contribute (A6).
  - 1,880 region × session pairs; 233 regions; 168 included (≥ 3 sessions).
- **H1: NOT SUPPORTED.** 0 of 168 regions have q < 0.05. The smallest q is 0.181, shared by RSPd (16 sessions, z = 3.04, effect +0.086) and MS (3 sessions, z = 2.86, effect +0.200).
  - 28 regions have uncorrected p < 0.05.
  - Mean over pairs: real AUC 0.668, null median 0.636, effect +0.031.
  - Descriptively, 138/168 regions have a positive mean effect. No test was pre-registered for this, and regions share sessions.
  - Covariate-only AUC (block + wheel + left-camera motion energy, no neurons): median over regions of the region mean = 0.729.
- **S7 (K=4 labels), reported next to H1 as pre-registered:**
  - 195 sessions (90 mice), 127 regions;
  - **1 region significant: MD** (mediodorsal thalamus): 9 sessions, 8 mice, z = 3.80, q = 0.009, effect +0.146 ± 0.019 SEM;
  - MD in the primary analysis: q = 0.238, effect +0.054.
  - So H1 holds under K=4 labels (one region) but not under the primary K=3 labels.
- **H2 (directional, exploratory by prereg §1): NOT SUPPORTED.**
  - One-sided Mann–Whitney U = 44, n_A = 12, n_B = 8, p = 0.633 (exact).
  - Median effect: Group A 0.031, Group B 0.032.
  - Group A regions included: ACAd ACAv APN ILA MOp MOs MRN ORBl PAG PL SCm SCs (not ORBm, ORBvl).
  - Group B: AUDp SSp-bfd SSp-ll SSp-m SSp-tr SSp-ul SSp-un VISp (not SSp-n).
- **H3: NOT SUPPORTED** (confirmatory = ST_primary, Beryl + pooled regions, A11).
  - 24 shared regions, Spearman ρ = −0.200, one-sided permutation p = 0.831.
  - Beryl only: 16 regions, ρ = −0.132, p = 0.693.
  - Pre-registered variants: S8 ρ = −0.352 (p = 0.981; Beryl only −0.581, p = 0.999); S2 ρ = −0.357 (p = 0.887; Beryl only −0.333, p = 0.830).
  - No H3 comparison has fewer than 8 shared regions (minimum 10), so none is "underpowered" by the §7 rule.
  - Over all 16 H3 tests (8 Steinmetz analyses × 2 region sets): ρ from −0.581 to +0.156; all p ≥ 0.281.
  - Limitation that must be stated: IBL "disengaged" = biased states, Steinmetz "disengaged" = no-go state (prereg §3).
- **Steinmetz region-level, donor null (pre-registered, confirmatory per A12): 0 significant regions in ST_primary, ST_S8 and ST_S2.**
  - ST_primary: 23 sessions qualify (9 mice). 5 have no donor, so 18 sessions, 176 pairs, 24 included regions. Donors per session median 2 (0–5), so the smallest session p ≈ 0.33.
  - ST_S8: 31 sessions with donors, 34 regions, minimum q 0.099 (MOs).
  - ST_S2: 11 sessions with donors, 13 regions.

## 2. Pre-registered sensitivity analyses (all reported; IBL q < 0.05 regions and H2)

| analysis | sessions scored | regions incl. | q < 0.05 regions | min q | H2 U, p |
|---|---|---|---|---|---|
| primary | 342 | 168 | none | 0.181 | 44, 0.633 |
| S1 block-aware labels | 342 | 164 | RSPd (0.036), MRN (0.036) | 0.036 | 53, 0.192 |
| S3 + trial number, pupil | 331 | 167 | none | 0.076 | 62, 0.153 |
| S4 threshold 0.7 | 364 | 173 | MS, IP, RSPd (all 0.037) | 0.037 | 54, 0.339 |
| S4 threshold 0.9 | 279 | 155 | none | 0.058 | 45, 0.418 |
| S5 left side | 286 | 152 | RSPd (0.016) | 0.016 | 55, **0.042** |
| S5 right side | 268 | 151 | none | 0.159 | 54, 0.339 |
| S6 pseudo-session null | 344 | 168 | APN (0.027), IRN, AId, RSPd, LSr (0.041) | 0.027 | 63, 0.135 |
| S7 K=4 | 195 | 127 | MD (0.009) | 0.009 | 13, 0.848 |
| S9 + right-camera ME, licks | 336 | 167 | none | 0.157 | 39, 0.764 |
| S10 wheel only | 360 | 174 | none | 0.080 | 53, 0.592 |

- **S5 rule (A8): no region survives** (significant in both S5_left and S5_right). RSPd: q = 0.016 left vs 0.414 right.
- RSPd (dorsal retrosplenial cortex) is the most consistent region.
  - It is the top region in primary (q 0.181), S5_left and S9.
  - It is significant in 4 of the 10 IBL sensitivity runs (S1, S4_0.7, S5_left, S6), but not in primary, S3, S4_0.9, S5_right, S7, S9 or S10.
  - Its effect is about +0.06 to +0.10 AUC in those runs.
- MRN is significant only in S1. In primary, MRN has z = −inf (see §5).
- H2 holds only in S5_left (p = 0.042, n_B = 6). In every other IBL run p ≥ 0.135. S7 points the other way (median B 0.062 > A 0.038).
- S3 (trial number and pupil added) shrinks the mean pair effect from 0.031 to 0.012. The covariate-only AUC rises to 0.819 (median over regions).
- Steinmetz S8 and S2 (H3 variants): see section 1.

## 2b. Amendment analyses (pre-specified before their runs; not in the original prereg)
- **A10 / A10-list pooled IBL regions** (only for H3):
  - 275 sessions, 521 pairs, 13 pools;
  - MB pool q = 0.009 (114 sessions, effect +0.033); TH pool q = 0.071.
  - Not used for H1 (A10: H1/H2 stay on Beryl regions).
- **A12 simulated-label ("pseudo") null for Steinmetz** (an addition; the donor null stays confirmatory):
  - ST_primary_pseudo: 23 sessions, 31 regions, **22 significant**. Largest effects: pool:TH +0.166, pool:MB +0.132, pool:CA +0.103, CA1, LGd, MRN, MOs, ...
  - ST_S8_pseudo: 13 of 36 significant.
  - ST_S2_pseudo: 21 of 27 significant.
  - H3 with these effects: ρ = −0.266 / −0.155 / −0.196 (p 0.93 / 0.82 / 0.84).
  - **Caution:** the simulator uses a stationary HMM, so simulated disengagement is not concentrated at the end of the session. Real Steinmetz disengagement is (99.4% of `included == False` trials are labelled disengaged).
    - A drift-only decoder can therefore beat this null.
    - ST_S3 (trial number + pupil, donor null) has a covariate-only AUC median of 0.877, i.e. time-in-session predicts Steinmetz engagement strongly.
    - The A12 significance may reflect slow drift rather than engagement. This is an interpretation, not a test.
- **ST_S9 and ST_S3** (Steinmetz versions of S9 and S3; A11): donor null, 0 significant regions each.
  - In h3.py these Steinmetz effects are compared with the IBL *primary* effects, not with IBL S9/S3.
  - These H3 rows were not named in the prereg. Report them as additional and descriptive.

## 3. EXPLORATORY / descriptive (no pre-registered test)
- Positive mean effect in 138/168 IBL regions (primary).
- The minimum q coincides for RSPd and MS because of BH monotonicity.
- Steinmetz donor-null mean pair effect is +0.079 (ST_primary), larger than IBL's +0.031. But Steinmetz null medians rest on about 2 donors per session.
- The "next to H1" reading (S7): MD is significant under K=4 only. K=4 removes the "engaged but block-biased" trials from "disengaged", so this is the cleaner engagement contrast. But it is 9 sessions, and S7 was a sensitivity analysis, so it does not replace H1.

## 4. Deviations and clarifications (all logged)
- Before the prereg (PC 1–27):
  - Python 3.14 venv instead of conda 3.11 (PC 1);
  - own numpy GLM-HMM instead of `ssm` (PC 2; recovery test 94%);
  - 3-choice Steinmetz GLM-HMM (PC 7);
  - trial-table revision 2025-03-03 instead of the BWM "before 2024-07-10" version (PC 26, prereg §2).
- A1–A7: implementation clarifications (donor alignment, donor pool, trial-level missing covariates, 20/20 on usable trials, decoder details, effect/p definitions, first-movement exclusion 3.2% of trials).
- A8: S5 run as two halves, with a survival rule requiring both.
- A9: S6 simulator uses the stationary distribution as initial state; 99.89% label agreement in a 60-session check.
- A10 / A10-list: **deviation**. Coarse Steinmetz labels are pooled (13 pools; additive; smallest-pool rule). Used only for H3.
  - Timing caveat: `region_summary.json` existed and had been accessed before the list was fixed. Recorded honestly in A10-list.
- A11: Steinmetz details. No-go trials kept; no first-movement exclusion; labels by state index; the S2 cut-off read literally.
- A12: **addition**. Simulated-label null for Steinmetz, because donors are scarce (median 2 per session).
- Sessions with no qualifying donor get no p-value (A6):
  - IBL primary: 2 sessions;
  - ST_primary: 5 of 23; ST_S2: 10 of 21; ST_S8: 1 of 32.
- H2 p-value: scipy's default exact Mann–Whitney (no ties). The prereg does not name exact vs asymptotic; the normal approximation gives 0.636 vs 0.633 exact.
- Steinmetz data were streamed from the DANDI **draft** version of 000017 (`src/steinmetz.py`), not a published version. Cite the published version (doi:10.48324/dandi.000017/0.240329.1926) and say that the draft was accessed in December 2026.

## 5. Issues found while drafting (the student must read these)
- **Stouffer z = −inf.** Session p = (1 + #null ≥ real)/(1 + n_null) can equal 1. Then Φ⁻¹(1 − p) = −∞, and a single such session makes the whole region's z = −∞, p = 1, q = 1. This follows the prereg formula literally.
  - IBL primary: **26 of 168 included regions** (558 of 1,787 included pairs) have z = −∞. They include the most heavily sampled regions: MRN (74 sessions), CA1 (67), CP (49), DG (48), CA3 (33) and PAG (30).
  - So these regions could not reach significance in the primary analysis, however large their other sessions' effects were.
  - The same happens in every analysis: 17–27 regions per IBL run, and 13/24 regions in ST_primary.
  - It biases H1 against well-sampled regions. **H2 and H3 are not affected**, because they use effect sizes.
  - The per-pair files needed for any re-aggregation (e.g. p = (1 + #≥)/(2 + n), or Fisher/mean-z) are on iMac A, not in git.
  - Any fix is a post-hoc deviation. It would need a dated amendment and must be reported as exploratory.
- `notes/plan_changes.md` PC 34 says the primary decode covered "348 sessions". `results/decode/primary/sessions.csv` shows 344 done sessions, and `region_summary.json` has 342 sessions with a scored pair. Use 344 / 342.
- `results/steinmetz_glmhmm_summary.json` field `sessions_meeting_inclusion_rule` = 32. That is the S8-type rule (disengaged = P(state 0) < 0.2). The primary Steinmetz rule gives 23 (prereg §4, A11, ST_primary sessions.csv).
- Steinmetz `region_summary_ST_*.json` files contain an "H2" block (n_B = 1). H2 was pre-registered for IBL only, so do not report these as tests.
- The "~55%" K=3-disengaged → K=4-engaged figure (prereg §3, PC 19) uses as denominator the trials labelled under K=4. Over all K=3-disengaged trials the share is 42% (crosstab in `glmhmm_summary_k4.json`).
- No mentor has been recorded in `preregistration/amendments.md` yet (prereg header says one will be).

## 6. Not done / to do
- Figures T3.3 (brain map) and T4.2 (IBL vs Steinmetz scatter) are being made on another branch: `results/figures/brainmap_engagement.png`, `results/figures/h3_ibl_vs_steinmetz.png`.
- TASKS.md: T1.4, T2.1, T2.2, T3.2, T4.1b and T4.2 still show as open although done. README status still says "Proposal stage". The student should update them.
- Decide whether to add an amendment about the z = −inf property (exploratory re-aggregation on iMac A).
  - *Update 2026-12-15:* done as amendment A13 (mid-p; primary for H1 and all FDR results, registered results reported alongside; see plan_changes #43). Code is ready (`src/run_a13.py`); it has not been run, because the per-pair files from iMac A are not on this machine yet.
- Before submission, re-run the competition check (the `2026_Q2_Melin_et_al` tag).

## 7. Preprint conversion (paper/main.tex, 2026-12-15)
- Every result number in `paper/main.tex` is a macro written by `paper/fill_results.py` into
  `paper/results_macros.tex` from the files in `results/` (same sources as `numbers_provenance.md`).
  Re-run `python3 paper/fill_results.py` after any change to `results/`; it also rewrites
  `paper/biorxiv_abstract.txt` from the LaTeX abstract.
- A13 (post-hoc mid-p correction): `fill_results.py` fills the A13 macros only when
  `results/region_effects_A13.csv`, `results/region_summary_A13.json` and
  `results/h1_h2_summary_A13.json` all exist (other analyses: `region_effects_A13_<analysis>.csv`).
  Until then every A13 number prints as "[TBD: A13 pending]". The A13 code path was compile-tested
  in a scratch copy with invented A13 files (never committed).
- The mid-p formula in Methods, (#null > real + 0.5·#ties + 0.5)/(1 + n_null), is copied from
  `notes/next_steps.md` §2a. Check it against the committed text of amendment A13.
- Ethics wording checked 2026-12-15 against the full texts in Europe PMC:
  IBL 2025 (PMC12408349, Methods: approvals by the UCL AWERB under Home Office licences, the IACUCs of
  Princeton, CSHL, UCLA, U. Washington and UC Berkeley, the NYU University Animal Welfare Committee,
  and DGAV for the Champalimaud Foundation); Steinmetz et al. 2019 (PMC6913580, Methods: "conducted
  according to the UK Animals Scientific Procedures Act (1986) and under personal and project licenses
  released by the Home Office following appropriate ethics review").
- **Correction to the draft:** the DANDI API (2026-12-15) gives the licence of dandiset 000017 as
  CC-BY-4.0, not CC0 as the draft said. The most recent published version is 0.240329.1926.
- Figures in `paper/figures/` are made by `paper/make_figures.py` (runs `src/plot_*.py` unchanged,
  redirects the output; the Steinmetz GLM-HMM and H3 figures get a 2 x 2 panel arrangement for print).
  They show the same data as `results/figures/`.
- Numbers in main.tex that are not results (design or registration facts): 699 probe insertions
  (prereg §2), the smallest attainable Steinmetz session p of about 0.33 (A12), "about a fifth" of
  Steinmetz units with coarse labels (A10-list), window, thresholds and fold counts (prereg).
