# Number provenance for `paper/draft_paper_ai.md` and `paper/notes.md`

Every number in the AI-drafted manuscript, with its source. Paths are relative to the repository root.
"VR" = `paper/verify_results_output.txt`, made by `python3 paper/verify_results.py` (standard library
only; re-derives region p, BH q, significant-region lists, H2 exact p, H3 ρ, session and mouse counts and
z = −∞ counts from the committed files, and asserts that they match the stored values).
Design parameters (windows, thresholds, priors, group lists) come from the pre-registration or amendments,
not from results, and are marked as such. Rounding: 3 decimals unless the source shows fewer.

## Data and behaviour (Methods 2.1–2.2; notes §0)

| Number in text | Value | Source (file → field) |
|---|---|---|
| IBL sessions / mice | 459 / 139 | `results/glmhmm_summary.json` → n_sessions, n_mice |
| IBL probe insertions | 699 | prereg §2 (counted from the database before registration; not in results/) |
| IBL GLM-HMM trials | 294,938 | `results/glmhmm_summary.json` → n_trials |
| Engaged stimulus weight | 8.53 | `glmhmm_summary.json` → global_W.engaged.stimulus (8.534) |
| Biased stimulus weights | 1.76 / 1.78 | global_W.biased_left.stimulus 1.763; biased_right.stimulus 1.778 |
| Biased bias weights | −1.77 / +1.79 | global_W.biased_left.bias −1.77; biased_right.bias 1.787 |
| Dwell times | 29.6 / 17.6 / 17.6 | expected_dwell_trials |
| Label fractions | 53.7 / 17.7 / 28.6% | label_fractions (0.5367 / 0.1772 / 0.286) |
| Sessions passing 20/20 (behaviour only) | 368 | sessions_meeting_inclusion_rule |
| Block-aware 20/20 | 366 | `glmhmm_summary_block.json` → sessions_meeting_inclusion_rule |
| Biased-state fraction by block | 0.204/0.098; 0.086/0.161 | `glmhmm_summary.json` → state_by_block_rowfrac |
| Same, block-aware | 0.171/0.136; 0.094/0.115 | `glmhmm_summary_block.json` → state_by_block_rowfrac |
| Held-out gain K=2/3/4 (IBL) | 0.057 / 0.084 / 0.095 | `results/glmhmm_cv.csv`, mean of 5 folds (VR, last section) |
| Held-out gain K=2/3/4 (Steinmetz) | 0.180 / 0.191 / 0.216 | `results/steinmetz_glmhmm_cv.csv`, mean of 5 folds (VR) |
| κ K=3 vs K=4; n trials | 0.551 (0.55); 190,609 | `glmhmm_summary_k4.json` → cohen_kappa_k3_vs_k4_on_trials_labelled_in_both, n_trials_labelled_in_both |
| K=3 disengaged → K=4 engaged | 42% (22,069 / 52,269); 55% of those labelled under K=4 | `glmhmm_summary_k4.json` → label_crosstab_k3_rows_vs_k4_cols.disengaged (VR, "K=3 'disengaged'") |
| K=4 sessions passing 20/20 | 215 | `glmhmm_summary_k4.json` → sessions_meeting_inclusion_rule_k4 |
| Steinmetz sessions / mice / trials | 39 / 10 / 10,050 | `results/steinmetz_glmhmm_summary.json` → n_sessions, n_mice, n_trials |
| Steinmetz state accuracy | 82% / 68% / 21% (82.1 / 67.5 / 21.1) | steinmetz_glmhmm_summary.json → accuracy_by_state |
| Steinmetz state 2 no-go rate | 80% (0.802) | → nogo_rate_by_state["2"] |
| Steinmetz occupancy | 57% / 28% / 15% | → occupancy_argmax |
| Excluded trials labelled disengaged | 99.4% | → disengaged_fraction_by_included_flag.false (0.994) |
| Steinmetz units with a coarse label | "about a fifth" (19.9%) | `preregistration/amendments.md` A10-list (6,765 / 33,997; from the feature extraction, not in results/) |
| 13 pooled labels | 13 | `results/region_pooling_A10.csv`; `region_summary_A10_pooled.json` → n_regions_included |

## Design parameters (Methods 2.3–2.8)

| Number | Source |
|---|---|
| Window [−0.4, −0.1] s; thresholds 0.8/0.2; 20/20 trials; ≥ 5 units; ≥ 3 sessions; q = 0.05; up to 200 donors; 5 outer / 3 inner folds; 13 C values 10⁻³–10³; σ = 2, α = 2; 10,000 permutations; < 8 shared regions rule | `preregistration/prereg.md` §3–§7 |
| Group A / B lists | prereg §1 |
| S4 thresholds 0.7 / 0.9; S2 ≥ 3 misses | prereg §3, §8 |
| A12: 200 simulated sequences; minimum session p ≈ 0.33 | amendments A12 |
| Median 2 donors (Steinmetz primary) | `results/decode/ST_primary/sessions.csv` → n_donors over done sessions (VR "Session tables"); also A12 |
| 22 IBL sessions without left-camera motion energy | `results/decode/primary/sessions.csv` → reason (VR) |

## H1 and S7 (Results 3.1, Table 1, abstract)

| Number | Value | Source |
|---|---|---|
| Sessions done / mice | 344 / 118 | `results/decode/primary/sessions.csv` (status = done; VR) |
| Skip reasons | 90 / 22 / 3 (total 115) | same file, `reason` (VR) |
| Sessions with no donor | 2 | same file, n_donors = 0 (VR) |
| Sessions scored | 342 | `results/region_summary.json` → n_sessions |
| Pairs | 1,880 | region_summary.json → n_pairs |
| Regions (any / included) | 233 / 168 | → n_regions_any / n_regions_included |
| Regions with q < 0.05 | 0 | → n_significant; re-derived in VR |
| Min q; RSPd and MS values | 0.181; RSPd n 16, z 3.04, effect 0.086; MS n 3, z 2.86, effect 0.200 | `results/region_effects.csv` rows RSPd, MS → q_fdr, n_sessions, stouffer_z, effect (VR) |
| Table 1 rows (primary and S7) | as printed | `region_effects.csv`, `region_effects_S7_k4.csv` (VR "Manuscript Table 1") |
| Uncorrected p < 0.05 | 28 | `region_effects.csv` p_region < 0.05 among included (VR) |
| Positive mean effect | 138 / 168 | `region_effects.csv` effect > 0 among included (VR) |
| Mean pair AUC / null median / effect | 0.668 / 0.636 / 0.031 | region_summary.json → mean_pair_auc, mean_pair_null_median, mean_pair_effect |
| Covariate-only AUC | 0.729 (≈ 0.73) | median over included regions of `region_effects.csv` mean_cov_only_auc (VR) |
| S7 sessions / mice / regions | 195 / 90 / 127 | `region_summary_S7_k4.json` → n_sessions, n_regions_included; mice from `decode/S7_k4/sessions.csv` (VR) |
| MD under S7 | n 9, mice 8, z 3.80, q 0.009, effect 0.146 ± 0.019, AUC 0.818 vs 0.672 | `region_effects_S7_k4.csv` row MD (VR "SIG MD") |
| MD in primary | q 0.238, effect 0.054, n 14, z 1.91 | `region_effects.csv` row MD (VR) |

## z = −∞ (Results 3.2, notes §5)

| Number | Value | Source |
|---|---|---|
| Primary regions with z = −∞ | 26 / 168; pairs 558 / 1,787 | `region_effects.csv` stouffer_z = −inf among included (VR) |
| Largest affected | MRN 74, CA1 67, CP 49, DG 48, CA3 33, PAG 30 | same (VR) |
| Range across IBL runs | 17–27 | VR, each IBL analysis except A10_pooled (S6 17, S1 and S4_0.7 27) |
| Steinmetz primary | 13 / 24 | `region_effects_ST_primary.csv` (VR) |

## Sensitivity analyses (Table 2, Results 3.3)

| Number | Source |
|---|---|
| Sessions, regions, significant regions, min q, H2 U and p for every row | `results/region_summary_<analysis>.json` → n_sessions, n_regions_included, significant_regions, H2.U, H2.p; min q from `region_effects_<analysis>.csv` (VR, one section per analysis) |
| RSPd q per analysis (e.g. S5-right 0.414 ≈ 0.41) and effects 0.063–0.101 | VR "q across IBL analyses, RSPd" and the "SIG RSPd" lines |
| 5 of 10 runs with ≥ 1 significant region | VR "IBL sensitivity runs (of 10)" |
| No region survives S5 | VR "S5 rule (A8)" |
| MB pool q 0.009 (114 sessions, effect 0.033); TH pool q 0.071 | `region_effects_A10_pooled.csv` (VR "A10_pooled") |
| S3 mean pair effect 0.012; covariate-only 0.819 | `region_summary_S3_trialnum_pupil.json` → mean_pair_effect; VR median mean_cov_only_auc |

## H2 (Results 3.4)

| Number | Value | Source |
|---|---|---|
| n_A / n_B | 12 / 8 | `region_summary.json` → H2.n_A, H2.n_B |
| Medians | 0.031 / 0.032 | → H2.median_A, H2.median_B |
| U, p | 44, 0.633 | → H2.U, H2.p; exact p re-derived in VR (0.6328); normal approximation 0.636 in VR |
| Group regions included | listed in notes §1 | VR "A:" / "B:" lines under primary |
| S5-left p 0.042, n_B 6; others ≥ 0.135 | | `region_summary_S5_left.json` → H2; minimum of the other H2.p values (S6 0.135) |
| S7 medians 0.038 / 0.062 | | `region_summary_S7_k4.json` → H2.median_A / median_B |

## Steinmetz (Results 3.5, Table 3)

| Number | Source |
|---|---|
| 23 sessions (9 mice), 5 with no donor, 18 used | `results/decode/ST_primary/sessions.csv` (VR) |
| Sessions / regions / significant / mean pair effect per row of Table 3 | `results/region_summary_ST_<analysis>.json` → n_sessions, n_regions_included, n_significant, mean_pair_effect |
| Donor medians 2 / 8 / 1 | `results/decode/ST_*/sessions.csv` → n_donors (VR) |
| ST_S8 min q 0.099 (MOs) | `region_effects_ST_S8.csv` (VR) |
| ST_S2: 21 done, 10 without donor, 11 used | `decode/ST_S2/sessions.csv` (VR) |
| Pool effects 0.166 (TH), 0.132 (MB) under A12 | `region_effects_ST_primary_pseudo.csv` rows pool:TH, pool:MB (VR) |
| Steinmetz S3 covariate-only AUC 0.877 (≈ 0.88) | median over included regions of `region_effects_ST_S3.csv` mean_cov_only_auc (VR) |

## H3 (Results 3.6, Table 4, abstract)

| Number | Source |
|---|---|
| Every n, ρ, p in Table 4 | `results/h3_summary.json` → <analysis>.all / .beryl_only → n_shared, rho, p_perm_one_sided. ρ re-derived from `results/h3_pairs.csv` in VR; independent permutation p agrees within Monte-Carlo error |
| 24 shared = 16 Beryl + 8 pools | h3_summary.json → ST_primary.all.regions |
| Range ρ −0.58 to +0.16; p ≥ 0.28 | VR "range over all 16 H3 tests" (−0.581, 0.156; min p 0.281) |
| Minimum shared regions 10 | h3_summary.json → ST_S2.beryl_only.n_shared |

## Not from results/ (stated as such)

- Commit hashes (14f3621 etc.): `git log`.
- Dates of amendments: `preregistration/amendments.md`.
- Reference metadata: Crossref / DataCite / JMLR (checked 2026-12-15).

## Preprint (paper/main.tex)

`paper/main.tex` takes every result number from `paper/results_macros.tex`, which
`paper/fill_results.py` writes from the files listed above (one macro per number; tables as macro rows).
The script derives the same counts as `verify_results.py` (included regions, q < 0.05, z = −∞, session
and mouse counts from `results/decode/*/sessions.csv`). Two numbers are new in the preprint and come
from `results/exploratory/posthoc_checks.json` → E1_minus_inf_veto.primary: the median number of
sessions of vetoed regions (14.5) and of the other regions (6); and E5 → S7_k4 (ρ = 0.44, n = 125,
Fig. 3C, also printed in the figure).

## Added 2026-12-17: amendment A13 and its checks

| Numbers in the paper | Source |
|---|---|
| A13 regions, z, q, effects; Table 2 | `results/region_effects*_A13.csv` (`src/run_a13.py`) |
| Registered results next to A13 | `results/region_effects*.csv` |
| False-positive rate of A13 (3.8%, 50,000 repeats); smallest q under the three other session p-values (0.060 to 0.087); MD and Steinmetz S8 under them | `results/exploratory/a13_calibration.json` (`src/a13_calibration.py`) |
