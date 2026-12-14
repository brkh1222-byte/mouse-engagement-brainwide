# Next steps (written 2026-12-15 by Claude for the student)

> **Everything in this file is EXPLORATORY and POST-HOC.** It was written after all pre-registered results (H1, H2, H3 and every sensitivity analysis) had been seen. Nothing here changes the confirmatory results. Any follow-up that changes a registered method needs a dated amendment first, and must be reported as a post-hoc deviation.
> The cheap checks quoted below come from `src/exploratory_posthoc.py` → `results/exploratory/posthoc_checks.json` (seconds of CPU, committed results only).

## 1. Where the confirmatory results stand

| Test | Result | Source |
|---|---|---|
| H1 (any IBL region q < 0.05) | **Not supported.** 0 of 168 regions; smallest q = 0.18 (RSPd, MS) | `results/h1_h2_summary.json` |
| S7 (K=4), reported next to H1 | 1 of 127 regions: MD, q = 0.009 (9 sessions) | same |
| H2 (Group A > Group B, one-sided Mann–Whitney) | **Not supported.** U = 44, p = 0.63; n_A = 12, n_B = 8; medians 0.031 vs 0.032 | same |
| H3 (IBL vs Steinmetz Spearman, fine + pooled) | **Not supported.** ρ = −0.20, p = 0.83, 24 shared regions (Beryl only: ρ = −0.13, p = 0.69, 16) | `results/h3_summary.json` |

Sensitivity analyses (figure `results/figures/sensitivity_overview.png`): only RSPd reaches q < 0.05 in more than one analysis (S1, S4 at 0.7, S5-left, S6). No region survives S5 on both block sides. MRN reaches q < 0.05 only in S1.

## 2. Problems found in the results (need the student's decision)

### 2a. The "−inf veto" in the Stouffer step (most important)
* Prereg §7 defines the session p as (1 + #null ≥ real)/(1 + n_null) and the session z as Φ⁻¹(1 − p). When a session's real AUC is at or below every null AUC, p = 1 and z = −∞. One such session sets the whole region to z = −∞ (p_region = 1), however strong its other sessions are. `src/aggregate.py` implements the formula literally.
* **Size of the problem:**
  * IBL primary: 26 of 168 tested regions are vetoed. About 29.5 pairs with p = 1 are expected by chance alone.
  * The vetoed regions are the best-sampled ones: median 14.5 sessions, vs 6 for the others. They include MRN (74 sessions; Group A; q = 0.036 under S1), CA1, CP, DG, VISp, PAG, PL and LSr.
  * RSPd is vetoed under S7.
  * Steinmetz donor null: 13 of 24 tested regions are vetoed in ST_primary, because sessions with 1 donor give p = 0.5 or 1.
* **Effect on H1, judged with a different statistic (no veto):** a one-sample t-test of the per-session effects also finds 0 regions with q < 0.05 in the primary analysis. The smallest q is 0.07 (CP, effect 0.055, 49 sessions). So the veto probably does not flip H1 by itself, but this has not been verified with the registered statistic. H2 and H3 use effect sizes, not z, so the veto does not affect them.
* **Proposed fix (needs an amendment, a deviation, decided by the student):** re-aggregate with a mid-p session value, p = (#null > real + 0.5·#ties + 0.5)/(1 + n_null), which is never 0 or 1. Report it next to the registered result.
  * The registered result stays the confirmatory one.
  * This takes **seconds**, but needs the per-pair `.parquet` files, which are only on iMac A (git-ignored). `aggregate.py` would need a `--mid-p` option.

### 2b. Smaller inconsistencies in the notes
* `notes/plan_changes.md` #34 says the primary decode covered "348 sessions". `results/decode/primary/sessions.csv` shows 344 done (90 skipped for the 20/20 rule, 22 for missing left-camera ME, 3 for no region). Of these, 342 enter the aggregate, because 2 have no donor.
* `notes/plan_changes.md` #40 says "Sessions with no qualifying donor were skipped under the donor null (ST_primary 18 of 23 sessions)". In fact **5** of 23 qualifying sessions had no donor and were skipped, and **18 were analysed**. A further 6 had only 1 donor. Please reword #40 (it is not edited here, to keep the log as written).

## 3. Why does H3 fail? What the cheap checks say

1. **Measurement ceiling (main candidate).**
   * Over the 24 shared regions, the spread of region effects is smaller than their sampling noise. The estimated reliability is −1.37 (IBL) and −0.93 (Steinmetz ST_primary). Even over all 168 IBL regions it is −0.18: between-region SD 0.038 vs RMS standard error 0.041.
   * So the expected correlation ceiling is about 0. Two noisy rankings cannot agree if neither is measured well enough.
   * Caveats: rough estimate; it treats regions as independent, and regions with 3 sessions dominate the noise.
2. **Low power even without that.** With 24 (16) shared regions, the one-sided Spearman test has about 39% (29%) power for a true ρ = 0.3, and 79% (61%) for ρ = 0.5.
3. **Steinmetz donor null.**
   * ST_primary: median 2 donors; 5 sessions with 0 donors and 6 with 1. A 1-donor session has best possible z = 0.
   * Effects (real − null median) rest on 1–5 null decodes each.
   * But the simulated-label null (A12) does not rescue H3 either: ρ = −0.27, p = 0.93. So the donor null is not the whole story.
4. **Behavioural-state mismatch (hint only).**
   * IBL "disengaged" = biased states, and about 55% of them become "engaged but block-biased" under K=4. Steinmetz "disengaged" = the no-go state.
   * With the IBL **K=4** effects (S7), the correlation with ST_primary is ρ = +0.53 (16 Beryl regions, one-sided permutation p = 0.015). With ST_primary_pseudo it is only +0.10 (p = 0.34). S1 and S3 give negative ρ.
   * **This is 1 of 8 unplanned comparisons** (Bonferroni ≈ 0.12) and must not be reported as a finding. It is a hypothesis for a new, pre-registered test on independent data.
5. **Slow drift / arousal share of the IBL effect.** Adding trial number and pupil (S3) lowers the mean pair effect from 0.031 to 0.012. The fraction of positive region effects falls from 0.82 to 0.67, and the region ranking agrees only moderately with the primary (ρ = 0.48). Much of the primary effect may be time-in-session or pupil-linked arousal. (S3 also uses 11 fewer sessions.)

## 4. Proposed follow-ups (NOT run). Cost estimates are rough.

| # | What | Why | Cost / needs |
|---|---|---|---|
| F1 | Mid-p re-aggregation of all IBL and Steinmetz analyses (§2a), after an amendment | Removes the −inf veto; shows whether MRN/CP/LSr/VISp change | Seconds; per-pair parquets on iMac A |
| F2 | Split-half reliability of IBL region effects (split mice into two halves, correlate region effects, repeat 100×) | Directly tests the "measurement ceiling" explanation of H3. If IBL cannot replicate its own ranking, H3 could not succeed | Seconds–minutes; per-pair parquets |
| F3 | Session-level "whole-brain" decode (all good units of a session in one decoder, same null) | 82% of regions have positive effects. A brain-wide engagement signal (as in Steinmetz 2019) may exist without any single region passing FDR | ~344 sessions × ~167 decodes ≈ 57k decodes: about 2 h at the measured primary throughput, more because fits with many units are slower (say 2–6 h, 6 workers); features already cached on iMac A |
| F4 | Split S3 into trial-number-only and pupil-only covariate runs | Finds which one removes most of the effect (drift vs arousal) | 2 × ~8–10 h decoding |
| F5 | K=4 versions of S1/S6 for MD (and RSPd after F1) | MD is the only S7 hit. Check that it is not an artefact of one null or one label set | ~2 × 3 h (S7-sized runs) |
| F6 | Check the simulated-label nulls: compare donor vs simulated null medians pair by pair; then simulate with a time-varying transition matrix (more disengagement late in the session) | ST_*_pseudo finds 13–22 significant regions vs 0 with donors. A stationary simulator lacks the late-session drift, so it may be anti-conservative | Comparison: seconds (parquets). Drifting simulator: hours |
| F7 | Pre-register an "S7 vs Steinmetz" replication test on independent data (e.g. IBL sessions released after the BWM, or another lab's Neuropixels engagement data) | Turns the §3.4 hint into a fair test; it cannot be confirmed on the data that suggested it | Planning first; data download size unknown |

## 5. For the paper
* Report H1, H2 and H3 as not supported, with S7 next to H1, exactly as registered.
* Report the −inf veto openly as a flaw found after the results were seen, together with F1's result if it is run.
* Methods for these checks are explained in `notes/methods_explained.md` §10–12.
* Citation to verify before use: Spearman, C. (1904). "The proof and measurement of association between two things." *American Journal of Psychology* 15, 72–101 (correction for attenuation).
