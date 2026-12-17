# Plan changes log

Every change to PROPOSAL.md / TASKS.md or to the planned method, with date and reason.
(Changes after the pre-registration is committed go in dated amendments inside preregistration/, not here.)

## 2026-12-05 (Claude, on behalf of the student; the student must review all of these)

1. **Environment: Python 3.14 venv instead of a Python 3.11 conda env.** conda/mamba are not installed on the Mac, and the only Python is 3.14.7. A project-local `.venv` was created; nothing global was changed. `environment.yml` still specifies 3.11 for anyone with conda (untested), and `requirements-lock.txt` pins the versions that were actually used. ibllib 4.1.1 installed on 3.14 after compiling opencv from source.
2. **GLM-HMM library: own numpy implementation (src/glmhmm_core.py) instead of `ssm`.** `ssm` needs a Cython build and does not support Python 3.14. dynamax 1.0.3 installs but was not needed. The own implementation passed a parameter-recovery test on simulated data (src/test_glmhmm_core.py: 94% state recovery, weights within ~0.3).
3. **Session count confirmed:** 459 sessions / 699 insertions / 139 mice carry the `Brainwidemap` tag on openalyx (checked 2026-12-05). PROPOSAL.md already said 459/699, so no change was needed.
4. **ONE login:** ONE-api 3.6 requires the username to be given explicitly (`intbrainlab` / `international`). It also warns that "the shared public account will be retired soon". If it stops working, register a free personal account (see src/config.py).
5. **PROPOSAL.md correction (prior-work table):** Yin, Melin et al. 2025 (Neuron 113:3048) used widefield imaging in an **auditory** task, not IBL dorsal-cortex imaging of the visual task. Corrected the row and added the DOI.
6. **Competition (T1.1):** an unreleased IBL paper by Melin (tag `2026_Q2_Melin_et_al`; dissertation "Behavioral state, movements, and decision-making across timescales") may overlap with H1. Mohammadi et al. 2025 shows that biased states in block sessions follow the block. Consequences: (a) the block-prior control and the Steinmetz replication are now stated as the main contributions in PROPOSAL.md §3; (b) a block-aware GLM-HMM variant was added as a pre-registered sensitivity analysis. See notes/competition.md.
7. **Steinmetz GLM-HMM uses 3 choices (left/right/no-go), not 2.** In Steinmetz's task, no-go is a valid response (correct when there is no stimulus), and misses are the main sign of disengagement. A 2-choice model would throw that information away. TASKS T4.1 was updated.
8. **Steinmetz data access:** the trial tables are streamed from the DANDI 000017 NWB files (remfile + h5py) instead of downloading 14.7 GB. Spikes will be streamed or downloaded later in the same way.
9. **Phase 2 started before the pre-registration (authorised by the student via the coordinator, 2026-12-05):** src/spikes.py and src/covariates.py were written and tested on a few sessions. **Only features were cached; no engagement decoder was fitted, and no spike counts were compared with engagement labels.** Our spike loader matched IBL's `SpikeSortingLoader` exactly on one probe (same 96 good units, 100% identical atlas IDs).
10. **Pre-stimulus wheel speed is near zero by design.** IBL requires a quiescence period before stimulus onset, so whisker-pad motion energy (left/right cameras) and licks are the main movement covariates. This is noted in the prereg.
11. **SSL certificates:** the python.org Python 3.14 has no CA bundle installed, so iblatlas atlas downloads failed with `CERTIFICATE_VERIFY_FAILED`. Workaround: `export SSL_CERT_FILE=$(.venv/bin/python -c "import certifi;print(certifi.where())")`. The Allen atlas files (~37 MB) were saved by iblatlas to `~/Downloads/ONE/openalyx.internationalbrainlab.org/histology/` (iblatlas default location, outside the project).
12. **GLM-HMM M-step changed from L-BFGS to Newton's method (speed).** The first full run took ~4.5 s per EM iteration and was stopped. Newton steps on the 4–5 weights are exact for this convex problem; both recovery tests still pass. The convergence rule is now relative (Δ < 1e-7·|log-posterior|, max 500 iterations).
13. **Bug fixed before any result was used:** `np.random.shuffle` on a pandas Arrow string array, used to make CV folds, can silently duplicate entries. Session IDs are now converted to a plain numpy object array first (src/glmhmm.py, src/steinmetz.py). The affected Steinmetz run was stopped and rerun.
14. **IBL GLM-HMM result relevant to the plan (behaviour only):**
    * Held-out gain over K=1: K=2 0.057, K=3 0.084, **K=4 0.095** bits/trial (5 folds; all folds agree). K=3 is kept, as pre-specified (Ashwood design). But K=4 is better, as in Mohammadi et al. 2025. Recommend reporting a K=4 sensitivity analysis (student to decide in the prereg).
    * **Biased states follow the block:** biased-left covers 20% of trials in left blocks vs 10% in right blocks; biased-right covers 9% vs 16%. In the block-aware variant this almost disappears (17% vs 14%; 9% vs 11%). Engaged/disengaged labels agree closely between the two variants (Cohen's κ = 0.95 on trials labelled in both), so engagement itself is not just the block. Block-prior control in decoding remains mandatory.
    * 16 of 139 mice had their state order swapped after the per-mouse refit. They were relabelled by their weights, and in every mouse the engaged state has the largest stimulus weight.
    * Disengaged labels increase towards the end of sessions (17% in the first fifth vs 24% in the last fifth). This is why the session-permutation null (which keeps the time structure) is required.
15. **Steinmetz states differ from IBL states:** the Steinmetz disengaged state is a *no-go* state, while IBL's are *biased* states. Steinmetz states 0 and 1 alternate quickly. The prereg now proposes engaged = state 0, disengaged = state 2 (no-go state) for Steinmetz, marked [STUDENT DECIDE].
16. **Compute estimate for the full Phase 2 extraction:** ~5–10 min per session (mostly download; ~0.2–1 GB per probe, deleted after counting with `--delete-raw`) → roughly 40–75 h for all 459 sessions on this Mac/network. Not run yet; can run unattended or on a cloud machine.

## 2026-12-05, round 2

17. **Full Phase 2 extraction started** as a detached background job: `nohup caffeinate -i .venv/bin/python -u src/run_features.py > results/spikes_run.log 2>&1 &`.
    * It skips cached sessions, so the job can resume.
    * It runs one session at a time and retries temporary errors (HTTP 429) after a pause.
    * It sets SSL_CERT_FILE itself.
    * It writes failures to `data/ibl/features_failures.csv`.
    * It stops if free disk space falls below 15 GB.
    * `caffeinate -i` keeps the Mac from idle-sleeping while the job runs.
    * Features only; it never loads engagement labels.
18. **Cache cleanup extended:** the first launch (log kept as `results/spikes_run_first_attempt.log`; 3 sessions OK) showed that the covariate source files (wheel, camera motion energy and timestamps, pupil features) add about 45 MB per session to the ONE cache, roughly 20 GB in total. The job was stopped between sessions, cleanup was extended to these files, and the job was relaunched. It resumed from cache.
19. **K=4 check (S7, behaviour only):** κ = 0.55 vs the K=3 labels, and about 55% of K=3 "disengaged" trials are "engaged but block-biased" under K=4. Recorded in methods_explained.md §7. The prereg recommendation is to keep K=3 primary and report S7 next to H1.
20. **Git-trackable labels:** the state tables are also written as `results/*states*.csv.gz` (8 significant digits; at most 5e-8 relative difference from the parquet). `.gitignore` has an explicit exception `!results/*states*.csv.gz`. glmhmm.py, steinmetz.py and glmhmm_k4.py now write these automatically.
21. **prereg.md:** a "Recommended default" line was added under each [STUDENT DECIDE] marker; the markers were kept. Pupil/trial-number handling and the Steinmetz good-unit fallback are now marked too.

## 2026-12-06, round 3 (feature-run failures)

22. **Failure analysis (round-1 run, 52 sessions attempted):** `features_failures.csv` had 16 rows, but only 4 were real failures. All 4 were `ALFMultipleRevisionsFound("2024-05-06", "2024-03-12")` when loading `clusters.metrics.pqt`. The other 12 rows were not failures: features were saved, but some covariate source data do not exist on the server.
    * 11 sessions: no right-camera motion energy.
    * 3 sessions: no camera or lick data at all.
    * Some sessions: no lick data.
    * The round-1 CSV is archived as `data/ibl/features_failures_round1_full.csv`. The 12 missing-data sessions are now listed in `data/ibl/features_missing_covariates.csv`, kept separate from real failures.
23. **Revision fix (src/spikes.py):** the round-1 code requested no revision, so it was not guaranteed that spikes, metrics and channels came from the same spike sorting. Now each probe's sorting revision is chosen once, following the BWM code (`brainwidemap/bwm_loading.py::load_good_units` calls `SpikeSortingLoader.load_spike_sorting(revision="2024-05-06")`). The rule: the pinned 2024-05-06 revision if it exists (it is also the latest one seen), else the latest available. Every spike-sorting file is then loaded with that revision.
    * The revision is recorded in each session's cache: a `revision` column in `<eid>_units.parquet` and `revisions` (collection@revision) in `<eid>_spikecounts.npz`.
    * Covariates (`src/covariates.py`): if a file exists in several revisions and none is the default, the latest is loaded.
24. **Audit of the sessions cached before the fix (in run_features.py, at start-up):** for each session, it checked which revision ONE had actually given for each of the 5 spike-sorting files.
    * 55 of 57 sessions used 2024-05-06 for every file. They were kept, and the `revision` column was added.
    * 2 sessions (1eac875c, 90e74228) had a channel-location file whose revision could not be determined unambiguously. They were deleted and are being recomputed.
25. **Test of the fix on 3 previously failed sessions** (separate process, log `results/spikes_fixtest.log`): all 3 OK (218, 146, 119 good units; all from pykilosort@2024-05-06).
26. **Open item: trials-table revision.** Our cached trial tables are the current default revision (2025-03-03). The BWM paper code loads trials "last before 2024-07-10" (`MODIFIED_BEFORE`). Spot check on 3 sessions: choice, contrasts, feedback, probabilityLeft are identical, so the GLM-HMM inputs are unaffected. 0–7 trials per session differ in event times (stimOn_times, firstMovement_times, feedback_times). For the pre-stimulus windows, using the newer (corrected) times is defensible. The student should decide and state which revision is used.
27. **Covariate availability (first 57 cached sessions; available = non-missing in >90% of trials):**

    | Covariate | Sessions with it |
    |---|---|
    | wheel | 100% |
    | left-camera motion energy | 94.7% |
    | licks | 91.2% |
    | right-camera motion energy | 78.9% |
    | pupil | 75.4% |
    | left motion energy + wheel | 94.7% |
    | all five | 68.4% |

    Added a [STUDENT DECIDE] item to prereg §5. Recommended default: the primary model uses block + wheel + left-camera motion energy. Sessions without left-camera data (~5%) are left out of the primary analysis and analysed wheel-only as a sensitivity analysis. A further sensitivity model adds right-camera motion energy and licks where available. Reason: pre-stimulus wheel speed is near zero by task design, so wheel alone is a weak movement control. The running extraction job was not touched.

## 2026-12-07, after the pre-registration commit (14f3621)

28. **ONE login:** the shared public login (`intbrainlab`) was removed from `src/config.py` and `src/ibl_sessions.py`. `connect()` now calls `ONE(base_url=..., silent=True, cache_dir=data/one_cache)` without credentials, so ONE uses the account configured on this machine (the student's personal openalyx account, stored in `~/.one`, outside the repository). Tested: 459 BWM sessions and 699 insertions are listed. Note: CLAUDE.md still says "with the public credentials"; the student may want to update that line.
29. **Decoding started (T3.1).** `src/decode.py`, `src/test_decode.py`, `src/aggregate.py` were written to prereg §4–7. Interpretation details are in `preregistration/amendments.md` (A1–A7).
30. **No H100.** The student confirmed that no H100 GPU is available. All decoding runs on this Mac (8 cores, shared with another CPU job at nice 15, so ≤ 6 worker processes). TASKS T3.2 wording updated ("H100 optional" removed), PROPOSAL compute line annotated. Order of runs: primary → S7 (K=4, reported next to H1) → analyses needed for H2/H3 → the rest. If the sensitivity analyses would take more than ~5 days, a reduced design is proposed in preregistration/amendments.md first.
31. **10-session test and full launch (2026-12-07).**
    * Checks in `src/test_decode.py`: pure-noise AUC 0.4965 ± 0.0046 (150 repeats); preprocessing uses training rows only; residualisation removes a covariate-only signal (AUC 0.914 → 0.488); a weak real signal is found (0.753).
    * On the 9 test sessions that qualified (44 region × session pairs), i.i.d.-shuffled labels give a mean AUC of 0.4986 (range 0.468–0.530). The session-permutation null medians average 0.642 (range 0.533–0.785), well above 0.5, as expected from slow drift shared with the label time structure.
    * Speed under load: 0.69 s per nested-CV decode per worker.
    * Workload estimate (decodes = pairs × (donors + 2)):
      * primary 264,701 decodes, about 8.5 h wall time with 6 workers;
      * S7 80,722; S1 268,272; S10 276,995; S9 260,581; S3 260,878; S4 (0.7) 288,201; S4 (0.9) 189,445.
      * These 8 together come to about 61 h. S5 and S6 add about 15 h more, so the IBL total is about 3 days, under the 5-day limit. No reduced design is needed.
    * Queue launched: `nohup caffeinate -i bash src/run_decode_queue.sh > results/decode_queue.log 2>&1 &` (primary, then S7, S1, S10, S9, S3, S4 0.7, S4 0.9; aggregation after each).
    * The 9 test sessions were copied into results/decode/primary (deterministic code, same seed).
32. **Steinmetz neural features (2026-12-07), `src/steinmetz_features.py`.**
    * DANDI 000017 is 39 files, 14.7 GB in total, so it is under the 30 GB size gate. Only the needed arrays are streamed (remfile + h5py).
    * Good units: the dataset's own flag `units/phy_annotations >= 2`, as the NWB field description recommends. The firing-rate fallback is not needed. The field name is stored in every units table (`good_field`).
    * Region: `peak_channel` is a 1-based row of the electrode table (checked: always on the unit's own probe), and `electrodes/location` gives the Allen acronym, mapped to Beryl with iblatlas.
    * **Issue found:** some Steinmetz labels are coarser than Beryl (e.g. "ACA", "LS"), and Beryl maps them to root. Under prereg §2 ("regions that cannot be mapped are reported and excluded") they are marked `unmapped:<acr>` and will be excluded. In the first session this was 248 of 734 good units. A full count comes when extraction finishes. This may cost H3 shared regions (e.g. ACAd/ACAv are Group-A regions). Any change, such as pooling Beryl ACAd+ACAv into "ACA" for both datasets, would be an amendment for the student to decide.
    * Covariates: wheel speed, face motion energy, lick count, pupil area, trial number. In these NWB files the TimeSeries "rate" attribute holds the sampling *interval*; the code checks that the time base covers the trials.
    * Running at nice 10 with 2 workers: `nohup nice -n 10 caffeinate -i .venv/bin/python -u src/steinmetz_features.py --workers 2 > results/steinmetz_features.log 2>&1 &`. Features only; no Steinmetz decoding until the IBL primary run has finished.
33. **S5 and S6 implemented** (amendments A8, A9). Tested on 3 sessions (capped null). S6 null medians were 0.54–0.61 (10 pairs), lower than the donor null in the same sessions but still above 0.5. A second queue (`src/run_decode_queue2.sh`, log `results/decode_queue2.log`) waits for the first queue to end, then runs S5_left, S5_right and S6_pseudo_null. The test outputs (`results/decode/*_test`) are scratch and may be deleted.

## 2026-12-08 to 2026-12-10 (catch-up, written 2026-12-10 by Claude from the logs)

34. **Runs finished:** primary decode (2026-12-08 04:00, 348 sessions), then the Mac A queue: S7_k4, S1_block_labels, S10_wheel_only, S9_right_me_licks (finished 2026-12-09 09:42). Steinmetz features finished 2026-12-07 17:57.
35. **Mac B's six analyses moved to Mac A** (2026-12-09 18:04), because no results had come back from Mac B: `src/run_decode_queue_macBshare.sh` (4 workers), later `_w.sh` with `$WORKERS`. S3_trialnum_pupil finished 2026-12-10 11:51. The fly CPU follow-up ended 13:19, and the queue was then restarted with 7 workers (`src/bump_workers_after_fly.sh`). If Mac B ever returns the same analyses, keep one copy.
36. **Reboot 2026-12-10 ~18:23** stopped S4_thr07 at 134/423. Its log is saved as `results/decode_S4_thr07.before_reboot_2026-12-10.log`. Relaunched 19:14 (7 workers; S4_thr07, S4_thr09, S5_left, S5_right, S6_pseudo_null). Resumed with 289 sessions to run.
37. **A10-list written** in preregistration/amendments.md, with two rule changes the student decided on 2026-12-10: additive pools, and smallest pool for nested labels. `src/region_pooling.py` was updated for the nesting rule. The full list has 13 coarse labels, not the 3 in the partial Dec 7 run.
38. **A10 pooled IBL decode (2026-12-10).** New analysis `A10_pooled` in `src/decode.py`: the primary spec, with each "region" being one coarse label's pool (union of the session's good units in its Beryl children from `results/region_pooling_A10.csv`, ≥ 5 units). Checks on 3 sessions (capped null, scratch output deleted): where a pool contains a single Beryl region with the same units, the real AUC and trial count are identical to the primary run (ACA/ACAd, CA/CA3, SSp/SSp-tr). Multi-region pools take the union, including sub-threshold units (e.g. ACAd 19 + ACAv 1 = 20). This check compared values without displaying them. Full run: 521 region × session pairs, about 20 CPU-h, launched 19:21 with 2 workers at nice 10 (`src/run_a10_pooled.sh`, log `results/decode_A10_pooled.log`). It runs next to the macBshare queue, so H3 does not wait for the sensitivity analyses. Aggregated with `aggregate.py --analysis A10_pooled` (H1/H2 fields are not meaningful there). Steinmetz-side pooling goes into the Steinmetz decoder (not yet written).
39. **All IBL decoding finished (2026-12-12 00:00).** S4_thr07 (2026-12-10 23:58), S4_thr09 (12-11 04:45), S5_left (09:41), S5_right (14:40), A10_pooled (14:19), S6_pseudo_null (12-12 00:00). Every analysis was aggregated with exit 0, and no session errored in any of them. Committed: `results/region_effects*.csv`, `results/region_summary*.json` and each analysis's `results/decode/<a>/sessions.csv`. Per-session null `.npz` files (83 MB) and test folders stay on iMac A (git-ignored). Remaining compute: Steinmetz decoding (H3, S2, S8), whose code is not written yet.
40. **Steinmetz decoding and H3 (2026-12-14).** Amendments A11 (implementation details) and A12 (simulated-label null, run in addition to the pre-registered donor null) were committed before any Steinmetz decode ran. `src/steinmetz_refit_params.py` recovered the per-mouse GLM-HMM weights (`results/steinmetz_glmhmm_params.npz`; posteriors match the stored ones exactly). `src/decode_steinmetz.py` ran 8 analyses via `src/run_steinmetz_queue.sh` (8 workers, 18:13–22:16): ST_primary, ST_S8, ST_S2 (donor null, confirmatory), ST_primary_pseudo, ST_S8_pseudo, ST_S2_pseudo (A12 null), ST_S9, ST_S3. 0 errors in all 8. Sessions with no qualifying donor were skipped under the donor null (ST_primary 18 of 23 sessions). `src/h3.py` then ran H3 (Spearman, 10,000 permutations, one-sided), for fine + pooled regions together (confirmatory, A11) and Beryl-only. Outputs: `results/region_*_ST_*`, `results/decode/ST_*/sessions.csv`, `results/h3_summary.json`, `results/h3_pairs.csv`. Per-session null files and logs stay on iMac A.

## 2026-12-15 (Claude, on the `paper-draft` branch, at the student's request)

41. **T5.1 results notes and an AI-drafted manuscript.**
    * Written: `paper/notes.md` (T5.1 bullets) and `paper/draft_paper_ai.md` (+ `paper/draft_paper_ai.html` rendered by `paper/render_html.py`). The draft is labelled "AI-drafted manuscript: read before using" and has an AI-use statement, following the precedent of the fly-connectome-replication repo (commit cc014bd). Also written: `paper/numbers_provenance.md` (source of every number) and `paper/verify_results.py` → `paper/verify_results_output.txt`.
    * The CLAUDE.md rule "the student writes the paper" was waived by the student for this draft only. The student must check, understand and rewrite the text before any submission.
    * **No new analysis was run.** `verify_results.py` (standard library only) re-derives, from the committed region-level files, the region p-values, BH q-values, significant-region lists, H2 exact p-values and H3 Spearman ρ, and asserts that they match the stored ones. All matched.
    * **Outcomes, per prereg §7:**
      * H1: not supported (0 of 168 regions q < 0.05; minimum q 0.181).
      * S7 (K=4, reported next to H1): MD q = 0.009.
      * H2: not supported (U = 44, p = 0.633).
      * H3: not supported (ρ = −0.200, p = 0.831; all 16 variants ρ ≤ 0.156, p ≥ 0.281).
    * **Issue found (not acted on):** a session p of exactly 1 gives Φ⁻¹(0) = −∞, so the region's Stouffer z is −∞. This affects 26 of 168 primary regions, including MRN, CA1, CP, DG and PAG. It follows the prereg formula literally and biases H1 against well-sampled regions; H2 and H3 are unaffected. Any re-aggregation would need a dated amendment and would be exploratory. The per-pair files it needs are on iMac A.
    * **Smaller inconsistencies noted in paper/notes.md §5:**
      * PC 34 says "348 sessions", but the files show 344 done and 342 scored.
      * `steinmetz_glmhmm_summary.json` reports 32 qualifying sessions under the S8-type rule, not the primary rule (23).
      * "~55%" (K=3 disengaged → K=4 engaged) is the share among K=4-labelled trials; over all K=3-disengaged trials it is 42%.
      * The Steinmetz data were streamed from the DANDI draft version.
      * No mentor is recorded in amendments.md yet.
    * TASKS T5.1 ticked. T3.3 and T4.2 figures are being made on another branch and are referenced as placeholders.

## 2026-12-15 (Claude; figures, H1/H2 record, post-hoc checks; no new decoding)

42. **Figures, the H1/H2 record and exploratory checks.** Everything uses only committed result files. No decoder was run, no data were downloaded (except iblatlas's ~0.8 MB Swanson flatmap files), and prereg.md was not touched. Python: the `.venv` of the Desktop copy (`research-plan` branch; Python 3.11.17, iblatlas 1.3.1, matplotlib 3.11.2); only its packages were used, not its code or results.
    * **H1/H2** (`src/h1_h2.py` → `results/h1_h2_summary.json`): recomputed from `results/region_effects.csv` as prereg §7 specifies. The script checks that the result matches `region_summary.json`.
      * H1 not supported: 0 of 168 regions with q < 0.05; smallest q = 0.18.
      * H2 not supported: U = 44, one-sided p = 0.63, n_A = 12, n_B = 8. ORBm and ORBvl (2 sessions each) and SSp-n (1 session) are not tested.
      * S7 next to H1: MD, q = 0.009.
    * **Figures** (colour-blind-safe; every colour also has text or marker shape):
      * `results/figures/brainmap_engagement.png` (`src/plot_brainmap.py`; T3.3): K=3 and K=4 Swanson maps plus a K=3 vs K=4 scatter (ρ = 0.44, 125 regions).
      * `results/figures/h3_ibl_vs_steinmetz.png` (`src/plot_h3.py`; T4.2).
      * `results/figures/sensitivity_overview.png` (`src/plot_sensitivity.py`).
      * Shared style in `src/plot_style.py`.
    * **Problem found: the "−inf veto".**
      * A session whose real AUC is at or below every null AUC gets p = 1, and Φ⁻¹(0) = −∞ then forces its region to p_region = 1.
      * IBL primary: 26 of 168 tested regions are affected, among them MRN, CA1, CP, DG, VISp and PAG. Steinmetz ST_primary: 13 of 24.
      * This follows the prereg formula literally. A mid-p fix would be a deviation for the student to decide (notes/next_steps.md §2a). Nothing was changed.
    * **Exploratory, post-hoc** (`src/exploratory_posthoc.py` → `results/exploratory/posthoc_checks.json`; seconds of CPU): veto audit, a region t-test (0 regions at q < 0.05 in the primary analysis), Steinmetz donor resolution, an H3 reliability/attenuation ceiling (≈ 0), within-IBL stability, H3 with other IBL label sets, and H3 power. The findings and the proposed follow-ups (not run) are in `notes/next_steps.md`.
    * **Notes:** TASKS.md was ticked (T1.4, T2.1, T2.2, T3.2, T3.3, T4.1/T4.1b, T4.2). methods_explained.md has new §10–12 and an A10 update note in §9.
    * **Wording to correct (left as written):** #34 "348 sessions" vs 344 done / 342 aggregated in `results/decode/primary/sessions.csv`. #40: 5 of 23 ST_primary sessions were skipped (no donor), and 18 were analysed.

## 2026-12-15 (Claude, on the `stats-fix` branch, at the student's request)

43. **Amendment A13: mid-p fix for the "−inf veto" (#41, #42).**
    * **Order:** A13 was written and committed on its own (commit 4a23916) **before** any corrected aggregation was computed. It says openly that it was written after the registered results were seen. It fixes the method (Lancaster mid-p session p = (#null > real + 0.5·#ties + 0.5)/(n_null + 1); everything else unchanged), its status (primary for H1 and every FDR-based result, IBL and Steinmetz; registered results always reported alongside; H2/H3 unchanged), and the list of outputs to regenerate. This supersedes `notes/next_steps.md` §2a's suggestion that the registered result stay primary; that was the student's decision.
    * **Code:**
      * `src/aggregate.py`: `--p-method a13_midp` (default stays `registered`, so the committed outputs are reproduced exactly) and `--decode-dir`. The mid-p is computed from `<eid>_null.npz`, and the registered p is recomputed from the same file as a check. A13 tables get the suffix `_A13` and carry the registered z, p, q and significance in extra columns (`*_registered`, `n_sessions_p1_registered`). The Steinmetz analyses use the same code path.
      * `src/h1_h2.py --a13`, `src/h3.py --a13`, `src/plot_brainmap.py --a13` and `src/plot_sensitivity.py --a13` read the A13 tables and write `*_A13` outputs. Without the flag they behave as before; re-running `h1_h2.py` and `h3.py` gave byte-identical committed outputs.
      * `src/run_a13.py`: the driver (all 12 IBL and 8 Steinmetz analyses). It aborts loudly unless the copied files match the committed `sessions.csv` "done" lists, reproduce the stored p from the null `.npz`, and reproduce the committed `region_effects*.csv` cell for cell (and `region_summary*.json`) under the registered formula. It runs `h3.py --a13` only if an H3 input changed.
      * `src/test_aggregate_a13.py`: 10 tests on synthetic data, all pass. The driver was also run end to end on synthetic decode folders in a scratch copy of the repo (outputs, H1/H2, both figures). Its abort path was tested with a changed committed cell, a missing `.parquet` and a missing folder. Nothing from those dry runs is in the repo.
    * **Not run yet:** `/Users/berkh/research/mouse-incoming/decode` did not exist on 2026-12-15 (the folder `mouse-incoming` was empty). No A13 result exists. To run it, copy iMac A's `results/decode/<analysis>/` folders (`*.parquet` and `*_null.npz`) there and run `.venv/bin/python src/run_a13.py` (first with `--verify-only` if you like).
    * `notes/methods_explained.md` §13 explains the mid-p in plain language.

## 2026-12-17 (Claude, on the `preprint` branch, at the student's request)

44. **A13 run, and two exploratory checks of it.**
    * **Input:** iMac A's `results/decode/` (archive sha256 008711d1...), committed without its test folders as `results/decode_per_session.tar.gz`. `src/run_a13.py` first verified all 20 analyses: every committed registered table was reproduced byte for byte.
    * **Result:** H1 under A13: 4 of 168 regions with q < 0.05 (RSPd, CP, LSr: q = 0.0490; MS: q = 0.0499). Registered formula: 0 of 168, smallest q = 0.181. The two disagree, so both are reported (A13, "Status"). S7: MD only, q = 0.0014. H2 and H3 inputs unchanged.
    * **Exploratory checks, written after the A13 result was seen** (`src/a13_calibration.py` -> `results/exploratory/a13_calibration.json`):
      * Calibration: null decodes treated as real give >= 1 significant region in 3.8% of 50,000 repeats (primary); 0 to 4.5% across the 20 analyses. This assumes donor labels are exchangeable with the animal's own labels and draws sessions independently.
      * Convention: three other session p-values that stay below 1 give 0 significant primary regions (smallest q 0.060, 0.068, 0.087). MD in S7 passes under all of them. Steinmetz S8 (5 regions under A13) gives 1, 0 and 0.
    * **Reading:** the primary H1 result depends on how the veto is removed. The paper calls it weak evidence and the 4 regions candidates.
    * **Figures:** the `*_A13` brain map and sensitivity overview had overlapping text; only labels and layout changed. The paper now shows the A13 versions, with registered counts in the panels and registered results in Tables 1 and 3.
