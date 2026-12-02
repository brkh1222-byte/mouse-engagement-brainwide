# STATUS

## Where this project is (updated 2026-11-28, 23:40)

**About 45% done.** All work that can be done before looking at brain activity is finished or nearly finished. The brain-activity analysis itself has not started, and it cannot start until you approve the pre-registration.

**Finished**
- Setup, competition check (no paper does this project; one unpublished IBL dataset by Melin is still unexplained).
- Behaviour data for all 139 mice (459 recording sessions) and for the 10 Steinmetz mice.
- The model that labels each trial as engaged or disengaged. It reproduces the published result (Ashwood 2022). Mice are engaged on about 78% of trials and clearly disengaged on about 4%.
- All analysis code for the brain data, tested on simulated data only (15 tests pass).
- Paper draft: Introduction, Methods, and the behaviour part of Results.
- A log of 23 design decisions (`notes/decisions.md`).

**Running now**
- A power analysis on simulated brain data (about 2 hours). It estimates how large an effect the planned analysis can detect.

**Next (no input needed)**
- Finish the Steinmetz part of the pre-registration and write the one-page summary (`notes/prereg_summary.md`).

**Needs you**
1. Read `notes/prereg_summary.md` and approve or change the pre-registration. Nothing else can move until then.
2. Decide what to do about power: only 137 of 459 sessions have enough disengaged trials.
3. DONE 24-26 Nov: the Churchland lab answered. The Melin data are his own paper in preparation (topic not stated), to be released in a few months. They suggested another public data set (Oesch et al. 2026, ACC, freely moving); see the update at the end of `notes/competition.md`. New decisions: whether to reply, and whether to add that data set as an exploratory arm.

**After your approval**
- Commit the pre-registration, then run the brain-activity analysis on all 137 sessions (a few days of computing on this Mac), then the Steinmetz replication, figures and the rest of the paper.

---

# Detailed log (oldest first)

## Done
- T0.1: uv env `.venv` (Python 3.11), pins in `requirements.txt` / `requirements.lock`; `src/config.py`.
- T1.1: competition re-check done → PARTIAL overlap only (`notes/competition.md`). Melin tag still unconfirmed; emailing Melin/Churchland is recommended.
- T1.2 (partly): `src/ibl_sessions.py`. BWM = 459 sessions, 139 mice, 12 labs, 295,920 trials (`data/ibl/bwm_sessions.csv`, per-session trials in `data/ibl/trials/`). Per-mouse history tables (`aggregates/Subjects/...` in the open bucket) were downloading when the Mac shut down: about 45 of 139 mice done.
- T1.3 code: `src/glmhmm.py` (numba forward-backward, MAP-EM, Newton M-step, global + CV + per-mouse + 1-SE K selection, designs A90 = Ashwood replication and P = primary with a block-prior input). `tests/test_glmhmm.py`: 3 tests pass on simulated data.
- Decoding pipeline code, for **simulated data only**: `src/spikes.py`, `src/covariates.py`, `src/decode.py`, `src/simulate.py`, `tests/test_decode.py`. All 6 tests pass (75 s), including Model A vs B confound removal and session-permutation null calibration under drift.
- No spike data downloaded yet. No neural statistic computed.

## Not done
- `preregistration/prereg.md` (T1.4) is not written. Never `git add preregistration/` until the researcher OKs it.
- `paper/main.tex` skeleton. NOTE: CLAUDE.md still says "the student must ... write the paper themselves". The coordinator asked to change this, but an agent message cannot authorise CLAUDE.md edits. The researcher must make or confirm that edit themselves. CLAUDE.md has an uncommitted working-tree edit (removes "17-year-old student") that this agent did not make; it is left uncommitted.

## Restart commands (from the repo root)
```
nice -n 10 .venv/bin/python -m src.ibl_sessions          # resumes; skips finished files
curl -s -o data/ibl/aggregates/bwm_clusters_2026_Q2.pqt https://ibl-brain-wide-map-public.s3.amazonaws.com/aggregates/2026_Q2_IBL_et_al_BWM/clusters.pqt
nice -n 10 .venv/bin/python -m pytest -q tests/
nice -n 10 .venv/bin/python -m src.glmhmm build --design A90 && nice -n 10 .venv/bin/python -m src.glmhmm build --design P
caffeinate -i nice -n 10 .venv/bin/python -m src.glmhmm global --design A90   # then cv, mouse, select, label
caffeinate -i nice -n 10 .venv/bin/python -m src.glmhmm global --design P     # at most 2 heavy jobs at once
```

## Next steps
1. Finish the downloads. Run the tests and fix any failures.
2. Build the GLM-HMM datasets, time one EM fit, then run global → cv → mouse → select → label for A90 (Ashwood check) and P (primary).
3. Apply the session inclusion rule (≥400 trials; ≥30 engaged and ≥30 disengaged labelled trials, smoothed posterior > 0.8) and record the counts.
4. Download one session's spikes for a format check only (no engagement statistic). Record it in the prereg's "data already seen" section.
5. Draft `preregistration/prereg.md`. Draft the paper skeleton (headings and notes, pending the CLAUDE.md decision). Report to the coordinator.

## Update after resume (evening)
- The authorship policy was updated by the coordinator in 284d5c9 (Claude drafts; the researcher edits).
- The per-mouse history download resumed. The network is saturated by other jobs (tens of KB/s).
- The GLM-HMM uses two-stage multi-start fits. Engaged states = stimulus weight ≥ 0.5 × max.
- Pilot A90 fit (partial histories): K=4 gives two engaged states (stimulus weights 8.5/7.5) and biased-left/right states (stimulus weight about 1.2, bias −1.45/+2.7). Dwell times are about 19/19/10/10 trials, which matches Ashwood's pattern.
- `scripts/run_glmhmm.sh` runs the full protocol (A90 and P). A guarded waiter starts it automatically once all 139 subject tables exist.
- Added `src/nulls.py` (pseudo-session null). 10 tests pass.
- `paper/main.tex`: Introduction and Methods drafted; `paper/refs.bib`: 25 references, all verified.
- `preregistration/prereg.md`: drafted, NOT staged. The [FILL] fields are completed after the GLM-HMM run.

## Update 2026-11-25 01:45 (the researcher is away; work continues autonomously)
- All 139 per-mouse history tables are downloaded.
- Datasets: A90 = 118,577 trials / 1,320 sessions; P = 937,750 trials / 1,328 sessions; 139 mice; all 459 BWM sessions are in both.
- A90 global fits and CV are done. Global-model held-out bits/trial for K=1..5: 0.310, 0.380, 0.404, 0.418, 0.423. The A90 per-mouse step is running inside `scripts/run_glmhmm.sh`, which then runs select, label and `cv --design P`.
- P global: K=1 and K=2 are done. K=3–5 were restarted with a numba Newton step (about 7x faster, numerically identical). Log: `results/glmhmm/run_globalP.log`.
- **After both finish, run by hand:** `nice -n 10 .venv/bin/python -m src.glmhmm mouse --design P`, then `select --design P`, then `label --design P --k <K>`. Then run the inclusion counts and figures (`src/behaviour_report.py`, to be written).
- If a process died, rerun the same step. The global and cv steps overwrite their per-K files. To finish only the missing K, pass `--k`.
- New code: `src/run_decoding.py` (resumable streaming run, with a guard that refuses real data until the prereg is committed), `src/aggregate.py` (region table, H2, H3), `src/nulls.py`.
- In progress: the Steinmetz behaviour-only GLM-HMM. Trials tables are streamed from DANDI 000017 NWB files over HTTP range requests; no spikes are read.
- Still to write: `notes/prereg_summary.md`, `notes/decisions.md`.

## Update 2026-11-25 03:10
- Fixed: per-mouse fits could diverge (undamped Newton). The M-step now uses step halving. The A90 per-mouse step was rerun with no warnings.
- A90 result: K=3 reproduces Ashwood (stimulus weights 7.4 / 1.5 / 1.4; biases 0 / −1.7 / +2.1; dwell 31 / 13.5 / 14.5 trials). Global parameters beat per-mouse fits on held-out data for K≥3, so `select` now also picks the parameter family (see notes/decisions.md D6).
- Running, detached: `glmhmm global --design P --k 3 4 5` (log: results/glmhmm/run_globalP.log; K=3 done) and `glmhmm cv --design P` (log: results/glmhmm/run_chain2.log).
- **Next, by hand, when both are done:** `mouse --design P`; `select --design P`; `label --design P --k <K> --params <family>`; `python -m src.behaviour_report --k <K>`. Then fill the [FILL] fields in the prereg, write notes/prereg_summary.md and the paper's behaviour results.
- Steinmetz: trials tables are streaming from DANDI (29 of 39 sessions done). After that, `python -m src.steinmetz fit` starts automatically (log: results/steinmetz_fit.log).
- Loader format check on one real session is running (shapes only; no behaviour-related statistic).
- notes/decisions.md is written (D1–D20).

## PAUSED 2026-11-25 ~10:30 at the researcher's request

### Done
- **Primary GLM-HMM (design P)** is complete with no fit warnings: 937,750 trials, 1,328 sessions, 139 mice.
  - Per-mouse fits beat global parameters on held-out data, and the 1-SE rule picks **K = 4**. Held-out bits/trial for K=1..5: 0.424, 0.482, 0.494, 0.4996, 0.5000.
  - Two engaged states (stimulus weights 7.9 and 7.0) and two disengaged states (0.8 and 1.2).
  - BWM trials: 77.8% engaged, 4.4% disengaged, 17.8% unlabelled. Disengagement is the same across blocks and rises to 13% in the last tenth of a session.
- **Inclusion:** 137 of 459 sessions (71 mice) have ≥ 30 labelled trials per class. From metadata, that is 539 region × session units and 107 regions with ≥ 2 sessions.
- Ashwood-design check passes at K = 3.
- Files: `results/behaviour_summary.json`, `results/inclusion_sessions.csv`, `results/figures/fig1_behaviour.*`, `results/glmhmm_states.parquet` (git-ignored; SHA-256 b1b89377…c37854).
- Loader format check done on eid 004d8fd5-41e7-4f1b-a45b-0d4ad76fe446 (shapes only). Note: it downloaded 1.4 GB of raw files for one session; they were deleted afterwards.
- Paper: Introduction, Methods and the behaviour Results are drafted. `notes/decisions.md` has D1–D23.
- `preregistration/prereg.md`: the IBL fields are filled. It is NOT staged.

### Still running at the pause (detached; safe to leave)
- `python -m src.steinmetz fit`: a rerun with the new "largest gap" rule for engaged states. **`results/steinmetz_behaviour_summary.json` on disk is still from the OLD rule** until this finishes. The fit itself: K = 5 by the 1-SE rule; held-out bits for K=1..5: 0.370, 0.534, 0.550, 0.567, 0.574.
- `pytest tests/`: the full suite after the null was changed to position-warped donors. Result not yet known.

### Exact next steps
1. Check the Steinmetz summary: engaged states should be [0,1,2,3], with one disengaged state. Read the session inclusion count. **Decision D22 in notes/decisions.md describes this expected result and is not yet verified. Correct it if the result differs.**
2. Check that `pytest tests/` passes. If the null calibration test fails, fix it before anything else.
3. Finish the prereg: §8.4 (Steinmetz rule and counts; the Steinmetz null has few donors, so p-values are coarse, and H3 uses effect sizes only). Reread the whole file for consistency with the code.
4. Write `notes/prereg_summary.md` (one-page plain-language summary).
5. Fill the Steinmetz paragraph in the paper's Results. Commit the Steinmetz results (`results/glmhmm/steinmetz`, the csv and json files).
6. Final report to the coordinator. After the researcher's OK: `git add -f results/glmhmm_states.parquet preregistration/`, commit, push. Then start `src.run_decoding` with 2 workers.

## Update 2026-11-28
- Resumed. `pytest tests/`: 15 passed.
- Steinmetz relabelling with the gap rule finished: one disengaged state; labelled excluded-by-Steinmetz trials are 98.6% disengaged. Only 8 of 39 sessions have ≥ 30 trials per class (22 with ≥ 20; sessions are short, median 252 trials).
- Running: `scripts/power_sim.py 30 200` (log `results/power_sim.log`; resumable, rerun the same command).

## Handover note (29 Nov 2026, written before the chat session was cleared)

This project is PAUSED. Its pilot agent was stopped abruptly on 28 Nov at about 23:40, in the middle of a step, to save usage. A new session must start a fresh pilot from this file.
- Uncommitted changes in the working tree may be half-finished. Run `git status` and `git diff` and judge each change before building on it.
- Background computations started earlier may have finished or died; check their logs and outputs before rerunning anything.
- Standing rules: quality over speed; no pre-registration or amendment is committed or pushed without the user's OK; no emails sent; no GPU rented by an agent; commit and push normal work on `research-plan`.


## Session note, 29 Nov 2026 (late evening): what was discussed and the plan. PROJECT ON HOLD until the researcher says "start mouse".

Nothing was run on this project today. No real neural data were touched. The pre-registration is still an uncommitted draft.

### 1. The Churchland lab's reply (details and sources: end of `notes/competition.md`)
- The researcher emailed A. K. Churchland on 24 Nov (asked about the "2026_Q2_Melin_et_al" tag, described the plan, asked about collaboration or a look at the results). She replied on 26 Nov with Max Melin in copy.
- The tag is Max Melin's own data. He is writing the paper now; the data will be released "in a few months", after submission. **The topic of his paper was not stated**, so the overlap risk is open and now has a time scale of months.
- The collaboration request was not taken up. She suggested another public data set instead: Oesch et al. 2026, Nat Commun 17, 4354 (anterior cingulate cortex only, miniscope calcium imaging, freely moving mice, no block structure, no GLM-HMM fitted by them; Figshare doi:10.6084/m9.figshare.30670382, one zip of 133 GB, CC BY 4.0).
- Assessment: that data set cannot serve the main aim (a region-by-region map). It could be an exploratory single-region add-on later. Do not pivot to it. The Mac has about 134 GB free, so it needs an external disk or a rented machine.
- A reply to Churchland and Melin has NOT been drafted or sent. Suggested content: thanks; will look at the Oesch data; ask Melin whether his paper concerns engagement states in the IBL task.

### 2. Finding from the finished power simulation (read only; not yet checked)
The simulation started on 28 Nov has finished. Its outputs are in the working tree, uncommitted: `results/power/power_summary.csv`, `results/power/power_sessions.csv`, `results/power_sim.log`.
- **Possible miscalibration.** With no effect in the simulated data (gain 0), a region is "significant" at the 5 per cent level in 15-21 per cent of runs (column `power_alpha_0.05`: 0.19, 0.19, 0.15, 0.21 for 2, 3, 5, 10 sessions). It should be 5 per cent. The median AUC at gain 0 is 0.47, not 0.50. With the Bonferroni level for 107 regions the rate is 0.0005-0.0075 against a nominal 0.0005. Whether the fault is in the planned test (session-permutation null, Fisher combination) or in the simulation is NOT known yet.
- **Low power.** About 5 usable sessions per region on average (517 region-sessions, 103 regions). At the Bonferroni level, AUC about 0.70 is detected in 10 per cent of runs with 5 sessions and 47 per cent with 10; AUC about 0.62 in 2 and 20 per cent. The plan uses FDR, which is less strict, so real power is somewhat higher; this was not simulated.
- **The pre-registration must not be approved before this is settled.**

### 3. Plan agreed in outline (order matters)
1. Assistant: diagnose the false-positive rate on simulated data only; fix the test or the simulation; rerun the power analysis with the planned FDR procedure.
2. Assistant: revise `preregistration/prereg.md` (still a draft) and `notes/prereg_summary.md` with the corrected test and honest power numbers.
3. Researcher: answer the choices in the summary (item 4, the Melin tag, is now answered), approve and commit the pre-registration. This protects priority against the Melin paper, so it should follow step 1 without delay.
4. Assistant drafts, researcher sends: the reply to Churchland and Melin.
5. Assistant: the registered analysis on all qualifying IBL sessions, then the Steinmetz replication (a few days on this Mac).
6. Assistant: write-up; researcher: read.
7. Oesch data: only after step 5, as an exploratory add-on, if at all.

### 4. Why it is waiting
The Mac is busy with the fly-connectome sweep and the blazar Part C simulation, and the rule is one heavy job at a time. The researcher decided on 29 Nov to wait and will say when to start. **Start at step 1.**


## Session note, 1 Dec 2026: the researcher said "start mouse". Step 1 of the plan (simulated data only)

Nothing touched real neural data. The pre-registration is still an uncommitted draft and has NOT yet been revised.

### Done
- **False-positive cause found and fixed (decision D26).** A unit whose real decode is undefined (all disengaged trials in one fold) got p = 1/(n+1). `UnitResult.p` and `.effect` now return NaN; regression test `test_undefined_auc_gives_nan_p_not_minimum`. With the 3 affected sessions removed, the old 30-session simulation shows 0 of 27 sessions with p ≤ 0.05 at zero effect. `results/power/power_sessions.csv` was corrected (those p-values set to NaN); the old `power_summary.csv` was deleted because its numbers were wrong.
- **Fold scheme changed to class-wise contiguous (decision D27).** `src/decode.make_folds`, `config.FOLD_SCHEME`. On simulated data it keeps the false-positive rate at 5% and raises session-level power about three times (gain 0.5: 0.26 → 0.75). Results: `results/power/cv_scheme_sessions.csv`.
- New script `scripts/study_power.py`: whole-study simulation (all 539 region × session units with their real unit counts, 200 null sequences, Fisher per region, Benjamini–Hochberg across regions; mixed scenarios where a fraction of regions carries an effect).

### Running at the handover (2 Dec 2026, 00:05; the chat session was cleared after this note)
Two detached instances of the whole-study simulation, 9 workers in total (they survive the session):
- `caffeinate -i nice -n 10 .venv/bin/python -m scripts.study_power run classwise 5` (log `results/power/study_classwise.log`)
- `caffeinate -i nice -n 10 .venv/bin/python -m scripts.study_power run classwise 4 reverse` (log `results/power/study_classwise_rev.log`)
- One file per finished session in `results/power/study_classwise/`; 11 of 129 done at 00:03; expected to finish around 03:00-04:00. Check with `ls results/power/study_classwise | wc -l` and `pgrep -f "study_power run"`. If they died, rerun either command; finished sessions are skipped.
- The fly-connectome CPU sweep was stopped at the researcher's request to free cores (restart it from that repo's notes when the mouse runs are done, if the researcher wants). The fly GPU sweep is still running.

### Also done on 1 Dec
- Full test suite with the new folds: 17 passed.
- `preregistration/prereg.md` (draft, uncommitted): §7.1 now describes class-wise folds; §7.2 has the undefined-decode rule. The power paragraph is NOT yet updated.
- `paper/main.tex` Methods and `notes/prereg_summary.md` (decoder bullet) updated and committed.
- Reply to the Churchland lab drafted in `notes/draft_reply_churchland.md` (kept out of git through `.git/info/exclude`; the repo is public). The researcher sends it themselves; they removed the question to Max about overlap ("it can duplicate").
- Open point: `notes/competition.md` (public) summarises and partly quotes Churchland's private email. The researcher was asked whether to reword it; no answer yet.

### Next (resume here)
1. When the simulation has all 129 session files: `.venv/bin/python -m scripts.study_power summarise classwise`. Check calibration at gain 0 (unit level: P(p<=0.05) near 0.05, KS test; region level: BH rejections near 0) and read the power table (`results/power/study_classwise_summary.txt`).
2. Put the power numbers into `preregistration/prereg.md` and `notes/prereg_summary.md` (decision 1 there, "Is the power acceptable?", must be rewritten: the old numbers came from the faulty summary and the old folds). Commit the simulation results and notes (never `preregistration/`).
3. Ask the researcher to approve the one-page summary. After their OK: `git add -f results/glmhmm_states.parquet preregistration/`, commit, push, then start `src.run_decoding` (the researcher wants all cores on the mouse project).
4. Then the Steinmetz replication, figures and the rest of the paper.


## Session note, 2 Dec 2026 (morning): step 1 finished, step 2 written. WAITING FOR THE RESEARCHER'S OK on the pre-registration

Simulated data only. No real neural data touched. `preregistration/prereg.md` is still an uncommitted draft.

### Done
- Whole-study simulation finished (129 sessions, 539 region x session units): `results/power/study_classwise_summary.txt`.
- Its zero-effect tail looked heavy (11 units at p = 1/201, 2.7 expected). Checked in two steps (decision D28): `scripts/calib_diag.py` (four variants) and `scripts/study_null_reps.py` (five more zero-effect realisations of the whole study). Result: unit level 5.1% at the 5% level; regions with Fisher p <= 0.05: 3.8%; any false region after Benjamini-Hochberg: about 1% of studies. **The test is kept unchanged.**
- Power table recomputed against the replicated zero-effect realisations: `results/power/study_mixed_summary.csv` (use this one, not the mixed table inside `study_classwise_summary.txt`).
- `preregistration/prereg.md` (draft): new §8.5 "Calibration and power" (robustness is now §8.6); §11 lists the simulation scripts; §10 no longer limits the run to 2 processes (seeds are per session).
- `notes/prereg_summary.md`: decision 1 rewritten with the new numbers; decision 4 (Melin) marked as answered.
- Tests: 17 passed.

### Next (resume here)
1. **Researcher:** read `notes/prereg_summary.md`, answer decisions 1-3, approve.
2. After the OK: `git add -f results/glmhmm_states.parquet preregistration/`, commit, push. Then start `src.run_decoding` with several workers (the docstring says 2; the researcher wants all cores; check RAM per worker on the first sessions, the Mac has 16 GB, and disk: about 128 GB free).
3. Then the Steinmetz replication, figures and the rest of the paper.
4. Still open: reply to the Churchland lab (`notes/draft_reply_churchland.md`, the researcher sends it); whether to reword `notes/competition.md` (public, partly quotes a private email).
5. The fly-connectome CPU sweep is still stopped.


## PAUSED 3 Dec 2026, 05:00, at the researcher's request ("pause every CPU work")

- The pre-registration was approved and committed on 2 Dec 2026 (commit c378ac5). The real IBL run started the same day (decisions D29: two-stage run, retries, video-error fix).
- State at the pause: 57 of 137 sessions fetched, 53 decoded, 2 skipped for missing video (4ddb8a95, 7082d8ff: check the `[video]` lines in the fetch logs to confirm the reason is genuine). All mouse processes are stopped. Results so far: `results/decoding/<eid>.parquet` (not looked at beyond column structure).
- **To fix before resuming:** 3 sessions gave `KeyError: 'region'` in the decode stage (283ecb4c, 3a3ea015, 6bb5da8f). Likely cause: no region with >= 10 good units among usable data, so the result frame is empty. Confirm, then write a skip file with that reason instead of failing.
- Two Model A decodes in session 02fbb6da took 16 and 22 minutes (normal: 30 s). Check the `seconds` column for more cases; it affects speed only.
- **Resume, only when the researcher says so:**
  `for w in 0 1 2; do nohup caffeinate -i nice -n 10 .venv/bin/python -m src.run_decoding --stage fetch --worker $w --n-workers 3 > results/decoding/fetch_w$w.log 2>&1 & done`
  `nohup caffeinate -i nice -n 10 .venv/bin/python -m src.run_decoding --stage decode --n-procs 7 --wait > results/decoding/decode.log 2>&1 &`
  (move the old logs aside first). Finished sessions are skipped.
- Steinmetz replication: the neural loader is not written yet. A first attempt to list one NWB file's structure by streaming was too slow and failed; download one file instead.
- Still running, not touched: the fly-connectome GPU sweep (`src/sweep.py --device mps`, about 5% CPU).
