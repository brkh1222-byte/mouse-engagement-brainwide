# TASKS: mouse-engagement-brainwide

Work top to bottom. Tick boxes as tasks complete. Read PROPOSAL.md and CLAUDE.md first.

## Phase 0: Setup
- [x] **T0.1** Create `environment.yml`: python 3.11, ONE-api, ibllib/brainbox, ssm or dynamax (JAX), scikit-learn, numpy, pandas, statsmodels, matplotlib, iblatlas and pynwb. Also create `src/config.py`.
  *Done 2026-12-05:* working env is a project-local `.venv` (Python 3.14, versions in `requirements-lock.txt`); conda was not available, so `environment.yml` (py3.11) is untested.

## Phase 1: Checks, behaviour and pre-registration
- [x] **T1.1 Competition check.** Search bioRxiv, arXiv and IBL publications for Melin et al. 2026 and any brain-wide engagement or GLM-HMM Neuropixels analysis. Summarise in `notes/competition.md`. **Flag if overlapping.**
- [x] **T1.2** Write `src/ibl_sessions.py`: connect with ONE (public credentials), list the Brainwidemap sessions, and download trials tables into `data/ibl/trials/`.
  *Done when:* about 459 sessions are listed.
  *Done 2026-12-05:* 459 sessions / 699 insertions / 139 mice listed; all 459 trials tables cached.
- [x] **T1.3** Write `src/glmhmm.py` to fit a 3-state GLM-HMM (Ashwood 2022 design) across mice and label trials.
  *Changed 2026-12-05:* own numpy GLM-HMM (`src/glmhmm_core.py`, tested by `src/test_glmhmm_core.py`) instead of ssm/dynamax; added a block-aware sensitivity variant (`--variant block`).
  *Done when:* states reproduce Ashwood's engaged/biased pattern; `results/glmhmm_states.parquet` and a figure exist.
  *Done 2026-12-05:* engaged (stimulus weight 8.5) + biased-left/right (stimulus 1.8, bias ±1.8) across 459 sessions; figure `results/figures/glmhmm_ibl.png`. Caveats: K=4 still beats K=3 on held-out data, and the biased states follow the block (see notes/plan_changes.md).
- [x] **T1.4 PRE-REGISTRATION.** Write `preregistration/prereg.md` covering:
  - the hypotheses H1–H3;
  - the pre-stimulus window;
  - the session inclusion rule (minimum disengaged trials);
  - covariates, decoder, null and multiple-comparison method.

  **The student reviews it; commit and push before any neural decoding.**
  *Status 2026-12-05:* full DRAFT written (not committed). Open items are marked [STUDENT DECIDE].
  *Done 2026-12-07 (ticked 2026-12-15):* approved by the student with the recommended defaults and committed in 14f3621, before any decoding. Later clarifications/deviations are amendments A1–A12 in `preregistration/amendments.md`.

## Phase 2: Neural features
- [x] **T2.1** Write `src/spikes.py` to get pre-stimulus spike counts per good unit and per region (Beryl atlas), using ONE/brainbox. Cache per session.
- [x] **T2.2** Write `src/covariates.py` for block side, wheel speed, whisker motion energy and trial number.
  *Status 2026-12-05:* T2.1 and T2.2 code written and tested on 3 sessions (features cached only). The full 459-session extraction has not been run yet: it takes about 5–10 min per session, mostly downloading. Use `--delete-raw`.
  *Done by 2026-12-07 (ticked 2026-12-15):* features extracted for all 459 IBL sessions before the prereg commit (prereg §0; revision fixes in notes/plan_changes.md #22–25).

## Phase 3: Decoding
- [x] **T3.1** Write `src/decode.py`: per region × session, nested-CV L2 logistic decoding of engagement with covariates, plus the session-permutation null. Test it on 10 sessions first.
  *Status 2026-12-07:* done. 10-session test passed (src/test_decode.py; results/decode/primary_test10). Full primary run launched 17:00 (results/decode_queue.log).
- [x] **T3.2** Full run on the Mac (8 cores shared with another job; no H100 available, 2026-12-07), then region aggregation (Stouffer + FDR) into `results/region_effects.csv`.
  *Done 2026-12-12 (ticked 2026-12-15):* primary (2026-12-08; 344 sessions decoded, 342 with a donor null, 168 regions tested) and all sensitivity analyses S1, S3–S7, S9, S10 plus A10_pooled finished; region tables in `results/region_effects*.csv` (notes/plan_changes.md #34–39).
- [x] **T3.3** Brain map figure (iblatlas swanson/flatmap).
  *Done 2026-12-15:* `results/figures/brainmap_engagement.png` (`src/plot_brainmap.py`): primary K=3 and S7 K=4 Swanson maps + K=3 vs K=4 scatter. Also `results/figures/sensitivity_overview.png` (`src/plot_sensitivity.py`) and H1/H2 in `results/h1_h2_summary.json` (`src/h1_h2.py`).

## Phase 4: Replication
- [x] **T4.1** Write `src/steinmetz.py` to load Steinmetz 2019 (DANDI 000017 or Figshare), fit the GLM-HMM and decode the same way.
  *Changed 2026-12-05:* use a 3-choice (left/right/no-go) GLM-HMM, since no-go is a valid response in that task (see notes/plan_changes.md). Split into **T4.1a** (behaviour: trial streaming + GLM-HMM) and **T4.1b** (neural loading + decoding; only after the prereg is committed).
  - [x] **T4.1a** done 2026-12-05: 39 sessions / 10 mice / 10,050 trials; `results/steinmetz_glmhmm_states.parquet`, `results/figures/glmhmm_steinmetz.png`.
  - [x] **T4.1b** neural part (after the prereg is committed). *Status 2026-12-07:* feature extraction running (`src/steinmetz_features.py`, log `results/steinmetz_features.log`); decoding waits for the IBL primary run. *Done 2026-12-14 (ticked 2026-12-15):* 8 Steinmetz analyses (`src/decode_steinmetz.py`, amendments A11, A12), notes/plan_changes.md #40.
- [x] **T4.2** Compute the cross-dataset Spearman correlation over shared regions, with a figure.
  *Done:* correlation 2026-12-14 (`src/h3.py` → `results/h3_summary.json`; H3 not supported, ρ = −0.20, p = 0.83, 24 shared regions); figure 2026-12-15 (`src/plot_h3.py` → `results/figures/h3_ibl_vs_steinmetz.png`).

## Phase 5: Write-up
- [x] **T5.1** Write `paper/notes.md` with bullet results and deviations from the pre-registration. **The student writes the paper text personally.**
  *Status 2026-12-15:* `paper/notes.md` written (bullet results: confirmatory, amendments, exploratory, deviations, issues found). H1 not supported (0/168 regions q < 0.05; S7 K=4: MD q = 0.009), H2 not supported (p = 0.633), H3 not supported (ρ = −0.20, p = 0.83). At the student's explicit request an **AI-drafted** manuscript was also made (`paper/draft_paper_ai.md` / `.html`, labelled as AI-drafted, with an AI-use statement), plus `paper/numbers_provenance.md` and `paper/verify_results.py`. The student must check, understand and rewrite it in their own words before any submission. Figures T3.3/T4.2 are referenced as placeholders (made on another branch).
