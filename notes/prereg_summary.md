# Pre-registration: one-page summary for approval

The full text is `preregistration/prereg.md`. It is a draft and is **not committed**. Once you approve it, it is committed and never edited again; later changes go in dated amendments. No brain-activity analysis has been run on real data, and the code refuses to run one until the file is committed.

## Decisions I need from you

**1. Is the power acceptable? (the main concern)**
Mice are clearly disengaged on only 4.4% of trials. So only **137 of 459 sessions (71 mice)** have at least 30 disengaged and 30 engaged trials, and 128 of those (69 mice) also have the video needed for the movement control. That leaves 517 region-by-session units and 103 brain regions with 2 or more sessions (half of them with 3 or fewer).
- **A (recommended): keep the rule.** Relaxing it after seeing the counts adds sessions whose decoders are tested on about 4 disengaged trials per fold. A null result is then reported honestly as "no effect large enough to detect". A simulated power analysis is running and will say how large that is.
- B: lower the posterior threshold from 0.8 to 0.7 (160 sessions). More data, noisier labels.
- C: lower the minimum to 20 trials per class (180 sessions, 89 mice). More data, but each decoder is tested on fewer disengaged trials.

**2. H2's sensory comparison group is thin.**
H2 says engagement is more decodable in midbrain and frontal-motor regions (54 units) than in sensory cortex. Primary sensory areas alone give only 18 units, and three of the seven have none.
- **A (recommended, already in the draft): widen the sensory group** to all visual, auditory and somatosensory cortex (31 units). This used unit counts only, not activity.
- B: keep primary areas only and accept a weak test.
- C: drop H2 to exploratory.

**3. Steinmetz replication (H3) may be weak.**
Steinmetz sessions are short (median 252 trials). With the 30-trial rule only 8 of 39 sessions pass.
- **A (recommended, already in the draft): use 20 trials per class for Steinmetz** (22 sessions, 9 mice), and add Steinmetz's own Go-versus-Miss comparison as a secondary analysis.
- B: keep 30 and accept that H3 is probably untestable.
- C: make Steinmetz's own definition the primary label. More sessions, but H3 would then compare two different definitions of engagement.

**4. The unpublished "Melin et al." IBL dataset.** Its topic is still unknown. The plan stays valid either way. Sending the drafted email to the Churchland lab before committing would remove the doubt.

## What the plan says, in plain words

- **Question.** Before the stimulus appears, which brain regions' activity tells an engaged mouse from a disengaged one, once the block prior, movement and time in session are accounted for? Does the map of regions agree with a second dataset from another lab?
- **Engagement labels (done, behaviour only).** A model of each mouse's choices (GLM-HMM, 4 states, chosen by cross-validation) labels each trial. Two states follow the stimulus closely (engaged) and two mostly ignore it (disengaged). A trial is labelled only when the model is at least 80% sure. The model reproduces the published result (Ashwood 2022). The labels do not track block side.
- **Hypotheses.**
  - H1: at least one region carries engagement information after the controls.
  - H2: midbrain and frontal-motor regions carry more than sensory cortex.
  - H3: the IBL region map correlates with the Steinmetz region map.
- **Brain data.** Spike counts of well-isolated neurons, 400 to 100 ms before the stimulus, grouped by brain region (10 or more neurons per region and session).
- **Controls.** Block prior, wheel speed, face movement from video, position in the session and reward so far are regressed out of the activity before decoding.
- **Decoder.** Regularised logistic regression, tested on trials it did not see. Each test fold holds one fifth of the engaged trials and one fifth of the disengaged trials, each taken as a consecutive stretch in time. (Changed on 1 Dec 2026: with plain consecutive blocks, 6 sessions could not be decoded and power was about three times lower in simulation.)
- **What counts as chance.** The same decoding is repeated with the label sequences of 200 other sessions from other mice, stretched to the same length. This matters because disengagement piles up at the end of sessions (13% of trials in the last tenth, against 3–5% before), and recordings drift over time. Shuffling trials would make almost any region look significant.
- **Statistics.** Session results are combined per region (Fisher's method), with false discovery rate control at 5% across regions.
- **Fixed in advance.** Which outcomes mean what, including "no effect", and a list of robustness checks that cannot change the main conclusions.
- **Already seen.** All behaviour, unit counts per region, and one session's spike files (file-format check only).

## Changes from the original proposal
- The null is built from other sessions' real label sequences (the proposal said "session permutation"; an interim plan had used simulated sessions).
- The block prior is inside the behaviour model, not only a covariate.
- "Survives movement controls" is part of H1 instead of a separate hypothesis.
- All 23+ choices are logged with reasons in `notes/decisions.md`.
