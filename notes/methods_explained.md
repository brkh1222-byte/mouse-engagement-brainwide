# Methods, explained in plain language

These are study notes for the student. They are not paper text: write the paper in your own words. Each section points to the code that does the work.

---

## 1. The IBL task and data (src/ibl_sessions.py)

* A head-fixed mouse sees a grating on the left or right of a screen and turns a wheel to move it to the centre. A correct turn gives water. Contrast varies from 100% down to 0%; at 0% the mouse can only guess.
* **Blocks:** after the first 90 trials, the stimulus appears on one side 80% of the time for a stretch of trials (a "block"), then switches to the other side. A good mouse learns this and leans toward the likely side. This is the **block prior**.
* The **Brain-Wide Map (BWM)** is 459 sessions from 139 mice, each with 1–2 Neuropixels probes (699 probes in total). We get the list from the IBL database by asking for every session with the tag `Brainwidemap`.
* **ONE** is IBL's Python client. `one.load_dataset(eid, "_ibl_trials.table.pqt")` downloads one session's trial table. An `eid` is a session ID; a `pid` is a probe-insertion ID.
* **Choice coding (checked in the data):** in IBL, `choice == -1` means the mouse reported "stimulus on the right". In our model `y = 1` means "right".

## 2. GLM-HMM (src/glmhmm_core.py, src/glmhmm.py)

* **Logistic regression (the GLM part):** P(choose right) = sigmoid(w · x). The inputs x are the stimulus, the previous choice, "win-stay/lose-switch" (previous choice × whether it was rewarded) and a constant (the bias). A big stimulus weight means "choices follow the stimulus". A big bias weight means "prefers one side whatever the stimulus".
* **Hidden Markov model (the HMM part):** the mouse switches between a few hidden *states*. Each state has its own logistic regression. A transition matrix A gives the chance of switching state from one trial to the next. A[i,i] near 1 means states last many trials. The expected stay length is 1/(1 − A[i,i]) trials.
* **Fitting with EM:** guess the parameters, then repeat two steps. (E) Work out how likely each state was on each trial (the *posterior*), using the forward-backward algorithm. (M) Refit each state's regression, weighting each trial by how likely it was in that state, and re-count the transitions. Every round makes the fit at least as good. We restart from several random starting points and keep the best fit.
* **Priors (MAP):** a Gaussian prior on the weights stops them from growing huge. A Dirichlet prior on transitions stops any probability from being exactly zero. These are the same choices as in Ashwood et al. (2022).
* **Global and per-mouse fits:** we first fit all mice pooled together. We then refit each mouse starting from the pooled answer. This keeps "state 1" meaning the same thing in every mouse.
* **Choosing the number of states (cross-validation):** fit on 80% of the sessions, then measure how well the model predicts the held-out 20%. "Bits per trial vs K=1" is how much better each model predicts held-out choices than a single logistic regression. More states always fit the *training* data better, so only held-out scores are fair.
* **Labels:** a trial is "engaged" if P(engaged state) > 0.8 and "disengaged" if it is < 0.2. Otherwise it gets no label and is left out.
* **Testing the code:** `src/test_glmhmm_core.py` simulates fake mice with known states and checks that the fit recovers them. It recovered 94% of the hidden states and weights within about 0.3.
* **Watch out:** in BWM sessions a "biased-left" state can simply mean the mouse is *using the left block prior well*. That is not disengagement. We check how states line up with blocks. We also fit a variant with the block side as an extra input (`--variant block`), so that "biased" must mean biased *beyond* what the block explains.

## 3. Steinmetz 2019 behaviour (src/steinmetz.py)

* There are 39 sessions from 10 mice. Data come from DANDI 000017 as NWB (HDF5) files. We stream only the trial table (a few kB) instead of downloading 14.7 GB.
* There are three possible responses: left, right, or **no-go** (holding still). No-go is correct when there is no stimulus. Missing a visible stimulus is the typical sign of disengagement. So we use a **3-choice (softmax) GLM-HMM**: each state predicts P(left), P(right) and P(no-go).
* The "engaged" state is the one with the highest predicted accuracy. There are no blocks, so the block confound does not exist here.

## 4. Neural features (src/spikes.py)

* **Spike sorting** turns raw voltage into clusters (putative neurons) and spike times. **Good units** are clusters that pass IBL's three quality metrics (`clusters.metrics.label == 1`).
* **Brain region:** histology tells us where each recording channel was in the Allen atlas. The **Beryl** mapping groups the fine Allen labels into standard regions. "root" or "void" means the channel is outside the brain or unassigned; drop these.
* **Pre-stimulus window:** we count spikes from 400 to 100 ms *before* the stimulus. The window ends 100 ms early so that no stimulus response can sneak in.
* Checked against IBL's own loader (`brainbox.io.one.SpikeSortingLoader`) on one probe. See notes/plan_changes.md for the result.

## 5. Covariates (src/covariates.py)

* These are things that could make a region look as if it "predicts engagement" when it does not: block prior, wheel movement, face/whisker motion energy from the cameras, licking, and trial number (fatigue/satiety drift). Pupil is stored but not regressed out by default (decision for the pre-registration).
* Before stimulus onset, IBL requires the mouse to hold the wheel still. So pre-stimulus wheel speed is near zero by design, and **whisker/face motion energy is the main movement control**.

## 6. Decoding engagement from pre-stimulus activity (src/decode.py; prereg §4–7, amendments A1–A7)

**The question for one region in one session:** can we tell, from this region's spike counts just *before* the stimulus appears, whether the mouse is in the engaged or the disengaged state on that trial, beyond what block prior and movement already tell us?

* **Trials used:** trials with a choice, a confident label (P(engaged) > 0.8 or < 0.2), a valid stimulus time, no first movement inside the window, and no missing covariate. Sessions need ≥ 20 trials of each label. Regions need ≥ 5 good units (root/void excluded).
* **Features:** each unit's spike count in [−0.4, −0.1] s before stimulus onset, square-rooted. Square-rooting makes count noise roughly the same size for slow and fast neurons.
* **Removing the confounds ("residualisation"):** block prior and movement could change both neural activity and the engagement label. For each unit we fit a straight-line regression: counts ≈ intercept + block indicators + wheel speed + whisker motion energy. Then we keep only what is left over (the residual). The decoder therefore only sees activity that the covariates cannot explain.
* **Decoder:** L2-regularised logistic regression. It finds a weighted sum of the residual counts that best separates engaged from disengaged trials. "L2" pulls the weights towards zero, which protects against overfitting with many neurons and few trials. "Balanced" means each class counts equally, even though engaged trials are more common.
* **Nested cross-validation (no peeking):** the trials are split into 5 parts. Each part is the test set once; the other 4 parts are used for training.
  * Inside the training set, a second 3-way split picks the regularisation strength C (13 values from 0.001 to 1000).
  * The residualisation regression and the z-scoring are fitted on training trials only, then applied unchanged to the test trials.
  * So the test trials never influence any choice the model makes. This is checked in `src/test_decode.py`: on pure noise the average AUC is 0.4965 ± 0.0046 (150 repeats), i.e. no leakage.
* **Score, ROC AUC:** the probability that a randomly chosen engaged trial gets a higher decoder score than a randomly chosen disengaged trial. 0.5 = chance, 1 = perfect.
* **Why not just compare with 0.5? The session-permutation null.** Engagement comes in long stretches (dwell ~18–30 trials), and disengagement piles up late in sessions. Neural activity also drifts slowly over a session (electrode drift, satiety, ...). A decoder can then "predict" engagement just by reading the time in the session.
  * To measure this, we run the exact same pipeline on the same neural data, but with the label sequences of up to 200 *other* mice's sessions, laid over this session from trial 1 onward.
  * Those labels have the same kind of slow structure but no real link to this brain. The AUC they reach is the drift-only baseline. In the 10-session test the null sits above 0.5, as expected (numbers in the handback).
  * p = (1 + number of null AUCs ≥ real AUC) / (1 + number of nulls).
  * Effect size = real AUC − median null AUC.
* **Covariate-only AUC:** the same decoder, given only block prior and movement (no neurons). It shows how much of engagement is already predictable without the brain.
* **Combining sessions and regions (aggregation step):**
  * Stouffer's method turns each session's p into a z-score; z values are summed and divided by √n, giving one combined z per region (regions in ≥ 3 sessions).
  * Benjamini–Hochberg FDR at q = 0.05 controls the expected fraction of false discoveries among the significant regions.
  * H2 compares region effect sizes of the two pre-registered groups (Mann–Whitney U).
  * H3 compares the order of region effect sizes between IBL and Steinmetz (Spearman).

## 7. Check with 4 states (S7, behaviour only; src/glmhmm_k4.py)

* **Why:** held-out likelihood kept improving from 3 to 4 states, and Mohammadi et al. 2025 found 4 states in IBL block sessions. So we asked: does the extra state change which trials count as "disengaged"?
* **How states are turned into engaged/disengaged with 4 states:** for each mouse, a state counts as "engaged-type" if its stimulus weight is above the halfway point between the mouse's strongest and weakest stimulus weights. P(engaged) is the sum over engaged-type states, and the same 0.8/0.2 thresholds apply.
* **What came out:**
  * The 4-state model splits the old "engaged" state into **two high-stimulus-weight states with opposite side biases** (global stimulus weights 8.9 and 8.5; biases +1.4 and −0.8).
  * It keeps **two low-stimulus-weight biased states** (stimulus weights 1.5 and 1.3; biases −1.8 and +1.7), as in Mohammadi et al. 2025.
  * The engaged-but-biased states follow the block: engaged-left covers 54% of trials in left blocks vs 36% in right blocks.
* **Agreement with the 3-state labels:** Cohen's κ = 0.55 on the 190,609 trials labelled by both models. This is only moderate agreement.
  * Trials the 3-state model called engaged almost always stay engaged (150,128 of 158,304).
  * But of the trials the 3-state model called *disengaged*, about 55% fall into an *engaged-type* state under K=4. These are mostly trials where the mouse still follows the stimulus but leans towards the block side.
  * Only 215 sessions (vs 368) pass the 20/20 rule with the 4-state labels.
* **What this means:** part of what the 3-state model calls "disengaged" is a mouse that is still engaged but using the block prior. This is why controlling for the block prior in decoding is essential, and why S7 should be reported next to the main result.
* **Cohen's κ:** agreement between two labelings, corrected for the agreement you would get by chance. 1 = perfect, 0 = chance level. The 3-state vs block-aware 3-state comparison gave κ = 0.95.
* **Caveat:** in 50 of 139 mice only one of the four states passes the halfway rule, so the mapping depends on the mouse. The rule is crude, which is one more reason to keep K=3 primary.

## 8. Sensitivity analyses S5 and S6 (src/decode.py; amendments A8, A9)

* **S5, decoding within one block side:** IBL mice adapt to 80/20 blocks, and a "biased-left" state can partly be the mouse sensibly following a left block. S5 keeps only the 50/50 block plus the blocks of one side (run once for the left side and once for the right). Within one side, a biased state cannot be the mouse following the *opposite* block. A region "survives" S5 if it is significant on both sides.
* **S6, pseudo-session null:** instead of borrowing labels from other mice, we let the mouse's own fitted GLM-HMM play the session again on the same stimuli. Its states switch randomly with the fitted transition probabilities, and its choices follow the fitted weights. We then label these simulated choices exactly like the real ones. These labels look like real engagement sequences for this mouse and this stimulus order, but are unrelated to its brain activity. This is the IBL Brain-Wide Map's own "pseudo-session" idea, applied to engagement labels.

## 9. Steinmetz neural features (src/steinmetz_features.py)

* The NWB files are read in pieces over the internet. Only spike times, the unit and electrode tables, and the behaviour traces are fetched, never the large waveform arrays.
* **Good units:** Steinmetz's own manual-curation flag (`phy_annotations >= 2`: "good" or "unsorted", not multi-unit), as the dataset documentation recommends.
* **Region of a unit:** the brain area of the electrode channel where the unit's waveform is largest. It is translated to the same Beryl atlas level as IBL. Some Steinmetz labels are coarser than Beryl (e.g. "ACA" instead of ACAd/ACAv). Those cannot be placed and are excluded, as pre-registered. *(Update 2026-12-15: amendments A10 and A10-list later added 13 pooled regions such as "ACA" = ACAd + ACAv, built the same way in both datasets. They are used only for H3; see preregistration/amendments.md.)*
* **Covariates:** wheel speed, face-video motion energy (Steinmetz has a single camera filming the face), licks, pupil area, all in the same pre-stimulus window.


## 10. H1 and H2 from the region table (src/h1_h2.py; added 2026-12-15)

* **H1** asks: does at least one region pass the false-discovery-rate cut? For each tested region (≥ 3 sessions), the Stouffer z gives a one-sided p-value, p = 1 − Φ(z). The Benjamini–Hochberg (BH) procedure turns the 168 p-values into q-values. Sort the p-values from small to large; the q-value of the k-th smallest is roughly p × 168 / k, made non-decreasing. "q < 0.05" means that if you call every region with q < 0.05 a discovery, you expect at most 5% of those discoveries to be false.
* **H2** asks: are effect sizes in Group A (midbrain/frontal/motor) larger than in Group B (primary sensory cortex)? The **Mann–Whitney U test** pools both groups, ranks all effect sizes, and asks whether Group A's ranks are higher than chance would give. U / (n_A × n_B) is the probability that a randomly picked A region beats a randomly picked B region (0.5 = no difference). It uses ranks, so one extreme region cannot dominate.
* The script recomputes both from `results/region_effects.csv` and checks that the answer matches `results/region_summary.json` (it does; the tiny 1e-6 differences come from rounding in the CSV).

## 11. Reading the result figures (src/plot_brainmap.py, src/plot_h3.py, src/plot_sensitivity.py; added 2026-12-15)

* **Swanson flatmap** (`brainmap_engagement.png`): Swanson's drawing unfolds the whole mouse brain into one flat 2-D picture, so every region is visible at once (a slice would hide most regions). iblatlas colours each Beryl region by a value. Red = real decoding beats the session-permutation null (effect > 0); blue = worse than the null; grey = not tested. Colour stops at ±0.10 AUC, so a few extreme regions do not wash out the rest. A region with only 3 sessions can look dark red by chance (MS is an example).
* **K=3 vs K=4 panel:** each dot is one region tested in both analyses. If both label sets captured the same brain signal, the dots would follow the diagonal. Spearman ρ is the correlation of the two *rankings*. The two analyses use the same neurons, so this agreement is not an independent replication.
* **H3 scatter** (`h3_ibl_vs_steinmetz.png`): one dot per region shared by both datasets. H3 predicted a positive rank correlation. The **permutation p** comes from shuffling which Steinmetz value goes with which IBL region 10,000 times. p is the fraction of shuffles whose ρ is at least as large as the real ρ. It asks "how often does pure chance pairing give a correlation this high?"
* **Sensitivity overview** (`sensitivity_overview.png`): every analysis has its own BH-FDR. A region that passes in only one analysis out of eleven is fragile: it depends on one particular analysis choice. Panel B shows each such region's q-value in every analysis, so you can see this directly.

## 12. Post-hoc checks, EXPLORATORY (src/exploratory_posthoc.py; added 2026-12-15, after all results were seen)

* **The "−inf veto" in Stouffer's method.** A session's z is Φ⁻¹(1 − p). The registered session p is (1 + #null ≥ real)/(1 + n_null). If the real AUC is at or below *every* null AUC, p = 1, and Φ⁻¹(0) = −∞. One such session makes the region's summed z equal −∞, so the region gets p = 1, whatever its other sessions show. This happens by chance about once per (n_null + 1) pairs. So regions with many sessions (MRN, 74 sessions) are the most likely to be hit, and sessions with few donors are the most likely to cause it. The code does exactly what the pre-registration formula says; the formula has this flaw. A fix (e.g. a "mid-p" value, p = (0.5 + #null > real + 0.5·#ties)/(1 + n_null), which can never be exactly 1) would be a **deviation** and needs a dated amendment that the student decides on.
* **One-sample t-test on the effects** (a different region statistic, exploratory). Per region: t = mean effect / its standard error, compared against 0. It has no veto. But it ignores how spread out each session's null is, so it is not a replacement for the registered test.
* **Reliability and the "attenuation ceiling".** Every region's effect is measured with noise (its standard error). If the real differences between regions are small compared with that noise, two datasets cannot agree on the ranking, even if the brain works the same way in both. Reliability ≈ 1 − (average squared standard error) / (variance of the effects across regions). Reliability is 1 if all differences are real and ≤ 0 if they look like pure noise. The highest correlation you can expect between two noisy measures is √(reliability₁ × reliability₂). This is Spearman's classic correction for attenuation (1904). It is a rough estimate: it treats regions as independent, but they share sessions.

## 13. Amendment A13: the mid-p session p-value (src/aggregate.py `--p-method a13_midp`, src/run_a13.py; added 2026-12-15)

* **Why it was needed.** See §12: under the registered formula one session with p = 1 turns a whole region's Stouffer z into −∞. A13 (preregistration/amendments.md) replaces only the session p-value. It was written after the registered results were seen, so it is a post-hoc correction, and the registered results are always reported next to it.
* **What a permutation p-value is, step by step.** For one region in one session we have the real AUC and n_null null AUCs (decoders trained on other mice's label sequences). Put the real AUC in the same pile as the null AUCs: n_null + 1 numbers. If the brain carries no information about engagement, the real AUC is just one more draw from the same pile, so it is equally likely to land at any rank.
  * The **registered** p asks: "what fraction of the pile is at least as large as the real AUC?" It counts the real AUC itself, so the answer is (1 + #null ≥ real)/(1 + n_null). If the real AUC is the smallest number in the pile, every number is ≥ it, and p = 1 exactly.
  * The **mid-p** counts the numbers that are clearly larger in full, but numbers that are *exactly equal* (the real AUC itself, plus any exact ties) only by half: p_mid = (#null > real + 0.5·#null = real + 0.5)/(n_null + 1). The idea is that "equal" is half way between "larger" and "smaller". It is a standard correction for p-values that can only take a few values (Lancaster 1961).
* **Worked example, 3 null AUCs.** Null = 0.62, 0.66, 0.70.
  * Real = 0.60 (below all): registered p = 4/4 = 1 → z = −∞. Mid-p = (3 + 0 + 0.5)/4 = 0.875 → z = Φ⁻¹(0.125) = −1.15. Bad session, but finite.
  * Real = 0.75 (above all): registered p = 1/4 = 0.25; mid-p = 0.5/4 = 0.125.
  * Real = 0.66 (tied with one null): registered p = 3/4; mid-p = (1 + 0.5 + 0.5)/4 = 0.5.
* **Properties.**
  * It is always strictly between 0 and 1 (smallest 0.5/(n+1), largest (n + 0.5)/(n+1)), so Φ⁻¹ is always finite and no session can veto a region.
  * When there is no real effect, the mid-p is on average exactly 0.5, so the session z-values average 0, as Stouffer's method assumes. The registered p averages a bit more than 0.5, which pushed z slightly negative.
  * With very few null decodes, the session z can only take a few values (with 1 donor: +0.67 or −0.67). These z-values vary less than a true normal variable, so the combined test is a little **conservative** (it finds fewer significant regions than it should, never more). That matters most for the Steinmetz donor-null analyses (1–5 donors per session).
  * Without ties, mid-p = registered p − 0.5/(n_null + 1). With 200 donors that is a change of 0.0025, which is tiny for a single session. The big change is only for the p = 1 sessions, which go from z = −∞ to about −2.8 (n_null = 200).
* **What did not change.** Which sessions and regions are used (≥ 3 sessions), Stouffer's formula, BH-FDR with the same families, effect sizes, H2 and H3. H2 and H3 use effect sizes, not p-values, so A13 cannot change them; the driver checks this.
* **Why not just drop the p = 1 sessions?** Those are exactly the sessions that speak *against* an effect. Dropping them would make every region look better than it is.
* **How the outputs are made safe.** `src/run_a13.py` first re-runs the *registered* aggregation on the copied iMac A files and checks that it reproduces the committed tables cell for cell, and that the null files reproduce the stored p-values. Only then does it write the `*_A13` files. The committed registered files are never overwritten.
* **Tests:** `src/test_aggregate_a13.py` (hand-computed cases incl. all nulls above the real AUC, ties, 1–2 null values; calibration under a true null; the registered path unchanged; end to end on fake decode folders).
* Citation (checked 2026-12-15 against zbMATH and reference lists; issue number still to check): Lancaster, H. O. (1961). Significance tests in discrete distributions. *Journal of the American Statistical Association* 56, 223–234.
