# T1.1 Competition check

Searched on 2026-12-05: web search (bioRxiv, arXiv, PubMed, Europe PMC), the IBL publications page, the bioRxiv/Crossref/PubMed/arXiv APIs, and the IBL public database's own dataset tags (read through ONE).
Every item below was opened or its metadata was pulled from an API on that date. Items marked "not verified" could not be opened.

## Verdict

**No published paper or preprint found that does what this project does.** That means a region-by-region Neuropixels map of GLM-HMM engagement state in the IBL Brain-Wide Map, with block-prior/movement controls and a cross-lab replication.
**One real risk remains, rated medium to high: an upcoming IBL paper by Max Melin (Churchland lab, UCLA)** whose content we cannot see yet (details below). If it uses BWM data for engagement states, it would overlap with H1/H2. It would probably not overlap with the cross-lab replication (H3). Because of that, **the replication in Steinmetz plus the explicit block-prior control should be the main selling point, not a side analysis.**

## 1. The "2026_Q2_Melin_et_al" tag: biggest open risk

* The IBL public database (openalyx, checked via ONE on 2026-12-05) lists the tag `2026_Q2_Melin_et_al` as `protected=True, public=False`. Its description reads: *"Placeholder for Melin publication to protect trials and camera datasets that have been manually extracted"*. The public account can see **0 datasets** under it, so we cannot tell which sessions it covers.
* Maxwell D. Melin's UCLA PhD dissertation (mentor Anne Churchland, defence 7 May 2026) is titled **"Behavioral state, movements, and decision-making across timescales"**. Source: https://mstp.healthsciences.ucla.edu/event/dissertation-defense-max-melin/ (title and mentor verified; no abstract on the page; full text not found).
* NeuroLens (Lyu, …, Melin, … ; arXiv:2610.02864, posted 2 Oct 2026; https://arxiv.org/abs/2610.02864) cites "Melin, 2026" (the dissertation) as the source of **chronic Neuropixels recordings from one IBL mouse**, tracked over 53 daily sessions as it learned the IBL task. It also cites Melin et al. "Large scale, simultaneous, chronic neural recordings from multiple brain areas" (bioRxiv 2023/24). (These details come from the NeuroLens HTML full text.)
* Melin is second author on Yin, Melin et al. 2025 (below), the main paper on GLM-HMM engagement states and neural activity.
* **Reading:** the upcoming Melin paper is probably about behavioural state (engagement) and movements in the IBL task. It seems to use *chronic multi-area recordings* with manually extracted trials/camera data, not the 459-session BWM. That is an inference, not a fact. **Overlap: possibly serious for the general claim "IBL Neuropixels activity reflects GLM-HMM engagement"; probably small for a 240-region BWM map with block control and Steinmetz replication.**
* **Action:** before submitting, search bioRxiv for "Melin" + "engagement"/"behavioral state" again, and check whether the tag has become public. Optionally the student (or mentor) can politely email the IBL/Churchland lab to ask about scope.

## 2. Closely related, already published (must be cited; not direct competition)

| Work | Verified link | What it does | Overlap |
|---|---|---|---|
| Yin, Melin, Rojas-Bowe, Sun, Couto, Gluf, Kostiuk, Musall, Churchland (2025). *Spontaneous movements and their relationship to neural activity fluctuate with latent engagement states.* Neuron 113:3048–3063 | doi:10.1016/j.neuron.2025.06.001 (PubMed 40602403) | 3-state GLM-HMM; **cortex-wide widefield imaging** in an **auditory** task (not IBL visual task). Disengagement means higher trial-to-trial variance and more task-unrelated movement. | Same idea, different method/task. Also, **movement explains much of the disengaged-state activity**. That is a key reason we must control for movement. **Correction:** PROPOSAL.md calls this "widefield imaging (dorsal cortex)" in IBL. It is widefield in an auditory task. |
| Mohammadi, Ashwood, IBL, Pillow (2025). *Identifying the factors governing internal state switches during nonstationary sensory decision-making.* Nat Commun 16 | doi:10.1038/s41467-025-66738-0 | Behaviour only. GLM-HMM with input-driven transitions on IBL **biased-block** data. The best model has **4 states** (2 engaged, 2 disengaged, each left/right biased), and **biased states track the block**. | Behaviour only, no neural data. Very important for our GLM-HMM design: in BWM sessions (all have blocks), a plain 3-state model may mix "disengaged" with "block bias". |
| Ashwood et al. (2022). *Mice alternate between discrete strategies during perceptual decision-making.* Nat Neurosci 25:201–212 | doi:10.1038/s41593-021-01007-z | Behaviour-only GLM-HMM on IBL mice | Method source |
| IBL et al. (2025). *A brain-wide map of neural activity during complex behaviour.* Nature 645:177–191 | doi:10.1038/s41586-025-09235-0 | BWM dataset; stimulus/choice/feedback/movement encoding | Dataset; no engagement states |
| Findling, Hubert, IBL et al. (2025). *Brain-wide representations of prior information in mouse decision-making.* Nature 645:192–200 | doi:10.1038/s41586-025-09226-1 | Block prior decodable brain-wide, also **pre-stimulus** | Main confound for us; the source of the session-permutation (pseudo-session) null idea |
| Steinmetz, Zatka-Haas, Carandini, Harris (2019). *Distributed coding of choice, action and engagement across the mouse brain.* Nature 576:266–273 | doi:10.1038/s41586-019-1787-x | Engagement signals in pre-stimulus activity (engagement defined from behaviour/epochs, not GLM-HMM) | Replication dataset; prior result for H2 |
| Stringer et al. (2019). *Spontaneous behaviors drive multidimensional, brainwide activity.* Science 364 | doi:10.1126/science.aav7893 | Movement drives brain-wide activity | Motivation for movement control |
| Shaker, Schroeter, Birman, Steinmetz (2026). *The midbrain reticular formation in contextual control of perceptual decisions.* Neuron | doi:10.1016/j.neuron.2026.04.003 | MRF/MRN pre-stimulus activity predicts **lapses in contextual control** (different task) | Supports H2 (MRN); cite |
| Zang, Khanal, Förster, IBL, Churchland, Urai (2026). *Age-related changes in behavioural and neural variability in a decision-making task.* Nat Commun (bioRxiv 10.1101/2025.08.22.671763) | doi:10.1038/s41467-026-74227-1 | IBL task, Neuropixels, neural variability by age | Not about engagement states |

## 3. Checked and judged NOT overlapping

* Burk & Averbeck (2026), *Consensus across limbic areas predicts motivational disengagement*, bioRxiv doi:10.64898/2026.07.28.741314. **Macaques**, limbic areas. One web-search summary wrongly said it used IBL data; the bioRxiv API abstract shows it does not. Cite as related.
* Lawrence, Yezerets, Janak, Charles (2026), *Uncovering internal states with a robust shared-state multi-neuron GLM-HMM framework*, bioRxiv doi:10.64898/2026.06.27.734988. A method paper (GLM-HMM fit to neurons); no IBL or Steinmetz data.
* Schartner, Liu, IBL, Fiete, *Broadcast, structured, and sequence-dominated: brain-wide computation at cellular resolution in mice*, bioRxiv doi:10.1101/2025.07.30.667641 (v2 2026-06-01). BWM, but no engagement states.
* Liu, Schartner, IBL, Fiete, *How learned expectations shape brain-wide responses*, bioRxiv doi:10.64898/2025.12.15.694430. BWM prior modulation, not engagement.
* Ahmadlou et al. (2025), *A subcortical switchboard for perseverative, exploratory and disengaged states*, Nature, doi:10.1038/s41586-025-08672-1. Optogenetics of the **median raphe** nucleus. **Name clash:** in that paper "MRN" means *median raphe*. In the Allen/Beryl atlas used by IBL, "MRN" means *midbrain reticular nucleus*. Do not mix them up when writing.
* IBL dataset tag `2026_Q3_Miska_et_al` ("Role of prethalamus and basal ganglia in generating decision and bias signals. Unpublished.") is about decision/bias signals, not engagement. Low risk.
* Reanalysis repo github.com/anasnadeem30/ibl-glmhmm-individuality (exists; created 2026-10-23): "replication of Ashwood et al. 2022 plus tests of individuality and reproducibility". Behaviour only.
* Search noted: **this project's own GitHub repo (github.com/brkh1222-byte/mouse-engagement-brainwide) is public and shows up in searches**, with the full plan visible. Anyone can see the idea. That is fine for openness and priority, but be aware of it.

## Searches with no relevant hits
"GLM-HMM" + Neuropixels/brain-wide (PubMed: 0 hits); Europe PMC (preprints included) for GLM-HMM/engagement/disengagement × IBL/Neuropixels/brain-wide 2023–2026 (127 hits screened by title); bioRxiv/arXiv web searches for brain-wide engagement-state decoding in BWM.
