# T1.1 Competition check (2026-11-24, re-checked same day)

**Verdict: PARTIAL overlap, not substantial — proceed.** No paper, preprint or Cosyne 2025–2026 abstract decodes GLM-HMM engagement region by region from pre-stimulus spiking in the IBL Brain-Wide Map, or replicates such a map in Steinmetz 2019. The one open risk is the unpublished IBL dataset tag "2026_Q2_Melin_et_al" (below).

Sources searched (second pass): web/Google Scholar-style searches, bioRxiv/openRxiv, arXiv, OpenAlex (Melin, Churchland), IBL publications page, OpenAlyx `/tags`, full text of the Cosyne 2025 and 2026 program books. **SfN 2025/2026 abstracts were not searchable directly — treat as not checked.**

## The "2026_Q2_Melin_et_al" tag — POSSIBLE OVERLAP, UNCONFIRMED
- OpenAlyx `/tags`: "Placeholder for Melin publication to protect trials and camera datasets that have been manually extracted"; `public: false`; zero visible datasets; no linked paper.
- Likely author: Maxwell D. Melin (Churchland lab). Related work: chronic multi-probe Neuropixels in the IBL task (bioRxiv 10.1101/2023.12.22.572441, methods); 2nd author on Yin et al. 2025 *Neuron* (engagement, widefield).
- Recent Melin outputs found, neither is the tagged paper: Davatolhagh, Couto, Melin et al. 2025 bioRxiv 10.1101/2025.09.12.675910 (Nrxn1α KO, widefield, priors); Lyu … Melin … Churchland, Paninski, Zhang 2026 "NeuroLens" arXiv 10.48550/arXiv.2610.02864 (self-supervised embeddings of chronic recordings).
- "Trials + camera" data + chronic method + engagement history make an engagement topic plausible. **This is inference, not evidence. Action: researcher emails Melin / Churchland (draft in open questions).**

## Closest work (verified DOIs)
| Work | What it did | Overlap |
|---|---|---|
| Steinmetz, Zatka-Haas, Carandini & Harris 2019 *Nature* 576:266–273, 10.1038/s41586-019-1787-x | Pre-stimulus engagement signal across 42 regions (task-vs-passive index; Go vs Miss). No GLM-HMM | PARTIAL–HIGH for replication arm; our novelty = GLM-HMM states + block/movement controls + IBL scale |
| Mohammadi, Pillow, Pinto & Glaser 2026 bioRxiv 10.64898/2026.10.31.763327 | GLM-HMM in 54 mice + widefield + optogenetics; frontal cortex encodes choice better when engaged | PARTIAL (dorsal cortex only; no Neuropixels/IBL) |
| Yin, Melin, … Churchland 2025 *Neuron* 113:3048–3063, 10.1016/j.neuron.2025.06.001 | GLM-HMM states vs movements and widefield dorsal cortex; auditory task | PARTIAL |
| Han & Helmchen 2026 bioRxiv 10.64898/2026.10.30.763148 | GLM-HMM states vs two-photon S1 / PPC | LOW–PARTIAL |
| Zhang et al. 2026 *Neuron* 114:536–551, 10.1016/j.neuron.2025.10.026 | Multi-session state-space decoders on 433 IBL Neuropixels sessions | LOW |
| Mohammadi, Ashwood, IBL & Pillow 2025 *Nat Commun* 16, 10.1038/s41467-025-66738-0 | Behavioural GLM-HMM with block-dependent factors | LOW (methods source) |
| Burk & Averbeck 2026 bioRxiv 10.64898/2026.07.28.741314 | Macaque limbic arrays (VS, VP, LH, amygdala, insula); consensus across areas predicts disengagement; MDP + SVM, no GLM-HMM | NONE (conceptual citation only) |
| Amjad, Hiratani & Latham 2026 Research Square 10.21203/rs.3.rs-7749081/v1; Johnson, Nieuwenhuis, Mejías & Urai 2025 bioRxiv 10.1101/2025.10.31.685593; Hulsey et al. (preprint 10.1101/2023.03.02.530651) | Behaviour/pupil state models, no neural decoding | LOW |
| Bolkan et al. (preprint 10.1101/2021.07.23.453573); Cuturela, IBL & Pillow 2024 bioRxiv 10.1101/2024.11.30.626182 | Strategy states with opto / behavioural models | LOW |

Notes: 10.64898 is openRxiv's (bioRxiv's) new DOI prefix (Crossref). Zhang et al. is the Feb 2026 issue (vol. 114), not 2025. Hulsey and Bolkan journal DOIs not yet checked.

## Searched, nothing relevant
Cosyne 2026 GLM-HMM abstracts (rats, PRL, birdsong, rat insula Neuropixels → bioRxiv 10.64898/2026.06.27.734988, no IBL/Steinmetz data); Cosyne 2025 (GLM-HMM + psychedelics: c-fos/OFC imaging); IBL publications 2025–26 (Schartner/Liu/Fiete 10.1101/2025.07.30.667641 is brain-wide structure, not engagement); no Steinmetz-data GLM-HMM reanalysis; no arXiv GLM-HMM + Neuropixels paper.


## Update 2026-11-29: the Churchland lab answered (email sent by the researcher on 2026-11-24, reply 2026-11-26)

- **The "2026_Q2_Melin_et_al" tag is confirmed as Max Melin's data** (A. K. Churchland, by email, with M. Melin in copy): he "is still working on the paper now" and the data will be released "at some point once the paper is submitted", "in a few months". **The topic of his paper was not stated.** The overlap risk is therefore still open, but now has a time scale: a submission within months. The request to collaborate or to have someone look over the results was not taken up.
- She pointed to another public dataset of the lab: Oesch, Thomas, Sandberg, ... Churchland, "Anterior cingulate neurons combine outcome monitoring of past decisions with ongoing movement signals", Nat Commun 17, 4354 (2026), doi:10.1038/s41467-026-70639-1 (published 2026-03-24). Read in full on 2026-11-29 (publisher HTML).
  - Task: freely moving mice, self-initiated trials (centre poke, no imposed timing), 1 s train of visual flashes at 4-20 Hz, category boundary 12 Hz, left/right port choice after a go cue; fixed rule, random trial order, **no block structure**. Early withdrawals and no-choice trials (30 s) are recorded.
  - Neural data: one-photon calcium imaging with a head-mounted miniscope (UCLA V4, GCaMP6s in CaMKII cells), **anterior cingulate cortex only**, 322 +- 42 neurons per subject, 30 frames/s, same field over sessions. Head orientation from the miniscope gyroscope; body position from DeepLabCut.
  - 14 expert mice in total for the study (the number with imaging was not extracted here).
  - They did **not** fit a GLM-HMM. Behaviour is analysed with psychometric fits and logistic regression on trial history. The Discussion says that "spontaneous movements and their relationship to neural activity fluctuate with latent engagement states", citing other work.
  - Data: Figshare doi:10.6084/m9.figshare.30670382, CC BY 4.0, **one zip file of 133 GB** (`data_for_Oesch_et_al_02042026.zip`); raw movies on request. Code: github.com/LukasOesch/Oesch_et_al_Trial_History_ACC, github.com/churchlandlab/chiCa.
- **Assessment (assistant's reading):** usable for a behavioural GLM-HMM and for an ACC-only test of whether pre-trial activity predicts the engagement state. It cannot serve the project's main aim (a region-by-region map needs many regions; this is one region, calcium imaging, another task). Possible role: a third, exploratory data set after IBL and Steinmetz, in a different behaviour. It is not in the pre-registration draft, and adding it is the researcher's decision. Practical limits: 133 GB download against about 134 GB free on this Mac; the content and format of the zip are unknown until it is opened.
