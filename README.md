# mouse-engagement-brainwide

Where in the brain is "zoning out"? This repo maps brain-wide pre-stimulus signatures of latent engagement states in the IBL Brain-Wide Map, with a replication in Steinmetz et al. (2019).

📄 **Read the research proposal:** [PROPOSAL.md](PROPOSAL.md) · **Tasks:** [TASKS.md](TASKS.md)

## Plan

GLM-HMM engagement states from behaviour → pre-registration → pre-stimulus spike counts per region → decoding with block-prior and movement controls → brain map → cross-lab replication

## Status

All pre-registered analyses are finished (December 2026).

- **H1** (at least one region predicts engagement): not supported with the registered formula (0 of 168 regions, smallest q = 0.18). A post-hoc correction of that formula (amendment A13) gives 4 regions just under the threshold (RSPd, CP, LSr, MS; q = 0.049 to 0.0499), but three other corrections give none. We treat this as weak evidence.
- **H2** (midbrain/frontal > sensory cortex): not supported.
- **H3** (region ranking replicates in Steinmetz et al. 2019): not supported.
- In the four-state sensitivity analysis (S7) one region passes with every version of the formula: the mediodorsal thalamus (MD, 9 sessions).

Pre-registration: [preregistration/prereg.md](preregistration/prereg.md); amendments and deviations: [preregistration/amendments.md](preregistration/amendments.md), [notes/plan_changes.md](notes/plan_changes.md).

## Paper

[paper/main.pdf](paper/main.pdf) is the manuscript (source: `paper/main.tex`; numbers filled in by `paper/fill_results.py`). `paper/draft_paper_ai.md` and `.html` are an earlier AI-written draft, kept for the record and superseded by the manuscript; its H1 text predates amendment A13.

Preprint: submitted to Preprints.org on 17 December 2026 (ID 251125; awaiting their screening).

Archive: [doi:10.5281/zenodo.25314317](https://doi.org/10.5281/zenodo.25314317)

## Recomputing the region statistics

`results/decode_per_session.tar.gz` holds the per-session decoder outputs (real and null AUCs) of all 20 analyses.

```bash
tar -xzf results/decode_per_session.tar.gz -C results
python src/run_a13.py --verify-only   # reproduces the registered tables
python src/run_a13.py                 # amendment A13
python src/a13_calibration.py         # exploratory checks of A13
```

## Licence and data credit

Code: MIT licence (see [LICENSE](LICENSE)). The licence covers this repository's code only, not the data it analyses.

Data:
- International Brain Laboratory Brain-Wide Map, CC BY 4.0: International Brain Laboratory et al. (2025), *Nature* 645:177–191, doi:10.1038/s41586-025-09235-0. Accessed through ONE (openalyx.internationalbrainlab.org).
- Steinmetz et al. (2019), CC BY 4.0: *Nature* 576:266–273, doi:10.1038/s41586-019-1787-x. Accessed through DANDI 000017 (doi:10.48324/dandi.000017/0.240329.1926).

Derived files in `results/` (e.g. behavioural state labels) come from these datasets, and the IBL-derived ones remain subject to CC BY 4.0 attribution.
