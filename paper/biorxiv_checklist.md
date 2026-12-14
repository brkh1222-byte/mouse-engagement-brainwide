# bioRxiv submission checklist

Prepared 2026-12-15 by the AI assistant. The researcher submits; the agent does not.

bioRxiv's own submission pages refuse automated reading, so the requirements below
come from secondary guides and general knowledge of bioRxiv. **Check each item against
the live bioRxiv submission form before uploading.**

## What is ready

- `paper/main.pdf`: one self-contained PDF (18 pages, about 0.67 MB). Build it with
  `python3 paper/fill_results.py && cd paper && tectonic -X compile main.tex`. It contains:
  - the title, author block, abstract, keywords, body, embedded figures and tables,
    statements and references;
  - continuous line numbers;
  - a running head and page numbers;
  - Figures 3 and 4 on landscape pages (the PDF pages are rotated, so viewers show them upright).
  bioRxiv does not take LaTeX source. Upload the PDF.
- **Every result number is generated.** `paper/fill_results.py` reads `results/` and writes
  `paper/results_macros.tex` (used by main.tex) and `paper/biorxiv_abstract.txt`. Do not type
  numbers into main.tex or the abstract file by hand; re-run the script instead.
- `paper/biorxiv_abstract.txt`: a plain-text abstract (no LaTeX) to paste into the form.
  It is about 2,160 characters. If the form has a lower limit, shorten the abstract in
  main.tex and re-run `fill_results.py`.
- `paper/figures/`: PDF (vector) and PNG versions of the five figures, made by
  `paper/make_figures.py` from the same result files as `results/figures/`.
- **Ethics statement:** cites the animal-procedure approvals as reported in the two original
  papers. The wording was checked against their full texts (see `paper/notes.md` §7). Licence
  numbers are not repeated; the statement points to the IBL paper for them.
- **Data and code availability, software versions, pre-registration, competing interests and
  funding:** all stated.

## The researcher must do before uploading

1. **Fill in every `[TBD: …]`.** No red text may remain in the PDF.
   Run `grep -n "TBD" paper/main.tex paper/results_macros.tex`; only the `\TBD` definition
   line in main.tex should remain.
   - **A13 numbers.** When `results/region_effects_A13.csv`, `results/region_summary_A13.json`
     and `results/h1_h2_summary_A13.json` exist (plus `region_effects_A13_<analysis>.csv` for
     other analyses), re-run `python3 paper/fill_results.py` and recompile. The abstract,
     Results 3.1, Table 2 and the Discussion then switch to the A13 text automatically. Then:
     - check that the mid-p formula in Methods (Section 2.9) matches amendment A13 as committed,
       and that the amendment's date and wording agree with the description there;
     - re-read the abstract, Section 3.1 and the Discussion with the A13 result in place. If
       A13 makes regions significant, decide whether the sentence "Our results do not support a
       robust, replicable region-level map…" and the Conclusion still say what you mean;
     - check that the script printed no `WARNING`.
   - **Zenodo DOI:** archive the GitHub release on Zenodo and put the DOI into the Data and code
     availability statement.
2. **Use of AI tools — make sure it is accurate.** The statement says that Claude "helped
   prepare the manuscript text". In fact the manuscript text was drafted by Claude
   (`paper/draft_paper_ai.md`, commit 700a538, and this LaTeX version), and Claude also drafted
   the pre-registration (prereg header). `CLAUDE.md` says the student writes the paper. bioRxiv
   (openRxiv) allows AI assistance but expects it to be disclosed accurately, and named authors
   take responsibility. Before posting, either rewrite the text yourself or change the statement
   so that it says plainly what Claude wrote.
3. **Final read of the whole PDF.** Check that you understand and can defend every sentence,
   that figures are legible at the size you want, and that the A13 wording is right.
4. **Remove the header comment** at the top of main.tex if you wish (not visible in the PDF).

## Choices on the submission form

- **Server:** bioRxiv. This is a secondary analysis of public mouse electrophysiology data.
- **Subject area:** Neuroscience.
- **Article type:** New Results.
- **Licence:** choose one, e.g. CC BY 4.0, which allows the widest reuse and matches the
  licences of both datasets. The licence cannot be made more restrictive after posting.
- **Pre-registration:** cite the registration commit (14f3621, 7 December 2026) and the
  amendments file in the cover note, if the form offers one.
- **Supplementary files:** none are needed. The code, the derived tables and the figure scripts
  are in the repository.
- **Journal:** if you plan to submit to a journal at the same time, check that it accepts
  preprints. Most neuroscience journals do.
