# bioRxiv submission checklist

**Not used for the submission.** The paper was submitted to Preprints.org on 17 December 2026
(ID 251125) instead of bioRxiv; Preprints.org declined it on 18 December 2026
without giving a reason. The paper is public through the Zenodo archive.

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
   - **A13 numbers: done (17 December 2026).** H1 is not supported with the registered formula and is
     supported, only just, with A13 (4 regions, q = 0.049 to 0.0499). Read the abstract, Section 3.1
     and the Discussion and check that "this evidence is weak" and the Conclusion say what you mean.
   - **Zenodo: done (17 December 2026).** v1.0.0 holds the analysis and results, v1.0.1 adds the
     manuscript, v1.0.2 holds the submitted version. If the text changes before submission, publish a new release.
2. **Use of AI tools.** The statement is the author's own text, the same in all the author's papers
   (decided 17 December 2026). It says the author has reviewed the code, the results and the text,
   so finish that review before submitting.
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
