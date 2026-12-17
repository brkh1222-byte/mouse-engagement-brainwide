"""Re-draw the result figures for the preprint as vector PDF + PNG in paper/figures/.

Runs the project's own plotting scripts (src/plot_*.py) unchanged, but redirects every
savefig() call so that the figure is written to paper/figures/<name>.pdf and
paper/figures/<name>.png instead of results/figures/. The figures therefore show exactly
the same data as results/figures/.

Needs matplotlib, pandas, scipy and iblatlas (for the Swanson flatmap in plot_brainmap.py).
Run from the repository root:  python paper/make_figures.py
"""
import os
import runpy
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib.figure import Figure  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper" / "figures"
OUT.mkdir(exist_ok=True)
sys.path.insert(0, str(ROOT / "src"))
_orig = Figure.savefig


def _savefig(self, fname, *args, **kw):
    stem = Path(str(fname)).stem
    kw.pop("format", None)
    dpi = kw.pop("dpi", None) or 200
    kw.setdefault("bbox_inches", "tight")  # keep wrapped footnotes inside the saved image
    kw.setdefault("pad_inches", 0.05)
    _orig(self, OUT / f"{stem}.pdf", *args, **kw)
    _orig(self, OUT / f"{stem}.png", *args, dpi=dpi, **kw)
    print("wrote", OUT / f"{stem}.pdf")


Figure.savefig = _savefig

# The per-trial GLM-HMM state tables are committed as .csv.gz; the .parquet copies the plot
# script reads are git-ignored. Fall back to the committed .csv.gz when the .parquet is absent.
import pandas as pd  # noqa: E402

_read_parquet = pd.read_parquet


def _read_parquet_or_csv(path, *args, **kw):
    path = Path(path)
    alt = path.with_suffix(".csv.gz")
    if not path.exists() and alt.exists():
        return pd.read_csv(alt)
    return _read_parquet(path, *args, **kw)


pd.read_parquet = _read_parquet_or_csv
# The scripts draw for screen viewing, some of them very wide (up to 19 inches). For the
# printed page two of them get a taller panel arrangement: the same axes, filled by the same
# code, but placed on a 2 x 2 grid instead of a single row. Nothing else is changed.
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.figure import Figure as _Fig  # noqa: E402


def grid_2x2(figsize, span_last=False):
    """Replacement for plt.subplots(1, n): n axes on a 2 x 2 grid, returned as a flat array."""
    def subplots(*a, **kw):
        fig = _figure(figsize=figsize)
        gs = fig.add_gridspec(2, 2)
        if span_last:
            axs = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, :])]
        else:
            axs = [fig.add_subplot(gs[i // 2, i % 2]) for i in range(4)]
        return fig, np.array(axs, dtype=object)
    return subplots


_figure, _subplots, _ftext = plt.figure, plt.subplots, _Fig.text


def _text_wrapped(self, *a, **kw):  # long figure-level footnotes wrap at the figure edge
    kw.setdefault("wrap", True)
    return _ftext(self, *a, **kw)


_Fig.text = _text_wrapped
JOBS = [  # (script and arguments, replacement for plt.subplots or None)
    (["plot_glmhmm.py"], None),
    (["plot_glmhmm.py", "--dataset", "steinmetz"], grid_2x2((10, 7.5))),
    (["plot_brainmap.py"], None),
    (["plot_brainmap.py", "--a13"], None),
    (["plot_h3.py"], grid_2x2((10, 9.5), span_last=True)),
    (["plot_sensitivity.py"], None),
    (["plot_sensitivity.py", "--a13"], None),
]
for job, layout in JOBS:
    plt.subplots = layout or _subplots
    os.chdir(ROOT)
    sys.argv = [str(ROOT / "src" / job[0])] + job[1:]
    runpy.run_path(sys.argv[0], run_name="__main__")
