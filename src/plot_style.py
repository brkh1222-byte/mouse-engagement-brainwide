"""Shared figure style for the result figures (brain map, H3 scatter, sensitivity overview).

Colours are colour-blind-safe by construction:
  * categorical: at most 3 hues (blue, orange, aqua), an order that keeps every pair
    distinguishable under the common colour-vision deficiencies;
  * effect sizes: a diverging blue <-> red map with a neutral grey midpoint (no hue at zero);
  * every colour-coded element also carries a text label or a marker shape, so colour is
    never the only cue.
"""
from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
NOT_TESTED = "#c8c8c8"          # regions without data / < 3 sessions on the brain map
MID = "#f2f2f2"                 # neutral midpoint of the diverging map

# blue (negative) -> grey (0) -> red (positive); both arms darken symmetrically
DIVERGING = LinearSegmentedColormap.from_list(
    "blue_grey_red", ["#0e3d7e", "#2370cd", "#84b9f3", MID, "#f4a6a6", "#ec4647", "#9e1b1c"])
# one-hue sequential map (light -> dark blue), for q-values
SEQUENTIAL = LinearSegmentedColormap.from_list("blues", ["#f2f7fd", "#b6d5f8", "#6aabf1", "#2370cd", "#0e3d7e"])


def setup():
    plt.rcParams.update({
        "font.family": "sans-serif", "font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
        "xtick.color": INK2, "ytick.color": INK2, "axes.titlecolor": INK, "axes.titlesize": 10,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
        "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False, "savefig.dpi": 200,
        "figure.facecolor": "white",
    })


def ssl_for_iblatlas():
    """The python.org Python has no CA bundle; iblatlas downloads need one (plan_changes #11)."""
    if "SSL_CERT_FILE" not in os.environ:
        try:
            import certifi
            os.environ["SSL_CERT_FILE"] = certifi.where()
        except ImportError:
            pass
