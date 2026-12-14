"""Overview of the IBL sensitivity analyses (prereg §8): which regions survive BH-FDR in which analysis.

Panels
  A  Per analysis: regions tested (>= 3 sessions), regions with q < 0.05, sessions analysed, and the
     H2 Mann-Whitney p (only the primary one is the pre-registered H2 test; the rest are descriptive).
  B  Grid: every region that reaches q < 0.05 in at least one analysis (rows) x analyses (columns).
     Cell shade = BH q-value within that analysis (darker = smaller); the q-value is printed in every
     cell, significant cells are outlined and marked "q<.05"; "n/t" = not tested in that analysis.

Each analysis has its own FDR family, so q-values are comparable only roughly across columns.
A10_pooled (pooled coarse labels, used only for H3) is not an H1 analysis and is listed in the footnote.

Inputs:  results/region_effects[_<analysis>].csv, results/region_summary[_<analysis>].json
Output:  results/figures/sensitivity_overview.png
Run:     python src/plot_sensitivity.py [--a13]
         --a13: amendment A13 version from the *_A13 tables (mid-p session p-values); writes
         results/figures/sensitivity_overview_A13.png. Panel A then also shows, per analysis, how many
         regions are significant under the registered formula, and panel B marks cells that the
         registered formula vetoed (z = -inf).
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import config as C  # noqa: E402
import plot_style as S  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

ANALYSES = [  # (file suffix, short label)
    ("", "Primary (K=3)"),
    ("S7_k4", "S7 K=4 labels"),
    ("S1_block_labels", "S1 block-aware labels"),
    ("S3_trialnum_pupil", "S3 + trial no., pupil"),
    ("S4_thr07", "S4 threshold 0.7"),
    ("S4_thr09", "S4 threshold 0.9"),
    ("S5_left", "S5 50/50 + left blocks"),
    ("S5_right", "S5 50/50 + right blocks"),
    ("S6_pseudo_null", "S6 pseudo-session null"),
    ("S9_right_me_licks", "S9 + right ME, licks"),
    ("S10_wheel_only", "S10 wheel-only control"),
]


A13 = "--a13" in sys.argv[1:]
SUF = "_A13" if A13 else ""


def load(suffix):
    s = (f"_{suffix}" if suffix else "") + SUF
    reg = pd.read_csv(C.RESULTS / f"region_effects{s}.csv")
    summ = json.loads((C.RESULTS / f"region_summary{s}.json").read_text())
    return reg[reg.included].set_index("region"), summ


def main():
    S.setup()
    data = {lab: load(suf) for suf, lab in ANALYSES}
    labels = [lab for _, lab in ANALYSES]
    sig_regions = []
    for lab in labels:
        reg = data[lab][0]
        for r in reg[reg.significant].sort_values("q_fdr").index:
            if r not in sig_regions:
                sig_regions.append(r)

    fig = plt.figure(figsize=(15, 7.2))
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.55], wspace=0.42, left=0.13, right=0.925, top=0.86, bottom=0.2)

    # ---- A: counts per analysis
    ax = fig.add_subplot(gs[0, 0])
    y = np.arange(len(labels))[::-1]
    n_test = [data[l][1]["n_regions_included"] for l in labels]
    n_sig = [data[l][1]["n_significant"] for l in labels]
    ax.barh(y, n_test, height=0.62, color="#d6e6fa", edgecolor=S.BLUE, lw=0.6, label="regions tested")
    ax.barh(y, n_sig, height=0.62, color=S.ORANGE, edgecolor=S.INK, lw=0.6, label="regions with q < 0.05")
    for yi, l, nt, ns in zip(y, labels, n_test, n_sig):
        sm = data[l][1]
        h2 = sm.get("H2") or {}
        extra = (f" (registered {sm['registered_formula']['n_significant']}; "
                 f"{sm['registered_formula']['n_regions_vetoed']} vetoed)") if A13 else ""
        ax.text(nt + 3, yi, f"{ns} / {nt} sig.{extra};  {sm['n_sessions']} sessions;  H2 p = {h2.get('p', np.nan):.2f}",
                va="center", fontsize=7.5, color=S.INK)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlim(0, 330)
    ax.set_xlabel("Number of Beryl regions")
    ax.set_title("A  Regions tested and significant (BH-FDR q < 0.05)\nH2 p: one-sided Mann-Whitney, "
                 "Group A > Group B\n(pre-registered test = primary row only)", loc="left", fontsize=9)
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.09), ncol=2, fontsize=7.5)

    # ---- B: grid of q-values
    ax = fig.add_subplot(gs[0, 1])
    norm = LogNorm(vmin=0.005, vmax=1)
    cmap = S.SEQUENTIAL.reversed()          # small q -> dark, q = 1 -> near white
    for j, l in enumerate(labels):
        reg = data[l][0]
        for i, r in enumerate(sig_regions):
            yy = len(sig_regions) - 1 - i
            if r in reg.index:
                q = reg.at[r, "q_fdr"]
                col = cmap(norm(max(q, 0.005)))
                sig = bool(reg.at[r, "significant"])
                ax.add_patch(Rectangle((j, yy), 0.94, 0.9, facecolor=col, edgecolor=S.INK if sig else "white",
                                       lw=1.6 if sig else 0.5))
                txt = f"q<.05\n{q:.3f}" if sig else f"{q:.2f}"
                if A13 and np.isneginf(reg.at[r, "stouffer_z_registered"]):
                    txt += "\nreg: veto"
                ink = "white" if norm(max(q, 0.005)) < 0.5 else S.INK
                ax.text(j + 0.47, yy + 0.45, txt, ha="center", va="center", fontsize=6.8, color=ink,
                        fontweight="bold" if sig else "normal")
            else:
                ax.add_patch(Rectangle((j, yy), 0.94, 0.9, facecolor="white", edgecolor=S.AXIS, lw=0.5, hatch="///"))
                ax.text(j + 0.47, yy + 0.45, "n/t", ha="center", va="center", fontsize=6.8, color=S.INK2)
    ax.set_xlim(0, len(labels))
    ax.set_ylim(0, len(sig_regions))
    ax.set_xticks(np.arange(len(labels)) + 0.47)
    ax.set_xticklabels(labels, rotation=40, ha="right", fontsize=7.5)
    ax.set_yticks(np.arange(len(sig_regions)) + 0.45)
    ax.set_yticklabels(sig_regions[::-1])
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title("B  Regions with q < 0.05 in at least one analysis: BH q-value in each analysis\n"
                 "(outlined = q < 0.05; darker = smaller q; n/t = not tested, < 3 sessions)", loc="left", fontsize=9)
    cax = fig.add_axes([0.95, 0.3, 0.008, 0.45])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax)
    cb.set_label("BH q-value (log scale)", fontsize=8)

    counts = {r: [l for l in labels if r in data[l][0].index and data[l][0].at[r, "significant"]]
              for r in sig_regions}
    counts_text = "Significant in > 1 analysis: " + (", ".join(
        f"{r} ({len(v)}: {', '.join(v)})" for r, v in counts.items() if len(v) > 1) or "none")
    s5l, s5r = data["S5 50/50 + left blocks"][0], data["S5 50/50 + right blocks"][0]
    s5_both = ", ".join(sorted(set(s5l.index[s5l.significant]) & set(s5r.index[s5r.significant])))
    a10 = json.loads((C.RESULTS / f"region_summary_A10_pooled{SUF}.json").read_text())
    fig.text(0.01, 0.015,
             f"{counts_text}. S5 on both block sides (A8 rule): {s5_both or 'no region'}. "
             f"Not shown: A10_pooled (13 pooled coarse labels, used only for H3): "
             f"{', '.join(a10['significant_regions']) or 'none'} has q < 0.05 there.\n"
             "Each analysis has its own FDR family and its own set of sessions/trials, so q-values are not directly "
             "comparable across columns.", fontsize=7.5, color=S.INK2)
    fig.suptitle("IBL sensitivity analyses (prereg §8): which regions survive FDR?"
                 + (" Amendment A13 (mid-p session p-values; post-hoc correction of the -inf veto). "
                    "'reg: veto' = z = -inf under the registered formula." if A13 else ""),
                 x=0.01, ha="left", fontsize=11 if not A13 else 9.5)
    out = C.FIGURES / f"sensitivity_overview{SUF}.png"
    fig.savefig(out)
    print(out, sig_regions)


if __name__ == "__main__":
    main()
