"""T3.3: brain map of the IBL engagement effect per region (primary, K=3) next to S7 (K=4).

Panels
  A  Swanson flatmap, primary analysis: region effect = mean over sessions of
     (real AUC - median null AUC), included regions only (>= 3 sessions).
  B  Same for S7 (K=4 GLM-HMM labels), same colour scale. prereg §3 says S7 is reported next to H1.
  C  Region-by-region comparison K=3 vs K=4 (regions included in both), Spearman rho.

FDR-significant regions (BH q < 0.05 within each analysis) are labelled on the map and listed in
the panel text. When an analysis has no significant region, the regions with the highest
Stouffer z are labelled instead, and the panel says so.

Inputs:  results/region_effects.csv, results/region_effects_S7_k4.csv
Output:  results/figures/brainmap_engagement.png
Needs iblatlas (downloads the Swanson flatmap files once, ~0.8 MB, to the iblatlas cache).

Run:  python src/plot_brainmap.py [--a13]
      --a13: amendment A13 version. Reads results/region_effects_A13.csv and
      results/region_effects_S7_k4_A13.csv (mid-p session p-values), writes
      results/figures/brainmap_engagement_A13.png. Colours (effects) are the same as in the registered
      figure; only q-values, significance labels and z-ranking change. The number of regions that the
      registered formula vetoes (z = -inf) is printed in each panel.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(__file__))
import config as C  # noqa: E402
import plot_style as S  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.cm import ScalarMappable  # noqa: E402
from matplotlib.colors import Normalize  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

VLIM = 0.10          # colour scale +-0.10 AUC (about the 95th percentile of |effect|); larger values saturate
N_TOP = 6            # regions to label when none is significant


def load(name):
    d = pd.read_csv(C.RESULTS / name)
    return d[d.included].copy()


def label_list(d):
    sig = d[d.significant]
    if len(sig):
        return sig.region.tolist(), True
    return d.sort_values("stouffer_z", ascending=False).head(N_TOP).region.tolist(), False


def panel_text(d, title):
    sig = d[d.significant].sort_values("q_fdr")
    lines = [f"{title}: {len(d)} regions tested, {len(sig)} with q < 0.05 (BH-FDR)"]
    if "significant_registered" in d:                  # A13 table: registered result alongside
        reg_sig = d[d.significant_registered.astype(bool)].region.tolist()
        lines[0] += (f"\nRegistered formula: {len(reg_sig)} with q < 0.05"
                     f"{' (' + ', '.join(reg_sig) + ')' if reg_sig else ''}, "
                     f"{int(np.isneginf(d.stouffer_z_registered).sum())} regions vetoed (z = -inf)")
    if len(sig):
        lines.append("Significant: " + ", ".join(f"{r.region} (q = {r.q_fdr:.{4 if 0.0495 <= r.q_fdr < 0.05 else 3}f}, {r.n_sessions} sessions)"
                                                 for r in sig.itertuples()))
    else:
        top = d.sort_values("stouffer_z", ascending=False).head(N_TOP)
        lines.append(f"None significant; labelled = {N_TOP} highest Stouffer z (smallest q = {d.q_fdr.min():.2f})")
    return "\n".join(lines)


def draw_map(ax, d, br, title):
    from iblatlas.plots import plot_swanson_vector
    labels, _ = label_list(d)
    plot_swanson_vector(d.region.to_numpy(), d.effect.to_numpy(), ax=ax, br=br, cmap=S.DIVERGING,
                        vmin=-VLIM, vmax=VLIM, empty_color=S.NOT_TESTED, annotate=True,
                        annotate_list=np.array(labels), fontsize=7, linewidth=0.15, edgecolor="#8c8c8c")
    ax.set_axis_off()
    ax.set_title(panel_text(d, title), loc="left", fontsize=8.5, color=S.INK)


def draw_scatter(ax, k3, k4):
    m = k3[["region", "effect", "n_sessions"]].merge(k4[["region", "effect", "n_sessions", "significant", "q_fdr"]],
                                                     on="region", suffixes=("_k3", "_k4"))
    rho = stats.spearmanr(m.effect_k3, m.effect_k4).statistic
    lim = [min(m.effect_k3.min(), m.effect_k4.min()) - 0.02, max(m.effect_k3.max(), m.effect_k4.max()) + 0.02]
    ax.plot(lim, lim, ls="--", lw=0.8, color=S.AXIS, zorder=0)
    ax.axhline(0, lw=0.6, color=S.GRID, zorder=0)
    ax.axvline(0, lw=0.6, color=S.GRID, zorder=0)
    ns = m[~m.significant]
    ax.scatter(ns.effect_k3, ns.effect_k4, s=18, color=S.BLUE, edgecolor="white", linewidth=0.5,
               label="q >= 0.05 under K=4", zorder=2)
    sg = m[m.significant]
    ax.scatter(sg.effect_k3, sg.effect_k4, s=60, marker="D", color=S.ORANGE, edgecolor=S.INK, linewidth=0.6,
               label="q < 0.05 under K=4", zorder=3)
    for r in sg.itertuples():
        ax.annotate(f"{r.region} (K=4 q = {r.q_fdr:.3f})", (r.effect_k3, r.effect_k4), xytext=(6, 4),
                    textcoords="offset points", fontsize=8, color=S.INK)
    top3 = k3.sort_values("stouffer_z", ascending=False).head(1).region.tolist()
    for r in m[m.region.isin(top3)].itertuples():
        ax.annotate(f"{r.region} (highest z, K=3)", (r.effect_k3, r.effect_k4), xytext=(6, -10),
                    textcoords="offset points", fontsize=8, color=S.INK2)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("Effect, primary K=3 (AUC - null median)")
    ax.set_ylabel("Effect, S7 K=4 (AUC - null median)")
    ax.set_title(f"C  K=3 vs K=4, same region\nSpearman rho = {rho:.2f}, n = {len(m)} regions in both",
                 loc="left", fontsize=9)
    ax.legend(loc="lower right", fontsize=7.5)
    ax.text(0.02, 0.98, "Not independent: same neurons,\noverlapping labels (kappa = 0.55)", transform=ax.transAxes,
            va="top", fontsize=7, color=S.INK2)
    return dict(rho=float(rho), n=int(len(m)))


def main():
    a13 = "--a13" in sys.argv[1:]
    suf = "_A13" if a13 else ""
    S.setup()
    S.ssl_for_iblatlas()
    from iblatlas.atlas import BrainRegions
    br = BrainRegions()
    k3 = load(f"region_effects{suf}.csv")
    k4 = load(f"region_effects_S7_k4{suf}.csv")

    fig = plt.figure(figsize=(14, 9.5))
    gs = fig.add_gridspec(2, 2, width_ratios=[2.6, 1], hspace=0.28, wspace=0.12, left=0.02, right=0.97,
                          top=0.87 if a13 else 0.90, bottom=0.12)
    ax1, ax2 = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[1, 0])
    draw_map(ax1, k3, br, "A  Primary (K=3 GLM-HMM)")
    draw_map(ax2, k4, br, "B  S7 (K=4 GLM-HMM), reported next to H1")
    ax3 = fig.add_subplot(gs[:, 1])
    res = draw_scatter(ax3, k3, k4)

    cax = fig.add_axes([0.08, 0.065, 0.30, 0.014])
    cb = fig.colorbar(ScalarMappable(norm=Normalize(-VLIM, VLIM), cmap=S.DIVERGING), cax=cax,
                      orientation="horizontal", extend="both",
                      ticks=[-0.10, -0.05, 0, 0.05, 0.10])
    cb.set_label("Region effect = mean over sessions of (real AUC - median session-permutation null AUC)",
                 fontsize=8)
    fig.legend(handles=[Patch(facecolor=S.NOT_TESTED, edgecolor="#8c8c8c",
                              label="grey: not tested (< 3 sessions with >= 5 units, or not recorded)")],
               loc="lower left", bbox_to_anchor=(0.42, 0.045), fontsize=8)
    fig.suptitle("Pre-stimulus decoding of GLM-HMM engagement state, IBL Brain-Wide Map "
                 "(Swanson flatmap; Beryl regions; block prior + movement regressed out)"
                 + ("\nAmendment A13: q-values from mid-p session p-values (post-hoc correction of the -inf veto); "
                    "registered-formula result given in each panel" if a13 else ""), x=0.02, ha="left",
                 fontsize=11, color=S.INK)
    fig.text(0.02, 0.008, "Effects of regions with few sessions are noisy (e.g. MS, 3 sessions). Colour saturates at "
             "|effect| = 0.10. Labels mark FDR-significant regions, or the highest-z regions if none is significant.",
             fontsize=7.5, color=S.INK2)
    out = C.FIGURES / f"brainmap_engagement{suf}.png"
    fig.savefig(out)
    print(out, res)


if __name__ == "__main__":
    main()
