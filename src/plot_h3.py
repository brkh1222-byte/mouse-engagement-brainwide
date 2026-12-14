"""T4.2: IBL vs Steinmetz region effect sizes (H3), with Spearman rho and permutation p.

Panels
  A  Confirmatory H3 (A11): ST_primary (donor null), fine Beryl + pooled (A10) regions together.
  B  Same, Beryl regions only (A10-list requires both).
  C  rho for every Steinmetz analysis (confirmatory donor-null ones and the A12 simulated-label null
     and S3/S9 sensitivity ones), both region sets, with the one-sided permutation p.

All rho and p values are read from results/h3_summary.json (written by src/h3.py); they are not
recomputed here, except for a check that Spearman rho on results/h3_pairs.csv gives the same rho.

Output: results/figures/h3_ibl_vs_steinmetz.png
Run:    python src/plot_h3.py
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(__file__))
import config as C  # noqa: E402
import plot_style as S  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402

ORDER = ["ST_primary", "ST_S8", "ST_S2", "ST_primary_pseudo", "ST_S8_pseudo", "ST_S2_pseudo", "ST_S9", "ST_S3"]
DESC = {"ST_primary": "primary (donor null) - CONFIRMATORY", "ST_S8": "S8 labels (donor null)",
        "ST_S2": "S2 miss-run labels (donor null)", "ST_primary_pseudo": "primary, simulated-label null (A12)",
        "ST_S8_pseudo": "S8, simulated-label null (A12)", "ST_S2_pseudo": "S2, simulated-label null (A12)",
        "ST_S9": "S9 (+ licks)", "ST_S3": "S3 (+ trial number, pupil)"}


def scatter(ax, d, res, title):
    assert np.isclose(stats.spearmanr(d.effect_ibl, d.effect_st).statistic, res["rho"]), "rho mismatch"
    assert sorted(d.region) == sorted(res["regions"]), "region set mismatch"
    ax.axhline(0, lw=0.6, color=S.GRID, zorder=0)
    ax.axvline(0, lw=0.6, color=S.GRID, zorder=0)
    fine, pool = d[~d.pooled], d[d.pooled]
    ax.scatter(fine.effect_ibl, fine.effect_st, s=30, color=S.BLUE, edgecolor="white", lw=0.5,
               label=f"Beryl region (n = {len(fine)})", zorder=2)
    if len(pool):
        ax.scatter(pool.effect_ibl, pool.effect_st, s=38, marker="s", color=S.ORANGE, edgecolor=S.INK, lw=0.5,
                   label=f"A10 pooled region (n = {len(pool)})", zorder=2)
    for r in d.itertuples():
        ax.annotate(r.region.replace("pool:", "") + ("*" if r.pooled else ""), (r.effect_ibl, r.effect_st),
                    xytext=(3, 3), textcoords="offset points", fontsize=6.5, color=S.INK2)
    ax.set_xlabel("IBL region effect (AUC - null median), primary / A10_pooled")
    ax.set_ylabel("Steinmetz region effect (AUC - null median)")
    verdict = "supported" if res["supported"] else "not supported"
    ax.set_title(f"{title}\nSpearman rho = {res['rho']:.2f}, one-sided permutation p = {res['p_perm_one_sided']:.2f}"
                 f"\n{res['n_shared']} shared regions -> H3 {verdict}", loc="left", fontsize=9)
    ax.legend(loc="lower left", fontsize=7.5)


def rho_panel(ax, h3):
    ys = np.arange(len(ORDER))[::-1]
    for y, a in zip(ys, ORDER):
        if a not in h3:
            continue
        for key, dy, col, mk, lab in [("all", 0.15, S.ORANGE, "s", "fine + pooled"),
                                      ("beryl_only", -0.15, S.BLUE, "o", "Beryl only")]:
            r = h3[a][key]
            ax.scatter(r["rho"], y + dy, s=36, marker=mk, color=col, edgecolor=S.INK, lw=0.4, zorder=3,
                       label=lab if a == ORDER[0] else None)
            ax.text(0.98, y + dy, f"rho {r['rho']:+.2f}, p {r['p_perm_one_sided']:.2f}, n {r['n_shared']}",
                    fontsize=6.8, va="center", ha="right", color=S.INK2, transform=ax.get_yaxis_transform())
    ax.axvline(0, color=S.AXIS, lw=0.8)
    ax.set_yticks(ys)
    ax.set_yticklabels([DESC[a] for a in ORDER], fontsize=7.5)
    ax.set_xlim(-0.75, 1.25)
    ax.set_xticks([-0.6, -0.3, 0, 0.3, 0.6])
    ax.set_xlabel("Spearman rho, IBL vs Steinmetz region effects")
    ax.set_title("C  All Steinmetz analyses\n(H3 needs rho > 0 and one-sided p < 0.05)\n", loc="left", fontsize=9)
    ax.legend(loc="lower left", fontsize=7.5)


def main():
    S.setup()
    h3 = json.loads((C.RESULTS / "h3_summary.json").read_text())
    pairs = pd.read_csv(C.RESULTS / "h3_pairs.csv")
    d = pairs[pairs.steinmetz_analysis == "ST_primary"]
    fig, axs = plt.subplots(1, 3, figsize=(19, 7), gridspec_kw=dict(width_ratios=[1, 1, 1.0]))
    scatter(axs[0], d, h3["ST_primary"]["all"], "A  Confirmatory H3: fine + pooled regions (ST_primary)")
    scatter(axs[1], d[~d.pooled], h3["ST_primary"]["beryl_only"], "B  Beryl regions only (ST_primary)")
    rho_panel(axs[2], h3)
    ses = pd.read_csv(C.RESULTS / "decode" / "ST_primary" / "sessions.csv")
    done = ses[ses.status == "done"]
    n_done, n_nodonor = len(done), int((done.n_donors == 0).sum())
    med_donor = float(done.n_donors.median())
    fig.text(0.01, 0.01, "* = A10 pooled coarse label (IBL: A10_pooled decode; Steinmetz: pooled units). Pools share "
             "units with their Beryl children, so panel A points are not independent. Steinmetz donor null: "
             f"{n_nodonor} of {n_done} qualifying sessions had no donor and were dropped "
             f"({n_done - n_nodonor} analysed); median {med_donor:g} donors per session.",
             fontsize=7.5, color=S.INK2)
    fig.suptitle("H3: do region effects in IBL and Steinmetz et al. 2019 agree?", x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    out = C.FIGURES / "h3_ibl_vs_steinmetz.png"
    fig.savefig(out)
    print(out)


if __name__ == "__main__":
    main()
