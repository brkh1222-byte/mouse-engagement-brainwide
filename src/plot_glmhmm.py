"""Figure for T1.3 (behaviour only): GLM-HMM states in the IBL BWM sessions.

Panels: (a) held-out model comparison, (b) per-state GLM weights (global + per mouse),
(c) psychometric curve per state, (d) state occupancy by block, (e) example session
posterior with blocks shaded.  Writes results/figures/glmhmm_ibl.png.
Run: .venv/bin/python src/plot_glmhmm.py [--variant block]
"""
import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
import config as C  # noqa: E402

COL = {"engaged": "#257de0", "biased_left": "#f47230", "biased_right": "#00b894"}
NAMES = {"engaged": "Engaged", "biased_left": "Biased left", "biased_right": "Biased right"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#666666", "axes.labelcolor": "#191919",
                     "xtick.color": "#666666", "ytick.color": "#666666"})


def main(variant="ashwood"):
    sfx = "_block" if variant == "block" else ""
    res = pd.read_parquet(C.RESULTS / f"glmhmm_states{sfx}.parquet")
    pm = pd.read_csv(C.RESULTS / f"glmhmm_per_mouse{sfx}.csv")
    summ = json.load(open(C.RESULTS / f"glmhmm_summary{sfx}.json"))
    inputs = summ["inputs"]
    fig, ax = plt.subplots(2, 3, figsize=(12, 7))
    ax = ax.ravel()

    # (a) cross-validation
    cvf = C.RESULTS / "glmhmm_cv.csv"
    if cvf.exists() and variant == "ashwood":   # CV was run for the main design only
        cv = pd.read_csv(cvf)
        for f, g in cv.groupby("fold"):
            ax[0].plot(g.K, g.bits_per_trial_vs_K1, color="#9c9c9c", lw=1, marker="o", ms=3)
        m = cv.groupby("K").bits_per_trial_vs_K1.mean()
        ax[0].plot(m.index, m.values, color="#191919", lw=2, marker="o", ms=6, label="mean of 5 folds")
        ax[0].set(xlabel="number of states K", ylabel="held-out gain vs K=1 (bits/trial)",
                  title="a  Model comparison (held-out sessions)", xticks=[1, 2, 3, 4])
        ax[0].legend(frameon=False)
    else:
        ax[0].axis("off")

    # (b) weights
    short = {"eng": "engaged", "bl": "biased_left", "br": "biased_right"}
    x = np.arange(len(inputs))
    for i, (s, st) in enumerate(short.items()):
        cols = [f"w_{s}_{inp}" for inp in inputs]
        off = (i - 1) * 0.22
        for _, r in pm.iterrows():
            ax[1].plot(x + off, r[cols].to_numpy(float), color=COL[st], alpha=0.12, lw=0.6)
        ax[1].plot(x + off, [summ["global_W"][st][inp] for inp in inputs], color=COL[st], lw=2,
                   marker="o", ms=6, label=NAMES[st])
    ax[1].axhline(0, color="#cccccc", lw=0.8)
    ax[1].set_xticks(x, [s.replace("_", " ") for s in inputs], rotation=30)
    ax[1].set(ylabel="GLM weight", title="b  Weights (thick: global, thin: each mouse)")
    ax[1].legend(frameon=False, fontsize=8)

    # (c) psychometric per state (argmax state), signed contrast in %
    res["sc"] = (np.nan_to_num(res.contrastRight) - np.nan_to_num(res.contrastLeft)) * 100
    for st in COL:
        g = res[res.state == st].groupby("sc").y.agg(["mean", "count"])
        g = g[g["count"] >= 50]
        ax[2].plot(g.index, g["mean"], color=COL[st], lw=2, marker="o", ms=4, label=NAMES[st])
    ax[2].set(xlabel="signed contrast (%; + = right)", ylabel="P(report right)", ylim=(0, 1),
              title="c  Psychometric curve per state")
    ax[2].legend(frameon=False, fontsize=8)

    # (d) occupancy by block
    blk = res.assign(block=res.probabilityLeft.map({0.2: "right block\n(P(L)=0.2)", 0.5: "50/50",
                                                     0.8: "left block\n(P(L)=0.8)"}))
    tab = pd.crosstab(blk.block, blk.state, normalize="index")[list(COL)]
    tab = tab.loc[["left block\n(P(L)=0.8)", "50/50", "right block\n(P(L)=0.2)"]]
    bottom = np.zeros(len(tab))
    for st in COL:
        ax[3].bar(range(len(tab)), tab[st], bottom=bottom, color=COL[st], width=0.6,
                  edgecolor="white", linewidth=2, label=NAMES[st])
        for j, v in enumerate(tab[st]):
            if v > 0.06:
                ax[3].text(j, bottom[j] + v / 2, f"{v:.0%}", ha="center", va="center", color="white", fontsize=8)
        bottom += tab[st].to_numpy()
    ax[3].set_xticks(range(len(tab)), tab.index)
    ax[3].set_ylabel("fraction of trials (most likely state)"); ax[3].set_title("d  State occupancy by block", pad=22)
    ax[3].legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=3)
    ax[3].set_ylim(0, 1.0)

    # (e) example session: the session with the most disengaged trials, median-length
    cnt = res.groupby("eid").engagement_label.apply(lambda s: (s == "disengaged").mean())
    eid = cnt.sort_values().index[int(len(cnt) * 0.75)]
    s = res[res.eid == eid].reset_index(drop=True)
    for st in COL:
        ax[4].plot(s.index, s[f"p_{st}"], color=COL[st], lw=1.2, label=NAMES[st])
    for i, p in enumerate(s.probabilityLeft):
        if p != 0.5:
            ax[4].axvspan(i - 0.5, i + 0.5, color="#f47230" if p > 0.5 else "#00b894", alpha=0.08, lw=0)
    ax[4].axhline(C.STATE_POSTERIOR_THRESHOLD, color="#9c9c9c", ls="--", lw=0.8)
    ax[4].set(xlabel="trial (no-go removed)", ylabel="posterior P(state)", ylim=(-0.02, 1.02),
              title=f"e  Example session ({s.subject.iloc[0]}); shading = block side")
    ax[4].legend(fontsize=8, loc="center left", framealpha=0.9, edgecolor="none")

    # (f) per-session label counts and inclusion
    lab = res.groupby("eid").engagement_label.value_counts().unstack(fill_value=0)
    ax[5].scatter(lab.get("engaged", 0), lab.get("disengaged", 0), s=10, color="#257de0", alpha=0.6,
                  edgecolor="white", linewidth=0.5)
    ax[5].axhline(C.MIN_TRIALS_PER_STATE, color="#9c9c9c", ls="--", lw=0.8)
    ax[5].axvline(C.MIN_TRIALS_PER_STATE, color="#9c9c9c", ls="--", lw=0.8)
    ax[5].set(xlabel="engaged trials per session (P>0.8)", ylabel="disengaged trials per session (P<0.2)",
              title=f"f  Sessions passing >= {C.MIN_TRIALS_PER_STATE}/{C.MIN_TRIALS_PER_STATE}: "
                    f"{summ['sessions_meeting_inclusion_rule']} of {summ['n_sessions']}")
    fig.suptitle(f"IBL Brain-Wide Map behaviour: 3-state GLM-HMM ({variant} design; "
                 f"{summ['n_sessions']} sessions, {summ['n_mice']} mice, {summ['n_trials']:,} trials)", fontsize=11)
    fig.tight_layout()
    out = C.FIGURES / f"glmhmm_ibl{sfx}.png"
    fig.savefig(out, dpi=150)
    print("saved", out)


def steinmetz():
    """Steinmetz 2019 3-choice GLM-HMM: CV, per-state choice probabilities, example session, labels."""
    res = pd.read_parquet(C.RESULTS / "steinmetz_glmhmm_states.parquet")
    summ = json.load(open(C.RESULTS / "steinmetz_glmhmm_summary.json"))
    scol = ["#257de0", "#f47230", "#00b894"]
    fig, ax = plt.subplots(1, 4, figsize=(15, 3.8))
    cvf = C.RESULTS / "steinmetz_glmhmm_cv.csv"
    if cvf.exists():
        cv = pd.read_csv(cvf)
        for f, g in cv.groupby("fold"):
            ax[0].plot(g.K, g.bits_per_trial_vs_K1, color="#9c9c9c", lw=1, marker="o", ms=3)
        m = cv.groupby("K").bits_per_trial_vs_K1.mean()
        ax[0].plot(m.index, m.values, color="#191919", lw=2, marker="o", ms=6, label="mean of 5 folds")
        ax[0].set(xlabel="number of states K", ylabel="held-out gain vs K=1 (bits/trial)",
                  title="a  Model comparison", xticks=[1, 2, 3, 4])
        ax[0].legend(frameon=False)
    # empirical choice fractions per most-likely state, for 4 stimulus conditions
    cond = {"no stim": (0, 0), "L 100%": (1, 0), "R 100%": (0, 1), "L 25%": (.25, 0)}
    width = 0.25
    for k in range(3):
        g = res[res.state == k]
        vals = []
        for name, (l, r) in cond.items():
            gg = g[(g.visual_stimulus_left_contrast == l) & (g.visual_stimulus_right_contrast == r)]
            vals.append([(gg.y == c).mean() if len(gg) else np.nan for c in (1, 2, 0)])
        vals = np.array(vals)
        x = np.arange(len(cond)) + (k - 1) * width
        ax[1].bar(x, vals[:, 2], width=width - 0.02, color=scol[k], label=f"state {k}" + (" (engaged)" if k == 0 else ""))
    ax[1].set_xticks(range(len(cond)), list(cond))
    ax[1].set(ylabel="P(no-go)", ylim=(0, 1), title="b  No-go rate by state and stimulus")
    ax[1].legend(frameon=False, fontsize=8)
    acc = res.assign(c=res.feedback_type == 1).groupby("state").c.mean()
    ax[2].bar(acc.index, acc.values, color=scol, width=0.6)
    for k, v in acc.items():
        ax[2].text(k, v + 0.02, f"{v:.0%}", ha="center", fontsize=8, color="#191919")
    occ = res.state.value_counts(normalize=True).sort_index()
    ax[2].set_xticks(range(3), [f"state {k}\n({occ.get(k, 0):.0%} of trials)" for k in range(3)])
    ax[2].set(ylabel="fraction correct", ylim=(0, 1.05), title="c  Accuracy by state")
    sess = res.groupby("session").engagement_label.apply(lambda s: (s == "disengaged").mean()).sort_values()
    sid = sess.index[int(len(sess) * 0.5)]
    g = res[res.session == sid].reset_index(drop=True)
    for k in range(3):
        ax[3].plot(g.index, g[f"p_state{k}"], color=scol[k], lw=1.2, label=f"state {k}")
    inc = np.flatnonzero(~g.included.to_numpy())
    if len(inc):
        ax[3].axvspan(inc.min() - 0.5, len(g) - 0.5, color="#9c9c9c", alpha=0.15, lw=0, label="included == False")
    ax[3].set(xlabel="trial", ylabel="posterior", title=f"d  Example session {sid.split('_ses-')[0]}")
    ax[3].legend(fontsize=8, loc="center left", framealpha=0.9, edgecolor="none")
    fig.suptitle(f"Steinmetz 2019 behaviour: 3-state, 3-choice GLM-HMM ({summ['n_sessions']} sessions, "
                 f"{summ['n_mice']} mice, {summ['n_trials']:,} trials)", fontsize=11)
    fig.tight_layout()
    out = C.FIGURES / "glmhmm_steinmetz.png"
    fig.savefig(out, dpi=150)
    print("saved", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["ashwood", "block"], default="ashwood")
    ap.add_argument("--dataset", choices=["ibl", "steinmetz"], default="ibl")
    a = ap.parse_args()
    steinmetz() if a.dataset == "steinmetz" else main(a.variant)
