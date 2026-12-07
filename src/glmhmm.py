"""T1.3: fit a 3-state GLM-HMM to all IBL Brain-Wide Map sessions and label every trial.

Design (after Ashwood et al. 2022, Nat Neurosci 25:201)
------------------------------------------------------
Choice y_t = 1 if the mouse reported "right" (IBL choice == -1), 0 if "left".
No-go trials (choice == 0) are dropped from the fit, as in Ashwood.
Regressors x_t, the same in every state:
  1. stimulus   = signed contrast (contrastRight - contrastLeft), divided by its
                  standard deviation over all trials (z-scoring as in Ashwood)
  2. prev_choice= previous valid choice, +1 right / -1 left (0 on the first trial)
  3. wsls       = "win-stay / lose-switch" = prev_choice * previous feedback (+1/-1)
  4. bias       = constant 1
Each state has its own 4 weights. A state with a large stimulus weight is
"engaged"; states with a small stimulus weight and a large positive/negative bias
weight are "biased-right"/"biased-left" (= disengaged).

Fitting procedure (as in Ashwood):
  a) Model selection: pool all mice and fit K = 1..4 states on 4/5 of the sessions,
     then score the log-likelihood of the held-out 1/5 (5-fold, split by session).
  b) Global fit: K = 3 on all sessions pooled, several random starts.
  c) Per-mouse fits: start each mouse from the global parameters and refit on its
     own sessions with priors (MAP). This lets weights differ between mice while
     keeping the states in the same order.
  d) Posterior state probabilities per trial via forward-backward. A trial is
     "engaged" if P(engaged) > 0.8 and "disengaged" if P(engaged) < 0.2
     (i.e. P(biased-left) + P(biased-right) > 0.8); otherwise unlabelled.

Important confound: every BWM session has 20/80 stimulus-probability blocks.
A "biased-left" state can therefore be the mouse correctly using the block prior
rather than being disengaged (Mohammadi et al. 2025, Nat Commun). We report how
the biased states line up with the blocks and fit a sensitivity variant with a
block regressor (`--variant block`): with block side as an extra input, a
"biased" state must be biased *beyond* what the block explains.

Run: .venv/bin/python src/glmhmm.py [--skip-cv] [--variant block]
Outputs: results/glmhmm_states[_block].parquet, results/glmhmm_summary[_block].json,
         results/glmhmm_cv.csv, results/figures/glmhmm_*.png
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import config as C  # noqa: E402
from glmhmm_core import GLMHMM, Batch, fit_best_of  # noqa: E402

INPUTS = ["stimulus", "prev_choice", "wsls", "bias"]


# ------------------------------------------------------------------ design matrix
def design(trials: pd.DataFrame, with_block=False) -> pd.DataFrame:
    """Turn a raw IBL trials table into the GLM-HMM regressors (no-go trials removed)."""
    d = trials.copy()
    d = d[d["choice"].isin([-1, 1])].reset_index(drop=True)
    d["y"] = (d["choice"] == -1).astype(float)          # 1 = rightward report
    c = 2 * d["y"] - 1                                   # +1 right / -1 left
    d["stimulus_raw"] = np.nan_to_num(d["contrastRight"]) - np.nan_to_num(d["contrastLeft"])
    d["prev_choice"] = c.shift(1).fillna(0.0)
    d["wsls"] = (c * d["feedbackType"]).shift(1).fillna(0.0)
    d["bias"] = 1.0
    if with_block:
        # +1 = right-likely block (P(left)=0.2), -1 = left-likely block, 0 = 50/50
        d["block"] = np.select([d["probabilityLeft"] < 0.5, d["probabilityLeft"] > 0.5], [1.0, -1.0], 0.0)
    return d


def load_all(with_block=False):
    sess = pd.read_csv(C.IBL_DIR / "bwm_sessions.csv")
    frames = []
    for eid, subj in zip(sess.eid, sess.subject):
        f = C.IBL_TRIALS_DIR / f"{eid}.parquet"
        if not f.exists():
            continue
        d = design(pd.read_parquet(f), with_block)
        d.insert(0, "eid", eid); d.insert(1, "subject", subj)
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    sd = df["stimulus_raw"].std()
    df["stimulus"] = df["stimulus_raw"] / sd
    return df, float(sd)


def to_batch(df, inputs):
    Xs, ys = [], []
    for _, g in df.groupby("eid", sort=False):
        Xs.append(g[inputs].to_numpy(float)); ys.append(g["y"].to_numpy(float))
    return Batch.from_lists(Xs, ys)


# ------------------------------------------------------------------ steps
def cross_validate(df, inputs, rng, Ks=(1, 2, 3, 4), n_folds=5, n_inits=2):
    eids = np.array(sorted(df["eid"].unique()), dtype=object); rng.shuffle(eids)
    folds = np.array_split(eids, n_folds)
    rows = []
    for f, test in enumerate(folds):
        tr, te = df[~df.eid.isin(test)], df[df.eid.isin(test)]
        btr, bte = to_batch(tr, inputs), to_batch(te, inputs)
        for K in Ks:
            t0 = time.time()
            m, _ = fit_best_of(btr, K, len(inputs), n_inits if K > 1 else 1, rng,
                               C.GLMHMM_PRIOR_SIGMA, C.GLMHMM_DIRICHLET_ALPHA)
            _, ll = m.posteriors(bte)
            rows.append({"fold": f, "K": K, "test_ll": ll, "n_test": bte.n_trials})
            print(f"  fold {f} K={K}: test LL/trial {ll / bte.n_trials:.4f}  ({time.time() - t0:.0f}s)")
    cv = pd.DataFrame(rows)
    # bits per trial gained over the 1-state model (= a single logistic regression)
    base = cv[cv.K == 1].set_index("fold")["test_ll"]
    cv["bits_per_trial_vs_K1"] = (cv["test_ll"] - cv["fold"].map(base)) / cv["n_test"] / np.log(2)
    return cv


def name_states(W, i_stim=0, i_bias=3):
    """engaged = largest stimulus weight; of the rest, larger bias = biased-right."""
    eng = int(np.argmax(W[:, i_stim]))
    rest = [k for k in range(len(W)) if k != eng]
    br = max(rest, key=lambda k: W[k, i_bias]); bl = min(rest, key=lambda k: W[k, i_bias])
    return {eng: "engaged", br: "biased_right", bl: "biased_left"}


def main(skip_cv=False, variant="ashwood"):
    rng = np.random.default_rng(C.RANDOM_SEED)
    with_block = variant == "block"
    inputs = INPUTS + (["block"] if with_block else [])
    sfx = "_block" if with_block else ""
    df, stim_sd = load_all(with_block)
    print(f"{df.eid.nunique()} sessions, {df.subject.nunique()} mice, {len(df)} trials (no-go removed)")

    if not skip_cv and not with_block:
        cv = cross_validate(df, inputs, rng)
        cv.to_csv(C.RESULTS / "glmhmm_cv.csv", index=False)
        print(cv.groupby("K")["bits_per_trial_vs_K1"].agg(["mean", "std"]))

    # ---- global fit
    t0 = time.time()
    ball = to_batch(df, inputs)
    glob, obj = fit_best_of(ball, C.N_STATES, len(inputs), C.GLMHMM_N_INITS, rng,
                            C.GLMHMM_PRIOR_SIGMA, C.GLMHMM_DIRICHLET_ALPHA)
    gnames = name_states(glob.W, inputs.index("stimulus"), inputs.index("bias"))
    order = [k for n in ("engaged", "biased_left", "biased_right") for k, v in gnames.items() if v == n]
    glob.W, glob.A, glob.pi = glob.W[order], glob.A[np.ix_(order, order)], glob.pi[order]
    print(f"global fit done ({time.time() - t0:.0f}s); W (engaged, biasL, biasR):\n{glob.W.round(2)}")

    # ---- per-mouse MAP fits initialised from global
    out, per_mouse = [], []
    for subj, g in df.groupby("subject", sort=True):
        b = to_batch(g, inputs)
        m = GLMHMM(C.N_STATES, len(inputs), C.GLMHMM_PRIOR_SIGMA, C.GLMHMM_DIRICHLET_ALPHA,
                   W=glob.W.copy(), A=glob.A.copy(), pi=glob.pi.copy())
        m.fit(b)
        names = name_states(m.W, inputs.index("stimulus"), inputs.index("bias"))
        relabelled = any(names[k] != n for k, n in enumerate(["engaged", "biased_left", "biased_right"]))
        o = [k for n in ("engaged", "biased_left", "biased_right") for k, v in names.items() if v == n]
        gamma, ll = m.posteriors(b)
        gamma = gamma[..., o]
        for s, (eid, gs) in enumerate(g.groupby("eid", sort=False)):
            n = len(gs)
            gs = gs.copy()
            gs[["p_engaged", "p_biased_left", "p_biased_right"]] = gamma[s, :n]
            out.append(gs)
        per_mouse.append({"subject": subj, "n_trials": b.n_trials, "loglik": ll,
                          "relabelled_vs_global": relabelled,
                          **{f"w_{st}_{inp}": m.W[o[i], j] for i, st in enumerate(["eng", "bl", "br"])
                             for j, inp in enumerate(inputs)},
                          **{f"A_{a}{bb}": m.A[o[a], o[bb]] for a in range(3) for bb in range(3)}})
    res = pd.concat(out, ignore_index=True)
    P = res[["p_engaged", "p_biased_left", "p_biased_right"]].to_numpy()
    res["state"] = np.array(["engaged", "biased_left", "biased_right"])[P.argmax(1)]
    thr = C.STATE_POSTERIOR_THRESHOLD
    res["engagement_label"] = np.select([res.p_engaged > thr, res.p_engaged < 1 - thr],
                                        ["engaged", "disengaged"], "unlabelled")
    keep = ["eid", "subject", "trial", "y", "choice", "feedbackType", "contrastLeft", "contrastRight",
            "probabilityLeft", "stimOn_times"] + inputs + \
           ["p_engaged", "p_biased_left", "p_biased_right", "state", "engagement_label"]
    res[keep].to_parquet(C.RESULTS / f"glmhmm_states{sfx}.parquet")
    res[keep].to_csv(C.RESULTS / f"glmhmm_states{sfx}.csv.gz", index=False, compression="gzip", float_format="%.8g")  # git-trackable copy
    pm = pd.DataFrame(per_mouse); pm.to_csv(C.RESULTS / f"glmhmm_per_mouse{sfx}.csv", index=False)

    # ---- summary numbers
    cnt = res.groupby("eid")["engagement_label"].value_counts().unstack(fill_value=0)
    ok = (cnt.get("engaged", 0) >= C.MIN_TRIALS_PER_STATE) & (cnt.get("disengaged", 0) >= C.MIN_TRIALS_PER_STATE)
    blk = res[res.probabilityLeft != 0.5]
    blockside = np.where(blk.probabilityLeft > 0.5, "left_block", "right_block")
    summary = {
        "variant": variant, "inputs": inputs, "stimulus_sd": stim_sd,
        "n_sessions": int(res.eid.nunique()), "n_mice": int(res.subject.nunique()), "n_trials": int(len(res)),
        "global_W": {n: dict(zip(inputs, glob.W[i].round(3).tolist()))
                     for i, n in enumerate(["engaged", "biased_left", "biased_right"])},
        "global_A": glob.A.round(4).tolist(),
        "expected_dwell_trials": (1 / (1 - np.diag(glob.A))).round(1).tolist(),
        "occupancy_argmax": res.state.value_counts(normalize=True).round(4).to_dict(),
        "label_fractions": res.engagement_label.value_counts(normalize=True).round(4).to_dict(),
        "mice_relabelled_vs_global": int(pm.relabelled_vs_global.sum()),
        "sessions_meeting_inclusion_rule": int(ok.sum()),
        "inclusion_rule": f">= {C.MIN_TRIALS_PER_STATE} engaged and >= {C.MIN_TRIALS_PER_STATE} disengaged trials",
        "state_by_block_rowfrac": pd.crosstab(blockside, blk.state, normalize="index").round(3).to_dict(),
        "accuracy_by_state": res.assign(correct=res.feedbackType == 1).groupby("state").correct.mean().round(3).to_dict(),
    }
    with open(C.RESULTS / f"glmhmm_summary{sfx}.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-cv", action="store_true")
    ap.add_argument("--variant", choices=["ashwood", "block"], default="ashwood")
    a = ap.parse_args()
    main(a.skip_cv, a.variant)
