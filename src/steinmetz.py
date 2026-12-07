"""T4.1 (behaviour part only): Steinmetz et al. 2019 trials + GLM-HMM engagement states.

Data: DANDI 000017 (one NWB file per session, 39 sessions, 10 mice, ~14.7 GB in total).
We do NOT download whole files. `remfile` + `h5py` read only the small trials table
over HTTP (an NWB file is an HDF5 file, and HDF5 can be read in pieces).
Neural data for the replication will be read later (Phase 4), only after the
pre-registration is committed.

Task differences from IBL that matter for the model
---------------------------------------------------
* Steinmetz mice could choose left, right, or **no-go** (hold the wheel still).
  No-go is *correct* when both contrasts are zero, so it is a real response,
  not an error to discard. Ignoring stimulus and not responding ("miss") is the
  clearest sign of disengagement in this dataset. So we use a **3-choice
  (multinomial) GLM-HMM**: in each state a softmax regression predicts
  P(left), P(right), P(no-go). (The IBL fit uses a 2-choice model because IBL
  no-go trials are rare and are dropped, following Ashwood.)
* Contrasts can appear on both sides at once, so left and right contrast are
  two separate regressors.
* No 20/80 blocks, so there is no block-prior confound in this dataset.
* `included` is Steinmetz's own flag. It is False for trials near the end of a
  session after the mouse stopped working. We keep ALL trials for the
  GLM-HMM (dropping them would remove the disengagement we want to detect),
  and we store the flag.

Regressors: contrast_left, contrast_right (z-scored), prev_choice (+1 right,
-1 left, 0 no-go/first trial), wsls = prev_choice * prev feedback, bias.
Classes: 0 = no-go (reference), 1 = left, 2 = right.

"Engaged" state = the state with the highest predicted accuracy over the
task's stimulus set. All other states count as "disengaged".

Run: .venv/bin/python src/steinmetz.py [--skip-download] [--skip-cv]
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
from glmhmm_core import Batch, CategoricalGLMHMM, fit_best_of_cat  # noqa: E402

DANDISET = "000017"
TRIALS_DIR = C.STEINMETZ_DIR / "trials"
INPUTS = ["contrast_left", "contrast_right", "prev_choice", "wsls", "bias"]
FIELDS = ["start_time", "stop_time", "visual_stimulus_time", "go_cue", "response_time", "feedback_time",
          "visual_stimulus_left_contrast", "visual_stimulus_right_contrast", "response_choice",
          "feedback_type", "included", "rep_num"]


def list_assets():
    import requests
    url = f"https://api.dandiarchive.org/api/dandisets/{DANDISET}/versions/draft/assets/?page_size=200"
    res = requests.get(url, timeout=60).json()["results"]
    return pd.DataFrame([{"path": a["path"], "asset_id": a["asset_id"], "size_mb": a["size"] / 1e6} for a in res])


def download_trials(overwrite=False):
    import h5py
    import remfile
    import requests
    TRIALS_DIR.mkdir(parents=True, exist_ok=True)
    assets = list_assets().sort_values("path")
    assets.to_csv(C.STEINMETZ_DIR / "dandi_assets.csv", index=False)
    for _, a in assets.iterrows():
        sess = os.path.basename(a.path).replace(".nwb", "")
        out = TRIALS_DIR / f"{sess}.parquet"
        if out.exists() and not overwrite:
            continue
        s3 = requests.head(f"https://api.dandiarchive.org/api/assets/{a.asset_id}/download/",
                           allow_redirects=True, timeout=60).url
        with h5py.File(remfile.File(s3), "r") as f:
            t = f["intervals/trials"]
            df = pd.DataFrame({k: t[k][:] for k in FIELDS})
        df.insert(0, "trial", np.arange(len(df)))
        df.insert(0, "subject", a.path.split("/")[0].replace("sub-", ""))
        df.insert(0, "session", sess)
        df.to_parquet(out)
        print(f"  {sess}: {len(df)} trials")


def design(d: pd.DataFrame) -> pd.DataFrame:
    d = d.copy()
    ch = d["response_choice"].to_numpy()            # -1 = right stimulus chosen, +1 = left, 0 = no-go (checked below)
    d["y"] = np.select([ch == 0, ch == 1, ch == -1], [0, 1, 2])  # 0 no-go, 1 left, 2 right
    c = np.select([ch == -1, ch == 1], [1.0, -1.0], 0.0)          # +1 right, -1 left, 0 no-go
    d["prev_choice"] = pd.Series(c).shift(1).fillna(0.0).to_numpy()
    d["wsls"] = pd.Series(c * d["feedback_type"].to_numpy()).shift(1).fillna(0.0).to_numpy()
    d["bias"] = 1.0
    return d


def check_choice_convention(df):
    """Right-only stimuli should mostly be followed by choice -1 if -1 means 'right'."""
    r = df[(df.visual_stimulus_right_contrast > 0) & (df.visual_stimulus_left_contrast == 0)]
    return r.response_choice.value_counts(normalize=True).round(3).to_dict()


def to_batch(df):
    Xs, ys = [], []
    for _, g in df.groupby("session", sort=False):
        Xs.append(g[INPUTS].to_numpy(float)); ys.append(g["y"].to_numpy(float))
    return Batch.from_lists(Xs, ys)


def state_accuracy(m, sd_l, sd_r):
    """Predicted accuracy of each state over the full grid of stimulus pairs (prev-choice terms = 0)."""
    cs = [0, .25, .5, 1]
    grid = np.array([(l, r) for l in cs for r in cs])
    X = np.column_stack([grid[:, 0] / sd_l, grid[:, 1] / sd_r, np.zeros(len(grid)), np.zeros(len(grid)), np.ones(len(grid))])
    P = m.choice_probs(X)                                    # (K, N, 3)
    correct = np.where(grid[:, 0] > grid[:, 1], 1, np.where(grid[:, 1] > grid[:, 0], 2, -1))
    correct[(grid[:, 0] == 0) & (grid[:, 1] == 0)] = 0
    acc = []
    for k in range(m.K):
        pk = P[k]
        a = np.where(correct >= 0, pk[np.arange(len(grid)), np.clip(correct, 0, 2)], 0.5 * (pk[:, 1] + pk[:, 2]))
        acc.append(a.mean())
    return np.array(acc), P, grid


def main(skip_download=False, skip_cv=False):
    rng = np.random.default_rng(C.RANDOM_SEED)
    if not skip_download:
        download_trials()
    df = pd.concat([pd.read_parquet(f) for f in sorted(TRIALS_DIR.glob("*.parquet"))], ignore_index=True)
    print(f"{df.session.nunique()} sessions, {df.subject.nunique()} mice, {len(df)} trials")
    print("choice given right-only stimulus:", check_choice_convention(df))
    df = pd.concat([design(g) for _, g in df.groupby("session", sort=False)], ignore_index=True)
    sd_l, sd_r = df.visual_stimulus_left_contrast.std(), df.visual_stimulus_right_contrast.std()
    df["contrast_left"] = df.visual_stimulus_left_contrast / sd_l
    df["contrast_right"] = df.visual_stimulus_right_contrast / sd_r

    if not skip_cv:
        sess = np.array(sorted(df.session.unique()), dtype=object); rng.shuffle(sess)
        rows = []
        for f, test in enumerate(np.array_split(sess, 5)):
            btr, bte = to_batch(df[~df.session.isin(test)]), to_batch(df[df.session.isin(test)])
            for K in (1, 2, 3, 4):
                m, _ = fit_best_of_cat(btr, K, len(INPUTS), 3, 3 if K > 1 else 1, rng,
                                       C.GLMHMM_PRIOR_SIGMA, C.GLMHMM_DIRICHLET_ALPHA)
                _, ll = m.posteriors(bte)
                rows.append({"fold": f, "K": K, "test_ll": ll, "n_test": bte.n_trials})
        cv = pd.DataFrame(rows)
        base = cv[cv.K == 1].set_index("fold")["test_ll"]
        cv["bits_per_trial_vs_K1"] = (cv.test_ll - cv.fold.map(base)) / cv.n_test / np.log(2)
        cv.to_csv(C.RESULTS / "steinmetz_glmhmm_cv.csv", index=False)
        print(cv.groupby("K").bits_per_trial_vs_K1.agg(["mean", "std"]))

    # global fit, then per-mouse MAP fits initialised from it (same recipe as IBL)
    t0 = time.time()
    glob, _ = fit_best_of_cat(to_batch(df), C.N_STATES, len(INPUTS), 3, C.GLMHMM_N_INITS, rng,
                              C.GLMHMM_PRIOR_SIGMA, C.GLMHMM_DIRICHLET_ALPHA)
    acc, _, _ = state_accuracy(glob, sd_l, sd_r)
    order = list(np.argsort(-acc))                  # state 0 = engaged (highest accuracy)
    glob.W, glob.A, glob.pi = glob.W[order], glob.A[np.ix_(order, order)], glob.pi[order]
    acc_g, Pg, grid = state_accuracy(glob, sd_l, sd_r)
    print(f"global fit {time.time() - t0:.0f}s; predicted accuracy per state {acc_g.round(3)}")

    out, per_mouse = [], []
    for subj, g in df.groupby("subject"):
        b = to_batch(g)
        m = CategoricalGLMHMM(C.N_STATES, len(INPUTS), 3, C.GLMHMM_PRIOR_SIGMA, C.GLMHMM_DIRICHLET_ALPHA,
                              W=glob.W.copy(), A=glob.A.copy(), pi=glob.pi.copy())
        m.fit(b)
        a, _, _ = state_accuracy(m, sd_l, sd_r)
        gamma, ll = m.posteriors(b)
        for s, (_, gs) in enumerate(g.groupby("session", sort=False)):
            gs = gs.copy()
            gs[[f"p_state{k}" for k in range(C.N_STATES)]] = gamma[s, :len(gs)]
            out.append(gs)
        per_mouse.append({"subject": subj, "n_trials": b.n_trials, "acc_state0": a[0], "acc_state1": a[1],
                          "acc_state2": a[2], "engaged_is_state0": bool(np.argmax(a) == 0),
                          **{f"A_{i}{j}": m.A[i, j] for i in range(3) for j in range(3)}})
    res = pd.concat(out, ignore_index=True)
    res["p_engaged"] = res["p_state0"]
    thr = C.STATE_POSTERIOR_THRESHOLD
    res["engagement_label"] = np.select([res.p_engaged > thr, res.p_engaged < 1 - thr],
                                        ["engaged", "disengaged"], "unlabelled")
    res["state"] = res[[f"p_state{k}" for k in range(3)]].to_numpy().argmax(1)
    res.to_parquet(C.RESULTS / "steinmetz_glmhmm_states.parquet")
    res.to_csv(C.RESULTS / "steinmetz_glmhmm_states.csv.gz", index=False, compression="gzip", float_format="%.8g")  # git-trackable copy
    pm = pd.DataFrame(per_mouse); pm.to_csv(C.RESULTS / "steinmetz_glmhmm_per_mouse.csv", index=False)

    cnt = res.groupby("session").engagement_label.value_counts().unstack(fill_value=0)
    ok = (cnt.get("engaged", 0) >= C.MIN_TRIALS_PER_STATE) & (cnt.get("disengaged", 0) >= C.MIN_TRIALS_PER_STATE)
    # state-wise choice probabilities on a few diagnostic stimuli
    diag = {f"L{l}_R{r}": {f"state{k}": dict(zip(["nogo", "left", "right"], Pg[k, i].round(3).tolist()))
                           for k in range(3)}
            for i, (l, r) in enumerate(grid) if (l, r) in [(0, 0), (1, 0), (0, 1), (.25, 0), (0, .25)]}
    summary = {
        "n_sessions": int(res.session.nunique()), "n_mice": int(res.subject.nunique()), "n_trials": int(len(res)),
        "choice_given_right_only_stimulus": check_choice_convention(df),
        "global_W_[state][class(left,right)][input]": {f"state{k}": glob.W[k].round(3).tolist() for k in range(3)},
        "inputs": INPUTS,
        "global_predicted_accuracy_per_state": acc_g.round(3).tolist(),
        "global_choice_probs_examples": diag,
        "global_A": glob.A.round(4).tolist(),
        "expected_dwell_trials": (1 / (1 - np.diag(glob.A))).round(1).tolist(),
        "occupancy_argmax": res.state.value_counts(normalize=True).sort_index().round(4).to_dict(),
        "label_fractions": res.engagement_label.value_counts(normalize=True).round(4).to_dict(),
        "mice_where_state0_not_most_accurate_after_refit": int((~pm.engaged_is_state0).sum()),
        "sessions_meeting_inclusion_rule": int(ok.sum()),
        "disengaged_fraction_by_included_flag": res.groupby("included").engagement_label
            .apply(lambda s: (s == "disengaged").mean()).round(3).to_dict(),
        "accuracy_by_state": res.assign(c=res.feedback_type == 1).groupby("state").c.mean().round(3).to_dict(),
        "nogo_rate_by_state": res.assign(n=res.y == 0).groupby("state").n.mean().round(3).to_dict(),
    }
    summary = json.loads(json.dumps(summary, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    with open(C.RESULTS / "steinmetz_glmhmm_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-download", action="store_true")
    ap.add_argument("--skip-cv", action="store_true")
    a = ap.parse_args()
    main(a.skip_download, a.skip_cv)
