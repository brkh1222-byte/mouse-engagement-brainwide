"""A12 helper: recover the per-mouse Steinmetz GLM-HMM parameters (weights W, transitions A, pi).

steinmetz.py saved the per-mouse transition matrices but not the weights. This script repeats
steinmetz.main() step by step (same code, same seed, same order of random draws, CV included,
so the random state is identical) but writes nothing except the parameters:
    results/steinmetz_glmhmm_params.npz
It then checks that the refitted models reproduce the stored posteriors
(results/steinmetz_glmhmm_states.parquet). Behaviour only: no neural data are read.

Run: .venv/bin/python src/steinmetz_refit_params.py
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import config as C  # noqa: E402
import steinmetz as S  # noqa: E402
from glmhmm_core import CategoricalGLMHMM, fit_best_of_cat  # noqa: E402


def main():
    rng = np.random.default_rng(C.RANDOM_SEED)
    df = pd.concat([pd.read_parquet(f) for f in sorted(S.TRIALS_DIR.glob("*.parquet"))], ignore_index=True)
    df = pd.concat([S.design(g) for _, g in df.groupby("session", sort=False)], ignore_index=True)
    sd_l, sd_r = df.visual_stimulus_left_contrast.std(), df.visual_stimulus_right_contrast.std()
    df["contrast_left"] = df.visual_stimulus_left_contrast / sd_l
    df["contrast_right"] = df.visual_stimulus_right_contrast / sd_r
    # CV block: repeated only so the random state matches steinmetz.main() exactly
    sess = np.array(sorted(df.session.unique()), dtype=object)
    rng.shuffle(sess)
    for f, test in enumerate(np.array_split(sess, 5)):
        btr = S.to_batch(df[~df.session.isin(test)])
        for K in (1, 2, 3, 4):
            fit_best_of_cat(btr, K, len(S.INPUTS), 3, 3 if K > 1 else 1, rng,
                            C.GLMHMM_PRIOR_SIGMA, C.GLMHMM_DIRICHLET_ALPHA)
    glob, _ = fit_best_of_cat(S.to_batch(df), C.N_STATES, len(S.INPUTS), 3, C.GLMHMM_N_INITS, rng,
                              C.GLMHMM_PRIOR_SIGMA, C.GLMHMM_DIRICHLET_ALPHA)
    acc, _, _ = S.state_accuracy(glob, sd_l, sd_r)
    order = list(np.argsort(-acc))
    glob.W, glob.A, glob.pi = glob.W[order], glob.A[np.ix_(order, order)], glob.pi[order]
    stored = pd.read_parquet(C.RESULTS / "steinmetz_glmhmm_states.parquet")
    params, diffs = {}, []
    for subj, g in df.groupby("subject"):
        m = CategoricalGLMHMM(C.N_STATES, len(S.INPUTS), 3, C.GLMHMM_PRIOR_SIGMA, C.GLMHMM_DIRICHLET_ALPHA,
                              W=glob.W.copy(), A=glob.A.copy(), pi=glob.pi.copy())
        m.fit(S.to_batch(g))
        params[subj] = (m.W, m.A, m.pi)
        gamma, _ = m.posteriors(S.to_batch(g))
        for s, (se, gs) in enumerate(g.groupby("session", sort=False)):
            st = stored[stored.session == se].sort_values("trial")
            diffs.append(np.abs(gamma[s, :len(gs)] - st[["p_state0", "p_state1", "p_state2"]].to_numpy()).max())
    np.savez(C.RESULTS / "steinmetz_glmhmm_params.npz", subjects=np.array(list(params)),
             W=np.stack([p[0] for p in params.values()]), A=np.stack([p[1] for p in params.values()]),
             pi=np.stack([p[2] for p in params.values()]), sd_l=sd_l, sd_r=sd_r)
    print(f"max |posterior difference| vs stored, per session: max {max(diffs):.2e}, median {np.median(diffs):.2e}")


if __name__ == "__main__":
    main()
