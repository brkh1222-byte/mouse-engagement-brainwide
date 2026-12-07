"""Sensitivity check S7 (behaviour only): 4-state GLM-HMM on the IBL BWM sessions.

Held-out likelihood was still improving from K=3 to K=4 (results/glmhmm_cv.csv),
and Mohammadi et al. 2025 (Nat Commun) found 4 states in IBL block sessions. This
script checks whether moving to K=4 would change which trials count as
engaged/disengaged.

Same design and fitting recipe as src/glmhmm.py (Ashwood inputs, global fit, then
per-mouse MAP refits started from the global fit). Only the number of states differs.

Mapping 4 states onto engaged / disengaged (fixed rule, applied per mouse):
  a state is "engaged-type" if its stimulus weight is above the midpoint between the
  largest and smallest stimulus weights of that mouse's 4 states; otherwise it is
  "disengaged-type". P(engaged) = sum of posteriors of engaged-type states, and
  the 0.8 / 0.2 thresholds are applied as for K=3.
States are ordered by stimulus weight (state0 = strongest stimulus weight).

Outputs: results/glmhmm_states_k4.parquet (+ .csv.gz), results/glmhmm_summary_k4.json,
         results/glmhmm_per_mouse_k4.csv
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

sys.path.insert(0, os.path.dirname(__file__))
import config as C  # noqa: E402
from glmhmm import INPUTS, load_all, to_batch  # noqa: E402
from glmhmm_core import GLMHMM, fit_best_of  # noqa: E402

K = 4


def main(n_inits=3):
    rng = np.random.default_rng(C.RANDOM_SEED + 4)
    df, _ = load_all()
    t0 = time.time()
    glob, _ = fit_best_of(to_batch(df, INPUTS), K, len(INPUTS), n_inits, rng,
                          C.GLMHMM_PRIOR_SIGMA, C.GLMHMM_DIRICHLET_ALPHA)
    o = np.argsort(-glob.W[:, 0])
    glob.W, glob.A, glob.pi = glob.W[o], glob.A[np.ix_(o, o)], glob.pi[o]
    print(f"global K=4 fit {time.time() - t0:.0f}s\n{glob.W.round(2)}", flush=True)

    out, pm = [], []
    for subj, g in df.groupby("subject", sort=True):
        b = to_batch(g, INPUTS)
        m = GLMHMM(K, len(INPUTS), C.GLMHMM_PRIOR_SIGMA, C.GLMHMM_DIRICHLET_ALPHA,
                   W=glob.W.copy(), A=glob.A.copy(), pi=glob.pi.copy())
        m.fit(b)
        o = np.argsort(-m.W[:, 0])                       # order by stimulus weight
        W = m.W[o]
        mid = (W[:, 0].max() + W[:, 0].min()) / 2
        eng_type = W[:, 0] > mid
        gamma, _ = m.posteriors(b)
        gamma = gamma[..., o]
        for s, (_, gs) in enumerate(g.groupby("eid", sort=False)):
            gs = gs.copy()
            gs[[f"p_state{k}" for k in range(K)]] = gamma[s, :len(gs)]
            gs["p_engaged_k4"] = gamma[s, :len(gs)][:, eng_type].sum(1)
            out.append(gs)
        pm.append({"subject": subj, "n_engaged_type_states": int(eng_type.sum()),
                   **{f"w_state{k}_{inp}": W[k, j] for k in range(K) for j, inp in enumerate(INPUTS)},
                   **{f"engaged_type_state{k}": bool(eng_type[k]) for k in range(K)}})
    res = pd.concat(out, ignore_index=True)
    thr = C.STATE_POSTERIOR_THRESHOLD
    res["state_k4"] = res[[f"p_state{k}" for k in range(K)]].to_numpy().argmax(1)
    res["engagement_label_k4"] = np.select([res.p_engaged_k4 > thr, res.p_engaged_k4 < 1 - thr],
                                           ["engaged", "disengaged"], "unlabelled")
    keep = ["eid", "subject", "trial"] + [f"p_state{k}" for k in range(K)] + \
           ["p_engaged_k4", "state_k4", "engagement_label_k4"]
    res[keep].to_parquet(C.RESULTS / "glmhmm_states_k4.parquet")
    res[keep].to_csv(C.RESULTS / "glmhmm_states_k4.csv.gz", index=False, compression="gzip", float_format="%.8g")
    pmd = pd.DataFrame(pm); pmd.to_csv(C.RESULTS / "glmhmm_per_mouse_k4.csv", index=False)

    # ---- comparison with K=3 labels
    k3 = pd.read_parquet(C.RESULTS / "glmhmm_states.parquet")
    m_ = k3.merge(res[keep], on=["eid", "subject", "trial"])
    both = m_[(m_.engagement_label != "unlabelled") & (m_.engagement_label_k4 != "unlabelled")]
    kappa = cohen_kappa_score(both.engagement_label, both.engagement_label_k4)
    lab = pd.crosstab(m_.engagement_label, m_.engagement_label_k4)
    st = pd.crosstab(m_.state_k4, m_.state, normalize="index").round(3)
    acc = m_.assign(c=m_.feedbackType == 1).groupby("state_k4").c.mean().round(3)
    cnt = res.groupby("eid").engagement_label_k4.value_counts().unstack(fill_value=0)
    ok = (cnt.get("engaged", 0) >= C.MIN_TRIALS_PER_STATE) & (cnt.get("disengaged", 0) >= C.MIN_TRIALS_PER_STATE)
    blk = m_[m_.probabilityLeft != 0.5]
    summary = {
        "K": K, "inputs": INPUTS,
        "global_W_ordered_by_stimulus_weight": {f"state{k}": dict(zip(INPUTS, glob.W[k].round(3).tolist())) for k in range(K)},
        "global_A": glob.A.round(4).tolist(),
        "expected_dwell_trials": (1 / (1 - np.diag(glob.A))).round(1).tolist(),
        "occupancy_argmax": res.state_k4.value_counts(normalize=True).sort_index().round(4).to_dict(),
        "accuracy_by_state": acc.to_dict(),
        "mice_by_number_of_engaged_type_states": pmd.n_engaged_type_states.value_counts().sort_index().to_dict(),
        "fraction_of_mice_with_state_k_engaged_type": {f"state{k}": round(pmd[f"engaged_type_state{k}"].mean(), 3) for k in range(K)},
        "k4_state_vs_k3_state_rowfrac": {str(k): v for k, v in st.T.to_dict().items()},
        "label_fractions_k4": res.engagement_label_k4.value_counts(normalize=True).round(4).to_dict(),
        "label_crosstab_k3_rows_vs_k4_cols": {r: lab.loc[r].to_dict() for r in lab.index},
        "cohen_kappa_k3_vs_k4_on_trials_labelled_in_both": round(float(kappa), 3),
        "n_trials_labelled_in_both": int(len(both)),
        "sessions_meeting_inclusion_rule_k4": int(ok.sum()),
        "k4_state_by_block_rowfrac": pd.crosstab(np.where(blk.probabilityLeft > 0.5, "left_block", "right_block"),
                                                  blk.state_k4, normalize="index").round(3).to_dict(),
    }
    summary = json.loads(json.dumps(summary, default=lambda x: x.item() if hasattr(x, "item") else str(x)))
    with open(C.RESULTS / "glmhmm_summary_k4.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
