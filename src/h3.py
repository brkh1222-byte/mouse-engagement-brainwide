"""H3 (prereg §7, amendments A10, A10-list, A11, A12): do IBL and Steinmetz region effects agree?

For each Steinmetz analysis:
  * IBL effects: results/region_effects.csv (primary; Beryl regions) and
    results/region_effects_A10_pooled.csv (the 13 pooled coarse labels).
  * Steinmetz effects: results/region_effects_<ST analysis>.csv; pooled regions are named "pool:<label>".
  * Shared regions: included (>= 3 sessions) in both datasets.
  * Spearman rho, one-sided permutation p (10,000 permutations of the region labels, seeded):
      p = (1 + #{rho_perm >= rho}) / (1 + 10,000)
  * "all"  = Beryl + pooled regions (confirmatory, A11); "beryl_only" = Beryl regions only (A10-list).
  * Fewer than 8 shared regions -> reported as underpowered, descriptive only.

Run:  .venv/bin/python src/h3.py [ST_primary ST_S8 ...]   -> results/h3_summary.json, results/h3_pairs.csv
      .venv/bin/python src/h3.py --a13 [...]  reads the amendment-A13 tables (*_A13.csv) and writes
      results/h3_summary_A13.json, results/h3_pairs_A13.csv. A13 changes only session p-values, so
      H3's inputs (effects, inclusion) should not change; src/run_a13.py runs this only if they do.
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

N_PERM = 10_000
MIN_SHARED = 8


def ibl_effects(suf=""):
    fine = pd.read_csv(C.RESULTS / f"region_effects{suf}.csv")
    pool = pd.read_csv(C.RESULTS / f"region_effects_A10_pooled{suf}.csv")
    pool["region"] = "pool:" + pool["region"]
    return pd.concat([fine.assign(pooled=False), pool.assign(pooled=True)], ignore_index=True)


def h3(ibl, st, rng):
    m = ibl[ibl.included][["region", "effect", "pooled", "n_sessions"]].merge(
        st[st.included][["region", "effect", "n_sessions"]], on="region", suffixes=("_ibl", "_st"))
    out = {}
    for name, d in [("all", m), ("beryl_only", m[~m.pooled])]:
        n = len(d)
        res = dict(n_shared=n, regions=d.region.tolist())
        if n >= 3:
            a, b = d.effect_ibl.to_numpy(), d.effect_st.to_numpy()
            rho = stats.spearmanr(a, b).statistic
            perm = np.array([stats.spearmanr(a, rng.permutation(b)).statistic for _ in range(N_PERM)])
            p = (1 + (perm >= rho).sum()) / (1 + N_PERM)
            res.update(rho=float(rho), p_perm_one_sided=float(p), underpowered=bool(n < MIN_SHARED),
                       supported=bool(n >= MIN_SHARED and p < 0.05))
        else:
            res.update(rho=None, p_perm_one_sided=None, underpowered=True, supported=False)
        out[name] = res
    return out, m


def main():
    args = sys.argv[1:]
    suf = "_A13" if "--a13" in args else ""
    names = [x for x in args if x != "--a13"] or ["ST_primary", "ST_S8", "ST_S2", "ST_primary_pseudo", "ST_S8_pseudo",
                             "ST_S2_pseudo", "ST_S9", "ST_S3"]
    ibl = ibl_effects(suf)
    summary, pairs = {}, []
    for a in names:
        f = C.RESULTS / f"region_effects_{a}{suf}.csv"
        if not f.exists():
            continue
        rng = np.random.default_rng(C.RANDOM_SEED)       # same permutations for every analysis
        summary[a], m = h3(ibl, pd.read_csv(f), rng)
        pairs.append(m.assign(steinmetz_analysis=a))
    (C.RESULTS / f"h3_summary{suf}.json").write_text(json.dumps(summary, indent=2))
    if pairs:
        pd.concat(pairs).to_csv(C.RESULTS / f"h3_pairs{suf}.csv", index=False, float_format="%.6g")
    print(json.dumps({a: {k: {x: v[x] for x in ("n_shared", "rho", "p_perm_one_sided", "underpowered",
                                                   "supported")} for k, v in s.items()}
                      for a, s in summary.items()}, indent=2))


if __name__ == "__main__":
    main()
