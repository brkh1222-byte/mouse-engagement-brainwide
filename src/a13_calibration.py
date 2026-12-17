"""Exploratory check of amendment A13 (written 2026-12-17, AFTER the A13 results were seen).

Two questions about the mid-p aggregation, for every analysis:

  1. Is it calibrated? One null decode per session (the same donor for all regions of that session, so the
     dependence between regions is kept) is treated as if it were the real one and scored against the
     session's remaining null decodes. Stouffer z and BH-FDR then run exactly as in A13. Repeated N_REP
     times, this gives the chance of >= 1 region with q < 0.05 when there is no effect, and an empirical
     null distribution of every region's z ("empirical" p, q and max-z family-wise p below).
     What it cannot test: whether the animal's own labels are exchangeable with the donors' labels, which
     the session-permutation null assumes. It also draws sessions independently.
  2. Does the result depend on the convention? The same aggregation with three other session p-values that
     are also always < 1: (1 + #>=)/(n + 2), and the registered p capped at n/(n + 1) or at 1 - 1/(2(n + 1)).
     The first was rejected in A13 before any corrected result existed; the two caps were added here.

None of this replaces A13 or the registered result. Nothing here is a confirmatory test.

Needs:  tar -xzf results/decode_per_session.tar.gz -C results
Run:    python src/a13_calibration.py [--decode-dir DIR]
Output: results/exploratory/a13_calibration.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(__file__))
import aggregate as A  # noqa: E402
import config as C  # noqa: E402
from run_a13 import ALL, DEFAULT_DECODE  # noqa: E402

N_REP = 50_000
SEED = 20261217


def check(analysis, decode_dir):
    pairs = A.load_pairs(analysis, decode_dir)
    pairs = pairs[pairs.n_null > 0].reset_index(drop=True)
    cache, nulls = {}, []
    for r in pairs.itertuples():
        if r.eid not in cache:
            with np.load(A.decode_folder(analysis, decode_dir) / f"{r.eid}_null.npz", allow_pickle=False) as z:
                cache[r.eid] = {k: z[k] for k in z.files}
        nulls.append(cache[r.eid][A.null_key(r.region)])
    n = np.array([len(x) for x in nulls])
    regions, ri = np.unique(pairs.region, return_inverse=True)
    sess, si = np.unique(pairs.eid, return_inverse=True)
    n_sess = np.zeros(len(sess), int)
    n_sess[si] = n
    assert (n_sess[si] == n).all(), "regions of one session must share the same donors"
    ns = np.bincount(ri)
    inc = ns >= A.MIN_SESSIONS
    names = regions[inc]

    def region_z(p):
        return (np.bincount(ri, stats.norm.isf(p)) / np.sqrt(ns))[inc]

    ge = np.array([(x >= a).sum() for x, a in zip(nulls, pairs.auc)])
    mid = np.array([A.p_midp(a, x) for x, a in zip(nulls, pairs.auc)])
    reg = (1 + ge) / (n + 1)
    conv = {"a13_midp": mid, "one_plus_ge_over_n_plus_2": (1 + ge) / (n + 2),
            "registered_capped_n_over_n_plus_1": np.minimum(reg, n / (n + 1)),
            "registered_capped_1_minus_half_step": np.minimum(reg, 1 - 0.5 / (n + 1))}
    out_conv = {}
    for k, p in conv.items():
        q = A.bh(stats.norm.sf(region_z(p)))
        o = np.argsort(q)
        out_conv[k] = dict(n_significant=int((q < A.Q).sum()), min_q=float(q.min()),
                           significant_regions=[str(names[i]) for i in o if q[i] < A.Q])
    z_obs = region_z(mid)
    q_obs = A.bh(stats.norm.sf(z_obs))

    # score of every null decode against the others of the same session and region (n - 1 references)
    scores = [stats.norm.isf([A.p_midp(x[j], np.delete(x, j)) for j in range(len(x))]) for x in nulls]
    flat = np.concatenate(scores)
    off = np.concatenate([[0], np.cumsum(n)[:-1]])
    rng = np.random.default_rng(SEED)
    Z = np.empty((N_REP, inc.sum()))
    for r in range(N_REP):
        j = (rng.random(len(sess)) * n_sess).astype(int)
        Z[r] = (np.bincount(ri, flat[off + j[si]]) / np.sqrt(ns))[inc]
    P = stats.norm.sf(Z)
    n_sig = np.array([(A.bh(p) < A.Q).sum() for p in P])
    p_emp = (1 + (Z >= z_obs - 1e-12).sum(0)) / (N_REP + 1)
    q_emp = A.bh(p_emp)
    zmax = Z.max(1)
    top = np.argsort(q_obs, kind="stable")[:max(5, int((q_obs < A.Q).sum()))]
    return dict(
        n_regions=int(inc.sum()), n_pairs=int(len(pairs)), median_n_null=float(np.median(n)),
        frac_pairs_n_null_1=float((n == 1).mean()), conventions=out_conv,
        null_simulation=dict(
            n_rep=N_REP, seed=SEED, z_mean=float(Z.mean()), z_sd=float(Z.std()),
            frac_region_p_below_05=float((P < 0.05).mean()), prob_any_q_below_05=float((n_sig > 0).mean())),
        top_regions=[dict(region=str(names[i]), n_sessions=int(ns[inc][i]), z=float(z_obs[i]), q_a13=float(q_obs[i]),
                          p_empirical=float(p_emp[i]), q_empirical=float(q_emp[i]),
                          p_max_z=float((1 + (zmax >= z_obs[i]).sum()) / (N_REP + 1))) for i in top],
        mean_z_over_regions=dict(observed=float(z_obs.mean()),
                                 p_empirical=float((1 + (Z.mean(1) >= z_obs.mean()).sum()) / (N_REP + 1))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--decode-dir", default=str(DEFAULT_DECODE))
    a = ap.parse_args()
    res = {"note": "exploratory; written after the A13 results were seen; see src/a13_calibration.py"}
    for an in ALL:
        res[an] = r = check(an, a.decode_dir)
        print(f"{an:20s} null P(any q<.05)={r['null_simulation']['prob_any_q_below_05']:.3f} sd={r['null_simulation']['z_sd']:.2f} "
              f"median n_null={r['median_n_null']:.0f} | " +
              " | ".join(f"{v['n_significant']} (min q {v['min_q']:.3f})" for v in r["conventions"].values()), flush=True)
    p = C.RESULTS / "exploratory" / "a13_calibration.json"
    p.write_text(json.dumps(res, indent=2))
    print("wrote", p)


if __name__ == "__main__":
    main()
