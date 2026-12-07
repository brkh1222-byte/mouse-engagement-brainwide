"""Region-level statistics (prereg §7): Stouffer z across sessions, BH-FDR across regions, H1, H2.

For each region with >= 3 qualifying sessions (session = region x session pair with a null):
  z_region = sum_s Phi^-1(1 - p_s) / sqrt(n_sessions)        (one-sided)
  p_region = 1 - Phi(z_region)
  effect   = mean_s (real AUC - median null AUC)
Benjamini-Hochberg q-values over all included regions (q = 0.05).
H1: >= 1 region with q < 0.05.
H2: one-sided Mann-Whitney U, effect sizes of Group A > Group B (included regions only).

Run:  .venv/bin/python src/aggregate.py --analysis primary
Writes results/region_effects.csv (primary) or results/region_effects_<analysis>.csv, and a
matching results/region_summary[_<analysis>].json.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(__file__))
import config as C  # noqa: E402

MIN_SESSIONS = 3
Q = 0.05
GROUP_A = ["MRN", "SCm", "SCs", "PAG", "APN", "MOs", "MOp", "ACAd", "ACAv", "PL", "ILA", "ORBl", "ORBm", "ORBvl"]
GROUP_B = ["VISp", "AUDp", "SSp-bfd", "SSp-ul", "SSp-ll", "SSp-m", "SSp-n", "SSp-tr", "SSp-un"]


def bh(p):
    p = np.asarray(p, float)
    n = len(p)
    o = np.argsort(p)
    q = p[o] * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(n)
    out[o] = np.minimum(q, 1)
    return out


def load_pairs(analysis):
    d = C.RESULTS / "decode" / analysis
    files = [f for f in glob.glob(str(d / "*.parquet"))]
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def aggregate(pairs: pd.DataFrame):
    pairs = pairs[pairs.n_null > 0].copy()
    pairs["z"] = stats.norm.isf(pairs["p"])            # Phi^-1(1 - p)
    g = pairs.groupby("region")
    reg = pd.DataFrame({
        "n_sessions": g.size(), "n_mice": g["subject"].nunique(), "stouffer_z": g["z"].sum() / np.sqrt(g.size()),
        "effect": g["effect"].mean(), "effect_sem": g["effect"].sem(), "mean_auc": g["auc"].mean(),
        "mean_null_median": g["null_median"].mean(), "mean_cov_only_auc": g["cov_only_auc"].mean(),
        "median_units": g["n_units"].median(), "frac_sessions_p05": g["p"].apply(lambda x: (x < 0.05).mean()),
    }).reset_index()
    reg["included"] = reg["n_sessions"] >= MIN_SESSIONS
    reg["p_region"] = stats.norm.sf(reg["stouffer_z"])
    reg["q_fdr"] = np.nan
    inc = reg["included"]
    reg.loc[inc, "q_fdr"] = bh(reg.loc[inc, "p_region"])
    reg["significant"] = reg["q_fdr"] < Q
    reg["group"] = np.where(reg.region.isin(GROUP_A), "A", np.where(reg.region.isin(GROUP_B), "B", ""))
    return reg.sort_values(["included", "p_region"], ascending=[False, True]), pairs


def summary(reg, pairs, analysis):
    inc = reg[reg.included]
    a = inc[inc.group == "A"].effect.to_numpy()
    b = inc[inc.group == "B"].effect.to_numpy()
    h2 = None
    if len(a) and len(b):
        u = stats.mannwhitneyu(a, b, alternative="greater")
        h2 = dict(U=float(u.statistic), p=float(u.pvalue), n_A=len(a), n_B=len(b), median_A=float(np.median(a)),
                  median_B=float(np.median(b)), supported=bool(u.pvalue < 0.05))
    return dict(analysis=analysis, n_sessions=int(pairs.eid.nunique()), n_pairs=int(len(pairs)),
                n_regions_any=int(len(reg)), n_regions_included=int(len(inc)),
                n_significant=int(inc.significant.sum()),
                significant_regions=inc.loc[inc.significant, "region"].tolist(),
                H1_supported=bool(inc.significant.any()), H2=h2,
                mean_pair_auc=float(pairs.auc.mean()), mean_pair_null_median=float(pairs.null_median.mean()),
                mean_pair_effect=float(pairs.effect.mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--analysis", default="primary")
    a = ap.parse_args()
    reg, pairs = aggregate(load_pairs(a.analysis))
    suf = "" if a.analysis == "primary" else f"_{a.analysis}"
    reg.to_csv(C.RESULTS / f"region_effects{suf}.csv", index=False, float_format="%.6g")
    s = summary(reg, pairs, a.analysis)
    (C.RESULTS / f"region_summary{suf}.json").write_text(json.dumps(s, indent=2))
    print(json.dumps(s, indent=2))


if __name__ == "__main__":
    main()
