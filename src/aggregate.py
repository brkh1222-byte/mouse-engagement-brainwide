"""Region-level statistics (prereg §7): Stouffer z across sessions, BH-FDR across regions, H1, H2.

For each region with >= 3 qualifying sessions (session = region x session pair with a null):
  z_region = sum_s Phi^-1(1 - p_s) / sqrt(n_sessions)        (one-sided)
  p_region = 1 - Phi(z_region)
  effect   = mean_s (real AUC - median null AUC)
Benjamini-Hochberg q-values over all included regions (q = 0.05).
H1: >= 1 region with q < 0.05.
H2: one-sided Mann-Whitney U, effect sizes of Group A > Group B (included regions only).

Session p-value (option --p-method):
  registered  (default) prereg §7: p = (1 + #{null >= real}) / (1 + n_null), as stored in the
              per-pair .parquet files. Can equal 1, which gives Phi^-1(0) = -inf and vetoes the region.
  a13_midp    amendment A13 (2026-12-15): Lancaster's mid-p,
              p = (#{null > real} + 0.5 * #{null == real} + 0.5) / (n_null + 1),
              computed from the null AUCs in <eid>_null.npz. Always strictly between 0 and 1.
              Everything else (inclusion, Stouffer, BH-FDR, effects) is identical.

Run:  .venv/bin/python src/aggregate.py --analysis primary [--p-method a13_midp] [--decode-dir DIR]
Writes results/region_effects.csv (primary) or results/region_effects_<analysis>.csv, and a
matching results/region_summary[_<analysis>].json. With --p-method a13_midp the files get the
suffix _A13 (results/region_effects_A13.csv, results/region_effects_<analysis>_A13.csv, ...), so
the registered outputs are never overwritten.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from pathlib import Path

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


P_METHODS = ("registered", "a13_midp")


def p_registered(real: float, null: np.ndarray) -> float:
    """prereg §7: (1 + #{null >= real}) / (1 + n_null)."""
    null = np.asarray(null, float)
    return (1 + (null >= real).sum()) / (1 + len(null))


def p_midp(real: float, null: np.ndarray) -> float:
    """Amendment A13: mid-p = (#{null > real} + 0.5 #{null == real} + 0.5) / (n_null + 1).

    The real AUC counts as one of the n_null + 1 values; strictly larger values count fully,
    exact ties (including the real value itself) count by half. Never 0 or 1 for n_null >= 1.
    NaN null AUCs count in n_null but are never > or == real (as in the registered formula)."""
    if not np.isfinite(real):
        raise ValueError(f"real AUC is not finite ({real}); A13 stops here")
    null = np.asarray(null, float)
    return ((null > real).sum() + 0.5 * (null == real).sum() + 0.5) / (len(null) + 1)


def decode_folder(analysis, decode_dir=None):
    return (C.RESULTS / "decode" if decode_dir is None else Path(decode_dir)) / analysis


def load_pairs(analysis, decode_dir=None):
    d = decode_folder(analysis, decode_dir)
    files = [f for f in glob.glob(str(d / "*.parquet"))]
    if not files:
        raise FileNotFoundError(f"no per-session .parquet files in {d}")
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def null_key(region):
    return f"null__{region}"


def add_midp(pairs: pd.DataFrame, analysis, decode_dir=None) -> pd.DataFrame:
    """Attach the A13 mid-p (column p_mid) and the registered p recomputed from the null .npz
    (column p_reg_from_npz) to every pair. The stored registered p stays in column p."""
    d = decode_folder(analysis, decode_dir)
    pairs = pairs.copy()
    p_mid = np.full(len(pairs), np.nan)
    p_reg = np.full(len(pairs), np.nan)
    n_nan_null = np.zeros(len(pairs), int)
    id_col = "eid" if "eid" in pairs.columns else "session"
    for sid, idx in pairs.groupby(id_col).groups.items():
        with np.load(d / f"{sid}_null.npz", allow_pickle=False) as z:
            for i in idx:
                row = pairs.loc[i]
                null = z[null_key(row.region)] if null_key(row.region) in z.files else np.array([])
                if len(null) != row.n_null:
                    raise ValueError(f"{analysis} {sid} {row.region}: npz has {len(null)} null AUCs, "
                                     f"parquet n_null = {row.n_null}")
                if row.n_null == 0:
                    continue
                k = pairs.index.get_loc(i)
                p_mid[k] = p_midp(row.auc, null)
                p_reg[k] = p_registered(row.auc, null)
                n_nan_null[k] = int(np.isnan(null).sum())
    pairs["p_mid"] = p_mid
    pairs["p_reg_from_npz"] = p_reg
    pairs["n_nan_null"] = n_nan_null
    return pairs


def aggregate(pairs: pd.DataFrame, p_col: str = "p"):
    """Region table. p_col = "p" (registered, default) or "p_mid" (amendment A13)."""
    pairs = pairs[pairs.n_null > 0].copy()
    if p_col != "p":
        pairs["p_registered"] = pairs["p"]
        pairs["p"] = pairs[p_col]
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
    if p_col != "p":                                   # A13: registered-formula values side by side
        r0, _ = aggregate(pairs.assign(p=pairs["p_registered"]).drop(columns=["p_registered", "z"]))
        r0 = r0.set_index("region")
        reg["n_sessions_p1_registered"] = reg.region.map(g["p_registered"].apply(lambda x: int((x >= 1).sum())))
        for c in ("stouffer_z", "p_region", "q_fdr", "significant"):
            reg[f"{c}_registered"] = reg.region.map(r0[c])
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


def output_suffix(analysis, p_method="registered"):
    suf = "" if analysis == "primary" else f"_{analysis}"
    return suf + ("_A13" if p_method == "a13_midp" else "")


def run(analysis, p_method="registered", decode_dir=None):
    """Aggregate one analysis in memory. Returns (region table, pairs, summary dict)."""
    if p_method not in P_METHODS:
        raise ValueError(p_method)
    pairs = load_pairs(analysis, decode_dir)
    if p_method == "registered":
        reg, used = aggregate(pairs)
        return reg, used, summary(reg, used, analysis)
    pairs = add_midp(pairs, analysis, decode_dir)
    reg, used = aggregate(pairs, p_col="p_mid")
    s = summary(reg, used, analysis)
    inc = reg[reg.included]
    s.update(
        p_method="a13_midp (amendment A13: (#null > real + 0.5 #ties + 0.5) / (n_null + 1))",
        registered_formula=dict(
            n_significant=int(inc.significant_registered.sum()),
            significant_regions=inc.loc[inc.significant_registered.astype(bool), "region"].tolist(),
            n_regions_vetoed=int(np.isneginf(inc.stouffer_z_registered).sum()),
            vetoed_regions=inc.loc[np.isneginf(inc.stouffer_z_registered), "region"].tolist()),
        n_pairs_p1_registered=int((used.p_registered >= 1).sum()),
        n_null_auc_nan=int(used.n_nan_null.sum()),
        check_registered_p_from_npz_equals_stored=bool(np.array_equal(used.p_reg_from_npz.to_numpy(),
                                                                      used.p_registered.to_numpy())),
    )
    return reg, used, s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--analysis", default="primary")
    ap.add_argument("--p-method", default="registered", choices=P_METHODS,
                    help="registered = prereg §7 (default); a13_midp = amendment A13 mid-p (writes *_A13 files)")
    ap.add_argument("--decode-dir", default=None,
                    help="folder holding <analysis>/<eid>.parquet + <eid>_null.npz (default results/decode)")
    a = ap.parse_args()
    reg, pairs, s = run(a.analysis, a.p_method, a.decode_dir)
    if a.p_method == "a13_midp" and not s["check_registered_p_from_npz_equals_stored"]:
        sys.exit(f"ABORT: registered p recomputed from the null .npz files differs from the stored p ({a.analysis})")
    suf = output_suffix(a.analysis, a.p_method)
    reg.to_csv(C.RESULTS / f"region_effects{suf}.csv", index=False, float_format="%.6g")
    (C.RESULTS / f"region_summary{suf}.json").write_text(json.dumps(s, indent=2))
    print(json.dumps(s, indent=2))


if __name__ == "__main__":
    main()
