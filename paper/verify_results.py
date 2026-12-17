"""Independent re-check of the pre-registered tests from the committed result files (prereg §7).

Written for the AI-drafted manuscript (2026-12-15). Uses only the Python standard library, so it runs
without the project .venv. It reads results/region_effects*.csv, results/region_summary*.json,
results/h3_pairs.csv, results/h3_summary.json and results/decode/*/sessions.csv, and

  1. recomputes, for every analysis, the region p-value from the stored Stouffer z
     (p = 1 - Phi(z)), the Benjamini-Hochberg q-values over included regions (>= 3 sessions),
     the number of regions with q < 0.05 (H1 rule), and the one-sided Mann-Whitney U test of
     Group A > Group B effect sizes (H2 rule; exact and normal-approximation p);
  2. recomputes the Spearman rho of every H3 comparison from h3_pairs.csv, and an independent
     one-sided permutation p (10,000 permutations, Python's own RNG, so it differs from the stored
     p by Monte-Carlo error only);
  3. compares everything with the stored summaries and prints every derived number used in the
     manuscript (see paper/numbers_provenance.md).

It cannot recompute the Stouffer z itself: the per-pair parquet files are git-ignored and stay on
the analysis machine. Region-level z, effect, n_sessions etc. are taken from the CSVs as stored.

Run:  python3 paper/verify_results.py > paper/verify_results_output.txt
"""
from __future__ import annotations

import csv
import glob
import json
import math
import os
import random
import statistics
from collections import Counter
from functools import lru_cache

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(ROOT, "results")
ND = statistics.NormalDist()
Q = 0.05
GROUP_A = ["MRN", "SCm", "SCs", "PAG", "APN", "MOs", "MOp", "ACAd", "ACAv", "PL", "ILA", "ORBl", "ORBm", "ORBvl"]
GROUP_B = ["VISp", "AUDp", "SSp-bfd", "SSp-ul", "SSp-ll", "SSp-m", "SSp-n", "SSp-tr", "SSp-un"]
IBL = ["primary", "S1_block_labels", "S3_trialnum_pupil", "S4_thr07", "S4_thr09", "S5_left", "S5_right",
       "S6_pseudo_null", "S7_k4", "S9_right_me_licks", "S10_wheel_only", "A10_pooled"]
ST = ["ST_primary", "ST_S8", "ST_S2", "ST_primary_pseudo", "ST_S8_pseudo", "ST_S2_pseudo", "ST_S9", "ST_S3"]


def read_csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def fnum(x):
    return float(x) if x not in ("", None) else float("nan")


def bh(p):
    n = len(p)
    order = sorted(range(n), key=lambda i: p[i])
    q = [0.0] * n
    running = 1.0
    for rank in range(n, 0, -1):
        i = order[rank - 1]
        running = min(running, p[i] * n / rank)
        q[i] = min(running, 1.0)
    return q


@lru_cache(maxsize=None)
def _count(u2, n, m):
    """Number of orderings of n A-values and m B-values with 2*U_A == u2 (no ties)."""
    if u2 < 0:
        return 0
    if n == 0 or m == 0:
        return 1 if u2 == 0 else 0
    # largest element is either from A (beats all m B's) or from B
    return _count(u2 - 2 * m, n - 1, m) + _count(u2, n, m - 1)


def mwu_greater(a, b):
    u = sum(1.0 if x > y else 0.5 if x == y else 0.0 for x in a for y in b)
    n, m = len(a), len(b)
    ties = len(set(a) | set(b)) < n + m
    total = math.comb(n + m, n)
    exact = sum(_count(k, n, m) for k in range(int(round(2 * u)), 2 * n * m + 1, 2)) / total
    mu, sd = n * m / 2, math.sqrt(n * m * (n + m + 1) / 12)   # no tie correction (no ties found)
    asym = 1 - ND.cdf((u - mu - 0.5) / sd)                    # continuity correction, as scipy
    return u, exact, asym, ties


def ranks(x):
    order = sorted(range(len(x)), key=lambda i: x[i])
    r = [0.0] * len(x)
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and x[order[j + 1]] == x[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return r


def pearson(a, b):
    ma, mb = statistics.fmean(a), statistics.fmean(b)
    num = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    den = math.sqrt(sum((x - ma) ** 2 for x in a) * sum((y - mb) ** 2 for y in b))
    return num / den


def spearman(a, b):
    return pearson(ranks(a), ranks(b))


def fmt(x, d=3):
    return "nan" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{d}f}"


def analyse_regions(name):
    suf = "" if name == "primary" else f"_{name}"
    rows = read_csv(os.path.join(R, f"region_effects{suf}.csv"))
    summ = json.load(open(os.path.join(R, f"region_summary{suf}.json")))
    inc = [r for r in rows if int(fnum(r["n_sessions"])) >= 3]
    p = [1 - ND.cdf(fnum(r["stouffer_z"])) for r in inc]
    q = bh(p)
    for r, pi, qi in zip(inc, p, q):
        r["_p"], r["_q"] = pi, qi
        # stored values agree?
        assert abs(pi - fnum(r["p_region"])) < 1e-4 * max(1e-3, pi), (name, r["region"], pi, r["p_region"])
        assert abs(qi - fnum(r["q_fdr"])) < 1e-4 * max(1e-3, qi), (name, r["region"], qi, r["q_fdr"])
    sig = sorted([r for r in inc if r["_q"] < Q], key=lambda r: r["_p"])
    assert [r["region"] for r in sig] == summ["significant_regions"] or \
        sorted(r["region"] for r in sig) == sorted(summ["significant_regions"]), name
    assert len(inc) == summ["n_regions_included"], name
    out = dict(name=name, summ=summ, rows=rows, inc=inc, sig=sig)
    st = name.startswith("ST_")
    ga = [r for r in inc if r["region"] in GROUP_A]
    gb = [r for r in inc if r["region"] in GROUP_B]
    if ga and gb:
        a = [fnum(r["effect"]) for r in ga]
        b = [fnum(r["effect"]) for r in gb]
        u, pex, pas, ties = mwu_greater(a, b)
        out["h2"] = dict(U=u, p_exact=pex, p_asym=pas, ties=ties, nA=len(a), nB=len(b),
                         medA=statistics.median(a), medB=statistics.median(b),
                         A=sorted((r["region"], fnum(r["effect"])) for r in ga),
                         B=sorted((r["region"], fnum(r["effect"])) for r in gb))
        if summ.get("H2"):
            assert abs(u - summ["H2"]["U"]) < 1e-9, name
            assert min(abs(pex - summ["H2"]["p"]), abs(pas - summ["H2"]["p"])) < 1e-6, (name, pex, pas, summ["H2"]["p"])
    out["st"] = st
    return out


def main():
    res = {}
    print("# Output of paper/verify_results.py (stdlib re-check of prereg §7 tests)\n")
    print("All stored p_region and q_fdr values were reproduced from the stored Stouffer z (rel. tol 1e-4);")
    print("all stored significant-region lists, H2 U statistics and H2 p-values were reproduced.\n")
    for name in IBL + ST:
        res[name] = o = analyse_regions(name)
        s = o["summ"]
        inc = o["inc"]
        print(f"## {name}")
        print(f"sessions with >=1 scored pair {s['n_sessions']}; pairs {s['n_pairs']}; regions any {s['n_regions_any']}; "
              f"included (>=3 sessions) {s['n_regions_included']}")
        print(f"mean pair AUC {fmt(s['mean_pair_auc'])}; mean pair null median {fmt(s['mean_pair_null_median'])}; "
              f"mean pair effect {fmt(s['mean_pair_effect'])}")
        minq = min(r["_q"] for r in inc)
        npos = sum(fnum(r["effect"]) > 0 for r in inc)
        np05 = sum(r["_p"] < 0.05 for r in inc)
        print(f"min q {fmt(minq)}; regions q<0.05: {len(o['sig'])}; uncorrected p<0.05: {np05}; "
              f"included regions with effect>0: {npos}/{len(inc)}")
        ninf = [r for r in inc if math.isinf(fnum(r["stouffer_z"]))]
        print(f"included regions with Stouffer z = -inf (>= 1 session with p = 1): {len(ninf)}/{len(inc)}; "
              f"their region x session pairs {sum(int(fnum(r['n_sessions'])) for r in ninf)}/"
              f"{sum(int(fnum(r['n_sessions'])) for r in inc)}; largest: "
              + ", ".join(f"{r['region']} ({r['n_sessions']})" for r in
                          sorted(ninf, key=lambda r: -fnum(r["n_sessions"]))[:6]))
        if inc and "mean_cov_only_auc" in inc[0]:
            cov = [fnum(r["mean_cov_only_auc"]) for r in inc if not math.isnan(fnum(r["mean_cov_only_auc"]))]
            if cov:
                print(f"median over included regions of mean covariate-only AUC {fmt(statistics.median(cov))}")
        for r in o["sig"]:
            print(f"  SIG {r['region']}: n_sessions {r['n_sessions']}, n_mice {r['n_mice']}, z {fmt(fnum(r['stouffer_z']),2)}, "
                  f"p {r['_p']:.2e}, q {fmt(r['_q'])}, effect {fmt(fnum(r['effect']))} ± {fmt(fnum(r['effect_sem']))} (SEM), "
                  f"mean AUC {fmt(fnum(r['mean_auc']))}, null median {fmt(fnum(r['mean_null_median']))}")
        top = sorted(inc, key=lambda r: r["_p"])[:8]
        print("  top 8 by p: " + "; ".join(
            f"{r['region']} (n={r['n_sessions']}, z={fmt(fnum(r['stouffer_z']),2)}, q={fmt(r['_q'])}, eff={fmt(fnum(r['effect']))})"
            for r in top))
        if "h2" in o:
            h = o["h2"]
            print(f"  H2: U {h['U']:.0f}, n_A {h['nA']}, n_B {h['nB']}, median A {fmt(h['medA'])}, median B {fmt(h['medB'])}, "
                  f"p exact {fmt(h['p_exact'],4)}, p normal-approx {fmt(h['p_asym'],4)}, ties {h['ties']}, "
                  f"stored p {fmt(s['H2']['p'],4) if s.get('H2') else 'n/a'}")
            if name in ("primary", "S7_k4", "S1_block_labels", "S5_left"):
                print("    A: " + ", ".join(f"{k} {fmt(v)}" for k, v in h["A"]))
                print("    B: " + ", ".join(f"{k} {fmt(v)}" for k, v in h["B"]))
        print()

    # cross-analysis: where do sensitivity-significant regions sit in the primary analysis?
    prim = {r["region"]: r for r in res["primary"]["inc"]}
    print("## Regions significant in any IBL sensitivity analysis, with their primary values")
    seen = Counter()
    for name in IBL[1:]:
        for r in res[name]["sig"]:
            seen[r["region"]] += 1
            pr = prim.get(r["region"])
            pv = (f"primary n={pr['n_sessions']}, z={fmt(fnum(pr['stouffer_z']),2)}, p={pr['_p']:.4f}, q={fmt(pr['_q'])}, "
                  f"eff={fmt(fnum(pr['effect']))}") if pr else "not included in primary"
            print(f"  {name}: {r['region']} (q={fmt(r['_q'])}) | {pv}")
    print(f"  count of IBL analyses (excl. primary, A10) in which each region is significant: "
          f"{dict((k, v) for k, v in seen.items())}")
    s5 = {r["region"] for r in res["S5_left"]["sig"]} & {r["region"] for r in res["S5_right"]["sig"]}
    print(f"  S5 rule (A8): regions significant in BOTH S5_left and S5_right: {sorted(s5) or 'none'}")
    for reg in ("RSPd", "MRN", "MS", "MD", "IP", "APN", "IRN", "AId", "LSr"):
        line = []
        for name in IBL[:-1]:
            d = {r["region"]: r for r in res[name]["inc"]}
            line.append(f"{name}:{fmt(d[reg]['_q']) if reg in d else '-'}")
        print(f"  q across IBL analyses, {reg}: " + " ".join(line))
    print()

    # Manuscript Table 1: primary top 8 by p + MD, with S7 values
    print("## Manuscript Table 1: primary top 8 by p (+ MD), with S7 (K=4) values")
    s7 = {r["region"]: r for r in res["S7_k4"]["inc"]}
    s7all = {r["region"]: r for r in res["S7_k4"]["rows"]}
    top = sorted(res["primary"]["inc"], key=lambda r: r["_p"])[:8] + [prim["MD"]]
    for r in top:
        k = s7.get(r["region"])
        if k:
            s7txt = f"S7 n={k['n_sessions']}, q={fmt(k['_q'])}, eff={fmt(fnum(k['effect']))}"
        elif r["region"] in s7all:
            s7txt = f"S7 not included (n={s7all[r['region']]['n_sessions']} < 3)"
        else:
            s7txt = "S7 absent"
        print(f"  {r['region']}: n={r['n_sessions']}, z={fmt(fnum(r['stouffer_z']),2)}, q={fmt(r['_q'])}, "
              f"eff={fmt(fnum(r['effect']))} | {s7txt}")
    n_runs = [n for n in IBL[1:-1] if res[n]["sig"]]
    print(f"  IBL sensitivity runs (of {len(IBL[1:-1])}) with >= 1 region q<0.05: {len(n_runs)} {n_runs}")
    print()

    # H3
    print("## H3 re-check (Spearman from h3_pairs.csv; independent 10,000-permutation p with Python RNG)")
    pairs = read_csv(os.path.join(R, "h3_pairs.csv"))
    h3s = json.load(open(os.path.join(R, "h3_summary.json")))
    rng = random.Random(12345)
    for a in ST:
        for scope in ("all", "beryl_only"):
            d = [r for r in pairs if r["steinmetz_analysis"] == a and (scope == "all" or r["pooled"] == "False")]
            x = [fnum(r["effect_ibl"]) for r in d]
            y = [fnum(r["effect_st"]) for r in d]
            rho = spearman(x, y)
            ge = 0
            yy = list(y)
            for _ in range(10_000):
                rng.shuffle(yy)
                ge += spearman(x, yy) >= rho - 1e-12
            p = (1 + ge) / 10_001
            st = h3s[a][scope]
            assert len(d) == st["n_shared"], (a, scope)
            assert abs(rho - st["rho"]) < 1e-3, (a, scope, rho, st["rho"])
            print(f"  {a} {scope}: n {len(d)}, rho {fmt(rho)} (stored {fmt(st['rho'])}), p_perm here {fmt(p)} "
                  f"(stored {fmt(st['p_perm_one_sided'])}), underpowered {st['underpowered']}, supported {st['supported']}")
    rhos = [h3s[a][s]["rho"] for a in ST for s in ("all", "beryl_only")]
    ps = [h3s[a][s]["p_perm_one_sided"] for a in ST for s in ("all", "beryl_only")]
    print(f"  range over all 16 H3 tests: rho {fmt(min(rhos))} to {fmt(max(rhos))}; stored p {fmt(min(ps))} to {fmt(max(ps))}")
    print()

    # Steinmetz donor counts (A12) and session counts
    print("## Session tables (results/decode/<analysis>/sessions.csv)")
    for name in IBL + ST:
        rows = read_csv(os.path.join(R, "decode", name, "sessions.csv"))
        st = Counter(r["status"] for r in rows)
        done = [r for r in rows if r["status"] == "done"]
        don = [fnum(r["n_donors"]) for r in done]
        zero = sum(1 for x in don if x == 0)
        withd = [r for r in done if fnum(r["n_donors"]) > 0]
        print(f"  {name}: rows {len(rows)}, done {st['done']} ({len({r['subject'] for r in done})} mice), "
              f"skipped {st['skipped']}, done with 0 donors {zero}, done with >=1 donor {len(withd)} "
              f"({len({r['subject'] for r in withd})} mice), "
              f"donors median {statistics.median(don):g} (min {min(don):g}, max {max(don):g})")
        if name == "primary":
            print(f"    skip reasons: {dict(Counter(r['reason'] for r in rows if r['status'] != 'done'))}")
            ne = [fnum(r['n_eng']) for r in done]
            nd = [fnum(r['n_dis']) for r in done]
            mv = [fnum(r['n_move_excl']) for r in done]
            print(f"    done sessions: median engaged trials {statistics.median(ne):g}, median disengaged {statistics.median(nd):g}, "
                  f"mice {len(set(r['subject'] for r in done))}")
    print()

    # K=4 vs K=3 crosstab
    k4 = json.load(open(os.path.join(R, "glmhmm_summary_k4.json")))
    ct = k4["label_crosstab_k3_rows_vs_k4_cols"]["disengaged"]
    tot = sum(ct.values())
    print("## K=3 'disengaged' trials under K=4 (glmhmm_summary_k4.json crosstab)")
    print(f"  total K=3 disengaged {tot}; -> K=4 engaged {ct['engaged']} ({ct['engaged'] / tot:.3f} of all); "
          f"among those labelled under K=4: {ct['engaged'] / (ct['engaged'] + ct['disengaged']):.3f}; "
          f"kappa {k4['cohen_kappa_k3_vs_k4_on_trials_labelled_in_both']}, n {k4['n_trials_labelled_in_both']}")
    print()

    # GLM-HMM CV
    print("## GLM-HMM held-out bits/trial vs K=1 (mean over 5 folds)")
    for f in ("glmhmm_cv.csv", "steinmetz_glmhmm_cv.csv"):
        rows = read_csv(os.path.join(R, f))
        ks = sorted({int(r["K"]) for r in rows})
        print(f"  {f}: " + ", ".join(
            f"K={k}: {statistics.fmean(fnum(r['bits_per_trial_vs_K1']) for r in rows if int(r['K']) == k):.3f}" for k in ks))


if __name__ == "__main__":
    main()
