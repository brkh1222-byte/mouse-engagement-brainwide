"""H1 and H2, computed exactly as pre-registered (prereg §1, §7), from the committed region table.

Input:  results/region_effects.csv (IBL primary analysis; written by src/aggregate.py).
Output: results/h1_h2_summary.json

Why a separate script: aggregate.py already writes H1/H2 into results/region_summary.json. This
script recomputes both tests independently from the region table (not from aggregate.py's
summary) and checks that the two agree, so the confirmatory numbers have one documented source.
The per-pair decode files are not needed: H1 and H2 only use region-level values.

H1 (prereg §7): supported if >= 1 IBL region has BH-FDR q < 0.05.
    * Family: all regions passing inclusion (>= 3 qualifying sessions).
    * p_region = 1 - Phi(Stouffer z). It is recomputed from stouffer_z and checked against p_region.
    * BH q-values are recomputed here and checked against q_fdr.
H2 (prereg §1, §7; exploratory): one-sided Mann-Whitney U, region effect sizes, Group A > Group B,
    included regions only, alpha = 0.05. The groups are copied from prereg §1 (fixed lists).

S7 (K=4 labels) is reported next to H1, as prereg §3 requires. It uses the same code on
results/region_effects_S7_k4.csv. It is a sensitivity analysis, not a test of H1.

Amendment A13 (2026-12-15): `python src/h1_h2.py --a13` does the same from the mid-p tables
(results/region_effects_A13.csv, results/region_effects_S7_k4_A13.csv; written by
`aggregate.py --p-method a13_midp`) and writes results/h1_h2_summary_A13.json. That file also holds
the registered-formula H1 (reported alongside, as A13 requires) and checks that H2 is unchanged.

Run:  python src/h1_h2.py [--a13]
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

Q = 0.05
ALPHA_H2 = 0.05
MIN_SESSIONS = 3
# prereg §1, copied verbatim (do not edit)
GROUP_A = ["MRN", "SCm", "SCs", "PAG", "APN", "MOs", "MOp", "ACAd", "ACAv", "PL", "ILA", "ORBl", "ORBm", "ORBvl"]
GROUP_B = ["VISp", "AUDp", "SSp-bfd", "SSp-ul", "SSp-ll", "SSp-m", "SSp-n", "SSp-tr", "SSp-un"]


def bh_qvalues(p):
    """Benjamini-Hochberg adjusted p-values (q-values)."""
    p = np.asarray(p, float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order] * n / np.arange(1, n + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    q = np.empty(n)
    q[order] = np.minimum(ranked, 1.0)
    return q


def h1(reg: pd.DataFrame) -> dict:
    inc = reg[reg.n_sessions >= MIN_SESSIONS].copy()
    p = stats.norm.sf(inc.stouffer_z.to_numpy())
    q = bh_qvalues(p)
    inc["q_recomputed"] = q
    top = inc.sort_values("q_recomputed").head(10)
    return dict(
        n_regions_tested=int(len(inc)),
        n_significant=int((q < Q).sum()),
        significant_regions=inc.loc[q < Q, "region"].tolist(),
        min_q=float(q.min()),
        smallest_q_regions=[dict(region=r.region, n_sessions=int(r.n_sessions), stouffer_z=float(r.stouffer_z),
                                 p_region=float(stats.norm.sf(r.stouffer_z)), q=float(r.q_recomputed),
                                 effect=float(r.effect)) for r in top.itertuples()],
        supported=bool((q < Q).any()),
        check_included_flag_matches=bool((reg.included == (reg.n_sessions >= MIN_SESSIONS)).all()),
        check_p_region_max_abs_diff=float(np.max(np.abs(p - inc.p_region.to_numpy()))),
        check_q_fdr_max_abs_diff=float(np.max(np.abs(q - inc.q_fdr.to_numpy()))),
    )


def h2(reg: pd.DataFrame) -> dict:
    inc = reg[reg.n_sessions >= MIN_SESSIONS]
    a = inc[inc.region.isin(GROUP_A)]
    b = inc[inc.region.isin(GROUP_B)]
    u = stats.mannwhitneyu(a.effect, b.effect, alternative="greater")
    return dict(
        test="one-sided Mann-Whitney U, effect(Group A) > effect(Group B), included regions only",
        U=float(u.statistic), p=float(u.pvalue), alpha=ALPHA_H2, supported=bool(u.pvalue < ALPHA_H2),
        n_A=int(len(a)), n_B=int(len(b)),
        median_A=float(a.effect.median()), median_B=float(b.effect.median()),
        # common-language effect size: P(random A region > random B region) = U / (n_A * n_B)
        prob_A_greater=float(u.statistic / (len(a) * len(b))),
        group_A_included={r.region: float(r.effect) for r in a.itertuples()},
        group_B_included={r.region: float(r.effect) for r in b.itertuples()},
        group_A_not_included=sorted(set(GROUP_A) - set(a.region)),
        group_B_not_included=sorted(set(GROUP_B) - set(b.region)),
        group_A_not_included_n_sessions={r: int(reg.loc[reg.region == r, "n_sessions"].iloc[0])
                                         if (reg.region == r).any() else 0
                                         for r in sorted(set(GROUP_A) - set(a.region))},
        group_B_not_included_n_sessions={r: int(reg.loc[reg.region == r, "n_sessions"].iloc[0])
                                         if (reg.region == r).any() else 0
                                         for r in sorted(set(GROUP_B) - set(b.region))},
    )


def main():
    a13 = "--a13" in sys.argv[1:]
    suf = "_A13" if a13 else ""
    reg = pd.read_csv(C.RESULTS / f"region_effects{suf}.csv")
    s7 = pd.read_csv(C.RESULTS / f"region_effects_S7_k4{suf}.csv")
    stored = json.loads((C.RESULTS / f"region_summary{suf}.json").read_text())
    s7_res = h1(s7)
    s7_res["any_region_q_below_0.05"] = s7_res.pop("supported")   # S7 does not test H1, so no "supported" key
    out = dict(
        source="results/region_effects.csv (IBL primary); S7 from results/region_effects_S7_k4.csv",
        prereg="preregistration/prereg.md §1, §7 (H1 confirmatory; H2 directional, exploratory)",
        H1=h1(reg),
        H2=h2(reg),
        S7_k4_next_to_H1=dict(s7_res, note="sensitivity analysis (prereg §3, §8); not a test of H1"),
        note_rounding=("check_* differences of ~1e-6 come from the 6-significant-digit rounding of "
                       "stouffer_z/p_region/q_fdr in the CSV, not from a different computation."),
    )
    if a13:
        reg0 = pd.read_csv(C.RESULTS / "region_effects.csv")
        s70 = h1(pd.read_csv(C.RESULTS / "region_effects_S7_k4.csv"))
        s70["any_region_q_below_0.05"] = s70.pop("supported")
        h2_0 = h2(reg0)
        out = dict(
            out,
            source=("results/region_effects_A13.csv (IBL primary, amendment A13 mid-p); S7 from "
                    "results/region_effects_S7_k4_A13.csv"),
            amendment="A13 (preregistration/amendments.md, 2026-12-15): mid-p session p-values; post-hoc "
                      "correction of the -inf veto, made after the registered results were seen. Primary for H1.",
            H1_registered_formula=h1(reg0),
            S7_k4_registered_formula=s70,
            H2_identical_to_registered=bool(np.isclose(out["H2"]["U"], h2_0["U"]) and
                                            np.isclose(out["H2"]["p"], h2_0["p"]) and
                                            out["H2"]["group_A_included"] == h2_0["group_A_included"] and
                                            out["H2"]["group_B_included"] == h2_0["group_B_included"]),
        )
    out["agrees_with_region_summary_json"] = bool(
        out["H1"]["supported"] == stored["H1_supported"]
        and out["H1"]["n_significant"] == stored["n_significant"]
        and np.isclose(out["H2"]["p"], stored["H2"]["p"]) and np.isclose(out["H2"]["U"], stored["H2"]["U"]))
    (C.RESULTS / f"h1_h2_summary{suf}.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({k: (v if k != "H1" and k != "S7_k4_next_to_H1" else
                          {x: v[x] for x in ("n_regions_tested", "n_significant", "significant_regions", "min_q",
                                             "supported", "any_region_q_below_0.05", "check_p_region_max_abs_diff",
                                             "check_q_fdr_max_abs_diff")
                           if x in v})
                      for k, v in out.items() if k not in ("source", "prereg", "note_rounding", "H1_registered_formula",
                                                         "S7_k4_registered_formula")}, indent=2))


if __name__ == "__main__":
    main()
