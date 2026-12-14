"""EXPLORATORY, POST-HOC checks on the committed region tables (written 2026-12-15, after all results were seen).

Nothing here is pre-registered and nothing here changes H1, H2 or H3. Everything runs in seconds on the
committed CSV/JSON files; no data are downloaded and no decoder is refitted.

E1  "-inf veto" audit. The session z in Stouffer's method is Phi^-1(1 - p_s). With the registered
    p_s = (1 + #null >= real) / (1 + n_null), a session whose real AUC is at or below every null AUC
    gets p_s = 1 and z = -inf, and then the whole region gets z = -inf (p_region = 1), whatever its other
    sessions show. This counts the affected regions in every analysis, and the number of p_s = 1 pairs
    expected by chance alone (sum over pairs of 1/(n_null + 1)).
E2  A different, exploratory region statistic that has no veto: one-sample t-test of the per-session
    effects (real AUC - median null AUC) > 0, from the committed effect / effect_sem / n_sessions columns,
    BH over the same regions. Not a substitute for the registered test: it ignores the null's spread.
E3  Resolution of the Steinmetz donor null: with n donors the smallest session p is 1/(n + 1). With 1 donor
    the best possible session z is Phi^-1(1/2) = 0. Gives the best-case region z for each Steinmetz region.
E4  Attenuation ceiling for H3: region effects are estimated with noise (effect_sem). Reliability =
    1 - mean(sem^2) / var(effect) over the shared regions; the largest correlation one can expect between
    two noisy measures whose true values correlate perfectly is sqrt(rel_IBL * rel_Steinmetz).
E5  Within-IBL stability: Spearman rho of region effects between the primary analysis and each
    sensitivity analysis (regions included in both). Same neurons, so this is a consistency check only.
E6  Sign of region effects: fraction of tested regions with effect > 0 (descriptive; regions share
    sessions and mice, so no p-value is given).
E7  H3-style correlation with other IBL label sets (S7 K=4, S1 block-aware, S3 + trial number/pupil)
    against Steinmetz ST_primary and ST_primary_pseudo, Beryl regions only (the pooled regions exist only
    for the IBL primary spec). Same permutation test as src/h3.py. Many comparisons, none planned.
E8  Approximate power of the H3 test: one-sided Spearman test at alpha 0.05 for true rho = 0.3 / 0.5 with
    the observed number of shared regions (Fisher-z approximation, var = 1.06 / (n - 3)).

Output: results/exploratory/posthoc_checks.json
Run:    python src/exploratory_posthoc.py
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
from h1_h2 import bh_qvalues  # noqa: E402

IBL = ["", "S7_k4", "S1_block_labels", "S3_trialnum_pupil", "S4_thr07", "S4_thr09", "S5_left", "S5_right",
       "S6_pseudo_null", "S9_right_me_licks", "S10_wheel_only", "A10_pooled"]
ST = ["ST_primary", "ST_S8", "ST_S2", "ST_primary_pseudo", "ST_S8_pseudo", "ST_S2_pseudo", "ST_S9", "ST_S3"]


def reg_table(a):
    return pd.read_csv(C.RESULTS / (f"region_effects_{a}.csv" if a else "region_effects.csv"))


def name(a):
    return a or "primary"


def e1_veto():
    out = {}
    for a in IBL + ST:
        r = reg_table(a)
        inc = r[r.included]
        veto = inc[np.isinf(inc.stouffer_z)]
        ses = pd.read_csv(C.RESULTS / "decode" / name(a) / "sessions.csv")
        ses = ses[(ses.status == "done") & (ses.n_donors > 0)]
        out[name(a)] = dict(
            n_tested=int(len(inc)), n_vetoed=int(len(veto)),
            vetoed_regions=veto.sort_values("n_sessions", ascending=False).region.tolist(),
            vetoed_median_sessions=float(veto.n_sessions.median()) if len(veto) else None,
            other_median_sessions=float(inc[~np.isinf(inc.stouffer_z)].n_sessions.median()),
            expected_p1_pairs_by_chance=round(float((ses.n_regions / (ses.n_donors + 1)).sum()), 1),
            note="n_regions counts all region x session pairs of a session; approximate")
    return out


def e2_ttest(a):
    r = reg_table(a)
    inc = r[r.included & (r.effect_sem > 0)].copy()
    t = inc.effect / inc.effect_sem
    p = stats.t.sf(t, inc.n_sessions - 1)
    q = bh_qvalues(p)
    inc["t"], inc["p_t"], inc["q_t"] = t, p, q
    top = inc.sort_values("p_t").head(8)
    return dict(n_regions=int(len(inc)), n_q_below_005=int((q < 0.05).sum()), min_q=float(q.min()),
                top=[dict(region=x.region, n_sessions=int(x.n_sessions), effect=float(x.effect), t=float(x.t),
                          p=float(x.p_t), q=float(x.q_t), registered_stouffer_z=(float(x.stouffer_z) if np.isfinite(x.stouffer_z)
                                                                 else "-inf (vetoed)"))
                     for x in top.itertuples()])


def e3_resolution():
    out = {}
    for a in ["ST_primary", "ST_S8", "ST_S2"]:
        ses = pd.read_csv(C.RESULTS / "decode" / a / "sessions.csv")
        done = ses[ses.status == "done"]
        n = done.n_donors.to_numpy()
        zmax = stats.norm.isf(1 / (n[n > 0] + 1))
        r = reg_table(a)
        inc = r[r.included]
        best_z_bound = np.sqrt(inc.n_sessions) * stats.norm.isf(1 / (n.max() + 1))
        out[a] = dict(
            sessions_qualifying=int(len(done)), sessions_no_donor=int((n == 0).sum()),
            sessions_one_donor=int((n == 1).sum()), donors_median=float(np.median(n)), donors_max=int(n.max()),
            best_session_z_median=float(np.median(zmax)),
            regions_tested=int(len(inc)),
            best_case_region_z_upper_bound_max=float(best_z_bound.max()),
            best_case_region_p_lower_bound_min=float(stats.norm.sf(best_z_bound.max())),
            note="upper bound assumes every session of a region had the largest donor count of the analysis "
                 "and the smallest possible p; real values can only be worse")
    return out


def reliability(effect, sem):
    v = np.var(effect, ddof=1)
    return float(1 - np.mean(sem ** 2) / v) if v > 0 else float("nan")


def e4_attenuation():
    ibl = pd.concat([reg_table("").assign(pooled=False),
                     reg_table("A10_pooled").assign(region=lambda d: "pool:" + d.region, pooled=True)])
    out = {}
    for a in ST:
        st = reg_table(a)
        m = ibl[ibl.included].merge(st[st.included], on="region", suffixes=("_ibl", "_st"))
        res = {}
        for k, d in [("all", m), ("beryl_only", m[~m.pooled])]:
            ri, rs = reliability(d.effect_ibl, d.effect_sem_ibl), reliability(d.effect_st, d.effect_sem_st)
            ceil = float(np.sqrt(ri * rs)) if ri > 0 and rs > 0 else 0.0
            res[k] = dict(n_shared=int(len(d)), reliability_ibl=ri, reliability_st=rs, max_expected_r=ceil)
        out[a] = res
    allr = {}
    for a in ["", "S7_k4", "ST_primary_pseudo"]:
        r = reg_table(a)
        inc = r[r.included & r.effect_sem.notna()]
        allr[name(a)] = dict(n_regions=int(len(inc)), reliability=reliability(inc.effect, inc.effect_sem),
                             sd_effect_between_regions=float(inc.effect.std()),
                             rms_sem=float(np.sqrt(np.mean(inc.effect_sem ** 2))))
    out["all_included_regions"] = allr
    out["note"] = ("reliability <= 0 means the spread of region effects is no larger than their sampling noise, "
                   "so the region ranking cannot be measured; the ceiling is then reported as 0")
    return out


def e5_stability():
    base = reg_table("")
    base = base[base.included]
    out = {}
    for a in IBL[1:-1]:
        r = reg_table(a)
        m = base.merge(r[r.included], on="region", suffixes=("_p", "_s"))
        out[a] = dict(n=int(len(m)), spearman_rho=float(stats.spearmanr(m.effect_p, m.effect_s).statistic))
    return out


def e6_sign():
    out = {}
    for a in IBL + ST:
        r = reg_table(a)
        inc = r[r.included]
        out[name(a)] = dict(n=int(len(inc)), frac_effect_positive=float((inc.effect > 0).mean()),
                            median_effect=float(inc.effect.median()))
    return out


def e7_alt_ibl_labels(n_perm=10_000):
    out = {}
    for ia in ["", "S7_k4", "S1_block_labels", "S3_trialnum_pupil"]:
        ibl = reg_table(ia)
        for sa in ["ST_primary", "ST_primary_pseudo"]:
            st = reg_table(sa)
            m = ibl[ibl.included].merge(st[st.included], on="region", suffixes=("_ibl", "_st"))
            a, b = m.effect_ibl.to_numpy(), m.effect_st.to_numpy()
            rho = stats.spearmanr(a, b).statistic
            rng = np.random.default_rng(C.RANDOM_SEED)
            perm = np.array([stats.spearmanr(a, rng.permutation(b)).statistic for _ in range(n_perm)])
            out[f"{name(ia)} vs {sa}"] = dict(n_shared=int(len(m)), rho=float(rho),
                                              p_perm_one_sided=float((1 + (perm >= rho).sum()) / (1 + n_perm)))
    return out


def e8_power():
    h3 = json.loads((C.RESULTS / "h3_summary.json").read_text())
    out = {}
    for k in ["all", "beryl_only"]:
        n = h3["ST_primary"][k]["n_shared"]
        out[f"ST_primary_{k}"] = {f"power_rho_{r}": float(stats.norm.sf(1.6449 - np.arctanh(r) * np.sqrt((n - 3) / 1.06)))
                                  for r in (0.3, 0.5)} | dict(n_shared=n)
    return out


def main():
    res = dict(
        label="EXPLORATORY, POST-HOC (2026-12-15). Not pre-registered; does not change H1/H2/H3.",
        E1_minus_inf_veto=e1_veto(),
        E2_region_ttest=dict(primary=e2_ttest(""), S7_k4=e2_ttest("S7_k4")),
        E3_steinmetz_donor_resolution=e3_resolution(),
        E4_h3_attenuation_ceiling=e4_attenuation(),
        E5_ibl_effect_stability_vs_primary=e5_stability(),
        E6_sign_of_effects=e6_sign(),
        E7_h3_with_other_ibl_labels=e7_alt_ibl_labels(),
        E8_h3_power=e8_power(),
    )
    out = C.RESULTS / "exploratory"
    out.mkdir(exist_ok=True)
    (out / "posthoc_checks.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(dict(
        veto={k: (v["n_vetoed"], v["n_tested"], v["expected_p1_pairs_by_chance"]) for k, v in res["E1_minus_inf_veto"].items()},
        ttest={k: (v["n_q_below_005"], round(v["min_q"], 3)) for k, v in res["E2_region_ttest"].items()},
        st_res=res["E3_steinmetz_donor_resolution"],
        atten_primary=res["E4_h3_attenuation_ceiling"]["ST_primary"],
        atten_all=res["E4_h3_attenuation_ceiling"]["all_included_regions"],
        stab={k: round(v["spearman_rho"], 2) for k, v in res["E5_ibl_effect_stability_vs_primary"].items()},
        e7={k: (v["n_shared"], round(v["rho"], 2), round(v["p_perm_one_sided"], 3)) for k, v in res["E7_h3_with_other_ibl_labels"].items()},
        e8=res["E8_h3_power"],
        sign={k: round(v["frac_effect_positive"], 2) for k, v in res["E6_sign_of_effects"].items()},
    ), indent=1))


if __name__ == "__main__":
    main()
