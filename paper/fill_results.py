"""Write paper/results_macros.tex from the committed result files.

Every result number in paper/main.tex is a LaTeX macro defined here, read directly from
results/ (no number is typed by hand). Standard library only, so it runs without the
project .venv:

    python3 paper/fill_results.py          # from the repository root (or from paper/)

Sources (see paper/numbers_provenance.md for the field-by-field list):
  results/glmhmm_summary.json, glmhmm_summary_k4.json, glmhmm_cv.csv,
  results/steinmetz_glmhmm_summary.json, steinmetz_glmhmm_cv.csv,
  results/region_effects*.csv, region_summary*.json, h1_h2_summary.json, h3_summary.json,
  results/decode/<analysis>/sessions.csv, results/exploratory/posthoc_checks.json.

Amendment A13 (post-hoc mid-p correction of the session p-value used in the Stouffer step).
When these files exist, A13 macros are filled from them; otherwise every A13 macro renders as
\\TBD{A13 pending} and the switch \\ifAthready is false:
  results/region_effects_A13.csv     (or region_effects_A13_primary.csv)   IBL primary, corrected
  results/region_summary_A13.json    (or region_summary_A13_primary.json)
  results/region_effects_A13_<analysis>.csv / region_summary_A13_<analysis>.json   other analyses
  results/h1_h2_summary_A13.json     (cross-checked against the CSV; a mismatch is reported)
A13 numbers are always derived from the region_effects CSV (included regions, q_fdr < 0.05),
the same rule that verify_results.py applies to the registered files.
"""
from __future__ import annotations

import csv
import glob
import json
import math
import os
import statistics
import sys
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.environ.get("FILL_RESULTS_DIR", os.path.join(ROOT, "results"))          # override for testing
OUT = os.environ.get("FILL_RESULTS_OUT", os.path.join(ROOT, "paper", "results_macros.tex"))
Q = 0.05
ND = statistics.NormalDist()
TBD_A13 = r"\TBD{A13 pending}"

IBL_SENS = [  # (file tag, label in Table 2)
    ("primary", "Primary ($K = 3$)"),
    ("S1_block_labels", "S1 block-aware labels"),
    ("S3_trialnum_pupil", "S3 + trial number, pupil"),
    ("S4_thr07", "S4 threshold 0.7"),
    ("S4_thr09", "S4 threshold 0.9"),
    ("S5_left", "S5 50/50 + left blocks"),
    ("S5_right", "S5 50/50 + right blocks"),
    ("S6_pseudo_null", "S6 pseudo-session null"),
    ("S7_k4", "S7 $K = 4$ labels"),
    ("S9_right_me_licks", "S9 + right-camera ME, licks"),
    ("S10_wheel_only", "S10 wheel only"),
]
ST_ROWS = [  # (file tag, analysis label, null label, decode dir for donor counts or None)
    ("ST_primary", "Primary", "donor", "ST_primary"),
    ("ST_primary_pseudo", "Primary", "simulated (A12)", None),
    ("ST_S8", "S8", "donor", "ST_S8"),
    ("ST_S8_pseudo", "S8", "simulated (A12)", None),
    ("ST_S2", "S2", "donor", "ST_S2"),
    ("ST_S2_pseudo", "S2", "simulated (A12)", None),
    ("ST_S9", "S9 (+ licks)", "donor", None),
    ("ST_S3", "S3 (+ trial number, pupil)", "donor", None),
]
H3_ROWS = [  # (key in h3_summary.json, label, status)
    ("ST_primary", r"\textbf{Primary (donor null)}", "confirmatory"),
    ("ST_S8", "S8 (donor)", "pre-registered variant"),
    ("ST_S2", "S2 (donor)", "pre-registered variant"),
    ("ST_primary_pseudo", "Primary (simulated null)", "additional (A12)"),
    ("ST_S8_pseudo", "S8 (simulated)", "additional (A12)"),
    ("ST_S2_pseudo", "S2 (simulated)", "additional (A12)"),
    ("ST_S9", "S9 (donor)", "additional"),
    ("ST_S3", "S3 (donor)", "additional"),
]

M: dict[str, str] = {}
WARN: list[str] = []


# ------------------------------------------------------------------ helpers
def put(name: str, value) -> None:
    assert name.isalpha(), name
    assert name not in M, f"duplicate macro {name}"
    M[name] = str(value)


def f(x: float, d: int = 3) -> str:
    """Fixed decimals, with a true minus sign in math mode for negatives."""
    if x == -math.inf:
        return r"\ensuremath{-\infty}"
    s = f"{x:.{d}f}"
    return f"\\ensuremath{{{s}}}" if s.startswith("-") else s


def pct(x: float, d: int = 1) -> str:
    return f"{100 * x:.{d}f}"


def thousands(n: int) -> str:
    return f"{n:,}".replace(",", "{,}")


def num(x: str) -> float:
    if x in ("", None):
        return float("nan")
    if x.strip() in ("-inf", "-Infinity"):
        return -math.inf
    return float(x)


def tex(s: str) -> str:
    return s.replace("_", r"\_").replace("&", r"\&").replace("%", r"\%")


def read_csv(path):
    with open(path) as fh:
        return list(csv.DictReader(fh))


def load_json(name):
    with open(os.path.join(R, name)) as fh:
        return json.load(fh)


def effects(tag: str | None = None, path: str | None = None):
    path = path or os.path.join(R, "region_effects.csv" if tag == "primary" else f"region_effects_{tag}.csv")
    rows = read_csv(path)
    out = []
    for r in rows:
        out.append({
            "region": r["region"],
            "n": int(float(r["n_sessions"])),
            "mice": int(float(r["n_mice"])) if r.get("n_mice") else None,
            "z": num(r["stouffer_z"]),
            "effect": num(r["effect"]),
            "sem": num(r["effect_sem"]),
            "auc": num(r["mean_auc"]),
            "null": num(r["mean_null_median"]),
            "cov": num(r["mean_cov_only_auc"]),
            "included": r["included"].strip() == "True",
            "p": num(r["p_region"]),
            "q": num(r["q_fdr"]),
        })
    return out


def included(rows):
    return [r for r in rows if r["included"]]


def sig(rows):
    return sorted([r for r in included(rows) if r["q"] < Q], key=lambda r: r["q"])


def summary(tag: str):
    return load_json("region_summary.json" if tag == "primary" else f"region_summary_{tag}.json")


def sessions(tag: str):
    rows = [r for r in read_csv(os.path.join(R, "decode", tag, "sessions.csv")) if r["status"] == "done"]
    return rows


def region_list(rows) -> str:
    return ", ".join(tex(r["region"]) for r in rows) if rows else "none"


def min_q(rows):
    inc = included(rows)
    m = min(r["q"] for r in inc)
    return m, [r for r in inc if r["q"] == m]


def mwu_normal_p_greater(u: float, n: int, m: int) -> float:
    """scipy-style asymptotic one-sided p (continuity-corrected, no ties)."""
    mu = n * m / 2
    sd = math.sqrt(n * m * (n + m + 1) / 12)
    return 1 - ND.cdf((u - mu - 0.5) / sd)


WORDS = {"0": "Zero", "1": "One", "2": "Two", "3": "Three", "4": "Four", "5": "Five",
         "6": "Six", "7": "Seven", "8": "Eight", "9": "Nine"}


def letters(tag: str) -> str:
    """Analysis tag -> letters-only macro fragment, e.g. 'S4_thr07' -> 'SFourthrZeroSeven'."""
    return "".join(WORDS.get(c, c) for c in tag if c.isalnum())


# ------------------------------------------------------------------ behaviour (GLM-HMM)
g = load_json("glmhmm_summary.json")
put("IBLsessions", g["n_sessions"])
put("IBLmice", g["n_mice"])
put("IBLtrials", thousands(g["n_trials"]))
W = g["global_W"]
put("WengStim", f(W["engaged"]["stimulus"], 2))
put("WblStim", f(W["biased_left"]["stimulus"], 2))
put("WbrStim", f(W["biased_right"]["stimulus"], 2))
put("WblBias", f(W["biased_left"]["bias"], 2))
put("WbrBias", r"\ensuremath{+" + f"{W['biased_right']['bias']:.2f}" + "}")
d = g["expected_dwell_trials"]
put("DwellEng", f"{d[0]:.1f}")
put("DwellBl", f"{d[1]:.1f}")
put("DwellBr", f"{d[2]:.1f}")
lf = g["label_fractions"]
put("LabEng", pct(lf["engaged"]))
put("LabDis", pct(lf["disengaged"]))
put("LabUnl", pct(lf["unlabelled"]))
put("IBLsessPassBehav", g["sessions_meeting_inclusion_rule"])


def cv_mean(name, k):
    rows = [r for r in read_csv(os.path.join(R, name)) if int(r["K"]) == k]
    return statistics.mean(float(r["bits_per_trial_vs_K1"]) for r in rows)


put("CVthree", f(cv_mean("glmhmm_cv.csv", 3)))
put("CVfour", f(cv_mean("glmhmm_cv.csv", 4)))

k4 = load_json("glmhmm_summary_k4.json")
put("Kappa", f(k4["cohen_kappa_k3_vs_k4_on_trials_labelled_in_both"], 2))
ct = k4["label_crosstab_k3_rows_vs_k4_cols"]["disengaged"]
put("DisToEngAll", f"{100 * ct['engaged'] / sum(ct.values()):.0f}")
put("DisToEngLab", f"{100 * ct['engaged'] / (ct['engaged'] + ct['disengaged']):.0f}")

st = load_json("steinmetz_glmhmm_summary.json")
put("STsessions", st["n_sessions"])
put("STmice", st["n_mice"])
put("STtrials", thousands(st["n_trials"]))
acc = st["accuracy_by_state"]
put("STaccZero", f"{100 * acc['0']:.0f}")
put("STaccOne", f"{100 * acc['1']:.0f}")
put("STaccTwo", f"{100 * acc['2']:.0f}")
put("STnogoTwo", f"{100 * st['nogo_rate_by_state']['2']:.0f}")
put("STexclDis", pct(st["disengaged_fraction_by_included_flag"]["false"]))

# ------------------------------------------------------------------ H1 (IBL primary, registered formula)
prim = effects("primary")
ps = summary("primary")
inc = included(prim)
ses = sessions("primary")
allses = read_csv(os.path.join(R, "decode", "primary", "sessions.csv"))
reasons = Counter(r["reason"] for r in allses if r["status"] != "done")
put("PrimDone", len(ses))
put("PrimDoneMice", len({r["subject"] for r in ses}))
put("PrimSkipped", sum(reasons.values()))
put("PrimSkipTwenty", sum(v for k, v in reasons.items() if k.startswith("fewer than 20")))
put("PrimSkipCam", sum(v for k, v in reasons.items() if "whisker_me_left" in k))
put("PrimSkipUnits", sum(v for k, v in reasons.items() if "good units" in k))
assert int(M["PrimSkipTwenty"]) + int(M["PrimSkipCam"]) + int(M["PrimSkipUnits"]) == int(M["PrimSkipped"])
put("PrimNoDonor", sum(1 for r in ses if float(r["n_donors"]) == 0))
put("PrimSessions", ps["n_sessions"])
put("PrimPairs", thousands(ps["n_pairs"]))
put("PrimRegions", ps["n_regions_included"])
put("PrimRegionsAny", ps["n_regions_any"])
put("PrimNsig", ps["n_significant"])
assert ps["n_significant"] == len(sig(prim))
mq, mq_rows = min_q(prim)
put("PrimMinQ", f(mq))
put("PrimMinQtwo", f(mq, 2))
byreg = {r["region"]: r for r in prim}
for reg, key in [("RSPd", "RSPd"), ("MS", "MS")]:
    r = byreg[reg]
    put(f"Prim{key}n", r["n"])
    put(f"Prim{key}z", f(r["z"], 2))
    put(f"Prim{key}eff", f(r["effect"]))
    put(f"Prim{key}q", f(r["q"]))
put("PrimUncorr", sum(1 for r in inc if r["p"] < 0.05))
put("PrimPositive", sum(1 for r in inc if r["effect"] > 0))
put("PrimMeanAUC", f(ps["mean_pair_auc"]))
put("PrimMeanAUCtwo", f(ps["mean_pair_auc"], 2))
put("PrimMeanNull", f(ps["mean_pair_null_median"]))
put("PrimMeanNulltwo", f(ps["mean_pair_null_median"], 2))
put("PrimMeanEff", f(ps["mean_pair_effect"]))
cov_med = statistics.median(r["cov"] for r in inc)
put("PrimCovAUC", f(cov_med))
put("PrimCovAUCtwo", f(cov_med, 2))
md = byreg["MD"]
put("PrimMDq", f(md["q"]))
put("PrimMDeff", f(md["effect"]))

h12 = load_json("h1_h2_summary.json")
if h12["H1"]["n_significant"] != ps["n_significant"] or abs(h12["H1"]["min_q"] - mq) > 1e-5:
    WARN.append("h1_h2_summary.json disagrees with region_effects.csv / region_summary.json")

# ------------------------------------------------------------------ S7 next to H1
s7 = effects("S7_k4")
s7s = summary("S7_k4")
s7ses = [r for r in sessions("S7_k4") if float(r["n_donors"]) > 0]
put("SevenSessions", s7s["n_sessions"])
assert s7s["n_sessions"] == len(s7ses)
put("SevenMice", len({r["subject"] for r in s7ses}))
put("SevenRegions", s7s["n_regions_included"])
put("SevenNsig", s7s["n_significant"])
put("SevenSigList", region_list(sig(s7)))
mdk = {r["region"]: r for r in s7}["MD"]
put("SevenMDn", mdk["n"])
put("SevenMDmice", mdk["mice"])
put("SevenMDz", f(mdk["z"], 2))
put("SevenMDq", f(mdk["q"]))
put("SevenMDeff", f(mdk["effect"]))
put("SevenMDsem", f(mdk["sem"]))
put("SevenMDauc", f(mdk["auc"]))
put("SevenMDnull", f(mdk["null"]))
put("SevenSessPassBehav", k4["sessions_meeting_inclusion_rule_k4"])

# Table 1: top 8 primary regions by region p, plus MD; with S7 values
s7by = {r["region"]: r for r in s7}
top = sorted(inc, key=lambda r: (r["p"], -r["z"]))[:8]
if "MD" not in [r["region"] for r in top]:
    top.append(md)
t1 = []
for r in top:
    k = s7by.get(r["region"])
    if k and k["included"]:
        qk = f(k["q"])
        if k["q"] < Q:
            qk = r"\textbf{" + qk + "}"
        s7cells = f"{k['n']} & {qk} & {f(k['effect'])}"
    else:
        s7cells = "-- & -- & --"
    t1.append(f"{tex(r['region'])} & {r['n']} & {f(r['z'], 2)} & {f(r['q'])} & {f(r['effect'])} & {s7cells} \\\\")
put("TableOneRows", "\n".join(t1))

# ------------------------------------------------------------------ z = -inf veto (registered formula)
ninf = [r for r in inc if r["z"] == -math.inf]
put("VetoN", len(ninf))
veto_pairs = sum(r["n"] for r in ninf)
put("VetoPairs", veto_pairs)
put("PrimIncPairs", thousands(sum(r["n"] for r in inc)))
big = sorted(ninf, key=lambda r: -r["n"])[:6]
put("VetoLargest", ", ".join(f"{tex(r['region'])} ({r['n']})" for r in big))
put("VetoLargestFirst", f"{tex(big[0]['region'])} ({big[0]['n']} sessions)")
veto_counts = []
for tag, _ in IBL_SENS:
    veto_counts.append(sum(1 for r in included(effects(tag)) if r["z"] == -math.inf))
put("VetoMinRuns", min(veto_counts))
put("VetoMaxRuns", max(veto_counts))
stp = effects("ST_primary")
put("VetoST", sum(1 for r in included(stp) if r["z"] == -math.inf))
put("VetoSTof", len(included(stp)))
ph = load_json(os.path.join("exploratory", "posthoc_checks.json"))
e1 = ph["E1_minus_inf_veto"]["primary"]
assert e1["n_vetoed"] == len(ninf)
put("VetoMedSess", f"{e1['vetoed_median_sessions']:g}")
put("OtherMedSess", f"{e1['other_median_sessions']:g}")

# ------------------------------------------------------------------ sensitivity analyses (Table 2)
t2 = []
sig_runs = []
rspd_sig_eff = []
for tag, label in IBL_SENS:
    e, s = effects(tag), summary(tag)
    sg = sig(e)
    assert len(sg) == s["n_significant"], tag
    m, _ = min_q(e)
    h2 = s["H2"]
    t2.append(f"{label} & {s['n_sessions']} & {s['n_regions_included']} & {region_list(sg)} & "
              f"{f(m)} & {h2['U']:.0f}, {f(h2['p'])} \\\\")
    if tag != "primary" and sg:
        sig_runs.append(tag)
    rs = {r["region"]: r for r in e}.get("RSPd")
    if tag != "primary" and rs and rs["included"] and rs["q"] < Q:
        rspd_sig_eff.append(rs["effect"])
put("TableTwoRows", "\n".join(t2))
put("SensRunsWithSig", len(sig_runs))
put("SensRuns", len(IBL_SENS) - 1)
put("RSPdSigRuns", len(rspd_sig_eff))
put("RSPdEffMin", f(min(rspd_sig_eff), 2))
put("RSPdEffMax", f(max(rspd_sig_eff), 2))
put("RSPdSFiverightQ", f({r["region"]: r for r in effects("S5_right")}["RSPd"]["q"], 2))
s5l = {r["region"] for r in sig(effects("S5_left"))}
s5r = {r["region"] for r in sig(effects("S5_right"))}
put("SFiveSurvivors", region_list([{"region": x} for x in sorted(s5l & s5r)]))
a10 = {r["region"]: r for r in effects("A10_pooled")}
put("AtenMBq", f(a10["MB"]["q"]))
put("AtenSig", region_list(sig(effects("A10_pooled"))))
s3 = summary("S3_trialnum_pupil")
put("SThreeMeanEff", f(s3["mean_pair_effect"]))
put("SThreeCovAUC", f(statistics.median(r["cov"] for r in included(effects("S3_trialnum_pupil")))))

# ------------------------------------------------------------------ H2
H2 = ps["H2"]
put("HtwoU", f"{H2['U']:.0f}")
put("HtwoP", f(H2["p"]))
put("HtwoPtwo", f(H2["p"], 2))
put("HtwoNA", H2["n_A"])
put("HtwoNB", H2["n_B"])
put("HtwoMedA", f(H2["median_A"]))
put("HtwoMedB", f(H2["median_B"]))
put("HtwoPnormal", f(mwu_normal_p_greater(H2["U"], H2["n_A"], H2["n_B"])))
s5ls = summary("S5_left")["H2"]
put("HtwoSFiveLeftP", f(s5ls["p"]))
put("HtwoSFiveLeftNB", s5ls["n_B"])
others = [summary(t)["H2"]["p"] for t, _ in IBL_SENS if t not in ("S5_left",)]
put("HtwoOthersMinP", f(min(others)))
s7h2 = s7s["H2"]
put("HtwoSevenMedA", f(s7h2["median_A"]))
put("HtwoSevenMedB", f(s7h2["median_B"]))
put("HtwoGroupAincluded", ", ".join(tex(x) for x in sorted(h12["H2"]["group_A_included"])))
put("HtwoGroupBincluded", ", ".join(tex(x) for x in sorted(h12["H2"]["group_B_included"])))

# ------------------------------------------------------------------ Steinmetz (Table 3)
stall = read_csv(os.path.join(R, "decode", "ST_primary", "sessions.csv"))
stdone = [r for r in stall if r["status"] == "done"]
put("STprimQual", len(stdone))
put("STprimQualMice", len({r["subject"] for r in stdone}))
put("STprimNoDonor", sum(1 for r in stdone if float(r["n_donors"]) == 0))
sps = summary("ST_primary")
put("STprimSessions", sps["n_sessions"])
put("STprimPairs", sps["n_pairs"])
put("STprimRegions", sps["n_regions_included"])
donor_med = {}
for tag in ("ST_primary", "ST_S8", "ST_S2"):
    donor_med[tag] = statistics.median(float(r["n_donors"]) for r in sessions(tag))
put("STprimDonorMed", f"{donor_med['ST_primary']:g}")
s2done = sessions("ST_S2")
put("STStwoQual", len(s2done))
put("STStwoNoDonor", sum(1 for r in s2done if float(r["n_donors"]) == 0))
t3 = []
for tag, label, null, ddir in ST_ROWS:
    s = summary(tag)
    e = effects(tag)
    assert len(sig(e)) == s["n_significant"], tag
    nl = null + (f" (median {donor_med[ddir]:g} donor{'' if donor_med[ddir] == 1 else 's'})" if ddir else "")
    t3.append(f"{label} & {nl} & {s['n_sessions']} & {s['n_regions_included']} & {s['n_significant']} & "
              f"{f(s['mean_pair_effect'])} \\\\")
    L = letters(tag)
    put(f"{L}Sessions", s["n_sessions"])
    put(f"{L}Regions", s["n_regions_included"])
    put(f"{L}Nsig", s["n_significant"])
    put(f"{L}MeanEff", f(s["mean_pair_effect"]))
put("TableThreeRows", "\n".join(t3))
m8, m8r = min_q(effects("ST_S8"))
put("STSeightMinQ", f(m8))
put("STSeightMinQRegion", region_list(m8r))
pp = {r["region"]: r for r in effects("ST_primary_pseudo")}
put("STpseudoTHeff", f(pp["pool:TH"]["effect"]))
put("STpseudoMBeff", f(pp["pool:MB"]["effect"]))
put("STSthreeCovAUC", f(statistics.median(r["cov"] for r in included(effects("ST_S3")))))
put("STSthreeCovAUCtwo", f(statistics.median(r["cov"] for r in included(effects("ST_S3"))), 2))

# ------------------------------------------------------------------ H3 (Table 4)
h3 = load_json("h3_summary.json")
t4 = []
rhos, pvals, ns = [], [], []
for key, label, status in H3_ROWS:
    a, b = h3[key]["all"], h3[key]["beryl_only"]
    t4.append(f"{label} & {status} & {a['n_shared']} & {f(a['rho'])} & {f(a['p_perm_one_sided'])} & "
              f"{b['n_shared']} & {f(b['rho'])} & {f(b['p_perm_one_sided'])} \\\\")
    for x in (a, b):
        rhos.append(x["rho"]); pvals.append(x["p_perm_one_sided"]); ns.append(x["n_shared"])
        if x.get("underpowered"):
            WARN.append(f"H3 {key} flagged underpowered")
put("TableFourRows", "\n".join(t4))
c = h3["ST_primary"]
put("HthreeN", c["all"]["n_shared"])
put("HthreeNberyl", c["beryl_only"]["n_shared"])
put("HthreeNpool", c["all"]["n_shared"] - c["beryl_only"]["n_shared"])
put("HthreeRho", f(c["all"]["rho"]))
put("HthreeRhotwo", f(c["all"]["rho"], 2))
put("HthreeP", f(c["all"]["p_perm_one_sided"]))
put("HthreePtwo", f(c["all"]["p_perm_one_sided"], 2))
put("HthreeRhoBeryl", f(c["beryl_only"]["rho"]))
put("HthreeRhoBeryltwo", f(c["beryl_only"]["rho"], 2))
put("HthreePBeryl", f(c["beryl_only"]["p_perm_one_sided"]))
put("HthreePBeryltwo", f(c["beryl_only"]["p_perm_one_sided"], 2))
put("HthreeNtests", len(rhos))
put("HthreeRhoMin", f(min(rhos), 2))
put("HthreeRhoMax", r"\ensuremath{+" + f"{max(rhos):.2f}" + "}" if max(rhos) > 0 else f(max(rhos), 2))
put("HthreePMin", f(min(pvals), 2))
put("HthreeNMin", min(ns))
put("KthreeKfourRho", f(ph["E5_ibl_effect_stability_vs_primary"]["S7_k4"]["spearman_rho"], 2))
put("KthreeKfourN", ph["E5_ibl_effect_stability_vs_primary"]["S7_k4"]["n"])

# ------------------------------------------------------------------ A13 (post-hoc mid-p correction)
A13_NAMES = ["AthReady", "AthNtested", "AthNsig", "AthSigList", "AthMinQ", "AthMinQRegion", "AthNvetoed",
             "AthHoneSentence", "AthSevenNsig", "AthSevenSigList", "AthSevenMinQ", "AthSigDetail",
             "AthTableRows", "AthMaxSigQ", "AthCalFwer", "AthCalRep", "AthAltMinQlo", "AthAltMinQhi", "AthRSPdRuns",
             "AthSTSEightNsig", "AthSTSEightSigList", "AthSTSEightMinQ", "AthSensRunsWithSig"]


def first_existing(*names):
    for n in names:
        p = os.path.join(R, n)
        if os.path.exists(p):
            return p
    return None


a13_eff = first_existing("region_effects_A13.csv", "region_effects_A13_primary.csv")
a13_sum = first_existing("region_summary_A13.json", "region_summary_A13_primary.json")
a13_h12 = first_existing("h1_h2_summary_A13.json")
a13_ready = bool(a13_eff and a13_sum and a13_h12)
if a13_ready:
    e = effects(path=a13_eff)
    s = json.load(open(a13_sum))
    inc13 = included(e)
    sg = sig(e)
    m, mr = min_q(e)
    h = json.load(open(a13_h12))
    if h.get("H1", {}).get("n_significant", len(sg)) != len(sg):
        WARN.append("h1_h2_summary_A13.json n_significant disagrees with region_effects_A13 CSV")
    if s.get("n_significant", len(sg)) != len(sg):
        WARN.append("region_summary_A13 n_significant disagrees with region_effects_A13 CSV")
    put("AthNtested", len(inc13))
    put("AthNsig", len(sg))
    put("AthSigList", region_list(sg))
    put("AthMinQ", f(m))
    put("AthMinQRegion", region_list(mr))
    put("AthNvetoed", sum(1 for r in inc13 if r["z"] == -math.inf))
    if sg:
        put("AthHoneSentence",
            f"{len(sg)} of {len(inc13)} regions passed false-discovery-rate correction "
            f"({region_list(sg)}; smallest $q = {m:.3f}$)")
        put("AthSigDetail", "; ".join(
            f"{tex(r['region'])}: {r['n']} sessions, $z = {r['z']:.2f}$, $q = {r['q']:.4f}$, "
            f"effect ${r['effect']:+.3f}$" for r in sg))
    else:
        put("AthHoneSentence",
            f"no region passed false-discovery-rate correction (smallest $q = {m:.3f}$, {region_list(mr)})")
        put("AthSigDetail", "none")
    s7p = first_existing("region_effects_S7_k4_A13.csv", "region_effects_A13_S7_k4.csv")
    if s7p:
        e7 = effects(path=s7p)
        put("AthSevenNsig", len(sig(e7)))
        put("AthSevenSigList", region_list(sig(e7)))
        put("AthSevenMinQ", f(min_q(e7)[0]))
    else:
        for n in ("AthSevenNsig", "AthSevenSigList", "AthSevenMinQ"):
            put(n, TBD_A13)
    put("AthMaxSigQ", f(max(r["q"] for r in sg), 4) if sg else "--")
    cal = load_json(os.path.join("exploratory", "a13_calibration.json"))["primary"]
    assert cal["conventions"]["a13_midp"]["n_significant"] == len(sg)
    alt = [v for k, v in cal["conventions"].items() if k != "a13_midp"]
    assert len(alt) == 3 and all(v["n_significant"] == 0 for v in alt), "text says: none under the 3 alternatives"
    put("AthCalFwer", pct(cal["null_simulation"]["prob_any_q_below_05"]))
    put("AthCalRep", thousands(cal["null_simulation"]["n_rep"]))
    put("AthAltMinQlo", f(min(v["min_q"] for v in alt)))
    put("AthAltMinQhi", f(max(v["min_q"] for v in alt)))
    sens13 = {t: effects(path=os.path.join(R, f"region_effects_{t}_A13.csv")) for t, _ in IBL_SENS if t != "primary"}
    put("AthRSPdRuns", sum(1 for e_ in sens13.values() if "RSPd" in [r["region"] for r in sig(e_)]))
    put("AthSensRunsWithSig", sum(1 for e_ in sens13.values() if sig(e_)))
    s8 = effects(path=os.path.join(R, "region_effects_ST_S8_A13.csv"))
    put("AthSTSEightNsig", len(sig(s8)))
    put("AthSTSEightSigList", region_list(sig(s8)))
    put("AthSTSEightMinQ", f(min_q(s8)[0]))
    rows13 = []
    labels = dict(IBL_SENS)
    labels["A10_pooled"] = "A10 pooled labels (IBL)"
    labels.update({t: f"Steinmetz {lab}, {nul}" for t, lab, nul, _ in ST_ROWS})
    # src/aggregate.py --p-method a13_midp writes region_effects_<analysis>_A13.csv;
    # the older guess region_effects_A13_<analysis>.csv is still accepted.
    tags = [("primary", a13_eff)]
    for p in sorted(glob.glob(os.path.join(R, "region_effects_*_A13.csv"))):
        tags.append((os.path.basename(p)[len("region_effects_"):-len("_A13.csv")], p))
    for p in sorted(glob.glob(os.path.join(R, "region_effects_A13_*.csv"))):
        if not p.endswith("_primary.csv"):
            tags.append((os.path.basename(p)[len("region_effects_A13_"):-4], p))
    order = [t for t, _ in IBL_SENS] + ["A10_pooled"] + [t for t, *_ in ST_ROWS]
    tags.sort(key=lambda t: order.index(t[0]))
    for tag, p in tags:
        ee = effects(path=p)
        sg13 = sig(ee)
        reg = sig(effects(tag)) if os.path.exists(os.path.join(R, f"region_effects_{tag}.csv")) or tag == "primary" else None
        def cell(rows):  # the simulated-null lists are long and not interpreted: counts only
            return f"{len(rows)} regions" if tag.endswith("_pseudo") else region_list(rows)
        mq = min_q(ee)[0]
        rows13.append(f"{labels.get(tag, tex(tag))} & {len(included(ee))} & {cell(sg13)} & "
                      f"{'$<$0.001' if mq < 0.001 else f(mq)} & {cell(reg) if reg is not None else '--'} \\\\")
    put("AthTableRows", "\n".join(rows13))
    put("AthReady", "true")
else:
    for n in A13_NAMES:
        if n == "AthReady":
            put(n, "false")
        elif n == "AthTableRows":
            put(n, r"\multicolumn{5}{l}{" + TBD_A13 + r"} \\")
        else:
            put(n, TBD_A13)

# ------------------------------------------------------------------ write
lines = [
    "% Generated by paper/fill_results.py from results/ -- do not edit by hand.",
    f"% A13 files present: {a13_ready}",
    r"\newif\ifAthready",
    r"\Athreadytrue" if a13_ready else r"\Athreadyfalse",
]
for k, v in M.items():
    if k == "AthReady":
        continue
    lines.append(f"\\newcommand{{\\R{k}}}{{{v}}}")
with open(OUT, "w") as fh:
    fh.write("\n".join(lines) + "\n")
print(f"wrote {OUT}: {len(M) - 1} macros; A13 files present: {a13_ready}")


# ------------------------------------------------------------------ plain-text abstract for the bioRxiv form
def plain_abstract() -> str:
    """The abstract of main.tex with every macro filled in and the LaTeX removed."""
    import re
    tex_src = open(os.path.join(os.path.dirname(OUT), "main.tex")).read()
    a = tex_src.split(r"\begin{abstract}")[1].split(r"\medskip")[0]
    a = re.sub(r"(?m)%.*$", "", a)
    a = re.sub(r"\\ifAthready(.*?)\\else(.*?)\\fi", lambda m: m.group(1) if a13_ready else m.group(2), a, flags=re.S)
    for k in sorted(M, key=len, reverse=True):
        a = re.sub(r"\\R" + k + r"(\{\})?(?![A-Za-z])", lambda m: M[k], a)
    rep = [(r"\TBD{A13 pending}", "[TBD: A13 pending]"), (r"\noindent", ""), ("{,}", ","), ("--", "–"),
           ("``", "“"), ("''", "”"), ("~", " "), (r"\geq", "≥"), (r"\rho", "ρ"),
           (r"\infty", "∞"), ("$", ""), (r"\ ", " ")]
    for x, y in rep:
        a = a.replace(x, y)
    a = re.sub(r"\\ensuremath\{([^{}]*)\}", r"\1", a)
    a = re.sub(r"\\[a-zA-Z]+\{([^{}]*)\}", r"\1", a)
    a = a.replace("-0.", "−0.").replace("-1.", "−1.")
    a = re.sub(r"\s+", " ", a).strip()
    assert "\\" not in a, a
    return a


with open(os.path.join(os.path.dirname(OUT), "biorxiv_abstract.txt"), "w") as fh:
    fh.write(plain_abstract() + "\n")
print("wrote", os.path.join(os.path.dirname(OUT), "biorxiv_abstract.txt"))
for w in WARN:
    print("WARNING:", w, file=sys.stderr)
