"""Repeat the whole-study simulation at ZERO effect (SIMULATED neural data only).

scripts/study_power.py gives one realisation of the global null. This script repeats it with
new simulated activity and newly drawn donors, to measure the false-positive rate of the
registered test at unit level, region level (Fisher) and study level (Benjamini-Hochberg).

    python -m scripts.study_null_reps run [n_workers] [n_rep]
    python -m scripts.study_null_reps summarise
    python -m scripts.study_null_reps mixed
"""
import sys
import zlib
from multiprocessing import Pool

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
from src import config as C            # noqa: E402
from src import covariates as CV       # noqa: E402
from src import decode as D            # noqa: E402
from scripts.power_sim import simulate_region   # noqa: E402
from scripts.study_power import _G, _load, MAX_UNITS, region_p   # noqa: E402

OUT = C.RESULTS / "power" / "study_null_reps"


def one(args):
    eid, rep = args
    out = OUT / f"{eid}_{rep}.csv"
    if out.exists():
        return out.name
    _load()
    g = _G["by"][eid]
    lab = g["engaged_smooth"].to_numpy()
    z_true = (g["p_engaged_smooth"].to_numpy() > 0.5).astype(float)
    T = len(lab)
    rng = np.random.default_rng(C.SEED + 5003 + 101 * rep + zlib.crc32(eid.encode()))
    motion = rng.normal(0, 1, T) + 0.8 * (1 - z_true)
    trials = pd.DataFrame({"rewardVolume": np.where(rng.random(T) < 0.8, 1.5, 0.0),
                           "probabilityLeft": g["probabilityLeft"].to_numpy()})
    cov = CV.assemble(trials, g["prior"].to_numpy(), np.abs(rng.normal(0, 0.05, T)), motion)
    Cv = cov[CV.PRIMARY].to_numpy()
    _, nulls = D.session_permutation_donors(T, _G["labels"], _G["subject"][eid], _G["subject"],
                                            C.N_NULL, rng)
    rows = []
    for _, u in _G["units"][_G["units"]["eid"] == eid].iterrows():
        Y = simulate_region(rng, z_true, 0.0, n_units=int(min(u["n"], MAX_UNITS)))
        r = D.decode_with_null(Y, lab, Cv, nulls, "B")
        nn = r.null[np.isfinite(r.null)]
        rows.append({"eid": eid, "rep": rep, "subject": _G["subject"][eid], "region": u["beryl"],
                     "n_units": int(u["n"]), "auc": r.auc, "effect": r.effect, "p": r.p,
                     "null_mean": nn.mean(), "null_sd": nn.std(ddof=1), "n_null_valid": len(nn),
                     "n_dis": int((lab == 0).sum()), "n_eng": int((lab == 1).sum()), "T": T})
    pd.DataFrame(rows).to_csv(out, index=False)
    return out.name


def run(n_workers, n_rep):
    OUT.mkdir(parents=True, exist_ok=True)
    _load()
    todo = [(e, r) for r in range(n_rep) for e in sorted(_G["units"]["eid"].unique())
            if not (OUT / f"{e}_{r}.csv").exists()]
    print(f"{len(todo)} jobs", flush=True)
    with Pool(n_workers) as pool:
        for i, n in enumerate(pool.imap_unordered(one, todo, chunksize=1)):
            print(f"[{i + 1}/{len(todo)}] {n}", flush=True)


def summarise():
    from scipy import stats
    df = pd.concat([pd.read_csv(f) for f in sorted(OUT.glob("*.csv"))], ignore_index=True)
    first = pd.concat([pd.read_csv(f) for f in sorted((C.RESULTS / "power" / "study_classwise").glob("*.csv"))])
    first = first[first["gain"] == 0].assign(rep=-1)          # the realisation from study_power.py
    df = pd.concat([first, df], ignore_index=True)
    done = [r for r, g in df.groupby("rep") if g["eid"].nunique() == first["eid"].nunique()]
    df = df[df["rep"].isin(done)]
    lines = [f"{len(done)} complete realisations of the study at zero effect (rep -1 = study_power.py), {len(df)} unit decodes"]
    p = df["p"].to_numpy()
    rng = np.random.default_rng(2)
    eids = df["eid"].unique()
    by = {e: g["p"].to_numpy() for e, g in df.groupby("eid")}
    for thr in (1 / 201, 0.01, 0.05, 0.10):
        boot = [np.mean(np.concatenate([by[e] for e in rng.choice(eids, len(eids))]) <= thr + 1e-9)
                for _ in range(2000)]
        lo, hi = np.percentile(boot, [2.5, 97.5])
        nominal = np.floor(thr * 201 + 1e-9) / 201
        lines.append(f"unit level P(p<={thr:.4f}) = {np.mean(p <= thr + 1e-9):.4f} "
                     f"(nominal {nominal:.4f}; 95% CI over sessions {lo:.4f}-{hi:.4f})")
    lines.append(f"KS against uniform: p = {stats.kstest(p, 'uniform').pvalue:.3f}")
    z = (df["auc"] - df["null_mean"]) / df["null_sd"]
    lines.append(f"z of real AUC against null (reps >= 0): mean {z.mean():+.3f}, variance {z.var():.3f}")
    for r, g in df.groupby("rep"):
        rp = region_p(g)
        rej, _ = D.bh_fdr(rp.to_numpy())
        lines.append(f"rep {r}: unit P(p<=0.05) {np.mean(g['p'] <= 0.05):.3f}, P(p<=0.01) {np.mean(g['p'] <= 0.01):.3f}; "
                     f"regions {len(rp)}, Fisher p<=0.05 in {np.mean(rp <= 0.05):.3f}, min Fisher p {rp.min():.2g}, "
                     f"BH q<0.05 rejects {int(rej.sum())}")
    # region level with many more realisations: draw each session's rep at random
    sess = {e: {r: g for r, g in ge.groupby("rep")} for e, ge in df.groupby("eid")}
    n_draw, fp, nrej, anyrej = 2000, [], [], []
    for _ in range(n_draw):
        d = pd.concat([s[rng.choice(done)] for s in sess.values()])
        rp = region_p(d)
        rej, _ = D.bh_fdr(rp.to_numpy())
        fp.append(np.mean(rp <= 0.05)); nrej.append(rej.sum()); anyrej.append(rej.any())
    lines.append(f"resampled studies ({n_draw}; each session takes one realisation at random): "
                 f"regions with Fisher p<=0.05: {np.mean(fp):.4f} (nominal 0.05); "
                 f"P(at least one BH rejection) = {np.mean(anyrej):.4f} (nominal <= 0.05); "
                 f"mean BH rejections {np.mean(nrej):.3f}")
    txt = "\n".join(lines)
    (C.RESULTS / "power" / "study_null_reps_summary.txt").write_text(txt + "\n")
    print(txt)


def mixed(n_rep=4000):
    """Power and false-discovery proportion when a random fraction of regions carries an effect.
    Effect regions take their p-values from study_power.py; the other regions take a zero-effect
    p-value built from a random realisation per session (reps 0-4 only: the realisation in
    study_power.py prompted this check, so it is left out to avoid a selected sample)."""
    from scripts.study_power import GAINS
    first = pd.concat([pd.read_csv(f) for f in sorted((C.RESULTS / "power" / "study_classwise").glob("*.csv"))])
    null = pd.concat([pd.read_csv(f) for f in sorted(OUT.glob("*.csv"))], ignore_index=True)
    wide = {g: region_p(d) for g, d in first.groupby("gain")}
    regions = wide[0.0].index
    n_sess = first[first.gain == 0].groupby("region")["eid"].nunique().reindex(regions).to_numpy()
    reps = sorted(null["rep"].unique())
    sess = {e: {r: g for r, g in ge.groupby("rep")} for e, ge in null.groupby("eid")}
    rng = np.random.default_rng(4)
    pool = []
    for _ in range(400):
        d = pd.concat([s[rng.choice(reps)] for s in sess.values()])
        pool.append(region_p(d).reindex(regions).to_numpy())
    rows = []
    for gain in GAINS[1:]:
        pe = wide[gain].reindex(regions).to_numpy()
        for frac in (0.05, 0.1, 0.25, 0.5):
            hit, fdp, anyt, det, ns = [], [], [], [], []
            for _ in range(n_rep):
                true = rng.random(len(regions)) < frac
                if not true.any():
                    continue
                pv = np.where(true, pe, pool[rng.integers(len(pool))])
                rej, _ = D.bh_fdr(pv)
                hit.append(rej[true].mean()); fdp.append((rej & ~true).sum() / max(rej.sum(), 1))
                anyt.append(rej[true].any()); det.append(rej[true]); ns.append(n_sess[true])
            det, ns = np.concatenate(det), np.concatenate(ns)
            rows.append({"gain": gain, "frac_true": frac, "power_per_region": np.mean(hit),
                         "P_H1_supported": np.mean(anyt), "false_discovery_prop": np.mean(fdp),
                         "power_2-3_sess": det[ns <= 3].mean(), "power_4-7_sess": det[(ns >= 4) & (ns <= 7)].mean(),
                         "power_8+_sess": det[ns >= 8].mean()})
    tab = pd.DataFrame(rows)
    tab.to_csv(C.RESULTS / "power" / "study_mixed_summary.csv", index=False)
    print("regions by number of sessions: 2-3:", int((n_sess <= 3).sum()), " 4-7:", int(((n_sess >= 4) & (n_sess <= 7)).sum()),
          " 8+:", int((n_sess >= 8).sum()))
    print(tab.round(3).to_string())


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(int(sys.argv[2]) if len(sys.argv) > 2 else 4, int(sys.argv[3]) if len(sys.argv) > 3 else 5)
    elif sys.argv[1] == "mixed":
        mixed()
    else:
        summarise()
