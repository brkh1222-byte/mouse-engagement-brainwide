"""Diagnostic for the zero-effect tail excess seen in scripts/study_power.py
(SIMULATED neural data only; no real neural data).

Every session gets simulated activity with NO engagement effect, decoded against its real
label sequence and 200 donor sequences, in four variants that differ in one thing each:
  V0  as planned: Model B, simulated motion covariate tied to the session's true state
  V1  Model B, motion covariate independent of the state
  V2  Model A (no covariates)
  V3  as V0, but the simulated units have no slow drift
If the real-label AUC is exchangeable with the donor AUCs, z = (real - mean null) / sd null
has variance 1 and p is uniform.

    python -m scripts.calib_diag run [n_workers] [n_rep]
    python -m scripts.calib_diag summarise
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
from scripts.study_power import _G, _load       # noqa: E402

OUT = C.RESULTS / "power" / "calib_diag"
N_UNITS = 30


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
    rng = np.random.default_rng(C.SEED + 977 + 31 * rep + zlib.crc32(eid.encode()))
    noise = rng.normal(0, 1, T)
    trials = pd.DataFrame({"rewardVolume": np.where(rng.random(T) < 0.8, 1.5, 0.0),
                           "probabilityLeft": g["probabilityLeft"].to_numpy()})
    wheel = np.abs(rng.normal(0, 0.05, T))
    prior = g["prior"].to_numpy()
    cv_tied = CV.assemble(trials, prior, wheel, noise + 0.8 * (1 - z_true))[CV.PRIMARY].to_numpy()
    cv_ind = CV.assemble(trials, prior, wheel, noise)[CV.PRIMARY].to_numpy()
    _, nulls = D.session_permutation_donors(T, _G["labels"], _G["subject"][eid], _G["subject"],
                                            C.N_NULL, rng)
    Y = simulate_region(rng, z_true, 0.0, n_units=N_UNITS)
    Y0 = simulate_region(rng, z_true, 0.0, n_units=N_UNITS, drift_gain=0.0)
    d = np.flatnonzero(lab == 0)
    rows = []
    for name, (yy, cv, model) in {"V0": (Y, cv_tied, "B"), "V1": (Y, cv_ind, "B"),
                                  "V2": (Y, None, "A"), "V3": (Y0, cv_tied, "B")}.items():
        r = D.decode_with_null(yy, lab, cv, nulls, model)
        nn = r.null[np.isfinite(r.null)]
        rows.append({"eid": eid, "rep": rep, "variant": name, "auc": r.auc, "p": r.p,
                     "null_mean": nn.mean(), "null_sd": nn.std(ddof=1),
                     "z": (r.auc - nn.mean()) / nn.std(ddof=1), "T": T, "n_dis": len(d),
                     "n_dis_runs": int(1 + np.sum(np.diff(d) > 1)),
                     "dis_mean_pos": float(d.mean() / T)})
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
    lines = [f"{df[['eid', 'rep']].drop_duplicates().shape[0]} session x repeat jobs"]
    for v, g in df.groupby("variant"):
        p, z = g["p"].to_numpy(), g["z"].to_numpy()
        n = len(p)
        chi = stats.chi2.sf(np.sum(z ** 2), n) if z.var() > 1 else stats.chi2.cdf(np.sum(z ** 2), n)
        lines.append(f"{v}: n {n}, mean z {z.mean():+.3f}, var z {z.var(ddof=1):.3f} (one-sided chi2 p {chi:.4f}), "
                     f"null sd {g['null_sd'].median():.3f}, P(p<=1/201) {np.mean(p <= 0.005):.3f}, "
                     f"P(p<=0.01) {np.mean(p <= 0.01):.3f}, P(p<=0.05) {np.mean(p <= 0.05):.3f}, "
                     f"P(p>=0.95) {np.mean(p >= 0.95):.3f}, KS p {stats.kstest(p, 'uniform').pvalue:.3f}")
    txt = "\n".join(lines)
    (C.RESULTS / "power" / "calib_diag_summary.txt").write_text(txt + "\n")
    print(txt)


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(int(sys.argv[2]) if len(sys.argv) > 2 else 4, int(sys.argv[3]) if len(sys.argv) > 3 else 2)
    else:
        summarise()
