"""Whole-study power and calibration on SIMULATED neural data (no real neural data).

Unlike scripts/power_sim.py, this simulates the study as planned:
  * every region x session unit that the inclusion rule leaves (results/expected_units_included.csv,
    from unit metadata only), each with its real number of good units;
  * the real engagement label sequence of that session; simulated Poisson units with drift;
  * Model B, session-permutation null (N_NULL donors; all regions of a session share the
    null label sequences, exactly as in src/run_decoding.py);
  * region level: Fisher combination over sessions, Benjamini-Hochberg across regions.

Stage 1 (slow, resumable; one file per session):
    python scripts/study_power.py run <scheme> [n_workers]
Stage 2 (fast):
    python scripts/study_power.py summarise <scheme>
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

GAINS = [0.0, 0.2, 0.3, 0.5]
MAX_UNITS = 200            # cap for speed only; applies to very large regions
_G = {}


def out_dir(scheme):
    d = C.RESULTS / "power" / f"study_{scheme}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _load():
    if _G:
        return
    inc = pd.read_csv(C.RESULTS / "inclusion_sessions.csv")
    inc = inc[inc["include_behaviour"]]
    units = pd.read_csv(C.RESULTS / "expected_units_included.csv")
    units = units[units["eid"].isin(inc["eid"]) & (units["n"] >= C.MIN_GOOD_UNITS_REGION)]
    st = pd.read_parquet(C.RESULTS / "glmhmm_states.parquet")
    design = pd.read_parquet(C.IBL_DATA / "glmhmm_P.pqt", columns=["eid", "trial", "prior"])
    st = st.merge(design, on=["eid", "trial"]).sort_values(["eid", "trial"])
    by = {e: g for e, g in st[st["eid"].isin(inc["eid"])].groupby("eid")}
    _G.update(by=by, units=units,
              labels={e: g["engaged_smooth"].to_numpy() for e, g in by.items()},
              subject={e: g["subject"].iloc[0] for e, g in by.items()})


def one_session(args):
    eid, scheme = args
    _load()
    out = out_dir(scheme) / f"{eid}.csv"
    if out.exists():
        return eid
    g = _G["by"][eid]
    lab = g["engaged_smooth"].to_numpy()
    z_true = (g["p_engaged_smooth"].to_numpy() > 0.5).astype(float)
    T = len(lab)
    rng = np.random.default_rng(C.SEED + 11 + zlib.crc32(eid.encode()))
    motion = rng.normal(0, 1, T) + 0.8 * (1 - z_true)
    trials = pd.DataFrame({"rewardVolume": np.where(rng.random(T) < 0.8, 1.5, 0.0),
                           "probabilityLeft": g["probabilityLeft"].to_numpy()})
    cov = CV.assemble(trials, g["prior"].to_numpy(), np.abs(rng.normal(0, 0.05, T)), motion)
    Cv = cov[CV.PRIMARY].to_numpy()
    _, nulls = D.session_permutation_donors(T, _G["labels"], _G["subject"][eid], _G["subject"],
                                            C.N_NULL, rng)
    rows = []
    for _, u in _G["units"][_G["units"]["eid"] == eid].iterrows():
        for gain in GAINS:
            Y = simulate_region(rng, z_true, gain, n_units=int(min(u["n"], MAX_UNITS)))
            res = D.decode_with_null(Y, lab, Cv, nulls, "B", scheme=scheme)
            rows.append({"eid": eid, "subject": _G["subject"][eid], "region": u["beryl"],
                         "n_units": int(u["n"]), "gain": gain, "auc": res.auc, "effect": res.effect,
                         "p": res.p, "n_null_valid": int(np.isfinite(res.null).sum()),
                         "n_dis": int((lab == 0).sum()), "n_eng": int((lab == 1).sum()), "T": T})
    pd.DataFrame(rows).to_csv(out, index=False)
    return eid


def run(scheme, n_workers, reverse=False):
    """`reverse` lets a second instance work from the other end of the list. A session is
    skipped if its file exists when a worker starts it; seeds are per session, so a session
    done twice gives the same file."""
    _load()
    eids = sorted(_G["units"]["eid"].unique(), reverse=reverse)
    todo = [(e, scheme) for e in eids if not (out_dir(scheme) / f"{e}.csv").exists()]
    print(f"{len(eids)} sessions, {len(_G['units'])} region x session units, {len(todo)} sessions to do", flush=True)
    with Pool(n_workers) as pool:
        for i, e in enumerate(pool.imap_unordered(one_session, todo, chunksize=1)):
            print(f"[{i + 1}/{len(todo)}] {e}", flush=True)


def region_p(d, min_sessions=2):
    """Fisher p per region from a frame of unit rows (undefined decodes dropped)."""
    d = d.dropna(subset=["auc", "p"])
    out = {}
    for r, g in d.groupby("region"):
        if g["eid"].nunique() >= min_sessions:
            out[r] = D.fisher_combine(g["p"].to_numpy())
    return pd.Series(out)


def summarise(scheme, n_rep=2000):
    from scipy import stats
    files = sorted(out_dir(scheme).glob("*.csv"))
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    lines = [f"scheme {scheme}: {len(files)} sessions, {len(df) // len(GAINS)} region x session units"]
    und = df[df.gain == 0]["auc"].isna()
    lines.append(f"undefined decodes: {int(und.sum())} units in {df[df.gain == 0][und]['eid'].nunique()} sessions")
    # 1. unit-level calibration and power
    for gain, g in df.dropna(subset=["auc"]).groupby("gain"):
        p = g["p"].to_numpy()
        lines.append(f"gain {gain}: units {len(p)}, median AUC {g['auc'].median():.3f}, median effect "
                     f"{g['effect'].median():+.3f}, P(p<=0.05) {np.mean(p <= 0.05):.3f}, P(p<=0.01) {np.mean(p <= 0.01):.3f}")
    p0 = df[(df.gain == 0)].dropna(subset=["auc"])["p"]
    lines.append(f"gain 0 unit p-values, KS against uniform: {stats.kstest(p0, 'uniform')}")
    # 2. region level, all regions at the same gain (single realisation per gain)
    wide = {gain: region_p(g) for gain, g in df.groupby("gain")}
    regions = wide[0.0].index
    lines.append(f"regions tested (>= 2 sessions with a defined decode): {len(regions)}")
    for gain, rp in wide.items():
        rej, _ = D.bh_fdr(rp.to_numpy())
        lines.append(f"all regions at gain {gain}: Fisher p<=0.05 in {np.mean(rp <= 0.05):.3f}; "
                     f"BH q<0.05 rejects {int(rej.sum())} of {len(rp)}")
    # 3. mixed scenarios: a random fraction of regions carries the effect, the rest none
    rng = np.random.default_rng(1)
    n_sess = df[df.gain == 0].dropna(subset=["auc"]).groupby("region")["eid"].nunique()
    rows = []
    for gain in GAINS[1:]:
        for frac in (0.05, 0.1, 0.25, 0.5):
            hits, fdp, any_true, det_by_n = [], [], [], []
            for _ in range(n_rep):
                true = rng.random(len(regions)) < frac
                if not true.any():
                    continue
                p = np.where(true, wide[gain].reindex(regions).to_numpy(), wide[0.0].to_numpy())
                rej, _ = D.bh_fdr(p)
                hits.append(rej[true].mean())
                fdp.append((rej & ~true).sum() / max(rej.sum(), 1))
                any_true.append(rej[true].any())
                det_by_n.append(pd.Series(rej[true], index=n_sess.reindex(regions)[true].to_numpy()))
            s = pd.concat(det_by_n)
            rows.append({"gain": gain, "frac_true": frac, "power_per_region": np.mean(hits),
                         "P_H1_supported": np.mean(any_true), "false_discovery_prop": np.mean(fdp),
                         "power_2-3_sess": s[s.index <= 3].mean(), "power_4-7_sess": s[(s.index >= 4) & (s.index <= 7)].mean(),
                         "power_8+_sess": s[s.index >= 8].mean()})
    tab = pd.DataFrame(rows)
    tab.to_csv(C.RESULTS / "power" / f"study_{scheme}_summary.csv", index=False)
    lines.append(tab.round(3).to_string())
    txt = "\n".join(lines)
    (C.RESULTS / "power" / f"study_{scheme}_summary.txt").write_text(txt + "\n")
    print(txt)


if __name__ == "__main__":
    cmd, scheme = sys.argv[1], sys.argv[2]
    if cmd == "run":
        run(scheme, int(sys.argv[3]) if len(sys.argv) > 3 else 4, reverse="reverse" in sys.argv[4:])
    else:
        summarise(scheme)
