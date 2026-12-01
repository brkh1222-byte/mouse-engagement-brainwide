"""Compare cross-validation fold schemes on SIMULATED neural data (no real neural data).

Same design as scripts/power_sim.py: real engagement label sequences, simulated Poisson
units with drift, Model B, session-permutation null. For each sampled session and gain the
same simulated counts and the same null label sequences are decoded under each fold scheme
(paired comparison).

Usage: python scripts/cv_scheme_sim.py [n_sessions] [n_null] [n_workers]
Writes results/power/cv_scheme_sessions.csv (resumable).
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

GAINS = [0.0, 0.3, 0.5]
SCHEMES = ["contiguous", "classwise", "blocks"]
OUT = C.RESULTS / "power" / "cv_scheme_sessions.csv"
_G = {}


def _load():
    if _G:
        return
    inc = pd.read_csv(C.RESULTS / "inclusion_sessions.csv")
    inc = inc[inc["include_behaviour"]]
    st = pd.read_parquet(C.RESULTS / "glmhmm_states.parquet")
    design = pd.read_parquet(C.IBL_DATA / "glmhmm_P.pqt", columns=["eid", "trial", "prior"])
    st = st.merge(design, on=["eid", "trial"]).sort_values(["eid", "trial"])
    by = {e: g for e, g in st[st["eid"].isin(inc["eid"])].groupby("eid")}
    _G["by"] = by
    _G["labels"] = {e: g["engaged_smooth"].to_numpy() for e, g in by.items()}
    _G["subject"] = {e: g["subject"].iloc[0] for e, g in by.items()}


def one_session(args):
    eid, n_null = args
    _load()
    g = _G["by"][eid]
    lab = g["engaged_smooth"].to_numpy()
    z_true = (g["p_engaged_smooth"].to_numpy() > 0.5).astype(float)
    T = len(lab)
    rng = np.random.default_rng(C.SEED + 7 + zlib.crc32(eid.encode()))
    motion = rng.normal(0, 1, T) + 0.8 * (1 - z_true)
    trials = pd.DataFrame({"rewardVolume": np.where(rng.random(T) < 0.8, 1.5, 0.0),
                           "probabilityLeft": g["probabilityLeft"].to_numpy()})
    cov = CV.assemble(trials, g["prior"].to_numpy(), np.abs(rng.normal(0, 0.05, T)), motion)
    Cv = cov[CV.PRIMARY].to_numpy()
    _, nulls = D.session_permutation_donors(T, _G["labels"], _G["subject"][eid], _G["subject"], n_null, rng)
    rows = []
    for gain in GAINS:
        Y = simulate_region(rng, z_true, gain)
        for sch in SCHEMES:
            res = D.decode_with_null(Y, lab, Cv, nulls, "B", scheme=sch)
            rows.append({"eid": eid, "gain": gain, "scheme": sch, "auc": res.auc,
                         "null_median": float(np.nanmedian(res.null)) if np.isfinite(res.null).any() else np.nan,
                         "null_sd": float(np.nanstd(res.null)) if np.isfinite(res.null).any() else np.nan,
                         "n_null_valid": int(np.isfinite(res.null).sum()),
                         "effect": res.effect, "p": res.p,
                         "n_dis": int((lab == 0).sum()), "n_eng": int((lab == 1).sum()), "T": T})
    return rows


def main():
    n_sess = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    n_null = int(sys.argv[2]) if len(sys.argv) > 2 else 100
    n_workers = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    _load()
    eids = np.random.default_rng(C.SEED + 7).choice(sorted(_G["by"]), n_sess, replace=False)
    rows = pd.read_csv(OUT).to_dict("records") if OUT.exists() else []
    have = {r["eid"] for r in rows}
    todo = [(e, n_null) for e in eids if e not in have]
    with Pool(n_workers) as pool:
        for i, r in enumerate(pool.imap_unordered(one_session, todo)):
            rows += r
            pd.DataFrame(rows).to_csv(OUT, index=False)
            print(f"[{len(have) + i + 1}/{n_sess}] {r[0]['eid'][:8]}", flush=True)
    df = pd.DataFrame(rows)
    print(df.groupby(["gain", "scheme"]).agg(
        n=("p", "count"), undefined=("auc", lambda x: int(x.isna().sum())), med_auc=("auc", "median"),
        null_med=("null_median", "median"), null_sd=("null_sd", "median"), med_effect=("effect", "median"),
        p05=("p", lambda x: float((x.dropna() <= 0.05).mean())),
        p01=("p", lambda x: float((x.dropna() <= 0.01).mean()))).round(3).to_string())


if __name__ == "__main__":
    main()
