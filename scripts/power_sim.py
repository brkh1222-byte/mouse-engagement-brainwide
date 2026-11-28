"""Power analysis on SIMULATED neural data driven by the REAL behavioural labels.

No real neural data are used. For each of a random sample of included sessions
we take the real engagement label sequence, block prior and trial count, and
simulate a region of n_units Poisson neurons whose rates depend on the true
state (posterior > 0.5) with a given gain, plus slow drift shared with nothing
else and a movement signal that is higher when disengaged. The real pipeline
(Model B, session-permutation null with donors = other included sessions) then
gives a per-session p-value. Region-level power is estimated by combining n
random sessions with Fisher's method.

Usage: python scripts/power_sim.py [n_sessions_sampled] [n_null]
Writes results/power/power_sessions.csv and results/power/power_summary.csv
"""
import sys
import zlib

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
from src import config as C            # noqa: E402
from src import covariates as CV       # noqa: E402
from src import decode as D            # noqa: E402

GAINS = [0.0, 0.1, 0.2, 0.3, 0.5]      # log-rate modulation scale by state (0 = no effect)
N_UNITS = 15
OUT = C.RESULTS / "power"


def simulate_region(rng, z_true, gain, n_units=N_UNITS, base=3.0 * 0.3, drift_gain=0.3):
    """Counts in a 0.3 s window; mean rate ~3 Hz -> ~0.9 spikes per trial per unit."""
    T = len(z_true)
    drift = np.cumsum(rng.normal(0, 1, T))
    drift = (drift - drift.mean()) / (drift.std() + 1e-9) + np.linspace(-1, 1, T)
    w = rng.normal(0, 1, n_units)
    lam = base * np.exp(gain * np.outer(z_true - z_true.mean(), w)
                        + drift_gain * np.outer(drift, rng.normal(0, 1, n_units)))
    return rng.poisson(lam)


def main():
    n_sess = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    n_null = int(sys.argv[2]) if len(sys.argv) > 2 else 200
    OUT.mkdir(parents=True, exist_ok=True)
    inc = pd.read_csv(C.RESULTS / "inclusion_sessions.csv")
    inc = inc[inc["include_behaviour"]]
    st = pd.read_parquet(C.RESULTS / "glmhmm_states.parquet")
    design = pd.read_parquet(C.IBL_DATA / "glmhmm_P.pqt", columns=["eid", "trial", "prior"])
    st = st.merge(design, on=["eid", "trial"]).sort_values(["eid", "trial"])
    by = {e: g for e, g in st[st["eid"].isin(inc["eid"])].groupby("eid")}
    donor_labels = {e: g["engaged_smooth"].to_numpy() for e, g in by.items()}
    donor_subject = {e: g["subject"].iloc[0] for e, g in by.items()}
    rng0 = np.random.default_rng(C.SEED)
    eids = rng0.choice(sorted(by), n_sess, replace=False)
    done = pd.read_csv(OUT / "power_sessions.csv") if (OUT / "power_sessions.csv").exists() else pd.DataFrame()
    rows = done.to_dict("records")
    have = {(r["eid"], r["gain"]) for r in rows}
    for eid in eids:
        g = by[eid]
        lab = g["engaged_smooth"].to_numpy()
        z_true = (g["p_engaged_smooth"].to_numpy() > 0.5).astype(float)
        T = len(lab)
        rng = np.random.default_rng(C.SEED + zlib.crc32(eid.encode()))
        motion = rng.normal(0, 1, T) + 0.8 * (1 - z_true)
        trials = pd.DataFrame({"rewardVolume": np.where(rng.random(T) < 0.8, 1.5, 0.0),
                               "probabilityLeft": g["probabilityLeft"].to_numpy()})
        cov = CV.assemble(trials, g["prior"].to_numpy(), np.abs(rng.normal(0, 0.05, T)), motion)
        Cv = cov[CV.PRIMARY].to_numpy()
        _, nulls = D.session_permutation_donors(T, donor_labels, donor_subject[eid], donor_subject, n_null, rng)
        for gain in GAINS:
            if (eid, gain) in have:
                continue
            Y = simulate_region(rng, z_true, gain)
            res = D.decode_with_null(Y, lab, Cv, nulls, "B")
            rows.append({"eid": eid, "gain": gain, "auc": res.auc, "effect": res.effect, "p": res.p,
                         "n_dis": int((lab == 0).sum()), "n_eng": int((lab == 1).sum()), "T": T})
            pd.DataFrame(rows).to_csv(OUT / "power_sessions.csv", index=False)     # resumable
            print(f"{eid[:8]} gain {gain}: auc {res.auc:.3f} effect {res.effect:+.3f} p {res.p:.4f}", flush=True)
    df = pd.DataFrame(rows)
    # region-level power: Fisher over n random sessions; two alpha levels
    rng = np.random.default_rng(1)
    summ = []
    for gain, g in df.groupby("gain"):
        p = g["p"].to_numpy()
        for n in (2, 3, 5, 10):
            comb = np.array([D.fisher_combine(rng.choice(p, n, replace=False)) for _ in range(2000)])
            summ.append({"gain": gain, "median_auc": g["auc"].median(), "median_effect": g["effect"].median(),
                         "session_power_p05": float((p <= 0.05).mean()), "n_sessions": n,
                         "power_alpha_0.05": float((comb <= 0.05).mean()),
                         "power_alpha_bonf_107": float((comb <= 0.05 / 107).mean())})
    pd.DataFrame(summ).to_csv(OUT / "power_summary.csv", index=False)
    print(pd.DataFrame(summ).round(3).to_string())


if __name__ == "__main__":
    main()
