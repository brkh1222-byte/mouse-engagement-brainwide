"""T4.2: decode engagement from pre-stimulus activity in Steinmetz et al. 2019 (H3, S2, S8).

Implements prereg sections 3-7 for Steinmetz, with the details fixed in amendment A11 and the
region pooling of A10 / A10-list. The decoder itself is the IBL one, imported unchanged from
decode.py (residualise on covariates, z-score, nested 5x3 CV, balanced L2 logistic, ROC AUC).

Plain-language summary
----------------------
* Trials: every trial in order, no-go trials included (no-go is a real response here, and the
  disengaged state is the no-go state). Usable = stimulus time, covariates and spike counts exist.
* Labels (per analysis):
    ST_primary  engaged P(state0) > 0.8, disengaged P(state2) > 0.8
    ST_S8       engaged P(state0) > 0.8, disengaged P(state0) < 0.2
    ST_S2       disengaged = runs of >= 3 consecutive misses + trials after the final
                included==False cut-off; engaged = other trials with a left/right response
    ST_S9, ST_S3  primary labels with licks / trial number + pupil added to the covariates
* Covariates: wheel speed + face motion energy.
* Regions: Beryl regions (>= 5 good units) plus the 13 A10 pools (coarse label + its Beryl children).
* Null: label sequences of other mice's sessions laid over this session from trial 1 (as for IBL).

Outputs: results/decode/<analysis>/<session>.parquet, <session>_null.npz, sessions.csv
Run:     .venv/bin/python -u src/decode_steinmetz.py --analysis ST_primary --workers 7
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import os
import sys
import time
import traceback
import warnings

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.exceptions import ConvergenceWarning  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
import config as C  # noqa: E402
from decode import AVAIL_FRAC, MAX_DONORS, a10_pools, nested_cv_auc  # noqa: E402

FEAT = C.STEINMETZ_DIR / "features"
BASE_COV = ["wheel_speed", "face_me"]
ANALYSES = {
    "ST_primary": dict(labels="primary", cov=BASE_COV),
    "ST_S8": dict(labels="s8", cov=BASE_COV),
    "ST_S2": dict(labels="s2", cov=BASE_COV),
    "ST_S9": dict(labels="primary", cov=BASE_COV + ["lick_count"]),
    "ST_S3": dict(labels="primary", cov=BASE_COV + ["trial_number", "pupil_area"]),
    # Amendment A12: same analyses with a simulated-label (pseudo-session) null instead of donors
    "ST_primary_pseudo": dict(labels="primary", cov=BASE_COV, null="pseudo"),
    "ST_S8_pseudo": dict(labels="s8", cov=BASE_COV, null="pseudo"),
    "ST_S2_pseudo": dict(labels="s2", cov=BASE_COV, null="pseudo"),
}
THR = C.STATE_POSTERIOR_THRESHOLD
MIN_T = C.MIN_TRIALS_PER_STATE


# ----------------------------------------------------------------------------- labels
def miss_run_labels(g: pd.DataFrame) -> np.ndarray:
    """S2: 0 = disengaged (miss runs >= 3, or after the final included==False cut-off),
    1 = engaged (other left/right responses), -1 = unlabelled."""
    stim = (g["visual_stimulus_left_contrast"].to_numpy() > 0) | (g["visual_stimulus_right_contrast"].to_numpy() > 0)
    nogo = g["y"].to_numpy() == 0
    miss = stim & nogo
    dis = np.zeros(len(g), bool)
    i = 0
    while i < len(miss):                      # runs of >= 3 consecutive misses
        if miss[i]:
            j = i
            while j < len(miss) and miss[j]:
                j += 1
            if j - i >= 3:
                dis[i:j] = True
            i = j
        else:
            i += 1
    inc = g["included"].to_numpy().astype(bool)
    if len(inc) and not inc[-1]:              # final included==False block (A11: literal cut-off)
        k = len(inc) - 1
        while k > 0 and not inc[k - 1]:
            k -= 1
        dis[k:] = True
    lab = np.full(len(g), -1)
    lab[~nogo] = 1
    lab[dis] = 0
    return lab


def session_labels(g: pd.DataFrame, rule: str) -> np.ndarray:
    p0, p2 = g["p_state0"].to_numpy(), g["p_state2"].to_numpy()
    lab = np.full(len(g), -1)
    if rule == "primary":
        lab[p0 > THR] = 1
        lab[p2 > THR] = 0
    elif rule == "s8":
        lab[p0 > THR] = 1
        lab[p0 < 1 - THR] = 0
    elif rule == "s2":
        lab = miss_run_labels(g)
    else:
        raise ValueError(rule)
    return lab


def load_states() -> pd.DataFrame:
    return pd.read_parquet(C.RESULTS / "steinmetz_glmhmm_states.parquet").sort_values(["session", "trial"])


def label_pool(states: pd.DataFrame, rule: str) -> dict:
    """session -> (subject, full label sequence) for sessions whose full sequence meets 20/20."""
    out = {}
    for se, g in states.groupby("session", sort=True):
        lab = session_labels(g, rule)
        if (lab == 1).sum() >= MIN_T and (lab == 0).sum() >= MIN_T:
            out[se] = (g["subject"].iat[0], lab)
    return out


# ----------------------------------------------------------------------------- A12 pseudo-sessions
_PAR = {}


def mouse_params(subject):
    """Per-mouse 3-choice GLM-HMM (W (K, 2, 5), A, pi) from steinmetz_refit_params.py."""
    if not _PAR:
        z = np.load(C.RESULTS / "steinmetz_glmhmm_params.npz")
        for i, subj in enumerate(z["subjects"]):
            _PAR[str(subj)] = (z["W"][i], z["A"][i], z["pi"][i])
        _PAR["_sd"] = (float(z["sd_l"]), float(z["sd_r"]))
    return _PAR[subject]


def simulate(W, A, pi, cl, cr, cl_z, cr_z, n, rng):
    """Run the mouse's GLM-HMM forward n times on the session's real stimuli.
    prev_choice / wsls come from the simulated choices and simulated feedback:
    L > R -> left rewarded, R > L -> right, both zero -> no-go, equal non-zero -> left/right rewarded
    at random (p = 0.5), no-go not rewarded (reproduces the real feedback, A12).
    Returns y (n, T) in 0 = no-go, 1 = left, 2 = right, and the input array X (n, T, 5)."""
    T = len(cl)
    y = np.zeros((n, T), int)
    X = np.zeros((n, T, 5))
    z = rng.choice(3, size=n, p=pi)
    prev_c = np.zeros(n); prev_fb = np.zeros(n)
    cumA = np.cumsum(A, 1)
    for t in range(T):
        if t > 0:
            z = np.minimum((rng.random(n)[:, None] > cumA[z]).sum(1), 2)
        x = np.column_stack([np.full(n, cl_z[t]), np.full(n, cr_z[t]), prev_c, prev_c * prev_fb, np.ones(n)])
        X[:, t] = x
        sc = np.concatenate([np.zeros((n, 1)), np.einsum("nd,ncd->nc", x, W[z])], 1)
        pr = np.exp(sc - np.logaddexp.reduce(sc, 1, keepdims=True))
        yt = np.minimum((rng.random(n)[:, None] > np.cumsum(pr, 1)).sum(1), 2)
        y[:, t] = yt
        if cl[t] > cr[t]:
            ok = yt == 1
        elif cr[t] > cl[t]:
            ok = yt == 2
        elif cl[t] == 0:
            ok = yt == 0
        else:
            ok = (yt > 0) & (rng.random(n) < 0.5)
        prev_fb = np.where(ok, 1.0, -1.0)
        prev_c = np.select([yt == 2, yt == 1], [1.0, -1.0], 0.0)
    return y, X


def pseudo_labels(g, rule, use, n_max=MAX_DONORS, max_tries=10):
    """Up to n_max simulated label sequences meeting 20/20 on the target's usable trials (A12)."""
    from glmhmm_core import Batch, CategoricalGLMHMM
    se = g["session"].iat[0]
    W, A, pi = mouse_params(g["subject"].iat[0])
    sd_l, sd_r = mouse_params("_sd")
    m = CategoricalGLMHMM(3, 5, 3, C.GLMHMM_PRIOR_SIGMA, C.GLMHMM_DIRICHLET_ALPHA, W=W, A=A, pi=pi)
    cl = g["visual_stimulus_left_contrast"].to_numpy(float)
    cr = g["visual_stimulus_right_contrast"].to_numpy(float)
    rng = np.random.default_rng(int(hashlib.sha1(("pseudo" + se).encode()).hexdigest()[:8], 16))
    out = []
    for _ in range(max_tries):
        ys, Xs = simulate(W, A, pi, cl, cr, cl / sd_l, cr / sd_r, n_max, rng)
        gamma, _ = m.posteriors(Batch(Xs, ys.astype(float), np.ones(ys.shape, bool)))
        for i in range(n_max):
            if rule == "s2":     # simulated choices; the real included==False cut-off is kept (conservative)
                gi = g.assign(y=ys[i])
                lab = miss_run_labels(gi)
            else:
                gi = pd.DataFrame({"p_state0": gamma[i, :, 0], "p_state2": gamma[i, :, 2]})
                lab = session_labels(gi, rule)
            d = lab[use]
            if (d == 1).sum() >= MIN_T and (d == 0).sum() >= MIN_T:
                out.append(lab)
                if len(out) == n_max:
                    return out
    return out


# ----------------------------------------------------------------------------- session data
def steinmetz_regions(units: pd.DataFrame) -> dict:
    """Beryl regions and A10 pools -> unit column indices (>= MIN_UNITS_PER_REGION)."""
    b = units["beryl"].astype(str)
    regions = {}
    fine = ~b.isin(["root", "void"]) & ~b.str.startswith("unmapped:")
    for reg, idx in units[fine].groupby(b[fine]).groups.items():
        cols = units.index.get_indexer(idx)
        if len(cols) >= C.MIN_UNITS_PER_REGION:
            regions[reg] = cols
    for label, kids in a10_pools().items():
        cols = np.flatnonzero((b.isin(kids) | (b == f"unmapped:{label}")).to_numpy())
        if len(cols) >= C.MIN_UNITS_PER_REGION:
            regions[f"pool:{label}"] = cols
    return regions


def load_session(se: str, g: pd.DataFrame, cov_names: list):
    z = np.load(FEAT / f"{se}_spikecounts.npz")
    counts, ctrial = z["counts"], z["trial"]
    units = pd.read_parquet(FEAT / f"{se}_units.parquet").reset_index(drop=True)
    cov = pd.read_parquet(FEAT / f"{se}_covariates.parquet")
    for n in cov_names:
        if cov[n].notna().mean() <= AVAIL_FRAC:
            return None, f"covariate {n} not available (non-missing {cov[n].notna().mean():.2f})"
    tr = g["trial"].to_numpy()
    Z = cov.set_index("trial").reindex(tr)[cov_names].to_numpy(float)
    row = pd.Series(np.arange(len(ctrial)), index=ctrial).reindex(tr).to_numpy()
    st = g["visual_stimulus_time"].to_numpy(float)
    valid = np.isfinite(st) & np.isfinite(Z).all(1) & ~np.isnan(row)
    X = np.full((len(tr), counts.shape[1]), np.nan)
    ok = ~np.isnan(row)
    X[ok] = counts[row[ok].astype(int)]
    return dict(session=se, subject=g["subject"].iat[0], T=len(tr), valid=valid, Z=Z, X=np.sqrt(X),
                regions=steinmetz_regions(units)), None


def pick_donors(sess, use, pool):
    T = sess["T"]
    cands = []
    for se, (subj, lab) in pool.items():
        if subj == sess["subject"] or se == sess["session"] or len(lab) < T:
            continue
        d = lab[:T][use]
        if (d == 1).sum() >= MIN_T and (d == 0).sum() >= MIN_T:
            cands.append(se)
    if len(cands) > MAX_DONORS:   # never happens for Steinmetz (39 sessions); kept for parity with IBL
        rng = np.random.default_rng(int(hashlib.sha1(sess["session"].encode()).hexdigest()[:8], 16))
        cands = sorted(rng.choice(cands, MAX_DONORS, replace=False).tolist())
    return cands


def run_session(se, name, states, pool, out_dir):
    t0 = time.time()
    spec = ANALYSES[name]
    g = states[states.session == se]
    sess, why = load_session(se, g, spec["cov"])
    if sess is None:
        return dict(session=se, status="skipped", reason=why)
    lab = session_labels(g, spec["labels"])
    use = sess["valid"]
    real = use & (lab >= 0)
    n_eng, n_dis = int((lab[real] == 1).sum()), int((lab[real] == 0).sum())
    info = dict(session=se, subject=sess["subject"], T=sess["T"], n_usable=int(use.sum()), n_eng=n_eng,
                n_dis=n_dis, n_regions=len(sess["regions"]))
    if n_eng < MIN_T or n_dis < MIN_T:
        return dict(info, status="skipped", reason="fewer than 20 engaged / 20 disengaged usable trials")
    if not sess["regions"]:
        return dict(info, status="skipped", reason="no region with >= 5 good units")
    if spec.get("null") == "pseudo":
        null_labels = pseudo_labels(g, spec["labels"], use)
        donors = [f"pseudo{i}" for i in range(len(null_labels))]
    else:
        donors = pick_donors(sess, use, pool)
        null_labels = [pool[d][1][:sess["T"]] for d in donors]
    masks = []
    for dl in null_labels:
        m = use & (dl >= 0)
        masks.append((m, dl[m]))
    seed = C.RANDOM_SEED
    Z, X = sess["Z"], sess["X"]
    cov_auc = nested_cv_auc(Z[real], lab[real], None, seed=seed)
    rows, nulls = [], {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        for reg, cols in sorted(sess["regions"].items()):
            Xr = X[:, cols]
            auc, _, chosen = nested_cv_auc(Xr[real], lab[real], Z[real], seed=seed, return_detail=True)
            null = np.array([nested_cv_auc(Xr[m], y, Z[m], seed=seed) for m, y in masks])
            nulls[reg] = null
            n = len(null)
            med = float(np.median(null)) if n else np.nan
            rows.append(dict(eid=se, subject=sess["subject"], region=reg, pooled=reg.startswith("pool:"),
                             n_units=len(cols), n_trials=int(real.sum()), n_eng=n_eng, n_dis=n_dis, auc=auc,
                             cov_only_auc=cov_auc, median_C=float(np.median(chosen)), n_null=n,
                             null_median=med, null_mean=float(null.mean()) if n else np.nan,
                             null_sd=float(null.std()) if n else np.nan,
                             p=(1 + (null >= auc).sum()) / (1 + n) if n else np.nan, effect=auc - med))
    pd.DataFrame(rows).to_parquet(out_dir / f"{se}.parquet", index=False)
    np.savez_compressed(out_dir / f"{se}_null.npz", donors=np.array(donors),
                        **{f"null__{k}": v for k, v in nulls.items()})
    return dict(info, status="done", n_donors=len(donors), seconds=round(time.time() - t0, 1))


# ----------------------------------------------------------------------------- driver
_G = {}
LOG_COLS = ["session", "subject", "status", "reason", "T", "n_usable", "n_eng", "n_dis", "n_regions",
            "n_donors", "seconds", "traceback"]


def _init(name, out):
    states = load_states()
    _G.update(name=name, states=states, pool=label_pool(states, ANALYSES[name]["labels"]), out=out)


def _work(se):
    try:
        return run_session(se, _G["name"], _G["states"], _G["pool"], _G["out"])
    except Exception as e:
        return dict(session=se, status="error", reason=f"{type(e).__name__}: {e}",
                    traceback=traceback.format_exc()[-1500:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--analysis", default="ST_primary", choices=list(ANALYSES))
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--sessions", nargs="*")
    ap.add_argument("--out-suffix", default="")
    a = ap.parse_args()
    out = C.RESULTS / "decode" / (a.analysis + a.out_suffix)
    out.mkdir(parents=True, exist_ok=True)
    sessions = a.sessions or sorted(load_states().session.unique())
    sessions = [s for s in sessions if not (out / f"{s}.parquet").exists()]
    log = out / "sessions.csv"
    if log.exists():
        prev = pd.read_csv(log)
        sessions = [s for s in sessions if s not in set(prev.loc[prev.status == "skipped", "session"])]
    print(f"{time.strftime('%F %T')} analysis={a.analysis} sessions to run={len(sessions)} workers={a.workers}",
          flush=True)
    import multiprocessing as mp
    t0 = time.time()
    with mp.get_context("fork").Pool(a.workers, initializer=_init, initargs=(a.analysis, out)) as pool:
        for i, r in enumerate(pool.imap_unordered(_work, sessions), 1):
            pd.DataFrame([r]).reindex(columns=LOG_COLS).to_csv(log, mode="a", header=not log.exists(), index=False)
            el = time.time() - t0
            print(f"{time.strftime('%F %T')} [{i}/{len(sessions)}] {r['session']} {r['status']} "
                  f"{r.get('reason', '')} {r.get('n_regions', '')} regions {r.get('n_donors', '')} donors "
                  f"{r.get('seconds', '')}s eta {el / i * (len(sessions) - i) / 3600:.1f} h", flush=True)
    print(f"{time.strftime('%F %T')} finished", flush=True)


if __name__ == "__main__":
    main()
