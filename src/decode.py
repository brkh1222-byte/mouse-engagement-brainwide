"""T3.1 / T3.2: decode GLM-HMM engagement from pre-stimulus population activity (IBL).

Implements preregistration/prereg.md sections 4-7 (committed 14f3621). Interpretation
choices that the prereg does not spell out are listed in preregistration/amendments.md.

What happens, in plain language
-------------------------------
For every session and every brain region with >= 5 good units in that session:

1. Trials. We take the session's GLM-HMM trial sequence (all trials with a choice,
   in order). A trial can be used if stimOn is valid, the first movement is NOT inside
   the pre-stimulus window, and the covariates used by the analysis are not missing.
   Each usable trial is "engaged" (P(engaged) > 0.8), "disengaged" (P(engaged) < 0.2)
   or unlabelled (dropped). The session needs >= 20 engaged and >= 20 disengaged trials.
2. Features X: one spike count per unit in [-0.4, -0.1] s before stimulus onset,
   square-root transformed (makes Poisson-like counts closer to equal-variance).
3. Covariates Z: block prior (one-hot 0.2/0.5/0.8), wheel speed, left-camera
   whisker-pad motion energy, all in the same window.
4. Decoder, with nested cross-validation (5 outer folds, 3 inner folds):
   inside every training set, each unit's counts are regressed on Z (ordinary least
   squares); the same regression is applied to the test trials ("residualisation":
   we remove what block and movement can explain, using training trials only).
   The residuals are z-scored with the training mean/SD. An L2 logistic regression
   (class-weight balanced) is trained; its strength C (13 values 1e-3..1e3) is chosen
   by the inner folds; the chosen model scores the outer test fold. The test scores
   from the 5 outer folds are pooled into one ROC AUC.
5. Null: the identical pipeline on the identical neural data, but with engagement
   labels borrowed from other mice's sessions ("donor" sessions, up to 200). A donor's
   label sequence is laid over the target's trial sequence from trial 1 onward. Because
   the donor labels keep their real slow time structure, slow drift in the neural data
   can produce a null AUC above 0.5 - and then the real AUC must beat that, not 0.5.
6. Session p-value = (1 + #null >= real) / (1 + n_null).
7. Covariate-only AUC: the same decoder on Z alone (no neurons), real labels only.

Outputs (one file per session, so the run is resumable):
  results/decode/<analysis>/<eid>.parquet   one row per region
  results/decode/<analysis>/<eid>_null.npz  the null AUCs per region
  results/decode/<analysis>/sessions.csv    per-session status (appended)

Run:  .venv/bin/python -u src/decode.py --analysis primary --workers 6 [--eids ...] [--limit 10]
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
import time
import traceback
import warnings
from dataclasses import dataclass, field

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")   # one thread per worker process; parallelism is across sessions

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.exceptions import ConvergenceWarning  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
import config as C  # noqa: E402

C_GRID = np.logspace(-3, 3, 13)
N_OUTER, N_INNER = 5, 3
MAX_DONORS = 200
EXCLUDED_REGIONS = {"root", "void"}   # Beryl has no fibre-tract/ventricle acronyms among our units (checked)
AVAIL_FRAC = 0.9                      # a covariate is "available" if non-missing in > 90% of trials (prereg sec. 5)

# ----------------------------------------------------------------------------- analyses
# Each entry fixes: label source, posterior threshold, covariates, which covariates a
# session must have, null type, trial subset. Only "primary" is the pre-registered main test.
BASE_COV = ["block", "wheel_speed", "whisker_me_left"]
ANALYSES = {
    "primary": dict(labels="main", thr=0.8, cov=BASE_COV, require=["whisker_me_left"]),
    "S1_block_labels": dict(labels="block", thr=0.8, cov=BASE_COV, require=["whisker_me_left"]),
    "S3_trialnum_pupil": dict(labels="main", thr=0.8, cov=BASE_COV + ["trial_number", "pupil_diameter"],
                              require=["whisker_me_left", "pupil_diameter"]),
    "S4_thr07": dict(labels="main", thr=0.7, cov=BASE_COV, require=["whisker_me_left"]),
    "S4_thr09": dict(labels="main", thr=0.9, cov=BASE_COV, require=["whisker_me_left"]),
    # S5 (amendment A8): 50/50 block + left-likely blocks, and 50/50 block + right-likely blocks
    "S5_left": dict(labels="main", thr=0.8, cov=BASE_COV, require=["whisker_me_left"], subset="left"),
    "S5_right": dict(labels="main", thr=0.8, cov=BASE_COV, require=["whisker_me_left"], subset="right"),
    "S6_pseudo_null": dict(labels="main", thr=0.8, cov=BASE_COV, require=["whisker_me_left"], null="pseudo"),
    "S7_k4": dict(labels="k4", thr=0.8, cov=BASE_COV, require=["whisker_me_left"]),
    "S9_right_me_licks": dict(labels="main", thr=0.8, cov=BASE_COV + ["whisker_me_right", "lick_count"],
                              require=["whisker_me_left", "whisker_me_right", "lick_count"]),
    "S10_wheel_only": dict(labels="main", thr=0.8, cov=["block", "wheel_speed"], require=[]),
    # A10 / A10-list: primary pipeline, but each "region" is one pooled coarse label (union of its Beryl
    # children, from results/region_pooling_A10.csv). Used only for the H3 comparison with Steinmetz.
    "A10_pooled": dict(labels="main", thr=0.8, cov=BASE_COV, require=["whisker_me_left"], regions="a10_pools"),
}


@dataclass
class Spec:
    name: str
    labels: str
    thr: float
    cov: list
    require: list
    null: str = "donor"
    subset: str | None = None
    regions: str = "beryl"            # "beryl" (default) or "a10_pools" (amendment A10)
    min_trials: int = C.MIN_TRIALS_PER_STATE
    extra: dict = field(default_factory=dict)


def get_spec(name: str) -> Spec:
    return Spec(name=name, **ANALYSES[name])


# ----------------------------------------------------------------------------- labels
def load_label_table(source: str) -> pd.DataFrame:
    """Per-trial table eid, subject, trial, stimOn_times, probabilityLeft, p (= P(engaged)), sorted."""
    main = pd.read_parquet(C.RESULTS / "glmhmm_states.parquet",
                           columns=["eid", "subject", "trial", "stimOn_times", "probabilityLeft", "p_engaged",
                                    "stimulus", "contrastLeft", "contrastRight", "choice", "feedbackType"])
    if source == "main":
        main["p"] = main["p_engaged"]
    elif source == "block":
        b = pd.read_parquet(C.RESULTS / "glmhmm_states_block.parquet", columns=["eid", "trial", "p_engaged"])
        main = main.drop(columns="p_engaged").merge(b, on=["eid", "trial"], how="inner")
        main["p"] = main["p_engaged"]
    elif source == "k4":
        k = pd.read_parquet(C.RESULTS / "glmhmm_states_k4.parquet", columns=["eid", "trial", "p_engaged_k4"])
        main = main.merge(k, on=["eid", "trial"], how="inner")
        main["p"] = main["p_engaged_k4"]
    else:
        raise ValueError(source)
    return main.sort_values(["eid", "trial"]).reset_index(drop=True)


def label_codes(p: np.ndarray, thr: float) -> np.ndarray:
    """1 = engaged (p > thr), 0 = disengaged (p < 1 - thr), -1 = unlabelled."""
    lab = np.full(len(p), -1, dtype=np.int8)
    lab[p > thr] = 1
    lab[p < 1 - thr] = 0
    return lab


# ----------------------------------------------------------------------------- decoder
def _prep(Xtr, Xte, Ztr, Zte):
    """Residualise X on Z (OLS fitted on training rows only), then z-score with training stats."""
    if Ztr is not None:
        A = np.column_stack([np.ones(len(Ztr)), Ztr])
        B = np.column_stack([np.ones(len(Zte)), Zte])
        beta, *_ = np.linalg.lstsq(A, Xtr, rcond=None)
        Xtr = Xtr - A @ beta
        Xte = Xte - B @ beta
    mu = Xtr.mean(0)
    sd = Xtr.std(0)
    sd[sd < 1e-9] = 1.0
    return (Xtr - mu) / sd, (Xte - mu) / sd


def _fit_path(Xtr, ytr):
    """Fit the logistic model for every C in C_GRID (warm-started from small to large C).
    Returns list of fitted (coef, intercept)."""
    m = LogisticRegression(C=C_GRID[0], class_weight="balanced", max_iter=2000, warm_start=True)
    out = []
    for c in C_GRID:
        m.set_params(C=c)
        m.fit(Xtr, ytr)
        out.append((m.coef_.ravel().copy(), float(m.intercept_[0])))
    return out


def nested_cv_auc(X, y, Z=None, seed=0, return_detail=False):
    """Nested-CV ROC AUC. X: (n, d) features (already sqrt), Z: (n, q) covariates or None, y: 0/1.
    Everything data-dependent (residualisation, z-scoring, C choice, weights) is fitted on
    training rows only; the outer test rows are touched once, for scoring."""
    y = np.asarray(y).astype(int)
    outer = StratifiedKFold(N_OUTER, shuffle=True, random_state=seed)
    scores = np.full(len(y), np.nan)
    chosen = []
    for tr, te in outer.split(X, y):
        assert not np.intersect1d(tr, te).size
        inner = StratifiedKFold(N_INNER, shuffle=True, random_state=seed + 1)
        inner_auc = np.zeros(len(C_GRID))
        for itr, ite in inner.split(X[tr], y[tr]):
            a, b = tr[itr], tr[ite]
            assert not np.intersect1d(a, b).size and np.isin(b, te).sum() == 0
            Xa, Xb = _prep(X[a], X[b], None if Z is None else Z[a], None if Z is None else Z[b])
            for k, (w, w0) in enumerate(_fit_path(Xa, y[a])):
                inner_auc[k] += roc_auc_score(y[b], Xb @ w + w0) / N_INNER
        kbest = int(np.argmax(inner_auc))          # ties -> smallest C (strongest regularisation)
        Xtr, Xte = _prep(X[tr], X[te], None if Z is None else Z[tr], None if Z is None else Z[te])
        m = LogisticRegression(C=C_GRID[kbest], class_weight="balanced", max_iter=2000).fit(Xtr, y[tr])
        scores[te] = m.decision_function(Xte)
        chosen.append(C_GRID[kbest])
    auc = roc_auc_score(y, scores)
    return (auc, scores, chosen) if return_detail else auc


# ----------------------------------------------------------------------------- session data
def covariate_matrix(cov: pd.DataFrame, names: list) -> np.ndarray:
    cols = []
    for n in names:
        if n == "block":
            bp = cov["block_prior"].round(1).to_numpy()
            cols += [(bp == 0.2).astype(float), (bp == 0.8).astype(float)]   # 0.5 = reference level
        else:
            cols.append(cov[n].to_numpy(float))
    return np.column_stack(cols)


_A10 = {}


def a10_pools() -> dict:
    """Coarse label -> set of Beryl regions pooled into it (A10-list, smallest-pool rule applied)."""
    if not _A10:
        t = pd.read_csv(C.RESULTS / "region_pooling_A10.csv")
        t = t[t["kind"] == "coarse (above Beryl)"]
        _A10.update({r.coarse_label: set(str(r.beryl_children).split()) for r in t.itertuples()})
    return _A10


def load_session(eid: str, lab_tab: pd.DataFrame, spec: Spec):
    """Return dict with per-trial arrays aligned to the session's GLM-HMM trial sequence,
    or (None, reason)."""
    f = C.IBL_FEATURES_DIR
    seq = lab_tab[lab_tab.eid == eid]
    if seq.empty:
        return None, "no GLM-HMM trials"
    z = np.load(f / f"{eid}_spikecounts.npz")
    counts, ctrial = z["counts"], z["trial"]
    units = pd.read_parquet(f / f"{eid}_units.parquet")
    cov = pd.read_parquet(f / f"{eid}_covariates.parquet")
    trials = pd.read_parquet(C.IBL_TRIALS_DIR / f"{eid}.parquet", columns=["trial", "stimOn_times",
                                                                             "firstMovement_times"])
    # session-level covariate availability (computed over all trials of the session)
    for n in spec.require:
        if cov[n].notna().mean() <= AVAIL_FRAC:
            return None, f"covariate {n} not available (non-missing {cov[n].notna().mean():.2f})"
    tr = seq["trial"].to_numpy()
    cov_i = cov.set_index("trial").reindex(tr)
    trl = trials.set_index("trial").reindex(tr)
    row = pd.Series(np.arange(len(ctrial)), index=ctrial).reindex(tr).to_numpy()
    Z = covariate_matrix(cov_i, spec.cov)
    so = trl["stimOn_times"].to_numpy(float)
    fm = trl["firstMovement_times"].to_numpy(float)
    move_in_win = (fm >= so + C.PRESTIM_WINDOW[0]) & (fm <= so + C.PRESTIM_WINDOW[1])
    valid = np.isfinite(so) & ~move_in_win & np.isfinite(Z).all(1) & ~np.isnan(row)
    if spec.subset is not None:                       # S5 (amendment A8)
        pl = seq["probabilityLeft"].to_numpy(float)
        side = 0.8 if spec.subset == "left" else 0.2
        valid &= np.isclose(pl, 0.5) | np.isclose(pl, side)
    X_all = np.full((len(tr), counts.shape[1]), np.nan)
    ok = ~np.isnan(row)
    X_all[ok] = counts[row[ok].astype(int)]
    regions = {}
    keep = ~units["beryl"].isin(EXCLUDED_REGIONS)
    if spec.regions == "a10_pools":
        for label, kids in a10_pools().items():
            cols = np.flatnonzero(units["beryl"].isin(kids).to_numpy())
            if len(cols) >= C.MIN_UNITS_PER_REGION:
                regions[label] = cols
    else:
        for reg, idx in units[keep].groupby("beryl").groups.items():
            cols = units.index.get_indexer(idx)
            if len(cols) >= C.MIN_UNITS_PER_REGION:
                regions[reg] = cols
    return dict(eid=eid, subject=seq["subject"].iat[0], T=len(tr), trial=tr, p=seq["p"].to_numpy(),
                stimulus=seq["stimulus"].to_numpy(float),
                stim_right=seq["contrastRight"].notna().to_numpy() & seq["contrastLeft"].isna().to_numpy(),
                valid=valid, n_move_excl=int(move_in_win.sum()), Z=Z, X=np.sqrt(X_all), regions=regions,
                n_units_total=int(keep.sum())), None


# ----------------------------------------------------------------------------- donors
def donor_pool(lab_tab: pd.DataFrame, spec: Spec) -> dict:
    """Behaviourally qualifying sessions (>= 20/20 labelled trials) -> (subject, label sequence)."""
    pool = {}
    for eid, g in lab_tab.groupby("eid", sort=True):
        lab = label_codes(g["p"].to_numpy(), spec.thr)
        if (lab == 1).sum() >= spec.min_trials and (lab == 0).sum() >= spec.min_trials:
            pool[eid] = (g["subject"].iat[0], lab)
    return pool


def pick_donors(sess: dict, use: np.ndarray, pool: dict, spec: Spec):
    """Donor sessions for the target: other mouse, >= as many trials, truncated labels meet
    20/20 on the target's usable trials. Up to MAX_DONORS, chosen at random (seeded by eid)."""
    T = sess["T"]
    cands = []
    for eid, (subj, lab) in pool.items():
        if subj == sess["subject"] or eid == sess["eid"] or len(lab) < T:
            continue
        d = lab[:T][use]
        if (d == 1).sum() >= spec.min_trials and (d == 0).sum() >= spec.min_trials:
            cands.append(eid)
    rng = np.random.default_rng(int(hashlib.sha1(sess["eid"].encode()).hexdigest()[:8], 16))
    if len(cands) > MAX_DONORS:
        cands = sorted(rng.choice(cands, MAX_DONORS, replace=False).tolist())
    return cands


# ----------------------------------------------------------------------------- S6 pseudo-sessions
_MOUSE = {}


def mouse_model(subject):
    """Per-mouse GLM-HMM (main design) from results/glmhmm_per_mouse.csv, states ordered
    (engaged, biased-left, biased-right). The initial-state distribution was not saved, so the
    stationary distribution of A is used (amendment A9)."""
    if not _MOUSE:
        pm = pd.read_csv(C.RESULTS / "glmhmm_per_mouse.csv").set_index("subject")
        for subj, r in pm.iterrows():
            W = np.array([[r[f"w_{st}_{inp}"] for inp in ("stimulus", "prev_choice", "wsls", "bias")]
                          for st in ("eng", "bl", "br")])
            A = np.array([[r[f"A_{a}{b}"] for b in range(3)] for a in range(3)])
            ev, evec = np.linalg.eig(A.T)
            pi = np.real(evec[:, np.argmin(np.abs(ev - 1))]); pi = pi / pi.sum()
            _MOUSE[subj] = (W, A, pi)
    return _MOUSE[subject]


def simulate_choices(W, A, pi, stimulus, stim_right, n, rng):
    """Run the GLM-HMM forward n times on the real stimulus sequence. prev_choice and wsls are
    built from the simulated choices and simulated feedback (correct = choice on stimulus side).
    Returns y (n, T): 1 = rightward."""
    T = len(stimulus)
    y = np.zeros((n, T))
    z = np.array([rng.choice(3, p=pi) for _ in range(n)])
    prev_c = np.zeros(n); prev_fb = np.zeros(n)
    cumA = np.cumsum(A, 1)
    for t in range(T):
        if t > 0:
            u = rng.random(n)
            z = np.minimum((u[:, None] > cumA[z]).sum(1), 2)
        x = np.column_stack([np.full(n, stimulus[t]), prev_c, prev_c * prev_fb, np.ones(n)])
        eta = (x * W[z]).sum(1)
        yt = (rng.random(n) < 1 / (1 + np.exp(-eta))).astype(float)
        y[:, t] = yt
        c = 2 * yt - 1
        prev_fb = np.where((yt == 1) == stim_right[t], 1.0, -1.0)
        prev_c = c
    return y


def pseudo_session_labels(sess, use, spec, n_max=MAX_DONORS, max_tries=10):
    """Up to n_max pseudo-label sequences for the target session that meet 20/20 on its usable trials.
    Each: simulate choices from the mouse's own GLM-HMM on the real stimuli, then label them with the
    same model's posterior and the same threshold as the real labels."""
    from glmhmm_core import GLMHMM, Batch
    W, A, pi = mouse_model(sess["subject"])
    m = GLMHMM(3, 4, C.GLMHMM_PRIOR_SIGMA, C.GLMHMM_DIRICHLET_ALPHA, W=W, A=A, pi=pi)
    rng = np.random.default_rng(int(hashlib.sha1(("pseudo" + sess["eid"]).encode()).hexdigest()[:8], 16))
    out = []
    for _ in range(max_tries):
        ys = simulate_choices(W, A, pi, sess["stimulus"], sess["stim_right"], n_max, rng)
        X = np.empty((n_max, len(sess["stimulus"]), 4))
        X[:, :, 0] = sess["stimulus"]
        c = 2 * ys - 1
        fb = np.where((ys == 1) == sess["stim_right"][None, :], 1.0, -1.0)
        X[:, 0, 1:3] = 0.0
        X[:, 1:, 1] = c[:, :-1]
        X[:, 1:, 2] = (c * fb)[:, :-1]
        X[:, :, 3] = 1.0
        gamma, _ = m.posteriors(Batch(X, ys, np.ones(ys.shape, bool)))
        for g in gamma[:, :, 0]:
            lab = label_codes(g, spec.thr)
            d = lab[use]
            if (d == 1).sum() >= spec.min_trials and (d == 0).sum() >= spec.min_trials:
                out.append(lab)
                if len(out) == n_max:
                    return out
    return out


# ----------------------------------------------------------------------------- one session
def run_session(eid: str, spec: Spec, lab_tab: pd.DataFrame, pool: dict, out_dir, max_null=None):
    t0 = time.time()
    sess, why = load_session(eid, lab_tab, spec)
    if sess is None:
        return dict(eid=eid, status="skipped", reason=why)
    lab = label_codes(sess["p"], spec.thr)
    use = sess["valid"]                                   # usable trials (label-independent)
    real = use & (lab >= 0)
    n_eng, n_dis = int((lab[real] == 1).sum()), int((lab[real] == 0).sum())
    info = dict(eid=eid, subject=sess["subject"], T=sess["T"], n_usable=int(use.sum()), n_eng=n_eng,
                n_dis=n_dis, n_move_excl=sess["n_move_excl"], n_regions=len(sess["regions"]))
    if n_eng < spec.min_trials or n_dis < spec.min_trials:
        return dict(info, status="skipped", reason="fewer than 20 engaged / 20 disengaged usable trials")
    if not sess["regions"]:
        return dict(info, status="skipped", reason="no region with >= 5 good units")
    seed = C.RANDOM_SEED
    Z, X = sess["Z"], sess["X"]
    donor_masks = []
    if spec.null == "pseudo":                        # S6: generative pseudo-sessions (amendment A9)
        null_labels = pseudo_session_labels(sess, use, spec, n_max=MAX_DONORS if max_null is None else max_null)
        donors = [f"pseudo{i}" for i in range(len(null_labels))]
    else:
        donors = pick_donors(sess, use, pool, spec)
        if max_null is not None:
            donors = donors[:max_null]
        null_labels = [pool[d][1][:sess["T"]] for d in donors]
    for dl in null_labels:
        m = use & (dl >= 0)
        donor_masks.append((m, dl[m]))
    # covariate-only AUC (same for all regions of the session)
    cov_auc = nested_cv_auc(Z[real], lab[real], None, seed=seed)
    rows, nulls = [], {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        for reg, cols in sorted(sess["regions"].items()):
            Xr = X[:, cols]
            auc, _, chosen = nested_cv_auc(Xr[real], lab[real], Z[real], seed=seed, return_detail=True)
            null = np.array([nested_cv_auc(Xr[m], y, Z[m], seed=seed) for m, y in donor_masks])
            nulls[reg] = null
            n_null = len(null)
            rows.append(dict(eid=eid, subject=sess["subject"], region=reg, n_units=len(cols),
                             n_trials=int(real.sum()), n_eng=n_eng, n_dis=n_dis, auc=auc,
                             cov_only_auc=cov_auc, median_C=float(np.median(chosen)), n_null=n_null,
                             null_median=float(np.median(null)) if n_null else np.nan,
                             null_mean=float(null.mean()) if n_null else np.nan,
                             null_sd=float(null.std()) if n_null else np.nan,
                             p=(1 + (null >= auc).sum()) / (1 + n_null),
                             effect=auc - (float(np.median(null)) if n_null else np.nan)))
    pd.DataFrame(rows).to_parquet(out_dir / f"{eid}.parquet", index=False)
    np.savez_compressed(out_dir / f"{eid}_null.npz", donors=np.array(donors), **{f"null__{k}": v for k, v in
                                                                                   nulls.items()})
    return dict(info, status="done", n_donors=len(donors), seconds=round(time.time() - t0, 1))


# ----------------------------------------------------------------------------- driver
_G = {}
LOG_COLS = ["eid", "subject", "status", "reason", "T", "n_usable", "n_eng", "n_dis", "n_move_excl", "n_regions",
            "n_donors", "seconds", "traceback"]


def _init(spec_name, max_null):
    spec = get_spec(spec_name)
    lab_tab = load_label_table(spec.labels)
    _G.update(spec=spec, lab_tab=lab_tab, pool=donor_pool(lab_tab, spec), max_null=max_null,
              out=C.RESULTS / "decode" / spec_name)


def _work(eid):
    try:
        return run_session(eid, _G["spec"], _G["lab_tab"], _G["pool"], _G["out"], _G["max_null"])
    except Exception as e:  # record and continue
        return dict(eid=eid, status="error", reason=f"{type(e).__name__}: {e}",
                    traceback=traceback.format_exc()[-1500:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--analysis", default="primary", choices=list(ANALYSES))
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--eids", nargs="*")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--max-null", type=int, help="testing only: cap the number of donors")
    ap.add_argument("--out-suffix", default="", help="testing only: write to results/decode/<analysis><suffix>")
    a = ap.parse_args()
    name = a.analysis
    out = C.RESULTS / "decode" / (name + a.out_suffix)
    out.mkdir(parents=True, exist_ok=True)
    lab = pd.read_parquet(C.RESULTS / "glmhmm_states.parquet", columns=["eid"])
    eids = a.eids or sorted(lab.eid.unique())
    eids = [e for e in eids if not (out / f"{e}.parquet").exists()]
    log = out / "sessions.csv"
    if log.exists():   # sessions already skipped for a data reason are not retried
        prev = pd.read_csv(log)
        skipped = set(prev.loc[prev.status == "skipped", "eid"])
        eids = [e for e in eids if e not in skipped]
    if a.limit:
        eids = eids[:a.limit]
    print(f"{time.strftime('%F %T')} analysis={name} sessions to run={len(eids)} workers={a.workers} -> {out}",
          flush=True)
    import multiprocessing as mp

    def _init_out():
        _init(name, a.max_null)
        _G["out"] = out
    ctx = mp.get_context("fork")
    t0 = time.time()
    with ctx.Pool(a.workers, initializer=_init_out) as pool:
        for i, r in enumerate(pool.imap_unordered(_work, eids), 1):
            pd.DataFrame([r]).reindex(columns=LOG_COLS).to_csv(log, mode="a", header=not log.exists(),
                                                               index=False)
            el = time.time() - t0
            print(f"{time.strftime('%F %T')} [{i}/{len(eids)}] {r['eid']} {r['status']} "
                  f"{r.get('reason', '')} {r.get('n_regions', '')} regions {r.get('seconds', '')}s "
                  f"eta {el / i * (len(eids) - i) / 3600:.1f} h", flush=True)
    print(f"{time.strftime('%F %T')} finished", flush=True)


if __name__ == "__main__":
    main()
