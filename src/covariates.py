"""T2.2: per-trial nuisance covariates for the IBL sessions (pre-stimulus window).

Why covariates?  A region might "predict engagement" only because a disengaged
mouse fidgets more, or because the block prior differs between states. The
decoder (Phase 3, not run yet) must show that neural activity predicts the
engagement state *beyond* these variables. All values are computed in the same
pre-stimulus window as the spike counts (config.PRESTIM_WINDOW, relative to
stimulus onset), so they describe the same moment in time.

Columns (one row per trial; `trial` matches the trials table index):
  block_prior      : probabilityLeft of the block (0.2 / 0.5 / 0.8). This is the true block,
                     not the mouse's estimate of it.
  trial_number     : trial index in the session (slow drifts such as satiety/fatigue)
  wheel_speed      : total absolute wheel movement in the window / window length (rad/s).
                     The wheel position is logged at encoder events, so the sum of |steps|
                     is the distance the wheel actually turned.
  whisker_me_left/right : mean motion energy in the whisker-pad ROI of the left/right camera
                     (how much the face moved in the window; NaN if video missing/failed QC)
  lick_count       : number of licks detected in the window
  pupil_diameter   : mean smoothed pupil diameter (left camera). We store it but do NOT
                     plan to regress it out in the main analysis, because pupil-linked arousal
                     may be part of what "engagement" is. This is a pre-registration decision
                     for the student.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import config as C  # noqa: E402


def _window_mean(times, values, t0, t1):
    """Mean of `values` sampled at `times` inside each [t0, t1) window (NaN if no samples)."""
    i0 = np.searchsorted(times, t0); i1 = np.searchsorted(times, t1)
    cs = np.concatenate([[0], np.nancumsum(values)])
    cn = np.concatenate([[0], np.cumsum(~np.isnan(values))])   # count only non-NaN samples
    n = (cn[i1] - cn[i0]).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, (cs[i1] - cs[i0]) / n, np.nan)


def _latest(load, *args, **kwargs):
    """Call one.load_dataset / one.load_object; if ONE finds the file in several revision
    folders with none flagged as default (ALFMultipleRevisionsFound), load the latest one."""
    import re
    from one.alf.exceptions import ALFMultipleRevisionsFound
    try:
        return load(*args, **kwargs)
    except ALFMultipleRevisionsFound as e:
        revs = re.findall(r"\d{4}-\d{2}-\d{2}", str(e))
        if not revs:
            raise
        return load(*args, revision=max(revs), **kwargs)


def _try(fn, default=None):
    try:
        return fn()
    except Exception as e:  # missing dataset -> NaN column, but keep the reason
        return default if default is not None else e


def session_covariates(one, eid, trials: pd.DataFrame, window=C.PRESTIM_WINDOW) -> tuple[pd.DataFrame, dict]:
    t0 = trials["stimOn_times"].to_numpy() + window[0]
    t1 = trials["stimOn_times"].to_numpy() + window[1]
    dur = window[1] - window[0]
    cov = pd.DataFrame({"trial": trials["trial"].to_numpy(),
                        "block_prior": trials["probabilityLeft"].to_numpy(),
                        "trial_number": trials["trial"].to_numpy()})
    notes = {}

    # wheel
    w = _try(lambda: _latest(one.load_object, eid, "wheel", collection="alf"))
    if isinstance(w, Exception):
        cov["wheel_speed"] = np.nan; notes["wheel"] = repr(w)
    else:
        ts, pos = np.asarray(w["timestamps"]), np.asarray(w["position"])
        step = np.abs(np.diff(pos, prepend=pos[0]))
        i0, i1 = np.searchsorted(ts, t0), np.searchsorted(ts, t1)
        cs = np.concatenate([[0], np.cumsum(step)])
        cov["wheel_speed"] = (cs[i1] - cs[i0]) / dur

    # whisker-pad motion energy, both side cameras
    for side in ("left", "right"):
        def load_me(side=side):
            me = _latest(one.load_dataset, eid, f"{side}Camera.ROIMotionEnergy.npy", collection="alf")
            tt = _latest(one.load_dataset, eid, f"_ibl_{side}Camera.times.npy", collection="alf")
            n = min(len(me), len(tt))  # occasionally off by a few frames
            if abs(len(me) - len(tt)) > 10:
                raise ValueError(f"{side} ME/times length mismatch {len(me)} vs {len(tt)}")
            return _window_mean(tt[:n], me[:n].astype(float), t0, t1)
        r = _try(load_me)
        if isinstance(r, Exception):
            cov[f"whisker_me_{side}"] = np.nan; notes[f"whisker_me_{side}"] = repr(r)
        else:
            cov[f"whisker_me_{side}"] = r

    # licks
    r = _try(lambda: _latest(one.load_dataset, eid, "licks.times.npy", collection="alf"))
    if isinstance(r, Exception):
        cov["lick_count"] = np.nan; notes["licks"] = repr(r)
    else:
        lt = np.sort(np.asarray(r))
        cov["lick_count"] = np.searchsorted(lt, t1) - np.searchsorted(lt, t0)

    # pupil (stored, not used as a regressor by default)
    def load_pupil():
        feat = _latest(one.load_dataset, eid, "_ibl_leftCamera.features.pqt", collection="alf")
        tt = _latest(one.load_dataset, eid, "_ibl_leftCamera.times.npy", collection="alf")
        col = "pupilDiameter_smooth" if "pupilDiameter_smooth" in feat else feat.columns[0]
        v = feat[col].to_numpy(float); n = min(len(v), len(tt))
        if abs(len(v) - len(tt)) > 10:
            raise ValueError(f"pupil/times length mismatch {len(v)} vs {len(tt)}")
        return _window_mean(tt[:n], v[:n], t0, t1)
    r = _try(load_pupil)
    if isinstance(r, Exception):
        cov["pupil_diameter"] = np.nan; notes["pupil"] = repr(r)
    else:
        cov["pupil_diameter"] = r
    return cov, notes


def main(eids):
    from ibl_sessions import connect
    one = connect()
    for eid in eids:
        tr = pd.read_parquet(C.IBL_TRIALS_DIR / f"{eid}.parquet")
        cov, notes = session_covariates(one, eid, tr)
        cov.to_parquet(C.IBL_FEATURES_DIR / f"{eid}_covariates.parquet")
        print(eid, cov.shape, "missing:", notes or "none")
        print(cov.describe().T[["count", "mean", "50%"]].round(3))


if __name__ == "__main__":
    main(sys.argv[1:])
