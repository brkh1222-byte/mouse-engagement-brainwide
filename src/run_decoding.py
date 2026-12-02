"""T3.1/T3.2: resumable, streaming decoding run (one session at a time).

For each included session:
  1. features: download spikes -> pre-stimulus counts -> cache (src.spikes)
  2. covariates: wheel + left-camera motion energy -> cache -> delete raw (src.covariates)
  3. decode every region with >= 10 good units, Models A and B, against the
     session-permutation null (200 donors) -> results/decoding/<eid>.parquet
A session whose result file exists is skipped, so the run can be stopped and
restarted at any time. Memory stays small (one session in RAM).

BLINDNESS GUARD: the real-data run refuses to start unless
preregistration/prereg.md is committed in git. `--simulate` runs the same
code path on synthetic sessions and needs no guard.

Run (after the pre-registration is committed). Stage 1 downloads and caches features
(network-bound, a few workers, each with its own download directory); stage 2 decodes the
cached sessions with a pool of processes and can run at the same time:
  caffeinate -i nice -n 10 .venv/bin/python -m src.run_decoding --stage fetch --worker 0 --n-workers 3 &
  ... (workers 1 and 2)
  caffeinate -i nice -n 10 .venv/bin/python -m src.run_decoding --stage decode --n-procs 7 --wait &
Seeds are fixed per session, so the number of workers does not change any result.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

from src import config as C
from src import covariates as CV
from src import decode as D

OUT = C.RESULTS / "decoding"


def prereg_committed() -> bool:
    r = subprocess.run(["git", "log", "--oneline", "--", "preregistration/prereg.md"],
                       cwd=C.ROOT, capture_output=True, text=True)
    clean = subprocess.run(["git", "status", "--porcelain", "--", "preregistration/prereg.md"],
                           cwd=C.ROOT, capture_output=True, text=True)
    return bool(r.stdout.strip()) and not clean.stdout.strip()


def session_seed(eid: str) -> int:
    return C.SEED + zlib.crc32(eid.encode())


def decode_session(eid: str, subject: str, regions: dict[str, np.ndarray], labels: np.ndarray,
                   cov: pd.DataFrame, usable: np.ndarray, donor_labels: dict[str, np.ndarray],
                   donor_subject: dict[str, str], n_null=C.N_NULL, models=("A", "B"),
                   min_donors=100) -> pd.DataFrame:
    """Decode all regions of one session. `usable` marks trials that may be used
    (finite stimulus time, no saturation, finite covariates); other trials are
    set to unlabelled for the real labels and for every null sequence."""
    rng = np.random.default_rng(session_seed(eid))
    T_use, nulls = D.session_permutation_donors(len(labels), donor_labels, subject, donor_subject,
                                                n_null, rng, min_donors=min_donors)
    z = np.where(usable, labels, -1)[:T_use]
    nulls = [np.where(usable[:T_use], n, -1) for n in nulls]
    Cv = cov[CV.PRIMARY].to_numpy()[:T_use]
    rows = []
    for region, Y in regions.items():
        Y = Y[:T_use]
        for m in models:
            t0 = time.time()
            real = D.decode_auc(Y, z, Cv, m)
            null = np.array([D.decode_auc(Y, zn, Cv, m) for zn in nulls])
            res = D.UnitResult(real, null, T_use)
            rows.append({"eid": eid, "subject": subject, "region": region, "model": m,
                         "n_units": Y.shape[1], "T_used": T_use,
                         "n_eng": int((z == 1).sum()), "n_dis": int((z == 0).sum()),
                         "auc": real, "null_median": float(np.nanmedian(null)),
                         "effect": res.effect, "p": res.p, "n_null_valid": int(np.isfinite(null).sum()),
                         "null": json.dumps(np.round(null, 4).tolist()), "seconds": time.time() - t0})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- real-data run
GUARD_MSG = ("REFUSING TO RUN: preregistration/prereg.md is not committed (or has uncommitted "
             "changes). Neural decoding before registration would break blindness.")


def _included() -> pd.DataFrame:
    incl = pd.read_csv(C.RESULTS / "inclusion_sessions.csv")
    return incl[incl["include_behaviour"]].sort_values("eid").reset_index(drop=True)


def _cov_path(eid: str) -> Path:
    return C.FEATURE_CACHE / f"{eid}.cov.parquet"


def _finished(eid: str) -> bool:
    return (OUT / f"{eid}.parquet").exists() or (OUT / f"{eid}.skip.json").exists()


def run_fetch(worker: int, n_workers: int, limit: int | None):
    """Stage 1 (network-bound): download, cache pre-stimulus counts and covariates, delete raw
    files. Each worker has its own download directory, so workers cannot delete each other's
    files. No statistic is computed here."""
    if not prereg_committed():
        sys.exit(GUARD_MSG)
    from src import spikes as SP
    from src import glmhmm as G
    incl = _included()
    trials_all = pd.read_parquet(C.IBL_AGG / "bwm_trials_2026_Q2.pqt")
    scratch = C.RAW_SCRATCH / f"w{worker}"
    scratch.mkdir(parents=True, exist_ok=True)
    one = SP.get_one(scratch)
    OUT.mkdir(parents=True, exist_ok=True)
    todo = [r["eid"] for i, r in incl.iterrows() if i % n_workers == worker][:limit]

    def have(eid):
        return _finished(eid) or (_cov_path(eid).exists() and (C.FEATURE_CACHE / f"{eid}.npz").exists())

    # A session that fails (server error, network down) is retried after a growing pause,
    # and the whole list is passed over again, so a network outage cannot empty the queue.
    for sweep in range(6):
        left = [e for e in todo if not have(e)]
        if not left:
            break
        if sweep:
            time.sleep(600)
        for eid in left:
            for attempt in range(4):
                try:
                    trials = trials_all[trials_all["eid"] == eid].reset_index(drop=True)
                    SP.session_features(one, eid, trials, cleanup=False)
                    cov = CV.session_covariates(one, eid, trials, G.session_prior_logodds(trials))
                    SP.purge_raw(scratch)
                    tmp = _cov_path(eid).with_suffix(".tmp")
                    cov.to_parquet(tmp)
                    tmp.rename(_cov_path(eid))   # atomic: the decode stage never sees a partial file
                    print(f"[fetched] {eid}", flush=True)
                    break
                except Exception as e:
                    print(f"[error] {eid} (sweep {sweep}, attempt {attempt}): {type(e).__name__}: {str(e)[:200]}",
                          flush=True)
                    SP.purge_raw(scratch)
                    time.sleep(120 * (attempt + 1))
    left = [e for e in todo if not have(e)]
    print(f"fetch worker {worker} ended: {len(todo) - len(left)} of {len(todo)} sessions fetched; "
          f"not fetched: {left}", flush=True)


_D = {}


def _decode_init():
    incl = _included()
    lab = pd.read_parquet(C.RESULTS / "glmhmm_states.parquet")
    lab = lab[lab["is_bwm"]]
    by_eid = {e: g.sort_values("trial") for e, g in lab.groupby("eid")}
    _D.update(donor_labels={e: by_eid[e]["engaged_smooth"].to_numpy() for e in incl["eid"]},
              donor_subject=dict(zip(incl["eid"], incl["subject"])),
              trials_all=pd.read_parquet(C.IBL_AGG / "bwm_trials_2026_Q2.pqt"))


def _decode_one(eid: str) -> str:
    """Stage 2 for one session, from the cached counts and covariates only."""
    from src import spikes as SP
    out, skip = OUT / f"{eid}.parquet", OUT / f"{eid}.skip.json"
    if out.exists() or skip.exists():
        return f"[have] {eid}"
    try:
        trials = _D["trials_all"][_D["trials_all"]["eid"] == eid].reset_index(drop=True)
        cov = pd.read_parquet(_cov_path(eid))
        if cov["motion"].isna().all():
            json.dump({"reason": "no usable left-camera motion energy"}, open(skip, "w"))
            return f"[skip] {eid}: no usable left-camera motion energy"
        counts, beryl = SP.load_features(eid)
        usable = (np.isfinite(trials["stimOn_times"].to_numpy())
                  & ~trials["saturation_stim_minus04_minus01"].to_numpy(bool)
                  & np.isfinite(cov[CV.PRIMARY].to_numpy()).all(1)
                  & np.isfinite(counts).all(1))
        regions = SP.region_matrices(np.nan_to_num(counts), beryl)
        lab = _D["donor_labels"][eid]
        if (lab[usable] == 1).sum() < C.MIN_LABELLED_PER_CLASS or \
           (lab[usable] == 0).sum() < C.MIN_LABELLED_PER_CLASS:
            json.dump({"reason": "fewer than 30 usable labelled trials per class"}, open(skip, "w"))
            return f"[skip] {eid}: fewer than 30 usable labelled trials per class"
        df = decode_session(eid, _D["donor_subject"][eid], regions, lab, cov, usable,
                            _D["donor_labels"], _D["donor_subject"])
        tmp = out.with_suffix(".tmp")
        df.to_parquet(tmp)
        tmp.rename(out)
        return f"[done] {eid}: {df['region'].nunique()} regions"
    except Exception as e:  # reported; retried on the next start
        return f"[error] {eid}: {type(e).__name__}: {e}"


def run_decode(n_procs: int, wait: bool):
    """Stage 2 (CPU-bound): decode every fetched session with a pool of processes. With `wait`,
    keep polling for newly fetched sessions until every included session is finished. Seeds are
    fixed per session, so the number of processes does not change any result."""
    if not prereg_committed():
        sys.exit(GUARD_MSG)
    from multiprocessing import Pool
    eids = list(_included()["eid"])
    OUT.mkdir(parents=True, exist_ok=True)
    failed: set[str] = set()
    with Pool(n_procs, initializer=_decode_init) as pool:
        while True:
            left = [e for e in eids if not _finished(e)]
            ready = [e for e in left if e not in failed and _cov_path(e).exists()
                     and (C.FEATURE_CACHE / f"{e}.npz").exists()]
            if not ready:
                if not wait or not left or set(left) <= failed:
                    break
                time.sleep(60)
                continue
            for msg in pool.imap_unordered(_decode_one, ready, chunksize=1):
                print(msg, flush=True)
                if msg.startswith("[error]"):
                    failed.add(msg.split()[1].rstrip(":"))
    left = [e for e in eids if not _finished(e)]
    print(f"decode stage ended: {len(eids) - len(left)} of {len(eids)} sessions finished, "
          f"{len(failed)} failed in this run", flush=True)


# --------------------------------------------------------------------------- simulation run
def run_simulated(n_sessions=12, n_null=20, out: Path | None = None) -> pd.DataFrame:
    from src.simulate import simulate_session
    rng = np.random.default_rng(C.SEED)
    sess = {f"sim{i:02d}": simulate_session(rng, T=int(rng.integers(450, 700))) for i in range(n_sessions)}
    donor_labels = {e: s["labels"] for e, s in sess.items()}
    donor_subject = {e: f"mouse{i}" for i, e in enumerate(sess)}
    frames = []
    for e, s in sess.items():
        usable = np.ones(len(s["labels"]), bool)
        frames.append(decode_session(e, donor_subject[e], s["regions"], s["labels"], s["cov"], usable,
                                     donor_labels, donor_subject, n_null=n_null, min_donors=6))
    df = pd.concat(frames, ignore_index=True)
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(out)
    return df


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--simulate", action="store_true")
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--n-workers", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--stage", choices=["fetch", "decode"], default=None)
    ap.add_argument("--n-procs", type=int, default=4)
    ap.add_argument("--wait", action="store_true")
    a = ap.parse_args(argv)
    if a.simulate:
        from src.aggregate import region_table
        df = run_simulated(out=C.RESULTS / "simulated" / "decoding_sim.parquet")
        print(region_table(df).to_string())
    elif a.stage == "fetch":
        run_fetch(a.worker, a.n_workers, a.limit)
    elif a.stage == "decode":
        run_decode(a.n_procs, a.wait)
    else:
        ap.error("give --simulate or --stage fetch|decode")


if __name__ == "__main__":
    main()
