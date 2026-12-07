"""Batch driver for Phase 2: cache pre-stimulus spike counts + covariates for all BWM sessions.

FEATURES ONLY. This script never loads engagement labels and never decodes anything
(pre-registration gate).

* Resumable: a session is skipped when both <eid>_spikecounts.npz and
  <eid>_covariates.parquet already exist in data/ibl/features/.
* One session at a time (sequential downloads, to avoid HTTP 429 rate limits);
  a 429 / connection error is retried after a pause.
* Raw spike files and large covariate source files (wheel, camera) are deleted after
  each session (success or failure), so the ONE cache does not grow (~45 MB/session otherwise).
* Failures are appended to data/ibl/features_failures.csv (eid, time, error).
* Stops by itself if free disk space drops below MIN_FREE_GB.

Run detached (see notes/plan_changes.md for the exact command):
  nohup caffeinate -i .venv/bin/python -u src/run_features.py > results/spikes_run.log 2>&1 &
"""
from __future__ import annotations

import csv
import os
import shutil
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

import certifi

os.environ.setdefault("SSL_CERT_FILE", certifi.where())   # python.org Python lacks a CA bundle
os.environ.setdefault("TQDM_DISABLE", "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
import config as C  # noqa: E402
from covariates import session_covariates  # noqa: E402
from ibl_sessions import connect  # noqa: E402
from spikes import BWM_SPIKESORT_REVISION, choose_revision, session_features  # noqa: E402

MIN_FREE_GB = 15
FAIL_CSV = C.IBL_DIR / "features_failures.csv"          # real failures (no features saved)
MISSING_CSV = C.IBL_DIR / "features_missing_covariates.csv"  # features saved, some covariate data absent on server
NEEDED = ["spikes.times", "spikes.clusters", "clusters.metrics", "clusters.channels", "channels.brainLocationIds_ccf_2017"]
RETRIES = 3
RAW_PATTERNS = ["spikes.*.npy", "_ibl_wheel.*.npy", "*Camera.ROIMotionEnergy.npy", "_ibl_*Camera.times.npy",
                "_ibl_*Camera.features.pqt"]


def free_gb():
    return shutil.disk_usage(C.DATA).free / 1e9


def cleanup_raw(one, eid):
    """Delete downloaded raw spike arrays of this session from the ONE cache."""
    try:
        sess_dir = Path(one.eid2path(eid))
    except Exception:
        sess_dir = None
    if sess_dir is None or not sess_dir.exists():
        return 0
    n = 0
    # spike arrays (0.1-1 GB per probe) and the large covariate sources (~45 MB/session:
    # wheel, camera motion energy + timestamps, pupil features). Small files are kept.
    for pat in RAW_PATTERNS:
        for p in sess_dir.rglob(pat):
            p.unlink(); n += 1
    return n


def log_failure(eid, err, path=FAIL_CSV):
    new = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["eid", "time", "error"])
        w.writerow([eid, datetime.now().isoformat(timespec="seconds"), err])


def revision_loaded_without_pin(one, eid, coll, name):
    """Which revision ONE gave when no revision was requested (the round-1 code):
    the dataset flagged default_revision, or the only one."""
    import re
    det = one.list_datasets(eid, collection=coll, details=True).reset_index()
    rows = det[det.rel_path.str.split("/").str[-1].str.startswith(name + ".")]
    if "default_revision" in rows and rows.default_revision.sum() == 1:
        rows = rows[rows.default_revision]
    revs = {(re.search(r"#([^#]+)#", rp).group(1) if "#" in rp else "") for rp in rows.rel_path}
    return revs.pop() if len(revs) == 1 else None


def audit_old_cache(one):
    """Sessions cached before the revision fix have no 'revision' column. Keep one only if
    every spike-sorting file it used came from the revision the fixed code would choose;
    otherwise delete its spike features so they are recomputed."""
    for uf in sorted(C.IBL_FEATURES_DIR.glob("*_units.parquet")):
        u = pd.read_parquet(uf)
        if "revision" in u.columns:
            continue
        eid = uf.name.replace("_units.parquet", "")
        ok, revs = True, {}
        try:
            for coll in u.collection.unique():
                want = choose_revision(one, eid, coll)
                got = {n: revision_loaded_without_pin(one, eid, coll, n) for n in NEEDED}
                revs[coll] = want
                if any(g != want for g in got.values()):
                    ok = False
                    print(f"  audit {eid}: {coll} loaded {got}, should be {want} -> recompute", flush=True)
        except Exception as e:
            ok = False
            print(f"  audit {eid}: could not verify ({e!r}) -> recompute", flush=True)
        if ok:
            u["revision"] = u.collection.map(revs)
            u.to_parquet(uf)
        else:
            for f in (uf, C.IBL_FEATURES_DIR / f"{eid}_spikecounts.npz"):
                f.unlink(missing_ok=True)


def done(eid):
    return ((C.IBL_FEATURES_DIR / f"{eid}_spikecounts.npz").exists()
            and (C.IBL_FEATURES_DIR / f"{eid}_covariates.parquet").exists())


def main(only=None, audit=True):
    sessions = pd.read_csv(C.IBL_DIR / "bwm_sessions.csv")
    if only:
        sessions = sessions[sessions.eid.isin(only)]
    todo = [e for e in sessions.eid if not done(e)]
    print(f"[{datetime.now():%Y-%m-%d %H:%M}] {len(sessions)} sessions, {len(sessions) - len(todo)} already cached, "
          f"{len(todo)} to do; free disk {free_gb():.1f} GB", flush=True)
    one = connect()
    if audit:
        audit_old_cache(one)
    todo = [e for e in sessions.eid if not done(e)]
    print(f"after revision audit: {len(todo)} sessions to do", flush=True)
    for i, eid in enumerate(todo):
        if free_gb() < MIN_FREE_GB:
            print(f"STOP: free disk {free_gb():.1f} GB < {MIN_FREE_GB} GB", flush=True)
            break
        t0 = time.time()
        tr = pd.read_parquet(C.IBL_TRIALS_DIR / f"{eid}.parquet")
        for attempt in range(1, RETRIES + 1):
            try:
                if not (C.IBL_FEATURES_DIR / f"{eid}_spikecounts.npz").exists():
                    counts, units = session_features(one, eid, tr, delete_raw=False)
                    units.to_parquet(C.IBL_FEATURES_DIR / f"{eid}_units.parquet")
                    np.savez_compressed(C.IBL_FEATURES_DIR / f"{eid}_spikecounts.npz", counts=counts,
                                        trial=tr["trial"].to_numpy(), window=np.array(C.PRESTIM_WINDOW),
                                        revisions=np.array(sorted(set(units.collection + "@" + units.revision))
                                                           if len(units) else []))
                if not (C.IBL_FEATURES_DIR / f"{eid}_covariates.parquet").exists():
                    cov, notes = session_covariates(one, eid, tr)
                    cov.to_parquet(C.IBL_FEATURES_DIR / f"{eid}_covariates.parquet")
                    if notes:
                        log_failure(eid, repr(notes), MISSING_CSV)
                n_units = np.load(C.IBL_FEATURES_DIR / f"{eid}_spikecounts.npz")["counts"].shape[1]
                print(f"[{datetime.now():%H:%M}] {i + 1}/{len(todo)} {eid} OK: {len(tr)} trials, {n_units} good units, "
                      f"{time.time() - t0:.0f}s, free {free_gb():.1f} GB", flush=True)
                break
            except Exception as e:
                msg = repr(e)
                transient = any(s in msg for s in ("429", "Timeout", "Connection", "RemoteDisconnected", "SSLError"))
                if transient and attempt < RETRIES:
                    print(f"  retry {attempt} after transient error: {msg[:120]}", flush=True)
                    time.sleep(60 * attempt)
                    continue
                print(f"[{datetime.now():%H:%M}] {i + 1}/{len(todo)} {eid} FAILED: {msg[:200]}", flush=True)
                log_failure(eid, msg + " | " + traceback.format_exc(limit=2).replace("\n", " "))
                break
            finally:
                cleanup_raw(one, eid)
    n_done = sum(done(e) for e in sessions.eid)
    feat_mb = sum(f.stat().st_size for f in C.IBL_FEATURES_DIR.glob("*")) / 1e6
    print(f"[{datetime.now():%Y-%m-%d %H:%M}] finished pass: {n_done}/{len(sessions)} sessions cached, "
          f"features {feat_mb:.0f} MB", flush=True)


if __name__ == "__main__":
    # optional: --eids <eid> ... to process only these sessions (used for testing; skips the audit)
    if "--eids" in sys.argv:
        main(only=sys.argv[sys.argv.index("--eids") + 1:], audit=False)
    else:
        main()
