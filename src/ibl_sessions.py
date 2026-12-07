"""List the IBL Brain-Wide Map (BWM) sessions and cache their trials tables.

What this does, in plain words
------------------------------
* ONE ("Open Neurophysiology Environment") is IBL's client for their database
  (Alyx) and file store. We log in with the public read-only account.
* Every BWM session carries the dataset tag "Brainwidemap". Asking Alyx for all
  sessions with that tag gives the official list (459 sessions, 139 mice).
* For each session we download the `trials` table: one row per trial with the
  stimulus contrasts, the mouse's choice, reward, block probability and event
  times (stimulus onset, first movement, feedback ...). We save it as one
  parquet file per session in data/ibl/trials/<eid>.parquet. "eid" is IBL's
  session ID.

Run:  .venv/bin/python src/ibl_sessions.py            (all sessions)
      .venv/bin/python src/ibl_sessions.py --limit 5  (quick test)
"""
from __future__ import annotations

import argparse
import os
import sys
import warnings

import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import config as C  # noqa: E402

TRIAL_COLUMNS = [
    "stimOn_times", "goCue_times", "firstMovement_times", "response_times",
    "feedback_times", "intervals_0", "intervals_1",
    "contrastLeft", "contrastRight", "probabilityLeft",
    "choice", "feedbackType", "rewardVolume",
]


def connect():
    """Return a ONE object logged in to the public IBL database."""
    from one.api import ONE
    warnings.filterwarnings("ignore", message=".*shared public account.*")
    return ONE(base_url=C.ONE_BASE_URL,
               username=os.environ.get("ONE_USER", C.ONE_PUBLIC_USER),
               password=os.environ.get("ONE_PASS", C.ONE_PUBLIC_PASS),
               silent=True, cache_dir=str(C.ONE_CACHE))


def list_bwm_sessions(one) -> pd.DataFrame:
    """All sessions tagged Brainwidemap, with subject, lab, date and number of probes."""
    sess = one.alyx.rest("sessions", "list", tag=C.BWM_TAG)
    ins = one.alyx.rest("insertions", "list", tag=C.BWM_TAG)
    n_probes = pd.Series([i["session"] for i in ins]).value_counts()
    df = pd.DataFrame([{"eid": s["id"], "subject": s["subject"], "lab": s["lab"],
                        "start_time": s["start_time"], "task_protocol": s["task_protocol"]}
                       for s in sess])
    df["n_insertions"] = df["eid"].map(n_probes).fillna(0).astype(int)
    return df.sort_values(["subject", "start_time"]).reset_index(drop=True)


def load_trials(one, eid: str) -> pd.DataFrame:
    """Download (or read from ONE cache) the trials table of one session.

    IBL stores all per-trial columns we need in a single file, _ibl_trials.table.pqt,
    so we download only that file (much faster than one.load_object(eid, 'trials'),
    which fetches every trials attribute separately)."""
    tab = one.load_dataset(eid, "_ibl_trials.table.pqt", collection="alf")
    df = pd.DataFrame({k: tab[k].to_numpy() for k in TRIAL_COLUMNS if k in tab})
    df.insert(0, "trial", range(len(df)))
    return df


def main(limit: int | None = None, overwrite: bool = False):
    one = connect()
    sessions = list_bwm_sessions(one)
    sessions.to_csv(C.IBL_DIR / "bwm_sessions.csv", index=False)
    print(f"BWM sessions: {len(sessions)}  subjects: {sessions.subject.nunique()}  "
          f"insertions: {sessions.n_insertions.sum()}")
    todo = sessions if limit is None else sessions.head(limit)
    failures = []

    def get(eid):
        f = C.IBL_TRIALS_DIR / f"{eid}.parquet"
        if f.exists() and not overwrite:
            return
        try:
            load_trials(one, eid).to_parquet(f)
        except Exception as e:  # record, don't hide, failures
            failures.append({"eid": eid, "error": repr(e)})
            print(f"  FAILED {eid}: {e!r}")

    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(4) as ex:  # network-bound; >4 threads triggers HTTP 429 rate limits
        list(ex.map(get, todo.eid))
    pd.DataFrame(failures, columns=["eid", "error"]).to_csv(C.IBL_DIR / "trials_failures.csv", index=False)
    n_ok = len(list(C.IBL_TRIALS_DIR.glob("*.parquet")))
    print(f"cached trials tables: {n_ok}; failures this run: {len(failures)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    main(a.limit, a.overwrite)
