"""Steinmetz et al. 2019 (DANDI 000017): cache pre-stimulus spike counts, unit regions and covariates.

FEATURES ONLY. This script never loads engagement labels and never decodes.

What it does per session (one NWB file), in plain language
-----------------------------------------------------------
* Reads the NWB file over HTTP in pieces (remfile + h5py); only the arrays we need
  are transferred (spike times, unit table, electrode table, wheel, face video
  motion energy, licks, pupil), never the large waveform arrays.
* Good units: the dataset's own quality flag `units/phy_annotations`. Its NWB
  description says: 1 = multi-unit, 2 = good, 3 = unsorted, and "neurons with
  _phy_annotation >= 2 are the ones that should be included". We use >= 2.
  (Prereg §2: use the dataset's own flag; the firing-rate fallback is only for files
  without one. The field used is written into every units table and the summary.)
* Region of a unit: `units/peak_channel` is a 1-based row number in the session's
  electrode table (checked: peak_channel - 1 always lies on the unit's own probe);
  `electrodes/location` there gives the Allen acronym. Allen acronym -> Allen id ->
  Beryl acronym via iblatlas. Acronyms that cannot be mapped are kept as "unmapped:<acr>".
  This includes coarse Allen labels that sit ABOVE Beryl level (e.g. "ACA", "LS"): Beryl maps
  them to root, so they are marked "unmapped:ACA" etc. (prereg §2: reported and excluded).
* Window: [-0.4, -0.1] s relative to `visual_stimulus_time`, as for IBL.
* Covariates in the same window:
    wheel_speed   total absolute wheel movement / window length (mm/s); wheel position is
                  sampled continuously at 2.5 kHz, so the sum of |steps| is distance turned
    face_me       mean face-video motion energy (frames inside the window; the nearest frame
                  if none falls inside)
    lick_count    number of lick events in the window
    pupil_area    mean eye area in the window (for S3-type checks; not in the primary model)
    trial_number  trial index
  Note: in these NWB files the TimeSeries attribute called "rate" holds the sampling
  *interval* (e.g. 0.0252 s for the 40 Hz face camera), so times = start + i * "rate".
  This is checked against the session length below.

Outputs: data/steinmetz/features/<session>_spikecounts.npz (counts n_trials x n_good_units,
trial, window), <session>_units.parquet, <session>_covariates.parquet;
data/steinmetz/features_failures.csv for errors.

Run (low priority): nice -n 10 .venv/bin/python -u src/steinmetz_features.py --workers 2
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import traceback

import certifi

os.environ.setdefault("SSL_CERT_FILE", certifi.where())
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
import config as C  # noqa: E402

OUT = C.STEINMETZ_DIR / "features"
FAIL = C.STEINMETZ_DIR / "features_failures.csv"
GOOD_FIELD = "phy_annotations"
GOOD_MIN = 2
SIZE_GATE_GB = 30


def beryl_mapper():
    from iblatlas.regions import BrainRegions
    br = BrainRegions()

    def f(acr):
        try:
            i = br.acronym2id(np.array([acr]))
            if len(i) == 0:
                return f"unmapped:{acr}"
            b = str(br.id2acronym(i, mapping="Beryl")[0])
            if b in ("root", "void") and acr not in ("root", "void"):
                # a coarse Allen label above Beryl level (e.g. ACA, LS): Beryl sends it to root
                return f"unmapped:{acr}"
            return b
        except Exception:
            return f"unmapped:{acr}"
    return f


def _series_times(f, path, n):
    st = f[path + "/starting_time"]
    step = float(st.attrs["rate"])
    if step > 1:            # a real rate in Hz (not the case in these files, but be safe)
        step = 1.0 / step
    return float(st[()]) + step * np.arange(n)


def _window_mean(times, values, t0, t1):
    i0, i1 = np.searchsorted(times, t0), np.searchsorted(times, t1)
    cs = np.concatenate([[0.0], np.cumsum(values)])
    out = np.where(i1 > i0, (cs[i1] - cs[i0]) / np.maximum(i1 - i0, 1), np.nan)
    empty = i1 <= i0
    if empty.any():                                    # nearest sample to the window centre
        j = np.clip(np.searchsorted(times, (t0[empty] + t1[empty]) / 2), 0, len(values) - 1)
        out[empty] = values[j]
    return out


def session_features(url, session, subject, to_beryl):
    import h5py
    import remfile
    t_start = time.time()
    with h5py.File(remfile.File(url), "r") as f:
        stim = f["intervals/trials/visual_stimulus_time"][:].astype(float).ravel()
        trial = np.arange(len(stim))
        t0, t1 = stim + C.PRESTIM_WINDOW[0], stim + C.PRESTIM_WINDOW[1]
        U = f["units"]
        phy = U[GOOD_FIELD][:].ravel()
        pc = U["peak_channel"][:].ravel().astype(int)
        probe = np.array([f[r].name.split("/")[-1] for r in U["electrode_group"][:]])
        ids = U["id"][:]
        idx = U["spike_times_index"][:]
        E = f["general/extracellular_ephys/electrodes"]
        loc = E["location"][:].astype(str)
        egrp = E["group_name"][:].astype(str)
        assert np.all(egrp[pc - 1] == probe), "peak_channel does not map to the unit's probe"
        good = np.where(phy >= GOOD_MIN)[0]
        st = U["spike_times"][:]
        starts = np.r_[0, idx[:-1]]
        counts = np.zeros((len(stim), len(good)), dtype=np.int16)
        fr = np.zeros(len(good))
        t_end = float(st.max())
        for j, u in enumerate(good):
            s = st[starts[u]:idx[u]]
            s.sort()
            counts[:, j] = np.searchsorted(s, t1) - np.searchsorted(s, t0)
            fr[j] = len(s) / t_end
        acr = loc[pc[good] - 1]
        units = pd.DataFrame(dict(session=session, unit_id=ids[good], probe=probe[good], peak_channel=pc[good],
                                  allen_acronym=acr, beryl=[to_beryl(a) for a in acr], firing_rate=fr,
                                  phy_annotation=phy[good], good_field=f"{GOOD_FIELD}>={GOOD_MIN}"))
        # covariates
        cov = pd.DataFrame(dict(trial=trial, trial_number=trial.astype(float)))
        w = f["acquisition/wheel_position/data"]
        wpos = w[:].astype(float) * float(w.attrs.get("conversion", 1.0))
        wt = _series_times(f, "acquisition/wheel_position", len(wpos))
        cs = np.concatenate([[0.0], np.cumsum(np.abs(np.diff(wpos)))])
        i0, i1 = np.searchsorted(wt, t0), np.searchsorted(wt, t1)
        i0, i1 = np.clip(i0, 0, len(wpos) - 1), np.clip(i1, 0, len(wpos) - 1)
        cov["wheel_speed"] = (cs[i1] - cs[i0]) / (t1 - t0)
        me = f["processing/behavior/BehavioralTimeSeries/face_motion_energy/data"][:].astype(float).ravel()
        mt = _series_times(f, "processing/behavior/BehavioralTimeSeries/face_motion_energy", len(me))
        cov["face_me"] = _window_mean(mt, me, t0, t1)
        lt = f["processing/behavior/BehavioralEvents/lick_times/timestamps"][:].astype(float)
        cov["lick_count"] = (np.searchsorted(lt, t1) - np.searchsorted(lt, t0)).astype(float)
        try:
            ea = f["processing/behavior/PupilTracking/eye_area/data"][:].astype(float).ravel()
            et = f["processing/behavior/PupilTracking/eye_area/timestamps"][:].astype(float)
            cov["pupil_area"] = _window_mean(et, ea, t0, t1)
        except KeyError:
            cov["pupil_area"] = np.nan
        # sanity: series must span the trials (checks the "rate" = interval reading)
        for name, tt in [("wheel", wt), ("face_me", mt)]:
            if not (tt[0] <= stim.min() + 5 and tt[-1] >= np.nanmax(stim) - 5):
                raise ValueError(f"{name} timebase does not cover the trials: {tt[0]:.1f}-{tt[-1]:.1f} s vs "
                                 f"stim {stim.min():.1f}-{np.nanmax(stim):.1f} s")
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"{session}_spikecounts.npz", counts=counts, trial=trial,
                        window=np.array(C.PRESTIM_WINDOW))
    units.to_parquet(OUT / f"{session}_units.parquet", index=False)
    cov.to_parquet(OUT / f"{session}_covariates.parquet", index=False)
    return dict(session=session, subject=subject, n_units_all=len(phy), n_good=len(good), n_trials=len(stim),
                n_unmapped=int(units.beryl.str.startswith("unmapped").sum()), seconds=round(time.time() - t_start))


def _job(args):
    import requests
    asset_id, path = args
    session = os.path.basename(path).replace(".nwb", "")
    subject = path.split("/")[0].replace("sub-", "")
    try:
        url = requests.head(f"https://api.dandiarchive.org/api/assets/{asset_id}/download/",
                            allow_redirects=True, timeout=60).url
        return session_features(url, session, subject, beryl_mapper())
    except Exception as e:
        return dict(session=session, error=f"{type(e).__name__}: {e}", tb=traceback.format_exc()[-1500:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    sys.path.insert(0, os.path.dirname(__file__))
    from steinmetz import list_assets
    assets = list_assets().sort_values("path")
    total_gb = assets.size_mb.sum() / 1e3
    print(f"{time.strftime('%F %T')} DANDI 000017: {len(assets)} files, {total_gb:.1f} GB in total "
          f"(only a fraction is streamed)", flush=True)
    if total_gb > SIZE_GATE_GB:
        print(f"size gate: {total_gb:.1f} GB > {SIZE_GATE_GB} GB; stopping", flush=True)
        return
    todo = [(r.asset_id, r.path) for r in assets.itertuples()
            if not (OUT / f"{os.path.basename(r.path).replace('.nwb', '')}_covariates.parquet").exists()]
    if a.limit:
        todo = todo[:a.limit]
    print(f"{len(todo)} sessions to do, {a.workers} workers", flush=True)
    import multiprocessing as mp
    rows = []
    with mp.get_context("spawn").Pool(a.workers, maxtasksperchild=1) as pool:   # fork hung on macOS after network use
        for i, r in enumerate(pool.imap_unordered(_job, todo), 1):
            print(f"{time.strftime('%F %T')} [{i}/{len(todo)}] {r}" if "error" not in r else
                  f"{time.strftime('%F %T')} [{i}/{len(todo)}] FAILED {r['session']} {r['error']}", flush=True)
            if "error" in r:
                pd.DataFrame([r]).to_csv(FAIL, mode="a", header=not FAIL.exists(), index=False)
            else:
                rows.append(r)
    summ = OUT / "summary.csv"
    if rows:
        pd.DataFrame(rows).to_csv(summ, mode="a", header=not summ.exists(), index=False)
    print(f"{time.strftime('%F %T')} finished", flush=True)


if __name__ == "__main__":
    main()
