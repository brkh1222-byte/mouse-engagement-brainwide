"""T2.1: pre-stimulus spike counts per good unit, labelled by brain region (Beryl atlas).

Plain-language summary
----------------------
* Each BWM session has 1-2 Neuropixels probes ("insertions", IBL id = pid).
  Spike sorting turned the voltage traces into "clusters" (putative neurons) and a
  list of spike times, each tagged with the cluster that fired it.
* "Good units": IBL computes three quality metrics per cluster (refractory-period
  violations, amplitude cut-off, median amplitude). `clusters.metrics.label == 1`
  means a cluster passes all three. This is the same rule the BWM paper uses.
* Brain region: each cluster sits on a recording channel. Each channel was
  placed in the Allen atlas by histology + electrophysiology alignment
  (`channels.brainLocationIds_ccf_2017`). The Allen atlas has >1000 fine labels.
  The "Beryl" mapping (made by IBL) merges them into ~300 standard regions,
  as used in the BWM paper.
* For each trial and unit we count spikes in the pre-stimulus window
  (config.PRESTIM_WINDOW, -0.4 to -0.1 s before stimulus onset). The window ends
  100 ms before the stimulus, so no stimulus response can leak in.
  IBL also requires the wheel to be still before stimulus onset (quiescence period),
  so wheel movement in this window is small by design.

Output per session (data/ibl/features/):
  <eid>_spikecounts.npz : counts (n_trials x n_units, int16), trial indices, window
  <eid>_units.parquet   : one row per good unit: pid, probe, cluster_id, atlas_id,
                          beryl acronym, firing rate, spike-sorter collection
Only features are cached. No engagement decoding happens here (pre-registration gate).

Disk note: raw spike files are ~0.1-1 GB per probe. With --delete-raw, the ONE-cache
copies are removed after the counts are saved, so a full run fits on a laptop.

Run: .venv/bin/python src/spikes.py <eid> [<eid> ...] [--delete-raw]
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import config as C  # noqa: E402

_BR = None


def beryl(atlas_ids):
    global _BR
    if _BR is None:
        from iblatlas.regions import BrainRegions
        _BR = BrainRegions()
    return _BR.id2acronym(atlas_ids, mapping=C.ATLAS_MAPPING)


def pick_collection(one, eid, probe):
    """Prefer the newer 'iblsorter' output if it exists, else 'pykilosort'."""
    ds = one.list_datasets(eid, collection=f"alf/{probe}/*", details=False)
    for sorter in ("iblsorter", "pykilosort"):
        if any(f"alf/{probe}/{sorter}/spikes.times" in d for d in ds):
            return f"alf/{probe}/{sorter}"
    if any(f"alf/{probe}/spikes.times" in d for d in ds):
        return f"alf/{probe}"
    raise FileNotFoundError(f"no spike sorting for {eid} {probe}")


BWM_SPIKESORT_REVISION = "2024-05-06"   # pinned by the BWM code: brainwidemap/bwm_loading.py, load_good_units()


def available_revisions(one, eid, coll, name="spikes.times"):
    """Revision folders ('#YYYY-MM-DD#') in which `name` exists in this collection ('' = no revision folder)."""
    import re
    det = one.list_datasets(eid, collection=coll, details=True).reset_index()
    revs = set()
    for rp in det["rel_path"]:
        if rp.split("/")[-1].startswith(name + "."):
            m = re.search(r"#(\d{4}-\d{2}-\d{2}[^#]*)#", rp)
            revs.add(m.group(1) if m else "")
    return sorted(revs)


def choose_revision(one, eid, coll):
    """Spike-sorting revision to load, following the BWM code: the pinned BWM revision
    (2024-05-06) if it exists, else the latest revision available. Every spike-sorting
    file of a probe is then loaded with this same revision, so spikes, cluster metrics
    and channel locations always come from one consistent sorting. (ONE returns the
    latest revision on or before the requested one.)"""
    revs = available_revisions(one, eid, coll)
    if BWM_SPIKESORT_REVISION in revs:
        return BWM_SPIKESORT_REVISION
    dated = [r for r in revs if r]
    return max(dated) if dated else ""


def count_in_windows(spike_times, spike_clusters, unit_ids, t0, t1):
    """Spike counts (n_windows x n_units). spike_times must be sorted."""
    col = {u: j for j, u in enumerate(unit_ids)}
    lut = np.full(spike_clusters.max() + 1, -1)
    for u, j in col.items():
        lut[u] = j
    out = np.zeros((len(t0), len(unit_ids)), dtype=np.int16)
    i0 = np.searchsorted(spike_times, t0); i1 = np.searchsorted(spike_times, t1)
    for w, (a, b) in enumerate(zip(i0, i1)):
        if b > a:
            j = lut[spike_clusters[a:b]]
            j = j[j >= 0]
            out[w] = np.bincount(j, minlength=len(unit_ids))
    return out


def session_features(one, eid, trials, window=C.PRESTIM_WINDOW, delete_raw=False):
    ins = [i for i in one.alyx.rest("insertions", "list", session=eid) if i["name"].startswith("probe")]
    bwm_pids = {i["id"] for i in one.alyx.rest("insertions", "list", session=eid, tag=C.BWM_TAG)}
    ins = [i for i in ins if i["id"] in bwm_pids]
    stim = trials["stimOn_times"].to_numpy()
    t0, t1 = stim + window[0], stim + window[1]
    valid = ~np.isnan(stim)
    blocks, units = [], []
    for i in ins:
        probe, pid = i["name"], i["id"]
        coll = pick_collection(one, eid, probe)
        rev = choose_revision(one, eid, coll)
        kw = {"collection": coll, "revision": rev or None}
        sp = one.load_object(eid, "spikes", attribute=["times", "clusters"], **kw)
        metrics = one.load_dataset(eid, "clusters.metrics.pqt", **kw)
        cl_ch = one.load_dataset(eid, "clusters.channels.npy", **kw)
        ch_ids = one.load_dataset(eid, "channels.brainLocationIds_ccf_2017.npy", **kw)
        if len(cl_ch) != metrics.shape[0]:
            raise ValueError(f"{probe}: clusters.channels ({len(cl_ch)}) and metrics ({metrics.shape[0]}) differ in length")
        st, sc = np.asarray(sp["times"]), np.asarray(sp["clusters"])
        if np.any(np.diff(st) < 0):
            o = np.argsort(st, kind="stable"); st, sc = st[o], sc[o]
        good = np.flatnonzero(metrics["label"].to_numpy() == 1)
        atlas = ch_ids[cl_ch[good]]
        cnt = np.zeros((len(stim), len(good)), np.int16)
        cnt[valid] = count_in_windows(st, sc, good, t0[valid], t1[valid])
        dur = st[-1] - st[0]
        fr = np.bincount(sc, minlength=metrics.shape[0])[good] / dur
        blocks.append(cnt)
        units.append(pd.DataFrame({"pid": pid, "probe": probe, "cluster_id": good, "atlas_id": atlas,
                                   "beryl": beryl(atlas), "firing_rate": fr, "collection": coll,
                                   "revision": rev}))
        if delete_raw:
            for p in Path(one.cache_dir).rglob(f"{coll.split('/')[-1]}/**/spikes.*.npy"):
                if eid_path_match(p, one, eid):
                    p.unlink()
    counts = np.concatenate(blocks, 1) if blocks else np.zeros((len(stim), 0), np.int16)
    units = pd.concat(units, ignore_index=True) if units else pd.DataFrame()
    return counts, units


def eid_path_match(p: Path, one, eid):
    rel = one.eid2path(eid)
    return str(rel) in str(p)


def main(eids, delete_raw=False):
    from ibl_sessions import connect
    one = connect()
    for eid in eids:
        tr = pd.read_parquet(C.IBL_TRIALS_DIR / f"{eid}.parquet")
        counts, units = session_features(one, eid, tr, delete_raw=delete_raw)
        np.savez_compressed(C.IBL_FEATURES_DIR / f"{eid}_spikecounts.npz", counts=counts,
                            trial=tr["trial"].to_numpy(), window=np.array(C.PRESTIM_WINDOW))
        units.to_parquet(C.IBL_FEATURES_DIR / f"{eid}_units.parquet")
        per_region = units.groupby("beryl").size()
        print(f"{eid}: {counts.shape[0]} trials x {counts.shape[1]} good units, "
              f"{(per_region >= C.MIN_UNITS_PER_REGION).sum()} regions with >= {C.MIN_UNITS_PER_REGION} units; "
              f"mean pre-stim rate {counts.mean() / (C.PRESTIM_WINDOW[1] - C.PRESTIM_WINDOW[0]):.2f} Hz")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("eids", nargs="+")
    ap.add_argument("--delete-raw", action="store_true")
    a = ap.parse_args()
    main(a.eids, a.delete_raw)
