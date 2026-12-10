"""Amendment A10: list Steinmetz coarse labels and the Beryl regions pooled into each.

Uses unit LABEL COUNTS only (no decoding results).
A "coarse label" = a Steinmetz Allen acronym that is a real Allen region (not root/void) but that
Beryl maps to root/void, i.e. it sits above Beryl level (e.g. ACA = parent of ACAd, ACAv).
For each coarse label, the pooled region contains every Beryl region that is a descendant of it
in the Allen hierarchy, in both datasets.

Writes results/region_pooling_A10.csv and prints the unmapped-unit counts.
Run: .venv/bin/python src/region_pooling.py
"""
from __future__ import annotations

import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import config as C  # noqa: E402


def main():
    from iblatlas.regions import BrainRegions
    br = BrainRegions()
    st = pd.concat([pd.read_parquet(f) for f in glob.glob(str(C.STEINMETZ_DIR / "features" / "*_units.parquet"))])
    ibl = pd.concat([pd.read_parquet(f, columns=["beryl"]).assign(eid=os.path.basename(f)[:36])
                     for f in glob.glob(str(C.IBL_FEATURES_DIR / "*_units.parquet"))])
    beryl_set = set(np.unique(br.id2acronym(br.id, mapping="Beryl"))) - {"root", "void"}
    n_good = len(st)
    un = st[st.beryl.str.startswith("unmapped:")]
    print(f"Steinmetz good units: {n_good}; unmapped: {len(un)} ({len(un) / n_good:.1%}); "
          f"in root (true root label): {(st.beryl == 'root').sum()}")
    rows = []
    for acr, g in un.groupby("allen_acronym"):
        try:
            rid = br.acronym2id(np.array([acr]))
        except Exception:
            rid = []
        if len(rid) == 0:
            rows.append(dict(coarse_label=acr, kind="not an Allen acronym", steinmetz_units=len(g),
                             steinmetz_sessions=g.session.nunique(), beryl_children="", ibl_units=0,
                             ibl_sessions=0, steinmetz_finer_units=0))
            continue
        desc = br.descendants(rid)["acronym"]
        kids = sorted(set(desc) & beryl_set - {acr})
        ib = ibl[ibl.beryl.isin(kids)]
        fin = st[st.beryl.isin(kids)]
        rows.append(dict(coarse_label=acr, kind="coarse (above Beryl)" if kids else "no Beryl descendant",
                         steinmetz_units=len(g), steinmetz_sessions=g.session.nunique(),
                         beryl_children=" ".join(kids), ibl_units=len(ib), ibl_sessions=ib.eid.nunique(),
                         steinmetz_finer_units=len(fin)))
    out = pd.DataFrame(rows)
    # A10-list (2026-12-10): nested coarse labels -> a Beryl region goes to the SMALLEST coarse pool containing it.
    kidsets = {r.coarse_label: set(r.beryl_children.split()) for r in out.itertuples() if r.beryl_children}
    for i, r in out.iterrows():
        mine = kidsets.get(r.coarse_label, set())
        inner = set().union(*[k for a, k in kidsets.items() if a != r.coarse_label and k < mine]) if mine else set()
        kids = sorted(mine - inner)
        ib = ibl[ibl.beryl.isin(kids)]
        out.loc[i, "nested_removed"] = " ".join(sorted(a for a, k in kidsets.items() if a != r.coarse_label and k < mine))
        out.loc[i, "beryl_children"] = " ".join(kids)
        out.loc[i, ["ibl_units", "ibl_sessions", "steinmetz_finer_units"]] = [len(ib), ib.eid.nunique(), st.beryl.isin(kids).sum()]
    out = out.sort_values("steinmetz_units", ascending=False)
    out.to_csv(C.RESULTS / "region_pooling_A10.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
