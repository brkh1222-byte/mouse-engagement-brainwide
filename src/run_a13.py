"""Amendment A13 driver: re-aggregate every IBL and Steinmetz analysis with mid-p session p-values.

What it does, in order (see preregistration/amendments.md, A13):
  1. Checks that the decode folder holds every analysis (default results/decode,
     a copy of iMac A's results/decode/<analysis>/<eid>.parquet + <eid>_null.npz).
  2. Verification, for every analysis, before any A13 output is written:
       a. the .parquet files cover exactly the sessions marked "done" in the committed
          results/decode/<analysis>/sessions.csv, and each has its _null.npz;
       b. the registered p recomputed from the null .npz equals the p stored in the .parquet;
       c. the registered aggregation of the copied files reproduces the committed
          results/region_effects[_<analysis>].csv cell for cell (as written, 6 significant digits),
          and the committed region_summary json (floats to 1e-9 relative).
     Any failure: a loud message, exit code 2, nothing written.
  3. Writes results/region_effects[_<analysis>]_A13.csv and region_summary[_<analysis>]_A13.json.
  4. Checks whether any H3 input (region, n_sessions, effect, included of primary, A10_pooled and the
     ST_* tables) differs from the registered tables. Only if so, runs `h3.py --a13`.
  5. Runs `h1_h2.py --a13` -> results/h1_h2_summary_A13.json.
  6. Figures: `plot_brainmap.py --a13`, `plot_sensitivity.py --a13` -> results/figures/*_A13.png.
  7. results/a13_comparison.csv (per analysis: registered vs A13 significant regions) and
     results/a13_run_report.json (verification details, file counts, H3 decision).
Committed registered outputs are never overwritten.

Run:  .venv/bin/python src/run_a13.py [--decode-dir DIR] [--verify-only] [--no-figures]
"""
from __future__ import annotations

import argparse
import io
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import aggregate as A  # noqa: E402
import config as C  # noqa: E402

DEFAULT_DECODE = C.RESULTS / "decode"  # unpack first: tar -xzf results/decode_per_session.tar.gz -C results
IBL = ["primary", "S1_block_labels", "S3_trialnum_pupil", "S4_thr07", "S4_thr09", "S5_left", "S5_right",
       "S6_pseudo_null", "S7_k4", "S9_right_me_licks", "S10_wheel_only", "A10_pooled"]
STEINMETZ = ["ST_primary", "ST_S8", "ST_S2", "ST_primary_pseudo", "ST_S8_pseudo", "ST_S2_pseudo", "ST_S9", "ST_S3"]
ALL = IBL + STEINMETZ
H3_INPUTS = ["primary", "A10_pooled"] + STEINMETZ
H3_COLS = ["region", "n_sessions", "effect", "included"]
SRC = Path(__file__).resolve().parent


def die(msg):
    bar = "!" * 100
    print(f"\n{bar}\nA13 ABORTED: {msg}\nNo A13 output was written.\n{bar}\n", file=sys.stderr, flush=True)
    sys.exit(2)


def csv_text(reg):
    buf = io.StringIO()
    reg.to_csv(buf, index=False, float_format="%.6g")
    return buf.getvalue()


def as_strings(text):
    return pd.read_csv(io.StringIO(text), dtype=str, keep_default_na=False)


def compare_tables(new_text, committed_path):
    """Cell-for-cell comparison of two region tables as written (strings). Row order may differ only
    among rows with equal sort keys, so rows are matched by region."""
    old_text = committed_path.read_text()
    new, old = as_strings(new_text), as_strings(old_text)
    res = dict(byte_identical=new_text == old_text, n_rows_new=len(new), n_rows_committed=len(old))
    if list(new.columns) != list(old.columns):
        return dict(res, ok=False, problem=f"columns differ: {list(new.columns)} vs {list(old.columns)}")
    if new.region.duplicated().any() or set(new.region) != set(old.region):
        return dict(res, ok=False, problem="region sets differ",
                    only_new=sorted(set(new.region) - set(old.region))[:20],
                    only_committed=sorted(set(old.region) - set(new.region))[:20])
    n, o = new.set_index("region").sort_index(), old.set_index("region").sort_index()
    diff = (n != o)
    cells = [(r, c, o.at[r, c], n.at[r, c]) for r, c in zip(*np.where(diff.to_numpy()))
             for r, c in [(n.index[r], n.columns[c])]]
    if cells:
        return dict(res, ok=False, problem=f"{len(cells)} cells differ", first_cells=[list(x) for x in cells[:20]])
    return dict(res, ok=True)


def compare_json(new, old, path=""):
    """Exact for everything except floats (relative 1e-9; summation order can differ by file order)."""
    if isinstance(old, dict):
        if not isinstance(new, dict) or set(new) != set(old):
            return [f"{path}: keys differ"]
        return [m for k in old for m in compare_json(new[k], old[k], f"{path}.{k}")]
    if isinstance(old, list):
        if not isinstance(new, list) or len(new) != len(old):
            return [f"{path}: list differs"]
        return [m for i, (a, b) in enumerate(zip(new, old)) for m in compare_json(a, b, f"{path}[{i}]")]
    if isinstance(old, float) and isinstance(new, (int, float)):
        return [] if np.isclose(new, old, rtol=1e-9, atol=0, equal_nan=True) else [f"{path}: {new} vs {old}"]
    return [] if new == old else [f"{path}: {new!r} vs {old!r}"]


def check_sessions(a, decode_dir):
    d = decode_dir / a
    log = pd.read_csv(C.RESULTS / "decode" / a / "sessions.csv")
    idc = "eid" if "eid" in log.columns else "session"
    done = set(log.loc[log.status == "done", idc].astype(str))
    have = {p.name[:-len(".parquet")] for p in d.glob("*.parquet")}
    npz = {p.name[:-len("_null.npz")] for p in d.glob("*_null.npz")}
    out = dict(n_done_in_sessions_csv=len(done), n_parquet=len(have), n_null_npz=len(npz),
               missing_parquet=sorted(done - have)[:20], extra_parquet=sorted(have - done)[:20],
               parquet_without_npz=sorted(have - npz)[:20])
    out["ok"] = not (out["missing_parquet"] or out["extra_parquet"] or out["parquet_without_npz"])
    return out


def run(cmd):
    print("$", " ".join(str(c) for c in cmd), flush=True)
    r = subprocess.run([str(c) for c in cmd], cwd=C.ROOT, capture_output=True, text=True)
    print(r.stdout[-3000:], r.stderr[-3000:], sep="\n", flush=True)
    if r.returncode != 0:
        die(f"command failed ({r.returncode}): {' '.join(str(c) for c in cmd)}")
    return r


def git_head():
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=C.ROOT, capture_output=True, text=True).stdout.strip()
    except OSError:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--decode-dir", type=Path, default=DEFAULT_DECODE)
    ap.add_argument("--verify-only", action="store_true", help="run the checks of step 2 and stop")
    ap.add_argument("--no-figures", action="store_true")
    a = ap.parse_args()
    dd = a.decode_dir.expanduser().resolve()
    t0 = time.strftime("%F %T")
    print(f"{t0} A13 driver; decode folder {dd}", flush=True)

    # ---- 1. presence
    if not dd.is_dir():
        die(f"decode folder {dd} does not exist. Copy iMac A's results/decode/<analysis>/ folders there first.")
    missing = [x for x in ALL if not (dd / x).is_dir() or not any((dd / x).glob("*.parquet"))]
    if missing:
        die(f"analyses missing or empty in {dd}: {missing}")

    # ---- 2. verification (everything in memory; nothing written yet)
    report = dict(started=t0, decode_dir=os.path.relpath(dd, C.RESULTS.parent), git_head=git_head(), verification={}, analyses={})
    results = {}
    failures = []
    for x in ALL:
        print(f"--- verify {x}", flush=True)
        v = dict(sessions=check_sessions(x, dd))
        try:
            reg0, used0, s0 = A.run(x, "registered", dd)
            reg1, used1, s1 = A.run(x, "a13_midp", dd)
        except Exception as e:  # noqa: BLE001
            failures.append(f"{x}: {type(e).__name__}: {e}")
            report["verification"][x] = dict(v, error=f"{type(e).__name__}: {e}")
            continue
        suf0 = A.output_suffix(x)
        v["table"] = compare_tables(csv_text(reg0), C.RESULTS / f"region_effects{suf0}.csv")
        jd = compare_json(json.loads(json.dumps(s0)),
                          json.loads((C.RESULTS / f"region_summary{suf0}.json").read_text()))
        v["summary_json"] = dict(ok=not jd, differences=jd[:20])
        v["p_from_npz_equals_stored"] = s1["check_registered_p_from_npz_equals_stored"]
        v["n_null_auc_nan"] = s1["n_null_auc_nan"]
        v["real_auc_nan"] = int(used0.auc.isna().sum())
        v["ok"] = bool(v["sessions"]["ok"] and v["table"]["ok"] and v["summary_json"]["ok"]
                       and v["p_from_npz_equals_stored"] and v["real_auc_nan"] == 0)
        report["verification"][x] = v
        print(json.dumps({k: (w if not isinstance(w, dict) else {kk: w[kk] for kk in w if kk in
                                                                  ("ok", "byte_identical", "problem")})
                          for k, w in v.items()}), flush=True)
        if not v["ok"]:
            failures.append(f"{x}: {json.dumps(v)[:1500]}")
        results[x] = (reg0, reg1, s0, s1)
    vpath = C.RESULTS / "a13_verification.json"
    if failures:
        vpath.write_text(json.dumps(report, indent=2, default=str))
        die("the copied files do not reproduce the committed registered results:\n  " + "\n  ".join(failures)
            + f"\nDetails: {vpath} (verification log only)")
    print("All analyses verified: the copied files reproduce the committed registered tables.", flush=True)
    if a.verify_only:
        vpath.write_text(json.dumps(report, indent=2, default=str))
        print(f"--verify-only: stopping. Log: {vpath}")
        return

    # ---- 3. A13 outputs
    rows = []
    for x in ALL:
        reg0, reg1, s0, s1 = results[x]
        suf = A.output_suffix(x, "a13_midp")
        reg1.to_csv(C.RESULTS / f"region_effects{suf}.csv", index=False, float_format="%.6g")
        (C.RESULTS / f"region_summary{suf}.json").write_text(json.dumps(s1, indent=2))
        inc = reg1[reg1.included]
        sig1 = inc[inc.significant].sort_values("q_fdr")
        sig0 = s1["registered_formula"]["significant_regions"]
        rows.append(dict(
            analysis=x, dataset="Steinmetz" if x.startswith("ST_") else "IBL",
            n_sessions=s1["n_sessions"], n_pairs=s1["n_pairs"], n_regions_included=s1["n_regions_included"],
            n_vetoed_registered=s1["registered_formula"]["n_regions_vetoed"],
            n_sig_registered=len(sig0), sig_registered=";".join(sig0),
            n_sig_A13=len(sig1),
            sig_A13=";".join(f"{r.region}(q={r.q_fdr:.4g},n={r.n_sessions})" for r in sig1.itertuples()),
            gained=";".join(sorted(set(sig1.region) - set(sig0))), lost=";".join(sorted(set(sig0) - set(sig1.region))),
            min_q_registered=float(inc.q_fdr_registered.min()), min_q_A13=float(inc.q_fdr.min())))
        report["analyses"][x] = rows[-1]
    comp = pd.DataFrame(rows)
    comp.to_csv(C.RESULTS / "a13_comparison.csv", index=False, float_format="%.6g")
    print(comp[["analysis", "n_regions_included", "n_vetoed_registered", "n_sig_registered", "n_sig_A13",
                "gained", "lost"]].to_string(index=False), flush=True)

    # ---- 4. H3 inputs
    h3_changed = {}
    for x in H3_INPUTS:
        reg0, reg1 = results[x][0], results[x][1]
        t0_, t1_ = as_strings(csv_text(reg0[H3_COLS])), as_strings(csv_text(reg1[H3_COLS]))
        same = t0_.sort_values("region").reset_index(drop=True).equals(t1_.sort_values("region").reset_index(drop=True))
        h3_changed[x] = not same
    report["h3_inputs_changed"] = h3_changed
    if any(h3_changed.values()):
        print("H3 inputs changed:", [k for k, v in h3_changed.items() if v], "-> running h3.py --a13", flush=True)
        run([sys.executable, SRC / "h3.py", "--a13"])
        report["h3"] = "recomputed: results/h3_summary_A13.json, results/h3_pairs_A13.csv"
    else:
        report["h3"] = ("not recomputed: A13 leaves every H3 input (region, n_sessions, effect, included) "
                        "identical, so results/h3_summary.json stands")
        print(report["h3"], flush=True)

    # ---- 5. H1/H2
    run([sys.executable, SRC / "h1_h2.py", "--a13"])
    h = json.loads((C.RESULTS / "h1_h2_summary_A13.json").read_text())
    report["H1_A13"] = {k: h["H1"][k] for k in ("n_regions_tested", "n_significant", "significant_regions",
                                                 "min_q", "supported")}
    report["H1_A13"]["significant_detail"] = [r for r in h["H1"]["smallest_q_regions"] if r["q"] < A.Q]
    report["H1_registered"] = {k: h["H1_registered_formula"][k] for k in ("n_significant", "significant_regions",
                                                                         "min_q", "supported")}
    report["H2_identical_to_registered"] = h["H2_identical_to_registered"]
    if not h["H2_identical_to_registered"]:
        die("H2 differs between A13 and the registered tables; A13 must not change H2. Investigate.")

    # ---- 6. figures
    if not a.no_figures:
        run([sys.executable, SRC / "plot_brainmap.py", "--a13"])
        run([sys.executable, SRC / "plot_sensitivity.py", "--a13"])
        report["figures"] = ["results/figures/brainmap_engagement_A13.png",
                             "results/figures/sensitivity_overview_A13.png"]

    report["finished"] = time.strftime("%F %T")
    (C.RESULTS / "a13_run_report.json").write_text(json.dumps(report, indent=2, default=str))
    vpath.unlink(missing_ok=True)
    print(json.dumps(dict(H1_A13=report["H1_A13"], H1_registered=report["H1_registered"],
                          h3=report["h3"]), indent=2))


if __name__ == "__main__":
    main()
