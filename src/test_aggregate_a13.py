"""Unit tests for amendment A13 (mid-p session p-values) in src/aggregate.py. Synthetic data only.

What is checked
 1. p_midp on hand-computed cases: every null AUC above the real one (the "-inf veto" case),
    every null below, exact ties, n_null = 1 and 2 (small nulls, as in Steinmetz), NaN null values,
    NaN real AUC (must stop).
 2. p_midp is always strictly between 0 and 1, so Phi^-1(1 - p) is always finite.
 3. Under a true null (real and null AUCs exchangeable), the mid-p has mean 0.5 and the session
    z has mean 0; the registered p has mean (n + 2) / (2 (n + 1)) > 0.5.
 4. aggregate() with the default (registered) formula gives exactly what the pre-A13 code gave
    (a frozen copy of the original function is kept below), so committed outputs stay reproducible.
 5. End to end on a fake decode folder (<eid>.parquet + <eid>_null.npz, IBL- and Steinmetz-style):
    a region with one all-null->=-real session is vetoed (z = -inf, q = 1) under the registered
    formula and finite under A13; effects, session counts and inclusion are identical; the
    registered columns in the A13 table equal the registered run; pairs with n_null = 0 are left
    out in both; a .npz that does not match the .parquet stops the run.

Run:  python src/test_aggregate_a13.py      (or: python -m pytest src/test_aggregate_a13.py)
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(__file__))
import aggregate as A  # noqa: E402


# ----------------------------------------------------------------------------- 1. hand cases
def test_all_null_above_real():
    null = np.linspace(0.6, 0.8, 200)
    assert A.p_registered(0.55, null) == 1.0                      # the registered veto case
    assert np.isclose(A.p_midp(0.55, null), 200.5 / 201)
    assert np.isfinite(stats.norm.isf(A.p_midp(0.55, null)))


def test_all_null_below_real():
    null = np.linspace(0.4, 0.5, 200)
    assert np.isclose(A.p_registered(0.7, null), 1 / 201)
    assert np.isclose(A.p_midp(0.7, null), 0.5 / 201)


def test_ties():
    null = np.array([0.6, 0.6, 0.7])
    # registered: (1 + 3) / 4 = 1; mid-p: (1 [0.7 > 0.6] + 0.5 * 2 [ties] + 0.5) / 4
    assert A.p_registered(0.6, null) == 1.0
    assert np.isclose(A.p_midp(0.6, null), 2.5 / 4)
    # all null exactly equal to real: mid-p = 0.5 whatever n is
    for n in (1, 2, 7, 200):
        assert np.isclose(A.p_midp(0.65, np.full(n, 0.65)), 0.5)


def test_small_n_null():
    assert np.isclose(A.p_midp(0.6, [0.7]), 0.75)
    assert np.isclose(A.p_midp(0.6, [0.5]), 0.25)
    assert np.isclose(A.p_midp(0.6, [0.6]), 0.5)
    assert np.isclose(A.p_midp(0.6, [0.7, 0.8]), 2.5 / 3)
    assert np.isclose(A.p_midp(0.6, [0.5, 0.7]), 1.5 / 3)
    assert A.p_registered(0.6, [0.7]) == 1.0 and A.p_registered(0.6, [0.5]) == 0.5


def test_nan_handling():
    # NaN null values count in n_null but are never > or == real (same as the registered formula)
    assert np.isclose(A.p_midp(0.6, [np.nan, 0.7]), 1.5 / 3)
    assert np.isclose(A.p_registered(0.6, [np.nan, 0.7]), 2 / 3)
    try:
        A.p_midp(np.nan, [0.5, 0.6])
    except ValueError:
        pass
    else:
        raise AssertionError("NaN real AUC must stop the run")


# ----------------------------------------------------------------------------- 2. range
def test_strictly_inside_unit_interval():
    rng = np.random.default_rng(0)
    for n in (1, 2, 3, 5, 20, 200):
        for _ in range(300):
            null = np.round(rng.uniform(0.4, 0.8, n), 2)        # rounding creates ties
            real = round(float(rng.uniform(0.3, 0.9)), 2)
            p = A.p_midp(real, null)
            assert 0 < p < 1 and np.isfinite(stats.norm.isf(p))
            assert 0.5 / (n + 1) - 1e-12 <= p <= (n + 0.5) / (n + 1) + 1e-12


# ----------------------------------------------------------------------------- 3. calibration
def test_null_calibration():
    rng = np.random.default_rng(1)
    for n in (1, 2, 10, 200):
        pm, pr = [], []
        for _ in range(4000):
            x = rng.normal(size=n + 1)                 # exchangeable: real = x[0]
            pm.append(A.p_midp(x[0], x[1:]))
            pr.append(A.p_registered(x[0], x[1:]))
        pm, pr = np.array(pm), np.array(pr)
        se = 0.29 / np.sqrt(len(pm))
        assert abs(pm.mean() - 0.5) < 4 * se, (n, pm.mean())
        assert abs(stats.norm.isf(pm).mean()) < 4 / np.sqrt(len(pm)), n
        assert np.isclose(pr.mean(), (n + 2) / (2 * (n + 1)), atol=4 * se), (n, pr.mean())
        # session z variance <= 1 (conservative), clearly below 1 for tiny nulls
        assert stats.norm.isf(pm).var() <= 1.05
    assert stats.norm.isf(np.array([0.25, 0.75])).var() < 0.5   # n_null = 1: z = +-0.674


# ----------------------------------------------------------------------------- 4. registered path unchanged
def _aggregate_original(pairs):
    """Frozen copy of aggregate() as committed before A13 (commit 1693fd9)."""
    pairs = pairs[pairs.n_null > 0].copy()
    pairs["z"] = stats.norm.isf(pairs["p"])
    g = pairs.groupby("region")
    reg = pd.DataFrame({
        "n_sessions": g.size(), "n_mice": g["subject"].nunique(), "stouffer_z": g["z"].sum() / np.sqrt(g.size()),
        "effect": g["effect"].mean(), "effect_sem": g["effect"].sem(), "mean_auc": g["auc"].mean(),
        "mean_null_median": g["null_median"].mean(), "mean_cov_only_auc": g["cov_only_auc"].mean(),
        "median_units": g["n_units"].median(), "frac_sessions_p05": g["p"].apply(lambda x: (x < 0.05).mean()),
    }).reset_index()
    reg["included"] = reg["n_sessions"] >= A.MIN_SESSIONS
    reg["p_region"] = stats.norm.sf(reg["stouffer_z"])
    reg["q_fdr"] = np.nan
    inc = reg["included"]
    reg.loc[inc, "q_fdr"] = A.bh(reg.loc[inc, "p_region"])
    reg["significant"] = reg["q_fdr"] < A.Q
    reg["group"] = np.where(reg.region.isin(A.GROUP_A), "A", np.where(reg.region.isin(A.GROUP_B), "B", ""))
    return reg.sort_values(["included", "p_region"], ascending=[False, True]), pairs


# ----------------------------------------------------------------------------- 5. synthetic decode folder
def make_folder(root: Path, analysis="synth", steinmetz=False, seed=2, bad_npz=False):
    """Fake decode outputs. Regions:
       VETO  8 sessions, strong effect, but session 0 has every null AUC above the real AUC
       STRONG 6 sessions, strong effect, no veto
       WEAK  5 sessions, no effect
       TIES  4 sessions, nulls with exact ties to the real AUC; in session 0 every null >= real
       FEW   2 sessions (not included)
       Also one pair with n_null = 0 (must be ignored)."""
    rng = np.random.default_rng(seed)
    d = root / analysis
    d.mkdir(parents=True, exist_ok=True)
    plan = {"VETO": 8, "STRONG": 6, "WEAK": 5, "TIES": 4, "FEW": 2}
    if steinmetz:
        plan = {f"pool:{k}" if k == "STRONG" else k: v for k, v in plan.items()}
    n_sess = 8
    for s in range(n_sess):
        sid = f"sub-M{s % 4}_ses-{s}" if steinmetz else f"eid{s:03d}"
        n = (1 + s % 3) if steinmetz else 30 + 5 * s
        rows, nulls = [], {}
        for reg, ns in plan.items():
            if s >= ns:
                continue
            base = reg.replace("pool:", "")
            null = np.round(rng.normal(0.6, 0.03, n), 4)
            if base == "VETO":
                auc = 0.5 if s == 0 else float(null.max() + 0.02)
            elif base == "STRONG":
                auc = float(np.quantile(null, 0.97) + 0.01)
            elif base == "TIES":
                auc = float(null[0])
                null[: max(1, n // 3)] = auc
                if s == 0:                              # every null >= real, some exactly equal
                    null = np.maximum(null, auc)
            else:
                auc = float(rng.normal(0.6, 0.03))
            nulls[reg] = null
            rows.append(dict(eid=sid, subject=f"M{s % 4}", region=reg, n_units=10 + s, auc=auc, cov_only_auc=0.55,
                             n_null=n, null_median=float(np.median(null)), p=(1 + (null >= auc).sum()) / (1 + n),
                             effect=auc - float(np.median(null))))
        if s == 1:                                      # a pair with no qualifying donor
            nulls["NODONOR"] = np.array([])
            rows.append(dict(eid=sid, subject="M1", region="NODONOR", n_units=7, auc=0.7, cov_only_auc=0.55,
                             n_null=0, null_median=np.nan, p=(np.nan if steinmetz else 1.0), effect=np.nan))
        if bad_npz and s == 2:
            nulls["WEAK"] = nulls["WEAK"][:-1]
        pd.DataFrame(rows).to_parquet(d / f"{sid}.parquet", index=False)
        np.savez_compressed(d / f"{sid}_null.npz", donors=np.array([f"d{i}" for i in range(n)]),
                            **{f"null__{k}": v for k, v in nulls.items()})
    return analysis


def _check_end_to_end(steinmetz):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        a = make_folder(root, steinmetz=steinmetz)
        reg0, used0, s0 = A.run(a, "registered", root)
        reg1, used1, s1 = A.run(a, "a13_midp", root)
        r0, r1 = reg0.set_index("region"), reg1.set_index("region")
        strong = "pool:STRONG" if steinmetz else "STRONG"

        # registered path identical to the frozen pre-A13 code
        ref, _ = _aggregate_original(A.load_pairs(a, root))
        pd.testing.assert_frame_equal(reg0.reset_index(drop=True), ref.reset_index(drop=True))

        # the veto: registered z = -inf, q = 1; A13 finite
        assert np.isneginf(r0.at["VETO", "stouffer_z"]) and r0.at["VETO", "q_fdr"] == 1
        assert np.isfinite(r1.stouffer_z).all()
        assert r1.at["VETO", "stouffer_z"] > 0
        assert r1.at["VETO", "n_sessions_p1_registered"] == 1
        vetoed = set(s1["registered_formula"]["vetoed_regions"])
        assert {"VETO", "TIES"} <= vetoed and (steinmetz or vetoed == {"VETO", "TIES"}), vetoed
        if not steinmetz:                               # large nulls: VETO's 7 strong sessions win under A13
            assert r1.at["VETO", "significant"] and not r0.at["VETO", "significant"]

        # nothing else changes: sessions, inclusion, effects
        assert "NODONOR" not in r0.index and "NODONOR" not in r1.index
        for c in ("n_sessions", "n_mice", "effect", "effect_sem", "mean_auc", "mean_null_median", "included", "group"):
            pd.testing.assert_series_equal(r0[c].sort_index(), r1[c].sort_index(), check_names=False)
        # registered values carried side by side in the A13 table
        for c in ("stouffer_z", "p_region", "q_fdr", "significant"):
            pd.testing.assert_series_equal(r0[c].sort_index(), r1[f"{c}_registered"].sort_index(),
                                           check_names=False)
        # mid-p <= registered p for every pair, and the npz reproduces the stored registered p
        assert (used1.p <= used1.p_registered + 1e-15).all()
        assert s1["check_registered_p_from_npz_equals_stored"] and s1["n_null_auc_nan"] == 0
        assert s1["n_pairs_p1_registered"] >= 1
        # ties region: mid-p strictly below 1 where registered p = 1
        t = used1[used1.region == "TIES"]
        assert (t.p < 1).all() and (t.p_registered == 1).any()
        # output names
        assert A.output_suffix("primary", "a13_midp") == "_A13"
        assert A.output_suffix("ST_primary", "a13_midp") == "_ST_primary_A13"
        assert A.output_suffix("primary") == ""
        assert r0.at[strong, "stouffer_z"] > 0


def test_end_to_end_ibl_style():
    _check_end_to_end(steinmetz=False)


def test_end_to_end_steinmetz_style():
    _check_end_to_end(steinmetz=True)


def test_npz_mismatch_stops():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        a = make_folder(root, bad_npz=True)
        try:
            A.run(a, "a13_midp", root)
        except ValueError as e:
            assert "null AUCs" in str(e)
        else:
            raise AssertionError("a .npz that does not match the .parquet must stop the run")


if __name__ == "__main__":
    tests = [(k, v) for k, v in dict(globals()).items() if k.startswith("test_") and callable(v)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS {name}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"FAIL {name}: {type(e).__name__}: {e}")
    print(f"{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
