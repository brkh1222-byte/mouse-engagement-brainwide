"""Sanity checks for src/decode.py (no engagement data needed for tests 1-4).

1. No leakage, pure noise: random features, random labels. If test trials leaked into
   training (residualisation, z-scoring or the choice of C), the average AUC would sit
   above 0.5. It must be 0.5 within sampling error.
2. Train/test separation of preprocessing: the training-row output of _prep must not
   change when the test rows change.
3. Covariate control works: features that are pure copies of a covariate, labels that
   depend on that covariate -> decodable without residualisation, ~0.5 with it.
4. Real signal is found: features carrying a weak label signal -> AUC clearly > 0.5.
5. (real data, optional with --real) For the 10 test sessions: AUC with i.i.d.-shuffled
   labels must be ~0.5 (shows the decoder itself is unbiased), whereas the session-
   permutation null may sit above 0.5 (slow drift shared with real label structure).
"""
from __future__ import annotations

import os
import sys
import warnings

sys.path.insert(0, os.path.dirname(__file__))
import numpy as np  # noqa: E402
from sklearn.exceptions import ConvergenceWarning  # noqa: E402

import decode as D  # noqa: E402

warnings.simplefilter("ignore", ConvergenceWarning)


def t1_noise(reps=150):
    rng = np.random.default_rng(1)
    aucs = []
    for r in range(reps):
        n, d = 200, 30
        X = rng.normal(size=(n, d))
        Z = rng.normal(size=(n, 3))
        y = (rng.random(n) < 0.3).astype(int)
        aucs.append(D.nested_cv_auc(X, y, Z, seed=r))
    aucs = np.array(aucs)
    se = aucs.std() / np.sqrt(reps)
    print(f"T1 noise: mean AUC {aucs.mean():.4f} +/- {se:.4f} (sd {aucs.std():.3f}, n={reps})")
    assert abs(aucs.mean() - 0.5) < 3 * se + 0.005, "AUC on pure noise is biased -> leakage"


def t2_prep():
    rng = np.random.default_rng(2)
    Xtr, Ztr = rng.normal(size=(100, 5)), rng.normal(size=(100, 2))
    a, _ = D._prep(Xtr, rng.normal(size=(40, 5)), Ztr, rng.normal(size=(40, 2)))
    b, _ = D._prep(Xtr, 100 + rng.normal(size=(40, 5)), Ztr, 50 + rng.normal(size=(40, 2)))
    assert np.allclose(a, b)
    print("T2 preprocessing uses training rows only: OK")


def t3_covariate():
    rng = np.random.default_rng(3)
    n = 400
    Z = rng.normal(size=(n, 2))
    y = (Z[:, 0] + 0.5 * rng.normal(size=n) > 0.5).astype(int)
    X = np.column_stack([Z[:, 0] * w + 0.01 * rng.normal(size=n) for w in (1, 2, -1, 0.5, 3)])
    raw = D.nested_cv_auc(X, y, None, seed=0)
    res = D.nested_cv_auc(X, y, Z, seed=0)
    print(f"T3 covariate-driven features: AUC without residualisation {raw:.3f}, with {res:.3f}")
    assert raw > 0.85 and abs(res - 0.5) < 0.1


def t4_signal():
    rng = np.random.default_rng(4)
    n = 300
    y = (rng.random(n) < 0.3).astype(int)
    X = rng.normal(size=(n, 20)) + 0.6 * y[:, None] * (np.arange(20) < 5)
    auc = D.nested_cv_auc(X, y, rng.normal(size=(n, 3)), seed=0)
    print(f"T4 weak real signal: AUC {auc:.3f}")
    assert auc > 0.65


def t5_real(n_shuffle=20):
    import glob
    import pandas as pd
    out = D.C.RESULTS / "decode" / "primary_test10"
    eids = [os.path.basename(f)[:-8] for f in sorted(glob.glob(str(out / "*.parquet")))]
    spec = D.get_spec("primary")
    lab_tab = D.load_label_table("main")
    rng = np.random.default_rng(5)
    rows = []
    for eid in eids:
        sess, _ = D.load_session(eid, lab_tab, spec)
        lab = D.label_codes(sess["p"], spec.thr)
        real = sess["valid"] & (lab >= 0)
        y = lab[real]
        for reg, cols in sorted(sess["regions"].items()):
            Xr = sess["X"][real][:, cols]
            sh = [D.nested_cv_auc(Xr, rng.permutation(y), sess["Z"][real], seed=D.C.RANDOM_SEED)
                  for _ in range(n_shuffle)]
            rows.append(dict(eid=eid, region=reg, iid_shuffle_mean=np.mean(sh)))
    df = pd.DataFrame(rows)
    res = pd.concat([pd.read_parquet(out / f"{e}.parquet") for e in eids]).merge(df, on=["eid", "region"])
    print(f"T5 real data, {len(res)} region x session pairs from {len(eids)} sessions:")
    print(f"   i.i.d.-shuffled labels: mean AUC {res.iid_shuffle_mean.mean():.4f} "
          f"(range {res.iid_shuffle_mean.min():.3f}-{res.iid_shuffle_mean.max():.3f})")
    print(f"   session-permutation null: mean of medians {res.null_median.mean():.4f} "
          f"(range {res.null_median.min():.3f}-{res.null_median.max():.3f})")
    print(f"   real AUC: mean {res.auc.mean():.4f}; covariate-only AUC: mean {res.cov_only_auc.mean():.4f}")
    res.to_csv(out / "sanity_iid_shuffle.csv", index=False)
    assert abs(res.iid_shuffle_mean.mean() - 0.5) < 0.02


if __name__ == "__main__":
    t2_prep()
    t3_covariate()
    t4_signal()
    t1_noise()
    if "--real" in sys.argv:
        t5_real()
    print("all checks passed")
