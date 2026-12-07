"""Sanity test for glmhmm_core: simulate choices from a known 3-state GLM-HMM and
check that EM recovers the weights, the transition matrix and the hidden states.
If this fails, nothing fitted on real data can be trusted.

Run: .venv/bin/python src/test_glmhmm_core.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from glmhmm_core import Batch, fit_best_of  # noqa: E402


def simulate(rng, n_sess=40, T=500):
    W = np.array([[6.0, 0.3, 0.1, 0.0],     # engaged: strong stimulus weight
                  [1.0, 0.2, 0.0, 2.5],     # biased right
                  [1.0, 0.2, 0.0, -2.5]])   # biased left
    A = np.array([[0.98, 0.01, 0.01], [0.03, 0.96, 0.01], [0.03, 0.01, 0.96]])
    Xs, ys, zs = [], [], []
    for _ in range(n_sess):
        stim = rng.choice([-1, -.25, -.125, -.0625, 0, .0625, .125, .25, 1], T)
        z = np.zeros(T, int); y = np.zeros(T); X = np.zeros((T, 4))
        prev_c, prev_r = 0.0, 0.0
        for t in range(T):
            if t > 0:
                z[t] = rng.choice(3, p=A[z[t - 1]])
            X[t] = [stim[t], prev_c, prev_c * prev_r, 1.0]
            p = 1 / (1 + np.exp(-X[t] @ W[z[t]]))
            y[t] = rng.random() < p
            c = 2 * y[t] - 1
            correct = np.sign(stim[t]) == c if stim[t] != 0 else rng.random() < .5
            prev_c, prev_r = c, (1.0 if correct else -1.0)
        Xs.append(X); ys.append(y); zs.append(z)
    return Xs, ys, zs, W, A


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    Xs, ys, zs, W, A = simulate(rng)
    b = Batch.from_lists(Xs, ys)
    m, obj = fit_best_of(b, 3, 4, n_inits=3, rng=rng)
    gamma, _ = m.posteriors(b)
    # match fitted states to true states by stimulus weight / bias sign
    order = [int(np.argmax(m.W[:, 0])), int(np.argmax(m.W[:, 3])), int(np.argmin(m.W[:, 3]))]
    print("true W\n", W, "\nfitted W (reordered)\n", m.W[order].round(2))
    print("true A diag", np.diag(A), " fitted A diag", np.diag(m.A[np.ix_(order, order)]).round(3))
    z_hat = np.concatenate([np.array(order).argsort()[g[:len(z)].argmax(1)] for g, z in zip(gamma, zs)])
    acc = (z_hat == np.concatenate(zs)).mean()
    print(f"state recovery accuracy: {acc:.3f}")
    assert np.allclose(m.W[order], W, atol=0.8), "weights not recovered"
    assert acc > 0.85, "states not recovered"
    print("PASS")


def test_categorical(seed=1, n_sess=30, T=400):
    """Same idea for the 3-choice model used for Steinmetz (0 = no-go, 1 = left, 2 = right)."""
    from glmhmm_core import fit_best_of_cat
    rng = np.random.default_rng(seed)
    # W[k] has rows for classes left, right (vs no-go); inputs: cL, cR, bias
    W = np.array([[[5, -5, 1.5], [-5, 5, 1.5]],      # engaged: follows contrast, rarely no-go
                  [[0.5, -0.5, -1.5], [-0.5, 0.5, -1.5]]])  # disengaged: mostly no-go
    A = np.array([[0.97, 0.03], [0.05, 0.95]])
    Xs, ys, zs = [], [], []
    for _ in range(n_sess):
        cl = rng.choice([0, .25, .5, 1], T); cr = rng.choice([0, .25, .5, 1], T)
        X = np.column_stack([cl, cr, np.ones(T)])
        z = np.zeros(T, int)
        for t in range(1, T):
            z[t] = rng.choice(2, p=A[z[t - 1]])
        y = np.zeros(T)
        for t in range(T):
            s = np.concatenate([[0], W[z[t]] @ X[t]]); p = np.exp(s - s.max()); p /= p.sum()
            y[t] = rng.choice(3, p=p)
        Xs.append(X); ys.append(y); zs.append(z)
    b = Batch.from_lists(Xs, ys)
    m, _ = fit_best_of_cat(b, 2, 3, 3, 2, rng)
    eng = int(np.argmax(m.W[:, 0, 0] - m.W[:, 0, 1]))   # engaged = strongest contrast sensitivity
    gamma, _ = m.posteriors(b)
    z_hat = np.concatenate([(g[:len(z)].argmax(1) != eng).astype(int) for g, z in zip(gamma, zs)])
    acc = (z_hat == np.concatenate(zs)).mean()
    print(f"categorical: state recovery accuracy {acc:.3f}; fitted engaged W\n{m.W[eng].round(2)}")
    assert acc > 0.85
    print("PASS (categorical)")


if __name__ == "__main__":
    test_categorical()
