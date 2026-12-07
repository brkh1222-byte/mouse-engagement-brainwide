"""A small, readable GLM-HMM (Bernoulli GLM emissions) fitted by EM, in pure numpy/scipy.

Why write our own instead of using `ssm`/`dynamax`?  `ssm` needs a C compiler and
does not support Python 3.14. `dynamax` installs, but its API changes often. This
file is ~200 lines, and every step is the textbook algorithm, so it can be read
and checked line by line.

The model in plain words
------------------------
* On every trial the mouse is in one of K hidden "states" z_t (e.g. engaged,
  biased-left, biased-right). We never see the state directly.
* In state k the mouse chooses "right" with probability
      p(y_t = 1 | x_t, z_t = k) = sigmoid(w_k . x_t)
  where x_t are the regressors (stimulus, previous choice, win-stay/lose-switch,
  bias). Each state has its own weights w_k. This part is the "GLM", a logistic
  regression per state.
* From one trial to the next the state changes according to a K x K transition
  matrix A (A[i, j] = P(z_t = j | z_{t-1} = i)). Large diagonal values mean
  states last many trials. This part is the "HMM" (hidden Markov model).
* Each session is a separate chain that starts from initial probabilities pi.

How it is fitted (Expectation-Maximisation, EM)
-----------------------------------------------
Repeat until the log-likelihood stops improving:
  E-step: with the current parameters, the forward-backward algorithm computes
          for every trial the posterior P(z_t = k | all choices in the session)
          ("gamma"), and the expected number of i->j transitions ("xi").
  M-step: re-estimate parameters as if gamma were the true state labels:
          * pi, A: counts of (expected) starts/transitions, normalised.
            A Dirichlet prior (alpha) adds alpha-1 pseudo-counts so that no
            probability becomes exactly 0.
          * w_k: weighted logistic regression, where trial t counts with
            weight gamma_tk. A Gaussian prior (std sigma) on the weights is
            the same as L2 regularisation and gives "MAP" estimates (as in
            Ashwood et al. 2022).
EM never decreases the (penalised) likelihood but can get stuck in local optima,
so we use several random starts and keep the best.

Speed trick: all sessions are padded to the same length and run in parallel
through forward-backward (numpy over the session axis).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.special import expit, log_expit


# ------------------------------------------------------------------ data packing
@dataclass
class Batch:
    """Sessions padded to a common length T.  X: (S,T,D), y: (S,T), mask: (S,T) bool."""
    X: np.ndarray
    y: np.ndarray
    mask: np.ndarray

    @classmethod
    def from_lists(cls, Xs, ys):
        S, T, D = len(Xs), max(len(y) for y in ys), Xs[0].shape[1]
        X = np.zeros((S, T, D)); y = np.zeros((S, T)); m = np.zeros((S, T), bool)
        for s, (Xi, yi) in enumerate(zip(Xs, ys)):
            n = len(yi); X[s, :n] = Xi; y[s, :n] = yi; m[s, :n] = True
        return cls(X, y, m)

    @property
    def n_trials(self):
        return int(self.mask.sum())


@dataclass
class GLMHMM:
    K: int
    D: int
    sigma: float = 2.0          # Gaussian prior std on weights (None/inf = maximum likelihood)
    alpha: float = 2.0          # Dirichlet concentration on transition rows (1 = no prior)
    W: np.ndarray = field(default=None)    # (K, D)
    A: np.ndarray = field(default=None)    # (K, K)
    pi: np.ndarray = field(default=None)   # (K,)

    # ------------------------------------------------------------- init
    def init_from_glm(self, batch: Batch, rng: np.random.Generator, noise=0.2, stay=0.95):
        """Ashwood-style init: fit one logistic regression to all trials, then give each
        state those weights plus small random noise; A starts strongly diagonal."""
        w1 = self._fit_weights(batch.X[batch.mask], batch.y[batch.mask], np.ones(batch.n_trials))
        self.W = w1[None] + noise * rng.standard_normal((self.K, self.D))
        self.A = np.full((self.K, self.K), (1 - stay) / max(self.K - 1, 1))
        np.fill_diagonal(self.A, stay if self.K > 1 else 1.0)
        self.pi = np.full(self.K, 1.0 / self.K)
        return self

    # ------------------------------------------------------------- emissions
    def log_lik_obs(self, batch: Batch):
        """log p(y_t | x_t, z_t = k) for every trial and state: (S, T, K). Padded steps -> 0."""
        eta = np.einsum("std,kd->stk", batch.X, self.W)
        y = batch.y[..., None]
        ll = y * log_expit(eta) + (1 - y) * log_expit(-eta)
        return np.where(batch.mask[..., None], ll, 0.0)

    # ------------------------------------------------------------- E-step
    def forward_backward(self, batch: Batch):
        """Scaled forward-backward over all sessions at once.
        Returns gamma (S,T,K) posteriors, xi_sum (K,K) expected transitions, total log-lik."""
        logB = self.log_lik_obs(batch)
        # subtract per-trial max for numerical stability; add it back to the log-lik
        mx = logB.max(-1, keepdims=True)
        B = np.exp(logB - mx)
        S, T, K = B.shape
        m = batch.mask
        alpha = np.zeros((S, T, K)); c = np.ones((S, T))
        a = self.pi[None] * B[:, 0]
        c[:, 0] = a.sum(-1); alpha[:, 0] = a / c[:, 0, None]
        for t in range(1, T):
            a = (alpha[:, t - 1] @ self.A) * B[:, t]
            ct = a.sum(-1)
            valid = m[:, t]
            alpha[:, t] = np.where(valid[:, None], a / np.where(valid, ct, 1)[:, None], alpha[:, t - 1])
            c[:, t] = np.where(valid, ct, 1.0)
        beta = np.ones((S, T, K))
        for t in range(T - 2, -1, -1):
            nxt = m[:, t + 1]
            b = (self.A @ (B[:, t + 1] * beta[:, t + 1]).T).T / c[:, t + 1, None]
            beta[:, t] = np.where(nxt[:, None], b, 1.0)
        gamma = alpha * beta
        gamma /= gamma.sum(-1, keepdims=True)
        gamma[~m] = 0.0
        # expected transitions, summed over sessions and valid t >= 1
        xi_sum = np.zeros((K, K))
        for t in range(1, T):
            v = m[:, t]
            if not v.any():
                break
            num = alpha[v, t - 1][:, :, None] * self.A[None] * (B[v, t] * beta[v, t])[:, None, :]
            xi_sum += (num / c[v, t][:, None, None]).sum(0)
        loglik = float(np.log(c[m]).sum() + mx[..., 0][m].sum())
        return gamma, xi_sum, loglik

    # ------------------------------------------------------------- M-step
    def _fit_weights(self, X, y, wts, w0=None, n_newton=50):
        """Weighted, L2-penalised logistic regression by Newton's method.
        The objective is convex, so Newton steps (with step-halving if a step overshoots)
        reach the optimum in a handful of iterations. With only D=4-5 weights the
        D x D Hessian is tiny, which is much faster than a generic optimiser."""
        prec = 0.0 if (self.sigma is None or np.isinf(self.sigma)) else 1.0 / self.sigma ** 2
        D = X.shape[1]

        def f(w):
            eta = X @ w
            return -(wts * (y * log_expit(eta) + (1 - y) * log_expit(-eta))).sum() + 0.5 * prec * w @ w

        w = np.zeros(D) if w0 is None else np.array(w0, float)
        fw = f(w)
        for _ in range(n_newton):
            p = expit(X @ w)
            g = -X.T @ (wts * (y - p)) + prec * w
            H = (X * (wts * p * (1 - p))[:, None]).T @ X + (prec + 1e-8) * np.eye(D)
            step = np.linalg.solve(H, g)
            t = 1.0
            while True:
                w_new = w - t * step
                f_new = f(w_new)
                if f_new <= fw + 1e-12 or t < 1e-6:
                    break
                t /= 2
            done = abs(fw - f_new) < 1e-8 * max(1.0, abs(fw))
            w, fw = w_new, f_new
            if done:
                break
        return w

    def m_step(self, batch: Batch, gamma, xi_sum):
        g0 = gamma[:, 0]
        self.pi = (g0.sum(0) + 1e-3) / (g0.sum() + 1e-3 * self.K)
        counts = xi_sum + (self.alpha - 1.0)
        self.A = counts / counts.sum(1, keepdims=True)
        X, y = batch.X[batch.mask], batch.y[batch.mask]
        G = gamma[batch.mask]
        for k in range(self.K):
            self.W[k] = self._fit_weights(X, y, G[:, k], self.W[k])

    def log_prior(self):
        lp = 0.0
        if self.sigma is not None and not np.isinf(self.sigma):
            lp += -0.5 * (self.W ** 2).sum() / self.sigma ** 2
        lp += (self.alpha - 1.0) * np.log(self.A).sum()
        return lp

    # ------------------------------------------------------------- fit
    def fit(self, batch: Batch, n_iter=500, tol=1e-7, verbose=False):
        """EM until the log-posterior improves by less than tol * |log-posterior| (relative)
        or by less than 1e-3 (absolute), or n_iter iterations."""
        hist = []
        for it in range(n_iter):
            gamma, xi, ll = self.forward_backward(batch)
            obj = ll + self.log_prior()
            hist.append(obj)
            if verbose and it % 10 == 0:
                print(f"    iter {it:3d}  log-posterior {obj:.2f}")
            if it > 0 and abs(hist[-1] - hist[-2]) < max(1e-3, tol * abs(hist[-2])):
                break
            self.m_step(batch, gamma, xi)
        return np.array(hist)

    def posteriors(self, batch: Batch):
        gamma, _, ll = self.forward_backward(batch)
        return gamma, ll


def fit_best_of(batch, K, D, n_inits, rng, sigma=2.0, alpha=2.0, n_iter=500):
    """Several random starts; keep the one with the highest final log-posterior."""
    best, best_obj = None, -np.inf
    for _ in range(n_inits):
        m = GLMHMM(K, D, sigma, alpha).init_from_glm(batch, rng)
        h = m.fit(batch, n_iter=n_iter)
        if h[-1] > best_obj:
            best, best_obj = m, h[-1]
    return best, best_obj


# ====================================================================== 3-choice version
class CategoricalGLMHMM(GLMHMM):
    """GLM-HMM for tasks with more than two responses (Steinmetz: left / right / no-go).

    Same HMM as above, but each state's choice model is a *multinomial* logistic
    regression (softmax): for C response options, state k has weights W[k] of shape
    (C-1, D), and class 0 is the reference whose score is fixed at 0:
        p(y = c | x, z = k) = exp(W[k, c-1] . x) / (1 + sum_j exp(W[k, j] . x))
    Here y holds integer class labels 0..C-1.
    """

    def __init__(self, K, D, C=3, sigma=2.0, alpha=2.0, W=None, A=None, pi=None):
        super().__init__(K, D, sigma, alpha, W, A, pi)
        self.C = C

    def _scores(self, X, Wk):  # X (...,D), Wk (C-1,D) -> (..., C)
        s = X @ Wk.T
        return np.concatenate([np.zeros(s.shape[:-1] + (1,)), s], -1)

    def log_lik_obs(self, batch):
        S, T, _ = batch.X.shape
        y = batch.y.astype(int)
        out = np.zeros((S, T, self.K))
        for k in range(self.K):
            s = self._scores(batch.X, self.W[k])
            lp = s - np.logaddexp.reduce(s, axis=-1, keepdims=True)
            out[..., k] = np.take_along_axis(lp, y[..., None], -1)[..., 0]
        return np.where(batch.mask[..., None], out, 0.0)

    def _fit_weights(self, X, y, wts, w0=None, n_newton=50):
        """Weighted, L2-penalised multinomial logistic regression by Newton's method.
        Parameters: (C-1) x D. Hessian block (a,b) = sum_n wts_n (p_a d_ab - p_a p_b) x_n x_n^T."""
        C, D = self.C, X.shape[1]
        prec = 0.0 if (self.sigma is None or np.isinf(self.sigma)) else 1.0 / self.sigma ** 2
        Y = np.eye(C)[y.astype(int)][:, 1:]

        def f(Wk):
            s = self._scores(X, Wk)
            lp = s - np.logaddexp.reduce(s, axis=-1, keepdims=True)
            return -(wts * np.take_along_axis(lp, y.astype(int)[:, None], 1)[:, 0]).sum() + 0.5 * prec * (Wk ** 2).sum(), lp

        Wk = np.zeros((C - 1, D)) if w0 is None else np.array(w0, float).reshape(C - 1, D)
        fw, lp = f(Wk)
        for _ in range(n_newton):
            P = np.exp(lp)[:, 1:]
            g = (-((wts[:, None] * (Y - P))).T @ X + prec * Wk).ravel()
            H = np.zeros(((C - 1) * D, (C - 1) * D))
            for a in range(C - 1):
                for b in range(C - 1):
                    r = wts * (P[:, a] * (a == b) - P[:, a] * P[:, b])
                    H[a * D:(a + 1) * D, b * D:(b + 1) * D] = (X * r[:, None]).T @ X
            H += (prec + 1e-8) * np.eye(len(H))
            step = np.linalg.solve(H, g).reshape(C - 1, D)
            t = 1.0
            while True:
                W_new = Wk - t * step
                f_new, lp_new = f(W_new)
                if f_new <= fw + 1e-12 or t < 1e-6:
                    break
                t /= 2
            done = abs(fw - f_new) < 1e-8 * max(1.0, abs(fw))
            Wk, fw, lp = W_new, f_new, lp_new
            if done:
                break
        return Wk

    def init_from_glm(self, batch, rng, noise=0.2, stay=0.95):
        w1 = self._fit_weights(batch.X[batch.mask], batch.y[batch.mask], np.ones(batch.n_trials))
        self.W = w1[None] + noise * rng.standard_normal((self.K,) + w1.shape)
        self.A = np.full((self.K, self.K), (1 - stay) / max(self.K - 1, 1))
        np.fill_diagonal(self.A, stay if self.K > 1 else 1.0)
        self.pi = np.full(self.K, 1.0 / self.K)
        return self

    def choice_probs(self, X):
        """p(choice | x) for every state: (K, N, C)."""
        out = []
        for k in range(self.K):
            s = self._scores(X, self.W[k])
            out.append(np.exp(s - np.logaddexp.reduce(s, axis=-1, keepdims=True)))
        return np.stack(out)


def fit_best_of_cat(batch, K, D, C, n_inits, rng, sigma=2.0, alpha=2.0, n_iter=500):
    best, best_obj = None, -np.inf
    for _ in range(n_inits):
        m = CategoricalGLMHMM(K, D, C, sigma, alpha).init_from_glm(batch, rng)
        h = m.fit(batch, n_iter=n_iter)
        if h[-1] > best_obj:
            best, best_obj = m, h[-1]
    return best, best_obj
