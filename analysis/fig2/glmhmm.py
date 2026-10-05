"""Input-driven Bernoulli GLM-HMM (Ashwood/Pillow formulation), self-contained.

Each latent state k carries a logistic GLM mapping pre-decision inputs x_t to the
probability of a binary emission y_t:
    P(y_t = 1 | z_t = k, x_t) = sigmoid(w_k · x_t + b_k)
States evolve as a first-order Markov chain (transition matrix A, initial dist pi).
Sequences are fit independently within their boundaries (here: one session = one
sequence) but share (pi, A, {w_k, b_k}).

Estimation: EM (Baum–Welch with a GLM M-step).
  E-step: log-space forward–backward → responsibilities gamma, pairwise xi, log-lik.
  M-step: pi, A from gamma/xi; per-state weights from a weighted logistic regression
          (responsibilities as sample weights).

Only numpy / scipy / scikit-learn (all already in the env). No external HMM package.
"""

import numpy as np
from scipy.special import logsumexp, expit
from sklearn.linear_model import LogisticRegression

_EPS = 1e-8


def _weighted_logistic_newton(X, y, w, coef, intercept, l2=1.0, n_steps=3):
    """A few warm-started Newton (IRLS) steps for weighted logistic regression.

    Minimizes  -Σ w_t [y logσ + (1-y)log(1-σ)] + (l2/2)||coef||²  (no penalty on bias).
    Warm-started from (coef, intercept); 2–3 steps suffice between EM iterations.
    """
    D = X.shape[1]
    beta = np.concatenate(([intercept], coef))
    Xa = np.column_stack([np.ones(len(X)), X])           # (T, D+1)
    reg = np.concatenate(([0.0], np.full(D, l2)))        # no penalty on intercept
    for _ in range(n_steps):
        p = expit(Xa @ beta)
        wp = w * p * (1.0 - p)
        grad = Xa.T @ (w * (y - p)) - reg * beta
        H = (Xa * wp[:, None]).T @ Xa
        H[np.diag_indices_from(H)] += reg + 1e-6
        try:
            beta = beta + np.linalg.solve(H, grad)
        except np.linalg.LinAlgError:
            break
    return beta[1:], beta[0]


def _emission_loglik(X, y, coefs, intercepts):
    """log P(y_t | z=k, x_t) for every trial t and state k.  -> (T, K)."""
    logits = X @ coefs.T + intercepts[None, :]          # (T, K)
    logp1 = -np.logaddexp(0.0, -logits)                 # log sigmoid
    logp0 = -np.logaddexp(0.0, logits)                  # log(1 - sigmoid)
    y = y[:, None]
    return y * logp1 + (1.0 - y) * logp0


def _forward_backward(log_pi, log_A, log_emit):
    """Log-space FB for one sequence. Returns (gamma (T,K), xi_sum (K,K), loglik)."""
    T, K = log_emit.shape
    log_alpha = np.empty((T, K))
    log_alpha[0] = log_pi + log_emit[0]
    for t in range(1, T):
        log_alpha[t] = log_emit[t] + logsumexp(log_alpha[t - 1][:, None] + log_A, axis=0)
    loglik = logsumexp(log_alpha[-1])

    log_beta = np.zeros((T, K))
    for t in range(T - 2, -1, -1):
        log_beta[t] = logsumexp(
            log_A + (log_emit[t + 1] + log_beta[t + 1])[None, :], axis=1)

    log_gamma = log_alpha + log_beta - loglik
    gamma = np.exp(log_gamma)

    if T > 1:
        a = log_alpha[:-1]                              # (T-1, K)
        b = log_emit[1:] + log_beta[1:]                 # (T-1, K)
        log_xi = a[:, :, None] + log_A[None] + b[:, None, :] - loglik
        xi_sum = np.exp(log_xi).sum(axis=0)
    else:
        xi_sum = np.zeros((K, K))
    return gamma, xi_sum, loglik


def _seq_slices(session_ids):
    """Yield (start, stop) index slices for each contiguous session run."""
    boundaries = np.where(np.diff(session_ids, prepend=session_ids[0]) != 0)[0]
    starts = np.concatenate(([0], boundaries))
    stops = np.concatenate((boundaries, [len(session_ids)]))
    return list(zip(starts, stops))


class BernoulliGLMHMM:
    """Input-driven Bernoulli GLM-HMM fit by EM."""

    def __init__(self, K, C=10.0, max_iter=100, tol=1e-4, n_restarts=3,
                 self_trans_init=0.9, seed=0):
        self.K = K
        self.C = C                      # inverse L2 strength for the GLM M-step
        self.max_iter = max_iter
        self.tol = tol
        self.n_restarts = n_restarts
        self.self_trans_init = self_trans_init
        self.seed = seed

    # ---- single EM run -------------------------------------------------------
    def _em(self, X, y, slices, rng):
        T, D = X.shape
        K = self.K
        # init transitions: strong diagonal -> encourage temporal contiguity
        A = np.full((K, K), (1 - self.self_trans_init) / (K - 1))
        np.fill_diagonal(A, self.self_trans_init)
        pi = np.full(K, 1.0 / K)
        # init GLM weights: global fit + per-state jitter
        base = LogisticRegression(C=self.C, max_iter=200).fit(X, y)
        coefs = np.repeat(base.coef_, K, axis=0) + rng.normal(0, 0.5, (K, D))
        # genuinely-random, level-spreading bias init (seed-varied) so states break
        # symmetry by baseline rate — fair/strict stability test (was tiny jitter)
        intercepts = base.intercept_[0] + rng.uniform(-2.0, 2.0, K)

        prev_ll = -np.inf
        for _ in range(self.max_iter):
            log_emit_all = _emission_loglik(X, y, coefs, intercepts)
            log_pi, log_A = np.log(pi + _EPS), np.log(A + _EPS)

            gamma = np.empty((T, K))
            xi_total = np.zeros((K, K))
            pi_acc = np.zeros(K)
            total_ll = 0.0
            for s0, s1 in slices:
                g, xi, ll = _forward_backward(log_pi, log_A, log_emit_all[s0:s1])
                gamma[s0:s1] = g
                xi_total += xi
                pi_acc += g[0]
                total_ll += ll

            # M-step: transitions + initial
            pi = pi_acc / pi_acc.sum()
            A = xi_total / xi_total.sum(axis=1, keepdims=True)
            # M-step: per-state weighted logistic GLM (fast warm-started IRLS)
            for k in range(K):
                w = gamma[:, k]
                if w.sum() < 1.0:
                    continue
                coefs[k], intercepts[k] = _weighted_logistic_newton(
                    X, y, w, coefs[k], intercepts[k], l2=1.0 / self.C)

            if total_ll - prev_ll < self.tol * abs(prev_ll) and prev_ll > -np.inf:
                prev_ll = total_ll
                break
            prev_ll = total_ll
        return dict(pi=pi, A=A, coefs=coefs, intercepts=intercepts, loglik=prev_ll)

    # ---- public fit (restarts) ----------------------------------------------
    def fit(self, X, y, session_ids):
        X = np.asarray(X, float); y = np.asarray(y, float)
        slices = _seq_slices(np.asarray(session_ids))
        best = None
        for r in range(self.n_restarts):
            rng = np.random.default_rng(self.seed + r)
            res = self._em(X, y, slices, rng)
            if best is None or res['loglik'] > best['loglik']:
                best = res
        self.pi_, self.A_ = best['pi'], best['A']
        self.coefs_, self.intercepts_ = best['coefs'], best['intercepts']
        self.train_loglik_ = best['loglik']
        return self

    # ---- inference -----------------------------------------------------------
    def loglik(self, X, y, session_ids):
        """Total marginal log-likelihood of (X, y) under the fitted model."""
        log_emit = _emission_loglik(np.asarray(X, float), np.asarray(y, float),
                                    self.coefs_, self.intercepts_)
        log_pi, log_A = np.log(self.pi_ + _EPS), np.log(self.A_ + _EPS)
        total = 0.0
        for s0, s1 in _seq_slices(np.asarray(session_ids)):
            _, _, ll = _forward_backward(log_pi, log_A, log_emit[s0:s1])
            total += ll
        return total

    def predict_states(self, X, y, session_ids):
        """Posterior state probs (gamma) and Viterbi hard labels per trial."""
        X = np.asarray(X, float); y = np.asarray(y, float)
        log_emit = _emission_loglik(X, y, self.coefs_, self.intercepts_)
        log_pi, log_A = np.log(self.pi_ + _EPS), np.log(self.A_ + _EPS)
        T, K = log_emit.shape
        gamma = np.empty((T, K))
        viterbi = np.empty(T, int)
        for s0, s1 in _seq_slices(np.asarray(session_ids)):
            le = log_emit[s0:s1]
            g, _, _ = _forward_backward(log_pi, log_A, le)
            gamma[s0:s1] = g
            viterbi[s0:s1] = self._viterbi(log_pi, log_A, le)
        return gamma, viterbi

    @staticmethod
    def _viterbi(log_pi, log_A, log_emit):
        T, K = log_emit.shape
        delta = np.empty((T, K)); psi = np.empty((T, K), int)
        delta[0] = log_pi + log_emit[0]
        for t in range(1, T):
            scores = delta[t - 1][:, None] + log_A
            psi[t] = np.argmax(scores, axis=0)
            delta[t] = log_emit[t] + np.max(scores, axis=0)
        path = np.empty(T, int)
        path[-1] = np.argmax(delta[-1])
        for t in range(T - 2, -1, -1):
            path[t] = psi[t + 1, path[t + 1]]
        return path


# =============================================================================
# Gaussian-emission GLM-HMM (continuous target, e.g. log-wait)
# =============================================================================
# Each state maps inputs to a continuous emission via a linear GLM with its own
# noise:  y_t | z=k, x_t  ~  Normal(w_k·x_t + b_k, sigma_k^2).
# Same forward-backward; M-step is closed-form weighted least squares (no iteration),
# plus a weighted-residual variance. With log_prev_wait among the inputs this is an
# AR(1)-Gaussian emission. States separate by wait level AND by input->wait slopes.

def _gaussian_emission_loglik(X, y, coefs, intercepts, log_sigmas):
    """log N(y_t; w_k·x_t + b_k, sigma_k^2) for every trial t and state k. -> (T, K)."""
    mu = X @ coefs.T + intercepts[None, :]               # (T, K)
    z = (y[:, None] - mu) / np.exp(log_sigmas)[None, :]
    return -0.5 * np.log(2 * np.pi) - log_sigmas[None, :] - 0.5 * z ** 2


def _weighted_linear(X, y, w, ridge, min_var):
    """Closed-form weighted least squares + weighted residual variance for one state."""
    Xa = np.column_stack([np.ones(len(X)), X])
    reg = np.concatenate(([0.0], np.full(X.shape[1], ridge)))  # no penalty on bias
    XtW = Xa.T * w
    H = XtW @ Xa
    H[np.diag_indices_from(H)] += reg + 1e-8
    beta = np.linalg.solve(H, XtW @ y)
    resid = y - Xa @ beta
    var = max((w * resid ** 2).sum() / max(w.sum(), 1e-8), min_var)
    return beta[1:], beta[0], var


class GaussianGLMHMM:
    """Input-driven Gaussian GLM-HMM fit by EM (continuous emission)."""

    def __init__(self, K, ridge=1.0, max_iter=100, tol=1e-4, n_restarts=3,
                 self_trans_init=0.9, seed=0, min_sigma=0.05):
        self.K = K
        self.ridge = ridge
        self.max_iter = max_iter
        self.tol = tol
        self.n_restarts = n_restarts
        self.self_trans_init = self_trans_init
        self.seed = seed
        self.min_var = min_sigma ** 2

    def _em(self, X, y, slices, rng):
        T, D = X.shape
        K = self.K
        A = np.full((K, K), (1 - self.self_trans_init) / (K - 1))
        np.fill_diagonal(A, self.self_trans_init)
        pi = np.full(K, 1.0 / K)
        # init: global linear fit; spread intercepts across y-quantiles to break symmetry
        coef0, b0, var0 = _weighted_linear(X, y, np.ones(T), self.ridge, self.min_var)
        coefs = np.repeat(coef0[None], K, axis=0) + rng.normal(0, 0.1, (K, D))
        # genuinely-random, level-spreading init (seed-varied) — fair/strict stability
        lo, hi = np.quantile(y, 0.1), np.quantile(y, 0.9)
        intercepts = rng.uniform(lo, hi, K)
        log_sigmas = np.full(K, 0.5 * np.log(var0))

        prev_ll = -np.inf
        for _ in range(self.max_iter):
            log_emit = _gaussian_emission_loglik(X, y, coefs, intercepts, log_sigmas)
            log_pi, log_A = np.log(pi + _EPS), np.log(A + _EPS)
            gamma = np.empty((T, K)); xi_total = np.zeros((K, K))
            pi_acc = np.zeros(K); total_ll = 0.0
            for s0, s1 in slices:
                g, xi, ll = _forward_backward(log_pi, log_A, log_emit[s0:s1])
                gamma[s0:s1] = g; xi_total += xi; pi_acc += g[0]; total_ll += ll
            pi = pi_acc / pi_acc.sum()
            A = xi_total / xi_total.sum(axis=1, keepdims=True)
            for k in range(K):
                w = gamma[:, k]
                if w.sum() < 1.0:
                    continue
                ck, bk, vk = _weighted_linear(X, y, w, self.ridge, self.min_var)
                coefs[k], intercepts[k], log_sigmas[k] = ck, bk, 0.5 * np.log(vk)
            if total_ll - prev_ll < self.tol * abs(prev_ll) and prev_ll > -np.inf:
                prev_ll = total_ll; break
            prev_ll = total_ll
        return dict(pi=pi, A=A, coefs=coefs, intercepts=intercepts,
                    log_sigmas=log_sigmas, loglik=prev_ll)

    def fit(self, X, y, session_ids):
        X = np.asarray(X, float); y = np.asarray(y, float)
        slices = _seq_slices(np.asarray(session_ids))
        best = None
        for r in range(self.n_restarts):
            rng = np.random.default_rng(self.seed + r)
            res = self._em(X, y, slices, rng)
            if best is None or res['loglik'] > best['loglik']:
                best = res
        self.pi_, self.A_ = best['pi'], best['A']
        self.coefs_, self.intercepts_ = best['coefs'], best['intercepts']
        self.log_sigmas_ = best['log_sigmas']
        self.train_loglik_ = best['loglik']
        return self

    def _emit(self, X, y):
        return _gaussian_emission_loglik(X, y, self.coefs_, self.intercepts_,
                                         self.log_sigmas_)

    def loglik(self, X, y, session_ids):
        log_emit = self._emit(np.asarray(X, float), np.asarray(y, float))
        log_pi, log_A = np.log(self.pi_ + _EPS), np.log(self.A_ + _EPS)
        total = 0.0
        for s0, s1 in _seq_slices(np.asarray(session_ids)):
            _, _, ll = _forward_backward(log_pi, log_A, log_emit[s0:s1])
            total += ll
        return total

    def predict_states(self, X, y, session_ids):
        log_emit = self._emit(np.asarray(X, float), np.asarray(y, float))
        log_pi, log_A = np.log(self.pi_ + _EPS), np.log(self.A_ + _EPS)
        T, K = log_emit.shape
        gamma = np.empty((T, K)); viterbi = np.empty(T, int)
        for s0, s1 in _seq_slices(np.asarray(session_ids)):
            le = log_emit[s0:s1]
            g, _, _ = _forward_backward(log_pi, log_A, le)
            gamma[s0:s1] = g
            viterbi[s0:s1] = BernoulliGLMHMM._viterbi(log_pi, log_A, le)
        return gamma, viterbi


# =============================================================================
# Self-validation: recover known parameters on synthetic data
# =============================================================================

def _simulate(n_seq, T, coefs, intercepts, A, pi, seed=0):
    rng = np.random.default_rng(seed)
    K, D = coefs.shape
    Xs, ys, sids, zs = [], [], [], []
    for s in range(n_seq):
        X = rng.normal(0, 1, (T, D))
        z = np.empty(T, int)
        z[0] = rng.choice(K, p=pi)
        for t in range(1, T):
            z[t] = rng.choice(K, p=A[z[t - 1]])
        p = expit((X * coefs[z]).sum(1) + intercepts[z])
        y = (rng.random(T) < p).astype(float)
        Xs.append(X); ys.append(y); sids.append(np.full(T, s)); zs.append(z)
    return (np.vstack(Xs), np.concatenate(ys), np.concatenate(sids),
            np.concatenate(zs))


def validate(verbose=True):
    """Fit on synthetic 2-state data; report weight recovery + state accuracy."""
    D = 3
    coefs = np.array([[2.5, 0.0, 0.0],      # state 0: intercept/bias-driven
                      [0.0, 2.0, -1.5]])    # state 1: input-driven
    intercepts = np.array([1.5, -1.0])
    A = np.array([[0.95, 0.05], [0.08, 0.92]])
    pi = np.array([0.5, 0.5])
    X, y, sids, z_true = _simulate(40, 300, coefs, intercepts, A, pi, seed=1)

    m = BernoulliGLMHMM(K=2, n_restarts=4, max_iter=150, seed=0).fit(X, y, sids)
    _, z_hat = m.predict_states(X, y, sids)

    # resolve label permutation by best state-accuracy
    acc_id = (z_hat == z_true).mean()
    acc_sw = ((1 - z_hat) == z_true).mean()
    swap = acc_sw > acc_id
    if swap:
        z_hat = 1 - z_hat
        m.coefs_ = m.coefs_[::-1]; m.intercepts_ = m.intercepts_[::-1]
        m.A_ = m.A_[::-1][:, ::-1]
    acc = (z_hat == z_true).mean()

    W_true = np.column_stack([intercepts, coefs])
    W_hat = np.column_stack([m.intercepts_, m.coefs_])
    corr = np.corrcoef(W_true.ravel(), W_hat.ravel())[0, 1]
    if verbose:
        print("=== GLM-HMM self-validation (synthetic 2-state) ===")
        print(f"  state-recovery accuracy: {acc:.3f}")
        print(f"  weight correlation (true vs fit): {corr:.3f}")
        print("  true weights [bias, x1, x2, x3]:\n", np.round(W_true, 2))
        print("  fit  weights:\n", np.round(W_hat, 2))
        print("  true A:\n", np.round(A, 2), "\n  fit A:\n", np.round(m.A_, 2))
    return acc, corr


def _simulate_gaussian(n_seq, T, coefs, intercepts, sigmas, A, pi, seed=0):
    rng = np.random.default_rng(seed)
    K, D = coefs.shape
    Xs, ys, sids, zs = [], [], [], []
    for s in range(n_seq):
        X = rng.normal(0, 1, (T, D))
        z = np.empty(T, int); z[0] = rng.choice(K, p=pi)
        for t in range(1, T):
            z[t] = rng.choice(K, p=A[z[t - 1]])
        mu = (X * coefs[z]).sum(1) + intercepts[z]
        y = mu + rng.normal(0, 1, T) * sigmas[z]
        Xs.append(X); ys.append(y); sids.append(np.full(T, s)); zs.append(z)
    return (np.vstack(Xs), np.concatenate(ys), np.concatenate(sids),
            np.concatenate(zs))


def validate_gaussian(verbose=True):
    """Fit Gaussian-emission GLM-HMM on synthetic 2-state data; report recovery."""
    coefs = np.array([[0.2, 0.0, 0.0],      # state 0: low mean, weak slopes
                      [0.0, 1.2, -0.8]])    # state 1: high mean, input-driven
    intercepts = np.array([-1.5, 1.5]); sigmas = np.array([0.4, 0.7])
    A = np.array([[0.95, 0.05], [0.08, 0.92]]); pi = np.array([0.5, 0.5])
    X, y, sids, z_true = _simulate_gaussian(40, 300, coefs, intercepts, sigmas, A, pi, seed=1)

    m = GaussianGLMHMM(K=2, n_restarts=4, max_iter=150, seed=0).fit(X, y, sids)
    _, z_hat = m.predict_states(X, y, sids)
    if ((1 - z_hat) == z_true).mean() > (z_hat == z_true).mean():
        z_hat = 1 - z_hat
        m.coefs_ = m.coefs_[::-1]; m.intercepts_ = m.intercepts_[::-1]
        m.log_sigmas_ = m.log_sigmas_[::-1]; m.A_ = m.A_[::-1][:, ::-1]
    acc = (z_hat == z_true).mean()
    W_true = np.column_stack([intercepts, coefs]); W_hat = np.column_stack([m.intercepts_, m.coefs_])
    corr = np.corrcoef(W_true.ravel(), W_hat.ravel())[0, 1]
    if verbose:
        print("\n=== Gaussian GLM-HMM self-validation (synthetic 2-state) ===")
        print(f"  state-recovery accuracy: {acc:.3f}")
        print(f"  weight correlation (true vs fit): {corr:.3f}")
        print(f"  true sigmas {np.round(sigmas,2)}  fit sigmas {np.round(np.exp(m.log_sigmas_),2)}")
        print("  true A:\n", np.round(A, 2), "\n  fit A:\n", np.round(m.A_, 2))
    return acc, corr


if __name__ == '__main__':
    validate()
    validate_gaussian()
