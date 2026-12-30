"""Exact heteroskedastic-noise RBF GP on core deps (numpy/scipy only).

A Gaussian process draws a smooth surface through a few noisy measurements and
says how much it leaves open in between. DEE fits its bias and direct-CATE
surfaces on tens of experiment centers, so the exact O(n^3) GP is trivial
(design spec section 10: small-N defaults; the optional GPyTorch backend behind
``natex[gp]`` exists only for scale).

Conventions that bind here (docs/math_audit_final.md + house rules):

- per-point noise variances enter as KNOWN heteroskedastic noise; upstream,
  ``dee/noise.py`` produces them from the chi-square measurement model, so
  they are documented as estimated-then-smoothed, never raw classical SE^2.
- the level of the surface is estimated by :meth:`HeteroskedasticGP.fit`, and
  what is not known about it is part of every interval (ordinary kriging).
- the units of the measurements do not matter: bounds, restarts and jitter are
  relative to their spread.
- one ``numpy.random.Generator`` through every stochastic call (restart draws,
  prior/posterior sampling); identical seed => identical output.
- NaN never 0.0: fewer than 2 finite training rows => NaN mean/cov/MLL/LOO.
- distances are computed on inputs as given (callers pass Z_std-space points).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.optimize import minimize

_LOG_2PI = math.log(2.0 * math.pi)
_MAX_JITTER = 1e-4  # relative to the mean of the diagonal
_BLOCK = 500  # query rows whose kernel is held in memory at once by ``average``


def _require_rng(rng: np.random.Generator | None) -> np.random.Generator:
    if rng is None:
        raise ValueError("pass an explicit numpy Generator")
    if not isinstance(rng, np.random.Generator):
        raise TypeError(f"rng must be a numpy Generator, got {type(rng).__name__}")
    return rng


def _as_2d(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X[:, None]
    if X.ndim != 2:
        raise ValueError(f"X must be (n, d), got shape {X.shape}")
    return X


def _sq_dists(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Pairwise squared Euclidean distances, clipped at 0 against roundoff."""
    d2 = (
        (A**2).sum(axis=1)[:, None]
        + (B**2).sum(axis=1)[None, :]
        - 2.0 * (A @ B.T)
    )
    return np.maximum(d2, 0.0)


def rbf_kernel(
    A: np.ndarray, B: np.ndarray, lengthscale: float, outputscale: float
) -> np.ndarray:
    """outputscale * exp(-||a - b||^2 / (2 * lengthscale^2)), shape (len(A), len(B))."""
    A, B = _as_2d(A), _as_2d(B)
    if lengthscale <= 0.0 or outputscale < 0.0:
        raise ValueError("lengthscale must be > 0 and outputscale >= 0")
    return float(outputscale) * np.exp(-_sq_dists(A, B) / (2.0 * float(lengthscale) ** 2))


def _chol_with_jitter(K: np.ndarray, jitter: float = 0.0) -> tuple[np.ndarray, bool]:
    """Lower Cholesky of K (+ escalating jitter*I). Escalates jitter x10 up to 1e-4.

    The jitter is relative to the mean of the diagonal. Returns ``(L, lower)``
    usable with ``scipy.linalg.cho_solve``. Raises ``numpy.linalg.LinAlgError``
    if the matrix is not PD even at max jitter.
    """
    n = K.shape[0]
    eye = np.eye(n) * (float(np.mean(np.diag(K))) or 1.0)
    j = float(jitter)
    while True:
        try:
            c, low = cho_factor(K + j * eye if j > 0.0 else K, lower=True)
            return c, low
        except np.linalg.LinAlgError:
            j = 1e-8 if j == 0.0 else j * 10.0
            if j > _MAX_JITTER:
                raise np.linalg.LinAlgError(
                    f"matrix not positive definite even with jitter {_MAX_JITTER}"
                ) from None


def sample_gp_prior(
    X: np.ndarray,
    lengthscale: float,
    outputscale: float,
    rng: np.random.Generator | None = None,
    size: int = 1,
    jitter: float = 1e-8,
) -> np.ndarray:
    """(size, n) zero-mean prior draws via Cholesky with jitter escalation."""
    rng = _require_rng(rng)
    X = _as_2d(X)
    K = rbf_kernel(X, X, lengthscale, outputscale)
    L, _ = _chol_with_jitter(K, jitter=jitter)
    z = rng.standard_normal((int(size), X.shape[0]))
    return z @ np.tril(L).T


@dataclass
class GPPosterior:
    """Latent-function posterior at the query points (noise NOT added)."""

    mean: np.ndarray  # (m,)
    cov: np.ndarray | None = None  # (m, m); None when only the variances were asked for
    var: np.ndarray | None = None  # (m,), the diagonal of ``cov``

    def __post_init__(self) -> None:
        if self.var is None:
            self.var = np.maximum(np.diag(self.cov), 0.0)

    def sample(self, rng: np.random.Generator | None = None, size: int = 1) -> np.ndarray:
        """(size, m) posterior draws; all-NaN draws for a degenerate posterior."""
        rng = _require_rng(rng)
        if self.cov is None:
            raise ValueError("draws need the covariance: ask for posterior(Xq, full_cov=True)")
        m = self.mean.shape[0]
        if not (np.all(np.isfinite(self.mean)) and np.all(np.isfinite(self.cov))):
            rng.standard_normal((int(size), m))  # keep the rng stream advancing uniformly
            return np.full((int(size), m), np.nan)
        L, _ = _chol_with_jitter(self.cov, jitter=1e-12)
        z = rng.standard_normal((int(size), m))
        return self.mean[None, :] + z @ np.tril(L).T


def _gls_mean(chol: tuple[np.ndarray, bool], y: np.ndarray) -> float:
    """The level that fits ``y`` best, given how its errors hang together."""
    ones = cho_solve(chol, np.ones(y.shape[0]))
    return float(ones @ y) / float(ones.sum())


def _neg_mll_and_grad(
    theta: np.ndarray, d2: np.ndarray, y: np.ndarray, noise_var: np.ndarray
) -> tuple[float, np.ndarray]:
    """Negative exact MLL and gradient in theta = (log l, log s2), at the best mean."""
    log_l, log_s2 = theta
    n = y.shape[0]
    ell2 = math.exp(2.0 * log_l)
    s2 = math.exp(log_s2)
    R = np.exp(-d2 / (2.0 * ell2))
    Kt = s2 * R + np.diag(noise_var)
    try:
        chol = _chol_with_jitter(Kt)
    except np.linalg.LinAlgError:
        return 1e25, np.zeros(2)
    r = y - _gls_mean(chol, y)
    alpha = cho_solve(chol, r)
    logdet = 2.0 * np.sum(np.log(np.diag(chol[0])))
    mll = -0.5 * float(r @ alpha) - 0.5 * logdet - 0.5 * n * _LOG_2PI
    if not np.isfinite(mll):
        return 1e25, np.zeros(2)
    # dMLL/dtheta_k = 0.5 tr(W dK/dtheta_k); the mean is at its optimum and adds nothing
    W = np.outer(alpha, alpha) - cho_solve(chol, np.eye(n))
    g = 0.5 * s2 * np.array([np.sum(W * R * d2 / ell2), np.sum(W * R)])
    return -mll, -g


@dataclass
class HeteroskedasticGP:
    """Exact RBF GP with constant mean and KNOWN per-point noise variances.

    Construct directly with fixed hyperparameters, or via :meth:`fit` (exact
    MLL maximized by L-BFGS-B over (log lengthscale, log outputscale) with
    rng-seeded restarts, the mean at its optimum throughout). The Cholesky of
    ``K + diag(noise_var)`` and ``alpha = K~^-1 (y - mean_const)`` are cached
    at construction.

    A mean given at construction is taken as known. A fitted one is not: with
    six measurements of a flat surface nearly all that is unknown is its level,
    and an interval that ignores this covered the truth in 35% of draws
    instead of 95%.
    """

    lengthscale: float
    outputscale: float
    mean_const: float
    X: np.ndarray  # (n, d) training inputs actually used (finite rows)
    y: np.ndarray  # (n,)
    noise_var: np.ndarray  # (n,) known noise variances
    fit_report: dict[str, Any] | None = field(default=None, repr=False)
    mean_estimated: bool = False  # True after ``fit``: the mean is then uncertain as well
    _chol: np.ndarray | None = field(default=None, init=False, repr=False)
    _alpha: np.ndarray | None = field(default=None, init=False, repr=False)
    _ones: np.ndarray | None = field(default=None, init=False, repr=False)  # K~^-1 1

    def __post_init__(self) -> None:
        self.X = _as_2d(self.X) if np.asarray(self.X).size else np.empty((0, 1))
        self.y = np.asarray(self.y, dtype=float).ravel()
        self.noise_var = np.broadcast_to(
            np.asarray(self.noise_var, dtype=float), self.y.shape
        ).copy()
        if self.X.shape[0] != self.y.shape[0]:
            raise ValueError(
                f"X has {self.X.shape[0]} rows but y has {self.y.shape[0]}"
            )
        if np.any(self.noise_var[np.isfinite(self.noise_var)] < 0.0):
            raise ValueError("noise_var must be nonnegative")
        if self._degenerate():
            return
        Kt = rbf_kernel(self.X, self.X, self.lengthscale, self.outputscale) + np.diag(
            self.noise_var
        )
        L, _ = _chol_with_jitter(Kt)
        self._chol = np.tril(L)
        self._alpha = cho_solve((self._chol, True), self.y - self.mean_const)
        self._ones = cho_solve((self._chol, True), np.ones(self.y.shape[0]))

    def _degenerate(self) -> bool:
        return (
            self.X.shape[0] < 2
            or not np.isfinite(self.lengthscale)
            or not np.isfinite(self.outputscale)
            or not np.isfinite(self.mean_const)
            or not (np.all(np.isfinite(self.y)) and np.all(np.isfinite(self.noise_var)))
        )

    @classmethod
    def fit(
        cls,
        X: np.ndarray,
        y: np.ndarray,
        noise_var: np.ndarray,
        rng: np.random.Generator | None = None,
        n_restarts: int = 4,
        lengthscale_bounds: tuple[float, float] = (1e-2, 1e2),
        outputscale_bounds: tuple[float, float] = (1e-4, 1e4),
    ) -> HeteroskedasticGP:
        """Maximize the exact MLL; deterministic given ``rng``.

        ``outputscale_bounds`` are relative to the variance of ``y``. Non-finite
        (X, y, noise_var) rows are dropped and counted in
        ``fit_report['n_dropped']``. With fewer than 2 finite rows the model
        is degenerate: posterior/MLL/LOO are NaN, never 0.0.
        """
        rng = _require_rng(rng)
        X = _as_2d(X)
        y = np.asarray(y, dtype=float).ravel()
        noise_var = np.broadcast_to(np.asarray(noise_var, dtype=float), y.shape)
        if X.shape[0] != y.shape[0]:
            raise ValueError(f"X has {X.shape[0]} rows but y has {y.shape[0]}")
        finite = np.isfinite(y) & np.isfinite(noise_var) & np.all(np.isfinite(X), axis=1)
        n_dropped = int((~finite).sum())
        Xf, yf, nvf = X[finite], y[finite], noise_var[finite].astype(float)
        report: dict[str, Any] = {
            "n_dropped": n_dropped,
            "n_used": int(finite.sum()),
            "starts": [],
            "best_mll": float("nan"),
        }
        if Xf.shape[0] < 2:
            gp = cls(
                lengthscale=float("nan"),
                outputscale=float("nan"),
                mean_const=float("nan"),
                X=Xf,
                y=yf,
                noise_var=nvf,
                fit_report=report,
            )
            return gp

        # work in units of the spread of y, so that dollars and cents give the same surface
        unit = float(yf.std()) or math.sqrt(float(nvf.mean())) or 1.0
        ys, nvs = (yf - yf.mean()) / unit, nvf / unit**2
        in_y_units = np.array([0.0, 2.0 * math.log(unit)])
        d2 = _sq_dists(Xf, Xf)
        bounds = [tuple(math.log(b) for b in lengthscale_bounds),
                  tuple(math.log(b) for b in outputscale_bounds)]

        # start 1: deterministic heuristic (median distance, data variance);
        # then rng-seeded restarts, log-uniform within the bounds.
        off = d2[np.triu_indices_from(d2, k=1)]
        med = math.sqrt(float(np.median(off[off > 0.0]))) if np.any(off > 0.0) else 1.0
        starts = [np.array([np.clip(math.log(med), *bounds[0]), 0.0])]
        starts += [np.array([rng.uniform(*b) for b in bounds]) for _ in range(int(n_restarts))]

        best_theta, best_mll = starts[0], -np.inf
        for theta0 in starts:
            res = minimize(
                _neg_mll_and_grad,
                theta0,
                args=(d2, ys, nvs),
                method="L-BFGS-B",
                jac=True,
                bounds=bounds,
                options={"maxiter": 500, "ftol": 1e-12, "gtol": 1e-8},
            )
            shift = yf.shape[0] * math.log(unit)
            final_mll = -float(res.fun) - shift
            report["starts"].append(
                {
                    "init_theta": theta0 + in_y_units,
                    "init_mll": -float(_neg_mll_and_grad(theta0, d2, ys, nvs)[0]) - shift,
                    "final_theta": np.asarray(res.x, dtype=float) + in_y_units,
                    "final_mll": final_mll,
                }
            )
            if final_mll > best_mll:
                best_mll, best_theta = final_mll, np.asarray(res.x, dtype=float)
        report["best_mll"] = best_mll
        lengthscale, outputscale = math.exp(best_theta[0]), math.exp(best_theta[1])
        chol = _chol_with_jitter(outputscale * np.exp(-d2 / (2.0 * lengthscale**2)) + np.diag(nvs))
        return cls(
            lengthscale=lengthscale,
            outputscale=outputscale * unit**2,
            mean_const=float(yf.mean()) + unit * _gls_mean(chol, ys),
            X=Xf,
            y=yf,
            noise_var=nvf,
            fit_report=report,
            mean_estimated=True,
        )

    def log_marginal_likelihood(self) -> float:
        """Exact MLL at the stored hyperparameters; NaN when degenerate."""
        if self._chol is None or self._alpha is None:
            return float("nan")
        r = self.y - self.mean_const
        logdet = 2.0 * float(np.sum(np.log(np.diag(self._chol))))
        return float(
            -0.5 * (r @ self._alpha) - 0.5 * logdet - 0.5 * self.y.shape[0] * _LOG_2PI
        )

    def _mean_open(self, ks: np.ndarray) -> np.ndarray:
        """What not knowing the mean adds to the sd where the kernel to the data is ``ks``.

        Ordinary kriging: ``(1 - 1'K~^-1 k) / sqrt(1'K~^-1 1)``, close to nothing
        next to a precise measurement and the full standard error of the mean
        far away from all of them.
        """
        if not self.mean_estimated:
            return np.zeros(ks.shape[1])
        return (1.0 - self._ones @ ks) / math.sqrt(float(self._ones.sum()))

    def posterior(self, Xq: np.ndarray, full_cov: bool = True) -> GPPosterior:
        """Latent posterior at ``Xq``; NaN mean/cov (never 0.0) when degenerate.

        ``full_cov=False`` leaves the covariance out and returns the variances
        alone: for 10,000 query points the matrix would take 800 MB.
        """
        Xq = _as_2d(Xq)
        m = Xq.shape[0]
        if self._chol is None:
            nan = np.full(m, np.nan)
            return GPPosterior(nan, np.full((m, m), np.nan) if full_cov else None, nan.copy())
        ks = rbf_kernel(self.X, Xq, self.lengthscale, self.outputscale)  # (n, m)
        mean = self.mean_const + ks.T @ self._alpha
        known = solve_triangular(self._chol, ks, lower=True)  # K*'K~^-1 K* = known' known
        gap = self._mean_open(ks)
        if not full_cov:
            var = self.outputscale - (known**2).sum(axis=0) + gap**2
            return GPPosterior(mean=mean, var=np.maximum(var, 0.0))
        cov = rbf_kernel(Xq, Xq, self.lengthscale, self.outputscale) - known.T @ known
        cov += np.outer(gap, gap)
        return GPPosterior(mean=mean, cov=0.5 * (cov + cov.T))  # symmetrize against roundoff

    def average(self, Xq: np.ndarray) -> tuple[float, float]:
        """Posterior mean and variance of the surface averaged over ``Xq``.

        The average is known better than single points but not by the square
        root of their number, because their errors hang together; the mean over
        the covariance matrix accounts for this, taken block by block.
        """
        if self._chol is None:
            return float("nan"), float("nan")
        Xq = _as_2d(Xq)
        m = Xq.shape[0]
        ks = rbf_kernel(self.X, Xq, self.lengthscale, self.outputscale).mean(axis=1, keepdims=True)
        prior = sum(
            float(rbf_kernel(Xq[i : i + _BLOCK], Xq, self.lengthscale, self.outputscale).sum())
            for i in range(0, m, _BLOCK)
        ) / m**2
        known = solve_triangular(self._chol, ks, lower=True)
        var = prior - float((known**2).sum()) + float(self._mean_open(ks)[0]) ** 2
        return self.mean_const + float(ks[:, 0] @ self._alpha), max(var, 0.0)

    def loo_log_predictive(self) -> float:
        """Closed-form leave-one-out log predictive density of the NOISY y_i.

        Standard identities on K~ = K + diag(noise): mu_-i = y_i -
        [K~^-1 r]_i / [K~^-1]_ii and sigma^2_-i = 1 / [K~^-1]_ii
        (Rasmussen & Williams eq. 5.10-5.12); no refits. When the mean was
        fitted it is refitted without the point, which replaces K~^-1 by
        K~^-1 - K~^-1 1 1'K~^-1 / (1'K~^-1 1) (Dubrule 1983). NaN when degenerate.
        """
        if self._chol is None or self._alpha is None:
            return float("nan")
        n = self.y.shape[0]
        Kinv_diag = np.diag(cho_solve((self._chol, True), np.eye(n)))
        if self.mean_estimated:
            Kinv_diag = Kinv_diag - self._ones**2 / float(self._ones.sum())
        var_loo = 1.0 / Kinv_diag
        resid = self._alpha * var_loo  # y_i - mu_-i
        return float(
            np.sum(-0.5 * np.log(2.0 * np.pi * var_loo) - resid**2 / (2.0 * var_loo))
        )
