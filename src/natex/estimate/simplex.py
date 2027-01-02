"""Shared simplex-weight fitter for synthetic-control counterfactuals.

Synthetic controls of the DiD library (``did.controls.synthetic_control``) and of
donor selection (``iv.donors``) share one deterministic fitter:

* **Neither units nor levels matter.** The weights add up to one, so subtracting the
  donors' mean of each period from the target and from every donor changes nothing in
  the problem, and what is left is divided by its own size. An objective in raw
  levels looks solved at the start when the level is large next to the movements.
* **NaN, never 0**: :func:`weighted_counterfactual` renormalizes present
  donors while the missing weight mass stays within tolerance and returns
  NaN beyond it — a silently zeroed time never appears.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import nnls

MISSING_W_TOL = 0.1  # a time is defined while the total weight of MISSING
# donor cells stays <= this; present weights are renormalized. Requiring every
# weighted donor present would void many times on a thin panel.
_ADDS_UP = 1e3  # how much more "the weights sum to one" counts than the fit itself


@dataclass
class SimplexFit:
    """Deterministic simplex-constrained least-squares fit."""

    weights: np.ndarray  # (n_donors,) w >= 0, sum w = 1
    sse: float  # in squared units of the target
    converged: bool


def fit_simplex_weights(y_target: np.ndarray, Y_donors: np.ndarray) -> SimplexFit:
    """Fit ``w >= 0, sum(w) = 1`` minimizing ``||y_target - Y_donors @ w||^2``.

    ``y_target`` is ``(n_common,)`` and ``Y_donors`` is ``(n_common, n_donors)``.
    Non-negative least squares on centered and scaled data, with the adding-up
    constraint as one heavy extra row; the remaining 1e-6 is removed by dividing by
    the sum. Deterministic, no rng. NaN weights when the solver gives up.
    """
    y, Y = np.asarray(y_target, dtype=float), np.asarray(Y_donors, dtype=float)
    common = Y.mean(axis=1)
    target, donors = y - common, Y - common[:, None]
    scale = max(np.sqrt(target @ target), np.sqrt((donors**2).sum(axis=0).max())) or 1.0
    try:
        w, _ = nnls(np.vstack([donors / scale, np.full(Y.shape[1], _ADDS_UP)]),
                    np.append(target / scale, _ADDS_UP))
    except RuntimeError:  # too many iterations
        return SimplexFit(np.full(Y.shape[1], np.nan), float("nan"), converged=False)
    w = w / w.sum()
    miss = target - donors @ w
    return SimplexFit(weights=w, sse=float(miss @ miss), converged=True)


def weighted_counterfactual(
    contrib: np.ndarray, w: np.ndarray, missing_tol: float = MISSING_W_TOL
) -> np.ndarray:
    """(n_t,) donor-weighted mean per time from ``contrib`` (n_donors, n_t).

    Missing donor cells (NaN) are dropped and the PRESENT weights are
    renormalized while the missing weight mass is <= ``missing_tol``;
    beyond that the time is NaN — never a silent 0. The renormalization
    error is bounded by the missing mass times the donor-mean spread.
    """
    present = np.isfinite(contrib)
    missing_w = (~present).T.astype(float) @ w  # (n_t,)
    present_w = present.T.astype(float) @ w
    num = np.where(present, contrib, 0.0).T @ w
    ok = (missing_w <= missing_tol) & (present_w > 0.0)
    return np.where(ok, num / np.where(present_w > 0.0, present_w, 1.0), np.nan)
