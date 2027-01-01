"""DiD treatment background model: theta ~ f(unit, t) (after thesis section 6.3.1).

Fits the expected treatment level per record from unit fixed effects plus a
polynomial in time, so the RDiT scan works on residuals (normal model) or
log-odds offsets (Bernoulli model). Discovery never reads the outcome ``y`` —
this module only ever touches ``panel.theta``, ``panel.t``, ``panel.unit`` and
``panel.profile_id``.

Design notes (docs/math_audit_final.md):

* **The thesis** fits a polynomial in the columns and time (6.3.1), and for the
  traffic stops a level and a time term per state (6.4.4). Here it is a level
  per unit and one polynomial in time for all units. Other columns stay out,
  except in tables of single people (:func:`levels_by_value`).
* **No global intercept** — beside a full set of unit dummies it makes a design
  rank-deficient, as in Eq 6.4, the regression for the outcome. The normal
  model takes the unit intercepts out by subtracting each unit's mean, which is
  the same fit as one dummy column per unit without a matrix of records times
  units; :func:`numpy.linalg.lstsq` solves for the time powers, so remaining
  collinearity (few time points) needs no bookkeeping.
* **Audit item 24** — no absolute variance floor. Per-*profile* residual
  variances are shrunk toward the global residual variance with a
  count-based weight ``lam = n0 / (n0 + n_prof)`` (``n0 = 10``), and the
  final floor is *data-scaled*: ``1e-12 * s2_global``, never an absolute
  constant.
* **Bernoulli path** — ridge-penalized logistic regression (``C=1.0``) on
  standardized features, mirroring ``natex.rdd.lord3.fit_treatment_model``:
  under perfect separation the unpenalized MLE does not exist, the fitted
  background would absorb the discontinuity, and Bernoulli(p-hat) null
  replicas would degenerate into exact copies of theta. Standardization makes
  the penalty independent of feature units.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.optimize import OptimizeWarning
from scipy.sparse.linalg import lsqr
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from natex.did.panel import CategoricalPanel

_P_CLIP = 1e-6
_N0 = 10.0  # count-based shrinkage prior weight (records)
_FLOOR_SCALE = 1e-12  # data-scaled variance floor multiplier (never absolute)


@dataclass
class DiDBackground:
    """Fitted treatment background over a categorical panel."""

    kind: str  # "normal" | "bernoulli"
    fitted: np.ndarray  # f(x, t) (normal) or p_hat (bernoulli), (n,)
    r: np.ndarray | None  # theta - fitted (normal only)
    sigma2: np.ndarray | None  # per-record variance (normal only)
    eta: np.ndarray | None  # logit(clip(p_hat)) (bernoulli only)


def _time_powers(t: np.ndarray, degree: int) -> np.ndarray:
    """(n, degree) powers of time, standardized first to keep them well apart."""
    if degree < 0:
        raise ValueError(f"degree must be >= 0, got {degree}")
    sd = float(t.std())
    return ((t - t.mean()) / (sd if sd > 0 else 1.0))[:, None] ** np.arange(1, degree + 1)


def _least_squares(theta: np.ndarray, powers: np.ndarray, unit: np.ndarray) -> np.ndarray:
    """Residuals of theta ~ one intercept per unit + time powers."""
    size = np.bincount(unit)
    x = np.column_stack([theta, powers])
    x = x - np.column_stack([np.bincount(unit, weights=c) / np.maximum(size, 1) for c in x.T])[unit]
    y, z = x[:, 0], np.where(np.abs(x[:, 1:]) > 1e-10, x[:, 1:], 0.0)  # rounding is no trend
    return y - z @ np.linalg.lstsq(z, y, rcond=None)[0]


def levels_by_value(x: np.ndarray, columns: list[np.ndarray]) -> np.ndarray:
    """What is left of ``x`` after a level for every value of every column.

    A level with few rows is drawn to zero, as if ten rows of the average (``_N0``) belonged to it.
    """
    rows, y = np.arange(x.size), x - x.mean()
    A = sparse.hstack([sparse.csr_matrix((np.ones(x.size), (rows, c))) for c in columns]).tocsr()
    return y - A @ lsqr(A, y, damp=np.sqrt(_N0), atol=1e-8, btol=1e-8)[0]


def _profile_sigma2(
    r: np.ndarray, profile_id: np.ndarray, shrink: float | None
) -> np.ndarray:
    """Per-record variance from per-profile residual variance, shrunk (audit 24).

    ``sigma2_prof = (1 - lam) * s2_prof + lam * s2_global`` with
    ``lam = n0 / (n0 + n_prof)`` (``n0 = 10``) unless ``shrink`` pins ``lam``
    directly. Final floor ``max(sigma2, 1e-12 * s2_global)`` — scaled by the
    data, never an absolute constant.
    """
    _, inv = np.unique(profile_id, return_inverse=True)
    counts = np.bincount(inv).astype(float)
    means = np.bincount(inv, weights=r) / counts
    s2_prof = np.bincount(inv, weights=(r - means[inv]) ** 2) / counts
    s2_global = float(np.var(r))
    if shrink is None:
        lam = _N0 / (_N0 + counts)
    else:
        if not 0.0 <= shrink <= 1.0:
            raise ValueError(f"shrink must be in [0, 1], got {shrink}")
        lam = np.full_like(counts, float(shrink))
    sigma2_prof = (1.0 - lam) * s2_prof + lam * s2_global
    sigma2_prof = np.maximum(sigma2_prof, _FLOOR_SCALE * s2_global)
    return sigma2_prof[inv]


def fit_did_background(
    panel: CategoricalPanel,
    model: str = "auto",
    degree: int = 1,
    unit_effects: bool = True,
    shrink: float | None = None,
) -> DiDBackground:
    """Fit the treatment background theta ~ unit effects + polynomial time.

    Parameters
    ----------
    panel:
        Coded panel; only ``theta``, ``t``, ``unit`` and ``profile_id`` are
        read (the scan never reads ``y``).
    model:
        ``"auto"`` selects ``"bernoulli"`` iff theta is binary in {0, 1},
        else ``"normal"``.
    degree:
        Polynomial order R in (standardized) time.
    unit_effects:
        Per-unit one-hot intercepts (thesis 6.4.4 uses state fixed effects and a
        time term per state); ``False`` fits a single global intercept.
    shrink:
        ``None`` (default) uses the count-based shrinkage weight
        ``lam = 10 / (10 + n_prof)``; a float in [0, 1] pins ``lam`` for every
        profile (0 = raw per-profile variance + scaled floor, 1 = global).
    """
    theta = np.asarray(panel.theta, dtype=float)
    if model == "auto":
        vals = np.unique(theta[~np.isnan(theta)])
        binary = vals.size <= 2 and set(vals.tolist()) <= {0.0, 1.0}
        model = "bernoulli" if binary else "normal"
    if model not in ("normal", "bernoulli"):
        raise ValueError(f"model must be 'auto', 'normal' or 'bernoulli', got {model!r}")

    powers = _time_powers(np.asarray(panel.t, dtype=float), degree)
    unit = panel.unit if unit_effects else np.zeros(panel.n, dtype=np.int64)

    if model == "normal" and unit_effects and panel.thin:
        r = levels_by_value(theta, [*panel.codes.T, np.unique(panel.t, return_inverse=True)[1]])
        sigma2 = np.full(panel.n, max(float(np.var(r)), np.finfo(float).tiny))
        return DiDBackground(kind="normal", fitted=theta - r, r=r, sigma2=sigma2, eta=None)
    if model == "normal":
        r = _least_squares(theta, powers, unit)
        sigma2 = _profile_sigma2(r, panel.profile_id, shrink)
        return DiDBackground(kind="normal", fitted=theta - r, r=r, sigma2=sigma2, eta=None)

    classes = np.unique(theta[~np.isnan(theta)])
    if classes.size < 2:
        # Issue #14: fail loudly instead of surfacing sklearn's raw "needs
        # samples of at least 2 classes" error. A constant observed treatment
        # carries no discontinuity signal to scan (mirrors the lord3_scan
        # diagnostic); degenerate NULL REPLICA draws never reach this fit —
        # panel_randomization_test short-circuits them to the empty-supremum
        # score 0.0 before rescanning.
        raise ValueError(
            f"panel treatment theta has a single class ({classes.tolist()}) "
            f"across all {panel.n} records — cannot fit a Bernoulli "
            "background; check the treatment column and any row-dropping "
            "upstream (NaN scan rows are deleted listwise)"
        )
    design = np.hstack([np.eye(int(unit.max()) + 1)[unit], powers])
    scaler = StandardScaler().fit(design)
    with warnings.catch_warnings():
        # sklearn <= 1.6 still passes the removed 'iprint' option to scipy's
        # L-BFGS-B — a known, data-independent upstream bug that fires once
        # PER FIT (once per null replica). scipy >= 1.18 reports it as an
        # OptimizeWarning ("Unknown solver options"); scipy 1.17 (the locked
        # Python 3.11 resolution) as a DeprecationWarning. Suppress exactly
        # those messages; convergence/separation warnings stay visible
        # (issue #5).
        warnings.filterwarnings(
            "ignore", message="Unknown solver options: iprint", category=OptimizeWarning
        )
        warnings.filterwarnings(
            "ignore",
            message=r"scipy\.optimize: The `disp` and `iprint` options",
            category=DeprecationWarning,
        )
        est = LogisticRegression(C=1.0, max_iter=1000).fit(
            scaler.transform(design), theta.astype(int)
        )
    p_hat = est.predict_proba(scaler.transform(design))[:, 1]
    eta = logit(np.clip(p_hat, _P_CLIP, 1.0 - _P_CLIP))
    return DiDBackground(kind="bernoulli", fitted=p_hat, r=None, sigma2=None, eta=eta)
