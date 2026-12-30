"""Could rows have chosen their side of a cutoff? Then their number jumps there.

:func:`row_jump` is the check used by the discontinuity search: all rows, counted on the
lattice of the data, with the calibrated jump test of ``natex.sweep`` at the frozen
cutoff, and the ratio of rows on the two sides with an interval, so that "no jump seen"
can be told from "could not have seen one".

:func:`density_test` applies a binned Poisson regression to one LoRD3 neighbourhood
(McCrary-style, audit item 6: valid for the frozen geometry only) and
:func:`binned_poisson_jump` exposes the identical statistic for DECLARED thresholds
(bunching), where no search took place.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats

from natex.data.spec import Dataset
from natex.rdd.lord3 import Discovery
from natex.rdd.roles import steady
from natex.sweep.breaks import BreakScanner, smooth_bases
from natex.sweep.designs import _align, count_grid, counts
from natex.validate.placebo import signed_distance

ALPHA = 0.05
MATERIAL = 1.25  # a smaller imbalance than this does not disqualify a cutoff
SIZEABLE = 2.0  # a check that cannot rule out this imbalance has not shown anything


@dataclass(frozen=True)
class RowJump:
    """Rows just above a cutoff for every row just below it."""

    p_value: float
    ratio: float
    low: float  # 95% interval of the ratio
    high: float
    note: str | None = None  # why nothing could be said

    @property
    def se(self) -> float:
        """Standard error of the logarithm of the ratio."""
        return float(np.log(self.high / self.low) / (2 * stats.norm.ppf(0.975)))

    @property
    def passed(self) -> bool | None:
        """False: rows sorted themselves. None: a sizeable jump would have been missed."""
        if self.p_value <= ALPHA and not (1 / MATERIAL < self.low and self.high < MATERIAL):
            return False
        seen = np.isfinite(self.p_value) and 1 / SIZEABLE < self.low and self.high < SIZEABLE
        return True if seen else None


def lattice_step(x: np.ndarray) -> float | None:
    """The measuring unit of values that are whole multiples of one, else None."""
    v = np.unique(x)
    if v.size < 2:
        return None
    step = float(np.min(np.diff(v)))
    k = (v - v[0]) / step
    return step if k[-1] < 1e5 and np.allclose(k, np.round(k), atol=1e-6) else None


def heaps(x: np.ndarray) -> float | None:
    """Distance between the round numbers that attract rows (10 for guessed ages), else None."""
    step = lattice_step(x)
    if step is None:
        return None
    k = np.round(x / step).astype(np.int64)
    best = 1
    for period in (2, 5, 10, 20, 25, 50, 100, 1000):
        if np.ptp(k) < 8 * period:
            break
        expected = np.mean(k % best == 0) * best / period if period % best == 0 else 1 / period
        share = np.mean(k % period == 0)
        spread = np.sqrt(max(expected * (1 - expected) / k.size, 1e-12))
        if share > 1.2 * expected and share - expected > 4 * spread:
            best = period
    return best * step if best > 1 else None


def countable(x: np.ndarray, c: float, unit: np.ndarray | None = None) -> np.ndarray:
    """The positions to count around a cutoff.

    Repeated rows of a unit that hardly moves count once. Guessed values pile up at round
    numbers; they are counted per stretch between two round numbers, from the cutoff on.
    """
    still = steady(x, unit)
    if still is not None:
        x = still[np.unique(np.where(np.isfinite(still), unit, -1), return_index=True)[1]]
    x = x[np.isfinite(x)]
    heap = heaps(x)
    return x if heap is None else c + np.floor((x - c) / heap + 1e-6) * heap


def row_jump(
    x: np.ndarray, c: float, rng: np.random.Generator, unit: np.ndarray | None = None,
    replicas: int = 199,
) -> RowJump:
    """Test whether the number of rows jumps at the frozen cutoff ``c``."""
    nan = float("nan")
    x = countable(x, c, unit)
    if x.size < 50 or np.unique(x).size < 8:
        return RowJump(nan, nan, nan, nan, "too few rows or distinct values to count them")
    edges = _align(count_grid(x, False), c)
    v, middle, m = counts(x, edges), (edges[1:] + edges[:-1]) / 2, edges.size - 1
    above = (edges[:-1] >= c - 1e-9 * (edges[1] - edges[0])).astype(float)
    if min(above.sum(), m - above.sum()) < 4 or m < 10:
        return RowJump(nan, nan, nan, nan, "too few distinct or round values beside the cutoff")
    scanner = BreakScanner(middle, edges[:-1], np.ones(m), end=edges[1:], kinds=("jump",),
                           min_side=5, min_bins=5, per_df=3, at=c)
    p = scanner.scan(v, rng, replicas=replicas)["jump"].p_value
    fits = []
    for _, B in smooth_bases((middle - middle[0]) / np.ptp(middle), np.ones(m), max(2, m // 3)):
        X = np.c_[np.ones(m), B, above]
        if X.shape[1] <= m - 3 and np.linalg.matrix_rank(X) == X.shape[1]:
            b = np.linalg.lstsq(X, v, rcond=None)[0]
            rss = float(((v - X @ b) ** 2).sum())
            fits.append((m * np.log(rss / m + 1e-12) + X.shape[1] * np.log(m), X, b, rss))
    if not fits:
        return RowJump(p, nan, nan, nan, "too few distinct or round values beside the cutoff")
    best = int(np.argmin([f[0] for f in fits]))  # one step looser than the best smooth curve
    _, X, b, rss = fits[min(best + 1, len(fits) - 1)]
    cov = np.linalg.inv(X.T @ X) * max(1.0, rss / (m - X.shape[1]))
    first = int(np.argmax(above > 0))
    at = np.r_[(X[first, :-1] + X[first - 1, :-1]) / 2, 0.0]
    floor = 2 * np.sqrt(3 / 8)  # the transformed count of an empty bin
    left, right = max(float(at @ b), floor), max(float(at @ b + b[-1]), floor)
    slope = -2 / left * at + 2 / right * np.r_[at[:-1], 1.0]
    middle_log, width = 2 * np.log(right / left), float(np.sqrt(slope @ cov @ slope))
    q = stats.t.ppf(0.975, m - X.shape[1])
    return RowJump(float(p), float(np.exp(middle_log)), float(np.exp(middle_log - q * width)),
                   float(np.exp(middle_log + q * width)))


@dataclass
class DensityReport:
    p_value: float
    theta: float
    se: float  # Wald SE of theta (issue #41); NaN whenever p_value is NaN
    # issue #44 refusal audit trail (defaulted: backward compatible)
    n_left: int | None = None  # finite (windowed) observations with s < 0
    n_right: int | None = None  # finite (windowed) observations with s >= 0
    note: str | None = None  # why the report is NaN, when it is


def binned_poisson_jump(
    s: np.ndarray,
    n_bins: int = 20,
    *,
    window: float | None = None,
    min_per_side: int = 5,
    max_iter: int = 100,
) -> DensityReport:
    """Binned-Poisson intercept-jump test on signed distances ``s`` (cutoff at 0).

    Extracted from ``density_test`` (phase survey, task 4) so declared-
    threshold bunching reuses the identical statistic; ``density_test``
    delegates: ``density_test(ds, d, n_bins) ==
    binned_poisson_jump(signed_distance(ds, d), n_bins)``. Non-finite ``s``
    are dropped; ``window`` (issue #42) then restricts the fit to
    ``|s| <= window`` so the GLM tests the LOCAL density jump instead of
    binning the full data range. ``s`` with fewer than 2 distinct finite
    values AFTER those subsets yields ``DensityReport(nan, nan, nan)`` —
    NaN, never 0. The Wald SE of theta is reported alongside p and theta
    (issue #41): it stays finite when p underflows to 0.0 and is NaN
    whenever p is NaN.

    Binning (issue #43): a bin edge is ALWAYS pinned at the cutoff — edges
    are built per side (``n_bins`` split proportionally to the side ranges,
    min 2 bins per side) over ``[-window, window]`` when a window is given,
    else over ``[min(s), max(s)]``. The old single ``linspace(min, max)``
    let one bin straddle 0, assigning its observations wholesale to the sign
    of the bin mid — mixing the sides, attenuating theta, and letting far-
    tail mass silently steer the side split. Per-side widths can differ, so
    the GLM carries a log-bin-width exposure offset (counts ~ Poisson(width
    * exp(X beta))); without it the width ratio itself would masquerade as a
    jump of log(w_r/w_l). Support entirely on one side of 0 has no jump to
    test and reports NaN.

    The IRLS starts at ``beta = [log(mean(counts)) - mean(offset), 0, 0,
    0]`` (issue #42: the zero start needed ~mean-count iterations and
    silently exited the cap on ~100-count bins, reporting a seed-noisy
    fabricated p; the mean start converges in ~4). A fit that still exhausts
    ``max_iter`` without converging reports NaN — never the statistic of an
    unconverged beta.

    Small-sample guard (issue #44): fewer than ``min_per_side`` observations
    on either side of the cutoff (side convention matching the bin
    indicator: ``s >= 0`` counts right) is refused with NaN — a 4-parameter
    GLM on <= 2 informative bins returned Epoch-shaped fabrications like
    theta = -175 at 20/1. Every refusal states its reason in ``note`` and
    carries ``n_left``/``n_right`` where they were computed.
    """
    if window is not None and not window > 0:
        raise ValueError(f"window must be > 0, got {window!r}")
    if n_bins < 4:
        raise ValueError(f"n_bins must be >= 4 (2 per side), got {n_bins}")
    nan = float("nan")
    s = np.asarray(s, dtype=float).ravel()
    s = s[np.isfinite(s)]
    if window is not None:
        s = s[np.abs(s) <= window]
    if np.unique(s).size < 2:
        return DensityReport(
            p_value=nan, theta=nan, se=nan,
            note="fewer than 2 distinct finite signed distances",
        )
    n_left = int((s < 0).sum())
    n_right = int((s >= 0).sum())
    if min(n_left, n_right) < min_per_side:
        return DensityReport(
            p_value=nan, theta=nan, se=nan, n_left=n_left, n_right=n_right,
            note=(
                f"fewer than min_per_side={min_per_side} observations on one "
                f"side of the cutoff (n_left={n_left}, n_right={n_right})"
            ),
        )
    lo = -float(window) if window is not None else float(s.min())
    hi = float(window) if window is not None else float(s.max())
    if not (lo < 0.0 < hi):
        # every observation on one side of the cutoff: no jump to test
        return DensityReport(
            p_value=nan, theta=nan, se=nan, n_left=n_left, n_right=n_right,
            note="support does not straddle the cutoff",
        )
    # per-side edges pinned at 0 (issue #43); np.histogram closes the last bin
    k_l = int(round(n_bins * (-lo) / (hi - lo)))
    k_l = min(max(k_l, 2), n_bins - 2)
    edges = np.concatenate(
        [np.linspace(lo, 0.0, k_l + 1)[:-1], np.linspace(0.0, hi, n_bins - k_l + 1)]
    )
    counts, _ = np.histogram(s, bins=edges)
    offset = np.log(np.diff(edges))  # exposure: per-bin width
    mids = 0.5 * (edges[:-1] + edges[1:])
    side = (mids >= 0).astype(float)
    X = np.c_[np.ones(n_bins), mids, side, mids * side]
    # Poisson GLM via IRLS
    beta = np.array(
        [np.log(max(counts.mean(), 1e-12)) - float(np.mean(offset)), 0.0, 0.0, 0.0]
    )
    converged = False
    for _ in range(max_iter):
        mu = np.exp(np.clip(offset + X @ beta, -30, 30))
        W = mu
        z = X @ beta + (counts - mu) / np.maximum(mu, 1e-12)
        WX = X * W[:, None]
        beta_new = np.linalg.pinv(X.T @ WX) @ (WX.T @ z)
        if np.max(np.abs(beta_new - beta)) < 1e-10:
            beta = beta_new
            converged = True
            break
        beta = beta_new
    if not converged:
        return DensityReport(
            p_value=nan, theta=nan, se=nan, n_left=n_left, n_right=n_right,
            note=f"IRLS did not converge within max_iter={max_iter} iterations",
        )
    mu = np.exp(np.clip(offset + X @ beta, -30, 30))
    cov = np.linalg.pinv(X.T @ (X * mu[:, None]))
    se = float(np.sqrt(max(cov[2, 2], 0.0)))
    theta = float(beta[2])
    p = float(2 * stats.norm.sf(abs(theta / se))) if se > 0 else float("nan")
    return DensityReport(
        p_value=p, theta=theta, se=se if se > 0 else nan,
        n_left=n_left, n_right=n_right,
    )


def density_test(
    dataset: Dataset,
    d: Discovery,
    n_bins: int = 20,
    *,
    window: float | None = None,
) -> DensityReport:
    return binned_poisson_jump(signed_distance(dataset, d), n_bins, window=window)
