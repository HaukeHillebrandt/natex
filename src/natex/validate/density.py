"""Could rows have chosen their side of a cutoff? Then their number jumps there.

:func:`row_jump` counts all rows on the lattice of the data and applies the calibrated jump
test of ``natex.sweep`` at the frozen cutoff. The ratio of rows on the two sides comes with
an interval, so that "no jump seen" can be told from "could not have seen one".
:func:`density_test` does this at the boundary of a LoRD3 discovery.

:func:`binned_poisson_jump` is the statistic for DECLARED thresholds (bunching), where no
search took place.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy import stats

from natex.data.spec import Dataset
from natex.rdd.lord3 import Discovery
from natex.rdd.roles import steady
from natex.sweep.breaks import BreakScanner, smooth_bases, tail_p_value
from natex.sweep.designs import _align, count_grid
from natex.validate.placebo import across

ALPHA = 0.05
MATERIAL = 1.25  # a smaller imbalance than this does not disqualify a cutoff
SIZEABLE = 2.0  # a check that cannot rule out this imbalance has not shown anything
EMPTY = 2 * np.sqrt(3 / 8)  # the transformed count of an empty bin
REACH = 3  # rows count up to this many times the distance from the cutoff to the nearer end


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


NOTHING = RowJump(*[float("nan")] * 4, "too few distinct or round values beside the cutoff")


def lattice_step(x: np.ndarray) -> float | None:
    """The measuring unit of values that are whole multiples of one, else None."""
    v = np.unique(x)
    if v.size < 2:
        return None
    step = float(np.min(np.diff(v)))
    k = (v - v[0]) / step
    return step if k[-1] < 1e9 and _whole(k) else None


def _whole(k: np.ndarray) -> bool:
    return np.allclose(k, np.round(k), rtol=0, atol=0.01)


def heaps(x: np.ndarray) -> float | None:
    """Distance between the round numbers that attract rows (10 for guessed ages), else None.

    More rows lie at such numbers than next to them, also when the tallest pile is left out: a
    pile at zero or at the age of retirement is no guess.
    """
    step = lattice_step(x)
    if step is None or not _whole(x / step):
        return None
    k = np.round(x / step)
    best = 1
    for period in (2, 5, 10, 20, 25, 50, 100, 1000):
        apart = best if period % best == 0 else 1
        # the round number at which a row lies, just above which it lies, just below which
        at, above, below = (v[(v % period == 0) & (v - apart >= k.min()) & (v + apart <= k.max())]
                            for v in (k, k - apart, k + apart))
        numbers, rows = np.unique(at, return_counts=True)
        if numbers.size < 4:
            break
        tallest = numbers[rows.argmax()]
        here = (at != tallest).sum()
        beside = ((above != tallest).sum() + (below != tallest).sum()) / 2
        if here > 1.2 * beside and here - beside > 4 * np.sqrt(here + beside / 2):
            best = period
    return best * step if best > 1 else None


def _repeated(x: np.ndarray) -> bool:
    """Do rows share a value far more often than chance lets them, like pupils who are
    described by the poverty of their school? People who share an age do not: there are so
    few ages that independent rows fill them just as well.
    """
    values, count = np.unique(x, return_counts=True)
    if values.size < 2 or np.median(count) < 2:
        return False
    edges = np.unique(np.quantile(x, np.linspace(0, 1, 11)))  # as dense inside as between them
    rows = np.histogram(x, edges)[0]
    places = np.maximum(np.diff(edges) / np.diff(values).min(), 1.0)
    by_chance = (places * -np.expm1(-rows / places)).sum()
    return bool(values.size <= 2 / 3 * by_chance)


def countable(x: np.ndarray, c: float, unit: np.ndarray | None = None) -> np.ndarray:
    """The positions to count around a cutoff: repeated rows of a unit that hardly moves count
    once, also when nobody names the unit."""
    still = steady(x, unit)
    if still is not None:
        x = still[np.unique(np.where(np.isfinite(still), unit, -1), return_index=True)[1]]
    x = x[np.isfinite(x)]
    return _stretches(np.unique(x) if still is None and _repeated(x) else x, c)


def _stretches(x: np.ndarray, c: float) -> np.ndarray:
    """Guessed values pile up at round numbers. They are counted per stretch between two round
    numbers, from the cutoff on."""
    heap = heaps(x)
    return x if heap is None else c + np.floor((x - c) / heap + 1e-6) * heap


def _alike(x: np.ndarray, unit: np.ndarray, edges: np.ndarray) -> float:
    """How many rows of a unit are one piece of news about where rows lie?

    All of them when units stand still, one when each row falls anywhere. This compares how
    much the numbers of rows that a unit has in every two neighbouring bins vary with what
    they would do if its rows had nothing in common.
    """
    place = np.searchsorted(edges[::2], x, side="right")
    ids = np.unique(unit, return_inverse=True)[1]
    size, share = np.bincount(ids)[ids], np.bincount(place)[place] / x.size
    pair = np.unique(ids * edges.size + place, return_inverse=True)[1]
    count = np.bincount(pair)[pair]
    varies = (count - 2 * size * share + size.mean() * share).sum()
    return max(1.0, float(varies / (1 - share).sum()))


def _bases(m: int) -> list[np.ndarray]:
    """Orthonormal columns of every smooth curve considered for the counts in ``m`` bins."""
    out = []
    for _, B in smooth_bases(np.linspace(0, 1, m), np.ones(m), max(2, m // 3)):
        q, r = np.linalg.qr(np.c_[np.ones(m), B])
        size = np.abs(np.diag(r))
        q = q[:, size > 1e-9 * size.max()]
        if q.shape[1] <= m - 4:
            out.append(q)
    return out


def _level(v: np.ndarray, bases: list[np.ndarray], first: int, p: float) -> RowJump:
    """Rows above over rows below when the level shifts at bin ``first`` and stays there."""
    m = v.size
    above = (np.arange(m) >= first).astype(float)
    fits = []
    for q in bases:
        X = np.c_[q, above]
        if np.linalg.matrix_rank(X) == X.shape[1]:
            b = np.linalg.lstsq(X, v, rcond=None)[0]
            rss = float(((v - X @ b) ** 2).sum())
            fits.append((m * np.log(rss / m + 1e-12) + X.shape[1] * np.log(m), X, b, rss))
    if not fits:
        return NOTHING
    best = int(np.argmin([f[0] for f in fits]))  # one step looser than the best smooth curve
    _, X, b, rss = fits[min(best + 1, len(fits) - 1)]
    cov = np.linalg.inv(X.T @ X) * max(1.0, rss / (m - X.shape[1]))
    at = np.r_[(X[first, :-1] + X[first - 1, :-1]) / 2, 0.0]
    left, right = max(float(at @ b), EMPTY), max(float(at @ b + b[-1]), EMPTY)
    slope = -2 / left * at + 2 / right * np.r_[at[:-1], 1.0]
    middle, width = 2 * np.log(right / left), float(np.sqrt(slope @ cov @ slope))
    return RowJump(p, *_interval(middle, width, m - X.shape[1]))


def _interval(log_ratio: float, se: float, dof: int) -> tuple[float, float, float]:
    reach = stats.t.ppf(0.975, dof) * se
    return tuple(float(np.exp(log_ratio + s * reach)) for s in (0, -1, 1))


def _moved(
    v: np.ndarray, bases: list[np.ndarray], first: int, rng: np.random.Generator, replicas: int,
) -> RowJump:
    """Did rows close to the cutoff move across it?

    They leave a dip on one side, a bump on the other and nothing farther away. So rows are
    compared in windows of equal width just below and just above, after the best smooth curve
    has been taken out, and the largest difference of all widths is calibrated with counts
    drawn from that curve.
    """
    m = v.size
    widths = [h for h in (1, 2, 3, 4, 6, 8, 12, 16, 24) if h <= min(first, m - first, m // 4)]
    place = np.arange(m) - first
    sides = np.stack([(np.where(place < 0, -1.0, 1.0) * ((place >= -h) & (place < h)))
                      for h in widths], axis=1)
    apart = [sides - q @ (q.T @ sides) for q in bases]
    k = np.array([q.shape[1] for q in bases])[:, None]

    def largest(V: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(largest squared difference, its width, best curve) for every column of counts."""
        rss = (V**2).sum(axis=0) - np.stack([((q.T @ V) ** 2).sum(axis=0) for q in bases])
        rss = np.maximum(rss, 1e-9)
        best = np.argmin(m * np.log(rss / m) + k * np.log(m), axis=0)
        gain = np.stack([(a.T @ V) ** 2 / (a**2).sum(axis=0)[:, None] for a in apart])
        noise = np.maximum(rss / (m - k), 1.0)
        column = np.arange(V.shape[1])
        z = gain[best, :, column] / noise[best, column][:, None]
        return z.max(axis=1), z.argmax(axis=1), best

    z, widest, best = (r[0] for r in largest(v[:, None]))
    q, h = bases[best], widths[widest]
    fitted = q @ (q.T @ v)
    expected = np.maximum((fitted / 2) ** 2 - 3 / 8, 0.05)
    drawn = 2 * np.sqrt(rng.poisson(expected[:, None], (m, replicas)) + 3 / 8)
    p = tail_p_value(largest(drawn)[0], float(z))
    rows = np.array([((v[i] / 2) ** 2 - 3 / 8).sum() + 0.5 for i in (
        slice(first - h, first), slice(first, first + h))])
    usual = np.array([expected[first - h:first].sum(), expected[first:first + h].sum()])
    noise = max(1.0, float(((v - fitted) ** 2).sum()) / (m - q.shape[1]))
    return RowJump(p, *_interval(float(np.diff(np.log(rows / usual))[0]),
                                 float(np.sqrt(noise * (1 / rows).sum())), m - q.shape[1]))


def row_jump(
    x: np.ndarray, c: float, rng: np.random.Generator, unit: np.ndarray | None = None,
    replicas: int = 199,
) -> RowJump:
    """Test whether the number of rows jumps at the frozen cutoff ``c``.

    Two questions share the p-value: does the number of rows change there for good, and did
    rows close to it move across? The ratio belongs to the clearer answer. Rows of a unit are
    counted where they are, because its average hides a year in which it got over the cutoff;
    the counts are divided by the number of rows that make one observation.
    """
    if unit is None:
        x = countable(x, c)
    else:
        ok = np.isfinite(x) & (unit >= 0)
        x, unit = _stretches(x[ok], c), unit[ok]
    low, high = np.quantile(x, [0.01, 0.99]) if x.size else (c, c)
    near = np.abs(x - c) <= REACH * min(c - low, high - c)  # a long tail tells nothing about c
    x, unit = x[near], None if unit is None else unit[near]
    few = RowJump(*[float("nan")] * 4, "too few rows or distinct values to count them")
    if x.size < 50 or np.unique(x).size < 8:
        return few
    edges = _align(count_grid(x, False), c)
    alike = 1.0 if unit is None else _alike(x, unit, edges)
    if x.size < 50 * alike:
        return few
    v = 2 * np.sqrt(np.histogram(x, edges)[0] / alike + 3 / 8)
    middle, m = (edges[1:] + edges[:-1]) / 2, edges.size - 1
    first = int(np.searchsorted(edges[:-1], c - 1e-9 * (edges[1] - edges[0])))
    if min(first, m - first) < 4 or m < 10:
        return NOTHING
    scanner = BreakScanner(middle, edges[:-1], np.ones(m), end=edges[1:], kinds=("jump",),
                           min_side=5, min_bins=5, per_df=3, at=c)
    bases = _bases(m)
    level = _level(v, bases, first, scanner.scan(v, rng, replicas=replicas)["jump"].p_value)
    if not np.isfinite(level.p_value):
        return NOTHING
    moved = _moved(v, bases, first, rng, replicas)
    clearer = moved if moved.p_value < min(level.p_value, ALPHA / 2) else level
    return replace(clearer, p_value=min(1.0, 2 * min(level.p_value, moved.p_value)))


def density_test(
    dataset: Dataset, d: Discovery, rng: np.random.Generator | None = None,
) -> RowJump:
    """:func:`row_jump` at the frozen boundary of a LoRD3 discovery. It can speak against a
    design, never for it (audit item 6). "Above" is the side that the discovery's normal
    points to."""
    if rng is None:
        raise ValueError("pass an explicit numpy Generator")
    return row_jump(*across(dataset, d), rng)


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

    Non-finite ``s`` are dropped; ``window`` (issue #42) then restricts the fit to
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
