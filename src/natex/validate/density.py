"""Could rows have chosen their side of a cutoff? Then their number jumps there.

:func:`row_jump` counts all rows on the lattice of the data and applies the calibrated jump
test of ``natex.sweep`` at the frozen cutoff. The ratio of rows on the two sides comes with
an interval, so that "no jump seen" can be told from "could not have seen one".
:func:`density_test` does this at the boundary of a LoRD3 discovery.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy import stats

from natex.data.spec import Dataset
from natex.rdd.lord3 import Discovery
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
        """Standard error of the logarithm of the ratio, infinite when a side may be empty."""
        if self.low == 0:
            return float("inf")
        return float(np.log(self.high / self.low) / (2 * stats.norm.ppf(0.975)))

    @property
    def passed(self) -> bool | None:
        """False: rows sorted themselves. None: a sizeable jump would have been missed.

        The interval comes from a more flexible curve than the p-value. It has to rule out
        equal numbers, too, or else the bend of a lopsided distribution looks like a jump.
        """
        small = 1 / MATERIAL < self.low and self.high < MATERIAL
        if self.p_value <= ALPHA and not small and not self.low <= 1 <= self.high:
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


def stretches(x: np.ndarray, c: float) -> np.ndarray:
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
    best = min(fits, key=lambda f: f[0])  # it is chosen for a good fit and may be too stiff
    looser = [f for f in fits if f[1].shape[1] >= best[1].shape[1] + 2]
    _, X, b, rss = min(looser, key=lambda f: (f[1].shape[1], f[0]), default=best)
    cov = np.linalg.inv(X.T @ X) * max(1.0, rss / (m - X.shape[1]))
    at = np.r_[(X[first, :-1] + X[first - 1, :-1]) / 2, 0.0]
    sides = np.stack([at, np.r_[at[:-1], 1.0]])
    return RowJump(p, *_ratio(np.maximum(sides @ b, EMPTY), sides @ cov @ sides.T,
                              m - X.shape[1]))


def _ratio(level: np.ndarray, V: np.ndarray, dof: int) -> tuple[float, float, float]:
    """(rows above for every row below, 95% interval) from the two levels on the square-root
    scale. The interval holds every ratio that is not clearly wrong (Fieller). When the side
    below may be empty it has no upper end, but still a lower one."""
    q2, (below, above) = stats.t.ppf(0.975, dof) ** 2, level
    a, b, c = below**2 - q2 * V[0, 0], below * above - q2 * V[0, 1], above**2 - q2 * V[1, 1]
    root = np.sqrt(max(b**2 - a * c, 0.0))
    low = max((b - root) / a, 0.0) if a > 0 or c > 0 else 0.0
    high = (b + root) / a if a > 0 else np.inf
    return tuple(float(r**2) for r in (above / below, low, high))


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
    windows = slice(first - h, first), slice(first, first + h)
    rows, usual = (
        np.array([n[i].sum() for i in windows]) for n in ((v / 2) ** 2 - 3 / 8, expected)
    )
    away = (place < -h) | (place >= h)  # what moved is not the usual scatter
    noise = max(1.0, float(((v - fitted)[away] ** 2).sum()) / max(1, away.sum() - q.shape[1]))
    return RowJump(p, *_ratio(2 * np.sqrt((rows + 3 / 8) / usual), np.diag(noise / usual),
                              m - q.shape[1]))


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
    ok = np.isfinite(x) & (True if unit is None else unit >= 0)
    x, unit = stretches(x[ok], c), None if unit is None else unit[ok]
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
