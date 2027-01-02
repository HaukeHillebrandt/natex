"""The season: what comes back every year, or every week, is no break.

Ice cream sells in summer and offices are empty on Sundays. Left in the data, such a pattern
hides a jump, and the way from winter to summer looks like one. It is measured so that a real
break stays where it is:

1. The trend at every month is a line through the year before and the year after, with weights
   that cancel whatever repeats every twelve months.
2. The pattern is the MEDIAN distance of January, February, ... to that trend over the years.
   A jump disturbs the months of one year only, so it does not enter the pattern.
3. The pattern counts only if the months differ by more than the years do: an analysis of
   variance for repeated measurements, with degrees of freedom reduced for autocorrelated
   noise (Box 1954; Greenhouse and Geisser 1959).

Weekdays, quarters and counters ("period 1, 2, 3, ...") are treated alike.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats

from natex.data.parse import name_words

LEVEL = 0.01  # a pattern must be this clear before anything is taken out
TURNS = 3  # years needed to see what repeats every year
DAYS = 840  # with more days than this every bin holds whole weeks anyway


@dataclass(frozen=True)
class Cycle:
    """Where every row stands in a cycle: ``place`` = turn * length + step, -1 when unknown."""

    every: str  # "year", "week", "12 periods"
    length: int
    place: np.ndarray

    def cells(self, y: np.ndarray, rows: np.ndarray | None = None) -> tuple:
        """(mean, number of rows) of ``y`` for every step of every turn."""
        ok = np.isfinite(y) & (self.place >= 0)
        if rows is not None:
            ok &= rows
        size = int(self.place.max()) + 1
        n = np.bincount(self.place[ok], minlength=size).astype(float)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.bincount(self.place[ok], y[ok], minlength=size) / n, n

    def spread(self, pattern: np.ndarray) -> np.ndarray:
        """The pattern of the cycle, for every row (0 where the row's place is unknown)."""
        return np.where(self.place >= 0, pattern[self.place % self.length], 0.0)


def _cycle(every: str, length: int, turn: np.ndarray, step: np.ndarray) -> Cycle:
    known = np.isfinite(turn)
    first = turn[known].min() if known.any() else 0.0
    place = np.full(turn.size, -1)
    place[known] = ((turn - first) * length + step)[known].astype(int)
    return Cycle(every, length, place)


def cycles_of(name: str, x: np.ndarray, dated: bool) -> list[Cycle]:
    """The cycles a time axis can show. ``dated``: decimal years; otherwise whole periods."""
    known = np.isfinite(x)
    if known.sum() < 12:
        return []
    if dated:
        year = np.floor(x + 1e-9)
        start = np.where(known, year - 1970, 0).astype("datetime64[Y]").astype("datetime64[D]")
        after = np.where(known, year - 1969, 1).astype("datetime64[Y]").astype("datetime64[D]")
        length = (after - start).astype(float)
        inside = np.where(known, np.round((x - year) * length), 0.0)
        day = start + inside.astype("timedelta64[D]")
        month = (day.astype("datetime64[M]").astype(int) % 12).astype(float)
        out = [_cycle("year", 12, np.where(known, year, np.nan), month)]
        number = np.where(known, day.astype(int) + 3.0, np.nan)  # 1970 began on a Thursday
        days = np.unique(number[known])
        if days.size <= DAYS and np.median(np.diff(days)) <= 1.5:
            out.append(_cycle("week", 7, np.floor(number / 7), np.where(known, number % 7, 0)))
        return out
    if np.any(x[known] != np.round(x[known])):
        return []
    words = name_words(name)
    if words & {"year", "years", "yr", "fy", "age", "decade"}:
        return []
    named = [(k, n) for k, n in (("month", 12), ("quarter", 4), ("week", 52), ("day", 7),
                                 ("hour", 24)) if words & {k, f"{k}s"}]
    lengths = [n for _, n in named] or [12, 4, 7]
    return [_cycle(f"{n} {named[0][0] if named else 'period'}s", n, np.floor(x / n), x % n)
            for n in lengths]


def part_of_year(name: str, x: np.ndarray, dated: bool) -> np.ndarray | None:
    """The month, quarter or week of the year of every row, -1 where it is unknown; None if the
    column does not tell it."""
    for c in cycles_of(name, x, dated):
        if c.every in ("year", "12 months", "4 quarters", "52 weeks"):
            return np.where(c.place >= 0, c.place % c.length, -1)
    return None


def _smoother(w: np.ndarray, length: int):
    """Local lines with weights falling to zero one full cycle away, on the grid of places."""
    lag = np.arange(-length + 1, length)
    kernel = 1.0 - np.abs(lag) / length

    def around(v: np.ndarray, power: int) -> np.ndarray:
        full = np.convolve(v, (kernel * lag**power)[::-1])
        return full[length - 1: length - 1 + v.size]

    s0, s1, s2 = (around(w, p) for p in (0, 1, 2))
    det = s0 * s2 - s1**2
    line = det > 1e-9 * np.maximum(s0 * s2, 1e-300)

    def smooth(v: np.ndarray) -> np.ndarray:
        t0, t1 = around(w * v, 0), around(w * v, 1)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(line, (s2 * t0 - s1 * t1) / np.where(line, det, 1.0),
                            t0 / np.where(s0 > 0, s0, np.nan))

    return smooth


def _medians(v: np.ndarray, w: np.ndarray, k: np.ndarray, size: int) -> np.ndarray:
    """Weighted median of ``v`` in every class ``k`` (all occur), half way where weights tie."""
    order = np.lexsort((v, k))
    v, w, k = v[order], w[order], k[order]
    total = np.bincount(k, w, minlength=size)
    c = np.cumsum(w) - np.r_[0.0, np.cumsum(total)[:-1]][k]
    last = np.cumsum(np.bincount(k, minlength=size)) - 1
    low, high = (np.minimum(np.bincount(k, c < total[k] * (0.5 + e), minlength=size).astype(int)
                            + np.r_[0, last[:-1] + 1], last) for e in (-1e-9, 1e-9))
    return (v[low] + v[high]) / 2


def pattern_of(
    mean: np.ndarray, n: np.ndarray, length: int, shape: np.ndarray | None = None
) -> tuple[np.ndarray, float] | None:
    """(the repeating pattern, its p-value) from the mean of every step of every turn.

    ``shape`` is that of a break known by now (0 before it and 1 after it, for a jump), or a row
    for each of several: their sizes are estimated along with the trend (Speckman 1988), so
    nothing of them is left in the pattern.
    """
    have = np.isfinite(mean) & (n > 0)
    place = np.flatnonzero(have)
    if place.size < 2 * TURNS:
        return None
    turn, step = place // length, place % length
    steps = np.unique(step)
    full = np.bincount(turn, minlength=turn.max() + 1) >= 0.5 * steps.size
    if steps.size < 2 or full.sum() < TURNS or place.size < 2.5 * steps.size:
        return None
    w = np.zeros(mean.size)
    w[place] = n[place] / (n[place] + np.median(n[place]))  # shocks also hit well-filled months
    v = w[place]
    smooth = _smoother(w, length)

    def off_trend(z: np.ndarray) -> np.ndarray:
        full = np.zeros(mean.size)
        full[place] = z
        return z - smooth(full)[place]

    y, pattern, k = mean[place], np.zeros(length), np.searchsorted(steps, step)
    bends = [] if shape is None else [off_trend(z[place]) for z in np.atleast_2d(shape)]
    bends, root = np.array([b for b in bends if (v * b**2).sum() >= 1e-12]), np.sqrt(v)
    for _ in range(4):
        rest = off_trend(y - pattern[step])
        if bends.size:
            rest = rest - np.linalg.lstsq((bends * root).T, rest * root, rcond=None)[0] @ bends
        rest = rest + pattern[step]
        pattern[steps] = _medians(rest, v, k, steps.size)
        pattern[steps] -= np.average(pattern[step], weights=n[place])
    # do the steps of the cycle differ by more than the turns do?
    total = np.bincount(step, v, minlength=length)[steps]
    middle = np.bincount(step, v * rest, minlength=length)[steps] / total
    noise = rest - middle[k]
    between = float((total * (middle - np.average(middle, weights=total)) ** 2).sum())
    within = float((v * noise**2).sum())
    df = steps.size - 1.0, place.size - steps.size - full.sum() + 1.0
    if df[1] < 2:
        return None
    if within <= 0:
        return (pattern, 0.0) if between > 0 else None
    near = np.diff(place) == np.diff(place).min()
    rho = float(np.clip((noise[1:] * noise[:-1])[near].sum()
                        / max((noise[:-1][near] ** 2).sum(), 1e-300), 0.0, 0.98))
    corr = rho ** np.abs(np.subtract.outer(np.arange(steps.size), np.arange(steps.size)))
    centred = corr - corr.mean(axis=0) - corr.mean(axis=1)[:, None] + corr.mean()
    shrink = float(np.trace(centred) ** 2 / (df[0] * (centred**2).sum()))
    f = (between / df[0]) / (within / df[1])
    return pattern, float(stats.f.sf(f, shrink * df[0], shrink * df[1]))


@dataclass(frozen=True)
class Season:
    values: np.ndarray  # what the season adds to every row, zero on average
    every: str


def _clearest(cycles: list[Cycle], cells) -> tuple[Cycle, np.ndarray] | None:
    """The most evident of several possible cycles of a counter."""
    found = [(c, r) for c in cycles if (r := pattern_of(*cells(c))) is not None]
    if not found:
        return None
    c, (pattern, p) = min(found, key=lambda f: f[1][1])
    return (c, pattern) if p * len(cycles) <= LEVEL else None


def seasonal(
    y: np.ndarray, cycles: list[Cycle], group: np.ndarray | None = None,
    shape: np.ndarray | None = None,
) -> Season | None:
    """What repeats in ``y``; None when nothing clearly does.

    With ``group`` (1 inside, 0 outside, NaN neither): what repeats in the others, and for the
    group's rows also what repeats in its gap to them. ``shape``: see ``pattern_of``.
    """
    total, every, rest = np.zeros(y.size), [], y
    steps = [[c] for c in cycles] if cycles and cycles[0].every == "year" else [cycles]
    for choice in steps if cycles else []:  # months and weekdays both; one cycle for a counter
        views = [(None, lambda c, rest: c.cells(rest, None if group is None else group == 0))]
        if group is not None:
            views.append((group == 1, lambda c, rest: _gap(c, rest, group)))
        for rows, cells in views:
            best = _clearest(choice, lambda c: (  # noqa: B023
                *cells(c, rest), c.length, None if shape is None else np.stack(
                    [c.cells(z)[0] for z in np.atleast_2d(shape)])))
            if best is None:
                continue
            c, pattern = best
            part = c.spread(pattern)
            part = part if rows is None else np.where(rows, part, 0.0)
            total, rest = total + part, rest - part
            every.append(c.every)
    return Season(total, " and every ".join(dict.fromkeys(every))) if every else None


def _gap(c: Cycle, y: np.ndarray, group: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    (m1, n1), (m0, n0) = c.cells(y, group == 1), c.cells(y, group == 0)
    both = (n1 > 0) & (n0 > 0)
    return np.where(both, m1 - m0, np.nan), np.where(
        both, n1 * n0 / np.maximum(n1 + n0, 1.0), 0.0)
