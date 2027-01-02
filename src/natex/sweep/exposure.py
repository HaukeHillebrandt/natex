"""From which date on does an amount matter more, or less? Difference-in-differences without groups.

``did`` compares one group with all others. Often there is no group but an amount that was there
before: the share of low-wage workers in a county, the distance to a border, the size of a firm.
A minimum wage bites where wages were low, a subsidy helps small firms. The outcome then depends
on the amount in another way from that date on.

In every period the outcome gets a slope on the amount. For a yes/no column this is exactly the gap
between the two groups, so the series of slopes takes the place of the series of gaps: the same
scanner looks for a jump or a bend at an unknown date, against a course that may drift gently
(:mod:`natex.sweep.did`). There are two kinds of tables.

*Rows* (sales, patients, models), each with an amount of its own. All rows share one curve of the
outcome along the amount, and it is taken out together with the slopes. Otherwise a new kind of
buyers who pay other amounts would look like a new price: the slope of a curve depends on where the
rows lie. How uncertain a slope is can be read from the rows inside the period if they are
independent. Each amount has its own noise, since large firms often vary more than small ones.

*Units* (counties, firms) that keep their amount. Each unit has a level of its own, so units may
come and go, and whatever is fixed about them says nothing. Units and not rows are independent.
So a second p-value comes from handing the amounts out to the units at random, a few hundred times,
with the complete search repeated each time. The larger of the two p-values counts: one says that
the course of the slopes breaks, the other that it is this amount and not a few restless units.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Iterator, Sequence
from dataclasses import dataclass, replace

import numpy as np

from natex.data.parse import name_parts
from natex.sweep.breaks import (
    LR_CRIT_95,
    BreakScanner,
    BreakTest,
    bin_series,
    tail_p_value,
    untestable,
)
from natex.sweep.columns import ColumnTable, Variable
from natex.sweep.derived import raw
from natex.sweep.did import COURSE, DID_BINS, INSIDE_DF, _gap_scanner
from natex.sweep.season import Cycle, _clearest
from natex.sweep.subset import _cells, _over, _precision, _step

FEWEST_ROWS = 60
FEWEST_PERIODS = 10
FEWEST_UNITS = 12  # with fewer, one unusual unit decides
PER_PERIOD = 8  # rows that a slope needs; times with fewer join the next
REACH = 3.0  # an amount counts at most as much as one so many quartile ranges beyond a quartile
CLASSES = 8  # of amounts, each with a noise of its own
PRIOR = 10.0  # rows that say how large the noise of a period usually is
TOGETHER = 2.0  # standard errors by which rows of one place are alike before it counts
FIRST_LOOK, PERMUTATIONS = 99, 499  # times that amounts are handed out at random
QUIET = 4.0  # a unit that hardly moves by itself counts at most as much as so many usual ones
MOST_AMOUNTS = 24  # of one table: every one of them is asked about every outcome
EARLY = 1 / 8  # of the periods of a unit say what it had at first
KEEPS = 0.9  # share of the variance of an amount between units from which on they "keep" it
LASTS = 0.5  # the same for what the first periods say about the later ones
TIMED = 0.9  # share of the variance between periods from which on a column only tells the time
KNOWS = 0.05  # an amount that leaves so little of what it leaves of the next year knows the outcome


@dataclass(frozen=True)
class SlopeSeries:
    """How much an outcome depends on an amount, period by period."""

    center: np.ndarray
    start: np.ndarray
    end: np.ndarray
    slope: np.ndarray  # of the outcome on the amount
    spread: np.ndarray  # squared distances of the amounts from their mean, added up
    rows: np.ndarray
    fewer: np.ndarray  # rows with more than the middle amount or with less, whichever are fewer
    noise: tuple[np.ndarray, float] | None = None  # variance of every slope if the rows are
    # independent, and its degrees of freedom
    cells: UnitCells | None = None  # where units keep their amount

    # the names under which the methods for two groups know the same things
    @property
    def difference(self) -> np.ndarray:
        return self.slope

    @property
    def weights(self) -> np.ndarray:
        return self.spread

    @property
    def n_treated(self) -> np.ndarray:
        return self.fewer

    @property
    def n_control(self) -> np.ndarray:
        return self.fewer

    panel = False  # a slope needs rows, and not only periods


@dataclass(frozen=True)
class UnitCells:
    """Units that keep their amount, period by period."""

    value: np.ndarray  # units × periods: average of the outcome, anything where nobody was seen
    weight: np.ndarray  # how much it says, 0 where nobody was seen
    amount: np.ndarray  # one per unit

    @property
    def even(self) -> bool:
        """Does every unit weigh the same in all periods? Then all is a matter of sums."""
        return bool(np.ptp(self.weight, axis=1).max() <= 1e-12 * self.weight.max())

    def slopes(self, amounts: np.ndarray) -> np.ndarray:
        """Slope per period (rows) for every column of ``amounts``, one amount per unit.

        Least squares with a level for every unit and every period (Frisch-Waugh). One constant
        cannot be known, since each unit's level takes up what its amount always does: the slopes
        are zero on average.
        """
        w, each = self.weight, self.weight.sum(axis=1)
        own = w * (self.value - ((w * self.value).sum(axis=1) / each)[:, None])
        if self.even:  # then all periods weigh the same
            off = amounts - each @ amounts / each.sum()
            shared = each[:, None] * own.sum(axis=0) / each.sum()
            return (own - shared).T @ off / (w[:, :1] * off**2).sum(axis=0)
        m = w.shape[1]
        pairs = (w[:, :, None] * w[:, None, :] / each[:, None, None]).reshape(w.shape[0], -1)

        def solve(left: np.ndarray, right: np.ndarray) -> np.ndarray:
            """Solution that is zero on average; the same for all periods is no information."""
            size = np.trace(left, axis1=-2, axis2=-1)[..., None, None] / m**2
            return np.linalg.solve(left + size * (1 + 1e-9 * m * np.eye(m)), right)

        every = np.diag(w.sum(axis=0)) - pairs.sum(axis=0).reshape(m, m)
        out = np.empty((m, amounts.shape[1]))
        size = max(1, int(2e7 // m**2))
        for i in range(0, amounts.shape[1], size):
            a = amounts[:, i: i + size] - each @ amounts[:, i: i + size] / each.sum()
            k = a.shape[1]
            first = _diagonal(w.T @ a) - (pairs.T @ a).T.reshape(k, m, m)
            second = _diagonal(w.T @ a**2) - (pairs.T @ a**2).T.reshape(k, m, m)
            sums = np.concatenate([np.swapaxes(first, 1, 2), np.broadcast_to(
                own.sum(axis=0)[None, :, None], (k, m, 1))], axis=2)
            shared = solve(every[None], sums)
            left = second - first @ shared[:, :, :m]
            right = (own.T @ a).T[:, :, None] - first @ shared[:, :, m:]
            out[:, i: i + size] = solve(left, right)[:, :, 0].T
        return out


def _diagonal(columns: np.ndarray) -> np.ndarray:
    """A diagonal matrix for every column."""
    m, k = columns.shape
    out = np.zeros((k, m, m))
    out[:, np.arange(m), np.arange(m)] = columns.T
    return out


def limits(a: np.ndarray) -> tuple[float, float]:
    """Between which amounts the rows are told apart. A single firm of ten thousand among shops of
    five would decide alone, so amounts beyond the limits count like the limits."""
    low, q1, q3, high = np.quantile(a, [0.05, 0.25, 0.75, 0.95])
    if q3 > q1:
        reach = REACH * (q3 - q1)
        return float(max(q1 - reach, a.min())), float(min(q3 + reach, a.max()))
    return float(low), float(high)


def middle(a: np.ndarray) -> float:
    """More than this is much, up to this is little. The median, unless many rows have the same."""
    mid = float(np.median(a))
    return mid if 0.2 <= (a > mid).mean() <= 0.8 else float(a.mean())


def periods_of(t: np.ndarray, split: float | None, per_period: int = PER_PERIOD) -> np.ndarray:
    """The first moment of every period: each time by itself, if it has enough rows, or together
    with the next ones. No period holds times on both sides of ``split``."""
    if np.unique(t).size > DID_BINS:
        return bin_series(t, max(1, min(DID_BINS, t.size // per_period)), split=split).start
    times, count = np.unique(t, return_counts=True)
    starts: list[float] = []
    side = np.zeros(times.size, bool) if split is None else times >= split
    for part in (~side, side):
        have, own = per_period, []
        for when, n in zip(times[part], count[part]):
            if have >= per_period:
                own.append(when)
                have = 0
            have += n
        if have < per_period and len(own) > 1:  # the last ones are too few for a period
            own.pop()
        starts += own
    return np.array(starts)


def _curve(u: np.ndarray) -> np.ndarray:
    """Columns for a smooth curve along amounts in [0, 1], without its straight part: the coarse
    ones first, then finer and finer ones."""
    knots = [q for q in np.quantile(u, [1 / 2, 1 / 4, 3 / 4, 1 / 8, 3 / 8, 5 / 8, 7 / 8])
             if 0 < q < 1]
    return np.c_[u**2, u**3, *(np.clip(u - q, 0, None) ** 3 for q in dict.fromkeys(knots))]


def _classes(a: np.ndarray) -> np.ndarray:
    """The class of every amount: up to ``CLASSES`` of equal size, ties together."""
    k = int(np.clip(a.size // 25, 1, CLASSES))
    cuts = np.quantile(a, np.arange(1, k) / k)
    return np.unique(np.searchsorted(cuts, a, side="right"), return_inverse=True)[1].ravel()


class _Amounts:
    """What all outcomes of the same rows share: the periods, the amounts and the scanner. The
    ``reason`` says in words why there are no slopes."""

    reason: str | None = None

    def _timed(self, t: np.ndarray, b: np.ndarray, much: np.ndarray, keep: np.ndarray) -> None:
        m = keep.size
        first, last = np.full(m, np.inf), np.full(m, -np.inf)
        np.minimum.at(first, b, t)
        np.maximum.at(last, b, t)
        rows = np.bincount(b, minlength=m).astype(float)
        fewer = np.bincount(b, much, m)
        self.keep, self._scanners = keep, {}
        self.period = dict(center=(np.bincount(b, t, m) / np.maximum(rows, 1))[keep],
                           start=first[keep], end=last[keep], rows=rows[keep],
                           fewer=np.minimum(fewer, rows - fewer)[keep])

    def scanner(self, s: SlopeSeries, kinds: tuple[str, ...], at: float | None) -> BreakScanner:
        """The scanner of ``did``. To build one costs more than to use it."""
        if (kinds, at) not in self._scanners:
            self._scanners[kinds, at] = _gap_scanner(s, kinds, at)
        return self._scanners[kinds, at]


class RowAmounts(_Amounts):
    """Rows that have an amount each, added up by period and class of amounts. A few sums then
    answer the question for every outcome.

    ``also`` are further columns that are held fixed, such as the brand of every row.
    """

    def __init__(self, t: np.ndarray, a: np.ndarray, *, split: float | None = None,
                 also: np.ndarray | None = None) -> None:
        n = t.size
        if n < FEWEST_ROWS:
            self.reason = f"only {n} complete rows (need {FEWEST_ROWS})"
            return
        low, high = limits(a)
        if not high > low:
            self.reason = "nearly all rows have the same amount"
            return
        self.time, a = t, np.clip(a, low, high)
        starts = periods_of(t, split)
        self.b = b = np.searchsorted(starts, t, side="right") - 1
        self.unit, m = float(a.std()), starts.size  # slopes are measured per standard deviation
        fixed = np.zeros((n, 0)) if also is None else also
        X, size = np.linalg.qr(np.c_[np.ones(n), a, fixed, _curve((a - low) / (high - low))])
        length, size = np.abs(np.diag(size)), np.sqrt((np.c_[
            np.ones(n), a, fixed, _curve((a - low) / (high - low))] ** 2).sum(axis=0))
        good = length > 1e-6 * size  # three amounts have no more shapes than a bend
        self.X = X[:, good][:, 1:] * np.sqrt(n)
        self.X[:, 0] = (a - a.mean()) / self.unit
        self.fixed = int(good[2: 2 + fixed.shape[1]].sum())  # columns that always stay
        self.kind = _classes(a)
        self.shape = m, int(self.kind.max()) + 1
        self.cell = b * self.shape[1] + self.kind
        p = self.X.shape[1]
        self.count = self._sums(np.ones(n))
        self.first = np.stack([self._sums(x) for x in self.X.T], axis=-1)
        self.second = np.empty((*self.shape, p, p))
        for i in range(p):
            for j in range(i + 1):
                self.second[..., i, j] = self.second[..., j, i] = self._sums(
                    self.X[:, i] * self.X[:, j])
        rows = self.count.sum(axis=1)
        spread = self.second[..., 0, 0].sum(axis=1) - self.first[..., 0].sum(axis=1) ** 2 / rows
        self.spread = spread * self.unit**2
        least = max(0.02 * np.median(spread / rows), 1e-9)  # less is a remainder of rounding
        self._timed(t, b, a > middle(a), spread > least * rows)
        if self.keep.sum() < FEWEST_PERIODS:
            self.reason = (f"only {int(self.keep.sum())} periods with different amounts (need "
                           f"{FEWEST_PERIODS})")
        self.course = self._course(t, np.bincount(b, t, m) / rows)

    def _sums(self, v: np.ndarray) -> np.ndarray:
        """``v`` added up in every period and class of amounts."""
        return np.bincount(self.cell, v, self.shape[0] * self.shape[1]).reshape(self.shape)

    def _course(self, t: np.ndarray, center: np.ndarray):
        """What it takes to move every row to the centre of its period (see ``did._at_center``)."""
        if np.abs(t - center[self.b]).max() <= 1e-9:
            return None
        first, span, most = t.min(), np.ptp(t), min(COURSE, t.size // 10)

        def curve(when: np.ndarray) -> np.ndarray:
            return np.polynomial.legendre.legvander(2 * (when - first) / span - 1, most)[:, 1:]

        here = curve(t)
        return (*np.linalg.qr(np.c_[np.ones(t.size), self.X, here]), curve(center)[self.b] - here)

    def at_center(self, y: np.ndarray) -> np.ndarray:
        """Every value as it would be at the centre of its period: less what happened to everybody
        since then or until then. Rows of one period are not from the same day."""
        if self.course is None:
            return y
        Q, R, way = self.course
        n, base, y = y.size, 1 + self.X.shape[1], y - y.mean()
        c, total = Q.T @ y, float(y @ y)
        left = np.maximum(total - np.cumsum(c**2)[base - 1:], 1e-12 * total + 1e-300)
        k = int(np.argmin(n * np.log(left) + np.log(n) * np.arange(left.size)))
        if k == 0:
            return y
        beta = np.linalg.solve(R[: base + k, : base + k], c[: base + k])
        return y + way[:, :k] @ beta[base:]

    def weights_for(self, kinds: np.ndarray) -> np.ndarray:
        """Weights with which the classes of amounts have the shares ``kinds`` in every period."""
        n = self.count.sum(axis=1, keepdims=True)
        return kinds * n / np.maximum(self.count, 1)

    def regress(self, y: np.ndarray, w: np.ndarray) -> _Fit:
        """Least squares with a level and a slope for every period and one curve along the amount
        for all of them, with a weight for every period and class of amounts."""
        one, xy, yy = self._sums(y), np.stack([self._sums(y * x) for x in self.X.T], axis=-1), \
            self._sums(y**2)
        n = np.maximum((w * self.count).sum(axis=1), 1e-300)
        x_mean = (w[..., None] * self.first).sum(axis=1) / n[:, None]
        y_mean = (w * one).sum(axis=1) / n
        XX = (w[..., None, None] * self.second).sum(axis=1) - n[:, None, None] * (
            x_mean[:, :, None] * x_mean[:, None, :])
        XY = (w[..., None] * xy).sum(axis=1) - (n * y_mean)[:, None] * x_mean
        spread, keep = XX[:, 0, 0], self.keep
        size = np.where(keep, np.maximum(spread, 1e-300), 1.0)
        bent, slope = XX[:, 0, 1:] / size[:, None], XY[:, 0] / size
        left = (XX[:, 1:, 1:] - spread[:, None, None] * bent[:, :, None] * bent[:, None, :])
        gamma = _bent(left[keep].sum(axis=0), (XY[:, 1:] - (spread * slope)[:, None] * bent)[
            keep].sum(axis=0), float(((w * yy).sum(axis=1) - n * y_mean**2 - spread * slope**2)[
                keep].sum()), int(self.count[keep].sum()), self.fixed)
        theta = np.c_[slope - bent @ gamma, np.tile(gamma, (n.size, 1))]
        level = y_mean - (x_mean * theta).sum(axis=1)
        T = theta[:, None, :]
        rest = yy - 2 * (level[:, None] * one + (T * xy).sum(axis=-1)) + level[:, None] ** 2 * \
            self.count + 2 * level[:, None] * (T * self.first).sum(axis=-1) + np.einsum(
                "bi,bkij,bj->bk", theta, self.second, theta)
        off = self.second[..., 0, 0] - 2 * x_mean[:, :1] * self.first[..., 0] + (
            x_mean[:, :1] ** 2 * self.count)
        return _Fit(theta, level, spread, x_mean[:, 0], np.where(keep[:, None], np.maximum(
            rest, 0), 0.0), np.maximum(off, 0.0), int((gamma != 0).sum()))

    def left_over(self, y: np.ndarray, f: _Fit) -> np.ndarray:
        """What the model leaves over of every row; NaN in periods without a slope."""
        rest = (
            y - f.level[self.b] - f.theta[self.b, 0] * self.X[:, 0] - self.X[:, 1:] @ f.theta[0, 1:]
        )
        return np.where(self.keep[self.b], rest, np.nan)

    def slopes(self, y: np.ndarray, *, places: Iterable[np.ndarray] = (),
               independent: bool = True, w: np.ndarray | None = None) -> SlopeSeries:
        """Slope of ``y`` in every period, and its noise if the rows are ``independent``. They
        are not if the rows of one of the ``places`` (an id per row, -1 unknown) hang together."""
        shares = bool(np.isin(y, (0.0, 1.0)).all())
        z, given = self.at_center(y - y.mean()), w
        w = np.ones(self.shape) if w is None else w
        f = self.regress(z, w)
        # large firms often vary more than small ones, and say less
        if not shares and given is None:
            noisy = f.rest.sum(axis=0) / np.maximum(self.count[self.keep].sum(axis=0), 1)
            if float(np.median(noisy)) > 0:
                w = np.tile(np.clip(np.median(noisy) / np.maximum(noisy, 1e-300), 1 / QUIET, QUIET),
                            (self.shape[0], 1))
                f = self.regress(z, w)
        noise, keep = None, self.keep
        own = self._noise(self._sums(y) if shares else None, f) if independent else None
        if own is not None and not self._together(z, f, w, places):
            noise = (((w**2 * f.off * own[0]).sum(axis=1)[keep] / f.spread[keep] ** 2)
                     / self.unit**2, own[1])
        return SlopeSeries(
            slope=f.theta[keep, 0] / self.unit, spread=self.spread[keep], noise=noise, **self.period
        )

    def around(self, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Time, distance from the average amount and what is left of the outcome, for every row."""
        z = self.at_center(y - y.mean())
        f = self.regress(z, np.ones(self.shape))
        off = self.X[:, 0] - f.middle[self.b]
        return self.time, off, self.left_over(z, f) + f.theta[self.b, 0] * off

    def _noise(self, yes: np.ndarray | None, f: _Fit) -> tuple[np.ndarray, float] | None:
        """Noise variance of the rows in every period and class of amounts, and the degrees of
        freedom behind it: from what is left over there. For a yes/no outcome (``yes``: how many)
        it follows from the share: none of 19 is no proof where one or two are expected."""
        n, keep = self.count, self.keep
        used = float(n[keep].sum())
        df = used - 2 * keep.sum() - f.bends
        if df < INSIDE_DF:
            return None
        rows, size = np.maximum(n.sum(axis=1), 1), np.maximum(n[keep].sum(axis=0), 1)
        if yes is not None:
            usual = float(yes[keep].sum()) / used
            course = (yes.sum(axis=1) + PRIOR * usual) / (rows + PRIOR)
            along = (yes - n * course[:, None])[keep].sum(axis=0) / size
            p = np.clip(course[:, None] + along, 0.5 / used, 1 - 0.5 / used)
            return p * (1 - p), df
        expected = f.rest.sum(axis=0) / size * used / df
        usual = (n * expected).sum(axis=1)
        if not float(usual[keep].sum()) > 0:
            return None
        more = (f.rest.sum(axis=1) * used / df + PRIOR * usual / rows) / np.maximum(
            usual * (1 + PRIOR / rows), 1e-300)
        return expected * more[:, None], df

    def _together(self, y: np.ndarray, f: _Fit, w: np.ndarray,
                  places: Iterable[np.ndarray]) -> bool:
        """Do the rows of one place and period hang together? A good year of a town lifts all its
        shops, and if they are the large ones it also moves the slope. Then the sums over places
        and periods of what every row adds to the slope scatter more than the rows explain."""
        score = None
        for ids in places:
            if score is None:
                score = self.left_over(y, f) * w[self.b, self.kind] * (
                    self.X[:, 0] - f.middle[self.b])
            use = np.isfinite(score) & (ids >= 0)
            v, cell = score[use], np.unique(ids[use] * self.shape[0] + self.b[use],
                                            return_inverse=True)[1].ravel()
            squares = np.bincount(cell, v**2)
            pairs = squares**2 - np.bincount(cell, v**4)
            noise = float(np.sqrt(2 * max(pairs.sum(), 0.0)))
            if noise > 0 and (np.bincount(cell, v) ** 2 - squares).sum() > TOGETHER * noise:
                return True
        return False


@dataclass(frozen=True)
class _Fit:
    """A level and a slope for every period, and one curve for all."""

    theta: np.ndarray  # periods × columns of ``RowAmounts.X``: the slope, then the common curve
    level: np.ndarray
    spread: np.ndarray  # information about every slope
    middle: np.ndarray  # average amount of every period
    rest: np.ndarray  # periods × classes: squares left over
    off: np.ndarray  # periods × classes: squared distances from the average amount
    bends: int


def _bent(gram: np.ndarray, moment: np.ndarray, total: float, n: int, fixed: int = 0) -> np.ndarray:
    """Coefficients of as many of the columns, in their order, as BIC finds worth it, given their
    products with each other and with the outcome. The first ``fixed`` always stay."""
    p = moment.size
    out, size = np.zeros(p), np.sqrt(np.maximum(np.diag(gram), 0.0))
    if p == 0 or not size.max() > 0:
        return out
    L, c, good = np.zeros((p, p)), np.zeros(p), []
    for j in range(p):  # Cholesky; a column that the ones before it explain is left out
        if not size[j] > 1e-7 * size.max():
            continue
        row = np.zeros(p)
        for i in good:
            row[i] = (gram[i, j] / (size[i] * size[j]) - row @ L[i]) / L[i, i]
        rest = 1.0 - row @ row
        if rest < 1e-9:
            continue
        L[j], L[j, j] = row, np.sqrt(rest)
        c[j] = (moment[j] / size[j] - row @ c) / L[j, j]
        good.append(j)
    if not good:
        return out
    left = np.maximum(total - np.r_[0.0, np.cumsum(c[good] ** 2)], 1e-12 * total + 1e-300)
    least = sum(j < fixed for j in good)
    best = least + int(np.argmin((n * np.log(left) + np.log(n) * np.arange(left.size))[least:]))
    if best:
        some = good[:best]
        out[some] = np.linalg.solve(L[np.ix_(some, some)].T, c[some]) / size[some]
    return out


def _weights(count: np.ndarray, total: np.ndarray, squares: np.ndarray) -> np.ndarray:
    """What the average of a unit and period says: less if few rows are behind it, or if the unit
    moves more than others from one period to the next. A small county is restless. It never
    matters here which amount the unit has, so amounts can still be handed out at random."""
    some = _precision(count, total, squares)
    step = _step(_cells(_over(total, count)), some)
    known = np.isfinite(step) & (step > 0)
    if not known.any():
        return some
    typical = float(np.median(step[known]))
    step = np.where(known, step, typical)
    return some / np.maximum(step, typical / np.sqrt(QUIET)) ** 2


class UnitAmounts(_Amounts):
    """Units that keep their amount: every one of them is followed over time."""

    def __init__(self, t: np.ndarray, a: np.ndarray, unit: np.ndarray, *,
                 split: float | None = None) -> None:
        if t.size == 0:
            self.reason = "no complete rows"
            return
        times = np.unique(t)
        starts = times if times.size <= DID_BINS else bin_series(t, DID_BINS, split=split).start
        b = np.searchsorted(starts, t, side="right") - 1
        who = np.unique(unit, return_inverse=True)[1].ravel()
        amount = np.zeros(int(who.max()) + 1)
        amount[who] = a
        seen = np.bincount(who * starts.size + b, minlength=amount.size * starts.size).reshape(
            amount.size, starts.size) > 0
        units, periods = np.ones(amount.size, bool), np.ones(starts.size, bool)
        while True:  # units that are left with one period go, and periods with too few units
            units = units & ((seen & periods).sum(axis=1) >= 2)
            if units.sum() < FEWEST_UNITS:
                self.reason = (f"only {int(units.sum())} units that are seen twice or more (need "
                               f"{FEWEST_UNITS})")
                return
            low, high = limits(amount[units])
            if not high > low:
                self.reason = "nearly all units have the same amount"
                return
            here = seen & units[:, None]
            near, n = np.clip(amount, low, high)[:, None], np.maximum(here.sum(axis=0), 1)
            spread = (here * (near - (here * near).sum(axis=0) / n) ** 2).sum(axis=0)
            typical = float(np.median((spread / n)[periods & here.any(axis=0)]))
            least = max(0.02 * typical, 1e-9 * np.var(near[units]))
            keep = periods & (here.sum(axis=0) >= FEWEST_UNITS / 2) & (spread > least * n)
            if keep.sum() < FEWEST_PERIODS:
                self.reason = (f"only {int(keep.sum())} periods with units of different amounts "
                               f"(need {FEWEST_PERIODS})")
                return
            if (keep == periods).all():
                break
            periods = keep
        self.amount = near[units, 0]
        self.use = units[who] & periods[b]
        self.cell = ((np.cumsum(units) - 1)[who] * int(periods.sum()) + (
            np.cumsum(periods) - 1)[b])[self.use]
        self.shape, self.spread = (int(units.sum()), int(periods.sum())), spread[periods]
        self.time, self.unit = t[self.use], float(self.amount.std())
        self._timed(t[self.use], (np.cumsum(periods) - 1)[b[self.use]],
                    (np.clip(a, low, high) > middle(self.amount))[self.use],
                    np.ones(self.shape[1], bool))

    def slopes(self, y: np.ndarray, **_) -> SlopeSeries:
        y = y[self.use]
        y = y - y.mean()
        count, total, squares = (np.bincount(self.cell, v, self.shape[0] * self.shape[1]).reshape(
            self.shape) for v in (np.ones(y.size), y, y**2))
        cells = UnitCells(np.where(count > 0, total / np.maximum(count, 1), 0.0),
                          _weights(count, total, squares), self.amount)
        return SlopeSeries(slope=cells.slopes(self.amount[:, None])[:, 0], spread=self.spread,
                           cells=cells, **self.period)

    def around(self, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Time, distance from the average amount and what is left of the outcome, for every row."""
        y, who, b = y[self.use], self.cell // self.shape[1], self.cell % self.shape[1]
        rest, off = y - y.mean(), self.amount[who]
        for _ in range(25):  # levels of units and periods
            for ids in (who, b):
                rest = rest - (np.bincount(ids, rest) / np.maximum(np.bincount(ids), 1))[ids]
        return self.time, off - (np.bincount(b, off) / np.bincount(b))[b], rest


def ready_for(
    t: np.ndarray, y: np.ndarray, a: np.ndarray, unit: np.ndarray | None = None, *,
    split: float | None = None, known: dict[bytes, tuple] | None = None,
) -> tuple[RowAmounts | UnitAmounts, np.ndarray]:
    """What the complete rows share, and which rows these are. ``known`` keeps it for the other
    outcomes of the same amount."""
    ok = np.isfinite(t) & np.isfinite(y) & np.isfinite(a) & (True if unit is None else unit >= 0)
    key = np.packbits(ok).tobytes()
    if known is None or key not in known:
        made = RowAmounts(t[ok], a[ok], split=split) if unit is None else UnitAmounts(
            t[ok], a[ok], unit[ok], split=split)
        if known is None:
            return made, ok
        if len(known) >= 24:
            known.clear()
        known[key] = made, ok
    return known[key]


def slopes_of(
    t: np.ndarray, y: np.ndarray, a: np.ndarray, unit: np.ndarray | None = None, *,
    split: float | None = None, places: Iterable[np.ndarray] = (),
) -> SlopeSeries | str:
    """How much ``y`` depends on the amount ``a`` in every period, or why nobody can say.

    ``unit`` numbers the units that keep their amount (None: every row has its own)."""
    shared, ok = ready_for(t, y, a, unit, split=split)
    return shared.reason or shared.slopes(y[ok], places=[ids[ok] for ids in places])


@dataclass(frozen=True)
class ExposureBreak:
    series: SlopeSeries | None
    tests: dict[str, BreakTest]


def exposure_break(
    t: np.ndarray, y: np.ndarray, a: np.ndarray, rng: np.random.Generator, *,
    unit: np.ndarray | None = None, kinds: Sequence[str] = ("jump", "kink"), replicas: int = 499,
    at: float | None = None, places: Iterable[np.ndarray] = (), independent: bool = True,
    known: dict[bytes, tuple] | None = None,
) -> ExposureBreak:
    """Search every date for a jump or a bend in how much ``y`` depends on the amount ``a``.

    ``unit`` numbers the units that keep their amount (None: every row has its own), ``at`` tests
    one date fixed in advance. Rows that are ``independent`` show how uncertain a slope is, unless
    those of one of the ``places`` (an id per row, -1 unknown) turn out to hang together.
    """
    t, y, a = (np.asarray(v, dtype=float) for v in (t, y, a))
    shared, ok = ready_for(t, y, a, unit, split=at, known=known)
    if shared.reason is not None:
        return ExposureBreak(None, {k: untestable(k, shared.reason, int(ok.sum())) for k in kinds})
    y = y[ok]
    s = shared.slopes(y, places=[ids[ok] for ids in places], independent=independent)
    if float(np.ptp(s.slope)) * shared.unit <= 1e-9 * float(y.std()):
        why = "the outcome does not differ beyond what every unit and every period has anyway"
        return ExposureBreak(s, {k: untestable(k, why, y.size) for k in kinds})
    scanner = shared.scanner(s, tuple(kinds), at)
    if s.cells is None or scanner.reason is not None:
        tests = scanner.scan(s.slope, rng, replicas=replicas, noise=s.noise)
    else:
        s, tests = _handed_out(s, scanner, rng, replicas)
    if at is None and "jump" in tests and tests["jump"].p_value <= 0.05:
        tests["jump"] = _dated(tests["jump"], s, *shared.around(y))
    return ExposureBreak(s, {k: _with_rows(r, s) for k, r in tests.items()})


def _handed_out(
    s: SlopeSeries, scanner: BreakScanner, rng: np.random.Generator, replicas: int,
) -> tuple[SlopeSeries, dict[str, BreakTest]]:
    """The larger p-value of two: that of the scan, and how often amounts that are handed out to
    the units at random give a break as clear at some date.

    Amounts that mean nothing also show how much a slope moves from one period to the next by
    chance, which a dozen slopes alone can hardly tell. The scan uses that as long as the slopes
    do not move more than this, nor hang together."""
    def slopes(draws: int) -> np.ndarray:
        return s.cells.slopes(rng.permuted(np.tile(s.cells.amount[:, None], (1, draws)), axis=0))

    first = slopes(FIRST_LOOK)
    share = s.spread / s.spread.mean()
    step = np.diff(first, axis=0) ** 2 / (1 / share[1:] + 1 / share[:-1])[:, None]
    units, periods = s.cells.weight.shape
    df = min(FIRST_LOOK, (units - 2) * (periods - 1) / 2)
    if float(step.mean()) > 0:
        s = replace(s, noise=(float(step.mean()) / share, float(df)))
    tests = scanner.scan(s.slope, rng, replicas=replicas, noise=s.noise)
    todo = [k for k, r in tests.items() if r.p_value <= 0.15]
    if todo:
        own = {k: float(g[0]) for k, g in scanner.first_gains(s.slope[:, None]).items()}
        null = scanner.first_gains(first)
        most = min(PERMUTATIONS, replicas)
        if most > FIRST_LOOK and any(tail_p_value(null[k], own[k]) <= 0.15 for k in todo):
            more = scanner.first_gains(slopes(most - FIRST_LOOK))
            null = {k: np.r_[null[k], more[k]] for k in null}
        for k in todo:
            p = tail_p_value(null[k], own[k])
            tests[k] = replace(tests[k], p_value=max(tests[k].p_value, p),
                               p_sharp=max(tests[k].p_sharp, p))
    return s, tests


def _dated(r: BreakTest, s: SlopeSeries, t: np.ndarray, off: np.ndarray, rest: np.ndarray,
           bins: int = 3, least: int = 3) -> BreakTest:
    """``r`` with its date moved from the start of a period to the row after which the slope
    changed, where periods hold several times.

    Least squares over every gap between neighbouring rows. ``off``: how far the amount of every
    row is from the average, ``rest``: what is left of its outcome without levels and curve."""
    j = int(np.searchsorted(s.start, r.cutoff))
    lo, hi = s.start[max(j - bins, 0)], s.end[min(j + bins, s.end.size) - 1]
    use = np.isfinite(rest) & (t >= lo) & (t <= hi)
    if np.unique(t[use]).size <= np.sum((s.start >= lo) & (s.start <= hi)):
        return r  # every period is one moment
    order = np.argsort(t[use], kind="stable")
    t, off, rest = (v[use][order] for v in (t, off, rest))
    size, both = np.cumsum(off**2), np.cumsum(off * rest)
    k = np.arange(least, t.size - least + 1)
    k = k[(t[k] > t[k - 1]) & (size[k - 1] > 0) & (size[-1] > size[k - 1])]
    if k.size == 0:
        return r
    before, after = size[k - 1], size[-1] - size[k - 1]
    gain = (both[k - 1] - before / size[-1] * both[-1]) ** 2 * size[-1] / (before * after)
    best = int(gain.argmax())
    noise = (float((rest**2).sum()) - both[-1] ** 2 / size[-1] - gain[best]) / max(t.size - 3, 1)
    inside = np.flatnonzero(gain[best] - gain <= LR_CRIT_95 * max(noise, 1e-300))
    gap = float(t[k[best] - 1]), float(t[k[best]])
    return replace(r, cutoff=gap[1], gap=gap, cutoff_ci=(float(t[k[inside[0]] - 1]),
                                                        float(t[k[inside[-1]]])))


def _with_rows(r: BreakTest, s: SlopeSeries) -> BreakTest:
    n, before = int(s.rows.sum()), int(s.rows[s.end < r.cutoff].sum())
    return replace(r, n=n) if r.reason is not None else replace(
        r, n=n, n_left=before, n_right=n - before)


# ---------------------------------------------------------------------------------------
# in a table: which columns are amounts, who keeps them, and which outcomes are asked
# ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Amount:
    """A measured column that an outcome may depend on. ``unit``: the column whose values keep it,
    such as the county or the firm; None if every row has an amount of its own."""

    key: str
    unit: str | None = None


def held(table: ColumnTable, running: str, key: str, unit: str | None) -> np.ndarray:
    """The amount that counts for every row: its own one, or that of its unit.

    An amount that changes may itself respond to what happens. So a unit counts with what it had
    at first, in ``EARLY`` of the periods in which it is seen. These periods are left out (NaN):
    whatever moved the amount then may have moved the outcome with it."""
    a = table[key].values
    if unit is None:
        return a
    ids, t = table.units[unit], table[running].values
    ok, known = np.isfinite(a) & np.isfinite(t) & (ids >= 0), ids >= 0
    out = np.full(a.size, np.nan)
    if not ok.any():
        return out
    size = int(ids.max()) + 1
    low, high = np.full(size, np.inf), np.full(size, -np.inf)
    np.minimum.at(low, ids[ok], a[ok])
    np.maximum.at(high, ids[ok], a[ok])
    seen = np.isfinite(low)
    if np.all((high - low)[seen] <= 1e-9 * np.ptp(a[ok])):
        out[known] = np.where(seen, low, np.nan)[ids[known]]
        return out
    order = np.flatnonzero(ok)[np.lexsort((t[ok], ids[ok]))]
    who, when = ids[order], t[order]
    first = np.r_[True, who[1:] != who[:-1]]
    rank = np.cumsum(first | np.r_[True, when[1:] > when[:-1]])
    rank -= rank[first][np.cumsum(first) - 1]  # 0, 1, 2, ... for the times of every unit
    times = np.zeros(size)
    np.maximum.at(times, who, rank + 1)
    early = rank < np.maximum(1, np.round(EARLY * times[who]))
    n = np.bincount(who, early, size)
    base = np.divide(np.bincount(who, early * a[order], size), n, out=np.full(size, np.nan),
                     where=n > 0)
    until = np.full(size, -np.inf)
    np.maximum.at(until, who[early], when[early])
    out[known] = np.where(t[known] > until[ids[known]], base[ids[known]], np.nan)
    return out


def _off_period(t: np.ndarray, v: np.ndarray) -> np.ndarray:
    b = np.unique(t, return_inverse=True)[1].ravel()
    return v - (np.bincount(b, v) / np.bincount(b))[b]


def lasting(t: np.ndarray, a: np.ndarray, base: np.ndarray) -> float:
    """How much of the differences between units in later periods those of the beginning explain."""
    ok = np.isfinite(t) & np.isfinite(a) & np.isfinite(base)
    if ok.sum() < 10:
        return 0.0
    x, y = (_off_period(t[ok], v[ok]) for v in (base, a))
    size = float((x**2).sum() * (y**2).sum())
    return float((x * y).sum()) ** 2 / size if size > 0 else 0.0


def of_the_time(t: np.ndarray, a: np.ndarray) -> float:
    """How much of the variance of a column lies between periods. An amount that is there anyway
    hardly changes with time; what responds to the times does."""
    ok = np.isfinite(t) & np.isfinite(a)
    if ok.sum() < 3:
        return 1.0
    rank = np.argsort(np.argsort(a[ok], kind="stable"), kind="stable").astype(float)
    b = np.searchsorted(periods_of(t[ok], None), t[ok], side="right") - 1
    n, m = b.size, int(b.max()) + 1
    inside = float((_off_period(b, rank) ** 2).sum())
    between = float(((rank - rank.mean()) ** 2).sum()) - inside
    if n <= m or m < 2:
        return 1.0
    each, own = between / (m - 1), inside / (n - m)
    return float(np.clip((each - own) / max(each + (n / m - 1) * own, 1e-300), 0.0, 1.0))


def _keeper(table: ColumnTable, rel, v: Variable, r: Variable) -> str | None:
    """The coarsest column whose values keep the amount ``v`` over time: then these units are
    independent, and not the rows. All counties of a state have its tax."""
    best, fewest, t = None, np.inf, table[r.key].values
    known = np.isfinite(v.values) & np.isfinite(t)
    total = float(v.values[known].var()) if known.any() else 0.0
    for name in table.grouping():
        ids = table.units[name]
        ok = known & (ids >= 0)
        if name in (v.source, r.source) or not ok.any() or ok.sum() < 0.8 * known.sum():
            continue
        n = np.bincount(ids[ok])
        k = int((n > 0).sum())
        cell = np.unique(np.c_[ids[ok], t[ok]], axis=0)[:, 0].astype(int)
        often = np.bincount(cell, minlength=n.size) >= 3
        if k >= fewest or n[often].sum() < 0.5 * n.sum():
            continue
        inside = v.values[ok] - (np.bincount(ids[ok], v.values[ok]) / np.maximum(n, 1))[ids[ok]]
        varies = float((inside**2).sum()) / max(ok.sum() - k, 1)
        if varies > (1 - KEEPS) * total or varies > 1e-12 * total and any(
                rel.linked(v.key, w.key) or (v.key, w.key) in rel.rules
                for w in table.variables if w.source == name):
            continue  # small, medium and large firms do not keep a size, they are made of it
        best, fewest = name, k
    return best


def _summaries(t: np.ndarray, y: np.ndarray, who: np.ndarray, units: int
               ) -> Iterator[tuple[bool, np.ndarray, int, np.ndarray | float]]:
    """What people compute from the course of every unit: its value at every time, the change
    between two times, and the average, sum, smallest and largest value up to a time and from a
    time on.

    Yields whether it is made of logarithms; an array of units × times (× times), so that
    neighbours in time lie side by side; how many places further the same was computed from
    clearly other rows; and how much of the variance of a single value is in it at least."""
    times, b = np.unique(t, return_inverse=True)
    m, cell = times.size, who * times.size + b.ravel()
    n, total = (np.bincount(cell, v, units * m).reshape(units, m) for v in (None, y))
    values, seen = np.where(n > 0, total / np.maximum(n, 1), np.nan), n > 0
    courses = [(values, times)]
    if not seen.all():  # the first and the last times at which every unit was seen by itself
        nth, own = np.cumsum(seen, axis=1), np.full((units, 6), np.nan)
        for j in range(3):
            for column, k in ((j, np.full(units, j + 1)), (5 - j, nth[:, -1] - j)):
                has = (k > 0) & (k <= nth[:, -1])
                own[has, column] = values[has, (nth >= k[:, None]).argmax(axis=1)[has]]
        courses.append((own, np.arange(6.0)))
    for v, when in courses:
        for logs in (False, True) if y.min() > 0 else (False,):
            v = np.log(v) if logs else v
            yield logs, v, 1, 1.0
            if when.size > DID_BINS:
                continue
            change, years = v[:, :, None] - v[:, None, :], when[:, None] - when
            yield logs, change, 1, 1.0
            if logs:
                years = np.where(years, years, np.nan)
                yield logs, np.exp(change), 1, 1.0
                yield logs, np.exp(change / years), 1, 1 / years**2
    low, high = np.full(units * m, np.inf), np.full(units * m, -np.inf)
    np.minimum.at(low, cell, y)
    np.maximum.at(high, cell, y)
    ends = np.unique(np.linspace(0, m, min(m, 24) + 1).astype(int)[1:]) - 1
    for way in (slice(None), slice(None, None, -1)):
        rows, sums = (np.cumsum(v[:, way], axis=1)[:, ends] for v in (n, total))
        least, most = (f.accumulate(v.reshape(units, m)[:, way], axis=1)[:, ends] for f, v in (
            (np.minimum, low), (np.maximum, high)))
        usual = rows.mean(axis=0)
        for v in (sums / np.maximum(rows, 1), sums / usual, least, most):
            yield False, np.where(rows > 0, v, np.nan), max(1, ends.size // 8), 1 / usual


def _unexplained(a: np.ndarray, some: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The variance of numbers that every unit has (units first) that its amount leaves
    unexplained, and all of it. NaN where fewer than half of the units have one."""
    v = some.reshape(a.size, -1)
    known = np.isfinite(v)
    n = np.maximum(known.sum(axis=0), 1)
    v = np.where(known, v - np.where(known, v, 0).sum(axis=0) / n, 0.0)
    x = np.where(known, a[:, None] - (known * a[:, None]).sum(axis=0) / n, 0.0)
    size, whole = (x**2).sum(axis=0) / n, (v**2).sum(axis=0) / n
    left = np.maximum(whole - ((x * v).sum(axis=0) / n) ** 2 / np.where(size > 0, size, np.nan), 0)
    left[(n < max(8, 0.5 * a.size)) | ~(whole > 0)] = np.nan
    return left.reshape(some.shape[1:]), whole.reshape(some.shape[1:])


def _beside(v: np.ndarray, apart: int) -> np.ndarray:
    """The smallest value ``apart`` steps away along any axis; NaN where there is none."""
    out = np.full(v.shape, np.nan)
    for axis in range(v.ndim):
        x, near = np.moveaxis(v, axis, 0), np.moveaxis(out, axis, 0)
        near[:-apart] = np.fmin(near[:-apart], x[apart:])
        near[apart:] = np.fmin(near[apart:], x[:-apart])
    return out


def computed_from(t: np.ndarray, y: np.ndarray, a: np.ndarray, unit: np.ndarray, *,
                  most: int = 60, known: dict | None = None) -> bool:
    """Was the amount that units keep computed from the outcome, as its value in some year, its
    average, or its growth between two years? Towns whose jobs grew until 2013 have more jobs in
    the end. Such an amount knows the luck of the outcome: it explains one of these numbers much
    better than the same number from the years next to it, and than the noise of the outcome lets
    any cause do. ``known`` keeps what was computed from an outcome, for its other amounts."""
    ok, known = np.isfinite(t) & np.isfinite(y) & (unit >= 0), {} if known is None else known
    if "some" not in known:
        ids, who, rows = np.unique(unit[ok], return_inverse=True, return_counts=True)
        chosen = np.sort(np.argsort(-rows, kind="stable")[:most])  # so many are enough to see it
        place = np.full(ids.size, -1)
        place[chosen] = np.arange(chosen.size)
        place = place[who.ravel()]
        known["ids"], known["some"] = ids[chosen], [] if chosen.size < FEWEST_UNITS else list(
            _summaries(t[ok][place >= 0], y[ok][place >= 0], place[place >= 0], chosen.size))
    own, there = np.full(int(unit.max()) + 1, np.nan), np.isfinite(a) & (unit >= 0)
    own[unit[there]] = a[there]
    own = own[known["ids"]]
    has = np.isfinite(own)
    if has.sum() < FEWEST_UNITS:
        return False
    noise: dict[bool, float] = {}
    for logs, v, apart, share in known["some"]:
        left, whole = _unexplained(own[has], v[has])
        if logs not in noise:  # single values come first
            there = np.isfinite(left)
            noise[logs] = float(np.median(left[there])) if there.any() else np.inf
            if there.any() and noise[logs] <= 1e-9 * float(np.median(whole[there])):
                return False  # nothing is left to luck
        near = np.fmin(_beside(left, apart), noise[logs] * share)
        if ((left <= KNOWS * near) & (left <= 0.01 * whole) & np.isfinite(near) & (
                near > 1e-9 * whole)).any():
            return True
    return False


def _ranks(v: Variable) -> bool:
    """Is it a place among the other rows, by its name and its whole numbers?"""
    known = v.values[np.isfinite(v.values)]
    known = 10.0**known if v.transform == "log10" else known
    return not {"rank", "ranks", "ranking"}.isdisjoint(sum(name_parts(v.source), [])) and bool(
        np.allclose(known, np.round(known), rtol=1e-9) and known.min() > 0.5)


def amounts(table: ColumnTable, rel, r: Variable, chosen: Iterable[Variable] | None = None
            ) -> tuple[list[Amount], dict[str, list[str]]]:
    """The amounts of a table with the time ``r``, those first that units keep and then the ones
    that change least over time; and what is left out, as reason -> columns.

    A code, a law and what follows from the date are no amounts. ``chosen``: somebody named them."""
    found, left = [], {}
    for v in table.of_kind("numeric") if chosen is None else chosen:
        if v.source == r.source or rel.linked(v.key, r.key) or (r.key, v.key) in rel.rules or (
                chosen is None and (v.law or not v.outcome)) or (
                np.unique(v.values[np.isfinite(v.values)]).size < 3):
            continue
        moves = of_the_time(r.values, v.values)
        if moves > TIMED:
            continue
        unit = _keeper(table, rel, v, r)
        if unit is None and table.panel is not None:
            unit = table.panel.unit
            if chosen is None and lasting(
                    r.values, v.values, held(table, r.key, v.key, unit)) < LASTS:
                left.setdefault(f"what every {unit} had at first says little about what it has "
                                "later",
                                []).append(v.key)
                continue
        if unit is None and chosen is None and _ranks(v):
            left.setdefault("a rank says something else when more rows have come in", []).append(
                v.key)
            continue
        found.append((unit is None, moves, len(found), Amount(v.key, unit)))
    kept = [a for *_, a in sorted(found, key=lambda f: f[:3])]
    if chosen is None and len(kept) > MOST_AMOUNTS:
        left[f"more than {MOST_AMOUNTS} amounts would take long (choose some with groups=)"] = [
            a.key for a in kept[MOST_AMOUNTS:]]
        kept = kept[:MOST_AMOUNTS]
    return kept, left


def can_be_amount(table: ColumnTable, v: Variable, designs: Collection[str] | None) -> bool:
    """May a measured column stand where a group is named? Only this design knows amounts."""
    return (designs is None or "exposure" in designs) and v.kind == "numeric" and (
        table.series is None and bool(table.of_kind("time")))


def not_followed(table: ColumnTable, rel, running: Iterable[str]) -> list[str]:
    """One line for the amounts that nothing is asked about, and why."""
    left: dict[str, list[str]] = {}
    for r in (table[k] for k in running if k in table):
        if r.kind == "time" and table.series is None:
            for why, keys in amounts(table, rel, r)[1].items():
                left[why] = list(dict.fromkeys([*left.get(why, []), *keys]))
    return [f"no date was looked for from which {', '.join(keys[:6])}"
            + (f" and {len(keys) - 6} more" if len(keys) > 6 else "")
            + f" may matter more: {why}" for why, keys in left.items()]


def no_amount(table: ColumnTable, rel, r: Variable, v: Variable | None = None) -> str | None:
    """Why ``v`` is no amount over the time ``r``, or why no column is; None if nothing is wrong."""
    if table.series is not None:
        return "rows of one period are compared, and every row is one step of one series"
    if r.kind != "time":
        return f"it says from which date on an amount matters, and {r.key} is no date"
    if v is None:
        kept, left = amounts(table, rel, r)
        return None if kept else "; ".join(f"{', '.join(keys[:3])}: {why}" for why, keys in
                                           left.items()) or "no measured column is an amount"
    if v.kind == "binary":
        return f"{v.key} splits the table into two groups and is no amount; ask for did"
    known = v.values[np.isfinite(v.values)]
    if np.unique(known).size < 3:
        return f"{v.key} has only {np.unique(known).size} different values"
    if v.source == r.source or rel.linked(v.key, r.key) or (r.key, v.key) in rel.rules or (
            of_the_time(r.values, v.values) > TIMED):
        return (
            f"{v.key} is about the same for all {table.rows_are} of a period, so it tells the time"
        )
    return None


def missing(
    table: ColumnTable, running: str, target: str, amount: str, unit: str | None, at: float,
) -> tuple[list[tuple[int, str, str, int]], np.ndarray, np.ndarray]:
    """What a question needs, as (how many there are, of what, which of them, how many are needed);
    and all periods with the rows in them that have much of the amount or little, whichever are
    fewer."""
    r, a, rows = table[running], held(table, running, amount, unit), table.rows_are
    ids = None if unit is None else table.units[unit]
    y = outcome_of(table, running, target, a, ids).values
    ok = (
        np.isfinite(r.values)
        & np.isfinite(y)
        & np.isfinite(a)
        & (True if ids is None else ids >= 0)
    )
    t, a, none = r.values[ok], a[ok], np.zeros(0)
    if unit is None:
        few = [(t.size, f"complete {rows}", "", FEWEST_ROWS)]
        starts = periods_of(t, at if np.isfinite(at) else None) if t.size else none
    else:
        often = np.bincount(np.unique(np.c_[ids[ok], t], axis=0)[:, 0].astype(int)) >= 2 if (
            t.size) else none
        few = [(int(often.sum()), f"units ({unit})", "that are seen twice or more", FEWEST_UNITS)]
        starts = np.unique(t)
    few.append((starts.size, "periods", "" if unit else f"with {PER_PERIOD} {rows} or more",
                FEWEST_PERIODS))
    few.append((np.unique(a).size, "different amounts", "", 3))
    if not starts.size:
        return few, none, none
    b = np.maximum(np.searchsorted(starts, t, side="right") - 1, 0)
    much = np.bincount(b, a > middle(a), starts.size)
    return few, starts, np.minimum(much, np.bincount(b, minlength=starts.size) - much)


def tied(table: ColumnTable, rel, running: str, amount: Amount, y: Variable,
         known: dict[str, dict] | None = None) -> str | None:
    """Why an outcome depends on an amount by definition; None if it does not. ``known`` keeps
    what was computed from every outcome for the next amount of the same units."""
    v = table[amount.key]
    if y.source == v.source or rel.linked(y.key, v.key):
        return "the amount says the same as the outcome"
    if amount.unit is not None and computed_from(
            table[running].values, raw(y), held(table, running, amount.key, amount.unit) if (
                v.transform != "log10") else 10.0 ** held(table, running, amount.key, amount.unit),
            table.units[amount.unit],
            known=None if known is None else known.setdefault(y.key, {})):
        return "the amount was computed from the outcome"
    return None


def _enough(table: ColumnTable, running: str, amount: Amount) -> bool:
    """Are there enough rows, or units that are seen twice or more, for any outcome at all?"""
    t, a = table[running].values, table[amount.key].values
    ok = np.isfinite(t) & np.isfinite(a)
    if amount.unit is None:
        return ok.sum() >= FEWEST_ROWS and periods_of(t[ok], None).size >= FEWEST_PERIODS
    ids = table.units[amount.unit]
    seen = np.unique(np.c_[ids, t][np.isfinite(t) & np.isin(ids, ids[ok & (ids >= 0)])], axis=0)
    return (np.unique(seen[:, 0], return_counts=True)[1] >= 2).sum() >= FEWEST_UNITS and (
        np.unique(seen[:, 1]).size >= FEWEST_PERIODS)


def exposures(
    table: ColumnTable, rel, r: Variable, outcomes: Sequence[Variable], *,
    chosen: Iterable[Variable] | None = None, named: bool = False,
    asked: Collection[str] = (), every: bool = True,
) -> Iterator[tuple[Amount, list[str]]]:
    """Every amount with the outcomes that may depend on it in another way from some date on.

    Where rows have amounts of their own, "larger flats became dearer" and "dearer flats became
    larger" are one fact. So every pair is asked once: the column that changes less over time is
    the amount. A yes/no column is no outcome here if its two groups are compared anyway
    (``asked``). None of this holds for what somebody named (``chosen`` amounts, ``named``
    outcomes). What has too few rows is left out, unless ``every``: whoever asks for it gets the
    reason."""
    kept = [a for a in amounts(table, rel, r, chosen)[0] if every or _enough(table, r.key, a)]
    rank = {a.key: k for k, a in enumerate(kept) if a.unit is None}
    courses: dict[str | None, dict] = {}
    for a in kept:
        keys = []
        for y in outcomes:
            if not named and (y.key in asked or y.transform in ("level", "reported")):
                continue
            if not named and chosen is None and a.unit is None and rank.get(y.key, 1e9) < rank[
                    a.key]:
                continue
            if tied(table, rel, r.key, a, y, courses.setdefault(a.unit, {})) is None:
                keys.append(y.key)
        if keys:
            yield a, keys


def outcome_of(
    table: ColumnTable, running: str, key: str, amount: np.ndarray, unit: np.ndarray | None,
    break_at: tuple[float, str] | None = None,
) -> Variable:
    """``key`` as it is compared over time: without its season, and without what the season does
    to its slope on the amount. Large shops may sell much more before Christmas.

    ``break_at``: a break found by now that must not be mistaken for a part of the season."""
    v, r = table.along(running, key, break_at=break_at), table[running]
    cycles = table._cycles.get(r.key)
    if not cycles:
        return v
    ok = np.isfinite(v.values) & np.isfinite(amount) & (True if unit is None else unit >= 0)
    if ok.sum() < FEWEST_ROWS:
        return v
    a, y, every = np.clip(amount, *limits(amount[ok])) - amount[ok].mean(), v.values, []
    if unit is not None:
        units = int(unit.max()) + 1  # also those of which nothing is known
        level = np.bincount(unit[ok], y[ok], units) / np.maximum(
            np.bincount(unit[ok], minlength=units), 1)
        y = y - level[np.maximum(unit, 0)]
    shape = None
    if break_at is not None:
        u = r.values - break_at[0]
        shape = np.where(np.isfinite(u), (u >= 0) if break_at[1] == "jump" else np.clip(
            u, 0, None), np.nan)
    taken = np.zeros(y.size)

    def by_place(c: Cycle) -> tuple[np.ndarray, np.ndarray]:
        use = ok & (c.place >= 0)
        p, x, z = c.place[use], a[use], (y - taken)[use]
        n = np.maximum(np.bincount(p), 1)
        x = x - (np.bincount(p, x) / n)[p]
        size, whole = np.bincount(p, x**2), int(c.place.max()) + 1 - n.size
        slope = np.bincount(p, x * z) / np.where(size > 0, size, np.nan)
        return np.r_[slope, np.full(whole, np.nan)], np.r_[size, np.zeros(whole)]

    for choice in [[c] for c in cycles] if cycles[0].every == "year" else [cycles]:
        best = _clearest(choice, lambda c: (  # noqa: B023
            *by_place(c), c.length, None if shape is None else c.cells(shape)[0]))
        if best is not None:
            taken = taken + best[0].spread(best[1]) * np.where(np.isfinite(a), a, 0.0)
            every.append(best[0].every)
    return v if not every else replace(v, values=v.values - taken, season=" and every ".join(
        dict.fromkeys([*(v.season.split(" and every ") if v.season else ()), *every])))


__all__ = ["Amount", "ExposureBreak", "RowAmounts", "SlopeSeries", "UnitAmounts", "UnitCells",
           "amounts", "can_be_amount", "computed_from", "exposure_break", "exposures", "held",
           "limits", "middle", "missing", "no_amount", "not_followed", "outcome_of", "ready_for",
           "slopes_of", "tied"]
