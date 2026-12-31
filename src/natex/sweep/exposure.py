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

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace

import numpy as np

from natex.sweep.breaks import (
    LR_CRIT_95,
    BreakScanner,
    BreakTest,
    bin_series,
    tail_p_value,
    untestable,
)
from natex.sweep.did import COURSE, DID_BINS, INSIDE_DF, _gap_scanner
from natex.sweep.subset import _over, _precision, _step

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
        self._timed(t, b, a > middle(a), spread > 0.02 * np.median(spread / rows) * rows)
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
        rest = y - f.level[self.b] - f.theta[self.b, 0] * self.X[:, 0] - self.X[:, 1:] @ f.theta[0, 1:]
        return np.where(self.keep[self.b], rest, np.nan)

    def slopes(self, y: np.ndarray, *, places: Iterable[np.ndarray] = (),
               independent: bool = True, w: np.ndarray | None = None) -> SlopeSeries:
        """Slope of ``y`` in every period, and its noise if the rows are ``independent``. They
        are not if the rows of one of the ``places`` (an id per row, -1 unknown) hang together."""
        shares = bool(np.isin(y, (0.0, 1.0)).all())
        z, given = self.at_center(y - y.mean()), w
        w = np.ones(self.shape) if w is None else w
        f = self.regress(z, w)
        if not shares and given is None:  # large firms often vary more than small ones, and say less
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
        return SlopeSeries(slope=f.theta[keep, 0] / self.unit, spread=self.spread[keep], noise=noise,
                           **self.period)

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
    step = _step(_over(total, count), some)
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
            keep = periods & (here.sum(axis=0) >= FEWEST_UNITS / 2) & (spread > 0.02 * typical * n)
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


__all__ = ["ExposureBreak", "RowAmounts", "SlopeSeries", "UnitAmounts", "UnitCells",
           "exposure_break", "limits", "middle", "ready_for", "slopes_of"]
