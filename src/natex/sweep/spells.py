"""Changes that last only for a while: a level that is different for some periods and then returns.

A strike, an outage, a rush before a deadline end again. A jump that stays and a bend are the wrong
shapes for them: the month in which ten times as many trials were registered then reads like a
rise that lasts. The third shape is a spell. The level differs from one position on and up to
another, for every start and every length from one position up to a quarter of all of them.

Statistic. A spell counts only if it describes the series better than whatever else could be told:

    T = min BIC(smooth curve, alone or with a jump, a bend, a hump or one odd period)
        - BIC(smooth curve with the spell)

The curves are those of :class:`natex.sweep.breaks.BreakScanner`. A jump and a bend pay for one
parameter, a spell for a second one because its end is free, and a hump for its width. A slow wave
is a hump, and a spell has to beat it by its two edges.

Both at once. A deadline brings a rush and then a new level, and each of the two is noise to the
other one. Where a lasting change describes the series better than the smooth curves do, it is also
tried next to the spell: three steps, one after the other, tell about where both of them are. What
the spell has to beat may then have a second lasting change, or an odd period next to the first
one. Up and soon down again is no pair of lasting changes, that is the spell itself. In a dozen
periods nobody can tell two changes from one and a few odd values.

One period. The smallest spell is a single value, and so is an outlier. Counts and the averages of
many independent rows tell their own noise. There one period can be enough, if no other one stands
out as much. Where nothing says how uncertain a value is, only the other values do, and one of
them is always the largest. If the largest ones follow a power law of index a, one is r times as
large as the next with probability r^-a (Renyi 1953). So an odd period counts there only if it is
far beyond every other one: 6.3 times for p = 0.05, more where the others have heavy tails as well.

Null distribution. New series are drawn from the best description without a spell, and the whole
search with every start, length and curve is repeated on each. Permuted residuals would never put
two large ones side by side more often than once in a series, so the shocks are drawn from their
own distribution with the largest ones along a power law (Hill 1975), as large as they are around
their place, and with the autocorrelation that is left next to the spell. Where the noise of the
rows is known it is drawn as such, and only what the values scatter beyond it comes from the shocks.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from scipy import stats

from natex.data.parse import decimal_year_to_date, tells_age
from natex.sweep.breaks import (
    LEAST_NOISE,
    LR_CRIT_95,
    Bins,
    BreakScanner,
    BreakTest,
    _Inside,
    _lag,
    autocorrelation,
    carried_on,
    no_surer_than_bins,
    tail_p_value,
    untestable,
)
from natex.sweep.local import (
    MOST,
    SPLITS,
    Halves,
    HeldOut,
    Placebo,
    _ar,
    as_found,
    in_between,
    left_over,
    summarise_halves,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator

    from natex.sweep.columns import Variable
    from natex.sweep.did import GroupSeries

SPELL = "spell"
LONGEST = 0.25  # of all positions
# The ends of the best ones are then moved by half a period: what begins in the middle of a month
# changes only half of its days. Counted in halves of a period
MOVES = (np.array([[-1], [1]]),) * 3
REFINED = 3  # curves whose best spell gets better ends, of all curves behind a series
WORTH = 2.0  # BIC points by which a spell has to be the better description to be asked about
TWO_CHANGES = 24  # periods from which on a series is long enough to look for two at once
# replicas, and the p-value up to which it takes more of them
STAGES = ((19, 0.25), (49, 0.15), (199, 0.06))
BLOCK = 50  # series that are looked at together: what is computed for them fits into the cache
# Slow waves: humps at least this many positions wide, and this share of them, up to that share.
# What comes and goes within less than an eighth of the time is no slow wave
NARROWEST, NARROW, WIDEST, WIDER = 6.0, 0.125, 0.3, 1.4
FWHM = 2.3548  # width of a bell at half of its height, in standard deviations
ROWS_INSIDE = 5  # rows that a period needs to say by itself how uncertain its average is
TOP = 8  # one in so many shocks is drawn along a power law
BESIDE = 8  # periods before a place, and after it, that show how large shocks are there
NEAR = 5  # positions on both sides of a spell that its size is measured with at least
SIDE = 3  # fewer than that on one side are too few, unless there are twice as many on the other
LEAST = 4  # dates, or rows per date, that a spell needs in each half of the data
TIMES = 5e4  # of a series, in all splits together: a quarter of a minute at most
PRIOR = 4.0  # rows that the scatter of all periods counts for in that of a single one
ALIKE = 0.1  # correlation of rows of the same moment from which on they may be one event
SMOOTH = ("smooth", "jump", "kink", "hump")  # what a series can be without a spell
# parameters beyond those of the curve. Where a change begins is free for all of them alike
EXTRA = {"smooth": 0, "jump": 1, "kink": 1, "odd": 1, "hump": 2, "spell": 2, "single": 2,
         "second": 2}


@dataclass(frozen=True)
class Noise:
    """How uncertain every value is, as far as the rows behind it tell."""

    kind: str  # "counts": 2 sqrt(count + 3/8) | "shares": of rows with yes | "averages"
    variance: np.ndarray  # of every value
    rows: np.ndarray  # independent ones behind every value
    lot: np.ndarray | float = 0.0  # share of them that one event may have brought

    @property
    def alone(self) -> np.ndarray:
        """The positions whose value can be judged by itself."""
        return np.ones(self.rows.size, bool) if self.kind == "counts" else (
            self.rows >= ROWS_INSIDE) & (self.lot <= 1 / ROWS_INSIDE)


def counted(m: int, lot: float = 1.0) -> Noise:
    """The noise of ``m`` counts on the scale of :func:`natex.sweep.designs.counts`, of rows that
    come in lots of this size (see :mod:`natex.sweep.lots`)."""
    return Noise("counts", np.full(m, float(lot)), np.full(m, np.inf))


def lots(x: np.ndarray, index: np.ndarray, y: np.ndarray, count: np.ndarray
         ) -> tuple[np.ndarray, np.ndarray | float]:
    """(how many rows count for one, share of the rows in the largest lot) for every period.

    Three models of one paper share their day, and their maker as well. Rows of the same moment
    may be one event, and they are where they resemble each other more than other rows of the same
    period do (Kish 1965). If every period is one moment, as in a table of months, nothing tells."""
    _, one, moment, size = np.unique(x, return_index=True, return_inverse=True, return_counts=True)
    where, m = index[one], count.size
    e = y - (np.bincount(index, y, m) / count)[index]
    usual = float(e @ e) / max(y.size - m, 1)
    rest = count[where] - size  # other rows of the same period
    pairs = np.where(rest > 0, size * (size - 1.0), 0.0)
    if not pairs.sum() * usual > 0:
        return np.ones(m), 0.0
    # products of two rows of one moment, both against the average of the other moments
    rest = np.maximum(rest, 1)
    total, squares = np.bincount(moment, e), np.bincount(moment, e**2)
    usually = -total / rest
    products = (total - size * usually) ** 2 - squares + 2 * usually * total - size * usually**2
    alike = float((products * (pairs > 0) - pairs * usual / rest).sum() / (pairs.sum() * usual))
    if not alike > max(ALIKE, 2 * np.sqrt(2 / pairs.sum())):
        return np.ones(m), 0.0
    largest = np.zeros(m)
    np.maximum.at(largest, where, size)
    return 1 + min(alike, 1.0) * (np.bincount(where, size**2.0, m) / count - 1), largest / count


def of_rows(x: np.ndarray, index: np.ndarray, y: np.ndarray, count: np.ndarray) -> Noise | None:
    """The noise of averages over independent rows at the times ``x``; None where most periods have
    few of them.

    A few rows say little about their own scatter, so that of all rows counts for ``PRIOR`` more."""
    m = count.size
    if np.median(count) < ROWS_INSIDE:
        return None
    mean = np.bincount(index, y, m) / count
    inside = np.bincount(index, (y - mean[index]) ** 2, m)
    usual = float(inside.sum()) / max(y.size - m, 1)
    if not usual > 1e-12 * float(np.var(y)):
        return None  # everybody at one value gives the same answer
    share, (less, lot) = bool(((y == 0) | (y == 1)).all()), lots(x, index, y, count)
    return Noise("shares" if share else "averages",
                 (inside + PRIOR * usual) / (count - 1 + PRIOR) / count * less, count / less, lot)


def of_gap(series: GroupSeries, x: np.ndarray, y: np.ndarray, g: np.ndarray) -> Noise | None:
    """The same for the gap between the rows with ``g`` = 1 and the others."""
    if series.noise is None:
        return None
    rows, lot, used = np.full(series.start.size, np.inf), 0.0, np.isfinite(x) & np.isfinite(y)
    at = np.searchsorted(series.start, x, side="right") - 1
    used &= (at >= 0) & (x <= series.end[at])
    for one, count in ((1, series.n_treated), (0, series.n_control)):
        mine = used & (g == one)
        less, largest = lots(x[mine], at[mine], y[mine], count)
        rows, lot = np.minimum(rows, count / less), np.maximum(lot, largest)
    return Noise("averages", series.noise[0], rows, lot)


def _bells(at: np.ndarray, m: int) -> np.ndarray:
    """Humps of every width and place, one per row."""
    j, out, width = np.arange(m), [], max(NARROWEST, NARROW * m)
    while width <= max(WIDEST * m, NARROWEST):
        sd = width / FWHM
        centers = np.arange(at[0], at[-1] + 1e-9, max(1.0, sd / 1.5))
        out.append(np.exp(-0.5 * ((j - centers[:, None]) / sd) ** 2))
        width *= WIDER
    return np.concatenate(out)


def _around(e: np.ndarray) -> np.ndarray:
    """How large the shocks ``e`` are at every place: as in the rougher one of the two stretches
    that end and begin there, and no smaller than usual. A few months in which everything
    scatters three times as much would otherwise pass for a change of the level."""
    size, m = np.sort(np.abs(e)), e.size
    usual = size[: max(int(np.ceil(0.9 * m)), 1)].mean() / 0.6573  # of a normal variable
    at, total = np.arange(m), np.r_[0.0, np.cumsum(e**2)]
    first, last = np.maximum(at - BESIDE, 0), np.minimum(at + BESIDE + 1, m)
    sides = [np.where(n > BESIDE // 2, part / n, 0.0) for part, n in (
        (total[at + 1] - total[first], at + 1 - first), (total[last] - total[at], last - at))]
    return np.maximum(np.sqrt(np.maximum(*sides)), max(float(usual), 1e-12))


class _Shocks:
    """New shocks like those that were seen, the largest ones along a power law.

    How heavy its tail is, a dozen values do not tell exactly. So every new series gets an index of
    its own, drawn as uncertain as it is: with exact power laws the largest of ``n`` new shocks
    is then beyond the largest one that was seen as often as it should be. ``hidden`` says that
    the largest shock was left out because it is the one in question. The others alone would
    look too tame. In a power law the logarithms of the ratios from one order statistic to the
    next one are independent (Renyi 1953), so the second largest one stands for it as well."""

    def __init__(self, z: np.ndarray, hidden: bool = False) -> None:
        n = z.size + hidden
        self.top = max(5, n // TOP)
        order = np.argsort(np.abs(z), kind="stable")
        body, top = order[: n - self.top], order[n - self.top:]
        self.body, self.sign = z[body], np.sign(z[top])
        self.least = max(float(np.abs(self.body[-1])), 1e-12)
        beyond = np.log(np.maximum(np.abs(z[top]) / self.least, 1.0))
        self.beyond = max(float(beyond.sum() + hidden * beyond[-1]), 1e-9)
        self.shape = float(top.size)

    def draw(self, rng: np.random.Generator, shape: tuple[int, int]) -> np.ndarray:
        pick = rng.integers(0, self.body.size + self.top, shape)
        high = pick >= self.body.size
        out = self.body[np.where(high, 0, pick)]
        index = np.clip(rng.gamma(self.shape, size=shape[1]) / self.beyond, 0.5, 50.0)
        size = -np.log1p(-rng.random(int(high.sum()))) / np.broadcast_to(index, shape)[high]
        out[high] = self.sign[pick[high] % self.sign.size] * self.least * np.exp(
            np.minimum(size, 50.0))
        return out


@dataclass(frozen=True)
class _Ground:
    """What a change stands out from: a curve, and a lasting change if there is one as well."""

    curve: int  # of all that are tried
    step: int = 0  # the position from which on the lasting change holds; 0: there is none


@dataclass(frozen=True)
class _Look:
    """The best model of every kind for some series.

    First on every curve, and then on the best ones with a lasting change next to it."""

    bic: dict[str, np.ndarray]  # by background and series
    where: dict[str, np.ndarray]  # by background, for the first series: the curve, the lasting
    # change next to it, and both ends: the first position and the first one after it. 7.5: only
    # the second half of position 7 belongs to it

    def best(self, kind: str) -> np.ndarray:
        return self.bic[kind].min(axis=0)

    def first(self, kind: str) -> tuple[_Ground, np.ndarray]:
        """The background of the best shape of this kind for the first series, and its ends."""
        curve, step, *ends = self.where[kind][int(self.bic[kind][:, 0].argmin())]
        return _Ground(int(curve), int(step)), np.array(ends)

    def plain(self) -> _Look:
        """The same without the lasting changes next to everything else."""
        n = len(self.bic["smooth"])
        return _Look(*({k: v[:n] for k, v in q.items()} for q in (self.bic, self.where)))


class SpellScanner:
    """Search for a spell in the series that ``scanner`` was made for; reusable for many outcomes.

    ``ends`` are the first position of a spell and the first one after it, where somebody fixed
    both without looking at this outcome. ``every`` curve is tried as the background, also those
    that the scan for jumps leaves out."""

    def __init__(self, scanner: BreakScanner, *, ends: tuple[int, int] | None = None,
                 every: bool = False) -> None:
        self.scanner = s = scanner
        self.reason, self.ends = s.reason, ends
        self._least = 0.0  # squares that every description leaves, where the noise is known
        if self.reason is not None:
            return
        m, at = s.m, s.position
        # periods that a spell may have. What somebody named may be longer
        self.longest = max(int(LONGEST * m), 2, 0 if ends is None else ends[1] - ends[0])
        self.models = [i for i, mod in enumerate(s.models)
                       if mod.curves is None and (every or s._easy[i])]
        self._open = np.zeros(m + 1, dtype=bool)  # where a spell can begin or end
        self._open[at] = True
        self.runs = self._runs()
        if not self.runs:
            self.reason = "no spell leaves enough rows and periods before it and after it"
            return
        # (first position, first one after it) of every spell that is tried
        self.pairs = np.concatenate(
            [np.add.outer(np.arange(a, b), (0, k)) for k, a, b in self.runs]
        )
        wide = s.center[-1] - s.center[0]
        u = (s.center - s.center[0]) / wide
        corner = (s.start[at[:: max(1, m // 40)]] - s.center[0]) / wide
        steps = (np.arange(m) >= np.arange(m + 1)[:, None]).astype(float)  # row p: from p on
        self.shapes = np.r_[steps, np.clip(u - corner[:, None], 0, None), _bells(at, m)]
        n = m + 1 + corner.size
        self.rows = {"jump": slice(0, m + 1), "kink": slice(m + 1, n), "hump": slice(n, None)}
        self._lagged = {rho: _lag((self.shapes * s.root_w).T, rho).T
                        for rho in {s.models[i].rho for i in self.models}}
        self._prepare()

    def _runs(self) -> list[tuple[int, int, int]]:
        """(length, first start, the one after the last start) of the spells that are tried: every
        length from every start. Where values hang together, the two edges are all that tells a
        spell from a wave, and with one of them a few periods off a long spell looks like noise.
        A single period is tried everywhere, with all others that may be odd."""
        low, high = self.scanner.position[[0, -1]]  # all places between them are open as well
        if self.ends is not None:
            a, b = self.ends
            return [(b - a, a, a + 1)] if a < b and self._open[[a, b]].all() else []
        return [(k, low, high - k + 1) for k in range(2, self.longest + 1) if high - k >= low]

    def reaches(self, first: float, end: float) -> bool:
        """Is a spell from ``first`` to ``end`` one of those that are tried, or one period off?"""
        if self.reason is not None:
            return False
        low, high = self.scanner.position[[0, -1]]
        a, b = np.searchsorted(self.scanner.start, (first, end))
        return bool(b == a + 1 or (low - 1 <= a < b <= high + 1 and b - a <= self.longest + 1))

    def _prepare(self) -> None:
        """What every curve takes out of every shape, and how much of the shape is left. The curves
        with the same autocorrelation are one block, and those with fewer terms have zeros."""
        s, m, (first, stop) = self.scanner, self.scanner.m, self.pairs.T
        one, fine = np.arange(m), np.r_[self._open, np.ones(len(self.shapes) - m - 1, dtype=bool)]
        most, count = max(s.models[i].q.shape[1] for i in self.models), len(self.models)
        self._left, self._size, self._blocks = np.empty((count, m + 1, m + 1)), np.empty(count), []
        # of the spells that are tried, one row for each, and of the single periods
        self._between, self._squares = np.empty((first.size, count)), np.empty((count, m))
        rhos = np.array([s.models[i].rho for i in self.models])
        for rho, z in self._lagged.items():
            mine, raw = np.flatnonzero(rhos == rho), (z**2).sum(axis=1)
            q = np.zeros((mine.size, m, most))
            for r, own in zip(mine, q):
                terms = s.models[self.models[r]].q
                own[:, : terms.shape[1]] = terms
            taken = np.swapaxes(z @ q, 1, 2)
            steps = taken[:, :, : m + 1]
            left = z[: m + 1] @ z[: m + 1].T - np.swapaxes(steps, 1, 2) @ steps
            self._left[mine], self._size[mine] = left, raw.max()
            squares, single, between = (np.where(fine, raw - (taken**2).sum(axis=1), 0.0),
                                        _apart(left, one, one + 1), _apart(left, first, stop).T)
            self._squares[mine], self._between[:, mine] = single, between
            self._blocks.append((rho, mine, q, taken, [
                _inverse(w, raw.max()).astype(np.float32) for w in (
                    squares[:, None], single[:, None], between[:, :, None])]))
        self._near = self._left.astype(np.float32)
        # The step in the middle of a period is the average of those at its beginning and its end
        self._halves = a, b = np.arange(2 * m + 1) // 2, np.arange(1, 2 * m + 2) // 2
        self._own = (self._left[:, a, a] + 2 * self._left[:, a, b] + self._left[:, b, b]) / 4

    # -- likelihoods ---------------------------------------------------------------
    def _look(self, y: np.ndarray, more: float | np.ndarray = 0.0,
              alone: np.ndarray | None = None, where: bool = True) -> _Look:
        """The best model of every kind for the columns of ``y``.

        ``more`` is what the scatter inside the positions adds to the sums of squares. ``alone``
        marks the positions at which one period by itself can be a spell; None: nowhere. Of new
        series nobody asks ``where`` the best shapes are."""
        more = np.broadcast_to(more, y.shape[1])
        if y.shape[1] > BLOCK:
            looks = [self._look(y[:, k: k + BLOCK], more[k: k + BLOCK], alone, where)
                     for k in range(0, y.shape[1], BLOCK)]
            return _Look({k: np.hstack([look.bic[k] for look in looks]) for k in looks[0].bic},
                         looks[0].where)
        s, m, columns = self.scanner, self.scanner.m, np.arange(y.shape[1])
        kinds = [*SMOOTH, "spell", "odd", *([] if alone is None else ["single", "second"])]
        shape = len(self.models), columns.size
        won = {k: np.zeros(shape) for k in kinds}  # what the best one takes away
        place = {k: np.zeros(shape, dtype=int) for k in kinds}
        left, scores = np.empty(shape), np.empty((*shape, m + 1))
        for rho, mine, q, taken, weights in self._blocks:
            lagged = _lag(y, rho).T
            fits = lagged @ q
            left[mine] = (lagged**2).sum(axis=1) + more - (fits**2).sum(axis=2)
            score = lagged @ self._lagged[rho].T - fits @ taken
            scores[mine] = score[:, :, : m + 1]
            near, runs = score.astype(np.float32), weights[2]
            won["spell"][mine], place["spell"][mine] = self._best_runs(
                np.moveaxis(near[:, :, : m + 1], 2, 0),
                lambda n, _, a, b, runs=runs: runs[n: n + b - a])
            for kind, gains in self._gains(near, weights, alone):
                if kind in ("jump", "single"):
                    place[kind][mine] = at = gains.argmax(axis=2)
                    won[kind][mine] = np.take_along_axis(gains, at[:, :, None], axis=2)[:, :, 0]
                else:
                    won[kind][mine] = gains.max(axis=2)
                    place[kind][mine, 0] = gains[:, 0].argmax(axis=1)
                if kind == "odd" and alone is not None:
                    won["second"][mine] = np.partition(gains, m - 2, axis=2)[:, :, m - 2]
        n = s._size
        floor = np.maximum(1e-13 * ((y**2).sum(axis=0) + more) + 1e-300, self._least)
        fixed = (s._k * np.log(n) - np.log(1 - s._rho**2))[self.models]

        def bic(kind: str, gain: np.ndarray, r: np.ndarray, c: np.ndarray, more: int = 0
                ) -> np.ndarray:
            rest = np.maximum(left[r, c] - gain.reshape(len(r), -1), floor[c])
            return fixed[r] + (EXTRA[kind] + more) * np.log(n) + n * np.log(rest / n)

        every = np.arange(len(fixed))
        found = {k: bic(k, won[k], every[:, None], columns) for k in kinds}
        # the best spells get ends that may lie within a period
        pairs, best = self.pairs[place["spell"]], _first(found["spell"])
        score = scores[best, columns].reshape(-1, m + 1)
        gain, ends = self._refined(
            best.ravel(), score, np.zeros_like(score), pairs[best, columns].reshape(-1, 2))
        found["spell"][best, columns] = bic("spell", gain, best, columns)
        places = {}
        if where:
            places = {k: np.c_[every, 0 * every, place[k][:, 0], place[k][:, 0] + 1.0]
                      for k in kinds}
            places["spell"][best[:, 0], 2:] = ends[:: columns.size]
        # A deadline brings a rush and then a new level. Each of them is noise to the other one, so
        # the best curves are tried with both, in the series in which something may last
        some = np.flatnonzero(found["jump"].min(axis=0) < found["smooth"].min(axis=0) - np.log(n)
                              if m >= TWO_CHANGES else np.zeros(columns.size, bool))
        brief = [pairs[:, some]]
        if alone is not None and self.ends is None:
            brief.append(place["single"][:, some, None] + np.arange(2))
        for k, (r, gain, *its) in self._next_to_what_lasts(
                scores[:, some], place["jump"][:, some], brief, alone,
                lambda k, gain: _first(bic(k, gain, every[:, None], some, 2))).items():
            both = np.full((len(r), columns.size), np.inf)
            both[:, some] = bic(k, gain, r, some, 2)
            found[k] = np.concatenate([found[k], both])
            if where:
                its = np.c_[(r.ravel(), *its)][:: max(some.size, 1)]
                places[k] = np.concatenate([places[k], its if 0 in some else np.zeros((len(r), 4))])
        return _Look(found, places)

    def _next_to_what_lasts(
        self, score: np.ndarray, at: np.ndarray, brief: list[np.ndarray],
        alone: np.ndarray | None, first: Callable[[str, np.ndarray], np.ndarray],
    ) -> dict[str, tuple[np.ndarray, ...]]:
        """The best pairs of a lasting change and another change of every kind: (curves, what both
        take away, position of the lasting change, both ends of the other one), by series.

        Which curves are worth a closer look is what ``first`` says from about the best that both
        can do on each of them (see ``_both``). On those every spell is tried next to the change."""
        two, both, beside = self._both(score, at, brief, alone)
        ones, twos = first("spell", both), first("jump", two)
        r, c, k = np.concatenate([ones, twos]), np.arange(score.shape[1]), ones.size
        steps, every = np.concatenate([beside[ones, c], at[twos, c]]).ravel(), r.ravel()
        score = score[r, c].reshape(-1, score.shape[2])
        out, (root, rest, part) = self._next_to_a_step(every, score, steps, alone)
        mine, rest, part, shared = every[:k], rest[:k], part[:k], part[:k].T

        def weight(n: int, long: int, a: int, b: int) -> np.ndarray:
            return _inverse(self._between[n: n + b - a][:, mine] - (
                shared[a: b] - shared[a + long: b + long]) ** 2, self._size[mine])

        gain, ends = self._refined(
            mine, rest, part, self.pairs[self._best_runs(rest.T, weight)[1]])
        gain = gain + root[:k] ** 2
        more, moved = self._step_next_to(mine, score[:k], ends)
        out = {kind: (r, *v) for kind, v in out.items()}
        return out | {"spell": (ones, np.maximum(gain, more), np.where(
            more > gain, moved, steps[:k]), *ends.T)}

    def _both(self, score: np.ndarray, at: np.ndarray, brief: list[np.ndarray],
              alone: np.ndarray | None) -> tuple[np.ndarray, ...]:
        """About the best two lasting changes, and the best lasting change next to a spell, for
        every curve and series: what the former take away, what the latter take away, and for
        these the position of the change.

        ``at`` is the best place of a lasting change alone, and ``brief`` are the best spells
        alone. Where both are in a series neither need be where it is then. But the three steps
        that take most away, one after the other, are the two ends and the place."""
        r, size = np.arange(len(at))[:, None], self._size[:, None, None].astype(np.float32)
        rest, taken, places, two = score.astype(np.float32), [], [at], 0.0
        left, gains = np.empty_like(rest), np.empty_like(rest)
        left[:] = np.diagonal(self._near, axis1=1, axis2=2)[:, None]
        for _ in range(2):
            p = places[-1][:, :, None]
            part = self._near[r, places[-1]]
            for v in taken:
                part -= np.multiply(np.take_along_axis(v, p, 2), v, out=gains)
            unit = np.sqrt(_inverse(np.take_along_axis(left, p, 2), size))
            root = np.take_along_axis(rest, p, 2) * unit
            part *= unit
            taken.append(part)
            two = two + root[:, :, 0] ** 2
            rest -= np.multiply(root, part, out=gains)
            left -= np.multiply(part, part, out=gains)
            np.divide(rest, np.maximum(left, 1e-6 * size, out=gains), out=gains)
            gains *= rest
            gains *= self._open
            places.append(gains.argmax(axis=2))
        one, other, third = places
        longest, best = self.longest, None
        by_itself = np.zeros(self.scanner.m + 1, bool) if alone is None else np.r_[alone, False]
        tried = [(one, *np.moveaxis(v, 2, 0)) for v in brief]
        if self.ends is None:
            tried += [(one, one, other), (one, other, third), (other, one, third),
                      (third, one, other)]
        for p, a, b in tried:
            a, b = np.minimum(a, b), np.maximum(a, b)
            fine = self.ends is not None or (
                (b - a > 1) | (b - a == 1) & by_itself[a]) & (b - a <= longest)
            new = fine * self._gain(r, score, p, a, b), p
            best = new if best is None else tuple(
                np.where(new[0] > best[0], x, y) for x, y in zip(new, best))
        return two, *best

    def _gain(self, r, score, p, a, b) -> np.ndarray:
        """What a lasting change from ``p`` on and the spell from ``a`` up to ``b`` take away
        together from the curves ``r``."""
        its, first, stop = (np.take_along_axis(score, k[:, :, None], 2)[:, :, 0] for k in (p, a, b))
        left, size = self._left, self._size[r]
        unit = _inverse(left[r, p, p], size)
        shared = left[r, p, a] - left[r, p, b]
        rest = first - stop - its * shared * unit
        return its**2 * unit + rest**2 * _inverse(
            _apart_at(left, r, a, b) - shared**2 * unit, size)

    def _gains(self, score: np.ndarray, weights: list[np.ndarray], alone: np.ndarray | None
               ) -> Iterator[tuple[str, np.ndarray]]:
        """What every shape takes away from the squares that every curve leaves, by kind. The spells
        are in ``_best_runs``."""
        m, (shapes, single, _) = self.scanner.m, weights
        gains = score * score
        gains *= shapes
        for kind, rows in self.rows.items():
            yield kind, gains[:, :, rows]
        gains = score[:, :, :m] - score[:, :, 1: m + 1]
        gains *= gains
        gains *= single
        yield "odd", gains
        if alone is not None:
            yield "single", gains * alone

    def _best_runs(self, steps: np.ndarray, weight: Callable[[int, int, int, int], np.ndarray]
                   ) -> tuple[np.ndarray, np.ndarray]:
        """The spell that takes most away from every series: how much, and its number among all
        ``pairs``. Tried are all lengths from all starts.

        ``steps`` has its first axis for the positions, and ``weight`` gives one row for every
        spell of a run. So what belongs to one of them lies side by side in memory, and every
        start with every length takes no longer than a coarse grid of them would."""
        steps, n = np.ascontiguousarray(steps, dtype=np.float32), 0
        most, best = np.zeros(steps.shape[1:], np.float32), np.zeros(steps.shape[1:], int)
        room = np.empty_like(steps)
        for k, a, b in self.runs:
            gains = np.subtract(steps[a: b], steps[a + k: b + k], out=room[: b - a])
            gains *= gains
            gains *= weight(n, k, a, b)
            top = gains.max(axis=0)
            better = top > most
            if better.any():
                most[better] = top[better]
                best[better] = n + gains[:, better].argmax(axis=0)
            n += b - a
        return most, best

    def _without(self, r: np.ndarray, score: np.ndarray, *ends: np.ndarray) -> tuple[
            np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """What is left of the products ``score`` with all steps once a further shape belongs to the
        curves ``r``: the step at ``ends[0]``, or the spell up to ``ends[1]`` (in halves of a
        period). Before it comes what the shape takes away: the root of its squares. After it
        comes its part in every step, and what makes its size of that root."""
        rows, (a, b) = np.arange(r.size), self._halves
        part = sum(sign * (self._left[r, a[p]] + self._left[r, b[p]]) / 2
                   for sign, p in zip((1, -1), ends))
        its, size = (sum(sign * (v[rows, a[p]] + v[rows, b[p]]) / 2
                         for sign, p in zip((1, -1), ends)) for v in (score, part))
        unit = np.sqrt(_inverse(size, self._size[r]))
        part *= unit[:, None]
        return its * unit, score - (its * unit)[:, None] * part, part, unit

    def _steps(self, r: np.ndarray, score: np.ndarray, part: np.ndarray) -> np.ndarray:
        """How large a lasting change is at every position, next to a shape with that ``part`` in
        it. Times ``score`` that is what it takes away."""
        own = np.diagonal(self._left, axis1=1, axis2=2)[r] - part**2
        return self._open * score * _inverse(own, self._size[r][:, None])

    def _next_to_a_step(
        self, r: np.ndarray, score: np.ndarray, at: np.ndarray, alone: np.ndarray | None
    ) -> tuple[dict[str, tuple[np.ndarray, ...]], tuple[np.ndarray, ...]]:
        """What the shapes of every kind take away together with the lasting change from ``at`` on:
        (squares, position of that change, both ends) for every row of ``score``, whose curve is
        ``r``. And what is left for a spell to take away (see ``_without``)."""
        m, rows = self.scanner.m, np.arange(r.size)
        root, left, part, unit = self._without(r, score, 2 * at)

        def second(at, root, left, part, unit) -> tuple[np.ndarray, np.ndarray]:
            """The best other change that lasts. Up and soon down again is no pair of lasting
            changes: that is a spell, whatever is left of it afterwards."""
            size, away = self._steps(r, left, part), np.abs(np.arange(m + 1) - at[:, None])
            this = (root[:, None] - size * part) * unit[:, None]
            over = (away <= self.longest + max(self.longest // 4, 1)) & (this * size < 0)
            gains = np.where(over, 0.0, size * left)
            k = gains.argmax(axis=1)
            return root**2 + gains[rows, k], k

        gain, k = second(at, root, left, part, unit)
        more, back = second(k, *self._without(r, score, 2 * k))  # the first one may have moved
        first = np.where(more > gain, back, at)
        gain = np.maximum(np.maximum(gain, more), self._two_within(r, score, first, k))
        out = {"jump": (gain, first, k, k + 1)}
        gains = (left[:, :m] - left[:, 1:]) ** 2 * _inverse(
            self._squares[r] - (part[:, :m] - part[:, 1:]) ** 2, self._size[r][:, None])
        k = gains.argmax(axis=1)
        out["odd"] = root**2 + gains[rows, k], at, k, k + 1
        if alone is not None:
            k = (gains * alone).argmax(axis=1)
            out["single"] = root**2 + gains[rows, k] * alone[k], at, k, k + 1
            out["second"] = root**2 + np.partition(gains, m - 2, axis=1)[:, m - 2], at, k, k + 1
        return out, (root, left, part)

    def _two_within(self, r: np.ndarray, score: np.ndarray, p: np.ndarray, k: np.ndarray
                    ) -> np.ndarray:
        """What two lasting changes take away that begin up to half a period before or after the
        positions ``p`` and ``k``. A spell may begin and end there, so what it has to beat may as
        well: otherwise two large jumps in the middle of a period are a spell next to a jump."""
        (a, b), move = self._halves, np.arange(-1, 2)
        m, rows, r = self.scanner.m, np.arange(r.size)[:, None, None], r[:, None, None]
        p = np.clip(2 * p[:, None] + move, 0, 2 * m)[:, :, None]
        k = np.clip(2 * k[:, None] + move, 0, 2 * m)[:, None, :]
        own, size = self._own, self._size[r]
        its, other = ((score[rows, a[v]] + score[rows, b[v]]) / 2 for v in (p, k))
        shared = sum(self._left[r, x[p], y[k]] for x in (a, b) for y in (a, b)) / 4
        unit = _inverse(own[r, p], size)
        gains = its**2 * unit + (other - its * shared * unit) ** 2 * _inverse(
            own[r, k] - shared**2 * unit, size)
        fine = (np.abs(p - k) > 1) & self._open[a[p]] & self._open[b[p]] & self._open[
            a[k]] & self._open[b[k]]
        return (fine * gains).max(axis=(1, 2))

    def _step_next_to(self, r: np.ndarray, score: np.ndarray, ends: np.ndarray
                      ) -> tuple[np.ndarray, np.ndarray]:
        """What the spells with these ``ends`` and the lasting change that fits best next to each
        of them take away together, and the position of that change."""
        root, left, part, _ = self._without(r, score, *(2 * ends.T).astype(int))
        gains = self._steps(r, left, part) * left
        at = gains.argmax(axis=1)
        return root**2 + gains[np.arange(r.size), at], at

    def _refined(self, r: np.ndarray, score: np.ndarray, part: np.ndarray, pair: np.ndarray
                 ) -> tuple[np.ndarray, np.ndarray]:
        """The best spell on every background, one per row of ``score``, and its ends: those of
        ``pair`` by half a period, one after the other. The background is the curve ``r`` and a
        shape that has this ``part`` in every step."""
        m, rows, (a, b) = self.scanner.m, np.arange(r.size), self._halves
        first, stop = pair.T
        gain = (score[rows, first] - score[rows, stop]) ** 2 * _inverse(_apart_at(
            self._left, r, first, stop) - (part[rows, first] - part[rows, stop]) ** 2,
            self._size[r])
        ends = [2 * first, 2 * stop]  # in halves of a period
        longest, free = 2 * self.longest, self._open[a] & self._open[b]
        score, part = ((v[:, a] + v[:, b]) / 2 for v in (score, part))
        own = self._own[r] - part**2
        for n, move in enumerate(MOVES if self.ends is None else ()):
            this, other = ends[(n + 1) % 2], ends[n % 2]
            p = np.clip(this + move, 0, 2 * m)
            begin, end = np.minimum(p, other), np.maximum(p, other)
            # two periods at least that it covers completely, and only ends that can be tried
            fine = free[p] & (a[end] - b[begin] > 1) & (end - begin <= longest) & (
                np.abs(move) <= np.maximum(np.abs(other - this) // 2, 4))
            # the middle of a period counts only once one of the ends may be there
            some = (a, b) if ((move | this | other) & 1).any() else (a,)
            both = sum(self._left[r, x[p], y[other]] for x in some for y in some) / len(
                some) ** 2 - part[rows, p] * part[rows, other]
            gains = fine * (score[rows, p] - score[rows, other]) ** 2 * _inverse(
                own[rows, p] + own[rows, other] - 2 * both, self._size[r])
            j = gains.argmax(axis=0)
            better = gains[j, rows] > gain
            gain = np.where(better, gains[j, rows], gain)
            ends[(n + 1) % 2] = np.where(better, p[j, rows], this)
        return gain, np.stack(ends, axis=1) / 2

    def _lead(self, look: _Look) -> dict[str, np.ndarray]:
        """By how much a spell describes the series better than everything else, in BIC points."""
        others = np.minimum.reduce([look.best(k) for k in SMOOTH])
        if self.ends is not None:
            # both ends were fixed before: neither of them is a free parameter
            return {"spell": others - look.best("spell") + np.log(self.scanner._size)}
        out = {"spell": np.minimum(others, look.best("odd")) - look.best("spell")}
        if "single" in look.bic:
            out["single"] = np.minimum(others, look.best("second")) - look.best("single")
        return out

    def _known(self, y: np.ndarray, gap: tuple[np.ndarray, float], alone, center: float,
               spread: float) -> _Inside | None:
        """The noise that the rows inside the periods show, unless the averages scatter more than
        that around the best description of the series, be it a spell or not."""
        s = self.scanner
        s._inside = None
        look = self._look(y, 0.0, alone)
        kind = min((k for k in look.bic if k != "second"), key=lambda k: look.best(k)[0])
        ground = look.first(kind)[0]
        i = self.models[ground.curve]
        rho, k = s.models[i].rho, s._k[i] + EXTRA[kind] + 2 * (ground.step > 0)
        rest = s.m * np.exp((look.best(kind)[0] - k * np.log(s.m) + np.log(1 - rho**2)) / s.m)
        sums = gap[0] * (s.root_w / spread) ** 2
        left = max(s.m - k - 1, 1.0)
        excess = rest / left / float(sums.mean())
        if excess > 1 + 2 * np.sqrt(2 / left) or rho > 0:
            return None
        return _Inside("known", sums, float(sums.mean()), gap[1], center, spread, max(1.0, excess))

    # -- the test --------------------------------------------------------------------
    def scan(self, ybar: np.ndarray, rng: np.random.Generator, *, replicas: int = 499,
             noise: Noise | None = None, gap: tuple[np.ndarray, float] | None = None) -> BreakTest:
        """The best spell in the averages ``ybar``, with a p-value that covers the whole search.

        ``noise`` says how uncertain every value is, if the rows tell. ``gap`` is the same for the
        difference of two groups, as :meth:`BreakScanner.scan` takes it: what the rows know then
        counts in the likelihoods, as it does in the search for jumps."""
        s = self.scanner
        if self.reason is not None:
            return untestable(SPELL, self.reason, int(s.n))
        scaled = s._scaled(ybar, None)
        if scaled is None:
            return untestable(SPELL, "constant outcome", int(s.n))
        y, more, center, spread = scaled
        alone = self._by_itself(None if noise is None else noise.alone)
        self._least = 0.0 if noise is None else LEAST_NOISE * float(
            (noise.variance * (s.root_w / spread) ** 2).sum())
        s._inside = None  # what the last outcome of this scanner had
        if gap is not None:
            s._inside = z = self._known(y, gap, alone, center, spread)
            more = 0.0 if z is None else z.weight * z.variance
        look = self._look(y, more, alone)
        lead = {k: float(v[0]) for k, v in self._lead(look).items()}
        # one period and several in a row are two questions, and the clearer answer counts for one
        # of two: how far a single period may stray says nothing about several that stray together
        kind = max(lead, key=lead.get)
        ground, pair = look.first(kind)
        p, worth = 1.0, lead[kind]  # 1: something else is as good a description
        if kind == "single":
            # two odd periods that are alike hide each other, and still something happened there
            worth = float((np.minimum.reduce([look.best(k) for k in SMOOTH]) - look.best(kind))[0])
        if worth > (WORTH if self.ends is None else 0.0):
            null = _Null(self, y, look, ground, pair, noise, center, spread)
            sup = np.zeros(0)
            for most, enough in (*((min(k, replicas), p) for k, p in STAGES), (replicas, 0.02),
                                 (4 * replicas, 0.0)):
                while sup.size < most:
                    drawn, scatter = null.draw(rng, min(most - sup.size, 500))
                    sup = np.r_[sup, self._lead(self._look(drawn, scatter, alone, False))[kind]]
                if (1 + int((sup >= lead[kind]).sum())) / (sup.size + 1) > enough:
                    break
            size, k = s._size, s._k[self.models[ground.curve]] + (ground.step > 0)
            p = 1 - (1 - tail_p_value(sup, lead[kind], size / max(size - k - 3, 1.0))) ** len(lead)
        if p == 1.0 and self.ends is None and alone is None and (
                look.best("odd")[0] + np.log(s._size) < look.best("spell")[0]):
            one, both = look.first("odd")
            if self._open[both.astype(int)].all():
                # one odd period, or several in a row: the clearer of two answers
                kind, ground, pair = "odd", one, both
                p = min(1.0, 2 * self._stray(y, ground, int(pair[0])))
        extra = 2 - EXTRA[kind] - (self.ends is not None)
        gain, lone = (float((look.best("smooth") - q.best(kind))[0]) - extra * np.log(s._size)
                      for q in (look, look.plain()))
        if p == 1.0 and kind != "odd" and self.ends is None:
            gain = min(gain, 0.0)  # what two lasting changes do as well speaks against neither
        return replace(self._result(y, more, ground, pair, gain, p), lone=min(lone, gain))

    def _by_itself(self, alone: np.ndarray | None) -> np.ndarray | None:
        """The periods that may be a spell each: their rows tell their noise, and the table goes on
        before and after them. None: there is none."""
        if alone is None:
            return None
        alone = alone & self._open[:-1] & self._open[1:]
        return alone if alone.any() else None

    def locate(self, ybar: np.ndarray, alone: np.ndarray | None = None, odd: bool = False
               ) -> tuple[int, int, float] | None:
        """(first position, first one after it, sign) of the best spell, without a p-value. ``odd``:
        a single period may be one, too, where nothing tells how much one moves by chance."""
        y = np.asarray(ybar, dtype=float)
        if self.reason is not None or not np.ptp(y) > 0:
            return None
        self.scanner._inside, self._least = None, 0.0
        y = ((y - y.mean()) / np.ptp(y) * self.scanner.root_w)[:, None]
        look = self._look(y, 0.0, self._by_itself(alone))
        kinds = [k for k in ("spell", "single") if k in look.bic]
        if odd and self._open[look.first("odd")[1].astype(int)].all():  # the last one is not over
            kinds.append("odd")
        kind = min(kinds, key=lambda k: look.best(k)[0])
        ground, pair = look.first(kind)
        score, *_, gains = self._explains(y, ground)
        a, b = _whole(pair, gains)
        return a, b, float(np.sign(score[a] - score[b]))

    def _stray(self, y: np.ndarray, ground: _Ground, j: int) -> float:
        """How often one period is as far beyond all others as period ``j`` is by chance alone.

        The others are looked at without it. The tail is as heavy as they show it (Hill 1975), and
        never lighter than where the variance is only just finite."""
        one, m = np.arange(y.size), y.size
        score, _, left, _ = self._explains(y, ground)
        size = _inverse(_apart(left, one, one + 1), self._size[ground.curve])
        step = score[:-1] - score[1:]
        rest = y - (step[j] * size[j] * self.scanner.root_w * (one == j))[:, None]
        score = self._explains(rest, ground)[0]
        others = np.sort(np.abs(np.delete((score[:-1] - score[1:]) * np.sqrt(size), j)))
        top = max(5, m // TOP)
        beyond = np.log(np.maximum(others[-top:], 1e-300) / max(others[-top - 1], 1e-300))
        index = min(2.0, (top - 1) / max(float(beyond.sum()), 1e-9))
        return float((others[-1] / max(abs(step[j]) * np.sqrt(size[j]), 1e-300)) ** index)

    def _explains(self, y: np.ndarray, ground: _Ground
                  ) -> tuple[np.ndarray, float, np.ndarray, Callable]:
        """The products of the steps from every position on with what the background leaves over,
        the squares of that, what it leaves of the products of the steps with each other, and how
        much of those squares the spells from the positions ``first`` up to ``b`` take away."""
        mod, r = self.scanner.models[self.models[ground.curve]], ground.curve
        v = _lag(y, mod.rho)[:, 0]
        v = v - mod.q @ (mod.q.T @ v)
        score, rest, left = self._lagged[mod.rho][: y.size + 1] @ v, float(v @ v), self._left[r]
        if ground.step:
            root, (score,), (part,), _ = self._without(
                np.array([r]), score[None], np.array([2 * ground.step]))
            rest, left = rest - float(root[0]) ** 2, left - np.outer(part, part)

        def gains(first: np.ndarray, b: int) -> np.ndarray:
            return (score[first] - score[b]) ** 2 * _inverse(
                _apart(left, first, b), self._size[r])

        return score, rest, left, gains

    def _result(self, y, more, ground: _Ground, pair, gain: float, p: float) -> BreakTest:
        """The answer, with all starts that describe the series about as well."""
        s, mod = self.scanner, self.scanner.models[self.models[ground.curve]]
        _, rest, _, gains = self._explains(y, ground)
        a, b = _whole(pair, gains)
        first = np.arange(1, b)
        seen = gains(first, b)
        s2 = max((rest + more - seen[a - 1]) / max(
            s._size - mod.q.shape[1] - 1 - (ground.step > 0), 1), 1e-300)
        near = first[(seen[a - 1] - seen) / s2 <= LR_CRIT_95]
        inside = int(s.count[a:b].sum())
        return BreakTest(
            kind=SPELL, cutoff=float(s.start[a]),
            cutoff_ci=(float(s.end[near.min() - 1]), float(s.start[near.max()])),
            gap=(float(s.end[a - 1]), float(s.start[a])), gain=gain, p_value=float(p),
            p_sharp=float(p), df_smooth=mod.df, rho=mod.rho, n=int(s.n),
            n_left=int(s.n) - inside, n_right=inside, end=float(s.start[b]),
            beside=float(s.start[ground.step]) if ground.step else float("inf"))


def _first(bic: np.ndarray) -> np.ndarray:
    """The best curves of every series."""
    return np.argsort(bic, axis=0, kind="stable")[:REFINED]


def _apart(products: np.ndarray, a: np.ndarray, b: np.ndarray | int) -> np.ndarray:
    """The squared distances of two rows, from the ``products`` of all rows with each other."""
    size = np.diagonal(products, axis1=-2, axis2=-1)
    return size[..., a] + size[..., b] - 2 * products[..., a, b]


def _apart_at(products: np.ndarray, r, a, b) -> np.ndarray:
    """The same for the rows ``a`` and ``b`` of the curves ``r``."""
    return products[r, a, a] + products[r, b, b] - 2 * products[r, a, b]


def _inverse(left: np.ndarray, size: float | np.ndarray) -> np.ndarray:
    """1 / ``left``, or 0 for a shape of which nothing is left, as the curve can do the same.
    ``size`` are the squares of the largest shape."""
    known = left > 1e-9 * size
    return np.where(known, 1.0 / np.where(known, left, 1.0), 0.0)


def _whole(pair: np.ndarray, gains: Callable) -> tuple[int, int]:
    """The best spell of whole periods among those next to ``pair``, whose ends can lie within
    one."""
    first, stop = (np.unique([np.floor(p), np.ceil(p)]).astype(int) for p in pair)
    size = np.stack([gains(first, int(b)) for b in stop], axis=1)
    a, b = np.unravel_index(int(size.argmax()), size.shape)
    return int(first[a]), int(stop[b])


class _Null:
    """New series without a spell, as like the one in question as they can be."""

    def __init__(self, scan: SpellScanner, y: np.ndarray, look: _Look, ground: _Ground,
                 pair: np.ndarray, noise: Noise | None, center: float, spread: float) -> None:
        self.s = s = scan.scanner
        self.noise, self.center, self.spread = noise, center, spread
        m, at = s.m, np.arange(s.m)
        part = np.clip(pair[1] - at, 0, 1) - np.clip(pair[0] - at, 0, 1)  # of every position
        inside = part > 0

        def fit(design: np.ndarray, rho: float) -> np.ndarray:
            return np.linalg.lstsq(_lag(design, rho), _lag(y, rho)[:, 0], rcond=None)[0]

        def behind(ground: _Ground) -> tuple[np.ndarray, float]:
            """A background on a curve that is one step more flexible."""
            mod = s.models[s._looser(scan.models[ground.curve])]
            if not ground.step:
                return mod.design, mod.rho
            return np.c_[mod.design, (at >= ground.step) * s.root_w], mod.rho

        # the best description without a spell, and with one change at most: a flexible curve with
        # two of them can imitate the spell. One odd period stands aside: it is part of the noise
        # and no part of the curve
        look = look.plain()
        kind = min(SMOOTH, key=lambda k: look.best(k)[0])
        without, (place, _) = look.first(kind)
        design, rho = behind(without)
        if kind != "smooth":
            shape = scan.shapes[scan.rows[kind]][int(place)]
            design = np.c_[design, shape * s.root_w]
        full, odd = design, None
        if look.best("odd")[0] < look.best(kind)[0]:
            odd = int(look.first("odd")[1][0])
            full = np.c_[design, (at == odd) * s.root_w]
        self.mean = design @ fit(full, rho)[: design.shape[1]]
        # how much periods hang together shows next to the spell, not when it is taken for noise
        beside, own = behind(ground)
        beside = np.c_[beside, part * s.root_w]
        rest = y[:, 0] - beside @ fit(beside, own)
        self.rho = autocorrelation(rest, beside.shape[1] + 1)
        q = np.linalg.qr(_lag(full, rho))[0]
        alone = np.clip(1 - (q**2).sum(axis=1), 0.05, None)
        if odd is not None:
            alone[odd] = 1.0
        shocks = _lag((y[:, 0] - self.mean)[:, None], self.rho)[:, 0] / np.sqrt(alone)
        out = np.zeros(m, dtype=bool)
        if noise is not None:  # the spell is no noise where the noise is known
            out = inside | (np.r_[False, inside[:-1]] & (self.rho > 0.3))
        q = np.linalg.qr(_lag(beside, own))[0]
        self.scale = _around(_lag(rest[:, None], self.rho)[:, 0] / np.sqrt(
            np.clip(1 - (q**2).sum(axis=1), 0.05, None)))
        self.shocks = _Shocks((shocks / self.scale)[~out], hidden=noise is not None)
        self.left = shocks**2
        if noise is not None:
            known = noise.variance * (s.root_w / spread) ** 2
            more = float(np.mean(shocks[~out] ** 2 / known[~out])) * (1 + np.sqrt(0.5 / m))
            self.scale = self.scale * np.sqrt(max(0.0, 1 - 1 / more))

    def draw(self, rng: np.random.Generator, b: int) -> tuple[np.ndarray, float | np.ndarray]:
        """``b`` series, and the scatter inside their positions."""
        s = self.s
        if s._inside is not None:
            return s._noisy(self.mean, self.left, rng, b)
        out = self.shocks.draw(rng, (s.m, b)) * self.scale[:, None]
        out[0] /= np.sqrt(1 - self.rho**2)
        for t in range(1, s.m):
            out[t] += self.rho * out[t - 1]
        out += self.mean[:, None]
        if self.noise is None:
            return out, 0.0
        z, unit = self.noise, self.spread / s.root_w[:, None]
        value = self.center + unit * out
        if z.kind == "counts":
            rate = np.clip((np.maximum(value, 0) / 2) ** 2 - 3 / 8, 0, 1e12)
            lot = float(z.variance[0]) - 1  # a negative binomial: many small lots, few large ones
            value = 2 * np.sqrt(
                rng.poisson(rng.gamma(rate / lot, lot) if lot > 0 else rate) + 3 / 8
            )
        elif z.kind == "shares":
            n = np.maximum(z.rows.round(), 1).astype(int)[:, None]
            value = rng.binomial(n, np.clip(value, 0, 1)) / n
        else:
            value += np.sqrt(z.variance)[:, None] * rng.normal(size=value.shape)
        return (value - self.center) / unit, 0.0


# ---------------------------------------------------------------------------------------
# asked of rows, of two groups, of numbers of rows
# ---------------------------------------------------------------------------------------


class Scanners:
    """The scanners for spells in the series of one job. Outcomes with the same rows share one."""

    def __init__(self, ends: tuple[float, float] | None = None) -> None:
        self.ends = ends
        self.made: dict[int, SpellScanner] = {}

    def of(self, scanner: BreakScanner) -> SpellScanner:
        found = self.made.get(id(scanner))
        if found is None:  # it holds the scanner, so that no other one can get the same id
            ends = None if self.ends is None or scanner.reason else tuple(
                int(k) for k in np.searchsorted(scanner.start, self.ends))
            found = self.made[id(scanner)] = SpellScanner(scanner, ends=ends)
        return found


def in_series(
    ready: tuple[BreakScanner, Bins] | str, x: np.ndarray, y: np.ndarray, made: Scanners,
    rng: np.random.Generator, *, replicas: int, independent: bool,
) -> BreakTest:
    """The clearest spell of an outcome along time. ``ready`` is what ``row_scanner`` made of the
    rows, or the reason why it did not. ``independent`` rows tell the noise of their averages."""
    if isinstance(ready, str):
        return untestable(SPELL, ready, y.size)
    scanner, b = ready
    noise = of_rows(x, b.index, y, b.count) if independent else None
    t = made.of(scanner).scan(b.mean(y), rng, replicas=replicas, noise=noise)
    return exact_ends(t, x, y, b) if t.p_value <= 0.05 and made.ends is None else t


def in_gap(series: GroupSeries, scanner: BreakScanner, made: Scanners, rng: np.random.Generator,
           *, replicas: int, noise: Noise | None) -> BreakTest:
    """The clearest spell of the gap between a group and the others, with the ``noise`` of it that
    independent rows show (see :func:`of_gap`).

    The search takes a gap that is flat or drifts gently for granted. Whether any smooth curve
    would do as well is asked afterwards (``p_sharp``)."""
    gap, scan = None if noise is None else series.noise, made.of(scanner)
    t = scan.scan(series.difference, rng, replicas=replicas, noise=noise, gap=gap)
    if not t.p_value <= 0.05:
        return t
    free = SpellScanner(scanner, ends=scan.ends, every=True).scan(
        series.difference, rng, replicas=min(replicas, 199), noise=noise, gap=gap)
    return replace(t, p_sharp=max(t.p_value, free.p_value))


def exact_ends(t: BreakTest, x: np.ndarray, y: np.ndarray, b: Bins | GroupSeries, bins: int = 3
               ) -> BreakTest:
    """``t`` with both ends moved from the edges of the bins to the boundaries between rows.

    Least squares for one level inside and one outside, among the rows of a few bins around either
    end: one end is moved while the other stays, until nothing changes."""
    if np.array_equal(b.start, b.end):
        return t
    first, stop = (int(k) for k in np.searchsorted(b.start, (t.cutoff, t.end)))
    lo, hi = b.start[max(first - bins, 0)], b.end[min(stop + bins, b.end.size) - 1]
    near = (x >= lo) & (x <= hi)
    values, index = np.unique(x[near], return_inverse=True)
    n = np.r_[0, np.cumsum(np.bincount(index))].astype(float)
    total = np.r_[0.0, np.cumsum(np.bincount(index, y[near] - y[near].mean()))]
    size = n[-1]

    def gains(i, j) -> np.ndarray:
        """Sum of squares between the values from ``i`` up to ``j`` and all others."""
        inside = n[j] - n[i]
        ok = (inside > 0) & (inside < size)
        part = np.where(ok, inside * (size - inside), 1.0)
        return np.where(ok, (total[j] - total[i]) ** 2 * size / part, 0.0)

    k = np.arange(values.size)
    starts = k[(values >= b.start[max(first - bins, 0)]) & (
        values <= b.end[min(first + bins, stop) - 1])]
    ends = k[(values >= b.start[max(stop - bins, first)]) & (
        values <= b.end[min(stop + bins, b.end.size) - 1])]
    i, j = (int(q) for q in np.searchsorted(values, (t.cutoff, t.end)))
    for _ in range(10):
        before = i, j
        some = starts[(starts > 0) & (starts < j)]
        i = int(some[gains(some, j).argmax()]) if some.size else i
        some = ends[ends > i]
        j = int(some[gains(i, some).argmax()]) if some.size else j
        if (i, j) == before:
            break
    some = np.append(starts[(starts > 0) & (starts < j)], i)
    seen = gains(some, j)
    # the average of every value, as in ``refine_jump``: shops with levels of their own are no doubt
    w, mean, on = np.diff(n), np.diff(total) / np.diff(n), (k >= i) & (k < j)
    level = [np.average(mean[m], weights=w[m]) if m.any() else 0.0 for m in (~on, on)]
    rest = np.sqrt(w) * (mean - np.where(on, level[1], level[0]))
    s2 = max(float(rest @ rest) / max(values.size - 3, 1) * carried_on(rest, 2), 1e-300)
    alike = some[(seen[-1] - seen) / s2 <= LR_CRIT_95]
    inside = int(((x >= values[i]) & (x < values[j])).sum())
    gap = float(values[i - 1]), float(values[i])
    ci = no_surer_than_bins((float(values[alike.min() - 1]), float(values[alike.max()])),
                            t.cutoff_ci, b.start)
    return replace(
        t, cutoff=float(values[i]), end=float(values[j]), gap=gap,
        cutoff_ci=(min(ci[0], gap[0]), max(ci[1], gap[1])),
        n_left=t.n - inside, n_right=inside)


def by_counting(t: BreakTest, x: np.ndarray, y: np.ndarray, most: int = 100) -> BreakTest:
    """``t`` with a p-value that no chance can beat where hardly any row is unlike the others.

    If 335 of 337 rows say yes, two with a no on one day are infinitely far from a series without
    any scatter. But two rows out of so many meet by chance once in a hundred tables. Fisher's exact
    test of the rows in the spell against the nearest ones, times the stretches that hold as many.
    The same for amounts of which nine in ten near it are one and the same."""
    known = np.isfinite(x) & np.isfinite(y)
    x, y = x[known], y[known]
    inside = (x >= t.cutoff) & (x < t.end)
    b = int(inside.sum())
    if not np.isfinite(t.p_value) or not 0 < b < x.size:
        return t
    far = np.where(inside, -1.0, np.where(x < t.cutoff, t.cutoff - x, x - t.end))
    near = np.argsort(far, kind="stable")[:b + max(most, 10 * b)]
    values, which, count = np.unique(y[near], return_inverse=True, return_counts=True)
    odd, there = which != count.argmax(), inside[near]
    if values.size > 2 and odd.mean() > 0.1:
        return t
    if values.size == 2 and odd[there].mean() < odd[~there].mean():
        odd = ~odd
    p = stats.hypergeom.sf(odd[there].sum() - 1, odd.size, odd.sum(), b) * x.size / b
    return replace(t, p_value=max(t.p_value, min(1.0, float(p))),
                   p_sharp=max(t.p_sharp, min(1.0, float(p))))


# ---------------------------------------------------------------------------------------
# how large it is
# ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Course:
    """A series with a spell in it, one value per position, in order."""

    at: np.ndarray  # where every position lies
    y: np.ndarray
    weight: np.ndarray
    inside: np.ndarray  # the positions of the spell
    variance: np.ndarray | None = None  # of every value, if the rows behind it tell

    @property
    def distance(self) -> np.ndarray:
        """How far every position is from the spell."""
        own = self.at[self.inside]
        return np.maximum(np.maximum(own[0] - self.at, self.at - own[-1]), 0.0)

    def part(self, keep: np.ndarray) -> Course:
        return Course(self.at[keep], self.y[keep], self.weight[keep], self.inside[keep],
                      None if self.variance is None else self.variance[keep])

    def near(self, width: float) -> Course:
        return self.part(self.distance <= width)

    @classmethod
    def of(cls, bins: Bins, y: np.ndarray, first: float, end: float,
           noise: Noise | None = None) -> Course:
        """The averages of ``y`` in bins that neither end of the spell cuts through."""
        return cls(bins.center, bins.mean(y), bins.count.astype(float),
                   (bins.start >= first) & (bins.start < end),
                   None if noise is None else noise.variance)


@dataclass(frozen=True)
class SpellSize:
    """The level during a spell against a line through the time before and after it."""

    estimate: float
    se: float
    ci: tuple[float, float]
    p_value: float
    width: float  # how far before and after the spell the line goes
    level: float  # average during the spell
    line: tuple[float, float] = (float("nan"), float("nan"))  # at the first position, slope
    remains: float = float("nan")  # how much of the change is still there afterwards
    n: tuple[int, int] = (0, 0)  # positions beside the spell and during it


def _regress(c: Course, columns: list[np.ndarray], rho: float | None = None):
    """Least squares with autocorrelated noise: (coefficients, covariance, variances, degrees of
    freedom); None when that is impossible.

    The variances are the largest of three: those of equal shocks, those that the residuals show
    where they are (HC2), and the least that the rows behind the values allow. Equal shocks are
    the only thing that is known of a spell of one period, because its residual is zero."""
    X, r = np.stack(columns, axis=1), np.sqrt(c.weight / c.weight.mean())
    rho = left_over(X, c.y, c.weight) if rho is None else rho
    A, v = _ar(X * r[:, None], rho), _ar(c.y * r, rho)
    n, p = A.shape
    if n <= p or np.linalg.matrix_rank(A / np.maximum(np.abs(A).max(axis=0), 1e-300)) < p:
        return None
    pull = np.linalg.pinv(A)
    beta = pull @ v
    rest = v - A @ beta
    own = np.clip(1.0 - np.einsum("ij,ji->i", A, pull), 1e-9, None)
    cov = pull @ pull.T * float(rest @ rest) / (n - p)
    seen = ((pull * np.where(own > 1e-6, rest / np.sqrt(own), 0.0)) ** 2).sum(axis=1)
    if c.variance is None:
        least = np.zeros(p)
    else:
        least = (pull @ _ar(np.diag(r), rho)) ** 2 @ c.variance
    return beta, cov, np.maximum.reduce([np.diag(cov), seen, least]), n - p


def _line(c: Course) -> list[np.ndarray]:
    return [np.ones(c.y.size), c.at - c.at[c.inside][0]]


def _straight(c: Course, rho: float) -> bool:
    """Is the course before and after the spell one straight line?"""
    wide = max(float(c.distance.max()), 1e-300)
    u = (c.at - c.at[c.inside].mean()) / wide
    fit = _regress(c, [np.ones(u.size), u, c.inside.astype(float), u**2, u**3], rho)
    if fit is None:
        return False
    beta, cov, _, dof = fit
    if not np.linalg.cond(cov[3:, 3:]) < 1e12:
        return False
    f = float(beta[3:] @ np.linalg.solve(cov[3:, 3:], beta[3:])) / 2
    return bool(stats.f.sf(f, 2, dof) > 0.15)


def _enough(before: int, after: int) -> bool:
    """Do the periods around a spell say what would have been without it? On one side there may be
    very few, as where a new level began two months before a rush, if there are many on the
    other."""
    few, many = sorted((int(before), int(after)))
    return few >= SIDE or few >= 1 and many >= 2 * SIDE


def pick_width(c: Course, rho: float) -> float:
    """The longest time before and after a spell in which the course is a straight line."""
    d, own = c.distance, c.at[c.inside]
    before, after = np.sort(d[c.at < own[0]]), np.sort(d[c.at > own[-1]])
    if not _enough(before.size, after.size):
        return float("nan")
    few, some = (max(float(before[min(k, before.size) - 1]), float(after[min(k, after.size) - 1]))
                 for k in (NEAR, 2 * NEAR))
    widest = max(float(before[-1]), float(after[-1]))
    for width in np.geomspace(widest, some, 8) if widest > some else ():
        if _straight(c.near(width * (1 + 1e-9)), rho):
            return float(width * (1 + 1e-9))
    return min(some if _straight(c.near(some * (1 + 1e-9)), rho) else few, widest) * (1 + 1e-9)


def spell_size(
    c: Course, *, width: float | None = None, rho: float = 0.0, cautious: bool = False,
) -> SpellSize:
    """How much the level differs during the spell from what the time around it implies.

    ``rho`` is the autocorrelation that the scan found. It chooses how much of the course is used
    (``width``); the error of the size comes from what is left over there, ``cautious`` for an
    interval that is printed (see :func:`natex.sweep.local.left_over`)."""
    nan = float("nan")
    none = SpellSize(nan, nan, (nan, nan), nan, nan, nan)
    if not c.inside.any():
        return none
    width = pick_width(c, rho) if width is None else width
    if not np.isfinite(width):
        return none
    c = c.near(width)
    own = c.at[c.inside]
    if not _enough((c.at < own[0]).sum(), (c.at > own[-1]).sum()):
        return none
    columns = [*_line(c), c.inside.astype(float)]
    fit = _regress(c, columns, left_over(np.stack(columns, axis=1), c.y, c.weight, cautious))
    if fit is None:
        return none
    beta, _, var, dof = fit
    est, se = float(beta[2]), float(np.sqrt(var[2]))
    q = float(stats.t.ppf(0.975, dof))
    return SpellSize(
        est, se, (est - q * se, est + q * se),
        float(2 * stats.t.sf(abs(est / se), dof)) if se > 0 else nan, float(width),
        float(np.average(c.y[c.inside], weights=c.weight[c.inside])),
        (float(beta[0]), float(beta[1])), _remains(c, est),
        (int((~c.inside).sum()), int(c.inside.sum())))


def _remains(c: Course, estimate: float) -> float:
    """How much of a change is still there afterwards, as a share of it.

    The line before the spell goes on behind it with a step of its own. Where the level climbs
    during the spell it seems to wander anyway, and then a last step down counts for a return.
    So the time before and after is also compared by itself, if it shows a clear step. A single
    period on one side cannot tell."""
    late = (c.at > c.at[c.inside][-1]).astype(float)
    if min(late.sum(), late.size - late.sum() - c.inside.sum()) < 2:
        return float("nan")
    seen = _regress(c, [*_line(c), c.inside.astype(float), late])
    if seen is None or estimate == 0:
        return float("nan")
    out, beside = float(seen[0][3]), c.part(~c.inside)
    seen = _regress(beside, [np.ones(beside.y.size), beside.at - c.at[c.inside][0],
                             late[~c.inside]])
    if seen is not None and abs(seen[0][2]) > max(
            abs(out), stats.t.ppf(0.975, seen[3]) * np.sqrt(seen[2][2])):
        out = float(seen[0][2])
    return out / estimate


def steady(c: Course, rho: float = 0.0) -> tuple[float, float, float]:
    """Does the course drift apart from the spell, and does it change its direction? (slope, its
    p-value, the p-value of a bow), from everything before and after the spell."""
    during = c.inside.astype(float)
    line = _regress(c, [*_line(c), during], rho)
    u = _line(c)[1] / max(float(np.ptp(c.at)), 1e-300)
    bow = _regress(c, [*_line(c), during, u**2], rho)
    slope, p, course = float("nan"), float("nan"), float("nan")
    if line is not None and line[2][1] > 0:
        slope = float(line[0][1])
        p = float(2 * stats.t.sf(abs(slope) / np.sqrt(line[2][1]), line[3]))
    if bow is not None and bow[2][3] > 0:
        course = float(2 * stats.t.sf(abs(bow[0][3]) / np.sqrt(bow[2][3]), bow[3]))
    return slope, p, course


# ---------------------------------------------------------------------------------------
# would it be found where nothing happened, and is it found again?
# ---------------------------------------------------------------------------------------


def placebo_spells(c: Course, width: float, most: int = 40) -> Placebo:
    """The same estimate for other stretches of as many periods, as if something had happened then.

    The periods of the spell itself are left out, and no stretch reaches across them."""
    nan, beside, long = float("nan"), c.part(~c.inside), int(c.inside.sum())
    seam = int((c.at < c.at[c.inside][0]).sum())
    first = np.arange(3, beside.y.size - long - 2)
    first = first[(first + long <= seam) | (first >= seam)]
    if first.size > most:
        first = first[np.linspace(0, first.size - 1, most).round().astype(int)]
    at, effects = [], []
    for j in first:
        inside = np.zeros(beside.y.size, dtype=bool)
        inside[j: j + long] = True
        e = spell_size(replace(beside, inside=inside), width=width).estimate
        if np.isfinite(e):
            at.append(float(beside.at[j]))
            effects.append(e)
    at, effects, own = np.array(at), np.array(effects), spell_size(c, width=width).estimate
    p = share = nan
    if effects.size >= 5 and np.isfinite(own):
        p = (1 + int((np.abs(effects) >= abs(own)).sum())) / (effects.size + 1)
        share = float(np.quantile(np.abs(effects), 0.95)) / abs(own) if own else nan
    return Placebo(at, effects, float(p), own, share)


def parts(
    x: np.ndarray, inside: np.ndarray, rng: np.random.Generator, *, unit: np.ndarray | None = None,
    independent: bool = False, splits: int = SPLITS,
) -> Halves:
    """Random halves of the rows at ``x``, both with something of the spell in them.

    Whole units of a panel, or whole dates, or single rows if they are ``independent``. Nothing
    if none of that is possible: half of a month tells nothing about the other half when one
    thing moved all of its rows, and a spell of a few dates cannot be split by dates."""
    most = min(MOST, int(TIMES / max(1, np.unique(x).size)))
    if unit is not None:
        return Halves(x, unit, rng, splits, most)
    _, rows = np.unique(x[inside], return_counts=True)
    if rows.size >= 2 * LEAST:
        return Halves(x, None, rng, splits, most)
    if not independent or not rows.size or rows.min() < 2 * LEAST:
        return Halves(x[:0], None, rng)
    rank = np.empty(x.size)
    rank[np.argsort(x, kind="stable")] = np.arange(x.size)
    return Halves(rank, None, rng, splits, most)


def found_again(
    x: np.ndarray, splits: Iterable[tuple[np.ndarray, np.ndarray]],
    look: Callable[[np.ndarray], tuple[float, float, float] | None],
    measure: Callable[[np.ndarray, float, float], SpellSize | None],
    seen: list[tuple[float, float, float, float]] | None = None,
    ends: tuple[float, float] | None = None,
) -> HeldOut:
    """The spell that ``look`` finds in one half of the rows at ``x``, as ``measure`` sees it in the
    other half. Half of the quarters may know of a rise one quarter too late. That quarter is then
    no time before the rise, but one of which nothing is known. What each half says is added to
    ``seen``. Nothing is asked of halves in which the spell in question, between ``ends``, could not
    be measured where the other half sees it."""
    seen = [] if seen is None else seen
    for find, test in splits:
        def measured(first: float, end: float) -> SpellSize | None:
            return measure(test & ~in_between(x, find, first, end), first, end)

        if ends is not None:
            own = [as_found(np.unique(x[find]), at)[1] for at in ends]
            there = measured(*own) if own[0] < own[1] else None
            if there is None or np.isnan(there.p_value):
                continue
        found = look(find)
        size_there = None if found is None else measured(*found[:2])
        if size_there is not None:
            seen.append((found[0], found[2], size_there.estimate, size_there.p_value))
    return summarise_halves(seen, getattr(splits, "drawn", 0))


# ---------------------------------------------------------------------------------------
# in words
# ---------------------------------------------------------------------------------------


def during(r: Variable, first: float, end: float, whole: bool = False) -> str:
    """When it was: "in Sep 2005", "from Mar 2020 to May 2020", "from 2020-03-16 to 2020-05-31".

    ``end`` is the first time after it. Until then nothing may be known of it in a table with a
    row now and then, so the last row before counts, unless the ``whole`` time is meant: a
    stretch that somebody named, or the steps in which rows are counted."""
    x = np.unique(r.values[np.isfinite(r.values)])
    inside = x[(x >= first - 1e-9) & (x < end - 1e-9)]
    last = float(inside[-1]) if inside.size else first
    one, two = r.show(first), r.show(last)
    if r.transform == "date" and (x.size < 2 or whole or np.median(np.diff(x)) < 0.05):
        a, b = decimal_year_to_date(first), decimal_year_to_date(last)
        if whole:
            b = max(a, decimal_year_to_date(end) - pd.Timedelta(days=1))
            two = f"{b:%b %Y}"
        if a.day > 1 or (b + pd.Timedelta(days=1)).day > 1:
            one, two = f"{a:%Y-%m-%d}", f"{b:%Y-%m-%d}"
    if tells_age(r.key):  # those born in these years are people
        return f"at {r.key} = {one}" if one == two else f"at {r.key} = {one} to {two}"
    if one == two:
        return f"{'on' if one[4:5] == '-' else 'in'} {one}"
    return f"from {one} to {two}"
