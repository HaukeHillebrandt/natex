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
    LR_CRIT_95,
    Bins,
    BreakScanner,
    BreakTest,
    _Inside,
    _lag,
    autocorrelation,
    tail_p_value,
    untestable,
)
from natex.sweep.local import HeldOut, Placebo, _ar, halves, left_over, summarise_halves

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
STAGES = ((39, 0.3), (199, 0.1))  # replicas, and the p-value up to which it takes more of them
BLOCK = 50  # series that are looked at together: what is computed for them fits into the cache
# Slow waves: humps at least this many positions wide, and this share of them, up to that share.
# What comes and goes within less than an eighth of the time is no slow wave
NARROWEST, NARROW, WIDEST, WIDER = 6.0, 0.125, 0.3, 1.4
FWHM = 2.3548  # width of a bell at half of its height, in standard deviations
ROWS_INSIDE = 5  # rows that a period needs to say by itself how uncertain its average is
TOP = 8  # one in so many shocks is drawn along a power law
BESIDE = 8  # periods before a place, and after it, that show how large shocks are there
NEAR = 5  # positions on both sides of a spell that its size is measured with at least
LEAST = 4  # dates, or rows per date, that a spell needs in each half of the data
PRIOR = 4.0  # rows that the scatter of all periods counts for in that of a single one
LEAST_NOISE = 0.5  # of what chance does to the values at least. Below that a calendar made them
SMOOTH = ("smooth", "jump", "kink", "hump")  # what a series can be without a spell
# parameters beyond those of the curve. Where a change begins is free for all of them alike
EXTRA = {"smooth": 0, "jump": 1, "kink": 1, "odd": 1, "hump": 2, "spell": 2, "single": 2,
         "second": 2}


@dataclass(frozen=True)
class Noise:
    """How uncertain every value is, as far as the rows behind it tell."""

    kind: str  # "counts": 2 sqrt(count + 3/8) | "shares": of rows with yes | "averages"
    variance: np.ndarray  # of every value
    rows: np.ndarray  # behind every value

    @property
    def alone(self) -> np.ndarray:
        """The positions whose value can be judged by itself."""
        return np.ones(self.rows.size, bool) if self.kind == "counts" else self.rows >= ROWS_INSIDE


def counted(m: int, lot: float = 1.0) -> Noise:
    """The noise of ``m`` counts on the scale of :func:`natex.sweep.designs.counts`, of rows that
    come in lots of this size (see :mod:`natex.sweep.lots`)."""
    return Noise("counts", np.full(m, float(lot)), np.full(m, np.inf))


def of_rows(index: np.ndarray, y: np.ndarray, count: np.ndarray) -> Noise | None:
    """The noise of averages over independent rows; None where most periods have few of them.

    A few rows say little about their own scatter, so that of all rows counts for ``PRIOR`` more."""
    m = count.size
    if np.median(count) < ROWS_INSIDE:
        return None
    mean = np.bincount(index, y, m) / count
    inside = np.bincount(index, (y - mean[index]) ** 2, m)
    usual = float(inside.sum()) / max(y.size - m, 1)
    if not usual > 1e-12 * float(np.var(y)):
        return None  # everybody at one value gives the same answer
    share = bool(((y == 0) | (y == 1)).all())
    return Noise("shares" if share else "averages",
                 (inside + PRIOR * usual) / (count - 1 + PRIOR) / count, count)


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
class _Look:
    """The best model of every kind for some series."""

    bic: dict[str, np.ndarray]  # by background and series
    place: dict[str, np.ndarray]  # by background: which shape it is for the first series
    ends: np.ndarray  # of the best spell of every series: its first position and the first one
    # after it. 7.5: only the second half of position 7 belongs to it

    def best(self, kind: str) -> np.ndarray:
        return self.bic[kind].min(axis=0)

    def first(self, kind: str) -> tuple[int, np.ndarray]:
        """The background of the best spell or odd period of the first series, and its ends."""
        r = int(self.bic[kind][:, 0].argmin())
        j = int(self.place[kind][r])
        return r, self.ends[0] if kind == "spell" else np.array([j, j + 1.0])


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
        self.models = [i for i, mod in enumerate(s.models)
                       if mod.curves is None and (every or s._easy[i])]
        self._open = np.zeros(m + 1, dtype=bool)  # where a spell can begin or end
        self._open[at] = True
        self.runs = self._runs()
        if not self.runs:
            self.reason = "no spell leaves enough rows and periods before it and after it"
            return
        # (first position, first one after it) of every spell that is tried
        self.pairs = np.concatenate([np.add.outer(np.arange(a, b), (0, k)) for k, a, b in self.runs])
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
        return [(k, low, high - k + 1) for k in range(2, max(int(LONGEST * self.scanner.m), 2) + 1)
                if high - k >= low]

    def _prepare(self) -> None:
        """What every curve takes out of every shape, and how much of the shape is left. The curves
        with the same autocorrelation are one block, and those with fewer terms have zeros."""
        s, m, (first, stop) = self.scanner, self.scanner.m, self.pairs.T
        one, fine = np.arange(m), np.r_[self._open, np.ones(len(self.shapes) - m - 1, dtype=bool)]
        most, count = max(s.models[i].q.shape[1] for i in self.models), len(self.models)
        self._left, self._size, self._blocks = np.empty((count, m + 1, m + 1)), np.empty(count), []
        self._weight = np.empty((first.size, count), dtype=np.float32)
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
            shapes, single, pairs = (_inverse(w, raw.max()).astype(np.float32) for w in (
                np.where(fine, raw - (taken**2).sum(axis=1), 0.0),
                _apart(left, one, one + 1), _apart(left, first, stop)))
            self._weight[:, mine] = pairs.T
            self._blocks.append((rho, mine, q, taken, (
                shapes[:, None], single[:, None], self._weight[:, mine, None])))
        # The step in the middle of a period is the average of those at its beginning and its end
        self._halves = a, b = np.arange(2 * m + 1) // 2, np.arange(1, 2 * m + 2) // 2
        self._own = (self._left[:, a, a] + 2 * self._left[:, a, b] + self._left[:, b, b]) / 4

    # -- likelihoods ---------------------------------------------------------------
    def _look(self, y: np.ndarray, more: float | np.ndarray = 0.0,
              alone: np.ndarray | None = None) -> _Look:
        """The best model of every kind for the columns of ``y``.

        ``more`` is what the scatter inside the positions adds to the sums of squares. ``alone``
        marks the positions at which one period by itself can be a spell; None: nowhere."""
        more = np.broadcast_to(more, y.shape[1])
        if y.shape[1] > BLOCK:
            looks = [self._look(y[:, k: k + BLOCK], more[k: k + BLOCK], alone)
                     for k in range(0, y.shape[1], BLOCK)]
            return _Look({k: np.hstack([look.bic[k] for look in looks]) for k in looks[0].bic},
                         looks[0].place, np.concatenate([look.ends for look in looks]))
        s, m, columns = self.scanner, self.scanner.m, np.arange(y.shape[1])
        kinds = [*SMOOTH, "spell", "odd", *([] if alone is None else ["single", "second"])]
        shape = len(self.models), columns.size
        won = {k: np.zeros(shape) for k in kinds}  # what the best one takes away
        place = {k: np.zeros(len(self.models), dtype=int) for k in kinds}
        left, scores = np.empty(shape), np.empty((*shape, m + 1))
        for rho, mine, q, taken, weights in self._blocks:
            lagged = _lag(y, rho).T
            fits = lagged @ q
            left[mine] = (lagged**2).sum(axis=1) + more - (fits**2).sum(axis=2)
            score = lagged @ self._lagged[rho].T - fits @ taken
            scores[mine] = score[:, :, : m + 1]
            for kind, gains in self._gains(score.astype(np.float32), weights, alone):
                won[kind][mine] = gains.max(axis=2)
                place[kind][mine] = gains[:, 0].argmax(axis=1)
                if kind == "odd" and alone is not None:
                    won["second"][mine] = np.partition(gains, m - 2, axis=2)[:, :, m - 2]
        n = s._size
        floor = np.maximum(1e-13 * ((y**2).sum(axis=0) + more) + 1e-300, self._least)
        fixed = (s._k * np.log(n) - np.log(1 - s._rho**2))[self.models]

        def bic(kind: str, gain: np.ndarray, r: np.ndarray) -> np.ndarray:
            rest = np.maximum(left[r, columns] - gain, floor)
            return fixed[r] + EXTRA[kind] * np.log(n) + n * np.log(rest / n)

        found = {k: bic(k, won[k], np.arange(len(fixed))[:, None]) for k in kinds}
        # The best spells of every series once more, with ends that may lie within a period
        best = np.argsort(found["spell"], axis=0, kind="stable")[:REFINED]
        gain, ends = self._refined(best.ravel(), scores[best, columns].reshape(-1, m + 1))
        found["spell"][best, columns] = bic("spell", gain.reshape(best.shape), best)
        k = found["spell"][best, columns].argmin(axis=0)
        return _Look(found, place, ends.reshape(*best.shape, 2)[k, columns])

    def _gains(self, score: np.ndarray, weights: list[np.ndarray], alone: np.ndarray | None
               ) -> Iterator[tuple[str, np.ndarray]]:
        """What every shape takes away from the squares that every curve leaves, by kind."""
        m, (shapes, single, pairs) = self.scanner.m, weights
        gains = score * score
        gains *= shapes
        for kind, rows in self.rows.items():
            yield kind, gains[:, :, rows]
        most = np.zeros(score.shape[:2], dtype=np.float32)
        for _, gains in self._each_run(np.moveaxis(score[:, :, : m + 1], 2, 0), pairs):
            np.maximum(most, gains.max(axis=0), out=most)
        yield "spell", most[:, :, None]
        gains = score[:, :, :m] - score[:, :, 1: m + 1]
        gains *= gains
        gains *= single
        yield "odd", gains
        if alone is not None:
            yield "single", gains * alone

    def _each_run(self, steps: np.ndarray, weight: np.ndarray) -> Iterator[tuple[int, np.ndarray]]:
        """What the spells of every length take away: the number of the first one among all
        ``pairs``, and one row for each of them. ``steps`` and ``weight`` have their first axis
        for positions and pairs. So what belongs to one of them lies side by side in memory, and
        every start with every length takes no longer than a coarse grid of them would."""
        steps, n = np.ascontiguousarray(steps, dtype=np.float32), 0
        room = np.empty_like(steps)
        for k, a, b in self.runs:
            gains = np.subtract(steps[a: b], steps[a + k: b + k], out=room[: b - a])
            gains *= gains
            gains *= weight[n: n + b - a]
            yield n, gains
            n += b - a

    def _refined(self, r: np.ndarray, score: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The best spell on every background ``r``, one per row of ``score``, and its ends: the
        best one of whole periods with its ends moved, one after the other."""
        m, rows, (a, b) = self.scanner.m, np.arange(r.size), self._halves
        most, j = np.zeros(r.size, dtype=np.float32), np.zeros(r.size, dtype=int)
        for n, gains in self._each_run(score.T, self._weight[:, r]):
            top = gains.max(axis=0)
            better = np.flatnonzero(top > most)
            if better.size:
                most[better], j[better] = top[better], n + gains[:, better].argmax(axis=0)
        first, stop = self.pairs[j].T
        gain = (score[rows, first] - score[rows, stop]) ** 2 * self._weight[j, r]
        ends = [2 * first, 2 * stop]  # in halves of a period
        longest, free = 2 * max(int(LONGEST * m), 2), self._open[a] & self._open[b]
        score = (score[:, a] + score[:, b]) / 2
        for n, move in enumerate(MOVES if self.ends is None else ()):
            this, other = ends[(n + 1) % 2], ends[n % 2]
            p = np.clip(this + move, 0, 2 * m)
            begin, end = np.minimum(p, other), np.maximum(p, other)
            # two periods at least that it covers completely, and only ends that can be tried
            fine = free[p] & (a[end] - b[begin] > 1) & (end - begin <= longest) & (
                np.abs(move) <= np.maximum(np.abs(other - this) // 2, 4))
            # the middle of a period counts only once one of the ends may be there
            some = (a, b) if ((move | this | other) & 1).any() else (a,)
            both = sum(self._left[r, x[p], y[other]] for x in some for y in some) / len(some) ** 2
            gains = fine * (score[rows, p] - score[rows, other]) ** 2 * _inverse(
                self._own[r, p] + self._own[r, other] - 2 * both, self._size[r])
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
        r = int(look.bic[kind][:, 0].argmin())
        i = self.models[r]
        rho, k = s.models[i].rho, s._k[i] + EXTRA[kind]
        rest = s.m * np.exp((look.bic[kind][r, 0] - k * np.log(s.m) + np.log(1 - rho**2)) / s.m)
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
        alone = None if noise is None else noise.alone & self._open[:-1] & self._open[1:]
        if alone is not None and not alone.any():
            alone = None  # no period can be judged by itself
        self._least = 0.0 if noise is None else LEAST_NOISE * float(
            (noise.variance * (s.root_w / spread) ** 2).sum())
        if gap is not None:
            s._inside = z = self._known(y, gap, alone, center, spread)
            more = 0.0 if z is None else z.weight * z.variance
        look = self._look(y, more, alone)
        lead = {k: float(v[0]) for k, v in self._lead(look).items()}
        # one period and several in a row are two questions, and the clearer answer counts for one
        # of two: how far a single period may stray says nothing about several that stray together
        kind = max(lead, key=lead.get)
        r, pair = look.first(kind)
        i, p = self.models[r], 1.0  # something else is as good a description
        if lead[kind] > (WORTH if self.ends is None else 0.0):
            null = _Null(self, y, look, i, pair, noise, center, spread)
            sup = np.zeros(0)
            for most, enough in (*((min(k, replicas), p) for k, p in STAGES), (replicas, 0.02),
                                 (4 * replicas, 0.0)):
                while sup.size < most:
                    drawn, scatter = null.draw(rng, min(most - sup.size, 500))
                    sup = np.r_[sup, self._lead(self._look(drawn, scatter, alone))[kind]]
                if (1 + int((sup >= lead[kind]).sum())) / (sup.size + 1) > enough:
                    break
            size = s._size
            p = min(1.0, len(lead) * tail_p_value(
                sup, lead[kind], size / max(size - s._k[i] - 3, 1.0)))
        if p == 1.0 and self.ends is None and alone is None and (
                look.best("odd")[0] + np.log(s._size) < look.best("spell")[0]):
            one, both = look.first("odd")
            if self._open[both.astype(int)].all():
                # one odd period, or several in a row: the clearer of two answers
                kind, r, pair, p = "odd", one, both, min(1.0, 2 * self._stray(y, one, int(both[0])))
        extra = 2 - EXTRA[kind] - (self.ends is not None)
        gain = float((look.best("smooth") - look.best(kind))[0]) - extra * np.log(s._size)
        return self._result(y, more, r, pair, gain, p)

    def locate(self, ybar: np.ndarray, alone: np.ndarray | None = None
               ) -> tuple[int, int, float] | None:
        """(first position, first one after it, sign) of the best spell, without a p-value."""
        y = np.asarray(ybar, dtype=float)
        if self.reason is not None or not np.ptp(y) > 0:
            return None
        self.scanner._inside, self._least = None, 0.0
        y = ((y - y.mean()) / np.ptp(y) * self.scanner.root_w)[:, None]
        look = self._look(y, 0.0, alone)
        kind = min((k for k in ("spell", "single") if k in look.bic),
                   key=lambda k: look.best(k)[0])
        r, pair = look.first(kind)
        score, gains = self._explains(y, r)
        a, b = _whole(pair, gains)
        return a, b, float(np.sign(score[a] - score[b]))

    def _stray(self, y: np.ndarray, r: int, j: int) -> float:
        """How often one period is as far beyond all others as period ``j`` is by chance alone.

        The others are looked at without it. The tail is as heavy as they show it (Hill 1975), and
        never lighter than where the variance is only just finite."""
        one, m = np.arange(y.size), y.size
        size = _inverse(_apart(self._left[r], one, one + 1), self._size[r])
        score, _ = self._explains(y, r)
        step = score[:-1] - score[1:]
        rest = y - (step[j] * size[j] * self.scanner.root_w * (one == j))[:, None]
        score, _ = self._explains(rest, r)
        others = np.sort(np.abs(np.delete((score[:-1] - score[1:]) * np.sqrt(size), j)))
        top = max(5, m // TOP)
        beyond = np.log(np.maximum(others[-top:], 1e-300) / max(others[-top - 1], 1e-300))
        index = min(2.0, (top - 1) / max(float(beyond.sum()), 1e-9))
        return float((others[-1] / max(abs(step[j]) * np.sqrt(size[j]), 1e-300)) ** index)

    def _explains(self, y: np.ndarray, r: int) -> tuple[np.ndarray, Callable]:
        """The products of the steps from every position on with what background ``r`` leaves over,
        and how much of that the spells from the positions ``first`` up to ``b`` take away."""
        mod = self.scanner.models[self.models[r]]
        steps = self._lagged[mod.rho][: y.size + 1]
        v = _lag(y, mod.rho)[:, 0]
        score = steps @ (v - mod.q @ (mod.q.T @ v))

        def gains(first: np.ndarray, b: int) -> np.ndarray:
            return (score[first] - score[b]) ** 2 * _inverse(
                _apart(self._left[r], first, b), self._size[r])

        return score, gains

    def _result(self, y, more, r: int, pair, gain: float, p: float) -> BreakTest:
        """The answer, with all starts that describe the series about as well."""
        s, mod = self.scanner, self.scanner.models[self.models[r]]
        _, gains = self._explains(y, r)
        a, b = _whole(pair, gains)
        first = np.arange(1, b)
        seen = gains(first, b)
        v = _lag(y, mod.rho)[:, 0]
        rest = float(v @ v - ((mod.q.T @ v) ** 2).sum()) + more - seen[a - 1]
        s2 = max(rest / max(s._size - mod.q.shape[1] - 1, 1), 1e-300)
        near = first[(seen[a - 1] - seen) / s2 <= LR_CRIT_95]
        inside = int(s.count[a:b].sum())
        return BreakTest(
            kind=SPELL, cutoff=float(s.start[a]),
            cutoff_ci=(float(s.end[near.min() - 1]), float(s.start[near.max()])),
            gap=(float(s.end[a - 1]), float(s.start[a])), gain=gain, p_value=float(p),
            p_sharp=float(p), df_smooth=mod.df, rho=mod.rho, n=int(s.n),
            n_left=int(s.n) - inside, n_right=inside, end=float(s.start[b]))


def _apart(products: np.ndarray, a: np.ndarray, b: np.ndarray | int) -> np.ndarray:
    """The squared distances of two rows, from the ``products`` of all rows with each other."""
    size = np.diagonal(products, axis1=-2, axis2=-1)
    return size[..., a] + size[..., b] - 2 * products[..., a, b]


def _inverse(left: np.ndarray, size: float | np.ndarray) -> np.ndarray:
    """1 / ``left``, or 0 for a shape of which nothing is left, as the curve can do the same.
    ``size`` are the squares of the largest shape."""
    known = left > 1e-9 * size
    return np.where(known, 1.0 / np.where(known, left, 1.0), 0.0)


def _whole(pair: np.ndarray, gains: Callable) -> tuple[int, int]:
    """The best spell of whole periods among those next to ``pair``, whose ends can lie within one."""
    first, stop = (np.unique([np.floor(p), np.ceil(p)]).astype(int) for p in pair)
    size = np.stack([gains(first, int(b)) for b in stop], axis=1)
    a, b = np.unravel_index(int(size.argmax()), size.shape)
    return int(first[a]), int(stop[b])


class _Null:
    """New series without a spell, as like the one in question as they can be."""

    def __init__(self, scan: SpellScanner, y: np.ndarray, look: _Look, i: int, pair: np.ndarray,
                 noise: Noise | None, center: float, spread: float) -> None:
        self.s = s = scan.scanner
        self.noise, self.center, self.spread = noise, center, spread
        m, at = s.m, np.arange(s.m)
        part = np.clip(pair[1] - at, 0, 1) - np.clip(pair[0] - at, 0, 1)  # of every position
        inside = part > 0

        def fit(design: np.ndarray, rho: float) -> np.ndarray:
            return np.linalg.lstsq(_lag(design, rho), _lag(y, rho)[:, 0], rcond=None)[0]

        # the best description without a spell, on a curve that is one step more flexible. One odd
        # period stands aside: it is part of the noise and no part of the curve
        kind = min(SMOOTH, key=lambda k: look.best(k)[0])
        r = int(look.bic[kind][:, 0].argmin())
        mod = s.models[s._looser(scan.models[r])]
        design = mod.design
        if kind != "smooth":
            shape = scan.shapes[scan.rows[kind]][int(look.place[kind][r])]
            design = np.c_[design, shape * s.root_w]
        full, odd = design, None
        if look.best("odd")[0] < look.best(kind)[0]:
            odd = int(look.first("odd")[1][0])
            full = np.c_[design, (at == odd) * s.root_w]
        self.mean = design @ fit(full, mod.rho)[: design.shape[1]]
        # how much periods hang together shows next to the spell, not when it is taken for noise
        own = s.models[s._looser(i)]
        beside = np.c_[own.design, part * s.root_w]
        rest = y[:, 0] - beside @ fit(beside, own.rho)
        self.rho = autocorrelation(rest, beside.shape[1] + 1)
        q = np.linalg.qr(_lag(full, mod.rho))[0]
        alone = np.clip(1 - (q**2).sum(axis=1), 0.05, None)
        if odd is not None:
            alone[odd] = 1.0
        shocks = _lag((y[:, 0] - self.mean)[:, None], self.rho)[:, 0] / np.sqrt(alone)
        out = np.zeros(m, dtype=bool)
        if noise is not None:  # the spell is no noise where the noise is known
            out = inside | (np.r_[False, inside[:-1]] & (self.rho > 0.3))
        q = np.linalg.qr(_lag(beside, own.rho))[0]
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
            value = 2 * np.sqrt(rng.poisson(rng.gamma(rate / lot, lot) if lot > 0 else rate) + 3 / 8)
        elif z.kind == "shares":
            n = z.rows.astype(int)[:, None]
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
    noise = of_rows(b.index, y, b.count) if independent else None
    t = made.of(scanner).scan(b.mean(y), rng, replicas=replicas, noise=noise)
    return exact_ends(t, x, y, b) if t.p_value <= 0.05 and made.ends is None else t


def in_gap(series: GroupSeries, scanner: BreakScanner, made: Scanners, rng: np.random.Generator,
           *, replicas: int, independent: bool) -> BreakTest:
    """The clearest spell of the gap between a group and the others.

    The search takes a gap that is flat or drifts gently for granted. Whether any smooth curve
    would do as well is asked afterwards (``p_sharp``)."""
    gap = series.noise if independent else None
    noise = None if gap is None else Noise(
        "averages", gap[0], np.minimum(series.n_treated, series.n_control))
    scan = made.of(scanner)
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
    s2 = max((float(((y[near] - y[near].mean()) ** 2).sum()) - float(seen[-1])) / max(size - 3, 1),
             1e-300)
    alike = some[(seen[-1] - seen) / s2 <= LR_CRIT_95]
    inside = int(((x >= values[i]) & (x < values[j])).sum())
    return replace(
        t, cutoff=float(values[i]), end=float(values[j]),
        gap=(float(values[i - 1]), float(values[i])),
        cutoff_ci=(float(values[alike.min() - 1]), float(values[alike.max()])),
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


def pick_width(c: Course, rho: float) -> float:
    """The longest time before and after a spell in which the course is a straight line."""
    d, own = c.distance, c.at[c.inside]
    before, after = np.sort(d[c.at < own[0]]), np.sort(d[c.at > own[-1]])
    if min(before.size, after.size) < 3:
        return float("nan")
    few, some = (max(float(before[min(k, before.size) - 1]), float(after[min(k, after.size) - 1]))
                 for k in (NEAR, 2 * NEAR))
    widest = max(float(before[-1]), float(after[-1]))
    for width in np.geomspace(widest, some, 8) if widest > some else ():
        if _straight(c.near(width * (1 + 1e-9)), rho):
            return float(width * (1 + 1e-9))
    return min(some if _straight(c.near(some * (1 + 1e-9)), rho) else few, widest) * (1 + 1e-9)


def spell_size(c: Course, *, width: float | None = None, rho: float = 0.0) -> SpellSize:
    """How much the level differs during the spell from what the time around it implies.

    ``rho`` is the autocorrelation that the scan found. It chooses how much of the course is used
    (``width``); the error of the size comes from what is left over there (see
    :func:`natex.sweep.local.left_over`)."""
    nan = float("nan")
    none = SpellSize(nan, nan, (nan, nan), nan, nan, nan)
    if not c.inside.any():
        return none
    width = pick_width(c, rho) if width is None else width
    if not np.isfinite(width):
        return none
    c = c.near(width)
    own = c.at[c.inside]
    late = (c.at > own[-1]).astype(float)
    if min((c.at < own[0]).sum(), late.sum()) < 3:
        return none
    during = c.inside.astype(float)
    fit = _regress(c, [*_line(c), during])
    if fit is None:
        return none
    beta, _, var, dof = fit
    est, se = float(beta[2]), float(np.sqrt(var[2]))
    q = float(stats.t.ppf(0.975, dof))
    stays = _regress(c, [*_line(c), during, late])
    return SpellSize(
        est, se, (est - q * se, est + q * se),
        float(2 * stats.t.sf(abs(est / se), dof)) if se > 0 else nan, float(width),
        float(np.average(c.y[c.inside], weights=c.weight[c.inside])),
        (float(beta[0]), float(beta[1])),
        nan if stays is None or est == 0 else float(stays[0][3]) / est,
        (int((~c.inside).sum()), int(c.inside.sum())))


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
    independent: bool = False, splits: int = 5,
) -> Iterator[tuple[np.ndarray, np.ndarray]] | Iterable:
    """Random halves of the rows at ``x``, both with something of the spell in them.

    Whole units of a panel, or whole dates, or single rows if they are ``independent``. Nothing
    if none of that is possible: half of a month tells nothing about the other half when one
    thing moved all of its rows, and a spell of a few dates cannot be split by dates."""
    if unit is not None:
        return halves(x, unit, rng, splits)
    _, rows = np.unique(x[inside], return_counts=True)
    if rows.size >= 2 * LEAST:
        return halves(x, None, rng, splits)
    if not independent or not rows.size or rows.min() < 2 * LEAST:
        return ()
    rank = np.empty(x.size)
    rank[np.argsort(x, kind="stable")] = np.arange(x.size)
    return halves(rank, None, rng, splits)


def found_again(
    splits: Iterable[tuple[np.ndarray, np.ndarray]],
    look: Callable[[np.ndarray], tuple[float, float, float] | None],
    measure: Callable[[np.ndarray, float, float], SpellSize | None],
) -> HeldOut:
    """The spell that ``look`` finds in one half, as ``measure`` sees it in the other half."""
    seen = []
    for find, test in splits:
        found = look(find)
        size_there = None if found is None else measure(test, found[0], found[1])
        if size_there is not None:
            seen.append((found[0], found[2], size_there.estimate, size_there.p_value))
    return summarise_halves(seen)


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
