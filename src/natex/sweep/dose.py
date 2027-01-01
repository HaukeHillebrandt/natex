"""Treatments that are amounts: a minimum wage, a tax rate, a price, a dosage, a speed limit.

Units of a panel change an amount in steps, at different dates and by different sizes. A yes/no
column "it was raised" loses how far. :func:`dose_effect` measures what an outcome does for every
unit of the amount. Cells of units that changed it are compared with the units that had kept
theirs until then:

    effect per unit = sum of w * sign(A) * gap  /  sum of w * |A|

``A`` is the amount minus the first one of the same unit, ``gap`` the outcome minus what the unit's
own level and the common movement of the units without a step imply (the imputation estimator of
Borusyak, Jaravel and Spiess 2024). That is a weighted average of the slopes ``gap / A`` with
weights that are never negative (de Chaisemartin, D'Haultfoeuille, Pasquier, Sow and Vazquez-Bare
2024; de Chaisemartin and D'Haultfoeuille 2024 for effects that last), so it stays right when units
respond differently or later. A unit serves as a comparison only until its own first step. ``w`` is
the share of units that had kept theirs in that period: where one of fifty is left, it says little.

The p-value hands the whole path of the amount (when, how far, up or down) to other units that were
there at the time, as :func:`natex.sweep.did.adoption_effect` does with yes/no policies. The 95%
interval holds every effect per unit that this test would not reject. It is not exact where units
respond differently, but it needs no large numbers: with few units it is as wide as it has to be.

What only an amount can show is whether larger steps do more (:attr:`DoseEffect.more`).
"""

from __future__ import annotations

import re
from collections.abc import Hashable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from natex.data import parse
from natex.sweep.breaks import tail_p_value
from natex.sweep.derived import FEW, LAGS, _step
from natex.sweep.did import (
    ALONE,
    CELLS,
    MATTERS,
    MORE,
    _could_have,
    _every_way,
    _exchanged,
    _gaps,
    _one_way,
    _stray,
    rows_by_place,
    whole_gaps,
)

RARELY = 0.15  # an amount that somebody sets changes in this share of the periods at most
UNDONE = 0.25  # share of the steps that the next period may take back: accidents come and go
CODES = 6  # values that may be numbers for kinds of something: 0 none, 1 primary, 2 secondary
FEWEST_PERIODS, MOST_PERIODS, FEWEST_UNITS, FEWEST_ROWS = 3, 200, 5, 40
CHANGE_IT = 3  # units that have to change an amount before anybody asks unprompted what it does
BATCH = 2e6  # numbers held in memory at once
# Words for what somebody sets, such as a tax. Also as the end of a longer one: beertax, minwage
HOW_MUCH = re.compile(r".*(?:tax|wage|price|dose|dosage|limit|tariff|subsidy|benefit|premium|quota)|"
                      r"fee|toll|duty|fine|pay|rent|grant|bonus|cap|copay|deductible|"
                      r"mg|ml|kg|mph|kmh|eur|euro|usd|dollar|ct|cent")
COMPUTED = 0.9999  # correlation at one date from which on a column is a function of the amount
ALONE_NO = "nobody is left who kept the old amount while others changed it"
KINDS_ONLY = "its values look like numbers for kinds of something"


# ---------------------------------------------------------------------------------------
# which columns are amounts
# ---------------------------------------------------------------------------------------


class Grid:
    """The rows of a table as cells of units and periods, sorted once for many columns."""

    def __init__(self, ids: np.ndarray, when: np.ndarray):
        use = np.flatnonzero((ids >= 0) & np.isfinite(when))
        self.periods, period = np.unique(when[use], return_inverse=True)
        order = np.lexsort((period, ids[use]))
        self.rows, self.unit, self.period = use[order], ids[use][order], period[order]

    def cells(self, x: np.ndarray, rows: slice = slice(None)) -> tuple[np.ndarray, ...]:
        """(unit, period, lowest value, highest value, number of rows) of every cell."""
        value = x[self.rows[rows]]
        known = np.isfinite(value)
        unit, period, value = self.unit[rows][known], self.period[rows][known], value[known]
        if not value.size:
            return (np.zeros(0, dtype=int),) * 5
        new = np.r_[True, (unit[1:] != unit[:-1]) | (period[1:] != period[:-1])]
        at = np.flatnonzero(new)
        return (unit[at], period[at], np.minimum.reduceat(value, at),
                np.maximum.reduceat(value, at), np.diff(np.r_[at, value.size]))

    def table(self, x: np.ndarray) -> np.ndarray | None:
        """[unit, period]. None if the rows of a cell differ, or nothing is known."""
        who, when, low, high, _ = self.cells(x)
        if not who.size or (high - low > 1e-9 * np.abs(high).max()).any():
            return None
        out = np.full((int(self.unit[-1]) + 1, self.periods.size), np.nan)
        out[who, when] = low
        return out


def is_code(x: np.ndarray, most: float = CODES) -> bool:
    """May the values be numbers for kinds of something: 0, 1, 2 or 1, 2, 3? A drinking age of 18,
    19 or 21 is no such number, and neither are more than ``most`` of them."""
    levels = np.unique(x[np.isfinite(x)])
    return levels.size <= most and np.array_equal(
        levels, np.arange(levels.size) + float(levels[:1].sum() == 1))


def only_kinds(name: str, x: np.ndarray) -> bool:
    """Do the numbers only tell kinds apart, so that one more of it is no more of anything? 1 to 8
    for what was hurt, or 0 and 1 for no and yes, also with a -1 for no answer. A name that says how
    many or how much, such as lessons or tax, settles it for all but the latter."""
    x, words = x[np.isfinite(x) & (x != -1)], parse.name_words(name)
    levels = np.unique(x).size
    return parse.is_code(name, x) or set(x.tolist()) <= {0.0, 1.0} or is_code(x, levels) and not (
        parse._amounts(words) or any(HOW_MUCH.fullmatch(w) for w in words))


def stepping(x: np.ndarray, grid: Grid, unit: str, *, named: bool = False, panel: bool = True
             ) -> tuple[bool | None, str | None]:
    """Do the units of ``grid`` change the amount ``x`` in steps, some of them while others do not?

    (True, None), (False, why not), or (None, why) if it is not the unit that sets the amount: its
    rows of one period differ. An amount that somebody sets stays the same for most of the time.
    ``named``: somebody says that it is one, however often it changes. Without ``panel`` the rows
    are people or events, and most of them have to share their unit and period with others.
    """
    if not FEWEST_PERIODS <= grid.periods.size <= MOST_PERIODS:
        return False, f"there are {grid.periods.size} periods ({FEWEST_PERIODS} to {MOST_PERIODS} "\
                      "can be compared)"
    for part in (slice(4000), slice(None)):  # the first rows mostly settle it
        who, when, low, high, n = grid.cells(x, part)
        if not who.size:
            continue
        slack = 1e-9 * max(np.abs(low).max(), np.abs(high).max())
        if np.mean(high - low <= slack) < 0.98 or not panel and n[n > 1].sum() < 0.5 * n.sum():
            return None, f"it differs between the rows of one {unit} and period"
    if n.sum() < FEWEST_ROWS:
        return False, f"only {n.sum()} rows have a value (need {FEWEST_ROWS})"
    units = np.unique(who).size
    if units < FEWEST_UNITS:
        return False, f"only {units} units ({unit}) set it (need {FEWEST_UNITS})"
    again, step = who[1:] == who[:-1], np.diff(low)
    moved = again & (np.abs(step) > slack)
    if not moved.any():
        return False, f"it never changes within a unit ({unit})"
    if not named:
        turn = np.unique(who[1:][moved]).size
        if turn < CHANGE_IT:
            return False, f"only {turn} units ({unit}) ever change it (need {CHANGE_IT})"
        if np.unique(low).size < 3:
            return False, "it has two values only: that is a yes or no"
        if is_code(low):
            return False, KINDS_ONLY
        often = moved.sum() / again.sum()
        if often > RARELY:
            return False, (f"it changes in {often:.0%} of the periods, and an amount that somebody "
                           f"sets in at most {RARELY:.0%}")
        undone = moved[1:] & moved[:-1] & (step[1:] * step[:-1] < 0)
        if undone.sum() > UNDONE * moved.sum():
            return False, "most of its changes are taken back in the next period"
    first = np.full(who.max() + 1, grid.periods.size)
    np.minimum.at(first, who[1:][moved], when[1:][moved])
    kept = when[when < first[who]]  # periods in which somebody had not changed it yet
    if not kept.size or kept.max() < first.min():
        return False, (f"all units ({unit}) change it in the same period, so nobody is left who "
                       "kept the old amount")
    return True, None


def by_shares(x: np.ndarray, grid: Grid) -> bool:
    """Do units that have more of it take larger steps? Prices go up by 5%, and a tax by one point,
    wherever it was before."""
    who, _, level, *_ = grid.cells(x)
    step, around = np.diff(level), level[1:] + level[:-1]
    moved = (who[1:] == who[:-1]) & (np.abs(step) > 1e-9 * np.abs(level).max())

    def goes_with_the_level(size: np.ndarray) -> float:
        size, at = np.round(np.abs(size[moved]), 12), around[moved]
        return abs(spearmanr(size, at).statistic) if np.ptp(size) and np.ptp(at) else 0.0

    return bool(moved.any() and goes_with_the_level(step / around) < goes_with_the_level(step))


def follows_from(y: np.ndarray, x: np.ndarray, when: np.ndarray) -> bool:
    """Is ``y`` at every date a function of the amount ``x``: a real wage, a price with tax, the
    logarithm of one, or the rank of a state? They lie on a straight line then, which may be another
    one at every date, but for what is lost by rounding, or they are in the same order."""
    ok = np.isfinite(y) & np.isfinite(x) & np.isfinite(when)
    y, x, at = y[ok], x[ok], np.unique(when[ok], return_inverse=True)[1]
    n = np.bincount(at)
    if y.size < 2 * n.size + FEW:
        return False

    def within(q: np.ndarray) -> np.ndarray:
        return q - (np.bincount(at, q) / n)[at]

    def in_line(v: np.ndarray, u: np.ndarray, lost: float = 0.0) -> bool:
        total, own, both = v @ v, np.bincount(at, u**2), np.bincount(at, u * v)
        moves = own > 1e-12 * max(own.max(), 1e-300)
        left = total - (both[moves] ** 2 / own[moves]).sum()
        return bool(total > 0 and left <= (1 - COMPUTED**2) * total + lost)

    v, u, step = within(y), within(x), _step(y)
    fine = step < 0.2 * np.sqrt(v @ v / v.size)  # coarser numbers lie on any line
    lost = 1.5 * v.size * step**2 / 12 if fine else 0.0
    return in_line(v, u, lost) or x.min() > 0 and in_line(v, within(np.log(x)), lost) or (
        (v @ u) ** 2 > 0.25 * (v @ v) * (u @ u)
        and in_line(*(within(pd.Series(q).groupby(at).rank().to_numpy()) for q in (y, x))))


def repeats(y: np.ndarray, x: np.ndarray, when: np.ndarray, grid: Grid, unit: str) -> str | None:
    """What the column ``y`` says again about the amount ``x``, with {} for its name, or None.

    A real wage, the amount a period earlier or later, its change, or how far it is from where it
    began: all of these move because the amount does.
    """
    if follows_from(y, x, when):
        return "follows from {}, date by date"
    Y, X = grid.table(y), grid.table(x)
    if Y is None or X is None:
        return None
    rounded = 1.1 * _step(Y[np.isfinite(Y)])

    def same(a: np.ndarray, b: np.ndarray, moved: np.ndarray) -> bool:
        """Is ``a`` the same as ``b``, but for rounding, also where the amount has ``moved``?"""
        both = np.isfinite(a) & np.isfinite(b) & np.isfinite(moved)
        shows = both & (np.abs(moved) > 1e-9 * np.nanmax(np.abs(X)))
        if shows.sum() < CHANGE_IT or both.sum() < 0.5 * np.isfinite(Y).sum():
            return False
        fine = rounded < 0.2 * np.median(np.abs(moved[shows]))
        near = max(1e-6 * np.abs(b[both]).max(), rounded if fine else 0.0)
        return bool(np.abs(a - b)[both].max() <= near)

    for k in (k for k in LAGS if k < X.shape[1]):
        far, periods = X[:, k:] - X[:, :-k], f"{k} period{'s' if k > 1 else ''}"
        if same(Y[:, k:], X[:, :-k], far):
            return f"{{}}, {periods} earlier"
        if same(Y[:, :-k], X[:, k:], far):
            return f"{{}}, {periods} later"
    step, first = np.diff(X, axis=1), (np.isfinite(X) & np.isfinite(Y)).argmax(axis=1)[:, None]
    if same(Y[:, 1:], step, step):
        return "the change in {}"
    with np.errstate(all="ignore"):
        for part in (step / X[:, :-1], np.diff(np.log(X), axis=1)):
            if any(same(Y[:, 1:], q * part, q * part) for q in (1.0, 100.0)):
                return "the relative change in {}"
    began, went = (q - np.take_along_axis(q, first, axis=1) for q in (Y, X))
    return f"{{}}, but for what every {unit} began with" if same(began, went, went) else None


def unit_of(table, time: np.ndarray, x: np.ndarray, *, named: bool = False,
            grids: dict | None = None) -> tuple[str | None, str | None]:
    """(the column of units that set the amount ``x`` or None, why nothing can be asked or None).

    Where all counties of a state share one wage, the state sets it: of all columns whose units
    have one value per period, the one with the fewest units counts.
    """
    grids, why = {} if grids is None else grids, None
    size = {k: np.unique(ids[ids >= 0]).size for k, ids in table.units.items()
            if k in table.grouping()}
    for name in sorted(size, key=size.get):
        if name not in grids:
            grids[name] = Grid(table.units[name], time)
        fits, reason = stepping(x, grids[name], name, named=named, panel=table.panel is not None)
        if fits is not None:
            return name, reason
        why = reason
    return None, why or "no column says which unit a row belongs to"


# ---------------------------------------------------------------------------------------
# what an amount does
# ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Part:
    """The effect per unit of the amount, seen from a part of the data."""

    estimate: float = float("nan")
    se: float = float("nan")
    n: int = 0  # units behind it


@dataclass(frozen=True)
class DoseEffect:
    """What an outcome does for every 1 by which the amount rises."""

    estimate: float
    se: float  # how far chance alone moves it when the steps are handed to other units
    ci: tuple[float, float]
    p_value: float
    drift: float  # what the drift before the first step, had it gone on, would add to the estimate
    pretrend_p: float
    n_treated: int  # units that changed the amount
    n_control: int  # units that kept theirs
    n_periods: int
    level: float = float("nan")  # where the outcome of those that changed it would have been
    more: Part = Part()  # among units that changed it: how much more do larger steps do, per unit?
    up: Part = Part()  # from units above their first amount
    down: Part = Part()  # from units below it
    remains: Part = Part()  # per unit of a change that was taken back: what is still there
    path: dict[str, np.ndarray] = field(default_factory=dict)  # event_time, gap (per unit), n
    steps: dict[str, np.ndarray] = field(default_factory=dict)  # one entry per unit that changed
    stayed: np.ndarray = field(default_factory=lambda: np.zeros(0))  # changes of the others
    trajectories: dict[str, np.ndarray] = field(default_factory=dict)
    placebo: np.ndarray = field(default_factory=lambda: np.zeros(0))
    reason: str | None = None
    without: dict[Hashable, float] = field(default_factory=dict)  # the estimate without one unit
    smallest_p: float = float("nan")  # the lowest there can be, if all ways were gone through


def unanswerable(reason: str) -> DoseEffect:
    nan = float("nan")
    return DoseEffect(nan, nan, (nan, nan), nan, nan, nan, 0, 0, 0, reason=reason)


def paths(amount: np.ndarray) -> np.ndarray:
    """The amount minus the first one of the same unit [unit, period]. Where it is not known, it is
    what it was before."""
    known = np.isfinite(amount)
    at = np.maximum.accumulate(np.where(known, np.arange(amount.shape[1]), -1), axis=1)
    filled = np.where(at >= 0, np.take_along_axis(amount, np.maximum(at, 0), axis=1), np.nan)
    first = np.take_along_axis(amount, known.argmax(axis=1)[:, None], axis=1)
    a = np.where(np.isfinite(filled), filled - first, 0.0)
    return np.where(np.abs(a) > 1e-9 * np.nanmax(np.abs(amount), initial=1e-300), a, 0.0)


def _kept(seen: np.ndarray, live: np.ndarray, on: np.ndarray, places) -> np.ndarray:
    """The share of the units that had kept their amount, for every cell; per place if there are
    any. Vectorised over leading dimensions."""
    out = np.zeros(np.broadcast_shapes(seen.shape, on.shape))
    for i in [slice(None)] if places is None else places:
        n0 = (seen & ~on)[..., i, :].sum(axis=-2, keepdims=True)
        n1 = live[..., i, :].sum(axis=-2, keepdims=True)
        out[..., i, :] = n0 / np.maximum(n0 + n1, 1)
    return out


def _per_unit(gap, a, w) -> np.ndarray:
    """The estimate over the cells with a weight."""
    with np.errstate(invalid="ignore", divide="ignore"):
        return (w * np.sign(a) * gap).sum(axis=(-2, -1)) / (w * np.abs(a)).sum(axis=(-2, -1))


def _by_unit(gap, a, w) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(size of the change, what the outcome did in its direction, weight) per unit; the sign of
    the size says where the amount went."""
    n = w.sum(axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        size = np.where(n > 0, (w * a).sum(axis=-1) / n, 0.0)
        change = np.where(n > 0, (w * gap).sum(axis=-1) / n, 0.0)
    return size, np.sign(size) * change, n


def _slope(size, change, n) -> np.ndarray:
    """How much more the outcome did where the step was larger, per unit of the amount."""
    size, use = np.abs(size), n * (size != 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = (use * size).sum(axis=-1, keepdims=True) / use.sum(axis=-1, keepdims=True)
        x = size - mean
        sxx = (use * x**2).sum(axis=-1)
        enough = sxx > 1e-4 * mean[..., 0] ** 2 * use.sum(axis=-1)
        return np.where(enough, (use * x * change).sum(axis=-1) / sxx, np.nan)


def dose_effect(
    unit, time, amount, outcome, rng: np.random.Generator, *, permutations: int = 299, place=None,
) -> DoseEffect:
    """Effect of an amount that units of a panel change in steps, per unit of the amount.

    With ``place``, a coarser group such as the state of every county, units are compared with
    others of the same place only, and paths change hands only there.

    The paths are handed to other units ``permutations`` times, and up to ten times as often
    where a p-value is small enough to matter.
    """
    d = pd.DataFrame({"u": np.asarray(unit), "t": np.asarray(time, dtype=float),
                      "d": np.asarray(amount, dtype=float), "y": np.asarray(outcome, dtype=float),
                      "g": 0 if place is None else np.asarray(place)})
    d = d.dropna()
    if d.empty:
        return unanswerable("no complete rows")
    if follows_from(*(d[k].to_numpy() for k in "ydt")):
        return unanswerable("the outcome is computed from the amount itself")
    Yt, Dt = (d.pivot_table(index="u", columns="t", values=v, aggfunc="mean") for v in "yd")
    Y, A, periods = Yt.to_numpy(), paths(Dt.to_numpy()), Yt.columns.to_numpy(dtype=float)
    seen, names = np.isfinite(Y), Yt.index.to_numpy()
    where = np.unique(d.groupby("u")["g"].first().loc[Yt.index], return_inverse=True)[1].ravel()
    if not A.any():
        return unanswerable("the amount never changes within a unit")

    # only what happened while somebody had kept the old amount can be judged
    index = np.arange(periods.size)
    begin = np.where(A.any(axis=1), (A != 0).argmax(axis=1), periods.size)
    on, usable = index >= begin[:, None], np.zeros(Y.shape, dtype=bool)
    for i in rows_by_place(where):
        usable[i] = (seen & ~on)[i].any(axis=0)
    seen = seen & (usable | ~on)
    changed = np.any(seen & on, axis=1)
    begin[~changed] = periods.size
    A[~changed] = 0.0
    early = pd.Series(begin).groupby(where).transform("min").to_numpy()
    use = np.any(seen & (index >= early[:, None]), axis=1) & (early < periods.size)
    if use.any():  # where all have changed it, or nobody has, there is nobody to compare with
        mixed = pd.Series(begin[use]).groupby(where[use]).nunique()
        use &= np.isin(where, mixed.index[mixed > 1])
    if not use.any():
        return unanswerable(ALONE_NO)
    there = seen[use].any(axis=0)
    Y, A, seen, periods = Y[use][:, there], A[use][:, there], seen[use][:, there], periods[there]
    begin = np.searchsorted(np.flatnonzero(there), begin[use])
    names, where = names[use], np.unique(where[use], return_inverse=True)[1].ravel()
    places = None if where.max() == 0 else rows_by_place(where)
    index = np.arange(periods.size, dtype=float)
    changed = begin < periods.size
    n1, n0 = int(changed.sum()), int((~changed).sum())
    if n1 + n0 < 5 or (n0 < 2 and np.unique(begin[changed]).size < 2):
        return unanswerable("too few units to compare")
    begin = np.where(changed, begin, np.inf)

    def compare(Y, begin, A, seen):
        """Effect per unit, gaps, which cells are before a step, the weights of those after it, and
        all of those; over leading dimensions."""
        gap, on = _gaps(Y, seen, begin, index, places)
        ok = np.isfinite(gap)
        live = ok & on & (A != 0)
        w = np.where(live, _kept(seen, live, on, places), 0.0)
        gap = np.where(ok, gap, 0.0)
        return _per_unit(gap, A, w), gap, ok & ~on, w, ok & on

    def undone(after, A, begin, seen):
        """The weights of the cells after a step in which the amount is back where it was."""
        back = after & (A == 0)
        return np.where(back, _kept(seen, back, index >= begin[..., None], places), 0.0)

    def restless(b, gap, before, w, A, begin):
        """How far chance alone moves the change of these units (see ``did._stray``)."""
        return _stray(np.where(w > 0, gap - b[..., None, None] * A, gap), before, w > 0,
                      np.isfinite(begin))

    def drifting(gap, before, w, A, begin, sign, seen):
        """Slope of the gap before the first step in the direction of the step, and what it would
        add to the estimate if it went on (see ``did.adoption_effect``)."""
        k = index - np.where(np.isfinite(begin), begin, 0.0)[..., None]
        s = sign[..., None]
        x = _gaps(np.where(s != 0, s * k, 0.0) if n0 else index * k * s, seen, begin, index,
                  places)[0]
        x = np.where(np.isfinite(x), x, 0.0)
        pre = before & (s != 0)
        with np.errstate(invalid="ignore", divide="ignore"):
            sxx = (x**2 * pre).sum(axis=(-2, -1))
            slope = np.where(sxx > 1e-9, (x * gap * pre).sum(axis=(-2, -1)) / sxx, np.nan)
            return slope, slope * _per_unit(x, A, w)

    beta, gap, before, w, after = compare(Y, begin, A, seen)
    beta = float(beta)
    if not np.isfinite(beta):
        return unanswerable(ALONE_NO)
    if before.sum() > sum(Y.shape) and np.abs(gap[before]).max() <= 1e-8 * np.abs(Y[seen]).max():
        return unanswerable("where the amount stays the outcome never changes by itself, or by the "
                            "same amount everywhere: nothing to compare with")
    size, change, n = _by_unit(gap, A, w)
    sign = np.sign(size)
    stray = float(restless(np.float64(beta), gap, before, w, A, begin))
    slope, added = map(float, drifting(gap, before, w, A, begin, sign, seen))

    final = periods.size - 1 - (w[:, ::-1] > 0).argmax(axis=1)  # the last cell that counts

    # The effect that is taken out for the interval: as large per unit as it was that long after
    since = index - np.where(changed, begin, 0.0)[:, None]
    last = A[np.arange(len(A))[:, None], np.maximum.accumulate(
        np.where(A != 0, index.astype(int), 0), axis=1)]  # what was taken back, where it was
    effect, back_w = np.zeros(Y.shape), undone(after, A, begin, seen)
    rest = np.any(back_w > 0, axis=1)
    for cells, amounts in ((w, A), (back_w, last)):
        for e in np.unique(since[cells > 0]):
            m = np.where(since == e, cells, 0.0)
            effect = np.where(m > 0, _per_unit(gap, amounts, m) * amounts, effect)

    # Hand the whole paths to other units that were there at the right time
    own = np.flatnonzero(changed)
    enter, leave = seen.argmax(axis=1), periods.size - 1 - seen[:, ::-1].argmax(axis=1)
    first = np.where(changed, begin, periods.size).astype(int)
    could = _could_have(own, seen, where, first, np.full(first.size, periods.size), leave)
    kind = np.unique(np.column_stack((where, enter, leave, np.round(A, 12)))[own], axis=0,
                     return_inverse=True)[1].ravel()
    most = int(np.clip(CELLS / Y.size, permutations, MORE * permutations))
    ways = _every_way(could, own, kind, most)
    if ways is not None:
        ways = rng.permutation(ways)
    begins, enters, leaves, signs = (  # the last entry stands for a unit without a path
        np.append(x, none) for x, none in (
            (begin, np.inf), (enter, 0), (leave, periods.size), (sign, 0.0)))
    amounts, taken = (np.vstack([x, np.zeros(periods.size)]) for x in (A, last))

    def parts(given: np.ndarray):
        """First step, amounts, rows in use, direction, and what was last taken back, of every unit
        for the lines of ``given``, some at a time."""
        for g in np.array_split(given, max(1, int(np.ceil(given.size * periods.size / BATCH)))):
            f, used = begins[g], seen & (index <= leaves[g][..., None])
            short = used & (index >= enters[g][..., None])
            yield f, amounts[g], np.where(
                np.any(short & (index < f[..., None]), axis=-1)[..., None], short, used), \
                signs[g], taken[g]

    def as_restless(others: np.ndarray) -> np.ndarray:
        """What turns the changes of other units into those of units as restless as ours."""
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where((others > 0) & (stray > 0), stray / others, 1.0)

    def changes(given: np.ndarray) -> np.ndarray:
        """What the amount seems to do for each way to hand out its paths."""
        out = []
        for f, a, used, *_ in parts(given):
            b, gaps, pre, cells, _ = compare(Y, f, a, used)
            out.append(b * as_restless(restless(b, gaps, pre, cells, a, f)))
        b = np.concatenate(out)
        return b[np.isfinite(b)]

    def chance(given: np.ndarray) -> np.ndarray:
        """The same without the effect [what, way]: the estimate, what is left in it of an effect
        of 1 per unit, the drift before, how much more larger steps do, steps up and down, and what
        is left of a step that was taken back."""
        out = []
        for f, a, used, s, before_that in parts(given):
            b, gaps, pre, cells, post = compare(Y - effect, f, a, used)
            share = compare(A, f, a, used)[0]
            up, down = (_per_unit(gaps, a, np.where(q * a > 0, cells, 0.0)) for q in (1, -1))
            left = _per_unit(gaps, before_that, undone(post, a, f, used)) if rest.any() else (
                np.full(b.shape, np.nan))
            out.append(np.stack([b, share, drifting(gaps, pre, cells, a, f, s, used)[0],
                                 _slope(*_by_unit(gaps, a, cells)), up, down, left]) * as_restless(
                restless(b, gaps, pre, cells, a, f)))
        return np.concatenate(out, axis=1)

    def rank(others: np.ndarray, own: float) -> float:
        """The share of ``others`` as far from zero as ``own``, which is one of them."""
        others = others[np.isfinite(others)]
        return (1 + int((np.abs(others) >= abs(own) * (1 - 1e-9)).sum())) / (others.size + 1)

    def p_value(placebo: np.ndarray) -> float:
        scale = float(np.mean(placebo**2))
        if ways is not None or not scale > 0:
            return rank(placebo, beta)
        return max(tail_p_value(placebo**2 / scale, beta**2 / scale),
                   min(_one_way(could, kind, where[own]), 1 / most))

    given = ways[:permutations] if ways is not None else _exchanged(could, own, permutations, rng)
    placebo = changes(given) if len(given) else np.zeros(0)
    if placebo.size < 4:
        return unanswerable("too few units that could have made the same steps")
    noise = chance(given)
    p, slopes = p_value(placebo), noise[2]
    pre_p = rank(slopes, slope) if np.isfinite(slope) and np.isfinite(slopes).sum() >= 9 else (
        float("nan"))
    left = most - permutations if ways is None else len(ways) - permutations
    close, drifts = (left > 0 and x < MATTERS for x in (p, pre_p))
    if close or drifts:
        given = ways[permutations:] if ways is not None else _exchanged(could, own, left, rng)
    if close:
        placebo = np.r_[placebo, changes(given)]
        p = p_value(placebo)
    if drifts:
        pre_p = rank(np.r_[slopes, chance(given)[2]], slope)
    smallest = 1 / (placebo.size + 1) if ways is not None and (left <= 0 or close) else (
        float("nan"))
    low, high = _not_rejected(noise[0], noise[1])

    def spread(x: np.ndarray) -> float:
        x = x[np.isfinite(x)]
        return float(np.sqrt(np.mean(x**2))) if x.size >= 9 else float("nan")

    def part(estimate, chances, n) -> Part:
        return Part(float(estimate), spread(chances), int(n)) if np.isfinite(estimate) else Part()

    return DoseEffect(
        estimate=beta, se=spread(noise[0]), ci=(beta + low, beta + high), p_value=float(p),
        drift=added, pretrend_p=pre_p, n_treated=n1, n_control=n0, n_periods=int(periods.size),
        level=float((w * np.where(w > 0, Y - gap, 0.0)).sum() / w.sum()),
        more=part(_slope(size, change, n), noise[3], n1),
        up=part(_per_unit(gap, A, np.where(A > 0, w, 0.0)), noise[4], (sign > 0).sum()),
        down=part(_per_unit(gap, A, np.where(A < 0, w, 0.0)), noise[5], (sign < 0).sum()),
        remains=part(_per_unit(gap, last, back_w), noise[6], rest.sum()),
        path=_course(whole_gaps(Y, seen, begin, index, places), A, w, size, n, since, changed),
        steps={"unit": names[changed], "size": size[changed], "change": (sign * change)[changed],
               "weight": n[changed], "first": periods[begin[changed].astype(int)],
               "by": A[changed, begin[changed].astype(int)], "last": A[changed, final[changed]]},
        stayed=_without_a_step(gap, seen, changed, begin, index),
        trajectories={"time": periods, "treated_units": names[changed],
                      "adoption": np.sort(periods[begin[changed].astype(int)])},
        placebo=placebo, smallest_p=smallest,
        without=_left_out(compare, Y, begin, A, seen, beta, gap, before, w, where, changed, names),
    )


def _not_rejected(noise: np.ndarray, share: np.ndarray, level: float = 0.05) -> tuple[float, float]:
    """The 95% interval around the estimate: all effects per unit that the test does not reject.

    If the effect were larger by q than estimated, a way to hand out the paths would show
    ``noise - q * share`` where the real one shows ``-q``. It is as far from zero for all q
    between two values, one on each side of 0. An effect is rejected if that holds for fewer than
    one way in twenty, the real one included.
    """
    ok = np.isfinite(noise) & np.isfinite(share)
    noise, share = noise[ok], share[ok]
    allowed = int(np.floor(level * (noise.size + 1) + 1e-9))
    if allowed < 1:
        return float("-inf"), float("inf")
    with np.errstate(invalid="ignore", divide="ignore"):
        ends = np.stack([noise / (1 + share), -noise / (1 - share)])
    far = np.abs(share) >= 1
    high = np.sort(np.where(far, np.inf, ends.max(axis=0)))[::-1]
    low = np.sort(np.where(far, -np.inf, ends.min(axis=0)))
    return float(low[allowed - 1]), float(high[allowed - 1])


def _course(whole, A, w, size, n, since, changed) -> dict[str, np.ndarray]:
    """The gap per unit of the amount, period by period around the first step. Before it, per unit
    of what followed."""
    before = since < 0
    a = np.where(before, size[:, None], A)
    cells = np.where(before, n[:, None], w) * (np.isfinite(whole) & changed[:, None] & (a != 0))
    whole = np.where(cells > 0, whole, 0.0)
    out = []
    for k in np.unique(since[cells > 0]):
        m = np.where(since == k, cells, 0.0)
        units = int((m > 0).sum())
        if units >= max(1, 0.3 * changed.sum()):
            out.append((k, float(_per_unit(whole, a, m)), units))
    k, gap, units = (np.array(x) for x in zip(*out, strict=True)) if out else [np.zeros(0)] * 3
    return {"event_time": k.astype(int), "gap": gap, "n": units}


def _without_a_step(gap, seen, changed, begin, index) -> np.ndarray:
    """What the outcome of the units that kept their amount did at the dates at which others changed
    theirs: every one of them at one date, in turn."""
    dates, out = np.sort(begin[changed]), []
    for j, i in enumerate(np.flatnonzero(~changed)):
        for date in np.roll(dates, -j):
            after = index >= date
            if (seen[i] & after).any() and (seen[i] & ~after).any():
                out.append(gap[i, seen[i] & after].mean() - gap[i, seen[i] & ~after].mean())
                break
    return np.array(out)


def _left_out(compare, Y, begin, A, seen, beta, gap, before, w, where, changed, names) -> dict:
    """What is left without one unit, whether it changed the amount or not? About how much each of
    them adds to the estimate tells which have to be tried in a large panel."""
    asked, kept = (np.zeros((where.max() + 1, Y.shape[1])) for _ in range(2))
    np.add.at(asked, where, w * np.sign(A))
    np.add.at(kept, where, before.astype(float))
    adds = np.sign(beta) * (w * (np.sign(A) * gap - beta * np.abs(A)) - before * gap * (
        asked / np.maximum(kept, 1))[where]).sum(axis=1)
    pick = np.argsort(-adds, kind="stable")
    pick = pick[~changed[pick] | (changed.sum() > 1)][:int(max(ALONE / Y.size, 10))]
    rest = compare(Y, begin, A, seen & (np.arange(len(Y)) != pick[:, None])[..., None])[0]
    return dict(zip(names[pick].tolist(), rest.tolist(), strict=True))
