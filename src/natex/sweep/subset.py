"""Which units changed together? The subset scan of SuDDDS for any column.

Asked one by one, four of sixteen states that rise together have to stand out each on its own, and
the search pays for all sixteen. Together they are obvious. So this asks one question about a
column: is there a date at which some units change in the same direction and the others do not?

For every date c and several widths w each unit gets the change of its average from the w periods
before c to the w periods after it. What the units share at c is the median of these changes and
is taken out. The rest is divided by what is usual for the unit. Of all sets of units the clearest
one is among those that hold the k largest changes (Neill 2012), so it is found by sorting:

    F(c, w) = max over k >= 2 of (sum of the k largest z)^2 / k

The largest z counts as much as the second largest only: a single state with a huge jump is another
question, which ``alone`` adds for columns whose units nobody else asks one by one. A crisis moves
all units more than usual, some up and some down. That is no group, so F is divided by the variance
of z within the set and within the rest where that is larger than usual.

Null distribution: the shocks of this panel (what is left of a period's values once the last ones
are known) in random order, every period as a whole and exactly once. Units that share good and bad
years still do, and shocks fade as fast as they do in the data; the shock that may be the break is
left out. Where nothing carries over from one period to the next this is a permutation test. A
second look lets every unit keep its whole course from a random date on: units that change now and
then, each at its own date, are no group either.

A unit with a large step looks as if every shock stayed with it, and then its step would be
nothing unusual: the largest ones would be the hardest to see. So the first look, which only says
where something may have changed, measures how long shocks stay without the steps of all units
(``_levelled``). A unit that wanders has such steps as well. The p-value therefore leaves out only
those of the units in question, at the date in question, and only where a step describes the unit
better than wandering does.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import NamedTuple

import numpy as np

from natex.sweep.breaks import tail_p_value

CAP = 8.0  # changes, in usual ones, beyond which more hardly counts
FEWEST_UNITS = 6
MOST_UNITS = 400
FEWEST_PERIODS = 10
EDGE = 4  # periods before and after a break, as in every comparison of groups
CLOSEST = 2  # the same where each of them stands for several periods of the table
MOST_PERIODS = 120
MOST_CELLS = 4_000_000  # numbers in memory at once
WIDTHS = (3, 6, 12, 24)
MOST_TOGETHER = 5  # periods put together where units are seen now and then only
HOLES = "the units are seen too rarely, each in other periods"
MARGIN = 4.0  # what one period leaves for the next is rounded up by this / number of periods
# standard errors added to it for a single unit, which stands out by chance if it wanders
UPPER = 1.0
STEP = 4.0  # a step counts as so many numbers (its size, its date) next to a unit that wanders
FIRST_LOOK = 99  # replicas before it is clear that nothing is there
SAME_DATE = 0.1  # p-value of "each unit changed at its own date" up to which it is a group


@dataclass(frozen=True)
class Subset:
    """The clearest group of units that changed together."""

    cutoff: float
    p_value: float
    score: float
    moved: np.ndarray  # ids of the units that changed, the clearest first
    around: tuple[float, float]  # last period before the cutoff, second one after it
    n: int
    reason: str | None = None
    together: int = 1  # periods of the table that were looked at as one


def _nothing(reason: str, n: int = 0) -> Subset:
    nan, none = float("nan"), np.zeros(0, dtype=int)
    return Subset(nan, nan, nan, none, (nan, nan), n, reason)


def _median(v: np.ndarray, axis: int) -> np.ndarray:
    """Median of the finite values, NaN where there are none; the axis is kept."""
    s = np.sort(v, axis=axis)  # NaN come last
    m = np.isfinite(v).sum(axis=axis, keepdims=True)
    low, high = (np.take_along_axis(s, np.clip(i, 0, None), axis) for i in ((m - 1) // 2, m // 2))
    return np.where(m > 0, 0.5 * (low + high), np.nan)


def _mean(v: np.ndarray) -> np.ndarray:
    """Per unit, over the finite values of the last axis; 0 where there are none."""
    n = np.isfinite(v).sum(axis=-1, keepdims=True)
    return np.nansum(v, axis=-1, keepdims=True) / np.maximum(n, 1)


def _over(a: np.ndarray, b: np.ndarray | float) -> np.ndarray:
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(b > 0, a / b, np.nan)


def _cells(value: np.ndarray) -> np.ndarray:
    """Less what all units share in a period, and less the level of each unit.

    Where units come and go that takes least squares first. Else the level of a period would jump
    from that of one unit to that of another, and in a table in which everything rises those who
    join late would have another past than the rest. Then the median of each unit and that of each
    period are taken out twice (Tukey's median polish), so that a few units that change do not count
    as what all share. In whole numbers of a tiny size: equal ones stay equal.
    """
    known = np.isfinite(value)
    tiny = (1e-7 * float(np.std(value[known])) if known.any() else 0.0) or 1.0
    v = np.round(value / tiny)
    if not known.all():
        seen = known.reshape(-1, *value.shape[-2:])[0].astype(float)  # the same in every replica
        often = np.maximum(seen.sum(axis=1, keepdims=True), 1.0)
        both = np.diag(seen.sum(axis=0)) - seen.T @ (seen / often)
        here = np.where(known, v, 0.0)
        level = here.sum(axis=-1, keepdims=True) / often
        course = (here - level * seen).sum(axis=-2) @ np.linalg.pinv(both, hermitian=True)
        course = np.round(course)[..., None, :]
        level = (here - course * seen).sum(axis=-1, keepdims=True) / often
        v = v - course - np.round(level)
    for _ in range(2):
        v = v - _median(v, -1)
        v = v - _median(v, -2)
    return v * tiny


def _shared(own: np.ndarray, n: np.ndarray) -> np.ndarray:
    """Variances from n values each, drawn towards the middle one as far as chance alone explains
    their differences (empirical Bayes, Smyth 2004)."""
    x = np.maximum(n, 2.0) / 2
    known = own > 0
    log = np.log(np.where(known, own, 1.0)) + 1 / (2 * x) + 1 / (12 * x**2)
    units = np.maximum(known.sum(axis=-2, keepdims=True), 2)
    center = np.where(known, log, 0).sum(axis=-2, keepdims=True) / units
    spread = np.where(known, (log - center) ** 2, 0).sum(axis=-2, keepdims=True) / (units - 1)
    chance = np.where(known, 1 / x + 1 / (2 * x**2), 0).sum(axis=-2, keepdims=True) / units
    real = np.maximum(spread - chance, 1e-3)
    prior = 1 / real + 0.5
    typical = np.exp(center - 1 / (2 * prior))
    return (x * np.where(known, own, 0) + prior * typical) / (x * known + prior)


def _step(cells: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """What every unit usually changes from one period to the next, for a weight of one. A single
    jump hardly counts, nor does one that is undone again. But where most changes are tiny, or none,
    and some are large, like those of a share of three rows that is mostly zero, these are usual."""
    with np.errstate(divide="ignore"):
        noise = 1 / weight[..., 1:] + 1 / weight[..., :-1]
    d = np.abs(np.diff(cells, axis=-1)) / np.sqrt(noise)
    middle, third = _median(d, -1), np.sort(np.nan_to_num(d), axis=-1)[..., -3:-2]
    d = np.minimum(d, np.where(middle > 0, np.maximum(4 * middle, third), np.inf))
    n = np.isfinite(d).sum(axis=-1, keepdims=True)
    return np.sqrt(_shared(_mean(d**2), n / 1.5))  # neighbouring changes share one value


def _dates(periods: int, w: int, edge: int = EDGE) -> np.ndarray:
    """Periods that can be the first one after a break, for windows of w periods. The size of a
    break near either end of the table cannot be measured, so nothing is looked for there."""
    edge = max(w, edge)
    return np.arange(edge, periods - edge + 1)


def _changes(value: np.ndarray, weight: np.ndarray, w: int, edge: int = EDGE) -> np.ndarray:
    """Average of the w periods from c on minus that of the w before, per unit and date c, in
    units of its noise for a weight of one. With w = 0 it is all periods from c on and before."""
    def add_up(v: np.ndarray, first: np.ndarray, end: np.ndarray) -> np.ndarray:
        run = np.concatenate([np.zeros((*v.shape[:-1], 1)), np.cumsum(v, axis=-1)], axis=-1)
        return run[..., end] - run[..., first]

    periods = value.shape[-1]
    c = _dates(periods, w, edge)
    few = (w + 1) // 2 or 2
    total = np.where(weight > 0, value, 0.0) * weight
    sides, noise = [], 0.0
    for first, end in ((c, c + w if w else 0 * c + periods), (c - w if w else 0 * c, c)):
        known = add_up(weight, first, end)
        seen = add_up((weight > 0).astype(float), first, end)
        sides.append(np.where(seen >= few, _over(add_up(total, first, end), known), np.nan))
        noise = noise + _over(np.ones(1), known)
    d = sides[0] - sides[1]
    d = np.where(np.isfinite(d).sum(axis=-2, keepdims=True) >= FEWEST_UNITS, d, np.nan)
    d = d - _median(d, -2)
    # a steady drift of its own is usual for a unit; a break touches less than half of the dates
    d = d - _median(d, -1) if w and c.size >= 4 * w + 1 else d
    return d / np.sqrt(noise)


def _widths(periods: int) -> list[int]:
    """Periods on each side of a break; 0 stands for all of them."""
    some = (2, 4) if periods < 12 else WIDTHS
    return [w for w in some if periods - 2 * w + 1 >= max(5, w)] + [0]


def _can_be_dated(count: np.ndarray, edge: int = EDGE) -> bool:
    """Is there a date for every width at which enough units are seen before and after it? Where
    states are surveyed every other year, half of them in even years, a window of three years knows
    nothing about anybody."""
    seen = (count > 0).astype(float)
    return all(np.isfinite(_changes(seen, seen, w, edge)).any() for w in _widths(count.shape[1]))


def _looks(value: np.ndarray, weight: np.ndarray, edge: int,
           typical: list[np.ndarray] | None = None) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Changes in usual changes for every width: (list of arrays, typical size at every date).

    ``value`` and ``weight`` have units and periods as their last two axes, and so have the
    results, with dates in the place of periods. ``typical`` is measured when it is not given.
    """
    value = _cells(value)
    step = _step(value, weight)
    out, sizes = [], []
    for i, w in enumerate(_widths(value.shape[-1])):
        d = _changes(value, weight, w, edge) / step
        if typical is None:
            known = np.isfinite(d)
            squares = (np.where(known, d, 0.0) ** 2).sum(axis=(0, 1))
            size = np.sqrt(squares / np.maximum(known.sum(axis=(0, 1)), 1))
        else:
            size = typical[i]
        d = _over(d, size)
        if w:  # a unit that changes more than others all the time; looks that do not overlap
            looks = np.isfinite(d).sum(axis=-1, keepdims=True) / (2 * w)
            own = np.nan_to_num(_median(np.abs(d), -1)) / 0.6745
            d = d / np.sqrt((looks * own**2 + 4) / (looks + 4))
        out.append(np.nan_to_num(d))
        sizes.append(size)
    return out, sizes


def _capped(z: np.ndarray) -> np.ndarray:
    """What is far beyond the usual counts for hardly more, or units that wander would decide. But
    the order stays: were all large changes the same, the first of many dates near a break would
    be as good as its own."""
    beyond = np.maximum(np.abs(z) - CAP, 0.0)
    return np.where(beyond > 0, np.sign(z) * (CAP + np.log1p(beyond) / 10), z)


def _sets(z: np.ndarray) -> np.ndarray:
    """F of the set with the k largest values, for k = 2, 3, ... half of the units and each date."""
    n = z.shape[-2]
    half = n // 2
    k = np.arange(2, half + 1)[:, None]
    order = np.sort(_capped(z), axis=-2)[..., ::-1, :]
    sums, squares = np.cumsum(order, axis=-2), np.cumsum(order**2, axis=-2)
    mine, rest = sums[..., 1:half, :], sums[..., -1:, :] - sums[..., 1:half, :]
    within = (squares[..., -1:, :] - mine**2 / k - rest**2 / (n - k)) / n
    even = mine - order[..., :1, :] + order[..., 1:2, :]  # the largest as large as the second
    return np.clip(even, 0, None) ** 2 / k / np.maximum(within, 1.0)


def _score(z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """F of the clearest set at every date, and its direction."""
    up, down = (_sets(side).max(axis=-2) for side in (z, -z))
    return np.maximum(up, down), np.where(up >= down, 1, -1)


def _best_set(z: np.ndarray, sign: int) -> np.ndarray:
    """The units of the clearest set at one date, the clearest first."""
    k = int(_sets(z[:, None] * sign).argmax()) + 2
    return np.argsort(-z * sign, kind="stable")[:k]


def _several(looks: list[np.ndarray]) -> np.ndarray:
    """The largest F of every width, one row per replica."""
    return np.column_stack([_score(z)[0].max(axis=-1) for z in looks])


def _one(looks: list[np.ndarray]) -> np.ndarray:
    """The largest z^2 of every width, one row per replica."""
    return np.column_stack([(_capped(z) ** 2).max(axis=(-2, -1)) for z in looks])


def _carried_over(y: np.ndarray, both: np.ndarray, upper: float = 0.0) -> np.ndarray:
    """How much of a value is left in the next one, for every unit.

    Units are drawn towards the middle one as far as chance alone explains their differences.
    ``upper``: so many standard errors more. Too little is worse than too much, and it is measured
    too low in short series.
    """
    n = np.maximum(both.sum(axis=1), 1)
    r = np.where(both, y[:, 1:] * y[:, :-1], 0).sum(axis=1) / n
    r = np.clip((r * (n + 1) + 1) / np.maximum(n - 2, 1), 0.0, 1.0)
    middle = float(np.median(r))
    chance = np.maximum(1 - r**2, 0.2) / n
    real = max(float(np.mean((r - middle) ** 2) - np.mean(chance)), 0.0)
    r = middle + (r - middle) * real / (real + chance) + upper * np.sqrt(
        real * chance / (real + chance))
    return np.minimum(r * (1 + MARGIN / (n + 1)), 0.999)[:, None]


def _shocks(value: np.ndarray, upper: float = 0.0, r: np.ndarray | None = None
            ) -> tuple[np.ndarray, np.ndarray]:
    """(what is left of every value once the last one is known, how much of a value is left in the
    next one: ``r``, measured here if it is not given)"""
    y = _cells(value)
    y = y - _mean(y)
    size = np.sqrt(_mean(y**2))
    both = np.isfinite(y[:, 1:]) & np.isfinite(y[:, :-1])
    r = _carried_over(y / np.where(size > 0, size, 1.0), both, upper) if r is None else r
    first = np.sqrt(1 - r**2) * y[:, :1]
    return np.c_[first, np.where(both, y[:, 1:] - r * y[:, :-1], np.nan)], r


def _levelled(value: np.ndarray, who: np.ndarray, dates: np.ndarray) -> np.ndarray:
    """The panel without the clearest step of each of these units at one of the ``dates``, where a
    step describes the unit better than that it wanders (BIC)."""
    y = _cells(value)[who]
    both = np.isfinite(y[:, 1:]) & np.isfinite(y[:, :-1])
    n = np.maximum(both.sum(axis=1), 1)

    def misfit(e: np.ndarray) -> np.ndarray:
        now, last = (np.where(both, v, 0.0) for v in (e[:, 1:], e[:, :-1]))
        r = np.clip(_over((now * last).sum(axis=1), (last**2).sum(axis=1)), 0.0, 1.0)[:, None]
        rest = ((now - np.nan_to_num(r) * last) ** 2).sum(axis=1) / n
        return n * np.log(np.maximum(rest, 1e-300))

    most, place, size = STEP * np.log(n), np.zeros(who.size, dtype=int), np.zeros(who.size)
    flat = misfit(y - _mean(y))
    for c in dates:
        before, after = _mean(y[:, :c]), _mean(y[:, c:])
        gain = flat - misfit(np.c_[y[:, :c] - before, y[:, c:] - after])
        better = gain > most
        most, place = np.where(better, gain, most), np.where(better, c, place)
        size = np.where(better, (after - before)[:, 0], size)
    out = value.copy()
    out[who] -= size[:, None] * (np.arange(y.shape[1]) >= place[:, None])
    return out


def _null_panels(
    shocks: np.ndarray, r: np.ndarray, weight: np.ndarray, rng: np.random.Generator, b: int,
) -> np.ndarray:
    """``b`` panels with the shocks in random order. An average of few rows is a noisy one, so a
    shock takes the size that is usual where it goes to."""
    e = shocks * np.sqrt(weight)
    for i in np.flatnonzero(~np.isfinite(e).all(axis=1)):  # what is missing: another of its shocks
        gone = ~np.isfinite(e[i])
        e[i, gone] = rng.choice(e[i, ~gone], gone.sum()) if (~gone).any() else 0.0
    when = np.argsort(rng.random((b, e.shape[1])), axis=1)
    x = np.moveaxis(e[:, when], 0, 1) / np.sqrt(np.where(weight > 0, weight, 1.0))
    x[..., :1] /= np.sqrt(1 - r**2)
    for k in range(1, x.shape[-1]):
        x[..., k] += r[:, 0] * x[..., k - 1]
    return np.where(weight > 0, x, np.nan)


def _shifted(z: np.ndarray, share: np.ndarray) -> np.ndarray:
    """Every unit's course begins at its own random date; ``share`` is (replicas, units)."""
    dates = z.shape[1]
    first = np.floor(share * dates).astype(int)[:, :, None]
    at = (np.arange(dates)[None, None, :] + first) % dates
    return np.take_along_axis(np.broadcast_to(z, (share.shape[0], *z.shape)), at, axis=2)


def _grid(t: np.ndarray, u: np.ndarray, y: np.ndarray, most: int):
    """(start of every period; number, sum and sum of squares of the rows per unit and period)"""
    periods, k = np.unique(t, return_inverse=True)
    if periods.size > most:  # periods that follow each other are put together
        rank = np.cumsum(np.bincount(k)) - 1
        part = np.unique(rank * most // t.size, return_inverse=True)[1]
        if part[-1] + 1 < FEWEST_PERIODS:  # a few of them have most of the rows
            part = np.arange(periods.size) * most // periods.size
        k = part[k]
    start = np.full(k.max() + 1, np.inf)
    np.minimum.at(start, k, t)
    shape = int(u.max()) + 1, start.size
    cell, size = u * start.size + k, shape[0] * shape[1]
    return start, *(np.bincount(cell, v, size).reshape(shape) for v in (0 * y + 1, y, y**2))


def _precision(count: np.ndarray, total: np.ndarray, squares: np.ndarray) -> np.ndarray:
    """Weight of every average: 1 / (variance from one period to the next + variance of the rows /
    their number), in units of the variance of the rows. Equal weights where rows do not vary
    within periods, or where there is one row per period."""
    free = np.maximum(count - 1, 0).sum(axis=1, keepdims=True)
    inside = np.maximum(squares - _over(total**2, count), 0)
    rows = _over(np.nansum(inside, axis=1, keepdims=True), free)
    known = (rows > 1e-9 * np.nanmax(squares)) & (free >= 10)
    if known.sum() < FEWEST_UNITS:
        return (count > 0).astype(float)
    shocks = _shocks(_over(total, count))[0]
    extra = _over(shocks**2, rows) - _over(np.ones(1), count)
    between = max(float(np.nanmedian(np.where(known, _mean(extra), np.nan))), 0.0)
    return np.where(count > 0, 1 / (between + _over(np.ones(1), count)), 0.0)


def _p_value(null: np.ndarray, top: np.ndarray) -> tuple[float, int, int]:
    """(p-value, the clearest width, replicas that are as clear) over several widths. A wide
    window has fewer dates to choose from, so every width is measured by its usual top. NaN if a
    width mostly has none: then too few units are seen before and after one and the same date."""
    level = np.median(null, axis=0)
    if not (level > 0).all():
        return float("nan"), 0, 0
    joint, mine = (null / level).max(axis=1), float((top / level).max())
    best = int((top / level).argmax())
    return tail_p_value(joint * level[best], mine * level[best]), best, int((joint >= mine).sum())


def _by_chance(
    value: np.ndarray, weight: np.ndarray, shocks: np.ndarray, r: np.ndarray, tops: Callable,
    rng: np.random.Generator, replicas: int, edge: int,
) -> tuple[float, int, list[np.ndarray], np.ndarray]:
    """(p-value of the largest of ``tops``, its width, the changes per width, the usual tops)"""
    null, typical, looks, result = None, None, [], (1.0, 0, 0)
    batch = int(np.clip(MOST_CELLS // value.size, 20, 200))
    while null is None or null.shape[0] < replicas:
        b = FIRST_LOOK if null is None else min(replicas - null.shape[0], batch)
        made, typical = _looks(_null_panels(shocks, r, weight, rng, b), weight, edge, typical)
        if null is None:
            looks = _looks(value, weight, edge, typical)[0]
        null = tops(made) if null is None else np.r_[null, tops(made)]
        result = _p_value(null, tops([z[None] for z in looks])[0])
        if result[2] > 10:
            break
    return result[0], result[1], looks, np.median(null, axis=0)


class _Panel(NamedTuple):
    """Rows per unit and period, with so many periods of the table put together."""

    start: np.ndarray  # of every period
    use: np.ndarray  # the units that are seen often enough
    count: np.ndarray
    total: np.ndarray
    squares: np.ndarray
    edge: int
    together: int


def _usually_seen(known: np.ndarray) -> float:
    """In what share of its periods the middle unit is seen, from its first one to its last: what
    joins late is no gap."""
    known = known[known.any(axis=1)]
    if not len(known):
        return 0.0
    last = known.shape[1] - known[:, ::-1].argmax(axis=1)
    return float(np.median(known.sum(axis=1) / (last - known.argmax(axis=1))))


def _panels(t: np.ndarray, u: np.ndarray, y: np.ndarray, most: int) -> tuple[list[_Panel], str]:
    """The panel as the table has it and, where most units are seen now and then only, the one in
    which most of them are seen in most periods; and what is missing if there is neither."""
    out, periods = [], 0
    for together in range(1, MOST_TOGETHER + 1):
        start, *cells = _grid(t, u, y, most)
        if start.size < FEWEST_PERIODS:
            return out, (f"only {start.size} periods (need {FEWEST_PERIODS})" if together == 1
                         else HOLES)
        often = (cells[0] > 0).sum(axis=1)
        use = np.flatnonzero(often >= max(6, 0.3 * start.size))
        use = np.sort(use[np.argsort(-often[use], kind="stable")][:MOST_UNITS])
        if use.size < FEWEST_UNITS:
            return out, f"only {use.size} units seen often enough (need {FEWEST_UNITS})"
        count, total, squares = (c[use] for c in cells)
        edge = max(CLOSEST, -(-EDGE // together))
        # Most are seen in three of four periods, and in every third of the table in more than three
        # of five: a survey may begin to take turns in the end only
        full = _usually_seen(count > 0) > 0.75 and all(
            _usually_seen(part > 0) > 0.6 for part in np.array_split(count, 3, axis=1))
        if (full or together == 1) and _can_be_dated(count, edge):
            out.append(_Panel(start, use, count, total, squares, edge, together))
            if full:
                break
        periods = periods or start.size  # as the table has them
        most = periods // (together + 1)
    return out, HOLES


def subset_break(
    t: np.ndarray, y: np.ndarray, ids: np.ndarray, rng: np.random.Generator, *,
    replicas: int = 499, alone: bool = False,
) -> Subset:
    """Look for a date at which some units change together, and the others do not.

    ``ids`` numbers the units (-1: unknown). ``alone``: it may also be a single unit.
    """
    t, y = np.asarray(t, dtype=float), np.asarray(y, dtype=float)
    ok = np.isfinite(t) & np.isfinite(y) & (ids >= 0)
    n = int(ok.sum())
    if n < 60:
        return _nothing(f"only {n} complete rows", n)
    units, u = np.unique(ids[ok], return_inverse=True)
    per_cell = n / np.unique(u * n + np.unique(t[ok], return_inverse=True)[1]).size
    events = per_cell > 1.5 or np.unique(t[ok]).size > n / 5  # else one row per unit and period
    most = int(np.clip(n / units.size / 5, FEWEST_PERIODS, MOST_PERIODS)) if events else (
        MOST_PERIODS)
    dates, k, rows = np.unique(t[ok], return_inverse=True, return_counts=True)
    wide = most
    if most < min(20, dates.size) and dates.size <= MOST_PERIODS and rows.max() > n / most:
        # One date has more rows than a period should. Where at least half of the units are seen at
        # a usual date, each date is a period. Else few rows are put together as before.
        at_once = np.bincount(np.unique(k * units.size + u) // units.size)
        most = MOST_PERIODS if np.median(at_once) >= units.size / 2 else most
    # In whole numbers sums are exact. Else a unit that never changes would differ from itself in
    # the last digit, and next to changes of that size a real one would look enormous.
    y, spread = y[ok] - y[ok].mean(), y[ok].std()
    y = np.round(y / (1e-7 * spread if spread > 0 else 1.0))
    panels, reason = _panels(t[ok], u, y, most)
    if most > wide:  # units that have rows at the large dates only are seen in long periods
        longer = _panels(t[ok], u, y, wide)[0][-1:]
        if longer and not (panels and np.isin(longer[0].use, panels[-1].use).all()):
            panels += longer
    if not panels:
        return _nothing(reason, n)
    answers = [_ask(p, units, n, rng, replicas, alone) for p in panels]
    known = [a for a in answers if np.isfinite(a.p_value)]
    if not known:
        return answers[0]
    # Both ways of looking at a table with gaps are paid for. Where more units are seen the group is
    # more complete, so that one counts if it is clear, and else the clearer one.
    complete, clearest = known[-1], min(known, key=lambda a: a.p_value)
    best = complete if len(known) * complete.p_value <= 0.01 else clearest
    return replace(best, p_value=min(1.0, len(known) * best.p_value))


def _ask(panel: _Panel, units: np.ndarray, n: int, rng: np.random.Generator, replicas: int,
         alone: bool) -> Subset:
    """The clearest change in one panel."""
    start, use, count, total, squares, edge, together = panel
    value, weight = _over(total, count), _precision(count, total, squares)
    change = np.abs(np.diff(_cells(value), axis=1))
    twice = np.isfinite(change).any(axis=1)  # seen in two periods in a row
    if twice.any() and (change > 0).mean() < 0.5 and (
            np.median(np.nanmax(change[twice], axis=1)) == 0):
        return _nothing("most units never change", n)

    widths, dates, even = _widths(start.size), _dates(start.size, edge, edge), value
    for _ in range(2):  # up, and down again
        even = _levelled(even, np.arange(use.size), dates)

    def clearest(tops: Callable, upper: float = 0.0) -> tuple:
        """(p-value, units, date, score, changes, usual tops) of the clearest set or unit"""
        def place(looks: list[np.ndarray], best: int) -> tuple[np.ndarray, int, float]:
            z = looks[best]
            if tops is _one:
                i, at = np.unravel_index(np.abs(z).argmax(), z.shape)
                who, score = np.array([i]), z[i, at] ** 2
            else:
                score, sign = _score(z)
                at = int(score.argmax())
                who, score = _best_set(z[:, at], sign[at]), score[at]
            return who, int(_dates(start.size, widths[best], edge)[at]), float(score)

        # what may have changed, and what is usual without those shocks
        plain = _shocks(value, upper)[1]
        left, odd = value, []
        for r in (plain, _shocks(even, upper)[1]):
            _, best, looks, _ = _by_chance(
                value, weight, _shocks(value, r=r)[0], r, tops, rng, FIRST_LOOK, edge)
            who, c, _ = place(looks, best)
            odd.append((who, c))
            left = _levelled(left, who, dates[np.abs(dates - c) <= 2])
        # without its step a unit is still no steadier than most of the others are
        r = np.maximum(_shocks(left, upper)[1], np.minimum(plain, np.median(plain)))
        shocks = _shocks(left, r=r)[0]
        for who, c in odd:
            shocks[who, c] = np.nan
        p, best, looks, level = _by_chance(value, weight, shocks, r, tops, rng, replicas, edge)
        return p, *place(looks, best), looks, level

    p, who, c, score, looks, level = clearest(_several)
    if np.isnan(p):
        return _nothing(HOLES, n)
    if p <= 0.05:
        moved = _several([_shifted(z, rng.random((199, use.size))) for z in looks])
        mine = (_several([z[None] for z in looks]) / level).max()
        own_dates = int(((moved / level).max(axis=1) >= mine).sum())
        if own_dates + 1 > 200 * SAME_DATE:
            p = max(p, (1 + own_dates) / 200)
    if alone:
        one = clearest(_one, UPPER)
        if one[0] < p:
            _, who, c, score = one[:4]
        p = min(1.0, 2 * min(one[0], p))
    return Subset(float(start[c]), float(p), float(score), units[use[who]],
                  (float(start[c - 1]), float(start[min(c + 1, start.size - 1)])), n,
                  together=together)
