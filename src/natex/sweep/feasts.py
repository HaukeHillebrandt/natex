"""Feasts that follow the moon: every year they fall on another day, and nobody chose it.

What happens at Christmas may be the winter. But Easter, Ramadan, Diwali and the Chinese New Year
move by weeks from one year to the next, so the same day of the year comes with the feast and
without it. That is a natural experiment which repeats itself every year, and it is hidden in every
table with days in it (Campante and Yanagizawa-Drott 2015 measure growth and happiness by it).

The days of a feast are compared with the days before and after them, and this contrast with the
one on the same days of other years, in which the feast was so far away that the two do not touch.
That takes out what happens on these days in every year; a feast with few such days borrows from
those of the others. Whole weeks are compared, so weekdays count alike.

How large a difference is by chance is seen by moving the calendar of the feast: its dates change
places between the years, and all of them are shifted by the same number of days.

Rows often come in lots: a lab releases three models on one day, a study adds forty. Such a day is
one event. Where most rows come like that every day counts once (:mod:`natex.sweep.lots`). Else a
day counts for no more rows in the p-value than three in four of the days with rows in the same
year have at most, and what is told are all rows.

Few rows allow no large factors. What the same days of other years say is pulled towards an even
spread, and no more is expected on the days of a feast than in the fullest stretch of that year.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
from scipy.special import xlogy

from natex.data.parse import day_numbers
from natex.sweep.breaks import tail_p_value
from natex.sweep.columns import Variable

FEWEST = 3  # feasts with rows around them
SAFE = 5  # rows to expect on the days of each of them if there are no more than that
ROWS_AROUND = 20  # rows in the weeks around the feasts, and on the same days without them
YEARS_APART = 10  # the same day is looked up in so many years before and after
BORROWED = 10  # rows of the same days for all feasts together, added to those of every single one,
# and as many that are spread evenly, added to all of them
CHI2_MEDIAN = 0.4549  # of a squared standard normal


# ---------------------------------------------------------------------------------------
# when they are
# ---------------------------------------------------------------------------------------


def _day(year: int, month: int, day: int) -> int:
    """Days since 1 January 1970."""
    return int(np.datetime64(f"{year:04d}-{month:02d}-{day:02d}", "D").astype(int))


def new_moon(k: int) -> float:
    """The k-th new moon after that of 6 January 2000, in days since 1970 at Greenwich. Good to
    some minutes (Meeus 1998, chapter 49)."""
    t = k / 1236.85
    sun, moon, node = np.radians([
        2.5534 + 29.1053567 * k, 201.5643 + 385.81693528 * k + 0.0107582 * t**2,
        160.7108 + 390.67050284 * k - 0.0016118 * t**2])
    e = 1 - 0.002516 * t
    wobble = np.dot(
        [-0.4072, 0.17241 * e, 0.01608, 0.01039, 0.00739 * e, -0.00514 * e, 0.00208 * e**2,
         -0.00111],
        np.sin([moon, sun, 2 * moon, 2 * node, moon - sun, moon + sun, 2 * sun, moon - 2 * node]))
    return float(10962.5969 + 29.530588861 * k + 0.00015437 * t**2 + wobble)


def _new_moons(year: int, hours: float) -> np.ndarray:
    """The days of all new moons around a year, on a clock ``hours`` ahead of Greenwich."""
    k = int((year - 2000) * 12.3685)
    return np.floor([new_moon(i) + hours / 24 for i in range(k - 4, k + 16)]).astype(int)


def _good_friday(year: int) -> list[int]:
    easter = pd.Timestamp(year, 1, 1) + pd.offsets.Easter()
    return [_day(easter.year, easter.month, easter.day) - 2]


def _chinese_new_year(year: int) -> list[int]:
    """The second new moon after the month of the winter solstice, not before 21 January."""
    moons = _new_moons(year, 8)
    solstice = int(np.floor(11312.5595 + 365.24274 * (year - 2001) + 8 / 24))
    at = int(np.searchsorted(moons, solstice, side="right")) + 1
    return [int(moons[at] if moons[at] >= _day(year, 1, 21) else moons[at + 1])]


def _ramadan(year: int) -> list[int]:
    """By the arithmetic calendar, which is within a day of the moon that is seen."""
    lunar = int((year - 622) * 1.030684)
    first = [354 * (h - 1) + (11 * h + 3) // 30 + 236 - 492148 for h in range(lunar - 1, lunar + 4)]
    return [d for d in first if _day(year, 1, 1) <= d <= _day(year, 12, 31)]


def _diwali(year: int) -> list[int]:
    """The evening without a moon between the middle of October and that of November."""
    evenings = _new_moons(year, 5.5 - 18)
    return [int(evenings[evenings <= _day(year, 11, 15)].max())]


@dataclass(frozen=True)
class Feast:
    name: str
    when: str  # "What happens ...?"
    begin: str  # its first day
    days: int  # whole weeks from that day on
    of: Callable[[int], list[int]]  # its first days in a year

    @property
    def beside(self) -> int:
        """Days that are looked at before, and as many after."""
        return min(self.days, 14)

    def enough(self, rows: int) -> bool:
        """Can so many rows, spread over the year, have ``ROWS_AROUND`` in the weeks around it?"""
        return rows * (self.days + 2 * self.beside) >= 365 * ROWS_AROUND


FEASTS = (
    Feast("Easter", "at Easter", "Good Friday", 7, _good_friday),
    Feast("Chinese New Year", "at the Chinese New Year", "Chinese New Year's Day", 7,
          _chinese_new_year),
    Feast("Ramadan", "during Ramadan", "the first day of Ramadan", 28, _ramadan),
    Feast("Diwali", "at Diwali", "the day of Diwali", 7, _diwali),
)


def starts(feast: Feast, first: int, last: int) -> np.ndarray:
    """The first days of a feast between two days, both included."""
    span = np.array([first, last]).astype("datetime64[D]").astype("datetime64[Y]").astype(int)
    years = range(max(int(span[0]) + 1970, 1900), min(int(span[1]) + 1970, 2100) + 1)
    return np.array([d for y in years for d in feast.of(y) if first <= d <= last], dtype=int)


def days_of(v: Variable, few: bool = False) -> np.ndarray | None:
    """The day of every row, counted from 1 January 1970 (NaN unknown); None for a column that
    knows months or years only, and unless ``few`` are enough also for one with few days."""
    if v.kind != "time" or v.transform != "date":
        return None
    day = day_numbers(v.values)
    seen = np.unique(day[np.isfinite(day)])
    if not few and (seen.size < 60 or np.median(np.diff(seen)) > 10) or not seen.size:
        return None
    dates = seen.astype("datetime64[D]")
    return None if np.mean(dates == dates.astype("datetime64[M]")) > 0.5 else day


# ---------------------------------------------------------------------------------------
# the feast against the same days without it
# ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Calendars:
    """The first days of a feast in the years of a table, and the same after its calendar was
    moved. Row 0 is the real calendar; days are counted from the first one of the table."""

    feast: Feast
    first: int  # first day of the table, counted from 1 January 1970
    size: int  # days that it covers
    years: np.ndarray
    on: np.ndarray  # calendars x feasts
    same: np.ndarray  # calendars x feasts x other years: that day without a feast, -1 for none


def calendars(
    feast: Feast, day: np.ndarray, rng: np.random.Generator, draws: int
) -> Calendars | str:
    """``day``: the day of every row. Returns the reason if the feast tells nothing here.

    The table begins in the year from which on it has 99 of 100 rows: a few models of the fifties
    say nothing about Easter."""
    seen = day[np.isfinite(day)]
    begin = np.datetime64(int(np.quantile(seen, 0.01)), "D").astype("datetime64[Y]")
    first = max(int(seen.min()), int(begin.astype("datetime64[D]").astype(int)))
    last = int(seen.max())
    lo, hi = first + feast.beside, last + 1 - feast.days - feast.beside
    at = starts(feast, lo, hi)
    if at.size < FEWEST:
        return f"the table covers {at.size} of these feasts, and it takes {FEWEST}"
    new_year = (
        at.astype("datetime64[D]").astype("datetime64[Y]").astype("datetime64[D]").astype(int)
    )
    turn = at - new_year
    mixed = rng.permuted(np.tile(turn, (draws, 1)), axis=1) + rng.integers(0, 365, (draws, 1))
    turn = np.vstack([turn, mixed % 365])
    on = new_year + turn
    on = np.where(on < lo, on + 365, np.where(on > hi, on - 365, on))
    steps = np.r_[-YEARS_APART:0, 1:YEARS_APART + 1]
    other = np.arange(at.size)[:, None] + steps
    real = (other >= 0) & (other < at.size)
    other = np.clip(other, 0, at.size - 1)
    once = np.bincount(new_year - new_year.min())[new_year - new_year.min()] == 1
    real &= once[other] & (np.abs(new_year[other] - new_year[:, None]) <= 366 * YEARS_APART)
    gap = np.abs(turn[:, :, None] - turn[:, other])
    same = new_year[other] + turn[:, :, None]
    ok = real & (np.minimum(gap, 365 - gap) >= feast.days + feast.beside) & (
        same >= lo) & (same <= hi)
    if not ok[0].any():
        return ("the feast fell on nearly the same days in all of these years, so it cannot be "
                "told from the season")
    years = new_year.astype("datetime64[D]").astype("datetime64[Y]").astype(int) + 1970
    return Calendars(feast, first, last - first + 1, years, on - first,
                     np.where(ok, same - first, -1))


@dataclass(frozen=True)
class Moved:
    """What happens at a feast. Counts are told on the scale 2 sqrt(n + 3/8), on which chance is
    alike for few and for many. A ``size`` is a difference, and for counts the logarithm of a
    ratio."""

    p_value: float
    left: float  # what the days beside the feasts and the other years let one expect
    right: float  # what there is on the days of the feasts
    se: float  # how much the difference varies when the calendar is moved
    size: float
    without: float  # the size on these days in the years without the feast
    capped: float  # the size when days with many rows count for less; NaN for values
    years: np.ndarray
    # every feast, and the same days without it: their share of the rows of these weeks (counts),
    # or their difference from the days beside them; NaN where there is nothing to compare
    own: np.ndarray
    same: np.ndarray
    weight: np.ndarray
    elsewhere: np.ndarray  # the difference after moving the calendar
    n: tuple[int, int]  # rows beside the feasts, and on their days
    reason: str | None = None

    @property
    def estimate(self) -> float:
        return self.right - self.left

    @property
    def told(self) -> np.ndarray:
        """Which of the feasts say something: there are rows on or beside their days."""
        return np.isfinite(self.own) & (self.weight > 0)


def unanswered(reason: str) -> Moved:
    nan, no = float("nan"), np.zeros(0)
    return Moved(*[nan] * 7, *[no] * 5, (0, 0), reason)


def _sums(per_day: np.ndarray, feast: Feast) -> tuple[np.ndarray, np.ndarray]:
    """What falls on the days of a feast that begins on day 0, 1, 2, ..., and on the days beside
    it. The last number is 0: that is where -1, no such day, points to."""
    total, size = np.r_[0.0, np.cumsum(per_day)], per_day.size
    begin = np.arange(feast.beside, size - feast.days - feast.beside + 1)
    inside, beside = np.zeros(size + 1), np.zeros(size + 1)
    inside[begin] = total[begin + feast.days] - total[begin]
    beside[begin] = (total[begin + feast.days + feast.beside] - total[begin - feast.beside]
                     - inside[begin])
    return inside, beside


def _p_value(z: np.ndarray) -> float:
    """Of the real calendar among the moved ones, whose spread sets the scale. A shop that closes on
    a few days of the year is open on nearly all of theirs: there is no such scale then, and what
    counts is how many of them show as much."""
    null = z[1:][np.isfinite(z[1:])] ** 2
    if not np.isfinite(z[0]) or not null.size:
        return float("nan")
    most = max(null.max(), z[0] ** 2)
    if not most > 0:  # the same on every day
        return float("nan")
    null[null < 1e-18 * most] = 0.0  # rounding
    usual = np.median(null) / CHI2_MEDIAN
    if usual > 0:
        return tail_p_value(null / usual, float(z[0] ** 2 / usual))
    return float((1 + (null >= (1 - 1e-9) * z[0] ** 2).sum()) / (1 + null.size))


def _spread(x: np.ndarray) -> float:
    q = np.quantile(x[np.isfinite(x)], [0.25, 0.75]) if np.isfinite(x).any() else np.full(2, np.nan)
    return float(q[1] - q[0]) / 1.349


def _root(n: np.ndarray) -> np.ndarray:
    return 2 * np.sqrt(n + 3 / 8)


def _ratio(c: dict[str, np.ndarray]) -> float:
    """Of the rows on the real days to those expected, as a logarithm."""
    return float(np.log((c["there"][0] + 0.5) / (c["expected"][0] + 0.5)))


def _as_events(rows: np.ndarray, first: int) -> np.ndarray:
    """Rows per day, with a limit for days with many of them."""
    year = (
        (first + np.arange(rows.size)).astype("datetime64[D]").astype("datetime64[Y]").astype(int)
    )
    year -= year[0]
    some = rows > 0
    top = [np.quantile(rows[some & (year == y)], 0.75) if (some & (year == y)).any() else 1.0
           for y in range(int(year[-1]) + 1)]
    return np.minimum(rows, np.maximum(top, 1.0)[year])


def _contrast(rows: np.ndarray, cal: Calendars) -> dict[str, np.ndarray]:
    """Rows on the days of the feasts against those that one can expect, for every calendar.

    ``z`` is the root of the likelihood ratio: one row where twelve are expected is much rarer
    than its distance in standard deviations says."""
    f, sums = cal.feast, _sums(rows, cal.feast)
    a, b, a0, b0 = (x for at in (cal.on, cal.same) for x in (s[at] for s in sums))
    a0, b0 = a0.sum(axis=2), b0.sum(axis=2)
    n1, n0 = a + b, a0 + b0
    chance = f.days / (f.days + 2 * f.beside)
    pooled = (a0.sum(axis=1) + BORROWED * chance) / (n0.sum(axis=1) + BORROWED)
    share = (a0 + BORROWED * pooled[:, None]) / (n0 + BORROWED)  # on these days without a feast
    # nobody can expect more than there was in the fullest stretch of this length of that year
    year = (cal.first + np.arange(rows.size)).astype("datetime64[D]").astype("datetime64[Y]")
    year = year.astype(int) - int(year[0].astype(int))
    most = np.zeros(year[-1] + 1)
    np.maximum.at(most, year, sums[0][:-1])
    most = most[year[np.minimum(cal.on, rows.size - 1)]]
    share = np.minimum(share, np.divide(most, most + b, out=np.ones(b.shape), where=most > 0))
    there, even, total = a.sum(axis=1), (n1 * share).sum(axis=1), n1.sum(axis=1)
    # what is known about the share is itself a count
    noise = n1 * share * (1 - share) + 1e-12
    more = (noise * (1 + n1 / (n0 + BORROWED))).sum(axis=1) / noise.sum(axis=1)
    return dict(there=there, beside=b, share=share, n1=n1, n0=n0, pooled=pooled,
                expected=(b * share / (1 - share)).sum(axis=1),
                z=np.sign(there - even) * np.sqrt(np.maximum(2 * (
                    xlogy(there, there / np.maximum(even, 1e-12))
                    + xlogy(total - there, (total - there) / np.maximum(total - even, 1e-12))),
                    0) / more))


def _of_counts(rows: np.ndarray, cal: Calendars) -> Moved:
    c, e = _contrast(rows, cal), _contrast(_as_events(rows, cal.first), cal)
    n1 = c["n1"][0]
    if min(n1.sum(), c["n0"][0].sum()) < ROWS_AROUND or (n1 > 0).sum() < FEWEST:
        return unanswered(f"fewer than {ROWS_AROUND} rows around the feasts")
    usual = e["beside"][0] * e["share"][0] / (1 - e["share"][0])
    if (n1 > 0).sum() == FEWEST and (usual >= SAFE).sum() < FEWEST:
        return unanswered(f"only {FEWEST} of these feasts have rows around them, with fewer than "
                          f"{SAFE} to be expected on their days")
    change = _root(c["there"]) - _root(c["expected"])
    own = np.divide(n1 - c["beside"][0], n1, out=np.full(n1.size, np.nan), where=n1 > 0)
    even = cal.feast.days / (2 * cal.feast.beside)  # were these days like those beside them
    pooled = float(c["pooled"][0])
    return Moved(_p_value(e["z"]), float(_root(c["expected"][0])), float(_root(c["there"][0])),
                 _spread(change[1:]), _ratio(c), float(np.log(pooled / (1 - pooled) / even)),
                 _ratio(e), cal.years, own, c["share"][0], n1, change[1:],
                 (int(c["beside"][0].sum()), int(c["there"][0])))


def _of_values(rows: np.ndarray, total: np.ndarray, cal: Calendars) -> Moved:
    (n, m), (s, r) = _sums(rows, cal.feast), _sums(total, cal.feast)
    ok, no = (n > 0) & (m > 0), np.zeros(n.size)
    differs = (np.divide(s, n, out=no.copy(), where=ok) - np.divide(r, m, out=no.copy(), where=ok))
    counts = np.divide(n * m, n + m, out=no, where=ok)  # as many rows as the difference is worth
    on = cal.on[0]
    w, own, v = counts[cal.on], differs[cal.on], counts[cal.same]
    seen = w[0] > 0
    if seen.sum() < FEWEST or (n + m)[on].sum() < ROWS_AROUND:
        return unanswered(f"fewer than {ROWS_AROUND} rows around the feasts")
    if (v[0] > 0).sum() < FEWEST:
        return unanswered(f"fewer than {FEWEST} times rows on the same days of another year")
    known, sums = v.sum(axis=2), (counts * differs)[cal.same].sum(axis=2)
    pooled = sums.sum(axis=1) / np.maximum(known.sum(axis=1), 1e-12)
    lent = np.median(w[0][seen])  # as much as one feast weighs
    same = (sums + lent * pooled[:, None]) / (known + lent)
    weight = w * (known + lent) / (w + known + lent)
    all_ = np.maximum(weight.sum(axis=1), 1e-12)
    change = (weight * (own - same)).sum(axis=1)
    z, change = change / np.sqrt(all_), change / all_
    there, size = float(s[on][seen].sum() / n[on][seen].sum()), float(change[0])
    return Moved(_p_value(z), there - size, there, _spread(change[1:]), size,
                 float(np.average(same[0], weights=weight[0])), float("nan"), cal.years,
                 np.where(seen, own[0], np.nan), same[0], weight[0], change[1:],
                 (int(m[on].sum()), int(n[on].sum())))


def _rows_used(
    day: np.ndarray, cal: Calendars, values: np.ndarray | None, keep: np.ndarray | None
) -> np.ndarray:
    use = day >= cal.first  # not where the day is unknown
    if keep is not None:
        use &= keep
    return use if values is None else use & np.isfinite(values)


def around(
    day: np.ndarray, cal: Calendars, *, values: np.ndarray | None = None,
    keep: np.ndarray | None = None, once: bool = False,
) -> Moved:
    """What happens to the number of rows, or to the average of ``values``, at a feast.

    ``day``: the day of every row, as given to :func:`calendars`. ``keep``: rows to look at.
    ``once``: every day with rows counts once, since rows come in lots."""
    use = _rows_used(day, cal, values, keep)
    at = (day[use] - cal.first).astype(int)
    rows = np.bincount(at, minlength=cal.size).astype(float)
    level = float(values[use].mean()) if values is not None and at.size else 0.0
    out = _of_counts(np.minimum(rows, 1) if once else rows, cal) if values is None else _of_values(
        rows, np.bincount(at, values[use] - level, minlength=cal.size), cal)  # sums stay exact
    if out.reason is None and np.isnan(out.p_value):
        return unanswered("the same on every day: nothing says what is usual")
    return out if out.reason else replace(out, left=out.left + level, right=out.right + level)


@dataclass(frozen=True)
class Course:
    """Day by day around the feasts, all years together. Day 0 is the first day of the feast."""

    day: np.ndarray
    seen: np.ndarray  # rows on that day, or their average
    usual: np.ndarray  # the same without the feast: from the same days of other years


def course(
    day: np.ndarray, cal: Calendars, *, values: np.ndarray | None = None,
    keep: np.ndarray | None = None, once: bool = False,
) -> Course:
    """What a figure of :func:`around` shows.

    Shares are those of each day. Other averages are told at one level for all years, so that a
    price that doubled in ten years does not hide what happens around the feast."""
    f = cal.feast
    use = _rows_used(day, cal, values, keep)
    at = (day[use] - cal.first).astype(int)
    rows = np.bincount(at, minlength=cal.size).astype(float)
    rows = np.minimum(rows, 1) if once else rows
    step = np.arange(-f.beside, f.days + f.beside)
    beside = (step < 0) | (step >= f.days)
    on = cal.on[0]
    which, other = np.nonzero(cal.same[0] >= 0)
    same = cal.same[0][which, other]
    n, n0 = rows[on[:, None] + step], rows[same[:, None] + step]
    if values is None:
        profile = np.convolve(np.pad(n0.sum(axis=0), 1, mode="edge"), np.ones(3) / 3, "valid")
        return Course(step, n.sum(axis=0), profile * n[:, beside].sum() / max(
            n0[:, beside].sum(), 1.0))
    total = np.bincount(at, values[use], minlength=cal.size)
    s, s0 = total[on[:, None] + step], total[same[:, None] + step]

    def change(total: np.ndarray, n: np.ndarray) -> np.ndarray:
        """Of all feasts for every day, each less its own level on the days beside it."""
        level = np.divide(total[:, beside].sum(axis=1), n[:, beside].sum(axis=1),
                          out=np.full(n.shape[0], np.nan), where=n[:, beside].sum(axis=1) > 0)
        some = np.isfinite(level)
        mine = n[some].sum(axis=0)
        return np.divide((total[some] - n[some] * level[some, None]).sum(axis=0), mine,
                         out=np.full(step.size, np.nan), where=mine > 0)

    level = s[:, beside].sum() / max(n[:, beside].sum(), 1.0)
    usual = level + change(s0, n0)
    if not np.isin(values[use], (0, 1)).all():
        return Course(step, level + change(s, n), usual)
    mine = n.sum(axis=0)
    return Course(step, np.divide(s.sum(axis=0), mine, out=np.full(step.size, np.nan),
                                  where=mine > 0), np.clip(usual, 0, 1))


__all__ = ["FEASTS", "Calendars", "Course", "Feast", "Moved", "around", "calendars", "course",
           "days_of", "new_moon", "starts", "unanswered"]
