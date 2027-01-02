"""Rows that come in lots.

A lab presents two models on one day, and the table has sixteen rows for them: one for every
setting. A ship lands, and there is a row for every container. Such rows are one event. Counted one
by one they turn every launch into a month with thirty times as many rows as usual.

Whether rows come in lots shows within the periods, whatever the number of rows does from one
period to the next. Rows that arrive independently of each other share a day, or lie a few days
apart, as often as chance has it. ``rows_per_event`` is 1 then. The more pairs there are beyond
that, the larger it is: if all rows came in lots of five, it would be 5. By this factor the
numbers of rows per period scatter more than those of single rows (the index of dispersion).

So where rows come in lots, days are counted and not rows: every day with new rows once, as long
as there are few enough of them that two events seldom share one. Where the days are crowded, it
stays with the rows, but their numbers are taken for as uncertain as they are.

For averages and shares the values themselves tell more. Sixteen rows of one launch all name the
same lab, but their scores may differ as much as those of other rows do. So where rows come in
lots, those with one date are compared with each other and with those of the dates next to it. If
they differ by a share r less, n of them are worth n / (1 + (n - 1) r) independent ones (Kish
1965): all of them for r = 0, and a single one for r = 1. ``by_event`` keeps as many rows of every
date as they are worth, with the average of all. From then on every row that is left counts like
any other: in the averages, in their errors, and where a question needs a least number of them on
both sides.

A pile of rows at one value may come from a single maker who lists one machine in many sizes.
``one_vote`` counts every value once for each maker.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from natex.sweep.columns import ColumnTable, Variable
from natex.sweep.derived import raw
from natex.sweep.feasts import day_numbers

APART = 3  # days between rows that may still belong to one event: a launch takes a few days
WEEK, MONTH = 7, 28  # days that a period needs so that single days, or a few of them, can be seen
VAGUE = 0.12  # share of the rows on the first day of the months (the 15th, the last one) from which
# on that day stands for "some day of this month"
LISTED = 2.5  # times as many such days in one month of every year as in others: days of a list
LEAST = 20  # rows
FROM = 1.25  # below that it is chance
CROWDED = 1 / 3  # share of the days of a period that have rows: beyond, two events often share one
SINGLE = 0.8  # days per row from which on there is nothing to gain from counting days
NEXT = 4  # dates before one, and as many after it, whose rows are compared with its own
SOME = 5  # makers, or other names, that a pile has to come from
SURE = 2.0  # standard errors by which rows of one date have to be more alike than others


@dataclass(frozen=True)
class Arrivals:
    """What is counted to see how much arrives."""

    x: np.ndarray  # the times of the rows, or of the days with rows
    lot: float = 1.0  # how many of them one event adds
    days: bool = False

    def named(self, rows: str) -> str:
        return f"days with new {rows}" if self.days else rows

    def why(self, rows: str, n: int) -> str:
        """A sentence for the reader of a number that is no plain number of ``rows``."""
        if self.days:
            return (f" One event often brings several {rows} at once, so every day counts once, "
                    f"however many there are: these are {n} {rows} on {self.x.size} days.")
        if self.lot > 1:
            return (f" One event brings about {self.lot:.2g} {rows} at once, so their number says "
                    "less than if they came one by one.")
        return ""


def arrivals(r: Variable, x: np.ndarray, edges: np.ndarray) -> Arrivals:
    """What to count between the ``edges`` if rows arrive at the times ``x`` of ``r``."""
    x = x[np.isfinite(x)]
    each = rows_per_event(r, x, edges)
    if each == 1.0:
        return Arrivals(x)
    day, first = np.unique(day_numbers(x), return_index=True)
    length = np.diff(day_numbers(np.asarray(edges, dtype=float)))
    share = np.histogram(x[first], edges)[0] / length
    month = day.astype("datetime64[D]").astype("datetime64[M]")
    begins = np.isin(day_numbers(x), day[month.astype("datetime64[D]").astype(float) == day])
    if (first.size > SINGLE * x.size or begins.mean() > VAGUE
            or np.quantile(share[share > 0], 0.9) > CROWDED):
        return Arrivals(x, each)
    return Arrivals(x[first], rows_per_event(r, x[first], edges), True)


def by_the_day(r: Variable, keep: np.ndarray | None = None) -> Arrivals:
    """The same where the days themselves matter and nobody counts per month or year: for all
    rows, or for those to ``keep``."""
    x = r.values[np.isfinite(r.values) & (True if keep is None else keep)]
    return arrivals(r, x, _months(x)) if x.size else Arrivals(x)


def _months(x: np.ndarray) -> np.ndarray:
    """The ends of all months from the first to the last of the dates ``x``."""
    return np.floor(x.min()) + np.arange(12 * int(np.ceil(np.ptp(x)) + 1) + 1) / 12


def rows_per_event(r: Variable, x: np.ndarray, edges: np.ndarray) -> float:
    """How many rows one event adds to those at the times ``x`` of ``r``, counted between the
    ``edges``. 1 where the days do not tell: in a table of months all rows of one share their day.

    Only rows of the same month (or week) are compared, as a year has busy and quiet months."""
    if r.transform != "date" or edges.size < 3:
        return 1.0
    day, ends = (day_numbers(np.asarray(v, dtype=float)) for v in (x[np.isfinite(x)], edges))
    length, day = float(np.median(np.diff(ends))), day[(day >= ends[0]) & (day < ends[-1])]
    if length < WEEK or day.size < LEAST:
        return 1.0
    first = int(day.min())
    count = np.bincount((day - first).astype(int)).astype(float)
    number = first + np.arange(count.size)
    date = number.astype("datetime64[D]")
    month = date.astype("datetime64[M]")
    begins, next_ = (q.astype("datetime64[D]") for q in (month, month + 1))
    weekday = (number + 3) % 7  # nothing is published on Sundays
    chance = np.bincount(weekday, count + 1 / count.size)[weekday]
    for vague in (date == begins, date == begins + 14, date == next_ - 1):
        if count[vague].sum() > VAGUE * day.size:
            vague &= ~_of_a_list(month, count, vague)
            count[vague], chance[vague] = 0.0, 0.0
    if count.sum() < LEAST:
        return 1.0
    block = month.astype(int) if length >= MONTH else np.searchsorted(ends, number + 0.5)
    block = block - block[0]
    rows, all_ = np.bincount(block, count), np.bincount(block, chance)
    chance = np.divide(chance, all_[block], out=np.zeros(chance.size), where=all_[block] > 0)
    most, more = 0.0, -rows.sum()  # every row is its own partner on the same day
    for lag in range(APART + 1 if length >= MONTH and count.mean() < 1 else 1):
        same = block[lag:] == block[: block.size - lag]
        seen, usual = ((v[lag:] * v[: v.size - lag] * same) for v in (count, chance))
        more += (2 if lag else 1) * (
            seen.sum() - (rows * (rows - 1)) @ np.bincount(block[lag:], usual, rows.size))
        most = max(most, more) if lag in (0, APART) else most
    each = 1 + most / rows.sum()
    return float(each) if each >= FROM else 1.0


def _of_a_list(month: np.ndarray, count: np.ndarray, vague: np.ndarray) -> np.ndarray:
    """Which days are those of a list that comes out at the same time of every year, as the 500
    fastest computers do in June and in November? Everything new in it has one date then.

    A first of June that stands for some day in June is as common as one of May, next to all other
    days of these months. The first of January stands for some day of the year, and so does the last
    of December."""
    of, year = month.astype(int) % 12, month.astype("datetime64[Y]").astype(int)
    here, others = (np.bincount(of[side], count[side], 12) for side in (vague, ~vague))
    share, usual = here / here.sum(), (others + 1) / (others.sum() + 12)
    years = np.array([np.unique(year[vague & (of == m) & (count > 0)]).size for m in range(12)])
    listed = (share > LISTED * np.maximum(usual, 1 / 12)) & (years >= 3)
    listed[[0, 11]] = False
    return vague & listed[of]


def alike(day: np.ndarray, part: np.ndarray, lot: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """By which share the values ``y`` of one lot differ less than those of lots next to each other
    (at most 1), and how many standard errors that is.

    ``lot`` numbers the lot of every row. The lots are in the order of time within each ``part``:
    a group, or a unit, is compared with itself. Between a lot before and one after it a straight
    line is drawn, so that a trend makes no lots."""
    n = np.bincount(lot).astype(float)
    y = y - y.mean()
    mean = np.bincount(lot, y) / n
    spread = np.bincount(lot, (y - mean[lot]) ** 2) / n
    place = np.arange(n.size)
    apart, seen = np.zeros(n.size), np.zeros(n.size)
    for k in range(1, NEXT + 1):
        a, b = np.maximum(place - k, 0), np.minimum(place + k, n.size - 1)
        before, after = (place - a == k) & (part[a] == part), (b - place == k) & (part[b] == part)
        w = np.where(before, np.where(after, (day[b] - day) / np.maximum(day[b] - day[a], 1), 1), 0)
        u = np.where(after, 1 - w, 0.0)
        some = before | after
        apart += some * ((mean - w * mean[a] - u * mean[b]) ** 2 + spread + w**2 * spread[a]
                         + u**2 * spread[b]) / (1 + w**2 + u**2)
        seen += some
    more = (n - 1) * (seen > 0)
    due = float((more * apart / np.maximum(seen, 1)).sum())
    if not due > 1e-12 * float(y @ y):
        return 0.0, 0.0
    tails = float(np.mean(y**4) / np.mean(y**2) ** 2) - 3
    error = np.sqrt(max(float((2 * more + tails * more**2 / n).sum()), 1e-12)) / more.sum()
    less = 1 - float((n * spread)[seen > 0].sum()) / due
    return min(less, 1.0), less / float(error)


def as_events(day: np.ndarray, part: np.ndarray, y: np.ndarray, plain: np.ndarray | None = None
              ) -> tuple[np.ndarray, np.ndarray] | None:
    """``y`` with as many rows of every ``day`` as they are worth, and the others missing. Those
    that stay are spread over the values of that day and have the average of all of them. Also
    for how many rows each of them stands. None where rows of one day are no more alike than
    others, or nobody can tell.

    ``part``: a number for what every row is compared in, such as a group; NaN for no part.
    ``plain``: the values without their season, which makes the rows of one day alike as well."""
    rows = np.flatnonzero(np.isfinite(day) & np.isfinite(y) & np.isfinite(part))
    if rows.size < LEAST:
        return None
    rows = rows[np.lexsort((y[rows], day[rows], part[rows]))]
    first = np.r_[True, (np.diff(day[rows]) != 0) | (np.diff(part[rows]) != 0)]
    lot, start = np.cumsum(first) - 1, np.flatnonzero(first)
    n = np.bincount(lot)
    if n.max() == 1:
        return None
    less, errors = alike(day[rows][start], part[rows][start], lot,
                         (y if plain is None else plain)[rows])
    if errors < SURE:
        return None
    worth = np.maximum(np.round(n / (1 + (n - 1) * less)), 1).astype(int)
    of = np.repeat(np.arange(n.size), worth)
    rank = np.arange(of.size) - (np.cumsum(worth) - worth)[of]
    stay = rows[start[of] + ((rank + 0.5) * n[of] / worth[of]).astype(int)]
    shift = (np.bincount(lot, y[rows]) / n - np.bincount(of, y[stay]) / worth)[of]
    out, stands = np.full(y.size, np.nan), np.zeros(y.size)
    out[stay] = y[stay] + np.where(worth[of] < n[of], shift, 0.0)
    stands[stay] = n[of] / worth[of]
    return out, stands


def as_counted(v: Variable, rows: str) -> str:
    """A sentence for the reader of an average in which ``rows`` count for less than one each."""
    return "" if v.stands is None else (
        f" One event often brings several {rows} on one day, and those are much alike here, so "
        f"the {v.count():,} {rows} used here count as {v.n:,}.")


def in_all(v: Variable, *some: tuple[np.ndarray, str]) -> str:
    """ "1,054 models", or "1,054 models, counted as 260" where those of one event are alike.
    ``some``: each part of the rows, and what it is called."""
    there = ", ".join(f"{v.count(these):,} {name}" for these, name in some)
    return there if v.stands is None else there + ", counted as " + " and ".join(
        f"{int((np.isfinite(v.values) & these).sum()):,}" for these, _ in some)


def by_event(table: ColumnTable, running: str, targets: Iterable[str], group: str | None = None,
             unit: str | None = None) -> ColumnTable:
    """The table with the ``targets`` as their rows count along the dates ``running``: of rows with
    one date that are more alike than others only as many as they are worth. Those of a ``group``
    and of the others are two events, and so are those of two levels of ``unit``.

    Only where rows come in lots, and where a row is something that happened: no cell of a panel,
    no step of a series."""
    r = table[running]
    if r.transform != "date" or table.panel or table.series or table.cells:
        return table
    x = r.values[np.isfinite(r.values)]
    if x.size < LEAST or rows_per_event(r, x, _months(x)) == 1:
        return table
    day, part = day_numbers(r.values), np.zeros(table.n)
    if group is not None:
        part = table[group].values
    elif unit is not None:
        codes = pd.factorize(table.labels(unit))[0]
        part = np.where(codes < 0, np.nan, codes)
    for v in [table[key] for key in targets if key in table]:
        plain = table.along(running, v.key, group).values
        merged = as_events(day, part, v.values, plain) if v.stands is None else None
        if merged is not None:
            table = table.with_values(v.key, merged[0], stands=merged[1])
    return table


def one_vote(table: ColumnTable, r: Variable, place: tuple[float, float], usual: float
             ) -> tuple[float, str, int] | None:
    """A maker lists fourteen sizes of one machine, and all of them have the same width. How much of
    a pile of rows at ``place``, where ``usual`` ones were expected, is left if every value counts
    once for each maker? Also the column, and how many makers there are.

    That is asked of columns that say whose rows these are: few rows have the same name there. Of
    the firms of one sector many have 49 workers, and each of them counts."""
    x, found = raw(r), []
    for k, names in table.categories.items() if table.repeated(r.key) is None else ():
        d = pd.DataFrame({"x": x, "name": names})[np.isfinite(x)]
        known = d.dropna()
        who = known["name"].nunique()
        if k == r.source or who < SOME or len(known) > 10 * who:
            continue
        once = known.drop_duplicates()
        there, each = (q["x"].between(*place) for q in (known, once))
        few, fewer = usual * len(known) / len(d), (~each).sum() / max((~there).sum(), 1)
        if there.sum() > few and fewer > 0:
            left = (each.sum() - few * fewer) / ((there.sum() - few) * fewer)
            found.append((float(left), k, once.loc[each, "name"].nunique()))
    return min(found, default=None)


__all__ = ["Arrivals", "alike", "arrivals", "as_counted", "as_events", "by_event", "by_the_day",
           "one_vote", "rows_per_event"]
