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
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from natex.sweep.columns import Variable
from natex.sweep.feasts import day_numbers

APART = 3  # days between rows that may still belong to one event: a launch takes a few days
WEEK, MONTH = 7, 28  # days that a period needs so that single days, or a few of them, can be seen
VAGUE = 0.12  # share of the rows on the first day of the months (the 15th, the last one) from which
# on that day stands for "some day of this month"
LEAST = 20  # rows
FROM = 1.25  # below that it is chance
CROWDED = 1 / 3  # share of the days of a period that have rows: beyond, two events often share one
SINGLE = 0.8  # days per row from which on there is nothing to gain from counting days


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


__all__ = ["Arrivals", "arrivals", "rows_per_event"]
