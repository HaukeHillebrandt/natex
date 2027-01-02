"""Changes that end again among the events of a sweep (:mod:`natex.sweep.spells`).

What the runner has to know about them: where they are, whether two of them are the same one, and
who fixed both ends in advance. That can be a person, or a column of the table that is different
for a while and then what it was before. Which story a series tells when several changes are
clear is said in :mod:`natex.sweep.again`.
"""

from __future__ import annotations

import datetime
import re
from collections.abc import Iterable
from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from natex.data.parse import (
    MONTHLY,
    date_in,
    dates_to_decimal_years,
    decimal_year_to_date,
    read_value,
)
from natex.sweep.spells import SPELL

if TYPE_CHECKING:
    from natex.sweep.columns import ColumnTable, Variable
    from natex.sweep.designs import Job, Relations, Test

MOST_STRETCHES = 4  # on and off again so often is a rule of the calendar and no event
_YEAR = re.compile(r"\d{4}(\.0*)?")
_QUARTER = re.compile(r"\d{4}\s*-?\s*q[1-4]|q[1-4]\s*-?\s*\d{4}", re.I)


# ---------------------------------------------------------------------------------------
# where it is
# ---------------------------------------------------------------------------------------


def place(t: Test) -> dict[str, float | None]:
    """The place of a change as a job takes it: one date, or both ends of a spell."""
    return {"at": t.cutoff, "end": t.end if t.kind == SPELL else None}


def at_once(t: Test) -> float | tuple[float, float]:
    """The same as :func:`natex.sweep.designs.plan` takes it."""
    return (t.cutoff, t.end) if t.kind == SPELL else t.cutoff


def same_spell(a: Test, b: Test) -> bool:
    """Are these two the same event? A lasting change is none that ended, and two spells have to
    share most of their time."""
    if not a.kind == b.kind == SPELL:
        return False
    shared = min(a.end, b.end) - max(a.cutoff, b.cutoff)
    return bool(shared >= 0.5 * max(a.end - a.cutoff, b.end - b.cutoff) - 1e-9)


# ---------------------------------------------------------------------------------------
# how it is told
# ---------------------------------------------------------------------------------------


def _named_day(t: Test, named: Iterable[Test]) -> tuple[str, str]:
    """(what somebody named, how it is told) where the spell ``t`` begins or ends on that day."""
    slack = 0.1 * (t.end - t.cutoff)
    days = [o for o in named if o.kind != SPELL and o.label and o.running == t.running]
    for o in days:
        if min(t.cutoff_ci[0], t.cutoff - slack) <= o.cutoff <= max(
                t.cutoff_ci[1], t.cutoff + slack):
            return o.label, "It begins at the point"
    return next(((o.label, "It ends at the point") for o in days
                 if abs(o.cutoff - t.end) <= slack), ("", ""))


def day_named(t: Test, named: Iterable[Test]) -> str:
    """What somebody named for the day on which a change began that ended again, or on which it
    was over. They asked for a change that lasts, and this is the answer to it."""
    return _named_day(t, named)[0] if t.kind == SPELL else ""


def point_named(t: Test, given: str, named: Iterable[Test]) -> str:
    """"That is the point" that somebody named in advance, or what else it is for a spell."""
    if t.kind != SPELL:
        return "That is the point"
    return "That is the time" if t.label == given else _named_day(
        t, [o for o in named if o.label == given])[1] or "That is the time"


def shape_words(t: Test) -> str:
    return {"jump": "a jump", SPELL: "a temporary change"}.get(t.kind, "a bend")


# ---------------------------------------------------------------------------------------
# both ends are known in advance
# ---------------------------------------------------------------------------------------


def stretches(table: ColumnTable, rel: Relations
              ) -> dict[tuple[str, float, float], tuple[str, ...]]:
    """(time, first value, first value after it) -> the columns that are different just then.

    A lockdown that is written down as a yes/no column fixes both of its ends. Nobody had to
    look at another column to find them."""
    out: dict[tuple[str, float, float], tuple[str, ...]] = {}
    for (running, column), steps in rel.rules.items():
        r, v = table[running], table[column]
        if r.kind != "time" or (running, column) in rel.schedules or v.after is not None or (
                len(steps) % 2 or len(steps) > 2 * MOST_STRETCHES):
            continue
        known = np.isfinite(r.values) & np.isfinite(v.values)
        x, y = r.values[known], v.values[known]
        ends = np.r_[-np.inf, np.sort(steps), np.inf]
        usual = [y[(x >= a) & (x < b)] for a, b in zip(ends[:-1:2], ends[1::2])]
        if np.unique(np.concatenate(usual)).size != 1:
            continue  # it does not return to where it was
        for a, b in np.sort(steps).reshape(-1, 2):
            k = running, float(a), float(b)
            out[k] = (*out.get(k, ()), column)
    return out


def without_the_others(jobs: Iterable[Job], alike: bool = False) -> list[Job]:
    """Stretches that are known in advance, each asked without the time of the others along the
    same variable (``alike``: of those that the same column fixes), unless they share some of it.

    Each of two lockdowns is noise to the other one. Both are known, so nothing is chosen here."""
    jobs = list(jobs)
    known = {(j.running, j.label, j.at, j.end) for j in jobs if j.end is not None}
    return [j if j.end is None else replace(j, outside=tuple(sorted({
        (a, b) for running, label, a, b in known if running == j.running
        and (label == j.label or not alike) and (b <= j.at or j.end <= a)}))) for j in jobs]


def _span(raw: object) -> pd.DateOffset:
    """How long the time is that somebody wrote down: a year, a quarter, a month or a day."""
    text = "" if isinstance(raw, datetime.date) else str(raw).strip()
    if _YEAR.fullmatch(text):
        return pd.DateOffset(years=1)
    if _QUARTER.fullmatch(text):
        return pd.DateOffset(months=3)
    numbers, words = re.findall(r"\d+", text), re.findall(r"[^\W\d_]{3,}", text)
    if re.fullmatch(r"\d{6}", text) or text and len(numbers) + bool(words) == 2 and "." not in text:
        return pd.DateOffset(months=1)
    return pd.DateOffset(days=1)


def both_ends(value: object) -> tuple[object, object] | None:
    """The first and the last value of a stretch that somebody named: a pair, or "2020-03-16..
    2020-05-31". None for a single cutoff."""
    ends = value.split("..") if isinstance(value, str) else value
    if not isinstance(ends, (tuple, list)) or len(ends) < 2:
        return None
    if len(ends) > 2 or not all(str(e).strip() for e in ends):
        raise ValueError(f"a cutoff is one value or the first and the last one of a stretch: "
                         f"{value!r}")
    return tuple(e.strip() if isinstance(e, str) else e for e in ends)


def named_stretch(v: Variable, first: object, last: object) -> tuple[float, float]:
    """A stretch of time that somebody named by its first and its last day, month or year, as the
    first value of ``v`` in it and the first one after it.

    "2020-03..2020-05" ends with the last day of May, and "1990..1993" with the year 1993. So does
    "2020-03-01..2020-05-01" in a table that dates its months by their first day."""
    if v.kind != "time":
        raise ValueError(f"only a time can have a stretch: {v.key} is no time, so name one cutoff")
    dated = v.transform == "date"
    a, b = (read_value(q, date=dated) for q in (first, last))
    if b < a:
        raise ValueError(f"a stretch of {v.key} has to end after it begins: {first} to {last}")
    if dated:
        after = decimal_year_to_date(b) + _span(last)
        seen = np.unique(v.values[np.isfinite(v.values)])
        if after.day == 2 and seen.size > 1 and np.median(np.diff(seen)) >= MONTHLY:
            after = after.replace(day=1) + pd.DateOffset(months=1)
        end = float(dates_to_decimal_years(pd.Series([after]))[0])
        return date_in(v.values, a), date_in(v.values, end)
    later = v.values[np.isfinite(v.values) & (v.values > b)]
    return a, float(later.min()) if later.size else float(np.nextafter(b, np.inf))


__all__ = ["at_once", "both_ends", "day_named", "named_stretch", "place", "point_named",
           "same_spell", "shape_words", "stretches", "without_the_others"]
