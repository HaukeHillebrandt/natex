"""Changes that end again among the events of a sweep (:mod:`natex.sweep.spells`).

What the runner has to know about them: which shape a series has when several are clear, whether
two of them are the same one, what else happened in a series once their time is left out, and who
fixed both ends in advance. That can be a person, or a column of the table that is different for a
while and then what it was before.
"""

from __future__ import annotations

import datetime
import re
from collections.abc import Callable, Iterable
from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from natex.data.parse import date_in, dates_to_decimal_years, decimal_year_to_date, read_value
from natex.sweep.designs import LEVEL, Job, benjamini_hochberg
from natex.sweep.spells import SPELL

if TYPE_CHECKING:
    from natex.sweep.columns import ColumnTable, Variable
    from natex.sweep.designs import Relations, Test

CLEARER = 6.0  # BIC points (20 times as likely) by which another shape or place must win
MOST_STRETCHES = 4  # of one series; on and off again more often is a calendar and no event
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
# which shape a series has
# ---------------------------------------------------------------------------------------


def series_of(t: Test) -> tuple:
    return t.design, t.running, t.group, t.target


def best_shape(hits: list[Test]) -> Test:
    """Of several clear changes in one series the one that describes it best. A small p-value says
    that something happened there, and not that it had this shape."""
    if all(np.isfinite(t.gain) for t in hits):
        return max(hits, key=lambda t: (t.gain, -t.p_value))
    return min(hits, key=lambda t: t.p_value)


def aside(spells: Iterable[Test]) -> dict[tuple, tuple[tuple[float, float], ...]]:
    """The time of everything in a series that ended again: of its clear temporary changes, and
    what was left out to find them."""
    found: dict[tuple, set[tuple[float, float]]] = {}
    for t in spells:
        if t.kind == SPELL and t.clear:
            found.setdefault(series_of(t), set()).update([(t.cutoff, t.end), *(t.without or ())])
    return {k: _joined(some) for k, some in found.items()}


def _joined(stretches: Iterable[tuple[float, float]]) -> tuple[tuple[float, float], ...]:
    """Stretches in order; those that touch each other are one."""
    out: list[tuple[float, float]] = []
    for a, b in sorted(stretches):
        if out and a <= out[-1][1] + 1e-9:
            a, b = out[-1][0], max(b, out.pop()[1])
        out.append((a, b))
    return tuple(out)


def _asked(k: tuple, without: Iterable[tuple[float, float]], **other) -> Job:
    """A question about one series without some stretches of time."""
    design, running, group, target = k
    return Job(design, running, (target,), group, without=_joined(without), **other)


def began(t: Test, ask: Callable[[list[Job]], list[Test]]) -> Test:
    """A lasting change next to a time that was left out, at the end of it that describes all values
    better. A level that was higher still at first came with that time, and a lower one than before
    a rush came after it."""
    for a, b in t.without or () if t.kind != SPELL else ():
        if _next_to(t, a, b) and _came_with(t, a, b, ask):
            return replace(t, cutoff=a, gap=(t.gap[0], a), cutoff_ci=(
                min(t.cutoff_ci[0], t.gap[0]), max(t.cutoff_ci[1], a)))
    return t


def _next_to(t: Test, a: float, b: float) -> bool:
    """Is the time from ``a`` to ``b`` all that lies between the last value before a lasting change
    and the first one after it?"""
    return t.gap[0] <= a + 1e-3 and b <= t.cutoff + 1e-3


def _came_with(t: Test, a: float, b: float, ask: Callable[[list[Job]], list[Test]]) -> bool:
    rest = [s for s in t.without or () if s != (a, b)]
    first, last = ask([_asked(series_of(t), rest, at=at, only=(t.kind,)) for at in (a, b)])
    return bool(first.gain > last.gain)


def what_lasts(
    t: Test, o: Test, asked: Callable[[float | None], Test],
    ask: Callable[[list[Job]], list[Test]],
) -> Test:
    """What is told of the lasting change ``t`` next to a temporary one ``o``. ``asked`` answers what
    lasts without the time of that, at one place or wherever it is (None).

    The first months of a new level are no event of their own if nobody can tell them from chance.
    So nothing is left out as long as the change is there without them as well. One odd period
    (p = 1) is left out in any case: it may be anything, and it ended for certain."""
    if not o.clear and o.p_value < 1:
        left = asked(o.end if o.cutoff <= t.cutoff < o.end else t.cutoff)
        if left.p_value <= LEVEL:
            return replace(t, p_value=left.p_value)
    left = asked(None if t.label is None else t.cutoff)
    return left if o.clear else began(left, ask)


def once_more(spells: Iterable[Test]) -> list[Job]:
    """The questions about every series with clear temporary changes, without the time of them.
    They make a series scatter so much that nothing else in it is clear: what lasts since another
    year, or a smaller lockdown."""
    return [_asked(k, without) for k, without in aside(spells).items()
            if len(without) <= MOST_STRETCHES]


def _too_near(t: Test, stretches: Iterable[tuple[float, float]]) -> list[tuple[float, float]]:
    """The ``stretches`` that are no other event than the spell ``t``: the series was not back in
    between for as long as the shorter one of both lasted."""
    return [(a, b) for a, b in stretches if max(t.cutoff - b, a - t.end) < min(
        b - a, t.end - t.cutoff) - 1e-9]


def told_once_more(
    answers: list[Test], opposite: Callable[[Test, Test], bool]
) -> tuple[list[Test], list[Test]]:
    """The clear ones among the answers to :func:`once_more`, and what they show to be none.

    A further temporary change is one if the series was back in between for as long as the shorter
    one lasted. What is nearer is left of the first one: its first days, or a level that takes its
    time to return. But a change that spans the first one and goes in the ``opposite`` direction
    is the event itself. The level between two lockdowns is no drop, it is as usual."""
    over, told, none = ended_again(answers, answers), [], []
    for i, t in enumerate(answers):
        if not t.clear or i in over:
            continue
        near = _too_near(t, t.without or ()) if t.kind == SPELL else []
        if near:
            first = _spanned(t, near, opposite)
            if first is None:
                continue
            none.append(first)
        told.append(t)
    return told, none


def _spanned(t: Test, near: list[tuple[float, float]], opposite: Callable[[Test, Test], bool]
             ) -> Test | None:
    """The change that the longer one ``t`` shows to be none, if it does."""
    (a, b), *others = near
    first = replace(t, cutoff=a, end=b, without=None)
    return first if not others and t.cutoff < a and b < t.end and opposite(t, first) else None


def together(
    tests: Iterable[Test], ask: Callable[[list[Job]], list[Test]],
    opposite: Callable[[Test, Test], bool], level: float = LEVEL,
) -> list[Test]:
    """Temporary changes that hide each other, among the series in which no single one is clear.

    Two lockdowns are alike. Each of them is noise to the other one, so neither is clear. Where a
    temporary change describes a series best and is not clear, the series is asked without it, and
    then without both, as long as another one describes best what is left. Once the last one is
    clear, each of them is asked for without the others. All have to be clear, so the largest
    p-value counts for all of them. Every series among the ``tests`` is one question, whether it
    came so far or not."""
    first = {series_of(t): t for t in tests
             if t.kind == SPELL and t.label is None and np.isfinite(t.p_value)}
    chains = {k: [t] for k, t in first.items() if not t.clear and t.p_value < 1}
    found: dict[tuple, list[Test]] = {}  # each of them without the others

    def without(k: tuple, some: Iterable[Test]) -> Job:
        return _asked(k, [*(first[k].without or ()), *((t.cutoff, t.end) for t in some)],
                      only=(SPELL,))

    grows = list(chains)
    for _ in range(MOST_STRETCHES - 1):
        answers, grows, whole = ask([without(k, chains[k]) for k in grows]), [], []
        for k, t in ((series_of(t), t) for t in answers if t.p_value < 1):
            near = _too_near(t, t.without)
            if not near:
                chains[k].append(t)
                (whole if t.p_value <= LEVEL else grows).append(k)
            elif t.p_value <= LEVEL and len(chains[k]) == 1 and _spanned(t, near, opposite):
                found[k] = [t]  # what stood out was the usual level between two changes
        found |= {k: list(chains[k]) for k in whole}

        def once_again(some: list[tuple[tuple, int]]) -> None:
            jobs = [without(k, [*found[k][:i], *found[k][i:][1:]]) for k, i in some]
            for (k, i), t in zip(some, ask(jobs)):
                found[k][i] = t if same_spell(t, chains[k][i]) else replace(
                    chains[k][i], p_value=1.0)

        once_again([(k, i) for k in whole for i in range(len(chains[k]) - 1)])
        # their ends are clear only now, and the time that was left out for the last one is theirs
        once_again([(k, len(chains[k]) - 1) for k in whole if all(
            t.p_value <= LEVEL for t in found[k]) and any(
                at_once(t) != at_once(o) for t, o in zip(found[k], chains[k]))])
        # one more may still hide the others
        grows += [k for k in whole if not max(t.p_value for t in found[k]) <= LEVEL]
    p = [max([t.p_value for t in found.get(k, ())], default=1.0) for k in first]
    q = benjamini_hochberg(np.array(p), np.array([k[0] for k in first]))
    return [replace(t, p_value=float(at), q_value=float(v), level=level)
            for k, at, v in zip(first, p, q) for t in found.get(k, ())]


def asked_again(
    found: list[Test], searched: list[Test], ask: Callable[[list[Job]], list[Test]],
    opposite: Callable[[Test, Test], bool], level: float = LEVEL,
) -> tuple[list[Test], list[Test], list[Test]]:
    """All answers about series without the time of what ended in them, those that are told, and the
    changes that are none after all.

    ``found`` are the clear changes, and ``searched`` is all that was asked without a place that
    somebody knew. It goes on until no further temporary change turns up."""
    clear = aside(found)
    answers, none, done = together(
        [t for t in searched if series_of(t) not in clear], ask, opposite, level), [], []
    told = [t for t in answers if t.clear]
    while jobs := [j for j in once_more([*found, *told]) if j not in done]:
        new, done = ask(jobs), [*done, *jobs]
        more, gone = told_once_more(new, opposite)
        hidden = together(new, ask, opposite, level)
        answers, none = [*answers, *new, *hidden], [*none, *gone]
        hidden = [t for t in hidden if t.clear]
        # what lasts next to these is asked for once more without them
        still = {series_of(t) for t in hidden}
        told += [*(began(t, ask) for t in more if t.kind == SPELL or series_of(t) not in still),
                 *hidden]
    return answers, told, none


def ended_again(
    tests: list[Test], spells: Iterable[Test], again: Callable[[Test, Test], Test] | None = None,
) -> dict[int, Test | None]:
    """Which of the lasting changes among ``tests`` are none as they stand, because a spell
    describes the series better: index -> what lasts without the time of the spell, if anything.

    A jump and a bend also feel a level that is different only for a while. Where a spell is clear
    it was better than any lasting change, and where it is not (one odd period) it has to be so
    by far. A series can hold both: a deadline brings a rush and then a new rule. So the lasting
    change is asked for ``again`` without the time of the spell. It has to be clear both times."""
    mine: dict[tuple, list[Test]] = {}
    for o in spells:
        if o.kind == SPELL and np.isfinite(o.gain):
            mine.setdefault(series_of(o), []).append(o)
    lasts: dict[tuple, float] = {}  # how well the better one of a jump and a bend describes it
    for t in tests:
        if t.kind != SPELL and np.isfinite(t.gain):
            k = (series_of(t), t.without)
            lasts[k] = max(t.gain, lasts.get(k, -np.inf))
    out = {}
    for i, t in enumerate(tests):
        some = [] if t.kind == SPELL or not t.clear else [
            o for o in mine.get(series_of(t), ()) if o.without == t.without or (
                o.clear and set(t.without or ()) <= set(o.without or ()))]
        o = max(some, key=lambda o: (o.clear, o.gain), default=None)
        if o is None or not (o.clear or o.gain > lasts.get(
                (series_of(t), t.without), np.inf) + CLEARER):
            continue
        left = None if again is None else again(t, o)
        out[i] = None if left is None or not left.p_value <= LEVEL else replace(
            left, p_value=max(t.p_value, left.p_value), level=t.level, named=t.named,
            q_value=float(np.fmax(t.q_value, left.p_value)))
    return out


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
    return [j if j.end is None else replace(j, without=_joined(
        (a, b) for running, label, a, b in known if running == j.running
        and (label == j.label or not alike) and (b <= j.at or j.end <= a)) or None) for j in jobs]


def known_again(
    tests: list[Test], spells: Iterable[Test], ask: Callable[[list[Job]], list[Test]],
) -> list[Test]:
    """The answers about places that are known in advance, asked for once more where something else
    in the series ended again, without the time of that. A lockdown that nobody named hides the
    one that somebody did name, and the law of the year after."""
    times, jobs, mine = aside(spells), {}, {}
    for i, t in enumerate(tests):
        others = [(a, b) for a, b in times.get(series_of(t), ())
                  if t.kind != SPELL or b <= t.cutoff or t.end <= a]
        if np.isfinite(t.p_value) and set(others) - set(t.without or ()):
            k = series_of(t), t.label, t.cutoff, t.kind == SPELL and t.end
            jobs[k] = _asked(k[0], [*(t.without or ()), *others], label=t.label, **place(t),
                             named=np.isfinite(t.named))
            mine[k, t.kind] = i
    out, answers = list(tests), iter(ask(list(jobs.values())))
    for k, job in jobs.items():
        for kind, t in zip(job.kinds, answers):
            assert t.kind == kind
            if (k, kind) in mine:
                out[mine[k, kind]] = t
    return out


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

    "2020-03..2020-05" ends with the last day of May, and "1990..1993" with the year 1993."""
    if v.kind != "time":
        raise ValueError(f"only a time can have a stretch: {v.key} is no time, so name one cutoff")
    dated = v.transform == "date"
    a, b = (read_value(q, date=dated) for q in (first, last))
    if b < a:
        raise ValueError(f"a stretch of {v.key} has to end after it begins: {first} to {last}")
    if dated:
        after = decimal_year_to_date(b) + _span(last)
        end = float(dates_to_decimal_years(pd.Series([after]))[0])
        return date_in(v.values, a), date_in(v.values, end)
    later = v.values[np.isfinite(v.values) & (v.values > b)]
    return a, float(later.min()) if later.size else float(np.nextafter(b, np.inf))


__all__ = ["CLEARER", "aside", "asked_again", "at_once", "began", "best_shape", "both_ends",
           "day_named", "ended_again", "known_again", "named_stretch", "once_more", "place",
           "point_named", "same_spell", "series_of", "shape_words", "stretches", "together",
           "told_once_more", "what_lasts", "without_the_others"]
