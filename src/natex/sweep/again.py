"""More than one change in a series: a crisis has a beginning and an end, two laws have two dates.

The scan can see two breaks at once (:mod:`natex.sweep.breaks`), and a level that was different
for a while and then returned (:mod:`natex.sweep.spells`). From there the search goes on:

1. What describes a series best is told first: its clearest break, both breaks of a pair, or a
   change that ended again (``best_story``).
2. It looks on both sides of every break for more, and once more without the time of what ended
   again. That made the series scatter so much that nothing else in it was clear. It goes on until
   nothing new turns up.
3. Every change gets the rows between the breaks next to it, without the time of whatever ended
   again, and nothing else. What lies beyond the next break says nothing about this one; its size
   would be measured against the wrong level. A break that is gone without that time was none.
4. A place that was fixed in advance, by a rule or by a person, is asked about once more if the
   same series changes elsewhere. Next to a jump at 70 no smooth curve fits, so a bend at 50 helps
   as well. Among the rows below 70 it has to show by itself, and a break that the one at 70 hid
   comes to light.

Breaks that lie so close together that they may be one are told as one. What is left of a change
that ended, its first days or a level that takes its time to return, is no second one. And the first
months of a new level are no change of their own if nobody can tell them from chance: what lasts is
asked without them, and if it is there they stay a part of it (``takes_nothing``). Where they are
one, or a rush comes before the new level, what lasts begins at the end of that time which describes
all values better (``_since``).

Two lockdowns are alike. Each of them is noise to the other one, so neither is clear, and nothing
says where to look again; or a pair of bends seems to last. So where no change that ended is
clear, the series is asked without the time of the best one (``hide_each_other``). And where one
long change is clear, it is asked whether things were as usual for a part of that time
(``two_in_one``): from the first lockdown to the end of the second one most weeks are unusual.

A question about several groups is answered by the group that breaks most clearly, and one about
units that change together by the clearest set of them. Once that is known, the others are asked
again without it (``other_groups``): each region may have its limit, and a law comes in waves.
"""

from __future__ import annotations

from collections.abc import Callable, Container, Iterable, Sequence
from dataclasses import dataclass, field, replace

import numpy as np

from natex.sweep.designs import EVERYWHERE, LEVEL, Job, Test, benjamini_hochberg
from natex.sweep.spell_events import same_spell
from natex.sweep.spells import SPELL

AGAIN = ("rd", "within", "its", "did", "density", "arrivals")  # searched along one axis
ODD_ONES = 4  # so many unusual stretches of a few periods are left out to see what lasts
ROUNDS = 5  # so often the search goes on between the breaks it has found
CLEARER = 6.0  # BIC points (20 times as likely) by which another place or shape must win
MOST_SPELLS = 4  # of one series that hide each other; what happens more often is no event
PERHAPS = 0.3  # p-value up to which one that is not clear may still be two that are
APART = 3.5  # periods: two breaks that are nearer are not looked for, as no line fits in between
Stretch = tuple[float, float]
Rows = tuple[Stretch | None, tuple[Stretch, ...]]  # which count: ``between`` and ``outside``
Ask = Callable[[list[Job]], list[list[Test]]]  # the answers to every job, and which are clear


def series_of(t: Test) -> tuple:
    return t.running, t.group, t.target, t.label if t.design == "feast" else None


def rows_of(t: Test) -> Rows:
    return t.between, t.outside


def place_of(t: Test) -> Stretch:
    """From where to where the break may lie."""
    return min(t.cutoff_ci[0], t.gap[0]), max(t.cutoff_ci[1], t.gap[1])


def beyond(t: Test, o: Test) -> bool:
    """Is ``o`` a break at one of the ends of the stretch in which ``t`` is measured?"""
    return t.between is not None and not t.between[0] < o.cutoff <= t.between[1]


def companions(a: Test, b: Test) -> bool:
    """Were these two breaks found together, each beyond the stretch of the other?"""
    return a.kind == b.kind and beyond(a, b) and beyond(b, a)


def both_or_none(tests: Sequence[Test]) -> list[Test]:
    """Two breaks that were found together count together. If the smaller one may be luck, nothing
    happened there, and the larger one is told by the single break, which has all rows."""
    of: dict[tuple, list[Test]] = {}
    for t in tests:
        if t.between is not None:
            of.setdefault((t.design, series_of(t), t.kind, t.outside, t.gain), []).append(t)
    doubt = {id(t): o for some in of.values() for t in some for o in some
             if companions(t, o) and t.clear and not o.clear}
    return [t if id(t) not in doubt else replace(
        t, p_value=doubt[id(t)].p_value, q_value=doubt[id(t)].q_value) for t in tests]


# ---------------------------------------------------------------------------------------
# which story a series tells
# ---------------------------------------------------------------------------------------


def best_story(hits: list[Test]) -> list[Test]:
    """Of the clear changes in one series the one that describes it best, or both breaks of a pair.

    A small p-value says that something happened there, and not that it had this shape. The gain
    says that. A clear change that ended again is better than any single break, that is how it is
    tested. A rise and a fall back to the old level are the same story as that, with one number
    more, so a pair is told instead only if it describes the series better by far."""
    lasting = [t for t in hits if t.kind != SPELL]
    if lasting:
        lead = max(lasting, key=lambda t: (t.gain, -t.p_value)) if all(
            np.isfinite(t.gain) for t in lasting) else min(lasting, key=lambda t: t.p_value)
        lasting = [t for t in lasting if t.kind == lead.kind and any(
            companions(t, o) for o in lasting)] or [lead]
    spell = max((t for t in hits if t.kind == SPELL), key=lambda t: t.gain, default=None)
    if spell is None or len(lasting) > 1 and lasting[0].gain > spell.gain + CLEARER:
        return lasting
    return [t for t in hits if t is spell or (spell.cutoff, spell.end) in t.outside and (
        t.kind == SPELL or any(t is o for o in lasting))]  # the others hid it, and it hid them


def _by_series(tests: Iterable[Test]) -> dict[tuple, list[Test]]:
    of: dict[tuple, list[Test]] = {}
    for t in tests:
        of.setdefault(series_of(t), []).append(t)
    return of


def clearest(hits: Iterable[Test]) -> dict[tuple, list[Test]]:
    """What describes every series best."""
    return {key: best_story(mine) for key, mine in _by_series(hits).items()}


def ended_again(tests: Sequence[Test], spells: Iterable[Test]) -> set[int]:
    """Which of the lasting changes among ``tests`` are none as they stand, because one of the
    ``spells`` in the same rows of the same series describes it better?

    A jump and a bend also feel a level that is different only for a while. A clear spell was better
    than any lasting change, and an odd month is ``_odd`` only if it is. A series can hold both: a
    deadline brings a rush and then a new rule. Whether anything lasts has to be asked without the
    time of the spell."""
    def where(t: Test) -> tuple:
        return t.design, series_of(t), rows_of(t)

    brief: dict[tuple, list[Test]] = {}
    lasting: dict[tuple, float] = {}  # how well the best lasting change describes the same rows
    for o in spells:
        if o.kind == SPELL and np.isfinite(o.gain):
            brief.setdefault(where(o), []).append(o)
    for t in tests:
        if t.kind != SPELL and np.isfinite(t.gain):
            lasting[where(t)] = max(t.gain, lasting.get(where(t), -np.inf))
    return {i for i, t in enumerate(tests) if t.kind != SPELL and t.clear and any(
        o.clear or _odd(o, lasting.get(where(t), np.inf))
        for o in brief.get(where(t), ()))}


def back_after_all(tests: Sequence[Test]) -> list[Test]:
    """``tests``, where the series that are known to change were asked by themselves whether that
    lasted.

    Whether a series changes, and whether it was back afterwards, are two questions, and the second
    one is only asked where the answer to the first one is yes. So its p-value is corrected among
    those series (Yekutieli 2008), and not among the thousands in which nothing may have happened.
    Otherwise a clear change that ended, but that missed the limit by a hair, is told as one that
    lasts.

    Its test is a strict one: a level that falls back quickly along a curve is no temporary change
    for it. Where that by itself describes the series better by far than any change that lasts, it
    is told instead, with the p-value of the change. A rush next to a new level is no such case:
    that something lasts says nothing about the rush."""
    known: dict[tuple, Test] = {}  # the lasting change that describes the series best
    for t in tests:
        if t.kind != SPELL and t.design in AGAIN and t.clear:
            key = t.design, series_of(t), rows_of(t)
            known[key] = max(t, known.get(key, t), key=lambda o: o.gain)
    some = [(i, known[key]) for i, t in enumerate(tests) if t.kind == SPELL
            for key in [(t.design, series_of(t), rows_of(t))] if key in known]
    out = list(tests)
    for (i, lasting), q in zip(some, benjamini_hochberg(np.array(
            [tests[i].p_value for i, _ in some]))):
        t = tests[i]
        if t.gain > lasting.gain and q < t.q_value:
            out[i] = t = replace(t, q_value=float(q))
        first, last = place_of(lasting)
        if not t.clear and t.lone > lasting.gain + CLEARER and last >= t.gap[0] and first <= t.end:
            out[i] = replace(t, p_value=lasting.p_value, q_value=lasting.q_value)
    return out


def _stands_out(o: Test, lasting: float) -> bool:
    """Do a few periods describe their series better by far than what is ``lasting``? A longer
    stretch has two ends that are looked for as such."""
    few = o.end - o.cutoff < APART * (o.gap[1] - o.gap[0])
    return o.kind == SPELL and few and o.gain > lasting + CLEARER


def _odd(o: Test, lasting: float) -> bool:
    """And can nobody say that they are an event? Where only the averages are known, one odd month
    may be noise."""
    return not o.clear and _stands_out(o, lasting)


def strays(clear: Iterable[Test], spells: Iterable[Test]) -> dict[tuple, Test]:
    """The ``_odd`` periods of every series in which something is clear. They say nothing about
    what lasts, and must not make it look larger. Some have been left out already."""
    known = _by_series(clear)
    best = {key: max(t.gain for t in mine) for key, mine in known.items()}
    out: dict[tuple, Test] = {}
    for o in spells:
        key = series_of(o)
        if _odd(o, best.get(key, np.inf)) and not (key in out and out[key].gain >= o.gain) and not (
                any((o.cutoff, o.end) in t.outside for t in known[key])):
            out[key] = o
    return out


def without_odd_ones(tests: Sequence[Test], ask: Ask) -> list[Test]:
    """The ``tests`` of a first search, where a series with a period far beyond all others is asked
    once more what lasts in it without that one, and without the next one that shows up then.

    A month with thirty times as many entries as usual makes everything else look small, and a level
    that is four times as high from then on is not seen. It says nothing about what lasts, whatever
    it is. Of the two answers the clearer one counts, and it pays for both of them. Where a clear
    change that ended again is the better answer, nothing lasts (``hide_each_other``)."""
    def best(some: Iterable[Test]) -> float:
        return min((t.p_value for t in some if np.isfinite(t.p_value)), default=np.inf)

    first: dict[tuple, list[Test]] = {}
    last: dict[tuple, list[Test]] = {}
    left: dict[tuple, Rows] = {}
    still: dict[tuple, Test] = {}
    ended: dict[tuple, bool] = {}
    for key, mine in _by_series(t for t in tests if t.design in AGAIN).items():
        first[key], o = _what_lasts(mine)
        if o is not None:
            still[key] = o
    for _ in range(ODD_ONES):
        for key, o in still.items():
            left[key] = (None, tuple(sorted({*left.get(key, (None, ()))[1], (o.cutoff, o.end)})))
        answers = ask([_about(o, left[key]) for key, o in still.items()]) if still else []
        for key, found in zip(list(still), answers):
            last[key], o = _what_lasts(found)
            still = {k: v for k, v in still.items() if k != key} | ({} if o is None else {key: o})
            brief = next((t for t in found if t.kind == SPELL and t.p_value <= LEVEL), None)
            ended[key] = brief is not None and brief in best_story([*last[key], brief])
    instead: dict[int, list[Test]] = {}
    for key, found in last.items():
        found = [replace(t, p_value=min(1.0, 2 * t.p_value), p_sharp=min(1.0, 2 * t.p_sharp))
                 for t in found]
        if first[key] and best(found) < best(first[key]) and not ended[key]:
            instead |= {id(t): [] for t in first[key]} | {id(first[key][0]): found}
    return [o for t in tests for o in instead.get(id(t), [t])]


def _what_lasts(mine: Sequence[Test]) -> tuple[list[Test], Test | None]:
    """The answers about lasting changes of one series, and the few periods that stand out more."""
    lasting = [t for t in mine if t.kind != SPELL]
    gain = max((t.gain for t in lasting if np.isfinite(t.gain)), default=np.inf)
    return lasting, next((t for t in mine if _stands_out(t, gain)), None)


# ---------------------------------------------------------------------------------------
# what is known about a series
# ---------------------------------------------------------------------------------------


def neighbours(c: float, breaks: Iterable[Test], end: float | None = None) -> Stretch | None:
    """The stretch around ``c``, or around the time from there up to ``end``, that ends where the
    series breaks next on both sides; None if it breaks nowhere else, or so close by that it may be
    the same break. Where a trend bends is seldom known well, and little is wrong just beyond:
    such a stretch ends at the best guess."""
    first, last = EVERYWHERE
    for o in breaks:
        lo, hi = place_of(o)
        if o.cutoff < c and hi < c:
            first = max(first, o.cutoff if o.kind == "kink" else hi)
        elif o.cutoff > c and lo >= (c if end is None else end):
            last = min(last, o.cutoff if o.kind == "kink" else lo)
    return None if np.isinf(first) and np.isinf(last) else (first, last)


def _stretches(breaks: list[Test]) -> list[Stretch]:
    """What lies between the breaks of a series, and before and after them."""
    places = sorted(place_of(t) for t in breaks)
    return [(a, b) for a, b in zip((-np.inf, *(hi for _, hi in places)),
                                   (*(lo for lo, _ in places), np.inf)) if a < b]


@dataclass
class Known:
    """What is known about one series."""

    breaks: list[Test] = field(default_factory=list)  # they last
    spells: list[Test] = field(default_factory=list)  # they ended again
    # left out without a word of their own: one odd month, the usual level between two lockdowns
    quiet: list[Stretch] = field(default_factory=list)

    @classmethod
    def by_series(cls, told: Iterable[Test]) -> dict[tuple, Known]:
        out: dict[tuple, Known] = {}
        for t in told:
            if t.design in AGAIN and t.kind != "pile":
                out.setdefault(series_of(t), cls()).add(t)
        return out

    def add(self, t: Test) -> None:
        (self.spells if t.kind == SPELL else self.breaks).append(t)
        if t.label is None:  # else it is the time of another stretch that is known in advance
            self.quiet += t.outside

    def _left_out(self, part: Stretch | None) -> list[Stretch]:
        """The time in this stretch of everything that ended again."""
        first, last = part or EVERYWHERE
        return [(a, b) for a, b in sorted({(t.cutoff, t.end) for t in self.spells} | {*self.quiet})
                if b > first and a <= last]

    def rows_for(self, t: Test) -> Rows:
        """Which rows count for this change, or for one at the same place. What was left out for a
        place that is known in advance stays so."""
        part, out = self.rows(t.cutoff, t.end if t.kind == SPELL else None, t.label is not None)
        return part, out if t.label is None else tuple(sorted({*out, *t.outside}))

    def rows(self, first: float, end: float | None = None, fixed: bool = False) -> Rows:
        """Which rows count for a break at ``first``, or for a change from there up to ``end``.
        What shares its time with that is a part of it, unless it lies in the middle.

        A place that was ``fixed`` in advance may be the day on which a long temporary change was
        over, or lie within it. Its level is then what came right before, and no time to leave out:
        whether anything changes there is asked from the beginning of that change on."""
        part = neighbours(first, self.breaks, end)
        long = [s for s in self.spells if fixed and end is None and _within(first, s)]
        if long:
            a, b = part or EVERYWHERE
            part = (max([a, *(s.cutoff for s in long)]),
                    min([b, *(s.end for s in long if first < s.end - _step(s) / 2)]))
        mine = {(s.cutoff, s.end) for s in long}
        return part, tuple((a, b) for a, b in self._left_out(part) if (a, b) not in mine and (
            end is None or b <= first or a >= end or first < a and b < end))

    def questions(self) -> list[Rows]:
        """The rows in which something else may show, now that all of this is known."""
        parts = _stretches(self.breaks) if self.breaks else [None]
        asked = [(part, tuple(self._left_out(part))) for part in parts]
        return [rows for rows in asked if rows != (None, ())]

    def learn(self, answers: list[Test], opposite: Callable[[Test, Test], bool]) -> bool:
        """Take in the answers to one question. Is there anything new?

        A second change that ended again is one if it is apart from the first one (``_two``). What
        is not is left of that. But a change that spans the first one and goes in the ``opposite``
        direction is the event itself: the level between two lockdowns is no drop, it is as
        usual."""
        clear = [t for t in answers if t.clear]
        if odd := strays(clear, answers):
            self.quiet += [(o.cutoff, o.end) for o in odd.values()]
            return True
        story = best_story(clear)
        for t in [t for t in story if t.kind == SPELL]:
            near = [o for o in self.spells if not _two(t, o, opposite)]
            if not all(o.label is None and t.cutoff < o.cutoff and o.end < t.end and opposite(t, o)
                       for o in near):
                return False
            self.spells = [o for o in self.spells if not any(o is q for q in near)]
            self.quiet += [(o.cutoff, o.end) for o in near]
        for t in story:
            self.add(t)
        return bool(story)


def _step(t: Test) -> float:
    """How far apart the periods are where this change begins."""
    return t.gap[1] - t.gap[0]


def _within(c: float, s: Test) -> bool:
    """Does ``c`` lie in the time of this temporary change, or right at its end, so that there is a
    level of its own before it?"""
    step = _step(s)
    return s.end - s.cutoff >= APART * step and s.cutoff + step <= c < s.end + step


def only_ended(tests: Sequence[Test], told: Iterable[Test], events: Iterable[Sequence[Test]],
               known: dict[tuple, Known], ask: Ask) -> tuple[set[int], list[Test]]:
    """Which of the ``tests`` (by id) are no more than the last day of a change that is ``told`` as
    one that ended again, and all answers on the way there.

    Somebody may have named that day, or a rule ends then. What came right before it is a level of
    its own, so a drop from there is clear (``Known.rows``). It is a second story only if the level
    is then another one than before all of it. ``events``: the tests that make up each event."""
    brief = [t for t in told if t.kind == SPELL]

    def over(t: Test) -> bool:
        return t.kind != SPELL and t.between is not None and any(
            t.between[0] == s.cutoff and abs(t.cutoff - s.end) < 0.5 * _step(s)
            for s in known.get(series_of(t), Known()).spells
            if any((o.running, o.group) == (s.running, s.group) and same_spell(o, s)
                   for o in brief))

    def of_event(t: Test) -> list[Test]:
        mine = next((e for e in events if any((series_of(o), o.kind, o.cutoff) == (
            series_of(t), t.kind, t.cutoff) for o in e)), ())
        return [o for o in mine if o.kind != SPELL] or [t]

    ends = {id(t): of_event(t) for t in tests if over(t)}
    ends = {i: mine for i, mine in ends.items() if all(map(over, mine))}
    asked = [(i, t, known[series_of(t)].rows(t.cutoff)) for i, mine in ends.items() for t in mine]
    answers = _asked_there([q[1:] for q in asked], ask)
    return ends.keys() - {i for (i, *_), a in zip(asked, answers) if a.p_value <= LEVEL}, answers


def _back_between(a: Test, b: Test) -> bool:
    """Was the series back between two temporary changes for as long as the shorter one?"""
    between = max(a.cutoff, b.cutoff) - min(a.end, b.end)  # negative where they overlap
    return between >= min(a.end - a.cutoff, b.end - b.cutoff) - 1e-9


def _two(a: Test, b: Test, opposite: Callable[[Test, Test], bool]) -> bool:
    """Are these two temporary changes, and is none of them what is left of the other one?

    They are if the series was back between them, or if the second one begins where the first one
    ends and goes the other way: what people buy before a deadline is missing right after it."""
    return _back_between(a, b) or (
        max(a.cutoff, b.cutoff) >= min(a.end, b.end) - 1e-9 and opposite(a, b))


def in_stretches(job: Job, known: dict[tuple, Known]) -> list[Job]:
    """A job at one place, with those of its targets on their own that change elsewhere."""
    parts: dict[Rows, list[str]] = {}
    for k in job.targets:
        mine = known.get((job.running, job.group, k, None))
        parts.setdefault((None, ()) if mine is None else mine.rows(job.at, job.end, True),
                         []).append(k)
    return [replace(job, targets=tuple(keys), between=part, outside=out)
            for (part, out), keys in parts.items()]


# ---------------------------------------------------------------------------------------
# asking again
# ---------------------------------------------------------------------------------------


def _about(t: Test, rows: Rows, **more) -> Job:
    return Job(t.design, t.running, (t.target,), t.group, t.unit, between=rows[0], outside=rows[1],
               **more)


def _there(t: Test, rows: Rows) -> Job:
    """The question about the place of ``t``, among other rows."""
    return _about(t, rows, at=t.cutoff, end=t.end if t.kind == SPELL else None, label=t.label,
                  named=bool(np.isfinite(t.named)))


def _asked_there(tests: list[tuple[Test, Rows]], ask: Ask) -> list[Test]:
    """The answers of the same kind. A jump and a bend at one place are one job."""
    jobs = [_there(*q) for q in tests]
    some = list(dict.fromkeys(jobs))
    said = dict(zip(some, ask(some) if some else ()))
    return [next(a for a in said[j] if a.kind == t.kind) for (t, _), j in zip(tests, jobs)]


def takes_nothing(questions: Iterable[Sequence[Test]], ask: Ask) -> tuple[set[int], list[Test]]:
    """The ``_odd`` periods (by id) that may be chance, and that what lasts does not need. And all
    answers on the way there.

    Every one of the ``questions`` is about the same rows of one series. A level that is higher still
    in its first two months is one change and no two, unless somebody can tell these months from
    chance. So they stay a part of it if it is there without them as well. One period by itself may
    be anything, also a mistake in the table: it never stays."""
    asked: list[tuple[Test, Test, Rows]] = []
    for tests in questions:
        clear = [t for t in tests if t.clear]
        for o in strays(clear, tests).values():
            if o.end - o.cutoff > 1.5 * (o.gap[1] - o.gap[0]):
                asked += [(o, t if not o.cutoff <= t.cutoff < o.end else replace(t, cutoff=o.end),
                           (t.between, tuple(sorted({*t.outside, (o.cutoff, o.end)}))))
                          for t in best_story([t for t in clear if t.kind != SPELL])]
    answers = _asked_there([q[1:] for q in asked], ask)
    there: dict[int, bool] = {}
    for (o, *_), a in zip(asked, answers):
        there[id(o)] = there.get(id(o), True) and bool(a.p_value <= LEVEL)
    return {i for i, yes in there.items() if yes}, answers


def without_odd_periods(tests: Sequence[Test], spells: Iterable[Test], ask: Ask) -> list[Test]:
    """``tests`` at a place that another column has shown, asked once more where the series has an
    ``_odd`` period of its own. That says nothing about what it does there, and next to it nothing
    else may be clear."""
    odd = strays([t for t in tests if t.kind != SPELL and np.isfinite(t.gain)], spells)
    some = [(i, (t, (t.between, tuple(sorted({*t.outside, (o.cutoff, o.end)})))))
            for i, t in enumerate(tests) if t.kind != SPELL
            for o in [odd.get(series_of(t))] if o is not None and rows_of(t) == rows_of(o)]
    out = list(tests)
    for (i, _), a in zip(some, _asked_there([q for _, q in some], ask)):
        out[i] = a
    return out


def _since(breaks: Sequence[Test], ask: Ask) -> tuple[list[Test], list[Test]]:
    """What lasts next to a time that was left out, each at the end of it that describes all values
    better, and all answers on the way there.

    A level that was higher still at first came with that time, and one that is lower than before a
    rush came after it. Without the values from then nothing tells one from the other."""
    def near(t: Test) -> Stretch | None:
        return None if t.kind == SPELL or t.label is not None else next(
            ((a, b) for a, b in t.outside if t.gap[0] <= a + 1e-3 and a - 1e-3 <= t.cutoff), None)

    some = [(i, t, *s) for i, t in enumerate(breaks) for s in [near(t)] if s is not None]
    both = _asked_there([(replace(t, cutoff=at), (t.between, tuple(
        s for s in t.outside if s != (a, b)))) for _, t, a, b in some for at in (a, b)], ask)
    out = list(breaks)
    for (i, t, a, b), first, last in zip(some, both[::2], both[1::2]):
        at = a if first.gain > last.gain else max(b, t.cutoff)
        out[i] = replace(t, cutoff=at, gap=(t.gap[0], at), cutoff_ci=(
            min(t.cutoff_ci[0], t.gap[0]), max(t.cutoff_ci[1], at)))
    return out, both


def look_again(
    told: Sequence[Test], doubtful: Sequence[Test], ask: Ask, rounds: int = ROUNDS,
    odd: Iterable[Test] = (), opposite: Callable[[Test, Test], bool] = lambda a, b: False,
) -> tuple[dict[int, Test | None], list[Test], list[Test]]:
    """Every further change of the series in which one is known.

    ``told`` are the changes known by now, and ``odd`` the periods that stand out in other series
    (``strays``). ``doubtful`` are the answers at places fixed in advance that are no yes, or that
    something else in the series may have caused. With no ``rounds`` nothing is searched. Returns
    what has become of the old answers (id -> new one, None if it is gone), the new changes and
    all new answers.
    """
    known, of = Known.by_series(told), {}
    for o in odd:
        known.setdefault(series_of(o), Known()).quiet.append((o.cutoff, o.end))
    for t in (*told, *odd):
        of.setdefault(series_of(t), t)
    old, asked, answers = {id(t) for t in told}, set(), []

    def said(some: list[list[Test]]) -> list[list[Test]]:
        answers.extend(t for tests in some for t in tests)
        return some

    for _ in range(rounds):
        jobs = {(key, rows): _about(of[key], rows) for key, k in known.items()
                for rows in k.questions() if (key, rows) not in asked}
        asked |= set(jobs)
        replies = said(ask(list(jobs.values()))) if jobs else []
        by_chance, more = takes_nothing(replies, ask)
        answers += more
        if not any([known[key].learn([t for t in tests if id(t) not in by_chance], opposite)
                    for (key, _), tests in zip(jobs, replies)]):
            break

    now: dict[int, Test | None] = {}
    # what seemed to last has to show without the time of what was found to have ended
    doubtful = [*doubtful, *(t for t in told if t.kind != SPELL and t.label is not None)]
    check = [(k, t, rows) for k in known.values() for t in k.breaks if t.label is None
             for rows in [k.rows_for(t)] if set(rows[1]) - set(t.outside)]
    for (k, t, _), a in zip(check, _asked_there([c[1:] for c in check], ask)):
        if not a.p_value <= LEVEL:
            k.breaks = [o for o in k.breaks if o is not t]
            now[id(t)] = None
    kept = [(k, t) for k in known.values() for t in (*k.breaks, *k.spells)]
    told_now, more = _since([replace(t, **dict(zip(("between", "outside"), k.rows_for(t))))
                             for k, t in kept], ask)
    answers += more
    now |= {id(t): new for (_, t), new in zip(kept, told_now)}
    now |= {i: None for i in old - now.keys() if any(
        id(t) == i and t.design in AGAIN and t.kind != "pile" for t in told)}
    again = [(t, rows) for t in doubtful
             if t.design in AGAIN and t.kind != "pile" and np.isfinite(t.cutoff)
             and series_of(t) in known
             for rows in [known[series_of(t)].rows_for(t)]
             if rows != (None, ()) and (id(t) not in old or set(rows[1]) - set(t.outside))]
    for (t, _), a in zip(again, _asked_there(again, ask)):
        now[id(t)] = a
        if a.clear and a.kind == SPELL:  # what the search saw of it is no change of its own
            now |= {id(o): None for o in known[series_of(t)].spells
                    if o.label is None and _mostly_in(o, a)}
    return now, [new for _, t in kept if id(t) not in old for new in [now[id(t)]]
                 if new is not None], answers


def well_inside(hits: Iterable[Test], spells: Iterable[Test], ask: Ask
                ) -> tuple[list[Test], list[Test]]:
    """What the search has found well within a long change that ended again, and all answers on the
    way there.

    The long change describes the series better, but it does not explain them, and the search for
    more leaves its time out. What people produce in an hour was higher for twelve years, and in one
    spring of these years it jumped. So each of the ``hits`` is asked about once more, among the
    rows from the beginning of the long change to its end."""
    long: dict[tuple, list[Test]] = {}
    for s in spells:
        long.setdefault(series_of(s), []).append(s)
    some = [(t, ((s.cutoff, s.end), tuple((a, b) for a, b in s.outside
                                          if s.cutoff < a and b < s.end)))
            for t in hits if t.kind != SPELL and t.between is None for s in long.get(series_of(t), ())
            if s.cutoff + APART * _step(s) < t.cutoff < s.end - APART * _step(s)]
    answers = _asked_there(some, ask)
    return [t for best in clearest(a for a in answers if a.clear).values() for t in best], answers


def _mostly_in(t: Test, a: Test) -> bool:
    """Does at least half of the change ``t`` lie within the time of another one?"""
    return min(t.end, a.end) - max(t.cutoff, a.cutoff) >= 0.5 * (t.end - t.cutoff) - 1e-9


def hide_each_other(
    tests: Iterable[Test], settled: Container[tuple], ask: Ask,
    opposite: Callable[[Test, Test], bool], level: float = LEVEL,
) -> tuple[list[Test], list[Test]]:
    """Changes that ended again and hide each other, and all answers on the way there.

    Where the best one is not clear, the series is asked without it, and then without both, as
    long as another one describes best what is left. Then each of them is asked for without the
    others. All have to be clear, so the largest p-value counts for all of them. Every series
    among the ``tests`` is one question, whether it came so far or not. ``settled`` are those in
    which such a change is clear by now: ``look_again`` goes on from there."""
    first = {series_of(t): t for t in tests if t.kind == SPELL and t.design in AGAIN
             and t.label is None and np.isfinite(t.p_value)}
    chains = {k: [t] for k, t in first.items() if k not in settled and not t.clear
              and t.p_value < 1}
    answers: list[Test] = []

    def best(asked: list[tuple[tuple, list[Test]]]) -> list[Test]:
        """What describes each of these series best without the time of some others."""
        jobs = [_about(first[k], (None, _time_of(others)), only=(SPELL,)) for k, others in asked]
        found = [some[0] for some in (ask(jobs) if jobs else ())]
        answers.extend(found)
        return found

    grows = list(chains)
    for _ in range(MOST_SPELLS - 1):
        asked, grows = grows, []
        for k, t in zip(asked, best([(k, chains[k]) for k in asked])):
            near = [o for o in chains[k] if not _two(t, o, opposite)]
            if t.p_value < 1 and not near:
                chains[k].append(t)
                grows.append(k)
            elif t.p_value <= LEVEL and len(chains[k]) == 1 and t.cutoff < near[0].cutoff and (
                    near[0].end < t.end) and opposite(t, near[0]):
                chains[k] = [t]  # what stood out was the usual level between two changes
    for some in chains.values():
        while len(some) > 1 and not some[-1].p_value <= LEVEL:
            some.pop()
    # the best one may also span them both
    parts, halved = two_in_one([some[0] for some in chains.values() if len(some) == 1 and
                                some[0].p_value <= PERHAPS], ask, opposite)
    answers += halved
    chains = {k: parts.get(id(some[0]), some) for k, some in chains.items()}
    chains = {k: some for k, some in chains.items() if len(some) > 1 or some[0] is not first[k]}

    def without_the_rest(some: list[tuple[tuple, int]]) -> None:
        for (k, i), t in zip(some, best([(k, chains[k][:i] + chains[k][i + 1:]) for k, i in some])):
            chains[k][i] = t if same_spell(t, chains[k][i]) else replace(
                chains[k][i], p_value=1.0)

    # the last one was found without the others, and now they are asked for in the same way. If
    # their ends are clear only now, the last one may have some of the time that was left out for it
    found = {k: list(some) for k, some in chains.items()}
    without_the_rest([(k, i) for k, some in chains.items() for i in range(len(some) - 1)])
    without_the_rest([(k, len(some) - 1) for k, some in chains.items() if all(
        t.p_value <= LEVEL for t in some) and _time_of(some) != _time_of(found[k])])
    p = np.array([max((t.p_value for t in chains.get(k, ())), default=1.0) for k in first])
    q = benjamini_hochberg(p, np.array([t.design for t in first.values()]))
    out = [replace(t, p_value=float(at), q_value=float(v), level=level, outside=tuple(sorted({
        *_time_of([o for o in chains[k] if o is not t]),
        *(s for s in t.outside if t.cutoff < s[0] and s[1] < t.end)})))
        for k, at, v in zip(first, p, q) for t in chains.get(k, ())]
    return [t for t in out if t.clear], answers + out


def two_in_one(
    spells: Iterable[Test], ask: Ask, opposite: Callable[[Test, Test], bool],
) -> tuple[dict[int, list[Test]], list[Test]]:
    """Which of these clear changes that ended are two, with the usual level in between?

    Some are known to leave out a stretch that was as usual. Of the others one half of the time is
    left out, and the other half shows where a first change ends; without that one the series is
    asked for the second. The two are told instead if each is clear without the other, if the
    series was back in between for as long as the shorter one lasted, and if nothing sets that time
    apart from the time around them both. Or they are a rush and the dip right after it. Returns id
    of the long one -> its parts, and all answers on the way there."""
    answers: list[Test] = []

    def reply(asked: list[tuple[Test, tuple[Stretch, ...]]], place: list[Stretch] | None = None
              ) -> list[Test]:
        """The best change that ended, without the rows of some more stretches (or that at one
        ``place``)."""
        jobs = [_about(t, (t.between, tuple(sorted({*(s for s in t.outside if s not in holes(t)),
                                                    *out}))), only=(SPELL,)) for t, out in asked]
        if place is not None:
            jobs = [replace(j, at=a, end=z) for j, (a, z) in zip(jobs, place)]
        found = [some[0] for some in (ask(jobs) if jobs else ())]
        answers.extend(found)
        return found

    def holes(t: Test) -> list[Stretch]:
        return [s for s in t.outside if t.cutoff < s[0] and s[1] < t.end]

    def inside(t: Test, a: Test) -> bool:
        step = t.gap[1] - t.gap[0]
        return a.p_value <= LEVEL and t.cutoff - step <= a.cutoff and a.end <= t.end + step

    spells = list(spells)
    halves = [(t, (half,)) for t in spells if not holes(t) for m in [(t.cutoff + t.end) / 2]
              for half in ((m, t.end), (t.cutoff, m))]
    one = [(t, a) for (t, _), a in zip(halves, reply(halves)) if inside(t, a)]
    one += [(t, replace(t, end=s[0])) for t in spells for s in holes(t)[:1]]
    two = [(t, a, b) for (t, a), b in zip(one, reply([(t, _time_of([a])) for t, a in one]))
           if inside(t, b) and _two(a, b, opposite)]
    two = [(t, *sorted((again, b), key=lambda o: o.cutoff)) for (t, a, b), again in zip(
        two, reply([(t, _time_of([b])) for t, _, b in two]))
        if same_spell(a, again) and again.clear and b.clear and opposite(again, b) != _back_between(
            again, b)]
    apart = [(t, a, b) for t, a, b in two if _back_between(a, b)]
    usual = {id(a): o for (_, a, _), o in zip(apart, reply(
        [(t, _time_of([a, b])) for t, a, b in apart], [(a.end, b.cutoff) for _, a, b in apart]))}
    out: dict[int, list[Test]] = {}
    for t, a, b in two:
        between = usual.get(id(a))
        if between is None or not between.p_value <= LEVEL or opposite(between, a):
            out.setdefault(id(t), [replace(x, outside=tuple(sorted({
                *(s for s in t.outside if s not in holes(t)), *_time_of([y])})))
                for x, y in ((a, b), (b, a))])
    return out, answers


def _time_of(spells: Iterable[Test]) -> tuple[Stretch, ...]:
    return tuple(sorted((t.cutoff, t.end) for t in spells))


def other_groups(
    hits: Iterable[Test], jobs: Iterable[Job], ask: Ask) -> tuple[list[Test], list[Test]]:
    """The breaks of further groups, and all answers on the way there."""
    home = {(j.design, j.running, j.unit, k, g): j for j in jobs if j.design in ("within", "subset")
            for k in j.targets for g in (j.groups or (j.group,))}
    gone: dict[tuple[Job, str], list[str]] = {}
    new, answers = [], []
    for _ in range(ROUNDS):
        found: dict[tuple[Job, str], None] = {}
        for t in hits:
            job = home.get((t.design, t.running, t.unit, t.target, t.group))
            if job is not None:
                gone.setdefault((job, t.target), []).extend(t.moved or [t.group])
                found[job, t.target] = None
        left = []
        for job, k in found:
            groups = tuple(g for g in job.groups if g not in gone[job, k])
            if job.design == "subset":
                left.append(replace(job, targets=(k,), without=tuple(sorted(gone[job, k]))))
            elif groups:
                left.append(replace(job, targets=(k,), groups=groups))
        tests = [t for some in (ask(left) if left else ()) for t in some]
        answers += tests
        hits = [t for t in tests if t.clear]
        new += hits
        if not hits:
            break
    return new, answers
