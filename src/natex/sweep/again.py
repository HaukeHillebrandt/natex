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
that ended, its first days or a level that takes its time to return, is no second one.

Two lockdowns are alike. Each of them is noise to the other one, so neither is clear, and nothing
says where to look again; or a pair of bends seems to last. So where no change that ended is
clear, the series is asked without the time of the best one (``hide_each_other``).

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
ROUNDS = 5  # so often the search goes on between the breaks it has found
CLEARER = 6.0  # BIC points (20 times as likely) by which another place or shape must win
MOST_SPELLS = 4  # of one series that hide each other; what happens more often is no event
APART = 3.5  # periods: two breaks that are nearer are not looked for, as no line fits in between
Stretch = tuple[float, float]
Rows = tuple[Stretch | None, tuple[Stretch, ...]]  # which count: ``between`` and ``outside``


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
    return [t for t in hits if t is spell or t.kind == SPELL and (spell.cutoff, spell.end) in
            t.outside]  # the others hid it, and it hid them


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


def _odd(o: Test, lasting: float) -> bool:
    """Do a few periods stand out by so much that they describe their series better by far than
    what is ``lasting``, though nobody can say that they are an event? Where only the averages are
    known, one odd month may be noise. A longer stretch has two ends that are looked for as such."""
    few = o.end - o.cutoff < APART * (o.gap[1] - o.gap[0])
    return o.kind == SPELL and not o.clear and few and o.gain > lasting + CLEARER


def strays(clear: Iterable[Test], spells: Iterable[Test]) -> dict[tuple, Test]:
    """The ``_odd`` periods of every series in which something is clear. They say nothing about
    what lasts, and must not make it look larger."""
    best = {key: max(t.gain for t in mine) for key, mine in _by_series(clear).items()}
    out: dict[tuple, Test] = {}
    for o in spells:
        key = series_of(o)
        if _odd(o, best.get(key, np.inf)) and not (key in out and out[key].gain >= o.gain):
            out[key] = o
    return out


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
        self.quiet += t.outside

    def _left_out(self, part: Stretch | None) -> list[Stretch]:
        """The time in this stretch of everything that ended again."""
        first, last = part or EVERYWHERE
        return [(a, b) for a, b in sorted({(t.cutoff, t.end) for t in self.spells} | {*self.quiet})
                if b > first and a <= last]

    def rows_for(self, t: Test) -> Rows:
        """Which rows count for this change, or for one at the same place."""
        return self.rows(t.cutoff, t.end if t.kind == SPELL else None)

    def rows(self, first: float, end: float | None = None) -> Rows:
        """Which rows count for a break at ``first``, or for a change from there up to ``end``.
        What shares its time with that is a part of it, unless it lies in the middle."""
        part = neighbours(first, self.breaks, end)
        return part, tuple((a, b) for a, b in self._left_out(part) if end is None or b <= first or
                           a >= end or first < a and b < end)

    def questions(self) -> list[Rows]:
        """The rows in which something else may show, now that all of this is known."""
        parts = _stretches(self.breaks) if self.breaks else [None]
        asked = [(part, tuple(self._left_out(part))) for part in parts]
        return [rows for rows in asked if rows != (None, ())]

    def learn(self, answers: list[Test], opposite: Callable[[Test, Test], bool]) -> bool:
        """Take in the answers to one question. Is there anything new?

        A second change that ended again is one if the series was back in between for as long as
        the shorter one lasted. What is nearer is left of the first one. But a change that spans
        the first one and goes in the ``opposite`` direction is the event itself: the level
        between two lockdowns is no drop, it is as usual."""
        clear = [t for t in answers if t.clear]
        if odd := strays(clear, answers):
            self.quiet += [(o.cutoff, o.end) for o in odd.values()]
            return True
        story = best_story(clear)
        for t in [t for t in story if t.kind == SPELL]:
            near = [o for o in self.spells if not _back_between(t, o)]
            if not all(o.label is None and t.cutoff < o.cutoff and o.end < t.end and opposite(t, o)
                       for o in near):
                return False
            self.spells = [o for o in self.spells if not any(o is q for q in near)]
            self.quiet += [(o.cutoff, o.end) for o in near]
        for t in story:
            self.add(t)
        return bool(story)


def _back_between(a: Test, b: Test) -> bool:
    """Was the series back between two temporary changes for as long as the shorter one?"""
    between = max(a.cutoff, b.cutoff) - min(a.end, b.end)  # negative where they overlap
    return between >= min(a.end - a.cutoff, b.end - b.cutoff) - 1e-9


def in_stretches(job: Job, known: dict[tuple, Known]) -> list[Job]:
    """A job at one place, with those of its targets on their own that change elsewhere."""
    parts: dict[Rows, list[str]] = {}
    for k in job.targets:
        mine = known.get((job.running, job.group, k, None))
        parts.setdefault((None, ()) if mine is None else mine.rows(job.at, job.end), []).append(k)
    return [replace(job, targets=tuple(keys), between=part, outside=out)
            for (part, out), keys in parts.items()]


# ---------------------------------------------------------------------------------------
# asking again
# ---------------------------------------------------------------------------------------


Ask = Callable[[list[Job]], list[list[Test]]]  # the answers to every job, and which are clear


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
        replies = said(ask(list(jobs.values()))) if jobs else ()
        if not any([known[key].learn(tests, opposite) for (key, _), tests in zip(jobs, replies)]):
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
    for k, t in kept:
        now[id(t)] = replace(t, **dict(zip(("between", "outside"), k.rows_for(t))))
    now |= {i: None for i in old - now.keys() if any(
        id(t) == i and t.design in AGAIN and t.kind != "pile" for t in told)}
    again = [(t, rows) for t in doubtful
             if t.design in AGAIN and t.kind != "pile" and np.isfinite(t.cutoff)
             and series_of(t) in known
             for rows in [known[series_of(t)].rows_for(t)]
             if rows != (None, ()) and (id(t) not in old or set(rows[1]) - set(t.outside))]
    for (t, _), a in zip(again, _asked_there(again, ask)):
        now[id(t)] = a
    return now, [now[id(t)] for _, t in kept if id(t) not in old], answers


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
            near = [o for o in chains[k] if not _back_between(t, o)]
            if t.p_value < 1 and not near:
                chains[k].append(t)
                grows.append(k)
            elif t.p_value <= LEVEL and len(chains[k]) == 1 and t.cutoff < near[0].cutoff and (
                    near[0].end < t.end) and opposite(t, near[0]):
                chains[k] = [t]  # what stood out was the usual level between two changes
    for some in chains.values():
        while len(some) > 1 and not some[-1].p_value <= LEVEL:
            some.pop()
    chains = {k: some for k, some in chains.items() if len(some) > 1 or some[0] is not first[k]}
    # the last one was found without the others, and now they are asked for in the same way
    rest = [(k, i) for k, some in chains.items() for i in range(len(some) - 1)]
    for (k, i), t in zip(rest, best([(k, chains[k][:i] + chains[k][i + 1:]) for k, i in rest])):
        chains[k][i] = t if same_spell(t, chains[k][i]) else replace(chains[k][i], p_value=1.0)
    p = np.array([max((t.p_value for t in chains.get(k, ())), default=1.0) for k in first])
    q = benjamini_hochberg(p, np.array([t.design for t in first.values()]))
    out = [replace(t, p_value=float(at), q_value=float(v), level=level, outside=tuple(sorted({
        *_time_of([o for o in chains[k] if o is not t]),
        *(s for s in t.outside if t.cutoff < s[0] and s[1] < t.end)})))
        for k, at, v in zip(first, p, q) for t in chains.get(k, ())]
    return [t for t in out if t.clear], answers + out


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
