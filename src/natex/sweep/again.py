"""More than one break in a series: a crisis has a beginning and an end, two laws have two dates.

The scan can see two breaks at once (:mod:`natex.sweep.breaks`). From there the search goes on:

1. It looks on both sides of every break for another one, until nothing new turns up.
2. Every break gets the rows between its neighbours, and nothing else. What lies beyond the next
   break says nothing about this one; its size would be measured against the wrong level.
3. A place that was fixed in advance, by a rule or by a person, is asked about once more if the
   same series breaks elsewhere. Next to a jump at 70 no smooth curve fits, so a bend at 50 helps
   as well. Among the rows below 70 it has to show by itself, and a break that the one at 70 hid
   comes to light.

Breaks that lie so close together that they may be one are told as one.

A question about several groups is answered by the group that breaks most clearly, and one about
units that change together by the clearest set of them. Once that is known, the others are asked
again without it (``other_groups``): each region may have its limit, and a law comes in waves.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import replace

import numpy as np

from natex.sweep.designs import EVERYWHERE, Job, Test

AGAIN = ("rd", "within", "its", "did", "density", "arrivals")  # searched along one axis
ROUNDS = 5  # so often the search goes on between the breaks it has found
Stretch = tuple[float, float]


def series_of(t: Test) -> tuple:
    return t.running, t.group, t.target, t.label if t.design == "feast" else None


def place_of(t: Test) -> Stretch:
    """From where to where the break may lie."""
    return min(t.cutoff_ci[0], t.gap[0]), max(t.cutoff_ci[1], t.gap[1])


def beyond(t: Test, o: Test) -> bool:
    """Is ``o`` a break at one of the ends of the stretch in which ``t`` is measured?"""
    return t.between is not None and not t.between[0] < o.cutoff <= t.between[1]


def companions(a: Test, b: Test) -> bool:
    """Were these two breaks found together, each beyond the stretch of the other?"""
    return a.kind == b.kind and beyond(a, b) and beyond(b, a)


def _best(hits: list[Test]) -> list[Test]:
    """The clearest of some breaks of one series, or both breaks of its pair: a pair that is
    clear says more than the single break that stands for it."""
    lead = min(hits, key=lambda t: t.p_value)
    pair = [t for t in hits if t.kind == lead.kind and any(companions(t, o) for o in hits)]
    return pair or [lead]


def clearest(hits: Iterable[Test]) -> dict[tuple, list[Test]]:
    """The clearest break of every series, or its clearest pair of breaks."""
    of: dict[tuple, list[Test]] = {}
    for t in hits:
        of.setdefault(series_of(t), []).append(t)
    return {key: _best(mine) for key, mine in of.items()}


def neighbours(c: float, breaks: Iterable[Test]) -> Stretch | None:
    """The stretch around ``c`` that ends where the series breaks next on both sides; None if
    it breaks nowhere else, or so close by that it may be the same break. Where a trend bends is
    seldom known well, and little is wrong just beyond: such a stretch ends at the best guess."""
    first, last = EVERYWHERE
    for o in breaks:
        lo, hi = place_of(o)
        if o.cutoff < c and hi < c:
            first = max(first, o.cutoff if o.kind == "kink" else hi)
        elif o.cutoff > c and lo >= c:
            last = min(last, o.cutoff if o.kind == "kink" else lo)
    return None if np.isinf(first) and np.isinf(last) else (first, last)


def in_stretches(job: Job, breaks: dict[tuple, list[Test]]) -> list[Job]:
    """A job at one place, with those of its targets on their own that break elsewhere."""
    parts: dict[Stretch | None, list[str]] = {}
    for k in job.targets:
        mine = breaks.get((job.running, job.group, k, None), ())
        parts.setdefault(neighbours(job.at, mine), []).append(k)
    return [replace(job, targets=tuple(keys), between=part) for part, keys in parts.items()]


def _stretches(breaks: list[Test]) -> list[Stretch]:
    """What lies between the breaks of a series, and before and after them."""
    places = sorted(place_of(t) for t in breaks)
    return [(a, b) for a, b in zip((-np.inf, *(hi for _, hi in places)),
                                   (*(lo for lo, _ in places), np.inf)) if a < b]


def look_again(
    told: Sequence[Test], doubtful: Sequence[Test], ask: Callable[[list[Job]], list[Test]],
    rounds: int = ROUNDS,
) -> tuple[dict[int, Test], list[Test], list[Test]]:
    """Every further break of the series in which one is known.

    ``told`` are the breaks known by now, ``doubtful`` the answers at places fixed in advance that
    are no yes, or that a break elsewhere may have caused. ``ask`` runs jobs and says which
    answers are clear. With no ``rounds`` nothing is searched. Returns what has become of the old
    answers (id -> new one), the new breaks and all new answers.
    """
    breaks: dict[tuple, list[Test]] = {}
    for t in told:
        if t.design in AGAIN and t.kind != "pile":
            breaks.setdefault(series_of(t), []).append(t)
    old = {id(t) for t in told}
    asked, answers = set(), []
    for _ in range(rounds):
        parts = {key: _stretches(mine) for key, mine in breaks.items()}
        jobs = [Job(t.design, t.running, (t.target,), t.group, t.unit, between=part)
                for key, some in parts.items() for t in breaks[key][:1]
                for part in some if (key, part) not in asked]
        asked |= {(key, part) for key, some in parts.items() for part in some}
        tests = ask(jobs) if jobs else []
        answers += tests
        found: dict[tuple, list[Test]] = {}
        for t in tests:
            if t.clear:
                part = next(p for p in parts[series_of(t)] if p[0] < t.cutoff <= p[1])
                found.setdefault((series_of(t), part), []).append(t)
        if not found:
            break
        for (key, _), hits in found.items():
            breaks[key] += _best(hits)
    now = {id(t): replace(t, between=neighbours(t.cutoff, mine))
           for mine in breaks.values() for t in mine}
    again = {}
    for t in doubtful:
        if t.design in AGAIN and t.kind != "pile" and np.isfinite(t.cutoff):
            part = neighbours(t.cutoff, breaks.get(series_of(t), ()))
            if part is not None:
                job = Job(t.design, t.running, (t.target,), t.group, t.unit, t.cutoff, t.label,
                          named=np.isfinite(t.named), between=part)
                again[id(t)] = t.kind, job
    for (i, (kind, _)), t in zip(again.items(), _one_by_one(ask, again)):
        now[i] = t
    new = [now[id(t)] for mine in breaks.values() for t in mine if id(t) not in old]
    return now, new, answers


def other_groups(
    hits: Iterable[Test], jobs: Iterable[Job], ask: Callable[[list[Job]], list[Test]],
) -> tuple[list[Test], list[Test]]:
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
        tests = ask(left) if left else []
        answers += tests
        hits = [t for t in tests if t.clear]
        new += hits
        if not hits:
            break
    return new, answers


def _one_by_one(ask, again: dict[int, tuple[str, Job]]) -> list[Test]:
    """The answers of the kind that is wanted, in the order of the jobs."""
    jobs = [job for _, job in again.values()]
    kinds = [kind for kind, _ in again.values()]
    found = {(t.design, t.running, t.group, t.target, t.kind, t.label, t.between): t
             for t in ask(list(dict.fromkeys(jobs)))} if jobs else {}
    return [found[j.design, j.running, j.group, j.targets[0], k, j.label, j.between]
            for j, k in zip(jobs, kinds)]
