"""Breaks of one series that lie next to each other are one story.

A rise that takes two months gives two hits, one in each, and what happened for a while gives one at
its start and one at its end. Nobody can tell apart what lies so close together.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import replace

import numpy as np

from natex.sweep.breaks import bin_series
from natex.sweep.columns import ColumnTable
from natex.sweep.designs import Test
from natex.sweep.findings import Finding
from natex.sweep.spells import SPELL

CLOSE = 5  # averages of a series between two of its breaks, at most
AGES = 1.0  # years after which another change is another event, however few values lie between
ORDER = {"strong": 0, "moderate": 1, "weak": 2}


def _spans(t: Test) -> list[tuple[float, float]]:
    """Where a break may lie: the interval of its date. What lasts for a while has two ends."""
    if t.kind == SPELL:
        return [(t.cutoff, t.cutoff), (t.end, t.end)]
    return [(min(t.cutoff_ci[0], t.cutoff), max(t.cutoff_ci[1], t.cutoff))]


def one_story(table: ColumnTable, findings: list[Finding]) -> list[Finding]:
    """The clearest of the breaks of one series that lie next to each other is told, and the others
    are named beside it. What somebody asked for by name is always told."""
    told: list[Finding] = []
    gone: set[int] = set()
    for f in sorted(findings, key=lambda f: (ORDER.get(f.grade, 3), f.test.p_value)):
        t = f.test
        if (
            t.design not in ("its", "did", "arrivals")
            or np.isfinite(t.named)
            or t.label is not None
        ):
            continue
        home = next(
            (
                g
                for g in told
                if (g.test.running, g.test.target, g.test.group, g.test.unit)
                == (t.running, t.target, t.group, t.unit)
                and _next_to(table, g.test, t)
            ),
            None,
        )
        if home is None:
            told.append(f)
        else:
            home.also = list(dict.fromkeys([*home.also, f.headline, *f.also]))
            gone.add(id(f))
    left = [f for f in findings if id(f) not in gone]
    same = mirrored(table, left, lambda f: f.test)
    return [f for f in left if id(f) not in same]


def mirrored(table: ColumnTable, items: Sequence, test: Callable) -> set[int]:
    """Of two yes/no columns that move together at one date both are asked about: who works among
    mothers, and who is a mother among those who work. That is one answer, and the column whose
    share stays what it was says who they are. The ``id`` of every item that tells it the other
    way round; ``test(item)`` is what was asked."""
    asked = [(f, t) for f in items if (t := test(f)) is not None and t.design == "did"]
    out = set()
    for i, (f, a) in enumerate(asked):
        for g, b in asked[:i]:
            if (a.running, a.group, a.target) == (b.running, b.target, b.group) and (
                    a.kind == b.kind) and _next_to(table, a, replace(b, target=a.target,
                                                                     group=a.group)):
                moved = [_own_step(table, a.running, k, a.cutoff) for k in (a.target, a.group)]
                out.add(id(f if moved[0] < moved[1] else g))
    return out


def _own_step(table: ColumnTable, running: str, key: str, c: float) -> float:
    """How much the share of a yes/no column among all rows changes at a date."""
    x, y = table[running].values, table[key].values
    ok = np.isfinite(x) & np.isfinite(y)
    left, right = ok & (x < c), ok & (x >= c)
    return abs(float(y[right].mean() - y[left].mean())) if left.any() and right.any() else 0.0


def _next_to(table: ColumnTable, a: Test, b: Test) -> bool:
    x = table[a.running].values
    use, longest = np.isfinite(x), AGES if table[a.running].kind == "time" else np.inf
    if a.target in table:
        use &= np.isfinite(table[a.target].values)
    if a.group is not None:
        use &= table[a.group].values == 1
    at = bin_series(x[use], periods=table.periods(a.running)).start
    # a rush that is over again is another event than what lasts, or than the next rush, unless
    # both have one date
    close = 1 if SPELL in (a.kind, b.kind) else CLOSE
    between = [(min(p[1], q[1]), max(p[0], q[0])) for p in _spans(a) for q in _spans(b)]
    return any(((at >= first) & (at < last)).sum() <= close and last - first <= longest
               for first, last in between)
