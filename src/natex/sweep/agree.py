"""Do two columns that have nothing to do with each other break at the same place?

A search looks at thousands of places. The best one is somewhere, also where nothing happened, so
a break that is only just clear may be luck. Luck picks a place for every column by itself. Where
deaths in cars and suicides both jump on the 21st birthday, and the scatter of the one says nothing
about the scatter of the other, luck would have had to strike twice at one point.

Columns that share their scatter say the same thing twice: deaths in cars are a part of all deaths.
So the second column is asked at that place without what it shares with the first one. How much that
is, is read off neighbouring places, where neither a curve nor the break plays a part.

Two columns of cells that are filled in from one day on are no luck either. But what they have in
common is the person who keeps the table, so they say nothing for a third column that changes then.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import replace

import numpy as np

from natex.data.records import nobody_knows
from natex.sweep.columns import ColumnTable
from natex.sweep.designs import LEVEL, Test, part_of

DESIGNS = ("rd", "within", "corner", "its", "did")  # one series of averages per column
TRIED = 6  # so many pairs of columns are tried
FEWEST = 12  # neighbouring places that tell what two columns share


def shared(x: np.ndarray, a: np.ndarray, b: np.ndarray, c: float) -> float:
    """By how much ``b`` moves with ``a`` from one value of ``x`` to the next, per unit of ``a``.

    Each average is held against those on both sides of it, never across ``c``: so a smooth curve
    and a jump at ``c`` do not count. NaN where too few values tell."""
    ok = np.isfinite(x) & np.isfinite(a) & np.isfinite(b)
    at, where, n = np.unique(x[ok], return_inverse=True, return_counts=True)
    means = [np.bincount(where, v[ok]) / n for v in (a, b)]
    inside = (at[:-2] >= c) | (at[2:] < c)
    u, v = (m[1:-1][inside] - (m[:-2][inside] + m[2:][inside]) / 2 for m in means)
    return float(u @ v / (u @ u)) if u.size >= FEWEST and u @ u > 0 else np.nan


def second_column(
    table: ColumnTable, members: Sequence[Test], ask: Callable[[ColumnTable, Test], Test],
    enough: float, clear: float,
) -> tuple[str, str, float] | None:
    """Two columns whose breaks at one place cannot both be luck, and the p-value of the second.

    ``members`` are the breaks of one event. One of two columns was found by the search, and its
    q-value says how often luck finds so much anywhere. The other one is asked at that place only,
    once for each of the ``enough`` columns that might have joined in. Both together have to be as
    ``clear`` as a single break that nobody doubts."""
    best: dict[str, Test] = {}
    for t in sorted(members, key=lambda t: t.p_value):
        if t.design in DESIGNS and t.target in table and t.clear and t.kind in ("jump", "kink"):
            y = table[t.target]
            if y.transform != "reported" and not nobody_knows(y.level):
                best.setdefault(y.source, t)
    some = sorted(best.values(), key=lambda t: t.q_value)
    pairs = [(a, b) for i, a in enumerate(some) for b in some[i + 1:]
             if (a.design, a.running, a.group, a.unit) == (b.design, b.running, b.group, b.unit)]
    for a, b in pairs[:TRIED]:
        rows = part_of(table, b)
        x, u, v = (rows[k].values for k in (b.running, a.target, b.target))
        mine = np.ones(x.size, bool) if b.group is None else rows[b.group].values == 1
        per = shared(x[mine], u[mine], v[mine], a.cutoff)
        if not np.isfinite(per):
            continue
        own = table[b.target].values - per * table[a.target].values
        again = ask(table.with_values(b.target, own, kind="numeric"), replace(b, cutoff=a.cutoff))
        if again.p_value <= LEVEL and a.q_value * min(1.0, enough * again.p_value) <= clear:
            return a.target, b.target, float(again.p_value)
    return None
