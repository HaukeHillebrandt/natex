"""Was a number measured again, or only carried on?

Where nothing new is known, many tables repeat the number of the period before: the nine robots of
four quarters in a row were counted once and not four times. No test knows that. To it they are
four measurements without any scatter, beside which every step looks clear, and it happens on the
day on which somebody looked up the next number. A price or a rate that somebody sets stays the
same as well: its step is a cause to look at, and no effect.

What is measured anew may come out the same, too, if it is rounded or a small count, and nothing
stays nothing. So a series only counts as carried on if more than half of its steps are none at
all although the others are large. Then every number counts once, and a change needs as many of
them on both sides as any other one needs periods. The prices of eight shops are eight numbers, also
if their average never moves; one price that all eight of them show is one.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import ive
from scipy.stats import binom

from natex.sweep.beside import _rows
from natex.sweep.breaks import LAST
from natex.sweep.columns import ColumnTable, Variable
from natex.sweep.derived import _step
from natex.sweep.designs import SPELL
from natex.sweep.findings import Check, Finding
from natex.words import format_number

CARRIED = "measured again"
BY_CHANCE = 0.001  # how often as many values that are measured anew would come out the same
ROUGHER = (125, 25, 5, 2)  # eighths, quarters, halves and fifths: steps that are no power of ten
DAY = 1 / 365


def _rounded_to(y: np.ndarray, moves: int) -> float:
    """The step of a scale: one tenth, or one half if the values have moved so often between halves
    that it is no accident. A price that went from 50 to 75 says nothing of a scale of 25, and one
    that went from 10 to 20 nothing of a scale of 10: people like round numbers."""
    step = _step(y)
    if step == 0 or moves <= LAST:
        return min(step, 1.0)
    n = np.unique(np.round(y[y != 0] / step))
    return step * next((k for k in ROUGHER if k ** -float(moves) <= 0.01 and not (n % k).any()), 1)


def readings(y: np.ndarray, top: float | None = None, at: int | None = None) -> np.ndarray | None:
    """Which values are numbers of their own, if most only repeat the one before. None: the series
    is measured in every period, as far as one can see. ``top``: the largest value that there can
    be. ``at``: the first value after the change, whose step says nothing about the others."""
    step = np.diff(y)
    same = np.abs(step) <= 1e-9 * np.abs(y[1:])
    asked = ~(same & ((y[1:] == 0) | (y[1:] == top)))  # nothing stays nothing, and all stays all
    if at is not None:
        asked[at - 1] = False
    n, again = int(asked.sum()), int((asked & same).sum())
    moves = np.abs(step[asked & ~same])
    usual = np.median(moves) if moves.size else np.ptp(y)
    if 2 * again <= n or usual == 0:
        return None
    unit = _rounded_to(y, moves.size)
    chance = unit / usual
    if unit >= 1 and y.min() >= 0:  # two counts that are both about 9 are equal in 1 of 11 cases
        chance = max(chance, float(ive(0, 2 * y[1:][asked]).mean()))
    if binom.sf(again - 1, n, min(chance, 1.0)) > BY_CHANCE:
        return None
    return np.r_[True, ~same]


def _in_the_table(v: Variable, y: np.ndarray) -> np.ndarray:
    """Values as they are printed: dollars, unless the table itself holds their logarithm, and the
    two numbers that a yes/no column stands for."""
    for no, yes in v.pairs.values():
        return no + y * (yes - no)
    return y if v.transform != "log10" else np.array([float(f"{x:.9g}") for x in 10**y])


def _different(period: np.ndarray, y: np.ndarray, unit: np.ndarray, side: np.ndarray) -> int:
    """How many numbers there are in the periods of one ``side``: for every unit its first one and
    each that is not the one before. What several units show at the same time is one number."""
    rows = side[period]
    each = pd.Series(y[rows]).groupby([unit[rows], period[rows]]).mean()  # sorted by both
    last = each.groupby(level=0).shift().to_numpy()
    new = ~(np.abs(each.to_numpy() - last) <= 1e-9 * np.abs(last))
    when = each.index.get_level_values(1).to_numpy()[new]
    return len({(k, f"{q:.9g}") for k, q in zip(when, each.to_numpy()[new])})


def _follow_each_other(when: np.ndarray, y: np.ndarray) -> bool:
    """Are these periods, such as quarters of which some are missing, and not the days on which
    something happened to appear? Then most gaps are one step long. Where more of them are missing
    the gaps are several whole steps long, which those of things are as well if only the month is
    known in which each of them appeared. But what is carried on does not come back after another
    number, as the usual price of things does."""
    gaps = np.diff(when)
    if not gaps.size:
        return False
    steps = gaps / np.median(gaps[gaps < 1.2 * gaps.min()])
    one = np.abs(gaps / np.median(gaps) - 1) < 0.2
    whole = np.abs(steps - np.round(steps)) < 0.1  # any two days are whole days apart
    if one.mean() >= 0.75:
        return True
    moves = np.count_nonzero(np.abs(np.diff(y)) > 1e-9 * np.abs(y[1:]))
    return bool(gaps.min() > 2 * DAY and whole.mean() >= 0.75
                and len({f"{q:.9g}" for q in y}) == 1 + moves)


def counted_once(table: ColumnTable, f: Finding) -> Check | None:
    """Where the numbers of a series are carried on: are there enough of them on both sides of the
    date, or within and beside the time that was different? (A whole number that seldom moves in a
    series of 30 periods or more is a matter of :mod:`natex.sweep.stocks`.) Things that appear on
    any day, such as products, have a number each: none of them is carried on."""
    t = f.test
    if t.design not in ("its", "did") or t.kind not in ("jump", SPELL) or t.target not in table:
        return None
    v, (x, each, unit) = table[t.target], _rows(table, t, units=True)
    when, row = np.unique(x, return_inverse=True)
    y = _in_the_table(v, np.bincount(row, each) / np.bincount(row))
    if table.panel is None and table.series is None and not _follow_each_other(when, y):
        return None
    at = int(np.searchsorted(when, t.cutoff - 1e-9))
    top = 1.0 if v.kind == "binary" and not v.pairs else v.top  # a share of the rows
    new = readings(y, top, at) if 0 < at < when.size else None
    if new is None:
        return None
    if t.kind == SPELL:
        inside = (when >= t.cutoff - 1e-9) & (when < t.end - 1e-9)
        sides = ((inside, 2, "at that time"), (~inside, LAST + 1, "before and after it"))
    else:
        # a group is compared with the others in all periods, a series with itself near the date
        every = not {"series", "adoption"}.isdisjoint(f.evidence)
        near = np.abs(when - t.cutoff) < (np.inf if every else f.effect.bandwidth)
        before = when < f.evidence.get("climb", (t.cutoff,))[0] - 1e-9
        sides = ((near & before, LAST + 1, "before that date"),
                 (near & (when >= t.cutoff - 1e-9), LAST + 1, "after that date"))
    counts = [_different(row, _in_the_table(v, each), unit, side) for side, _, _ in sides]
    for (side, few, where), n in zip(sides, counts):
        if n < few:
            number, k = format_number(float(y[side][0])), int(side.sum())
            what = (f"there is one number only, {number}" if k == 1 else
                    f"one and the same number, {number}, stands in {k} periods" if n == 1 else
                    f"only {n} numbers stand in {k} periods")
            return Check(CARRIED, False, (
                f"{where} {what}: most numbers of this series are carried on from one period to "
                "the next, or set, and each of them counts once"), decisive=True)
    return Check(CARRIED, True, (
        "most numbers of this series are carried on from one period to the next, but there are "
        f"{counts[0]} of them {sides[0][2]} and {counts[1]} {sides[1][2]}"))
