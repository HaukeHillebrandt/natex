"""Whole numbers that seldom move: open adverts, staff, branches.

An office has twelve open adverts, and the next day it has twelve again. Two hundred such days are
not two hundred observations. What can be counted are the moves, and a series that moves by two or
three now and then has a largest move somewhere. So a break of such a series is compared with its
other moves. It stands out in two ways: one step is far larger than every other one (the merger of
two firms), or the moves pile up there (the banks that failed in December 1930 went in steps of two
to seven, but within weeks).
"""

from __future__ import annotations

import numpy as np

from natex.sweep.columns import ColumnTable
from natex.sweep.derived import raw
from natex.sweep.designs import Test
from natex.sweep.findings import USUAL, Check

RARELY = 0.5  # of the steps are zero, or more: the number mostly stays the same
FEW = 4.5  # units of one: such a number moves by that without any reason
FAR = 6.3  # times the next largest step: one of them is always the largest (see ``spells``)
WIDTHS = (1, 3, 7, 15, 30)  # steps in a row that may belong to one event


def more_than_its_usual_steps(table: ColumnTable, t: Test, effect, rng: np.random.Generator
                              ) -> Check | None:
    """``effect`` is the change that the finding tells."""
    found = _steps(table, t) if t.kind == "jump" and t.target in table else None
    if found is None:
        return None
    when, s = found
    low, high = min(t.cutoff_ci[0], t.gap[0]), max(t.cutoff_ci[1], t.gap[1])
    here = (when >= low - 1e-9) & (when <= high + 1e-9)
    here[min(np.searchsorted(when, t.cutoff - 1e-9), s.size - 1)] = True
    largest = float(np.abs(s[here]).max())
    others = np.abs(s[~here])
    size = float(abs(raw_change(table, t, effect)))
    far = bool((others > 0).any()) and largest >= FAR * others.max()
    if far and size > FEW or not far and _piled_up(s, here, rng) > FEW:
        return Check(USUAL, True, f"the number moved on {int((s != 0).sum())} of {s.size} occasions,"
                     " and " + (f"no other step is nearly as large as this one ({largest:,.0f})"
                                if far else "never so much within a short time"))
    as_large = int((others >= largest).sum())
    return Check(USUAL, False, f"the number stays the same most of the time and moved on "
                 f"{int((s != 0).sum())} of {s.size} occasions; " + (
                     f"{as_large} of the other steps {'is' if as_large == 1 else 'are'} as large as "
                     f"the one here ({largest:,.0f})" if as_large else
                     f"the step here is {largest:,.0f}, and the next largest is {others.max():,.0f}"
                     if (others > 0).any() else f"this one is its only step ({largest:,.0f})"))


def raw_change(table: ColumnTable, t: Test, effect) -> float:
    """The change in units of the table, also of a column that is compared in logarithms."""
    v = table[t.target]
    times = 1.0 if t.design == "its" else float(_units(table, t))
    if v.transform == "log10":
        return times * (10.0**effect.right - 10.0**effect.left)
    return times * effect.estimate


def _units(table: ColumnTable, t: Test) -> int:
    """How many units of the panel are in the group."""
    unit = table.units[table.panel.unit]
    return np.unique(unit[(table[t.group].values == 1) & (unit >= 0)]).size


def _steps(table: ColumnTable, t: Test) -> tuple[np.ndarray, np.ndarray] | None:
    """The dates and the steps of the series, or of a few units together, if it is such a number."""
    x, y = table[t.running].values, raw(table[t.target])
    if t.design == "its" and table.series is not None and table[t.running].key == table.series:
        rows = np.isfinite(x) & np.isfinite(y)
    elif t.design == "did" and table.periods(t.running):
        rows = np.isfinite(x) & np.isfinite(y) & (table[t.group].values == 1)
    else:
        return None
    if rows.sum() < 30:
        return None
    when, period = np.unique(x[rows], return_inverse=True)
    there, total = np.bincount(period), np.bincount(period, y[rows])
    when, total = when[there == there.max()], total[there == there.max()]
    whole = np.round(total)
    if when.size < 30 or np.abs(total - whole).max() > 1e-6 * max(1.0, np.abs(total).max()):
        return None
    s = np.diff(whole)
    return (when[1:], s) if s.any() and np.mean(s == 0) >= RARELY else None


def _piled_up(s: np.ndarray, here: np.ndarray, rng: np.random.Generator, rounds: int = 999
              ) -> float:
    """What the moves around the break add up to, if that is more than the same moves add up to
    anywhere when they come in any order, otherwise 0. Asked for every number of steps in a row by
    itself: the largest single step is there in every order. A fall that takes two weeks is no
    smaller for that, though two lines that meet in the middle of it leave little between them."""
    s = s - s.mean()
    widths = [w for w in WIDTHS if w <= s.size // 4]

    def most(s: np.ndarray, w: int, where: np.ndarray | slice = slice(None)) -> float:
        total = np.concatenate([[0.0], np.cumsum(s)])
        return float(np.abs(total[w:] - total[:-w])[where].max())

    seen = np.array([most(s, w, np.convolve(here, np.ones(w), "valid") > 0.5) for w in widths])
    as_much = np.zeros(len(widths))
    for _ in range(rounds):
        mixed = rng.permutation(s)
        as_much += np.array([most(mixed, w) for w in widths]) >= seen - 1e-9
    clear = (1 + as_much) / (rounds + 1) <= 0.01 / len(widths)
    return float(seen[clear].max(initial=0.0))
