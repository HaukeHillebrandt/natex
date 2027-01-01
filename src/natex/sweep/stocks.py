"""Whole numbers that seldom move: open adverts, staff, branches.

An office has twelve open adverts, and the next day it has twelve again. Two hundred such days are
not two hundred observations. What can be counted are the moves, and a series that moves by two or
three now and then has a largest move somewhere. So a break of such a series is compared with its
other moves. It stands out in two ways: one step is far larger than every other one (the merger of
two firms), or the moves pile up there (the banks that failed in December 1930 went in steps of two
to seven, but within weeks). A change that ends again has two such places, its start and its end.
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
    found = _steps(table, t) if t.kind in ("jump", "spell") and t.target in table else None
    if found is None or t.kind == "spell" and not _stays(found[1]):
        return None
    when, s = found
    low, high = min(t.cutoff_ci[0], t.gap[0]), max(t.cutoff_ci[1], t.gap[1])
    here = (when >= low - 1e-9) & (when <= high + 1e-9)
    here[_step_at(when, t.cutoff)] = True
    places, widest = [here], max(WIDTHS)
    if t.kind == "spell":
        places.append(np.arange(s.size) == _step_at(when, t.end))
        widest = max(1, _step_at(when, t.end) - _step_at(when, t.cutoff))
    largest = min(float(np.abs(s[at]).max()) for at in places)
    others = np.abs(s[~np.any(places, axis=0)])
    size = float(abs(raw_change(table, t, effect)))
    far = bool((others > 0).any()) and largest >= FAR * others.max()
    if far and size > FEW or not far and min(
            _piled_up(s, at, rng, widest) for at in places) > FEW:
        return Check(USUAL, True, f"the number moved on {int((s != 0).sum())} of {s.size} "
                     "occasions, and " + (f"no other step is nearly as large as this one "
                                          f"({largest:,.0f})"
                                if far else "never so much within a short time"))
    as_large = int((others >= largest).sum())
    one = "the step here" if t.kind == "jump" else "the smaller step at its start or end"
    return Check(USUAL, False, f"the number stays the same most of the time and moved on "
                 f"{int((s != 0).sum())} of {s.size} occasions; " + (
                     "not at this date" if largest == 0 else
                     f"{as_large} of the other steps {'is' if as_large == 1 else 'are'} as large "
                     f"as {one.replace('step', 'one')} ({largest:,.0f})" if as_large else
                     f"{one} is {largest:,.0f}, and the next largest is {others.max():,.0f}"
                     if (others > 0).any() else "there is no other step to compare with the "
                     f"{largest:,.0f} here"))


def _step_at(when: np.ndarray, x: float) -> int:
    return min(int(np.searchsorted(when, x - 1e-9)), when.size - 1)


def _stays(s: np.ndarray) -> bool:
    """Does the number stay where it has moved to? What happens on a day is counted anew on the
    next one, and goes back at once: one outage, and none again."""
    return float(s[1:] @ s[:-1]) > -0.25 * float(s @ s)


def raw_change(table: ColumnTable, t: Test, effect) -> float:
    """The change in units of the table, also of a column that is compared in logarithms."""
    v = table[t.target]
    times = 1.0 if t.design == "its" else float(_units(table, t))
    if v.transform == "log10":
        return times * (10.0**effect.right - 10.0**effect.left)
    return times * effect.estimate


def _units(table: ColumnTable, t: Test) -> int:
    """How many units of the group have rows on both sides of the break."""
    x, _, unit = _rows(table, t)
    return max(1, np.intersect1d(unit[x < t.cutoff - 1e-9], unit[x > t.cutoff + 1e-9]).size)


def _rows(table: ColumnTable, t: Test) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Date, number and unit of the rows of the series or group, unit by unit. Of units that have
    the same numbers on the same dates (the adverts of a town, and those of its only office) one
    counts."""
    x, y = table[t.running].values, raw(table[t.target])
    rows = np.isfinite(x) & np.isfinite(y)
    unit = np.zeros(table.n, dtype=int)
    if t.design == "did":
        unit = table.units[table.panel.unit]
        rows &= (table[t.group].values == 1) & (unit >= 0)
    order = np.flatnonzero(rows)[np.lexsort((x[rows], unit[rows]))]
    x, y, unit = x[order], y[order], unit[order]
    own = {}
    for part in np.split(np.arange(x.size), np.flatnonzero(np.diff(unit)) + 1):
        own.setdefault((x[part].tobytes(), y[part].tobytes()), part)
    keep = np.sort(np.concatenate(list(own.values())))
    return x[keep], y[keep], unit[keep]


def _steps(table: ColumnTable, t: Test) -> tuple[np.ndarray, np.ndarray] | None:
    """The dates and the steps of the series, or of a few units together, if it is such a number.
    Each unit is followed by itself: that one of them is new, or gone, is no step."""
    if not (t.design == "its" and table.series is not None and table[t.running].key == table.series
            or t.design == "did" and table.periods(t.running)):
        return None
    x, y, unit = _rows(table, t)
    if x.size < 30 or np.abs(y - np.round(y)).max() > 1e-6 * max(1.0, np.abs(y).max()):
        return None
    same = (unit[1:] == unit[:-1]) & (x[1:] > x[:-1])
    when, period = np.unique(x[1:][same], return_inverse=True)
    if when.size < 29:
        return None
    s = np.bincount(period, np.diff(np.round(y))[same])
    return (when, s) if s.any() and np.mean(s == 0) >= RARELY else None


def _piled_up(s: np.ndarray, here: np.ndarray, rng: np.random.Generator,
              widest: int = WIDTHS[-1], rounds: int = 999) -> float:
    """What the moves around the break add up to, if that is more than the same moves add up to
    anywhere when they come in any order, otherwise 0. Asked for every number of steps in a row by
    itself: the largest single step is there in every order. A fall that takes two weeks is no
    smaller for that, though two lines that meet in the middle of it leave little between them."""
    s = s - s.mean()
    widths = [w for w in WIDTHS if w <= min(s.size // 4, widest)]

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
