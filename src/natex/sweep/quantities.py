"""Numbers of several kinds in one column, and another column that says what each of them is.

Chips, shares and dollars stand below one another in "value", and "Units" tells them apart. Nobody
can average them or compare one with the other: where more dollars are written down from a day on,
the "value" jumps. Downloads with one such column are turned into one column for each quantity when
they are read (:func:`natex.data.shape.by_quantity`). Where that cannot be done, as with a low, a
middle and a high value in every row, each column of numbers is taken apart here.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy as np

from natex.data.parse import name_words
from natex.data.shape import _ANY_NUMBER, _QUANTITY, _UNIT, _unlike
from natex.sweep.derived import raw
from natex.words import all_of

if TYPE_CHECKING:
    from natex.sweep.columns import ColumnTable, Variable

OF_ITS_OWN = "says what each number is"  # why such a column makes no groups
# A hospital has units as well. These are units of measurement
_MEASURES = {
    "percent", "pct", "share", "ratio", "rate", "index", "score", "points", "number", "count",
    "persons", "people", "thousand", "thousands", "million", "millions", "billion", "billions",
    "usd", "eur", "gbp", "jpy", "cny", "dollar", "dollars", "euro", "euros", "g", "kg", "ton",
    "tons", "tonnes", "mm", "cm", "m", "km", "miles", "ha", "hectares", "acres", "l", "liters",
    "litres", "w", "kw", "mw", "gw", "wh", "kwh", "mwh", "gwh", "twh", "seconds", "minutes",
    "hours", "days", "weeks", "months", "years", "flop", "flops", "bytes", "gb", "tb", "tokens",
}


def _sizes(x: np.ndarray, ids: np.ndarray) -> np.ndarray:
    """The usual size of the numbers of every kind."""
    return np.array([np.median(np.abs(y)) for k in range(ids.max() + 1)
                     if (y := x[(ids == k) & np.isfinite(x) & (x != 0)]).size >= 5])


def _kinds(table: ColumnTable, column: str, ids: np.ndarray) -> list[Variable] | None:
    """The variables that hold another quantity for each value of ``column``; None if it says
    something else."""
    words = name_words(column)
    if not words & (_UNIT | _QUANTITY):
        return None
    numbers = [v for v in table.variables if v.kind == "numeric" and v.source != column]
    unlike = [v for v in numbers if _unlike(np.nan_to_num(raw(v)), ids)]
    if not words & _UNIT:
        return unlike or None
    names = {str(k) for k in table.categories[column] if k is not None}
    known = sum(bool(name_words(k) & _MEASURES or set(k) & set("%$\u20ac\u00a3")) for k in names)
    if not unlike and 2 * known < len(names):
        return None
    out = []
    for v in numbers:
        size = _sizes(raw(v), ids)
        if v in unlike or name_words(v.source) & _ANY_NUMBER or size.size > 1 and (
                size.max() > 1.5 * size.min()):
            out.append(v)  # the population of a country is the same in every unit
    return out


def take_apart(table: ColumnTable, least: int,
               read: Callable[[str, str, np.ndarray], Variable]) -> None:
    """One variable for the numbers of every kind, and no groups of kinds. ``read`` makes a
    variable from its name, its column and its numbers; ``least``: rows that one needs."""
    for column, names in list(table.categories.items()):
        known = np.array([k is not None for k in names])
        ids = np.full(names.size, -1)
        levels, ids[known] = np.unique(names[known].astype(str), return_inverse=True)
        mixed = _kinds(table, column, ids)
        if mixed is None:
            continue
        made: dict[str, list[Variable]] = {v.key: [] for v in mixed}
        for v in mixed:
            for k, level in enumerate(levels):
                mine = np.where(ids == k, raw(v), np.nan)
                own = mine[np.isfinite(mine)]
                if own.size >= least and np.ptp(own) > 0:
                    made[v.key].append(read(f"{v.key} ({level})", v.source, mine))
        table.variables = [q for v in table.variables if v.source != column
                           for q in made.get(v.key, [v])]
        del table.categories[column]
        table.skipped[column] = f"it {OF_ITS_OWN}"
        if mixed:
            table.notes.append(
                f"{all_of([v.key for v in mixed], 6)} {'holds' if len(mixed) == 1 else 'hold'} another "
                f"quantity for each {column}, so each of them is examined by itself and none is "
                "compared with another")
