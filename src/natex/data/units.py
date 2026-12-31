"""Which columns follow the same units over time.

A panel is a pair of columns, a unit and a time, where each unit is observed again and
again: states over years, people asked in three waves. Rows of people in states over years
are one as well, once the rows of a state and year are averaged.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

from natex.data.parse import clock_parts, is_code

PER_CELL = 1 / 0.95  # more rows than this per unit and time: people in states, not states


@dataclass(frozen=True)
class UnitTime:
    """Two columns that describe the same units over time."""

    unit: str
    time: str
    n_units: int
    n_times: int
    per_unit: float  # median number of times at which a unit is observed
    per_cell: float  # rows per unit and time; above PER_CELL the rows have to be averaged


def _follows_a_rule(flags: pd.DataFrame, cells: pd.DataFrame, cell: np.ndarray) -> bool:
    """Whether a yes/no column is set for whole cells and switches in some units only.

    A state law in a table of people is: everybody in a state and year has the same
    answer. So the law was made for states, and states are the units to compare.
    """
    grouped = flags.groupby(cell)
    low, high, several = grouped.min(), grouped.max(), (grouped.size() > 1).to_numpy()
    for col in flags.columns:
        value = low[col]
        if value.equals(high[col]) and value[several].value_counts().iloc[1:].sum() >= 2 and all(
            value.groupby(cells[k].to_numpy()).nunique().max() > 1 for k in ("unit", "time")
        ):
            return True
    return False


def find_panels(df: pd.DataFrame, clocks: Mapping[str, np.ndarray]) -> list[UnitTime]:
    """The pairs of a unit and a clock that make ``df`` a panel, the best one first.

    A unit is seen at two times or more, at most of the times between its first and its
    last (a list of dated events is not), and at the same times as other units. Tables with
    one row per unit and time come first. Then come rows of people in states, if a yes/no
    column is set for whole states and years; the largest units it is set for come first.
    Only without either is it the group with the most units, one pair per clock. Plain
    whole numbers are units if they are seen at four times or more and nothing with a
    name does the same. A clock that begins below 0 counts to and from an event, which every
    unit has at its own date: the calendar goes first, whatever the order of the columns.
    """
    clocks = dict(sorted(clocks.items(), key=lambda c: bool(np.nanmin(c[1]) < 0)))
    names = {c: str(c) for c in df.columns if str(c) not in {*clocks, *clock_parts(clocks)}}
    numbers = df[[c for c in names if pd.api.types.is_numeric_dtype(df[c])]].astype(float)
    flags = numbers[[c for c in numbers if set(numbers[c].dropna().unique()) == {0.0, 1.0}]]
    clean: list[tuple[bool, UnitTime]] = []
    ruled: list[tuple[bool, UnitTime]] = []
    groups: list[UnitTime] = []
    for time, x in clocks.items():
        for col, unit in names.items():
            if col in flags:
                continue
            keep = df[col].notna().to_numpy() & np.isfinite(x)
            n = int(keep.sum())
            if n < 20:
                continue
            named = col not in numbers
            if not named:
                v = numbers.loc[keep, col].to_numpy()
                if np.any(v != np.round(v)):
                    continue
                named = is_code(unit, v)
            u = pd.factorize(df.loc[keep, col].astype(str))[0]
            t = np.unique(x[keep], return_inverse=True)[1]
            _, first, cell = np.unique(
                u * (t.max() + 1) + t, return_index=True, return_inverse=True)
            cells = pd.DataFrame({"unit": u[first], "time": t[first]})
            seen = cells.groupby("unit")["time"].agg(["size", "min", "max"])
            if len(seen) < 2 or seen["size"].median() < (2 if named else 4):
                continue
            if seen["size"].sum() < 0.5 * (seen["max"] - seen["min"] + 1).sum():
                continue
            if (cells.groupby("time")["unit"].transform("size") >= 2).mean() < 0.5:
                continue
            pair = UnitTime(unit, time, len(seen), int(t.max()) + 1,
                            float(seen["size"].median()), n / len(cells))
            if pair.per_cell <= PER_CELL:
                clean.append((named, pair))
            elif _follows_a_rule(flags[keep], cells, cell):
                ruled.append((named, pair))
            elif named:
                groups.append(pair)
    have = {pair.time for named, pair in (*clean, *ruled) if named}
    clean, ruled = ([(named, pair) for named, pair in found if named or pair.time not in have]
                    for found in (clean, ruled))
    out = [pair for _, pair in sorted(clean, key=lambda c: (c[0], c[1].n_units), reverse=True)]
    out += [pair for _, pair in sorted(ruled, key=lambda c: c[1].n_units)]
    if not out:
        for time in clocks:
            out += sorted((g for g in groups if g.time == time), key=lambda g: -g.n_units)[:1]
    return out
