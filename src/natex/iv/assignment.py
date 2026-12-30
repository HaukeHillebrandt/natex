"""How an instrument was handed out, and how it becomes a number.

A lottery drawn person by person gives as many independent draws as persons.
Rainfall gives as many as there are counties, however many people live in
them: everybody in a county shares one draw, together with everything else
that is special about the county. :func:`find_assignment` finds the groups that
share one value of the instrument. The first stage, every standard error and
every sample split then work with those groups.

:func:`encode` turns an instrument into columns. A quantity stays as it is. A
category with a few levels (the arm of a trial) becomes one yes/no column per
level. A category with many levels (the judge who got the case) becomes one
number: how often the treatment was given in the *other* rows of that category,
the usual "leniency" of the judge. Leaving out the row itself keeps its own
treatment, and with it its own reasons for treatment, out of the instrument.
"""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass

import numpy as np
import pandas as pd

# With fewer independent draws than this an instrument cannot be told apart from
# whatever else distinguishes the groups that got it.
MIN_GROUPS = 10
# From this many repeated values on, a value names a group (a judge, a county's rainfall).
MANY_VALUES = 10
# A series of dates counts as this many consecutive stretches.
DATE_BLOCKS = 15


@dataclass(frozen=True)
class Assignment:
    """The groups of rows that share one draw of the instrument."""

    codes: np.ndarray  # group of every row
    n_groups: int
    column: str | None = None  # the column that names the groups
    how: str = "every row has its own draw"

    @property
    def by_row(self) -> bool:
        return self.n_groups == self.codes.size


def _codes(s: pd.Series) -> np.ndarray:
    """0, 1, 2, ... for the distinct values, -1 for missing."""
    return pd.factorize(s)[0].astype(np.int64)


def _one_draw_each(group: np.ndarray, z: np.ndarray, named: bool) -> bool | None:
    """Do the groups hold a single value of ``z`` each, and could they be units that drew it?

    None when a group holds several values. False when the column merely
    restates the instrument, like the label of a trial arm or the hours spent
    in a program that only winners may enter: then some value of the
    instrument belongs to one group alone. A policy that a single state has
    looks the same, so names with many groups are still accepted, unless the
    lone group dwarfs the others ("none", "not applicable").
    """
    values = int(z.max()) + 1
    pairs = np.unique(group * values + z)
    size = np.bincount(group)
    if pairs.size != np.count_nonzero(size):
        return None
    groups_per_value = np.bincount(pairs % values, minlength=values)
    alone = groups_per_value[pairs % values] == 1
    if not alone.any() or (named and values >= MANY_VALUES):
        return True
    largest = size[pairs[alone] // values].max()
    return bool(named and pairs.size >= MIN_GROUPS and largest <= 9 * np.median(size[size > 0]))


def find_assignment(
    df: pd.DataFrame, instrument: str, unit: str | None = None, times: Collection[str] = (),
) -> Assignment:
    """The coarsest groups of rows that share one draw of ``instrument``.

    In turn: columns within which the instrument never varies; columns within
    which it only varies over time (a state policy that changes by year: the
    years of one state are not independent, so the state is the group);
    repeated exact values of a many-valued instrument (25 rainfall figures in
    a table of 5,000 people); the panel ``unit``, always; and for an instrument
    that drifts over the dates of a single series, consecutive stretches of
    it. The reading with the fewest groups wins, which can only cost precision.
    """
    n = len(df)
    z = _codes(df[instrument])
    known = z >= 0
    if not known.any():
        return Assignment(np.arange(n), n)
    values = int(z.max()) + 1
    found: list[Assignment] = []

    def add(codes: np.ndarray, column: str | None, how: str) -> None:
        found.append(Assignment(codes, int(np.unique(codes[known]).size), column, how))

    if unit is not None and unit in df.columns:
        add(_codes(df[unit]), unit, f"rows of the same {unit} belong together")
    varying: dict[str, np.ndarray] = {}
    repeats = values < 0.8 * known.sum()
    for name in df.columns if repeats else ():
        codes = _codes(df[name])
        both = known & (codes >= 0)
        if name == instrument or not 2 < codes.max() + 1 < 0.8 * n or both.sum() < 0.9 * known.sum():
            continue
        fits = _one_draw_each(codes[both], z[both], not pd.api.types.is_numeric_dtype(df[name]))
        if fits:
            add(codes, name, f"{instrument} is the same for all rows with the same {name}")
        elif fits is None:
            varying[name] = codes
    for time in (t for t in times if t in varying):
        for name in (c for c in varying if c not in times):
            a, b = varying[name], varying[time]
            both = known & (a >= 0) & (b >= 0)
            cell = a[both] * (b.max() + 1) + b[both]
            cells = np.unique(cell).size
            if cells < 0.8 * n and np.unique(cell * values + z[both]).size == cells:
                add(a, name, f"{instrument} differs only by {name} and {time}")
    if repeats and values >= MANY_VALUES:
        same = next((a.column for a in found if a.n_groups == values), None)
        add(z, same, f"{instrument} is the same for all rows with the same {same}" if same
            else f"{instrument} takes only {values:,} different values")
    if not found:
        found = _date_blocks(df, known, times, instrument)
    return min(found, key=lambda a: a.n_groups) if found else Assignment(np.arange(n), n)


def _date_blocks(
    df: pd.DataFrame, known: np.ndarray, times: Collection[str], instrument: str
) -> list[Assignment]:
    """Stretches of a single series in which neighbouring dates have similar instrument values."""
    if not pd.api.types.is_numeric_dtype(df[instrument]):
        return []
    for time in (t for t in times if t in df.columns and t != instrument):
        when = pd.to_numeric(df[time], errors="coerce").to_numpy(dtype=float)
        ok = known & np.isfinite(when)
        if ok.sum() < 5 * DATE_BLOCKS or np.unique(when[ok]).size < 0.8 * ok.sum():
            continue
        order = np.flatnonzero(ok)[np.argsort(when[ok], kind="stable")]
        v = df[instrument].to_numpy(dtype=float)[order]
        v = v - v.mean()
        if (v[1:] @ v[:-1]) > 3 / np.sqrt(v.size) * (v @ v):
            codes = np.zeros(len(df), dtype=np.int64)
            codes[order] = np.arange(v.size) * DATE_BLOCKS // v.size
            return [Assignment(codes, DATE_BLOCKS, None,
                               f"{instrument} drifts over {time}, so neighbouring rows are not "
                               f"independent and the table counts as {DATE_BLOCKS} stretches of it")]
    return []


def leave_one_out(codes: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Mean of ``t`` among the other rows of the same group; NaN for a row without company."""
    ok = (codes >= 0) & np.isfinite(t)
    c = codes[ok]
    count, total = np.bincount(c), np.bincount(c, t[ok])
    out = np.full(t.size, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        out[ok] = np.where(count[c] > 1, (total[c] - t[ok]) / (count[c] - 1), np.nan)
    return out


def encode(s: pd.Series, t: np.ndarray, as_groups: bool = False) -> dict[str, np.ndarray]:
    """Columns for one instrument: the quantity itself, yes/no per level, or leave-one-out means.

    ``t`` is the treatment of the same rows. ``as_groups`` reads a number as
    the name of a group ("judge 17"), not as a quantity.
    """
    name = str(s.name)
    if pd.api.types.is_numeric_dtype(s) and not as_groups:
        return {name: s.to_numpy(dtype=float, na_value=np.nan)}
    codes = _codes(s)
    if as_groups or codes.max(initial=-1) + 1 >= MANY_VALUES:
        return {f"{name} (other rows)": leave_one_out(codes, np.asarray(t, dtype=float))}
    count = s.value_counts()  # the most frequent level is what the others are compared with
    return {f"{name} = {level}": np.where(s.isna(), np.nan, (s == level).astype(float))
            for level in count.index[1:] if count[level] >= 5}
