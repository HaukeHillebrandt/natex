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
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

# With fewer independent draws than this an instrument cannot be told apart from
# whatever else distinguishes the groups that got it.
MIN_GROUPS = 10
# From this many repeated values on, a value names a group (a judge, a county's rainfall).
MANY_VALUES = 10
# A series of dates counts as this many consecutive stretches.
DATE_BLOCKS = 15
# How the leave-one-out mean of a category is called: "judge (other rows)".
OTHER_ROWS = " (other rows)"


@dataclass(frozen=True)
class Assignment:
    """The groups of rows that share one draw of the instrument."""

    codes: np.ndarray  # group of every row
    n_groups: int
    column: str | None = None  # the column that names the groups
    how: str = "every row has its own draw"
    # columns that restate the instrument (a trial arm's label) or only name its groups
    labels: frozenset[str] = frozenset()

    @property
    def by_row(self) -> bool:
        return self.n_groups == self.codes.size


def _codes(s: pd.Series) -> np.ndarray:
    """0, 1, 2, ... for the distinct values, -1 for missing."""
    return pd.factorize(s)[0].astype(np.int64)


def _one_draw_each(group: np.ndarray, z: np.ndarray, baseline: int) -> bool | None:
    """Could the groups be the units that drew the instrument ``z``?

    None when a group holds several values of it. False when the column only
    says the instrument over again: "offered" and "control" for 1 and 0, or what
    became of the winners (the counselor they got) while everybody else shares
    one large "none". When in doubt the groups count: seven states with seven
    different values are seven draws, though they could be seven arms.
    """
    values = int(z.max()) + 1
    pairs = np.unique(group * values + z)
    size = np.bincount(group)
    if pairs.size != np.count_nonzero(size):
        return None
    alone = np.bincount(pairs % values)[pairs % values] == 1
    if alone.all():
        return values > 2
    if values >= MANY_VALUES or not alone.any():
        return True
    largest = size[pairs[alone] // values].min() >= 2 * np.median(size[pairs[~alone] // values])
    return not (largest and np.all(pairs[alone] % values == baseline))


def _is_measured(s: pd.Series) -> bool:
    """Figures like 812.374 are measured, once for everybody who shares them; a dose of 0.5 is
    given to one person at a time."""
    if not pd.api.types.is_numeric_dtype(s):
        return False
    v = s.dropna().unique().astype(float)
    return v.size > 2 and any(float(f"{x:.4g}") != x for x in v)


def find_assignment(
    df: pd.DataFrame, instrument: str, unit: str | None = None, times: Collection[str] = (),
    after: Collection[str] = (),
) -> Assignment:
    """The coarsest groups of rows that share one draw of ``instrument``.

    In turn: columns within which the instrument never varies; columns within
    which it only varies over time (a state policy that changes by year: the
    years of one state are not independent, so the state is the group);
    repeated exact values of a many-valued instrument (25 rainfall figures in
    a table of 5,000 people); the panel ``unit``, always; and for an instrument
    that drifts over the dates of a single series, consecutive stretches of
    it. The reading with the fewest groups wins, which can only cost precision.
    Columns measured ``after`` the draw cannot name its groups.
    """
    n, column = len(df), df[instrument]
    z = _codes(column)
    known = z >= 0
    if not known.any():
        return Assignment(np.arange(n), n)
    values = int(z.max()) + 1
    number = pd.api.types.is_numeric_dtype(column)
    baseline = int(z[np.nanargmin(column.to_numpy(dtype=float, na_value=np.nan))] if number
                   else np.bincount(z[known]).argmax())
    found: list[Assignment] = []
    labels = set()

    def add(codes: np.ndarray, name: str | None, how: str) -> None:
        found.append(Assignment(codes, int(np.unique(codes[known]).size), name, how))

    if unit is not None and unit in df.columns:
        add(_codes(df[unit]), unit, f"rows of the same {unit} belong together")
    varying: dict[str, np.ndarray] = {}
    repeats = values < 0.8 * known.sum()
    for name in df.columns if repeats else ():
        codes = _codes(df[name])
        both = known & (codes >= 0)
        if name == instrument or name in after:
            continue
        if not 1 < codes.max() + 1 < 0.8 * n or both.sum() < 0.9 * known.sum():
            continue
        fits = _one_draw_each(codes[both], z[both], baseline)
        one_to_one = codes.max() + 1 == values
        if fits is not None and (one_to_one or not pd.api.types.is_numeric_dtype(df[name])):
            labels.add(str(name))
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
    if repeats and (values >= MANY_VALUES or _is_measured(column)):
        add(z, None, f"{instrument} takes only {values:,} different values" if number
            else f"all rows with the same {instrument} count as one")
    if not found:
        found = _date_blocks(df, known, times, instrument)
    if not found:
        return Assignment(np.arange(n), n, labels=frozenset(labels))

    def preference(a: Assignment) -> tuple:  # fewest groups, then a name, whatever the column order
        named = a.column is not None and not pd.api.types.is_numeric_dtype(df[a.column])
        return a.n_groups, not named, a.column is None, str(a.column)

    return replace(min(found, key=preference), labels=frozenset(labels))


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
        years = when[ok].min() >= 1000 and when[ok].max() <= 2300
        if not years and np.any(when[ok] != np.round(when[ok])):
            continue  # neither dates nor a counter: 12.3 years of schooling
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
        return {name + OTHER_ROWS: leave_one_out(codes, np.asarray(t, dtype=float))}
    count = s.value_counts()  # the most frequent level is what the others are compared with
    return {f"{name} = {level}": np.where(s.isna(), np.nan, (s == level).astype(float))
            for level in count.index[1:] if count[level] >= 5}
