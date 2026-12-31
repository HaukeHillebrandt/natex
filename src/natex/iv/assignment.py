"""How an instrument was handed out, and how it becomes a number.

A lottery drawn person by person gives as many independent draws as persons.
Rainfall gives as many as there are counties, however many people live in
them: everybody in a county shares one draw, together with everything else
that is special about the county. A law in force from 2005 on gives about one,
however many years and countries the table lists. :func:`find_assignment` finds
the groups that share one draw. The first stage, every standard error and every
sample split then work with those groups.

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

from natex.data.parse import name_words

# With fewer independent draws than this an instrument cannot be told apart from
# whatever else distinguishes the groups that got it.
MIN_GROUPS = 10
# From this many repeated values on, a value names a group (a judge, a county's rainfall).
MANY_VALUES = 10
_LABEL = {"id", "code", "name", "label", "number", "num", "nr", "no", "text"}
# How the leave-one-out mean of a category is called: "judge (other rows)".
OTHER_ROWS = " (other rows)"


@dataclass(frozen=True)
class Assignment:
    """The groups of rows that share one draw of the instrument."""

    codes: np.ndarray  # group of every row, -1 where the table does not say
    n_groups: int
    column: str | None = None  # the column that names the groups
    how: str = "every row has its own draw"
    # columns that restate the instrument (a trial arm's label) or only name its groups
    labels: frozenset[str] = frozenset()
    by_date: bool = False  # one value per date, the same for everybody

    @property
    def by_row(self) -> bool:
        return self.n_groups == self.codes.size

    def inside(self, other: Assignment) -> bool:
        """Does every group lie within one group of ``other`` (counties within states)?"""
        if self.by_date and other.by_date and self.column == other.column:
            return self.n_groups >= other.n_groups  # longer stretches of the same time will do
        known = (self.codes >= 0) & (other.codes >= 0)
        a, b = self.codes[known], other.codes[known]
        return np.unique(a * (other.codes.max() + 1) + b).size == np.unique(a).size


def _codes(s: pd.Series) -> np.ndarray:
    """0, 1, 2, ... for the distinct values, -1 for missing."""
    return pd.factorize(s)[0].astype(np.int64)


def same_name(a: str, b: str) -> bool:
    """Do two columns write down one thing twice, like arm and arm_id, or arm and "arm label"?"""
    return name_words(a) - _LABEL == name_words(b) - _LABEL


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


def _tell_apart(figure: pd.Series, group: np.ndarray, z: np.ndarray) -> np.ndarray | None:
    """The counties behind a ``figure`` that each of them has one of, or None if it is no such one.

    ``group`` numbers its values. Among 40 unemployment rates two are easily the
    same. Where most rates go with one value of the instrument ``z``, a rate
    that goes with two belongs to two counties. Rates leave gaps (2.9, 3.4, 3.5),
    while hours or points, counted person by person, fill their range.
    """
    if not MANY_VALUES <= group.max() + 1 <= z.size / 5:
        return None
    distinct = np.sort(figure.unique().astype(float))
    if np.ptp(distinct) < 2 * distinct.size * np.diff(distinct).min():
        return None
    cells, cell = np.unique(group * (z.max() + 1) + z, return_inverse=True)
    rate, value = np.divmod(cells, z.max() + 1)
    shared = np.bincount(rate)[rate] > 1
    return cell if shared[value != np.bincount(z).argmax()].mean() <= 0.5 else None


def _tells(named: np.ndarray, z: np.ndarray) -> bool:
    """Do half of the rows, or more, name their group, whatever the value of the instrument?

    Some people do not say in which state they live. But a counselor whom only the winners of
    a lottery have names no groups that drew it.
    """
    known = z >= 0
    rows, told = (np.bincount(z[c], minlength=z.max() + 1) for c in (known, known & named))
    return bool(named[known].mean() >= 0.5 and np.all(told >= rows / 2 - np.sqrt(rows)))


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
    """The groups of rows that share one draw of ``instrument``.

    An instrument with one value per date is drawn by date (:func:`_by_date`).
    Otherwise, in turn: the panel ``unit``, always; columns within which the
    instrument never varies; columns within which it only varies over time (a
    state policy that changes by year: the years of one state are not
    independent, so the state is the group); and repeated exact values of a
    many-valued instrument (25 rainfall figures in a table of 5,000 people).
    The reading with the fewest groups wins, which can only cost precision.
    A column measured ``after`` the draw names its groups only if it takes many
    values: a crime rate that hundreds of rows share is the rate of their
    county, while three doses are what belongs to three arms. Rows that do not
    name their group belong to none (-1).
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
        groups = np.unique(codes[known & (codes >= 0)])
        found.append(Assignment(codes, int(groups.size), name, how))

    dated = _by_date(df, instrument, z, times)
    if unit is not None and unit in df.columns:
        add(_codes(df[unit]), unit, f"rows of the same {unit} belong together")
    varying: dict[str, np.ndarray] = {}
    repeats = values < 0.8 * known.sum()
    for name in df.columns if repeats else ():
        codes = _codes(df[name])
        both = known & (codes >= 0)
        if name == instrument or name in after and codes.max() + 1 < MANY_VALUES:
            continue
        # two rows per value at least: a measured figure repeats now and then by chance
        if not 1 < codes.max() + 1 <= both.sum() / 2 or not _tells(codes >= 0, z):
            continue
        fits, same = _one_draw_each(codes[both], z[both], baseline), "all"
        if fits is None and pd.api.types.is_numeric_dtype(df[name]):
            counties = _tell_apart(df[name][both], codes[both], z[both])
            if counties is not None:
                codes = np.full(n, -1)
                codes[both], fits, same = counties, True, "nearly all"
        # Numbers restate a trial arm (1, 2, 3). Next to 40 rainfall figures, 40 incomes do not.
        restates = values < MANY_VALUES and codes.max() + 1 == values
        if fits and restates and same_name(name, instrument):
            fits = False
        if fits is not None and name not in times and (
                restates or not pd.api.types.is_numeric_dtype(df[name])):
            labels.add(str(name))
        if fits:
            add(codes, name, f"{instrument} is the same for {same} rows with the same {name}")
        elif fits is None and (codes.max() > 1 or not pd.api.types.is_numeric_dtype(df[name])):
            varying[name] = codes  # 0 and 1 are an answer, not the names of two places
    for time in sorted(t for t in times if t in varying):
        for name in (c for c in varying if c not in times):
            a, b = varying[name], varying[time]
            both = known & (a >= 0) & (b >= 0)
            cell = a[both] * (b.max() + 1) + b[both]
            cells = np.unique(cell).size
            if cells < 0.8 * cell.size and np.unique(cell * values + z[both]).size == cells:
                add(a, name, f"{instrument} differs only by {name} and {time}")
    if repeats and (values >= MANY_VALUES or _is_measured(column)):
        add(z, None, f"{instrument} takes only {values:,} different values" if number
            else f"all rows with the same {instrument} count as one")
    if dated is not None or not found:
        return replace(dated or Assignment(np.arange(n), n), labels=frozenset(labels))

    def preference(a: Assignment) -> tuple:
        """Fewest groups, fewest gaps, then a name, whatever the order of the columns."""
        named = a.column is not None and not pd.api.types.is_numeric_dtype(df[a.column])
        gaps = np.count_nonzero(known & (a.codes < 0))
        return a.n_groups, gaps, not named, a.column is None, str(a.column)

    return replace(min(found, key=preference), labels=frozenset(labels))


def clock(s: pd.Series) -> np.ndarray:
    """Dates or whole-number periods as numbers; all NaN when the column holds neither."""
    v = pd.to_numeric(s, errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    known = v[np.isfinite(v)]
    years = known.size and known.min() >= 1000 and known.max() <= 2300
    # 12.3 years of schooling are no date
    return v if years or np.all(known == np.round(known)) else np.full(v.size, np.nan)


def _by_date(
    df: pd.DataFrame, instrument: str, z: np.ndarray, times: Collection[str]
) -> Assignment | None:
    """The draws of an instrument with one value per date, None when it has more or no pattern.

    A world price is the same for everybody, so neither people nor countries
    count, only dates. Nor do dates that repeat their neighbours: when each
    correlates with the next by r, T dates say as much as T (1 - r) / (1 + r)
    independent ones, and are cut into that many stretches. A law in force
    from some date on is one event, however long it lasts.
    """
    readings = []
    for time in (t for t in times if t in df.columns and t != instrument):
        when = clock(df[time])
        rows = np.flatnonzero((z >= 0) & np.isfinite(when))
        if not _tells(np.isfinite(when), z):
            continue
        dates, date = np.unique(when[rows], return_inverse=True)
        path = np.unique(date * (z.max() + 1) + z[rows], return_index=True)[1]  # in order of time
        # a birthday that nobody shares has one value of anything
        if path.size - dates.size <= 0.05 * np.count_nonzero(np.bincount(date) > 1):
            readings.append((dates.size, str(time), rows, date, rows[path]))
    if not readings:
        return None
    n_dates, time, rows, date, path = min(readings, key=lambda reading: reading[:2])
    if pd.api.types.is_numeric_dtype(df[instrument]):
        v = df[instrument].to_numpy(dtype=float)[path]
        v = v - v.mean()
        r = float(v[1:] @ v[:-1] / max(v @ v, 1e-300))
    else:  # how much more often than by chance a date repeats the one before
        share = np.bincount(z[path]) / path.size
        chance = float(share @ share)
        r = float(((z[path][1:] == z[path][:-1]).mean() - chance) / max(1 - chance, 1e-300))
    draws, how = n_dates, f"{instrument} is the same for all rows with the same {time}"
    if r > 1.64 / np.sqrt(n_dates):  # more than chance
        draws = max(round(n_dates * (1 - r) / (1 + r)), 1)
        how = (f"{instrument} changes so slowly over {time} that its {n_dates:,} values count as "
               f"about {draws:,}")
    elif n_dates > 0.95 * rows.size:
        return None  # every row has a date, and a draw, of its own
    codes = np.full(len(df), -1)
    codes[rows] = date * draws // n_dates
    return Assignment(codes, draws, time, how, by_date=True)


def common_level(levels: dict[str, Assignment]) -> tuple[Assignment, dict[str, str]]:
    """The groups that keep the draws of all instruments whole, and who has no place in them.

    Rain by county and a lottery by person go together: counties hold the
    draws of both. Rain by county and a price by year cut across each other,
    so no grouping serves both. Then the reading that suits most instruments
    is kept (in doubt the one with more draws) and the others are left out.
    """
    fit = {name: [m for m in levels if levels[m].inside(level)] for name, level in levels.items()}
    best = max(levels, key=lambda name: (len(fit[name]), levels[name].n_groups))
    return levels[best], {
        m: f"has to be declared on its own: its draws and those of {best} cut across each other "
           f"({levels[m].how}; {levels[best].how})" for m in levels if m not in fit[best]}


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
