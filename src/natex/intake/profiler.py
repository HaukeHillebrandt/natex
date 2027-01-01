"""Deterministic dataset profiler: Stage 0 of the analyst pass, no LLM."""

from __future__ import annotations

import dataclasses
import json
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from natex.data.levels import FEW, MOST_GROUPS, Category, cut_from, later, made_from
from natex.data.parse import (
    code_text,
    counts_rows,
    is_calendar_counter,
    is_code,
    is_unit_number,
    measured,
    one_is_later,
    start_dates,
    tells_age,
    typed_frame,
)
from natex.data.units import PER_CELL, find_panels


FEW_VALUES = 6  # different numbers that something to jump along needs


@dataclass
class ColumnProfile:
    name: str
    dtype: str
    n_unique: int
    missing_frac: float
    is_numeric: bool
    is_binary: bool
    is_time_like: bool
    is_code: bool = False  # a name written in digits, such as person 1007
    made_from: str | None = None  # the category behind a yes/no column "tier = gold"
    cut_from: str | None = None  # the number behind a category such as an age group
    counts_rows: bool = False  # 1, 2, 3 ... from the first row to the last: no outcome
    tells_age: bool = False  # a clock that says when a row began: a date of birth
    by_date: str | None = None  # the clock on each of whose dates all rows have the same value


@dataclass
class IntakeProfile:
    n_rows: int
    columns: list[ColumnProfile]
    # (unit, time) pairs, the best one first, and those of them with several rows per unit
    # and time: people in states over years are a panel of states once they are averaged.
    panel_candidates: list[tuple[str, str]] = field(default_factory=list)
    cells_to_average: list[tuple[str, str]] = field(default_factory=list)
    # Numbers that a treatment could jump along; columns with two values, which can be
    # treatments and outcomes; and single values of longer categories ("tier = gold").
    forcing_candidates: list[str] = field(default_factory=list)
    treatment_candidates: list[str] = field(default_factory=list)
    level_candidates: list[str] = field(default_factory=list)
    not_scanned: dict[str, str] = field(default_factory=dict)  # column -> why, or in what part

    def stands_for(self, column: str) -> list[str]:
        """The columns to use when somebody names one: the yes/no columns made from a
        category ("arm" -> "arm = treated"), else the column itself."""
        flags = [c.name for c in self.columns if c.made_from == column and c.is_binary]
        return flags or [column]

    def clock(self, column: str) -> str | None:
        """The numbers to use when somebody names a time column ("period" -> "period = after");
        None if it is not clear which value comes first: words, or 1 for "baseline"."""
        columns = {c.name: c for c in self.columns}
        found = (columns.get(name) for name in (column, self.stands_for(column)[0]))
        return next((c.name for c in found if c is not None and c.is_numeric
                     and (c.is_time_like or c.made_from is None)
                     and not (c.is_binary and one_is_later(column) is False)), None)

    def times(self) -> set[str]:
        """The clocks that say when rows were observed, which a date of birth does not."""
        return {c.name for c in self.columns if c.is_time_like and not c.tells_age}

    def shared(self, roles: Mapping[str, str]) -> dict[str, str]:
        """Columns with one value per date for all rows, and that clock: an alarm, a column
        for one year, the unemployment of the whole country in a table of its states. A year
        that somebody declared as running variable is no date, but for example one of birth."""
        return {c.name: c.by_date for c in self.columns
                if c.by_date and roles.get(c.by_date) != "forcing"}

    def to_json(self) -> str:
        return json.dumps(dataclasses.asdict(self), default=str, indent=1)

    @classmethod
    def from_dict(cls, d: dict) -> IntakeProfile:
        """The profile in a saved report; JSON has lists where the profile has tuples."""
        pairs = {k: [tuple(p) for p in d[k]] for k in ("panel_candidates", "cells_to_average")}
        return cls(**{**d, **pairs, "columns": [ColumnProfile(**c) for c in d["columns"]]})


def no_treatment(p: IntakeProfile) -> str:
    """Why nothing can be the treatment, and the column that comes closest."""
    text = "no column has exactly two values and no category has a frequent one"
    if cut := next((c for c in p.columns if c.cut_from), None):
        return (f"{text}, apart from {cut.name}, which is cut from {cut.cut_from} (declare the "
                "value that counts as treated if it decides who gets something)")
    few = [c for c in p.columns if 2 < c.n_unique <= 12 and not c.is_time_like]
    if few:
        c = min(few, key=lambda c: c.n_unique)
        text += (
            f" ({c.name} comes closest with {c.n_unique}: name it with --treatment if it is one)"
        )
    return text


def running_variables(p: IntakeProfile) -> list[str]:
    """The numbers to jump along. Time is none: before and after is compared across units."""
    return [c for c in p.forcing_candidates if c not in p.times()]


def no_running_variable(p: IntakeProfile) -> str:
    """Why no number can be jumped along, and the column that comes closest."""
    text = f"no number has {FEW_VALUES} different values"
    if clock := next((c.name for c in p.columns if c.is_time_like), None):
        text = f"apart from the time ({clock}) {text}"
    some = [c for c in p.columns
            if c.is_numeric and not c.is_code and not c.is_time_like and c.n_unique > 2]
    if some:
        c = max(some, key=lambda c: c.n_unique)
        text += f" ({c.name} comes closest with {c.n_unique})"
    return text


def nothing_to_search(p: IntakeProfile) -> str:
    """Why a table holds no design with a treatment; empty when it can hold one."""
    why = []
    if not (p.treatment_candidates or p.level_candidates):
        why.append(no_treatment(p))
    if not (running_variables(p) or p.panel_candidates):
        why.append(no_running_variable(p) + " and no unit is seen again and again")
    return "" if not why else (
        f"nothing to search with a treatment: {'; '.join(why)}. natex sweep searches every column "
        "for breaks and needs no treatment")


def mechanical_step_column(
    df: pd.DataFrame, treatment: str, time_columns: list[str] | set[str]
) -> str | None:
    """First time column in which ``treatment`` is a global deterministic
    monotone 0/1 step, or None (issue #52).

    Such a treatment IS the design's own adoption boundary: any scan
    "discovery" of it re-finds the construction, not a natural experiment.
    Staggered (unit-specific) adoption is deliberately NOT flagged — the
    per-time treated share is then strictly between 0 and 1.
    """
    if treatment not in df.columns or not pd.api.types.is_numeric_dtype(df[treatment]):
        return None
    for col in sorted(set(time_columns) - {treatment}):
        if col not in df.columns or not pd.api.types.is_numeric_dtype(df[col]):
            continue
        sub = df[[col, treatment]].dropna()
        if len(sub) < 2:
            continue
        share = sub.groupby(col)[treatment].mean().to_numpy(dtype=float)
        if share.size < 2 or not np.isin(share, (0.0, 1.0)).all():
            continue
        if share.min() == share.max():
            continue
        steps = np.diff(share)
        if bool((steps >= 0).all() or (steps <= 0).all()):
            return col
    return None


def profile(df: pd.DataFrame) -> IntakeProfile:
    """Describe every column and what it could be used for.

    The frame is read by :func:`natex.data.parse.typed_frame` first; a frame that was
    read before gives the same profile.
    """
    return describe(typed_frame(df)[0])


def describe(df: pd.DataFrame) -> IntakeProfile:
    """:func:`profile` of a frame that ``typed_frame`` has read: adds no columns to it."""
    names = [str(c) for c in df.columns]
    starts = start_dates(df)  # they say who belongs together, and measure nothing
    no_clock = {*starts, *(part for name in names for part in name.split(" + ")[1:])}
    cols: list[ColumnProfile] = []
    numbers: dict[str, np.ndarray] = {}
    for name in names:
        s = df[name]
        numeric = pd.api.types.is_numeric_dtype(s)
        if numeric:
            numbers[name] = s.to_numpy(dtype=float, na_value=np.nan)
        x = numbers.get(name, np.zeros(0))
        uniq, missing = int(s.nunique(dropna=True)), float(s.isna().mean())
        source = made_from(name, names)
        periods = source not in (None, *numbers) and later(df[source].dropna().unique()) is not None
        cols.append(
            ColumnProfile(
                name=name,
                dtype=str(s.dtype),
                n_unique=uniq,
                missing_frac=missing,
                is_numeric=bool(numeric),
                is_binary=bool(numeric and uniq <= 2 and set(s.dropna().unique()) <= {0, 1}),
                is_time_like=bool(numeric and name not in no_clock
                                  and (periods or is_calendar_counter(name, x))),
                is_code=bool(numeric and (name in starts or is_code(name, x))),
                made_from=source,
                counts_rows=bool(numeric and counts_rows(x)),
            )
        )
    n = len(df)
    by = {c.name: c for c in cols}
    spelled = [c for c in cols if 2 < c.n_unique < 0.5 * n and (c.is_code or not c.is_numeric)]
    sizes = measured(df) if spelled else {}
    for c in spelled:
        c.cut_from = cut_from(df[c.name], sizes)
    panels = find_panels(df, {c.name: numbers[c.name] for c in cols if c.is_time_like})
    units = {p.unit for p in panels}
    for c in (by[unit] for unit in units):
        c.is_code |= c.is_numeric and is_unit_number(c.name, numbers[c.name])
    two = [c for c in cols
           if c.is_binary and c.n_unique == 2 and not c.is_time_like and c.name not in starts]
    levels = [c.name for c in two if c.name not in starts.values()
              and c.made_from and by[c.made_from].n_unique > 2]
    again = _told_before(cols, two, numbers)
    seen = {p.time for p in panels if p.per_cell <= PER_CELL}  # not the year of birth of a person
    for c in cols:
        c.tells_age = c.is_time_like and c.name not in seen and tells_age(c.name)
    clocks = sorted(
        (c for c in cols if c.is_time_like and not c.tells_age), key=lambda c: c.n_unique
    )
    for name, clock in _by_date(numbers, [c.name for c in clocks]).items():
        by[name].by_date = clock
    varied = [c.name for c in cols
              if c.is_numeric and not c.is_code and c.n_unique >= FEW_VALUES]
    trends = {name: t for name in varied for t in sorted(seen)
              if not by[name].is_time_like and _goes_with(numbers[name], numbers[t])}
    return IntakeProfile(
        n_rows=n, columns=cols, panel_candidates=[(p.unit, p.time) for p in panels],
        cells_to_average=[(p.unit, p.time) for p in panels if p.per_cell > PER_CELL],
        forcing_candidates=[name for name in varied if name not in trends],
        treatment_candidates=[c.name for c in two if c.name not in (*levels, *again)],
        level_candidates=[name for name in levels if name not in again and not (
            by[name].made_from in units or by[by[name].made_from].cut_from)],
        not_scanned=_not_scanned(df, cols, units, again) | {
            name: f"rises or falls with {t}, so a jump along it is a jump in time"
            for name, t in trends.items()} | {
            name: "the date at which something starts, used as the yes/no column "
            + again.get(reached, reached) for name, reached in starts.items()},
    )


def _by_date(numbers: dict[str, np.ndarray], clocks: list[str]) -> dict[str, str]:
    """The numbers of which all rows with the same date have the same one -> the first such
    clock. Rows that agree by luck do not count: the chance is below 1 in 1,000. Nor do rows
    without a date: only who got a grant has a year of it."""
    out: dict[str, str] = {}
    frame = pd.DataFrame({name: x for name, x in numbers.items() if name not in clocks})
    for clock in clocks if frame.size else ():
        known = np.isfinite(numbers[clock])
        dated = frame[known]
        dates = dated.groupby(numbers[clock][known])
        rows = dates.count()
        alike = ((dates.max() == dates.min()) | (rows == 0)).all()
        for name in alike.index[alike].difference(list(out)):
            usual = dated[name].value_counts(normalize=True).max()
            if usual < 1 and usual ** (rows[name] - 1).clip(lower=0).sum() < 0.001:
                out[name] = clock
    return out


def _goes_with(x: np.ndarray, t: np.ndarray) -> bool:
    """Whether a number only rises, or only falls, from each time to the next: a trend, the
    number of the row, or a price level that is the same for all."""
    ok = np.isfinite(x) & np.isfinite(t)
    for v in (x[ok], -x[ok]):
        order = np.lexsort((v, t[ok]))
        later = np.diff(t[ok][order]) > 0
        if later.any() and np.all(np.diff(v[order])[later] > 0):
            return True
    return False


def _told_before(cols: list[ColumnProfile], two: list[ColumnProfile],
                 numbers: dict[str, np.ndarray]) -> dict[str, str]:
    """Columns that split the rows into the same two groups as an earlier one (rejected and
    granted, a yes/no column and its label), and categories whose values all do -> that one."""
    first: dict[bytes, str] = {}
    again: dict[str, str] = {}
    for c in two:
        x = numbers[c.name]
        known = np.isfinite(x)
        groups = np.where(known, x == x[known][0], -1).astype(np.int8).tobytes()
        if first.setdefault(groups, c.name) != c.name:
            again[c.name] = first[groups]
    values: dict[str | None, list[str]] = {}
    for c in two:
        values.setdefault(c.made_from, []).append(c.name)
    source = {c.name: c.made_from or c.name for c in cols}
    return again | {name: source[again[found[0]]] for name, found in values.items()
                    if name is not None and all(v in again for v in found)}


def _not_scanned(df: pd.DataFrame, cols: list[ColumnProfile], units: set[str],
                 again: dict[str, str]) -> dict[str, str]:
    """Why a column of the table is not used, or only in part."""
    made = Counter(c.made_from for c in cols)
    out: dict[str, str] = {}
    for c in cols:
        if c.name in units or c.is_time_like or c.made_from:
            continue
        if c.n_unique == 0:
            out[c.name] = "empty"
        elif c.n_unique == 1:
            out[c.name] = "the same value in every row"
        elif c.name in again:
            out[c.name] = f"says the same as {again[c.name]}"
        elif c.is_numeric and not c.is_code:
            if c.n_unique < FEW_VALUES and not c.is_binary:
                out[c.name] = f"only {c.n_unique} different numbers" + (
                    ": nothing to jump along, used as an outcome, and as a treatment only if you "
                    "declare it" if c.n_unique > 2 else
                    f", one of them in fewer than {FEW} rows, used as an outcome")
            elif c.counts_rows and not c.is_binary:
                out[c.name] = "numbers the rows in their order, so it is no outcome"
        else:
            category = Category(code_text(df[c.name].to_numpy(dtype=float, na_value=np.nan))
                                if c.is_code else df[c.name])
            tried, usable = made[c.name], len(category.usable)
            if tried == 0 and usable == 0:
                kind = "a code that names rows" if c.is_code else "names or free text"
                few = f"no value splits the rows into two groups of at least {category.support}"
                out[c.name] = few if c.n_unique < 0.5 * len(category.rows) else kind
            elif c.cut_from:
                out[c.name] = (
                    f"each value covers one stretch of {c.cut_from}, so its steps are there by "
                    "definition. If it decides who gets something, declare the value that counts "
                    f"as treated, for example {f'{c.name} = {category.usable[0]}'!r}")
            elif tried == 0:
                out[c.name] = (f"at most {MOST_GROUPS} groups are tried, and categories with fewer "
                               "values came first")
            elif not category.two and tried < usable:
                out[c.name] = (
                    f"only its {tried} most frequent values are tried as groups, of {usable}")
    return out
