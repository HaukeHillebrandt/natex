"""Typed columns: turn any table into variables the sweep can scan.

Natural experiments hide in columns that are not tidy 0/1 numbers: dates
written as text, policies written as Yes/No, lists of organisations in one
cell, and values that stop being reported. :func:`build_table` reads every
column once and turns it into one or more :class:`Variable` objects:

``time``     dates and calendar counters, as decimal years or the raw counter
``numeric``  measured quantities; log10 when positive and wide-ranging
``binary``   two-valued columns, category membership ("Country = China"), and
             "is reported" indicators (a column that stops being disclosed is
             an outcome in its own right)

Nothing is dropped silently: a column that yields no variable is listed in
``ColumnTable.skipped`` with the reason. Typing reads values, never the
relation between columns, so it cannot leak an outcome into the search.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd

from natex.data.parse import (
    ID_WORDS,
    blanks_missing,
    dates_to_decimal_years,
    decimal_year_to_date,
    is_calendar_counter,
    name_words,
    parse_dates,
    parse_numbers,
    yes_no,
)

_SEPARATORS = (";", "|", "\n", ",")


@dataclass
class Variable:
    """One scannable variable: values aligned with the table's rows (NaN = missing)."""

    key: str
    source: str
    kind: str  # "time" | "numeric" | "binary"
    values: np.ndarray
    transform: str = "identity"  # identity | log10 | date | flag | level | reported | ended
    aliases: list[str] = field(default_factory=list)
    level: str | None = None

    @property
    def n(self) -> int:
        return int(np.isfinite(self.values).sum())

    def show(self, x: float) -> str:
        """A value of this variable in the units a reader knows."""
        if not np.isfinite(x):
            return "n/a"
        if self.transform == "date":
            return decimal_year_to_date(x).strftime("%b %Y")
        if self.kind == "time":
            return f"{x:.0f}" if abs(x - round(x)) < 1e-9 else f"{x:.1f}"
        if self.transform == "log10":
            return format_number(10.0**x)
        return format_number(x)


@dataclass(frozen=True)
class Panel:
    """Repeated observations of the same units over time."""

    unit: str
    time: str
    n_units: int
    n_times: int


@dataclass
class ColumnTable:
    """All variables of one table, plus an account of what was not used."""

    n: int
    variables: list[Variable]
    skipped: dict[str, str]
    notes: list[str]
    panel: Panel | None = None
    categories: dict[str, np.ndarray] = field(default_factory=dict)
    units: dict[str, np.ndarray] = field(default_factory=dict)  # column -> level id (-1 missing)
    unit_flags: list[Variable] = field(default_factory=list)  # one per panel unit
    combined: list[Variable] = field(default_factory=list)  # groups found to move together
    rows_are: str = "rows"  # what one row is, in the plural: "models", "patients"

    @property
    def cluster(self) -> np.ndarray | None:
        """Rows of the same panel unit, whose errors are dependent (None: independent rows)."""
        return None if self.panel is None else self.units[self.panel.unit]

    def __getitem__(self, key: str) -> Variable:
        """The variable named ``key``, or the identical variable it was merged into."""
        for v in (*self.variables, *self.unit_flags, *self.combined):
            if v.key == key or key in v.aliases:
                return v
        raise KeyError(key)

    def __contains__(self, key: str) -> bool:
        return any(v.key == key or key in v.aliases for v in self.variables)

    def of_kind(self, *kinds: str) -> list[Variable]:
        return [v for v in self.variables if v.kind in kinds]

    def labels(self, column: str) -> np.ndarray:
        """The category (or panel unit) of every row, None when missing."""
        if column in self.categories:
            return self.categories[column]
        out = np.full(self.n, None, dtype=object)
        for v in self.unit_flags:
            if v.source == column:
                out[v.values == 1] = v.level
        return out

    def group(self, column: str, inside: list[str], outside: list[str]) -> Variable:
        """The rows of some categories against those of others; everything else is missing."""
        one = f"{column} = {inside[0]}"
        if len(inside) == 1 and any(v.key == one for v in (*self.variables, *self.unit_flags)):
            return self[one]
        named = f"{column} = {any_of(inside)}"
        labels = self.labels(column)
        known = np.isin(labels.astype(str), [*inside, *outside])
        flag = np.where(known, np.isin(labels.astype(str), inside).astype(float), np.nan)
        for v in self.combined:
            if v.key == named and np.array_equal(v.values, flag, equal_nan=True):
                return v
        v = Variable(named, column, "binary", flag, "level")
        self.combined.append(v)
        return v

    def ended(self, key: str) -> Variable:
        """A policy seen from its end: 1 from the moment it no longer applies."""
        v = self[key]
        name = f"end of {v.key}"
        for c in self.combined:
            if c.key == name:
                return c
        self.combined.append(Variable(name, v.source, "binary", 1.0 - v.values, "ended",
                                      level=v.key))
        return self.combined[-1]

    def blank(self, key: str, rows: np.ndarray) -> ColumnTable:
        """The same table with variable ``key`` missing in ``rows``."""
        old = self[key]
        new = replace(old, values=np.where(rows, np.nan, old.values))
        return replace(self, variables=[new if v is old else v for v in self.variables])


def any_of(names: list[str], most: int = 4) -> str:
    """A, B or C"""
    if len(names) > most:
        names = [*names[: most - 1], f"{len(names) - most + 1} more"]
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} or {names[-1]}"


def format_number(x: float) -> str:
    """Compact, readable number: 1.2 million, 3.4e+25, 0.013."""
    if not np.isfinite(x):
        return "n/a"
    if x < 0:
        return f"\u2212{format_number(-x)}"  # a minus sign, not a hyphen
    a = x
    if a == 0:
        return "0"
    if a >= 1e15 or a < 1e-4:
        return f"{x:.2g}"
    for size, word in ((1e12, "trillion"), (1e9, "billion"), (1e6, "million")):
        if a >= size:
            return f"{x / size:.3g} {word}"
    if a >= 1000:
        return f"{x:,.0f}"
    if a >= 10 or abs(x - round(x)) < 1e-9:
        return f"{x:.3g}"
    return f"{x:.2g}"


def _skew(v: np.ndarray) -> float:
    sd = v.std()
    return 0.0 if sd == 0 else float(np.mean(((v - v.mean()) / sd) ** 3))


def _wants_log(v: np.ndarray) -> bool:
    if v.min() <= 0 or np.unique(v).size < 5:
        return False
    lo, hi = np.quantile(v, [0.02, 0.98])
    return bool(hi / lo > 20 and abs(_skew(np.log10(v))) < abs(_skew(v)))


def _split_cells(text: pd.Series) -> tuple[str, list[list[str]]] | None:
    """Detect list-valued cells ("Google, OpenAI") and return their tokens per row."""
    for sep in _SEPARATORS:
        has = text.str.contains(sep, regex=False)
        if has.mean() < 0.03:
            continue
        rows = [[t.strip() for t in cell.split(sep) if t.strip()] for cell in text]
        tokens = Counter(t for row in rows for t in set(row))
        total = sum(tokens.values())
        singles = {cell.strip() for cell in text[~has]}
        reused = sum(1 for t in tokens if t in singles and tokens[t] > 1)
        if len(tokens) < 0.5 * total and reused >= 1 and max(map(len, tokens)) <= 60:
            return sep, rows
    return None


def _find_panel(df: pd.DataFrame, table: ColumnTable) -> Panel | None:
    """A (unit, time) pair that identifies rows and repeats every unit over time.

    Names and declared ids come before other whole numbers: sales of 12 in one
    state and 13 in another can identify the rows of a year just as well.
    """
    best: Panel | None = None
    rank = (False, 0)
    for tv in table.of_kind("time"):
        for col in df.columns:
            if col == tv.source or col in table.skipped and "ignored" in table.skipped[col]:
                continue
            s = df[col]
            if pd.api.types.is_float_dtype(s) and not np.all(
                (v := s.dropna().to_numpy(dtype=float)) == np.round(v)
            ):
                continue
            if any(v.source == col and v.kind == "time" for v in table.variables):
                continue
            keep = s.notna().to_numpy() & np.isfinite(tv.values)
            n = int(keep.sum())
            units = s[keep].astype(str).to_numpy()
            n_units = np.unique(units).size
            if n < 20 or n_units < 2 or n_units > n / 3:
                continue
            pairs = pd.DataFrame({"u": units, "t": tv.values[keep]}).drop_duplicates()
            if len(pairs) < 0.95 * n or pairs.groupby("u").size().median() < 4:
                continue
            # A table of dated events is not a panel: units must share their times.
            if (pairs.groupby("t")["u"].transform("size") >= 2).mean() < 0.5:
                continue
            found = Panel(str(col), tv.source, int(n_units), int(np.unique(tv.values[keep]).size))
            named = not pd.api.types.is_numeric_dtype(s) or bool(name_words(col) & ID_WORDS)
            if (named, found.n_units) > rank:
                best, rank = found, (named, found.n_units)
    return best


def build_table(
    df: pd.DataFrame,
    *,
    ignore: list[str] | tuple[str, ...] = (),
    max_levels: int = 25,
    min_level_rows: int | None = None,
    rows: str = "rows",
) -> ColumnTable:
    """Read every column of ``df`` into scannable variables.

    ``rows`` is what the rows are called in sentences ("models", "patients").
    ``max_levels`` caps the category indicators per column (most frequent
    first; the cut is reported in ``notes``). ``min_level_rows`` is the
    support a level, a missingness indicator or its complement needs
    (default ``max(12, 1% of rows)``).
    """
    df = df.reset_index(drop=True)
    unknown = [c for c in ignore if c not in df.columns]
    if unknown:
        raise ValueError(f"ignored columns not in the table: {unknown}")
    n = len(df)
    support = max(12, int(np.ceil(0.01 * n))) if min_level_rows is None else int(min_level_rows)
    table = ColumnTable(n=n, variables=[], skipped={}, notes=[], rows_are=rows)
    seen: dict[bytes, Variable] = {}

    def add(v: Variable) -> None:
        sig = np.nan_to_num(v.values, nan=-9.87e99).tobytes()
        twin = seen.get(sig)
        if twin is not None:
            twin.aliases.append(v.key)
            return
        seen[sig] = v
        table.variables.append(v)

    def enough(ind: np.ndarray) -> bool:
        ok = np.isfinite(ind)
        ones = int((ind[ok] == 1).sum())
        return ones >= support and int(ok.sum()) - ones >= support

    for col in df.columns:
        name = str(col)
        if col in ignore:
            table.skipped[name] = "ignored on request"
            continue
        s = blanks_missing(df[col])
        present = s.notna().to_numpy()
        n_present = int(present.sum())
        made = 0
        if n_present == 0:
            table.skipped[name] = "empty"
            continue

        reported = present.astype(float)
        if enough(reported):
            add(Variable(f"{name} is reported", name, "binary", reported, "reported"))
            made += 1

        values = s[present]
        distinct = values.astype(str).nunique()
        if distinct == 1:
            if not made:
                table.skipped[name] = "constant"
            continue

        if pd.api.types.is_datetime64_any_dtype(s):
            stamp = s.dt.tz_localize(None) if getattr(s.dt, "tz", None) is not None else s
            add(Variable(name, name, "time", dates_to_decimal_years(stamp), "date"))
            continue
        answer = yes_no(s)
        if answer is not None:
            add(Variable(name, name, "binary", answer, "flag"))
            continue

        number = None
        if pd.api.types.is_numeric_dtype(s):
            number = pd.to_numeric(s, errors="coerce").to_numpy(dtype=float, na_value=np.nan)
        else:
            when = parse_dates(s)
            if when is not None:
                add(Variable(name, name, "time", when, "date"))
                continue
            number = parse_numbers(s)
        if number is not None:
            number = np.where(np.isfinite(number), number, np.nan)
            v = number[np.isfinite(number)]
            levels = np.unique(v)
            if levels.size == 0:
                table.skipped.setdefault(name, "no finite values")
                continue
            if levels.size == 1:
                if not made:
                    table.skipped[name] = "constant"
                continue
            if levels.size == 2:
                flag = np.where(np.isfinite(number), (number == levels[1]).astype(float), np.nan)
                plain = set(levels.tolist()) == {0.0, 1.0}
                key = name if plain else f"{name} = {format_number(levels[1])}"
                add(Variable(key, name, "binary", flag, "flag"))
                continue
            if name_words(name) & ID_WORDS and levels.size == v.size:
                if not made:
                    table.skipped[name] = "row identifier"
                continue
            if is_calendar_counter(name, number):
                add(Variable(name, name, "time", number, "identity"))
                continue
            if _wants_log(v):
                with np.errstate(divide="ignore", invalid="ignore"):
                    add(Variable(name, name, "numeric", np.log10(number), "log10"))
            else:
                add(Variable(name, name, "numeric", number, "identity"))
            continue

        # ---- text: categories, lists of categories, or free text / names ----
        text = values.astype(str).str.strip()
        split = _split_cells(text)
        if split is not None:
            _, rows = split
            counts = Counter(t for row in rows for t in set(row))
        else:
            rows = [[t] for t in text]
            counts = Counter(text)
        usable = [(t, c) for t, c in counts.most_common() if support <= c <= n_present - support]
        if not usable:
            if not made:
                table.skipped[name] = (
                    "names or free text (no value repeats often enough)"
                    if distinct > 0.5 * n_present
                    else f"no category with at least {support} rows"
                )
            continue
        if len(usable) > max_levels:
            table.notes.append(
                f"{name}: scanning the {max_levels} most frequent of {len(usable)} categories"
            )
            usable = usable[:max_levels]
        where = np.flatnonzero(present)
        if split is None:
            cat = np.full(n, None, dtype=object)
            cat[where] = text.to_numpy()
            table.categories[name] = cat
        for level, _ in usable:
            ind = np.full(n, np.nan)
            ind[where] = [float(level in row) for row in rows]
            add(Variable(f"{name} = {level}", name, "binary", ind, "level", level=level))

    table.panel = _find_panel(df, table)
    for name, cat in table.categories.items():
        table.units[name] = _level_ids(cat)
    if table.panel is not None:
        _add_units(df, table)
    return table


def _level_ids(values: np.ndarray) -> np.ndarray:
    known = np.array([v is not None for v in values])
    ids = np.full(values.size, -1)
    ids[known] = np.unique(values[known].astype(str), return_inverse=True)[1]
    return ids


def _add_units(df: pd.DataFrame, table: ColumnTable, most: int = 200) -> None:
    """Every panel unit is a group of its own: one state against all others."""
    name = table.panel.unit
    column = next(c for c in df.columns if str(c) == name)
    values = np.array([None if pd.isna(v) else str(v) for v in df[column]], dtype=object)
    table.units[name] = _level_ids(values)
    have = {v.level for v in table.variables if v.source == name}
    levels, counts = np.unique(values[values != None].astype(str), return_counts=True)  # noqa: E711
    order = np.argsort(-counts, kind="stable")
    if levels.size > most:
        table.notes.append(f"{name}: comparing the {most} most observed of {levels.size} units")
    for level in levels[order[:most]]:
        if level not in have:
            flag = np.array([np.nan if v is None else float(v == level) for v in values])
            table.unit_flags.append(
                Variable(f"{name} = {level}", name, "binary", flag, "level", level=str(level))
            )
