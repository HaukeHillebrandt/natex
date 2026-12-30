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
from natex.sweep.derived import find_copies, raw
from natex.sweep.season import Cycle, cycles_of, seasonal
from natex.words import any_of, format_number

_SEPARATORS = (";", "|", "\n", ",")
LEVELS_OF_A_LIMIT = 12  # most distinct values of a legal limit: ages of 18, 19, 21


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
    season: str | None = None  # "year" when what repeats every year has been taken out
    law: bool = False  # a rule recorded per unit and period: a treatment, never an outcome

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
    series: str | None = None  # the axis (time, age), when every row is one step of one series
    categories: dict[str, np.ndarray] = field(default_factory=dict)
    units: dict[str, np.ndarray] = field(default_factory=dict)  # column -> level id (-1 missing)
    unit_flags: list[Variable] = field(default_factory=list)  # one per panel unit
    combined: list[Variable] = field(default_factory=list)  # groups found to move together
    copies: dict[str, tuple[str, np.ndarray, np.ndarray]] = field(default_factory=dict)
    # column computed from another one -> (that one, its own values, the other's values)
    products: dict[str, tuple[str, str]] = field(default_factory=dict)  # treated × after
    pairs: np.ndarray | None = None  # unit of every row when units are seen twice, -1 unknown
    rows_are: str = "rows"  # what one row is, in the plural: "models", "patients"
    _cycles: dict[str, list[Cycle]] = field(default_factory=dict, repr=False)
    _along: dict[tuple, Variable] = field(default_factory=dict, repr=False)

    def along(self, running: str, target: str, group: str | None = None, *,
              break_at: tuple[float, str] | None = None) -> Variable:
        """``target`` as it is compared along ``running``: over time, without its season.

        With ``group`` the season of the gap between that group and the others is taken out
        too. ``break_at`` (cutoff, "jump" or "kink") is a break found by now that must not
        be mistaken for a part of the season.
        """
        r, v = self[running], self[target]
        if r.kind != "time" or r.key == v.key:
            return v
        if r.key not in self._cycles:
            self._cycles[r.key] = cycles_of(r.key, r.values, r.transform == "date")
        asked = r.key, v.key, group, break_at
        if asked not in self._along:
            if len(self._along) >= 32:
                self._along.clear()
            shape = None
            if break_at is not None:
                u = r.values - break_at[0]
                shape = np.where(np.isfinite(u), (u >= 0) if break_at[1] == "jump"
                                 else np.clip(u, 0, None), np.nan)
            flag = None if group is None else self[group].values
            s = seasonal(v.values, self._cycles[r.key], flag, shape)
            self._along[asked] = v if s is None else replace(
                v, values=v.values - s.values, season=s.every)
        return self._along[asked]

    def dependent(self, x: str, y: str) -> np.ndarray | None:
        """Which rows hang together when ``y`` is compared along ``x`` (None: all independent).

        Rows of one panel unit do. In a single series neighbouring periods do, the more
        the longer both variables keep their values: rows are put into blocks of
        2 (1 + r) / (1 - r) periods, r being the product of the two autocorrelations,
        but never into fewer than eight blocks.
        """
        if self.panel is not None:
            return self.units[self.panel.unit]
        if self.series is None:
            return None
        rank = np.argsort(np.argsort(self[self.series].values, kind="stable"), kind="stable")
        r = 1.0
        for key in (x, y):
            v = self[key].values[np.argsort(rank)]
            v = np.argsort(np.argsort(v[np.isfinite(v)], kind="stable"), kind="stable")
            r *= max(float(np.corrcoef(v[1:], v[:-1])[0, 1]), 0.0) if v.size > 2 else 0.0
        length = int(np.ceil(2 * (1 + r) / max(1 - r, 1e-9)))
        return None if r < 0.1 else rank // min(length, int(np.ceil(self.n / 8)))

    def serial(self, key: str) -> bool:
        """Do rows hang together with their neighbours along this axis? They do along time, and
        along the whole numbers of a series, which may count periods under another name."""
        v = self[key]
        if v.kind == "time" or v.key != self.series:
            return v.kind == "time"
        x = raw(v)[np.isfinite(v.values)]
        return bool(np.all(x == np.round(x)))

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
        return replace(self, variables=[new if v is old else v for v in self.variables],
                       _along={})


def _skew(v: np.ndarray) -> float:
    sd = v.std()
    return 0.0 if sd == 0 else float(np.mean(((v - v.mean()) / sd) ** 3))


def _wants_log(v: np.ndarray) -> bool:
    """Prices, sizes and incomes: changes are shares of the value, and a few huge values would
    drown everything else."""
    if v.min() <= 0 or np.unique(v).size < 5:
        return False
    lo, hi = np.quantile(v, [0.02, 0.98])
    raw, logged = abs(_skew(v)), abs(_skew(np.log10(v)))
    return bool((hi / lo > 20 and logged < raw) or (hi / lo > 4 and raw > 1 and logged < raw / 2))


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


def _read_laws(table: ColumnTable, keep) -> None:
    """Columns of a panel that hardly ever change within a unit are rules, not measurements.

    A law that starts in October is often recorded as 0, 0, 0.25, 1, 1: it becomes the yes/no
    column that it stands for. A limit that moves, such as a drinking age of 18, then 19.5,
    then 21, becomes "minage rises". Neither is an outcome.
    """
    ids = table.units[table.panel.unit]
    when = next(v for v in table.of_kind("time") if v.source == table.panel.time).values
    order = np.lexsort((when, ids))
    who = ids[order]
    same = (who[1:] == who[:-1]) & (who[1:] >= 0)
    for v in list(table.of_kind("numeric")):
        x = raw(v)[order]
        both = same & np.isfinite(x[1:]) & np.isfinite(x[:-1])
        moved = both & (x[1:] != x[:-1])
        known = x[np.isfinite(x)]
        if v.key in keep or not moved.any() or moved.sum() > 0.15 * both.sum():
            continue
        if known.min() == 0 and known.max() == 1 and np.isin(known, (0, 1)).mean() >= 0.9:
            v.values = np.where(np.isfinite(v.values), (raw(v) >= 0.5) * 1.0, np.nan)
            v.kind, v.transform, v.law = "binary", "flag", True
            continue
        if np.unique(known).size > LEVELS_OF_A_LIMIT:
            continue
        flag, change = np.full(table.n, np.nan), {}
        for u in np.unique(who[who >= 0]):
            rows = order[who == u]
            path = raw(v)[rows]
            path = path[np.isfinite(path)]
            if path.size and (np.diff(path) >= 0).all() | (np.diff(path) <= 0).all():
                change[u] = path[0], path[-1] - path[0]
        up = sum(d > 0 for _, d in change.values())
        down = sum(d < 0 for _, d in change.values())
        if len(change) < 0.8 * np.unique(who[who >= 0]).size or max(up, down) < 0.8 * (up + down):
            continue  # it goes up and down like anything that is counted
        for u, (start, d) in change.items():
            rows = ids == u
            if d == 0:
                flag[rows & np.isfinite(v.values)] = 0.0
            elif (d > 0) == (up >= down):
                flag[rows] = np.where(np.isfinite(v.values[rows]), (
                    (raw(v)[rows] - start) / d >= 0.5) * 1.0, np.nan)
        name = f"{v.key} {'rises' if up >= down else 'falls'}"
        table.variables[table.variables.index(v)] = Variable(
            name, v.source, "binary", flag, "flag", law=True)
        table.notes.append(f"{v.key} hardly ever changes within a {table.panel.unit}: it is read "
                           "as a rule that changes, not as an outcome")


def _find_pairs(df: pd.DataFrame, table: ColumnTable) -> np.ndarray | None:
    """The same people asked twice: a column in which nearly every value occurs in two rows."""
    for col in df.columns:
        s = df[col]
        if str(col) in table.skipped and "ignored" in table.skipped[str(col)] or (
                pd.api.types.is_float_dtype(s) and not (name_words(str(col)) & ID_WORDS)):
            continue
        size = s.map(s.value_counts())
        if s.notna().sum() >= 20 and (size[s.notna()] == 2).mean() >= 0.9:
            return np.where(s.notna(), pd.factorize(s)[0], -1)
    return None


def _find_series(table: ColumnTable) -> str | None:
    """The axis of a single series: (almost) every row is a step of its own and the steps
    follow each other regularly, unlike the dates of independent events. Time comes first;
    averages by age or by distance to a limit are a series along that."""
    for tv in (*table.of_kind("time"), *table.of_kind("numeric")):
        v = np.unique(raw(tv)[np.isfinite(tv.values)])
        if v.size < max(20, 0.95 * table.n):
            continue
        gaps = np.diff(v)
        if (np.abs(gaps / np.median(gaps) - 1) < 0.2).mean() >= 0.75:
            return tv.key
    return None


def build_table(
    df: pd.DataFrame,
    *,
    ignore: list[str] | tuple[str, ...] = (),
    keep: list[str] | tuple[str, ...] = (),
    max_levels: int = 25,
    min_level_rows: int | None = None,
    rows: str = "rows",
) -> ColumnTable:
    """Read every column of ``df`` into scannable variables.

    ``rows`` is what the rows are called in sentences ("models", "patients").
    ``keep`` names columns to use even if they are computed from others.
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
        _drop_unit_numbers(table, keep)
        _read_laws(table, keep)
    else:
        table.series = _find_series(table)
        table.pairs = _find_pairs(df, table)
    _set_copies_aside(table, keep)
    return table


def _set_copies_aside(table: ColumnTable, keep) -> None:
    """Drop what only repeats another column; its name still leads to the original."""
    time = table.panel.time if table.panel is not None else table.series
    order, who = None, {}
    if time is not None:
        when = next(v for v in table.variables if time in (v.key, v.source)).values
        order = np.lexsort((when,))
        if table.panel is not None:
            unit = table.panel.unit
            who = dict(group=table.units[unit], unit=unit, names=table.labels(unit))
            order = np.lexsort((when, who["group"]))
    found = find_copies(table.variables, order=order, keep=keep, **who)
    by_key = {v.key: v for v in table.variables}
    for name, original in found.original.items():
        if name in found.reasons:
            table.copies[name] = (original, by_key[name].values, by_key[original].values)
    for name, opposite in found.opposites.items():
        by_key[opposite].aliases.append(name)
    table.products = found.products
    gone = {*found.reasons, *found.opposites}
    # earlier values and changes are missing at the start: that says nothing about anybody
    gone |= {f"{name} is reported" for name, why in found.reasons.items()
             if why.endswith("earlier") or "change in" in why}
    for name, why in found.reasons.items():
        table.skipped[name] = why
    table.variables = [v for v in table.variables if v.key not in gone]


def _drop_unit_numbers(table: ColumnTable, keep) -> None:
    """City 7 is not more than city 6: numbers from 1 on that name the units are no measurement
    (ages or distances, which can also be the units of a panel, do not start there)."""
    unit = table.panel.unit
    v = next((v for v in table.variables if v.key == unit and v.kind == "numeric"), None)
    if v is None or unit in keep:
        return
    x = np.unique(raw(v)[np.isfinite(v.values)])
    counted = x[0] in (0, 1) and x.size >= 0.6 * (x[-1] - x[0] + 1)
    if counted or name_words(unit) & ID_WORDS:
        table.variables.remove(v)
        table.skipped[unit] = "names the units of the panel"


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
