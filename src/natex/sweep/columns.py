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
relation between columns, so it cannot leak an outcome into the search. The one
exception is the noise of a series, which decides about logarithms (``even_scales``).

Columns about the table itself are no variables: a standard error, a link, a note
(:mod:`natex.data.records`). Notes and links are kept in ``ColumnTable.records``. If they
change where an outcome does, the table was probably filled in differently from there on.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from scipy.ndimage import median_filter
from scipy.stats import spearmanr

from natex.data.cells import find_cells, total_rows
from natex.data.levels import later, split_cells
from natex.data.parse import (
    ID_WORDS,
    blanks_missing,
    code_text,
    dates_among_words,
    dates_to_decimal_years,
    decimal_comma,
    decimal_year_to_date,
    is_calendar_counter,
    is_code,
    is_unit_number,
    joined_clocks,
    name_parts,
    name_words,
    one_is_later,
    one_spelling,
    parse_dates,
    parse_numbers,
    plain_columns,
    start_dates,
    with_columns,
    without_codes,
    yes_no,
)
from natex.data.records import NOTE, only_repeats, record_columns
from natex.data.units import PER_CELL, find_panels, started
from natex.sweep.derived import _base_first, _step, find_copies, raw
from natex.sweep.dose import by_shares, only_kinds, repeats, unit_of
from natex.sweep.far import beyond_all, off_its_course
from natex.sweep.follow import follow
from natex.sweep.quantities import OF_ITS_OWN, take_apart
from natex.sweep.ratios import computed_from
from natex.sweep.season import Cycle, cycles_of, seasonal
from natex.words import all_of, any_of, format_number, value_text

if TYPE_CHECKING:
    from natex.sweep.trial import Arms

LEVELS_OF_A_LIMIT = 12  # most distinct values of a legal limit: ages of 18, 19, 21
KINDS_OF_A_LAW = 6  # most codes for kinds of a law: 0 none, 1 primary, 2 secondary
PERCENT, SHARE = {"percent", "percentage", "pct"}, {"share", "fraction", "proportion"}
NO_SHARE = {  # what makes "percent change" or "share price" something without an end
    "change", "changes", "growth", "increase", "decrease", "rise", "fall", "decline", "gap",
    "difference", "diff", "points", "inflation", "return", "returns", "interest", "yield", "price",
    "prices", "value", "volume", "count", "number", "capital", "dividend", "holders", "cost",
}
LOGS = {"log": np.e, "ln": np.e, "lg": 10.0}  # log10 and log2 name their base themselves
NO_LOG = {  # names that only sound like it, and logarithms of what nobody counts
    "loss", "losses", "likelihood", "lik", "prob", "probability", "evidence", "return", "returns",
    "file", "files", "entry", "entries", "book", "books", "id",
}
PLACES = {
    "state", "county", "country", "region", "province", "district", "municipality", "city", "town",
    "village", "zone", "nation", "territory", "canton", "prefecture", "department", "fips",
    "statefips", "countyfips", "geoid", "iso", "iso2", "iso3", "nuts",
}


class WrongName(ValueError):
    """What somebody said about a table does not fit it. ``argument`` is the one of
    :func:`natex.sweep.sweep` in which they said it."""

    def __init__(self, argument: str, why: str) -> None:
        super().__init__(why)
        self.argument = argument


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
    taken: np.ndarray | None = None  # what was taken out: the table holds ``values + taken``
    outcome: bool = True  # False for rules, codes and the units of a panel: nothing moves them
    law: bool = False  # a rule recorded per unit and period: a policy, and no group of units
    after: bool | None = None  # of two periods, 1 is the later (True) or the earlier one (False)
    other: str | None = None  # what 0 stands for in a column with two values, if not for "no"
    top: float | None = None  # 1 or 100 for shares and percentages: no value can be larger
    base: float | None = None  # what the table holds are logarithms to this base
    pairs: dict[str, tuple[float, float]] = field(default_factory=dict)  # columns of two numbers
    # that this yes/no column stands for: their value where it is 0, and where it is 1
    short: str | None = None  # what sentences call a group whose key names every member
    members: tuple[str, ...] = ()  # the units or categories that were put together to this group
    without: tuple[str, ...] = ()  # those that are neither in it nor compared with it
    single: np.ndarray | None = None  # where units come and go and ``values`` are the course of
    # all of them, what each has by itself (see ``among``)
    stands: np.ndarray | None = None  # for how many rows each value does, where those of one
    # event count for less than one each and a few of them are left
    once: str | None = None  # 1 in the first of the periods that this yes/no column marks
    none: float | None = None  # what 0 counts as in a column of logarithms
    far: np.ndarray | None = None  # rows with a value that lies far from everything around it

    @property
    def n(self) -> int:
        return int(np.isfinite(self.values).sum())

    def count(self, these: np.ndarray | None = None) -> int:
        """How many rows of the table the values of ``these`` rows are, or all: as many as
        everybody finds there, even if they count for less."""
        known = np.isfinite(self.values) & (True if these is None else these)
        return int(known.sum() if self.stands is None else round(float(self.stands[known].sum())))

    def show(self, x: float) -> str:
        """A value of this variable in the units a reader knows."""
        if not np.isfinite(x):
            return "n/a"
        if self.transform == "date" and 1 <= x < 10_000:
            return decimal_year_to_date(x).strftime("%b %Y")
        if self.kind == "time":  # "2015", but "month 60": a bare count says little
            whole = abs(x - round(x)) < 1e-9
            number = f"{x:.0f}" if whole else f"{x:.4g}" if abs(x) < 1000 else f"{x:.1f}"
            return number if 1000 <= x <= 2300 else f"{self.key} {number}"
        if self.transform == "log10":
            return format_number(10.0**x)
        return format_number(x)


    def place(self, x: float) -> str:
        """A place that somebody named. A date is told to the day, unless the table holds months
        or longer periods and it is the start of one."""
        if self.transform != "date" or not 1 <= x < 10_000:
            return self.show(x)
        seen = np.unique(self.values[np.isfinite(self.values)])
        months = (
            seen.size > 1 and np.median(np.diff(seen)) >= 0.05 and np.abs(seen - x).min() < 1e-9
        )
        return self.show(x) if months else f"{decimal_year_to_date(x):%Y-%m-%d}"

    def along(self, v: Variable) -> Variable:
        """``v`` as it is compared along this variable (see :mod:`natex.sweep.corners`)."""
        return v

    def take(self, rows: np.ndarray) -> Variable:
        """The variable in some rows only."""
        return replace(self, values=self.values[rows],
                       taken=None if self.taken is None else self.taken[rows],
                       stands=None if self.stands is None else self.stands[rows],
                       far=None if self.far is None else self.far[rows],
                       single=None if self.single is None else self.single[rows])


@dataclass(frozen=True)
class Panel:
    """Repeated observations of the same units over time."""

    unit: str
    time: str
    n_units: int
    n_times: int


def _during(season: np.ndarray, y: np.ndarray, x: np.ndarray, flag: np.ndarray | None,
            first: float, end: float) -> np.ndarray:
    """What the season adds during a spell, for every row of the same side of ``flag``.

    The level of the spell is then the one that anybody finds in the table, and the time around it
    is shown as it would be at that time of the year: ice cream in a January without snow."""
    out, inside = np.zeros(season.size), np.isfinite(y) & (x >= first) & (x < end)
    for rows in (np.ones(x.size, dtype=bool),) if flag is None else (flag == 0, flag == 1):
        if (inside & rows).any():
            out[rows] = season[inside & rows].mean()
    return out


@dataclass
class ColumnTable:
    """All variables of one table, plus an account of what was not used."""

    n: int
    variables: list[Variable]
    skipped: dict[str, str]
    notes: list[str]
    panel: Panel | None = None
    cells: tuple[str, ...] = ()  # what names a row, where the rows are cells of a cross table
    series: str | None = None  # the axis (time, age), when every row is one step of one series
    categories: dict[str, np.ndarray] = field(default_factory=dict)
    units: dict[str, np.ndarray] = field(default_factory=dict)  # column -> level id (-1 missing)
    names: dict[str, np.ndarray] = field(default_factory=dict)  # "firm × city" -> both, per row
    unit_flags: list[Variable] = field(default_factory=list)  # one per panel unit
    combined: list[Variable] = field(default_factory=list)  # groups found to move together
    # what units change in steps: a wage, a tax
    amounts: list[Variable] = field(default_factory=list)
    about: dict[str, str] = field(default_factory=dict)  # notes and links -> what they are
    records: list[Variable] = field(default_factory=list)  # their variables: no outcomes
    small: dict[str, np.ndarray] = field(default_factory=dict)  # names with too few rows each, of
    # which a rule may hold a cutoff for every one: 80 schools, 60 villages
    copies: dict[str, tuple[str, np.ndarray, np.ndarray]] = field(default_factory=dict)
    # column computed from another one -> (that one, its own values, the other's values)
    products: dict[str, tuple[str, str]] = field(default_factory=dict)  # treated × after
    pairs: np.ndarray | None = None  # unit of every row when units are seen twice, -1 unknown
    side_by_side: bool = False  # both periods stand in one row of the file, in two columns
    # settings that the caller says were assigned
    arms: dict[str, Arms] = field(default_factory=dict)
    rows_are: str = "rows"  # what one row is, in the plural: "models", "patients"
    whole: ColumnTable | None = None  # the table of which this one is a stretch, see ``between``
    ends: tuple[float, float] = (-np.inf, np.inf)  # its first and its last place in that table
    # see ``comparable``
    unit_names: dict[str, str | None] = field(default_factory=dict, repr=False)
    # the same
    wholes: dict[tuple, list[tuple[str, str, float]]] = field(default_factory=dict, repr=False)
    _cycles: dict[str, list[Cycle]] = field(default_factory=dict, repr=False)
    _along: dict[tuple, Variable] = field(default_factory=dict, repr=False)

    def along(self, running: str, target: str, group: str | None = None, *,
              break_at: tuple[float, str] | tuple[float, str, float] | None = None
              ) -> Variable:
        """``target`` as it is compared along ``running``: over time, without its season.

        With ``group`` the season of the gap between that group and the others is taken out
        too. ``break_at`` (cutoff, "jump" or "kink"; or start, "spell" and end) is a break found
        by now that must not be mistaken for a part of the season.

        In a panel in which units come and go they are followed one by one: a cheap new city
        lowers the average rent, but no rent fell. The season of a stretch is that of the whole
        table, with a jump at both ends.
        """
        if self.whole is not None:
            return self.whole._along_all(running, target, group, break_at, self.ends)
        return self._along_all(running, target, group, break_at, self.ends)

    def _along_all(self, running: str, target: str, group: str | None,
                   break_at: tuple[float, str] | None, ends: tuple[float, float]) -> Variable:
        r, v = self[running], self[target]
        if r.kind != "time" or r.key == v.key:
            return r.along(v)
        if r.key not in self._cycles:
            self._cycles[r.key] = cycles_of(r.key, r.values, r.transform == "date")
        asked = r.key, v.key, group, break_at, ends
        if asked not in self._along:
            if len(self._along) >= 32:
                self._along.clear()
            shapes = steps_at(r.values, ends)
            if break_at is not None:
                u = r.values - break_at[0]
                over = r.values >= break_at[2] if len(break_at) > 2 else False
                shapes.append(np.where(np.isfinite(u), np.clip(u, 0, None) if break_at[1] == "kink"
                                       else (u >= 0) & ~np.asarray(over), np.nan))
            shape = np.stack(shapes) if shapes else None
            flag = None if group is None else self[group].values
            if self.panel is not None and self.panel.time == r.source and (
                    v.source not in (self.panel.unit, *self.cells)):
                v = _follow(v, self.units[self.panel.unit], r.values, flag)
            s = seasonal(v.values, self._cycles[r.key], flag, shape)
            if s is None:
                self._along[asked] = v
            else:
                out = s.values - (_during(s.values, v.values, r.values, flag, *break_at[::2])
                                  if break_at is not None and len(break_at) > 2 else 0.0)
                self._along[asked] = replace(
                    v, values=v.values - out, season=s.every, taken=out,
                    single=None if v.single is None else v.single - out)
        return self._along[asked]

    def among(self, r: Variable, v: Variable, rows: np.ndarray, flag: np.ndarray | None = None
              ) -> np.ndarray:
        """The values of ``v``, as it is compared along time ``r``, in some ``rows``, as if the
        table had no others: where units come and go, those that are left are followed anew."""
        if v.single is None:
            return v.values[rows]
        return _follow(replace(v, values=v.single, single=None).take(rows),
                       self.units[self.panel.unit][rows], r.values[rows],
                       None if flag is None else flag[rows]).values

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

    def periods(self, key: str) -> bool:
        """Is this the time of a panel, with a row for every unit and period?"""
        return self.panel is not None and self[key].source == self.panel.time

    def repeated(self, key: str) -> np.ndarray | None:
        """In a panel, the unit of every row for counting along a measured variable: a country
        that stays where it is for ten years is one country (None: every row counts)."""
        return None if self.panel is None or self[key].kind == "time" else \
            self.units[self.panel.unit]

    def fixed(self, v: Variable) -> bool:
        """Do units keep their value of a yes/no column? Else it is no group of units."""
        if self.panel is None:
            return True
        ids = self.units[self.panel.unit]
        ok = (ids >= 0) & np.isfinite(v.values)
        size, ones = np.bincount(ids[ok]), np.bincount(ids[ok], v.values[ok])
        return bool(np.mean(((ones == 0) | (ones == size))[size > 0]) >= 0.95)

    def still(self, v: Variable) -> bool:
        """Does no unit of the panel ever change its value? Then the average moves only because
        units come and go: the continent of a country responds to nothing."""
        if self.panel is None or v.source == self.panel.unit:
            return False
        ids = self.units[self.panel.unit]
        ok = (ids >= 0) & np.isfinite(v.values)
        if not ok.any():
            return False
        low, high = np.full(ids.max() + 1, np.inf), np.full(ids.max() + 1, -np.inf)
        np.minimum.at(low, ids[ok], v.values[ok])
        np.maximum.at(high, ids[ok], v.values[ok])
        again = np.bincount(ids[ok], minlength=low.size) > 1
        return bool(again.any() and (low[again] == high[again]).all())

    def made_of(self, group: Variable, late: Variable) -> np.ndarray | None:
        """What a group of rows is made of: the towns with a law, or one town among many.

        The coarsest category whose members all lie on one side of the group and are seen in
        both periods, if there are at least three (an id per row, None when there is none)."""
        best, fewest = None, np.inf
        known = np.isfinite(group.values) & np.isfinite(late.values)
        for ids in self.units.values():
            ok = known & (ids >= 0)
            if ok.sum() < 0.8 * known.sum() or not ok.any():
                continue
            size = np.bincount(ids[ok])
            ones, after = (np.bincount(ids[ok], v.values[ok]) for v in (group, late))
            both = (after > 0) & (after < size)
            if both.sum() >= 3 and size[both].sum() >= 0.8 * known.sum() and (
                    (ones == 0) | (ones == size)).all() and both.sum() < fewest:
                best, fewest = ids, both.sum()
        return best

    def serial(self, key: str) -> bool:
        """Do rows hang together with their neighbours along this axis? They do along time, and
        along the axis of a series, which may be time under another name."""
        v = self[key]
        return v.kind == "time" or v.key == self.series

    def __getitem__(self, key: str) -> Variable:
        """The variable named ``key``, or the identical variable it was merged into."""
        for v in (*self.variables, *self.unit_flags, *self.combined, *self.records, *self.amounts):
            if v.key == key or key in v.aliases:
                return v
        raise KeyError(key)

    def __contains__(self, key: str) -> bool:
        return any(v.key == key or key in v.aliases for v in self.variables)

    def of_kind(self, *kinds: str) -> list[Variable]:
        return [v for v in self.variables if v.kind in kinds]

    def grouping(self) -> list[str]:
        """The columns whose values can name a group: not those about the table itself."""
        return [k for k in self.units if k not in self.about]

    def labels(self, column: str) -> np.ndarray:
        """The category (or panel unit) of every row, None when missing."""
        if column in self.categories:
            return self.categories[column]
        if column in self.names:
            return self.names[column]
        out = np.full(self.n, None, dtype=object)
        for v in self.unit_flags:
            if v.source == column:
                out[v.values == 1] = v.level
        return out

    def group(self, column: str, inside: list[str], outside: list[str]) -> Variable:
        """The rows of some categories against those of others; everything else is missing.

        Its key names every member and all who are left out: two groups of six towns may begin with
        the same three, and what sentences call them (``short``) does not tell them apart."""
        labels = self.labels(column)
        names = {str(v) for v in set(labels.tolist()) if v is not None}
        out = tuple(sorted(names - {*inside, *outside})) if outside else ()
        one = f"{column} = {inside[0]}"
        if len(inside) == 1 and not out and any(
                v.key == one for v in (*self.variables, *self.unit_flags)):
            return self[one]
        known = np.isin(labels.astype(str), [*inside, *outside])
        flag = np.where(known, np.isin(labels.astype(str), inside).astype(float), np.nan)
        new = Variable(f"{column} = {any_of(inside, len(inside))}", column, "binary", flag, "level",
                       level=str(inside[0]) if len(inside) == 1 else None,
                       short=f"{column} = {any_of(inside)}", members=tuple(inside), without=out)
        # all cells that name Industry are the column "= Industry", and two towns may be the East
        for v in sorted(self.variables, key=lambda v: v.source != column):
            if (v.transform == "level" or len(inside) > 1 and v.transform == "flag") and (
                    v.source not in self.about) and np.array_equal(v.values[known], flag[known]):
                if not out:
                    v.members = v.members or new.members
                    return v
                new = replace(v, values=flag, aliases=[], short=v.key, members=new.members,
                              without=out)
                break
        if out:
            new.key += f", without {any_of(out, len(out))}"
        return self._made(new)

    def beside(self, key: str, rows: np.ndarray, names: list[str]) -> Variable:
        """The group ``key``, no longer compared with these ``rows``: those of ``names``."""
        g, names = self[key], sorted({*names})
        return self._made(replace(
            g, key=f"{g.key}, without {any_of(names, len(names))}", aliases=[],
            values=np.where(rows, np.nan, g.values), short=g.short or g.key,
            without=tuple(sorted({*g.without, *names}))))

    def _made(self, new: Variable) -> Variable:
        """``new``, or the variable that was made for the same group before. No other rows go by
        its key: whoever asks for them by that key would get those of the first."""
        def taken(key: str) -> bool:
            try:
                return not np.array_equal(self[key].values, new.values, equal_nan=True)
            except KeyError:
                return False

        name, k = new.key, 1
        while taken(new.key):
            k += 1
            new = replace(new, key=f"{name} ({k})", short=new.short or name)
        for v in self.combined:
            if v.key == new.key:
                return v
        self.combined.append(new)
        return new

    def ended(self, key: str) -> Variable:
        """A policy seen from its end: 1 from the moment it no longer applies."""
        v = self[key]
        return self._made(Variable(f"end of {v.key}", v.source, "binary", 1.0 - v.values, "ended",
                                   level=v.key))

    def sides(self, v: Variable) -> tuple[Variable, Variable]:
        """Both sides of a yes/no column as groups that have a name: "insured = yes" and
        "insured = no", or "year = 81" and "year = 78"."""
        def side(value: str, values: np.ndarray) -> Variable:
            return self._made(Variable(f"{v.source} = {value}", v.source, "binary", values, "level",
                                       level=value))

        return (side("yes", v.values) if v.key == v.source else v,
                side(v.other or "no", 1.0 - v.values))

    def while_it_stays(self, key: str, unit: str, when: str) -> ColumnTable:
        """The same table with units that end, and begin anew, wherever the law or amount ``key``
        changes. What a unit does then, it does while ``key`` stays as it is."""
        d = pd.DataFrame({"unit": self.units[unit], "when": self[when].values,
                          "x": self[key].values}).sort_values(["unit", "when"], kind="stable")
        x = d.groupby("unit")["x"].ffill()
        before = x.groupby(d["unit"]).shift()
        part = ((x != before) & x.notna() & before.notna()).groupby(d["unit"]).cumsum()
        ids = np.empty(self.n, dtype=int)
        ids[d.index] = np.where(d["unit"] >= 0, d.groupby(["unit", part]).ngroup(), -1)
        return replace(self, units={**self.units, unit: ids}, _along={}, _cycles={})

    def within(self, key: str) -> ColumnTable:
        """The rows of one group as a table of their own.

        Columns that say nothing there are left out: those that do not vary, and yes/no columns
        with a handful of rows on one side."""
        rows = self[key].values == 1
        few = rows_needed(int(rows.sum()))

        def cut(found: list[Variable]) -> list[Variable]:
            out = []
            for v in found:
                known = v.values[rows][np.isfinite(v.values[rows])]
                if known.size and known.min() < known.max() and (
                        v.kind != "binary" or min((known == 0).sum(), (known == 1).sum()) >= few):
                    out.append(v.take(rows))
            return out

        variables = cut(self.variables)
        keys = {v.key for v in variables}
        return replace(
            self, n=int(rows.sum()), variables=variables, unit_flags=cut(self.unit_flags),
            categories={k: a[rows] for k, a in self.categories.items()
                        if len({x for x in a[rows] if x is not None}) > 1},
            units={k: ids[rows] for k, ids in self.units.items()},
            names={k: who[rows] for k, who in self.names.items()},
            small={k: who[rows] for k, who in self.small.items()},
            records=cut(self.records), amounts=cut(self.amounts), combined=[], copies={}, arms={},
            whole=None,
            products={k: pq for k, pq in self.products.items() if keys.issuperset({k, *pq})},
            pairs=None if self.pairs is None else self.pairs[rows], _cycles={}, _along={})

    def blank(self, key: str, rows: np.ndarray) -> ColumnTable:
        """The same table with variable ``key`` missing in ``rows``."""
        return self.with_values(key, np.where(rows, np.nan, self[key].values))

    def with_values(self, key: str, values: np.ndarray, **more: object) -> ColumnTable:
        """The same table with other ``values`` of variable ``key``."""
        old = self[key]
        new = replace(old, values=values, **more)

        def swap(some: list[Variable]) -> list[Variable]:
            return [new if v is old else v for v in some] if any(v is old for v in some) else some

        return replace(self, variables=swap(self.variables), combined=swap(self.combined),
                       whole=None if self.whole is None else self.whole.with_values(
                           key, values, **more),
                       _along={}, _cycles={})  # both are read off the axis

    def between(self, key: str, first: float, last: float) -> ColumnTable:
        """The stretch from ``first`` to ``last`` along ``key``: further away nothing counts,
        because the series that is looked at breaks at both ends."""
        x = self[key].values
        with np.errstate(invalid="ignore"):
            part = self.blank(key, ~((x >= first) & (x <= last)))
        return replace(part, whole=self, ends=(first, last))


def steps_at(x: np.ndarray, ends: tuple[float, float]) -> list[np.ndarray]:
    """The shape of a jump at both ends of a stretch along ``x``; none where it is open."""
    return [np.where(np.isfinite(x), after, np.nan) for end, after in (
        (ends[0], x >= ends[0]), (ends[1], x > ends[1])) if np.isfinite(end)]


def rows_needed(n: int) -> int:
    """How many of ``n`` rows must have a value, and how many another one, to be compared."""
    return max(12, int(np.ceil(0.01 * n)))


def _follow(v: Variable, unit: np.ndarray, t: np.ndarray, flag: np.ndarray | None) -> Variable:
    """``v`` without what is fixed about the units, if some of them are not always there."""
    side = np.zeros(t.size) if flag is None else flag
    ok = (unit >= 0) & np.isfinite(v.values) & np.isfinite(t) & np.isfinite(side)
    values = follow(v.values[ok], unit[ok], t[ok], side[ok]) if ok.any() else None
    if values is None:
        return v
    out = v.values.copy()
    out[ok] = values
    return replace(v, values=out, single=v.values)


def _top(name: str, v: np.ndarray, signs: bool = False) -> float | None:
    """The largest value that a column can hold because it is a share or a percentage of something.
    The smallest is 0. The growth of a price in percent has no such limits, a share price neither.
    ``signs``: its cells say "13.8%"."""
    words = name_words(name)
    if v.min() < 0 or v.max() > 100 or words & NO_SHARE or not (
            signs or words & (PERCENT | SHARE)):
        return None
    return 1.0 if v.max() <= 1 and not signs and not words & PERCENT else 100.0


def _base(name: str, v: np.ndarray) -> float | None:
    """The base of the logarithms that a column holds, if its name says so and its values can be
    some: log files are whole numbers, and no table counts up to 1e40."""
    before, after = name_parts(name)
    words = [*before, *after]
    at = next((i for i, w in enumerate(words) if w in LOGS), None)
    if at is None or NO_LOG & set(words) or np.all(v == np.round(v)):
        return None
    base = {"10": 10.0, "2": 2.0}.get(words[at + 1] if at + 1 < len(words) else "", LOGS[words[at]])
    return base if np.abs(v).max() * np.log10(base) <= 40 else None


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


def _measured(key: str, column: str, number: np.ndarray, signs: bool = False) -> Variable:
    """A variable of numbers, in logarithms if that suits them. ``signs`` as in :func:`_top`."""
    v = number[np.isfinite(number)]
    top = _top(key, v, signs)
    if _wants_log(v):
        with np.errstate(divide="ignore", invalid="ignore"):
            return Variable(key, column, "numeric", np.log10(number), "log10", top=top)
    return Variable(key, column, "numeric", number, "identity", top=top, base=_base(key, v))


def _noise_grows(y: np.ndarray) -> float:
    """How the ups and downs from one row to the next go with the level around them."""
    return spearmanr(np.abs(np.diff(y, 2)), y[2:] + y[1:-1] + y[:-2]).statistic


def even_scales(table: ColumnTable, axis: str) -> ColumnTable:
    """``table`` with amounts in units, not logarithms, if their noise is even along ``axis``.

    A logarithm fits amounts that vary by shares: the higher they are, the more they scatter. A
    level that rises from 3 to 30 and scatters by one unit all along is no such amount. Its
    logarithm scatters most where it is low, which hides where the rise begins.
    """
    x = table[axis].values
    order = np.argsort(x, kind="stable")[: np.isfinite(x).sum()]  # rows without a value come last
    variables = []
    for v in table.variables:
        logs = v.values[order]
        logs = logs[np.isfinite(logs)]
        if v.transform == "log10" and v.key != axis and logs.size >= 20 and (
                abs(_noise_grows(10.0**logs)) < abs(_noise_grows(logs)) / 2):
            v = replace(v, values=raw(v), transform="identity")
        variables.append(v)
    return replace(table, variables=variables, _along={}, _cycles={})


ADDED_UP = {"cum", "cumul", "cumsum", "cumulative", "cumulated", "accumulated", "aggregate"}
SUMS = {"total", "totals"}
PERIODS = {1 / 365.25: "daily", 7 / 365.25: "weekly", 1 / 12: "monthly", 0.25: "quarterly",
           0.5: "half-yearly", 1.0: "yearly"}
PERIOD_OF = {"daily": "day", "weekly": "week", "monthly": "month", "quarterly": "quarter",
             "half-yearly": "half-year", "yearly": "year"}


def _read_totals(table: ColumnTable) -> None:
    """In a single series, what never falls adds something up: users, cases so far, capacity.

    Every period carries on from the last one, so chance never cancels out, and a rate that
    doubles only bends the total. What can change from one period to the next is how much comes
    on top: that is what the column becomes. What never rises is used up, and becomes how much
    goes. A clock has no noise at all. A level that grows with little noise falls back after a
    high value, so its rises alternate; it stays what it is.
    """
    axis = table[table.series]
    if axis.kind != "time":
        return
    order = np.argsort(axis.values, kind="stable")[: axis.n]
    gap = np.diff(axis.values[order])
    usual = float(np.median(gap))
    every = next((w for size, w in PERIODS.items() if abs(usual / size - 1) < 0.1), "") if (
        axis.transform == "date" or "year" in axis.key.lower()) else ""
    for i, v in enumerate(table.variables):
        step = np.where(np.abs(gap / usual - 1) < 0.5, np.diff(raw(v)[order]), np.nan)
        seen = step[np.isfinite(step)]
        if v.kind != "numeric" or seen.size < 20 or np.mean(seen != 0) < 0.5 or is_clock(seen):
            continue
        rises = seen.min() >= 0
        if not rises and seen.max() > 0:
            continue
        size = np.abs(seen)
        u = size - median_filter(size, 13, mode="reflect")
        if spearmanr(u[1:], u[:-1]).statistic < -0.27:  # a level has -0.46, a total -0.08
            continue
        values = np.full(table.n, np.nan)
        values[order[1:]] = np.abs(step)
        logs = _wants_log(size) or size.min() > 0 and (
            _noise_grows(size) > max(2 / np.sqrt(size.size), 2 * abs(_noise_grows(np.log(size)))))
        with np.errstate(divide="ignore"):
            table.variables[i] = Variable(
                f"{every} {'rise' if rises else 'fall'} of {v.key}".strip(), v.source, "numeric",
                np.log10(values) if logs else values, "log10" if logs else "identity",
                aliases=[v.key, *v.aliases])
        table.notes.append(
            f"{v.key} never "
            f"{'falls, so it adds something up' if rises else 'rises, so it is used up'}"
            f". It is examined by how much {'comes on top' if rises else 'goes'} in every period.")


def _read_totals_of_units(df: pd.DataFrame, table: ColumnTable) -> None:
    """The same for every unit of a panel: cases so far by country, capacity installed by firm.

    Wages hardly ever fall in any state either, and a law lifts their level once but not their
    yearly rise. So the name has to say that something is added up, or the names of the rows do.
    Without such a word a total is what begins small and never falls in any of many units, and
    "total" may be the sum of several kinds as well: it has to begin small too.

    Where rows come whenever something is added, most of them repeat the last total of their unit.
    As observations they make the smallest wobble of an even pace a sure thing. A total that its
    name gives away is then read at the end of every month, or another period, for all units alike.
    """
    place = _place_in_panel(table)
    if place is None:
        return
    order, unit, when = place
    near = np.diff(unit) == 0
    gap = np.diff(when)
    if not near.any() or gap[near].min() <= 0:
        return  # several rows for one unit and period
    usual = float(np.median(gap[near]))
    clock = next(v for v in table.of_kind("time") if v.source == table.panel.time)
    in_years = clock.transform == "date" or "year" in clock.key.lower()
    even = np.abs(gap / usual - 1) < 0.5
    ends = None if not in_years or even[near].mean() >= 0.8 else _ends_of_periods(unit, when)
    near &= even
    if ends is not None:
        rows, usual, near = ends
        order, unit = order[rows], unit[rows]
    first = np.r_[True, np.diff(unit) != 0]
    last = np.r_[first[1:], True]
    every = next((w for size, w in PERIODS.items() if abs(usual / size - 1) < 0.1), "") if (
        in_years) else ""
    told = "cumulat" in clock.source.lower() or any(  # "Cumulative through", "A100 cumulative to"
        df[c].dropna().astype(str).str.contains("cumulat", case=False).mean() > 0.9
        for c in df.columns if df[c].dtype.kind in "OTU")
    for i, v in enumerate(table.variables):
        words = set(re.findall("[a-z]+", v.key.lower()))
        x = raw(v)[order]
        step = np.where(near, np.diff(x), np.nan)
        seen = step[np.isfinite(step)]
        if v.kind != "numeric" or not v.outcome or seen.size < 20 or np.mean(seen != 0) < 0.2 or (
                is_clock(seen)):
            continue
        named, falls = told or bool(words & ADDED_UP), int(np.sum(seen < 0))
        if ends is not None and not named:
            continue
        if falls > 0.05 * named * seen.size:  # some totals are corrected later
            continue
        step[step < 0] = np.nan
        if not named:
            with np.errstate(divide="ignore", invalid="ignore"):
                small = np.nanmedian(x[first] / x[last]) < 0.25
            if not small or not (words & SUMS or _carries_on(step, unit[1:])):
                continue
        values = np.full(table.n, np.nan)
        values[order[1:]] = step
        logs = _wants_log(step[np.isfinite(step)])
        with np.errstate(divide="ignore"):
            table.variables[i] = Variable(
                f"{every} rise of {v.key}".strip(), v.source, "numeric",
                np.log10(values) if logs else values, "log10" if logs else "identity",
                aliases=[v.key, *v.aliases])
        table.notes.append(
            f"{v.key} adds something up in every {table.panel.unit}. It is examined by how much "
            f"comes on top in every {'period' if ends is None else PERIOD_OF[every]}." + (
                f" It falls in {falls} of {seen.size} periods, which no total does; they are left "
                "out."
                if falls else ""))


def _ends_of_periods(unit: np.ndarray, when: np.ndarray, most: int = 120, filled: float = 0.9,
                     ) -> tuple[np.ndarray, float, np.ndarray] | None:
    """The last row of every unit in every period, how long a period is, and between which of these
    rows lies one. It is the shortest period in which nearly all units have a row nearly always,
    the same one; None if there is none. ``when`` is in years."""
    for size in PERIODS:
        period = np.floor(when / size + 1e-6).astype(int)
        if period.max() - period.min() >= most:
            continue
        rows = np.flatnonzero(np.r_[(np.diff(unit) != 0) | (np.diff(period) != 0), True])
        u, p = unit[rows], period[rows]
        whole = sum(int(np.ptp(p[u == k])) + 1 for k in np.unique(u))
        ends = np.full(period.max() - period.min() + 1, -np.inf)
        np.maximum.at(ends, period - period.min(), when)
        alike = when[rows] >= ends[p - period.min()] - 1e-9
        if rows.size < filled * whole or alike.mean() < filled:
            continue
        return rows, size, (np.diff(u) == 0) & (np.diff(p) == 1)
    return None


def _carries_on(step: np.ndarray, unit: np.ndarray, units: int = 5, steps: int = 60) -> bool:
    """Whether many units show that each period adds to the last one: a high value is then not
    followed by a small step, as it is in a level that grows with some noise."""
    now, before = [], []
    for u in np.unique(unit):
        mine = step[(unit == u) & np.isfinite(step)]
        if mine.size < 6 or not mine.any():
            continue
        left = mine - median_filter(mine, min(13, mine.size), mode="reflect")
        left = left / (np.abs(left).mean() or 1.0)
        now.append(left[1:])
        before.append(left[:-1])
    if len(now) < units or sum(map(len, now)) < steps:
        return False
    r = spearmanr(np.concatenate(now), np.concatenate(before)).statistic
    return bool(r >= -0.27)  # a level has -0.46, a total -0.08


def _place_in_panel(table: ColumnTable) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """The rows of a panel in the order of their units and periods, and both of every row."""
    unit = table.units.get(table.panel.unit)
    clock = next((v for v in table.of_kind("time") if v.source == table.panel.time), None)
    if unit is None or clock is None:
        return None
    rows = np.flatnonzero((unit >= 0) & np.isfinite(clock.values))
    order = rows[np.lexsort((clock.values[rows], unit[rows]))]
    return (order, unit[order], clock.values[order]) if order.size else None


def _even_scales_of_units(table: ColumnTable, share: float = 0.15) -> None:
    """Amounts of a panel in logarithms where its units move alike by shares of their size, and in
    units of the table where they move alike by those.

    A wave doubles the cases in every country: 50 more in a small one, 5,000 in a large one.
    Counted in cases each of them leaves the path of the others, in logarithms none does. The
    better scale is the one that leaves less over once every unit and every period has a level of
    its own, by the likelihood of Box and Cox (1964). It has to be clearly better, by ``share`` per
    row, and matters little where the largest values are less than three times the smallest.
    """
    place = _place_in_panel(table)
    if place is None:
        return
    order, unit, when = place
    for i, v in enumerate(table.variables):
        if v.kind != "numeric" or not v.outcome or v.law or v.top is not None or (
                v.base is not None or v.source == table.panel.time):
            continue
        y = raw(v)[order]
        ok = np.isfinite(y)
        y, a, b = y[ok], unit[ok], when[ok]
        none = y == 0
        if y.size < 50 or y.min() < 0 or none.mean() > 0.1:
            continue
        least = float(y[~none].min()) / 2
        y = np.where(none, least, y)
        low, high = np.quantile(y, [0.02, 0.98])
        better = _better_in_logs(y, a, b) if high > 3 * low else 0.0
        if v.transform == "identity" and better > max(share, 10 / y.size):
            values = np.full(table.n, np.nan)
            values[order[ok]] = np.log10(y)
            now = replace(v, values=values, transform="log10", none=least if none.any() else None)
            if none.any():
                table.notes.append(
                    f"{v.key} is compared in percent, since that is how much its "
                    f"{table.panel.unit} groups move alike. There 0 counts as {value_text(least)}, "
                    "half of the smallest other value.")
        elif v.transform == "log10" and better < -max(share / 3, 10 / y.size):
            now = replace(v, values=raw(v), transform="identity")
        else:
            continue
        table.variables[i] = now
        table.amounts = [now if a is v else a for a in table.amounts]


def _better_in_logs(y: np.ndarray, unit: np.ndarray, when: np.ndarray, rounds: int = 30) -> float:
    """By how much logarithms describe a row better than amounts do, as a difference of two
    log-likelihoods: with a level for every unit and every period and even noise around them."""
    groups = [np.unique(g, return_inverse=True)[1].ravel() for g in (unit, when)]
    size = [np.bincount(g) for g in groups]
    left = []
    for z in (y / y.mean(), np.log(y)):
        z = z - z.mean()
        for _ in range(rounds):
            for g, n in zip(groups, size, strict=True):
                z = z - (np.bincount(g, z) / n)[g]
        left.append(float(np.mean(z**2)))
    if min(left) <= 1e-12:  # nothing is left in one of the scales: a formula
        return 0.0 if max(left) <= 1e-12 else float(np.sign(left[0] - left[1]) * np.inf)
    return 0.5 * np.log(left[0] / left[1]) + np.log(y.mean()) - float(np.log(y).mean())


def is_clock(steps: np.ndarray) -> bool:
    """Do the steps of a column show no chance at all? Then it only counts, or follows a formula."""
    some = np.abs(steps[steps != 0])
    return some.size == 0 or bool(np.median(np.abs(np.diff(steps, 2))) < 0.02 * np.median(some))


def _one_clock(table: ColumnTable) -> None:
    """Months numbered from 1 on, next to a column of dates, are the same clock without names."""
    for v in list(table.of_kind("time")):
        if v.transform == "date":
            continue
        for o in table.of_kind("time"):
            ok = np.isfinite(v.values) & np.isfinite(o.values)
            if o.transform != "date" or ok.sum() < max(12, 0.95 * v.n):
                continue
            a, b = v.values[ok], o.values[ok]
            sizes = {np.unique(z).size for z in (a, b)} | {np.unique(np.c_[a, b], axis=0).shape[0]}
            if len(sizes) == 1 and sizes.pop() >= 12 and np.corrcoef(a, b)[0, 1] > 0.9999:
                table.variables.remove(v)
                table.copies[v.key] = (o.key, v.values, o.values)
                table.skipped[v.source] = f"counts the same periods as {o.key}"
                break


def _find_panel(df: pd.DataFrame, table: ColumnTable) -> Panel | None:
    """A unit and a time that identify the rows: rows of one unit are not independent. January
    comes once in every year as a country does, but it is a part of the date, and no unit."""
    parts = {part for v in table.of_kind("time") for part in v.key.split(" + ")[1:]}
    used = df[[c for c in df.columns if str(c) not in parts
               and "ignored" not in table.skipped.get(str(c), "")
               and OF_ITS_OWN not in table.skipped.get(str(c), "")]]
    for p in find_panels(used, {v.source: v.values for v in table.of_kind("time")}):
        if p.per_cell <= PER_CELL:
            return Panel(p.unit, p.time, p.n_units, p.n_times)
    return None


def _find_cells(df: pd.DataFrame, table: ColumnTable, words: set[str]) -> tuple[str, ...]:
    """The columns that name a row, for a table with one row per week, firm and city. ``words``:
    the columns that were no numbers."""
    names: dict[str, np.ndarray] = {}
    for col in df.columns:
        if "ignored" in table.skipped.get(str(col), "") or str(col) in {
                v.source for v in table.of_kind("time")}:
            continue
        s = df[col]
        if pd.api.types.is_float_dtype(s) and np.any(s.dropna() % 1):
            continue
        ids = pd.factorize(s.astype(object).where(s.notna(), None), use_na_sentinel=False)[0]
        if 2 * (ids.max() + 1) <= len(df):
            names[str(col)] = ids
    text = {str(c) for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])}  # and codes
    size = {k: int(v.max()) for k, v in names.items()}
    # a count names nothing: it goes first
    order = sorted(names, key=lambda k: (k in text, -size[k]))
    times = {v.source: np.unique(np.nan_to_num(v.values, nan=-1.0), return_inverse=True)[1].ravel()
             for v in table.of_kind("time")}
    keys = find_cells({**{k: names[k] for k in order}, **times})
    timed = [k for k in keys if k in times]
    if not timed:  # district 4 of Ohio and the spring term of student 7 are things, not cells
        return keys if words.issuperset(keys) else ()
    if len(timed) > 1 or len(keys) < 3:
        return ()
    unit = np.unique(np.column_stack([names[k] for k in keys if k not in times]), axis=0,
                     return_inverse=True)[1].ravel()
    when = times[timed[0]]
    often = np.median(np.bincount(unit)) >= 2 and np.mean(np.bincount(when)[when] >= 2) >= 0.5
    return keys if often else ()  # else a list of runs, each by its own model, team and minute


def _read_cells(df: pd.DataFrame, table: ColumnTable) -> pd.DataFrame:
    """Rows that are cells: their names are no outcomes, and the series they form are the units."""
    clock = next((v for v in table.of_kind("time") if v.source in table.cells), None)
    keys = [k for k in table.cells if clock is None or k != clock.source]
    label = {k: next(c for c in df.columns if str(c) == k) for k in table.cells}
    listed = ", ".join(table.cells[:-1]) + f" and {table.cells[-1]}"
    table.notes.append(f"This table has one row for every {listed} that it covers. Its rows are "
                       "cells and no events, so their number and their mix are not examined.")
    total = np.zeros(table.n, dtype=bool)
    measures = [raw(v) for v in table.of_kind("numeric") if v.source not in table.cells][:6]
    for k in keys:
        if pd.api.types.is_numeric_dtype(df[label[k]]):
            continue
        for _ in range(3):
            rest = [pd.factorize(df[label[o]].astype(str))[0] for o in table.cells if o != k]
            others = np.unique(np.column_stack(rest), axis=0, return_inverse=True)[1].ravel()
            if not _mark_total(table, k, df[label[k]], others, measures, total):
                break
    if clock is not None:
        unit = " × ".join(keys)
        parts = [df[label[k]].astype(object).where(df[label[k]].notna(), "?").astype(str)
                 for k in keys]
        both = np.array([" · ".join(p) for p in zip(*parts, strict=True)], dtype=object)
        df = df.assign(**{unit: both})
        ids, when = pd.factorize(both)[0], clock.values
        table.units[unit], table.names[unit] = np.where(total, -1, ids), np.where(total, None, both)
        table.panel = Panel(unit, clock.source, int(np.unique(ids[~total]).size),
                            int(np.unique(when[np.isfinite(when)]).size))
    _without_totals(table, total)
    for v in table.variables:  # which week, which firm, and what goes with the firm
        if v.kind == "binary" and v.transform in ("level", "flag") and (
                v.source in table.cells or v.transform == "level" and _goes_with(table, v, keys)):
            v.outcome = False
    return df


def _before_and_after(table: ColumnTable) -> None:
    """Two surveys are two periods, whether their years are given or their dates."""
    clocks = table.of_kind("time")
    days = [np.unique(v.values[np.isfinite(v.values)]) for v in clocks]
    if any(d.size > 2 for d in days):
        return
    for v, (first, last) in [(v, d) for v, d in zip(clocks, days, strict=True) if d.size == 2]:
        said = v.show(first), v.show(last)
        if said[0] == said[1]:  # of one month
            said = tuple(f"{d.day} {d:%b %Y}" for d in map(decimal_year_to_date, (first, last)))
        v.values = np.where(np.isfinite(v.values), (v.values == last).astype(float), np.nan)
        v.key, v.other = f"{v.source} = {said[1]}", said[0]
        v.kind, v.transform, v.after = "binary", "flag", True


def _mark_total(table: ColumnTable, column: str, names: pd.Series, others: np.ndarray,
                measures: list[np.ndarray], total: np.ndarray) -> bool:
    """Is one of the ``names`` the sum or the average of the others? Then its rows are marked in
    ``total``, and a note says so."""
    left = ~total
    here = names.astype(object).where(names.notna(), "")
    found = total_rows(here[left], np.unique(others[left], return_inverse=True)[1].ravel(),
                       [m[left] for m in measures])
    if found is None:
        return False
    name, rows, what = found
    total[np.flatnonzero(left)[rows]] = True
    whose = f"'{name}'" if name else "the empty name"
    table.notes.append(f"{column}: the rows of {whose} are the {what} of the others and are left "
                       "out.")
    return True


def _without_totals(table: ColumnTable, total: np.ndarray) -> None:
    """Rows that hold a total are no rows of their own, and say nothing that their parts do not."""
    if not total.any():
        return
    for v in table.variables:
        v.values = np.where(total, np.nan, v.values)
    for name, cat in table.categories.items():
        table.categories[name] = np.where(total, None, cat)
        table.units[name] = np.where(total, -1, table.units[name])
    table.variables = [v for v in table.variables
                       if np.unique(v.values[np.isfinite(v.values)]).size > 1]


def _totals_of_panel(df: pd.DataFrame, table: ColumnTable) -> pd.DataFrame:
    """"All firms" is no firm: it moves whenever one of them does, and no firm can be compared with
    a number that holds its own."""
    p = table.panel
    column = next((c for c in df.columns if str(c) == p.unit), None)
    if column is None or pd.api.types.is_numeric_dtype(df[column]):
        return df
    when = next(v for v in table.of_kind("time") if v.source == p.time).values
    others = np.unique(np.nan_to_num(when, nan=-1e9), return_inverse=True)[1].ravel()
    measures = [raw(v) for v in table.of_kind("numeric") if v.source not in (p.unit, p.time)][:6]
    total, k = np.zeros(table.n, dtype=bool), 0
    while k < 3 and _mark_total(table, p.unit, df[column], others, measures, total):
        k += 1
    if k:
        _without_totals(table, total)
        df = df.assign(**{column: df[column].astype(object).where(~total, None)})
        table.panel = replace(p, n_units=p.n_units - k)
    return df


def _goes_with(table: ColumnTable, v: Variable, keys: list[str]) -> bool:
    """Is a yes/no column the same in all rows of a firm, or of whatever names the rows?"""
    for ids in (table.units[k] for k in keys if k in table.units):
        ok = (ids >= 0) & np.isfinite(v.values)
        if ok.any():
            size, ones = np.bincount(ids[ok]), np.bincount(ids[ok], v.values[ok])
            if np.mean(((ones == 0) | (ones == size))[size > 0]) >= 0.98:
                return True
    return False


def _one_kind_each(moves: list[tuple[float, set[float]]]) -> tuple[float, list[float]]:
    """(the number for no law, those for its kinds) if units go from the same number to one of
    several others and do not pass from there to the next: 1 for a fine and 2 for a warning are two
    laws, and no law that rises. ``moves``: the first number of every unit that changed it, and the
    others. No kinds if it is not like that."""
    none = Counter(first for first, _ in moves).most_common(1)[0][0]
    direct = Counter(next(iter(then)) for first, then in moves if first == none and len(then) == 1)
    kinds = sorted(q for q, n in direct.items() if n > 1)
    fine = len(kinds) > 1 and sum(direct.values()) >= 0.8 * len(moves)
    return none, kinds if fine else []


def _read_laws(table: ColumnTable, keep) -> None:
    """Columns of a panel that hardly ever change within a unit are rules, not measurements.

    A law that starts in October is often recorded as 0, 0, 0.25, 1, 1: it becomes the yes/no
    column that it stands for. A limit that moves, such as a drinking age of 18, then 19.5,
    then 21, becomes "minage rises". A few codes that come and go, such as 0 for no seat belt
    law and 1 and 2 for two kinds of it, become a policy each. None of them is an outcome.
    Yes/no columns that hardly ever change are laws where the units are places; people marry
    and retire, and that is an outcome.
    """
    ids = table.units[table.panel.unit]
    when = next(v for v in table.of_kind("time") if v.source == table.panel.time).values
    order = np.lexsort((when, ids))
    who = ids[order]
    same = (who[1:] == who[:-1]) & (who[1:] >= 0)
    for v in table.of_kind("binary") if name_words(table.panel.unit) & PLACES else []:
        y = v.values[order]
        both = same & np.isfinite(y[1:]) & np.isfinite(y[:-1])
        moved = both & (y[1:] != y[:-1])
        if v.transform == "flag" and moved.any() and moved.sum() <= 0.15 * both.sum():
            v.law, v.outcome = True, False
    for v in list(table.of_kind("numeric")):
        x = raw(v)[order]
        both = same & np.isfinite(x[1:]) & np.isfinite(x[:-1])
        moved = both & (x[1:] != x[:-1])
        known = x[np.isfinite(x)]
        if v.key in keep or not moved.any() or moved.sum() > 0.15 * both.sum():
            continue
        if known.min() == 0 and known.max() == 1 and np.isin(known, (0, 1)).mean() >= 0.9:
            v.values = np.where(np.isfinite(v.values), (raw(v) >= 0.5) * 1.0, np.nan)
            v.kind, v.transform, v.law, v.outcome = "binary", "flag", True, False
            continue
        levels = np.unique(known)
        if levels.size > LEVELS_OF_A_LIMIT:
            continue
        flag, change, moves = np.full(table.n, np.nan), {}, []
        for u in np.unique(who[who >= 0]):
            rows = order[who == u]
            path = raw(v)[rows]
            path = path[np.isfinite(path)]
            if (np.diff(path) != 0).any():
                moves.append((path[0], {*path} - {path[0]}))
            if path.size and (np.diff(path) >= 0).all() | (np.diff(path) <= 0).all():
                change[u] = path[0], path[-1] - path[0]
        up = sum(d > 0 for _, d in change.values())
        down = sum(d < 0 for _, d in change.values())
        at, note = table.variables.index(v), f"{v.key} hardly ever changes within a unit: it is "
        none, kinds = _one_kind_each(moves) if only_kinds(v.key, raw(v)) else (0, [])
        if kinds:  # a state that has another kind by then is no comparison: it is left out
            table.variables[at: at + 1] = [Variable(
                f"{v.key} = {format_number(q)}", v.source, "binary",
                np.where(np.isin(raw(v), (none, q)), (raw(v) == q) * 1.0, np.nan), "level",
                level=format_number(q), law=True, outcome=False) for q in kinds]
            table.notes.append(note + "read as kinds of a rule, not as an outcome")
            continue
        if len(change) < 0.8 * np.unique(who[who >= 0]).size or max(up, down) < 0.8 * (up + down):
            if levels.size <= KINDS_OF_A_LAW and np.all(levels == np.round(levels)):
                table.variables[at: at + 1] = [Variable(
                    f"{v.key} = {format_number(q)}", v.source, "binary",
                    np.where(np.isfinite(v.values), (raw(v) == q) * 1.0, np.nan), "level",
                    level=format_number(q), law=True, outcome=False) for q in levels]
                table.notes.append(note + "read as kinds of a rule, not as an outcome")
            continue
        for u, (start, d) in change.items():
            rows = ids == u
            if d == 0:
                flag[rows & np.isfinite(v.values)] = 0.0
            elif (d > 0) == (up >= down):
                flag[rows] = np.where(np.isfinite(v.values[rows]), (
                    (raw(v)[rows] - start) / d >= 0.5) * 1.0, np.nan)
        name = f"{v.key} {'rises' if up >= down else 'falls'}"
        table.variables[at] = Variable(name, v.source, "binary", flag, "flag", law=True,
                                       outcome=False)
        table.notes.append(note + "read as a rule that changes, not as an outcome")


def _read_amounts(table: ColumnTable, numbers: list[Variable], keep) -> None:
    """Numbers that units change in steps: a minimum wage, a tax rate, a price, a drinking age.

    They are treatments, next to the yes/no column "minage rises" that some of them became. Where
    places set them they are laws, and laws are no outcomes. A firm sets its price itself, so that
    stays an outcome too. A law is told in its own units unless it changes by shares: a tax goes up
    by a point wherever it was. ``numbers``: the columns before laws were read.
    """
    times = [
        t for t in table.of_kind("time") if table.panel is None or t.source == table.panel.time
    ]
    grids, found = {t.key: {} for t in times}, []
    for v in numbers:
        left = [o for o in table.variables if o.source == v.source]
        if v.kind != "numeric" or not left or any(o.law and o.level is not None for o in left) or (
                v.key not in keep and only_kinds(v.key, raw(v))):
            continue  # set aside, or kinds of something
        read = [unit_of(table, t.values, raw(v), named=v.key in keep, grids=grids[t.key])
                for t in times]
        unit, t = next(((u, t) for (u, why), t in zip(read, times, strict=True) if why is None),
                       (None, None))
        if unit is None:
            continue
        ruled = not any(o is v for o in left) or bool(name_words(unit) & PLACES)
        if ruled and v.transform == "log10" and not by_shares(raw(v), grids[t.key][unit]):
            x = raw(v)  # in the digits of the file: 5.24, and not 5.239999999999999
            own = replace(v, values=np.round(x, 11 - int(np.log10(np.nanmax(x)))),
                          transform="identity")
            table.variables, v = [own if o is v else o for o in table.variables], own
        table.amounts.append(v)
        found.append((v, t.values, grids[t.key][unit], unit))
        if ruled and v.key not in keep:
            v.law, v.outcome = True, False
    for v, *at in found:
        for o in numbers:
            if v.source == o.source or o.key in keep or not all(
                    any(q.source == w.source for q in table.variables) for w in (v, o)):
                continue
            why = repeats(raw(o), raw(v), *at)
            if why is None or any(a.source == o.source for a in table.amounts) and (
                    _original(o, v) and repeats(raw(v), raw(o), *at) is not None):
                continue  # a column of its own, or the one that the other was made from
            table.variables, table.amounts = ([q for q in some if q.source != o.source]
                                              for some in (table.variables, table.amounts))
            table.skipped[o.key] = why.format(v.key)
            table.notes = [n for n in table.notes if not n.startswith(f"{o.key} hardly ever ")]
    there = {v.source for v in table.variables}
    made = computed_from(table.amounts, [
        next((v for v in table.variables if v.key == o.key), o) for o in numbers
        if o.kind == "numeric" and o.source in there]) if table.amounts else {}
    for o in [o for o in numbers if o.key in made and o.key not in keep]:
        table.variables, table.amounts = ([q for q in some if q.source != o.source]
                                          for some in (table.variables, table.amounts))
        table.skipped[o.key] = made[o.key]


def _original(a: Variable, b: Variable) -> bool:
    """Was ``b`` made from ``a``, and not the other way round? What the wage was a year ago is not
    known in the first year. A logarithm has many digits. And what was added to the wage since then
    has fewer different values."""
    def looks(v: Variable) -> tuple[int, bool, int]:
        x = raw(v)[np.isfinite(v.values)]
        return x.size, _step(x) > 1e-6 * np.abs(x).max(), np.unique(x).size

    one, two = looks(a), looks(b)
    return _base_first(a, b) if one == two else one > two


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
    totals: bool = True,
) -> ColumnTable:
    """Read every column of ``df`` into scannable variables.

    ``rows`` is what the rows are called in sentences ("models", "patients").
    ``keep`` names columns to use even if they are computed from others.
    ``max_levels`` caps the category indicators per column (most frequent
    first; the cut is reported in ``notes``). ``min_level_rows`` is the
    support a level, a missingness indicator or its complement needs
    (default ``max(12, 1% of rows)``). Without ``totals`` a series that never falls stays as
    it is: whoever asks about it means its own course.
    """
    df, notes = without_codes(plain_columns(df).reset_index(drop=True))
    unknown = [c for c in ignore if c not in df.columns]
    if unknown:
        raise WrongName("ignore", f"ignored columns not in the table: {unknown}")
    words = {str(c) for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])}
    n = len(df)
    support = rows_needed(n) if min_level_rows is None else int(min_level_rows)
    table = ColumnTable(n=n, variables=[], skipped={}, notes=notes, rows_are=rows)
    seen: dict[bytes, Variable] = {}
    dates: dict[str, np.ndarray | None] = {}  # 2005, 2008 and "never"
    comma = decimal_comma(df)
    about = {c: what for c, what in record_columns(df).items() if not any(
        k == c or k.startswith((f"{c} is reported", f"{c} = ")) for k in keep)}

    echoes = only_repeats(df)

    def add(v: Variable) -> None:
        sig = np.nan_to_num(v.values, nan=-9.87e99).tobytes()
        twin = seen.get(sig)
        if twin is not None:
            if v.key != twin.key:
                twin.aliases.append(v.key)
                twin.pairs.update(v.pairs)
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
        if name in about and about[name][0] != NOTE:
            table.skipped[name] = f"{about[name][1]}, so it is no outcome"
            continue
        s = blanks_missing(df[col])
        present = s.notna().to_numpy()
        n_present = int(present.sum())
        made = 0
        if n_present == 0:
            table.skipped[name] = "empty"
            continue

        reported = present.astype(float)
        if name in echoes:
            other, same = echoes[name]
            reported[same] = 0.0
            table.notes.append(f"{name}: a cell that only repeats {other} counts as not filled in "
                               f"({int(same.sum()):,} of {n_present:,})")
        if enough(reported):
            add(Variable(f"{name} is reported", name, "binary", reported, "reported"))
            made += 1

        values = s[present]
        distinct = values.astype(str).nunique()
        if distinct == 1:
            dates[name] = dates_among_words(s)
            if not made:
                table.skipped[name] = "constant"
            continue

        if pd.api.types.is_datetime64_any_dtype(s):
            stamp = s.dt.tz_localize(None) if getattr(s.dt, "tz", None) is not None else s
            add(Variable(name, name, "time", dates_to_decimal_years(stamp), "date"))
            continue
        answer = yes_no(s)
        if answer is not None:
            add(Variable(name, name, "binary", answer, "flag", after=one_is_later(name)))
            continue

        when = parse_dates(s)
        if when is not None:
            years = np.all(when[np.isfinite(when)] % 1 == 0)  # one number per year needs no month
            add(Variable(name, name, "time", when, "identity" if years else "date"))
            continue
        if pd.api.types.is_numeric_dtype(s):
            number = pd.to_numeric(s, errors="coerce").to_numpy(dtype=float, na_value=np.nan)
        else:
            number = parse_numbers(s, comma)
        coded = number is not None and distinct > 2 and is_code(name, number)
        if coded:
            if distinct == n_present:
                if not made:
                    table.skipped[name] = "row identifier"
                continue
            df[col] = code_text(number)  # state 36 is a category
            values, number = df[col][present], None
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
                later_one = one_is_later(name) if plain else is_calendar_counter(name, v) or None
                add(Variable(key, name, "binary", flag, "flag", after=later_one,
                             other=None if plain else format_number(levels[0]),
                             pairs={} if plain or later_one else {name: tuple(levels.tolist())}))
                continue
            if is_calendar_counter(name, number):
                dated = v.min() >= 1500 and v.max() < 2300 and np.any(v % 1)  # 2005.083
                add(Variable(name, name, "time", number, "date" if dated else "identity"))
                continue
            signs = not pd.api.types.is_numeric_dtype(s) and bool(
                values.astype(str).str.strip().str.endswith("%").mean() > 0.9)
            add(_measured(name, name, number, signs))
            continue

        # ---- text: categories, lists of categories, or free text / names ----
        values, _ = one_spelling(values)
        df[col] = values.reindex(df.index)
        dates[name] = dates_among_words(s)
        text = values.astype(str)
        split = split_cells(text)
        if split is not None:
            _, rows = split
            counts = Counter(t for row in rows for t in dict.fromkeys(row))  # a set has no order
        else:
            rows = [[t] for t in text]
            counts = Counter(text)
        usable = [(t, c) for t, c in counts.most_common() if support <= c <= n_present - support]
        if not usable:
            if split is None and distinct <= 0.5 * n_present:
                table.small[name] = np.full(n, None, dtype=object)
                table.small[name][np.flatnonzero(present)] = text.to_numpy()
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
        if split is None and (after := later(counts)) is not None:  # two periods, no groups
            ind = np.full(n, np.nan)
            ind[where] = (text == after).astype(float)
            before = next(t for t in counts if t != after)
            add(
                Variable(f"{name} = {after}", name, "binary", ind, "flag", after=True, other=before)
            )
            continue
        cat = np.full(n, None, dtype=object)
        cat[where] = text.to_numpy() if split is None else _whole_cells(rows, support)
        table.categories[name] = cat
        for level, _ in usable:
            ind = np.full(n, np.nan)
            ind[where] = [float(level in row) for row in rows]
            add(Variable(f"{name} = {level}", name, "binary", ind, "level", level=level,
                         outcome=not coded))

    dated = with_columns(
        df.drop(columns=list(ignore)), {v.source: v.values for v in table.of_kind("time")})
    clocks = joined_clocks(dated)
    for name, clock in clocks.items():
        add(Variable(name, name, "time", clock, "date"))
        for part in name.split(" + ")[1:]:
            if table.categories.pop(part, None) is not None:  # January is no group of rows
                table.variables = [v for v in table.variables if v.source != part]
                table.skipped[part] = f"a part of {name}"
            for v in (v for v in table.variables if v.source == part):
                v.kind = "numeric" if v.kind == "time" else v.kind  # January comes round again
                v.outcome = False
    dated = with_columns(dated, clocks | {c: x for c, x in dates.items() if x is not None})
    starts = started(dated)
    for name, on in starts.items():
        add(Variable(name, name, "binary", on, "flag"))
    df = df.assign(**starts)
    for date, name in start_dates(dated.assign(**starts)).items():
        df[date] = dated[date]
        table.variables = [v for v in table.variables if v.source != date]
        table.categories.pop(date, None)
        table.skipped[date] = f"the date at which something starts, read as {name}"
    _one_clock(table)
    _before_and_after(table)
    take_apart(table, support, _measured)
    table.panel = _find_panel(df, table)
    for name, cat in table.categories.items():
        table.units[name] = level_ids(cat)
    if table.panel is not None:
        df = _totals_of_panel(df, table)
    if table.panel is None:
        table.cells = _find_cells(df, table, words)
        if table.cells:
            df = _read_cells(df, table)
    _set_records_aside(table, about)
    numbers = table.of_kind("numeric")
    if table.panel is not None:
        if not table.cells:  # a cross table has a group for every firm and every city
            _add_units(df, table)
            _drop_unit_numbers(table, keep)
        _read_laws(table, keep)
    else:
        if not table.cells:
            table.series = _find_series(table)
        if table.series is not None:
            table = even_scales(table, table.series)
        table.pairs = _find_pairs(df, table)
        if not table.cells and table.series is None and table.of_kind("time"):
            _join_categories(table)
    _set_copies_aside(table, keep)
    _set_answers_aside(table, keep)
    if table.series is None:
        _read_amounts(table, numbers, keep)
        _set_zero_flags_aside(table, keep)
        if table.panel is not None:
            _count_copies_once(df, table)
            if totals:
                _read_totals_of_units(df, table)
            _even_scales_of_units(table)
    elif totals:
        _read_totals(table)
        table = even_scales(table, table.series)
    _mark_far(table)
    return table


def _mark_far(table: ColumnTable) -> None:
    """Find the single values that lie far from everything around them, and name them."""
    unit = when = names = None
    if table.panel is not None:
        unit, names = table.units.get(table.panel.unit), table.labels(table.panel.unit)
        when = next((v for v in table.of_kind("time") if v.source == table.panel.time), None)
    panel = unit is not None and when is not None
    for v in table.of_kind("numeric"):
        if not v.outcome or v.law:
            continue
        rows = beyond_all(v.values)
        if panel:
            rows |= off_its_course(v.values, unit, when.values)
        if not rows.any():
            continue
        v.far, at = rows, np.flatnonzero(rows)
        shown = all_of([value_text(x) + (
            f" for {names[i]} in {when.show(when.values[i])}" if panel else "")
            for i, x in zip(at, raw(v)[at])], 3)
        lies, it, slip, case = ("lies", "it", "a mistake", "a case of its own") if (
            at.size == 1) else ("lie", "them", "mistakes", "cases of their own")
        where, what, who = (
            f"far from the values around {it}", "something that happened once", "groups"
        ) if panel else ("far beyond all others", case, table.rows_are)
        table.notes.append(f"{v.key}: {shown} {lies} {where}: {slip} in the table, or {what}. "
                           f"No comparison of {who} counts {it}")


def _set_records_aside(table: ColumnTable, about: dict[str, tuple[str, str]]) -> None:
    """Notes, links and sources are nobody's outcome, cause or group. The rows of one source still
    hang together, so ``categories`` and ``units`` keep them for the checks."""
    named = {*table.cells} | ({table.panel.unit, table.panel.time} if table.panel else set())
    table.about = {c: what for c, (kind, what) in about.items() if kind == NOTE
                   and c not in named and any(v.source == c for v in table.variables)}
    table.records = [v for v in table.variables if v.source in table.about and v.kind != "time"]
    table.variables = [v for v in table.variables if v.source not in table.about]
    for name, what in table.about.items():
        table.skipped[name] = (f"{what}. It is only used to see whether the table was filled in "
                               "differently from some point on")


def _join_categories(table: ColumnTable, most: int = 4) -> None:
    """Searches for drugs in Colorado: what happens may concern one state and one kind only."""
    size = {k: np.unique(table.units[k][table.units[k] >= 0]).size for k in table.grouping()
            if k in table.categories}
    columns = sorted((k for k in size if size[k] >= 2), key=lambda k: -size[k])[:most]
    for i, a in enumerate(columns):
        for b in columns[i + 1:]:
            x, y = table.units[a], table.units[b]
            ok = (x >= 0) & (y >= 0)
            pair = np.unique(x[ok].astype(np.int64) * (int(y.max()) + 1) + y[ok])
            if pair.size < 1.5 * max(size[a], size[b]):
                continue  # cities lie in one state each
            both = np.full(table.n, None, dtype=object)
            both[ok] = [f"{p} · {q}" for p, q in zip(
                table.categories[a][ok], table.categories[b][ok], strict=True)]
            table.names[f"{a} × {b}"] = both


def _whole_cells(rows: list[list[str]], support: int) -> list[str | None]:
    """Cells with several names as groups that share no row: "Academia & Industry", "Industry
    alone". The yes/no columns of the single names overlap, so they are no comparison for each
    other. None for combinations with fewer than ``support`` rows."""
    cells = [tuple(sorted(set(row))) for row in rows]
    counts = Counter(cells)
    joint = {t for cell, c in counts.items() if len(cell) > 1 and c >= support for t in cell}
    return [None if counts[cell] < support else
            f"{cell[0]} alone" if len(cell) == 1 and cell[0] in joint else " & ".join(cell)
            for cell in cells]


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
        by_key[opposite].pairs.update({k: pair[::-1] for k, pair in by_key[name].pairs.items()})
    for name, since in found.once.items():
        by_key[name].once = since
    table.products = found.products
    gone = {*found.reasons, *found.opposites}
    # earlier values and changes are missing at the start: that says nothing about anybody
    gone |= {f"{name} is reported" for name, why in found.reasons.items()
             if why.endswith("earlier") or "change in" in why}
    for name, why in found.reasons.items():
        table.skipped[name] = why
    table.variables = [v for v in table.variables if v.key not in gone]


def _count_copies_once(df: pd.DataFrame, table: ColumnTable) -> None:
    """A number of the town that stands in the row of each of its shops, or the jobless of a state
    in the row of every county. Six copies of 24 towns are 24 towns: only one of them keeps it.
    What a unit keeps all the time, the tax of its state, is no series but tells units apart."""
    place = _place_in_panel(table)
    if place is None:
        return
    order, unit, when = place
    when, ids = np.unique(when, return_inverse=True)[1].ravel(), table.units[table.panel.unit]
    given = {v.key for v in table.amounts}
    said: dict[tuple[str, str], list[str]] = {}
    for v in table.variables:
        if v.kind != "numeric" or v.law or v.key in given or (
                v.source in (table.panel.unit, *table.cells)):
            continue  # a yes/no column also names a group, and a law has its own rule for it
        y = v.values[order]
        ok = np.isfinite(y)
        if not ok.any() or (pd.Series(y[ok]).groupby(unit[ok]).nunique() == 1).all():
            continue
        found = _whose(df, table, order[ok], unit[ok], when[ok], y[ok])
        if found is None:
            continue
        owner, every, whose = found
        rows = np.bincount(unit[ok], minlength=ids.max() + 1)
        first = np.full(rows.size, -1)
        first[unit[ok]] = owner
        seen = np.flatnonzero(rows)
        best = seen[np.lexsort((seen, -rows[seen], first[seen]))]  # the most complete one of each
        one = best[np.r_[True, np.diff(first[best]) != 0]]
        v.values = np.where(np.isin(ids, one), v.values, np.nan)
        said.setdefault((every, whose), []).append(v.key)
    for (every, whose), names in said.items():
        what = names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"
        table.notes.append(f"{what} {'is' if len(names) == 1 else 'are'} the same for every "
                           f"{every}, so each {whose} counts once")


def _whose(df: pd.DataFrame, table: ColumnTable, rows: np.ndarray, unit: np.ndarray,
           when: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, str, str] | None:
    """What a number belongs to, if that has several units: (its id for every row, what the units
    are that repeat the number, what it belongs to). None if each unit has its own, and if all of
    them have the same: that is one series anyway.

    ``rows``: places in the table; ``unit``, ``when`` and ``y`` are theirs."""

    def same(ids: np.ndarray) -> bool:
        """Is there one number for all rows of the same owner and period, and mostly several
        rows?"""
        cell = ids.astype(np.int64) * (int(when.max()) + 1) + when
        by = np.argsort(cell, kind="stable")
        start = np.flatnonzero(np.r_[True, np.diff(cell[by]) != 0])
        low, high = np.minimum.reduceat(y[by], start), np.maximum.reduceat(y[by], start)
        several = np.diff(np.r_[start, cell.size]) > 1
        alike = high - low <= 1e-9 * np.maximum(np.abs(high), np.abs(low))
        return bool(several.mean() >= 0.5 and alike[several].mean() >= 0.98)

    if y.size < 2 or np.ptp(y) == 0 or same(np.zeros(y.size, dtype=int)):
        return None
    clock = table.panel.time
    if table.cells:
        keys = [k for k in table.cells if k != clock]
        name = {k: pd.factorize(df[next(c for c in df.columns if str(c) == k)].astype(str))[0][rows]
                for k in keys}

        def joined(some: list[str]) -> np.ndarray:
            return np.unique(np.column_stack([name[k] for k in some]), axis=0,
                             return_inverse=True)[1].ravel()

        mine = list(keys)
        for k in keys:
            if len(mine) > 1 and same(joined(rest := [o for o in mine if o != k])):
                mine = rest
        if len(mine) == len(keys):
            return None
        return joined(mine), " × ".join(k for k in keys if k not in mine), " × ".join(mine)
    found = None
    for g, level in table.units.items():
        ids = level[rows]
        if g == table.panel.unit or (ids < 0).any() or ids.max() == ids.min():
            continue
        pairs, units = np.unique(np.c_[unit, ids], axis=0)[:, 0], np.unique(unit).size
        size = np.unique(ids).size
        if pairs.size == units and 2 * size <= units and (
                found is None or size < found[0]) and same(ids):
            found = size, ids, g
    return None if found is None else (found[1], table.panel.unit, found[2])


def _set_answers_aside(table: ColumnTable, keep, groups: int = 6) -> None:
    """A poll in print: a row for every answer, a column for every group of people, all in percent.

    All groups prefer about the same answers, so each column rises with each other one. An answer
    that 6.5% of the young give is no place at which that of the old could jump."""
    numbers = table.of_kind("numeric")
    shares = [v for v in numbers if v.top is not None and v.key not in keep]
    if table.panel is not None or table.of_kind("time") or len(shares) < max(
            groups, 0.5 * len(numbers)):
        return
    some = shares[::max(1, len(shares) // 12)]  # a dozen show it as well as a hundred
    alike = pd.DataFrame(np.column_stack([v.values for v in some])).corr(
        "spearman", min_periods=12).to_numpy()[np.triu_indices(len(some), 1)]
    if not np.isfinite(alike).any() or np.nanmedian(alike) < 0.9:
        return
    gone = dict.fromkeys(v.source for v in shares)
    for name in gone:
        table.skipped[name] = (f"one of {len(shares)} columns in percent that all rise and fall "
                               "together: the rows look like the answers of a poll, and answers "
                               "cannot be compared like cases")
    table.variables = [v for v in table.variables if v.source not in gone]


def _set_zero_flags_aside(table: ColumnTable, keep) -> None:
    """A yes/no column that only says where another one is 0, and is called after it, changes with
    it, and by nobody's decision: who publishes something is no longer one without publications. An
    amount that somebody sets is another matter, and so is a shop that is closed: it has no
    visitors, but somebody closed it."""
    given = {v.key for v in table.amounts}
    numbers = [v for v in table.of_kind("numeric") if not v.law and v.key not in given]
    for f in [v for v in table.of_kind("binary") if v.transform == "flag" and v.key not in keep]:
        known = np.isfinite(f.values)
        x = next((v for v in numbers if v.key.lower() in f.key.lower()
                  and (np.isfinite(v.values) >= known).all()
                  and np.array_equal(f.values[known] == 1, raw(v)[known] == 0)), None)
        if x is not None:
            table.skipped[f.key] = f"says where {x.key} is 0, so it goes with {x.key} by definition"
            table.notes.append(f"{f.key} says where {x.key} is 0. It is no cause and no group of "
                               f"its own: whatever changes with it goes with {x.key}")
            table.variables.remove(f)


def _drop_unit_numbers(table: ColumnTable, keep) -> None:
    """City 7 is no more than city 6 (see ``is_unit_number``)."""
    unit = table.panel.unit
    v = next((v for v in table.variables if v.key == unit and v.kind == "numeric"), None)
    if v is not None and unit not in keep and is_unit_number(unit, raw(v)):
        table.variables.remove(v)
        table.skipped[unit] = "names the units of the panel"


def level_ids(values: np.ndarray) -> np.ndarray:
    known = np.array([v is not None for v in values])
    ids = np.full(values.size, -1)
    ids[known] = np.unique(values[known].astype(str), return_inverse=True)[1]
    return ids


def _add_units(df: pd.DataFrame, table: ColumnTable, most: int = 200) -> None:
    """Every panel unit is a group of its own: one state against all others."""
    name = table.panel.unit
    column = next(c for c in df.columns if str(c) == name)
    values = np.array([None if pd.isna(v) else str(v) for v in df[column]], dtype=object)
    table.units[name] = level_ids(values)
    mine = [v for v in table.variables if v.source == name and v.kind == "binary"]
    for v in mine:
        v.outcome = False  # one row per year: its share of the rows cannot change
    have = {v.level for v in mine}
    levels, counts = np.unique(values[values != None].astype(str), return_counts=True)  # noqa: E711
    order = np.argsort(-counts, kind="stable")
    if levels.size > most:
        table.notes.append(f"{name}: comparing the {most} most observed of {levels.size} units")
    for level in levels[order[:most]]:
        if level not in have:
            flag = np.array([np.nan if v is None else float(v == level) for v in values])
            table.unit_flags.append(
                Variable(f"{name} = {level}", name, "binary", flag, "level", level=str(level),
                         outcome=False)
            )
