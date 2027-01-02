"""Who took up a policy, and when: every common way a table records it.

A difference-in-differences needs units, a date and a comparison group. Tables
say this in different ways, and :func:`read_policies` understands all of these
without ever looking at an outcome:

* a yes/no column that switches once in some units, on or off (``law``);
* a number set by rule that steps up or down in some units (``min_wage``), or an amount
  that some units get for a while (``grant``);
* a fixed group column plus an "after" column (``treated``, ``post``), or plus
  nothing at all when the table has just two waves: the later one is "after".

Every other yes/no column gets a role in words, because the reason matters: what
changed for everybody at once has no comparison group, a fixed group has no date,
and what differs among the rows of one unit and period is take-up, which only a
search (SuDDDS) can turn into a group and a date. Dummies for years, units and regions
in a year, and lags, leads and changes of a policy column, repeat what other columns say.

Policies are read at the coarsest level at which units decide together, whether it is
given by names or by numbers. People in a state all get its law at once, so there are as
many experiments as states, not as people, and that number decides how sure anybody can be.

Tables contain slips. A single cell that contradicts the periods around it is left
out, and one unit that behaves oddly is set aside; neither hides the policy.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass, field, replace
from functools import cache, partial

import numpy as np
import pandas as pd
from scipy import stats

from natex.data.levels import one_of
from natex.data.parse import dates_to_decimal_years, decimal_year_to_date, name_words
from natex.sweep.did import _gaps, _one_in, rows_by_place
from natex.words import any_of

ODD = 0.02  # tolerated share of odd rows in a cell, and of odd cells in a table
MOSTLY = 0.8  # share of the changing units (all but one, if few) that must change alike, once
STRAY = 0.05  # share of units that may start apart from the group that decides for them
MAX_PERIODS = 60
_CALENDAR = set("""january february march april may june july august september october november
    december jan feb mar apr jun jul aug sep sept oct nov dec monday tuesday wednesday thursday
    friday saturday sunday mon tue tues wed thu thur thurs fri sat sun""".split())
_BOOKKEEPING = {"error", "errors", "imputed", "interpolated", "outlier", "outliers"}
_TREATED = ("treat", "expos", "interven", "reform", "program", "adopt", "particip")


@dataclass(frozen=True)
class Policy:
    """Something that starts at some date in some units and not (yet) in others."""

    name: str  # "law", "end of tax", "higher min_wage", "any grant", "treated (2005)"
    column: str  # the column it was read from
    unit: str  # the column whose values take it up
    on: np.ndarray  # per row: 1 in force, 0 not (yet), NaN leave this row out
    left_out: int = 0  # units with it from the start, or going back and forth
    slips: int = 0  # single cells that contradict the periods around them, left out as well
    ended: int = 0  # units in which it lasted only for a while, the time after it left out
    follows: str | None = None  # a column with only two values that decided, or could have
    until: float | None = None  # from then on the other value has it as well; left out
    within: str | None = None  # a group with more of it than others: units are compared inside
    together: tuple[str, ...] = ()  # other policies that start in the same units on the same dates
    trait: bool = False  # a lasting trait and a common date: nothing says it was for this group
    guessed: bool = False  # nothing in the table says that anything happened to anybody then
    shared: tuple[str, int] | None = None  # (column, n): its values decided, n times in all

    def dates(self, unit: np.ndarray, time: np.ndarray) -> pd.Series:
        """First period with the policy per unit (inf: never), units left out excluded."""
        return _starts(unit, time, self.on)

    def starts_in(self, date: float, unit: np.ndarray, time: np.ndarray) -> bool:
        """Does it start somewhere in the period of this date, or in the next one if the date
        lies between two?"""
        last = time[time <= date].max(initial=-np.inf)
        following = time[time >= date].min(initial=np.inf)
        return bool(np.isfinite(following - last)
                    and self.dates(unit, time).between(last, following).any())


@dataclass
class Reading:
    """The policies of a table, and what every other candidate column turned out to be."""

    policies: list[Policy] = field(default_factory=list)
    groups: list[str] = field(default_factory=list)  # fixed yes/no columns: who, but not when
    everyone: dict[str, float] = field(default_factory=dict)  # changed for all at that date
    common: dict[str, np.ndarray] = field(default_factory=dict)  # all such columns, 1 once changed
    take_up: list[str] = field(default_factory=list)  # differs within units, or on and off
    answers: list[str] = field(default_factory=list)  # yes/no, from new people every period
    one_of: dict[str, set[str]] = field(default_factory=dict)  # yes/no column -> its alternatives
    cut_from: dict[str, set[str]] = field(default_factory=dict)  # "under 25" -> age
    roles: dict[str, str] = field(default_factory=dict)  # column -> what it was read as
    combined: dict[str, np.ndarray] = field(default_factory=dict)  # units made of two columns
    notes: list[str] = field(default_factory=list)  # what was declared and is not in the table


def smallest_p(dates: pd.Series, place: np.ndarray | None = None) -> float:
    """The smallest p-value that re-assigning the policy among the units, or among those of the
    same ``place``, can reach."""
    parts = dates.groupby(np.zeros(dates.size) if place is None else place)
    return float(np.prod([_one_in(first.to_numpy(dtype=float)) for _, first in parts]))


def late_entrants(ids: np.ndarray, t: np.ndarray, on: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Rows of units first seen after the policy had started somewhere, if they are in the way.

    A p-value hands the policy's dates to other units, and a unit can only be given a
    date before which it was seen. A few units that enter late make nearly every such
    assignment impossible. They are left out unless that costs half of the treated.
    """
    ok = (ids >= 0) & np.isfinite(t) & np.isfinite(on) & np.isfinite(y)
    none, size = np.zeros(ids.size, dtype=bool), int(ids.max(initial=-1)) + 1
    entry = _first(size, ids[ok], t[ok])
    start = _first(size, ids[ok & (on == 1)], t[ok & (on == 1)])
    usable = np.isfinite(entry) & (entry < start)
    dates = np.sort(start[usable])
    treated = np.isfinite(start) & usable
    if not treated.any():
        return none
    chance = np.prod(1 - np.searchsorted(dates, entry[usable], side="right") / dates.size)
    late = usable & (entry >= dates[0])
    if chance >= 0.8 or (treated & ~late).sum() < treated.sum() / 2:
        return none
    return (ids >= 0) & late[ids]


def unit_changes(
    Y: np.ndarray, first: np.ndarray, periods: np.ndarray, place: np.ndarray | None = None
) -> np.ndarray:
    """Each unit's change from before to after, net of how the untreated units (of the same
    ``place``) moved.

    ``Y`` has one row per unit and one column per period (NaN: not observed), and
    ``first`` the period in which each unit's policy starts (inf: never). For a unit
    with the policy the change is its own effect. For one without, it is the change
    around the typical date, over as long a time as a treated unit is usually seen, which
    shows what happens to a unit by chance alone.
    """
    seen, treated = np.isfinite(Y), np.isfinite(first)
    gap, _ = _gaps(np.where(seen, Y, 0.0), seen, first, periods,
                   None if place is None else rows_by_place(place))
    ok = np.isfinite(gap)
    typical = np.median(first[treated]) if treated.any() else np.nan
    start = np.searchsorted(periods, np.where(treated, first, typical))
    since = np.arange(periods.size) - start[:, None]
    if treated.any():
        enter = seen[treated].argmax(axis=1) - start[treated]
        leave = periods.size - 1 - seen[treated][:, ::-1].argmax(axis=1) - start[treated]
        ok &= treated[:, None] | ((since >= np.median(enter)) & (since <= np.median(leave)))
    after = since >= 0
    total = [np.where(ok & side, gap, 0.0).sum(axis=1) for side in (after, ~after)]
    count = [(ok & side).sum(axis=1) for side in (after, ~after)]
    with np.errstate(divide="ignore", invalid="ignore"):
        return total[0] / count[0] - total[1] / count[1]


def is_date(t: np.ndarray | float) -> bool:
    """Decimal years, unlike whole years or a counter such as letters per year (0.25 to 10)."""
    t = np.atleast_1d(t)[np.isfinite(np.atleast_1d(t))]
    return bool(t.size and np.any(t != np.round(t)) and 1000 <= t.min() and t.max() < 3000)


def show_time(x: float, dated: bool = False) -> str:
    """2005, Mar 2005 for a decimal year, and 4.5 for a count of hours. Where all periods are
    ``dated``, 2005.0 is January."""
    if dated or is_date(x):
        return decimal_year_to_date(x).strftime("%b %Y")
    return f"{x:.0f}" if x == round(x) else f"{x:.4g}"


def plain(v: object) -> str:
    """The value of a unit column as people write it: 12, not 12.0."""
    return str(int(v)) if isinstance(v, float) and v.is_integer() else str(v)


def group_name(column: str, values: Sequence[object]) -> str:
    """"state = CA or NY". A yes/no column that is called "job = cook" names its own group."""
    names = [plain(v) for v in values]
    if " = " in column and names in (["1"], ["0"]):
        return column if names == ["1"] else f"not {column}"
    return f"{column} = {any_of(names)}"


def periods_of(t: np.ndarray) -> np.ndarray:
    """Dates grouped into months, quarters or years (counters into equal steps) when there
    are too many different ones to see several units in each. A table with one date per month
    keeps its months, up to 20 years of them."""
    ok = np.isfinite(t)
    known, back = np.unique(t[ok], return_inverse=True)
    if known.size <= MAX_PERIODS:
        return t
    span = float(np.ptp(known))
    if not is_date(known):
        whole = np.all(known == np.round(known))
        width = np.ceil(span / MAX_PERIODS) if whole else span / MAX_PERIODS
        return np.floor(t / width + 1e-9) * width
    day = pd.DatetimeIndex([decimal_year_to_date(x) for x in known])
    if known.size <= 240 and not (day.year * 12 + day.month).duplicated().any():
        return t
    months = next((m for m in (1, 3) if span * 12 / m <= MAX_PERIODS), 12)
    out = np.full(t.shape, np.nan)
    out[ok] = dates_to_decimal_years(pd.to_datetime(pd.DataFrame(
        {"year": day.year, "month": (day.month - 1) // months * months + 1, "day": 1})))[back]
    return out


def _seasons(columns: Collection[str]) -> list[str]:
    """Yes/no columns for months or weekdays, if there are at least three of them."""
    found = [c for c in columns if c.lower() in _CALENDAR]
    return found if len(found) >= 3 else []


def unit_columns(df: pd.DataFrame, t: np.ndarray, candidates: Sequence[str]) -> list[str]:
    """Columns whose values are followed over time side by side, fewest values first and names
    before numbers.

    Columns with only two values come last: they often name the arms of the
    comparison ("treated", "control") and not the units that were treated. Both have
    to be there from the first period to the last, or (nearly) all the time, or the
    column is something that people get. A column that has one value for everybody at
    a time (a law for all) names no units, nor does the name of the month or of the
    weekday.
    """
    size, seasons = {}, _seasons(candidates)
    for c in dict.fromkeys(c for c in candidates if c not in seasons):
        if {str(v).lower() for v in df[c].dropna().unique()[:32]} <= _CALENDAR:
            continue
        d = pd.DataFrame({"u": df[c].to_numpy(), "t": t}).dropna().drop_duplicates()
        seen, at_once = d.groupby("u").size(), d.groupby("t").size()
        beside = at_once >= 2
        got = seen.size == 2 and not (beside.iloc[0] and beside.iloc[-1])
        if (2 <= seen.size <= len(df) / 2 and seen.median() >= 2
                and beside.mean() >= (0.9 if got else 0.5)):
            size[c] = int(seen.size)
    return sorted(size, key=lambda c: (
        size[c] == 2, size[c], pd.api.types.is_numeric_dtype(df[c])))


def followed(ids: np.ndarray, t: np.ndarray) -> bool:
    """Is one row one unit at one time? A state with its people is not followed row by row,
    nor is a trade in interviews with new people every year."""
    return bool(pd.Series(t).groupby([ids, t]).size().median() <= 1)


def _cells(ids: np.ndarray, t: np.ndarray, x: np.ndarray) -> pd.DataFrame:
    """One line per unit and period, sorted, with the values found there."""
    ok = (ids >= 0) & np.isfinite(t) & np.isfinite(x)
    d = pd.DataFrame({"u": ids[ok], "t": t[ok], "x": x[ok]})
    return d.groupby(["u", "t"], sort=True)["x"].agg(["mean", "min", "max"]).reset_index()


def _first(size: int, who: np.ndarray, when: np.ndarray) -> np.ndarray:
    out = np.full(size, np.inf)
    np.minimum.at(out, who, when)
    return out


def _slips(ids: np.ndarray, t: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Rows of cells that contradict the unit's previous and next period, which agree.

    They count as slips while they are rare and the column still says something without
    them, a date or a group. A flood that lasts one year in one state is no slip.
    """
    c = _cells(ids, t, p)
    u, v = c["u"].to_numpy(), c["mean"].to_numpy()
    odd = np.zeros(len(c), dtype=bool)
    odd[1:-1] = (u[2:] == u[:-2]) & (v[2:] == v[:-2]) & (np.abs(v[1:-1] - v[:-2]) == 1)
    rare = 0 < odd.sum() <= max(1, ODD * len(c))
    if not rare or c["mean"][~odd].nunique() == 1:
        return np.zeros(t.size, dtype=bool)
    cells = pd.MultiIndex.from_arrays([u[odd], c["t"].to_numpy()[odd]])
    return pd.MultiIndex.from_arrays([ids, t]).isin(cells)


def _starts(ids: np.ndarray, t: np.ndarray, on: np.ndarray) -> pd.Series:
    """When the policy starts in every group that is observed; infinite if it never does."""
    known = (ids >= 0) & np.isfinite(on) & np.isfinite(t)
    first = _first(int(ids.max()) + 1, ids[known & (on == 1)], t[known & (on == 1)])
    return pd.Series(first).loc[np.unique(ids[known])]


def _says_when(value: pd.Series, first: pd.Series) -> bool:
    """Are the values of some groups the dates at which their policy starts, or a fixed time off?"""
    away = (first - value.reindex(first.index))[np.isfinite(first)].to_numpy()
    if away.size == 1:
        return bool(np.abs(away[0]) <= 2)
    return pd.Series(np.round(away)).value_counts().max() >= 0.75 * away.size


def _restates(value: pd.Series, first: pd.Series) -> bool:
    """Is a column just the policy in other words, such as the year of adoption or how much of
    it there was?

    Then a whole group starts together by construction, which says nothing about who decided.
    Such a column has one value per date, numbers that are the date or a fixed time off it, or
    the number 0 for exactly those who never get the policy.
    """
    never = np.isinf(first)
    return bool(first.size <= first.nunique() or _says_when(value, first) or (
        never.any() and np.array_equal(value.reindex(first.index) == 0, never)))


def _all_at_once(x: pd.Series, ids: np.ndarray, t: np.ndarray, on: np.ndarray,
                 followed: bool) -> bool:
    """Did the date decide about a policy, and not the groups in ``x``?

    Then the last of them has it a period after the first. A law of July 1987 holds in half
    of the months in that year, and in all of them a year later. Units that are ``followed``
    may do so by their own choice, unless the later ones of them start first, as months do.
    """
    first = _starts(ids, t, on)
    if not np.isfinite(first).all() or ((first.min() < t) & (t < first.max())).any():
        return False
    late = pd.Series(ids).map(first > first.min()).to_numpy(dtype=float)
    return not followed or bool(np.nanmax(late) and is_cut(x, late) and
                                x[late == 1].max() < x[late == 0].min())


def _is_multiple(x: np.ndarray, y: np.ndarray) -> bool:
    """Is x just y times a constant wherever it is not zero: education in 1984, else 0?"""
    both = np.isfinite(x) & np.isfinite(y) & (x != 0) & (y != 0)
    ratio = x[both] / y[both]
    return bool(np.unique(y[both]).size > 1 and np.ptp(ratio) <= 1e-9 * np.abs(ratio[0]))


def _together(fine: np.ndarray, coarse: np.ndarray, t: np.ndarray, own: np.ndarray,
              group: np.ndarray) -> bool:
    """Did the coarser groups decide, and not the finer units one by one?

    ``own`` is a policy as read for the units and ``group`` as read for the groups. Nearly
    all units need a group and have to start with it (or a period apart), nearly none may be
    left without the policy in a group that has it, and some must share a group: a town that
    is the only one of its region in the table says nothing about regions.
    """
    if np.mean(coarse[(fine >= 0) & np.isfinite(own)] >= 0) < 1 - STRAY:
        return False
    ok, place = (fine >= 0) & (coarse >= 0) & np.isfinite(t), np.unique(t, return_inverse=True)[1]
    size, rows = int(fine.max()) + 1, ok & (own == 1) & (group == 1)
    a, b = (_first(size, fine[ok & (x == 1)], place[ok & (x == 1)]) for x in (own, group))
    with np.errstate(invalid="ignore"):
        agree = np.abs(a - b) <= 1
    without = np.bincount(fine[ok & (own == 0) & (group == 1)], minlength=size) > 0
    return bool((np.isfinite(a) & ~agree).sum() <= STRAY * np.isfinite(a).sum()
                and (without & ~agree).sum() <= STRAY * np.isfinite(b).sum()
                and np.unique(coarse[rows]).size < np.unique(fine[rows]).size)


def _decisions(fine: np.ndarray, coarse: np.ndarray, t: np.ndarray, own: np.ndarray) -> int:
    """How often it was decided, if groups decided for some of their units; else 0. A state's
    law may cover its young only.

    Treated units of the same group then always start together, on dates that differ between
    groups.
    """
    ok = (fine >= 0) & (coarse >= 0) & np.isfinite(t) & np.isfinite(own)
    d = pd.DataFrame({"u": fine[ok], "g": coarse[ok], "t": np.where(own[ok] == 1, t[ok], np.inf)})
    d = d.sort_values("t").groupby("u").first()
    treated = np.isfinite(d["t"])
    dates, n = d[treated].groupby("g")["t"].nunique(), d["t"][treated].nunique()
    if (dates == 1).sum() < (1 - STRAY) * len(dates):
        return 0
    return len(dates) if 3 <= n < len(dates) <= treated.sum() / 2 else 0


def _spread(
    place: np.ndarray, first: pd.Series, inside: np.ndarray | None = None
) -> tuple[float, float]:
    """Do some groups of units have a policy more often than others? Returns the logarithm of the
    probability of such differences by chance, and how much the groups say about who has it (0
    nothing, 1 everything).

    ``place`` holds the group of every unit and ``first`` its date. Counted at the date by which
    about half of the units had the policy. With ``inside`` (larger groups) a group is only
    measured against others in the same larger one.
    """
    early = min((first <= x for x in np.unique(first[np.isfinite(first)])),
                key=lambda e: abs(e.mean() - 0.5)).to_numpy()
    own = place[first.index]
    known, chi2, df = own >= 0, 0.0, 0
    around = np.zeros(own.size, dtype=int) if inside is None else inside[first.index]
    for g in np.unique(around[known]) if early.sum() > 1 else ():
        m = known & (around == g)
        at = np.unique(own[m], return_inverse=True)[1]
        table = np.array([np.bincount(at[side[m]], minlength=at.max() + 1)
                          for side in (early, ~early)])
        if table.shape[1] > 1 and table.any(axis=1).all():
            more = stats.chi2_contingency(table, correction=False)
            chi2, df = chi2 + more.statistic, df + more.dof
    return (float(stats.chi2.logsf(chi2, df)), float(chi2 / known.sum())) if df else (0.0, 0.0)


def _inside(fine: np.ndarray, coarse: np.ndarray) -> bool:
    """Does each group of units lie in a single one of the coarser groups, or is it the same?"""
    pairs = np.unique(np.c_[fine, coarse][(fine >= 0) & (coarse >= 0)], axis=0)
    return len(pairs) == np.unique(pairs[:, 0]).size


def _oddballs(changed: np.ndarray, clean: np.ndarray) -> bool:
    """Do too many of the units that changed do so in another way than the clean ones?"""
    return not clean.any() or (changed & ~clean).sum() > max(1, (1 - MOSTLY) * changed.sum())


def _for_everybody(
    t: np.ndarray, p: np.ndarray, within: bool = False
) -> tuple[float | None, np.ndarray] | None:
    """(date, 1 while it lasts) of a yes/no column that is the same in all rows of a period.

    The date is None when it comes and goes. None when it differs between rows. With ``within``
    it may do so in one period, in which it starts or ends: the next one is the first full one.
    """
    d = _cells(np.zeros(t.size, dtype=int), t, p)
    pure = (d["min"] == d["max"]).to_numpy()
    when, v = d["t"].to_numpy()[pure], d["min"].to_numpy()[pure]
    turn, odd = np.flatnonzero(np.diff(v) != 0) + 1, d["t"].to_numpy()[~pure]
    if odd.size and not (within and odd.size == turn.size == 1
                         and when[turn[0] - 1] < odd[0] < when[turn[0]]):
        return None
    if turn.size > 2:
        return None, p
    date = float(when[turn[0]]) if turn.size else None
    return date, np.where(np.isfinite(p) & ~np.isin(t, odd), p != v[:1], np.nan)


def _dummies(
    flags: dict[str, np.ndarray], t: np.ndarray, units: dict[str, np.ndarray], df: pd.DataFrame,
    named: Collection[str],
) -> dict[str, str]:
    """Yes/no columns that only repeat the time or a unit column, one for each of its values.

    A single one may be a design: the year of a reform, the treated state. Two for
    different periods, or three for different units, are a way to write down years and units.
    So are three for the same units, each in one period: a region in 2003, in 2004, ...
    """
    out = {c: "marks a month or a day of the week" for c in _seasons(flags)}
    out |= {c: "says how a value was recorded" for c in flags
            if _BOOKKEEPING & name_words(c) and c not in named}
    periods = [t, np.floor(t)] if is_date(t) else [t]  # months, and the years they are in
    for name, key, enough in [*((None, when, 2) for when in periods),
                              *((u, ids, 3) for u, ids in units.items())]:
        ok, marks = np.isfinite(key) & ((name is None) | (key >= 0)), {}
        for c, p in flags.items():
            if name is not None and (c in named or _names_a_treatment(c)):
                continue  # the treated state, next to a column for every other state
            rows = np.flatnonzero(ok & (p == 1))
            if c != name and rows.size and np.all(key[rows] == key[rows[0]]) and not np.any(
                    p[ok & (key == key[rows[0]])] == 0):
                marks[c] = rows[0]
        if len({key[r] for r in marks.values()}) >= enough:
            for c, r in marks.items():
                out.setdefault(c, f"marks the period {show_time(key[r])}" if name is None
                               else f"marks one {name}: {plain(df[name].iloc[r])}")
    single = {c: rows for c, p in flags.items()
              if (rows := np.flatnonzero((p == 1) & np.isfinite(t))).size and np.ptp(t[rows]) == 0}
    when = np.unique([t[rows[0]] for rows in single.values()])
    for name, ids in units.items() if when.size >= 3 else ():
        cells = pd.DataFrame({"u": ids, "t": t})[(ids >= 0) & np.isin(t, when)].drop_duplicates()
        always = cells.groupby("u").size().loc[lambda n: n == when.size].index
        sets: dict[frozenset, list[str]] = {}
        for c, rows in single.items():
            sets.setdefault(frozenset(np.unique(ids[rows])) & frozenset(always), []).append(c)
        for who, alike in sets.items():
            if who and len({t[single[c][0]] for c in alike}) >= 3:
                for c in alike:
                    out.setdefault(c, f"marks {show_time(t[single[c][0]])} in some {name} values, "
                                      "one of a set")
    return out


def _event_study(
    flags: dict[str, np.ndarray], policies: list[Policy], units: dict[str, np.ndarray],
    t: np.ndarray,
) -> dict[str, str]:
    """Yes/no columns that together mark the periods around the start of a policy.

    "Two years before the law", "the year after": at least three columns close to each other,
    each at the same distance from one start in nearly all of its rows. The last one may stand
    for all later periods, the first for all earlier ones. The policy itself lasts, and the
    columns are told from it, not the other way round.
    """
    place, out = np.unique(t, return_inverse=True)[1], {}
    for r in policies:
        ids = units[r.unit]
        begin = _first(int(ids.max()) + 1, ids[r.on == 1], place[r.on == 1])
        since = np.where((ids >= 0) & np.isfinite(t), place - begin[ids], -np.inf)
        within, marks = np.isfinite(since), {}
        for c, x in flags.items():
            distance, n = np.unique(since[x == 1], return_counts=True)
            if n.size and n.max() >= 0.9 * n.sum() and np.isfinite(distance[n.argmax()]):
                marks[c] = distance[n.argmax()]
        near = np.unique(list(marks.values()))
        if near.size < 3 or near.size <= np.ptp(near) / 2:
            continue
        lasting = [p for p in policies if p.column not in marks
                   and within[p.on == 1].mean() >= MOSTLY
                   and np.isin(np.unique(ids[r.on == 1]), ids[p.on == 1]).mean() >= MOSTLY]
        if not lasting:
            continue
        law = max(lasting, key=lambda p: (p.on == 1).sum())
        for c, x in flags.items():
            if c != law.column and any(np.mean((x == 1) == side) > 0.99 for side in (
                    since > near[-1], within & (since < near[0]))):
                marks[c] = np.nan
        for c in marks:
            out.setdefault(c, f"marks a time before or after {law.name} starts, one of a set")
    return out


def terms_of_one_period(
    df: pd.DataFrame, t: np.ndarray, columns: Collection[str]
) -> dict[str, str]:
    """Numbers that are zero for everybody outside a single period, with their role in words.

    "Schooling in 1974", "schooling in 1976" and so on: a set of them, each for another
    period, was made for a regression. Nobody decided any of them, and none is an outcome.
    """
    when = {}
    for c in columns:
        x = pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=float)
        periods = np.unique(t[np.isfinite(x) & (x != 0)])
        if periods.size == 1 and np.unique(x[t == periods[0]]).size > 2:
            when[c] = float(periods[0])
    return {} if len(set(when.values())) < 2 else {
        c: f"zero outside {show_time(d)}, one of a set for different periods"
        for c, d in when.items()}


def switched_off_copies(
    df: pd.DataFrame, t: np.ndarray, columns: Collection[str]
) -> dict[str, str]:
    """Products of another column and a dummy for some periods, with their role in words.

    Tables made for regressions carry them (log distance times "sold in 1981"). In the other
    periods they are zero for everybody, so they would "jump" wherever the original is large.
    """
    out, period = {}, pd.factorize(t)[0]
    numbers = {c: df[c].to_numpy(dtype=float) for c in df.select_dtypes("number").columns}
    for c in columns:
        x = numbers[c]
        on = pd.Series(x != 0).groupby(period).transform("any").to_numpy()
        if on.all() or not on.any() or np.unique(x[on]).size == 1:
            continue
        for other, y in numbers.items():
            if other != c and (y[~on] != 0).any() and np.array_equal(y[on], x[on], equal_nan=True):
                out[c] = f"{other}, set to zero in other periods"
                break
    return out


def made_for_regressions(
    df: pd.DataFrame, t: np.ndarray, unit: str, columns: Collection[str]
) -> dict[str, str]:
    """Columns that only combine units and time (a trend for one state), with their role in words.

    They follow a straight line in every unit, or one and the same path of three or more values
    in all units in which they change at all. Nothing that was measured does that, and as an
    outcome a trend for one state "breaks away" from all others.
    """
    ids, out = pd.factorize(df[unit])[0], {}
    for c in columns:
        cells = _cells(ids, t, pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=float))
        Y = cells.pivot(index="u", columns="t", values="mean")
        periods, Y = Y.columns.to_numpy(dtype=float), Y.to_numpy()
        tiny = 1e-9 * float(np.nanmax(np.abs(Y), initial=0.0))
        if (cells["max"] - cells["min"] > tiny).mean() > ODD:
            continue  # people of one unit and period differ
        Y = Y[np.nanmax(Y, axis=1) - np.nanmin(Y, axis=1) > tiny] if tiny else Y[:0]
        seen = np.isfinite(Y)
        if not len(Y) or np.median(seen.sum(axis=1)) < 4:
            continue
        x = np.where(seen, periods, np.nan)
        x -= np.nanmean(x, axis=1, keepdims=True)
        y = Y - np.nanmean(Y, axis=1, keepdims=True)
        slope = np.nansum(x * y, axis=1, keepdims=True) / np.nansum(x**2, axis=1, keepdims=True)
        if np.nanmax(np.abs(y - slope * x)) <= tiny:
            out[c] = f"a straight line over time in every {unit}"
            continue
        if len(Y) == 1:
            continue
        rest, _ = _gaps(np.where(seen, Y, 0.0), seen, np.full(len(Y), np.inf), periods)
        path = Y[np.argmax(seen.sum(axis=1))]
        if np.nanmax(np.abs(rest)) <= tiny and np.unique(path[np.isfinite(path)]).size >= 3:
            out[c] = f"made of {unit} and time: where it changes, it always changes in the same way"
    return out


def _is_fixed(ids: np.ndarray, t: np.ndarray, p: np.ndarray) -> bool:
    by_unit = _cells(ids, t, p).groupby("u")
    return bool(by_unit.size().max() > 1 and
                (by_unit["min"].min() == by_unit["max"].max()).all())


def is_cut(x: pd.Series, p: np.ndarray) -> bool:
    """Is a yes/no column "more (or less) than so many" of a number? Then nobody chose the group."""
    if not pd.api.types.is_numeric_dtype(x):
        return False
    sides = [x[p == side].dropna() for side in (0, 1)]
    return sides[0].max() < sides[1].min() or sides[1].max() < sides[0].min()


def _switch(ids: np.ndarray, t: np.ndarray, p: np.ndarray) -> tuple[bool, np.ndarray, int] | None:
    """(ends, on, units left out) when units switch a yes/no column once.

    A unit that later switches back counts until then. In a period of a switch
    some rows, or some months, may still be without the policy; it is skipped.
    """
    c, size = _cells(ids, t, p), int(ids.max()) + 1
    value = np.where(c["mean"] >= 1 - ODD, 1, np.where(c["mean"] <= ODD, 0, -1))
    pure = value >= 0
    u, when, v = c["u"].to_numpy()[pure], c["t"].to_numpy()[pure], value[pure]
    if u.size < 2:
        return None
    same = u[1:] == u[:-1]
    ups = np.bincount(u[1:][same & (v[1:] > v[:-1])], minlength=size)
    downs = np.bincount(u[1:][same & (v[1:] < v[:-1])], minlength=size)
    start = np.full(size, -1)
    start[u[::-1]] = v[::-1]
    moved, row = ups + downs > 0, np.where(ids >= 0, ids, 0)
    ways = []
    for old, to in ((0, ups), (1, downs)):
        once = moved & (start == old) & (to == 1)
        if not _oddballs(moved, once):
            ways.append((once | (~moved & (start == old)), once, old))
    if not ways:
        return None
    used, once, old = max(ways, key=lambda way: way[0].sum())  # keeps the most units
    begin = _first(size, u, np.where(v != old, when, np.inf))
    back = _first(size, u, np.where((v == old) & (when > begin[u]), when, np.inf))
    before = -_first(size, u, np.where(when < begin[u], -when, np.inf))
    last = -_first(size, u, np.where((v != old) & (when < back[u]), -when, np.inf))
    odd_u, odd_t = c["u"].to_numpy()[~pure], c["t"].to_numpy()[~pure]
    turning = once[odd_u] & (((odd_t > before[odd_u]) & (odd_t < begin[odd_u]))
                             | ((odd_t > last[odd_u]) & (odd_t < back[odd_u])))
    if (~turning).sum() > ODD * len(c):
        return None  # rows of one unit and period differ: take-up, not a policy
    on = np.where(once[row] & (t >= begin[row]), 1.0, 0.0)
    skip = once[row] & (((t > before[row]) & (t < begin[row]))
                        | ((t > last[row]) & np.isfinite(back[row])))
    on[(ids < 0) | ~used[row] | skip] = np.nan
    return bool(old), on, int(np.unique(u).size - used.sum())


def _by_parts_of_periods(ids: np.ndarray, t: np.ndarray, x: np.ndarray) -> bool:
    """Is this share really a yes/no state, 0.25 when it began in October?

    Then nearly all values are 0 or 1, and what lies between is a single period.
    """
    c = _cells(ids, t, x)
    u, part = c["u"].to_numpy(), ((c["mean"] > 0) & (c["mean"] < 1)).to_numpy()
    in_a_row = part[1:] & part[:-1] & (u[1:] == u[:-1])
    return bool(0 < part.mean() <= 1 - MOSTLY and in_a_row.sum() <= ODD * part.sum()
                and (c["max"] - c["min"]).max() == 0)


def _steps(
    ids: np.ndarray, t: np.ndarray, x: np.ndarray, declared: bool
) -> list[tuple[str, np.ndarray, int]]:
    """("higher" or "lower", on, units left out) when a number set by rule steps in some units.

    Set by rule means that apart from the step it changes by exactly the same
    amount everywhere (often by nothing), which measured quantities never do. In
    fewer than five periods the two cannot be told apart, so the column must then be
    ``declared`` as the treatment; such a column may also step more than once.
    """
    c, size, unit = _cells(ids, t, x), int(ids.max()) + 1, 1e-6 * float(np.nanmax(np.abs(x)))
    if unit == 0 or np.mean(c["max"] - c["min"] <= unit) < 1 - ODD:
        return []
    u, when, v = (c[k].to_numpy() for k in ("u", "t", "mean"))
    same = u[1:] == u[:-1]
    d = pd.DataFrame({"u": u[1:][same], "a": when[:-1][same], "b": when[1:][same],
                      "step": np.round((v[1:] - v[:-1])[same] / unit)})
    long = d.groupby("u").size().median() >= 4 if len(d) else False
    if not (long or declared) or d.empty:
        return []
    if long:  # a steady trend is no step
        d["step"] -= d.groupby("u")["step"].transform("median")
    usual = d.groupby(["a", "b"])["step"].transform(
        lambda s: 0.0 if (s.abs() <= 1).any() else s.mode().iloc[0])
    dev = (d["step"] - usual).to_numpy()
    moves = np.abs(dev) > 1
    who, sign = d["u"].to_numpy()[moves], np.sign(dev[moves])
    n = np.bincount(who, minlength=size)
    net = np.bincount(who, weights=sign, minlength=size)
    tidy = (n > 0) & (np.abs(net) == n) & (declared | (n == 1))
    if _oddballs(n > 0, tidy):
        return []
    begin = _first(size, who, d["b"].to_numpy()[moves])
    row, out = np.where(ids >= 0, ids, 0), []
    for word, way in (("higher", 1), ("lower", -1)):
        mine = tidy & (np.sign(net) == way)
        if mine.any():
            on = np.where(mine[row] & (t >= begin[row]), 1.0, 0.0)
            on[(ids < 0) | ((n > 0) & ~mine)[row]] = np.nan
            out.append((word, on, int(((n > 0) & ~mine).sum())))
    return out


def _amounts(
    ids: np.ndarray, t: np.ndarray, x: np.ndarray, declared: bool
) -> list[tuple[str, np.ndarray, int]]:
    """("any" or "end of", on, units left out) when some units get an amount and none before.

    A grant may end again and differ between units. One that nobody ``declared`` as the
    treatment must be the same in all of its periods, at least two, and most rows must have
    none: a number of strikes is zero in most years too, but does not come twice alike.
    """
    if not declared and np.sum(x == 0) < np.isfinite(x).sum() / 2:
        return []
    found = _switch(ids, t, np.where(np.isfinite(x), x != 0, np.nan))
    if found is None:
        return []
    ends, on, left_out = found
    if not declared:
        paid = _cells(ids, t, np.where(on == 1, x, np.nan)).groupby("u")
        spread = paid["max"].max() - paid["min"].min()
        steady = (spread <= 1e-6 * np.nanmax(np.abs(x))) & (paid.size() >= 2)
        if ends or steady.mean() < MOSTLY:
            return []
    return [("end of" if ends else "any", on, left_out)]


def _one_of_each(
    policies: list[Policy], units: dict[str, np.ndarray], t: np.ndarray
) -> tuple[list[Policy], dict[str, str]]:
    """The policies that say something of their own, and what the other columns repeat.

    A column whose name contains that of a policy and that starts with it in every
    unit, or the same few periods later or earlier, is its copy, lag, lead or change.
    Under another name it may be a second policy, but no data can tell the two apart:
    the one that lasts longer is kept and names the other (``together``).
    """
    periods, roles = np.unique(t[np.isfinite(t)]), {}
    starts = {p.name: p.dates(units[p.unit], t) for p in policies}

    def delay(p: Policy, q: Policy) -> int | None:
        """By how many periods q follows p, if by the same number in every unit."""
        a, b = starts[p.name].align(starts[q.name], join="inner")
        if p.unit != q.unit or not np.isfinite(a).any() or not np.isfinite(b).any():
            return None
        a, b = (np.where(np.isfinite(x), np.searchsorted(periods, x), 10**6) for x in (a, b))
        for k in range(-4, 5):
            due = np.where((a + k < 0) | (a + k >= periods.size), 10**6, a + k)
            if np.array_equal(due, b):
                return k
        return None

    kept: list[Policy] = []
    for q in sorted(policies, key=lambda q: len(q.column)):
        for p in kept:
            k = delay(p, q) if p.column.lower() in q.column.lower() else None
            if k or (k == 0 and (q.on == 1).sum() <= (p.on == 1).sum()):
                roles[q.column] = f"repeats {p.name}" + (
                    f", {abs(k)} period{'s' * (abs(k) > 1)} {'later' if k > 0 else 'earlier'}"
                    if k else "")
                break
        else:
            kept.append(q)
    own: list[Policy] = []
    for q in sorted(kept, key=lambda q: (-(q.on == 1).sum(), policies.index(q))):
        i = next((i for i, p in enumerate(own) if delay(p, q) == 0), None)
        if i is None:
            own.append(q)
        else:
            own[i] = replace(own[i], together=(*own[i].together, q.name))
            roles[q.column] = f"starts in the same units at the same time as {own[i].name}"
    order = [p.name for p in policies]
    return sorted(own, key=lambda p: order.index(p.name)), roles


def _names_a_treatment(column: str) -> bool:
    return any(w.startswith(_TREATED) or w in ("policy", "law") for w in name_words(column))


def names_arms(x: pd.Series) -> bool:
    """Do the few values of a column only say who was treated, unlike New Jersey and
    Pennsylvania?"""
    values = x.dropna().unique()
    return len(values) <= 5 and (_names_a_treatment(x.name) or any(
        w.startswith((*_TREATED, "control", "placebo", "compar", "untreat", "unexpos"))
        for w in name_words(" ".join(map(str, values)))))


def read_policies(
    df: pd.DataFrame, t: np.ndarray, units: Sequence[str], wanted: Collection[str], *,
    flags: Collection[str] = (), numbers: Collection[str] = (), named: Collection[str] = (),
    levels: Collection[str] = (), keep_units: bool = False, date: float | None = None,
    show: Callable[[float], str] | None = None,
) -> Reading:
    """Read every policy recorded in the ``wanted`` columns of ``df``.

    ``t`` holds the period of each row and ``units`` the columns that may take a
    policy up, coarsest first (:func:`unit_columns`). ``flags`` are further yes/no
    columns that may name the group or the date of a wanted one. ``numbers`` are
    measured columns, read as policies only if they step once and are set by rule.
    ``named`` are columns that somebody called a treatment. ``levels`` are columns that
    become a unit only if a policy turns out to be decided by their values, such as the
    number of a state. With ``keep_units`` such a policy stays with its unit and only
    names the column (``Policy.shared``). ``date`` is a date somebody declared, for a group
    whose column does not say when. ``show`` tells a period in words.
    """
    out, show = Reading(), show or partial(show_time, dated=is_date(t))
    take_up = "take-up: differs within units and periods, or comes and goes"
    order = [*units, *(c for c in levels if c not in units)]
    ids = {u: pd.factorize(df[u])[0] for u in order}
    dates: dict[str, tuple[float, np.ndarray]] = {}  # column -> its date, 1 while it lasts
    full: set[str] = set()  # those that start or end in the middle of a period
    fixed: dict[str, np.ndarray] = {}
    slips: dict[str, np.ndarray] = {}  # column -> rows whose value contradicts its neighbours
    panel = {u for u in units if ids[u].max() > 1 and followed(ids[u], t)}

    @cache
    def side_by_side(u: str) -> tuple[np.ndarray, np.ndarray]:
        """Pairs of rows with the same value of ``u`` in the same period, 20,000 at most."""
        order = np.lexsort((t, ids[u]))
        a, b = order[:-1], order[1:]
        same = np.flatnonzero((ids[u][a] == ids[u][b]) & (ids[u][a] >= 0) & (t[a] == t[b]))
        same = same[::1 + same.size // 20_000]
        return a[same], b[same]

    def differs(x: np.ndarray, u: str) -> bool:
        """Do rows with the same value of ``u`` in the same period differ in x (at least half)
        as often as any two rows?

        Then it was not decided there. This quick look comes before every closer one, because
        a survey has hundreds of columns, each of which might have been decided by any other.
        """
        a, b = (x[i] for i in side_by_side(u))
        within, anyhow = (np.sum(np.isfinite(a) & np.isfinite(c) & (a != c))
                          for c in (b, np.roll(b, b.size // 2)))
        return bool(anyhow >= 20 and within > anyhow / 2)

    def number(c: str) -> np.ndarray:
        return pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=float)

    def restates(u: str, on: np.ndarray, rule: Callable = _restates) -> bool:
        return rule(pd.Series(number(u)).groupby(ids[u]).first(), _starts(ids[u], t, on))

    def decided_by(
        x: np.ndarray, read: Callable[[np.ndarray], list], skip: Collection[str] = ()
    ) -> tuple[str | None, list, tuple[str, int] | None]:
        """(unit, what ``read`` finds in x at its level, the column that decided if another).

        From the finest units to the coarsest groups, as long as units decide together.
        """
        unit, found, shared = None, [], None
        finest_first = sorted((u for u in reversed(order) if u not in skip),
                              key=lambda u: -ids[u].max())
        for u in finest_first:
            if unit is None and panel - {*skip} and u not in units or differs(x, u) or not (
                    now := read(ids[u])):
                continue
            if _all_at_once(df[u], ids[u], t, now[0][1], unit is not None or u in units):
                return None, [], None
            if unit is None:
                if u in units or (pd.Series(t).groupby([ids[u], t]).size().median() >= 3
                                  and not restates(u, now[0][1])):
                    unit, found = u, now
                continue
            pairs = np.unique(np.c_[ids[unit], ids[u]], axis=0)
            if len(pairs) == ids[unit].max() + 1 == ids[u].max() + 1:  # another name for them
                unit, found = (unit, found) if keep_units else (u, now)
            elif len(now) == len(found) and all(
                    _together(ids[unit], ids[u], t, a[1], b[1])
                    and not restates(u, b[1])
                    for a, b in zip(found, now, strict=True)):
                if keep_units:
                    shared = u, int(np.unique(ids[u][now[0][1] == 1]).size)
                else:
                    unit, found = u, now
        if unit is None or shared is not None:
            return unit, found, shared
        return for_a_part(read, skip, unit, found, finest_first[::-1])

    def for_a_part(
        read: Callable[[np.ndarray], list], skip: Collection[str], unit: str, found: list,
        coarsest_first: list[str],
    ) -> tuple[str, list, tuple[str, int] | None]:
        """The same if groups decided, but only for some of their units: states for their young.

        The unit is then "state and young" if a column tells who is covered, else "part of
        state": all units with the policy in one state, and the rest of it.
        """
        own, on = ids[unit], found[0][1]
        group, n = next(
            ((u, n) for u in coarsest_first if ids[u].max() < own.max()
             and (n := _decisions(own, ids[u], t, on)) and not restates(u, on)),
            (None, 0))
        if group is None:
            return unit, found, None
        if keep_units:
            return unit, found, (group, n)

        def cells(i: np.ndarray) -> np.ndarray:
            """A number for every combination of a group and a value of ``i``."""
            both = np.where((ids[group] >= 0) & (i >= 0), ids[group] * (i.max() + 1) + i, -1)
            both[both >= 0] = np.unique(both[both >= 0], return_inverse=True)[1]
            return both

        def as_unit(name: str, both: np.ndarray, words: list[str]) -> tuple:
            ids[name], out.combined[name] = both, np.where(both < 0, None, words)
            return name, read(both), None

        for part in (*coarsest_first, *yes_no):
            if part in (group, unit, *skip) or (part in yes_no and part in out.roles):
                continue
            both = cells(ids[part] if part in ids
                         else np.nan_to_num(yes_no[part], nan=-1).astype(int))
            if both.max() < own.max() and (now := read(both)) and _together(
                    own, both, t, on, now[0][1]):
                return as_unit(f"{group} and {part}", both, [
                    f"{plain(a)} and {plain(b)}" for a, b in zip(df[group], df[part], strict=True)])
        covered, k, name = np.isin(own, own[on == 1]), 1, f"part of {group}"
        rest = np.isin(ids[group], ids[group][covered]) & ~covered
        both = cells(np.where(own < 0, -1, rest))
        while not np.array_equal(ids.get(name, both), both):  # that of another policy
            k += 1
            name = f"part of {group} ({k})"
        return as_unit(name, both, [
            "rest of " * int(r) + plain(a) for r, a in zip(rest, df[group], strict=True)])

    def switches(p: np.ndarray) -> Callable[[np.ndarray], list]:
        """Reads a yes/no column: [("end of" or "", on, units left out)]."""
        return lambda i: [] if (f := _switch(i, t, p)) is None else [("end of" * f[0], *f[1:])]

    def add(name: str, column: str, unit: str, on: np.ndarray, left_out: int,
            shared: tuple[str, int] | None = None, trait: bool = False,
            guessed: bool = False) -> bool:
        wrong, who = slips.get(column, np.zeros(t.size, dtype=bool)), ids[unit]
        on = np.where(wrong, np.nan, on)
        last = -_first(int(who.max()) + 1, who[on == 1], -t[on == 1])[who]
        after = np.isnan(on) & np.isfinite(number(column)) & (who >= 0) & ~wrong
        p = Policy(name, column, unit, on, left_out,
                   len(np.unique(np.c_[who, t][wrong], axis=0)),
                   np.unique(who[after & np.isfinite(last) & (t > last)]).size,
                   trait=trait, guessed=guessed, shared=shared)
        first = p.dates(who, t)
        n1 = int(np.isfinite(first).sum())
        if n1 == first.size and first.nunique() == 1:
            return False  # all at once: nobody to compare with
        out.policies.append(p)
        when = np.unique(first[np.isfinite(first)])
        span = show(when[0]) + (f" to {show(when[-1])}" if when.size > 1 else "")
        if not guessed:
            out.roles[column] = f"policy: starts in {n1} of {first.size} values of {unit} ({span})"
        return True

    yes_no = {c: p for c in dict.fromkeys((*wanted, *flags))
              if set(np.unique((p := number(c))[np.isfinite(p)])) == {0.0, 1.0}}
    out.roles |= _dummies(yes_no, t, ids, df, named)
    out.one_of = one_of({c: x for c, x in yes_no.items() if c not in out.roles})
    for c, p in yes_no.items():
        if c in out.roles:
            continue
        wrong = [_slips(ids[u], t, p) for u in units if u != c and not differs(p, u)]
        slips[c] = np.any(wrong, axis=0) & np.isfinite(p) if wrong else np.zeros(t.size, dtype=bool)
        p = np.where(slips[c], np.nan, p)
        if (everybody := _for_everybody(t, p)) is not None:
            if everybody[0] is None:
                out.roles[c] = "comes and goes for everybody: nobody to compare with"
            else:
                dates[c] = everybody
        elif any(not differs(p, u) and _is_fixed(ids[u], t, p) for u in order if u != c and (
                u in units or c in named or _names_a_treatment(c) or not is_cut(df[u], p))):
            fixed[c] = p
        elif c in wanted:
            unit, found, shared = decided_by(p, switches(p), skip=(c,))
            if found:
                ((label, on, left),) = found
                if not add(f"{label} {c}".strip(), c, unit, on, left, shared):
                    dates[c] = float(np.min(t[on == 1])), on
            elif (everybody := _for_everybody(t, p, within=True)) is not None:
                dates[c] = everybody
                full.add(c)
            elif c in units:  # no ids in this table: the column is the only group there is
                fixed[c] = p
            else:
                out.take_up.append(c)
                out.roles[c] = take_up
        elif c in units and not panel:
            fixed[c] = p
    for c in dict.fromkeys((*[w for w in wanted if w not in {*out.roles, *dates, *fixed}],
                            *[x for x in numbers if x not in yes_no])):
        x = number(c)
        if np.unique(x[np.isfinite(x)]).size < 2:
            out.roles[c] = "the same in every row"
            continue
        # a share is a law when it lies between 0 and 1 only while units switch
        share = np.nanmin(x) == 0 and np.nanmax(x) == 1
        copied = [u for u in order if _is_multiple(x, number(u))]
        unit, found, shared = decided_by(x, switches(x), copied) if share else (None, [], None)
        for way in (_steps, _amounts):
            if not found:
                unit, found, shared = decided_by(
                    x, lambda i, way=way, x=x, c=c: way(i, t, x, c in wanted), copied)
        for label, on, left in found:
            add(f"{label} {c}".strip(), c, unit, on, left, shared)
        if not found:
            if share and any(_by_parts_of_periods(ids[u], t, x) for u in units):
                out.roles[c] = "a law by parts of years that starts and ends more than once"
            elif c in wanted:
                out.take_up.append(c)
                out.roles[c] = "take-up: a quantity without one clear step per unit"
    marks = _event_study(yes_no, out.policies, ids, t)
    out.roles |= marks
    out.policies = [p for p in out.policies if p.column not in marks]
    out.take_up = [c for c in out.take_up if c not in marks]
    dates = {c: d for c, d in dates.items() if c not in marks}
    out.policies, repeated = _one_of_each(out.policies, ids, t)
    out.roles |= repeated

    # a fixed group and a date make a policy, unless a policy column already says so
    for c, (d, _) in dates.items():
        out.roles[c] = (f"changes for everybody in {show(d)}"
                        + ", the first full period" * (c in full) + ": nobody to compare with")
    for c in fixed:
        out.roles[c] = "a fixed group: says who, but not when"
    known = {float(d) for p in out.policies for d in p.dates(ids[p.unit], t)}
    out.common = {c: lasts for c, (_, lasts) in dates.items()}
    open_dates = {c: when for c, when in dates.items() if when[0] not in known}
    if date is not None and not any(p.starts_in(date, ids[p.unit], t) for p in out.policies):
        date = float(t[t >= date].min(initial=np.inf))
        open_dates["the declared date"] = date, (t >= date).astype(float)
    periods = np.unique(t[np.isfinite(t)])
    treated = [c for c in fixed if c in named or _names_a_treatment(c)]
    two_waves = not open_dates and periods.size == 2 and not out.policies
    if two_waves:  # then "after" is the later one, for a group known to be treated
        open_dates["the later wave"] = float(periods[1]), (t == periods[1]).astype(float)
    before = len(out.policies)
    for c, p in fixed.items():
        if two_waves and treated and c not in treated:
            continue
        for s, (date, lasts) in open_dates.items():
            if c not in wanted and s not in wanted:
                continue
            unit, found, shared = decided_by(p * lasts, switches(p * lasts))
            if found and add(f"{c} ({show(date)})", c, unit, *found[0][1:], shared,
                             trait=c not in treated,
                             guessed=two_waves and c not in treated) and s in dates:
                out.roles[s] = f"gives the date for {c}"
    # whatever else happens to a state looks like a law that most of its counties have
    groups = {u: ids[u] for u in order if not names_arms(df[u])}
    groups |= {c: np.nan_to_num(x, nan=-1).astype(int) for c, x in fixed.items()
               if c not in treated}

    @cache
    def places(u: str) -> dict[str, np.ndarray]:
        """The groups in which the units of a column lie for good: a number for every unit."""
        known, at = ids[u] >= 0, {}
        for c, group in groups.items():
            own = np.full(ids[u].max() + 1, -1)
            own[ids[u][known]] = group[known]
            if c != u and np.mean(own[ids[u][known]] == group[known]) >= 1 - ODD:
                at[c] = own
        return at

    for i, p in enumerate(out.policies):
        if p.guessed:
            continue
        first = p.dates(ids[p.unit], t)
        spread = {c: _spread(place, first) for c, place in places(p.unit).items()}
        two = [c for c, (_, says) in spread.items() if groups[c].max() == 1 and says >= MOSTLY
               and (c in fixed or not restates(c, p.on, _says_when))]
        uneven = [c for c, (chance, says) in spread.items()
                  if chance < np.log(0.01) and says < 1 - ODD]
        if two:
            place = places(p.unit)[two[0]][first.index]
            last = float(max(np.median(first[place == v]) for v in (0, 1)))
            p = replace(p, follows=two[0])
            out.policies[i] = p if np.isinf(last) else replace(
                p, until=last, on=np.where(t >= last, np.nan, p.on))
        elif uneven:
            place, most = places(p.unit), min(uneven, key=lambda c: spread[c][0])
            # states of a region that differ as well: what happens to a state counts, too
            while finer := {c: chance for c in uneven if _inside(place[c], place[most])
                            and (chance := _spread(place[c], first, place[most])[0])
                            < np.log(0.01)}:
                most = min(finer, key=finer.get)
            out.policies[i] = replace(p, within=most, on=np.where(groups[most] < 0, np.nan, p.on))
    if not panel:  # what new people answer says who they are, but it may also respond
        busy = {*named, *treated, *(c for c in out.roles if c not in {*fixed, *out.take_up})}
        for p in out.policies:
            busy |= set() if p.trait else {p.unit, p.column}
        out.answers = [c for c in yes_no if c in units and c not in busy]
        for c in out.answers:
            out.roles[c] = ("a yes/no trait where nobody is followed: tried as a group with every "
                            "date, and as an outcome")
        if any(ids[u].max() > 1 for u in units):  # states whose take-up may have changed
            asked = [c for c in named if c in fixed and c in units
                     and all(differs(fixed[c], u) for u in units if u != c)]
            out.roles |= dict.fromkeys(asked, take_up)
            out.take_up += [c for c in (*out.answers, *asked)
                            if c in wanted and c not in out.take_up]
    if not out.policies:
        out.groups = [c for c in fixed if c in wanted and c not in out.answers]
    if len(out.policies) == before:
        out.everyone = {c: d for c, (d, _) in open_dates.items() if c in dates}
    return out
