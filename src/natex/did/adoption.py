"""Who took up a policy, and when: every common way a table records it.

A difference-in-differences needs units, a date and a comparison group. Tables
say this in different ways, and :func:`read_policies` understands all of these
without ever looking at an outcome:

* a yes/no column that switches once in some units, on or off (``law``);
* a number set by rule that steps up or down in some units (``min_wage``);
* a fixed group column plus an "after" column (``treated``, ``post``), or plus
  nothing at all when the table has just two waves: the later one is "after".

Every other yes/no column gets a role in words, because the reason matters: what
changed for everybody at once has no comparison group, a fixed group has no date,
and what differs among the rows of one unit and period is take-up, which only a
search (SuDDDS) can turn into a group and a date. Dummies for years and units, and
lags, leads and changes of a policy column, repeat what other columns say.

Policies are read at the coarsest level at which they are uniform. People in a
state all get its law at once, so there are as many experiments as states, not as
people, and that number decides how sure anybody can be.

Tables contain slips. A single cell that contradicts the periods around it is left
out, and one unit that behaves oddly is set aside; neither hides the policy.
"""

from __future__ import annotations

from collections.abc import Collection, Sequence
from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd

from natex.data.parse import decimal_year_to_date, name_words
from natex.sweep.did import _gaps, _one_in

ODD = 0.02  # tolerated share of odd rows in a cell, and of odd cells in a table
MOSTLY = 0.8  # share of the changing units (all but one, if few) that must change alike, once
MAX_PERIODS = 60
_CALENDAR = set("""january february march april may june july august september october november
    december jan feb mar apr jun jul aug sep sept oct nov dec monday tuesday wednesday thursday
    friday saturday sunday mon tue tues wed thu thur thurs fri sat sun""".split())


@dataclass(frozen=True)
class Policy:
    """Something that starts at some date in some units and not (yet) in others."""

    name: str  # "law", "end of tax", "higher min_wage", "treated (2005)"
    column: str  # the column it was read from
    unit: str  # the column whose values take it up
    on: np.ndarray  # per row: 1 in force, 0 not (yet), NaN leave this row out
    left_out: int = 0  # units with it from the start, or going back and forth
    slips: int = 0  # single cells that contradict the periods around them, left out as well
    follows: str | None = None  # a column with only two values that says the same
    together: tuple[str, ...] = ()  # other policies that start in the same units on the same dates
    guessed: bool = False  # nothing in the table says that anything happened to this group then

    def dates(self, unit: np.ndarray, time: np.ndarray) -> pd.Series:
        """First period with the policy per unit (inf: never), units left out excluded."""
        ok = np.isfinite(self.on)
        d = pd.DataFrame({"u": unit[ok], "t": np.where(self.on[ok] == 1, time[ok], np.inf)})
        return d.groupby("u")["t"].min()


@dataclass
class Reading:
    """The policies of a table, and what every other candidate column turned out to be."""

    policies: list[Policy] = field(default_factory=list)
    groups: list[str] = field(default_factory=list)  # fixed yes/no columns: who, but not when
    everyone: dict[str, float] = field(default_factory=dict)  # changed for all at that date
    take_up: list[str] = field(default_factory=list)  # differs within units, or on and off
    one_of: dict[str, set[str]] = field(default_factory=dict)  # yes/no column -> its alternatives
    roles: dict[str, str] = field(default_factory=dict)  # column -> what it was read as


def smallest_p(dates: pd.Series) -> float:
    """The smallest p-value that re-assigning the policy among the units can reach."""
    first = dates.to_numpy(dtype=float)
    return 1.0 / first.size if np.isfinite(first).sum() == 1 else _one_in(first)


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


def unit_changes(Y: np.ndarray, first: np.ndarray, periods: np.ndarray) -> np.ndarray:
    """Each unit's change from before to after, net of how the untreated units moved.

    ``Y`` has one row per unit and one column per period (NaN: not observed), and
    ``first`` the period in which each unit's policy starts (inf: never). For a unit
    with the policy the change is its own effect. For one without, it is the change
    around the typical date, which shows what happens to a unit by chance alone.
    """
    seen = np.isfinite(Y)
    gap, _ = _gaps(np.where(seen, Y, 0.0), seen, first, periods)
    treated = np.isfinite(first)
    typical = np.median(first[treated]) if treated.any() else np.nan
    after = periods >= np.where(treated, first, typical)[:, None]
    ok = np.isfinite(gap)
    total = [np.where(ok & side, gap, 0.0).sum(axis=1) for side in (after, ~after)]
    count = [(ok & side).sum(axis=1) for side in (after, ~after)]
    with np.errstate(divide="ignore", invalid="ignore"):
        return total[0] / count[0] - total[1] / count[1]


def show_time(x: float) -> str:
    """2005, or Mar 2005 for a decimal year."""
    return f"{x:.0f}" if x == round(x) else decimal_year_to_date(x).strftime("%b %Y")


def periods_of(t: np.ndarray) -> np.ndarray:
    """Dates grouped into months, quarters or years (counters into equal steps) when there
    are too many different ones to see several units in each."""
    known = t[np.isfinite(t)]
    if np.unique(known).size <= MAX_PERIODS:
        return t
    span = float(np.ptp(known))
    if np.all(known == np.round(known)):
        width = np.ceil(span / MAX_PERIODS)
    else:
        width = next((w for w in (1 / 12, 0.25) if span / w <= MAX_PERIODS), 1.0)
    return np.floor(t / width + 1e-9) * width


def _seasons(columns: Collection[str]) -> list[str]:
    """Yes/no columns for months or weekdays, if there are at least three of them."""
    found = [c for c in columns if c.lower() in _CALENDAR]
    return found if len(found) >= 3 else []


def unit_columns(df: pd.DataFrame, t: np.ndarray, candidates: Sequence[str]) -> list[str]:
    """Columns whose values are followed over time side by side, fewest values first.

    Columns with only two values come last: they often name the arms of the
    comparison ("treated", "control") and not the units that were treated. A column
    that has one value for everybody at a time (a law for all) names no units.
    """
    size, seasons = {}, _seasons(candidates)
    for c in dict.fromkeys(c for c in candidates if c not in seasons):
        d = pd.DataFrame({"u": df[c].to_numpy(), "t": t}).dropna().drop_duplicates()
        seen, at_once = d.groupby("u").size(), d.groupby("t").size()
        if 2 <= seen.size <= len(df) / 2 and seen.median() >= 2 and at_once.median() >= 2:
            size[c] = int(seen.size)
    return sorted(size, key=lambda c: (size[c] == 2, size[c]))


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


def _oddballs(changed: np.ndarray, clean: np.ndarray) -> bool:
    """Do too many of the units that changed do so in another way than the clean ones?"""
    return not clean.any() or (changed & ~clean).sum() > max(1, (1 - MOSTLY) * changed.sum())


def _for_everybody(t: np.ndarray, p: np.ndarray) -> tuple[float | None, np.ndarray] | None:
    """(date, 1 while it lasts) of a yes/no column that is the same in all rows of a period.

    The date is None when it comes and goes. None when it differs between rows.
    """
    d = _cells(np.zeros(t.size, dtype=int), t, p)
    if (d["min"] != d["max"]).any():
        return None
    v = d["min"].to_numpy()
    turn = np.flatnonzero(np.diff(v) != 0) + 1
    if turn.size > 2:
        return None, p
    date = float(d["t"].iloc[turn[0]]) if turn.size else None
    return date, np.where(np.isfinite(p), p != v[0], np.nan)


def _dummies(
    flags: dict[str, np.ndarray], t: np.ndarray, units: dict[str, np.ndarray], df: pd.DataFrame
) -> dict[str, str]:
    """Yes/no columns that only repeat the time or a unit column, one for each of its values.

    A single one may be a design: the year of a reform, the treated state. Two for
    different periods, or three for different units, are a way to write down years and units.
    """
    out = {c: "marks a month or a day of the week" for c in _seasons(flags)}
    for name, key, enough in [("period", t, 2), *((u, ids, 3) for u, ids in units.items())]:
        ok, marks = np.isfinite(key) & (key >= 0) if name != "period" else np.isfinite(t), {}
        for c, p in flags.items():
            rows = np.flatnonzero(ok & (p == 1))
            if c != name and rows.size and np.all(key[rows] == key[rows[0]]) and not np.any(
                    p[ok & (key == key[rows[0]])] == 0):
                marks[c] = rows[0]
        if len({key[r] for r in marks.values()}) >= enough:
            for c, r in marks.items():
                out.setdefault(c, f"marks the period {show_time(t[r])}" if name == "period"
                               else f"marks one {name}: {df[name].iloc[r]}")
    return out


def one_of(flags: dict[str, np.ndarray]) -> dict[str, set[str]]:
    """Yes/no columns that are answers to one question, each with the other answers.

    A branch of industry or a region is often spread over such columns. Whoever changes to
    one of them leaves another, so a rise in one is not an effect on the others. Either
    exactly one is 1 in every row, or (one category is often left out) three or more never
    occur together although chance alone would make each two of them meet three times.
    Missing answers do not count, and columns that are mostly empty are not looked at.
    """
    names = [c for c, x in flags.items() if np.isfinite(x).mean() >= 0.5]
    if len(names) < 2:
        return {}
    X = np.column_stack([np.where(np.isfinite(flags[c]), flags[c], 2) for c in names])
    known, ones = (X < 2).astype(int), (X == 1).astype(int)
    ones_if_known = ones.T @ known  # of one column, in the rows where the other is known
    by_chance = ones_if_known * ones_if_known.T / np.maximum(known.T @ known, 1)
    X = np.unique(X, axis=0)
    yes, no, out = X == 1, X == 0, {}
    together = yes.T.astype(int) @ yes.astype(int) > 0
    apart = (~together & (by_chance >= 3)).astype(int)
    trio = (apart == 1) & (apart @ apart > 0)

    def complete(chosen: list[int], unanswered: np.ndarray, tries: list[int]) -> list[int]:
        """Add columns that never overlap until every row has its answer; [] if none fit."""
        if not unanswered.any():
            return chosen
        for k in np.flatnonzero(yes[np.argmax(unanswered)]):
            tries[0] -= 1
            if tries[0] < 0:
                break
            if not together[k, chosen].any() and (
                    found := complete([*chosen, k], unanswered & no[:, k], tries)):
                return found
        return []

    for j, name in enumerate(names):
        found = [] if name in out else complete([j], no[:, j], [1000])
        if len(found) > 1:
            out |= {names[k]: {names[i] for i in found if i != k} for k in found}
        if trio[j].any():
            out[name] = out.get(name, set()) | {names[i] for i in np.flatnonzero(trio[j])}
    return out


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


def _is_fixed(ids: np.ndarray, t: np.ndarray, p: np.ndarray) -> bool:
    by_unit = _cells(ids, t, p).groupby("u")
    return bool(by_unit.size().max() > 1 and
                (by_unit["min"].min() == by_unit["max"].max()).all())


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
    return any(w.startswith(("treat", "expos", "interven", "reform", "program"))
               or w in ("policy", "law") for w in name_words(column))


def read_policies(
    df: pd.DataFrame, t: np.ndarray, units: Sequence[str], wanted: Collection[str], *,
    flags: Collection[str] = (), numbers: Collection[str] = (), named: Collection[str] = (),
) -> Reading:
    """Read every policy recorded in the ``wanted`` columns of ``df``.

    ``t`` holds the period of each row and ``units`` the columns that may take a
    policy up, coarsest first (:func:`unit_columns`). ``flags`` are further yes/no
    columns that may name the group or the date of a wanted one. ``numbers`` are
    measured columns, read as policies only if they step once and are set by rule.
    ``named`` are columns that somebody called a treatment.
    """
    out = Reading()
    ids = {u: pd.factorize(df[u])[0] for u in units}
    dates: dict[str, tuple[float, np.ndarray]] = {}  # column -> its date, 1 while it lasts
    fixed: dict[str, np.ndarray] = {}
    slips: dict[str, np.ndarray] = {}  # column -> rows whose value contradicts its neighbours

    def add(name: str, column: str, unit: str, on: np.ndarray, left_out: int,
            guessed: bool = False) -> bool:
        pairs = [u for u in units if u != unit and ids[u].max() == 1]
        wrong = slips.get(column, np.zeros(t.size, dtype=bool))
        on = np.where(wrong, np.nan, on)
        p = Policy(name, column, unit, on, left_out,
                   len(np.unique(np.c_[ids[unit], t][wrong], axis=0)),
                   next((u for u in pairs if _switch(ids[u], t, on) is not None), None),
                   guessed=guessed)
        first = p.dates(ids[unit], t)
        n1 = int(np.isfinite(first).sum())
        if n1 == first.size and first.nunique() == 1:
            return False  # all at once: nobody to compare with
        out.policies.append(p)
        when = np.unique(first[np.isfinite(first)])
        span = show_time(when[0]) + (f" to {show_time(when[-1])}" if when.size > 1 else "")
        if not guessed:
            out.roles[column] = f"policy: starts in {n1} of {first.size} values of {unit} ({span})"
        return True

    def number(c: str) -> np.ndarray:
        return pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=float)

    yes_no = {c: p for c in dict.fromkeys((*wanted, *flags))
              if set(np.unique((p := number(c))[np.isfinite(p)])) == {0.0, 1.0}}
    out.roles |= _dummies(yes_no, t, ids, df)
    out.one_of = one_of(yes_no)
    for c, p in yes_no.items():
        if c in out.roles:
            continue
        others = [u for u in units if u != c]
        slips[c] = np.any([_slips(ids[u], t, p) for u in others], axis=0) & np.isfinite(p)
        p = np.where(slips[c], np.nan, p)
        if (everybody := _for_everybody(t, p)) is not None:
            if everybody[0] is None:
                out.roles[c] = "comes and goes for everybody: nobody to compare with"
            else:
                dates[c] = everybody
        elif any(_is_fixed(ids[u], t, p) for u in others):
            fixed[c] = p
        elif c in wanted:
            for u in others:
                if (found := _switch(ids[u], t, p)) is not None:
                    ends, on, left = found
                    if not add(f"end of {c}" if ends else c, c, u, on, left):
                        dates[c] = float(np.min(t[on == 1])), on
                    break
            else:
                if c in units:  # no ids in this table: the column is the only group there is
                    fixed[c] = p
                else:
                    out.take_up.append(c)
                    out.roles[c] = "take-up: differs within units and periods, or comes and goes"
    for c in dict.fromkeys((*[w for w in wanted if w not in {*out.roles, *dates, *fixed}],
                            *numbers)):
        x = number(c)
        if np.unique(x[np.isfinite(x)]).size < 2:
            out.roles[c] = "the same in every row"
            continue
        # a share is a law when it lies between 0 and 1 only while units switch
        share = np.nanmin(x) == 0 and np.nanmax(x) == 1
        for u in units:
            if share and (found := _switch(ids[u], t, x)) is not None:
                add(f"end of {c}" if found[0] else c, c, u, *found[1:])
                break
            if steps := _steps(ids[u], t, x, declared=c in wanted):
                for word, on, left in steps:
                    add(f"{word} {c}", c, u, on, left)
                break
        else:
            if share and any(_by_parts_of_periods(ids[u], t, x) for u in units):
                out.roles[c] = "a law by parts of years that starts and ends more than once"
            elif c in wanted:
                out.take_up.append(c)
                out.roles[c] = "take-up: a quantity without one clear step per unit"
    out.policies, repeated = _one_of_each(out.policies, ids, t)
    out.roles |= repeated

    # a fixed group and a date make a policy, unless a policy column already says so
    for c, (d, _) in dates.items():
        out.roles[c] = f"changes for everybody in {show_time(d)}: nobody to compare with"
    for c in fixed:
        out.roles[c] = "a fixed group: says who, but not when"
    known = {float(d) for p in out.policies for d in p.dates(ids[p.unit], t)}
    open_dates = {c: when for c, when in dates.items() if when[0] not in known}
    periods = np.unique(t[np.isfinite(t)])
    treated = [c for c in fixed if c in named or _names_a_treatment(c)]
    two_waves = not dates and periods.size == 2 and not out.policies
    if two_waves:  # then "after" is the later one, for a group known to be treated
        open_dates["the later wave"] = float(periods[1]), (t == periods[1]).astype(float)
    before = len(out.policies)
    for c, p in fixed.items():
        if two_waves and treated and c not in treated:
            continue
        for s, (date, lasts) in open_dates.items():
            if c not in wanted and s not in wanted:
                continue
            for u in units:
                found = _switch(ids[u], t, p * lasts)
                if found is not None and add(f"{c} ({show_time(date)})", c, u, *found[1:],
                                             guessed=two_waves and c not in treated):
                    if s in dates:
                        out.roles[s] = f"gives the date for {c}"
                    break
    if not out.policies:
        out.groups = [c for c in fixed if c in wanted]
    if len(out.policies) == before:
        out.everyone = {c: d for c, (d, _) in open_dates.items() if c in dates}
    return out
