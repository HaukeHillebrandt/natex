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
search (SuDDDS) can turn into a group and a date.

Policies are read at the coarsest level at which they are uniform. People in a
state all get its law at once, so there are as many experiments as states, not as
people, and that number decides how sure anybody can be.

Tables contain slips. A single cell that contradicts the periods around it is left
out, and one unit that behaves oddly is set aside; neither hides the policy.
"""

from __future__ import annotations

from collections.abc import Collection, Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from natex.data.parse import decimal_year_to_date
from natex.sweep.did import _gaps, _one_in

ODD = 0.02  # tolerated share of odd rows in a cell, and of odd cells in a table
MOSTLY = 0.8  # share of the changing units (all but one, if few) that must change alike, once
MAX_PERIODS = 60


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
    roles: dict[str, str] = field(default_factory=dict)  # column -> what it was read as


def smallest_p(dates: pd.Series) -> float:
    """The smallest p-value that re-assigning the policy among the units can reach."""
    first = dates.to_numpy(dtype=float)
    return 1.0 / first.size if np.isfinite(first).sum() == 1 else _one_in(first)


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


def unit_columns(df: pd.DataFrame, t: np.ndarray, candidates: Sequence[str]) -> list[str]:
    """Columns whose values are followed over time, fewest values first.

    Columns with only two values come last: they often name the arms of the
    comparison ("treated", "control") and not the units that were treated.
    """
    size = {}
    for c in dict.fromkeys(candidates):
        d = pd.DataFrame({"u": df[c].to_numpy(), "t": t}).dropna().drop_duplicates()
        seen = d.groupby("u").size()
        if 2 <= seen.size <= len(df) / 2 and seen.median() >= 2:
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


def _step_in_time(t: np.ndarray, p: np.ndarray) -> float | None:
    """The date at which a yes/no column changes for every row at once."""
    d = _cells(np.zeros(t.size, dtype=int), t, p)
    turn = np.flatnonzero(np.diff(d["min"].to_numpy()) != 0)
    if (d["min"] != d["max"]).any() or turn.size != 1:
        return None
    return float(d["t"].iloc[turn[0] + 1])


def _is_fixed(ids: np.ndarray, t: np.ndarray, p: np.ndarray) -> bool:
    by_unit = _cells(ids, t, p).groupby("u")
    return bool(by_unit.size().max() > 1 and
                (by_unit["min"].min() == by_unit["max"].max()).all())


def _switch(ids: np.ndarray, t: np.ndarray, p: np.ndarray) -> tuple[bool, np.ndarray, int] | None:
    """(ends, on, units left out) when units switch a yes/no column once.

    A unit that later switches back counts until then. In the period of the
    switch itself some rows may still be without the policy; it is skipped.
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
    odd_u, odd_t = c["u"].to_numpy()[~pure], c["t"].to_numpy()[~pure]
    turning = once[odd_u] & (odd_t > before[odd_u]) & (odd_t < begin[odd_u])
    if (~turning).sum() > ODD * len(c):
        return None  # rows of one unit and period differ: take-up, not a policy
    on = np.where(once[row] & (t >= begin[row]), 1.0, 0.0)
    skip = once[row] & (((t > before[row]) & (t < begin[row])) | (t >= back[row]))
    on[(ids < 0) | ~used[row] | skip] = np.nan
    return bool(old), on, int(np.unique(u).size - used.sum())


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


def read_policies(
    df: pd.DataFrame, t: np.ndarray, units: Sequence[str], wanted: Collection[str], *,
    flags: Collection[str] = (), numbers: Collection[str] = (),
) -> Reading:
    """Read every policy recorded in the ``wanted`` columns of ``df``.

    ``t`` holds the period of each row and ``units`` the columns that may take a
    policy up, coarsest first (:func:`unit_columns`). ``flags`` are further yes/no
    columns that may name the group or the date of a wanted one. ``numbers`` are
    measured columns, read as policies only if they step once and are set by rule.
    """
    out = Reading()
    ids = {u: pd.factorize(df[u])[0] for u in units}
    dates: dict[str, float] = {}
    fixed: dict[str, np.ndarray] = {}
    slips: dict[str, np.ndarray] = {}  # column -> rows whose value contradicts its neighbours

    def add(name: str, column: str, unit: str, on: np.ndarray, left_out: int) -> bool:
        pairs = [u for u in units if u != unit and ids[u].max() == 1]
        wrong = slips.get(column, np.zeros(t.size, dtype=bool))
        on = np.where(wrong, np.nan, on)
        p = Policy(name, column, unit, on, left_out,
                   len(np.unique(np.c_[ids[unit], t][wrong], axis=0)),
                   next((u for u in pairs if _switch(ids[u], t, on) is not None), None))
        first = p.dates(ids[unit], t)
        n1 = int(np.isfinite(first).sum())
        if n1 == first.size and first.nunique() == 1:
            return False  # all at once: nobody to compare with
        for q in out.policies:
            if np.array_equal(q.on, on, equal_nan=True):
                out.roles[column] = f"the same as {q.name}"
                return True
        out.policies.append(p)
        when = np.unique(first[np.isfinite(first)])
        span = show_time(when[0]) + (f" to {show_time(when[-1])}" if when.size > 1 else "")
        out.roles[column] = f"policy: starts in {n1} of {first.size} values of {unit} ({span})"
        return True

    for c in dict.fromkeys((*wanted, *flags)):
        p = pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=float)
        if not set(np.unique(p[np.isfinite(p)])) == {0.0, 1.0}:
            continue
        others = [u for u in units if u != c]
        slips[c] = np.any([_slips(ids[u], t, p) for u in others], axis=0) & np.isfinite(p)
        p = np.where(slips[c], np.nan, p)
        if (date := _step_in_time(t, p)) is not None:
            dates[c] = date
        elif any(_is_fixed(ids[u], t, p) for u in others):
            fixed[c] = p
        elif c in wanted:
            for u in others:
                if (found := _switch(ids[u], t, p)) is not None:
                    ends, on, left = found
                    if not add(f"end of {c}" if ends else c, c, u, on, left):
                        dates[c] = float(np.min(t[on == 1]))
                    break
            else:
                if c in units:  # no ids in this table: the column is the only group there is
                    fixed[c] = p
                else:
                    out.take_up.append(c)
                    out.roles[c] = "take-up: differs within units and periods, or comes and goes"
    for c in dict.fromkeys((*[w for w in wanted if w not in {*out.roles, *dates, *fixed}],
                            *numbers)):
        x = pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=float)
        if np.isfinite(x).sum() < 2:
            continue
        for u in units:
            if found := _steps(ids[u], t, x, declared=c in wanted):
                for word, on, left in found:
                    add(f"{word} {c}", c, u, on, left)
                break
        else:
            if c in wanted:
                out.take_up.append(c)
                out.roles[c] = "take-up: a quantity without one clear step per unit"

    # a fixed group and a date make a policy, unless a policy column already says so
    for c, d in dates.items():
        out.roles[c] = f"changes for everybody in {show_time(d)}: nobody to compare with"
    for c in fixed:
        out.roles[c] = "a fixed group: says who, but not when"
    known = {float(d) for p in out.policies for d in p.dates(ids[p.unit], t)}
    open_dates = {c: d for c, d in dates.items() if d not in known}
    periods = np.unique(t[np.isfinite(t)])
    if not dates and periods.size == 2 and not out.policies:
        open_dates["the later wave"] = float(periods[1])
    before = len(out.policies)
    for c, p in fixed.items():
        for s, date in open_dates.items():
            if c not in wanted and s not in wanted:
                continue
            on = np.where(np.isfinite(p), p * (t >= date), np.nan)
            for u in units:
                found = _switch(ids[u], t, on)
                if found is not None and add(f"{c} ({show_time(date)})", c, u, *found[1:]):
                    if s in dates:
                        out.roles[s] = f"gives the date for {c}"
                    break
    if not out.policies:
        out.groups = [c for c in fixed if c in wanted]
    if len(out.policies) == before:
        out.everyone = {c: d for c, d in open_dates.items() if c in dates}
    return out
