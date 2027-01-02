"""Cutoffs that need two columns.

A school admits from a score of its own. Help is for people from 65 on whose income is 20,000 at
most. Overweight is a matter of weight and height. Along a single column such a rule is blurred,
or it holds for a part of the rows only.

*Recorded rules* (:func:`two_columns`). A yes/no column that follows two other columns exactly:

``margin``  yes where one column reaches another one: the score and the score that was needed
``own``     yes from a value on that every group has for itself: the cutoff of each school. An
            amount may bend at a place of its own in every group instead
``both``    yes where two conditions hold at once: age 65 or more and income 20,000 or less
``either``  yes where one of two conditions is enough
``sum``     yes from a value of 2 a + b on, or of a / b, a x b, a / b^2

``margin``, ``own`` and ``sum`` give one new running variable with one cutoff, at which all rows
are compared (for groups with cutoffs of their own see Cattaneo, Titiunik, Vazquez-Bare and Keele
2016). ``both`` and ``either`` have an edge along each of the two columns. Something can happen
there only among the rows for which the other condition leaves it open; the others are a placebo.

No outcome is looked at, and names of roles are not needed. But with many columns some pair of
them separates 30 rows without a rule. So every rule has to be unlikely by chance: how often would
the same rows follow *some* rule of this kind if yes and no were handed out in any other order
(:func:`_log_choose`)? Rows that one of the two columns explains alone do not count, equal rows
count once, and the chance is multiplied by the number of all rules that were tried.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field, replace
from fractions import Fraction
from itertools import combinations

import numpy as np
from scipy.special import gammaln

from natex.data.parse import name_words
from natex.sweep.columns import ColumnTable, Variable, _wants_log, rows_needed
from natex.sweep.cuts import OTHER, SIGNS, as_written, cut, limit_between, meets, roundest
from natex.sweep.derived import amount_of, raw, schedule
from natex.words import any_of, exact_number, value_text

RARE = 1e-6  # how likely a rule may be by chance, all those that were tried counted
PLACES = 10  # different places that an edge needs on either side
ROWS_OF_A_RULE = 40  # that an edge needs in total
SAMPLE = 1500  # rows with yes and with no that are looked at first
MOST_OWN = 200  # groups with cutoffs of their own
OF_A_GROUP = 5  # rows with yes and with no that give a group a cutoff of its own
FEW_VALUES = 24  # a number with so few values can name a group: persons in a household
WIDE_GAP = 0.1  # of the range: a group without rows for so long has no cutoff that anybody knows
# ratios of weights and powers that somebody would choose, the plainest first
PLAIN = tuple(s * Fraction(*q) for q in (
    (1, 1), (2, 1), (1, 2), (3, 1), (1, 3), (4, 1), (1, 4), (5, 1), (1, 5), (10, 1), (1, 10),
    (3, 2), (2, 3), (3, 7), (7, 3), (9, 1), (1, 9), (4, 3), (3, 4)) for s in (1, -1))
POWERS = tuple(s * Fraction(*q) for q in ((1, 1), (2, 1), (3, 1), (1, 2), (1, 3)) for s in (1, -1))


@dataclass
class Made(Variable):
    """A running variable made of two columns. Its cutoff is known: the rule says where."""

    of: tuple[str, ...] = ()  # the columns that it is made of
    by: str = ""  # whose groups have cutoffs of their own
    own: dict[str, float] = field(default_factory=dict)  # these cutoffs, in units of the table
    who: np.ndarray | None = None  # the group of every row, as a position in ``own``; -1: none
    zero: float = 0.0  # where the rule switches, on the scale of the values
    where: str = ""  # "where score reaches needed", if a number says less
    what: str = "cutoff"  # or "bend", for amounts

    def groups(self) -> np.ndarray:
        """The name of the group of every row, None for those without a cutoff."""
        return np.array([*self.own, None], dtype=object)[self.who]

    def along(self, v: Variable) -> Variable:
        """``v`` without the levels that the groups differ in anyway.

        All groups are compared at one point. Where some schools have better pupils than others
        that would only be noise, and their mix changes from point to point. The levels are those
        of y = level of the group + a cubic curve + a jump and a bend at the cutoff, drawn
        towards their mean as far as chance alone would scatter them."""
        if self.who is None or v.source == self.by:
            return v
        ok = np.isfinite(v.values) & np.isfinite(self.values) & (self.who >= 0)
        if ok.sum() < 20:
            return v
        y, u, g = v.values[ok], self.values[ok] - self.zero, self.who[ok]
        u = u / max(float(np.abs(u).max()), 1e-300)
        after = (u >= 0) * 1.0
        n = np.bincount(g, minlength=len(self.own)).astype(float)
        some = np.maximum(n, 1)
        basis = np.column_stack([u, u**2, u**3, after, after * u])
        middle = np.column_stack([np.bincount(g, b, minlength=n.size) for b in basis.T]) / some[
            :, None]
        mean = np.bincount(g, y, minlength=n.size) / some
        slope = np.linalg.lstsq(basis - middle[g], y - mean[g], rcond=None)[0]
        level = mean - middle @ slope
        seen = n > 0
        left = y - basis @ slope - level[g]
        noise = float(left @ left) / max(y.size - seen.sum() - basis.shape[1], 1) / some
        center = float(np.average(level[seen], weights=n[seen]))
        spread = max(float(np.average((level[seen] - center) ** 2 - noise[seen],
                                      weights=n[seen])), 0.0)
        if spread <= 0:
            return v
        level = np.where(seen, (level - center) * spread / (spread + noise), 0.0)
        values = v.values.copy()
        values[ok] = y - level[g]
        return replace(v, values=values)


@dataclass(frozen=True)
class Edge:
    """Where a rule switches: along ``running`` at ``at``, for all rows or for one group."""

    running: str
    at: float  # the first value on the other side, on the scale of the variable
    group: str | None = None


@dataclass(frozen=True)
class TwoColumns:
    """A column that follows two others."""

    column: str
    kind: str  # margin | own | both | either | sum
    of: tuple[str, str]
    edges: tuple[Edge, ...]
    words: str
    chance: float  # that any such rule fits without a reason, all that were tried counted
    bends: bool = False  # an amount that changes its slope there, not a yes/no column


# ---------------------------------------------------------------------------------------
# numbers and words
# ---------------------------------------------------------------------------------------


def _log_choose(n, k):
    """Logarithm of the number of ways to say yes to k of n rows."""
    return gammaln(np.add(n, 1.0)) - gammaln(np.add(k, 1.0)) - gammaln(np.subtract(n, k) + 1.0)


def _digits(x: float) -> int:
    """Digits that it takes to write a number: 1 for 20,000, 3 for 1.25."""
    return len(f"{abs(x):.12e}".split("e")[0].replace(".", "").rstrip("0")) if x else 0


def _yes(v: Variable) -> str:
    """The column and its yes: "helped is yes", "status is admitted", "paid is more than 0"."""
    if v.transform == "amount":
        return f"{v.source} is more than 0"
    if v.transform == "level":
        return f"{v.source} is {v.level}"
    return f"{v.source} is {v.key.removeprefix(f'{v.source} = ')}" if v.other else f"{v.key} is yes"


# ---------------------------------------------------------------------------------------
# what a rule may be made of
# ---------------------------------------------------------------------------------------


@dataclass
class _Parts:
    """The columns of a table as a rule can use them."""

    axes: list[Variable]  # measured columns and, without a panel, time
    x: np.ndarray  # their values in the units of the table, (rows, axes)
    measured: np.ndarray  # those along which something can jump: not time, and many values
    # (column, source, group of every row, names)
    places: list[tuple[str, str, np.ndarray, list[str]]]
    unit: np.ndarray | None  # units of a panel, which count once


def _parts(table: ColumnTable, rel) -> _Parts:
    from natex.sweep.designs import AXIS, _axes, _distinct

    panel = table.panel
    one_each = {v.key for v in _axes(table, rel)}
    axes = [v for v in table.of_kind("numeric") if v.key in one_each or 2 < _distinct(v) < AXIS]
    axes += [v for v in table.of_kind("time") if v.key in one_each] if panel is None else []
    x = np.column_stack([as_written(v) for v in axes]) if axes else np.zeros((table.n, 0))
    measured = np.array([v.kind == "numeric" and v.key in one_each for v in axes], dtype=bool)
    places = []

    def add(column: str, source: str, ids: np.ndarray, names: list[str]) -> None:
        if len(names) <= 20 * MOST_OWN:
            places.append((column, source, ids, names))

    for column in (*table.categories, *table.small):
        if column in table.about or panel is not None and column == panel.unit:
            continue
        labels = table.categories.get(column, table.small.get(column))
        known = labels != None  # noqa: E711
        names, ids = np.unique(labels[known].astype(str), return_inverse=True)
        who = np.full(table.n, -1)
        who[known] = ids.ravel()
        add(column, column, who, names.tolist())
    for v in table.of_kind("binary"):
        if v.transform == "flag":
            who = np.where(np.isfinite(v.values), v.values, -1).astype(int)
            yes = v.key.removeprefix(f"{v.source} = ") if v.other else "yes"
            add(v.source, v.source, who, [v.other or "no", yes])
    for v in table.of_kind("numeric", *(("time",) if panel is None else ())):
        if 2 < _distinct(v) <= FEW_VALUES:
            values = as_written(v)
            known = np.isfinite(values)
            names, ids = np.unique(values[known], return_inverse=True)
            who = np.full(table.n, -1)
            who[known] = ids.ravel()
            add(v.key, v.source, who, [v.place(q) if v.kind == "time" else exact_number(float(q))
                                       for q in names])
    return _Parts(axes, x, measured, places,
                  None if panel is None else table.units[panel.unit])


def _centred(table: ColumnTable, rel) -> set[str]:
    """Columns that count from a limit of each group and say by it who is above: the points above
    what a region asks for. Take the right other column away from such a one and few values are
    left. Whoever looks for the limits themselves finds them in two columns."""
    values = {v.key: as_written(v) for v in table.of_kind("numeric")}
    return {k for k in {a for a, b in rel.rules if a in values and table[b].kind == "binary"}
            if any(_few_between(values[k], x, 2) for q, x in values.items() if q != k)}


def _few_between(x: np.ndarray, z: np.ndarray, least: int = 1) -> bool:
    """Do two columns differ by one of a few values, fewer than the first one has itself? They may
    run in opposite directions: points above a limit, and points that are missing."""
    return any(least <= np.unique(d[np.isfinite(d)]).size < np.unique(x[np.isfinite(x)]).size
               for d in (np.round(x - z, 9), np.round(x + z, 9)))


def _treatments(table: ColumnTable, rel, centred: set[str]) -> list[Variable]:
    """Yes/no columns that may follow a rule of two others: not those that already follow one
    column, or that were found to be another name for it. What was paid is no reason for having
    got it, so an amount explains nothing. Where only the amount is known, who gets any is asked."""
    axes = {v.key for v in table.of_kind("time", "numeric")} - centred
    done = {b for a, b in (*rel.rules, *rel.same) if a in axes and not (
        table[b].kind == "binary" and amount_of(table[a].values, table[b].values))}
    out = []
    for v in table.of_kind("binary"):
        two = v.transform == "flag" or v.transform == "level" and v.source in table.categories and \
            len({x for x in table.categories[v.source] if x is not None}) == 2
        known = v.values[np.isfinite(v.values)]
        few = min((known == 0).sum(), (known == 1).sum())
        if two and v.key not in done and (v.outcome or v.law) and v.after is None and (
                known.size >= ROWS_OF_A_RULE and few >= rows_needed(table.n)):
            out.append(v)
    flags = table.of_kind("binary")
    for v in table.of_kind("numeric"):
        x = v.values[np.isfinite(v.values)]
        if v.key not in done and v.transform == "identity" and (v.outcome or v.law) and (
                x.size >= ROWS_OF_A_RULE and x.min() == 0) and min(
                (x == 0).sum(), (x > 0).sum()) >= rows_needed(table.n) and not any(
                amount_of(v.values, b.values) for b in flags):
            out.append(replace(v, kind="binary", transform="amount", aliases=[], values=np.where(
                np.isfinite(v.values), (v.values > 0) * 1.0, np.nan)))
    return out


def _amounts(table: ColumnTable, column: str) -> list[Variable]:
    """How much the yes/no column ``column`` is worth, if the table says so as well."""
    y = table[column]
    return [] if y.kind != "binary" else [
        v for v in table.of_kind("numeric") if amount_of(v.values, y.values)]


def _spread_out(rows: np.ndarray, most: int) -> np.ndarray:
    return rows if rows.size <= most else rows[np.linspace(0, rows.size - 1, most).astype(int)]


def _count(places: np.ndarray, y: np.ndarray, unit: np.ndarray | None,
           every: bool = False) -> tuple[int, int]:
    """How many different places say no and yes: copies of one machine are one machine, and so are
    the years of one country. With ``every`` all rows count, for ages in whole years."""
    if unit is not None:  # one row per unit, the first one
        first = np.unique(unit, return_index=True)[1]
        places, y = places[first], y[first]
    if not y.size:
        return 0, 0
    seen = y if every else np.unique(np.column_stack([places, y]), axis=0)[:, -1]
    return int((seen == 0).sum()), int((seen == 1).sum())


def _in_steps(x: np.ndarray) -> bool:
    """Do values repeat because they are told in steps, such as whole years, and not because the
    same thing is there again? Then most of the steps occur."""
    values = np.unique(x[np.isfinite(x)])
    return values.size > 1 and np.ptp(values) / np.diff(values).min() <= 2 * values.size


# ---------------------------------------------------------------------------------------
# the kinds of rules
# ---------------------------------------------------------------------------------------


@dataclass
class _Found:
    """A rule that fits exactly, before it is known whether chance does as well."""

    kind: str
    log_chance: float
    of: tuple[int, int]  # axes, or an axis and a place
    how: tuple = ()
    plain: tuple = ()  # the smaller the plainer, among rules of one kind


def _pairs(p: _Parts, axes: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
    """Every two of these axes that are no parts of one column, as two lists."""
    of = np.array([(i, j) for i, j in combinations(axes, 2) if p.axes[i].source != p.axes[j].source
                   and p.axes[i].kind == p.axes[j].kind], dtype=int).reshape(-1, 2)
    return of[:, 0], of[:, 1]


def _margins(y: np.ndarray, p: _Parts, own: set[str]) -> Iterator[_Found]:
    """yes = one column reaches the other one. Nothing is fitted, so a few values are enough."""
    rows = np.flatnonzero(np.isfinite(y))
    left, right = _pairs(p, [i for i, v in enumerate(p.axes) if v.source not in own])
    few = np.concatenate([_spread_out(rows[y[rows] == side], 20) for side in (0, 1)])
    d, yes = p.x[few][:, left] - p.x[few][:, right], y[few][:, None] == 1
    known = np.isfinite(d)
    hopeful = np.any([(((meets(d, sign, 0.0) == 1) == yes) | ~known).all(axis=0)
                      for sign in SIGNS], axis=0)
    for i, j in zip(left[hopeful], right[hopeful]):
        d = p.x[rows, i] - p.x[rows, j]
        ok = np.isfinite(d)
        yes = y[rows][ok] == 1
        sign = next((q for q in SIGNS if np.array_equal(meets(d[ok], q, 0.0) == 1, yes)), None)
        if sign is not None and ok.sum() >= ROWS_OF_A_RULE:
            chance = max(_beyond_one(p.x[rows][ok], yes, p, c, rows[ok]) for c in (i, j))
            yield _Found("margin", chance, (int(i), int(j)), (sign,), (0,))


def _beyond_one(x: np.ndarray, yes: np.ndarray, p: _Parts, c: int, rows: np.ndarray,
                ways=lambda n: 1.0) -> float:
    """Logarithm of the chance that a rule fits the rows that column ``c`` alone leaves open:
    those between its first yes and its last no."""
    v = x[:, c]
    if not yes.any() or yes.all():
        return 0.0
    spans = ((v >= v[yes].min()) & (v <= v[~yes].max()), (v >= v[~yes].min()) & (v <= v[yes].max()))
    band = min(spans, key=np.count_nonzero)
    n0, n1 = _count(x[band], yes[band], None if p.unit is None else p.unit[rows[band]])
    return float(np.log(ways(n0 + n1)) - _log_choose(n0 + n1, n1))


def _group_ends(x: np.ndarray, y: np.ndarray, who: np.ndarray, k: int) -> np.ndarray:
    """(4, groups, columns): first and last value of the no's, then of the yes's, in every group."""
    out = np.full((4, k, x.shape[1]), np.nan)
    order = np.lexsort((y, who))
    cell = who[order] * 2 + y[order].astype(int)
    first = np.flatnonzero(np.r_[True, cell[1:] != cell[:-1]])
    low, high = (f.reduceat(x[order], first, axis=0) for f in (np.fmin, np.fmax))
    group, side = np.divmod(cell[first], 2)
    out[2 * side, group], out[2 * side + 1, group] = low, high
    return out


def _own(y: np.ndarray, p: _Parts, own: set[str]) -> Iterator[_Found]:
    """In every group of a column all no's lie on one side and all yes's on the other, but not at
    a value that could be the same for all groups."""
    if not p.measured.any():
        return
    known = np.isfinite(y)
    for at, (_, source, who, names) in enumerate(p.places):
        if source in own or len(names) < 2:
            continue
        rows = np.flatnonzero(known & (who >= 0))
        few = np.concatenate([_spread_out(rows[y[rows] == side], SAMPLE) for side in (0, 1)])
        left = [i for i in np.flatnonzero(p.measured) if p.axes[i].source not in own | {source}]
        for part in (few, rows):
            if not left or np.unique(y[part]).size < 2:
                left = []
                break
            ends = _group_ends(p.x[part][:, left], y[part], who[part], len(names))
            with np.errstate(invalid="ignore"):  # a group with one side only fits any rule
                up = ~(ends[1] >= ends[2]).any(axis=0)
                down = ~(ends[3] >= ends[0]).any(axis=0)
            keep = up | down
            left = [i for i, k in zip(left, keep) if k]
            ends, up = ends[:, :, keep], up[keep]
        numbers = np.array([_numbers_rows(p.x[rows, i], who[rows]) for i in left], dtype=bool)
        if numbers.any():  # the others grow from visit to visit, and the answer switches at a visit
            left = [i for i, k in zip(left, numbers) if k]
            ends, up = ends[:, :, numbers], up[numbers]
        for col, i in enumerate(left):
            below, above = (ends[1, :, col], ends[2, :, col]) if up[col] else (
                ends[3, :, col], ends[0, :, col])
            told = np.isfinite(p.x[rows, i])
            size = np.bincount(2 * who[rows][told] + y[rows][told].astype(int),
                               minlength=2 * len(names)).reshape(-1, 2)
            both = np.isfinite(below) & np.isfinite(above) & (size >= OF_A_GROUP).all(axis=1)
            below, above = np.where(both, below, np.nan), np.where(both, above, np.nan)
            if both.sum() < 2 or np.max(below[both]) < np.min(above[both]):
                continue  # one cutoff for all: a rule of one column, or for some groups only
            chance = max(_by_group(p, i, at, y, rows, both), _by_score(
                p, i, at, y, rows[both[who[rows]]], (np.min(above[both]), np.max(below[both]))))
            yield _Found("own", chance + np.log(2), (int(i), at), (bool(up[col]), below, above),
                         (int(both.sum()),))


def _numbers_rows(x: np.ndarray, who: np.ndarray) -> bool:
    """Does a column count the rows of every group, such as the visits of each patient?"""
    known = np.isfinite(x)
    cells = np.unique(np.column_stack([who[known], x[known]]), axis=0)
    steps = np.diff(cells[:, 1])[np.diff(cells[:, 0]) == 0]
    return steps.size > 0 and len(cells) == known.sum() and bool(np.mean(steps == 1) > 0.5)


def _by_group(p: _Parts, i: int, at: int, y: np.ndarray, rows: np.ndarray,
              both: np.ndarray) -> float:
    """Logarithm of the chance that every group is in order if only the group counted: some say yes
    more often than others, but not to those with high values."""
    who, chance = p.places[at][2][rows], 0.0
    for g in np.flatnonzero(both):
        mine = rows[(who == g) & np.isfinite(p.x[rows, i])]
        n0, n1 = _count(p.x[mine][:, [i]], y[mine], None if p.unit is None else p.unit[mine])
        chance -= float(_log_choose(n0 + n1, n1))
    return chance


def _by_score(p: _Parts, i: int, at: int, y: np.ndarray, rows: np.ndarray,
              range_: tuple[float, float]) -> float:
    """The same if only the score counted, where both answers occur: then a school in which all are
    admitted from 60 on would have been as likely as one in which nobody is."""
    x = p.x[rows, i]
    mine = rows[(x >= range_[0]) & (x <= range_[1])]
    who = p.places[at][2][mine]
    n0, n1 = _count(np.column_stack([p.x[mine, i], who]), y[mine],
                    None if p.unit is None else p.unit[mine], _in_steps(p.x[:, i]))
    ways = np.log(np.bincount(who) + 1.0).sum()  # every group may switch at any of its rows
    return float(ways - _log_choose(n0 + n1, n1))


def _conditions(y: np.ndarray, p: _Parts, own: set[str], rows: np.ndarray) -> list[tuple]:
    """Every condition that all yes's meet: from their smallest value on, up to their largest one,
    or in the groups where they occur. (axis or place, sign or groups, limit)"""
    out, yes = [], rows[y[rows] == 1]
    for i, v in enumerate(p.axes):
        x = p.x[yes, i]
        if v.source not in own and np.isfinite(x).any():
            out += [(i, ">=", float(np.nanmin(x))), (i, "<=", float(np.nanmax(x)))]
    for at, (_, source, who, names) in enumerate(p.places):
        if source in own or len(names) > FEW_VALUES or any(v.source == source for v in p.axes):
            continue
        there = np.zeros(len(names), dtype=bool)
        there[who[yes][who[yes] >= 0]] = True
        if not there.all():
            out.append((at, there, np.nan))
    return out


def _holds(c: tuple, p: _Parts, rows: np.ndarray) -> np.ndarray:
    """Which rows meet a condition: 1, 0, or NaN when nobody knows."""
    at, sign, limit = c
    if isinstance(sign, str):
        return meets(p.x[rows, at], sign, limit)
    who = p.places[at][2][rows]
    return np.where(who >= 0, sign[np.maximum(who, 0)] * 1.0, np.nan)


def _at_once(y: np.ndarray, p: _Parts, own: set[str]) -> Iterator[_Found]:
    """yes exactly where two conditions hold; with yes and no exchanged: where one is enough."""
    for kind, side in (("both", y), ("either", 1.0 - y)):
        rows = np.flatnonzero(np.isfinite(side))
        found = _conditions(side, p, own, rows)
        no = _spread_out(rows[side[rows] == 0], SAMPLE)
        if len(found) < 2 or not no.size:
            continue
        inside = np.nan_to_num(np.column_stack([_holds(c, p, no) for c in found])).astype(
            np.float32
        )
        together = inside.T @ inside
        alone = np.diag(together) == 0  # a condition that no other one has to help
        for a, b in np.argwhere(np.triu(together == 0, 1)):
            one, two = found[a], found[b]
            edges = [c for c in (one, two) if isinstance(c[1], str) and p.measured[c[0]]]
            if alone[a] or alone[b] or not edges or _source(one, p) == _source(two, p):
                continue
            h1, h2 = _holds(one, p, rows), _holds(two, p, rows)
            ok = np.isfinite(h1) & np.isfinite(h2)
            yes = side[rows] == 1
            if not np.array_equal((h1 == 1) & (h2 == 1) & ok, yes & ok) or not (yes & ok).any():
                continue
            chance = -np.inf
            for mine, other, c in ((h1, two, h2), (h2, one, h1)):
                strip = rows[ok & (mine == 1)]  # here the other condition has to do all the work
                spot = np.column_stack([_place_of(q, p, strip) for q in (one, two)])
                values = np.unique(_place_of(other, p, strip)).size
                few = not isinstance(other[1], str) or values <= FEW_VALUES
                n0, n1 = _count(spot if few else spot[:, [int(other is two)]],
                                c[ok & (mine == 1)], None if p.unit is None else p.unit[strip])
                chance = max(chance, few * values * np.log(2) - float(_log_choose(n0 + n1, n1)))
            yield _Found(kind, chance, (int(a), int(b)), (one, two),
                         (sum(not isinstance(c[1], str) for c in (one, two)),))


def _source(c: tuple, p: _Parts) -> str:
    return p.axes[c[0]].source if isinstance(c[1], str) else p.places[c[0]][1]


def _place_of(c: tuple, p: _Parts, rows: np.ndarray) -> np.ndarray:
    return p.x[rows, c[0]] if isinstance(c[1], str) else p.places[c[0]][2][rows].astype(float)


def _line_may_part(ones: np.ndarray, zeros: np.ndarray, i: np.ndarray, j: np.ndarray) -> np.ndarray:
    """For which pairs of columns could a straight line part these few rows with yes from those
    with no? Where all steps from a no to a yes lead into one half of the plane."""
    step = (ones[:, None] - zeros[None]).reshape(-1, ones.shape[1])
    turn = np.sort(np.arctan2(step[:, j], step[:, i]), axis=0)  # what is not known comes last
    turn = np.where(np.isfinite(turn), turn, np.nan_to_num(np.fmax.reduce(turn, axis=0)))
    return np.diff(np.vstack([turn, turn[:1] + 2 * np.pi]), axis=0).max(axis=0) > np.pi


def _directions(a: np.ndarray, b: np.ndarray, yes: np.ndarray) -> tuple[float, float] | None:
    """(from, to) of the angle of all directions along which every yes lies beyond every no; None
    when a straight line cannot part them. ``a`` and ``b`` are of similar size.

    Every yes and every no allow the half circle of directions that leads from the no to the yes.
    The pairs that matter are found one after the other: at the end of what is still allowed some
    pair is out of order, or none."""
    ones, zeros = np.flatnonzero(yes), np.flatnonzero(~yes)
    middle = np.arctan2(b[ones].mean() - b[zeros].mean(), a[ones].mean() - a[zeros].mean())
    lo, hi = middle - np.pi / 2, middle + np.pi / 2  # the means are in order as well
    for _ in range(500):
        for w in (lo + 1e-9 * (hi - lo), hi - 1e-9 * (hi - lo), (lo + hi) / 2):
            s = np.cos(w) * a + np.sin(w) * b
            i, j = ones[s[ones].argmin()], zeros[s[zeros].argmax()]
            if s[i] > s[j]:
                continue
            if a[i] == a[j] and b[i] == b[j]:
                return None  # the same place says yes and no
            turn = np.arctan2(b[i] - b[j], a[i] - a[j])
            turn += 2 * np.pi * np.round(((lo + hi) / 2 - turn) / (2 * np.pi))
            new = max(lo, turn - np.pi / 2), min(hi, turn + np.pi / 2)
            if new != (lo, hi):
                break
        else:
            return lo, hi
        lo, hi = new
        if not lo < hi:
            return None
    return None


def _weights(lo: float, hi: float, logs: bool) -> tuple[float, float, int] | None:
    """The plainest weights (of a, of b) for a ratio b / a between ``lo`` and ``hi``, and how plain
    they are. None when no number that somebody would choose lies there: nobody divides by the
    height to the power of 1.83, and where 0.93 and 0.97 are as good no weight is known."""
    for plain, q in enumerate(POWERS if logs else PLAIN):
        if lo < q < hi:
            n, m = abs(q.numerator), q.denominator
            share = 10.0 if n + m == 10 and q > 0 else 1.0  # 70% of the one and 30% of the other
            return m / share, q.numerator / share, plain
    if logs or lo < 0 < hi:
        return None
    n = roundest(lo, hi)
    unit = 10.0 ** (np.floor(np.log10(abs(n))) + 1 - _digits(n))
    return (1.0, n, len(PLAIN) + _digits(n)) if hi - lo <= 0.1 * unit else None


def _sums(y: np.ndarray, p: _Parts, own: set[str]) -> Iterator[_Found]:
    """A straight line parts yes from no, for two columns or for their logarithms."""
    known = np.isfinite(y)
    left, right = _pairs(p, [i for i in np.flatnonzero(p.measured) if p.axes[i].source not in own])
    if not left.size:
        return
    sides = [np.flatnonzero(known & (y == side)) for side in (1, 0)]
    with np.errstate(divide="ignore", invalid="ignore"):
        for logs in (False, True):
            above = np.nanmin(p.x, axis=0) > 0 if logs else np.ones(len(p.axes), dtype=bool)
            i, j = left[above[left] & above[right]], right[above[left] & above[right]]
            for most in (7, 14):  # most pairs fail on a few rows
                few = [np.log10(p.x[_spread_out(q, most)]) if logs else p.x[_spread_out(q, most)]
                       for q in sides]
                few = [np.where(np.isfinite(q), q, np.nan) for q in few]
                hopeful = _line_may_part(*few, i, j)
                i, j = i[hopeful], j[hopeful]
            for a, b in zip(i, j):
                fit = _line(y, p, int(a), int(b), logs)
                if fit is not None:
                    yield fit


def _line(y: np.ndarray, p: _Parts, i: int, j: int, logs: bool) -> _Found | None:
    """The plainest rule "sum of two columns from a value on" that all rows follow, if any does."""
    rows = np.flatnonzero(np.isfinite(y) & np.isfinite(p.x[:, i]) & np.isfinite(p.x[:, j]))
    pair, yes = p.x[rows][:, [i, j]], y[rows] == 1
    if min(yes.sum(), (~yes).sum()) < PLACES or logs and pair.min() <= 0:
        return None
    pair = np.log10(pair) if logs else pair
    size = pair.std(axis=0)
    free = _directions(pair[:, 0] / size[0], pair[:, 1] / size[1], yes) if size.min() > 0 else None
    if free is None:
        return None
    turn = np.array(free)
    if np.ptp(np.floor((turn + np.pi / 2) / np.pi)) > 0 or np.ptp(np.floor(turn / np.pi)) > 0:
        return None  # the direction of one column alone would do
    found = _weights(*np.sort(np.tan(turn) * size[0] / size[1]), logs)
    if found is None:
        return None
    wa, wb, plain = found
    s, up = wa * pair[:, 0] + wb * pair[:, 1], np.cos(turn.mean()) > 0
    below, above = (s[~yes].max(), s[yes].min()) if up else (s[yes].max(), s[~yes].min())
    if not below < above:
        return None
    chance = max(_beyond_one(p.x[rows], yes, p, c, rows, lambda n: n * n - n + 2.0) for c in (i, j))
    return _Found("sum", chance, (i, j), (wa, wb, logs, bool(up), below, above), (plain, logs))


# ---------------------------------------------------------------------------------------
# from a fit to a running variable
# ---------------------------------------------------------------------------------------


def _first_beyond(values: np.ndarray, yes: np.ndarray, up: bool) -> float:
    """The first value on the right side of the place where yes and no change."""
    ok = np.isfinite(values)
    return float(values[ok & (yes == up)].min())


def _enough(x: np.ndarray, yes: np.ndarray) -> bool:
    """Rows, and different values, on both sides of an edge."""
    ok = np.isfinite(x)
    x, yes = x[ok], yes[ok]
    least = max(12, int(np.ceil(0.01 * x.size)))
    return x.size >= ROWS_OF_A_RULE and all(
        side.sum() >= least and np.unique(x[side]).size >= PLACES for side in (yes, ~yes))


def _made(table: ColumnTable, new: Made, column: Variable, up: bool) -> Edge | None:
    """The running variable in the table, and the edge at which ``column`` switches."""
    known = np.isfinite(column.values)
    x, yes = np.where(known, new.values, np.nan), column.values == 1
    if not _enough(x, yes):
        return None
    new.zero = _first_beyond(x, yes, up)
    new = table._made(new)
    return Edge(new.key, new.zero)


def _use_margin(table, v, f: _Found, p: _Parts):
    (i, j), (sign,) = f.of, f.how
    a, b = p.axes[i], p.axes[j]
    if a.kind != "time" and np.unique(p.x[np.isfinite(p.x[:, i]), i]).size < np.unique(
            p.x[np.isfinite(p.x[:, j]), j]).size:  # the limit has fewer values than what it limits
        i, j, a, b = j, i, b, a
        sign = {">=": "<=", "<=": ">=", ">": "<", "<": ">"}[sign]
    name = f"{a.key} \u2212 {b.key}"
    new = Made(name, a.source, "numeric", p.x[:, i] - p.x[:, j], of=(a.key, b.key),
               where=f"where {a.key} reaches {b.key}")
    edge = _made(table, new, v, sign in (">=", ">"))
    says = {">=": "reaches", ">": "is above", "<=": "is at most", "<": "is below"}[sign]
    return edge and ((a.key, b.key), (edge,), f"{_yes(v)} exactly where {a.key} {says} {b.key}")


def _use_own(table, v, f: _Found, p: _Parts):
    (i, at), (up, below, above) = f.of, f.how
    x, (by, _, who, names) = p.axes[i], p.places[at]
    ends = np.quantile(p.x[np.isfinite(p.x[:, i]), i], [0.01, 0.99])
    logs = x.transform == "log10"
    both = np.isfinite(below) & np.isfinite(above)
    with np.errstate(divide="ignore", invalid="ignore"):
        wide = (np.log10(above / below) / np.log10(ends[1] / ends[0]) if logs else
                (above - below) / (ends[1] - ends[0])) > WIDE_GAP
    use = both & ~wide if (both & ~wide).sum() >= 2 else both
    own, place = {}, np.full(len(names), -1)
    signs = [limit_between(below[g], above[g], up) for g in np.flatnonzero(use)]
    strict = np.mean([s in "<>" for s, _ in signs]) > 0.5
    for g, (s, c) in zip(np.flatnonzero(use), signs):
        if (s in "<>") != strict:  # one way to write the rule for all groups
            c = above[g] if up != strict else below[g]
        place[g], own[names[g]] = len(own), float(c)
    if len(own) > MOST_OWN:
        return None
    group = np.where(who >= 0, place[np.maximum(who, 0)], -1)
    limit = np.array([*own.values(), np.nan])[group]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = np.log10(p.x[:, i] / limit) if logs else p.x[:, i] - limit
    name = f"{x.key} {'÷' if logs else chr(0x2212)} cutoff by {by}"
    new = Made(name, x.source, "numeric", u, "log10" if logs else "identity", of=(x.key, by),
               by=by, own=own, who=group, where=_own_place(x.key, by))
    edge = _made(table, new, v, up)
    word = ("is above" if up else "is below") if strict else "reaches" if up else "is at most"
    return edge and ((x.key, by), (edge,), f"{_yes(v)} exactly where {x.key} {word} a value that "
                     f"depends on {by}: {own_words(own)}")


def _own_place(x: str, by: str, what: str = "cutoff") -> str:
    """Where all groups are compared: "at the score cutoff of each school"."""
    from natex.sweep.findings import NAMED

    if what == "bend":
        return f"at a value of {x} that depends on {by}"
    if name_words(by) & NAMED:
        return f"at the {x} cutoff of each {by}"
    return f"at a cutoff of {x} that depends on {by}"


def own_words(own: dict[str, float], by: str = "", most: int = 6) -> str:
    """The cutoff of every group: 60 for A, 65 for B and 70 for C, or 500 for household size 1
    and 700 for 2 where a number alone does not say what it is (``by`` does)."""
    if len(own) > most:
        lo, hi = min(own.values()), max(own.values())
        return f"from {value_text(lo)} to {value_text(hi)} in {len(own)} groups"
    items = [f"{value_text(c)} for {name}" for name, c in own.items()]
    if by and not any(q.isalpha() for q in "".join(own)):
        items[0] = items[0].replace(" for ", f" for {by} ", 1)
    return " and ".join([", ".join(items[:-1]), items[-1]])


def _use_conditions(table, v, f: _Found, p: _Parts):
    one, two = f.how
    y = v.values if f.kind == "both" else 1.0 - v.values
    known = np.isfinite(y)
    ready = []
    for c, other in ((one, two), (two, one)):
        if not isinstance(c[1], str):  # the groups in which it holds, and the others
            column, _, _, names = p.places[c[0]]
            inside = [n for n, there in zip(names, c[1]) if there]
            outside = [n for n in names if n not in inside]
            ready.append((_of_groups(table, column, inside, outside),
                          f"{column} is {any_of(inside if f.kind == 'both' else outside)}", None))
            continue
        i, sign, _ = c
        x = p.x[:, i]
        strip = known & (_holds(other, p, np.arange(table.n)) == 1) & np.isfinite(x)
        inside, outside = x[strip & (y == 1)], x[strip & (y == 0)]
        up = sign == ">="
        below, above = (outside.max(), inside.min()) if up else (inside.max(), outside.min())
        s, limit = limit_between(below, above, up == (f.kind == "both"))
        told, rest = (cut(table, p.axes[i].key, q, limit) for q in (s, OTHER[s]))
        told.around["", ""] = rest.around["", ""] = below, above
        ready.append((told if f.kind == "both" else rest, told.words, (i, strip, up)))
    edges = []
    for (_, _, edge), (group, *_) in zip(ready, reversed(ready)):
        if edge is None or not p.measured[edge[0]]:
            continue
        i, strip, up = edge
        r = p.axes[i]
        x = np.where(strip, r.values, np.nan)
        if _enough(x, y == 1):
            edges.append(Edge(r.key, _first_beyond(x, y == 1, up), group.key))
    if not edges:
        return None
    of = tuple(p.axes[c[0]].key if isinstance(c[1], str) else p.places[c[0]][0] for c in (one, two))
    word = " and " if f.kind == "both" else " or "
    return of, tuple(edges), f"{_yes(v)} exactly where {word.join(r[1] for r in ready)}"


def _of_groups(table: ColumnTable, column: str, inside: list[str], outside: list[str]) -> Variable:
    """The rows of some groups of a column: one side of a yes/no column, or some of its values."""
    if column in table.categories:
        return table.group(column, inside, outside)
    flag = next(v for v in table.of_kind("binary") if v.source == column and v.transform == "flag")
    return next(side for side in table.sides(flag) if side.level == inside[0] or side.key == (
        f"{column} = {inside[0]}") or side is flag and inside[0] == "yes")


def _use_sum(table, v, f: _Found, p: _Parts):
    (i, j), (wa, wb, logs, up, below, above) = f.of, f.how
    a, b = p.axes[i], p.axes[j]
    if logs:
        below, above, wa, wb = below / wa, above / wa, 1.0, wb / wa
        s, limit = limit_between(10.0**below, 10.0**above, up)
        with np.errstate(divide="ignore", invalid="ignore"):
            values = np.where((p.x[:, i] > 0) & (p.x[:, j] > 0),
                              p.x[:, i] ** wa * p.x[:, j] ** wb, np.nan)
        name = _power_words(a.key, b.key, wb)
    else:
        s, limit = limit_between(below, above, up)
        values = wa * p.x[:, i] + wb * p.x[:, j]
        name = _sum_words(a.key, b.key, wa, wb)
    known = values[np.isfinite(values)]
    ratio = _wants_log(known)
    new = Made(name, a.source, "numeric", np.log10(values) if ratio else values,
               "log10" if ratio else "identity", of=(a.key, b.key))
    edge = _made(table, new, v, up)
    said = f"{value_text(limit)} {SIGNS[s]}" if SIGNS[s].startswith("or") else (
        f"{SIGNS[s]} {value_text(limit)}")
    return edge and ((a.key, b.key), (edge,), f"{_yes(v)} exactly where {name} is {said}")


def _sum_words(a: str, b: str, wa: float, wb: float) -> str:
    """2 a + b, a - 0.5 b"""
    def times(w: float, name: str) -> str:
        return name if w == 1 else f"{exact_number(w)} {name}"

    return f"{times(wa, a)} {'+' if wb > 0 else chr(0x2212)} {times(abs(wb), b)}"


def _power_words(a: str, b: str, power: float) -> str:
    """a / b, a x b, weight / height squared"""
    high = {1.0: "", 2.0: "\u00b2", 3.0: "\u00b3"}.get(abs(power))
    if high is None:
        root = {0.5: "\u221a", 1 / 3: "\u00b3\u221a"}
        name = next(f"{sign}{b}" for q, sign in root.items() if abs(abs(power) - q) < 1e-9)
    else:
        name = f"{b}{high}"
    return f"{a} {'/' if power < 0 else chr(0xd7)} {name}"


# ---------------------------------------------------------------------------------------
# amounts
# ---------------------------------------------------------------------------------------


def _own_bends(table: ColumnTable, rel, p: _Parts) -> list[TwoColumns]:
    """Amounts that are made of straight lines along a column in every group of another one, with
    a bend at a place of its own: a benefit that is capped at an amount for each family size."""
    linked = {b for _, b in rel.rules} | {b for _, b in rel.same}
    amounts = [v for v in table.of_kind("numeric") if v.outcome and v.key not in linked]
    if not amounts:
        return []
    y, out, done = np.column_stack([raw(v) for v in amounts]), [], set()
    for column, source, who, names in p.places:
        if not 2 <= len(names) <= FEW_VALUES:
            continue
        size = np.bincount(who[who >= 0], minlength=len(names))
        largest = np.flatnonzero(who == size.argmax())
        for i in np.flatnonzero(p.measured):
            r, x = p.axes[i], p.x[:, i]
            few = _spread_out(largest[np.isfinite(x[largest])], 120)
            few = few[np.argsort(x[few], kind="stable")]
            if few.size < 40:
                continue
            # along a few lines and steps an amount goes up and down a few times at most
            path = y[few]
            way, wide = np.nansum(np.abs(np.diff(path, axis=0)), axis=0), np.ptp(path, axis=0)
            for k in np.flatnonzero(way <= 0.1 * few.size * wide):
                v = amounts[k]
                if (
                    v.key in done
                    or len({r.source, v.source, source}) < 3
                    or rel.linked(r.key, v.key)
                ):
                    continue
                bends = _bends(x, y[:, k], who, size)
                rule = _use_bends(table, rel, v, r, x, column, who, names, bends) if (
                    len(bends) > 1) else None
                if rule is not None:
                    out.append(rule)
                    done.add(v.key)
    return out


def _bends(x: np.ndarray, y: np.ndarray, who: np.ndarray, size: np.ndarray) -> dict[int, float]:
    """The one bend of an amount in every group with enough rows; none if a group has another
    number of them, if the amount jumps, or if it is no such function there."""
    out: dict[int, float] = {}
    for g in np.argsort(-size, kind="stable"):
        mine = (who == g) & np.isfinite(y) & np.isfinite(x)
        if mine.sum() < 20 or np.unique(y[mine]).size < 5:
            continue
        found = schedule(x[mine], y[mine], bends=True)
        if found is None or len(found) != 1:
            return {}
        out[int(g)] = found[0]
    return dict(sorted(out.items()))


def _use_bends(table, rel, v, r, x, column, who, names, bends) -> TwoColumns | None:
    logs = r.transform == "log10"
    known = np.unique(x[np.isfinite(x)])
    own = {}
    for g, c in bends.items():
        at = int(np.searchsorted(known, c))
        lo, hi = known[max(at - 1, 0)], known[min(at, known.size - 1)]
        own[names[g]] = roundest(lo, hi) if lo < c <= hi else float(c)
    spread = float(np.ptp(np.quantile(known, [0.01, 0.99])))
    if np.ptp(list(own.values())) <= 0.02 * spread:  # one place for all: a rule of one column
        c = float(np.median(list(own.values())))
        at = float(np.log10(c)) if logs else c
        rel.rules[r.key, v.key] = [at]
        rel.schedules.add((r.key, v.key))
        return None
    place = np.full(len(names), -1)
    place[list(bends)] = np.arange(len(bends))
    group = np.where(who >= 0, place[np.maximum(who, 0)], -1)
    limit = np.array([*own.values(), np.nan])[group]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = np.log10(x / limit) if logs else x - limit
    if min((u < 0).sum(), (u >= 0).sum()) < rows_needed(table.n):
        return None
    name = f"{r.key} {'÷' if logs else chr(0x2212)} bend by {column}"
    new = table._made(Made(name, r.source, "numeric", u, "log10" if logs else "identity",
                           of=(r.key, column), by=column, own=own, who=group,
                           where=_own_place(r.key, column, "bend"), what="bend"))
    return TwoColumns(v.key, "own", (r.key, column), (Edge(new.key, 0.0),),
                      f"{v.key} changes its slope exactly at a value of {r.key} that depends on "
                      f"{column}: {own_words(own)}", 0.0, bends=True)


# ---------------------------------------------------------------------------------------
# the search for rules
# ---------------------------------------------------------------------------------------


def two_columns(table: ColumnTable, rel) -> list[TwoColumns]:
    """Every column that follows two others exactly. The new running variables and groups are added
    to the table, and what follows from what is noted in ``rel``."""
    if table.series is not None:
        return []
    p = _parts(table, rel)
    if not p.measured.any():
        return []
    centred = _centred(table, rel)
    columns = _treatments(table, rel, centred)
    k, m, g = len(p.axes), int(p.measured.sum()), len(p.places)
    tried = max(len(columns), 1) * (k * (k - 1) / 2 * 5 + 2 * m * g + (2 * k + g) ** 2)
    out = []
    once_more: dict[str, TwoColumns] = {}
    for v in columns:
        counts = [c for c in sorted(centred) if (c, v.key) in rel.rules]
        own = {v.source, *(a.source for a in _amounts(table, v.key)), *(
            table[c].source for c in counts)}
        if p.unit is None and _adopted(table, v, p):
            continue
        use = {"margin": _use_margin, "own": _use_own, "both": _use_conditions,
               "either": _use_conditions, "sum": _use_sum}
        for search in (_margins, _own) if counts else (_margins, _own, _at_once, _sums):
            found = [f for f in search(v.values, p, own) if f.log_chance + np.log(tried)
                     <= np.log(RARE)]
            rule = None
            for f in sorted(found, key=lambda f: (f.plain, f.log_chance)):
                made = use[f.kind](table, v, f, p)
                if made is not None:
                    of, edges, words = made
                    rule = TwoColumns(v.key, f.kind, of, edges, words,
                                      float(min(1.0, np.exp(f.log_chance) * tried)))
                    break
            if rule is not None:
                out.append(rule)
                once_more.update((c, rule) for c in counts if _few_between(
                    as_written(table[c]), table[rule.edges[0].running].values))
                break
    out += _own_bends(table, rel, p)
    for rule in out:
        _note_down(table, rel, rule)
    for c, rule in once_more.items():  # the same rule in one column: told once, with the limits
        says = [b for a, b in rel.rules if a == c]
        of = [k for k in (*rule.of, rule.edges[0].running) if k in table and (
            table[k].kind != "binary")]
        rel.same |= {(k, b) for k in of for b in (c, *says) if b != k}
        for b in says:
            del rel.rules[c, b]
    rel.two = out
    return out


def _adopted(table: ColumnTable, v: Variable, p: _Parts) -> bool:
    """Did every group start at a date of its own? Everything that grows meanwhile then has a
    "cutoff" in every group as well."""
    known = np.isfinite(v.values)
    for t in table.of_kind("time"):
        for _, source, who, names in p.places:
            ok = known & (who >= 0) & np.isfinite(t.values)
            if source in (v.source, t.source) or np.unique(v.values[ok]).size < 2:
                continue
            ends = _group_ends(t.values[ok][:, None], v.values[ok], who[ok], len(names))[:, :, 0]
            both = np.isfinite(ends).all(axis=0)
            if both.sum() >= 2 and (np.all(ends[1][both] < ends[2][both])
                                    or np.all(ends[3][both] < ends[0][both])):
                return True
    return False


def without_luck(table: ColumnTable, rel, tried: float) -> None:
    """Drop the rules that chance explains, in a table that is one of ``tried`` groups of rows: of
    five states with large districts the three with a high index may well be the southern ones."""
    rules = [(r, v) for r, v in rel.rules if table[v].kind == "binary"]
    axes = len(table.of_kind("time", "numeric"))
    pairs = max(tried, 1) * max(axes * len(table.of_kind("binary")), 1)
    for r, v in rules:
        x, y = table[r].values, table[v].values
        ok = np.isfinite(x) & np.isfinite(y)
        unit = None if table.panel is None else table.units[table.panel.unit][ok]
        n0, n1 = _count(x[ok][:, None], y[ok], unit, _in_steps(x))
        if np.log(2.0 * pairs * (n0 + n1 + 1)) - _log_choose(n0 + n1, n1) > np.log(RARE):
            del rel.rules[r, v]


def _note_down(table: ColumnTable, rel, rule: TwoColumns) -> None:
    """A treatment is no outcome of what decides about it, nor is its amount, and a score is none
    of its own parts."""
    parents = [k for k in rule.of if k in table and table[k].kind != "binary"]
    amounts = [a.key for a in _amounts(table, rule.column)]
    rel.same |= {(k, c) for k in parents for c in (rule.column, *amounts)}
    for e in rule.edges:
        if e.group is None:
            rel.same |= {(e.running, k) for k in (*parents, *amounts)}
            rel.rules[e.running, rule.column] = [e.at]
            if rule.bends:
                rel.schedules.add((e.running, rule.column))


def without_amounts(table: ColumnTable, hits: Sequence) -> list:
    """Breaks without those of an amount at a place where more rows get any of it: they get more
    because more of them get something. It is looked up there like every other column. But if the
    amount says far more clearly that something happened, those who had some got more as well: a
    training raises what people earn, and not only how many earn anything. And what one group of
    people gets more often than the others says nothing about another group."""
    def paid(t) -> bool:
        return t.target in table and table[t.target].kind == "numeric" and any(
            o.running == t.running and (o.group == t.group or t.design not in ("did", "waves"))
            and o.target in table and table[o.target].kind == "binary"
            and o.cutoff_ci[0] <= t.cutoff_ci[1] and t.cutoff_ci[0] <= o.cutoff_ci[1]
            and o.p_value**2 <= t.p_value
            and amount_of(table[t.target].values, table[o.target].values) for o in hits)

    return [t for t in hits if not paid(t)]


def parents(v: Variable) -> tuple[str, ...]:
    """The columns that a running variable or a group is made of."""
    return v.of if isinstance(v, Made) else (v.source,)


# ---------------------------------------------------------------------------------------
# what is asked at the edges, and what is told once
# ---------------------------------------------------------------------------------------


def edges_of(two: Sequence[TwoColumns]) -> dict[tuple[str, str, float], tuple[str, ...]]:
    """(running variable, group, cutoff) of the edges that only some rows have, each with the
    columns that switch there."""
    out: dict[tuple[str, str, float], tuple[str, ...]] = {}
    for rule in two:
        for e in rule.edges:
            if e.group is not None:
                key = e.running, e.group, e.at
                out[key] = (*out.get(key, ()), rule.column)
    return out


def rule_jobs(table: ColumnTable, two: Sequence[TwoColumns], *, rel, designs, targets, groups):
    """What is asked at the edges of the rules: every column, among the rows that the rule leaves
    open there. Who asks for this design alone gets the rules with one running variable as well."""
    from natex.sweep.designs import plan

    wanted = None if designs is None else set(designs)
    jobs, limits = [], dict(rel=rel, targets=targets)
    if wanted is None or wanted & {"corner", "within"}:
        for (running, group, at), columns in edges_of(two).items():
            if groups is None or group in groups:
                jobs += plan(table, designs=["within"], groups=[group],
                             at=[(running, at, " and ".join(columns[:3]))], **limits)
    if wanted is not None and "corner" in wanted and "rd" not in wanted:
        at = {(e.running, e.at): rule.column for rule in two for e in rule.edges if e.group is None}
        jobs += plan(table, designs=["rd", "density"], groups=groups,
                     at=[(r, c, column) for (r, c), column in at.items()], **limits)
    return jobs


def _with_values(table: ColumnTable, key: str, values: np.ndarray) -> ColumnTable:
    """The same table with other values in one variable."""
    old = table[key]
    return replace(table, variables=[replace(v, values=values) if v is old else v
                                     for v in table.variables], _along={}, _cycles={})


def _without_effect(table: ColumnTable, target: str, rule: TwoColumns) -> ColumnTable:
    """The table as it would be if the rule had never applied: its effect on one column, measured
    at the cutoff, is taken out where the rule says yes. Every group has an effect of its own."""
    from natex.sweep.local import local_fit

    r, v, d = table[rule.edges[0].running], table[target], table[rule.column]
    kind = "kink" if rule.bends else "jump"
    after = np.isfinite(r.values) & (r.values >= r.zero)
    part = np.clip(r.values - r.zero, 0, None) if rule.bends else after * 1.0
    who = r.who if r.who is not None else np.zeros(table.n, dtype=int)
    y, all_ = v.values.copy(), local_fit(r.values, r.along(v).values, r.zero, kind)
    for g in np.unique(who[who >= 0]):
        fit = local_fit(np.where(who == g, r.values, np.nan), v.values, r.zero, kind)
        size = fit.estimate if fit.se > 0 and min(fit.n_left, fit.n_right) >= 10 else all_.estimate
        mine = (who == g) & np.isfinite(part) & np.isfinite(d.values)
        if np.isfinite(size):
            y[mine] -= size * part[mine]
    return _with_values(table, target, y)


def _without_corner(table: ColumnTable, target: str, rule: TwoColumns) -> ColumnTable:
    """The same for a rule with two conditions: its effect is measured at the edge with more
    rows."""
    from natex.sweep.local import local_fit

    v, d = table[target], table[rule.column]
    yes = np.where(np.isfinite(d.values), (d.values > np.nanmin(d.values)) * 1.0, np.nan)
    fits = []
    for e in rule.edges:
        x = np.where(table[e.group].values == 1, table[e.running].values, np.nan)
        fit = local_fit(x, v.values, e.at, "jump")
        way = np.nanmean(yes[x >= e.at]) - np.nanmean(yes[x < e.at])  # who has it: 1 above, or -1
        fits.append((min(fit.n_left, fit.n_right), fit.estimate * np.sign(way)))
    size = max(fits)[1]
    return _with_values(table, target, v.values - size * np.nan_to_num(yes)) if (
        np.isfinite(size)) else table


def told_once(table: ColumnTable, events: list, two: Sequence[TwoColumns], rng) -> tuple[list, int]:
    """A rule that needs two columns also shows along each of them alone: the average of all
    schools bends between the lowest and the highest cutoff, and every school jumps at its own.
    Such breaks are dropped if nothing is left of them once the effect of the rule is taken out,
    or without the rows that it concerns. Of two edges of one rule the clearer one is told; the
    other one is a check (:mod:`natex.sweep.edges`). What else happens to the same rows, at a value
    of its own, is a second story. Also returns how many were dropped."""
    from natex.sweep.runner import _ask_at

    gone = 0
    for rule in two:
        edges = {(e.running, e.group) for e in rule.edges}
        mine = [e for e in events if rule.column in e.rule and
                (e.lead.running, e.lead.group) in edges]
        for k in dict.fromkeys(m.target for e in mine for m in e.members):
            at = [(e, m) for e in mine for m in e.members if m.target == k]
            best = min(at, key=lambda q: q[1].p_value)[0].lead
            for e, m in at:
                if (e.lead.running, e.lead.group) != (best.running, best.group):
                    e.members = [o for o in e.members if o is not m]
                    gone += 1
        told = {m.target for e in mine for m in e.members}
        for e in events:
            t = e.lead
            if e in mine or t.label is not None or t.design not in ("rd", "within") or (
                    t.running not in rule.of) or (t.running, t.group) in edges:
                continue
            for m in [m for m in e.members if m.target in told]:
                here = [q for q in rule.edges if q.running == t.running]
                if rule.edges[0].group is None:
                    rest = _without_effect(table, m.target, rule)
                elif any(min(m.cutoff_ci[0], m.gap[0]) <= q.at <= max(m.cutoff_ci[1], m.gap[1])
                         for q in here):
                    rest = table.blank(m.target, table[here[0].group].values == 1)
                else:
                    rest = _without_corner(table, m.target, rule)
                if not _ask_at(rest, m, rng.spawn(1)[0], 99).p_value <= 0.05:
                    e.members = [o for o in e.members if o is not m]
                    if m.group is not None and rule.edges[0].group is None:  # one of the schools
                        next(o for o in mine if m.target in {q.target for q in o.members}
                             ).parts.append(m)
                    gone += 1
        for e in events:
            if e.members and e.lead not in e.members:
                e.lead = min(e.members, key=lambda m: m.p_value)
        events = [e for e in events if e.members]
    return events, gone


__all__: Sequence[str] = ["Edge", "Made", "TwoColumns", "edges_of", "parents", "rule_jobs",
                          "told_once", "two_columns", "without_amounts", "without_luck"]
