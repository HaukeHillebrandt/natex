"""What is asked about a finding at a cutoff that needs two columns, and how it is told.

The statistics that find such a place are in :mod:`natex.sweep.corners`. Here are the checks that
only these findings have, and their words:

``in most groups``  all schools are compared at their own cutoffs. Then the change has to show in
                    most of them, and in none of them the other way round
``the other edge``  a rule with two conditions has two edges. Whoever gets help from 65 on if the
                    income is low enough also loses it above that income
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

import numpy as np

from natex.sweep.columns import ColumnTable, Variable
from natex.sweep.corners import Made, TwoColumns, own_words
from natex.sweep.cuts import Cut, as_written, cut, meets
from natex.sweep.designs import Test
from natex.sweep.findings import Check, Effect, Finding, _change, _verdict, _where
from natex.sweep.local import LocalFit, measure
from natex.words import value_text

VISIBLE = 1.0  # standard errors that a change has to be worth in a group that has a say
AGAINST = 2.5  # standard errors by which a group clearly goes the other way


def cutoffs_of(r: Variable) -> str:
    """": at 60 for A, 65 for B and 70 for C", for a running variable with several cutoffs."""
    if not isinstance(r, Made) or not r.own:
        return ""
    words = own_words(r.own, r.by)
    return f": at values {words}" if words.startswith("from") else f": at {words}"


def rule_words(two: Sequence[TwoColumns], columns: Sequence[str], t: Test) -> str:
    """The rule behind an edge that only some rows have: along one column it is only half told."""
    rule = next((r for r in two if r.column in columns and any(
        (e.running, e.group) == (t.running, t.group) for e in r.edges if e.group)), None)
    return "" if rule is None else f" That is a rule in this table: {rule.words}."


def whom(g: Variable, rows: str) -> str:
    """The rows of a group: "among patients with income up to 20,000", "in region = north"."""
    return f"among {rows} with {g.among}" if isinstance(g, Cut) else f"in {g.key}"


def nothing_like_it(rest: Effect | LocalFit, own: Effect | LocalFit) -> bool:
    """Do the others stand still where a group moves? Their interval holds zero, and nothing that is
    half as large as what the group does. A wide interval says that nobody knows."""
    way = np.sign(own.estimate)
    return bool(rest.ci[0] <= 0 <= rest.ci[1] and max(way * np.array(rest.ci)) < abs(own.estimate) / 2)


def by_group(r: Made, v: Variable, fit: LocalFit, kind: str) -> list[tuple[str, float, float, int]]:
    """(group, change, standard error, rows) at the cutoff of every group, near it. For a jump all
    groups share the slopes on both sides, since few of them have rows enough for lines of their
    own; a bend is that of lines through the rows of the group."""
    u, h = r.values - fit.cutoff, fit.bandwidth
    near = np.isfinite(u) & np.isfinite(v.values) & (np.abs(u) < h) & (r.who >= 0)
    after = u >= 0
    (_, below), (_, above) = fit.lines
    out = []
    for g, name in enumerate(r.own):
        mine = near & (r.who == g)
        n = int(min((mine & after).sum(), (mine & ~after).sum()))
        if n < 5:
            continue
        if kind == "jump":
            sides = [(v.values - slope * u)[mine & side]
                     for side, slope in ((~after, below), (after, above))]
            size = sides[1].mean() - sides[0].mean()
            error = np.sqrt(sum(s.var(ddof=1) / s.size for s in sides))
        else:
            a = np.column_stack([np.ones(mine.sum()), u[mine], np.clip(u[mine], 0, None)])
            size = np.linalg.lstsq(a, v.values[mine], rcond=None)[0]
            left = v.values[mine] - a @ size
            error = np.sqrt(np.linalg.pinv(a.T @ a)[2, 2] * (left @ left) / (left.size - 3))
            size = size[2]
        out.append((name, float(size), float(error), int(mine.sum())))
    return out


def in_most_groups(r: Made, each: Sequence[tuple], effect: float) -> Check:
    """Does the change show in most of the groups, or is it that of one of them? ``each`` is what
    :func:`by_group` says."""
    seen = [(name, d, se) for name, d, se, _ in each if se > 0 and abs(effect) >= VISIBLE * se]
    way = np.sign(effect)
    same = sum(way * d > 0 for _, d, _ in seen)
    against = [name for name, d, se in seen if way * d <= -AGAINST * se]
    k = len(seen)
    return _verdict(
        "in most groups", float(k) if k >= 2 else None, same >= 2 / 3 * k and not against,
        f"the change goes the same way in {same if same < k else 'all'}"
        f"{f' of {k}' if same < k else f' {k}'} groups ({r.by}) with enough rows",
        f"{against[0]} goes the other way" if against else
        f"the change goes the same way in only {same} of {k} groups ({r.by})",
        f"too few rows to look at each {r.by} by itself")


def other_edge(table: ColumnTable, two: Sequence[TwoColumns], e, f: Finding,
               rng: np.random.Generator) -> Check | None:
    """The same change at the other condition. Where the limit of the group is crossed it has to
    turn back: that is a second discontinuity, with other rows."""
    t = f.test
    if t.design != "within" or t.kind != "jump" or not t.clear:
        return None
    rule = next((q for q in two if q.column in e.rule and any(
        (o.running, o.group) == (t.running, t.group) for o in q.edges)), None)
    if rule is not None and len(rule.edges) == 2:
        here = next(o for o in rule.edges if (o.running, o.group) == (t.running, t.group))
        there = next(o for o in rule.edges if o is not here)
        d, (ups, downs) = table[rule.column].values, ([], [])
        for o in (here, there):  # does the rule begin or end there?
            r, inside = table[o.running], table[o.group].values == 1
            ups.append(np.nanmax(np.where(inside & (r.values >= o.at), d, np.nan)))
            downs.append(np.nanmax(np.where(inside & (r.values < o.at), d, np.nan)))
        way = np.sign(f.effect.estimate) * np.prod([1 if u > w else -1 for u, w in zip(ups, downs)])
        return _turns_back(table, t, there.running, there.at, there.group, way, 1, f, rng)
    g = table[t.group]
    if rule is not None or not isinstance(g, Cut) or table[g.of].kind == "time":
        return None
    if g.tried:  # found by a search, which also looked for the jump back
        return _found_back(table, g)
    z, best = table[g.of], None
    x = z.values[np.isfinite(z.values)]
    first = x[meets(_plain(z, x), ">=" if g.sign in (">=", "<") else ">", g.limit) == 1]
    if not first.size:
        return None
    lower = g.sign in ("<=", "<")
    c = float(as_written(table[t.running])[np.flatnonzero(
        table[t.running].values >= t.cutoff)].min())
    for sign, side in ((">=", 1), ("<", -1)):
        half = cut(table, t.running, sign, c).key
        way = np.sign(f.effect.estimate) * side * (-1 if lower else 1)
        check = _turns_back(table, t, z.key, float(first.min()), half, way, 2, f, rng.spawn(1)[0])
        if best is None or check.passed or best.passed is None:
            best = check
        if best.passed:
            break
    return best if best.passed else replace(best, passed=None)


def _plain(z: Variable, x: np.ndarray) -> np.ndarray:
    return as_written(replace(z, values=x))


def _turns_back(table: ColumnTable, t: Test, running: str, at: float, group: str, way: float,
                tried: int, f: Finding, rng: np.random.Generator) -> Check:
    """The change of ``t`` at the limit of its group, among the rows of ``group``: ``way`` is the sign
    that it has to have there, and it is the clearer one of ``tried``."""
    v, r, inside = table[t.target], table[running], table[group].values == 1
    fit = measure(r.values, np.where(inside, v.values, np.nan), at, "jump", rng.spawn(1)[0],
                  unit=table.dependent(running, t.target))
    size, interval = _change(v, Effect(fit.estimate, fit.se, fit.ci, fit.left, fit.right))
    place = _where(r, replace(t, running=running, group=group, cutoff=at, label=None,
                              cutoff_ci=(at, at), gap=_gap(r.values, at), named=float("nan")))
    told = f"{place} {whom(table[group], table.rows_are)} it is {size} (95% interval {interval})"
    lo, hi = sorted(way * q for q in fit.ci)
    known = np.isfinite(fit.estimate) and (lo > 0 or hi < abs(f.effect.estimate) / 2)
    return _verdict("the other edge", fit.estimate if known else None,
                    lo > 0 and tried * fit.p_value <= 0.05, f"it turns back at the other limit: {told}",
                    f"it does not turn back at the other limit: {told}",
                    f"too few {table.rows_are} to see whether the change turns back {place}")


def _found_back(table: ColumnTable, g: Cut) -> Check:
    """What the search for the limit found along the column that was cut."""
    back = g.back
    place = "" if back is None else (f"{_where(table[g.of], back)} "
                                     f"{whom(table[back.group], table.rows_are)}")
    return _verdict("the other edge", None if back is None else back.p_value, back is not None,
                    f"it turns back at the other limit: a jump the other way {place}, found by a "
                    f"search of its own (p = {back.p_value:.2g})" if back is not None else "", "",
                    f"these data do not show whether the change stops abruptly at a value of {g.of} "
                    "or fades out")


def limit_words(table: ColumnTable, g: Variable) -> str:
    """How exactly the limit of a group is known that was found by a search."""
    if not isinstance(g, Cut) or not g.tried:
        return ""
    z, (lo, hi) = table[g.of], g.around
    x = as_written(z)
    between = np.isfinite(x) & (x > lo) & (x < hi)
    if between.sum() <= max(1, 0.005 * np.isfinite(x).sum()):
        return ""
    ends = (z.place(lo), z.place(hi)) if z.kind == "time" else (value_text(lo), value_text(hi))
    return "" if ends[0] == ends[1] else (
        f" The limit of {g.of} may lie anywhere from {ends[0]} to {ends[1]}.")


def _gap(x: np.ndarray, at: float) -> tuple[float, float]:
    """The values next to a cutoff."""
    below = x[np.isfinite(x) & (x < at)]
    return (float(below.max()) if below.size else at), at
