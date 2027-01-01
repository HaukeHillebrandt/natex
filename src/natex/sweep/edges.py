"""What is asked about a finding at a cutoff that needs two columns, and how it is told.

The statistics that find such a place are in :mod:`natex.sweep.corners`. Here are the checks that
only these findings have, and their words:

``in most groups``  all schools are compared at their own cutoffs. Then the change has to show in
                    most of them, and in none of them the other way round
``the other edge``  a rule with two conditions has two edges. Whoever gets help from 65 on if the
                    income is low enough also loses it above that income
``held-out halves``  every finding has this check. A corner that no column records may not leave it
                    open: nothing else says that it is more than a few rows that are alike
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

import numpy as np

from natex.sweep.columns import ColumnTable, Variable
from natex.sweep.corners import Made, TwoColumns, own_words
from natex.sweep.cuts import Cut, as_written, halves, meets
from natex.sweep.designs import Test
from natex.sweep.findings import (
    HALVES,
    Check,
    Effect,
    Finding,
    _change,
    _held_out,
    _verdict,
    _where,
    called,
)
from natex.sweep.local import LocalFit, held_out_check, measure
from natex.words import value_text

VISIBLE = 1.0  # standard errors that a change has to be worth in a group that has a say
AGAINST = 2.5  # standard errors by which a group clearly goes the other way
TO_SPLIT = 24  # different values of x that local.halves needs


def cutoffs_of(r: Variable) -> str:
    """": at 60 for A, 65 for B and 70 for C", for a running variable with several cutoffs."""
    if not isinstance(r, Made) or not r.own:
        return ""
    words = own_words(r.own, r.by)
    return f": at values {words}" if words.startswith("from") else f": at {words}"


def _begins_at(rule: TwoColumns, t: Test) -> bool:
    """Is this break an edge of the rule? The same rows may have a second limit further on."""
    return any((e.running, e.group) == (t.running, t.group) and min(t.cutoff_ci[0], t.gap[0]) <= (
        e.at) <= max(t.cutoff_ci[1], t.gap[1]) for e in rule.edges)


def rule_words(two: Sequence[TwoColumns], columns: Sequence[str], t: Test) -> str:
    """The rule behind an edge that only some rows have: along one column it is only half told."""
    rule = next((r for r in two if r.column in columns and t.group and _begins_at(r, t)), None)
    return "" if rule is None else f" That is a rule in this table: {rule.words}."


def whom(g: Variable, rows: str) -> str:
    """The rows of a group: "among patients with income up to 20,000", "in region = north"."""
    return f"among {rows} with {g.among}" if isinstance(g, Cut) else f"in {called(g)}"


def nothing_like_it(rest: Effect | LocalFit, own: Effect | LocalFit) -> bool:
    """Do the others stand still where a group moves? Their interval holds zero, and nothing that is
    half as large as what the group does. A wide interval says that nobody knows."""
    way = np.sign(own.estimate)
    return bool(
        rest.ci[0] <= 0 <= rest.ci[1] and max(way * np.array(rest.ci)) < abs(own.estimate) / 2
    )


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
    rule = next((q for q in two if q.column in e.rule and _begins_at(q, t)), None)
    if rule is not None and len(rule.edges) == 2:
        here = next(o for o in rule.edges if (o.running, o.group) == (t.running, t.group))
        there = next(o for o in rule.edges if o is not here)
        d, (ups, downs) = table[rule.column].values, ([], [])
        for o in (here, there):  # does the rule begin or end there?
            r, inside = table[o.running], table[o.group].values == 1
            ups.append(np.nanmax(np.where(inside & (r.values >= o.at), d, np.nan)))
            downs.append(np.nanmax(np.where(inside & (r.values < o.at), d, np.nan)))
        way = np.sign(f.effect.estimate) * np.prod([1 if u > w else -1 for u, w in zip(ups, downs)])
        return _crossed(table, t, there.running, there.at, table[there.group], way, 1, f, rng)[1]
    g = table[t.group]
    if rule is not None or not isinstance(g, Cut):
        return None
    if g.tried:
        return _of_a_search(table, t, g, f, rng)
    if table[g.of].kind == "time" or not (both := _at_the_limit(table, t, g, f, rng)):
        return None
    return next((c for _, c in both if c.passed), replace(
        min((c for _, c in both), key=lambda c: c.passed is not None), passed=None))


def _at_the_limit(table: ColumnTable, t: Test, g: Cut, f: Finding, rng: np.random.Generator,
                  least: float = 0.0) -> list[tuple[float, Check]]:
    """The change of ``t`` at the limit of its group: among the rows from the cutoff on, and among
    those before it. One of them has the change, and nobody has said which."""
    z = table[g.of]
    x = z.values[np.isfinite(z.values)]
    first = x[meets(_plain(z, x), ">=" if g.sign in (">=", "<") else ">", g.limit) == 1]
    if not first.size:
        return []
    lower = g.sign in ("<=", "<")
    turn = np.sign(f.effect.estimate) * (-1 if lower else 1)
    return [_crossed(table, t, z.key, float(first.min()), half, turn * side, 2, f, rng, least)
            for half, side in zip(halves(table, t), (1, -1))]


def _of_a_search(table: ColumnTable, t: Test, g: Cut, f: Finding,
                 rng: np.random.Generator) -> Check:
    """The other edge of a corner that nobody named. Where the rows of the group end, half of the
    change or more has to be gone at once. If it is not, the change fades out along the other
    column, and the finding says so instead of naming a range for a limit that does not exist. That
    is nothing against the jump itself, so the check stays open then."""
    asked = any(running == t.running for running, _ in g.back)
    both = _at_the_limit(table, t, g, f, rng, 0.5) if asked else []
    if seen := next((c for _, c in both if c.passed), None):
        return seen
    detail = (f"these data do not show whether the change stops abruptly at a value of {g.of} or "
              "fades out")
    if both and all(c.passed is False for _, c in both):
        detail = f"the change {max(both, key=lambda q: q[0])[1].detail}"
        f.sentence = f.sentence.replace(limit_words(table, g, t), "") + (
            f" There is no exact limit of {g.of}: the change fades out along it.")
    return Check("the other edge", None, detail)


def _plain(z: Variable, x: np.ndarray) -> np.ndarray:
    return as_written(replace(z, values=x))


def _crossed(table: ColumnTable, t: Test, running: str, at: float, group: Variable, way: float,
             tried: int, f: Finding, rng: np.random.Generator, least: float = 0.0
             ) -> tuple[float, Check]:
    """The change of ``t`` along another column, among the rows of ``group``, as a share of that of
    ``t``. It has to have the sign ``way`` and be ``least`` or more, and is the clearer one of
    ``tried``."""
    v, r = table[t.target], table[running]
    fit = measure(r.values, np.where(group.values == 1, v.values, np.nan), at, "jump",
                  rng.spawn(1)[0], unit=table.dependent(running, t.target))
    size, interval = _change(v, Effect(fit.estimate, fit.se, fit.ci, fit.left, fit.right))
    place = _where(r, replace(t, running=running, group=group.key, cutoff=at, label=None,
                              cutoff_ci=(at, at), gap=_gap(r.values, at), named=float("nan")))
    told = f"{place} {whom(group, table.rows_are)} it is {size} (95% interval {interval})"
    full = abs(f.effect.estimate)
    share, (lo, hi) = way * fit.estimate / full, sorted(way * q for q in fit.ci)
    turns = lo > 0 and tried * fit.p_value <= 0.05 and share >= least
    known = np.isfinite(fit.estimate) and (turns or hi < full / 2)
    return share, _verdict(
        "the other edge", fit.estimate if known else None, turns,
        f"it turns back at the other limit: {told}",
        f"fades out along {running} instead of stopping at once: {told}" if least else
        f"it does not turn back at the other limit: {told}",
        f"too few {table.rows_are} to see whether the change turns back {place}")


def confirmed(table: ColumnTable, f: Finding, rng: np.random.Generator) -> None:
    """A corner that only the search has seen needs other rows that confirm it. Twenty people under
    four contracts are four cases, however clear the picture is: therefore rows that share a value
    of x are always in the same half. Where x has too few values for that, as school years have,
    those are kept together that share the value of the other column as well."""
    g, r = table[f.test.group], table[f.test.running]
    i = next((i for i, c in enumerate(f.checks) if c.name == HALVES and c.passed is None), None)
    if i is None or not isinstance(g, Cut) or not g.tried:
        return
    mine, c = g.values == 1, f.checks[i]
    x = r.values[mine]
    if (
        np.unique(x[np.isfinite(x)]).size < TO_SPLIT
        and table.dependent(r.key, f.test.target) is None
    ):
        alike = np.unique(np.column_stack([x, table[g.of].values[mine]]), axis=0,
                          return_inverse=True)[1].ravel()
        held = held_out_check(x, f.evidence["values"].values, f.test.kind, rng, unit=alike,
                              at=f.test.cutoff)
        f.evidence.update(held_out=held.cutoffs, held_out_effect=held.effect)
        c = _held_out(held.confirmed, held.n_halves, held.effect)
    f.checks[i] = c if c.passed is not None else replace(c, passed=False, detail=(
        "too few independent cases to find it in one half of the data and confirm it in the other"))
    f.regrade()


def both_sharp(g: Variable, f: Finding) -> None:
    """Say so where the check for steep curves is about both edges of a corner."""
    back = g.back.get((f.test.running, f.test.target)) if isinstance(g, Cut) else None
    if back is None or not back.p_value <= 0.05:  # there is only one edge to speak of
        return
    p = f"(p = {f.test.p_sharp:.2g})"
    for i, c in enumerate(f.checks):
        if c.name == "sharp" and c.passed is not None:
            f.checks[i] = replace(c, detail=(
                f"abrupt: steep but smooth curves cannot describe both this limit and that of "
                f"{g.of} {p}" if c.passed else "steep but smooth curves describe the data almost "
                f"as well, here and at the limit of {g.of} {p}"))


def limit_words(table: ColumnTable, g: Variable, t: Test) -> str:
    """How exactly the limit of the group of ``t`` is known, if a search has found it."""
    if not isinstance(g, Cut) or not g.tried:
        return ""
    z, (lo, hi) = table[g.of], g.range_of(t)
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
