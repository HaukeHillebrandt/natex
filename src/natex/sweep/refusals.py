"""Why a question got no answer: everything that is missing, and what the table has instead.

A test stops at the first condition that fails and says so in a few words. Somebody who asked
about one place or one group wants to know more. Would two more rows help, or does the date lie
too close to the end of the table anyway? Here all conditions are looked at.
"""

from __future__ import annotations

import shlex
from collections import Counter
from collections.abc import Collection, Sequence
from dataclasses import replace
from difflib import get_close_matches

import numpy as np
import pandas as pd

from natex.sweep.breaks import FEWEST, rows_beside, rows_of_series
from natex.sweep.columns import ColumnTable, Variable, rows_needed
from natex.sweep.cuts import Cut
from natex.sweep.derived import raw
from natex.sweep.designs import (
    AXIS,
    MOST_PERIODS,
    ROWS,
    ROWS_NEEDED,
    TWIN,
    UNITS_NEEDED,
    Job,
    Relations,
    Test,
    _policy,
    count_edges,
    failed_tests,
    part_of,
    switches_at,
)
from natex.sweep.did import DID_BINS, MIN_GROUP, SHARED, group_series, shared_beside
from natex.sweep.dose import KINDS_ONLY, only_kinds, unit_of
from natex.sweep.exposure import amounts, missing, no_amount, tied
from natex.sweep.feasts import FEASTS
from natex.sweep.feasts import FEWEST as FEWEST_FEASTS
from natex.sweep.findings import (
    _is_time,
    _later,
    name_of,
    policy_words,
    settings,
    step_name,
    who,
)
from natex.sweep.per_unit import turning
from natex.sweep.since import FEWEST_PERIODS
from natex.sweep.spells import SPELL, during
from natex.sweep.subset import FEWEST_PERIODS as PERIODS_OF_A_UNIT
from natex.sweep.subset import FEWEST_UNITS
from natex.sweep.trial import ARM
from natex.words import all_of, any_of, one_of, value_text

# how the notes begin that whoever asked has to read
NO_ANSWER, INSTEAD, NOTHING = "no answer", "asked as", "nothing to test"
NOT_CLEAR = "nothing clear"  # the answer to a question about a place that somebody named
CAME_BACK = "maybe only back to normal"  # a gain of those who started low, perhaps by chance
AS_WELL = "a curve without a break describes"
LISTED = 6  # so many columns are named
READ_AS = "read as"  # a value that only its column explains, such as 05/10/2016
COUNTS = ("density", "arrivals")
_VALUES = f"with at least {AXIS} distinct values"
NEEDS = {
    "rd": f"a measured variable {_VALUES}", "density": f"a measured variable {_VALUES}",
    "within": f"a measured variable {_VALUES} and groups of at least {ROWS_NEEDED['within']} rows",
    "corner": f"an outcome, a measured variable {_VALUES} and another one with at least "
              f"{ROWS_NEEDED['within']} rows on both sides of some value",
    "its": f"a date {_VALUES}", "arrivals": f"a date {_VALUES}",
    "did": f"a date {_VALUES}, or 3 if the same units come back, and a column of groups",
    "subset": f"a date {_VALUES} and a column with at least {FEWEST_UNITS} units that have "
              f"enough rows each ({rows_needed(0)}, or {PERIODS_OF_A_UNIT} periods of a panel)",
    "exposure": f"a date {_VALUES} and an amount: a measured column that says how much of "
                "something a row or a unit has",
    "policy": "a date and a yes/no column that switches on for some units and not for others",
    "dose": "a date and a number that units change in steps, some of them while others do not",
    "waves": "two periods, as rows or as two columns, and a yes/no column that says who is in the "
             "group",
    "trial": "a column that somebody set, named with --assigned",
    "feast": f"a date that knows the day, over {FEWEST_FEASTS} years or more",
}


def unusable(table: ColumnTable, df: pd.DataFrame | None, name: str) -> str:
    """Why a column that somebody named cannot be used."""
    why = table.skipped.get(name, "natex cannot tell what it holds")
    if df is None:
        return why
    columns = {str(c): c for c in df.columns}
    column, _, level = name.partition(" = ")
    if name not in columns and column in columns:
        values = df[columns[column]].dropna().astype(str).str.strip()
        n, rows = int((values == level).sum()), table.rows_are
        rest, least = values.size - n, rows_needed(len(df))
        if n == 0:
            return "no row has this value" + _or_rather(level, values.unique(), f"{column} = ")
        few, what = (n, "this") if n < least else (rest, "another")
        return table.skipped.get(column, why) if few >= least else (
            f"only {few} {f'{rows} have' if few > 1 else f'{one_of(rows)} has'} {what} value "
            f"(need {least})")
    if name not in columns:
        return "the table has none" + _or_rather(name, columns)
    values = df[columns[name]]
    known = values.dropna()
    if known.empty:
        return "it is empty"
    if known.astype(str).nunique() == 1:
        only = known.iloc[0]
        only = value_text(float(only)) if isinstance(only, (int, float, np.number)) else only
        return f"it is {only} in all {known.size:,} {table.rows_are}" + (
            " that have a value" if known.size < values.size else "")
    return "it is different in every row, like a name" if why == "row identifier" else why


def _or_rather(name: str, others, before: str = "") -> str:
    near = get_close_matches(name, list(others), 2, 0.6)
    return f"; did you mean {' or '.join(repr(before + n) for n in near)}?" if near else ""


def explained(table: ColumnTable, t: Test) -> Test:
    """A question without an answer, with the reason in full."""
    if t.reason is None or t.reason.startswith("computation failed"):
        return t
    if t.reason == "constant outcome":
        return replace(t, reason=f"{t.target} has the same value in all {t.n:,} {table.rows_are}")
    look = {"rd": _curve, "its": _curve, "within": _part, "did": _group, "density": _counted,
            "arrivals": _counted, "policy": _units, "dose": _movers, "waves": _cells,
            "trial": _arms, "exposure": _amount}.get(t.design)
    if look is None:
        return t
    counted = part_of(table, t) if t.target in table else table
    why = "; ".join(look(counted, t))
    if why and t.target in table and counted[t.target].stands is not None:
        why += f" ({table.rows_are} of one day that are much alike count as one event)"
    return replace(t, reason=why or t.reason)


def no_answers(
    table: ColumnTable, tests: Sequence[Test], targets: Sequence[str] | None = None,
    groups: Sequence[str] | None = None, designs: Sequence[str] | None = None,
) -> list[str]:
    """One line per question that got no answer at all. What nobody named (a column, a group, a
    design) is no question of its own: something could be said about the place."""
    asked: dict[tuple, list[Test]] = {}
    for t in tests:
        counted = t.design in COUNTS  # no outcome was named for these, and the group is in it
        key = (None if designs is None else t.design, t.running, t.label,
               None if (groups if counted else targets) is None else t.target,
               None if groups is None or counted else t.group)
        asked.setdefault(key, []).append(t)
    out = []
    for (design, _, _, target, group), some in asked.items():
        if any(np.isfinite(t.p_value) for t in some):
            continue
        ways = {d: Counter(t.reason for t in some if t.design == d).most_common(1)[0][0]
                for d in dict.fromkeys(t.design for t in some)}
        why = next(iter(ways.values())) if len(ways) == 1 else "; ".join(
            f"{w} ({d})" for d, w in ways.items())
        target = ROWS if target is None and design in COUNTS else target
        out.append(f"{NO_ANSWER}{_question(table, some[0], target, group)}: {why}")
    return out


def nothing_clear(table: ColumnTable, tests: Sequence[Test], told: Collection[tuple] = (),
                  targets: Sequence[str] | None = None) -> list[str]:
    """One line per place that somebody named and where nothing is clear. Silence could also mean
    that nobody has looked.

    Where something else is ``told`` about the place (axis, label), this is only said of columns
    that were named as well. How large an effect could still be is an answer of its own (``--fdr
    1``)."""
    asked: dict[tuple, dict[tuple, list[Test]]] = {}
    for t in tests:
        if np.isfinite(t.p_value):
            asked.setdefault((t.running, t.label, t.kind == SPELL), {}).setdefault(
                (t.target, t.group), []).append(t)
    out = []
    for (running, label, _), questions in asked.items():
        quiet = sorted(((min(some, key=lambda t: t.p_value), *q) for q, some in questions.items()
                        if not any(t.clear for t in some)), key=lambda q: q[0].p_value)
        if not quiet or targets is None and (
                len(quiet) < len(questions) or (running, label) in told):
            continue
        t, *q = quiet[0]
        if len(quiet) == 1:
            out.append(f"{NOT_CLEAR}{_question(table, t, *q)}: " + (
                f"p = {t.p_value:.2g}" if t.p_value < 1 else f"{AS_WELL} it as well"))
            continue
        # no p-value is worked out where the break is not worth its parameter
        parts = [
            [
                f"{_outcome(table, k)}{_whose(table, g)}"
                + (f" (p = {o.p_value:.2g})" if some else "")
                for o, k, g in quiet
                if (o.p_value < 1) == some
            ]
            for some in (True, False)
        ]
        out.append(f"{NOT_CLEAR}{_question(table, t, None, None)}: " + "; ".join(
            f"{before}{all_of(names, LISTED)}{after}" for names, before, after in zip(
                parts, ("", f"{AS_WELL} "), ("", " as well")) if names))
    return out


def _only_steps(table: ColumnTable, rel: Relations | None) -> str | None:
    """A number that is taken for a law along a date, if that is why nothing can be asked."""
    for r in table.of_kind("time") if rel is not None else ():
        for v in table.of_kind("numeric"):
            if rel.in_steps(r, v):
                n = len(rel.rules[r.key, v.key])
                return (f"{v.key} changes at {n} {'date' if n == 1 else 'dates'} only, as "
                        f"something does that somebody sets: if it is an outcome, {_ask_for(v)}")
    return None


def _ask_for(v: Variable) -> str:
    return f"ask with --outcome {shlex.quote(v.key)}"


def nothing_to_test(table: ColumnTable, designs: Sequence[str] | None,
                    named: Sequence[str] = (), rel: Relations | None = None) -> str:
    """Why a search has no question at all. ``named``: what is said about the groups that were
    named. Then it is their fault and that of no other column."""
    if not named and (why := _only_steps(table, rel)) is not None:
        return f"{NOTHING}: {why}"
    unused = [f"{c} was not used: {why}" for c, why in table.skipped.items()
              if "ignored" not in why][:3]
    if not designs:
        return "; ".join((f"{NOTHING}: a sweep needs a date or a measured variable with at least "
                          f"{AXIS} distinct values, and a second column", *_few_dates(table),
                          *unused))
    if named:
        said = [n.removeprefix(f"{NO_ANSWER} for ") for n in named]
        return f"{NOTHING} with {any_of(list(designs))}: " + "; ".join(  # its name once is enough
            why if who in why.partition(";")[0] else n
            for n in said for who, _, why in [n.partition(": ")])
    needs = [f"{'it' if len(designs) == 1 else d} needs {NEEDS[d]}" if d in NEEDS else
             no_design(d) for d in designs]
    other = [f" For a jump along {v.key} ask for {TWIN[d]}" for d in designs if d in TWIN
             for v in table.of_kind("time" if d in ("rd", "density", "within") else "numeric")
             if np.unique(v.values[np.isfinite(v.values)]).size >= AXIS]
    other = other[:1]
    if "policy" in designs and table.of_kind("time"):
        other += [f" {v.key}: {why}" for v in table.of_kind("binary")
                  if (why := no_rule(table, v)) is not None][:3]
    if "dose" in designs and table.series is None and table.of_kind("time"):
        other += [
            f" {v.key}: {no_steps(table, v, named=False)}" for v in table.of_kind("numeric")[:3]
        ]
    other += [f" {u}" for u in unused]
    return f"{NOTHING} with {any_of(list(designs))}: {'; '.join(needs)}" + (
        f".{'.'.join(other)}" if other else "")


def no_design(name: str) -> str:
    return f"natex has no design {name!r}, only {', '.join(NEEDS)}"


def unanswered(table: ColumnTable, tests: Sequence[Test], designs: Sequence[str] | None) -> str:
    """Why none of the questions of a search got an answer: what most of them lacked."""
    some = [t for t in tests if t.design not in COUNTS and t.target != ROWS] or tests
    if not some:
        return nothing_to_test(table, designs)
    common = Counter((t.design, t.reason) for t in some).most_common(1)[0][0]
    first = next(t for t in some if (t.design, t.reason) == common)
    return f"{NOTHING}: {'; '.join((*_few_dates(table), explained(table, first).reason))}"


def _few_dates(table: ColumnTable) -> list[str]:
    """That a date has too few values to search along it."""
    sizes = {v.key: np.unique(v.values[np.isfinite(v.values)]).size for v in table.of_kind("time")}
    return [f"{k} has only {n} different dates (need "
            f"{AXIS})" for k, n in sizes.items() if n < AXIS][:1]


def no_rule(table: ColumnTable, v: Variable, named: bool = False) -> str | None:
    """Why a yes/no column that changes within units is not asked about as a policy; None if it
    stays as it is in every unit, or if it is one. ``named``: somebody says that it is."""
    times = table.of_kind("time")
    if table.series is not None or not times or not table.grouping():
        return None
    unit = table.panel.unit if table.panel is not None else table.grouping()[0]
    t = next(
        (t for t in times if table.panel is not None and t.source == table.panel.time), times[0]
    )
    ok = (table.units[unit] >= 0) & np.isfinite(t.values) & np.isfinite(v.values)
    d = pd.DataFrame({"u": table.units[unit], "t": t.values, "y": v.values})[ok]
    if d.groupby("u")["y"].nunique().max() != 2 or _policy(table, t, v, named) is not None:
        return None
    cell = d.groupby(["u", "t"])["y"].mean()
    if ((cell > 0) & (cell < 1)).mean() > 0.02:
        return (f"in one {unit} and one {t.key} some {table.rows_are} have it and others do not, "
                f"so it is no rule for a {unit}")
    if (k := d["t"].nunique()) > MOST_PERIODS:
        return (f"it changes within a {unit}, and that is only looked at for up to {MOST_PERIODS} "
                f"different dates, not for {k:,}: weeks or months instead of days would do")
    if ok.sum() < 40:
        return f"only {ok.sum()} {table.rows_are} say when and where it applied (need 40)"
    path = cell.unstack("t").ffill(axis=1).bfill(axis=1)
    moved = path[path.nunique(axis=1) == 2]
    if named or _policy(table, t, v, named=True) is None:
        return (f"it changes at the same dates in every {unit}, so nobody is left to compare with"
                if len(moved) == len(path) else f"it changes at the same dates in every {unit} but "
                f"{len(path) - len(moved)}, and that is too few to compare with")
    turns = (moved.diff(axis=1).fillna(0) != 0).sum(axis=1)
    often = int((turns > 1).sum())
    where = f"in one {unit} only" if len(moved) == 1 else (
        f"at different dates in {len(moved)} units ({unit})"
        + (f", and changes more than once in {often} of them" if often else ""))
    return (f"it comes and goes {where}; if it is a rule or a treatment, name it with "
            f"--group {shlex.quote(v.key)}")


def no_steps(table: ColumnTable, v: Variable, named: bool = True) -> str:
    """Why a number is no treatment that units change in steps. ``named``: somebody says it is."""
    times = table.of_kind("time")
    if table.series is not None or not times:
        return "that takes a date and several units"
    why = [unit_of(table, t.values, raw(v), named=named)[1] for t in times]
    return next((w for w in why if w is not None), KINDS_ONLY if only_kinds(v.key, raw(v)) else
                "it is set aside")


def fitted(table: ColumnTable, jobs: Sequence[Job], designs: Sequence[str] | None) -> list[str]:
    """One line per design that did not fit the axis and was replaced by the one that does."""
    return list(dict.fromkeys(
        f"{INSTEAD} {j.design} instead of {TWIN[j.design]}: {j.running} is "
        f"{'a time' if table[j.running].kind == 'time' else 'no time'}"
        for j in jobs if designs is not None and j.design not in designs))


def not_asked(
    table: ColumnTable, rel: Relations, jobs: Sequence[Job],
    known: Sequence[tuple[str, float | tuple[float, float], str | None]],
    designs: Sequence[str] | None,
    targets: Sequence[str] | None, groups: Sequence[str] | None,
) -> list[str]:
    """One line per question about a named place for which no test exists, with the reason."""
    out = []
    for key, place, label in known:
        r, (c, end) = table[key], place if isinstance(place, tuple) else (place, None)
        mine = [j for j in jobs if (j.running, j.at, j.end, j.label) == (r.key, c, end, label)]
        # all rows have it from there on: what all of them do is the answer
        told = {g for g in groups or () if switches_at(table, rel, r.key, c, g) and any(
            j.group is None and not j.groups and {*j.targets} - {g} for j in mine)}
        for d in designs or [None]:
            some = [j for j in mine if d is None or j.design in (d, TWIN.get(d))]
            alone = d in ("rd", "its", "density")  # these know no groups
            for g in [None] if alone or not groups else [g for g in groups if g not in told]:
                for k in [ROWS if g is None else f"{ROWS}: {g}"] if d in COUNTS else (
                        targets or [None]):
                    if any((k is None or k in j.targets) and (
                            g in (None, j.group, *j.groups) or d in COUNTS) for j in some):
                        continue
                    v = table[k] if k in table else None
                    t = failed_tests(Job(d or "did", r.key, (k or ROWS,), g, at=c, end=end,
                                         label=label, named=True), "")[0]
                    why = _no_way(table, rel, r, v, None if g is None else table[g], d)
                    asked = _question(table, t, k, None if d in COUNTS else g)
                    out.append(f"{NO_ANSWER}{asked}: {why}")
    return list(dict.fromkeys(out))


def _other_design(table: ColumnTable, g: Variable, d: str | None) -> str | None:
    """Why ``d`` asks nothing about a column that somebody named, and which design does."""
    if table.series is not None or d not in ("policy", "dose") or not table.grouping():
        return None
    if not table.of_kind("time"):
        return "the table has no date"
    unit = table.panel.unit if table.panel is not None else table.grouping()[0]
    if g.kind != "binary":
        amount = any(g.source == a.source for a in table.amounts)
        return no_steps(table, g) if d == "dose" else f"{g.key} is an amount; ask for dose" if (
            amount) else f"{g.key} is no yes/no column"
    if d == "policy":  # had it changed, there would be a question or another reason
        return f"no {unit} changes from one side of {g.key} to the other; ask for did"
    stays = table.panel is not None and table.fixed(g)
    return f"{g.key} is a yes/no column; ask for {'did' if stays else 'policy'}"


def unasked_groups(
    table: ColumnTable, rel: Relations, jobs: Sequence[Job], groups: Sequence[str] | None,
    designs: Sequence[str] | None,
) -> list[str]:
    """One line per group, policy or amount that somebody named and no question is about. All
    values of a column count as one."""
    asked = {k.removeprefix(f"{ROWS}: ") for j in jobs for k in (
        j.group, *j.groups, *(t for t in j.targets if t not in table)) if k is not None}
    asked |= {v.source for v in (*table.combined, *table.variables) if v.key in asked}
    axes = [v for v in table.of_kind("time", "numeric")
            if np.unique(v.values[np.isfinite(v.values)]).size >= 3]
    axes.sort(key=lambda v: (v.kind != "time", table.panel is None or v.source != table.panel.time))
    out = []
    for g in (table[k] for k in groups or ()):
        if {g.key, g.source} & asked:
            if "policy" in (designs or ()) and g.kind == "binary" and not any(
                    j.design == "policy" and j.group == g.key for j in jobs) and (
                    w := no_rule(table, g, named=True)):
                out.append(f"{NO_ANSWER} for {g.key}: {w} (policy)")
            continue
        asked.add(g.source)
        many = g.level is not None and g.key == f"{g.source} = {g.level}" and len(
            {k for k in groups if table[k].source == g.source}) > 1
        why = [w for d in designs or [None] if (w := (
            no_rule(table, g, named=True) if g.kind == "binary" and d in (None, "policy") else None)
            or _other_design(table, g, d) or (_no_way(table, rel, axes[0], None, g, d or (
                None if g.kind == "binary" else "exposure")) if axes else None)) is not None]
        out.append(f"{NO_ANSWER} for {g.source if many else g.key}: " + (
            "; ".join(dict.fromkeys(why)) or "the table has no date and no measured variable"))
    return out


def left_out(table: ColumnTable, rel: Relations, jobs: Sequence[Job]) -> list[str]:
    """The columns that an open search asks nothing about, with the reason. Without this line
    somebody would think that nothing was found in them."""
    seen = {k.removeprefix(f"{ROWS}: ") for j in jobs
            for k in (j.running, *j.targets, j.group, j.unit, *j.groups) if k is not None}
    seen = {k for name in seen for k in name.split(" × ")}  # firm × city is about both
    if table.panel is not None:
        seen |= {table.panel.unit, table.panel.time}
    seen |= {*table.cells, *table.arms}
    used = {v.source for v in table.variables if seen & {v.key, v.source, *v.aliases}}
    axes = [table[k] for k in dict.fromkeys(j.running for j in jobs)]
    out = []
    for v in table.variables if axes else []:
        if v.source in used or v.source in seen or v.source in table.skipped:
            continue
        used.add(v.source)
        r = next((a for a in axes if rel.linked(a.key, v.key)), None)
        few = np.unique(v.values[np.isfinite(v.values)]).size
        rule = no_rule(table, v) if v.kind == "binary" and not v.outcome else None
        why = rule if rule is not None else _no_way(table, rel, r, v, None, None) if (
            r is not None) else (
            f"it has only {few} different dates, and a search along it needs {AXIS}"
            if v.kind == "time" and few < AXIS else
            f"it says which {table.rows_are} belong together" if not v.outcome else
            _no_way(table, rel, axes[0], v, None, None))
        out.append(f"{v.source} was not examined: {why}")
    return out


def _no_way(table: ColumnTable, rel: Relations, r: Variable, v: Variable | None,
            g: Variable | None, d: str | None) -> str:
    """Why there is no test for ``v`` along ``r``, for all rows or for a group."""
    unit = None if table.panel is None else table.panel.unit
    if d is not None and d not in NEEDS:
        return f"natex has no design {d!r}"
    if d == "policy":
        return "policy reads its dates from the column that switches, so ask without a date"
    if d == "dose":
        return "dose reads its dates from the amount that units change, so ask without a date"
    if d in ("waves", "trial"):
        return f"{d} compares two settings and knows no place, so ask without one"
    if d == "feast":
        return "the moon sets the dates of the feasts, so ask without one"
    if d in COUNTS and (table.series is not None or table.cells):
        what = "step of one series" if table.series is not None else "cell of a cross table"
        return f"every row is one {what}, so there is nothing to count"
    amount = d == "exposure" or g is not None and g.kind != "binary"
    if amount:
        if d in ("did", "within"):
            return f"{g.key} is an amount and splits nothing into two groups; ask for exposure"
        if (why := no_amount(table, rel, r, g)) is not None:
            return why
    elif d in ("did", "within") or g is not None:
        if table.series is not None:
            return "groups are compared, and every row is one step of one series"
        if isinstance(g, Cut) and g.source == r.source:
            return f"{g.of} is the axis itself, so these are its rows on one side and no group"
        if g is not None and r.kind != "time" and (few := _few(
                int((g.values == 1).sum()), f"{table.rows_are} with {g.key}", "",
                ROWS_NEEDED["within"])):
            return few[0]
        if isinstance(g, Cut) and unit and r.kind != "time" and table.fixed(g) and (few := _few(
                np.unique(table.units[unit][(g.values == 1) & (table.units[unit] >= 0)]).size,
                f"units ({unit}) with {g.key}", "", UNITS_NEEDED)):
            return few[0]
    if v is not None:
        if v.source == r.source:
            return "it is the axis itself"
        if rel.linked(v.key, r.key):
            return _another_name(r, v)
        if (r.key, v.key) in rel.rules:
            cuts = rel.rules[r.key, v.key]
            more = [f"{len(cuts) - 5} more places"] if len(cuts) > 6 else []
            places = [r.show(c) for c in (cuts[:5] if more else cuts)] + more
            return (f"it follows a rule along {r.key} and {turning(table, r.key, v.key, cuts)} at "
                    f"{' and '.join(places)}, so it is no outcome"
                    + (f" (if it is one, {_ask_for(v)})" if rel.in_steps(r, v) else ""))
        if table.still(v):
            return f"it never changes for any {unit}"
        if v.kind == "binary" and r.kind == "time" and _policy(table, r, v) is not None:
            return (f"some units{f' ({unit})' if unit else ''} take it up over time and others do "
                    "not, so it is a policy and no outcome")
    if amount and v is not None and g is not None:
        kept = amounts(table, rel, r, [g])[0]
        return kept and tied(table, rel, r.key, kept[0], v) or "it cannot depend on this amount"
    if g is not None and not amount:
        if g.source == r.source or (r.key, g.key) in rel.rules:
            return f"{g.key} switches along {r.key} for all rows, so it is a period and no group"
        if g.law or not table.fixed(g):
            turns = _policy(table, r, g, named=True) is not None
            return (f"{unit or 'a unit'} changes from one side of {g.key} to the other, so it is "
                    f"no fixed group{'; ask for policy' if turns else ''}")
        if v is not None and (v.source == g.source or rel.linked(v.key, g.key)):
            return "the group says the same as the outcome"
        if v is not None and v.kind == "binary" and g.source == unit:
            return f"one {unit} is either yes or no in a period, and that is no share that can jump"
        if d == "arrivals" and unit:
            return f"every {unit} has one row per period, so there is nothing to count"
    if d in ("did", "within"):
        size = "" if r.kind == "time" else f" of {ROWS_NEEDED['within']} {table.rows_are} or more"
        return f"no column splits the table into two fixed groups{size} that can be compared"
    steps = _only_steps(table, rel)
    return f"no column can be an outcome along {r.key}" + ("" if steps is None else f": {steps}")


def _another_name(r: Variable, v: Variable) -> str:
    """Why a column that is linked to the axis is no outcome along it."""
    ok = np.isfinite(r.values) & np.isfinite(v.values)
    order = np.lexsort((v.values[ok], r.values[ok]))
    step = np.diff(v.values[ok][order])
    if (step >= 0).all() or (step <= 0).all():
        way = "rises" if step.sum() > 0 else "falls"
        if (step != 0).all():
            return f"it {way} from every row to the next, like another name for {r.key}"
        never = "falls" if way == "rises" else "rises"
        return f"it never {never} along {r.key}, so it may be {r.key} in other words"
    return f"it says no more than {r.key} does"


def _question(table: ColumnTable, t: Test, target: str | None, group: str | None) -> str:
    """" for births at year = 1974 (a law)"."""
    r = table[t.running]
    what = "" if target is None else f" for {_outcome(table, target)}"
    mine = _whose(table, group)
    if np.isfinite(t.named):
        label = f" ({t.label})" if t.label and not t.label.startswith(f"{r.key} = ") else ""
        if t.kind == SPELL:
            return f"{what}{mine} {during(r, t.named, t.end, whole=True)}{label}"
        return f"{what}{mine} at {r.key} = {r.place(t.named)}{label}"
    if t.design == "policy":
        return f"{what} once {' '.join(policy_words(table[t.group]))}"
    if t.design == "dose":
        return f"{what} when {table[t.group].key} changes"
    if t.design == "trial":
        return f"{what} from {t.running}"
    if t.design == "waves":
        return f"{what}{mine} {_later(r, _is_time(table, r))}"
    if t.design == "feast":
        return f"{what}{mine} {next(f.when for f in FEASTS if f.name == t.label)}"
    return f"{what}{mine} along {r.key}"


def _whose(table: ColumnTable, group: str | None) -> str:
    """" for region = North", or " by region" for all regions."""
    return "" if group is None else f" for {who(table[group])}" if table[group].kind == "binary" \
        else f" by {group}"


def _outcome(table: ColumnTable, target: str) -> str:
    """A column, or the number of rows, perhaps of those in a group."""
    if target in table:
        return name_of(table[target], table.rows_are)
    group = target.removeprefix(f"{ROWS}: ")
    return f"the number of {table.rows_are}" + ("" if group == target else f" with {group}")


def _few(n: int, what: str, more: str, need: int) -> list[str]:
    """[what is missing], or an empty list if there is enough of it. ``what`` is a plural, perhaps
    with a part: "rows with town = Ash"."""
    if n >= need:
        return []
    things, joint, part = what.partition(" with ")
    many = f"only {n:,} {one_of(things) if n == 1 else things}" if n else f"no {things}"
    return [f"{many}{joint}{part}{' ' if more else ''}{more} (need {need})"]


def _sides(r: Variable, at: float) -> tuple[str, str]:
    if r.kind == "time":
        return f"before {r.place(at)}", f"from {r.place(at)} on"
    return f"below {r.key} = {r.place(at)}", f"from {r.key} = {r.place(at)} on"


def _beside(
    r: Variable, t: Test, places: np.ndarray, n: np.ndarray, rows: str, periods: str, *,
    least: int | tuple[int, int],
) -> list[str]:
    """What is missing on either side of a named place: rows (``n`` at each of the ``places``), or
    different places, of which there must be four. ``least``: of the rows, or before and after. A
    stretch of time needs them before and after it, and something in it."""
    at, end = t.named, t.end if t.kind == SPELL else t.named
    out, around = [], (_sides(r, at)[0], _sides(r, end)[1])
    if t.kind == SPELL and np.isfinite(at) and not ((places >= at) & (places < end)).any():
        out.append(f"no {rows} {during(r, at, end, whole=True)}")
    least = (least, least) if isinstance(least, int) else least
    for side, where, need in zip((places < at, places >= end), around, least) if np.isfinite(
            at) else ():
        few = _few(int(n[side].sum()), rows, where, need)
        out += few
        if not few or n[side].sum() > side.sum():
            out += _few(int(side.sum()), periods, where, 4)
    return out


def _curve(table: ColumnTable, t: Test) -> list[str]:
    """One outcome along a measured variable or along time."""
    r = table[t.running]
    alone = r.kind == "time" or r.key == table.series
    unit = None if alone else table.dependent(r.key, t.target)
    ok = np.isfinite(r.values) & np.isfinite(table.along(r.key, t.target).values)
    x = r.values[ok if unit is None else ok & (unit >= 0)]
    serial = table.serial(r.key)
    return [*_few(x.size, f"complete {table.rows_are}", "", rows_of_series(x, serial) if alone else
                  ROWS_NEEDED.get(t.design, 20)),
            *_few(np.unique(x).size, f"different values of {r.key}", "", FEWEST),
            *_beside(r, t, *(seen := np.unique(x, return_counts=True)), table.rows_are,
                     f"values of {r.key}", least=rows_beside(seen[1], serial))]


def _part(table: ColumnTable, t: Test) -> list[str]:
    """One outcome along a measured variable, among the rows of one group."""
    part = replace(table.within(t.group), rows_are=f"{table.rows_are} with {t.group}")
    return _curve(part, t) if t.running in part else [
        f"{t.running} has the same value in all {part.n:,} {part.rows_are}"]


def _group(table: ColumnTable, t: Test) -> list[str]:
    """A group against all others: both need rows in the same periods."""
    r, g, rows = table[t.running], table[t.group], table.rows_are
    y = table.along(r.key, t.target, t.group).values
    ok = np.isfinite(r.values) & np.isfinite(y) & np.isfinite(g.values)
    x, on = r.values[ok], g.values[ok] == 1
    periods, at = np.unique(x, return_inverse=True)
    panel = table.periods(r.key)
    # several dates are one period then, with three rows each
    crowded = periods.size > DID_BINS and not panel
    out = []
    if panel and periods.size < SHARED:  # so few periods can only be judged by the units
        ids = table.units[table.panel.unit][ok]
        for side, more in ((on, f"with {g.key}"), (~on, f"without {g.key}")):
            out += _few(np.unique(ids[side]).size, "units", more, 2)
        return out + _few(periods.size, "periods", "", FEWEST_PERIODS)
    for n, what, more in ((on.sum(), rows, f"with {g.key}"), ((~on).sum(), f"other {rows}", "")):
        out += _few(int(n), what, more, 30 if crowded else SHARED if panel else MIN_GROUP)
    own, rest = (np.bincount(at[side], minlength=periods.size) for side in (on, ~on))
    small = np.minimum(own, rest)
    whose = f"{rows} with {g.key}" if (own <= rest).all() else f"other {rows}" if (
        rest <= own).all() else f"{rows} of the smaller side"
    series = group_series(x, y[ok], g.values[ok], split=None if not np.isfinite(t.named) else (
        t.named, t.end) if t.kind == SPELL else t.named, panel=panel)
    if series is not None:
        periods, small = series.start, np.minimum(series.n_treated, series.n_control)
    elif crowded:
        small = own if own.sum() <= rest.sum() else rest
    periods, small = periods[small > 0], small[small > 0]
    if series is None and not crowded:
        out += _few(periods.size, "periods", f"with {rows} of both sides", SHARED)
    return out + _beside(r, t, periods, small, whose, "periods", least=shared_beside(
        small, panel))


def _amount(table: ColumnTable, t: Test) -> list[str]:
    """An amount that every row or every unit has: enough of them, in enough periods."""
    few, periods, small = missing(table, t.running, t.target, t.group, t.unit, t.named)
    out = [line for n, what, more, need in few for line in _few(n, what, more, need)]
    return out + _beside(table[t.running], t, periods, small, table.rows_are, "periods",
                         least=int(np.clip(0.08 * small.sum(), 6, 25)))


def _counted(table: ColumnTable, t: Test) -> list[str]:
    """Rows per period or per step along a measured variable."""
    r, rows, known = table[t.running], table.rows_are, np.isfinite(table[t.running].values)
    x = r.values[known]
    out = [*_few(x.size, rows, "", 50), *_few(np.unique(x).size, f"different values of {r.key}", "",
                                              15)]
    if t.target != ROWS:
        g = t.target.removeprefix(f"{ROWS}: ")
        out += _few(int((table[g].values[known] == 1).sum()), rows, f"with {g}", 50)
    if out or t.kind == "pile" or not np.isfinite(t.named):
        return out
    end = t.end if t.kind == SPELL else None
    edges = count_edges(x, r.kind == "time", t.named, end)
    near = 0.01 * (edges[1] - edges[0])
    before, after = edges[:-1] < t.named - near, edges[:-1] >= (end or t.named) - near
    for n, where in zip((before.sum(), after.sum()), (_sides(r, t.named)[0],
                                                      _sides(r, end or t.named)[1])):
        if n < 5:
            out.append(
                f"{rows} are counted per {step_name(float(edges[1] - edges[0]), r)}, and "
                f"{f'only {n}' if n else 'none'} of these steps {'lies' if n == 1 else 'lie'}"
                f" {where} (need 5)"
            )
    return out


def _units(table: ColumnTable, t: Test) -> list[str]:
    """Units that take up a policy, and others that could have done so."""
    ids, policy = table.units[t.unit], table[t.group]
    ok = (ids >= 0) & np.all([np.isfinite(table[k].values) for k in (t.running, t.group, t.target)],
                             axis=0)
    seen, with_it = np.unique(ids[ok]).size, np.unique(ids[ok & (policy.values == 1)]).size
    out = _few(seen, "units", f"({t.unit})", 5)
    if with_it == 1 and not out:
        what, turns = policy_words(policy)
        out = _few(seen - 1, "other units", f"({t.unit}) could have had "
                   f"{'it' if turns in ('rises', 'falls') else what} instead", 9)
    return out


def _movers(table: ColumnTable, t: Test) -> list[str]:
    """Units that change an amount, and others that keep theirs."""
    ids = table.units[t.unit]
    ok = (ids >= 0) & np.all([np.isfinite(table[k].values) for k in (t.running, t.group, t.target)],
                             axis=0)
    return _few(np.unique(ids[ok]).size, "units", f"({t.unit})", 5)


def _cells(table: ColumnTable, t: Test) -> list[str]:
    """Two groups in two periods, or in two settings."""
    late, g, rows = table[t.running], table[t.group], table.rows_are
    ok = np.all([np.isfinite(v.values) for v in (late, g, table[t.target])], axis=0)
    ok &= True if table.pairs is None else table.pairs >= 0
    out, timed = [], _is_time(table, late)
    first = "before" if timed else f"where {settings(late)[0]}"
    for a, when in enumerate((first, _later(late, timed))):
        for on, what, more in ((1, rows, f"with {g.key} "), (0, f"other {rows}", "")):
            n = int((ok & (late.values == a) & (g.values == on)).sum())
            out += _few(n, what, f"{more}{when}", 8)
    return out


def _arms(table: ColumnTable, t: Test) -> list[str]:
    """The two settings of an assigned column; whole groups count once if they share a setting."""
    arms = table.arms[t.running]
    ok = np.isfinite(table[t.target].values) & np.isfinite(arms.on.values)
    what, least = table.rows_are, ARM
    if arms.whole:
        what, least = f"units ({arms.whole})", 2
    out = []
    for a, named in enumerate(settings(arms.on, arms.other)):
        here = ok & (arms.on.values == a)
        n = np.unique(arms.wholes[here]).size if arms.whole else int(here.sum())
        out += _few(n, what, f"with {named}", least)
    return out


__all__ = ["INSTEAD", "NEEDS", "NOTHING", "NOT_CLEAR", "NO_ANSWER", "READ_AS", "explained",
           "fitted", "no_answers", "no_design", "no_rule", "no_steps", "not_asked", "nothing_clear",
           "nothing_to_test",
           "unanswered", "unasked_groups", "unusable"]
