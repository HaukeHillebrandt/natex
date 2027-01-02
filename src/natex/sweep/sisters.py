"""A finding of one table, asked again in the others that have the same columns.

A second table often settles what no check inside one table can: in a newer copy the rise has not
ended, in a larger table there is no step. So every finding that held up is asked again at its
place, as one question that was named in advance, wherever the same columns and the same group
exist. A table that holds the same rows says the same and proves nothing.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, replace

import numpy as np

from natex.sweep.columns import ColumnTable
from natex.sweep.derived import raw
from natex.sweep.designs import ROWS, Job, Test, run_job
from natex.sweep.findings import GRADES, SISTERS, Check, Finding, _told, examine
from natex.sweep.runner import SweepResult
from natex.sweep.spell_events import place

COPY = 0.5  # of the rows of the smaller table: with more in common, a yes is the old one
ASKED = {"rd", "its", "within", "did", "exposure", "density", "arrivals", "waves", "policy", "dose"}


@dataclass(frozen=True)
class Answer:
    table: ColumnTable
    name: str
    rows: int
    same: bool | None  # None: these data cannot tell
    other_way: bool
    interval: str


def shared(a: ColumnTable, b: ColumnTable) -> float:
    """The share of the rows of the smaller table that the other one holds as well."""
    keys = [v.key for v in a.variables if v.key in b]
    if not keys:
        return 0.0

    def rows(table: ColumnTable) -> Counter:
        m = np.column_stack([raw(table[k]) for k in keys]).astype(np.float32) + 0.0
        return Counter(row.tobytes() for row in np.nan_to_num(m, nan=-1e30))

    x, y = rows(a), rows(b)
    if min(len(x) / a.n, len(y) / b.n) < 0.5:  # years and yes or no: many rows are alike
        return float(x == y)
    return sum((x & y).values()) / min(a.n, b.n)


def _job(t: Test, mine: ColumnTable, other: ColumnTable) -> Job | None:
    """The same question for another table; None if it lacks a column, or the group."""
    target = t.target.removeprefix(f"{ROWS}: ")
    needed = [t.running, *([] if target == ROWS else [target]), *([t.group] if t.group else [])]
    known = {k for v in (*other.variables, *other.unit_flags, *other.amounts)
             for k in (v.key, *v.aliases)}
    if t.design not in ASKED or not known.issuperset(needed) or t.unit is not None and (
            t.unit not in other.units):
        return None
    job = Job(t.design, t.running, (t.target,), t.group, t.unit,
              label="the same as in another table", named=True)
    if not np.isfinite(t.cutoff) or t.design in ("waves", "policy", "dose"):
        return job
    here, there = mine[t.running].transform, other[t.running].transform
    if here != there:  # income in logarithms, and in the other table not
        move = {"log10": lambda x: 10.0**x}.get(here, np.log10 if there == "log10" else None)
        if move is None:
            return None
        return replace(
            job, **{k: None if x is None else float(move(x)) for k, x in place(t).items()}
        )
    return replace(job, **place(t))


def _ask(f: Finding, mine: SweepResult, other: SweepResult, rng, replicas: int) -> Answer | None:
    """What the other table says, or None if it has no such columns or too few rows."""
    t = f.test
    job = _job(t, mine.table, other.table)
    if job is None:
        return None
    again = next((a for a in run_job(other.table, job, rng, replicas=replicas)
                  if a.kind == t.kind and a.target == t.target), None)
    if again is None or not np.isfinite(again.p_value):
        return None
    found, size = examine(other.table, again, rng), f.effect.estimate
    e, used = found.effect, found.evidence.get("values")
    seen, along = again.p_value <= again.level, e.estimate * size > 0
    v = other.table[t.target] if t.target in other.table else None
    alike = v is None or v.transform == mine.table[t.target].transform
    # as many rows, and what was found here lies outside of what they allow
    absent = again.rows >= t.rows and not (alike and e.ci[0] <= size <= e.ci[1])
    return Answer(other.table, other.name, again.rows if used is None or used.stands is None else
                  used.count(),
                  True if seen and along else False if seen or absent else None,
                  seen and not along, _told(v, e).interval)


def _check(answers: Sequence[Answer], rows: str) -> Check:
    """The finding holds up if more tables have it than have it not, though they are as large."""
    yes, no = sum(a.same is True for a in answers), sum(a.same is False for a in answers)
    told = [f"the same in {answers[0].name}"] if yes == len(answers) == 1 else [] if len(
        answers) == 1 else [f"the same in {yes or 'none'} of {len(answers)} other tables"]
    for a in [a for a in answers if a.same is not True][:4]:
        what = "the other way round" if a.other_way else "not there" if a.same is False else (
            "not clear")
        told.append(f"{what} in {a.name} ({a.rows:,} {rows}, 95% interval {a.interval})")
    return Check(SISTERS, True if yes > no else False if no else None, "; ".join(told),
                 decisive=no > 0)


def ask_again(
    results: Sequence[SweepResult], rng: np.random.Generator, *, replicas: int = 499
) -> Iterator[tuple[SweepResult, Finding, Check]]:
    """Every strong or moderate finding, asked again in the other tables that have its columns.
    Where it is not there although the table is as large, it is weak. Yields what was asked."""
    held = [[f for f in r.found if f.grade != "weak"] for r in results]
    for r, mine in zip(results, held, strict=True):
        for f in [f for f in mine if f.table is None]:
            answers: list[Answer] = []
            for o in results:
                a = None if o is r else _ask(f, r, o, rng, replicas)
                if a is None:
                    continue
                known = [q.table for q in answers if q.same == a.same]
                if any(shared(k, o.table) > COPY for k in (  # the old rows say the same
                        [r.table, *known] if a.same else known)):
                    continue
                answers.append(a)
            if answers:
                f.add(_check(answers, r.table.rows_are))
                yield r, f, f.checks[-1]
        r.findings.sort(key=lambda f: (not f.test.clear, GRADES.index(f.grade)))
