"""Run the whole sweep: every design, every column, one table.

1. *Rules.* A column that switches exactly at a value of another one (a grant
   from score 70 on) is a treatment assigned by a cutoff. No outcome was needed
   to find that point, so everything else is tested there without a search penalty.
2. *Search.* Every planned test at unknown positions, each p-value already
   adjusted for having tried all of them; Benjamini-Hochberg over all tests.
3. *Group.* Breaks at the same place of the same running variable are one event.
4. *Follow up.* The cutoff of an event was found from one column. All other
   columns are now tested at exactly that point — their values played no part in
   choosing it — again with a false-discovery-rate correction.
5. *Check.* Effect size, robustness checks, grade, words.

Cutoffs known in advance (``at=``) form their own family, like those of the rules.
"""

from __future__ import annotations

import contextlib
import json
import os
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np
import pandas as pd

from natex.jsonutil import jsonable
from natex.sweep.columns import ColumnTable, build_table, dates_to_decimal_years
from natex.sweep.designs import (
    Job,
    Relations,
    Test,
    benjamini_hochberg,
    failed_tests,
    plan,
    relations,
    run_job,
)
from natex.sweep.findings import GRADES, Finding, examine, name_of

CHUNK = 12  # targets per unit of work


@dataclass
class Event:
    """Breaks at one place: same design, running variable and group, overlapping cutoffs."""

    lead: Test
    members: list[Test]
    rule: tuple[str, ...] = ()  # columns that switch exactly here


@dataclass
class SweepResult:
    table: ColumnTable
    tests: pd.DataFrame  # every question asked, with its answer or the reason for none
    findings: list[Finding]  # best first
    events: list[Event]
    rules: dict[tuple[str, str], list[float]]  # (running, column) -> cutoffs of the rule
    notes: list[str] = field(default_factory=list)
    name: str = "table"
    about: str = ""

    def save(self, folder: str | Path) -> Path:
        """Write ``tests.csv`` and ``findings.json``."""
        out = Path(folder)
        out.mkdir(parents=True, exist_ok=True)
        self.tests.to_csv(out / "tests.csv", index=False)
        data = {
            "name": self.name, "about": self.about, "rows": self.table.n,
            "tests": int(len(self.tests)), "notes": self.notes,
            "skipped_columns": self.table.skipped,
            "rules": [{"running": r, "column": c, "cutoffs": v}
                      for (r, c), v in self.rules.items()],
            "findings": [self.describe(f) for f in self.findings],
        }
        (out / "findings.json").write_text(json.dumps(jsonable(data), indent=2,
                                                      ensure_ascii=False))
        return out

    @staticmethod
    def describe(f: Finding) -> dict:
        return {
            "headline": f.headline, "grade": f.grade, "sentence": f.sentence,
            "assumption": f.assumption, "also": f.also, "test": asdict(f.test),
            "effect": asdict(f.effect), "checks": [asdict(c) for c in f.checks],
        }


# ---------------------------------------------------------------------------------------
# parallel execution (results never depend on the number of workers)
# ---------------------------------------------------------------------------------------

_TABLE: ColumnTable | None = None


@contextlib.contextmanager
def _one_thread():
    """Small matrices run faster without BLAS threads, and workers must not compete."""
    try:
        from threadpoolctl import threadpool_limits  # installed with scikit-learn
    except ImportError:
        yield
        return
    with threadpool_limits(1):
        yield


def _start(table: ColumnTable) -> None:
    global _TABLE
    _TABLE = table


def _work(args):
    """One unit of work. A failed computation costs its own answer, not the whole sweep."""
    what, item, rng, replicas = args
    with _one_thread():
        try:
            if what == "examine":
                return examine(_TABLE, item, rng)
            return run_job(_TABLE, item, rng, replicas=replicas)
        except (ArithmeticError, ValueError, np.linalg.LinAlgError) as e:
            why = f"computation failed: {type(e).__name__}: {e}"
            return why if what == "examine" else failed_tests(item, why)


def _map(table: ColumnTable, tasks: list, workers: int) -> list:
    if workers <= 1 or len(tasks) < 2:
        _start(table)
        return [_work(t) for t in tasks]
    with ProcessPoolExecutor(min(workers, len(tasks)), initializer=_start,
                             initargs=(table,)) as pool:
        return list(pool.map(_work, tasks, chunksize=max(1, len(tasks) // (16 * workers))))


def _run(table, jobs: list[Job], rng, replicas: int, workers: int) -> list[Test]:
    parts = [replace(j, targets=j.targets[i: i + CHUNK]) for j in jobs
             for i in range(0, len(j.targets), CHUNK)]
    tasks = [("job", j, g, replicas) for j, g in zip(parts, rng.spawn(len(parts)))]
    return [t for done in _map(table, tasks, workers) for t in done]


# ---------------------------------------------------------------------------------------
# the sweep
# ---------------------------------------------------------------------------------------


def _with_q(tests: list[Test], family) -> list[Test]:
    """Attach q-values, corrected within each family of questions."""
    names = np.array([family(t) for t in tests], dtype=object)
    p = np.array([t.p_value for t in tests], dtype=float)
    q = np.full(p.size, np.nan)
    for f in set(names.tolist()):
        m = names == f
        q[m] = benjamini_hochberg(p[m])
    return [replace(t, q_value=float(v)) for t, v in zip(tests, q)]


def _one_break_per_series(hits: list[Test], known: list[Test]) -> tuple[list[Test], int]:
    """Keep the clearest break of every series: a jump also looks a bit like a bend nearby."""
    def series(t: Test):
        return t.running, t.group, t.target

    seen, kept, shadows = {series(t) for t in known}, [], 0
    placed = {series(t): t for t in known}
    for t in sorted(hits, key=lambda t: t.p_value):
        if series(t) not in seen:
            seen.add(series(t))
            placed[series(t)] = t
            kept.append(t)
        elif not _same_place(placed[series(t)], t):
            shadows += 1
    return kept, shadows


def _same_place(a: Test, b: Test) -> bool:
    near = (a.cutoff_ci[0] <= b.cutoff <= a.cutoff_ci[1]
            or b.cutoff_ci[0] <= a.cutoff <= b.cutoff_ci[1])
    return near and (a.design, a.running, a.group) == (b.design, b.running, b.group)


def _events(hits: list[Test]) -> list[Event]:
    """Merge breaks at the same place; the strongest one leads."""
    events: list[Event] = []
    for t in sorted(hits, key=lambda t: t.p_value):
        home = next((e for e in events if e.lead.label == t.label and _same_place(e.lead, t)), None)
        if home is None:
            events.append(Event(t, [t]))
        else:
            home.members.append(t)
    return events


def _rule_points(rel: Relations) -> dict[tuple[str, float], tuple[str, ...]]:
    """(running variable, cutoff) -> columns that switch there, for every assignment rule."""
    at: dict[tuple[str, float], tuple[str, ...]] = {}
    for (running, column), steps in rel.rules.items():
        for s in steps:
            at[running, s] = (*at.get((running, s), ()), column)
    return at


def _without_mirrors(table: ColumnTable, events: list[Event]) -> tuple[list[Event], int]:
    """Drop breaks that only show another one from behind.

    When y jumps at x = c, then along y the share of rows with x > c jumps too,
    and so does everything else that changed at c. Such a break runs along a
    variable that a clearer event changed, towards a variable of that same event.
    Nothing moves time, so breaks along time are never mirrors.
    """
    def moved(e: Event) -> set[str]:
        return {table[k].source for k in (*e.rule, *(t.target for t in e.members)) if k in table}

    def involved(e: Event) -> set[str]:
        axes = {table[k].source for k in (e.lead.running, e.lead.group) if k is not None}
        return axes | moved(e)

    keep = []
    for e in events:
        if e.lead.design == "rd" and e.lead.label is None:
            axis, seen = table[e.lead.running].source, moved(e)
            clearer = [o for o in events if o is not e and axis in moved(o) and (
                table[o.lead.running].kind == "time" or o.lead.p_value < e.lead.p_value)]
            if any(seen <= involved(o) for o in clearer):
                continue
        keep.append(e)
    return keep, len(events) - len(keep)


def _cutoffs(df: pd.DataFrame, table: ColumnTable, at) -> list[tuple[str, float, str | None]]:
    """Known cutoffs, translated to the scale each variable is scanned on."""
    out = []
    for key, value, label in at:
        if key not in table or table[key].kind == "binary":
            raise ValueError(f"no column to look for a cutoff in: {key!r}")
        v = table[key]
        if v.transform == "date":
            c = float(dates_to_decimal_years(pd.Series([pd.Timestamp(value)]))[0])
        else:
            c = float(np.log10(float(value))) if v.transform == "log10" else float(value)
        out.append((v.key, c, label))
    return out


def sweep(
    df: pd.DataFrame,
    *,
    rng: np.random.Generator | None = None,
    ignore: Sequence[str] = (),
    running: Sequence[str] | None = None,
    targets: Sequence[str] | None = None,
    groups: Sequence[str] | None = None,
    designs: Sequence[str] | None = None,
    at: Sequence[tuple[str, object, str | None]] = (),
    fdr: float = 0.05,
    max_findings: int = 40,
    replicas: int = 499,
    workers: int = 1,
    rows: str = "rows",
    name: str = "table",
    about: str = "",
) -> SweepResult:
    """Look for causal evidence everywhere in ``df``; no roles need to be declared.

    Parameters
    ----------
    rng : one generator for every random draw (default: seed 0, so runs repeat).
    ignore : columns to leave out, e.g. ids or columns computed from others.
    running, targets, groups, designs : restrict the search (default: everything).
    at : cutoffs known in advance as (column, value, label), e.g.
        ``("published", "2022-11-30", "ChatGPT is released")``.
    fdr : expected share of false alarms among the reported breaks.
    workers : processes; the result does not depend on it.
    rows : what one row is, in the plural, for the sentences ("models", "patients").
    name, about : title and a one-sentence description of the data for the report.

    Returns
    -------
    SweepResult with ``findings`` (best first), ``tests`` (every question asked)
    and ``rules`` (columns that follow a cutoff rule).
    """
    rng = np.random.default_rng(0) if rng is None else rng
    workers = max(1, min(int(workers), os.cpu_count() or 1))
    table = build_table(df, ignore=list(ignore), rows=rows)
    rel = relations(table)
    known = _cutoffs(df, table, at)
    limits = dict(rel=rel, designs=designs, targets=targets, groups=groups)
    jobs = plan(table, running=running, **limits)
    notes = list(table.notes)
    if not jobs and not known:
        notes.append("nothing to test: a sweep needs a date or a measured variable with at least "
                     "10 distinct values, and a second column")
        return SweepResult(table, pd.DataFrame(), [], [], rel.rules, notes, name, about)

    along = [d for d in ("rd", "its") if designs is None or d in designs]
    points = _rule_points(rel)
    steps = [(r, c, " and ".join(names[:3])) for (r, c), names in points.items()]
    ruled = _with_q(_run(table, plan(table, at=steps, **{**limits, "designs": along}),
                         rng, replicas, workers), lambda t: "rule")
    named = _with_q(_run(table, plan(table, at=known, **limits), rng, replicas, workers),
                    lambda t: "known") if known else []
    searched = _with_q(_run(table, jobs, rng, replicas, workers),
                       lambda t: "policy" if t.design == "policy" else "search")
    events = _events([t for t in ruled if t.q_value <= fdr])
    for e in events:
        mine = [k for k in points if k[0] == e.lead.running]
        e.rule = points[min(mine, key=lambda k: abs(k[1] - e.lead.cutoff))]
    events += _events([t for t in named if t.q_value <= fdr])
    hits, shadows = _one_break_per_series([t for t in searched if t.q_value <= fdr],
                                          [t for e in events for t in e.members])
    events += _events(hits)
    if shadows:
        notes.append(f"{shadows} further breaks belong to series that already have a clearer one "
                     "and are only listed in tests.csv")
    if len(events) > max_findings:
        notes.append(f"{len(events)} separate places with a break; followed up the "
                     f"{max_findings} clearest (all of them are in tests.csv)")
        events = sorted(events, key=lambda e: e.lead.p_value)[:max_findings]

    # what else changes at a cutoff that was found from one column?
    follow, owner = [], []
    for e in events:
        if e.lead.design not in ("rd", "its", "did") or e.lead.label is not None:
            continue
        taken = {table[t.target].source for t in e.members}
        for j in plan(table, at=[(e.lead.running, e.lead.cutoff, e.lead.target)], **limits):
            if j.design == e.lead.design and j.group == e.lead.group:
                rest = tuple(k for k in j.targets if table[k].source not in taken)
                if rest:
                    follow.append(replace(j, targets=rest))
                    owner.append(e)
    linked = _with_q(_run(table, follow, rng, replicas, workers), lambda t: "linked")
    by_place = {(j.design, j.running, j.group, j.label): e for j, e in zip(follow, owner)}
    for t in linked:
        if t.q_value <= fdr:
            by_place[(t.design, t.running, t.group, t.label)].members.append(t)

    events, mirrored = _without_mirrors(table, events)
    if mirrored:
        notes.append(f"{mirrored} breaks are mirror images of the findings (the variable that "
                     "changed, used as the axis) and are only listed in tests.csv")
    findings = _examine_events(table, events, rng, workers, max_findings, notes)
    tests = pd.DataFrame([{**asdict(t), "stage": stage} for stage, group in
                          (("rule", ruled), ("known", named), ("search", searched),
                           ("linked", linked))
                          for t in group])
    return SweepResult(table, tests, findings, events, rel.rules, notes, name, about)


def _examine_events(table, events, rng, workers, most, notes) -> list[Finding]:
    """Examine the best few variables of every event; one finding leads each event."""
    picks: list[tuple[Event, Test]] = []
    for e in events:
        best: dict[str, Test] = {}
        for t in sorted(e.members, key=lambda t: t.p_value):
            best.setdefault(t.target, t)
        picks += [(e, t) for t in list(best.values())[:3]]
    tasks = [("examine", t, g, 0) for (_, t), g in zip(picks, rng.spawn(len(picks)))]
    done = []
    for (e, t), result in zip(picks, _map(table, tasks, workers)):
        if isinstance(result, str):
            notes.append(f"could not check {t.target} along {t.running}: {result}")
        else:
            done.append(((e, t), result))
    findings = []
    for e in events:
        mine = [f for (owner, _), f in done if owner is e and np.isfinite(f.effect.estimate)]
        if not mine:
            continue
        mine.sort(key=lambda f: (GRADES.index(f.grade), f.test.p_value))
        lead = mine[0]
        if e.rule:
            lead.sentence = f"{lead.sentence} That is exactly where {lead.test.label} switches."
        elif lead.test.label and e.lead.label:  # a cutoff somebody named in advance
            lead.sentence = f"{lead.sentence} That is the point named in advance: {lead.test.label}."
        lead.also = _also(table, e, lead, mine[1:])
        findings.append(lead)
    return sorted(findings, key=lambda f: (GRADES.index(f.grade), f.test.p_value))[:most]


def _also(table: ColumnTable, e: Event, lead: Finding, rest: list[Finding]) -> list[str]:
    out = [f.headline for f in rest]
    told = {lead.test.target, *(f.test.target for f in rest)}
    more = [t.target for t in e.members if t.target not in told]
    names = list(dict.fromkeys(name_of(table[k], table.rows_are) if k in table else k
                               for k in more))
    if names:
        shown = ", ".join(names[:6]) + (f" and {len(names) - 6} more" if len(names) > 6 else "")
        out.append(f"also changing here: {shown}")
    return out
