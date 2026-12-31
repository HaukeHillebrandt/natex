"""Run the whole sweep: every design, every column, one table.

1. *Rules.* A column that switches exactly at a value of another one (a grant
   from score 70 on), or that is made of a few straight lines along it (a benefit
   with a cap), is a treatment assigned by a rule. No outcome was needed
   to find that point, so everything else is tested there without a search penalty.
   The same holds for zero (the sign of a margin) and for one half of a share.
2. *Search.* Every planned test at unknown positions, each p-value already
   adjusted for having tried all of them; Benjamini-Hochberg over all tests,
   with an equal share for every design.
3. *Group.* Breaks at the same place of the same running variable are one event.
4. *Follow up.* The cutoff of an event was found from one column. All other
   columns are now tested at exactly that point — their values played no part in
   choosing it — again with a false-discovery-rate correction.
5. *Compare.* Which groups moved at an event in time, and which did not? The
   latter are the comparison group. A break that is only the finding of another
   group seen from elsewhere is dropped.
6. *Check.* Effect size, robustness checks, grade, words.

Cutoffs known in advance (``at=``) form their own family, like those of the rules.
"""

from __future__ import annotations

import contextlib
import json
import os
import shlex
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np
import pandas as pd

from natex.data.parse import date_in, plain_columns, read_value
from natex.data.shape import longer, stacked
from natex.jsonutil import jsonable
from natex.sweep.breaks import SHARP, bin_series
from natex.sweep.columns import ColumnTable, Variable, build_table
from natex.sweep.designs import (
    LEVEL,
    NATURAL,
    TWIN,
    Job,
    Relations,
    Test,
    benjamini_hochberg,
    failed_tests,
    natural_points,
    plan,
    relations,
    run_job,
)
from natex.sweep.did import apart, movers
from natex.sweep.findings import (
    GRADES,
    RULE,
    SETTLED,
    Finding,
    _where,
    after_search,
    examine,
    in_step,
    known_rule,
    name_of,
    one_sided,
    other_columns,
    switch_words,
    switches,
)
from natex.sweep.local import pick_bandwidth
from natex.sweep.refusals import (
    INSTEAD,
    NO_ANSWER,
    NOTHING,
    explained,
    fitted,
    no_answers,
    not_asked,
    nothing_to_test,
    unusable,
)
from natex.sweep.trial import assign, perhaps_assigned
from natex.words import capitalized

CHUNK = 12  # targets per unit of work
CLEARER = 6.0  # BIC points (20 times as likely) by which a break elsewhere must win


@dataclass
class Event:
    """Breaks at one place: same design, running variable and group, overlapping cutoffs."""

    lead: Test
    members: list[Test]
    rule: tuple[str, ...] = ()  # columns that switch exactly here
    parts: list[Test] = field(default_factory=list)  # the same break in a part of the group
    given: str = ""  # what happened there, for a cutoff that somebody named in advance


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

    @property
    def asked(self) -> int:
        """How many questions the data could answer."""
        return int(self.tests["p_value"].notna().sum()) if len(self.tests) else 0

    @property
    def found(self) -> list[Finding]:
        """The findings that say yes. The others are answers of no, which a run lists on request."""
        return [f for f in self.findings if f.test.clear]

    @property
    def remarks(self) -> list[str]:
        """The notes that whoever asked has to read: what was asked in another way than named,
        and what these data cannot answer."""
        return [n for n in self.notes if n.startswith((INSTEAD, NO_ANSWER, NOTHING))]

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
            "headline": f.headline, "clear": f.test.clear, "grade": f.grade,
            "sentence": f.sentence,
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
    what, item, rng, more = args
    with _one_thread():
        try:
            if what == "examine":
                return examine(_TABLE, item, rng, rule=more)
            return run_job(_TABLE, item, rng, replicas=more)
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


def _with_q(tests: list[Test], family, level: float = LEVEL) -> list[Test]:
    """Attach q-values, corrected within each family of questions, designs sharing equally, and
    the ``level`` up to which they count as a yes."""
    names = np.array([family(t) for t in tests], dtype=object)
    designs = np.array([t.design for t in tests], dtype=str)
    p = np.array([t.p_value for t in tests], dtype=float)
    q = np.full(p.size, np.nan)
    for f in set(names.tolist()):
        m = names == f
        q[m] = benjamini_hochberg(p[m], designs[m])
    return [replace(t, q_value=float(v), level=level) for t, v in zip(tests, q)]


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


def _told_by_a_pile(t: Test, hits: list[Test]) -> bool:
    """A pile of rows has an edge, so their number also jumps there."""
    return (t.design, t.kind) == ("density", "jump") and any(
        p.kind == "pile" and _same_place(p, t) for p in hits)


def _same_place(a: Test, b: Test) -> bool:
    near = (a.cutoff_ci[0] <= b.cutoff <= a.cutoff_ci[1]
            or b.cutoff_ci[0] <= a.cutoff <= b.cutoff_ci[1])
    return near and (a.design, a.running, a.group) == (b.design, b.running, b.group)


def _same_break(a: Test, b: Test) -> bool:
    return a.target == b.target and _same_place(a, b)


def _elsewhere(tests: list[Test], searched: list[Test]) -> set[int]:
    """Which tests at a point fixed in advance only feel a clearer break somewhere else?

    Next to a jump at 70 no smooth curve fits, so a bend at 50 helps too. The free search
    says where the break of that series really is.
    """
    best: dict[tuple, Test] = {}
    for t in searched:
        k = t.design, t.running, t.group, t.target
        if np.isfinite(t.gain) and (k not in best or t.gain > best[k].gain):
            best[k] = t
    out = set()
    for i, t in enumerate(tests):
        o = best.get((t.design, t.running, t.group, t.target))
        if o is not None and o.gain > t.gain + CLEARER and not _same_place(o, t):
            out.add(i)
    return out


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


def _question(t: Test) -> tuple:
    return t.design, t.running, t.group, t.target, t.label


def _answers_of_no(tests: list[Test], events: list[Event]) -> list[Event]:
    """The places at which something was asked and nothing is there, unless one of the ``events``
    answers the same question: a series that jumps need not bend as well.

    Nobody has to ask further about them, so nothing is looked up, renamed or merged for them."""
    said = {_question(t) for e in events for t in e.members}
    best: dict[tuple, Test] = {}
    for t in sorted((t for t in tests if np.isfinite(t.p_value)), key=lambda t: t.p_value):
        if not t.clear and _question(t) not in said:
            best.setdefault(_question(t), t)
    return _events(list(best.values()))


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

    keep: list[Event] = []
    for e in events:
        pair = {e.lead.target, e.lead.group}
        if e.lead.design == "waves" and any(
                o.lead.design == "waves" and {o.lead.target, o.lead.group} == pair for o in keep):
            continue  # more women among the married, more married among the women
        if e.lead.design == "rd" and e.lead.label is None:
            axis, seen = table[e.lead.running].source, moved(e)
            clearer = [o for o in events if o is not e and axis in moved(o) and (
                table[o.lead.running].kind == "time" or o.lead.p_value < e.lead.p_value)]
            if any(seen <= involved(o) for o in clearer):
                continue
        keep.append(e)
    return keep, len(events) - len(keep)


def _movers_of(table: ColumnTable, t: Test, rng) -> Variable | None:
    """The groups that moved in this break, if others did not."""
    r, v = table[t.running], table.along(t.running, t.target)
    if t.group is None:
        columns = [k for k in table.units if k not in (r.source, v.source)]
    else:
        columns = [k for k in (table[t.group].source,) if k in table.units]
    mine = np.ones(table.n, dtype=bool) if t.group is None else table[t.group].values == 1
    ok = mine & np.isfinite(r.values) & np.isfinite(v.values)
    b = bin_series(r.values[ok], split=t.cutoff)
    width = pick_bandwidth(b.center, b.mean(v.values[ok]), t.cutoff, t.kind, weight=b.count,
                           rho=t.rho)
    found = [(m.p_value, k, m) for k in columns if np.isfinite(width) for m in [
        movers(r.values, v.values, table.labels(k), t.cutoff, t.kind, width, rng, rho=t.rho)]
        if m is not None and m.p_value <= 0.01 / len(columns)]
    if not found and t.group is None:  # too few rows near the date: look at the whole course
        found = [(m.p_value, k, m) for k in columns for m in [
            apart(r.values, v.values, table.labels(k), t.cutoff, t.kind, rho=t.rho)]
            if m is not None and m.p_value <= 0.05 / len(columns)]
    if not found:
        return None
    _, column, m = min(found, key=lambda f: f[0])
    return table.group(column, m.moved, m.still)


def _against_the_rest(
    table: ColumnTable, e: Event, group: Variable | None, rng: np.random.Generator,
) -> list[Test]:
    """The members of the event as breaks of ``group`` alone; none if the lead is not one."""
    t = e.lead
    if group is None or group.key == t.group:
        return []
    named: list[Test] = []
    for m in e.members:
        job = Job("did", m.running, (m.target,), group.key, at=t.cutoff, label=m.label)
        again = next(a for a in run_job(table, job, rng.spawn(1)[0], replicas=199)
                     if a.kind == m.kind)
        if t.group is not None and m is t and not again.gain >= t.gain:
            return []
        if again.p_value <= 0.05:  # the date and its evidence are those of the search
            named.append(replace(again, cutoff_ci=m.cutoff_ci, gap=m.gap, p_value=m.p_value,
                                 q_value=m.q_value, named=m.named))
    return named if t.target in {m.target for m in named} else []


def _who_moved(table: ColumnTable, events: list[Event], rng) -> list[Event]:
    """Name the groups that moved, with those that did not as their comparison.

    A break in the total may come from some groups only. The others are then
    exactly the comparison an interrupted time series lacks, so the event
    becomes a difference-in-differences. The same step merges groups that were
    found one by one but moved together, and exposes "jumps" of a group that
    stayed where it was while the average around it dropped. Groups join another
    one only if their common break is clearer than its own: two neighbours that
    fell by a little would blur it. Columns that broke at the same date need not
    have moved for the same groups: each is asked by itself.
    """
    out: list[Event] = []
    todo = list(events)
    while todo:
        e = todo.pop(0)
        t = e.lead
        if t.design not in ("its", "did"):
            out.append(e)
            continue
        named = _against_the_rest(table, e, _movers_of(table, t, rng), rng)
        kept = {m.target for m in named}
        if named:
            named.sort(key=lambda m: m.p_value)
            out.append(Event(named[0], named, e.rule, given=e.given))
            rest = [m for m in e.members if m.target not in kept]
            if rest:
                todo.append(Event(rest[0], rest, e.rule, given=e.given))
            continue
        own = [m for m in e.members if t.group is None and m.target != t.target and
                  _against_the_rest(table, Event(m, [m], e.rule), _movers_of(table, m, rng), rng)]
        todo += [Event(m, [m], e.rule, given=e.given) for m in own]
        out.append(Event(t, [m for m in e.members if m not in own], e.rule, given=e.given))
    merged: list[Event] = []
    for e in sorted(out, key=lambda e: e.lead.p_value):
        t = e.lead
        home = next((o for o in merged if o.lead.label == t.label and (
            _same_place(o.lead, t) or (  # renamed to a group whose break is already known
                t.group is not None and t.design == "did" == o.lead.design
                and (o.lead.running, o.lead.group) == (t.running, t.group)
                and t.target in {m.target for m in o.members}))), None)
        if home is None:
            merged.append(e)
        else:
            home.members += e.members
            home.given = home.given or e.given
    return merged


def _leavers(table: ColumnTable, t: Test) -> np.ndarray:
    """Rows of the group, or of the adopting units, that left the common path."""
    on = table[t.group].values == 1
    if t.design == "policy":
        ids = table.units[t.unit]
        on = np.isin(ids, np.unique(ids[on & (ids >= 0)]))
    return on


def _without_shadows(table: ColumnTable, events: list[Event], rng) -> tuple[list[Event], int]:
    """Report the break of a group once, not again from every other point of view.

    When one group leaves the common path, all other groups move the opposite
    way relative to an average that contains it, its own subgroups move with it,
    and so does the total. So each break in time is tested once more at its own
    date, without the rows of the group whose break in the same variable is
    clearer, and it is kept only if it is still there. Of a group and its
    subgroup the larger one is reported, unless its break lives in the subgroup.
    """
    kept: list[Event] = []
    gone = 0
    for e in sorted(events, key=lambda e: e.lead.p_value):
        t, drop = e.lead, False
        if t.design in ("its", "did", "policy"):
            mine = np.ones(table.n, dtype=bool) if t.group is None else _leavers(table, t)
            for o in [o for o in kept if o.lead.design in ("did", "policy")
                      and o.lead.running == t.running
                      and t.target in {m.target for m in o.members}]:
                theirs = _leavers(table, o.lead)
                inside = (mine & theirs).sum()
                same_time = (t.cutoff_ci[0] <= o.lead.cutoff_ci[1]
                             and o.lead.cutoff_ci[0] <= t.cutoff_ci[1])
                if t.group is not None and inside >= 0.95 * mine.sum():  # a part of their group
                    drop = same_time
                    if drop:
                        o.parts.append(t)
                else:
                    job = Job(t.design, t.running, (t.target,), t.group, t.unit, t.cutoff)
                    again = run_job(table.blank(t.target, theirs), job, rng.spawn(1)[0],
                                    replicas=99)
                    p = next(a.p_value for a in again if a.kind == t.kind)
                    drop = not p <= 0.05
                    if not drop and same_time and t.group is not None and \
                            inside >= 0.95 * theirs.sum():  # they are only a part of this group
                        e.parts += [o.lead, *o.parts]
                        kept.remove(o)
                        gone += 1
                if drop:
                    break
        if drop:
            gone += 1
        else:
            kept.append(e)
    return kept, gone


def _cutoffs(
    df: pd.DataFrame | ColumnTable, table: ColumnTable, at
) -> list[tuple[str, float, str | None]]:
    """Known cutoffs, translated to the scale each variable is scanned on."""
    out = []
    for key, value, label in at:
        label = label or f"{key} = {value}"
        if key in table.copies:  # a cutoff in log income is one in income
            c, (original, own, other) = read_value(value), table.copies[key]
            ok = np.isfinite(own) & np.isfinite(other)
            order = np.argsort(own[ok], kind="stable")
            out.append((original, float(np.interp(c, own[ok][order], other[ok][order])), label))
            continue
        if key not in table or table[key].kind == "binary":
            why = "it has only two values" if key in table else unusable(
                table, None if df is table else df, key)
            raise ValueError(f"no column to look for a cutoff in: {key!r}: {why}")
        v = table[key]
        dated = v.transform == "date"
        c = read_value(value, date=dated)
        c = date_in(v.values, c) if dated else float(np.log10(c)) if v.transform == "log10" else c
        out.append((v.key, c, label))
    return out


def sweep(
    df: pd.DataFrame | ColumnTable,
    *,
    rng: np.random.Generator | None = None,
    ignore: Sequence[str] = (),
    running: Sequence[str] | None = None,
    targets: Sequence[str] | None = None,
    groups: Sequence[str] | None = None,
    designs: Sequence[str] | None = None,
    at: Sequence[tuple[str, object, str | None]] = (),
    assigned: Sequence[str] = (),
    search: bool = True,
    fdr: float = 0.05,
    max_findings: int = 40,
    replicas: int = 499,
    workers: int = 1,
    units: str | None = None,
    rows: str = "rows",
    name: str = "table",
    about: str = "",
) -> SweepResult:
    """Look for causal evidence everywhere in ``df``; no roles need to be declared.

    Parameters
    ----------
    df : the data; or a table that was typed before (:func:`natex.sweep.columns.build_table`),
        for a caller who knows more about the columns than their names and values say.
    rng : one generator for every random draw (default: seed 0, so runs repeat).
    ignore : columns to leave out, e.g. ids or columns computed from others.
    running, targets, groups, designs : restrict the search (default: everything). With
        ``targets`` only breaks in these columns are looked for; what else changes at the same
        place is still looked up, because it may be the reason.
    at : cutoffs known in advance as (column, value, label), e.g.
        ``("published", "2022-11-30", "ChatGPT is released")``.
    assigned : columns that somebody set, by lot or on purpose, which no table shows: a drug and
        a placebo, or ``"effort within model"`` for models run at two settings. Their effect on
        every other column is measured (:mod:`natex.sweep.trial`).
    search : False tests only the cutoffs of ``at``, and nothing else.
    fdr : expected share of false alarms among the reported breaks. With 1 every answer is
        listed, also those that say no and tell how large a change could still be; at 5% it
        then says yes. That is meant for a few questions named in advance.
    workers : processes; the result does not depend on it.
    units : what the numeric columns are when each of them is one unit ("state"), as in
        "Year, Ohio, Iowa, Utah, ..."; every unit is then compared with the others.
    rows : what one row is, in the plural, for the sentences ("models", "patients").
    name, about : title and a one-sentence description of the data for the report.

    Returns
    -------
    SweepResult with ``findings`` (best first), ``tests`` (every question asked)
    and ``rules`` (columns that follow a cutoff rule).
    """
    rng = np.random.default_rng(0) if rng is None else rng
    turned = None
    if not isinstance(df, ColumnTable):
        df = plain_columns(df)
        df, turned = longer(df) if units is None else (stacked(df, units), None)
    workers = max(1, min(int(workers), os.cpu_count() or 1))
    table = df if isinstance(df, ColumnTable) else build_table(
        df, ignore=list(ignore), rows=rows,
        keep=[*(running or ()), *(targets or ()), *(groups or ()), *assigned])
    lots = assign(df, table, assigned) if assigned else []
    rel = relations(table)
    known = _cutoffs(df, table, at)
    running, targets, groups = (_keys(table, names, None if df is table else df)
                                for names in (running, targets, groups))
    for g in groups or ():
        if table[g].kind != "binary":
            raise ValueError(f"{g!r} is no group: it is neither a yes/no column nor one value of a "
                             "column, such as 'town = Ash'")
    limits = dict(rel=rel, designs=designs, targets=targets, groups=groups)
    jobs = plan(table, running=running, fitting=running is not None, **limits) if search else []
    asked = [replace(j, named=True) for j in plan(table, at=known, fitting=True, **limits)] \
        if known else []
    notes = [*([turned] if turned else []), *lots, *table.notes]
    if not assigned:
        notes += [f"if {c} was assigned, by lot or by an experimenter, say so with --assigned "
                  f"{shlex.quote(c)}: its effect on every other column is then measured directly"
                  for c in perhaps_assigned(table)[:3]]
    if table.series is not None and len(table.of_kind("numeric")) >= 8 and not table.categories:
        notes.append("every row is one period; if the columns are units of the same kind (states, "
                     "firms), say so with --units, and they are compared with each other")
    if not jobs and not known:
        notes.append(nothing_to_test(table, designs))
        return SweepResult(table, pd.DataFrame(), [], [], rel.rules, notes, name, about)

    level = LEVEL if fdr >= 1 else fdr
    points = _rule_points(rel) if search else {}
    steps = [(r, c, " and ".join(names[:3])) for (r, c), names in points.items()]
    ruled = _with_q(_run(table, [j for j in plan(table, at=steps, **limits)
                                 if j.design in ("rd", "its", "density")], rng, replicas, workers),
                    lambda t: "rows" if t.design == "density" else "rule", level)
    notes += fitted(table, [*asked, *jobs], designs)
    notes += not_asked(table, rel, asked, known, designs, targets, groups)
    named = _with_q(_run(table, asked, rng, replicas, workers), lambda t: "known", level)
    named = [explained(table, t) for t in named]
    natural = [p for p in natural_points(table, rel) if running is None or p[0] in running] \
        if search else []
    signs = _with_q(_run(table, plan(table, at=natural, **limits), rng, replicas, workers),
                    lambda t: "natural", level) if natural else []
    searched = _with_q(_run(table, jobs, rng, replicas, workers),
                       lambda t: t.design if t.design in ("policy", "trial") else "search", level)
    if fdr >= 1:  # every answer is wanted, also why there is none
        searched = [explained(table, t) for t in searched]
    notes += no_answers(table, [*named, *(searched if fdr >= 1 else [])], targets, groups,
                        designs)

    def held(tests: list[Test]) -> list[Test]:
        off = _elsewhere(tests, searched)
        hits = [t for i, t in enumerate(tests) if t.clear and i not in off]
        return [t for t in hits if not _told_by_a_pile(t, hits)]

    def rule_at(t: Test) -> tuple[str, ...]:
        mine = [k for k in points if k[0] == t.running]
        return points[min(mine, key=lambda k: abs(k[1] - t.cutoff))]

    events = _events(held(ruled))
    for e in events:
        e.rule = rule_at(e.lead)
    for e in _events(held(named)):
        e.given = e.lead.label
        events.append(e)
    events += _events([t for t in held(signs)
                       if not any(_same_break(t, o) for e in events for o in e.members)])
    clear = [t for t in searched if t.clear]
    hits, shadows = _one_break_per_series([t for t in clear if not _told_by_a_pile(t, clear)],
                                          [t for e in events for t in e.members])
    events += _events(hits)
    if shadows:
        notes.append(f"{shadows} further breaks belong to series that already have a clearer one "
                     "and are only listed in tests.csv")
    if len(events) > max_findings:
        notes.append(f"{len(events)} separate places with a break; followed up the "
                     f"{max_findings} clearest (all of them are in tests.csv)")
        events = sorted(events, key=lambda e: e.lead.p_value)[:max_findings]
    quiet = _answers_of_no([*ruled, *named, *signs, *searched], events) if fdr >= 1 else []
    for e in quiet:
        e.rule = rule_at(e.lead) if any(t is e.lead for t in ruled) else ()
        e.given = e.lead.label if any(t is e.lead for t in named) else ""

    # what else changes at a cutoff that was found from one column?
    follow, owner = [], []
    for e in events:
        if e.lead.design not in ("rd", "its", "did") or (
                e.lead.label is not None and targets is None):  # tested for all columns before
            continue
        taken = {table[t.target].source for t in e.members}
        for j in plan(table, at=[(e.lead.running, e.lead.cutoff, e.lead.label or e.lead.target)],
                      fitting=True, **{**limits, "targets": None}):
            if j.design == e.lead.design and j.group == e.lead.group:
                rest = tuple(k for k in j.targets if table[k].source not in taken)
                if rest:
                    follow.append(replace(j, targets=rest))
                    owner.append(e)
    linked = _with_q(_run(table, follow, rng, replicas, workers), lambda t: "linked", level)
    by_place = {(j.design, j.running, j.group, j.label): e for j, e in zip(follow, owner)}
    for t in linked:
        if t.clear:
            by_place[(t.design, t.running, t.group, t.label)].members.append(t)

    events = _who_moved(table, events, rng)
    events, mirrored = _without_mirrors(table, events)
    if mirrored:
        notes.append(f"{mirrored} breaks are mirror images of the findings (the variable that "
                     "changed, used as the axis) and are only listed in tests.csv")
    events, shadowed = _without_shadows(table, events, rng)
    if shadowed:
        notes.append(f"{shadowed} breaks are a finding seen from the other side (the remaining "
                     "groups, a part of the group, or the total) and are only listed in tests.csv")
    events += quiet
    findings = _examine_events(table, rel, events, [*ruled, *named, *signs, *linked], rng, workers,
                               max_findings, notes, targets)
    tests = pd.DataFrame([{**asdict(t), "stage": stage} for stage, group in
                          (("rule", ruled), ("known", named), ("natural", signs),
                           ("search", searched),
                           ("linked", linked))
                          for t in group])
    return SweepResult(table, tests, findings, events, rel.rules, notes, name, about)


def _keys(
    table: ColumnTable, names: Sequence[str] | None, df: pd.DataFrame | None = None
) -> list[str] | None:
    """Variables for the names of columns; a category stands for all of its levels."""
    if names is None:
        return None
    out = []
    for name in names:
        try:
            out.append(table[name].key)
        except KeyError:
            levels = [v.key for v in table.variables if v.source == name]
            if not levels:
                raise ValueError(f"no usable column named {name!r}: "
                                 f"{unusable(table, df, name)}") from None
            out += levels
    return list(dict.fromkeys(out))


def _examine_events(table, rel, events, tests, rng, workers, most, notes, asked) -> list[Finding]:
    """Examine the best few variables of every event; one finding leads each event.

    ``tests`` are those made at cutoffs that were fixed before. ``asked`` are the only columns
    that may lead (None: all of them); a yes/no column that switches there can be the reason."""
    def wanted(t: Test) -> bool:  # the number of rows is no column: it was asked for by design
        return asked is None or t.target in asked or t.target not in table

    picks: list[tuple[Event, Test]] = []
    for e in events:
        best: dict[str, Test] = {}
        for t in sorted(e.members, key=lambda t: t.p_value):
            best.setdefault(t.target, t)
        some = list(best.values())
        if asked is not None:
            some = [t for t in some if wanted(t)][:3] + [
                t for t in some if not wanted(t) and table[t.target].kind == "binary"][:2]
        picks += [(e, t) for t in _on_firm_ground(some[: 3 if asked is None else 5])]
    own = rng.spawn(len(picks))
    tasks = [("examine", t, g, bool(_schedules(rel, e))) for (e, t), g in zip(picks, own)]
    done = []
    for (e, t), result in zip(picks, _map(table, tasks, workers)):
        if isinstance(result, str):
            notes.append(f"could not check {t.target} along {t.running}: {result}")
        else:
            why, lucky = _why_there(table, rel, e, t.kind == "pile"), after_search(t)
            rule = known_rule(why)
            if t.kind == "pile" and why is None:  # round values are chosen for many reasons
                lucky = lucky if lucky.passed else replace(lucky, passed=False)
                rule = rule if result.evidence["one side"] else replace(
                    rule, passed=False, detail="values are rounded, and zero is also written for "
                    "none and for no change: without a law, a limit or a rule there this is no "
                    "response to anything")
            if t.design == "rd" and rule.passed is None and why is None and (
                    table.series is None and table[t.target].transform in ("level", "reported")):
                rule = replace(rule, passed=False, detail=(
                    "other kinds of rows begin at this value, and nothing says why: that is how "
                    "the table is made up, and no response to anything"))
            result.add(lucky)
            if t.design in ("rd", "density"):
                result.add(rule, first=True)
            firm = min((m for m in e.members if m.target != t.target and m.p_sharp <= SETTLED),
                       key=lambda m: m.p_sharp, default=None)
            if t.design == "rd" and firm is not None:
                in_step(result, firm.target)
            if t.design == "rd" and table.series is None:
                there = [o for o in tests if (o.design, o.running) == ("rd", t.running)
                         and o.cutoff == e.lead.cutoff]
                changed = dict.fromkeys(table[m.target].source for m in e.members if m.clear)
                result.add(other_columns(table, t, there, changed))
            done.append(((e, t), result))
    findings = []
    for e in events:
        mine = [f for (owner, _), f in done if owner is e and np.isfinite(f.effect.estimate)]
        if not mine:
            continue
        mine.sort(key=lambda f: (GRADES.index(f.grade), f.test.p_value))
        switch = next((f for f in mine if f.test.clear and switches(table, f)), None)
        if switch is not None and one_sided(table, switch):
            words = switch_words(table, switch).removeprefix("That is ").removesuffix(".")
            for f in mine:  # perhaps a rule that some rows do not follow
                if f is not switch and _why_there(table, rel, e) is None and (
                        f.test.design == "rd"):
                    f.checks = [c for c in f.checks if c.name != RULE]
                    f.add(known_rule(None, words), first=True)
        moved = [f for f in mine if f is not switch and f.grade != "weak"]
        if switch is not None and moved:  # the outcome is the story, the switch its reason
            mine = [*moved, *(f for f in mine if f is not switch and f.grade == "weak")]
            mine[0].sentence = f"{mine[0].sentence} {switch_words(table, switch)}"
        mine = [f for f in mine if wanted(f.test)]
        if not mine:
            continue
        lead = mine[0]
        if e.rule:
            why = _why_there(table, rel, e).removesuffix(" exactly there")
            lead.sentence += f" That is exactly where {why}."
        elif lead.test.label in NATURAL and lead.test.kind != "pile":
            axis = lead.test.running
            lead.sentence += (f" That is where {axis} changes its sign."
                              if lead.test.label == "zero" else f" That is one half of {axis}.")
        elif e.given:
            g = next(g for (owner, _), g in zip(picks, own) if owner is e)
            title, end = _named_place(table, lead.test, e.given, g.spawn(1)[0])
            lead.headline, lead.sentence = lead.headline + title, lead.sentence + end
        lead.also = _also(table, e, lead, mine[1:], switch if moved else None)
        findings.append(lead)
    return sorted(findings, key=lambda f: (not f.test.clear, GRADES.index(f.grade),
                                           f.test.p_value))[:most]


def _named_place(
    table: ColumnTable, t: Test, given: str, rng: np.random.Generator,
) -> tuple[str, str]:
    """How headline and sentence end when somebody named the place.

    A test at a fixed point also feels a break nearby, sometimes with the wrong sign. So a yes is
    held against all other places before it reads like a confirmation. Where a trend bends is
    seldom certain, so the range in which it may do so is told."""
    here, r = f" That is the point named in advance: {given}.", table[t.running]
    if not t.clear or t.kind == "pile" or t.design not in (*TWIN, "did"):
        return "", here
    free = [o for o in run_job(table, Job(t.design, t.running, (t.target,), t.group), rng,
                               replicas=19) if np.isfinite(o.gain)]
    best = max(free, key=lambda o: o.gain, default=t)
    if best.gain > t.gain and not _same_place(best, t):
        there = f"a {'jump' if best.kind == 'jump' else 'bend'} {_where(r, best)}"
        if best.gain <= t.gain + CLEARER:
            return "", f"{here} {capitalized(there)} fits the data at least as well."
        return f"; {there} fits better", (f" That is the point named in advance ({given}), but "
                                          f"{there} describes the same data clearly better.")
    bend = next((o for o in free if t.kind == o.kind == "kink" and _same_place(o, t)), None)
    if bend is None:
        return "", here
    x = np.unique(r.values[np.isfinite(r.values)])
    x = x[(x > bend.cutoff_ci[0]) & (x <= bend.cutoff_ci[1])]
    if x.size < 3 or r.show(x[0]) == r.show(x[-1]):
        return "", here
    axis = "" if r.kind == "time" else f"{r.key} = "
    return "", (f"{here} A bend anywhere from {axis}{r.show(x[0])} to {r.show(x[-1])} fits the "
                "data about as well.")


def _schedules(rel: Relations, e: Event) -> list[str]:
    """The columns that bend here by a rule. The others of ``e.rule`` switch."""
    return [k for k in e.rule if (e.lead.running, k) in rel.schedules]


def _why_there(table: ColumnTable, rel: Relations, e: Event, pile: bool = False) -> str | None:
    """What says that something should happen at this point, in words; None if nothing does.

    An outcome may change where a margin changes its sign, but that explains no ``pile``."""
    t = e.lead
    # that a cell is filled in from here on explains a jump of an amount, but attracts nobody
    rule = [k for k in e.rule if not (pile and table[k].transform == "reported")]
    if rule:
        bends = len(_schedules(rel, e)) == len(e.rule)
        one = len(rule) == 1
        return " and ".join(rule[:3]) + (
            (" changes its slope" if one else " change their slope") if bends else
            (" switches" if one else " switch")) + " exactly there"
    if t.label == "zero" and not pile:
        return f"it is where {t.running} changes its sign"
    if t.label == "one half" and not pile:
        return f"it is one half of {t.running}"
    return f"named in advance: {e.given}" if e.given else None


def _on_firm_ground(tests: list[Test]) -> list[Test]:
    """One break that cannot be a steep curve settles where the cutoff is; the others at the
    same place need not prove that again from their own data."""
    firm = [t for t in tests if t.p_sharp <= SHARP]
    if not firm:
        return tests
    anchor = min(firm, key=lambda t: t.p_sharp)
    return [t if t is anchor or t.label is not None else replace(t, label=anchor.target)
            for t in tests]


def _also(table: ColumnTable, e: Event, lead: Finding, rest: list[Finding],
          switch: Finding | None) -> list[str]:
    out = [f.headline for f in rest]
    if e.parts:
        names = list(dict.fromkeys(t.group for t in e.parts))
        out.append(f"the same break within {', '.join(names[:4])}"
                   + (f" and {len(names) - 4} more" if len(names) > 4 else ""))
    told = {f.test.target for f in (lead, *rest, switch) if f is not None}
    more = [t.target for t in e.members if t.clear and t.target not in told]
    names = list(dict.fromkeys(name_of(table[k], table.rows_are) if k in table else k
                               for k in more))
    if names:
        shown = ", ".join(names[:6]) + (f" and {len(names) - 6} more" if len(names) > 6 else "")
        out.append(f"also changing here: {shown}")
    return out
