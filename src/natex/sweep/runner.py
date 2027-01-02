"""Run the whole sweep: every design, every column, one table.

1. *Rules.* A column that switches exactly at a value of another one (a grant
   from score 70 on), or that is made of a few straight lines along it (a benefit
   with a cap), is a treatment assigned by a rule. No outcome was needed
   to find that point, so everything else is tested there without a search penalty.
   The same holds for zero (the sign of a margin) and for one half of a share.
2. *Search.* Every planned test at unknown positions, each p-value already
   adjusted for having tried all of them; Benjamini-Hochberg over all tests,
   with an equal share for every design.
3. *Group.* Breaks at the same place of the same running variable are one event. A break
   that was found inside one group of rows is told about that group only if the other
   rows do not show it.
4. *Follow up.* The cutoff of an event was found from one column. All other
   columns are now tested at exactly that point — their values played no part in
   choosing it — again with a false-discovery-rate correction.
5. *Compare.* Which groups moved at an event in time, and which did not? The
   latter are the comparison group. A break that is only the finding of another
   group seen from elsewhere is dropped, along time and along measured variables.
6. *Check.* Effect size, robustness checks, grade, words.

Cutoffs known in advance (``at=``) form their own family, like those of the rules, and so do
limits that need two columns.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import shlex
from collections.abc import Collection, Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field, replace
from functools import lru_cache
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from natex.data.before_after import before_and_after
from natex.data.drawn import still_to_come, without_drawn
from natex.data.parse import (
    date_in,
    decimal_comma,
    decimal_year_to_date,
    plain_columns,
    read_value,
    spelled_out,
    without_codes,
)
from natex.data.records import nobody_knows
from natex.data.shape import by_quantity, longer, stacked
from natex.jsonutil import jsonable
from natex.sweep.again import (
    AGAIN,
    CLEARER,
    ROUNDS,
    Known,
    back_after_all,
    beyond,
    both_or_none,
    clearest,
    ended_again,
    hide_each_other,
    in_stretches,
    look_again,
    only_ended,
    other_groups,
    place_of,
    rows_of,
    series_of,
    strays,
    takes_nothing,
    two_in_one,
    well_inside,
    without_odd_ones,
    without_odd_periods,
)
from natex.sweep.agree import second_column
from natex.sweep.amounts import amount_or_switch
from natex.sweep.breaks import AT_AN_END, SHARP, bin_series
from natex.sweep.columns import ColumnTable, Variable, WrongName, build_table
from natex.sweep.comparable import parts_notes, stays, whole
from natex.sweep.corners import (
    TwoColumns,
    edges_of,
    parents,
    rule_jobs,
    told_once,
    two_columns,
    without_amounts,
    without_luck,
)
from natex.sweep.cuts import (
    Cut,
    columns_to_cut,
    corner_events,
    cut_by_search,
    made_groups,
    named_cut,
    without_other_axis,
)
from natex.sweep.derived import corner_slack, raw
from natex.sweep.designs import (
    COLUMNS,
    EVERYWHERE,
    KINDS_OF_ROWS,
    LEVEL,
    MOST_GROUPS,
    NATURAL,
    ROWS,
    TWIN,
    Job,
    Relations,
    Test,
    benjamini_hochberg,
    failed_tests,
    groupings,
    natural,
    natural_points,
    part_of,
    plan,
    relations,
    run_job,
    switches_at,
)
from natex.sweep.did import apart, came_back, group_series, movers
from natex.sweep.edges import cutoffs_of, other_edge, rule_words
from natex.sweep.exposed import amount_or_group
from natex.sweep.exposure import can_be_amount, not_followed
from natex.sweep.findings import (
    CLEAR,
    CURVED,
    FILLED_IN,
    GRADES,
    NONE,
    RULE,
    SAME_NUMBER,
    SAME_START,
    SETTLED,
    Finding,
    TooLittle,
    _where,
    after_search,
    called,
    cut_words,
    examine,
    has_to_repeat,
    in_step,
    kept_alike,
    known_rule,
    left_alone_words,
    looked_up,
    name_of,
    one_sided,
    only_there,
    other_columns,
    policy_words,
    switch_words,
    switches,
    twice_at_one_place,
    while_words,
)
from natex.sweep.listed import who_is_listed, who_is_there
from natex.sweep.local import MIN_SIDE, local_fit, pick_bandwidth
from natex.sweep.news import always_there, filled_in, tell, under_what_was_measured
from natex.sweep.other_laws import each_alone
from natex.sweep.per_unit import add_per_unit, by_rule, is_treatment, paid, treatments
from natex.sweep.refusals import (
    CAME_BACK,
    INSTEAD,
    NEEDS,
    NO_ANSWER,
    NOT_CLEAR,
    NOTHING,
    READ_AS,
    explained,
    fitted,
    left_out,
    no_answers,
    no_design,
    no_steps,
    not_asked,
    nothing_clear,
    nothing_to_test,
    unanswered,
    unasked_groups,
    unusable,
)
from natex.sweep.repeated import counted_once
from natex.sweep.spell_events import (
    at_once,
    both_ends,
    day_named,
    named_stretch,
    place,
    point_named,
    same_spell,
    shape_words,
    stretches,
    without_the_others,
)
from natex.sweep.spells import SPELL, Course, pick_width
from natex.sweep.stocks import more_than_its_usual_steps
from natex.sweep.story import one_story
from natex.sweep.trial import assign, perhaps_assigned
from natex.words import all_of, any_of, capitalized

# targets per unit of work, when not 12: groups get a cheap look first, and what an amount needs is
# prepared once for all outcomes
CHUNK = {"within": 40, "corner": 40, "exposure": 40}
ALONG = ("rd", "within")  # along a measured variable, where only a rule explains a break
LAWS = ("policy", "dose")  # what units get, each at a date of its own
TOLD = ("rd", "its", "density", "arrivals", "did")  # what a switch for everybody is the reason of
A_WEEK = 6.5 / 365.25  # years; a date that somebody names fewer days off means the switch nearby
# asked last, so that the other answers are the same without them
LATER = ("within", "corner", "dose", "exposure")


@dataclass
class Event:
    """Breaks at one place: same design, running variable and group, overlapping cutoffs."""

    lead: Test
    members: list[Test]
    rule: tuple[str, ...] = ()  # columns that switch exactly here
    parts: list[Test] = field(default_factory=list)  # the same break in a part of the group
    given: str = ""  # what happened there, for a cutoff that somebody named in advance
    calendars: list[str] = field(default_factory=list)  # other date columns that show it as well
    hides: list[Event] = field(default_factory=list)  # what is this one, seen from another side
    beside: tuple[np.ndarray, list[Test]] | None = None  # rows that these other breaks left alone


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
    two: list[TwoColumns] = field(default_factory=list)  # columns that follow two others
    only: dict[str, list[str]] = field(default_factory=dict)  # what the caller restricted it to

    @property
    def asked(self) -> int:
        """How many questions the data could answer."""
        return int(self.tests["p_value"].notna().sum()) if len(self.tests) else 0

    @property
    def found(self) -> list[Finding]:
        """The findings that say yes. The others are answers of no, which a run lists on request."""
        return [f for f in self.findings if f.test.clear]

    @property
    def count(self) -> str:
        """How many findings there are, in words. A break that did not hold up is none, and neither
        is news about the table."""
        news = sum(f.news for f in self.found)
        weak = sum(f.grade == "weak" for f in self.found) - news
        return _count(len(self.found) - weak - news, "finding", "findings") + (
            f", {news} about the table itself" if news else "") + (
            f", {weak} that did not hold up" if weak else "")

    @property
    def remarks(self) -> list[str]:
        """The notes that whoever asked has to read: how a named date was understood, what was
        asked in another way than named, where nothing is clear, what may be no change, and what
        these data cannot answer."""
        return [n for n in self.notes if n.startswith((
            READ_AS, INSTEAD, NOT_CLEAR, CAME_BACK, NO_ANSWER, NOTHING))]

    def save(self, folder: str | Path) -> Path:
        """Write ``tests.csv`` and ``findings.json``. Places are in the units of the table there,
        and the numbers that were scanned stand beside them."""
        out = Path(folder)
        out.mkdir(parents=True, exist_ok=True)
        tests = self.tests.copy() if len(self.tests) else pd.DataFrame(columns=[*COLUMNS, "stage"])
        scanned = [_scanned(self.table, t) for t in tests.to_dict("records")]
        for k in PLACES:
            tests[k] = [_in_units(self.table, r, x) for r, x in zip(tests["running"], tests[k])]
        for k in ("scale", "cutoff", "end"):
            tests[f"scanned_{k}"] = [s[k] for s in scanned]
        tests.to_csv(out / "tests.csv", index=False)
        data = {
            "name": self.name, "about": self.about, "rows": self.table.n,
            "tests": int(len(self.tests)), "notes": self.notes,
            "skipped_columns": self.table.skipped,
            "rules": [{"running": r, "column": c, "cutoffs": _in_units(self.table, r, v),
                       "scanned": {"scale": _scale(self.table, r), "cutoffs": v}}
                      for (r, c), v in self.rules.items()],
            "findings": [self.describe(f) for f in self.findings],
        }
        (out / "findings.json").write_text(json.dumps(jsonable(data), indent=2,
                                                      ensure_ascii=False))
        return out

    def describe(self, f: Finding) -> dict:
        t, table = f.test.row(), f.table or self.table
        places = {k: _in_units(table, f.test.running, t[k]) for k in PLACES}
        return {
            "headline": f.headline, "clear": f.test.clear,
            "grade": f.grade if f.test.clear else NONE, "about_the_table": f.news,
            "sentence": f.sentence,
            "assumption": f.assumption, "also": f.also,
            "test": {**t, **places, "scanned": _scanned(table, t)},
            "effect": asdict(f.effect), "held_out_effect": f.evidence.get("held_out_effect"),
            "checks": [asdict(c) for c in f.checks],
        }


# what a test says about places along its axis
PLACES = ("cutoff", "cutoff_ci", "gap", "named", "between", "outside", "end")


@lru_cache(10_000)
def _day(x: float) -> str:
    return decimal_year_to_date(x).date().isoformat()


def _in_units(table: ColumnTable, running: str, x):
    """A place on the scale that is scanned, or several of them, as the table has it: 20,000 and
    not 4.3, the day and not 2015.4959."""
    how = table[running].transform if running in table else None
    if how not in ("date", "log10") or x is None:
        return x
    if isinstance(x, (tuple, list)):
        return type(x)(_in_units(table, running, q) for q in x)
    return natural(table[running], x) if how == "log10" else _day(x) if np.isfinite(x) else x


def _scale(table: ColumnTable, running: str) -> str:
    """What the scanned numbers along this column are."""
    how = table[running].transform if running in table else None
    return {"date": "decimal years", "log10": f"log10 of {running}"}.get(how, "as in the table")


def _scanned(table: ColumnTable, t: dict) -> dict:
    return {"scale": _scale(table, t["running"]), **{k: t[k] for k in PLACES}}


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


@contextlib.contextmanager
def _said_in(argument: str):
    """An error in here is about what the caller said in this argument."""
    try:
        yield
    except ValueError as exc:
        raise WrongName(argument, str(exc)) from exc


def _start(table: ColumnTable) -> None:
    global _TABLE
    _TABLE = table


def _work(args):
    """One unit of work. A failed computation costs its own answer, not the whole sweep."""
    what, item, rng, more = args
    with _one_thread():
        try:
            if what == "examine":
                return examine(_TABLE, item, rng, rule=more[0], treatment=more[1])
            return run_job(_TABLE, item, rng, replicas=more)
        except (ArithmeticError, ValueError, np.linalg.LinAlgError) as e:
            why = str(e) if isinstance(e, TooLittle) else (
                f"computation failed: {type(e).__name__}: {e}")
            return why if what == "examine" else failed_tests(item, why)


def _map(table: ColumnTable, tasks: list, workers: int) -> list:
    if workers <= 1 or len(tasks) < 2:
        _start(table)
        return [_work(t) for t in tasks]
    with ProcessPoolExecutor(min(workers, len(tasks)), initializer=_start,
                             initargs=(table,)) as pool:
        return list(pool.map(_work, tasks, chunksize=max(1, len(tasks) // (16 * workers))))


def _turn(j: Job) -> int:
    """What happens inside groups, and what amounts do, is asked last."""
    return 1 + LATER.index(j.design) if j.design in LATER else 0


def _ask(table, jobs: list[Job], rng, replicas: int, workers: int) -> list[list[Test]]:
    """The answers to every job. The last ones have generators of their own (``LATER``), so that
    the other answers are the same with and without these questions."""
    parts = [(i, replace(j, targets=j.targets[k: k + size]))
             for i, j in sorted(enumerate(jobs), key=lambda job: _turn(job[1]))
             for size in [CHUNK.get(j.design, 12)] for k in range(0, len(j.targets), size)]
    inside = sum(j.design in LATER for _, j in parts)
    rngs = rng.spawn(len(parts) - inside)
    rngs += (rngs[0] if rngs else rng).spawn(inside)
    tasks = [("job", j, g, replicas) for (_, j), g in zip(parts, rngs)]
    out: list[list[Test]] = [[] for _ in jobs]
    for (i, _), done in zip(parts, _map(table, tasks, workers)):
        out[i] += done
    return out


def _run(table, jobs: list[Job], rng, replicas: int, workers: int) -> list[Test]:
    """All answers in one list, the late ones at its end."""
    answers = _ask(table, jobs, rng, replicas, workers)
    return [t for _, some in sorted(zip(jobs, answers), key=lambda a: _turn(a[0])) for t in some]


# ---------------------------------------------------------------------------------------
# the sweep
# ---------------------------------------------------------------------------------------


def _of_rules(t: Test) -> str:
    return "rows" if t.design == "density" else "rule"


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
    return both_or_none([replace(t, q_value=float(v), level=level) for t, v in zip(tests, q)])


def _asked_again(tests: list[Test], searched: list[Test], level: float) -> list[Test]:
    """Correct what is asked about other rows than all: those without something known by now.

    What the first search has found is one question there: is it still a break? The rest is a
    search of its own. So whether a level is higher from July on once the rush of September is left
    out does not pay for a look at all other dates. It is never surer than it was at first."""
    found: dict[tuple, list[Test]] = {}
    for t in searched:
        if t.clear and t.between is None:
            found.setdefault((series_of(t), t.kind), []).append(t)

    def first(t: Test) -> float:
        """How sure the first search was of this break, if it has seen it."""
        return min((o.q_value for o in found.get((series_of(t), t.kind), ())
                    if not beyond(t, o) and (same_spell(t, o) if t.kind == SPELL else
                                             o.cutoff_ci[0] <= t.cutoff <= o.cutoff_ci[1])),
                   default=float("nan"))

    sure = [first(t) if rows_of(t) != (None, ()) else float("nan") for t in tests]
    known = {id(t) for t, q in zip(tests, sure) if np.isfinite(q)}
    out = _with_q(tests, lambda t: "found" if id(t) in known else "further", level)
    return [replace(t, q_value=float(np.fmax(t.q_value, q))) for t, q in zip(out, sure)]


def _one_part_each(table: ColumnTable, events: list[Event]) -> tuple[list[Event], list[str]]:
    """Where all parts of a whole change at one date, that is one event: what one of them gains the
    others lose. Its clearest part tells it. Also says so in words."""
    parts = [(e, m) for e in events for m in e.members if m.design == "did" and m.clear and
             m.target in table and not e.given and not e.rule and
             whole(table, m.running, table[m.group].source, table[m.target]) is not None]
    gone: dict[int, Test] = {}
    for _, m in parts:
        first = min((o for _, o in parts if (o.running, o.target) == (m.running, m.target)
                     and table[o.group].source == table[m.group].source and _near(o, m)),
                    key=lambda o: o.p_value)
        if first.group != m.group:
            gone[id(m)] = first
    left = []
    for e in events:
        members = [m for m in e.members if id(m) not in gone]
        if members:
            e.members, e.lead = members, e.lead if id(e.lead) not in gone else min(
                members, key=lambda m: m.p_value)
            left.append(e)
    others: dict[tuple[str, str], int] = {}
    for first in gone.values():
        key = first.target, called(table[first.group])
        others[key] = others.get(key, 0) + 1
    return left, [f"{_count(n, 'other part changes', 'other parts change')} at the same time as "
                  f"{target} for {who}, because all parts add up to the same: only listed in "
                  "tests.csv" for (target, who), n in others.items()]


def _one_story_per_series(hits: list[Test], known: list[Test]) -> list[Test]:
    """Keep what describes every series best (``best_story``): a jump also looks a bit like a bend
    nearby. Where something is ``known`` it goes first; what else there is turns up when the
    search looks beside it."""
    taken = {series_of(t) for t in known}
    return [t for key, mine in clearest(hits).items() if key not in taken for t in mine]


def _told_by_a_pile(t: Test, hits: list[Test]) -> bool:
    """A pile of rows has an edge, so their number also jumps there."""
    return (t.design, t.kind) == ("density", "jump") and any(
        p.kind == "pile" and _same_place(p, t) for p in hits)


def _near(a: Test, b: Test) -> bool:
    return (a.cutoff_ci[0] <= b.cutoff <= a.cutoff_ci[1]
            or b.cutoff_ci[0] <= a.cutoff <= b.cutoff_ci[1])


def _same_place(a: Test, b: Test) -> bool:
    """All that happens at a feast is one story, whichever group of rows tells it."""
    near = same_spell if SPELL in (a.kind, b.kind) else _near
    return near(a, b) and (a.design, a.running) == (b.design, b.running) and (
        a.group == b.group or a.design == "feast")


def _same_break(a: Test, b: Test) -> bool:
    return a.target == b.target and _same_place(a, b)


def _elsewhere(tests: list[Test], searched: list[Test]) -> set[int]:
    """Which tests at a point fixed in advance only feel a clearer break somewhere else?

    Next to a jump at 70 no smooth curve fits, so a bend at 50 helps too. The free search among
    the same rows says where the breaks of that series really are. Whether a lasting change is one
    that ended is asked by ``ended_again``.
    """
    free: dict[tuple, list[Test]] = {}
    for t in searched:
        if np.isfinite(t.gain):
            free.setdefault((t.design, *series_of(t)), []).append(t)
    out = set()
    for i, t in enumerate(tests):
        clearer = [o for o in free.get((t.design, *series_of(t)), ())
                   if o.gain > t.gain + CLEARER and not beyond(t, o) and (
                       SPELL not in (t.kind, o.kind) or t.kind == SPELL)]
        alone = [o for o in clearer if rows_of(o) == rows_of(t)]
        if alone and not _same_place(max(alone, key=lambda o: o.gain), t) and not any(
                _same_place(o, t) for o in clearer if rows_of(o) != rows_of(t)):  # one of a pair
            out.add(i)
    return out


def _says_it_better(table: ColumnTable, o: Test, t: Test) -> bool:
    """A grant for one year, and whether there has been one so far, are two columns for one
    treatment (``Variable.once``). The second says it better if its effect stays, and the first if
    hardly anything is left after that year. Is ``o`` the better one, and ``t`` the other?"""
    if not o.design == t.design == "policy" or (o.target, o.running, o.unit) != (
            t.target, t.running, t.unit):
        return False
    if table[o.group].once == t.group:
        return t.adoption.fades
    return table[t.group].once == o.group and not o.adoption.fades


def _events(hits: list[Test], known: Sequence[Event] = ()) -> list[Event]:
    """Merge breaks at the same place, with those of ``known`` events too; the strongest leads."""
    events = list(known)
    for t in sorted(hits, key=lambda t: t.p_value):
        home = next((e for e in events if e.lead.label == t.label and _same_place(e.lead, t)), None)
        if home is None:
            events.append(Event(t, [t]))
        else:
            home.members.append(t)
    return events


def _of_all_rows(t: Test) -> bool:
    return t.group is None and not t.target.startswith(f"{ROWS}: ")


def _same_question(a: Test, b: Test) -> bool:
    """Do two tests ask the same about one series, wherever they look?"""
    return (a.design, a.running, a.group, a.kind == SPELL) == (
        b.design, b.running, b.group, b.kind == SPELL)


def _question(t: Test) -> tuple:
    """What was asked: a rule or a person can fix several places under one name."""
    place = None if t.label is None or np.isnan(t.cutoff) else t.cutoff
    return t.design, t.running, t.group, t.target, t.label, place


def _answers_of_no(
    table: ColumnTable, tests: list[Test], events: list[Event], most: int, rng
) -> list[Event]:
    """The places at which something was asked and nothing is there, unless one of the ``events``
    answers the same question: a series that jumps need not bend as well.

    Nobody has to ask further about them, so nothing is looked up, renamed or merged for them.
    Only units that moved together are turned into a group, the clearest ``most`` of them."""
    said = {_question(t) for e in events for t in e.members}
    units = [t for t in tests if t.design == "subset" and t.moved and not t.clear]
    cuts = [t for t in tests if t.design == "corner" and np.isfinite(t.cutoff) and not t.clear]
    tests = [*(t for t in tests if t.design not in ("subset", "corner")),
             *made_groups(table, sorted(cuts, key=lambda t: t.p_value)[:most]),
             *_as_groups(table, sorted(units, key=lambda t: t.p_value)[:most], rng)]
    best: dict[tuple, Test] = {}
    for t in sorted((t for t in tests if np.isfinite(t.p_value)), key=lambda t: t.p_value):
        if not t.clear and _question(t) not in said:
            best.setdefault(_question(t), t)
    return _events(list(best.values()))


def _rule_points(rel: Relations, table: ColumnTable) -> dict[tuple[str, float], tuple[str, ...]]:
    """(running variable, cutoff) -> columns that switch there, for every assignment rule.

    An amount that starts to rise where a yes/no column switches has its corner there, and that is
    one place. But two lines cross at the corner, so rounding has moved it a little, and it may be
    at either end of the gap between the last row without and the first one with it."""
    def span(r: Variable, column: str, c: float) -> tuple[float, float]:
        if (r.key, column) not in rel.schedules:
            below = r.values[r.values < c]
            return float(below.max()) if below.size else c, c
        known = 10**c if r.transform == "log10" else c
        slack = corner_slack(raw(r), raw(table[column]), known, exact=r.kind == "time")
        if r.transform == "log10":
            slack /= known * np.log(10)
        return c - slack, c + slack

    spans = {(running, column, c): span(table[running], column, c)
             for (running, column), steps in rel.rules.items() for c in steps}
    switch_first = sorted(spans.items(), key=lambda q: q[0][:2] in rel.schedules)
    at: dict[tuple[str, float], tuple[str, ...]] = {}
    for (running, column, c), (low, high) in spans.items():
        if (running, column) in rel.schedules:
            c = next(o for (r, _, o), (a, b) in switch_first
                     if r == running and a <= high and low <= b)
        at[running, c] = (*at.get((running, c), ()), column)
    return at


def _other_side(table: ColumnTable, running: str, a: object, b: object) -> np.ndarray | None:
    """The values of the axis whose rows are on different sides of two places, or that are in only
    one of two stretches. None for a place and a stretch."""
    a, b = (c if isinstance(c, tuple) else (c,) for c in (a, b))
    x = table[running].values
    return None if len(a) != len(b) else np.unique(np.concatenate([
        x[(x >= min(c)) & (x < max(c))] for c in zip(a, b)]))


def _named_beside(table: ColumnTable, running: str, here: object, known: Sequence[tuple],
                  switches: Sequence[tuple]) -> str | None:
    """The label of a place that somebody named right beside the switch of a column and that means
    this switch: 60 for "more than 60", or a date that is a few days off.

    Each has to be the nearest to the other. Two places that somebody named are two, and so are
    a pension from 60 on and free travel from 65 on."""
    def off(a: object, b: object) -> float:
        return float(np.max(np.abs(np.subtract(a, b))))

    named = [(c, label) for k, c, label in known if k == running
             and isinstance(c, tuple) == isinstance(here, tuple)]
    c, label = min(named, key=lambda q: off(q[0], here), default=(None, None))
    if c is None or any(r == running and isinstance(o, tuple) == isinstance(c, tuple) and
                        off(o, c) < off(here, c) for r, o, _ in switches):
        return None
    other = _other_side(table, running, here, c)
    if not other.size:
        return None  # it is the same place
    near = off(here, c) <= A_WEEK if table[running].kind == "time" else (other == c).all()
    return label if near else None


def _ask_at(table: ColumnTable, t: Test, rng, replicas: int = 199, **other) -> Test:
    """``t`` asked once more at one point: of other rows, or for another group."""
    job = Job(**{**dict(design=t.design, running=t.running, targets=(t.target,), group=t.group,
                        unit=t.unit, label=t.label, between=t.between, outside=t.outside,
                        **place(t)), **other})
    return next(a for a in run_job(table, job, rng, replicas=replicas) if a.kind == t.kind)


def _still(table: ColumnTable, t: Test, rng, **other) -> Test:
    """``t`` asked once more of other rows, where the answer is whether it is still there. Close to
    the limit of 0.05 it takes more than a hundred random series to tell: else it hangs on luck."""
    own = rng.spawn(1)[0]
    again = _ask_at(table, t, own, 99, **other)
    return _ask_at(table, t, own, 999, **other) if 0.015 < again.p_value < 0.15 else again


def _found_by(t: Test, again: Test, **its: object) -> Test:
    """The break of ``t`` as other rows show it. The evidence stays that of the search."""
    return replace(again, p_value=t.p_value, q_value=t.q_value, level=t.level, named=t.named, **its)


def _width(table: ColumnTable, t: Test) -> float:
    """How far around its cutoff the break of a group is measured."""
    table = part_of(table, t)
    y = np.where(table[t.group].values == 1, table[t.target].values, np.nan)
    return pick_bandwidth(table[t.running].values, y, t.cutoff, t.kind)


def _doubt(table: ColumnTable, t: Test, c: float) -> float:
    """What speaks against a break of this group at ``c``: who is in the group changes there, or
    the others break as well."""
    r, y, g = (part_of(table, t)[k].values for k in (t.running, t.target, t.group))
    fits = [local_fit(r, v, c, t.kind) for v in (g, np.where(g == 0, y, np.nan))]
    return sum((f.estimate / f.se) ** 2 for f in fits if f.se > 0)


def _turned(table: ColumnTable, t: Test, groups: set[str], rng) -> Test:
    """When more women are treated from c on, more of the treated are women. That is one fact,
    and is told in the way that leaves less doubt. The place is that of a search in the other
    group, the evidence that of the first search. Where somebody named c after the treatment, it is
    the former that happens there."""
    y, g = table[t.target], table[t.group]
    member = next((v for v in table.variables if (v.source, v.transform) == (g.source, "flag")),
                  None)
    best, least, width = t, _doubt(table, t, t.cutoff), _width(table, t)
    both = member is not None and y.transform == "flag" and t.label not in (y.key, y.source)
    for side in table.sides(y) if both else ():
        twin = replace(t, target=member.key, group=side.key)
        if side.key in groups and (doubt := _doubt(table, twin, t.cutoff)) < least:
            again = _ask_at(table, twin, rng, at=None if t.label is None else t.cutoff)
            if again.p_value <= 0.05 and abs(again.cutoff - t.cutoff) <= width:
                best, least = _found_by(t, again), doubt
    return best


def _with_like_groups(table: ColumnTable, t: Test, rng) -> Test:
    """The break of one group as that of all groups of its column that break there alike, each
    of them visibly, if others stay as they are. It is dated anew among all of their rows."""
    table = part_of(table, t)
    g, r, v, width = table[t.group], table[t.running], table[t.target], _width(table, t)
    labels = table.labels(g.source)
    m = movers(r.values, v.values, labels, t.cutoff, t.kind, width, rng, serial=False) if (
        g.source in table.categories and np.isfinite(width)) else None
    if m is None or m.p_value > 0.01 or g.level not in m.moved:
        return t
    others = [k for k in (*m.moved, *m.still) if k != g.level]
    alike = [k for k in m.moved if k == g.level or _ask_at(
        table, t, rng, group=table.group(g.source, [k], []).key).p_value <= 0.01 / len(others)]
    if len(alike) == 1:
        return t
    again = _ask_at(table, t, rng, at=None if t.label is None else t.cutoff,
                    group=table.group(g.source, alike, [k for k in others if k not in alike]).key)
    return _found_by(t, again) if again.p_value <= 0.05 and _near(again, t) else t


def _told_by_all(t: Test, events: list[Event]) -> bool:
    """Is a break of all rows known in the same variable? Every group shows that one too, and at
    other places a little of it: a jump looks like a bend further on."""
    return any((m.running, m.target) == (t.running, t.target)
               for e in events if e.lead.design == "rd" for m in e.members)


def _its_own(table: ColumnTable, t: Test, events: list[Event], tried: int, rng) -> bool | None:
    """Does a break belong to the group in which it was found? None if nobody can tell.

    What all rows do cancels in the difference between the group and the others, which has to
    break there. The group moved most of all that were ``tried``, and pays for each of them."""
    apart = tried * _ask_at(table, t, rng, design="did").p_value <= 0.05
    alone = only_there(part_of(table, t), t, rng)[0].passed and apart
    return False if alone is None and _told_by_all(t, events) else alone


def _whose(
    table: ColumnTable, events: list[Event], groups: set[str], rng, known=(),
) -> tuple[list[Event], list[Test]]:
    """Does a break that was found in one group belong to it, to several, or to all rows?

    Unless the group clearly breaks alone, the break belongs to all rows if the ordinary search
    found one, or if the other rows show it by themselves. Also returns those breaks. The groups
    in ``known``, with their axis, were not searched for: a rule names them."""
    found = [e for e in events if e.lead.design == "within"]
    given = {e.lead.label: e.given for e in found}
    rules = [(e.lead, e.rule) for e in found if e.rule]
    events = [e for e in events if e.lead.design != "within"]
    own, common = [], []
    for t in sorted((t for e in found for t in e.members), key=lambda t: t.p_value):
        t = _turned(table, t, groups, rng.spawn(1)[0])
        t = _with_like_groups(table, t, rng.spawn(1)[0])
        if any(_a_part_of(table, t, o) for o in own):
            continue
        tried = 1 if any(k[:2] == (t.running, t.group) for k in known) else len(groups)
        if _its_own(table, t, events, tried, rng.spawn(1)[0]) is not False:
            own.append(t)
            continue
        if not _told_by_all(t, events):
            again = _ask_at(table, t, rng.spawn(1)[0], design="rd", group=None)
            if not again.p_value <= 0.05 or _gone_without(table, again, t, rng):
                own.append(t)
                continue
            events = _events([_found_by(t, again, cutoff_ci=t.cutoff_ci, gap=t.gap,
                                        p_sharp=max(t.p_sharp, again.p_sharp))], events)
        common.append(t)
    events += _events(own)
    for e in events:
        e.given = e.given or given.get(e.lead.label, "")
        e.rule = e.rule or next((rule for t, rule in rules if _same_place(t, e.lead)), ())
    return events, common


def _a_part_of(table: ColumnTable, t: Test, o: Test) -> bool:
    """Is a break of one group told already, as that of several groups which it belongs to?"""
    mine, theirs = (table[k].values == 1 for k in (t.group, o.group))
    return t.target == o.target and t.running == o.running and _near(t, o) and (
        (mine & theirs).sum() >= 0.95 * mine.sum())


def _inside(table: ColumnTable, e: Event, part: ColumnTable, rel: Relations) -> list[Job]:
    """Every other column at the cutoff of a break in one group, among the rows of that group,
    but not the column that says who is in it.

    A column that switches there exactly is a rule. It fixes the cutoff, for the columns
    that were found by the search as well."""
    t, points = e.lead, _rule_points(rel, part)
    near = [c for r, c in points if r == t.running and
            min(t.cutoff_ci[0], t.gap[0]) <= c <= max(t.cutoff_ci[1], t.gap[1])]
    taken = {table[m.target].source for m in e.members}
    if near:
        c = min(near, key=lambda c: abs(c - t.cutoff))
        x, e.rule, taken = part[t.running].values, points[t.running, c], set()
        t = e.lead = replace(t, cutoff=float(x[x >= c].min()), label=" and ".join(e.rule[:3]))
    return [replace(j, design="within", group=t.group,
                    targets=tuple(k for k in j.targets if table[k].source not in {
                        *taken, table[t.group].source}))
            for j in plan(part, rel=rel, designs=["rd"],
                          at=[(t.running, t.cutoff, t.label or t.target)])]


def _gone_without(table: ColumnTable, m: Test, o: Test, rng) -> bool:
    """Is a break among all rows gone without those of the group that ``o`` is about?"""
    rest = table.blank(m.target, _leavers(table, o))
    return not _still(rest, m, rng).p_value <= 0.05


def _left_alone(table: ColumnTable, o: Test) -> np.ndarray:
    """The rows that a break has not reached: 0 before it, 1 the same among those that it is about,
    2 after it among all others. -1 for the rest: a change seldom moves every row by the same
    amount, so they are a mixture. And where nobody can tell: so near to it that they may be on
    either side, or where a feast comes back every year."""
    out = np.full(table.n, -1)
    if o.design == "policy":  # every unit has a date of its own
        on, who = table[o.group].values, table.units[o.unit]
        out[on == 0] = np.isin(who, who[(on == 1) & (who >= 0)])[on == 0]
        return out
    if o.design == "feast" or o.running not in table or not np.isfinite(o.cutoff):
        return out
    x = table[o.running].values
    first, last = min(o.cutoff, o.cutoff_ci[0], o.gap[0]), max(o.cutoff, o.cutoff_ci[1], o.gap[1])
    before, after = (x <= first) & (x < o.cutoff), x >= last
    if o.kind == SPELL:  # its end is as uncertain as its beginning
        before |= x >= o.end + (last - o.cutoff)
        after &= (x <= o.end - (o.cutoff - first)) & (x < o.end)
    out[before] = 0
    if o.group is not None:
        g = table[o.group].values
        out[before & (g == 1)] = 1
        out[after & (g == 0)] = 2
    return out


def _seen_apart(table: ColumnTable, t: Test, others: list[Test], rng) -> np.ndarray | None:
    """The rows that show a break although none of the others has reached them, so that it is no
    image of these; None if there are none. Where the others bend a series, its straight course is
    taken out first. Rows that were chosen by the very values that are asked for a break have one
    at the edge of that choice, so then nobody can tell."""
    if table[t.target].source in {
            table[k].source for o in others for k in (o.running, o.group) if k in table}:
        return None
    x, y = table[t.running].values, table[t.target].values
    sides = np.array([_left_alone(table, o) for o in others])
    use = (sides >= 0).all(axis=0) & np.isfinite(x) & np.isfinite(y)
    part = np.unique(sides, axis=1, return_inverse=True)[1].ravel()
    mine = use if t.group is None else use & (table[t.group].values == 1)
    left, right = (np.bincount(part[mine & s], minlength=part.max() + 1)
                   for s in (x < t.cutoff, x >= t.cutoff))
    few = np.minimum(left, right)
    found = [k for k in np.argsort(-few, kind="stable")[:4] if few[k] >= MIN_SIDE]
    way = local_fit(x[mine], y[mine], t.cutoff, t.kind).estimate
    course = [table[o.running].values for o in others if o.kind == "kink"]
    for k in found:
        here = use & (part == k)
        apart = table.blank(t.target, ~here)
        if course:
            z = np.column_stack([np.ones(int(here.sum())), *(v[here] for v in course)])
            rest = np.full(y.size, np.nan)
            rest[here] = y[here] - z @ np.linalg.lstsq(z, y[here], rcond=None)[0]
            apart = table.with_values(t.target, rest, kind="numeric")
        again = _ask_at(apart, t, rng.spawn(1)[0], 999)
        v, now = apart[t.target].values, here & mine
        if again.p_value * len(found) <= 0.01 and way * local_fit(
                x[now], v[now], t.cutoff, t.kind).estimate > 0:
            return here
    return None


def _without_mirrors(table: ColumnTable, events: list[Event], rng) -> tuple[list[Event], int]:
    """Drop breaks that only show another one from behind.

    When y jumps at x = c, then along y the share of rows with x > c jumps too,
    and so does everything else that changed at c. Such a break runs along a
    variable that a clearer event changed, towards a variable of that same event.
    Nothing moves time, so breaks along time are never mirrors. The mirror of a break
    in one group is found among all rows too, and is gone without that group.

    An image takes rows from both sides of what it shows. So a break stays if the rows that the
    other one left alone have it too: a bonus from 50 sales on, in a firm where sales and pay went
    up one day, and had one before.

    A group is no group to compare in if another event changed who is in it.
    """
    def moved(e: Event) -> set[str]:
        return {table[k].source for k in (*e.rule, *(t.target for t in e.members)) if k in table}

    def axes(e: Event) -> set[str]:
        made = [table[k].source for k in parents(table[e.lead.running]) if k in table]
        return {*made, *(table[k].source for k in (e.lead.running, e.lead.group) if k is not None)}

    def mirrors(e: Event, o: Event) -> bool:
        """Is ``e`` the image of ``o``?"""
        axis = table[e.lead.running].source
        if o is e or axis not in moved(o) or not moved(e) <= axes(o) | moved(o):
            return False
        if table[o.lead.running].kind == "time":
            return True
        if {e.lead.design, o.lead.design} == {"rd", "within"}:
            one, all_ = (e, o) if e.lead.design == "within" else (o, e)
            g = table[one.lead.group]  # rows near the break of all rows are no group of their own
            near = isinstance(g, Cut) and g.source in axes(all_) | moved(all_)
            if not near and axes(one) & moved(all_) and _gone_without(
                    table, all_.lead, one.lead, rng):
                return e is all_
            if cut_by_search(table, one.lead.group) and g.source != table[all_.lead.running].source:
                return e is one  # what all rows show is told about all rows, unless it is the edge
        return o.lead.p_value < e.lead.p_value

    def changed_by(e: Event, o: Event) -> bool:
        """Did ``o`` change who is in the group of ``e``?"""
        if not (o is not e and o.lead.running == e.lead.running and _near(o.lead, e.lead)
                and table[e.lead.group].source in moved(o)):
            return False
        if o.lead.design == "within" and table[o.lead.group].source in moved(e):
            c = o.lead.cutoff
            return _doubt(table, o.lead, c) < _doubt(table, e.lead, c)
        return o.lead.p_value < e.lead.p_value

    keep: list[Event] = []
    for e in events:
        pair = {e.lead.target, e.lead.group}
        if e.lead.design == "waves" and any(
                o.lead.design == "waves" and {o.lead.target, o.lead.group} == pair for o in keep):
            continue  # more women among the married, more married among the women
        if e.lead.design == "within" and any(changed_by(e, o) for o in events):
            continue
        if e.lead.design in ALONG and e.lead.label is None and (
                images := [o.lead for o in events if mirrors(e, o)]):
            if (rows := _seen_apart(table, e.lead, images, rng)) is None:
                continue
            e.beside = rows, images
        keep.append(e)
    return keep, len(events) - len(keep)


def _as_groups(table: ColumnTable, hits: list[Test], rng) -> list[Test]:
    """Units that changed together become one group, compared with all that never changed; the rows
    of a group are counted. The date is that of the group's own test, if it finds a break there.
    Units that a column names are told under that name, give or take one in five."""
    def named(t: Test, o: Test) -> bool:
        if o.design != "did" or o.target != t.target or not _near(t, o):
            return False
        mine, theirs = (
            np.isin(table.labels(t.unit).astype(str), t.moved),
            table[o.group].values == 1,
        )
        return (mine & theirs).sum() >= 0.8 * (mine | theirs).sum()

    out = []
    for t in hits:
        if t.design != "subset":
            out.append(t)
            continue
        if any(named(t, o) for o in hits):
            continue
        names = {str(v) for v in table.labels(t.unit) if v is not None} - {*t.moved}
        away = {u for o in hits if o.design == "subset" and (o.running, o.unit, o.target) == (
            t.running, t.unit, t.target) for u in (*o.moved, *o.without)} - {*t.moved}
        if len(names - away) < 2:  # hardly anybody never changed
            away = {*t.without}
        sides = sorted(t.moved), sorted(names - away)
        group = table.group(t.unit, *sides)
        if t.target != ROWS and stays(table[t.target].values[group.values == 1]):
            group = table.group(t.unit, *sides[::-1])  # nothing happens there, but elsewhere
        what = ("arrivals", t.running, (f"{ROWS}: {group.key}",)) if t.target == ROWS else (
            "did", t.running, (t.target,), group.key)
        free, fixed = (run_job(table, Job(*what, at=c), rng.spawn(1)[0], replicas=199)
                       for c in (None, t.cutoff))
        brief = next(a for a in free if a.kind == SPELL)
        free, fixed = (next(a for a in some if a.kind == "jump") for some in (free, fixed))
        near = free.cutoff_ci[0] <= t.cutoff_ci[1] and t.cutoff_ci[0] <= free.cutoff_ci[1]
        found = free if near and free.p_value <= 0.05 else replace(fixed, cutoff_ci=t.cutoff_ci)
        if brief.p_value <= 0.05 and ended_again([replace(found, p_value=0.0)], [brief]):
            found = brief  # they changed together, and it ended again
        out.append(_found_by(t, found, without=tuple(sorted(away))))
    return out


def _movers_of(table: ColumnTable, t: Test, rng) -> Variable | None:
    """The groups that moved in this break, if others did not."""
    table = part_of(table, t)
    r, v = table[t.running], table.along(t.running, t.target)
    if t.group is None:
        columns = [k for k in table.grouping() if k not in (r.source, v.source)]
    else:
        columns = [k for k in (table[t.group].source,) if k in table.units]
    mine = np.ones(table.n, dtype=bool) if t.group is None else table[t.group].values == 1
    ok = mine & np.isfinite(r.values) & np.isfinite(v.values)
    b = bin_series(r.values[ok], split=at_once(t), periods=table.periods(r.key))
    end = t.end if t.kind == SPELL else np.inf
    width = pick_width(Course.of(b, v.values[ok], t.cutoff, end), t.rho) if t.kind == SPELL else \
        pick_bandwidth(b.center, b.mean(v.values[ok]), t.cutoff, t.kind, weight=b.count, rho=t.rho)
    # units that are known to have changed at another date belong to neither side
    labels = {k: table.labels(k) for k in columns}
    if t.without:
        labels = {k: np.where(np.isin(u.astype(str), t.without), None, u)
                  for k, u in labels.items()}
    found = [(m.p_value, k, m) for k in columns if np.isfinite(width) for m in [
        movers(r.values, v.values, labels[k], t.cutoff, t.kind, width, rng, rho=t.rho, end=end)]
        if m is not None and m.p_value <= 0.01 / len(columns)]
    if not found and t.group is None:  # too few rows near the date: look at the whole course
        found = [(m.p_value, k, m) for k in columns for m in [
            apart(r.values, v.values, labels[k], t.cutoff, t.kind, rho=t.rho,
                  panel=table.periods(r.key), end=end)]
            if m is not None and m.p_value <= 0.05 / len(columns)]
    if not found:
        return None
    # the p-values have a floor: among columns that are equally clear the one with the fewest names
    # says it best, "product = bread" and not the 24 rows of every town that sell it
    _, column, m = min(found, key=lambda f: (f[0], len(f[2].moved) + len(f[2].still)))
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
        again = _ask_at(table, m, rng.spawn(1)[0], design="did", group=group.key, **place(t))
        # the gap of one group to the only other one is the same from both sides, up to rounding
        least = t.gain - 1e-9 * abs(t.gain)
        if t.group is not None and m is t and not again.gain >= least:
            return []
        if again.p_value <= 0.05:
            named.append(_found_by(m, again, cutoff_ci=m.cutoff_ci, gap=m.gap, without=t.without))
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
    have moved for the same groups: each is asked by itself. Of units that the search has put
    together none is lost again to a look at a few periods: it has weighed every set of them
    over the whole course, if only for changes that last. Nor does a break of all rows need such a
    look if the search has found a group without which nothing of it is left.
    """
    def found_already(t: Test) -> Variable | None:
        theirs = [] if t.group is not None else [
            m for o in events for m in o.members if m.design == "did" and m.target == t.target
            and m.running == t.running and m.kind == t.kind and _same_time(m, t)]
        # the fewest names first
        theirs.sort(key=lambda m: (len(table[m.group].members), m.p_value))
        return next((table[m.group] for m in theirs[:5] if _gone_without(table, t, m, rng)), None)

    out: list[Event] = []
    todo = list(events)
    while todo:
        e = todo.pop(0)
        t = e.lead
        if t.design not in ("its", "did"):
            out.append(e)
            continue
        named = _against_the_rest(table, e, found_already(t) or _movers_of(table, t, rng), rng)
        if named and t.group and t.kind != SPELL and len(table[t.group].members) > 1 and not np.any(
                _leavers(table, named[0]) & ~_leavers(table, t)):
            named = []
        kept = {m.target for m in named}
        if named:
            named.sort(key=lambda m: m.p_value)
            out.append(Event(named[0], named, e.rule, given=e.given))
            if t.group is not None and _moved_as_well(table, t, named[0], rng):
                out.append(e)
                continue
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
            _same_place(o.lead, t) or bool(o.rule) != bool(e.rule) and _same_question(o.lead, t)
            and abs(o.lead.cutoff - t.cutoff) <= A_WEEK)), None)
        if home is None:
            merged.append(e)
        else:
            home.members += e.members
            home.given, home.rule = home.given or e.given, home.rule or e.rule
            if home.lead.between is None and t.between is not None and home.lead.target == t.target:
                home.lead = t  # it knows about the next break of this series
    return merged


def _moved_as_well(table: ColumnTable, t: Test, o: Test, rng) -> bool:
    """Is the break of a group still there without the rows of another one that moved more? Next to
    that one any group may seem to go the opposite way, so this has to be clear for all of them."""
    theirs = _leavers(table, o)
    if (_leavers(table, t) & theirs).any() or not (~theirs & (table[t.group].values == 0)).any():
        return False
    groups = {*table.labels(table[t.group].source).tolist()} - {None}
    return bool(_ask_at(table.blank(t.target, theirs), t, rng.spawn(1)[0]).p_value
                <= 0.05 / max(len(groups), 1))


def _leavers(table: ColumnTable, t: Test) -> np.ndarray:
    """Rows of the group, or of the adopting units, that left the common path."""
    if t.design == "dose":
        return np.isin(table.units[t.unit], t.adoption.trajectories["treated_units"])
    on = table[t.group].values == 1
    if t.design == "policy":
        ids = table.units[t.unit]
        on = np.isin(ids, np.unique(ids[on & (ids >= 0)]))
    return on


def _of_a_group(table: ColumnTable, m: Test, kept: list[Event], rng) -> bool:
    """Is a break among all rows only that of one group, there or a little further on?"""
    for o in kept:
        if o.lead.design == "within" and o.lead.running == m.running and (
                m.target in {*o.rule, *(t.target for t in o.members)}):
            if _near(o.lead, m) or _gone_without(table, m, o.lead, rng):
                return True
    return False


def _same_time(a: Test, b: Test) -> bool:
    if SPELL in (a.kind, b.kind):
        return same_spell(a, b)
    return a.cutoff_ci[0] <= b.cutoff_ci[1] and b.cutoff_ci[0] <= a.cutoff_ci[1]


def _told_by(table: ColumnTable, t: Test, e: Event, rng) -> bool:
    """Is ``t``, the break of a part of the group of ``e``, told with it? A part has a second
    break of its own only if it shows among the rows on that side of the first, and without the
    time of what ended again for the whole group. The latter may be all that it was found by, so it
    has to be clear without it. Where the search has found it among just those rows, between two
    others of the same group perhaps, that is answered."""
    same = [m for m in e.members if m.target == t.target]
    if not same or any(_same_time(t, m) for m in (e.lead, *same)):
        return bool(same)
    if e.lead.design in LAWS and _by_law(table, t, same[0]):
        return True
    if t.design not in AGAIN:
        return False
    theirs = Known.by_series([replace(m, group=t.group) for m in same]).get(series_of(t), Known())
    part, out = theirs.rows_for(t)
    if (part, out) == (None, ()):
        return True
    (first, last), (a, b) = part or EVERYWHERE, t.between or EVERYWHERE
    if first <= a and b <= last and {*out} <= {*t.outside}:
        return False
    rows = max(first, a), min(last, b)
    return not _still(table, t, rng, between=None if rows == EVERYWHERE else rows,
                      outside=tuple(sorted({*out, *t.outside}))).p_value <= (0.01 if out else 0.05)


def _by_law(table: ColumnTable, t: Test, law: Test) -> bool:
    """Is the change of a group what a law did in its units, if in each at a date of its own? Then
    less than a third of it is left once the effect of the law is taken out."""
    if t.design != "did" or law.adoption is None:
        return False
    time, y, group = (table[k].values for k in (t.running, t.target, t.group))
    x, unit = table[law.group].values, table.units[law.unit]
    if law.design == "dose":  # how far every unit has moved the amount
        known = np.flatnonzero(np.isfinite(x) & np.isfinite(time) & (unit >= 0))
        known = known[np.argsort(time[known], kind="stable")]
        first = np.full(unit.max(initial=0) + 1, np.nan)
        first[unit[known[::-1]]] = x[known[::-1]]
        x = x - np.where(unit >= 0, first[unit], np.nan)

    def moved(y: np.ndarray) -> float:
        s = group_series(time, y, group, split=at_once(t), panel=table.periods(t.running))
        if s is None:
            return float("nan")
        there = (s.start >= t.cutoff) & (s.start < (t.end if t.kind == SPELL else np.inf))
        return float("nan") if there.all() or not there.any() else float(
            np.average(s.difference[there], weights=s.weights[there])
            - np.average(s.difference[~there], weights=s.weights[~there]))

    return abs(moved(y - law.adoption.estimate * x)) < abs(moved(y)) / 3


def _nearly_those_with(table: ColumnTable, t: Test, law: Test) -> bool:
    """Are units that the search put together those that got a law at that time, give or take one in
    five? Chance adds a few to them and leaves others out."""
    if t.design != "did" or law.design not in LAWS or not table[t.group].members or (
            not _same_time(t, law)):
        return False
    mine, theirs = _leavers(table, t), _leavers(table, law)
    return bool((mine & theirs).sum() >= 0.8 * (mine | theirs).sum())


def _clearest_first(table: ColumnTable, events: list[Event]) -> list[Event]:
    """Events in the order in which one may hide the next. The units that changed together may be
    those with a new law, or some of them. It says why they changed, so it comes before them,
    however clear they are; whether it is told depends on its own checks."""
    laws = {id(e): _leavers(table, e.lead) for e in events if e.lead.design in LAWS}
    p = {id(e): e.lead.p_value for e in events}
    still = {id(e): False for e in events}  # did the others move, and not this group?
    for e, o in combinations([e for e in events if e.lead.design == "did"], 2):
        if _from_both_sides(table, e.lead, o.lead):
            p[id(e)] = p[id(o)] = min(p[id(e)], p[id(o)])
            still[id(min((e, o), key=lambda e: _moved_itself(table, e.lead)))] = True
    for e in events:
        if e.lead.design != "did" or not laws:
            continue
        mine = _leavers(table, e.lead)
        for o in [o for o in events if id(o) in laws and o.lead.running == e.lead.running]:
            both, law = (mine & laws[id(o)]).sum(), laws[id(o)].sum()
            same = [m for m in o.members for t in e.members if m.target == t.target]
            if same and _nearly_those_with(table, e.lead, o.lead) or (
                    same and both >= 0.95 * mine.sum() and (
                    both >= 0.95 * law and _same_time(o.lead, e.lead)
                    or any(_by_law(table, e.lead, m) for m in same if m.target == e.lead.target))):
                p[id(o)] = min(p[id(o)], e.lead.p_value)
    return sorted(events, key=lambda e: (
        e.lead.design != "within", p[id(e)], still[id(e)], id(e) not in laws))


def _from_both_sides(table: ColumnTable, a: Test, b: Test) -> bool:
    """Is this one gap, seen from the one and from the other of two groups that are all there is?"""
    if (a.running, a.target, a.kind) != (b.running, b.target, b.kind) or not _same_time(a, b):
        return False
    both = table[a.group].values + table[b.group].values
    return bool(np.all(both[np.isfinite(both)] == 1))


def _moved_itself(table: ColumnTable, t: Test) -> float:
    """How far the units of a group are from where they were before the break, on average and
    beyond their own trend; of a bend, by how much that trend changed."""
    table = part_of(table, t)
    x, y = table[t.running].values, table.along(t.running, t.target).values
    ok = np.isfinite(x) & np.isfinite(y) & (table[t.group].values == 1)
    if table.periods(t.running):  # each unit counts as often, whichever periods it has
        y = y - pd.Series(np.where(ok, y, np.nan)).groupby(
            table.units[table.panel.unit]).transform("mean").to_numpy()
        ok &= np.isfinite(y)
    when, at = np.unique(x[ok], return_inverse=True)
    there = (when >= t.cutoff - 1e-9) & ~(when >= t.end - 1e-9)
    if when.size < 5 or there.all() or not there.any():
        return 0.0
    shape = np.column_stack([np.ones(when.size), when - when.mean(), there if t.kind != "kink" else
                             np.clip(when - t.cutoff, 0, None)])
    return float(abs(np.linalg.lstsq(
        shape, np.bincount(at, y[ok]) / np.bincount(at), rcond=None)[0][2]))


def _all_of(table: ColumnTable, part: np.ndarray, whole: np.ndarray, t: Test) -> bool:
    """Do these rows have all values of a larger group? What every product of a town repeats is
    known in the rows of one product only."""
    known = np.isfinite(table[t.target].values) & whole
    return bool((part & known).sum() >= 0.95 * known.sum())


def _without_shadows(table: ColumnTable, events: list[Event], rng) -> tuple[list[Event], int]:
    """Report the break of a group once, not again from every other point of view.

    When one group leaves the common path, all other groups move the opposite
    way relative to an average that contains it, its own subgroups move with it,
    and so does the total. So each break in time is tested once more at its own
    date, without the rows of the group whose break in the same variable is
    clearer, and it is kept only if it is still there. Of a group and its
    subgroup the larger one is reported, unless its break lives in the subgroup:
    one of four towns that is up by 40 lifts the average of the four by ten.
    Every variable that broke is judged by itself.

    The same holds along a measured variable. There the break of a group comes first, since it
    was found not to be one of all rows (``_whose``).
    """
    kept: list[Event] = []
    gone = 0
    for e in _clearest_first(table, events):
        t, drop = e.lead, False
        if t.design == "rd":
            left = [m for m in e.members if not _of_a_group(table, m, kept, rng)]
            if left and len(left) < len(e.members):
                e.lead, e.members = min(left, key=lambda m: m.p_value), left
            drop = not left
        if t.design in ("within", "its", "did", *LAWS):
            mine = np.ones(table.n, dtype=bool) if t.group is None else _leavers(table, t)
            for o in [o for o in kept if o.lead.design in ("within", "did", *LAWS)
                      and o.lead.running == t.running]:
                known = {m.target for m in o.members}
                if known.isdisjoint(m.target for m in e.members):
                    continue
                theirs = _leavers(table, o.lead)
                inside = (mine & theirs).sum()
                if t.group is not None and (inside >= 0.95 * mine.sum()  # a part of their group
                                            or _nearly_those_with(table, t, o.lead)):
                    left = [m for m in e.members if not _told_by(table, m, o, rng)]
                    mine_alone = [] if left or t.design != "did" or o.lead.design != "did" else [
                        m for m in e.members if not _all_of(table, mine, theirs, m) and any(
                            k.target == m.target and _gone_without(table, k, m, rng)
                            for k in o.members)]
                    if mine_alone:  # the rest of that group did nothing then
                        left, taken = mine_alone, {m.target for m in mine_alone}
                        own = [m for m in o.members if m.target not in taken]
                        if own:
                            o.lead, o.members = min(own, key=lambda m: m.p_value), own
                        else:
                            e.hides.append(o)
                            kept.remove(o)
                            gone += 1
                    elif not left and t.group != o.lead.group:
                        o.parts.append(t)
                else:
                    larger = t.group is not None and inside >= 0.95 * theirs.sum()

                    def lives(m: Test) -> bool:
                        """Is the break still there without their rows? It is not gone where
                        too little is left to tell, but it is where nobody else is left. Of two
                        laws the less clear one is asked again by ``_second_laws`` then."""
                        if m.target not in known:
                            return True
                        alone = m.group is not None and not np.any(
                            (table[m.group].values == 0) & ~theirs)
                        p = float("nan") if alone else _still(
                            table.blank(m.target, theirs), m, rng).p_value
                        both = m.design in LAWS and o.lead.design in LAWS
                        return p <= 0.05 or np.isnan(p) and not alone and not both

                    left = e.members if not larger and e.lead.target in known and lives(
                        e.lead) else [m for m in e.members if lives(m)]
                    if left and larger:  # they are only a part of this group
                        now = Event(min(left, key=lambda m: m.p_value), left)
                        own = [m for m in o.members if not _told_by(table, m, now, rng)]
                        if own:
                            o.lead, o.members = min(own, key=lambda m: m.p_value), own
                        else:
                            e.parts += [o.lead, *o.parts]
                            e.hides.append(o)
                            kept.remove(o)
                            gone += 1
                drop = not left
                if drop:
                    o.hides.append(e)
                    break
                if len(left) < len(e.members):
                    e.lead, e.members = min(left, key=lambda m: m.p_value), left
        if drop:
            gone += 1
        else:
            kept.append(e)
    back = _second_laws(table, events, kept, rng)
    return kept + back, gone - len(back)


def _second_laws(table: ColumnTable, events: list[Event], kept: list[Event], rng) -> list[Event]:
    """Laws and amounts that are not ``kept`` because of another one, but do something themselves.

    Once every state has raised its minimum wage, the states with any other law are a part of
    them, and without them nobody is left to compare. So such a law is asked about once more, while
    the minimum wage of a state stays as it is. Every variable is judged by itself. A law that
    shows nothing then becomes a part of the other one."""
    back = []
    for o in kept:  # which laws are a part of another one is settled here
        if o.lead.design in LAWS:
            o.parts = [t for t in o.parts if t.design not in LAWS]
    for e in sorted(events, key=lambda e: e.lead.p_value):
        if e.lead.design not in LAWS or any(e is o for o in kept):
            continue
        told = [(o, {m.target for m in o.members}) for o in (*kept, *back)
                if o.lead.design in ("did", *LAWS) and o.lead.running == e.lead.running]
        if not any(o.lead.design in LAWS and known & {m.target for m in e.members}
                   for o, known in told):
            continue

        def behind(m: Test) -> tuple[Event | None, float]:
            """Without which group that moved, or while which other law stays, is it gone, or least
            clear, and how clear is it then? All that a tax moves seem to move with a law that often
            came with it. One in twenty of them says yes again by chance, so p is corrected."""
            least = None, float("nan")
            for o in [o for o, known in told if m.target in known]:
                rest = table.while_it_stays(o.lead.group, m.unit, m.running) if (
                    o.lead.design in LAWS) else table.blank(m.target, _leavers(table, o.lead))
                if not _still(rest, m, rng).p_value <= 0.05:
                    return o, 1.0
                if len(e.members) > 1:
                    p = _ask_at(rest, m, rng.spawn(1)[0]).p_value
                    least = least if p <= least[1] else (o, p)
            return least

        why, p = zip(*map(behind, e.members), strict=True)
        own = [m for m, q in zip(e.members, benjamini_hochberg(np.array(p)), strict=True)
               if not q > 0.05]
        mine = {id(t) for t in (e.lead, *e.parts)}
        for o, _ in told:
            o.parts = [t for t in o.parts if id(t) not in mine]
        if own:
            e.lead, e.members = min(own, key=lambda m: m.p_value), own
            back.append(e)
        else:
            why[0].parts += [e.lead, *e.parts]
    return back


def _other_laws(table: ColumnTable, lead: Test, laws: list[Test]) -> list[str]:
    """What a reader has to know about laws and amounts that are told as a part of ``lead``: two
    that change together, but for a case or two, cannot be told apart."""
    def moves(rows: ColumnTable, t: Test) -> int:
        """How often it changes within a unit."""
        d = pd.DataFrame({"unit": rows.units[t.unit], "when": rows[t.running].values,
                          "x": rows[t.group].values}).sort_values(["unit", "when"], kind="stable")
        d = d[d["unit"] >= 0].dropna()
        return int((d.groupby("unit")["x"].diff().fillna(0) != 0).sum())

    def words(t: Test) -> str:
        what = f"{t.group} changes" if t.design == "dose" else " ".join(
            policy_words(table[t.group]))
        if lead.design not in LAWS:
            return f"{what} there"
        alone = moves(table.while_it_stays(lead.group, t.unit, t.running), t)
        return f"{what} as well, and these data cannot tell the two apart" if (
            alone <= max(2, 0.2 * moves(table, t))) else (
            f"{what} as well in some cases, and shows nothing by itself while "
            f"{table[lead.group].source} stays as it is")

    return list(dict.fromkeys(words(t) for t in laws))[:4]


def _without_each_other(table: ColumnTable, events: list[Event], rng) -> tuple[list[Event], int]:
    """Groups that left the others at different dates, each measured without the rows of the rest.

    Next to towns that changed, those that did nothing seem to change too, and a change seems
    larger or smaller than it is. So every group is asked once more, compared with those that never
    changed. What is not there then, was none. Of several such the less clear half goes first,
    since the others then count as unchanged. Where too few rows are left, all stays as it was.
    """
    groups = [e for e in events if e.lead.design == "did"]
    mine = {id(e): _leavers(table, e.lead) for e in groups}
    gone = 0

    def beside(e: Event, m: Test) -> list[Event]:
        """Groups that changed in the same variable at another date, and are compared with it."""
        flag = table[m.group].values
        return [o for o in groups if o is not e and o.lead.running == m.running
                and any(k.target == m.target for k in o.members) and not _same_time(o.lead, m)
                and np.isfinite(flag[mine[id(o)]]).any() and not (flag[mine[id(o)]] == 1).any()]

    def ask(e: Event, m: Test) -> tuple[float, Test]:
        others = beside(e, m)
        if not others:
            return float("nan"), m
        theirs = [k for o in others for k in o.members if k.target == m.target]
        same = [k for o in groups if not (mine[id(e)] & ~mine[id(o)]).any() for k in o.members
                if k is not m and k.target == m.target]

        def own(a: float, b: float) -> bool:
            """No other group changed in this stretch, or this one did so as well."""
            there, here = (any(k.cutoff <= b and (k.end if k.kind == SPELL else k.cutoff) >= a
                               for k in some) for some in (theirs, same))
            return here or not there

        step, (first, last) = m.gap[1] - m.gap[0], m.between or EVERYWHERE
        rows = (first if own(first - step, first + step) else EVERYWHERE[0],
                last if own(last - step, last + step) else EVERYWHERE[1])
        group = table.beside(m.group, np.any([mine[id(o)] for o in others], axis=0),
                             [u for o in others for u in _names(table, o.lead)])
        again = _ask_at(table, m, rng.spawn(1)[0], group=group.key,
                        between=None if rows == EVERYWHERE else rows,
                        outside=tuple(out for out in m.outside if own(*out)))
        return again.p_value, m if np.isnan(again.p_value) else _found_by(
            m, again, cutoff_ci=m.cutoff_ci, gap=m.gap,
            without=tuple(sorted({*m.without, *group.without})))

    while True:
        now = [(e, m, *ask(e, m)) for e in groups for m in e.members]
        lost = sorted((k for k in now if k[2] > 0.05), key=lambda k: -k[2])
        if not lost:
            break
        for e, m, *_ in lost[: (len(lost) + 1) // 2]:
            e.members = [k for k in e.members if k is not m]
            if e.members:
                e.lead = min(e.members, key=lambda k: k.p_value) if e.lead is m else e.lead
                continue
            others, gone = beside(e, m), gone + 1
            if others:
                others[0].hides.append(Event(m, [m]))
        groups = [e for e in groups if e.members]
    told = {id(m): n for _, m, _, n in now}
    for e in groups:
        e.lead, e.members = told.get(id(e.lead), e.lead), [told[id(m)] for m in e.members]
    return [e for e in events if e.members], gone


def _names(table: ColumnTable, t: Test) -> tuple[str, ...]:
    """Who is in the group of a test: units that were put together, or the one that it names."""
    g = table[t.group]
    return g.members or (g.level or g.key,)


def _cutoffs(
    df: pd.DataFrame | ColumnTable, table: ColumnTable, at, notes: list[str] | None = None
) -> list[tuple[str, float | tuple[float, float], str | None]]:
    """Known cutoffs, translated to the scale each variable is scanned on. A stretch of time is
    named by its first and its last value. ``notes`` is told how a date was understood that can be
    read in two ways."""
    out = []
    comma = bool(at) and df is not table and decimal_comma(df)
    for key, value, label in at:
        ends = both_ends(value)
        label = label or f"{key} = {value if ends is None else ' to '.join(map(str, ends))}"
        if df is not table and key in df:  # its cells say what 05/10/2016 is
            named = [value] if ends is None else ends
            plain = [spelled_out(x, df[key], comma) for x in named]
            value, ends = plain[0], ends and plain
            if notes is not None:
                notes += [f"{READ_AS} {y}: {key} = {x}" for x, y in zip(named, plain, strict=True)
                          if isinstance(y, str) and y != x]
        if ends is not None and key in table:
            out.append((table[key].key, named_stretch(table[key], *ends), label))
            continue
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
        place is still looked up, because it may be the reason. A number that changes at a few
        dates only is taken for a law, unless it is named here. A group is a yes/no column, one
        value of a column ("town = Ash") or one side of a value ("income < 20000").
    at : cutoffs known in advance as (column, value, label), e.g.
        ``("published", "2022-11-30", "ChatGPT is released")``. A label that is the name of a
        column, ``("points", 60, "insured")``, says that this is the treatment, and the effect of
        one unit of it is told as well (:mod:`natex.sweep.per_unit`). Two values are the first and
        the last one of something that ended:
        ``("date", ("2020-03-16", "2020-05-31"), "lockdown")``.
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
    both = dict(ignore=ignore, targets=targets, groups=groups, assigned=assigned, fdr=fdr,
                max_findings=max_findings, replicas=replicas, workers=workers, rows=rows, name=name)
    out = _sweep_once(df, rng=rng, running=running, designs=designs, at=at, search=search,
                      units=units, about=about, **both)
    if isinstance(df, ColumnTable) or not search or units is not None or running is not None or (
            designs is not None and "waves" not in designs):
        return out
    return _before_and_after(out, df, rng, **both)


def _before_and_after(out: SweepResult, df: pd.DataFrame, rng: np.random.Generator, *,
                      ignore, targets, groups, assigned, **more) -> SweepResult:
    """``out`` and who changed more between two periods that are two columns of the table.

    That needs one row per period, and everything else the table as it is: a score of the first
    year may decide who gets help. So the table is read a second time, for this question only."""
    frame, _ = without_codes(plain_columns(df))
    for b in before_and_after(frame.drop(columns=[c for c in ignore if c in frame])):
        about = [q for q, pair in b.columns.items() if targets is None or {q, *pair} & {*targets}]
        who = None if groups is None else [
            g for g in groups if re.split(r" (?:[=<>]|<=|>=) ", g)[0] in b.rows]
        if not about or who == []:
            continue
        dates = {v.source for v in out.table.of_kind("time") if v.source in b.rows}
        table = build_table(b.rows, rows=more["rows"], keep=[*about, *(who or ())], ignore=sorted(
            dates | {a for a in assigned if a in b.rows}))
        table.side_by_side = True
        if table.pairs is None and table.n == len(b.rows):  # few rows, or named by a date
            table.pairs = np.tile(np.arange(table.n // 2), 2)
        twin = _sweep_once(table, rng=rng, designs=["waves"], targets=about, groups=who, **more)
        if not twin.asked:
            continue
        for f in twin.findings:
            f.table = twin.table
        silent = (NO_ANSWER, NOTHING)
        notes = [n for n in out.notes if not n.startswith(silent) or out.asked and "waves" not in n]
        out = replace(
            out, tests=pd.concat([t for t in (out.tests, twin.tests) if len(t)], ignore_index=True),
            findings=sorted([*out.findings, *twin.findings], key=lambda f: (
                not f.test.clear, GRADES.index(f.grade))),
            events=[*out.events, *twin.events], notes=[*notes, b.note, *(
                n for n in twin.notes if n.startswith(CAME_BACK))])
    return out


def _came_back(findings: list[Finding], most: int = 3) -> list[str]:
    """Who gained more than the others, but perhaps only after a bad day. Help often goes to those,
    and whoever asks about it should read why there is no answer."""
    told = [f"{CAME_BACK}: {f.headline}. It is {c.detail}" for f in findings if f.test.clear
            for c in f.checks if c.name == SAME_START and c.passed is False]
    more = len(told) - most
    return told[:most] + [f"{CAME_BACK}: {more} more such change{'s' * (more > 1)}, only listed in "
                          "findings.json"] * (more > 0)


def _sweep_once(
    df: pd.DataFrame | ColumnTable, *, rng: np.random.Generator, ignore: Sequence[str] = (),
    running: Sequence[str] | None = None, targets: Sequence[str] | None = None,
    groups: Sequence[str] | None = None, designs: Sequence[str] | None = None,
    at: Sequence[tuple[str, object, str | None]] = (), assigned: Sequence[str] = (),
    search: bool = True, fdr: float = 0.05, max_findings: int = 40, replicas: int = 499,
    workers: int = 1, units: str | None = None, rows: str = "rows", name: str = "table",
    about: str = "",
) -> SweepResult:
    """:func:`sweep` of a table as it is."""
    only = {k: [*names] for k, names in (("designs", designs), ("targets", targets),
                                         ("running", running), ("groups", groups),
                                         ("search", None if search else ())) if names is not None}
    turned: list[str | None] = []
    read: list[str] = []
    if not isinstance(df, ColumnTable):
        df, read = without_codes(plain_columns(df))
        read = [*df.attrs.get("notes", []), *read]  # the first ones are from the reader of the file
        if not len(df):
            return SweepResult(ColumnTable(0, [], {c: "empty" for c in df.columns}, []),
                               pd.DataFrame(), [], [], {}, [f"{NOTHING}: the table has no {rows}"],
                               name, about)
        before = set(df.columns)
        if units is not None:
            with _said_in("units"):
                df = stacked(df, units)
        else:
            df, by_date = longer(df)
            df, by_kind = by_quantity(df, [*(running or ()), *(targets or ()), *(groups or ()),
                                           *assigned, *(a[0] for a in at or ())], ignore)
            turned = [by_date, by_kind]
        # the yearly mean has gone by now
        ignore = [c for c in ignore if c in df or c not in before]
    workers = max(1, min(int(workers), os.cpu_count() or 1))
    drawn: list[str] = []
    if not isinstance(df, ColumnTable):
        df, drawn = without_drawn(df)
    table = df if isinstance(df, ColumnTable) else build_table(
        df, ignore=list(ignore), rows=rows,
        keep=[*(running or ()), *(targets or ()), *(groups or ()), *assigned])
    table.notes += drawn + [n for v in table.of_kind("time") for n in still_to_come(
        v.key, v.values, v.transform != "date", pd.Timestamp.now())]
    with _said_in("assigned"):
        lots = assign(df, table, assigned) if assigned else []
    rel = relations(table)
    with _said_in("at"):
        known = _cutoffs(df, table, at, read)
    with _said_in("running"):
        running = _keys(table, running, None if df is table else df)
    with _said_in("targets"):
        targets = _keys(table, targets, None if df is table else df)
        for r, v in [(r, v) for r, v in rel.rules if v in (targets or ()) and rel.in_steps(
                table[r], table[v])]:  # somebody who knows it says that this is no law
            del rel.rules[r, v]
    with _said_in("groups"):
        groups = _keys(table, groups, None if df is table else df, rel)
        for g in groups or ():
            if table[g].kind != "binary" and table[g] not in table.amounts and not can_be_amount(
                    table, table[g], designs):
                raise ValueError(
                    f"{g!r} is no group: it is neither a yes/no column nor one value of a "
                    f"column, such as 'town = Ash', nor a side of a value, such as "
                    f"{f'{g} < 10'!r}, and no amount that units change in steps: "
                    f"{no_steps(table, table[g])}")
    odd = [d for d in designs or () if d not in NEEDS]
    if odd and len(odd) < len(designs):  # none of them known: that is the answer further on
        designs = [d for d in designs if d in NEEDS]
    asked_as = designs
    if groups and designs is not None:  # who names a group asks about its rows, next to the others
        asked_as = [{"rd": "within", "its": "did", "corner": "within"}.get(d, d) for d in designs]
        designs = list(dict.fromkeys([*(d for d in designs if d != "corner"), *asked_as]))
    two = two_columns(table, rel) if search and (
        designs is None or {"corner", *ALONG} & set(designs)) else []
    limits = dict(rel=rel, designs=designs, targets=targets, groups=groups)
    jobs = plan(table, running=running, fitting=running is not None, **limits) if search else []
    asked = without_the_others(replace(j, named=True) for j in plan(
        table, at=known, fitting=True, **limits)) if known else []
    notes = [*filter(None, turned), *read, *lots, *table.notes]
    if designs is not None and not set(odd) & set(designs):
        notes += [f"{NO_ANSWER}: {no_design(d)}" for d in odd]
    if not assigned:
        notes += [f"if {c} was assigned, by lot or by an experimenter, say so with --assigned "
                  f"{shlex.quote(c)}: its effect on every other column is then measured directly"
                  for c in perhaps_assigned(table)[:3]]
    if table.series is not None and len(table.of_kind("numeric")) >= 8 and not table.categories:
        notes.append("every row is one period; if the columns are units of the same kind (states, "
                     "firms), say so with --units, and they are compared with each other")
    if any(j.design == "within" for j in jobs) and (left := groupings(table, groups)[1]):
        notes.append(f"no break was looked for inside the groups of {', '.join(left)}: more than "
                     f"{MOST_GROUPS} groups in total would take long (choose some with groups=)")
    if any(j.design == "corner" for j in jobs) and (left := columns_to_cut(table, rel)[1]):
        notes.append(f"no break was looked for among the rows below or above some value of "
                     f"{any_of(left, 12)}: so many groups would take long (name one with groups=, "
                     f"such as {f'{left[0]} < 10'!r})")
    if (running, targets, groups, designs) == (None,) * 4:
        ruled = {table[r.column].source for r in two}  # their rule is told, and it says more
        notes += [n for n in left_out(table, rel, jobs) if n.partition(" was not ")[0] not in ruled]
    if search and groups is None and (designs is None or "exposure" in designs):
        notes += not_followed(table, rel, dict.fromkeys(j.running for j in jobs))
    if not jobs and not known and not two:
        mine = unasked_groups(table, rel, jobs, groups, designs)
        notes.append(nothing_to_test(table, designs, mine, rel))
        notes += [n for n in mine if n.partition(": ")[2] not in notes[-1]]
        return SweepResult(table, pd.DataFrame(), [], [], rel.rules, notes, name, about, only=only)

    level = LEVEL if fdr >= 1 else fdr
    points = _rule_points(rel, table) if search else {}
    brief = stretches(table, rel) if search else {}  # columns that are different for a while
    switches = [*((r, c, names) for (r, c), names in points.items()),
                *((r, (a, b), names) for (r, a, b), names in brief.items())]

    def switch_at(t: Test) -> tuple[str, ...]:
        """The columns that switch at a place which somebody named, for everybody."""
        return next((names for r, c, names in switches if r == t.running and np.size(
            _other_side(table, r, c, at_once(t))) == 0), ()) if t.design in TOLD else ()

    # where somebody named the place of a switch, the question is asked already; who names a place
    # right beside one means the switch
    beside = {(r, c): label for r, c, _ in switches
              if (label := _named_beside(table, r, c, known, switches)) is not None}
    steps = [(r, c, beside.get((r, c), " and ".join(names[:3]))) for r, c, names in switches
             if not any(k == r and np.size(_other_side(table, r, c, at)) == 0
                        for k, at, _ in known)]
    corners = edges_of(two)
    ruled = _with_q(_run(table, [*without_the_others(
        (j for j in plan(table, at=steps, **limits) if j.design in ("rd", "its", "density")),
        alike=True), *rule_jobs(table, two, **limits)], rng, replicas, workers), _of_rules, level)
    notes += [r.words for r in two]
    notes += fitted(table, [*asked, *jobs], designs)
    notes += not_asked(table, rel, asked, known, asked_as, targets, groups)
    notes += unasked_groups(table, rel, jobs, groups, designs) if search and not known else []
    named = _with_q(_run(table, asked, rng, replicas, workers), lambda t: "known", level)
    named = [explained(table, t) for t in named]
    natural = [p for p in natural_points(table, rel) if (running is None or p[0] in running) and not
               any(p[:2] == (table[k].key, c) for k, c, _ in known)] if search else []
    signs = _with_q(_run(table, [j for j in plan(table, at=natural, **limits)
                                 if j.design != "corner"], rng, replicas, workers),
                    lambda t: "natural", level) if natural else []
    searched = _with_q(without_odd_ones(
        _run(table, jobs, rng, replicas, workers),
        lambda some: _ask(table, some, rng, replicas, workers)),
                       lambda t: t.design if t.design in (*LAWS, "trial", "corner") else
                       "search" if t.design != "feast" else f"feast, {t.target in table}", level)
    searched = back_after_all(searched)
    if fdr >= 1:  # every answer is wanted, also why there is none
        searched = [explained(table, t) for t in searched]
    notes += no_answers(table, [*named, *(
        t for t in searched if fdr >= 1 and (designs or t.design != "feast"))], targets, groups,
        designs)

    late = [*dict.fromkeys(f"{t.target} for {t.group}" if t.group else t.target
                           for t in searched if t.reason == AT_AN_END)]
    if late:
        notes.append(f"{all_of(late, 6)} {'changes' if len(late) == 1 else 'change'} within three "
                     "periods of an end of the table: too close to say how, so look again once "
                     "there are more periods")

    further: list[Test] = []
    by_chance: set[int] = set()  # changes that ended which take nothing away from what lasts

    def held(tests: list[Test]) -> list[Test]:
        """The clear ones, unless something else describes the same series better."""
        free = [t for t in (*searched, *further) if id(t) not in by_chance]
        off = _elsewhere(tests, free) | ended_again(tests, [*ruled, *named, *free])
        hits = [t for i, t in enumerate(tests) if t.clear and i not in off]
        return [t for t in hits if not _told_by_a_pile(t, hits) and not any(
            _says_it_better(table, o, t) for o in hits)]

    def echo(t: Test) -> bool:
        """Is this only the switch nearby, seen from the place that somebody named for it?"""
        return any(o.target == t.target and o.label == t.label and _same_question(o, t) and
                   t.gain <= o.gain + CLEARER for o in ruled) if beside else False

    def rule_at(t: Test) -> tuple[str, ...]:
        if t.kind == SPELL:
            return brief[min((k for k in brief if k[0] == t.running),
                             key=lambda k: abs(k[1] - t.cutoff) + abs(k[2] - t.end))]
        if t.group is not None:
            mine = [k for k in corners if k[:2] == (t.running, t.group)]
            return corners[min(mine, key=lambda k: abs(k[2] - t.cutoff))]
        mine = [k for k in points if k[0] == t.running]
        return points[min(mine, key=lambda k: abs(k[1] - t.cutoff))]

    def opposite(a: Test, b: Test) -> bool:
        """Did these two go in different directions?"""
        return np.prod([examine(table, t, rng.spawn(1)[0]).effect.estimate for t in (a, b)]) < 0

    # is there more than one group that changes, and more than one change in a series?
    def ask(jobs: list[Job]) -> list[list[Test]]:
        answers = _ask(table, jobs, rng, replicas, workers)
        flat = iter(_asked_again([t for some in answers for t in some], searched, level))
        return [[next(flat) for _ in some] for some in answers]

    clear = [t for t in searched if t.clear and t.design != "corner"]
    others, asked_again = other_groups(clear, jobs, ask)
    clear = _as_groups(table, clear + others, rng)
    clear = [t for t in clear if not _told_by_a_pile(t, clear) and not any(
        _says_it_better(table, o, t) for o in clear)]
    places = [*ruled, *named, *signs]
    some: dict[tuple, list[Test]] = {}
    for t in (*clear, *places, *(t for t in searched if t.kind == SPELL and not t.clear)):
        if rows_of(t) == (None, ()):
            some.setdefault(series_of(t), []).append(t)
    there, more = takes_nothing(some.values(), ask)
    by_chance |= there
    asked_again += more
    fixed = [t for tests in (ruled, named, signs) for t in held(tests)
             if tests is not named or not echo(t)]
    hidden, without_it = hide_each_other(searched, {series_of(t) for t in (
        *fixed, *(t for t in clear if t.kind == SPELL))}, ask, opposite, level)
    clear += hidden
    odd = strays([t for t in (*clear, *places) if t.clear],
                 [t for t in searched if id(t) not in by_chance])
    hits = _one_story_per_series([t for t in clear if series_of(t) not in odd], fixed)
    sure = {id(t) for t in fixed}
    now, more, further = look_again(
        [*fixed, *hits], [t for t in places if id(t) not in sure], ask, ROUNDS if search else 0,
        odd.values(), opposite)
    further += asked_again + without_it
    ruled, named, signs, hits = (
        [u for t in tests for u in [now.get(id(t), t)] if u is not None]
        for tests in (ruled, named, signs, hits))
    ruled, signs = _with_q(ruled, _of_rules, level), _with_q(signs, lambda t: "natural", level)
    named = [explained(table, t) for t in _with_q(named, lambda t: "known", level)]
    hits += more
    parts, more = two_in_one([t for t in hits if t.kind == SPELL], ask, opposite)
    hits, further = [p for t in hits for p in parts.get(id(t), [t])], further + more
    inside, more = well_inside(clear, [t for t in hits if t.kind == SPELL], ask)
    hits, further = hits + inside, further + more

    # the same place was asked about in the groups without the rule: what they do there is no event
    # of the rule, but counts against it
    events = _events(held([t for t in ruled if t.kind == SPELL or t.group is None or any(
        k[:2] == (t.running, t.group) for k in corners)]))
    for e in events:
        e.rule = rule_at(e.lead)
        e.given = e.lead.label if e.lead.label in beside.values() else ""
    for e in _events([t for t in held([t for t in named if t.design != "corner"]) if not echo(t)]):
        e.given, e.rule = e.lead.label, switch_at(e.lead)
        events.append(e)
    events += _events([t for t in held(signs)
                       if not any(_same_break(t, o) for e in events for o in e.members)])
    given = [t for e in events for t in e.members]
    hits = without_amounts(table, [t for t in hits if not any(_same_break(t, o) for o in given)])
    events, common = _whose(table, events + amount_or_switch(table, _events(hits)), {
        g for j in jobs if j.design == "within" for g in j.groups}, rng, corners)
    more = 0
    if some := [t for t in (*named, *searched) if t.design == "corner" and t.clear]:
        found, more = corner_events(table, some, events, rng)
        events += found
    events, shown = without_other_axis(table, events, rng)
    if more := more + shown:
        notes.append(f"{_count(more, 'break', 'breaks')} among the rows below or above a value of "
                     "another column, seen from another side or perhaps there in all rows: only "
                     "listed in tests.csv")
    events, again = told_once(table, events, two, rng) if two else (events, 0)
    if again:
        notes.append(f"{_count(again, 'break', 'breaks')} of a rule that needs two columns, seen "
                     "along one of them: only listed in tests.csv")
    for e in events:
        e.given = e.given or day_named(e.lead, named)
    changes = [*given, *hits]
    ended = {series_of(o) for o in changes if o.kind == SPELL} | odd.keys()
    shadows = [t for t in clear if t.between is None and t.design in AGAIN and not any(
        series_of(t) == series_of(o) and _same_place(t, o) for o in changes)]
    over = [t for t in shadows if t.kind != SPELL and series_of(t) in ended]
    shadows = [t for t in shadows if t.kind == SPELL or series_of(t) not in ended]
    if over:
        notes.append(f"{_count(len(over), 'lasting change is', 'lasting changes are')} only listed "
                     "in tests.csv: a change that ended again describes the same numbers better")
    if shadows:
        notes.append(f"{_count(len(shadows), 'further break is', 'further breaks are')} gone once "
                     "the clearer ones of the same series are taken into account: only listed in "
                     "tests.csv")
    if len(events) > max_findings:
        notes.append(f"{len(events)} separate places with a break; followed up the "
                     f"{max_findings} clearest (all of them are in tests.csv)")
        events = sorted(events, key=lambda e: e.lead.p_value)[:max_findings]
    quiet = _answers_of_no(
        table, [*ruled, *[t for t in named if t.design not in CHUNK or groups or designs], *signs,
                *(t for t in searched if groups or t.design != "feast" or _of_all_rows(t))],
        events, max_findings, rng) if fdr >= 1 else []
    quiet = amount_or_switch(table, quiet, said=events)
    for e in quiet:
        e.rule = rule_at(e.lead) if any(t is e.lead for t in ruled) else ()
        if any(t is e.lead for t in named):
            e.given, e.rule = e.lead.label, switch_at(e.lead)
        elif e.rule and e.lead.label in beside.values():
            e.given = e.lead.label

    # what else changes at a cutoff that was found from one column?
    of_series = Known.by_series(changes)
    follow, owner, parts = [], [], {}
    for e in events:
        if e.lead.design == "within" and (targets is not None or not e.rule):
            if e.lead.group not in parts:
                part = table.within(e.lead.group)
                parts[e.lead.group] = part, relations(part)
                if isinstance(side := table[e.lead.group], Cut) and side.tried:
                    without_luck(*parts[e.lead.group], side.tried)
                rel.schedules |= parts[e.lead.group][1].schedules
            ruled_before = bool(e.rule)
            jobs = _inside(table, e, *parts[e.lead.group])
            if e.rule and not ruled_before:
                notes.append(_rule_note(table, rel, e))
        elif e.lead.design not in ("rd", "its", "did", "exposure") or (
                e.lead.label is not None and targets is None and (  # all columns were tested before
                    groups is None or e.lead.group is not None or any(switches_at(
                        table, rel, e.lead.running, e.lead.cutoff, g) for g in groups))):
            continue
        else:
            taken = {table[t.target].source for t in e.members}
            jobs = [replace(j, targets=tuple(k for k in j.targets if table[k].source not in taken))
                    for j in plan(table, at=[(e.lead.running, at_once(e.lead),
                                              e.lead.label or e.lead.target)],
                                  **{**limits, "targets": None, "designs": [e.lead.design], **(
                                      {"groups": [e.lead.group]} if e.lead.design == "exposure"
                                      else {"groups": None} if e.lead.group is None else {})})
                    if j.group == e.lead.group]
        jobs = [i for j in jobs if j.targets for i in in_stretches(j, of_series)]
        follow += jobs
        owner += [e] * len(jobs)
    answers = _ask(table, follow, rng, replicas, workers)

    def follows(t: Test) -> str:
        return "corner" if cut_by_search(table, t.group) else "linked"

    linked = without_odd_periods(
        _with_q([t for some in answers for t in some], follows, level),
        [t for t in (*searched, *further) if rows_of(t) == (None, ()) and id(t) not in by_chance],
        ask)
    linked = _with_q(linked, follows, level)
    whose = [e for e, some in zip(owner, answers) for _ in some]
    better = ended_again(linked, [*searched, *further])
    # what all rows do comes first
    for i in sorted(range(len(linked)), key=lambda i: linked[i].design == "within"):
        t, e = linked[i], whose[i]
        if t.clear and i not in better:
            if t.design == "within":
                if _its_own(table, t, events, 1, rng.spawn(1)[0]) is False:
                    continue
                e.members = [m for m in e.members if m.target != t.target]
            e.members.append(t)
    events = _once_per_calendar(table, _ended_together(events))
    events = _for_a_while(table, events, rng)

    events = _who_moved(table, events, rng)
    events, mirrored = _without_mirrors(table, events, rng)
    if mirrored:
        notes.append(f"{_count(mirrored, 'break mirrors', 'breaks mirror')} a finding (the "
                     "variable that changed, used as the axis): only listed in tests.csv")
    events, wholes = _one_part_each(table, events)
    notes += wholes + parts_notes(t.reason for t in searched if t.reason)
    events, shadowed = _without_shadows(table, events, rng)
    events, no_more = _without_each_other(table, events, rng)
    shadowed += no_more
    events, once_more = amount_or_group(table, events, lambda other, t: _still(other, t, rng))
    events, no_law = each_alone(table, events, lambda other, t: _ask_at(
        other, t, rng.spawn(1)[0], 299))
    told = sum(_told_by_all(t, events) for t in common)
    shadowed += len(common) - told + once_more + no_law
    if told:
        notes.append(f"{_count(told, 'break was', 'breaks were')} found in one group of rows, "
                     "but all rows show it: told as a break of all rows")
    events += quiet
    if fdr < 1:
        notes += nothing_clear(
            table, named, {(e.lead.running, e.given) for e in events if e.given}, targets)
    behind = [(e, len(e.hides)) for e in events]
    findings = _examine_events(
        table, rel, events, [*ruled, *named, *signs, *linked],
        [t for t in (*searched, *further) if t.clear and not table.cells  # nobody looks up a cell
         and _nobody_knows(table, t)], rng, workers,
        max_findings, notes, targets)
    ends, more = only_ended([f.test for f in findings], [
        f.test for f in findings if f.grade != "weak"], [e.members for e in events], of_series, ask)
    findings, further = [f for f in findings if id(f.test) not in ends], further + more
    notes += _came_back(findings)
    if shadowed := shadowed - sum(n for e, n in behind if not e.hides):  # it is no finding itself
        notes.append(_seen_otherwise(table, events, shadowed))
    members = {v.key: v.members for v in (*table.variables, *table.combined) if v.members}
    tests = pd.DataFrame([{**t.row(), "stage": stage, "moved": () if t.design == "corner" else
                           t.moved or members.get(_group_of(t), ())} for stage, group in
                          (("rule", ruled), ("known", named), ("natural", signs),
                           ("search", searched), ("further", further),
                           ("linked", linked))
                          for t in group])
    result = SweepResult(table, tests, findings, events, rel.rules, notes, name, about, two, only)
    if not result.asked and not any(n.startswith((NO_ANSWER, NOTHING)) for n in notes):
        notes.append(unanswered(table, [*ruled, *named, *signs, *searched], designs))
    return result


def _seen_otherwise(table: ColumnTable, events: list[Event], n: int) -> str:
    """Which ``n`` breaks are not told since another one explains them, and how that is known."""
    def below(e: Event, o: Event) -> Iterator[tuple[Test, str]]:
        """What ``o`` hides, and what that had hidden before, is hidden by ``e``."""
        for t in (h.lead for h in o.hides):
            name = called(table[e.lead.group])
            part = t.group is not None and not np.any(_leavers(table, t) & ~_leavers(table, e.lead))
            yield t, f"gone once {name} is taken into account" if e.lead.design in LAWS else (
                f"a part of {name}" if part else f"gone without the rows of {name}")
        for h in o.hides:
            yield from below(e, h)

    hidden = sorted((k for e in events if e.lead.group is not None for k in below(e, e)),
                    key=lambda k: k[0].p_value)[:6]
    told: dict[str, list[str]] = {}
    for t, why in hidden:
        whose = f" for {called(table[t.group])}" if t.group is not None else (
            " for all rows" if t.target in table else "")
        told.setdefault(why, []).append(
            f"{_listed(table, t.target)}{whose} {_where(table[t.running], t)}")
    which = "; ".join(f"{' and '.join(names)} ({why})" for why, names in told.items())
    more = f", and {n - len(hidden)} more" if n > len(hidden) else ""
    return (f"{_count(n, 'break is', 'breaks are')} a finding seen from another side"
            + (f": {which}{more}" if which else " (the other groups, a part of the group, or the "
               "total)") + f". {'It is' if n == 1 else 'They are'} only listed in tests.csv")


def _ended_together(events: list[Event]) -> list[Event]:
    """Without what seemed to last in one column, and ended when another one shows it clearly.

    Asked about those two dates only, the column may say so as well. What somebody named stays."""
    brief = {(series_of(t), rows_of(t)): t for e in events for t in e.members if t.kind == SPELL}

    def lasts(t: Test) -> bool:
        o = brief.get((series_of(t), rows_of(t)))
        return o is None or t.kind == SPELL or o.gain <= t.gain or not (
            _near_place(t, o.cutoff) or _near_place(t, o.end))

    for e in events:
        if not (e.rule or e.given):
            e.members = [t for t in e.members if lasts(t)]
    return [e for e in events if e.members]


def _for_a_while(table: ColumnTable, events: list[Event], rng) -> list[Event]:
    """What changed in a group and is then as before is one change that ended, however long it was.

    The search looks for what lasts up to a quarter of the periods. A programme that runs for
    seven of twenty years has two breaks, and each of them alone tells half of the story."""
    series: dict[tuple, list[Test]] = {}
    for m in (m for e in events if not (e.rule or e.given) for m in e.members):
        if m.design == "did" and m.kind == "jump":
            series.setdefault(series_of(m), []).append(m)
    gone: set[int] = set()
    brief: list[Test] = []
    for some in series.values():
        some.sort(key=lambda t: t.cutoff)
        for a, b in zip(some, some[1:]):
            one = None if id(a) in gone else _one_that_ended(table, a, b, rng)
            if one is not None:
                gone |= {id(a), id(b)}
                brief.append(one)
    out = []
    for e in events:
        left = [m for m in e.members if id(m) not in gone]
        if left:
            e.lead = e.lead if id(e.lead) not in gone else min(left, key=lambda m: m.p_value)
            e.members = left
            out.append(e)
    return out + _events(brief)


def _one_that_ended(table: ColumnTable, a: Test, b: Test, rng) -> Test | None:
    """The time from one break of a group to the next as one change, if all is as before then. It
    takes both to say so, so the evidence is that of the weaker one."""
    first, last = (EVERYWHERE if t.between is None else t.between for t in (a, b))
    rows = (first[0], last[1])
    both = replace(a, kind=SPELL, end=b.cutoff, between=None if rows == EVERYWHERE else rows,
                   outside=tuple(sorted({*a.outside, *b.outside})))
    part = part_of(table, both)
    r, g = part[a.running], part[a.group]
    v = part.along(a.running, a.target, a.group, break_at=(a.cutoff, SPELL, b.cutoff))
    s = group_series(r.values, v.values, g.values, split=(a.cutoff, b.cutoff),
                     panel=part.periods(r.key))
    if s is None or not came_back(s, a.cutoff, b.cutoff):
        return None
    again = _ask_at(table, both, rng.spawn(1)[0])
    weaker = max(a, b, key=lambda t: (t.q_value, t.p_value))
    return None if not again.p_value <= 0.05 else _found_by(
        weaker, again, cutoff_ci=a.cutoff_ci, gap=a.gap)


def _once_per_calendar(table: ColumnTable, events: list[Event]) -> list[Event]:
    """One event where a table has two date columns, such as the day of a release and that of the
    paper about it. It is told along the one in which it is clearest."""
    def same(a: Test, b: Test) -> bool:
        return (a.design, a.kind, a.group, a.target) == (b.design, b.kind, b.group, b.target) and (
            same_spell(a, b) if a.kind == SPELL else _near_place(a, b.cutoff) or _near_place(
                b, a.cutoff))

    def dated(e: Event) -> bool:
        return table[e.lead.running].kind == "time" and not (e.rule or e.given)

    kept: list[Event] = []
    for e in sorted(events, key=lambda e: (dated(e), e.lead.p_value)):
        others = [o for o in kept if dated(e) and table[o.lead.running].kind == "time"
                  and o.lead.running != e.lead.running]
        for o in others:
            left = [m for m in e.members if not any(same(m, q) for q in o.members)]
            if len(left) == len(e.members):
                continue
            o.calendars.append(e.lead.running)
            e.members = left
            if not left:
                break
            e.lead = min(left, key=lambda m: m.p_value)
        if e.members:
            kept.append(e)
    return [e for e in events if any(e is k for k in kept)]


def _near_place(t: Test, at: float) -> bool:
    first, last = place_of(t)
    return first <= at <= last


def _count(n: int, one: str, many: str) -> str:
    return f"{n} {one if n == 1 else many}"


def _keys(
    table: ColumnTable, names: Sequence[str] | None, df: pd.DataFrame | None = None,
    rel: Relations | None = None,
) -> list[str] | None:
    """Variables for the names of columns; a category stands for all of its levels. With ``rel``
    the names are those of groups, and "income < 20000" is one."""
    if names is None:
        return None
    out = []
    for name in names:
        try:
            out.append(table[name].key)
        except KeyError:
            side = None if rel is None else named_cut(table, rel, name, df)
            levels = [v.key for v in table.variables if v.source == name] if side is None else [
                side.key] if isinstance(side, Cut) else []
            if not levels:
                name = side or name  # the column in "incom < 20000"
                raise ValueError(f"no usable column named {name!r}: "
                                 f"{unusable(table, df, name)}") from None
            out += levels
    return list(dict.fromkeys(out))


def _nobody_knows(table: ColumnTable, t: Test) -> str | None:
    """The category that says that nobody knows, if the question is about the rows in it, whoever
    they are compared with."""
    if t.group is not None and nobody_knows(table[t.group].level):
        return called(table[t.group])
    k = t.target.removeprefix(f"{ROWS}: ")
    return k if k in table and nobody_knows(table[k].level) else None


def _notes_there(table: ColumnTable, t: Test, rng) -> list[Test]:
    """The break of ``t``, looked for in the notes, links and sources at the same place."""
    design = {"arrivals": "its", "density": "rd"}.get(t.design, t.design)
    if design not in ("its", *ALONG, "did", "exposure", *LAWS, "waves") or t.kind == "pile":
        return []
    group = None if t.group is None else table[t.group].source
    rows = table.within(t.group) if design == "within" else table
    keys = tuple(v.key for v in rows.records if v.source != group)
    if not keys:
        return []
    job = Job(design, t.running, keys, t.group, t.unit, label="notes", between=t.between,
              outside=t.outside, **place(t))
    if t.design == "arrivals":  # new rows are those of new units, too, and these keep their source
        table = replace(table, panel=None, _along={})
    return [a for a in run_job(table, job, rng, replicas=199) if a.kind == t.kind]


def _examine_events(
    table, rel, events, tests, unknown, rng, workers, most, notes, asked,
) -> list[Finding]:
    """Examine the best few variables of every event; one finding leads each event.

    ``tests`` are those made at cutoffs that were fixed before, and ``unknown`` the clear changes
    among rows of which nobody knows what they are. ``asked`` are the only columns that may lead
    (None: all of them); a yes/no column that switches there can be the reason. An event that
    cannot be examined hides nothing: a part of its group, or all rows, join ``events`` again."""
    def wanted(t: Test) -> bool:  # the number of rows is no column: it was asked for by design
        return asked is None or t.target in asked or t.target not in table

    picks: list[tuple[Event, Test]] = []
    for e in events:
        e.members = [t for t in e.members if t.target not in e.rule]  # a rule is no finding
        best: dict[str, Test] = {}
        for t in sorted(e.members, key=lambda t: t.p_value):
            best.setdefault(t.target, t)
        some = list(best.values())
        if asked is not None:
            some = [t for t in some if wanted(t)][:3] + [
                t for t in some if not wanted(t) and table[t.target].kind == "binary"][:2]
        first = some[: 3 if asked is None else 5]
        for news in (True, False):  # a filled cell does not crowd out what was measured, or hide
            first += [t for t in some if (filled_in(table, t) is not None) == news][
                : not any((filled_in(table, t) is not None) == news for t in first)]
        picks += [(e, _with_members(table, t)) for t in _on_firm_ground(first)]
    own = rng.spawn(len(picks))
    tasks = [("examine", t, g, (bool(_schedules(rel, e)), (
        *treatments(table, e.rule, e.given), *paid(table, [m.target for m in e.members]))))
        for (e, t), g in zip(picks, own)]
    done, noted = [], {}
    for (e, t), g in zip(picks, rng.spawn(len(picks)) if table.records else ()):
        if t.clear and (id(e), t.kind) not in noted:
            noted[id(e), t.kind] = _notes_there(table, t, g)
    turns = rng.spawn(len(picks))  # not ``own``: other processes may have used those
    agreed: dict[int, tuple[str, str, float] | None] = {}  # event -> what cannot both be luck
    for (e, t), g, result in zip(picks, turns, _map(table, tasks, workers)):
        if isinstance(result, str):
            whose = f" for {called(table[t.group])}" if t.design in ("did", "within") else ""
            notes.append(f"could not check {_listed(table, t.target)}{whose} along {t.running}: "
                         f"{result}")
        else:
            why = _why_there(table, rel, e, t.kind == "pile")
            known = why is not None or bool(e.given or e.rule)
            if not known:
                result.checks = has_to_repeat(result.checks)
            lucky = after_search(t, known)
            if lucky.passed is None and lucky.decisive:
                if id(e) not in agreed:
                    agreed[id(e)] = second_column(
                        table, e.members, lambda other, o: _ask_at(other, o, g, 499),
                        len({v.source for v in table.variables}) - 2, CLEAR)
                lucky = twice_at_one_place(t, agreed[id(e)]) or lucky
            rule = known_rule(why)
            if t.kind == "pile" and why is None:  # round values are chosen for many reasons
                lucky = lucky if lucky.passed else replace(lucky, passed=False)
                rule = rule if result.evidence["one side"] else replace(
                    rule, passed=False, detail="values are rounded, and zero is also written for "
                    "none and for no change: without a law, a limit or a rule there this is no "
                    "response to anything")
            if t.design in ALONG and rule.passed is None and why is None and (
                    table.series is None and table[t.target].transform in KINDS_OF_ROWS):
                rule = replace(rule, passed=False, detail=(
                    "other kinds of rows begin at this value, and nothing says why: that is how "
                    "the table is made up, and no response to anything"))
            if t.design in ALONG and t.kind == "kink" and why is None:
                rule = replace(rule, passed=False, detail=CURVED)
            result.add(lucky)
            if t.design == "within" and (more := other_edge(table, rel.two, e, result, g)):
                result.add(more)
            for check in (who_is_listed(table, t, g), more_than_its_usual_steps(
                    table, t, result.effect, g) or counted_once(table, result)) if t.clear else ():
                if check is not None:
                    result.add(check)
            if t.clear:
                who_is_there(table, result, g)
            filled, nobody = filled_in(table, t) is not None, _nobody_knows(table, t)
            if filled or nobody:
                result.add(FILLED_IN if filled else looked_up(nobody))
            if result.news:
                tell(table, result)
                if (kind := always_there(table, result)) is not None:
                    result.add(kind)
            seen = {a.target: a.p_value for a in noted.get((id(e), t.kind), ())}
            for o in unknown if nobody is None else ():
                if o.running == t.running and _same_time(o, t):
                    k = _nobody_knows(table, o)
                    seen[k] = min(o.p_value, seen.get(k, 1.0))
            if seen:
                result.add(kept_alike([*seen], [*seen.values()],
                                      table[t.running].kind == "time", t.kind == SPELL,
                                      t.design in ("arrivals", "density")))
            if t.design in (*ALONG, "density"):
                result.add(rule, first=True)
            firm = min((m for m in e.members if m.target != t.target and m.p_sharp <= SETTLED),
                       key=lambda m: m.p_sharp, default=None)
            if t.design in ALONG and firm is not None:
                in_step(result, firm.target)
            if t.design in ALONG and table.series is None:
                there = [o for o in tests if o.cutoff == e.lead.cutoff and
                         (o.design, o.running, o.group) == (t.design, t.running, t.group)]
                changed = dict.fromkeys(table[m.target].source for m in e.members if m.clear)
                result.add(other_columns(table, t, there, changed))
            done.append(((e, t), result))
    findings, back = [], []
    for e in events:
        every = [f for (owner, _), f in done if owner is e]
        mine = [f for f in every if np.isfinite(f.effect.estimate)]
        if not mine:  # other groups that seemed to go the opposite way do not come back
            back += [o for o in e.hides if o.lead.group is None or (
                _leavers(table, o.lead) & _leavers(table, e.lead)).any()]
            e.hides = []
            notes += [f"{t.target} clearly changes {_where(table[t.running], t)}, but there are "
                      f"too few {table.rows_are} next to it to say by how much"
                      for t in (f.test for f in every[:1]) if t.clear and t.target in table]
            continue
        # a measured column that holds up leads, then a cell that is filled in from then on
        mine.sort(key=lambda f: (GRADES.index(f.grade), not f.news, f.test.p_value))
        switch = next((f for f in mine if f.test.clear and (
            switches(table, f) or is_treatment(table, f, e.given))), None)
        if switch is not None and one_sided(
                table if e.lead.design != "within" else table.within(e.lead.group), switch):
            words = switch_words(table, switch).removeprefix("That is ").removesuffix(".")
            for f in mine:  # perhaps a rule that some rows do not follow
                if f is not switch and _why_there(table, rel, e) is None and (
                        f.test.design in ALONG):
                    f.checks = [c for c in f.checks if c.name != RULE]
                    f.add(known_rule(None, words), first=True)
        # how much those get who get something is no outcome of it
        amounts = [] if switch is None else paid(table, [switch.test.target])
        mine.sort(key=lambda f: f.test.target in amounts)
        moved = [f for f in mine if f is not switch and f.grade != "weak" and (
            f.test.target not in amounts)]
        if switch is not None and moved:  # the outcome is the story, the switch its reason
            mine = [*moved, *(f for f in mine if f is not switch and f.grade == "weak")]
            mine[0].sentence = f"{mine[0].sentence} {switch_words(table, switch)}"
        mine = [f for f in mine if wanted(f.test)]
        if not mine:
            continue
        lead = mine[0]
        again = next(g for (owner, _), g in zip(picks, turns) if owner is e).spawn(2)
        if e.beside is not None:
            lead.sentence += left_alone_words(table, lead.test, *e.beside, again[0])
        if e.rule and lead.test.kind == SPELL:
            lead.sentence += f" {while_words(table, e.lead, e.rule)}"
        elif e.rule:
            why = _why_there(table, rel, e).removesuffix(" exactly there")
            lead.sentence += rule_words(rel.two, e.rule, lead.test) or (
                f" That is exactly where {why}{cutoffs_of(table[lead.test.running])}.")
        elif lead.test.label in NATURAL and lead.test.kind != "pile":
            axis = lead.test.running
            lead.sentence += (f" That is where {axis} changes its sign."
                              if lead.test.label == "zero" else f" That is one half of {axis}.")
        if e.given and lead.test.label not in NATURAL:
            title, end = "", _named_off(table, lead.test, e.given, tests)
            if not end:
                title, end = _named_place(table, lead.test, e.given, again[1], (
                    "It is also the point" if e.rule and lead.test.kind != SPELL else
                    point_named(lead.test, e.given, tests)))
            lead.headline, lead.sentence = lead.headline + title, lead.sentence + end
        add_per_unit(table, rel, lead, e.rule, e.given, switch if moved else None, e.members)
        if lead.news:  # what was measured did not hold up: that is told on its own, with the reason
            weak = next((f for f in mine if not f.news), None)
            findings += [f for f in mine if f is weak]
            mine = [f for f in mine if f is not weak]
        lead.also = _also(table, e, lead, mine[1:], switch if moved else None)
        findings.append(lead)
    if back:
        findings += _examine_events(table, rel, back, tests, unknown, rng, workers, most, notes,
                                    asked)
        events += back
    findings = one_story(table, _moved_in_time(_with_their_number(table, findings)))
    findings = under_what_was_measured(findings, _same_time)
    said = {e.given for e in events if e.given}
    axes: dict[str, set[str]] = {}
    for f in findings:
        axes.setdefault(f.headline, set()).add(f.test.running)
    for f in findings:  # two dates of the same rows
        f.headline += f" (along {f.test.running})" if len(axes[f.headline]) > 1 else ""
    return sorted(findings, key=lambda f: (  # of the same grade, what somebody asked about is first
        not f.test.clear, GRADES.index(f.grade), not f.news, np.isnan(f.test.named) and
        f.test.label not in said, f.test.p_value))[:most]


def _named_off(table: ColumnTable, t: Test, given: str, tests: Sequence[Test]) -> str:
    """How far the place that somebody named is from the switch that was meant, if it is."""
    r = table[t.running]
    named = min((o.named for o in tests if (o.running, o.label) == (r.key, given) and np.isfinite(
        o.named)), key=lambda c: abs(c - t.cutoff), default=t.cutoff)
    if t.kind == SPELL or not _other_side(table, r.key, named, t.cutoff).size:
        return f" That is, up to a few days, the time named in advance: {given}." if (
            np.isnan(t.named) and t.label == given and t.kind == SPELL) else ""
    place = f"{r.key} = {r.place(named)}"
    far = "right before it" if r.kind != "time" else "{} {}".format(
        _count(round(365.25 * abs(named - t.cutoff)), "day", "days"),
        "before" if named < t.cutoff else "after")
    told = given if given.startswith(f"{r.key} = ") else f"{given} ({place})"
    return f" The point named in advance lies {far}: {told}."


def _with_their_number(table: ColumnTable, findings: list[Finding]) -> list[Finding]:
    """An average and the number of the rows behind it that change at the same time are one event.
    The average is told, since a check of it says that other rows may be the reason; if too little
    speaks for it then, the number is. The share of a group and the number of its rows are one
    event in any case."""
    def others(f: Finding) -> bool:
        return any(c.name == SAME_NUMBER and c.passed is False for c in f.checks)

    def same_event(f: Finding, n: Finding) -> bool:
        t, of = f.test, n.test.target.removeprefix(f"{ROWS}: ")
        if (
            t.design not in ("its", "did")
            or t.running != n.test.running
            or not _same_time(t, n.test)
        ):
            return False
        share = t.target in table and of in table and table[t.target].source == table[of].source
        return share or others(f) and (t.group is None or of in (ROWS, t.group))

    gone: set[int] = set()
    for n in findings:
        if n.test.design != "arrivals" or n.grade == "weak" or np.isfinite(n.test.named):
            continue
        mine = [f for f in findings if same_event(f, n)]
        home = next((f for f in mine if f.grade != "weak"), None)
        if home is not None:
            home.also = list(dict.fromkeys([*home.also, n.headline, *n.also]))
            gone.add(id(n))
            continue
        for f in mine:  # nothing else speaks against these
            if others(f) and np.isnan(f.test.named) and sum(
                    c.passed is False for c in f.checks) == 1:
                n.also.append(f"{f.headline}, perhaps because other "
                              f"{table.rows_are} are recorded")
                gone.add(id(f))
    return [f for f in findings if id(f) not in gone]


def _moved_in_time(findings: list[Finding]) -> list[Finding]:
    """A rush before a deadline and the dip right after it are one event: some of what was bought
    then would have been bought anyway, a little later. The clearer one of the two is told."""
    gone: set[int] = set()
    brief = sorted((f for f in findings if f.test.kind == SPELL), key=lambda f: f.test.cutoff)
    for a in brief:
        b = next((b for b in brief if series_of(a.test) == series_of(b.test) and a.test.design ==
                  b.test.design and a.test.end <= b.test.cutoff <= a.test.end + (
                      a.test.gap[1] - a.test.gap[0]) and a.effect.estimate * b.effect.estimate < 0),
                 None)
        if b is None or {id(a), id(b)} & gone:
            continue
        home, other, when = (b, a, "before") if GRADES.index(b.grade) < GRADES.index(a.grade) else (
            a, b, "after")
        home.also = [f"{other.headline}, right {when} it: some of it may only have moved in time",
                     *home.also, *other.also]
        gone.add(id(other))
    return [f for f in findings if id(f) not in gone]


def _named_place(
    table: ColumnTable, t: Test, given: str, rng: np.random.Generator,
    point: str = "That is the point",
) -> tuple[str, str]:
    """How headline and sentence end when somebody named the place.

    A test at a fixed point also feels a break nearby, sometimes with the wrong sign. So a yes is
    held against all other places before it reads like a confirmation. Where a trend bends is
    seldom certain, so the range in which it may do so is told."""
    here, r = f" {point} named in advance: {given}.", table[t.running]
    if not t.clear or t.kind == "pile" or t.design not in TWIN:
        return "", here
    free = [o for o in run_job(table, Job(t.design, t.running, (t.target,), t.group,
                                          between=t.between, outside=t.outside), rng,
                               replicas=19) if np.isfinite(o.gain)]
    best = max(free, key=lambda o: o.gain, default=t)
    if best.gain > t.gain and not any(_same_place(o, t) or _near_place(t, o.beside)
                                      for o in free if o.gain >= best.gain):
        there = f"{shape_words(best)} {_where(r, best)}"
        if best.gain <= t.gain + CLEARER:
            return "", f"{here} {capitalized(there)} fits the data at least as well."
        return f"; {there} fits better", (f" {point} named in advance ({given}), but {there} "
                                          "describes the same data clearly better.")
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


def _bending(table: ColumnTable, rel: Relations, e: Event) -> list[str]:
    """Those of them that take no step here. A grant of five sizes bends nowhere, it switches."""
    t, bend = e.lead, _schedules(rel, e)
    rows = table.within(t.group) if bend and t.design == "within" else table
    return [k for k in bend if k not in rows or by_rule(
        rows, rows[t.running], rows[k], t.cutoff, "jump") is None]


def _rule_note(table: ColumnTable, rel: Relations, e: Event) -> str:
    bent, one = _bending(table, rel, e), len(e.rule) == 1
    turns = _each_turns(e.rule, bent) if 0 < len(bent) < len(e.rule) else (
        f"{'it' if one else 'they'} " + (
            f"change{'s its' if one else ' their'} "
            "slope" if bent else "switches" if one else "switch"))
    return (f"{' and '.join(e.rule)} {'follows' if one else 'follow'} a rule in "
            f"{called(table[e.lead.group])}: {turns} at "
            f"{e.lead.running} = {cut_words(table[e.lead.running], e.lead)}")


def _each_turns(rule: Sequence[str], bent: Collection[str]) -> str:
    """What each of two reasons does: a yes/no column switches, and an amount starts to rise."""
    return " and ".join(f"{k} {'changes its slope' if k in bent else 'switches'}" for k in rule[:3])


def _why_there(table: ColumnTable, rel: Relations, e: Event, pile: bool = False) -> str | None:
    """What says that something should happen at this point, in words; None if nothing does.

    An outcome may change where a margin changes its sign, but that explains no ``pile``."""
    t = e.lead
    # that a cell is filled in from here on explains a jump of an amount, but attracts nobody
    rule = [k for k in e.rule if not (pile and table[k].transform == "reported")]
    if rule:
        bent = _bending(table, rel, e)
        bends, one = len(bent) == len(e.rule), len(rule) == 1
        if all(table[k].transform == "reported" for k in rule):
            return (f"the rows that report {' and '.join(table[k].source for k in rule[:3])} begin "
                    "or end exactly there")
        if bent and not bends:
            return f"{_each_turns(rule, bent)} exactly there"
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


def _group_of(t: Test) -> str:
    """The group that a test is about, also if it counts the rows of one."""
    return t.group or t.target.removeprefix(f"{ROWS}: ")


def _with_members(table: ColumnTable, t: Test) -> Test:
    """``t`` with everybody in its group, if the search has put the group together."""
    key = _group_of(t)
    members = next((v.members for v in (*table.combined, *table.variables) if v.key == key), ())
    return replace(t, moved=members) if members and not t.moved else t


def _listed(table: ColumnTable, target: str) -> str:
    """What changes, in a list: a column, or the number of rows, perhaps of those in a group."""
    group = target.removeprefix(f"{ROWS}: ")
    return name_of(table[target], table.rows_are) if target in table else (
        target if group == target else f"{ROWS}: {called(table[group])}")


def _also(table: ColumnTable, e: Event, lead: Finding, rest: list[Finding],
          switch: Finding | None) -> list[str]:
    laws = [t for t in e.parts if t.design in LAWS]
    e = replace(e, parts=[t for t in e.parts if t.design not in LAWS])
    out = [f.headline for f in rest]
    if e.calendars:
        out.append("the same along " + " and ".join(dict.fromkeys(e.calendars)))
    for amount, start, end in ((False, "the same break within ", ""),
                               (True, "it also goes with ", ", but less clearly")):
        names = list(dict.fromkeys(called(table[t.group]) for t in e.parts if t.group is not None
                                   and (t.design == "exposure") == amount))
        if names:
            out.append(start + ", ".join(names[:4])
                       + (f" and {len(names) - 4} more" if len(names) > 4 else "") + end)
    told = {f.test.target for f in (lead, *rest, switch) if f is not None}
    more = [t.target for t in e.members if t.clear and t.target not in told]
    names = list(dict.fromkeys(_listed(table, k) for k in more))
    if names:
        shown = ", ".join(names[:6]) + (f" and {len(names) - 6} more" if len(names) > 6 else "")
        out.append(f"also changing here: {shown}")
    return out + _other_laws(table, lead.test, laws)
