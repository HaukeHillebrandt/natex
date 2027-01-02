"""Kink family: what changes at the cutoffs and dates you named?

Every outcome is tested at every named point for a jump in its level and for a bend in its
trend, with the calibrated tests of :mod:`natex.sweep`: a curved background, autocorrelation
along time, repeated rows of one unit, and one correction for all the questions asked. A
change counts as credible only when

* it sits at the named point, not at a clearer break somewhere else,
* rows do not pile up on one side of the point, where they could have chosen their side,
* no column that is not an outcome changes there too and explains it, and no date does,
* a bend is by far the sharpest along the whole curve: smooth curves bend everywhere, too, and
  a hump most of all at its top.

A column that follows the running variable exactly (a benefit schedule, an age limit) is the
policy itself and never an outcome. Its own change at the point is the first stage, and the
bend in an outcome over the bend in the policy is the effect of one unit of the policy.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Collection, Iterable
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from natex.data.parse import date_in, even_dates, is_calendar_counter
from natex.intake.analyst import IntakeReport
from natex.kink import regression_kink
from natex.kink.estimate import fieller
from natex.survey.applicability import FamilyPlan
from natex.survey.families.common import (
    ALPHA,
    FamilyResult,
    NO_OUTCOME_REASON,
    numeric_columns,
    outcome_columns,
)
from natex.survey.registry import FAMILIES, DeclaredInputs, tells_time
from natex.sweep.breaks import scan_breaks
from natex.sweep.columns import (
    ColumnTable,
    Panel,
    Variable,
    build_table,
    even_scales,
    format_number,
)
from natex.sweep.derived import FEW, raw, straight_lines
from natex.sweep.designs import (
    COLUMNS,
    MAX_STEPS,
    Job,
    Test,
    _steps,
    benjamini_hochberg,
    in_classes,
    relations,
    run_job,
)
from natex.sweep.findings import (
    Effect,
    Finding,
    _slope,
    examine,
    most_elsewhere,
    round_number_in,
)
from natex.sweep.local import LocalFit, local_fit, measure, placebo_cutoffs, with_control
from natex.sweep.runner import sweep
from natex.validate.density import RowJump, row_jump
from natex.words import any_of, exact_number

NEAR = 0.015  # a break this close (share of the range) is still at the named point
CLEARLY = 6.0  # by this much in BIC does a break elsewhere describe an outcome clearly better:
# where the named point is right, the best one elsewhere gets that far ahead in up to 5% of tables
SURE = 3.0  # two slopes differ for sure when they are this many standard errors apart
FEW_ROWS, FEW_VALUES = 50, 20  # below either, along a measured variable, chance alone gets
STRICT = 0.01  # under a corrected p of 0.05 in up to 10% of tables: then it takes this
ENOUGH_UNITS = 20  # with fewer repeatedly observed units their differences look like changes
FEW_WRONG = 0.002  # so small a share of rows on the wrong side of a cutoff is not worth a word
MOST = 12  # changes examined per point, clearest first
NAN = float("nan")

_GROUP_CAVEAT = (
    "all rows are tested together, so a change in one group is watered down by the others; if the "
    "policy applies to one group only, compare its bend with that of the others: natex kink "
    "--design dik --group COL"
)


# ---------------------------------------------------------------------------------------
# where to look
# ---------------------------------------------------------------------------------------


def named_points(
    intake: IntakeReport, df: pd.DataFrame, named: dict[str, tuple[float, ...]], what: str
) -> tuple[dict[str, tuple[str, float]], dict[str, str]]:
    """key -> (column, value) of every usable declared point, and why the others are not."""
    numeric, points, skipped = numeric_columns(intake), {}, {}
    for col, values in named.items():
        if col not in df.columns:
            skipped[col] = f"{what} column {col!r} not in the dataset"
        elif col not in numeric:
            skipped[col] = f"{what} column {col!r} is not numeric"
        else:
            for c in values:
                key = col if len(values) == 1 else f"{col}={c:g}"
                points[key if key not in points else f"{col}={c!r}"] = (col, float(c))
    return points, skipped


def _read_in_order(x: np.ndarray) -> bool:
    """One row, or equally many, per step of an even grid: readings taken one after another."""
    values, count = np.unique(x[np.isfinite(x)], return_counts=True)
    if values.size < 20 or np.mean(count == np.median(count)) < 0.9:
        return False
    place = (values - values[0]) / np.diff(values).min()
    return bool(np.allclose(place, np.round(place), atol=1e-3)
                and values.size >= 0.8 * (place[-1] + 1))


def typed_table(
    df: pd.DataFrame, intake: IntakeReport, declared: DeclaredInputs, columns: Collection[str]
) -> ColumnTable:
    """The table of the sweep, told what the survey knows: which columns are time, and the unit.

    What somebody named is used even if it is computed from another column.
    """
    table = build_table(df, keep=[*columns, *declared.outcomes, declared.treatment or ""],
                        totals=False)  # life expectancy itself bends, not its yearly rise
    for col in columns:
        x = df[col].to_numpy(dtype=float, na_value=np.nan)
        v = next((v for v in table.variables if v.key == col), None)
        if v is not None and v.kind == "time":
            continue
        seen = x[np.isfinite(x)]
        years = seen.size and seen.min() >= 1500 and seen.max() <= 2300
        timed = (intake.read_as.get(col) == "date" or declared.time == col
                 or years and is_calendar_counter(col, np.floor(x)))
        if v is None or timed:
            dated = timed and years and np.any(seen % 1)
            v = Variable(col, col, "time" if timed else "numeric", x,
                         "date" if dated else "identity")
            table.variables = [o for o in table.variables if o.key != col] + [v]
    unit = declared.unit or next((u for u, _ in intake.profile.panel_candidates), None)
    if unit in df.columns and (table.panel is None or declared.unit):
        table.units[unit] = pd.factorize(df[unit])[0]
        time = declared.time or (table.panel.time if table.panel is not None else "")
        table.panel = Panel(unit, time, int(table.units[unit].max()) + 1, 0)
    return table


def as_dated(
    table: ColumnTable, named: dict[str, tuple[str, float]]
) -> dict[str, tuple[str, float]]:
    """The named points, with dates as they stand in the table."""
    return {key: (col, date_in(table[col].values, value) if table[col].transform == "date"
                  else value) for key, (col, value) in named.items()}


def on_scale(r: Variable, value: float) -> float:
    """A named value on the scale of its column: on a log scale nothing lies below zero."""
    if r.transform != "log10":
        return value
    return float(np.log10(value)) if value > 0 else -np.inf


def exact(r: Variable, value: float) -> str:
    """A value as somebody would write it: "Jan 2020", "2005", "49.99", "50,000", "1e26"."""
    if r.transform == "date":
        return r.show(value)
    return f"{value:g}" if r.kind == "time" else exact_number(value)


def in_words(r: Variable, value: float) -> str:
    """A named point: "Jan 2020" or "wage = 50,000"."""
    return exact(r, value) if r.transform == "date" else f"{r.key} = {exact(r, value)}"


@dataclass
class _Point:
    """One named cutoff, the rows that can speak about it, and what they said."""

    key: str
    column: str
    value: float  # as declared
    c: float  # on the scale of the running variable
    axis: Variable  # the running variable of all rows
    table: ColumnTable  # here it is blank beyond the neighbouring named cutoffs
    close: list[float]  # named cutoffs too near to be told apart from this one
    problem: str | None = None  # why nothing can be said
    sorting: RowJump | None = None  # did rows choose their side? (measured variables only)
    rules: dict[str, _Policy] = field(default_factory=dict)  # columns that follow the running
    # variable exactly, and what they do at the point
    fixed: list[str] = field(default_factory=list)  # columns that are neither outcome nor policy
    policy: _Policy | None = None  # the first stage
    tests: list[Test] = field(default_factory=list)
    found: dict[tuple[str, str], Test] = field(default_factory=dict)
    left_out: dict[str, str] = field(default_factory=dict)

    @property
    def running(self) -> Variable:
        return self.table[self.column]

    @property
    def timed(self) -> bool:
        return self.running.kind == "time"

    @property
    def serial(self) -> bool:
        """Is this one reading after another, over time or over ages? Neighbours are alike then."""
        return self.table.serial(self.column)

    @property
    def periods(self) -> bool:
        """Is this the time of a panel?"""
        return self.table.periods(self.column)

    def together(self, key: str) -> np.ndarray | None:
        """Which rows hang together when a column is compared along a measured variable."""
        return None if self.serial else self.table.dependent(self.column, key)

    def values(self, key: str) -> np.ndarray:
        """A column as it is compared along the running variable: over time, without its season."""
        return self.table.along(self.column, key).values

    @property
    def words(self) -> str:
        return in_words(self.running, self.value)

    @property
    def sort(self) -> str:
        return "date" if self.timed else "value"

    @property
    def where(self) -> str:
        return ("In " if self.running.transform == "date" else "At ") + self.words

    @property
    def moved(self) -> str:
        """Why the rows on the two sides cannot be compared, if far more are on one of them."""
        rows = self.sorting
        return "" if rows is None or rows.passed is not False else (
            f"the number of rows jumps there too ({rows.ratio:.2g} just above for each one just "
            f"below, p = {rows.p_value:.2g}): rows may have chosen their side")

    def only(self, *keys: str | None) -> ColumnTable:
        """The table with these columns alone, and with the axis that puts a series in order."""
        keep = {*keys, self.table.series}
        return replace(self.table, variables=[v for v in self.table.variables if v.key in keep])

    def others(self, target: str, keys: Iterable[str]) -> list[str]:
        """``keys`` without other forms of ``target``, such as its logarithm: they move with it."""
        return [k for k in keys if k != target
                and not relations(self.only(target, k)).linked(target, k)]

    def fair(self, t: Test) -> ColumnTable:
        """The table for checking one change: without the policy and without the other outcomes.

        They change because of the policy. A change that is gone among rows with the same benefit
        speaks for the benefit, not against it.
        """
        return self.only(t.running, t.target, t.group, *self.others(t.target, self.fixed))

    def job(self, *targets: str) -> Job:
        return Job("its" if self.timed else "rd", self.running.key, targets, at=self.c)


def _point(
    table: ColumnTable, key: str, column: str, value: float, others: list[float],
    rng: np.random.Generator,
) -> _Point:
    """The rows between the neighbouring named cutoffs: their changes are not this one's."""
    table, r = even_scales(table, column), table[column]
    x, lo, hi, close = raw(r), -np.inf, np.inf, []
    for o in others:
        between = (x >= min(o, value)) & (x < max(o, value))
        if between.sum() < 10 or np.unique(x[between]).size < 5:
            close.append(o)
        elif o < value:
            lo = max(lo, o)
        else:
            hi = min(hi, o)
    if r.kind != "time" and _read_in_order(x):
        table = replace(table, series=column)  # whatever the column is called
    c = on_scale(r, value)
    p = _Point(key, column, value, c, r, table.blank(column, ~((x >= lo) & (x < hi))), close)
    if r.kind == "binary":
        p.problem = f"{column} has only 2 different values"
        return p
    here = np.isfinite(p.running.values)
    if not (p.running.values[here] < c).any() or not (p.running.values[here] >= c).any():
        p.problem = "there are no rows on one side of it"
        return p
    unit = None if p.serial else p.table.repeated(column)
    if unit is not None:
        n = np.unique(unit[here & (unit >= 0)]).size
        if n < ENOUGH_UNITS:
            p.problem = (f"its rows come from only {n} values of {table.panel.unit}, too few to "
                         "tell a change from differences between them")
    if not p.serial:
        p.sorting = row_jump(p.running.values, c, rng, unit)
    return p


# ---------------------------------------------------------------------------------------
# the policy: columns that follow the running variable
# ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Policy:
    """What a policy column does at the named point: the first stage."""

    column: str
    exact: bool  # it follows the running variable without error
    kind: str | None  # what changes there: "jump", "kink" or nothing
    left: float  # level (jump) or slope (kink) on either side
    right: float
    se: float  # of their difference: 0 for an exact rule
    curve: bool = False  # it bends, but no more than a smooth curve might
    at: str = ""  # where the rule changes, if that is not the named point

    @property
    def words(self) -> str:
        name = f"whether {self.column}" if self.column.endswith(" is reported") else self.column
        rule = " follows a rule that" if self.exact else ""
        if self.curve:
            return f"{name} bends hardly more than elsewhere, as smooth curves do"
        if self.kind is None:
            return (f"{name}{rule} changes at {self.at}, not here" if self.at else
                    f"{name}{rule} does not change" if self.exact else
                    f"{name} shows no clear change")
        what, of = ("steps", "level") if self.kind == "jump" else ("bends", "slope")
        return (f"{name}{rule} {what} ({of} {format_number(self.left)} to "
                f"{format_number(self.right)}){f' at {self.at}' if self.at else ''}")


def _pieces(point: _Point, v: Variable) -> tuple[np.ndarray, np.ndarray, list, float] | None:
    """The lines that ``v`` follows along the running variable without exception: at most ten
    steps, or at most ten straight lines. None if there are none.

    Returns the values of the running variable, the same with months of equal length, each line
    along those as (first value, end, level at zero, slope), and how far rounding may have moved
    ``v``.
    """
    x, p = raw(point.axis), raw(v)
    ok = np.isfinite(x) & np.isfinite(p)
    x, p = x[ok], p[ok]
    if x.size < FEW or np.ptp(p) == 0:
        return None
    steps = _steps(x, p)
    if steps is not None and steps.size <= MAX_STEPS:
        values, first = np.unique(x, return_index=True)
        ends = [*np.searchsorted(values, steps), values.size]
        flat = [(i, j, float(p[first[i]]), 0.0) for i, j in zip([0, *ends], ends)]
        return values, values, flat, 1e-9 * float(np.ptp(p))
    even = even_dates(x) if point.axis.transform == "date" else x
    found = straight_lines(even, p, exact=True) if point.timed or point.serial else (
        straight_lines(x, p, exact=False, most=9, short=3))  # a tax may have many brackets
    if found is None:
        return None
    values, lines, off = found
    lines = [(i, j, a, b) if abs(b) * np.ptp(values) > off else
             (i, j, a + b * float(values[i:j].mean()), 0.0) for i, j, a, b in lines]
    # flat but for a few rows: a rare event
    return (np.unique(x), values, lines, off) if any(b for _, _, _, b in lines) else None


def _rule(point: _Point, v: Variable) -> _Policy | None:
    """What ``v`` does at the point, if it follows the running variable exactly; None if not.

    Then there is nothing to estimate, and all rows tell what the rule is. It changes at the point
    if some of the rows compared there lie on either side of the change. As for an outcome, a
    change nearby counts, and so does one within two values: a limit of 60 means "from 60" or
    "above 60".
    """
    found = _pieces(point, v)
    if found is None:
        return None
    (named, values, lines, off), r, seen = found, point.axis, point.running.values
    at = int(np.searchsorted(named, point.value))  # the first value from the point on
    if not 0 < at < named.size:  # nobody knows what it does on the other side
        return _Policy(v.key, True, None, NAN, NAN, NAN)
    rows, changes = raw(point.running), []
    c, low, high = np.interp([point.value, np.nanmin(rows), np.nanmax(rows)], named, values)
    for (_, end, a1, b1), (start, _, a2, b2) in zip(lines, lines[1:]):
        x, turn = float(values[start]), b2 - b1
        if abs(a2 - a1 + turn * x) > abs(turn) * (x - values[end - 1]) + 4 * off:
            if not point.timed:  # somewhere between 59.97 and 60.02: at 60
                x = round_number_in(float(values[start - 1]), x, above=True)
            change = x, start, start, "jump", a1 + b1 * c, a2 + b2 * c
        elif turn:  # the lines meet; rounding blurs where, and the values around lie on both
            blur = 4 * off / abs(turn)
            x = round((a1 - a2) / turn, -int(np.floor(np.log10(blur))))
            change = x, *np.searchsorted(values, [x - blur / 2, x + blur / 2]), "kink", b1, b2
        else:
            continue
        changes.append((not low < x <= high, abs(x - c), *change))
    if not changes:
        return _Policy(v.key, True, None, lines[0][3], lines[0][3], 0.0)
    beyond, _, x, first, last, kind, left, right = min(changes)
    x = float(np.interp(x, values, named))
    place, same = exact(r, x), exact(r, x) == exact(r, point.value)
    near = abs(on_scale(r, x) - point.c) <= NEAR * (np.nanmax(seen) - np.nanmin(seen))
    if beyond or not (first - 1 <= at <= last + 1 or same or near):
        return _Policy(v.key, True, None, left, right, 0.0, at=place)
    rows = np.searchsorted(named, rows)
    wrong = np.mean((rows >= min(at, last)) & (rows < max(at, first)))  # on the wrong side
    return _Policy(v.key, True, kind, left, right, 0.0,
                   at="" if same or wrong < FEW_WRONG else place)


def _change_in(point: _Point, v: Variable, rng: np.random.Generator) -> _Policy | None:
    """Does the policy column ``v`` change at the point? None when that cannot be tested."""
    if v.key in point.rules:
        return point.rules[v.key]
    best = min(run_job(point.table, point.job(v.key), rng),
               key=lambda t: t.p_value if np.isfinite(t.p_value) else 2.0)
    if not np.isfinite(best.p_value):
        return None
    x, p, c = raw(point.running), raw(v), point.value
    kind = best.kind if 2 * best.p_value <= ALPHA else None
    fit = measure(x, p, c, kind or "kink", rng, unit=point.together(v.key))
    curve = kind == "kink" and not (
        placebo_cutoffs(x, p, c, "kink", fit.bandwidth).share <= most_elsewhere(fit))
    return _Policy(v.key, False, None if curve else kind, fit.left, fit.right, fit.se, curve)


def _first_stage(
    point: _Point, treatment: str | None, design: set[str], rng: np.random.Generator
) -> _Policy | None:
    """The policy column that changes at the point: the declared one, else any exact rule.

    Where only recipients have an amount, it counts who has one. Age groups are no policy, in
    words or as numbers: some group always begins there.
    """
    def tried(columns: Iterable[Variable]) -> list[_Policy]:  # those that change there first
        found = [_change_in(point, v, rng) for v in columns]
        return sorted((q for q in found if q is not None and np.isfinite(q.left)),
                      key=lambda q: q.kind is None)

    if treatment is not None:
        own = [v for v in point.table.variables if treatment in (v.source, *v.aliases)]
        found = tried(v for v in own if v.transform != "reported") or [
            q for q in tried(v for v in own if v.transform == "reported") if q.exact or q.kind]
        return found[0] if found else None
    levels = Counter(v.source for v in point.table.variables if v.transform != "reported")
    found = tried(v for v in point.table.of_kind("numeric", "binary")
                  if v.key in point.rules and v.source not in design and levels[v.source] <= 2
                  and (point.timed or not in_classes(raw(point.axis), raw(v))))
    return found[0] if found and found[0].kind else None


# ---------------------------------------------------------------------------------------
# the outcomes
# ---------------------------------------------------------------------------------------


def _ask(point: _Point, targets: list[str], rng: np.random.Generator) -> None:
    """Test every outcome at the point; a copy or a rule of the running variable is none."""
    r, ask, rising = point.running, [], []
    for k in targets:
        rel = relations(point.only(r.key, k))
        if k in point.rules or (r.key, k) in rel.rules:
            point.left_out[k] = f"follows {point.column} exactly: a rule or a copy, not an outcome"
        elif not rel.linked(r.key, k):
            ask.append(k)
        elif point.serial:  # a running total or a record: the sweep leaves it out, but it counts
            rising.append(k)
        else:
            point.left_out[k] = f"rises and falls with {point.column} exactly"
    if ask:
        res = sweep(point.table, at=[(r.key, point.value, point.words)], search=False,
                    designs=("rd", "its"), targets=ask, rng=rng)
        point.tests = [Test(**{n: row[n] for n in COLUMNS})
                       for row in res.tests.to_dict("records") if row["target"] in ask]
        point.found = {(t.target, t.kind): t for e in res.events for t in e.members
                       if t.target in ask}
        point.left_out |= {k: "a policy that units adopt one after the other, not an outcome"
                           for k in ask if k not in {t.target for t in point.tests}}
    if rising:
        more = run_job(point.table, point.job(*rising), rng)
        point.tests += more
        point.found |= {(t.target, t.kind): t for t in more if t.p_value <= ALPHA}
    # words and figures must name this point, not the next reading or a round number beside it,
    # and write it as the rest of the survey does: a day by its month
    here = dict(cutoff=point.c, cutoff_ci=(point.c, point.c), gap=(point.c, point.c),
                named=np.nan)
    point.tests = [replace(t, **here) for t in point.tests]
    point.found = {k: replace(t, **here) for k, t in point.found.items()}
    if point.tests and not any(np.isfinite(t.p_value) for t in point.tests):
        point.problem = point.tests[0].reason


def _elsewhere(point: _Point, t: Test, rng: np.random.Generator) -> tuple[str, str] | None:
    """(verdict, reason) when the outcome breaks more clearly at another place than at the named
    point, and that explains the change.

    A level that shifts a year before a date also bends the trend at the date. So the position
    is left free once; when the best one is elsewhere, the named point is tested again, with
    only the rows on its own side of the better break. With few readings the best place is
    uncertain itself. If it is hardly better than the named point, nobody can tell which it was.
    A few odd values at an end often fit better than a bend in the middle, by chance: there a
    change says nothing about the named point, as at the ends of a stretch between known breaks.
    """
    x, y = point.running.values, point.values(t.target)
    known = dict(serial=point.serial, unit=point.together(t.target), periods=point.periods)
    free = scan_breaks(x, y, rng, replicas=19, between=(np.nanmin(x), np.nanmax(x)), **known)
    best = max(free.values(), key=lambda b: b.gain if np.isfinite(b.gain) else -np.inf)
    if not np.isfinite(best.gain):
        return None
    values = np.unique(x[np.isfinite(x)])
    slack = NEAR * float(values[-1] - values[0])
    if best.kind == t.kind == "kink":  # two bends one reading apart look the same
        slack = max(slack, float(np.median(np.diff(values))))
    here, first = np.nanmin(x[x >= t.cutoff]), np.nanmin(x[x > best.cutoff_ci[0]])
    if first - slack <= here <= best.cutoff_ci[1] + slack:
        return None
    side = (x >= best.cutoff) == (t.cutoff >= best.cutoff)
    again = scan_breaks(np.where(side, x, np.nan), y, rng, at=point.c, **known)[t.kind]
    if again.p_value <= ALPHA:
        return None
    there = point.running.show(best.cutoff)
    if best.gain - t.gain > CLEARLY:
        return "null", (f"but the clearer break in {t.target} is at {there}, not at the named "
                        "point")
    return "inconclusive", (f"but a break at {there} describes {t.target} about as well, so "
                            f"nothing ties the change to that {point.sort}")


def _echo(point: _Point, t: Test, rng: np.random.Generator) -> bool:
    """Is a bend only the shadow of a clearer jump of the same outcome there, or a jump of a bend?

    Two free lines measure both at once; the other change is taken out and this one tested again.
    """
    other = "jump" if t.kind == "kink" else "kink"
    twin = point.found.get((t.target, other))
    if twin is None or twin.p_value > t.p_value or t.design == "did":
        return False
    x, y = point.running.values, point.values(t.target)
    (level, slope), (new_level, new_slope) = _measure(point, replace(t, kind="jump"), rng).lines
    change = new_level - level if other == "jump" else (new_slope - slope) * (x - t.cutoff)
    rest = y - np.where(x >= t.cutoff, change, 0.0)
    return not scan_breaks(x, rest, rng, serial=point.serial, unit=point.together(t.target),
                           at=point.c, periods=point.periods)[t.kind].p_value <= ALPHA


def _explained_by(point: _Point, t: Test, width: float, keys: Iterable[str], rng) -> str | None:
    """The column that changes at the point too and takes most of the change in the outcome with
    it when rows are compared at equal values of that column."""
    if point.serial:  # any other trend would do that
        return None
    x, y = point.running.values, point.values(t.target)
    here = np.isfinite(x) & np.isfinite(y)
    worst, least = None, 0.4
    for k in keys:
        z = point.values(k)
        both = here & np.isfinite(z)
        if both.sum() < 0.7 * here.sum():
            continue
        own = local_fit(x, z, t.cutoff, t.kind, bandwidth=width, unit=point.together(k))
        alone = with_control(x, y, t.cutoff, t.kind, width,
                             np.where(both, rng.random(both.size), np.nan))
        kept = with_control(x, y, t.cutoff, t.kind, width, z)
        if own.p_value <= ALPHA and alone != 0 and kept / alone < least:
            worst, least = k, kept / alone
    return worst


def _happened_in(a: _Answer, rng: np.random.Generator) -> str | None:
    """The date at which the outcome changes, if the change at the point is gone without that.

    Whatever grows over the years passes every value at some date. A reform then moves the
    outcome along income as well, although nothing happens at that income.
    """
    point, t = a.point, a.test
    x, y, unit = point.running.values, point.values(t.target), point.together(t.target)
    for when in () if point.serial else point.table.of_kind("time"):
        z, periods = when.values, point.table.periods(when.key)
        found = scan_breaks(z, y, rng, serial=True, replicas=99, periods=periods)
        b = min(found.values(), key=lambda b: b.p_value if np.isfinite(b.p_value) else 2.0)
        size = NAN if not b.p_value <= ALPHA else measure(
            z, y, b.cutoff, b.kind, rng, serial=True, rho=b.rho, periods=periods).estimate
        if not np.isfinite(size):
            continue
        rest = y - size * (np.maximum(z - b.cutoff, 0) if b.kind == "kink" else z >= b.cutoff)
        still = scan_breaks(x, rest, rng, unit=unit, at=point.c)[t.kind].p_value <= ALPHA
        left = measure(x, rest, t.cutoff, t.kind, rng, unit=unit).estimate
        if not (still and left / a.size.estimate > 0.4):
            return when.show(b.cutoff)
    return None


def _trends(point: _Point, t: Test) -> SimpleNamespace | None:
    """Two straight lines through all rows, one on each side, when their slopes surely differ.

    Then "nothing changes" would be wrong, also when the test of a bend does not pass: one line
    describes the rows far worse. A smooth curve may do so as well, and ``p_value`` says how
    often it looks like a bend.
    """
    if t.kind != "kink":
        return None
    x, y = point.running.values, point.values(t.target)
    width = 1.01 * float(np.nanmax(np.abs(x - point.c)))
    two = regression_kink(y, x, policy_kink=1.0, cutoff=point.c, bandwidth=width,
                          clusters=point.together(t.target))
    fresh = (1 - t.rho) / (1 + t.rho) if np.isfinite(t.rho) else 1.0  # what a reading adds
    if not abs(two.tau) * np.sqrt(fresh) >= SURE * two.se:
        return None
    lines = local_fit(x, y, point.c, "jump", bandwidth=width).lines  # the same two, with levels
    return SimpleNamespace(estimate=two.tau, se=two.se, left=lines[0][1], right=lines[1][1],
                           bandwidth=width, lines=lines)


def _judge(a: _Answer, rng: np.random.Generator) -> tuple[str, str]:
    """(verdict, reason) for a change that is there: does it belong to the named point?"""
    point, t, f, width, policy = a.point, a.test, a.finding, a.size.bandwidth, a.point.policy
    if policy is not None and policy.kind is None:
        return "inconclusive" if policy.curve else "null", (
            f"but at that point the policy column {policy.words}, so "
            f"{'this is not' if policy.exact else 'nothing says that this is'} its effect")
    better = None if t.design == "did" else _elsewhere(point, t, rng)
    if better is not None:
        return better
    if f is not None and _echo(point, t, rng):  # two free lines have taken a jump out already
        return "null", f"but it is gone once the clearer change in {t.target} there is taken out"
    if point.moved:
        return "null", f"but {point.moved}"
    date = _happened_in(a, rng)
    if date is not None:
        return "null", (f"but {t.target} changes in {date}, and nothing is left at the named point "
                        f"once that is taken out: {point.column} moves with time, so what happened "
                        "then is the likelier reason")
    why = _explained_by(point, t, width, point.others(t.target, point.fixed), rng)
    if why is not None:
        return "null", (f"but {why} changes there too, and among rows with the same {why} the "
                        "change is mostly gone: the rows on the two sides differ in it (if it is "
                        "the policy, declare it as the treatment; if it is another result of the "
                        "policy, as an outcome)")
    if f is None:  # the trend differs, but its bend is not proven
        return "inconclusive", (
            f"but a smooth curve without a bend looks like that in {t.p_value:.0%} of cases (p "
            f"corrected for all questions {a.q:.2g}), so nothing ties the change to that "
            f"{point.sort}")
    failed = {c.name: c.detail for c in f.checks if c.passed is False}
    if t.kind == "kink" and t.design != "did":
        curve = failed.get("placebo dates") or failed.get("placebo cutoffs")
        if curve:
            return "inconclusive", f"but {curve}, so nothing ties the bend to that {point.sort}"
        if "clear size" in failed:
            return "inconclusive", f"but {failed['clear size']}"
    if f.grade == "weak":
        return "null", f"but {'; '.join(failed.values())}"
    against = list(failed.values())
    twins = point.others(t.target, [k for k, kind in point.found if kind == t.kind])
    other = _explained_by(point, t, width, twins, rng)
    if other is not None:
        against.append(f"mostly gone among rows with the same {other}, which is an objection "
                       f"unless {other} is a result of the policy as well")
    if policy is not None and (policy.kind, t.kind) == ("kink", "jump"):
        against.append(f"{policy.column} only bends there, which cannot make {t.target} jump")
    said, rows = "no check speaks against it", point.sorting
    if against:
        said = f"against it: {'; '.join(against)}"
    if rows is not None and rows.passed is None:
        said += "; whether rows chose their side cannot be judged: " + (
            rows.note or "too few rows to notice if their number doubled there")
    return "credible", said


# ---------------------------------------------------------------------------------------
# the answers
# ---------------------------------------------------------------------------------------


@dataclass
class _Answer:
    """One question (outcome, kind of change, named point), its answer, and what speaks against."""

    point: _Point
    test: Test
    q: float  # p-value corrected for all questions of the family
    size: LocalFit | Effect
    verdict: str = "null"
    why: str = "no clear change"
    finding: Finding | None = None
    changed: bool = False
    trends: SimpleNamespace | None = None  # two straight lines, when only they show the change

    @property
    def tested(self) -> bool:
        return bool(np.isfinite(self.test.p_value))

    @property
    def headline(self) -> str:
        """What is seen, in one line: the title of a figure."""
        t, p = self.test, self.point
        if self.finding is not None:
            return self.finding.headline
        if self.changed and t.kind == "kink":
            sides = "before and after" if p.timed else "below and above"
            return f"The trend in {t.target} is not the same {sides} {p.words}"
        here = p.where[0].lower() + p.where[1:]
        return f"{t.target} changes {here}" if self.changed else (
            f"No clear change in {t.target} {here}")

    @property
    def sentence(self) -> str:
        if self.finding is None:
            seen, v = self.trends or self.size, self.point.table[self.test.target]
            left, right = (_slope(v, self.point.running, s) for s in (seen.left, seen.right))
            slopes = f" ({left} and {right})" if self.test.kind == "kink" else ""
            return f"{self.headline}{slopes}, {self.why}."
        return (f"{self.headline}. {self.finding.sentence} p = {self.test.p_value:.2g}, "
                f"corrected for all questions {self.q:.2g}; {self.why}.")

    def row(self) -> dict:
        """The answer in plain numbers and words."""
        t, r, v, e = self.test, self.point.running, self.point.table[self.test.target], self.size
        unit = f"log10 of {v.key}" if v.transform == "log10" else (
            f"share with {v.key}" if v.kind == "binary" else v.key)
        if t.kind == "kink":
            unit += " per " + ("year" if r.transform == "date" else r.key if r.kind == "time" else
                               f"{'tenfold increase in' if r.transform == 'log10' else 'unit of'} "
                               f"{r.key}")
        return {
            "point": self.point.key, "column": self.point.column, "cutoff": self.point.value,
            "outcome": t.target, "kind": t.kind, "group": t.group, "effect": e.estimate,
            "ci_low": e.ci[0], "ci_high": e.ci[1], "effect_in": unit, "left": e.left,
            "right": e.right, "p_value": t.p_value, "corrected_p": self.q, "n": t.n,
            "n_left": t.n_left, "n_right": t.n_right, "bandwidth": e.bandwidth,
            "changed": self.changed, "verdict": self.verdict, "why": self.why,
            "checks": {c.name: c.passed for c in self.finding.checks} if self.finding else {},
        }

    def per_unit_of_policy(self, rng: np.random.Generator) -> dict:
        """The bend in the outcome over the bend in the policy, when both bend at the point."""
        p, t, e, policy = self.point, self.test, self.size, self.point.policy
        if p.serial or policy is None or (policy.kind, t.kind) != ("kink", "kink"):
            return {}
        # a tenfold increase of the running variable, at the point, in units of it
        units = p.value * np.log(10) if p.running.transform == "log10" else 1.0
        own, own_se, bend = e.estimate / units, e.se / units, policy.right - policy.left
        ratio = own / bend
        if policy.exact:
            ci = sorted(v / units / bend for v in e.ci)
        else:  # both bends are estimated, from the same rows: how do their errors move together?
            rest = measure(raw(p.running), p.values(t.target) - ratio * raw(
                p.table[policy.column]), p.value, "kink", rng, unit=p.together(t.target)).se
            same = (own_se**2 + (ratio * policy.se)**2 - rest**2) / (2 * ratio * own_se * policy.se)
            ci = fieller(own, bend, own_se, policy.se, float(np.clip(same, -1, 1)), 1.96)[1]
        lo, hi = ci or (NAN, NAN)
        return {"policy": policy.column, "policy_bend": bend, "effect_per_unit_of_policy": ratio,
                "per_unit_ci_low": lo, "per_unit_ci_high": hi}

    def drawing(self) -> dict:
        """What a figure needs: the series, the named point, the fitted lines, the finding."""
        p, t, f, size = self.point, self.test, self.finding, self.trends or self.size
        lines = getattr(size, "lines", None) or tuple(
            f.evidence.get("lines", {}).values() if f is not None else ())
        bend = SimpleNamespace(tau=size.estimate, se=size.se) if t.kind == "kink" else None
        return {"key": p.key, "headline": self.headline, "column": p.column, "outcome": t.target,
                "kind": t.kind, "running": p.running.values, "outcome_values": p.values(t.target),
                "cutoff": p.c, "at": exact(p.running, p.value), "bandwidth": size.bandwidth,
                "lines": lines, "estimate": bend, "verdict": self.verdict, "corrected_p": self.q,
                "table": p.table, "finding": f}


def _measure(point: _Point, t: Test, rng: np.random.Generator) -> LocalFit:
    """Size of a change, or of none, with its interval: as the sweep measures its findings."""
    return measure(point.running.values, point.values(t.target), t.cutoff, t.kind, rng,
                   serial=point.serial, unit=point.together(t.target),
                   rho=t.rho if np.isfinite(t.rho) else 0.0, periods=point.periods)


def _answer(point: _Point, t: Test, q: float, rng: np.random.Generator) -> _Answer:
    if not np.isfinite(t.p_value):
        return _Answer(point, t, q, Effect(NAN, NAN, (NAN, NAN), NAN, NAN), "inconclusive",
                       f"could not be tested: {t.reason}")
    if (t.target, t.kind) not in point.found or q > ALPHA:
        a = _Answer(point, t, q, _measure(point, t, rng))
        a.trends = _trends(point, t) if q > ALPHA else None
        if a.trends is not None:
            a.changed = True
            if t.gain > 0 and t.p_value <= 0.5:  # a bend describes it better than any curve
                a.verdict, a.why = _judge(a, rng)
            else:
                a.why = "but a smooth curve without a bend looks like that, too"
        return a
    x = point.running.values[np.isfinite(point.values(t.target))]
    rows, values = np.isfinite(x).sum(), np.unique(x[np.isfinite(x)]).size
    if not point.serial and (rows < FEW_ROWS or values < FEW_VALUES) and q > STRICT:
        few = f"{rows} rows" if rows < FEW_ROWS else f"{values} different values of {point.column}"
        return _Answer(point, t, q, _measure(point, t, rng), "inconclusive", (
            f"but with only {few} chance does that too often (corrected p = {q:.2g}, and here it "
            f"takes {STRICT:g})"), changed=True)
    clearer = sum(o.p_value < t.p_value for o in point.found.values())
    t = point.found[t.target, t.kind]
    a = _Answer(point, t, q, _measure(point, t, rng), "inconclusive",
                f"but only the {MOST} clearest changes at a point are examined", changed=True)
    if clearer < MOST:
        try:
            f = examine(point.fair(t), t, rng,
                        rule=point.policy is not None and point.policy.kind == "kink")
            if np.isfinite(f.effect.estimate):
                a.finding, a.size = f, f.effect
                a.verdict, a.why = _judge(a, rng)
            else:
                a.why = ("but its size cannot be measured: there are too few different values of "
                         f"{point.column} on one side")
        except (ArithmeticError, ValueError, np.linalg.LinAlgError) as e:
            a.why = f"but it could not be checked: {e}"
    return a


def _verdict(
    points: list[_Point], answers: list[_Answer], treatment: str | None,
) -> tuple[str, str]:
    """The family's status and its reason in words; ``answers`` come clearest first."""
    done = [a for a in answers if a.tested]
    head = done[0] if done else None
    tail = "".join(f" {p.words} could not be tested: {p.problem}." for p in points if p.problem)
    if head is not None and head.verdict == "credible":
        more = [a.finding.headline for a in done[1:] if a.verdict == "credible"]
        if more:
            tail = f" Also: {'; '.join(more[:4])}.{tail}"
        policy = head.point.policy
        if policy is None and treatment is not None:
            tail = f" What {treatment} does there could not be tested.{tail}"
        elif policy is None and not head.point.timed:
            tail = (" If one of the columns is the policy that changes there, declare it as the "
                    f"treatment.{tail}")
        elif policy is not None and policy.at:
            tail = (f" {policy.column} changes at {policy.at}, not at the named point: name that "
                    f"value to compare the right rows.{tail}")
        return "credible", head.sentence + tail

    def name(a: _Answer) -> str:
        k = a.test.target
        return k + " on a log scale" * (a.point.table[k].transform == "log10")

    names = list(dict.fromkeys(name(a) for a in done))
    none = "there is no outcome to test" if not done else (
        f"no outcome clearly changes ({', '.join(names[:5])}"
        f"{f' and {len(names) - 5} more' if len(names) > 5 else ''}: tested for a jump and for a "
        f"bend, smallest corrected p = {min(a.q for a in done):.2g})")
    calm = [n for n in names if n not in {name(a) for a in done if a.changed}]
    said = "" if head is None or not head.changed else head.sentence + (
        f" No clear change in {any_of(calm)}." if calm else "")
    usable = next((p for p in points if p.problem is None and p.policy is not None
                   and p.policy.kind is not None and not p.moved), None)
    if usable is not None:
        first = f"{usable.where} {usable.policy.words}"
        return "design", (f"{first}. {said}" if said else f"{first}, but {none}.") + tail
    if said:
        return head.verdict, said + tail
    if done:
        where = [p for p in points if p.problem is None]
        if any(v.kind == "binary" for v in where[0].table.variables):
            tail = f" A change in one group only would not show here.{tail}"
        tail = "".join(f" {p.where} {p.policy.words}" + f", but {p.moved}" * bool(p.moved) + "."
                       for p in where if p.policy) + tail
        return "null", (f"{where[0].where}{''.join(f', {p.words}' for p in where[1:])} "
                        f"{none}.{tail}")
    return "inconclusive", tail.strip()


def run_kink(
    df: pd.DataFrame,
    intake: IntakeReport,
    declared: DeclaredInputs,
    plan: FamilyPlan,
    budget: dict | None,
    fam_rng: np.random.Generator,
    fam_dir: Path,
    artifacts: dict,
) -> FamilyResult:
    named, skipped = named_points(intake, df, declared.cutoffs, "cutoff")
    diagnostics: dict = {"caveats": [FAMILIES["kink"].caveat],
                         "cutoffs": {k: value for k, (_, value) in named.items()}}
    if skipped:
        diagnostics["skipped_cutoffs"] = skipped
    if not named:
        return FamilyResult("kink", "needs_input", diagnostics=diagnostics,
                            reason=f"no usable declared cutoff ({'; '.join(skipped.values())})")

    axes = {col for col, _ in named.values()}
    table = typed_table(df, intake, declared, axes)
    named = as_dated(table, named)

    def keys(names) -> list[str]:
        return list(dict.fromkeys(v.key for n in names for v in table.variables
                                  if n in (v.source, *v.aliases) and v.transform != "reported"))

    treatment = None if declared.treatment in axes else declared.treatment
    policy = keys({treatment} - {None})
    outcomes = outcome_columns(intake, df, declared, exclude=axes)
    targets = [k for k in keys(outcomes) if k not in {*policy, *axes}]
    design = {*axes, declared.unit, table.panel and table.panel.unit}
    clocks = {declared.time, *(c.name for c in intake.profile.columns if tells_time(c))}
    untested = {} if declared.outcomes else {
        c: "read as time; declare it as an outcome if it is one"
        for c in df.columns if c in clocks and c not in axes}
    fixed = [v.key for v in table.variables if v.transform != "reported"
             and v.source not in design and v.key not in (*policy, *targets)
             and (declared.outcomes or v.source in clocks
                  or intake.prep_plan.column_roles.get(v.source) == "covariate")]

    points = [_point(table, key, col, value, [c for o, c in named.values() if o == col
                                              and c != value], fam_rng)
              for key, (col, value) in named.items()]
    for p in points:
        if p.problem is None:
            p.rules = {v.key: rule for v in p.table.of_kind("numeric", "binary")
                       if v.key != p.running.key for rule in [_rule(p, v)] if rule is not None}
            p.fixed = [k for k in fixed if k not in p.rules]
            p.policy = _first_stage(p, treatment, design, fam_rng)
            _ask(p, targets, fam_rng)
    asked = [(p, t) for p in points for t in p.tests]
    if not asked and not any(p.problem or p.policy and p.policy.kind for p in points):
        why = {k: w for p in points for k, w in p.left_out.items()}
        why |= {k: table.skipped[k] for k in outcomes if k in table.skipped}
        return FamilyResult(
            "kink", "needs_input", diagnostics=diagnostics,
            reason="; ".join(f"{k}: {w}" for k, w in why.items()) or NO_OUTCOME_REASON)
    pooled = benjamini_hochberg(np.array([t.p_value for _, t in asked]))
    order = ("credible", "inconclusive", "null")
    answers = sorted((_answer(p, t, float(q), fam_rng) for (p, t), q in zip(asked, pooled)),
                     key=lambda a: (not a.tested, not a.changed, order.index(a.verdict),
                                    a.test.p_value if a.tested else 2.0))
    status, reason = _verdict(points, answers, treatment)
    if skipped:
        reason += f" Not tested: {'; '.join(skipped.values())}."

    diagnostics["caveats"] += [_GROUP_CAVEAT] + [
        f"{p.words} is too close to {', '.join(f'{c:g}' for c in p.close)} to tell their changes "
        "apart" for p in points if p.close]
    best = {p.key: next((a for a in answers if a.point is p), None) for p in points}
    diagnostics["per_cutoff"] = {p.key: {
        "cutoff": p.value, "read_as": "time" if p.timed else "measured variable",
        "status": "inconclusive" if a is None else a.verdict,
        "reason": p.problem or (a.sentence if a is not None and a.changed else
                                "no outcome clearly changes"),
        "policy": None if p.policy is None else p.policy.words,
        "not_outcomes": untested | p.left_out,
        "rows_jump_p": NAN if p.sorting is None else p.sorting.p_value,
    } for p, a in zip(points, best.values())}
    diagnostics["tests"] = [a.row() for a in answers]
    artifacts["cutoffs"] = [a.drawing() for a in answers
                            if a is best[a.point.key] and a.size.bandwidth > 0]
    numbers: dict = {}
    if answers:
        row = answers[0].row()
        numbers = {k: row[k] for k in (
            "column", "cutoff", "outcome", "kind", "effect", "ci_low", "ci_high", "effect_in",
            "p_value", "corrected_p", "n", "bandwidth")}
        if answers[0].verdict == "credible":
            numbers |= answers[0].per_unit_of_policy(fam_rng)
    return FamilyResult("kink", status, reason, key_numbers=numbers, diagnostics=diagnostics)
