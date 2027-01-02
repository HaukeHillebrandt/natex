"""Every design that a table allows, enumerated and tested.

``rd``        any variable against any measured variable: discontinuity or kink
``within``    the same inside every group of a column: a limit that holds in one region only
``corner``    the same among the rows below or above some value of another measured column: help
              from 65 on for low incomes (:mod:`natex.sweep.cuts`); and at the cutoffs of rules
              that need two columns (:mod:`natex.sweep.corners`)
``its``       any variable against time: interrupted time series. Here, in ``did`` and in
              ``arrivals`` a change may also end again (a spell)
``did``       one group against all others, date unknown: difference-in-differences
``subset``    several units against the others, units and date unknown: the scan of SuDDDS
``exposure``  any variable against an amount, date unknown: from when on it matters more or less
              (difference-in-differences with an amount in place of a group)
``policy``    a yes/no column that switches on or off for some units: difference-in-differences
``dose``      an amount that units change in steps, such as a minimum wage or a tax rate: what
              happens for every unit of it, against the units that kept theirs
``waves``     two groups before and after, for tables with two periods or a column
              ``treated × after``: the textbook difference-in-differences
``density``   the number of rows along a measured variable: a jump, or a pile at a round
              value (bunching, avoidance)
``arrivals``  the number of new rows per period, in total and per group
``feast``     the days of Easter, Ramadan, Diwali and the Chinese New Year against the same days
              of the years in which these feasts fall elsewhere, for outcomes and numbers of rows
``trial``     an experiment: one setting against another, for a column that the caller says
              was assigned (``ColumnTable.arms``)

Nobody has to say which column is the treatment. A threshold is searched for in
one column at a time, so what happens to the OTHER columns at that threshold is
a clean second question (``at=``), and a cutoff known in advance — a deadline, an
eligibility limit — is tested without any search penalty. So is zero, where a
margin or a balance changes its sign, and one half of a share.

In a single series (one row per month, or one per age) the columns are only compared
with the axis of the series. Prices that rise together "jump" along each other
wherever one of them jumps in time, which says nothing about either.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, field, fields, replace

import numpy as np
import pandas as pd
from scipy.special import gammaln

from natex.data.parse import dates_to_decimal_years, day_numbers, even_dates, name_words
from natex.data.records import nobody_knows
from natex.estimate.bunching import excess_mass, find_pile
from natex.sweep.breaks import (
    EVERYWHERE,
    LR_CRIT_95,
    MAX_BINS,
    Bins,
    BreakScanner,
    BreakTest,
    no_surer_than_bins,
    refined,
    row_scanner,
    rows_of_series,
    untestable,
)
from natex.sweep.columns import (
    ColumnTable,
    Variable,
    is_clock,
    level_ids,
    rows_needed,
    steps_at,
)
from natex.sweep.comparable import nobody_else, stays, unanswerable
from natex.sweep.cuts import columns_to_cut, corner_tests
from natex.sweep.derived import amount_of, raw, schedule
from natex.sweep.did import (
    AdoptionEffect,
    adoption_effect,
    course_of_others,
    group_break,
    in_turns,
    independent_rows,
    two_periods,
    with_rows,
)
from natex.sweep.dose import DoseEffect, dose_effect, unit_of
from natex.sweep.exposure import exposure_break, exposures, held, outcome_of
from natex.sweep.feasts import FEASTS, around, calendars, days_of, unanswered
from natex.sweep.lots import LEAST, Arrivals, arrivals, by_event, by_the_day
from natex.sweep.season import cycles_of, seasonal
from natex.sweep.since import clearer, parted, since_then
from natex.sweep.spells import SPELL, Scanners, by_counting, counted, exact_ends, in_series
from natex.sweep.subset import FEWEST_PERIODS, FEWEST_UNITS, Subset, subset_break
from natex.sweep.trial import compare

KINDS = ("jump", "kink")
TIMED = (*KINDS, SPELL)  # what happens in time can end again; along a measured value that is a hump
KINDS_OF = {"policy": ("jump",), "waves": ("jump",), "trial": ("jump",), "subset": ("jump",),
            "feast": ("jump",), "corner": ("jump",), "dose": ("jump",), "density": ("jump", "pile"),
            "its": TIMED, "did": TIMED, "arrivals": TIMED}
ROWS = "number of rows"
REFINE_BELOW = 0.05  # only breaks worth reporting get an exact position
SMOOTH = 0.02  # p-value of "the gap to the others is a smooth curve" up to which it broke
MOST_PLACES = 10  # dates at which that is asked, where periods were put together
FEWEST_ROWS = 20  # of a unit whose rows are counted
MAX_STEPS = 10  # a rule has a few steps; more means "the same quantity, rounded"
ROWS_A_STEP = 20  # that a rule has for each of its limits
UNITS_COUNTED = 20  # units of a panel whose number is counted along a measured variable, at least
PARTS = 500  # of them: these show how the numbers of units in neighbouring bins go together
BY_LUCK = 0.001  # how often rows in any order may look like a rule
AXIS = 10  # distinct values a variable needs before a break along it can be searched
# complete rows, when not 20: two curves through a cloud, not a series
ROWS_NEEDED = {"rd": 40, "within": 100}
UNITS_NEEDED = 12  # units of a panel in a group: a break has to repeat itself in several of them
MOST_LEVELS, MOST_GROUPS = 12, 24  # groups of one column, and of all columns together
# Which groups are worth a full search? First the gain of the averages in a few bins, then some
# replicas and more replicas, each with the p-value up to which it goes on. Whoever stops here has
# a large p-value. The first look overlooked 2 of 644 breaks with p <= 0.01, but none of the 301
# with p <= 0.003
LOOK_BINS, LOOK_GAIN, LOOKS = 60, 3.0, ((99, 0.03), (499, 0.006))
SHORT, MOST_PERIODS = 3, 200  # periods a policy panel needs, and how many it may have
MORE_CALENDARS = 1999  # a feast is moved so often if a few hundred times leave it clear
NATURAL = ("zero", "one half")  # thresholds that no data had to show
# yes/no variables that say what kinds of rows there are: how the table is made up, no response
KINDS_OF_ROWS = ("level", "reported")
LEVEL = 0.05  # share of false alarms that is allowed, unless a run says otherwise


@dataclass(frozen=True)
class Job:
    design: str
    running: str
    targets: tuple[str, ...]
    group: str | None = None  # the group (did), the policy column (policy) or the amount (dose)
    unit: str | None = None  # panel unit of a policy job, or of one about an amount
    at: float | None = None  # cutoff fixed in advance, on the variable's own scale
    label: str | None = None  # what fixed it
    groups: tuple[str, ...] = ()  # the groups that are searched one by one (within), or the
    # columns that are cut to make groups (corner)
    named: bool = False  # by a person, not by a rule in the table or the number zero
    between: tuple[float, float] | None = None  # only rows from here to there count
    outside: tuple[tuple[float, float], ...] = ()  # none from here up to there: what ended again
    without: tuple[str, ...] = ()  # units that are known to change at another date (subset)
    barred: tuple[tuple[str, str], ...] = ()  # (column, target): one says something of the other
    end: float | None = None  # with ``at``: a change that ends again, at this first value after it
    only: tuple[str, ...] = ()  # of the kinds of changes, if not all of them are asked for

    @property
    def kinds(self) -> tuple[str, ...]:
        """What is asked. One place that is fixed in advance stands for a change that lasts, and
        two of them for one that ends."""
        if self.end is not None or self.only:
            return self.only or (SPELL,)
        kinds = KINDS_OF.get(self.design, KINDS)
        return kinds if self.at is None else tuple(k for k in kinds if k != SPELL)

    @property
    def ends(self) -> tuple[float, float] | None:
        return None if self.end is None else (self.at, self.end)

    @property
    def places(self) -> tuple[float, ...]:
        return tuple(x for x in (self.at, self.end) if x is not None)


@dataclass(frozen=True)
class Test:
    """One question asked of the data and its answer."""

    design: str
    running: str
    target: str
    kind: str
    group: str | None
    unit: str | None
    cutoff: float
    cutoff_ci: tuple[float, float]
    gap: tuple[float, float]
    gain: float
    p_value: float
    p_sharp: float
    rho: float
    df: int  # flexibility of the background: 0 flat, 1 straight, 2+ curved
    n: int
    n_left: int
    n_right: int
    label: str | None
    reason: str | None
    q_value: float = float("nan")
    within: str | None = None  # units are only compared with others of the same value of it
    moved: tuple[str, ...] = ()  # the units that changed together (subset)
    without: tuple[str, ...] = ()  # those that changed at another date, and are no comparison
    level: float = LEVEL  # up to this q-value (or p-value) the answer is yes
    counts: str = "rows"  # what n, n_left and n_right are a number of
    rows: int = 0  # of the table, with all values that the question needs
    named: float = float("nan")  # the place that a person named, on the scale of ``running``
    # the same series breaks at the ends of this stretch as well, so only what lies inside counts
    between: tuple[float, float] | None = None
    outside: tuple[tuple[float, float], ...] = ()  # what happened then ended again: left out
    end: float = float("nan")  # first value after a change that lasts only for a while
    beside: float = float("nan")  # the lasting change that describes the series together with it
    lone: float = float("nan")  # the gain of the best one without such a lasting change
    adoption: AdoptionEffect | DoseEffect | None = field(default=None, repr=False, compare=False)
    # what a policy did, with the assignments behind the p-value: the checks use the same ones
    laws_out: tuple[tuple[str, int, int], ...] = field(default=(), repr=False)
    # laws whose effect is taken out: how many units got both, and at most so many periods apart

    @property
    def clear(self) -> bool:
        """Is the answer yes? Else chance does as much too often, given all that was asked."""
        return bool((self.q_value if np.isfinite(self.q_value) else self.p_value) <= self.level)

    def row(self) -> dict:
        """The line that a table of tests has for it."""
        return {k: getattr(self, k) for k in COLUMNS}


COLUMNS = tuple(f.name for f in fields(Test) if f.name not in ("adoption", "laws_out"))


def benjamini_hochberg(p: np.ndarray, kind: np.ndarray | None = None) -> np.ndarray:
    """False-discovery-rate adjusted p-values; NaN in, NaN out.

    With ``kind``, one label per question, every kind of question gets an equal part of the
    allowed false alarms however many questions it has (Genovese, Roeder and Wasserman 2006).
    Otherwise the thousands of questions about groups of rows drown the few about dates. No
    correction makes a result look better than it did without one.
    """
    alone = np.array(p, dtype=float)
    p, q = alone.copy(), np.full(alone.shape, np.nan)
    ok = np.flatnonzero(np.isfinite(p))
    if ok.size:
        if kind is not None:
            _, at, size = np.unique(np.asarray(kind)[ok], return_inverse=True, return_counts=True)
            p[ok] *= size[at] * size.size / ok.size  # divided by weights that average one
        order = ok[np.argsort(p[ok], kind="stable")]
        scaled = p[order] * ok.size / np.arange(1, ok.size + 1)
        q[order] = np.minimum(1.0, np.minimum.accumulate(scaled[::-1])[::-1])
    return np.maximum(q, alone)


# ---------------------------------------------------------------------------------------
# which pairs carry no information
# ---------------------------------------------------------------------------------------


@dataclass
class Relations:
    """Pairs that are the same quantity, and columns that follow a rule."""

    same: set[tuple[str, str]] = field(default_factory=set)  # (finer, coarser or equal)
    apart: set[tuple[str, str]] = field(default_factory=set)  # yes/no columns, never both yes
    rules: dict[tuple[str, str], list[float]] = field(default_factory=dict)
    schedules: set[tuple[str, str]] = field(default_factory=set)  # rules that bend, not switch
    two: list = field(default_factory=list)  # rules that need two columns (natex.sweep.corners)

    def in_steps(self, r: Variable, v: Variable) -> bool:
        """A number that stays the same for some time and then is another one. That may be a law,
        such as a minimum wage, or the staff of an office: no table says which."""
        key = r.key, v.key
        return r.kind == "time" and v.kind == "numeric" and key in self.rules and (
            key not in self.schedules)

    def linked(self, a: str, b: str) -> bool:
        return any((a, b) in s or (b, a) in s for s in (self.same, self.apart))


def _steps(x: np.ndarray, y: np.ndarray) -> np.ndarray | None:
    """Positions where y changes along x, when y is a step function of x.

    Three deaths among a thousand incomes are none: sorted by income they come and go six times,
    as in any other order. Steps change y less than half as often as rows in any order would.
    """
    order = np.lexsort((y, x))
    xs, ys = x[order], y[order]
    change = np.flatnonzero(ys[1:] != ys[:-1]) + 1
    tied = xs[change] == xs[change - 1]
    count = np.unique(y, return_counts=True)[1]
    in_any_order = x.size - float(count @ count) / max(x.size, 1)
    most = min(0.2 * x.size, max(1.0, 0.5 * in_any_order))
    return None if tied.any() or change.size > most else xs[change]


def _by_luck(x: np.ndarray, y: np.ndarray) -> bool:
    """Is y a step function of x as columns are that only go along with it, or not even that?

    A rule is one limit, or two or three, with many rows for each. Answers that get better with the
    number of examples also stand in some order: sorted by them the examples were 0, 1, 0, 5, 1 and
    5. So where there are more limits no value comes back, except on the way down of a benefit that
    rises and falls once; or every stretch is long, as between two lockdowns. And rows in any order
    must hardly ever have as few steps: with R runs of L values there are at most
    L (L - 1)^(R - 1) n^(R - L) of the n! / (n1! n2! ...) orders.
    """
    y = y[np.lexsort((y, x))]
    first = np.r_[0, np.flatnonzero(y[1:] != y[:-1]) + 1]
    way, steps = np.diff(np.sign(np.diff(y[first]))), first.size - 1
    if y.size < ROWS_A_STEP * steps or steps > 3 and np.count_nonzero(way) > 1 and (
            np.diff(np.r_[first, y.size]).min() < ROWS_A_STEP):
        return True
    size = np.unique(y, return_counts=True)[1]
    log = np.log(size.size) + steps * np.log(max(size.size - 1, 1)) + (
        first.size - size.size) * np.log(y.size) - gammaln(y.size + 1) + gammaln(size + 1).sum()
    return bool(log > np.log(BY_LUCK))


def _names_a_value(x: np.ndarray, y: np.ndarray, distinct: int) -> bool:
    """Is y 1 (or 0) in rows that share one value of x, or two, and hardly anywhere else?

    Forty copies of one machine have one efficiency. Their name says which rows lie at that value
    and is no rule about it: a rule holds from some value on. ``distinct``: number of values that
    x has in the whole table, since years of school are few for everybody.
    """
    if distinct <= 30:
        return False
    for side in (y == 0, y == 1):
        count = np.sort(np.unique(x[side], return_counts=True)[1])
        if count[-1] >= 5 and count[-2:].sum() > 0.8 * side.sum():
            return True
    return False


def _slips(y: np.ndarray, most: int) -> np.ndarray:
    """Rows, sorted along x, that lie alone among those of another class: up to ``most`` typing
    errors, or none at all if there are more."""
    new = np.r_[True, y[1:] != y[:-1]]
    size, value = np.bincount(np.cumsum(new) - 1), y[new]
    kind, of = np.unique(value, return_inverse=True)
    if not kind.size < value.size <= kind.size + 2 * most:
        return np.zeros(y.size, dtype=bool)
    largest = np.zeros(kind.size, dtype=int)
    np.maximum.at(largest, of, size)
    between = np.r_[False, value[2:] == value[:-2], False]
    odd = (size <= most) & (between | (size < largest[of]))
    return odd[np.cumsum(new) - 1] & (size[odd].sum() <= most)


def in_classes(x: np.ndarray, y: np.ndarray) -> bool:
    """Is y the variable x itself, cut into four classes or more, or the names of such classes?

    An age by decades, the fifth of all incomes, the lower limits of brackets. The steps between
    classes are all of one size, or every value lies within its own class. Whole numbers that go
    up and down more than once over six classes are names, as of the groups that the codes of
    occupations lie in; so are the first digits of the codes. An amount that follows a rule goes up
    and down again at most. Three typing errors among thousands of rows do not change that.
    """
    ok = np.isfinite(x) & np.isfinite(y)
    order = np.lexsort((y[ok], x[ok]))
    x, y = x[ok][order], y[ok][order]
    most = min(3, x.size // 1000)
    fits = ~_slips(y, most)
    x, y = x[fits], y[fits]
    first = np.flatnonzero(y[1:] != y[:-1]) + 1  # the first row of every class but the lowest
    if not 3 <= first.size < np.unique(y).size or (x[first] == x[first - 1]).sum() > most:
        return False
    value = y[np.r_[0, first]]
    size = np.diff(value)
    whole = np.allclose(value, np.round(value), rtol=1e-9)  # 7.000000000000001 comes from a log
    if whole and size.size >= 5 and np.diff(size > 0).sum() > 1:
        return True
    return bool(np.allclose(size, size[0]) or whole and any(
        np.all(np.round(y) == np.round(x, 6) // 10**k) for k in range(1, 7)) or
                np.all(value[1:] >= x[first - 1]) and np.all(value[:-1] <= x[first]))


def _grows(table: ColumnTable, clock: Variable, v: Variable) -> bool:
    """Does a column rise in every period of a series, but not like a clock? A level with little
    noise around a steep trend does, and it can still jump."""
    if clock.kind != "time" or v.kind != "numeric":
        return False
    y = raw(v)[np.argsort(clock.values, kind="stable")]
    return not is_clock(np.diff(y[np.isfinite(y)]))


def _recurring(table: ColumnTable, v: Variable) -> bool:
    """Does a column switch back and forth along the series? A policy that starts once does so
    at one value of everything else that grows, but is no function of it."""
    y = v.values[np.argsort(table[table.series].values, kind="stable")]
    y = y[np.isfinite(y)]
    return int((y[1:] != y[:-1]).sum()) >= 4


def _alternatives(table: ColumnTable, least: int = 10) -> set[tuple[str, str]]:
    """Yes/no columns that are never both yes, though chance would make it happen often.

    A primary and a secondary seat belt law, or one column per brand: where one begins the
    other ends by definition.
    """
    flags = [v for v in table.of_kind("binary") if v.transform in ("flag", "level")]
    if len(flags) < 2:
        return set()
    k = len(flags)
    both, known, ones = np.zeros((k, k)), np.zeros((k, k)), np.zeros((k, k))
    for rows in np.array_split(np.arange(table.n), max(1, table.n // 20_000)):
        y = np.stack([v.values[rows] for v in flags]).astype(np.float32)
        seen = np.isfinite(y).astype(np.float32)
        yes = np.where(seen > 0, y, 0)
        both += yes @ yes.T
        known += seen @ seen.T
        ones += yes @ seen.T  # yes in the first, known in the second
    with np.errstate(invalid="ignore"):
        chance = ones * ones.T / known
    pairs = np.argwhere(np.triu((both == 0) & (chance >= least), 1))
    return {(flags[i].key, flags[j].key) for i, j in pairs if flags[i].source != flags[j].source}


def two_traits(x: np.ndarray, y: np.ndarray) -> bool:
    """Does nearly every value of ``y`` come with one value of ``x`` alone, but in another order?

    With five rows for each person every income goes with one distance, as every age goes with one
    age group. But a group holds several ages, and a copy keeps the order: one in other units
    exactly, and the same price looked up by somebody else nearly.
    """
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = np.unique(np.column_stack([x[ok], y[ok]]), axis=0).T  # sorted by x
    if 2 * np.unique(y).size <= y.size or (np.diff(y) >= 0).all() or (np.diff(y) <= 0).all():
        return False
    return bool(np.corrcoef(_ranks(x), _ranks(y))[0, 1] ** 2 <= 0.98)


def _both_rows(table: ColumnTable) -> tuple[np.ndarray, np.ndarray]:
    """The first and the second row of every unit that has two."""
    if table.pairs is None:
        return (np.zeros(0, dtype=int),) * 2
    order = np.argsort(table.pairs, kind="stable")
    order = order[table.pairs[order] >= 0]
    _, start, size = np.unique(table.pairs[order], return_index=True, return_counts=True)
    return order[start[size == 2]], order[start[size == 2] + 1]


def _made_of_two(table: ColumnTable) -> set[tuple[str, str]]:
    """Of units seen twice: (what is measured, yes/no column that is made of it), such as "passed"
    for a score of 50 and more afterwards, or "improved". Nothing happened to these groups."""
    if table.pairs is None:
        return set()
    one, two = _both_rows(table)
    groups = [g for g in table.of_kind("binary") if np.array_equal(
        g.values[one], g.values[two], equal_nan=True)]
    out = set()
    for v in table.variables:
        if v.kind == "time" or np.array_equal(v.values[one], v.values[two], equal_nan=True):
            continue
        for x in (v.values[one], v.values[two], v.values[two] - v.values[one]):
            for g in groups:
                on, off = (x[(g.values[one] == k) & np.isfinite(x)] for k in (1, 0))
                if min(on.size, off.size) >= 5 and (
                        on.min() > off.max() or on.max() < off.min()):
                    out.add((v.key, g.key))
    return out


def relations(table: ColumnTable) -> Relations:
    """Find rounded or rescaled copies of a variable and columns assigned by a cutoff rule."""
    rel = Relations(apart=_alternatives(table))
    axes = table.of_kind("time", "numeric")
    ranks = {v.key: _ranks(v.values) for v in table.variables
             if v.kind != "binary" and np.isfinite(v.values).all()}
    for a in axes:
        for b in table.variables:
            if a is b or a.source == b.source:
                continue
            ok = np.isfinite(a.values) & np.isfinite(b.values)
            n = int(ok.sum())
            if n < 20:
                continue
            x, y = a.values[ok], b.values[ok]
            levels = np.unique(y).size
            if levels < 2 or x.min() == x.max():
                continue
            exact = a.kind == "time" or table.series is not None
            # 100 for every year above 60 goes in steps of one size, too, but has a corner
            if a.kind == b.kind == "numeric" and levels <= 0.2 * n and \
                    table.series in (None, a.key) and in_classes(raw(a), raw(b)) and \
                    schedule(raw(a)[ok], raw(b)[ok], exact=exact, bends=True) is None:
                rel.same.add((a.key, b.key))
                continue
            if b.kind != "binary":
                xr, yr = (ranks[v.key] if n == table.n else _ranks(v.values[ok]) for v in (a, b))
                if np.corrcoef(xr, yr)[0, 1] ** 2 > 0.99999 and not (
                        table.series in (a.key, b.key) and _grows(table, *((
                            a, b) if a.key == table.series else (b, a)))):
                    rel.same.add((a.key, b.key))
                    continue
                if b.kind == "numeric" and (b.key, a.key) not in rel.rules and \
                        table.series in (None, a.key):
                    u, v = raw(a)[ok], raw(b)[ok]
                    even = even_dates(u) if a.transform == "date" else u
                    bends = schedule(even, v, exact=exact)
                    if bends is not None:
                        bends = np.interp(bends, np.sort(even), np.sort(u)).tolist()
                    if bends is None and u.min() > 0:  # the log of an amount with a cap
                        bends = schedule(np.log(u), v, exact=exact)
                        bends = None if bends is None else [float(np.exp(c)) for c in bends]
                    if bends is not None:
                        rel.rules[(a.key, b.key)] = [float(np.log10(c)) if a.transform == "log10"
                                                     else c for c in bends]
                        rel.schedules.add((a.key, b.key))
                        continue
            if levels > 0.2 * n:
                continue
            steps = _steps(x, y)
            if steps is None:
                continue
            if steps.size <= MAX_STEPS and b.kind != "time":
                if b.transform == "level" and (not (b.outcome or b.law) or nobody_knows(b.level)):
                    continue  # where the schools of district 82010 lie is no rule
                if a.kind == "numeric" and steps.size > 2 * (levels - 1):
                    continue  # a rule goes up and down again at most, and not back and forth
                if a.key != table.series and _by_luck(x, y):
                    continue
                if a.kind == "numeric" and b.kind == "binary" and (
                        _names_a_value(x, y, _distinct(a))):
                    rel.same.add((a.key, b.key))
                    continue
                if table.series in (None, a.key) or _recurring(table, b):
                    rel.rules[(a.key, b.key)] = [float(s) for s in steps]
            elif steps.size < 1.05 * levels + 1:  # 2021, 2022, ... of a date
                rel.same.add((a.key, b.key))
    rel.same -= {(a, b) for a, b in rel.same if table[a].kind == table[b].kind == "numeric"
                 and two_traits(table[a].values, table[b].values)}
    _whole_classes(table, rel)
    for a, b in list(rel.rules):  # what those get who are given something is no outcome either
        if table[b].kind == "binary":
            rel.same |= {(a, v.key) for v in table.of_kind("numeric") if a != v.key and (
                a, v.key) not in rel.rules and amount_of(v.values, table[b].values)}
    rel.same |= _made_of_two(table)
    for when, column in _names_of_periods(table):
        rel.same |= {(when, v.key) for v in table.variables if v.source == column
                     and v.transform == "level" and (when, v.key) not in rel.rules}
    return rel


def _names_of_periods(table: ColumnTable, least: int = 10) -> list[tuple[str, str]]:
    """(time, column) for categories that only say when: the largest machine of its day, the
    version that was new. Their values follow one another, so each of them "jumps" at its turn."""
    out = []
    for t in table.of_kind("time"):
        for column in table.categories:
            names = table.labels(column)
            ok = np.isfinite(t.values) & (names != None)  # noqa: E711
            level, ids, count = np.unique(names[ok].astype(str), return_inverse=True,
                                          return_counts=True)
            often = count[ids] >= least
            if (count >= least).sum() < 3:
                continue
            rank, ids = _ranks(t.values[ok][often]), ids[often]
            if rank.min() == rank.max():
                continue
            size = np.bincount(ids, minlength=level.size)
            mean = np.bincount(ids, rank, minlength=level.size) / np.maximum(size, 1)
            if np.var(rank - mean[ids]) <= 0.1 * np.var(rank):
                out.append((t.key, column))
    return out


def _whole_classes(table: ColumnTable, rel: Relations) -> None:
    """A rule that hands out classes hands out all of them: micro, small and large firms by size.
    That the rows with one of many tasks all lie above some value is a finding, not a rule."""
    for a, column in {(a, table[b].source) for a, b in rel.rules if table[b].transform == "level"}:
        levels = [v for v in table.variables if v.source == column and v.transform == "level"]
        ordered = np.any([v.values == 1 for v in levels if (a, v.key) in rel.rules], axis=0)
        known = np.any([v.values == 1 for v in levels], axis=0) & np.isfinite(table[a].values)
        if ordered[known].mean() < 0.8:
            for v in levels:
                rel.rules.pop((a, v.key), None)


def _ranks(x: np.ndarray) -> np.ndarray:
    _, inverse, count = np.unique(x, return_inverse=True, return_counts=True)
    return (np.cumsum(count) - (count - 1) / 2.0)[inverse]


# ---------------------------------------------------------------------------------------
# planning
# ---------------------------------------------------------------------------------------


def _distinct(v: Variable) -> int:
    return np.unique(v.values[np.isfinite(v.values)]).size


def _axes(table: ColumnTable, rel: Relations) -> list[Variable]:
    """Running variables: one per piece of information, with enough distinct values."""
    if table.series is not None:
        return [table[table.series]]
    out: list[Variable] = []
    for v in table.of_kind("time", "numeric"):
        if _distinct(v) < AXIS or v.law:  # where a law stands is a treatment, and no place
            continue
        if any((o.key, v.key) in rel.same for o in table.variables if o is not v and
               ((v.key, o.key) not in rel.same or o in out)):
            continue
        out.append(v)
    return out


SHARES = {"share", "percent", "pct", "perc", "percentage", "vote", "votes", "fraction",
          "proportion"}


def natural_points(table: ColumnTable, rel: Relations) -> list[tuple[str, float, str]]:
    """(running variable, cutoff, label) for thresholds that nobody has to look for.

    Zero, for what can be positive or negative: a vote margin, a profit, a distance to a limit.
    One half, for shares: a majority. Both need a tenth of the rows on either side. Numbers up
    to 100 are shares when their name says so; ages and test scores are not.
    """
    out = []
    for v in _axes(table, rel) if table.series is None else []:
        if v.kind != "numeric" or v.transform != "identity":
            continue
        x = v.values[np.isfinite(v.values)]
        points = [(0.0, "zero")] if x.min() < 0 else []
        if x.min() >= 0 and x.max() <= 1:
            points = [(0.5, "one half")]
        elif x.min() >= 0 and 50 < x.max() <= 100 and (
                name_words(v.source) & SHARES or "%" in v.source):
            points = [(50.0, "one half")]
        out += [(v.key, c, label) for c, label in points
                if min((x < c).mean(), (x > c).mean()) >= 0.1]
    return out


def _policy(table: ColumnTable, t: Variable, column: Variable, named: bool = False
            ) -> tuple[str, str] | None:
    """(unit, variable) when units adopt or drop the policy in ``column`` over time ``t``.

    A policy is a property of a unit and a period, and it switches once: with
    one row per unit and period every yes/no column has the first property, so
    the second one tells a policy from an attribute that comes and goes. A
    policy that ends is examined through the variable "end of ...".

    A temporary policy switches twice, and a lockdown may come back. What tells it from an
    attribute is the calendar: it starts and ends in the same periods wherever it applies, or
    somebody has named it, or another column says from then on that it has been in force.
    """
    ok = np.isfinite(t.values) & np.isfinite(column.values)
    when, period = np.unique(t.values[ok], return_inverse=True)
    if when.size > MOST_PERIODS:
        return None
    for name in table.grouping():
        ids = table.units[name]
        use = ids[ok] >= 0
        if use.sum() < 40:
            continue
        cell = ids[ok][use] * when.size + period[use]
        rows = np.bincount(cell)
        seen = np.flatnonzero(rows)
        mean = np.bincount(cell, column.values[ok][use])[seen] / rows[seen]
        if np.mean((mean == 0) | (mean == 1)) < 0.98:
            continue
        unit, on = seen // when.size, (mean >= 0.5).astype(int)  # sorted by unit, then time
        same = unit[1:] == unit[:-1]
        up, down = same & (np.diff(on) > 0), same & (np.diff(on) < 0)
        ups, downs = (np.bincount(unit[1:][x], minlength=unit.max() + 1) for x in (up, down))
        moved = ups + downs > 0
        if not moved.any():
            continue
        if np.mean((ups == 1)[moved] & (downs == 0)[moved]) >= 0.8:
            return name, column.key
        if np.mean((downs == 1)[moved] & (ups == 0)[moved]) >= 0.8:
            return name, table.ended(column.key).key
        begins = np.full(moved.size, -1)
        begins[unit[::-1]] = on[::-1]  # the first period of each unit is written last
        suspended = np.mean(begins[moved] == 1) >= 0.8  # in force elsewhere, and not always here
        never, always = ((begins[~moved] == k).sum() for k in (0, 1))
        once = (begins == suspended) & ((downs if suspended else ups) == 1) & (
            (ups if suspended else downs) <= 1)
        if np.mean(once[moved]) >= 0.8:
            twice = once & (ups + downs == 2)
            known = named or column.once is not None or _same_dates(
                seen, on != suspended, when.size, twice)
        else:  # more than once, or it ends in some units and starts in others
            suspended &= always > never
            others = always if suspended else never
            alike = _same_dates(seen, on != suspended, when.size, moved, least=2)
            known = others >= 2 if alike else named
        if known:
            return name, table.ended(column.key).key if suspended else column.key
    return None


def _same_dates(cell: np.ndarray, on: np.ndarray, periods: int, who: np.ndarray, least: int = 1
                ) -> bool:
    """Does a policy start and end in the same periods in at least four of five cases?

    ``cell`` = unit * periods + period of every average, in order, and ``on`` whether the policy
    was in force then. Where a unit has no row it may have started, or ended, in between. No unit
    has more stretches than there are common ones, each of them in ``least`` units or more.
    """
    use = who[cell // periods]
    unit, when, on = cell[use] // periods, cell[use] % periods, on[use]
    edge = np.r_[True, unit[1:] != unit[:-1]]
    first = np.flatnonzero(on & (edge | ~np.r_[False, on[:-1]]))
    last = np.flatnonzero(on & (np.r_[edge[1:], True] | ~np.r_[on[1:], False]))
    before = np.where(edge[first], -1, when[first - 1])  # the last period without it, if known
    after = np.where(np.r_[edge[1:], True][last], periods, when[(last + 1) % when.size])
    pairs, count = np.unique(np.c_[when[first], after], axis=0, return_counts=True)
    most = np.argsort(-count, kind="stable")[:np.unique(unit[first], return_counts=True)[1].max()]
    start, end = pairs[most[count[most] >= least]].T
    fits = (before[:, None] < start) & (start <= when[first][:, None]) & (
        when[last][:, None] < end) & (end <= after[:, None])
    return bool(fits.any(axis=1).mean() >= 0.8)


CALENDAR = {"year", "yr", "date", "month", "quarter", "week", "day", "wave", "period", "round"}


def _tells_time(v: Variable) -> bool:
    """A yes/no column that says when a row was observed: "post", "year = 87"."""
    return v.after is not None or v.level is not None and bool(name_words(v.source) & CALENDAR)


def _period_and_group(table: ColumnTable, a: Variable, g: Variable, product: str) -> bool:
    """Is ``a`` a period and ``g`` a group of people, by what the rows look like?

    The same kind of people is asked before and after, so nearly all other columns are alike
    (a quarter of them, or two, may be effects). Groups of people differ in most of them.
    """
    ours = {table[k].source for k in (a.key, g.key, product)}
    size, clear = {a.key: [], g.key: []}, {a.key: [], g.key: []}
    for v in table.of_kind("numeric", "binary"):
        for f in (a, g) if v.source not in ours else ():
            ok = np.isfinite(v.values) & np.isfinite(f.values)
            y, on = v.values[ok], f.values[ok] == 1
            least = min(on.sum(), (~on).sum())
            if least >= 20 and y.std() > 0:
                size[f.key].append(abs(y[on].mean() - y[~on].mean()) / y.std())
                clear[f.key].append(size[f.key][-1] * np.sqrt(on.mean() * (~on).mean() * y.size))
    k = len(size[a.key])
    if k < 5:
        return False
    alike = k - max(2, k // 4)
    return bool(np.sort(size[a.key])[alike - 1] <= 0.1 and np.sort(clear[a.key])[alike - 1] <= 3
                and np.median(clear[g.key]) > 3)


def _waves(table: ColumnTable, rel: Relations) -> list[tuple[Variable, Variable]]:
    """(after, group) pairs that make a two-by-two comparison.

    A column ``treated × after`` declares one; when the names do not say which of the two is
    the period, it is the one whose rows are alike in everything else. In a table with just two
    periods every other yes/no column is a group that may have changed differently.
    """
    timed = {k for a, k in rel.rules if table[a].kind == "time"}

    def after(v: Variable) -> Variable | None:
        if v.after is False:
            return table.ended(v.key)
        return v if v.after or v.transform == "flag" and v.key in timed else None

    out = []
    for key, (p, q) in table.products.items():
        pair = ((table[p], table[q]), (table[q], table[p]))
        for a, g in pair:
            if (late := after(a)) is not None and after(g) is None:
                out.append((late, g))
                break
        else:  # the names do not say: people differ between groups, but not between periods
            out += [ag for ag in pair if _period_and_group(table, *ag, key)]
    if not table.of_kind("time"):
        late = [w for v in table.of_kind("binary") if (w := after(v)) is not None]
        one, two = _both_rows(table) if table.side_by_side else (slice(0), slice(0))
        for v in table.of_kind("binary") if len(late) == 1 else []:
            if v.transform in ("flag", "level") and v.key not in table.products and (
                    v.source != late[0].source) and np.array_equal(
                    v.values[one], v.values[two], equal_nan=True):  # two columns are no group
                out.append((late[0], v))
    return list({(a.key, g.key): (a, g) for a, g in out}.values())


def _the_other(table: ColumnTable, g: Variable) -> Variable | None:
    """The second of two values of a column, as "private" next to "public"."""
    rest = [v for v in table.of_kind("binary")
            if v.source == g.source and v.key != g.key and v.transform == g.transform == "level"]
    return rest[0] if len(rest) == 1 and np.array_equal(
        rest[0].values, 1 - g.values, equal_nan=True) else None


# the same question along a measured variable and along time
ON_A_MAP = {"lat", "latitude", "lon", "lng", "longitude", "easting", "northing"}  # towns pile up
# everybody has a place: who is missing says how rows were chosen
A_RANK = {"rank", "ranks", "ranking"}
TWIN = {"rd": "its", "its": "rd", "density": "arrivals", "arrivals": "density", "within": "did",
        "did": "within"}


def groupings(table: ColumnTable, chosen: Iterable[str] | None = None
              ) -> tuple[list[tuple[list[Variable], tuple[str, ...]]], list[str]]:
    """The columns whose groups are searched one by one, each with the names of its groups, and
    the columns that are left out because the groups would be too many.

    Categories come first, then yes/no columns, whose two sides are both groups. A treatment, a law
    and a policy make no groups. In a panel the units have to stay in their group, and it needs
    several of them. The rows of a single series are no groups."""
    if table.series is not None:
        return [], []
    unit = None if table.panel is None else table.panel.unit
    treatments = {unit, *(a.column for a in table.arms.values())}
    ids = None if unit is None else table.units[unit]

    def large(rows: np.ndarray) -> bool:
        return rows.sum() >= ROWS_NEEDED["within"] and (
            ids is None or np.unique(ids[rows & (ids >= 0)]).size >= UNITS_NEEDED)

    def usable(v: Variable) -> bool:
        return not v.law and v.key not in table.products and v.source not in treatments and (
            table.fixed(v)) and not any(_policy(table, t, v) for t in table.of_kind("time"))

    wanted = None if chosen is None else set(chosen)
    # groups that were made for a question, such as "income < 20,000": one side is asked about
    found: list[tuple[str, list[Variable], tuple[str, ...]]] = [
        (v.key, [v], (v.key,)) for v in table.combined if wanted and v.key in wanted
        and v.kind == "binary" and large(v.values == 1) and table.fixed(v)]
    for column in table.categories:
        levels = [v for v in table.variables if v.source == column and v.transform == "level"]
        names = [v.key for v in levels if large(v.values == 1)]
        if 2 <= len(names) <= MOST_LEVELS and all(usable(v) for v in levels):
            found.append((column, levels, tuple(k for k in names if wanted is None or k in wanted)))
    for v in table.of_kind("binary"):
        if v.transform == "flag" and (wanted is None or v.key in wanted) and (
                large(v.values == 1) and large(v.values == 0) and usable(v)):
            found.append((v.key, [v], tuple(side.key for side in table.sides(v))))
    kept, left, total = [], [], 0
    for column, levels, names in found:
        if total + len(names) > MOST_GROUPS:
            left.append(column)
        elif names:
            total += len(names)
            kept.append((levels, names))
    return kept, left


def plan(
    table: ColumnTable,
    *,
    rel: Relations | None = None,
    designs: Iterable[str] | None = None,
    running: Iterable[str] | None = None,
    targets: Iterable[str] | None = None,
    groups: Iterable[str] | None = None,
    at: Sequence[tuple[str, float | tuple[float, float], str | None]] | None = None,
    fitting: bool = False,
) -> list[Job]:
    """All jobs the table supports; the keyword arguments restrict them.

    ``at`` lists (running variable, cutoff, label) known in advance; only those
    cutoffs are then tested. A pair in place of the cutoff is the first value of a stretch of
    time and the first one after it. With ``fitting`` a design that does not fit the axis stands for
    the one that does: a discontinuity along a date is an interrupted series.
    """
    rel = relations(table) if rel is None else rel
    wanted = None if designs is None else set(designs)
    short: list[Variable] = []  # time with a few periods only: enough for policies
    if running is None and at is None:
        axes = _axes(table, rel)
        short = [v for v in table.of_kind("time") if SHORT <= _distinct(v) < AXIS
                 and not any((o.key, v.key) in rel.same for o in table.variables if o is not v)]
    else:
        axes = [table[k] for k in dict.fromkeys(running if at is None else [a[0] for a in at])]
    goal = [v for v in table.of_kind("numeric", "binary")] if targets is None else [
        table[k] for k in targets
    ]
    flags = [v for v in table.of_kind("binary") if v.transform in ("level", "flag")]
    amounts, chosen = table.amounts, None
    if groups is not None:  # an amount takes the place of a group, or of a policy
        flags, chosen = ([v for v in map(table.__getitem__, groups) if v.kind == kind]
                         for kind in ("binary", "numeric"))
        amounts = chosen
    where = {v.key: [(None, None)] for v in (*axes, *short)}
    if at is not None:
        where = {v.key: [(c, lab) for k, c, lab in at if table[k] is v] for v in axes}

    def eligible(v: Variable, *against: Variable) -> bool:
        return all(v.source != a.source and not rel.linked(v.key, a.key) for a in against)

    def unrelated(v: Variable, levels: list[Variable]) -> bool:
        """May groups be compared along ``v``, or in it? Not if one follows from the other: adults
        from the age, a city from its country. But a grant may exist in one region only."""
        return all(v.source != g.source and (v.key, g.key) not in rel.rules and (
            v.transform == "flag" or not rel.linked(v.key, g.key)) for g in levels)

    jobs: list[Job] = []

    def asked(design: str) -> bool:
        return wanted is None or design in wanted or fitting and TWIN.get(design) in wanted

    def add(design: str, r: Variable, keys: list[str], of: Iterable[Variable] = (), **kw) -> None:
        """``of``: what the groups are made of. That is not what a named cutoff is called after:
        who takes a treatment is no longer alike on both sides."""
        if keys and asked(design):
            for place, lab in where[r.key]:
                c, end = place if isinstance(place, tuple) else (place, None)
                if lab is not None and any(lab in (g.key, g.source) for g in of):
                    continue
                if end is None or SPELL in KINDS_OF.get(design, KINDS):
                    jobs.append(Job(design, r.key, tuple(keys), at=c, end=end, label=lab, **kw))

    one_series = table.series is not None
    parts = groupings(table, None if groups is None else [v.key for v in flags])[0] if asked(
        "within") else []
    cuts = columns_to_cut(table, rel)[0] if asked("corner") and groups is None and (
        at is None or wanted is not None) else []
    declared = table.products if targets is None else {}  # treatments, not outcomes
    if at is None and running is None:
        for arms in table.arms.values():
            taken = {arms.column, arms.block, arms.whole}
            keys = tuple(v.key for v in goal if v.source not in taken and v.key not in declared
                         and (targets is not None or v.outcome and not _tells_time(v)))
            if keys and (wanted is None or "trial" in wanted):
                jobs.append(Job("trial", arms.on.key, keys, unit=arms.whole))
        halves: set[str] = set()  # public against private is private against public
        for late, g in _waves(table, rel):
            if groups is None and g.key in halves:
                continue
            if (other := _the_other(table, g)) is not None:
                halves.add(other.key)
            if groups is None or g in flags:
                keys = tuple(v.key for v in goal if v.key not in declared
                             and (targets is not None or v.outcome and not _tells_time(v))
                             and v.source not in (late.source, g.source)
                             and not rel.linked(v.key, g.key))
                if keys and (wanted is None or "waves" in wanted):
                    jobs.append(Job("waves", late.key, keys, group=g.key, named=groups is not None))
    for r in (*axes, *short):
        timed = r.kind == "time"
        named = set() if groups is None else {v.key for v in flags}
        policies = {v.key: p for v in table.of_kind("binary")
                    if (p := _policy(table, r, v, v.key in named)) is not None} if timed else {}
        # a column that follows a rule along r, or that units adopt, is a treatment: its own
        # introduction is no effect of anything
        ys = [v for v in goal if eligible(v, r) and (r.key, v.key) not in rel.rules
              and v.key not in policies and v.key not in declared and v not in (chosen or ())
              and not (timed and table.still(v))
              and (targets is not None or v.outcome and not _tells_time(v))]
        if r not in short:
            add("its" if timed else "rd", r, [v.key for v in ys])
            # more of the insured from the North is no question for every group: it says how the
            # table is made up, or the same as more insured in the North
            some = [v for v in ys if targets is not None or v.transform not in KINDS_OF_ROWS]
            for levels, names in [] if timed else parts:
                if unrelated(r, levels):
                    add("within", r, [v.key for v in some if unrelated(v, levels)], levels,
                        groups=names)
            # at a place that is known the question for all rows comes first: this one only by name
            if cuts and not timed:
                apart = [z for z in cuts if unrelated(r, [z]) and unrelated(z, [r])]
                bar = {(z.key, v.key): None for v in some for z in apart if not unrelated(z, [v])
                       or not eligible(v, z)}
                add("corner", r, [v.key for v in some if any(
                    (z.key, v.key) not in bar for z in apart)],
                    groups=tuple(z.key for z in apart), barred=tuple(bar))
            # rows are events, unless there is one per period, or one per unit and period; who
            # names an outcome does not ask about the number of rows, unless with --design
            if one_series or table.cells or targets is not None and wanted is None:
                pass
            elif not timed:
                if wanted is not None or not name_words(r.source) & (ON_A_MAP | A_RANK):
                    add("density", r, [ROWS])
            else:
                add("arrivals", r, [ROWS, *(f"{ROWS}: {g.key}" for g in _apart_from(rel, r, [
                    g for g in flags if table.panel is None and g.key not in policies]))])
        single = None if table.panel is None else table.panel.unit

        def is_rate(v: Variable, g: Variable) -> bool:
            """One unit's yes/no column switches; that is not a share that jumps."""
            return v.kind != "binary" or g.source != single

        if timed and at is None and r not in short and asked("feast") and days_of(r) is not None:
            counted = None if one_series or table.cells or single is not None or (
                targets is not None) else _apart_from(rel, r, [
                    g for g in flags if g.key not in policies])
            of = [] if one_series else [
                g for g in _apart_from(rel, r, [*flags, *(
                    table.unit_flags if groups is None else ())])
                if g.key not in policies and not g.law and table.fixed(g)]
            jobs.extend(_feast_jobs(r, ys, counted, of,
                                    lambda v, g: eligible(v, g) and is_rate(v, g),
                                    every=groups is not None or targets is not None))
        if not timed or one_series:
            continue
        for a in amounts if at is None and asked("dose") else ():
            unit, why_not = unit_of(table, r.values, raw(a), named=groups is not None)
            add("dose", r, [v.key for v in ys if why_not is None and eligible(v, a)
                            and (a.key, v.key) not in rel.rules and v.source != unit],
                unit=unit, group=a.key)
        for g in flags:
            if (r.key, g.key) in rel.rules or rel.linked(r.key, g.key):
                continue  # "after 2010" is a time, not a group
            keys = [v.key for v in ys if eligible(v, g)]
            if at is None and g.key in policies:
                unit, policy = policies[g.key]
                add("policy", r, [k for k in keys if table[k].source != unit], unit=unit,
                    group=policy)
            elif (r not in short or table.periods(r.key)) and not g.law and table.fixed(g):
                add("did", r, [k for k in keys if is_rate(table[k], g)], group=g.key)
        if r not in short and asked("exposure") and (chosen is None or chosen):
            compared = {j.group for j in jobs if (j.design, j.running) == ("did", r.key)}
            for a, keys in exposures(table, rel, r, ys, chosen=chosen, named=targets is not None,
                                     asked=compared, every=(wanted, chosen) != (None, None)):
                add("exposure", r, keys, group=a.key, unit=a.unit)
        for g in table.unit_flags:
            if groups is None and r not in short:
                add("did", r, [v.key for v in ys if eligible(v, g) and is_rate(v, g)], group=g.key)
        if groups is None and at is None and r not in short:
            events = table.panel is None and not table.cells and targets is None
            for column in _many(table):
                if any(rel.linked(r.key, v.key) for v in table.variables if v.source in
                       column.split(" × ")):
                    continue
                ids = level_ids(table.labels(column))
                add("subset", r, [*[ROWS] * events, *[
                    v.key for v in ys if v.source not in column.split(" × ")
                    and (single is None or v.kind != "binary")
                    and not _kept_by(ids, v.values)]], unit=column)
    return jobs if groups is None else [*_about(
        table, rel, jobs, {v.key for v in (*flags, *(chosen or ()))}, wanted or set())]


def switches_at(table: ColumnTable, rel: Relations, running: str, place: float | None,
                column: str) -> bool:
    """Do all rows get ``column``, or lose it, at this place along ``running``?"""
    x = table[running].values
    return place is not None and bool(np.isfinite(place)) and any(
        not ((x >= min(place, c)) & (x < max(place, c))).any()
        for c in rel.rules.get((running, column), ()))


def _about(table: ColumnTable, rel: Relations, jobs: Iterable[Job], named: set[str],
           wanted: set[str]) -> Iterator[Job]:
    """The questions about what somebody named as the group or the treatment.

    Of those about all rows it is meant where they ask whether it changes itself, what changes
    along it, and what changes at the place from which on all rows have it. Lots and piles of
    rows are no question about a group: they are asked about if somebody names them as well."""
    for j in jobs:
        if j.group is None and not j.groups and j.running not in named and j.design not in {
                "trial", *({"density"} & wanted)} and not any(
                switches_at(table, rel, j.running, j.at, g) for g in named):
            j = replace(j, targets=tuple(
                k for k in j.targets if k.removeprefix(f"{ROWS}: ") in named))
        if j.targets:
            yield j


def _kept_by(ids: np.ndarray, x: np.ndarray, least: float = 0.98) -> bool:
    """Whether every unit has a value of its own that stays: a firm its country, a town its region.
    What several units have on average can only change because others of them are in the table."""
    ok = (ids >= 0) & np.isfinite(x)
    pairs, rows = np.unique(np.stack([ids[ok], np.unique(x[ok], return_inverse=True)[1].ravel()]),
                            axis=1, return_counts=True)
    size, most = np.bincount(pairs[0], rows), np.zeros(pairs[0].max(initial=-1) + 1)
    np.maximum.at(most, pairs[0], rows)
    twice = size > 1  # a unit with one row says nothing
    return bool(twice.any()) and most[twice].sum() >= least * size[twice].sum()


def _apart_from(rel: Relations, r: Variable, groups: list[Variable]) -> list[Variable]:
    """The groups that do not follow from ``r``: "after 2010" is a time, not a group."""
    return [g for g in groups if g.source != r.source
            and (r.key, g.key) not in rel.rules and not rel.linked(r.key, g.key)]


def _feast_jobs(
    r: Variable, ys: list[Variable], counted: list[Variable] | None, groups: list[Variable],
    fits: Callable[[Variable, Variable], bool], every: bool,
) -> Iterator[Job]:
    """What is asked about every feast: the number of rows, of all and per group in ``counted``
    (None: rows are no events), and the outcomes, of all rows and in each of ``groups``. What has
    too few rows is left out, unless ``every``: whoever names a column gets the reason. What a
    table knows once a month only, as the monthly rise of a total, says nothing about a feast."""
    dated = np.isfinite(r.values)
    rows = {g.key: dated & (g.values == 1) for g in (*(counted or ()), *groups)}
    known = {v.key: np.isfinite(v.values) for v in ys}
    ys = [v for v in ys if known[v.key].all() or days_of(
        replace(r, values=np.where(known[v.key], r.values, np.nan))) is not None]
    for feast in FEASTS:
        counts = [] if counted is None else [ROWS, *(
            f"{ROWS}: {g.key}" for g in counted if every or feast.enough(rows[g.key].sum()))]
        for g in (None, *groups):
            use = dated if g is None else rows[g.key]
            if not every and not feast.enough(use.sum()):
                continue
            keys = [v.key for v in ys if (g is None or fits(v, g)) and (
                every or feast.enough((use & known[v.key]).sum()))]
            if g is None:
                keys = [*counts, *keys]
            if keys:
                yield Job("feast", r.key, tuple(keys), g and g.key, label=feast.name)


def _many(table: ColumnTable) -> list[str]:
    """Columns with enough values that some can change together while others do not."""
    if table.panel is not None:
        return [table.panel.unit]
    out = []
    for column in (*table.categories, *table.names):
        if column in table.about:
            continue
        names = table.labels(column)
        rows = Counter(names[names != None])  # noqa: E711
        if sum(k >= FEWEST_PERIODS for k in rows.values()) >= FEWEST_UNITS:
            out.append(column)
    return out


# ---------------------------------------------------------------------------------------
# running
# ---------------------------------------------------------------------------------------


def _first_days(x: np.ndarray, months: int) -> np.ndarray:
    """Where the months, quarters or years of the decimal years ``x`` begin.

    1 September is 0.6658 of a year and not two thirds of it: counted by twelfths, its rows are
    those of August. Only a table that writes its months as 2005.083 or 2005.17 means twelfths."""
    k = np.arange(12 * int(np.floor(x.min())), 12 * int(np.floor(x.max())) + 13, months)
    seen = np.unique(x)
    early = np.round(12 * seen) / 12 - seen
    if np.abs(early).max() < 0.0034:  # two digits after the point
        begin, slack = k / 12, max(float(early.max()), 0.0)
    else:
        begin = dates_to_decimal_years(pd.Series((k - 12 * 1970).astype("datetime64[M]")))
        slack = 0.0
    begin = begin - slack - 1e-6  # half a minute
    lo, hi = np.searchsorted(begin, (seen[0], seen[-1]), side="right")
    return begin[lo - 1: hi + 1]


def _midnights(day: np.ndarray) -> np.ndarray:
    """Where days, counted from 1 January 1970, begin among decimal years, and a hair before it."""
    return dates_to_decimal_years(pd.Series(np.asarray(day).astype("datetime64[D]"))) - 5e-10


def _whole_weeks(x: np.ndarray) -> int:
    """The steps of a week or two, in days, in which the rows of these dates can be counted; else 0.

    Each has to hold some 50 rows, and there are no more steps than a search can go through. Whole
    weeks, for weekends are no news. Where one day of the month has a tenth of all rows, often the
    first, the others may not have been known."""
    if x.size < 50 or x.min() < 1000 or x.max() >= 2300:
        return 0
    seen, rows = np.unique(day_numbers(x).astype("datetime64[D]"), return_counts=True)
    of_month = (seen - seen.astype("datetime64[M]")).astype(int)
    if seen.size < 30 or np.bincount(of_month, rows).max() > 0.1 * x.size:
        return 0
    day = seen.astype(float)
    weeks, apart = (day[-1] - day[0] + 1) / 7, np.median(np.diff(day))
    return next((7 * k for k in (1, 2) if weeks / k <= min(MAX_BINS, x.size / 50)
                 and apart <= 7 * k), 0)


def count_grid(x: np.ndarray, timed: bool, weeks: bool = False) -> np.ndarray:
    """Bin edges for counting rows, of equal width (for dates: whole months, quarters, years, or
    one or two ``weeks`` where there are enough rows for that)."""
    if timed and weeks and (step := _whole_weeks(x)):
        first, last = day_numbers(np.array([x.min(), x.max()]))
        first -= float(_midnights(np.array([first]))[0] > x.min())  # a row of the afternoon
        return _midnights(first + step * np.arange((last - first) // step + 2))
    if timed:
        span = float(np.ptp(x))
        if np.all(x == np.round(x)):
            width, start = max(1.0, np.ceil(span / MAX_BINS)), float(x.min())
        else:
            width = next((w for w in (1 / 12, 0.25, 0.5) if span / w <= MAX_BINS), 1.0)
            if 1000 <= x.min() and x.max() < 2300:
                return _first_days(x, round(12 * width))
            start = float(np.floor(x.min() / width) * width)
        return start + width * np.arange(int(np.ceil((x.max() - start) / width + 1e-9)) + 1)
    lo, q1, q3, hi = np.quantile(x, [0.01, 0.25, 0.75, 0.99])
    if q3 > q1:  # a few extreme values would make every bin so wide that a bell has cliffs
        lo, hi = max(lo, q1 - 3 * (q3 - q1)), min(hi, q3 + 3 * (q3 - q1))
    bins = int(np.clip(2 * np.sqrt(x.size), 20, 100))
    values = np.unique(x)
    step = float(np.min(np.diff(values))) if values.size > 1 else 1.0
    lattice = np.allclose((values - values[0]) / step, np.round((values - values[0]) / step),
                          atol=1e-6) and (hi - lo) / step < 5000
    if lattice:  # whole multiples of the measurement unit, so no bin holds more grid points
        width = step * max(1.0, np.ceil((hi - lo) / step / bins))
        return np.arange(lo - step / 2, hi + width, width)
    return np.linspace(lo, hi, bins + 1)


def _align(edges: np.ndarray, at: float | None, timed: bool = False) -> np.ndarray:
    """Shift the grid so that a cutoff known in advance is an edge. The first of a month is one
    already, up to a few hours."""
    if at is None or not edges[0] < at < edges[-1] or timed and _is_edge(edges, at):
        return edges
    near = edges[np.argmin(np.abs(edges - at))]
    return edges + (at - near)


def _is_edge(edges: np.ndarray, at: float) -> bool:
    return bool(np.abs(edges - at).min() <= 0.01 * (edges[1] - edges[0]))


def by_week(r: Variable, x: np.ndarray, keep: np.ndarray | None = None) -> bool:
    """Can the rows at the times ``x`` of ``r``, or those to ``keep``, be counted in weeks?

    A launch of many rows is one event, and events are too few for that."""
    return _whole_weeks(x) > 0 and not arrivals(
        r, x if keep is None else x[keep], count_grid(x, True)).days


def _in_weeks(edges: np.ndarray) -> bool:
    """Are these periods of one or two weeks? The shortest ones besides have a month."""
    return bool(edges[0] >= 1000 and edges[1] - edges[0] < 20 / 365)


def count_edges(x: np.ndarray, timed: bool, at: float | None = None,
                end: float | None = None, weeks: bool = False) -> np.ndarray:
    """The steps in which rows are counted; a cutoff known in advance lies between two of them,
    and a stretch of time that is known in advance is made of whole steps. Steps of ``weeks`` stay
    what they are: the last one in the stretch gets the days that are left over."""
    edges = count_grid(x, timed, weeks)
    if weeks and end is not None and _in_weeks(edges):
        first, second, last, at, end = day_numbers(np.r_[edges[[0, 1, -1]], at, end])
        step = second - first
        return _midnights(np.r_[at - step * np.arange((at - first) // step, 0, -1),
                                at + step * np.arange(max(1, (end - at) // step)),
                                end + step * np.arange((last - end) // step + 1)])
    edges = _align(edges, at, timed)
    if end is not None and not (_is_edge(edges, at) and _is_edge(edges, end)):
        step = (end - at) / max(1, round((end - at) / (edges[1] - edges[0])))
        before, after = (min(int((side + 1e-9) / step), MAX_BINS // 2)
                         for side in (at - edges[0], edges[-1] - at))
        edges = at + step * np.arange(-before, after + 1)
    return edges[:-1] if timed and edges.size > 12 else edges  # the newest period is filling up


def counts(x: np.ndarray, edges: np.ndarray, keep: np.ndarray | None = None,
           unit: np.ndarray | None = None, dated: bool = False) -> np.ndarray:
    """Rows per bin on a variance-stabilised scale (roughly normal with variance one). February is
    short: it counts as many rows as it would have in a month of usual length. Weeks are alike, but
    for one that has days left over (``count_edges``). Periods that are ``dated`` have days: as a
    part of its year, March is shorter in a leap year, and would have more rows a day.

    With ``unit``, how many different units a bin has seen."""
    x, unit = (x, unit) if keep is None else (x[keep], None if unit is None else unit[keep])
    if unit is None:
        c, width = np.histogram(x, edges)[0], np.diff(day_numbers(edges) if dated else edges)
        usual = np.median(width) if _in_weeks(edges) else width.mean()
        c = c * usual / width if np.ptp(width) > 0.01 * usual else c
    else:
        inside = np.isfinite(x) & (x >= edges[0]) & (x <= edges[-1])
        at = np.minimum(np.searchsorted(edges, x[inside], side="right") - 1, edges.size - 2)
        c = np.bincount(np.unique(np.c_[unit[inside], at], axis=0)[:, 1], minlength=edges.size - 1)
    return 2.0 * np.sqrt(c + 3.0 / 8.0)


def counts_by_unit(x: np.ndarray, edges: np.ndarray, unit: np.ndarray, parts: int,
                   keep: np.ndarray | None = None) -> np.ndarray:
    """:func:`counts` of the different ``unit`` in every bin, as the average of what each of
    ``parts`` parts of them adds to it (rows). A unit whose value wanders is seen in one bin after
    the other, so their numbers go up and down together: how much so, the parts show."""
    inside = np.isfinite(x) & (x >= edges[0]) & (x <= edges[-1]) & (unit >= 0)
    inside = inside if keep is None else inside & keep
    at = np.minimum(np.searchsorted(edges, x[inside], side="right") - 1, edges.size - 2)
    who, where = np.unique(np.c_[unit[inside], at], axis=0).T
    seen = np.zeros((parts, edges.size - 1))
    np.add.at(seen, (who % parts, where), 1.0)
    total = seen.sum(axis=0) + 3.0 / 8.0
    return 2.0 * np.sqrt(total) + (seen - seen.mean(axis=0)) * parts / np.sqrt(total)


def arriving(r: Variable, edges: np.ndarray, keep: np.ndarray | None = None,
             unit: np.ndarray | None = None) -> tuple[np.ndarray, Arrivals]:
    """:func:`counts` of the rows with a value of ``r`` (of those to ``keep``), or of the days on
    which they arrive if one event often brings several rows, and what was counted."""
    x = r.values[np.isfinite(r.values)]
    mine = x if keep is None else x[keep]
    if unit is not None or r.kind != "time":
        return counts(x, edges, keep, unit), Arrivals(mine)
    what = arrivals(r, mine, edges)
    return counts(what.x, edges, dated=r.transform == "date"), what


def count_of(z):
    """How many rows stand behind a value on the scale of :func:`counts`."""
    return np.maximum((np.maximum(z, 0.0) / 2.0) ** 2 - 3.0 / 8.0, 0.0)


def without_season(r: Variable, edges: np.ndarray, z: np.ndarray, *,
                   shape: np.ndarray | None = None) -> tuple[np.ndarray, str | None]:
    """Counts per period without what repeats every year: births, holidays, deadlines."""
    if r.kind != "time":
        return z, None
    dated = r.transform == "date"
    start = edges[:-1] + (1e-3 if dated else 0.0)  # the month that begins there
    s = seasonal(z, cycles_of(r.key, start if dated else np.round(start), dated), shape=shape)
    return (z, None) if s is None else (z - s.values, s.every)


def _to_the_days(t: BreakTest, x: np.ndarray, edges: np.ndarray, season: np.ndarray,
                 use: np.ndarray) -> BreakTest:
    """``t`` with both ends moved from the edges of the weeks to the days, by the rows of every day
    in the periods in ``use``. ``season``: what was taken out of each of them."""
    first, last = day_numbers(edges[[0, -1]])
    days = np.arange(first, last + 1)
    z = 2.0 * np.sqrt(np.histogram(x, _midnights(days))[0] + 3.0 / 8.0)
    weekday, start = days[:-1].astype(int) % 7, _midnights(days[:-1])
    period = np.searchsorted(edges, start + 1e-9, side="right") - 1
    z -= (np.bincount(weekday, z) / np.maximum(np.bincount(weekday), 1))[weekday]  # Sundays
    z -= season[period] / np.sqrt(np.bincount(period)[period])
    known, begin = use[period], edges[:-1][use]
    moved = exact_ends(t, start[known], z[known], Bins(
        period[known], begin, begin, edges[1:][use], np.diff(edges)[use]))
    return replace(moved, n_left=t.n_left, n_right=t.n_right)


def _refine_density(t: BreakTest, x: np.ndarray, edges: np.ndarray) -> BreakTest:
    """Move a jump in the density from the bin edge to the exact place between two values.

    Likelihood of a constant rate of rows on either side, for every gap between
    neighbouring values within a bin and a half of the edge. Where the bins are less sure than
    that, they are right (``no_surer_than_bins``).
    """
    width = float(edges[1] - edges[0])
    lo, hi = t.cutoff - 2.5 * width, t.cutoff + 2.5 * width
    xs = np.sort(x[(x >= lo) & (x < hi)])
    values = np.unique(xs)
    if values.size < 4:
        return t
    before, after = values[:-1], values[1:]
    left = np.searchsorted(xs, after).astype(float)
    right = xs.size - left

    def fit(c: np.ndarray) -> np.ndarray:
        with np.errstate(divide="ignore", invalid="ignore"):
            return left * np.log(left / (c - lo)) + right * np.log(right / (hi - c))

    ll = np.fmax(fit(before), fit(after))  # the dense side ends exactly at its last value
    ll[(after < t.cutoff - 1.5 * width) | (before > t.cutoff + 1.5 * width)] = -np.inf
    ll[~np.isfinite(ll)] = -np.inf
    best = int(ll.argmax())
    if not np.isfinite(ll[best]):
        return t
    inside = np.flatnonzero(2 * (ll[best] - ll) <= LR_CRIT_95)
    gap = (float(before[best]), float(after[best]))
    rows = float(before[inside[0]]), float(after[inside[-1]])
    low, high = no_surer_than_bins(rows, t.cutoff_ci, edges[:-1])
    known = np.unique(x)  # the edge of a bin is no value that anybody has
    if low < rows[0]:
        low = float(known[max(np.searchsorted(known, low) - 1, 0)])
    if high > rows[1]:
        high = float(known[min(np.searchsorted(known, high), known.size - 1)])
    return replace(t, cutoff=gap[1], gap=gap, cutoff_ci=(low, high))


def _known(x: float) -> float:
    return x if np.isfinite(x) else float("nan")


def _record(job: Job, target: str, t: BreakTest, counts: str = "rows",
            rows: float | None = None, timed: bool = False) -> Test:
    if timed and job.at is not None and t.gap[0] < job.at <= t.gap[1]:
        t = replace(t, cutoff=job.at)  # the date in question, not that of the first row after it
        t = t if job.end is None else replace(t, end=job.end)
    if t.kind == SPELL and job.end is None:  # what comes next is known to be something else
        t = replace(t, end=min((a for a, b in job.outside if t.cutoff < a < t.end <= b),
                               default=t.end))
    return Test(job.design, job.running, target, t.kind, job.group, job.unit, t.cutoff,
                t.cutoff_ci, t.gap, t.gain, t.p_value, t.p_sharp, t.rho, t.df_smooth, t.n,
                t.n_left, t.n_right, job.label, t.reason, counts=counts,
                rows=t.n if rows is None else int(rows), named=_named(job), between=job.between,
                outside=job.outside, end=float("nan") if t.kind != SPELL else t.end if
                np.isfinite(t.end) or job.end is None else job.end, beside=_known(t.beside),
                lone=_known(t.lone))


def _told(job: Job, target: str, t: BreakTest, **kw) -> list[Test]:
    """The answer for one series. If two breaks describe it better than one, these as well: each
    is measured with the rows up to the other one, and none is told where they might be one."""
    out = [_record(job, target, t, **kw)]
    if t.pair is not None and t.pair[0].cutoff_ci[1] < t.pair[1].cutoff_ci[0]:
        (a, b), (first, last) = t.pair, job.between or EVERYWHERE
        out += [_record(replace(job, between=(first, b.cutoff_ci[0])), target, a, **kw),
                _record(replace(job, between=(a.cutoff_ci[1], last)), target, b, **kw)]
    return out


def part_of(table: ColumnTable, t: Job | Test, events: bool = True) -> ColumnTable:
    """The rows that count for a question: those up to the next break of the same series, without
    the values during something that ended again. Rows that are counted, not averaged, are left
    aside period by period (see ``periods_of``). Rows of one event count for less than one each, by
    an average of them; without ``events`` all are there as they stand in the table."""
    if t.design in ("density", "arrivals"):
        return table
    targets = t.targets if isinstance(t, Job) else (t.target,)
    table = _without_far(table, t, targets)
    if t.between is not None:
        table = table.between(t.running, *t.between)
    if t.outside:
        x = table[t.running].values
        gone = np.any([(x >= a) & (x < b) for a, b in t.outside], axis=0)
        for key in targets:
            table = table.blank(key, gone)
    along = [t.running] if t.design in ("its", "did", "subset", "feast") else [] if (
        t.design != "waves" or table.pairs is not None) else [
        v.key for v in table.of_kind("time") if v.transform == "date"][:1]
    for key in along if events else []:  # rows of one launch are one event
        table = by_event(table, key, targets, None if t.design == "subset" else t.group,
                         t.unit if t.design == "subset" else None)
    return table


def _without_far(table: ColumnTable, t: Job | Test, targets: Iterable[str]) -> ColumnTable:
    """A single value that lies far from everything around it counts for its own unit, or its own
    series, and for nobody else (see :mod:`natex.sweep.far`)."""
    if t.design in ("trial", "feast") or t.design == "its" and table.series is not None:
        return table
    own = np.zeros(table.n, dtype=bool)
    if t.design in ("did", "policy") and table.panel is not None:
        mine = table[t.group].values == 1
        if np.unique(table.units[table.panel.unit][mine]).size == 1:
            own = mine
    for key in targets:
        far = table[key].far if key in table else None
        if far is not None and (far & ~own).any():
            table = table.blank(key, far & ~own)
    return table


def borders(t: Job | Test, *places: float) -> tuple[float, ...]:
    """Where bins of rows have to end: at these ``places``, and at both ends of what is left out.
    An average of rows from before and after it would lie where no row is."""
    return tuple(sorted({*places, *(x for stretch in t.outside for x in stretch)}))


def periods_of(edges: np.ndarray, t: Job | Test) -> np.ndarray:
    """Which of the periods in which rows are counted belong to a question, all of each."""
    first, last = t.between or EVERYWHERE
    slack = 1e-9 * float(edges[1] - edges[0])
    return (edges[:-1] >= first - slack) & (edges[1:] <= last + slack) & ~periods_out(edges, t)


def periods_out(edges: np.ndarray, t: Job | Test) -> np.ndarray:
    """The periods that something covers which ended again, if only in part."""
    gone = np.zeros(edges.size - 1, dtype=bool)
    for a, b in t.outside:
        gone |= (edges[1:] > a + 1e-3) & (edges[:-1] < b - 1e-3)
    return gone


def _named(job: Job) -> float:
    return job.at if job.named and job.at is not None else float("nan")


def failed_tests(job: Job, reason: str) -> list[Test]:
    """The job's questions, marked as not answered."""
    return [_record(job, key, untestable(k, reason, 0)) for key in job.targets for k in job.kinds]


def run_job(
    table: ColumnTable, job: Job, rng: np.random.Generator, *, replicas: int = 499
) -> list[Test]:
    """Run one job: one running variable (and group) against all of its targets."""
    if mixed := unanswerable(table, job):
        left = tuple(k for k in job.targets if k not in mixed)
        return [
            *(run_job(table, replace(job, targets=left), rng, replicas=replicas) if left else ()),
            *(a for k, why in mixed.items() for a in failed_tests(replace(job, targets=(k,)), why)),
        ]
    table = part_of(table, job)
    r = table[job.running]
    x, timed = r.values, r.kind == "time"
    if job.design == "arrivals":
        return count_tests(table, job, rng, replicas=replicas)
    if job.design == "density":
        return [*count_tests(table, job, rng, replicas=replicas),
                *([] if job.between else [_pile_test(table, job, rng, replicas)])]
    if job.design in ("policy", "dose"):
        return [_policy_test(table, job, key, rng, replicas) for key in job.targets]
    if job.design == "waves":
        return [_waves_test(table, job, key) for key in job.targets]
    if job.design == "trial":
        return [_trial_test(table, job, key, rng, replicas) for key in job.targets]
    if job.design == "subset":
        return [_subset_test(table, job, key, rng, replicas) for key in job.targets]
    if job.design == "feast":
        return _feast_tests(table, job, rng, replicas)
    if job.design == "within":
        return _within_tests(table, job, rng, replicas)
    if job.design == "corner":
        return corner_tests(table, job, rng, replicas)
    if job.design == "exposure":
        return _exposure_tests(table, job, rng, replicas)
    if job.design == "did":
        out: list[Test] = []
        g, made = table[job.group].values, ({}, Scanners(job.ends))
        for key in job.targets:
            if stays(table[key].values[(g == 1) & np.isfinite(x)]):
                out += failed_tests(replace(job, targets=(key,)),
                                    f"{key} hardly ever changes in this group")
                continue
            if nobody_else(table, r.key, job.group, key):
                out += _by_itself(table, job, key, rng, replicas, timed)
                continue
            y = table.along(r.key, key, job.group).values
            independent = table.dependent(r.key, key) is None and all(
                independent_rows(x, y, places, g) for places in table.units.values())
            result = group_break(x, y, g, rng, replicas=replicas, at=job.ends or job.at,
                                 independent=independent, panel=table.periods(r.key),
                                 kinds=job.kinds, split=borders(job, *job.places), made=made)
            s = result.series
            used = np.isfinite(x) & np.isfinite(y) & np.isfinite(g) if s is None else (
                s.n_treated + s.n_control)
            tests, by_units = dict(result.tests), False
            # where two groups take turns, their units are compared in the few periods that know
            # both: no use where neighbouring ones put together give an answer
            if "jump" in tests and table.periods(r.key) and job.ends is None and not (
                    np.isfinite(tests["jump"].p_value) and in_turns(x, y, g, job.at)):
                tests["jump"], by_units = clearer(tests["jump"], parted(
                    table.units[table.panel.unit], x, y, g, rng, at=job.at, replicas=replicas,
                    beside=tuple(np.isfinite(job.between or (np.inf, np.inf)))))
            for t in tests.values():
                if by_units and t.kind == "jump":
                    found = _record(job, key, t, rows=used.sum(), timed=timed)
                    out.append(found if t.p_value > REFINE_BELOW else replace(
                        found, adoption=since_then(table, found, rng)))
                    continue
                if t.kind in ("jump", SPELL) and t.p_value <= REFINE_BELOW and job.at is None:
                    # date the group's own rows, common movement removed
                    own = np.where(g == 1, y - course_of_others(x, y, g, s, table.periods(r.key)),
                                   np.nan)
                    of = np.isfinite(x) & np.isfinite(own)
                    if t.kind == SPELL:
                        ends = exact_ends(t, x[of], own[of], s)
                        rest = x[np.isfinite(y) & (g == 0)]
                        if ((rest >= ends.cutoff) & (rest < ends.end)).any():
                            t = ends  # else there is nobody to compare those days with
                        t = by_counting(t, x[of], table[key].values[of])
                    else:
                        t = t.each_by_itself(lambda a, part: refined(
                            a, x, own, s.start, s.end, between=part))
                    t = with_rows(t, s, x, y, g)
                out += _told(job, key, t, rows=used.sum(), timed=timed)
        return out
    return [a for key, tests in _break_tests(table, job, rng, replicas).items()
            for t in tests.values() for a in _told(job, key, t, timed=timed)]


def _by_itself(table: ColumnTable, job: Job, key: str, rng: np.random.Generator, replicas: int,
               timed: bool) -> list[Test]:
    """A group that cannot be compared with anybody has its own course only. That has to break
    as the course of a single series does."""
    part = table.within(job.group)
    if key not in part:
        return failed_tests(replace(job, targets=(key,)), "too few rows with the rarer value")
    tests = _break_tests(
        part, replace(job, design="its", targets=(key,), group=None), rng, replicas
    )
    return [a for t in tests[key].values() for a in _told(job, key, t, timed=timed)]


def _series(table: ColumnTable, job: Job, bins: int | None = None) -> Iterator[
        tuple[str, np.ndarray, np.ndarray, tuple[BreakScanner, Bins] | str]]:
    """What a job along one running variable scans: every target with x and y of its complete
    rows, and a scanner for them or the reason why there is none.

    Only the rows of ``job.group`` count when a group is searched."""
    r = table[job.running]
    x = r.values
    inside = table[job.group].values == 1 if job.design == "within" else np.ones(table.n, bool)
    cache: dict[tuple, tuple | str] = {}
    alone = r.kind == "time" or r.key == table.series  # the rows of a series are not those of units
    for key in job.targets:
        y = table.along(r.key, key).values
        unit = None if alone else table.dependent(job.running, key)
        ok = np.isfinite(x) & np.isfinite(y) & inside & (True if unit is None else unit >= 0)
        sig = np.packbits(ok).tobytes(), 0 if unit is None else int(unit.max())
        if sig not in cache:
            if len(cache) >= 24:
                cache.clear()
            need = rows_of_series(x[ok], table.serial(r.key)) if alone else (
                ROWS_NEEDED.get(job.design, 20))
            few = f"only {int(ok.sum())} complete rows (need {need})" if ok.sum() < need else None
            if few is None and unit is not None and job.design == "within" and (
                    k := np.unique(unit[ok]).size) < UNITS_NEEDED:
                few = f"only {k} units (need {UNITS_NEEDED})"
            cache[sig] = few or row_scanner(
                x[ok], serial=table.serial(r.key), max_bins=bins, split=borders(job, *job.places),
                unit=None if unit is None else unit[ok], at=None if job.ends else job.at, most=2,
                between=job.between, periods=table.periods(r.key))
        ready = cache[sig]
        if job.design == "within" and table[key].kind == "binary":  # as in the table of a group
            rarer, least = min((y[ok] == v).sum() for v in (0, 1)), rows_needed(int(inside.sum()))
            if 0 < rarer < least:
                ready = f"only {rarer} rows with the rarer value (need {least})"
        yield key, x[ok], y[ok], ready


def _scan(y: np.ndarray, ready: tuple[BreakScanner, Bins] | str, rng, replicas: int,
          kinds: Iterable[str] = KINDS) -> dict[str, BreakTest]:
    if isinstance(ready, str):
        return {k: untestable(k, ready, y.size) for k in kinds}
    scanner, b = ready
    return scanner.scan(b.mean(y), rng, replicas=replicas, rows=y, kinds=kinds)


def _break_tests(
    table: ColumnTable, job: Job, rng: np.random.Generator, replicas: int,
    kinds: dict[str, list[str]] | None = None,
) -> dict[str, dict[str, BreakTest]]:
    """The clearest jump, kink and spell of every target along the running variable (``kinds``:
    only some of them)."""
    out, made = {}, Scanners(job.ends)
    own = rng.spawn(1)[0] if SPELL in job.kinds else None
    for key, x, y, ready in _series(table, job):
        asked = kinds[key] if kinds else job.kinds
        out[key] = tests = _scan(y, ready, rng, replicas, [k for k in asked if k != SPELL])
        jump = tests.get("jump")
        if jump is not None and jump.p_value <= REFINE_BELOW and job.at is None:
            tests["jump"] = jump.each_by_itself(lambda t, part: refined(
                t, x, y, ready[1].start, ready[1].end, between=part))
        if SPELL in asked:
            tests[SPELL] = by_counting(
                in_series(ready, x, y, made, own, replicas=replicas, independent=table.dependent(
                    job.running, key) is None), table[job.running].values, table[key].values)
    return out


def _first_looks(
    table: ColumnTable, job: Job, rng: np.random.Generator, replicas: int
) -> tuple[dict[str, dict[str, BreakTest]], dict[str, list[str]]]:
    """An answer for every target of a group that costs little, and which of them are worth a
    full search: target -> jump, kink or both."""
    series = {key: (y, ready) for key, _, y, ready in _series(table, job, LOOK_BINS)}
    alike: dict[int, list[str]] = {}
    for key, (_, ready) in series.items():
        alike.setdefault(id(ready), []).append(key)
    found, todo = {}, {}
    for keys in alike.values():
        ready = series[keys[0]][1]
        if isinstance(ready, str) or ready[0].reason is not None:
            found |= {key: _scan(*series[key], rng, 0) for key in keys}
            continue
        gains = ready[0].first_gains(np.stack([ready[1].mean(series[k][0]) for k in keys], axis=1))
        for i, key in enumerate(keys):
            found[key] = {kind: replace(untestable(kind, None, series[key][0].size), gain=g[i],
                                        p_value=1.0, p_sharp=1.0) for kind, g in gains.items()}
            todo[key] = [kind for kind, g in gains.items() if g[i] > LOOK_GAIN]
    for b, enough in LOOKS:
        for key, kinds in todo.items():
            if kinds:
                found[key] |= _scan(*series[key], rng, min(b, replicas), kinds)
                todo[key] = [kind for kind in kinds if found[key][kind].p_value <= enough]
    return found, {key: kinds for key, kinds in todo.items() if kinds}


def _within_tests(
    table: ColumnTable, job: Job, rng: np.random.Generator, replicas: int
) -> list[Test]:
    """The clearest break among the groups of one column. Its p-value is the smallest one times
    the number of groups that could be searched, since each of them had its chance. Chosen among
    several groups that all show a break, it looks sharper than it is, too."""
    groups = job.groups or (job.group,)
    found: dict[str, dict[str, dict[str, BreakTest]]] = {}
    for g in groups:
        some = replace(job, group=g)
        if len(groups) == 1:
            found[g] = _break_tests(table, some, rng, replicas)
            continue
        found[g], kinds = _first_looks(table, some, rng, replicas)
        full = _break_tests(table, replace(some, targets=tuple(kinds)), rng, replicas, kinds)
        for key, tests in full.items():
            found[g][key] |= tests
    out = []
    for key in job.targets:
        for kind in KINDS:
            tried = {g: found[g][key][kind] for g in groups}
            known = {g: t for g, t in tried.items() if np.isfinite(t.p_value)}
            if not known:
                most = max(tried, key=lambda g: tried[g].n)
                out.append(_record(replace(job, group=most), key, tried[most]))
                continue
            best = min(known, key=lambda g: (known[g].p_value, -known[g].gain))
            clear = max(1, sum(len(known) * a.p_value <= 0.05 for a in known.values()))

            def paid(t: BreakTest) -> BreakTest:
                p = min(1.0, len(known) * t.p_value)
                return replace(t, p_value=p, p_sharp=min(1.0, max(p, clear * t.p_sharp)))

            out += _told(replace(job, group=best), key, known[best].each(paid))
    return out


def count_tests(
    table: ColumnTable, job: Job, rng: np.random.Generator, *, replicas: int = 499,
    weeks: bool = True,
) -> list[Test]:
    """Rows per period or per bin. Any bell-shaped density bends, so along a measured
    variable only jumps are searched; along time a bend is a change of pace, and more rows for a
    while are a rush. ``weeks``: may that be counted in weeks, if there are enough rows?"""
    r = table[job.running]
    known, timed = np.isfinite(r.values), r.kind == "time"
    x = r.values[known]
    # born before and after a day: the rows of a rule are counted along a time as well
    asked = ("jump",) if not timed else job.kinds if job.design == "arrivals" else KINDS
    kinds = tuple(k for k in asked if k != SPELL)
    weeks = weeks and timed and job.at is None and SPELL in asked and _whole_weeks(x) > 0
    # What lasts a while may begin and end in the middle of a month, and is looked for in weeks.
    # What lasts for good shows in months as well, where a busy week after another does not look
    # like a new level.
    months = [replace(job, only=kinds)] if weeks and kinds else []
    if weeks:
        rare = tuple(k for k in job.targets if not by_week(
            r, x, None if k == ROWS else _rows_of(table, k)[known]))
        months += [replace(job, targets=rare, only=(SPELL,))] if rare else []
        rest = replace(job, targets=tuple(k for k in job.targets if k not in rare), only=(SPELL,))
    if months:
        return [t for j, by in (*((j, False) for j in months), (rest, True)) if j.targets
                for t in count_tests(table, j, rng, replicas=replicas, weeks=by)]
    if x.size < 50 or np.unique(x).size < 15:
        why = "fewer than 50 rows or 15 distinct values"
        return [_record(job, key, untestable(k, why, x.size)) for key in job.targets
                for k in asked]
    edges = count_edges(x, timed, job.at, job.end, weeks)
    at, last = (c if c is None or not (timed and _is_edge(edges, c)) else
                float(edges[np.argmin(np.abs(edges - c))]) for c in (job.at, job.end))
    use, gone = periods_of(edges, job), periods_out(edges, job)
    if use.sum() < 2:
        return [_record(job, key, untestable(k, "too few periods" if timed else "too few bins", 0))
                for key in job.targets for k in asked]
    begin, end = edges[:-1][use], edges[1:][use]
    n = np.histogram(x, edges)[0][use]
    # a density is a bell, not a trend: it needs a flexible background even over few values
    # rows that hang together lie together: neighbouring bins are not independent then
    clumped = timed or table.panel is not None or table.series is not None
    unit = table.repeated(job.running)
    unit = None if unit is None else unit[known]
    parts = 1 if unit is None else min(PARTS, int(unit.max()) + 1)
    grid = BreakScanner((begin + end) / 2, begin, np.full(begin.size, float(parts)), end=end,
                        serial=clumped, kinds=kinds, min_side=5 * parts,
                        min_bins=5, counted=unit is None, per_df=6 if timed else 3,
                        at=at if last is None else None, most=2, cluster=None if unit is None else (
                            np.tile(np.arange(begin.size), parts),
                            np.repeat(np.arange(parts), begin.size)))
    made = Scanners(None if last is None else (at, last))
    own = rng.spawn(1)[0] if SPELL in asked else None
    # the season is that of all periods, with a jump at both ends of the stretch
    shapes = [*(steps_at((edges[:-1] + edges[1:]) / 2, job.between) if job.between else []),
              *([gone.astype(float)] if gone.any() else [])]
    out = []
    for key in job.targets:
        g, inside, total = None, int(n.sum()), int(n.sum())
        if key != ROWS:
            g = _rows_of(table, key)[known]
            inside, total = int(np.histogram(x[g], edges)[0][use].sum()), int(g.sum())
        seen, what = arriving(r, edges, g, unit)
        c = without_season(r, edges, seen,
                           shape=np.stack(shapes) if shapes else None)[0]
        season, c = seen - c, c[use]
        units = UNITS_COUNTED if unit is None else np.unique(unit if g is None else unit[g]).size
        few = ("fewer than 50 rows in the group" if total < 50 else
               f"only {units} units to count (need {UNITS_COUNTED})" if units < UNITS_COUNTED else
               f"the rows of the group lie on fewer than {LEAST} days" if what.x.size < LEAST
               else None)
        tests = grid.scan(c, rng, replicas=replicas, rows=None if unit is None else counts_by_unit(
            x, edges, unit, parts, g)[:, use].ravel()) if few is None else {
            k: untestable(k, few, total) for k in asked}
        if SPELL in asked and few is None:
            tests[SPELL] = made.of(grid).scan(c, own, replicas=replicas,
                                              noise=counted(c.size, what.lot))
        if not timed and job.at is None and tests["jump"].p_value <= REFINE_BELOW:
            tests["jump"] = tests["jump"].each(
                lambda t: _refine_density(t, x, edges))
        for t in tests.values():
            if weeks and unit is None and t.p_value <= REFINE_BELOW:
                t = _to_the_days(t, x if g is None else x[g], edges, season, use)
            out += _told(job, key, t, counts="periods" if timed else "bins", rows=inside)
    return out


def _rows_of(table: ColumnTable, target: str) -> np.ndarray:
    """The rows of the group whose number is the ``target``."""
    return table[target.removeprefix(f"{ROWS}: ")].values == 1


def values_once(table: ColumnTable, key: str) -> np.ndarray:
    """A measured variable in the units of the file, with the latest value of every unit of a
    panel: a firm that has 49 workers for ten years is one firm."""
    x, unit = raw(table[key]), table.repeated(key)
    if unit is None:
        return x[np.isfinite(x)]
    when = table[table.panel.time].values
    rows = np.flatnonzero(np.isfinite(x) & (unit >= 0) & np.isfinite(when))
    rows = rows[np.argsort(-when[rows], kind="stable")]
    return x[rows[np.unique(unit[rows], return_index=True)[1]]]


def natural(v: Variable, at: float) -> float:
    """A place on the scale of a variable, in the units of the file: 40,000 and not 39,999.99."""
    return float(f"{10.0**at:.12g}") if v.transform == "log10" else float(at)


def _pile_test(table, job, rng, replicas) -> Test:
    """Rows that pile up at the threshold of the job; without one, at any round value."""
    r = table[job.running]
    x = values_once(table, r.key)
    e = find_pile(x, rng, replicas=min(replicas, 199)) if job.at is None else excess_mass(
        x, natural(r, job.at), rng, replicas=replicas)
    why = "more than half of the rows lie there: that is where the table is, and no pile" if (
        e.rows > 0.5 * e.n) else e.reason
    if why is not None:
        return _record(job, ROWS, untestable("pile", why, x.size))
    below, above = x[x < e.threshold], x[x >= e.threshold]
    place = e.place[0], max(e.place[1], e.threshold)
    if r.transform == "log10":
        place, gap = np.log10(place), np.log10((below.max(), above.min()))
    else:
        gap = below.max(), above.min()
    return Test(job.design, r.key, ROWS, "pile", None, None,
                float(np.log10(e.threshold)) if r.transform == "log10" else e.threshold,
                (float(place[0]), float(place[1])), (float(gap[0]), float(gap[1])), float("nan"),
                e.p_value, e.p_value, 0.0, 2, e.n, below.size, above.size, job.label, None,
                rows=e.n, named=_named(job))


def _waves_test(table, job, key) -> Test:
    late, group = table[job.running], table[job.group]
    if nobody_else(table, job.running, job.group, key):
        return failed_tests(replace(job, targets=(key,)), "there is nobody to compare with")[0]
    e = two_periods(table[key].values, late.values, group.values, table.pairs,
                    table.made_of(group, late))
    nan, other = float("nan"), None if job.named else _the_other(table, group)
    rest, own = np.abs(e.means[:, 1] - e.means[:, 0])
    if other is not None and rest > own:  # the answer is the same, and is told for who changed
        group = other
    return Test("waves", job.running, key, "jump", group.key, None, 1.0, (0.0, 1.0), (0.0, 1.0),
                nan, e.p_value, e.p_value, nan, 0, int(e.counts.sum()), int(e.counts[:, 0].sum()),
                int(e.counts[:, 1].sum()), job.label, e.reason, rows=int(e.counts.sum()))


def _broke_away(x, y, flag, rng, s: Subset, replicas, independent) -> tuple[float, float, float]:
    """(p-value, last period before, first one after): did the gap between the group and the others
    break at that date, or is it a smooth curve? Where periods were put together the change may
    have begun in any of them. Each is asked, and the clearest answer is one of that many."""
    def asked(at: float) -> float:
        gap = group_break(x, y, flag, rng, at=at, kinds=("jump",), replicas=replicas,
                          independent=independent).tests["jump"]
        return float(np.nan_to_num(gap.p_value, nan=1.0))

    if s.together == 1:
        return asked(s.cutoff), s.around[0], s.cutoff
    seen = np.unique(x[np.isfinite(x) & np.isfinite(y)])
    places = seen[(seen > s.around[0]) & (seen <= s.around[1])]
    places = places[np.unique(np.linspace(0, places.size - 1, MOST_PLACES).astype(int))]
    p = [asked(float(at)) for at in places]
    at = float(places[int(np.argmin(p))])
    return min(1.0, len(p) * min(p)), float(seen[seen < at].max()), at


def _subset_test(table, job, key, rng, replicas) -> Test:
    """Did some units change while the others did not?

    It may be a single one where nobody asks every unit by itself. Units can also drift apart
    smoothly, as those do that all grow by the same percentage. So the gap between the group and
    the others has to show a break at that date, too.
    """
    x, names = table[job.running].values, table.labels(job.unit)
    known = (names != None) & ~np.isin(names.astype(str), job.without)  # noqa: E711
    levels, ids = np.unique(names[known].astype(str), return_inverse=True)
    unit = np.full(table.n, -1)
    unit[known] = ids
    asked = {v.key for v in (*table.variables, *table.unit_flags) if v.source == job.unit}
    alone = levels.size > len(asked)
    rows = key == ROWS
    if rows:
        edges = count_grid(x[np.isfinite(x)], True)
        edges = edges[:-1] if edges.size > 12 else edges  # the newest period is still filling up
        use = np.flatnonzero(np.bincount(ids) >= FEWEST_ROWS)
        y = np.concatenate([counts(x, edges, unit == i, dated=table[
            job.running].transform == "date") for i in use] or [np.zeros(0)])
        s = subset_break(np.tile(edges[:-1], use.size), y, np.repeat(use, edges.size - 1), rng,
                         replicas=replicas, alone=alone)
        ok = np.isfinite(x) & (unit >= 0)
        s = replace(s, n=int(ok.sum()))
    else:
        y = table.along(job.running, key).values
        s = subset_break(x, y, unit, rng, replicas=replicas, alone=alone)
        ok = np.isfinite(x) & np.isfinite(y) & (unit >= 0)
    p, before, at = s.p_value, s.around[0], s.cutoff
    if p <= REFINE_BELOW:
        flag = np.where(unit >= 0, np.isin(unit, s.moved), np.nan)
        if rows:  # the share of the group among all rows
            scanner, b = row_scanner(x[ok], at=s.cutoff)
            gap = scanner.scan(b.mean(flag[ok]), rng, replicas=replicas, rows=flag[ok])["jump"]
            smooth = float(np.nan_to_num(gap.p_value, nan=1.0))
        else:
            smooth, before, at = _broke_away(x, y, flag, rng, s, replicas, table.dependent(
                job.running, key) is None)
        p = p if smooth <= SMOOTH else max(p, smooth)
    t = BreakTest("jump", at, s.around, (before, at), s.score, p, float("nan"), 0.0, 0, s.n,
                  int((x[ok] < at).sum()), int((x[ok] >= at).sum()), s.reason)
    return replace(_record(job, key, t), moved=tuple(str(m) for m in levels[s.moved]),
                   without=job.without)


def _exposure_tests(table, job, rng, replicas) -> list[Test]:
    """Does an outcome depend on the amount ``job.group`` in another way from some date on?"""
    x, a = table[job.running].values, held(table, job.running, job.group, job.unit)
    ids, out, known = None if job.unit is None else table.units[job.unit], [], {}
    for key in job.targets:
        v = outcome_of(table, job.running, key, a, ids)
        found = exposure_break(
            x, v.values, a, rng, unit=ids, replicas=replicas, at=job.at, known=known,
            independent=table.dependent(job.running, key) is None,
            places=[who for name, who in table.units.items() if name != v.source])
        rows = np.isfinite(x) & np.isfinite(v.values) & np.isfinite(a)
        out += [_record(job, key, t, rows=rows.sum(), timed=True) for t in found.tests.values()]
    return out


def _trial_test(table, job, key, rng, replicas) -> Test:
    arms = table.arms[job.running]
    c = compare(table[key].values, arms.on.values, rng, block=arms.blocks, cluster=arms.wholes,
                draws=replicas)
    nan = float("nan")
    return Test("trial", job.running, key, "jump", None, arms.whole, 1.0, (0.0, 1.0), (0.0, 1.0),
                nan, c.p_value, c.p_value, nan, 0, sum(c.counts), *c.counts, job.label, c.reason,
                within=arms.block, rows=sum(c.counts))


def rows_at(table: ColumnTable, target: str, group: str | None) -> tuple[
        np.ndarray | None, np.ndarray | None]:
    """The values of ``target`` and which rows belong to ``group``; None for the number of rows,
    and for all rows."""
    if target not in table:
        group = None if target == ROWS else target.removeprefix(f"{ROWS}: ")
    return (table[target].values if target in table else None,
            None if group is None else table[group].values == 1)


def _feast_tests(table, job, rng, replicas) -> list[Test]:
    """What happens at a feast, for every target. Clear answers are looked at more closely."""
    r, feast = table[job.running], next(f for f in FEASTS if f.name == job.label)
    day, nan, more, out = days_of(r), float("nan"), None, []
    when = calendars(feast, day, rng, replicas)
    for key in job.targets:
        values, keep = rows_at(table, key, job.group)
        use = np.isfinite(day) & (True if keep is None else keep) & (
            True if values is None else np.isfinite(values))
        once = values is None and by_the_day(r, keep).days  # rows come in lots
        m = unanswered(when) if isinstance(when, str) else around(
            day, when, values=values, keep=keep, once=once)
        if m.p_value <= REFINE_BELOW and replicas < MORE_CALENDARS:
            more = more or calendars(feast, day, rng, MORE_CALENDARS)
            m = around(day, more, values=values, keep=keep, once=once)
        last = nan if m.reason else float(r.values[day >= when.first + when.on[0, -1]].min())
        out.append(Test("feast", r.key, key, "jump", job.group, None, last, (last, last),
                        (last, last), nan, m.p_value, m.p_value, nan, 0, sum(m.n), *m.n,
                        job.label, m.reason, rows=int(use.sum())))
    return out


def _policy_test(table, job, key, rng, replicas) -> Test:
    """What a policy did, or an amount that units change in steps."""
    ids, draws = table.units[job.unit], min(replicas, 299)
    use = ids >= 0
    columns = [table[k].values[use] for k in (job.running, job.group, key)]
    e = dose_effect(ids[use], *columns, rng, permutations=draws) if job.design == "dose" else (
        adoption_effect(ids[use], *columns, rng, permutations=draws, spells=True))
    nan = float("nan")
    when = e.trajectories["adoption"] if e.trajectories else np.array([nan])
    first, last = float(when[0]), float(when[-1])
    return Test(job.design, job.running, key, "jump", job.group, job.unit, float(np.median(when)),
                (first, last), (first, last), nan, e.p_value, e.p_value, nan, 0,
                int(use.sum()), e.n_control, e.n_treated, job.label, e.reason,
                counts="rows (n), units without and with it (n_left, n_right)",
                rows=int(np.all(np.isfinite(columns), axis=0).sum()), adoption=e)
