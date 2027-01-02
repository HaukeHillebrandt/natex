"""From a test result to a finding a reader can judge: effect, checks, grade, words.

Each design gets the checks that matter for it. A check says what was done and
what came out; it fails, passes, or states that it could not be run. The grade
summarises them:

``strong``    at least four checks ran, all passed, and the design has a comparison; the
              result was repeated (placebo or held-out rows), is clear after the search,
              and something says why it happens there (``Check.needed``)
``moderate``  at most one check failed, or nothing failed but one of these is missing; a place that
              was only found has to be as clear as for ``strong``, or two columns that do not
              scatter together break there (:mod:`natex.sweep.agree`)
``weak``      two or more checks failed, or one that decides on its own (``Check.decisive``; the
              held-out halves do where only the search has found the place), or
              one that names another explanation (``EXPLAINED``), or the size may be zero, or one
              failed and the result could be luck among so many questions; or the answer is no
              (``Test.clear``), and the finding says how large a change could still be; or it is
              news about the table (``Finding.news``), which the page tells in a section of its own

"Strong" means the pattern is real, abrupt and not explained by the usual
artefacts. Whether it is causal rests on the assumption printed with it.

A break along a measured variable that nothing explains is never strong. Real tables are
full of them: first basemen drop fewer balls than others, and a two-year degree takes two
years. A rule in the table, a change of sign, or somebody who names the rule makes the
difference, so the finding asks for one. Rows that pile up at one value, or around it, are weak
without a rule: many people work 40 hours and have no savings. Only a pile on one side of a value
looks like people who stay below a limit.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace

import numpy as np

from natex.data.parse import decimal_year_to_date, name_parts, name_words, tells_age
from natex.estimate.bunching import ExcessMass, excess_mass, widest_pile
from natex.sweep.breaks import SHARP, bin_series
from natex.sweep.by_date import dates_of, turning_day
from natex.sweep.columns import ColumnTable, Variable, steps_at
from natex.sweep.comparable import nobody_else
from natex.sweep.corners import Made
from natex.sweep.cuts import Cut
from natex.sweep.designs import (
    EVERYWHERE,
    MORE_CALENDARS,
    NATURAL,
    ROWS,
    Job,
    Test,
    _align,
    arriving,
    borders,
    count_grid,
    count_of,
    count_tests,
    natural,
    part_of,
    periods_of,
    periods_out,
    rows_at,
    values_once,
    without_season,
)
from natex.sweep.did import (
    BESIDE,
    AdoptionEffect,
    GroupEffect,
    GroupSeries,
    adoption_effect,
    from_the_same_start,
    gap_effect,
    group_series,
    held_out_group,
    in_space_placebo,
    movers,
    two_periods,
)
from natex.sweep.dose import DoseEffect
from natex.sweep.feasts import FEASTS, Moved, around, calendars, course, days_of
from natex.sweep.labels import adds_up, in_words, moved, periods, plain
from natex.sweep.local import (
    ITSELF,
    QUICK,
    Halves,
    HeldOut,
    LeaveOut,
    LocalFit,
    Placebo,
    drop_groups,
    held_out_check,
    local_effect,
    local_fit,
    measure,
    placebo_cutoffs,
    summarise_halves,
    width_check,
    with_categories,
    with_control,
)
from natex.sweep.lots import SOME, as_counted, by_the_day, one_vote
from natex.sweep.season import part_of_year
from natex.sweep.sides import Restless, Sides, restless, who_moved
from natex.sweep.since import few_periods
from natex.sweep.spells import SPELL, during
from natex.sweep.trial import CONSTANT, Arms, Contrast, compare, without_one
from natex.words import (
    MINUS,
    any_of,
    apart,
    are_many,
    capitalized,
    format_number,
    name_first,
    one_of,
    value_text,
)

GRADES = ("strong", "moderate", "weak")
NONE = "none"  # what is printed in place of a grade when the answer is no
CLEAR = 0.01  # share of false alarms among findings this clear that "strong" allows, and "moderate"
# where nothing but the search says that it should happen there; these designs look for a place:
PLACES = ("rd", "within", "corner", "its", "did", "subset", "exposure", "density", "arrivals",
          "feast")
SEARCHED, RULE, SIZE = "clear after the search", "known rule", "clear size"
SAME_START = "same start"
NEAREST = "at the date itself", "at the cutoff itself"
KEPT, FILLED = "table kept alike", "the world, not the table"
SAME_NUMBER, SISTERS = "same number of rows", "other tables"
CALM, ONE_GROUP, MIX, POSSIBLE = ("others stay calm", "no single group", "mix of rows",
                                  "possible levels")
ONE_DAY, SEVERAL = "no single day", 3  # rows of one day
LISTED = "who is listed"  # see :mod:`natex.sweep.listed`
TOGETHER, RARE = "seen together", 0.05  # of the rows: so few say nothing about the others' season
HALVES = "held-out halves"
BEGINS = "inside the table"
USUAL = "more than its usual steps"  # see :mod:`natex.sweep.stocks`
# What these say when they fail is another explanation: it happened to everybody, the table was
# kept in another way, one group did it all, other kinds of rows came in, or the size cannot be.
# The best of such findings is weak, whatever else speaks for it. ``SIZE`` names no other
# explanation, but decides as well: a search can be sure that something changes at a date, and who
# reads "27 fewer, and it may be 25 more" has learned nothing that could be called an effect
EXPLAINED = (CALM, KEPT, ONE_GROUP, MIX, POSSIBLE, LISTED, USUAL, SIZE)
CAUSAL = "This is causal if"  # how the assumption of a finding begins
NO_CAUSE = "As an answer about cause and effect this holds if"
NARROW = " and rule out larger changes."  # how the sentence goes on that says what they allow
# columns whose values are names, which need no "country = " in front of them
NAMED = {
    "agency", "bank", "brand", "categorization", "category", "city", "company", "continent",
    "country", "county", "district", "domain", "field", "firm", "hospital", "industry", "maker",
    "manufacturer", "nation", "occupation", "organisation", "organization", "owner", "party",
    "product", "profession", "province", "publisher", "region", "school", "sector", "species",
    "state", "team", "town", "university", "vendor", "village",
}
CLOCKS = {"minute", "hour", "day", "week", "month", "quarter", "period", "round", "wave", "season",
          "term", "semester"}  # counted from 1 on
UNITS = {"seconds", "minutes", "hours", "days", "weeks", "months", "quarters", "years", "km",
         "miles", "meters", "metres", "cm", "mm", "kg", "tons", "dollars", "euros"}
SETTLED = 0.001  # a break in one column this sharp settles the place for the others
A_QUARTER = 0.25  # a group with this share of the rows, or less, is not what "the rows" do
NEARLY_ALL = 0.8  # a group with this share of the rows: all rows move by nearly as much as it does
FEW_THERE = 0.05  # of all rows on one side of a jump in their number: a list begins or ends there
SWITCH = 0.4  # a yes/no column that flips for this share of the rows acts like a rule
# A curve bends everywhere a little. At 19 in 20 other points the trend may change by half of a
# bend at most, and by a fifth where a rise turns into a fall or the reverse: the top of every
# smooth hump is its sharpest point. Of 3,900 smooth curves tested at their sharpest point 11 pass
ELSEWHERE, TURNING = 1 / 2, 1 / 5
FLAT = 0.15  # a slope this small next to the change of slope is none


class TooLittle(ValueError):
    """What is left of the rows is not enough to tell what a test has found. No fault of ours."""


@dataclass(frozen=True)
class Check:
    name: str
    passed: bool | None  # None: could not be run on these data
    detail: str
    decisive: bool = False  # failing this one alone means that the finding does not hold up
    needed: bool = False  # as long as this one is open the finding is at most moderate


@dataclass(frozen=True)
class PerUnit:
    """What an outcome does for every unit of a treatment that is an amount, or that not every
    row takes up."""

    estimate: float  # for a treatment that is higher by one unit
    interval: tuple[float, float]  # 95%; without end where the data cannot tell
    of: str  # the column that holds the treatment
    unit: str  # one unit of it: "1 of minwage"
    told: str = ""  # the step of the sentence: "for every 1 by which minwage goes up"
    holds_if: str = ""  # what has to be true for this number, beyond the assumption of the finding


@dataclass(frozen=True)
class Effect:
    """Size of the break on the variable's own scale; levels (jump) or slopes (kink)."""

    estimate: float
    se: float
    ci: tuple[float, float]
    left: float  # just before; for a group: what the comparison implies
    right: float
    robust_ci: tuple[float, float] = (float("nan"), float("nan"))
    bandwidth: float = float("nan")
    scale: str = "as in the table"  # what all numbers above are measured in
    levels: tuple[float, float] = (float("nan"), float("nan"))  # of a jump: left and right as rows,
    percent: float = float("nan")  # dollars, ...; and the change in percent of the left one
    percent_ci: tuple[float, float] = (float("nan"), float("nan"))
    per_unit: PerUnit | None = None  # the same per unit of the treatment, where that is known


@dataclass
class Finding:
    test: Test
    effect: Effect
    checks: list[Check]
    grade: str
    headline: str
    sentence: str
    assumption: str
    also: list[str] = field(default_factory=list)  # what else changes at the same point
    evidence: dict = field(default_factory=dict)  # arrays behind the figure
    comparison: bool = True  # is there anything to compare with?
    table: ColumnTable | None = None  # where it was found, if not in the table as it is

    def add(self, check: Check, first: bool = False) -> None:
        """One more check, made after the finding was first graded."""
        self.checks.insert(0 if first else len(self.checks), check)
        self.regrade()

    def regrade(self) -> None:
        self.grade = grade_of(self.checks, self.comparison) if self.test.clear else "weak"

    @property
    def news(self) -> bool:
        """Is it news about the table: from then on a cell is filled in, or somebody knows what
        nobody knew? That is no evidence about the world, but worth telling."""
        return self.test.clear and any(c.name == FILLED and not c.passed for c in self.checks)

    @property
    def paragraph(self) -> str:
        return f"{self.sentence} {self.assumption}"


# ---------------------------------------------------------------------------------------
# words
# ---------------------------------------------------------------------------------------


def round_number_in(lo: float, hi: float, above: bool = False) -> float:
    """The roundest number in [lo, hi], or in (lo, hi]: thresholds set by people are round."""
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return lo
    lo, hi = min(lo, hi), max(lo, hi)
    above = above and hi > lo
    if lo <= 0 <= hi and not (above and lo == 0):
        return 0.0
    top = np.floor(np.log10(max(abs(lo), abs(hi))))
    for digits in range(8):
        for multiple in (10.0, 5.0, 1.0):
            step = multiple * 10.0 ** (top - digits)
            k = np.floor(lo / step + 1e-9) + 1 if above else np.ceil(lo / step - 1e-9)
            if k * step <= hi * (1 + 1e-12 * np.sign(hi)):
                return float(f"{k * step:.12g}")
    return lo


def name_of(v: Variable, rows: str = "rows") -> str:
    """How a variable is called in a sentence."""
    if v.kind != "binary":
        return v.key
    if v.transform == "reported":
        return f"share of {rows} that report {v.source}"
    return f"share of {rows} with {v.key}"


def called(g: Variable) -> str:
    """A group in a sentence: "region = north", but "income below 20,000"."""
    return g.among if isinstance(g, Cut) else g.short or g.key


def who(g: Variable) -> str:
    """A group in a headline: "China" says enough, but "certainty = likely" does not."""
    if isinstance(g, Cut):
        return g.among
    value = called(g).removeprefix(f"{g.source} = ")
    named = set(re.findall("[a-z]+", g.source.lower())) & NAMED
    return value if named and re.search("[A-Za-z]{2}", value) else called(g)


def _the(v: Variable, rows: str) -> str:
    return f"the {name_of(v, rows)}" if v.kind == "binary" else v.key


def _average(v: Variable, rows: str) -> str:
    """Subject of a sentence that takes a singular verb whatever the column is called."""
    if v.kind == "binary":
        return _the(v, rows)
    return f"the typical value of {v.key}" if v.transform == "log10" else (
        f"the average of {v.key}" if v.base is None else f"the typical value behind {v.key}")


def _over(a: float, b: float) -> float:
    """a / b, NaN when that is undefined."""
    return float(a / b) if np.isfinite(a) and np.isfinite(b) and b != 0 else float("nan")


def cut_words(r: Variable, t: Test) -> str:
    """The cutoff in words: as somebody named it. Else a round number, but only one that a
    reader could not tell from the estimated position (inside the empty gap, or within 1.5% of
    the range)."""
    if np.isfinite(t.named) and t.kind != "pile":
        return r.place(t.named) if r.kind == "time" else value_text(natural(r, t.named))
    if r.kind == "time":
        return r.place(t.cutoff) if _to_the_day(r, t) else r.show(t.cutoff)
    if t.kind == "pile":  # one of the round values that were tried, or named
        return value_text(natural(r, t.cutoff))
    if t.design == "density":  # rows that pile up name the value themselves
        pile = _pile(r.values[np.isfinite(r.values)], t.gap)
        if pile is not None:
            return format_number(10.0**pile if r.transform == "log10" else pile)
    return value_text(_roundest(r, t))


def _to_the_day(r: Variable, t: Test) -> bool:
    """Whether the data say within two weeks when it happened, and not only in which month. Rows
    may be counted by the month."""
    if r.transform != "date" or t.kind != "jump" or not np.isfinite(t.cutoff):
        return False
    first, last = min(t.cutoff_ci[0], t.gap[0]), max(t.cutoff_ci[1], t.gap[1])
    whole = t.design == "arrivals" and decimal_year_to_date(t.cutoff).day == 1
    return last - first <= 14.5 / 365 and not whole


def _where(r: Variable, t: Test) -> str:
    """The cutoff in a headline: "at score = 60", "in 1990", "in Aug 2023", "on 2022-11-30". It is
    "around Aug 2023" if only the search found it and a steep but smooth change fits as well."""
    if t.kind == SPELL:
        return during(r, t.cutoff, t.end, t.counts == "periods" or bool(np.isfinite(t.named)))
    if isinstance(r, Made) and r.where:
        return r.where
    at = cut_words(r, t)
    if r.kind != "time" or tells_age(r.key):  # those born before and after are people
        return f"at {r.key} = {at}"
    if t.clear and t.p_sharp > SHARP and t.label is None and np.isnan(t.named):
        return f"around {at}"
    return f"{'on' if re.fullmatch(r'[0-9]+-[0-9]+-[0-9]+', at) else 'in'} {at}"


def _starts_later(r: Variable, t: Test, sides: dict[str, np.ndarray] | None = None) -> str:
    """Said when the rows that are compared begin more than a month after a named day, or in a
    later year than a named one. ``sides``: if two groups are compared, the times of the rows of
    each; the one that begins later counts."""
    wait = 31.5 / 365 if r.transform == "date" else 1e-9
    if r.kind != "time" or np.isnan(t.named):
        return ""
    what, first = "row", t.gap[1]
    for name, when in (sides or {}).items():
        when = when[when >= t.named - 1e-9]
        if when.size and when.min() > first:
            what, first = name, float(when.min())
    return f" The first {what} since {cut_words(r, t)} is from {r.show(first)}." \
        if first - t.named > wait else ""


def _roundest(r: Variable, t: Test) -> float:
    """The round number that the data allow as the cutoff, in the units of the table."""
    x = r.values[np.isfinite(r.values)]
    near = 0.015 * float(np.subtract(*np.quantile(x, [0.99, 0.01])))
    lo = min(max(t.cutoff_ci[0], t.cutoff - near), t.gap[0])
    hi = max(min(t.cutoff_ci[1], t.cutoff + near), t.gap[1])
    if r.transform == "log10":
        lo, hi = 10.0**lo, 10.0**hi
    # the last value on the left side is not the threshold itself, except next to a notch
    return round_number_in(lo, hi, above=t.design != "density")


def cut_place(r: Variable, t: Test) -> float:
    """Where a figure draws the cutoff: at the number that names it, if no row lies between. A
    named day is drawn where it is, also if nothing follows for a while."""
    place = t.named
    if r.kind == "time":
        return place if np.isfinite(place) else t.cutoff
    if not np.isfinite(place):
        place = _roundest(r, t)
        place = float(np.log10(place)) if r.transform == "log10" else place
    return place if t.gap[0] < place <= t.gap[1] else t.cutoff


def _pile(x: np.ndarray, gap: tuple[float, float]) -> float | None:
    """The value at the edge of a jump in the number of rows that many of them share exactly."""
    size = {v: int((x == v).sum()) for v in gap}
    pile = max(size, key=size.get)
    if size[pile] < 5:
        return None
    values, count = np.unique(x, return_counts=True)
    at = int(np.searchsorted(values, pile))
    around = np.r_[count[max(at - 10, 0): at], count[at + 1: at + 11]]
    return float(pile) if around.size and size[pile] >= 3 * np.median(around) + 2 else None


def step_name(width: float, r: Variable) -> str:
    """What one counting step is called: month, 4 days, 0.1 of margin."""
    if r.kind != "time":
        return _steps(r, width)
    if r.transform == "date" or "year" in r.key.lower():
        names = {0.5: "half-year", 0.25: "quarter", 1 / 12: "month"}  # some have 28 days
        short = next((k for w, k in names.items() if abs(w - width) < 0.007), None)
        weeks = 365.25 * width / 7
        if r.transform == "date" and weeks < 2.5 and abs(weeks - round(weeks)) < 0.01:
            return _many(round(weeks), "weeks")
        days = r.transform == "date" and width < 0.95  # half of a stretch that somebody named
        return short or (_many(round(365.25 * width), "days") if days else _many(width, "years"))
    return _many(width, next((f"{w}s" for w in name_words(r.key) if w in CLOCKS), "periods"))


def _many(n: float, things: str) -> str:
    """4 days, but one of them is a "day": "per 4 days", "per day"."""
    return things.removesuffix("s") if n == 1 else f"{format_number(n)} {things}"


def _steps(r: Variable, step: float) -> str:
    """A step along a measured variable, in its unit if the name tells it."""
    name = _steps_of(r)
    if r.transform == "log10":
        wide = 10.0**step
        return f"step of {_percent(wide)} in {name}" if wide < 2 else (
            f"step to {format_number(round(wide, 1))} times the {name}")
    before, after = name_parts(name)
    unit = next((w for w in (*before, *after) if w in UNITS), None)
    if unit is not None:
        return _many(step, unit)
    if r.top == 100:
        return f"{_many(step, 'points')} of {name}"
    return f"{_many(step, 'units') if step >= 1 else format_number(step)} of {name}"


def _steps_of(r: Variable) -> str:
    """What a step along a variable is a step of: a score minus its cutoff moves as the score."""
    return r.of[0] if isinstance(r, Made) and r.where else r.key


def _level(v: Variable | None, x: float) -> str:
    ends = _ends(v)
    if ends is not None:
        return ends.show(min(max(ends.times * x, 0.0), ends.all), ends.digits)
    return format_number(_plain(v, x))


def logs_of(v: Variable | None) -> float | None:
    """The base of the logarithms in which a column is compared: those of the table, or taken
    here because the column is a price or a size. None for everything else."""
    return None if v is None else 10.0 if v.transform == "log10" else v.base


def _plain(v: Variable | None, x: float) -> float:
    """A value as a reader knows it: rows, not their square root, dollars, not their logarithm."""
    if v is None:
        return float(count_of(x))
    base = logs_of(v)
    return x if base is None else base**x


def _percent(r: float) -> str:
    """How far a ratio is from one. What is not all gone is not told as 100%."""
    x, left = 100 * abs(r - 1), 100 * r
    digits = int(np.ceil(-np.log10(left))) if 0 < left < 0.6 else 0 if x >= 9.95 else 1
    return f"{x:.{digits}f}%"


def _ratio(r: float, many: bool = False) -> str:
    """How two levels, or two numbers of things, compare. Twice as many are not "two times more"."""
    more, less, much = ("more", "fewer", "many") if many else ("higher", "lower", "high")
    if r >= 2:
        return f"{format_number(round(r, 1))} times as {much}"
    if r < 0.01:
        return f"more than 99% {less}"
    return f"equally {much}" if abs(r - 1) < 5e-4 else f"{_percent(r)} {more if r > 1 else less}"


def than(size: str) -> str:
    """The word behind a size: 3 points higher "than", 2.3 times as high "as"."""
    return "as" if " times as " in size or size.startswith("equally") else "than"


def _signed(x: float, spec: str) -> str:
    return f"{'+' if x >= 0 else MINUS}{abs(x):{spec}}"


def _factors(*r: float) -> list[str]:
    """Ratios: −30% and +12%, or 3.4x when one of them is twice as much or more."""
    if all(q < 2 for q in r):
        return [f"{'+' if q >= 1 else MINUS}{_percent(q)}" for q in r]
    return [f"{q:.2g}x" if q < 100 else f"{q:.0f}x" for q in r]


@dataclass(frozen=True)
class Told:
    """A change in words, on the scale that a reader knows."""

    left: str  # just before it, or what the comparison implies
    right: str
    size: str  # "3.2 higher"; empty when nobody can say
    low: str  # the two ends of the interval on their own: "1.1 lower"
    high: str
    interval: str  # "1.1 to 5.3"
    beside: str = "."  # is that much? told with numbers that can be checked in the table
    of: str = "difference"  # what the interval belongs to
    note: str = ""  # what a reader has to know about these numbers
    rough: bool = False  # the comparison expects what cannot be, so its size is a guess

    @property
    def both(self) -> str:
        """Size and interval, in brackets behind the two levels."""
        said = [self.size, "" if self.rough else f"95% interval {self.interval}"]
        return f" ({'; '.join(q for q in said if q)})" if any(said) else ""

    @property
    def the_left(self) -> str:
        """The level on the left behind "instead of"."""
        return f"the {self.left}"


@dataclass(frozen=True)
class _Ends:
    """A scale that ends at nothing and at everything: a share, or a percentage of something."""

    times: float  # from the column to the number that is printed
    all: float  # how everything is printed: 100, or 1
    unit: str
    digits: int  # behind the point, at least

    def show(self, x: float, digits: int) -> str:
        return f"{x:.{digits}f}{self.unit}"

    def differ(self, d: float, digits: int, points: str = "percentage point") -> str:
        """How two shares differ: 3 percentage points higher."""
        size = f"{abs(d):.{digits}f}"
        if float(size) == 0:
            return "equally high"
        unit = f" {points}{'' if size == '1' else 's'}" if self.unit else ""
        return f"{size}{unit} {'higher' if d > 0 else 'lower'}"


def _ends(v: Variable | None) -> _Ends | None:
    if v is None or v.transform == "log10" or v.kind != "binary" and v.top is None:
        return None
    if v.kind == "binary":
        return _Ends(100.0, 100.0, "%", 0)
    return _Ends(1.0, 100.0, "%", 1) if v.top == 100 else _Ends(1.0, 1.0, "", 2)


def _agree(a: float, b: float, digits: int) -> tuple[float, float, int]:
    """Two shares, rounded so that their difference shows and is the one between what is printed:
    43% and 48% differ by 5 points, also where it is 42.6% and 48.4%."""
    gap = abs(b - a)
    while 1e-6 < gap < 10.0**-digits:
        digits += 1
    for d in (digits, digits + 1):
        x, y = round(a, d), round(b, d)
        if abs(y - x - round(b - a, d)) < 10.0**-d / 2:
            break
    return x, y, d


def _told_share(v: Variable, e: Effect, s: _Ends) -> Told:
    """A change of a share. A straight line may expect less than nothing, or more than everything.
    What is printed are shares that can be: both levels, their difference, and the ends of the
    interval as changes from the level on the left. A note says so."""

    def held(x: float) -> float:
        return min(max(x, 0.0), s.all)

    left, right, slack = s.times * e.left, s.times * e.right, s.all / 200
    moves = [s.times * q for q in e.ci]
    if np.isfinite(left):
        moves = [held(left + q) - held(left) for q in moves]
    moves = [min(max(q, -s.all), s.all) if np.isfinite(q) else q for q in moves]
    k, most = s.digits, max(map(abs, moves))
    while 0 < most < 10.0 ** (1 - k) and k < 6:
        k += 1
    spread = " to ".join(_signed(q, f".{k}f") for q in moves) + (" points" if s.unit else "")
    told = Told("n/a", "n/a", s.differ(s.times * e.estimate, s.digits),
                *(s.differ(q, k, "point") for q in moves), spread)
    if not (np.isfinite(left) and np.isfinite(right)):
        return told
    a, b, digits = _agree(held(left), held(right), s.digits)
    nothing, everything = s.show(0, 0), s.show(s.all, 0)
    beyond = {f"less than {nothing}": min(left, right) < -slack,
              f"more than {everything}": max(left, right) > s.all + slack}
    shown = [nothing if x < -slack else everything if x > s.all + slack else s.show(y, digits)
             for x, y in ((left, a), (right, b))]
    size, never = s.differ(b - a, digits), " or ".join(k for k, there in beyond.items() if there)
    if never:
        size = "" if a == b else f"at most {size}"
    whole = held(left) + moves[0] <= slack and held(left) + moves[1] >= s.all - slack
    return replace(
        told, left=shown[0], right=shown[1], size=size, rough=bool(never),
        beside=f". That is everything from {nothing} to {everything}: the data cannot tell."
        if whole else NARROW if v.kind == "binary" else _beside(v, e),
        note=never and f"A share cannot be {never}, but the comparison does not know that: take "
        "its numbers as a rough guess.")


def _amount(v: Variable | None, e: Effect, d: float) -> str:
    """A difference ``d`` from the level on the left, in words."""
    if v is None or logs_of(v) is not None:
        return _ratio(_times(v, e, d), many=v is None)
    return f"{format_number(abs(d))} {'higher' if d > 0 else 'lower'}" if d else "equally high"


def _times(v: Variable | None, e: Effect, d: float) -> float:
    """By what a difference ``d`` from the level on the left multiplies that level."""
    if v is None:
        return max(_plain(v, e.left + d), 0.05) / max(_plain(v, e.left), 0.05)
    return logs_of(v) ** d


def _interval(v: Variable | None, e: Effect) -> str:
    if v is None or logs_of(v) is not None:
        return " to ".join(_factors(*(_times(v, e, q) for q in e.ci)))
    return " to ".join(map(format_number, e.ci))


def _change(v: Variable | None, e: Effect) -> tuple[str, str]:
    """(size, interval) of a jump in words."""
    told = _told(v, e)
    return told.size, told.interval + (", so maybe no change" if e.ci[0] <= 0 <= e.ci[1] else "")


def _told(v: Variable | None, e: Effect) -> Told:
    """A jump in words."""
    ends = _ends(v)
    if ends is not None:
        told = _told_share(v, e, ends)
    else:
        left, right = apart(_plain(v, e.left), _plain(v, e.right))
        told = Told(left, right, *(_amount(v, e, q) for q in (e.estimate, *e.ci)), _interval(v, e),
                    _beside(v, e),
                    of="difference" if v is not None and logs_of(v) is None else "change")
        if v is not None and v.base is not None:
            a, b = apart(e.left, e.right)
            told = replace(told, note=f"In the table {left} is {a} and {right} is {b}: "
                           f"{_holds_logs(v)}.")
    low, high = ("no change" if q.startswith("equally") else q for q in (told.low, told.high))
    told = replace(told, low=low, high=high)
    return told if np.isfinite(e.ci).all() else replace(told, interval="not known")


def log_note(v: Variable | None) -> str:
    """Said once where the values behind a column of logarithms are told; empty for others."""
    return "" if v is None or v.base is None else f" {_holds_logs(v)}."


def _holds_logs(v: Variable) -> str:
    """Which logarithms a column holds. A bare "log" does not say it; most programs mean "ln"."""
    if v.base != np.e:
        return f"{v.key} holds logarithms to the base {v.base:.0f}"
    sure = "ln" in name_words(v.key)
    return f"{v.key} {'holds' if sure else 'is taken to hold'} natural logarithms"


def _beside(v: Variable | None, e: Effect) -> str:
    """How wide is the interval? It stands next to what the table itself shows, so that everybody
    can judge whether an answer of no says much."""
    lo, hi = e.ci
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return "."
    if v is None or logs_of(v) is not None:
        return NARROW if _times(v, e, lo) > 1 / 2 and _times(v, e, hi) < 2 else "."
    y = v.values[np.isfinite(v.values)]
    q1, q3 = np.quantile(y, [0.25, 0.75])
    if q3 > q1:
        usual, seen = q3 - q1, (f"half of all values lie between {format_number(q1)} and "
                                f"{format_number(q3)}")
    else:  # most rows share one value
        usual, seen = abs(y.mean()), f"the average is {format_number(y.mean())}"
    return (f"{NARROW} For comparison: {seen}." if max(-lo, hi) <= usual else
            f". That is a lot: {seen}.")


def changed_elsewhere(t: Test) -> str:
    """Who is left out of the comparison, because something happened there at another date."""
    n = len(t.without)
    if not n:
        return ""
    names = ", ".join(t.without[:5]) + (f" and {n - 5} more" if n > 5 else "")
    return (f" {n} of the others changed at another date and {'is' if n == 1 else 'are'} left out: "
            f"{names}.")


def own_switch(table: ColumnTable, t: Test, r: Variable, g: Variable) -> str:
    """Says which yes/no columns switch for the group, and not for the others, where it leaves them:
    a tax that one region has from then on. One unit is too few to test a policy, but the reader
    has to know."""
    said, own = [], {g.source, table[t.target].source}
    first, last = min(t.cutoff_ci[0], t.gap[0]), max(t.cutoff_ci[1], t.gap[1])
    for v in table.variables if t.clear else ():
        known = np.isfinite(r.values) & np.isfinite(v.values)
        mine, rest = known & (g.values == 1), known & (g.values == 0)
        if v.transform != "flag" or v.source in own or not mine.any():
            continue
        x, y = r.values[mine], v.values[mine]
        start = x[y == y[x.argmax()]].min()  # from when on it is what it is at the end
        before, after = x < start, x >= start
        if min(np.unique(x[before]).size, np.unique(x[after]).size) < 3 or (
                np.ptp(y[before]) > 0 or np.ptp(y[after]) > 0) or not (
                first <= x[before].max() < start <= last):
            continue
        sides = [v.values[rest & side] for side in (r.values < start, r.values >= start)]
        if min(q.size for q in sides) and abs(sides[1].mean() - sides[0].mean()) > 0.1:
            continue  # it switches for the others as well
        place = r.place(start)
        when = "at the same time" if start == t.cutoff else (
            f"{'on' if re.fullmatch('[0-9]+-[0-9]+-[0-9]+', place) else 'in'} {place}")
        said.append(f" “{v.key}” switches {'on' if y[after][0] else 'off'} for {who(g)} {when}.")
    return "".join(said[:2])


def _left_out(n: int, of: int, what: str, why: str) -> str:
    """Rows or units on which an answer does not rest."""
    return f" {n:,} of {of:,} {what} {'is' if n == 1 else 'are'} left out: {why}." if n > 0 else ""


def _title(t: Test, yes: str, no: str) -> str:
    """The headline: what changes, or what kind of change was looked for and is not there."""
    return yes if t.clear else f"No clear {no}"


def _luck(t: Test) -> str:
    """Why an answer is no, in numbers."""
    alone = f"p = {t.p_value:.2g}"
    return f"{alone} for this question alone, {t.q_value:.2g} when all that were asked count" \
        if t.p_value <= t.level else alone


def _answer(t: Test, e: Effect, told: Told, yes: str, no: str, what: str) -> str:
    """The sentences with the numbers. ``yes`` holds the size and its interval. ``no`` only names
    both levels: what is worth knowing then is how large a change the data still allow.

    The p-value and the interval answer different questions. Where one of them says yes and the
    other no, one more sentence tells why."""
    (lo, hi), known = e.ci, np.isfinite(e.ci).all()
    note = f" {told.note}" if told.note else ""
    if t.clear:
        sure = {"jump": "something changes there", "bend": "the trend changes there",
                "pile": "there are more of them"}.get(what, "something changes")
        size = "how many" if what == "pile" else "how much"
        doubt = f" That {sure} is clear, {size} is not." if known and lo <= 0 <= hi else ""
        return f"{yes}{doubt}{note}"
    if not known:
        allowed = "The data are too few to say how large a change could be."
    elif lo <= 0 <= hi:
        allowed = f"The data allow anything from {told.low} to {told.high}{told.beside}"
    else:
        allowed = f"The 95% interval of the {told.of}, {told.interval}, {_despite(t, what)}."
    return f"{no}: no clear {what} ({_luck(t)}). {allowed}{note}"


def _despite(t: Test, what: str) -> str:
    """Why an interval leaves out zero although the answer is no."""
    if t.p_value <= t.level:
        return "belongs to this question alone"
    often = f"comes up in about {t.p_value:.0%} of all draws"
    why = {"policy": f"when other units get the switch at random, a change as large {often}",
           "dose": f"when other units get these steps at random, a change as large {often}",
           "trial": f"when the lot is drawn again, a difference as large {often}",
           "feast": f"when the feast is moved to other days, a change as large {often}"}.get(
        t.design, "a smooth curve describes the data as well")
    if what == "pile":
        why = "chance, or a habit to round, makes piles as clear as this one"
    return (f"takes it for granted that there is {'an effect' if what == 'change' else f'a {what}'}"
            f"; {why}")


def _pace(r: Variable, window: float = np.inf) -> tuple[float, str]:
    """(step, words) in which a reader can picture a trend: per year, per 100 units.

    A trend that was measured within ``window`` is not told for a longer stretch."""
    if r.kind == "time":
        yearly = r.transform == "date" or "year" in r.key.lower()
        return 1.0, "per year" if yearly else f"per {r.key}"
    if r.transform == "log10":
        return 1.0, f"per tenfold increase in {_steps_of(r)}"
    x = r.values[np.isfinite(r.values)]
    spread = float(np.subtract(*np.quantile(x, [0.75, 0.25]))) if x.size else 0.0
    spread = min(spread, window) if window > 0 else spread
    step = 10.0 ** np.floor(np.log10(spread)) if spread > 0 else 1.0
    return step, f"per {_steps(r, step)}"


def _steepness(v: Variable | None, s: float) -> str:
    """How much ``v`` changes per step."""
    if logs_of(v) is not None:
        return _factors(logs_of(v) ** s)[0]
    ends = _ends(v)
    if ends is not None and ends.unit:
        s = round(ends.times * s, 6)
        return f"{_signed(s, '.2g' if 0 < abs(s) < 1 else '.1f')} points"
    return f"{'+' if s >= 0 else ''}{format_number(s)}"


def _slopes(v: Variable | None, a: float, b: float) -> tuple[str, str]:
    """Two slopes, with as many digits as it takes to tell them apart."""
    left, right = _steepness(v, a), _steepness(v, b)
    if left != right:
        return left, right
    base, ends = logs_of(v), _ends(v)
    times, unit = (1.0, "") if ends is None or not ends.unit else (ends.times, " points")
    x, y = (times * a, times * b) if base is None else (100 * (base**a - 1), 100 * (base**b - 1))
    return tuple(f"{'+' if q >= 0 else ''}{text}{unit if base is None else '%'}"
                 for q, text in zip((x, y), apart(x, y), strict=True))


def _slope(v: Variable | None, r: Variable, s: float, window: float = np.inf) -> str:
    """How steep a trend is, in steps that a reader can picture."""
    step, per = _pace(r, window)
    return f"{_steepness(v, s * step)} {per}"


def _turn(left: float, right: float) -> str:
    """What something does from a bend on. A slope is flat next to one that is much steeper."""
    flat, after = FLAT * abs(right - left), "rise" if right > 0 else "fall"
    if abs(right) <= flat:
        return f"stops {'rising' if left > 0 else 'falling'}"
    if abs(left) <= flat:
        return f"starts to {after}"
    if left * right < 0:
        return f"turns from a {'rise' if left > 0 else 'fall'} into a {after}"
    return f"starts to {after} {'faster' if abs(right) > abs(left) else 'more slowly'}"


def _told_bend(v: Variable | None, r: Variable, e: Effect, window: float = np.inf) -> Told:
    """A change of slope in words. The interval says how steep the second slope can be, given
    the first: a reader can compare two slopes, but not the difference of two growth rates."""
    step, per = _pace(r, window)
    left, right = _slopes(v, e.left * step, e.right * step)
    low, high = (_steepness(v, (e.left + s) * step) for s in e.ci)
    then = "afterwards" if r.kind == "time" else "above it"
    return Told(f"{left} {per}", f"{right} {per}", f"{right} instead of {left} {per}", low,
                f"{high} {per} {then}", f"{low} to {high}", of="second slope",
                note=log_note(v).strip())


# ---------------------------------------------------------------------------------------
# checks shared by designs
# ---------------------------------------------------------------------------------------


def _verdict(name: str, value: float | None, passed: bool, yes: str, no: str, na: str) -> Check:
    if value is None or not np.isfinite(value):
        return Check(name, None, na)
    return Check(name, bool(passed), yes if passed else no)


def parallel_before(p: float, yes: str, no: str, other: str = "earlier") -> Check:
    """Did both sides move alike when nothing had happened yet? Where the table is too short to
    tell, nothing is strong: whoever gets a new rule may have been on a way of their own."""
    return replace(_verdict("parallel before", p, p > 0.05, yes, no,
                            f"too few {other} periods to check the trend"), needed=True)


def quiet_before(gaps: np.ndarray, effect: float) -> Check:
    """Was there a gap as large as the effect before? Each one counts from the average of the
    earlier periods, so a single earlier period has none, whatever happened."""
    most = float(np.abs(gaps).max()) if gaps.size > 1 else float("nan")
    return _verdict("quiet before", most, most < abs(effect),
                    "no earlier period shows a gap as large as the effect",
                    "an earlier period already shows a gap as large as the effect",
                    "too few earlier periods")


def _sharp(t: Test, timed: bool) -> Check:
    """Along a measured variable steep curves are common and jumps are rare, so a break that
    only this outcome points to must be told apart from one. Dates of events and cutoffs
    known from elsewhere are evidence of their own."""
    check = _verdict(
        "sharp", t.p_sharp, t.p_sharp <= SHARP,
        f"abrupt: no smooth curve describes it, however steep (p = {t.p_sharp:.2g})",
        f"a steep but smooth curve describes the data almost as well (p = {t.p_sharp:.2g})",
        "too few points to compare with a steep smooth curve",
    )
    return replace(check, decisive=not timed and (t.label is None or t.label in NATURAL))


def in_step(f: Finding, other: str) -> None:
    """``other`` breaks at the same place, and no smooth curve describes that. A steep curve in
    this column would have to be centred there by coincidence: an open question, not a fault."""
    for i, c in enumerate(f.checks):
        if c.name == "sharp" and c.passed is False:
            f.checks[i] = replace(c, passed=None, decisive=False, needed=True, detail=(
                f"{c.detail}, but {other} jumps at the same place, which no curve describes"))
    f.regrade()


def _window(estimates: dict[float, float], stable: bool) -> Check:
    seen = [v for v in estimates.values() if np.isfinite(v)]
    return _verdict(
        "window", estimates.get(1.0, np.nan) if len(seen) > 1 else None, stable,
        "same sign and similar size when half or twice as much data around it is used",
        "the size or sign depends on how much data around it is used",
        "too few points to vary the window",
    )


def _size(ci: tuple[float, float]) -> Check:
    """The search looks at the whole curve; close to the cutoff alone the change can be unclear."""
    return _verdict(
        SIZE, ci[0], ci[0] > 0 or ci[1] < 0,
        "its 95% interval excludes zero", "its 95% interval includes zero",
        "too few points for an interval",
    )


def _possible(table: ColumnTable, f: Finding) -> list[Check]:
    """Shares end at 0% and at 100%, but a straight line or a comparison carried on does not know
    that. A line may end a little beyond; where more than a fifth of the change is there, the
    change is no such change."""
    v, e = table[f.test.target] if f.test.target in table else None, f.effect
    ends = None if v is None else _ends(v)
    if ends is None or f.test.kind == "kink" or "per_step" in f.evidence:  # these are no levels
        return []
    low, high = sorted((ends.times * e.left, ends.times * e.right))
    if not max(-low, high - ends.all) > max(ends.all / 200, ends.times * abs(e.estimate) / 5):
        return []
    never = _told(v, e).note.removeprefix("A share cannot be ").partition(",")[0]
    return [Check(POSSIBLE, False, f"the comparison expects {never}, and no share can be that")]


def other_columns(table: ColumnTable, t: Test, there: list[Test], known) -> Check:
    """How many other columns change at the cutoff of this one?

    A rule touches a few things. Where a third of all columns change, one kind of rows ends
    and another begins: two states with different caps, two surveys glued together.
    ``there`` are all tests at that cutoff, ``known`` columns that changed for certain.
    """
    own = {table[k].source for k in (t.running, t.target)} | {
        table[k].source for k in (t.label or "").split(" and ") if k in table}
    p: dict[str, list[float]] = {}
    for o in there:
        if o.target in table and np.isfinite(o.p_value):
            p.setdefault(table[o.target].source, []).append(o.p_value)
    seen = [s for s in dict.fromkeys([*known, *p]) if s not in own]
    changed = [s for s in seen if s in known or min(p[s]) * len(p[s]) <= 0.05]
    names = ", ".join(changed[:4]) + (" ..." if len(changed) > 4 else "")
    return _verdict(
        "other columns", float(len(seen)) if len(seen) >= 4 else None,
        len(changed) < len(seen) / 3,
        f"{len(seen) - len(changed)} of {len(seen)} other columns do not change there",
        f"{len(changed)} of {len(seen)} other columns change there too ({names}): different kinds "
        f"of {table.rows_are} may meet at that point",
        "fewer than four other columns to look at",
    )


def known_rule(why: str | None, perhaps: str | None = None) -> Check:
    """Does anything say why it happens at this value? A discontinuity needs a rule.

    ``perhaps`` is a yes/no column that starts there for a part of the rows. That may be a
    grant which not everybody takes up, or a brand that is never cheaper."""
    if why is None and perhaps is not None:
        return Check(RULE, None, f"{perhaps}: if that is a rule (from this value on ...), "
                     "name the cutoff with --at", needed=True)
    return Check(RULE, None if why is None else True, why or (
        "nothing in this table says why it should happen at this value: look for a law, a limit "
        "or a rule there"), needed=True)


def after_search(t: Test, known: bool = False) -> Check:
    """Clear enough for one of very many questions? (false-discovery rate)

    A place that is ``known`` for a reason, or that somebody named, needs no more than that. Among
    places that were only found, those that are not clear beyond doubt are mostly luck or faults of
    the table, whatever the rate says: it holds where the noise is as it was assumed. A change that
    ended again has a stricter measure already: how rarely does any month lie so far outside?"""
    if not t.clear:
        return Check(SEARCHED, False, f"no: chance alone does as much too often ({_luck(t)})",
                     needed=True)
    clear = t.q_value <= CLEAR
    return Check(SEARCHED, True if clear else None,
                 f"clear even after correcting for every question asked (q = {t.q_value:.2g})"
                 if clear else
                 f"among breaks this clear about 1 in {1 / t.q_value:.0f} is a false alarm, given "
                 f"how many questions were asked (q = {t.q_value:.2g})", needed=True,
                 decisive=not known and t.design in PLACES and t.kind != SPELL)


def has_to_repeat(checks: list[Check]) -> list[Check]:
    """The checks of a place that only the search found. It was chosen among thousands because it
    stood out, so one half of the data has to confirm what the other one shows. What somebody asked
    about may be there and too small for half of the rows.

    And something has to tie the change to its date. Two groups that part over the years are
    furthest from a smooth course somewhere, and that is no event."""
    loose = any(c.name == NEAREST[0] and c.passed is None for c in checks)

    def needed(c: Check) -> Check:
        if c.name == "sharp" and loose and c.passed is False:
            return replace(c, decisive=True, detail=(
                f"{c.detail}, and the nearest rows do not tell where the levels are: nothing shows "
                "that it happened at one date"))
        return replace(c, decisive=True) if c.name == HALVES else c

    return [needed(c) for c in checks]


def twice_at_one_place(t: Test, two: tuple[str, str, float] | None) -> Check | None:
    """The check :func:`after_search` where two columns that do not scatter together change at the
    place of ``t`` (see :mod:`natex.sweep.agree`)."""
    if two is None:
        return None
    a, b = sorted(two[:2], key=lambda k: k != t.target)
    return Check(SEARCHED, True, (
        f"alone it may be luck (q = {t.q_value:.2g}), but {a} and {b} both change at this point, "
        f"also when what scatters in both of them is taken out (p = {two[2]:.2g})"), needed=True)


def kept_alike(notes: list[str], p: list[float], dated: bool, ends: bool = False,
               counted: bool = False) -> Check:
    """Do notes, links and sources change at the same place? An event in the world leaves them
    alone, but not a person who begins to fill in the table in another way.

    ``p``: one p-value per variable in ``notes``. Of a number of rows (``counted``) nothing is left
    then: that is what such a person changes first. ``ends``: the change was over after a while."""
    seen = [(q, k) for q, k in zip(p, notes) if np.isfinite(q)]
    changed = [k for q, k in sorted(seen) if q * len(seen) <= 0.05]
    some = ", ".join(changed[:3]) + (" ..." if len(changed) > 3 else "")
    where = "at that time" if ends else "from then on" if dated else "from there on"
    return replace(_verdict(
        KEPT, float(len(seen)) if seen else None, not changed,
        f"notes, links and sources do not change there ({len(seen)} looked at: "
        f"{', '.join(k for _, k in seen[:4])}{' ...' if len(seen) > 4 else ''})",
        f"what the table says about its own rows changes there too ({some}): it was probably "
        f"filled in differently {where}",
        "too few rows with notes, links or sources to see whether the table was kept alike",
    ), decisive=counted)


FILLED_IN = Check(FILLED, None, "that a cell is filled in can say something about the world, or "
                  "only about the people who kept the table: look up how they did it", needed=True)


def looked_up(group: str) -> Check:
    """``group`` holds the rows of which nobody knows what they are."""
    return Check(FILLED, None, f"{group} says that nobody knows: there are fewer such rows as soon "
                 "as somebody looks them up, so this may be the work on the table and not the "
                 "world",
                 needed=True)


CURVED = ("nothing in this table says why the trend should change at this value, and most curves "
          "bend somewhere: look for a law, a limit or a rule there")


def refuted(f: Finding) -> bool:
    """Did a check that decides on its own speak against it? What is missing in another table is no
    such case: the page says where."""
    return any(c.decisive and c.passed is False and c.name != SISTERS for c in f.checks)


def _by_definition(v: Variable, x: np.ndarray, c: float, h: float) -> list[Check]:
    """The warning that an outcome with a few values follows from the running variable itself:
    a household of a 65-year-old cannot have fewer than one member of 65 or older."""
    y = v.values
    near = np.isfinite(x) & np.isfinite(y) & (np.abs(x - c) < h)
    below, above = y[near & (x < c)], y[near & (x >= c)]
    if min(below.size, above.size) < 30 or np.unique(y[near]).size > 15:
        return []
    for here, there, side, other in ((above, below, "above", "below"),
                                     (below, above, "below", "above")):
        for limit, beyond, words in (
                (here.min(), there < here.min(), "less"), (here.max(), there > here.max(), "more")):
            if beyond.mean() >= 0.25:
                never = f"has {words} than {format_number(float(limit))}" if v.kind != "binary" \
                    else ("is without " if words == "less" else "has ") + v.key
                return [Check("not by definition", False,
                              f"no row just {side} that point {never}, but "
                              f"{100 * beyond.mean():.0f}% just {other} do: {v.key} may be the "
                              "rule itself or follow from it by definition")]
    return []


def _placebo(p: float, k: int, what: str, larger: int | None = None, why: str = "") -> Check:
    """Is the change larger than at the ``k`` other places? ``larger`` counts those where it is not:
    where p is the rank among them, it says so itself. ``why`` adds to p what it cannot tell.
    One of four groups has the largest change of them all whatever happens: that is no failure, but
    as long as there are fewer than nine others, the finding is not "strong"."""
    if larger is None and np.isfinite(p):
        larger = round(p * (k + 1)) - 1
    share = f"{k - larger}" if larger else "all"
    most = 0.05 if what == "groups" else 0.10
    if what == "groups" and larger == 0 and p > 0.10:
        return Check(f"placebo {what}", None, f"larger than at all of {k} other groups, but one of "
                     f"{k + 1} has the largest change whatever happens (p = "
                     f"{p:.2g}{why})", needed=True)
    return _verdict(
        f"placebo {what}", p, p <= max(most, 1.001 / (k + 1)),
        f"larger than at {share} of {k} other {what} (p = {p:.2g}{why})",
        f"{larger} of {k} other {what} show a change at least as large (p = {p:.2g}{why})",
        f"too few other {what} to compare with",
    )


def most_elsewhere(fit: LocalFit | Effect, rule: bool = False) -> float:
    """How much the trend may change at other points, as a share of this bend.

    Where a ``rule`` bends nobody chose the place because an outcome has its top there.
    """
    flatter = min(abs(fit.left), abs(fit.right))
    turns = fit.left * fit.right < 0 and flatter > FLAT * abs(fit.estimate)  # neither side is flat
    return TURNING if turns and not rule else ELSEWHERE


def _bends_most(fake: Placebo, what: str, most: float) -> Check:
    """Does the trend change here far more than anywhere else? Otherwise it is a curve."""
    k, share = fake.effects.size, fake.share
    much = f"{share:.0%} of this" if share < 1 else "more than this"
    where = "around the turn of a smooth curve" if most == TURNING else "along smooth curves"
    return replace(_verdict(
        f"placebo {what}", share, share <= most,
        f"at 95% of {k} other {what} the trend changes by less than {share:.0%} of this",
        f"among {k} other {what} are some where the trend changes by {much}, as it does {where}",
        f"too few other {what} on both sides to see whether the trend changes as much there",
    ), decisive=True)


def _abrupt(t: Test, fit: LocalFit, fake: Placebo, timed: bool, rule: bool = False) -> list[Check]:
    """Is this an event at that point, or how the curve runs anyway?"""
    what = "dates" if timed else "cutoffs"
    if t.kind == "kink":
        return [_bends_most(fake, what, most_elsewhere(fit, rule))]
    k = fake.effects.size
    return [_sharp(t, timed), _placebo(fake.p_value, k, what)]


def _held_out(held: HeldOut) -> Check:
    share, k = held.confirmed, held.n_halves
    hits = int(round(share * k)) if np.isfinite(share) else 0
    return _verdict(
        HALVES, share, share >= 0.5,  # chance alone confirms one in twenty
        f"found in one half of the data, confirmed in the other half {hits} of {k} times",
        f"found in one half of the data, but confirmed in the other half only {hits} of {k} times",
        "too few independent observations to split the data" if not held.drawn else
        "half of the data is too little to find it again" if 2 * held.short >= held.drawn else
        "the halves were not asked: it lies too near an end for them, or lasts longer than they "
        "look for",
    )


def _by_chance(result: LeaveOut, size: LocalFit | GroupEffect) -> bool:
    """Is so much of the estimate ``size`` gone because so many rows are? Without a part p of the
    rows it moves by about its error times the root of p / (1 - p), whoever was in that part."""
    p = result.share
    return A_QUARTER < p < 1 and (
        abs(size.estimate - result.smallest) < 2 * size.se * np.sqrt(p / (1 - p)))


def _one_group(result: LeaveOut, size: LocalFit | GroupEffect | None = None) -> Check:
    """Chance halves an effect without half of the rows, but hardly ever without a quarter of them:
    then only that group changed, and the story is about the others or about everybody by mistake.
    ``size`` is the estimate with all rows, and its error."""
    who = "" if result.worst is None else f"{result.worst[0]} = {result.worst[1]}"
    if result.n_checked and np.isnan(result.smallest):
        return Check(ONE_GROUP, False, f"nothing is left to compare with without {who}")
    if size is not None and not result.stable and _by_chance(result, size):
        return Check(ONE_GROUP, None, f"mostly gone without {who}, but that is {result.share:.0%} "
                     "of the rows: chance can do as much")
    return replace(_verdict(
        ONE_GROUP, result.smallest if result.n_checked else None, result.stable,
        f"remains without any one of {result.n_checked} groups",
        f"mostly gone without {who}",
        "only one group to compare with" if who else "no categories to leave out",
    ), decisive=result.share <= A_QUARTER)


def _one_day(table: ColumnTable, t: Test, near: np.ndarray, size: LocalFit | GroupEffect,
             effect: Callable[[np.ndarray], float], mine: np.ndarray | None = None) -> list[Check]:
    """Does a jump hang on one day on which several rows came at once, such as the three models of
    one paper? What lasts is still there without that day. Asked where every row is something that
    happened. ``near`` are the rows around the jump, of both sides if those of ``mine`` are
    compared with the others, and ``effect(keep)`` measures it with some of them."""
    day, rows = days_of(table[t.running], few=True), table.rows_are
    if t.kind != "jump" or day is None or table.panel or table.series or table.cells:
        return []
    days, index, n = np.unique(day[near], return_inverse=True, return_counts=True)
    seen, of = np.unique(day[np.isfinite(day)], return_counts=True)
    of = of[np.searchsorted(seen, days)]  # as many rows as everybody finds in the table
    large = np.argsort(-n, kind="stable")
    large, most = large[of[large] >= SEVERAL], int(np.clip(QUICK / near.size, 8, 200))
    asked = f"day with {SEVERAL} {rows} or more" if large.size <= most else (
        f"of the {most} days with the most {rows}")
    large = large[:most]
    whole = effect(np.ones(day.size, dtype=bool))
    if not large.size or not np.isfinite(whole):
        return []
    after, sides = table[t.running].values[near] >= t.cutoff, [np.ones(index.size, dtype=bool)]
    sides = sides if mine is None else [mine[near], ~mine[near]]

    def part(some: list[np.ndarray]) -> np.ndarray:
        """The largest part of ``some`` rows that each of the days has."""
        return np.max([np.bincount(index, m, n.size) / max(m.sum(), 1) for m in some], axis=0)

    share, beside = part(sides), part([m & q for m in sides for q in (after, ~after)])
    left = np.array([_over(effect(day != days[k]), whole) for k in large])
    found = []
    for i in np.argsort(left, kind="stable"):  # those without which nothing is known come last
        k, one = large[i], ": this may be one event that fills many rows"
        without = f"without the {of[k]} {rows} of {np.datetime64(int(days[k]), 'D')}"
        if np.isnan(left[i]):
            hangs = beside[k] > 0.5
            found.append(Check(ONE_DAY, False if hangs else None, "nothing is left to measure it "
                               f"by {without}{one if hangs else ''}", needed=True))
        elif left[i] <= 0.5:
            by_chance = _by_chance(LeaveOut(left[i] * whole, None, False, n.size, share[k]), size)
            found.append(Check(ONE_DAY, None, (
                f"mostly gone {without}, but that is {share[k]:.0%} of the {rows} "
                f"{'nearby' if mine is None else 'on one side of the comparison'}: chance can do "
                "as much"), needed=True) if by_chance else Check(
                    ONE_DAY, False, f"mostly gone {without}{one}", decisive=True))
    return [min(found, key=lambda c: (c.passed is None, not c.decisive))] if found else [
        Check(ONE_DAY, True, f"remains without any one {asked}", decisive=True)]


def _against(table: ColumnTable, g: Variable) -> np.ndarray | None:
    """The groups that a group is compared with, as labels of the rows. The group itself counts as
    one, however many it joins."""
    if g.source not in table.categories and (
            table.panel is None or g.source != table.panel.unit):
        return None
    labels = table.labels(g.source).copy()
    labels[np.isnan(g.values)] = None
    labels[g.values == 1] = ITSELF
    return labels


def _stay_calm(w: Sides, many: Restless, whose: str, kind: str, rows: str, size: str,
               found: bool) -> Check:
    """Did the others stay calm? The headline says about them what this check finds.

    ``found``: nobody named the date. Where the others clearly move then as well, and not just a
    little, something hit everybody, and a group that feels more of it is no experiment."""
    name, others, story = CALM, f"all other {rows}", w.story
    change, size = ("change", f" ({size})") if kind == "jump" else ("change course", "")
    if many.many:
        down = many.jump - many.up
        ways = "some up and some down: probably something is counted in another way since then" \
            if min(many.up, down) >= many.jump / 5 else "so it is not about one group alone"
        return Check(name, False, f"{many.jump} of {many.of} other groups jump at that moment as "
                     f"well, {ways}", decisive=True)
    if story == "neither":
        return Check(name, False, f"neither {whose} nor {others} {change} abruptly at that moment "
                     "when one looks at them alone: the distance between them may have grown "
                     "slowly",
                     decisive=True)
    if found and story == "more" and abs(w.others.estimate) >= EVERYBODY * abs(w.gap):
        return Check(name, False, f"{others} {change} as well at that moment, but less{size}: "
                     f"something happened to everybody, and {whose} may just feel more of it")
    return _verdict(name, w.others.p_value, story not in ("both", "others", "against"), {
        "group": f"{others} hardly {change} at that moment",
        "more": f"{others} {change} as well at that moment, but less{size}",
    }.get(story, f"{others} {change} less at that moment, or not at all"), {
        "others": f"it is {others} that {change} at that moment{size}, and not {whose}",
        "against": f"{others} {change} in the other direction at that moment{size}: what one side "
                   "loses, the other may have got",
    }.get(story, f"{others} {change} at the same moment{size}: something happened to everybody"),
        f"too few periods to see what {others} do")


def _in_percent(v: Variable, effect: float, in_logs: Callable[[np.ndarray], float]) -> list[Check]:
    """Of two sides with different levels the one may gain more, and the other more in percent.
    Then nobody can say which of them rose: that is said where it happens."""
    y = v.values[np.isfinite(v.values)]
    if v.kind != "numeric" or logs_of(v) is not None or not y.size or y.min() <= 0:
        return []
    ratio = in_logs(np.log10(v.values))
    if not np.isfinite(ratio) or ratio * effect >= 0:
        return []
    return [Check("in percent, too", False, "in percent it is the other way round: which side "
                  "changes more depends on how one counts", decisive=True)]


def _other_label(table: ColumnTable, g: Variable, x: np.ndarray, amount: np.ndarray,
                 edges: np.ndarray, t: Test, what: str) -> tuple[list[Check], str]:
    """Did rows only change their label? That is said where it seems so, in a sentence too."""
    found = moved(table, g, x, amount, edges, t.cutoff, t.gap[0])
    if found is None:
        return [], ""
    detail, sentence = in_words(found, called(g), g.source, what)
    return [Check("not another label", False, detail, decisive=True)], sentence


def _others(name: str, ratios: dict[str, float], what: str) -> tuple[Check, str | None]:
    """Does the effect survive comparing rows that are alike in something else? And if it does
    not: which column explains it best?"""
    seen = {k: v for k, v in ratios.items() if np.isfinite(v)}
    if not seen:
        return Check(name, None, f"no {what} to hold fixed"), None
    worst = min(seen, key=seen.get)
    if seen[worst] > 0.4:
        return Check(name, True, f"remains when {what} are held fixed ({len(seen)} tried)"), None
    return Check(name, False, f"mostly gone when {worst} is held fixed"), worst


def grade_of(checks: list[Check], comparison: bool) -> str:
    failed = sum(c.passed is False for c in checks)
    # most breaks lie where they were found: to have looked there makes no finding better
    ran = sum(c.passed is not None for c in checks if c.name not in NEAREST)
    if any(c.passed is False and (c.decisive or c.name in EXPLAINED) or not c.passed and (
            c.name == FILLED or c.name == SEARCHED and c.decisive) for c in checks):
        return "weak"
    repeated = any(c.passed for c in checks if c.name.startswith(("placebo", "held-out")))
    unexplained = any(c.name == RULE and not c.passed for c in checks)
    if unexplained and not repeated:
        return "weak"
    if failed == 0 and ran >= 4 and comparison and repeated and all(
            c.passed for c in checks if c.needed):
        return "strong"
    lucky = any(c.name == SEARCHED and not c.passed for c in checks)
    # where nothing says why it should happen, a fault is the likelier explanation
    allowed = 0 if unexplained else 1
    return "moderate" if failed <= allowed and failed + lucky <= 1 and ran >= 2 else "weak"


# ---------------------------------------------------------------------------------------
# one function per design
# ---------------------------------------------------------------------------------------


def examine(
    table: ColumnTable, test: Test, rng: np.random.Generator, *, rule: bool = False,
    treatment: Sequence[str] = (),
) -> Finding:
    """Measure, check, grade and describe one test result.

    ``rule`` says that a policy is known to bend at the cutoff, so that nobody had to look at
    the outcome to find that place. Another outcome that bends there is no such reason, and
    neither is a column that switches there: "over 50" may be a mere name for the upper half.
    ``treatment``: the columns that change there by a rule, or that the name of the cutoff says are
    the reason. They are neither held fixed nor left out: among people with the same benefit
    nothing is left of what the benefit does.
    """
    def again(t: Test, window: float | None = None) -> Finding:
        part = part_of(table, t)
        if test.design == "did" and t.adoption is not None and (
                (t.cutoff, t.outside) != (test.cutoff, test.outside)):
            from natex.sweep.since import since_then

            t = replace(t, adoption=since_then(part, t, rng))  # what the units show there
        return _by_design(part, t, rng, rule, treatment, window)

    found = again(test)
    if test.clear and test.kind == "jump":
        from natex.sweep.nearest import settled  # it needs the words of this module

        found = settled(table, found, again)
        test = found.test
    if test.clear and test.design in ("its", "did"):
        _same_number(table, found, rng.spawn(1)[0])
    for check in _possible(table, found) if test.clear else ():
        found.add(check)
    from natex.sweep.beside import in_between, in_counts, in_few_rows, in_the_table, or_smooth
    from natex.sweep.lasts import gone_again

    gone = gone_again(table, found) if test.clear else ""
    if test.clear:
        in_between(table, found)
        in_the_table(table, found)
    in_counts(table, found)
    in_few_rows(table, found)
    if test.clear:
        or_smooth(found)
    found.effect = _on_a_scale(table, found)
    found.sentence += _left_aside(table, found, rule)
    if gone:
        found.headline += f", mostly gone again by {gone}"
        found.sentence += f" By {gone} most of this was gone again."
    part, used = part_of(table, test), found.evidence.get("values")
    if test.target in part:  # rows of one launch are one event
        found.sentence += as_counted(part[test.target] if used is None else used, table.rows_are)
    if not test.clear:  # the checks ask what else could explain a change: there is none
        found.grade = "weak"
        found.assumption = found.assumption.replace(CAUSAL, NO_CAUSE)
        found.checks = [replace(c, passed=None, detail=f"{c.detail}, if there is a change at all")
                        if c.name == SIZE and c.passed else c for c in found.checks]
    return found


def _left_aside(table: ColumnTable, f: Finding, rule: bool) -> str:
    """Which rows say nothing about a change, because something else happened to this series."""
    from natex.sweep.beside import at_once, why_left_out

    t = f.test
    r, rows, said, reasons = table[t.running], table.rows_are, "", {}
    # of two stretches that are known in advance nobody has to look at the other one
    known = t.kind == SPELL and (rule or bool(np.isfinite(t.named)))
    for q in why_left_out(table, f, reasons, known):
        at_once(f, q, during(r, *q, t.counts == "periods"))
    for why, some in reasons.items():
        what = "The values" if t.target in table else capitalized(rows)
        when = " and ".join(during(r, *q, t.counts == "periods") for q in some)
        said += f" {what} {when} are left out: {why}."
    if t.between is None:
        return said
    timed = r.kind == "time" and not tells_age(r.key)
    show = r.place if timed and t.design != "arrivals" else r.show
    first, last = ("" if np.isinf(x) else show(x) if timed else f"{r.key} = {show(x)}"
                   for x in t.between)
    if first and last:
        return (f" Only the {rows} from {first} to {last} count here: the same series breaks "
                f"before and after that as well.{said}")
    where = f"{'after' if timed else 'above'} {last}" if last else (
        f"{'before' if timed else 'below'} {first}")
    return f" The {rows} {where} are left aside: the same series breaks there as well.{said}"


def _on_a_scale(table: ColumnTable, f: Finding) -> Effect:
    """What the numbers of an effect are measured in, and the same change as a reader knows it."""
    t, e, r = f.test, f.effect, table[f.test.running]
    counted = f"{table.rows_are} per {step_name(float(np.diff(f.evidence['edges'][:2])[0]), r)}" \
        if "edges" in f.evidence else table.rows_are
    v = table[t.target] if t.target in table else None
    ends, base = _ends(v), logs_of(v)
    if t.kind == "pile":
        scale = counted
    elif v is None:
        scale = f"2 * sqrt({counted} + 3/8)"
    elif base is not None:
        scale = f"log10 of {v.key}" if v.base is None else _holds_logs(v)
    elif ends is None:
        scale = "as in the table"
    else:
        scale = f"share of the {table.rows_are}, from 0 to 1" if v.kind == "binary" else (
            f"as in the table, from 0 to {v.top:.0f}")
    scale += f", {f.evidence['per']}" if "per" in f.evidence else ""
    if "per_step" in f.evidence:  # how much more of an amount the effect goes with
        scale = f"{scale}, for {f.evidence['per_step'].words}"
        if t.kind == "jump":
            return replace(e, scale=scale)
    if t.kind == "kink":  # a slope has no level that could be turned back
        return replace(e, scale=f"{scale}; slopes per {'year' if r.transform == 'date' else r.key}"
                       if r.kind == "time" else f"{scale}; slopes per unit of {r.key}")
    left, right = (e.left, e.right) if t.kind == "pile" else (
        _plain(v, e.left), _plain(v, e.right))

    def percent(d: float) -> float:
        if t.kind != "pile" and (v is None or base is not None):
            return 100 * (_times(v, e, d) - 1)
        amount = t.kind == "pile" or ends is None and np.nanmin(v.values) >= 0
        return 100 * d / left if amount and left > 0 else float("nan")

    return replace(e, scale=scale, levels=(left, right), percent=percent(e.estimate),
                   percent_ci=(percent(e.ci[0]), percent(e.ci[1])))


def by_a_curve(t: Test) -> bool:
    """Is the size in the sentence that of a curve with a bend (see ``measure``)? All others are
    those of two straight lines, or of averages."""
    return t.kind == "kink" and t.design in ("rd", "its", "within")


def as_told(f: Finding, elsewhere: bool = False):
    """(function, per) for pictures that compare one estimate with others. The function puts an
    estimate into the units of the sentence, ``per`` says for which step a slope is told. A
    number of rows becomes the logarithm of a ratio, as in a column on a logarithmic scale.
    ``elsewhere``: for the estimates at other points, which may have been measured in other steps.
    """
    if f.test.kind == "kink":
        step, per = f.evidence.get("pace", (1.0, ""))
        step, per = f.evidence.get("pace_elsewhere", (step, per)) if elsewhere else (step, per)
        return (lambda d: step * np.asarray(d, dtype=float)), per
    if "counts" in f.evidence:
        return (lambda d: np.log10([_times(None, f.effect, q) for q in np.ravel(d)])), ""
    return (lambda d: np.asarray(d, dtype=float)), ""


def measured_again(f: Finding, v: Variable | None) -> str:
    """Why an effect lies elsewhere among those at other points than the sentence says: there is
    less room around these, and a bend is measured there with two straight lines."""
    own, told = f.evidence.get("placebo_own", float("nan")), f.effect.estimate
    if not np.isfinite(own):
        return ""
    if f.test.kind == "kink":
        (here, step), (there, per) = as_told(f, elsewhere=True), as_told(f)
        own, told = _steepness(v, float(here(own))), f"{_steepness(v, float(there(told)))} {per}"
        own += f" {step}" if step != per or f"{own} {per}" == told else ""
    else:
        v = None if "counts" in f.evidence else v  # numbers of rows are no column of the table
        share, told = _ends(v), _told(v, f.effect).size.removeprefix("at most ")
        digits = len(told.split(" ")[0].partition(".")[2])  # as many as in the sentence
        own = (
            _amount(v, f.effect, own) if share is None else share.differ(share.times * own, digits)
        )
        own = own if told else ""  # nobody can say how large it is
    how = "with two straight lines close by" if by_a_curve(f.test) else "closer to the point"
    return "" if own == told else (
        f"All are measured {how}. This one is then {own} and not {told}.")


def _by_design(table: ColumnTable, test: Test, rng: np.random.Generator, rule: bool,
               treatment: Sequence[str], window: float | None = None) -> Finding:
    """``window``: how far the lines on both sides reach, if not as far as they are straight."""
    r = table[test.running]
    if test.design == "did" and test.reason is not None:
        raise TooLittle(test.reason)  # the search has found a group that nobody can compare
    if test.design == "did" and (
            why := nobody_else(table, test.running, test.group, test.target)):
        return _by_itself(table, test, r, rng, why)
    if test.kind == SPELL:
        from natex.sweep.spell_findings import tell  # it is written with the words of this module

        return tell(table, test, r, rng)
    if test.design == "policy":
        return _policy(table, test, r, rng)
    if test.design == "dose":
        from natex.sweep.amounts import about_an_amount  # it needs the words of this module

        return about_an_amount(table, test, r, rng)
    if test.design == "did":
        if test.adoption is not None or test.kind == "jump" and few_periods(table, test):
            from natex.sweep.since_findings import tell_since  # it needs the words of this module

            return tell_since(table, test, r, rng)
        return _did(table, test, r, rng)
    if test.design == "exposure":
        from natex.sweep.exposed import examine_exposure  # needs the words and checks of this file

        return examine_exposure(table, test, r, rng)
    if test.design == "waves":
        return _waves(table, test)
    if test.design == "trial":
        return _trial(table, test, rng)
    if test.design == "feast":
        return _feast(table, test, r, rng)
    if test.design == "within":
        return _within(table, test, rng, rule, treatment, window)
    if test.kind == "pile":
        return _piled(table, test, r, rng)
    if test.design in ("density", "arrivals"):
        return _count(table, test, r, window)
    return _along(table, test, r, rng, rule, treatment, window)


def _along(
    table: ColumnTable, t: Test, r: Variable, rng: np.random.Generator, rule: bool,
    treatment: Sequence[str] = (), window: float | None = None,
) -> Finding:
    """Discontinuity or kink along a measured variable or along time."""
    v = table.along(r.key, t.target, break_at=(t.cutoff, t.kind))
    timed = r.kind == "time" and not tells_age(r.key)  # those born before and after are people
    alone = timed or r.key == table.series  # one row per step: nothing else to compare with
    x, y, c = r.values, v.values, t.cutoff
    ok = np.isfinite(x) & np.isfinite(y)
    unit = None if alone else table.dependent(r.key, v.key)
    serial, periods = table.serial(r.key), table.periods(r.key)
    if serial:
        b = bin_series(x[ok], split=borders(t, c), periods=periods)
        series = dict(weight=b.count, rho=t.rho)
        sx, sy = b.center, b.mean(y[ok])
    else:
        series, sx, sy = {}, x, y
    fit = measure(x, y, c, t.kind, rng, serial=serial, unit=unit, rho=t.rho, bandwidth=window,
                  periods=periods)
    h = fit.bandwidth
    width = width_check(sx, sy, c, t.kind, h, **series)
    fake, pace = placebo_cutoffs(sx, sy, c, t.kind, h, **series), _pace(r, h)
    if t.kind == "kink" and r.transform == "log10":  # 60% of a wage is a curve on a log scale
        units, cut = 10.0**sx, 10.0**c
        wide = local_fit(units, sy, cut, "kink", **series).bandwidth
        fake = min(fake, plain := placebo_cutoffs(units, sy, cut, "kink", wide, **series),
                   key=lambda p: p.share if np.isfinite(p.share) else np.inf)
        if fake is plain:
            pace = _pace(replace(r, values=10.0**r.values, transform="identity"), wide)
    held = held_out_check(x, y, t.kind, rng, serial=serial, unit=unit, at=c, periods=periods)
    own = {r.source, v.source, *(table[k].source for k in treatment if k in table)}
    others = {k: a for k, a in table.categories.items() if k not in own}
    near = ok & (np.abs(x - c) < h)
    checks = [  # a policy that starts at a date is often the answer to a peak
        *_abrupt(t, fit, fake, timed, rule and not timed),
        _window(width.estimates, width.stable),
        _held_out(held),
    ]
    if not alone:
        checks.append(_sorting(table, t, r, rng))
    each = []
    if isinstance(r, Made) and r.own:  # groups with cutoffs of their own
        from natex.sweep.edges import by_group, in_most_groups

        each = by_group(r, v, fit, t.kind)
        checks.append(in_most_groups(r, each, fit.estimate))
        others.setdefault(r.by, r.groups())
    checks.append(_one_group(drop_groups(lambda keep: local_effect(
        x[keep], table.among(r, v, keep), c, t.kind, h), near, others), fit))
    checks += _one_day(table, t, near, fit, lambda keep: local_effect(
        x[keep], y[keep], c, t.kind, h)) if timed else []
    raw, kept = with_control(x, y, c, t.kind, h, np.where(ok, rng.random(ok.size), np.nan)), {}
    if timed:
        kept = {k: _over(with_categories(x, y, c, t.kind, h, a), raw) for k, a in others.items()
                if np.unique([str(q) for q in a[near]]).size > 1}
        checks.append(_others(MIX, kept, "categories")[0])
    elif not alone:  # in a series every other column is an outcome of its own
        axes = [a for a in table.of_kind("time", "numeric") if a.source not in own
                and near.any() and np.isfinite(a.values[near]).mean() > 0.7]
        kept = {}
        for a in axes[:8]:
            both = ok & np.isfinite(a.values)
            base = with_control(x[both], y[both], c, t.kind, h, rng.random(int(both.sum())))
            kept[a.key] = _over(with_control(x, y, c, t.kind, h, a.values), base)
        for a in table.of_kind("binary"):  # surveys of two years: the year is a yes/no column
            if a.source not in own and name_words(a.source) & {"year", "yr", "wave", "month"}:
                kept[a.key] = _over(with_categories(x, y, c, t.kind, h, a.values), raw)
        once = ""
        for a in dates_of(axes):  # the calendar takes a step as well where x passes c
            seen = near & np.isfinite(a.values)
            day, alike = turning_day(a.values[seen], x[seen] >= c)
            if alike:
                once = once or (f"{r.key} passes {cut_words(r, t)} only once, in {a.show(day)}: "
                                "this is a date in other words")
            step = with_categories(np.where(seen, x, np.nan), y, c, t.kind, h, a.values >= day)
            kept[a.key] = np.fmin(kept.get(a.key, np.nan), _over(step, raw))
        check, worst = _others("other variables", kept, "other variables")
        # nothing that happens at a cutoff changes the date. And two series that both drift are
        # related at any value: only what remains when the calendar is held fixed is more
        dated = bool(once) or worst is not None and table[worst].kind in ("time", "binary")
        check = replace(check, passed=False, detail=once) if once else check
        checks.append(replace(check, decisive=dated or table.series is not None))
    checks.append(replace(_size(fit.ci), decisive=t.kind == "kink"))
    if t.kind == "jump" and not alone:
        checks += _by_definition(v, x, c, h)
    e = Effect(fit.estimate, fit.se, fit.ci, fit.left, fit.right, fit.robust_ci, h)
    where, rows, the = _where(r, t), table.rows_are, _the(v, table.rows_are)
    first, second = ("before", "after") if timed else ("below", "above that point")
    if t.kind == "jump":
        told, average = _told(v, e), capitalized(_average(v, rows))
        headline = _title(t, f"A {_jump(e, told)} in {the} {where}", f"jump in {the} {where}")
        sentence = _answer(
            t, e, told, f"{average} goes from {told.left} just {first} to {told.right} just "
            f"{second}{told.both}.",
            f"{average} is {told.left} just {first} and {told.right} just {second}", "jump")
    else:
        told = _told_bend(v, r, e, h)
        headline = _title(t, f"The trend in {the} bends {_bend(e)} {where}",
                          f"bend in the trend of {the} {where}")
        sentence = _answer(
            t, e, told, f"The slope of {the} changes from {told.left} to {told.right} (95% "
            f"interval {told.interval}).",
            f"The slope of {the} is {told.left} {first} and {told.right} {second}", "bend")
    sentence += _starts_later(r, t)
    if not alone and t.clear:
        sentence += _for_whom(table, t, r, v, h, rng)
    sentence += season_words(v.season)
    assumption = (
        f"{CAUSAL} nothing else changed at that moment; there is no comparison group."
        if timed else
        f"{CAUSAL} {rows} just below and just above that point would otherwise be alike."
    )
    # the periods of one series are neighbours in time, not two groups that can be compared
    alike = not timed and table.series in (None, r.key)
    return Finding(t, e, checks, grade_of(checks, comparison=alike), headline,
                   " ".join(sentence.split()), assumption, comparison=alike,
                   evidence={"placebo": fake.effects, "placebo_own": fake.own,
                             "pace": _pace(r, h), "pace_elsewhere": pace,
                             "widths": width.estimates | {1.0: e.estimate},
                             "held_out": held.cutoffs, "held_out_effect": held.effect,
                             "lines": dict(left=fit.lines[0], right=fit.lines[1]), "values": v,
                             "season": v.season, "groups": each, "mix": kept})


def _by_itself(table: ColumnTable, t: Test, r: Variable, rng: np.random.Generator, why: str
               ) -> Finding:
    """A group that cannot be compared with anybody: its own course is all there is, and a
    headline must not say what the others do."""
    f = _by_design(table.within(t.group), replace(t, design="its", group=None), rng, False, ())
    g, where = table[t.group], _where(r, t)
    f.test, f.evidence["alone"] = t, True
    f.headline = f"{f.headline.removesuffix(f' {where}')} for {who(g)} {where}"
    f.sentence = (f"For {called(g)}, {f.sentence[0].lower()}{f.sentence[1:]} There is nobody to "
                  f"compare with: {why}.")
    return f


def _size_words(v: Variable, r: Variable, fit: LocalFit) -> str:
    """What happens at a cutoff among some of the rows, as part of a sentence."""
    if fit.kind == "kink":
        return f"the slope changes by {_slope(v, r, fit.estimate, fit.bandwidth)}"
    size, interval = _change(v, Effect(fit.estimate, fit.se, fit.ci, fit.left, fit.right))
    return f"it is {size} beyond that point (95% interval {interval})"


def left_alone_words(table: ColumnTable, t: Test, rows: np.ndarray, others: Sequence[Test],
                     rng: np.random.Generator) -> str:
    """Other breaks change both columns of this one as well, and a part of its size among all rows
    may be their image. How large is it among the ``rows`` that they left alone?"""
    r, v = table[t.running], table[t.target]
    use = rows if t.group is None else rows & (table[t.group].values == 1)
    fit = measure(np.where(use, r.values, np.nan), v.values, t.cutoff, t.kind, rng,
                  unit=table.dependent(r.key, v.key))
    if not np.isfinite(fit.estimate):
        return ""
    when = list(dict.fromkeys(
        f"where {called(table[o.group])} begins" if o.design == "policy" else
        _where(table[o.running], o) + (f" for {called(table[o.group])}" if o.group else "")
        for o in others))
    n = int((use & np.isfinite(r.values) & np.isfinite(v.values)).sum())
    return (f" Both columns also change {' and '.join(when)}, and a part of this may come from "
            f"that. Among the {n:,} {table.rows_are} that it did not reach, "
            f"{_size_words(v, r, fit)}.")


def only_there(table: ColumnTable, t: Test, rng: np.random.Generator) -> tuple[Check, LocalFit]:
    """Is a break in one group its own? At the same cutoff all other rows must not move the same
    way, or less than half as much, and the two must differ clearly. Nearly all rows are no group,
    though: where the few others clearly move the same way too, it is true of all. Also what the
    others do."""
    r, v, inside = table[t.running], table[t.target], table[t.group].values
    unit, rows = table.dependent(r.key, v.key), table.rows_are
    own, rest = (measure(r.values, np.where(inside == side, v.values, np.nan), t.cutoff, t.kind,
                         rng, unit=unit) for side in (1, 0))
    way = np.sign(own.estimate)
    apart = way * (own.estimate - rest.estimate)
    clear = apart > np.hypot(np.ptp(own.ci) / 2, np.ptp(rest.ci) / 2)
    everybody = (inside == 1).sum() >= NEARLY_ALL * np.isfinite(inside).sum() and (
        way * np.array(rest.ci) > 0).all()
    told = _size_words(v, r, rest)
    return _verdict(
        "only there", apart,
        clear and not everybody and way * rest.estimate < abs(own.estimate) / 2,
        f"among the other {rows} {told}",
        f"among the other {rows} {told}: this may be true of all {rows}",
        f"too few other {rows} on both sides of that point"), rest


def _others_break(table: ColumnTable, t: Test, rng: np.random.Generator) -> bool:
    """Do the rows outside the group of ``t`` break at its cutoff, more than a curve would?"""
    from natex.sweep.runner import _ask_at

    rest = table.blank(t.target, table[t.group].values == 1)
    return bool(_ask_at(rest, t, rng.spawn(1)[0], design="rd", group=None).p_value <= 0.01)


def _within(table: ColumnTable, t: Test, rng: np.random.Generator, rule: bool,
            treatment: Sequence[str] = (), window: float | None = None) -> Finding:
    """A break among the rows of one group. They are a table of their own for every check, and
    the other rows tell whether it is there only."""
    part = table.within(t.group)
    f = _along(part, replace(t, design="rd"), part[t.running], rng, rule, treatment, window)
    f.test = t
    check, rest = only_there(table, t, rng)
    f.add(check)
    from natex.sweep.edges import both_sharp, confirmed, limit_words, nothing_like_it, whom

    g = table[t.group]
    where, share = "", _over(rest.estimate, f.effect.estimate)
    if check.passed and t.clear:
        still = abs(share) < 0.01 or rest.ci[0] <= 0 <= rest.ci[1]
        if isinstance(g, Cut):  # most columns are related to many others: a little is not nothing
            still = nothing_like_it(rest, f.effect)
        if not still and share < 0:  # limits of their own, nearby, bend the curve of the others
            still = not _others_break(table, t, rng)
        where = ", and only there" if still else (
            ", and less elsewhere" if share > 0 else ", and the other way elsewhere")
    f.headline += f" {whom(g, table.rows_are)}{where}"
    f.sentence = f"{capitalized(whom(g, table.rows_are))}, {f.sentence[0].lower()}{f.sentence[1:]}"
    if isinstance(g, Cut) and where == ", and only there":
        f.sentence += " Among the others nothing happens there."
    f.sentence += limit_words(table, g, t)
    both_sharp(g, f)
    confirmed(table, f, rng)
    return f


def season_words(every: str | None) -> str:
    if every is None:
        return ""
    if every == "year":
        return " The season, a pattern that repeats every year, is taken out."
    return f" A pattern that repeats every {every} is taken out."


def usual_words(table: ColumnTable, v: Variable) -> str:
    """Said where the numbers of a sentence are not those of the table itself."""
    if v.single is None or table.panel is None:
        return ""
    return (f" Not every {table.panel.unit} is there all the time, so each is compared with its "
            "usual level.")


def _for_whom(table: ColumnTable, t: Test, r: Variable, v: Variable, width: float,
              rng: np.random.Generator) -> str:
    """Categories in which nothing happens at the cutoff are a comparison group: name them."""
    columns = [k for k in table.categories if k not in (r.source, v.source, *table.about)]
    best = None
    for k in columns:
        m = movers(r.values, v.values, table.labels(k), t.cutoff, t.kind, width, rng, serial=False)
        if m is not None and m.p_value <= 0.01 / len(columns) and m.rest <= 0.5 and (
                len(m.moved) + len(m.still) <= 8) and (
                best is None or m.p_value < best[1].p_value):
            best = k, m
    if best is None:
        return ""
    k, m = best
    return f" It is there only for {k} = {any_of(m.moved)}, not for {k} = {any_of(m.still)}."


def switches(table: ColumnTable, f: Finding) -> bool:
    """A yes/no column that flips for a large part of the rows: the mark of a rule."""
    return (f.test.kind in ("jump", SPELL) and f.test.design in ("rd", "within", "its", "did")
            and f.test.target in table and table[f.test.target].transform in ("flag", "level")
            and abs(f.effect.estimate) >= SWITCH)


def one_sided(table: ColumnTable, f: Finding) -> bool:
    """Nobody below the limit has it, or everybody above: a rule that some rows do not follow.

    A column that flips at the cutoff and flips back further away, or is mixed on both
    sides, only says that rows of another kind begin there."""
    x, y = table[f.test.running].values, table[f.test.target].values
    ok = np.isfinite(x) & np.isfinite(y)
    below, above = ok & (x < f.test.cutoff), ok & (x >= f.test.cutoff)
    for clean, other in ((below, above), (above, below)):
        if min(clean.sum(), other.sum()) < 20 or 0.05 < y[clean].mean() < 0.95:
            continue
        parts = np.array_split(y[other][np.argsort(x[other], kind="stable")], 5)
        if all(abs(p.mean() - round(y[clean].mean())) >= SWITCH / 2 for p in parts):
            return True
    return False


def switch_words(table: ColumnTable, f: Finding) -> str:
    v = table[f.test.target]
    whose = "" if f.test.design != "did" else ", compared with the others,"
    if f.test.kind == SPELL:
        return (f"That is exactly when {_average(v, table.rows_are)}{whose} is "
                f"{_level(v, f.effect.right)} instead of {_level(v, f.effect.left)}.")
    return (f"That is exactly where {_average(v, table.rows_are)}{whose} goes from "
            f"{_level(v, f.effect.left)} to {_level(v, f.effect.right)}.")


def while_words(table: ColumnTable, t: Test, rule: tuple[str, ...]) -> str:
    """That a spell is as long as something that a column of the table says."""
    x, inside, times = table[t.running].values, [], "as long as"
    for v in map(table.__getitem__, rule[:3]):
        here = (x >= t.cutoff) & (x < t.end) & np.isfinite(v.values)
        y = v.values[here]
        if np.isin(v.values[~here], y).any():
            times = "one of the times when"
        of = "is different" if v.kind != "binary" else "applies" if y.mean() > 0.5 else (
            "does not apply")
        inside.append(f"{v.key} {of}")
    return f"That is exactly {times} {' and '.join(inside)}."


def _jump(e: Effect, told: Told | None = None) -> str:
    if told is not None and not told.size:  # both levels are beyond the same end of the scale
        return "break"
    return "jump" if e.estimate > 0 else "drop"


def _bend(e: Effect) -> str:
    return "upward" if e.estimate > 0 else "downward"


def _sorting(table: ColumnTable, t: Test, r: Variable, rng: np.random.Generator) -> Check:
    job = Job("density", r.key, (ROWS,), at=t.cutoff)
    p = count_tests(table, job, rng, replicas=199)[0].p_value
    return _verdict(
        "sorting", p, p > 0.05,
        f"the number of rows does not jump at the cutoff (p = {p:.2g})",
        f"the number of rows itself jumps at the cutoff (p = {p:.2g}): rows may choose their side",
        "the cutoff is too close to the edge to count rows on both sides",
    )


def _same_number(table: ColumnTable, f: Finding, rng: np.random.Generator) -> None:
    """Do more or fewer rows come in when their average changes? Then others may be recorded since
    that day, and the average moves although none of them has changed. A few rows more do not
    explain much: they would have to lie far away from all others."""
    t, r, rows, spell = f.test, table[f.test.running], table.rows_are, f.test.kind == SPELL
    if table.series is not None or table.panel is not None or table.cells or r.kind != "time" or (
            tells_age(r.key)):
        return  # a row is a period, a cell or a person then, and nothing that happened that day
    places = [t.cutoff]
    if not spell:  # the day is known up to an interval, and the rows may tell it better
        edges = count_grid(r.values[np.isfinite(r.values)], True)
        edges = edges[(edges > t.cutoff_ci[0]) & (edges < t.cutoff_ci[1])]
        places += edges[np.unique(np.linspace(0, edges.size - 1, min(edges.size, 5)).astype(int))
                        ].tolist()
    job = Job("arrivals", r.key, (ROWS,) if t.group is None else (f"{ROWS}: {t.group}", ROWS),
              end=t.end if spell else None, between=t.between, outside=t.outside,
              only=(t.kind,) if t.kind != "kink" else ("jump", "kink"))
    tests = [n for c in places for n in count_tests(table, replace(job, at=c), rng, replicas=199)
             if np.isfinite(n.p_value)]
    moment = "at that time" if spell else "at that moment"
    if not tests:
        return f.add(Check(SAME_NUMBER, None, f"too few periods to count {rows} before and after"))
    n = min(tests, key=lambda n: n.p_value)
    p = min(1.0, len(tests) * n.p_value)
    if p > 0.05:
        return f.add(Check(SAME_NUMBER, True, f"no clear change in the number of {rows} {moment} "
                           f"(p = {p:.2g})"))
    of = rows if n.target == ROWS else f"{rows} with {t.group}"
    counted = _by_design(table, n, rng, False, ())
    told, (a, b) = _told(None, counted.effect), count_of(
        np.array([counted.effect.left, counted.effect.right]))
    edges = counted.evidence["edges"]
    step = float(edges[1] - edges[0])
    apart = not spell and abs(n.cutoff - t.cutoff) > 1.01 * step  # the counts tell them apart
    moment = f"around {r.show(n.cutoff)}" if apart else moment  # the best of a few places
    share, v = abs(b - a) / max(a, b), f.evidence["values"].values
    alone = t.group is None or f.evidence.get("alone")  # such values are those of the group already
    spread = np.nanstd(v if alone else v[table[t.group].values == 1])
    if "kink" not in (t.kind, n.kind) and 3 * share * spread < abs(f.effect.estimate):
        return f.add(Check(SAME_NUMBER, True, f"the number of {of} changes by {100 * share:.0f}% "
                           f"{moment}, which is too little to move the average that far"))
    change = "changes" if n.kind == "kink" else "is different" if spell else (
        "jumps" if b > a else "drops")
    numbers = "" if n.kind == "kink" else (
        f", {told.right} instead of {told.left} per {step_name(step, r)}")
    since = (f"other {rows} than usual may be recorded then" if spell else
             f"other {rows} than before may be recorded since then")
    f.sentence += (
        f" The number of {of} {change} as well, {moment}{numbers}. As the date above is not exact, "
        f"that may be the same event, so {since}." if apart else
        f" The number of {of} {change} {moment} as well{numbers}, so {since}.")
    if kept := {k: q for k, q in f.evidence.get("mix", {}).items() if np.isfinite(q)}:
        least = min(kept, key=kept.get)
        left = "all" if kept[least] > 0.995 else f"{100 * max(kept[least], 0):.0f}%"
        f.sentence += f" With the mix of {least} held fixed, {left} of the change is left."
    f.assumption = f.assumption.replace("nothing else changed at that moment", "nothing else "
                                        f"changed at that moment, not even which {rows} are "
                                        "recorded")
    f.add(Check(SAME_NUMBER, False, f"the number of {of} {change} {moment} as well (p = {p:.2g}): "
                f"{since}"))


BESIDE_THEM = {"group": "but not for the others", "more": "more than for the others"}
# of the gap: if the others clearly change by that much as well, it is about everybody
EVERYBODY = 0.5


def what_others_do(table: ColumnTable, t: Test, v: Variable, s: GroupSeries, gap: float,
                   rivals: np.ndarray, rng: np.random.Generator, *, abrupt: bool = False
                   ) -> tuple[Sides, Check, str]:
    """Each side alone at the date of a break of size ``gap`` between them, whether the others stay
    calm, and who moved. ``rivals``: what each other group does at that date. ``abrupt``: the units
    show that the gap did not grow slowly, even if no side alone can show it."""
    g, x, rows = table[t.group], table[t.running].values, table.rows_are
    sides = who_moved(s, t.cutoff, t.kind, gap, rng)
    sides = replace(sides, shared=True) if abrupt else sides
    many = Restless() if _against(table, g) is None or t.kind != "jump" else restless(
        s, x, v.values, np.where(g.values == 1, ITSELF, table.labels(g.source)), ITSELF, t.cutoff,
        gap)  # also those that are left out of the comparison
    o = sides.others
    common = _change(v, Effect(o.estimate, o.se, o.ci, o.left, o.right))[0]
    story = sides.story
    if story == "group" and (many.many or not np.all(np.abs(rivals) < abs(gap))):
        story = "unclear"  # some other group changes by as much
    found = t.label is None and not np.isfinite(t.named)  # nobody says what happened then
    return sides, _stay_calm(sides, many, who(g), t.kind, rows, common, found), story


def jump_of_group(
    t: Test, story: str, e: Effect, jump: str, the: str, whose: str, where: str
) -> str:
    """The headline of a jump in the gap between a group and the others, by who moved."""
    other_way = "drop" if e.estimate > 0 else "jump"
    return _title(t, {
        "against": f"A {jump} in {the} for {whose} {where}, and a {other_way} for the others",
        "others": f"A {other_way} in {the} for the others {where}, but not for {whose}",
        "neither": f"The distance between {whose} and the others in {the} changes {where}",
    }.get(story, f"A {jump} in {the} for {whose} {where}, "
                 f"{BESIDE_THEM.get(story, 'compared with the others')}"),
        f"jump in {the} for {whose} {where}, compared with the others")


def other_labels(table: ColumnTable, t: Test) -> tuple[list[Check], str]:
    """Did what the group lost at that date arrive at the others under another label?"""
    raw, x = table[t.target], table[t.running].values
    if t.kind != "jump" or not adds_up(raw):
        return [], ""
    edges = periods(x, lambda u: count_grid(u, True))
    return _other_label(table, table[t.group], x, plain(raw), edges, t, raw.source)


def seen_together(x: np.ndarray, y: np.ndarray, flag: np.ndarray) -> int:
    """In how many periods both a group and the others have rows."""
    known = np.isfinite(x) & np.isfinite(y)
    return np.intersect1d(x[known & (flag == 1)], x[known & (flag == 0)]).size


def nobody_beside(x: np.ndarray, y: np.ndarray, flag: np.ndarray, panel: bool, place: str
                  ) -> TooLittle:
    """Why there is no course of the gap between a group and the others."""
    both = seen_together(x, y, flag)
    if panel and both < 2 * BESIDE:
        return TooLittle("the group and the others are " + (
            f"seen together in only {both} periods" if both else "never seen at the same time"))
    return TooLittle(f"too few rows of the group or of the others next to the {place}")


def side_by_side(r: Variable, s: GroupSeries, y: np.ndarray, flag: np.ndarray,
                 among: Callable[[np.ndarray], float] | None = None) -> tuple[list[Check], str]:
    """Said of two groups that are hardly ever seen in the same period. What happens to everybody
    in the periods of one of them then looks as if it happened to that one alone, and most of all
    where one has rows from winter only and the other one from summer. ``among(rows)`` is the
    p-value of the change with these rows only: the few periods that have both may show it."""
    known = np.isfinite(r.values) & np.isfinite(y) & np.isfinite(flag)
    when = part_of_year(r.key, r.values, r.transform == "date")
    if when is not None:
        mine, theirs = (when[known & (flag == a) & (when >= 0)] for a in (1, 0))
        if max(np.isin(a, b).mean() for a, b in ((mine, theirs), (theirs, mine))) < RARE:
            return [Check(TOGETHER, False, "the group and the others are seen in other parts of "
                          "the year: what changes for everybody in one season looks just like "
                          "this", decisive=True)], ""
    if not s.turns:
        return [], ""
    one, two = (np.unique(r.values[known & (flag == a)]) for a in (1, 0))
    joint, n = np.intersect1d(one, two), np.union1d(one, two).size
    both = joint.size
    seldom = (f"{f'only {both}' if both else 'none'} of the {n} periods "
              f"{'have' if both > 1 else 'has'} rows of both")
    p = float("nan") if among is None or not both else among(np.isin(r.values, joint))
    return [Check(TOGETHER, True if p <= 0.05 else None, f"{seldom}, " + (
        f"and it shows in these alone (p = {p:.2g})" if p <= 0.05 else "and what happens to "
        "everybody in the periods of one of them looks just like this"), needed=True)], (
        f" {capitalized(seldom)}, so neighbouring ones are put together.")


def _did(table: ColumnTable, t: Test, r: Variable, rng: np.random.Generator) -> Finding:
    """One group leaves the path of all others."""
    v, g = table.along(r.key, t.target, t.group, break_at=(t.cutoff, t.kind)), table[t.group]
    x, y, flag, c, panel = r.values, v.values, g.values, t.cutoff, table.periods(r.key)
    s = group_series(x, y, flag, split=borders(t, c), panel=panel, shared=2 * BESIDE)
    if s is None or (s.start >= c).all() or not (s.start >= c).any():
        raise nobody_beside(x, y, flag, panel, "break")
    drift = t.df > 0
    gap = gap_effect(s, c, t.kind, rho=t.rho, drift=drift, own=True)
    reach = float(max(c - s.center[0], s.center[-1] - c))
    estimates = {1.0: gap.estimate}
    for m in (0.4, 0.6, 0.8):
        near = np.abs(s.center - c) <= m * reach
        estimates[m] = gap_effect(_subset(s, near), c, t.kind, drift=drift).estimate
    ratio = np.array([_over(e, gap.estimate) for m, e in estimates.items() if m != 1.0])
    ratio = ratio[np.isfinite(ratio)]
    held = held_out_group(x, y, flag, t.kind, rng, panel=panel, at=c)
    own = _against(table, g)
    if own is not None:
        space = in_space_placebo(x, y, own, ITSELF, c, t.kind, drift=drift, panel=panel)
        rivals, p_space = np.array(list(space.effects.values())), space.p_value
    else:
        rivals, p_space = np.zeros(0), float("nan")

    def effect(keep: np.ndarray) -> float:
        part = group_series(x[keep], table.among(r, v, keep, flag), flag[keep],
                            split=borders(t, c), panel=panel, shared=2 * BESIDE)
        return float("nan") if part is None else gap_effect(
            part, c, t.kind, drift=drift).estimate

    def p_among(rows: np.ndarray) -> float:
        part = group_series(x[rows], table.among(r, v, rows, flag), flag[rows],
                            split=borders(t, c), panel=panel, shared=2 * BESIDE)
        if part is None or min((part.start < c).sum(), (part.start >= c).sum()) < BESIDE:
            return float("nan")
        e = gap_effect(part, c, t.kind, rho=t.rho, drift=drift)
        return e.p_value if e.estimate * gap.estimate > 0 else 1.0

    def in_logs(z: np.ndarray) -> float:
        q = group_series(x, z, flag, split=borders(t, c), panel=panel, shared=2 * BESIDE)
        return float("nan") if q is None else gap_effect(q, c, t.kind, drift=drift).estimate

    everyone = np.isfinite(x) & np.isfinite(y) & np.isfinite(flag)
    others = {k: a for k, a in table.categories.items() if k not in (r.source, v.source, g.source)}
    if own is not None:
        others[g.source] = own
    drop = drop_groups(effect, everyone, others)
    # a gap that drifted steadily is extended at its own pace: that finds an abrupt change, but
    # the others no longer show what would have happened
    drifting = drift and gap.pretrend_p <= 0.05
    sides, calm, story = what_others_do(table, t, v, s, gap.estimate, rivals, rng.spawn(1)[0])
    both, where, rows = sides.others, _where(r, t), table.rows_are
    at, (seldom, in_turns) = where.partition(" ")[2], side_by_side(r, s, y, flag, p_among)
    checks = [
        parallel_before(
            gap.course_p,
            "the gap to the others was drifting before, but steadily, and that drift is taken out "
            f"(p = {gap.course_p:.2g} for a change of course)",
            f"the gap to the others already changed course before (p = {gap.course_p:.2g})",
        ) if drifting else parallel_before(
            gap.pretrend_p,
            f"the gap to the others was not already drifting before (p = {gap.pretrend_p:.2g})",
            f"the gap to the others was already drifting before (p = {gap.pretrend_p:.2g})"),
        # "but not for the others": the others have to stay calmer than this group
        replace(_placebo(p_space, rivals.size, "groups"), decisive=True),
        calm,
        *seldom,
        _sharp(t, r.kind == "time"),
        _window(estimates, bool(ratio.size and np.all((ratio > 0.4) & (ratio < 2.5)))),
        _held_out(held),
        _one_group(drop, gap), _size(gap.ci),
        *_in_percent(v, gap.estimate, in_logs),
        *_one_day(table, t, everyone, gap, effect, flag == 1),
    ]
    treated, after = sides.group, s.start >= c
    right = treated.right
    if t.kind == "jump":  # what the group has from then on, as everybody finds it in the table
        right = float(np.average(s.treated[after], weights=s.n_treated[after]))
    elif not np.isfinite(right):  # a few periods after the break: the line through all of them
        whole = gap_effect(replace(s, control=0 * s.control), c, t.kind, rho=t.rho)
        right = whole.line[1] + whole.estimate
    e = Effect(gap.estimate, gap.se, gap.ci, right - gap.estimate, right,
               bandwidth=treated.bandwidth)
    the, not_here = _the(v, rows), f"{who(g)} {where}, compared with the others"
    if t.kind == "jump":
        told, average = _told(v, e), f"From {at} on, {_average(v, rows)} for {called(g)}"
        headline = jump_of_group(t, story, e, _jump(e, told), the, who(g), where)
        sentence = _answer(
            t, e, told, f"{average} is {told.right} instead of {told.the_left} that its own "
            f"past and all other {rows} imply{told.both}.",
            f"{average} is {told.right}, and its past and all other {rows} imply {told.left}",
            "jump")
    else:
        told, slope = _told_bend(v, r, e), f"After {at} the slope of {the} for {called(g)}"
        other_way = "downward" if e.estimate > 0 else "upward"
        headline = _title(t, {
            "against": f"The trend in {the} bends {_bend(e)} for {who(g)} and {other_way} for the "
                       f"others {where}",
            "others": f"The trend in {the} for the others bends {other_way} {where}, but not for "
                      f"{who(g)}",
            "neither": f"The distance between {who(g)} and the others in {the} changes its course "
                       f"{where}",
        }.get(story, f"The trend in {the} for {who(g)} bends {_bend(e)} {where}, "
                     f"{BESIDE_THEM.get(story, 'compared with the others')}"),
            f"bend in the trend of {the} for {not_here}")
        sentence = _answer(
            t, e, told, f"{slope} is {told.right} instead of the {told.left} that its own "
            f"past and all other {rows} imply (95% interval {told.interval}).",
            f"{slope} is {told.right}, and its past and all other {rows} imply {told.left}",
            "bend")
    sentence += _starts_later(r, t, {f"row with {called(g)}": x[everyone & (flag == 1)],
                                     "other row": x[everyone & (flag == 0)]})
    mine, rest = f"{rows} with {called(g)}", f"other {rows}"
    for one, these, those in ((1, mine, rest), (0, rest, mine)):
        side = everyone & (flag == one)
        sentence += _left_out(v.count(side & ~s.used), v.count(side), these, "there are no "
                              f"{those} from the same period")
    sentence += in_turns + changed_elsewhere(t)
    if story == "both" and t.clear:
        verb = {"jump": ("jumps", "drops"), "kink": ("bends upward", "bends downward")}[t.kind]
        headline = (f"{capitalized(_the(v, rows))} {verb[both.estimate < 0]} {where}, and for "
                    f"{who(g)} {'more' if both.estimate * gap.estimate > 0 else 'less'} than for "
                    "the others")
    sentence += season_words(v.season) + usual_words(table, v)
    change, said = other_labels(table, t)
    checks += change
    sentence += said + own_switch(table, t, r, g)
    path = (f"drifting away from the other {rows} at the same pace" if drifting else
            f"moving alongside the other {rows}, with the slight drift that it had before" if drift
            else f"moving in parallel with the other {rows}")
    return Finding(t, e, checks, grade_of(checks, comparison=not drifting), headline, sentence,
                   f"{CAUSAL} {who(g)} would otherwise have kept {path}.",
                   comparison=not drifting,
                   evidence={"placebo": rivals, "widths": estimates, "series": s,
                             "held_out": held.cutoffs, "held_out_effect": held.effect,
                             "parallel": gap.parallel, "gap_line": gap.line, "values": v,
                             "season": v.season, "pace": _pace(r)})


def _subset(s: GroupSeries, m: np.ndarray) -> GroupSeries:
    return replace(s, **{k: getattr(s, k)[m] for k in (
        "center", "start", "end", "treated", "control", "n_treated", "n_control")})


def _in_one_step(level: float) -> float:
    """How many rows one step on the scale of ``counts`` is, near ``level``."""
    return max(level, 0.0) / 2


def in_averages(e: Effect, left: float, right: float) -> Effect:
    """``e`` with its levels on the scale of ``counts`` at the average numbers of rows.

    A level is an average of square roots, and its square is less than the average number: by a
    quarter of the variance with which the periods scatter around it (``left``, ``right``). Where
    the interval reaches towards no rows at all, there is less to scatter."""
    def at(z: float, variance: float, seen: float) -> float:
        part = min(1.0, count_of(z) / count_of(seen)) if count_of(seen) > 0 else 1.0
        return float(np.sqrt(max(z, 0.0) ** 2 + variance * part))

    level = at(e.left, left, e.left)
    lo, hi = (at(e.left + q, right, e.right) - level for q in e.ci)
    end = at(e.right, right, e.right)
    return replace(e, left=level, right=end, estimate=end - level, ci=(lo, hi))


def _in_rows(e: Effect, level: float) -> Effect:
    """Slopes of a count in rows per unit of time, near ``level`` on the scale of ``counts``."""
    each = _in_one_step(level)
    return replace(e, estimate=each * e.estimate, se=each * e.se, left=each * e.left,
                   right=each * e.right, ci=(each * e.ci[0], each * e.ci[1]))


def _inside(x: np.ndarray, t: Test, size: float, rows: str, unit: np.ndarray | None) -> Check:
    """Where hardly any row lies on one side, a list begins or ends: with its own limit for who is
    listed, or with a limit in the world, such as a minimum wage. Only a rule tells them apart.
    Where units are counted, those with a row on that side."""
    if not np.isfinite(size):
        return Check(BEGINS, None, "the size of the jump is unknown")
    up = size > 0
    thin, side = (x < t.cutoff) == up, "below" if up else "above"
    share = float(np.mean(thin if unit is None else np.isin(np.unique(unit), unit[thin])))
    return Check(BEGINS, share > FEW_THERE, f"{share:.0%} of all {rows} lie "
                                            f"{side}" if share > FEW_THERE
                 else f"only {share:.1%} of all {rows} lie {side}: the list may "
                 f"{'begin' if up else 'end'} here because of its own limit for who is listed")


def _count(table: ColumnTable, t: Test, r: Variable, window: float | None = None) -> Finding:
    """The number of rows jumps or bends: bunching, avoidance, a wave of new entries."""
    timed = t.design == "arrivals"
    x = r.values[np.isfinite(r.values)]
    keep = None
    group = None if t.target == ROWS else t.target.removeprefix(f"{ROWS}: ")
    if group is not None:
        keep = table[group].values[np.isfinite(r.values)] == 1
    edges = _align(count_grid(x, timed), t.cutoff, timed)
    edges = edges[:-1] if timed and edges.size > 12 else edges
    middle, use = edges[:-1] + np.diff(edges) / 2, periods_of(edges, t)
    center, ends = middle[use], steps_at(middle, t.between) if t.between else []
    u = edges[:-1] - t.cutoff
    unit = table.repeated(r.key)
    unit = None if unit is None else unit[np.isfinite(r.values)]
    c, what = arriving(r, edges, keep, unit)
    every, season = without_season(
        r, edges, np.where(periods_out(edges, t), np.nan, c),
        shape=np.stack([*ends, (u >= -1e-9).astype(float) if t.kind == "jump" else
                        np.clip(u, 0, None)]))
    z = every[use]
    series = dict(weight=np.ones(z.size), rho=0.0 if np.isnan(t.rho) else t.rho)
    fit = local_fit(center, z, t.cutoff, t.kind, bandwidth=window, **series)
    width = width_check(center, z, t.cutoff, t.kind, fit.bandwidth, **series)
    fake = placebo_cutoffs(center, z, t.cutoff, t.kind, fit.bandwidth, **series)
    checks = [
        *_abrupt(t, fit, fake, timed), _window(width.estimates, width.stable), _size(fit.ci),
    ]
    e = Effect(fit.estimate, fit.se, fit.ci, fit.left, fit.right, fit.robust_ci, fit.bandwidth)
    away = center - t.cutoff
    near = np.abs(away) < fit.bandwidth
    rest = [(z - line[0] - line[1] * away)[near & side]
            for line, side in zip(fit.lines, (away < 0, away >= 0))]
    spread = [float(np.mean(off**2)) if off.size else float("nan") for off in rest]
    e = in_averages(e, *spread) if t.kind == "jump" and np.isfinite(spread).all() else e
    where = _where(r, t)
    rows = table.rows_are if unit is None else f"units ({table.panel.unit})"
    all_ = rows if group is None else f"{rows} with {called(table[group])}"
    of, calm = all_.replace(rows, what.named(rows), 1), None
    known, whose = (q if q is None or keep is None else q[keep] for q in (x, unit))
    if group is not None and timed and t.kind == "jump":  # do the others do the same?
        rest = local_fit(center, without_season(
            r, edges, np.where(periods_out(edges, t), np.nan, arriving(r, edges, ~keep, unit)[0]),
            shape=np.stack([*ends, (u >= -1e-9).astype(float)]))[0][use],
            t.cutoff, t.kind, **series)
        size = _change(None, Effect(rest.estimate, rest.se, rest.ci, rest.left, rest.right))[0]
        own, others = (np.log(_times(None, f, f.estimate)) for f in (fit, rest))
        calm = not (rest.p_value <= 0.01 and _over(others, own) > 0.5)
        checks.insert(1, _verdict(
            CALM, rest.p_value, calm,
            f"the number of all other {rows} changes less at that moment, or not at all",
            f"the number of all other {rows} changes at the same moment, too ({size})",
            f"too few periods to see what all other {rows} do"))
    relabelled = ""
    if group is not None and timed and t.kind == "jump":
        change, relabelled = _other_label(
            table, table[group], r.values, np.ones(table.n), edges, t, table.rows_are)
        checks += change
    step = step_name(float(edges[1] - edges[0]), r)
    per_step = f"per {step}"
    up = e.estimate > 0
    if t.kind == "jump" and not timed:
        checks.append(_inside(known, t, e.estimate, all_, whose))
    if t.kind == "jump":
        told = _told(None, e)
        headline = _title(t, f"The number of {of} {'jumps' if up else 'drops'} {where}",
                          f"jump in the number of {of} {where}")
        seen = (f"There are {told.left} {of} {per_step} just {'before' if timed else 'below'} and "
                f"{told.right} just {'after' if timed else 'above'}")
        sentence = _answer(t, e, told, f"{seen}{told.both}.", seen, "jump")
    else:
        told = _told_bend(None, r, _in_rows(e, fit.lines[0][0]))
        headline = _title(t, f"The number of {of} {_turn(e.left, e.right)} {where}",
                          f"bend in the number of {of} {where}")
        seen = (f"The number of {of} {per_step} changes by {told.left} before and by {told.right} "
                "after")
        sentence = _answer(t, e, told, f"{seen} (95% interval {told.interval}).", seen, "bend")
    sentence += season_words(season) + relabelled
    first, last = t.between or EVERYWHERE
    sentence += what.why(all_, known.size)
    from natex.sweep.beside import not_complete  # it needs the words of this module

    sentence += not_complete(known[(known >= first) & (known <= last)], edges, known.size,
                             all_.replace(rows, table.rows_are, 1), step if timed else None)
    assumption = (
        f"{CAUSAL} nothing else changed for {who(table[group])} at that moment." if calm
        else f"{CAUSAL} nothing else changed at that moment; there is no comparison group."
        if timed else
        f"{capitalized(rows)} pile up on one side of a point when someone responds to it, or when "
        "values are rounded."
    )
    step, per = _pace(r)
    return Finding(t, e, checks, grade_of(checks, comparison=False), headline, sentence,
                   assumption, comparison=False,
                   evidence={"placebo": fake.effects, "placebo_own": fake.own,
                             "widths": width.estimates, "edges": edges, "counts": every,
                             "season": season, "arrivals": what,
                             "pace": (step * _in_one_step(fit.lines[0][0]), per),
                             "spread": spread,
                             "lines": dict(left=fit.lines[0], right=fit.lines[1])})


MUCH = 1.4  # times as many rows, or as few, on the same days of other years: no usual days


def _feast(table: ColumnTable, t: Test, r: Variable, rng: np.random.Generator) -> Finding:
    """The days of a feast against the days beside them and the same days of other years."""
    feast, day = next(f for f in FEASTS if f.name == t.label), days_of(r)
    v = table[t.target] if t.target in table else None
    values, keep = rows_at(table, t.target, t.group)
    when, counted = calendars(feast, day, rng, MORE_CALENDARS), by_the_day(r, keep)
    once = v is None and counted.days  # rows come in lots
    m = around(day, when, values=values, keep=keep, once=once)
    e = Effect(m.estimate, m.se, (m.estimate - 1.96 * m.se, m.estimate + 1.96 * m.se), m.left,
               m.right)
    rows, up, k = table.rows_are, e.estimate > 0, m.elsewhere.size
    group = t.group if v is not None else None if keep is None else t.target.removeprefix(
        f"{ROWS}: ")

    checks = [
        Check(RULE, True, "the moon sets the date: nobody chose it because of anything that this "
              "table shows", needed=True),
        _verdict("placebo calendars", m.p_value, m.p_value <= 0.10,
                 f"larger than on nearly all other days: {k:,} times the feast was moved, and its "
                 f"dates changed places between the years (p = {m.p_value:.2g})",
                 f"changes of this size also appear when the feast is moved to other days (p = "
                 f"{m.p_value:.2g})", "too few rows"),
        _verdict("same days without it", m.without, abs(m.without) <= abs(m.size) / 2 and (
                     v is not None or abs(m.without) <= np.log(MUCH)),
                 "in years in which the feast is elsewhere, these days are much like those beside "
                 "them", "in years in which the feast is elsewhere, these days are no usual ones "
                 "either: that much was taken off, but it is a large part",
                 "too few rows on these days in other years"),
        _each_year(m),
    ]
    calm = None
    if keep is not None:
        rest = around(day, when, values=values, keep=table[group].values == 0, once=once)
        calm = not (rest.p_value <= 0.01 and _over(rest.size, m.size) > 0.5)
        checks.append(_verdict(
            CALM, rest.p_value, calm,
            f"among all other {rows} the change is less than half as large, or none",
            f"among all other {rows} the same happens on these days",
            f"too few other {rows} on these days"))
    if v is None and not once:
        much = _over(m.size, m.capped)
        checks.append(_verdict(
            "no single day", much, 1 / 2 <= much <= 2,
            "about the same if days with very many rows count for less",
            "the size depends on a few days with very many rows",
            "no day has more rows than others"))
    checks.append(_size(e.ci))
    told, whom = _told(v, e), "" if group is None else f" with {group}"
    span = f"In the {feast.days} days from {feast.begin} on"
    why, one = "", one_of(rows)
    if once:
        all_ = np.isfinite(day) & (True if keep is None else keep)
        why, one = counted.why(f"{rows}{whom}", int(all_.sum())), f"day with new {rows}"
        rows = counted.named(rows)
    if v is None:
        n = m.n[1]
        headline = _title(t, f"The number of {rows}{whom} {'rises' if up else 'falls'} "
                          f"{feast.when}", f"change in the number of {rows}{whom} {feast.when}")
        seen = (f"{span} there {'is' if n == 1 else 'are'} {n:,} {one if n == 1 else rows}"
                f"{whom} in all")
    else:
        there = f"in {_the(v, rows)}{'' if group is None else f' for {who(table[group])}'}"
        headline = _title(t, f"A {_jump(e, told)} {there} {feast.when}",
                          f"change {there} {feast.when}")
        seen = (
            f"{span}, {_average(v, rows)}{'' if group is None else f' for {group}'} is {told.right}"
        )
    basis = f"the {2 * feast.beside} days around them and the same days of other years"
    sentence = _answer(
        t, e, told, f"{seen} instead of {told.the_left} that {basis} imply{told.both}.",
        f"{seen}, and {basis} imply {told.left}", "change")
    years = m.years[m.told]
    sentence += (f" The feast came {years.size} times with {rows}{whom} around it, from "
                 f"{years.min()} to {years.max()}.{why}")
    evidence = {"placebo": m.elsewhere, "feast": (feast, m, course(
        day, when, values=values, keep=keep, once=once))}
    return Finding(
        t, e, checks, grade_of(checks, comparison=True), headline, sentence,
        f"{CAUSAL} nothing else follows the same calendar. These days move through the year with "
        "the moon, and whole weeks are compared, so neither the season nor the weekday explains "
        "it.",
        evidence=evidence if v is not None else {**evidence, "counts": np.array(m.n)})


def _each_year(m: Moved) -> Check:
    """Does it happen again and again, or was it one year?"""
    change, w = (m.own - m.same)[m.told] * np.sign(m.estimate), m.weight[m.told]
    if change.size < 3:
        return Check("year after year", None, "too few years with rows on these days")
    alone = (np.sum(w * change) - w * change) / np.maximum(w.sum() - w, 1e-12)
    left = _over(float(alone.min()), float(np.average(change, weights=w)))
    # a year with two rows on these days says little either way
    like, unlike = (float(np.sum(w * np.clip(s * change, 0, None))) for s in (1, -1))
    steady = like >= 3 * unlike
    return Check("year after year", steady and left > 0.4,
                 "some years go the other way, and they count for more than a third of the others"
                 if not steady else "most of the years show it, and it remains without any one of "
                 "them" if left > 0.4 else f"mostly gone without {m.years[m.told][alone.argmin()]}")


COMMON = 0.10  # a pile as clear at more than this share of the other places is nothing special


def _rows_there(e: ExcessMass, rows: str, show=value_text) -> str:
    first, last = (show(v) for v in e.place)
    return (f"{e.rows:,.0f} {rows} "
            f"{f'are at {first}' if first == last else f'lie from {first} to {last}'}"
            f", where a smooth curve through the rest predicts {e.usual:,.0f}")


def _more_rows(n: float) -> str:
    return f"{_whole(abs(n))} {'more' if n >= 0 else 'fewer'}"


def _whole(n: float, sign: str = "") -> str:
    """A number of rows without decimals, unless nothing would be left of it."""
    return f"{n:{sign},.{0 if n == 0 or abs(n) >= 0.5 else 1}f}"


def pile_words(e: ExcessMass, rows: str = "rows", show=value_text) -> tuple[str, str]:
    """(what was counted, what it was compared with) in plain words."""
    first, last = (show(v) for v in e.place)
    counted = (f"{_rows_there(e, rows, show)} ({_more_rows(e.excess)}; 95% interval "
               f"{_whole(e.ci[0], '+')} to {_whole(e.ci[1], '+')})")
    if first != last and np.isfinite(e.round_step if e.p_value > 0.05 else e.pile):
        counted += f", most of the extra ones at exactly {show(e.pile)}"
    said = []
    if np.isfinite(e.round_step):
        said.append(f"{'more' if e.round_p <= 0.05 else 'no more'} than at {_as_round(e, show)}")
    said += [f"the {n:,} {rows} at exactly {show(v)} are a pile of their own and are not counted"
             for v, n in e.aside.items()]
    if np.isfinite(e.elsewhere):
        said.append("no other place holds a pile as clear" if e.elsewhere == 0 else
                    f"{e.elsewhere:.0%} of the other places hold a pile as clear")
    return counted, "; ".join(said)


def _as_round(e: ExcessMass, show) -> str:
    """The values that a pile at one value was compared with."""
    times = e.pile / e.round_step
    return f"the {len(e.others)} other " + (
        f"multiples of {format_number(e.round_step)}" if abs(times - round(times)) < 1e-6
        else f"values that end like {show(e.pile)}")


def _piled(table: ColumnTable, t: Test, r: Variable, rng: np.random.Generator) -> Finding:
    """More rows at or next to a value than the rest of the distribution predicts: bunching."""
    x, at = values_once(table, r.key), natural(r, t.cutoff)
    e = excess_mass(x, at, rng, widest=None if t.label else widest_pile(x, at))
    rows = table.rows_are if table.repeated(r.key) is None else f"units ({table.panel.unit})"
    counted, _ = pile_words(e, rows)
    checks = [
        _size(e.ci),
        _verdict("placebo places", e.elsewhere, e.elsewhere <= COMMON,
                 "no other place holds a pile as clear" if e.elsewhere == 0 else
                 f"only {e.elsewhere:.0%} of the other places hold a pile as clear",
                 f"{e.elsewhere:.0%} of the other places hold a pile as clear",
                 "too few other places to compare with"),
    ]
    if np.isfinite(e.round_step):
        others = f"{_as_round(e, value_text)} (p = {e.round_p:.2g})"
        checks.append(_verdict("as round", e.round_p, e.round_p <= 0.05, f"more than at {others}",
                               f"no more than at {others}",
                               "too few other values that are as round"))
    votes = one_vote(table, r, e.place, e.usual)
    if votes is not None:
        left, k, who = votes
        checks.append(Check(
            "no single group", enough := left > 0.5 and who >= SOME,
            f"remains if every value counts once for each {k}" if enough else
            f"most of it is gone if every value counts once for each {k}, and there are only {who} "
            "of them here" if who < SOME else
            f"most of it is gone if every value counts once for each {k}"))
    mostly_there = np.isclose([e.pile, *e.place], at, rtol=1e-6).tolist() in (
        [True, True, False], [True, True, True], [False, True, True])
    where = "at" if mostly_there else {
        "below": "just below", "above": "just above", "both sides": "around"}[e.side]
    headline = _title(t, f"{capitalized(rows)} pile up {where} {r.key} = {cut_words(r, t)}",
                      f"pile of {rows} at {r.key} = {cut_words(r, t)}")
    eff = Effect(e.excess, e.se, e.ci, e.usual, e.rows, bandwidth=(e.window[1] - e.window[0]) / 2)
    low, high = map(_more_rows, e.ci)
    told = Told("", "", "", low, high, " to ".join(_whole(q, "+") for q in e.ci))
    sentence = _answer(
        t, eff, told, f"{counted}. That is {e.share:.1%} of all {rows} more than expected.",
        _rows_there(e, rows), "pile")
    assumption = (
        f"{capitalized(rows)} pile up at a limit when somebody gains from staying on one side of "
        "it. They also do where values are rounded or come in standard sizes.")
    return Finding(
        t, eff, checks, grade_of(checks, comparison=True), headline, sentence, assumption,
        evidence={"pile": dict(column=r.key, threshold=at, edges=e.edges, observed=e.observed,
                               expected=e.expected, window=e.window),
                  "one side": not mostly_there and e.side != "both sides"})


def _is_time(table: ColumnTable, late: Variable) -> bool:
    """Do the two values of this column stand for two periods? Its values or its name say so, or
    the table has dates. Where every unit was seen under both values, a name that is only "after"
    may also be that of the second of two settings."""
    if late.transform == "ended" or table.of_kind("time"):
        return True
    named = name_words(late.source) - {"after", "post", "later"}
    return bool(late.after) and (
        late.key != late.source or bool(named) or table.pairs is None)


_DAY = re.compile(r"(\d\d? )?[A-Z][a-z]{2} \d{4}")  # Nov 1992, 15 Nov 1992


def _later(late: Variable, timed: bool = True) -> str:
    """The second of two periods in words: "in 1981", "in year 2", "in Nov 1992", "at time 2",
    "afterwards". Of two settings: "where examples = yes". Of what may be either: "afterwards
    (after = yes)"."""
    level = late.key.partition(" = ")[2]
    if timed and _DAY.fullmatch(level):
        return f"{'on' if level[0].isdigit() else 'in'} {level}"
    if timed and level[:1].isdigit():
        if name_words(late.source) & {"year", "yr"} and int(re.match(r"\d+", level)[0]) > 31:
            return f"in {level}"
        return f"{'at' if late.source == 'time' else 'in'} {late.source} {level}"
    if late.after or late.transform == "ended":
        return "afterwards" if timed else f"afterwards ({settings(late)[1]})"
    return f"where {settings(late)[1]}"


def _held_fixed(y, a, on, known, alike: list[Variable]) -> Check:
    """Is the change still there among rows that are alike in everything else?

    What explains it may have changed for the same rows itself: that can be the reason (a
    benefit was raised), or another kind of rows. No table tells which, so the check stays open."""
    rows = known & np.all([np.isfinite(x.values) for x in alike], axis=0)
    base = np.c_[np.ones(rows.sum()), a[rows], on[rows], a[rows] * on[rows]]

    def left(fixed: list[Variable]) -> float:
        more = np.c_[base, *[(x.values[rows] - x.values[rows].mean()) for x in fixed]]
        return _over(*(float(np.linalg.lstsq(m, y[rows], rcond=None)[0][3]) for m in (more, base)))

    ratio, k = left(alike), len(alike)
    if ratio <= 0.4:
        worst = min(alike, key=lambda x: left([x]))
        if left([worst]) <= 0.4 and two_periods(worst.values, a, on).p_value <= 0.01:
            return Check("other variables", None, f"mostly gone when {worst.key} is held fixed, "
                         "but that changed for the same rows: it may be the reason")
    return _verdict("other variables", ratio, ratio > 0.4,
                    f"remains when {k} other variables are held fixed",
                    f"mostly gone when {k} other variables are held fixed", "")


def same_start(v: Variable, start: tuple[float, tuple[float, float]] | None, estimate: float,
               means: np.ndarray, rows_are: str) -> tuple[list[Check], str]:
    """Who is low by chance comes back by itself, with or without help. If help goes to those who
    are low, the change alone tells too much. Of units that started at the same level it tells too
    little if the groups really differ. So both have to say that something happened.

    ``start``: the change among units that started alike, with its interval; ``means``: the others
    before and after, and the group before and after. The check and, where less is left, a sentence.
    """
    if start is None:
        return [], ""
    b, ci = start
    way, level = np.sign(estimate), float(means[1, 1])
    size, interval = _change(v, Effect(b, float("nan"), ci, level - b, level))
    there = (way * np.array(ci) > 0).all()
    gone = not there and way * b <= 0.4 * abs(estimate)
    low = means[1, 0] < means[0, 0]
    which = "lower" if low else "higher"
    less = "" if way * b >= 0.75 * abs(estimate) else (
        f" Compared with {rows_are} that started at the same level it is {size}: some of the "
        f"change may be that who was {'low' if low else 'high'} by chance comes back by itself.")
    return [Check(
        SAME_START, True if there else False if gone else None,
        f"also compared with {rows_are} that started at the same level: {size} (95% interval "
        f"{interval})" if there else
        f"mostly gone next to {rows_are} that started at the same level ({size}; 95% interval "
        f"{interval}). The group started {which}, and who is {which} by chance comes back by itself"
        if gone else f"unclear next to {rows_are} that started at the same level: {size} (95% "
        f"interval {interval})", decisive=True)], less


def _who_moved(means: np.ndarray, jump: str, there: str) -> str:
    """The headline for two groups, before and after. A group that stays as it was, or moves the
    other way, has no drop because the others rise."""
    rest, own = means[:, 1] - means[:, 0]
    if not np.isfinite(own - rest) or own * (own - rest) >= 0.25 * (own - rest) ** 2:
        return f"A {jump} {there}, compared with the others"
    others = "rise" if rest > 0 else "drop"
    if own * rest >= 0.25 * (own - rest) ** 2:
        return f"A smaller {others} {there} than for the others"
    return f"No {others} {there}, unlike for the others"


def _waves(table: ColumnTable, t: Test) -> Finding:
    """Two groups before and after: did one change by more than the other?"""
    v, late, g = table[t.target], table[t.running], table[t.group]
    y, a, on = v.values, late.values, g.values
    towns = table.made_of(g, late)
    e = two_periods(y, a, on, table.pairs, towns)
    others = e.others  # one town among many: how much did every other town change?
    if others.size < 3:
        rivals = [two_periods(y, a, o.values, table.pairs, table.made_of(o, late))
                  for o in table.of_kind("binary")  # the same comparison for every other group
                  if o.transform in ("flag", "level") and o.key not in table.products
                  and o.source not in (v.source, late.source, g.source)]
        others = np.array([r.estimate / r.se * e.se for r in rivals if np.isfinite(r.p_value)])
    p = float((1 + (np.abs(others) >= abs(e.estimate)).sum()) / (others.size + 1)) \
        if others.size >= 3 else float("nan")
    known = np.isfinite(y) & np.isfinite(a) & np.isfinite(on)
    categories, own = {k: c for k, c in table.categories.items()
                       if k not in (v.source, g.source)}, _against(table, g)
    if own is not None:
        categories[g.source] = own
    drop = drop_groups(lambda keep: two_periods(
        np.where(keep, y, np.nan), a, on, table.pairs, towns).estimate, known, categories)
    alike = [x for x in table.of_kind("numeric") if x.source not in (v.source, g.source)
             and x.key not in table.products and np.isfinite(x.values[known]).mean() > 0.9]
    rows_are, timed = table.rows_are, _is_time(table, late)
    same, less = same_start(v, from_the_same_start(y, a, on, table.pairs), e.estimate, e.means,
                            rows_are)
    if not same:
        same = [_held_fixed(y, a, on, known, alike) if alike and table.pairs is None else Check(
            "other variables", None, "no other variables to hold fixed")]
    checks = [
        Check("parallel before", None, "only two periods: nobody can see whether the groups moved "
              "in parallel before" if timed else "only two settings: nobody can see whether the "
              "groups would have changed alike"),
        replace(_placebo(p, others.size, "groups"), decisive=e.others.size >= 3),
        _one_group(drop, e),
        *same,
        _size(e.ci),
        *_in_percent(v, e.estimate, lambda z: two_periods(
            z, a, on, table.pairs, towns).estimate),
    ]
    m = e.means
    eff = Effect(e.estimate, e.se, e.ci, float(m[1, 1] - e.estimate), float(m[1, 1]))
    told, when = _told(v, eff), _later(late, timed)
    seen = f"{capitalized(when)}, {_average(v, rows_are)} for {g.key} is {told.right}"
    there = f"in {_the(v, rows_are)} for {who(g)} {when}"
    return Finding(
        t, eff, checks, grade_of(checks, comparison=False),
        _title(t, _who_moved(m, _jump(eff, told), there),
               f"jump {there}, compared with the others"),
        _answer(t, eff, told, f"{seen} instead of {told.the_left} that the change among the "
                f"others implies{told.both}.{less}",
                f"{seen}, and the change among the others implies {told.left}", "jump"),
        f"{CAUSAL} {who(g)} and the others would otherwise have changed alike, which "
        f"two {'periods' if timed else 'settings'} cannot show." + (
            "" if late.after or late.transform == "ended" or table.of_kind("time") else
            f" {late.key} is taken for the later period."),
        comparison=False,
        evidence={"placebo": others, "waves": e,
                  "settings": ("before", "after") if timed else settings(late)})


def _trial(table: ColumnTable, t: Test, rng: np.random.Generator) -> Finding:
    """One setting of an assigned column against another."""
    v, arms = table[t.target], table.arms[t.running]
    y, on, ids = v.values, arms.on.values, arms.blocks if arms.block else arms.wholes

    def effect(values: np.ndarray, draws: int = 0) -> Contrast:
        return compare(values, on, rng, block=arms.blocks, cluster=arms.wholes, draws=draws)

    c = effect(y, 499)
    known = np.isfinite(y) & np.isfinite(on) & (True if ids is None else ids >= 0)
    rows = np.flatnonzero(known)

    def part(mask: np.ndarray) -> Contrast:
        some = np.full(table.n, np.nan)
        some[rows[mask]] = y[rows[mask]]
        return effect(some)

    some = Halves(on[known], rows if ids is None else ids[known], rng)
    for find, test in some:
        a, b = part(find), part(test)
        if np.isfinite(a.estimate) and np.isfinite(b.estimate):
            some.seen.append((0.0, np.sign(a.estimate), b.estimate, b.p_value))
    held = summarise_halves(some.seen, some.drawn)

    def left(keep: np.ndarray) -> float:
        some = effect(np.where(keep, y, np.nan))
        return 0.0 if some.reason in CONSTANT else some.estimate

    drop = drop_groups(left, known, {
        k: labels for k, labels in table.categories.items()
        if k not in (v.source, arms.column, arms.block, arms.whole)})
    alone = without_one(c)
    who_is = arms.block or arms.whole or "row"
    single = _one_group(drop) if drop.stable is False and drop.n_checked else _verdict(
        ONE_GROUP, alone, alone > 0.4,
        f"remains without any one {who_is}" + (
            f" and without any one of {drop.n_checked} groups" if drop.n_checked else ""),
        f"mostly gone without one {who_is}", "nothing to leave out")
    checks = [
        _placebo(c.p_value, c.placebo.size, "assignments", c.as_clear) if c.placebo.size else
        _verdict("placebo assignments", c.p_value, c.p_value <= 0.10,
                 f"larger than chance explains (p = {c.p_value:.2g} from a t-test: with so many "
                 "rows nothing is drawn again)",
                 f"no larger than chance explains (p = {c.p_value:.2g} from a t-test: that far "
                 "from clear nothing is drawn again)", "too few rows for a t-test"),
        _held_out(held),
        single,
        _alike(table, arms, v, rng),
        _missing(v, effect(np.isfinite(y).astype(float))),
        _size(c.ci),
    ]
    eff = Effect(c.estimate, c.se, c.ci, *c.means)
    rows_are, way = table.rows_are, "rise" if c.estimate > 0 else "fall"
    told = _told(v, eff)
    versus = f" instead of {arms.other}" if arms.other else ""
    no, yes = settings(arms.on, arms.other)
    seen = f"{_average(v, rows_are)} is {told.right} for {yes}"
    here = f"in {_the(v, rows_are)} from {arms.on.key}{versus}"
    named = f"{arms.column} was named as assigned by the caller (--assigned)"
    if c.paired:
        d = c.differences * np.sign(c.estimate)
        more = "higher" if c.estimate > 0 else "lower"
        itself = f"Each {arms.block} is compared with itself: {seen}"
        sentence = _answer(
            t, eff, told, f"{itself} instead of {told.left} for {no}{told.both}. It is {more} for "
            f"{(d > 0).sum()} of {c.units}.",
            f"{itself} and {told.left} for {no}", "change")
        assumption = (f"This is causal if the two differ in nothing but {arms.column}. No table "
                      f"can show that: {named}.")
    else:
        among = f"{c.counts[1]:,} {rows_are} against {c.counts[0]:,}"
        if arms.whole:
            among = (f"all {rows_are} of a {arms.whole} had the same setting, so {c.units} of "
                     "these are compared")
        elif arms.block:
            among += f", always within the same {arms.block}"
        sentence = _answer(
            t, eff, told, f"{capitalized(seen)} instead of {told.left} for {no}{told.both}: "
            f"{among}.",
            f"{capitalized(seen)} and {told.left} for {no} ({among})", "change")
        assumption = (f"{CAUSAL} {arms.column} was drawn by lot, or as good as that. No table can "
                      f"show it: {named}. If {v.source} was fixed before, it is no effect, but an "
                      "uneven draw.")
    return Finding(t, eff, checks, grade_of(checks, comparison=True),
                   _title(t, f"A {way} {here}", f"change {here}"), sentence, assumption,
                   evidence={"placebo": c.placebo, "trial": c, "arms": arms,
                             "beside": ("drawn again at random", "The same difference by luck")
                             if c.placebo.size else ("", "Difference and its 95% interval")})


def _alike(table: ColumnTable, arms: Arms, v: Variable, rng: np.random.Generator) -> Check:
    """After a fair draw both groups are alike in what the treatment does not touch."""
    name = "other columns"
    if arms.block:
        return Check(name, None, f"the same {arms.block} on both sides: nothing about it differs")
    best: dict[str, float] = {}
    for o in table.of_kind("numeric", "binary"):
        if o.outcome and o.source not in (v.source, arms.column, arms.whole):
            p = compare(o.values, arms.on.values, rng, cluster=arms.wholes, draws=0).p_value
            if np.isfinite(p):
                best[o.source] = min(p, best.get(o.source, 1.0))
    k, differ = len(best), sum(p <= 0.01 for p in best.values())
    return _verdict(
        name, float(differ) if k >= 3 else None, differ <= max(1, 0.25 * k),
        f"{k - differ} of {k} other columns are alike in both groups",
        f"{differ} of {k} other columns differ as well: the treatment changes a lot, or the two "
        "groups were different before it", "too few other columns to compare the two groups")


def _missing(v: Variable, c: Contrast) -> Check:
    """Do more values go missing under one setting? Then the rest is no longer a fair draw."""
    name = "missing values"
    if v.transform == "reported":
        return Check(name, None, "this is about missing values itself")
    lost = np.isfinite(c.p_value) and c.p_value <= 0.01 and abs(c.estimate) > 0.02
    return Check(name, not lost, f"{100 * abs(c.estimate):.0f} percentage points more values are "
                 f"missing under one of the settings (p = {c.p_value:.2g})" if lost else
                 "no more values are missing under one setting than under the other")


def policy_words(v: Variable) -> tuple[str, str]:
    """(name, verb): "indoor ban", "switches on". A limit that moves: "minage", "rises". More than
    one thing: "sanctions", "switch on"."""
    what, verb = (v.source, v.key.removeprefix(f"{v.source} ")) if v.key in (
        f"{v.source} rises", f"{v.source} falls") else (
        v.level or v.key, "ends") if v.transform == "ended" else (v.key, "switches on")
    return what, {"switches on": "switch on"}.get(verb, verb[:-1]) if are_many(what) else verb


def settings(v: Variable, other: str = "") -> tuple[str, str]:
    """The two settings of a yes/no column: "effort = low" and "effort = high", "treat = no" and
    "treat = yes". ``other`` names the first one, if somebody has chosen it among several."""
    if v.key.startswith(f"{v.source} = "):
        return f"{v.source} = {other}" if other else f"another {v.source}", v.key
    return f"{v.key} = no", f"{v.key} = yes"


def same_place(column: str, n: int) -> str:
    """"in the same state", but for a trait with two values "with the same value of urban"."""
    return f"in the same {column}" if n > 2 else f"with the same value of {column}"


def _until(r: Variable, times: np.ndarray, end: float) -> str:
    """When a rule was last in force, if ``end`` is the first period without it: the quarter that
    begins in April lasts until June. A year stands for all of its days."""
    last = float(times[times < end][-1])
    if r.transform != "date":
        return r.show(last)
    return r.show(min(end, last + float(np.median(np.diff(times)))) - 1 / 365)


def _at_times(r: Variable, e: AdoptionEffect, most: int = 3) -> str:
    """When a policy that comes and goes was in force: the stretches that most units share. One
    with half of its time in common is the same: a missing row moves its ends."""
    times, shared = e.trajectories["time"], {}
    during = {(a, b): (times >= a) & (times < b) for a, b, _ in e.stretches}
    for a, b, units in e.stretches[np.argsort(-e.stretches[:, 2], kind="stable")]:
        same = next((q for q in shared if 2 * (during[q] & during[a, b]).sum()
                     >= (during[q] | during[a, b]).sum()), (a, b))
        shared[same] = shared.get(same, 0) + units
    known = sorted(shared, key=shared.get, reverse=True)[:most]
    if sum(shared[q] for q in known) < 0.8 * sum(shared.values()):
        return "at different times"
    said = []
    for a, b in sorted(q for q in known if shared[q] > 0.1 * e.n_treated):
        last = r.show(a) if np.isinf(b) else _until(r, times, float(b))
        said.append(f"from {r.show(a)} on" if np.isinf(b) else f"until {last}" if a == times[0]
                    else f"in {last}" if last == r.show(a) else f"from {r.show(a)} to {last}")
    return " and ".join([", ".join(said[:-1]), said[-1]] if said[1:] else said)


def _no_single_unit(e: AdoptionEffect | DoseEffect, ids: np.ndarray, names: np.ndarray,
                    mine: str = "adopting units") -> Check:
    """Does the effect of a policy remain without each unit, with the policy or without it?

    One unit without the policy that falls at the right moment makes an effect as well."""
    left = {u: _over(estimate, e.estimate) for u, estimate in e.without.items()}
    worst = min(left, key=lambda u: np.nan_to_num(left[u], nan=-np.inf))
    name = next((q for q in names[ids == worst] if q is not None), None)
    whose = mine if worst in e.trajectories["treated_units"] else "units they are compared with"
    who = f"one of the {whose}" if name is None else f"{name}, one of the {whose}"
    if np.isnan(left[worst]):
        return Check(ONE_GROUP, False, f"nothing is left to compare with without {who}")
    if left[worst] <= 0.4:
        return Check(ONE_GROUP, False, f"mostly gone without {who}")
    if e.n_treated == 1:
        did = "adopts" if mine == "adopting units" else mine.removeprefix("units that ")
        return Check(ONE_GROUP, None, f"only one unit {did}")
    others = f" and {e.n_control} others" if e.n_control else ""
    return Check(ONE_GROUP, True, f"remains without any one of {e.n_treated} {mine}{others}")


def with_other_laws(table: ColumnTable, t: Test, r: Variable) -> str:
    """Which other laws the same units got, and that their effect is no part of this one."""
    step, said = "year" if r.key.lower() in ("year", "yr") else "period", []
    for other, n, most in t.laws_out:
        law = table[other]
        what = " ".join(policy_words(law)) if law.kind == "binary" else f"{other} changes"
        said.append(f"{what} in {n} of these units as well, at most {most} "
                    f"{step}{'s' if most != 1 else ''} earlier or later")
    return f" {capitalized(', and '.join(said))}: what that did is taken out here." if said else ""


def _period(r: Variable, e: AdoptionEffect) -> str:
    """What one period of a panel is called: year, month."""
    return step_name(float(np.median(np.diff(e.trajectories["time"]))), r)


def _in_part(size: tuple[float, float], level: float) -> Effect:
    """What a policy does in some of the periods, in which the average outcome is ``level``."""
    estimate, se = size
    return Effect(estimate, se, (estimate - 1.96 * se, estimate + 1.96 * se), level - estimate,
                  level)


def _policy(table: ColumnTable, t: Test, r: Variable, rng: np.random.Generator) -> Finding:
    """A yes/no column switches on, or off, for some units."""
    v, policy = table[t.target], table[t.group]
    ids, place = table.units[t.unit], None if t.within is None else table.units[t.within]
    e, known = t.adoption, ids >= 0
    if e is None:
        e = adoption_effect(*(x[known] for x in (ids, r.values, policy.values, v.values)), rng,
                            place=None if place is None else place[known], spells=True)
    if e.reason is not None:
        raise TooLittle(e.reason)
    end, n = e.trajectories["end"], e.n_treated + e.n_control
    often = len(e.stretches) > 0  # it comes and goes
    passing = end.size >= 0.2 * e.n_treated and (often or end.size >= 0.8 * (
        e.trajectories["adoption"] < e.trajectories["time"][-1]).sum())  # others just began
    larger = int((np.abs(e.placebo) >= abs(e.estimate) * (1 - 1e-9)).sum())
    lowest = f"; with {n} units p cannot be lower than {e.smallest_p:.2g}" \
        if e.smallest_p > CLEAR else ""
    path_k, path_gap = e.path["event_time"], e.path["gap"]
    before = path_gap[path_k < 0]
    adopters = "adopting units" if e.n_control else "early adopters"
    start, later, period = e.start[0], e.later[0], _period(r, e)
    differ, fades = e.differ_p <= 0.05, e.fades
    parts = [_in_part(*x) for x in zip((e.start, e.later), e.levels, strict=True)]
    checks = [
        parallel_before(
            e.pretrend_p, f"{adopters} were not already drifting away (p = {e.pretrend_p:.2g})",
            f"{adopters} were already drifting away before (p = {e.pretrend_p:.2g})"),
        _placebo(e.p_value, e.placebo.size, "assignments", larger, lowest),
        _no_single_unit(e, ids, table.labels(t.unit)),
        quiet_before(before, e.estimate),
        _size(parts[0].ci if fades else e.ci),
    ]
    if often or np.isfinite(e.left):
        ends = "after each end" if often else "after the end"
        checks.append(replace(_verdict(
            "back after each end" if often else "gone afterwards", e.left, e.left < 0.5,
            f"{ends} {max(100 * e.left, 0):.0f}% of the change is left",
            f"{ends} {100 * e.left:.0f}% of the change is still there: something that stays "
            "explains it as well",
            "no unit was seen before its first start and again after an end"), needed=often))
    if np.isfinite(later) or not passing:
        stays = "about as large as in it" if not differ else "larger" if (
            later * np.sign(start) > abs(start)) else "smaller, but at least half of it is left"
        checks.append(_verdict(
            "lasts", e.differ_p, not fades,
            f"after the first {period} the change is {stays} (p = {e.differ_p:.2g} for a "
            "difference)",
            f"after the first {period} {max(100 * later / start, 0) if start else 0:.0f}% of the "
            f"change is left (p = {e.differ_p:.2g} for a difference)",
            f"no unit was seen for more than one {period} with it"))
    after = e.trajectories["time"] >= e.trajectories["adoption"][0]
    if passing:
        after &= e.trajectories["time"] < end[-1]
    actual = e.level if often else float(np.nanmean(e.trajectories["treated"][after]))
    eff = Effect(e.estimate, e.se, e.ci, actual - e.estimate, actual)
    if fades:  # an average of a year with an effect and of years without one is neither
        eff = parts[0]
    told, way = _told(v, eff), "rise" if e.estimate > 0 else "fall"
    first = r.show(float(e.trajectories["adoption"][0]))
    rows = table.rows_are
    what, turns = policy_words(policy)
    others = "it" if t.within is None else (
        f"it {same_place(t.within, np.unique(place[place >= 0]).size)}")
    when, then, times_of_it = f"once {what} {turns}", "Afterwards", _at_times(r, e) if often else ""
    where = f"{turns} in {e.n_treated} of {n} units ({t.unit}), first in {first}"
    if passing:
        state = "suspended" if policy.transform == "ended" else "in force"
        times, same = e.trajectories["time"], np.unique(e.trajectories["adoption"]).size == 1
        to = _until(r, times, float(end[-1]))
        span = f"for a while, first in {first}" if not same or end[0] != end[-1] else (
            f"in {first}" if to == first else f"from {first} to {to}")
        state = f"{'are' if are_many(what) else 'is'} {state}"
        when = f"while {what} {state}"
        then = "During these times" if often else "During that time"
        where = f"{state} in {e.n_treated} of {n} units ({t.unit}) {times_of_it or span}"
    if e.repeated and (e.repeated < e.n_treated or "different" in times_of_it):
        where += f", and more than once in {e.repeated} of them"
    average, where = _average(v, rows), f"{name_first(what)} {where}."
    headline = _title(t, f"A {way} in {_the(v, rows)} {when}", f"change in {_the(v, rows)} {when}")
    levels = f"{average} there is {told.right}, and the units without {others} imply {told.left}"
    much = (f"{average} is {told.size} there {than(told.size)} the units without {others} imply"
            + ("" if told.rough else f" (95% interval {told.interval})"))
    if fades:
        then = f"In the first {period}"
        headline = _title(t, f"A {way} in {_the(v, rows)} in the first {period} "
                          f"{when if passing else f'after {what} {turns}'}, and not later",
                          f"change in {_the(v, rows)} {when}")
    ages = [_told(v, q) for q in parts] if differ else []
    if differ and told.size and all(q.size for q in ages):
        then = f"In the first {period}"
        much = (f"{average} is {ages[0].size} there {than(ages[0].size)} the units without "
                f"{others} imply (95% interval {ages[0].interval}), and later {ages[1].size} "
                f"({ages[1].interval})")
    sentence = _answer(t, eff, told, f"{where} {then} {much if told.size else levels}.",
                       f"{capitalized(when)}, {levels}", "change")
    if not t.clear:  # the answer comes first
        sentence += f" {where}"
    sentence += with_other_laws(table, t, r)
    least = e.smallest_p
    if least > t.level or 0.01 < least and e.p_value < 1.5 * least:
        sentence += (f" With so few units p cannot fall below 1/{1 / least:.0f}, however large the "
                     "change is.")
    seen = np.unique(ids[(ids >= 0) & np.isfinite(r.values) & np.isfinite(policy.values)
                         & np.isfinite(v.values)]).size
    sentence += _left_out(seen - n, seen, f"units ({t.unit})", "no before and after can be "
                          "compared there")
    lasts = ", and if nothing of its effect is left once it has ended" if often else ""
    return Finding(t, eff, checks, grade_of(checks, comparison=True), headline, sentence,
                   f"{CAUSAL} the adopting units would otherwise have moved in parallel with the "
                   f"others{lasts}.",
                   evidence={"placebo": e.placebo, "adoption": e})
