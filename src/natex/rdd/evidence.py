"""What speaks for and against a cutoff, what moved there, and the verdict in words.

``natex.rdd.search`` says where a treatment switches. Here that place is frozen, and one
question is asked at a time, each with all rows that have the values it needs:

1. Is it a cutoff at all, or only a steep part of a smooth curve?
2. Could rows have chosen their side? Then their number jumps, too.
3. Could the running variable be a result of the treatment? Asked only when nobody
   declared that it was measured before.
4. Does anything that was fixed before the treatment jump, too?
5. By how much does each outcome jump?

Only 1 to 4 decide whether the design is usable. A column that merely changes at the
cutoff is listed and decides nothing: it may be an effect of the treatment, and a larger
effect must never make a design less credible.
"""

from __future__ import annotations

import shlex
from dataclasses import asdict, dataclass, field, replace

import numpy as np
import pandas as pd
from scipy import stats

from natex.data.parse import dates_to_decimal_years, decimal_year_to_date
from natex.estimate.held import as_numbers
from natex.estimate.local2sls import OutcomeJump, outcome_jump, unmeasured
from natex.rdd.roles import numbers_rows, one_measure, steady
from natex.rdd.search import ALPHA, MIN_SIDE, MOST_ROWS, Boundary, plane
from natex.sweep.columns import format_number
from natex.sweep.designs import benjamini_hochberg
from natex.sweep.findings import round_number_in
from natex.validate.density import RowJump, heaps, lattice_step, row_jump, stretches
from natex.validate.placebo import _holm, covariate_jump
from natex.words import all_of, value_text

STRONG = 10**0.5  # t-statistic of the treatment jump; below it effects are unreliable
TELLING = 60  # fewer rows (or units) cannot tell a running variable from a result
RANK = {"credible": 0, "design": 1, "inconclusive": 2, "null": 3}


@dataclass
class Design:
    """One place where one treatment switches, with everything that is known about it."""

    treatment: str
    boundary: Boundary
    where: str  # "score = 70"
    cutoff: float  # in the units of the column; NaN when several variables define the place
    interval: tuple[float, float]
    yes_no: bool  # the treatment is 0/1, so its levels are shares
    n_rows: int
    n_rows_lost: int  # rows of the table without treatment or running variable
    sorting: RowJump
    doubt: str | None  # why the running variable may be a result of the treatment
    balance: dict[str, dict]  # column fixed before the treatment -> p_value, p_corrected | reason
    rule: str | None = None  # the place of a rule that decides the treatment everywhere
    follows: str | None = None  # why this place only repeats a better one of the same treatment
    known_first: bool = False  # the running variables are declared as older than the treatment
    outcomes: list[OutcomeJump] = field(default_factory=list)
    also_changes: list[dict] = field(default_factory=list)  # column, p_value, p_corrected
    status: str = ""
    reason: str = ""

    @property
    def running(self) -> list[str]:
        return [v.key for v in self.boundary.running]

    def to_dict(self) -> dict:
        b, s = self.boundary, self.sorting
        return {
            "treatment": self.treatment, "running": self.running, "where": self.where,
            "cutoff": self.cutoff, "cutoff_low": self.interval[0], "cutoff_high": self.interval[1],
            "rule": b.rule, "treated_below": b.below, "treated_above": b.above,
            "first_stage_t": b.first_stage_t, "p_value": b.p_value,
            "p_corrected": b.p_corrected, "p_sharp": b.p_sharp,
            "p_sharp_corrected": b.p_sharp_corrected, "llr": b.llr,
            "n_rows": self.n_rows, "n_rows_lost": self.n_rows_lost,
            "status": self.status, "reason": self.reason,
            "checks": {
                "sorting": {"passed": s.passed, "p_value": s.p_value, "ratio": s.ratio,
                            "low": s.low, "high": s.high, "note": s.note},
                "running_variable_may_be_a_result": self.doubt,
                "fixed_before": self.balance,
            },
            "outcomes": [{k: v for k, v in asdict(o).items() if k not in ("lines", "taken_out")}
                         | {"moved": o.moved} for o in self.outcomes],
            "also_changes": self.also_changes,
        }


# ---------------------------------------------------------------------------------------
# questions
# ---------------------------------------------------------------------------------------


def _apart(x: np.ndarray, c: float) -> bool:
    """Could these be two groups of rows that only touch at the cutoff?

    That is how an outcome looks that separates the treated from the untreated rows: the ends
    of both groups lie there, so rows are rarer than at the most common value of either group.
    A running variable has to show, with 95% confidence, that they are at least half as common.
    Evenly spread values can with about 150 rows, bell-shaped ones with fewer. An empty stretch
    far longer than the steps next to it says the same.
    """
    values = np.unique(x)
    i = int(np.searchsorted(values, c))
    for k in (5, 10, 20):
        if k < min(i, values.size - i):
            reach = max(values[i - 1] - values[i - 1 - k], values[i + k] - values[i])
            if (reach / (reach + values[i] - values[i - 1])) ** k <= 0.003:
                return True
    sides = x[x < c], x[x >= c]
    spread = [min(v.std(ddof=1), np.subtract(*np.quantile(v, [0.75, 0.25])) / 1.349 or np.inf)
              for v in sides]
    width = 1.35 * np.sqrt(np.average(np.square(spread), weights=[v.size for v in sides]))
    width = max(width * x.size**-0.2, (lattice_step(x) or 0) / 2)
    common = stats.gaussian_kde(x, width / x.std(ddof=1))
    here = max(common([(values[i - 1] + values[i]) / 2])[0], 1e-300)
    at = np.quantile(x, np.linspace(0, 1, 201))
    most = min(max(here, common(at[part]).max()) for part in (at < c, at >= c))
    error = np.sqrt((1 / here + 1 / most) / (2 * np.sqrt(np.pi) * x.size * width))
    return bool(np.log(here / most) - stats.norm.ppf(0.95) * error < np.log(0.5))


def _counted(b: Boundary) -> tuple[np.ndarray, float]:
    """(positions, cutoff) for counting rows.

    A value where both kinds of rows meet stays in, because nobody has to know their side.
    Amounts that are often given in round numbers are counted on the scale on which these
    numbers are round, not on a logarithmic one.
    """
    x, c = b.position if b.mixed is None else np.where(b.mixed, b.cutoff, b.position), b.cutoff
    if len(b.running) == 1 and b.running[0].transform == "log10":
        amounts = 10.0**x
        if heaps(amounts[np.isfinite(amounts)]) is not None:
            return amounts, 10.0**c
    return x, c


def _sorted_anyway(z: np.ndarray, side: np.ndarray, rng: np.random.Generator) -> bool:
    """Would a straight boundary also sort two bell-shaped groups that have the averages and
    spreads of the two sides, in more than 5% of draws?

    It would, if the sides are two groups that differ in many columns, like the blood values of
    sick and healthy people. It hardly ever would, if they are one crowd cut in two by a rule,
    because bell-shaped groups in their place overlap.
    """
    z = z[:, np.ptp(z, axis=0) > 0]
    z = z / z.std(axis=0)
    part = min(1.0, MOST_ROWS / side.size)  # fewer rows are only easier to sort
    groups = [(g.mean(axis=0), np.cov(g.T), max(MIN_SIDE, round(part * len(g))))
              for g in (z[~side], z[side])]
    above = np.repeat([0.0, 1.0], [size for *_, size in groups])
    count = 0
    for _ in range(99):
        drawn = np.vstack([rng.multivariate_normal(*g, method="eigh") for g in groups])
        count += plane((drawn - drawn.mean(axis=0)) / drawn.std(axis=0), above) is not None
        if (1 + count) / 100 > ALPHA:
            return True
    return False


def _maybe_a_result(
    b: Boundary, jump: RowJump, unit: np.ndarray | None, rng: np.random.Generator,
) -> str | None:
    """Would the data look like this if the treatment had moved the running variable?

    Three signs. The variable numbers the rows, which a file sorted by treatment does. Treated
    and untreated rows are pushed apart, so that few rows are left near
    the cutoff. Or the number of rows jumps: if the running variable were a result of a
    treatment given at random, a treated share that jumps from a to b could only come from
    one of the two groups starting or ending there, which changes the number of rows by
    (1 - a) / (1 - b) or a / b. Only a number of rows that clearly does neither, or a rule
    without exceptions, shows that the variable came first.

    A rule in several columns needs another question. Its boundary was drawn where the rows
    left room for it, which says nothing about how common rows are there. The question is
    asked about all columns among which the rule could choose.
    """
    if any(numbers_rows(v.values) for v in b.running):
        return "it numbers the rows in their order, as in a file that was sorted by the treatment"
    x, c = _counted(b)
    still = steady(x, unit)
    rows = np.arange(x.size)
    if still is not None:  # ten rows of a firm that hardly moves are one row
        x, rows = still, np.unique(np.where(np.isfinite(still), unit, -1), return_index=True)[1]
    rows = rows[np.isfinite(x[rows])]
    if b.rule and len(b.running) > 1:
        z = np.stack([v.values[rows] for v in b.offered or b.running], axis=1)
        full = np.isfinite(z).all(axis=1)
        return ("two groups that merely differ as much in these columns could be sorted without "
                "exception, too") if _sorted_anyway(z[full], x[rows][full] >= c, rng) else None
    x = stretches(x[rows], c)
    if x.size < TELLING:
        return (
            f"{x.size} {'rows' if still is None else 'units'} are too few to tell which came first"
        )
    if _apart(x, c):
        return "rows seem to be rarer at the cutoff than on both sides of it"
    if b.rule:
        return None  # a result would overlap between treated and untreated rows
    if not np.isfinite(jump.low):
        return "too few rows can be counted there to tell which came first"
    a, z = b.below, b.above
    for expected in ((1 - a) / (1 - z) if z < 1 else np.inf, a / z if z > 0 else np.inf):
        if jump.low <= expected <= jump.high:
            return "the number of rows at the cutoff fits that as well"
    return None


def examine(
    frame: pd.DataFrame, treatment: str, b: Boundary, rng: np.random.Generator, *,
    outcomes: list[str], fixed: list[str], others: list[str], first: bool,
    repeats: dict[str, str] | None = None, unit: np.ndarray | None = None,
    rule: str | None = None,
) -> Design:
    """Ask the five questions at one boundary.

    ``fixed`` were declared as fixed before the treatment. They must not jump, and they are held
    constant when the outcomes are compared; ``others`` are only reported.
    ``repeats`` are the treatment or a running variable in other words, with the reason.
    ``first`` says that the running variables are known to be older than the treatment.
    ``rule`` names another place that decides the treatment of every row.
    """
    x, c = b.position, b.cutoff
    t = pd.to_numeric(frame[treatment], errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    where, cutoff, interval = place(b)
    sorting = row_jump(*_counted(b), rng, unit)
    complete = np.isfinite(t) & np.all([np.isfinite(v.values) for v in b.running], axis=0)
    design = Design(
        treatment, b, where, cutoff, interval, set(np.unique(t[np.isfinite(t)])) <= {0.0, 1.0},
        int(np.isfinite(x).sum()), int(len(frame) - complete.sum()), sorting,
        None if first else _maybe_a_result(b, sorting, unit, rng), {}, rule, known_first=first)
    if rule is not None or _no_jump(design):
        return design
    for name in fixed:
        p, reason = covariate_jump(x, frame[name], c, unit)
        design.balance[name] = {"p_value": p} if reason is None else {"p_value": p,
                                                                       "reason": reason}
    for name, p in _holm({k: v["p_value"] for k, v in design.balance.items()}).items():
        design.balance[name]["p_corrected"] = p
    if _objection(design) is None:
        held = as_numbers(frame[fixed]) if fixed else None
        design.outcomes = [
            outcome_jump(name, x, pd.to_numeric(frame[name], errors="coerce")
                         .to_numpy(dtype=float, na_value=np.nan), t, c, unit, held)
            for name in outcomes] + [unmeasured(*r) for r in (repeats or {}).items()]
    p = np.array([covariate_jump(x, frame[name], c, unit)[0] for name in others], dtype=float)
    design.also_changes = [
        {"column": name, "p_value": float(raw), "p_corrected": float(q)}
        for name, raw, q in zip(others, p, benjamini_hochberg(p), strict=True) if q <= ALPHA]
    return design


def _no_jump(d: Design) -> str | None:
    """Why the treatment does not clearly jump at this place."""
    b = d.boundary
    if b.decides:
        return None
    if b.few is not None:
        return f"but {b.few}: too few to tell a cutoff from a slope"
    # no exception among a hundred neighbours is no rule: two groups that lie apart, like the
    # treated and the others along a result of the treatment, do that as well
    if not b.p_sharp_corrected <= ALPHA:
        return (f"but a steep smooth curve describes this as well as a cutoff "
                f"(p = {b.p_sharp_corrected:.2g})")
    if not b.first_stage_t >= STRONG:
        return "but close to the cutoff the two sides differ too little to compare them"
    return None


def _objection(d: Design) -> tuple[str, str] | None:
    """What makes the design unusable: (status, words), or None."""
    several = len(d.running) > 1
    names = _list(d.running) if len(d.running) <= 4 else f"these {len(d.running)} columns"
    if d.rule is not None:
        return "null", f"but {d.rule} alone decides {d.treatment}, without any exception"
    no_jump = _no_jump(d)
    if no_jump is not None:
        return "inconclusive", no_jump
    if d.follows is not None:
        return "null", f"but {d.follows}"
    result = (f"{names} may be results of {d.treatment} instead of its causes" if several else
              f"{names} may be a result of {d.treatment} instead of its cause")
    if d.sorting.passed is False:
        why = "rows may have chosen their side" + (f", or {result}" if d.doubt else "")
        return "null", (f"but the number of rows jumps there, too "
                        f"({format_number(d.sorting.ratio)} just above for each one just below, p "
                        f"= {d.sorting.p_value:.2g}): {why}")
    if d.doubt is not None:
        declare = f"Declare {'them' if several else names} as running variable{'s' * several}"
        if len(d.running) <= 4:
            declare += f" (natex discover --forcing {shlex.quote(','.join(d.running))})"
        return "inconclusive", (f"but {result}: {d.doubt}. {declare} if "
                                f"{'they were' if several else 'it was'} measured before the "
                                "treatment")
    moved = [k for k, v in d.balance.items() if v["p_corrected"] <= ALPHA]
    if moved:
        verb = "jump" if len(moved) > 1 else "jumps"
        return "null", (f"but {_list(moved)}, fixed before the treatment, {verb} there, too "
                        f"(p = {min(d.balance[k]['p_corrected'] for k in moved):.2g}): the two "
                        "sides differ in more than the treatment")
    return None


# ---------------------------------------------------------------------------------------
# verdict and words
# ---------------------------------------------------------------------------------------


def _list(names: list[str]) -> str:
    if len(names) > 4:
        names = [*names[:3], f"{len(names) - 3} more"]
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"


def _first_day(lo: float, hi: float, first: float) -> tuple[str, float]:
    """Where a rule by date of birth begins, in words and in years: on the first of a month
    after ``lo`` and up to ``hi``, else on the day ``first``."""
    day = decimal_year_to_date(first)
    months = pd.date_range(decimal_year_to_date(lo) + pd.Timedelta(days=1),
                           decimal_year_to_date(hi), freq="MS")
    if months.empty:
        return f"{day.day} {day:%b %Y}", first
    month = min(months, key=lambda m: abs(m - day))
    return f"{month:%b %Y}", (
        first if month == day else float(dates_to_decimal_years(pd.Series([month]))[0]))


def place(b: Boundary) -> tuple[str, float, tuple[float, float]]:
    """Where the boundary runs, in words, and for one variable also as a number.

    People set round thresholds, so the roundest number is named that a reader could not
    tell from the estimated position (inside the empty gap, or within 1.5% of the range).
    """
    if len(b.running) == 1:
        v = b.running[0]
        near = 0.015 * float(np.subtract(*np.nanquantile(v.values, [0.99, 0.01])))
        lo = min(max(b.interval[0], b.cutoff - near), b.gap[0])
        hi = max(min(b.interval[1], b.cutoff + near), b.gap[1])
        if v.transform == "date":
            name, c = _first_day(lo, hi, b.gap[1])
            return f"{v.key} = {name}", c, b.interval
        ends = np.array([lo, hi, *b.interval, b.cutoff])
        lo, hi, low, high, c = 10.0**ends if v.transform == "log10" else ends
        c = (float(f"{c:.12g}") if b.mixed is not None
             else round_number_in(float(lo), float(hi), above=True))  # lo is still below it
        return f"{v.key} = {value_text(c)}", c, (float(low), float(high))
    nan = float("nan")
    order = np.argsort(-np.abs(b.normal), kind="stable")  # what matters most comes first
    at = [f"{b.running[i].key} = {b.running[i].show(b.center[i])}" for i in order]
    if abs(b.normal[order[0]]) > 0.97:
        return f"{at[0]}, near {_list(at[1:])}", nan, (nan, nan)
    weight = b.normal / b.scale / (b.normal / b.scale)[order[0]]
    terms = order[np.abs(b.normal[order]) > 0.1]
    shown = terms if terms.size <= 4 else terms[:3]
    line = ""
    for i in shown:
        v, size = b.running[i], format_number(abs(weight[i]))
        line += (f" {'+' if weight[i] > 0 else '-'} {'' if size == '1' else size + ' x '}"
                 + (f"log10({v.key})" if v.transform == "log10" else v.key))
    if shown.size < terms.size:
        line += f" and {terms.size - shown.size} smaller terms"
    total = format_number(float((weight * b.center)[terms].sum()))
    return f"{line.removeprefix(' + ')} = {total}, near {_list(at)}", nan, (nan, nan)


def _level(d: Design, value: float) -> str:
    return f"{100 * value:.0f}%" if d.yes_no else format_number(value)


def _change(o: OutcomeJump, share: bool) -> str:
    scale, unit = (100.0, " percentage points") if share else (1.0, "")
    size = f"{abs(100 * o.estimate):.0f}" if share else format_number(abs(o.estimate))
    side = "higher" if o.estimate > 0 else "lower"
    held = f", with {all_of(list(o.held), 4)} held constant" if o.held else ""
    return (f"{o.outcome} is {size}{unit} {side} just above (95% interval "
            f"{format_number(scale * o.low)} to {format_number(scale * o.high)}{held})")


def _sentence(d: Design, shares: set[str]) -> str:
    b = d.boundary
    below, above = _level(d, b.below), _level(d, b.above)
    verb = "jump" if b.above > b.below else "drop"
    verb = f"{verb}s" if _no_jump(d) is None else f"may {verb}"
    head = (f"{d.treatment} {verb} at {d.where} "
            f"({below} just {'below and' if below == above else f'below, {above} just'} above)")
    objection = _objection(d)
    if objection is not None:
        return f"{head}, {objection[1]}"
    measured = [o for o in d.outcomes if o.reason is None]
    moved = sorted((o for o in measured if o.moved), key=lambda o: o.p_value)
    if moved:
        more = f"; {_list([o.outcome for o in moved[1:]])} also moved" if moved[1:] else ""
        return f"{head}; {_change(moved[0], moved[0].outcome in shares)}{more}"
    if not d.outcomes:
        return f"{head}; there is no outcome column to compare"
    if not measured:
        first = d.outcomes[0]
        return f"{head}; no outcome could be measured there ({first.outcome}: {first.reason})"
    if len(measured) == 1:
        return f"{head}, but no clear effect: {_change(measured[0], measured[0].outcome in shares)}"
    return f"{head}, but none of {len(measured)} measured outcomes clearly moves there"


def _repeats(d: Design, better: Design) -> str | None:
    """Why ``d`` is no second place at which the treatment of ``better`` switches, or None.

    A column that changes where the treatment switches is a result of it, or of the same
    rule. Along such a column the share of treated rows is steep as well, but it decides
    nothing. And a boundary in two variables is found again when a third takes part.
    """
    if not d.known_first:
        p = benjamini_hochberg(np.array([o.p_value for o in better.outcomes], dtype=float))
        results = {o.outcome for o, q in zip(better.outcomes, p, strict=True) if q <= ALPHA}
        results |= {c["column"] for c in better.also_changes}
        for name in d.running:
            if name in results:
                return (f"{name} itself changes at {better.where}, so it is a result of "
                        f"{d.treatment} or of its rule and does not decide about it")
    x, z = d.boundary.position, better.boundary.position
    if len(d.running) > len(better.running) or one_measure(z, x, z >= better.boundary.cutoff):
        both = np.isfinite(x) & np.isfinite(z)
        if both.sum() >= 20:
            same = np.mean((x[both] >= d.boundary.cutoff) == (z[both] >= better.boundary.cutoff))
            if abs(same - 0.5) > 0.4:
                return f"it is the boundary at {better.where} once more"
    return None


def _second_places(designs: list[Design]) -> None:
    """Mark every design that only repeats a better one: of fewer variables, or sharper, or
    along the variable that the rule names and not one in which rows at the cutoff are mixed."""
    kept: list[Design] = []
    for d in sorted((d for d in designs if _objection(d) is None), key=lambda d: (
            len(d.running), not d.boundary.rule, -np.isfinite(d.boundary.position).sum(),
            -d.boundary.first_stage_t)):
        d.follows = next((why for better in kept if better.treatment == d.treatment
                          and (why := _repeats(d, better))), None)
        if d.follows is None:
            kept.append(d)


def conclude(designs: list[Design], frame: pd.DataFrame) -> list[Design]:
    """Correct over all outcomes of all usable designs, decide, and sort the best first."""
    _second_places(designs)
    pairs = [(d, i) for d in designs if d.follows is None for i in range(len(d.outcomes))]
    q = benjamini_hochberg(np.array([d.outcomes[i].p_value for d, i in pairs], dtype=float))
    for (d, i), value in zip(pairs, q, strict=True):
        d.outcomes[i] = replace(d.outcomes[i], p_corrected=float(value))
    shares = {o.outcome for d in designs for o in d.outcomes
              if set(frame[o.outcome].dropna().unique()) <= {0, 1}}
    for d in designs:
        objection = _objection(d)
        moved = d.follows is None and any(o.moved for o in d.outcomes)
        d.status = objection[0] if objection else "credible" if moved else "design"
        d.reason = _sentence(d, shares)

    def order(d: Design) -> tuple:
        b = d.boundary
        nothing_to_see = not any(o.reason is None for o in d.outcomes)
        # the clearest effect speaks first, and a yes/no outcome may be the take-up of a rule
        effect = min(((o.outcome in shares, o.p_value) for o in d.outcomes if o.moved),
                     default=(True, 1.0))
        # an exact rule that moves nothing is often a mere recoding of its running variable
        size = abs(b.above - b.below) if d.yes_no else 0.0
        shadow = (d.rule or d.follows) is not None  # of a better place, which should speak
        return (RANK[d.status], shadow, nothing_to_see, effect, b.rule, -size, b.p_corrected,
                d.where)

    return sorted(designs, key=order)
