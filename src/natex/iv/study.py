"""Everything a table can say about its declared instruments.

An instrument is something that pushes people into a treatment without
touching the outcome in any other way: a lottery for places in a program. If
the lottery moves enrolment, and winners later earn more, the program is the
only explanation left. :func:`study_instruments` asks four questions about
every treatment and every outcome in the table:

1. Do the instruments move the treatment? (first stage, F of at least 10)
2. Do they move the outcome? (the Anderson-Rubin test of "no effect", which is
   right however weak the first stage is; corrected for all pairs tried)
3. Do they also move something they should not? A lottery that is related to
   household size was not drawn blindly, or reaches the outcome another way.
4. Do several instruments tell the same story, and is the story possible? No
   training raises the chance of a job by more than 100 percentage points.

What no table can say is whether the instrument also acts on the outcome
directly. The result therefore states how large such a direct effect would
have to be to leave nothing of the finding.

Years differ in more than the weather. Where a table has a clock and the
instrument varies between rows of the same date, only those are compared.

Instruments and first stages are chosen without looking at any outcome.
"""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass, field, replace
from functools import cache

import numpy as np
import pandas as pd
from scipy import stats

from natex.data.levels import made_from, one_of, same_category
from natex.estimate.iv2sls import (
    _WEAK_F_THRESHOLD,
    IVEstimate,
    _effective_instruments,
    _residualize,
    grouped_fit,
    iv_2sls,
)
from natex.iv.assignment import (
    MANY_VALUES,
    MIN_GROUPS,
    OTHER_ROWS,
    Assignment,
    common_level,
    encode,
    find_assignment,
    same_name,
)
from natex.iv.pipeline import choose_instruments, complete, split_groups
from natex.sweep.columns import ColumnTable
from natex.sweep.designs import benjamini_hochberg

ALPHA = 0.05
# Of the columns that could be the treatment, at most this many (the most moved) are followed up.
MAX_TREATMENTS = 10
# Up to this many instruments are used as they were declared. Among more, the useful ones are
# searched for in one half of the draws and tested in the other, which costs half the evidence.
AS_DECLARED = 3
# Rows are compared within dates, or within the values of a column, that hold this many on average.
_ROWS_TO_COMPARE = 5
_COPY = 0.999  # correlation from which on two columns are the same thing
# An instrument that goes with who names the group it was drawn for: 70 against 80% is about this.
_MANY_WITHHELD = 0.1
# An instrument reported by 90% of the treated and by 40% of the others is on record for the
# treated.
_MAINLY = 0.5
_NAN = float("nan")


@dataclass(frozen=True)
class Relation:
    """How strongly the instruments move one column, on a scale from -1 to 1."""

    r: float  # correlation; for several instruments the (unsigned) multiple correlation
    low: float
    high: float
    f: float
    p: float
    n: int
    n_groups: int  # independent draws among these rows


@dataclass
class FirstStage:
    """The instruments that go with one treatment, and how strongly they move it."""

    treatment: str
    names: list[str]
    z: np.ndarray  # one column per name, over the rows used for estimation
    relation: Relation
    x: np.ndarray  # the instrument, or the treatment that several of them lead to
    step: float  # the change in x that effects are quoted for: no to yes, or one standard deviation
    size: float  # what that does to the treatment
    arms: tuple[str, str] | None = None  # ... or from the arm with the least of it to the most
    tried: int = 1  # columns that were tried as the treatment
    q: float = _NAN  # the p-value of the relation, corrected for them
    # instruments on record mainly for the treated, or for the others: the share in both
    partial: dict[str, tuple[float, float]] = field(default_factory=dict)

    @property
    def weakness(self) -> str | None:
        """Why these instruments cannot show an effect of the treatment, or None."""
        f, p = self.relation.f, self.relation.p
        if np.isnan(f):  # infinite is fine: everybody follows the instrument
            return "too few rows, or nothing varies"
        if f < _WEAK_F_THRESHOLD:
            return f"first stage F = {f:.2g}; at least {_WEAK_F_THRESHOLD:.0f} is needed"
        if p > 0.01:
            return (f"first stage F = {f:.2g}, but so few independent draws carry it that it could "
                    f"be chance, p = {p:.2g}")
        if self.q > 0.01:
            return (f"first stage F = {f:.2g}, but among {self.tried:,} columns one can move that "
                    "much by chance")
        if self.names[0].endswith(OTHER_ROWS) and len(self.names) == 1 and self.relation.r < 0:
            return "the more often the others are treated, the less often this one is"
        return None


@dataclass(frozen=True)
class Check:
    """One way in which the instruments could be related to another column."""

    column: str
    gaps: bool  # about whether the column is reported at all
    values: np.ndarray
    relation: Relation
    words: bool = False  # do the values only number the texts of the column?


@dataclass
class Pair:
    """One treatment and one outcome, seen through the instruments."""

    treatment: str
    outcome: str
    y: np.ndarray  # as compared: within the same date if the study does so, NaN next to a gap
    t: np.ndarray
    z: np.ndarray
    group: np.ndarray  # the draw every row belongs to
    cluster: np.ndarray  # ... and next to it the date, if rows of one date may move together too
    absorbed: int  # the number of dates compared within
    stage: FirstStage
    estimate: IVEstimate
    relation: Relation  # of the instruments with the outcome
    t_flag: bool  # is the treatment a yes/no column?
    y_flag: bool
    alpha: float  # the intervals leave out the truth in this share of tables
    problem: str | None = None  # why these rows cannot answer
    q: float = _NAN  # Anderson-Rubin p, corrected for all pairs
    j_q: float = _NAN  # the same for the p-value that the instruments agree
    explains_away: float = _NAN  # a direct effect this large, per step, would explain it all
    outcome_sd: float = _NAN
    excess: str | None = None  # "impossible" or "unlikely": every compatible effect is that large
    checked: dict[str, Check] = field(default_factory=dict)  # every other variable
    related: dict[str, float] = field(default_factory=dict)  # those that move too, corrected p
    # The same by table column. Of yes/no columns that nobody has together with the treatment,
    # rivals move the way it does, and people give up what stands in ``instead`` for it.
    checked_columns: list[str] = field(default_factory=list)
    related_columns: dict[str, float] = field(default_factory=dict)
    rivals: dict[str, float] = field(default_factory=dict)
    instead: dict[str, float] = field(default_factory=dict)
    untested_columns: list[str] = field(default_factory=list)  # known for too few rows
    settled: list[str] = field(default_factory=list)  # follow from the instruments in every row

    @property
    def contradictory(self) -> bool:
        """Do the instruments disagree about the effect?"""
        return self.estimate.ar_kind == "empty" or self.j_q <= ALPHA


@dataclass
class InstrumentStudy:
    dropped: dict[str, str]  # instrument -> why it could not be used
    level: Assignment | None  # the groups of rows that share one draw; everything counts them
    rows: np.ndarray  # rows used for estimation
    n_discovery: int  # rows used to pick among several instruments
    stages: list[FirstStage]  # strongest first
    pairs: list[Pair]
    within: str | None = None  # the clock, when only rows of the same date are compared
    strata: np.ndarray | None = None  # ... the date of every row used
    undated: str | None = None  # the clock, when who has a date depends on the instruments
    withheld: dict[str, float] = field(default_factory=dict)  # columns that rows had to report, ...
    # ... although an instrument decides who does


def _together(group: np.ndarray, strata: np.ndarray | None) -> np.ndarray:
    """What rows may have in common: their draw and, from ten dates on, the date as well. The
    rain of one year is alike in neighbouring counties."""
    many = strata is not None and np.unique(strata).size >= MIN_GROUPS
    return np.column_stack([group, strata]) if many else group


def relate(
    v: np.ndarray, z: np.ndarray, codes: np.ndarray, strata: np.ndarray | None = None
) -> Relation:
    """How strongly the columns ``z`` move ``v``, counting the groups in ``codes``."""
    ok, m, absorbed = complete(strata, v, z)
    n, k = len(m), z.shape[1]
    draws = np.unique(codes[ok]).size
    nothing = Relation(_NAN, _NAN, _NAN, _NAN, _NAN, n, draws)
    if n < k + 5 or np.ptp(m[:, 0]) == 0:
        return nothing
    v, w = m[:, 0], np.c_[np.ones(n), m[:, 1:]]
    if k > 1:  # miles next to kilometres say the same thing twice
        k, axes = _effective_instruments(m[:, 1:], m[:, 1:] - m[:, 1:].mean(axis=0))
        w = np.c_[np.ones(n), axes]
    fit = grouped_fit(w, v[:, None], _together(codes, strata)[ok], k, absorbed)
    if fit is None:
        return nothing
    one = np.ones(1)
    f = float(fit.f(fit.wald(one, careful=False))[0])
    p = float(fit.p(fit.wald(one))[0])
    if z.shape[1] > 1:
        left = _residualize(v, w)
        r = float(np.sqrt(max(1 - left.var() / v.var(), 0)))
        return Relation(r, _NAN, _NAN, f, p, n, draws)
    scale = float(w[:, 1].std() / v.std())
    r = float(fit.b[0, 0]) * scale
    reach = float(stats.t.ppf(1 - ALPHA / 2, fit.dof)) * fit.se(one, one) * scale
    return Relation(r, r - reach, r + reach, f, p, n, draws)


def alike(
    values: np.ndarray, z: np.ndarray, codes: np.ndarray, strata: np.ndarray | None = None
) -> Relation:
    """Do rows with the same value in a column have similar instruments? In any pattern, not a line.

    The odds of a lottery may be best for the youngest and the oldest, or
    differ from village to village. Draws that have nothing to do with the
    column cancel out within each of its values; the statistic adds up what is
    left. By chance it follows a chi-square distribution whose mean and spread
    come from the size of the single draws, so a village that is one draw is no
    sign of anything. Counties of one state share the rain of a year, so with
    ten dates or more they have to resemble each other year after year.
    """
    known = np.isfinite(values) & np.isfinite(z).all(axis=1)
    value = np.unique(values[known], return_inverse=True)[1]
    z = complete(None if strata is None else strata[known], z[known])[1]
    found = [_alike(value, z, np.unique(draw, return_inverse=True)[1])
             for draw in np.atleast_2d(_together(codes, strata)[known].T)]
    return replace(max(found, key=lambda r: np.nan_to_num(r.p, nan=2.0)),
                   n_groups=found[0].n_groups)


def _alike(value: np.ndarray, z: np.ndarray, draw: np.ndarray) -> Relation:
    """:func:`alike` for rows without gaps, when all that rows share is their ``draw``."""
    n, n_groups = len(z), int(draw.max(initial=-1)) + 1
    nothing = Relation(_NAN, _NAN, _NAN, _NAN, _NAN, n, n_groups)
    if n < z.shape[1] + 5:
        return nothing
    rank, axes = _effective_instruments(z, z - z.mean(axis=0))
    cells, cell = np.unique(value * n_groups + draw, return_inverse=True)
    owner = cells // n_groups
    parts = np.column_stack([np.bincount(cell, c) for c in axes.T]) if rank else np.zeros((1, 1))
    if not parts.any():
        return nothing
    own = np.column_stack([np.bincount(owner, c**2) for c in parts.T])
    total = np.column_stack([np.bincount(owner, c) ** 2 for c in parts.T])
    scale = (own**2).sum() / own.sum()
    free = own.sum() / scale - rank
    if free < 0.5:
        return nothing
    size = np.bincount(cell)
    others = float((np.bincount(value) ** 2).sum() - (size**2).sum())  # pairs of rows, two draws
    r = np.sqrt(np.clip((total - own).sum() / rank * n / others, 0, 1)) if others else 0.0
    f = float(total.sum() / scale / free)
    return Relation(float(r), _NAN, _NAN, f, float(stats.chi2.sf(f * free, free)), n, n_groups)


def _unusable(s: pd.Series, level: Assignment, unit: str | None) -> str | None:
    """Why an instrument handed out like this can prove nothing, or None."""
    named = level.codes >= 0
    s, codes = s[named], level.codes[named]
    counts = s.value_counts()
    if counts.size < 2:
        return "has a single value"
    if counts.size > 0.5 * len(s) and not pd.api.types.is_numeric_dtype(s):
        return "has a different text in almost every row"
    if level.n_groups < MIN_GROUPS:
        why = (f"counts only {level.n_groups} independent draws ({level.how}), and at least "
               f"{MIN_GROUPS} are needed to tell it apart from whatever else sets the rows apart")
        if level.column not in (None, unit) and s.groupby(codes).nunique().max() == 1:
            why += (f". If {level.column} is only another name for {s.name}, leave it out of the "
                    "table" if level.n_groups == counts.size else
                    f". If {level.column} was drawn for every row on its own, as in a trial, "
                    f"declare {level.column} as the instrument instead")
        return why
    if counts.size < MANY_VALUES:
        holders = pd.DataFrame({"value": s.to_numpy(), "group": codes}).dropna()
        holders = holders.drop_duplicates()["value"].value_counts()
        others = int(holders.sum() - holders.iloc[0])
        if others < 3:
            what = "rows" if level.by_row else "independent draws"
            return f"differs from {holders.index[0]} in only {others} {what}"
    return None


def _decide(df: pd.DataFrame, pool: list[str], codes: np.ndarray, flag: np.ndarray,
            least: float = 0.0) -> float | None:
    """The p-value with which an instrument decides, in part, for whom ``flag`` is true: beyond
    chance, and with a correlation of ``least``. None if no instrument does."""
    v = flag.astype(float)
    offered = [np.column_stack([*z.values()]) for name in pool if (z := encode(df[name], v))]
    return min((r.p for r in (relate(v, z, codes) for z in offered)
                if r.p <= ALPHA and abs(r.r) >= least), default=None)


def _on_record(df: pd.DataFrame, treatment: str, pool: list[str]) -> dict[str, tuple[float, float]]:
    """The instruments that are reported mainly by the treated, or mainly by the others, and the
    share in both: a distance to school that was written down when people enrolled."""
    t = df[treatment].to_numpy(dtype=float)
    high, low = t > np.nanmean(t), t <= np.nanmean(t)
    known = {c: df[c].notna().to_numpy() for c in pool}
    shares = {c: (float(k[high].mean()), float(k[low].mean())) for c, k in known.items()}
    return {c: (a, b) for c, (a, b) in shares.items() if abs(a - b) >= _MAINLY}


def is_flag(v: np.ndarray) -> bool:
    """Is this a yes/no column?"""
    return bool(np.isin(v[np.isfinite(v)], (0.0, 1.0)).all())


def _is_copy(a: np.ndarray, b: np.ndarray, bands: bool = False) -> bool:
    """Is one column only another way to write the other: in other units, or as its logarithm?

    With ``bands`` also as a coarser or finer version of it: passed or failed
    for a score, hours of attendance for attended.
    """
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3 or np.ptp(a[ok]) == 0 or np.ptp(b[ok]) == 0:
        return False
    a, b = a[ok], b[ok]
    r = float(np.corrcoef(a, b)[0, 1])
    if abs(r) > _COPY or abs(r) < 0.1:
        return abs(r) > _COPY
    if bands:
        a = a if r > 0 else -a
        return bool(np.all(np.diff(a[np.lexsort((a, b))]) >= 0))
    return bool(abs(stats.spearmanr(a, b)[0]) > _COPY)


def _restates(check: Check, role: np.ndarray) -> bool:
    """Does a column only say the treatment or the outcome again, in finer or coarser words?"""
    if not check.words:
        return _is_copy(check.values, role, bands=True)
    known = np.isfinite(check.values) & np.isfinite(role)
    words = check.values[known]  # each of them has to fill one stretch along the role
    words = words[np.lexsort((words, role[known]))]
    return bool(np.count_nonzero(np.diff(words)) < np.unique(words).size)


def _settled(columns: dict[str, np.ndarray], z: np.ndarray) -> list[str]:
    """Columns that follow from the instruments in every row: the arm in words, or a second law
    that came with the first.

    This takes a handful of arms. Every county has its own rainfall, so rainfall settles the
    county's income as well, and that has to be looked at.
    """
    known = np.isfinite(z).all(axis=1)
    arms, first, arm = np.unique(z[known], axis=0, return_index=True, return_inverse=True)
    if not 1 < len(arms) < MANY_VALUES:
        return []
    same = first[arm.ravel()]  # the first row of the same arm
    among = {name: codes[known] for name, codes in columns.items()}
    return [name for name, x in among.items() if np.ptp(x) and np.array_equal(x, x[same])]


def never_both(a: np.ndarray, b: np.ndarray) -> bool:
    """Are these two yes/no columns that nobody has together, and not just a yes and its no?"""
    if not (is_flag(a) and is_flag(b)):
        return False
    a, b = a[np.isfinite(a + b)], b[np.isfinite(a + b)]
    expected = a.sum() * b.mean() if b.size else 0.0
    return bool(expected >= 5 and not a @ b and not _is_copy(a, b))


def _stage(treatment: str, columns: dict[str, np.ndarray], t: np.ndarray, codes: np.ndarray,
           strata: np.ndarray | None, source: pd.Series | None) -> FirstStage:
    """How strongly the instruments in ``columns`` move the treatment ``t``.

    ``source`` is the text column whose values they stand for, if there is one.
    """
    z = np.column_stack([*columns.values()])
    m = complete(strata, t, z)[1]
    x, step = z[:, 0], 1.0
    if z.shape[1] > 1:
        w = np.c_[np.ones(len(m)), m[:, 1:]]
        x = np.c_[np.ones(len(z)), z] @ np.linalg.lstsq(w, m[:, 0], rcond=None)[0]
    m = complete(strata, t, x)[1]
    if z.shape[1] > 1 or not is_flag(x):
        step = float(m[:, 1].std()) if len(m) else _NAN
    spread = float(m[:, 1].var()) if len(m) else 0.0
    slope = float(np.mean((m[:, 0] - m[:, 0].mean()) * m[:, 1]) / spread) if spread else _NAN
    arms = None
    if source is not None and abs(slope) > 0:
        count = source.value_counts()
        count = count[count >= 5]  # as in encode
        if len(count) == len(columns) + 1:  # none was left out as useless
            leads_to = pd.Series(slope * x).groupby(source.to_numpy()).mean()[count.index]
            arms = str(leads_to.idxmin()), str(leads_to.idxmax())
            step, slope = float(np.ptp(leads_to)) / abs(slope), abs(slope)
    return FirstStage(treatment, [*columns], z, relate(t, z, codes, strata), x, step, slope * step,
                      arms)


def _pair(stage: FirstStage, outcome: str, t: np.ndarray, y: np.ndarray, group: np.ndarray,
          strata: np.ndarray | None, within: str | None, relation: Relation,
          alpha: float = ALPHA) -> Pair:
    """The effect of one treatment on one outcome, and what it would take to explain it away."""
    ok, m, absorbed = complete(strata, y, t, stage.x, stage.z)
    full, cluster = np.full((y.size, m.shape[1]), np.nan), _together(group, strata)
    full[ok] = m
    est = iv_2sls(full[:, 0], full[:, 1], full[:, 3:], alpha=alpha, cluster=cluster,
                  absorbed=absorbed)
    pair = Pair(stage.treatment, outcome, full[:, 0], full[:, 1], full[:, 3:], group, cluster,
                absorbed, stage, est, relation, is_flag(t), is_flag(y), alpha)
    pair.problem = _shortfall(pair, m, within)
    if pair.problem or not np.isfinite(est.tau):
        return pair
    pair.outcome_sd = float(m[:, 0].std())
    if est.ar_ci is not None and est.ar_ci[0] * est.ar_ci[1] > 0:
        least = min(map(abs, est.ar_ci))
        if pair.t_flag and least > np.ptp(y[ok]):
            pair.excess = "impossible"
        elif least * float(m[:, 1].std()) > pair.outcome_sd:
            pair.excess = "unlikely"
    fit = grouped_fit(np.c_[np.ones(len(m)), m[:, 2]], m[:, :1], cluster[ok], 1, absorbed)
    if fit is not None:
        effect = float(fit.b[0, 0])
        reach = float(stats.t.ppf(1 - alpha / 2, fit.dof)) * fit.se(np.ones(1), np.ones(1))
        pair.explains_away = max(abs(effect) - reach, 0.0) * stage.step
    return pair


def _shortfall(pair: Pair, m: np.ndarray, within: str | None) -> str | None:
    """Why the rows ``m`` that report both columns cannot say how one acts on the other, or None."""
    est, y = pair.estimate, pair.outcome
    names = [name.removesuffix(OTHER_ROWS) for name in pair.stage.names]
    same = f" of the same {within}" if within else ""
    if len(m) and np.ptp(m[:, 0]) == 0:
        return f"{y} has the same value in every row{same}"
    if len(m) and not np.ptp(m[:, 3:], axis=0).any():
        return (f"{y} is reported only where {' and '.join(names)} "
                f"{'has' if len(names) == 1 else 'have'} one and the same value"
                f"{' for each ' + within if within else ''}")
    if not np.isfinite(est.tau) or est.n_groups < MIN_GROUPS:
        counted = f"{len(m):,} rows" if est.n_groups in (None, len(m)) else \
            f"{est.n_groups} independent draws"
        return f"only {counted} report {y}"
    if not est.first_stage_F >= _WEAK_F_THRESHOLD:
        return (f"among the rows that report {y} the first stage is weak "
                f"(F = {est.first_stage_F:.2g})")
    return None


def study_instruments(
    df: pd.DataFrame,
    table: ColumnTable,
    instruments: list[str],
    treatments: list[str],
    outcomes: list[str],
    *,
    rng: np.random.Generator,
    known_outcomes: Collection[str] = (),
    unit: str | None = None,
    time: str | None = None,
    times: Collection[str] = (),
) -> InstrumentStudy:
    """Try every treatment and every outcome with the declared ``instruments``.

    ``table`` holds every column of ``df`` in testable form (the sweep's
    reading of it), for question 3. ``known_outcomes`` were measured after the
    treatment, so being moved by the instruments is what is expected of them.
    ``time`` is the table's clock, ``times`` are all columns that hold dates.
    A column offered both as a treatment and as an outcome takes the likelier
    role: a yes/no column is the treatment of a measured one, and between two
    of a kind the treatment is the one that the instruments move more, since
    they reach the outcome only through it.
    """
    n = len(df)
    dropped: dict[str, str] = {}
    levels: dict[str, Assignment] = {}
    after = {*known_outcomes, *(treatments if len(treatments) == 1 else ())}
    for name in instruments:
        level = find_assignment(df, name, unit=unit, times=times, after=after)
        why = _unusable(df[name], level, unit)
        if why:
            dropped[name] = why
        else:
            levels[name] = level
    if not levels:
        return InstrumentStudy(dropped, None, np.arange(n), 0, [], [])
    level, misfits = common_level(levels)
    dropped |= misfits
    pool = [name for name in levels if name not in misfits]
    # Five arms of a trial in five yes/no columns are one instrument, not five to choose from.
    flags = {c: x for c in pool if pd.api.types.is_numeric_dtype(df[c])
             and is_flag(x := df[c].to_numpy(dtype=float))}
    arms = one_of(flags)
    search = len({frozenset({c, *arms.get(c, ())}) for c in pool}) > AS_DECLARED
    if search and level.n_groups < 2 * MIN_GROUPS:
        why = (f"share only {level.n_groups} independent draws ({level.how}), too few to choose "
               f"among {len(pool)} instruments with one half and to test with the other. Declare "
               f"at most {AS_DECLARED} of them")
        return InstrumentStudy(dropped | dict.fromkeys(pool, why), None, np.arange(n), 0, [], [])
    first = rows = np.arange(n)
    if search:
        first, rows = split_groups(level, 0.5, rng)
    within = undated = dates = strata = None
    named = level.codes >= 0
    if time in df.columns and repeats(df[time]) and not any(levels[name].by_date for name in pool):
        dated = df[time].notna().to_numpy()
        if _decide(df, pool, level.codes, dated) is not None:  # as a year of enrolment
            undated = time
        else:
            within, dates, named = time, pd.factorize(df[time])[0], named & dated
    # Who does not say the state, the year or the instrument cannot be compared with anybody. How
    # many do not may differ from state to state, so only a clear difference counts.
    draws = np.where(level.codes < 0, level.codes.max() + 1 + np.arange(n), level.codes)
    withheld = {c: p for c in dict.fromkeys((level.column, *pool)) if c is not None and (
        p := _decide(df, pool, draws, df[c].notna().to_numpy(), _MANY_WITHHELD)) is not None}
    first, rows = first[named[first]], rows[named[rows]]
    codes = level.codes[rows]
    if dates is not None:
        strata = dates[rows]

    values = {name: df[name].to_numpy(dtype=float)[rows] for name in (*treatments, *outcomes)}
    stages = []
    for t in dict.fromkeys(treatments):
        columns = choose_instruments(df, t, pool, level, first, rows, search, strata=dates)[1]
        if columns:
            text = next((c for c in pool if all(z.startswith(f"{c} = ") for z in columns)), None)
            stages.append(_stage(t, columns, values[t], codes, strata,
                                 None if text is None else df[text].iloc[rows]))
    for s, q in zip(stages, benjamini_hochberg([s.relation.p for s in stages]), strict=True):
        s.tried, s.q = len(stages), float(q)
        if s.weakness is None:
            s.partial = _on_record(df, s.treatment, pool)
    stages.sort(key=lambda s: (-abs(np.nan_to_num(s.relation.r)), s.treatment))
    asked = []
    for stage in [s for s in stages if s.weakness is None][:MAX_TREATMENTS]:
        t = values[stage.treatment]
        for outcome in outcomes:
            y = values[outcome]
            if outcome == stage.treatment or _is_copy(t, y):
                continue
            moved = relate(y, stage.z, codes, strata)
            if (outcome not in treatments or is_flag(t) and not is_flag(y)
                    or not abs(moved.r) >= abs(stage.relation.r)):
                asked.append((stage, outcome, t, y, codes, strata, within, moved))
    pairs = [_pair(*question) for question in asked]
    q = benjamini_hochberg([_NAN if p.problem else p.estimate.ar_p for p in pairs])
    # The most striking pair is quoted, so its interval has to allow for all that were tried. At
    # this level (Benjamini and Yekutieli 2005) it leaves out "no effect" exactly where q does.
    alpha = ALPHA * max(int((q <= ALPHA).sum()), 1) / max(int(np.isfinite(q).sum()), 1)
    if alpha < ALPHA:
        pairs = [_pair(*question, alpha) for question in asked]
    j = benjamini_hochberg([_NAN if p.problem or p.estimate.j_p is None else p.estimate.j_p
                            for p in pairs])
    for i, pair in enumerate(pairs):
        pair.q, pair.j_q = float(q[i]), float(j[i])
    drawn = same_category(instruments, df.columns)
    silent = {*drawn, unit, within, *(c for name in pool for c in levels[name].labels)}
    coded = {str(c): pd.factorize(df[c])[0][rows] for c in df.columns if c not in drawn}
    texts = [c for c in coded if not pd.api.types.is_numeric_dtype(df[c])]
    _check_other_columns(table, coded, texts, pairs, values, silent, rows, strata,
                         set(known_outcomes))
    for pair in pairs:  # that arm_id goes with arm is no news
        pair.settled = [c for c in pair.settled if not any(same_name(c, z) for z in pool)]
        pair.related_columns |= {f"whether {c} is reported": p for c, p in withheld.items()}
    return InstrumentStudy(dropped, level, rows, first.size if search else 0, stages, pairs,
                           within, strata, undated, withheld)


def _checks(
    table: ColumnTable, texts: dict[str, np.ndarray], z: np.ndarray, codes: np.ndarray,
    strata: np.ndarray | None, rows: np.ndarray, silent: set,
) -> dict[str, Check]:
    """Every column of the table against the instruments: along a line, and value by value.

    ``texts`` holds the text columns as codes, with villages of five rows too,
    which are too small for a yes/no column of their own in ``table``.
    """
    out = {}
    for v in table.variables:
        x = v.values[rows]
        if v.source in silent or any(_is_copy(x, column) for column in z.T):
            continue
        if strata is not None and (m := complete(strata, x)[1]).size and np.ptp(m) == 0:
            continue  # the same for everybody on a date, so it is held fixed anyway
        out[v.key] = Check(v.source, v.transform == "reported", x, relate(x, z, codes, strata))
        if v.kind != "binary":
            levels = np.unique(x[np.isfinite(x)])
            if levels.size > max(20, len(x) / 10):  # hardly repeats: twenty equally filled bins
                edges = np.quantile(x[np.isfinite(x)], np.linspace(0, 1, 21)[1:-1])
                x = np.where(np.isfinite(x), np.searchsorted(edges, x), np.nan)
            out[f"{v.key} (any pattern)"] = Check(v.source, False, v.values[rows],
                                                  alike(x, z, codes, strata))
    for name, ids in texts.items():
        if name not in silent and 2 * (np.unique(ids).size - 1) <= ids.size:  # names that repeat
            x = np.where(ids < 0, np.nan, ids)
            out[f"{name} (any pattern)"] = Check(name, False, x, alike(x, z, codes, strata), True)
    return out


def _check_other_columns(
    table: ColumnTable, coded: dict[str, np.ndarray], texts: list[str], pairs: list[Pair],
    values: dict[str, np.ndarray], silent: set, rows: np.ndarray, strata: np.ndarray | None,
    known: set[str],
) -> None:
    """Fill in, for every pair, which other columns the instruments move as well.

    Whether a column is reported at all counts as a column of its own, also for
    the outcome at hand: a lottery that decides who answers the survey is not
    harmless. A column that only restates the treatment or the outcome is no
    other column. One that nobody has together with the treatment cannot be its
    consequence, whether it was declared as an outcome or not. One that follows
    from the instruments in every row is kept apart: no test can tell the two
    apart. ``coded`` holds all columns but the instruments as whole numbers.
    """
    found: dict[tuple, dict[str, Check]] = {}
    seen: dict[str, Check] = {}

    @cache
    def excludes(name: str, treatment: str) -> bool:
        return not seen[name].gaps and never_both(seen[name].values, values[treatment])

    @cache
    def restates(name: str, role: str) -> bool:
        return not seen[name].gaps and _restates(seen[name], values[role])

    settled: dict[tuple, list[str]] = {}
    columns = {*texts, *(v.source for v in table.variables)}
    known = same_category(known, columns)

    def is_other(name: str, c: Check, pair: Pair, own: set, source: str | None) -> bool:
        """Is this about something else than the treatment, the outcome and declared outcomes?"""
        if excludes(name, pair.treatment):
            return True
        if not c.gaps and (c.column in own or name == pair.treatment or
                           c.words and c.column == source) or c.column in known - own:
            return False
        return not (c.relation.p <= ALPHA and (
            restates(name, pair.treatment) or restates(name, pair.outcome)))

    for pair in pairs:
        names = pair.stage.names
        key = (*names, pair.treatment if any(n.endswith(OTHER_ROWS) for n in names) else "")
        if key not in found:
            settled[key] = _settled(coded, pair.stage.z)
            found[key] = _checks(table, {c: coded[c] for c in texts}, pair.stage.z, pair.group,
                                 strata, rows, silent.union(settled[key]))
            seen |= found[key]
        pair.settled = [c for c in settled[key] if c not in {pair.treatment, pair.outcome, *known}
                        and made_from(c, coded) not in settled[key]]
        source = made_from(pair.treatment, columns)
        own = {pair.treatment, *same_category({pair.outcome}, columns)}
        checks = {name: c for name, c in found[key].items() if is_other(name, c, pair, own, source)}
        q = dict(zip(checks, benjamini_hochberg([c.relation.p for c in checks.values()]),
                     strict=True))
        for name in sorted(q, key=lambda name: (q[name], name)):
            if not q[name] <= ALPHA:
                continue
            c, moved = checks[name], pair.related_columns
            what = f"whether {c.column} is reported" if c.gaps else c.column
            if excludes(name, pair.treatment):
                m = complete(strata, c.values, values[pair.treatment], pair.stage.x)[1]
                along = (m[:, :2] - m[:, :2].mean(axis=0)).T @ m[:, 2]
                what, moved = name, pair.rivals if along[0] * along[1] > 0 else pair.instead
            if moved is pair.instead and name == pair.outcome:
                continue
            moved.setdefault(what, float(q[name]))
            if moved is not pair.instead:
                pair.related[name] = float(q[name])
        aside = {pair.outcome, *pair.instead}
        pair.checked = {name: c for name, c in checks.items() if name not in aside}
        others = [c for name, c in checks.items()
                  if name not in aside and c.column not in {*own, source}]
        pair.checked_columns = list(dict.fromkeys(
            c.column for c in others if np.isfinite(c.relation.p)))
        pair.untested_columns = list(dict.fromkeys(
            c.column for c in others if c.column not in pair.checked_columns))


def one_by_one(pair: Pair) -> dict[str, IVEstimate]:
    """What every instrument says on its own."""
    return {name: iv_2sls(pair.y, pair.t, pair.z[:, [j]], alpha=pair.alpha, cluster=pair.cluster,
                          absorbed=pair.absorbed)
            for j, name in enumerate(pair.stage.names)}


def repeats(s: pd.Series) -> bool:
    """Are there enough rows with the same value to compare them with each other?"""
    return not pd.api.types.is_numeric_dtype(s) or s.count() >= _ROWS_TO_COMPARE * s.nunique()


def hold_fixed(pair: Pair, others: pd.DataFrame, strata: np.ndarray | None) -> IVEstimate:
    """The estimate among rows with the same values of the columns in ``others``.

    Columns whose values repeat are compared value by value (and ``strata``
    stay what they are); the rest enter as straight lines.
    """
    same = [] if strata is None else [strata.astype(float)]
    lines = []
    for name in others.columns:
        s = others[name]
        if repeats(s):
            codes = pd.factorize(s)[0]
            same.append(np.where(codes < 0, np.nan, codes))
        else:
            lines.append(s.to_numpy(dtype=float, na_value=np.nan))
    k = pair.z.shape[1]
    ok, m, _ = complete(None, pair.y, pair.t, pair.z, *lines, *same)
    held, same = m[:, : m.shape[1] - len(same)], m[:, m.shape[1] - len(same):].T
    spread, absorbed = held.std(axis=0), 0
    for _ in range(30 if len(same) > 1 else 1):  # in turn, until all of them are level
        before, absorbed = held, 0
        for s in same:
            _, held, lost = complete(s, held)
            absorbed += lost
        if np.all(np.abs(held - before).max(axis=0) <= 1e-6 * spread):
            break
    held[:, held.std(axis=0) < 1e-4 * spread] = 0.0  # nothing left but rounding
    return iv_2sls(held[:, 0], held[:, 1], held[:, 2: 2 + k], controls=held[:, 2 + k:],
                   alpha=pair.alpha, cluster=pair.cluster[ok], absorbed=absorbed)


def binned(
    x: np.ndarray, v: np.ndarray, codes: np.ndarray, names: np.ndarray | None = None,
    most: int = 20,
) -> dict[str, np.ndarray]:
    """Means of ``v`` along ``x`` with 95% intervals: one dot per value, per group, or per bin.

    One dot per value when there is a handful (with and without the law); one
    per group (a county, a judge) when each of at most 60 groups has about one
    ``x``; otherwise one per value again, or ``most`` equally filled bins.
    Intervals count groups wherever a dot holds several of them.
    ``names`` labels the rows; a dot gets a label when all of its rows share it.
    """
    ok = np.isfinite(x) & np.isfinite(v)
    x, v, group = x[ok], v[ok], np.unique(codes[ok], return_inverse=True)[1]
    if x.size == 0:
        return {name: np.empty(0) for name in ("x", "mean", "low", "high", "n", "label")}
    n_groups = int(group.max()) + 1
    levels = np.unique(x)
    own = x - (np.bincount(group, x) / np.bincount(group))[group]  # what differs within groups
    if (levels.size >= MANY_VALUES and n_groups <= 60 and n_groups < x.size
            and own.var() <= 0.2 * x.var()):
        dot = group
    elif levels.size <= most:
        dot = np.searchsorted(levels, x)
    else:
        edges = np.unique(np.quantile(x, np.linspace(0, 1, most + 1)[1:-1]))
        dot = np.unique(np.searchsorted(edges, x), return_inverse=True)[1]
    n = np.bincount(dot)
    mean, middle = np.bincount(dot, v) / n, np.bincount(dot, x) / n
    left = v - mean[dot]
    cells, cell = np.unique(dot * n_groups + group, return_inverse=True)
    owner = cells // n_groups
    draws = np.bincount(owner, minlength=n.size)
    with np.errstate(divide="ignore", invalid="ignore"):
        spread = np.bincount(owner, np.bincount(cell, left) ** 2, n.size)
        between = np.sqrt(spread * draws / (draws - 1)) / n
        within = np.sqrt(np.bincount(dot, left**2) / (n - 1) / n)
        reach = np.where(draws > 1, between, within) * stats.t.ppf(
            1 - ALPHA / 2, np.where(draws > 1, draws, n) - 1)
    label = np.full(n.size, "", dtype=object)
    if names is not None:
        pairs = pd.DataFrame({"dot": dot, "name": names[ok]}).dropna().drop_duplicates()
        single = pairs[~pairs["dot"].duplicated(keep=False)]
        label[single["dot"].to_numpy()] = single["name"].astype(str).to_numpy()
    order = np.argsort(middle, kind="stable")
    return {"x": middle[order], "mean": mean[order], "low": (mean - reach)[order],
            "high": (mean + reach)[order], "n": n[order], "label": label[order]}
