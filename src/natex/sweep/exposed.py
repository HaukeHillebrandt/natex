"""What a date from which an amount matters is worth: size, checks, words and pictures.

:mod:`natex.sweep.exposure` finds the date. Here the change is measured, held against what else
could explain it, and told for a step of the amount that a reader can picture: "each additional
10 points of X go with 3.1 more Y than before".

The rows are also split into those with the least, a middling and the most of the amount. The course
of the three says what a slope hides: whether everybody changed, whether the change grows along
the whole range, and which end moved.
"""

from __future__ import annotations

import textwrap
from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
from scipy import stats

from natex.data.parse import name_parts
from natex.report.raincloud import raincloud
from natex.report.style import AXIS, INK, MUTED, SIDES, SOFT_INK, cut_line, dots
from natex.sweep.columns import ColumnTable, Variable
from natex.sweep.designs import Test
from natex.sweep.did import GroupEffect, gap_effect
from natex.sweep.exposure import (
    FEWEST_PERIODS,
    FEWEST_ROWS,
    RowAmounts,
    SlopeSeries,
    UnitCells,
    held,
    outcome_of,
    ready_for,
    slopes_of,
)
from natex.sweep.exposure import (
    limits as amounts_between,
)
from natex.sweep.figures import (
    _elsewhere,
    _placebo_panel,
    _smooth,
    canvas,
    change_axis,
    format_axis,
    limits,
    value_axis,
)
from natex.sweep.findings import (
    CALM,
    CAUSAL,
    UNITS,
    Check,
    Effect,
    Finding,
    Told,
    TooLittle,
    _answer,
    _average,
    _bends_most,
    _ends,
    _factors,
    _held_out,
    _left_out,
    _many,
    _one_group,
    _others,
    _pace,
    _percent,
    _placebo,
    _plain,
    _sharp,
    _size,
    _slopes,
    _starts_later,
    _steepness,
    _the,
    _title,
    _verdict,
    _where,
    _window,
    cut_place,
    cut_words,
    grade_of,
    log_note,
    logs_of,
    most_elsewhere,
    name_of,
    parallel_before,
    season_words,
)
from natex.sweep.local import (
    SPLITS,
    Halves,
    HeldOut,
    as_found,
    drop_groups,
    in_between,
    left_over,
    local_fit,
    placebo_cutoffs,
    summarise_halves,
)
from natex.words import capitalized, format_number

HAND_OUTS = 199  # times that the amounts are handed out at random
REMAINS = 0.4  # as much of a change has to be left when something else is held fixed
STAYS = 1 / 3  # as much has to be left next to what happened at the same time
HALF = 1 / 2  # and of a set of units that was put together because they changed most
ALIKE = 0.8  # share of its variance from which on another column is the same amount once more
MOST_OTHERS, MOST_LEVELS = 8, 12  # other columns that are held fixed, and levels of each
# times as many different amounts on one side of a date: they are rounded on the other
ROUNDER = 3.0
WAVES = 10.0  # a jump that is so much better than any wave (in BIC) is none
CLASSES_OF_UNITS = 40  # of similar amounts, in which averages are compared as ratios
PARTS = 40  # of the units, each of which is left out once to see how much the units differ


# ---------------------------------------------------------------------------------------
# the step of the amount for which a change is told
# ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Dose:
    """A step of the amount: "each additional 10 points of low wage share"."""

    step: float  # in the units in which the amount is compared
    words: str
    many: bool  # do they "go with" something, or does it "goes with"?

    @property
    def go(self) -> str:
        return "go" if self.many else "goes"


def dose_of(v: Variable, a: np.ndarray) -> Dose:
    """A round step, no wider than what usually lies between two rows; for amounts that are
    compared as logarithms it is a doubling."""
    base = logs_of(v)
    if base is not None:
        what = v.key if v.base is None else f"the value behind {v.key}"
        return Dose(float(np.log(2) / np.log(base)), f"each doubling of {what}", False)
    a = a[np.isfinite(a)]
    q1, q3 = np.quantile(a, [0.25, 0.75])
    usual = float(q3 - q1) if q3 > q1 else float(a.std())
    power = 10.0 ** np.floor(np.log10(usual))
    step = max(k * power for k in (1.0, 2.0, 5.0) if k * power <= usual * (1 + 1e-9))
    step = float(f"{max(step, 1.0) if (a == np.round(a)).all() else step:.12g}")
    before, after = name_parts(v.key)
    unit = next((w for w in (*before, *after) if w in UNITS), None) or (
        "points" if v.top == 100 else "units" if step >= 1 else None)
    much = format_number(step) if unit is None else _many(step, unit)
    return Dose(step, f"each additional {much} of {v.key}", step != 1)


# ---------------------------------------------------------------------------------------
# measuring the change of the slope
# ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Case:
    """One finding: the columns as they are in the table (NaN: not known), the date, the kind of
    change, and whether the slope may drift."""

    t: np.ndarray
    y: np.ndarray
    a: np.ndarray
    unit: np.ndarray | None
    c: float
    kind: str
    drift: bool

    @property
    def known(self) -> np.ndarray:
        ok = np.isfinite(self.t) & np.isfinite(self.y) & np.isfinite(self.a)
        return ok if self.unit is None else ok & (self.unit >= 0)

    def slopes(self, keep: np.ndarray | None = None, y: np.ndarray | None = None
               ) -> SlopeSeries | None:
        use = slice(None) if keep is None else keep
        s = slopes_of(self.t[use], (self.y if y is None else y)[use], self.a[use],
                      None if self.unit is None else self.unit[use], split=self.c)
        return None if isinstance(s, str) else s

    def effect(self, s: SlopeSeries, **kw) -> GroupEffect:
        return gap_effect(s, self.c, self.kind, **{"drift": self.drift, **kw})

    def change(self, keep: np.ndarray | None = None, y: np.ndarray | None = None) -> float:
        """How much the slope changes among some of the rows, or that of another outcome."""
        s = self.slopes(keep, y)
        return float("nan") if s is None else self.effect(s).estimate

    def post(self, u: np.ndarray) -> np.ndarray:
        """What happens at the date: 0 before it, and then 1 (jump) or the time since (bend)."""
        return (u >= 0).astype(float) if self.kind == "jump" else np.clip(u, 0, None)


def _some(s: SlopeSeries, m: np.ndarray, **new) -> SlopeSeries:
    """Some of the periods."""
    return replace(s, noise=None, cells=None, **{k: new.get(k, getattr(s, k))[m] for k in (
        "center", "start", "end", "slope", "spread", "rows", "fewer")})


@dataclass(frozen=True)
class Thirds:
    """The rows with the least, a middling and the most of the amount, period by period. Two parts
    where the amounts have too few values for thirds."""

    label: list[str]  # "up to 20", "20 to 35", "above 35"
    amount: np.ndarray  # their average amount
    level: np.ndarray  # thirds × periods: average outcome, NaN where nobody was seen
    rows: np.ndarray  # thirds × periods
    change: list[GroupEffect]  # what each of them does at the date by itself
    step: list[GroupEffect]  # what each does more than the one with less

    @property
    def name(self) -> str:
        return "third" if len(self.label) == 3 else "part"


def _in_thirds(a: np.ndarray) -> tuple[np.ndarray, list[float]]:
    """The third of every amount, and the largest amounts of all but the last. Ties stay
    together."""
    values, first, count = np.unique(a, return_inverse=True, return_counts=True)
    share = np.cumsum(count) / a.size
    for k in (3, 2):
        cuts: list[int] = []
        for q in range(1, k):
            later = np.arange(cuts[-1] + 1 if cuts else 0, values.size - 1)
            cuts += [int(later[np.abs(share[later] - q / k).argmin()])] if later.size else []
        part = np.searchsorted(cuts, first.ravel(), side="left")
        if len(cuts) == 2 and np.bincount(part, minlength=3).min() >= max(0.1 * a.size, 3):
            break
    return part, [float(values[i]) for i in cuts]


def _levels(b: np.ndarray, y: np.ndarray, who: np.ndarray | None, m: int
            ) -> tuple[np.ndarray, np.ndarray]:
    """Average per period, and the rows behind it. Units that come and go have a level of their
    own, so that a period does not differ because of who was there."""
    n = np.bincount(b, minlength=m).astype(float)
    if who is None:
        with np.errstate(invalid="ignore"):
            return np.bincount(b, y, m) / n, n
    who = np.unique(who, return_inverse=True)[1].ravel()
    size, level, own = np.bincount(who), np.zeros(m), np.zeros(int(who.max()) + 1)
    for _ in range(50):
        before = level
        own = np.bincount(who, y - level[b]) / size
        level = np.bincount(b, y - own[who], m) / np.maximum(n, 1)
        if np.abs(level - before).max() <= 1e-9 * max(float(np.ptp(y)), 1e-300):
            break
    return np.where(n > 0, level + own[who].mean(), np.nan), n


def thirds_of(case: _Case, s: SlopeSeries, amount: Variable, rho: float) -> Thirds:
    """What happens where there is little of the amount, and where there is much."""
    ok = case.known
    b = np.searchsorted(s.start, case.t, side="right") - 1
    ok = ok & (b >= 0) & (case.t <= s.end[np.maximum(b, 0)])
    a, unit = case.a[ok], None if case.unit is None else case.unit[ok]
    if unit is None:
        part, cuts = _in_thirds(a)
    else:  # every unit counts once
        _, first, who = np.unique(unit, return_index=True, return_inverse=True)
        part, cuts = _in_thirds(a[first])
        part = part[who.ravel()]
    text = [format_number(_plain(amount, q)) for q in cuts]
    label = [f"up to {text[0]}", *(f"{lo} to {hi}" for lo, hi in zip(text, text[1:])),
             f"above {text[-1]}"]
    k, m = len(label), s.center.size
    level, rows = np.empty((k, m)), np.empty((k, m))
    for i in range(k):
        mine = part == i
        level[i], rows[i] = _levels(b[ok][mine], case.y[ok][mine],
                                    None if unit is None else unit[mine], m)

    def moves(values: np.ndarray, weight: np.ndarray, **kw) -> GroupEffect:
        return gap_effect(_some(s, weight > 0, slope=values, spread=weight), case.c, case.kind,
                          rho=rho, **kw)

    with np.errstate(divide="ignore"):
        both = 1.0 / (1.0 / rows[1:] + 1.0 / rows[:-1])
    return Thirds(
        label, np.array([a[part == i].mean() for i in range(k)]), level, rows,
        [moves(level[i], rows[i]) for i in range(k)],
        [moves(level[i + 1] - level[i], both[i], drift=case.drift) for i in range(k - 1)])


def _reader(s: SlopeSeries, case: _Case, own: bool = False) -> np.ndarray:
    """Weights with which the slopes of all periods add up to their change at the date. With
    ``own`` they add up to the printed size, which knows how much neighbouring periods share."""
    u, step = s.center - case.c, np.diag(np.sqrt(s.spread / s.spread.mean()))
    post = (s.start >= case.c).astype(float) if case.kind == "jump" else np.clip(u, 0, None)
    X = np.c_[np.ones(u.size), u, post] if case.drift else np.c_[np.ones(u.size), post]
    if own and (rho := left_over(X, s.slope, s.spread, cautious=True)) > 0:
        step = step - rho * np.vstack([np.zeros(u.size), step[:-1]])
        step[0] *= np.sqrt(1 - rho**2)
    return np.linalg.pinv(step @ X)[-1] @ step


def _as_units_tell(case: _Case, s: SlopeSeries, e: GroupEffect) -> GroupEffect:
    """``e`` with a wider interval if the units say that less is known than the periods say.

    The ups and downs of the slopes show what differs from one period to the next. A county that
    lost its mine and never recovered is not among them, though another county might have lost
    it. That shows when the change is measured without one part of the units after the other."""
    if s.cells is None or not np.isfinite(e.estimate):
        return e
    cells, read = s.cells, _reader(s, case, own=True)
    k, part = min(cells.amount.size, PARTS), np.empty(cells.amount.size, dtype=int)
    part[np.argsort(cells.amount, kind="stable")] = np.arange(part.size) % k  # all have large ones
    left = np.array([read @ UnitCells(cells.value[m], cells.weight[m], cells.amount[m]).slopes(
        cells.amount[m][:, None])[:, 0] for m in (part != i for i in range(k))])
    se = float(np.sqrt((k - 1) * left.var()))
    half = float(stats.t.ppf(0.975, k - 2)) * se
    if not half > (e.ci[1] - e.ci[0]) / 2:
        return e
    return replace(e, se=max(se, e.se), ci=(e.estimate - half, e.estimate + half),
                   p_value=float(2 * stats.t.sf(abs(e.estimate) / se, k - 2)))


def handed_out(case: _Case, s: SlopeSeries, rng: np.random.Generator, draws: int = HAND_OUTS
               ) -> tuple[np.ndarray, float, np.ndarray]:
    """The same change when the amounts are handed out at random, its p-value, and how much the
    slope of every period then scatters. They go to other units, or to other rows of the period."""
    read = _reader(s, case)
    if s.cells is not None:
        amounts = np.tile(s.cells.amount[:, None], (1, draws))
        luck, own = s.cells.slopes(rng.permuted(amounts, axis=0)), read @ s.slope
    else:
        shared, ok = ready_for(case.t, case.y, case.a, split=case.c)
        _, off, rest = shared.around(case.y[ok])
        order = np.flatnonzero(np.isfinite(rest))
        order = order[np.argsort(shared.b[order], kind="stable")]
        off, rest = off[order], rest[order]
        b = np.unique(shared.b[order], return_inverse=True)[1].ravel()
        size = np.bincount(b, off**2) * shared.unit
        own = read @ (np.bincount(b, off * rest) / size)
        rest = rest - float(off @ rest / (off @ off)) * off  # what the amount always does
        luck = np.stack([np.bincount(b, off * rest[np.lexsort((rng.random(b.size), b))]) / size
                         for _ in range(int(np.clip(4e6 / b.size, 99, draws)))], axis=1)
    null = read @ luck
    p = float((1 + (np.abs(null) >= abs(own) * (1 - 1e-9)).sum()) / (null.size + 1))
    return null, p, luck.std(axis=1) if s.noise is None else np.sqrt(s.noise[0])


def held_out(
    case: _Case, independent: bool, rng: np.random.Generator, splits: int = SPLITS
) -> HeldOut:
    """Date the change on a random half of the units (or of the rows, if these are independent,
    or of the times) and measure it on the other half. Halves that are too short for that at the
    date in question are left out (see :func:`natex.sweep.local.held_out_check`)."""
    ok = case.known
    t, y, a = case.t[ok], case.y[ok], case.a[ok]
    unit = None if case.unit is None else case.unit[ok]
    if unit is not None and np.unique(unit).size >= 24:  # both halves with much and with little
        some = Halves(a, unit, rng, splits)
    elif unit is None and independent:
        some = Halves(np.argsort(np.lexsort((a, t))), None, rng, splits)
    else:
        some = Halves(t, None, rng, splits)

    for find, test in some:
        shared, usable = ready_for(t[find], y[find], a[find], None if unit is None else unit[find])
        if shared.reason is not None:
            some.short += 1
            continue
        one = shared.slopes(y[find][usable])
        scanner = shared.scanner(one, (case.kind,), None)

        def measured(c: float) -> tuple[float, float]:
            rows = test & ~in_between(t, find, c)
            s = slopes_of(t[rows], y[rows], a[rows], None if unit is None else unit[rows], split=c)
            if isinstance(s, str):
                return float("nan"), float("nan")
            e = gap_effect(s, c, case.kind, drift=case.drift)
            return e.estimate, e.p_value

        i, there = as_found(one.start, case.c)
        if i not in scanner.position or np.isnan(measured(there)[1]):
            continue
        c, sign = scanner.locate(one.slope, case.kind)
        if np.isfinite(c):
            some.seen.append((c, sign, *measured(c)))
    return summarise_halves(some.seen, some.drawn, some.short)


# ---------------------------------------------------------------------------------------
# what else could explain it
# ---------------------------------------------------------------------------------------


def _within(M: np.ndarray, *ids: np.ndarray | None) -> np.ndarray:
    """What is left of every column without the averages of units and of periods."""
    ids = [i for i in ids if i is not None]
    size = [np.maximum(np.bincount(i), 1) for i in ids]
    M = M - M.mean(axis=0)
    for _ in range(1 if len(ids) == 1 else 50):
        before = M
        for i, n in zip(ids, size):
            M = M - np.stack([np.bincount(i, col, n.size) / n for col in M.T], axis=1)[i]
        if np.abs(M - before).max() <= 1e-9 * max(np.abs(M).max(), 1e-300):
            break
    return M


def _columns(table: ColumnTable, t: Test, case: _Case) -> Iterator[tuple[str, np.ndarray]]:
    """Everything else that is known of the rows: the levels of a category, the yes or no of a
    group, or another amount as it was at first."""
    own = {table[k].source for k in (t.running, t.target, t.group)} | {t.unit} | set(table.about)
    known = case.known
    for name, labels in table.categories.items():
        if name not in own:
            text = np.array([str(v) for v in labels])
            levels, n = np.unique(text[known], return_counts=True)
            big = levels[np.argsort(-n, kind="stable")][:MOST_LEVELS]
            yield name, (text[:, None] == big[None, 1:]).astype(float)
    for g in table.of_kind("binary"):
        if g.source not in own and g.source not in table.categories and not g.law and (
                g.transform in ("flag", "level")):
            yield g.key, g.values[:, None]
    near = []
    for v in table.of_kind("numeric"):
        if v.source in own or v.law or not v.outcome:
            continue
        z = held(table, t.running, v.key, t.unit)
        both = known & np.isfinite(z)
        if both.sum() < 0.7 * known.sum() or not (z[both].std() > 0 and case.a[both].std() > 0):
            continue
        r = np.corrcoef(z[both], case.a[both])[0, 1] ** 2
        if r < ALIKE:  # else it is the same amount once more
            near.append((-r, len(near), v.key, z[:, None]))
    for _, _, key, z in sorted(near, key=lambda n: n[:2])[:MOST_OTHERS]:
        yield key, z


def held_fixed(table: ColumnTable, t: Test, case: _Case) -> dict[str, float]:
    """How much of the change is left if every other column may change what it does at that date,
    too? Counties with low wages are also poor, and a law for poor counties would look alike."""
    shared, ok = ready_for(case.t, case.y, case.a, case.unit, split=case.c)
    if shared.reason is not None:
        return {}
    if isinstance(shared, RowAmounts):
        rows, who = np.flatnonzero(ok)[shared.keep[shared.b]], None
        curve = shared.X[shared.keep[shared.b], 1:]
    else:
        rows, curve = np.flatnonzero(ok)[shared.use], None
        who = np.unique(case.unit[rows], return_inverse=True)[1].ravel()
    b = np.unique(np.searchsorted(shared.period["start"], case.t[rows], side="right"),
                  return_inverse=True)[1].ravel()
    u = case.t[rows] - case.c
    moves = np.c_[u, case.post(u)] if case.drift else case.post(u)[:, None]
    a = np.clip(case.a[rows], *np.quantile(case.a[rows], [0.01, 0.99]))
    base = np.c_[case.y[rows], a[:, None] * moves]
    if curve is not None:
        base = np.c_[base, a, curve]

    def left(M: np.ndarray) -> float:
        beta = np.linalg.lstsq(M[:, 1:], M[:, 0], rcond=1e-9)[0]
        return float(beta[moves.shape[1] - 1])

    out, alone = {}, _within(base, b, who)
    for name, z in _columns(table, t, case):
        z = z[rows]
        there = np.isfinite(z).all(axis=1)
        if there.sum() < 0.7 * there.size or z.shape[1] == 0:
            continue
        ref = left(alone) if there.all() else left(_within(
            base[there], b[there], None if who is None else who[there]))
        more = np.concatenate([z[there], *(z[there] * m[there, None] for m in moves.T)], axis=1)
        full = left(np.c_[_within(np.c_[base[there], more], b[there],
                                  None if who is None else who[there])])
        out[name] = full / ref if ref != 0 else float("nan")
    return out


def _shuffled(p: float, k: int) -> Check:
    """Is the change larger than when the same amounts belong to other rows or units?"""
    larger = round(p * (k + 1)) - 1
    return replace(_verdict(
        "placebo amounts", p, p <= 0.05,
        f"larger than in {k - larger if larger else 'all'} of {k} shuffles of the amounts (p = "
        f"{p:.2g})", f"{larger} of {k} shuffles of the amounts show a change at least as large "
        f"(p = {p:.2g})", "the amounts cannot be shuffled"), decisive=True)


def _no_wave(case: _Case, s: SlopeSeries) -> Check:
    """Are there simply good and bad times for those with much of the amount? The search allows the
    slope to drift, or to turn once. A course that turns more often is no jump either."""
    shared, _ = ready_for(case.t, case.y, case.a, case.unit, split=case.c)
    gain, over = shared.scanner(s, (case.kind,), case.c).against_waves(s.slope, case.kind, s.noise)
    wave = "a smooth course that goes up and down describes it"
    return replace(_verdict(
        "no wave", over if gain > 0 else np.nan, over >= min(gain / 2, WAVES),
        "a jump describes it better than any smooth course that goes up and down",
        f"{wave} {'almost as well' if over > 0 else 'better'}",
        "too little to describe, or too few periods"), decisive=True)


def _all_along(case: _Case, th: Thirds, own: float, told: list[str]) -> Check:
    """Does more of the amount mean more of the change, or do a few extreme rows make the slope?"""
    name = "all along the amount"
    if len(th.label) < 3:
        return Check(name, None, "too few different amounts to compare rows with little, more and "
                     "much of it")
    if np.isnan([e.estimate for e in th.change]).any():
        return Check(name, None, "too few rows with little or with much of it before or after "
                     "that date")
    ok, way = case.known, np.sign(own)
    low, high = np.quantile(case.a[ok], [0.1, 0.9])
    inner = case.change((case.a >= low) & (case.a <= high)) / own
    seen = ", ".join(f"{x} {where}" for x, where in zip(
        told, ("with the least", "in the middle", "with the most")))
    size = sum(e.estimate for e in th.step)
    back = [e for e in th.step if way * e.estimate < -0.25 * abs(size) and
            abs(e.estimate) > 1.64 * e.se]
    if back:
        return Check(name, False, f"the change does not grow with the amount: {seen}")
    if np.isfinite(inner) and inner <= REMAINS:
        return Check(name, False, "mostly gone without the tenth with the least and the tenth with "
                     f"the most of it: a few extreme {'rows' if case.unit is None else 'units'} "
                     "make the difference")
    return Check(name, True, f"the change grows with the amount: {seen}")


def _same_kind(case: _Case, s: SlopeSeries, own: float, unit: str | None, rows: str) -> Check:
    """Are the rows before and after of the same kind? New buyers who want other sizes are no
    change in what a size costs."""
    name = "same kind of rows"
    if case.unit is not None:
        ok = case.known
        ids, sides = case.unit[ok], case.t[ok] >= case.c
        n = np.stack([np.bincount(ids[sides == q], minlength=int(case.unit.max()) + 1)
                      for q in (0, 1)])
        seen = n.sum(axis=0) > 0
        stay = (n >= 0.25 * np.median(n[:, seen], axis=1)[:, None]).all(axis=0) & (n > 0).all(
            axis=0
        )
        if stay[seen].all():
            return Check(name, True, f"every {unit} is there before and after")
        left = case.change((case.unit >= 0) & stay[np.maximum(case.unit, 0)]) / own
        k = f"{int(stay.sum())} of {int(seen.sum())}"
        return _verdict(
            name, left, left > REMAINS, f"remains among the {k} that are there before and after "
            f"({unit})", f"mostly gone among the {k} that are there before and after ({unit})",
            f"too few that are there before and after ({unit})")
    shared, ok = ready_for(case.t, case.y, case.a, split=case.c)
    usual = shared.count.sum(axis=0) / shared.count.sum()
    alike = shared.slopes(case.y[ok], w=shared.weights_for(usual), independent=False)
    left = case.effect(alike).estimate / own
    average = shared.first[..., 0].sum(axis=1) / shared.count.sum(axis=1)
    moved = gap_effect(_some(s, np.ones(s.center.size, bool), slope=average[shared.keep],
                             spread=s.rows), case.c, "jump")
    other = moved.p_value <= 0.01 and abs(moved.estimate) >= 0.1  # standard deviations
    first = f"the amounts of the {rows} change at that date, too" if other else (
        f"the {rows} have the same amounts as before")
    return _verdict(
        name, left, left > REMAINS,
        f"{first}{', but' if other else ', and'} it remains when every period gets the same mix",
        f"{first}{', and' if other else ', but'} it is mostly gone when every period gets the same "
        "mix", "too few rows to compare the same mix of amounts")


def _measured_alike(case: _Case, s: SlopeSeries, own: float, rows: str) -> Check | None:
    """Are the amounts still recorded as exactly as before? If sellers begin to say how large a
    flat is, sizes get rounder and scatter more, and seem to matter less for the price.

    An error of the amount that has nothing to do with the outcome leaves the covariance of the two
    as it was. Only the slope gets flatter: it is the covariance divided by the variance of the
    amounts. So where these begin to scatter more or less, the covariance has to change too."""
    if case.unit is not None:
        return None
    name = "measured as before"
    a, t = case.a[case.known], case.t[case.known]
    a, late = np.clip(a, *amounts_between(a)), t >= case.c
    b = np.maximum(np.searchsorted(s.start, t, side="right") - 1, 0)
    off = np.abs(a - (np.bincount(b, a) / np.maximum(np.bincount(b), 1))[b])
    wider = stats.ttest_ind(off[late], off[~late], equal_var=False).pvalue <= 0.01
    a, cut = a[np.argsort(t, kind="stable")], int((~late).sum())
    k = min(cut, a.size - cut)
    before, after = np.unique(a[cut - k: cut]).size, np.unique(a[cut: cut + k]).size
    rounder = max(before, after) >= ROUNDER * min(before, after)
    if not (wider or rounder):
        return Check(name, True, "the amounts scatter as they did before")
    scatter = s.spread / s.rows
    left = case.effect(_some(s, np.ones(s.center.size, bool), slope=s.slope * scatter / np.average(
        scatter, weights=s.rows))).estimate / own
    less = own * float(np.average(s.slope, weights=s.spread)) < 0
    explained = bool(np.isfinite(left) and left <= REMAINS)
    how = (f"{format_number(after)} different amounts among {format_number(k)} {rows} from that "
           f"date on, {format_number(before)} among as many before" if rounder else
           f"from that date on the amounts scatter {off[late].mean() / off[~late].mean():.2g} "
           "times as much")
    return Check(
        name, not (explained or rounder), how + (
            f", and that explains most of the change if they are only recorded "
            f"{'less' if less else 'more'} exactly" if explained else
            ": they are recorded in another way" if rounder else
            ", but that does not explain the change"), decisive=explained)


def _fit_ratios(yes: np.ndarray, n: np.ndarray, a: np.ndarray, moves: np.ndarray, odds: bool
                ) -> np.ndarray:
    """How the logarithm of an average (or of the odds of a share) follows the amount times each
    of the ``moves``, besides a level for every class of amounts and every period.

    ``yes`` adds up the outcome and ``n`` the rows of every class and period, ``a`` is their
    average amount. Iterated least squares; NaN if there is too little to compare."""
    here, before = n > 0, None
    while before is None or (here != before).any():
        before = here  # without a single yes there is no ratio, and without a no there are no odds
        for some in (here & (yes > 0), *([here & (yes < n)] if odds else [])):
            here = here & some.any(axis=0) & some.any(axis=1)[:, None]
    k, p = np.nonzero(here)
    none = np.full(moves.shape[1], np.nan)
    if np.unique(k).size < 3 or np.unique(p).size < 4:
        return none
    n, yes, a = n[here], yes[here], a[here]
    D = np.c_[k[:, None] == np.unique(k), p[:, None] == np.unique(p), a, a[:, None] * moves[p]]
    usual = yes.sum() / n.sum()
    mean = (yes + usual) / (n + 1)
    level = np.log(mean / (1 - mean) if odds else mean)
    for _ in range(100):
        slope = mean * (1 - mean) if odds else mean
        w = np.sqrt(n * slope)
        beta = np.linalg.lstsq(D * w[:, None], (level + (yes / n - mean) / slope) * w,
                               rcond=1e-10)[0]
        before, level = level, np.clip(D @ beta, -30, 30)
        mean = 1 / (1 + np.exp(-level)) if odds else np.exp(level)
        if np.abs(level - before).max() < 1e-6:
            return beta[-moves.shape[1]:]
    return none


def _as_ratios(case: _Case, s: SlopeSeries, odds: bool, top: float) -> float:
    """The change of the slope if not the outcome but the logarithm of its average (or of its odds)
    follows the amount. One zero has no logarithm, so rows with similar amounts are put together."""
    shared, ok = ready_for(case.t, case.y, case.a, case.unit, split=case.c)
    y, u, own = case.y[ok] / top, s.center - case.c, None
    if isinstance(shared, RowAmounts):
        n, yes, a = (v[shared.keep].T for v in (
            shared.count, shared._sums(y), shared.first[..., 0]))
        a = a / np.maximum(n, 1)
    else:
        size = shared.shape[0] * shared.shape[1]
        n, yes = (np.bincount(shared.cell, v, size).reshape(shared.shape) for v in (
            None, y[shared.use]))
        k = min(shared.shape[0], CLASSES_OF_UNITS)
        kind = np.unique(np.searchsorted(np.quantile(shared.amount, np.arange(1, k) / k),
                                         shared.amount, side="right"), return_inverse=True)[1]
        own = np.eye(int(kind.max()) + 1)[:, kind.ravel()]  # classes × units
        a = np.tile((own @ shared.amount / own.sum(axis=1))[:, None] / shared.unit, n.shape[1])
        if not odds:  # a town that is there in some years only counts by its own size
            n = n * (yes.sum(axis=1) / np.maximum(n.sum(axis=1), 1))[:, None]
        n, yes = own @ n, own @ yes
    moves = np.c_[u, case.post(u)] if case.drift else case.post(u)[:, None]
    yes = np.clip(yes, 0, n) if odds else np.maximum(yes, 0)
    return float(_fit_ratios(yes, n, a, moves, odds)[-1]) / shared.unit


def _in_percent(case: _Case, s: SlopeSeries, v: Variable, low: float, own: float) -> Check | None:
    """If everything gets dearer by a tenth, what costs more goes up by more. That is one change
    for all and has nothing to do with the amount. A share that is near 0% or 100% has no room to
    move, so shares are compared in odds. None where neither makes sense (``low``: the smallest
    value of the outcome)."""
    share, usual = v.kind == "binary" or v.top is not None, float(case.y[case.known].mean())
    if logs_of(v) is not None or low < 0:
        return None
    if share:
        top = v.top or 1.0
        usual /= top
        left = _as_ratios(case, s, True, top) * usual * (1 - usual) / (own / top)
        return replace(_verdict(
            "in odds, too", left, left > REMAINS,
            "it is no matter of how much room a share has to move: the odds change by another "
            "factor as well",
            "in odds all change alike: a share that is near 0% or 100% has less room to move",
            "too few cases to compare odds"), decisive=True)
    if low > 0 and (case.y[case.known] > 0).all():
        with np.errstate(invalid="ignore", divide="ignore"):
            left = case.change(y=np.log(np.where(case.y > 0, case.y, np.nan))) / (own / usual)
    else:
        left = _as_ratios(case, s, False, 1.0) / (own / usual)
    return replace(_verdict(
        "in percent, too", left, left > REMAINS,
        "those with more of the amount change by another percentage as well",
        "in percent all change alike: where the values are larger anyway, the same percentage is "
        "more", "too few values to compare percentages"), decisive=True)


# ---------------------------------------------------------------------------------------
# one change, told once
# ---------------------------------------------------------------------------------------


def side_by_side(case: _Case, s: SlopeSeries, z: np.ndarray, rho: float = 0.0
                 ) -> tuple[GroupEffect, GroupEffect] | None:
    """The change of what goes with the amount and of what goes with another column ``z``, a group
    or another amount, if both count at once in every period. Two columns that hang together
    share what they say, and neither gets it. None if nobody can tell them apart."""
    b = np.searchsorted(s.start, case.t, side="right") - 1
    ok = case.known & np.isfinite(z) & (b >= 0) & (case.t <= s.end[np.maximum(b, 0)])
    m, b, y = s.center.size, b[ok], case.y[ok]
    X = np.c_[np.ones(b.size), case.a[ok], z[ok]]
    size = X.std(axis=0)
    if b.size < FEWEST_ROWS or not size[1:].min() > 0:
        return None
    X[:, 1:] = (X[:, 1:] - X[:, 1:].mean(axis=0)) / size[1:]
    who = None if case.unit is None else np.unique(case.unit[ok], return_inverse=True)[1].ravel()
    gram = np.stack([[np.bincount(b, X[:, i] * X[:, j], m) for j in range(3)] for i in range(3)]
                    ).transpose(2, 0, 1)
    n = gram[:, 0, 0]
    apart = np.linalg.det(gram) > 1e-6 * np.maximum(n, 1) ** 3  # else one follows from the other
    if apart.sum() < FEWEST_PERIODS:
        return None
    turn = np.zeros_like(gram)
    turn[apart] = np.linalg.inv(gram[apart])
    level, beta = np.zeros(0 if who is None else int(who.max()) + 1), None
    for _ in range(1 if who is None else 100):
        rest = y if who is None else y - level[who]
        moment = np.stack([np.bincount(b, X[:, i] * rest, m) for i in range(3)], axis=1)
        old, beta = beta, np.einsum("pij,pj->pi", turn, moment)
        if who is None or old is not None and np.abs(beta - old).max() <= 1e-8 * np.ptp(y):
            break
        use = apart[b]
        level = np.bincount(who[use], (y - (X * beta[b]).sum(axis=1))[use], level.size) / (
            np.maximum(np.bincount(who[use], minlength=level.size), 1))
    return tuple(gap_effect(_some(s, apart, slope=beta[:, i], spread=np.where(
        apart, 1 / np.maximum(turn[:, i, i], 1e-300), 0.0)), case.c, case.kind, rho=rho,
        drift=case.drift) for i in (1, 2))


def _case_of(table: ColumnTable, t: Test) -> _Case:
    a, ids = (
        held(table, t.running, t.group, t.unit),
        None if t.unit is None else table.units[t.unit],
    )
    v = outcome_of(table, t.running, t.target, a, ids, break_at=(t.cutoff, t.kind))
    return _Case(table[t.running].values, v.values, a, ids, t.cutoff, t.kind, t.df > 0)


def _better(table: ColumnTable, t: Test, o: Test, ask: Callable[[ColumnTable, Test], Test]
            ) -> Test | None:
    """Which of two breaks of one outcome at one date is only the other one once more? None if each
    of them has something of its own to say.

    A group that moved, and an amount that is high in this group; two amounts that go together;
    the average of all rows, and those with much of an amount."""
    case = _case_of(table, t)
    s = case.slopes()
    if s is None:
        return None
    if o.design == "its":
        e, a = case.effect(s, rho=t.rho), case.a
        th = thirds_of(case, s, table[t.group], t.rho)
        calm = min((0, -1), key=lambda i: abs(th.change[i].estimate))
        more = (
            e.estimate
            * (np.clip(a, *amounts_between(a[case.known])) - th.amount[calm])
            * case.post(case.t - case.c)
        )
        y = table[t.target]
        rest = replace(y, values=y.values - np.where(np.isfinite(more), more, np.nan))
        apart = replace(table, _along={}, _cycles={}, variables=[
            rest if v is y else v for v in table.variables])
        return None if ask(apart, o).p_value <= 0.05 else o
    if o.design == "exposure":
        z = held(table, o.running, o.group, o.unit)
    else:
        z = table[o.group].values
        if o.design == "dose":  # how far every unit moved it from before that date to after it
            d = pd.DataFrame({"u": table.units[o.unit], "z": z})
            after = table[o.running].values >= t.cutoff
            means = [d[side].groupby("u")["z"].mean() for side in (after, ~after)]
            z = d["u"].map(means[0] - means[1]).where(d["u"] >= 0).to_numpy(dtype=float)
        if o.design == "policy":  # everybody who ever takes it up
            ids = table.units[o.unit]
            z = np.where(ids >= 0, np.isin(ids, np.unique(ids[(z == 1) & (ids >= 0)])), np.nan)
    both = side_by_side(case, s, z, t.rho)
    if both is None:  # they say the same
        return t if o.design != "exposure" or o.p_value <= t.p_value else o
    p, q = (e.p_value if np.isfinite(e.p_value) else 1.0 for e in both)

    def left(i: int, case: _Case, s: SlopeSeries | None) -> float:
        """The share of its change that one of them has next to the other."""
        alone = np.nan if s is None else case.effect(s, rho=t.rho).estimate
        return both[i].estimate / (alone * np.nanstd(case.a[case.known]))

    if p <= 0.05 and o.design == "did" and table[o.group].members:
        moved = replace(case, a=z)  # the search put together units that changed most, some by luck
        if not left(1, moved, moved.slopes()) >= HALF:
            return o
    if q <= 0.05 and not left(0, case, s) >= STAYS:
        # a small rest, or one with the opposite sign, is what the two do not share by luck
        return t
    steps = o.design == "dose"  # each unit took them at its own date: more than z can say
    return None if max(p, q) <= 0.05 or steps and p < q else t if q <= p else o


def amount_or_group(
    table: ColumnTable, events: list, ask: Callable[[ColumnTable, Test], Test],
) -> tuple[list, int]:
    """Tell a change once that was found along an amount and also in another way, and as what
    explains it better; and how many breaks go for that. ``ask`` repeats a test at its own date.

    Counties with low wages are also poor and in the South. If the South moved, wages say it once
    more, but less well. And where pay depends more on size, size also depends more on pay."""
    def same_time(t: Test, o: Test) -> bool:
        return t.running == o.running and t.cutoff_ci[0] <= o.cutoff_ci[1] and (
            o.cutoff_ci[0] <= t.cutoff_ci[1])

    def mirrored(t: Test, o: Test) -> bool:
        return o.design == "exposure" and (table[t.target].source, table[t.group].source) == (
            table[o.group].source, table[o.target].source)

    def drop(e, t: Test, winner) -> None:
        e.members = [m for m in e.members if m is not t]
        if t is e.lead and e.members:
            e.lead = min(e.members, key=lambda m: m.p_value)
        winner.parts += [t, *(e.parts if not e.members else [])]

    kept, gone = [e for e in events if e.lead.design != "exposure"], 0
    for e in sorted((e for e in events if e.lead.design == "exposure"),
                    key=lambda e: e.lead.p_value):
        for o in list(kept):
            if o.lead.design not in ("its", "did", "policy", "dose", "exposure"):
                continue
            for t in list(e.members):
                for x in [x for x in o.members if same_time(t, x) and x.group != t.group]:
                    if mirrored(t, x):
                        less = t if x.p_value <= t.p_value else x
                    elif x.target == t.target:
                        less = _better(table, t, x, ask)
                    else:
                        continue
                    if less is not None:
                        gone += 1
                        drop(*((e, t, o) if less is t else (o, x, e)))
                    if less is t:
                        break
            if not o.members:
                kept.remove(o)
        if e.members:
            kept.append(e)
    return kept, gone


# ---------------------------------------------------------------------------------------
# words
# ---------------------------------------------------------------------------------------


def _more(v: Variable, d: float) -> str:
    """How much more goes with a step: 3.1 more, 12% less, 0.8 points more."""
    word = "more" if d > 0 else "less"
    base, ends = logs_of(v), _ends(v)
    if base is not None:
        r = base**d
        return "no change" if abs(r - 1) < 5e-4 else (
            f"{format_number(round(r, 1))} times as much" if r >= 2 else f"{_percent(r)} {word}")
    if ends is not None and ends.unit:
        return f"{_steepness(v, abs(d))[1:]} {word}"
    return f"{format_number(abs(d))} {word}" if d else "no change"


def _size_of(v: Variable, d: float) -> str:
    """The same behind "that is": 3.1 points higher."""
    said = _more(v, d)
    return said.replace("times as much", "times as high").replace(" more", " higher").replace(
        " less", " lower")


def _two_slopes(v: Variable, a: float, b: float) -> tuple[str, str]:
    """Both in the same form: −0.6% and +19%, or 0.99x and 2.1x."""
    base = logs_of(v)
    if base is not None and max(base**a, base**b) >= 2:
        return tuple(_factors(base**a, base**b))
    return _slopes(v, a, b)


def _told_step(v: Variable, e: Effect, kind: str, per: str) -> Told:
    """A change of a slope in words, for one step of the amount."""
    if kind == "kink":
        left, right = _two_slopes(v, e.left, e.right)
        low, high = (_steepness(v, e.left + q) for q in e.ci)
        return Told(f"{left} {per}", f"{right} {per}", f"{right} instead of {left} {per}", low,
                    f"{high} {per}", f"{low} to {high}", of="second slope",
                    note=log_note(v).strip())
    base, ends = logs_of(v), _ends(v)
    if base is not None:
        interval = " to ".join(_factors(*(base**q for q in e.ci)))
    elif ends is not None and ends.unit:
        interval = " to ".join(_steepness(v, q) for q in e.ci).replace(" points", "", 1)
    else:
        interval = " to ".join(map(format_number, e.ci))
    known = np.isfinite(e.left)
    left, right = _two_slopes(v, e.left, e.right) if known else ("", "")
    return Told(left, right, _more(v, e.estimate), *(_more(v, q) for q in e.ci),
                interval if np.isfinite(e.ci).all() else "not known", note=log_note(v).strip())


def _sentence(t: Test, v: Variable, e: Effect, told: Told, dose: Dose, at: str, rows: str) -> str:
    the = _the(v, rows)
    if t.kind == "kink":
        make = "make" if dose.many else "makes"
        what = f"the difference in {the} that {dose.words} {make}"
        return _answer(
            t, e, told, f"After {at} {what} changes by {told.right} instead of {told.left} (95% "
            f"interval {told.interval}).",
            f"{capitalized(what)} changes by {told.left} before {at} and by {told.right} "
            "afterwards", "bend")
    than = "as" if " times as " in told.size else "than"
    if v.kind == "binary":
        gain = f"a {name_of(v, rows)} that is {_size_of(v, e.estimate)} than before"
    elif v.base is not None:
        gain = f"a typical value behind {v.key} that is {_size_of(v, e.estimate)} {than} before"
    else:
        gain = f"{told.size} {v.key} {than} before"
    now = f": {told.right} instead of {told.left}" if told.left else ""
    no = f"{capitalized(dose.words)} {dose.go} with {told.left} in {the} before {at} and with " \
        f"{told.right} from then on" if told.left else (
            f"What {dose.words} {dose.go} with in {the} changes by "
            f"{_steepness(v, e.estimate)} in {at}")
    return _answer(t, e, told, f"From {at} on, {dose.words} {dose.go} with {gain} (95% interval "
                   f"{told.interval}){now}.", no, "jump")


# ---------------------------------------------------------------------------------------
# the finding
# ---------------------------------------------------------------------------------------


def examine_exposure(
    table: ColumnTable, t: Test, r: Variable, rng: np.random.Generator,
) -> Finding:
    """An outcome depends on an amount in another way from some date on."""
    amount, rows, c = table[t.group], table.rows_are, t.cutoff
    a, ids = held(table, r.key, t.group, t.unit), None if t.unit is None else table.units[t.unit]
    v = outcome_of(table, r.key, t.target, a, ids, break_at=(c, t.kind))
    case = _Case(r.values, v.values, a, ids, c, t.kind, t.df > 0)
    s = slopes_of(case.t, case.y, case.a, ids, split=c, places=[
        who for name, who in table.units.items() if name != v.source])
    if isinstance(s, str):
        raise TooLittle(s)
    gap = _as_units_tell(case, s, case.effect(s, rho=t.rho, own=True))
    own, reach = gap.estimate, float(max(c - s.center[0], s.center[-1] - c))
    dose, th = dose_of(amount, a), thirds_of(case, s, amount, t.rho)
    estimates = {1.0: own} | {
        m: case.effect(_some(s, np.abs(s.center - c) <= m * reach)).estimate
        for m in (0.4, 0.6, 0.8)
    }
    ratio = np.array([q / own for m, q in estimates.items() if m != 1.0 and np.isfinite(q)])
    fit = local_fit(s.center, s.slope, c, t.kind, weight=s.spread, rho=t.rho)
    fake = placebo_cutoffs(s.center, s.slope, c, t.kind, fit.bandwidth, weight=s.spread, rho=t.rho)
    null, p_null, scatter = handed_out(case, s, rng)
    halved = held_out(case, s.noise is not None and s.cells is None, rng)
    labels = {k: q for k, q in table.categories.items()
              if k not in (r.source, v.source, amount.source)}
    if t.unit is not None:
        labels[t.unit] = table.labels(t.unit)
    drop = drop_groups(case.change, case.known, labels)
    fixed = held_fixed(table, t, case)
    drifting = case.drift and gap.pretrend_p <= 0.05
    pace, per = _pace(r)
    unit = "" if t.kind == "jump" else f" {per}"
    way = f"the difference that {amount.key} makes"
    # the end where less happens: if that changes as well, something happened to everybody
    calm = min((th.change[0], th.change[-1]), key=lambda e: abs(np.nan_to_num(e.estimate)))
    together = calm.p_value <= 0.01 and abs(calm.estimate) >= abs(
        own * (th.amount[-1] - th.amount[0]))
    moved = [f"{_steepness(v, q.estimate * (pace if t.kind == 'kink' else 1.0))}{unit}"
             for q in th.change]
    least = f"by {moved[0] if calm is th.change[0] else moved[-1]} at least"
    checks = [
        parallel_before(
            gap.course_p, f"{way} was drifting before, but steadily, and that drift is taken out "
            f"(p = {gap.course_p:.2g} for a change of course)",
            f"{way} already changed course before (p = {gap.course_p:.2g})",
        ) if drifting else parallel_before(
            gap.pretrend_p, f"{way} was not already drifting before (p = {gap.pretrend_p:.2g})",
            f"{way} was already drifting before (p = {gap.pretrend_p:.2g})"),
        _shuffled(p_null, null.size),
        *([_bends_most(fake, "dates", most_elsewhere(fit))] if t.kind == "kink" else [
            _placebo(fake.p_value, fake.effects.size, "dates"), _no_wave(case, s)]),
        _verdict(CALM, calm.p_value, not together,
                 f"the {rows} at the other end change less at that moment, or not at all",
                 f"{rows} with little and with much of it all change at that moment ({least}): "
                 "something happened to everybody",
                 "too few different amounts to see what happens at the other end"),
        _sharp(t, True),
        _window(estimates, bool(ratio.size and np.all((ratio > 0.4) & (ratio < 2.5)))),
        _held_out(halved),
        _one_group(drop),
        _others("other variables", fixed, "other columns")[0],
        _all_along(case, th, own, moved),
        _same_kind(case, s, own, t.unit, rows),
        *(q for q in [_measured_alike(case, s, own, rows), _in_percent(
            case, s, v, float(np.nanmin(table[t.target].values)), own)] if q is not None),
        _size(gap.ci),
    ]
    times = dose.step * (pace if t.kind == "kink" else 1.0)
    before = gap.line[1] if t.kind == "kink" else gap.line[0] if ids is None else float("nan")
    e = Effect(dose.step * own, dose.step * gap.se, tuple(dose.step * q for q in gap.ci),
               dose.step * before, dose.step * (before + own))
    shown = replace(e, **{k: getattr(e, k) * times / dose.step for k in (
        "estimate", "left", "right")}, ci=tuple(q * times / dose.step for q in e.ci))
    told = _told_step(v, shown, t.kind, per)
    end, up = "high", own > 0  # the end that moved more leads
    if abs(th.change[0].estimate) > abs(th.change[-1].estimate):
        end, up = "low", not up
    where, the = _where(r, t), _the(v, rows)
    opposite = "low" if end == "high" else "high"
    there = f"where {amount.key} is {end}, compared with where it is {opposite}"
    if t.kind == "jump":
        headline = _title(t, f"A {'jump' if up else 'drop'} in {the} {where} {there}",
                          f"jump in {the} {where} {there}")
    else:
        headline = _title(t, f"The trend in {the} bends {'upward' if up else 'downward'} {where} "
                          f"{there}", f"bend in the trend of {the} {where} {there}")
    if together and t.clear:
        verb = {"jump": ("jumps", "drops"), "kink": ("bends upward", "bends downward")}[t.kind]
        headline = (f"{capitalized(the)} {verb[calm.estimate < 0]} {where}, and "
                    f"{'more' if calm.estimate * (own if end == 'high' else -own) > 0 else 'less'} "
                    f"where {amount.key} is {end}")
    sentence = _sentence(t, v, shown, told, dose, where.partition(" ")[2], rows)
    ends = [(word, th.label[i], moved[i]) for word, i in (("most", -1), ("least", 0))
            if t.clear and np.isfinite(th.change[i].estimate)]
    if ends:
        what = _average(v, rows) if t.kind == "jump" else f"the slope of {the}"
        sentence += (f" In the {th.name} with the {ends[0][0]} {amount.key} ({ends[0][1]}) {what} "
                     f"changes by {ends[0][2]} at that date" + "".join(
                         f", in the {th.name} with the {word} ({label}) by {by}"
                         for word, label, by in ends[1:]) + ".")
    if ids is not None and np.isnan(a[(ids >= 0) & np.isfinite(amount.values)]).any():
        sentence += (f" Every {t.unit} counts with the {amount.key} that it had at first. The time "
                     "in which that was measured is left out.")
    here = int(case.known.sum())
    sentence += _starts_later(r, t) + _left_out(
        here - int(s.rows.sum()), here, rows, "there are too few others with another amount in "
        f"the same period{'' if ids is None else f', or no second row of the same {t.unit}'}")
    sentence += season_words(v.season)
    usual = (f"the difference that {amount.key} makes would otherwise have gone on to change at "
             "the same pace") if drifting else f"{the} would otherwise have gone on to depend on " \
        f"{amount.key} as before"
    return Finding(
        t, e, checks, grade_of(checks, comparison=not drifting), headline,
        " ".join(sentence.split()),
        f"{CAUSAL} {usual}, and nothing else that goes along with {amount.key} began to matter at "
        "that moment.",
        comparison=not drifting,
        evidence={"placebo": dose.step * null, "widths": {m: dose.step * q for m, q in
                                                          estimates.items()},
                  "series": s, "scatter": scatter, "per_step": dose, "thirds": th, "end": end,
                  "held_out": halved.cutoffs,
                  "held_out_effect": halved.effect, "parallel": gap.parallel,
                  "gap_line": gap.line, "values": v, "season": v.season, "pace": (pace, per),
                  "beside": ("amounts shuffled", "The same bend by luck")})


# ---------------------------------------------------------------------------------------
# pictures
# ---------------------------------------------------------------------------------------


def _slopes_at(f: Finding, u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """What goes with one step of the amount, as fitted: as before the date, and as it is."""
    level, drift = (f.evidence["per_step"].step * q for q in f.evidence["gap_line"])
    level = 0.0 if f.evidence["series"].cells is not None else level  # units: against before
    usual = level + drift * u
    return usual, usual + f.effect.estimate * (
        (u >= 0) if f.test.kind == "jump" else np.clip(u, 0, None))


def _per_step(f: Finding, v: Variable, rows: str, more: str = "") -> str:
    """What is drawn: "Rent for each additional 10 units of size"."""
    against = "" if f.evidence["series"].cells is None else ", compared with before"
    return f"{capitalized(name_of(v, rows))} for {f.evidence['per_step'].words}{more}{against}"


def draw_exposure(plt, table: ColumnTable, f: Finding):
    """The course of the outcome where there is little of the amount and where there is much."""
    t, e, c = f.test, f.evidence, f.test.cutoff
    r, v, amount, s, th = (table[t.running], e["values"], table[t.group], e["series"], e["thirds"])
    after, u, dose = s.start >= c, s.center - c, e["per_step"]
    whose = "" if s.cells is None else f" of {s.cells.amount.size:,} units ({t.unit})"
    note = (
        f"Difference-in-differences with an amount · {int(s.rows.sum()):,} {table.rows_are}{whose}"
    )
    fig, (ax, side) = canvas(plt, f.headline, textwrap.shorten(note, 120, placeholder=" ..."))
    share, k = v.kind == "binary", len(th.label)
    gain = f.effect.estimate / dose.step * float(th.amount[-1] - th.amount[0])
    gain *= after if t.kind == "jump" else np.clip(u, 0, None)
    level, there = th.level.copy(), th.rows > 0
    low, high = np.nanquantile(level, [0.01, 0.99])
    base = np.zeros(k)
    # else nobody sees it: large and small are far apart
    if np.abs(gain).max() < 0.2 * (high - low):
        base = np.array([np.average(y[m], weights=n[m]) if (m := there_ & ~after).any() else np.nan
                         for y, n, there_ in zip(level, th.rows, there)])
    level = level - base[:, None]
    colours = [SIDES[0], *([MUTED] if k == 3 else []), SIDES[1]]
    lines, lead = {}, k - 1 if e["end"] == "high" else 0
    for i in (*range(1, k - 1), 0, k - 1):  # the two ends on top
        x, y, n = s.center[there[i]], level[i, there[i]], th.rows[i, there[i]]
        dots(ax, x, y, colours[i], 24)
        for part in (~after[there[i]], after[there[i]]):
            lines[i] = x[part], _smooth(x[part], y[part], n[part]) if part.any() else y[part]
            ax.plot(*lines[i], color=colours[i], linewidth=2.3, zorder=4)
    x, y = lines[lead]
    usual = y - np.interp(x, s.center, gain) * (1 if lead else -1)
    usual = np.clip(usual, *((0, 1) - base[lead])) if share else usual
    ax.plot(x, usual, color=colours[lead], linewidth=1.8, dashes=(3, 2), zorder=4)
    cut_line(ax, cut_place(r, t), cut_words(r, t))
    ax.set_ylim(*limits(level[there], *(q[1] for q in lines.values()), usual,
                        share=share and not base.any()))
    ax.grid(True, axis="y")
    names = {0: f"lowest {th.name} ({th.label[0]})", 1: "middle third",
             k - 1: f"highest {th.name} ({th.label[-1]})"}
    handles = [plt.Line2D([], [], color=colours[i], linewidth=2.3, marker="o", markersize=5,
                          markeredgecolor="white", label=names[i]) for i in range(k)]
    handles.append(plt.Line2D([], [], color=colours[lead], linewidth=1.8, dashes=(3, 2),
                              label="without the change"))
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.076, 0.055), ncols=k + 1,
               fontsize=9, frameon=False, labelcolor=INK, alignment="left", columnspacing=1.6,
               title=textwrap.shorten(amount.key, 90, placeholder=" ..."), title_fontsize=9)
    format_axis(ax.xaxis, r, r.key)
    value_axis(ax.yaxis, v, table.rows_are)
    if base.any():
        name = f"{ax.get_ylabel()}\nagainst its average before{change_axis(ax.yaxis, v)}"
        ax.set_ylabel(name)
    if t.kind == "kink":
        _placebo_panel(side, f, "bend", v)
        return fig
    usual, _ = _slopes_at(f, u)
    flat = dose.step * s.slope - (usual - usual[np.abs(u).argmin()])  # its drift is taken out
    level = float(np.average(_slopes_at(f, np.zeros(1))[0]))
    if s.cells is not None:
        flat = flat - dose.step * e["gap_line"][0]
    raincloud(side, [flat[~after], flat[after]], labels=("before", "after"),
              colors=(MUTED, MUTED),  # the other colours tell little from much here
              marks=[level, level + f.effect.estimate])
    side.axhline(0, color=AXIS, linewidth=1)
    side.set_title(textwrap.fill(_per_step(f, v, table.rows_are, change_axis(side.yaxis, v)),
                                 44), loc="left", color=SOFT_INK)
    side.set_xlabel("one dot per period")
    return fig


def draw_slopes(plt, table: ColumnTable, f: Finding):
    """What goes with one step of the amount in every period, with its noise; and the same change
    when the amounts are handed out at random."""
    t, e = f.test, f.evidence
    r, v, s, dose = table[t.running], e["values"], e["series"], e["per_step"]
    fig, (ax, side) = plt.subplots(1, 2, figsize=(10.4, 3.1), width_ratios=(1.7, 1.0))
    fig.subplots_adjust(left=0.085, right=0.985, bottom=0.17, top=0.8, wspace=0.2)
    after, u = s.start >= t.cutoff, s.center - t.cutoff
    y, noise = dose.step * s.slope, 1.96 * dose.step * e["scatter"]
    if s.cells is not None:
        y = y - dose.step * e["gap_line"][0]
    usual, now = _slopes_at(f, u)
    for m, colour in ((~after, SIDES[0]), (after, SIDES[1])):
        ax.vlines(s.center[m], (y - noise)[m], (y + noise)[m], color=colour, linewidth=1.2,
                  alpha=0.45, zorder=2)
        dots(ax, s.center[m], y[m], colour, 30)
        ax.plot(s.center[m], now[m], color=colour, linewidth=2.2, zorder=4)
    ax.plot(s.center[after], usual[after], color=SIDES[0], linewidth=1.6, dashes=(3, 2), zorder=4)
    ax.axhline(0, color=AXIS, linewidth=1)
    cut_line(ax, cut_place(r, t), cut_words(r, t))
    ax.set_ylim(*limits(y, y - noise, y + noise, now, usual) if noise.max() < 3 * np.ptp(y) else
                limits(y, now, usual))
    ax.grid(True, axis="y")
    format_axis(ax.xaxis, r, "")
    ax.set_title(textwrap.fill(_per_step(
        f, v, table.rows_are, ", period by period, with its 95% range" + change_axis(ax.yaxis, v)),
        78), loc="left", color=SOFT_INK, pad=16)
    _elsewhere(fig, side, f, v)
    return fig


__all__ = ["Dose", "Thirds", "amount_or_group", "dose_of", "draw_exposure", "draw_slopes",
           "examine_exposure", "handed_out", "held_fixed", "held_out", "side_by_side", "thirds_of"]
