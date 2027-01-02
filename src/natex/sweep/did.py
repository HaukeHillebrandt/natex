"""Difference-in-differences: a group leaves the common path, or a policy switches on.

``group_break``      Repeated cross-sections or panels, no policy column: does
                     the gap between one group and everybody else jump or bend
                     at some date? Everything common to both groups in a period
                     — shocks, seasons, growth — cancels in the gap. The identifying
                     assumption is a gap that is flat or drifts gently (a trend or
                     one slow bend) with autocorrelated noise, so steadily
                     diverging trends are not mistaken for an effect.

``movers``           Which categories break at a given date, and which do not? The
                     latter are the comparison group of the former.

``adoption_effect``  A panel with a policy column that switches on: compares
                     each treated unit with what its own fixed effect and the
                     untreated units' time effects imply (the imputation
                     estimator of Borusyak, Jaravel and Spiess 2024). Unlike
                     two-way fixed effects it stays unbiased under staggered
                     adoption with effects that grow. The p-value re-assigns
                     whole adoption histories across units (Fisher's exact test
                     of "no effect on anyone"), which needs no asymptotics, keeps
                     each unit's autocorrelation intact and works with a single
                     treated unit. A history includes when its unit was seen: a
                     programme of one year is judged by single years of others.
                     Changes are measured by how restless their units are: a small
                     state moves more from year to year than a large one.
                     Only units that were there at the right time can be given a
                     history. Few ways to hand them out are all gone through.

``two_periods``      Two groups, before and after: the textbook case. Did one group
                     change by more than the other?
"""

from __future__ import annotations

from collections.abc import Hashable
from dataclasses import dataclass, field, replace
from itertools import combinations
from math import comb

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import gammaln

from natex.sweep.breaks import (
    BreakScanner,
    BreakTest,
    bin_series,
    tail_p_value,
    untestable,
)
from natex.sweep.local import (
    SPLITS,
    Halves,
    HeldOut,
    _wls,
    as_found,
    in_between,
    left_over,
    local_fit,
    summarise_halves,
)
from natex.sweep.spells import SPELL, Course, Scanners, in_gap, of_gap, spell_size, steady

MIN_GROUP = 16  # rows of either side
SHARED = 10  # periods with rows of both sides. A unit of a panel has one row in each: these will do
BESIDE = 4  # periods on either side of a break: two breaks of a series are not nearer
DID_BINS = 60
PANEL_BINS = 120  # the same where every unit has a row in each period
MOST_GROUPS = 60  # enough for the states of the US; a table can have thousands of counties
INSIDE_DF = 30  # rows beyond the averages that a group needs to show how noisy they are
GAP_DF = 2  # the gap between groups may drift gently; anything wigglier is AR(1) noise
COURSE = 8  # highest degree of the curve that all rows of two groups follow (chosen by BIC)
REACH = 1.5  # usual bins: rows with nobody of the other group that near in time are left out
MATTERS = 0.15  # below this p-value the policy is handed out up to ``MORE`` times as often
MORE = 10
CELLS = 2e6  # units × periods × assignments: less than a second
ALONE = 2e6  # units × periods × units left out in turn


@dataclass(frozen=True)
class GroupSeries:
    """Mean outcome of one group and of everybody else on a common time grid."""

    center: np.ndarray
    start: np.ndarray
    end: np.ndarray
    treated: np.ndarray
    control: np.ndarray
    n_treated: np.ndarray
    n_control: np.ndarray
    noise: tuple[np.ndarray, float] | None = None  # variance of every gap between the averages,
    # if the rows are independent, and its degrees of freedom; None: too few rows per period
    lost: int = 0  # rows left out: at that time one of the two has none
    used: np.ndarray | None = None  # which rows are not, of those that the series was made from
    panel: bool = False  # has every unit a row in each period?
    turns: bool = False  # the same, but the two are hardly ever there in the same one

    @property
    def difference(self) -> np.ndarray:
        return self.treated - self.control

    @property
    def weights(self) -> np.ndarray:
        return 1.0 / (1.0 / self.n_treated + 1.0 / self.n_control)

    def sides(self, t: np.ndarray, c: float, end: float = np.inf) -> tuple[int, int]:
        """How many rows at the times ``t`` are compared before ``c``, and from there on; for a
        change that ends again at ``end``: beside it, and during it."""
        b = np.searchsorted(self.start, t, side="right") - 1
        used = (b >= 0) & (t <= self.end[b])
        beside = int((used & ((t < c) | (t >= end))).sum())
        return beside, int(used.sum()) - beside


@dataclass(frozen=True)
class GroupEffect:
    kind: str
    estimate: float  # change of the gap at the cutoff, allowing for a trend in the gap
    se: float
    ci: tuple[float, float]
    p_value: float
    parallel: float  # plain difference-in-differences: mean gap after minus before
    pretrend_slope: float  # slope of the gap before the cutoff
    pretrend_p: float
    course_p: float = float("nan")  # did the gap change course before the cutoff?
    line: tuple[float, float] = (float("nan"), float("nan"))  # gap at the cutoff, its drift


@dataclass(frozen=True)
class GroupBreak:
    series: GroupSeries | None
    tests: dict[str, BreakTest]

    def effect(self, kind: str, cutoff: float | None = None) -> GroupEffect:
        t = self.tests[kind]
        return gap_effect(self.series, t.cutoff if cutoff is None else cutoff, kind, rho=t.rho,
                          drift=t.df_smooth > 0, own=True)


def _sides(t: np.ndarray, split: float | tuple[float, ...] | None) -> np.ndarray:
    """On which side of the split every time lies; of two points: before, between, after them."""
    return np.searchsorted(np.zeros(0) if split is None else np.atleast_1d(split), t, side="right")


def in_turns(t: np.ndarray, y: np.ndarray, g: np.ndarray,
             split: float | tuple[float, ...] | None = None) -> bool:
    """Are two groups hardly ever seen in the same period? So it is with states of which half are
    asked in even years and half in odd ones, be it only before or after the ``split``."""
    ok = np.isfinite(t) & np.isfinite(y) & np.isfinite(g)
    periods, k = np.unique(t[ok], return_inverse=True)
    one, two = (np.bincount(k[g[ok] == a], minlength=periods.size) > 0 for a in (1, 0))
    side = _sides(periods, split)
    mine, theirs, both = (np.bincount(side, v) for v in (one, two, one & two))
    return bool((2 * both < np.minimum(mine, theirs)).any())


def _both_in(t: np.ndarray, n1: np.ndarray, n0: np.ndarray, sides: np.ndarray) -> np.ndarray:
    """Which periods still begin a bin when each that lacks a group joins the next ones on its side
    of the split until both are there, or the bin before if that is nearer."""
    begins = np.zeros(n1.size, dtype=bool)
    for side in (np.flatnonzero(sides == k) for k in np.unique(sides)):
        start, have, full = 0, np.zeros(2), []
        for k, i in enumerate(side):
            have += n1[i], n0[i]
            if have.all():
                stay = k if n1[i] and n0[i] else k - 1  # so that both groups are left in this one
                before = t[side[start - 1]] if full else -np.inf
                while start < stay and t[side[start]] - before < t[i] - t[side[start]]:
                    start += 1
                full.append(side[start])
                start, have = k + 1, np.zeros(2)
        begins[full or side[:1]] = True
    return begins


def _in_company(t: np.ndarray, g: np.ndarray, sides: np.ndarray, reach: float) -> np.ndarray:
    """Which rows have one of the other group at about the same time, on their side of the split?"""
    use = np.zeros(t.size, dtype=bool)
    for side in (sides == k for k in np.unique(sides)):
        for one in (g, ~g):
            mine, others = np.flatnonzero(side & one), np.sort(t[side & ~one])
            if others.size:
                k = np.searchsorted(others, t[mine])
                away = np.minimum(np.abs(t[mine] - others[np.maximum(k - 1, 0)]),
                                  np.abs(t[mine] - others[np.minimum(k, others.size - 1)]))
                use[mine] = away <= reach
    return use


def _at_center(
    t: np.ndarray, y: np.ndarray, g: np.ndarray, b: np.ndarray, center: np.ndarray
) -> np.ndarray:
    """Every value as it would be at the centre of its bin ``b``: less what happened to everybody
    since then or until then. The rows of two groups in one bin are not from the same days, and
    where all things grow that alone would part them."""
    if np.abs(t - center[b]).max() <= 1e-9:
        return y
    first, span = t.min(), np.ptp(t)
    most = min(COURSE, t.size // 10)

    def course(when: np.ndarray) -> np.ndarray:
        return np.polynomial.legendre.legvander(2 * (when - first) / span - 1, most)

    # orthogonal columns in order of their degree: what each adds can be read off one by one
    Q, R = np.linalg.qr(np.c_[g, course(t)])
    c = Q.T @ y
    left = y @ y - np.cumsum(c**2)[1:]  # sum of squares left over with a curve of degree 0, 1, …
    size = np.arange(left.size)
    k = int(np.argmin(t.size * np.log(np.maximum(left, 1e-12 * (y @ y) + 1e-300))
                      + np.log(t.size) * size)) + 2
    beta = np.linalg.solve(R[:k, :k], c[:k])[1:]
    return y - course(t)[:, : k - 1] @ beta + (course(center)[:, : k - 1] @ beta)[b]


def group_series(
    t: np.ndarray, y: np.ndarray, g: np.ndarray, max_bins: int = DID_BINS,
    split: float | tuple[float, ...] | None = None, panel: bool = False, shared: int = SHARED,
) -> GroupSeries | None:
    """Bin time so that both groups have rows in every bin; None when that leaves too few: less
    than ``shared`` periods.

    With ``split`` no bin mixes times before and after that point, or those before, during and
    after a stretch between two points. Rows with dates of their own
    can be put together at will, so a time at which one group has none joins the next. But prices
    of 1985 are no measure for those of 1990: rows far from all of the other group are left out.
    The periods of a ``panel``, with a row for every unit, are what they are: one in which a group
    has no rows is left out, and a single unit needs periods, not rows. Only where there are more
    than ``PANEL_BINS`` of them neighbours are put together, as many in one place as in the next,
    and where the two take turns (see :func:`in_turns`), until both are there. ``lost`` counts all
    rows that are left out.
    """
    ok = np.isfinite(t) & np.isfinite(y) & np.isfinite(g)
    rows, t, y, g = np.flatnonzero(ok), t[ok], y[ok], g[ok] == 1
    n, least, need = t.size, min(g.sum(), (~g).sum()), shared if panel else MIN_GROUP
    if least < need:
        return None
    periods, turns = np.unique(t).size, panel and in_turns(t, y, g, split)
    fixed = panel and not turns
    if not fixed:
        few = g if g.sum() == least else ~g
        bins = np.unique(t[few]).size if periods <= max_bins else min(max_bins, least // 3)
        use = _in_company(t, g, _sides(t, split), REACH * np.ptp(t) / bins)
        rows, t, y, g = rows[use], t[use], y[use], g[use]
    small = g if g.sum() <= (~g).sum() else ~g
    if small.sum() < need:
        return None
    periods = np.unique(t)
    if panel:
        max_bins = periods.size // -(-periods.size // PANEL_BINS)
    if periods.size <= max_bins:
        edges = periods
    else:
        # at least three rows of the smaller group per bin keeps the gap's noise finite, and
        # the others go where they are near to these. In a panel the noise is that of the gap,
        # and where a few units are there a bin with as many rows as elsewhere would be longer
        few = bin_series(periods, max_bins) if panel else bin_series(
            t[small], int(min(max_bins, small.sum() // 3)))
        edges = np.r_[t.min(), (few.end[:-1] + few.start[1:]) / 2]
        points = np.zeros(0) if split is None else np.atleast_1d(split)
        edges = np.unique(np.r_[edges, points[(edges[0] < points) & (points <= t.max())]])

    def filled(edges: np.ndarray):
        b = np.clip(np.searchsorted(edges, t, side="right") - 1, 0, None)
        return b, *(np.bincount(b[one], minlength=edges.size) for one in (g, ~g))

    b, n1, n0 = filled(edges)
    if not fixed and not (n1 * n0).all():
        edges = edges[_both_in(edges, n1, n0, _sides(edges, split))]
        b, n1, n0 = filled(edges)
    m, keep = edges.size, (n1 > 0) & (n0 > 0)
    if keep.sum() < shared:
        return None
    with np.errstate(invalid="ignore", divide="ignore"):
        center = np.bincount(b, t, m) / (n1 + n0)
        level = _at_center(t, y, g, b, center)
        y1 = np.bincount(b[g], level[g], m) / n1
        y0 = np.bincount(b[~g], level[~g], m) / n0
    start = np.full(m, np.inf)
    end = np.full(m, -np.inf)
    np.minimum.at(start, b, t)
    np.maximum.at(end, b, t)
    if not np.isin(y, (0.0, 1.0)).all():  # of a share the rows themselves tell its noise
        y = level
    noise = _gap_noise([(b[one], y[one], n) for one, n in ((g, n1), (~g, n0))], keep)
    used = np.zeros(ok.size, dtype=bool)
    used[rows[keep[b]]] = True
    return GroupSeries(center[keep], start[keep], end[keep], y1[keep], y0[keep],
                       n1[keep].astype(float), n0[keep].astype(float), noise,
                       n - int(used.sum()), used, panel, turns)


def _gap_noise(
    groups: list[tuple[np.ndarray, np.ndarray, np.ndarray]], keep: np.ndarray, prior: float = 4.0,
) -> tuple[np.ndarray, float] | None:
    """Variance of the difference of two averages in every period, from the rows inside.

    A few rows say little about their own variance, so that of the whole group counts as
    much as ``prior`` more of them. ``groups``: (period and value of every row, rows per period).

    None of 19 is no proof where one or two are expected: the variance of a share is at least that
    of the share the group would have, had it moved like the others.
    """
    total, parts = np.zeros(keep.size), []
    shares = all(np.isin(y, (0.0, 1.0)).all() for _, y, _ in groups)
    if shares:
        course = [(np.bincount(b, y, keep.size) + prior * y.mean()) / (n + prior)
                  for b, y, n in groups]
    for k, (b, y, n) in enumerate(groups):
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = np.bincount(b, y, keep.size) / n
        inside = np.bincount(b, (y - mean[b]) ** 2, keep.size)
        df = float(np.clip(n[keep] - 1, 0, None).sum())
        pooled = float(inside[keep].sum()) / max(df, 1.0)
        part = (inside + prior * pooled) / (np.clip(n - 1, 0, None) + prior) / np.maximum(n, 1)
        if shares:
            other = groups[1 - k][1]
            as_others = np.clip(y.mean() + course[1 - k] - other.mean(), 0, 1)
            expected = as_others * (1 - as_others) / np.maximum(n, 1)
            own, least = float(part[keep].sum()), float(expected[keep].sum())
            part = part * max(1.0, least / own) if own > 0 else expected
            pooled = max(pooled, float(expected[keep].max()))
        if df < INSIDE_DF or not pooled > 0:
            return None
        total += part
        parts.append((float(part[keep].mean()), df))
    share = sum(v for v, _ in parts)
    return total[keep], share**2 / sum(v**2 / df for v, df in parts)  # Satterthwaite


def independent_rows(t: np.ndarray, y: np.ndarray, places: np.ndarray, g: np.ndarray) -> bool:
    """Do the rows inside a period show how uncertain the averages of group ``g`` are?

    Not if the group is a place (a state) or made of places (the south) and a good year of a
    state lifts all its people: then the averages of places and periods scatter more than the
    rows inside them explain. Nor if the same people or states come back every year: then they
    scatter less, since who differs from whom is no noise. Compared after taking out what a
    period does to the group and to the others, so the effect in question does not count, and
    the level and pace of every place. ``places`` (an id per row, -1 unknown) say nothing if
    they lie on both sides or do not come back; then the answer is yes.
    """
    ok = np.isfinite(t) & np.isfinite(y) & np.isfinite(g) & (places >= 0)
    if not ok.any():
        return True
    t, y, side = t[ok], y[ok], g[ok] == 1
    who = np.unique(places[ok], return_inverse=True)[1].ravel()
    b = np.unique(t, return_inverse=True)[1].ravel()
    if b.max() >= DID_BINS:
        b = np.searchsorted(np.quantile(t, np.arange(1, DID_BINS) / DID_BINS), t, side="right")
    n_places, m, size = int(who.max()) + 1, int(b.max()) + 1, np.bincount(who)
    if n_places < 3 or n_places * m > 1e6:
        return True
    ones = np.bincount(who, side)
    cell = who * m + b
    n = np.bincount(cell, minlength=n_places * m).astype(float)
    periods = (n.reshape(n_places, m) > 0).sum(axis=1)
    if np.mean((ones == 0) | (ones == size)) < 0.95 or size[periods >= 5].sum() < 0.5 * size.sum():
        return True
    mean = np.divide(np.bincount(cell, y, n.size), n, out=np.zeros(n.size), where=n > 0)
    inside, df_inside = float(np.sum((y - mean[cell]) ** 2)), t.size - int((n > 0).sum())
    if df_inside < INSIDE_DF or not inside > 0:
        return False
    n, r = n.reshape(n_places, m), mean.reshape(n_places, m)
    south = ones > size / 2
    pace = np.arange(m) - (n @ np.arange(m) / n.sum(axis=1))[:, None]
    spread = np.maximum((n * pace**2).sum(axis=1), 1e-12)
    for _ in range(25):
        for part in (south, ~south):
            r[part] -= (n[part] * r[part]).sum(axis=0) / np.maximum(n[part].sum(axis=0), 1e-12)
        r -= ((n * r).sum(axis=1) / n.sum(axis=1))[:, None]
        r -= ((n * pace * r).sum(axis=1) / spread)[:, None] * pace
    df = sum(int((n[part] > 0).sum() - (n[part].sum(axis=0) > 0).sum()) - 2 * int(part.sum()) + 2
             for part in (south, ~south) if part.any())
    if df < 10:
        return True
    ratio = float((n * r**2).sum()) / df / (inside / df_inside)
    return abs(ratio - 1) <= 2 * np.sqrt(2 / df + 2 / df_inside)


def shared_beside(small: np.ndarray, panel: bool) -> int:
    """How many rows of the smaller side a break needs before it and after it. ``small`` are those
    of every period. In a ``panel`` they are no more than one value of the gap together, so that
    the four periods do that every break needs, in a long table as in a short one."""
    return BESIDE if panel else int(np.clip(
        0.08 * small.sum(), BESIDE if small.max(initial=0) <= 1 else 6, 25))


def _gap_scanner(s: GroupSeries, kinds: tuple[str, ...], at: float | None, most: int = 1,
                 made: dict[tuple, BreakScanner] | None = None) -> BreakScanner:
    """``made`` are the scanners of other outcomes: those with the same rows share one."""
    small = np.minimum(s.n_treated, s.n_control)
    same = kinds, at, most, s.panel, *(
        v.tobytes() for v in (s.center, s.start, s.end, small, s.weights))
    found = None if made is None else made.get(same)
    if found is None:
        found = BreakScanner(s.center, s.start, small, end=s.end, weights=s.weights, serial=True,
                             kinds=kinds, min_side=shared_beside(small, s.panel), max_df=GAP_DF,
                             at=at, most=most)
        if made is not None:
            made[same] = found
    return found


def held_out_group(
    t: np.ndarray, y: np.ndarray, g: np.ndarray, kind: str, rng: np.random.Generator, *,
    splits: int = SPLITS, panel: bool = False, at: float | None = None,
) -> HeldOut:
    """Date the divergence on a random half of the periods, measure it on the other half. Halves
    that are too short for that at ``at`` are left out (see :func:`held_out_check`)."""
    ok = np.isfinite(t) & np.isfinite(y) & np.isfinite(g)
    t, y, g = t[ok], y[ok], g[ok]
    some = Halves(t, None, rng, splits)
    for find, test in some:
        a = group_series(t[find], y[find], g[find], panel=panel)
        if a is None:
            some.short += 1
            continue
        scanner = _gap_scanner(a, (kind,), None)

        def measured(c: float) -> GroupEffect | None:
            sure = test & ~in_between(t, find, c)
            b = group_series(t[sure], y[sure], g[sure], split=c, panel=panel)
            return None if b is None else gap_effect(b, c, kind)

        if at is not None:
            i, there = as_found(a.start, at)
            if i not in scanner.position or (e := measured(there)) is None or np.isnan(e.p_value):
                continue
        c, sign = scanner.locate(a.difference, kind)
        if np.isfinite(c) and (e := measured(c)) is not None:
            some.seen.append((c, sign, e.estimate, e.p_value))
    return summarise_halves(some.seen, some.drawn, some.short)


def group_break(
    t: np.ndarray, y: np.ndarray, g: np.ndarray, rng: np.random.Generator, *,
    kinds: tuple[str, ...] = ("jump", "kink"), replicas: int = 499,
    at: float | tuple[float, float] | None = None, independent: bool = False, panel: bool = False,
    split: tuple[float, ...] = (), made: tuple[dict, Scanners] | None = None,
) -> GroupBreak:
    """Search every date for a jump or a kink in the gap between group ``g`` and the rest, or for
    a "spell": a gap that is different for a while (:mod:`natex.sweep.spells`).

    ``at`` tests one date fixed in advance instead, or both ends of a spell. ``independent`` rows
    (new people every year, not the same firms) show inside each period how uncertain its
    averages are. ``split``: further dates at which a period has to end. ``made`` keeps the
    scanners for the next outcome.
    """
    t, y, g = (np.asarray(v, dtype=float) for v in (t, y, g))
    s = group_series(t, y, g, split=split or at, panel=panel)
    n = int(np.isfinite(g).sum())
    if s is None:
        why = f"the group and the rest have fewer than {SHARED} periods in common" if panel else (
            f"the group (or the rest) has fewer than {MIN_GROUP} rows or {SHARED} shared periods")
        return GroupBreak(None, {k: untestable(k, why, n) for k in kinds})
    ends = at if isinstance(at, tuple) else None
    lasting = tuple(k for k in kinds if k != SPELL)
    gaps, spells = made or ({}, Scanners(ends))
    scanner = _gap_scanner(s, lasting, None if ends else at, 2, gaps)
    tests = scanner.scan(s.difference, rng, replicas=replicas,
                         noise=s.noise if independent else None) if lasting else {}
    if SPELL in kinds:
        tests[SPELL] = in_gap(s, scanner, spells, rng.spawn(1)[0], replicas=replicas,
                              noise=of_gap(s, t, y, g) if independent else None)
    return GroupBreak(s, {k: with_rows(r, s, t, y, g) for k, r in tests.items()})


def course_of_others(t: np.ndarray, y: np.ndarray, g: np.ndarray, s: GroupSeries, panel: bool
                     ) -> np.ndarray:
    """What the others do at the time of every row. Units of a ``panel`` have the same days, so
    what one day does to all of them is taken out as well; of other rows a day has too few."""
    rest = np.isfinite(t) & np.isfinite(y) & (g == 0)
    if not panel or not rest.any():
        return np.interp(t, s.center, s.control)
    at, index = np.unique(t[rest], return_inverse=True)
    return np.interp(t, at, np.bincount(index, y[rest]) / np.bincount(index))


def with_rows(r: BreakTest, s: GroupSeries, t: np.ndarray, y: np.ndarray,
              g: np.ndarray) -> BreakTest:
    """The test with the number of rows of both groups. The scanner knows periods only."""
    x = t[np.isfinite(t) & np.isfinite(y) & np.isfinite(g)]

    def counted(r: BreakTest, x: np.ndarray) -> BreakTest:
        left, right = s.sides(x, r.cutoff, r.end)
        return replace(r, n=left + right, n_left=left, n_right=right)

    if r.pair is None:
        return counted(r, x)
    a, b = r.pair
    return replace(counted(r, x), pair=(counted(a, x[x < b.cutoff]), counted(b, x[x >= a.cutoff])))


def gap_effect(
    s: GroupSeries, c: float, kind: str, *, rho: float = 0.0, drift: bool = True,
    own: bool = False, end: float = np.inf,
) -> GroupEffect:
    """Size of the break in the gap at a frozen date, with the parallel-trends diagnostics.

    Difference-in-differences in the strict sense: only the level (jump) or the
    slope (kink) of the gap may change at ``c``. With ``drift`` a trend the gap
    had anyway is extended over the whole period; without it the gap is assumed
    flat, the classical parallel-trends model. ``rho`` is the autocorrelation of the scan.
    With ``own`` the size gets one of its own (see ``left_over``), for an honest interval.
    A spell is over at ``end``: the gap during it is held against its course before and after.
    """
    nan = float("nan")
    d, w = s.difference, s.weights
    if kind == SPELL:
        line = Course(s.center, d, w, (s.start >= c) & (s.start < end))
        if line.inside.all() or not line.inside.any():  # one of the sides has no rows then
            return GroupEffect(kind, nan, nan, (nan, nan), nan, nan, nan, nan)
        e, (slope, pre_p, course_p) = spell_size(line, rho=rho, cautious=own), steady(line, rho)
        return GroupEffect(
            kind, e.estimate, e.se, e.ci, e.p_value, float(np.average(d[line.inside], weights=w[
                line.inside]) - np.average(d[~line.inside], weights=w[~line.inside])),
            slope, pre_p, course_p, e.line)
    after = s.start >= c
    if after.sum() < 3 or (~after).sum() < 3:
        return GroupEffect(kind, nan, nan, (nan, nan), nan, nan, nan, nan)
    u = s.center - c
    post = after.astype(float) if kind == "jump" else np.clip(u, 0, None)
    X = np.c_[np.ones(u.size), u, post] if drift else np.c_[np.ones(u.size), post]
    size = left_over(X, d, w, cautious=True) if own else rho
    est, se, p, ci = _gls(X, d, w, size, X.shape[1] - 1)
    line = (_gls(X, d, w, size, 0)[0], _gls(X, d, w, size, 1)[0] if drift else 0.0)
    pre = ~after
    slope, _, pre_p, _ = _gls(np.c_[np.ones(pre.sum()), u[pre]], d[pre], w[pre], rho, 1)
    course_p = _gls(np.c_[np.ones(pre.sum()), u[pre], u[pre] ** 2], d[pre], w[pre], rho, 2)[2]
    parallel = float(np.average(d[after], weights=w[after]) - np.average(d[pre], weights=w[pre]))
    return GroupEffect(kind, est, se, ci, p, parallel, slope, pre_p, course_p, line)


def came_back(s: GroupSeries, c: float, end: float) -> bool:
    """Is the gap after ``end`` what it was before ``c``, as far as these periods tell? Then both
    breaks are one change that ended again. If the gap drifts, its drift goes on, but two steps
    that describe it better are no drift."""
    y, w, after = s.difference, s.weights, s.start >= end
    inside = (s.start >= c) & ~after
    if min(inside.sum(), after.sum(), (s.start < c).sum()) < 3:
        return False
    steps = np.c_[np.ones(y.size), inside, after]
    drift = np.c_[np.ones(y.size), inside, s.center - c]

    def left(X: np.ndarray) -> float:
        fit = _wls(X, y, w)
        return np.inf if fit is None else float(w @ (y - X @ fit[0]) ** 2)

    X = steps if left(steps) <= left(drift) else np.c_[steps, s.center - c]
    rho = left_over(X, y, w)
    (during, *_), (rest, _, p, _) = (_gls(X, y, w, rho, j) for j in (1, 2))
    return bool(p > 0.05 and abs(rest) < 0.5 * abs(during))


def _gls(X, y, w, rho, j):
    """One coefficient of an AR(1)-GLS regression with jackknife errors: (b, se, p, ci)."""
    nan = float("nan")
    r = np.sqrt(w / w.mean())[:, None]
    A, v = X * r, y * r[:, 0]
    if rho > 0:
        A = np.r_[A[:1] * np.sqrt(1 - rho**2), A[1:] - rho * A[:-1]]
        v = np.r_[v[:1] * np.sqrt(1 - rho**2), v[1:] - rho * v[:-1]]
    fit = _wls(A, v, np.ones(v.size))
    if fit is None:
        return nan, nan, nan, (nan, nan)
    beta, cov, dof = fit
    b, se = float(beta[j]), float(np.sqrt(max(cov[j, j], 0.0)))
    q = stats.t.ppf(0.975, dof)
    p = float(2 * stats.t.sf(abs(b / se), dof)) if se > 0 else nan
    return b, se, p, (b - q * se, b + q * se)


@dataclass(frozen=True)
class SpacePlacebo:
    """The same break estimated for every other group, as if it had been treated."""

    effects: dict[str, float]
    effect: float
    p_value: float


def in_space_placebo(
    t: np.ndarray, y: np.ndarray, category: np.ndarray, level: str, c: float, kind: str, *,
    drift: bool = True, panel: bool = False, end: float = np.inf,
) -> SpacePlacebo:
    """Is this group's break unusual among all groups at the same date?

    The treated group is removed from the comparison pool of the placebo
    groups, so its own effect cannot contaminate them.
    """
    cat = np.array([None if v is None else str(v) for v in category], dtype=object)
    known = np.array([v is not None for v in cat])

    def one(lv: str, pool: np.ndarray) -> float:
        s = group_series(t[pool], y[pool], (cat[pool] == lv).astype(float),
                         split=(c, end) if kind == SPELL else c, panel=panel)
        return float("nan") if s is None else gap_effect(s, c, kind, drift=drift, end=end).estimate

    own = one(level, known)
    others = {}
    clean = known & (cat != level)
    for lv in sorted({v for v in cat[clean]}):
        e = one(lv, clean)
        if np.isfinite(e):
            others[lv] = e
    p = float("nan")
    if np.isfinite(own) and len(others) >= 3:
        p = (1 + sum(abs(e) >= abs(own) for e in others.values())) / (len(others) + 1)
    return SpacePlacebo(others, own, p)


@dataclass(frozen=True)
class Movers:
    """Categories that break at one point, and those that do not."""

    moved: list[str]
    still: list[str]
    p_value: float  # of "all categories break alike"
    rest: float = float("nan")  # what the others may still have done, as a share of the break


def movers(
    t: np.ndarray, y: np.ndarray, labels: np.ndarray, c: float, kind: str, width: float,
    rng: np.random.Generator, *, rho: float = 0.0, serial: bool = True, draws: int = 999,
    end: float = np.inf,
) -> Movers | None:
    """Split the categories into those that break at ``c`` and those that do not.

    Each category's own break is measured within ``width`` of the cutoff. Sorted
    by size, the best split into two sets is among the splits along that order
    (the ordering idea of Neill's subset scans, which SuDDDS uses in its
    single-Delta model), and its
    p-value accounts for having tried all of them. None when the categories
    cannot be told apart, or when no set stayed put: the smaller of the two
    average breaks must be less than half of the larger one.
    """
    ok = np.isfinite(t) & np.isfinite(y)
    names, est, err = [], [], []
    for level in sorted({str(v) for v in labels[ok] if v is not None}):
        m = ok & (labels.astype(str) == level)
        if np.unique(t[m]).size < 6:
            continue
        if kind == SPELL:
            s = bin_series(t[m], DID_BINS, split=(c, end))
            f = spell_size(Course.of(s, y[m], c, end), width=width, rho=rho)
        elif serial:
            s = bin_series(t[m], DID_BINS, split=c)
            f = local_fit(s.center, s.mean(y[m]), c, kind, bandwidth=width, weight=s.count, rho=rho)
        else:
            f = local_fit(t[m], y[m], c, kind, bandwidth=width)
        if np.isfinite(f.se) and f.se > 0:
            n = sum(f.n) if kind == SPELL else f.n_left + f.n_right
            small = stats.t.ppf(0.975, max(n - 4, 1)) / stats.norm.ppf(0.975)
            names.append(level)
            est.append(f.estimate)
            err.append(f.se * small)
    if len(names) < 2:
        return None
    b, w = np.array(est), 1.0 / np.array(err) ** 2

    def split(b: np.ndarray):
        """(largest between-set statistic, order, size of the first set) per row of ``b``."""
        order = np.argsort(-b, axis=1, kind="stable")
        wo = w[order]
        wb = wo * np.take_along_axis(b, order, 1)
        w1, m1 = np.cumsum(wo, axis=1)[:, :-1], np.cumsum(wb, axis=1)[:, :-1]
        w0, m0 = (np.cumsum(v[:, :0:-1], axis=1)[:, ::-1] for v in (wo, wb))  # from the other end
        m1, m0 = m1 / w1, m0 / w0
        q = (m1 - m0) ** 2 * w1 * w0 / (w1 + w0)
        k = q.argmax(axis=1)
        rows = np.arange(b.shape[0])
        return q[rows, k], order, k + 1, m1[rows, k], m0[rows, k], w1[rows, k], w0[rows, k]

    q, order, k, high, low, w_high, w_low = split(b[None])
    null = split(rng.normal(size=(draws, b.size)) / np.sqrt(w))[0]
    p = float((1 + (null >= q[0]).sum()) / (draws + 1))
    upper = sorted(names[i] for i in order[0, : k[0]])
    lower = sorted(names[i] for i in order[0, k[0]:])
    big, small = (high[0], low[0]) if abs(high[0]) >= abs(low[0]) else (low[0], high[0])
    if abs(small) >= 0.5 * abs(big):
        return None
    error = 1.96 / np.sqrt(w_low[0] if big == high[0] else w_high[0])
    rest = float((abs(small) + error) / abs(big))
    return Movers(upper, lower, p, rest) if big == high[0] else Movers(lower, upper, p, rest)


def apart(
    t: np.ndarray, y: np.ndarray, labels: np.ndarray, c: float, kind: str, *, rho: float = 0.0,
    panel: bool = False, end: float = np.inf,
) -> Movers | None:
    """The categories that break at ``c`` against all others, from the whole course of the gap.

    ``movers`` measures every category by itself next to ``c``, which few rows allow. Here the
    gap between one category and the rest may drift at a steady pace, and all periods count. The
    clearest category comes first; others join if they clearly break the same way against those
    that are left. The p-value is that of the first one times the number of categories. None when
    the smaller change is not less than half of the larger one, when the gap changed course
    before ``c`` already, or when a category that stays has a break of its own that is as large.

    Only the ``MOST_GROUPS`` largest categories can have moved. All others are compared with.
    """
    ok = np.isfinite(t) & np.isfinite(y) & np.array([v is not None for v in labels])
    t, y = t[ok], y[ok]
    levels, code = np.unique(labels[ok].astype(str), return_inverse=True)

    def gap(inside: list[int], without: list[int]) -> tuple[GroupSeries, GroupEffect] | None:
        """These categories against all others, some of which are left out."""
        side = np.zeros(levels.size)
        side[without], side[inside] = np.nan, 1.0
        s = group_series(t, y, side[code], split=(c, end) if kind == SPELL else c, panel=panel)
        return None if s is None else (s, gap_effect(s, c, kind, rho=rho, end=end))

    rows = np.bincount(code)
    largest = np.argsort(-rows, kind="stable")[:MOST_GROUPS]
    first = {lv: g[1] for lv in np.sort(largest[rows[largest] >= (SHARED if panel else MIN_GROUP)])
             for g in [gap([lv], [])] if g is not None and np.isfinite(g[1].p_value)}
    if len(first) < 2:
        return None
    lead = min(first, key=lambda lv: first[lv].p_value)
    p, inside = first[lead].p_value * len(first), [lead]
    # the first look compares with others that may have moved, too, which at worst halves a break
    likely = [lv for lv, e in first.items() if lv != lead and e.p_value <= 0.3
              and e.estimate * first[lead].estimate > 0]
    while likely and len(inside) < len(first) - 1:
        joins = {lv: g[1].p_value for lv in likely for g in [gap([lv], inside)] if g is not None
                 and g[1].p_value <= 0.05 / (len(first) - len(inside))
                 and g[1].estimate * first[lead].estimate > 0}
        if not joins:
            break
        inside.append(min(joins, key=joins.get))
        likely.remove(inside[-1])
    s, e = gap(inside, []) or (None, None)
    if s is None:  # too few rows are left to compare with
        return None
    others = gap_effect(replace(s, treated=s.control, control=0 * s.control), c, kind, rho=rho,
                        end=end)
    still = [lv for lv in range(levels.size) if lv not in inside]
    own, rest = e.estimate + others.estimate, others.estimate
    if abs(rest) > abs(own):  # all others left this one
        inside, still, own, rest = still, inside, rest, own
    if not abs(rest) < 0.5 * abs(own) or e.course_p <= 0.05:
        return None
    if len(still) >= 3:
        alone = [gap([lv], inside) for lv in still if lv in first]
        if any(g is not None and abs(g[1].estimate) >= abs(e.estimate) for g in alone):
            return None
    return Movers(sorted(levels[inside].tolist()), sorted(levels[still].tolist()),
                  float(min(p, 1.0)), abs(rest / own))


@dataclass(frozen=True)
class TwoPeriods:
    """How much more one group changed than the other."""

    estimate: float
    se: float
    ci: tuple[float, float]
    p_value: float
    means: np.ndarray  # rows: the others, the group; columns: before, after
    counts: np.ndarray
    reason: str | None = None
    others: np.ndarray = field(default_factory=lambda: np.zeros(0))  # changes of the other towns


def _by_cluster(y, after, group, cluster) -> tuple[float, float, float, np.ndarray] | None:
    """(estimate, se, degrees of freedom, the others) from the changes of whole towns."""
    ok = np.isfinite(y) & np.isfinite(after) & np.isfinite(group) & (cluster >= 0)
    if not ok.any():
        return None
    k, late = cluster[ok].astype(int), after[ok] == 1
    n = np.stack([np.bincount(k[late == a], minlength=k.max() + 1) for a in (False, True)])
    total = np.stack([np.bincount(k[late == a], y[ok][late == a], minlength=k.max() + 1)
                      for a in (False, True)])
    both = n.min(axis=0) > 0
    change = total[1, both] / n[1, both] - total[0, both] / n[0, both]
    on = (np.bincount(k, group[ok], minlength=k.max() + 1) / np.maximum(n.sum(axis=0), 1))[both]
    parts = [change[on < 0.5], change[on >= 0.5]]
    size = np.array([p.size for p in parts])
    if size.min() < 1 or size.max() < 2:
        return None
    var = np.array([p.var(ddof=1) if p.size > 1 else np.nan for p in parts])
    alone = np.isnan(var)
    var[alone] = var[~alone]  # a single town varies as the others do
    share = var / size
    df = float(size.max() - 1) if alone.any() else float(
        share.sum() ** 2 / max((share**2 / (size - 1)).sum(), 1e-300))
    others = parts[0] - parts[0].mean() if size[1] == 1 else np.zeros(0)
    return float(parts[1].mean() - parts[0].mean()), float(np.sqrt(share.sum())), df, others


def two_periods(
    y: np.ndarray, after: np.ndarray, group: np.ndarray, unit: np.ndarray | None = None,
    cluster: np.ndarray | None = None, least: int = 8,
) -> TwoPeriods:
    """(after - before) in the group minus (after - before) among the others.

    Variances may differ between the four cells (Welch). With ``unit`` (an id per row, -1
    unknown) of units seen in both periods only their own changes are compared, which
    removes everything that is fixed about them.

    ``cluster`` numbers what the groups are made of, such as towns when the group is one
    town or the towns with a law. A town has good and bad years that all of its shops share,
    so the group is compared with the towns, and the less certain answer of the two counts.
    """
    rows = _rows_twice(y, after, group, unit, least)
    if cluster is None or not np.isfinite(rows.p_value):
        return rows
    towns = _by_cluster(*(np.asarray(v, dtype=float) for v in (y, after, group)), cluster)
    if towns is None or towns[1] <= 0:
        return rows
    estimate, se, df, others = towns
    p, q = float(2 * stats.t.sf(abs(estimate / se), df)), float(stats.t.ppf(0.975, df))
    if p < rows.p_value:
        return replace(rows, others=others)
    return replace(rows, estimate=estimate, se=se, ci=(estimate - q * se, estimate + q * se),
                   p_value=p, others=others)


def from_the_same_start(
    y: np.ndarray, after: np.ndarray, group: np.ndarray, unit: np.ndarray | None,
) -> tuple[float, tuple[float, float]] | None:
    """How much more the group has afterwards than others that started at the same level, and a 95%
    interval: the later value of every unit, given its first one. None without units seen twice.

    If help goes to those who were low, perhaps by chance, this is the answer, and the change alone
    tells too much. If the groups differ for good, the change is the answer, and this one tells too
    little. The truth lies between the two if one of them is right (Angrist and Pischke 2009)."""
    if unit is None:
        return None
    d = pd.DataFrame({"u": unit, "g": group, "a": after, "y": y})[
        (unit >= 0) & np.isfinite(y) & np.isfinite(after) & np.isfinite(group)]
    wide = d.pivot_table(index="u", columns="a", values=["y", "g"], aggfunc="mean").dropna()
    if not len(wide) or wide.shape[1] != 4:
        return None
    wide = wide[wide["g"][0.0] == wide["g"][1.0]]
    first, then, g = (c.to_numpy() for c in (wide["y"][0.0], wide["y"][1.0], wide["g"][0.0]))
    if min((g == 1).sum(), (g == 0).sum()) < 8 or np.ptp(first) == 0:
        return None
    X = np.c_[np.ones(g.size), g, first - first.mean()]
    inv = np.linalg.pinv(X.T @ X)
    b = inv @ X.T @ then
    left = (then - X @ b) / (1 - np.einsum("ij,jk,ik->i", X, inv, X))  # HC3
    se = float(np.sqrt((inv @ (X.T * left**2) @ X @ inv)[1, 1]))
    q = float(stats.t.ppf(0.975, g.size - 3)) * se
    return float(b[1]), (float(b[1]) - q, float(b[1]) + q)


def _rows_twice(y, after, group, unit, least: int) -> TwoPeriods:
    nan = float("nan")
    y, after, group = (np.asarray(v, dtype=float) for v in (y, after, group))
    ok = np.isfinite(y) & np.isfinite(after) & np.isfinite(group)
    if unit is not None:
        ok &= unit >= 0
    cells = [[y[ok & (group == g) & (after == a)] for a in (0, 1)] for g in (0, 1)]
    n = np.array([[c.size for c in row] for row in cells])
    if n.min() < least:
        why = f"fewer than {least} rows in one group before or after"
        return TwoPeriods(nan, nan, (nan, nan), nan, np.full((2, 2), nan), n, why)
    means = np.array([[c.mean() for c in row] for row in cells])
    parts = [c for row in cells for c in row]
    estimate = float(means[1, 1] - means[1, 0] - means[0, 1] + means[0, 0])
    if unit is not None:
        d = pd.DataFrame({"u": unit[ok], "g": group[ok], "a": after[ok], "y": y[ok]})
        wide = d.pivot_table(index="u", columns="a", values=["y", "g"], aggfunc="mean").dropna()
        change = (wide["y"][1.0] - wide["y"][0.0]).to_numpy()
        same = (wide["g"][1.0] == wide["g"][0.0]).to_numpy()
        g = wide["g"][0.0].to_numpy()
        parts = [change[same & (g == k)] for k in (0, 1)]
        if min(p.size for p in parts) < least:
            return _rows_twice(y, after, group, None, least)
        estimate = float(parts[1].mean() - parts[0].mean())
    share = np.array([p.var(ddof=1) / p.size for p in parts])
    se = float(np.sqrt(share.sum()))
    if se <= 0:
        return TwoPeriods(estimate, nan, (nan, nan), nan, means, n, "the outcome does not vary")
    df = share.sum() ** 2 / float((share**2 / [p.size - 1 for p in parts]).sum())
    q = float(stats.t.ppf(0.975, df))
    return TwoPeriods(estimate, se, (estimate - q * se, estimate + q * se),
                      float(2 * stats.t.sf(abs(estimate / se), df)), means, n)


# ---------------------------------------------------------------------------------------
# a policy column that switches on
# ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class AdoptionEffect:
    estimate: float  # average effect on the treated after adoption
    se: float  # spread over re-assigned adoption histories, estimated effect removed
    ci: tuple[float, float]
    p_value: float
    drift: float  # what the drift of the gap before adoption, had it gone on, would add up to
    pretrend_p: float
    n_treated: int
    n_control: int
    n_periods: int
    remains: float = float("nan")  # the average gap after its end
    left: float = float("nan")  # that as a share of the effect
    path: dict[str, np.ndarray] = field(default_factory=dict)  # event_time, gap, n
    trajectories: dict[str, np.ndarray] = field(default_factory=dict)
    placebo: np.ndarray = field(default_factory=lambda: np.zeros(0))
    reason: str | None = None
    without: dict[Hashable, float] = field(default_factory=dict)  # the estimate without one unit
    # (NaN: nothing is left to compare), those first that seem to matter most
    smallest_p: float = float("nan")  # the lowest there can be, if all ways were gone through
    stretches: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))  # where a policy comes
    # and goes: start, first period without it again (inf: none), and in how many units
    repeated: int = 0  # units in which it applies more than once
    level: float = float("nan")  # the average outcome while it is in force
    start: tuple[float, float] = (float("nan"), float("nan"))  # the effect in the first period in
    # force, and its error
    later: tuple[float, float] = (float("nan"), float("nan"))  # the same for all later ones
    levels: tuple[float, float] = (float("nan"), float("nan"))  # the average outcome in these two
    differ_p: float = float("nan")  # the p-value of the difference between the two effects, among
    # the units that were seen in both

    @property
    def fades(self) -> bool:
        """Is there an effect in the first period, and clearly less than half of it later on?"""
        first, later = self.start[0], self.later[0]
        return bool(self.differ_p <= 0.05 and later * np.sign(first) < 0.5 * abs(first)
                    and first * self.estimate > 0)


def _no_adoption(reason: str) -> AdoptionEffect:
    nan = float("nan")
    return AdoptionEffect(nan, nan, (nan, nan), nan, nan, nan, 0, 0, 0, reason=reason)


def rows_by_place(place: np.ndarray) -> list[np.ndarray]:
    """The units of every place, as a list of row numbers per place."""
    return [np.flatnonzero(place == g) for g in np.unique(place)]


def _levels(Y: np.ndarray, use: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unit and period effects of the cells in ``use`` (alternating projections); NaN without
    any."""
    fill = np.where(use, Y, 0.0)
    nu, nt = use.sum(axis=-1), use.sum(axis=-2)
    unit_mean = fill.sum(axis=-1) / np.maximum(nu, 1)
    time_mean = fill.sum(axis=-2) / np.maximum(nt, 1)
    weights = use.astype(float)
    b = np.zeros_like(time_mean)
    scale = 1e-10 * (1.0 + float(np.abs(fill).max(initial=0.0)))
    for _ in range(200):
        a = unit_mean - (weights @ b[..., None])[..., 0] / np.maximum(nu, 1)
        new = time_mean - (a[..., None, :] @ weights)[..., 0, :] / np.maximum(nt, 1)
        moved = float(np.abs(new - b).max(initial=0.0))
        b = new
        if moved < scale:
            break
    return np.where(nu > 0, a, np.nan), np.where(nt > 0, b, np.nan)


def _gaps(
    Y: np.ndarray, seen: np.ndarray, first: np.ndarray, periods: np.ndarray, places=None
):
    """Outcome minus its untreated prediction, for every observed cell.

    ``first`` holds one adoption period per unit (inf = never) and may carry
    leading batch dimensions, which is how hundreds of re-assignments are fitted
    at once. Or it says of every cell whether it is treated, for a policy that comes and goes.
    Unit and period effects come from untreated cells only; cells whose unit or
    period has none are NaN. With ``places`` (:func:`rows_by_place`) every place has period
    effects of its own.
    """
    treated = first if first.dtype == bool else periods >= first[..., None]
    if places is not None:
        gap = np.full(np.broadcast_shapes(seen.shape, treated.shape), np.nan)
        for i in places:
            gap[..., i, :] = _gaps(Y[..., i, :], seen[..., i, :], treated[..., i, :], periods)[0]
        return gap, treated
    a, b = _levels(Y, seen & ~treated)
    return np.where(seen, Y - a[..., None] - b[..., None, :], np.nan), treated


def whole_gaps(
    Y: np.ndarray, seen: np.ndarray, first: np.ndarray, periods: np.ndarray, places=None
) -> np.ndarray:
    """The gaps of units that adopt, as large before the date as after it.

    Until they adopt, units have a part in the period effects of :func:`_gaps`, which hides
    that part of what sets them apart: where three of four adopt, three quarters. So units that
    start together are compared here with all others that have not adopted yet, as they are
    afterwards anyway. Each gap counts from the average of the unit's own earlier periods.
    """
    gap, treated = _gaps(Y, seen, first, periods, places)
    if first.dtype == bool:  # those with the same history start together; 0: never
        first = np.unique(np.r_[np.zeros_like(first[:1]), first], axis=0, return_inverse=True)[
            1].ravel()[1:].astype(float)
        first[first == 0] = np.inf
    for i in [np.arange(len(Y))] if places is None else places:
        for start in np.unique(first[i][np.isfinite(first[i])]):
            own, others = i[first[i] == start], i[first[i] != start]
            _, b = _levels(Y[others], seen[others] & ~treated[others])
            rest = np.where(seen[own] & ~treated[own], Y[own] - b, np.nan)
            level = _column_means(rest.T)[:, None]
            gap[own] = np.where(treated[own], gap[own], rest - level)
    return gap


def _one_in(history: np.ndarray) -> float:
    """1 / number of distinct ways to hand out these adoption dates: the smallest exact p."""
    _, same = np.unique(history, return_counts=True)
    return float(np.exp(gammaln(same + 1).sum() - gammaln(history.size + 1)))


def _column_means(v: np.ndarray, weight: np.ndarray | float = 1.0) -> np.ndarray:
    n = (np.isfinite(v) * weight).sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, np.nansum(v * weight, axis=0) / n, np.nan)


def _stray(filled, before, after, who) -> np.ndarray:
    """How far the mean change of the units with the policy lies from that of the others by
    chance alone. Vectorised over leading dimensions.

    All units count as equally restless, unless those with the policy were clearly more so
    before it started (5% level). Then their own past counts, or, if each was seen only once
    before, how much their changes differ from each other.
    """
    def average(x, units):
        return np.where(units, x, 0.0).sum(axis=-1) / units.sum(axis=-1)

    n_before, n_after = before.sum(axis=-1), after.sum(axis=-1)
    n1, n0 = who.sum(axis=-1), (~who).sum(axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        own = np.where(before, filled**2, 0.0).sum(axis=-1) / (n_before - 1)
        usual, mine = (average(own, units & (n_before > 1)) for units in (n_before > 0, who))
        df = np.where(who, n_before - 1, 0).sum(axis=-1)
        change = np.where(after, filled, 0.0).sum(axis=-1) / n_after
        apart = average((change - average(change, who)[..., None]) ** 2, who) * n1 / (n1 - 1)
        mine = np.where(df > 0, mine, apart / average(1 / n_before + 1 / n_after, who))
        df = np.maximum(np.where(df > 0, df, n1 - 1), 1)
        unsure = (stats.t.ppf(0.975, df) / stats.norm.ppf(0.975)) ** 2  # few periods tell little
        mine = np.where(mine > usual * stats.chi2.ppf(0.95, df) / df, mine * unsure, usual)
        return np.sqrt(mine / n1 + np.where(n0 > 0, usual / n0, 0.0))


def _paths(P: np.ndarray) -> np.ndarray:
    """In which periods every unit has the policy. One without a row is like the last one before."""
    known, line = np.isfinite(P), np.arange(len(P))[:, None]
    last = np.maximum.accumulate(np.where(known, np.arange(P.shape[1]), 0), axis=1)
    return P[line, np.maximum(last, known.argmax(axis=1)[:, None])] == 1


def _stretches(path: np.ndarray, periods: np.ndarray) -> np.ndarray:
    """(start, first period without it again or inf, number of units) for every stretch."""
    turn = np.diff(np.pad(path.astype(int), ((0, 0), (1, 1))), axis=1)
    a, b = (np.r_[periods, np.inf][np.nonzero(turn == way)[1]] for way in (1, -1))
    pairs, units = np.unique(np.c_[a, b], axis=0, return_counts=True)
    return np.c_[pairs, units]


def _could_come_and_go(own, seen, where, path, last) -> np.ndarray:
    """:func:`_could_have` for a policy that comes and goes: units seen with it and without it."""
    there = np.arange(seen.shape[1]) <= last[own, None]
    with_it, without = ((on[own] & there).astype(float) @ seen.T > 0 for on in (path, ~path))
    return (where == where[own, None]) & with_it & without


def _could_have(own, seen, where, begin, end, last) -> np.ndarray:
    """Which units were there at the right time for the history of each unit in ``own``?

    [history, unit]: a unit of the same place, seen before the policy and while it was in force.
    ``begin``, ``end`` (of the policy) and ``last`` (of the unit) are positions on the time axis.
    """
    so_far = np.c_[np.zeros(len(seen), dtype=int), np.cumsum(seen, axis=1)]
    before, after = so_far[:, begin[own]], so_far[:, np.minimum(end, last + 1)[own]]
    return (where == where[own, None]) & (before > 0).T & (after > before).T


def _every_way(
    could: np.ndarray, own: np.ndarray, kind: np.ndarray, most: int
) -> np.ndarray | None:
    """All ways to hand the histories of the units ``own`` to others, but not the real one. None if
    there are more than ``most``.

    ``kind`` numbers the different histories. One line per way: whose history every unit gets,
    -1 for none.
    """
    ways = np.full((1, could.shape[1]), -1)
    lead, size = np.unique(kind, return_index=True, return_counts=True)[1:]
    for c in np.argsort(could[lead].sum(axis=1), kind="stable"):
        free = could[lead[c]] & (ways < 0)
        if sum(comb(int(n), int(size[c])) for n in free.sum(axis=1)) > most + 1:
            return None
        lines = []
        for way, some in zip(ways, free, strict=True):
            to = np.array(list(combinations(np.flatnonzero(some), size[c])), dtype=int)
            if to.size:
                lines.append(np.repeat(way[None], len(to), axis=0))
                np.put_along_axis(lines[-1], to, own[lead[c]], axis=1)
        ways = np.concatenate(lines)
    real = np.full(could.shape[1], -1)
    real[own] = own[lead[kind]]
    return ways[np.any(ways != real, axis=1)]


def _exchanged(
    could: np.ndarray, own: np.ndarray, draws: int, rng: np.random.Generator, rounds: int = 5
) -> np.ndarray:
    """``draws`` random ways to hand out the histories (see ``_every_way``), all equally likely.

    One history after the other moves to any unit that could have it. If that one has a history
    already, the two change places, or stay where they are if one of them could not. After five
    rounds the chances of two ways differ by a percent or less.
    """
    options = [np.flatnonzero(who) for who in could]
    unit = np.repeat(own[None], draws, axis=0)  # that has the history [draw, history]
    has = np.full((draws, could.shape[1]), -1)  # the history of a unit [draw, unit]
    has[:, own] = np.arange(own.size)
    line = np.arange(draws)
    for m in np.tile(np.arange(own.size), rounds):
        here, there = unit[:, m], options[m][rng.integers(options[m].size, size=draws)]
        other = has[line, there]
        ok = (other < 0) | could[other, here]
        d, here, there, other = line[ok], here[ok], there[ok], other[ok]
        has[d, here], has[d, there], unit[d, m] = other, m, there
        swap = other >= 0
        unit[d[swap], other[swap]] = here[swap]
    return np.where(has >= 0, own[has], -1)


def _one_way(could: np.ndarray, kind: np.ndarray, place: np.ndarray) -> float:
    """1 / number of ways to hand out the histories, or a little more than that."""
    choices = could.sum(axis=1)
    order = np.lexsort((choices, place))  # those with the fewest choices first, place by place
    taken = np.arange(order.size) - np.searchsorted(place[order], place[order])
    number = np.log(np.maximum(choices[order] - taken, 1)).sum()
    return float(np.exp(gammaln(np.bincount(kind) + 1).sum() - number))


def adoption_effect(
    unit, time, policy, outcome, rng: np.random.Generator, *, permutations: int = 299, place=None,
    spells: bool = False,
) -> AdoptionEffect:
    """Average effect of a policy that switches on for some units of a panel.

    With ``place``, a coarser group such as the state of every county, units are compared with
    others of the same place only, and adoption dates are only exchanged there. Whatever else
    happens to a state then moves both sides alike.

    With ``spells`` a policy may end again. The effect is the average while it is in force; what
    is left after its end is reported apart (``remains``), and no period after the start serves
    as a comparison. If it applies more than once in some units, or ends in some and begins in
    others, every period without it is a comparison: most units have few before its first start.
    What is left after each end is then the distance to the time before that start.

    The policy is handed to other units ``permutations`` times, and up to ten times as often
    where a p-value is small enough to matter: 299 draws cannot tell 4% from 6%.
    """
    d = pd.DataFrame({"u": np.asarray(unit), "t": np.asarray(time, dtype=float),
                      "p": np.asarray(policy, dtype=float), "y": np.asarray(outcome, dtype=float),
                      "g": 0 if place is None else np.asarray(place)})
    d = d.dropna()
    if d.empty:
        return _no_adoption("no complete rows")
    Yt = d.pivot_table(index="u", columns="t", values="y", aggfunc="mean")
    Pt = d.pivot_table(index="u", columns="t", values="p", aggfunc="max")
    Y, P, periods = Yt.to_numpy(), Pt.to_numpy(), Yt.columns.to_numpy(dtype=float)
    seen = np.isfinite(Y)
    first, end = np.full(Y.shape[0], np.inf), np.full(Y.shape[0], np.inf)
    back = np.zeros(Y.shape[0], dtype=bool)
    for i in range(Y.shape[0]):
        on = np.flatnonzero(P[i] == 1)
        if on.size:
            first[i] = periods[on[0]]
            off = on[0] + np.flatnonzero(P[i, on[0]:] == 0)
            if off.size:
                end[i] = periods[off[0]]
                back[i] = not spells or np.any(P[i, off[0]:] == 1)
    has_pre = np.array([np.any(seen[i] & (periods < first[i])) for i in range(Y.shape[0])])
    # no before-period to compare with (always treated), or an on-off history of its own
    drop = (np.isfinite(first) & ~has_pre) | back
    path = _paths(P)
    lost = np.isfinite(end) & ~has_pre  # had it from the start, and no longer
    often = spells and bool(back.any() or lost.sum() > 0.2 * (
        path.any(axis=1) & (seen & ~path).any(axis=1)).sum())
    if often:
        drop = ~np.any(seen & ~path, axis=1)
    if not np.isfinite(first[~drop]).any():
        return _no_adoption("the policy switches off again wherever it was adopted" if back.any()
                            else "no unit that takes up the policy has an outcome both before "
                                 "and after")
    where = d.groupby("u")["g"].first().loc[Yt.index].to_numpy()
    begin = pd.Series(np.where(drop, np.inf, first)).groupby(where).transform("min").to_numpy()
    drop |= ~np.any(seen & (periods >= begin[:, None]), axis=1)  # gone before anybody had it
    if place is not None:  # where all start together, or none, there is nobody to compare with
        starts = pd.Series(first[~drop]).groupby(where[~drop]).nunique()
        drop |= ~np.isin(where, starts.index[starts > 1])
    Y, seen, first, names = Y[~drop], seen[~drop], first[~drop], Yt.index.to_numpy()[~drop]
    end, later = end[~drop], periods >= first[:, None]
    live = path[~drop] if often else later & (periods < end[:, None])  # the policy is in force
    spared = live if often else later  # the periods of a unit that are no comparison
    where, weight = np.unique(where[~drop], return_inverse=True)[1], np.ones(Y.shape)
    places = None if place is None else rows_by_place(where)
    for i in places or []:  # one county without the policy cannot stand for 29 with it
        n, there = (x.sum(axis=0) for x in (seen[i] & live[i], seen[i]))
        weight[i] = (n * (there - n) / np.maximum(there, 1)).sum() / max(n.sum(), 1)
    treated = np.isfinite(first)
    n1, n0 = int(treated.sum()), int((~treated).sum())
    if n1 + n0 < 5 or (n0 < 2 and len(np.unique(spared[treated], axis=0)) < 2):
        return _no_adoption("too few comparison units")

    index = np.arange(periods.size, dtype=float)

    def change(Y: np.ndarray, spared: np.ndarray, live: np.ndarray, seen: np.ndarray):
        """ATT, how far chance alone moves one, and the gaps; vectorised over leading dimensions."""
        gap, _ = _gaps(Y, seen, spared, periods, places)
        ok = np.isfinite(gap)
        used = ok & live
        cells, filled = weight * used, np.where(ok, gap, 0.0)
        with np.errstate(invalid="ignore", divide="ignore"):
            att = (filled * cells).sum(axis=(-2, -1)) / cells.sum(axis=(-2, -1))
        return att, _stray(filled, ok & ~spared, used, spared.any(axis=-1)), gap

    # periods since adoption, for units that adopt
    k = index - np.searchsorted(periods, np.where(treated, first, periods[0]))[:, None]

    def drift(gap: np.ndarray, k: np.ndarray, later: np.ndarray, live: np.ndarray,
              seen: np.ndarray):
        """Slope of the gap before adoption, and what it would add to the ATT if it went on.

        If every unit adopts, unit and period effects absorb the drift that all share, which
        does no harm then. The slope says instead whether early adopters drift away from late ones.
        """
        who = later.any(axis=-1)[..., None]
        x, _ = _gaps(np.where(who, k, 0.0) if n0 else index * k, seen, later, periods, places)
        ok = np.isfinite(gap) & np.isfinite(x)
        x, filled = np.where(ok, x, 0.0), np.where(ok, gap, 0.0)
        pre, cells = weight * (who & ~later), weight * (live & ok)
        with np.errstate(invalid="ignore", divide="ignore"):
            sxx = (x**2 * pre).sum(axis=(-2, -1))
            slope = np.where(sxx > 1e-9, (x * filled * pre).sum(axis=(-2, -1)) / sxx, np.nan)
            return slope, slope * (x * cells).sum(axis=(-2, -1)) / cells.sum(axis=(-2, -1))

    def before(Y: np.ndarray, gap: np.ndarray, later: np.ndarray, seen: np.ndarray) -> np.ndarray:
        """The gaps with nothing but the time before adoption as a comparison."""
        return _gaps(Y, seen, later, periods, places)[0] if often else gap

    att, stray, gap = change(Y, spared, live, seen)
    att = float(att)
    if not np.isfinite(att):
        return _no_adoption("no treated period has an untreated comparison")
    slope, added = map(float, drift(before(Y, gap, later, seen), k, later, live, seen))
    free = seen & ~spared  # a level per unit and per period fits few cells whatever they are
    if free.sum() > sum(Y.shape) and np.abs(gap[free]).max() <= 1e-8 * np.abs(Y[seen]).max():
        return _no_adoption("where the policy is not in force the outcome never changes by itself, "
                            "or by the same amount everywhere: nothing to compare with")
    over = spared & ~live
    effect = np.zeros_like(Y)  # estimated effect by time since adoption, for the CI
    since = k if not often else index - 1 - np.maximum.accumulate(  # the last start
        np.where(live, -1, index), axis=1)
    for part in (live, over):
        for e in np.unique(since[part & np.isfinite(gap)]):
            m = part & (since == e) & np.isfinite(gap)
            effect[m] = np.average(gap[m], weights=weight[m])

    def first_and_later(since: np.ndarray, seen: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The first period after a start, and those after it. Where the period before is missing
        nobody knows whether it is the first one."""
        sure = np.zeros(seen.shape, dtype=bool)
        sure[..., 1:] = seen[..., :-1]
        return (since == 0) & sure, since > 0

    def by_age(gap: np.ndarray, live: np.ndarray, since: np.ndarray, seen: np.ndarray
               ) -> np.ndarray:
        """The effect in the first period in force, that in all later ones, and by how much the
        two differ among units that were seen in both."""
        ok = np.isfinite(gap) & live
        filled = np.where(ok, gap, 0.0)
        cells = [weight * (ok & m) for m in first_and_later(since, seen)]
        both = np.all([c.any(axis=-1) for c in cells], axis=0)[..., None]
        with np.errstate(invalid="ignore", divide="ignore"):
            start, later, same, after = ((filled * c).sum(axis=(-2, -1)) / c.sum(axis=(-2, -1))
                                         for c in (*cells, *(c * both for c in cells)))
        return np.stack([start, later, same - after])

    # Hand the whole adoption histories to other units that were there at the right time
    own = np.flatnonzero(treated)
    enter, last = seen.argmax(axis=1), periods.size - 1 - seen[:, ::-1].argmax(axis=1)
    begin, over_at = (np.searchsorted(periods, x) for x in (first, end))
    could = _could_come_and_go(own, seen, where, live, last) if often else _could_have(
        own, seen, where, begin, over_at, last)
    kind = np.unique(np.column_stack((where, live if often else begin, over_at, enter, last))[own],
                     axis=0, return_inverse=True)[1].ravel()
    most = int(np.clip(CELLS / Y.size, permutations, MORE * permutations))
    ways = _every_way(could, own, kind, most)
    if ways is not None:
        ways = rng.permutation(ways)

    def as_restless(others: np.ndarray) -> np.ndarray:
        """What turns the changes of other units into those of units as restless as ours."""
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where((others > 0) & (stray > 0), stray / others, 1.0)

    none = np.zeros((1, periods.size), dtype=bool)  # the last line: a unit without a history
    no_comparison, in_force, started = (np.r_[x, none] for x in (spared, live, later))
    enters, leaves, clock = (
        np.append(enter, 0),
        np.append(last, periods.size),
        np.r_[k, index[None]],
    )
    age = np.r_[since, index[None]]

    def parts(given: np.ndarray):
        """Some lines of ``given`` at a time, with the cells of every unit that are no comparison,
        those with the policy, and those in use."""
        for g in np.array_split(given, max(1, int(np.ceil(given.size * periods.size / 2e6)))):
            apart, use = no_comparison[g], seen & (index <= leaves[g][..., None])
            short = use & (index >= enters[g][..., None])
            yield g, apart, in_force[g], np.where(
                np.any(short & ~apart, axis=-1)[..., None], short, use)

    def changes(given: np.ndarray) -> np.ndarray:
        """What the policy seems to do for each way to hand it out."""
        a = np.concatenate([a * as_restless(usual) for a, usual, _ in (
            change(Y, *part) for _, *part in parts(given))])
        return a[np.isfinite(a)]

    def chance(given: np.ndarray) -> list[np.ndarray]:
        """The same without its effect, slopes before it (an effect is no drift of others), and how
        much of the effect there is in the first period and later."""
        fits, clean = [], Y - effect
        for g, apart, on, use in parts(given):
            c, usual, gap = change(clean, apart, on, use)
            rest = before(clean, gap, started[g], use)
            fits.append(np.stack([c, drift(rest, clock[g], started[g], on, use)[0],
                                  *by_age(gap, on, age[g], use)]) * as_restless(usual))
        return [x[np.isfinite(x)] for x in np.concatenate(fits, axis=1)]

    def rank(others: np.ndarray, own: float) -> float:
        """The share of ``others`` as far from zero as ``own``, which is one of them."""
        return (1 + int((np.abs(others) >= abs(own) * (1 - 1e-9)).sum())) / (others.size + 1)

    def p_value(placebo: np.ndarray) -> float:
        scale = float(np.mean(placebo**2))
        if ways is not None or not scale > 0:
            return rank(placebo, att)
        return max(tail_p_value(placebo**2 / scale, att**2 / scale),
                   min(_one_way(could, kind, where[own]), 1 / most))

    given = ways[:permutations] if ways is not None else _exchanged(could, own, permutations, rng)
    placebo = changes(given) if len(given) else np.zeros(0)
    if placebo.size < 9:
        return _no_adoption("too few units to re-assign the policy")
    noise, slopes, *ages = chance(given)
    se, p = float(np.sqrt(np.mean(noise**2))), p_value(placebo)
    pre_p = rank(slopes, slope) if np.isfinite(slope) and slopes.size >= 9 else float("nan")
    left = most - permutations if ways is None else len(ways) - permutations
    *parts_of_it, less = by_age(gap, live, since, seen)
    start, afterwards = ((float(x), float(np.sqrt(np.mean(a**2))) if a.size >= 9 else float("nan"))
                         for x, a in zip(parts_of_it, ages, strict=False))
    differ_p = rank(ages[2], less) if np.isfinite(less) and ages[2].size >= 9 else float("nan")
    close, drifts = (left > 0 and x < MATTERS for x in (p, pre_p))
    if close or drifts:
        given = ways[permutations:] if ways is not None else _exchanged(could, own, left, rng)
    if close:
        placebo = np.r_[placebo, changes(given)]
        p = p_value(placebo)
    if drifts:
        pre_p = rank(np.r_[slopes, chance(given)[1]], slope)
    smallest = 1 / (placebo.size + 1) if ways is not None and (left <= 0 or close) else (
        float("nan"))

    # What is left without one unit, with the policy or without? About how much each of them adds
    # to the estimate tells which have to be tried in a large panel.
    cells = np.where(live & np.isfinite(gap), weight, 0.0)
    asked, others_there = (np.zeros((where.max() + 1, periods.size)) for _ in range(2))
    np.add.at(asked, where, cells)
    np.add.at(others_there, where, free)
    known = np.where(np.isfinite(gap), gap, 0.0)
    adds = np.sign(att) * (cells * (known - att) - free * known * (
        asked / np.maximum(others_there, 1))[where]).sum(axis=1)
    pick = np.argsort(-adds, kind="stable")
    pick = pick[~treated[pick] | (n1 > 1)][:int(max(ALONE / Y.size, 10))]
    rest = change(Y, spared, live, seen & (np.arange(len(Y)) != pick[:, None])[..., None])[0]
    without = dict(zip(names[pick].tolist(), rest.tolist(), strict=True))

    gap = whole_gaps(Y, seen, spared if often else first, periods, places)
    shown = treated[:, None] & np.isfinite(gap) & (weight > 0)
    shown &= live | ~later if often else True
    path_k, path_gap, path_n = [], [], []
    for e in np.unique(k[shown]):
        m = (k == e) & shown
        if m.sum() >= max(1, 0.3 * n1):
            path_k.append(e)
            path_gap.append(float(np.average(gap[m], weights=weight[m])))
            path_n.append(int(m.sum()))
    observed, share = np.where(seen, Y, np.nan), weight.copy()
    for i in places or []:  # in the picture every place counts as much on both sides
        share[i[~treated[i]]] *= treated[i].sum() / max((~treated[i]).sum(), 1)
    actual, others = (_column_means(observed[side], share[side]) for side in (treated, ~treated))
    missing = _column_means(gap[treated], weight[treated])
    rest, usual = (later & ~live & np.isfinite(gap) & (weight > 0)), 0.0
    if often:  # a level of its own stands for all periods without it, also for those after it
        first_time = ~later & np.isfinite(gap) & rest.any(axis=1)[:, None]
        rest &= first_time.any(axis=1)[:, None]
        usual = float(gap[first_time].mean()) if first_time.any() else float("nan")
    remains = float(np.average(gap[rest], weights=weight[rest])) - usual if rest.any() else (
        float("nan"))
    full = att - usual if (att - usual) * att > 0 else att
    starts = first[treated & has_pre[~drop]] if often else first[treated]
    return AdoptionEffect(
        estimate=att, se=se, ci=(att - 1.96 * se, att + 1.96 * se), p_value=float(p),
        drift=added, pretrend_p=pre_p, n_treated=n1, n_control=n0,
        n_periods=int(periods.size),
        remains=remains, left=remains / full if full else float("nan"),
        path={"event_time": np.array(path_k), "gap": np.array(path_gap), "n": np.array(path_n)},
        trajectories={"time": periods, "treated": actual, "counterfactual": actual - missing,
                      "control": others,
                      "adoption": np.sort(starts if starts.size else first[treated]),
                      "end": np.sort(end[np.isfinite(end)]),
                      "treated_units": names[treated]},
        placebo=placebo, without=without, smallest_p=smallest,
        stretches=_stretches(live[treated], periods) if often else np.zeros((0, 3)),
        repeated=int(back[~drop].sum()) if often else 0,
        level=float(np.average(Y[live & seen], weights=weight[live & seen])),
        start=start, later=afterwards, differ_p=differ_p,
        levels=tuple(float(np.average(Y[m], weights=weight[m])) if m.any() else float("nan")
                     for m in (live & seen & m for m in first_and_later(since, seen))),
    )
