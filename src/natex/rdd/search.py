"""Where does a treatment switch? A search after LoRD3 (Herlands et al. 2018), outcome-blind.

The idea is the paper's: look for a place where the treatment jumps although its smooth
background does not, and calibrate the best of all places by repeating the whole search
on treatments drawn from that background. Two searches share it:

:func:`search_along` for one running variable uses the scanner of ``natex.sweep.breaks``:
all rows, a smooth background of data-driven flexibility, tied values kept together.

:func:`search_across` for several running variables looks inside neighbourhoods, as LoRD3
does, because only they find boundaries that are oblique, curved or merely local. Neighbourhoods
come in sizes k, 2k, 4k, ... so that power grows with the table; inside each one a step
in many directions competes with a local surface with squares, products and cubes, after a
flexible background has been taken out of the whole table. The statistic is natex's own: a
Gaussian log-likelihood ratio with one spread per neighbourhood, also for a yes/no treatment.
As in the paper, the maximum over centres, sizes and directions is calibrated in the same
replicas.

Neither function is given the outcome. Every test, also the unsuccessful ones, is
returned, so that the caller can correct over all configurations.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from functools import partial

import numpy as np
from scipy import sparse
from scipy.special import comb, expit, gammaln
from sklearn.neighbors import NearestNeighbors

from natex.estimate.held import Held
from natex.rdd.roles import MIN_UNITS, WORTH, between, loss, steady
from natex.sweep.breaks import (
    FEWEST,
    BreakTest,
    refine_jump,
    refined,
    row_scanner,
    spline_basis,
    tail_p_value,
)
from natex.sweep.columns import Variable
from natex.sweep.designs import MAX_STEPS, _steps
from natex.sweep.local import local_fit
from natex.validate.placebo import perfect_split

ALPHA = 0.05
MIN_SIDE = 10  # rows, and MIN_VALUES distinct values, on both sides of a cutoff
MIN_VALUES = 4
MOST_CUTOFFS = 6  # per configuration
BENDS = (1, 2, 3, 4)  # of the S-curve
RAMP = 0.2  # share of the range over which a smooth curve may climb from 10% to 90% of its rise
SHRINK = 1e-6  # of logistic coefficients, in units of standard deviations
MOST_ROWS = 5000  # the several-variable search takes a random sample of larger tables, by default
DIRECTIONS = 12  # per neighbourhood, besides the coordinate axes
CENTRES = 10  # neighbourhoods that cover a row, on average and per size
MANY, LARGE = 80, 10_000  # so many of each size, or whether one lies on the boundary is luck;
FEW = 20  # of those with more than LARGE rows, which take time and memory


@dataclass(frozen=True)
class Boundary:
    """A place where the treatment switches (or the best candidate for one)."""

    position: np.ndarray  # every row's place on the axis that crosses it; NaN: takes no part
    cutoff: float  # rows at or above it are on the upper side
    interval: tuple[float, float]  # 95% interval of the cutoff
    gap: tuple[float, float]  # last position below it, first one above
    llr: float  # log-likelihood gain over the best smooth description
    p_value: float  # corrected for the search inside this configuration
    p_sharp: float  # against the steepest smooth curve
    rule: bool  # the treatment is constant on both sides of it
    below: float  # treatment just below the cutoff: a share for a yes/no treatment
    above: float
    first_stage_t: float  # jump of the treatment over its standard error, near the cutoff
    running: tuple[Variable, ...]
    normal: np.ndarray  # unit vector across the boundary, in standard deviations
    scale: np.ndarray  # the standard deviations
    center: np.ndarray  # a point on it, one value per running variable
    decides: bool = False  # a rule for the whole table: no other place can add to it
    few: str | None = None  # too few different values to tell a cutoff from a slope
    mixed: np.ndarray | None = None  # rows at the cutoff itself, treated and not: no side
    offered: tuple[Variable, ...] = ()  # columns searched together, when the rule needs fewer
    p_corrected: float = float("nan")  # over all configurations, set by the caller
    p_sharp_corrected: float = float("nan")  # over the columns tried for the treatment

    @property
    def significant(self) -> bool:
        return self.p_corrected <= ALPHA


@dataclass
class Search:
    """What one configuration showed: every test made, the strongest first."""

    tests: list[Boundary] = field(default_factory=list)
    n_rows: int = 0
    reason: str | None = None  # why nothing could be tested
    note: str | None = None  # why nothing was left to test
    unit: np.ndarray | None = None  # rows with the same label were counted as one observation
    looked: int | None = None  # rows in the random sample that was searched, if not all were
    held: tuple[str, ...] = ()  # older columns: what they say about the treatment was taken out


# ---------------------------------------------------------------------------------------
# one running variable
# ---------------------------------------------------------------------------------------


def _enough(x: np.ndarray) -> bool:
    return x.size >= MIN_SIDE and np.unique(x).size >= MIN_VALUES


def _spread(x: np.ndarray) -> bool:
    """Do rows differ in ``x``? A tax that nearly everybody on one side does not pay says
    nothing about how close they are to the cutoff."""
    count = np.unique(x, return_counts=True)[1]
    return count.size >= MIN_VALUES and count.max() <= 2 / 3 * x.size


def _rule_steps(
    x: np.ndarray, t: np.ndarray, unit: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    """(cutoffs of a treatment that follows a rule in ``x`` without exception, those among them
    where both kinds of rows meet). Both are empty when there is no such rule.

    A score that was rounded after the rule had been applied has treated and untreated rows at
    one value, and that value is the cutoff. Nobody can tell their side, so they are left out;
    they must be fewer than the rows on either side. Between two cutoffs there must be
    ``MIN_SIDE`` different units, not only as many rows.
    """
    order = np.lexsort((t, x))
    xs, ts = x[order], t[order]
    mixed = np.unique(xs[1:][(xs[1:] == xs[:-1]) & (ts[1:] != ts[:-1])])
    order = order[~np.isin(xs, mixed)]
    steps = _steps(x[order], t[order])
    if steps is None or not 1 <= steps.size <= MAX_STEPS:
        return np.zeros(0), np.zeros(0)
    at = np.searchsorted(x[order], steps)
    parts = np.split(order, at)
    size = np.array([p.size if unit is None else np.unique(unit[p]).size for p in parts])
    value, step = np.nonzero((mixed[:, None] > x[order][at - 1]) & (mixed[:, None] < steps))
    if (min(size) < MIN_SIDE or not all(_enough(x[p]) for p in parts) or value.size < mixed.size
            or np.unique(step).size < step.size
            or any((x == mixed[i]).sum() >= min(parts[j].size, parts[j + 1].size)
                   for i, j in zip(value, step, strict=True))):
        return np.zeros(0), np.zeros(0)
    steps[step] = mixed[value]
    return steps, mixed


def _describe(x, t, c, unit) -> tuple[float, float, float]:
    """Treatment just below and above the cutoff, and the t-statistic of its jump (NaN when
    nothing changes there)."""
    split = perfect_split(x, t, c, unit)
    if split is not None:
        return split[0], split[1], float("inf")
    ok = np.isfinite(x) & np.isfinite(t)
    lo, hi = ok & (x < c), ok & (x >= c)
    fit = local_fit(x, t, c, "jump", unit=unit)
    if not np.isfinite(fit.estimate):
        near = [side[np.argsort(np.abs(x[side] - c), kind="stable")[:30]]
                for side in (np.flatnonzero(lo), np.flatnonzero(hi))]
        return float(t[near[0]].mean()), float(t[near[1]].mean()), float("nan")
    bottom, top = float(np.min(t[ok])), float(np.max(t[ok]))
    strength = abs(fit.estimate) / fit.se if fit.se > 0 else float("inf" if fit.estimate else "nan")
    return float(np.clip(fit.left, bottom, top)), float(np.clip(fit.right, bottom, top)), strength


def _yes_no(t: np.ndarray) -> bool:
    return set(np.unique(t)) <= {0.0, 1.0}


def _s_curve(
    z: np.ndarray, t: np.ndarray, steps: np.ndarray | None = None,
) -> np.ndarray | None:
    """The treatment along the S-shaped curve (or surface) that fits it best: the chance of a
    yes/no treatment, the expected value of a share or an amount.

    A logistic model with bends of low order, chosen by AICc. Selection can be steep: when
    everybody above 60 is likely and everybody below 50 unlikely to be treated, a straight
    or wavy background leaves a gap that looks like a cutoff, but this curve does not. It may
    also climb between two levels, from 20% to 80% say, as steeply as within ``RAMP``.
    None when the curve sorts every row of a yes/no treatment correctly: chance would have
    made exceptions, so this is a rule.
    """
    n, d = z.shape
    steps = np.zeros((n, 0)) if steps is None else steps
    yes_no, least, most = _yes_no(t), float(t.min()), float(t.max())
    t = (t - least) / (most - least)

    def misfit(curve: np.ndarray) -> np.ndarray:
        if yes_no:
            return -2 * np.log(np.where(t[:, None] > 0.5, curve, 1 - curve)).sum(axis=0)
        return n * np.log(np.maximum(((t[:, None] - curve) ** 2).mean(axis=0), 1e-12))

    best, odds, line = np.inf, np.zeros(n), np.zeros(n)
    for df in BENDS:
        for mixed in (False, True)[: 1 + (d > 1)]:
            X = np.sqrt(n) * _surface(z, [df] * d, 2 if mixed else 1, steps)
            k = X.shape[1]
            if k > n / 5:
                continue
            loss, fitted = _logistic(X, t)
            loss = (loss if yes_no else float(misfit(expit(fitted)[:, None])[0])) + _penalty(k, n)
            if (df, mixed) == (1, False):
                line = fitted
            if loss < best:
                best, odds = loss, fitted
    if yes_no and not ((odds > 0) != (t > 0.5)).any():
        return None
    share = expit(odds)
    low, high = np.quantile(line, [0.01, 0.99])
    for width in RAMP * (high - low) * 1.5 ** np.arange(4):
        rise = expit(4.4 * (line[:, None] - np.linspace(low, high, 41)) / max(width, 1e-300))
        rise -= rise.mean(axis=0)
        height = t @ rise / np.maximum((rise**2).sum(axis=0), 1e-300)
        curve = np.clip(t.mean() + rise * height, 0.005, 0.995)
        loss = misfit(curve) + _penalty(3 + d, n)
        i = int(loss.argmin())
        if loss[i] < best:
            best, share = loss[i], curve[:, i]
    return least + (most - least) * share


def _penalty(k: int, n: int) -> float:
    return 2 * k + 2 * k * (k + 1) / (n - k - 1)


def _logistic(X: np.ndarray, t: np.ndarray) -> tuple[float, np.ndarray]:
    """Deviance and fitted log-odds of a logistic model on orthogonal columns (Newton steps,
    halved when they overshoot; a trace of shrinkage keeps separated data finite)."""
    b = np.zeros(X.shape[1])

    def loss(b: np.ndarray) -> float:
        eta = X @ b
        return float(2 * (np.logaddexp(0, eta) - t * eta).sum() + SHRINK * (b @ b))

    now = loss(b)
    for _ in range(50):
        p = expit(X @ b)
        w = np.maximum(p * (1 - p), 1e-10)[:, None]
        step = np.linalg.solve((X * w).T @ X + SHRINK * np.eye(b.size),
                               X.T @ (t - p) - SHRINK * b)
        size = 1.0
        while (then := loss(b + size * step)) > now and size > 1e-4:
            size /= 2
        if not then < now - 1e-7 * (1 + now):
            break
        b, now = b + size * step, then
    return now, X @ b


Levels = list[tuple[np.ndarray, float]]  # (group of every member, how alike they are), nested


def _luck(levels: Levels, members: int, rng: np.random.Generator, b: int) -> np.ndarray:
    """Uniform draws (members, b). So many members of a group share the luck of the group that
    two of them correlate by its likeness; groups may share luck with each other in turn."""
    own = rng.random((members, b))
    if not levels:
        return own
    (group, alike), *wider = levels
    shared = _luck(wider, group.max() + 1, rng, b)[group]
    return shared if alike == 1 else np.where(rng.random(own.shape) < np.sqrt(alike), shared, own)


def _draws(t: np.ndarray, curve: np.ndarray, unit: np.ndarray | None, levels: Levels,
           rng: np.random.Generator, b: int) -> np.ndarray:
    """``b`` treatments that follow the smooth ``curve``, whole units at a time. A yes/no
    treatment is drawn with these chances; any other keeps its distances from the curve, but
    chance decides whether above or below it."""
    if _yes_no(t):
        return (_luck(levels, t.size, rng, b) < curve[:, None]).astype(float)
    ids = np.arange(t.size) if unit is None else np.unique(unit, return_inverse=True)[1]
    signs = rng.integers(0, 2, (ids.max() + 1, b))[ids] * 2.0 - 1.0
    return curve[:, None] + (t - curve)[:, None] * signs


def _alike(ids: np.ndarray, t: np.ndarray, smooth: np.ndarray) -> float:
    """How alike the rows of a unit are beyond the smooth background, from 0 to 1. It is 1
    when the treatment was given to whole units."""
    whole = np.ptp(t - (np.bincount(ids, t) / np.bincount(ids))[ids]) < 1e-9
    return 1.0 if whole else between(ids, t - smooth)


def _level(unit: np.ndarray | None, t: np.ndarray, smooth: np.ndarray) -> Levels:
    """The one level of units that are known, or none for independent rows."""
    if unit is None:
        return []
    ids = np.unique(unit, return_inverse=True)[1]
    return [(ids, _alike(ids, t, smooth))]


def _kin(
    t: np.ndarray, groups: list[np.ndarray], background: Callable[[int], np.ndarray],
) -> tuple[int | None, Levels]:
    """Do rows belong together, like the patients of a clinic that treats more often than
    others? The position in ``groups`` of the widest labels that say so, and all levels.

    A neighbourhood along a variable that is the same for all rows of a unit holds a few
    units, however many rows they have, and their habits would look like a boundary there.
    ``background`` gives the smooth surface that so many independent observations allow for:
    one that counts every patient would follow the habits of the clinics. The finest labels
    come first; wider ones, like the year in which clinics were founded, only count if the
    units themselves have something in common there.
    """
    widest: int | None = None
    levels: Levels = []
    unit = first = np.arange(t.size)  # every row's unit so far, and one row of each unit
    for i in sorted(range(len(groups)), key=lambda i: -np.unique(groups[i]).size):
        _, start, ids, size = np.unique(groups[i][first], return_index=True,
                                        return_inverse=True, return_counts=True)
        if size.size < MIN_UNITS or np.median(size) < 2:
            continue
        q, rows = background(size.size), np.bincount(unit)
        alike = _alike(ids, np.bincount(unit, t) / rows,
                       np.bincount(unit, q @ (q.T @ t)) / rows)
        if loss(ids, alike) > WORTH:
            widest, unit, first = i, ids[unit], first[start]
            levels.append((ids, alike))
    return widest, levels


def _few(x: np.ndarray, c: float, name: str) -> str | None:
    """In words: too few different values, or too few on one side of ``c``."""
    values = np.unique(x)
    below, n, where = int((values < c).sum()), values.size, ""
    if n >= FEWEST:
        n, where = (below, " below it") if 2 * below < n else (n - below, " from there on")
        if n >= MIN_VALUES:
            return None
    return f"{name} has only {n} different values{where}"


def _scan(
    x: np.ndarray, t: np.ndarray, unit: np.ndarray | None, rng: np.random.Generator,
    replicas: int, few: bool = False,
) -> BreakTest:
    """The strongest jump of ``t`` along ``x``; its ``p_sharp`` faces the S-curve.

    The most flexible wavy curve only has to fail at 5%, because it can imitate half a jump.
    """
    scanner, bins = row_scanner(x, kinds=("jump",), unit=unit, few=few)
    test = scanner.scan(bins.mean(t), rng, replicas=replicas, rows=t)["jump"]
    if not test.p_value <= ALPHA:
        return test
    if test.p_sharp <= ALPHA:
        steep, curve = test.p_value, _s_curve(x[:, None], t)
        if curve is not None:
            null = _draws(t, curve, unit, _level(unit, t, curve), rng, replicas)
            steep = max(steep, tail_p_value(scanner.gains(null, "jump"), test.gain))
        test = replace(test, p_sharp=steep)
    return refined(test, x, t, bins.start, bins.end)


def _freed(
    t: np.ndarray, held: Held | None, z: np.ndarray, ok: np.ndarray, unit: np.ndarray | None,
) -> tuple[np.ndarray, tuple[str, ...]]:
    """The treatment without what the columns ``held`` say about it, which were fixed before it,
    and the names of these columns.

    The rest scatters less, so a cutoff shows more clearly. Whatever goes along smoothly with the
    running variables ``z`` stays in the treatment: the search has a background for it.
    """
    held = None if held is None else held.among(ok, z, unit)
    if held is None:
        return t, ()
    smooth = _surface(z[ok], [8] * z.shape[1], 2, np.zeros((int(ok.sum()), 0)))
    rest = t - held.say(t, smooth, ok, unit=unit)
    # the treatment in other words is not older than itself: the checks of the place will tell
    return (t, ()) if rest[ok].var() <= 1e-6 * t[ok].var() else (rest, held.names)


def search_along(
    v: Variable, t: np.ndarray, unit: np.ndarray | None, rng: np.random.Generator,
    replicas: int = 199, held: Held | None = None,
) -> Search:
    """Cutoffs of treatment ``t`` along one running variable.

    ``held`` are columns that were fixed before the treatment; what they say about it is taken
    out, unless the treatment follows a rule without exception.
    Units that stand still along the variable are one observation each, however many rows
    they have. Most move a little, like a firm whose staff changes from year to year. If its
    treatment changes, too, that may go with the staff of the year or with the usual staff:
    then both are tried, and the p-values double.
    """
    ok = np.isfinite(v.values) & np.isfinite(t) & (True if unit is None else unit >= 0)
    still = steady(v.values, unit)
    if still is None or _rule_steps(v.values[ok], t[ok], unit[ok])[0].size:
        return _cutoffs(v, v.values, t, unit, rng, replicas, held)
    usual = _cutoffs(v, still, t, unit, rng, replicas, held, average=True)
    if any(b.rule for b in usual.tests) or not (
            _differ(v.values[ok], unit[ok]) and _differ(t[ok], unit[ok])):
        return usual
    best = min(usual, _cutoffs(v, v.values, t, unit, rng, replicas, held),
               key=lambda s: min((b.p_value for b in s.tests), default=np.inf))
    best.tests = [replace(b, p_value=min(1.0, 2 * b.p_value), p_sharp=min(1.0, 2 * b.p_sharp))
                  for b in best.tests]
    return best


def _differ(y: np.ndarray, unit: np.ndarray) -> bool:
    """Do rows of one unit differ in ``y``?"""
    order = np.lexsort((y, unit))
    return bool(((np.diff(unit[order]) == 0) & (np.diff(y[order]) != 0)).any())


def _cutoffs(
    v: Variable, x: np.ndarray, t: np.ndarray, unit: np.ndarray | None,
    rng: np.random.Generator, replicas: int, held: Held | None = None, average: bool = False,
) -> Search:
    """Cutoffs of ``t`` along ``x``, which is ``v`` or, with ``average``, its mean by unit.

    The rows on either side of the best cutoff are searched again. Two steps hide each other,
    so a cutoff that turns out to have a neighbour is tested once more without the rows
    beyond it, and its p-value doubles. A treatment that follows a rule without exception
    needs no background: its cutoffs are read off, and the p-value is the chance of a
    perfect separation. Where nothing is found, the places with fewer than ``MIN_VALUES``
    values on one side are searched, too, and so are variables with fewer than ``FEWEST``:
    nobody can compare rows there, but nobody should read that the treatment does not switch
    (``Boundary.few``).
    """
    ok = np.isfinite(x) & np.isfinite(t) & (True if unit is None else unit >= 0)
    n, group = int(ok.sum()), None if unit is None else unit[ok]
    xs, ts = x[ok], t[ok]
    if average:
        _, first, ids = np.unique(group, return_index=True, return_inverse=True)
        xs, ts, group = xs[first], np.bincount(ids, ts) / np.bincount(ids), None
    if xs.size < 2 * MIN_SIDE:
        return Search([], n, f"only {xs.size} complete {'units' if average else 'rows'} "
                             f"(need {2 * MIN_SIDE})")
    if np.ptp(ts) == 0:
        return Search([], n, "the treatment is the same in every complete row")
    steps, mixed = _rule_steps(xs, ts, group)
    taken: tuple[str, ...] = ()
    if not steps.size:
        t, taken = _freed(t, held, x[:, None], ok, unit)
        ts = np.bincount(ids, t[ok]) / np.bincount(ids) if average else t[ok]
    found: list[tuple] = []  # (cutoff, interval, gap, llr, p, p_sharp, rule)
    share = np.unique(ts, return_counts=True)[1] / xs.size
    weight = xs.size if group is None else np.unique(group).size
    edges = np.r_[-np.inf, steps, np.inf]
    left_out = ok & np.isin(x, mixed)
    for lo, c, hi in zip(edges, steps, edges[2:], strict=False):
        beside = np.where((xs >= lo) & (xs < hi) & ~np.isin(xs, mixed), xs, np.nan)
        gap = (float(np.nanmax(beside[xs < c])), float(np.nanmin(beside[xs >= c])))
        p = perfect_split(beside, ts, c, group)[2]
        if c in mixed:  # any value could have been the one that is left out
            p = min(1.0, p * np.unique(xs).size)
        found.append((float(c), gap, gap, float(-weight * (share * np.log(share)).sum()), p, p,
                      True))

    def scan(rows: np.ndarray) -> BreakTest:
        return _scan(xs[rows], ts[rows], None if group is None else group[rows], rng, replicas)

    def neighbours(c: float) -> tuple[float, float]:
        """The cutoffs next to ``c``. Only one that is clear among all places tried here may
        narrow the view of another."""
        clear = np.array([f[0] for f in found if f[5] * len(found) <= ALPHA])
        return clear[clear < c].max(initial=-np.inf), clear[clear > c].min(initial=np.inf)

    reason, seen = None, []  # rows in which each cutoff was found
    todo = [] if steps.size else [np.ones(xs.size, dtype=bool)]
    while todo and len(found) < 3 * MOST_CUTOFFS:
        rows = todo.pop(0)
        if rows.sum() < 2 * MIN_SIDE:
            continue
        test = scan(rows)
        if not np.isfinite(test.p_value):
            reason = reason or test.reason
            continue
        seen.append(rows)
        found.append((test.cutoff, test.cutoff_ci, test.gap, max(test.gain, 0.0) / 2,
                      test.p_value, test.p_sharp, False))
        # two steps up look like a slope, a step up and one down like a hump, so the first look
        # goes on without a clear cutoff: the best place is one of the two steps
        if test.p_value <= ALPHA or rows.all():
            todo += [rows & (xs < test.cutoff), rows & (xs >= test.cutoff)]
    for i, rows in enumerate(seen):
        c, interval, gap, llr, p, p_sharp, _ = found[i]
        lo, hi = neighbours(c)
        near = (xs >= lo) & (xs < hi)
        if near.sum() < rows.sum():
            test = scan(near)
            if test.p_value < p and interval[0] <= test.cutoff <= interval[1]:
                c, interval, gap, llr, p, p_sharp = (test.cutoff, test.cutoff_ci, test.gap,
                                                     test.gain / 2, test.p_value, test.p_sharp)
            found[i] = c, interval, gap, llr, min(1.0, 2 * p), min(1.0, 2 * p_sharp), False
    count = np.unique(xs, return_counts=True)[1]
    crowded = max(count[:MIN_VALUES - 1].sum(), count[1 - MIN_VALUES:].sum()) >= MIN_SIDE
    if not any(f[4] <= ALPHA for f in found) and (count.size < FEWEST or crowded):
        test = _scan(xs, ts, group, rng, replicas, few=True)
        if np.isfinite(test.p_value) and _few(xs, test.cutoff, v.key):
            found.append((test.cutoff, test.cutoff_ci, test.gap, max(test.gain, 0.0) / 2,
                          test.p_value, 1.0, False))
    out = []
    for c, interval, gap, llr, p, p_sharp, rule in found:
        lo, hi = neighbours(c)
        here = left_out & (x == c)
        place = np.where(ok & ~left_out & (x >= lo) & (x < hi), x, np.nan)
        below, above, strength = _describe(place, t, c, unit)
        out.append(Boundary(place, c, interval, gap, llr, p, p_sharp, rule, below, above,
                            strength, (v,), np.ones(1), np.ones(1), np.array([c]), rule,
                            few=None if rule else _few(xs, c, v.key),
                            mixed=here if here.any() else None))
    return Search(out, n, None if out else reason, unit=unit, held=taken)


# ---------------------------------------------------------------------------------------
# several running variables
# ---------------------------------------------------------------------------------------


def _surface(z: np.ndarray, df: list[int], mixed: int, steps: np.ndarray) -> np.ndarray:
    """Orthonormal columns of a smooth surface: a spline with ``df`` columns per variable,
    products of pairs up to the total degree ``mixed``, and the steps already found along
    single variables. The first column is constant."""
    n, d = z.shape
    u = (z - z.min(axis=0)) / np.where(np.ptp(z, axis=0) > 0, np.ptp(z, axis=0), 1.0)
    cols = [np.ones(n)]
    for j in range(d):
        order = np.argsort(u[:, j], kind="stable")
        curve = spline_basis(u[order, j], np.ones(n), df[j])
        back = np.empty_like(curve)
        back[order] = curve
        cols += list(back.T)
    cols += [u[:, i] ** a * u[:, j] ** b for i in range(d) for j in range(i + 1, d)
             for a in range(1, mixed) for b in range(1, mixed - a + 1)]
    X = np.stack([*cols, *steps.T], axis=1)
    length = np.sqrt((X**2).sum(axis=0))
    q, r = np.linalg.qr(X[:, length > 0] / length[length > 0])
    size = np.abs(np.diag(r))
    return q[:, size > 1e-8 * size.max()]


def _background(z: np.ndarray, t: np.ndarray, steps: np.ndarray, independent: int) -> np.ndarray:
    """The surface that AICc prefers for the treatment, one step more flexible.

    Every variable has a flexibility of its own, and so have the products of pairs; they
    are raised in turn while that helps. ``independent`` counts the rows, or the units.
    """
    n, d = z.shape
    menus = [(1, 2, 3, 4, 6, 8, 12)] * d + [(1, 2, 3, 4) if d <= 3 else (1, 2)] * (d > 1)

    def surface(at: list[int]) -> np.ndarray:
        level = [menu[i] for menu, i in zip(menus, at, strict=True)]
        return _surface(z, level[:d], level[d] if d > 1 else 1, steps)

    def criterion(at: list[int]) -> float:
        q = surface(at)
        k = q.shape[1]
        if k > independent / 5 and any(at):
            return np.inf
        left = t - q @ (q.T @ t)
        return (independent * np.log(max(float(left @ left) / n, 1e-12)) + 2 * k
                + 2 * k * (k + 1) / max(independent - k - 1, 1))

    at = [0] * len(menus)
    best, before = criterion(at), np.inf
    while best < before:
        before = best
        for j, menu in enumerate(menus):
            for up in range(at[j] + 1, min(at[j] + 4, len(menu))):  # may pass a bad step
                trial = [*at[:j], up, *at[j + 1:]]
                value = criterion(trial)
                if value < best:
                    best, at = value, trial
    looser = [min(i + 1, len(menu) - 1) for i, menu in zip(at, menus, strict=True)]
    return surface(looser if np.isfinite(criterion(looser)) else at)


@dataclass
class _Size:
    """All neighbourhoods of one size: who is in them, their smooth part, their steps."""

    members: np.ndarray  # (centres, m)
    smooth: sparse.csr_matrix  # orthonormal local surface, p rows per centre
    steps: sparse.csr_matrix  # one unit contrast per centre and direction
    centre: np.ndarray  # of every step
    where: np.ndarray  # row of the table at every centre
    normal: np.ndarray  # of every step
    left_over: int  # degrees of freedom


def _neighbourhoods(
    z: np.ndarray, known: np.ndarray, m: int, rng: np.random.Generator, unit: np.ndarray | None,
) -> _Size:
    """Neighbourhoods of ``m`` rows. Steps already ``known`` belong to the smooth part of
    each, with a size of their own there, so that they are not found a second time."""
    n, d = z.shape
    count = min(n, max(int(np.ceil(CENTRES * n / m)), MANY if m <= LARGE else FEW))
    where = np.sort(rng.choice(n, count, replace=False))
    members = NearestNeighbors().fit(z).kneighbors(z[where], m, return_distance=False)
    w = z[members] - z[where][:, None, :]
    w = w / np.maximum(np.sqrt((w**2).sum(axis=2)).max(axis=1), 1e-300)[:, None, None]
    pairs = [(i, j) for i in range(d) for j in range(i, d) if d <= 4 or i == j]
    X = np.concatenate([np.ones((count, m, 1)), w, w**3,
                        np.stack([w[:, :, i] * w[:, :, j] for i, j in pairs], axis=2)], axis=2)
    q, r = np.linalg.qr(X)
    size = np.abs(np.diagonal(r, axis1=1, axis2=2))
    q = q * (size > 1e-8 * size.max(axis=1, keepdims=True))[:, None, :]
    for step in known.T:
        new = step[members]
        for _ in range(2):
            new = new - np.einsum("cmp,cp->cm", q, np.einsum("cmp,cm->cp", q, new))
        norm = np.sqrt((new**2).sum(axis=1, keepdims=True))
        q = np.concatenate([q, np.where(norm > 1e-6, new / np.maximum(norm, 1e-300), 0.0)
                            [:, :, None]], axis=2)
    # across the direction to a neighbour, as in the paper, but to twelve only; and across each axis
    far = w[:, np.linspace(m // 2, m - 1, DIRECTIONS).astype(int), :]
    far = far / np.maximum(np.sqrt((far**2).sum(axis=2)), 1e-300)[:, :, None]
    normal = np.concatenate([np.broadcast_to(np.eye(d), (count, d, d)), far], axis=1)
    s = np.einsum("cmd,ckd->ckm", w, normal)
    side = (s >= 0).astype(float)
    a = side - np.einsum("cmp,ckp->ckm", q, np.einsum("cmp,ckm->ckp", q, side))
    norm = np.sqrt((a**2).sum(axis=2))
    right = side.sum(axis=2)
    ok = (np.minimum(right, m - right) >= MIN_SIDE) & (norm > 1e-3 * np.sqrt(m))
    ordered = np.sort(s, axis=2)
    values = np.concatenate([np.ones((*ok.shape, 1), dtype=bool), np.diff(ordered) > 1e-9], axis=2)
    upper = (values & (ordered >= 0)).sum(axis=2)
    ok &= np.minimum(upper, values.sum(axis=2) - upper) >= MIN_VALUES
    if unit is not None:  # rows of one unit count once
        weight = np.stack([1.0 / np.bincount(ids)[ids] for ids in (
            np.unique(row, return_inverse=True)[1] for row in unit[members])])
        upper = np.einsum("ckm,cm->ck", side, weight)
        ok &= np.minimum(upper, weight.sum(axis=1)[:, None] - upper) >= MIN_UNITS / 2
    c, k = np.nonzero(ok)
    p = q.shape[2]
    return _Size(
        members=members,
        smooth=sparse.csr_matrix(
            (q.transpose(0, 2, 1).ravel(), np.repeat(members, p, axis=0).ravel(),
             np.arange(0, count * p * m + 1, m)), shape=(count * p, n)),
        steps=sparse.csr_matrix(
            ((a[c, k] / norm[c, k][:, None]).ravel(), members[c].ravel(),
             np.arange(0, c.size * m + 1, m)), shape=(c.size, n)),
        centre=c, where=where, normal=normal[c, k], left_over=m - p - 1)


def _gains(sizes: list[_Size], y: np.ndarray, floor: float) -> list[np.ndarray]:
    """Twice the log-likelihood ratio of every step, for every column of ``y``.

    ``floor`` keeps a perfect fit finite: it adds the weight of a few unexplained rows.
    """
    out = []
    for s in sizes:
        count, m = s.members.shape
        inside = sparse.csr_matrix((np.ones(count * m), s.members.ravel(),
                                    np.arange(0, count * m + 1, m)), shape=(count, y.shape[0]))
        flat = ((s.smooth @ y) ** 2).reshape(count, -1, y.shape[1]).sum(axis=1)
        before = np.maximum(inside @ y**2 - flat, 0.0)[s.centre]
        after = np.maximum(before - (s.steps @ y) ** 2, 0.0)
        out.append(s.left_over * np.log((before + floor) / (after + floor)))
    return out


def search_across(
    vs: list[Variable], t: np.ndarray, unit: np.ndarray | None, rng: np.random.Generator,
    replicas: int = 199, k: int = 50, known: dict[str, list[float]] | None = None,
    groups: Sequence[np.ndarray] = (), most_rows: int = MOST_ROWS,
    held: Held | None = None,
) -> Search:
    """Boundaries of treatment ``t`` in the space of several running variables.

    ``known`` lists the cutoffs already found along single variables; they belong to the
    background, so that only what they do not explain is reported here. When no ``unit`` is
    given, the rows that share one of the labels in ``groups`` or a value of a running
    variable are checked for something in common. Of more than ``most_rows`` rows a random
    sample is searched, and ``looked`` tells how many; the place itself, and everything that
    is measured there, uses all of them. ``held`` is taken out as in :func:`search_along`.
    """
    z = np.stack([v.values for v in vs], axis=1)
    ok = np.isfinite(z).all(axis=1) & np.isfinite(t) & (True if unit is None else unit >= 0)
    still = [steady(v.values, unit) for v in vs]
    alone = unit is None or any(x is None for x in still) or (  # every row is an observation
        _differ(t[ok], unit[ok]) and any(_differ(x, unit[ok]) for x in z[ok].T))
    rows, ts = np.flatnonzero(ok), t[ok]
    if not alone:  # a unit that stands still is one
        z = np.stack(still, axis=1)
        _, first, ids = np.unique(unit[ok], return_index=True, return_inverse=True)
        rows, ts = rows[first], np.bincount(ids, ts) / np.bincount(ids)
    n, d = int(ok.sum()), z.shape[1]
    least = max(k, 3 * (1 + 2 * d + (d * (d + 1) // 2 if d <= 4 else d)))
    if rows.size < 2 * max(least, 30):
        return Search([], n, f"only {rows.size} complete {'rows' if alone else 'units'} for a "
                             f"joint search over {d} variables (need {2 * max(least, 30)} with "
                             f"k={k})")
    if np.ptp(ts) == 0:
        return Search([], n, "the treatment is the same in every complete row")
    middle, sd = z[ok].mean(axis=0), z[ok].std(axis=0)
    z = (z - middle) / np.where(sd > 0, sd, 1.0)
    done, some = Search, slice(None)
    if rows.size > most_rows:
        some = np.sort(rng.choice(rows.size, most_rows, replace=False))
        rows, ts = rows[some], ts[some]
        done = partial(Search, looked=most_rows if alone else
                       int(np.isin(unit[ok], unit[rows]).sum()))
    m, zs = rows.size, z[rows]
    group = None if unit is None or not alone else unit[rows]
    yes_no = _yes_no(ts)

    def boundary(near, centre, normal, llr, p, decides=False) -> Boundary | None:
        return _boundary(vs, z, near, t, unit, centre, normal, llr, p, middle, sd, decides)

    straight = plane(zs, ts) if yes_no and group is None else None
    if straight is not None:
        normal, offset, llr, p = straight
        needed = _needed(zs, ts, normal)
        if len(needed) < d:
            fewer = search_across([vs[j] for j in needed], t, unit, rng, replicas, k, known, groups,
                                  most_rows, held)
            if fewer.tests and fewer.tests[0].decides:
                b = fewer.tests[0]
                fewer.tests = [replace(b, p_value=max(p, b.p_value), p_sharp=max(p, b.p_sharp),
                                       offered=tuple(vs))]
                return fewer
        found = boundary(ok, offset * normal, normal, llr, (p, p), decides=True)
        if found is None:
            return done([], n, "a rule decides the treatment, but on one side of it the "
                               "running variables hardly vary")
        if found.rule:
            return done([found], n, unit=unit)
    else:
        t, taken = _freed(t, held, z, ok, unit)
        ts = (t[ok] if alone else np.bincount(ids, t[ok]) / np.bincount(ids))[some]
        yes_no, done = _yes_no(ts), partial(done, held=taken)
    steps = np.array([(v.values[rows] >= c).astype(float) for v in vs
                      for c in (known or {}).get(v.key, [])]).reshape(-1, m).T
    background = partial(_background, zs, ts, steps)
    levels: Levels = []
    if alone and unit is None:
        labels = [np.unique(column, return_inverse=True)[1] for column in z.T]
        labels += [np.where(g >= 0, g, g.max() + 1 + np.arange(g.size)) for g in groups]
        widest, levels = _kin(ts, [g[rows] for g in labels], background)
        if widest is not None:
            unit, group = labels[widest], labels[widest][rows]
    q = background(m if group is None else np.unique(group).size)
    fitted = q @ (q.T @ ts)
    levels = levels or _level(group, ts, fitted)
    nothing = float(((ts - fitted) ** 2).sum()) <= 1e-9 * max(float((ts**2).sum()), 1e-300)
    sizes = [] if nothing else [_neighbourhoods(zs, steps, size, rng, group)
                                for size in least * 2 ** np.arange(12) if size <= m / 2]
    if not any(s.centre.size for s in sizes):
        if known and nothing:
            return done([], n, note="cutoffs in single variables explain every row, so "
                                    "nothing is left for several together")
        return done([], n, f"no neighbourhood of {least} rows has {MIN_SIDE} rows and "
                           f"{MIN_VALUES} distinct values on both sides of a split")
    floor = 4.0 * float(ts.var())

    def null(share: np.ndarray, b: int) -> np.ndarray:
        """Largest gain in ``b`` treatments drawn from the background, whole units at a time."""
        y = _draws(ts, share, group, levels, rng, b)
        return np.max([g.max(axis=0) for g in _gains(sizes, y - q @ (q.T @ y), floor)
                       if g.size], axis=0)

    gains = [g[:, 0] for g in _gains(sizes, (ts - fitted)[:, None], floor)]
    best = max(float(g.max()) for g in gains if g.size)
    curve = np.clip(fitted, 0.005, 0.995) if yes_no else fitted
    sup = null(curve, min(19, replicas))  # most questions are settled by a first look
    for enough, total in ((0.3, min(99, replicas)), (0.15, replicas)):
        if (1 + int((sup >= best).sum())) / (sup.size + 1) > enough or total <= sup.size:
            break
        sup = np.r_[sup, null(curve, total - sup.size)]
    share = _s_curve(zs, ts, steps) if tail_p_value(sup, best) <= ALPHA else None
    steep = sup if share is None else null(share, replicas)
    out: list[Boundary] = []
    seen = np.zeros(m, dtype=bool)
    sides = list(steps.T > 0)  # of every boundary known so far
    for g, i, j in sorted(((g, i, j) for i, gain in enumerate(gains)
                           for j, g in enumerate(gain)), key=lambda r: -r[0]):
        s, p = sizes[i], tail_p_value(sup, g)
        if len(out) == MOST_CUTOFFS or (out and p > ALPHA):
            break
        inside, normal = s.members[s.centre[j]], s.normal[j]
        centre = zs[s.where[s.centre[j]]]
        side = (zs - centre) @ normal >= 0
        if seen[inside].mean() > 0.2 or any(
            abs(np.mean(side[inside] == other[inside]) - 0.5) > 0.4 for other in sides
        ):
            continue  # the same boundary, seen from another centre or along one variable
        seen[inside] = True
        sides.append(side)
        away = np.sqrt(((z - centre) ** 2).sum(axis=1))
        near = ok & (away <= away[rows[inside]].max() * (1 + 1e-9))
        found = boundary(near, centre, normal, g / 2, (p, max(p, tail_p_value(steep, g))))
        if found is not None:
            out.append(found)
    return done(out, n, unit=unit)


def plane(z: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, float, float, float] | None:
    """A straight boundary that sorts a yes/no treatment without any exception, or None:
    (unit vector across it, offset, log-likelihood gain, p).

    The p-value is the share of all ways to hand out as many treatments that a straight
    boundary could sort (counted by Cover 1965, whatever the smooth background).
    """
    n, d = z.shape
    odds = _logistic(np.sqrt(n) * _surface(z, [1] * d, 1, np.zeros((n, 0))), t)[1]
    if ((odds > 0) != (t > 0.5)).any():
        return None
    weight = np.linalg.lstsq(np.c_[np.ones(n), z], odds, rcond=None)[0]
    size = float(np.linalg.norm(weight[1:]))
    share = float(t.mean())
    sortable = np.log(2 * comb(n - 1, np.arange(d + 1)).sum())
    ways = gammaln(n + 1) - gammaln(t.sum() + 1) - gammaln(n - t.sum() + 1)
    return (weight[1:] / size, -float(weight[0]) / size,
            -n * (share * np.log(share) + (1 - share) * np.log(1 - share)),
            float(min(1.0, np.exp(sortable - ways))))


def _needed(z: np.ndarray, t: np.ndarray, normal: np.ndarray) -> list[int]:
    """The columns that a rule needs. One after another is left out, the least important first,
    as long as a straight boundary still sorts every row."""
    use = list(range(z.shape[1]))
    for j in np.argsort(np.abs(normal)):
        fewer = [i for i in use if i != j]
        if len(fewer) > 1 and plane(z[:, fewer], t) is not None:
            use = fewer
    return use


def _boundary(
    vs, z, near, t, unit, centre, normal, llr, p, middle, sd, decides,
) -> Boundary | None:
    """The boundary through ``centre`` as a design: the distance from it is the position.

    The search tries a few directions and splits through a row that happened to be close.
    Here the direction in which the treatment changes most competes with that one, and
    the split moves to the place where the treatment jumps most. None when a variable that
    the boundary crosses hardly varies on one side: then nothing there is comparable.
    """
    w = z - centre
    radius = float(np.sqrt((w[near] ** 2).sum(axis=1)).max())
    slope = np.linalg.lstsq(np.c_[np.ones(near.sum()), w[near]], t[near], rcond=None)[0][1:]
    best = None
    for way in (normal, slope / max(float(np.linalg.norm(slope)), 1e-300)):
        way = way * np.sign(way[np.abs(way).argmax()])  # above: more of the main variable
        s = w @ way
        c, gap, interval = refine_jump(s[near], t[near], 0.0, -0.25 * radius, 0.25 * radius)
        if np.isnan(c) or not (_enough(s[near & (s < c)]) and _enough(s[near & (s >= c)])):
            if best is not None or not (near & (s < 0)).any():
                continue
            c = float(s[near & (s >= 0)].min())
            gap = interval = (float(s[near & (s < 0)].max()), c)
        if not all(_spread(z[side, j]) for j in np.flatnonzero(np.abs(way) > 0.3)
                   for side in (near & (s < c), near & (s >= c))):
            continue
        scatter = sum(float(((t[side] - t[side].mean()) ** 2).sum())
                      for side in (near & (s < c), near & (s >= c)))
        if best is None or scatter < best[0]:
            best = scatter, way, np.where(near, s, np.nan), c, gap, interval
    if best is None:
        return None
    _, way, position, c, gap, interval = best
    below, above, strength = _describe(position, t, c, unit)
    rule = perfect_split(position, t, c, unit) is not None
    return Boundary(position, c, interval, gap, float(llr), *p, rule, below, above, strength,
                    tuple(vs), way, sd, middle + sd * (centre + c * way), decides)


def corrected(searches: dict[tuple[str, frozenset[str]], Search], adjust) -> None:
    """Write both p-values corrected; ``searches`` go by (treatment, running variables).

    The one of a place is corrected over every test of every configuration. A rule that sorts
    every row is read off, so it is no discovery that makes room for doubtful ones: an age
    group in the table would otherwise help coin flips through. The one against steep curves
    is multiplied by the number of columns tried for the treatment, because each of them
    offers one such curve.
    """
    tests = [(treatment, s, i) for (treatment, _), s in searches.items()
             for i in range(len(s.tests))]
    p = np.array([s.tests[i].p_value for _, s, i in tests], dtype=float)
    rule = np.array([s.tests[i].decides for _, s, i in tests], dtype=bool)
    q = adjust(p)
    q[~rule] = adjust(p[~rule])
    tried: dict[str, set[str]] = {}
    for treatment, names in searches:
        tried.setdefault(treatment, set()).update(names)
    for (treatment, s, i), value in zip(tests, q, strict=True):
        b = s.tests[i]
        sharp = float(np.minimum(1.0, len(tried[treatment]) * b.p_sharp))
        s.tests[i] = replace(b, p_corrected=float(value), p_sharp_corrected=sharp)
