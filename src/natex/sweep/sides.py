"""Which side moved: the group, all others, or both?

The gap between a group and all others opens when the group falls, and just as much when the others
rise. So the gap says that something happened, and each side alone says to whom: what a headline
tells has to come from what the group did itself, compared with what it did before.

``who_moved``  A test of each side alone at the date of the break in the gap. Where neither of
               them breaks, the distance may have grown slowly. Sides that share good and bad years
               are the exception: there only the gap can show a break, which is why it is used.
``restless``   Do many of the other groups jump at the same date, up and down? Then somebody
               began to count in another way, and a group with the largest jump is no news.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy import stats

from natex.sweep.breaks import BreakScanner
from natex.sweep.did import GroupEffect, GroupSeries
from natex.sweep.local import LocalFit, local_fit

MOVED = 0.05  # p-value up to which a side breaks when it is looked at alone
CALM = 0.25  # the others do nothing if they change by less than this share of the gap,
SURELY = 0.5  # and certainly by less than that
MANY = 0.2  # of the other groups have their largest jump at this date
RESTLESS = 0.001  # p-value of so many at one date
LARGE = 0.1  # jumps of other groups count from this share of the gap on
FEWEST = 8  # dates to compare with
STEPS = 4  # other steps that say how large the one at the date is, where no line can be drawn


def calm(side: LocalFit | GroupEffect, gap: float) -> bool:
    """Does one side stay what it was, and certainly so, next to a ``gap`` of this size?"""
    return max(map(abs, side.ci)) <= SURELY * abs(gap) and abs(side.estimate) <= CALM * abs(gap)


@dataclass(frozen=True)
class Sides:
    """What the group and all others do at the date of a break in the gap between them."""

    group: LocalFit
    others: LocalFit
    p_group: float  # of a break of this side alone; NaN: too little is known
    p_others: float
    gap: float
    shared: bool  # good and bad years of both, so that only the gap shows a break

    @property
    def story(self) -> str:
        """Who moved: the "group", all "others", "both" (the others at least as much as the gap),
        "more" (both, the group more), "against" (in opposite directions), "neither", or
        "unclear"."""
        own, other, gap = self.group.estimate, self.others.estimate, self.gap
        breaks = self.p_others <= MOVED
        if breaks and calm(self.group, gap) and other * gap < 0:
            return "others"
        if self.others.p_value <= 0.01 and abs(other) >= abs(gap):
            return "both"
        if calm(self.others, gap) and own * gap > 0 and (
                self.p_group <= MOVED or abs(own) >= SURELY * abs(gap)):
            return "group"
        if self.p_group <= MOVED and own * gap > 0:
            return "unclear" if not breaks else "more" if other * gap > 0 else "against"
        known = np.isfinite([self.p_group, self.p_others]).all()
        return "neither" if known and not breaks and not self.shared else "unclear"


def _alone(s: GroupSeries, y: np.ndarray, n: np.ndarray, c: float, kind: str,
           rng: np.random.Generator, replicas: int) -> tuple[LocalFit, float]:
    """(change of one side at the date, p-value of a break against any smooth course)"""
    fit = local_fit(s.center, y, c, kind, weight=n)
    if np.ptp(y) == 0:  # it always stays what it is
        return replace(fit, estimate=0.0, ci=(0.0, 0.0), p_value=1.0), 1.0
    if kind == "jump" and np.isnan(fit.p_value):
        fit = _one_step(s, y, c, fit)
        return fit, fit.p_value
    p = BreakScanner(s.center, s.start, n, end=s.end, weights=n, serial=True, kinds=(kind,), at=c
                     ).scan(y, rng, replicas=replicas)[kind].p_value
    return fit, float(p)


def _one_step(s: GroupSeries, y: np.ndarray, c: float, fit: LocalFit) -> LocalFit:
    """With too few periods on one side for a line: the step at the date, next to those between
    all other neighbouring periods."""
    at, steps = int(np.searchsorted(s.start, c - 1e-9)) - 1, np.diff(y)
    if not 0 <= at < steps.size or steps.size < STEPS + 1:
        return fit
    usual = np.delete(steps, at)
    size, df = float(steps[at] - usual.mean()), usual.size - 1
    se = float(usual.std(ddof=1)) * np.sqrt(1 + 1 / usual.size)
    reach = float(stats.t.ppf(0.975, df)) * se
    p = 2 * float(stats.t.sf(abs(size) / se, df)) if se > 0 else float(size == 0)
    return replace(fit, estimate=size, se=se, ci=(size - reach, size + reach), p_value=p,
                   left=float(y[at]), right=float(y[at] + size))


def who_moved(s: GroupSeries, c: float, kind: str, gap: float, rng: np.random.Generator, *,
              replicas: int = 199) -> Sides:
    """Look at each side alone, at the date of a break of size ``gap`` between them."""
    group, p = _alone(s, s.treated, s.n_treated, c, kind, rng, replicas)
    others, q = _alone(s, s.control, s.n_control, c, kind, rng, replicas)
    at = max(int(np.argmin(np.abs(s.start - c))) - 1, 0)  # the step itself is no good or bad year
    a, b = (np.delete(np.diff(y), at) for y in (s.treated, s.control))
    shared = a.size > 2 and min(np.ptp(a), np.ptp(b)) > 0 and (
        stats.pearsonr(a, b, alternative="greater").pvalue <= 0.05)
    # a single group is noisy: where a curve could be meant as well, two straight lines decide
    return Sides(group, others, float(np.fmin(p, group.p_value)),
                 q if np.isfinite(q) else others.p_value, gap, bool(shared))


@dataclass(frozen=True)
class Restless:
    """How many other groups have their largest jump at one date."""

    jump: int = 0
    of: int = 0
    p_value: float = float("nan")
    up: int = 0  # of those that jump, next to what most groups do

    @property
    def many(self) -> bool:
        return self.p_value <= RESTLESS and self.jump >= max(2, MANY * self.of)


def restless(s: GroupSeries, t: np.ndarray, y: np.ndarray, groups: np.ndarray, skip: str, c: float,
             gap: float) -> Restless:
    """Count the groups (labels of the rows, ``skip`` is the one that is looked at) whose averages
    jump more at ``c`` than at any other date, next to what most of them do.

    A group that may jump at any date has its largest jump here once in so many dates. Two periods
    on either side are compared, so that one odd value is no jump."""
    nothing = Restless()
    ok = np.isfinite(t) & np.isfinite(y) & np.array([v is not None and v != skip for v in groups])
    k = np.searchsorted(s.start, t, side="right") - 1
    ok &= (k >= 0) & (t <= s.end[k])
    if not ok.any():
        return nothing
    who = np.unique(groups[ok].astype(str), return_inverse=True)[1]
    shape = who.max() + 1, s.start.size
    cell = who * shape[1] + k[ok]
    n, total = (np.bincount(cell, v, shape[0] * shape[1]).reshape(shape) for v in (None, y[ok]))
    use = (n > 0).mean(axis=1) >= 0.8
    at, dates = int(np.searchsorted(s.start, c)), np.arange(2, shape[1] - 1)
    if use.sum() < 3 or at not in dates:
        return nothing
    with np.errstate(invalid="ignore", divide="ignore"):
        m = total[use] / n[use]
    m = m - np.nanmedian(m, axis=0)
    jump = np.column_stack([_mean_of(m[:, j:j + 2]) - _mean_of(m[:, j - 2:j]) for j in dates])
    size = np.abs(jump - np.nanmedian(jump, axis=1, keepdims=True))  # a steady drift is no jump
    apart = np.abs(dates - at)
    here, rest = size[:, apart == 0][:, 0], size[:, apart >= 2]
    known = np.isfinite(here) & (np.isfinite(rest).sum(axis=1) >= FEWEST)
    if known.sum() < 3:
        return nothing
    top = known & (here > np.nanmax(np.where(known[:, None], rest, 0), axis=1)) & (
        here >= LARGE * abs(gap))
    of, often = int(known.sum()), 1 / (1 + rest.shape[1])
    return Restless(int(top.sum()), of, float(stats.binom.sf(top.sum() - 1, of, often)),
                    int((jump[:, apart == 0][:, 0] > 0)[top].sum()))


def _mean_of(v: np.ndarray) -> np.ndarray:
    """Per group, over the periods with a value; NaN where there are none."""
    n = np.isfinite(v).sum(axis=1)
    return np.where(n > 0, np.nansum(v, axis=1) / np.maximum(n, 1), np.nan)
