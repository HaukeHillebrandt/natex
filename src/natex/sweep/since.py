"""Since when does a group of units go a way of its own? The plainest difference-in-differences:
firms, years, and a yes/no column that says who belongs to the group in all of them.

``group_break`` looks at one number per period, the gap between both averages. Its own ups and downs
have to show what is chance, so it takes ten periods, and a clear change of few periods is not clear
to it. But every unit has a change of its own, from before a date to after it, and how much these
differ from each other says what is chance however few the periods are.

:func:`parted` tries every date. For each the changes of the units in the group are compared with
those of the others (a t-value in which both sides have a scatter of their own), and the largest
counts. Then the group is drawn again among the units, with their whole histories, and every date
is tried again: the p-value pays for the dates, and units may carry on from year to year as they
like. Two things no draw can show are part of the number that is compared. If the gap goes up and
down between the periods by more than its units explain, something else moves the group, and the
number is divided by that. And a date at which a steady drift, or one slow bend, describes the gap
as well as a jump is none. """

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
from scipy.special import gammaln

from natex.sweep.breaks import BreakTest, tail_p_value, untestable
from natex.sweep.did import SHARED, AdoptionEffect, _levels, adoption_effect

FEWEST_PERIODS, FEWEST_UNITS = 3, 5  # as many as a policy needs
PRIOR = 4.0  # so many units of both sides together count for what one side says about its scatter
BENDS = 6  # periods from which on a gap may also bend slowly instead of jumping
AT_ONCE = 4e6  # units × draws in one go


@dataclass(frozen=True)
class Gaps:
    """What :func:`parted` compares, for the real group or for many draws of it at once."""

    size: np.ndarray  # [draw, date]: how clearly the group changed then, 0 where it did not jump
    jump: np.ndarray  # [draw, date]: what a jump leaves over of the gap, in units of its noise
    smooth: np.ndarray  # [draw]: what the best smooth course leaves over


def _halves(x: np.ndarray, first: np.ndarray, periods: int) -> tuple[np.ndarray, np.ndarray]:
    """Number and sum of the known values before every date in ``first``, and from it on, along the
    last axis of ``x``: [..., date, side]."""
    there = np.isfinite(x)
    n, total = (np.cumsum(np.where(there, v, 0.0), axis=-1) for v in (1.0, x))
    before = np.stack([n[..., first - 1], total[..., first - 1]])
    return tuple(np.stack([b, a[..., [periods - 1]] - b], axis=-1)
                 for b, a in zip(before, (n, total)))


def _left(x: np.ndarray, first: np.ndarray, periods: int) -> tuple[np.ndarray, np.ndarray]:
    """What a level before every date and one after it leave over of ``x``, and how many known
    values are left once these levels are fitted."""
    n, total = _halves(x, first, periods)
    with np.errstate(invalid="ignore", divide="ignore"):
        fitted = np.where(n > 0, total**2 / n, 0.0).sum(axis=-1)
    square = np.where(np.isfinite(x), x, 0.0)**2
    return np.maximum(square.sum(axis=-1)[..., None] - fitted, 0.0), (n - (n > 0)).sum(axis=-1)


class _Units:
    """Everything about the units that does not depend on who is in the group."""

    def __init__(self, Y: np.ndarray, when: np.ndarray, first: np.ndarray):
        self.first, (_, self.m) = first, Y.shape
        seen = np.isfinite(Y)
        a, b = _levels(Y, seen)
        self.own = np.where(seen, Y - a[:, None] - b, np.nan)
        n, total = _halves(self.own, first, self.m)
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = total / n
        change = mean[..., 1] - mean[..., 0]  # [unit, date]
        self.known = np.isfinite(change)
        self.change = np.where(self.known, change, 0.0)
        rest, free = _left(self.own, first, self.m)
        self.noise = rest.sum(axis=0) / np.maximum(free.sum(axis=0), 1)  # of one value, per date
        u = (when - when.mean()) / max(float(np.ptp(when)), 1e-12)
        shapes = np.stack([u**k for k in range(3 if self.m >= BENDS else 2)], axis=1)
        self.smooth = np.linalg.qr(shapes)[0]

    def gaps(self, group: np.ndarray) -> Gaps:
        """``group``: [draw, unit], yes or no."""
        g = group.astype(float)
        n, total, square = [], [], []  # of the changes on both sides, [draw, date]
        mean, count = [], []  # of the values of both sides in every period, [draw, period]
        value, there = np.nan_to_num(self.own), np.isfinite(self.own).astype(float)
        for side in (g, 1.0 - g):
            n.append(side @ self.known)
            total.append(side @ self.change)
            square.append(side @ self.change**2)
            count.append(side @ there)
            with np.errstate(invalid="ignore", divide="ignore"):
                mean.append(np.where(count[-1] > 0, (side @ value) / count[-1], np.nan))
        with np.errstate(invalid="ignore", divide="ignore"):
            inside = [s - t**2 / k for s, t, k in zip(square, total, n)]
            usual = (inside[0] + inside[1]) / (n[0] + n[1] - 2)
            error = sum((PRIOR * usual + q) / (PRIOR + k - 1) / k for q, k in zip(inside, n))
            size = (total[0] / n[0] - total[1] / n[1]) ** 2 / error
            gap = mean[0] - mean[1]
            both = np.isfinite(gap)  # periods with rows of both sides; there may be none
            each = np.where(both, 1 / count[0] + 1 / count[1], 0.0).sum(axis=1) / both.sum(axis=1)
            scale = self.noise * each[:, None]
            rest, free = _left(gap, self.first, self.m)
            jump = rest / scale
            whole = np.where(both, gap, 0.0)
            curve = (whole**2).sum(axis=1) - ((whole @ self.smooth) ** 2).sum(axis=1)
            smooth = np.maximum(curve, 0.0)[:, None] / scale
            size = size / np.maximum(1.0, jump / np.maximum(free, 1))
        fine = np.isfinite(size) & (np.minimum(*n) >= 2) & (jump < smooth)
        return Gaps(np.where(fine, size, 0.0), jump, smooth)


def loyal(unit: np.ndarray, g: np.ndarray) -> np.ndarray:
    """The rows of units that are in the group all the time, or never."""
    known = (np.asarray(unit) >= 0) & np.isfinite(g)
    share = pd.Series(np.where(known, g, np.nan)).groupby(np.asarray(unit)).transform("mean")
    return known & share.isin([0, 1]).to_numpy()


def dates_of(when: np.ndarray, at: float | None = None,
             beside: tuple[bool, bool] = (False, False)) -> np.ndarray:
    """The positions of the periods that may be the first ones after a change. In a long panel one
    odd year at an end is no new course, and neither is one right before another change, or right
    after it (``beside``): those who had a bad year get help, and are better from the next on."""
    if at is not None:
        first = np.array([np.searchsorted(when, at - 1e-9)])
        return first[(first > 0) & (first < when.size)]
    side = int(np.clip(when.size // 4, 1, 4))
    start, end = (max(side, 2) if b else side for b in beside)
    return np.arange(start, when.size - end + 1)


def parted(
    unit: np.ndarray, t: np.ndarray, y: np.ndarray, g: np.ndarray, rng: np.random.Generator, *,
    at: float | None = None, replicas: int = 499, beside: tuple[bool, bool] = (False, False),
) -> BreakTest:
    """Did the units with ``g`` change more than the others at some date, or ``at`` a given one?

    ``unit``: an id per row, -1 unknown. Units that change sides are left out. ``beside``: another
    change of the same group comes right before the first period, or right after the last one."""
    d = pd.DataFrame({"u": unit, "t": t, "y": y, "g": g})[loyal(unit, g)].dropna()
    group = d.groupby("u")["g"].first().to_numpy() == 1
    n1, n0 = int(group.sum()), int((~group).sum())
    if min(n1, n0) < 2 or n1 + n0 < FEWEST_UNITS:
        return untestable("jump", "fewer than two units of the group, or of the others", len(d))
    Y = d.pivot_table(index="u", columns="t", values="y", aggfunc="mean")
    when = Y.columns.to_numpy(dtype=float)
    first = dates_of(when, at, beside)
    if when.size < FEWEST_PERIODS or not first.size:
        return untestable("jump", f"fewer than {FEWEST_PERIODS} periods", len(d))
    # what a period does to everybody is only known where both are seen
    seen = np.isfinite(Y.to_numpy())
    both = np.flatnonzero(seen[group].any(axis=0) & seen[~group].any(axis=0))
    if both.size < FEWEST_PERIODS or at is not None and not both[0] < first[0] <= both[-1]:
        return untestable("jump", "the group and the others are hardly ever seen at the same time",
                          len(d))
    units = _Units(Y.to_numpy(), when, first)
    if not units.noise.max() > 1e-12 * max(float(np.nanvar(Y.to_numpy())), 1e-300):
        return untestable("jump", "no unit ever changes by itself", len(d))
    real = units.gaps(group[None])
    k = int(real.size[0].argmax())
    null = []
    for some in np.array_split(np.arange(replicas), int(np.ceil(replicas * group.size / AT_ONCE))):
        drawn = rng.permuted(np.tile(group, (some.size, 1)), axis=1)
        null.append(units.gaps(drawn).size.max(axis=1))

    def ratio(size: np.ndarray) -> np.ndarray:
        """A squared t-value as a likelihood ratio, whose tail is known."""
        df = group.size - 2
        return df * np.log1p(size / df)

    ways = float(np.exp(gammaln(n1 + 1) + gammaln(n0 + 1) - gammaln(group.size + 1)))
    best = float(real.size[0, k])
    p = 1.0 if best <= 0 else min(1.0, max(ways, tail_p_value(
        ratio(np.concatenate(null)), float(ratio(np.array(best))))))
    c, rest = int(first[k]), real.jump[0] * np.minimum(1.0, 1 / np.maximum(
        real.jump[0, k] / max(when.size - 2, 1), 1.0))
    near = first[(rest - rest[k] <= 3.84) | (first == c)]  # what describes the gap about as well
    left = d["t"] < when[c]
    return BreakTest(
        "jump", float(when[c]), (float(when[near[0] - 1]), float(when[near[-1]])),
        (float(when[c - 1]), float(when[c])), float(real.smooth[0, k] - real.jump[0, k]), p,
        float("nan"), 0, 0.0, len(d), int(left.sum()), int((~left).sum()))


def clearer(t: BreakTest, units: BreakTest) -> tuple[BreakTest, bool]:
    """What the two averages say about a jump, or what the units say, if that is clearer, and
    whether it is the units. Two looks have a price: one false alarm in five may come from the
    second."""
    if np.isnan(units.p_value) or np.isnan(t.p_value):
        mine = bool(np.isfinite(units.p_value))
        return units if mine else t, mine
    if 5 * units.p_value < 1.25 * t.p_value:
        return replace(units, p_value=min(1.0, 5 * units.p_value)), True
    return t.each(lambda a: replace(a, p_value=min(1.0, 1.25 * a.p_value))), False


def few_periods(table, t) -> bool:
    """Is this a group in a panel that is too short for anything but a look at its units?"""
    x = table[t.running].values
    return t.design == "did" and table.periods(t.running) and np.unique(
        x[np.isfinite(x)]).size < SHARED


def since_then(table, t, rng: np.random.Generator) -> AdoptionEffect:
    """What changed in the units of a group from the date of ``t`` on, as if it were a policy that
    they got then."""
    v, g = table.along(t.running, t.target, t.group, break_at=(t.cutoff, t.kind)), table[t.group]
    x, ids = table[t.running].values, table.units[table.panel.unit]
    use = loyal(ids, g.values) & np.isfinite(x)
    return adoption_effect(ids[use], x[use], (g.values * (x >= t.cutoff))[use], v.values[use], rng,
                           spells=True)
