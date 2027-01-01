"""Excess mass: do more rows sit at a threshold than the rest of the distribution predicts?

Whoever gains from staying on one side of a threshold (a tax bracket, a subsidy limit, a pass
mark) moves there, and rows pile up around it. The rows are counted in even bins, a smooth
curve is fitted to the bins away from the threshold, and the rows above that curve are the
excess mass (Saez 2010; Chetty et al. 2011; Kleven and Waseem 2013).

* Bins are whole multiples of the measuring unit and start at the threshold, so no bin holds
  more possible values than another (ages, hours, rounded money). When many values end alike
  (0.99, or 000), that ending repeats in a larger unit, and the bins are multiples of it.
* Nobody has to say how wide the pile is: narrow and wide bins and windows of several widths
  are tried, on both sides and on either side of the threshold, and the p-value counts that
  search.
* The number of rows may also step up or down at the threshold for good. That is not a pile:
  the extra rows must stand out whether or not the curve is allowed to step there.
* The scatter of the other bins, not Poisson theory, says how far a count strays by chance.
  Data without a pile are drawn around the best smooth curve through all bins, so the top of a
  hump does not count as a pile.
* Rounded data pile up at every round number, and prices at .99. When the extra rows share one
  value, they are compared with the rows at all other values that are as round or end alike.
* A pile at one value farther away (40 hours a week, for a limit at 35) belongs to that value.
  Its rows are set aside.
* A threshold that nobody named can be searched for (:func:`find_pile`). Rules use round
  numbers, so all of them are tried and the p-value counts them. The hump of a distribution
  looks like a wide pile, so only a narrow one is believed there.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from functools import lru_cache

import numpy as np
from scipy import stats

from natex.sweep.breaks import smooth_bases, tail_p_value

WIDTHS = (1, 3)  # of the bins, relative to the narrowest that hold enough rows
REACH = 20  # bins on either side that the curve is fitted to: further away says little
HALF_WIDTHS = (1, 2, 3, 4, 6)  # of the windows tried, in bins
BESIDE = 5  # bins needed on either side of a window to draw the curve
HUMP = 4  # terms of a curve that can describe the top of a hump: with more it follows a pile
SIDES = ("both sides", "below", "above")
NAN = float("nan")
MOST_ROUND = 40  # round values tried in an open search
NARROW = 0.2  # widest pile in an open search, in standard deviations of the whole
DECADES = 1.3  # from here on a quantity is round in its leading digit
PROMISING = 0.2  # p-value of an open search up to which its pile is measured with more replicas
MANY = 20  # times as many


@dataclass(frozen=True)
class ExcessMass:
    """The pile of rows at one threshold, and what a figure of it needs."""

    threshold: float
    rows: float  # rows in ``place``
    usual: float  # rows that the curve predicts there
    excess: float  # the difference
    se: float
    ci: tuple[float, float]
    p_value: float  # of a pile this clear without any reason for one
    share: float  # excess as a share of all rows
    response: float  # excess over the rows expected per unit of x: how far the last one moved
    side: str  # where the extra rows sit: one of SIDES
    place: tuple[float, float]  # the values counted, from the first to the last
    window: tuple[float, float]  # the values left out when the curve is fitted
    edges: np.ndarray
    observed: np.ndarray  # rows per bin
    expected: np.ndarray  # rows per bin on the curve
    n: int
    elasticity: float = NAN  # only when the size of the kink is given
    elsewhere: float = NAN  # if it is clear: share of the other places with a pile as clear
    pile: float = NAN  # the single value that holds most of the extra rows, if there is one
    round_step: float = NAN  # it was compared with the values at multiples of this from it
    round_p: float = NAN
    others: dict[float, float] = field(default_factory=dict)  # their rows, for each one around
    aside: dict[float, int] = field(default_factory=dict)  # piles at other values, and their rows
    tried: int = 1  # thresholds that the p-value counts
    reason: str | None = None  # why nothing could be said


def excess_mass(
    values: np.ndarray,
    threshold: float,
    rng: np.random.Generator,
    *,
    within: float | None = None,
    widest: float | None = None,
    kink: float | None = None,
    replicas: int = 499,
) -> ExcessMass:
    """Test for and measure the rows that pile up at ``threshold``.

    ``within`` limits the curve to values this close to the threshold, and ``widest`` the
    range of values that may count as the pile. ``kink`` is the size of
    the change in incentives there, as the log change of what is kept of one more unit:
    log((1 - t0) / (1 - t1)) for tax rates t0 and t1. It turns the pile into an elasticity.
    """
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    n, t = x.size, float(threshold)
    grids = _grids(x if within is None else x[np.abs(x - t) <= within], t)
    if isinstance(grids, str):
        return _nothing(t, n, grids)
    tried = [_measure(x, n, t, *grid, np.inf if widest is None else widest, rng, replicas)
             for grid in grids]
    e = min(tried, key=lambda e: np.nan_to_num(e.p_value, nan=2.0))
    p = np.minimum(1.0, e.p_value * sum(o.reason is None for o in tried))
    return replace(e, p_value=float(p), elasticity=e.response / t / kink if kink and t else NAN)


def round_values(values: np.ndarray, most: int = MOST_ROUND) -> np.ndarray:
    """The round numbers inside the bulk of the values: the finest set of at most ``most``.

    Multiples of 1, 2.5 or 5 times a power of ten; 1, 2 and 5 times every power of ten for a
    quantity that spans orders of magnitude.
    """
    x = np.asarray(values, dtype=float)
    lo, hi = np.quantile(x[np.isfinite(x)], [0.02, 0.98])
    if lo > 0 and np.log10(hi / lo) > DECADES:
        powers = np.arange(np.floor(np.log10(lo)), np.ceil(np.log10(hi)) + 1)
        for leads in ((1, 2, 5), (1, 3), (1,)):
            out = np.array([float(f"{lead}e{int(k)}") for k in powers for lead in leads])
            out = out[(out >= lo) & (out <= hi)]
            if out.size <= most:
                return out
        return out[-most:]
    best = np.empty(0)
    if hi > lo:
        top = int(np.floor(np.log10(hi - lo))) + 1
        for power in range(top, top - 5, -1):
            for lead in (5.0, 2.5, 1.0):
                step = lead * 10.0**power
                some = np.arange(np.ceil(lo / step), np.floor(hi / step) + 1) * step
                if some.size > most:
                    return best
                best = some if some.size else best
    return best


def find_pile(
    values: np.ndarray, rng: np.random.Generator, *, replicas: int = 199
) -> ExcessMass:
    """The clearest narrow pile at any round value; its p-value counts all values tried. If it is
    promising it is measured once more, with new and with many more ``replicas``: the clearest of
    thirty looks clearer than it is, and how far out it lies says little if it rests on a few."""
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    tried = round_values(x) if x.size >= 50 else np.empty(0)
    found = [e for t in tried
             if (e := excess_mass(x, t, rng, widest=widest_pile(x, t), replicas=replicas))
             .reason is None]
    if not found:
        return _nothing(NAN, x.size, "too few rows around any round value")
    best = min(found, key=lambda e: e.p_value)
    if best.p_value * len(found) <= PROMISING:
        t = best.threshold
        best = excess_mass(x, t, rng, widest=widest_pile(x, t), replicas=MANY * replicas)
    return replace(best, p_value=min(1.0, best.p_value * len(found)), tried=len(found))


def widest_pile(x: np.ndarray, threshold: float) -> float:
    """How wide a pile may be that nobody announced: humps of the distribution are wider."""
    lo, q1, q3, hi = np.quantile(x, [0.02, 0.25, 0.75, 0.98])
    if lo > 0 and np.log10(hi / lo) > DECADES:  # a share of the threshold
        return NARROW * float(np.log(q3 / q1)) / 1.35 * abs(threshold)
    return NARROW * float(q3 - q1) / 1.35


def _nothing(t: float, n: int, reason: str) -> ExcessMass:
    none = np.empty(0)
    return ExcessMass(t, *[NAN] * 4, (NAN, NAN), *[NAN] * 3, "", *[(NAN, NAN)] * 2, none, none,
                      none, n, reason=reason)


def _grids(x: np.ndarray, t: float) -> list[tuple[np.ndarray, float, int]] | str:
    """Even bins, narrow and wide: their edges, the measuring unit (0: none), and which of the
    edges is the threshold."""
    v = np.unique(x)
    if x.size < 50 or v.size < 15:
        return f"too few rows ({x.size}) or different values ({v.size}): it takes 50 and 15"
    step = float(np.diff(v).min())
    place = (v - v[0]) / step
    if place[-1] > 1e5 or not np.allclose(place, np.round(place), atol=1e-4):
        step = 0.0
    lo, hi = np.quantile(x, [0.01, 0.99])
    near = 4 * float(np.median(np.abs(x - t))) or np.inf  # in skewed data the rows near t decide
    least = min(hi - lo, near) / float(np.clip(2 * np.sqrt(x.size), 20, 100))
    if least == 0:
        return "almost all rows have the same value"
    unit = _rounded_to(x, step, least)
    grids = {}
    for scale in WIDTHS:
        width = unit * np.ceil(scale * least / unit - 1e-6) if unit else scale * least
        first, last = np.ceil((lo - t) / width - 1e-6), np.floor((hi + step - t) / width + 1e-6)
        if first < 0 < last:
            grids[width] = (t + width * np.arange(first, last + 1), step, int(-first))
    return list(grids.values()) or "the threshold is outside the bulk of the data"


def _rounded_to(x: np.ndarray, step: float, width: float) -> float:
    """The power of ten, no wider than two bins, in which many values end alike: 1 for prices of
    3.99 and 5.99. Without any: the measuring unit."""
    least = np.log10(max(2 * step, width / 1000))
    for power in range(int(np.floor(np.log10(2 * width))), int(np.ceil(least)) - 1, -1):
        r = 10.0**power
        ending = np.round(np.mod(x / r, 1.0), 6) % 1.0
        share = np.unique(ending, return_counts=True)[1].max() / x.size
        if share > max(0.1, 3 * step / r):
            return r
    return step


def _measure(
    x: np.ndarray, n: int, t: float, all_edges: np.ndarray, step: float, at: int,
    widest: float, rng: np.random.Generator, replicas: int,
) -> ExcessMass:
    """The clearest pile at the threshold with bins of one width."""
    width = float(all_edges[1] - all_edges[0])
    dust = 1e-6 * width  # so that 0.1 + 0.2 counts as 0.3
    all_counts = np.histogram(x, all_edges - dust)[0].astype(float)
    all_z = 2.0 * np.sqrt(all_counts + 3.0 / 8.0)  # chance moves this by about one everywhere
    left, right = min(at, REACH), min(all_z.size - at, REACH)
    windows = [_window(left, right, k) for k in HALF_WIDTHS  # hide a third of a side at most
               if max(k + BESIDE, 3 * k) <= min(left, right) and 2 * k * width <= widest]
    if not windows:
        return _nothing(t, n, "too few rows for bins as narrow as the pile" if 2 * width > widest
                        else "the threshold is too close to the edge of the data")
    here = slice(at - left, at + right)
    z = all_z[here]
    w = max(windows, key=lambda v: v.search(z[None])[0][0])
    (stat,), (side,), (curve,) = w.search(z[None])
    X = w.curves[curve][0]
    bridge = np.linalg.pinv(X[w.out])
    height = X @ (bridge @ z[w.out])
    df = int(w.out.sum()) - X.shape[1]
    rest = (z - height)[w.out] * np.sqrt(w.out.sum() / df)
    scatter = float(np.sqrt(np.mean(rest**2)))
    if scatter < 1e-9:
        return _nothing(t, n, "the other bins do not vary, so chance cannot be judged")

    def clearest(series: np.ndarray) -> np.ndarray:
        return np.max([v.search(series)[0] for v in windows], axis=0)

    count, edges = all_counts[here], all_edges[at - left : at + right + 1]
    expected = np.maximum(height**2 / 4 - 3 / 8 + scatter**2 / 4, 0.0)
    inside = w.sides[side]
    rows, usual = float(inside @ count), float(inside @ expected)
    excess = rows - usual

    null = np.maximum(clearest(w.smooth(z) + rng.choice(rest, (replicas, z.size))), 0.0)
    p = tail_p_value(null**2, stat**2, z.size / df) if min(stat, excess) > 0 else 1.0
    lo, hi = (float(edges[i]) for i in (left - w.k * (side != 2), left + w.k * (side != 1)))
    pile = _pile(x + dust, edges, expected, step, lo, hi, excess)
    if p <= 0.05 and abs(pile["pile"] - t) > width + dust:
        # it belongs to that value: look again without it
        there = np.abs(x - pile["pile"]) < 2 * dust
        fair = expected[np.searchsorted(edges, pile["pile"], "right") - 1] * step / width
        e = _measure(np.r_[x[~there], x[there][: round(fair)]], n, t, all_edges, step, at, widest,
                     rng, replicas)
        aside = {float(x[there][0]): int(there.sum()), **e.aside}
        return e if e.reason else replace(e, aside=aside, observed=count)
    elsewhere = NAN
    away = [j for j in range(left, all_z.size - right + 1) if abs(j - at) >= 2 * w.k]
    if p <= 0.05 and len(away) >= 10:
        z[~w.out] = height[~w.out]  # the pile itself must not disturb the other places
        series = np.array([all_z[j - left : j + right] for j in away])
        elsewhere = float(np.mean(clearest(series) >= stat))

    drawn = (inside * height / 2) @ X @ bridge
    se = scatter * float(np.sqrt(inside @ count + drawn @ drawn))
    reach = float(stats.t.ppf(0.975, df)) * se
    per_unit = float(expected[left - 1 : left + 1].mean() / width)
    response = excess / per_unit if per_unit > 0 else NAN
    return ExcessMass(
        threshold=t, rows=rows, usual=usual, excess=excess, se=se,
        ci=(excess - reach, excess + reach),
        p_value=max(p, np.nan_to_num(pile["round_p"])), share=excess / n, response=response,
        side=SIDES[side], place=(lo, hi - step),
        window=(float(edges[left - w.k]), float(edges[left + w.k])), edges=edges, observed=count,
        expected=expected, n=n, elsewhere=elsewhere, **pile)


class _Window:
    """The ``k`` bins on either side of the threshold, and the curves that can bridge them."""

    def __init__(self, left: int, right: int, k: int):
        m = left + right
        self.k = k
        self.out = np.ones(m, dtype=bool)
        self.out[left - k : left + k] = False
        self.sides = np.zeros((3, m))
        self.sides[:2, left - k : left] = self.sides[[[0], [2]], left : left + k] = 1.0
        u, above = (np.arange(m) + 0.5) / m, np.arange(m) >= left
        self.curves = []  # design, its orthonormal columns outside the window, the contrasts
        self.steps = []  # may the level step at the threshold?
        self.whole = []  # for the plainer curves: orthonormal columns over all bins
        for size, B in smooth_bases(u, np.ones(m), max(2, m // 5)):
            if size < 2:  # distributions are humped: a line would take the hump for a pile
                continue
            for step in (False, True):
                X = np.column_stack([np.ones(m), B] + [above] * step)
                rows = X[self.out]
                if rows.shape[0] >= X.shape[1] + 5 and np.linalg.matrix_rank(rows) == X.shape[1]:
                    contrast = self.sides.copy()
                    contrast[:, self.out] -= self.sides @ X @ np.linalg.pinv(rows)
                    self.curves.append((X, np.linalg.qr(rows)[0], contrast))
                    self.steps.append(step)
                    if size <= HUMP:
                        self.whole.append(np.linalg.qr(X)[0])

    def search(self, z: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """For every series (row): its clearest pile as excess over standard error, the side
        that pile is on, and the curve that describes the other bins best (by BIC). The excess
        is the smaller of two, over the best curve with a step and the best one without."""
        y = z[:, self.out]
        bic, scores = [], []
        for _, q, contrast in self.curves:
            size, p = q.shape
            rest = np.maximum((y**2).sum(1) - ((y @ q) ** 2).sum(1), 1e-12)
            bic.append(size * np.log(rest / size) + p * np.log(size))
            spread = np.sqrt(rest / (size - p))[:, None] * np.linalg.norm(contrast, axis=1)
            scores.append(z @ contrast.T / spread)
        bic, scores, steps = np.array(bic), np.array(scores), np.array(self.steps)[:, None]
        best = [np.argmin(np.where(steps == s, bic, np.inf), axis=0) for s in (False, True)]
        s = np.min([scores[b, np.arange(len(z))] for b in best], axis=0)
        return s.max(1), s.argmax(1), np.argmin(bic, axis=0)

    def smooth(self, z: np.ndarray) -> np.ndarray:
        """The best curve (by BIC) if there is no pile: the bins of the window count as well."""
        fits = [q @ (q.T @ z) for q in self.whole]
        rest = [max(float(((z - f) ** 2).sum()), 1e-12) for f in fits]
        return fits[int(np.argmin([z.size * np.log(r / z.size) + q.shape[1] * np.log(z.size)
                                   for r, q in zip(rest, self.whole)]))]


_window = lru_cache(maxsize=128)(_Window)  # the same few layouts serve every column


def _pile(x, edges, expected, step, lo: float, hi: float, excess: float) -> dict:
    """Do the extra rows share one value, and do other values that look like it hold as many?

    What counts is how many rows are at a value for each row around it. The other values come
    from all of the data: close to the threshold there may be none that people round to as often.
    """
    values, count = np.unique(x[(x >= lo) & (x < hi)], return_counts=True)
    out = dict(pile=NAN, round_step=NAN, round_p=NAN, others={})
    if excess <= 0 or values.size == 0:
        return out
    width = float(np.diff(edges).mean())

    def curve(v):
        return expected[np.clip(np.searchsorted(edges, v, "right") - 1, 0, expected.size - 1)]

    top = int(count.argmax())
    pile, rows = float(values[top] - 1e-6 * width), float(count[top])
    if rows - curve(pile) * step / width < excess / 2:
        return out
    bulk = np.quantile(x, [0.01, 0.99])
    r, others = _as_round(pile, *bulk, max(2 * step, width), lo, hi)
    if others.size == 0 and step:
        r, others = _ending_alike(pile, *bulk, step, lo, hi)
    if others.size == 0:
        return out | dict(pile=pile)
    x, v, dust = np.sort(x), np.r_[pile, others], 2e-6 * width

    def within(reach: float) -> np.ndarray:
        return (np.searchsorted(x, v + reach, "right") - np.searchsorted(x, v - reach)).astype(
            float
        )

    held = within(dust)
    around = within(r / 2 + dust) - held
    usual = held[1:].sum() / max(around[1:].sum(), 1e-9)
    more = 2 * np.sqrt(held + 3 / 8) - 2 * np.sqrt(usual * around + 3 / 8)
    spread = max(1.0, float(np.std(more[1:], ddof=1))) * np.sqrt(1 + 1 / others.size)
    p = float(stats.t.sf(more[0] / spread, others.size - 1))
    return dict(pile=pile, round_step=r, round_p=p, others=dict(
        zip(others.tolist(), (held[1:] / np.maximum(around[1:], 1.0)).tolist())))


def _as_round(v: float, lo: float, hi: float, least: float, a: float, b: float):
    """The coarsest round step (1, 2, 2.5 or 5 times a power of ten) that ``v`` is a multiple
    of, with at least five more multiples in the data outside [a, b); and those multiples."""
    for power in range(int(np.floor(np.log10(hi - lo))), int(np.floor(np.log10(least))) - 1, -1):
        for lead in (5.0, 2.5, 2.0, 1.0):
            r = lead * 10.0**power
            if r < least or abs(v / r - round(v / r)) > 1e-6:
                continue
            other = r * np.arange(np.ceil(lo / r), np.floor(hi / r) + 1)
            other = other[(other < a) | (other >= b)]
            if other.size >= 5:
                return r, other
    return NAN, np.empty(0)


def _ending_alike(v: float, lo: float, hi: float, step: float, a: float, b: float):
    """For a value that is not round, such as 49.99: the values at multiples of the largest power
    of ten from it, with at least five of them in the data outside [a, b); and that power."""
    for power in range(int(np.floor(np.log10(hi - lo))), int(np.ceil(np.log10(2 * step))) - 1, -1):
        r = 10.0**power
        other = v + r * np.arange(np.ceil((lo - v) / r), np.floor((hi - v) / r) + 1)
        other = other[(other < a) | (other >= b)]
        if other.size >= 5:
            return r, other
    return NAN, np.empty(0)
