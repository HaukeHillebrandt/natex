"""Is there a sharp break in y along x, and where? Jump or kink, location unknown.

The question behind every design in the sweep is the same: does a variable
change *abruptly* along another one, or just smoothly? Two things make a naive
answer wrong, and this module pays for both:

1. **The search.** The best of a hundred cutoffs always looks impressive.
2. **Curvature.** A curved but smooth relation looks like a break to any model
   that is too stiff (the LoRD3 scan with a straight background flags smooth curves).

Statistic. For every smooth background (flat, straight, steep at one edge like a
logarithm, or cubic splines with up to 12 degrees of freedom; for data ordered in
time also AR(1) errors with several autocorrelations) fit y with and without one
break at every admissible position. The statistic is the information gain

    G = min_{smooth} BIC(smooth)  -  min_{smooth, c} BIC(smooth + break at c),

i.e. how much better the best curve WITH a break explains the data than the
best curve of ANY flexibility without one.

The noise. The rows inside a position say how uncertain its average is. With a dozen
positions (school years, ages, an integer score) this is most of what is known about the
noise: twelve averages can fall on a line with a small step by luck. So the scatter inside
the positions enters the residual sum of squares, as if it came from ``INSIDE`` more
positions, unless the averages scatter more than it can explain (rows that share a shock
are not independent); then, and for data ordered in time, only the averages count.

Null distribution. Bootstrap: replicas are drawn from a smooth curve plus noise and the
ENTIRE search — smoothness, autocorrelation, position — is redone
on every replica, so the p-value covers all of it. The noise has the variance of the
rows inside each position; it is binomial for shares, Poisson for counts, and made of
sign-flipped residuals where only the averages count (heteroskedasticity-robust; with an
AR recursion for serial data). The curve is one step more
flexible than BIC chooses for the model that allows a break (choosing it
without the break would let a real jump inflate the background and hide
itself). For a jump the curve is that model with its jump taken out; for a kink,
which a smooth bend imitates far more easily, it is the smooth curve refitted
to the data. A looser choice (AICc) makes things worse, not safer: a wiggly curve
fitted together with a jump makes up for it nearby, and taking the jump out
leaves a steep dent in the "smooth" null data.

``p_sharp`` repeats the test with the background chosen WITHOUT the break, and with
S-shaped changes from one level to another among the smooth curves, as long as they
take 15% of the rows or more (from 10% to 90% of the way). That is the hardest null,
"a steep but smooth transition": shares that climb quickly along another variable
pass for jumps otherwise, because splines describe them poorly. It is a second look
and not used for discovery: a few hundred rows can rarely tell the two apart.

p-values below the replica grid come from an exponential tail fitted to the
largest replicas (rate at least that of a likelihood-ratio tail), which is
what lets a false-discovery-rate correction over thousands of tests work.

Failed computations are NaN with a ``reason``, never 0.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field, replace

import numpy as np

DF_GRID = (0, 1, 2, 3, 4, 5, 6, 8, 10, 12)
RHO_GRID = (0.0, 0.3, 0.6, 0.8, 0.95)
EDGE = 0.02  # how close to an edge the steep shapes bend, as a share of the range
CATCH_UP = (4.0, 10.0)  # a gap that closes by the same share every year loses this many e-folds
RHO_MARGIN = 30.0  # below this many positions the autocorrelation is rounded up, see below
FEWEST = 10  # positions: with fewer, a jump and a slope look the same
LAST = 3  # periods at an end of a series in which no jump can be told
AT_AN_END = "it changes in the last three periods, or the first: too close to the end to say how"
MAX_BINS = 120
# of a series with one row per period, as each period is a position then: two bad months in thirty
# years that share a position are one odd value, and nobody can tell that from chance
FINE = 360
# S-shaped changes that count as smooth in the second look: the scale of a logistic curve in
# shares of the rows (going from 10% to 90% takes 4.4 times as many)
S_WIDTHS = (0.035, 0.05, 0.07, 0.11)
SHARP = 0.02  # p_sharp up to here: abrupt. Of S-curves that take 22% of the rows 1 to 4% pass
INSIDE = MAX_BINS  # most weight of the scatter inside the positions, in positions
# a size of a break is ruled out when it leaves more of a break than this share of smooth curves
# with noise. With 0.05 the sizes that are left miss the truth in 9% of cases, because no menu
# describes every curve, and with 0.01 in 4%
RULED_OUT = 0.01
LR_CRIT_95 = 7.35  # Hansen (2000), 95% critical value of the threshold LR statistic
EVERYWHERE = (-np.inf, np.inf)  # the stretch of a series that breaks nowhere else
SECOND = 2  # parameters that a second break counts for: its size and its place
LEAST_NOISE = 0.5  # of what chance does to numbers at least. Below that a calendar made them
TURNS = 3  # how often one of two breaks is placed anew while the other one stays
# where two breaks are allowed, one and two are held against their own kind each. Both had their
# chance, so their p-values are divided by the parts of the allowed false alarms that they get
TRIED = {1: (1.0,), 2: (1.25, 5.0)}
TWO_GAIN = 3.0  # what two breaks have to gain over every smooth curve to be worth a test


@dataclass(frozen=True)
class BreakTest:
    """Best break of one kind in one series, with its search-adjusted p-value."""

    kind: str  # "jump" | "kink" | "spell"
    cutoff: float  # first x value on the right-hand side, or of the spell
    cutoff_ci: tuple[float, float]
    gap: tuple[float, float]  # (last x before, first x after)
    gain: float  # BIC gain over the best smooth curve
    p_value: float  # adjusted for the search over position and smoothness
    p_sharp: float  # same, against the most flexible smooth background
    df_smooth: int  # background flexibility of the best break model
    rho: float  # residual autocorrelation of the best break model
    n: int
    n_left: int  # of a spell: before and after it
    n_right: int  # of a spell: during it
    reason: str | None = None
    # the two breaks that describe the data better than this one alone. Their p-values say whether
    # the other one is not enough, and the rows on their sides are those up to the other one
    pair: tuple[BreakTest, BreakTest] | None = None
    end: float = float("inf")  # first x value after a spell; a jump and a bend last
    # the lasting change next to a spell that describes the data best together with it, and the
    # gain of the best spell without one
    beside: float = float("inf")
    lone: float = float("-inf")

    def each(self, change: Callable[[BreakTest], BreakTest]) -> BreakTest:
        """The same change made to this break and to those of its pair."""
        return replace(change(self), pair=None if self.pair is None else tuple(
            change(t) for t in self.pair))

    def each_by_itself(self, place: Callable[[BreakTest, tuple[float, float]], BreakTest]
                       ) -> BreakTest:
        """This break placed anew with all rows, and those of its pair with the rows up to where
        the other one may begin, which would pass for noise otherwise. ``place`` gets a break and
        the stretch that belongs to it."""
        if self.pair is None:
            return place(self, EVERYWHERE)
        a, b = self.pair
        middle = (a.cutoff + b.cutoff) / 2  # where nobody can tell them apart
        return replace(place(self, EVERYWHERE), pair=(
            place(a, (-np.inf, max(b.cutoff_ci[0], middle))),
            place(b, (min(a.cutoff_ci[1], middle), np.inf))))


@dataclass(frozen=True)
class BreakSize:
    """How large a break is, against the smooth curve that describes the data best."""

    estimate: float
    ci: tuple[float, float]  # every size that leaves a smooth curve once it is taken out
    level: float  # of that curve just before the break
    slope: float


@dataclass(frozen=True)
class Bins:
    """Equal-count bins of x that never split tied values."""

    index: np.ndarray  # bin of every row
    center: np.ndarray  # mean x per bin
    start: np.ndarray  # smallest x per bin
    end: np.ndarray  # largest x per bin
    count: np.ndarray

    def mean(self, y: np.ndarray) -> np.ndarray:
        return np.bincount(self.index, y, self.count.size) / self.count


def bin_series(x: np.ndarray, max_bins: int = MAX_BINS,
               split: float | tuple[float, ...] | None = None, periods: bool = False) -> Bins:
    """Sort x into at most ``max_bins`` equal-count bins, keeping ties together.

    With ``split`` no bin contains values from both sides of that point, or of any of these points.
    Where x are the ``periods`` of a panel each bin holds as many of them as the next one.
    """
    x = np.asarray(x, dtype=float)
    order = np.argsort(x, kind="stable")
    xs = x[order]
    first = np.r_[True, xs[1:] != xs[:-1]]
    uid = np.cumsum(first) - 1
    if uid[-1] + 1 > max_bins:
        start_rank = np.flatnonzero(first)
        if periods:
            n = start_rank.size
            coarse = np.arange(n) * (n // -(-n // max_bins)) // n
        else:
            coarse = (start_rank * max_bins) // xs.size
        if split is not None:
            for point in np.atleast_1d(split):  # the bin at the split is cut in two
                coarse = coarse + (xs[start_rank] >= point)
        b = np.unique(coarse, return_inverse=True)[1][uid]
    else:
        b = uid
    m = int(b[-1]) + 1
    count = np.bincount(b, minlength=m).astype(float)
    edge = np.r_[True, b[1:] != b[:-1]]
    index = np.empty(xs.size, dtype=np.int64)
    index[order] = b
    return Bins(
        index=index, center=np.bincount(b, xs, m) / count, start=xs[edge],
        end=xs[np.r_[edge[1:], True]], count=count,
    )


def spline_basis(u: np.ndarray, w: np.ndarray, df: int) -> np.ndarray:
    """``df`` smooth columns on [0, 1] without intercept: a polynomial up to the
    cubic, then a cubic spline with knots at weighted quantiles.

    The ends are free. Natural splines, straight beyond the outer knots, cannot
    follow exponential growth to the edge of the data and turn it into a kink.
    """
    powers = np.c_[u, u**2, u**3][:, : max(df, 0)]
    if df <= 3:
        return powers
    mass = (np.cumsum(w) - 0.5 * w) / w.sum()
    knots = np.unique(np.interp(np.linspace(0, 1, df - 1)[1:-1], mass, u))
    return np.c_[powers, np.clip(u[:, None] - knots[None, :], 0, None) ** 3]


def smooth_bases(u: np.ndarray, w: np.ndarray, most: int) -> list[tuple[int, np.ndarray]]:
    """The menu of smooth backgrounds on [0, 1]: (degrees of freedom, columns).

    Curves that rise steeply from an edge (logarithms, roots, saturation) would
    need a high-order spline, so they get two shapes of their own.
    """
    menu = [(df, spline_basis(u, w, df)) for df in DF_GRID if df <= most]
    return menu + [(2, np.c_[u, np.log(v + EDGE)]) for v in (u, 1.0 - u)]


def tail_p_value(null: np.ndarray, stat: float, stretch: float = 1.0) -> float:
    """Bootstrap p-value, extrapolated below the replica grid with an exponential tail.

    The supremum of a one-parameter likelihood-ratio process has the tail
    exp(-s/2) (Davies 1987); ``stretch`` = m / (m - k) is its small-sample
    correction. The largest replicas can make the tail heavier, never lighter.
    """
    b = null.size
    exceed = int((null >= stat).sum())
    if exceed > min(10, b // 4):
        return (1 + exceed) / (b + 1)
    m = int(np.clip(b // 10, 20, 60))
    top = np.sort(null)[-m:]
    u = float(top[0])
    scale = max(2.0 * stretch, float((top - u).mean()))
    p = m / b * np.exp(-max(stat - u, 0.0) / scale)
    return float(min(p, 11 / (b + 1)))


def _lag(x: np.ndarray, rho: float) -> np.ndarray:
    """Prais-Winsten transform: turns AR(1) errors into white noise."""
    if rho == 0.0:
        return x
    out = x.copy()
    out[1:] -= rho * x[:-1]
    out[0] *= np.sqrt(1.0 - rho**2)
    return out


def autocorrelation(e: np.ndarray, k: int) -> float:
    """Lag-one autocorrelation of residuals from ``k`` fitted terms, corrected for bias.

    Fitting a mean, a trend and a break pulls the raw estimate down by about
    (k + (k + 2) rho) / m. An underestimate makes breaks look too good while an
    overestimate only costs power, so short series get up to one standard
    error on top, fading out as the series gets longer.
    """
    m = e.size
    total = float(e @ e)
    if total <= 0:
        return 0.0
    room = max(m - k - 2.0, 0.25 * m)
    rho = (float(e[1:] @ e[:-1]) / total * m + k) / room
    rho = float(np.clip(rho, 0.0, 0.97))
    margin = min(1.0, RHO_MARGIN / m) ** 2
    return float(min(rho + margin * np.sqrt((1.0 - rho**2) / room), 0.97))


def s_curves(w: np.ndarray) -> np.ndarray:
    """Logistic curves in the share of rows passed, one per row: every width and centre."""
    mass = (np.cumsum(w) - 0.5 * w) / w.sum()
    centers = np.linspace(0.03, 0.97, min(48, w.size))
    z = np.concatenate([(mass[None, :] - centers[:, None]) / s for s in S_WIDTHS])
    return 1.0 / (1.0 + np.exp(-np.clip(z, -40, 40)))


def _residualised(z: np.ndarray, q: np.ndarray, tolerance: float) -> np.ndarray:
    """Rows of ``z`` with the columns of ``q`` projected out, at unit norm (0 if nothing is
    left)."""
    res = z - (z @ q) @ q.T
    norm = np.sqrt((res**2).sum(axis=1))
    good = norm > tolerance * np.sqrt((z**2).sum(axis=1))
    return np.where(good[:, None], res / np.where(good, norm, 1.0)[:, None], 0.0)


@dataclass(frozen=True)
class _Inside:
    """What is known about the noise from within the positions, on the scale of the scan."""

    kind: str  # "rows" | "shares" | "counts" | "known"
    sums: np.ndarray  # squared deviations from the average per position; variances if known
    variance: float  # noise variance of a position with average weight
    df: float  # degrees of freedom behind it
    center: float  # raw value = center + spread * scaled value / root_w
    spread: float
    excess: float = 1.0  # scatter of the averages beyond that noise (variance ratio, >= 1)

    @property
    def weight(self) -> float:
        """How many more positions this knowledge is worth."""
        return float(min(self.df, INSIDE))


@dataclass
class _Model:
    """One smooth background; either with a possible break or with one S-curve added."""

    df: int
    rho: float
    design: np.ndarray  # sqrt(w)-scaled smooth design, before the lag transform
    q: np.ndarray  # orthonormal basis of the lagged design
    breaks: dict[str, np.ndarray]  # kind -> unit-norm residualised break regressors (C x M)
    curves: np.ndarray | None = None  # sqrt(w)-scaled S-curves to choose from (S x M)
    bends: np.ndarray | None = None  # the same, lagged and residualised like ``breaks``
    alike: dict[str, np.ndarray] = field(default_factory=dict)  # products of the rows of ``breaks``


class BreakScanner:
    """Precomputed search over one running variable; reusable for many outcomes."""

    def __init__(
        self,
        center: np.ndarray,
        start: np.ndarray,
        count: np.ndarray,
        *,
        end: np.ndarray | None = None,
        weights: np.ndarray | None = None,
        serial: bool = False,
        kinds: tuple[str, ...] = ("jump", "kink"),
        min_side: int | None = None,
        min_bins: int = 4,
        fewest: int = FEWEST,
        max_df: int = 12,
        per_df: int = 6,
        cluster: tuple[np.ndarray, np.ndarray] | None = None,
        index: np.ndarray | None = None,
        counted: bool = False,
        at: float | None = None,
        most: int = 1,
        known: tuple[bool, bool] = (False, False),
    ) -> None:
        """``per_df`` positions are needed for every degree of freedom of the background.

        ``max_df`` caps the background flexibility used for discovery; ``p_sharp``
        always uses the full range (a difference-in-differences assumes a nearly
        parallel gap, so it caps at 2, but should say whether a smooth path would do). Who lags
        behind catches up, quickly at first, so such a gap may also close by itself.

        ``cluster`` = (bin of every row, unit of every row) for tables that
        observe the same units repeatedly: replicas then flip whole units, so
        lasting differences between units are not mistaken for breaks. ``scan``
        needs the raw rows for that (``rows=``).

        ``index`` is the bin of every row, for independent rows: ``scan`` then learns from
        the raw rows how uncertain every average is. ``counted`` says that the values are
        2 sqrt(count + 3/8), whose noise is known. In a ``serial`` one good and bad months add to
        it, so there it is only the least that can be.

        ``at`` freezes the cutoff (chosen without looking at this outcome): the
        same test without a search over positions.

        ``most`` = 2 allows for two breaks of one kind. A crisis has a beginning and an end, and
        next to the one no curve with a break at the other alone describes the data well: two
        breaks hide each other from a search that can only imagine one.

        ``known``: do the data begin, and end, at a break that is known?"""
        self.center = np.asarray(center, dtype=float)
        self.start = np.asarray(start, dtype=float)
        self.end = self.center if end is None else np.asarray(end, dtype=float)
        self.count = np.asarray(count, dtype=float)
        self.kinds = kinds
        self.serial = serial
        self.cluster = cluster
        self.index = index if cluster is None and not serial else None
        self.counted = counted
        self._quiet = 0.0  # variance that chance adds to the noise of a series without any
        self._inside: _Inside | None = None
        m = self.m = self.center.size
        n = self.n = float(self.count.sum())
        w = self.count if weights is None else np.asarray(weights, dtype=float)
        self.root_w = np.sqrt(w / w.mean())
        self.models: list[_Model] = []
        self.regressors: dict[str, np.ndarray] = {}  # kind -> one row per admissible position
        self.position = np.zeros(0, dtype=int)
        self.most = most if at is None else 1
        self.known = at is not None
        self.reason: str | None = None
        self._rows: np.ndarray | None = None
        if m < fewest:
            self.reason = f"only {m} distinct positions (need {fewest})"
            return
        if self.center[0] == self.center[-1]:
            self.reason = f"all {m} positions are at the same place"
            return
        before, after = ((min_side, min_side) if min_side is not None else
                         rows_beside(self.count, serial, known if at is None else (False, False)))
        left = np.cumsum(self.count)[:-1]
        j = np.arange(1, m)
        ok = (left >= before) & (n - left >= after) & (j >= min_bins) & (m - j >= min_bins)
        if at is not None:
            ok &= j == np.searchsorted(self.start, at)
        self.position = j[ok]
        if self.position.size == 0:
            self.reason = (f"no cutoff leaves {max(before, after)} rows and {min_bins} positions "
                           "on both sides")
            return
        gap = np.abs(np.subtract.outer(self.position, self.position)) < min_bins
        apart = rows_beside(self.count, serial, (True, True))[0] if min_side is None else min_side
        self._close = gap | (np.abs(np.subtract.outer(left[ok], left[ok])) < apart)
        if self._close.all():
            self.most = 1  # no room for two
        lo, hi = self.center[0], self.center[-1]
        u = (self.center - lo) / (hi - lo)
        at = (self.start[self.position] - lo) / (hi - lo)
        if "jump" in kinds:
            self.regressors["jump"] = (np.arange(m) >= self.position[:, None]).astype(float)
        if "kink" in kinds:
            self.regressors["kink"] = np.clip(u[None, :] - at[:, None], 0, None)
        rw = self.root_w[:, None]
        most = max(2, m // per_df)
        menu = smooth_bases(u, w, most)
        if max_df <= 2:
            menu += [(1, np.exp(-k * u)[:, None]) for k in CATCH_UP]
        curves = s_curves(w) * self.root_w
        for rho in RHO_GRID if serial else (0.0,):
            for df, basis in menu:
                design = np.c_[np.ones(m), basis] * rw
                q, r = np.linalg.qr(_lag(design, rho))
                diag = np.abs(np.diag(r))
                keep = diag > 1e-9 * diag.max()
                q = q[:, keep]
                breaks = {kind: _residualised(_lag(z.T * rw, rho).T, q, 1e-6)
                          for kind, z in self.regressors.items()}
                self.models.append(_Model(df, rho, design[:, keep], q, breaks))
            for df in range(min(3, most - 1) + 1):
                design = np.c_[np.ones(m), spline_basis(u, w, df)] * rw
                q = np.linalg.qr(_lag(design, rho))[0]
                bends = _residualised(_lag(curves.T, rho).T, q, 1e-3)
                self.models.append(_Model(df, rho, design, q, {}, curves, bends))
        self._easy = np.array([mod.df <= max_df and mod.curves is None for mod in self.models])
        self._rho = np.array([mod.rho for mod in self.models])
        self._k = np.array([mod.q.shape[1] + (mod.rho > 0) + (mod.curves is not None)
                            for mod in self.models], dtype=float)

    # -- likelihoods ---------------------------------------------------------------
    @property
    def _size(self) -> float:
        """Positions behind a likelihood, those that the scatter inside them is worth included."""
        return self.m + (0.0 if self._inside is None else self._inside.weight)

    def _ssr(self, y: np.ndarray, kinds: tuple[str, ...] | None = None,
             more: float | np.ndarray = 0.0, use: np.ndarray | None = None,
             most: int | None = None):
        """Residual sums of squares of every model without a break and with its best ones: for
        every kind a list, first with one break, then with two. Also where they are.

        ``more`` is what the scatter inside the positions adds, a number per column of y.
        Models that are not in ``use`` are left out: infinity. ``most`` breaks are tried."""
        kinds, most = self.kinds if kinds is None else kinds, most or self.most
        b = y.shape[1]
        shape = (len(self.models), b)
        smooth = np.full(shape, np.inf)
        broken = {k: [np.full(shape, np.inf) for _ in range(most)] for k in kinds}
        where = {k: [np.zeros((len(self.models), i + 1, b), dtype=int) for i in range(most)]
                 for k in kinds}
        lagged = {rho: _lag(y, rho) for rho in set(self._rho.tolist())}
        total = {rho: (v**2).sum(axis=0) for rho, v in lagged.items()}
        cols = np.arange(b)
        for i, mod in enumerate(self.models):
            if use is not None and not use[i]:
                continue
            v = lagged[mod.rho]
            smooth[i] = total[mod.rho] - ((mod.q.T @ v) ** 2).sum(axis=0)
            if mod.bends is not None:  # an S-curve is an alternative to a break, never both
                smooth[i] -= ((mod.bends @ v) ** 2).max(axis=0)
                continue
            for kind in kinds:
                a = mod.breaks[kind] @ v
                j = np.abs(a).argmax(axis=0)
                where[kind][0][i, 0] = j
                broken[kind][0][i] = smooth[i] - a[j, cols] ** 2
                if most > 1:
                    gain, where[kind][1][i] = self._two(mod, kind, a.T, j)
                    broken[kind][1][i] = smooth[i] - gain
        return smooth + more, {k: [v + more for v in some] for k, some in broken.items()}, where, (
            y**2).sum(axis=0) + more

    def _two(self, mod: _Model, kind: str, a: np.ndarray, j: np.ndarray) -> tuple[
            np.ndarray, np.ndarray]:
        """What the best two breaks explain, and where they are, for every row of ``a``: the
        products of a series with all break regressors. Starts from the best single one at ``j``
        and places each anew, given the other."""
        z, rows = mod.breaks[kind], np.arange(j.size)
        if kind not in mod.alike and j.size >= 0.3 * z.shape[0]:  # else only what is needed
            mod.alike[kind] = np.where(self._close, 1.0, z @ z.T)
        for _ in range(TURNS):
            other = j
            k = mod.alike[kind][other] if kind in mod.alike else (
                np.where(self._close[other], 1.0, z[other] @ z.T))
            best = a[rows, other]
            left = 1.0 - k * k
            rest = a - k * best[:, None]
            rest *= rest
            rest[left <= 1e-6] = 0.0
            rest /= np.maximum(left, 1e-6, out=left)
            j = rest.argmax(axis=1)
        return best**2 + rest[rows, j], np.sort(np.stack([other, j]), axis=0)

    def _ic(self, ssr: np.ndarray, total: np.ndarray, extra: int, criterion: str) -> np.ndarray:
        m = self._size
        k = self._k + extra
        if criterion == "bic":
            penalty = k * np.log(m)
        else:
            penalty = 2 * k + 2 * k * (k + 1) / np.maximum(m - k - 1, 1)
        floor = 1e-13 * total + 1e-300
        fit = m * np.log(np.maximum(ssr, floor) / m)
        return fit + (penalty - np.log(1 - self._rho**2))[:, None]

    def _with_breaks(self, ssr: list[np.ndarray], total: np.ndarray, criterion: str = "bic"
                     ) -> np.ndarray:
        """The criterion for one break and for two (axis 0), every model and every series."""
        return np.stack([self._ic(v, total, 1 + SECOND * i, criterion)
                         for i, v in enumerate(ssr)])

    def _design(self, y: np.ndarray, i: int) -> np.ndarray:
        """The columns of model ``i``, with the S-curve that suits ``y`` best if it has one."""
        mod = self.models[i]
        if mod.bends is None:
            return mod.design
        best = int(((mod.bends @ _lag(y, mod.rho)[:, 0]) ** 2).argmax())
        return np.c_[mod.design, mod.curves[best]]

    def _shapes(self, kind: str, places: np.ndarray) -> np.ndarray:
        """The breaks at some positions as columns."""
        return self.regressors[kind][np.asarray(places)].T

    def _replicas(
        self, y: np.ndarray, i: int, rng: np.random.Generator, b: int,
        broken: tuple[str, np.ndarray] | None = None,
        curve: tuple[int, np.ndarray | None] | None = None,
    ) -> tuple[np.ndarray, float | np.ndarray]:
        """Null data, and the scatter inside its positions: a smooth curve plus noise.

        The noise is that of the rows inside the positions if it is known; otherwise it is
        made of sign-flipped (AR-filtered or unit-wise) residuals.

        The curve is model ``i``. With ``broken`` = (kind, indices of the positions) the model is
        fitted together with these breaks, which are then taken out of the curve (leaving the
        average as it is) but not out of the residuals. ``curve`` takes the curve from another
        model, fitted without a break or with the one that is named and stays in.
        """
        mod = self.models[i]
        design = self._design(y, i)
        smooth = design.shape[1]
        if broken is not None:
            design = np.c_[design, self._shapes(*broken) * self.root_w[:, None]]
        lagged, v = _lag(design, mod.rho), _lag(y, mod.rho)
        q, r = np.linalg.qr(lagged)
        beta = np.linalg.lstsq(r, q.T @ v, rcond=None)[0]
        if curve is None:
            mean = design[:, :smooth] @ beta[:smooth]
            if broken is not None:  # halfway between the two sides: the noise of shares and
                w = self.root_w**2  # counts depends on their level
                share = w @ self._shapes(*broken) / w.sum()
                mean = mean + share @ beta[smooth:] * self.root_w[:, None]
        else:
            other, rho = self._design(y, curve[0]), self.models[curve[0]].rho
            if curve[1] is not None:
                other = np.c_[other, self._shapes(broken[0], curve[1]) * self.root_w[:, None]]
            mean = other @ np.linalg.lstsq(_lag(other, rho), _lag(y, rho), rcond=None)[0]
        inflate = 1.0 / np.sqrt(np.clip(1.0 - (q**2).sum(axis=1), 0.05, None))
        if self._rows is not None:
            at, unit = self.cluster
            fitted = (design @ beta)[:, 0] / self.root_w
            parts = np.zeros((self.m, int(unit.max()) + 1))
            np.add.at(parts, (at, unit), self._rows - fitted[at])
            parts *= (self.root_w * inflate / self.count)[:, None]
            signs = rng.integers(0, 2, size=(parts.shape[1], b)) * 2.0 - 1.0
            return mean + parts @ signs, 0.0
        if self._inside is not None:
            return self._noisy(mean[:, 0], ((v - lagged @ beta)[:, 0] * inflate) ** 2, rng, b)
        flips = rng.integers(0, 2, size=(self.m, b)) * 2.0 - 1.0
        if not self.serial:
            return mean + (v - lagged @ beta) * inflate[:, None] * flips, 0.0
        left = y - design @ beta
        rho = autocorrelation(left[:, 0], design.shape[1] + (0 if broken is None else len(
            broken[1])))
        shocks = _lag(left, rho) * inflate[:, None] * flips
        noise = np.empty_like(shocks)
        noise[0] = shocks[0] / np.sqrt(1.0 - rho**2)
        for t in range(1, self.m):
            noise[t] = rho * noise[t - 1] + shocks[t]
        if self._quiet:
            noise = noise + np.sqrt(self._quiet) * rng.normal(size=noise.shape)
        return mean + noise, 0.0

    def _noisy(self, mean: np.ndarray, left: np.ndarray, rng, b: int):
        """Averages around ``mean`` with the noise of independent rows, and the scatter
        inside. ``left`` are squared residuals of the observed averages: all there is to
        learn from where a position has a single row."""
        z, n = self._inside, self.count
        if z.kind == "known":
            noise = np.sqrt(z.sums * z.excess)[:, None] * rng.normal(size=(self.m, b))
            return mean[:, None] + noise, z.weight * z.variance * rng.chisquare(z.df, b) / z.df
        if z.kind == "rows":
            sd = np.sqrt((z.sums + left) / n)
            draws = (np.sqrt(1 - 1 / n)[:, None] * rng.normal(size=(self.m, b))
                     + np.sqrt(1 / n)[:, None] * (rng.integers(0, 2, (self.m, b)) * 2.0 - 1.0))
            noise = sd[:, None] * draws * np.sqrt(z.excess)
            return mean[:, None] + noise, z.weight * z.variance * rng.chisquare(z.df, b) / z.df
        raw = z.center + z.spread * mean / self.root_w
        if z.kind == "counts":
            rate = np.clip((np.maximum(raw, 0) / 2) ** 2 - 3 / 8, 0, None)
            drawn = 2 * np.sqrt(rng.poisson(rate[:, None], (self.m, b)) + 3 / 8)
            base, inside = 2 * np.sqrt(rate + 3 / 8), z.variance
        else:
            base = np.clip(raw, 0, 1)
            drawn = rng.binomial(n.astype(int)[:, None], base[:, None], (self.m, b)) / n[:, None]
            inside = (n[:, None] * drawn * (1 - drawn)).sum(axis=0) / z.df / n.mean() / z.spread**2
        drawn = base[:, None] + (drawn - base[:, None]) * np.sqrt(z.excess)
        scaled = (drawn - z.center) / z.spread * self.root_w[:, None]
        return scaled, z.weight * inside

    def _look_inside(self, y: np.ndarray, rows: np.ndarray | None, center: float, spread: float,
                     noise: tuple[np.ndarray, float] | None) -> _Inside | None:
        """The noise as the rows inside the positions show it, or None if it is unknown or
        the averages scatter more than that."""
        if noise is not None:
            sums = noise[0] * (self.root_w / spread) ** 2
            z = _Inside("known", sums, float(sums.mean()), noise[1], center, spread)
        elif self.counted and not self.serial:
            z = _Inside("counts", np.zeros(self.m), 1.0 / spread**2, np.inf, center, spread)
        elif self.index is None or rows is None or self.n - self.m < 30:
            return None
        else:
            raw = np.asarray(rows, dtype=float)
            mean = np.bincount(self.index, raw, self.m) / self.count
            sums = np.bincount(self.index, (raw - mean[self.index]) ** 2, self.m)
            unit = self.count.mean() * spread**2
            df = self.n - self.m
            z = _Inside("shares" if ((raw == 0) | (raw == 1)).all() else "rows", sums / unit,
                        float(sums.sum()) / df / unit, df, center, spread)
            if not z.variance > 1e-12:
                return None  # everybody at one value gives the same answer
        # a group may have shocks of its own that last for some periods: two breaks around one of
        # them would hide that the rows alone do not make this noise
        _, broken, _, total = self._ssr(y, most=1 if noise is not None else None)
        fits = {k: self._with_breaks(v, total)[:, self._easy, 0] for k, v in broken.items()}
        best = min(fits, key=lambda k: fits[k].min())
        breaks, i = np.unravel_index(int(fits[best].argmin()), fits[best].shape)
        i = int(np.flatnonzero(self._easy)[i])
        left = max(self.m - self._k[i] - 2 * (breaks + 1), 1.0)
        excess = float(broken[best][breaks][i, 0]) / left / z.variance
        if excess > 1 + 2 * np.sqrt(2 / left) or noise is not None and self._rho[i] > 0:
            return None
        return replace(z, excess=max(1.0, excess))

    def _gain(self, y: np.ndarray, kind: str, use: np.ndarray, more=0.0,
              most: int | None = None) -> np.ndarray:
        """What the best break, and the best two, gain over a smooth curve in every column."""
        smooth, broken, _, total = self._ssr(y, (kind,), more, use, most)
        best = self._with_breaks(broken[kind], total)[:, use].min(axis=1)
        return self._ic(smooth, total, 0, "bic")[use].min(axis=0) - best

    def _p(self, null: np.ndarray, gain: float, k: float, breaks: int = 1) -> float:
        """The p-value of what the best model with so many breaks gains over a smooth curve with
        ``k`` parameters."""
        stretch = self._size / max(self._size - k - 2 * breaks, 1.0)
        return TRIED[self.most][breaks - 1] * tail_p_value(null, gain, stretch)

    def first_gains(self, ybars: np.ndarray) -> dict[str, np.ndarray]:
        """The gain of the best jump and of the best kink for every column of averages, from
        these averages alone: a cheap first look at many outcomes. Infinite for a constant."""
        self._inside = None
        spread = np.ptp(ybars, axis=0)
        flat = ~(spread > 1e-12 * np.maximum(np.abs(ybars).max(axis=0), 1e-300))
        y = (ybars - ybars.mean(axis=0)) / np.where(flat, 1.0, spread) * self.root_w[:, None]
        return {k: np.where(flat, np.inf, self._gain(y, k, self._easy).max(axis=0))
                for k in self.kinds}

    def gains(self, rows: np.ndarray, kind: str) -> np.ndarray:
        """The gain that the last ``scan`` would report for every column of raw ``rows``: to
        compare a break with null data that the caller draws from a model of its own."""
        at = self.index if self.cluster is None else self.cluster[0]
        total = np.stack([np.bincount(at, y, self.m) for y in rows.T], axis=1)
        mean = total / self.count[:, None]
        z, more = self._inside, 0.0
        if z is not None:
            scatter = np.maximum((rows**2).sum(axis=0) - (total * mean).sum(axis=0), 0.0)
            more = z.weight * scatter / z.df / self.count.mean()
        y = (mean - mean.mean(axis=0)) * self.root_w[:, None]
        return self._gain(y, kind, self._easy, more).max(axis=0)

    def _not_enough(self, y: np.ndarray, kind: str, one, two, rng, b: int, more=0.0
                    ) -> list[float]:
        """For both breaks the p-value of "the other one is enough". ``one`` and ``two`` are the
        best model with one break and with two, each as (number of the model, indices of the
        positions). A small break next to a large one is the doubtful one of the two.

        The null data have the one break and a curve that is one step looser. Their noise is
        that of the model with two, since a break that is left out would pass for noise."""
        def fits(z, more):
            _, broken, _, total = self._ssr(z, (kind,), more, self._easy)
            return self._with_breaks(broken[kind], total)[:, self._easy].min(axis=1)

        (best,), (pair,) = fits(y, more)
        drawn = fits(*self._replicas(y, two[0], rng, b, broken=(kind, two[1]),
                                     curve=(self._looser(one[0]), one[1])))
        stretch = self._size / max(self._size - self._k[two[0]] - 4, 1.0)
        # the one at the better place of the two is hardly worse than the best one anywhere
        alone = [self._with_one_at(y, kind, j, more) for j in two[1][::-1]]
        return [tail_p_value(drawn[0] - drawn[1], float(v - min(alone) + best - pair), stretch)
                for v in alone]

    def _with_one_at(self, y: np.ndarray, kind: str, j: int, more: float) -> float:
        """The criterion of the best model whose only break is the one at index ``j``."""
        ssr = np.full((len(self.models), 1), np.inf)
        for i, mod in enumerate(self.models):
            if self._easy[i] and mod.bends is None:
                v = _lag(y, mod.rho)
                ssr[i] = (v**2).sum() - ((mod.q.T @ v) ** 2).sum() - (
                    mod.breaks[kind][j] @ v) ** 2 + more
        return float(self._with_breaks([ssr], (y**2).sum(axis=0) + more)[0].min())

    def _null_gain(self, y, kind: str, i: int, rng, b: int, use: np.ndarray, most: int = 1,
                   **null) -> np.ndarray:
        drawn, more = self._replicas(y, i, rng, b, **null)
        return self._gain(drawn, kind, use, more, most)

    def _looser(self, i: int) -> int:
        """The background for null data: model ``i`` with one step more flexibility."""
        mod = self.models[i]
        same = [j for j, o in enumerate(self.models) if o.rho == mod.rho and self._easy[j]]
        more = [j for j in same if self.models[j].df > mod.df]
        return min(more, key=lambda j: self.models[j].df, default=i)

    def _scaled(self, ybar: np.ndarray, rows: np.ndarray | None,
                noise: tuple[np.ndarray, float] | None = None):
        """The averages on the scale of the scan, the scatter inside the positions, and what
        turns that scale back into the raw one; None when nothing varies."""
        y = counts = np.asarray(ybar, dtype=float)
        center, spread = float(y.mean()), float(np.ptp(y))
        if not spread > 1e-12 * max(float(np.abs(y).max()), 1e-300):
            return None
        use_rows = self.cluster is not None and rows is not None
        self._rows = (np.asarray(rows, dtype=float) - center) / spread if use_rows else None
        self._inside = None
        y = ((y - center) / spread * self.root_w)[:, None]
        self._inside = self._look_inside(y, rows, center, spread, noise)
        self._quiet = self._calm(y, counts) / spread**2 if self.counted and self.serial else 0.0
        return y, self._more, center, spread

    @property
    def _more(self) -> float:
        """What the noise that is known from elsewhere adds to the squares of every model."""
        z = self._inside
        return self.m * self._quiet if z is None else z.weight * z.variance

    def _calm(self, y: np.ndarray, counts: np.ndarray) -> float:
        """How much less noise numbers of rows have than chance makes at least. Two rows on every
        day never vary, and next to nothing at all any trifle would be the clearest event. In the
        years before a product is sold chance does nothing either."""
        rows = np.maximum((counts / 2) ** 2 - 3 / 8, 0.0)
        chance = float(np.mean(1 - np.exp(-1.4 * rows)))  # the variance of 2 sqrt(count + 3/8)
        smooth, broken, _, total = self._ssr(y)
        fits = [(smooth, 0), *((v, 1 + SECOND * i) for some in broken.values()
                               for i, v in enumerate(some))]
        ic = np.concatenate([self._ic(v, total, extra, "bic")[:, 0] for v, extra in fits])
        noise = np.concatenate([v[:, 0] / np.maximum(self.m - self._k - extra, 1)
                                for v, extra in fits])
        return max(0.0, LEAST_NOISE * chance - float(noise[ic.argmin()]) * np.ptp(counts) ** 2)

    # -- the test --------------------------------------------------------------------
    def scan(
        self, ybar: np.ndarray, rng: np.random.Generator, *, replicas: int = 499,
        rows: np.ndarray | None = None, noise: tuple[np.ndarray, float] | None = None,
        kinds: Iterable[str] | None = None,
    ) -> dict[str, BreakTest]:
        """Best jump and best kink in the binned means ``ybar`` with adjusted p-values.

        ``noise`` is the variance of every value and the degrees of freedom behind it, where
        the caller knows it from independent rows (the gap between two groups). ``kinds`` asks
        for one of the two only."""
        kinds = self.kinds if kinds is None else tuple(kinds)
        if self.reason is not None:
            return {k: untestable(k, self.reason, int(self.n)) for k in kinds}
        scaled = self._scaled(ybar, rows, noise)
        if scaled is None:
            return {k: untestable(k, "constant outcome", int(self.n)) for k in kinds}
        y, more, _, _ = scaled
        smooth, broken, where, total = self._ssr(y, kinds, more)
        bic0, aic0 = (self._ic(smooth, total, 0, c)[:, 0] for c in ("bic", "aicc"))
        hidden = np.where(self._easy, 0.0, np.inf)  # models reserved for the sharpness check
        first = min(99, replicas)
        out: dict[str, BreakTest] = {}

        def best_of(fits: np.ndarray, breaks: int) -> tuple[int, np.ndarray]:
            """The best model with so many breaks, and where they are."""
            i = int(fits[breaks - 1].argmin())
            return i, where[kind][breaks - 1][i, :, 0]

        for kind in kinds:
            bic1, aic1 = (self._with_breaks(broken[kind], total, c)[:, :, 0]
                          for c in ("bic", "aicc"))
            still = bic0.min() - bic1.min(axis=1)  # against the most flexible curves too
            bic1 = bic1 + hidden
            gains = (bic0 + hidden).min() - bic1.min(axis=1)  # of one break and of two

            def attempt(k: int) -> tuple[float, float]:
                """The p-values of k breaks, against null data that have the noise around them."""
                best, at = best_of(bic1, k)
                null = dict(kind=kind, i=self._looser(best), use=self._easy, most=k,
                            broken=(kind, at) if kind == "jump" else None)
                gain, sup = gains[k - 1], self._null_gain(y, rng=rng, b=first, **null)[-1]
                # more replicas for promising breaks, so that the tail is anchored far out
                for enough, total_b in ((0.15, replicas), (0.02, 4 * replicas)):
                    p, b = (1 + int((sup >= gain).sum())) / (sup.size + 1), sup.size
                    if p > enough or total_b <= b:
                        break
                    sup = np.r_[sup, self._null_gain(y, rng=rng, b=total_b - b, **null)[-1]]
                p = min(1.0, self._p(sup, gain, self._k[best], k))
                if p > 0.05:
                    return p, p
                # the noise comes from the model with the break: around a smooth curve
                # that does not fit, the misfit itself would pass for noise
                i, there = best_of(aic1, k)
                hard = self._null_gain(y, kind, i, rng, max(199, first), np.ones_like(self._easy),
                                       k, curve=(int(aic0.argmin()), None), broken=(kind, there))
                return p, max(p, 1.0 if still[k - 1] <= 0 else min(
                    1.0, self._p(hard[-1], still[k - 1], self._k[best], k)))

            p, p_sharp = attempt(1) if gains[0] > 0 else (1.0, 1.0)
            pair = None
            # an S-curve has two bends, but it is one story
            if self.most == 2 and gains[1] > max(gains[0], 0) and still[1] > TWO_GAIN:
                p2, sharp2 = attempt(2)
                p, p_sharp = min(p, p2), min(p_sharp, sharp2)
                if p2 <= 0.05:
                    best, at = best_of(bic1, 2)
                    needed = self._not_enough(y, kind, best_of(bic1, 1), (best, at), rng,
                                              max(replicas, 199), more)
                    pair = tuple(self._result(kind, best, y, a, float(gains[1]), max(p2, q),
                                              sharp2, beside=b)
                                 for a, b, q in zip(at, at[::-1], needed))
            best, at = best_of(bic1, 1)
            out[kind] = replace(self._result(kind, best, y, at[0], float(gains[0]), p, p_sharp),
                                pair=pair)
            if p <= 0.05 and self.serial and self._near_an_end(y, more) < bic1[0].min():
                out[kind] = untestable(kind, AT_AN_END, int(self.n))
        return out

    def _near_an_end(self, y: np.ndarray, more: float) -> float:
        """How well a smooth curve describes a series with a jump so close to an end that nobody
        can tell it from noise. To the search it looks like a bend or a jump a little earlier.

        The search chooses among many places as well. A date that is known does not, so there the
        choice among these has its price."""
        places = np.r_[1: LAST + 1, self.m - LAST: self.m]
        steps = (np.arange(self.m) >= places[:, None]).T * self.root_w[:, None]
        ssr = np.full((len(self.models), 1), np.inf)
        for i in np.flatnonzero(self._easy):
            mod = self.models[i]
            v = _lag(y, mod.rho)
            jumps = _residualised(_lag(steps, mod.rho).T, mod.q, 1e-6) @ v
            ssr[i] = (v**2).sum() - ((mod.q.T @ v) ** 2).sum() - (jumps**2).max() + more
        price = 2 * np.log(places.size) if self.known else 0.0
        return float(self._ic(ssr, (y**2).sum(axis=0) + more, 1, "bic").min()) + price

    def size(
        self, ybar: np.ndarray, kind: str, rng: np.random.Generator, *,
        rows: np.ndarray | None = None, replicas: int = 499,
    ) -> BreakSize | None:
        """How large is the break at the frozen cutoff? None when that cannot be said.

        The interval turns the test around. A size is possible if what is left without it
        looks like a smooth curve plus noise: if the best curve with a break is not better
        than it is for smooth curves by chance. So it allows for every background that
        describes the data about as well as the best one.
        """
        scaled = None if self.reason is not None else self._scaled(ybar, rows)
        if scaled is None:
            return None
        y, more, center, spread = scaled
        shape = self.regressors[kind][0]
        _, broken, _, total = self._ssr(y, (kind,), more, self._easy)
        single = broken[kind][0][:, 0]
        fit = self._with_breaks(broken[kind], total)[0, :, 0]
        best = int(np.where(self._easy, fit, np.inf).argmin())
        mod = self.models[best]
        X = np.c_[mod.design, shape * self.root_w]
        beta = np.linalg.lstsq(_lag(X, mod.rho), _lag(y, mod.rho)[:, 0], rcond=None)[0]
        if self._rows is not None:
            self._rows = self._rows - beta[-1] * shape[self.cluster[0]]
        null = self._null_gain(y - beta[-1] * X[:, -1:], kind, self._looser(best), rng, replicas,
                               self._easy)[0]
        m = self._size
        most = fit[best] + max(float(np.quantile(null, 1 - RULED_OUT)), 0.0)
        price = self._ic(np.full((len(self.models), 1), m), np.zeros(1), 0, "bic")[:, 0]
        ends = []
        for i in np.flatnonzero(self._easy):
            o, room = self.models[i], m * np.exp((most - price[i]) / m) - single[i]
            along = o.breaks[kind][0]
            length = float(along @ _lag(X[:, -1], o.rho))  # what is left of the break beside it
            if room > 0 and length > 0:
                at = float(along @ _lag(y, o.rho)[:, 0])
                ends += [(at - np.sqrt(room)) / length, (at + np.sqrt(room)) / length]
        if not ends:
            return None
        curve = (mod.design @ beta[:-1]) / self.root_w
        width = float(self.center[-1] - self.center[0])
        scale = spread / (width if kind == "kink" else 1.0)
        c = self.start[self.position[0]]
        slope = float(np.interp(c, self.center, np.gradient(curve, self.center))) * width
        return BreakSize(
            float(beta[-1]) * scale, (float(min(ends)) * scale, float(max(ends)) * scale),
            center + spread * float(np.interp(c, self.center, curve)),
            round(slope, 9) * spread / width)  # a flat curve has slope 0, not 1e-15

    def locate(self, ybar: np.ndarray, kind: str) -> tuple[float, float]:
        """Position and sign of the best break, without a p-value (for sample splitting)."""
        y = np.asarray(ybar, dtype=float)
        if self.reason is not None or not np.ptp(y) > 0:
            return float("nan"), float("nan")
        self._inside = None
        y = ((y - y.mean()) / np.ptp(y) * self.root_w)[:, None]
        _, broken, where, total = self._ssr(y)
        bic = self._with_breaks(broken[kind], total)[0, :, 0]
        best = int(np.where(self._easy, bic, np.inf).argmin())
        mod, j = self.models[best], where[kind][0][best, 0, 0]
        sign = float(np.sign(mod.breaks[kind][j] @ _lag(y, mod.rho)[:, 0]))
        return float(self.start[self.position[j]]), sign

    def against_waves(self, ybar: np.ndarray, kind: str,
                      noise: tuple[np.ndarray, float] | None = None) -> tuple[float, float]:
        """How much better (in BIC) the best break beside a nearly straight course is than such a
        course alone, and than any smooth course that turns more often. NaN if nobody can say."""
        scaled = None if self.reason is not None else self._scaled(ybar, None, noise)
        if scaled is None:
            return float("nan"), float("nan")
        y, more, _, _ = scaled
        smooth, broken, _, total = self._ssr(y, (kind,), more)
        calm = self._ic(smooth, total, 0, "bic")[:, 0]
        best = self._with_breaks(broken[kind], total)[0, self._easy, 0].min()
        wavy = ~self._easy & np.array([mod.curves is None for mod in self.models])
        return float(calm[self._easy].min() - best), float(
            calm[wavy].min() - best) if wavy.any() else float("nan")

    def _result(self, kind, best, y, j, gain, p, p_sharp, beside=None) -> BreakTest:
        """The break at index ``j`` of the positions in words of ``x``; ``beside`` is that of
        another break of the same model, which stays where it is."""
        mod = self.models[best]
        v = _lag(y, mod.rho)[:, 0]
        res = v - mod.q @ (mod.q.T @ v)
        rows, used = mod.breaks[kind], mod.q.shape[1] + 1
        along, left = rows @ res, np.ones(rows.shape[0])
        if beside is not None:
            other, used = rows[beside], used + 1
            k = np.where(self._close[beside], 1.0, rows @ other)
            res = res - other * along[beside]
            along, left = along - k * along[beside], 1.0 - k**2
        profile = (res**2).sum() - np.where(left > 1e-6, along**2 / np.maximum(left, 1e-6), 0.0)
        s2 = max((float(profile[j]) + self._more) / max(self._size - used, 1), 1e-300)
        inside = np.flatnonzero((profile - profile[j]) / s2 <= LR_CRIT_95)
        at = self.position[j]
        # the rows on both sides, but none from beyond the other break
        first, last = (0, self.m) if beside is None else (
            (self.position[beside], self.m) if beside < j else (0, self.position[beside]))
        left, right = int(self.count[first:at].sum()), int(self.count[at:last].sum())
        return BreakTest(
            kind=kind, cutoff=float(self.start[at]),
            # the threshold sits anywhere after the last left-hand x of the earliest position
            cutoff_ci=(
                float(self.end[self.position[inside[0]] - 1]),
                float(self.start[self.position[inside[-1]]]),
            ),
            gap=(float(self.end[at - 1]), float(self.start[at])),
            gain=gain, p_value=float(p), p_sharp=float(p_sharp), df_smooth=mod.df, rho=mod.rho,
            n=left + right, n_left=left, n_right=right,
        )


def carried_on(left: np.ndarray, fitted: int) -> float:
    """How many times as much the average of neighbours scatters as if every value came on its
    own: days that take after the day before are fewer measurements than they seem. ``left``: what
    a model with ``fitted`` numbers leaves of the values, in their order."""
    total = float(left @ left)
    if total <= 0 or left.size < 3:
        return 1.0
    r = float(left[1:] @ left[:-1]) / total + fitted / left.size  # the fit takes that much away
    r = min(max(r, 0.0), 0.95)
    return (1 + r) / (1 - r)


def refine_jump(
    x: np.ndarray, y: np.ndarray, c: float, lo: float, hi: float, *,
    within: tuple[float, float] = (-np.inf, np.inf), min_rows: int = 3,
) -> tuple[float, tuple[float, float], tuple[float, float]]:
    """Exact position of a jump that the bins only locate to within [lo, hi]. ``within``: where
    the best place is taken from, while all of [lo, hi] can belong to the interval.

    Least squares over every gap between neighbouring values, after removing the local slope.
    Rows that share a value count through their average: who differs from whom on one day (shops
    with levels of their own) says nothing about how sure the day is. A few values are no measure
    of their own noise, so it is that of the values further out as well. Returns (first value on
    the right, the empty gap around the break, 95% confidence interval).
    """
    nan = float("nan")
    pad = 1.5 * (hi - lo)
    near = np.isfinite(x) & np.isfinite(y) & (x >= lo - pad) & (x <= hi + pad)
    at, index = np.unique(x[near], return_inverse=True)
    w = np.bincount(index).astype(float)
    mean = np.bincount(index, y[near]) / np.maximum(w, 1)

    def line(c: float) -> tuple[float, np.ndarray]:
        """Slope of the values around a jump at ``c``, and what is left of them."""
        X = np.c_[np.ones(at.size), at - c, at >= c] * np.sqrt(w)[:, None]
        b = np.linalg.lstsq(X, mean * np.sqrt(w), rcond=None)[0]
        return float(b[1]), mean * np.sqrt(w) - X @ b

    here = (at >= lo) & (at <= hi)
    v, rows = at[here], np.cumsum(w[here])
    k = np.arange(1, v.size)
    k = k[(rows[k - 1] >= min_rows) & (rows[-1] - rows[k - 1] >= min_rows)] if k.size else k
    if k.size == 0 or v.size <= 2 * min_rows:
        return nan, (nan, nan), (nan, nan)
    enough = at.size > 10
    r = mean[here] - (line(c)[0] * (v - c) if enough else 0.0)
    r = r - np.average(r, weights=w[here])
    left = np.cumsum(w[here] * r)[k - 1]
    gain = left**2 * rows[-1] / (rows[k - 1] * (rows[-1] - rows[k - 1]))  # squares between sides
    among = (v[k] >= within[0]) & (v[k] <= within[1])
    best = int(np.where(among, gain, -1.0).argmax())
    if enough:
        rest = line(float(v[k[best]]))[1]
        s2 = float(rest @ rest) / (at.size - 3) * carried_on(rest, 3)
    else:
        s2 = (float(w[here] @ r**2) - float(gain[best])) / (v.size - 2)
    inside = np.flatnonzero(gain[best] - gain <= LR_CRIT_95 * max(s2, 1e-300))
    return (float(v[k[best]]), (float(v[k[best] - 1]), float(v[k[best]])),
            (float(v[k[inside[0]] - 1]), float(v[k[inside[-1]]])))


def bin_of(start: np.ndarray, x: float) -> int:
    """The number of the bin that ``x`` lies in."""
    return int(np.searchsorted(start, x, "right")) - 1


def no_surer_than_bins(
    ci: tuple[float, float], bins: tuple[float, float], start: np.ndarray
) -> tuple[float, float]:
    """The interval ``ci`` of a place that rows give, held against the one of the ``bins``.

    Rows tell where in a bin it is. But the bins know of doubt that the rows do not show: a series
    that carries on, a curve behind it, the scatter of a comparison group. So where the bins go
    more than one of them further, they are right."""
    return (bins[0] if bin_of(start, ci[0]) > bin_of(start, bins[0]) + 1 else ci[0],
            bins[1] if bin_of(start, ci[1]) < bin_of(start, bins[1]) - 1 else ci[1])


def refined(t: BreakTest, x: np.ndarray, y: np.ndarray, start: np.ndarray, end: np.ndarray,
            bins: int = 3, between: tuple[float, float] = EVERYWHERE) -> BreakTest:
    """``t`` with its cutoff moved from the bin edge to the exact row boundary.

    That is sought in the next ``bins`` on either side. But a small break can lie far from the
    place that describes it best, so the interval may hold every place that the bins allow.
    ``between``: what lies beyond belongs to another break."""
    known = (start > between[0]) & (end < between[1])
    if not known.any():
        return t
    low, high = int(known.argmax()), known.size - int(known[::-1].argmax())
    early, j, late = (bin_of(start, c) for c in (t.cutoff_ci[0], t.cutoff, t.cutoff_ci[1]))
    near = max(j - bins, low), min(j + bins, high)
    first, last = max(min(near[0], early - bins), low), min(max(near[1], late + bins), high)
    ok = np.isfinite(x) & np.isfinite(y) & (x > between[0]) & (x < between[1])
    lo, hi = float(start[first]), float(end[last - 1])
    if np.unique(x[ok & (x >= lo) & (x <= hi)]).size <= last - first:
        return t  # no more values than bins: each of them was tried already
    c, gap, ci = refine_jump(x[ok], y[ok], t.cutoff, lo, hi, within=(
        float(start[near[0]]), float(end[near[1] - 1])))
    if not np.isfinite(c):
        return t
    ci = no_surer_than_bins(ci, t.cutoff_ci, start)
    left = t.n_left + int((x[ok] < c).sum()) - int((x[ok] < t.cutoff).sum())
    return replace(t, cutoff=c, gap=gap, cutoff_ci=(min(ci[0], gap[0]), max(ci[1], gap[1])),
                   n_left=left, n_right=t.n - left)


def rows_beside(
    count: np.ndarray, serial: bool, known: tuple[bool, bool] = (False, False),
) -> tuple[int, int]:
    """How many rows a break needs before it and after it, with ``count`` of them at every position.

    Where a series has one row per period, LAST + 1 of them are enough: as many periods as rows.
    Not towards an end that is a ``known`` break, though. Where that one lies is not known to the
    period, and what seems to change just beside it is the same change. That counts only for a
    search: a place that was fixed in advance was not chosen for it."""
    usual = int(np.clip(0.03 * np.sum(count), 10, 40))
    few = LAST + 1 if serial and np.max(count, initial=0) <= 1 else usual
    return usual if known[0] else few, usual if known[1] else few


def ends_known(between: tuple[float, float] | None) -> tuple[bool, bool]:
    """Is there a known break at the beginning, and at the end, of the rows ``between`` two?"""
    return (False, False) if between is None else (
        bool(np.isfinite(between[0])), bool(np.isfinite(between[1])))


def rows_of_series(x: np.ndarray, serial: bool) -> int:
    """How many complete rows it takes to look for a break along ``x``."""
    return 12 if serial and np.unique(x).size == np.size(x) else 20


def most_positions(x: np.ndarray, serial: bool) -> int:
    """How many positions the rows at ``x`` are put into at most. In a series with one row per
    period each position holds as many periods as the next one: where some hold one and others two,
    an unusual period shows here and disappears there."""
    n = np.size(x)
    return n // -(-n // FINE) if serial and n and np.unique(x).size == n else MAX_BINS


def untestable(kind: str, reason: str, n: int) -> BreakTest:
    nan = float("nan")
    return BreakTest(
        kind=kind, cutoff=nan, cutoff_ci=(nan, nan), gap=(nan, nan), gain=nan, p_value=nan,
        p_sharp=nan, df_smooth=0, rho=nan, n=n, n_left=0, n_right=0, reason=reason,
        end=nan if kind == "spell" else float("inf"),
    )


def scan_breaks(
    x: np.ndarray,
    y: np.ndarray,
    rng: np.random.Generator,
    *,
    serial: bool = False,
    kinds: tuple[str, ...] = ("jump", "kink"),
    max_bins: int | None = None,
    replicas: int = 499,
    unit: np.ndarray | None = None,
    at: float | None = None,
    most: int = 1,
    between: tuple[float, float] | None = None,
    periods: bool = False,
) -> dict[str, BreakTest]:
    """Scan raw rows (x, y) for a jump and a kink at an unknown position (or ``at`` one).

    ``serial=True`` when x is time: residuals may then be autocorrelated.
    ``unit`` labels rows that belong to the same repeatedly observed unit. ``most`` = 2 allows
    for two breaks, so that they do not hide each other. ``between``, ``periods``: as in
    :func:`row_scanner`. Rows with a missing x or y are dropped.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    need = rows_of_series(x[ok], serial)
    if ok.sum() < need:
        return {k: untestable(k, f"only {int(ok.sum())} complete rows (need {need})",
                              int(ok.sum())) for k in kinds}
    scanner, b = row_scanner(x[ok], serial=serial, kinds=kinds, max_bins=max_bins,
                             unit=None if unit is None else np.asarray(unit)[ok], at=at,
                             most=most, between=between, periods=periods)
    return scanner.scan(b.mean(y[ok]), rng, replicas=replicas, rows=y[ok])


def row_scanner(
    x: np.ndarray, *, serial: bool = False, kinds: tuple[str, ...] = ("jump", "kink"),
    max_bins: int | None = None, unit: np.ndarray | None = None, at: float | None = None,
    few: bool = False, most: int = 1, split: tuple[float, ...] = (),
    between: tuple[float, float] | None = None, periods: bool = False,
) -> tuple[BreakScanner, Bins]:
    """Scanner and bins for complete rows ``x``; reuse them for every outcome. ``few`` accepts
    five values, and two on one side of a break: there, a jump and a slope look the same.
    ``split``: further places at which bins have to end. ``between``: known breaks at both ends
    of the rows, infinite where there is none. ``periods``: these are the periods of a panel."""
    b = bin_series(x, max_bins or most_positions(x, serial), split=split or at, periods=periods)
    cluster = None
    if unit is not None and not serial:
        cluster = (b.index, np.unique(unit, return_inverse=True)[1])
    scanner = BreakScanner(b.center, b.start, b.count, end=b.end, serial=serial, kinds=kinds,
                           cluster=cluster, index=b.index if unit is None else None, at=at,
                           most=most, known=ends_known(between),
                           **({"min_bins": 2, "fewest": 5} if few else {}))
    return scanner, b
