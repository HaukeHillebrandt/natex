"""Effect at a frozen cutoff, and the robustness checks a break must survive.

Estimation is standard regression-discontinuity / regression-kink practice: two lines
around the cutoff, triangular weights, jackknife errors (leaving out one row, or one unit of a
panel), and a bias-corrected interval from the same window with one more polynomial degree
(the b = h case of Calonico, Cattaneo and Titiunik 2014). The window is the widest one in
which both sides still look straight, so the estimate is the gap between the two lines a
reader sees in the figure. Series ordered in time use the same code on their binned means
(``weight`` = rows per bin, ``rho`` = residual autocorrelation from the scan).

Where many rows share a running value (ages, an integer score) the errors are not clustered
on that value: with a dozen values that gives intervals which miss the truth in half of all
cases (Kolesár and Rothe 2018). They are those of independent rows, as long as the averages
at the values scatter no more than those rows can explain, and those of the averages otherwise.

Every check returns numbers, not just a verdict, and NaN when it cannot run.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np
from scipy import stats

from natex.sweep.breaks import LAST, autocorrelation, bin_series, row_scanner, spline_basis

if TYPE_CHECKING:
    from collections.abc import Iterator

WIDTHS = (0.5, 0.75, 1.0, 1.5, 2.0)
MIN_SIDE = 10  # rows
HALF = 0.5  # of a fitted value: where one period decides more of it, its error is not blown up
MIN_VALUES = 5  # different values: ten people of one age do not show a trend
SPLITS = 5  # of the rows into halves, if these agree
MOST = 50  # splits, while they do not
CLOSE = 2  # standard errors from one half: farther away more splits would say the same
ROWS = 4e6  # in all splits together: a few seconds


@dataclass(frozen=True)
class LocalFit:
    kind: str
    cutoff: float
    estimate: float  # right minus left: level (jump) or slope (kink)
    se: float
    ci: tuple[float, float]
    p_value: float
    robust_estimate: float  # one polynomial degree higher in the same window
    robust_ci: tuple[float, float]
    robust_p: float
    left: float  # fitted level (jump) or slope (kink) just left of the cutoff
    right: float
    bandwidth: float
    n_left: int
    n_right: int
    reason: str | None = None
    lines: tuple[tuple[float, float], tuple[float, float]] = ((np.nan, np.nan), (np.nan, np.nan))
    # (level at the cutoff, slope) of the fitted line on each side


def _nan_fit(kind: str, c: float, h: float, nl: int, nr: int, reason: str) -> LocalFit:
    nan = float("nan")
    return LocalFit(kind, c, nan, nan, (nan, nan), nan, nan, (nan, nan), nan, nan, nan, h,
                    nl, nr, reason)


def _design(u: np.ndarray, kind: str, degree: int) -> tuple[np.ndarray, int]:
    """Two polynomials around 0; returns the design and the column of the contrast."""
    right = (u >= 0).astype(float)
    powers = [u**k for k in range(1, degree + 1)]
    if kind == "jump":
        cols = [np.ones_like(u), *powers, right, *[p * right for p in powers]]
        return np.stack(cols, axis=1), degree + 1
    cols = [np.ones_like(u), *powers, *[p * right for p in powers]]  # continuous at 0
    return np.stack(cols, axis=1), degree + 1


def _totals(rows: np.ndarray, labels: np.ndarray, g: int) -> np.ndarray:
    columns = rows.reshape(len(rows), -1).T
    return np.stack([np.bincount(labels, v, g) for v in columns], axis=1)


def _repeats(rest: np.ndarray, u: np.ndarray, p: int):
    """Do the rows that share a running value count one by one?

    They may be people of one age, or ten rows of one firm. The rows tell: those of a firm
    are more alike than the lines explain (``rest`` = what is left). Returns (rows of the
    averages, rows per value, averages, their errors if the rows did count one by one) when
    only the averages count, else None, and by how much more than independent rows the averages
    scatter.
    """
    values, first, labels, size = np.unique(
        u, return_index=True, return_inverse=True, return_counts=True)
    n, g = u.size, values.size
    if g >= 0.8 * n or g <= p:
        return None, 1.0
    mean = _totals(rest, labels, g) / size[:, None]
    within = ((rest - mean[labels]) ** 2).sum(axis=0) / (n - g)
    between = (size[:, None] * mean**2).sum(axis=0) / (g - p)
    if (between > within * (1 + 2 * np.sqrt(2 / (g - p))) + 1e-12 * (rest**2).mean(axis=0)).any():
        return (first, size, mean, np.sqrt(within / size[:, None])), 1.0
    with np.errstate(divide="ignore", invalid="ignore"):
        return None, np.where(within > 0, np.maximum(1.0, between / within), 1.0)


def _at_least(rest: np.ndarray, least: np.ndarray, w: np.ndarray) -> np.ndarray:
    """What is left of the averages on one side, no smaller than their own errors explain.

    A curve meets three averages exactly, but they are not more certain than the rows behind
    them. ``least`` fills what is missing on the side as a whole; nothing, as a rule.
    """
    seen, due = w @ rest**2, w @ least**2
    missing = np.clip(1.0 - np.divide(seen, due, out=np.ones_like(seen), where=due > 0), 0, 1)
    return np.where(rest < 0, -1.0, 1.0) * np.sqrt(rest**2 + missing * least**2)


def leave_one_out(
    X: np.ndarray, Y: np.ndarray, w: np.ndarray, u: np.ndarray | None = None,
    unit: np.ndarray | None = None, shares: bool = False, least: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, int] | None:
    """Weighted least squares for the columns of ``Y``, and what each observation does to it.

    Returns the coefficients, their changes when one observation is left out [left out,
    coefficient, column] and the degrees of freedom; None when rank-deficient, also without
    some unit. An observation is a row, all rows of one ``unit``, or the average at one running
    value ``u`` (see ``_repeats``). The spread of the changes is the jackknife error (HC3 and
    CR3). Unlike HC1 and CR1 it stays large enough when few observations carry the fit, and at
    a cutoff (``u`` = 0) the ones next to it do. ``shares`` says that ``Y`` is yes (1) or no (0)
    and gives it the spread of a share, which is not zero on a side where everybody says no.

    With 14 rows on one side of a cutoff and 600 on the other, the error of a jump is that of
    the 14. So the side with fewer observations gives the degrees of freedom. ``least`` holds
    the errors that averages have at least (see ``_at_least``).

    Without ``u`` the rows are the periods of a series. If its noise hardly changes from one to
    the next, the period of a break decides nearly alone how large the break is. Then its own
    residual is next to zero, which is no sign of certainty. So the more a period decides alone,
    the more its error is at least that of all the others.
    """
    n, p = X.shape
    Xw = X * w[:, None]
    gram = X.T @ Xw
    if n <= p or np.linalg.matrix_rank(
            gram, tol=1e-10 * max(np.abs(np.diag(gram)).max(), 1e-300)) < p:
        return None
    inverse = np.linalg.inv(gram)
    beta = inverse @ (Xw.T @ Y)
    rest = Y - X @ beta
    sides = [np.ones(n, dtype=bool)] if u is None else [u < 0, u >= 0]
    if unit is not None and np.unique(unit).size < 0.8 * n:
        change = _without_units(X, Xw, rest, gram, inverse, unit)
        dof = min(np.unique(unit[side]).size for side in sides) - p // len(sides)
        return None if change is None else (beta, change, max(dof, 1))
    larger = 1.0
    if u is not None:
        averages, larger = _repeats(rest, u, p)
        if averages is not None:
            first, size, mean, least = averages
            return leave_one_out(
                X[first], X[first] @ beta + mean, w[first] * size, u[first], least=least)
    pull = Xw @ inverse
    alone = np.clip(np.einsum("ij,ij->i", pull, X), 0.0, 1.0)[:, None]  # 1: nobody else decides
    own = np.maximum(1.0 - alone, 0.05)  # an average can be met exactly: ``least`` is its error
    usual = np.sqrt((rest**2).sum(axis=0) / (n - p))
    if shares:
        share = X @ beta
        for side in sides:
            size = w[side].sum() ** 2 / (w[side] ** 2).sum()  # rows that count there, about
            edge = min(0.5, 2.0 / (size + 4.0))
            share[side] = np.clip(share[side], edge, 1.0 - edge)
        rest = np.sqrt(share * (1.0 - share) * own)
    rest = rest * np.sqrt(larger) / own
    if u is None:
        rest = np.where(rest < 0, -1.0, 1.0) * np.maximum(
            np.abs(rest) * np.sqrt(own / np.maximum(own, HALF)), alone * usual)
    if least is not None:
        for side in sides:
            rest[side] = _at_least(rest[side], least[side], w[side])
    dof = min(int(side.sum()) for side in sides) - p // len(sides)
    return beta, pull[:, :, None] * rest[:, None, :], max(dof, 1)


def _without_units(X, Xw, rest, gram, inverse, unit) -> np.ndarray | None:
    """What leaving out all rows of one unit changes; None when no fit is left without it."""
    values, labels = np.unique(unit, return_inverse=True)
    g, p = values.size, X.shape[1]
    if g <= p:
        return None
    grams = _totals(Xw[:, :, None] * X[:, None, :], labels, g).reshape(g, p, p)
    scores = _totals(Xw[:, :, None] * rest[:, None, :], labels, g).reshape(g, p, -1)
    share = inverse @ grams  # of the fit; where it is complete, nobody else could replace it
    heavy = np.einsum("gii->g", share) > 0.99
    if heavy.any() and np.linalg.eigvals(share[heavy]).real.max() > 1 - 1e-6:
        return None
    return np.linalg.solve(gram - grams, scores)


def spread(change: np.ndarray) -> np.ndarray:
    """Jackknife covariance of what changed."""
    return change.T @ change * (len(change) - 1) / len(change)


def _wls(X, y, w, u=None, unit=None, shares=False):
    """(coefficients, covariance, degrees of freedom) for one outcome; None when impossible."""
    fit = leave_one_out(X, y[:, None], w, u, unit, shares)
    return None if fit is None else (fit[0][:, 0], spread(fit[1][:, :, 0]), fit[2])


def _take(v: np.ndarray | None, mask: np.ndarray) -> np.ndarray | None:
    return None if v is None else np.asarray(v)[mask]


def _fit(x, y, c, kind, h, degree, unit, weight, rho):
    """Weighted fit in the window: (u, contrast column, beta, covariance, dof) or None."""
    u = (x - c) / h
    m = np.isfinite(x) & np.isfinite(y) & (np.abs(u) < 1)
    u, v = u[m], y[m]
    if u.size == 0:
        return None
    X, j = _design(u, kind, degree)
    shares = weight is None and bool(((v == 0) | (v == 1)).all() and np.ptp(v) > 0)
    # taken off, so that rounding errors of a constant do not look like scatter
    first = 0.0 if shares else v[0]
    v = v - first
    if weight is None:
        fit = _wls(X, v, 1.0 - np.abs(u), u, _take(unit, m), shares)
    else:  # an ordered series: flat kernel, AR(1) errors
        r = np.sqrt(weight[m] / weight[m].mean())
        A, v = _ar(X * r[:, None], rho), _ar(v * r, rho)
        fit = _wls(A, v, np.ones(v.size))
    if fit is None:
        return None
    fit[0][0] += first
    return (u, j, *fit)


def _ar(v: np.ndarray, rho: float) -> np.ndarray:
    if not rho > 0:
        return v
    out = v.copy()
    out[1:] -= rho * v[:-1]
    out[0] *= np.sqrt(1.0 - rho**2)
    return out


def left_over(X: np.ndarray, y: np.ndarray, weight: np.ndarray, cautious: bool = False) -> float:
    """Autocorrelation of what the model of a size leaves over, for the error of that size.

    The scan picks its value together with a curve, and what one period shares with the next
    can be taken for either. So the pick is often too low, and an interval too narrow with it.
    A ``cautious`` value is one standard error higher than this one. An interval that is printed
    needs it: too low a value does it more harm than one that is as much too high.
    """
    r = np.sqrt(weight / weight.mean())
    A, v = X * r[:, None], y * r
    rho = autocorrelation(v - A @ np.linalg.lstsq(A, v, rcond=None)[0], k := X.shape[1])
    room = max(y.size - k - 2.0, 0.25 * y.size)
    return float(min(rho + np.sqrt((1.0 - rho**2) / room), 0.97)) if cautious else rho


def _estimate(x, y, c, kind, h, degree, unit=None, weight=None, rho=0.0):
    """(contrast, se, dof, left, right, n_left, n_right) or None."""
    fit = _fit(x, y, c, kind, h, degree, unit, weight, rho)
    if fit is None:
        return None
    u, j, beta, cov, dof = fit
    nl, nr = int((u < 0).sum()), int((u >= 0).sum())
    if min(nl, nr) < degree + 3 or min(np.unique(u[u < 0]).size, np.unique(u[u >= 0]).size) < 3:
        return None
    base = 0 if kind == "jump" else 1
    scale = 1.0 if kind == "jump" else 1.0 / h
    left = beta[base] * scale
    est = beta[j] * scale
    return est, float(np.sqrt(max(cov[j, j], 0.0))) * scale, dof, left, left + est, nl, nr


def pick_bandwidth(
    x: np.ndarray, y: np.ndarray, c: float, kind: str, *, weight: np.ndarray | None = None,
    rho: float = 0.0,
) -> float:
    """Widest window around ``c`` in which both sides are still straight lines."""
    ok = np.isfinite(x) & np.isfinite(y)
    x, y, weight = x[ok], y[ok], _take(weight, ok)
    dl, dr = np.sort(c - x[x < c]), np.sort(x[x >= c] - c)
    least, usual = (MIN_SIDE, MIN_SIDE) if weight is None else (LAST + 1, 5)
    if min(dl.size, dr.size) < least:
        return float("nan")
    need = min(2 * usual, dl.size, dr.size)
    vl, vr = np.unique(dl), np.unique(dr)
    few = min(MIN_VALUES, vl.size, vr.size)
    narrow = float(max(dl[need - 1], dr[need - 1], vl[few - 1], vr[few - 1])) * (1 + 1e-9)
    wide = max(float(min(dl[-1], dr[-1])) * (1 + 1e-9), narrow)
    widest = max(wide, 0.5 * float(max(dl[-1], dr[-1])))
    if widest <= narrow * 1.01:
        return narrow
    for h in np.geomspace(widest, narrow, 9):
        fit = _fit(x, y, c, kind, h, 2, None, weight, rho)
        if fit is None:
            continue
        _, _, beta, cov, dof = fit
        idx = [2, beta.size - 1]
        size, ways = np.linalg.eigh(cov[np.ix_(idx, idx)])
        curve, loose = ways.T @ beta[idx], size > 1e-12 * size[-1]
        # a side without any scatter is a line or it is not, as where nobody gets an aid
        if not loose.any() or np.abs(curve[~loose]).max(initial=0.0) > 1e-9 * np.abs(y).max():
            continue
        f = float((curve[loose] ** 2 / size[loose]).mean())
        if stats.f.sf(f, loose.sum(), dof) > 0.15:
            return float(h)
    return narrow


def local_fit(
    x: np.ndarray, y: np.ndarray, c: float, kind: str, *, bandwidth: float | None = None,
    alpha: float = 0.05, unit: np.ndarray | None = None, weight: np.ndarray | None = None,
    rho: float = 0.0,
) -> LocalFit:
    """Jump or slope change at the frozen cutoff ``c`` with conventional and robust intervals.

    ``unit`` clusters the errors when the same units are observed repeatedly;
    ``weight`` and ``rho`` are for binned series in time order.
    """
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    h = float(bandwidth) if bandwidth is not None else pick_bandwidth(
        x, y, c, kind, weight=weight, rho=rho)
    if not np.isfinite(h) or h <= 0:
        return _nan_fit(kind, c, h, 0, 0, "too few rows on one side of the cutoff")
    main = _estimate(x, y, c, kind, h, 1, unit, weight, rho)
    if main is None:
        return _nan_fit(kind, c, h, 0, 0, "too few distinct values around the cutoff")
    est, se, dof, left, right, nl, nr = main
    robust = _estimate(x, y, c, kind, h, 2, unit, weight, rho)
    beta = _fit(x, y, c, kind, h, 1, unit, weight, rho)[2]
    level, slope = float(beta[0]), float(beta[1]) / h
    if kind == "jump":  # 0 where nobody has any of it, and not what rounding leaves of that
        near = 1e-12 * np.abs(y[np.isfinite(y)]).max()
        left, right = (0.0 if abs(q) < near else q for q in (left, right))
        lines = (left, slope), (right, slope + float(beta[3]) / h)
    else:
        lines = (level, slope), (level, slope + est)

    def interval(b, s, d):
        q = stats.t.ppf(1 - alpha / 2, d)
        return (float(b - q * s), float(b + q * s))

    def p(b, s, d):
        return float(2 * stats.t.sf(abs(b / s), d)) if s > 0 else float("nan")

    nan = float("nan")
    r = (nan, nan, 1) if robust is None else robust[:3]
    return LocalFit(
        kind=kind, cutoff=float(c), estimate=float(est), se=float(se), ci=interval(est, se, dof),
        p_value=p(est, se, dof), robust_estimate=float(r[0]),
        robust_ci=(nan, nan) if robust is None else interval(*r),
        robust_p=nan if robust is None else p(*r),
        left=float(left), right=float(right), bandwidth=float(h), n_left=nl, n_right=nr,
        reason=None if se > 0 else "the outcome does not vary around the cutoff", lines=lines,
    )


def measure(
    x: np.ndarray, y: np.ndarray, c: float, kind: str, rng: np.random.Generator, *,
    serial: bool = False, unit: np.ndarray | None = None, rho: float = 0.0,
    bandwidth: float | None = None, periods: bool = False,
) -> LocalFit:
    """Size of the break at the frozen cutoff ``c`` and its interval, as they are reported.

    A jump is what two straight lines leave open between them (see :func:`local_fit`). They
    measure a bend badly: a curve too weak to notice moves their slopes by more than their
    own error, and in a narrow window they are erratic. The size of a bend therefore comes from
    the model of the scan, a smooth curve that bends at ``c`` (see ``BreakScanner.size``).
    ``lines`` touch that curve on either side, the window is still that of the two lines, and
    ``se`` is the error that would give the interval.
    """
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    if serial:
        b = bin_series(x[ok], split=c, periods=periods)
        ybar = b.mean(y[ok])
        fit = local_fit(b.center, ybar, c, kind, bandwidth=bandwidth, weight=b.count, rho=rho)
        if kind == "jump" and np.isfinite(fit.estimate):  # the same window, an honest error
            u = (b.center - c) / fit.bandwidth
            m = np.abs(u) < 1
            own = left_over(_design(u[m], kind, 1)[0], ybar[m], b.count[m], cautious=True)
            fit = local_fit(b.center, ybar, c, kind, bandwidth=fit.bandwidth, weight=b.count,
                            rho=own)
    else:
        fit = local_fit(x, y, c, kind, bandwidth=bandwidth, unit=unit)
    if kind == "jump" or not np.isfinite(fit.estimate):
        return fit
    scan, b = row_scanner(x[ok], serial=serial, kinds=(kind,), unit=_take(unit, ok), at=c,
                          periods=periods)
    size = scan.size(b.mean(y[ok]), kind, rng, rows=y[ok])
    if size is None:
        return _nan_fit(kind, fit.cutoff, fit.bandwidth, fit.n_left, fit.n_right,
                        "too few different values to tell a bend from a curve")
    nan, (lo, hi), right = float("nan"), size.ci, size.slope + size.estimate
    return replace(
        fit, estimate=size.estimate, se=(hi - lo) / 2 / stats.norm.ppf(0.975), ci=(lo, hi),
        p_value=nan, robust_estimate=nan, robust_ci=(nan, nan), robust_p=nan,
        left=size.slope, right=right, lines=((size.level, size.slope), (size.level, right)))


# ---------------------------------------------------------------------------------------
# checks
# ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Placebo:
    """The same estimate at cutoffs where nothing should happen."""

    cutoffs: np.ndarray
    effects: np.ndarray
    p_value: float  # rank of the real effect among the placebos (NaN with fewer than 5)
    own: float  # the real effect, measured with the placebos' window
    share: float  # 19 in 20 placebos are below this share of it (NaN without some on both sides)


def placebo_cutoffs(
    x: np.ndarray, y: np.ndarray, c: float, kind: str, h: float, *,
    max_cutoffs: int = 40, weight: np.ndarray | None = None, rho: float = 0.0,
) -> Placebo:
    """Re-estimate at other cutoffs, using only rows from that cutoff's own side.

    Like is compared with like: every placebo keeps at least 60% of the window on
    both of its sides, which takes a narrower window than ``h`` when the data end
    soon, and the real effect is measured again with that window. For a bend it must leave
    room for placebos on both sides: a skewed hump curves at one end only, and seen from the
    other end its top would look like an event.
    """
    ok = np.isfinite(x) & np.isfinite(y)
    x, y, weight = x[ok], y[ok], _take(weight, ok)
    nan = float("nan")
    before, after = np.sort(c - x[x < c]), np.sort(x[x >= c] - c)
    least, usual = (MIN_SIDE, MIN_SIDE) if weight is None else (LAST + 1, 5)
    if min(before.size, after.size) < least or not h > 0:
        return Placebo(np.zeros(0), np.zeros(0), nan, nan, nan)
    least = min(before.size, after.size, usual)
    enough = float(max(before[least - 1], after[least - 1])) * (1 + 1e-9)
    short, long = sorted((float(before[-1]), float(after[-1])))
    h = max(min(h, *((short / 1.5, long / 2) if kind == "kink" else (long / 3,))), enough)
    real = _estimate(x, y, c, kind, h, 1, None, weight, rho)
    own = nan if real is None else float(real[0])
    at, eff = [], []
    for side in (x < c, x >= c):
        xs, ys = x[side], y[side]
        values = np.unique(xs)
        inner = values[(values >= values[0] + 0.6 * h) & (values <= values[-1] - 0.6 * h)]
        k = max(1, int(round(max_cutoffs * xs.size / x.size)))
        if inner.size == 0:
            continue
        for q in np.unique(inner[np.linspace(0, inner.size - 1, k).round().astype(int)]):
            fit = _estimate(xs, ys, q, kind, h, 1, None, _take(weight, side), rho)
            if fit is not None and min(fit[5], fit[6]) >= least and np.isfinite(fit[0]):
                at.append(float(q))
                eff.append(float(fit[0]))
    at, effects = np.array(at), np.array(eff)
    p = share = nan
    if effects.size >= 5 and np.isfinite(own):
        p = (1 + int((np.abs(effects) >= abs(own)).sum())) / (effects.size + 1)
        if own != 0 and at.min() < c <= at.max():
            share = float(np.quantile(np.abs(effects), 0.95)) / abs(own)
    return Placebo(at, effects, float(p), own, share)


@dataclass(frozen=True)
class HeldOut:
    """Break located on one half of the rows, measured on the other half."""

    confirmed: float  # share of held-out halves with the same sign and one-sided p < 0.05
    effect: float  # median held-out effect: free of the winner's curse
    p_value: float
    cutoffs: np.ndarray
    n_halves: int  # those that could tell
    drawn: int = 0  # all of them
    short: int = 0  # those that were too small to look for anything


class Halves:
    """Random independent halves (find mask, test mask), balanced along ``x``.

    Rows of one unit, or rows that share a running value, always stay together.
    Yields nothing when that leaves fewer than 24 blocks.

    Who goes through them adds to ``seen`` what each half says (see ``summarise_halves``). Five
    splits are ten coins: of a break that every third half confirms, every fifth draw says that
    at least half of them do. So as long as the share is that close to one half more splits
    follow, up to ``most`` of them, or fewer if the rows are many.
    """

    def __init__(
        self, x: np.ndarray, unit: np.ndarray | None, rng: np.random.Generator,
        splits: int = SPLITS, most: int = MOST,
    ) -> None:
        values, block = np.unique(x if unit is None else unit, return_inverse=True)
        if unit is not None:  # order units by their mean x
            mean_x = np.bincount(block, x) / np.bincount(block)
            block = np.argsort(np.argsort(mean_x, kind="stable"))[block]
        self.blocks, self.block, self.rng = values.size, block, rng
        self.splits = splits if values.size >= 24 else 0
        self.most = min(most, int(ROWS / max(1, x.size)))
        self.seen: list[tuple[float, float, float, float]] = []
        self.drawn = self.short = 0

    def __iter__(self) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        done = 0
        while done < self.splits or 0 < self.splits <= done < self.most and self.close():
            # of each neighbouring pair of blocks one goes to each half
            flip = self.rng.integers(0, 2, size=(self.blocks + 1) // 2)
            side = (np.arange(self.blocks) + np.repeat(flip, 2)[: self.blocks]) % 2 == 0
            self.drawn += 2
            yield side[self.block], ~side[self.block]
            yield ~side[self.block], side[self.block]
            done += 1

    def close(self) -> bool:
        """Would other halves perhaps give another answer?"""
        said = summarise_halves(self.seen)
        return said.n_halves > 0 and (
            abs(said.confirmed - 0.5) <= CLOSE * 0.5 / np.sqrt(said.n_halves))


def as_found(start: np.ndarray, at: float) -> tuple[int, float]:
    """Where does a half whose positions begin at ``start`` see a change at ``at``? A half without
    the first month of a rise sees it one month later. (the position, its beginning)"""
    i = int(np.searchsorted(start, at))
    return i, float(start[i]) if i < start.size else float("nan")


def in_between(x: np.ndarray, find: np.ndarray, *ends: float) -> np.ndarray:
    """Which rows lie just before one of the ``ends`` that the half ``find`` has found, where that
    half has no row? It cannot know on which side of the change they are."""
    out = np.zeros(x.size, dtype=bool)
    for end in ends:
        before = x[find & (x < end)]
        if before.size:
            out |= (x > before.max()) & (x < end)
    return out


def summarise_halves(results: list[tuple[float, float, float, float]], drawn: int = 0,
                     short: int = 0) -> HeldOut:
    """Combine (cutoff, sign found, estimate, two-sided p) from every held-out half. ``drawn``
    counts those that could tell nothing, too, and ``short`` those that were too small for that."""
    done = [r for r in results if np.isfinite(r[3])]
    if not done:
        nan = float("nan")
        return HeldOut(nan, nan, nan, np.zeros(0), 0, drawn, short)
    cut, sign, est, p = np.array(done).T
    one_sided = np.where(np.sign(est) == sign, p / 2, 1 - p / 2)
    return HeldOut(float(np.mean(one_sided < 0.05)), float(np.median(est)),
                   float(min(1.0, 2 * np.median(one_sided))), cut, len(done), drawn, short)


def held_out_check(
    x: np.ndarray, y: np.ndarray, kind: str, rng: np.random.Generator, *, splits: int = SPLITS,
    serial: bool = False, unit: np.ndarray | None = None, at: float | None = None,
    periods: bool = False,
) -> HeldOut:
    """Find the cutoff in a random half of the data, test it in the other half; repeat.

    Half of a short table can be too little to look for a break as close to the end as the one in
    question (``at``), or to measure it where the other half sees it. Such halves are left out: they
    are no evidence against it, and what they would count is only the other places that some of them
    have found.
    """
    ok = np.isfinite(x) & np.isfinite(y)
    x, y, unit = x[ok], y[ok], _take(unit, ok)
    some = Halves(x, unit, rng, splits)
    for find, test in some:
        if min(find.sum(), test.sum()) < 20:
            some.short += 1
            continue
        scan, b = row_scanner(x[find], serial=serial, kinds=(kind,), periods=periods)

        def measured(c: float) -> LocalFit:
            sure = test & ~in_between(x, find, c)
            return local_fit(x[sure], y[sure], c, kind, unit=_take(unit, sure))

        if at is not None:
            i, there = as_found(b.start, at)
            if i not in scan.position or np.isnan(measured(there).p_value):
                continue
        c, sign = scan.locate(b.mean(y[find]), kind)
        if np.isfinite(c):
            f = measured(c)
            some.seen.append((c, sign, f.estimate, f.p_value))
    return summarise_halves(some.seen, some.drawn, some.short)


@dataclass(frozen=True)
class WidthCheck:
    estimates: dict[float, float]  # multiple of the bandwidth -> estimate
    stable: bool


def width_check(
    x: np.ndarray, y: np.ndarray, c: float, kind: str, h: float, *,
    weight: np.ndarray | None = None, rho: float = 0.0,
) -> WidthCheck:
    """The effect at half to twice the window; stable = same sign, within a factor of 2.5."""
    est = {}
    for m in WIDTHS:
        fit = _estimate(x, y, c, kind, m * h, 1, None, weight, rho)
        est[m] = float("nan") if fit is None else float(fit[0])
    ref = est[1.0]
    others = np.array([v for m, v in est.items() if m != 1.0 and np.isfinite(v)])
    ok = np.isfinite(ref) and ref != 0 and others.size > 0
    stable = bool(ok and np.all((others / ref > 0.4) & (others / ref < 2.5)))
    return WidthCheck(est, stable)


@dataclass(frozen=True)
class LeaveOut:
    smallest: float  # effect closest to zero (or of the wrong sign) after dropping one group
    worst: tuple[str, str] | None  # NaN in ``smallest``: without it nothing is left to compare
    stable: bool
    n_checked: int
    share: float = float("nan")  # of the rows: how many are in the group ``worst``


ITSELF = "(the group itself)"  # among the groups that it is compared with
QUICK = 1.5e6  # rows × groups left out: about half a second


def leave_one_group_out(
    x: np.ndarray, y: np.ndarray, c: float, kind: str, h: float,
    categories: dict[str, np.ndarray],
) -> LeaveOut:
    """Drop each large category in turn: does one group carry the whole effect?"""

    near = np.isfinite(x) & np.isfinite(y) & (np.abs(x - c) < h)
    return drop_groups(lambda keep: local_effect(x[keep], y[keep], c, kind, h), near, categories)


def local_effect(x: np.ndarray, y: np.ndarray, c: float, kind: str, h: float) -> float:
    """The size of a jump or bend at ``c`` by straight lines within ``h``; NaN without rows."""
    fit = _estimate(x, y, c, kind, h, 1)
    return float("nan") if fit is None else float(fit[0])


def drop_groups(effect, near: np.ndarray, categories: dict[str, np.ndarray]) -> LeaveOut:
    """Re-estimate ``effect(row mask)`` without each category with five rows or more in ``near``,
    the largest ones first. In a very large table only eight per column are tried.

    Without some categories there is no estimate at all. Most of them are one side of the
    comparison under another name, which says nothing. But one of several groups that a group is
    compared with (their column has the label ``ITSELF``) then makes the whole comparison.
    """
    nan = float("nan")
    ref = effect(np.ones(near.size, dtype=bool))
    if not np.isfinite(ref) or ref == 0:
        return LeaveOut(nan, None, False, 0)
    worst, small, checked, alone, share = None, ref, 0, None, nan
    for name, cat in categories.items():
        text = np.array([str(v) for v in cat])
        levels, counts = np.unique(text[near], return_counts=True)
        if levels.size < 2:
            continue
        big = sorted(((k, lv) for k, lv in zip(counts, levels) if k >= 5), reverse=True)
        for _, lv in big[:int(np.clip(QUICK / near.size, 8, 200))]:
            if lv == ITSELF:
                continue
            without = effect(text != lv)
            if not np.isfinite(without):
                alone = (name, str(lv)) if ITSELF in levels else alone
                if ITSELF in levels and levels.size > 2:
                    return LeaveOut(nan, alone, False, checked + 1)
                continue
            checked += 1
            if without / ref < small / ref:
                small, worst = without, (name, str(lv))
                share = float(np.mean(text[near] == lv))
    if not checked:
        return LeaveOut(nan, alone, False, 0)
    return LeaveOut(small, worst, bool(small / ref > 0.4), checked, share)


def with_categories(
    x: np.ndarray, y: np.ndarray, c: float, kind: str, h: float, category: np.ndarray, *,
    most: int = 12,
) -> float:
    """The same effect among rows of the same category (dummies for the largest ones)."""
    ok = np.isfinite(x) & np.isfinite(y) & (np.abs(x - c) < h)
    text = np.array([str(v) for v in category])[ok]
    levels, counts = np.unique(text, return_counts=True)
    big = levels[np.argsort(-counts, kind="stable")][:most]
    dummies = (text[:, None] == big[None, 1:]).astype(float)
    return _controlled(x[ok], y[ok], c, kind, h, dummies)


def with_control(
    x: np.ndarray, y: np.ndarray, c: float, kind: str, h: float, z: np.ndarray, *, df: int = 5
) -> float:
    """The same effect after flexibly controlling for another running variable ``z``."""
    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(z) & (np.abs(x - c) < h)
    zz = z[ok]
    if zz.size < 30 or np.ptp(zz) == 0:
        return float("nan")
    order = np.argsort(zz, kind="stable")
    s = (zz[order] - zz[order][0]) / np.ptp(zz)
    basis = spline_basis(s, np.ones(s.size), df)
    back = np.empty_like(basis)
    back[order] = basis
    return _controlled(x[ok], y[ok], c, kind, h, back)


def _controlled(x, y, c, kind, h, extra: np.ndarray) -> float:
    if x.size < 30 or extra.shape[1] == 0:
        return float("nan")
    u = (x - c) / h
    X, j = _design(u, kind, 1)
    w = np.sqrt(1.0 - np.abs(u))[:, None]
    full = np.c_[X, extra - extra.mean(axis=0)] * w
    beta, _, rank, _ = np.linalg.lstsq(full, y * w[:, 0], rcond=1e-9)
    if rank < X.shape[1]:
        return float("nan")
    return float(beta[j]) * (1.0 if kind == "jump" else 1.0 / h)
