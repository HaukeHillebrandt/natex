"""Effect at a frozen cutoff, and the robustness checks a break must survive.

Estimation is standard regression-discontinuity / regression-kink practice:
two lines around the cutoff, triangular weights, heteroskedasticity-robust
errors (clustered on the running variable when its values repeat), and a
bias-corrected interval from the same window with one more polynomial degree
(the b = h case of Calonico, Cattaneo and Titiunik 2014). The window is the
widest one in which both sides still look straight, so the estimate is the gap
between the two lines a reader sees in the figure.

Every check returns numbers, not just a verdict, and NaN when it cannot run.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats

from natex.sweep.breaks import row_scanner, spline_basis

WIDTHS = (0.5, 0.75, 1.0, 1.5, 2.0)
MIN_SIDE = 10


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


def _wls(X: np.ndarray, y: np.ndarray, w: np.ndarray, cluster: np.ndarray | None):
    """Weighted least squares with HC1 or CR1 covariance; None when rank-deficient."""
    n, p = X.shape
    if n <= p:
        return None
    Xw = X * w[:, None]
    bread = X.T @ Xw
    if np.linalg.matrix_rank(bread, tol=1e-10 * max(np.abs(np.diag(bread)).max(), 1e-300)) < p:
        return None
    inv = np.linalg.inv(bread)
    beta = inv @ (Xw.T @ y)
    score = Xw * (y - X @ beta)[:, None]
    if cluster is None:
        meat, factor, dof = score.T @ score, n / (n - p), n - p
    else:
        g = int(cluster.max()) + 1
        if g <= p:
            return None
        sums = np.zeros((g, p))
        np.add.at(sums, cluster, score)
        meat, factor, dof = sums.T @ sums, g / (g - 1) * (n - 1) / (n - p), g - p
    return beta, inv @ meat @ inv * factor, dof


def _window(x, y, c, h, unit=None):
    u = (x - c) / h
    m = np.isfinite(x) & np.isfinite(y) & (np.abs(u) < 1)
    return u[m], y[m], _clusters(u[m], None if unit is None else unit[m])


def _clusters(u: np.ndarray, unit: np.ndarray | None) -> np.ndarray | None:
    """Cluster by unit, or by running value when values repeat (Lee and Card 2008)."""
    values, ids = np.unique(u if unit is None else unit, return_inverse=True)
    return ids if values.size < 0.8 * u.size else None


def _estimate(x, y, c, kind, h, degree, unit=None):
    """(contrast, se, dof, left, right, n_left, n_right) or None."""
    u, v, groups = _window(x, y, c, h, unit)
    nl, nr = int((u < 0).sum()), int((u >= 0).sum())
    if min(nl, nr) < degree + 3 or min(np.unique(u[u < 0]).size, np.unique(u[u >= 0]).size) < 3:
        return None
    X, j = _design(u, kind, degree)
    fit = _wls(X, v, 1.0 - np.abs(u), groups)
    if fit is None:
        return None
    beta, cov, dof = fit
    base = 0 if kind == "jump" else 1
    scale = 1.0 if kind == "jump" else 1.0 / h
    left = beta[base] * scale
    est = beta[j] * scale
    return est, float(np.sqrt(max(cov[j, j], 0.0))) * scale, dof, left, left + est, nl, nr


def pick_bandwidth(x: np.ndarray, y: np.ndarray, c: float, kind: str) -> float:
    """Widest window around ``c`` in which both sides are still straight lines."""
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    dl, dr = np.sort(c - x[x < c]), np.sort(x[x >= c] - c)
    if min(dl.size, dr.size) < MIN_SIDE:
        return float("nan")
    need = min(max(MIN_SIDE, 20), dl.size, dr.size)
    narrow = float(max(dl[need - 1], dr[need - 1])) * (1 + 1e-9)
    wide = max(float(min(dl[-1], dr[-1])) * (1 + 1e-9), narrow)
    widest = max(wide, 0.5 * float(max(dl[-1], dr[-1])))
    if widest <= narrow * 1.01:
        return narrow
    for h in np.geomspace(widest, narrow, 9):
        u, v, groups = _window(x, y, c, h)
        X, _ = _design(u, kind, 2)
        fit = _wls(X, v, 1.0 - np.abs(u), groups)
        if fit is None:
            continue
        beta, cov, dof = fit
        idx = [2, X.shape[1] - 1]
        sub = cov[np.ix_(idx, idx)]
        if np.linalg.cond(sub) > 1e12:
            continue
        f = float(beta[idx] @ np.linalg.solve(sub, beta[idx])) / 2
        if stats.f.sf(f, 2, dof) > 0.15:
            return float(h)
    return narrow


def local_fit(
    x: np.ndarray, y: np.ndarray, c: float, kind: str, *, bandwidth: float | None = None,
    alpha: float = 0.05, unit: np.ndarray | None = None,
) -> LocalFit:
    """Jump or slope change at the frozen cutoff ``c`` with conventional and robust intervals.

    ``unit`` clusters the errors when the same units are observed repeatedly.
    """
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    h = pick_bandwidth(x, y, c, kind) if bandwidth is None else float(bandwidth)
    if not np.isfinite(h) or h <= 0:
        return _nan_fit(kind, c, h, 0, 0, "too few rows on one side of the cutoff")
    main = _estimate(x, y, c, kind, h, 1, unit)
    if main is None:
        return _nan_fit(kind, c, h, 0, 0, "too few distinct values around the cutoff")
    est, se, dof, left, right, nl, nr = main
    robust = _estimate(x, y, c, kind, h, 2, unit)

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
        reason=None if se > 0 else "the outcome does not vary around the cutoff",
    )


# ---------------------------------------------------------------------------------------
# checks
# ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Placebo:
    """The same estimate at cutoffs where nothing should happen."""

    cutoffs: np.ndarray
    effects: np.ndarray
    p_value: float  # rank of the real effect among the placebos (NaN with fewer than 5)


def placebo_cutoffs(
    x: np.ndarray, y: np.ndarray, c: float, kind: str, h: float, effect: float, *,
    max_cutoffs: int = 40,
) -> Placebo:
    """Re-estimate at other cutoffs, using only rows from that cutoff's own side."""
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    at, eff = [], []
    for side in (x < c, x >= c):
        xs, ys = x[side], y[side]
        if xs.size < 2 * MIN_SIDE:
            continue
        order = np.sort(xs)
        inner = np.unique(order[MIN_SIDE:-MIN_SIDE])
        if inner.size == 0:
            continue
        k = max(1, int(round(max_cutoffs * xs.size / x.size)))
        for q in np.unique(inner[np.linspace(0, inner.size - 1, k).round().astype(int)]):
            if q == c:
                continue
            fit = _estimate(xs, ys, q, kind, h, 1)
            if fit is not None and min(fit[5], fit[6]) >= MIN_SIDE and np.isfinite(fit[0]):
                at.append(float(q))
                eff.append(float(fit[0]))
    effects = np.array(eff)
    p = float("nan")
    if effects.size >= 5 and np.isfinite(effect):
        p = (1 + int((np.abs(effects) >= abs(effect)).sum())) / (effects.size + 1)
    return Placebo(np.array(at), effects, float(p))


@dataclass(frozen=True)
class HeldOut:
    """Break located on one half of the rows, measured on the other half."""

    confirmed: float  # share of held-out halves with the same sign and one-sided p < 0.05
    effect: float  # median held-out effect: free of the winner's curse
    p_value: float
    cutoffs: np.ndarray
    n_halves: int


def held_out_check(
    x: np.ndarray, y: np.ndarray, kind: str, rng: np.random.Generator, *, splits: int = 5,
    serial: bool = False, unit: np.ndarray | None = None,
) -> HeldOut:
    """Find the cutoff in a random half of the data, test it in the other half; repeat.

    Halves are independent: rows of one unit, or rows that share a running
    value, always stay together. NaN when that leaves too few blocks to split.
    """
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    unit = None if unit is None else np.asarray(unit)[ok]
    # blocks in order of x, so that alternating pairs keep both halves balanced along x
    values, block = np.unique(x if unit is None else unit, return_inverse=True)
    if unit is not None:
        mean_x = np.bincount(block, x) / np.bincount(block)
        block = np.argsort(np.argsort(mean_x, kind="stable"))[block]
    good, effects, ps, cuts = 0, [], [], []
    for _ in range(splits if values.size >= 24 else 0):
        # stratified halves: of each neighbouring pair of blocks one goes to each half
        flip = rng.integers(0, 2, size=(values.size + 1) // 2)
        side = (np.arange(values.size) + np.repeat(flip, 2)[: values.size]) % 2 == 0
        half = side[block]
        for find, test in ((half, ~half), (~half, half)):
            if min(find.sum(), test.sum()) < 20:
                continue
            scan, b = row_scanner(x[find], serial=serial, kinds=(kind,))
            c, sign = scan.locate(b.mean(y[find]), kind)
            if not np.isfinite(c):
                continue
            f = local_fit(x[test], y[test], c, kind, unit=None if unit is None else unit[test])
            if not np.isfinite(f.p_value):
                continue
            one_sided = f.p_value / 2 if np.sign(f.estimate) == sign else 1 - f.p_value / 2
            good += one_sided < 0.05
            effects.append(f.estimate)
            ps.append(one_sided)
            cuts.append(c)
    n = len(effects)
    if n == 0:
        nan = float("nan")
        return HeldOut(nan, nan, nan, np.zeros(0), 0)
    return HeldOut(good / n, float(np.median(effects)), float(min(1.0, 2 * np.median(ps))),
                   np.array(cuts), n)


@dataclass(frozen=True)
class WidthCheck:
    estimates: dict[float, float]  # multiple of the bandwidth -> estimate
    stable: bool


def width_check(x: np.ndarray, y: np.ndarray, c: float, kind: str, h: float) -> WidthCheck:
    """The effect at half to twice the window; stable = same sign, within a factor of 2.5."""
    est = {}
    for m in WIDTHS:
        fit = _estimate(x, y, c, kind, m * h, 1)
        est[m] = float("nan") if fit is None else float(fit[0])
    ref = est[1.0]
    others = np.array([v for m, v in est.items() if m != 1.0 and np.isfinite(v)])
    ok = np.isfinite(ref) and ref != 0 and others.size > 0
    stable = bool(ok and np.all((others / ref > 0.4) & (others / ref < 2.5)))
    return WidthCheck(est, stable)


@dataclass(frozen=True)
class LeaveOut:
    smallest: float  # effect closest to zero (or of the wrong sign) after dropping one group
    worst: tuple[str, str] | None
    stable: bool
    n_checked: int


def leave_one_group_out(
    x: np.ndarray, y: np.ndarray, c: float, kind: str, h: float,
    categories: dict[str, np.ndarray], *, max_groups: int = 8,
) -> LeaveOut:
    """Drop each large category in turn: does one group carry the whole effect?"""
    fit = _estimate(x, y, c, kind, h, 1)
    if fit is None:
        return LeaveOut(float("nan"), None, False, 0)
    ref = float(fit[0])
    near = np.isfinite(x) & np.isfinite(y) & (np.abs(x - c) < h)
    worst, small, checked = None, ref, 0
    for name, cat in categories.items():
        levels, counts = np.unique(np.array([str(v) for v in cat[near]]), return_counts=True)
        big = [(k, lv) for k, lv in zip(counts, levels) if k >= max(5, 0.03 * near.sum())]
        if levels.size < 2:
            continue
        for _, lv in sorted(big, reverse=True)[:max_groups]:
            keep = np.array([str(v) != lv for v in cat])
            f = _estimate(x[keep], y[keep], c, kind, h, 1)
            if f is None:
                continue
            checked += 1
            if f[0] / ref < small / ref:
                small, worst = float(f[0]), (name, str(lv))
    return LeaveOut(small, worst, bool(ref != 0 and small / ref > 0.4), checked)


def with_control(
    x: np.ndarray, y: np.ndarray, c: float, kind: str, h: float, z: np.ndarray, *, df: int = 5
) -> float:
    """The same effect after flexibly controlling for another running variable ``z``."""
    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(z) & (np.abs(x - c) < h)
    if ok.sum() < 30:
        return float("nan")
    u, v, zz = (x[ok] - c) / h, y[ok], z[ok]
    if np.ptp(zz) == 0:
        return float("nan")
    order = np.argsort(zz, kind="stable")
    s = (zz[order] - zz[order][0]) / np.ptp(zz)
    basis = spline_basis(s, np.ones(s.size), df)
    back = np.empty_like(basis)
    back[order] = basis
    X, j = _design(u, kind, 1)
    w = np.sqrt(1.0 - np.abs(u))[:, None]
    full = np.c_[X, back - back.mean(axis=0)] * w
    beta, _, rank, _ = np.linalg.lstsq(full, v * w[:, 0], rcond=1e-9)
    if rank < X.shape[1] + 1:
        return float("nan")
    return float(beta[j]) * (1.0 if kind == "jump" else 1.0 / h)
