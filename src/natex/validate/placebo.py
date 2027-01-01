"""Placebo tests: what was fixed before the treatment must not jump at the cutoff.

:func:`covariate_jump` asks this of one column: all rows, a data-driven window, categories
tested jointly. :func:`placebo_tests` asks it of every covariate at the boundary of a LoRD3
discovery, but not of the running variables (audit item 3). The paper asks it of every column.
The running variable differs between the sides by construction, so there every valid design
fails. With plain averages (Eq 5.13) 46% of valid designs also fail on a column with a trend;
with 2SLS they do not (4.5%). Here the INTERCEPT must jump, after a trend on either side.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import stats
from scipy.special import gammaln

from natex.data.spec import Dataset
from natex.rdd.lord3 import Discovery
from natex.rdd.roles import determined
from natex.sweep.local import local_fit, pick_bandwidth

MOST_LEVELS = 10  # of a text column; the rest are counted together
DETERMINED = "it is determined by the running variable, so it has nothing of its own to compare"


def hc1_ols(Xmat: np.ndarray, yvec: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n, p = Xmat.shape
    XtX_inv = np.linalg.pinv(Xmat.T @ Xmat)
    beta = XtX_inv @ (Xmat.T @ yvec)
    e = yvec - Xmat @ beta
    meat = Xmat.T @ (Xmat * (e**2)[:, None])
    cov = XtX_inv @ meat @ XtX_inv * (n / max(n - p, 1))
    return beta, np.sqrt(np.maximum(np.diag(cov), 0.0))


def perfect_split(
    x: np.ndarray, y: np.ndarray, c: float, unit: np.ndarray | None = None,
) -> tuple[float, float, float] | None:
    """(value below, value above, p) of a column that is constant on both sides of ``c``
    but not the same, else None. There is no scatter to compare such a jump with; p is the
    chance that two kinds of rows, or of units, in random order separate this cleanly."""
    ok = np.isfinite(x) & np.isfinite(y)
    left, right = ok & (x < c), ok & (x >= c)
    if not left.any() or not right.any() or np.ptp(y[left]) or np.ptp(y[right]):
        return None
    below, above = float(y[left][0]), float(y[right][0])
    if below == above:
        return None
    a, b = (int(side.sum()) if unit is None else np.unique(unit[side]).size
            for side in (left, right))
    return below, above, float(min(1.0, 2 * np.exp(gammaln(a + 1) + gammaln(b + 1)
                                                   - gammaln(a + b + 1))))


def _shares(s, x: np.ndarray) -> np.ndarray:
    """A text in numbers: for every frequent value a column with 1 in its rows and 0 in others."""
    known = s.notna().to_numpy()
    top = s[known & np.isfinite(x)].value_counts().index[:MOST_LEVELS]
    return np.array([np.where(known, (s == level).astype(float), np.nan)
                     for level in top]).reshape(len(top), len(s)).T


def _numbers(covariate, x: np.ndarray) -> np.ndarray:
    """A column as numbers: itself, or for a text the share of every frequent value."""
    import pandas as pd

    s = pd.Series(covariate).reset_index(drop=True)
    return s.to_numpy(dtype=float, na_value=np.nan)[:, None] if (
        pd.api.types.is_numeric_dtype(s)) else _shares(s, x)


def straight_width(x: np.ndarray, covariate, c: float) -> float:
    """How far from the cutoff a column still follows a straight line on both sides; for a text,
    the shares of its values."""
    return float(np.median(
        [pick_bandwidth(x, v, c, "jump") for v in _numbers(covariate, x).T] or [np.nan]))


def common_jump(
    places: list[tuple[np.ndarray, float, float]], covariate, treatment: np.ndarray,
) -> float:
    """p-value that a column jumps at ``places`` (distances, cutoff and window of each), all of
    them taken together, in the direction of the treatment (Stouffer's test); NaN if none can
    tell. What is too small to show at one of ten places shows at all of them."""
    from natex.estimate.local2sls import jumps  # that module imports this one

    columns, z = _numbers(covariate, np.zeros(len(treatment))), []
    for x, c, window in places:
        fit, of_t = (jumps(x, v, c, window, 1, flat=True) for v in (columns, treatment[:, None]))
        if fit is not None and of_t is not None:
            d, V, dof = fit
            se = np.sqrt(np.where(np.diag(V) > 1e-16, np.diag(V), np.nan))  # not a constant
            z.append(np.sign(of_t[0] * d) * stats.norm.isf(stats.t.sf(np.abs(d) / se, dof)))
    n = np.isfinite(z).sum(axis=0) if z else np.zeros(1)
    if not n.any():
        return float("nan")
    total = np.abs(np.nansum(z, axis=0)[n > 0]) / np.sqrt(n[n > 0])
    return float(min(1.0, total.size * 2 * stats.norm.sf(total.max())))  # one test per value


def covariate_jump(
    x: np.ndarray, covariate, c: float, unit: np.ndarray | None = None,
    window: float | None = None,
) -> tuple[float, str | None]:
    """p-value that a column jumps at the frozen cutoff ``c``, or NaN and the reason.

    For text the share of every level is followed and all shares are tested together. The
    data choose the window, and a curve on either side is allowed for. A boundary that is
    known only among a few rows comes with its ``window``: all of them count alike, and there
    are too few to tell a curve from a line.
    """
    import pandas as pd

    from natex.estimate.local2sls import jumps  # that module imports this one

    nan = float("nan")
    s = pd.Series(covariate).reset_index(drop=True)
    number = pd.api.types.is_numeric_dtype(s)
    y = s.to_numpy(dtype=float, na_value=np.nan) if number else np.where(
        s.isna(), np.nan, pd.factorize(s)[0])
    split = perfect_split(x, y, c, unit)
    if split is not None:
        return split[2], None
    if determined(x, y, c, unit, names=not number):
        return nan, DETERMINED
    h = window
    if number:
        found = None if window else local_fit(x, y, c, "jump", unit=unit)
        near = np.isfinite(y) & (np.abs(x - c) < (window or found.bandwidth))
        if near.any() and not np.ptp(y[near]):
            return nan, "it is constant around the cutoff"
        if found is not None:
            return found.robust_p, found.reason
        columns = y[:, None]
    else:
        shares = _shares(s, x)
        if s.nunique() > 0.5 * s.notna().sum() or shares.shape[1] < 2:
            return nan, "a text with hardly any repeated values"
        h = window or straight_width(x, s, c)
        near = np.where(np.abs(x - c) < h, x, np.nan)
        splits = [v for v in (perfect_split(near, v, c, unit) for v in shares.T) if v is not None]
        if splits:  # one level fills a side and stops there
            return min(1.0, shares.shape[1] * min(p for *_, p in splits)), None
        columns = shares[:, :-1]  # they add up to one
    fit = jumps(x, columns, c, h, 1 if window else 2, unit, flat=window is not None)
    if fit is None:
        return nan, "too few rows around the cutoff"
    d, V, dof = fit
    keep = np.diag(V) > 1e-16  # a level that is absent or alone there does not scatter
    d, V = d[keep], V[np.ix_(keep, keep)]
    k = np.linalg.matrix_rank(V) if keep.any() else 0
    if k == 0 or dof <= k:
        return nan, "it hardly varies around the cutoff"
    wald = float(d @ np.linalg.pinv(V) @ d)  # Hotelling: the covariance is estimated, too
    return float(stats.f.sf(wald * (dof - k + 1) / (dof * k), k, dof - k + 1)), None


def signed_distance(dataset: Dataset, d: Discovery) -> np.ndarray:
    Z = dataset.Z_std
    return (Z[d.members] - Z[d.center_index]) @ d.normal


@dataclass
class PlaceboReport:
    p_values: dict
    p_holm: dict
    passed: bool | None  # None = vacuous battery (nothing testable), never True (issue #34)
    m: int = 0  # tests that entered the Holm family (finite p-values)
    skipped: dict = field(default_factory=dict)  # column/level -> reason (issue #3)
    note: str | None = None  # why the battery is vacuous, when it is


def _holm(p_values: dict[str, float]) -> dict[str, float]:
    """Holm step-down adjusted p-values; NaN entries excluded and preserved.

    A NaN p (a covariate whose placebo regression fits perfectly, se = 0) must
    never fabricate a finite adjusted p, contaminate the running max, or
    inflate the multiplier m for the finite p-values (finding F-A1, audit
    item 3). Same convention as ``natex.did.effects._holm`` and
    ``natex.validate.panel._holm``.
    """
    out: dict[str, float] = {name: float("nan") for name in p_values}
    usable = [(name, p) for name, p in p_values.items() if not np.isnan(p)]
    m = len(usable)
    running = 0.0
    for rank, (name, p) in enumerate(sorted(usable, key=lambda item: item[1])):
        running = max(running, (m - rank) * p)
        out[name] = min(running, 1.0)
    return out


def across(dataset: Dataset, d: Discovery) -> tuple[np.ndarray, float]:
    """Every row's place across the frozen boundary of a LoRD3 discovery, and the cutoff.

    Along one running variable all rows have a place. In several the boundary is known only
    inside the neighbourhood; the other rows are NaN.
    """
    if dataset.Z.shape[1] == 1:
        s = dataset.Z[:, 0] * (1.0 if d.normal[0] >= 0 else -1.0)
    else:
        s = np.full(len(dataset.Z), np.nan)
        s[d.members] = signed_distance(dataset, d)
    return s, float(s[d.members[d.group1]].min())


def placebo_tests(dataset: Dataset, d: Discovery, alpha: float = 0.05) -> PlaceboReport:
    """:func:`covariate_jump` for every covariate that is no running variable, with Holm
    correction. A covariate that cannot be tested is listed with the reason; when none can,
    ``passed`` is None: neither a pass nor a failure (issue #34)."""
    s, cutoff = across(dataset, d)
    window = None if dataset.Z.shape[1] == 1 else 1.001 * float(np.nanmax(np.abs(s - cutoff)))
    p_values: dict[str, float] = {}
    skipped: dict[str, str] = {}
    for c in dataset.spec.covariates:
        if c in dataset.spec.forcing:
            continue
        p, reason = covariate_jump(s, dataset.df[c], cutoff, window=window)
        if np.isfinite(p):
            p_values[c] = p
        else:
            skipped[c] = reason or "too few distinct values around the cutoff"
    p_holm = _holm(p_values)
    return PlaceboReport(
        p_values, p_holm, all(p > alpha for p in p_holm.values()) if p_values else None,
        len(p_values), skipped, None if p_values else
        "no non-forcing covariate was testable; placebo battery vacuous")
