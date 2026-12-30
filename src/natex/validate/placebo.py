"""Placebo tests: what was fixed before the treatment must not jump at the cutoff.

:func:`covariate_jump` is the check used by the discontinuity search: all rows, a
data-driven window, categories tested jointly. :func:`placebo_tests` tests the members of
one LoRD3 neighbourhood (audit item 3) and serves the replications and DEE.

There the printed side-mean placebo mechanically rejects valid designs (the running
variable itself has different side means by construction). We instead test the
INTERCEPT jump at the boundary after allowing side-specific linear trends in
the signed distance, with HC1 errors and Holm correction.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import stats
from scipy.special import gammaln

from natex.data.spec import Dataset
from natex.rdd.lord3 import Discovery
from natex.sweep.local import local_fit, pick_bandwidth

MOST_LEVELS = 10  # of a text column; the rest are counted together
EXACT = 1e-10  # share of the variation left over by a copy of the running variable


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


def covariate_jump(
    x: np.ndarray, covariate, c: float, unit: np.ndarray | None = None,
) -> tuple[float, str | None]:
    """p-value that a column jumps at the frozen cutoff ``c``, or NaN and the reason.

    For text the share of every level is followed and all shares are tested together.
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
    if number:
        fit = local_fit(x, y, c, "jump", unit=unit)
        near = np.isfinite(y) & (np.abs(x - c) < fit.bandwidth)
        if near.sum() < 10:
            return nan, fit.reason or "too few rows around the cutoff"
        line = np.polyfit(x[near] - c, y[near], 1)
        left = float(((y[near] - np.polyval(line, x[near] - c)) ** 2).sum())
        if left <= EXACT * float(((y[near] - y[near].mean()) ** 2).sum()):
            return nan, "it is constant or a copy of the running variable around the cutoff"
        return fit.robust_p, fit.reason
    known = s.notna().to_numpy()
    top = s[known & np.isfinite(x)].value_counts().index[:MOST_LEVELS]
    if s.nunique() > 0.5 * known.sum() or len(top) < 2:
        return nan, "a text with hardly any repeated values"
    dummies = np.stack([np.where(known, (s == level).astype(float), np.nan) for level in top[:-1]],
                       axis=1)
    widths = [pick_bandwidth(x, column, c, "jump") for column in dummies.T]
    fit = jumps(x, dummies, c, float(np.median(widths)), 2, unit)
    if fit is None:
        return nan, "too few rows around the cutoff"
    d, V, dof = fit
    keep = np.diag(V) > 0
    d, V = d[keep], V[np.ix_(keep, keep)]
    k = np.linalg.matrix_rank(V) if keep.any() else 0
    if k == 0 or dof <= k:
        return nan, "too few rows per category around the cutoff"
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


def placebo_tests(dataset: Dataset, d: Discovery, alpha: float = 0.05) -> PlaceboReport:
    import pandas as pd

    skipped: dict[str, str] = {}
    usable_cols: list[str] = []
    for c in dataset.spec.covariates:
        col = dataset.df[c]
        if not pd.api.types.is_numeric_dtype(col) and col.nunique() == len(col):
            # covariates="auto" sweeps in string date/ID columns; a row-unique
            # column can never be a placebo, and its one-hot levels would each
            # enter the Holm family as a powerless support-<=1 test, silently
            # diluting genuine placebo failures (issue #3).
            skipped[c] = "row-unique non-numeric column (ID/date); excluded before one-hot"
            continue
        usable_cols.append(c)
    Xdf = pd.get_dummies(dataset.df[usable_cols], dtype=float)
    non_forcing = [c for c in Xdf.columns if c not in dataset.spec.forcing]
    s = signed_distance(dataset, d)
    side = d.group1.astype(float)
    design = np.c_[np.ones(s.size), side, s, s * side]
    p_values: dict[str, float] = {}
    for c in non_forcing:
        yv = Xdf[c].to_numpy(dtype=float)[d.members]
        if np.var(yv) == 0:
            skipped[c] = "constant within the neighborhood"
            continue
        vals = np.unique(yv)
        if vals.size == 2 and set(vals.tolist()) <= {0.0, 1.0}:
            s1 = float(yv.sum())
            if min(s1, yv.size - s1) < 2:
                # A minority-count-<2 indicator's intercept jump is pure noise;
                # testing it only dilutes the Holm family (generalizes the
                # var == 0 guard, which is the minority-count-0 case).
                skipped[c] = "degenerate 0/1 level (minority count < 2 in the neighborhood)"
                continue
        beta, se = hc1_ols(design, yv)
        t = beta[1] / se[1] if se[1] > 0 else np.nan
        dof = max(s.size - 4, 1)
        p_values[c] = float(2 * stats.t.sf(abs(t), dof)) if np.isfinite(t) else float("nan")
    p_holm = _holm(p_values)
    m = sum(1 for p in p_values.values() if not np.isnan(p))
    note = None
    if p_values:
        usable = [v for v in p_holm.values() if not np.isnan(v)]
        # NaN entries stay visible in the report but never decide the battery;
        # if EVERY p is NaN there is nothing usable -> fail loudly (F-A1).
        passed = bool(usable) and all(v > alpha for v in usable)
    else:
        # Issue #34: an empty family must never be recorded as a real pass —
        # passed is None (JSON null downstream) plus an explicit note, so a
        # vacuous battery is machine-distinguishable from a tested one
        # (mirrors the did placebo_dimension_tests vacuous-note precedent).
        passed = None
        note = "no non-forcing covariate was testable; placebo battery vacuous"
    return PlaceboReport(
        p_values=p_values, p_holm=p_holm, passed=passed, m=m, skipped=skipped, note=note
    )
