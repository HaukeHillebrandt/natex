"""By how much does an outcome jump at a cutoff, and how much is that per treated row?

:func:`outcome_jump` is what the discontinuity search reports: two straight lines around
the frozen cutoff, all rows, a data-driven window, an interval and a p-value corrected
for the bend that straight lines miss (``natex.sweep.local``), and for a treatment that
only becomes more likely at the cutoff also the ratio of the two jumps with the
Anderson-Rubin interval, which stays correct when the treatment jump is imprecise.

:func:`local_2sls` and :func:`wald_estimate` measure inside one LoRD3 neighbourhood of
fixed size; they serve the replications of the paper and DEE. Primary estimator there
(audit item 4): ordinary 2SLS with the FROZEN discovered side
indicator as the excluded instrument, side-specific linear controls in the
signed distance, HC1 sandwich errors, and always-on first-stage diagnostics
(audit item 10). The papers' 'group instrument' (Eq 5.14) is deliberately not
implemented: it is inconsistent as printed.

Orientation convention: the hyperplane normal's sign (and hence which side is
``group1``) is arbitrary upstream, so the instrument is canonically oriented
toward the higher-treatment side before estimation. This leaves tau, its SE,
and the CI exactly invariant (a reparametrization of the non-treatment
columns) and makes the reported first-stage jump nonnegative; relevance
(audit item 10) is magnitude-based (F = t^2) either way.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd
from scipy import stats

from natex.data.spec import Dataset
from natex.estimate.iv2sls import iv_2sls
from natex.rdd.lord3 import Discovery
from natex.rdd.roles import determined
from natex.sweep.local import LocalFit, _design, leave_one_out, local_fit, spread
from natex.validate.placebo import (
    DETERMINED,
    MOST_LEVELS,
    hc1_ols,
    perfect_split,
    signed_distance,
)

ROWS_EACH = 10  # around the cutoff, for every number that is held constant; fewer hold nothing


@dataclass(frozen=True)
class OutcomeJump:
    """What one outcome does at a cutoff."""

    outcome: str
    estimate: float  # just above minus just below: the gap between the two fitted lines
    se: float
    low: float  # 95% interval and p-value, corrected for bending curves
    high: float
    p_value: float
    below: float  # fitted level on either side
    above: float
    bandwidth: float
    n: int
    per_treated: float  # jump of the outcome over jump of the treatment
    per_treated_se: float
    per_treated_low: float  # Anderson-Rubin interval; infinite when the treatment jump is weak
    per_treated_high: float
    wald: float  # ratio of plain mean differences: ignores every trend, a diagnostic only
    lines: tuple[tuple[float, float], tuple[float, float]]  # (level at the cutoff, slope)
    reason: str | None = None  # why it could not be measured
    note: str | None = None  # what the interval had to allow for
    p_corrected: float = float("nan")  # over all outcomes and designs, set by the caller
    held: tuple[str, ...] = ()  # columns fixed before the treatment that were held constant
    taken_out: np.ndarray | None = field(default=None, repr=False)  # what they say, per row

    @property
    def moved(self) -> bool:
        """Clearly, and in the direction that the two fitted lines show."""
        return self.p_corrected <= 0.05 and self.estimate * self.low > 0


def unmeasured(name: str, reason: str, fit: LocalFit | None = None) -> OutcomeJump:
    """An outcome without numbers, and why."""
    nan = float("nan")
    window = (nan, 0) if fit is None else (fit.bandwidth, fit.n_left + fit.n_right)
    lines = ((nan, nan), (nan, nan)) if fit is None else fit.lines
    return OutcomeJump(name, *[nan] * 7, *window, *[nan] * 5, lines, reason)


def as_numbers(columns: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """Columns to hold constant, as numbers, and the column that each number came from.

    A text becomes one yes/no number for each of its common values but the first, and a gap counts
    as the average, with a yes/no number of its own. Names that hardly repeat tell nothing.
    """
    numbers: list[np.ndarray] = []
    source: list[str] = []
    for name, s in columns.items():
        if pd.api.types.is_numeric_dtype(s):
            v = s.to_numpy(dtype=float, na_value=np.nan)
            gap = ~np.isfinite(v)
            new = [] if gap.all() else [np.where(gap, v[~gap].mean(), v)]
        else:
            gap = s.isna().to_numpy()
            top = s.value_counts().index[1:MOST_LEVELS]
            new = [] if s.nunique() > 0.5 * (~gap).sum() else [
                (s == level).to_numpy(dtype=float, na_value=0.0) for level in top]
        new += [gap.astype(float)] if new and gap.any() else []
        numbers += new
        source += [str(name)] * len(new)
    return np.stack(numbers, axis=1) if numbers else np.empty((len(columns), 0)), source


def _held(W: np.ndarray, rows: np.ndarray) -> np.ndarray | None:
    """``W`` in standard deviations around its mean among ``rows``, or None when these are too
    few for so many numbers: they would follow single rows."""
    W = W[:, np.ptp(W[rows], axis=0) > 0] if rows.any() else W[:, :0]
    if W.shape[1] == 0 or rows.sum() < ROWS_EACH * W.shape[1]:
        return None
    return (W - W[rows].mean(axis=0)) / W[rows].std(axis=0)


def _explained(
    Y: np.ndarray, W: np.ndarray, x: np.ndarray, c: float, h: float
) -> np.ndarray | None:
    """What ``W`` says about the columns of ``Y`` beside two lines around the cutoff ``c``. ``W``
    was fixed before the treatment and does not jump there, so the jump is not part of it."""
    u = (x - c) / h
    near = np.isfinite(Y).all(axis=1) & (np.abs(u) < 1)
    W = _held(W, near)
    if W is None:
        return None
    X, weight = _design(u[near], "jump", 1)[0], np.sqrt(1.0 - np.abs(u[near]))[:, None]
    both = np.c_[X, W[near]] * weight
    return W @ np.linalg.lstsq(both, Y[near] * weight, rcond=1e-9)[0][X.shape[1]:]


def jumps(
    x: np.ndarray, Y: np.ndarray, c: float, h: float, degree: int,
    unit: np.ndarray | None = None, flat: bool = False,
) -> tuple[np.ndarray, np.ndarray, int] | None:
    """Jumps of several columns at ``c`` in one window, with their joint covariance.

    The same regression and errors as ``natex.sweep.local``; returns (jumps, covariance,
    degrees of freedom), or None when the window holds too few rows. The closer a row is to
    the cutoff, the more it counts, unless ``flat``.
    """
    u = (x - c) / h
    m = np.isfinite(Y).all(axis=1) & np.isfinite(u) & (np.abs(u) < 1)
    u, Y = u[m], Y[m]
    if u.size == 0:
        return None
    X, j = _design(u, "jump", degree)
    w = np.ones(u.size) if flat else 1.0 - np.abs(u)
    fit = leave_one_out(X, Y - Y[0], w, u, None if unit is None else unit[m])
    return None if fit is None else (fit[0][j], spread(fit[1][:, j]), fit[2])


def ratio_interval(d: np.ndarray, V: np.ndarray, dof: int) -> tuple[float, float]:
    """Anderson-Rubin (Fieller) 95% interval of ``d[0] / d[1]``: every ratio r for which
    ``d[0] - r * d[1]`` is not clearly different from zero. Unbounded when ``d[1]`` may be 0."""
    q2 = stats.t.ppf(0.975, dof) ** 2
    a = d[1] ** 2 - q2 * V[1, 1]
    b = d[0] * d[1] - q2 * V[0, 1]
    root = b**2 - a * (d[0] ** 2 - q2 * V[0, 0])
    if not a > 0:
        return float("-inf"), float("inf")
    reach = float(np.sqrt(max(root, 0.0)))
    return float((b - reach) / a), float((b + reach) / a)


def _unknown(
    x: np.ndarray, y: np.ndarray, c: float, unit: np.ndarray | None, fit: LocalFit,
) -> tuple[float, float, str] | None:
    """(how far the jump may be too large, how far too small, words) when the outcome is known
    for more rows on one side of the cutoff.

    A programme that gives people a job changes the mean of the known wages, although nobody's
    wage has to change. In the worst case the rows that are known on this side only have the
    highest values, or the lowest (Lee 2009).
    """
    known = np.isfinite(y)
    if known[np.isfinite(x)].all():
        return None
    share = local_fit(x, known.astype(float), c, "jump", unit=unit)
    if not share.robust_p <= 0.05:
        return None
    below, above = np.clip([share.left, share.right], 0.01, 1.0)
    side = (x >= c) if above > below else (x < c)
    level, slope = fit.lines[int(above > below)]
    near = known & side & (np.abs(x - c) < fit.bandwidth)
    rest = np.sort(y[near] - level - slope * (x[near] - c))
    k = min(int(np.ceil(rest.size * (1 - min(below, above) / max(below, above)))), rest.size - 1)
    high = float(rest.mean() - rest[: rest.size - k].mean())
    low = float(rest[k:].mean() - rest.mean())
    return (*((high, low) if above > below else (low, high)),
            f"known for {100 * below:.0f}% of the rows just below the cutoff and "
            f"{100 * above:.0f}% just above")


def _at_worst(fit: LocalFit, over: float, under: float) -> LocalFit | None:
    """``fit`` when the jump may be too large by ``over`` or too small by ``under``, or None when
    that can explain all of it. The p-value stays at 5% where the interval ends at 0."""
    low, high = fit.robust_ci
    if low - over <= 0 <= high + under:
        return None
    p, size, half = fit.robust_p, abs(low + high) / 2, (high - low) / 2
    shift = over if low - over > 0 else under
    if shift > 0:
        z, edge = stats.norm.isf([p / 2, 0.025])
        p = float(2 * stats.norm.sf(edge + (z - edge) * (size - half - shift) / (size - half)))
    return replace(fit, robust_ci=(low - over, high + under), robust_p=p)


def outcome_jump(
    name: str, x: np.ndarray, y: np.ndarray, t: np.ndarray, c: float,
    unit: np.ndarray | None = None, held: tuple[np.ndarray, list[str]] | None = None,
) -> OutcomeJump:
    """Jump of outcome ``y`` at the frozen cutoff ``c`` of treatment ``t``.

    ``held`` are columns that were fixed before the treatment (:func:`as_numbers`). They are
    held constant for the outcome and for the treatment, which narrows the interval as far as
    they explain the outcome (Calonico et al. 2019). Never raises for data reasons: what cannot
    be computed is NaN, with the reason.
    """
    nan = float("nan")
    x = np.where(np.isfinite(t), x, np.nan)
    fit = local_fit(x, y, c, "jump", unit=unit)
    split = perfect_split(x, y, c, unit)
    if split is not None:  # nothing scatters, so the jump is exact
        below, above, p = split
        size = above - below
        fit = replace(fit, estimate=size, se=0.0, robust_ci=(size, size), robust_p=p, left=below,
                      right=above, reason=None, lines=((below, 0.0), (above, 0.0)))
    reason = fit.reason
    if split is None and determined(x, y, c, unit):
        reason = DETERMINED
    if reason is None and not np.isfinite(fit.robust_p):
        reason = "too few distinct values around the cutoff to correct for a bend"
    if reason is not None:
        return unmeasured(name, reason, fit)
    raw, constant, part = (y, t), (), None
    if held is not None and split is None:
        both = _explained(np.c_[y, t], held[0], x, c, fit.bandwidth)
        better = None if both is None else local_fit(x, y - both[:, 0], c, "jump", unit=unit)
        if better is not None and better.reason is None and np.isfinite(better.robust_p):
            part, fit, constant = both[:, 0], better, tuple(dict.fromkeys(held[1]))
            y, t = y - part, t - both[:, 1]
    over, under, known = _unknown(x, y, c, unit, fit) or (0.0, 0.0, None)
    note = known and f"{known}; the interval allows for the worst case"
    if known is not None:
        worst = _at_worst(fit, over, under)
        if worst is None:
            return unmeasured(name, f"{known}, which may be all that differs", fit)
        fit = worst
    per, per_se, low, high, wald = nan, nan, nan, nan, nan
    straight = jumps(x, np.c_[y, t], c, fit.bandwidth, 1, unit)
    bent = jumps(x, np.c_[y, t], c, fit.bandwidth, 2, unit)
    if straight is not None and bent is not None and abs(straight[0][1]) > 1e-9:
        (dy, dt), V = straight[:2]
        per = float(dy / dt)
        per_se = float(np.sqrt(max(V[0, 0] - 2 * per * V[0, 1] + per**2 * V[1, 1], 0)) / abs(dt))
        ends = [ratio_interval(bent[0] + np.array([shift, 0.0]), *bent[1:])
                for shift in (-over, under)]
        low, high = min(e[0] for e in ends), max(e[1] for e in ends)
        y, t = raw
        near = np.isfinite(y) & (np.abs(x - c) < fit.bandwidth)
        up = near & (x >= c)
        down = near & (x < c)
        step = float(t[up].mean() - t[down].mean())
        wald = float((y[up].mean() - y[down].mean()) / step) if step else nan
    return OutcomeJump(
        name, fit.estimate, fit.se, *fit.robust_ci, fit.robust_p, fit.left, fit.right,
        fit.bandwidth, fit.n_left + fit.n_right, per, per_se, low, high, wald, fit.lines,
        note=note, held=constant, taken_out=part)


@dataclass
class EffectEstimate:
    tau: float
    se: float
    ci: tuple[float, float]
    method: str
    first_stage_jump: float
    first_stage_t: float
    weak_instrument: bool
    n_used: int = 0  # members with finite y actually used
    ar_ci: tuple[float, float] | None = None  # weak-IV-robust AR/Fieller interval (2SLS only)
    ar_kind: str | None = None  # "interval" | "empty" | "disjoint" | "unbounded"
    reason: str | None = None  # why there is no estimate, where that is known
    held: tuple[str, ...] = ()  # columns that were held constant beside the distance


ONE_VALUE = (
    "one side of the cutoff has a single value of the running variable, so no slope can be fitted "
    "there; a larger k reaches further, and the Wald ratio ignores slopes"
)


def _oriented_side(Tm: np.ndarray, group1: np.ndarray) -> np.ndarray:
    """Return the side indicator oriented toward the higher-treatment side."""
    g = group1.astype(bool)
    if not g.any() or g.all():
        return g
    return ~g if Tm[g].mean() < Tm[~g].mean() else g


def _first_stage(Tm: np.ndarray, controls: np.ndarray, g: np.ndarray):
    Xfs = np.c_[controls, g]
    beta, se = hc1_ols(Xfs, Tm)
    jump, jump_se = float(beta[-1]), float(se[-1])
    sst = float(np.sum((Tm - Tm.mean()) ** 2))
    if sst <= 0.0:
        return jump, float("nan")  # constant T: no first stage at all
    resid = Tm - Xfs @ beta
    if float(resid @ resid) <= 1e-12 * sst:
        # Numerically deterministic first stage (machine-precision-exact fit,
        # e.g. sharp T = 1{s >= 0}): the HC1 se is float noise (~1e-16), so
        # jump/se would be a meaningless ~1e15. Report +/-inf for a real jump
        # (infinitely strong instrument), NaN when there is no jump.
        scale = float(np.sqrt(sst / Tm.size))
        t = float(np.copysign(np.inf, jump)) if abs(jump) > 1e-8 * scale else float("nan")
        return jump, t
    t = jump / jump_se if jump_se > 0 else float("nan")
    return jump, float(t)


def _package(tau, se, method, fs_jump, fs_t, n_used, ar_ci=None, ar_kind=None):
    z = stats.norm.ppf(0.975)
    return EffectEstimate(
        tau=float(tau),
        se=float(se),
        ci=(float(tau - z * se), float(tau + z * se)),
        method=method,
        first_stage_jump=fs_jump,
        first_stage_t=fs_t,
        # NaN t -> weak (no evidence of relevance); +/-inf t (deterministic
        # first stage) -> strong, so both estimators agree on sharp designs.
        weak_instrument=not bool(fs_t**2 >= 10.0),
        n_used=n_used,
        ar_ci=ar_ci,
        ar_kind=ar_kind,
    )


def _nan_estimate(method, fs_jump, fs_t, n_used, reason=None):
    """Underdetermined estimate: NaN effect (never 0.0), instrument flagged weak."""
    nan = float("nan")
    return EffectEstimate(
        tau=nan,
        se=nan,
        ci=(nan, nan),
        method=method,
        first_stage_jump=fs_jump,
        first_stage_t=fs_t,
        weak_instrument=True,
        n_used=n_used,
        reason=reason,
    )


def average_effect(estimates: Sequence[EffectEstimate]) -> EffectEstimate:
    """The plain average over places, as in the paper of LoRD3. The places must have no row in
    common (``natex.rdd.lord3.separate_places``): then their errors are independent."""
    m = len(estimates)
    if not m:
        return _nan_estimate("average", float("nan"), float("nan"), 0, "no place to average")
    return _package(
        np.mean([e.tau for e in estimates]), np.sqrt(np.sum([e.se**2 for e in estimates])) / m,
        "average", float(np.mean([abs(e.first_stage_jump) for e in estimates])),
        float(min(abs(e.first_stage_t) for e in estimates)), sum(e.n_used for e in estimates))


def _wald_first_stage(Tm: np.ndarray, g: np.ndarray):
    n1, n0 = int(g.sum()), int((~g).sum())
    dt = Tm[g].mean() - Tm[~g].mean()
    if min(n1, n0) < 2:  # a single row shows no scatter
        return float(dt), float("nan"), float("nan")
    vt = Tm[g].var(ddof=1) / n1 + Tm[~g].var(ddof=1) / n0
    fs_se = float(np.sqrt(vt))
    if fs_se > 0:
        fs_t = dt / fs_se
    elif fs_se == 0.0 and dt != 0:
        # Both side variances are exactly 0 (T deterministic given the side):
        # a nonzero jump over a zero se is an infinitely strong first stage.
        fs_t = float(np.copysign(np.inf, dt))
    else:
        fs_t = float("nan")  # constant T
    return float(dt), float(fs_t), float(vt)


def _fallback_first_stage(T_all: np.ndarray, s_all: np.ndarray, group1: np.ndarray, method: str):
    """First-stage diagnostics from the finite-T member rows (else NaN)."""
    tkeep = np.isfinite(T_all)
    Tt, gt1 = T_all[tkeep], group1[tkeep]
    if Tt.size == 0:
        return float("nan"), float("nan")
    g = _oriented_side(Tt, gt1)
    if not g.any() or g.all():
        return float("nan"), float("nan")
    if method == "wald":
        dt, fs_t, _ = _wald_first_stage(Tt, g)
        return dt, fs_t
    st, gf = s_all[tkeep], g.astype(float)
    return _first_stage(Tt, np.c_[np.ones(Tt.size), st, st * gf], gf)


def local_2sls(dataset: Dataset, d: Discovery, held: Sequence[str] = ()) -> EffectEstimate:
    """2SLS inside one neighbourhood. The distance to the cutoff is held constant, and so are the
    columns ``held``, which must have been fixed before the treatment; the paper holds all."""
    if dataset.y is None:
        raise ValueError("dataset has no outcome column")
    m = d.members
    y_all, T_all = dataset.y[m], dataset.T[m]
    s_all = signed_distance(dataset, d)
    g1_all = d.group1.astype(bool)
    keep = np.isfinite(y_all)
    n_used = int(keep.sum())
    ym, Tm, s = y_all[keep], T_all[keep], s_all[keep]
    if n_used < 8:
        return _nan_estimate("2sls", *_fallback_first_stage(T_all, s_all, g1_all, "2sls"), n_used)
    g = _oriented_side(Tm, g1_all[keep])
    if not g.any() or g.all():
        return _nan_estimate("2sls", *_fallback_first_stage(T_all, s_all, g1_all, "2sls"), n_used)
    # Judged on the recorded values: spread_ties tells rows apart, but that is no slope.
    far = np.round(signed_distance(dataset.recorded, d)[keep], 9)
    if min(np.unique(far[side]).size for side in (g, ~g)) < 2:
        return _nan_estimate("2sls", float("nan"), float("nan"), n_used, ONE_VALUE)
    gf = g.astype(float)
    W, source = as_numbers(dataset.df[list(held)].iloc[m][keep])
    W = _held(W, np.ones(n_used, dtype=bool))
    if W is None:
        W, source = np.empty((n_used, 0)), []
    controls = np.c_[np.ones(n_used), s, s * gf, W]
    Zmat = np.c_[controls, gf]
    Xmat = np.c_[controls, Tm]
    n, p = Xmat.shape
    ZtX_inv = np.linalg.pinv(Zmat.T @ Xmat)
    beta = ZtX_inv @ (Zmat.T @ ym)
    e = ym - Xmat @ beta
    meat = Zmat.T @ (Zmat * (e**2)[:, None])
    cov = ZtX_inv @ meat @ ZtX_inv.T * (n / max(n - p, 1))
    fs_jump, fs_t = _first_stage(Tm, controls, gf)
    # Weak-IV-robust Anderson-Rubin set (audit section 3 adopted): k = 1 with the frozen
    # oriented side indicator as the instrument and [1, s, s*g] as the controls, on the same
    # finite-y rows. Either side may be the noisier one. With two distances on both sides the
    # controls do not say it all about the instrument, so the set is always defined here.
    robust = iv_2sls(ym, Tm, gf, controls=controls[:, 1:])
    return replace(_package(
        beta[-1],
        np.sqrt(max(cov[-1, -1], 0.0)),
        "2sls",
        fs_jump,
        fs_t,
        n_used,
        ar_ci=robust.ar_ci,
        ar_kind=robust.ar_kind,
    ), held=tuple(dict.fromkeys(source)))


def wald_estimate(dataset: Dataset, d: Discovery) -> EffectEstimate:
    if dataset.y is None:
        raise ValueError("dataset has no outcome column")
    m = d.members
    y_all, T_all = dataset.y[m], dataset.T[m]
    s_all = signed_distance(dataset, d)
    g1_all = d.group1.astype(bool)
    keep = np.isfinite(y_all)
    n_used = int(keep.sum())
    ym, Tm = y_all[keep], T_all[keep]
    if n_used < 8:
        return _nan_estimate("wald", *_fallback_first_stage(T_all, s_all, g1_all, "wald"), n_used)
    g = _oriented_side(Tm, g1_all[keep])
    if not g.any() or g.all():
        return _nan_estimate("wald", *_fallback_first_stage(T_all, s_all, g1_all, "wald"), n_used)
    dt, fs_t, vt = _wald_first_stage(Tm, g)
    if dt == 0:
        return _nan_estimate("wald", dt, fs_t, n_used)
    n1, n0 = int(g.sum()), int((~g).sum())
    dy = ym[g].mean() - ym[~g].mean()
    tau = dy / dt
    if min(n1, n0) < 2:
        return _package(tau, float("nan"), "wald", dt, fs_t, n_used)
    vy = ym[g].var(ddof=1) / n1 + ym[~g].var(ddof=1) / n0
    # Full delta method for the ratio dy/dt (issue #32): y and T share the
    # same observations, so Cov(dy, dt) = Cov(y,T|side1)/n1 + Cov(y,T|side0)/n0
    # (cross-side covariances vanish). Omitting the -2*(dy/dt^3)*cov term made
    # the SE wrong in both directions — anti-conservative whenever
    # dy*Cov(dy, dt) < 0 — and reported SE 0.268 for the exactly proportional
    # y = 2T case whose ratio has zero sampling variance. The existing clamp
    # keeps that case's roundoff (~-1e-17) from producing NaN.
    cyt = np.cov(ym[g], Tm[g], ddof=1)[0, 1] / n1 + np.cov(ym[~g], Tm[~g], ddof=1)[0, 1] / n0
    se = float(np.sqrt(max(vy / dt**2 + (dy**2 / dt**4) * vt - 2.0 * (dy / dt**3) * cyt, 0.0)))
    return _package(tau, se, "wald", dt, fs_t, n_used)
