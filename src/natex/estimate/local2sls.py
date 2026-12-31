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

from dataclasses import dataclass, replace

import numpy as np
from scipy import stats

from natex.data.spec import Dataset
from natex.rdd.lord3 import Discovery
from natex.rdd.roles import determined
from natex.sweep.local import LocalFit, _design, leave_one_out, local_fit, spread
from natex.validate.placebo import DETERMINED, hc1_ols, perfect_split, signed_distance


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
    p_corrected: float = float("nan")  # over all outcomes and designs, set by the caller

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
    fit = leave_one_out(X, Y, w, u, None if unit is None else unit[m])
    return None if fit is None else (fit[0][j], *spread(fit[1][:, j], X.shape[1]))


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


def outcome_jump(
    name: str, x: np.ndarray, y: np.ndarray, t: np.ndarray, c: float,
    unit: np.ndarray | None = None,
) -> OutcomeJump:
    """Jump of outcome ``y`` at the frozen cutoff ``c`` of treatment ``t``.

    Never raises for data reasons: what cannot be computed is NaN, with the reason.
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
    per, per_se, low, high, wald = nan, nan, nan, nan, nan
    straight = jumps(x, np.c_[y, t], c, fit.bandwidth, 1, unit)
    bent = jumps(x, np.c_[y, t], c, fit.bandwidth, 2, unit)
    if straight is not None and bent is not None and abs(straight[0][1]) > 1e-9:
        (dy, dt), V = straight[:2]
        per = float(dy / dt)
        per_se = float(np.sqrt(max(V[0, 0] - 2 * per * V[0, 1] + per**2 * V[1, 1], 0)) / abs(dt))
        low, high = ratio_interval(*bent)
        near = np.isfinite(y) & (np.abs(x - c) < fit.bandwidth)
        up = near & (x >= c)
        down = near & (x < c)
        step = float(t[up].mean() - t[down].mean())
        wald = float((y[up].mean() - y[down].mean()) / step) if step else nan
    return OutcomeJump(
        name, fit.estimate, fit.se, *fit.robust_ci, fit.robust_p, fit.left, fit.right,
        fit.bandwidth, fit.n_left + fit.n_right, per, per_se, low, high, wald, fit.lines)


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
    ar_kind: str | None = None  # "interval" | "unbounded" (then ar_ci is None)
    reason: str | None = None  # why there is no estimate, where that is known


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


def local_2sls(dataset: Dataset, d: Discovery) -> EffectEstimate:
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
    controls = np.c_[np.ones(n_used), s, s * gf]
    Zmat = np.c_[controls, gf]
    Xmat = np.c_[controls, Tm]
    n, p = Xmat.shape
    ZtX_inv = np.linalg.pinv(Zmat.T @ Xmat)
    beta = ZtX_inv @ (Zmat.T @ ym)
    e = ym - Xmat @ beta
    meat = Zmat.T @ (Zmat * (e**2)[:, None])
    cov = ZtX_inv @ meat @ ZtX_inv.T * (n / max(n - p, 1))
    fs_jump, fs_t = _first_stage(Tm, controls, gf)
    # Weak-IV-robust AR/Fieller set (audit section 3 adopted): every effect that leaves no
    # clear jump in y - effect * T, with the errors of outcome_jump, because the noise may
    # differ between the two sides. No fit without two distances on a side; see above.
    fit = leave_one_out(Zmat, np.c_[ym, Tm], np.ones(n))
    low, high = (float("nan"),) * 2 if fit is None else ratio_interval(
        fit[0][-1], *spread(fit[1][:, -1], p))
    return _package(
        beta[-1],
        np.sqrt(max(cov[-1, -1], 0.0)),
        "2sls",
        fs_jump,
        fs_t,
        n_used,
        ar_ci=(low, high) if np.isfinite(low) else None,
        ar_kind=None if np.isnan(low) else "interval" if np.isfinite(low) else "unbounded",
    )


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
