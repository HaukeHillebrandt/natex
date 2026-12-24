"""General k-instrument 2SLS with HC1 sandwich errors and Hansen J.

Audit item 4: 2SLS is the ONLY estimator family — the papers' printed
group-instrument form (Eq 5.14, W = T - mu) is inconsistent and is never
implemented. Audit item 10: first-stage relevance is never assumed — the HC1
Wald F of the instrument block (and the instruments' partial R^2 after
controls) is always computed and a ``weak_instrument`` flag raised when
F < 10 (a heuristic convention, not a Stock-Yogo critical value).

Exclusion is untestable. The Hansen J statistic tests only the
OVERIDENTIFYING restrictions given at least one valid instrument; it can
never certify exclusion itself. When the model is just-identified (k == 1)
``j_stat``/``j_p`` are None — never a fabricated value — and ``j_df`` is 0.
Identification is counted by the EFFECTIVE rank of the instruments after
partialling on [1, controls] (issue #11): duplicated or control-collinear
instruments are collapsed to an orthonormal basis (tau unchanged) with
``extras["rank_deficient"]``/``extras["k_effective"]`` set, so a rank-1
instrument block can never buy a structurally guaranteed J pass, an
F deflated by k/k_eff, or a misparametrized AR set.

Units never matter: the controls are taken out of (y, T, Z) first
(Frisch-Waugh-Lovell), and every block of several columns is centred and
divided by its standard deviations before a rank is judged. A single pinv of
the raw squared table [1, controls, T]'[1, controls, T] used to drop the
treatment (tau = 0.000, se = 0.000) as soon as a control was measured in
persons or dollars. Redundant controls (all dummies of a category, one control
twice) are collapsed the same way and counted in
``extras["redundant_controls"]``.

Weak-IV-robust inference (audit section 3 adopted): ``ar_confidence_set``
inverts the Anderson–Rubin test in closed form. With controls-plus-intercept
partialled out of (y, T, Z) and P the projection onto the partialled
instruments, the level-alpha set is {tau : r'Ar <= 0} for r = y~ - tau T~,
A = P - c_k (I - P), c_k = k F_crit(k, n-q-k; 1-alpha)/(n-q-k) — a quadratic
in tau whose four honest outcomes ("interval", "empty", "disjoint",
"unbounded") are reported as found, never coerced to a finite interval.
k = 1 is exactly Fieller; the set is bounded iff the homoskedastic
first-stage F exceeds F_crit.

NaN policy (spec section 5 item 8): every underdetermined or degenerate path
returns NaN estimates, never 0.0.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import stats

_WEAK_F_THRESHOLD = 10.0


@dataclass
class IVEstimate:
    tau: float
    se: float
    ci: tuple[float, float]
    method: str  # "2sls"
    first_stage_F: float  # HC1 Wald F of the instrument block in the first stage
    partial_r2: float  # first-stage partial R^2 of instruments after controls
    weak_instrument: bool  # first_stage_F < 10.0 (NaN F -> True)
    j_stat: float | None  # Hansen J; None when just-identified (effective k == 1)
    j_p: float | None
    j_df: int  # k_eff - 1 (0 when just-identified; k_eff < k flagged in extras)
    n_used: int  # rows with finite (y, T, instruments, controls)
    ar_ci: tuple[float, float] | None = None  # AR/Fieller interval when kind == "interval"
    ar_kind: str | None = None  # "interval" | "empty" | "disjoint" | "unbounded"
    extras: dict = field(default_factory=dict)


@dataclass
class ARSet:
    kind: str  # "interval" | "empty" | "disjoint" | "unbounded"
    interval: tuple[float, float] | None  # for "interval"; None otherwise
    rays: tuple[tuple[float, float], tuple[float, float]] | None  # "disjoint": (-inf,r1],[r2,inf)
    ar_at_2sls: float  # AR statistic evaluated at the 2SLS point estimate
    f_crit: float


def _as_2d(a: np.ndarray) -> np.ndarray:
    arr = np.asarray(a, dtype=float)
    return arr[:, None] if arr.ndim == 1 else arr


def _nan_estimate(
    k: int,
    n_used: int,
    extras: dict,
    first_stage_f: float = float("nan"),
    partial_r2: float = float("nan"),
) -> IVEstimate:
    """Underdetermined/degenerate estimate: NaN effect (never 0.0), flagged weak."""
    nan = float("nan")
    return IVEstimate(
        tau=nan,
        se=nan,
        ci=(nan, nan),
        method="2sls",
        first_stage_F=first_stage_f,
        partial_r2=partial_r2,
        weak_instrument=True,
        j_stat=None,
        j_p=None,
        j_df=max(k - 1, 0),
        n_used=n_used,
        extras=extras,
    )


def _residualize(a: np.ndarray, basis: np.ndarray) -> np.ndarray:
    """Residual of each column of ``a`` after least-squares projection on ``basis``."""
    coef, *_ = np.linalg.lstsq(basis, a, rcond=None)
    return a - basis @ coef


def _effective_instruments(z_mat: np.ndarray, z_res: np.ndarray) -> tuple[int, np.ndarray]:
    """Effective rank of the control-residualized instruments plus an
    orthonormal basis of their column space (issue #11).

    Duplicated instruments — or instruments collinear with [1, controls] —
    collapse the moment space: keeping the nominal k would deflate the
    first-stage Wald F by k/k_eff, fabricate a structurally guaranteed
    Hansen J pass (df >= 1 on a just-identified model), and misparametrize
    the AR set's f_crit and dof. Rank is measured AFTER partialling so
    control-collinear instruments also collapse, with the matrix_rank-style
    tolerance anchored to the PRE-partialling spectral norm of ``z_mat``
    (residualization is a contraction, so a residual that is pure float
    noise relative to the original columns counts as rank 0). The basis
    spans exactly col(z_res), leaving the 2SLS projection — and hence tau —
    unchanged.
    """
    if z_res.shape[1] == 0:
        return 0, z_res
    u, s, _ = np.linalg.svd(z_res, full_matrices=False)
    scale = max(float(np.linalg.norm(z_mat, ord=2)), float(s.max(initial=0.0)))
    tol = scale * max(z_res.shape) * np.finfo(float).eps
    r = int(np.count_nonzero(s > tol))
    return r, u[:, :r]


def _unit_scale(a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Columns of ``a`` centred and in SD units, plus the uncentred columns in SD units.

    The second array anchors rank tolerances: centring leaves rounding noise
    in proportion to the original level. A column whose SD is itself rounding
    noise is constant and becomes zero in both.
    """
    sd = a.std(axis=0)
    constant = sd <= a.shape[0] * np.finfo(float).eps * np.abs(a).max(axis=0)
    sd = np.where(constant, np.inf, sd)
    return (a - a.mean(axis=0)) / sd, a / sd


def _control_basis(controls: np.ndarray) -> np.ndarray:
    """Orthonormal basis of [1, controls]: free of units, redundant columns collapsed."""
    n = controls.shape[0]
    scaled, anchor = _unit_scale(controls)
    return np.c_[np.full(n, 1.0 / np.sqrt(n)), _effective_instruments(anchor, scaled)[1]]


def _partial_instruments(z_mat: np.ndarray, cfull: np.ndarray) -> tuple[int, np.ndarray]:
    """Effective rank and orthonormal basis of the instruments after the controls."""
    scaled, anchor = _unit_scale(z_mat)
    return _effective_instruments(anchor, _residualize(scaled, cfull))


def _first_stage_diagnostics(
    t_vec: np.ndarray, cfull: np.ndarray, z_mat: np.ndarray
) -> tuple[float, float]:
    """HC1 Wald F that the instrument coefficients are jointly zero in
    T ~ [1, controls, instruments] (chi^2/k form, k = effective rank), plus the
    instruments' partial R^2 after the controls. ``cfull`` comes from
    ``_control_basis``."""
    n = t_vec.size
    t_res = _residualize(t_vec, cfull)
    k, z_res = _partial_instruments(z_mat, cfull)
    if k == 0:
        return float("nan"), float("nan")
    g = z_res.T @ t_res  # coefficients on the orthonormal instrument basis
    u = t_res - z_res @ g
    cov = z_res.T @ (z_res * (u**2)[:, None]) * (n / max(n - cfull.shape[1] - k, 1))
    f_stat = float(g @ np.linalg.pinv(cov) @ g) / k
    sst = float(t_res @ t_res)
    if sst <= 0:
        return f_stat, float("nan")
    return f_stat, float(1.0 - (u @ u) / sst)


def _hansen_j(
    y_t: np.ndarray, t_t: np.ndarray, z_t: np.ndarray, e: np.ndarray, k: int
) -> tuple[float | None, float | None, int]:
    """Hansen J with df = k - 1 (one endogenous regressor); None when k == 1.

    J is the minimum over b of (Z'(y - bT))' S^-1 (Z'(y - bT)) with
    S = sum_i z_i z_i' e_i^2 from the 2SLS residuals ``e``. The minimiser is
    the efficient second-step estimate, not the 2SLS one: only there is the
    value chi^2_{k-1} when the noise is unequal.
    """
    if k < 2:
        return None, None, 0
    s_inv = np.linalg.pinv(z_t.T @ (z_t * (e**2)[:, None]))
    m, g = z_t.T @ y_t, z_t.T @ t_t
    curvature = float(g @ s_inv @ g)
    if not curvature > 0:  # no residual noise to weight with: J is undefined
        return float("nan"), float("nan"), k - 1
    r = m - float(g @ s_inv @ m) / curvature * g
    j = float(r @ s_inv @ r)
    return j, float(stats.chi2.sf(j, k - 1)), k - 1


def _ar_set_partialled(
    y_t: np.ndarray, t_t: np.ndarray, z_t: np.ndarray, dof: int, alpha: float
) -> ARSet:
    """Closed-form AR set from already-partialled (y~, T~, Z~) with dof = n - q - k.

    g(tau) = r'Ar, A = P - c_k(I-P), r = y~ - tau T~; using P idempotent this
    is the quadratic a tau^2 + b tau + c with a = T~'A T~, b = -2 y~'A T~,
    c = y~'A y~, each moment expanded as (1+c_k) m'Pm - c_k m'm.
    """
    k = z_t.shape[1]
    f_crit = float(stats.f.ppf(1.0 - alpha, k, dof))
    c_k = k * f_crit / dof
    py = z_t @ np.linalg.lstsq(z_t, y_t, rcond=None)[0]
    pt = z_t @ np.linalg.lstsq(z_t, t_t, rcond=None)[0]
    ypy, tpt, ypt = float(y_t @ py), float(t_t @ pt), float(y_t @ pt)
    yy, tt, yt = float(y_t @ y_t), float(t_t @ t_t), float(y_t @ t_t)
    a = (1.0 + c_k) * tpt - c_k * tt
    b = -2.0 * ((1.0 + c_k) * ypt - c_k * yt)
    c = (1.0 + c_k) * ypy - c_k * yy

    # AR statistic at the (partialled) 2SLS point estimate.
    ar_at = float("nan")
    if tpt > 0:
        tau_hat = ypt / tpt
        r = y_t - tau_hat * t_t
        r_p_r = float(r @ (py - tau_hat * pt))
        denom = (float(r @ r) - r_p_r) / dof
        if denom > 0:
            ar_at = (r_p_r / k) / denom
        elif r_p_r > 0:
            ar_at = float("inf")

    scale = abs((1.0 + c_k) * tpt) + abs(c_k * tt)
    if abs(a) <= 1e-12 * scale:  # degenerate quadratic: linear fallback
        b_scale = abs((1.0 + c_k) * ypt) + abs(c_k * yt)
        if abs(b) <= 2e-12 * b_scale:  # constant: whole line or nothing
            kind = "unbounded" if c <= 0 else "empty"
        else:
            kind = "unbounded"  # a half-line {tau : b tau + c <= 0}
        return ARSet(kind, None, None, ar_at, f_crit)
    disc = b * b - 4.0 * a * c
    if disc > 0:
        sq = float(np.sqrt(disc))
        r1, r2 = sorted(((-b - sq) / (2.0 * a), (-b + sq) / (2.0 * a)))
        if a > 0:
            return ARSet("interval", (r1, r2), None, ar_at, f_crit)
        rays = ((float("-inf"), r1), (r2, float("inf")))
        return ARSet("disjoint", None, rays, ar_at, f_crit)
    if a > 0:  # rejected at every tau; possible only when k >= 2
        return ARSet("empty", None, None, ar_at, f_crit)
    return ARSet("unbounded", None, None, ar_at, f_crit)


def ar_confidence_set(
    y: np.ndarray,
    T: np.ndarray,
    instruments: np.ndarray,
    controls: np.ndarray | None = None,
    alpha: float = 0.05,
) -> ARSet:
    """Closed-form Anderson–Rubin/Fieller confidence set for the effect of T.

    Intercept and ``controls`` are partialled out of (y, T, instruments);
    the level-alpha set inverts AR(tau) <= F_crit(k, n-q-k) with q the number
    of independent columns in [1, controls] and k the EFFECTIVE rank of the
    partialled instruments (issue #11): duplicated or control-collinear
    instruments collapse to their orthonormal basis, and instruments with no
    variation left after partialling raise. The four
    possible set kinds are reported honestly — a weak first stage yields
    "unbounded" or "disjoint" (never a fabricated finite interval); "empty"
    (model rejected at every tau) is reachable only when k >= 2. k = 1 is
    exactly the Fieller construction.
    """
    y = np.asarray(y, dtype=float).ravel()
    t_all = np.asarray(T, dtype=float).ravel()
    z_all = _as_2d(instruments)
    c_all = _as_2d(controls) if controls is not None else np.empty((y.size, 0))
    k = z_all.shape[1]
    if k == 0:
        raise ValueError("empty instrument list")
    finite = (
        np.isfinite(y)
        & np.isfinite(t_all)
        & np.isfinite(z_all).all(axis=1)
        & np.isfinite(c_all).all(axis=1)
    )
    n = int(finite.sum())
    if n == 0:
        raise ValueError("underdetermined: need n - q - k_eff >= 1 finite rows")
    cfull = _control_basis(c_all[finite])
    k_eff, z_t = _partial_instruments(z_all[finite], cfull)
    if n > cfull.shape[1] and k_eff == 0:
        raise ValueError("instruments collinear with controls (no variation after partialling)")
    dof = n - cfull.shape[1] - k_eff
    if dof < 1:
        raise ValueError("underdetermined: need n - q - k_eff >= 1 finite rows")
    y_t, t_t = _residualize(y[finite], cfull), _residualize(t_all[finite], cfull)
    return _ar_set_partialled(y_t, t_t, z_t, dof, alpha)


def iv_2sls(
    y: np.ndarray,
    T: np.ndarray,
    instruments: np.ndarray,
    controls: np.ndarray | None = None,
    alpha: float = 0.05,
) -> IVEstimate:
    """HC1-sandwich 2SLS of ``y`` on ``T`` with ``instruments`` (n, k), k >= 1.

    An intercept is added internally; ``controls`` (n, q) enter both the
    structural equation and the instrument set. Rows with any non-finite
    value in (y, T, instruments, controls) are dropped and counted in
    ``extras["n_dropped"]``. Redundant controls change nothing and are counted
    in ``extras["redundant_controls"]``. A NaN estimate always comes with
    ``extras["reason"]``.
    """
    y = np.asarray(y, dtype=float).ravel()
    t_all = np.asarray(T, dtype=float).ravel()
    z_all = _as_2d(instruments)
    c_all = _as_2d(controls) if controls is not None else np.empty((y.size, 0))
    k = z_all.shape[1]
    extras: dict = {}
    if k == 0:
        extras["n_dropped"] = 0
        extras["reason"] = "empty instrument list"
        return _nan_estimate(k, 0, extras)
    finite = (
        np.isfinite(y)
        & np.isfinite(t_all)
        & np.isfinite(z_all).all(axis=1)
        & np.isfinite(c_all).all(axis=1)
    )
    n_used = int(finite.sum())
    extras["n_dropped"] = int(y.size - n_used)
    p = c_all.shape[1] + 2  # intercept + controls + T
    if n_used < p + 3:
        extras["reason"] = "underdetermined: fewer than p + 3 finite rows"
        return _nan_estimate(k, n_used, extras)
    tm, z_mat = t_all[finite], z_all[finite]
    cfull = _control_basis(c_all[finite])
    p = cfull.shape[1] + 1  # independent columns only
    if p < c_all.shape[1] + 2:
        extras["redundant_controls"] = c_all.shape[1] + 2 - p
    k_eff, z_t = _partial_instruments(z_mat, cfull)
    if k_eff == 0:
        extras["rank_deficient"] = True
        extras["k_effective"] = 0
        extras["reason"] = "instruments collinear with controls"
        return _nan_estimate(k_eff, n_used, extras)
    if k_eff < k:
        # Honest flagged degradation: z_t is an orthonormal basis of the
        # partialled instrument space (identical 2SLS projection, so tau is
        # unchanged) and k_eff replaces the nominal k everywhere.
        extras["rank_deficient"] = True
        extras["k_effective"] = k_eff
    y_t, t_t = _residualize(y[finite], cfull), _residualize(tm, cfull)
    t_hat = z_t @ (z_t.T @ t_t)
    if _effective_instruments(tm[:, None], t_hat[:, None])[0] == 0:
        extras["rank_deficient"] = True
        extras["reason"] = (
            "nothing of the predicted treatment is left after taking out the controls"
        )
        return _nan_estimate(k_eff, n_used, extras)
    # Frisch-Waugh-Lovell: these are the tau entries of the full 2SLS
    # coefficient vector and of its HC1 sandwich.
    denom = float(t_hat @ t_t)
    tau = float(t_hat @ y_t) / denom
    e = y_t - tau * t_t
    se = float(np.sqrt(((t_hat * e) ** 2).sum() * (n_used / max(n_used - p, 1)))) / denom
    zcrit = float(stats.norm.ppf(1.0 - alpha / 2.0))
    f_stat, partial_r2 = _first_stage_diagnostics(tm, cfull, z_mat)
    j_stat, j_p, j_df = _hansen_j(y_t, t_t, z_t, e, k_eff)
    ar_ci: tuple[float, float] | None = None
    ar_kind: str | None = None
    dof = n_used - cfull.shape[1] - k_eff
    if dof >= 1:
        ar = _ar_set_partialled(y_t, t_t, z_t, dof, alpha)
        ar_kind = ar.kind
        ar_ci = ar.interval
        extras["ar_at_2sls"] = ar.ar_at_2sls
        if ar.kind == "disjoint":
            extras["ar_rays"] = ar.rays
    return IVEstimate(
        tau=tau,
        se=se,
        ci=(tau - zcrit * se, tau + zcrit * se),
        method="2sls",
        first_stage_F=f_stat,
        partial_r2=partial_r2,
        weak_instrument=bool(f_stat < _WEAK_F_THRESHOLD) if np.isfinite(f_stat) else True,
        j_stat=j_stat,
        j_p=j_p,
        j_df=j_df,
        n_used=n_used,
        ar_ci=ar_ci,
        ar_kind=ar_kind,
        extras=extras,
    )
