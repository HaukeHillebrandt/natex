"""General k-instrument 2SLS with Hansen J and Anderson-Rubin sets, by row or by group.

Audit item 4: 2SLS is the ONLY estimator family — the papers' printed
group-instrument form (Eq 5.14, W = T - mu) is inconsistent and is never
implemented. Audit item 10: first-stage relevance is never assumed — the
robust Wald F of the instrument block (and the instruments' partial R^2
after controls) is always computed and a ``weak_instrument`` flag raised
when F < 10 (a heuristic convention, not a Stock-Yogo critical value).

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

One regression carries everything (:func:`grouped_fit`): the first stage and
the reduced form are fitted together, their joint uncertainty is measured by
leaving out one group of rows at a time, and the standard error, the F, the J
and the Anderson-Rubin test and set all come from that one covariance. Rows
that share one draw of the instrument (everybody in a county gets the county's
rainfall) are not independent evidence, so ``iv_2sls(..., cluster=)`` takes the
group of every row. Without it every row is a group of its own, and may
scatter more or less than others.

Weak-IV-robust inference (audit section 3 adopted): the Anderson-Rubin set
holds every effect tau for which the instruments do not move y - tau T. It is
found by testing effects along the whole line, and its four honest outcomes
("interval", "empty", "disjoint", "unbounded") are reported as found, never
coerced to a finite interval.

``ar_confidence_set`` is its closed form when the noise is equal in all rows.
With controls-plus-intercept partialled out of (y, T, Z) and P the projection
onto the partialled instruments, the level-alpha set is {tau : r'Ar <= 0} for
r = y~ - tau T~, A = P - c_k (I - P), c_k = k F_crit(k, n-q-k; 1-alpha)/(n-q-k),
a quadratic in tau. k = 1 is exactly Fieller; the set is bounded iff the
homoskedastic first-stage F exceeds F_crit. No estimate rests on it: where a
fifth of the rows had the instrument and scattered three times as much, it
held the true effect in 77% of tables instead of 95%.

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
    first_stage_F: float  # robust Wald F of the instrument block in the first stage
    partial_r2: float  # first-stage partial R^2 of instruments after controls
    weak_instrument: bool  # first_stage_F < 10.0 (NaN F -> True)
    j_stat: float | None  # Hansen J; None when just-identified (effective k == 1)
    j_p: float | None
    j_df: int  # k_eff - 1 (0 when just-identified; k_eff < k flagged in extras)
    n_used: int  # rows with finite (y, T, instruments, controls)
    ar_ci: tuple[float, float] | None = None  # AR/Fieller interval when kind == "interval"
    ar_kind: str | None = None  # "interval" | "empty" | "disjoint" | "unbounded"
    ar_p: float = float("nan")  # AR test of no effect: do the instruments move y at all?
    n_groups: int | None = None  # independent groups of rows (None: rows taken as independent)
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
    noise relative to the original columns counts as rank 0). Every column is
    measured in its own standard deviations: next to one in dollars, one in
    shares would count as rounding. The basis spans exactly col(z_res),
    leaving the 2SLS projection — and hence tau — unchanged.
    """
    if z_res.shape[1] == 0:
        return 0, z_res
    spread = z_mat.std(axis=0)
    constant = spread <= len(z_mat) * np.finfo(float).eps * np.abs(z_mat).max(axis=0)
    spread = np.where(constant, np.inf, spread)
    u, s, _ = np.linalg.svd(z_res / spread, full_matrices=False)
    scale = max(float(np.linalg.norm(z_mat / spread, ord=2)), float(s.max(initial=0.0)))
    tol = scale * max(z_res.shape) * np.finfo(float).eps
    r = int(np.count_nonzero(s > tol))
    return r, u[:, :r]


def control_basis(controls: np.ndarray) -> np.ndarray:
    """Orthonormal columns that say the same as an intercept and all ``controls``.

    There are fewer of them when a control follows from others: a yes/no
    column for every region, or a total next to its parts.
    """
    n = len(controls)
    axes = _effective_instruments(controls, controls - controls.mean(axis=0))[1]
    return np.c_[np.full(n, n**-0.5), axes]


def explained(column: np.ndarray, left: np.ndarray) -> bool:
    """Is ``left``, what the controls leave of a column, nothing but rounding?"""
    return _effective_instruments(column[:, None], left[:, None])[0] == 0


def _first_stage_diagnostics(
    t_vec: np.ndarray, cfull: np.ndarray, z_mat: np.ndarray, group: np.ndarray | None = None
) -> tuple[float, float]:
    """Wald F that the k instrument coefficients are jointly zero in
    T ~ [1, controls, instruments], plus the instruments' partial R^2 after
    the controls. ``group`` is that of :func:`grouped_fit`."""
    nan = float("nan")
    left = _residualize(t_vec, cfull)
    k, axes = _effective_instruments(z_mat, _residualize(z_mat, cfull))
    if k == 0 or explained(t_vec, left):
        return nan, nan
    fit = grouped_fit(np.c_[cfull, axes], t_vec[:, None], group, k)
    f_stat = nan if fit is None else float(fit.f(fit.wald(np.ones(1), False))[0])
    return f_stat, float(((axes.T @ left) ** 2).sum() / (left @ left))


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
    """Closed-form Anderson–Rubin/Fieller confidence set for the effect of T,
    for rows with equal noise. ``iv_2sls`` gives the set without that condition.

    Intercept and ``controls`` are partialled out of (y, T, instruments);
    the level-alpha set inverts AR(tau) <= F_crit(k, n-q-k) with k the
    EFFECTIVE rank of the partialled instruments (issue #11): duplicated or
    control-collinear instruments collapse to their orthonormal basis, and
    instruments with no variation left after partialling raise. The four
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
    if n < 3:
        raise ValueError("underdetermined: need n - q - k_eff >= 1 finite rows")
    cfull = control_basis(c_all[finite])
    y_t = _residualize(y[finite], cfull)
    t_t = _residualize(t_all[finite], cfull)
    k_eff, z_t = _effective_instruments(z_all[finite], _residualize(z_all[finite], cfull))
    if k_eff == 0:
        raise ValueError("instruments collinear with controls (no variation after partialling)")
    dof = n - cfull.shape[1] - k_eff
    if dof < 1:
        raise ValueError("underdetermined: need n - q - k_eff >= 1 finite rows")
    return _ar_set_partialled(y_t, t_t, z_t, dof, alpha)


# From this many groups on, the plain sum of squared group scores (CR1) is as good as the
# leave-one-out refits and much cheaper.
_MANY_GROUPS = 2000


@dataclass(frozen=True)
class GroupedFit:
    """Least-squares coefficients of the instruments for one or more outcomes at once."""

    b: np.ndarray  # (k, m): what one unit of each of the k instruments does to each outcome
    # (k, m, k, m) each: the joint covariance by group, by group and date if there are dates, plain
    covs: tuple[np.ndarray, ...]
    dof: float  # effective number of groups (or of dates, if fewer), minus one
    n_groups: int

    def wald(self, directions: np.ndarray, careful: bool = True) -> np.ndarray:
        """Wald statistic that the instruments do not move ``Y @ a``, for every row ``a``.

        A test takes the smallest of the covariances' statistics: an effect has
        to be clear with each. The strength of a first stage is by convention
        measured without the plain one (``careful=False``).
        """
        a = np.atleast_2d(np.asarray(directions, dtype=float))
        d = a @ self.b.T

        def one(cov: np.ndarray) -> np.ndarray:
            s = np.einsum("tj,ijkl,tl->tik", a, cov, a)
            if d.shape[1] == 1:
                return d[:, 0] ** 2 / s[:, 0, 0]
            # one t statistic per instrument, and how these go together; where everybody follows
            # the instruments, nothing but rounding is left of the covariance
            spread = np.maximum(np.sqrt(np.einsum("tii->ti", s)), 1e-150)
            together = s / (spread[:, :, None] * spread[:, None, :])
            inverse = np.linalg.pinv(together, rcond=1e-10, hermitian=True)
            return np.einsum("ti,tij,tj->t", d / spread, inverse, d / spread)

        with np.errstate(divide="ignore", invalid="ignore"):
            return np.fmin.reduce([one(cov) for cov in self.covs[: None if careful else -1]])

    def se(self, pull: np.ndarray, towards: np.ndarray) -> float:
        """Standard error of ``pull @ b @ towards``, the largest of the covariances."""
        return float(np.sqrt(max(
            float(np.einsum("i,j,ijkl,k,l->", pull, towards, cov, pull, towards))
            for cov in self.covs)))

    def f(self, wald: float | np.ndarray, k: int | None = None) -> float | np.ndarray:
        """The statistic per instrument, corrected for a covariance estimated from few groups."""
        k = self.b.shape[0] if k is None else k
        left = self.dof - k + 1
        return wald * left / (k * self.dof) if left > 0 else np.full_like(wald, np.nan)

    def p(self, wald: float | np.ndarray, k: int | None = None) -> float | np.ndarray:
        k = self.b.shape[0] if k is None else k
        return stats.f.sf(self.f(wald, k), k, max(self.dof - k + 1, 1e-9))


def grouped_fit(
    w_mat: np.ndarray, y_mat: np.ndarray, group: np.ndarray | None, k: int, absorbed: int = 0
) -> GroupedFit | None:
    """OLS of every column of ``y_mat`` on ``w_mat`` when rows of one group move together.

    The first column of ``w_mat`` is the intercept, the last ``k`` are the
    instruments, whose coefficients are returned; ``group`` says which group a
    row belongs to, or is None when every row is a draw of its own, whose noise
    may be larger or smaller than that of others. A second column of ``group``
    holds the date: neighbouring counties share the rain of a year, so rows of
    one date may move together, too. None when the coefficients are not
    determined.

    The covariance is the jackknife over groups: refit without each group in
    turn and see how far the coefficients move. The usual cluster formula (CR1)
    is much too small for few or uneven groups: a pure-noise instrument spread
    over 10 to 50 groups came out "significant at 5%" in up to 24% of simulated
    tables, and in up to 39% when only two groups had the instrument. The
    jackknife with ``effective groups - 1`` degrees of freedom stays below 7%
    everywhere. A group counts by its share of the instruments' variation, so
    fifty states of which two have the policy count as about two.

    The textbook covariance of independent rows with equal spread comes along,
    and a test has to pass with both. When 3% win and 2% fall ill, often none
    of the winners is ill. They then have no spread of their own, and the
    difference looked certain in 16 to 41% of tables without any effect.

    With dates, a test has to pass with a third one, too: by group plus by date minus
    by group and date (Cameron, Gelbach and Miller 2011). Where ten regions
    shared most of their rain, counties alone gave 32% false alarms.

    ``absorbed`` counts the means already taken out of all columns (one per
    date, say). What is left varies less than the errors do: with five rows
    per date, 8% of noise instruments passed at 5%.
    """
    n, p = w_mat.shape
    if group is None:  # what the controls take out hardly hangs on one row, so they go first
        others, group = w_mat[:, : p - k], np.arange(n)
        w_mat = np.c_[np.ones(n), _residualize(w_mat[:, p - k :], others)]
        y_mat = _residualize(y_mat, others)
        p, absorbed = 1 + k, absorbed + p - k - 1
    group, *date = (np.unique(c, return_inverse=True)[1] for c in np.atleast_2d(group.T))
    size = int(group.max(initial=-1)) + 1
    if size <= p or n <= p + absorbed:
        return None
    # centred and scaled columns: years and dollars must not decide what is singular
    centre, spread = w_mat[:, 1:].mean(axis=0), w_mat[:, 1:].std(axis=0)
    if not np.all(spread > 0):
        return None
    w = np.c_[np.ones(n), (w_mat[:, 1:] - centre) / spread]
    a, c = w.T @ w, w.T @ y_mat
    if np.linalg.matrix_rank(a) < p:
        return None
    beta = np.linalg.solve(a, c)
    left, m = y_mat - w @ beta, y_mat.shape[1]
    lost = (n - p) / (n - p - absorbed)

    def scatter(group: np.ndarray) -> np.ndarray:
        """The covariance (k m, k m) of the coefficients when rows of one group move together."""
        size = int(group.max()) + 1

        def by_group(v: np.ndarray) -> np.ndarray:
            return np.bincount(group, v, size)

        if size <= _MANY_GROUPS:
            a_g, c_g = np.empty((size, p, p)), np.empty((size, p, m))
            for i in range(p):
                for j in range(i, p):
                    a_g[:, i, j] = a_g[:, j, i] = by_group(w[:, i] * w[:, j])
                for j in range(m):
                    c_g[:, i, j] = by_group(w[:, i] * y_mat[:, j])
            try:
                without = np.linalg.solve(a - a_g, c - c_g)
            except np.linalg.LinAlgError:  # one group alone determines some coefficient
                without = np.linalg.pinv(a - a_g) @ (c - c_g)
            moves, factor = without - beta, (size - 1) / size
        else:
            score = np.stack([np.stack([by_group(w[:, i] * left[:, j]) for j in range(m)], axis=1)
                              for i in range(p)], axis=1)
            moves = np.einsum("ij,gjm->gim", np.linalg.inv(a), score)
            factor = size / (size - 1) * (n - 1) / (n - p)
        moves = (moves[:, p - k :] / spread[-k:, None]).reshape(size, -1)
        return lost * factor * moves.T @ moves

    covs = [scatter(group)]
    for d in date:
        both = covs[0] + scatter(d) - scatter(
            np.unique(group * (int(d.max()) + 1) + d, return_inverse=True)[1])
        unit = np.maximum(np.sqrt(np.diag(covs[0])), 1e-150)  # nothing varies if all follow it
        value, axes = np.linalg.eigh(both / np.outer(unit, unit))
        # a difference of covariances can come out below zero in some direction
        covs.append((axes * np.maximum(value, 0.0)) @ axes.T * np.outer(unit, unit))
    basis = np.linalg.qr(_residualize(w[:, p - k :], w[:, : p - k]))[0]
    share = [np.bincount(g, (basis**2).sum(axis=1)) for g in (group, *date)]
    bread = np.linalg.inv(a)[p - k :, p - k :] / np.outer(spread[-k:], spread[-k:])
    plain = lost * np.einsum("ik,jl->ijkl", bread, left.T @ left / (n - p))
    return GroupedFit(
        b=beta[p - k :] / spread[-k:, None],
        covs=(*(cov.reshape(k, m, k, m) for cov in covs), plain),
        dof=max(min(float(s.sum() ** 2 / (s @ s)) for s in share) - 1.0, 1.0),
        n_groups=size,
    )


def _ar_set_grouped(fit: GroupedFit, tau: float, se: float, alpha: float) -> tuple[ARSet, float]:
    """Every effect the instruments do not reject, and the smallest Wald statistic on the way.

    An effect ``tau`` is rejected when the instruments still move ``y - tau T``.
    ``tau = scale * tan(theta)`` puts the whole line, infinity included, on a
    circle; the statistic is read on a grid that is dense around the estimate,
    and every change between accepted and rejected is then narrowed down.
    """
    k = fit.b.shape[0]
    left = fit.dof - k + 1
    f_crit = float(stats.f.ppf(1.0 - alpha, k, left)) if left > 0 else float("nan")
    limit = f_crit * k * fit.dof / left if left > 0 else float("nan")
    scale = abs(tau) + se

    def wald(theta: np.ndarray) -> np.ndarray:
        return fit.wald(np.c_[np.cos(theta), -scale * np.sin(theta)])

    theta = np.unique(np.r_[np.linspace(-np.pi / 2, np.pi / 2, 721),
                            np.arctan((tau + se * np.linspace(-12.0, 12.0, 97)) / scale)])
    values = wald(theta)
    at = float(fit.f(fit.wald(np.array([1.0, -tau])))[0])
    inside = values <= limit
    edges = []
    for i in np.flatnonzero(inside[1:] != inside[:-1]):
        lo, hi = theta[i], theta[i + 1]
        for _ in range(3):
            fine = np.linspace(lo, hi, 101)
            j = int(np.argmax((wald(fine) <= limit) != inside[i]))
            lo, hi = fine[max(j - 1, 0)], fine[j]
        edges.append(float(scale * np.tan((lo + hi) / 2)))
    if not np.isfinite(limit):
        found = ARSet("unbounded", None, None, at, f_crit)
    elif not edges:
        found = ARSet("unbounded" if inside.all() else "empty", None, None, at, f_crit)
    elif not inside[0]:  # an infinite effect is rejected: the set is bounded
        found = ARSet("interval", (edges[0], edges[-1]), None, at, f_crit)
    else:  # everything except the widest rejected stretch
        lo, hi = max(zip(edges[::2], edges[1::2], strict=True),
                     key=lambda gap: np.arctan(gap[1] / scale) - np.arctan(gap[0] / scale))
        found = ARSet("disjoint", None, ((float("-inf"), lo), (hi, float("inf"))), at, f_crit)
    return found, float(np.nanmin(values)) if np.isfinite(values).any() else float("nan")


def _grouped_2sls(
    y: np.ndarray, t: np.ndarray, cfull: np.ndarray, z_mat: np.ndarray, group: np.ndarray | None,
    absorbed: int, alpha: float, extras: dict,
) -> IVEstimate:
    """2SLS, F, J and Anderson-Rubin from one jointly estimated first stage and reduced form.

    The instruments ``z_mat`` are orthonormal and free of the controls ``cfull``.
    """
    k = z_mat.shape[1]
    t_left = _residualize(t, cfull)
    for name, column, left in (("treatment", t, t_left), ("outcome", y, _residualize(y, cfull))):
        if explained(column, left):
            extras["reason"] = f"the {name} is constant or follows from the controls"
            return _nan_estimate(k, y.size, extras)
    fit = grouped_fit(np.c_[cfull, z_mat], np.c_[y, t], group, k, absorbed)
    if fit is None:
        extras["reason"] = (f"too few {'rows' if group is None else 'groups of rows'} "
                            "for this many instruments and controls")
        return _nan_estimate(k, y.size, extras)
    b_y, b_t = fit.b.T
    strength = float(b_t @ b_t)
    if not strength > (y.size * np.finfo(float).eps) ** 2 * (t_left @ t_left):
        extras["reason"] = "the instruments do not move the treatment at all"
        return _nan_estimate(k, y.size, extras)
    tau = float(b_y @ b_t) / strength
    se = fit.se(b_t, np.array([1.0, -tau])) / strength
    reach = float(stats.t.ppf(1.0 - alpha / 2.0, fit.dof)) * se
    ar, smallest = _ar_set_grouped(fit, tau, se, alpha)
    first = float(fit.f(fit.wald(np.array([0.0, 1.0]), careful=False))[0])
    extras["ar_at_2sls"] = ar.ar_at_2sls
    extras["effective_groups"] = fit.dof + 1.0
    if ar.rays is not None:
        extras["ar_rays"] = ar.rays
    return IVEstimate(
        tau=tau,
        se=se,
        ci=(tau - reach, tau + reach),
        method="2sls",
        first_stage_F=first,
        partial_r2=strength / float(t_left @ t_left),
        weak_instrument=not first >= _WEAK_F_THRESHOLD,
        # J is the smallest value any effect can reach: what the instruments disagree about
        j_stat=smallest if k > 1 else None,
        j_p=float(fit.p(smallest, k - 1)) if k > 1 else None,
        j_df=k - 1,
        n_used=y.size,
        ar_ci=ar.interval,
        ar_kind=ar.kind,
        ar_p=float(fit.p(fit.wald(np.array([1.0, 0.0])))[0]),
        n_groups=None if group is None else fit.n_groups,
        extras=extras,
    )


def iv_2sls(
    y: np.ndarray,
    T: np.ndarray,
    instruments: np.ndarray,
    controls: np.ndarray | None = None,
    alpha: float = 0.05,
    cluster: np.ndarray | None = None,
    absorbed: int = 0,
) -> IVEstimate:
    """2SLS of ``y`` on ``T`` with ``instruments`` (n, k), k >= 1.

    An intercept is added internally; ``controls`` (n, q) enter both the
    structural equation and the instrument set. Those that follow from the
    others are left out and counted in ``extras["redundant_controls"]``. Rows
    with any non-finite value in (y, T, instruments, controls) are dropped and
    counted in ``extras["n_dropped"]``. ``cluster`` gives the group of every
    row, and in a second column its date if rows of one date may move together
    as well; the whole inference then counts groups (:func:`grouped_fit`), and
    rows without it. Either way, some rows may scatter more than others.
    ``absorbed`` says how many means were taken out of all columns before.
    Without an estimate, ``extras["reason"]`` says why.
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
    cfull = control_basis(c_all[finite])
    if redundant := 1 + c_all.shape[1] - cfull.shape[1]:
        extras["redundant_controls"] = redundant
    z_mat = z_all[finite]
    k_eff, axes = _effective_instruments(z_mat, _residualize(z_mat, cfull))
    if k_eff == 0:
        extras["rank_deficient"] = True
        extras["k_effective"] = 0
        extras["reason"] = "instruments collinear with controls"
        return _nan_estimate(k_eff, n_used, extras)
    if k_eff < k:  # flagged; the projection, and hence tau, is that of all k
        extras["rank_deficient"] = True
        extras["k_effective"] = k_eff
    group = None
    if cluster is not None:
        group = np.asarray(cluster)[finite]
    return _grouped_2sls(y[finite], t_all[finite], cfull, axes, group, absorbed, alpha, extras)
