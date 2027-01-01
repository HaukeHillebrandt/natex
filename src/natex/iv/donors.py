"""Synthetic-control donor selection with pre-trend scoring (phase 5).

Abadie, Diamond & Hainmueller (2010) donor selection on a unit-by-time
outcome matrix: candidates are units (other than the treated) observed at
the pre-``t0`` times where the treated unit is observed. A few holes (a tenth
of at least five periods) are bridged along the average path of the others,
reading nothing after ``t0``; donors with more are dropped. Both are counted in
``extras["n_bridged"]`` and ``["n_dropped_incomplete"]``. Candidates are scored against the
treated pre-trajectory (RMSE and Pearson correlation over the common pre
times), the top ``n_donors`` form the pool, and simplex weights
(``natex.estimate.simplex.fit_simplex_weights``, the shared deterministic
fitter) build the counterfactual and post-period ATT.

Pre-only honesty: scoring, ranking, and weight fitting read ONLY pre-``t0``
outcome columns — the post period is the estimation target. This inherent
SC use of pre-period outcomes is a documented method property, enforced by
mutation tests (changing post outcomes never moves scores or weights).

Failure paths (never 0.0): no complete candidate or treated unobserved
pre-``t0`` -> ``att_post = NaN``, ``pre_rmspe = +inf``, all-NaN
counterfactual, reason in ``extras["failure"]``; no defined post period ->
``att_post = NaN``, ``post_rmspe = +inf``.

Inference: :func:`sc_placebo_test` is Abadie et al.'s in-space placebo
test — every complete donor refit as pseudo-treated under the identical
selection rule (treated unit removed from every placebo panel), post/pre
RMSPE ratios, +1-rank p-value. Deterministic, no rng anywhere.

DOCUMENTED DEVIATION (same as phase 3): outcome-only pre-fit; Abadie et
al.'s covariate V-weights are not implemented.

One treated unit is the special case. :class:`SyntheticControls` handles any
policy: several treated units, different dates, many outcomes at once. It is what
the survey uses.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from itertools import combinations, permutations
from math import comb

import numpy as np
import pandas as pd

from natex.data.spec import Dataset
from natex.estimate.simplex import fit_simplex_weights, weighted_counterfactual

_SCORING = ("rmse", "corr")
_MIN_USABLE_PLACEBOS = 5  # fewer usable placebos -> p = NaN (phase-3 policy, never a fake 1.0)
MIN_BEFORE = 5  # periods before the start on which a mix is fitted
MAX_MISSING = 0.1  # share of the periods a donor may lack, rounded up to whole periods


@dataclass
class DonorScore:
    """Pre-period fit of one complete donor candidate to the treated unit."""

    unit: object
    pre_rmse: float  # vs treated pre-trajectory (common finite pre times)
    pre_corr: float  # Pearson over the same times; NaN if < 3 points
    rank: int  # 1 = best by the active scoring method


@dataclass
class DonorSelectionResult:
    """Donor pool, simplex weights, counterfactual and post-period ATT."""

    treated_unit: object
    t0: float
    donors: list[object]  # selected pool, score order
    scores: list[DonorScore]  # ALL complete candidates, ranked
    weights: np.ndarray  # simplex weights over `donors`
    y0_hat: np.ndarray  # (n_t,) counterfactual for the treated unit, NaN where undefined
    times: np.ndarray  # (n_t,) sorted unique times
    pre_rmspe: float  # +inf if no defined pre time (never 0 on failure)
    post_rmspe: float
    att_post: float  # mean post-period (y_treated - y0_hat); NaN on failure
    effect_by_time: np.ndarray  # (n_t,) gap, NaN where undefined
    extras: dict = field(default_factory=dict)


def unit_time_matrix(
    df: pd.DataFrame, unit: str, time: str, outcome: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(Y, units, times): unit-by-time mean-aggregated outcome matrix, NaN for empty cells.

    Duplicate ``(unit, time)`` rows mean-aggregate (NaN outcomes skipped);
    a cell with no finite outcome is NaN — never 0. ``units`` and ``times``
    are sorted unique values; ``times`` is cast to float.
    """
    for col in (unit, time, outcome):
        if col not in df.columns:
            raise ValueError(f"column not in dataframe: {col!r}")
    wide = df.groupby([unit, time], sort=True)[outcome].mean().unstack(time)
    return (
        wide.to_numpy(dtype=float),
        wide.index.to_numpy(),
        wide.columns.to_numpy(dtype=float),
    )


def _holes_allowed(n_periods: int) -> int:
    """How many values a donor may miss: a tenth, rounded up; none in very short series."""
    return int(np.ceil(MAX_MISSING * n_periods)) if n_periods >= MIN_BEFORE else 0


def _bridged(Y: np.ndarray) -> np.ndarray:
    """``Y`` with each unit's holes filled along the average path of the complete units."""
    seen, t = np.isfinite(Y), np.arange(Y.shape[1])
    full = seen.all(axis=1)
    path = Y[full].mean(axis=0) if full.any() else np.zeros(t.size)
    return np.array([path + np.interp(t, t[s], (y - path)[s]) for y, s in zip(Y, seen, strict=True)]
                    ).reshape(Y.shape)


def select_donors(
    Y: np.ndarray,
    units: np.ndarray,
    times: np.ndarray,
    treated_unit: object,
    t0: float,
    n_donors: int | None = None,  # None -> all complete candidates
    scoring: str = "rmse",  # "rmse" | "corr"
) -> DonorSelectionResult:
    """Score, select and weight donors for ``treated_unit`` at cutoff ``t0``.

    See the module docstring for the balanced-donor rule, pre-only honesty
    and failure-path policy.
    """
    if scoring not in _SCORING:
        raise ValueError(f"scoring must be one of {_SCORING}, got {scoring!r}")
    if n_donors is not None and n_donors < 1:
        raise ValueError(f"n_donors must be >= 1 or None, got {n_donors}")
    Y = np.asarray(Y, dtype=float)
    units = np.asarray(units)
    times = np.asarray(times, dtype=float)
    if Y.shape != (units.size, times.size):
        raise ValueError(
            f"Y must be (n_units, n_times) = ({units.size}, {times.size}), got {Y.shape}"
        )
    hit = np.flatnonzero(units == treated_unit)
    if hit.size != 1:
        str_hits = np.flatnonzero(np.asarray(units, dtype=str) == str(treated_unit))
        if str_hits.size == 1:
            hit = str_hits
            treated_unit = units[hit[0]]
        elif pd.api.types.is_numeric_dtype(units.dtype):
            try:
                num_val = pd.to_numeric(treated_unit)
                num_hits = np.flatnonzero(units == num_val)
                if num_hits.size == 1:
                    hit = num_hits
                    treated_unit = units[hit[0]]
            except (ValueError, TypeError):
                pass
        if hit.size != 1:
            raise ValueError(
                f"treated_unit {treated_unit!r} matches {hit.size} rows of units (need exactly 1)"
            )
    i_treated = int(hit[0])

    order = np.argsort(times, kind="stable")
    times = times[order]
    Y = Y[:, order]
    n_t = times.size
    t0 = float(t0)

    y_treated = Y[i_treated]
    pre = times < t0
    post = ~pre
    common = pre & np.isfinite(y_treated)  # treated-observed pre times

    cand_idx = np.array([i for i in range(units.size) if i != i_treated], dtype=int)
    n_candidates = int(cand_idx.size)

    def _fail(reason: str, n_dropped: int = 0) -> DonorSelectionResult:
        return DonorSelectionResult(
            treated_unit=treated_unit,
            t0=t0,
            donors=[],
            scores=[],
            weights=np.zeros(0),
            y0_hat=np.full(n_t, np.nan),
            times=times,
            pre_rmspe=float("inf"),  # never 0 on failure
            post_rmspe=float("inf"),
            att_post=float("nan"),
            effect_by_time=np.full(n_t, np.nan),
            extras={
                "failure": reason,
                "n_candidates": n_candidates,
                "n_dropped_incomplete": n_dropped,
                "n_common_pre_times": int(common.sum()),
                "converged": False,
            },
        )

    # Issue #50: the donor-count check comes FIRST — on a one-unit panel the
    # actionable problem is the missing donors, not the treated pre window.
    if n_candidates == 0:
        return _fail(
            "no donor units in the panel: every row belongs to the treated unit; "
            "synthetic control needs at least one untreated donor series"
        )
    if not common.any():
        return _fail("treated unit has no finite outcome before t0 (no common pre time)")

    # Balanced-donor rule (phase 3; see did/controls.synthetic_control): the fit needs a
    # value at every common pre time. One hole is no reason to lose a donor, though.
    n_common = int(common.sum())
    holes = (~np.isfinite(Y[cand_idx][:, common])).sum(axis=1)
    usable = holes <= _holes_allowed(n_common)
    n_dropped, n_bridged = int(n_candidates - usable.sum()), int((usable & (holes > 0)).sum())
    cand_idx = cand_idx[usable]
    if cand_idx.size == 0:
        return _fail("no candidate has finite outcomes at every treated pre time", n_dropped)
    Y = Y.copy()
    Y[np.ix_(cand_idx, common)] = _bridged(Y[np.ix_(cand_idx, common)])

    # ---- pre-period scoring (reads ONLY the common pre columns) ----
    y_pre = y_treated[common]  # (n_common,)
    donors_pre = Y[cand_idx][:, common]  # (n_cand, n_common), all finite
    resid = donors_pre - y_pre[None, :]
    rmse = np.sqrt(np.mean(resid**2, axis=1))
    if n_common >= 3:
        yc = y_pre - y_pre.mean()
        dc = donors_pre - donors_pre.mean(axis=1, keepdims=True)
        denom = np.sqrt((dc**2).sum(axis=1) * float(yc @ yc))
        corr = np.where(denom > 0.0, (dc @ yc) / np.where(denom > 0.0, denom, 1.0), np.nan)
    else:
        corr = np.full(cand_idx.size, np.nan)  # undefined, never fabricated

    key = rmse if scoring == "rmse" else -corr
    rank_order = np.argsort(key, kind="stable")  # NaN keys sort last
    scores = [
        DonorScore(
            unit=units[cand_idx[i]],
            pre_rmse=float(rmse[i]),
            pre_corr=float(corr[i]),
            rank=r + 1,
        )
        for r, i in enumerate(rank_order)
    ]

    k = cand_idx.size if n_donors is None else min(int(n_donors), int(cand_idx.size))
    donor_rows = cand_idx[rank_order[:k]]
    donors = [units[j] for j in donor_rows]

    # ---- simplex weights on pre columns only; counterfactual on all times ----
    fit = fit_simplex_weights(y_pre, Y[donor_rows][:, common].T)
    y0_hat = weighted_counterfactual(Y[donor_rows], fit.weights)  # (n_t,)
    gap = y_treated - y0_hat

    ok_pre = pre & np.isfinite(gap)
    pre_rmspe = float(np.sqrt(np.mean(gap[ok_pre] ** 2))) if ok_pre.any() else float("inf")
    ok_post = post & np.isfinite(gap)
    post_rmspe = float(np.sqrt(np.mean(gap[ok_post] ** 2))) if ok_post.any() else float("inf")
    att_post = float(np.mean(gap[ok_post])) if ok_post.any() else float("nan")

    return DonorSelectionResult(
        treated_unit=treated_unit,
        t0=t0,
        donors=donors,
        scores=scores,
        weights=np.asarray(fit.weights, dtype=float),
        y0_hat=y0_hat,
        times=times,
        pre_rmspe=pre_rmspe,
        post_rmspe=post_rmspe,
        att_post=att_post,
        effect_by_time=gap,
        extras={
            "n_candidates": n_candidates,
            "n_dropped_incomplete": n_dropped,
            "n_bridged": n_bridged,
            "n_common_pre_times": n_common,
            "n_post_times_defined": int(ok_post.sum()),
            "converged": fit.converged,
            "fit_sse": fit.sse,
            "scoring": scoring,
            "note": "outcome-only pre-fit; Abadie covariate V-weights not implemented",
        },
    )


def select_donors_from_dataset(
    dataset: Dataset,
    treated_unit: object,
    t0: float,
    n_donors: int | None = None,
    scoring: str = "rmse",
) -> DonorSelectionResult:
    """Adapter: requires spec.unit, spec.time, spec.outcome; delegates to select_donors."""
    spec = dataset.spec
    missing = [
        f"spec.{name}"
        for name, value in (("unit", spec.unit), ("time", spec.time), ("outcome", spec.outcome))
        if value is None
    ]
    if missing:
        raise ValueError(f"donor selection requires unit, time and outcome roles; missing: "
                         f"{missing}")
    Y, units, times = unit_time_matrix(dataset.df, spec.unit, spec.time, spec.outcome)
    return select_donors(
        Y, units, times, treated_unit, t0, n_donors=n_donors, scoring=scoring
    )


# ---------------------------------------------------------------------------
# Abadie in-space RMSPE-ratio placebo inference (audit item 1/5 lineage)
# ---------------------------------------------------------------------------


def _rmspe_ratio(pre_rmspe: float, post_rmspe: float) -> float:
    """Post/pre RMSPE ratio; NaN on every failure path, never a fake 0.0.

    ``pre = +inf`` / ``post = +inf`` mark failed fits or an undefined
    period (the :func:`select_donors` failure policy), so the ratio is NaN
    — ``post / inf`` would fabricate 0.0. A genuinely perfect pre fit
    (``pre == 0``, ``post > 0``) is +inf; 0/0 is NaN.
    """
    if not (np.isfinite(pre_rmspe) and np.isfinite(post_rmspe)):
        return float("nan")
    if pre_rmspe == 0.0:
        return float("inf") if post_rmspe > 0.0 else float("nan")
    return float(post_rmspe / pre_rmspe)


@dataclass
class SCPlaceboReport:
    """In-space placebo test: +1-rank p-value on post/pre RMSPE ratios."""

    p_value: float  # (1 + #{placebo ratio >= treated}) / (n_used + 1); NaN if n_used < 5
    ratio_treated: float  # post_rmspe / pre_rmspe of the treated run
    ratios: np.ndarray  # (n_used,) usable placebo ratios (may include +inf), sorted descending
    placebo_units: list[object]  # aligned with `ratios`
    n_skipped: int  # undefined (NaN) ratios — failed fits or 0/0 — plus poor-fit exclusions
    extras: dict = field(default_factory=dict)


def sc_placebo_test(
    Y: np.ndarray,
    units: np.ndarray,
    times: np.ndarray,
    treated_unit: object,
    t0: float,
    n_donors: int | None = None,
    scoring: str = "rmse",
    exclude_poor_fit: float | None = None,
) -> SCPlaceboReport:
    """Abadie, Diamond & Hainmueller (2010) in-space placebo inference.

    Every complete donor candidate of the treated run is refit as
    pseudo-treated under the IDENTICAL selection rule (same ``n_donors``
    and ``scoring``); the treated unit's row is removed from every placebo
    panel, so it can never enter a placebo donor pool (its real post-period
    effect must not contaminate placebo counterfactuals). Each fit yields
    ratio = post-RMSPE / pre-RMSPE — sign-agnostic, so the test is
    two-sided by construction (audit item 5) — and the p-value is the
    +1-rank Monte Carlo form (audit item 1 lineage):

        p = (1 + #{placebo ratio >= treated ratio}) / (n_used + 1)

    Placebos with an UNDEFINED (NaN) ratio — a failed fit, or 0/0 from an
    exactly-zero pre-RMSPE with no post gap — are skipped and counted in
    ``n_skipped`` (never a fake 0.0 ratio). A zero pre-RMSPE with real post
    divergence gives ratio = +inf: a defined, maximally extreme value that
    is KEPT (counted in ``extras["n_inf_ratio"]``) — it sorts first, ties
    with an infinite treated ratio, and keeps the +1-rank p conservative.
    With ``exclude_poor_fit = m``, placebos whose pre-RMSPE exceeds
    ``m x`` the treated unit's are also dropped (Abadie's poor-pre-fit
    exclusion) and listed in ``extras["poor_fit_units"]``. Fewer than
    ``_MIN_USABLE_PLACEBOS`` (5) usable placebos — or an undefined treated
    ratio — gives ``p = NaN``, never a fake 1.0 (phase-3 policy).
    Deterministic: no rng anywhere.
    """
    if exclude_poor_fit is not None and not exclude_poor_fit > 0:
        raise ValueError(f"exclude_poor_fit must be > 0 or None, got {exclude_poor_fit}")
    treated_res = select_donors(
        Y, units, times, treated_unit, t0, n_donors=n_donors, scoring=scoring
    )
    ratio_treated = _rmspe_ratio(treated_res.pre_rmspe, treated_res.post_rmspe)

    units_arr = np.asarray(units)
    treated_unit = treated_res.treated_unit
    i_treated = int(np.flatnonzero(units_arr == treated_unit)[0])  # validated above
    Y_placebo = np.delete(np.asarray(Y, dtype=float), i_treated, axis=0)
    units_placebo = np.delete(units_arr, i_treated)

    candidates = [s.unit for s in treated_res.scores]  # every complete donor, score order
    pools: dict = {}
    pre_rmspes: dict = {}
    kept: list[tuple[object, float]] = []
    poor_fit_units: list[object] = []
    n_failed = 0
    n_zero_pre = 0
    n_inf_ratio = 0
    for u in candidates:
        res = select_donors(
            Y_placebo, units_placebo, times, u, t0, n_donors=n_donors, scoring=scoring
        )
        pools[u] = list(res.donors)
        pre_rmspes[u] = res.pre_rmspe
        ratio = _rmspe_ratio(res.pre_rmspe, res.post_rmspe)
        if np.isnan(ratio):
            # NaN is the only UNDEFINED case: pre_rmspe == 0.0 marks 0/0 (or
            # an undefined post period), anything else a failed fit. +inf — a
            # perfect pre fit with real post divergence — is a defined,
            # maximally extreme ratio and is kept (issue #15): dropping it
            # shrank the +1-rank numerator, anti-conservative.
            if res.pre_rmspe == 0.0:
                n_zero_pre += 1
            else:
                n_failed += 1
            continue
        if (
            exclude_poor_fit is not None
            and res.pre_rmspe > exclude_poor_fit * treated_res.pre_rmspe
        ):
            poor_fit_units.append(u)
            continue
        if np.isinf(ratio):
            n_inf_ratio += 1
        kept.append((u, ratio))

    raw = np.asarray([r for _, r in kept], dtype=float)
    order = np.argsort(-raw, kind="stable")
    ratios = raw[order]
    placebo_units = [kept[i][0] for i in order]
    n_used = int(ratios.size)
    n_skipped = n_failed + n_zero_pre + len(poor_fit_units)

    if n_used < _MIN_USABLE_PLACEBOS or np.isnan(ratio_treated):
        p_value = float("nan")
    else:
        p_value = float((1 + int(np.sum(ratios >= ratio_treated))) / (n_used + 1))

    extras = {
        "n_placebo_candidates": len(candidates),
        "n_used": n_used,
        "n_failed": n_failed,
        "n_zero_pre_rmspe": n_zero_pre,  # NaN ratios with pre_rmspe == 0 (0/0 or undefined post)
        "n_inf_ratio": n_inf_ratio,  # kept +inf ratios (perfect pre fit, divergent post)
        "n_poor_fit": len(poor_fit_units),
        "poor_fit_units": poor_fit_units,
        "placebo_pools": pools,
        "placebo_pre_rmspe": pre_rmspes,
        "treated_pre_rmspe": treated_res.pre_rmspe,
        "treated_post_rmspe": treated_res.post_rmspe,
        "exclude_poor_fit": exclude_poor_fit,
        "n_donors": n_donors,
        "scoring": scoring,
    }
    if "failure" in treated_res.extras:
        extras["treated_failure"] = treated_res.extras["failure"]
    return SCPlaceboReport(
        p_value=p_value,
        ratio_treated=ratio_treated,
        ratios=ratios,
        placebo_units=placebo_units,
        n_skipped=n_skipped,
        extras=extras,
    )


# ---------------------------------------------------------------------------
# any number of treated units, dates and outcomes
# ---------------------------------------------------------------------------

MAX_DONORS = 60  # a mix is chosen among the most similar ones; more would only cost time
MAX_DRIFT = 0.4  # share of the effect that a drift from before the start may explain
LEVEL = 0.90  # of the interval: with 20 units, 95% could rarely be reached
FITS = 1e4  # synthetic controls per policy, which limits the number of re-assignments


@dataclass
class SyntheticEffect:
    """What a policy did to one outcome, judged by synthetic controls."""

    effect: float = float("nan")  # mean gap of the treated units in their periods after the start
    ci: tuple[float, float] = (float("nan"), float("nan"))
    p_value: float = float("nan")  # share of assignments with a statistic at least this large
    p_corrected: float = float("nan")  # the same, against the largest statistic of all outcomes
    statistic: float = float("nan")
    misfit: float = float("nan")  # root mean square gap before the start
    n_treated: int = 0  # treated units with a synthetic control
    n_donors: int = 0  # comparison units complete enough to be in a mix
    n_placebos: int = 0  # other assignments that could be fitted
    reason: str | None = None  # why there is no effect


@dataclass
class _Series:
    """One outcome in the periods in which a treated unit is observed."""

    periods: np.ndarray
    Y: np.ndarray  # units x periods
    filled: np.ndarray  # the same with gaps bridged, for donors
    donor: np.ndarray  # complete enough to be in a mix
    who: np.ndarray  # treated units observed long enough on both sides
    start: np.ndarray  # for each of them, the first period with the policy
    span: tuple[np.ndarray, np.ndarray]  # for each, its first period and the one after its last
    alone: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))  # unit x (_measure)
    sets: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))  # set x (_measure)
    noise: float = 0.0  # squared effect that a single unit typically shows by chance


def _gap(y: np.ndarray, donors: np.ndarray, fit: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(gap per period, weight per donor): a unit minus the mix that follows it in ``fit``.

    All series are measured from their own mean in these periods, so a unit that is
    always higher or lower than the others can still be followed. A gap of the size of
    rounding errors is none.
    """
    own = y - y[fit].mean()
    rest = donors - donors[:, fit].mean(axis=1, keepdims=True)
    away = ((rest[:, fit] - own[fit]) ** 2).sum(axis=1)
    near = np.argsort(away, kind="stable")[:MAX_DONORS]
    X, w = rest[np.ix_(near, fit)], np.zeros(len(donors))
    if np.unique(np.round(away[near] / max(away[near[-1]], 1e-300), 9)).size == near.size:
        w[near] = fit_simplex_weights(own[fit], X.T).weights
    else:  # donors that look the same share their weight, or the first would get all of it
        _, first, which, n = np.unique(np.round(X / max(np.abs(X).max(), 1e-300), 9), axis=0,
                                       return_index=True, return_inverse=True, return_counts=True)
        w[near] = (fit_simplex_weights(own[fit], X[first].T).weights / n)[which.ravel()]
    gap = own - w[near] @ rest[near]
    return np.where(np.abs(gap) < 1e-8 * np.abs(rest[near]).max(), 0.0, gap), w


def _measure(gaps: np.ndarray, start: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per unit: [mean gap after the start, mean squared gap before], periods after it."""
    sides = [(g[:a][np.isfinite(g[:a])], g[a:][np.isfinite(g[a:])])
             for g, a in zip(gaps, start, strict=True)]
    each = np.array([(after.mean(), np.mean(before**2)) for before, after in sides])
    return each, np.array([after.size for _, after in sides], dtype=float)


def _overall(gaps: np.ndarray, start: np.ndarray) -> np.ndarray:
    """The same for a set of units, each counting by its periods after the start."""
    each, n = _measure(gaps, start)
    return n @ each / n.sum()


def _rank_p(value: float, others: np.ndarray) -> float:
    if np.isnan(value) or others.size < _MIN_USABLE_PLACEBOS:
        return float("nan")
    return float((1 + np.sum(others >= value * (1 - 1e-12))) / (others.size + 1))


class SyntheticControls:
    """Synthetic controls for every outcome of one policy, judged by re-assigning it.

    Every treated unit gets its own mix of untreated units; the effect is the average
    of their gaps after the start. For the p-value the same starting dates are handed
    to other sets of as many units and everything is fitted again, with all remaining
    units as donors. If the policy did nothing, the real set is just one of these, so
    the p-value has the right size for any number of treated units. The statistic,

        |average gap after| / sqrt(mean squared gap before + squared typical noise),

    has no unit. That allows one correction for all outcomes: each is compared with
    the largest value a placebo set reaches in any of them, and the smallest p-value
    stays one over the number of possible sets.

    ``outcomes`` maps names to units x periods arrays (NaN: not observed); ``first``
    holds the period in which each unit's policy starts (inf: never). With ``place`` (a
    group per unit, such as the state of a county) mixes hold units of the same place only,
    and dates are only handed to other units of it: what else happens to a place then moves
    both sides.
    """

    def __init__(
        self, outcomes: dict[str, np.ndarray], first: np.ndarray, periods: np.ndarray,
        rng: np.random.Generator, draws: int = 299, place: np.ndarray | None = None,
    ) -> None:
        self.first = np.asarray(first, dtype=float)
        self.place = np.unique(np.zeros(self.first.size) if place is None else place,
                               return_inverse=True)[1]
        self.series = {k: self._prepare(np.asarray(Y, dtype=float), np.asarray(periods, float))
                       for k, Y in outcomes.items()}
        everybody = [np.union1d(np.flatnonzero(s.donor), s.who) for s in self.series.values()]
        units = np.unique(np.concatenate(everybody)) if everybody else np.zeros(0, dtype=int)
        treated = np.isfinite(self.first[units])
        work = max(1, int(treated.sum()) * len(outcomes))
        self.sets = self._other_sets(units[treated], units[~treated], rng,
                                     int(np.clip(FITS / work, 99, draws)))
        self.effects = {k: self._estimate(s) for k, s in self.series.items()}
        self._judge()

    def _prepare(self, Y: np.ndarray, periods: np.ndarray) -> _Series:
        treated = np.flatnonzero(np.isfinite(self.first))
        used = np.isfinite(Y[treated]).any(axis=0)
        Y, periods = Y[:, used], periods[used]
        seen = np.isfinite(Y)
        donor = ((~seen).sum(axis=1) <= _holes_allowed(periods.size)) & seen.any(axis=1)
        filled = np.full(Y.shape, np.nan)
        filled[donor] = _bridged(Y[donor])
        start = np.searchsorted(periods, self.first[treated])
        long = np.array([seen[i, :a].sum() >= MIN_BEFORE and seen[i, a:].any()
                         for i, a in zip(treated, start, strict=True)], dtype=bool)
        free = np.bincount(self.place[donor & np.isinf(self.first)], minlength=self.first.size)
        several = free[self.place[treated]] > 1  # a single other unit in the same place is no mix
        long &= several | ~several.any()
        donor[treated[~long]] = False  # treated, but observed too briefly to be judged
        who = treated[long]
        donor &= np.isin(self.place, self.place[who])
        span = seen[who].argmax(axis=1), periods.size - seen[who][:, ::-1].argmax(axis=1)
        return _Series(periods, Y, filled, donor, who, start[long], span)

    def _other_sets(
        self, treated: np.ndarray, others: np.ndarray, rng: np.random.Generator, draws: int
    ) -> list[np.ndarray]:
        """Who else could have been treated: the j-th unit gets the date of the j-th treated.

        All possibilities when there are few, else random orders of all units, of which
        the first ones count.
        """
        units, k = np.sort(np.concatenate([treated, others])), treated.size
        if k == 1:
            return [np.array([i]) for i in others]
        if 1 < k <= 5 and comb(units.size, k) <= draws:
            dates, out = self.first[treated], {}
            for chosen in combinations(units.tolist(), k):
                for order in map(np.array, permutations(chosen)):
                    if (self.place[order] == self.place[treated]).all():
                        out.setdefault(frozenset(zip(order.tolist(), dates, strict=True)), order)
            out.pop(frozenset(zip(treated.tolist(), dates, strict=True)), None)
            if len(out) <= draws:
                return list(out.values())
        return [rng.permutation(units) for _ in range(draws)] if k else []

    def _stand_ins(self, s: _Series, order: np.ndarray) -> np.ndarray | None:
        """The units of one set that take the place of the treated ones in this outcome."""
        usable, who = s.donor.copy(), s.who.copy()
        usable[s.who] = True
        order, own = order[usable[order]], self.place[s.who]
        for g in np.unique(own):
            here = order[self.place[order] == g][: (own == g).sum()]
            if here.size < (own == g).sum():
                return None
            who[own == g] = here
        return who

    def _fit(
        self, s: _Series, who: np.ndarray | None, start: np.ndarray,
        span: tuple[np.ndarray, np.ndarray],
    ) -> np.ndarray | None:
        """Gaps of a set of units, each to its own mix of the units outside the set.

        One row per unit. Who stands in for a treated unit is looked at in its ``span`` only
        (one year of a programme is judged by one year), before the start as far as that
        leaves enough periods. None when a unit is not observed long enough or fewer than
        two donors remain.
        """
        if who is None:
            return None
        pool = s.donor.copy()
        pool[who] = False
        gaps = np.full((who.size, s.periods.size), np.nan)
        for j, i in enumerate(who):
            seen, a, enter, leave = np.isfinite(s.Y[i]), start[j], span[0][j], span[1][j]
            others = pool & (self.place == self.place[i])
            before = np.flatnonzero(seen[:a])
            if (before >= enter).sum() >= MIN_BEFORE:
                before = before[before >= enter]
            if others.sum() < 2 or before.size < MIN_BEFORE or not seen[a:leave].any():
                return None
            part = slice(before[0], leave)
            gaps[j, part] = _gap(s.Y[i], s.filled[others], before)[0][part]
        return gaps if np.isfinite(gaps).any(axis=1).all() else None

    def _measure_sets(
        self, s: _Series, start: np.ndarray, span: tuple[np.ndarray, np.ndarray]
    ) -> np.ndarray:
        out = np.full((len(self.sets), 2), np.nan)
        for r, order in enumerate(self.sets):
            gaps = self._fit(s, self._stand_ins(s, order), start, span)
            if gaps is not None:
                out[r] = _overall(gaps, start)
        return out

    @staticmethod
    def _statistic(m: np.ndarray, noise: float) -> np.ndarray:
        with np.errstate(divide="ignore", invalid="ignore"):
            size = np.abs(m[..., 0]) / np.sqrt(m[..., 1] + noise)
        return np.where(m[..., 0] == 0, 0.0, size)  # nothing happened, however good the fit

    def _estimate(self, s: _Series) -> SyntheticEffect:
        n_donors = int(s.donor.sum() - s.donor[s.who].sum())
        out = SyntheticEffect(n_treated=s.who.size, n_donors=n_donors)
        if not s.who.size:
            out.reason = (f"no treated unit is observed in {MIN_BEFORE} periods before the start "
                          "and at least one after it")
            return out
        gaps = self._fit(s, s.who, s.start, s.span)
        if gaps is None:
            out.reason = ("fewer than two units without the policy are observed in "
                          f"{1 - MAX_MISSING:.0%} of the periods, so there is nothing to mix")
            return out
        middle = np.array([int(np.median(s.start))])
        usual = tuple(middle + int(np.median(edge - s.start)) for edge in s.span)
        s.alone = np.full((len(s.Y), 2), np.nan)
        for i in np.flatnonzero(s.donor):
            g = self._fit(s, np.array([i]), middle, usual)
            if g is not None:
                s.alone[i] = _overall(g, middle)
        known = np.flatnonzero(np.isfinite(s.alone[:, 0]))
        s.noise = float(np.median(s.alone[known, 0] ** 2)) if known.size else float("nan")
        real = _overall(gaps, s.start)
        out.effect, out.misfit = float(real[0]), float(np.sqrt(real[1]))
        move = known[np.nanmax(s.Y[known], axis=1) > np.nanmin(s.Y[known], axis=1)]
        if move.size and np.mean((s.alone[move] == 0).all(axis=1)) > 0.5:
            out.reason = ("most units repeat each other in this outcome, so they do not show how "
                          "far a unit strays from the others by chance")
            return out
        s.sets = self._measure_sets(s, s.start, s.span)
        out.statistic = float(self._statistic(real, s.noise))
        out.n_placebos = int(np.isfinite(s.sets[:, 0]).sum())
        return out

    def _judge(self) -> None:
        tested = [(e, self._statistic(self.series[k].sets, self.series[k].noise))
                  for k, e in self.effects.items() if e.reason is None]
        largest = np.fmax.reduce([z for _, z in tested]) if tested else np.zeros(0)
        for e, z in tested:
            own = np.sort(z[~np.isnan(z)])
            e.p_value = _rank_p(e.statistic, own)
            e.p_corrected = _rank_p(e.statistic, largest[~np.isnan(largest)])
            place = int(np.ceil(LEVEL * (own.size + 1)))
            if place <= own.size and 0 < e.statistic < np.inf:
                half = own[place - 1] * abs(e.effect) / e.statistic
                e.ci = (e.effect - half, e.effect + half)
            if own.size < _MIN_USABLE_PLACEBOS:
                e.reason = (f"there are only {own.size} other ways to assign the policy to these "
                            f"units, and a placebo test needs {_MIN_USABLE_PLACEBOS}")

    # -- a closer look at one outcome ---------------------------------------------------

    def look(self, outcome: str, show: Callable[[float], str] = "{:.3g}".format) -> dict:
        """The paths a figure needs and what speaks for or against an effect that was estimated.

        ``checks`` holds (name, passed, detail); passed is None when these data cannot
        answer, and ``show`` writes a difference in the unit of the outcome. Every row of
        ``placebo_gaps`` is another set of units, treated on paper.
        """
        s, e = self.series[outcome], self.effects[outcome]
        gaps = self._fit(s, s.who, s.start, s.span)
        since = np.arange(-s.start.max(), s.periods.size - s.start.min())

        def by_time_since(gaps: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            """(average gap, units in it) by periods since each unit's own start."""
            rows = np.full((len(gaps), since.size), np.nan)
            for row, g, a in zip(rows, gaps, s.start, strict=True):
                row[s.start.max() - a :][: g.size] = g
            n = np.isfinite(rows).sum(axis=0)
            return np.where(n > 0, np.nansum(rows, axis=0) / np.maximum(n, 1), np.nan), n

        fitted = (self._fit(s, self._stand_ins(s, order), s.start, s.span)
                  for order in self.sets[:99])
        placebo = [by_time_since(g)[0] for g in fitted if g is not None]
        gap, n = by_time_since(gaps)
        seen = np.isfinite(gaps)
        count = np.where(seen.any(axis=0), seen.sum(axis=0), np.nan)
        treated = np.where(seen, s.Y[s.who], 0.0).sum(axis=0) / count
        units = s.alone.copy()
        units[s.who], n_after = _measure(gaps, s.start)
        untreated = s.donor.copy()
        untreated[s.who] = False
        weights, without, drift = self._donors(s, untreated, n_after)
        return {
            "times": s.periods, "treated": treated,
            "synthetic": treated - np.nansum(gaps, axis=0) / count,
            "comparison": s.filled[untreated].mean(axis=0),
            "dates": s.periods[s.start], "event_time": since, "gap": gap, "gap_n": n,
            "placebo_gaps": np.array(placebo), "placebo_effects": s.sets[:, 0],
            "statistic": e.statistic, "placebo_statistics": self._statistic(s.sets, s.noise),
            "unit_effects": units[:, 0], "unit_misfits": np.sqrt(units[:, 1]),
            "weights": weights,
            "checks": self._checks(s, e, units[s.who, 0], n_after, without, drift, show),
        }

    def _donors(
        self, s: _Series, pool: np.ndarray, n: np.ndarray
    ) -> tuple[np.ndarray, float, float]:
        """(average weight per unit, effect without each treated unit's main donor, what the
        drift before the start would have added after it).

        A mix hides a drift in the periods it is fitted to. For the drift, one block of early
        periods after the other is therefore left out of the fit and predicted.
        """
        weights, without, added = np.zeros(pool.size), [], []
        for i, a in zip(s.who, s.start, strict=True):
            at = np.flatnonzero(pool & (self.place == self.place[i]))
            seen, y, donors = np.flatnonzero(np.isfinite(s.Y[i])), s.Y[i], s.filled[at]
            before, after = seen[seen < a], seen[seen >= a]
            w = _gap(y, donors, before)[1]
            weights[at] += w / s.who.size
            without.append(_gap(y, np.delete(donors, np.argmax(w), 0), before)[0][after].mean())
            x, g = [], []
            for block in np.array_split(before, min(5, before.size)):
                rest = np.setdiff1d(before, block)
                x.append(block - rest.mean())
                g.append(_gap(y, donors, rest)[0][block])
            slope = np.concatenate(x) @ np.concatenate(g) / np.sum(np.concatenate(x) ** 2)
            added.append(slope * (after.mean() - before.mean()))
        return weights, float(np.average(without, weights=n)), float(np.average(added, weights=n))

    def _checks(
        self, s: _Series, e: SyntheticEffect, each: np.ndarray, n: np.ndarray, without: float,
        drift: float, show: Callable[[float], str],
    ) -> list[tuple[str, bool | None, str]]:
        def share(x: float) -> float:
            return x / e.effect if e.effect else float("nan")

        def rest(x: float, what: str) -> tuple[bool, str]:
            return bool(share(x) >= 0.5), (
                f"the change is {show(x)} instead of {show(e.effect)} without the most important "
                f"{what}")

        others = s.sets[np.isfinite(s.sets[:, 1]), 1]
        usual = float(np.sqrt(np.median(others))) if others.size else float("nan")
        close, small = e.misfit <= 2 * usual, e.misfit < abs(e.effect) / 4
        out: list[tuple[str, bool | None, str]] = [(
            "followed before", bool(close or small) if others.size else None,
            f"before the start the mix misses the treated units by {show(e.misfit)} on average; "
            f"{show(usual)} is usual among these units"
            + (", but that is little beside the change afterwards" if small and not close else ""))]
        out.append((
            "drift continued", bool(share(drift) <= MAX_DRIFT),
            "the gap was not growing like this before" if share(drift) <= MAX_DRIFT else
            f"the gap was growing before; at that pace it explains "
            f"{min(share(drift), 9.99):.0%} of this"))
        early = self._earlier(s)
        name = "nothing at an earlier date"
        if early is None:
            out.append((name, None, "too few periods before the start to pretend an earlier one"))
        else:
            gap, p, ahead = early
            fine = abs(gap) < abs(e.effect) / 4 or p > max(0.05, 1 / (e.n_placebos + 1))
            judged = f"p = {p:.2g}" if np.isfinite(p) else "too few other units to judge that"
            out.append((name, bool(fine) if np.isfinite(p) else None,
                        f"pretending that it started {ahead:.0f} periods earlier gives "
                        f"{show(gap)} for the time before it really did ({judged})"))
        out.append(("no single donor", *rest(without, "donor of each treated unit")))
        if len(each) > 1:
            left = (n @ each - n * each) / (n.sum() - n)
            least = float(left[np.argmin(left * np.sign(e.effect))])
            out.append(("no single treated unit", *rest(least, "treated unit")))
        return out

    def _earlier(self, s: _Series) -> tuple[float, float, float] | None:
        """Pretend that the policy started earlier, and stop looking when it really did.

        (average gap in between, p-value, periods in between), None when the time before
        the start is too short.
        """
        back = s.start - np.maximum(2, (s.start - s.span[0]) // 3)
        gaps = self._fit(s, s.who, back, (s.span[0], s.start))
        if gaps is None:
            return None
        early = _overall(gaps, back)
        others = self._statistic(self._measure_sets(s, back, (s.span[0], s.start)), s.noise)
        p = _rank_p(float(self._statistic(early, s.noise)), others[~np.isnan(others)])
        return float(early[0]), p, float(np.median(s.start - back))
