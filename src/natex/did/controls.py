"""Control identification for discovered DD subsets (thesis section 6.3.2, repaired).

Three control constructions for a discovered treated subset ``s_tau`` at
cutoff ``t0``. Estimation uses the FULL pre/post split at ``discovery.t0``
(pre: ``t < t0``; post: ``t >= t0``), not the scan window.

* :func:`dd_control` — standard DD control. With a unit column the missing
  outcome is imputed (Borusyak, Jaravel and Spiess): one level per unit and one
  per period, fitted on untreated records only, so a unit that enters late or
  leaves early does not shift the estimate, and a comparison unit stops serving
  once its own policy has switched. On a balanced panel this is Eq 6.18, the
  2 x 2 comparison of means. Without a unit column (repeated cross-sections)
  Eq 6.18 itself is used with the audit's typo repair: every mean divides by
  the COUNT OF RECORDS ACTUALLY SUMMED. A time with zero control records gets
  a NaN counterfactual — never 0.
* :func:`synthetic_control` — UNIT-level simplex weights (audit typo: the
  printed Eq 6.19 indexes records; weights live on units) minimizing the
  pre-period trajectory mismatch, solved exactly as non-negative least
  squares. DOCUMENTED DEVIATION from Abadie et al.: this is an
  outcome-only pre-fit — the covariate V-weight nesting of the original
  synthetic-control method is NOT implemented.
* :func:`gess_control` — Greedy Expansion Subset Search (Algorithm 9) with
  the audit item-14 repair: line 6 is **argmin** over candidate MSEs (the
  printed argmax is a typo) and the incumbent MSE initializes to +inf via
  the empty control of ``s_sup = s_tau``, so the first expansion producing
  a nonempty control always wins.

``pre_mse`` is Eq 6.17 reported as the MEAN over the DEFINED pre-period
``s_tau`` records (the printed sum assumes every record defined; the mean
keeps GESS candidates with different undefined-time counts comparable). It
is ``+inf`` when no pre-period record is defined — NEVER 0 on failure, and
``y0_hat`` is NaN wherever undefined. Records with non-finite ``y`` are
excluded from every mean and residual (they behave as absent records).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from natex.did.mdss import SubsetState
from natex.did.panel import CategoricalPanel
from natex.did.suddds import DiDDiscovery
from natex.estimate.simplex import fit_simplex_weights, weighted_counterfactual
from natex.sweep.did import _gaps as untreated_gaps
from natex.sweep.did import whole_gaps

MAX_ADDED_UNITS = 60  # units GESS tries at every step when the group is a list of units


@dataclass
class ControlResult:
    """Counterfactual construction for the ``s_tau`` records of one discovery."""

    method: str  # "dd" | "synthetic" | "gess"
    y0_hat: np.ndarray  # (n_tau,) counterfactual per s_tau record, NaN where undefined
    pre_mse: float  # Eq 6.17 over defined pre records; +inf if none; NEVER 0 on failure
    control_mask: np.ndarray | None  # (n,) records forming the control set (dd, gess)
    weights: np.ndarray | None  # per-UNIT simplex weights (synthetic; Eq 6.19 repaired)
    alpha: float | None  # fixed-effect offset (dd, gess); NaN when undefined
    extras: dict = field(default_factory=dict)


def _require_outcome(panel: CategoricalPanel) -> np.ndarray:
    if panel.y is None:
        raise ValueError(
            "control identification requires an outcome (panel.y is None); "
            "discovery upstream never needed y, estimation does"
        )
    return np.asarray(panel.y, dtype=float)


def _profile_from_discovery(panel: CategoricalPanel, discovery: DiDDiscovery) -> list[np.ndarray]:
    """Per-dimension value masks of s_tau's covariate profile.

    Dimensions absent from ``discovery.subset_values`` are unconstrained
    (all-True); constrained dimensions include exactly the decoded values
    recorded at discovery time.
    """
    included: list[np.ndarray] = []
    for j, name in enumerate(panel.dim_names):
        vals = discovery.subset_values.get(name)
        if vals is None:
            included.append(np.ones(panel.dim_sizes[j], dtype=bool))
        else:
            included.append(np.isin(np.asarray(panel.dim_values[j]), np.asarray(vals)))
    return included


def theta_is_binary(theta: np.ndarray) -> bool:
    vals = np.unique(theta[~np.isnan(theta)])
    return vals.size <= 2 and set(vals.tolist()) <= {0.0, 1.0}


def _kept_its_policy(panel: CategoricalPanel) -> np.ndarray:
    """(n,) False once the record's unit has switched a yes/no policy for good.

    A unit that adopts later is a fair comparison until it does. Policies that go
    back and forth, doses, and tables without a unit column have no such moment:
    nothing is excluded.
    """
    keep = np.ones(panel.n, dtype=bool)
    if panel.unit_name is None or not theta_is_binary(panel.theta):
        return keep
    order = np.lexsort((panel.t, panel.unit))
    unit, theta = panel.unit[order], panel.theta[order]
    turn = np.r_[False, (unit[1:] == unit[:-1]) & (theta[1:] != theta[:-1])]
    once = np.bincount(unit, weights=turn, minlength=len(panel.unit_values)) == 1
    before = np.cumsum(turn) - np.r_[0, np.cumsum(turn)][np.searchsorted(unit, unit)]
    keep[order] = ~(once[unit] & (before > 0))
    return keep


def unit_by_period(
    panel: CategoricalPanel, v: np.ndarray, inside: np.ndarray, use: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Averages of ``v`` per unit and period over the records in use, NaN where there are none.

    Returns ``(averages, counts, group, periods, row, column)``. A unit that is only partly
    inside the group counts as two rows, its treated part and the rest; ``group`` says which.
    """
    ids, row = np.unique(panel.unit[use] * 2 + inside[use], return_inverse=True)
    periods, col = np.unique(panel.t[use], return_inverse=True)
    cell, size = row * periods.size + col, ids.size * periods.size
    n = np.bincount(cell, minlength=size).reshape(ids.size, -1)
    total = np.bincount(cell, weights=v[use], minlength=size).reshape(ids.size, -1)
    average = np.where(n > 0, total / np.maximum(n, 1), np.nan)
    return average, n, ids % 2 == 1, periods, row, col


@dataclass
class UntreatedFit:
    """Unit and period levels fitted on untreated records (one row per unit and side)."""

    y0: np.ndarray  # (n,) predicted untreated outcome of every record used, NaN elsewhere
    change: np.ndarray  # per row: mean residual after T0 minus before (the gap, if treated)
    treated: np.ndarray  # per row: does it belong to s_tau?


def fit_untreated(
    panel: CategoricalPanel, y: np.ndarray, tau_mask: np.ndarray, ctrl_mask: np.ndarray, t0: float
) -> UntreatedFit:
    """What the outcome would have been: a level per unit plus a level per period.

    Before the date the group has a part in the levels of the periods, and that hides as large a
    part of what set it apart. So ``y0`` takes those levels from the others alone there.
    """
    kept = _kept_its_policy(panel)
    use = np.isfinite(y) & ((tau_mask & (kept | (panel.t >= t0))) | (ctrl_mask & kept))
    Y, n, treated, periods, row, col = unit_by_period(panel, y, tau_mask, use)
    y0, change = np.full(panel.n, np.nan), np.full(treated.size, np.nan)
    if treated.any() and not treated.all():
        first = np.where(treated, t0, np.inf)
        gap, _ = untreated_gaps(Y, n > 0, first, periods)
        y0[use] = (Y - whole_gaps(np.where(n > 0, Y, 0.0), n > 0, first, periods))[row, col]
        n = np.where(np.isfinite(gap), n, 0)
        post = periods >= t0
        sides = [(np.where(n > 0, gap, 0.0) * n)[:, s].sum(axis=1) for s in (post, ~post)]
        counts = [n[:, s].sum(axis=1) for s in (post, ~post)]
        with np.errstate(divide="ignore", invalid="ignore"):
            change = sides[0] / counts[0] - sides[1] / counts[1]
    return UntreatedFit(y0, change, treated)


def _mean_by(key: np.ndarray, size: int, v: np.ndarray, use: np.ndarray) -> np.ndarray:
    """Mean of ``v`` over the records in use, per value of ``key``; NaN where there are none."""
    n = np.bincount(key[use], minlength=size)
    total = np.bincount(key[use], weights=v[use], minlength=size)
    return np.where(n > 0, total / np.maximum(n, 1), np.nan)


def _own_level(
    panel: CategoricalPanel, v: np.ndarray, path: np.ndarray, before: np.ndarray
) -> np.ndarray:
    """(n,) how far each record's unit lies above ``path``, on average over the records ``before``.

    With a level of its own for every unit of a group, a unit that enters late or leaves
    early does not look like a movement of the group. NaN for a unit without such a record.
    """
    use = before & np.isfinite(v) & np.isfinite(path)
    return _mean_by(panel.unit, len(panel.unit_values), v - path, use)[panel.unit]


def _counterfactual(
    panel: CategoricalPanel,
    y: np.ndarray,
    tau_mask: np.ndarray,
    ctrl_mask: np.ndarray,
    t0: float,
    impute: bool = True,
) -> tuple[np.ndarray, float, float, int]:
    """Eqs 6.18/6.20 counterfactual ``(y0_hat, alpha, pre_mse, n_undefined_times)``.

    ``y0_hat`` aligns with the ``s_tau`` records in panel order. It is imputed from
    unit and period levels when the table has a unit column. ``impute=False``, for
    ranking many candidate controls, takes the control mean at each time plus the
    unit's own distance from it. Without a unit column it is ``alpha`` plus the control
    mean. All denominators are counts of records actually summed; a time with zero
    control records yields NaN — never 0.
    """
    finite = np.isfinite(y)
    _, code = np.unique(panel.t, return_inverse=True)
    n_t = int(code.max()) + 1 if code.size else 0
    ctrl = ctrl_mask & finite & _kept_its_policy(panel)

    c_cnt = np.bincount(code[ctrl], minlength=n_t).astype(float)
    c_sum = np.bincount(code[ctrl], weights=y[ctrl], minlength=n_t)
    c_mean = np.where(c_cnt > 0, c_sum / np.where(c_cnt > 0, c_cnt, 1.0), np.nan)

    pre = panel.t < t0
    tau_pre = tau_mask & pre & finite
    ctrl_pre = ctrl & pre
    if tau_pre.any() and ctrl_pre.any():
        alpha = float(y[tau_pre].mean() - y[ctrl_pre].mean())
    else:
        alpha = float("nan")

    tau_idx = np.flatnonzero(tau_mask)
    if panel.unit_name is None:
        y0_hat = alpha + c_mean[code[tau_idx]]
    elif impute:
        y0_hat = fit_untreated(panel, y, tau_mask, ctrl_mask, t0).y0[tau_idx]
    else:
        path = c_mean[code]
        y0_hat = (path + _own_level(panel, y, path, tau_pre))[tau_idx]

    tau_t_present = np.bincount(code[tau_mask], minlength=n_t) > 0
    n_undefined = int(np.count_nonzero(tau_t_present & (c_cnt == 0)))

    ok = pre[tau_idx] & finite[tau_idx] & np.isfinite(y0_hat)
    if ok.any():
        resid = y[tau_idx][ok] - y0_hat[ok]
        pre_mse = float(np.mean(resid**2))
    else:
        pre_mse = float("inf")
    return y0_hat, alpha, pre_mse, n_undefined


def dd_control(panel: CategoricalPanel, discovery: DiDDiscovery) -> ControlResult:
    """Standard DD control: control = D \\ s_tau (see the module docstring).

    Without a unit column ``y0_hat[i] = alpha + mean(y of control records at
    t_i)`` with ``alpha = mean(s_tau pre) - mean(control pre)``, every mean
    over the records actually present (Eq 6.18). Times with no control records
    are NaN and counted in ``extras["n_undefined_times"]``.
    """
    y = _require_outcome(panel)
    tau_mask = np.asarray(discovery.mask, dtype=bool)
    ctrl_mask = ~tau_mask
    y0_hat, alpha, pre_mse, n_undefined = _counterfactual(
        panel, y, tau_mask, ctrl_mask, discovery.t0
    )
    return ControlResult(
        method="dd",
        y0_hat=y0_hat,
        pre_mse=pre_mse,
        control_mask=ctrl_mask,
        weights=None,
        alpha=alpha,
        extras={
            "n_undefined_times": n_undefined,
            "n_control": int(ctrl_mask.sum()),
            "n_tau": int(tau_mask.sum()),
        },
    )


def _donor_paths(panel: CategoricalPanel, v: np.ndarray, donors: np.ndarray, fitted: np.ndarray):
    """Each donor's own mean over the times ``fitted``, and its (donors, times) path from there."""
    times, code = np.unique(panel.t, return_inverse=True)
    n_t, n_units = times.size, len(panel.unit_values)
    paths = _mean_by(panel.unit * n_t + code, n_units * n_t, v, np.isfinite(v))
    paths = paths.reshape(n_units, n_t)[donors]
    with np.errstate(invalid="ignore"):
        level = paths[:, fitted].mean(axis=1)
        return level, paths - level[:, None]


def synthetic_prediction(
    panel: CategoricalPanel, v: np.ndarray, tau_mask: np.ndarray, control: ControlResult
) -> np.ndarray:
    """Each treated unit's own level before the date plus the weighted movements of the donors.

    Every donor is measured from its own mean over the fitted pre-periods, so a group
    whose level lies outside the donors' range can still be matched on its movements.
    One value per ``s_tau`` record; NaN where donors with more than 10% of the weight
    are missing.
    """
    v, fitted = np.asarray(v, dtype=float), control.extras["fitted_times"]
    code = np.unique(panel.t, return_inverse=True)[1]
    moves = _donor_paths(panel, v, control.extras["control_units"], fitted)[1]
    path = weighted_counterfactual(moves, control.weights)[code]
    return (path + _own_level(panel, v, path, tau_mask & fitted[code]))[tau_mask]


def synthetic_control(panel: CategoricalPanel, discovery: DiDDiscovery) -> ControlResult:
    """Synthetic control: unit-level simplex weights fit on pre-period movements.

    Control units are the units with NO ``s_tau`` records whose own policy never
    switched, restricted to the DONOR POOL of units with finite-y records at
    every pre-period time where the treated subset has records (Abadie's
    balanced-donor requirement; ``extras["n_donors_dropped"]`` counts the
    exclusions). Each unit is measured from its own pre-period level, and weights
    ``w >= 0, sum(w) = 1`` minimize the squared distance between the group's
    path and the weighted donor paths over those times, solved as
    non-negative least squares (deterministic). If units join or leave the group
    before the date, their levels depend on the mix and the mix on their levels:
    the two are repeated until they agree.

    DOCUMENTED DEVIATION: outcome-only pre-fit; Abadie et al.'s covariate
    V-weights are not implemented. Missing donor cells are renormalized away
    while their weight mass is <= 0.1, beyond which the time is NaN — never 0.
    """
    y = _require_outcome(panel)
    tau_mask = np.asarray(discovery.mask, dtype=bool)
    n_tau = int(tau_mask.sum())

    is_ctrl_unit = np.ones(len(panel.unit_values), dtype=bool)
    is_ctrl_unit[np.unique(panel.unit[tau_mask | ~_kept_its_policy(panel)])] = False
    ctrl_units = np.flatnonzero(is_ctrl_unit)

    def _fail(reason: str) -> ControlResult:
        return ControlResult(
            method="synthetic",
            y0_hat=np.full(n_tau, np.nan),
            pre_mse=float("inf"),
            control_mask=None,
            weights=None,
            alpha=None,
            extras={"failure": reason, "control_units": ctrl_units, "n_tau": n_tau},
        )

    if ctrl_units.size == 0:
        return _fail("no comparison unit that kept its policy")
    times, code = np.unique(panel.t, return_inverse=True)
    before = tau_mask & np.isfinite(y) & (panel.t < discovery.t0)
    fitted = np.bincount(code[before], minlength=times.size) > 0
    if not fitted.any():
        return _fail("no pre-period times with s_tau records")
    donor_level, moves = _donor_paths(panel, y, ctrl_units, fitted)
    complete = np.isfinite(donor_level)
    n_dropped = int((~complete).sum())
    ctrl_units, donor_level, moves = ctrl_units[complete], donor_level[complete], moves[complete]
    if ctrl_units.size == 0:
        return _fail("no control unit has records at every s_tau pre-period time")

    path, own = moves.mean(axis=0), np.full(int(fitted.sum()), np.inf)
    for _ in range(20):
        level = _own_level(panel, y, path[code], before)
        last, own = own, _mean_by(code, times.size, y - level, before)[fitted]
        own = own - own.mean()
        if np.abs(own - last).max() <= 1e-6 * np.abs(own).max():
            break
        fit = fit_simplex_weights(own, moves[:, fitted].T)
        path = fit.weights @ moves
    result = ControlResult(
        method="synthetic",
        y0_hat=np.empty(0),
        pre_mse=float("inf"),
        control_mask=None,
        weights=fit.weights,
        alpha=float(np.nanmean(level[before]) - fit.weights @ donor_level),
        extras={
            "control_units": ctrl_units,
            "control_unit_values": np.asarray(panel.unit_values)[ctrl_units],
            "fitted_times": fitted,
            "n_donors_dropped": n_dropped,
            "n_common_pre_times": int(fitted.sum()),
            "converged": fit.converged,
            "fit_sse": fit.sse,  # de-normalized back to y units
            "note": "outcome-only pre-fit; Abadie covariate V-weights not implemented",
        },
    )
    result.y0_hat = synthetic_prediction(panel, y, tau_mask, result)
    there = code[tau_mask]
    result.extras["n_undefined_times"] = int(
        np.setdiff1d(there, there[np.isfinite(result.y0_hat)]).size
    )
    resid = (y[tau_mask] - result.y0_hat)[panel.t[tau_mask] < discovery.t0]
    if np.isfinite(resid).any():
        result.pre_mse = float(np.nanmean(resid**2))
    return result


def gess_control(
    panel: CategoricalPanel, discovery: DiDDiscovery, full_dimension: bool = False
) -> ControlResult:
    """Greedy Expansion Subset Search (Algorithm 9, audit item 14 repaired).

    Starting from ``s_sup = s_tau`` (empty control, MSE = +inf), each step
    evaluates every monotone profile expansion — one covariate VALUE added
    along a constrained dimension (default), or one whole DIMENSION relaxed
    to all-True (``full_dimension=True``, Eq 6.21) — scores each candidate
    by the Eq 6.20/6.17 control MSE of ``s_c = s_sup' \\ s_tau`` (count-
    corrected denominators, alpha offset as in :func:`dd_control`), and
    takes the **argmin** (the printed argmax is a typo). It stops when no
    candidate strictly lowers the MSE; termination is bounded by the total
    value count because accepted masks grow monotonically.

    Estimability guard (issue #22): a candidate whose control set cannot
    produce ANY usable post counterfactual (no post-period ``s_tau`` record
    with finite ``y`` and finite ``y0_hat``) is a failure and scores +inf —
    a perfect pre fit from a sparse control with zero post records must
    never beat a complete control. When no candidate has post support GESS
    honestly returns the empty control (``tau = NaN`` downstream). Partial
    post coverage remains legitimate on unbalanced panels and is reported
    via ``extras["n_undefined_times"]``.

    ``extras["mse_trace"]`` holds the incumbent MSE at initialization and
    after each accepted expansion (monotone nonincreasing);
    ``extras["expansions"]`` lists the accepted ``{"dim", "value"}`` steps
    (``value=None`` for a whole-dimension relaxation); ``extras["profile"]``
    is the final decoded ``s_sup`` profile (all-True dims omitted).

    A group that is a list of units is widened by whole units. With more than
    ``MAX_ADDED_UNITS`` of them to try at every step the control stays empty and
    ``extras["failure"]`` says so; synthetic control is the tool for that case.
    """
    y = _require_outcome(panel)
    tau_mask = np.asarray(discovery.mask, dtype=bool)
    included = _profile_from_discovery(panel, discovery)
    others = len(panel.unit_values) - np.unique(panel.unit[tau_mask]).size
    if panel.unit_name in discovery.subset_values and others > MAX_ADDED_UNITS:
        return ControlResult(
            method="gess", y0_hat=np.full(int(tau_mask.sum()), np.nan), pre_mse=float("inf"),
            control_mask=np.zeros(panel.n, dtype=bool), weights=None, alpha=float("nan"),
            extras={
                "failure": f"{others} units could be added one by one, which takes too long; "
                           "see the synthetic control",
                "mse_trace": [], "expansions": [], "profile": dict(discovery.subset_values),
                "n_control": 0, "n_tau": int(tau_mask.sum()),
            },
        )
    tau_idx = np.flatnonzero(tau_mask)
    post_tau = panel.t[tau_idx] >= discovery.t0
    finite_tau = np.isfinite(y[tau_idx])

    def evaluate(inc: list[np.ndarray]) -> tuple[float, tuple]:
        ctrl = panel.subset_mask(inc) & ~tau_mask
        y0_hat, alpha, pre_mse, n_undefined = _counterfactual(
            panel, y, tau_mask, ctrl, discovery.t0, impute=False
        )
        if post_tau.any() and not (post_tau & finite_tau & np.isfinite(y0_hat)).any():
            # Issue #22: no usable post counterfactual -> failure = +inf.
            pre_mse = float("inf")
        return pre_mse, (y0_hat, alpha, ctrl, n_undefined)

    best_mse, best_eval = evaluate(included)  # s_sup = s_tau -> empty control -> +inf
    mse_trace = [best_mse]
    expansions: list[dict] = []

    while True:
        candidates: list[tuple[int, int | None, list[np.ndarray]]] = []
        for j in range(panel.m):
            if included[j].all():
                continue  # unconstrained dim: nothing to add
            if full_dimension:
                cand = [m.copy() for m in included]
                cand[j][:] = True
                candidates.append((j, None, cand))
            else:
                for k in np.flatnonzero(~included[j]):
                    cand = [m.copy() for m in included]
                    cand[j][k] = True
                    candidates.append((j, int(k), cand))
        if not candidates:
            break

        evals = [evaluate(cand) for _, _, cand in candidates]
        # Audit item 14: argmin (the thesis prints argmax on line 6 — the
        # regression-tested bug); +inf failures are never selected over a
        # finite MSE, and NaN never appears (failures are +inf by policy).
        i_best = int(np.argmin([mse for mse, _ in evals]))
        if not evals[i_best][0] < best_mse:  # no strict improvement -> stop
            break
        j, k, cand = candidates[i_best]
        included = cand
        best_mse, best_eval = evals[i_best]
        mse_trace.append(best_mse)
        expansions.append(
            {
                "dim": panel.dim_names[j],
                # tolist() (not .item()): object-dtype dim_values (string dims
                # via pd.factorize) hold plain Python scalars with no .item().
                "value": None if k is None else np.asarray(panel.dim_values[j]).tolist()[k],
            }
        )

    y0_hat, alpha, ctrl_mask, n_undefined = best_eval
    if ctrl_mask.any():
        y0_hat, alpha, best_mse, n_undefined = _counterfactual(
            panel, y, tau_mask, ctrl_mask, discovery.t0
        )
    return ControlResult(
        method="gess",
        y0_hat=y0_hat,
        pre_mse=best_mse,
        control_mask=ctrl_mask,
        weights=None,
        alpha=alpha,
        extras={
            "mse_trace": mse_trace,
            "expansions": expansions,
            "profile": SubsetState(included).values(panel),
            "n_undefined_times": n_undefined,
            "n_control": int(ctrl_mask.sum()),
            "n_tau": int(tau_mask.sum()),
            "full_dimension": full_dimension,
        },
    )
