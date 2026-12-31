"""SuDDDS driver: heterogeneous RDiT search (thesis Algorithms 6-7, repaired).

Algorithm 6 alternates two conditional optimizations — T0 given the subset
(Algorithm 7, exhaustive over unique in-subset times) and the subset given T0
(Algorithm 8, :func:`natex.did.mdss.mdss_optimize`) — restarted ``restarts``
times per window width W. Audit repairs (docs/math_audit_final.md):

* **Item 11** — a single global incumbent ``(s*, T0*, W*, llr*)`` is kept
  across ALL windows and restarts; every restart's converged local optimum is
  recorded, deduped on ``(mask bytes, t0)`` and ranked by LLR, so
  ``discoveries[0]`` is the global incumbent, never the last window's best.
* **Item 12** — Algorithm 7 requires a minimum two-sided support: a cutoff
  candidate qualifies only with ``>= min_side`` in-subset records on EACH
  side inside the window; :func:`optimize_t0` returns ``None`` when no
  candidate qualifies (the caller keeps its incumbent — never a silent
  empty-side score).
* **Difference in differences** — the single-Delta statistic compares the
  group's jump with the jump of everybody else at the same date
  (:func:`natex.did.statistics.split_llr`), so a change that all units share
  is no discovery and a group without a comparison group cannot win. Group and
  complement score the same; the reported group is the one whose policy moved
  more (:func:`_own_moves`).
* **How a group may be named** — by attributes that never change (region =
  north) or unit by unit. Both are searched; a group pays the logarithm of the
  number of groups of its size (``llr`` is net of it), so naming ten units
  needs more evidence than naming one region. Sets of units, and grids of at
  most ``_MAX_SETS`` attribute sets, are searched exhaustively at every date
  and window: the answer does not depend on random restarts.
* **Item 19** — the observation model matches the treatment's type:
  ``model="auto"`` selects Bernoulli iff theta is binary in {0, 1};
  ``model="normal"`` remains forceable (thesis parity). The Bernoulli model
  orders MDSS priorities via working residuals (documented heuristic) while
  every LLR evaluation stays exact-Bernoulli.

The W grid is an unreported thesis hyperparameter (design spec section 10):
:func:`default_windows` derives a documented data-driven grid.

Discovery never reads the outcome ``y`` — this module touches only
``panel.codes``, ``panel.t``, ``panel.theta``, ``panel.unit`` and
``panel.profile_id``. NaN evaluator columns are never treated as 0.0 — a
failed candidate is simply never selected.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from scipy.special import gammaln

from natex.data.spec import Dataset
from natex.did.background import DiDBackground, fit_did_background
from natex.did.mdss import (
    Evaluator,
    SingleDeltaPriority,
    SubsetState,
    _nonempty_value_subsets,
    mdss_optimize,
)
from natex.did.panel import CategoricalPanel, build_panel
from natex.did.statistics import (
    WindowStats,
    bernoulli_window_llr_masks,
    double_beta_llr_masks,
    double_beta_q,
    single_delta_stats,
    split_llr,
    window_stats,
    working_residuals,
)

MakeEvaluator = Callable[[float], tuple]
"""T0 -> (Evaluator, WindowStats, ...): a model-bound evaluator at cutoff T0.

Only the first two elements are read by :func:`optimize_t0`; the internal
factory appends the MDSS priority stats as a third element.
"""

_MODELS = ("auto", "normal", "bernoulli")
_METHODS = ("greedy", "wcc", "single_delta")


def resolve_default_model(model: str, method: str) -> str:
    """Resolve the DEFAULT ``model='auto'`` under ``method='single_delta'``.

    Audit 19's Bernoulli auto-matching conflicts with single_delta's Gaussian
    profile GLR on binary treatments: left unresolved, the default
    method/model combination fails every binary-treatment did config (dogfood
    finding, 405a7ae). Both entry points — :func:`natex.discover` and the CLI
    ``discover --design did`` branch — call this so they cannot drift. An
    explicit ``model='bernoulli'`` is returned unchanged and still raises
    inside :func:`suddds_scan`.
    """
    if method == "single_delta" and model == "auto":
        return "normal"
    return model


_MAX_ALTERNATIONS = 20
_TOL = 1e-12
_MAX_INIT_REDRAWS = 100
_MAX_SETS = 4096  # attribute grids with at most this many groups are enumerated


@dataclass
class DiDDiscovery:
    """One converged RDiT local optimum ``(s_tau, T0, W)`` with its LLR."""

    subset_values: dict[str, list]  # dim -> included decoded values (unconstrained dims omitted)
    mask: np.ndarray  # (n,) record membership of s_tau
    t0: float
    window: float
    llr: float  # log-likelihood ratio minus the cost of naming the group
    model: str  # "normal" | "bernoulli"
    method: str  # "greedy" | "wcc" | "single_delta"
    p_value: float | None = None
    extras: dict = field(default_factory=dict)  # e.g. delta_hat, q1, q2, restart index


@dataclass
class SuDDDSResult:
    """Deduped, LLR-ranked discoveries; ``discoveries[0]`` is the global incumbent.

    The trailing fields record the RESOLVED search configuration actually used
    (issue #13) so validation replicas can search the same space the observed
    max-LLR came from. When :func:`suddds_scan` received a caller-built
    ``panel``, ``bins``/``dims`` record the call's arguments — they never
    reached :func:`natex.did.panel.build_panel` and must describe how that
    panel was coded (every in-repo caller passes consistent values).
    """

    discoveries: list[DiDDiscovery]
    model: str
    method: str
    windows: tuple[float, ...]
    restarts: int
    bins: int = 4
    degree: int = 1
    dims: list[str] | None = None
    min_side: int = 3
    n_rho: int = 10
    exhaustive_max_values: int = 12

    def top(self, m: int) -> list[DiDDiscovery]:
        return self.discoveries[:m]


def default_windows(t: np.ndarray) -> tuple[float, ...]:
    """Data-driven W grid (the thesis never reports one — spec section 10 risk).

    With ``span = t.max() - t.min()`` and ``step`` = median diff of unique
    times, the grid is ``(span/8, span/4, span/2)`` snapped UP to multiples of
    ``step``, deduped, each ``>= 2 * step`` (a window narrower than two time
    steps cannot hold records on both sides of a cutoff).
    """
    t = np.asarray(t, dtype=float)
    u = np.unique(t)
    if u.size < 2:
        raise ValueError("default_windows requires >= 2 distinct time points")
    span = float(u[-1] - u[0])
    step = float(np.median(np.diff(u)))
    grid: list[float] = []
    for frac in (0.125, 0.25, 0.5):
        w = max(span * frac, 2.0 * step)
        w = float(np.ceil(w / step - 1e-9) * step)  # snap up to a multiple of step
        grid.append(w)
    return tuple(dict.fromkeys(grid))


def optimize_t0(
    make_evaluator: MakeEvaluator,
    t: np.ndarray,
    mask: np.ndarray,
    W: float,
    min_side: int = 3,
) -> tuple[float, float] | None:
    """Algorithm 7 with the audit-12 repair: exhaustive T0 over in-subset times.

    Candidates are the unique times of the current subset. A candidate
    qualifies only with ``>= min_side`` in-subset records on EACH side inside
    the window (``[T0-W, T0)`` pre / ``[T0, T0+W)`` post). Returns the
    ``(T0, llr)`` argmax over qualifying candidates — ties keep the earliest
    T0 — or ``None`` when no candidate qualifies (the caller keeps its
    incumbent; an empty side is never scored). NaN evaluations are treated as
    failures and never selected.
    """
    if min_side < 1:
        raise ValueError(f"min_side must be >= 1, got {min_side}")
    t = np.asarray(t, dtype=float)
    mask = np.asarray(mask, dtype=bool)
    best: tuple[float, float] | None = None
    for T0 in np.unique(t[mask]):
        out = make_evaluator(float(T0))
        evaluator, ws = out[0], out[1]
        if int(np.count_nonzero(mask & ws.g0)) < min_side:
            continue
        if int(np.count_nonzero(mask & ws.g1)) < min_side:
            continue
        llr = float(np.asarray(evaluator(mask[:, None]), dtype=float)[0])
        if np.isnan(llr):
            continue  # failed evaluation: never selected, never 0.0
        if best is None or llr > best[1]:
            best = (float(T0), llr)
    return best


def _evaluator_factory(
    panel: CategoricalPanel, background: DiDBackground, model: str, method: str, W: float
) -> MakeEvaluator:
    """T0 -> (evaluator, window stats, mdss priority stats) for the bound model."""
    if model == "bernoulli":
        # Working residuals order priorities ONLY; evaluation stays exact-Bernoulli.
        r, sigma2 = working_residuals(panel.theta, background.fitted)
    else:
        assert background.r is not None and background.sigma2 is not None
        r, sigma2 = background.r, background.sigma2
    n_profiles = int(panel.profile_id.max()) + 1

    def make(T0: float) -> tuple[Evaluator, WindowStats, object]:
        ws = window_stats(panel.t, r, sigma2, T0, W)
        if method == "single_delta":
            prio = SingleDeltaPriority.from_window_stats(
                ws, panel.profile_id, n_profiles=n_profiles
            )

            C_all, B_all = float(prio.C_tilde.sum()), float(prio.B_tilde.sum())

            def ev_sd(M: np.ndarray) -> np.ndarray:
                Mt = np.asarray(M, dtype=bool).T.astype(float)
                return split_llr(Mt @ prio.c_rec, Mt @ prio.b_rec, C_all, B_all)

            return ev_sd, ws, prio
        if model == "bernoulli":

            def ev_bern(M: np.ndarray) -> np.ndarray:
                return bernoulli_window_llr_masks(panel.theta, background.eta, ws, M)

            return ev_bern, ws, ws

        def ev_db(M: np.ndarray) -> np.ndarray:
            return double_beta_llr_masks(ws, M)

        return ev_db, ws, ws

    return make


def _random_init(panel: CategoricalPanel, rng: np.random.Generator) -> SubsetState:
    """Per-dimension i.i.d. Bernoulli(1/2) value masks, redrawn until nonempty."""
    for _ in range(_MAX_INIT_REDRAWS):
        included = [rng.random(k) < 0.5 for k in panel.dim_sizes]
        if panel.subset_mask(included).any():
            return SubsetState(included=included)
    # Vanishingly unlikely with any usable panel; fall back to s = D (deterministic).
    return SubsetState(included=[np.ones(k, dtype=bool) for k in panel.dim_sizes])


def _alternate(
    panel: CategoricalPanel,
    factory: MakeEvaluator,
    method: str,
    state: SubsetState,
    W: float,
    rng: np.random.Generator,
    min_side: int,
    n_rho: int,
    exhaustive_max_values: int,
) -> tuple[SubsetState, float, float] | None:
    """One Algorithm 6 restart: alternate Alg 7 / Alg 8 until the LLR stalls.

    Returns the best consistent ``(state, t0, llr)`` seen in this restart, or
    ``None`` when no cutoff ever qualified (audit 12: the restart contributes
    nothing rather than scoring an empty side).
    """
    best: tuple[SubsetState, float, float] | None = None
    prev_llr = -np.inf
    for _ in range(_MAX_ALTERNATIONS):
        res = optimize_t0(factory, panel.t, state.mask(panel), W, min_side=min_side)
        if res is None:
            break  # keep the incumbent `best` — never an empty-side score
        t0, _llr_t0 = res
        evaluator, _ws, prio_stats = factory(t0)
        state, llr = mdss_optimize(
            panel,
            evaluator,
            method,
            prio_stats,
            rng,
            init=state,
            n_rho=n_rho,
            exhaustive_max_values=exhaustive_max_values,
        )
        if best is None or llr > best[2]:
            best = (state, t0, llr)
        if llr <= prev_llr + _TOL:
            break
        prev_llr = llr
    return best


def _discovery_extras(
    factory: MakeEvaluator, method: str, model: str, mask: np.ndarray, t0: float
) -> dict:
    """Model-specific diagnostics for one discovery (NaN on failure, never 0.0)."""
    _ev, ws, prio = factory(t0)
    extras: dict = {}
    if method == "single_delta":
        assert isinstance(prio, SingleDeltaPriority)
        c, b = float(prio.c_rec[mask].sum()), float(prio.b_rec[mask].sum())
        c_rest, b_rest = float(prio.C_tilde.sum()) - c, float(prio.B_tilde.sum()) - b
        # the sides are coded +1 / -1, so a jump is twice its coefficient
        extras["delta_hat"] = (
            2.0 * (c / b - c_rest / b_rest) if b > 0.0 and b_rest > 0.0 else float("nan")
        )
    elif model == "normal":
        q1, q2 = double_beta_q(ws, mask[:, None])
        extras["q1"] = float(q1[0])
        extras["q2"] = float(q2[0])
    return extras


def _log_choose(n: np.ndarray | int, k: np.ndarray | int) -> np.ndarray:
    n, k = np.asarray(n, dtype=float), np.asarray(k, dtype=float)
    return gammaln(n + 1.0) - gammaln(k + 1.0) - gammaln(n - k + 1.0)


def _naming_cost(included: list[np.ndarray]) -> float:
    """Log of how many groups of this size the constrained dimensions could form."""
    return float(sum(_log_choose(inc.size, inc.sum()) for inc in included))


def _levels(panel: CategoricalPanel) -> list[CategoricalPanel]:
    """The ways to name a group: by lasting attributes, by names of units, or unit by unit."""
    if panel.unit_name not in panel.dim_names or panel.m < 2:
        return [panel]
    unit = panel.dim_names.index(panel.unit_name)
    names = [j for j, k in enumerate(panel.dim_sizes) if j != unit and k > panel.unit_values.size / 2]
    shared = [j for j in range(panel.m) if j not in (unit, *names)]
    return [panel.select(dims) for dims in (shared, *([j] for j in names), [unit]) if dims]


def _own_policy(panel: CategoricalPanel) -> np.ndarray:
    """The policy without the drift it has everywhere (the typical step per time unit).

    A jump is one step among many, so the median step does not see it, whatever
    share of the units has one. A fitted trend would absorb part of the jump.
    """
    order = np.lexsort((panel.t, panel.unit))
    dt = np.diff(panel.t[order])
    ok = (np.diff(panel.unit[order]) == 0) & (dt > 0)
    if not ok.any():
        return panel.theta
    return panel.theta - float(np.median(np.diff(panel.theta[order])[ok] / dt[ok])) * panel.t


@dataclass
class _Groups:
    """Every group that one level can name, as sets of profiles (exact search)."""

    included: list[list[np.ndarray]]  # per group: the value masks
    member: np.ndarray  # (S, P) bool
    cost: np.ndarray  # (S,)

    @classmethod
    def enumerate(cls, panel: CategoricalPanel) -> _Groups | None:
        """All conjunctions of value sets, or None when there are too many."""
        if panel.m == 0 or np.prod([2.0 ** min(k, 99) - 1.0 for k in panel.dim_sizes]) > _MAX_SETS:
            return None
        first = np.unique(panel.profile_id, return_index=True)[1]
        sets = [_nonempty_value_subsets(k) for k in panel.dim_sizes]
        picks = np.stack([g.ravel() for g in np.meshgrid(
            *(np.arange(len(v)) for v in sets), indexing="ij")], axis=1)
        member = np.ones((picks.shape[0], first.size), dtype=bool)
        for j, v in enumerate(sets):
            member &= v[picks[:, j]][:, panel.codes[first, j]]
        included = [[v[i] for v, i in zip(sets, row, strict=True)] for row in picks]
        return cls(included, member, np.array([_naming_cost(inc) for inc in included]))


def _exact_search(
    panel: CategoricalPanel, factory: MakeEvaluator, own: np.ndarray, sigma2: np.ndarray,
    W: float, min_side: int, groups: _Groups | None,
) -> list[tuple[float, SubsetState, float]]:
    """The best group at every date: ``(net llr, state, t0)``, no random restarts.

    ``groups=None`` stands for all sets of values of a single dimension. The best
    one is then a prefix of the values ordered by their own jump, because splitting
    numbers into two clusters never takes one out of the middle.
    """
    pid = panel.profile_id
    out = []
    for T0 in np.unique(panel.t)[1:]:
        _ev, ws, prio = factory(float(T0))
        C, B = prio.C_tilde, prio.B_tilde
        seen = np.flatnonzero(B > 0.0)
        if seen.size < 2:
            continue
        move = single_delta_stats(window_stats(panel.t, own, sigma2, T0, W), pid, C.size)[0]
        rows = [np.bincount(pid[g], minlength=C.size) for g in (ws.g0, ws.g1)]
        if groups is None:
            order = seen[np.argsort(C[seen] / B[seen], kind="stable")]
            total = [x[order].sum() for x in (C, B, move, *rows)]
            c, b, mv, n0, n1 = (np.cumsum(x[order])[:-1] for x in (C, B, move, *rows))
        else:
            total = [x[seen].sum() for x in (C, B, move, *rows)]
            c, b, mv, n0, n1 = (groups.member[:, seen] @ x[seen] for x in (C, B, move, *rows))
            cost = groups.cost
        llr = split_llr(c, b, total[0], total[1])
        with np.errstate(divide="ignore", invalid="ignore"):
            moved, rest = np.abs(mv / b), np.abs((total[2] - mv) / (total[1] - b))
        fits = (np.minimum(n0, n1) >= min_side) & (llr > 0.0)
        if groups is None:  # either end of the order may be the treated one
            flip = rest > moved
            fits = (llr > 0.0) & np.where(
                flip, np.minimum(total[3] - n0, total[4] - n1) >= min_side, fits)
            size = np.arange(1, order.size)  # units not seen on both sides belong to neither end
            cost = _log_choose(panel.dim_sizes[0], np.where(flip, order.size - size, size))
        else:
            fits &= moved >= rest
        if not fits.any():
            continue
        best = int(np.argmax(np.where(fits, llr - cost, -np.inf)))
        if groups is None:
            inc = np.zeros(panel.dim_sizes[0], dtype=bool)
            named = order[best + 1:] if flip[best] else order[: best + 1]
            inc[panel.codes[np.unique(pid, return_index=True)[1][named], 0]] = True
            state = SubsetState(included=[inc])
        else:
            state = SubsetState(included=groups.included[best])
        out.append((float(llr[best] - cost[best]), state, float(T0)))
    return out


def _own_moves(
    panel: CategoricalPanel, own: np.ndarray, mask: np.ndarray, T0: float, W: float
) -> tuple[float, float]:
    """How far the policy moved at ``T0`` in the group and in everybody else."""
    out = []
    for side in (mask, ~mask):
        pre = side & (panel.t >= T0 - W) & (panel.t < T0)
        post = side & (panel.t >= T0) & (panel.t < T0 + W)
        both = pre.any() and post.any()
        out.append(abs(float(own[post].mean() - own[pre].mean())) if both else float("nan"))
    return out[0], out[1]


def suddds_scan(
    dataset: Dataset,
    windows: tuple[float, ...] | None = None,
    restarts: int = 8,
    model: str = "auto",
    method: str = "single_delta",
    bins: int = 4,
    degree: int = 1,
    dims: list[str] | None = None,
    rng: np.random.Generator | None = None,
    min_side: int = 3,
    n_rho: int = 10,
    exhaustive_max_values: int = 12,
    panel: CategoricalPanel | None = None,
    background: DiDBackground | None = None,
) -> SuDDDSResult:
    """Repaired Algorithm 6: heterogeneous RDiT search over (s, T0, W).

    Outer loop over ``windows`` (``None`` -> :func:`default_windows`) and over
    the ways to name a group (:func:`_levels`). With ``method="single_delta"``
    sets of units and small attribute grids are searched exhaustively at every
    date. Larger grids and the other methods use ``restarts`` restarts —
    restart 0 initializes ``s = D`` (thesis practice), later restarts draw each
    dimension's value mask i.i.d. Bernoulli(1/2) from ``rng``, redrawing until
    the record mask is nonempty — and each restart alternates
    :func:`optimize_t0` (Alg 7) and :func:`natex.did.mdss.mdss_optimize`
    (Alg 8) until the LLR stops improving (> 1e-12) or 20 alternations.

    Every optimum with a comparison group whose own policy moved less is
    recorded, deduped on ``(mask bytes, t0)`` keeping the max LLR, and ranked
    by LLR descending — ``discoveries[0]`` is the global incumbent across all
    windows, levels and restarts (audit 11). No discovery is a possible answer.

    ``method="single_delta"`` requires the normal model (the profile GLR is a
    Gaussian statistic); ``model="auto"`` follows audit 19 (Bernoulli iff
    binary theta, ``"normal"`` forceable for thesis parity). ``panel`` /
    ``background`` accept precomputed inputs (validation replicas refit their
    own). The scan never touches the outcome ``y``.
    """
    if rng is None:
        raise ValueError("rng is required: pass one numpy Generator through every stochastic call")
    if not isinstance(rng, np.random.Generator):
        raise TypeError(f"rng must be a numpy Generator, got {type(rng).__name__}")
    if model not in _MODELS:
        raise ValueError(f"model must be one of {_MODELS}, got {model!r}")
    if method not in _METHODS:
        raise ValueError(f"method must be one of {_METHODS}, got {method!r}")
    if restarts < 1:
        raise ValueError(f"restarts must be >= 1, got {restarts}")

    if panel is None:
        panel = build_panel(dataset, dims=dims, bins=bins)
    theta_vals = np.unique(panel.theta[~np.isnan(panel.theta)])
    theta_binary = theta_vals.size <= 2 and set(theta_vals.tolist()) <= {0.0, 1.0}
    if model == "bernoulli" and not theta_binary:
        raise ValueError("model='bernoulli' requires binary theta in {0, 1} (audit item 19)")
    if background is None:
        background = fit_did_background(panel, model=model, degree=degree)
    if background.fitted.shape[0] != panel.n:
        raise ValueError(
            f"background was fitted on {background.fitted.shape[0]} records, panel has {panel.n}"
        )
    resolved_model = background.kind
    if model != "auto" and model != resolved_model:
        raise ValueError(f"model={model!r} conflicts with background kind {resolved_model!r}")
    if method == "single_delta" and resolved_model != "normal":
        raise ValueError(
            "method='single_delta' requires model='normal' (the profile GLR is a Gaussian "
            "statistic); force model='normal' for the thesis-parity path"
        )

    if windows is None:
        windows = default_windows(panel.t)
    windows = tuple(float(W) for W in windows)
    if len(windows) == 0:
        raise ValueError("windows must be nonempty")
    for W in windows:
        if not np.isfinite(W) or W <= 0.0:
            raise ValueError(f"every window must be a finite positive width, got {W}")

    own = _own_policy(panel)
    sigma2 = background.sigma2 if background.sigma2 is not None else np.ones(panel.n)
    # (net llr, mask, state, level, t0, W, extras) of every optimum (audit item 11)
    records: list[tuple[float, np.ndarray, SubsetState, CategoricalPanel, float, float, dict]] = []
    for level in _levels(panel):
        groups = _Groups.enumerate(level) if method == "single_delta" and level.m > 1 else None
        exact = method == "single_delta" and (level.m == 1 or groups is not None)
        for W in windows:
            factory = _evaluator_factory(level, background, resolved_model, method, W)
            found: list[tuple[float, SubsetState, float, dict]] = []
            if exact:
                found = [(llr, state, t0, {}) for llr, state, t0 in _exact_search(
                    level, factory, own, sigma2, W, min_side, groups)]
            for restart in range(0 if exact else restarts):
                state = (
                    SubsetState(included=[np.ones(k, dtype=bool) for k in level.dim_sizes])
                    if restart == 0 else _random_init(level, rng)
                )
                local = _alternate(
                    level, factory, method, state, W, rng, min_side, n_rho, exhaustive_max_values
                )
                if local is None:
                    continue  # no qualifying cutoff in this restart (audit 12)
                state, t0, llr = local
                moved, rest = _own_moves(level, own, state.mask(level), t0, W)
                if moved >= rest and llr > 0.0:  # False without a comparison group (NaN)
                    cost = _naming_cost(state.included)
                    found.append((llr - cost, state, t0, {"restart": restart}))
            for llr, state, t0, extras in found:
                mask = state.mask(level)
                extras |= _discovery_extras(factory, method, resolved_model, mask, t0)
                records.append((llr, mask, state, level, t0, W, extras))

    # Dedup identical (mask bytes, t0) keeping the max LLR, then rank.
    best_by_key: dict[tuple[bytes, float], tuple] = {}
    for rec in records:
        key = (rec[1].tobytes(), rec[4])
        if key not in best_by_key or rec[0] > best_by_key[key][0]:
            best_by_key[key] = rec
    ranked = sorted(best_by_key.values(), key=lambda rec: (-rec[0], rec[4], rec[1].tobytes()))
    discoveries = [
        DiDDiscovery(
            subset_values=state.values(level),
            mask=mask,
            t0=t0,
            window=W,
            llr=llr,
            model=resolved_model,
            method=method,
            extras=extras,
        )
        for llr, mask, state, level, t0, W, extras in ranked
    ]
    return SuDDDSResult(
        discoveries=discoveries,
        model=resolved_model,
        method=method,
        windows=windows,
        restarts=restarts,
        bins=bins,
        degree=degree,
        dims=dims,
        min_side=min_side,
        n_rho=n_rho,
        exhaustive_max_values=exhaustive_max_values,
    )
