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
  more by itself (:class:`Sides`). Whether that is clear is another question
  (:func:`natex.validate.panel.side_test`).
* **How a group may be named** — by attributes that never change (region =
  north) or unit by unit. Both are searched; a group pays the logarithm of the
  number of groups of its size, and for the choice among several attributes
  (``llr`` is net of both, :func:`_naming_cost`), so naming ten units needs
  more evidence than naming one region. Units that are fewer than the attribute
  values it takes to describe them go by their own names (:func:`_name`). With
  the single-Delta statistic the search needs no random restarts, as long as it
  is affordable: every set of values of the smaller columns is tried, and those
  of the largest one in the order of their own jump (:class:`_Groups`). When
  the columns can describe too many groups for that, the same is done with
  fewer columns at a time, and restarts look for the rest. The result then says
  that it is not ``complete``, and why (``notes``).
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

from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from itertools import combinations
from math import comb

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
from natex.did.panel import FOLLOWED, CategoricalPanel, build_panel, left_out_notes
from natex.did.statistics import (
    WindowStats,
    bernoulli_window_llr_masks,
    double_beta_llr_masks,
    double_beta_q,
    split_llr,
    window_stats,
    working_residuals,
)
from natex.words import all_of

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
_MAX_SETS = 4096  # attribute grids with at most this many groups are scored one by one
_MAX_RUNS = 8e6  # larger ones in runs along one dimension, up to so many in all dates and windows
_LEVEL_RUNS = 6000.0  # as many take the time that any set of columns costs at a date


@dataclass
class DiDDiscovery:
    """One converged RDiT local optimum ``(s_tau, T0, W)`` with its LLR."""

    subset_values: dict[str, list]  # dim -> included decoded values (unconstrained dims omitted)
    mask: np.ndarray  # (n,) record membership of s_tau
    t0: float
    window: float
    llr: float  # log-likelihood ratio minus the cost of the cheapest way to name the group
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
    complete: bool = True  # every group that the columns can describe was tried at every date
    notes: list[str] = field(default_factory=list)  # what the search left out, in words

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
        raise ValueError("there is only one period, so nothing has a before and an after")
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

    Returns the best consistent ``(state, t0, net llr)`` seen in this restart, or
    ``None`` when no cutoff ever qualified (audit 12: the restart contributes
    nothing rather than scoring an empty side).
    """
    # Net of the naming cost while it climbs. The double-beta scores do not compare with the
    # rest: they would climb to the whole table, which costs nothing, and pay in the end.
    net = method == "single_delta"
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
            cost=_log_choose if net else None,
        )
        if best is None or llr > best[2]:
            best = (state, t0, llr)
        if llr <= prev_llr + _TOL:
            break
        prev_llr = llr
    if best is None:
        return None
    state, t0, llr = best
    paid = sum(_log_choose(inc.size, inc.sum()) for inc in state.included) if net else 0.0
    return state, t0, float(llr + paid - _naming_cost(state.included, panel.m))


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


def _naming_cost(included: list[np.ndarray], of: int) -> float:
    """Log of how many groups of this size the constrained dimensions could form, and what it
    costs to have chosen these out of ``of`` dimensions."""
    used = np.array([[not inc.all() for inc in included]])
    return float(sum(_log_choose(inc.size, inc.sum()) for inc in included)
                 + _choice_cost([inc.size for inc in included], used, of)[0])


def _choice_cost(sizes: list[int], used: np.ndarray, of: int) -> np.ndarray:
    """What it costs to choose the dimensions that describe a group, and a size in each.

    ``used`` marks them, one row per group. Groups of all sizes along one dimension are runs in
    one order, which finds hardly more by chance than one size does, so the dimension with the
    most values is free. Where nothing happens, the best groups of one, two and three dimensions
    then score alike; without this cost they hid the few units that did change.
    """
    size = np.log(np.maximum(np.array(sizes) - 1.0, 1.0)) * used
    return _log_choose(of, used.sum(axis=1)) + size.sum(axis=1) - size.max(axis=1)


def _levels(panel: CategoricalPanel) -> list[CategoricalPanel]:
    """The ways to name a group: by lasting attributes, by names of units, or unit by unit."""
    if panel.unit_name not in panel.dim_names or panel.m < 2:
        return [panel] if panel.m else []
    unit = panel.dim_names.index(panel.unit_name)
    names = [
        j for j, k in enumerate(panel.dim_sizes) if j != unit and k > panel.unit_values.size / 2
    ]
    shared = [j for j in range(panel.m) if j not in (unit, *names)]
    return [panel.select(dims) for dims in (shared, *([j] for j in names), [unit]) if dims]


def _sets(sizes: list[int]) -> float:
    """How many groups can be formed from dimensions with so many values each."""
    return float(np.prod([2.0 ** min(k, 30) - 1.0 for k in sizes]))  # 30: beyond any search


def _runs(sizes: list[int]) -> float:
    """How many of them :class:`_Groups` has to score per date to search them all."""
    *rest, most = sorted(sizes)
    every = _sets(sizes)
    return every if rest and every <= _MAX_SETS else _sets(rest) * (2 * most - 1)


def _narrower(
    level: CategoricalPanel, most: float, thin: bool = False
) -> list[CategoricalPanel]:
    """The level with only some of its dimensions, as many at a time as can all be searched.

    In a ``thin`` table their combinations have to be seen more than once as well.
    """
    for few in range(level.m - 1, 0, -1):
        if few > 1 and comb(level.m, few) * _LEVEL_RUNS > most:
            continue
        parts = [level.select(list(dims)) for dims in combinations(range(level.m), few)]
        runs = sum(max(_runs(list(part.dim_sizes)), _LEVEL_RUNS) for part in parts)
        if few == 1 or runs <= most and not (  # one at a time, always: there the others start
                thin and min(part.followed for part in parts) < FOLLOWED):
            return parts
    return []


def typical_step(panel: CategoricalPanel) -> float:
    """The median step of the policy per time unit, over all units and periods."""
    order = np.lexsort((panel.t, panel.unit))
    dt = np.diff(panel.t[order])
    ok = (np.diff(panel.unit[order]) == 0) & (dt > 0)
    return float(np.median(np.diff(panel.theta[order])[ok] / dt[ok])) if ok.any() else 0.0


class Sides:
    """Which side of a split is the group whose policy changed, and which the rest?

    The scan statistic is the same for both. The group is the side that moved more by itself
    within ``W`` of the date, apart from the drift that both sides have in common: the smaller
    of their slopes beside a step at the date, seen over all periods. A side that rises alone,
    because its units started at different dates, keeps its slope. With fewer than four periods
    no slope can be told from a step, and the typical step of all units stands for it.
    ``pid`` numbers the profiles: rows that share a level of their own.
    """

    def __init__(self, panel: CategoricalPanel, pid: np.ndarray, sigma2: np.ndarray) -> None:
        order = np.argsort(panel.t, kind="stable")
        t, theta, w = panel.t[order], panel.theta[order], 1.0 / sigma2[order]
        self.t, self.pid, self.size = t, pid[order], int(pid.max()) + 1
        self.drift = typical_step(panel) if np.unique(t).size < 4 else None
        self.rows = [w, w * (t - t[0]), w * theta]
        n, st, sy = self.sums = self._add(slice(None))
        self.fixed = [self._bin(self.rows[1] * (t - t[0])) - st * st / n,
                      self._bin(self.rows[1] * theta) - st * sy / n]

    def _bin(self, x: np.ndarray, part: slice = slice(None)) -> np.ndarray:
        return np.bincount(self.pid[part], x[part], self.size)

    def _add(self, part: slice) -> np.ndarray:
        """Weight, time and policy summed over some of the rows of every profile."""
        return np.array([self._bin(x, part) for x in self.rows])

    @staticmethod
    def _beside(after: np.ndarray, every: np.ndarray) -> list[np.ndarray]:
        """The step at the date times itself, time and policy, around the mean of each profile."""
        n, t, y = after
        share = n / np.where(every[0] > 0.0, every[0], 1.0)
        return [n - share * n, t - share * every[1], y - share * every[2]]

    def at(self, T0: float, W: float) -> np.ndarray:
        """What every profile adds to the moves at a date: any group is a sum of these rows."""
        first, cut, last = np.searchsorted(self.t, [T0 - W, T0, T0 + W])
        near = self._add(slice(cut, last))
        out = self._beside(near, near + self._add(slice(first, cut)))
        if self.drift is None:
            out += [*self._beside(self._add(slice(cut, None)), self.sums), *self.fixed]
        return np.column_stack(out)

    def moves(self, part: np.ndarray, total: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """How far the policy moved by itself in each group and in its rest (NaN: nobody seen).

        ``part`` holds the sum of the rows of ``at`` over each group, ``total`` over everybody.
        """
        sides = (part, total - part)
        shared: np.ndarray | float = 0.0 if self.drift is None else self.drift
        with np.errstate(divide="ignore", invalid="ignore"):
            if self.drift is None:
                slope = []
                for hh, th, hy, tt, ty in (side[:, 3:].T for side in sides):
                    det = tt * hh - th * th
                    slope.append(np.where(det > 1e-9 * tt * hh, (ty * hh - th * hy) / det, 0.0))
                shared = np.where(slope[0] * slope[1] > 0.0,
                                  np.sign(slope[0]) * np.minimum(*np.abs(slope)), 0.0)
            own, rest = (np.abs((side[:, 2] - shared * side[:, 1]) / side[:, 0]) for side in sides)
        return own, rest


@dataclass
class _Groups:
    """The groups that one level can name, laid out so that all of them can be scored.

    Every set of values of the dimensions ``dims`` is tried. Within each of these the values of
    one more dimension, ``along``, are put in the order of their own jump, and the group is a run
    from either end: splitting numbers into two clusters never takes one out of the middle, before
    the cost of its name is subtracted, and with it hardly ever. A small grid needs no such order:
    ``along`` is None and ``width`` 1.
    """

    dims: list[int]
    along: int | None
    width: int  # number of values along
    sets: list[np.ndarray]  # per dimension of ``dims``: its value sets, one per row
    picks: np.ndarray  # (S, dims) which of them a set of groups has
    member: np.ndarray  # (S, cells) 1.0 for the combinations of their values that belong to it
    cost: np.ndarray  # (S, 2) of naming them, without and with values along
    cell: np.ndarray  # (P,) combination of every profile
    value: np.ndarray  # (P,) its value along

    @classmethod
    def lay_out(
        cls, panel: CategoricalPanel, most: float, of: int | None = None
    ) -> _Groups | None:
        """``None`` when there are too many: ``most`` can be scored per date.

        ``of`` is the number of dimensions to choose from, if the panel has only some of them.
        """
        sizes = list(panel.dim_sizes)
        if panel.m > 1 and _runs(sizes) > max(most, _MAX_SETS):
            return None
        along = None if panel.m > 1 and _sets(sizes) <= _MAX_SETS else int(np.argmax(sizes))
        width = 1 if along is None else panel.dim_sizes[along]
        dims = [j for j in range(panel.m) if j != along]
        codes = panel.codes[np.unique(panel.profile_id, return_index=True)[1]]
        cells, cell = np.unique(codes[:, dims], axis=0, return_inverse=True)
        sets = [_nonempty_value_subsets(panel.dim_sizes[j]) for j in dims]
        n = [len(v) for v in sets]
        picks = np.indices(n).reshape(len(n), int(np.prod(n))).T
        member, cost = np.ones((len(picks), len(cells))), np.zeros((len(picks), 2))
        used = np.ones((len(picks), len(dims) + 1))  # the last one is along
        for i, v in enumerate(sets):
            member *= v[picks[:, i]][:, cells[:, i]]
            cost += _log_choose(v.shape[1], v.sum(axis=1))[picks[:, i], None]
            used[:, i] = (v.sum(axis=1) < v.shape[1])[picks[:, i]]
        for i in (0, 1):
            used[:, -1] = i * (along is not None)
            cost[:, i] += _choice_cost([*(sizes[j] for j in dims), width], used, of or panel.m)
        value = np.zeros(len(codes), dtype=np.int64) if along is None else codes[:, along]
        return cls(dims, along, width, sets, picks, member, cost, cell.reshape(-1), value)

    def sums(self, C: np.ndarray, B: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The sums of C and B over each group and what it costs to name it, and ``rank``.

        ``rank`` is the place of every value along in the order of its set of groups. A value
        that nobody was seen with on both sides of the date (B = 0) comes last.
        """
        table = np.zeros((self.member.shape[1], self.width, 2))
        table[self.cell, self.value] = np.column_stack([C, B])
        slab = np.tensordot(self.member, table, axes=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            order = np.argsort(slab[..., 0] / slab[..., 1], axis=1, kind="stable")  # NaN: last
        low = np.cumsum(np.take_along_axis(slab, order[..., None], axis=1), axis=1)
        seen = (slab[..., 1] > 0.0).sum(axis=1)[:, None]
        size = np.arange(1, self.width + 1)  # of a run from the low end; it leaves seen - size
        price, part = _log_choose(self.width, np.arange(self.width + 1)), size < seen
        cost = [np.where(part, price[k] + self.cost[:, 1:], self.cost[:, :1])
                for k in (size, np.maximum(seen - size, 0))]
        rank = np.empty_like(order)
        np.put_along_axis(rank, order, np.arange(self.width)[None, :], axis=1)
        return np.column_stack([
            np.concatenate([low, low[:, -1:] - low[:, :-1]], axis=1).reshape(-1, 2),
            np.concatenate([cost[0], cost[1][:, :-1]], axis=1).ravel()]), rank

    def _run(self, groups: np.ndarray, rank: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Which set of values each of the groups has, and which values along."""
        s, end = np.divmod(groups, 2 * self.width - 1)
        end = end[:, None]
        return s, np.where(end < self.width, rank[s] <= end, rank[s] > end - self.width)

    def members(self, groups: np.ndarray, rank: np.ndarray) -> np.ndarray:
        """(groups, P) which profiles belong to each of the groups."""
        s, along = self._run(groups, rank)
        return (self.member[s][:, self.cell] > 0.0) & along[:, self.value]

    def state(self, group: int, rank: np.ndarray, B: np.ndarray) -> SubsetState:
        """The value sets of one group. Values along that nobody was seen with are no part of it,
        unless everybody who was seen is: then the column says nothing about the group."""
        (s,), (along,) = self._run(np.array([group]), rank)
        included = {j: v[i] for j, v, i in zip(self.dims, self.sets, self.picks[s], strict=True)}
        if self.along is not None:
            seen = np.bincount(self.value, B * self.member[s][self.cell], self.width) > 0.0
            included[self.along] = along & seen if (seen & ~along).any() else np.ones_like(along)
        return SubsetState(included=[included[j] for j in sorted(included)])


def _exact_search(
    panel: CategoricalPanel, factory: MakeEvaluator, sides: Sides, W: float, min_side: int,
    groups: _Groups,
) -> list[tuple[float, SubsetState, float]]:
    """The best group at every date: ``(net llr, state, t0)``, no random restarts."""
    pid = panel.profile_id
    out = []
    for T0 in np.unique(panel.t)[1:]:
        _ev, ws, prio = factory(float(T0))
        use = prio.B_tilde > 0.0  # seen on both sides of the date
        C, B = np.where(use, prio.C_tilde, 0.0), np.where(use, prio.B_tilde, 0.0)
        part, rank = groups.sums(C, B)
        llr = split_llr(part[:, 0], part[:, 1], C.sum(), B.sum())
        net = np.where(llr > 0.0, llr - part[:, 2], -np.inf)
        rows = np.column_stack([*(np.bincount(pid[g], minlength=C.size) for g in (ws.g0, ws.g1)),
                                sides.at(T0, W)]) * use[:, None]
        total = rows.sum(axis=0)
        for some in _from_the_best(net):
            part = groups.members(some, rank) @ rows
            moved, rest = sides.moves(part[:, 2:], total[2:])
            fits = np.flatnonzero((part[:, :2].min(axis=1) >= min_side) & (moved >= rest))
            if fits.size:
                best = int(some[fits[0]])
                out.append((float(net[best]), groups.state(best, rank, B), float(T0)))
                break
    return out


def _from_the_best(net: np.ndarray, at_once: int = 64) -> Iterator[np.ndarray]:
    """The groups that jumped, in the order of their score; mostly the first few are enough."""
    if net.size > at_once:
        some = np.sort(np.argpartition(-net, at_once)[:at_once])
        yield some[np.argsort(-net[some], kind="stable")][: np.count_nonzero(net[some] > -np.inf)]
    order = np.argsort(-net, kind="stable")[: np.count_nonzero(net > -np.inf)]
    yield from (order[i : i + at_once] for i in range(0, order.size, at_once))


def _first_start(level: CategoricalPanel, method: str, found: list[tuple]) -> SubsetState | None:
    """Where the first restart begins: at the best group found so far with fewer dimensions.

    The other methods begin with the whole table (thesis practice). Against the rest it is worth
    nothing, because there is no rest.
    """
    included = [np.ones(k, dtype=bool) for k in level.dim_sizes]
    if method != "single_delta":
        return SubsetState(included=included)
    found = [rec for rec in found if set(rec[3].dim_names) <= set(level.dim_names)]
    if not found:
        return None
    _llr, _mask, state, narrow, *_ = max(found, key=lambda rec: rec[0])
    for name, inc in zip(narrow.dim_names, state.included, strict=True):
        included[level.dim_names.index(name)] = inc
    return SubsetState(included=included)


def _not_complete(level: CategoricalPanel, few: int, restarts: int) -> str:
    """What the search may have missed: a level with too many groups, or with too few rows."""
    names, one = all_of(level.dim_names), few == 1
    if not restarts:
        rows = level.n / (int(level.profile_id.max()) + 1)
        return (f"search not complete: the table names no units, and there are only {rows:.1f} "
                f"rows for each combination of {names}. Only groups that "
                f"{'one' if one else f'at most {few}'} of these columns describe{'s' * one} were "
                "searched, and the p-value takes every row for a person of its own")
    tried = (f"All groups that {'one' if one else f'at most {few}'} of them describe{'s' * one} "
             "were tried, others were" if few else "Groups were")
    return (f"search not complete: {names} can describe too many groups to try them all. {tried} "
            f"looked for from {restarts} starting points only, so a better one may exist")


def _name(values: dict[str, list], panel: CategoricalPanel, mask: np.ndarray) -> dict[str, list]:
    """What describes the group, or its units by name where they are fewer than these values:
    nobody would recognise California by a class of its sales in 1975 and another one in 1980.
    Columns that together are the name of every unit (a state and an industry) stay."""
    if len(values) < 2 or panel.unit_name not in panel.dim_names:
        return values
    j = panel.dim_names.index(panel.unit_name)
    unit, named = panel.codes[:, j], [panel.dim_names.index(c) for c in values]
    inside = np.bincount(unit[mask], minlength=panel.dim_sizes[j]) > 0
    if (inside.sum() >= sum(map(len, values.values())) or inside[unit[~mask]].any()
            or len(np.unique(panel.codes[:, named], axis=0)) == inside.size):
        return values
    return {panel.unit_name: np.asarray(panel.dim_values[j])[inside].tolist()}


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
    every group is tried at every date where that is affordable. Where it is
    not, and with the other methods, there are ``restarts`` restarts: the first
    begins with the best group of fewer dimensions (``s = D`` in the other
    methods, thesis practice), later ones draw each dimension's value mask
    i.i.d. Bernoulli(1/2) from ``rng``, redrawing until the record mask is
    nonempty — and each restart alternates :func:`optimize_t0` (Alg 7) and
    :func:`natex.did.mdss.mdss_optimize` (Alg 8) until the LLR stops improving
    (> 1e-12) or 20 alternations.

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

    sigma2 = background.sigma2 if background.sigma2 is not None else np.ones(panel.n)
    levels: list[tuple[CategoricalPanel, _Groups | None]] = []
    notes = left_out_notes(panel.left_out)
    most = _MAX_RUNS / max((np.unique(panel.t).size - 1) * len(windows), 1)
    thin = method == "single_delta" and panel.thin  # nobody to compare with at the full level
    first = panel.theta[np.unique(panel.unit, return_index=True)[1]][panel.unit]
    steady = not panel.thin and np.array_equal(panel.theta, first)  # nobody's treatment changes
    for level in [] if steady else _levels(panel):
        groups = _Groups.lay_out(level, most) if method == "single_delta" and not thin else None
        few = _narrower(level, most, thin) if groups is None and method == "single_delta" else []
        levels += [(part, _Groups.lay_out(part, most, level.m)) for part in few]
        if not thin:
            levels.append((level, groups))
        if groups is None:
            notes.append(_not_complete(level, few[0].m if few else 0, 0 if thin else restarts))

    # (net llr, mask, state, level, t0, W, extras, factory) of every optimum (audit item 11)
    records: list[tuple] = []
    for level, groups in levels:
        sides = Sides(level, level.profile_id, sigma2)
        for W in windows:
            factory = _evaluator_factory(level, background, resolved_model, method, W)
            found: list[tuple[float, SubsetState, float, dict]] = []
            if groups is not None:
                found = [(llr, state, t0, {}) for llr, state, t0 in _exact_search(
                    level, factory, sides, W, min_side, groups)]
            for restart in range(restarts if groups is None else 0):
                state = None if restart else _first_start(
                    level, method, [rec for rec in records if rec[5] == W])
                local = _alternate(
                    level, factory, method, state or _random_init(level, rng), W, rng, min_side,
                    n_rho, exhaustive_max_values
                )
                if local is None:
                    continue  # no qualifying cutoff in this restart (audit 12)
                state, t0, llr = local
                rows, inside = sides.at(t0, W), np.unique(level.profile_id[state.mask(level)])
                (moved,), (rest,) = sides.moves(rows[inside].sum(axis=0)[None], rows.sum(axis=0))
                jumps = llr + _naming_cost(state.included, level.m) > 0.0
                if jumps and moved >= rest:  # False without a comparison group (NaN)
                    found.append((llr, state, t0, {"restart": restart}))
            records += [(llr, state.mask(level), state, level, t0, W, extras, factory)
                        for llr, state, t0, extras in found]

    # Dedup identical (mask bytes, t0) keeping the max LLR, then rank. The same group under
    # two names scores what the cheaper one gives. Attributes that describe it, which come
    # first, stay its name even if a list of its units is cheaper.
    best_by_key: dict[tuple[bytes, float], tuple] = {}
    for rec in records:
        key = (rec[1].tobytes(), rec[4])
        old = best_by_key.get(key)
        if old is None or rec[0] > old[0] + 1e-9 * abs(rec[0]):
            listed = old is not None and rec[3].dim_names == [panel.unit_name]
            best_by_key[key] = (*rec[:2], *old[2:4], *rec[4:]) if listed else rec
    ranked = sorted(best_by_key.values(), key=lambda rec: (-rec[0], rec[4], rec[1].tobytes()))
    discoveries = [
        DiDDiscovery(
            subset_values=_name(state.values(level), panel, mask),
            mask=mask,
            t0=t0,
            window=W,
            llr=llr,
            model=resolved_model,
            method=method,
            extras=extras | _discovery_extras(factory, method, resolved_model, mask, t0),
        )
        for llr, mask, state, level, t0, W, extras, factory in ranked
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
        complete=not thin and all(groups is not None for _, groups in levels),
        notes=notes,
    )
