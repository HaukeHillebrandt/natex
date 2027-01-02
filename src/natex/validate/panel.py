"""Panel validation battery for SuDDDS discoveries (audit items 1, 2, 18).

Four checks, the first three replacing or repairing the thesis validation stage:

* :func:`panel_randomization_test` — Monte Carlo calibration of the max-LLR
  scan statistic. The replicas are built from the data themselves and are not
  exact re-randomizations (audit item 1): p-values use the +1-rank rule and are
  never claimed exact. Every replica refits its own background and reruns the
  full scan.
* :func:`composition_test` — chi-square independence of the record
  composition (by unit or covariate profile) pre vs post inside the discovery
  window. This is the audit-18 replacement for McCrary on calendar time,
  which is information-free when record times are design-determined.
* :func:`anticipation_test` — did the group move away from the other units
  already in the last 1, 2, 3 or 5 periods before ``T0``? Holm-corrected across
  these shifts, from records with ``t < T0`` only (issue #12: a full-panel fit
  lets the real jump leak in).
* :func:`side_test` — is it clear that this group changed, and not all the
  others the other way round? The scan statistic is the same for both.

Null replica kinds (audit item 18 — preserve unit/time dependence):

* ``"shifted"`` (normal-model default) — every unit keeps its own history, with
  its level and a trend beyond chance in place and everything else moved to other
  dates (:func:`_own_histories`). No model of the noise is needed: uneven, slow
  and drifting units keep these properties. One AR(1) process fitted to all units
  reported random walks at p <= .05 in 25-40% of tables and units with their own
  trends in 68%; this one stayed between 1 and 7% in 2000 simulated tables each
  of 35 shapes, from 4 to 30 units and from 2 to 24 periods.
* ``"rows"`` (default for single people or events, ``CategoricalPanel.thin``) —
  nobody is seen twice, so there is no history to move. Every row keeps what is
  usual for its values and its period and takes the deviation of another row
  (:func:`_single_rows`). Rows count as independent of each other.
* ``"iid"`` — ``fitted + sqrt(sigma2) * N(0, 1)`` draws, offered for comparison
  only; DEPENDENCE-BREAKING and anti-conservative on serially dependent panels.
* ``"bernoulli"`` — direct i.i.d. Bernoulli(p_hat) draws (audit item 2), for the
  scan with ``model="bernoulli"``, whose replicas must be 0 or 1. Serial
  dependence is NOT preserved; the ``"shifted"`` test with ``model="normal"`` on
  the same data is the cross-check.

Discovery never reads the outcome ``y``; failures are NaN, never 0.0. A check
has three answers: ``passed`` is True, False, or None when these data cannot
answer it, and ``note`` says why. A policy that is constant before the date
answers the anticipation question (nothing moved early) and passes.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import gammaln

from natex.data.spec import Dataset
from natex.did.background import fit_did_background, levels_by_value
from natex.did.controls import theta_is_binary, unit_by_period
from natex.did.panel import CategoricalPanel, build_panel
from natex.did.suddds import DiDDiscovery, Sides, SuDDDSResult, suddds_scan
from natex.sweep.did import _gaps as untreated_gaps

_NULL_KINDS = ("auto", "shifted", "rows", "iid", "bernoulli")
FEW_OTHERS = 4  # fewer units outside the group cannot show how far apart units move


# ---------------------------------------------------------------------------
# panel randomization test (audit items 1, 2, 18)
# ---------------------------------------------------------------------------


@dataclass
class PanelRandomizationReport:
    p_value: float  # NaN: the group is named, but this test cannot judge it
    observed_max_llr: float
    null_max_llrs: np.ndarray
    q: int  # replicas drawn: fewer than asked for once the answer was clear
    null_kind: str  # "shifted" | "rows" | "iid" | "bernoulli" | "order" (exact, q = 0)
    note: str = ""  # why the group is named, not tested


_SETTLED = 10  # replicas at least as extreme as the data that end the draws
_ONE_APART = ("only one unit {}, and the draws of the test keep this difference and only move it "
              "to another date, so that they can judge the date but not the change")
_FEW_CHANGED = ("few units changed, or not all at the same date, and the draws of the test keep "
                "all of these changes and only move them, so that one group can hardly stand out")


def _monte_carlo_p(
    observed: float, replica: Callable[[], float], Q: int
) -> tuple[float, np.ndarray]:
    """(p-value, statistics drawn) from at most ``Q`` replicas without a policy.

    With ``Q`` replicas the p-value is the rank ``(1 + #{null >= observed}) / (Q + 1)``.
    Once ten replicas have reached the observation there is nothing left to find: the
    p-value is then ten over the number drawn, which is just as valid (Besag and
    Clifford 1991) and saves most of the work where nothing happened.
    """
    null, reached = [], 0
    while len(null) < Q:
        null.append(replica())
        reached += null[-1] >= observed
        if reached == _SETTLED:
            return _SETTLED / len(null), np.array(null)
    return (1.0 + reached) / (Q + 1.0), np.array(null)


def _unit_periods(panel: CategoricalPanel) -> tuple[np.ndarray, pd.DataFrame]:
    """(for every row its place in the table, every unit's mean ``x`` in every period ``t``)."""
    rows = pd.DataFrame({"u": panel.unit, "t": panel.t, "x": panel.theta})
    grouped = rows.groupby(["u", "t"], sort=True)["x"]
    return grouped.ngroup().to_numpy(), grouped.mean().reset_index()


def _ups_and_downs(cells: pd.DataFrame, lines: bool = True) -> np.ndarray:
    """What is left of ``x`` without the level of every unit, what everybody has in common in a
    period and, with ``lines``, the straight trend of every unit with four periods or more."""
    u, period = cells["u"].to_numpy(), pd.factorize(cells["t"])[0]
    n, rest = np.bincount(u), cells["x"].to_numpy(dtype=float)
    line = cells["t"].to_numpy(dtype=float)
    line = np.where(lines & (n[u] >= 4), line - (np.bincount(u, line) / n)[u], 0.0)
    steep, large = np.bincount(u, line**2), np.max(np.abs(rest))
    steep[steep == 0.0] = 1.0
    for _ in range(200):  # unit lines and period means in turn, until neither is left
        last = rest
        rest = rest - (np.bincount(u, rest) / n)[u]
        rest = rest - line * (np.bincount(u, rest * line) / steep)[u]
        rest = rest - (np.bincount(period, rest) / np.bincount(period))[period]
        if np.max(np.abs(rest - last)) <= 1e-9 * large:
            break
    return rest


def _own_histories(
    panel: CategoricalPanel, rng: np.random.Generator, like_others: int | None = None
) -> Callable[[], np.ndarray]:
    """Draws in which every unit has its own ups and downs, but at other dates.

    What stays in place is the unit's level and straight trend, whatever changed for
    everybody in a period, and the differences among rows of one unit and period.
    The rest of a unit's history starts at a random period and turns back where it ends,
    upside down half of the time. A volatile unit stays volatile and a slow swing stays slow.
    All that is lost is that several units change at the same date, and that is what the scan
    looks for. The unit ``like_others`` moves as one of the others does, another one in every
    draw.

    Noise alone makes trends and common changes, too, and the moved histories bring their own
    share of both. So only what exceeds chance stays: with all of it every draw strayed further
    than the data, its steps looked small beside that, and the data stood out for no reason. Of
    the trends half of what chance makes stays as well, because slow swings look like trends.
    """
    cell, cells = _unit_periods(panel)
    u, x, at = (cells[c].to_numpy() for c in "uxt")
    n, at = np.bincount(u), pd.factorize(at)[0]
    start = np.cumsum(n) - n
    place = np.arange(u.size) - start[u]
    moves, rest = _ups_and_downs(cells, lines=False), _ups_and_downs(cells)
    common, trend = x - (np.bincount(u, x) / n)[u] - moves, moves - rest

    def beyond(part: np.ndarray, chance: np.ndarray) -> np.ndarray:
        return part * np.sqrt(max(1.0 - chance.sum() / max(part @ part, 1e-300), 0.0))

    trend = beyond(trend, 0.5 * (rest**2 / np.maximum(n - 2, 1)[u])[n[u] >= 4])
    own = moves - trend
    # how far histories stray once they are turned: around their mean, which moves with the start
    so_far = np.cumsum(own) - own
    mean = (so_far + so_far[start[u] + (n[u] - place) % n[u]]) / n[u]
    strays = own @ own - np.sum(mean**2, where=n[u] > 2)
    # where nobody moves, only rounding is left, and that is no history
    left = max(moves @ moves - trend @ trend, 0.0) if strays > 1e-18 * (x @ x) else 0.0
    own = own * np.sqrt(left / max(strays, 1e-300) * n.size / (n.size - 1.0))
    fixed = panel.theta - (moves + common)[cell] + beyond(
        common, own**2 / np.bincount(at)[at])[cell]

    def draw() -> np.ndarray:
        begin, sign = rng.random(n.size), rng.choice([-1.0, 1.0], n.size)
        whose = np.arange(n.size)
        if like_others is not None:
            whose[like_others] = rng.choice(np.delete(whose, like_others))
        long, first = n[whose], start[whose]
        begin = np.floor(begin * np.where(long > 2, 2 * long, 1)).astype(int)
        long, first = long[u], first[u]
        there = (place + begin[u]) % (2 * long)
        there = np.minimum(there, 2 * long - 1 - there)  # and back
        return fixed + (trend[first + place % long] + own[first + there] * sign[u])[cell]

    return draw


def _clear_steps(panel: CategoricalPanel) -> np.ndarray:
    """For every row the step that its unit has clearly taken by then: zero before, and for units
    that did not clearly change once, against what everybody has in common.

    A slow unit wanders off, too, and its largest step is no change. So the step has to leave
    less than half of what a straight line leaves of the unit's history, and still less in short
    histories, where a step fits anything.
    """
    cell, cells = _unit_periods(panel)
    u, t = cells["u"].to_numpy(), cells["t"].to_numpy(dtype=float)
    n, here = np.bincount(u), np.arange(u.size)
    end = np.cumsum(n)
    line = t - (np.bincount(u, t) / n)[u]
    left = end[u] - here  # periods from here on
    width = left * (1.0 - left / n[u])
    begins = width > 0.0  # not at the first period
    step = np.zeros(u.size)
    for _ in range(10):  # the steps of others are in what everybody has in common, too
        x = _ups_and_downs(cells.assign(x=cells["x"] - step), lines=False) + step
        x -= (np.bincount(u, x) / n)[u]
        total = np.append(0.0, np.cumsum(x))
        after = total[end[u]] - total[:-1]
        gain = np.divide(after**2, width, out=np.zeros(u.size), where=begins)
        best = np.lexsort((gain, u))[end - 1]
        size = np.divide(after, width, out=np.zeros(u.size), where=begins)[best]
        all_of_it = np.bincount(u, x**2)
        steep = np.maximum(np.bincount(u, line**2), 1e-300)
        by_line = all_of_it - np.bincount(u, x * line) ** 2 / steep
        clear = all_of_it - gain[best] < np.minimum(0.5, (n - 2.0) / (n + 14.0)) * by_line
        step = np.where(clear, size, 0.0)[u] * (here >= best[u])
    return step[cell]


def _single_rows(panel: CategoricalPanel, rng: np.random.Generator) -> Callable[[], np.ndarray]:
    """Draws for a table of single people or events, who have no history that could be moved.

    Every row keeps what is usual for its period and its values, with the trends of the values,
    and takes the deviation of a random other row, at the scale at which rows with its values
    stray. A yes/no policy is drawn at its usual rate. Rows are independent of each other here: a
    value that has good and bad years looks like a group that changed.
    """
    theta, (*values, period) = panel.theta, [*panel.codes.T,
                                             np.unique(panel.t, return_inverse=True)[1]]
    yes_no = theta_is_binary(theta)

    def usual_for(y: np.ndarray) -> np.ndarray:
        rest = levels_by_value(y, [*values, period])
        for c in values:
            rest = rest - _more_than_chance(rest, c, panel.t - _means(panel.t, c)[c])
        return y - rest

    usual = usual_for(theta)
    if yes_no:
        return lambda: rng.binomial(1, np.clip(usual, 0.0, 1.0)).astype(float)
    for _ in range(10):  # an extreme row draws what is usual towards itself, so it is brought near
        middle = np.median(theta - usual)
        reach = 2.0 * np.median(np.abs(theta - usual - middle))  # 1.35 standard deviations
        usual = usual_for(usual + np.clip(theta - usual, middle - reach, middle + reach))
    rest = theta - usual
    # on the log scale, where a single extreme row says little about the others with its values
    far = np.log(np.abs(rest) + 1e-3 * rest.std() + 1e-300)
    far, scale = far - far.mean(), np.ones(panel.n)
    for c in values:
        part = _more_than_chance(far, c, np.ones(panel.n))
        far, scale = far - part, scale * np.exp(part)
    return lambda: usual + scale * rng.permutation(rest / scale)


def _means(x: np.ndarray, c: np.ndarray) -> np.ndarray:
    return np.bincount(c, x) / np.maximum(np.bincount(c), 1)


def _more_than_chance(y: np.ndarray, c: np.ndarray, z: np.ndarray) -> np.ndarray:
    """The part of ``y`` that goes along ``z`` with a slope for every value in ``c``. The slopes
    are drawn to zero as far as rows that have nothing to do with ``c`` would differ as well."""
    steep = np.maximum(np.bincount(c, z**2), 1e-12)
    slope, chance = np.bincount(c, z * y) / steep, y.var() / steep
    real = max(np.average(slope**2 - chance, weights=steep), 0.0)
    return z * (real / np.maximum(real + chance, 1e-300) * slope)[c]


def switches_once_p(panel: CategoricalPanel) -> float | None:
    """Chance that a policy without any order in time looks like a clean roll-out.

    None unless every unit keeps one yes/no value until it switches, once, all in
    the same direction. If the order of a unit's m ones among its T periods were
    random, all of them would come last with probability ``1 / C(T, m)``; units
    multiply, and the factor 2 allows for either direction. Exact, no simulation.
    """
    if panel.unit_name is None or not theta_is_binary(panel.theta):
        return None
    cells = pd.DataFrame({"u": panel.unit, "t": panel.t, "p": panel.theta})
    cells = cells.groupby(["u", "t"])["p"].agg(["min", "max"]).reset_index()
    if (cells["min"] != cells["max"]).any():
        return None
    step = cells["min"].diff().where(cells["u"].diff() == 0, 0.0)
    if (step.abs().groupby(cells["u"]).sum() > 1).any() or (step > 0).any() == (step < 0).any():
        return None
    by_unit = cells.groupby("u")["min"].agg(["size", "sum"])
    T, m = by_unit["size"].to_numpy(dtype=float), by_unit["sum"].to_numpy(dtype=float)
    ways = gammaln(T + 1.0) - gammaln(m + 1.0) - gammaln(T - m + 1.0)
    return float(min(1.0, 2.0 * np.exp(-ways.sum())))


def panel_randomization_test(
    dataset: Dataset,
    scan_result: SuDDDSResult,
    Q: int = 99,
    rng: np.random.Generator | None = None,
    scan_kwargs: dict | None = None,
    null: str = "auto",
    alpha: float = 0.05,
) -> PanelRandomizationReport:
    """Monte Carlo calibration of the SuDDDS max-LLR statistic.

    Not exact (audit item 1): each of ``Q`` replicas without a policy REFITS ITS
    OWN background and reruns :func:`natex.did.suddds.suddds_scan` with the SAME
    resolved configuration the observed scan recorded on ``scan_result`` —
    windows/method/restarts plus bins/degree/dims/min_side/n_rho/
    exhaustive_max_values (issue #13; ``scan_kwargs`` overrides explicitly) —
    and the shared ``rng``. The p-value is the rank of the observation among at
    most ``Q`` replicas (:func:`_monte_carlo_p`).

    A policy that switches once per unit is not a noisy series: its dates are in
    the data. ``null="auto"`` then returns the exact :func:`switches_once_p`
    (``null_kind="order"``) instead of comparing a staircase with noise, which
    called a single adopter p = 1 and independent roll-outs significant.

    Otherwise ``null="auto"`` selects ``"bernoulli"`` for a Bernoulli-model result
    and for a normal-model one ``"rows"`` in a thin table, else ``"shifted"``
    (module docstring). Replicas that return no discovery score 0.0 — the
    supremum over an empty candidate set, a documented convention shared with
    the phase-2 test, not a failure code.

    The ``"shifted"`` draws hold every change of the data at another date. Several units
    that change together stand out from them. A group beside others that changed at other
    dates hardly can, however large the change, and a p-value above ``alpha`` is no answer
    then. With one unit alone none is: the same jump got .025 in the middle of a table and
    .4 elsewhere. The p-value becomes NaN with a ``note`` ("named, not tested") if the
    draws hardly ever reach the observation once the units that clearly changed have lost
    their step, and the unit that was found, if it is only one, moves as others do.
    """
    if rng is None:
        raise ValueError("rng is required: pass one numpy Generator through every stochastic call")
    if not isinstance(rng, np.random.Generator):
        raise TypeError(f"rng must be a numpy Generator, got {type(rng).__name__}")
    if Q < 1:
        raise ValueError(f"Q must be >= 1, got {Q}")
    if null not in _NULL_KINDS:
        raise ValueError(f"null must be one of {_NULL_KINDS}, got {null!r}")
    if not scan_result.discoveries:
        raise ValueError("scan_result has no discoveries: nothing to calibrate")
    observed = float(scan_result.discoveries[0].llr)
    kwargs = dict(scan_kwargs or {})
    panel = build_panel(dataset, dims=kwargs.pop("dims", scan_result.dims),
                        bins=kwargs.pop("bins", scan_result.bins))
    if null == "auto" and (exact := switches_once_p(panel)) is not None:
        return PanelRandomizationReport(exact, observed, np.empty(0), 0, "order")
    kind = scan_result.model
    null_kind = null if null != "auto" else (
        "bernoulli" if kind == "bernoulli" else "rows" if panel.thin else "shifted")
    if null_kind == "bernoulli" and kind != "bernoulli":
        raise ValueError("null='bernoulli' requires a Bernoulli-model scan result (audit item 2)")
    if null_kind in ("shifted", "rows", "iid") and kind != "normal":
        raise ValueError(
            f"null={null_kind!r} requires a normal-model scan result; rerun the scan with "
            "model='normal' (thesis-parity path) for the dependence-preserving cross-check"
        )

    kwargs.setdefault("windows", scan_result.windows)
    kwargs.setdefault("method", scan_result.method)
    kwargs.setdefault("restarts", scan_result.restarts)
    kwargs.setdefault("model", kind)
    # Issue #13: every default comes from the RESOLVED config recorded on the
    # scan result, never a hardcoded fallback — replicas searching a smaller
    # space than the observed max-LLR understate the null maximum and give
    # anti-conservative p-values. ``scan_kwargs`` stays an explicit override.
    kwargs.setdefault("degree", scan_result.degree)
    kwargs.setdefault("min_side", scan_result.min_side)
    kwargs.setdefault("n_rho", scan_result.n_rho)
    kwargs.setdefault("exhaustive_max_values", scan_result.exhaustive_max_values)
    background = fit_did_background(panel, model=kind, degree=kwargs["degree"])
    if null_kind == "shifted" and len(panel.unit_values) < 2:
        raise ValueError(
            "null='shifted' requires >= 2 units, whose changes can coincide or not; "
            "use null='iid' (documented as dependence-breaking) instead"
        )

    def smooth() -> np.ndarray:
        assert background.sigma2 is not None
        return background.fitted + np.sqrt(background.sigma2) * rng.standard_normal(panel.n)

    def switches() -> np.ndarray:
        return rng.binomial(1, background.fitted).astype(float)

    def largest(draw: Callable[[], np.ndarray]) -> float:
        theta_star = draw()
        if null_kind == "bernoulli" and np.unique(theta_star).size < 2:
            # Issue #14: a one-class Bernoulli(p_hat) draw (likely when p_hat
            # is small) admits no background refit and no scoreable split —
            # its max-LLR is the supremum over an empty candidate set, 0.0 by
            # the documented convention above (the exact limit of the clipped
            # LLR). Keeping the draw preserves i.i.d. sampling from the
            # fitted null; redrawing would bias the null distribution.
            return 0.0
        # audit item 1: every replica refits its own background inside the
        # scan (background=None) — only the coded panel structure is reused.
        panel_star = replace(panel, theta=theta_star)
        res_star = suddds_scan(dataset, rng=rng, panel=panel_star, **kwargs)
        return float(res_star.discoveries[0].llr) if res_star.discoveries else 0.0

    draw = (_own_histories(panel, rng) if null_kind == "shifted" else
            _single_rows(panel, rng) if null_kind == "rows" else
            smooth if null_kind == "iid" else switches)
    p, null_max = _monte_carlo_p(observed, lambda: largest(draw), Q)
    note = ""
    inside = scan_result.discoveries[0].mask
    few = min(np.unique(panel.unit[inside]), np.unique(panel.unit[~inside]), key=len)
    alone = int(few[0]) if len(few) == 1 else None
    if null_kind == "shifted" and (p > alpha or alone is not None):
        steps = _clear_steps(panel)
        still = _own_histories(replace(panel, theta=panel.theta - steps), rng, alone)
        if (alone is not None or steps.any()) and (
                _monte_carlo_p(observed, lambda: largest(still), Q)[0] <= alpha):
            p, note = float("nan"), _FEW_CHANGED if alone is None else _ONE_APART.format(
                "changed" if alone in panel.unit[inside] else "did not change")
            if panel.unit_name is None:  # rows are followed by what describes them
                note = note.replace("units", "combinations of values")
                note = note.replace("unit", "combination of values")
    return PanelRandomizationReport(
        p_value=p,
        observed_max_llr=observed,
        null_max_llrs=null_max,
        q=null_max.size,
        null_kind=null_kind,
        note=note,
    )


# ---------------------------------------------------------------------------
# composition test (audit 18 replacement for McCrary-on-time)
# ---------------------------------------------------------------------------


@dataclass
class CompositionReport:
    p_value: float
    statistic: float
    table: np.ndarray  # (profiles-or-units x 2) pre/post in-window counts
    passed: bool | None  # None: could not be checked
    note: str = ""


def composition_test(
    panel: CategoricalPanel,
    discovery: DiDDiscovery,
    alpha: float = 0.05,
    by: str = "unit",
) -> CompositionReport:
    """Chi-square independence of record composition pre vs post in the window.

    McCrary on calendar time is information-free when record times are
    design-determined (audit item 18); what CAN break a panel discovery is a
    compositional shift — units or covariate profiles entering/leaving the
    panel at the cutoff. Counts records per ``by`` row on each side of
    ``discovery.t0`` inside ``[t0 - W, t0 + W)``, INSIDE the discovery's own
    subset mask (issue #16: out-of-mask records can neither fail an internally
    stable discovery nor dilute a masked-subgroup shift), and tests row/side
    independence with :func:`scipy.stats.chi2_contingency`. Rows with
    all-zero counts are dropped. A group of one unit seen on both sides cannot
    change its makeup and passes; without records on one side there is nothing
    to compare (``passed = None``).
    """
    if by not in ("unit", "profile"):
        raise ValueError(f"by must be 'unit' or 'profile', got {by!r}")
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must lie in (0, 1), got {alpha}")
    t = panel.t
    t0, w = float(discovery.t0), float(discovery.window)
    dmask = np.asarray(discovery.mask, dtype=bool)
    pre = (t >= t0 - w) & (t < t0) & dmask
    post = (t >= t0) & (t < t0 + w) & dmask
    rows = panel.unit if by == "unit" else panel.profile_id
    k = int(rows.max()) + 1 if rows.size else 0
    table = np.column_stack(
        [
            np.bincount(rows[pre], minlength=k),
            np.bincount(rows[post], minlength=k),
        ]
    ).astype(np.int64)
    table = table[table.sum(axis=1) > 0]
    nan = float("nan")
    if np.any(table.sum(axis=0) == 0):
        return CompositionReport(nan, nan, table, None, "the group has no rows on one side")
    if table.shape[0] < 2:
        return CompositionReport(nan, nan, table, True, f"one {by}, seen on both sides")
    chi2, p, _, _ = stats.chi2_contingency(table)
    return CompositionReport(
        p_value=float(p), statistic=float(chi2), table=table, passed=bool(p > alpha)
    )


# ---------------------------------------------------------------------------
# anticipation test (audit 18: did the group move before its date?)
# ---------------------------------------------------------------------------


@dataclass
class AnticipationReport:
    shifts: tuple[int, ...]
    estimates: np.ndarray  # step of the gap to the other units ``shift`` periods before T0
    p_values: np.ndarray  # two-sided t
    p_holm: np.ndarray
    passed: bool | None  # None: could not be checked
    note: str = ""
    possible: float = float("nan")  # the largest early move that is not ruled out (95%)
    change: float = float("nan")  # the move at T0 itself, to hold it against


def _holm(p: np.ndarray) -> np.ndarray:
    """Holm step-down adjusted p-values; NaN entries are excluded and preserved."""
    out = np.full(p.shape, np.nan)
    idx = np.flatnonzero(~np.isnan(p))
    m = idx.size
    if m == 0:
        return out
    order = np.argsort(p[idx], kind="stable")
    adj = np.empty(m)
    running = 0.0
    for rank, j in enumerate(order):
        running = max(running, float((m - rank) * p[idx[j]]))
        adj[j] = min(running, 1.0)
    out[idx] = adj
    return out


def _early_step(gap: np.ndarray, group: np.ndarray, s: int) -> tuple[float, float, float]:
    """How far the group moved away from the others in its last ``s`` periods, the p-value, and
    the far end of the 95% interval: a larger move than that is ruled out.

    ``gap`` (units x periods, NaN where nothing was seen) is what a level per unit and a level
    per period leave of the treatment. Every unit gives one number, its average in the last
    ``s`` periods minus that in all earlier ones, and the group's average of these numbers is
    compared with that of the others. How far such a number strays by chance is what the ups
    and downs of the others around their two levels make of it, or how far apart their numbers
    lie, whichever is more: slow swings and drifts only show in the second. Fewer than
    ``FEW_OTHERS`` others say too little about it, and there the numbers of the group's own
    units count as well: a step that all of them made does not set them apart. A group that was
    clearly more restless than the others (5% level) is judged by its own ups and downs.
    """
    late = np.arange(gap.shape[1]) >= gap.shape[1] - s
    n = np.stack([np.isfinite(gap[:, late]).sum(axis=1), np.isfinite(gap[:, ~late]).sum(axis=1)])
    both = (n > 0).all(axis=0)
    gap, group, n = gap[both], group[both], n[:, both]
    k, m = int(group.sum()), int((~group).sum())
    if k == 0 or m == 0:
        return (float("nan"),) * 3
    level = np.stack([np.nansum(gap[:, late], axis=1), np.nansum(gap[:, ~late], axis=1)]) / n
    step, width = level[0] - level[1], (1.0 / n).sum(axis=0)
    left = np.nansum((gap - np.where(late, level[0][:, None], level[1][:, None])) ** 2, axis=1)
    left *= (k + m) / (k + m - 1)  # the period levels took a little of the noise along
    free = n.sum(axis=0) - 2  # what each unit adds to our knowledge of its ups and downs
    (mine, usual), (df_mine, df) = ([x[who].sum() for who in (group, ~group)] for x in (left, free))
    estimate = float(step[group].mean() - step[~group].mean())
    asked = (~group, group) if m < FEW_OTHERS else (~group,)
    told = [who.sum() - 1 for who in asked]  # what their numbers add to our knowledge
    apart = sum(float(((step[who] - step[who].mean()) ** 2).sum()) for who in asked)
    if df == 0:  # two periods: nothing but the numbers themselves
        df = sum(told)
        var = apart / df * (1.0 / k + 1.0 / m) if df else float("nan")
    else:
        mine, usual = mine / max(df_mine, 1), usual / df
        restless = df_mine and mine > usual * stats.chi2.ppf(0.95, df_mine) / df_mine
        mine = mine if restless else usual
        usually = sum(c * v * width[who].mean()
                      for c, v, who in zip(told, (usual, mine), asked, strict=False))
        widen = max(apart / usually, 1.0) if usually > 0 else 1.0
        if restless:  # few periods tell little
            mine *= (stats.t.ppf(0.975, df_mine) / stats.norm.ppf(0.975)) ** 2
        var = widen * (mine * width[group].mean() / k + usual * width[~group].mean() / m)
        df = df * max(sum(told), 1) / (sum(told) + 1)
    size = float(np.nanmax(np.abs(gap)))
    if var <= 1e-18 * size**2:  # nobody ever strays, so that any step is one
        return estimate, float(abs(estimate) <= 1e-9 * size), abs(estimate)
    se = float(np.sqrt(var))
    return (estimate, 2.0 * float(stats.t.sf(abs(estimate) / se, df)),
            abs(estimate) + float(stats.t.ppf(0.975, df)) * se)


def _move_at(panel: CategoricalPanel, inside: np.ndarray, t0: float, window: float) -> float:
    """How far the gap between the group and the others moved at the date (NaN: nobody seen)."""
    near = (panel.t >= t0 - window) & (panel.t < t0 + window)
    average, n, group, periods, *_ = unit_by_period(panel, panel.theta, inside, near)
    gap, after = untreated_gaps(average, n > 0, np.where(group, t0, np.inf), periods)
    moved = gap[after & np.isfinite(gap)]
    return float(moved.mean()) if moved.size else float("nan")


def anticipation_test(
    panel: CategoricalPanel,
    discovery: DiDDiscovery,
    shifts: tuple[int, ...] = (1, 2, 3, 5),
    alpha: float = 0.05,
) -> AnticipationReport:
    """Had the group moved away from the others before its date? One look per shift, Holm across.

    For every shift ``s`` the group's last ``s`` periods before ``T0`` are compared with all
    earlier ones, against the same comparison in the units outside the group
    (:func:`_early_step`). What moved everybody alike cancels: the group's own path used to be
    tested, and any good or bad year for all counted as an early move. Only records with
    ``t < T0`` are read, the levels of units and periods included, so that the jump itself
    cannot leak in (issue #12).

    ``passed`` is True when every p-value is above ``alpha`` after Holm's correction. A shift
    without periods on both sides is NaN and left out of the correction. ``passed`` is None
    when nothing could be computed; ``note`` says why. A treatment that is constant in every
    unit of the group before ``T0`` (the textbook policy column, whatever its code: 0, 1 or 5)
    leaves nothing to estimate because nothing moved: NaN estimates, ``passed`` True.

    With few units or periods a real early move often passes. So ``note`` also says how large
    an early move the looks leave possible, beside the move at ``T0``.
    """
    shifts = tuple(int(s) for s in shifts)
    if len(shifts) == 0 or any(s < 1 for s in shifts):
        raise ValueError(f"shifts must be a nonempty tuple of ints >= 1, got {shifts}")
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must lie in (0, 1), got {alpha}")
    nan = np.full(len(shifts), np.nan)

    def unestimated(passed: bool | None, note: str) -> AnticipationReport:
        return AnticipationReport(shifts, nan, nan.copy(), nan.copy(), passed, note)

    inside, before = np.asarray(discovery.mask, dtype=bool), panel.t < float(discovery.t0)
    average, n, group, periods, *_ = unit_by_period(panel, panel.theta, inside, before)
    if periods.size < 2 or not group.any():
        return unestimated(None, "fewer than two periods before the date")
    held = pd.Series(panel.theta[inside & before]).groupby(panel.unit[inside & before])
    if (held.max() == held.min()).all():
        return unestimated(True, "the treatment is constant in every unit before the date")
    if group.all():
        return unestimated(None, "every row is in the group: there is nobody to compare it with")
    gap, _ = untreated_gaps(average, n > 0, np.full(group.size, np.inf), periods)
    looks = [_early_step(gap, group, s) if s < periods.size else (np.nan,) * 3 for s in shifts]
    estimates, p_values, far = np.array(looks).T
    p_holm = _holm(p_values)
    if np.isnan(p_holm).all():
        return AnticipationReport(shifts, estimates, p_values, p_holm, None,
                                  "too few periods and units before the date to judge a move")
    passed, possible = bool(np.nanmin(p_holm) > alpha), float(np.nanmax(far))
    change = _move_at(panel, inside, float(discovery.t0), float(discovery.window))
    open_still = possible > 1e-9 * np.abs(panel.theta).max()  # more than rounding
    note = f"an earlier move of up to {possible:.3g} cannot be ruled out" if open_still else ""
    if not passed:
        first = int(np.nanargmin(p_holm))
        last = "last period" if shifts[first] == 1 else f"last {shifts[first]} periods"
        note = (f"in the {last} before the date the group had already moved by "
                f"{estimates[first]:.3g}")
    if note and np.isfinite(change):
        note += f"; the move at the date was {change:.3g}"
    return AnticipationReport(
        shifts, estimates, p_values, p_holm, passed, note, possible, change)


# ---------------------------------------------------------------------------
# side test: this group, or all the others the other way round?
# ---------------------------------------------------------------------------


@dataclass
class SideReport:
    moved: float  # how far the treatment moved by itself in the group
    others_moved: float
    chance: float  # how far shared ups and downs move both sides, exceeded once in ten times
    passed: bool | None  # False: it may be the others whose treatment changed
    note: str = ""


def side_test(panel: CategoricalPanel, discovery: DiDDiscovery) -> SideReport:
    """Was it this group whose treatment changed, or all the others, the other way round?

    A group that rises above the others looks the same to the scan as others that fall below
    the group. The one named is the side that moved more by itself
    (:class:`natex.did.suddds.Sides`), and that is no proof when all units share ups and
    downs: a bad year for everybody hides the rise and makes the others fall. How far such
    years move both sides is read off the average path of all units, from what a line and a
    step at the date leave of it. With fewer than four periods nothing is left to read, and
    the answer has to be the same with and without the drift that was taken out.
    """
    t0, W = float(discovery.t0), float(discovery.window)
    inside = np.asarray(discovery.mask, dtype=bool)
    pid = np.unique(2 * panel.unit + inside, return_inverse=True)[1].reshape(-1)
    sides = Sides(panel, pid, np.ones(panel.n))
    rows = sides.at(t0, W)
    (moved,), (others,) = sides.moves(
        rows[np.unique(pid[inside])].sum(axis=0)[None], rows.sum(axis=0))
    if not np.isfinite(moved + others):
        return SideReport(float(moved), float(others), float("nan"), None,
                          "nobody was seen before and after the date on one of the two sides")
    periods, at = np.unique(panel.t - t0, return_inverse=True)
    before, after = (periods >= -W) & (periods < 0), (periods >= 0) & (periods < W)
    step = after / after.sum() - before / before.sum()
    if sides.drift is not None:
        chance = abs(sides.drift * float(step @ periods))
    else:
        own = panel.theta - (np.bincount(panel.unit, panel.theta) / np.bincount(panel.unit))[
            panel.unit]
        path = np.bincount(at, own) / np.bincount(at)
        X = np.column_stack([np.ones(periods.size), periods, periods >= 0])
        fit, free = np.linalg.pinv(X), periods.size - 3
        left, step = path - X @ (fit @ path), step - (step @ periods) * fit[1]
        chance = float(stats.t.ppf(0.9, free) * np.sqrt(left @ left / free * (step @ step)))
    sure = bool(moved - others > 2.0 * chance)
    return SideReport(float(moved), float(others), chance, sure, "" if sure else (
        f"the treatment moved by {moved:.3g} in this group and by {others:.3g} in the others, and "
        "ups and downs that all units share can make that difference: it may be the others that "
        "changed, the other way round"))
