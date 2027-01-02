"""Tests for the panel validation battery (phase-3 task 7).

Covers audit item 1 (+1-rank parametric-bootstrap p-values, per-replica
background refits), item 2 (direct Bernoulli(p_hat) null draws), and item 18
(dependence-preserving nulls; composition/anticipation checks
replacing the information-free McCrary on calendar time), plus power/null
calibration and determinism.
"""

import itertools
import re

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from natex.data.spec import Dataset, DatasetSpec
from natex.data.synthetic_did import make_did_synthetic
from natex.did.panel import CategoricalPanel, build_panel
from natex.did.suddds import DiDDiscovery, SuDDDSResult, suddds_scan
from natex.validate.panel import (
    _clear_steps,
    _monte_carlo_p,
    _own_histories,
    _single_rows,
    anticipation_test,
    composition_test,
    panel_randomization_test,
    side_test,
    switches_once_p,
)

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

# task-6 synthetic config (tests/test_did_benchmarks_small.py) with restarts
# lowered to 4: replicas rerun the full scan Q times, and restarts=4 recovers
# the planted optimum on every calibration seed while halving the runtime.
CFG = dict(n=1500, d=3, V=4, periods=10, tau=10.0, s_dims=2, s_values=2)
SCAN = dict(windows=(3.0,), restarts=4, bins=4, method="single_delta")


def planted_frame(seed: int, n: int = 500, zeta: float = 8.0, binary: bool = False):
    """Small planted panel (as in test_suddds): step zeta on d0 in {1, 3} at t >= 5."""
    rng = np.random.default_rng(seed)
    codes = rng.integers(0, 4, size=(n, 2))
    t = rng.integers(0, 10, size=n).astype(float)
    truth = np.isin(codes[:, 0], [1, 3])
    post = t >= 5.0
    if binary:
        p = 0.2 + 0.6 * (truth & post)
        theta = (rng.random(n) < p).astype(float)
    else:
        theta = rng.normal(0.0, 1.0, size=n) + zeta * (truth & post)
    df = pd.DataFrame(
        {"d0": codes[:, 0], "d1": codes[:, 1], "time": t, "theta": theta}
    )
    spec = DatasetSpec(
        treatment="theta", outcome=None, forcing=[], covariates=["d0", "d1"], time="time"
    )
    return Dataset(df, spec)


def ar1_dataset(seed: int, phi: float = 0.8, n_units: int = 8, T: int = 20, rep: int = 2):
    """AR(1) unit-level panel with NO jump: theta_ut = alpha_u + AR1(phi) + noise."""
    rng = np.random.default_rng(seed)
    rows = []
    for u in range(n_units):
        alpha = rng.normal(0.0, 1.0)
        e = np.empty(T)
        e[0] = rng.normal(0.0, 1.0)
        for k in range(1, T):
            e[k] = phi * e[k - 1] + rng.normal(0.0, np.sqrt(1.0 - phi**2))
        for t in range(T):
            for _ in range(rep):
                g = int(rng.integers(0, 3))
                rows.append((u, float(t), g, alpha + e[t] + 0.2 * rng.normal()))
    df = pd.DataFrame(rows, columns=["unit", "time", "g", "theta"])
    spec = DatasetSpec(
        treatment="theta", outcome=None, forcing=[], covariates=["g"],
        time="time", unit="unit",
    )
    return Dataset(df, spec)


def trend_panel(
    seed: int,
    jump_at: float | None = None,
    jump: float = 4.0,
    n_units: int = 6,
    T: int = 10,
    rep: int = 3,
    noise: float = 0.5,
):
    """Panel with unit effects + linear trend (+ optional persistent pre-jump of units 0-2)."""
    rng = np.random.default_rng(seed)
    rows = []
    for u in range(n_units):
        a = rng.normal(0.0, 1.0)
        for t in range(T):
            for _ in range(rep):
                g = int(rng.integers(0, 2))
                th = a + 0.3 * t + noise * rng.normal()
                if jump_at is not None and t >= jump_at and u < 3:
                    th += jump
                rows.append((u, float(t), g, th))
    df = pd.DataFrame(rows, columns=["unit", "time", "g", "theta"])
    spec = DatasetSpec(
        treatment="theta", outcome=None, forcing=[], covariates=["g"],
        time="time", unit="unit",
    )
    return build_panel(Dataset(df, spec))


def counts_panel(unit: np.ndarray, t: np.ndarray, codes: np.ndarray | None = None):
    """Bare CategoricalPanel for the composition test (theta irrelevant)."""
    n = t.size
    if codes is None:
        codes = np.zeros((n, 0), dtype=np.int64)
        dim_names: list[str] = []
        dim_values: list[np.ndarray] = []
    else:
        dim_names = [f"d{j}" for j in range(codes.shape[1])]
        dim_values = [np.arange(codes[:, j].max() + 1) for j in range(codes.shape[1])]
    return CategoricalPanel(
        codes=codes.astype(np.int64),
        dim_names=dim_names,
        dim_values=dim_values,
        t=t.astype(float),
        theta=np.zeros(n),
        y=None,
        unit=unit.astype(np.int64),
        unit_values=np.unique(unit),
    )


def make_discovery(n: int, t0: float, window: float, method: str = "greedy",
                   model: str = "normal", mask: np.ndarray | None = None) -> DiDDiscovery:
    return DiDDiscovery(
        subset_values={},
        mask=np.ones(n, dtype=bool) if mask is None else mask,
        t0=t0,
        window=window,
        llr=1.0,
        model=model,
        method=method,
    )


# ---------------------------------------------------------------------------
# panel_randomization_test: power / null calibration
# ---------------------------------------------------------------------------


def test_power_planted_zeta8():
    # Calibration (CFG, SCAN, scan rng 1000, test rng 7, Q=19): data seeds
    # 0, 1, 2, 4 give p = 0.05 (= 1/20, the Q=19 minimum; observed LLR
    # 104-125 vs null maxima 12-17). Seed 3's scan converges to a local
    # optimum (obs 10.7, p = 0.50) — the documented Alg 6 multimodality,
    # not a test failure. Seed 0 pinned (obs 125.1, null max 14.7).
    ds, _ = make_did_synthetic(zeta=8.0, rng=np.random.default_rng(0), **CFG)
    res = suddds_scan(ds, rng=np.random.default_rng(1000), **SCAN)
    rep = panel_randomization_test(
        ds, res, Q=19, rng=np.random.default_rng(7), scan_kwargs=SCAN
    )
    assert rep.null_kind == "shifted"
    assert rep.q == 19 and rep.null_max_llrs.shape == (19,)
    assert rep.p_value <= 0.10


def test_null_calibration_zeta0():
    # Same pipeline on zeta=0 data: the observed max LLR is itself a noise
    # max, so p should be well inside (0, 1). Calibration (CFG, SCAN, scan
    # rng 1000, test rng 7, Q=19): data seeds 0-4 give p = 0.45, 0.20, 0.85,
    # 0.75, 0.65 — all >= 0.2. Seed 0 pinned (p = 0.45, margin over 0.2).
    ds, _ = make_did_synthetic(zeta=0.0, rng=np.random.default_rng(0), **CFG)
    res = suddds_scan(ds, rng=np.random.default_rng(1000), **SCAN)
    rep = panel_randomization_test(
        ds, res, Q=19, rng=np.random.default_rng(7), scan_kwargs=SCAN
    )
    assert rep.p_value >= 0.2


def test_replicas_stop_when_the_answer_is_clear_and_the_p_value_stays_valid():
    """Statistics without any effect, 4000 times: p <= a must not come up in more than a."""
    rng = np.random.default_rng(0)
    runs = [_monte_carlo_p(rng.random(), rng.random, 199) for _ in range(4000)]
    p, drawn = np.array([r[0] for r in runs]), np.array([r[1].size for r in runs])
    for a in (0.01, 0.05, 0.1, 0.2, 0.5, 0.9):
        assert np.mean(p <= a) <= a + 3 * np.sqrt(a * (1 - a) / 4000)
    assert np.mean(p <= 0.05) >= 0.04  # and not wasteful
    assert drawn.mean() < 50 and drawn.max() == 199
    assert _monte_carlo_p(1.0, rng.random, 399)[0] == 1 / 400  # nothing ever beats it


def slow_units(kind: str, rng: np.random.Generator, n_units: int = 16, T: int = 14):
    """A quantity that wanders or drifts in every unit on its own: nobody changed a policy."""
    steps = rng.normal(size=(n_units, T))
    if kind == "walk":
        x = np.cumsum(steps, axis=1)
    else:
        x = steps + 0.3 * rng.normal(size=(n_units, 1)) * np.arange(T)
    df = pd.DataFrame({"unit": np.repeat(np.arange(n_units), T).astype(str),
                       "time": np.tile(np.arange(T, dtype=float), n_units), "theta": x.ravel()})
    return Dataset(df, DatasetSpec(treatment="theta", outcome=None, forcing=[], covariates=[],
                                   time="time", unit="unit"))


@pytest.mark.parametrize("kind", ["walk", "drift"])
def test_units_that_wander_or_drift_are_no_policy_change(kind):
    """Audit item 18. Out of 10 tables without any policy, the scan may report one or two at
    p <= .10, not most. One AR(1) process fitted to all units gave 5 (walk) and 9 (drift)."""
    p = []
    for seed in range(10):
        rng = np.random.default_rng(seed)
        ds = slow_units(kind, rng)
        res = suddds_scan(ds, rng=rng)
        p.append(panel_randomization_test(ds, res, Q=9, rng=rng).p_value)
    assert np.sum(np.array(p) <= 0.10) <= 2


def test_iid_noise_is_the_wrong_yardstick_for_slow_units():
    ds = ar1_dataset(seed=1)
    scan_kw = dict(windows=(5.0,), restarts=3, bins=4, method="single_delta")
    res = suddds_scan(ds, rng=np.random.default_rng(0), **scan_kw)
    shifted, iid = (
        panel_randomization_test(ds, res, Q=19, rng=np.random.default_rng(1), scan_kwargs=scan_kw,
                                 null=null)
        for null in ("shifted", "iid"))
    assert (shifted.null_kind, iid.null_kind) == ("shifted", "iid")
    assert iid.p_value == 0.05 < 0.1 <= shifted.p_value


def units_that_step(steps: list[tuple], seed: int = 0, n_units: int = 14, T: int = 18) -> Dataset:
    """An amount per unit and period that moves by ``size`` in ``units`` from ``date`` on, or
    until a second date."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n_units, T)) + rng.normal(0, 3, (n_units, 1))
    for units, date, size, *until in steps:
        x[list(units), date:(until or [T])[0]] += size
    df = pd.DataFrame({"unit": np.repeat([f"u{i:02d}" for i in range(n_units)], T),
                       "time": np.tile(np.arange(T, dtype=float), n_units), "theta": x.ravel()})
    return Dataset(df, DatasetSpec(treatment="theta", outcome=None, forcing=[], covariates=[],
                                   time="time", unit="unit"))


@pytest.mark.parametrize("steps, why", [
    ([([0], 4, 8.0)], "only one unit changed"),
    ([([0], 9, 8.0)], "only one unit changed"),  # in the middle, where every draw is smaller
    ([([0], 7, 8.0, 12)], "only one unit changed"),  # and changed back
    ([(range(4), 5, 4.0), (range(4, 8), 12, 4.0)],
     "few units changed, or not all at the same date"),
    ([([0, 1, 2], 9, 8.0)], ""),
    ([], "")])
def test_a_change_that_stays_in_the_draws_is_named_not_tested(steps, why):
    """The draws keep every change of the data and only move it to another date. One unit that
    jumped by eight standard deviations got p = .4 in this test, which looked like a no, and
    p = .025 if it jumped in the middle of the table: both told the date, not the change."""
    ds = units_that_step(steps)
    res = suddds_scan(ds, rng=np.random.default_rng(0))
    rep = panel_randomization_test(ds, res, Q=39, rng=np.random.default_rng(1))
    assert rep.note.startswith(why) and bool(rep.note) == bool(why) == np.isnan(rep.p_value)
    if why:  # one of the groups is named
        assert res.discoveries[0].subset_values["unit"] in [
            [f"u{i:02d}" for i in units] for units, *_ in steps]
    else:  # three units together stand out, and noise remains a plain no
        assert (rep.p_value <= 0.05) == bool(steps)


def test_when_all_units_but_one_changed_the_reason_does_not_say_that_one_changed():
    """The draws only move the difference between that one and the others, so there is no test."""
    ds = units_that_step([(list(range(1, 14)), 8, 8.0)])
    res = suddds_scan(ds, rng=np.random.default_rng(0))
    assert len(res.discoveries[0].subset_values["unit"]) == 13
    rep = panel_randomization_test(ds, res, Q=39, rng=np.random.default_rng(1))
    assert np.isnan(rep.p_value) and rep.note.startswith("only one unit did not change, and")


def test_a_table_without_units_is_not_told_about_units():
    """Rows are people of nine regions, and one region changes. It is no "unit" that changed."""
    ds = units_that_step([([0], 8, 12.0)])
    people = ds.df_input.loc[np.repeat(np.arange(len(ds.df_input)), 3)].reset_index(drop=True)
    people = people.rename(columns={"unit": "region"})
    ds = Dataset(people, DatasetSpec(treatment="theta", outcome=None, forcing=[],
                                     covariates=["region"], time="time"))
    res = suddds_scan(ds, rng=np.random.default_rng(0))
    note = panel_randomization_test(ds, res, Q=39, rng=np.random.default_rng(1)).note
    assert res.discoveries[0].subset_values == {"region": ["u00"]}
    assert note.startswith("only one combination of values changed") and "unit" not in note


@pytest.mark.parametrize("dates", ["pairs", "each its own"])
def test_the_clear_steps_of_units_are_told_from_slow_moves(dates):
    """Some units step up or down, two rise or fall in a straight line, two wander, others do
    nothing. The common ups and downs hold a part of every step, also when everybody steps."""
    N, T = 14, 16
    rng = np.random.default_rng(0)
    u, t = np.repeat(np.arange(N), T), np.tile(np.arange(T, dtype=float), N)
    changed = u < (6 if dates == "pairs" else 10)
    begins = 4 + 2 * (u // 2) if dates == "pairs" else 3 + u
    steps = 5.0 * (np.where(u % 2, 1, -1) if dates == "pairs" else 1) * changed * (t >= begins)
    lines = 3.0 * u + 0.8 * (t - 7.5) * np.where(u == 10, 1, np.where(u == 11, -1, 0))
    wander = rng.normal(size=(N, T)).cumsum(axis=1).ravel() * (u >= 12)
    df = pd.DataFrame({"unit": u, "time": t,
                       "theta": lines + steps + wander + rng.normal(0, 0.3, N * T)})
    panel = build_panel(Dataset(df, DatasetSpec(
        treatment="theta", outcome=None, forcing=[], covariates=[], time="time", unit="unit")))
    np.testing.assert_allclose(_clear_steps(panel), steps, atol=0.6)


def people(yes_no=False, jump=0.0, seed=0, n=600):
    """Rows are people seen once; columns ``a``, ``b`` and ``c`` have six values each."""
    rng = np.random.default_rng(seed)
    codes, t = rng.integers(0, 6, (n, 3)), rng.integers(0, 10, n)
    level = rng.normal(size=6)[codes[:, 0]] + jump * ((codes[:, 0] < 2) & (t >= 5))
    x = (rng.random(n) < stats.norm.cdf(level)) * 1.0 if yes_no else (
        level + np.exp(codes[:, 1] / 3) * rng.standard_t(3, n))
    df = pd.DataFrame(codes.astype(str), columns=list("abc")).assign(t=t, theta=x)
    return Dataset(df, DatasetSpec(treatment="theta", outcome=None, forcing=[],
                                   covariates=list("abc"), time="t"))


@pytest.mark.parametrize("yes_no", [False, True])
def test_a_draw_for_single_people_keeps_levels_and_who_strays_far(yes_no):
    panel = build_panel(people(yes_no, n=1500))
    draw = _single_rows(panel, np.random.default_rng(1))
    draws = np.array([draw() for _ in range(200)])
    usual = np.mean if yes_no else np.median  # a few extreme people move the mean of their group
    for column, value in itertools.product(range(3), range(6)):
        rows = panel.codes[:, column] == value
        x = panel.theta[rows]
        assert usual(draws[:, rows]) == pytest.approx(usual(x), abs=0.3)
        far = np.abs(draws[:, rows] - usual(x)).mean()  # from 1.2 to 5.4 in ``b``
        assert far == pytest.approx(np.abs(x - usual(x)).mean(), rel=0.4)
    assert not yes_no or set(np.unique(draws)) == {0.0, 1.0}


def test_people_seen_once_are_judged_by_draws_of_single_rows():
    """Two of six values rise together. Moving the histories of the combinations moved nothing,
    since nearly all of them were seen in one period, and every p-value was near one."""
    for jump, significant in ((0.0, False), (12.0, True)):
        ds = people(jump=jump)
        res = suddds_scan(ds, rng=np.random.default_rng(0))
        rep = panel_randomization_test(ds, res, Q=19, rng=np.random.default_rng(0))
        assert rep.null_kind == "rows" and (rep.p_value <= 0.05) == significant


def test_a_replica_keeps_levels_trends_and_common_changes_in_place():
    """Two people per unit and period; lines and shocks for all come back unchanged, and
    what is moved to other dates is each unit's own remainder."""
    rng = np.random.default_rng(0)
    N, T = 6, 12
    u, t = np.repeat(np.arange(N), 2 * T), np.tile(np.repeat(np.arange(T, dtype=float), 2), N)
    person = np.tile([-0.5, 0.5], N * T)
    common = rng.normal(size=T)[t.astype(int)]
    lines = 3.0 * u + 0.4 * u * t + common + person

    def draw(theta):
        df = pd.DataFrame({"unit": u, "time": t, "theta": theta})
        spec = DatasetSpec(treatment="theta", outcome=None, forcing=[], covariates=[],
                           time="time", unit="unit")
        return _own_histories(build_panel(Dataset(df, spec)), rng)()

    np.testing.assert_allclose(draw(lines), lines, atol=1e-6)
    for still in u / 3, u / 7, u * 0.1, 1e6 + t / 3, 0.1 * u * t:  # rounding is no move, nor NaN
        np.testing.assert_allclose(draw(still), still, rtol=1e-9, atol=1e-9)
    size = np.repeat([1.0, 6.0], N // 2)[:, None]
    own = np.repeat(rng.normal(size=(N, T)) * size, 2, axis=1).ravel()
    moved = draw(lines + own) - lines
    np.testing.assert_allclose(moved[::2], moved[1::2], atol=1e-6)  # people stay together
    sd = moved.reshape(N, -1).std(axis=1)
    assert sd[:3].max() < sd[3:].min()  # calm units stay calm, volatile ones volatile
    assert not np.allclose(moved, own)


# ---------------------------------------------------------------------------
# +1-rank rule, determinism, bernoulli dispatch, argument validation
# ---------------------------------------------------------------------------


def own_noise(carry, n_units, T, rng, missing=0.0):
    """Nothing happened; every unit takes ``carry`` of its ups and downs along."""
    x = rng.normal(size=(n_units, T))
    for k in range(1, T):
        x[:, k] = carry * x[:, k - 1] + np.sqrt(1 - carry**2) * x[:, k]
    df = pd.DataFrame({"unit": np.repeat(np.arange(n_units), T),
                       "time": np.tile(np.arange(T, dtype=float), n_units), "theta": x.ravel()})
    return Dataset(df[rng.random(len(df)) >= missing].reset_index(drop=True), DatasetSpec(
        treatment="theta", outcome=None, forcing=[], covariates=[], time="time", unit="unit"))


@pytest.mark.filterwarnings("ignore:Mean of empty slice")
@pytest.mark.parametrize("carry, n_units, T, missing", [
    (0.0, 6, 16, 0.0), (0.5, 14, 8, 0.0), (0.5, 14, 12, 0.3), (0.0, 14, 2, 0.0)])
def test_steps_are_about_as_large_in_the_draws_as_without_a_change(carry, n_units, T, missing):
    """What counts is a step beside how far its unit strays. Squared, short steps were up to 17%
    too small in the draws and long ones up to 48% too large."""
    rng, widths = np.random.default_rng(0), {T // 4 or 1, T // 2}

    def steps(panel, theta):
        """Squared steps within W of a date, averaged over units and dates, beside the variance."""
        x = np.full((n_units, T), np.nan)
        x[panel.unit_values[panel.unit], panel.t.astype(int)] = theta
        x = x - np.nanmean(x, axis=1, keepdims=True)
        x = x - np.nanmean(x, axis=0)
        return [np.nanmean(np.square([np.nanmean(x[:, d:d + W], 1) - np.nanmean(x[:, d - W:d], 1)
                                      for d in range(W, T - W + 1)])) / np.nanmean(x**2)
                for W in widths]

    data, drawn = [], []
    for _ in range(200):
        panel = build_panel(own_noise(carry, n_units, T, rng, missing))
        draw = _own_histories(panel, rng)
        data.append(steps(panel, panel.theta))
        drawn.append(np.mean([steps(panel, draw()) for _ in range(5)], axis=0))
    ratio = np.mean(drawn, axis=0) / np.mean(data, axis=0)
    assert np.all((0.9 < ratio) & (ratio < 1.15)), ratio


@pytest.mark.parametrize("carry, n_units, T", [(0.5, 14, 5), (0.5, 6, 5), (0.0, 6, 16)])
def test_few_units_or_periods_give_no_more_false_alarms(carry, n_units, T):
    """p <= .2 came out in 18, 21 and 25 of 60 tables in which nothing happened."""
    p = []
    for seed in range(60):
        rng = np.random.default_rng(seed)
        ds = own_noise(carry, n_units, T, rng)
        res = suddds_scan(ds, rng=rng)
        p.append(panel_randomization_test(ds, res, Q=19, rng=rng).p_value)
    assert np.sum(np.array(p) <= 0.05) <= 6 and np.sum(np.array(p) <= 0.2) <= 15, p


def test_plus_one_rank_exact_value():
    # Planted zeta=8 dominates every null replica, so with Q=4 the +1-rank
    # p-value is exactly (1 + 0) / (4 + 1) = 1/5 (audit item 1). Calibration
    # (scan rng 0, test rng 2): data seeds 0-4 all give observed 16.9-96.7
    # strictly above null maxima 12.0-19.8, p = 0.2. Seed 0 pinned
    # (obs 88.4 vs null max 19.8).
    ds = planted_frame(seed=0)
    scan_kw = dict(windows=(3.0,), restarts=3, method="single_delta")
    res = suddds_scan(ds, rng=np.random.default_rng(0), **scan_kw)
    rep = panel_randomization_test(
        ds, res, Q=4, rng=np.random.default_rng(2), scan_kwargs=scan_kw
    )
    assert np.all(rep.null_max_llrs < rep.observed_max_llr)
    assert rep.p_value == 1.0 / 5.0


def test_determinism_same_seed():
    ds = planted_frame(seed=5, n=300)
    scan_kw = dict(windows=(3.0,), restarts=2, method="greedy")
    res = suddds_scan(ds, rng=np.random.default_rng(0), **scan_kw)

    def run():
        return panel_randomization_test(
            ds, res, Q=3, rng=np.random.default_rng(11), scan_kwargs=scan_kw
        )

    a, b = run(), run()
    np.testing.assert_array_equal(a.null_max_llrs, b.null_max_llrs)
    assert a.p_value == b.p_value


def test_bernoulli_auto_null():
    # audit item 2: binary theta -> auto null is direct Bernoulli(p_hat).
    ds = planted_frame(seed=9, n=400, binary=True)
    scan_kw = dict(windows=(3.0,), restarts=2, method="greedy")
    res = suddds_scan(ds, rng=np.random.default_rng(1), **scan_kw)
    assert res.model == "bernoulli"
    rep = panel_randomization_test(
        ds, res, Q=5, rng=np.random.default_rng(3), scan_kwargs=scan_kw
    )
    assert rep.null_kind == "bernoulli"
    assert 0.0 < rep.p_value <= 1.0
    assert np.all(np.isfinite(rep.null_max_llrs))


def test_issue_14_degenerate_bernoulli_replica_scores_empty_supremum():
    """Issue #14: with a rare binary treatment, a Bernoulli(p_hat) replica draw
    can be all-zero; the per-replica background refit then crashed inside
    sklearn ('needs samples of at least 2 classes'). A one-class draw admits
    no scoreable split, so it scores 0.0 — the supremum over an empty
    candidate set, the same documented convention as a no-discovery replica —
    and the test completes."""
    theta = np.zeros(12)
    theta[5] = 1.0  # a single treated record: p_hat ~ 1/12 per record
    df = pd.DataFrame(
        {
            "g": [0, 1] * 6,
            "time": np.tile(np.arange(6, dtype=float), 2),
            "theta": theta,
        }
    )
    spec = DatasetSpec(
        treatment="theta", outcome=None, forcing=[], covariates=["g"], time="time"
    )
    ds = Dataset(df, spec)
    # g has one value per date here, so that it is used only on request
    scan_kw = dict(windows=(3.0,), restarts=2, method="greedy", dims=["g"])
    res = suddds_scan(ds, rng=np.random.default_rng(0), **scan_kw)
    assert res.model == "bernoulli" and len(res.discoveries) == 1
    # Seed 2 draws an all-zero replica (seeds 2-4 crashed before the fix).
    rep = panel_randomization_test(
        ds, res, Q=1, rng=np.random.default_rng(2), scan_kwargs=scan_kw
    )
    assert rep.null_max_llrs.tolist() == [0.0]
    # One record explains less than it costs to name a group: finding nothing (0.0) is better.
    assert res.discoveries[0].llr < 0.0 and rep.p_value == 1.0


def test_issue_13_replicas_search_the_observed_scan_config():
    # Issue #13: with scan_kwargs omitted, the fitted-null background and
    # every replica scan silently used hardcoded bins=4/dims=None/degree=1
    # regardless of what produced the observed max-LLR — replicas searching a
    # smaller space than the observed scan understate the null maximum and
    # give anti-conservative p-values. Defaults must come from the RESOLVED
    # config recorded on the SuDDDSResult; scan_kwargs stays as an override.
    ds = planted_frame(seed=0)
    # (bins=2 would mix treated and untreated values and leave no comparison group)
    scan_kw = dict(windows=(3.0,), restarts=2, method="greedy", bins=3, degree=0)
    res = suddds_scan(ds, rng=np.random.default_rng(0), **scan_kw)
    assert (res.bins, res.degree) == (3, 0)
    assert res.dims is None
    assert (res.min_side, res.n_rho, res.exhaustive_max_values) == (3, 10, 12)
    implicit = panel_randomization_test(ds, res, Q=9, rng=np.random.default_rng(3))
    explicit = panel_randomization_test(
        ds, res, Q=9, rng=np.random.default_rng(3), scan_kwargs=scan_kw
    )
    np.testing.assert_array_equal(implicit.null_max_llrs, explicit.null_max_llrs)
    assert implicit.p_value == explicit.p_value


def test_randomization_invalid_arguments():
    ds = planted_frame(seed=5, n=200)
    scan_kw = dict(windows=(3.0,), restarts=2, method="greedy")
    res = suddds_scan(ds, rng=np.random.default_rng(0), **scan_kw)
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError):
        panel_randomization_test(ds, res, Q=19, rng=None, scan_kwargs=scan_kw)
    with pytest.raises(ValueError):
        panel_randomization_test(ds, res, Q=0, rng=rng, scan_kwargs=scan_kw)
    with pytest.raises(ValueError):
        panel_randomization_test(ds, res, Q=19, rng=rng, scan_kwargs=scan_kw, null="bogus")
    with pytest.raises(ValueError):  # bernoulli null on a normal-model result
        panel_randomization_test(ds, res, Q=19, rng=rng, scan_kwargs=scan_kw, null="bernoulli")
    empty = SuDDDSResult(
        discoveries=[], model="normal", method="greedy", windows=(3.0,), restarts=1
    )
    with pytest.raises(ValueError):
        panel_randomization_test(ds, empty, Q=19, rng=rng, scan_kwargs=scan_kw)
    fake_bern = SuDDDSResult(
        discoveries=[make_discovery(ds.n, 5.0, 3.0, model="bernoulli")],
        model="bernoulli", method="greedy", windows=(3.0,), restarts=1,
    )
    with pytest.raises(ValueError):  # dependence-preserving null needs the normal model
        panel_randomization_test(ds, fake_bern, Q=19, rng=rng, null="shifted")


def test_shifted_histories_require_two_units():
    # spec.unit set but constant -> a single unit; unit-level draws undefined.
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {
            "g": rng.integers(0, 3, size=80),
            "time": np.tile(np.arange(10.0), 8),
            "theta": rng.normal(size=80),
            "unit": np.zeros(80, dtype=int),
        }
    )
    spec = DatasetSpec(
        treatment="theta", outcome=None, forcing=[], covariates=["g"],
        time="time", unit="unit",
    )
    ds = Dataset(df, spec)
    fake = SuDDDSResult(
        discoveries=[make_discovery(ds.n, 5.0, 3.0)],
        model="normal", method="greedy", windows=(3.0,), restarts=1,
    )
    with pytest.raises(ValueError):
        panel_randomization_test(ds, fake, Q=2, rng=np.random.default_rng(1))


# ---------------------------------------------------------------------------
# composition_test (audit 18 replacement for McCrary-on-time)
# ---------------------------------------------------------------------------


def _balanced(n_units: int = 10, T: int = 10, rep: int = 3):
    unit = np.repeat(np.arange(n_units), T * rep)
    t = np.tile(np.repeat(np.arange(T, dtype=float), rep), n_units)
    return unit, t


def test_composition_balanced_passes():
    unit, t = _balanced()
    panel = counts_panel(unit, t)
    rep = composition_test(panel, make_discovery(panel.n, t0=5.0, window=3.0))
    assert rep.p_value >= 0.99
    assert rep.passed
    assert rep.table.shape == (10, 2)
    assert np.all(rep.table.sum(axis=1) > 0)


def test_composition_attrition_fails():
    # Half the units stop reporting at T0: their post-window counts are 0.
    unit, t = _balanced()
    keep = ~((unit >= 5) & (t >= 5.0))
    panel = counts_panel(unit[keep], t[keep])
    rep = composition_test(panel, make_discovery(panel.n, t0=5.0, window=3.0))
    assert rep.p_value <= 0.01
    assert not rep.passed


def test_composition_by_profile():
    unit, t = _balanced(n_units=4)
    codes = (unit[:, None] % 2).astype(np.int64)  # two profiles
    panel = counts_panel(unit, t, codes=codes)
    rep = composition_test(panel, make_discovery(panel.n, t0=5.0, window=3.0), by="profile")
    assert rep.table.shape == (2, 2)
    assert rep.passed


def test_issue_16_composition_counts_restricted_to_discovery_mask():
    # Issue #16: counts must be taken INSIDE the discovery's subset mask.
    # Masked units 0-1 are perfectly balanced pre/post; out-of-mask units 2-11
    # exist pre-period only. The discovery is internally stable, so the test
    # must pass, with exactly the p-value of the mask-only panel.
    unit_m, t_m = _balanced(n_units=2)
    unit_o, t_o = _balanced(n_units=10)
    keep_o = t_o < 5.0  # out-of-mask units: pre-only (total post attrition)
    unit = np.concatenate([unit_m, unit_o[keep_o] + 2])
    t = np.concatenate([t_m, t_o[keep_o]])
    panel = counts_panel(unit, t)
    mask = unit < 2
    rep = composition_test(panel, make_discovery(panel.n, t0=5.0, window=5.0, mask=mask))
    assert rep.table.shape == (2, 2)
    assert rep.passed
    panel_only = counts_panel(unit_m, t_m)
    rep_only = composition_test(panel_only, make_discovery(panel_only.n, t0=5.0, window=5.0))
    assert rep.p_value == rep_only.p_value


def test_issue_16_composition_masked_subgroup_attrition_detected():
    # Issue #16 (dilution direction): one of two masked units vanishes post.
    # Stable out-of-mask units must not dilute the signal via df inflation.
    unit_m, t_m = _balanced(n_units=2)
    keep_m = ~((unit_m == 1) & (t_m >= 5.0))  # masked unit 1: no post records
    unit_o, t_o = _balanced(n_units=50)
    unit = np.concatenate([unit_m[keep_m], unit_o + 2])
    t = np.concatenate([t_m[keep_m], t_o])
    panel = counts_panel(unit, t)
    mask = unit < 2
    rep = composition_test(panel, make_discovery(panel.n, t0=5.0, window=5.0, mask=mask))
    assert rep.p_value <= 0.01
    assert not rep.passed


def test_issue_16_composition_single_masked_unit_total_attrition_is_degenerate():
    # Issue #16: a single masked unit with total post attrition leaves an empty
    # post column inside the mask: not computable, never a pass borrowed from
    # balanced out-of-mask units.
    unit_m, t_m = _balanced(n_units=1)
    keep_m = t_m < 5.0
    unit_o, t_o = _balanced(n_units=50)
    unit = np.concatenate([unit_m[keep_m], unit_o + 1])
    t = np.concatenate([t_m[keep_m], t_o])
    panel = counts_panel(unit, t)
    mask = unit < 1
    rep = composition_test(panel, make_discovery(panel.n, t0=5.0, window=5.0, mask=mask))
    assert np.isnan(rep.p_value)
    assert not rep.passed


def test_composition_of_a_single_unit_cannot_shift():
    # one treated state observed before and after: who is in the group cannot change
    unit, t = _balanced(n_units=1)
    panel = counts_panel(unit, t)
    rep = composition_test(panel, make_discovery(panel.n, t0=5.0, window=3.0))
    assert np.isnan(rep.p_value)
    assert rep.passed is True and "one unit" in rep.note


def test_composition_without_a_second_side_is_not_computable():
    # empty post column (window beyond the data): neither passed nor failed
    unit, t = _balanced(n_units=4)
    panel = counts_panel(unit, t)
    rep = composition_test(panel, make_discovery(panel.n, t0=12.0, window=3.0))
    assert np.isnan(rep.p_value)
    assert rep.passed is None and rep.note
    with pytest.raises(ValueError):
        composition_test(panel, make_discovery(panel.n, 5.0, 3.0), by="bogus")


# ---------------------------------------------------------------------------
# anticipation_test (audit 18: pre-period placebo jumps, Holm-corrected)
# ---------------------------------------------------------------------------


def test_anticipation_smooth_pre_period_passes():
    # trend_panel, group = units 0-2 of 6, t0 = 6: every seed 0-4 passes, the planted jump
    # below fails on every seed. Seed 0 pinned.
    panel = trend_panel(seed=0)
    rep = anticipation_test(panel, make_discovery(panel.n, 6.0, 2.0, mask=panel.unit < 3))
    assert rep.shifts == (1, 2, 3, 5)
    usable = ~np.isnan(rep.p_holm)
    assert usable.all()
    assert np.all(rep.p_holm[usable] > 0.05)
    assert rep.passed


def test_anticipation_pre_jump_fails():
    # persistent +4 jump planted at t = 4 = T0 - 2 periods, well inside pre-data
    panel = trend_panel(seed=0, jump_at=4.0)
    rep = anticipation_test(panel, make_discovery(panel.n, 6.0, 2.0, mask=panel.unit < 3))
    assert np.nanargmin(rep.p_holm) == 1 and rep.p_holm[1] <= 0.05  # two periods before
    assert rep.estimates[1] == pytest.approx(4.0, abs=0.5)
    assert not rep.passed


def post_jump_panel(seed: int, jump: float, T: int = 12, t0: float = 6.0):
    """Smooth linear pre-trend; ``jump`` added to units 0-2 from t0 on.

    The SAME seed consumes the SAME rng draws regardless of ``jump``, so two
    panels differing only in ``jump`` share their pre-period records exactly.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for u in range(6):
        for t in range(T):
            for _ in range(2):
                g = int(rng.integers(0, 2))
                th = 0.2 * t + 0.1 * rng.normal() + (jump if t >= t0 and u < 3 else 0.0)
                rows.append((u, float(t), g, th))
    df = pd.DataFrame(rows, columns=["unit", "time", "g", "theta"])
    spec = DatasetSpec(
        treatment="theta", outcome=None, forcing=[], covariates=["g"],
        time="time", unit="unit",
    )
    return build_panel(Dataset(df, spec))


def test_issue_12_post_jump_cannot_leak_into_anticipation():
    # Issue #12: a trend fitted on the FULL panel absorbed the post jump and left a systematic
    # pre-period residual that read as spurious early jumps. Only records before T0 may count,
    # so the report is the same with a jump of 0 and of 5.
    panel_null = post_jump_panel(seed=0, jump=0.0)
    panel_jump = post_jump_panel(seed=0, jump=5.0)
    disc = make_discovery(panel_jump.n, t0=6.0, window=2.0, mask=panel_jump.unit < 3)
    rep_null = anticipation_test(panel_null, disc)
    rep_jump = anticipation_test(panel_jump, disc)
    np.testing.assert_array_equal(rep_null.estimates, rep_jump.estimates)
    np.testing.assert_array_equal(rep_null.p_values, rep_jump.p_values)
    np.testing.assert_array_equal(rep_null.p_holm, rep_jump.p_holm)
    assert np.isfinite(rep_jump.p_holm).all() and rep_jump.passed  # nothing moved early


def test_issue_12_single_pre_period_time_is_not_computable():
    # Fewer than 2 distinct pre-period times admit no pre-period refit and no
    # placebo cutoff: all-NaN report, neither passed nor failed.
    panel = post_jump_panel(seed=0, jump=0.0)
    disc = make_discovery(panel.n, t0=1.0, window=2.0)
    rep = anticipation_test(panel, disc)
    assert np.all(np.isnan(rep.estimates))
    assert np.all(np.isnan(rep.p_values)) and np.all(np.isnan(rep.p_holm))
    assert rep.passed is None and rep.note


@pytest.mark.parametrize("before,after", [(0, 1), (1, 0), (0, 3), (5, 8), (0.1, 0.2), (-1, 0)])
def test_a_policy_that_is_constant_before_adoption_passes_whatever_its_code(before, after):
    # The textbook policy column: nothing moves before the date, so nobody can have moved
    # early. A pre-period of zeros used to fail and one of ones to pass.
    t = np.tile(np.arange(12, dtype=float), 6)
    unit = np.repeat(np.arange(6), 12)
    on = (unit < 3) & (t >= 6.0)
    df = pd.DataFrame({"unit": unit, "time": t, "g": (unit < 3).astype(int),
                       "theta": np.where(on, after, before).astype(float)})
    spec = DatasetSpec(treatment="theta", outcome=None, forcing=[], covariates=["g"],
                       time="time", unit="unit")
    panel = build_panel(Dataset(df, spec))
    rep = anticipation_test(panel, make_discovery(panel.n, t0=6.0, window=3.0))
    assert rep.passed is True and "constant" in rep.note
    assert np.all(np.isnan(rep.p_holm))


@pytest.mark.parametrize("model", ["bernoulli", "normal"])
def test_issue_12_a_pre_period_of_zeros_passes(model):
    # A binary treatment that is identically 0 before T0 answers the question whatever model
    # found it: nothing moved, so there is nothing to estimate (NaN) and the check passes.
    rng = np.random.default_rng(4)
    t = np.tile(np.arange(12, dtype=float), 6)
    df = pd.DataFrame(
        {
            "unit": np.repeat(np.arange(6), 12),
            "time": t,
            "g": rng.integers(0, 2, size=t.size),
            "theta": (t >= 6.0).astype(float),
        }
    )
    spec = DatasetSpec(
        treatment="theta", outcome=None, forcing=[], covariates=["g"],
        time="time", unit="unit",
    )
    panel = build_panel(Dataset(df, spec))
    rep = anticipation_test(panel, make_discovery(panel.n, t0=6.0, window=2.0, model=model))
    assert np.all(np.isnan(rep.estimates))
    assert np.all(np.isnan(rep.p_values)) and np.all(np.isnan(rep.p_holm))
    assert rep.passed is True and "constant" in rep.note


def test_anticipation_insufficient_support_is_nan():
    # shift=6 takes all six periods before T0: nothing earlier to compare them with -> NaN p,
    # excluded from Holm; with no usable shift the check could not be run.
    panel = trend_panel(seed=0)
    disc = make_discovery(panel.n, t0=6.0, window=2.0, mask=panel.unit < 3)
    rep = anticipation_test(panel, disc, shifts=(6,))
    assert np.isnan(rep.p_values[0]) and np.isnan(rep.p_holm[0])
    assert np.isnan(rep.estimates[0])
    assert rep.passed is None


def test_anticipation_invalid_arguments():
    panel = trend_panel(seed=0)
    disc = make_discovery(panel.n, t0=6.0, window=2.0)
    with pytest.raises(ValueError):
        anticipation_test(panel, disc, shifts=())
    with pytest.raises(ValueError):
        anticipation_test(panel, disc, shifts=(0,))
    with pytest.raises(ValueError):
        anticipation_test(panel, disc, alpha=0.0)


def quiet(seed, shared=0.0, carry=0.0, early=0.0, since=10, n_units=16, treated=4, periods=20,
          loud=1.0, gone=None):
    """The check on a dose that jumps by 3 at period 10 in the first units, and there by ``early``
    already from period ``since`` on. ``shared``: a shock per period that hits everybody alike;
    ``carry``: how much of its own ups and downs a unit takes along to the next period."""
    rng = np.random.default_rng(seed)
    own = rng.normal(0, 0.5, (n_units, periods))
    for k in range(1, periods):
        own[:, k] = carry * own[:, k - 1] + np.sqrt(1 - carry**2) * own[:, k]
    own[:treated] *= loud
    u, t = np.indices(own.shape)
    x = own + rng.normal(0, 3, (n_units, 1)) + shared * rng.normal(size=periods)
    x += (u < treated) * np.where(t >= 10, 3.0, np.where(t >= since, early, 0.0))
    df = pd.DataFrame({"unit": u.ravel(), "t": t.ravel(), "dose": x.ravel()})
    df = df if gone is None else df[~gone(df)]
    panel = build_panel(Dataset(df, DatasetSpec(treatment="dose", outcome=None, forcing=[],
                                                covariates=[], time="t", unit="unit")))
    group = panel.unit_values[panel.unit] < treated
    return anticipation_test(panel, make_discovery(panel.n, 10.0, 10.0, mask=group))


@pytest.mark.parametrize("table", [
    {}, dict(shared=2.0), dict(carry=0.8), dict(shared=2.0, carry=0.5, treated=1, n_units=4),
    dict(shared=2.0, treated=1, n_units=2), dict(loud=3.0), dict(carry=0.8, treated=15),
    dict(carry=0.95, treated=15),
], ids=str)
def test_what_hits_everybody_is_no_early_move_of_the_group(table):
    """Nothing happens before the date, so about 95 of 100 tables have to pass. The group's own
    path passed in 97, and in only 71 once a shock of 2 per period hit all units alike. Slow
    swings show in how far apart the units move: one unit outside cannot show it, the group can."""
    assert np.mean([quiet(seed, **table).passed for seed in range(100)]) >= 0.88


@pytest.mark.parametrize("shared", [0.0, 2.0])
@pytest.mark.parametrize("since", [8, 5])
def test_an_early_move_shows_in_the_gap_to_the_others(since, shared):
    """The group rises by half of its jump two or five periods early. Up to 39 of 100 passed."""
    assert np.mean([quiet(s, shared, early=1.5, since=since).passed for s in range(60)]) <= 0.02


def test_a_passed_check_says_how_large_an_early_move_can_still_have_been():
    """A fifth of the jump, one period early, passes in every second table. "Passed" alone hid
    that, so the largest early move that is not ruled out stands beside the move at the date."""
    early = [quiet(s, early=0.6, since=9) for s in range(100)]
    passed = [r for r in early if r.passed]
    assert 30 <= len(passed) <= 80  # the check alone cannot tell
    assert np.mean([r.possible >= 0.6 for r in early]) >= 0.93
    assert np.median([r.change for r in early]) == pytest.approx(3.0, abs=0.2)
    for r in passed:
        assert f"an earlier move of up to {r.possible:.3g} cannot be ruled out" in r.note
        assert f"the move at the date was {r.change:.3g}" in r.note
    # more units and periods rule out more
    assert np.median([quiet(s, n_units=60, treated=20, loud=1.0).possible for s in range(20)]) < 0.5


def test_a_failed_check_says_when_and_how_far_the_group_had_moved():
    r = quiet(0, early=1.5, since=8)
    assert r.passed is False
    said = re.search(
        r"in the last (\d) periods before the date the group had already moved by ([\d.]+)", r.note)
    assert said and int(said[1]) in (1, 2, 3) and 0.9 < float(said[2]) < 2.1
    alone = quiet(0, early=3.0, since=9)
    assert alone.passed is False and "in the last period before the date" in alone.note


def test_an_early_move_is_measured_against_what_the_others_did():
    """A treatment without any noise: nothing is left open, so nothing has to be said."""
    u, t = np.indices((8, 12))
    for early in (0.0, 0.5):
        x = np.arange(8.0)[:, None] + np.sin(t) + (u < 3) * np.where(t >= 6, 2.0, early * (t == 5))
        df = pd.DataFrame({"unit": u.ravel(), "t": t.ravel(), "dose": x.ravel()})
        panel = build_panel(Dataset(df, DatasetSpec(treatment="dose", outcome=None, forcing=[],
                                                    covariates=[], time="t", unit="unit")))
        group = panel.unit_values[panel.unit] < 3
        r = anticipation_test(panel, make_discovery(panel.n, 6.0, 3.0, mask=group))
        assert r.passed is (early == 0) and r.possible == pytest.approx(early, abs=1e-9)
        assert r.note == ("" if r.passed else "in the last period before the date the group had "
                          "already moved by 0.5; the move at the date was 1.83")


def test_two_waves_before_the_date_are_enough_with_many_people():
    """What single people do between the two waves is the yardstick."""
    def earlier(d):
        return d["t"] < 8

    assert np.mean([quiet(s, n_units=300, treated=60, gone=earlier).passed
                    for s in range(40)]) >= 0.88
    assert not any(quiet(s, n_units=300, treated=60, gone=earlier, early=0.7, since=9).passed
                   for s in range(20))


def test_who_enters_late_does_not_look_like_an_early_move():
    """Half of the group enters three periods before the date, on levels of its own (they differ
    by 3 from unit to unit), so the plain average of the group jumps then."""
    def late(d):
        return (d["unit"] < 2) & (d["t"] < 7)

    assert np.mean([quiet(s, shared=2.0, gone=late).passed for s in range(60)]) >= 0.88


def test_a_group_without_others_cannot_be_checked():
    panel = trend_panel(seed=0)
    rep = anticipation_test(panel, make_discovery(panel.n, t0=6.0, window=2.0))
    assert rep.passed is None and "compare" in rep.note
    assert np.isnan(rep.p_holm).all() and np.isnan(rep.estimates).all()


# ---------------------------------------------------------------------------
# a policy that switches once per unit: exact, from the order within units
# ---------------------------------------------------------------------------


def policy_table(paths: list[list[int]]) -> Dataset:
    """One unit per row of 0/1 values, one column per period."""
    u, t = np.indices(np.shape(paths))
    df = pd.DataFrame({"unit": u.ravel(), "t": t.ravel().astype(float),
                       "law": np.ravel(paths).astype(float)})
    return Dataset(df, DatasetSpec(treatment="law", outcome=None, forcing=[], covariates=[],
                                   time="t", unit="unit"))


def test_the_order_of_a_clean_policy_has_an_exact_p_value():
    # Two units with two ones among four periods each: 6 x 6 orders, and two of them are
    # clean roll-outs (all ones last, or all first).
    assert switches_once_p(build_panel(policy_table([[0, 0, 1, 1]] * 2))) == pytest.approx(2 / 36)
    assert switches_once_p(build_panel(policy_table([[1, 1, 0, 0]] * 2))) == pytest.approx(2 / 36)
    assert switches_once_p(build_panel(policy_table([[0, 1, 0, 1]] * 2))) is None  # on and off
    assert switches_once_p(build_panel(policy_table([[0, 0, 1, 1], [1, 1, 0, 0]]))) is None
    assert switches_once_p(build_panel(policy_table([[0, 0], [1, 1]]))) is None  # nobody moved


def test_one_adopter_is_not_judged_by_gaussian_noise():
    # A single unit that switched once in 16 years got p = 1.0 from simulated noise.
    ds = policy_table([[0] * 8 + [1] * 8] + [[0] * 16] * 9)
    res = suddds_scan(ds, model="normal", degree=0, rng=np.random.default_rng(0))
    assert res.discoveries[0].subset_values == {"unit": [0]} and res.discoveries[0].t0 == 8.0
    rep = panel_randomization_test(ds, res, Q=9, rng=np.random.default_rng(1))
    assert rep.null_kind == "order" and rep.p_value == pytest.approx(2 / 12870)


# ---------------------------------------------------------------------------
# side_test: did this group change, or all the others, the other way round?
# ---------------------------------------------------------------------------


def shared_panel(shared, treated=4, noise=1.0, seed=0, since=10, seen=None):
    """16 units whose doses follow one ``shared`` path; some jump by 3 in period ``since``."""
    rng = np.random.default_rng(seed)
    u, t = np.indices((16, len(shared)))
    x = np.asarray(shared) + rng.normal(0, 3, (16, 1)) + rng.normal(0, noise, u.shape)
    x = x + 3.0 * ((u < treated) & (t >= since))
    df = pd.DataFrame({"unit": u.ravel(), "t": t.ravel(), "dose": x.ravel()})
    df = df if seen is None else df[seen(df)]
    panel = build_panel(Dataset(df, DatasetSpec(treatment="dose", outcome=None, forcing=[],
                                                covariates=[], time="t", unit="unit")))
    return panel, panel.unit_values[panel.unit] < treated


@pytest.mark.parametrize("treated", [1, 4, 12])
@pytest.mark.parametrize("slope", [-0.3, 0.0, 0.3])
def test_it_is_clear_who_changed_when_nothing_else_moves(slope, treated):
    panel, group = shared_panel(slope * np.arange(20), treated=treated, noise=0.5)
    rep = side_test(panel, make_discovery(panel.n, 10.0, 5.0, mask=group))
    assert rep.passed is True and rep.note == "" and rep.moved > 2 * rep.others_moved
    assert side_test(panel, make_discovery(panel.n, 10.0, 5.0, mask=~group)).passed is False


def test_bad_years_for_everybody_leave_open_who_changed():
    """A fall of .3 a year and good and bad years in all units: the group's jump of 3 can look
    like a fall of all the others. Then the answer has to be: not clear."""
    turned, said, clear = 0, 0, 0
    for seed in range(60):
        rng = np.random.default_rng(100 + seed)
        for size in (2.0, 0.25):
            panel, group = shared_panel(rng.normal(0, size, 20) - 0.3 * np.arange(20), seed=seed)
            rep = side_test(panel, make_discovery(panel.n, 10.0, 5.0, mask=group))
            if size == 0.25:
                clear += rep.passed
            elif rep.moved < rep.others_moved:  # the scan would have named the others
                turned += 1
                said += not side_test(panel, make_discovery(panel.n, 10.0, 5.0, mask=~group)).passed
    assert turned >= 8 and said >= 0.9 * turned  # 13 and 13
    assert clear >= 57  # 60


@pytest.mark.parametrize(("fall", "clear"), [(0.0, True), (0.5, True), (2.0, False)])
def test_with_few_periods_the_answer_must_not_hang_on_the_drift(fall, clear):
    """Three periods: without the fall of all units the group moved by 3 - 1.5 * fall."""
    panel, group = shared_panel(-fall * np.arange(3), since=1, noise=0.1)
    rep = side_test(panel, make_discovery(panel.n, 1.0, 2.0, mask=group))
    assert rep.moved > rep.others_moved and rep.passed is clear
    assert ("may be the others" in rep.note) is not clear


def test_a_side_that_nobody_saw_before_and_after():
    panel, group = shared_panel(np.zeros(8), since=4, seen=lambda d: (d.unit < 4) | (d.t >= 4))
    rep = side_test(panel, make_discovery(panel.n, 4.0, 4.0, mask=group))
    assert rep.passed is None and np.isnan(rep.others_moved) and "nobody was seen" in rep.note
