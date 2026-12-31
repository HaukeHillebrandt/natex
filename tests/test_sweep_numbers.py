"""Numbers and checks of the sweep that a reader takes at their word: gaps before a policy, what
is left without a single unit, how many assignments were larger, intervals that few rows carry."""

import numpy as np
import pandas as pd
import pytest

from natex.sweep.columns import build_table
from natex.sweep.designs import Test as Question
from natex.sweep.did import adoption_effect
from natex.sweep.findings import examine


def _firms(starts, years=12, level=3.0, noise=1.0, seed=0, effect=0.0):
    """A balanced panel in long form. ``starts``: the year in which each firm adopts, or None."""
    rng = np.random.default_rng(seed)
    start = np.array([np.inf if s is None else s for s in starts])
    firm, year = (x.ravel() for x in np.indices((start.size, years)))
    on = year >= start[firm]
    y = (rng.normal(0, level, start.size)[firm] + np.sin(year) + effect * on
         + noise * rng.normal(size=firm.size))
    return pd.DataFrame({"firm": [f"f{i:02d}" for i in firm], "year": 2000 + year,
                         "law": on.astype(int), "y": y})


def _effect(d, seed=0, **options):
    return adoption_effect(d["firm"], d["year"], d["law"], d["y"], np.random.default_rng(seed),
                           **options)


def _finding(d, target="y", seed=0):
    """The policy of ``d`` with all of its checks, whatever its p-value."""
    table = build_table(d)
    t = Question("policy", "year", target, "jump", "law", "firm", 0.0, (0.0, 0.0), (0.0, 0.0),
                 0.0, 0.01, 0.01, float("nan"), 0, len(d), 0, 0, None, None, q_value=0.001)
    f = examine(table, t, np.random.default_rng(seed))
    return f, {c.name: c for c in f.checks}


# ---------------------------------------------------------------------------------------
# gaps before a policy
# ---------------------------------------------------------------------------------------


def test_gaps_before_a_policy_are_as_large_as_they_are():
    """Six of eight firms adopt. Until then they take part in the average that they are compared
    with, which left a quarter of every earlier gap; those afterwards were shown in full."""
    d = _firms([6] * 6 + [None] * 2)
    wide = d.pivot(index="firm", columns="year", values="y").to_numpy()
    gap = wide[:6].mean(axis=0) - wide[6:].mean(axis=0)
    gap -= gap[:6].mean()  # the plain difference-in-differences of every single year
    e = _effect(d)
    assert e.path["event_time"].tolist() == list(range(-6, 6))
    assert e.path["gap"] == pytest.approx(gap)
    assert e.estimate == pytest.approx(gap[6:].mean())
    assert e.trajectories["treated"] - e.trajectories["counterfactual"] == pytest.approx(gap)
    # before the date the line of the comparison is that of the others, moved up or down
    apart = (e.trajectories["counterfactual"] - e.trajectories["control"])[:6]
    assert np.ptp(apart) < 1e-9


def test_gaps_before_are_measured_against_firms_that_have_not_adopted_either():
    """With two dates each group is compared with everybody who does not have the policy yet."""
    d = _firms([4, 4, 4, 8, 8, 8, 8, None, None])
    wide = d.pivot(index="firm", columns="year", values="y").to_numpy()
    start = np.array([4] * 3 + [8] * 4 + [99] * 2)
    want: dict[int, list[float]] = {}
    for s in (4, 8):
        others = [(i, t) for i in range(9) for t in range(12) if start[i] != s and t < start[i]]
        X = np.zeros((len(others), 9 + 12))
        for row, (i, t) in enumerate(others):
            X[row, i] = X[row, 9 + t] = 1.0
        fit = np.linalg.lstsq(X, np.array([wide[cell] for cell in others]), rcond=None)[0]
        for i in np.flatnonzero(start == s):
            rest = wide[i, :s] - fit[9:9 + s]
            for t, r in enumerate(rest - rest.mean()):
                want.setdefault(t - s, []).append(r)
    path = _effect(d).path
    before = {int(k): g for k, g in zip(path["event_time"], path["gap"]) if k < 0}
    assert before == pytest.approx({k: np.mean(want[k]) for k in before})
    assert set(before) == set(range(-8, 0))


@pytest.mark.parametrize("earlier,quiet", [(2.0, False), (0.0, True)])
def test_a_change_as_large_as_the_effect_before_it_is_noticed(earlier, quiet):
    """Seven of nine firms were 2 higher in one earlier year. That is more than the effect of
    1.5, but only two ninths of it were seen."""
    d = _firms([6] * 7 + [None] * 2, noise=0.05, effect=1.5)
    d["y"] += earlier * ((d["firm"] < "f07") & (d["year"] == 2002))
    _, checks = _finding(d)
    assert checks["quiet before"].passed is quiet, checks["quiet before"].detail


@pytest.mark.parametrize("starts", [[6] * 6 + [None] * 3, [4, 4, 6, 6, 8, 8, None, None, None]])
def test_a_drift_before_was_and_is_told_in_full(starts):
    """The slope of the gap before is that of a regression, which knows how much of the time that
    has passed the common years took away. So "parallel before" never shared the fault above."""
    d = _firms(starts, noise=0.0)
    adopts, year = d["firm"].map(d.groupby("firm")["law"].max()), d["year"] - 2000
    start = d["firm"].map(dict(zip(sorted(d["firm"].unique()), starts, strict=True))).fillna(0)
    d["y"] += 0.4 * adopts * year
    e = _effect(d)
    since = (year - start)[(adopts == 1) & (d["law"] == 1)]
    assert e.drift == pytest.approx(e.estimate) and e.drift > 0.4 * since.mean()
