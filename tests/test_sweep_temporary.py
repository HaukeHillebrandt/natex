"""Rules that come and go: a tax holiday, a lockdown, a shutdown.

The effect is measured while the rule is in force. What happens after its end is the best check
there is: an effect of the rule should go away with it.
"""

import numpy as np
import pandas as pd
import pytest

from natex.sweep.columns import build_table
from natex.sweep.designs import plan, run_job
from natex.sweep.runner import sweep


def _holiday(effect=3.0, stays=0.0, units=24, with_it=8, seed=0, start=8, stop=11, periods=18):
    """Some towns drop a tax in the same three of eighteen years."""
    rng = np.random.default_rng(seed)
    level, common = rng.normal(0, 3, units), rng.normal(0, 1, periods).cumsum()
    rows = []
    for u in range(units):
        for t in range(periods):
            on = int(u < with_it and start <= t < stop)
            after = u < with_it and t >= stop
            rows.append((f"town {u:02d}", 2000 + t, on,
                         level[u] + common[t] + effect * on + stays * after + rng.normal()))
    return pd.DataFrame(rows, columns=["town", "year", "tax_holiday", "shops"])


def _policy(result):
    return next(f for f in result.findings if f.test.design == "policy")


def test_the_effect_of_a_tax_holiday_ends_with_it():
    f = _policy(sweep(_holiday()))
    assert (f.test.group, f.test.target) == ("tax_holiday", "shops")
    assert f.effect.ci[0] < 3.0 < f.effect.ci[1] and f.effect.estimate > 2
    assert f.headline == "A rise in shops while tax_holiday is in force"
    assert "2008" in f.sentence and "2010" in f.sentence  # from the first to the last year
    gone = next(c for c in f.checks if c.name == "gone afterwards")
    assert gone.passed
    assert f.grade == "strong", [(c.name, c.passed, c.detail) for c in f.checks]


def test_a_change_that_stays_is_held_against_the_rule():
    f = _policy(sweep(_holiday(stays=3.0)))
    gone = next(c for c in f.checks if c.name == "gone afterwards")
    assert gone.passed is False and f.grade != "strong"


def test_a_rebound_supports_the_story():
    """Purchases that were brought forward are missing afterwards."""
    f = _policy(sweep(_holiday(stays=-2.0)))
    assert next(c for c in f.checks if c.name == "gone afterwards").passed


def test_a_rule_still_in_force_has_no_afterwards():
    f = _policy(sweep(_holiday(stop=18)))
    assert "once tax_holiday switches on" in f.headline
    assert not any(c.name == "gone afterwards" for c in f.checks)


def test_a_suspended_rule_is_a_rule_too():
    df = _holiday()
    df["tax"] = 1 - df.pop("tax_holiday")
    df.loc[df.town > "town 11", "tax"] = 1  # it applies everywhere else, all the time
    f = _policy(sweep(df))
    assert f.effect.estimate > 2 and "end of tax" in f.test.group
    assert "tax" in f.headline and "suspended" in f.headline


def test_one_period_is_enough():
    df = _holiday(effect=5.0, start=10, stop=11)
    f = _policy(sweep(df, targets=["shops"], groups=["tax_holiday"]))
    assert f.effect.estimate > 3 and next(
        c for c in f.checks if c.name == "gone afterwards").passed


def test_what_comes_and_goes_at_any_time_is_no_rule_unless_somebody_says_so():
    rng = np.random.default_rng(1)
    df = _holiday(effect=0.0)
    start = {u: rng.integers(3, 14) for u in df.town.unique()[:12]}
    df["member"] = [int(u in start and start[u] <= y - 2000 < start[u] + 1 + i % 3)
                    for i, (u, y) in enumerate(zip(df.town, df.year))]
    df["member"] = [int(u in start and start[u] <= y - 2000 < start[u] + 3)
                    for u, y in zip(df.town, df.year)]
    table = build_table(df.drop(columns="tax_holiday"))
    assert not [j for j in plan(table) if j.design == "policy"]
    assert [j for j in plan(table, groups=["member"]) if j.design == "policy"]


def test_false_alarms():
    p = []
    for seed in range(120):
        table = build_table(_holiday(effect=0.0, seed=seed, units=16, with_it=6, periods=12,
                                     start=5, stop=7))
        jobs = [j for j in plan(table, targets=["shops"]) if j.design == "policy"]
        p.append(run_job(table, jobs[0], np.random.default_rng(seed), replicas=99)[0].p_value)
    p = np.array(p)
    assert np.isfinite(p).all() and (p <= 0.05).mean() <= 0.1 and (p <= 0.2).mean() >= 0.08


def test_figure(tmp_path):
    pytest.importorskip("matplotlib")
    from natex.sweep.figures import lead_figure, support_figure

    r = sweep(_holiday())
    f = _policy(r)
    path = f.evidence["adoption"].trajectories
    assert np.isfinite(path["treated"]).all()  # the years after the end are drawn as well
    assert lead_figure(r.table, f, tmp_path).png.stat().st_size > 10_000
    assert support_figure(r.table, f, tmp_path) is not None
