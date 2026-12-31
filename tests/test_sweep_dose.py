"""Treatments that are amounts: a minimum wage, a tax rate, a price, a dosage.

Units change the amount in steps, each at its own date and by its own size. The effect is told
per unit of the amount, compared with units that kept theirs at the same time.
"""

import numpy as np
import pandas as pd
import pytest

from natex.sweep.dose import dose_effect


def _wages(effect=-2.0, units=30, movers=14, periods=16, seed=0, noise=1.0, sizes=(0.5, 1.0, 2.0),
           down=0.0, dates=(5, 6, 7, 8, 9, 10), again=0.3, trend=0.0, carry=0.0):
    """States raise (or, a share ``down`` of them, lower) a minimum wage. ``again``: share of the
    states that take a second step later. ``effect`` is per dollar. ``trend``: how much states
    differ in their yearly drift; ``carry``: how much of a good year is left in the next."""
    rng = np.random.default_rng(seed)
    level = rng.normal(0, 3, units)
    common = rng.normal(0, 1, periods).cumsum()
    drift = trend * rng.normal(size=units)
    amount = np.repeat(rng.choice([4.0, 4.25, 5.0, 6.0], units)[:, None], periods, axis=1)
    for i in range(movers):
        start, sign = rng.choice(dates), -1 if rng.random() < down else 1
        amount[i, start:] += sign * rng.choice(sizes)
        if rng.random() < again and start + 3 < periods:
            amount[i, start + 3:] += sign * rng.choice(sizes)
    e = rng.normal(size=(units, periods))
    for t in range(1, periods):
        e[:, t] = carry * e[:, t - 1] + np.sqrt(1 - carry**2) * e[:, t]
    y = level[:, None] + common + drift[:, None] * np.arange(periods) + noise * e + effect * (
        amount - amount[:, :1])
    unit, year = (x.ravel() for x in np.indices((units, periods)))
    return pd.DataFrame({"state": [f"S{u:02d}" for u in unit], "year": 1990 + year,
                         "minwage": amount.ravel(), "jobs": y.ravel()})


def _ask(d, seed=0, **kw):
    return dose_effect(d["state"], d["year"], d["minwage"], d["jobs"],
                       np.random.default_rng(seed), **kw)


def test_the_effect_per_dollar_is_measured():
    d = _wages()
    e = _ask(d)
    assert e.reason is None
    assert e.estimate == pytest.approx(-2.0, abs=0.35) and e.p_value < 1e-3
    assert e.ci[0] < -2.0 < e.ci[1] < 0
    assert (e.n_treated, e.n_control) == (14, 16)
    assert e.pretrend_p > 0.05
    k, gap = e.path["event_time"], e.path["gap"]
    assert np.abs(gap[k < 0]).max() < 1 and gap[k >= 0].max() < -1  # per dollar, before and after


def test_the_measure_does_not_depend_on_the_currency():
    d = _wages()
    e, cents = _ask(d), _ask(d.assign(minwage=100 * d["minwage"]))
    assert cents.estimate == pytest.approx(e.estimate / 100)
    assert cents.p_value == pytest.approx(e.p_value)
    assert np.allclose(np.array(cents.ci) * 100, e.ci)
    other = _ask(d.assign(jobs=1000 - 5 * d["jobs"]))
    assert other.estimate == pytest.approx(-5 * e.estimate) and other.p_value == pytest.approx(
        e.p_value)


def test_steps_down_count_as_much_as_steps_up():
    d = _wages(down=0.5, movers=20, units=36)
    e = _ask(d)
    assert e.estimate == pytest.approx(-2.0, abs=0.4)
    assert e.up.estimate == pytest.approx(-2.0, abs=0.7)
    assert e.down.estimate == pytest.approx(-2.0, abs=0.7)
    assert e.up.n + e.down.n == e.n_treated


def test_larger_steps_that_do_more_are_told_from_a_mere_switch():
    """The same years, states and sizes: once the wage works per dollar, once any rise does."""
    grows, switch = [], []
    for seed in range(8):
        d = _wages(units=40, movers=24, seed=seed, sizes=(0.5, 1.0, 3.0))
        e = _ask(d)
        grows.append((e.more.estimate - 2 * e.more.se, e.more.estimate + 2 * e.more.se))
        raised = d["minwage"] > d.groupby("state")["minwage"].transform("first")
        rise = d["minwage"] - d.groupby("state")["minwage"].transform("first")
        s = _ask(d.assign(jobs=d["jobs"] + 2.0 * rise - 3.0 * raised))
        switch.append((s.more.estimate - 2 * s.more.se, s.more.estimate + 2 * s.more.se))
    assert np.mean([hi < 0 for _, hi in grows]) >= 0.85
    assert np.mean([lo <= 0 <= hi for lo, hi in switch]) >= 0.75


def test_no_unit_serves_as_a_comparison_after_it_has_changed():
    """Effects that build up make later years of the first movers a wrong comparison."""
    d = _wages(effect=0.0, noise=0.2, movers=24, seed=1)
    base = d.groupby("state")["minwage"].transform("first")
    first = d[d["minwage"] != base].groupby("state")["year"].min()
    age = d["year"] - d["state"].map(first)
    rise = d["minwage"] - base
    d["jobs"] += np.where(age >= 0, -0.5 * (1 + age) * rise, 0.0)
    e = _ask(d)
    assert e.estimate < -1 and e.ci[0] < e.estimate < e.ci[1]
    late = e.path["gap"][e.path["event_time"] == 4]
    assert late == pytest.approx(-2.5, abs=0.5)


def test_without_an_effect_small_p_values_are_rare():
    p = np.array([_ask(_wages(effect=0.0, seed=s, units=20, movers=8, periods=12, carry=0.5,
                              trend=0.1), s, permutations=99).p_value for s in range(120)])
    assert np.isfinite(p).all()
    assert np.mean(p <= 0.05) <= 0.1 and np.mean(p <= 0.01) <= 0.04 and np.mean(p <= 0.5) >= 0.35


def test_the_interval_covers_the_truth():
    hits = [e.ci[0] <= -1.0 <= e.ci[1] for e in (
        _ask(_wages(effect=-1.0, seed=s, units=18, movers=7, periods=12, carry=0.4), s,
             permutations=99) for s in range(60))]
    assert np.mean(hits) >= 0.88


def test_few_units_are_judged_by_all_ways_to_hand_out_the_steps():
    d = _wages(units=9, movers=2, sizes=(1.0, 2.0), again=0, seed=3, effect=-30)
    e = _ask(d)
    assert e.smallest_p == pytest.approx(1 / 72)  # nine units for the first path, eight for the next
    assert e.p_value == pytest.approx(1 / 72)
    one = _ask(_wages(units=9, movers=1, again=0, effect=-30))
    assert one.p_value == pytest.approx(1 / 9) and not np.isfinite(one.ci).all()


@pytest.mark.parametrize("change, why", [
    (lambda d: d.assign(minwage=5.0), "never changes"),
    (lambda d: d.assign(minwage=5.0 + (d["year"] >= 1996)), "nobody is left"),
    (lambda d: d[d["state"].isin(["S00", "S01"])], "too few"),
    (lambda d: d.assign(jobs=np.nan), "no complete rows"),
    (lambda d: d.assign(jobs=3.0), "never changes by itself"),
])
def test_what_cannot_be_answered_says_why(change, why):
    e = _ask(change(_wages()))
    assert np.isnan(e.estimate) and np.isnan(e.p_value) and why in e.reason


def test_a_step_that_everybody_takes_ends_the_comparison():
    """From 2000 on a federal law raises all of them: nobody is left who kept the old amount."""
    d = _wages(movers=12, dates=(3, 4, 5), again=0)
    late = d["year"] >= 2000
    all_ = d.assign(minwage=np.where(late, np.maximum(d["minwage"], 9.0), d["minwage"]))
    all_["jobs"] += np.where(late, 50 * (all_["minwage"] - d["minwage"]), 0)  # whatever it does
    e, before = _ask(all_), _ask(d[~late])
    assert e.estimate == pytest.approx(before.estimate) and e.p_value == before.p_value
    assert (e.n_treated, e.n_control) == (12, 18)


def test_unbalanced_panels_and_missing_values():
    d = _wages(units=40, movers=20)
    rng = np.random.default_rng(0)
    d.loc[rng.random(len(d)) < 0.1, "jobs"] = np.nan
    d.loc[rng.random(len(d)) < 0.05, "minwage"] = np.nan
    d = d[(d["state"] > "S05") | (d["year"] > 1992)]
    e = _ask(d.sample(frac=1, random_state=0))
    assert e.estimate == pytest.approx(-2.0, abs=0.5) and e.p_value < 0.01


def test_an_amount_that_goes_back_leaves_nothing_behind():
    d = _wages(units=30, movers=0)
    changed = d["state"] < "S10"
    d["minwage"] += np.where(changed & d["year"].between(1995, 1999), 2.0, 0.0)
    for stays in (0.0, -4.0):
        jobs = d["jobs"] - 2 * np.where(changed & d["year"].between(1995, 1999), 2.0, 0.0) + (
            stays * (changed & (d["year"] > 1999)))
        e = _ask(d.assign(jobs=jobs))
        assert e.estimate == pytest.approx(-2.0, abs=0.4)
        assert e.remains == pytest.approx(stays / 2, abs=0.4)  # per dollar of what was taken back
