"""Treatments that are amounts: a minimum wage, a tax rate, a price, a dosage.

Units change the amount in steps, each at its own date and by its own size. The effect is told
per unit of the amount, compared with units that kept theirs at the same time.
"""

import numpy as np
import pandas as pd
import pytest

from natex.sweep.columns import build_table
from natex.sweep.designs import plan
from natex.sweep.dose import dose_effect, unit_of
from natex.sweep.runner import sweep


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


# ---------------------------------------------------------------------------------------
# which columns are amounts
# ---------------------------------------------------------------------------------------


def _fine(d, seed=0):
    """The same wages with more than twelve different values, as every state has its own."""
    extra = np.random.default_rng(seed).integers(0, 40, d["state"].nunique()) * 0.05
    return d.assign(minwage=(d["minwage"] + d["state"].map(dict(zip(
        d["state"].unique(), extra, strict=True)))).round(2))


def _asked(table, **kw):
    return {(j.group, j.unit): j.targets for j in plan(table, **kw) if j.design == "dose"}


def test_a_minimum_wage_with_many_values_is_a_treatment_and_no_outcome():
    d = _fine(_wages())
    assert d["minwage"].nunique() > 12
    table = build_table(d)
    assert [a.key for a in table.amounts] == ["minwage"]
    assert table["minwage"].law and not table["minwage"].outcome
    assert _asked(table) == {("minwage", "state"): ("jobs",)}
    assert not [j for j in plan(table) if "minwage" in j.targets]


def test_a_drinking_age_is_an_amount_next_to_the_law_that_it_becomes():
    d = _wages()
    d["minage"] = 18 + d["minwage"].rank(method="dense").astype(int) % 4
    d["minage"] = np.where(d["state"] < "S14", 18 + (d["year"] >= 1996) * (
        1 + d["state"].str[1:].astype(int) % 3), 21)
    table = build_table(d.drop(columns="minwage"))
    assert [v.key for v in table.variables if v.source == "minage"] == ["minage rises"]
    assert [a.key for a in table.amounts] == ["minage"] and table["minage"].kind == "numeric"
    asked = {j.design: j.group for j in plan(table) if j.design in ("dose", "policy")}
    assert asked == {"dose": "minage", "policy": "minage rises"}


@pytest.mark.parametrize("column", [
    lambda d, rng: 1000 + rng.normal(0, 50, len(d)).cumsum(),  # an income: other every year
    lambda d, rng: np.where(rng.random(len(d)) < 0.06, rng.integers(1, 30, len(d)), 0),  # rare events
    lambda d, rng: (d["year"] >= 1993 + d["state"].str[1:].astype(int) % 9) * (
        1 + d["state"].str[1:].astype(int) % 2),  # no law, a primary or a secondary one
    lambda d, rng: 0.5 * (d["year"] >= 1997),  # two values: yes or no
])
def test_what_is_no_amount(column):
    d = _wages().drop(columns="minwage")
    d["x"] = column(d, np.random.default_rng(0))
    assert not build_table(d).amounts


def test_a_firm_sets_its_price_and_it_can_respond_to_something():
    d = _fine(_wages()).rename(columns={"state": "firm", "minwage": "price"})
    table = build_table(d)
    assert [a.key for a in table.amounts] == ["price"] and table["price"].outcome
    assert ("price", "firm") in _asked(table)


def test_numbers_written_as_text():
    d = _fine(_wages())
    table = build_table(d.assign(minwage=[f"${x:.2f}" for x in d["minwage"]]))
    assert _asked(table) == {("minwage", "state"): ("jobs",)}


def test_who_sets_the_amount_is_the_unit():
    """Twenty people of each state are asked every year, or four counties: the state decides."""
    d = _fine(_wages(units=16, movers=8))
    people = d.loc[d.index.repeat(12)].reset_index(drop=True)
    people["works"] = np.random.default_rng(0).random(len(people)) < 0.6
    table = build_table(people)
    assert table.panel is None and "minwage" in {a.key for a in table.amounts}
    assert "works" in _asked(table)["minwage", "state"] and not table["minwage"].outcome
    counties = d.loc[d.index.repeat(4)].reset_index(drop=True)
    counties["county"] = counties["state"] + "-" + (counties.index % 4).astype(str)
    counties["jobs"] += np.random.default_rng(0).normal(size=len(counties))
    table = build_table(counties)
    assert table.panel.unit == "county" and list(_asked(table)) == [("minwage", "state")]


def test_what_all_units_change_together_is_no_treatment():
    """Every state gets its new number in 1997, as from a census: nobody is left to compare with."""
    d = _fine(_wages(movers=0))
    d["minwage"] += (d["year"] >= 1997) * (0.4 + d["state"].str[1:].astype(int) % 5 * 0.5)
    table = build_table(d)
    assert not table.amounts and table["minwage"].outcome
    time, x = table["year"].values, table["minwage"].values
    unit, why = unit_of(table, time, x, named=True)
    assert unit == "state" and why.startswith("all units (state) change it in the same period")


def test_two_corrected_numbers_are_no_treatment():
    d = _fine(_wages(movers=2))
    table = build_table(d)
    assert not table.amounts and table["minwage"].outcome
    assert [a.key for a in build_table(d, keep=["minwage"]).amounts] == ["minwage"]


def test_people_and_firms_can_share_an_amount_that_is_no_law():
    d = _fine(_wages(units=16, movers=8)).rename(columns={"state": "chain", "minwage": "shops"})
    visits = d.loc[d.index.repeat(6)].reset_index(drop=True)
    table = build_table(visits)
    assert [a.key for a in table.amounts] == ["shops"] and table["shops"].outcome


def test_whoever_names_an_amount_decides():
    """A tax rate that changes in every third year is no rule by itself, unless somebody says so."""
    rng = np.random.default_rng(0)
    d = _wages(movers=0).drop(columns="minwage")
    late = d["state"].str[1:].astype(int) % 2 * (d["year"] >= 1993)
    d["rate"] = np.round(20 + late * (rng.random(len(d)) < 0.5).cumsum() * 0.1, 1)
    assert not build_table(d).amounts
    table = build_table(d, keep=["rate"])
    assert _asked(table, groups=["rate"]) == {("rate", "state"): ("jobs",)}


# ---------------------------------------------------------------------------------------
# the whole sweep
# ---------------------------------------------------------------------------------------


def _ages(per_year=0.0, switch=0.0, units=40, movers=26, periods=18, seed=0, noise=1.0):
    """States raise a drinking age of 18, 19 or 20 to 21, or not all the way."""
    rng = np.random.default_rng(seed)
    age = np.repeat(rng.choice([18, 18, 19, 20], units)[:, None], periods, axis=1)
    for i in range(movers):
        start = rng.integers(5, 12)
        age[i, start:] = rng.integers(age[i, 0] + 1, 22)
    age[movers:, :] = rng.choice([18, 19, 20, 21], units - movers)[:, None]
    rise = age - age[:, :1]
    deaths = rng.normal(20, 3, units)[:, None] + rng.normal(0, 1, periods).cumsum() + rng.normal(
        0, noise, (units, periods)) + per_year * rise + switch * (rise > 0)
    unit, year = (x.ravel() for x in np.indices((units, periods)))
    return pd.DataFrame({"state": [f"S{u:02d}" for u in unit], "year": 1980 + year,
                         "minage": age.ravel(), "deaths": deaths.ravel()})


def _sweep(d, seed=0, **kw):
    return sweep(d, rng=np.random.default_rng(seed), **kw)


def test_a_minimum_wage_is_found_by_a_sweep_that_is_told_nothing():
    r = _sweep(_fine(_wages()))
    f = r.found[0]
    assert (f.test.design, f.test.group, f.test.target, f.grade) == (
        "dose", "minwage", "jobs", "strong")
    assert f.headline == "The more minwage goes up, the lower jobs"
    assert f.sentence.startswith("For every 1 by which a state raised minwage, the average of jobs "
                                 "fell by ")
    assert "compared with states that kept theirs. 14 of 30 states changed minwage" in f.sentence
    assert f.effect.per_unit.estimate == pytest.approx(-2, abs=0.35)
    assert f.effect.per_unit.interval[0] < -2 < f.effect.per_unit.interval[1]
    said = r.describe(f)["effect"]["per_unit"]
    assert (said["of"], said["unit"]) == ("minwage", "1 of minwage")
    assert len([g for g in r.found if g.test.target == "jobs"]) == 1


def test_the_other_answers_do_not_depend_on_the_questions_about_amounts():
    d = _fine(_wages(effect=0.0))
    with_it, without = _sweep(d).tests, _sweep(d, designs=[
        "rd", "its", "did", "subset", "policy", "density", "arrivals", "feast"]).tests
    rest = with_it[with_it["design"] != "dose"].reset_index(drop=True)
    assert (with_it["design"] == "dose").sum() == 1
    pd.testing.assert_series_equal(rest["p_value"], without["p_value"])


def test_a_column_is_told_once_in_the_version_that_says_more():
    """Deaths fall by 2 for every year of the drinking age, or by 4 wherever it rises at all."""
    more = _sweep(_ages(per_year=-2.0), designs=["dose", "policy"])
    assert {t for t in more.tests["design"]} == {"dose", "policy"}
    assert (more.tests["p_value"] < 1e-3).all()  # both versions are clear
    assert [(f.test.design, f.test.group) for f in more.found] == [("dose", "minage")]
    assert more.found[0].headline == "The more minage goes up, the lower deaths"
    switch = _sweep(_ages(switch=-4.0), designs=["dose", "policy"])
    assert [(f.test.design, f.test.group) for f in switch.found] == [("policy", "minage rises")]


def test_the_answer_of_no_is_told_once_too():
    r = _sweep(_ages(), designs=["dose", "policy"], fdr=1)
    assert len(r.tests) == 2 and len(r.findings) == 1 and not r.found


def test_a_named_amount_is_asked_about_and_no_outcome():
    d = _fine(_wages())
    r = _sweep(d, groups=["minwage"])
    assert "minwage" not in set(r.tests["target"])
    assert [f.test.design for f in r.found if f.test.group == "minwage"] == ["dose"]


@pytest.mark.parametrize("change, why", [
    (lambda d: d.assign(minwage=d["state"].str[1:].astype(float) * 1.37), "never changes within"),
    (lambda d: d.assign(minwage=d["minwage"] + (d["year"] >= 1997) * d["state"].str[1:].astype(
        float).add(1)).assign(minwage=lambda q: np.where(q["year"] < 1997, 5.0, q["minwage"])),
     "all units"),
    (lambda d: d.assign(minwage=np.random.default_rng(0).normal(5, 1, len(d))), "all units"),
    (lambda d: pd.DataFrame({"year": np.arange(1960, 2020), "minwage": np.arange(60) // 7 * 0.35 + 1,
                             "jobs": np.random.default_rng(0).normal(size=60)}),
     "takes a date and several units"),
])
def test_a_named_number_that_is_no_treatment_says_why(change, why):
    with pytest.raises(ValueError, match=why):
        _sweep(change(_fine(_wages())), groups=["minwage"])
