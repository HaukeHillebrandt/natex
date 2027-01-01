"""What else is known about a cutoff: schedules that bend there, columns that change there too."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from natex.sweep.columns import build_table
from natex.sweep.derived import schedule
from natex.sweep.designs import plan, relations
from natex.sweep.findings import one_sided
from natex.sweep.runner import sweep


def _check(finding, name):
    return next(c for c in finding.checks if c.name == name)


def test_a_piecewise_linear_function_gives_its_bends_and_steps():
    rng = np.random.default_rng(0)
    x = np.round(rng.uniform(100, 2000, 900), 2)
    capped = np.round(np.minimum(0.5 * x, 400), 2)
    assert schedule(x, capped) == [pytest.approx(800, abs=0.5)]
    tax = np.where(x > 500, 0.2 * (x - 500), 0) + np.where(x > 1500, 0.2 * (x - 1500), 0)
    assert schedule(x, tax.round(2)) == pytest.approx([500, 1500], abs=1)
    notch = np.where(x >= 1200, 300 + 0.1 * x, 0.1 * x)
    assert schedule(x, notch.round(2)) == [pytest.approx(1200, abs=8)]
    assert schedule(x, 3 * x + 2) is None  # a copy, not a schedule
    assert schedule(x, capped + rng.normal(0, 1, 900)) is None
    assert schedule(x, np.sqrt(x)) is None and schedule(x, np.round(x, -2)) is None
    year = np.arange(1950.0, 1988)
    assert schedule(year, np.maximum(year - 1973, 0)) == [1973]
    assert schedule(year, np.round(800 * 1.03 ** (year - 1950), 1)) is None  # growth


def test_a_smooth_series_with_few_digits_is_no_schedule_of_the_calendar():
    """Population in millions with two decimals, whose growth ends in 2000: two lines describe it
    within a rounding step. So it was a policy that bends then, and was never tested."""
    year = np.arange(1980, 2021)
    for seed in range(8):
        rng = np.random.default_rng(seed)
        people = 5.12 + np.cumsum(0.06 - 0.08 * (year >= 2000) + rng.normal(0, 0.003, 41))
        df = pd.DataFrame({"year": year, "population": people.round(2),
                           "allowance": 10 * np.maximum(year - 2000, 0),
                           "gdp": rng.normal(size=41)})
        rel = relations(build_table(df))
        assert set(rel.rules) == {("year", "allowance")} and not rel.linked("year", "population")


@pytest.mark.parametrize("every", ["MS", "ME", "QS", "D"])
def test_a_fee_that_rises_every_month_is_a_rule_of_the_date(every):
    """Months are of unequal length, so along the date it does not rise in a straight line."""
    date, count = pd.date_range("2011-03-01", periods=80, freq=every), np.arange(80)
    df = pd.DataFrame({"date": date, "fee": 20 + 2.5 * np.maximum(count - 33, 0),
                       "visits": np.random.default_rng(0).normal(100, 5, 80)})
    table = build_table(df)
    rel, x = relations(table), table["date"].values
    assert set(rel.rules) == {("date", "fee")}
    (bend,) = rel.rules[("date", "fee")]
    assert x[32] < bend <= x[33] + 1e-9


def test_the_cap_of_a_logarithm_is_a_rule_too():
    """log(min(deaths, 250)) bends at 250 along deaths, because somebody computed it so."""
    rng = np.random.default_rng(1)
    deaths = np.exp(rng.normal(4.4, 1.2, 300)).round(1)
    df = pd.DataFrame({"deaths": deaths, "lcapped": np.log(np.minimum(deaths, 250.0)),
                       "gdp": rng.normal(size=300)})
    rel = relations(build_table(df))
    assert ("deaths", "lcapped") in rel.schedules
    (at,) = rel.rules["deaths", "lcapped"]
    assert 10**at == pytest.approx(250, rel=0.03)


def test_the_outcome_is_tested_where_the_benefit_formula_bends():
    """Regression kink design: nobody jumps, but benefits stop rising with earnings."""
    rng = np.random.default_rng(1)
    n = 4000
    earnings = np.round(rng.uniform(200, 1600, n), 2)
    benefit = np.round(np.minimum(0.55 * earnings, 440), 2)
    df = pd.DataFrame({"earnings": earnings, "benefit": benefit,
                       "weeks": 12 - 0.004 * earnings + 0.03 * benefit + rng.normal(0, 3, n),
                       "age": rng.uniform(20, 60, n), "children": rng.poisson(1.2, n)})
    out = sweep(df, replicas=199)
    assert out.rules == {("earnings", "benefit"): [pytest.approx(800, abs=0.5)]}
    lead = out.findings[0]
    assert (lead.test.running, lead.test.target, lead.test.kind) == ("earnings", "weeks", "kink")
    assert "benefit changes its slope" in lead.sentence
    assert lead.effect.estimate == pytest.approx(-0.0165, abs=0.006)


def test_the_numbers_of_the_units_are_names_not_measurements():
    rng = np.random.default_rng(2)
    for name in ("city", "batch"):  # a word for a thing, and a word that says nothing
        df = pd.DataFrame({name: np.repeat(np.arange(1, 31), 12), "year": np.tile(
            np.arange(2000, 2012), 30), "sales": rng.normal(50, 9, 360)})
        table = build_table(df)
        assert table.panel.unit == name and name not in table
        assert name not in {j.running for j in plan(table)}
    assert table.skipped["batch"] == "names the units of the panel"


def test_where_different_kinds_of_rows_meet_a_finding_is_not_strong():
    """Two states cap their benefits at different amounts: above 163 everybody is from one."""
    rng = np.random.default_rng(3)
    n = 3000
    south = rng.random(n) < 0.5
    benefit = np.where(south, np.minimum(rng.gamma(9, 17, n), 163.0), rng.gamma(9, 30, n))
    df = pd.DataFrame({
        "benefit": benefit, "state": np.where(south, "South", "North"),
        "married": (rng.random(n) < np.where(south, 0.85, 0.45)).astype(int),
        "age": rng.normal(np.where(south, 46, 33), 8), "weeks": rng.gamma(2, 4, n),
        "male": (rng.random(n) < np.where(south, 0.9, 0.6)).astype(int),
        "wage": rng.normal(np.where(south, 260, 380), 60), "height": rng.normal(170, 9, n)})
    out = sweep(df, replicas=199)
    there = [f for f in out.findings if f.test.running == "benefit" and f.test.design == "rd"]
    assert there and all(f.grade != "strong" for f in there)
    assert _check(there[0], "other columns").passed is False


def test_a_rule_that_touches_one_outcome_says_that_the_rest_is_alike():
    rng = np.random.default_rng(4)
    n = 2500
    score = rng.uniform(0, 100, n)
    df = pd.DataFrame({"score": score, "pay": 20 + 0.1 * score + 4 * (score >= 60)
                       + rng.normal(0, 3, n), "bonus": (score >= 60) * 1,
                       **{k: rng.normal(size=n) for k in "abcdef"}})
    lead = sweep(df, replicas=199).findings[0]
    check = _check(lead, "other columns")
    assert check.passed and "of 6 other columns" in check.detail and lead.grade == "strong"


def test_a_column_that_flips_and_flips_back_is_no_rule():
    """Two states drew their samples from different ranges of wages: the state flips at 245, but
    it flips back at 370. A grant that starts at 245 and is not always taken up is a rule."""
    rng = np.random.default_rng(1)
    wage = rng.uniform(100, 600, 4000)
    middle = (wage >= 245) & (wage < 370)
    df = pd.DataFrame({"wage": wage,
                       "kentucky": np.where(wage < 500, ~middle, rng.random(4000) < 0.7) * 1,
                       "grant": ((wage >= 245) & (rng.random(4000) < 0.7)) * 1})
    df["saved"] = 5.0 * df.grant + rng.normal(0, 4, 4000)
    table = build_table(df)

    def flip(column):
        return SimpleNamespace(test=SimpleNamespace(running="wage", target=column, cutoff=245.0))
    assert one_sided(table, flip("grant")) and not one_sided(table, flip("kentucky"))
    # but it may also be a brand that is never cheap: whether it is a rule, somebody has to say
    lead = next(f for f in sweep(df, replicas=199).findings if f.test.target == "saved")
    why = _check(lead, "known rule")
    assert why.passed is None and "grant goes from 0%" in why.detail and "--at" in why.detail
    assert lead.grade == "moderate"
    named = sweep(df, replicas=199, at=[("wage", 245, "the grant starts")]).findings
    assert next(f for f in named if f.test.target == "saved").grade == "strong"


def test_a_threshold_that_only_reflects_the_year_does_not_hold():
    """Prices rose by a fifth between two surveys, so "above 98,000" mostly means "later"."""
    rng = np.random.default_rng(5)
    n = 1200
    late = rng.random(n) < 0.5
    price = rng.normal(np.where(late, 118, 82), 9)
    df = pd.DataFrame({"year": np.where(late, 1981, 1978), "price": price,
                       "rate": rng.normal(np.where(late, 15, 9), 0.7), "rooms": rng.poisson(6, n)})
    found = [f for f in sweep(df, replicas=199).findings if f.test.running == "price"]
    assert all(f.grade == "weak" for f in found)


def test_an_effect_that_may_be_zero_says_so():
    from natex.sweep.findings import _size

    assert _size((0.2, 0.9)).passed and _size((-0.9, -0.2)).passed
    assert _size((-0.1, 0.4)).passed is False and _size((np.nan, np.nan)).passed is None
