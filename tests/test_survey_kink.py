"""The kink family: what changes at the cutoffs and dates the user named?"""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from natex.data.parse import dates_to_decimal_years, read_value, typed_frame
from natex.intake.analyst import study
from natex.survey.families import kink
from natex.survey.families.kink import run_kink
from natex.survey.registry import DeclaredInputs


def ask(df, cutoffs, seed=0, **declared):
    """The family alone, on a table read the way the survey reads it."""
    frame, _ = typed_frame(df)
    art = {}
    res = run_kink(frame, study(frame, rng=np.random.default_rng(seed)),
                   DeclaredInputs(cutoffs=cutoffs, **declared), None, None,
                   np.random.default_rng(seed), Path("."), art)
    return res, art


def credible(make, cutoffs, seeds, **declared):
    """How many of the tables that ``make`` draws get the verdict credible."""
    return sum(ask(make(np.random.default_rng(1000 + s)), cutoffs, s, **declared)[0].status
               == "credible" for s in seeds)


def table(**columns):
    return pd.DataFrame(columns)


def ar(rng, n, rho):
    e = rng.normal(size=n + 50)
    for i in range(1, e.size):
        e[i] += rho * e[i - 1]
    return e[50:]


def bend(rng, n=1500, at=60.0, by=0.3):
    x = rng.uniform(0, 100, n)
    return x, 0.02 * x + by * np.maximum(x - at, 0) + rng.normal(size=n)


# ------------------------------------------------------------------ what is found


def test_every_outcome_is_tested_whatever_the_order_of_the_columns():
    """Only the first guessed outcome used to be tested, so the column order decided."""
    rng = np.random.default_rng(1)
    x, y = bend(rng)
    df = table(x=x, noise=rng.normal(size=x.size), other=0.01 * x + rng.normal(size=x.size), y=y)
    for columns in (["x", "noise", "other", "y"], ["x", "y", "other", "noise"]):
        res, art = ask(df[columns], {"x": 60.0})
        assert res.status == "credible", res.reason
        assert res.key_numbers["outcome"] == "y" and res.key_numbers["kind"] == "kink"
        assert res.key_numbers["effect"] == pytest.approx(0.3, abs=0.05)
        assert res.key_numbers["ci_low"] < 0.3 < res.key_numbers["ci_high"]
    # it said "No column shows which policy changes there", also about an obvious one
    assert res.reason.endswith("If one of the columns is the policy that changes there, declare "
                               "it as the treatment.")
    asked = {(t["outcome"], t["kind"]) for t in res.diagnostics["tests"]}
    assert asked == {(o, k) for o in ("noise", "other", "y") for k in ("jump", "kink")}
    first = art["cutoffs"][0]
    assert (first["column"], first["outcome"], first["cutoff"]) == ("x", "y", 60.0)
    assert len(first["lines"]) == 2 and first["bandwidth"] > 0
    assert first["running"].size == first["outcome_values"].size == len(df)


def test_shares_are_outcomes_too():
    rng = np.random.default_rng(2)
    x = rng.uniform(0, 100, 3000)
    df = table(x=x, employed=(rng.random(3000) < 0.3 + 0.25 * (x >= 40)).astype(int))
    res, _ = ask(df, {"x": 40.0}, outcomes=("employed",))
    assert res.status == "credible", res.reason
    assert res.key_numbers["effect"] == pytest.approx(0.25, abs=0.1)
    assert res.key_numbers["effect_in"] == "share with employed"


def test_the_headline_is_the_clearest_cutoff_not_the_first():
    x, y = bend(np.random.default_rng(3))
    res, art = ask(table(score=x, y=y), {"score": (20.0, 60.0)})
    assert res.status == "credible", res.reason
    assert res.key_numbers["cutoff"] == 60.0 and "score = 60" in res.reason
    assert res.key_numbers["effect"] == pytest.approx(0.3, abs=0.05)
    assert res.diagnostics["per_cutoff"]["score=20"]["status"] == "null"
    assert [a["key"] for a in art["cutoffs"]] == ["score=60", "score=20"]


def test_a_level_shift_at_the_named_date_is_found():
    """An interrupted time series: the level, not only the slope, may change."""
    month = np.arange(144.0)
    y = 0.02 * month + 6 * (month >= 72) + np.random.default_rng(4).normal(size=144)
    res, _ = ask(table(month=month, y=y), {"month": 72.0})
    assert res.status == "credible", res.reason
    assert res.key_numbers["kind"] == "jump"
    assert res.key_numbers["effect"] == pytest.approx(6.0, abs=1.5)
    assert "jump" in res.reason and "month 72" in res.reason


def test_a_month_may_be_written_as_a_number():
    """July 2012 is 2012.5 to many, but 1 July is 2012.4973 in the table. The reading of July
    then counted as one before July, and a jump of five standard deviations was "no change"."""
    month = pd.date_range("2010-01-01", periods=60, freq="MS")
    t = np.arange(60)
    for s in range(3):
        y = 5 + 0.1 * t + 5.0 * (t >= 30) + np.random.default_rng(s).normal(size=60)
        for july in (2012.5, "2012-07-01"):
            res, _ = ask(table(month=month.strftime("%Y-%m-%d"), y=y), {"month": july}, s)
            assert res.status == "credible" and "Jul 2012" in res.reason, res.reason
            assert res.key_numbers["effect"] == pytest.approx(5.0, abs=1.5)


@pytest.mark.parametrize("along", ["time", "a measured variable"])
def test_a_rise_that_begins_near_zero_is_found(along):
    """From 3 to 33 with the same noise all along: compared as logarithms, whose noise is large
    where the level is low, a glaring bend was "no change" or "clearer two years earlier"."""
    def make(rng):
        if along == "time":
            at, x = 60, np.arange(120)
            rising = {"date": pd.date_range("2010-01-01", periods=120, freq="MS")}
        else:
            at, x = 60, rng.uniform(0, 100, 600)
            rising = {"dose": x}
        level = 3 + 0.5 * np.maximum(x - at, 0) * (1 if along == "time" else 2)
        return table(**rising, y=np.maximum(level + rng.normal(size=x.size), 0.05))

    point = {"date": "2015-01-01"} if along == "time" else {"dose": 60.0}
    assert credible(make, point, range(8)) >= 7


def test_three_dates_in_one_series_are_told_apart():
    """Each date used to be tested as if the other two did not exist."""
    month = np.arange(240.0)
    y = (0.05 * month + np.maximum(month - 60, 0) / 6 - np.maximum(month - 120, 0) / 3
         + np.maximum(month - 180, 0) / 3 + np.random.default_rng(1).normal(size=240))
    res, _ = ask(table(month=month, y=y), {"month": (60.0, 120.0, 180.0)})
    assert res.status == "credible", res.reason
    bends = {t["cutoff"]: t["effect"] for t in res.diagnostics["tests"]
             if t["kind"] == "kink" and t["verdict"] == "credible"}
    assert set(bends) == {60.0, 120.0, 180.0}
    assert bends[60.0] > 0 > bends[120.0] and bends[180.0] > 0


# ------------------------------------------------------------------ what is not


def test_the_season_is_taken_out_at_every_named_date():
    """Only the first of several dates was tested without the season, and the numbers of a date
    at which nothing changes always contained it."""
    rng = np.random.default_rng(5)
    t = np.arange(240)
    date = pd.date_range("2000-01-01", periods=240, freq="MS").strftime("%Y-%m-%d")
    sales = (50 + 6 * np.sin(2 * np.pi * t / 12) + 3.0 * (t >= 60) + 3.0 * (t >= 180)
             + rng.normal(size=240))
    dates = ["2005-01-01", "2010-01-01", "2015-01-01"]
    res, art = ask(table(date=date, sales=sales), {"date": dates})
    jumps = {r["cutoff"]: r for r in res.diagnostics["tests"] if r["kind"] == "jump"}
    assert [jumps[c]["verdict"] for c in (2005, 2010, 2015)] == ["credible", "null", "credible"]
    for year, planted in ((2005, 3.0), (2010, 0.0), (2015, 3.0)):
        r = jumps[year]
        assert r["ci_low"] < planted < r["ci_high"] and r["ci_high"] - r["ci_low"] < 4, r
    drawn = next(a for a in art["cutoffs"] if a["cutoff"] == 2010.0)
    inside = np.isfinite(drawn["running"])
    assert np.std(drawn["outcome_values"][inside]) < 1.5  # 4.4 with the season


@pytest.mark.parametrize("curve, sd, at", [
    (lambda u: u**2, 0.1, 0.5), (lambda u: np.sin(2 * np.pi * u), 1.0, 0.25),
    (lambda u: 1 / (1 + np.exp(-(u - 0.4) * 8)), 0.1, 0.5),
    (lambda u: np.exp(-(u - 0.5) ** 2 / 0.03), 0.5, 0.5),
])
def test_a_curve_is_not_a_bend(curve, sd, at):
    """Straight lines on both sides of a point in a curve always meet at an angle, and at the
    top of a hump they meet at a sharp one."""
    def make(rng):
        x = rng.uniform(0, 1, 1000)
        return table(x=x, y=curve(x) + rng.normal(0, sd, 1000))
    assert credible(make, {"x": at}, range(12)) <= 1


def test_a_wave_that_peaks_at_the_named_date_does_not_say_what_ended_it():
    def make(rng):
        week = np.arange(150.0)
        return table(week=week, cases=4 / np.cosh((week - 60) / 14) ** 2 + rng.normal(size=150))
    assert credible(make, {"week": 60.0}, range(12)) <= 1
    res, _ = ask(make(np.random.default_rng(0)), {"week": 60.0})
    assert res.status == "inconclusive" and "smooth curve" in res.reason, res.reason


def test_smooth_growth_over_time_has_no_break_at_a_named_month():
    def make(rng):
        month = np.arange(120.0)
        return table(month=month, y=10 / (1 + np.exp(-(month - 60) / 8)) + rng.normal(0, 0.5, 120))
    assert credible(make, {"month": 44.0}, range(12)) <= 1
    assert credible(make, {"month": 75.0}, range(12)) <= 1


@pytest.mark.parametrize("name", ["epoch", "index", "fy", "month"])
def test_a_series_is_a_series_whatever_its_column_is_called(name):
    """Neighbouring readings resemble each other; only known names used to count as time."""
    def make(rng):
        return table(**{name: np.arange(120.0), "y": ar(rng, 120, 0.8)})
    assert credible(make, {name: 60.0}, range(12)) <= 1


@pytest.mark.parametrize("step", [1.0, 0.5])
def test_readings_on_an_even_grid_resemble_their_neighbours(step):
    """Time under another name, in whole steps or in half ones."""
    x = step * np.arange(100)
    assert credible(lambda rng: table(elapsed=x, y=0.02 * x + ar(rng, 100, 0.8)),
                    {"elapsed": 50.0 * step}, range(20)) <= 2


def test_averages_by_age_are_compared_below_and_above_an_age():
    """Published tables hold one row per bin; their axis was called a time ("just before")."""
    rng = np.random.default_rng(3)
    age = 19 + np.arange(48) / 12
    deaths = 92 + (age - 21) + 7.7 * (age >= 21) + rng.normal(0, 1.1, 48)
    res, art = ask(table(agecell=age, deaths=deaths), {"agecell": 21.0})
    assert res.status == "credible", res.reason
    assert "at agecell = 21" in res.reason and "just below" in res.reason
    assert "before" not in res.reason and "date" not in res.reason
    assert res.key_numbers["effect"] == pytest.approx(7.7, abs=1.5)


def price_series(rng, change):
    """A price that wanders for 160 months and sales that ``change`` at a price of 55."""
    price = 50 + 10 * np.sin(np.arange(160) / 9) + rng.normal(0, 4, 160)
    return table(month=np.arange(160), price=price.round(2), open=(price >= 42).astype(int),
                 sales=100 - price + change * (price >= 55) + rng.normal(size=160))


@pytest.mark.parametrize("declared", [{}, {"time": "month"}, {"outcomes": ("sales", "open")}])
def test_a_series_can_have_a_cutoff_in_a_measured_column(declared):
    """The family stopped with an error: the axis that orders the rows was taken away."""
    res, _ = ask(price_series(np.random.default_rng(11), 8.0), {"price": 55.0}, **declared)
    assert res.status == "credible", res.reason
    assert res.key_numbers["outcome"] == "sales"
    assert res.key_numbers["effect"] == pytest.approx(8, abs=1.5)


def drifting(rng, at_a_date, at_the_value, spread, towns=60, years=20):
    """Income grows every year. Crime falls in 2010, or where income passes 40, or never."""
    u, t = np.repeat(np.arange(towns), years), np.tile(np.arange(years), towns)
    income = 20 + 2.0 * t + rng.normal(0, spread, towns)[u] + rng.normal(0, 0.7, u.size)
    crime = (rng.normal(size=towns)[u] - at_a_date * (t >= 10) - at_the_value * (income >= 40)
             + rng.normal(size=u.size))
    return table(town=[f"t{i}" for i in u], year=2000 + t, income=income, crime=crime)


@pytest.mark.parametrize("declared", [{}, {"time": "year"}, {"outcomes": ("crime",)}])
def test_a_change_at_a_date_is_not_one_at_a_value(declared):
    """Whatever grows with time passes every value at some date: crime falls in 2010, and so it
    falls along income. Half of these tables used to be credible."""
    assert credible(lambda rng: drifting(rng, 3.0, 0.0, spread=0.7), {"income": 40.0}, range(8),
                    **declared) == 0
    assert credible(lambda rng: drifting(rng, 0.0, 3.0, spread=4.0), {"income": 40.0}, range(4),
                    **declared) == 4


def test_rows_that_moved_across_the_cutoff_spoil_the_comparison():
    """Half of the people just below the cutoff report a little more; the ones who do are the
    healthier ones. Far from the cutoff nothing changes, so the number of rows does not jump
    for good, and four of five such tables passed the check."""
    def income(rng, share):
        x, healthy = np.exp(rng.normal(10, 0.6, 1200)), rng.normal(size=1200)
        crossed = (x >= 28_200) & (x < 30_000) & (healthy > 0) & (rng.random(1200) < 2 * share)
        x[crossed] = 30_000 + rng.uniform(0, 1800, crossed.sum())
        return table(income=x.round(), health=2 * healthy + 1.5 * (x >= 30_000)
                     + rng.normal(size=1200))

    assert credible(lambda rng: income(rng, 0.0), {"income": 30_000.0}, range(8)) >= 6
    res = [ask(income(np.random.default_rng(1000 + s), 0.5), {"income": 30_000.0}, s)[0]
           for s in range(8)]
    said = [r.reason for r in res if "may have chosen their side" in r.reason]
    assert sum(r.status == "credible" for r in res) <= 1 and len(said) >= 5, said
    assert "just above for each one just below" in said[0]


def test_a_policy_where_the_rows_moved_is_no_design_and_the_answer_says_why():
    """It got the verdict null, as if the policy did not change there."""
    rng = np.random.default_rng(8)
    score = rng.uniform(0, 100, 3000)
    crossed = (score >= 55) & (score < 60) & (rng.random(3000) < 0.6)
    score[crossed] += 5
    df = table(score=score.round(2), aid=(score >= 60) * 1, pay=rng.normal(30, 5, 3000))
    res, _ = ask(df, {"score": 60.0})
    assert res.status == "null", res.reason
    moved = ("At score = 60 aid follows a rule that steps (level 0 to 1), but the number of rows "
             "jumps there too (")
    assert moved in res.reason, res.reason
    res, _ = ask(df, {"score": (40.0, 60.0)}, treatment="aid")  # both points are told
    assert res.status == "null", res.reason
    assert "At score = 40 aid follows a rule that changes at 60, not here. " + moved in res.reason


def test_too_few_rows_to_see_whether_they_moved():
    """An objection that cannot be ruled out is named, not passed over."""
    rng = np.random.default_rng(5)
    x = rng.uniform(0, 100, 90)
    res, _ = ask(table(x=x, y=5.0 * (x >= 50) + rng.normal(size=90)), {"x": 50.0})
    assert res.status == "credible", res.reason
    assert "whether rows chose their side cannot be judged" in res.reason


def test_a_column_that_is_read_as_time_is_named_as_untested():
    """People have been unemployed for 1 to 12 "weeks", a series runs from week 1 to 12: nobody
    can tell from the table alone. The column was left out without a word."""
    rng = np.random.default_rng(6)
    df = table(wage=rng.uniform(10, 100, 800).round(1), y=rng.normal(size=800),
               weeks=rng.integers(1, 13, 800))
    res, _ = ask(df, {"wage": 50.0})
    assert "declare" in res.diagnostics["per_cutoff"]["wage"]["not_outcomes"]["weeks"]
    res, _ = ask(df, {"wage": 50.0}, outcomes=("weeks",))
    assert {t["outcome"] for t in res.diagnostics["tests"]} == {"weeks"}
    assert not res.diagnostics["per_cutoff"]["wage"]["not_outcomes"]


def test_nothing_lies_below_zero_on_a_log_scale():
    rng = np.random.default_rng(4)
    df = table(debt=np.exp(rng.normal(0, 2.2, 1200)), y=rng.normal(size=1200))
    res, _ = ask(df, {"debt": 0.0})
    assert res.status == "inconclusive"
    assert res.reason == "debt = 0 could not be tested: there are no rows on one side of it."


def test_many_rows_of_one_person_are_not_many_people():
    def make(rng):
        base, person = rng.uniform(0, 100, 200), np.repeat(np.arange(200), 20)
        return table(person=[f"p{i}" for i in person], wave=np.tile(np.arange(20), 200),
                     baseline=base[person], y=0.02 * base[person] + rng.normal(size=200)[person]
                     + rng.normal(size=4000))
    assert credible(make, {"baseline": 50.0}, range(8)) <= 1


def test_few_repeatedly_observed_units_cannot_answer():
    rng = np.random.default_rng(5)
    base, clinic = np.sort(rng.uniform(0, 100, 12)), np.repeat(np.arange(12), 40)
    df = table(clinic=[f"c{i}" for i in clinic], score=base[clinic],
               y=0.02 * base[clinic] + rng.normal(size=12)[clinic] + rng.normal(size=480))
    res, _ = ask(df, {"score": 50.0}, unit="clinic")
    assert res.status == "inconclusive"
    assert "12 values of clinic" in res.reason


def test_a_small_table_without_a_bend_stays_quiet():
    """60 rows with normal critical values used to give 11 to 12% false alarms at 5%."""
    def make(rng):
        x = rng.uniform(0, 100, 60)
        return table(x=x, y=0.02 * x + rng.normal(size=60))
    assert credible(make, {"x": 50.0}, range(40)) <= 3


# ------------------------------------------------------------------ whose change it is


@pytest.mark.parametrize("off", [-12, -6, -3, 3, 6, 12])
def test_a_date_near_a_level_jump_does_not_get_the_credit(off):
    """A jump at month 72 also bends a line through the months around month 60."""
    month = np.arange(144.0)
    for seed in range(3):
        y = 0.02 * month + 6 * (month >= 72) + np.random.default_rng(seed).normal(size=144)
        res, _ = ask(table(month=month, y=y), {"month": 72.0 + off}, seed)
        assert res.status == "null", res.reason
    if abs(off) <= 6:
        assert "clearer break in y is at month 72" in res.reason


def test_a_bend_in_who_the_rows_are_is_not_an_effect():
    """Ability bends at the cutoff, so earnings do: that is composition, not a policy."""
    rng = np.random.default_rng(6)
    x = rng.uniform(0, 100, 2000)
    ability = 0.01 * x + 0.12 * np.maximum(x - 50, 0) + rng.normal(0, 0.5, 2000)
    df = table(x=x, ability=ability, earnings=2 * ability + rng.normal(size=2000))
    res, _ = ask(df, {"x": 50.0}, outcomes=("earnings",))
    assert res.status == "null", res.reason
    assert "ability changes there too" in res.reason


def test_rows_that_choose_their_side_stop_the_verdict():
    rng = np.random.default_rng(7)
    x, y = bend(rng, 3000)
    keep = (x < 52) | (x >= 60) | (rng.random(3000) < 0.2)  # most of the rows below 60 are gone
    res, _ = ask(table(x=x[keep], y=y[keep]), {"x": 60.0})
    assert res.status == "null", res.reason
    assert "number of rows jumps there too" in res.reason


# ------------------------------------------------------------------ the policy


def claims(rng, bend_in_benefit, noise=1.0):
    wage = rng.uniform(0, 100, 2000)
    more = np.maximum(wage - 60, 0)
    return table(wage=wage, benefit=0.5 * wage - bend_in_benefit * more
                 + rng.normal(0, noise, 2000),
                 claim_length=20 + 0.1 * wage - 0.4 * more + rng.normal(0, 3, 2000))


def test_a_policy_that_does_not_change_there_is_not_the_cause():
    res, _ = ask(claims(np.random.default_rng(8), 0.0), {"wage": 60.0}, treatment="benefit")
    assert res.status == "null", res.reason
    assert "at that point the policy column benefit shows no clear change" in res.reason


@pytest.mark.parametrize("aid, name", [
    (lambda s: (s >= 60) * 1, "aid"), (lambda s: 100.0 * np.maximum(s - 60, 0), "aid"),
    (lambda s: np.where(s >= 60, 5 * s, np.nan), "whether aid is reported"),
])
def test_a_policy_that_starts_at_the_other_named_point_is_not_the_cause(aid, name):
    """The rows compared at 40 all have a score below 60, so none of them gets aid. That passed
    for an effect of aid: "What aid does there could not be tested." """
    rng = np.random.default_rng(0)
    score = rng.uniform(0, 100, 3000).round(2)
    df = table(score=score, aid=aid(score), pay=rng.normal(30, 5, 3000) + 4 * (score >= 40))
    res, _ = ask(df, {"score": (40.0, 60.0)}, treatment="aid")
    at = res.diagnostics["per_cutoff"]["score=40"]
    assert at["status"] == "null", at
    assert at["policy"] == f"{name} follows a rule that changes at 60, not here"
    assert res.status == "design" and "A jump in pay at score = 40" in res.reason, res.reason


def test_bend_in_the_outcome_over_bend_in_the_policy():
    """Claims bend by -0.4 where the benefit bends by -0.5: 0.8 days per unit of benefit."""
    res, _ = ask(claims(np.random.default_rng(8), 0.5), {"wage": 60.0}, treatment="benefit")
    assert res.status == "credible", res.reason
    k = res.key_numbers
    assert k["outcome"] == "claim_length" and k["policy"] == "benefit"
    assert k["policy_bend"] == pytest.approx(-0.5, abs=0.05)
    assert k["effect_per_unit_of_policy"] == pytest.approx(0.8, abs=0.15)
    assert k["per_unit_ci_low"] < 0.8 < k["per_unit_ci_high"]


def test_an_exact_rule_is_the_policy_and_never_an_outcome():
    """A benefit formula without error used to divide by zero: verdict inconclusive."""
    wage = np.random.default_rng(9).uniform(0, 100, 2000)
    benefit = np.minimum(0.5 * wage, 30)
    res, _ = ask(table(wage=wage, benefit=benefit), {"wage": 60.0})
    assert res.status == "design", res.reason
    assert "benefit follows a rule that bends (slope 0.5 to 0)" in res.reason
    assert "benefit" in res.diagnostics["per_cutoff"]["wage"]["not_outcomes"]
    length = 10 + 0.8 * benefit + np.random.default_rng(10).normal(0, 3, 2000)
    res, _ = ask(table(wage=wage, benefit=benefit, claim_length=length), {"wage": 60.0})
    assert res.status == "credible", res.reason
    assert res.key_numbers["policy"] == "benefit"  # found without being declared
    assert res.key_numbers["effect_per_unit_of_policy"] == pytest.approx(0.8, abs=0.15)


@pytest.mark.parametrize("digits", [2, 0, -2])
def test_a_rule_that_was_applied_before_the_amounts_were_rounded(digits):
    """The office knows the exact wage, the table a rounded one. The benefit was then no outcome,
    because it follows the wage exactly, and no policy either, because it does not."""
    rng = np.random.default_rng(1)
    wage = rng.lognormal(10.4, 0.6, 1500)
    df = table(wage=wage.round(digits), benefit=np.minimum(0.4 * wage, 12_000).round(2),
               weeks=rng.normal(12, 4, 1500).round(1))
    res, _ = ask(df, {"wage": 30_000.0})
    assert res.status == "design", res.reason
    assert "benefit follows a rule that bends (slope 0.4 to 0)" in res.reason
    assert [t["outcome"] for t in res.diagnostics["tests"]] == ["weeks"] * 2


def test_a_tax_with_seven_brackets_is_a_rule():
    rng = np.random.default_rng(2)
    income = rng.lognormal(10.4, 0.7, 2000)
    tax = sum(rate * np.maximum(income - start, 0) for start, rate in (
        (10_000, 0.1), (20_000, 0.05), (30_000, 0.07), (45_000, 0.05), (70_000, 0.06), (1e5, 0.07)))
    df = table(income=income.round(), tax=tax.round(2), hours=rng.normal(38, 4, 2000).round(1))
    res, _ = ask(df, {"income": 45_000.0})
    assert res.status == "design", res.reason
    assert "tax follows a rule that bends (slope 0.22 to 0.27)" in res.reason


@pytest.mark.parametrize("year, tax, allowance", [
    (1990, "steps (level 1 to 1.5)", None),
    (1995, None, None),
    (2000, "steps (level 1.5 to 4)", "bends (slope 0 to 10)"),
    # a year late is close enough, and the answer says so; the allowance is first paid in 2001
    (2001, "steps (level 1.5 to 4) at 2000", "bends (slope 0 to 10)"),
    (2002, None, "bends (slope 0 to 10) at 2000"),
    (2005, None, None),
])
def test_what_an_exact_rule_does_at_a_date_is_read_off(year, tax, allowance):
    """Lines were fitted through twenty years on either side. So a tax that rises in 1990 and in
    2000 also "steps (level 1.6 to 1.3)" in 1995, and that year got the verdict design."""
    years = np.arange(1980, 2021)
    rules = {"tax": np.select([years < 1990, years < 2000], [1.0, 1.5], 4.0),
             "allowance": 10.0 * np.maximum(years - 2000, 0)}
    deaths = np.random.default_rng(3).normal(300, 10, 41).round()
    for (name, rule), says in zip(rules.items(), (tax, allowance)):
        res, _ = ask(table(year=years, deaths=deaths, **{name: rule}), {"year": float(year)})
        assert res.status == ("null" if says is None else "design"), res.reason
        policy = res.diagnostics["per_cutoff"]["year"]["policy"]
        assert policy == (None if says is None else f"{name} follows a rule that {says}")


@pytest.mark.parametrize("every, slope", [("MS", "6"), ("ME", "6"), ("QS", "2"), ("D", "183")])
@pytest.mark.parametrize("first", [0, 1])
def test_a_fee_that_rises_every_month_is_a_policy(every, slope, first):
    """Months are of unequal length: along the date the fee rose in no straight line, so it was
    an outcome, and its own bend was a credible effect. It may have risen at the date already:
    then the lines meet one reading earlier, but no reading is on the wrong side."""
    date, count = pd.date_range("2010-01-01", periods=80, freq=every), np.arange(80)
    df = table(date=date, fee=20 + 0.5 * np.maximum(count - 40 + first, 0),
               visits=np.random.default_rng(1).normal(100, 5, 80))
    res, _ = ask(df, {"date": float(dates_to_decimal_years(pd.Series(date))[40])})
    assert res.status == "design", res.reason
    assert f"fee follows a rule that bends (slope 0 to {slope}), but no outcome" in res.reason


@pytest.mark.parametrize("rule, says", [
    (lambda s: (s >= 50) * 1.0, "steps (level 0 to 1)"),
    (lambda s: (s > 50) * 1.0, "steps (level 0 to 1) at 51"),
    (lambda s: (s >= 60) * 1.0, "changes at 60, not here"),
    (lambda s: np.maximum(s - 60, 0.0), "changes at 60, not here"),
    (lambda s: np.where(s < 20, s, 50.0), "changes at 20, not here"),  # its lines meet at 50
    (lambda s: 2.0 * s, "does not change"),
])
def test_a_declared_rule_says_where_it_changes(rule, says):
    """Somebody asks about 50. The line fitted from 50 to 100 through a step at 60 rises, and
    that was a bend of the policy at 50."""
    rng = np.random.default_rng(4)
    score = rng.integers(0, 101, 2000).astype(float)
    df = table(score=score, aid=rule(score), pay=rng.normal(30, 5, 2000).round(1))
    res, _ = ask(df, {"score": 50.0}, treatment="aid")
    assert res.status == ("design" if "steps" in says else "null"), res.reason
    assert f"At score = 50 aid follows a rule that {says}" in res.reason


@pytest.mark.parametrize("starts, says", [
    (60.02, "steps (level 0 to 1), but"),  # hardly anybody is on the wrong side
    (60.8, "steps (level 0 to 1) at 60.8, but"),
    (65.0, "changes at 65, not here."),
])
def test_a_rule_may_change_as_near_to_the_named_value_as_an_outcome(starts, says):
    """An outcome that jumps at 60.8 counts as a jump at 60, so the rule behind it must, too."""
    rng = np.random.default_rng(6)
    score = np.r_[60.02, 60.8, 65.0, rng.uniform(0, 100, 2000).round(2)]
    df = table(score=score, aid=(score >= starts) * 1.0, pay=rng.normal(30, 5, 2003))
    res, _ = ask(df, {"score": 60.0}, treatment="aid")
    assert f"At score = 60 aid follows a rule that {says}" in res.reason, res.reason


def test_a_law_that_starts_some_days_after_the_named_date():
    """With a row per day, a law from 5 July on "changes at Jul 2012, not here" (in Jul 2012)."""
    days = pd.date_range("2010-01-01", "2014-12-31")
    df = table(day=days, law=(days >= "2012-07-05").astype(int),
               visits=np.random.default_rng(7).normal(100, 5, days.size))
    res, _ = ask(df, {"day": 2012.5})
    assert res.status == "design", res.reason
    assert res.reason.startswith("In Jul 2012 law follows a rule that steps (level 0 to 1), but")


def test_a_named_amount_beside_the_cap_is_told_where_the_cap_is():
    """The wages are rounded to hundreds, so the lines meet at 30,007."""
    wage = np.random.default_rng(1).lognormal(10.4, 0.6, 1500)
    df = table(wage=wage.round(-2), benefit=np.minimum(0.4 * wage, 12_000).round(2),
               weeks=np.random.default_rng(2).normal(12, 4, 1500).round(1))
    res, _ = ask(df, {"wage": 20_000.0}, treatment="benefit")
    assert "benefit follows a rule that changes at 30,000, not here." in res.reason, res.reason


def test_who_has_declared_the_policy_is_not_asked_to_declare_it():
    """The dose is noisy and says nothing at 40, where the pay jumps. Undeclared it is just
    another column; declared, the answer is about the dose and not about declaring one."""
    rng = np.random.default_rng(5)
    score = rng.integers(0, 101, 3000).astype(float)
    df = table(score=score, dose=rng.normal(10, 1, 3000), pay=30 + 5 * (score >= 40)
               + rng.normal(0, 5, 3000))
    advice = "If one of the columns is the policy that changes there, declare it as the treatment."
    res, _ = ask(df, {"score": 40.0})
    assert res.status == "credible" and advice in res.reason, res.reason
    res, _ = ask(df, {"score": 40.0}, treatment="dose")
    assert res.status == "null" and "dose shows no clear change" in res.reason, res.reason
    assert advice not in res.reason


@pytest.mark.parametrize("known", ["one value", "in eight rows"])
def test_a_declared_policy_that_cannot_be_tested_is_mentioned(known):
    """Without a word about it, the reader takes the declared policy for the cause."""
    rng = np.random.default_rng(5)
    score = rng.integers(0, 101, 3000).astype(float)
    aid = {"one value": np.ones(3000),
           "in eight rows": np.where(np.arange(3000) < 8, score >= 40, np.nan)}[known]
    df = table(score=score, aid=aid, pay=30 + 5 * (score >= 40) + rng.normal(0, 5, 3000))
    res, _ = ask(df, {"score": 40.0}, treatment="aid")
    assert res.status == "credible", res.reason
    assert res.reason.endswith(" What aid does there could not be tested."), res.reason


@pytest.mark.parametrize("written, name", [
    ("with gaps", "aid"), ("in words", "aid = full"),
    ("as the amounts that were paid", "whether aid is reported"),
])
@pytest.mark.parametrize("treatment", [None, "aid"])
def test_a_policy_with_gaps_or_in_words_is_a_policy(written, name, treatment):
    """It was no outcome, because it follows the score, but nobody said that it changes there.
    Amounts that only recipients have "could not be tested" when they were declared."""
    rng = np.random.default_rng(5)
    score = rng.integers(0, 101, 3000).astype(float)
    aid = {"with gaps": np.where(rng.random(3000) < 0.1, np.nan, score >= 40),
           "in words": np.where(score >= 40, "full", "none"),
           "as the amounts that were paid": np.where(score >= 40, rng.normal(9, 1, 3000), np.nan),
           }[written]
    res, _ = ask(table(score=score, aid=aid, pay=rng.normal(30, 5, 3000)), {"score": 40.0},
                 treatment=treatment)
    assert res.status == "design", res.reason
    assert f"At score = 40 {name} follows a rule that steps (level 0 to 1)" in res.reason


def test_an_age_in_decades_is_no_policy_at_the_age_of_sixty():
    rng = np.random.default_rng(1)
    age = rng.integers(18, 90, 2000)
    tens = np.where(rng.random(2000) < 0.05, np.nan, age // 10 * 10)  # some do not say
    df = table(age=age, age_in_tens=tens, pay=rng.normal(30, 5, 2000))
    res, _ = ask(df, {"age": 60.0})
    assert res.status == "null" and "age_in_tens" not in res.reason, res.reason
    res, _ = ask(df[df["age"] >= 40], {"age": (50.0, 60.0, 70.0)})  # only two between two of them
    assert res.status == "null" and "age_in_tens" not in res.reason, res.reason
    res, _ = ask(df, {"age": 60.0}, treatment="age_in_tens")  # unless somebody says so
    assert res.status == "design" and "steps (level 50 to 60)" in res.reason, res.reason


@pytest.mark.parametrize("amounts", [False, True])
def test_a_rare_event_is_an_outcome_and_no_rule(amounts):
    """Five deaths, or five fines, among 1,500 incomes "followed income exactly"."""
    rng = np.random.default_rng(3)
    income, rare = rng.lognormal(10.3, 0.5, 1500).round(2), np.zeros(1500)
    rare[rng.choice(1500, 3, replace=False)] = rng.integers(50, 500, 3) if amounts else 1
    res, _ = ask(table(income=income, rare=rare, pay=rng.normal(30, 5, 1500)), {"income": 30_000.0})
    assert res.status == "null", res.reason
    assert "rare" not in res.diagnostics["per_cutoff"]["income"]["not_outcomes"]


@pytest.mark.parametrize("named", [60.0, 61.0])
def test_a_rule_that_begins_one_value_later_says_which_rows_are_compared(named):
    """Aid for more than 60 points: with 60 as the cutoff the people with 60 count as treated,
    and an effect of 5 looked like 3.2 without a word."""
    rng = np.random.default_rng(4)
    score = rng.integers(0, 101, 2000)
    df = table(score=score, aid=(score > 60).astype(int),
               pay=(30 + 5 * (score > 60) + rng.normal(0, 5, 2000)).round(1))
    res, _ = ask(df, {"score": named})
    assert res.status == "credible", res.reason
    hint = " aid changes at 61, not at the named point: name that value to compare the right rows."
    assert (hint in res.reason) == (named == 60.0), res.reason
    assert (res.key_numbers["effect"] > 4.5) == (named == 61.0)


@pytest.mark.parametrize("make, found", [
    (lambda rng, t: (73 + 0.22 * t - 0.15 * np.maximum(t - 20, 0)
                     + rng.normal(0, 0.05, 41)).round(1), 8),
    (lambda rng, t: (5.12 + np.cumsum(0.018 + rng.normal(0, 0.004, 41))).round(2), 0),
    (lambda rng, t: (5.12 + np.cumsum(0.018 + 0.02 * (t >= 20)
                                      + rng.normal(0, 0.003, 41))).round(2), 2),
    (lambda rng, t: (40 + 0.5 * t + 4 * (t >= 20) + rng.normal(0, 0.5, 41)).round(), 8),
], ids=["life expectancy", "population in millions", "population that grows faster",
        "whole percent"])
def test_a_series_with_few_digits_is_no_rule_of_the_calendar(make, found):
    """Ten short lines describe 41 smooth readings within a rounding step. So life expectancy
    "follows year exactly", was not tested, and was named as the policy that bends in 2000."""
    said = []
    for seed in range(12):
        y = make(np.random.default_rng(seed), np.arange(41.0))
        said.append(ask(table(year=np.arange(1980, 2021), y=y), {"year": 2000.0}, seed)[0])
    assert all({t["outcome"] for t in r.diagnostics.get("tests", [])} == {"y"} for r in said)
    assert sum(r.status == "credible" for r in said) >= found
    assert all(r.status in ("credible", "inconclusive", "null") for r in said)


def benefit_rule(rng, noise=1.0):
    """The benefit is 60% of the wage up to 2,500; it alone drives both outcomes."""
    wage = np.round(rng.lognormal(np.log(3000), 0.45, 1500))
    benefit = np.round(0.6 * np.minimum(wage, 2500), 2)
    length = 10 + 4 * benefit / 1500 - 0.0004 * wage + rng.normal(0, noise, 1500)
    return table(wage=wage, benefit=benefit, claim_length=length.round(1),
                 total_paid=np.round(4 * benefit * length + rng.normal(0, 300, 1500)),
                 age=rng.integers(20, 60, 1500))


def test_the_effect_of_one_unit_of_a_policy_along_skewed_wages():
    """Wages are compared on a log scale, where 60% of the wage up to 2,500 is a curve. Straight
    lines gave a policy bend of -3,000 (per tenfold wage), and an interval that missed the true
    effect of 4 weeks per 1,500 of benefit in 5 of 17 tables."""
    said = []
    for seed in range(10):
        df = benefit_rule(np.random.default_rng(seed), noise=0.5).drop(columns="total_paid")
        res, _ = ask(df, {"wage": 2500.0}, seed)
        k = res.key_numbers
        if res.status == "credible" and k["kind"] == "kink":
            assert k["policy_bend"] == pytest.approx(-0.6, abs=0.01)
            slope = k["effect"] / (2500 * np.log(10))  # per unit of wage, at the cutoff
            assert k["effect_per_unit_of_policy"] == pytest.approx(slope / k["policy_bend"])
            said.append(k["per_unit_ci_low"] < 4 / 1500 < k["per_unit_ci_high"])
    assert len(said) >= 8 and np.mean(said) >= 0.9


def test_a_dose_that_rises_and_falls_smoothly_is_no_policy_that_bends():
    """The top of the hump is where the dose is highest, not where a rule changes. It used to
    count as one in 6 of these 12 tables."""
    said, changed = [], []
    for seed in range(12):
        rng = np.random.default_rng(seed)
        score = rng.uniform(0, 100, 1200)
        dose = np.exp(-((score - 50) / 20) ** 2 / 2) + rng.normal(0, 0.6, 1200)
        res, _ = ask(table(score=score, dose=dose, y=2 * dose + rng.normal(0, 0.5, 1200)),
                     {"score": 50.0}, seed, treatment="dose")
        said.append(res.diagnostics["per_cutoff"]["score"]["policy"])
        changed += [t["verdict"] for t in res.diagnostics["tests"] if t["changed"]]
        assert res.status != "credible", res.reason
    assert sum("bends (slope" in s for s in said) <= 1, said
    assert sum("hardly more than elsewhere" in s for s in said) >= 4, said
    assert "inconclusive" in changed  # it may be an effect of the dose, which nobody can tell here


def test_a_turn_where_a_policy_bends_needs_less_than_one_that_somebody_points_at():
    """The claims get longer up to the cap on the benefit and shorter beyond it, as around the top
    of a hump. But nobody put the cap there because of the claims: judged like the top of a hump,
    9 in 10 of these tables stayed open. Without the benefit in the table nothing says why the
    turn should be at 2,500."""
    tables = [benefit_rule(np.random.default_rng(seed)).drop(columns="total_paid")
              for seed in range(12)]
    verdicts = [ask(df, {"wage": 2500.0}, seed)[0].status for seed, df in enumerate(tables)]
    assert verdicts.count("credible") >= 6, verdicts
    alone = [ask(df.drop(columns="benefit"), {"wage": 2500.0}, seed)[0].status
             for seed, df in enumerate(tables)]
    assert alone.count("credible") <= 3, alone


@pytest.mark.parametrize("declared", [
    {}, {"treatment": "benefit"}, {"outcomes": ("claim_length", "total_paid")},
    {"outcomes": ("claim_length", "total_paid"), "treatment": "benefit"}])
def test_the_policy_is_not_held_against_its_own_effect(declared):
    """Among people with the same benefit nothing changes at the cutoff: that is what a benefit
    that causes the change looks like. The other outcome of the same policy is no objection
    either. Both used to count as failed checks, or even as proof that the rows differ."""
    found = 0
    for seed in range(6):
        res, _ = ask(benefit_rule(np.random.default_rng(seed)), {"wage": 2500.0}, seed, **declared)
        found += res.status == "credible"
        for row in res.diagnostics["tests"]:
            assert (
                "benefit" not in row["why"]
                and row["checks"].get("other variables", True) is not False
            )
    assert found >= 5


def test_another_outcome_that_explains_the_change_is_named():
    """Nobody said that age is no outcome. Then its bend counts as a finding, but the reader must
    hear that the bend in the claims is gone among people of the same age."""
    rng = np.random.default_rng(4)
    wage = rng.uniform(0, 100, 2000)
    age = 30 + 0.3 * np.minimum(wage, 60) + rng.normal(0, 2, 2000)
    df = table(wage=wage, age=age, claim_length=0.5 * age + rng.normal(size=2000))
    res, _ = ask(df, {"wage": 60.0})
    row = next(t for t in res.diagnostics["tests"]
               if (t["outcome"], t["kind"]) == ("claim_length", "kink"))
    assert row["verdict"] == "credible", row["why"]
    assert "mostly gone among rows with the same age" in row["why"]


def test_a_change_that_fails_its_checks_is_not_called_no_change():
    """The report said "no outcome clearly changes" next to a corrected p of 0.0005."""
    rng = np.random.default_rng(3)
    wage = rng.uniform(0, 100, 2000)
    df = table(wage=wage, benefit=np.minimum(0.5 * wage, 30),
               claim_length=(wage > 40) * 6 - 0.05 * wage + rng.normal(size=2000))
    res, _ = ask(df, {"wage": 60.0})  # the claims jump at 40, not at 60
    row = res.diagnostics["tests"][0]
    assert res.status == "design" and row["changed"] and row["verdict"] == "null", res.reason
    assert "benefit follows a rule that bends" in res.reason
    assert "the clearer break in claim_length is at" in res.reason
    assert "no outcome clearly changes" not in res.reason


# ------------------------------------------------------------------ what cannot be asked


def test_the_answer_names_the_point_that_was_named():
    """Grades are whole numbers: the rule starts at 9, and the report said "a jump at 8"."""
    rng = np.random.default_rng(12)
    grade = rng.integers(0, 15, 2000)
    res, art = ask(table(grade=grade, score=0.05 * grade + (grade >= 9) + rng.normal(size=2000)),
                   {"grade": 9.0})
    assert res.status == "credible", res.reason
    assert res.reason.startswith("A jump in score at grade = 9.")
    assert art["cutoffs"][0]["finding"].headline == "A jump in score at grade = 9"


@pytest.mark.parametrize("seed", [13, 14, 15])
def test_four_survey_years_after_a_reform_are_enough_for_a_size(seed):
    """The report said "goes from n/a just before to n/a just after", and then that the size
    cannot be measured."""
    rng = np.random.default_rng(seed)
    year = np.repeat(np.arange(2005, 2015), 80)
    income = 5 + 0.05 * (year - 2005) + 1.5 * (year >= 2011) + rng.normal(size=800)
    res, art = ask(table(year=year, income=income), {"year": 2011.0})
    assert res.status == "credible", res.reason
    low, high = art["cutoffs"][0]["finding"].effect.ci
    assert low < 1.5 < high < 2.5


def test_a_change_without_a_measurable_size_is_inconclusive(monkeypatch):
    """Where no trend fits on one side there is a p-value but no size."""
    plain = kink.examine

    def without_size(*args, **options):
        f = plain(*args, **options)
        f.effect = replace(f.effect, estimate=np.nan, se=np.nan, ci=(np.nan, np.nan))
        return f

    monkeypatch.setattr(kink, "examine", without_size)
    rng = np.random.default_rng(13)
    year = np.repeat(np.arange(2005, 2015), 80)
    income = 5 + 0.05 * (year - 2005) + 1.5 * (year >= 2011) + rng.normal(size=800)
    res, _ = ask(table(year=year, income=income), {"year": 2011.0})
    assert res.status == "inconclusive", res.reason
    assert "size cannot be measured" in res.reason and "n/a" not in res.reason


@pytest.mark.parametrize("few, values, rows", [("45 rows", None, 45),
                                               ("12 different values", 12, 1000)])
def test_small_tables_need_a_clearer_change(few, values, rows):
    """With 30 rows, or 12 school grades, chance alone was called credible in 6 to 10% of the
    tables. What is not clear enough there is inconclusive, and a clear jump is still found."""
    def make(rng, jump=0.0):
        x = rng.uniform(0, 12, rows) if values is None else rng.integers(0, values, rows)
        return table(x=x, y=0.05 * x + jump * (x >= 7) + rng.normal(size=rows))

    status = []
    for seed in range(60):
        res, _ = ask(make(np.random.default_rng(seed)), {"x": 7.0}, seed)
        status.append(res.status)
        if 0.01 < res.key_numbers["corrected_p"] <= 0.05:
            assert res.status == "inconclusive", res.reason
            assert f"with only {few}" in res.reason and "it takes 0.01" in res.reason
    assert status.count("inconclusive") >= 1 and status.count("credible") <= 1
    jump = 8.0 if values is None else 1.0
    assert credible(lambda rng: make(rng, jump), {"x": 7.0}, range(10)) >= 8


def test_a_column_with_two_values_has_no_cutoff():
    rng = np.random.default_rng(15)
    flag = rng.integers(0, 2, 300)
    res, _ = ask(table(flag=flag, y=flag + rng.normal(size=300)), {"flag": 0.5})
    assert res.status == "inconclusive" and "only 2 different values" in res.reason


def test_a_copy_of_the_running_variable_leaves_nothing_to_test():
    x = np.random.default_rng(16).uniform(0, 100, 500)
    res, _ = ask(table(x=x, copy=2 * x + 1), {"x": 50.0})
    assert res.status == "needs_input" and "copy: " in res.reason, res.reason


def earnings(rng, n=1500):
    """Income is 35% higher from a score of 60 on, and hours are 2 higher from an income of
    25,000."""
    score = rng.uniform(0, 100, n)
    income = np.exp(10 + 0.004 * score + 0.3 * (score >= 60) + rng.normal(0, 0.4, n)).round()
    hours = 20 + 3 * np.log(income / 22_000) + 2.0 * (income >= 25_000) + rng.normal(size=n)
    return table(score=score, income=income, log_income=np.log(income), hours=hours.round(1))


def test_a_null_says_which_outcomes_it_compared_on_a_log_scale():
    """No change in shares of an amount is not the same as no change in units."""
    rng = np.random.default_rng(3)
    df = table(x=rng.uniform(0, 100, 800), paid=np.exp(rng.normal(5, 1, 800)),
               score=rng.normal(size=800))
    res, _ = ask(df, {"x": 50.0})
    assert res.status == "null" and set(res.reason.split("(")[1].split(":")[0].split(", ")) == {
        "paid on a log scale", "score"}, res.reason


@pytest.mark.parametrize("name, copy, effect", [
    ("log_income", lambda d: np.log(d.income), 0.3),
    ("income_in_thousands", lambda d: d.income / 1000, np.log10(np.exp(0.3)))])
def test_a_named_outcome_is_tested_even_if_it_is_computed_from_another(name, copy, effect):
    """The logarithm of a column that is in the table too was refused as a copy of it."""
    df = earnings(np.random.default_rng(7)).drop(columns=["log_income", "hours"])
    res, _ = ask(df.assign(**{name: copy(df)}), {"score": 60.0}, outcomes=(name,))
    assert res.status == "credible", res.reason
    assert res.key_numbers["outcome"] == name and "no check speaks against it" in res.reason
    assert res.key_numbers["effect"] == pytest.approx(effect, abs=0.1)


def test_a_cutoff_in_a_computed_column_is_tested_along_that_column():
    """A cutoff in the logarithm was carried over to the original column, on another scale."""
    df = earnings(np.random.default_rng(7)).drop(columns="score")
    res, _ = ask(df, {"log_income": float(np.log(25_000))}, outcomes=("hours",))
    assert res.status == "credible", res.reason
    assert res.key_numbers["column"] == "log_income" and "log_income = 10.1" in res.reason
    assert res.key_numbers["effect"] == pytest.approx(2.0, abs=0.4)


def test_the_running_variable_is_not_its_own_policy():
    """Said by mistake as --treatment x --cutoff x=60; it used to rule out every effect."""
    x, y = bend(np.random.default_rng(17))
    res, _ = ask(table(x=x, y=y), {"x": 60.0}, treatment="x")
    assert res.status == "credible", res.reason


def test_unusable_cutoffs_say_why():
    x, y = bend(np.random.default_rng(11), 300)
    df = table(x=x, y=y, name=["a", "b", "c"] * 100)
    res, _ = ask(df, {"gone": 1.0, "name": 2.0})
    assert res.status == "needs_input"
    assert "'gone' not in the dataset" in res.reason and "'name' is not numeric" in res.reason
    res, _ = ask(df, {"x": 50.0, "gone": 1.0, "name": 2.0})  # said nothing about the last two
    assert res.status == "null" and res.reason.endswith(
        "Not tested: cutoff column 'gone' not in the dataset; cutoff column 'name' is not numeric.")
    res, _ = ask(df, {"x": 150.0})
    assert res.status == "inconclusive" and "no rows on one side" in res.reason
    res, _ = ask(df[["x"]], {"x": 50.0})
    assert res.status == "needs_input"


def short_series(seed, change, months=30):
    t = np.arange(months)
    noise = np.random.default_rng(seed).normal(size=months)
    return table(month=t, y=0.1 * t + change * np.maximum(t - months // 2, 0) + noise)


def test_a_bend_that_may_be_a_curve_is_not_called_nothing():
    """In 30 months a smooth curve can imitate a bend, so the date stays open. But a trend that
    goes from 0.1 to 1.1 per month has changed, and the figure shows it."""
    said = [ask(short_series(s, 1.0), {"month": 15.0}, s)[0] for s in range(12)]
    assert sum(r.status == "null" for r in said) <= 1, [r.status for r in said]
    open_ones = [r for r in said if r.status == "inconclusive"]
    assert open_ones and all("smooth curve" in r.reason for r in open_ones)
    assert "is not the same before and after month = 15" in open_ones[0].reason
    assert " per month and " in open_ones[0].reason
    calm = [ask(short_series(s, 0.0), {"month": 15.0}, s)[0].status for s in range(12)]
    assert calm.count("null") >= 11, calm


def test_another_date_must_be_clearly_better_to_take_the_credit():
    """The trend bends at the named month. In 30 months its best place is often three or four
    away and fits hardly better. "The clearer break is elsewhere" closed such cases."""
    said = [ask(short_series(s, 1.0), {"month": 15.0}, s)[0] for s in (18, 25, 47)]
    assert [r.status for r in said] == ["inconclusive"] * 3, [r.reason for r in said]
    assert all("describes y about as well, so nothing ties the change to that date" in r.reason
               for r in said), [r.reason for r in said]


def test_growth_that_speeds_up_smoothly_is_told_as_that():
    """The figure shows a trend that steepens, and next to it stood "no outcome clearly changes"."""
    t = np.arange(120.0)
    y = 3 * 30 ** (t / 119) + np.random.default_rng(1).normal(size=120)
    res, art = ask(table(month=t, y=y), {"month": 60.0})
    assert res.status == "null" and res.reason == (
        "The trend in y is not the same before and after month = 60 (+0.25 per month and +1 per "
        "month), but a smooth curve without a bend looks like that, too.")
    assert res.key_numbers["effect_in"] == "y per month"
    assert art["cutoffs"][0]["headline"] == (
        "The trend in y is not the same before and after month = 60")


def test_the_slopes_of_two_trends_are_those_that_one_sees():
    """Steep before, flat after. The text said "+0.082 and +0.18", the slopes at the very date of
    the best curve with a bend there."""
    t = np.arange(120.0)
    y = 30 * (1 - np.exp(-4 * t / 119)) + np.random.default_rng(1).normal(size=120)
    res, art = ask(table(month=t, y=y), {"month": 60.0})
    assert res.status == "null" and "(+0.33 per month and +0.069 per month)" in res.reason
    drawn = art["cutoffs"][0]  # the figure draws the same two lines, through all readings
    assert [round(slope, 2) for _, slope in drawn["lines"]] == [0.33, 0.07]
    assert drawn["bandwidth"] > 59 and round(drawn["estimate"].tau, 2) == -0.26


def test_an_answer_about_one_outcome_says_what_the_others_do():
    rng = np.random.default_rng(1)
    x = rng.uniform(0, 100, 600)
    df = table(x=x, y=0.002 * x**2 + rng.normal(size=600), calm=rng.normal(size=600),
               quiet=rng.normal(size=600))
    res, _ = ask(df, {"x": 50.0})
    assert res.status != "credible" and res.reason.startswith("The trend in y is not the same")
    assert res.reason.endswith(" No clear change in calm or quiet."), res.reason


def test_the_figure_gets_a_title_that_agrees_with_the_verdict():
    titles = {}
    for seed, change in ((0, 1.0), (1, 6.0), (0, 0.0)):
        res, art = ask(short_series(seed, change), {"month": 15.0}, seed)
        titles[res.status] = art["cutoffs"][0]["headline"]
        assert res.status == "null" or res.reason.startswith(titles[res.status])
    assert titles == {
        "inconclusive": "The trend in y is not the same before and after month = 15",
        "credible": "The trend in y bends upward in month 15",
        "null": "No clear change in y at month = 15"}


def test_a_bend_one_reading_away_is_still_at_the_named_date():
    """Two bends one month apart differ in a single reading. A jump a month earlier does not."""
    for months, change, seed in ((40, 1.0, 53), (40, 2.0, 119), (30, 2.0, 22), (30, 2.0, 97)):
        named = {"month": float(months // 2)}  # in these draws the best fit is one month off
        res, _ = ask(short_series(seed, change, months), named, seed)
        assert res.status != "null" and "clearer break" not in res.reason, res.reason
    t = np.arange(40)
    for s in range(6):
        noise = np.random.default_rng(s).normal(size=40)
        res, _ = ask(table(month=t, y=6.0 * (t >= 18) + noise), {"month": 20.0}, s)
        assert res.status != "credible", res.reason


def test_a_number_that_is_no_date_lies_outside_the_table():
    """Nanoseconds since 1970 ended in "signed integer is greater than maximum"."""
    day = pd.date_range("2020-01-06", periods=120, freq="7D")
    df = table(day=day, y=np.random.default_rng(1).normal(size=120))
    for cutoff in (float(day[60].value), 1.6e9, -5.0):
        res, _ = ask(df, {"day": cutoff})
        assert res.status == "inconclusive", res.reason
        assert "could not be tested: there are no rows on one side of it" in res.reason


@pytest.mark.parametrize("change", ["jump", "bend"])
def test_words_numbers_and_figure_name_the_date_you_named(change):
    """A policy of August 2019 shows in the quarter that starts in October. The text used to
    say October, the numbers August."""
    quarter = pd.date_range("2010-01-01", periods=56, freq="QS")
    t = np.arange(56)
    later = 5.0 * (t >= 39) if change == "jump" else np.maximum(t - 38, 0)
    y = 2 + 0.1 * t + later + np.random.default_rng(1).normal(size=56)
    named = read_value("2019-08-15")
    res, art = ask(table(quarter=quarter, chips=y), {"quarter": named}, 1)
    told = "on 2019-08-15" if change == "jump" else "in Aug 2019"
    assert res.status != "null" and told in res.reason and "2019-10" not in res.reason
    assert "Oct" not in res.reason
    drawn = art["cutoffs"][0]
    assert res.key_numbers["cutoff"] == drawn["cutoff"] == drawn["finding"].test.cutoff == named
    assert drawn["at"] == "Aug 2019"


def test_a_figure_is_told_the_named_value_as_somebody_wrote_it():
    """On a log scale 50,000 is 4.7, and "No clear change at income = 4.7" stood in the report."""
    rng = np.random.default_rng(3)
    df = table(income=rng.lognormal(np.log(40_000), 0.8, 600).round(), y=rng.normal(size=600))
    drawn = ask(df, {"income": 50_000.0})[1]["cutoffs"][0]
    assert drawn["cutoff"] == pytest.approx(np.log10(50_000)) and drawn["at"] == "50,000"
    assert drawn["headline"] == "No clear change in y at income = 50,000"
