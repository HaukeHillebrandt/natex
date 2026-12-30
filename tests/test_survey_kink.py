"""The kink family: what changes at the cutoffs and dates the user named?"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from natex.data.parse import typed_frame
from natex.intake.analyst import study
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


@pytest.mark.parametrize("curve, sd, at", [
    (lambda u: u**2, 0.1, 0.5), (lambda u: np.sin(2 * np.pi * u), 1.0, 0.25),
    (lambda u: 1 / (1 + np.exp(-(u - 0.4) * 8)), 0.1, 0.5),
])
def test_a_curve_is_not_a_bend(curve, sd, at):
    """Straight lines on both sides of a point in a curve always meet at an angle."""
    def make(rng):
        x = rng.uniform(0, 1, 1000)
        return table(x=x, y=curve(x) + rng.normal(0, sd, 1000))
    assert credible(make, {"x": at}, range(12)) <= 1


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
    assert "policy column benefit does not change" in res.reason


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


# ------------------------------------------------------------------ what cannot be asked


def test_unusable_cutoffs_say_why():
    x, y = bend(np.random.default_rng(11), 300)
    df = table(x=x, y=y, name=["a", "b", "c"] * 100)
    res, _ = ask(df, {"gone": 1.0, "name": 2.0})
    assert res.status == "needs_input"
    assert "'gone' not in the dataset" in res.reason and "'name' is not numeric" in res.reason
    res, _ = ask(df, {"x": 150.0})
    assert res.status == "inconclusive" and "no rows on one side" in res.reason
    res, _ = ask(df[["x"]], {"x": 50.0})
    assert res.status == "needs_input"
