"""An amount that is paid by a rule is part of the treatment, and no outcome of it."""

import numpy as np
import pandas as pd
import pytest

from natex import sweep
from natex.sweep.columns import build_table
from natex.sweep.corners import two_columns
from natex.sweep.designs import relations
from natex.sweep.runner import _rule_points


def _sweep(df, seed=0, **more):
    return sweep(df, rng=np.random.default_rng(seed), replicas=199, **more)


def _rules(df):
    table = build_table(df)
    rel = relations(table)
    return table, rel, two_columns(table, rel)


def _helped(n=1500, seed=0, effect=6.0, share=1.0):
    """Help from 60 on for an income up to 20,000: as yes or no, and as what was paid, which depends
    on the size of the household."""
    rng = np.random.default_rng(seed)
    age, size = rng.integers(40, 81, n), rng.integers(1, 6, n)
    income = np.round(rng.lognormal(np.log(21000), 0.45, n), -1)
    got = (age >= 60) & (income <= 20000) & (rng.random(n) < share)
    health = 70 - 0.3 * (age - 60) + 4 * np.log(income / 20000) + rng.normal(0, 5, n) + effect * got
    return pd.DataFrame({"age": age, "income": income, "household": size, "helped": np.where(
        got, "yes", "no"), "paid": np.where(got, 500 + 500 * size, 0), "health": health.round(1)})


# ---------------------------------------------------------------------------------------
# what is an amount of what
# ---------------------------------------------------------------------------------------


def test_an_amount_is_the_same_for_all_who_go_without_and_differs_among_the_others():
    from natex.sweep.derived import amount_of

    rng = np.random.default_rng(0)
    yes = np.repeat([0.0, 1.0], [300, 200])
    paid = np.where(yes == 1, rng.integers(1, 6, 500) * 500.0, 0.0)
    assert amount_of(paid, yes) and amount_of(paid, 1 - yes)  # "goes without" is yes/no as well
    assert not amount_of(3000 * yes, yes)  # the same column in other words
    assert not amount_of(rng.normal(size=500), yes)
    assert not amount_of(np.where(yes == 1, rng.integers(2, 6, 500), 1), yes)  # a region's number
    seldom = np.where(rng.random(500) < 0.1, 1.0 + rng.integers(0, 3, 500), 0.0) * yes
    assert not amount_of(seldom, yes)  # an accident that happens to few is an outcome
    paid[:20], yes[-20:] = np.nan, np.nan
    assert amount_of(paid, yes)


def test_what_was_paid_does_not_hide_the_rule_about_who_gets_it():
    words = "helped is yes exactly where age is 60 or more and income is 20,000 or less"
    df = _helped()
    assert [r.words for r in _rules(df.drop(columns="paid"))[2]] == [words]
    table, rel, (rule,) = _rules(df)
    assert rule.words == words
    assert rel.linked("age", "paid") and rel.linked("income", "paid")  # no outcome of either


def test_an_amount_alone_follows_a_rule_of_two_columns_as_well():
    table, rel, (rule,) = _rules(_helped().drop(columns="helped"))
    assert rule.column == "paid" and {e.running for e in rule.edges} == {"age", "income"}
    assert rule.words == (
        "paid is more than 0 exactly where age is 60 or more and income is 20,000 or less")
    rng = np.random.default_rng(1)  # most amounts that are often 0 follow no rule
    df = _helped()
    df["paid"] = np.where(rng.random(len(df)) < 0.4, rng.gamma(2, 500, len(df)).round(), 0)
    assert _rules(df.drop(columns="helped"))[2] == []


def test_what_only_the_old_in_the_north_get_is_not_how_much_the_north_is_worth():
    """Most people in the North get it, and nobody elsewhere: it still depends on the age."""
    df = _helped(2200)
    df["region"] = np.random.default_rng(1).choice(["north", "south", "east"], len(df))
    got = (df.age >= 55) & (df.region == "north")
    df["paid"] = np.where(got, 500 + 500 * df.household, 0)
    table, rel, (rule,) = _rules(df.drop(columns="helped"))
    assert rule.words == (
        "paid is more than 0 exactly where age is 55 or more and region is north")


def test_what_is_paid_by_a_rule_of_one_column_is_no_outcome_of_it():
    df = _helped()
    got = df.age >= 60
    df["helped"], df["paid"] = np.where(got, "yes", "no"), np.where(got, 500 * df.household, 0)
    table, rel, two = _rules(df)
    assert two == [] and ("age", "helped") in rel.rules
    assert rel.linked("age", "paid") and not rel.linked("age", "health")


# ---------------------------------------------------------------------------------------
# whole sweeps
# ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("without", ["paid", "helped", None])
def test_the_outcome_leads_and_the_rule_is_named_next_to_an_amount(without):
    df = _helped()
    out = _sweep(df if without is None else df.drop(columns=without))
    (lead, *more) = [f for f in out.findings if f.grade != "weak"]
    assert more == [] and lead.test.target == "health" and lead.grade == "strong"
    what = "paid is more than 0" if without == "helped" else "helped is yes"
    assert (f"That is a rule in this table: {what} exactly where age is 60 or more and income is "
            "20,000 or less.") in lead.sentence
    if without != "paid":  # not "from 1000 to 0", which is what one household got
        assert "the average of paid goes from 20" in lead.sentence
        low, high = lead.effect.per_unit.interval
        assert lead.effect.per_unit.of == "paid" and low < 0.003 < high


@pytest.mark.parametrize("seed", range(2))
def test_an_amount_without_any_effect_is_no_finding(seed):
    out = _sweep(_helped(seed=seed, effect=0.0), seed)
    assert [f.headline for f in out.findings if f.grade != "weak"] == []


@pytest.mark.parametrize("effect", [0.0, 8.0])
def test_where_some_do_not_follow_the_cutoff_the_amount_does_not_lead_either(effect):
    """One in ten below 60 gets it as well, and eight in ten from there on: no column is a rule."""
    rng = np.random.default_rng(3)
    df = _helped(2400, seed=3, effect=0.0)
    got = rng.random(len(df)) < np.where(df.age >= 60, 0.8, 0.1)
    df["helped"], df["paid"] = (
        np.where(got, "yes", "no"),
        np.where(got, 500 + 500 * df.household, 0),
    )
    df["health"] += effect * got
    lead = next(f for f in _sweep(df).findings if f.test.running == "age" and f.test.group is None)
    assert lead.test.target == ("health" if effect else "helped")
    assert "A jump in paid at age = 60" in lead.also or "also changing here: paid" in lead.also
    if effect:
        assert "helped" in lead.sentence


# ---------------------------------------------------------------------------------------
# an amount that starts to rise where a yes/no column switches
# ---------------------------------------------------------------------------------------


def _pupils(seed=0, n=1500, per=0.004, slope=50.0, digits=0):
    """From a score of 60 on a pupil is treated, and gets more for every further point."""
    rng = np.random.default_rng(seed)
    score = rng.uniform(20, 100, n).round(1)
    stipend = (slope * np.clip(score - 60, 0, None)).round(digits)
    later = 30 + 0.1 * score + per * 50 / slope * stipend + rng.normal(0, 3, n)
    return pd.DataFrame({"score": score, "treated": np.where(score >= 60, "yes", "no"), "stipend":
                         stipend, "age": rng.integers(18, 40, n), "later": later.round(2)})


@pytest.mark.parametrize("slope, digits", [(50.0, 0), (7.3, 0), (0.37, 1), (1000 / 3, 2)])
def test_an_amount_that_starts_to_rise_at_a_switch_is_one_place_with_it(slope, digits):
    table, rel, _ = _rules(_pupils(slope=slope, digits=digits))
    (corner,) = rel.rules["score", "stipend"]
    assert abs(corner - 60) < 0.1  # rounding hides where the amount begins, not where it points to
    assert _rule_points(rel, table) == {("score", 60.0): ("treated", "stipend")}


def test_an_amount_that_starts_to_rise_elsewhere_is_a_place_of_its_own():
    df = _pupils()
    df["stipend"] = (50 * np.clip(df.score - 60.3, 0, None)).round()
    table, rel, _ = _rules(df)
    places = _rule_points(rel, table)
    assert places["score", 60.0] == ("treated",) and len(places) == 2
    rng = np.random.default_rng(0)  # a pension from 62 on, a supplement that rises above 63
    age = rng.integers(40, 91, 1500)
    df = pd.DataFrame({"age": age, "retired": np.where(age >= 62, "yes", "no"), "supplement": (
        33.37 * np.clip(age - 63, 0, None)).round(), "health": rng.normal(size=1500)})
    table, rel, _ = _rules(df)
    places = _rule_points(rel, table)
    assert places["age", 62.0] == ("retired",) and len(places) == 2
    df["supplement"] = (33.37 * np.clip(age - 61, 0, None)).round()  # the first is paid at 62
    table, rel, _ = _rules(df)
    assert {c: q for (r, c), q in _rule_points(rel, table).items() if r == "age"} == {
        62.0: ("retired", "supplement")}


@pytest.mark.parametrize("seed", [4, 5])
def test_a_rising_amount_is_told_once_whether_or_not_a_column_says_who_gets_it(seed):
    df = _pupils(seed)
    told = {}
    for name, table in {"both": df, "amount": df.drop(columns="treated")}.items():
        (told[name],) = [f for f in _sweep(table, seed).findings if f.test.target == "later"
                         and f.test.running == "score"]
    for f in told.values():
        assert f.test.kind == "kink"
        low, high = f.effect.per_unit.interval
        assert f.effect.per_unit.of == "stipend" and low < 0.004 < high
    assert ("That is exactly where treated switches and stipend changes its slope."
            in told["both"].sentence)
