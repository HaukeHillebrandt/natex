"""An amount that is paid by a rule is part of the treatment, and no outcome of it."""

import numpy as np
import pandas as pd
import pytest

from natex import sweep
from natex.sweep.columns import build_table
from natex.sweep.corners import two_columns
from natex.sweep.designs import relations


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
    df["helped"], df["paid"] = np.where(got, "yes", "no"), np.where(got, 500 + 500 * df.household, 0)
    df["health"] += effect * got
    lead = next(f for f in _sweep(df).findings if f.test.running == "age" and f.test.group is None)
    assert lead.test.target == ("health" if effect else "helped")
    assert "A jump in paid at age = 60" in lead.also or "also changing here: paid" in lead.also
    if effect:
        assert "helped" in lead.sentence
