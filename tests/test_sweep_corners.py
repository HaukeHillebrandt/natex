"""Cutoffs that need two columns: rules that the table records, and corners that nobody recorded."""

import numpy as np
import pandas as pd
import pytest

from natex.sweep.columns import build_table
from natex.sweep.corners import two_columns
from natex.sweep.designs import relations


def _rules(df, **more):
    table = build_table(df, **more)
    rel = relations(table)
    return table, rel, two_columns(table, rel)


def _pupils(n=900, seed=0, cutoffs=(60, 65, 70)):
    """Every school admits from a score of its own."""
    rng = np.random.default_rng(seed)
    school, score = rng.integers(0, len(cutoffs), n), np.round(rng.uniform(20, 100, n), 1)
    return pd.DataFrame({
        "score": score, "school": np.array(list("ABCDEFGHIJ"))[school],
        "admitted": np.where(score >= np.array(cutoffs)[school], "yes", "no"),
        "height": rng.normal(170, 9, n), "parents income": rng.lognormal(10, 0.6, n)})


def _applicants(n=1500, seed=0, either=False):
    """Help for people from 65 on with an income up to 20,000, or for either of the two."""
    rng = np.random.default_rng(seed)
    age, income = rng.integers(30, 95, n), rng.lognormal(10, 0.5, n).round(2)
    old, poor = age >= 65, income <= 20_000
    return pd.DataFrame({
        "age": age, "income": income, "helped": np.where(old | poor if either else old & poor, 1, 0),
        "height": rng.normal(170, 9, n), "region": rng.choice(["north", "south", "east"], n)})


# ---------------------------------------------------------------------------------------
# rules that the table records
# ---------------------------------------------------------------------------------------


def test_a_cutoff_that_depends_on_the_school_is_one_rule():
    table, rel, (rule,) = _rules(_pupils())
    assert (rule.column, rule.kind, rule.of) == ("admitted", "own", ("score", "school"))
    (edge,) = rule.edges
    r = table[edge.running]
    assert r.own == {"A": 60, "B": 65, "C": 70}
    df = _pupils()
    assert np.allclose(r.values, df.score - df.school.map({"A": 60, "B": 65, "C": 70}))
    assert rel.rules[edge.running, "admitted"] == [edge.at] and 0 <= edge.at < 1
    assert rel.linked("score", "admitted")  # a treatment is no outcome of the score
    assert rule.words == ("admitted is yes exactly from a value of score on that depends on "
                          "school: 60 for A, 65 for B and 70 for C")


def test_a_group_may_be_a_yes_no_column_or_a_small_number():
    rng = np.random.default_rng(1)
    age, woman = rng.integers(40, 90, 800), rng.integers(0, 2, 800)
    df = pd.DataFrame({"age": age, "woman": woman, "weight": rng.normal(75, 12, 800),
                       "pension": (age >= np.where(woman == 1, 60, 65)).astype(int)})
    table, _, (rule,) = _rules(df)
    assert rule.of == ("age", "woman") and table[rule.edges[0].running].own == {"yes": 60, "no": 65}
    size, income = rng.integers(1, 6, 1500), rng.lognormal(10, 0.6, 1500).round()
    limit = np.array([0, 14_000, 18_500, 23_000, 26_000, 31_500])[size]
    df = pd.DataFrame({"household size": size, "income": income, "age": rng.integers(18, 90, 1500),
                       "benefit": np.where(income <= limit, "Yes", "No")})
    table, _, (rule,) = _rules(df)
    r = table[rule.edges[0].running]
    assert rule.of == ("income", "household size") and r.transform == "log10"
    assert r.own == {"1": 14_000, "2": 18_500, "3": 23_000, "4": 26_000, "5": 31_500}
    assert np.allclose(10**r.values, income / limit)  # incomes are compared as ratios
    assert "up to a value of income that depends on household size" in rule.words


def test_two_conditions_at_once_have_an_edge_each():
    table, rel, (rule,) = _rules(_applicants())
    assert (rule.column, rule.kind) == ("helped", "both") and set(rule.of) == {"age", "income"}
    assert rule.words == "helped is yes exactly where age is 65 or more and income is 20,000 or less"
    edges = {e.running: e for e in rule.edges}
    assert edges["age"].at == 65 and edges["age"].group == "income <= 20,000"
    assert table[edges["income"].running].show(edges["income"].at).startswith("20,")
    assert edges["income"].group == "age >= 65"
    df = _applicants()
    assert (table["income <= 20,000"].values == (df.income <= 20_000)).all()
    assert rel.linked("age", "helped") and rel.linked("income", "helped")


def test_one_of_two_conditions_is_enough():
    table, _, (rule,) = _rules(_applicants(either=True))
    assert rule.kind == "either"
    assert rule.words == "helped is yes exactly where age is 65 or more or income is 20,000 or less"
    edges = {e.running: e for e in rule.edges}  # the poor are helped anyway: they are the placebo
    assert edges["age"].group == "income > 20,000" and edges["income"].group == "age < 65"


def test_the_second_condition_may_be_a_group_or_a_date():
    rng = np.random.default_rng(2)
    n = 1200
    age, region = rng.integers(30, 95, n), rng.choice(["north", "south", "east", "west"], n)
    df = pd.DataFrame({"age": age, "region": region, "weight": rng.normal(75, 12, n),
                       "card": np.where((age >= 65) & (region == "north"), "yes", "no")})
    _, _, (rule,) = _rules(df)
    (edge,) = rule.edges  # nobody moves along a region
    assert (edge.running, edge.at, edge.group) == ("age", 65, "region = north")
    df["card"] = np.where((age >= 65) & np.isin(region, ["north", "west"]), "yes", "no")
    _, _, (rule,) = _rules(df)
    assert rule.edges[0].group == "region = north or west"
    when = pd.to_datetime("2001-01-01") + pd.to_timedelta(rng.integers(0, 4000, n), "D")
    df = pd.DataFrame({"age": age, "asked on": when, "weight": rng.normal(75, 12, n),
                       "drug plan": ((age >= 65) & (when >= "2006-01-01")).astype(int)})
    table, _, (rule,) = _rules(df)
    (edge,) = rule.edges
    assert edge.running == "age" and (table[edge.group].values == (when >= "2006-01-01")).all()
    assert "asked on is 2006-01-01 or later" in rule.words


@pytest.mark.parametrize("make, name, words", [
    (lambda a, b: 2 * a + b >= 120, "2 a + b", "2 a + b is 120 or more"),
    (lambda a, b: a >= b, "a − b", "a reaches b"),
    (lambda a, b: a / b >= 1.5, "a / b", "a / b is 1.5 or more"),
    (lambda a, b: a * b <= 1500, "a × b", "a × b is 1500 or less"),
])
def test_a_score_made_of_two_columns(make, name, words):
    rng = np.random.default_rng(3)
    a, b = rng.uniform(5, 80, 1500).round(1), rng.uniform(5, 80, 1500).round(1)
    df = pd.DataFrame({"a": a, "b": b, "taken": make(a, b).astype(int), "c": rng.normal(size=1500)})
    table, rel, (rule,) = _rules(df)
    assert rule.kind == ("margin" if "−" in name else "sum")
    assert rule.words == f"taken is yes exactly where {words}"
    (edge,) = rule.edges
    r = table[edge.running]
    side = r.values >= edge.at
    assert r.key == name and set(np.unique(df.taken[side])) != set(np.unique(df.taken[~side]))
    assert df.taken[side].nunique() == df.taken[~side].nunique() == 1
    assert rel.linked(r.key, "a") and rel.linked(r.key, "b")  # it is made of them


def test_the_body_mass_index_is_read_off_weight_and_height():
    rng = np.random.default_rng(4)
    height, weight = rng.normal(1.7, 0.1, 3000).round(2), rng.normal(76, 14, 3000).round(1)
    df = pd.DataFrame({"weight": weight, "height": height, "age": rng.integers(18, 90, 3000),
                       "obese": np.where(weight / height**2 >= 30, "yes", "no")})
    table, _, (rule,) = _rules(df)
    assert rule.words == "obese is yes exactly where weight / height² is 30 or more"
    assert np.allclose(table[rule.edges[0].running].values, weight / height**2)


def test_a_limit_that_the_table_holds_makes_a_margin():
    df = _pupils()
    df["needed"] = df.school.map({"A": 60, "B": 65, "C": 70})
    table, _, (rule,) = _rules(df)
    assert table[rule.edges[0].running].key == "score − needed"


# ---------------------------------------------------------------------------------------
# what is no rule
# ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("rows, columns", [(60, 25), (300, 12), (2000, 6)])
def test_columns_that_have_nothing_to_do_with_each_other_follow_no_rule(rows, columns):
    for seed in range(3):
        rng = np.random.default_rng([seed, rows])
        df = pd.DataFrame(rng.normal(size=(rows, columns)), columns=[f"x{i}" for i in range(columns)])
        df["group"] = rng.choice(list("abcdef"), rows)
        for i in range(5):
            df[f"flag{i}"] = (rng.random(rows) < 0.1 + 0.15 * i).astype(int)
        assert _rules(df)[2] == []


def test_a_steep_relation_is_no_rule():
    for seed in range(6):
        rng = np.random.default_rng(seed)
        n = 400
        a, b = rng.normal(size=(2, n))
        df = pd.DataFrame({"a": a, "b": b, "c": a + b + rng.normal(size=n),
                           "g": rng.choice(list("abcd"), n),
                           "yes": (rng.random(n) < 1 / (1 + np.exp(-8 * (a + b)))).astype(int),
                           "corner": (rng.random(n) < 1 / (1 + np.exp(-8 * np.minimum(a, b)))) * 1})
        assert _rules(df)[2] == []


def test_a_single_column_that_explains_it_comes_first():
    df = _applicants()
    df["old"] = np.where(df.age >= 65, "yes", "no")
    table, rel, rules = _rules(df.drop(columns="helped"))
    assert rules == [] and ("age", "old") in rel.rules


def test_what_is_refused_along_one_column_stays_refused_along_two():
    rng = np.random.default_rng(5)
    n = 600
    machine = rng.integers(0, 40, n)  # the name of the largest machine is no rule about its size
    speed, memory = rng.lognormal(3, 1, 40), rng.lognormal(2, 1, 40)
    best = np.argsort(speed * memory)[-1]
    df = pd.DataFrame({"speed": speed[machine], "memory": memory[machine],
                       "is the best": np.where(machine == best, "yes", "no"),
                       "score": rng.normal(size=n)})
    assert _rules(df)[2] == []


def test_a_date_of_adoption_is_no_cutoff_in_what_grows():
    """Every town adopts the rule at a date of its own, and everything else grows meanwhile."""
    rng = np.random.default_rng(6)
    town, year = (a.ravel() for a in np.meshgrid(np.arange(12), np.arange(1990, 2020)))
    start = rng.integers(1995, 2015, 12)
    wages = 100 + 3.0 * (year - 1990) + 2 * town
    df = pd.DataFrame({"town": np.array([f"t{i}" for i in range(12)])[town], "year": year,
                       "wages": wages, "rule": (year >= start[town]).astype(int),
                       "births": rng.normal(50, 5, town.size)})
    assert _rules(df)[2] == []
    twice = pd.concat([df, df.assign(births=df.births + 1)])  # and in a table that is no panel
    assert _rules(twice)[2] == []


def test_missing_values_and_text_do_not_hide_a_rule():
    df = _applicants(n=1800)
    rng = np.random.default_rng(7)
    df["income"] = df.income.map("{:,.2f}".format)  # numbers as text
    df.loc[rng.random(1800) < 0.1, "income"] = "n/a"
    df.loc[rng.random(1800) < 0.05, "age"] = np.nan
    _, _, (rule,) = _rules(df)
    assert rule.words == "helped is yes exactly where age is 65 or more and income is 20,000 or less"
    assert _rules(df.head(30))[2] == []  # too few rows to tell
