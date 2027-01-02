"""Cutoffs that need two columns: rules that the table records, and corners that nobody recorded."""

import numpy as np
import pandas as pd
import pytest

from natex import sweep
from natex.sweep.columns import build_table
from natex.sweep.corners import two_columns
from natex.sweep.designs import relations


def _sweep(df, **more):
    return sweep(df, rng=np.random.default_rng(1), replicas=199, **more)


def _checks(f):
    return {c.name: c for c in f.checks}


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
        "age": age, "income": income,
        "helped": np.where(old | poor if either else old & poor, 1, 0),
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
    assert rule.words == ("admitted is yes exactly where score reaches a value that depends on "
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
    assert "where income is at most a value that depends on household size: " in rule.words


def test_two_conditions_at_once_have_an_edge_each():
    table, rel, (rule,) = _rules(_applicants())
    assert (rule.column, rule.kind) == ("helped", "both") and set(rule.of) == {"age", "income"}
    assert (
        rule.words == "helped is yes exactly where age is 65 or more and income is 20,000 or less"
    )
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
        df = pd.DataFrame(
            rng.normal(size=(rows, columns)), columns=[f"x{i}" for i in range(columns)]
        )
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


@pytest.mark.parametrize("values, kept", [(8, False), (300, True), ("ages", True)])
def test_a_rule_in_a_group_that_a_search_made_has_to_be_beyond_luck(values, kept):
    """Eight states in 600 rows: the three with the highest index are in the South by chance."""
    from natex.sweep.corners import without_luck

    rng = np.random.default_rng(3)
    x = rng.integers(20, 60, 600) if values == "ages" else np.round(
        rng.normal(size=values), 3)[rng.integers(0, values, 600)]
    df = pd.DataFrame({"index": x, "south": (x >= np.quantile(np.unique(x), 0.65)).astype(int),
                       "pay": rng.normal(size=600)})
    table = build_table(df)
    rel = relations(table)
    rel.rules.setdefault(("index", "south"), [float(np.quantile(x, 0.6))])
    without_luck(table, rel, tried=60)
    assert (("index", "south") in rel.rules) == kept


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


def test_what_grows_from_term_to_term_has_no_cutoff_for_every_student():
    """Each student has one row per term, and more hours in the second. One row on either side says
    nothing about a limit, however many students there are."""
    rng = np.random.default_rng(4)
    first, n = rng.integers(0, 110, 300), 600
    df = pd.DataFrame({
        "student": np.repeat(rng.permutation(np.arange(1000, 1300)), 2),
        "term": np.tile([1, 2], 300),
        "hours": np.column_stack([first, first + rng.integers(9, 18, 300)]).ravel(),
        "sat": np.repeat(rng.normal(1000, 100, 300).round(-1), 2)})
    df["grade"] = np.round(2.5 - 0.5 * (df.term == 2) + rng.normal(0, 0.5, n), 2)
    assert _rules(df)[2] == []
    df["student"] = "s" + df.student.astype(str)
    assert _rules(df)[2] == []


def test_a_switch_at_a_turn_of_its_own_is_not_told_as_a_limit_of_what_has_grown_by_then():
    """Each player gets help from some turn on. Points add up from turn to turn, so there is a
    "limit" in them as well."""
    rng = np.random.default_rng(5)
    player, turn = (a.ravel() for a in np.meshgrid(np.arange(40), np.arange(1, 41), indexing="ij"))
    points = rng.uniform(5, 15, (40, 40)).cumsum(axis=1).ravel().round(1)
    df = pd.DataFrame({"player": [f"p{i}" for i in player], "turn": turn, "points": points,
                       "help": turn >= rng.integers(8, 34, 40)[player]})
    _, _, (rule,) = _rules(df)
    assert rule.of == ("turn", "player")
    assert rule.words.startswith("help is yes exactly where turn reaches a value that depends on")


def test_missing_values_and_text_do_not_hide_a_rule():
    df = _applicants(n=1800)
    rng = np.random.default_rng(7)
    df["income"] = df.income.map("{:,.2f}".format)  # numbers as text
    df.loc[rng.random(1800) < 0.1, "income"] = "n/a"
    df.loc[rng.random(1800) < 0.05, "age"] = np.nan
    _, _, (rule,) = _rules(df)
    assert (
        rule.words == "helped is yes exactly where age is 65 or more and income is 20,000 or less"
    )
    assert _rules(df.head(30))[2] == []  # too few rows to tell


def test_an_amount_that_bends_at_a_place_of_its_own_in_every_group():
    """A benefit rises with the rent up to a cap that depends on the size of the household."""
    rng = np.random.default_rng(8)
    n = 1500
    size, rent = rng.integers(1, 4, n), rng.uniform(200, 1500, n).round()
    cap = np.array([0, 500, 700, 950])[size]
    df = pd.DataFrame({"household size": size, "rent": rent, "age": rng.integers(18, 90, n),
                       "benefit": np.round(0.8 * np.minimum(rent, cap), 2)})
    table, rel, (rule,) = _rules(df)
    assert rule.bends and rule.of == ("rent", "household size")
    r = table[rule.edges[0].running]
    assert r.own == {"1": 500, "2": 700, "3": 950} and r.zero == 0
    assert rule.words == ("benefit changes its slope exactly at a value of rent that depends on "
                          "household size: 500 for 1, 700 for 2 and 950 for 3")
    assert (r.key, "benefit") in rel.schedules
    df["benefit"] = np.round(0.8 * np.minimum(rent, 700), 2)  # one cap for all needs one column
    assert _rules(df)[2] == []
    # an amount that falls back to zero there is no bend: the slopes tell nothing about its effect
    df["benefit"] = np.round(0.8 * np.where(rent < cap, rent, rent - cap), 2)
    assert _rules(df)[2] == []


def test_schools_that_differ_anyway_do_not_blur_their_common_cutoff():
    """Where some schools have better pupils, their levels are taken out before all are pooled."""
    df = _pupils(1500, seed=9)
    rng = np.random.default_rng(9)
    level = df.school.map({"A": -30.0, "B": 0.0, "C": 30.0})
    df["mark"] = level + 0.2 * df.score + 4 * (df.admitted == "yes") + rng.normal(0, 3, len(df))
    table, _, (rule,) = _rules(df)
    r = table[rule.edges[0].running]
    plain = r.along(table["mark"]).values
    near = np.abs(r.values) < 8
    assert np.std(df.mark[near]) > 20 and np.std(plain[near]) < 5
    gap = np.nanmean(plain[near & (r.values >= 0)]) - np.nanmean(plain[near & (r.values < 0)])
    assert 3 < gap < 7  # 4 and what the score adds
    assert np.array_equal(r.along(table["height"]).values, table["height"].values) or (
        np.nanstd(r.along(table["height"]).values - table["height"].values) < 1.5)


# ---------------------------------------------------------------------------------------
# whole sweeps of tables with such a rule
# ---------------------------------------------------------------------------------------


def _later_income(n=1500, seed=11, effect=6.0):
    df = _pupils(n, seed)
    rng = np.random.default_rng([seed, 1])
    df["later income"] = 20 + 0.1 * df.score + 3 * (df.school == "C") + effect * (
        df.admitted == "yes") + rng.normal(0, 5, n)
    return df


def test_all_schools_are_compared_at_their_own_cutoffs_at_once():
    out = _sweep(_later_income())
    (lead, *_) = out.findings
    assert lead.grade == "strong"
    assert lead.headline == "A jump in later income at the score cutoff of each school"
    assert lead.sentence.endswith(
        "That is exactly where admitted switches: at 60 for A, 65 for B and 70 for C.")
    assert lead.effect.ci[0] < 6 < lead.effect.ci[1]
    checks = _checks(lead)
    assert checks["known rule"].passed and checks["sorting"].passed
    assert checks["in most groups"].passed and "all 3 groups" in checks["in most groups"].detail
    # the same break is not told again along the score, for all schools or for one of them
    assert not any(f.test.running == "score" and f.test.target == "later income"
                   for f in out.findings)
    assert any("depends on school: 60 for A" in n for n in out.notes)


def test_a_school_that_goes_the_other_way_is_named():
    df = _pupils(2500, seed=12, cutoffs=(55, 60, 65, 70))
    rng = np.random.default_rng(12)
    way = df.school.map({"A": 8.0, "B": 8.0, "C": 8.0, "D": -6.0})
    df["later income"] = 20 + way * (df.admitted == "yes") + rng.normal(0, 5, len(df))
    lead = next(f for f in _sweep(df).findings if f.headline.startswith(
        "A jump in later income at the score cutoff"))
    check = _checks(lead)["in most groups"]
    assert check.passed is False and check.detail == "D goes the other way"
    assert lead.grade != "strong"


def _healthy(n=2500, seed=1, effect=5.0, either=False):
    df = _applicants(n, seed, either)
    rng = np.random.default_rng([seed, 1])
    df["health"] = 50 - 0.1 * df.age + 5 * np.log10(df.income) + effect * df.helped + rng.normal(
        0, 6, n)
    return df


def test_a_corner_is_told_for_the_rows_that_it_concerns():
    out = _sweep(_healthy())
    lead = out.findings[0]
    assert lead.grade == "strong" and "health" in lead.headline
    assert lead.headline in (
        "A jump in health at age = 65 among rows with income up to 20,000, and only there",
        "A drop in health at income = 20,000 among rows with age from 65 on, and only there")
    assert "Among the others nothing happens there. That is a rule in this table: helped is yes " \
        "exactly where age is 65 or more and income is 20,000 or less." in lead.sentence
    checks = _checks(lead)
    assert checks["known rule"].passed and checks["only there"].passed
    assert checks["the other edge"].passed and "it turns back at the other limit" in checks[
        "the other edge"].detail
    # one finding for one rule: not one for each edge, nor along age and income for all rows
    assert sum(f.test.target == "health" and f.grade != "weak" for f in out.findings) == 1


def test_where_one_of_two_conditions_is_enough_the_edge_is_among_the_others():
    lead = _sweep(_healthy(3000, seed=4, either=True)).findings[0]
    assert lead.grade == "strong" and lead.test.target == "health"
    assert "among rows with income above 20,000" in lead.headline or (
        "among rows with age below 65" in lead.headline)
    assert _checks(lead)["the other edge"].passed


@pytest.mark.parametrize("seed", range(2))
def test_what_the_years_before_a_rule_do_at_its_edge_is_no_event_of_the_rule(seed):
    """Prices rise up to 16,000 feet from a site in every year, and an incinerator was built there
    after the first one. The published table stopped with an error."""
    rng = np.random.default_rng(seed)
    dist = rng.uniform(1000, 40000, 320).round(-2)
    late = np.repeat([False, True], [180, 140])
    near = late & (dist < 16000)
    price = (
        11 + np.minimum(dist, 16000) / 20000 - 0.1 * near + 0.3 * late + rng.normal(0, 0.06, 320)
    )
    df = pd.DataFrame({"year": np.where(late, 1981, 1978), "dist": dist, "price": price,
                       "near_site": near.astype(int)})
    r = sweep(df, rng=np.random.default_rng(0), replicas=199)
    asked = r.tests[(r.tests.stage == "rule") & (r.tests.group == "year = 1978")]
    assert (asked.p_value < 0.01).any()
    assert not [
        f for f in r.findings if f.test.group == "year = 1978" and "near_site" in f.sentence
    ]


def test_rules_of_two_columns_can_be_asked_for_alone():
    out = _sweep(_later_income(), designs=["corner"])
    assert out.findings[0].headline == "A jump in later income at the score cutoff of each school"
    out = _sweep(_healthy(), designs=["corner"], targets=["health"])
    assert out.findings[0].test.target == "health" and out.findings[0].test.group is not None


def test_the_number_of_workers_changes_nothing():
    df = _healthy(1500, seed=6)
    one, two = (_sweep(df, workers=k) for k in (1, 2))
    assert [(f.headline, f.sentence, f.grade, [(c.name, c.detail) for c in f.checks])
            for f in one.findings] == [
        (f.headline, f.sentence, f.grade, [(c.name, c.detail) for c in f.checks])
        for f in two.findings]
    assert one.notes == two.notes


def test_the_report_tells_a_rule_once_and_in_words():
    from natex.sweep.report import _account

    lines = _account(_sweep(_later_income(600), targets=["later income"]))
    assert [q for q in lines if "admitted" in q] == [
        "admitted is yes exactly where score reaches a value that depends on school: 60 for A, 65 "
        "for B and 70 for C"]
