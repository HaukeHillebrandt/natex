"""What one unit of the treatment does, where a rule or a switch at a cutoff is known."""

import json
import re

import numpy as np
import pandas as pd
import pytest

from natex.sweep.columns import build_table
from natex.sweep.designs import Job, groupings, plan, run_job
from natex.sweep.per_unit import amounts_of, by_rule, per_switch
from natex.sweep.runner import _turned, sweep


def _sweep(df, **options):
    return sweep(df, rng=np.random.default_rng(0), replicas=199, **options)


def _lead(out, target, running=None):
    """The finding about ``target`` (along ``running``)."""
    return next(f for f in out.findings if f.test.target == target and
                running in (None, f.test.running))


def _grants(n=1500, seed=0, low=0, high=5000, per=0.0008, **more):
    """From 60 points on a school gets a larger grant, and every unit of it raises results."""
    rng = np.random.default_rng(seed)
    points = rng.uniform(0, 100, n).round(2)
    grant = np.where(points >= 60, high, low)
    return pd.DataFrame({"points": points, "grant": grant, **more,
                         "results": 20 + 0.1 * points + per * grant + rng.normal(0, 2.5, n)})


def _benefits(n=2500, seed=1, skewed=False):
    """A benefit rises by 0.4 per unit of earnings up to a cap, and every unit of it makes people
    look for work a little longer."""
    rng = np.random.default_rng(seed)
    earnings = (np.exp(rng.normal(7, 0.9, n)) if skewed else rng.uniform(200, 3000, n)).round(1)
    benefit = np.minimum(0.4 * earnings, 480).round(1)
    slope = 1.5 * np.log(earnings) if skewed else 0.002 * earnings
    return pd.DataFrame({"earnings": earnings, "benefit": benefit,
                         "weeks": 10 + slope + 0.02 * benefit + rng.normal(0, 1.2, n)})


def _insured(n=2000, seed=0, below=0.0, above=0.5, does=4.0, name="insured"):
    """From 60 points on people may take out an insurance. Some do, and they see a doctor more."""
    rng = np.random.default_rng(seed)
    points = rng.uniform(0, 100, n).round(2)
    has = rng.random(n) < np.where(points >= 60, above, below)
    return pd.DataFrame({"points": points, name: np.where(has, "yes", "no"),
                         "visits": 9 + 0.02 * points + does * has + rng.normal(0, 2.5, n)})


# ---------------------------------------------------------------------------------------
# which columns are amounts, and what a rule makes of them
# ---------------------------------------------------------------------------------------


def _turn(table, running, column, c, kind):
    (amount,) = amounts_of(table[column])
    return by_rule(table, table[running], amount, c, kind)


@pytest.mark.parametrize("values, amounts", [
    ([0, 5000], {"col": {0, 5000}}), ([1.5, 1.25], {"col": {1.25, 1.5}}), ([0, 1], {}),
    ([1, 2], {}),
    (["gold", "silver"], {}), ([20, 15, 30], {"col": {20, 15, 30}}), ([1, 2, 3], {})])
def test_two_amounts_are_an_amount_and_yes_or_no_is_none(values, amounts):
    table = build_table(pd.DataFrame({"col": np.resize(values, 90), "y": np.arange(90.0) ** 1.5}))
    v = next(v for v in table.variables if v.source == "col")
    assert {a.key: set(a.values) for a in amounts_of(v)} == amounts


def test_years_and_codes_are_no_amounts():
    table = build_table(pd.DataFrame({
        "year": np.resize([2010, 2015], 90), "district": np.resize([82010, 82010, 82020], 90),
        "y": np.arange(90.0) ** 1.5}))
    assert not any(amounts_of(v) for v in table.variables if v.source != "y")


def test_an_amount_behind_a_yes_or_no_column_is_not_lost():
    """Eligible schools get 5000 and pay a fee of 15 instead of 20: one switch, two amounts."""
    yes = np.resize([0, 1, 1], 90)
    table = build_table(pd.DataFrame({"eligible": yes, "grant": 5000 * yes, "fee": 20 - 5 * yes,
                                      "y": np.arange(90.0) ** 1.5}))
    amounts = {a.key: a for a in amounts_of(table["eligible"])}
    assert set(amounts) == {"grant", "fee"}
    for name, (no, yes_) in {"grant": (0, 5000), "fee": (20, 15)}.items():
        assert np.allclose(amounts[name].values, np.where(yes == 1, yes_, no)), name


@pytest.mark.parametrize("name, values, amount", [
    ("injtype", range(1, 9), False), ("injtype", range(3, 11), True),
    ("lessons", range(1, 9), True),
    ("hours", [0, 1, 2], True), ("hours", [1, 2], True), ("hours", [0, 1], False),
    ("status", range(4), False), ("tax", range(1, 9), True), ("copay_eur", range(1, 9), True),
    ("tax", [-1, 0, 1], False), ("Q2_8", [-1, 1, 2, 3, 4], False), ("Q2_8", [-2, 1, 4], True)])
def test_one_more_of_a_kind_means_nothing(name, values, amount):
    """1 to 8 say what was hurt, unless the name says that they count something."""
    df = pd.DataFrame({name: np.resize(list(values), 240), "y": np.arange(240.0) ** 1.5})
    v = next(v for v in build_table(df).variables if v.source == name)
    assert bool(amounts_of(v)) is amount


def test_numbers_for_kinds_are_no_amounts():
    """School tracks 1, 2 and 3 by score: track 3 is not three times track 1."""
    table = build_table(pd.DataFrame({
        "track": np.repeat([1, 2, 3], 40), "fee": np.resize([100, 150, 400], 120),
        "x": np.random.default_rng(0).normal(size=120)}))
    assert not amounts_of(table["track"]) and amounts_of(table["fee"])


@pytest.mark.parametrize("cut, before, after", [(40, 0, 2000), (70, 2000, 5000)])
def test_what_a_rule_with_steps_does_at_each_of_them(cut, before, after):
    x = np.random.default_rng(0).uniform(0, 100, 600).round(1)
    table = build_table(pd.DataFrame({"points": x, "grant": np.select([x >= 70, x >= 40],
                                                                    [5000, 2000], 0)}))
    c = float(x[x >= cut].min())
    turn = _turn(table, "points", "grant", c, "jump")
    assert (turn.before, turn.after) == (before, after) and turn.change == after - before
    assert _turn(table, "points", "grant", c, "kink") is None  # it does not bend there


def test_what_a_cap_does_to_a_slope():
    df = _benefits()
    turn = _turn(build_table(df), "earnings", "benefit", 1200.0, "kink")
    assert turn.before == pytest.approx(0.4, abs=1e-3) and turn.after == pytest.approx(0, abs=1e-3)
    assert _turn(build_table(df), "earnings", "benefit", 1200.0, "jump") is None


def test_a_slope_on_a_logarithmic_axis_is_that_at_the_cutoff():
    """Along log earnings a benefit of 0.4 per unit rises by 0.4 x 1200 x ln 10 per tenfold."""
    table = build_table(_benefits(skewed=True))
    assert table["earnings"].transform == "log10"
    turn = _turn(table, "earnings", "benefit", np.log10(1200.0), "kink")
    assert turn.change == pytest.approx(-0.4 * 1200 * np.log(10), rel=0.01)


def test_a_line_with_a_step_and_a_bend():
    """Below 50 points nothing, then 1000 and 20 more for every point: the step counts for a jump.
    A bend in the outcome next to a step has two possible reasons."""
    x = np.random.default_rng(3).uniform(0, 100, 900).round(1)
    table = build_table(pd.DataFrame({
        "points": x, "aid": np.where(x >= 50, 1000 + 20 * (x - 50), 0).round(1)}))
    c = float(x[x >= 50].min())
    assert _turn(table, "points", "aid", c, "jump").change == pytest.approx(1000, abs=5)
    assert _turn(table, "points", "aid", c, "kink") is None


# ---------------------------------------------------------------------------------------
# a switch that only a part of the rows follows
# ---------------------------------------------------------------------------------------


def _switchers(rng, n, always, comply, curve=0.0):
    x, u = rng.uniform(0, 1, n), rng.normal(size=n)
    keen = np.argsort(np.argsort(0.8 * u + rng.normal(size=n))) / n  # those who take it differ
    d = (keen < always + comply * (x >= 0.6)).astype(float)
    return x, 2 + 3 * x + curve * np.sin(5 * x) + d + 0.8 * u + rng.normal(0, 0.6, n), d


@pytest.mark.parametrize("always, comply, curve", [(0, 0.5, 0), (0.2, 0.45, 0), (0, 0.8, 1.2)])
def test_the_interval_for_those_who_switch_holds_the_truth(always, comply, curve):
    rng, held = np.random.default_rng(11), []
    for _ in range(60):
        x, y, d = _switchers(rng, 700, always, comply, curve)
        size, (low, high) = per_switch(x, y, d, 0.6, 0.3)
        assert low <= size <= high
        held.append(low <= 1 <= high)
    assert np.mean(held) >= 0.88


def test_a_weak_switch_says_that_it_cannot_tell():
    rng = np.random.default_rng(2)
    ends = [per_switch(*_switchers(rng, 300, 0.3, 0.1), 0.6, 0.2)[1] for _ in range(20)]
    assert np.mean([np.isinf(e).all() for e in ends]) > 0.6


def test_nothing_can_be_divided_by_nothing():
    x = np.linspace(0, 1, 50)
    size, ends = per_switch(x, x, np.zeros(50), 0.6, 0.3)
    assert np.isnan(size) and np.isnan(ends).all()
    size, ends = per_switch(x, x, np.zeros(50), 0.6, 0.01)  # two rows
    assert np.isnan(size) and np.isnan(ends).all()


# ---------------------------------------------------------------------------------------
# the whole sweep
# ---------------------------------------------------------------------------------------


def test_a_grant_is_told_per_unit_of_it(tmp_path):
    out = _sweep(_grants())
    f = _lead(out, "results", "points")
    per = f.effect.per_unit
    assert per.of == "grant" and per.unit == "1 of grant"
    assert per.estimate == pytest.approx(f.effect.estimate / 5000)
    assert per.interval == pytest.approx([q / 5000 for q in f.effect.ci])
    assert per.interval[0] < 0.0008 < per.interval[1]
    assert "That is exactly where grant = 5000 switches. There grant goes from 0 to 5000: for " \
           "every 1000 more, the average of results is 0." in f.sentence
    assert f.sentence.count("95% interval") == 2
    assert f.assumption.endswith("The size per unit of grant needs one thing more: the rule works "
                                 "through nothing but grant.")
    told = json.loads((out.save(tmp_path) / "findings.json").read_text())
    mine = next(d for d in told["findings"] if d["headline"] == f.headline)["effect"]["per_unit"]
    assert mine["estimate"] == pytest.approx(per.estimate) and len(mine["interval"]) == 2
    assert mine["of"] == "grant" and "nothing but grant" in mine["holds_if"]


def test_a_discount_is_told_for_every_unit_less():
    f = _lead(_sweep(_grants(low=20, high=15, per=-1.0)), "results", "points")
    assert (
        "There grant goes from 20 to 15: for every 1 less, the average of results is" in f.sentence
    )
    size, low, high = map(float, re.search(
        r"for every 1 less, the average of results is (\S+) higher \(95% interval (\S+) to (\S+)\)",
        f.sentence).groups())
    assert low < size < high
    assert f.effect.per_unit.estimate == pytest.approx(-1.0, abs=0.25)
    assert f.effect.per_unit.interval[0] < -1 < f.effect.per_unit.interval[1]


@pytest.mark.parametrize("seed, skewed", [(1, False), (2, True)])
def test_a_bend_is_told_per_unit_of_the_benefit_that_bends(seed, skewed):
    """The regression kink design: the bend of the outcome over that of the benefit."""
    f = _lead(_sweep(_benefits(seed=seed, skewed=skewed)), "weeks", "earnings")
    assert f.test.kind == "kink"
    per = f.effect.per_unit
    assert per.of == "benefit" and per.interval[0] < 0.02 < per.interval[1]
    assert per.estimate == pytest.approx(0.02, rel=0.35)
    assert "There the slope of benefit goes from +40 to 0 per 100 units of earnings: for every " \
        in f.sentence
    assert " more, the average of weeks is " in f.sentence


def test_those_who_switch_are_told_apart_from_those_who_do_not():
    f = _lead(_sweep(_insured(seed=1)), "visits", "points")
    assert "goes from 0% to" in f.sentence
    end = f.sentence.split("For the rows that switch there, the average of visits is ")[1]
    assert "higher (95% interval" in end
    per = f.effect.per_unit
    assert per.of == "insured" and per.interval[0] < 4 < per.interval[1]
    assert per.estimate == pytest.approx(4, rel=0.4) and per.unit == "insured, instead of not"
    assert "the cutoff works through nothing but insured" in f.assumption
    assert "no rows switch the other way" in f.assumption


def test_those_who_lose_it_there():
    """At 60 points an insurance ends. The size per unit is that of having it."""
    f = _lead(_sweep(_insured(n=3000, seed=1, below=0.6, above=0.0)), "visits", "points")
    assert "For the rows that switch there, the average of visits is " in f.sentence
    assert "lower (95% interval" in f.sentence.split("For the rows that switch there")[1]
    assert f.effect.per_unit.estimate == pytest.approx(4, rel=0.4)


def test_an_amount_that_not_everybody_takes():
    df = _insured(name="aid", does=4.0)
    df["aid"] = np.where(df["aid"] == "yes", 2000, 0)
    f = _lead(_sweep(df), "visits", "points")
    assert f.effect.per_unit.of == "aid"
    assert f.effect.per_unit.estimate == pytest.approx(0.002, rel=0.4)
    assert re.search(
        r"For the rows that switch there, the average of visits is \S+ higher for every "
        r"1000 more of aid \(95% interval \S+ to \S+\)\.",
        f.sentence,
    )


def test_a_yes_or_no_that_everybody_follows_says_nothing_twice():
    f = _lead(_sweep(_grants(high=1, per=4.0)), "results", "points")
    assert "That is exactly where grant switches." in f.sentence
    assert f.effect.per_unit is None and f.sentence.count("95% interval") == 1


def test_two_amounts_that_change_at_once_cannot_be_told_apart():
    df = _grants()
    df["hours"] = np.where(df["points"] >= 60, 12, 3)
    f = _lead(_sweep(df), "results", "points")
    assert "There grant and hours change at once, so nobody can tell what one unit of each does." \
        in f.sentence
    assert f.effect.per_unit is None and "for every" not in f.sentence


def test_the_name_of_the_rule_is_no_rival_of_its_amount():
    df = _grants()
    df["eligible"] = np.where(df["points"] >= 60, "yes", "no")
    f = _lead(_sweep(df), "results", "points")
    assert f.effect.per_unit.of == "grant" and "There grant goes from 0 to 5000" in f.sentence


def test_what_else_switches_there_must_come_from_the_amount():
    """Most schools with the grant have lessons in the afternoon. If not because of the grant, a
    part of its effect is theirs."""
    df, rng = _grants(), np.random.default_rng(1)
    df["lessons"] = np.where(rng.random(len(df)) < np.where(df["points"] >= 60, 0.7, 0.1), "yes",
                             "no")
    f = _lead(_sweep(df), "results", "points")
    assert "goes from" in f.sentence.split("the share of rows with lessons ")[1]
    assert "There grant goes from 0 to 5000: for every 1000 more" in f.sentence
    assert f.effect.per_unit.holds_if == ("the rule works through nothing but grant, and lessons "
                                          "changes only because of it")
    assert f.assumption.endswith(f"needs one thing more: {f.effect.per_unit.holds_if}.")


def test_without_a_rule_there_is_no_size_per_unit():
    rng = np.random.default_rng(0)
    df = _grants(per=0.0).drop(columns="grant")
    up = df["points"] >= 60
    df["results"] += 4 * up
    df["wage"] = 30 + 5 * up + rng.normal(0, 3, len(df))  # another outcome, not the reason
    f = next(f for f in _sweep(df).findings if f.test.running == "points")
    assert f.effect.per_unit is None and "for every" not in f.sentence


def test_a_cutoff_named_in_advance_finds_its_amount():
    out = _sweep(_grants(), at=[("points", 60, "the grant starts")], search=False)
    f = _lead(out, "results")
    assert "That is the point named in advance: the grant starts." in f.sentence
    assert "There grant goes from 0 to 5000: for every 1000 more" in f.sentence
    assert f.effect.per_unit.estimate == pytest.approx(f.effect.estimate / 5000)


def test_a_cutoff_named_after_a_column_says_which_one_is_the_treatment():
    """Not every school gets the same grant from 60 points on, and some get one below."""
    rng = np.random.default_rng(5)
    df = _grants(n=2500, seed=1)
    df["grant"] = (df["grant"] * rng.uniform(0.5, 1.5, len(df)) + rng.choice(
        [0, 1500], len(df), p=[0.8, 0.2])).round()
    df["results"] = 20 + 0.1 * df["points"] + 0.0008 * df["grant"] + rng.normal(0, 2.5, len(df))
    f = _lead(_sweep(df, at=[("points", 60, "grant")], search=False), "results")
    per = f.effect.per_unit
    assert per.of == "grant" and per.interval[0] < 0.0008 < per.interval[1]
    assert "That is exactly where the average of grant goes from " in f.sentence
    assert re.search(r"\. The average of results is 0\.\d+ higher for every 1000 more of grant "
                     r"\(95% interval \S+ to \S+\)\.$", f.sentence)
    out = _sweep(df, at=[("points", 60, "a law")], search=False)
    assert out.found  # but nobody says that the grant is the reason
    assert all(f.effect.per_unit is None for f in out.findings)


def test_a_rule_inside_one_group():
    rng = np.random.default_rng(5)
    n = 3000
    df = _grants(n=n)
    df["region"] = rng.choice(["North", "South", "West"], n)
    df["grant"] = np.where((df["points"] >= 60) & (df["region"] == "North"), 5000, 0)
    df["results"] = 20 + 0.1 * df["points"] + 0.001 * df["grant"] + rng.normal(0, 2.5, n)
    f = next(f for f in _sweep(df).findings if f.test.design == "within")
    assert f.test.group == "region = North" and f.effect.per_unit.of == "grant"
    assert f.effect.per_unit.interval[0] < 0.001 < f.effect.per_unit.interval[1]
    assert "There grant goes from 0 to 5000" in f.sentence


def test_a_price_that_changes_once_in_a_series():
    rng = np.random.default_rng(6)
    year = 1950 + np.arange(140) / 2
    price = np.where(year >= 1990, 12.0, 8.0)
    df = pd.DataFrame({"year": year, "price": price,
                       "sales": 500 + 0.5 * (year - 1950) - 6 * price + rng.normal(0, 4, 140)})
    f = _lead(_sweep(df), "sales")
    assert (
        f.test.design == "its" and "There price goes from 8 to 12: for every 1 more" in f.sentence
    )
    assert f.effect.per_unit.estimate == pytest.approx(-6, abs=2)


def test_outcomes_on_other_scales():
    df = _grants(n=3000)
    rng = np.random.default_rng(7)
    df["price"] = np.exp(2 + 1.1 * rng.normal(size=len(df)) + 0.0004 * df["grant"])
    df["passed"] = (rng.random(len(df)) < 0.3 + 0.00005 * df["grant"]).astype(int)
    for y, words in (("price", "% higher (95% "
                               "interval +"), ("passed", " percentage points higher")):
        f = _lead(_sweep(df[["points", "grant", y]]), y, "points")
        assert words in f.sentence.split("for every 1000 more")[1], f.sentence


def test_many_that_switch_cannot_be_told_apart():
    df = _insured(n=2500)
    rng = np.random.default_rng(8)
    df["member"] = np.where((df["points"] >= 60) & (rng.random(len(df)) < 0.7), "yes", "no")
    f = _lead(_sweep(df), "visits", "points")
    assert f.effect.per_unit is None and "that switch there" not in f.sentence


def test_a_column_that_only_changes_its_mix_is_no_treatment():
    """From 60 points on half of the rows are of another kind, and below a third of them: other
    kinds of rows may begin there. Only a cutoff that somebody named makes it a switch."""
    df = _insured(n=3000, below=0.2, above=0.75)
    f = _lead(_sweep(df), "visits", "points")
    assert f.effect.per_unit is None
    f = _lead(_sweep(df, at=[("points", 60, "a reform")], search=False), "visits")
    assert f.effect.per_unit.of == "insured" and "For the rows that switch there" in f.sentence


def test_an_answer_of_no_has_a_size_per_unit_too():
    out = _sweep(_grants(n=600, per=0.0), at=[("points", 60, "the grant")], search=False, fdr=1,
                 targets=["results"], designs=["rd"])
    f = next(f for f in out.findings if f.test.kind == "jump")
    assert not f.test.clear
    assert f.effect.per_unit.interval[0] < 0 < f.effect.per_unit.interval[1]
    assert re.search(
        r"There grant goes from 0 to 5000, so every 1000 more could change the average of "
        r"results by \N{MINUS SIGN}\S+ to \S+\.",
        f.sentence,
    )


@pytest.mark.parametrize("df, column, told, no", [
    (_benefits(), "benefit", "benefit follows a rule: it changes its slope at earnings = 1200",
     "it follows a rule along earnings and changes its slope at 1200, so it is no outcome"),
    (_grants(), "grant", "grant = 5000 follows a rule: it switches at points = 60",
     "it follows a rule along points and switches at 60, so it is no outcome")])
def test_a_rule_bends_or_switches_in_every_account_of_it(df, column, told, no):
    from natex.sweep.report import _account

    out = _sweep(df, search=False, targets=[column], at=[(df.columns[0], 50, "a guess")])
    assert _account(out)[0] == told
    assert any(n.endswith(no) for n in out.notes), out.notes


def _check(f, name):
    return next(c for c in f.checks if c.name == name)


def _aged(df, seed=5):
    return df.assign(age=np.random.default_rng(seed).uniform(18, 65, len(df)).round())


def test_the_treatment_is_not_held_fixed():
    """Among people with the same benefit nothing is left of what the benefit does."""
    f = _lead(_sweep(_aged(_benefits()), targets=["weeks"]), "weeks", "earnings")
    held = _check(f, "other variables")
    assert held.passed and held.detail == "remains when other variables are held fixed (1 tried)"
    assert f.grade in ("strong", "moderate")


def test_a_treatment_that_is_named_is_not_held_fixed():
    df = _aged(_grants(n=2500))
    rng = np.random.default_rng(3)  # not everybody gets the same
    grant = (df["grant"] * rng.uniform(0.8, 1.2, len(df)) + rng.choice([0, 700], len(df))).round()
    df = df.assign(grant=grant, results=df["results"] + 0.0008 * (grant - df["grant"]))
    f = _lead(_sweep(df, at=[("points", 60, "grant")], search=False), "results")
    held = _check(f, "other variables")
    assert held.passed and held.detail == "remains when other variables are held fixed (1 tried)"


def test_what_the_rule_gives_is_no_group_to_leave_out():
    """From 60 points on people get one of two things, and nobody gets them below. Without those
    who get the first one, there is hardly anybody left above."""
    rng = np.random.default_rng(1)
    points, sex = rng.uniform(0, 100, 1500).round(2), rng.choice(["f", "m"], 1500)
    plan = np.select([points < 60, points < 80], ["none", "small"], "large")
    df = pd.DataFrame(
        {
            "points": points,
            "plan": plan,
            "sex": sex,
            "results": 20 + 0.05 * points + 4 * (points >= 60) + rng.normal(0, 2.5, 1500),
        }
    )
    f = _lead(_sweep(df, targets=["results"]), "results")
    assert "That is exactly where plan = none and plan = small switch." in f.sentence
    assert _check(f, "no single group").detail == "remains without any one of 2 groups"  # f, m


def test_an_amount_in_unequal_steps_switches_and_does_not_bend():
    """A grant with five levels is read as a rule made of straight lines. Where it takes a step the
    words say so, as they do for one with two levels."""
    rng = np.random.default_rng(0)
    size = np.round(rng.uniform(0, 100, 3000), 1)
    grant = np.array([0, 100, 250, 1500, 1800])[
        np.searchsorted([15, 30, 45, 70], size, side="right")
    ]
    f = _lead(_sweep(pd.DataFrame({"size": size, "grant": grant, "score": np.round(
        20 + 0.05 * size + 0.004 * grant + rng.normal(0, 2, 3000), 2)})), "score")
    assert "That is exactly where grant switches. There grant goes from 250 to 1500" in f.sentence
    assert f.effect.per_unit.interval[0] <= 0.004 <= f.effect.per_unit.interval[1]


def test_unequal_steps_that_only_one_group_gets():
    rng = np.random.default_rng(1)
    size, kind = np.round(rng.uniform(0, 100, 5000), 1), rng.choice(["rural", "urban"], 5000)
    grant = np.array([0, 100, 250, 1500, 1800])[
        np.searchsorted([15, 30, 45, 70], size, side="right")
    ]
    grant = np.where(kind == "rural", grant, 0)
    out = _sweep(pd.DataFrame({"size": size, "kind": kind, "grant": grant, "score": np.round(
        20 + 0.05 * size + 0.004 * grant + rng.normal(0, 2, 5000), 2)}), designs=["within"])
    f = _lead(out, "score")
    assert f.test.group == "kind = rural" and "grant switches" in f.sentence, f.sentence
    assert "There grant goes from 250 to 1500" in f.sentence
    assert not any("changes its slope" in note for note in out.notes), out.notes


@pytest.mark.parametrize("values", [("yes", "no"), (2000, 0)])
def test_no_groups_are_made_of_what_a_cutoff_is_named_after(values):
    """Those who take an insurance just above the limit are others than those who have one just
    below it: that the former are healthier is no effect of anything."""
    df = _insured(n=3000, below=0.2, above=0.75)
    df["insured"] = np.where(df["insured"] == "yes", *values)
    df["region"] = np.resize(["north", "south"], len(df))

    def groups(label):
        jobs = plan(build_table(df), at=[("points", 60, label)])
        return {g.split(" ")[0] for j in jobs if j.design == "within" for g in j.groups}

    assert groups("insured") == {"region"} and groups("a reform") == {"region", "insured"}


def test_the_switch_of_a_treatment_is_not_told_as_a_jump_among_the_treated():
    """Fewer of the owners are veterans from some quarter on. "Fewer of the veterans are owners"
    says the same where nobody knows better, but not if the quarter is that of the veterans."""
    turned = {"a reform": 0, "veteran": 0}
    for seed in (2, 4, 6):
        rng, n = np.random.default_rng(seed), 30_000
        born = rng.integers(-40, 40, n) + 0.5
        veteran = rng.random(n) < np.interp(born, [-5, 8], [0.56, 0.2]) - 0.06 * (born > 0)
        owner = rng.random(n) < np.where(veteran & (born < 0), 0.38, 0.3)
        table = build_table(pd.DataFrame({"born": born, "veteran": np.where(veteran, "yes", "no"),
                                          "owner": np.where(owner, "yes", "no")}))
        groups = {"veteran": (), "owner": ()} | {
            names[0].split(" ")[0]: names for _, names in groupings(table)[0]}
        for label in turned:
            job = Job("within", "born", ("veteran",), groups=groups["owner"], at=0.0, label=label)
            t = next(t for t in run_job(table, job, np.random.default_rng(0), replicas=99)
                     if t.kind == "jump")
            turned[label] += _turned(table, t, {*groups["veteran"], *groups["owner"]},
                                     np.random.default_rng(0)) is not t
    assert turned == {"a reform": 3, "veteran": 0}


def test_a_named_cutoff_is_not_asked_again_because_it_is_zero():
    """Zero is a cutoff of its own where a column has both signs. Asked twice, the groups of those
    who take the treatment came back in through that door."""
    df = _insured(n=1500, below=0.2, above=0.75)
    df["points"] = (df["points"] - 60).round(2)
    options = dict(designs=["rd", "within"])
    assert "natural" in set(_sweep(df, **options).tests["stage"])
    named = _sweep(df, at=[("points", 0, "insured")], **options).tests
    assert "natural" not in set(named["stage"]) and "zero" not in set(named["label"])


def test_how_many_switch_is_told_once():
    """The sentence says it anyway if the switch itself is a clear finding."""
    df = _insured(n=2000, seed=1)
    named = dict(at=[("points", 60, "insured")], search=False)
    for options in ({}, {"targets": ["visits"]}):
        f = _lead(_sweep(df, **named, **options), "visits")
        assert f.sentence.count("the share of rows with insured goes from 0% to") == 1, f.sentence
        assert "For the rows that switch there, the average of visits is " in f.sentence


def test_how_much_of_an_amount_not_all_of_them_get():
    """Above 60 points people may ask for a grant of any size. Some do."""
    df, rng = _insured(n=2500, seed=2, does=0.0), np.random.default_rng(3)
    df["aid"] = np.where(df.pop("insured") == "yes", rng.integers(5, 30, len(df)) * 100, 0)
    df["visits"] += 0.002 * df["aid"]
    f = _lead(_sweep(df, at=[("points", 60, "aid")], search=False, targets=["visits"]), "visits")
    assert re.search(
        r"There the average of aid goes from 0 to [789]\d\d\. The average of visits is \S+ "
        r"higher for every 100 more of aid \(95% interval",
        f.sentence,
    ), f.sentence


def test_an_answer_of_no_for_those_that_switch():
    """Who asks by name also hears how large an effect on those that switch could still be."""
    named = dict(at=[("points", 60, "insured")], search=False, fdr=1, targets=["visits"],
                 designs=["rd"])
    f = next(
        f for f in _sweep(_insured(n=900, does=0.0), **named).findings if f.test.kind == "jump"
    )
    assert not f.test.clear and f.effect.per_unit.interval[0] < 0 < f.effect.per_unit.interval[1]
    assert re.search(
        r"named in advance: insured\. There the share of rows with insured goes from 0% to "
        r"[45]\d%\. For the rows that switch there, the average of visits could change by "
        r"\N{MINUS SIGN}\S+ to \S+\.$",
        f.sentence,
    ), f.sentence
    df = _insured(n=900, does=0.0, name="aid")
    df["aid"] = np.where(df["aid"] == "yes", 2000, 0)
    f = next(f for f in _sweep(df, **{**named, "at": [("points", 60, "aid")]}).findings
             if f.test.kind == "jump")
    assert re.search(
        r"For the rows that switch there, every 1000 more of aid could change the average "
        r"of visits by \N{MINUS SIGN}\S+ to \S+\.$",
        f.sentence,
    )


def test_a_grant_of_a_thousand_is_not_told_twice():
    f = _lead(_sweep(_grants(high=1000, per=0.004)), "results", "points")
    assert f.sentence.endswith("There grant goes from 0 to 1000.")
    assert f.effect.per_unit.estimate == pytest.approx(f.effect.estimate / 1000)


def test_too_few_that_switch_are_told_so():
    """A named cutoff at which one in ten rows more take it: the data cannot tell what it does for
    each of them, and the sentence says so."""
    df = _insured(n=500, seed=3, below=0.45, above=0.55, does=0.0)
    df["visits"] += 5 * (df["points"] >= 60)  # something else changes there
    f = _lead(_sweep(df, at=[("points", 60, "insured")], search=False), "visits")
    assert f.sentence.endswith("Too few rows switch there to say what insured does for each of "
                               "them.")
    assert np.isinf(f.effect.per_unit.interval).all()
    assert f.effect.per_unit.told.endswith("the data cannot tell")
    assert "those that switch" not in f.assumption  # no size, and nothing that it needs


# ---------------------------------------------------------------------------------------
# the picture
# ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("table, target, titles", [
    (lambda: _benefits(), "weeks", ["The rule for benefit"]),
    (lambda: _insured(seed=1), "visits", ["Share of rows with insured"])])
def test_the_support_figure_shows_the_treatment_as_well(
    tmp_path, monkeypatch, table, target, titles
):
    pytest.importorskip("matplotlib")
    from natex.sweep import figures

    drawn = []
    monkeypatch.setattr(figures, "store", lambda fig, *_: drawn.append(
        [ax.get_title("left").replace("\n", " ") for ax in fig.axes]))
    out = _sweep(table())
    figures.support_figure(out.table, _lead(out, target), tmp_path)
    assert len(drawn[0]) == 3 and drawn[0][-1:] == titles
