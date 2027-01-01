"""The textbook difference-in-differences: two groups, before and after."""

import numpy as np
import pandas as pd
import pytest

from natex.report.style import mpl
from natex.sweep.columns import build_table
from natex.sweep.designs import plan
from natex.sweep.figures import lead_figure
from natex.sweep.runner import sweep


def _houses(effect=-14.0, n=1600, seed=0):
    """Sales in two years; an incinerator is built in between, near some of the houses."""
    rng = np.random.default_rng(seed)
    late, near = rng.random(n) < 0.5, rng.random(n) < 0.35
    rooms = rng.poisson(6, n)
    return pd.DataFrame({
        "year": np.where(late, 1981, 1978), "near": np.where(near, "yes", "no"), "rooms": rooms,
        "price": 80 + 4 * rooms + 18 * late - 9 * near + effect * late * near
        + rng.normal(0, 15, n),
        "age": rng.gamma(2, 9, n), "brick": rng.random(n) < 0.4, "baths": rng.poisson(1.8, n)})


def test_two_years_and_a_group_are_a_difference_in_differences():
    df = _houses()
    jobs = [j for j in plan(build_table(df)) if j.design == "waves"]
    assert {(j.running, j.group) for j in jobs} == {
        ("year = 1981", "near"), ("year = 1981", "brick")}
    out = sweep(df, replicas=199)
    lead = next(f for f in out.findings if f.test.design == "waves")
    assert (lead.test.target, lead.test.group) == ("price", "near")
    assert lead.effect.ci[0] < -14 < lead.effect.ci[1]
    assert lead.grade == "moderate"  # two periods cannot show that the groups moved in parallel
    assert "that the change among the others implies" in lead.sentence
    assert "two periods" in lead.assumption


def test_one_interaction_of_two_traits_is_one_finding():
    """More of the women are married in the later survey: so are more of the married women."""
    rng = np.random.default_rng(6)
    n = 3000
    late, female = rng.random(n) < 0.5, rng.random(n) < 0.5
    married = rng.random(n) < 0.4 + 0.25 * late * female
    df = pd.DataFrame({"year": np.where(late, 85, 78), "female": female * 1,
                       "married": married * 1, "wage": rng.normal(10, 3, n)})
    out = sweep(df, replicas=199)
    waves = [f for f in out.findings if f.test.design == "waves"]
    assert len(waves) == 1 and {waves[0].test.target, waves[0].test.group} == {"female", "married"}


def test_without_an_effect_there_is_no_finding():
    alarms = 0
    for seed in range(12):
        out = sweep(_houses(effect=0, n=500, seed=seed), replicas=99, designs=["waves"])
        alarms += bool(out.findings)
    assert alarms <= 2


def test_a_product_column_declares_the_comparison():
    """Workers' compensation: ``after``, ``high`` and ``after_high``, but no date."""
    rng = np.random.default_rng(1)
    n = 2000
    after, high = rng.random(n) < 0.5, rng.random(n) < 0.4
    df = pd.DataFrame({"after": after * 1, "high": high * 1, "after_high": after * high * 1,
                       "weeks": np.exp(1 + 0.3 * high + 0.35 * after * high
                                       + rng.normal(0, 0.9, n)),
                       "male": (rng.random(n) < 0.7) * 1, "age": rng.normal(40, 10, n)})
    jobs = [j for j in plan(build_table(df)) if j.design == "waves"]
    assert [(j.running, j.group) for j in jobs] == [("after", "high")]
    lead = sweep(df, replicas=199).findings[0]
    assert lead.test.design == "waves" and lead.test.target == "weeks"


def test_the_interaction_of_two_traits_is_no_before_and_after():
    rng = np.random.default_rng(2)
    black, female = rng.random(900) < 0.5, rng.random(900) < 0.5
    df = pd.DataFrame({"black": black * 1, "female": female * 1, "blckfem": black * female * 1,
                       "wage": rng.normal(20, 4, 900)})
    assert not [j for j in plan(build_table(df)) if j.design == "waves"]


def test_the_figure_shows_all_four_groups_of_values(tmp_path):
    pytest.importorskip("matplotlib")
    out = sweep(_houses(), replicas=199)
    lead = next(f for f in out.findings if f.test.design == "waves")
    paths = lead_figure(out.table, lead, tmp_path)
    assert paths.png.stat().st_size > 20_000
    mpl().close("all")


def test_one_city_is_compared_with_the_other_cities_not_with_the_noise_of_its_rows():
    """Every city has a year of its own, shared by all of its shops: 24 shops are not 24 cities."""
    rng = np.random.default_rng(6)
    city, year, shop = (g.ravel() for g in np.meshgrid(np.arange(30), [82, 87], np.arange(24)))
    own = rng.normal(0, 3, (30, 2))
    df = pd.DataFrame({"town": [f"T{c:02d}" for c in city], "year": year,
                       "sales": 50 + own[city, (year == 87) * 1] + rng.normal(0, 1, city.size)})
    quiet = [f for f in sweep(df, replicas=99).findings if f.grade != "weak"]
    assert quiet == []
    df.loc[(df.town == "T07") & (df.year == 87), "sales"] += 25
    lead = sweep(df, replicas=99).findings[0]
    assert (lead.test.design, lead.test.group, lead.test.target) == ("waves", "town = T07", "sales")
    placebo = next(c for c in lead.checks if c.name == "placebo groups")
    assert placebo.passed and "29 other groups" in placebo.detail and lead.grade == "moderate"


def test_a_declared_interaction_shows_which_factor_is_the_period():
    """``chg`` says nothing about time, but its rows are alike in everything; high earners are
    not. An interaction of two ways in which people differ is no comparison of periods."""
    rng = np.random.default_rng(3)
    n = 4000
    rich, chg = rng.random(n) < 0.4, rng.random(n) < 0.5
    df = pd.DataFrame({"weeks out": np.exp(1.2 + 0.2 * rich + 0.35 * rich * chg
                                           + rng.normal(0, 1.2, n)),
                       "chg": chg * 1, "rich": rich * 1, "chrich": rich * chg * 1,
                       "male": (rng.random(n) < 0.6 + 0.3 * rich) * 1, "age": rng.normal(
                           34 + 6 * rich, 10, n), "married": (rng.random(n) < 0.5 + 0.2 * rich) * 1,
                       "pay": 300 + 400 * rich + rng.normal(0, 90, n), "size": rng.normal(size=n)})
    lead = sweep(df, replicas=99, designs=["waves"]).findings[0]
    assert (lead.test.running, lead.test.group, lead.test.target) == ("chg", "rich", "weeks out")
    assert "chg is taken for the later period" in lead.assumption
    # the benefit is what the law changed: without it nothing is left, and that is no fault
    df["benefit"] = 100 + 60 * rich * chg + rng.normal(0, 5, n)
    df["weeks out"] = np.exp(1.2 + (df.benefit - 100) / 90 + rng.normal(0, 1.2, n))
    out = sweep(df, replicas=99, designs=["waves"], targets=["weeks out"]).findings
    check = next(c for c in out[0].checks if c.name == "other variables")
    assert check.passed is None and "when benefit is held fixed" in check.detail
    late = df.male * (df.age > 35)
    df = df.drop(columns=["chg", "chrich"]).assign(old=(df.age > 35) * 1, oldmale=late * 1)
    assert not [j for j in plan(build_table(df)) if j.design == "waves"]


@pytest.mark.parametrize("name, one", [("pre_post", 1981), ("follow_up", 1981), ("baseline", 1978)])
def test_the_one_of_a_period_column_is_later_or_earlier(name, one):
    """pre_post was read as "before", so a loss of 14 was told as a gain, and a table with a
    column "baseline" had no periods at all."""
    df = _houses()
    df[name] = (df.pop("year") == one).astype(int)
    lead = next(
        f for f in sweep(df, replicas=99, designs=["waves"]).findings if f.test.group == "near"
    )
    assert lead.headline == "A smaller rise in price for near afterwards than for the others"
    assert lead.effect.ci[0] < -14 < lead.effect.ci[1] and "is taken for" not in lead.assumption


@pytest.mark.parametrize("name", ["part_time", "first_time_buyer", "after_school", "year_round"])
def test_a_trait_with_a_word_of_time_in_its_name_is_no_period(name):
    """The gap between women and men in part-time jobs was reported as a change over time, and
    no search looked at who works part-time."""
    df = _houses()
    df[name] = (df.pop("year") == 1981).astype(int)
    df["year"] = np.random.default_rng(1).choice([1978, 1981], len(df))
    jobs = [j for j in plan(build_table(df)) if j.design == "waves"]
    assert {j.running for j in jobs} == {"year = 1981"}
    assert name in next(j.targets for j in jobs if j.group == "near")


def _surveys(seed, names=("public", "private"), share=(0.35, 0.65), changes=(2.5, 0.3), n=1000,
             years=(2010, 2014)):
    """Two surveys; the days absent change by another amount in every sector."""
    g = np.random.default_rng(seed)
    late, sector = np.repeat([0, 1], n // 2), g.choice(len(names), n, p=share)
    df = pd.DataFrame({
        "survey": np.array(years, dtype=object)[late], "sector": np.array(names)[sector],
        "absent": np.round(8 + late * np.array(changes)[sector] + g.normal(0, 2, n), 1),
        "age": g.integers(20, 64, n)})
    return df.infer_objects().sample(frac=1, random_state=seed).reset_index(drop=True)


@pytest.mark.parametrize("changes, headline", [
    ((2.5, 0.3), "A jump in absent for public"), ((-0.2, 2.5), "A jump in absent for private"),
    ((-2.5, -0.3), "A drop in absent for public"), ((2.5, -0.5), "A jump in absent for public")])
@pytest.mark.parametrize("seed", range(2))
def test_public_against_private_is_told_once_and_for_who_changed(changes, headline, seed):
    df = _surveys(seed, changes=changes)
    jobs = [j for j in plan(build_table(df)) if j.design == "waves"]
    assert len(jobs) == 1 and len({j.group for j in jobs}) == 1
    out = sweep(df.rename(columns={"survey": "survey_year"}), replicas=99, designs=["waves"],
                rng=np.random.default_rng(seed))
    found = [f.headline for f in out.findings if f.test.clear]
    assert found == [f"{headline} in 2014, compared with the others"]


def test_whoever_names_a_group_gets_the_answer_for_that_group():
    df = _surveys(0).rename(columns={"survey": "survey_year"})
    out = sweep(df, replicas=99, designs=["waves"], groups=["sector = private"])
    assert set(out.tests["group"]) == {"sector = private"}
    assert [f.headline for f in out.findings] == [
        "No rise in absent for private in 2014, unlike for the others"]


@pytest.mark.parametrize("changes, headline", [
    ((0.0, 3.0, 3.0), "No rise in absent for public in 2014, unlike for the others"),
    ((3.0, 9.0, 9.0), "A smaller rise in absent for public in 2014 than for the others"),
    ((-2.0, -6.0, -6.0), "A smaller drop in absent for public in 2014 than for the others"),
    ((0.0, -3.0, -3.0), "No drop in absent for public in 2014, unlike for the others"),
    ((3.0, 0.5, 0.5), "A jump in absent for public in 2014, compared with the others")])
def test_a_group_that_did_not_move_has_no_jump(changes, headline):
    """The others rose, and the headline said that there was a drop."""
    df = _surveys(1, ("public", "private", "charity"), (0.4, 0.3, 0.3), changes, 1500)
    out = sweep(df.rename(columns={"survey": "survey_year"}), replicas=99, designs=["waves"],
                groups=["sector = public"])
    assert [f.headline for f in out.findings] == [headline]


@pytest.mark.parametrize("years, when", [
    (("1992-02-15", "1992-11-15"), "in Nov 1992"), (("1992-02", "1992-11"), "in Nov 1992"),
    (("1992-11-02", "1992-11-23"), "on 23 Nov 1992"),
    (("15/02/1992", "23/11/1993"), "in Nov 1993")])
@pytest.mark.parametrize("stamps", [False, True])
def test_two_dates_are_two_periods_like_two_years(years, when, stamps):
    df = _surveys(2, years=years)
    if stamps:
        df["survey"] = pd.to_datetime(df["survey"], dayfirst="/" in years[0])
    table = build_table(df)
    assert table.of_kind("time") == [] and "survey" not in table.skipped
    assert {j.design for j in plan(table)} >= {"waves"}
    out = sweep(df, replicas=99, designs=["waves"])
    assert [f.headline for f in out.findings] == [
        f"A jump in absent for public {when}, compared with the others"]


def test_two_dates_next_to_a_calendar_stay_dates():
    """The day of a visit is the time here, and the version of the form has two dates."""
    g = np.random.default_rng(0)
    df = _surveys(3, years=("2020-02-15", "2020-11-15"))
    df["visit"] = pd.Timestamp("2020-01-01") + pd.to_timedelta(g.integers(0, 600, len(df)), "D")
    table = build_table(df)
    assert {v.key for v in table.of_kind("time")} == {"survey", "visit"}
