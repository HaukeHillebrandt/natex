"""Which rows share one draw of an instrument, and how categories become instruments."""

import numpy as np
import pandas as pd
import pytest

from natex.iv.assignment import common_level, encode, find_assignment, leave_one_out


def _people(rng, n=1200):
    return pd.DataFrame({
        "age": rng.integers(20, 60, n),
        "household_size": rng.integers(1, 7, n),
        "income": rng.normal(50, 10, n),
    })


def test_a_lottery_drawn_per_person_has_as_many_draws_as_persons():
    # The arm's label, the hours spent in the program and the counselor all follow from
    # winning. None of them is a group that drew the instrument.
    rng = np.random.default_rng(0)
    df = _people(rng)
    df["won"] = rng.integers(0, 2, len(df))
    df["arm"] = np.where(df.won == 1, "offered", "control")
    df["track"] = np.where(df.won == 1, rng.choice(["maths", "trades"], len(df)), "control")
    df["hours"] = df.won * rng.integers(1, 40, len(df))
    df["counselor"] = np.where(df.won == 1, [f"c{k}" for k in rng.integers(0, 15, len(df))], "none")
    found = find_assignment(df, "won")
    assert found.by_row and found.n_groups == len(df) and found.column is None
    assert found.labels == {"arm", "track", "counselor"}  # hours is a number and gets tested


def test_a_state_policy_has_as_many_draws_as_states():
    rng = np.random.default_rng(1)
    df = _people(rng)
    county = rng.integers(0, 150, len(df))
    df["county"], df["state"] = county, [f"s{c % 50}" for c in county]
    df["policy"] = (county % 50 < 20).astype(int)
    found = find_assignment(df, "policy")
    assert (found.column, found.n_groups) == ("state", 50)  # the coarser of county and state
    assert found.labels == {"state"}  # the county is a number and gets tested
    assert "same state" in found.how


def test_a_state_names_the_draws_although_some_rows_lack_it():
    """A third of the rows do not say in which state they are. Before: every row was a draw."""
    rng = np.random.default_rng(1)
    df = _people(rng)
    told, state = rng.random(len(df)) > 0.33, rng.integers(0, 40, len(df))
    df["state"], df["policy"] = pd.Series([f"s{k}" for k in state]).where(told), state < 16
    df["policy"] = df.policy.astype(int)
    found = find_assignment(df, "policy")
    assert (found.column, found.n_groups) == ("state", 40)
    assert np.array_equal(found.codes >= 0, told)  # the others belong to no draw
    # The same for a year; a law from a year on is about one draw.
    year = rng.integers(1980, 2010, len(df))
    df["year"], df["law"] = np.where(told, year, np.nan), (year >= 1995).astype(int)
    found = find_assignment(df, "law", times=["year"])
    assert found.by_date and found.n_groups <= 3 and np.array_equal(found.codes >= 0, told)
    # But a counselor whom only the winners have names no draws.
    won = rng.random(len(df)) < 0.6
    df["counselor"] = pd.Series([f"c{k}" for k in rng.integers(0, 15, len(df))]).where(won)
    df["won"] = won.astype(int)
    assert find_assignment(df, "won").by_row


def test_of_two_names_for_the_same_groups_the_one_without_gaps_counts():
    """A third of the rows was left out although the number of the state stood next to its name."""
    rng = np.random.default_rng(2)
    state = rng.integers(0, 40, 2400)
    name = pd.Series([f"s{k}" for k in state]).where(rng.random(2400) > 0.33)
    df = pd.DataFrame({"state": name, "fips": state, "policy": (state < 16).astype(int),
                       "rain": rng.normal(size=40)[state]})
    assert find_assignment(df, "policy").column == "fips"
    rain = find_assignment(df.drop(columns="fips"), "rain")  # 40 figures stand for 40 states
    assert rain.n_groups == 40 and (rain.codes >= 0).all()


def test_one_state_with_a_policy_is_still_a_state_policy():
    rng = np.random.default_rng(2)
    df = _people(rng)
    df["state"] = [f"s{k}" for k in rng.integers(0, 40, len(df))]
    df["policy"] = (df.state == "s7").astype(int)
    assert find_assignment(df, "policy").column == "state"


def test_a_policy_of_one_region_out_of_four_is_not_a_lottery():
    # Region decides the policy. Reading "region" as a mere label of the policy would turn four
    # regions into 1,200 independent draws.
    rng = np.random.default_rng(12)
    df = _people(rng)
    df["region"] = rng.choice(["north", "south", "east", "west"], len(df))
    df["policy"] = (df.region == "north").astype(int)
    found = find_assignment(df, "policy")
    assert (found.column, found.n_groups) == ("region", 4)
    # unless the user knows that the column came after the draw
    assert find_assignment(df, "policy", after=["region"]).by_row


def test_what_came_after_the_draw_names_its_groups_only_as_a_figure_of_the_group():
    # Nothing names the state, but 40 crime rates in 1,200 rows are the rates of 40 states.
    # Before: 1,200 draws once the crime rate was declared as the outcome.
    rng = np.random.default_rng(15)
    df = _people(rng)
    state = rng.integers(0, 40, len(df))
    df["policy"], df["crime"] = (state < 15).astype(int), rng.normal(50, 4, 40)[state]
    for after in ([], ["crime"]):
        assert find_assignment(df, "policy", after=after).n_groups == 40
    # Rounded, some states share a rate with one that has the other policy. Before: 1,200 draws.
    df["crime"] = df.crime.round(1)
    assert df.groupby("crime").policy.nunique().max() == 2
    found = find_assignment(df, "policy", after=["crime"])
    assert 35 <= found.n_groups <= 40 and "nearly all rows with the same crime" in found.how
    # Hours are counted for one person at a time, however well the policy separates them.
    df["hours"] = np.where(df.policy, rng.integers(4, 40, len(df)), rng.integers(0, 6, len(df)))
    assert find_assignment(df.drop(columns="crime"), "policy", after=["hours"]).by_row
    # One dose for each arm says nothing about groups. Before: three draws.
    df["arm"] = rng.choice(["none", "half", "full"], len(df))
    df["dose"] = df.arm.map({"none": 0.0, "half": 5.0, "full": 10.0})
    assert find_assignment(df.drop(columns=["policy", "crime"]), "arm", after=["dose"]).by_row


@pytest.mark.parametrize("named", [True, False])
def test_seven_states_with_seven_values_are_seven_draws(named):
    # 1,000 rows, but the instrument was drawn seven times.
    rng = np.random.default_rng(14)
    state = rng.integers(0, 7, 1000)
    df = pd.DataFrame({"z": rng.normal(size=7)[state], "age": rng.integers(20, 60, 1000)})
    if named:
        df["state"] = [f"s{k}" for k in state]
    assert find_assignment(df, "z").n_groups == 7
    # three doses given person by person
    df = pd.DataFrame({"dose": rng.choice([0.0, 0.5, 1.0], 1000), "age": df.age})
    assert find_assignment(df, "dose").by_row


def test_the_order_of_the_columns_does_not_matter():
    rng = np.random.default_rng(13)
    df = _people(rng)
    state = rng.integers(0, 40, len(df))
    df["state"], df["gdp"] = [f"s{k}" for k in state], rng.normal(size=40)[state]
    df["policy"] = rng.integers(0, 2, 40)[state]
    for order in (list(df), list(df)[::-1]):
        assert find_assignment(df[order], "policy").column == "state"


@pytest.mark.parametrize("named", [True, False])
def test_repeated_exact_values_reveal_the_group_even_without_its_name(named):
    rng = np.random.default_rng(3)
    df = _people(rng, 1000)
    county = rng.integers(0, 25, 1000)
    df["rainfall"] = rng.normal(100, 20, 25)[county]
    if named:
        df["county"] = [f"c{k}" for k in county]
    found = find_assignment(df, "rainfall")
    assert found.n_groups == 25
    assert found.column == ("county" if named else None)
    assert ("county" if named else "25 different values") in found.how


def test_a_policy_by_state_and_year_is_grouped_by_state():
    rng = np.random.default_rng(4)
    df = _people(rng, 3000)
    state, year = rng.integers(0, 30, 3000), rng.integers(2000, 2010, 3000)
    adopted = rng.integers(2001, 2012, 30)
    df["state"], df["year"] = [f"s{k}" for k in state], year
    df["policy"] = (year >= adopted[state]).astype(int)
    found = find_assignment(df, "policy", times=["year"])
    assert (found.column, found.n_groups) == ("state", 30)
    assert "state and year" in found.how


def test_years_since_winning_are_drawn_by_person():
    # Milwaukee's school vouchers: "years since selected" is fixed by who was selected and when
    # he applied. That made two draws, the winners and the losers, out of 990 children.
    rng = np.random.default_rng(12)
    df = _people(rng, 990)
    df["selected"], df["applied_year"] = rng.integers(0, 2, 990), rng.integers(1990, 1994, 990)
    df["selected_years"] = df.selected * (1994 - df.applied_year)
    assert find_assignment(df, "selected_years", times=["applied_year"]).by_row


def test_rows_of_one_panel_unit_belong_together():
    rng = np.random.default_rng(5)
    df = pd.DataFrame({"firm": np.repeat([f"f{k}" for k in range(40)], 12),
                       "year": np.tile(np.arange(2000, 2012), 40)})
    df["price_shock"] = rng.normal(size=len(df))
    assert find_assignment(df, "price_shock").by_row
    found = find_assignment(df, "price_shock", unit="firm", times=["year"])
    assert (found.column, found.n_groups) == ("firm", 40)


def test_a_drifting_series_is_not_many_independent_dates():
    rng = np.random.default_rng(6)
    n = 300
    drift = np.zeros(n)
    for i in range(1, n):
        drift[i] = 0.9 * drift[i - 1] + rng.normal()
    df = pd.DataFrame({"month": np.arange(n) / 12 + 1990, "oil_price": drift,
                       "surprise": rng.normal(size=n)}).sample(frac=1, random_state=1)
    # Each month repeats 0.9 of the month before: 300 (1 - .9) / (1 + .9) = 16 independent
    # values, give or take. A fixed number of 15 stretches ignored how strong the drift is.
    blocks = find_assignment(df, "oil_price", times=["month"])
    assert 10 <= blocks.n_groups <= 20 and blocks.column == "month"
    assert f"its 300 values count as about {blocks.n_groups}" in blocks.how
    first = df.month[blocks.codes == 0]
    assert first.max() == np.sort(df.month)[len(first) - 1]  # consecutive months
    assert find_assignment(df, "surprise", times=["month"]).by_row
    # Years of schooling carry a calendar word, but they are no dates.
    df["educ_years"] = 12 + df.oil_price + rng.normal(size=n)
    assert find_assignment(df, "oil_price", times=["educ_years"]).by_row


def test_a_value_shared_by_everybody_on_a_date_is_drawn_by_date():
    rng = np.random.default_rng(8)
    year = np.repeat(np.arange(1980, 2010), 50)
    df = pd.DataFrame({"country": np.tile([f"c{k}" for k in range(50)], 30), "year": year,
                       "world_price": rng.normal(size=30)[year - 1980],
                       "law": (year >= 1995).astype(int),
                       "party": np.where(year < 1992, "left", "right")})
    price = find_assignment(df, "world_price", unit="country", times=["year"])
    assert (price.column, price.n_groups, price.by_date) == ("year", 30, True)
    # A law that starts once is one event, or two stretches; so is a party in office, as text.
    for name in ("law", "party"):
        found = find_assignment(df, name, unit="country", times=["year"])
        assert found.n_groups <= 2 and "changes so slowly over year" in found.how, name
    # Without knowing what a year is, nobody can see this.
    assert find_assignment(df, "world_price", unit="country").n_groups == 30


def test_a_lottery_is_not_drawn_by_birthday():
    """Two people share a birthday in 156 of 2,000 cases, and half of these pairs drew the same.
    Counted among all 1,844 birthdays the other half looked like slips of the pen, so the offer
    was called "the same for all rows with the same birthday"."""
    rng = np.random.default_rng(5)
    day = 1960 + rng.integers(0, 12_000, 2000) / 365.25
    df = pd.DataFrame({"birthday": day, "won": rng.integers(0, 2, 2000)})
    df["old_enough"] = (day < 1980).astype(int)
    assert find_assignment(df, "won", times=["birthday"]).by_row
    assert find_assignment(df, "old_enough", times=["birthday"]).n_groups < 5
    df.loc[rng.choice(2000, 10), "old_enough"] = 0  # a few errors
    assert find_assignment(df, "old_enough", times=["birthday"]).n_groups < 50


def test_a_column_that_hardly_repeats_does_not_name_the_draws():
    # A change in unemployment had 563 values in 714 rows, and equal values never differed in a
    # rare rule. The rule was not drawn by the change in unemployment for all that.
    rng = np.random.default_rng(11)
    df = pd.DataFrame({"change": rng.normal(0, 2.5, 700).round(2)})
    assert 0.6 < df.change.nunique() / 700 < 0.8
    single = np.flatnonzero(~df.change.duplicated(keep=False))
    df["rule"] = 0
    df.loc[rng.choice(single, 25, replace=False), "rule"] = 1
    assert find_assignment(df, "rule").by_row


def test_numbers_of_the_places_that_drew_do_not_restate_the_draw():
    # 40 counties with 40 distances and 40 incomes: the income is another fact about the county,
    # so it can and must be compared with the distance. The county's name need not be.
    rng = np.random.default_rng(9)
    county = np.repeat(np.arange(40), 30)
    df = pd.DataFrame({"county": [f"c{k}" for k in county], "distance": rng.normal(size=40)[county],
                       "income": rng.normal(size=40)[county], "age": rng.integers(20, 60, 1200)})
    found = find_assignment(df, "distance")
    assert found.n_groups == 40 and found.labels == {"county"}
    # The number of a trial arm says nothing that the arm does not say.
    df["arm"] = rng.choice(["control", "letter", "call"], 1200)
    df["arm_id"] = df.arm.map({"control": 1, "letter": 2, "call": 3})
    found = find_assignment(df, "arm")
    assert found.labels == {"arm_id"} and found.by_row  # before: three draws
    # One arm for each of three schools is another matter, and the names tell the two apart.
    df["school"] = df.arm.map({"control": "Hill", "letter": "Lake", "call": "Park"})
    assert find_assignment(df, "arm").n_groups == 3


def test_common_level_keeps_every_draw_whole():
    rng = np.random.default_rng(10)
    n = 2000
    county, year = rng.integers(0, 40, n), rng.integers(1980, 2010, n)
    df = pd.DataFrame({"county": [f"c{k}" for k in county], "year": year,
                       "rain": rng.normal(size=40)[county],
                       "price": rng.normal(size=30)[year - 1980],
                       "lottery": rng.integers(0, 2, n), "x": rng.normal(size=n)})
    df.loc[rng.random(n) < 0.05, "rain"] = np.nan  # a gap is no second county
    levels = {name: find_assignment(df, name, times=["year"])
              for name in ("rain", "lottery", "price")}
    level, dropped = common_level({name: levels[name] for name in ("lottery", "rain")})
    assert level.column == "county" and not dropped
    level, dropped = common_level(levels)
    assert level.column == "county" and list(dropped) == ["price"]
    assert "cut across each other" in dropped["price"]


def test_leave_one_out_never_uses_the_rows_own_treatment():
    codes = np.array([0, 0, 0, 1, 1, 2, -1])
    t = np.array([1.0, 0.0, 1.0, 1.0, np.nan, 1.0, 1.0])
    got = leave_one_out(codes, t)
    assert got[:3] == pytest.approx([0.5, 1.0, 0.5])
    assert np.isnan(got[3:]).all()  # nobody else with a known treatment


def test_categories_become_one_column_per_level_or_one_leniency():
    rng = np.random.default_rng(7)
    arm = pd.Series(rng.choice(["control", "letter", "call"], 300, p=[0.5, 0.3, 0.2]), name="arm")
    t = rng.integers(0, 2, 300).astype(float)
    assert list(encode(arm, t)) == ["arm = letter", "arm = call"]
    judge = pd.Series([f"J{k}" for k in rng.integers(0, 20, 300)], name="judge")
    assert list(encode(judge, t)) == ["judge (other rows)"]
    code = pd.Series(rng.integers(0, 20, 300), name="judge")
    assert encode(code, t)["judge"] == pytest.approx(code)
    assert list(encode(code, t, as_groups=True)) == ["judge (other rows)"]
