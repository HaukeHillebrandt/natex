"""Which rows share one draw of an instrument, and how categories become instruments."""

import numpy as np
import pandas as pd
import pytest

from natex.iv.assignment import encode, find_assignment, leave_one_out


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
    blocks = find_assignment(df, "oil_price", times=["month"])
    assert blocks.n_groups == 15 and "drifts over month" in blocks.how
    first = df.month[blocks.codes == 0]
    assert first.max() == np.sort(df.month)[len(first) - 1]  # consecutive months
    assert find_assignment(df, "surprise", times=["month"]).by_row
    # Years of schooling carry a calendar word, but they are no dates.
    df["educ_years"] = 12 + df.oil_price + rng.normal(size=n)
    assert find_assignment(df, "oil_price", times=["educ_years"]).by_row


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
