"""Before and after in two columns are one quantity in two periods."""

import numpy as np
import pandas as pd
import pytest

from natex.data.before_after import before_and_after


def _frame(names, n=40, seed=0, **more):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"who": [f"P{i:02d}" for i in range(n)], "sex": rng.choice(["f", "m"], n)})
    for name in names:
        df[name] = rng.normal(50, 10, n).round(1)
    return df.assign(**more)


@pytest.mark.parametrize("names, quantity, time, periods", [
    (("score_2021", "score_2022"), "score", "year", [2021, 2022]),
    (("2021 score (%)", "2022 score (%)"), "score (%)", "year", [2021, 2022]),
    (("2021", "2022"), "value", "year", [2021, 2022]),
    (("score_before", "score_after"), "score", "period", ["before", "after"]),
    (("Weight (before)", "Weight (after)"), "Weight", "period", ["before", "after"]),
    (("before", "after"), "value", "period", ["before", "after"]),
    (("pre_test", "post_test"), "test", "period", ["pre", "post"]),
    (("pretest", "posttest"), "test", "period", ["pre", "post"]),
    (("PostScore", "PreScore"), "Score", "period", ["pre", "post"]),
    (("bmi.baseline", "bmi.followup"), "bmi", "period", ["baseline", "followup"]),
    (("bmi baseline", "bmi follow-up"), "bmi", "period", ["baseline", "follow-up"]),
    (("income_baseline", "income_endline"), "income", "period", ["baseline", "endline"]),
    (("score_t1", "score_t2"), "score", "time", [1, 2]),
    (("scoreT0", "scoreT1"), "score", "time", [0, 1]),
    (("T1_depression", "T2_depression"), "depression", "time", [1, 2]),
    (("pain (week 12)", "pain (week 0)"), "pain", "week", [0, 12]),
    (("bmi wave 1", "bmi wave 2"), "bmi", "wave", [1, 2]),
    (("w1.income", "w2.income"), "income", "wave", [1, 2]),
    (("Month 6 weight", "Month 0 weight"), "weight", "month", [0, 6]),
    (("sales_year1", "sales_year2"), "sales", "year", [1, 2]),
])
def test_two_columns_for_two_periods_become_two_rows(names, quantity, time, periods):
    df = _frame(names)
    (both,) = before_and_after(df)
    assert both.time == time and both.columns == {quantity: tuple(sorted(names, key=lambda c: (
        periods.index(next(p for p in periods[::-1] if str(p) in c.lower())))))}
    assert list(both.rows) == ["who", "sex", time, quantity] and len(both.rows) == 2 * len(df)
    assert both.rows[time].drop_duplicates().tolist() == periods
    first, then = both.columns[quantity]
    assert both.rows[quantity].tolist() == [*df[first], *df[then]]
    assert f"{first} and {then}" in both.note


def test_years_of_two_digits_need_a_second_quantity():
    assert before_and_after(_frame(["deaths85", "deaths90"])) == []
    (both,) = before_and_after(_frame(["deaths85", "deaths90", "speed85", "speed90"]))
    assert both.columns == {"deaths": ("deaths85", "deaths90"), "speed": ("speed85", "speed90")}
    assert both.rows["year"].unique().tolist() == [1985, 1990]


def test_what_was_so_in_one_of_three_years_is_no_kind_of_people():
    """Whoever had no work in 1974 earned nothing then, and earns more in 1975 in any case."""
    df = _frame(("pay74", "pay75", "pay78", "bonus74", "bonus75")).assign(
        idle74=[0, 1] * 20, idle75=[1, 0] * 20, idle78=0, man=[0, 0, 1, 1] * 10)
    (both,) = before_and_after(df.rename(columns={"bonus74": "tips74", "bonus75": "tips75"}).assign(
        gift74=1.0, gift75=2.0))
    assert set(both.columns) == {"tips", "gift"}
    assert "man" in both.rows and not {c for c in both.rows if c[-2:].isdigit()}


@pytest.mark.parametrize("names", [
    ("income before tax", "income after tax"), ("before_tax_income", "after_tax_income"),
    ("price_before_discount", "price_after_discount"),
    ("income_p75", "income_p90", "wage_p75", "wage_p90"),
    ("q71", "q72", "item71", "item72"), ("score", "score2"), ("math10", "math12"),
    ("prefer", "poster"), ("gdp_1960", "gdp_2020"),
    ("gdp_2018", "gdp_2019", "gdp_2020", "gdp_2021"),  # read with one row per year anyway
    ("gdp_2018", "gdp_2019", "gdp_2020"), ("T1", "T2"), ("score_t1", "score_t2", "score_t3"),
    ("visits last month 1", "visits last month 12"), ("weight1", "weight2"), ("q_t1", "age_t2"),
    ("split1", "split2"), ("week1", "week2"), ("first visit 1 cost", "first visit 2 cost"),
])
def test_two_numbers_of_one_time_are_no_periods(names):
    assert before_and_after(_frame(names)) == []


def test_answers_in_words_are_compared_too_but_dates_and_other_scales_are_not():
    rng = np.random.default_rng(1)
    df = _frame([], smokes_2019=rng.choice(["yes", "no"], 40), smokes_2021=rng.choice(
        ["yes", "no"], 40), seen_2019=["2019-03-01"] * 40, seen_2021=["2021-04-01"] * 40,
        grade_2019=rng.choice(["A", "B"], 40), grade_2021=rng.choice(["good", "bad"], 40))
    (both,) = before_and_after(df)
    assert list(both.columns) == ["smokes"]
    assert both.rows["smokes"].tolist() == [*df["smokes_2019"], *df["smokes_2021"]]


def test_what_happened_in_between_is_no_part_of_the_quantity():
    def names(*columns):
        (b,) = before_and_after(pd.DataFrame({c: [1.0 + i, 2.5, 3, 4] for i, c in enumerate(
            columns)}))
        return list(b.columns)

    assert names("weight before the diet (kg)", "weight after the diet (kg)") == ["weight (kg)"]
    assert names("sales_before_the_law", "sales_after_the_law") == ["sales"]
    assert names("before surgery pain", "after surgery pain") == ["surgery pain"]
    assert names("score before (math)", "score after (math)") == ["score (math)"]
    # with two such pairs it may be the quantity after all
    assert names("score before math", "score after math", "score before art",
                 "score after art") == ["score math", "score art"]
    assert names("score pre math", "score post math") == ["score math"]
    assert names("sales before the law", "sales after the law", "sales") == ["sales the law"]


def test_rows_without_a_name_get_a_number():
    (both,) = before_and_after(_frame(["score_2021", "score_2022"]).drop(columns="who"))
    assert both.rows["row"].tolist() == [*range(1, 41)] * 2


def test_who_got_something_between_the_periods_is_a_group():
    """Three states forbid open bottles in cars between 1985 and 1990, two had done so before."""
    law = np.zeros(40)
    law[:2] = 1
    then = law.copy()
    then[2:6] = 1
    df = _frame(["deaths_1985", "deaths_1990"]).assign(law_1985=law, law_1990=then)
    (both,) = before_and_after(df)
    new = both.rows["law new in 1990"]
    assert new.isna().sum() == 2 * 2 and (new == "yes").sum() == 2 * 4
    assert list(both.columns) == ["deaths", "law"]
