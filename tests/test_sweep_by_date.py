"""A value that a column passes only once is a date in other words."""

import numpy as np
import pandas as pd
import pytest

from natex.sweep.by_date import turning_day
from natex.sweep.runner import sweep


def polls(seed: int, every_day: bool = False, jump: float = 1.2) -> pd.DataFrame:
    """Polls on days without a pattern. Approval jumps on a day in 2015, and prices only rise."""
    g = np.random.default_rng(seed)
    day = np.arange(240) * 15 if every_day else np.sort(g.choice(3650, 240, replace=False))
    return pd.DataFrame({
        "date": pd.Timestamp("2010-01-01") + pd.to_timedelta(day, "D"),
        "price_index": np.round(100 + 60 * day / 3650 + 0.2 * g.normal(size=240).cumsum(), 1),
        "approval": np.round(5 + jump * (day >= 2000) + g.normal(0, 0.6, 240), 2)})


def told(d: pd.DataFrame, **asked) -> list:
    return sweep(d, rng=np.random.default_rng(1), replicas=99, **asked).found


def why(f) -> str:
    return next(c.detail for c in f.checks if c.name == "other variables")


@pytest.mark.parametrize("seed", [0, 2])
def test_a_price_index_that_passes_a_value_once_is_a_date_in_other_words(seed):
    found = told(polls(seed), designs=["rd", "its"], targets=["approval"])
    along = {f.test.running: f for f in found if f.test.kind == "jump"}
    assert along["date"].grade != "weak"
    assert along["price_index"].grade == "weak"
    assert "passes 13" in why(along["price_index"])
    assert "only once, in " in why(along["price_index"])
    assert "a date in other words" in why(along["price_index"])


def test_in_a_single_series_whoever_names_the_value_is_told_the_date():
    d = polls(3, every_day=True, jump=4)
    at = float(d.price_index[d.date >= "2015-06-24"].min())
    found = told(d, targets=["approval"], at=[("price_index", at, "a limit")], search=False)
    assert [f.grade for f in found] == ["weak"]
    assert "a date in other words" in why(found[0])


def test_a_value_that_noise_passes_several_times_is_still_mostly_a_date():
    """One row in eight lies on the other side: what is left of the jump on the same side of the
    date says whether it is the date or the value."""
    g = np.random.default_rng(5)
    day = np.sort(g.integers(0, 3650, 900))
    index = np.round(100 + 60 * day / 3650 + g.normal(0, 4, 900), 1)
    for cause, grade in ((day >= 1800, "weak"), (index >= 130, "moderate")):
        d = pd.DataFrame({"date": pd.Timestamp("2010-01-01") + pd.to_timedelta(day, "D"),
                          "price_index": index,
                          "y": np.round(1.5 * cause + g.normal(0, 1, 900), 2)})
        found = told(d, targets=["y"], at=[("price_index", 130.0, "a limit")], search=False)
        assert (found[0].grade == "weak") == (grade == "weak"), grade


def test_a_limit_stays_where_the_date_says_nothing():
    g = np.random.default_rng(0)
    score, day = np.round(g.uniform(20, 100, 1200), 1), g.integers(0, 3650, 1200)
    d = pd.DataFrame({"date": pd.Timestamp("2010-01-01") + pd.to_timedelta(day, "D"),
                      "score": score, "result": 2 * (score >= 60) + g.normal(0, 1, 1200)})
    found = told(d, targets=["result"], designs=["rd"])
    assert [(f.test.running, f.grade != "weak") for f in found] == [("score", True)]


def test_a_date_of_birth_says_how_old_somebody_is():
    """Everybody was asked in one month, so 65 is passed once along the dates of birth."""
    g = np.random.default_rng(0)
    age = g.uniform(50, 80, 1200)
    asked = pd.Timestamp("2015-06-01") + pd.to_timedelta(g.integers(0, 30, 1200), "D")
    d = pd.DataFrame({"birth_date": asked - pd.to_timedelta(np.round(age * 365.25), "D"),
                      "age": np.round(age, 1), "visits": (age >= 65) + g.normal(0, 1, 1200)})
    found = told(d, targets=["visits"], at=[("age", 65, "insurance for all")], search=False)
    assert found and "in other words" not in why(found[0])


def test_the_day_that_parts_rows_best():
    when = np.arange(100.0)
    assert turning_day(when, when >= 40) == (40.0, True)
    assert turning_day(when, when < 40) == (40.0, True)  # what falls passes a value, too
    assert turning_day(when[::-1].copy(), when < 40) == (60.0, True)
    assert turning_day(when, (when >= 40) ^ np.isin(when, [7, 70])) == (40.0, True)
    assert not turning_day(when, when % 2 == 0)[1]
    assert not turning_day(np.ones(5), np.arange(5) > 2)[1]  # one day for all rows
    assert not turning_day(when, when == 100)[1]  # nothing lies above the value
    assert not turning_day(when, np.isin(when, [20, 50, 80]))[1]
    # 12 rows of 400 lie on the other side, and they can tell the date from the value
    many = np.arange(400.0)
    assert turning_day(many, (many >= 200) ^ (many % 33 == 0)) == (200.0, False)
