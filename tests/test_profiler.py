import json

import numpy as np
import pandas as pd
import pytest

from natex import study
from natex.intake.profiler import IntakeProfile, profile, running_variables


def test_profile_panel_dataset():
    rng = np.random.default_rng(0)
    units, years = 40, 10
    df = pd.DataFrame(
        {
            "state": np.repeat([f"s{i}" for i in range(units)], years),
            "year": np.tile(np.arange(1990, 1990 + years), units),
            "smoking": rng.normal(50, 5, units * years),
            "treated": [int(i % 4 == 0 and j >= 6) for i in range(units) for j in range(years)],
            "always": np.zeros(units * years, dtype=int),
        }
    )
    prof = profile(df)
    assert prof.n_rows == 400
    assert ("state", "year") in prof.panel_candidates
    assert "smoking" in prof.forcing_candidates
    assert prof.treatment_candidates == ["treated"]  # a column with one value treats nobody
    assert prof.not_scanned == {"always": "the same value in every row"}
    parsed = json.loads(prof.to_json())
    assert parsed["n_rows"] == 400


def test_a_table_sorted_by_its_outcome_keeps_it():
    """Whole numbers that never fall were taken for a counter, so a table sorted by earnings
    had no earnings. A counter goes up in even steps, one row or one block of rows each."""
    rng = np.random.default_rng(0)
    n = 300
    score = rng.uniform(0, 100, n)
    df = pd.DataFrame({
        "score": score, "passed": (score > 50).astype(int), "visits": rng.poisson(6, n),
        "earnings": rng.normal(30_000, 5_000, n).round().astype(int)})
    for name in ("earnings", "visits"):
        d = df.sort_values(name, ignore_index=True)
        d = d.assign(run=np.arange(n))
        kept = d[~d.index.isin(rng.choice(n, 60, replace=False))]  # a counter with gaps
        for table in (d, kept.astype({"run": float}), d.assign(run=np.arange(n) // 6)):
            report = study(table, rng=np.random.default_rng(0))
            assert set(report.outcome_candidates(table)) == {
                "score",
                "passed",
                "visits",
                "earnings",
            }
            assert "numbers the rows" in report.profile.not_scanned["run"]


def test_time_like_detection():
    df = pd.DataFrame({"year": [2001, 2002], "score": [1.5, 2.5],
                       "when": ["2020-01-01", "2020-02-01"]})
    prof = profile(df)
    by_name = {c.name: c for c in prof.columns}
    assert by_name["year"].is_time_like
    assert by_name["when"].is_time_like
    assert not by_name["score"].is_time_like


def test_time_like_detection_by_name_covers_elapsed_time_running_variables():
    """A running variable of days/weeks/periods/waves since an event is
    calendar time and must get the calendar-time inference (placebo
    calibration), while a substring like 'holiday' or 'payday' must not."""
    df = pd.DataFrame({
        "days": np.arange(10.0), "days_since_o1": np.arange(10.0),
        "week": np.arange(10.0), "period": np.arange(10.0), "wave": np.arange(10.0),
        "t": np.arange(10.0), "holiday": np.arange(10) % 2, "payday": np.arange(10.0),
        "score": np.linspace(0.0, 1.0, 10),
    })
    by_name = {c.name: c for c in profile(df).columns}
    for name in ("days", "days_since_o1", "week", "period", "wave", "t"):
        assert by_name[name].is_time_like, name
    for name in ("holiday", "payday", "score"):
        assert not by_name[name].is_time_like, name


def test_the_role_of_a_column_does_not_depend_on_words_inside_its_name():
    """Whole numbers that count on, 0 to 39, are a clock only under the name of one."""
    rng = np.random.default_rng(3)
    for x in (rng.uniform(0, 100, 300), rng.integers(0, 40, 300)):
        won = (x > 30).astype(int)
        for name in ("vote_margin", "candidate_margin", "lifetime_points", "Training time (hours)",
                     "yearly_income", "sentiment_score"):
            p = profile(pd.DataFrame({name: x, "won": won}))
            assert not any(c.is_time_like for c in p.columns), name
            assert (p.forcing_candidates, p.treatment_candidates) == ([name], ["won"])
        p = profile(pd.DataFrame({"y": x, "T": won}))
        assert not any(c.is_time_like for c in p.columns) and p.treatment_candidates == ["T"]


def test_two_waves_are_time_and_not_an_answer():
    df = pd.DataFrame({"person": np.repeat(np.arange(100), 2), "wave": np.tile([1, 2], 100),
                       "arm": np.repeat([1, 2], 100)})
    by = {c.name: c for c in profile(df).columns}
    assert by["wave"].is_time_like and not by["wave"].is_binary
    assert by["arm"].is_binary and not by["arm"].is_time_like


def test_text_that_is_no_date_is_no_clock():
    df = pd.DataFrame({"when": ["2020-01-01", "2020-02-01"] * 10 + ["later"] * 30,
                       "odds": ["1/2", "3/1", "1-5", "3:2", "2/7"] * 10,
                       "income": [f"{1000 + 7 * i:,}" for i in range(50)]})
    by = {c.name: c for c in profile(df).columns}
    assert not any(c.is_time_like for c in by.values())
    assert by["income"].is_numeric


def test_a_number_that_only_rises_with_the_date_is_time_again():
    """Weekends dropped "at trend = 0.6" in a table of shops and days: the trend was the number
    of the row, and the next row was a Monday. Age and year of birth also go together, but in a
    table of people the year of birth is not the time at which they are seen."""
    day, shop = np.divmod(np.arange(600), 30)
    df = pd.DataFrame({
        "date": pd.Timestamp("2022-04-01") + pd.to_timedelta(day, "D"), "shop": shop,
        "size": 50 + shop * 7 % 90, "trend": np.arange(600) / 600, "prices": 100 + day + day**2 / 9,
        "sales": np.random.default_rng(0).normal(size=600), "weekend": (day % 7 < 2).astype(int)})
    p = profile(df)
    assert p.panel_candidates == [("shop", "date")]
    assert running_variables(p) == ["size", "sales"]
    assert p.not_scanned == dict.fromkeys(
        ["trend", "prices"], "rises or falls with date, so a jump along it is a jump in time")
    born = np.random.default_rng(1).integers(1930, 2000, 600)
    people = pd.DataFrame({"birth_year": born, "age": 2020 - born, "pension": (born < 1955) * 1})
    assert running_variables(profile(people)) == ["birth_year", "age"]


@pytest.mark.parametrize("name", ["time_to_treat", "eventtime", "rel_year", "years_since_law"])
def test_the_time_to_a_policy_is_time_but_not_the_time_of_the_panel(name):
    """Each state starts in its own year. Time counted from there tells before from after, and
    the states are still compared year by year, whichever column comes first."""
    state, year = np.divmod(np.arange(400), 20)
    df = pd.DataFrame({name: year - 5 - state % 9, "state": state, "year": 1990 + year,
                       "deaths": np.random.default_rng(0).normal(size=400)})
    for columns in (list(df), list(df)[::-1]):
        p = profile(df[columns])
        assert running_variables(p) == ["deaths"] and p.panel_candidates[0] == ("state", "year")


@pytest.mark.parametrize("name", ["birth_year", "yob", "Year of birth", "yr_built", "founded"])
def test_a_rule_can_start_at_a_date_of_birth(name):
    """A year of birth is an age in other words, not the time at which people are observed.
    Cohorts in states over years of birth are a panel all the same, and there it is the time."""
    state, year = np.divmod(np.arange(400), 40)
    df = pd.DataFrame({"state": state, name: 1950 + year, "law": (year > 9 + state) * 1,
                       "wage": np.random.default_rng(0).normal(size=400)})
    people = pd.concat([df] * 5, ignore_index=True)
    p = profile(people)
    assert p.cells_to_average == [("state", name)] and running_variables(p) == [name, "wage"]
    assert running_variables(profile(people.rename(columns={name: "year"}))) == ["wage"]
    assert profile(df).cells_to_average == [] and running_variables(profile(df)) == ["wage"]


def test_a_number_with_few_values_can_carry_a_cutoff():
    """Eligibility at 65 shows along ages 58 to 72, which are only 15 different numbers."""
    age = np.tile(np.arange(58, 73), 20)
    df = pd.DataFrame({"age": age, "insured": (age >= 65).astype(int), "stars": age % 4,
                       "note": [f"text {i}" for i in range(300)], "empty": np.nan, "same": "x",
                       "topic": [f"t{i % 60}" for i in range(300)],
                       "fee": np.where(np.arange(300) < 3, 7, 5)})
    p = profile(df)
    assert p.forcing_candidates == ["age"] and p.treatment_candidates == ["insured"]
    assert set(p.not_scanned) == {"stars", "note", "empty", "same", "topic", "fee"}
    assert p.not_scanned["stars"] == ("only 4 different numbers: nothing to jump along, used as an "
                                      "outcome, and as a treatment only if you declare it")
    assert p.not_scanned["fee"] == (
        "only 2 different numbers, one of them in fewer than 5 rows, used as an outcome")
    assert p.not_scanned["note"] == "names or free text"
    assert p.not_scanned["topic"] == "no value splits the rows into two groups of at least 20"
    assert IntakeProfile.from_dict(json.loads(p.to_json())) == p


def test_what_all_rows_share_on_a_date_is_known():
    """The unemployment of the whole country in a table of its states, and a column for one
    year. They tell when something happened to everybody, and nothing about a single state."""
    rng = np.random.default_rng(0)
    state, year = np.divmod(np.arange(1000), 20)
    df = pd.DataFrame({
        "state": [f"s{i}" for i in state], "year": 2000 + year, "y2006": (year == 6) * 1,
        "law": (year >= rng.integers(4, 22, 50)[state]) * 1, "income": rng.normal(size=1000),
        "us_unemployment": rng.normal(6, 1, 20)[year].round(1)})
    assert profile(df).shared({}) == {"y2006": "year", "us_unemployment": "year"}
    assert profile(df).shared({"year": "forcing"}) == {}
    # nothing is known from one row per date, and two rows are both zero by luck
    assert profile(df[df["state"] == "s0"]).shared({}) == {}
    assert profile(df[df["state"].isin(["s0", "s1"])]).shared({}) == {"us_unemployment": "year"}


def test_a_year_that_only_the_treated_have_is_no_date_of_everybody():
    """The year of a grant made the grant "the same for all rows at the same grant_year", and
    the score that decides who gets it was not looked at."""
    rng = np.random.default_rng(0)
    grant = rng.integers(0, 2, 600)
    year = np.where(grant == 1, rng.integers(2010, 2020, 600), np.nan)
    assert profile(pd.DataFrame({"grant": grant, "grant_year": year})).shared({}) == {}
