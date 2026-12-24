import json

import numpy as np
import pandas as pd
import pytest

from natex.intake.profiler import profile


def test_profile_panel_dataset():
    rng = np.random.default_rng(0)
    units, years = 40, 10
    df = pd.DataFrame(
        {
            "state": np.repeat([f"s{i}" for i in range(units)], years),
            "year": np.tile(np.arange(1990, 1990 + years), units),
            "smoking": rng.normal(50, 5, units * years),
            "treated": np.zeros(units * years, dtype=int),
        }
    )
    prof = profile(df)
    assert prof.n_rows == 400
    assert ("state", "year") in prof.panel_candidates
    assert "smoking" in prof.forcing_candidates
    assert "treated" in prof.treatment_candidates
    parsed = json.loads(prof.to_json())
    assert parsed["n_rows"] == 400


def test_issue_6_structural_missingness_evidence():
    """Issue #6: the profile carries enough evidence for a data-blind backend
    to distinguish structurally prefix-missing columns (sensor activated at
    some boundary row) from randomly holey ones, plus the boundary value of
    every monotone column so the boundary is expressible as a row filter."""
    n, b = 10, 6
    df = pd.DataFrame(
        {
            "days": np.arange(n, dtype=float),  # monotone, fully observed
            "m": [np.nan] * b + [1.0, np.nan, 3.0, 4.0],  # prefix-missing metric
        }
    )
    prof = profile(df)
    by = {c.name: c for c in prof.columns}
    assert by["days"].is_monotone
    assert by["days"].first_valid_index == 0
    # no missing cells => prefix fraction undefined: None, never 0.0-coerced
    assert by["days"].prefix_missing_frac is None
    assert by["m"].first_valid_index == b
    assert by["m"].prefix_missing_frac == pytest.approx(b / (b + 1))
    assert not by["m"].is_monotone  # has missing cells
    # the monotone column's value at the candidate boundary row
    assert prof.boundary_values[b]["days"] == float(b)
    # JSON round trip (str keys) stays parseable
    parsed = json.loads(prof.to_json())
    assert parsed["boundary_values"][str(b)]["days"] == float(b)


def test_issue_6_all_missing_and_nonmonotone_columns():
    df = pd.DataFrame(
        {
            "gone": [np.nan, np.nan, np.nan],
            "wiggle": [2.0, 1.0, 3.0],
        }
    )
    prof = profile(df)
    by = {c.name: c for c in prof.columns}
    assert by["gone"].first_valid_index is None
    assert by["gone"].prefix_missing_frac is None
    assert not by["wiggle"].is_monotone
    assert prof.boundary_values == {}


def test_time_like_detection():
    df = pd.DataFrame({"year": [2001, 2002], "score": [1.5, 2.5], "when": ["2020-01-01", "2020-02-01"]})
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


def test_time_words_inside_other_words_do_not_make_a_column_calendar_time():
    """Only whole words count: 'candidate' contains 'date', 'sentiment' contains
    'time', and a duration ("Training time (hours)") is not a calendar column."""
    values = np.random.default_rng(0).normal(size=50)
    not_time = (
        "candidate_vote_margin", "sentiment", "sentiment_score", "height_centimeters",
        "mandate_index", "consolidated_debt", "updates_per_user", "validated",
        "headquarters", "runtime_s", "monthly_active_users", "monthly_income",
        "quarterly_revenue", "lifetime_value", "overtime_hours", "time_to_work",
        "predicted_time_no_ai", "Training time (hours)", "Time per case (seconds)",
        "Time Horizon (80%)", "t_stat", "week4_weight", "time_spent", "response_time",
        "time_from_home", "time_to_event", "reaction_time_before_treatment",
        "candidates", "mandated", "update", "outdated", "liquidated", "postdated_checks",
        "yearly_sales", "yearling_weight", "quarterback_rating", "headquartered", "timely",
        "parttime", "fulltime", "monthlies", "demodate", "GPA_year1", "weekday", "firsttime_buyer",
    )
    time = (
        "t", "T", "time", "Time", "days", "wave", "year", "YEAR", "quarter_idx", "month",
        "timestamp", "week", "period", "days_since_o1", "Days since launch",
        "release_date", "releaseDate", "Publication date", "caldate", "time_index", "time_idx",
        "event_time", "rel_time", "time_elapsed", "elapsed_time", "time_trend",
        # time before and after the treatment of a unit
        "time_to_treat", "time_to_treatment", "timeToTreat", "time2treat", "rel_time_to_treat",
        "time_since_treatment", "Time since launch", "time_until_policy", "timetotreat",
        "eventtime", "reltime",
        # calendar words written as one word
        "yearmon", "yearqtr", "yearquarter", "yearweek", "yearmonth", "monthyear", "monthnum",
        "startdate", "enddate", "eventdate", "datenum", "fiscalyear", "decimalyear",
        "calendaryear", "dayofyear", "weekofyear", "timeperiod", "timeindex", "timestep",
        "survey_yearmon",
        "datadate", "birthdate", "pubdate", "releasedate", "tradedate", "mdate", "qdate",
        "monthindex", "monthidx", "quarterindex", "yearmo", "monthcount", "startyear", "endyear",
        "birthyear", "yearfrac", "numdate", "datecode", "yearmonthnum", "starttime", "unixtime",
    )
    df = pd.DataFrame({name: values for name in (*not_time, *time)})
    flagged = {c.name for c in profile(df).columns if c.is_time_like}
    assert flagged == set(time)


def test_year_values_are_calendar_time_whatever_the_name():
    df = pd.DataFrame({"cohort": np.arange(1990, 2010), "votes": np.arange(20) * 1000})
    flagged = {c.name for c in profile(df).columns if c.is_time_like}
    assert flagged == {"cohort"}


def test_declared_time_column_is_calendar_time_whatever_the_name():
    """Names the whole-word rule cannot settle are declared: the column then
    counts as time everywhere the profile is read, panel detection included."""
    df = pd.DataFrame({
        "firm": np.repeat([f"f{i}" for i in range(5)], 8), "tick": np.tile(np.arange(8), 5),
    })
    before = profile(df)
    assert not any(c.is_time_like for c in before.columns)
    assert before.panel_candidates == []
    after = profile(df, time_column="tick")
    assert [c.name for c in after.columns if c.is_time_like] == ["tick"]
    assert after.panel_candidates == [("firm", "tick")]


def test_only_a_column_that_counts_the_rows_is_a_row_number():
    n = np.arange(1, 41)
    gap = pd.array(n, dtype="Int64")
    gap[7] = pd.NA
    df = pd.DataFrame({
        "id": n, "float_id": n + 0.0, "small_id": n.astype("uint8"),  # row numbers
        "gap": gap, "shuffled": np.random.default_rng(0).permutation(n), "twos": 2 * n,
        "down": n[::-1], "day": n, "name": n.astype(str), "arm": (n > 20).astype(int),
        "from_cutoff": n - 20,
    })
    prof = profile(df)
    assert {c.name for c in prof.columns if c.is_row_number} == {"id", "float_id", "small_id"}
    assert prof.forcing_candidates == ["gap", "shuffled", "twos", "down", "day", "from_cutoff"]
