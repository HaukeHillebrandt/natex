import json

import numpy as np
import pandas as pd
import pytest

from natex.intake.profiler import IntakeProfile, profile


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


def test_the_role_of_a_column_does_not_depend_on_words_inside_its_name():
    rng = np.random.default_rng(3)
    x = rng.uniform(0, 100, 300)
    for name in ("vote_margin", "candidate_margin", "lifetime_points", "Training time (hours)",
                 "yearly_income", "sentiment_score"):
        by = {c.name: c for c in profile(pd.DataFrame({name: x, "won": (x > 50).astype(int)})).columns}
        assert not by[name].is_time_like, name
    prof = profile(pd.DataFrame({"y": x, "T": (x > 50).astype(int)}))
    assert not any(c.is_time_like for c in prof.columns) and prof.treatment_candidates == ["T"]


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


def test_a_number_with_few_values_can_carry_a_cutoff():
    """Eligibility at 65 shows along ages 58 to 72, which are only 15 different numbers."""
    age = np.tile(np.arange(58, 73), 20)
    df = pd.DataFrame({"age": age, "insured": (age >= 65).astype(int), "stars": age % 4,
                       "note": [f"text {i}" for i in range(300)], "empty": np.nan, "same": "x",
                       "topic": [f"t{i % 60}" for i in range(300)]})
    p = profile(df)
    assert p.forcing_candidates == ["age"] and p.treatment_candidates == ["insured"]
    assert set(p.not_scanned) == {"stars", "note", "empty", "same", "topic"}
    assert p.not_scanned["stars"].startswith("only 4 different numbers")
    assert p.not_scanned["note"] == "names or free text"
    assert p.not_scanned["topic"] == "no value has 20 rows and leaves as many others"
    assert IntakeProfile.from_dict(json.loads(p.to_json())) == p
