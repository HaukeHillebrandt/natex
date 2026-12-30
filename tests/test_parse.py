"""One reader for dates, numbers and yes/no answers, shared by every command."""

import json

import numpy as np
import pandas as pd
import pytest

from natex.data.parse import is_calendar_counter, read_value, typed_frame
from natex.intake.analyst import study
from natex.survey.registry import DeclaredInputs


def _messy(n=60):
    rng = np.random.default_rng(0)
    return pd.DataFrame({
        "opened": pd.date_range("2019-01-15", periods=n, freq="MS").strftime("%d %b %Y"),
        "closed": pd.date_range("2020-01-15", periods=n, freq="MS"),
        "price": [f"${1000 + 10 * i:,}" for i in range(n)],
        "member": rng.choice(["Yes", "No"], n),
        "arm": rng.choice([1, 2], n),
        "city": rng.choice(["Oslo", "Bern"], n),
        "age_range": rng.choice(["10-12", "13-15"], n),
        "score": rng.normal(size=n),
    })


def test_dates_numbers_and_answers_become_numbers_and_names_stay():
    df = _messy()
    out, read_as = typed_frame(df)
    assert read_as == {"opened": "date", "closed": "date", "price": "number", "member": "yes/no",
                       "arm": "yes/no"}
    assert out["closed"].iloc[12] - out["closed"].iloc[0] == pytest.approx(1.0, abs=0.01)
    assert out["price"].iloc[1] == 1010.0
    assert set(out["member"]) == {0.0, 1.0} == set(out["arm"])
    assert (out["arm"] == (df["arm"] == 2)).all()
    for name in ("city", "age_range", "score"):
        pd.testing.assert_series_equal(out[name], df[name])
    again, nothing = typed_frame(out)
    pd.testing.assert_frame_equal(again, out)
    assert nothing == {}


def test_missing_cells_stay_missing():
    df = pd.DataFrame({"d": ["2020-01-01", None, "2021-01-01"], "a": ["yes", None, "no"],
                       "b": pd.array([True, None, False], dtype="boolean"), "x": ["1,000", "", "3"]})
    out, _ = typed_frame(df)
    assert out["d"].isna().tolist() == out["a"].isna().tolist() == [False, True, False]
    assert out["b"].isna().tolist() == [False, True, False]
    assert out["x"].isna().tolist() == [False, True, False]


def test_values_are_read_like_columns():
    assert read_value("2022") == 2022.0 and read_value(3) == 3.0
    assert read_value("2020-07-02") == pytest.approx(2020.5)
    assert read_value("2023Q2") == pytest.approx(2023.0 + 90 / 365)
    with pytest.raises(ValueError, match="neither a number nor a date"):
        read_value("soon")


def test_declared_dates_are_accepted():
    d = DeclaredInputs(cutoffs={"opened": "2020-07-02", "score": [0.5, "1.5"]},
                       thresholds={"price": "1200"}, t0="2020-07-02")
    assert d.cutoffs["opened"] == (pytest.approx(2020.5),)
    assert d.cutoffs["score"] == (0.5, 1.5)
    assert d.thresholds["price"] == (1200.0,)
    assert d.t0 == pytest.approx(2020.5)


def test_study_reads_dates_and_a_saved_report_replays(tmp_path):
    df = _messy()
    csv = tmp_path / "messy.csv"
    df.to_csv(csv, index=False)
    rep = study(csv, rng=np.random.default_rng(0), out=tmp_path)
    kinds = {c.name: c for c in rep.profile.columns}
    assert kinds["opened"].is_numeric and kinds["opened"].is_time_like
    assert kinds["member"].is_binary and kinds["arm"].is_binary
    assert rep.read_as["opened"] == "date"
    saved = json.loads((tmp_path / "intake_report.json").read_text())
    assert saved["read_as"] == rep.read_as
    assert rep.load(tmp_path / "intake_report.json").read_as == rep.read_as


_YEARS = np.repeat(np.arange(1990, 2010), 10)
_RNG = np.random.default_rng(0)


@pytest.mark.parametrize("name,values", [
    ("year", _YEARS), ("Fiscal Year", _YEARS), ("FY", _YEARS), ("birth_year", _YEARS),
    ("year", 2005 + np.arange(200) / 12), ("decade", 1900 + 10 * np.repeat(np.arange(9), 20)),
    ("Released", np.repeat(np.arange(2012, 2024), 20)), ("cohort", np.repeat(np.arange(2001, 2009), 9)),
    ("t", np.repeat(np.arange(20), 10)), ("week", np.repeat(np.arange(1, 21), 10)),
    ("week_no", np.repeat(np.arange(1, 53), 4)), ("WeekNumber", np.repeat(np.arange(1, 53), 4)),
    ("wave", np.tile([1, 2], 50)), ("period", np.tile([0, 1], 50)),
    ("survey round", np.tile([1, 2, 3], 50)), ("month", np.tile(np.arange(1, 13), 9)),
    ("time", 0.5 * np.arange(100)), ("time", np.cumsum(_RNG.exponential(size=99))),
    ("event_time", np.tile(np.arange(-5, 6), 9)), ("time_period", np.tile(np.arange(1, 9), 9)),
    ("days_since_o1", _RNG.integers(0, 2000, 99)), ("Days since launch", np.arange(99)),
    ("start_date", _RNG.integers(43_000, 45_000, 99)),  # a spreadsheet's day count
    ("yearel", 1946 + 2 * _RNG.integers(0, 27, 300)), ("Jahr", np.arange(1950, 2021)),
    ("yr", np.tile([0, 1], 50)), ("Time", np.tile([0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 21], 9)),
    ("model year", 70 + _RNG.integers(0, 13, 300)), ("YrSold", _RNG.integers(2006, 2011, 300)),
    ("time (hours)", np.repeat(np.arange(24), 5)), ("year", 1950 + np.round(np.arange(120) / 12, 3)),
])
def test_a_clock_is_known_by_whole_words_and_values_that_count(name, values):
    assert is_calendar_counter(name, np.asarray(values, dtype=float))


@pytest.mark.parametrize("name,values", [
    # the words are only inside other words
    ("candidate_vote_share", _RNG.uniform(0, 100, 200)), ("sentiment", np.arange(200) % 9),
    ("headquarters", np.arange(200) % 9), ("lifetime_points", np.arange(200) % 30),
    # the thing measured is not time, or it is a stretch of time
    ("monthly_sales", np.arange(200) % 40), ("month_sales", np.arange(200) % 40),
    ("cholesterol_date_score", _RNG.normal(200, 30, 200)), ("date_score", np.arange(200) % 9),
    ("benefit_days", np.arange(200) % 27), ("days_absent", np.arange(200) % 20),
    ("weeks_unemployed", np.arange(200) % 30), ("years_of_education", np.arange(200) % 20),
    ("training_time", np.arange(200) % 60), ("Training time (hours)", np.arange(200) % 60),
    ("wait_time", np.arange(200) % 90), ("time_to_failure", np.arange(200) % 60),
    ("grace_period", 10 + np.arange(200) % 20), ("number_of_weeks", np.arange(200) % 30),
    ("income per year", np.arange(200) % 60), ("age_years", 18 + np.arange(200) % 60),
    ("days_since_birth", 7300 + np.arange(200)), ("score_wave2", np.arange(200) % 9),
    ("fy2020", np.arange(200) % 40), ("day_of_week", np.arange(200) % 7), ("t_stat", np.arange(200) % 9),
    ("YearsCode", np.arange(200) % 45), ("study time", 1 + np.arange(200) % 4),
    ("num_days", np.arange(200) % 30), ("time_to_event", np.arange(200) % 60),
    ("YearsSinceLastPromotion", np.arange(200) % 15), ("Day Mins", np.arange(200) % 90),
    ("hours_per_week", np.arange(200) % 60), ("reviews_per_month", np.arange(200) % 9),
    ("dep_time", _RNG.integers(500, 2359, 200)), ("YearsAtCompany", np.arange(200) % 40),
    # flags are answers, not two periods
    ("T", np.arange(200) % 2), ("part_time", np.arange(200) % 2), ("first_year", np.arange(200) % 2),
    # the values do not count: scores and money stay measurements under any name
    ("t", _RNG.lognormal(3, 1, 200)), ("weeks_z", _RNG.normal(size=200)),
    ("elo", _RNG.integers(1820, 2090, 200)), ("sqft", _RNG.integers(1800, 2100, 200)),
])
def test_a_measurement_is_not_a_clock_because_of_its_name_or_range(name, values):
    assert not is_calendar_counter(name, np.asarray(values, dtype=float))


def test_a_date_stays_a_clock_once_it_is_a_decimal_year():
    """The second reader of a frame sees 2023.37, not "2023-05-16", under any column name."""
    df = pd.DataFrame({"Released": pd.date_range("2019-01-15", periods=60, freq="17D"),
                       "price": 2000 + np.random.default_rng(1).normal(0, 30, 60)})
    out, _ = typed_frame(df)
    assert is_calendar_counter("Released", out["Released"].to_numpy())
    assert not is_calendar_counter("price", out["price"].to_numpy())
