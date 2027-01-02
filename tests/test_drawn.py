"""Points of a drawn line are no observations."""

import numpy as np
import pandas as pd
import pytest

from natex.sweep.runner import sweep


def _chart(seed=0, *, names=("Log-linear fit", "Prediction interval upper"), points=200):
    """Sixty sites, and next to them the lines that somebody has drawn through them."""
    rng = np.random.default_rng(seed)
    first = pd.Timestamp("2022-01-01")
    day = np.sort(rng.uniform(0, 1400, 60))
    parts = [pd.DataFrame({"Series": "Observed", "Date": first + pd.to_timedelta(day, "D"),
                           "Power": np.exp(4 + day / 500 + rng.normal(0, 0.5, 60)),
                           "Owner": rng.choice(["Ada", "Bo"], 60)})]
    at = np.linspace(0, 1400, points)
    for k, name in enumerate(names):
        parts.append(pd.DataFrame({"Series": name, "Date": first + pd.to_timedelta(at, "D"),
                                   "Power": np.exp(4 + k + at / 500 + k * (at / 1400 - 0.5) ** 2)}))
    df = pd.concat(parts, ignore_index=True)
    df["Date"] = df.Date.dt.date.astype(str)
    return df.iloc[rng.permutation(len(df))].reset_index(drop=True)


@pytest.mark.parametrize("seed", range(3))
def test_points_of_a_line_are_left_out_with_a_note(seed):
    r = sweep(_chart(seed), rng=np.random.default_rng(0), replicas=99, designs=["its"])
    assert r.table.n == 60
    (note,) = [n for n in r.notes if "drawn lines" in n]
    assert note.startswith("400 of 460 rows are points of drawn lines and no observations. They "
                           "are")
    assert "Log-linear fit" in note and "Prediction interval upper" in note


def _without(df):
    from natex.data.drawn import without_drawn

    return without_drawn(df)


@pytest.mark.parametrize("seed", range(5))
def test_a_line_is_known_by_its_course_alone(seed):
    rest, notes = _without(_chart(seed, names=("Model A",), points=50))
    assert set(rest.Series) == {"Observed"} and "50 of 110 rows" in notes[0]


@pytest.mark.parametrize("name", ["Trend Micro", "Honda Fit", "Interval training"])
def test_a_name_alone_is_no_line(name):
    """What is called so, but scatters like everybody else, was observed."""
    df = _chart(1, names=())
    df.loc[df.index % 2 == 0, "Series"] = name
    rest, notes = _without(df)
    assert len(rest) == len(df) and notes == []


def test_countries_that_grow_smoothly_are_observations():
    rng, rows = np.random.default_rng(0), []
    for k in range(8):
        size = 5 + k + np.cumsum(rng.normal(0.01, 0.002, 40))
        rows += [(f"land {k}", 1980 + y, np.exp(size[y]).round(3)) for y in range(40)]
    df = pd.DataFrame(rows, columns=["land", "year", "people"])
    assert len(_without(df)[0]) == len(df)


def test_plans_are_named():
    df = _chart(2, names=())
    df["Status"] = np.where(df.index % 3 == 0, "Planned", "Running")
    rest, (note,) = _without(df)
    assert len(rest) == len(df)
    assert note == "20 rows are about something that was only planned or expected: Status = Planned"


def test_dates_after_today_are_named():
    from natex.data.drawn import still_to_come

    now = pd.Timestamp("2025-07-01")
    assert still_to_come("opened", np.array([2020.0, 2025.2, 2026.9, np.nan]), False, now) == [
        "opened: 1 row has a date after today. Nobody has observed it yet"]
    assert still_to_come("year", np.array([2024.0, 2025.0]), True, now) == []
    assert "2 rows have" in still_to_come("year", np.array([2025.0, 2026.0, 2030.0]), True, now)[0]
    assert still_to_come("day", np.array([10775.0, 10776.0]), True, now) == []


def test_row_numbers_are_no_line():
    """A chip of which none is left has nothing but its row numbers, and these are a line."""
    df = _chart(0, names=())
    gone = pd.DataFrame({"Series": "K20", "Date": df.Date, "Power": 0.0})
    df = pd.concat([df, gone], ignore_index=True)
    assert len(_without(df.assign(row=np.arange(len(df))))[0]) == len(df)


def test_a_name_with_underscores_is_read_as_words():
    rest, _ = _without(_chart(0, names=("power_trendline", "upper_bound")))
    assert set(rest.Series) == {"Observed"}


@pytest.mark.parametrize("as_kept", [
    lambda d: d, lambda d: d.tz_localize("UTC"), lambda d: d.to_period("W"), lambda d: d.date,
    lambda d: d - d[0], lambda d: d.strftime("%d %b %Y")])
def test_dates_may_be_of_any_kind(as_kept):
    """A CSV file has texts where a data frame has real dates, periods or lengths of time."""
    days = pd.date_range("2020-01-06", periods=40, freq="W-MON")
    y = np.r_[3 + 1.7 * np.arange(40), np.random.default_rng(0).normal(0, 5, 80)]
    df = pd.DataFrame({"kind": np.repeat(["Trend", "a", "b"], 40), "y": y,
                       "day": pd.concat([pd.Series(as_kept(days))] * 3, ignore_index=True)})
    r = sweep(df, rng=np.random.default_rng(0), designs=["its"], replicas=99)
    assert r.table.n == 80 and any("points of drawn lines" in n for n in r.notes)
