"""Tables with one column per year are turned into one row per year."""

import numpy as np
import pandas as pd
import pytest

from natex.data.shape import longer, stacked
from natex.sweep.runner import sweep


def _world(names=str, n=24, seed=0):
    """GDP of 24 countries in one column per year; six of them boom from 2009 on."""
    rng = np.random.default_rng(seed)
    years = np.arange(2000, 2020)
    level = rng.uniform(20, 60, n)[:, None] + 0.8 * (years - 2000) + rng.normal(0, 1, (n, 20))
    level[:6] += 9 * (years >= 2009)
    df = pd.DataFrame(level.round(2), columns=[names(y) for y in years])
    df.insert(0, "Country", [f"Land {i}" for i in range(n)])
    df.insert(1, "Region", np.where(np.arange(n) < 6, "East", "West"))
    return df


@pytest.mark.parametrize("names", [
    str, lambda y: f"{y} [YR{y}]", lambda y: f"X{y}", lambda y: f"gdp_{y}", lambda y: f"{y} gdp"])
def test_one_column_per_year_becomes_one_row_per_year(names):
    wide = _world(names)
    df, note = longer(wide)
    value = "gdp" if any("gdp" in c for c in wide.columns) else "value"
    assert list(df.columns) == ["Country", "Region", "year", value] and len(df) == 480
    assert sorted(df["year"].unique()) == list(range(2000, 2020))
    one = df[(df["Country"] == "Land 3") & (df["year"] == 2005)][value].item()
    assert one == wide.iloc[3, 2 + 5]
    assert "20 columns" in note and "2000 to 2019" in note


def test_years_with_marks_for_missing_values_are_turned_too():
    """The World Bank writes .. where a country has no number, which makes its years texts."""
    wide = _world(lambda y: f"{y} [YR{y}]")
    whole, _ = longer(wide)
    texts = wide.astype(object)
    texts.iloc[:, 2:] = texts.iloc[:, 2:].map("{:,.2f}".format)
    texts.iloc[4:9, 3:9], texts.iloc[1:, 12] = "..", ".."  # one year has a single number
    df, note = longer(texts)
    assert list(df.columns) == list(whole.columns) and "20 columns" in note
    assert len(df) == 480 - 5 * 6 - 23
    both = df.merge(whole, on=["Country", "Region", "year"])
    np.testing.assert_allclose(both["value_x"].astype(float), both["value_y"])


def test_several_measures_stay_columns_and_people_get_a_number():
    rng = np.random.default_rng(1)
    df = pd.DataFrame({"sex": rng.choice(["f", "m"], 40), **{
        f"{k}{y}": rng.normal(size=40) for k in ("wage", "hours_") for y in range(1990, 1996)}})
    out, _ = longer(df)
    assert set(out.columns) == {"sex", "year", "wage", "hours", "row"}
    assert len(out) == 240 and out["row"].nunique() == 40


def test_other_tables_are_left_alone():
    tidy = pd.DataFrame({"year": range(1990, 2000), "gdp": range(10)})
    three = pd.DataFrame({"id": range(5), "2000": 1.0, "2001": 2.0, "2002": 3.0})
    texts = pd.DataFrame({"id": range(5), **{str(y): list("abcde") for y in range(2000, 2008)}})
    sizes = pd.DataFrame({"x": range(5), **{f"m{k}": 1.0 for k in (1024, 2048, 4096, 8192)}})
    for df in (tidy, three, texts, sizes):
        same, note = longer(df)
        assert same is df and note is None


def test_one_column_per_state_becomes_one_row_per_state_and_period():
    t = pd.date_range("2008-01-01", periods=30, freq="QS")
    df = pd.DataFrame({"Time": t.astype(str), **{f"S{k}": np.arange(30) + 10.0 * k
                                                 for k in range(12)}})
    out = stacked(df, "state")
    assert list(out.columns) == ["Time", "state", "value"] and len(out) == 360
    assert out[(out["state"] == "S3") & (out["Time"] == "2008-04-01")]["value"].item() == 31
    gaps = df.astype(object)
    gaps.iloc[2:9, 4] = ":"
    gaps.iloc[9:, 4] = [f"{1000 * v:,.0f}" for v in df.iloc[9:, 4]]
    out = stacked(gaps, "state")
    assert len(out) == 353 and out.loc[out["state"] == "S3", "value"].max() == 59_000
    with pytest.raises(ValueError, match="no column of dates"):
        stacked(df.drop(columns="Time"), "state")


def test_states_in_columns_are_compared_when_the_user_says_what_they_are():
    rng = np.random.default_rng(2)
    years = np.arange(1970, 2001)
    df = pd.DataFrame({"Year": years, **{
        name: 100 + 3 * k - 0.9 * (years - 1970) + rng.normal(0, 1.5, 31)
        for k, name in enumerate(["Ohio", "Iowa", "Utah", "Maine", "Texas", "Idaho", "Kansas",
                                  "Nevada", "Montana", "Vermont", "Alabama", "Georgia"])}})
    df["Texas"] -= 14 * (years >= 1989)
    plain = sweep(df, replicas=99)
    assert any("--units" in n for n in plain.notes)
    lead = sweep(df, replicas=199, units="state").findings[0]
    assert lead.test.group == "state = Texas" and lead.test.cutoff == 1989
    assert lead.effect.estimate == pytest.approx(-14, abs=2)


def test_the_search_reads_wide_tables():
    out = sweep(_world(), replicas=199)
    assert out.table.panel is not None and (out.table.panel.unit, out.table.panel.time) == (
        "Country", "year")
    lead = out.findings[0]
    assert lead.test.design == "did" and lead.test.group == "Region = East"
    assert lead.test.cutoff == 2009 and any("one column per year" in n for n in out.notes)
