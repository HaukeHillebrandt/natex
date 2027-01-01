"""Tables with one column per year, month, week or day are turned into one row for each."""

import numpy as np
import pandas as pd
import pytest

from natex.data.shape import by_quantity, longer, stacked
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


def _rents(name, every="ME", periods=96, start="2008-01-31", n=12, effect=0.0, when="2012-07-01"):
    """Rents of some cities in one column per period; in TX they may rise at some date."""
    rng = np.random.default_rng(5)
    dates = pd.date_range(start, periods=periods, freq=every)
    state = np.array(["TX", "FL", "OH"])[np.arange(n) % 3]
    log = (
        rng.normal(0, 0.2, n)[:, None]
        + np.cumsum(rng.normal(0.002, 0.002, (n, periods)), axis=1)
        + rng.normal(0, 0.006, (n, periods))
        + effect * (state == "TX")[:, None] * (dates >= pd.Timestamp(when))
    )
    df = pd.DataFrame((900 * np.exp(log)).round(1), columns=[name(d) for d in dates])
    df.insert(0, "RegionName", [f"City {i:02d}" for i in range(n)])
    df.insert(1, "StateName", state)
    return df, dates


@pytest.mark.parametrize("name, every, per, first", [
    (lambda d: f"{d:%Y-%m-%d}", "ME", "month", "month"),  # Zillow
    (lambda d: f"{d.month}/{d.day}/{d:%y}", "D", "day", "day"),  # Johns Hopkins
    (lambda d: f"X{d.month}.{d.day}.{d:%y}", "D", "day", "day"),  # the same, read by R
    (lambda d: f"{d:%Y-%m-%d}", "D", "day", "day"),  # Apple
    (lambda d: f"{d:%d.%m.%Y}", "D", "day", "day"), (lambda d: f"{d:%Y%m%d}", "D", "day", "day"),
    (lambda d: f"{d:%Y-%m-%d} 00:00:00", "MS", "month", "month"),  # dates in an Excel sheet
    (lambda d: f"{d:%Y-%m}", "MS", "month", "month"),
    (lambda d: f"{d:%Y_%m}", "MS", "month", "month"),
    (lambda d: f"X{d:%Y.%m}", "MS", "month", "month"),
    (lambda d: f"{d:%Y%m}", "MS", "month", "month"),
    (lambda d: f"{d.year}M{d.month}", "MS", "month", "month"),  # IMF
    (lambda d: f"{d:%Y}M{d:%m}", "MS", "month", "month"),  # Eurostat
    (lambda d: f"{d:%b-%y}", "MS", "month", "month"),
    (lambda d: f"{d:%b.%y}", "MS", "month", "month"),
    (lambda d: f"{d:%m/%Y}", "MS", "month", "month"),
    (lambda d: f"{d:%B %Y}", "MS", "month", "month"),
    (lambda d: f"{d.year} {d:%b}".upper(), "MS", "month", "month"),
    (lambda d: f"{d.year}Q{d.quarter}", "QS", "quarter", "quarter"),
    (lambda d: f"{d.year}-Q{d.quarter}", "QS", "quarter", "quarter"),
    (lambda d: f"Q{d.quarter} {d.year}", "QS", "quarter", "quarter"),
    (lambda d: f"{d.quarter}Q{d:%y}", "QS", "quarter", "quarter"),
    (lambda d: f"{d.year}S{1 + d.month // 7}", "2QS", "half-year", "quarter"),  # energy prices
    (lambda d: "{}W{:02d}".format(*d.isocalendar()[:2]), "W-MON", "week", "day"),
    (lambda d: "{}-W{:02d}".format(*d.isocalendar()[:2]), "W-MON", "week", "day"),
    (lambda d: "{}{:02d}".format(*d.isocalendar()[:2]), "W-MON", "week", "day"),
    (lambda d: "Week {1}, {0}".format(*d.isocalendar()[:2]), "W-MON", "week", "day")])
def test_one_column_per_month_week_or_day_becomes_one_row_for_each(name, every, per, first):
    """2012-01 to 2012-12 were twelve outcomes called 01 to 12, each with one value per year."""
    wide, dates = _rents(name, every, periods=60, start="2012-01-01")
    df, note = longer(wide)
    assert list(df.columns) == ["RegionName", "StateName", "date", "value"] and len(df) == 12 * 60
    begin = {"day": dates, "month": dates.to_period("M").start_time,
             "quarter": dates.to_period("Q").start_time}[first]
    got = pd.DatetimeIndex(df["date"].unique())
    assert list(got if "%d" in str(name) or first == "day" else got.to_period(
        first[0].upper()).start_time) == list(begin)
    city = df[df["RegionName"] == "City 03"]
    np.testing.assert_array_equal(city["value"], wide.iloc[3, 2:].astype(float))
    assert f"one column per {per}" in note and "60 columns" in note and "value by date" in note


def test_several_measures_per_month_stay_columns():
    rng = np.random.default_rng(1)
    months = pd.date_range("2015-01-01", periods=30, freq="MS")
    df = pd.DataFrame({"shop": [f"s{i}" for i in range(8)], "opened": range(1990, 1998), **{
        f"{k} {d:%b %Y}": rng.normal(size=8) for k in ("sales", "CO2") for d in months}})
    out, note = longer(df)
    assert list(out.columns) == ["shop", "opened", "date", "sales", "CO2"] and len(out) == 240
    assert "60 columns for Jan 2015 to Jun 2017 were read as sales and CO2 by date" in note


def test_numbers_of_questions_ages_and_grades_are_no_months():
    """Five questions per year are no quarters, and the grades 10 to 12 are not autumn."""
    rng = np.random.default_rng(2)
    who = pd.DataFrame({"school": [f"s{i}" for i in range(9)]})
    years = range(2005, 2013)
    for names, measures in (([f"Q{q}_{y}" for y in years for q in range(1, 6)], 5),
                            ([f"q{q} {y}" for y in years for q in range(1, 4)], 3),
                            ([f"pupils_{g}_{y}" for y in years for g in (10, 11, 12)], 3),
                            ([f"B12_{y}" for y in years], 1), ([f"H1N1 {y}" for y in years], 1),
                            ([f"pop_{a}_{y}" for y in years for a in ("5_9", "10_14")], 2),
                            ([f"June {y}" for y in years], 1)):
        df = pd.concat([who, pd.DataFrame(rng.normal(size=(9, len(names))), columns=names)], axis=1)
        out, note = longer(df)
        assert len(out) == 72 and "year" in out and out.shape[1] == 2 + measures, names[:3]
        assert "one column per year" in note
    for names in ([str(200_001 + k) for k in range(14)], [f"1.1.{k}" for k in range(1, 20)],
                  [str(k) for k in range(1, 32)],
                  [f"{k}_{j}" for k in range(1, 5) for j in range(9)],
                  [f"v{k}.{j}" for k in range(1, 5) for j in range(10, 20)]):
        df = pd.concat([who, pd.DataFrame(rng.normal(size=(9, len(names))), columns=names)], axis=1)
        same, note = longer(df)
        assert same is df and note is None, names[:3]


@pytest.mark.parametrize("name", [lambda y: f"{y}/{(y + 1) % 100:02d}", lambda y: f"{y}-{y + 1}"])
def test_one_column_per_season_is_one_per_year(name):
    wide = _world(name)
    df, note = longer(wide)
    assert list(df.columns) == ["Country", "Region", "year", "value"] and len(df) == 480
    assert sorted(df["year"].unique()) == list(range(2000, 2020)) and "one column per year" in note


@pytest.mark.parametrize("names, part, periods", [
    ("Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split(), "month", 12),
    ("JANUARY FEBRUARY MARCH APRIL MAY JUNE JULY AUGUST SEPTEMBER OCTOBER NOVEMBER "
     "DECEMBER".split(),
     "month", 12), ([f"M{k:02d}" for k in range(1, 13)], "month", 12),
    ([str(k) for k in range(1, 13)], "month", 12), (["Q1", "Q2", "Q3", "Q4"], "quarter", 4),
    ([f"Week {k}" for k in range(1, 53)], "week", 52)])
def test_the_months_beside_a_year_become_rows(names, part, periods):
    """The tables of labour and weather offices: "Year, Jan, ..., Dec, Annual"."""
    rng = np.random.default_rng(3)
    cells = rng.normal(50, 2, (30, periods)).round(1)
    wide = pd.DataFrame(cells, columns=names)
    wide.insert(0, "Year", range(1990, 2020))
    df, note = longer(wide.assign(Annual=cells.mean(axis=1).round(1), rule=wide.Year >= 2004))
    clock = f"Year + {part}"
    assert list(df.columns) == ["Year", "rule", clock, "value"] and len(df) == 30 * periods
    assert df[clock].is_monotonic_increasing and df[clock].is_unique
    assert df[clock].iloc[0] == pd.Timestamp("1990-01-01")
    assert part == "week" or (df[clock].dt.year == df.Year).all()
    np.testing.assert_array_equal(df["value"], cells.ravel())
    assert f"one column per {part}" in note and "Annual" in note and "left out" in note
    station = pd.concat([wide.assign(station=k) for k in ("Oslo", "Bergen")], ignore_index=True)
    df, _ = longer(station)
    assert list(df.columns) == ["Year", "station", clock, "value"] and len(df) == 60 * periods


def test_answers_to_four_questions_beside_a_year_are_no_quarters():
    rng = np.random.default_rng(4)
    people = pd.DataFrame({"year": rng.integers(2001, 2009, 300), **{
        f"Q{k}": rng.integers(1, 6, 300) for k in range(1, 5)}})
    once = people.assign(person_id=np.arange(300))
    born = (
        people.rename(columns={"year": "birth_year"}).head(8).assign(birth_year=range(1970, 1978))
    )
    hours = pd.DataFrame(rng.normal(size=(12, 12)), columns=[f"H{k}" for k in range(1, 13)])
    for df in (people, once, born, once.assign(year=2001), hours.assign(year=range(2001, 2013))):
        same, note = longer(df)
        assert same is df and note is None


def test_texts_in_columns_that_are_dates_are_mentioned():
    wide, _ = _rents(lambda d: f"{d:%Y-%m}", "MS", periods=24, start="2008-01-01")
    shifts = wide.astype(object)
    shifts.iloc[:, 2:] = np.random.default_rng(0).choice(["early", "late", "off"], (12, 24))
    same, note = longer(shifts)
    assert same is shifts and "24 columns" in note and "no numbers" in note and "2008-01" in note


def test_months_of_no_year_are_mentioned():
    """Those of one year, or means of thirty years, in which a season would pass for an event:
    nobody can know. With the year they are read, although every region has one row."""
    rng = np.random.default_rng(0)
    months = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()
    df = pd.DataFrame(rng.normal(50, 5, (12, 12)).round(1), columns=months)
    df.insert(0, "Region", [f"R{k}" for k in range(12)])
    same, note = longer(df)
    assert same is df
    assert note == ("Jan to Dec are the months of a year that the table does not name, so they "
                    "were read one by one. With a column \"year\" they are read as time")
    assert note in sweep(df, rng=rng, replicas=9).notes
    out, note = longer(df.assign(year=2020))
    assert list(out) == ["Region", "year", "year + month", "value"] and len(out) == 144
    assert "one column per month" in note
    assert out.groupby("Region")["value"].apply(list)["R3"] == df.loc[3, months].tolist()
    assert longer(df[["Region", *months[:3]]])[1] is None
    four = df[["Region", *months[:4]]].set_axis(["Region", "Q1", "Q2", "Q3", "Q4"], axis=1)
    assert longer(four)[1] is None and longer(four.assign(year=2020))[1] is None  # questions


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


def test_the_search_reads_one_column_per_month():
    """Johns Hopkins, Zillow, Eurostat: rents in TX rise by 8% in July 2012."""
    wide, _ = _rents(lambda d: f"{d:%b-%y}", effect=0.08)
    out = sweep(wide, replicas=199)
    assert (out.table.panel.unit, out.table.panel.time) == ("RegionName", "date")
    lead = out.findings[0]
    # a town elsewhere that seems to change in 2010 may be left out of the comparison
    assert lead.test.group.split(", without ")[0] == "StateName = TX"
    assert (
        lead.grade in ("strong", "moderate") and "for StateName = TX in Jul 2012" in lead.headline
    )
    assert abs(lead.test.cutoff - 2012.5) < 0.1
    assert any("one column per month" in n for n in out.notes)


def test_the_search_reads_the_months_beside_a_year():
    """A jump of 3 SD in July 2005 was a weak "jump in Apr in 2006"."""
    rng = np.random.default_rng(4)
    month = pd.date_range("1990-01-01", periods=360, freq="MS")
    y = 50 + 4 * np.cos((month.month - 1) / 6 * np.pi) + 6 * (month >= "2005-07-01")
    wide = pd.DataFrame(np.array(y + rng.normal(0, 2, 360)).round(1).reshape(30, 12),
                        columns="Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split())
    wide.insert(0, "Year", range(1990, 2020))
    out = sweep(wide, replicas=199)
    assert out.table.series == "Year + month"
    lead = out.findings[0]
    assert lead.grade == "moderate" and abs(lead.test.cutoff - 2005.5) < 0.2


def test_a_column_that_is_ignored_may_be_gone_already():
    """The yearly mean is left out with the months, so nothing is left to ignore."""
    wide = pd.DataFrame(np.random.default_rng(0).normal(size=(20, 12)), columns=[
        pd.Timestamp(2001, k, 1).strftime("%b") for k in range(1, 13)]).assign(Annual=0.5)
    wide.insert(0, "Year", range(1990, 2010))
    table = sweep(wide, ignore=["Annual"], search=False).table
    assert table.series == "Year + month"
    with pytest.raises(ValueError, match="not in the table"):
        sweep(wide, ignore=["Anual"], search=False)


def _indicators(key="indicator", value="value", years=20, n=12, effect=0.0, seed=8):
    """GDP, life expectancy and schooling of some countries in one column, as the World Bank hands
    them out. Life expectancy may fall in the East from 2004 on; schooling starts in 1998."""
    rng = np.random.default_rng(seed)
    year, rows = np.arange(1995, 1995 + years), []
    for i in range(n):
        side = "West" if i % 3 else "East"
        data = {
            "GDP per capita": np.exp(
                rng.normal(9, 0.8) + np.cumsum(rng.normal(0.02, 0.025, years))
            ),
            "Life expectancy": rng.normal(70, 4)
            + np.cumsum(rng.normal(0.15, 0.1, years))
            + rng.normal(0, 0.2, years)
            - effect * (side == "East") * (year >= 2004),
            "School enrolment": np.clip(rng.normal(80, 6) + rng.normal(0, 1, years), 0, 100),
        }
        rows += [(f"Country {i:02d}", side, k, y, round(float(v), 2)) for k, x in data.items()
                 for y, v in zip(year, x, strict=True) if k != "School enrolment" or y >= 1998]
    return pd.DataFrame(rows, columns=["country", "region", key, "year", value])


@pytest.mark.parametrize("key, value", [
    ("indicator", "value"), ("Indicator Name", "OBS_VALUE"), ("measure", "percent"),
    ("series", "Value"), ("variable", "value"), ("Item", "Data_Value"), ("type", "value"),
    ("what", "numericValue")])
def test_one_column_for_all_quantities_becomes_one_for_each(key, value):
    long = _indicators(key, value)
    df, note = by_quantity(long.sample(frac=1, random_state=1, ignore_index=True))
    names = ["GDP per capita", "Life expectancy", "School enrolment"]
    assert set(df.columns) == {"country", "region", "year", *names} and len(df) == 240
    assert df["School enrolment"].notna().sum() == 12 * 17  # and the years before 1998 stay
    for name in names:
        want = long[long[key] == name].set_index(["country", "year"])[value]
        got = df.set_index(["country", "year"])[name].dropna()
        pd.testing.assert_series_equal(got.sort_index(), want.sort_index(), check_names=False)
    assert note.startswith(f"{value} held another quantity for each {key}, so the table was read")
    assert all(name in note for name in names)


def test_what_goes_with_a_quantity_goes_with_it():
    """Codes and units of an indicator are dropped with it, and so are remarks about one number."""
    long = _indicators("Series Name").assign(**{
        "Series Code": lambda d: d["Series Name"].map({
            "GDP per capita": "NY.GDP", "Life expectancy": "SP.DYN", "School enrolment": "SE.SEC"}),
        "unit": lambda d: d["Series Name"].map({"GDP per capita": "US$", "Life expectancy": "years",
                                                "School enrolment": "%"}),
        "iso": lambda d: "C" + d["country"].str[-2:], "source": "World Bank",
        "flag": np.where(np.random.default_rng(0).random(12 * 57) < 0.1, "p", None)})
    df, _ = by_quantity(long)
    assert set(df.columns) == {"country", "region", "year", "iso", "GDP per capita",
                               "Life expectancy", "School enrolment"} and len(df) == 240


def test_years_in_columns_and_indicators_in_rows():
    long = _indicators("Series Name", effect=3)
    wide = long.pivot(index=["country", "region", "Series Name"], columns="year", values="value")
    wide.columns = [f"{y} [YR{y}]" for y in wide.columns]
    df, _ = by_quantity(longer(wide.reset_index())[0])
    assert set(df.columns) == {"country", "region", "year", "GDP per capita", "Life expectancy",
                               "School enrolment"} and len(df) == 240


def test_regions_products_and_ages_stay_one_outcome():
    """One number for each region or product is the normal case, however much they differ in
    size."""
    rng = np.random.default_rng(3)
    level = {"bread": 9.0, "cars": 3.0, "pens": 6.0}
    for key, value in (("product", "value"), ("item", "price"), ("age_group", "value"),
                       ("state", "value"), ("category", "sales"), ("sex", "value"),
                       ("sector", "amount"), ("type", "value"), ("disease", "value")):
        rows = [(f"town {c}", k, y, np.exp(m + size + rng.normal(0, 0.1)))
                for c, size in enumerate(rng.normal(0, 0.7, 12)) for k, m in level.items()
                for y in range(2000, 2015)]
        df = pd.DataFrame(rows, columns=["place", key, "year", value])
        same, note = by_quantity(df)
        assert same is df and note is None, key
    alike = pd.DataFrame([(k, y, rng.normal(100, 9)) for k in ("food", "rent", "fuel", "beer")
                          for y in range(1990, 2020)], columns=["item", "year", "value"])
    units = pd.DataFrame([(f"unit {u}", int(u < 4), t, rng.normal(10 ** (u % 3), 0.1))
                          for u in range(9) for t in range(20)],
                         columns=["unit", "treated", "time", "value"])
    people = pd.DataFrame({"measure": rng.choice(["a", "b"], 300), "value": rng.normal(size=300)})
    for df in (alike, units, people, _world(), _indicators().drop(columns="indicator")):
        same, note = by_quantity(df)
        assert same is df and note is None


def test_quantities_that_cannot_be_told_apart_are_mentioned():
    long = _indicators()
    two = long.assign(people=np.random.default_rng(0).lognormal(9, 1, len(long)).round(1))
    same, note = by_quantity(two)
    assert same is two and "value" in note and "indicator" in note
    same, note = by_quantity(long, named=["value"])  # whoever names the column wants it as it is
    assert same is long and "value" in note


def test_a_break_in_one_of_several_indicators_is_found():
    """A fall of life expectancy by 3 years was lost among the numbers for GDP."""
    out = sweep(_indicators(effect=3), replicas=199)
    lead = out.findings[0]
    assert lead.test.target == "Life expectancy" and lead.test.group == "region = East"
    assert lead.grade in ("moderate", "strong") and lead.test.cutoff == 2004
    assert sum("one column for each" in n for n in out.notes) == 1
