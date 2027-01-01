"""One reader for dates, numbers and yes/no answers, shared by every command."""

import json
import re
from decimal import Decimal

import numpy as np
import pandas as pd
import pytest

from natex.data.parse import (
    date_in,
    even_dates,
    one_is_later,
    dates_to_decimal_years,
    decimal_year_to_date,
    is_calendar_counter,
    parse_dates,
    parse_numbers,
    plain_columns,
    read_value,
    spelled_out,
    typed_frame,
    without_codes,
)
from natex.data.spec import Dataset, DatasetSpec
from natex.intake.analyst import IntakeReport, study
from natex.intake.profiler import profile
from natex.survey.applicability import resolve_applicability
from natex.survey.registry import DeclaredInputs
from natex.survey.runner import _spelled_out, survey
from natex.sweep.columns import build_table
from natex.sweep.cuts import named_cut
from natex.sweep.designs import plan, relations
from natex.sweep.runner import _cutoffs
from survey_helpers import run_family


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
                       "arm": "2 counts as 1, 1 as 0"}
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
                       "b": pd.array([True, None, False], dtype="boolean"),
                       "x": ["1,000", "", "3"]})
    out, _ = typed_frame(df)
    assert out["d"].isna().tolist() == out["a"].isna().tolist() == [False, True, False]
    assert out["b"].isna().tolist() == [False, True, False]
    assert out["x"].isna().tolist() == [False, True, False]


def test_values_are_read_like_columns():
    assert read_value("2022") == 2022.0 and read_value(3) == 3.0
    assert read_value("2020-07-02") == pytest.approx(2020.5)
    assert read_value("2023Q2") == pytest.approx(2023.0 + 90 / 365)
    assert read_value("$1,200") == 1200.0 and read_value("12%") == 12.0  # as in the tables
    for nothing in ("soon", "nan", float("nan"), "inf", ""):
        with pytest.raises(ValueError, match="neither a number nor a date"):
            read_value(nothing)
    assert read_value("202007") == 202007.0  # a sum of money, unless the column holds dates
    assert read_value("202007", date=True) == read_value("2020-07-01")
    assert read_value(20200702, date=True) == pytest.approx(2020.5)
    assert read_value(2020.5, date=True) == 2020.5 and read_value(17, date=True) == 17.0


def test_declared_dates_are_accepted():
    d = DeclaredInputs(cutoffs={"opened": "2020-07-02", "score": [0.5, "1.5"]},
                       thresholds={"price": "1200"}, t0="2020-07-02")
    assert d.cutoffs["opened"] == (pytest.approx(2020.5),)
    assert d.cutoffs["score"] == (0.5, 1.5)
    assert d.thresholds["price"] == (1200.0,)
    assert d.t0 == pytest.approx(2020.5)
    assert DeclaredInputs(t0="202007").t0 == read_value("2020-07-01")


def test_a_cutoff_is_declared_the_way_the_column_is_written():
    """A file with months like 202001 gets --cutoff month=202001, and rent=202001 is money."""
    month = _MONTHS.dt.year * 100 + _MONTHS.dt.month
    df = pd.DataFrame(
        {"month": month, "rent": 200_000 + 37 * np.arange(120), "y": np.arange(120.0)}
    )
    declared = DeclaredInputs(
        cutoffs={"month": 202001, "rent": 202001}, thresholds={"month": "2020-01"}
    )
    plans, on_scale = resolve_applicability(profile(df), None, declared, None)
    assert on_scale.cutoffs == {"month": (2020.0,), "rent": (202001.0,)}
    assert on_scale.thresholds == {"month": (2020.0,)}
    assert _cutoffs(df, build_table(df), [("month", "202001", None)]) == [
        ("month", 2020.0, "month = 202001")]


@pytest.mark.parametrize("form, name, day", [
    ("%d/%m/%Y", "05/10/2016", "2016-10-05"), ("%d/%m/%Y", "5-10-2016", "2016-10-05"),
    ("%d-%m-%y", "05-10-16", "2016-10-05"), ("%m/%d/%Y", "05/10/2016", "2016-05-10"),
    ("%d.%m.%Y", "05/10/2016", "2016-10-05"), ("%m/%d/%Y", "05.10.2016", "2016-10-05"),
    ("%d/%m/%Y", "2016-10-05", "2016-10-05"), ("%d/%m/%Y", "Oct 2016", "2016-10-01"),
    ("%Y-%m-%d", "05/10/2016", "2016-05-10"), ("01/%m/%Y", "05/10/2016", "2016-10-05")])
def test_a_named_date_is_read_as_its_column_is(form, name, day):
    """The prices rose on 5 October, --at sold=05/10/2016 asked about the tenth of May, and the
    answer was no."""
    sold = pd.Series(pd.date_range("2015-01-03", periods=300, freq="3D").strftime(form))
    df = pd.DataFrame({"sold": sold, "price": np.random.default_rng(0).normal(0, 1, 300)})
    table, notes = build_table(df), []
    at = _cutoffs(df, table, [("sold", name, None), ("sold", f"{name}..25.12.2016", "tax")], notes)
    assert decimal_year_to_date(at[0][1]) == pd.Timestamp(day)
    assert decimal_year_to_date(at[1][1][0]) == pd.Timestamp(day)
    told = {n for n in notes if name in n}
    assert told == ({f"read as {day}: sold = {name}"} if re.match(r"\d\d?\D\d", name) else set())
    group = named_cut(table, relations(table), f"sold < {name}", df)
    assert group.limit == at[0][1] and group.key == f"sold < {day}"
    assert _spelled_out(df, {"sold": name, "price": 1.231}) == {
        "sold": [name if day == "2016-10-01" or name == day else day], "price": [1.231]}


def _poll(n=400, **more):
    """Six questions with the answers 1 and 2, six with 0 and 1, and -1 from a few people each."""
    r = np.random.default_rng(4)
    df = pd.DataFrame({"age": r.integers(18, 90, n)} | {
        f"q{i}": r.integers(i % 2, i % 2 + 2, n) for i in range(12)})
    for i in range(12):
        df.loc[r.choice(n, 1 + i % 5, replace=False), f"q{i}"] = -1
    return df.assign(**more)


def test_a_code_in_many_columns_is_no_answer_in_all_of_them():
    """-1 in 75 questions of one poll was a number: yes/no questions had three answers."""
    df = _poll(week=np.arange(400) % 12 - 1, naics=np.where(np.arange(400) % 90, 111010, -1))
    out, read_as = typed_frame(df)
    for c in [f"q{i}" for i in range(12)]:
        assert set(out[c].dropna()) == {0.0, 1.0} and (out[c].isna() == (df[c] == -1)).all(), c
    assert out["week"].min() == -1 and out["naics"].isna().sum() == 5
    assert read_as["'-1' in q0, q1, q2 or 10 more"] == "missing"
    table = build_table(df)
    assert [v.kind for v in table.variables if v.source[0] == "q"] == ["binary"] * 12
    assert table.notes[0].startswith("read as no answer: -1 in 13 columns (q0, q1, q2 and 10 more)")
    few, _ = typed_frame(df[["age", "q0", "q1", "q2", "q3"]])  # four columns prove nothing
    assert few["q0"].min() == -1
    far = _poll().replace(-1, 1)
    for i in range(1, 12, 2):  # one or two people each
        far.loc[[i, 5 * i], f"q{i}"] = 99
    out, _ = typed_frame(far)
    assert all(set(out[f"q{i}"].dropna()) == {0.0, 1.0} for i in range(12))


def test_votes_scales_and_changes_keep_their_minus_one():
    r = np.random.default_rng(5)

    def table(values, p, **more):
        return pd.DataFrame({f"c{i}": r.choice(values, 500, p=p) for i in range(12)}).assign(**more)

    for df in (table([-1, 0, 1], [0.03, 0.17, 0.8]), table([-1, 1], [0.04, 0.96]),
               table([-2, -1, 0, 1, 2], [0.01, 0.04, 0.3, 0.35, 0.3]),
               table([-2, -1, 1, 2], [0.01, 0.04, 0.5, 0.45]),
               table([-1, 0, 1, 2, 3], [0.06, 0.6, 0.2, 0.1, 0.04]),
               table([-1, 1, 2, 3], [0.3, 0.3, 0.3, 0.1]),
               table([-1, 0, 1], [0.03, 0.17, 0.8], **{  # and two questions
                   q: r.choice([-1, 1, 2], 500, p=[0.01, 0.5, 0.49]) for q in "ab"})):
        kept, notes = without_codes(df)
        assert kept is df and notes == []


def test_thousands_and_millions_in_a_named_value():
    """--at income=20k was a cutoff at 20."""
    for name, value in (("20k", 2e4), ("20 K", 2e4), ("1.5M", 1.5e6), ("2bn", 2e9), ("-3k", -3000),
                        ("$500K", 5e5), ("3 million", 3e6), ("2.5 millions", 2.5e6), ("5 km", 5),
                        ("2 thousand", 2000), ("20%", 20), ("$1,200", 1200), ("14:30", 14.5)):
        assert read_value(name) == value, name
    for name in ("5m", "7 b"):  # metres, minutes, months, bedrooms?
        with pytest.raises(ValueError, match="can be read in several ways: write the number in"):
            read_value(name)
    df = pd.DataFrame({"income": np.arange(0, 60_000, 100.0),
                       "height": ["1.5 m", "2 m", "3 m"] * 200})
    table = build_table(df)
    assert _cutoffs(df, table, [("income", "20k", None)])[0][1] == pytest.approx(
        np.log10(2e4) if table["income"].transform == "log10" else 2e4)
    assert spelled_out("2 m", df["height"]) == 2.0  # all cells are metres


@pytest.mark.parametrize("name, cells, at, after", [
    ("month", [100 * y + m for y in range(2018, 2022) for m in range(1, 13)], "202003..202005",
     "2020-06-01"),
    ("month", [y + m / 100 for y in range(2018, 2022) for m in range(1, 13)], "2020.03..2020.05",
     "2020-06-01"),
    ("quarter", [10 * y + q for y in range(2010, 2022) for q in range(1, 5)], "20201..20202",
     "2020-07-01"),
    ("day", [f"{d:%d/%m/%Y}" for d in pd.date_range("2020-02-01", periods=90)],
     "01/03/2020..12/03/2020", "2020-03-13")])
def test_a_named_stretch_lasts_to_the_end_of_its_last_month_or_quarter(name, cells, at, after):
    df = pd.DataFrame({name: cells, "price": np.arange(float(len(cells)))})
    (_, (_, end), _), = _cutoffs(df, build_table(df), [(name, at, None)])
    assert decimal_year_to_date(end) == pd.Timestamp(after)


def test_a_named_value_is_written_as_its_column_is():
    """Two cells of "May 18" are no day of May, 2010/11 is no November among seasons, 1,200 may be
    one and a fifth, and 12.5 is not 125 where a comma marks decimals."""
    months = pd.date_range("2010-01-01", periods=120, freq="MS")
    seasons = [f"{y}/{(y + 1) % 100:02d}" for y in range(1985, 2019)]
    for cells, name, value in (
            (seasons, "2010/11", 2010.0), (seasons, "2010-11", 2010.0), (seasons, "2010", 2010.0),
            (months.strftime("%Y/%m"), "2010/11", read_value("2010-11-01")),
            (months.strftime("%b %y"), "May 18", read_value("2018-05-01")),
            (months.strftime("%b %y"), "May 2018", read_value("2018-05-01")),
            ([f"{d.year}:{d.month}" for d in months], "2018:3", read_value("2018-03-01")),
            (months.year * 10 + months.quarter, "20183", read_value("2018-07-01")),
            *(([f"{x},5" for x in range(99)], cell, 12.5) for cell in ("12,5", "12.5")),
            ([f"{x}k" for x in range(99)], "20k", 20.0), (["950", "1.2k"] * 9, "1.5k", 1500.0),
            (["yes", "no"] * 9, "1", 1.0), (range(99), "1,200", 1200.0)):
        s = pd.Series(list(cells), name="quarter")
        assert read_value(spelled_out(name, s), date=True) == value, name
    assert read_value(spelled_out("1,200", pd.Series(["2,000", "1,500"]), comma=True)) == 1.2
    assert read_value(spelled_out(1.2, pd.Series(["2,000", "1,500"]), comma=True)) == 1.2


def test_a_year_in_front_is_never_turned_around():
    """2016-10-05 became the tenth of May beside 25/10/2016."""
    cells = ["25/10/2016", "26/10/2016", "2016-10-05", "05/10/2016", "2016/10/05 14:30"]
    out = typed_frame(pd.DataFrame({"d": cells}))[0]["d"]
    assert list(out[2:]) == [read_value("2016-10-05")] * 3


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


def test_every_way_into_the_package_reads_the_same_table(tmp_path):
    """A file, the same table in memory with real dates, a saved report and from_csv."""
    df = _messy(200).assign(month=lambda d: d["closed"].dt.year * 100 + d["closed"].dt.month)
    csv = tmp_path / "messy.csv"
    df.to_csv(csv, index=False)
    from_file = study(csv, rng=np.random.default_rng(0), out=tmp_path / "file")
    from_memory = study(df, rng=np.random.default_rng(0), out=tmp_path / "memory")
    assert from_file.profile == from_memory.profile
    want = from_file.prepare()
    assert {"opened", "closed", "month"} <= set(want.df.select_dtypes("number").columns)
    loaded = [IntakeReport.load(tmp_path / d / "intake_report.json") for d in ("file", "memory")]
    roles = dict(treatment=want.spec.treatment, forcing=want.spec.forcing)
    for ds in (from_memory.prepare(), loaded[0].prepare(), loaded[1].prepare(df),
               Dataset.from_csv(csv, **roles)):
        pd.testing.assert_frame_equal(ds.df, want.df)


def test_a_table_with_real_dates_can_be_surveyed_and_saved(tmp_path):
    df = _messy(60)
    res = survey(df, rng=np.random.default_rng(0), out_dir=tmp_path, budget={"q": 9})
    assert json.loads((tmp_path / "survey.json").read_text())["dataset"] == res.dataset
    assert res.dataset["time_column"] == "opened"
    assert res.dataset["time_range"] == ["2019-02-01", "2024-01-01"]


_YEARS = np.repeat(np.arange(1990, 2010), 10)
_RNG = np.random.default_rng(0)
_HOURS = np.r_[np.zeros(60), np.full(150, 40), _RNG.integers(1, 61, 190)]
_INCOME = np.random.default_rng(1).lognormal(3, 0.6, 400).round()  # in thousands
_GPA = np.random.default_rng(2).normal(2.9, 0.6, 400).clip(0, 4).round(2)
_GOALS = np.random.default_rng(3).poisson(np.random.default_rng(4).gamma(1.5, 5, 400))


@pytest.mark.parametrize("name,values", [
    ("year", _YEARS), ("Fiscal Year", _YEARS), ("FY", _YEARS), ("birth_year", _YEARS),
    ("year", 2005 + np.arange(200) / 12), ("decade", 1900 + 10 * np.repeat(np.arange(9), 20)),
    ("Released", np.repeat(np.arange(2012, 2024), 20)),
    ("cohort", np.repeat(np.arange(2001, 2009), 9)),
    ("t", np.repeat(np.arange(20), 10)), ("week", np.repeat(np.arange(1, 21), 10)),
    ("week_no", np.repeat(np.arange(1, 53), 4)), ("WeekNumber", np.repeat(np.arange(1, 53), 4)),
    ("wave", np.tile([1, 2], 50)), ("period", np.tile([0, 1], 50)),
    ("survey round", np.tile([1, 2, 3], 50)), ("month", np.tile(np.arange(1, 13), 9)),
    ("time", 0.5 * np.arange(100)), ("time", np.cumsum(_RNG.exponential(size=99))),
    ("event_time", np.tile(np.arange(-5, 6), 9)), ("time_period", np.tile(np.arange(1, 9), 9)),
    ("week", np.tile([0, 4, 24, 52], 25)), ("months", np.tile([0, 1, 3, 6, 12, 24], 20)),
    ("days_since_o1", _RNG.integers(0, 2000, 99)), ("Days since launch", np.arange(99)),
    ("start_date", _RNG.integers(43_000, 45_000, 99)),  # a spreadsheet's day count
    ("yearel", 1946 + 2 * _RNG.integers(0, 27, 300)), ("Jahr", np.arange(1950, 2021)),
    ("yr", np.tile([0, 1], 50)), ("Time", np.tile([0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 21], 9)),
    ("model year", 70 + _RNG.integers(0, 13, 300)), ("YrSold", _RNG.integers(2006, 2011, 300)),
    ("time (hours)", np.repeat(np.arange(24), 5)),
    ("year", 1950 + np.round(np.arange(120) / 12, 3)),
    ("weeks", np.tile(np.arange(20), 10)), ("days", np.arange(120)),
    ("months", np.repeat([0, 6, 12, 36], [100, 90, 70, 40])),
    ("Years", np.repeat(np.arange(1960, 2020), np.arange(60) // 3 + 1)),  # more and more units
    # numbered periods, places in the calendar, and the visits of a patient
    ("period_id", np.tile(np.arange(1, 9), 9)), ("time_id", np.tile(np.arange(1, 9), 9)),
    ("birth_month", _RNG.integers(1, 13, 200)), ("sales_month", np.tile(np.arange(1, 13), 9)),
    ("admission_day", _RNG.integers(1, 32, 300)), ("epi_week", _RNG.integers(40, 53, 200)),
    ("study_day", np.tile(np.arange(29), 5)), ("follow_up_month", np.tile([0, 3, 6, 12, 24], 40)),
    ("last_year", _RNG.integers(1990, 2011, 200)), ("births_year", _RNG.integers(1990, 2011, 200)),
    ("visit", np.tile(np.arange(1, 7), 20)), ("visit_number", np.tile(np.arange(1, 7), 20)),
    ("survey_round", _RNG.integers(5, 10, 300)), ("interview wave", _RNG.integers(3, 9, 300)),
    # professors asked in 1992, 1995 and 1999, written with two digits
    ("year", np.tile([92, 95, 99], 50)), ("birth_year", _RNG.choice([55, 58, 71, 74], 200)),
    # two waves of a survey under any name
    ("interview", np.tile([1992, 1993], 50)), ("sample", np.tile([1990, 2000, 2010], 50)),
    # written as one word, and words that change nothing about a time
    ("yearqtr", np.repeat(2001 + np.arange(60) / 4, 5)), ("monthidx", np.repeat(np.arange(60), 5)),
    ("monthindex", np.arange(540, 624)), ("mdate", np.repeat(np.arange(540, 624), 4)),
    ("timeperiod", np.tile(np.arange(1, 9), 9)), ("timestep", np.arange(99)),
    ("time_step", np.arange(99)), ("time_trend", np.arange(99)), ("time_elapsed", np.arange(99)),
    ("startyear", _RNG.integers(1990, 2011, 30)), ("yearfrac", 2005 + np.arange(84) / 12),
    ("dayofyear", np.arange(1, 366)), ("week_of_year", np.tile(np.arange(1, 53), 4)),
    ("monthcount", np.arange(1, 61)), ("day", _RNG.integers(1, 366, 200)),
    ("day_of_year", _RNG.integers(1, 366, 200)),
    # time before and after the start of a policy; a state without it is often -1000
    ("time_to_treat", np.tile(np.arange(-5, 6), 9)), ("eventtime", np.tile(np.arange(-5, 6), 9)),
    ("time_to_treatment", np.r_[np.tile(np.arange(-5, 6), 9), np.full(40, -1000)]),
    ("timeToTreat", np.tile(np.arange(-5, 6), 9)), ("rel_time", np.tile(np.arange(-5, 6), 9)),
    ("event_time", np.r_[np.tile(np.arange(-5, 6), 9), np.full(40, -1000)]),
    ("time2treat", np.tile(np.arange(-5, 6), 9)), ("months_to_reform", _RNG.integers(-40, 90, 99)),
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
    ("fy2020", np.arange(200) % 40), ("day_of_week", np.arange(200) % 7),
    ("t_stat", np.arange(200) % 9),
    ("YearsCode", np.arange(200) % 45), ("study time", 1 + np.arange(200) % 4),
    ("num_days", np.arange(200) % 30), ("time_to_event", np.arange(200) % 60),
    ("YearsSinceLastPromotion", np.arange(200) % 15), ("Day Mins", np.arange(200) % 90),
    ("hours_per_week", np.arange(200) % 60), ("reviews_per_month", np.arange(200) % 9),
    ("dep_time", _RNG.integers(500, 2359, 200)), ("YearsAtCompany", np.arange(200) % 40),
    # flags are answers, not two periods
    ("T", np.arange(200) % 2), ("part_time", np.arange(200) % 2),
    ("first_year", np.arange(200) % 2),
    ("season", np.arange(200) % 2), ("in_season", np.arange(200) % 2),
    # the values do not count: scores and money stay measurements under any name
    ("t", _RNG.lognormal(3, 1, 200)), ("weeks_z", _RNG.normal(size=200)),
    ("elo", _RNG.integers(1820, 2090, 200)), ("sqft", _RNG.integers(1800, 2100, 200)),
    # weeks worked in a year and years in a league: some lengths are common, others rare
    ("weeks", np.r_[np.zeros(300), np.full(200, 52), np.arange(53)]),
    ("years", _RNG.geometric(0.2, 300)),
    ("years", np.repeat(np.arange(1, 21), np.arange(40, 0, -2))),
    # something measured over a stretch of time, whatever the order of the words
    ("hours_last_week", _HOURS), ("hours_worked_last_week", _HOURS), ("hours_week", _HOURS),
    ("drinks_last_week", _RNG.poisson(3, 400)), ("visits_month", 1 + _RNG.poisson(2, 400)),
    ("smoked_past_month", _RNG.integers(0, 31, 400)), ("gpa_first_year", _GPA),
    ("income_last_year", _INCOME), ("income_month", _INCOME), ("salary_year", _INCOME),
    ("sales_month", _INCOME), ("cases_week", _RNG.poisson(9, 400)), ("goals_season", _GOALS),
    ("deaths_year", _RNG.poisson(40, 400)), ("rainfall_month", _RNG.gamma(2, 20, 400).round()),
    ("price_day", _RNG.normal(50, 9, 400).round()), ("age_month", np.tile(np.arange(72), 5)),
    ("energy_day", _RNG.normal(50, 9, 400).round()), ("patients_day", _RNG.poisson(30, 400)),
    ("score_after_week", _GOALS), ("pain_after_6_weeks", _RNG.integers(0, 11, 400)),
    ("weight_after_3_months", _RNG.normal(70, 9, 400).round()), ("sales_before_2000", _INCOME),
    ("earnings_year_before_training", _INCOME), ("num_week", _RNG.poisson(4, 400)),
    ("person_id", np.repeat(np.arange(1901, 2001), 4)), ("visit_id", np.arange(400)),
    ("visit", np.arange(200) % 2), ("calories", _RNG.integers(1900, 2036, 400)),
    ("calories", np.tile([1950, 2000], 50)),
    # one word that only looks like several, and lengths of time written as one word
    ("weekday", np.arange(200) % 7), ("today", np.arange(200) % 9), ("update", np.arange(200) % 9),
    ("mandate", np.arange(200) % 9), ("timetoevent", np.arange(200) % 60),
    ("noweeks", np.arange(200) % 30), ("weekend", np.arange(200) % 9),
    # how long something took: each time comes up as often as it likes
    ("elapsed_time", _RNG.poisson(25, 400)), ("time_elapsed", _RNG.integers(0, 61, 400)),
    # how long somebody waits for a treatment is never below 0, and an age is no event time
    ("time_to_treatment", np.arange(200) % 60), ("days_to_21", np.arange(-100, 100)),
    ("days_since_21st_birthday", np.arange(-100, 100)),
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


@pytest.mark.parametrize("stamps", ["MS", "ME", "15th", "twelfths"])
def test_a_month_begins_with_its_own_reading(stamps):
    """July 2012 is 2012.5 to whoever writes it as a number, but 1 July is 2012.4973 in a table.

    Taken literally, the reading of July lay before July. The last day of June does.
    """
    firsts = pd.Series(pd.date_range("2011-01-01", periods=24, freq="MS"))
    exact, twelfths = dates_to_decimal_years(firsts), 2011 + np.arange(24) / 12
    x = {"MS": exact, "ME": dates_to_decimal_years(firsts + pd.offsets.MonthEnd(1)),
         "15th": dates_to_decimal_years(firsts + pd.Timedelta(days=14)),
         "twelfths": twelfths.round(3)}[stamps]
    ways = [exact, twelfths, twelfths.round(4)] + [twelfths.round(2)] * (stamps == "MS")
    for named in ways:
        first = [int((x < date_in(x, date)).sum()) for date in named]
        assert first == list(range(24))


def test_other_dates_are_taken_as_they_are():
    months = dates_to_decimal_years(pd.Series(pd.date_range("2011-01-01", periods=24, freq="MS")))
    days = dates_to_decimal_years(pd.Series(pd.date_range("2011-01-01", periods=700)))
    weeks = days[::7]
    for x, date in ((months, "2012-07-20"), (days, "2012-07-02"), (weeks, "2012-07-02"),
                    (np.arange(2000.0, 2020.0), "2012-07-01"), (months[:1], "2012-07-02")):
        assert date_in(x, read_value(date)) == read_value(date)


@pytest.mark.parametrize("dates, step", [
    ("MS", 1 / 12), ("ME", 1 / 12), ("QS", 1 / 4), ("W", 7 / 365.2425), ("D", 1 / 365.2425),
    ("MS with a gap", 1 / 12), (2, 1 / 12), (3, 1 / 12),
])
def test_what_grows_every_month_grows_evenly_along_even_dates(dates, step):
    """February is short and 2012 a leap year, so equal steps are unequal as decimal years.

    Twelfths of a year may have few digits. 2012.08 is 30 January, and means February."""
    if isinstance(dates, int):
        x, count = (2011 + np.arange(70) / 12).round(dates), np.arange(70)
    else:
        stamps = pd.Series(pd.date_range("2011-01-01", periods=70, freq=dates.split()[0]))
        count = np.delete(np.arange(70), 20) if "gap" in dates else np.arange(70)
        x = dates_to_decimal_years(stamps[count].reset_index(drop=True))
    shuffled = np.random.default_rng(0).permutation(np.r_[x, x])  # some dates come twice
    even = even_dates(shuffled)
    at = np.searchsorted(x, shuffled)
    np.testing.assert_allclose(even - even.min(), count[at] * step, atol=1e-9)


_MONTHS = pd.Series(pd.date_range("2018-03-01", periods=30, freq="MS").repeat(4))


@pytest.mark.parametrize("spell", [
    lambda m: m, lambda m: m.dt.tz_localize("UTC"), lambda m: m.dt.date,
    lambda m: m.dt.strftime("%Y-%m-%d"), lambda m: m.dt.strftime("%Y-%m"),
    lambda m: m.dt.strftime("%Y-%m-%dT%H:%M:%SZ"), lambda m: m.dt.strftime("%B %Y"),
    lambda m: m.dt.strftime("%b-%Y"), lambda m: m.dt.strftime("%m/%Y"),
    lambda m: m.dt.strftime("%d.%m.%Y"), lambda m: m.dt.strftime("%d/%m/%Y"),
    lambda m: m.dt.strftime("%m/%d/%Y"), lambda m: m.dt.strftime("%a %b %d %Y"),
    lambda m: m.dt.strftime("%YM%m"), lambda m: m.dt.strftime("%Y:%m"),
    # SAS
    lambda m: m.dt.strftime("%d%b%Y").str.upper(), lambda m: m.dt.strftime("%d%b%Y:%H:%M:%S"),
    lambda m: m.dt.strftime("%b%Y").str.upper(), lambda m: m.dt.strftime("%Y %b").str.upper(),
    lambda m: m.dt.strftime("%b%y").str.upper(), lambda m: m.dt.strftime("%b %y"),
    lambda m: m.dt.strftime("%m.%Y"), lambda m: m.dt.strftime("%m.%Y").astype(float),
    lambda m: m.dt.strftime("%B 1st, %Y"), lambda m: m.dt.strftime("%Y\u5e74%m\u6708%d\u65e5"),
    lambda m: m.dt.year * 100 + m.dt.month, lambda m: (m.dt.year * 100 + m.dt.month).astype(str),
    lambda m: m.dt.year * 10_000 + m.dt.month * 100 + m.dt.day,
])
def test_every_spelling_of_a_month_is_the_same_clock_everywhere(spell):
    df = pd.DataFrame({"when": spell(_MONTHS), "y": np.arange(120.0)})
    out, read_as = typed_frame(df)
    want = dates_to_decimal_years(_MONTHS)
    np.testing.assert_allclose(out["when"], want, atol=1e-9)
    assert read_as == {"when": "date"}
    assert next(c for c in profile(df).columns if c.name == "when").is_time_like
    clock = build_table(df)["when"]
    assert (clock.kind, clock.transform) == ("time", "date")
    np.testing.assert_allclose(clock.values, want, atol=1e-9)


def _days_since(origin):
    return lambda m: (m - pd.Timestamp(origin)).dt.days


@pytest.mark.parametrize("name, spell", [
    ("when", _days_since("1960-01-01")), ("when", _days_since("1970-01-01")),  # Stata, R
    ("when", _days_since("1899-12-30")),  # Excel
    ("when", lambda m: m.dt.year + m.dt.month / 100), ("when", lambda m: m.dt.strftime("%b-%y")),
    ("when", lambda m: m.dt.strftime("%b '%y")),
    ("sold_date", lambda m: m.dt.strftime("%-m%d%y").astype(int)),
    ("timestamp", lambda m: (m - pd.Timestamp("1970-01-01")).dt.total_seconds()),
    ("created", lambda m: (m - pd.Timestamp("1970-01-01")).dt.total_seconds() * 1000),
], ids=["1960", "1970", "1900", "2018.03", "Mar-18", "Mar '18", "30118", "seconds", "milliseconds"])
def test_dates_written_as_numbers_by_other_programs(name, spell):
    df = pd.DataFrame({name: spell(_MONTHS), "y": np.arange(120.0)})
    clock = build_table(df)[name]
    assert (clock.kind, clock.transform) == ("time", "date")
    np.testing.assert_allclose(clock.values, dates_to_decimal_years(_MONTHS), atol=1e-9)
    np.testing.assert_allclose(typed_frame(df)[0][name], clock.values)


def test_a_day_without_a_year_is_no_month_of_a_year():
    """"Mar 18" is a month of 2018 only where 18, 19 and 20 come with many months each."""
    days = pd.Series(pd.date_range("2018-01-01", periods=300, freq="D")).dt.strftime("%b %d")
    assert typed_frame(pd.DataFrame({"day": days, "party": days.str[:4] + "14"}))[1] == {}
    weeks = pd.DataFrame({"week": [f"Week {i}" for i in range(100, 160)]})  # none of 2000 to 2059
    assert typed_frame(weeks)[0]["week"].tolist() == list(range(100, 160))


def test_numbers_that_are_no_dates_stay_numbers():
    rng = np.random.default_rng(3)
    df = pd.DataFrame({"zip": rng.integers(10101, 10130, 90), "price": rng.uniform(1, 9, 90),
                       "revenue": rng.integers(1_500_000_000, 1_700_000_000, 90),
                       "steps": np.arange(90) * 30, "wage": 1800 + rng.integers(1, 99, 90) / 100,
                       "rate": np.arange(90) % 12 + 1.2,
                       "race": [f"Marathon{i}" for i in range(1930, 2020)],
                       "weight": 1800 + np.arange(90) // 9 + (np.arange(90) % 9 + 1) / 10})
    assert not [v.key for v in build_table(df).of_kind("time")]
    days = pd.DataFrame({"date": np.arange(10775, 11075), "y": 1.0})  # 10775 is no 7 January 1975
    assert build_table(days)["date"].transform == "identity"


@pytest.mark.parametrize("spell, start", [
    ("{q}Q{s}", "Q"), ("{q}Q{y}", "Q"), ("Q{q} '{s}", "Q"), ("{y}H{h}", "H"), ("H{h} {y}", "H"),
    ("{h}H{s}", "H"), ("FY{y}", "Y"), ("FY{s}", "Y"), ("{y}/{t}", "Y"), ("{y}-{t}", "Y"),
    ("{y}–{z}", "Y"), ("{season} {y}", "Q"), ("{y} {season}", "Q"), ("{y}:{q}", "Q"),
    ("Q{q}, {y}", "Q"), ("Quarter {q} {y}", "Q"), ("{y} quarter {q}", "Q"), ("AY {y}-{t}", "Y")])
def test_quarters_half_years_and_seasons_begin_with_their_first_day(spell, start):
    cells = [spell.format(y=m.year, s=f"{m.year % 100:02d}", q=m.quarter, h=1 + (m.month > 6),
                          t=f"{m.year % 100 + 1:02d}", z=m.year + 1,
                          season=["Winter", "spring", "Summer", "Fall"][m.quarter - 1])
             for m in _MONTHS]
    month = {"Q": 3 * (_MONTHS.dt.quarter - 1) + 1, "H": 1 + 6 * (_MONTHS.dt.month > 6), "Y": 1}[
        start
    ]
    want = pd.to_datetime(pd.DataFrame({"year": _MONTHS.dt.year, "month": month, "day": 1}))
    clock = build_table(pd.DataFrame({"when": cells, "y": np.arange(120.0)}))["when"]
    np.testing.assert_allclose(clock.values, dates_to_decimal_years(want))
    assert clock.show(clock.values[0]) == ("2018" if start == "Y" else "Jan 2018")


@pytest.mark.parametrize("name, letter, base, most", [
    ("yearqtr", "Q", 10, 4), ("year_quarter", "Q", 10, 4), ("yearweek", "W", 100, 52)])
def test_a_year_and_its_quarter_or_week_in_one_number(name, letter, base, most):
    """20184 is the last quarter of 2018 where the name says quarter, 201852 its last week."""
    parts = [(y, k) for y in range(2015, 2020) for k in range(1, most + 1)] * 4
    codes, texts = [y * base + k for y, k in parts], [f"{y}{letter}{k}" for y, k in parts]
    read, want = (typed_frame(pd.DataFrame({name: c}))[0][name] for c in (codes, texts))
    np.testing.assert_allclose(read, want)
    assert is_calendar_counter(name, read.to_numpy())
    assert "date" not in typed_frame(pd.DataFrame({"revenue": codes}))[1].values()
    if letter == "Q":  # 2018.4, under any name
        read = typed_frame(pd.DataFrame({"x": np.array(codes) / 10}))[0]["x"]
        np.testing.assert_allclose(read, want)


def test_weeks_of_a_year_and_months_with_a_common_beginning():
    weeks = pd.Series(pd.date_range("2019-01-07", periods=60, freq="7D"))
    iso = weeks.dt.isocalendar()
    for spell in ("{}-W{:02d}", "{}w{}"):
        s = pd.Series([spell.format(y, w) for y, w in zip(iso.year, iso.week)])
        np.testing.assert_allclose(
            typed_frame(pd.DataFrame({"w": s}))[0]["w"], dates_to_decimal_years(weeks)
        )
    november = pd.Series(["2010-11", "2010-12", "2011-01"] * 20)  # months, not seasons
    assert typed_frame(pd.DataFrame({"m": november}))[0]["m"][0] == read_value("2010-11-01")


@pytest.mark.parametrize("cells, years", [
    (["2001-2003", "2004-2006", "2007-2009"], [2001, 2004, 2007]),
    (["1981–1984", "1989–1993", "1994–1998"], [1981, 1989, 1994]),
    (["2010-3344", "2010-3345", "2011-3346"], None),
    (["1000-1999", "2000-2999", "3000-3999"], None)])
def test_periods_of_several_years_begin_with_their_first_year(cells, years):
    read = typed_frame(pd.DataFrame({"period": cells * 20}))[0]["period"]
    assert read[:3].tolist() == (cells if years is None else years)


@pytest.mark.parametrize("spell", ["{y}Q{q}", "{y}-Q{q}", "Q{q} {y}", "Q{q}-{y}", "Q{q}/{y}"])
def test_quarters_are_read_in_both_orders(spell):
    s = pd.Series([spell.format(y=m.year, q=m.quarter) for m in _MONTHS])
    start = pd.Series(pd.PeriodIndex(_MONTHS, freq="Q").start_time)
    np.testing.assert_allclose(
        typed_frame(pd.DataFrame({"q": s}))[0]["q"], dates_to_decimal_years(start)
    )


def test_one_column_has_one_order_of_day_and_month():
    """13/05 can only have the day first, so 04/05 in the same column is 4 May."""
    may = pd.Series(pd.to_datetime(["2023-05-04", "2023-05-13", "2023-05-25", "2023-06-05"]))
    for fmt in ("%d/%m/%Y", "%d-%m-%Y", "%d.%m.%y", "%m/%d/%Y"):
        out, _ = typed_frame(pd.DataFrame({"d": may.dt.strftime(fmt)}))
        np.testing.assert_allclose(out["d"], dates_to_decimal_years(may), err_msg=fmt)


def test_numbers_that_only_resemble_months_stay_numbers():
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {
            "rent": rng.integers(190_000, 210_000, 60),
            "city_code": 100 * rng.integers(1901, 2099, 60),
            "odds": rng.choice(["1/2", "3/4", "5/6"], 60),
            "sizes": rng.choice(["1-5", "6-10"], 60),
        }
    )
    df["wage"] = np.round(rng.uniform(1850, 2010, 60), 1)  # 1850.5 is no May 1850
    df["price"] = [f"{x:.1f}" for x in df["wage"]]
    out, read_as = typed_frame(df)
    pd.testing.assert_frame_equal(out[list(df.columns)[:-1]], df[list(df.columns)[:-1]])
    assert read_as == {"price": "number"} and (out["price"] == df["wage"]).all()
    assert not [v.key for v in build_table(df).of_kind("time")]


def test_commas_are_thousands_or_decimals():
    df = pd.DataFrame(
        {
            "us": ["$1,200.50", "-3,400", "12", "1,234,567"],
            "lakh": ["1,00,000", "12,34,567", "7", "80"],
            "eu": ["12,5", "7,25", "100,0", "3"],
            "share": ["12%", "7.5%", None, "100 %"],
        }
    )
    out, _ = typed_frame(df)
    assert out["us"].tolist() == [1200.5, -3400, 12, 1234567]
    assert out["lakh"].tolist() == [100000, 1234567, 7, 80]
    assert out["eu"].tolist() == [12.5, 7.25, 100, 3]
    assert out["share"].tolist()[:2] == [12, 7.5] and out["share"].isna().tolist() == [
        False,
        False,
        True,
        False,
    ]


@pytest.mark.parametrize("texts,numbers", [
    (["(1,200)", "3,400", "\u22125"], [-1200, 3400, -5]),
    (["1 200", "12 000 000", "7,5"], [1200, 12e6, 7.5]), (["1\u202f200", "80,25"], [1200, 80.25]),
    (["1'200.50", "3\u2019000"], [1200.5, 3000]), (["1.200 €", "12,50 €"], [1200, 12.5]),
    (["USD 1,200", "USD 3"], [1200, 3]), (["36 months", "60 months", "1 month"], [36, 60, 1]),
    (["12.5kg", "80 kg", "7"], [12.5, 80, 7]), (["€110.5M", "€500K", "0"], [110.5e6, 5e5, 0]),
    (["1.2 million", "3 thousand"], [1.2e6, 3000]), (["<5", "85+", "7"], [5, 85, 7]),
    (["10,000+", "500+", "1,000,000+"], [1e4, 500, 1e6]), (["1.2e5", "3E-2"], [1.2e5, 0.03]),
    (["12.3[1]", "1,200 [note 2]", "5"], [12.3, 1200, 5]), (["\u20135.5", "3"], [-5.5, 3]),
    (["12.3 (e)", "(7) (p)", "5*", "6 ***", "8\u2020"], [12.3, -7, 5, 6, 8]),
    (["2019 (est.)", "2018", "2017 (P)"], [2019, 2018, 2017]),
    (["14:35", "8:05", "0:30"], [14.583333, 8.083333, 0.5]),
    (["2:35 PM", "12:05 a.m.", "12:30 pm"], [14.583333, 0.083333, 12.5]),
    (["3:59:58", "59:58", "4:00:03.6"], [3.999444, 0.999444, 4.001]),
    (["0 days 03:00:00", "1 days 02:30:00"], [3, 26.5])])
def test_numbers_are_read_with_their_units_and_signs(texts, numbers):
    x = parse_numbers(pd.Series(texts, dtype=object))
    np.testing.assert_allclose(x, numbers, rtol=1e-5)


@pytest.mark.parametrize("texts", [
    ["10-19", "20-29", "30-39"], ["<50", "50+"], ["1/2", "3/4"], ["5 km", "300 miles"],
    ["15B", "3A", "12C"],
    ["25:23", "17:25"], ["16:9", "4:3"], ["5 (km)", "3 (mi)"], ["030 555 1234", "030 555 9876"],
    ["10.0.0.1", "10.0.0.2"], ["B12", "B7"],
    ["12 High Street", "7 Low Road"], ["1st", "2nd", "3rd"], ["1,2,3", "4,5"]])
def test_texts_that_only_begin_with_a_number_stay_texts(texts):
    assert parse_numbers(pd.Series(texts)) is None


def test_a_rule_can_start_at_a_time_of_day():
    """No alcohol is sold from 22:00 on. When the police was called was a text without a use."""
    rng = np.random.default_rng(1)
    minute = rng.integers(18 * 60, 24 * 60, 900)
    ban = minute >= 22 * 60
    df = pd.DataFrame({"called": [f"{m // 60}:{m % 60:02d}" for m in minute], "ban": ban * 1,
                       "injured": (10 - 3 * ban + rng.normal(0, 2, 900)).round(1)})
    assert typed_frame(df)[1] == {"called": f"number ({df['called'][0]} is {minute[0] / 60:.4g})"}
    r = run_family(df, "rdd")
    assert r.status == "credible" and "at called = 22" in r.reason, r.reason
    assert read_value("22:00") == 22


@pytest.mark.parametrize("mark", ["..", ":", ".", "-", "\u2013", "*", "n.a.", "N.A.", "missing",
                                  "#DIV/0!", "unknown"])
def test_marks_for_no_value_do_not_hide_numbers_or_dates(mark):
    """World Bank, Eurostat and FRED tables mark gaps, which made every column a text."""
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {
            "gdp": [f"{v:,.1f}" for v in rng.uniform(100, 9000, 300)],
            "ended": pd.date_range("2001-01-31", periods=300, freq="ME").strftime("%d.%m.%Y"),
            "tier": np.tile(["gold", "tin", "lead"], 100),
        }
    ).astype(object)
    gap = rng.random(300) < 0.3
    whole, _ = typed_frame(df)
    df.loc[gap, ["gdp", "ended"]] = mark
    out, read_as = typed_frame(df)
    for c in ("gdp", "ended"):
        assert out[c].isna().to_numpy().tolist() == gap.tolist()
        np.testing.assert_array_equal(out[c][~gap], whole[c][~gap])
    assert read_as == {"gdp": "number", "ended": "date", f"{mark!r} in gdp or ended": "missing"}
    kinds = {v.key: v.kind for v in build_table(df).variables}
    assert (kinds["gdp"], kinds["ended"], kinds["gdp is reported"]) == ("numeric", "time", "binary")


def _whole(low, high, n=600, digits=0, seed=0):
    return np.round(np.random.default_rng(seed).uniform(low, high, n), digits)


@pytest.mark.parametrize("name, answers, codes", [
    ("wage", _whole(10, 40, digits=2), [-999]), ("wage", _whole(3, 40, digits=2), [-9, -8]),
    ("wage", np.append(_whole(3, 40, digits=2), [0] * 90), [-1]),
    ("income", _whole(0, 200_000, digits=-3), [-1, -2, -4, -5]),
    ("income", _whole(0, 60_000, digits=-2), [99_998, 99_999]),
    ("change", _whole(-50, 80), [-999]), ("score", _whole(0, 100), [-1]),
    ("schooling", _whole(0, 20), [97, 98, 99]), ("weight", _whole(80, 400), [7777, 9999]),
    ("wind", _whole(0, 60, digits=1), [999.9]), ("rain", _whole(0, 9, digits=2), [99.99]),
    ("treated", _whole(0, 1), [9]), ("works", _whole(0, 1), [-5, -4, -2, -1]),
    ("smokes", _whole(1, 2), [7, 9]), ("lives", _whole(1, 2), [6, 7, 8]),
    ("voted", _whole(1, 2), [-1]), ("trusts", _whole(1, 4), [-2, -1]),
    ("agrees", _whole(1, 5), [8, 9]), ("agrees", _whole(1, 5), [7, 8, 9]),
    ("agrees", _whole(1, 5), [-9, -8]), ("likes", _whole(1, 7), [-9, -8, -1]),
    ("trust", _whole(0, 10), [77, 88, 99]), ("trust", _whole(0, 10), [-5]),
    ("year", _whole(1990, 2020), [9999]), ("year", _whole(1990, 2020), [-9]),
    ("week", _whole(0, 12), [99]),
    ("closed", np.resize([20150131, 20150210, 20160305], 600), [99991231])])
def test_numbers_that_mean_no_answer_are_missing(name, answers, codes):
    """Surveys write -999, 99 or 9 for "no answer". As an outcome 6% of such rows hid an effect
    of one standard deviation, and as a running variable they hid the cutoff."""
    x = answers.copy()
    x[::17] = np.resize(codes, x[::17].size)
    out, read_as = typed_frame(pd.DataFrame({name: x}))
    gone = np.zeros(x.size, dtype=bool)
    gone[::17] = True
    np.testing.assert_array_equal(out[name].isna(), gone)
    assert {f"'{c}' in {name}" for c in codes[:3]} <= {
        how for how, what in read_as.items() if what == "missing"}
    assert typed_frame(out)[1] == {}
    kinds = [v.key for v in build_table(pd.DataFrame({name: x})).variables]
    assert f"{name} is reported" in kinds
    mixed = pd.Series(x).astype(str)
    mixed[1::17] = ".."  # one mark makes the whole column a text
    gone[1::17] = True
    out, _ = typed_frame(pd.DataFrame({name: mixed}))
    np.testing.assert_array_equal(out[name].isna(), gone)


@pytest.mark.parametrize("never", ["9999-12-31", "0001-01-01", "1900-01-01", "1970-01-01",
                                   "2099-12-31"])
@pytest.mark.parametrize("stamps", [True, False])
def test_a_date_that_means_never_is_missing(never, stamps):
    """Databases write 9999-12-31 for a contract without an end. It made a clock to the year
    10,000."""
    ended = pd.Series(pd.date_range("2001-01-01", periods=300, freq="20D").strftime("%Y-%m-%d"))
    ended[::7] = never
    if stamps:
        ended = pd.to_datetime(ended, format="%Y-%m-%d")
    df = pd.DataFrame({"ended": ended, "y": np.arange(300.0)})
    out, read_as = typed_frame(df)
    assert out["ended"].isna().tolist() == (np.arange(300) % 7 == 0).tolist()
    assert read_as == {"ended": "date", f"'{never.lstrip('0' * stamps)}' in ended": "missing"}
    assert next(c for c in profile(df).columns if c.name == "ended").is_time_like
    born = pd.DataFrame(
        {"born": pd.date_range("1900-01-01", "1999-12-31", periods=300).normalize()}
    )
    assert typed_frame(born)[0]["born"].notna().all()  # some people were born on that day


@pytest.mark.parametrize("form, never", [
    ("%Y-%m-%d", "0000-00-00"), ("%Y-%m-%d %H:%M:%S", "0000-00-00 00:00:00"), ("%d.%m.%Y", "0"),
    ("%Y%m", 0), ("%Y%m%d", 0)])
def test_a_date_of_zeros_is_no_date(form, never):
    """MySQL writes 0000-00-00 for no date, others 0. In a third of the rows it made the date at
    which a law starts in each state a text, or a number like 200,707, and no policy was found."""
    rng = np.random.default_rng(0)
    u, t = np.divmod(np.arange(24 * 36), 36)
    month = pd.Series(pd.date_range("2006-01-01", periods=36, freq="MS"))
    start = month[12 + u % 3 * 4].dt.strftime(form)
    law = (u < 16) & (t >= 12 + u % 3 * 4)
    df = pd.DataFrame({"state": [f"s{i}" for i in u], "month": month[t].dt.strftime("%Y-%m").array,
                       "law_from": np.where(u < 16, start, str(never)),
                       "sales": rng.normal(size=24)[u] + law + 0.7 * rng.normal(size=u.size)})
    if isinstance(never, int):
        df["law_from"] = df["law_from"].astype(int)
    out, read_as = typed_frame(df)
    assert read_as["law_from"] == "date" and read_as[f"'{never}' in law_from"] == "missing"
    np.testing.assert_array_equal(out["law_from = reached"], law)
    r = run_family(df, "did")
    assert r.status == "credible" and abs(r.key_numbers["effect"] - 1) < 0.3, r.reason


@pytest.mark.parametrize("family, column", [("did", "income"), ("rdd", "income"), ("rdd", "score")])
def test_an_effect_is_found_beside_numbers_that_mean_no_answer(family, column):
    """With -999 in 6% of the rows "no outcome clearly moved" at a rule that adds 1.5 standard
    deviations, and a cutoff was "described as well by a steep smooth curve"."""
    rng = np.random.default_rng(0)
    if family == "did":
        u, t = np.divmod(np.arange(480), 16)
        on = (u < 10) & (t >= 8)
        df = pd.DataFrame({"state": [f"s{i}" for i in u], "year": 2000 + t})
    else:
        df = pd.DataFrame({"score": rng.uniform(0, 100, 600).round(1)})
        on = df["score"] >= 60
    df = df.assign(law=on * 1, income=(400 + 40 * (1.5 * on + rng.normal(size=len(df)))).round())
    df.loc[rng.random(len(df)) < 0.06, column] = -999
    r = run_family(df, family)
    assert r.status == "credible"
    assert r.key_numbers["effect"] == pytest.approx(60, abs=25)


@pytest.mark.parametrize("name, values, often", [
    ("age", range(18, 100), 7), ("points", range(101), 6), ("rooms", range(1, 10), 60),
    ("hours", [*range(61), 99], 9), ("price", [*range(1, 301), 999], 3),
    ("price", [*np.arange(5, 40, 0.07), 99.99], 3), ("profit", [*range(-50, 500, 3), -99], 3),
    ("goals", range(-3, 6), 60), ("side", [-1, 1], 300), ("leaning", [-2, -1, 1, 2], 150),
    ("leaning", [-2, -1, 1, 2], [20, 40, 200, 180]), ("trend", [-1, 0, 1], [500, 90, 10]),
    ("celsius", range(-9, 30), 15), ("celsius", range(-9, 2), 50), ("tilt", [-2, 0, 2], 90),
    ("angle", [-5, 0, 5, 10], 90), ("degrees", [-5, 0, 10, 20], 90), ("dose", [0, 1, 3, 9], 90),
    ("change", [-4, -1, 0, 1], [2, 9, 60, 30]), ("change", [-8, -5, -3, *range(15, 400, 11)], 1),
    ("change", [-66, *range(3, 900)], 1), ("change", range(-2, 4), 90),
    ("change", [*range(-9, 3), 14], [90] * 9 + [40, 9, 9, 9]),
    ("margin", [*range(-9, 0), *range(1, 31)], 9), ("delay", range(-9, 60), 9),
    ("week", [0, 1, 2, 4, 8], 90), ("event_time", range(-9, 10), [90] * 9 + [9] * 10),
    ("store", [*range(1, 10), 99], 60), ("grade", [4, 5, 9], 200), ("never", [0, 99], 300)])
def test_numbers_that_only_look_like_no_answer_stay(name, values, often):
    x = np.random.default_rng(0).permutation(np.repeat(np.array(values, dtype=float), often))
    out, read_as = typed_frame(pd.DataFrame({name: x}))
    assert out[name].notna().all() and "missing" not in read_as.values()


def test_a_home_of_eight_people_is_an_answer():
    """Nobody lives in a home of six or seven, but all eight rows of the last one are one home."""
    sizes = np.repeat([1, 2, 3, 4, 5, 8], [9, 30, 24, 20, 12, 1])
    people = np.concatenate([[k] * k for k in np.random.default_rng(0).permutation(sizes)])
    assert typed_frame(pd.DataFrame({"persons": people}))[0]["persons"].notna().all()


def test_a_word_in_capitals_or_with_a_blank_is_the_same_word():
    """People spell a state in several ways. Each was a state of its own."""
    n = np.arange(420)
    state = pd.Series(np.array(["Ohio", "New York", "Utah", "Iowa"])[n % 4])
    spelled = state.where(n % 3 > 0, state.str.upper()).where(n % 5 > 0, state + " ")
    spelled = spelled.where(n % 7 > 0, state.str.replace(" ", "  "))
    df = pd.DataFrame({"state": spelled, "gene": np.array(["AA", "Aa", "aa"])[n % 3], "y": n / 7})
    out, read_as = typed_frame(df)
    assert out["state"].tolist() == state.tolist()
    assert read_as == {
        "state": "text ('IOWA' is Iowa, 'NEW YORK' is New York, 'OHIO' is Ohio, ...)"}
    assert typed_frame(out)[1] == {}
    levels = {"state = Iowa", "state = New York", "state = Ohio", "state = Utah",
              "gene = AA", "gene = Aa", "gene = aa"}  # three genotypes
    assert levels == {c for c in out if " = " in c}
    assert levels == {v.key for v in build_table(df).variables if " = " in v.key}


@pytest.mark.parametrize("role", ["treatment", "forcing"])
def test_a_column_may_be_called_self(role):
    """Surveys call it "self" whether somebody works for himself, 1 or 2. The table could not be
    read: "DataFrame.assign() got multiple values for argument 'self'"."""
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"self": rng.integers(1, 3 if role == "treatment" else 30, 300),
                       "score": rng.integers(0, 50, 300), "new": rng.integers(0, 2, 300)})
    frame = typed_frame(df)[0]
    build_table(df)
    treatment, x = ("self", "score") if role == "treatment" else ("new", "self")
    data = Dataset(frame, DatasetSpec(treatment=treatment, covariates=[], forcing=[x]))
    drawn = data.spread_ties(rng).with_treatment(1.0 * (rng.random(300) < 0.5))
    assert set(drawn.T) == {0, 1} and drawn.Z.shape == (300, 1)


def test_growth_from_zero_is_a_gap():
    """pandas writes inf for it. One such year turned sixty prices that only drift, one draw of an
    instrument, into sixty draws."""
    growth = np.r_[np.inf, -np.inf, np.linspace(-3, 3, 40)]
    df, read_as = typed_frame(pd.DataFrame({"growth": growth, "firm": np.arange(42)}))
    assert np.isnan(df.growth[:2]).all() and (df.growth[2:] == growth[2:]).all()
    assert read_as == {"'inf' in growth": "missing", "'-inf' in growth": "missing"}


def test_words_beside_few_numbers_are_answers():
    """Somebody who never drinks does so on 0 days, and three ages are groups like "older"."""
    n = np.arange(120) % 4
    for cells in (["never", "1", "2", "3"], ["2019", "2020", "older", "newer"],
                  ["baseline", "2005", "2007", "2009"]):
        df = pd.DataFrame({"x": np.array(cells)[n]})
        out, read_as = typed_frame(df)
        assert read_as == {} and list(out["x"]) == list(df["x"])


def test_signs_and_words_that_are_answers_stay():
    n = np.arange(120)
    df = pd.DataFrame(
        {
            "test": np.where(n % 2, "+", "-"),
            "stars": np.array(["*", "**", "***"])[n % 3],
            "law": np.where(n % 3, "yes", "-"),
            "tooth": np.where(n % 2, "present", "missing"),
            "grade": np.array(["1", "2", "3", "other"])[n % 4],
        }
    )
    out, _ = typed_frame(df)
    for column, level in [
        ("test", "+"),
        ("stars", "**"),
        ("law", "yes"),
        ("tooth", "missing"),
        ("grade", "other"),
    ]:
        flags = [c for c in out if c.startswith(f"{column} = ")]
        assert flags and out[flags].notna().all(axis=None), column
        assert column == "test" or f"{column} = {level}" in out or len(flags) == 1


def test_columns_of_every_kind_are_read():
    """Tables from Parquet files, SQL or Python code hold more than numbers and texts."""
    n = 60
    day = pd.date_range("2001-01-01", periods=n, freq="MS")
    df = pd.DataFrame({
        0: pd.Categorical(np.tile([1, 2, 3], 20)), "size": pd.cut(np.arange(n) % 9, [-1, 2, 5, 8]),
        "month": day.to_period("M"), "stay": pd.to_timedelta(np.arange(n) % 14, unit="D"),
        "born": [d.date() for d in day], "tags": ["", *([i % 2] for i in range(1, n))],
        "paid": [Decimal("12.50") + i for i in range(n)], "none": [None] * n,
        "flag": pd.array([True, False, None] * 20, dtype="boolean")}, index=[7] * n)
    df.insert(1, "x", np.arange(n) / 7)
    df.insert(2, "x", np.arange(n) * 7 % 11 / 9, allow_duplicates=True)
    out, read_as = typed_frame(df)
    assert {"0", "x", "x.1", "size = (2, 5]", "tags = [0]"} <= set(out)
    assert (
        read_as | {"month": "date", "born": "date", "paid": "number", "flag": "yes/no"} == read_as
    )
    assert out["stay"].tolist()[:3] == [0, 1, 2] and out["month"].iloc[12] == 2002
    kinds = {v.key: v.kind for v in build_table(df).variables}
    assert (kinds["month"], kinds["stay"], kinds["x.1"]) == ("time", "numeric", "numeric")
    assert {"x", "x.1", "stay", "paid"} <= set(profile(df).forcing_candidates)
    for rows in (0, 1, 2):
        assert profile(df.iloc[:rows]).n_rows == rows


@pytest.mark.parametrize("later, names", [
    (True, ["post", "After", "after_2010", "post2008", "Post-treatment", "post_reform", "follow_up",
            "FollowUp", "endline", "pre_post", "prepost", "wave", "period", "wave_2", "year2"]),
    (False, ["pre", "before", "baseline", "pre_period", "PreTreatment", "before_2010", "wave_1"]),
    (None, ["part_time", "full_time", "first_time_buyer", "year_round", "after_school", "T",
            "visit", "post_office", "after_tax", "post_menopausal", "treated_post", "treat_after",
            "prior", "baseline_smoker", "follow_rules", "first_year", "sometimes", "member"])])
def test_a_yes_no_column_that_tells_two_periods_apart(later, names):
    """Women in part-time jobs earn less: "a drop in wage for female with part_time" was a
    comparison over time. And with pre_post = 1 afterwards a gain was told as a drop."""
    assert [name for name in names if one_is_later(name) is not later] == []


@pytest.mark.parametrize(
    "name, cells, numbers",
    [
        ("wave", ["Wave 1", "Wave 2", "Wave 3"], [1, 2, 3]),
        ("time", ["T0", "T1"], [0, 1]),
        ("visit", ["Baseline", "Week 4", "Week 12"], [0, 4, 12]),
        ("month", ["M01", "M02", "M12"], [1, 2, 12]),
        ("time", ["baseline", "6 months", "12 months"], [0, 6, 12]),
        ("period", ["period 1", None, "period 2"], [1, np.nan, 2]),
        ("month", ["January", "february", "March", "October"], [1, 2, 3, 10]),
        ("Month", ["Jan", "Sept", "Dec"], [1, 9, 12]),
        ("month", ["May", "Oct."], [5, 10]),
        ("round", ["3rd round", "1st round", "2nd round"], [3, 1, 2]),
        ("survey_round", ["Baseline", "Midline", "Endline"], [0, 1, 2]),
        ("time", ["Pre", "Post", "Follow-up"], [0, 1, 2]),
        ("visit", ["baseline", "follow-up 1", "Follow up 2"], [0, 1, 2]),
        ("visit", ["Baseline", "3", "6", "12"], [0, 3, 6, 12]),
        ("week", ["Week -4", "Week 0", "Week 4"], [-4, 0, 4]),
        ("time", ["T-1", "T0", "T+1"], [-1, 0, 1]),
        ("time", ["-6 months", "baseline", "6 months"], [-6, 0, 6]),
        ("wave", ["wave-1", "wave-2", "wave-3"], [1, 2, 3]),
        ("wave", ["wave - 1", "wave - 2"], [1, 2]),
    ],
)
def test_numbered_periods_are_a_clock(name, cells, numbers):
    """Surveys and trials write "Wave 2", "Week 12" or "March": the column was a category, so
    nobody was seen to be followed over time."""
    n = len(cells)
    df = pd.DataFrame({"person": np.repeat(np.arange(40), n), name: cells * 40,
                       "y": np.random.default_rng(0).normal(size=40 * n)})
    out, read_as = typed_frame(df)
    np.testing.assert_array_equal(out[name][:n], numbers)
    words = ", ".join(f"{c} is {k}" for c, k in zip(cells, numbers, strict=True)
                      if c and not any(map(str.isdigit, c)))
    assert read_as == {name: f"number ({words})" if words else "number"}
    assert typed_frame(out)[1] == {}
    p = profile(df)
    assert p.panel_candidates == [("person", name)] and not p.level_candidates
    assert build_table(df).panel is not None or len({*filter(None, cells)}) == 2


@pytest.mark.parametrize("name, follow", [("visit", "Week {}"), ("visit", "{}"), ("year", "{}")])
def test_the_first_of_many_periods_is_no_missing_value(name, follow):
    """Next to more than five visits "Baseline" counted as a word for "no value", and all that
    was measured before the treatment was lost. Beside the years 2001 to 2012 it is none."""
    first = 2000 if name == "year" else 0
    cells = ["Screening", "Baseline", *(follow.format(first + k) for k in range(1, 13))]
    df = pd.DataFrame({name: cells * 20, "y": np.arange(280.0)})
    out, read_as = typed_frame(df)
    want = [np.nan, np.nan if first else 0, *range(first + 1, first + 13)]
    np.testing.assert_array_equal(out[name][:14], want)
    assert read_as.get(f"'Screening' in {name}") == "missing"
    assert (f"'Baseline' in {name}" in read_as) is bool(first)
    np.testing.assert_array_equal(build_table(df)[name].values[:14], want)


@pytest.mark.parametrize("name, cells", [
    ("round", ["baseline", "endline", "follow-up 1"]), ("visit", ["May", "5", "6"]),
    ("arm", ["T1", "T2", "T3"]), ("visit", ["Room 1", "Room 2", "Room 3"]),
    ("wave", ["Wave 1", "Wave 2", "refreshment"]), ("time", ["T1", "W1", "W2"]),
    ("manager", ["April", "June", "May"]), ("time", ["March", "Mayor", "April"]),
    ("season", ["spring", "summer", "fall"]), ("day", ["Monday", "Tuesday", "Friday"])])
def test_other_numbered_names_stay_names(name, cells):
    df = pd.DataFrame({name: cells * 40, "y": np.arange(120.0)})
    assert typed_frame(df)[0][name].tolist() == cells * 40


def test_a_comma_means_the_same_in_every_column_of_a_table():
    df = pd.DataFrame({"price": ["0,072", "0,114", "0,132", "1,250"] * 5, "n": range(20),
                       "sugar": ["2,000", "18,000", "4,000", "3,500"] * 5})
    out, _ = typed_frame(df)
    assert out["price"].tolist()[:4] == [0.072, 0.114, 0.132, 1.25]
    assert out["sugar"].tolist()[:4] == [2, 18, 4, 3.5]  # although 2,000 could be two thousand
    table = build_table(df)
    assert table["sugar"].values[:4].tolist() == [2, 18, 4, 3.5]
    # next to a decimal point a comma groups thousands, and alone it does as well
    for other in ([0.5, 0.25] * 10, range(20)):
        out, _ = typed_frame(df[["sugar"]].assign(rate=other))
        assert out["sugar"].tolist()[:4] == [2000, 18000, 4000, 3500]


def test_year_and_month_columns_join_to_one_clock():
    when = _MONTHS
    want = when.dt.year + (when.dt.dayofyear - 1) / np.where(when.dt.is_leap_year, 366, 365)
    years, first = when.dt.year, when.dt.month
    for month, name in (
        (first, "month"),
        (when.dt.strftime("%B"), "Month"),
        (when.dt.strftime("%b"), "mon"),
    ):
        out, read_as = typed_frame(pd.DataFrame({"year": years, name: month, "y": 1.5 * first}))
        np.testing.assert_allclose(out[f"year + {name}"], want)
        assert read_as[f"year + {name}"] == "date"
        assert typed_frame(out)[1] == {}
    quarter = pd.DataFrame({"sale_year": years, "sale_quarter": when.dt.quarter})
    got = typed_frame(quarter)[0]["sale_year + sale_quarter"]
    assert got[0] == 2018.0 and got[4] == read_value("2018-04-01")
    # years and months that do not belong together, and a clock that is there already
    apart = pd.DataFrame({"birth_year": years, "sale_month": first, "month": first * 1.5})
    dated = pd.DataFrame({"sold": when, "year": years, "month": first})
    for df in (apart, dated):
        assert not [c for c in typed_frame(df)[0] if " + " in c]


@pytest.mark.parametrize("year, week, count", [
    ("YEAR", "WEEK", "iso"), ("epiyear", "epiweek", "mmwr"), ("MMWR Year", "MMWR Week", "mmwr"),
    ("iso_year", "iso_week", "iso"), ("year", "week_number", "plain"), ("year", "weeknum", "zero"),
    ("sale_year", "sale_week", "iso"), ("yr", "wk", "mmwr"), ("Year", "Week of year", "plain")])
def test_year_and_week_columns_join_to_one_clock(year, week, count):
    """Flu, deaths and sales per week. Each count of weeks has its own years with a week 53."""
    day = pd.Series(pd.date_range("2013-01-01", "2016-12-31"))
    if count == "iso":
        y, w = day.dt.isocalendar().year, day.dt.isocalendar().week
    elif count == "mmwr":  # Sunday to Saturday, and the year is that of the Wednesday
        middle = day + pd.to_timedelta(3 - (day.dt.weekday + 1) % 7, unit="D")
        y, w = middle.dt.year, (middle.dt.dayofyear - 1) // 7 + 1
    else:
        y = day.dt.year
        w = (
            (day.dt.dayofyear - 1) // 7 + 1
            if count == "plain"
            else day.dt.strftime("%W").astype(int)
        )
    df = pd.DataFrame({year: y.astype(int), week: w.astype(int)}).drop_duplicates(ignore_index=True)
    first = day[~pd.DataFrame({"y": y, "w": w}).duplicated()]
    out, read_as = typed_frame(df.assign(ili=np.arange(len(df)) % 7 + 0.5))
    got = out[f"{year} + {week}"]
    assert read_as[f"{year} + {week}"] == "date" and got.is_monotonic_increasing and got.is_unique
    off = got.to_numpy()[1:] - dates_to_decimal_years(first)[1:]  # the first week began in 2012
    assert np.abs(off).max() < 1e-9
    table = build_table(df.assign(ili=np.random.default_rng(0).normal(size=len(df))))
    assert table.series == f"{year} + {week}" and table.panel is None


@pytest.mark.parametrize("part, every, periods", [
    ("month", "MS", 144), ("month", "ME", 60), ("quarter", "QS", 60), ("week", "W-MON", 400)])
def test_a_series_with_its_date_in_two_columns_is_one_series(part, every, periods):
    """January comes back every year, as a country does. That made 12 units of a single series."""
    when = pd.Series(pd.date_range("2008-01-01", periods=periods, freq=every))
    week = when.dt.isocalendar()
    of = {"month": when.dt.month, "quarter": when.dt.quarter, "week": week.week.astype(int)}[part]
    df = pd.DataFrame({"year": week.year.astype(int) if part == "week" else when.dt.year, part: of,
                       "accidents": np.random.default_rng(1).normal(100, 3, periods)})
    table = build_table(df)
    assert table.panel is None and table.series == f"year + {part}"
    assert {t for j in plan(table) for t in j.targets} == {"accidents"}  # and not the month
    both = pd.concat([df.assign(town=t) for t in ("Ash", "Elm", "Oak")], ignore_index=True)
    panel = build_table(both).panel
    assert (panel.unit, panel.time, panel.n_units) == ("town", f"year + {part}", 3)


def test_weeks_that_are_no_weeks_of_the_year_are_not_joined():
    """17 weeks of a football season begin in autumn, and the weeks of a treatment anywhere."""
    season = pd.DataFrame(
        {"year": np.repeat(range(2010, 2020), 17), "week": np.tile(range(1, 18), 10)}
    )
    day = pd.Series(pd.date_range("2013-01-07", periods=150, freq="7D"))
    dated = pd.DataFrame({"start": day, "year": day.dt.year, "week": day.dt.isocalendar().week})
    other = pd.DataFrame({"birth_year": day.dt.year, "week": day.dt.isocalendar().week.astype(int)})
    for df in (season, dated, other):
        assert not [c for c in typed_frame(df)[0] if " + " in c]


def test_year_month_and_day_columns_join_too_and_a_month_is_no_unit():
    days = pd.Series(pd.date_range("1929-07-01", periods=400))
    df = pd.DataFrame({"year": days.dt.year, "month": days.dt.month, "day": days.dt.day,
                       "banks": np.random.default_rng(0).normal(100, 5, 400),
                       "date": 10775 + np.arange(400)})
    out, read_as = typed_frame(df)
    np.testing.assert_allclose(out["year + month + day"], dates_to_decimal_years(days))
    assert "year + month" not in read_as
    table = build_table(df)
    assert table.series == "year + month + day" and table.panel is None
    assert table.skipped["date"] == "counts the same periods as year + month + day"
    assert _cutoffs(df, table, [("date", 10776 + 183, "crash")])[0][:2] == (
        "year + month + day", pytest.approx(1930.0, abs=1e-3))
    monthly = df[df.day == 1].drop(columns="day").reset_index(drop=True)
    long = pd.concat([monthly.assign(year=monthly.year + k) for k in range(20)])
    table = build_table(long)
    assert table.panel is None and "month" not in table.categories
    names = long.assign(month=pd.to_datetime(long.month, format="%m").dt.strftime("%b").str.upper())
    assert "month" not in build_table(names).categories
    assert profile(typed_frame(long)[0]).panel_candidates == []


@pytest.mark.parametrize("digits", [3, 12])
def test_twelfths_of_a_year_are_months(digits):
    """R writes February 2005 as 2005.083, which is 31 January when days are counted."""
    months = np.round(2005 + np.arange(48) / 12, digits)
    for i, x in enumerate(months):
        when = decimal_year_to_date(x)
        assert (when.year, when.month) == (2005 + i // 12, 1 + i % 12) and when.day <= 2
    clock = build_table(pd.DataFrame({"year": months, "y": np.arange(48.0) ** 2}))["year"]
    assert clock.kind == "time" and clock.show(months[13]) == "Feb 2006"
    days = pd.Series(pd.date_range("2019-01-01", "2020-12-31"))  # whole days stay what they are
    assert [decimal_year_to_date(x) for x in dates_to_decimal_years(days)] == list(days)


def test_an_index_that_says_something_is_part_of_the_table():
    """Panels are often kept as df.set_index(["state", "year"]). The states and the years were
    lost without a word, and the survey found no column that tells the time."""
    df = pd.DataFrame({"state": ["a", "a", "b", "b"], "year": [2000, 2001] * 2,
                       "wage": [1.0, 2.0, 3.0, 4.0]})
    plain = plain_columns(df)
    for table in (df.set_index(["state", "year"]), df.set_index("state"), df.set_index("year"),
                  df.set_index("year", drop=False)):
        again = plain_columns(table)
        assert set(again.columns) == set(plain.columns)
        assert again[list(plain.columns)].reset_index(drop=True).equals(plain)
        assert plain_columns(again).equals(again)
    days = pd.date_range("2020-01-01", periods=3)
    for index in (days, days.to_period("D")):
        read, read_as = typed_frame(pd.DataFrame({"sales": [1.0, 2.0, 3.0]}, index=index))
        assert list(read.columns) == ["date", "sales"] and read_as == {"date": "date"}
    # the row numbers that are left after a filter say nothing
    assert list(plain_columns(df[df["wage"] > 1]).columns) == list(df.columns)


def test_a_survey_with_hundreds_of_questions_is_read_without_complaint(recwarn):
    """Every answer in words becomes yes/no columns, and pandas complained that adding them one by
    one tears the table to pieces."""
    rng = np.random.default_rng(0)
    df = pd.DataFrame({f"q{i}": np.array(["often", "sometimes", "never"])[rng.integers(0, 3, 80)]
                       for i in range(150)}, index=np.repeat(5, 80))
    out, _ = typed_frame(df)
    flags = [c.split(" = ") for c in out if " = " in c]
    assert flags and out.index.tolist() == df.index.tolist()
    for question, answer in flags:
        np.testing.assert_array_equal(out[f"{question} = {answer}"], df[question] == answer)
    assert not [w for w in recwarn if issubclass(w.category, pd.errors.PerformanceWarning)]


@pytest.mark.parametrize("years, full", [
    ([81, 82, 83], [1981, 1982, 1983]), ([98, 99, 0, 1], [1998, 1999, 2000, 2001]),
    ([38, 39, 60, 99], [1938, 1939, 1960, 1999]), ([11, 12, 24], [2011, 2012, 2024]),
    ([1, 2, 3], [1, 2, 3]), ([1981, 1982], [1981, 1982])])
def test_years_with_two_digits_are_of_a_century(years, full):
    from natex.data.parse import full_years

    assert full_years(np.array([*years, np.nan], dtype=float))[:-1].tolist() == full


@pytest.mark.parametrize("month", ["month", "mo", "mth", "mnth"])
@pytest.mark.parametrize("first", [1981, 81])
def test_a_year_with_two_digits_and_its_month_are_one_clock(month, first):
    """Without it a monthly series of the eighties had no clock at all, and nothing was asked."""
    from natex.data.parse import joined_clocks

    df = pd.DataFrame({"yr": np.repeat(first + np.arange(3), 12), month: np.tile(range(1, 13), 3),
                       "deaths": np.arange(36.0)})
    clock = joined_clocks(df)[f"yr + {month}"]
    assert clock[0] == 1981 and clock[13] == pytest.approx(1982 + 31 / 365)


@pytest.mark.parametrize("zone", [None, "UTC"])
def test_a_column_of_timestamps_is_one_of_dates(zone):
    days = pd.Series(pd.to_datetime(["2020-01-01", None, "2021-07-02"])).dt.tz_localize(zone)
    assert parse_dates(days)[[0, 2]].tolist() == [2020.0, pytest.approx(2021 + 182 / 365)]
    assert np.isnan(parse_dates(days)[1]) and parse_dates(days[1:2]) is None
