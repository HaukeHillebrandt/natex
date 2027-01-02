"""Codes are names written in digits; a panel follows the same units over time."""

import numpy as np
import pandas as pd
import pytest

from natex.data.parse import is_code, typed_frame
from natex.intake.analyst import study
from natex.intake.profiler import profile
from natex.llm.backends import MockBackend
from natex.survey.runner import survey
from natex.sweep.columns import build_table
from natex.sweep.runner import sweep

_WHOLE = np.repeat(np.arange(1001.0, 1301.0, 3), 4)


@pytest.mark.parametrize("name", [
    "firm_id", "id_person", "PatientID", "state", "County", "zip code", "industry_code",
    "home_zip", "store", "judge", "participant 1", "permno", "studyid", "distid", "hhid", "pid",
    "countyfips", "statefip", "personnr", "bcode", "puma", "geoid", "birth_state", "sales_region",
    "traffic_zone", "area_code", "occupation", "industry", "race", "blood_type", "age_group",
    "iso3n", "iso_num", "isonum", "gwno", "commune", "canton", "parish", "airline", "carrier",
    "hotel", "metarea", "icpsr", "upc", "npi", "seqn", "psu", "strata", "block", "diagnosis",
    "village_no", "store_nr", "subj"])
def test_whole_numbers_under_the_name_of_a_thing_are_codes(name):
    assert is_code(name, _WHOLE)


@pytest.mark.parametrize("name", [
    "patient_age", "class_size", "state_tax", "households", "users", "lines of code", "citations",
    "distance to school", "sales per store", "zip_median_income", "stock_index", "key figures",
    "number of patients", "grid", "covid", "paid", "unpaid", "medicaid", "aid", "bid", "kid",
    "acid", "humid", "opioid", "valid", "number", "num",
    # the thing comes last, and a measurement first
    "income_household", "distance_school", "population_city", "size_firm", "employees_firm",
    "age_patient", "beds_hospital", "score_team", "mean wage worker", "n_school", "votes_district",
    "num_firm", "n_group", "number_store", "size_farm", "block_size", "hotel_price", "airports",
    "isolation", "no_schools", "employees_no"])
def test_measurements_are_not_codes(name):
    assert not is_code(name, _WHOLE)
    assert not is_code("firm_id", _WHOLE + 0.5)


def test_row_numbers_are_codes_and_index_values_are_not():
    n = 120
    points = 2400 + np.cumsum(np.random.default_rng(0).integers(5, 60, n)).astype(float)
    for name in ("index", "Unnamed: 0", "row_number", "sample_index", "key"):
        assert is_code(name, np.arange(n) + 1.0), name
    assert is_code("index", points)  # rows left over from a longer table
    assert not is_code("stock_index", points) and not is_code("price_index", points / 7)
    assert not is_code("index", np.repeat(points, 2))
    assert is_code("case", np.arange(n) + 1.0) and not is_code("case", points)
    # person 13 in every year: a number of people would not come up equally often
    assert is_code("nr", np.repeat(points[np.append(True, np.diff(points) > 0)], 8))
    counts = np.random.default_rng(1).poisson(3, 400).astype(float)
    assert not is_code("nr", counts) and not is_code("youngkid", counts)


def test_a_period_is_a_clock_even_when_it_is_called_an_id():
    """time_id was the clock of the profile and the unit of the sweep."""
    for name in ("time_id", "period_id"):
        df = _panel(lambda s: 1001 + 7 * s, "firm_id").rename(columns={"year": name})
        df[name] -= 1999
        assert profile(df).panel_candidates == [("firm_id", name)] and not is_code(name, df[name])
        assert (build_table(df).panel.unit, build_table(df).panel.time) == ("firm_id", name)


def test_the_row_numbers_that_other_programs_write_are_codes():
    """R saves them as X, ...1 or rownames; the order of a file is often that of a treatment."""
    rows = np.arange(1.0, 121.0)
    assert all(is_code(name, rows) for name in ("X", "X1", "X.1", "...1", "rownames"))
    assert not any(is_code(name, x) for name in ("X", "...1") for x in (rows[::-1], rows * 2))


def test_a_yes_no_column_is_an_answer_even_under_the_name_of_a_thing():
    """state = 1 for one state and 0 for the other is a treatment as it stands."""
    df = pd.DataFrame({"state": [0, 1] * 60, "group": [1, 1, 2] * 40, "y": np.arange(120.0) % 7})
    assert profile(df).treatment_candidates == ["state", "group = 2"]


def _panel(unit, name="unit", units=24, years=20, keep=1.0):
    rng = np.random.default_rng(1)
    rows = [(unit(s), 2000 + t, int(s % 3 == 0 and t >= 12), 50 + s + rng.normal(0, 1))
            for s in range(units) for t in range(years) if rng.random() < keep]
    return pd.DataFrame(rows, columns=[name, "year", "policy", "sales"])


def _entry_and_exit():
    rng = np.random.default_rng(2)
    rows = [(10_000 + 13 * f, y, rng.normal()) for f in range(200)
            for a in [int(rng.integers(1990, 2012))] for y in range(a, a + int(rng.integers(4, 9)))]
    return pd.DataFrame(rows, columns=["permno", "year", "ret"])


@pytest.mark.parametrize("df", [
    _panel("F{}".format), _panel(lambda s: 1001 + 7 * s, "firm_id"), _panel(int, "county"),
    _panel(lambda s: 1001 + 7 * s, "place"), _panel(int, "county", keep=0.7), _entry_and_exit()],
    ids=["text", "id", "code", "plain numbers", "30% missing", "entry and exit"])
def test_a_panel_is_found_whatever_its_units_are_called(df):
    unit = df.columns[0]
    p = profile(df)
    assert p.panel_candidates[0] == (unit, "year") and p.cells_to_average == []
    table = build_table(df)
    assert (table.panel.unit, table.panel.time) == (unit, "year")
    if unit != "place":  # nothing says that these numbers are names
        assert unit not in p.forcing_candidates
        assert unit not in {v.source for v in table.of_kind("numeric")}


def test_codes_are_no_outcomes_whatever_the_order_of_the_rows():
    df = _panel(lambda s: 1001 + 7 * s, "firm_id").sample(frac=1.0, random_state=0)
    guess = study(df, rng=np.random.default_rng(0)).understanding
    assert [g.column for g in guess.outcomes] == ["sales", "policy"]
    assert [g.column for g in guess.forcing] == ["sales"]


def test_deaths_by_age_and_year_keep_age_as_a_running_variable():
    """Age identifies the rows of each year, but it is measured: people can turn 21."""
    df = pd.DataFrame([(a, y, 90 + 9.0 * (a >= 21) + (a * y) % 7) for a in range(15, 45)
                       for y in range(2000, 2012)], columns=["age", "year", "deaths"])
    p = profile(df)
    assert p.panel_candidates == [("age", "year")] and "age" in p.forcing_candidates
    assert "age" in {v.source for v in build_table(df).of_kind("numeric")}


@pytest.mark.parametrize("name,number", [
    ("plot", int), ("kommune", lambda s: 101 + 100 * (s // 5) + s % 5 ** 2)],
    ids=["counted", "uneven"])
def test_numbers_that_only_tell_units_apart_are_nothing_to_jump_along(name, number):
    """Plots 1 to 8 got the policy: that is no cutoff at plot 8."""
    df = _panel(number, name)
    p, table = profile(df), build_table(df)
    assert p.panel_candidates == [(name, "year")] and name not in p.forcing_candidates
    assert table.panel.unit == name and all(v.key != name for v in table.of_kind("numeric"))
    aged = df.rename(columns={name: "age"})
    assert "age" in profile(aged).forcing_candidates
    assert any(v.key == "age" for v in build_table(aged).of_kind("numeric"))


def test_codes_are_categories_in_the_sweep():
    rng = np.random.default_rng(4)
    df = pd.DataFrame({"industry_code": rng.choice([11.0, 21.0, 22.0, np.nan], 400),
                       "respondent": np.arange(400), "price_index": rng.uniform(90, 110, 400)})
    table = build_table(df)
    assert {"industry_code = 11", "industry_code = 21"} <= {v.key for v in table.of_kind("binary")}
    assert [v.key for v in table.of_kind("numeric")] == ["price_index"]
    assert table.skipped["respondent"] == "row identifier"


def test_people_asked_two_or_three_times_are_a_panel():
    for waves in (2, 3):
        df = pd.DataFrame({"person_id": np.repeat(np.arange(300), waves),
                           "wave": np.tile(np.arange(waves) + 1, 300),
                           "y": np.random.default_rng(0).normal(size=300 * waves)})
        p = profile(df)
        assert p.panel_candidates == [("person_id", "wave")] and p.cells_to_average == []
        assert p.forcing_candidates == ["y"]
    # three answers of one person are not three people
    assert build_table(df).panel.unit == "person_id"


def _people(state="st{:02d}".format, name="state", policy=True, m=5):
    """Five people per state and year; a law raises something in six states from 2015."""
    rng = np.random.default_rng(3)
    rows = [(state(s), y, rng.integers(18, 65), rng.integers(0, 2), int(s % 3 == 0 and y >= 2015),
             rng.normal(30, 4)) for s in range(20) for y in range(2010, 2020) for _ in range(m)]
    df = pd.DataFrame(rows, columns=[name, "year", "age", "female", "raised", "wage"])
    return df if policy else df.drop(columns="raised")


@pytest.mark.parametrize("df", [
    _people(), _people(policy=False), _people(int), _people(lambda s: 7 * s + 3, "place")],
    ids=["text", "text without a policy", "codes", "plain numbers with a policy"])
def test_rows_of_people_are_a_panel_once_cells_are_averaged(df):
    unit = df.columns[0]
    p = profile(df)
    assert p.panel_candidates == [(unit, "year")] == p.cells_to_average
    assert "age" in p.forcing_candidates and "wage" in p.forcing_candidates
    assert build_table(df).panel is None  # the sweep compares rows and needs no cells


def test_one_row_per_unit_and_time_needs_no_averages():
    df = _panel("F{}".format).assign(region=lambda d: d["unit"].str[-1])
    p = profile(df)
    assert p.panel_candidates == [("unit", "year")] and p.cells_to_average == []


def test_the_units_are_those_a_rule_was_made_for():
    """A law for states is also the same for everybody in a town, but towns did not pass it."""
    df = _people().assign(town=lambda d: [f"{s} {i % 5}" for i, s in enumerate(d["state"])],
                          job=lambda d: [f"job {i % 33}" for i in range(len(d))])
    df = pd.concat([df, df], ignore_index=True)
    assert profile(df).panel_candidates == [("state", "year"), ("town", "year")]
    assert profile(df.drop(columns="raised")).panel_candidates == [("town", "year")]


def test_a_number_that_goes_with_a_law_is_no_unit_next_to_the_states():
    """Everybody in a state and year has the same number of fines, so they were compared as
    if "3 fines" were a place, and nobody asked what the law did to the fines."""
    df = _people()
    year = df.groupby(["state", "year"]).ngroup()
    df["fines"] = df["raised"] * np.random.default_rng(1).integers(1, 6, year.max() + 1)[year]
    df["first_year"] = df["raised"] * (df["year"] == 2015)
    p = profile(df)
    assert p.panel_candidates == [("state", "year")] and "fines" in p.forcing_candidates


def test_events_on_scattered_dates_are_no_panel():
    """Organisations that publish now and then are not observed over time."""
    for seed in range(6):
        rng = np.random.default_rng(seed)
        n = (200, 400, 800)[seed % 3]
        df = pd.DataFrame(
            {
                "org": rng.choice([f"o{j}" for j in range(60)], n),
                "published": pd.Timestamp("2015-01-01")
                + pd.to_timedelta(rng.integers(0, 120, n) * 30, "D"),
                "citations": rng.integers(0, 90, n),
                "score": rng.normal(size=n),
            }
        )
        assert profile(df).panel_candidates == []
        assert build_table(df).panel is None


def test_a_year_and_a_month_column_are_one_clock():
    rows = [(f"s{u:02d}", 2018 + k // 12, k % 12 + 1, u + k) for u in range(12) for k in range(36)]
    df = pd.DataFrame(rows, columns=["store", "year", "month", "sales"])
    p = profile(df)
    assert [c.name for c in p.columns if c.is_time_like] == ["year", "year + month"]
    assert p.panel_candidates == [("store", "year + month")]
    table = build_table(df)
    assert (table.panel.unit, table.panel.time) == ("store", "year + month")
    assert table["year + month"].show(2019.5) == "Jul 2019"
    assert table["month"].kind == "numeric"  # the month of the year comes round again
    day = pd.date_range("2019-01-01", periods=500)
    df = pd.concat([pd.DataFrame({"store": f"s{u}", "year": day.year, "month": day.month,
                                  "day": day.day, "sales": u + day.day}) for u in range(4)])
    p = profile(df)
    assert [c.name for c in p.columns if c.is_time_like] == ["year", "year + month + day"]
    assert p.panel_candidates == [("store", "year + month + day")]


def _farms(period: list, name: str, seed: int = 0) -> pd.DataFrame:
    """60 farms seen once per period; 25 of them get fertilizer after the first one (+5)."""
    rng = np.random.default_rng(seed)
    farm, t = np.repeat(np.arange(60), len(period)), np.tile(np.arange(len(period)), 60)
    treated = farm < 25
    return pd.DataFrame(
        {
            "farm": [f"f{i}" for i in farm],
            name: np.array(period)[t],
            "arm": np.where(treated, "fertilizer", "control"),
            "yield": 50
            + rng.normal(0, 2, 60)[farm]
            + t
            + 5 * treated * (t > 0)
            + rng.normal(size=t.size),
        }
    )


@pytest.mark.parametrize("name, first, second", [
    ("period", "before", "after"), ("time", "Pre", "Post"), ("phase", "Before 2010", "After 2010"),
    ("survey", "baseline", "follow-up")])
def test_before_and_after_in_words_are_two_periods_in_that_order(name, first, second, tmp_path):
    """The period was cut at the word that comes first in the alphabet, so time ran backwards:
    the survey told a gain of 5 as a loss, and the sweep found nothing."""
    df, late = _farms([first, second], name), f"{name} = {second}"
    p = profile(df)
    assert [c.name for c in p.columns if c.is_time_like] == [late]
    assert p.panel_candidates == [("farm", late)] and p.treatment_candidates == ["arm = fertilizer"]
    for time in (None, name):
        did = survey(df, rng=np.random.default_rng(0), out_dir=tmp_path, search=False, time=time,
                     budget={"q": 5, "max_configs": 1}).families["did"]
        assert 4 < did.key_numbers["effect"] < 6 and f"From {late} on" in did.reason
    found = sweep(df, rng=np.random.default_rng(0), replicas=99).findings
    assert "A jump in yield for arm = fertilizer afterwards, compared with the others" in [
        f.headline for f in found]


def _laws(name, never, clock="year", start=1998, gain=3.0):
    """Half of 30 states start something, each in its own year, which only ``name`` tells."""
    rng = np.random.default_rng(0)
    state, year = np.divmod(np.arange(600), 20)
    first = np.where(np.arange(30) < 15, start + rng.integers(5, 15, 30), np.nan)[state]
    on = start + year >= first
    return pd.DataFrame({
        "state": [f"S{i:02d}" for i in state], clock: start + year,
        name: np.where(np.isfinite(first), first, never),
        "deaths": rng.normal(50, 5, 30)[state] + rng.normal(size=600) + gain * on}), on


@pytest.mark.parametrize("name, never, clock, start", [
    ("first.treat", 0, "year", 1998), ("effyear", np.nan, "year", 1998),
    ("gvar", 9999, "year", 1998), ("first_treated", 0, "wave", 1)])
def test_the_date_at_which_each_unit_starts_is_a_policy(name, never, clock, start, tmp_path):
    """Many tables say when a state got its law and nothing else. An effect of three standard
    deviations was "null" for did, sc asked for the treated unit, and the sweep was silent."""
    df, on = _laws(name, never, clock, start)
    frame, reached = typed_frame(df)[0], f"{name} = reached"
    assert (frame[reached] == on).all() and list(typed_frame(frame)[0]) == list(frame)
    some, late = df[name].between(1, 9000), start + 9
    for alone in (0, np.nan):  # one date for all who start
        once = typed_frame(df.assign(**{name: np.where(some, late, alone)}))[0]
        assert (once[reached] == some & (df[clock] >= late)).all()
        assert profile(once).treatment_candidates == [reached]
    p = profile(df)
    assert p.treatment_candidates == [reached] and name not in p.forcing_candidates
    assert reached in p.not_scanned[name]
    out = survey(df, rng=np.random.default_rng(0), out_dir=tmp_path, search=False)
    for family in ("did", "sc"):
        found = out.families[family]
        assert found.status == "credible" and abs(found.key_numbers["effect"] - 3) < 0.6
    assert out.families["rdd"].status not in ("credible", "design")
    best = sweep(df, rng=np.random.default_rng(0), replicas=99, designs=["policy"]).findings[0]
    assert best.grade == "strong" and best.test.group == reached


@pytest.mark.parametrize("years", [1, 3, 8])
@pytest.mark.parametrize("word, date", [
    ("never", "{}"), ("Never treated", "{}-07-01"), ("none", "1 Jan {}"), (None, "{}-01-01")])
def test_a_state_without_the_law_says_never(years, word, date):
    """Beside five different years or fewer the word made them a category, and beside any number
    of them if most states never got the law. The policy was not found."""
    state, year = np.divmod(np.arange(600), 20)
    start = 2004 + state % years
    law = (state % 3 == 0) & (2000 + year >= start)
    effect = 3 * law + np.random.default_rng(0).normal(size=600)
    df = pd.DataFrame({"state": [f"S{i:02d}" for i in state], "year": 2000 + year,
                       "since": np.where(state % 3 == 0, [date.format(y) for y in start], word),
                       "deaths": effect.round(2)})
    if "07" in date:
        law &= 2000 + year > start  # 1 July is after the first look of the year
    if word is None:
        df["since"] = pd.to_datetime(df["since"])
    frame, read_as = typed_frame(df)
    assert read_as["since"] == ("number" if date == "{}" else "date")
    assert word is None or read_as[f"'{word}' in since"] == "missing"
    assert (frame["since = reached"] == law).all() and list(typed_frame(frame)[0]) == list(frame)
    assert profile(df).treatment_candidates == ["since = reached"]
    found = {v.key: v for v in build_table(df).variables}
    assert (found["since = reached"].values == law).all() and f"since = {word}" not in found


@pytest.mark.parametrize("never", [0, 9999, "never", "Not treated"])
def test_an_empty_start_is_unknown_where_others_say_never(never):
    """Two states with the law do not say since when. Beside others that say 0 they were read as
    states without it. If nobody says so, an empty cell is how the table says never."""
    df, on = _laws("first.treat", 0)
    lost = df["state"].isin(["S00", "S01"]).to_numpy()
    law = df["first.treat"].where(~lost)
    df["first.treat"] = law if never == 0 else law.astype(object).replace(0, never)
    reached = typed_frame(df)[0]["first.treat = reached"]
    assert reached[lost].isna().all() and (reached[~lost] == on[~lost]).all()
    df["first.treat"] = law.where(law > 0)
    assert (typed_frame(df)[0]["first.treat = reached"] == (on & ~lost)).all()


def test_other_years_of_a_unit_start_nothing():
    df, on = _laws("first.treat", 0)
    first, year = df.pop("first.treat"), df["year"]
    lost = first.where(first > 0, 2017)
    others = {
        "birth_year": 1950 + first % 60, "same_for_all": 2005, "distance": 1990 + first % 97 * 7,
        "year_of_visit": year - year % 3, "first_seen": 1998, "score": first + df.index % 4,
        "altitude": 1990.0 + first % 97 / 7}
    assert not [c for c in typed_frame(df.assign(**others))[0] if "reached" in c]
    # firms that are seen from their first year on, or until their last
    entry = df.assign(entered=first)[year >= first]
    leaving = df.assign(closed=lost)[year <= lost]
    for frame in (entry, leaving, df.assign(size=first % 9), _laws("children", 0, "wave", 1)[0]):
        assert not [c for c in typed_frame(frame)[0] if "reached" in c]
    told = profile(df.assign(first=first, law=on * 1))  # a date that repeats a yes/no column
    assert told.treatment_candidates == ["law"] and "first" not in told.forcing_candidates
    assert told.not_scanned["first"].endswith("used as the yes/no column law")


def test_an_analyst_can_name_a_period_in_words():
    """The candidate was dropped as "text without values to compare"."""
    df = _farms(["before", "after"], "period")
    pair = {"design": "did", "treatment": "arm", "outcome": "yield", "unit": "farm"}
    report = study(df, guidance=MockBackend([
        {"shape": "panel"}, {},
        {"candidates": [{**pair, "time": "period"}, {**pair, "time": "arm"}]}]),
        rng=np.random.default_rng(0))
    first, *others = report.search_plan.ranked()
    assert (first.treatment, first.time) == ("arm = fertilizer", "period = after")
    assert not [c for c in others if c.design == "did"]
    assert report.prepare().spec.time == "period = after"
    assert any("not clear which value of arm comes first" in e for e in report.guidance_errors)


@pytest.mark.parametrize("name, values, why", [
    ("phase", ["alpha", "beta"], "not clear which value of phase comes first"),
    ("baseline", [1, 0], "not clear which value of baseline comes first"),
    ("visited", [2010, 2010], "visited has one value"), ("day", [None, None], "day has no value")])
def test_a_declared_time_has_to_count_up(name, values, why, tmp_path):
    """With 1 for the rows before, the effect would have the wrong sign."""
    df = _farms(values, name)
    assert not any(c.is_time_like for c in profile(df).columns)
    with pytest.raises(ValueError, match=why):
        survey(df, rng=np.random.default_rng(0), out_dir=tmp_path, search=False, time=name)


def test_a_declared_time_may_be_called_like_a_code(tmp_path):
    """--time survey_id with the values 1 to 6 was refused: "it is not clear which value of
    survey_id comes first"."""
    state, survey_id = np.divmod(np.arange(26 * 6), 6)
    law = (state < 9) & (survey_id >= 3)
    df = pd.DataFrame({"state": [f"S{i:02d}" for i in state], "survey_id": 1 + survey_id,
                       "law": law * 1, "wage": 2 * law + np.random.default_rng(0).normal(size=156)})
    out = survey(df, rng=np.random.default_rng(0), out_dir=tmp_path, search=False, time="survey_id")
    did = out.families["did"]
    assert did.status == "credible" and abs(did.key_numbers["effect"] - 2) < 0.6, did.reason
