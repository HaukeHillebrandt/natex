"""Feasts whose date moves: when they are, what happens then, and what is only the season."""

import re

import numpy as np
import pandas as pd
import pytest

from natex.sweep.columns import build_table
from natex.sweep.designs import plan, run_job
from natex.sweep.feasts import FEASTS, _p_value, around, calendars, course, days_of, starts
from natex.sweep.runner import sweep

NEW_YEAR = """1990-01-27 1991-02-15 1992-02-04 1993-01-23 1994-02-10 1995-01-31 1996-02-19
    1997-02-07 1998-01-28 1999-02-16 2000-02-05 2001-01-24 2002-02-12 2003-02-01 2004-01-22
    2005-02-09 2006-01-29 2007-02-18 2008-02-07 2009-01-26 2010-02-14 2011-02-03 2012-01-23
    2013-02-10 2014-01-31 2015-02-19 2016-02-08 2017-01-28 2018-02-16 2019-02-05 2020-01-25
    2021-02-12 2022-02-01 2023-01-22 2024-02-10 2025-01-29 2026-02-17 2027-02-06 2028-01-26
    2029-02-13 2030-02-03 2031-01-23 2032-02-11 2033-01-31 2034-02-19 2035-02-08""".split()
GOOD_FRIDAY = """2016-03-25 2017-04-14 2018-03-30 2019-04-19 2020-04-10 2021-04-02 2022-04-15
    2023-04-07 2024-03-29 2025-04-18 2026-04-03""".split()
RAMADAN = """2015-06-18 2016-06-06 2017-05-27 2018-05-17 2019-05-06 2020-04-24 2021-04-13
    2022-04-02 2023-03-23 2024-03-11 2025-03-01 2026-02-18""".split()
DIWALI = """2008-10-28 2009-10-17 2010-11-05 2011-10-26 2012-11-13 2013-11-03 2014-10-23
    2015-11-11 2016-10-30 2017-10-19 2018-11-07 2019-10-27 2020-11-14 2021-11-04 2022-10-24
    2023-11-12 2024-10-31 2025-10-20""".split()


def _day(text):
    return int(np.datetime64(text, "D").astype(int))


@pytest.mark.parametrize("name, known, slack", [
    ("Chinese New Year", NEW_YEAR, 0), ("Easter", GOOD_FRIDAY, 0), ("Ramadan", RAMADAN, 1),
    ("Diwali", DIWALI, 1)])
def test_the_dates_of_every_feast(name, known, slack):
    feast = next(f for f in FEASTS if f.name == name)
    known = np.array([_day(d) for d in known])
    ours = starts(feast, known[0] - 5, known[-1] + 5)
    assert ours.size == known.size
    assert np.abs(ours - known).max() <= slack


def test_ramadan_can_begin_twice_in_a_year():
    feast = next(f for f in FEASTS if f.name == "Ramadan")
    found = starts(feast, _day("2030-01-01"), _day("2030-12-31")).astype("datetime64[D]")
    assert [str(d)[:7] for d in found] == ["2030-01", "2030-12"]


def _in_a_feast(day, name, length=7):
    first = starts(next(f for f in FEASTS if f.name == name), int(day.min()), int(day.max()))
    return np.any([(day >= f) & (day < f + length) for f in first], axis=0)


def _models(seed=0, n=2600, years=(2014, 2026), holiday=True, fixed=None):
    """Models of three countries, more every year. In China nothing comes out at New Year."""
    rng = np.random.default_rng(seed)
    a, b = _day(f"{years[0]}-01-01"), _day(f"{years[1]}-12-31")
    day = (a + (b - a) * rng.beta(1.6, 1, n)).astype(int)
    country = rng.choice(["China", "USA", "UK"], n, p=[0.35, 0.45, 0.2])
    keep = np.ones(n, dtype=bool)
    if holiday:
        keep &= ~((country == "China") & _in_a_feast(day, "Chinese New Year") & (
            rng.random(n) < 0.9))
    if fixed is not None:  # the same days of every year, whatever the moon does
        dates = day.astype("datetime64[D]")
        turn = (dates - dates.astype("datetime64[Y]")).astype(int)
        keep &= ~((turn >= fixed) & (turn < fixed + 7) & (rng.random(n) < 0.9))
    df = pd.DataFrame({"published": day.astype("datetime64[D]").astype(str), "country": country,
                       "size": np.round(np.exp(rng.normal(3, 1, n)), 2)})
    return df[keep].reset_index(drop=True)


def _sweep(df, **more):
    return sweep(df, rng=np.random.default_rng(1), replicas=199, **{"designs": ["feast"], **more})


def _checks(f):
    return {c.name: c for c in f.checks}


def test_labs_in_china_pause_at_new_year(tmp_path):
    out = _sweep(_models(), rows="models")
    f = out.findings[0]
    assert (f.test.design, f.test.label) == ("feast", "Chinese New Year")
    assert f.test.target == "number of rows: country = China"
    assert f.grade == "strong"
    assert f.effect.estimate < 0 and f.effect.ci[1] < 0
    assert "at the Chinese New Year" in f.headline and "country = China" in f.headline
    assert "the moon" in f.assumption
    checks = _checks(f)
    assert checks["same days without it"].passed and checks["others stay calm"].passed
    assert len(out.findings) == 1  # one story, however many columns tell it
    from natex.sweep.figures import lead_figure, support_figure
    pytest.importorskip("matplotlib")
    assert lead_figure(out.table, f, tmp_path).png.stat().st_size > 20_000
    assert support_figure(out.table, f, tmp_path).png.stat().st_size > 5_000


def test_the_sentence_counts_rows_and_the_years_that_have_some():
    out = _sweep(_models(), rows="models")
    f = out.findings[0]
    assert re.search(
        r"In the 7 days from Chinese New Year's Day on there (is 1 model|are \d models) "
        r"with country = China in all instead of the \d+\.\d that ",
        f.sentence,
    )
    m = f.evidence["feast"][1]
    assert m.told.sum() < m.years.size  # no model of China in the first years
    assert f"The feast came {m.told.sum()} times" in f.sentence
    assert f.effect.levels[1] == pytest.approx(m.n[1])
    assert -100 <= f.effect.percent < -60


def test_one_row_where_many_are_expected_is_rarer_than_its_distance_says():
    # 1 of 35 rows on a third of the days: p = 1.3e-5, and 3.8 standard deviations are 1.4e-4
    feast = next(f for f in FEASTS if f.name == "Chinese New Year")
    rng = np.random.default_rng(0)
    day = np.arange(_day("2004-01-01"), _day("2026-12-31"))
    inside = _in_a_feast(day, feast.name)
    rows = np.repeat(day, rng.poisson(np.where(inside, 0.01, 0.12))).astype(float)
    cal = calendars(feast, rows, rng, 999)
    m = around(rows, cal)
    assert m.n[1] <= 2 and m.p_value < 1e-3


def test_forty_rows_on_one_day_are_one_event():
    df = _models(holiday=False)
    lot = pd.DataFrame({"published": "2025-01-31", "country": "UK",
                        "size": np.random.default_rng(0).normal(20, 2, 40).round(2)})
    out = _sweep(pd.concat([df, lot], ignore_index=True), rows="models")
    assert not [f for f in out.findings if f.test.target == "number of rows: country = UK"]


def test_a_pause_of_everybody_is_no_pause_of_one_group():
    df = _models(holiday=False, n=4000)
    day = pd.to_datetime(df["published"]).astype("datetime64[s]").astype("int64") // 86400
    everybody = _in_a_feast(day.to_numpy(), "Easter")
    rare = np.random.default_rng(2).random(len(df)) < 0.85
    out = _sweep(df[~(everybody & rare)].reset_index(drop=True), rows="models", fdr=0.05)
    f = out.findings[0]
    assert (f.test.label, f.test.target, f.grade) == ("Easter", "number of rows", "strong")
    assert len(out.findings) == 1 and any("country = " in a for a in f.also)
    # asked about one country, it says that the others do the same
    some = _sweep(df[~(everybody & rare)].reset_index(drop=True), rows="models",
                  targets=["size"], groups=["country"], fdr=1.0)
    assert {t.label for t in [f.test for f in some.findings]} == {
        "Easter", "Chinese New Year", "Ramadan", "Diwali"}


def test_an_answer_of_no_says_what_the_table_still_allows():
    out = _sweep(_models(holiday=False), targets=["size"], fdr=1.0)
    assert len(out.findings) == 4 and all(f.grade == "weak" for f in out.findings)
    f = next(f for f in out.findings if f.test.label == "Diwali")
    assert f.headline == "No clear change in size at Diwali"
    assert "no clear change (p = " in f.sentence and "The data allow anything from" in f.sentence


def test_a_figure_shows_the_share_of_every_day_as_it_is():
    """China was rare at first. One of four models is a quarter all the same, and none is none."""
    feast = next(f for f in FEASTS if f.name == "Chinese New Year")
    first = starts(feast, _day("2016-01-01"), _day("2025-12-31"))
    rng = np.random.default_rng(0)
    day = np.sort(rng.integers(_day("2016-01-01"), _day("2025-12-31"), 3000))
    china = (rng.random(day.size) < np.where(day < _day("2021-01-01"), 0.05, 0.7)) * 1.0
    china[_in_a_feast(day, "Chinese New Year")] = 0.0
    cal = calendars(feast, day, rng, 19)
    c = course(day, cal, values=china)
    on = (c.day >= 0) & (c.day < feast.days)
    assert np.all(c.seen[on] == 0) and c.seen.min() >= 0 and c.usual.min() >= 0
    there = np.isin(day, first - 3)
    assert c.seen[c.day == -3] == pytest.approx(china[there].mean())
    # a price is shown for all years at one level: what matters is how it moves around the feast
    c = course(day, cal, values=np.where(day < _day("2021-01-01"), 5.0, 9.0))
    assert np.ptp(c.seen) < 1e-9


def test_who_asks_for_feasts_gets_a_reason_if_there_is_no_answer():
    months = pd.DataFrame({"month": pd.date_range("2010-01-01", periods=180, freq="MS").astype(str),
                           "x": np.random.default_rng(0).normal(size=180)})
    out = _sweep(months)
    assert any("needs a date that knows the day, over 3 years or more" in n for n in out.notes)
    short = _models(years=(2023, 2024))
    out = _sweep(short, targets=["size"], fdr=1.0)
    assert any(n.startswith("no answer for size at Diwali: the table covers 2 of these feasts")
               for n in out.notes)
    # nobody asked for feasts
    out = sweep(short, rng=np.random.default_rng(1), replicas=99, targets=["size"], fdr=1.0)
    assert not any("feasts" in n for n in out.notes)
    out = sweep(_models(), rng=np.random.default_rng(1), replicas=99, targets=["size"],
                designs=["feast"], at=[("published", "2025-01-29", "New Year")], search=False)
    assert any("the moon sets the dates of the feasts, so ask without one" in n for n in out.notes)


def test_groups_with_too_few_rows_are_asked_only_if_somebody_names_them():
    df = _models(holiday=False)
    df.loc[df.index[::15], "country"] = "Malta"  # 174 rows: enough for Ramadan, not for a week
    table = build_table(df, rows="models")

    def asked(**kw):
        return {(j.label, j.group) for j in plan(table, designs=["feast"], **kw)}, {
            (j.label, k) for j in plan(table, designs=["feast"], **kw) for k in j.targets}

    groups, targets = asked()
    assert ("Ramadan", "country = Malta") in groups and ("Easter", "country = UK") in groups
    assert ("Easter", "country = Malta") not in groups
    assert ("Easter", "number of rows: country = Malta") not in targets
    assert ("Easter", "number of rows") in targets
    assert ("Easter", "country = Malta") in asked(groups=["country = Malta"])[0]


def test_a_week_that_is_quiet_in_every_year_is_no_effect_of_a_feast():
    # from 31 January on: where the Chinese New Year often is, but every year
    out = _sweep(_models(holiday=False, fixed=30))
    assert not [f for f in out.findings if f.grade != "weak"]


def test_sales_in_ramadan():
    rng = np.random.default_rng(3)
    day = np.arange(_day("2010-03-01"), _day("2024-06-30"))
    turn = 2 * np.pi * day / 365.25
    y = 50 + 8 * np.sin(turn) + 3 * (day % 7 == 2) + rng.normal(0, 2, day.size)
    y = y + 1.5 * _in_a_feast(day, "Ramadan", 29)
    df = pd.DataFrame({"day": day.astype("datetime64[D]").astype(str), "sales": y.round(2),
                       "visitors": (rng.normal(200, 9, day.size)).round()})
    out = _sweep(df)
    f = out.findings[0]
    assert (f.test.label, f.test.target, f.grade) == ("Ramadan", "sales", "strong")
    assert f.effect.ci[0] < 1.5 < f.effect.ci[1]
    assert "during Ramadan" in f.headline
    assert not [f for f in out.findings if f.test.target == "visitors"]


def test_only_tables_with_days_are_asked():
    months = pd.DataFrame({"month": pd.date_range("2010-01-01", periods=180, freq="MS").astype(str),
                           "x": np.random.default_rng(0).normal(size=180)})
    assert not [j for j in plan(build_table(months)) if j.design == "feast"]
    years = pd.DataFrame({"year": np.repeat(np.arange(1990, 2020), 5),
                          "x": np.random.default_rng(0).normal(size=150)})
    assert not [j for j in plan(build_table(years)) if j.design == "feast"]
    assert days_of(build_table(months)["month"]) is None


def test_two_years_are_too_few():
    table = build_table(_models(years=(2023, 2024)))
    jobs = [j for j in plan(table) if j.design == "feast"]
    tests = [t for j in jobs for t in run_job(table, j, np.random.default_rng(0), replicas=99)]
    assert tests and all(np.isnan(t.p_value) and t.reason for t in tests)


def test_what_is_the_same_on_almost_every_day_can_be_answered():
    """Nearly all firms told their name. Nothing says then what is usual around a date, and there
    was no p-value. But nothing happened at the feast, and that is an answer."""
    day = np.arange(_day("2010-01-01"), _day("2020-12-31"))
    told = np.where(day == day[700], 0.0, 1.0)
    for feast in FEASTS[:2]:
        cal = calendars(feast, day, np.random.default_rng(0), 99)
        m = around(day, cal, values=told)
        assert m.reason is None and m.p_value == 1.0
        m = around(day, cal, values=np.ones(day.size))
        assert np.isnan(m.p_value)
        assert m.reason == "the same on every day: nothing says what is usual"


def test_a_statistic_that_could_not_be_computed_gives_no_p_value():
    """A failed computation is no answer, and above all no small p-value."""
    rng, nan = np.random.default_rng(0), np.full(199, np.nan)
    for moved in (np.r_[np.zeros(150), np.ones(49)], rng.normal(size=199), np.zeros(199), nan):
        assert np.isnan(_p_value(np.r_[np.nan, moved]))
    assert np.isnan(_p_value(np.r_[2.0, nan]))


def test_rare_days_that_miss_or_meet_a_feast_by_chance_are_no_effect():
    day, feast = np.arange(_day("2010-01-01"), _day("2020-12-31")), FEASTS[0]
    rng, p = np.random.default_rng(0), []
    cal = calendars(feast, day, rng, 199)
    for k in np.tile([3, 10, 30, 60], 60):
        odd = np.isin(np.arange(day.size), rng.choice(day.size, k, replace=False))
        p.append(around(day, cal, values=odd.astype(float)).p_value)
    assert np.isfinite(p).all() and np.mean(np.array(p) <= 0.05) <= 0.07


def test_what_happens_at_one_feast_and_on_no_other_day_is_found():
    """A shop that closed at Easter and never else was called "almost the same on every day"."""
    day, feast = np.arange(_day("2010-01-01"), _day("2021-01-01")), FEASTS[0]
    shut = _in_a_feast(day, feast.name, feast.days)
    df = pd.DataFrame({"day": day.astype("datetime64[D]").astype(str),
                       "open": np.where(shut, "no", "yes")})
    r = sweep(df, rng=np.random.default_rng(0), designs=["feast"])
    asked = r.tests.set_index("label")
    assert asked.p_value[feast.name] < 0.001
    assert [f.headline for f in r.findings] == [
        f"A drop in the share of rows with open at {feast.name}"]
    other = asked.drop(index=feast.name)  # nothing at all happens there
    assert (other.p_value.isna() | (other.p_value > 0.05)).all()


def test_a_feast_that_stays_in_its_season_cannot_be_told_from_it():
    # over five years Ramadan moves by 44 days only: no day of it is far from another Ramadan
    day = np.arange(_day("2020-01-01"), _day("2023-12-31"))
    df = pd.DataFrame({"day": day.astype("datetime64[D]").astype(str),
                       "x": np.random.default_rng(0).normal(size=day.size)})
    table = build_table(df)
    job = next(j for j in plan(table) if j.design == "feast" and j.label == "Ramadan")
    t, = run_job(table, job, np.random.default_rng(0), replicas=99)
    assert np.isnan(t.p_value) and "same days" in t.reason


def test_without_an_effect_small_p_values_are_rare():
    p = []
    for seed in range(12):
        table = build_table(_models(seed + 100, n=1500, holiday=False))
        for job in plan(table, designs=["feast"]):
            p += [t.p_value for t in run_job(table, job, np.random.default_rng(seed),
                                             replicas=199)]
    p = np.array(p)
    assert np.isfinite(p).sum() >= 200
    assert np.mean(p <= 0.05) <= 0.08 and np.mean(p <= 0.01) <= 0.03


def _few_launches(seed, years=3, a_year=40):
    """Launches on random days, each with one to twelve rows. No day is special."""
    rng = np.random.default_rng(seed)
    first = _day(f"{2026 - years}-01-01")
    day = np.repeat(rng.integers(first, first + 365 * years, a_year * years),
                    rng.choice([1, 1, 2, 4, 8, 12], a_year * years))
    return np.sort(day).astype(float)


def _days(df):
    return pd.to_datetime(df["published"]).to_numpy().astype("datetime64[D]").astype(float)


def _easter(day, draws=99, **more):
    feast = next(f for f in FEASTS if f.name == "Easter")
    cal = calendars(feast, day, np.random.default_rng(0), draws)
    return cal, around(day, cal, **more)


def test_no_more_is_expected_than_the_fullest_days_of_the_year_held():
    """In a table of 364 tests of AI models 34 were expected for one Easter whose year had 18 in
    its busiest week: on the same days of two other years three launches had filled many rows."""
    for seed in range(14, 24):
        day = _few_launches(seed, years=6, a_year=20)
        cal, m = _easter(day)
        if m.reason:
            continue
        rows = np.bincount((day - cal.first).astype(int), minlength=cal.size + 7)
        week = np.convolve(rows, np.ones(7))[6:][:cal.size]
        of = (cal.first + np.arange(cal.size)).astype("datetime64[D]").astype("datetime64[Y]")
        most = sum(week[of == of[at]].max() for at in cal.on[0])
        assert (m.left / 2) ** 2 - 3 / 8 <= most + 1e-9


def test_three_feasts_need_rows_to_expect():
    day = _few_launches(0, a_year=90)
    assert _easter(day)[1].reason.startswith("only 3 of these feasts have rows around them, with "
                                             "fewer than 5 to be expected")
    days = np.arange(day[0], day[-1])
    many = _easter(np.repeat(days, np.random.default_rng(0).integers(1, 4, days.size)))[1]
    assert many.reason is None and np.isfinite(many.p_value)
    always = _easter(np.repeat(days, 2))[1]  # two rows on every day: nothing ever strays
    assert np.isnan(always.p_value) and always.reason.startswith("the same on every day")
    assert _easter(_few_launches(0, years=8, a_year=60))[1].reason is None


def test_launches_with_many_rows_count_by_the_day():
    df = _models()
    k = np.repeat(np.arange(len(df)), np.random.default_rng(0).choice([1, 1, 2, 4, 8], len(df)))
    df = df.iloc[k].reset_index(drop=True)
    f = next(f for f in _sweep(df, rows="models", groups=["country = China"]).findings
             if f.test.label == "Chinese New Year")
    china = df[df.country == "China"]
    assert f.headline == ("The number of days with new models with country = China falls at the "
                          "Chinese New Year")
    assert (f"so every day counts once, however many there are: these are {len(china):,} models "
            f"with country = China on {china.published.nunique()} days").replace(",", "") in (
        f.sentence.replace(",", ""))
    assert "no single day" not in _checks(f)


def test_days_that_are_unusual_in_every_year_leave_a_doubt():
    """In China no model comes out at New Year, and in the years around it many on the same days."""
    def china(seed):
        df = _models(seed)
        return df[(df.country == "China") & (df.published >= "2020")]

    df, feast = china(0), next(f for f in FEASTS if f.name == "Chinese New Year")
    cal = calendars(feast, _days(df), np.random.default_rng(0), 9)
    same = np.unique(cal.same[0][..., None] + np.arange(feast.days))
    for more, passed in ((0, True), (6, False)):
        extra = [d[np.isin(_days(d) - cal.first, same)] for d in map(china, range(1, more + 1))]
        out = _sweep(pd.concat([df, *extra], ignore_index=True), rows="models")
        f = next(f for f in out.findings if f.test.label == feast.name)
        assert _checks(f)["same days without it"].passed is passed, more
