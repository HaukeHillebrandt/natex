"""The number of rows along time, and what it says about the averages of these rows."""

import numpy as np
import pandas as pd
import pytest

from natex.data.parse import dates_to_decimal_years, day_numbers
from natex.sweep.columns import build_table
from natex.sweep.designs import ROWS, Job, count_edges, count_grid, counts, run_job
from natex.sweep.runner import sweep

DAYS = pd.date_range("2019-01-01", "2022-12-31", freq="D")


def _register(per_month=60, then=110, rise=12.0, start="2021-03-01", end="2100-01-01", seed=0,
              days=DAYS, **columns) -> pd.DataFrame:
    """One row per sale. From one day on, or for a while, there are more of them, and others."""
    rng = np.random.default_rng(seed)
    on = (days >= start) & (days < end)
    day = np.repeat(days, rng.poisson(np.where(on, then, per_month) / 30.4))
    late = (day >= start) & (day < end)
    df = pd.DataFrame({"date": day.strftime("%Y-%m-%d"),
                       "amount": (100 + rise * late + rng.normal(0, 20, day.size)).round(1)})
    for name, levels in columns.items():
        df[name] = rng.choice(levels, day.size)
    return df.sample(frac=1, random_state=seed)


def _sweep(df, **more):
    return sweep(df, rng=np.random.default_rng(0), replicas=199, **{
        "designs": ["its", "arrivals"], **more})


def _number(f):
    return next((c for c in f.checks if c.name == "same number of rows"), None)


# ---------------------------------------------------------------------------------------
# the number of rows and their average change on the same day
# ---------------------------------------------------------------------------------------


def test_more_rows_and_another_average_since_the_same_day_are_one_event():
    r = _sweep(_register(channel=["web", "phone"]), rows="sales")
    f, = [f for f in r.found if f.test.target == "amount" or f.test.design == "arrivals"]
    assert f.test.target == "amount" and f.grade == "moderate"
    assert _number(f).passed is False and "may be recorded since then" in _number(f).detail
    assert "The number of sales jumps at that moment as well, 1" in f.sentence
    assert " instead of 6" in f.sentence or " instead of 5" in f.sentence, f.sentence
    assert "With the mix of channel held fixed, " in f.sentence
    assert "nothing else changed at that moment, not even which sales are recorded" in f.assumption
    assert any(a.startswith("The number of sales jumps in ") for a in f.also)


def test_an_average_that_changes_alone_passes_and_so_does_a_number_of_rows():
    f, = _sweep(_register(then=60)).found
    assert f.test.target == "amount" and _number(f).passed is True
    assert "no clear change in the number of rows at that moment" in _number(f).detail
    assert "not even which" not in f.assumption and "as well" not in f.sentence
    f, = _sweep(_register(rise=0)).found
    assert f.test.design == "arrivals" and _number(f) is None


def test_more_rows_at_another_time_do_not_come_at_that_moment():
    """The average rises in July 2014, which is known to a year or two. In January 2016, 18 months
    later, there are suddenly 2.7 times as many rows, and they came "at that moment"."""
    rng = np.random.default_rng(25)
    day = np.r_[rng.integers(0, 2191, 180), rng.integers(2191, 4383, 480)]
    df = pd.DataFrame({"day": (pd.Timestamp("2010-01-01") + pd.to_timedelta(day, unit="D")
                               ).strftime("%Y-%m-%d"),
                       "score": (10 + 0.55 * (day >= 1642) + rng.normal(size=day.size)).round(3)})
    f = next(f for f in _sweep(df, designs=["its"]).found if f.test.target == "score")
    assert f.test.cutoff < 2015 and f.test.cutoff_ci[1] > 2016
    assert _number(f).passed is False and "jumps around Jan 2016 as well" in _number(f).detail
    assert "at that moment as well" not in f.sentence
    assert " The number of rows jumps as well, around Jan 2016, 1" in f.sentence
    assert ("As the date above is not exact, that may be the same event, so other rows than before "
            "may be recorded since then.") in f.sentence


def test_a_few_rows_more_cannot_move_an_average_far():
    """A tenth more rows would have to lie five standard deviations away from the others."""
    f = next(f for f in _sweep(_register(per_month=600, then=660, rise=10)).found
             if f.test.target == "amount")
    assert _number(f).passed is True and "too little to move the average" in _number(f).detail


def test_a_group_without_anybody_to_compare_with_counts_its_own_rows():
    """No other channel has a yes at all, so the web is a table of its own, with fewer rows than
    the whole one. This question crashed there."""
    df = _register(channel=["web", "web", "web", "shop"])
    rng, late = np.random.default_rng(1), df["date"] >= "2021-03-01"
    yes = (df["channel"] == "web") & (rng.random(len(df)) < np.where(late, 0.6, 0.1))
    df["returned"] = np.where(yes, "yes", "no")
    f = next(f for f in _sweep(df, designs=["did", "arrivals"]).found
             if f.test.group == "channel = web" and f.test.target in ("returned", "returned = yes"))
    assert "There is nobody to compare with" in f.sentence
    assert _number(f).passed is False and "jumps at that moment as well" in f.sentence


def test_when_both_are_different_for_a_while_that_is_one_event_too():
    r = _sweep(_register(then=150, rise=-14, end="2021-07-01"))
    both = [f for f in r.found if f.test.target == "amount" or f.test.design == "arrivals"]
    assert len(both) == 1, [f.headline for f in both]
    told = [both[0].headline, *both[0].also]
    assert any("temporary drop in amount" in s for s in told)
    assert any("temporary rise in the number of rows" in s for s in told)


def test_another_mix_of_products_is_one_event_with_their_number():
    """50 more sales of the cheap product every month: no product changes its price."""
    basic = _register(per_month=30, then=80, rise=0, seed=1).assign(product="basic")
    premium = _register(per_month=30, then=30, rise=0, seed=2).assign(product="premium")
    premium["amount"] += 60
    found = _sweep(pd.concat([basic, premium])).found
    assert len(found) == 1, [f.headline for f in found]
    assert _number(found[0]).passed is False
    assert any("The number of rows with product = basic jumps" in a for a in found[0].also)


def test_one_group_with_more_rows_is_told_so():
    north = _register(per_month=40, then=120, rise=14, seed=3).assign(region="north")
    rest = [_register(per_month=40, then=40, rise=0, seed=k).assign(region=g)
            for k, g in enumerate(["south", "west", "east"], 4)]
    r = _sweep(pd.concat([north, *rest]), designs=["did"], groups=["region = north"],
               targets=["amount"])
    f, = r.found
    assert _number(f).passed is False
    assert "The number of rows with region = north jumps at that moment as well" in f.sentence


def test_a_row_that_stands_for_a_period_is_no_event():
    """One row per month, or per town and month: their number says nothing."""
    rng = np.random.default_rng(0)
    month = pd.period_range("2010-01", periods=120, freq="M").astype(str)
    y = rng.normal(size=120) + 5 * (np.arange(120) >= 70)
    f = next(f for f in _sweep(pd.DataFrame({"month": month, "y": y}), designs=["its"]).found)
    assert _number(f) is None
    towns = pd.concat([pd.DataFrame({"month": month, "town": t, "y": y + rng.normal(size=120)})
                       for t in "abcdef"])
    f = next(f for f in _sweep(towns, designs=["its"]).found)
    assert _number(f) is None


# ---------------------------------------------------------------------------------------
# the steps in which rows are counted
# ---------------------------------------------------------------------------------------


def _admissions(first="2000-01-01", last="2000-01-01", share=1.0, seed=0, per_day=10.0,
                start="2018-01-01", end="2021-12-31", weekend=1.0, season=0.0) -> pd.DataFrame:
    """One row per admission: from ``first`` to ``last`` there are fewer of them."""
    days, rng = pd.date_range(start, end, freq="D"), np.random.default_rng(seed)
    rate = per_day * np.where((days >= first) & (days <= last), share, 1.0)
    rate = rate * np.where(days.dayofweek >= 5, weekend, 1.0)
    rate = rate * (1 + season * np.cos(2 * np.pi * days.dayofyear / 365.25))
    return pd.DataFrame({"admitted": np.repeat(days, rng.poisson(rate)).strftime("%Y-%m-%d")})


def _years(dates) -> np.ndarray:
    return dates_to_decimal_years(pd.Series(pd.to_datetime(dates)))


@pytest.mark.parametrize(("share", "weekend", "season"), [
    (0.1, 1, 0), (0.1, 0.2, 0.2), (0.35, 0, 0)])
def test_eight_weeks_with_fewer_rows_that_begin_within_a_month(share, weekend, season):
    """March and May had two normal weeks each, so that months showed one odd April, or nothing."""
    for seed in range(2):
        df = _admissions("2020-03-16", "2020-05-10", share, seed, 10 + 4 * (weekend < 1),
                         weekend=weekend, season=season)
        df["cost"] = np.random.default_rng(1).normal(100, 20, len(df))
        f, = _sweep(df, rows="admissions", designs=["arrivals"]).found
        assert (
            f.test.kind == "spell" and "drop in the number of admissions from 2020-" in f.headline
        )
        off = np.array([f.test.cutoff, f.test.end]) - _years(["2020-03-16", "2020-05-11"])
        assert np.abs(off * 366).max() < 4.5, f.headline
        assert " admissions per 2 weeks instead of the " in f.sentence
        left, right = (q**2 for q in (f.effect.left, f.effect.right))
        assert right / left == pytest.approx(share, abs=0.07)


def test_what_lasts_is_looked_for_in_months():
    """A busy week after another one is no new level, and shows less in months."""
    table = build_table(_admissions("2020-03-18", "2100-01-01", 0.6))
    for only in ((), ("jump",)):
        tests = {t.kind: t for t in run_job(table, Job("arrivals", "admitted", (ROWS,), only=only),
                                            np.random.default_rng(0), replicas=99)}
        month = pd.Timestamp("1970-01-01") + pd.to_timedelta(
            day_numbers(np.array([tests["jump"].cutoff]))[0], unit="D")
        assert tests["jump"].p_value < 0.01 and (month.year, month.day) == (2020, 1)
        assert month.month in (3, 4)


@pytest.mark.parametrize(("years", "per_day", "days"), [
    (2, 8, 7), (4, 4, 14), (2, 4, 14), (6, 40, 30), (2, 1.5, 30)])
def test_the_step_follows_from_the_number_of_rows(years, per_day, days):
    x = _years(_admissions(per_day=per_day, start="2015-01-01", end=f"{2014 + years}-12-31")[
        "admitted"])
    edges = count_grid(x, True, weeks=True)
    assert np.median(np.diff(edges)) * 365.25 == pytest.approx(days, abs=1)
    if days < 20:  # whole weeks that begin with the first day of the table, at midnight
        assert set(np.diff(day_numbers(edges))) == {days}
        assert np.histogram(x, edges)[0][0] == (x < x.min() + (days - 0.5) / 365).sum()
    assert np.median(np.diff(count_grid(x, True))) * 365.25 == pytest.approx(30.4, abs=1)


def test_where_only_the_month_is_known_months_are_counted():
    """A third of the dates are the first of a month, since nobody knew the day."""
    day = pd.to_datetime(_admissions()["admitted"])
    unknown = np.random.default_rng(0).random(day.size) < 0.33
    day = day.where(~unknown, day.dt.to_period("M").dt.start_time)
    step = np.diff(count_grid(_years(day), True, weeks=True)) * 365.25
    assert step.min() > 27 and step.max() < 32


def test_weekends_make_no_pattern_in_the_number_of_rows():
    """No admissions at weekends: every step has as many of them as any other."""
    days = pd.date_range("2018-01-01", "2019-12-31", freq="D")
    x = np.repeat(_years(days[days.dayofweek < 5]), 12)
    assert set(np.histogram(x, count_grid(x, True, weeks=True))[0][:-1]) == {60}
    at, end = _years(["2018-07-11", "2018-09-20"])
    edges = count_edges(x, True, at, end, weeks=True)
    rows, week = np.histogram(x, edges)[0][:-1], np.diff(day_numbers(edges))[:-1] == 7
    assert set(rows[week]) == {60} and (~week).sum() == 1  # the last one of the 71 days has 8
    assert np.abs(edges - at).min() < 1e-8 and np.abs(edges - end).min() < 1e-8


@pytest.mark.parametrize("a_day, days", [(1, 900), (2, 900), (3, 1500), (24, 1500)])
def test_as_many_rows_on_every_day_are_no_event(a_day, days):
    """A month of a leap year is no shorter than that of another year, and where a calendar makes
    the rows there is no chance that could say how small a change is still one."""
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"date": pd.date_range("2019-01-01", periods=days).repeat(a_day),
                       "amount": rng.normal(size=days * a_day)})
    table = build_table(df)
    found = {t.kind: t for t in run_job(table, Job("arrivals", "date", (ROWS,)), rng,
                                        replicas=199)}
    assert {k for k, t in found.items() if t.p_value <= 0.05} == set()
    x = table["date"].values
    z = counts(x, count_edges(x, True), dated=True)
    assert np.ptp(z) < 1e-9


@pytest.mark.parametrize("until, headline", [
    ("2023-01-01", "The number of rows jumps in Mar 2021"),
    ("2021-08-01", "A temporary rise in the number of rows from Mar 2021 to Jul 2021")])
def test_a_second_row_on_every_day_is_an_event(until, headline):
    days = pd.date_range("2019-01-01", "2022-12-31")
    two = (days >= "2021-03-01") & (days < until)
    df = pd.DataFrame({"date": days.repeat(1 + two)})
    df["amount"] = np.random.default_rng(1).normal(size=len(df))
    assert [f.headline for f in _sweep(df, designs=["arrivals"]).found] == [headline]


def test_a_product_that_comes_and_goes_slowly_was_not_there_for_a_while():
    """Before it there are no rows, and chance does nothing either. With as much noise there as in
    the months of its peak, no curve was worth its parameters, and two steps were."""
    months, start = np.arange(84), pd.Timestamp("2020-01-01")
    for seed in (12, 13, 15, 34):
        rng = np.random.default_rng([seed, 5])
        rows = np.repeat(months, rng.poisson(4 * np.exp(-0.5 * ((months - 50) / 5) ** 2)))
        others = np.repeat(months, rng.poisson(6, 84))
        k = np.concatenate([rows, others])
        df = pd.DataFrame({
            "date": [start + pd.DateOffset(months=int(i), days=int(d))
                     for i, d in zip(k, rng.integers(0, 28, k.size), strict=True)],
            "chip": ["new"] * rows.size + list(rng.choice(["a", "b", "c"], others.size))})
        found = _sweep(df, designs=["arrivals"]).found
        assert not [f.headline for f in found if f.headline.startswith("A temporary")]
