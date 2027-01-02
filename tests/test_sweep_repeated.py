"""A number that a table only repeats was measured once."""

import sys
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from natex.sweep.columns import build_table
from natex.sweep.designs import Job, run_job
from natex.sweep.repeated import CARRIED, readings
from natex.sweep.runner import sweep

ROBOTS = [9, 9, 9, 9, 554, 554, 554, 4255, 6270, 6270, 11000, 18000]


@pytest.mark.parametrize("y, at, top, numbers", [
    (ROBOTS, 4, None, 6),  # a firm that says how many it has built whenever it likes
    ([138] * 6 + [1205] * 6, 6, None, 2),
    ([2.5] * 7 + [3.25] * 9 + [4.5] * 5, 7, None, 3),  # a price that somebody sets
])
def test_what_is_carried_on_counts_once(y, at, top, numbers):
    assert readings(np.array(y, float), top, at).sum() == numbers


@pytest.mark.parametrize("y, at, top", [
    ([12, 15, 11, 14, 31, 29, 35, 30], 4, None),
    ([78.8, 78.8, 78.9, 78.8, 78.8, 77.0, 77.1, 77.1, 77.0], 5, None),  # rounded to a tenth
    ([1, 1, 1, 1, 2, 1, 1, 1, 9, 12, 11, 9], 8, None),  # a count as small as that repeats itself
    ([0] * 12 + [51, 74, 62, 88], 12, None),  # nothing stays nothing
    ([100.0] * 12 + [62.3, 55.1, 71.9, 60.2], 12, 100.0),  # and all stays all
    ([0, 0, 0, 0, 1, 1, 1, 1, 1], 4, None),
])
def test_what_comes_out_the_same_may_still_have_been_measured(y, at, top):
    assert readings(np.array(y, float), top, at) is None


@pytest.mark.parametrize("unit", [1, 0.5, 2, 2.5, 0.25])
def test_a_scale_of_halves_or_quarters_is_as_rough_as_one_of_whole_numbers(unit):
    """The same ratings in points, half points and quarter points, measured anew every time."""
    y = np.array([7, 7, 7, 8, 7, 7, 7, 7, 7, 13, 13, 12, 13, 13, 13, 13, 13, 13], float)
    assert readings(y * unit, None, 9) is None


@pytest.mark.parametrize("before, after", [
    (51, 76), (50, 75), (125, 150), (7.25, 8.5), (10, 20), (200, 300)])
def test_two_round_prices_are_no_scale_of_round_numbers(before, after):
    """Whoever sets a price likes round numbers. Two of them do not show that it was measured in
    steps of 25."""
    y = np.repeat([before, after], 12).astype(float)
    assert readings(y, None, 12).sum() == 2


def _quarters(**columns) -> pd.DataFrame:
    n = len(next(iter(columns.values())))
    days = pd.date_range("2018-01-01", periods=n, freq="QS").strftime("%Y-%m-%d")
    return pd.DataFrame({"date": days, **columns})


@pytest.mark.parametrize("robots, words", [
    ([138] * 7 + [1205] * 7, "before that date one and the same number, 138, stands in 7 periods"),
    ([40] * 4 + [44] * 4 + [610] * 5 + [655] * 4, "only 2 numbers stand in"),
    ([41.5] * 4 + [44.25] * 4 + [610.5] * 5 + [655.75] * 4, "only 2 numbers stand in"),
])
def test_a_step_between_repeated_numbers_is_weak(robots, words):
    r = sweep(_quarters(robots=robots), rng=np.random.default_rng(0), replicas=199)
    assert r.found and {f.grade for f in r.found} == {"weak"}
    said = [c for f in r.found for c in f.checks if c.name == CARRIED and not c.passed]
    assert any(words in c.detail for c in said), said


@pytest.mark.parametrize("name", ["strength", "log10 strength"])
def test_a_table_of_logarithms_is_rounded_as_it_is_printed(name):
    """Measured every quarter and rounded to a tenth: what the column is called changes nothing."""
    y = [6.1, 6.1, 6.1, 6.2, 6.1, 6.1, 6.1, 6.1, 6.1, 7.3, 7.3, 7.2, 7.3, 7.3, 7.3, 7.3, 7.3, 7.3]
    r = sweep(_quarters(**{name: y}), rng=np.random.default_rng(0), replicas=199)
    assert r.found[0].grade == "moderate"
    assert CARRIED not in {c.name for c in r.found[0].checks}


@pytest.mark.parametrize("days, weak", [("regular", True), ("random", False)])
def test_what_appears_one_by_one_carries_nothing_on(days, weak):
    """60 products, each with a price of its own. A law caps the price of the later ones."""
    g, n = np.random.default_rng(0), 60
    day = np.arange(n) * 30 if days == "regular" else np.sort(g.choice(n * 30, n, replace=False))
    price = np.where(day >= 900, 35, g.choice([49, 59, 69, 79, 99], n, p=[.1, .1, .6, .1, .1]))
    df = pd.DataFrame({"launched": pd.Timestamp("2015-01-01") + pd.to_timedelta(day, "D"),
                       "price": price})
    r = sweep(df, rng=g, replicas=199)
    assert r.found[0].headline.startswith("A drop in price")
    assert (r.found[0].grade == "weak") is weak


@pytest.mark.parametrize("unit, first", [("month", "2008"), ("year", "1890")])
def test_things_of_which_only_the_month_is_known_are_things(unit, first):
    """60 drugs, each of them admitted in a month (or year) of its own, and a law caps the price of
    the later ones. All gaps are whole months, and still no price is carried on: the usual one comes
    back again and again after others."""
    g = np.random.default_rng(0)
    when = np.sort(g.choice(130, 60, replace=False))  # no two at the same time
    price = np.where(when >= 70, 24.9, g.choice([12.5, 36.5, 39.5, 44.5], 60, p=[.05, .1, .75, .1]))
    df = pd.DataFrame({unit: [str(pd.Period(first, unit[0].upper()) + int(k)) for k in when],
                       "drug": [f"drug {k}" for k in g.permutation(60)], "price": price})
    r = sweep(df, rng=g, replicas=199, designs=["its"], targets=["price"])
    assert r.found[0].headline.startswith("A drop in price") and r.found[0].grade != "weak"


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("gone", ["numbers", "rows"])
def test_quarters_of_which_some_are_missing_are_quarters(gone, seed):
    """Two numbers before and two after, and six of the 24 quarters are empty or not listed."""
    df = _quarters(robots=np.repeat([912.4, 947.1, 2731.9, 2688.3], [7, 5, 6, 6]),
                   staff=np.round(np.random.default_rng(9).normal(50, 5, 24), 1))
    empty = np.random.default_rng(seed).choice(24, 6, replace=False)
    df = df.drop(empty) if gone == "rows" else df.assign(
        robots=df.robots.mask(df.index.isin(empty)))
    r = sweep(df, rng=np.random.default_rng(0), replicas=199, targets=["robots"])
    assert r.found and {f.grade for f in r.found} == {"weak"}
    assert any(c.name == CARRIED and "only 2 numbers stand in" in c.detail
               for f in r.found for c in f.checks)


def test_a_group_has_the_numbers_of_all_periods_its_change_is_measured_with():
    """Ten firms over 40 quarters. The robots of one are counted anew about every third quarter:
    only three of its six numbers before the change lie right beside it."""
    g, n = np.random.default_rng(6), 40

    def wave():
        return 6 * np.sin(np.arange(n) / 4) + g.normal(0, 2, n)

    others = [_quarters(robots=np.round(100 + 5 * k + wave(), 1)).assign(firm=f"firm {k}")
              for k in range(9)]
    fresh, new = np.where(np.arange(n) < 20, 110, 150) + wave(), g.random(n) < 0.36
    new[[0, 20]] = True
    last = np.maximum.accumulate(np.where(new, np.arange(n), 0))
    df = pd.concat([*others, _quarters(robots=np.round(fresh[last], 1)).assign(firm="Zeta")])
    best = sweep(df, rng=np.random.default_rng(0), replicas=199, designs=["did"],
                 groups=["firm = Zeta"]).found[0]
    said = next(c for c in best.checks if c.name == CARRIED)
    assert said.passed and "6 of them before that date and 7 after" in said.detail, said


def test_one_period_cannot_show_the_same_number_twice():
    price = [41.5] * 4 + [43.0] * 3 + [44.5] * 2 + [45.0] * 3 + [99.5] + [45.0] * 4 + [46.5] * 7
    r = sweep(_quarters(price=price), rng=np.random.default_rng(0), replicas=199)
    said = [c.detail for f in r.found for c in f.checks if c.name == CARRIED]
    assert said and all("in 1 periods" not in s for s in said)
    assert any("at that time there is one number only, 99.5" in s for s in said), said


def test_a_number_that_is_looked_up_often_enough_keeps_its_grade():
    """Ten numbers before and ten after a step, each of them repeated once or twice."""
    g = np.random.default_rng(3)
    numbers = np.round(np.where(np.arange(20) < 10, 400, 900) + g.normal(0, 30, 20), 2)
    r = sweep(_quarters(robots=np.repeat(numbers, g.integers(2, 4, 20))),
              rng=np.random.default_rng(0), replicas=199)
    best = r.found[0]
    assert best.grade == "moderate" and [c.passed for c in best.checks if c.name == CARRIED] == [
        True]


def _shops(years: int, one_price: bool = False) -> pd.DataFrame:
    """Sixteen shops. The eight in the East keep their prices, and raise them by 10 in the same
    year. Those in the West change theirs now and then."""
    g, rows = np.random.default_rng(0), []
    for k in range(16):
        price = 21.1 if one_price and k < 8 else 20 + g.normal(0, 3)
        for i in range(years):
            if k >= 8 and g.random() < 0.4:
                price += g.normal(0, 1)
            rows.append((f"shop {k:02d}", "East" if k < 8 else "West", 1990 + i,
                         round(price + 10 * (k < 8 and i >= years // 2), 1)))
    return pd.DataFrame(rows, columns=["shop", "region", "year", "price"])


@pytest.mark.parametrize("years", [6, 9, 14])
def test_the_prices_of_eight_shops_are_eight_numbers(years):
    """For few years the search stopped with an error, because there is no window. For many it
    took the eight prices for one number, since their average never moves."""
    best = sweep(_shops(years), rng=np.random.default_rng(0), replicas=199).found[0]
    assert best.headline.startswith(f"A jump in price for East in {1990 + years // 2}, ")
    assert best.grade != "weak" and [c.passed for c in best.checks if c.name == CARRIED] == [True]


@pytest.mark.parametrize("digit", [-1e-13, 0.0, 1e-13])
def test_the_last_digit_does_not_decide_which_of_two_groups_changed(digit):
    """The gap of the East to the West is that of the West to the East with another sign, so both
    breaks are equally clear. On some machines the story was about "the others, but not West"."""
    runner, rng = sys.modules["natex.sweep.runner"], np.random.default_rng(0)
    table = build_table(_shops(14))
    west = next(t for t in run_job(table, Job("did", "year", ("price",), "region = West"), rng,
                                   replicas=199) if t.kind == "jump")
    west = replace(west, gain=west.gain * (1 + digit))
    told = runner._who_moved(table, [runner.Event(west, [west])], rng)
    assert [e.lead.group for e in told] == ["region = East"]


@pytest.mark.parametrize("years", [6, 14])
def test_one_price_in_eight_shops_is_one_number(years):
    best = sweep(_shops(years, True), rng=np.random.default_rng(0), replicas=199).found[0]
    said = next(c for c in best.checks if c.name == CARRIED)
    assert best.grade == "weak" and not said.passed
    assert "one and the same number, 21.1, stands in" in said.detail


def test_one_firm_whose_number_is_carried_on_did_not_leave_the_others():
    """Seven firms report every quarter, the eighth is looked up twice."""
    g = np.random.default_rng(1)
    frames = [_quarters(robots=np.round(np.exp(6 + 0.02 * np.arange(16) + g.normal(0, .05, 16))))
              .assign(firm=f"firm {k}") for k in range(7)]
    frames.append(_quarters(robots=[403] * 8 + [1611] * 8).assign(firm="Zeta"))
    r = sweep(pd.concat(frames, ignore_index=True), rng=np.random.default_rng(0), replicas=199)
    about = [f for f in r.found if "Zeta" in f.headline]
    assert about and {f.grade for f in about} == {"weak"}, [(f.grade, f.headline) for f in about]


def test_all_rows_or_none_is_no_number_that_is_carried_on():
    """In most months every new chip comes from one maker, and for half a year none does."""
    g = np.random.default_rng(0)
    month = np.repeat(np.arange(72), g.integers(1, 4, 72))
    other = np.isin(month, range(40, 46)) | (g.random(month.size) < 0.06)
    chips = pd.DataFrame({"released": pd.Timestamp("2018-01-01") + pd.to_timedelta(
        month * 30.44 + g.integers(0, 28, month.size), "D"),
        "maker": np.where(other, "Abacus", "Nimbus"), "chip": [f"c{i}" for i in range(month.size)]})
    r = sweep(chips, rng=np.random.default_rng(0), replicas=199)
    about = [f for f in r.found if "share of rows with maker" in f.headline]
    assert about and about[0].grade == "moderate", [f.headline for f in r.found]
    assert CARRIED not in {c.name for c in about[0].checks}
