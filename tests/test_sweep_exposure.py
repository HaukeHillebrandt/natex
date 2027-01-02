"""Dates from which an amount matters more or less: the statistic alone, and as a design."""

import numpy as np
import pandas as pd
import pytest

from natex.sweep import exposure
from natex.sweep.columns import build_table
from natex.sweep.designs import plan, relations, run_job
from natex.sweep.exposure import (
    Amount,
    RowAmounts,
    UnitAmounts,
    amounts,
    computed_from,
    exposure_break,
    held,
    limits,
    slopes_of,
)


@pytest.fixture
def rng():
    return np.random.default_rng(0)


def people(rng, n=900, at=4.0, effect=0.0, curve=0.0, later=0.0, noise=0.0, years=8):
    """(month, outcome, amount) of rows that have an amount each; from ``at`` on it matters more.
    Whoever comes after that date may have other amounts (``later``)."""
    t = np.sort(np.floor(12 * years * rng.random(n)) / 12)
    a = rng.normal(size=n) + later * (t >= at)
    y = 0.5 * a + curve * a**2 + 0.3 * t + effect * a * (t >= at)
    return t, y + rng.normal(size=n) * np.exp(noise * a), a


def counties(rng, units=40, periods=24, at=12, effect=0.0, persistence=0.0, load=0.0, crisis=0.0):
    """(year, outcome, amount, unit) of units that keep their amount. ``load``: good and bad years
    count more for units with a large amount. ``crisis``: from ``at`` on every unit is better or
    worse off for good, by its own luck."""
    a = rng.gamma(2.0, 1.0, units)
    z = (a - a.mean()) / a.std()
    e = rng.normal(size=(units, periods))
    for k in range(1, periods):
        e[:, k] += persistence * e[:, k - 1]
    common = np.cumsum(rng.normal(0, 0.3, periods))
    y = rng.normal(0, 3, (units, 1)) + 0.4 * a[:, None] + common + e + np.outer(
        z, load * rng.normal(size=periods) + effect * (np.arange(periods) >= at))
    if crisis:
        y += rng.normal(0, crisis, (units, 1)) * (np.arange(periods) >= at)
    unit = np.repeat(np.arange(units), periods)
    return np.tile(np.arange(periods), units).astype(float), y.ravel(), a[unit], unit


def false_alarms(make, seeds, level=0.05, **kw):
    out = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        t, y, a, *unit = make(rng)
        tests = exposure_break(t, y, a, rng, unit=unit[0] if unit else None, **kw).tests
        out += [r.p_value <= level for r in tests.values()]
    return np.mean(out)


# ---------------------------------------------------------------------------------------
# slopes
# ---------------------------------------------------------------------------------------


def test_slopes_are_those_of_a_regression_with_everything_in_it(rng):
    """A level and a slope for every period, and one curve for all of them."""
    n, periods = 700, 12
    b, a = np.sort(rng.integers(0, periods, n)), rng.normal(size=n)
    y = 3 + 0.4 * a + 0.2 * b + rng.normal(size=n)
    shared = RowAmounts(b.astype(float), a)
    fit = shared.regress(y - y.mean(), np.ones(shared.shape))
    assert fit.bends == 0  # nothing here is bent
    each = np.array([np.polyfit(np.clip(a, *limits(a))[b == k], y[b == k], 1)[0]
                     for k in range(periods)])
    np.testing.assert_allclose(fit.theta[:, 0] / shared.unit, each, atol=1e-10)
    left = shared.left_over(y - y.mean(), fit)
    assert np.abs(np.bincount(b, left)).max() < 1e-9
    assert float((left**2).sum()) == pytest.approx(float(fit.rest.sum()))


def test_units_have_a_level_of_their_own(rng):
    """The same as a regression with a dummy for every unit, also when units come and go."""
    t, y, a, unit = counties(rng, units=16, periods=11)
    here = rng.random(t.size) < 0.8
    t, y, a, unit = t[here], y[here], a[here], unit[here]
    s = UnitAmounts(t, a, unit).slopes(y)
    b, w = t.astype(int), s.cells.weight[unit, t.astype(int)]
    near = np.clip(a, *limits(s.cells.amount if s.cells.amount.size > 16 else np.unique(a)))
    X = np.zeros((t.size, 16 + 10 + 10))
    X[np.arange(t.size), unit] = 1
    for k in range(1, 11):
        X[b == k, 15 + k], X[b == k, 25 + k] = 1, near[b == k]
    beta = np.r_[0.0, np.linalg.lstsq(X * np.sqrt(w)[:, None], y * np.sqrt(w), rcond=None)[0][26:]]
    np.testing.assert_allclose(s.slope - s.slope.mean(), beta - beta.mean(), atol=1e-6)


def test_a_yes_no_amount_gives_the_gap_between_the_two_groups(rng):
    n = 800
    t, g = np.sort(rng.integers(0, 14, n)).astype(float), (rng.random(n) < 0.4).astype(float)
    y = 2 + g + rng.normal(size=n)
    shared = RowAmounts(t, g)
    slope = shared.regress(y - y.mean(), np.ones(shared.shape)).theta[:, 0] / shared.unit
    gap = [y[(t == k) & (g == 1)].mean() - y[(t == k) & (g == 0)].mean() for k in range(14)]
    np.testing.assert_allclose(slope, gap, atol=1e-10)


def test_a_period_in_which_everybody_has_the_same_amount_has_no_slope(rng):
    """Its squares around the average leave a remainder of 1e-17, and that is no variation: where
    most periods were like that, every remainder counted and the slope was noise over noise."""
    t = np.repeat(np.arange(30.0), 20)
    a = np.where(t < 12, rng.normal(size=t.size), 0.1)
    shared = RowAmounts(t, a)
    assert list(np.flatnonzero(shared.keep)) == list(range(12))
    slope = shared.slopes(a + rng.normal(size=t.size)).slope
    assert slope.size == 12 and np.abs(slope).max() < 5
    shared = RowAmounts(t, np.where(t < 9, a, 0.1))
    assert shared.reason == "only 9 periods with different amounts (need 10)"


def test_a_giant_does_not_decide_alone(rng):
    t, y, a = people(rng)
    a = np.exp(a)
    a[100], y[100] = 1e6, 1e4
    low, high = limits(a)
    assert low == a.min() and high < 30
    slope = slopes_of(t, y, a).slope
    a[100] = 1e3
    np.testing.assert_allclose(slopes_of(t, y, a).slope, slope)


# ---------------------------------------------------------------------------------------
# the search
# ---------------------------------------------------------------------------------------


def test_the_date_from_which_an_amount_matters_more(rng):
    found = exposure_break(*people(rng, effect=0.8), rng).tests["jump"]
    assert found.p_value < 0.001
    assert found.cutoff_ci[0] <= 4.0 <= found.cutoff_ci[1] and abs(found.cutoff - 4) < 0.5


def test_the_date_for_units_that_keep_their_amount(rng):
    t, y, a, unit = counties(rng, effect=1.0)
    found = exposure_break(t, y, a, rng, unit=unit).tests["jump"]
    assert found.p_value < 0.001 and abs(found.cutoff - 12) <= 1


def test_dated_rows_give_the_day(rng):
    n = 3000
    t, a = np.sort(rng.uniform(0, 5, n)), rng.normal(size=n)
    y = 0.2 * a + 1.0 * a * (t >= 2.345) + 0.5 * rng.normal(size=n)
    found = exposure_break(t, y, a, rng).tests["jump"]
    assert found.gap[0] < found.cutoff == found.gap[1]
    assert abs(found.cutoff - 2.345) < 0.02
    assert found.cutoff_ci[0] <= 2.345 <= found.cutoff_ci[1] < 2.4


def test_an_amount_that_begins_to_matter_bit_by_bit_is_a_bend(rng):
    t, y, a = people(rng, n=2500)
    y = y + 1.0 * a * np.clip(t - 4, 0, None)
    tests = exposure_break(t, y, a, rng).tests
    assert tests["kink"].p_value < 0.001 and tests["kink"].gain > tests["jump"].gain


@pytest.mark.parametrize("case", [
    dict(), dict(curve=0.4, later=0.8), dict(noise=0.7),
], ids=["plain", "a curve, and other amounts later", "noise grows with the amount"])
def test_rows_without_an_effect_are_rarely_clear(case):
    """Of 80 answers 9 or more below 0.05 would be rarer than 1 in 70. Where the outcome is a curve
    of the amount and later rows have larger amounts, the plain slope does change."""
    assert false_alarms(lambda rng: people(rng, n=600, **case), range(40)) < 9 / 80


@pytest.mark.parametrize("case", [
    dict(), dict(persistence=1.0), dict(load=0.4), dict(crisis=1.5),
], ids=["independent", "random walks", "good years help large ones", "a crisis hits each by luck"])
def test_units_without_an_effect_are_rarely_clear(case):
    """Where good years help large ones the amount does matter, but anew in every year: that is no
    break. After a crisis the slope does break, but so it does for any other amount."""
    assert false_alarms(lambda rng: counties(rng, units=25, **case), range(40)) < 9 / 80


def test_a_curve_and_other_amounts_move_the_plain_slope(rng):
    """Why the common curve is taken out: without it nearly every such table breaks."""
    t, y, a = people(rng, n=1500, curve=0.4, later=0.8)
    plain = [np.polyfit(a[side], y[side], 1)[0] for side in (t < 4, t >= 4)]
    assert plain[1] - plain[0] > 0.4
    slope = slopes_of(t, y, a)
    late = slope.start >= 4
    assert abs(slope.slope[late].mean() - slope.slope[~late].mean()) < 0.15


def test_a_town_that_has_a_good_year_makes_its_rows_alike(rng):
    """Then the rows inside a period do not show how uncertain a slope is."""
    n, town = 1200, np.repeat(np.arange(24), 50)
    t = rng.integers(0, 20, n).astype(float)
    a = rng.normal(size=24)[town] + 0.3 * rng.normal(size=n)
    y = rng.normal(size=n) + 1.0 * rng.normal(size=(24, 20))[town, t.astype(int)]
    assert slopes_of(t, y, a, places=[town]).noise is None
    assert slopes_of(t, y, a, places=[rng.permutation(town)]).noise is not None


def test_what_cannot_be_answered_says_why(rng):
    t, y, a = people(rng)
    assert "only 40 complete rows" in slopes_of(t[:40], y[:40], a[:40])
    assert slopes_of(t, y, np.ones(t.size)) == "nearly all rows have the same amount"
    few = np.where(rng.random(t.size) < 0.01, 5.0, 1.0)
    assert slopes_of(t, y, few) == "nearly all rows have the same amount"
    assert "only 8 periods" in slopes_of(np.floor(t), y, a)
    t, y, a, unit = counties(rng, units=11)
    assert "only 11 units" in slopes_of(t, y, a, unit)
    assert "only 0 units" in slopes_of(np.zeros(t.size), y, a, unit)
    assert slopes_of(t, y, np.ones(t.size), unit) == "only 11 units that are seen twice or more " \
        "(need 12)"
    result = exposure_break(np.zeros(0), np.zeros(0), np.zeros(0), rng)
    assert all(np.isnan(r.p_value) and r.reason for r in result.tests.values())


def test_an_outcome_that_units_and_periods_explain_has_no_slope(rng):
    """The age of a county grows by one every year, whatever it has."""
    t, _, a, unit = counties(rng)
    result = exposure_break(t, 100.0 * unit + t, a, rng, unit=unit)
    assert all(np.isnan(r.p_value) and "does not differ" in r.reason
               for r in result.tests.values())


def test_missing_values_leave_out_their_row(rng):
    t, y, a = people(rng, effect=0.6)
    gone = rng.random((3, t.size)) < 0.05
    holes = [np.where(g, np.nan, v) for g, v in zip(gone, (t, y, a))]
    all_there = ~gone.any(axis=0)
    one = exposure_break(*holes, np.random.default_rng(1))
    two = exposure_break(t[all_there], y[all_there], a[all_there], np.random.default_rng(1))
    assert one.tests["jump"] == two.tests["jump"]
    assert one.tests["jump"].n == one.series.rows.sum() <= all_there.sum()


def test_outcomes_of_the_same_rows_share_what_they_can(rng):
    t, y, a = people(rng, effect=0.6)
    known = {}
    first = exposure_break(t, rng.normal(size=t.size), a, rng, known=known)
    alone = exposure_break(t, y, a, np.random.default_rng(3))
    again = exposure_break(t, y, a, np.random.default_rng(3), known=known)
    assert len(known) == 1 and first.tests["jump"].p_value > 0.01
    assert alone.tests == again.tests


# ---------------------------------------------------------------------------------------
# which questions a table is asked
# ---------------------------------------------------------------------------------------


def by_county(rng, effect=0.0, **kw):
    """Counties with a share of low wages that never changes, and what else is known of them."""
    t, y, a, unit = counties(rng, effect=effect, **kw)
    size = unit.max() + 1
    state = np.array(["Ohio", "Iowa", "Utah", "Maine"])[unit % 4]
    pay = 20 + rng.normal(0, 2, size)[unit] + 0.2 * t + rng.normal(0, 0.3, t.size)
    return pd.DataFrame({
        "county": [f"{s} {u:02d}" for s, u in zip(state, unit)], "year": 1990 + t.astype(int),
        "low wage share": (10 + 5 * a).round(1), "hourly pay": pay.round(2),
        "jobs": (100 + 3 * y).round(2), "rain": rng.gamma(9, 80, t.size).round()})


def flats(rng, n=1500, effect=0.0, at=4.0):
    """Flats with a size and a rent; from ``at`` on every square metre costs more."""
    t = np.sort(np.floor(12 * 8 * rng.random(n)))
    size = rng.gamma(12, 6, n).round()
    rent = 300 + 0.5 * t + (8 + effect * (t >= 12 * at)) * size + rng.normal(0, 90, n)
    return pd.DataFrame({"month": pd.date_range("2012-01-01", periods=96, freq="MS")[
        t.astype(int)].strftime("%Y-%m-%d"), "size": size, "rent": rent.round(),
        "floor": rng.integers(0, 9, n), "garden": rng.random(n) < 0.3})


def asked(df, **kw):
    """(amount, unit) -> outcomes of every question about an amount."""
    jobs = plan(build_table(df), designs=["exposure"], **kw)
    assert {j.design for j in jobs} <= {"exposure"}
    return {(j.group, j.unit): set(j.targets) for j in jobs}


def test_units_are_asked_about_what_they_keep(rng):
    table = build_table(by_county(rng))
    kept, left = amounts(table, relations(table), table["year"])
    assert kept[0] == Amount("low wage share", "county")
    assert left == {"what every county had at first says little about what it has later": ["rain"]}
    todo = asked(by_county(rng))
    assert todo["low wage share", "county"] == {"hourly pay", "jobs", "rain"}
    assert "low wage share" not in todo.get(("hourly pay", "county"), set())  # it never changes


def test_an_amount_that_changes_counts_as_it_was_at_first(rng):
    """Later values may already answer what happened. They only tell whether pay moves in
    percent."""
    df = by_county(rng)
    table = build_table(df)
    a = held(table, "year", "hourly pay", "county")
    early = df.year < 1993  # an eighth of 24 years
    assert np.isnan(a[early]).all() and np.isfinite(a[~early]).all()
    first = df[early].groupby("county")["hourly pay"].mean()
    np.testing.assert_allclose(a[~early], first[df.county[~early]])
    later = df.loc[~early, "hourly pay"].to_numpy()
    df.loc[~early, "hourly pay"] = rng.permutation(later) + 2.0
    np.testing.assert_array_equal(held(build_table(df), "year", "hourly pay", "county"), a)


def test_an_amount_that_never_changes_counts_everywhere(rng):
    df = by_county(rng)
    known = df["low wage share"].copy()
    df.loc[rng.random(len(df)) < 0.5, "low wage share"] = np.nan  # known from some years
    np.testing.assert_allclose(held(build_table(df), "year", "low wage share", "county"), known)


def test_the_units_are_those_that_keep_the_amount(rng):
    """Every county has the tax of its state, so states are independent and not counties."""
    df = by_county(rng, units=60)
    state = df.county.str.split().str[1].astype(int) % 15
    df["state"] = np.array([f"S{k:02d}" for k in range(15)])[state]
    df["tax"] = rng.gamma(4, 2, 15).round(2)[state]
    table = build_table(df)
    kept, _ = amounts(table, relations(table), table["year"])
    assert {a.key: a.unit for a in kept}["tax"] == "state"
    assert {a.key: a.unit for a in kept}["low wage share"] == "county"


def test_rows_with_amounts_of_their_own_are_asked_once_about_every_pair(rng):
    """Larger flats became dearer, dearer flats became larger: one fact, one question."""
    todo = asked(flats(rng, effect=2.0))
    assert {unit for _, unit in todo} == {None}
    pairs = [frozenset((a, y)) for (a, _), keys in todo.items() for y in keys]
    assert len(pairs) == len(set(pairs))
    assert {frozenset(p) for p in (("size", "rent"), ("size", "floor"), ("rent", "floor"),
                                   ("size", "garden"))} <= set(pairs)
    assert "rent" in todo["size", None]  # rents rise with time, sizes hardly do


def test_a_rank_among_ever_more_rows_is_no_amount(rng):
    """Place 50 is the last of fifty, and later on among the first of a thousand."""
    df = flats(rng, n=600)
    df["rank by size"] = [1 + int((df["size"][:i] > x).sum()) for i, x in enumerate(df["size"])]
    table = build_table(df)
    found, left = amounts(table, relations(table), table["month"])
    assert "rank by size" not in {a.key for a in found} and "size" in {a.key for a in found}
    assert left == {"a rank says something else when more rows have come in": ["rank by size"]}
    towns = by_county(rng)  # a rank that a town keeps is another matter
    towns["rank"] = (
        towns.groupby("county")["low wage share"].transform("first").rank(method="dense")
    )
    assert ("rank", "county") in asked(towns)


def test_what_was_computed_from_the_outcome_is_not_its_cause(rng):
    """Towns whose jobs grew from 1990 to 2013 have more jobs later. That is no discovery."""
    df = by_county(rng)
    jobs = df.pivot(index="county", columns="year", values="jobs")
    df["job growth"] = df["county"].map((jobs[2013] - jobs[1990]).round(1))
    df["usual jobs"] = df["county"].map(jobs.mean(axis=1).round(1))
    df["job growth in percent"] = df["county"].map((100 * jobs[2013] / jobs[1990] - 100).round(1))
    todo = asked(df)
    for name in ("job growth", "usual jobs", "job growth in percent"):
        assert todo[name, "county"] == {"hourly pay", "rain"}, name
    assert "jobs" in todo["low wage share", "county"]


@pytest.mark.parametrize("name", ["first", "last", "growth", "in 2005", "largest", "sum"])
def test_an_amount_that_knows_the_luck_of_an_outcome_was_computed_from_it(rng, name):
    """Also where units come and go, and never because the outcome follows an amount closely."""
    t, y, a, unit = counties(rng, units=50, effect=4.0)
    first = rng.integers(0, 12, 50)
    seen = (t >= first[unit]) & (t < (first + rng.integers(8, 24, 50))[unit]) & (
        rng.random(t.size) < 0.95)
    df = pd.DataFrame({"t": t, "y": y, "unit": unit})[seen]
    each = df.groupby("unit")["y"]
    made = {"first": each.first(), "last": each.last(), "growth": each.last() - each.first(),
            "in 2005": df[df.t == 15].set_index("unit")["y"], "largest": each.max(),
            "sum": each.sum()}[name].round(2).reindex(range(50)).to_numpy()
    assert computed_from(t[seen], y[seen], made[unit][seen], unit[seen])
    for noise in (1.0, 0.02):  # an amount that says nearly everything knows no luck
        close = 3 * a * (t >= 12) + noise * y
        assert not computed_from(t[seen], close[seen], a[seen], unit[seen])
    assert not computed_from(t[seen], (3 * a * (t >= 12) + t)[seen], a[seen], unit[seen])


def test_two_groups_that_are_compared_anyway_are_no_second_question(rng):
    df = flats(rng)
    every = {(j.design, j.group, k) for j in plan(build_table(df)) for k in j.targets}
    assert ("did", "garden", "rent") in every
    assert not any(d == "exposure" and k == "garden" for d, _, k in every)
    named = {(j.design, j.group, k) for j in plan(build_table(df), targets=["garden"])
             for k in j.targets}
    assert ("exposure", "size", "garden") in named  # somebody wants to know


def test_a_table_that_is_too_small_for_any_amount_is_not_asked(rng):
    """Unless somebody asks for it. Then the reason is told."""
    def planned(df, **kw):
        return [j for j in plan(build_table(df), **kw) if j.design == "exposure"]

    few_rows, few_towns = flats(rng, n=59), by_county(rng, units=11)
    for df, name in ((few_rows, "size"), (few_towns, "low wage share")):
        assert not planned(df)
        assert planned(df, designs=["exposure"]) and planned(df, groups=[name])
    assert planned(flats(rng, n=90)) and planned(by_county(rng, units=12))


def test_somebody_may_name_the_amount(rng):
    todo = asked(flats(rng), groups=["rent"])
    assert set(todo) == {("rent", None)} and "size" in todo["rent", None]
    jobs = plan(build_table(by_county(rng)), groups=["rain"], designs=["exposure"])
    assert [(j.group, j.unit) for j in jobs] == [("rain", "county")]  # as it was at first
    yes_no = plan(build_table(flats(rng)), groups=["garden"])
    assert not any(j.design == "exposure" for j in yes_no)


def test_what_follows_from_another_column_is_no_outcome(rng):
    df = flats(rng)
    df["size in feet"] = (df["size"] * 10.7639).round(1)
    df["months since 2012"] = (pd.to_datetime(df.month) - pd.Timestamp("2012-01-01")).dt.days // 30
    todo = asked(df)
    assert not any("size" in {a, *ys} and "size in feet" in {a, *ys}
                   for (a, _), ys in todo.items())
    assert not any("months since 2012" in {a, *ys} for (a, _), ys in todo.items())


def test_a_wide_table_is_asked_about_its_steadiest_amounts(rng, monkeypatch):
    monkeypatch.setattr(exposure, "MOST_AMOUNTS", 2)
    table = build_table(flats(rng, effect=2.0))
    kept, left = amounts(table, relations(table), table["month"])
    assert len(kept) == 2 and list(left.values()) == [["rent"]]
    assert "more than 2 amounts" in next(iter(left))
    some, left = amounts(table, relations(table), table["month"], [table["rent"]])
    assert [a.key for a in some] == ["rent"] and not left


def test_a_job_is_answered_with_a_jump_and_a_bend(rng):
    table = build_table(flats(rng, effect=6.0))
    job = next(j for j in plan(table, designs=["exposure"]) if j.group == "size")
    tests = run_job(table, job, rng)
    assert len(tests) == 2 * len(job.targets)
    found = min(tests, key=lambda t: t.p_value)
    assert (found.target, found.kind, found.group, found.unit) == ("rent", "jump", "size", None)
    assert found.p_value < 0.001 and found.cutoff == pytest.approx(2016.0, abs=0.1)
    assert found.n == len(table["size"].values) == found.rows
    table = build_table(by_county(rng, effect=2.0, units=60))
    job = next(j for j in plan(table, designs=["exposure"]) if j.group == "low wage share")
    found = min(run_job(table, job, rng), key=lambda t: t.p_value)
    assert (found.target, found.unit, found.cutoff) == ("jobs", "county", 2002)


def test_a_date_that_somebody_names_is_tested_alone(rng):
    table = build_table(flats(rng, effect=6.0))
    job = next(j for j in plan(table, designs=["exposure"], groups=["size"], targets=["rent"],
                               at=[("month", 2016.0, "a new law")]))
    assert job.at == 2016.0
    found = next(t for t in run_job(table, job, rng) if t.kind == "jump")
    assert found.p_value < 1e-4 and found.label == "a new law" and found.cutoff == 2016.0


def test_the_season_of_a_slope_is_no_break(rng):
    """Large shops sell more before Christmas, every year."""
    n = 6000
    month = np.sort(rng.integers(0, 96, n))
    size = rng.gamma(12, 6, n).round()
    sales = 50 + (2 + 3.0 * (month % 12 >= 10)) * size + rng.normal(0, 60, n)
    df = pd.DataFrame({"month": pd.date_range("2012-01-01", periods=96, freq="MS")[month].strftime(
        "%Y-%m-%d"), "size": size, "sales": sales.round()})
    table = build_table(df)
    v = exposure.outcome_of(table, "month", "sales", table["size"].values, None)
    assert v.season == "year"
    late = month % 12 >= 10
    slopes = [np.polyfit(size[m], v.values[m], 1)[0] for m in (late, ~late)]
    assert slopes[0] == pytest.approx(slopes[1], abs=0.25)
