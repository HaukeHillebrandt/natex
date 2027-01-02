"""More than one break in a column: a crisis has a beginning and an end, two laws two dates.

One break hides the other from a search that can only imagine one: no curve with a single break
describes the data much better than a smooth one. So the search allows for two, asks whether one
is not enough, and looks again on both sides of what it found.
"""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from natex.sweep.again import (
    Known,
    beyond,
    both_or_none,
    clearest,
    neighbours,
    only_ended,
    series_of,
    well_inside,
    without_odd_ones,
)
from natex.sweep.breaks import row_scanner, scan_breaks
from natex.sweep.columns import Variable, build_table
from natex.sweep.designs import Test as Asked
from natex.sweep.did import _gap_scanner, came_back, group_series
from natex.sweep.figures import lead_figure, support_figure
from natex.sweep.runner import _asked_again, sweep


def ar(rng, n, rho=0.3):
    e = rng.normal(size=n)
    for i in range(1, n):
        e[i] = rho * e[i - 1] + np.sqrt(1 - rho**2) * e[i]
    return e


def steps(rng, *breaks, n=120, rho=0.3):
    """A series with (position, size) of every step."""
    return ar(rng, n, rho) + sum(size * (np.arange(n) >= at) for at, size in breaks)


@pytest.mark.parametrize("second", [-2.0, 2.0])
def test_two_steps_do_not_hide_each_other(second):
    t, found, both = np.arange(120.0), 0, 0
    for seed in range(12):
        rng = np.random.default_rng(seed)
        out = scan_breaks(t, steps(rng, (40, 2.0), (80, second)), rng, serial=True, most=2,
                          kinds=("jump",), replicas=199)["jump"]
        found += out.p_value <= 0.05
        if out.pair is not None and out.pair[0].p_value <= 0.05:
            both += all(abs(p.cutoff - c) <= 5 for p, c in zip(out.pair, (40, 80)))
    assert found >= 8  # with one break only it is 1 to 6
    assert both >= 5


def test_one_step_is_not_told_as_two():
    t, two = np.arange(120.0), 0
    for seed in range(20):
        rng = np.random.default_rng(100 + seed)
        out = scan_breaks(t, steps(rng, (60, 2.5)), rng, serial=True, most=2,
                          kinds=("jump",), replicas=199)["jump"]
        two += out.p_value <= 0.05 and out.pair is not None and out.pair[0].p_value <= 0.05
        if out.p_value <= 0.05:
            assert abs(out.cutoff - 60) <= 6
    assert two <= 3


def test_a_trend_that_bends_twice_is_seen():
    """With one bend only, a trend that gets faster twice is a smooth curve."""
    t, found = np.arange(120.0), 0
    for seed in range(10):
        rng = np.random.default_rng(seed)
        bends = 0.12 * (np.clip(t - 40, 0, None) + np.clip(t - 80, 0, None))
        out = scan_breaks(t, bends + 0.1 * ar(rng, 120), rng, serial=True, most=2,
                          kinds=("kink",), replicas=199)["kink"]
        found += out.p_value <= 0.05 and out.pair is not None and all(
            abs(p.cutoff - c) <= 8 for p, c in zip(out.pair, (40, 80)))
    assert found >= 7


def test_an_s_curve_is_one_story_and_no_pair_of_bends():
    t, false = np.arange(120.0), 0
    for seed in range(20):
        rng = np.random.default_rng(seed)
        y = 4 / (1 + np.exp(-(t - 60) / 6)) + ar(rng, 120)
        false += scan_breaks(t, y, rng, serial=True, most=2, kinds=("kink",),
                             replicas=199)["kink"].p_value <= 0.05
    assert false <= 5  # 3; and 7 if two bends are only held against curves without an S


@pytest.mark.parametrize("seed", [31, 49])
def test_a_clear_step_stays_clear_when_two_are_allowed(seed):
    """One step is held against the noise around one step, not against that around the best two,
    which happen to gain a little more here. That made the p-value more than four times larger."""
    unit, year = (g.ravel() for g in np.meshgrid(np.arange(24), np.arange(1995.0, 2011.0)))
    law = (unit < 6).astype(float)
    rng = np.random.default_rng(seed)
    y = (rng.normal(0, 2.5, 24)[unit] + rng.normal(0, 0.8, unit.size) + 3 * law * (year >= 2004))
    gap = group_series(year, y, law, panel=True)
    one, two = (_gap_scanner(gap, ("jump",), None, most=most).scan(
        gap.difference, np.random.default_rng(0))["jump"].p_value for most in (1, 2))
    assert one < 0.01 and two <= 1.3 * one


@pytest.mark.parametrize("kind", ["jump", "kink"])
def test_smooth_curves_are_no_pair_of_breaks(kind):
    t, false = np.arange(120.0), 0
    for seed in range(30):
        rng = np.random.default_rng(seed)
        y = 2 * np.sin(2 * np.pi * (1 + seed % 2) * t / 120) + ar(rng, 120)
        out = scan_breaks(t, y, rng, serial=True, most=2, kinds=(kind,), replicas=199)[kind]
        false += out.p_value <= 0.05
    assert false <= 5


def test_two_cutoffs_along_an_age():
    found = 0
    for seed in range(8):
        rng = np.random.default_rng(seed)
        age = np.round(rng.uniform(16, 85, 3000), 1)
        y = 0.01 * age + 0.8 * (age >= 21) + 0.8 * (age >= 65) + rng.normal(size=age.size)
        out = scan_breaks(age, y, rng, most=2, kinds=("jump",), replicas=199)["jump"]
        found += out.p_value <= 0.01 and out.pair is not None and (
            abs(out.pair[0].cutoff - 21) < 1.5) and abs(out.pair[1].cutoff - 65) < 1.5
    assert found >= 7


def test_the_two_breaks_of_a_pair_are_told_like_any_other():
    rng = np.random.default_rng(3)
    y = steps(rng, (40, 4.0), (80, -4.0))
    out = scan_breaks(np.arange(120.0), y, rng, serial=True, most=2, kinds=("jump",))["jump"]
    first, second = out.pair
    assert first.cutoff < second.cutoff
    assert all(out.p_value <= t.p_value < 0.01 for t in out.pair)
    for t in out.pair:
        assert t.kind == "jump" and t.pair is None and t.reason is None
        assert t.cutoff_ci[0] <= t.gap[0] < t.cutoff <= t.cutoff_ci[1]
        assert t.n_left == t.n_right == 40  # each is measured with the rows up to the other one


@pytest.mark.parametrize("large, small", [((35, 5.0), (85, 1.7)), ((85, -5.0), (35, 1.7))])
def test_the_clear_one_of_two_breaks_is_not_as_doubtful_as_the_other(large, small):
    """That one break is not enough is a doubt about the small one. The large one is there without
    it, and nobody would describe the series by the small one alone."""
    seen = 0
    for seed in range(12):
        rng = np.random.default_rng(seed)
        out = scan_breaks(np.arange(120.0), steps(rng, large, small, rho=0.0), rng, serial=True,
                          most=2, kinds=("jump",), replicas=199)["jump"]
        if out.pair is None or not 0.002 < max(p.p_value for p in out.pair) <= 0.05:
            continue
        mine, other = sorted(out.pair, key=lambda p: abs(p.cutoff - large[0]))
        if abs(mine.cutoff - large[0]) <= 2:
            seen += 1
            assert mine.p_value < 1e-4 < other.p_value, seed
    assert seen >= 3


def test_nobody_looks_for_a_second_break_without_being_asked():
    rng = np.random.default_rng(3)
    y = steps(rng, (40, 4.0), (80, -4.0))
    assert scan_breaks(np.arange(120.0), y, rng, serial=True)["jump"].pair is None
    fixed = scan_breaks(np.arange(120.0), y, rng, serial=True, most=2, at=40.0)["jump"]
    assert fixed.pair is None and fixed.cutoff == 40


# ---------------------------------------------------------------------------------------
# whole tables
# ---------------------------------------------------------------------------------------


def monthly(rng, *breaks, n=120, **columns):
    return pd.DataFrame({"month": pd.date_range("2010-01-01", periods=n, freq="MS"),
                         "sales": steps(rng, *breaks, n=n), **columns})


def ages(rng, *breaks, n=3000):
    age = np.round(rng.uniform(16, 85, n), 1)
    deaths = 0.01 * age + rng.normal(size=n) + sum(s * (age >= at) for at, s in breaks)
    return pd.DataFrame({"age": age, "deaths": deaths})


def towns(rng, *breaks, n=4000):
    """Prices go up and down for everybody, and at some dates only in Ash."""
    years = rng.uniform(0, 10, n)
    town = rng.choice(["Ash", "Birch", "Cedar", "Doe"], n)
    price = np.sin(years) + rng.normal(size=n) + sum(
        s * ((years >= at) & (town == "Ash")) for at, s in breaks)
    return pd.DataFrame({"date": pd.Timestamp("2010-01-01") + pd.to_timedelta(
        np.round(365.25 * years), unit="D"), "town": town, "price": price})


def filings(rng, *breaks, n=120, base=30):
    pace = np.full(n, float(base))
    for at, times in breaks:
        pace[at:] *= times
    month = np.repeat(np.arange(n), rng.poisson(pace))
    start = pd.Timestamp("2010-01-01")
    days = [(start + pd.DateOffset(months=int(m))) + pd.Timedelta(days=int(d))
            for m, d in zip(month, rng.integers(0, 28, month.size))]
    return pd.DataFrame({"filed": days})


def told(out, *cutoffs, near):
    """The findings at these places, one for each, and how many there are elsewhere."""
    mine = [[f for f in out.findings if abs(f.test.cutoff - c) <= near] for c in cutoffs]
    assert all(len(m) == 1 for m in mine), [f.headline for f in out.findings]
    return [m[0] for m in mine], len(out.findings) - len(cutoffs)


def test_two_dates_in_one_column_are_two_findings(tmp_path):
    df = monthly(np.random.default_rng(5), (40, 3.0), (80, -3.0))
    out = sweep(df, rng=np.random.default_rng(0))
    (up, down), others = told(out, 2010 + 40 / 12, 2010 + 80 / 12, near=0.2)
    assert others == 0
    assert up.headline == "A jump in sales in May 2013" and up.grade == "moderate"
    assert down.headline == "A drop in sales in Sep 2016" and down.grade == "moderate"
    # each is as large as it is, though the average before and after both is about the same
    assert 2 < up.effect.estimate < 4.5 and -4.5 < down.effect.estimate < -2
    assert "The rows after Aug 2016 are left aside: the same series breaks there" in up.sentence
    assert "The rows before May 2013 are left aside: the same series breaks there" in down.sentence
    for i, f in enumerate((up, down)):
        assert lead_figure(out.table, f, tmp_path, f"lead{i}").png.exists()
        assert support_figure(out.table, f, tmp_path, f"support{i}").png.exists()


def test_two_ages_are_two_findings():
    out = sweep(ages(np.random.default_rng(1), (21, 0.8), (65, 0.8)), rng=np.random.default_rng(0))
    (young, old), others = told(out, 21, 65, near=1)
    assert others == 0 and {young.grade, old.grade} <= {"moderate", "weak"}
    for f in (young, old):
        assert f.effect.ci[0] < 0.8 < f.effect.ci[1]
    assert old.test.between[0] == pytest.approx(21, abs=1.5) and np.isinf(old.test.between[1])


def test_a_group_may_leave_the_others_and_come_back(tmp_path):
    """After four of ten years all is as before: that is one change, and not two. It is not strong:
    one of four towns has the largest change whatever happens."""
    df = towns(np.random.default_rng(5), (3, 1.5), (7, -1.5))
    out = sweep(df, rng=np.random.default_rng(0), designs=["did"])
    (away,), _ = told(out, 2013, near=0.3)
    # a wave that everybody rides is no change that everybody saw on that day
    assert away.headline.startswith("A temporary rise in price for Ash from ")
    assert away.headline.endswith(", but not for the others") and away.test.kind == "spell"
    assert away.grade == "moderate" and abs(away.test.end - 2017) < 0.3
    assert {c.name for c in away.checks if c.needed and not c.passed} == {"placebo groups"}
    assert lead_figure(out.table, away, tmp_path, "lead").png.exists()


def test_a_group_may_leave_the_others_in_two_steps():
    """The way back is only half of the way up, so it has two dates and two sizes."""
    df = towns(np.random.default_rng(5), (3, 3.0), (7, -1.5))
    out = sweep(df, rng=np.random.default_rng(0), designs=["did"])
    (away, back), _ = told(out, 2013, 2017, near=0.3)
    assert away.headline.startswith("A jump in price for Ash ") and 2.5 < away.effect.estimate < 3.5
    assert back.headline.startswith("A drop in price for Ash ") and -2 < back.effect.estimate < -1


def regions(rng, *breaks, n=14, years=20, noise=0.015):
    """One number per region and year. All grow alike, and Delta changes by some percent."""
    name = ["Alpha", "Beta", "Gamma", "Delta", *(f"R{i:02d}" for i in range(4, n))]
    unit, year = (a.ravel() for a in np.meshgrid(np.arange(n), np.arange(years), indexing="ij"))
    y = np.log(24000) + rng.normal(0, 0.15, n)[unit] + np.cumsum(rng.normal(0.03, 0.01, years))[
        year] + rng.normal(0, noise, unit.size)
    y += sum(np.log1p(s) * ((unit == 3) & (year >= at)) for at, s in breaks)
    return pd.DataFrame({"region": np.array(name)[unit], "year": 1999 + year,
                         "income": np.exp(y).round()})


@pytest.mark.parametrize("breaks, said", [
    (((7, 0.12), (14, 1 / 1.12 - 1)), "A temporary rise in income for Delta from 2006 to 2012"),
    (((8, -0.1), (15, 1 / 0.9 - 1)), "A temporary drop in income for Delta from 2007 to 2013"),
])
def test_a_programme_of_seven_years_in_one_region_is_one_story(breaks, said):
    """Both breaks were clear in the search. Then each was asked again without the other years,
    which fourteen numbers of one region did not allow, and the report had neither of them."""
    out = sweep(regions(np.random.default_rng(81), *breaks), rng=np.random.default_rng(0),
                designs=["did"], replicas=199)
    assert [f.headline for f in out.findings] == [f"{said}, but not for the others"]
    assert 0.08 < abs(out.findings[0].effect.percent) / 100 < 0.15
    assert not any("another side" in n or "could not check" in n for n in out.notes)


def test_two_regions_may_go_opposite_ways_for_the_same_years():
    """The clearer one does not take the other one along, and nobody else seems to change. Of the
    smaller change nobody can say that no other region changed as much."""
    df = regions(np.random.default_rng(4), (7, 0.15), (14, 1 / 1.15 - 1), noise=0.01)
    some = (df["region"] == "Alpha") & df["year"].between(2006, 2012)
    df.loc[some, "income"] = (df.loc[some, "income"] / 1.25).round()
    out = sweep(df, rng=np.random.default_rng(0), designs=["did"], replicas=199)
    assert sorted(f.headline for f in out.findings) == [
        "A temporary drop in income for Alpha from 2006 to 2012, but not for the others",
        "A temporary rise in income for Delta from 2006 to 2012, compared with the others"]


def test_a_unit_may_change_a_few_periods_after_its_last_change():
    """Only four years lie between two steps up. None of them is lost because neither half of the
    table has ten years."""
    df = regions(np.random.default_rng(3), (5, 0.3), (9, 0.3))
    out = sweep(df, rng=np.random.default_rng(0), designs=["did"], replicas=199)
    (one, two), others = told(out, 2004, 2008, near=0.1)
    assert others == 0
    assert all(0.15 < f.effect.percent / 100 < 0.45 for f in (one, two))


def test_more_rows_from_one_month_to_another():
    df = filings(np.random.default_rng(2), (40, 2.0), (80, 0.5))
    out = sweep(df, rng=np.random.default_rng(0))
    (more, fewer), others = told(out, 2010 + 40 / 12, 2010 + 80 / 12, near=0.1)
    assert others == 0
    assert 60 < more.effect.percent < 150 and -65 < fewer.effect.percent < -35
    assert "left out: the last month may not be complete" not in more.sentence


@pytest.mark.parametrize("seed", range(3))
def test_three_breaks_are_three_findings(seed):
    """The level never returns to where it was, so nothing here is a change that ended again."""
    df = monthly(np.random.default_rng(seed), (30, 5.0), (60, 5.0), (90, -15.0))
    out = sweep(df, rng=np.random.default_rng(0))
    found, others = told(out, 2012.5, 2015, 2017.5, near=0.2)
    assert others == 0
    assert "Only the rows from Jul 2012 to Jun 2017 count here: the same series breaks before " \
        "and after that as well." in found[1].sentence


def test_what_came_back_to_the_old_level_is_one_story():
    """Up, down by as much, and up again: something that ended and something that did not. Which of
    the two rises lasts is a matter of words."""
    df = monthly(np.random.default_rng(1), (30, 4.0), (60, -4.0), (90, 4.0))
    out = sweep(df, rng=np.random.default_rng(0))
    assert sorted(f.headline for f in out.findings) in (
        ["A jump in sales in Jul 2017", "A temporary rise in sales from Jul 2012 to Dec 2014"],
        ["A jump in sales in Jul 2012", "A temporary drop in sales from Jan 2015 to Jun 2017"])
    assert all(2.5 < abs(f.effect.estimate) < 5.5 for f in out.findings)


def test_a_rule_does_not_hide_what_happens_at_another_age():
    df = ages(np.random.default_rng(3), (21, 0.8), (65, 0.8))
    df["may drink"] = (df["age"] >= 21).astype(int)
    out = sweep(df, rng=np.random.default_rng(0), designs=["rd"])
    (rule, other), _ = told(out, 21, 65, near=1)
    assert "may drink" in rule.sentence + rule.assumption and other.test.label is None
    stages = out.tests.set_index("stage")
    assert {"rule", "search", "further"} <= set(stages.index)


def test_a_named_date_is_asked_about_where_nothing_else_happens():
    """Beside a larger break a named one is lost, unless the rows beyond that are left aside."""
    df = monthly(np.random.default_rng(4), (45, 1.6), (90, 5.0))
    at = [("month", "2013-10-01", "new shop")]
    out = sweep(df, rng=np.random.default_rng(0), at=at)
    mine = next(f for f in out.findings if f.test.named == pytest.approx(2010 + 45 / 12, abs=0.01))
    assert mine.test.clear and mine.test.between[1] == pytest.approx(2010 + 90 / 12, abs=0.2)
    assert mine.effect.ci[0] < 1.6 < mine.effect.ci[1]
    assert "new shop" in mine.sentence


def test_every_kind_of_school_may_have_a_limit_of_its_own():
    rng = np.random.default_rng(1)
    school, score = rng.choice(["A", "B", "C"], 3000), rng.uniform(0, 100, 3000).round(1)
    limit = np.select([school == "A", school == "B"], [40, 65], 200)
    df = pd.DataFrame({"school": school, "score": score,
                       "earnings": 0.01 * score + 1.0 * (score >= limit) + rng.normal(size=3000)})
    out = sweep(df, rng=np.random.default_rng(0), designs=["rd", "within"], targets=["earnings"])
    said = [f.headline for f in out.findings if f.grade == "moderate"]
    assert "A jump in earnings at score = 40 in school = A, and only there" in said
    assert any("in school = B, and only there" in h for h in said) and len(said) == 2


def test_a_law_that_comes_in_two_waves():
    """Nobody recorded it. Five states change in 2006, five others in 2013."""
    rng = np.random.default_rng(0)
    state, year = (a.ravel() for a in np.meshgrid(np.arange(24), np.arange(2000, 2020)))
    y = 10 + rng.normal(0, 1, 24)[state] + 0.1 * (year - 2000) + rng.normal(0, 0.6, state.size)
    y += 3.0 * ((state < 5) & (year >= 2006)) + 3.0 * ((state // 5 == 1) & (year >= 2013))
    df = pd.DataFrame({"state": [f"S{i:02d}" for i in state], "year": year, "rate": y})
    out = sweep(df, rng=np.random.default_rng(0))
    (first, second), _ = told(out, 2006, 2013, near=0.1)
    assert "S00, S01, S02 or 2 more" in first.headline and "S05, S06, S07" in second.headline
    late = first if first.test.without else second  # the clearest wave is found first
    assert len(late.test.without) == 5 and late.effect.ci[0] < 3 < late.effect.ci[1]
    assert "5 of the others changed at another date and are left out: S" in late.sentence


def test_a_part_of_a_group_may_break_once_more():
    """Two states break in 1987. That one of them seems to do so a year late in some columns is
    no second event (test_only_a_date_that_somebody_named_is_called_named), but 1996 is."""
    unit, year = (g.ravel() for g in np.meshgrid(np.arange(20), np.arange(1970, 2005)))
    y = unit / 5 + 6 * (np.isin(unit, (3, 7)) & (year >= 1987)) + 6 * (
        (unit == 3) & (year >= 1996)) + np.random.default_rng(2).normal(0, 1, unit.size)
    out = sweep(pd.DataFrame({"state": [f"S{u:02d}" for u in unit], "year": year, "y": y}),
                designs=["did"])
    assert ("state = S03, without S07", 1996) in {  # S07 changed at another date
        (f.test.group, f.test.cutoff) for f in out.findings}


def test_one_break_is_one_finding():
    """Chance adds one now and then, and never more than a weak one."""
    more = []
    for seed in range(8):
        rng = np.random.default_rng(50 + seed)
        out = sweep(monthly(rng, (60, 3.0)), rng=np.random.default_rng(0))
        mine = [f for f in out.findings if f.test.kind == "jump" and abs(
            f.test.cutoff - 2015) <= 0.35]
        assert len(mine) <= 1
        more += [f.grade for f in out.findings if f not in mine]
    assert more in ([], ["weak"])


# ---------------------------------------------------------------------------------------
# the parts
# ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("during, after, pace, back", [
    (5.0, 0.0, 0.0, True), (-5.0, 0.0, 0.0, True), (5.0, 0.0, 0.3, True),
    (5.0, 4.0, 0.0, False), (5.0, 10.0, 0.0, False), (5.0, -5.0, 0.0, False),
])
def test_what_came_back_is_told_from_what_went_further(during, after, pace, back):
    """Also if the gap to the others drifts at its own ``pace`` all along."""
    yes = 0
    for seed in range(20):
        rng = np.random.default_rng(seed)
        t, g = np.tile(np.arange(24.0), 12), np.repeat(np.arange(12) == 2, 24).astype(float)
        y = np.repeat(rng.normal(0, 3, 12), 24) + 0.3 * t + rng.normal(size=t.size)
        y += g * (np.select([t < 8, t < 15], [0, during], after) + pace * t)
        yes += came_back(group_series(t, y, g, split=(8, 15), panel=True), 8, 15)
    assert yes >= 15 if back else yes <= 3


def asked(cutoff, kind="jump", p=0.01, ci=None, between=None, target="y"):
    gap = (cutoff - 1.0, float(cutoff))
    return Asked("rd", "x", target, kind, None, None, cutoff, ci or gap, gap, 9.0, p, p, 0.0, 1,
                 100, 50, 50, None, None, between=between)


def test_what_counts_for_a_break_ends_at_the_next_ones():
    a, b, c = asked(20), asked(40, ci=(37, 42)), asked(60)
    assert neighbours(40, [a, b, c]) == (20, 59)
    assert neighbours(20, [a, b, c]) == (-np.inf, 37)
    assert neighbours(60, [a, b, c]) == (42, np.inf)
    assert neighbours(20, [a]) is None
    assert neighbours(41, [b]) is None  # it may be the same one
    # nobody knows well where a trend bends, and just beyond that place little is wrong
    assert neighbours(20, [a, asked(40, "kink", ci=(23, 55))]) == (-np.inf, 40)


def test_a_stretch_of_a_score_that_was_made_of_two_columns():
    """Such a score is no column of the table, and all of its rows still counted."""
    x = np.arange(40.0)
    table = build_table(pd.DataFrame({"x": x, "y": x % 7}))
    table.combined.append(Variable("x − limit", "x", "numeric", x - 20))
    part = table.between("x − limit", 0, 5)
    assert np.isfinite(part["x − limit"].values).sum() == 6 and np.isfinite(part["x"].values).all()


def test_a_break_found_with_another_one_counts_only_if_that_one_does():
    """Else it is told with the rows up to a place where nothing happened. The single break at
    the same place has them all."""
    large = replace(asked(20, p=1e-6, between=(-np.inf, 39)), q_value=1e-5)
    small = replace(asked(40, p=0.004, between=(20, np.inf)), q_value=0.03)
    other = replace(small, target="other", q_value=0.2)
    assert both_or_none([large, small, other]) == [large, small, other]
    doubt = replace(small, q_value=0.06)
    first, second, last = both_or_none([large, doubt, other])
    assert (first.p_value, first.q_value, first.clear) == (0.004, 0.06, False)
    assert (second, last) == (doubt, other)


def test_a_clear_pair_says_more_than_the_single_break_that_stands_for_it():
    one = asked(30, p=0.001)
    pair = [asked(20, p=0.004, between=(-np.inf, 39)), asked(40, p=0.004, between=(20, np.inf))]
    other = asked(50, p=0.02, target="z")
    assert beyond(*pair) and not beyond(one, pair[0])
    best = clearest([one, *pair, other])
    assert [sorted(t.cutoff for t in ts) for ts in best.values()] == [[20, 40], [50]]
    # but not if the clearest is of another kind
    assert [t.cutoff for t in clearest([asked(30, "kink", p=0.001), *pair])[
        "x", None, "y", None]] == [30]


def test_what_else_changed_is_told_with_the_break_of_its_own_date():
    """One series breaks at two dates. Others are asked about both, and one that answers at the
    first date has nothing to do with the second."""
    n, rng = 160, np.random.default_rng(2)
    k = np.arange(n)
    d = pd.DataFrame({"month": pd.date_range("2004-01-01", periods=n, freq="MS"),
                      "sales": rng.normal(size=n) + 6 * (k >= 50) + 6 * (k >= 105) + 50,
                      **{f"price {i}": rng.normal(size=n) + 0.75 * (k >= 50) + 20
                         for i in range(6)}})
    r = sweep(d, rng=np.random.default_rng(2), designs=["its"], replicas=199)
    linked = r.tests[(r.tests["stage"] == "linked") & (r.tests["q_value"] <= 0.05)]
    assert len(linked) and (linked["cutoff"] < 2009).all()
    assert {e.lead.target for e in r.events} == {"sales"} and len(r.events) == 2
    for e in r.events:
        assert all(abs(t.cutoff - e.lead.cutoff) < 1 for t in e.members)


def test_every_cutoff_of_a_rule_keeps_its_own_answer():
    """Help rises at 30 and again at 45 points, and the results jump at 70 for another reason.
    Both cutoffs are then asked about once more, among the rows below 70."""
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 100, 3000).round(2)
    d = pd.DataFrame({"points": x, "help": np.digitize(x, [30, 45]),
                      "result": rng.normal(size=x.size) + 1.5 * (x >= 70)})
    r = sweep(d, rng=np.random.default_rng(0), designs=["rd"], replicas=99)
    t = r.tests[(r.tests["stage"] == "rule") & (r.tests["target"] == "result")]
    assert t["between"].notna().all()  # they were asked again
    assert [(round(c), k) for c, k in zip(t["cutoff"], t["kind"])] == [
        (30, "jump"), (30, "kink"), (45, "jump"), (45, "kink")]


def test_two_places_of_the_same_name_are_both_answered():
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 100, 2000).round(2)
    d = pd.DataFrame({"points": x, "result": rng.normal(size=x.size)})
    r = sweep(d, rng=np.random.default_rng(0), designs=["rd"], targets=["result"], replicas=99,
              fdr=1, search=False, at=[("points", 30, "a limit"), ("points", 45, "a limit")])
    assert sorted(round(f.test.cutoff) for f in r.findings) == [30, 45]


def one_step(n, at, size, seed=0, first=1990):
    """Deaths of ``n`` years that are ``size`` times the noise higher from index ``at`` on."""
    y = 100 + 3 * np.random.default_rng(seed).normal(size=n) + 3 * size * (np.arange(n) >= at)
    return pd.DataFrame({"year": first + np.arange(n), "deaths": y.round(1)})


@pytest.mark.parametrize("n, at", [(30, 4), (30, 26), (18, 9), (12, 6)])
def test_four_periods_on_a_side_are_enough_where_each_has_one_row(n, at):
    """What is new is what most people look at, and many series are short."""
    f = sweep(one_step(n, at, 7), rng=np.random.default_rng(0)).findings[0]
    assert f.headline == f"A jump in deaths in {1990 + at}" and f.grade == "moderate"
    assert f.effect.ci[0] < 21 < f.effect.ci[1]


@pytest.mark.parametrize("last", [2, 3])
def test_a_jump_in_the_newest_periods_is_no_bend_before_them(last):
    """Nobody can tell it from a few odd periods, so the report only says that something changes."""
    r = sweep(one_step(120, 120 - last, 10, first=1900), rng=np.random.default_rng(0))
    assert not r.findings
    assert [n for n in r.notes if "deaths changes within three periods of an end" in n]


def test_next_to_a_known_break_ten_periods_are_needed():
    """Where a break lies is not known to the month, and what changes just beside it is the same
    change. Towards the end of the table there is no such doubt."""
    x = np.arange(60.0)
    free, _ = row_scanner(x, serial=True)
    assert free.position[[0, -1]].tolist() == [4, 56]
    after, _ = row_scanner(x, serial=True, between=(-0.5, np.inf))
    assert after.position[[0, -1]].tolist() == [10, 56]
    both, _ = row_scanner(x, serial=True, between=(-0.5, 60.0))
    assert both.position[[0, -1]].tolist() == [10, 50]
    # a place fixed in advance is not chosen for what the known break leaves beside it
    for at, tested in ((4.0, [4]), (56.0, [56]), (3.0, []), (57.0, [])):
        fixed, _ = row_scanner(x, serial=True, at=at, between=(-0.5, 60.0))
        assert fixed.position.tolist() == tested


def test_a_bend_near_the_end_stays_a_bend():
    n, rng = 120, np.random.default_rng(1)
    y = 3 * rng.normal(size=n) + 6 * np.clip(np.arange(n) - 105, 0, None)
    f = sweep(pd.DataFrame({"year": 1900 + np.arange(n), "deaths": y}), rng=rng).findings[0]
    assert f.test.kind == "kink" and abs(f.test.cutoff - 2005) <= 3


def test_a_short_series_without_a_change_stays_quiet():
    told = [len(sweep(one_step(n, 0, 0, seed), rng=np.random.default_rng(0), replicas=99).findings)
            for seed in range(8) for n in (12, 16)]
    assert sum(told) <= 1


def test_one_extreme_month_does_not_hide_what_lasts():
    """New drug trials per month: from July 2005 on there are four times as many, and in September
    thirty times. Next to that month every other change looked small, and none was told."""
    rng, t = np.random.default_rng(8), np.arange(300)
    y = rng.normal(0, 1, t.size) + 1.6 * (t >= 150)
    y[[103, 120]] += 15
    y[152] += 60
    df = pd.DataFrame(
        {"month": pd.date_range("2000-01-01", periods=t.size, freq="MS"), "entries": y}
    )
    (f,) = sweep(df, rng=np.random.default_rng(0), replicas=199).findings
    assert f.headline == "A jump in entries in Jul 2012" and f.grade == "moderate"


def test_what_lasts_is_asked_once_more_without_odd_months():
    """And without the next one that shows up then. The clearer one of two answers counts, and it
    pays for both."""
    def odd(at, gain=80.0):
        return replace(_answer(at, 0.4, "spell", gap=(at, at + 1)), end=at + 1.0, gain=gain)

    def ask(p):
        def answers(jobs):
            asked.extend(jobs)
            return [[_answer(39, p), _answer(70, 0.5, "kink"), *[odd(20)] * (len(j.outside) == 1)]
                    for j in jobs]
        return answers

    first, asked = [_answer(40, 0.2), _answer(44, 0.3, "kink"), odd(50)], []
    jump, bend, rush = without_odd_ones(first, ask(0.001))
    assert [j.outside for j in asked] == [((50, 51),), ((20, 21), (50, 51))]
    assert (jump.cutoff, jump.p_value, bend.p_value, rush) == (39, 0.002, 1.0, first[2])
    assert without_odd_ones(first, ask(0.15)) == first
    asked.clear()
    usual = [*first[:2], odd(50, gain=12.0)]  # a curve with a jump describes it nearly as well
    assert without_odd_ones(usual, ask(0.001)) == usual and not asked
    # what shows without that month may have ended again as well: then nothing lasts
    lockdown = replace(_answer(60, 0.001, "spell", gap=(59, 60)), end=70.0, gain=12.0)
    assert without_odd_ones(first, lambda jobs: [[_answer(60, 0.001), lockdown]]) == first
    unclear = replace(lockdown, p_value=0.2)
    assert without_odd_ones(first, lambda jobs: [[_answer(60, 0.001), unclear]])[0].cutoff == 60


def _answer(at, p, kind="jump", q=float("nan"), ci=None, target="entries", gap=None, **more):
    return Asked(design="its", running="date", target=target, kind=kind, group=None, unit=None,
                 cutoff=at, cutoff_ci=ci or (at - 0.1, at + 0.1), gap=gap or (at - 0.1, at),
                 gain=9.0, p_value=p, p_sharp=p, rho=0.0, df=3, n=90, n_left=45, n_right=45,
                 label=None, reason="", q_value=q, **more)


def test_what_lies_well_inside_a_long_temporary_change_is_asked_about_once_more():
    """People made more in an hour for twelve years. That describes seventy years better than one
    jump does, and it says nothing of the spring in which they made five percent more at once."""
    def long(target="entries"):
        return replace(_answer(30, 0.03, "spell", gap=(29, 30), target=target), end=80.0,
                       outside=((10.0, 11.0), (50.0, 51.0)))

    jump, asked = _answer(70, 1e-9), []

    def ask(p):
        def answers(jobs):
            asked.extend(jobs)
            return [[_answer(70, p), _answer(70, 0.5, "kink")] for _ in jobs]
        return answers

    told, answers = well_inside([jump], [long()], ask(1e-6))
    assert [(j.at, j.between, j.outside) for j in asked] == [(70, (30, 80), ((50, 51),))]
    assert [t.p_value for t in told] == [1e-6] and answers == told
    assert well_inside([jump], [long()], ask(0.2))[0] == []
    # not what may be the long change itself, lies elsewhere, or belongs to another column
    asked.clear()
    beside = [_answer(33, 1e-9), _answer(77, 1e-9), _answer(90, 1e-9), replace(long(), cutoff=40.0)]
    assert well_inside([*beside, jump], [long("exits")], ask(1e-6)) == ([], []) and not asked


def test_a_jump_in_the_middle_of_a_slow_wave_is_told():
    rng, n = np.random.default_rng(234), 160
    wave, at = np.cumsum(rng.normal(size=n)), int(rng.integers(50, 130))
    df = pd.DataFrame(
        {
            "quarter": pd.date_range("1980-01-01", periods=n, freq="QS"),
            "output": (100 + 0.3 * np.arange(n) + wave + 6 * (np.arange(n) >= at)).round(3),
        }
    )
    out = sweep(df, rng=np.random.default_rng(0), designs=["its"], replicas=199)
    (jump,), _ = told(out, 1980 + at / 4, near=0.1)
    assert jump.headline == "A jump in output in Apr 2009" and jump.grade == "moderate"
    assert jump.effect.ci[0] < 6 < jump.effect.ci[1]


def test_what_was_found_before_is_one_question_when_it_is_asked_again():
    """The rush of September hides nothing: was there a new level from July on already? The first
    search has said so, and that is no search for just any other break."""
    rush = {"outside": ((2005.67, 2005.83),)}
    searched = [_answer(2005.58, 1e-6, q=3e-6, ci=(2004.9, 2005.8)),
                _answer(2007, 0.3, "kink", 0.3)]
    asked = [_answer(2005.5, 0.004, **rush), _answer(2009.0, 0.01, **rush),
             _answer(2011.0, 0.5, "kink", **rush), _answer(2012.0, 0.9, **rush)]
    q = [t.q_value for t in _asked_again(asked, searched, 0.05)]
    assert q == pytest.approx([0.004, 0.03, 0.75, 0.9])
    # never surer than at first, and no break at the end of a stretch is one inside it
    less = [_answer(2005.58, 0.01, q=0.04, ci=(2004.9, 2005.8))]
    assert _asked_again(asked[:1], less, 0.05)[0].q_value == 0.04
    after = [_answer(t.cutoff, t.p_value, between=(2005.58, np.inf)) for t in (
        replace(asked[1], cutoff=2005.7), *asked[2:])]
    assert _asked_again(after, searched, 0.05)[0].q_value == pytest.approx(0.03)
    other = [_answer(2005.5, 0.004, target="exits", **rush), *asked[1:]]
    assert _asked_again(other, searched, 0.05)[0].q_value == pytest.approx(0.016)


def test_a_rush_just_before_a_deadline_does_not_hide_the_level_from_the_rule_on():
    """A journal rule of July 2005 doubles the entries, and in September, when the time of grace
    ends, everybody comes at once. Both are told."""
    rng, k = np.random.default_rng(1), np.arange(180)
    y = 200 + 400 * (k >= 66) + rng.normal(0, 60, 180) + 1800 * ((k >= 68) & (k < 70))
    out = sweep(pd.DataFrame({"date": pd.date_range("2000-01-01", periods=180, freq="MS"),
                              "entries": y.round()}), rng=np.random.default_rng(0))
    said = " ".join(" ".join([f.headline, *f.also]) for f in out.findings if f.grade != "weak")
    assert "temporary rise in entries from Sep 2005 to Oct 2005" in said, said
    assert "jump in entries in Jul 2005" in said, said
    assert not any("could not check" in n for n in out.notes), out.notes


def test_a_day_named_in_advance_may_be_the_end_of_a_long_change():
    """What came right before it is the level of that change, and no time to leave out."""
    slump = _answer(2007.75, 1e-9, "spell", gap=(2007.5, 2007.75), end=2020.25)
    known, away = Known(spells=[slump]), ((2007.75, 2020.25),)
    assert known.rows(2020.25, fixed=True) == ((2007.75, np.inf), ())
    assert known.rows(2015.0, fixed=True) == ((2007.75, 2020.25), ())
    # its first day is the change itself, and what the search looks for is another break
    assert known.rows(2007.75, fixed=True) == known.rows(2020.25) == (None, away)
    # next to a break beyond it the stretch ends there, and a rush of two quarters stays left out
    known.breaks.append(_answer(2023.0, 1e-9, gap=(2022.75, 2023.0), ci=(2022.75, 2023.25)))
    assert known.rows(2020.25, fixed=True) == ((2007.75, 2022.75), ())
    rush = replace(slump, end=2008.25)
    assert Known(spells=[rush]).rows(2008.25, fixed=True) == (None, ((2007.75, 2008.25),))


@pytest.mark.parametrize("lasts, story", [(0.001, True), (0.4, False)])
def test_the_last_day_of_a_change_is_a_story_only_if_something_lasts(lasts, story):
    """A rule ends with the lockdown, and things are as before: that is the lockdown, told once."""
    lockdown = _answer(2020.2, 1e-9, "spell", gap=(2020.19, 2020.2), end=2020.4)
    drop = _answer(2020.4, 1e-9, gap=(2020.39, 2020.4), between=(2020.2, np.inf))
    asked, known = [], {series_of(drop): Known(spells=[lockdown])}

    def ask(jobs):
        asked.extend(jobs)
        return [[_answer(2020.4, lasts)] for _ in jobs]

    def gone(told, *more):
        return only_ended([drop, *told], told, [[drop, *more], [lockdown]], known, ask)[0]

    assert gone([lockdown]) == (set() if story else {id(drop)})
    (job,) = asked
    assert (job.at, job.between, job.outside) == (2020.4, None, ((2020.2, 2020.4),))
    asked.clear()
    assert not gone([]), "a change that did not hold up says nothing"
    other = replace(drop, target="staff")  # and it did not change for a while
    assert not gone([lockdown], other) and not asked


def test_the_jump_after_a_long_slump_is_measured_from_the_slump():
    """Ten lean years end with a jump beyond the old level. Who asks about that day is told how far
    it went from the day before, and not from what was ten years ago."""
    rng, k = np.random.default_rng(4), np.arange(160)
    y = 50 + rng.normal(0, 1, 160) - 3 * ((k >= 70) & (k < 110)) + 2 * (k >= 110)
    days = pd.date_range("1980-01-01", periods=160, freq="QS")
    out = sweep(pd.DataFrame({"date": days, "output": y}), rng=np.random.default_rng(0),
                at=[("date", str(days[110].date()), "reform")])
    f = next(f for f in out.findings if f.test.label == "reform")
    assert f.test.kind == "jump" and f.effect.ci[0] < 5 < f.effect.ci[1], f.sentence
    assert f.effect.estimate > 4 and f.grade != "weak", (f.grade, f.sentence)
