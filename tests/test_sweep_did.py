"""Difference-in-differences for the sweep.

Two situations: (1) a group diverges from everybody else at an unknown date —
no policy column needed; (2) a policy column switches on for some units (the
textbook case that `natex survey` used to call "null").
"""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from natex.sweep import did
from natex.sweep.columns import build_table
from natex.sweep.designs import Job, run_job
from natex.sweep.did import (
    adoption_effect,
    apart,
    group_break,
    group_series,
    in_space_placebo,
    independent_rows,
    movers,
)
from natex.sweep.findings import examine
from natex.sweep.runner import sweep


def _groups(n=2400, effect=1.0, seed=0, trend=0.0):
    """Repeated cross-section: group A shifts at t = 6 while a common shock hits everyone at 4."""
    rng = np.random.default_rng(seed)
    t = rng.uniform(0, 10, n)
    g = rng.choice(["A", "B", "C", "D", "E", "F"], n)
    y = 0.3 * t + 2.0 * (t >= 4) + (g == "A") * (0.5 + effect * (t >= 6) + trend * t)
    return t, y + rng.normal(size=n), g


def _panel(effect=5.0, n_units=30, n_treated=8, seed=0, trend=0.0, starts=(12,)):
    rng = np.random.default_rng(seed)
    rows = []
    level = rng.normal(0, 3, n_units)
    for i in range(n_units):
        start = starts[i % len(starts)] if i < n_treated else 10**6
        for t in range(20):
            on = int(t >= start)
            y = level[i] + 0.5 * t + np.sin(t) + effect * on + rng.normal()
            y += trend * t * (i < n_treated)
            rows.append((f"u{i:02d}", 2000 + t, on, y))
    return pd.DataFrame(rows, columns=["unit", "year", "policy", "y"])


def test_group_divergence_is_found_and_the_common_shock_is_not():
    found, covered = 0, 0
    for seed in range(10):
        t, y, g = _groups(effect=2.0, seed=seed)
        out = group_break(t, y, (g == "A").astype(float), np.random.default_rng(seed))
        j = out.tests["jump"]
        assert abs(j.cutoff - 6.0) < 1.0  # never at 4.0, the shock common to all groups
        found += j.p_value < 0.001
        fit = out.effect("jump")
        covered += fit.ci[0] <= 2.0 <= fit.ci[1]
    assert found >= 7 and covered >= 8


def test_parallel_groups_are_quiet():
    hits = 0
    for seed in range(8):
        t, y, g = _groups(effect=0.0, seed=seed)
        out = group_break(t, y, (g == "A").astype(float), np.random.default_rng(seed))
        hits += min(out.tests["jump"].p_value, out.tests["kink"].p_value) < 0.01
    assert hits <= 1


def _sales(seed, jump=0.0, shocks=0.0, n=1500):
    """Dated records of three kinds. Kind B drifts away from the others and jumps at 5.25;
    with ``shocks`` its months have ups and downs of their own that last."""
    rng = np.random.default_rng(seed)
    t = np.sort(rng.uniform(0, 9, n))
    b = (rng.random(n) < 0.3).astype(float)
    months = np.zeros(109)
    for i in range(1, 109):
        months[i] = 0.7 * months[i - 1] + rng.normal(0, shocks)
    y = 0.1 * t + 0.15 * b * t + jump * b * (t >= 5.25) + b * months[(12 * t).astype(int)]
    return t, y + 0.4 * rng.standard_t(5, n), b, rng


def test_the_rows_of_a_period_show_how_uncertain_its_averages_are():
    clear = {True: 0, False: 0}
    for seed in range(12):
        t, y, b, _ = _sales(seed, jump=0.65)
        s = group_series(t, y, b)
        noise, df = s.noise
        truth = 0.4**2 * 5 / 3 * (1 / s.n_treated + 1 / s.n_control)
        assert 0.6 < noise.mean() / truth.mean() < 1.6 and 200 < df < 1500
        for known in clear:
            p = group_break(t, y, b, np.random.default_rng(seed), independent=known).tests["jump"]
            clear[known] += p.p_value <= 0.001
    assert clear[True] >= 6 and clear[True] >= clear[False] + 2


@pytest.mark.parametrize("shocks", [0.0, 0.2])
def test_independent_rows_do_not_hide_that_a_group_has_shocks_of_its_own(shocks):
    p = [group_break(t, y, b, rng, independent=True).tests["jump"].p_value
         for t, y, b, rng in (_sales(seed, shocks=shocks) for seed in range(16))]
    assert np.mean(np.array(p) <= 0.05) <= 0.2 and min(p) > 0.001


def _interviews(seed, shocks=0.0, jump=0.0, group=(3,), people=8, person=0.0, places=24,
                years=17):
    """New people every year in 24 states. ``shocks``: good and bad years of a state that last a
    while; ``person``: the same people come back every year and differ by so much."""
    rng = np.random.default_rng(seed)
    state, year = np.repeat(np.arange(places), years * people), np.tile(
        np.repeat(np.arange(years), people), places)
    own = rng.normal(size=(places, years))
    for j in range(1, years):
        own[:, j] = 0.6 * own[:, j - 1] + 0.8 * own[:, j]
    who = np.tile(np.arange(people), places * years)
    y = (rng.normal(0, 1, places)[state] + np.cumsum(rng.normal(0, 0.2, years))[year]
         + shocks * own[state, year] + person * rng.normal(size=(places, people))[state, who]
         + jump * (np.isin(state, group) & (year >= 9)) + rng.normal(size=state.size))
    return year.astype(float), y, state, rng


@pytest.mark.parametrize("group", [[3], range(12)])  # one state, or the south
def test_rows_show_the_noise_only_if_states_have_no_years_of_their_own(group):
    def independent(**kw):
        found = []
        for seed in range(12):
            t, y, state, _ = _interviews(seed, group=group, **kw)
            found.append(independent_rows(t, y, state, np.isin(state, group).astype(float)))
        return sum(found)

    assert independent() >= 10 and independent(jump=2.0) >= 10  # the effect itself is no shock
    assert independent(shocks=0.35) == 0
    assert independent(person=2.0) == 0  # the same people come back every year
    assert independent(people=1) == 0  # one row per state and year: the states come back


def test_a_column_that_says_nothing_about_places_is_not_asked():
    t, y, state, rng = _interviews(0, shocks=0.35)
    woman = rng.integers(0, 2, t.size).astype(float)
    assert independent_rows(t, y, state, woman)  # a good year of a state lifts both sides
    assert independent_rows(t, y, np.arange(t.size), (state == 3) * 1.0)  # a number per row


@pytest.mark.parametrize("seed", [17, 18, 24])
def test_a_good_year_of_one_state_is_not_found(seed):
    t, y, state, _ = _interviews(seed, shocks=0.35, years=36)
    d = pd.DataFrame({"state": [f"S{i:02d}" for i in state], "year": 1980 + t, "wage": y})
    found = sweep(d, rng=np.random.default_rng(seed), designs=("did",)).findings
    assert not [f.headline for f in found if f.grade != "weak"]


def test_a_group_of_one_row_per_period_says_nothing_about_the_noise_inside():
    t = np.repeat(np.arange(40.0), 6)
    g = np.tile([1.0, 0, 0, 0, 0, 0], 40)
    assert group_series(t, np.random.default_rng(0).normal(size=240), g).noise is None


def test_steadily_diverging_groups_are_not_a_difference_in_differences():
    hits = 0
    for seed in range(8):
        t, y, g = _groups(effect=0.0, trend=0.3, seed=seed)
        out = group_break(t, y, (g == "A").astype(float), np.random.default_rng(seed))
        hits += out.tests["jump"].p_value < 0.01
    assert hits <= 1


def test_a_date_named_in_advance_needs_no_search():
    named, searched = 0, 0
    for seed in range(12):
        t, y, g = _groups(effect=1.0, seed=seed)
        a = (g == "A").astype(float)
        out = group_break(t, y, a, np.random.default_rng(seed), at=6.0)
        assert out.tests["jump"].gap[0] < 6.0 <= out.tests["jump"].cutoff < 6.1
        named += out.tests["jump"].p_value < 0.01
        quiet = group_break(t, y, a, np.random.default_rng(seed)).tests["jump"]
        searched += quiet.p_value < 0.01
    assert named >= 8 and named >= searched


def test_group_series_reports_both_trajectories():
    t, y, g = _groups()
    s = group_series(t, y, (g == "A").astype(float))
    assert s.treated.shape == s.control.shape == s.center.shape
    np.testing.assert_allclose(s.difference, s.treated - s.control)
    assert np.all(s.n_treated > 0) and np.all(s.n_control > 0)


@pytest.mark.parametrize("months, periods", [(60, 60), (61, 61), (120, 120), (121, 60), (240, 120)])
def test_a_longer_panel_is_not_looked_at_more_coarsely(months, periods):
    """From the 61st month on, three months of a place were put together: 61 months were 20 periods,
    and 60 months were 60."""
    month, place = (v.ravel().astype(float) for v in np.indices((months, 8)))
    y = np.random.default_rng(0).normal(size=month.size)
    s = group_series(month, y, (place == 0) * 1.0, panel=True)
    assert s.center.size == periods and np.ptp(s.n_treated) <= 1
    several = group_series(month, y, (place < 3) * 1.0, panel=True)
    assert several.center.size == periods


def _places(months, rise, seed, last=None, size=2.0):
    """Eight places every month. The first one rises at ``rise``, for good or up to ``last``."""
    month, place = (v.ravel() for v in np.indices((months, 8)))
    on = (place == 0) & (month >= rise) & (month < (last or months))
    y = 50 + 2 * place + np.random.default_rng(seed).normal(size=month.size) + size * on
    dates = pd.date_range("2006-01-01", periods=months, freq="MS")
    return pd.DataFrame({"month": dates[month], "place": np.array(list("ABCDEFGH"))[place],
                         "sales": y.round(2)})


def _told(df, **more):
    return sweep(df, rng=np.random.default_rng(0), workers=1, targets=["sales"], **more).findings


def test_a_place_that_rises_is_found_in_a_table_of_six_years():
    """In tables of five years two standard deviations were enough now and then, and in those of six
    hardly ever."""
    f = _told(_places(72, 40, seed=1))[0]
    assert f.grade in ("strong", "moderate") and f.test.group == "place = A"
    assert abs(f.test.cutoff - 2009 - 4 / 12) < 0.1 and "gone again" not in f.headline


def test_a_rise_that_is_over_is_not_told_as_one_that_lasts():
    """Up for ten months, and back again six months before a table of ten years ends. Only the end
    of the rise was too close to that of the table, so nothing was told, or a jump."""
    f = _told(_places(120, 104, seed=0, last=114, size=3.0))[0]
    assert f.headline == ("A temporary rise in sales for place = A from Sep 2014 to Jun 2015, "
                          "but not for the others")


def test_what_is_over_is_not_told_as_a_bend_as_well():
    """One of two regions was up for ten months from October 2024 on. That was told, and as a strong
    find a bend in February, which hung on the first months of the same rise."""
    region, month = (v.ravel() for v in np.indices((2, 120)))
    y = 50 + 2 * region + np.random.default_rng([2, 5]).normal(size=240) + 4 * (
        (region == 0) & (month >= 105) & (month < 115))
    dates = pd.date_range("2016-01-01", periods=120, freq="MS")
    found = _told(pd.DataFrame({"month": dates[month], "region": np.array(list("AB"))[region],
                                "sales": y.round(2)}))
    assert [f.headline for f in found if f.grade != "weak"] == [
        "A temporary rise in sales for region = A from Oct 2024 to Jul 2025, but not for the "
        "others"]


def test_four_months_after_a_date_are_enough_in_a_table_of_ten_years():
    """As in one of five years. It took ten of them, and 19 in a table of twenty years."""
    for months, at, answer in ((120, "2015-09-01", True), (120, "2015-10-01", False)):
        rise = 116 if answer else 117
        r = sweep(_places(months, rise, seed=1, size=5.0), rng=np.random.default_rng(0),
                  workers=1, targets=["sales"], groups=["place = A"], designs=["did"],
                  at=[("month", at, None)], search=False)
        known = r.tests[np.isfinite(r.tests.p_value)]
        assert (len(known) > 0) == answer
        assert answer or any("only 3 rows with place = A" in n for n in r.notes)


def test_a_place_that_stays_up_is_not_told_as_gone_again():
    """Three values in a row at the end that happened to be low were enough to say so."""
    table, rng = build_table(_places(120, 70, seed=29, size=2.5)), np.random.default_rng(0)
    job = Job("did", "month", ("sales",), group="place = A", only=("jump",))
    f = examine(table, replace(run_job(table, job, rng, replicas=39)[0], p_value=1e-4), rng)
    assert f.headline.startswith("A jump in sales for place = A") and "gone" not in f.sentence


def test_in_space_placebo_ranks_the_treated_group_first():
    t, y, g = _groups(effect=1.5)
    p = in_space_placebo(t, y, g, "A", 6.0, "jump")
    assert set(p.effects) == {"B", "C", "D", "E", "F"}
    assert p.p_value == pytest.approx(1 / 6)


def test_too_small_groups_are_refused_with_a_reason():
    t = np.linspace(0, 10, 200)
    g = np.zeros(200)
    g[:5] = 1
    out = group_break(t, t, g, np.random.default_rng(0))
    assert np.isnan(out.tests["jump"].p_value) and out.tests["jump"].reason


def test_one_row_per_period_is_enough_for_a_unit_of_a_panel():
    """Twelve years of one town are twelve rows: as many periods as anybody else has."""
    t, unit = (a.ravel().astype(float) for a in np.meshgrid(np.arange(12), np.arange(15)))
    y = unit + np.random.default_rng(1).normal(0, 1, t.size) + 8 * ((unit == 4) & (t >= 8))
    ask = dict(kinds=("jump",), replicas=199)
    found = group_break(t, y, unit == 4, np.random.default_rng(0), panel=True, **ask).tests["jump"]
    assert found.p_value < 0.01 and found.cutoff == 8  # four years are left from there on
    loose = group_break(t, y, unit == 4, np.random.default_rng(0), **ask).tests["jump"]
    assert np.isnan(loose.p_value) and "fewer than 16 rows" in loose.reason
    short = group_break(t, np.where(t < 9, y, np.nan), unit == 4, np.random.default_rng(0),
                        panel=True, **ask).tests["jump"]
    assert np.isnan(short.p_value) and "fewer than 10 periods in common" in short.reason


def test_textbook_did_is_found_from_the_policy_column():
    df = _panel()
    r = adoption_effect(df["unit"], df["year"], df["policy"], df["y"], np.random.default_rng(0))
    assert r.estimate == pytest.approx(5.0, abs=0.6)
    assert r.ci[0] <= 5.0 <= r.ci[1] and r.p_value < 1e-3
    assert r.se < 0.4  # noise only: the effect itself must not inflate the error
    assert r.n_treated == 8 and r.n_control == 22
    assert r.pretrend_p > 0.05
    before = r.path["event_time"] < 0
    assert np.abs(r.path["gap"][before]).max() < 1.0 < 4.0 < r.path["gap"][~before].min()


def test_staggered_adoption_with_growing_effects_is_unbiased():
    """Two-way fixed effects is biased here; comparing with not-yet-treated units is not."""
    df = _panel(effect=0.0, starts=(6, 10, 14), n_treated=12)
    first = df[df.policy == 1].groupby("unit")["year"].min()
    age = df["year"] - df["unit"].map(first)
    df["y"] += np.where(df.policy == 1, 1.0 + age.fillna(0), 0.0)
    truth = (1.0 + age[df.policy == 1]).mean()
    r = adoption_effect(df["unit"], df["year"], df["policy"], df["y"], np.random.default_rng(0))
    assert r.estimate == pytest.approx(truth, abs=0.6)


def test_a_single_treated_unit_is_judged_against_every_other_unit():
    df = _panel(n_units=39, n_treated=1, effect=8.0)
    r = adoption_effect(df["unit"], df["year"], df["policy"], df["y"], np.random.default_rng(0))
    assert r.p_value == pytest.approx(1 / 39)
    assert r.estimate == pytest.approx(8.0, abs=1.5)


def test_diverging_pre_trends_are_reported_as_such():
    df = _panel(effect=0.0, trend=0.6)
    r = adoption_effect(df["unit"], df["year"], df["policy"], df["y"], np.random.default_rng(0))
    assert r.pretrend_p < 0.05


@pytest.mark.parametrize("starts", [(12,), (6, 9, 12, 15)])
def test_a_drift_before_is_told_in_full(starts):
    """Units that adopt take part in the fit until then, which hid a third to a half of their
    drift: with .1 per year and no effect at all, 16 of 60 tables were credible, now 6."""
    runs = []
    for seed in range(6):
        df = _panel(effect=0.0, trend=0.3, starts=starts, seed=seed)
        runs.append(adoption_effect(df["unit"], df["year"], df["policy"], df["y"],
                                    np.random.default_rng(seed), permutations=19))
    assert abs(np.mean([r.drift for r in runs]) / np.mean([r.estimate for r in runs]) - 1) < 0.15


def test_a_gap_that_closes_by_itself_has_no_break():
    """Who lags behind catches up, quickly at first and then more slowly. No law did that."""
    clear = 0
    for seed in range(40):
        rng = np.random.default_rng([seed, 5])
        who, year = np.repeat(np.arange(64), 60), np.tile(np.arange(60), 64)
        y = rng.normal(size=64)[who] + rng.normal(0, 0.3, 60).cumsum()[year] + rng.normal(
            size=who.size) - 3 * (who < 16) * np.exp(-year / 12)
        tests = group_break(year, y, who < 16, rng, replicas=99).tests
        clear += sum(t.p_value <= 0.05 for t in tests.values())
    assert clear <= 6  # of 80 questions; 21 while only straight and bent gaps counted as smooth


@pytest.mark.parametrize("starts", [(12,), (6, 9, 12, 15)])
def test_a_large_effect_is_no_drift_before_it(starts):
    """The drift was compared with that of units in new roles, whose data still held the effect.
    With an effect of nine times the noise 37 of 100 tables without any drift were "already
    drifting away before", which made "null" out of the clearest effects; with staggered dates
    even a real drift was hardly seen."""
    for seed in range(4):
        none, large = (
            adoption_effect(
                df["unit"],
                df["year"],
                df["policy"],
                df["y"],
                np.random.default_rng(seed),
                permutations=99,
            )
            for df in (_panel(effect, starts=starts, seed=seed) for effect in (0.0, 9.0))
        )
        assert large.estimate == pytest.approx(none.estimate + 9)
        assert large.pretrend_p == none.pretrend_p and large.drift == pytest.approx(none.drift)


def test_early_adopters_are_compared_with_late_ones_if_everybody_adopts():
    """The fit absorbs a steady drift that all share, so its slope was 0 up to rounding, and the
    rank of rounding errors decided: four of six tables were "already drifting away before"."""
    starts, drifting, effects, added = np.arange(5, 17), [], [], []
    for faster in (0.0, 0.1):  # how much more those rise per year who start a year earlier
        for seed in range(8):
            df = _panel(effect=3.0, n_treated=30, starts=starts, seed=seed)
            start = df["unit"].map(df[df["policy"] == 1].groupby("unit")["year"].min())
            df["y"] += faster * (2010 - start) * (df["year"] - 2000)
            r = adoption_effect(df["unit"], df["year"], df["policy"], df["y"],
                                np.random.default_rng(seed), permutations=99)
            drifting.append(r.pretrend_p <= 0.05)
            effects.append(r.estimate)
            added.append(r.drift)  # what the drift adds to the estimate
            assert r.n_control == 0
    assert np.abs(np.array(effects[:8]) - 3).max() < 0.6 and min(effects[8:]) > 4.5
    assert np.abs(np.subtract(effects, added) - 3).max() < 1
    assert sum(drifting[:8]) <= 1 and sum(drifting[8:]) >= 7


def test_pure_noise_panels_do_not_produce_effects():
    p = []
    for seed in range(20):
        df = _panel(effect=0.0, seed=seed)
        p.append(adoption_effect(df["unit"], df["year"], df["policy"], df["y"],
                                 np.random.default_rng(seed)).p_value)
    assert np.mean(np.array(p) < 0.05) <= 0.2


def test_adoption_interval_covers_the_truth():
    hits = 0
    for seed in range(20):
        df = _panel(effect=2.0, seed=seed)
        r = adoption_effect(df["unit"], df["year"], df["policy"], df["y"],
                            np.random.default_rng(seed), permutations=99)
        hits += r.ci[0] <= 2.0 <= r.ci[1]
    assert hits >= 17  # nominal 95%


@pytest.mark.parametrize("seen", [
    lambda since: since < 1,  # a programme that ran for a single year
    lambda since: since >= -1,  # newcomers: one year before the policy
])
def test_units_seen_for_a_short_time_are_judged_by_others_over_as_short_a_time(seen):
    """One year moves more than the mean of eight. The policy used to be handed to units with
    all of their years, whose changes are smaller: every third or fifth table without any
    effect was "significant" at 5%."""
    p, covered = [], []
    for seed in range(60):
        df = _panel(effect=0.0, seed=seed)
        treated = df["unit"] < "u08"
        d = df[~treated | seen(df["year"] - 2012)]
        r = adoption_effect(d["unit"], d["year"], d["policy"], d["y"],
                            np.random.default_rng(seed), permutations=99)
        p.append(r.p_value)
        covered.append(r.ci[0] <= 0.0 <= r.ci[1])
    assert np.mean(np.array(p) <= 0.05) <= 0.12 and np.mean(covered) >= 0.85


@pytest.mark.parametrize("n_treated,years", [
    (1, range(2000, 2020)),
    (3, range(2000, 2020)),
    (8, (2008, 2014)),  # two waves: only how differently the eight changed can tell
])
def test_restless_units_need_a_larger_change(n_treated, years):
    """A small state moves three times as much from year to year as a large one. Its ordinary
    movements are rare among those of the others, so between a fifth and a half of such tables
    without any effect used to be "significant" at 5%."""
    p, covered = [], []
    for seed in range(60):
        d = _panel(effect=0.0, seed=seed, n_units=26, n_treated=n_treated)
        restless = d["unit"] < f"u{n_treated:02d}"
        d["y"] += restless * np.random.default_rng(seed).normal(0, 8**0.5, len(d))
        d = d[d["year"].isin(years)]
        r = adoption_effect(d["unit"], d["year"], d["policy"], d["y"],
                            np.random.default_rng(seed), permutations=99)
        p.append(r.p_value)
        covered.append(r.ci[0] <= 0.0 <= r.ci[1])
    assert np.mean(np.array(p) <= 0.05) <= 0.12 and np.mean(covered) >= 0.85


def _uneven(shares, seed=0, effect=0.0, counties=30, years=6, shock=0.7):
    """Counties take a programme up one by one, more often in some states than in others, and
    every state has good and bad years of its own."""
    rng = np.random.default_rng(seed)
    state = np.repeat(np.arange(len(shares)), counties)
    ever = rng.random(state.size) < np.asarray(shares)[state]
    on = ever[:, None] & (np.arange(years) >= years // 2)
    y = (rng.normal(0, 3, state.size)[:, None] + rng.normal(0, shock, (len(shares), years))[state]
         + effect * on + rng.normal(size=on.shape))
    return pd.DataFrame({"county": np.repeat(np.arange(state.size), years),
                         "state": np.repeat(state, years), "programme": on.ravel().astype(int),
                         "year": np.tile(np.arange(2000, 2000 + years), state.size),
                         "y": y.ravel()})


def test_counties_are_compared_within_their_state():
    """Where most counties of some states have a programme, a good year of these states looks like
    its effect: without any, nearly every second table was "significant" at 5%."""
    def judge(d, seed, place):
        return adoption_effect(d["county"], d["year"], d["programme"], d["y"],
                               np.random.default_rng(seed), permutations=99, place=place)

    low, covered, found = [], [], []
    for seed in range(60):
        d = _uneven((0.07, 0.1, 0.5, 0.9, 0.93), seed)
        apart, inside = judge(d, seed, None), judge(d, seed, d["state"])
        low.append((apart.p_value <= 0.05, inside.p_value <= 0.05))
        covered.append(inside.ci[0] <= 0.0 <= inside.ci[1])
        if seed < 15:
            found.append(judge(d.assign(y=d["y"] + d["programme"]), seed, d["state"]).p_value)
    assert np.mean(low, axis=0)[0] >= 0.35 and np.mean(low, axis=0)[1] <= 0.1
    assert np.mean(covered) >= 0.88 and np.mean(np.array(found) <= 0.05) >= 0.8


def test_the_line_of_the_others_is_the_one_that_was_compared():
    """Most counties without the programme lie in other states than those with it. An average of
    all of them has the good years of the wrong states."""
    d = _uneven([0.2, 0.4, 0.6, 0.8], shock=2.0)
    state, year = d["state"].to_numpy(), d["year"].to_numpy(float)
    y = d.groupby(["state", "year"])["y"].transform("mean").to_numpy()  # what a state shares
    y = y + 1e-5 * np.random.default_rng(1).normal(size=y.size)  # and hardly anything else
    paths = [adoption_effect(d["county"].to_numpy(), year, d["programme"].to_numpy(float), y,
                             np.random.default_rng(0), permutations=19, place=place).trajectories
             for place in (None, state)]
    apart = [np.ptp(p["control"] - p["counterfactual"]) for p in paths]
    assert max(apart) < 1e-3, apart
    assert np.ptp(paths[0]["control"] - paths[1]["counterfactual"]) > 0.1  # the wrong states


def test_dates_are_exchanged_inside_a_state_only():
    """One of five counties has the programme in one state and four of five in the other. That
    leaves 25 ways to hand it out, and no p-value below 1/25 however large the effect."""
    d = _uneven((0.0, 0.0), counties=5)
    d["programme"] = (d["county"].isin([0, 5, 6, 7, 8]) & (d["year"] >= 2003)).astype(int)
    r = adoption_effect(d["county"], d["year"], d["programme"], d["y"] + 50 * d["programme"],
                        np.random.default_rng(0), place=d["state"])
    assert np.unique(r.placebo.round(9)).size <= 25 and r.p_value == pytest.approx(1 / 25)
    assert r.estimate == pytest.approx(50, abs=2)


def test_one_county_without_the_policy_does_not_stand_for_many():
    """A state where all but one county have the programme says little; counted by its many
    treated counties, the chance ups and downs of that one county drowned all other states."""
    d = _uneven((0.5, 0.5, 0.5, 0.5), effect=2.0)
    first = d["state"] == 0
    d.loc[first, "programme"] = ((d["county"] > 0) & (d["year"] >= 2003)).astype(int)[first]
    for part in (d, d[~first]):
        r = adoption_effect(part["county"], part["year"], part["programme"], part["y"],
                            np.random.default_rng(0), place=part["state"])
        assert r.se < 0.2
    d.loc[first, "programme"] = (d["year"] >= 2003).astype(int)[first]  # nobody to compare with
    again = adoption_effect(d["county"], d["year"], d["programme"], d["y"],
                            np.random.default_rng(0), place=d["state"])
    assert (again.estimate, again.n_treated) == (r.estimate, r.n_treated)


@pytest.mark.parametrize("inside", [False, True])
def test_units_that_left_before_the_policy_started_change_nothing(inside):
    """They cannot show what happened afterwards. Yet they counted as units without the policy, were
    given it on paper, which made the standard error half as large again as it should be, and a
    state in which everybody else had the policy passed for a comparison."""
    rng = np.random.default_rng(0)
    unit, year = (x.ravel() for x in np.indices((54, 6)))
    state = np.repeat([0, 1], (24, 30))[unit]
    ever = (unit < 6) | (state == 1) & (unit < 48) & inside
    left = (18 <= unit) & (unit < 24) | (48 <= unit)
    d = pd.DataFrame({"unit": unit, "year": year, "state": state, "left": left,
                      "law": (ever & (year >= 3)).astype(int),
                      "y": rng.normal(size=54)[unit] + rng.normal(size=unit.size)})
    d = d[~left | (year < 3)]
    r, without = (adoption_effect(x["unit"], x["year"], x["law"], x["y"], np.random.default_rng(0),
                                  place=x["state"] if inside else None)
                  for x in (d, d[~d["left"] & ((d["state"] == 0) | (not inside))]))
    assert (r.n_treated, r.n_control) == (6, 12 if inside else 36)
    assert (r.estimate, r.se, r.p_value) == (without.estimate, without.se, without.p_value)
    assert r.path["event_time"].tolist() == [-3, -2, -1, 0, 1, 2]


def test_unbalanced_panels_and_policies_that_switch_off():
    df = _panel()
    keep = np.random.default_rng(3).random(len(df)) < 0.8
    d = df[keep]
    r = adoption_effect(d["unit"], d["year"], d["policy"], d["y"], np.random.default_rng(0))
    assert r.estimate == pytest.approx(5.0, abs=0.8)
    df["policy"] = (np.arange(len(df)) % 3 == 0).astype(int)
    off = adoption_effect(df["unit"], df["year"], df["policy"], df["y"], np.random.default_rng(0))
    assert np.isnan(off.estimate) and "switches" in off.reason


def _regions(moves: dict[str, float], seed=0, n=2400):
    """A common curve; each region in ``moves`` shifts by its own amount at t = 6."""
    rng = np.random.default_rng(seed)
    t, g = rng.uniform(0, 10, n), rng.choice(["East", "North", "South", "West"], n)
    shift = np.array([moves.get(k, 0.0) for k in g])
    return t, 0.3 * t + shift * (t >= 6) + rng.normal(size=n), g.astype(object)


@pytest.mark.parametrize("moves,moved,still", [
    ({"East": -1.5, "West": -1.5}, ["East", "West"], ["North", "South"]),
    ({"East": -1.5, "West": -1.4, "North": -1.6}, ["East", "North", "West"], ["South"]),
    ({"South": 1.5}, ["South"], ["East", "North", "West"]),
])
def test_the_groups_that_moved_are_told_from_those_that_did_not(moves, moved, still):
    t, y, g = _regions(moves)
    out = movers(t, y, g, 6.0, "jump", 3.0, np.random.default_rng(0))
    assert (out.moved, out.still) == (moved, still) and out.p_value < 0.01


def _five(seed, jump, moves, common=0.0, n=1500):
    """Five kinds of dated records over nine years; the kinds in ``moves`` jump at 5.25."""
    rng = np.random.default_rng(seed)
    t = np.sort(rng.uniform(0, 9, n))
    kind = rng.choice(list("ABCDE"), n, p=[0.4, 0.25, 0.15, 0.12, 0.08]).astype(object)
    after = t >= 5.25
    y = 0.1 * t + common * after + jump * (after & np.isin(kind, list(moves)))
    return t, y + rng.normal(size=n), kind


@pytest.mark.parametrize("moves, least, lead", [("A", 7, 4), ("AB", 2, -3)])
def test_the_whole_course_shows_who_left_where_few_rows_are_near_the_date(moves, least, lead):
    """In 60 tables one that left is found in 82% (17% next to the date), and two in 23% (23%)."""
    right, near = 0, 0
    for seed in range(12):
        t, y, kind = _five(seed, 1.0, moves)
        m = apart(t, y, kind, 5.25, "jump")
        right += m is not None and m.p_value <= 0.01 and m.moved == list(moves)
        m = movers(t, y, kind, 5.25, "jump", 2.0, np.random.default_rng(seed))
        near += m is not None and m.p_value <= 0.01 and m.moved == list(moves)
    assert right >= least and right - near >= lead


def test_kinds_that_moved_alike_are_not_told_apart():
    named = [apart(*_five(seed, 0.0, "", common=0.8), 5.25, "jump") for seed in range(20)]
    assert sum(m is not None and m.p_value <= 0.05 for m in named) <= 1


def test_all_but_one_kind_moved():
    m = apart(*_five(1, 1.5, "ACDE"), 5.25, "jump")
    assert m.moved == ["A", "C", "D", "E"] and m.still == ["B"] and m.p_value <= 0.001


def test_a_break_shared_by_all_groups_has_no_comparison_group():
    wrong = 0
    for seed in range(40):
        t, y, g = _regions(dict.fromkeys(["East", "North", "South", "West"], -1.5), seed)
        out = movers(t, y, g, 6.0, "jump", 3.0, np.random.default_rng(seed))
        wrong += out is not None and out.p_value < 0.01
    assert wrong <= 2
    # all move, but one of them more: no group stayed put
    t, y, g = _regions({"East": -3.0, "North": -1.8, "South": -1.8, "West": -1.8})
    assert movers(t, y, g, 6.0, "jump", 3.0, np.random.default_rng(0)) is None


@pytest.mark.filterwarnings("error")
def test_a_group_about_which_nothing_is_known_does_not_hide_who_moved():
    """Its weight is lost in rounding, and what was left for the others became 0 / 0."""
    rng = np.random.default_rng(0)
    t = np.tile(np.arange(12.0), 4)
    g = np.repeat(["a", "b", "c", "d"], 12)
    y = rng.normal(0, 1e-3, 48) + 2.0 * ((t >= 6) & (g == "a"))
    y[g == "d"] = rng.normal(0, 1e7, 12)
    out = movers(t, y, g, 6.0, "jump", 6.0, np.random.default_rng(0))
    assert "a" in out.moved and out.still == ["b", "c"] and out.p_value < 0.01


def test_thousands_of_counties_are_not_compared_with_each_other_again_and_again(monkeypatch):
    """A table of 2,200 counties took a quarter of an hour, all of it for this one step."""
    rng = np.random.default_rng(0)
    county, year = np.repeat(np.arange(1500), 20), np.tile(np.arange(20.0), 1500)
    y = rng.normal(size=year.size) + 8.0 * ((county < 2) & (year >= 12))
    measured = []
    monkeypatch.setattr(did, "group_series",
                        lambda *a, _was=did.group_series, **k: measured.append(1) or _was(*a, **k))
    m = apart(year, y, np.array([f"c{v}" for v in county], dtype=object), 12.0, "jump")
    assert m.moved == ["c0", "c1"] and len(m.still) == 1498
    assert len(measured) <= 3 * did.MOST_GROUPS


@pytest.mark.parametrize("all_adopt", [False, True])
def test_a_drift_inside_the_states_is_measured_there(all_adopt):
    """Counties are compared inside their state. Those with the policy had been drifting away from
    their neighbours by 0.3 a year and just went on: the drift explains the whole difference. What
    happens to a whole state, and a state in which every county has the policy at last, do not
    disturb that."""
    rng = np.random.default_rng(1)
    unit, year = (x.ravel() for x in np.indices((60, 16)))
    state, law = unit // 10, unit % 10 < 3 + unit // 10
    start = np.where(law, 8 + unit % 2 * 2, np.inf)
    if all_adopt:
        start = np.where(state == 5, 8 + unit % 2 * 2, start)
        law = law | (state == 5)
    boom = rng.normal(0, 2, (6, 16))[state, year]
    y = rng.normal(size=60)[unit] + boom + 0.3 * law * year + 0.3 * rng.normal(size=unit.size)
    r = adoption_effect(unit, year, year >= start, y, np.random.default_rng(0), place=state)
    assert r.estimate > 1.5 and r.pretrend_p < 0.01
    assert r.drift == pytest.approx(r.estimate, rel=0.15)
    quiet = adoption_effect(unit, year, year >= start, y - 0.3 * law * year + 2 * (year >= start),
                            np.random.default_rng(0), place=state)
    assert quiet.estimate == pytest.approx(2, abs=0.2) and quiet.pretrend_p > 0.05
    assert abs(quiet.drift) < 0.3


def test_an_outcome_that_never_moves_without_the_policy_shows_no_effect():
    """Executions per head rose "once executions rose above zero": strong evidence, but the rate is
    nothing else than their number divided by the people. Where there are none it is always zero, so
    nothing shows how it would have moved. A large effect on an outcome that moves stays one."""
    rng = np.random.default_rng(0)
    unit, year = (x.ravel() for x in np.indices((40, 12)))
    start = np.where(unit < 12, 5 + unit % 4, np.inf)
    on = year >= start
    people = np.exp(rng.normal(3, 0.5, 40))[unit] * 1.01**year
    r = adoption_effect(unit, year, on, on / people, np.random.default_rng(0))
    assert np.isnan(r.estimate) and np.isnan(r.p_value)
    assert "never changes by itself" in r.reason
    grows = adoption_effect(unit, year, on, on / people + unit + 3 * year, np.random.default_rng(0))
    assert np.isnan(grows.p_value)  # everywhere by the same amount
    huge = adoption_effect(unit, year, on, 50 * on + rng.normal(size=unit.size),
                           np.random.default_rng(0))
    assert huge.estimate == pytest.approx(50, abs=1) and huge.p_value < 1e-4


def test_few_cells_without_the_policy_are_no_proof_that_nothing_moves():
    """With two periods before for two of five units, a level for each fits everything exactly."""
    rng = np.random.default_rng(3)
    unit, year = (x.ravel() for x in np.indices((6, 2)))
    r = adoption_effect(
        unit,
        year,
        (unit < 4) & (year > 0),
        rng.normal(size=12) + (unit < 4) * year,
        np.random.default_rng(0),
    )
    assert "never changes by itself" not in (r.reason or "")


def _grants(seed=0, later=0.0, units=90, years=6, known=0.9, noise=6.0):
    """Firms train their people 30 hours more in the year of a grant, and ``later`` more after it.
    ``grant`` is 1 in that year only, and ``cgrant`` says whether there has been one."""
    rng = np.random.default_rng(seed)
    firm, year = np.repeat(np.arange(units), years), np.tile(np.arange(2001, 2001 + years), units)
    start = np.where(rng.random(units) < 0.5, rng.choice([2003, 2004], units), 9999)[firm]
    hours = (20 + rng.normal(0, 5, units)[firm] + rng.normal(0, 1, years)[year - 2001]
             + np.where(year == start, 30, np.where(year > start, later, 0))
             + rng.normal(0, noise, firm.size))
    df = pd.DataFrame({"firm": [f"F{i:03d}" for i in firm], "year": year,
                       "cgrant": (year >= start).astype(int), "hours": hours.round(1)})
    return df.assign(grant=(year == start).astype(int))[rng.random(firm.size) < known]


def _effect(df, policy="cgrant"):
    return adoption_effect(df.firm, df.year, df[policy], df.hours, np.random.default_rng(0),
                           permutations=199, spells=True)


@pytest.mark.parametrize("later", [0.0, 30.0, 70.0])
def test_the_first_period_of_a_policy_and_the_later_ones(later):
    for seed in range(3):
        e = _effect(_grants(seed, later))
        for (size, se), true in ((e.start, 30), (e.later, later)):
            assert abs(size - true) < 3 * se and 0.5 < se < 5
        assert (e.differ_p <= 0.05) is (later != 30)
        assert e.levels[0] - e.start[0] == pytest.approx(20, abs=4)
    assert np.isnan(_effect(_grants(0, later), "grant").later[0])  # never for more than one year


def _law(df, **more):
    out = sweep(df, rng=np.random.default_rng(0), designs=["policy"], targets=["hours"],
                replicas=199, **more)
    f, = [f for f in out.findings if f.grade != "weak"]
    return f, {c.name: c for c in f.checks}


def test_an_effect_of_one_year_is_not_told_as_one_that_stays():
    """An average of 30 hours in the first year and of none in two later ones is neither."""
    f, checks = _law(_grants().drop(columns="grant"))
    assert checks["lasts"].passed is False and f.grade == "moderate"
    assert "% of the change is left" in checks["lasts"].detail
    assert f.headline == "A rise in hours in the first year after cgrant switches on, and not later"
    assert f.effect.estimate == pytest.approx(30, abs=4)
    assert "In the first year the average of hours is" in f.sentence
    assert ", and later " in f.sentence and "Afterwards" not in f.sentence


def test_an_effect_that_stays_is_told_as_before():
    f, checks = _law(_grants(later=30.0).drop(columns="grant"))
    assert checks["lasts"].passed is True and f.grade == "strong"
    assert f.headline == "A rise in hours once cgrant switches on"
    assert "Afterwards the average of hours is" in f.sentence and "later" not in f.sentence


def test_of_a_grant_and_its_running_maximum_the_better_one_is_told():
    for known in (1.0, 0.9):
        f, checks = _law(_grants(known=known))
        assert f.test.group == "grant" and f.grade == "strong"
        assert f.headline == "A rise in hours while grant is in force"
        assert checks["gone afterwards"].passed is True and "lasts" not in checks
    assert _law(_grants(later=30.0))[0].test.group == "cgrant"
    # a column whose name says that it is the change of another one is a mark and no more
    table = build_table(_grants(known=1.0).rename(columns={"grant": "ccgrant"}))
    assert table.skipped["ccgrant"] == "the change in cgrant"
