"""Changes that last only for a while: both ends, what looks like one, and how large they are."""

import re
import warnings
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from natex.data.parse import dates_to_decimal_years
from natex.sweep.breaks import BreakScanner, BreakTest, bin_series
from natex.sweep.columns import build_table
from natex.sweep.designs import ROWS, Job, failed_tests, plan, run_job
from natex.sweep.did import apart, gap_effect, group_series, movers
from natex.sweep.findings import examine, grade_of
from natex.sweep.runner import sweep
from natex.sweep.spell_findings import _held_fixed
from natex.sweep.spells import (
    LONGEST,
    Course,
    Noise,
    SpellScanner,
    by_counting,
    counted,
    during,
    of_rows,
    parts,
    placebo_spells,
    spell_size,
)


def _scanner(m, **more):
    x = np.arange(m, dtype=float)
    return SpellScanner(BreakScanner(x, x, np.full(m, 10.0), serial=True), **more)


def _during(m, first, length):
    t = np.arange(m)
    return (t >= first) & (t < first + length)


def _ar(rng, m, rho):
    e = rng.normal(size=m)
    e[0] /= np.sqrt(1 - rho**2)
    for t in range(1, m):
        e[t] += rho * e[t - 1]
    return e


# ---------------------------------------------------------------------------------------
# the statistic
# ---------------------------------------------------------------------------------------


def test_the_spells_that_are_tried():
    pairs = {(int(a), int(b)) for a, b in _scanner(80).pairs}
    low, high = min(a for a, _ in pairs), max(b for _, b in pairs)
    assert low >= 4 and high <= 76  # something is left on both sides
    assert pairs == {(a, a + k) for k in range(2, int(LONGEST * 80) + 1)
                     for a in range(low, high - k + 1)}  # every start with every length


@pytest.mark.parametrize("length", [12, 30])
def test_a_spell_is_found_wherever_it_begins(length):
    """Values that hang together tell a spell from a wave by its two edges alone, so with a start
    that is a few periods off a long spell would look like noise."""
    scanner, t = _scanner(120), np.arange(120)
    for start in range(30, 38):
        y = np.random.default_rng(start).normal(size=120)
        for i in range(1, 120):
            y[i] = 0.5 * y[i - 1] + y[i]
        found = scanner.locate(y + 7 * ((t >= start) & (t < start + length)))
        assert abs(found[0] - start) <= 1 and abs(found[1] - start - length) <= 1, start


def test_a_spell_is_found_with_both_of_its_ends():
    rng = np.random.default_rng(1)
    y = 0.05 * np.arange(80) + rng.normal(size=80) + 5 * _during(80, 30, 7)
    t = _scanner(80).scan(y, rng)
    assert (t.kind, t.cutoff, t.end) == ("spell", 30, 37)
    assert t.p_value <= 0.001
    assert t.gap == (29, 30) and t.cutoff_ci[0] <= 30 <= t.cutoff_ci[1]
    assert (t.n, t.n_left, t.n_right) == (800, 730, 70)


def test_the_last_period_is_no_change_that_is_over():
    """Nothing follows it. The search in all rows leaves it out, and so must the one in half of
    them: it asked for the time after the end of the table."""
    y, any_period = np.random.default_rng(0).normal(0, 1, 60), np.ones(60, dtype=bool)
    y[30:33] += 4
    for odd in (-1, 0):
        z = y.copy()
        z[odd] += 9
        first, stop, sign = _scanner(60).locate(z, any_period)
        assert (first, stop, sign) == (30, 33, 1.0)


@pytest.mark.parametrize("part, ends", [
    ([0.5, 1, 1, 0.5], [(40, 43), (40, 44), (41, 43), (41, 44)]),  # nobody can tell which
    ([0.1, 1, 1, 1, 0.2], [(41, 44)]), ([0.9, 1, 0.8], [(40, 43)])])
def test_a_change_that_begins_and_ends_within_a_period(part, ends):
    """It began on the 15th. With whole months only, that looked like a wave that comes and goes."""
    rng = np.random.default_rng(8)
    y = 0.6 * rng.normal(size=80)
    y[40:40 + len(part)] += 5 * np.array(part)
    t = _scanner(80).scan(y, rng)
    assert t.p_value <= 0.01 and (t.cutoff, t.end) in ends


def test_a_drop_is_a_spell_as_well():
    rng = np.random.default_rng(2)
    t = _scanner(60).scan(rng.normal(size=60) - 6 * _during(60, 20, 4), rng)
    assert t.p_value <= 0.01 and (t.cutoff, t.end) == (20, 24)


@pytest.mark.parametrize("shape", ["jump", "bend", "wave", "growth"])
def test_other_shapes_are_no_spell(shape):
    scan, t, wrong = _scanner(72), np.arange(72), 0
    curve = {"jump": 6.0 * (t >= 40), "bend": 0.4 * np.clip(t - 30, 0, None),
             "wave": 6 * np.exp(-0.5 * ((t - 35) / 7) ** 2), "growth": np.exp(t / 25)}[shape]
    for seed in range(20):
        rng = np.random.default_rng([seed, 5])
        wrong += scan.scan(curve + rng.normal(size=72), rng, replicas=199).p_value <= 0.05
    assert wrong <= 3


@pytest.mark.parametrize(("first", "new"), [(60, 30), (40, 40), (34, 40)])
def test_a_rush_and_a_new_level(first, new):
    """Six periods from ``first`` on are different, and from ``new`` on another level holds: far
    from each other, from the same day on, and as soon as the rush is over."""
    rng, t, scan = np.random.default_rng(9), np.arange(96), _scanner(96)
    y = rng.normal(size=96) + 4 * _during(96, first, 6) + (-3 if new > first else 3) * (t >= new)
    found = scan.scan(y, rng)
    assert found.p_value <= 0.01 and abs(found.cutoff - first) <= 1 and (
        abs(found.end - first - 6) <= 1)


@pytest.mark.parametrize("second", [44, 60, 82])
def test_two_changes_that_stay_are_no_spell(second):
    """The level between them is another one only for a while, but it never comes back."""
    scan, wrong, t = _scanner(96), 0, np.arange(96)
    for seed in range(20):
        rng = np.random.default_rng([seed, second])
        y = rng.normal(size=96) + 4.0 * (t >= 36) + 4.0 * (t >= second)
        wrong += scan.scan(y, rng, replicas=199).p_value <= 0.05
    assert wrong <= 3


@pytest.mark.parametrize("noise", ["normal", "heavy", "skewed", "sticky", "walk"])
def test_noise_is_seldom_a_spell(noise):
    scan, wrong = _scanner(60), 0
    for seed in range(50):
        rng = np.random.default_rng([seed, 7])
        y = {"normal": lambda: rng.normal(size=60), "heavy": lambda: rng.standard_t(3, 60),
             "skewed": lambda: np.exp(rng.normal(size=60)), "sticky": lambda: _ar(rng, 60, 0.9),
             "walk": lambda: np.cumsum(rng.normal(size=60))}[noise]()
        wrong += scan.scan(y, rng, replicas=199).p_value <= 0.05
    assert wrong <= 7  # one time in 600 there are more by chance


@pytest.mark.parametrize("seed", [2, 3, 5])
def test_two_bad_months_in_twenty_years_are_seen(seed):
    """Half as many drug trials as usual in the two months of a shutdown. Where several months share
    a position that is one odd value, and nobody can tell it from chance."""
    from natex.sweep.runner import sweep

    rng = np.random.default_rng([seed, 11])
    y = 100 + _ar(rng, 250, 0.3) - 6 * _during(250, 190, 2)
    df = pd.DataFrame({"month": pd.date_range("2005-01-01", periods=250, freq="MS"), "trials": y})
    (f,) = sweep(df, rng=np.random.default_rng(0), replicas=199).findings
    assert f.headline == "A temporary drop in trials from Nov 2020 to Dec 2020"
    assert f.test.p_value <= 0.02


def test_one_odd_period_is_an_event_where_its_noise_is_known():
    rng, scan = np.random.default_rng(3), _scanner(72)
    odd = _during(72, 40, 1)
    values = rng.normal(size=72) + 12 * odd
    t = scan.scan(values, rng)
    assert t.p_value > 0.05 and (t.cutoff, t.end) == (40, 41)  # four times as far as the next one
    assert t.gain > 20  # it is there, and no lasting change is told in its place
    rows = 2 * np.sqrt(rng.poisson(np.where(odd, 160, 60)) + 3 / 8)
    t = scan.scan(rows, rng, noise=counted(72))
    assert t.p_value <= 0.001 and (t.cutoff, t.end) == (40, 41)


def test_two_odd_periods_are_no_event():
    """Months in which rows come in lots: when it happens twice it may happen again."""
    rng, scan = np.random.default_rng(4), _scanner(72)
    y = rng.poisson(40, 72)
    y[[20, 50]] = 100
    t = scan.scan(2 * np.sqrt(y + 3 / 8), rng, noise=counted(72))
    assert t.p_value > 0.05


@pytest.mark.parametrize("world", ["few", "growing", "scattered"])
def test_counts_are_seldom_a_spell(world):
    scan, wrong, t = _scanner(72), 0, np.arange(72)
    for seed in range(50):
        rng = np.random.default_rng([seed, 11])
        rate = {"few": np.full(72, 4.0), "growing": np.exp(t / 18),
                "scattered": 50 * rng.gamma(8, 1 / 8, 72)}[world]
        y = 2 * np.sqrt(rng.poisson(rate) + 3 / 8)
        wrong += scan.scan(y, rng, replicas=199, noise=counted(72)).p_value <= 0.05
    assert wrong <= 7


def test_rows_that_come_by_the_calendar_are_no_events():
    """One row a month, for which the leap day makes February a bit longer. Next to that nothing
    varies at all, so any trifle would be an event if chance were not known to do more."""
    rows = np.ones(96)
    rows[[37, 38]] = 0.97
    t = _scanner(96).scan(2 * np.sqrt(rows + 3 / 8), np.random.default_rng(0), noise=counted(96))
    assert t.p_value == 1 and t.gain < 0
    t = _scanner(96).scan(2 * np.sqrt(20 * rows + 3 / 8), np.random.default_rng(0),
                          noise=counted(96))
    assert t.p_value == 1 and t.gain < 0


def test_one_row_per_month_with_the_month_in_a_column_of_its_own():
    rng, month = np.random.default_rng(0), pd.date_range("2001-02-01", periods=78, freq="MS")
    df = pd.DataFrame({"month": month.month, "year": month.year, "id": np.arange(302, 380),
                       "approval": 60 + np.cumsum(rng.normal(size=78))})
    found = run_job(build_table(df), Job("arrivals", "year + month", (ROWS,)), rng)
    assert {q.kind: q.p_value > 0.5 for q in found} == {"jump": True, "kink": True, "spell": True}


def test_no_period_has_enough_rows_to_be_judged_by_itself():
    y = np.array([3.3, 3.8, 0.3, -1.3, 0.9, 0.4, -0.5, 0.6, 0.4, 0.3, 0, 0.5, -0.7, -0.2, -0.5, 0.6,
                  0])
    few = Noise("averages", np.full(17, 0.01), np.full(17, 3.0))
    t = _scanner(17).scan(y, np.random.default_rng(0), noise=few)
    assert t.p_value == 1 and 4 <= t.cutoff < t.end <= 13  # where one can begin and end


def test_ends_that_were_fixed_before():
    rng = np.random.default_rng(5)
    y = rng.normal(size=60) + 2.2 * _during(60, 25, 5)
    free, fixed = _scanner(60).scan(y, rng), _scanner(60, ends=(25, 30)).scan(y, rng)
    assert (fixed.cutoff, fixed.end) == (25, 30)
    assert fixed.p_value < free.p_value and fixed.p_value <= 0.05
    one = _scanner(60, ends=(40, 41)).scan(y + 9 * _during(60, 40, 1), rng)
    assert one.p_value <= 0.01  # nobody chose it because it stands out
    assert "before it and after it" in _scanner(60, ends=(1, 5)).reason


def test_a_stretch_that_somebody_named_may_be_long():
    """A programme ran for 24 of 60 months. Its two ends are no pair of lasting changes that
    describes the series as well: they are the programme."""
    rng = np.random.default_rng(5)
    y = rng.normal(size=60) + 2.5 * _during(60, 18, 24)
    assert _scanner(60, ends=(18, 42)).scan(y, rng).p_value <= 0.01


@pytest.mark.parametrize("periods, middle", [(120, 0.0), (120, 0.5), (60, 0.5)])
def test_two_lasting_changes_are_no_temporary_one(periods, middle):
    """Up, and up again a little later. In the middle of a period as well: a temporary change may
    begin there, so what it is compared with must be able to do the same."""
    rng, t = np.random.default_rng(2), np.arange(periods)
    first, second = periods * 4 // 9, periods * 5 // 9
    y = rng.normal(size=periods) + 14 * sum(
        (t > at) + (1 - middle) * (t == at) for at in (first, second))
    got = _scanner(periods).scan(y, rng)
    assert got.p_value == 1 and got.gain <= 0


def test_a_temporary_change_next_to_one_that_lasts():
    """What the better description needs is told: others must not take it for a contradiction."""
    rng = np.random.default_rng(3)
    y = rng.normal(size=120) + 6 * _during(120, 30, 12)
    alone, both = (_scanner(120).scan(v, rng) for v in (y, y - 6 * (np.arange(120) >= 70)))
    assert (alone.cutoff, alone.end) == (both.cutoff, both.end) == (30, 42)
    assert alone.beside == np.inf and alone.lone == alone.gain
    assert both.beside == 70 and both.lone < both.gain - 20
    assert alone.p_value <= 0.01 and both.p_value <= 0.01


def test_a_dozen_periods_hold_one_change():
    """Where the level rises, its first two values are a little higher still. That is no rise for
    two years on top of another one that lasts: nobody could tell."""
    y = np.array([100.4, 99.6, 101.9, 100.3, 98.4, 101.1, 124.9, 123.8, 118.9, 117.2, 119.1, 121.1])
    got = _scanner(12).scan(y, np.random.default_rng(0))
    assert got.p_value == 1 and got.beside == np.inf


def test_series_that_cannot_be_asked():
    rng = np.random.default_rng(6)
    t = _scanner(40).scan(np.full(40, 3.0), rng)
    assert np.isnan(t.p_value) and np.isnan(t.end) and t.reason == "constant outcome"
    t = _scanner(8).scan(rng.normal(size=8), rng)
    assert np.isnan(t.p_value) and "8 distinct positions" in t.reason


def test_the_same_seed_gives_the_same_answer():
    y = np.random.default_rng(7).normal(size=60) + 3 * _during(60, 20, 4)
    a, b = (_scanner(60).scan(y, np.random.default_rng(0)) for _ in range(2))
    assert a == b


# ---------------------------------------------------------------------------------------
# what the rows say about the noise
# ---------------------------------------------------------------------------------------


def test_the_noise_of_averages_over_rows():
    rng = np.random.default_rng(8)
    index = np.repeat(np.arange(30), 20)
    y = rng.normal(0, 3, index.size)
    x, twenty = np.arange(600.0), np.full(30, 20.0)
    noise = of_rows(x, index, y, twenty)
    assert noise.kind == "averages" and noise.alone.all()
    assert noise.variance.mean() == pytest.approx(9 / 20, rel=0.15)
    assert of_rows(x, index, (y > 0).astype(float), twenty).kind == "shares"
    assert of_rows(x[:60], np.arange(60) // 2, rng.normal(size=60), np.full(30, 2.0)) is None
    assert of_rows(x, index, np.repeat(rng.normal(size=30), 20), twenty) is None
    some = Noise("averages", np.ones(3), np.array([1.0, 5.0, 40.0]))
    assert some.alone.tolist() == [False, True, True]


def test_rows_that_came_together_count_for_less():
    """Three models of one paper share their day, and their maker as well."""
    rng, ten = np.random.default_rng(12), np.full(40, 10.0)
    index, place = np.repeat(np.arange(40), 10), np.tile(np.arange(10), 40)
    x, y = index + np.where(place < 3, 0, place) / 10, rng.normal(size=400)
    noise = of_rows(x, index, y, ten)
    assert noise.alone.all() and (noise.rows == 10).all()  # they share their day and nothing else
    y[place < 3] = np.repeat(rng.normal(size=40), 3)
    noise = of_rows(x, index, y, ten)
    assert not noise.alone.any()  # one of ten events could have brought three of ten rows
    assert noise.rows == pytest.approx(100 / 16, rel=0.1)  # as sure as an average of six rows
    alone = of_rows(np.arange(400.0), index, y, ten)
    assert noise.variance == pytest.approx(1.6 * alone.variance, rel=0.1)
    y = ((place < 3) & (index == 20)).astype(float)  # all three rows of one maker
    assert not of_rows(x, index, y, ten).alone.any()
    # a whole day is all that a table with one date per month shows of it
    assert of_rows(index.astype(float), index, y, ten).alone.all()


def test_a_period_whose_rows_came_all_together_has_at_least_one_of_them():
    """All ten rows count for one then, or for hardly less than one."""
    rng, rows = np.random.default_rng(13), np.full(60, 6.25)
    rows[7] = 1 - 1e-12
    y = np.round(rng.binomial(6, 0.3 + 0.6 * _during(60, 30, 5)) / 6, 3)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        t = _scanner(60).scan(y, rng, noise=Noise("shares", 0.21 / rows, rows))
    assert t.p_value <= 0.05 and (t.cutoff, t.end) == (30, 35)


# ---------------------------------------------------------------------------------------
# how large it is
# ---------------------------------------------------------------------------------------


def _course(y, inside, variance=None):
    return Course(np.arange(y.size, dtype=float), y, np.ones(y.size), inside, variance)


def test_the_size_against_what_before_and_after_imply():
    rng, inside = np.random.default_rng(9), _during(60, 30, 6)
    s = spell_size(_course(10 + 0.5 * np.arange(60) + rng.normal(0, 0.5, 60) + 8 * inside, inside))
    assert s.estimate == pytest.approx(8, abs=0.8)
    assert s.ci[0] < 8 < s.ci[1] and s.p_value < 1e-6
    assert s.level == pytest.approx(10 + 0.5 * 32.5 + 8, abs=0.8)
    assert s.line[0] == pytest.approx(25, abs=0.8) and s.line[1] == pytest.approx(0.5, abs=0.05)
    assert abs(s.remains) < 0.15  # it is back afterwards
    assert s.n == (54, 6)


def test_what_stays_afterwards():
    rng, inside = np.random.default_rng(10), _during(60, 30, 6)
    y = rng.normal(0, 0.3, 60) + 4 * inside + 3 * (np.arange(60) >= 36)
    assert spell_size(_course(y, inside)).remains == pytest.approx(0.75, abs=0.2)


def test_a_level_that_climbs_during_the_spell_and_never_comes_back():
    """An allowance before, during and after a war. The last step down is as large as the first one
    up, but that does not bring it back."""
    y = np.r_[50, 43, 32, 37, 53, 102, 138, 141, 244, 238, 193, 169, 150, 147, 163]
    s = spell_size(_course(y.astype(float), _during(15, 5, 5)))
    assert s.estimate > 0 and s.remains > 1


@pytest.mark.parametrize("length", [1, 4])
@pytest.mark.parametrize("rho", [0.0, 0.5])
def test_the_interval_holds_the_truth(length, rho):
    held = 0
    for seed in range(120):
        rng = np.random.default_rng([seed, 13])
        inside = _during(60, int(rng.integers(12, 44)), length)
        s = spell_size(_course(_ar(rng, 60, rho) + 4 * inside, inside), rho=rho)
        held += s.ci[0] <= 4 <= s.ci[1]
    assert held >= 104  # 87%: with 93% that happens in one of 100 runs


def test_a_size_that_cannot_be_told():
    y = np.random.default_rng(11).normal(size=30)
    assert np.isnan(spell_size(_course(y, np.zeros(30, bool))).estimate)
    assert np.isnan(spell_size(_course(y[:9], _during(9, 1, 4))).estimate)  # one period before it


def test_a_rush_soon_after_a_new_level_began_is_measured_with_what_came_after_it():
    """A law doubled the number of entries in July, and in September, at a deadline, there were
    four times as many again. Between the two there is next to nothing to compare with."""
    y = 6 + np.random.default_rng(3).normal(0, 0.3, 40) + 18 * _during(40, 2, 2)
    s = spell_size(_course(y, _during(40, 2, 2)))
    assert s.ci[0] < 18 < s.ci[1] and s.estimate == pytest.approx(18, abs=1)
    early = spell_size(_course(y[1:], _during(39, 1, 2)))
    assert early.estimate == pytest.approx(18, abs=1)
    assert np.isnan(early.remains)  # one value does not tell whether all is as before


# ---------------------------------------------------------------------------------------
# asked along time, in three designs
# ---------------------------------------------------------------------------------------


def _year(day):
    return float(dates_to_decimal_years(pd.Series([pd.Timestamp(day)]))[0])


def _visits(seed=0, n=3000, during=("2020-03-16", "2020-06-01"), wait=0.0, only=None, rush=0.0):
    """Visits to three clinics in four years. During the strike people wait longer, everywhere or
    in one clinic only, or more of them come."""
    rng = np.random.default_rng(seed)
    first, last = pd.Timestamp("2018-01-01"), pd.Timestamp("2021-12-31")
    a, b = (pd.Timestamp(d) for d in during)
    day = rng.integers(0, (last - first).days + 1, n)
    more = rng.integers((a - first).days, (b - first).days,
                        int(rush * n * (b - a) / (last - first)))
    date = first + pd.to_timedelta(np.r_[day, more], unit="D")
    clinic = rng.choice(["Ash", "Birch", "Cedar"], date.size, p=[0.4, 0.35, 0.25])
    on = (date >= a) & (date < b) & (True if only is None else clinic == only)
    minutes = rng.gamma(4, 5, date.size) + wait * on
    return pd.DataFrame({"date": date.strftime("%Y-%m-%d"), "minutes": np.round(minutes, 1),
                         "clinic": clinic})


def _asked(df, design, target, group=None, **more):
    table = build_table(df)
    tests = run_job(table, Job(design, "date", (target,), group, **more), np.random.default_rng(1))
    return {t.kind: t for t in tests}


def test_bins_do_not_mix_what_lies_on_both_sides_of_two_points():
    x = np.repeat(np.arange(1000.0), 3)
    b = bin_series(x, 40, split=(503, 508))
    assert {503.0, 508.0} <= set(b.start)
    assert b.count[np.searchsorted(b.start, 503)] == 15


def test_a_change_that_ends_is_asked_for_along_time_only():
    table = build_table(_visits())
    df = _visits().assign(age=np.random.default_rng(0).normal(50, 15, 3000))
    along = {j.design for j in plan(build_table(df))}
    assert {"its", "did", "arrivals", "rd"} <= along
    for job in plan(table, designs=["its", "did", "arrivals"]):
        kinds = [t.kind for t in failed_tests(job, "why")]
        assert kinds == ["jump", "kink", "spell"] * len(job.targets)
    rd = next(j for j in plan(build_table(df), designs=["rd"]) if j.running == "age")
    assert {t.kind for t in failed_tests(rd, "why")} == {"jump", "kink"}


def test_a_place_named_in_advance_is_no_stretch_and_a_stretch_is_no_place():
    table, a, b = build_table(_visits()), _year("2020-03-16"), _year("2020-06-01")
    one = plan(table, at=[("date", a, "strike")])
    assert {t.kind for j in one for t in failed_tests(j, "why")} == {"jump", "kink"}
    both = plan(table, at=[("date", (a, b), "strike")])
    assert {j.design for j in both} == {"its", "did", "arrivals"}
    assert all((j.at, j.end, j.label) == (a, b, "strike") for j in both)
    for job in both:
        for t in run_job(table, job, np.random.default_rng(0), replicas=99):
            assert t.kind == "spell" and t.reason is None
            assert t.cutoff == pytest.approx(a) and t.end == pytest.approx(b)


def test_people_wait_longer_for_a_while():
    t = _asked(_visits(wait=9), "its", "minutes")["spell"]
    assert t.p_value <= 0.001 and t.gain > 10
    assert t.cutoff == pytest.approx(_year("2020-03-16"), abs=3 / 365)  # to the day, not the bin
    assert t.end == pytest.approx(_year("2020-06-01"), abs=3 / 365)
    assert t.n_left + t.n_right == t.n == 3000 and 100 < t.n_right < 220
    assert t.row()["end"] == t.end


def test_people_wait_longer_in_one_clinic():
    tests = _asked(_visits(wait=14, only="Birch"), "did", "minutes", "clinic = Birch")
    t = tests["spell"]
    assert t.p_value <= 0.001
    assert abs(t.cutoff - _year("2020-03-16")) < 0.08 and abs(t.end - _year("2020-06-01")) < 0.08
    assert t.gain > tests["jump"].gain + 6 and t.gain > tests["kink"].gain + 6


def test_more_people_come_for_a_month():
    df = _visits(during=("2019-09-01", "2019-10-01"), rush=2.5)
    tests = _asked(df, "arrivals", ROWS)
    t = tests["spell"]
    assert t.p_value <= 0.001 and t.counts == "periods"
    assert during(build_table(df)["date"], t.cutoff, t.end, whole=True) == "in Sep 2019"
    assert t.gain > tests["jump"].gain + 6
    assert np.isnan(tests["jump"].end) and np.isnan(tests["kink"].row()["end"])


def test_days_of_a_named_stretch_are_counted_from_its_first_to_its_last():
    df = _visits(during=("2020-03-16", "2020-06-01"), rush=1.5)
    t = _asked(df, "arrivals", ROWS, at=_year("2020-03-16"), end=_year("2020-06-01"))["spell"]
    assert t.p_value <= 0.001
    few = _asked(df, "arrivals", ROWS, at=_year("2018-01-20"), end=_year("2018-02-20"))["spell"]
    assert np.isnan(few.p_value) and "before it and after it" in few.reason


def test_the_answers_about_lasting_changes_stay_as_they_were():
    """The new question draws its random numbers from a generator of its own."""
    table = build_table(_visits(wait=2))
    for design, target, group in (("its", "minutes", None), ("did", "minutes", "clinic = Ash"),
                                  ("arrivals", ROWS, None)):
        job, jobs = Job(design, "date", (target,), group), []
        for kinds in (("jump", "kink"), ("jump", "kink", "spell")):
            with pytest.MonkeyPatch.context() as m:
                m.setitem(__import__("natex.sweep.designs", fromlist=["x"]).KINDS_OF, design, kinds)
                tests = run_job(table, job, np.random.default_rng(3), replicas=199)
                jobs.append([(t.kind, t.cutoff, t.p_value) for t in tests][:2])
        assert jobs[0] == jobs[1]


def test_a_series_of_one_unit_with_a_strike():
    rng, months = np.random.default_rng(2), pd.date_range("2010-01-01", periods=96, freq="MS")
    y = 50 + np.cumsum(rng.normal(0, 0.3, 96)) + rng.normal(0, 1, 96)
    y[60:64] -= 12
    df = pd.DataFrame({"month": months.strftime("%Y-%m-%d"), "output": y})
    table = build_table(df)
    t = {t.kind: t for t in run_job(table, Job("its", table.series, ("output",)),
                                    np.random.default_rng(1))}["spell"]
    assert t.p_value <= 0.01
    assert (table["month"].show(t.cutoff), table["month"].show(t.end)) == ("Jan 2015", "May 2015")


# ---------------------------------------------------------------------------------------
# elsewhere, in the other half, in other groups
# ---------------------------------------------------------------------------------------


def _drifting(rng, m=80, inside=(40, 44), effect=0.0, after=0.0, slope=0.02):
    at = np.arange(m, dtype=float)
    on = (at >= inside[0]) & (at < inside[1])
    y = 5 + slope * at + rng.normal(size=m) + effect * on + after * (at >= inside[1])
    return Course(at, y, np.ones(m), on)


def test_no_other_stretch_of_the_same_length_shows_as_much():
    c = _drifting(np.random.default_rng(0), effect=6)
    p = placebo_spells(c, spell_size(c).width)
    assert 20 <= p.effects.size <= 40 and p.p_value == pytest.approx(1 / (p.effects.size + 1))
    assert p.own == pytest.approx(spell_size(c).estimate)
    calm = [placebo_spells(_drifting(np.random.default_rng(s)), 30.0).p_value for s in range(60)]
    assert np.mean(np.array(calm) <= 0.1) <= 0.2  # as often as luck has it
    none = placebo_spells(_drifting(np.random.default_rng(0), m=12, inside=(4, 7)), 9.0)
    assert np.isnan(none.p_value)


def test_placebo_stretches_do_not_reach_across_the_spell():
    c = _drifting(np.random.default_rng(3), effect=50)
    p = placebo_spells(c, 40.0)
    assert np.abs(p.effects).max() < 5  # none of them holds a part of it
    assert not ((p.cutoffs > 36) & (p.cutoffs < 44)).any()


@pytest.mark.parametrize("seed, after, known", [
    (5, 4, False), (4, 5, False), (0, 6, False), (5, 24, True)])
def test_halves_say_nothing_about_a_spell_that_ends_too_close_to_the_end(seed, after, known):
    """Four months follow it, two in each half, and nobody can look for its end there. So every
    half found something else, and a rise of four standard deviations over ten months was
    "confirmed in the other half only 0 of 10 times". Nor can they with five or six months."""
    k = np.arange(120)
    y = np.random.default_rng(seed).normal(size=120)
    y += 4.0 * ((k >= 110 - after) & (k < 120 - after))
    d = pd.DataFrame({"month": pd.date_range("2016-01-01", periods=120, freq="MS"), "sales": y})
    f = sweep(d, rng=np.random.default_rng(0), workers=1).findings[0]
    assert f.test.kind == "spell" and f.grade == "moderate"
    halves = next(c for c in f.checks if c.name == "held-out halves")
    assert halves.passed is (True if known else None)


def test_halves_say_nothing_about_a_named_stretch_that_is_too_long_for_them():
    """Somebody named four of ten years. Half of the months try stretches up to fifteen of them, and
    the 24 that were named count for more: a clear rise was "confirmed only 14 of 41 times"."""
    k = np.arange(120)
    y = np.random.default_rng(0).normal(size=120) + 1.5 * ((k >= 36) & (k < 84))
    d = pd.DataFrame({"month": pd.date_range("2010-01-01", periods=120, freq="MS"), "sales": y})
    f = sweep(d, rng=np.random.default_rng(0), designs=["its"], workers=1, search=False,
              at=[("month", ("2013-01-01", "2016-12-31"), "the programme")]).findings[0]
    assert f.test.kind == "spell" and f.test.clear and f.grade == "moderate"
    halves = next(c for c in f.checks if c.name == "held-out halves")
    assert halves.passed is None
    assert halves.detail == "the halves were not asked: it lies too near an end for them, or " \
                            "lasts longer than they look for"


@pytest.mark.parametrize("size", [3, 15])
def test_one_month_in_which_every_shop_sells_more_is_found_again_in_other_shops(size):
    """Halves only looked for changes of two months or more. What they found was that month and the
    one after it, so even fifteen standard deviations were "confirmed 0 of 10 times"."""
    rng = np.random.default_rng(1)
    shop, month = np.repeat(np.arange(40), 48), np.tile(np.arange(48), 40)
    y = rng.normal(size=40)[shop] + rng.normal(size=1920) + size * (month == 24)
    d = pd.DataFrame({
        "shop": [f"s{k:02d}" for k in shop], "sales": (50 + 5 * y).round(2),
        "month": pd.date_range("2018-01-01", periods=48, freq="MS")[month]})
    f = next(f for f in sweep(d, rng=np.random.default_rng(1), designs=["its"], workers=1,
                              targets=["sales"]).findings if f.test.clear)
    assert f.headline == "A temporary rise in sales in Jan 2020" and f.grade == "moderate"
    halves = next(c for c in f.checks if c.name == "held-out halves")
    assert halves.passed and "10 of 10 times" in halves.detail


def test_halves_split_what_is_independent():
    rng = np.random.default_rng(0)
    months = np.repeat(np.arange(48.0), 30)
    one = (months == 20)
    a, b = next(iter(parts(months, one, rng, independent=True)))
    assert (a & one).sum() == pytest.approx(15, abs=1) and not (a & b).any()
    assert list(parts(months, one, rng, independent=False)) == []  # one month goes to one half
    days = np.arange(2000.0)
    a, b = next(iter(parts(days, (days >= 500) & (days < 540), rng, independent=False)))
    assert (a & (days >= 500) & (days < 540)).sum() == pytest.approx(20, abs=1)
    unit = np.tile(np.arange(30), 48)
    year = np.repeat(np.arange(48.0), 30)
    a, b = next(iter(parts(year, year == 7, rng, unit=unit)))
    assert set(unit[a]).isdisjoint(unit[b])


def test_groups_in_which_it_happens_are_told_from_the_others():
    rng = np.random.default_rng(1)
    t = np.tile(np.arange(60.0), 6)
    town = np.repeat(["a", "b", "c", "d", "e", "f"], 60).astype(object)
    on = (t >= 30) & (t < 34) & np.isin(town, ["b", "e"])
    y = rng.normal(size=t.size) + 5 * on
    m = movers(t, y, town, 30.0, "spell", 20.0, rng, end=34.0)
    assert m.moved == ["b", "e"] and m.still == ["a", "c", "d", "f"] and m.p_value <= 0.01
    assert movers(t, rng.normal(size=t.size), town, 30.0, "spell", 20.0, rng, end=34.0) is None \
        or movers(t, rng.normal(size=t.size), town, 30.0, "spell", 20.0, rng,
                  end=34.0).p_value > 0.001
    far = apart(t, y, town, 30.0, "spell", end=34.0)
    assert far.moved == ["b", "e"]


def test_the_gap_between_two_groups_during_a_spell():
    rng = np.random.default_rng(2)
    t, g = np.tile(np.arange(60.0), 2), np.repeat([1.0, 0.0], 60)
    y = np.sin(t / 5) + rng.normal(0, 0.3, 120) + 2 * g * ((t >= 30) & (t < 36))
    s = group_series(t, y, g, split=(30.0, 36.0))
    e = gap_effect(s, 30.0, "spell", end=36.0)
    assert e.estimate == pytest.approx(2, abs=0.4) and e.ci[0] < 2 < e.ci[1]
    assert e.pretrend_p > 0.01 and e.course_p > 0.01
    drift = gap_effect(group_series(t, y + 0.1 * t * g, g, split=(30.0, 36.0)), 30.0, "spell",
                       end=36.0)
    assert drift.pretrend_p < 0.001 and drift.estimate == pytest.approx(e.estimate, abs=0.05)
    assert drift.pretrend_slope == pytest.approx(0.1, abs=0.02)
    # a category that was not there at that time, and one that was there at no other time
    for a, b in ((30.2, 30.8), (-1.0, 61.0)):
        e = gap_effect(s, a, "spell", end=b)
        assert np.isnan([e.estimate, e.p_value, e.parallel, e.pretrend_p, e.course_p]).all()


def _odd(y, i, j, p):
    x = np.arange(float(y.size))
    return BreakTest("spell", x[i], (x[i - 1], x[i]), (x[i - 1], x[i]), 9.0, p, p, 1, 0.0, y.size,
                     y.size - j + i, j - i, end=x[j])


@pytest.mark.parametrize("usual, other", [(1.0, 0.0), (5.0, 25.0)])
def test_two_odd_rows_on_one_day_are_no_wonder(usual, other):
    """In a table of models two variants of one model lacked a country. Nothing else scatters there,
    and p was 5e-49."""
    p = []
    for odd in (1, 2, 8):
        y = np.full(337, usual)
        y[200:200 + odd] = other
        p.append(by_counting(_odd(y, 200, 200 + odd, 5e-49), np.arange(337.0), y).p_value)
    assert p[0] == 1 and 0.005 < p[1] < 0.1 and p[2] < 1e-8


@pytest.mark.parametrize("share", [0.1, 0.5])
def test_counting_changes_nothing_where_shares_scatter(share):
    rng = np.random.default_rng(3)
    y = (rng.random(2000) < share).astype(float)
    y[1000:1040] = rng.random(40) < 0.95
    assert by_counting(_odd(y, 1000, 1040, 1e-4), np.arange(2000.0), y).p_value == 1e-4
    y = rng.normal(size=2000)
    assert by_counting(_odd(y, 1000, 1040, 1e-4), np.arange(2000.0), y).p_value == 1e-4


def test_a_group_without_rows_during_the_spell_has_no_gap():
    """Seven of 287 real tables stopped with "index 0 is out of bounds"."""
    rng = np.random.default_rng(2)
    t, g = np.tile(np.arange(60.0), 2), np.repeat([1.0, 0.0], 60)
    y = rng.normal(size=120)
    kept = ~((g == 1) & (t >= 30) & (t < 36))
    s = group_series(t[kept], y[kept], g[kept], split=(30.0, 36.0), panel=True)
    e = gap_effect(s, 30.0, "spell", end=36.0)
    assert np.isnan(e.estimate) and np.isnan(e.p_value) and np.isnan(e.parallel)
    town = np.array(["a", "b", "c", "d"])[rng.integers(0, 4, 400)]
    when = rng.integers(0, 60, 400).astype(float)
    rows = ~((town == "a") & (when >= 30) & (when < 36))
    high = rng.normal(size=400) + 4.0 * ((town == "b") & (when >= 30) & (when < 36))
    far = apart(when[rows], high[rows], town[rows], 30.0, "spell", end=36.0)
    assert far is None or "a" not in far.moved


# ---------------------------------------------------------------------------------------
# told
# ---------------------------------------------------------------------------------------


def _time(values, key="date"):
    return build_table(pd.DataFrame({key: values, "y": np.arange(len(values)) % 7}))[key]


def test_a_stretch_of_time_in_words():
    months = _time(pd.date_range("2004-01-01", periods=40, freq="MS").strftime("%Y-%m-%d"))
    at = [_year(d) for d in ("2005-09-01", "2005-10-01", "2005-12-01")]
    assert during(months, at[0], at[1]) == "in Sep 2005"
    assert during(months, at[0], at[2]) == "from Sep 2005 to Nov 2005"
    days = _time(pd.date_range("2005-01-01", periods=600, freq="D").strftime("%Y-%m-%d"))
    assert during(days, at[0], at[1]) == "in Sep 2005"  # from its first day to its last one
    assert during(days, _year("2005-09-05"), _year("2005-09-06")) == "on 2005-09-05"
    assert during(days, _year("2005-09-05"), _year("2005-10-12")) == \
        "from 2005-09-05 to 2005-10-11"
    few = _time(pd.date_range("2005-01-01", periods=60, freq="10D").strftime("%Y-%m-%d"))
    a, b = _year("2005-03-02"), _year("2005-04-01")
    assert during(few, a, b) == "from 2005-03-02 to 2005-03-22"  # the last row before the end
    assert during(few, a, b, whole=True) == "from 2005-03-02 to 2005-03-31"
    years = _time(np.arange(1960, 2010), "year")
    assert during(years, 1990.0, 1991.0) == "in 1990"
    assert during(years, 1990.0, 1994.0) == "from 1990 to 1993"
    month = _time(np.arange(1, 90), "month")
    assert during(month, 60.0, 61.0) == "in month 60"
    assert during(month, 60.0, 64.0) == "from month 60 to month 63"


def _finding(df, design, target, group=None, rng=0, **more):
    table = build_table(df, rows="visits")
    job = Job(design, "date", (target,), group, **more)
    test = next(t for t in run_job(table, job, np.random.default_rng(1)) if t.kind == "spell")
    return examine(table, replace(test, q_value=test.p_value), np.random.default_rng(rng))


def _check(f, name):
    return next(c for c in f.checks if c.name == name)


def test_a_finding_about_an_average():
    f = _finding(_visits(wait=9), "its", "minutes")
    told = re.fullmatch(r"A temporary rise in minutes (from (\S+) to (\S+))", f.headline)
    for seen, true in zip(told.groups()[1:], ("2020-03-16", "2020-05-31")):  # to a few days
        assert abs((pd.Timestamp(seen) - pd.Timestamp(true)).days) <= 3
    assert re.fullmatch(
        rf"F{told[1][1:]} the average of minutes is [\d.]+ instead of the [\d.]+ that the time "
        r"before and after implies \([\d.]+ higher; 95% interval [\d.]+ to [\d.]+\)\.", f.sentence)
    assert f.assumption == ("This is causal if nothing else was different at that time; there is "
                            "no comparison group.")
    assert f.effect.ci[0] < 9 < f.effect.ci[1] and not f.comparison
    assert f.effect.left == pytest.approx(20, abs=1.5)
    assert {c.name: c.passed for c in f.checks} == {
        "placebo dates": True, "window": True, "back afterwards": True, "not every year": True,
        "held-out halves": True, "no single group": True, "mix of rows": True, "clear size": True,
        "no single day": True, "same number of rows": True}
    assert grade_of(f.checks, comparison=False) == "moderate"  # never strong without a comparison


@pytest.mark.parametrize("share", [0.95, 0.6])
def test_other_rows_for_a_while_are_no_change_of_the_same_ones(share):
    """A tent is open while the clinics hardly are, and there people wait longer. Nobody waits
    longer in the clinics."""
    df, rng = _visits(), np.random.default_rng(3)
    tent = df.date.between("2020-03-16", "2020-05-31") & (rng.random(len(df)) < share)
    df.loc[tent, "clinic"] = "Tent"
    df.loc[tent, "minutes"] += 15
    f = _finding(df, "its", "minutes")
    check = _check(f, "mix of rows")
    assert check.passed is False and check.detail == "mostly gone when clinic is held fixed"
    # rows that are all of their own kind cannot be held fixed
    x = np.arange(200.0)
    assert np.isnan(_held_fixed(x, x % 7, 80, 90, x))
    assert _held_fixed(x, 3.0 * ((x >= 80) & (x < 90)), 80, 90, x % 5) == pytest.approx(3)


def test_a_finding_about_one_group():
    f = _finding(_visits(wait=14, only="Birch"), "did", "minutes", "clinic = Birch")
    assert re.fullmatch(r"A temporary rise in minutes for clinic = Birch from 2020-0[3-6]-\d\d to "
                        r"2020-0[3-6]-\d\d, but not for the others", f.headline)
    assert re.search(r"the average of minutes for clinic = Birch is [\d.]+ instead of the [\d.]+ "
                     r"that its other times and all other visits imply \([\d.]+ higher; 95% "
                     r"interval", f.sentence)
    assert f.assumption.startswith("This is causal if clinic = Birch would otherwise have kept")
    named = {c.name for c in f.checks}
    assert {"parallel before", "others stay calm", "placebo dates", "back afterwards", "window",
            "held-out halves", "no single group", "clear size", "sharp"} <= named
    assert f.effect.ci[0] < 14 < f.effect.ci[1]


def _launches(at_once, others=440, seed=0):
    """Models by day. In two weeks all models of one kind, ``at_once`` of them, are from one firm,
    which makes none of that kind at other times."""
    rng = np.random.default_rng(seed)
    days = np.sort(rng.integers(0, 1400, others))
    kind = rng.choice(["text", "picture"], others, p=[0.6, 0.4])
    firm = np.where((rng.random(others) < 0.06) & (kind == "text"), "G",
                    rng.choice(list("ABCDEF"), others))
    burst = (days >= 700) & (days < 714) & (kind == "picture")
    frame = pd.DataFrame({"day": days, "kind": kind, "firm": firm})[~burst]
    more = pd.DataFrame({"day": 700 + np.linspace(0, 13, at_once).round(), "kind": "picture",
                         "firm": "G"})
    out = pd.concat([frame, more], ignore_index=True)
    return out.assign(date=(pd.Timestamp("2021-01-01") + pd.to_timedelta(out.day, unit="D")).dt
                      .strftime("%Y-%m-%d")).drop(columns="day")


@pytest.mark.parametrize("rows, grade", [(4, "weak"), (7, "moderate"), (16, "strong")])
def test_what_rests_on_a_few_rows_is_not_strong_and_says_so(rows, grade):
    """Four models of one launch were "100% instead of 0%", and strong."""
    f = _finding(_launches(rows), "did", "firm = G", "kind = picture")
    assert f.test.p_value < 0.05 and f.effect.estimate > 0.8
    assert f"There are {rows} visits with kind = picture at that time." in f.sentence
    few = [c for c in f.checks if c.name == "enough rows"]
    assert len(few) == (grade != "strong") and f.grade == grade
    if few:
        assert few[0].passed is (False if rows < 5 else None) and few[0].needed
        assert few[0].detail == f"only {rows} visits with kind = picture at that time"


def test_one_row_makes_no_stretch():
    """"The share of models in format FP32 is 99% instead of 3%" from January to April 2023: of 13
    models at that time the format was known for one."""
    df = _launches(7)
    df.loc[(df.kind == "picture") & df.date.between("2022-12-03", "2022-12-16"), "firm"] = None
    table = build_table(df, rows="visits")
    test = replace(next(t for t in run_job(build_table(_launches(7), rows="visits"), Job(
        "did", "date", ("firm = G",), "kind = picture"), np.random.default_rng(1))
        if t.kind == "spell"), q_value=1e-4)
    f = examine(table, test, np.random.default_rng(0))
    few = _check(f, "enough rows")
    assert few.passed is False and few.decisive and f.grade == "weak"
    assert few.detail == "only 1 visit with kind = picture and a known firm at that time"
    assert "There are 7 visits with kind = picture at that time, and firm is known for 1 of them." \
        in f.sentence


@pytest.mark.parametrize("group", [None, "kind = picture"])
def test_three_rows_of_one_firm_are_no_stretch_either(group):
    """Three models of one launch, 100% instead of 2%, where nobody else has such models: what is
    told of the group alone, and of a whole table, had not been asked how many rows carry it."""
    rng, n = np.random.default_rng(3), 900
    day = np.sort(rng.choice(np.r_[0:700, 704:1400], n))
    firm = np.where(rng.random(n) < 0.04, "G", rng.choice(list("ABCDEF"), n))
    kind = np.full(n, "picture") if group is None else np.where(
        rng.random(n) < 0.5, "picture", "text")
    firm[(kind == "text") & (firm == "G")] = "A"  # nobody to compare with
    df = pd.concat([pd.DataFrame({"day": day, "firm": firm, "kind": kind}), pd.DataFrame(
        {"day": [700, 702, 703], "firm": "G", "kind": "picture"})], ignore_index=True)
    date = pd.Timestamp("2021-01-01") + pd.to_timedelta(df.pop("day"), unit="D")
    df = df.assign(date=date.dt.strftime("%Y-%m-%d"))
    table = build_table(df, rows="visits")
    day = table["date"].values
    a, b = np.sort(day[np.flatnonzero((df.firm == "G") & df.date.between(
        "2022-12-02", "2022-12-06"))])[[0, -1]]
    job = Job("did" if group else "its", "date", ("firm = G",), group)
    test = next(t for t in run_job(table, job, np.random.default_rng(1)) if t.kind == "spell")
    f = examine(table, replace(test, cutoff=float(a), end=float(b + 1 / 365), q_value=1e-4,
                               p_value=1e-5), np.random.default_rng(0))
    few = _check(f, "enough rows")
    assert few.passed is False and few.decisive and f.grade == "weak", f.sentence
    assert few.detail.startswith("only 3 visits")


def test_a_few_months_of_a_series_are_enough():
    """One row for every month: a strike of four months is four rows, and the other months say how
    sure that is."""
    rng = np.random.default_rng(5)
    month = pd.period_range("2012-01", periods=120, freq="M")
    value = 50 + rng.normal(0, 1, 120)
    value[60:64] += 12
    f = _finding(pd.DataFrame({"date": month.astype(str), "value": value.round(2)}), "its", "value")
    assert f.grade == "moderate" and not [c for c in f.checks if c.name == "enough rows"]


def test_rows_of_a_few_launches_are_told_as_rows_and_count_as_launches():
    """Thirty models of five launches, all alike: "there are 5 models" was wrong, and that thirty
    speak for the change would be as wrong."""
    rng, n = np.random.default_rng(1), 170
    day, size = np.sort(rng.integers(0, 1400, n)), rng.integers(1, 8, n)
    kind = rng.choice(["text", "picture"], n, p=[0.6, 0.4])
    firm = np.where((rng.random(n) < 0.06) & (kind == "text"), "G", rng.choice(list("ABCDEF"), n))
    usual = np.flatnonzero(~((day >= 690) & (day < 724) & (kind == "picture")))
    k = np.repeat(usual, size[usual])
    frame = pd.DataFrame({"day": np.r_[day[k], np.repeat(700 + 6 * np.arange(5), 6)],
                          "kind": np.r_[kind[k], ["picture"] * 30],
                          "firm": np.r_[firm[k], ["G"] * 30]})
    date = pd.Timestamp("2021-01-01") + pd.to_timedelta(frame.pop("day"), unit="D")
    f = _finding(frame.assign(date=date.dt.strftime("%Y-%m-%d")), "did", "firm = G",
                 "kind = picture")
    assert f.test.p_value < 0.001
    assert "There are 30 visits with kind = picture at that time." in f.sentence
    assert _check(f, "enough rows").detail == (
        "the 30 visits with kind = picture at that time count as 5")
    assert f.grade != "strong"


def test_a_finding_about_the_number_of_rows():
    df = _visits(during=("2019-09-01", "2019-10-01"), rush=2.5)
    f = _finding(df, "arrivals", ROWS)
    assert f.headline == "A temporary rise in the number of visits in Sep 2019"
    n = int(df.date.str.startswith("2019-09").sum())
    assert f.sentence.startswith(f"In Sep 2019 there are {n} visits instead of the ")
    assert re.search(r"instead of the [\d.]+ that the time before and after implies \([\d.]+ times "
                     r"as many; 95% interval [\d.]+x to [\d.]+x\)\.", f.sentence)
    assert _check(f, "placebo dates").passed and _check(f, "back afterwards").passed
    two = _finding(_visits(during=("2019-09-01", "2019-11-01"), rush=2.5), "arrivals", ROWS)
    assert re.match(r"From Sep 2019 to Oct 2019 there are \d+ visits per month instead",
                    two.sentence)
    drop = _visits(n=6000)
    drop = drop[~drop.date.between("2020-03-01", "2020-05-31") | (np.arange(6000) % 4 == 0)]
    f = _finding(drop.reset_index(drop=True), "arrivals", ROWS)
    assert f.headline == "A temporary drop in the number of visits from Mar 2020 to May 2020"
    assert "% fewer; 95% interval " in f.sentence


def test_the_number_of_rows_of_one_group():
    rng = np.random.default_rng(5)
    df = _visits(during=("2019-09-01", "2019-10-01"), rush=2.5, seed=4)
    rush = df.date.str.startswith("2019-09") & (np.arange(len(df)) >= 3000)
    df.loc[rush, "clinic"] = "Ash"
    f = _finding(df, "arrivals", f"{ROWS}: clinic = Ash")
    assert f.headline == "A temporary rise in the number of visits with clinic = Ash in Sep 2019"
    assert _check(f, "others stay calm").passed
    df.loc[rush, "clinic"] = rng.choice(["Ash", "Birch", "Cedar"], int(rush.sum()))
    f = _finding(df, "arrivals", f"{ROWS}: clinic = Ash")
    assert _check(f, "others stay calm").passed is False


def test_an_answer_of_no_says_how_large_it_could_be():
    a, b = _year("2020-03-16"), _year("2020-06-01")
    f = _finding(_visits(seed=3), "its", "minutes", at=a, end=b, label="strike", named=True)
    assert f.headline == "No clear temporary change in minutes from 2020-03-16 to 2020-05-31"
    assert "no clear temporary change (p = " in f.sentence
    assert "The data allow anything from" in f.sentence


def test_what_comes_back_every_year_is_no_event():
    """Two summers in two years: too few years to take the season out."""
    rng = np.random.default_rng(1)
    day = pd.Timestamp("2018-01-01") + pd.to_timedelta(rng.integers(0, 720, 4000), unit="D")
    df = pd.DataFrame({"date": day.strftime("%Y-%m-%d"),
                       "minutes": rng.gamma(4, 5, 4000) + 9 * day.month.isin([6, 7])})
    a, b = _year("2019-06-01"), _year("2019-08-01")
    f = _finding(df, "its", "minutes", at=a, end=b, label="x")
    assert _check(f, "not every year").passed is False and f.grade == "weak"
    once = df[(day.year != 2018) | ~day.month.isin([6, 7])]
    f = _finding(once.reset_index(drop=True), "its", "minutes", at=a, end=b, label="x")
    assert _check(f, "not every year").passed is None  # nothing is known about the other summer
    df["minutes"] = rng.gamma(4, 5, 4000) + 9 * (day.month.isin([6, 7]) & (day.year == 2019))
    f = _finding(df, "its", "minutes", at=a, end=b, label="x")
    assert _check(f, "not every year").passed


def test_a_change_that_stays_is_not_back_afterwards():
    df = _visits(wait=9, during=("2020-03-16", "2021-12-31"))
    f = _finding(df, "its", "minutes", at=_year("2020-03-16"), end=_year("2020-06-01"), label="x")
    c = _check(f, "back afterwards")
    assert c.passed is False and c.detail == (
        "afterwards the level has not come back at all: it may last")


def test_one_odd_period_that_nobody_can_judge_is_no_answer():
    """Three rows a period are too few to say that one is odd, and in the third nothing may
    begin."""
    rng = np.random.default_rng(0)
    y = rng.normal(0, 0.3, 14)
    y[2] += 9
    noise = Noise("averages", np.full(14, 0.09), np.full(14, 3))
    t = _scanner(14).scan(y, rng, replicas=99, noise=noise)
    assert t.kind == "spell" and t.p_value == 1 and 4 <= t.cutoff < t.end <= 10


def test_one_period_far_beyond_all_others_is_an_event():
    """The month before a deadline, with seven times as many registrations as any other month."""
    rng = np.random.default_rng(0)
    y = 600 + np.linspace(0, 200, 240) + rng.normal(0, 40, 240)
    y[70] += 3500
    t = _scanner(240).scan(y, rng, replicas=99)
    assert t.p_value < 0.01 and (t.cutoff, t.end) == (70, 71)
    y[150] -= 2000  # a second one that strays nearly as far: nobody knows what is usual
    assert _scanner(240).scan(y, rng, replicas=99).p_value > 0.1


def test_one_odd_period_is_located_where_one_is_asked_for():
    y = np.random.default_rng(0).normal(size=40)
    y[20] += 9
    scan = _scanner(40)
    assert scan.locate(y, odd=True) == (20, 21, 1.0)
    first, end, _ = scan.locate(y)
    assert end - first > 1
    y[39] += 30  # nobody knows yet whether the last one is over
    first, end, _ = scan.locate(y, odd=True)
    assert end - first > 1 and end <= 38


@pytest.mark.parametrize("tail", [1.0, 2.0, 5.0])
def test_the_largest_of_many_wild_values_is_no_event(tail):
    """Even without a variance (one degree of freedom) it is 6% of 300 series."""
    rng = np.random.default_rng(int(tail))
    scan = _scanner(60)
    p = [scan.scan(rng.standard_t(tail, 60), rng, replicas=99).p_value for _ in range(120)]
    assert np.mean(np.array(p) <= 0.05) <= 0.11
