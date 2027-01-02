"""The unknown-break scanner: finds planted jumps and kinks, stays quiet on smooth curves.

The p-value must pay for everything that was searched: every cutoff AND every
smoothness of the background curve. Sizes here are deliberately small; the
calibration table in the method card was produced with the same functions.
"""

import warnings

import numpy as np
import pytest

from natex.sweep.breaks import (
    SHARP,
    BreakScanner,
    bin_series,
    refine_jump,
    row_scanner,
    scan_breaks,
    tail_p_value,
)


@pytest.mark.parametrize("n", [100, 250, 360, 361, 600, 1000])
def test_all_positions_of_a_long_series_hold_as_many_periods(n):
    """One of 120 positions held two months of a series of twenty years and the next one three."""
    x = np.arange(n, dtype=float)
    _, b = row_scanner(x, serial=True)
    assert np.ptp(b.count) <= 1 and b.count.min() == 1 + (n > 360) + (n > 720)
    _, b = row_scanner(np.repeat(x, 2), serial=True)  # two rows per period are no series
    assert b.count.size <= 120


def _jump(n=600, size=1.2, c=0.6, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.random(n)
    return x, 2 * x + size * (x >= c) + rng.normal(size=n)


def test_bins_never_split_ties_and_keep_every_row():
    x = np.r_[np.repeat([1.0, 2.0, 3.0], 50), np.linspace(4, 9, 400)]
    b = bin_series(x, max_bins=40)
    assert b.count.sum() == x.size
    for v in (1.0, 2.0, 3.0):
        assert np.unique(b.index[x == v]).size == 1
    assert np.all(np.diff(b.center) > 0) and np.all(np.diff(b.start) > 0)
    np.testing.assert_allclose(b.mean(x), b.center)



def test_the_periods_of_a_panel_are_put_together_by_their_number():
    """Two days make one value, however many shops are there on each of them: where some values
    hold one day and others two, a day on which all sell more shows here and disappears there."""
    x = np.repeat(np.arange(200.0), np.random.default_rng(0).integers(1, 8, 200))
    b = bin_series(x, periods=True)
    assert b.start.size == 100 and np.all(b.end - b.start == 1)
    assert np.unique(np.diff(np.unique(bin_series(x).start))).size > 1
    c = bin_series(x, split=51.0, periods=True)
    assert 51.0 in c.start and c.start.size == 101
    few = bin_series(x[x < 120], periods=True)
    assert np.array_equal(few.start, np.arange(120.0)) and np.array_equal(few.start, few.end)
    three = bin_series(np.arange(301.0), 120, periods=True)
    assert np.unique(three.count).tolist() == [3, 4] and (three.count == 4).sum() == 1


def test_planted_jump_is_found_at_the_right_place():
    x, y = _jump()
    out = scan_breaks(x, y, np.random.default_rng(1))["jump"]
    assert out.p_value < 0.001
    assert abs(out.cutoff - 0.6) < 0.02
    assert out.gap[0] < out.cutoff <= out.gap[1] + 1e-12
    assert out.cutoff_ci[0] <= 0.6 <= out.cutoff_ci[1]
    assert out.n_left + out.n_right == x.size


def test_planted_kink_is_found_and_is_not_called_a_jump():
    rng = np.random.default_rng(2)
    x = rng.random(1500)
    y = 9 * np.clip(x - 0.5, 0, None) + 0.7 * rng.normal(size=x.size)
    out = scan_breaks(x, y, np.random.default_rng(3))
    assert out["kink"].p_value < 0.01
    assert abs(out["kink"].cutoff - 0.5) < 0.06
    assert out["kink"].gain > out["jump"].gain


def test_binary_outcome_jump_is_found():
    rng = np.random.default_rng(4)
    x = rng.normal(size=1500)
    y = (rng.random(x.size) < 0.25 + 0.35 * (x >= 0.4)).astype(float)
    out = scan_breaks(x, y, np.random.default_rng(5))["jump"]
    assert out.p_value < 0.001 and abs(out.cutoff - 0.4) < 0.1


@pytest.mark.parametrize(
    "curve", ["flat", "quadratic", "exponential", "s-curve", "logarithm", "saturation"])
def test_smooth_curves_are_not_breaks(curve):
    f = {
        "logarithm": lambda x: np.log(x + 0.02),
        "saturation": lambda x: 3 * x / (x + 0.1),
        "flat": lambda x: 0 * x,
        "quadratic": lambda x: 6 * (x - 0.3) ** 2,
        "exponential": lambda x: np.exp(3 * x) / 3,
        "s-curve": lambda x: 2 / (1 + np.exp(-(x - 0.5) / 0.1)),
    }[curve]
    rng = np.random.default_rng(6)
    hits = 0
    for _ in range(12):
        x = rng.random(400)
        out = scan_breaks(x, f(x) + rng.normal(size=x.size), rng)
        # an S-curve this steep fools the search in 7% of such tables; the second look does not
        hits += any(t.p_value < 0.01 and (curve != "s-curve" or t.p_sharp <= SHARP)
                    for t in out.values())
    assert hits <= 2  # nominal 2% per dataset; the old mean-shift scan rejected 5 of 5


@pytest.mark.parametrize("n", [400, 1500])
def test_a_steep_s_curve_is_rarely_called_a_jump(n):
    """A share that climbs from 10% to 90% while a fifth of the rows go by is no break.

    The search is fooled by 11% of such tables at p <= .001 (n = 400, 322 tables); after the
    second look, with S-shaped curves among the smooth ones, 3 to 4% are left."""
    rng = np.random.default_rng(3)
    fooled = passed = 0
    for _ in range(80):
        x = rng.random(n)
        y = rng.random(n) < 0.1 + 0.8 / (1 + np.exp(-(x - 0.6) / 0.05))
        t = scan_breaks(x, y, rng, kinds=("jump",), replicas=199)["jump"]
        fooled += t.p_value <= 0.001
        passed += t.p_value <= 0.001 and t.p_sharp <= SHARP
    assert passed <= 4 and passed <= fooled


def test_a_change_spread_over_many_rows_fails_the_stricter_second_look():
    """``p_sharp`` asks: could it be a change that takes 15% of the rows?"""
    rng = np.random.default_rng(0)
    x = rng.random(2500)
    steep = 1.5 / (1 + np.exp(-(x - 0.6) / 0.05)) + rng.normal(size=x.size)
    jump = 1.5 * (x >= 0.6) + rng.normal(size=x.size)
    assert scan_breaks(x, steep, rng, kinds=("jump",))["jump"].p_sharp > SHARP
    assert scan_breaks(x, jump, rng, kinds=("jump",))["jump"].p_sharp < 0.001


def test_the_second_look_is_not_blinded_by_a_clear_break():
    """The misfit of the smooth curve at a clear break must not pass for noise."""
    rng = np.random.default_rng(0)
    x = np.round(np.clip(rng.normal(58, 14, 1500), 0, 100))
    y = rng.random(x.size) < np.where(x >= 60, 0.85, 0.05)
    assert scan_breaks(x, y, rng, kinds=("jump",))["jump"].p_sharp < 1e-6


def test_random_walks_are_not_breaks_when_order_is_time():
    rng = np.random.default_rng(7)
    t = np.arange(80.0)
    p = [scan_breaks(t, np.cumsum(rng.normal(size=80)), rng, serial=True)["jump"].p_value
         for _ in range(12)]
    assert np.mean(np.array(p) < 0.01) <= 0.17


def test_level_shifts_in_autocorrelated_series_are_found_and_dated():
    rng = np.random.default_rng(8)
    t = np.arange(150.0)
    found = 0
    for _ in range(8):  # power, not one lucky draw: a 3.7-SD shift in an AR(1) series
        e = np.zeros(150)
        for i in range(1, 150):
            e[i] = 0.4 * e[i - 1] + rng.normal()
        out = scan_breaks(t, 0.01 * t + 4.0 * (t >= 90) + e, rng, serial=True)["jump"]
        found += out.p_value < 0.05 and abs(out.cutoff - 90) <= 1
    assert found >= 6


def test_the_same_generator_gives_the_same_answer():
    x, y = _jump(n=300)
    a = scan_breaks(x, y, np.random.default_rng(9))["jump"]
    b = scan_breaks(x, y, np.random.default_rng(9))["jump"]
    assert a == b


def test_too_little_data_is_nan_with_a_reason_never_zero():
    out = scan_breaks(np.arange(9.0), np.arange(9.0), np.random.default_rng(0))
    for r in out.values():
        assert np.isnan(r.p_value) and np.isnan(r.cutoff) and r.reason
    x = np.linspace(0, 1, 200)
    const = scan_breaks(x, np.ones(200), np.random.default_rng(0))["jump"]
    assert np.isnan(const.p_value) and "constant" in const.reason


def test_twelve_periods_at_one_place_are_no_series():
    """Dates that differ by less than a number can hold: refused, and without a warning."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        scanner = BreakScanner(np.full(12, 5.0), np.full(12, 5.0), np.full(12, 9.0))
    assert scanner.position.size == 0 and "same place" in scanner.reason


def test_missing_values_are_ignored_not_imputed():
    x, y = _jump(n=500)
    y2 = np.r_[y, np.full(50, np.nan)]
    x2 = np.r_[x, np.linspace(0, 1, 50)]
    a = scan_breaks(x, y, np.random.default_rng(1))["jump"]
    b = scan_breaks(x2, y2, np.random.default_rng(1))["jump"]
    assert a == b


def test_tail_p_values_go_below_the_replica_grid_smoothly():
    rng = np.random.default_rng(0)
    sup = rng.chisquare(3, size=199)
    assert tail_p_value(sup, float(np.median(sup))) == pytest.approx(0.5, abs=0.03)
    far = [tail_p_value(sup, s) for s in (15.0, 30.0, 60.0)]
    assert 1 / 200 > far[0] > far[1] > far[2] > 0


def _levels(x_levels, per_level, f, rng, sd=1.0):
    x = np.repeat(np.arange(float(x_levels)), per_level)
    return x, f(x) + rng.normal(0, sd, x.size)


def test_a_dozen_averages_in_a_neat_row_are_no_proof():
    """School years against anything: the averages may fall on a line with a small step by luck.
    How much the people behind every average differ says that it is luck."""
    rng = np.random.default_rng(0)
    x, y = _levels(14, 40, lambda x: 0 * x, rng)
    y -= np.repeat([y[x == v].mean() for v in range(14)], 40)  # averages without any noise ...
    y += 0.02 * x + 0.15 * (x >= 8)  # ... but a step that 560 people cannot show
    t = scan_breaks(x, y, rng, kinds=("jump",))["jump"]
    assert t.p_value > 0.05


def test_many_people_at_few_values_show_a_jump_clearly():
    rng = np.random.default_rng(1)
    clear = 0
    for _ in range(12):
        x, y = _levels(14, 150, lambda x: 0.03 * x + 0.5 * (x >= 8), rng)
        t = scan_breaks(x, y, rng, kinds=("jump",), replicas=199)["jump"]
        clear += t.p_value < 1e-4 and t.cutoff == 8
    assert clear >= 9


@pytest.mark.parametrize("kind", ["rows", "shares", "rare", "classes"])
def test_few_values_give_no_false_alarms(kind):
    """``classes``: everybody at one value shares a shock, so the rows are not independent."""
    rng = np.random.default_rng(2)
    false, runs = 0, 120
    size = np.array([4, 8, 15, 40, 70, 110, 90, 60, 30, 15, 8, 5, 4])
    x = np.repeat(np.arange(size.size, dtype=float), size)
    for _ in range(runs):
        if kind == "rows":
            y = rng.standard_t(4, x.size)
        elif kind == "classes":
            y = np.repeat(rng.normal(0, 0.7, size.size), size) + rng.normal(size=x.size)
        else:
            y = (rng.random(x.size) < (0.4 if kind == "shares" else 0.05)).astype(float)
        t = scan_breaks(x, y, rng, kinds=("jump",), replicas=99)["jump"]
        false += t.p_value <= 0.05
    assert false <= 0.12 * runs


def test_scanner_is_reusable_for_many_outcomes_on_one_running_variable():
    x, y = _jump(n=500)
    b = bin_series(x)
    scanner = BreakScanner(b.center, b.start, b.count, index=b.index)
    one = scanner.scan(b.mean(y), np.random.default_rng(1), rows=y)["jump"]
    two = scan_breaks(x, y, np.random.default_rng(1))["jump"]
    assert one.cutoff == two.cutoff and one.p_value == two.p_value


def test_lasting_differences_between_units_are_not_breaks():
    """30 units x 25 years: x and y are both mostly unit-specific levels."""
    alone, clustered = 0, 0
    for seed in range(12):
        rng = np.random.default_rng(seed)
        unit = np.repeat(np.arange(30), 25)
        x = rng.normal(size=30)[unit] + 0.1 * rng.normal(size=unit.size)
        y = rng.normal(size=30)[unit] + 0.1 * rng.normal(size=unit.size)
        alone += scan_breaks(x, y, rng, kinds=("jump",))["jump"].p_value < 0.01
        clustered += scan_breaks(x, y, rng, kinds=("jump",), unit=unit)["jump"].p_value < 0.01
    assert clustered <= 1 < alone


def test_a_frozen_cutoff_is_tested_without_a_search_penalty():
    searched, frozen, false = 0, 0, 0
    for seed in range(16):
        rng = np.random.default_rng(seed)
        x = rng.random(600)
        y = 2 * x + 0.5 * (x >= 0.4) + rng.normal(size=600)
        searched += scan_breaks(x, y, rng, kinds=("jump",))["jump"].p_value < 0.01
        t = scan_breaks(x, y, rng, kinds=("jump",), at=0.4)["jump"]
        assert t.gap[0] < 0.4 <= t.gap[1] == t.cutoff  # no bin straddles the cutoff
        frozen += t.p_value < 0.01
        calm = np.exp(3 * x) / 3 + rng.normal(size=600)
        false += scan_breaks(x, calm, rng, kinds=("jump",), at=0.4)["jump"].p_value < 0.05
    assert frozen > searched and frozen >= 6 and false <= 3


def test_a_frozen_cutoff_outside_the_data_is_refused():
    x = np.linspace(0, 1, 200)
    t = scan_breaks(x, x, np.random.default_rng(0), at=5.0)["jump"]
    assert np.isnan(t.p_value) and t.reason


def test_the_exact_threshold_is_recovered_between_two_rows():
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 100, 5000)
    rule = (x >= 60).astype(float)
    c, gap, ci = refine_jump(x, rule, 60.4, 57.0, 63.0)
    assert gap[0] < 60 <= gap[1] == c == ci[1] and ci[0] == gap[0]  # no noise: exact
    hits = 0
    for seed in range(20):
        y = 0.2 * x + 2.0 * rule + np.random.default_rng(seed).normal(size=x.size)
        c, _, ci = refine_jump(x, y, 60.4, 57.0, 63.0)
        assert abs(c - 60) < 0.6
        hits += ci[0] <= 60 <= ci[1]
    assert hits >= 17  # nominal 95%


def test_a_wave_describes_a_wave_and_no_jump():
    """The search allows a gap between groups to turn twice. A wave turns more often."""
    u = np.arange(60) / 59
    scanner = BreakScanner(u, u, np.full(60, 20.0), serial=True, max_df=2, kinds=("jump",))
    better = 0
    for seed in range(12):
        noise = np.random.default_rng(seed).normal(0, 0.3, 60)
        assert scanner.against_waves(np.sin(9 * u) + noise, "jump")[1] < 0
        gain, over = scanner.against_waves(1.0 * (u >= 0.6) + noise, "jump")
        better += over > min(gain / 2, 10)
        assert gain > 10 and over > 5
    assert better >= 10
    assert np.isnan(scanner.against_waves(np.ones(60), "jump")).all()


def test_a_date_that_is_known_is_answered_though_an_end_may_be_odd():
    """Of 80 series that jump in the middle, three got no answer "because it changes in the last
    three periods": among six such dates one often fits by chance."""
    refused = 0
    for seed in range(80):
        rng = np.random.default_rng([seed, 20])
        y, t = rng.normal(size=50)[30:], np.arange(20.0)
        found = scan_breaks(t, y + 2.0 * (t >= 10), rng, kinds=("jump",), at=10.0, replicas=99,
                            serial=True)["jump"]
        refused += bool(found.reason)
    assert refused <= 1
