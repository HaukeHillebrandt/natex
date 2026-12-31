"""More than one break in a column: a crisis has a beginning and an end, two laws two dates.

One break hides the other from a search that can only imagine one: no curve with a single break
describes the data much better than a smooth one. So the search allows for two, asks whether one
is not enough, and looks again on both sides of what it found.
"""

import numpy as np
import pytest

from natex.sweep.breaks import scan_breaks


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
    assert first.cutoff < second.cutoff and out.p_value <= first.p_value == second.p_value < 0.01
    for t in out.pair:
        assert t.kind == "jump" and t.pair is None and t.reason is None
        assert t.cutoff_ci[0] <= t.gap[0] < t.cutoff <= t.cutoff_ci[1]
        assert t.n_left + t.n_right == 120 and t.n_left == t.cutoff


def test_nobody_looks_for_a_second_break_without_being_asked():
    rng = np.random.default_rng(3)
    y = steps(rng, (40, 4.0), (80, -4.0))
    assert scan_breaks(np.arange(120.0), y, rng, serial=True)["jump"].pair is None
    fixed = scan_breaks(np.arange(120.0), y, rng, serial=True, most=2, at=40.0)["jump"]
    assert fixed.pair is None and fixed.cutoff == 40
