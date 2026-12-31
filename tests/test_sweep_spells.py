"""Changes that last only for a while: both ends, what looks like one, and how large they are."""

import numpy as np
import pytest

from natex.sweep.breaks import BreakScanner
from natex.sweep.spells import (
    LONGEST,
    Course,
    Noise,
    SpellScanner,
    counted,
    lengths,
    of_rows,
    size,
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


def test_the_lengths_that_are_tried():
    assert lengths(5) == [1, 2, 3, 4, 5]
    assert lengths(30)[-1] <= 30 and len(lengths(30)) < 13
    pairs = _scanner(80).pairs
    assert (pairs[:, 1] - pairs[:, 0]).max() <= LONGEST * 80
    assert pairs[:, 0].min() >= 4 and pairs[:, 1].max() <= 76  # something is left on both sides


def test_a_spell_is_found_with_both_of_its_ends():
    rng = np.random.default_rng(1)
    y = 0.05 * np.arange(80) + rng.normal(size=80) + 5 * _during(80, 30, 7)
    t = _scanner(80).scan(y, rng)
    assert (t.kind, t.cutoff, t.end) == ("spell", 30, 37)
    assert t.p_value <= 0.001
    assert t.gap == (29, 30) and t.cutoff_ci[0] <= 30 <= t.cutoff_ci[1]
    assert (t.n, t.n_left, t.n_right) == (800, 730, 70)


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


def test_one_odd_period_is_an_event_only_where_its_noise_is_known():
    rng, scan = np.random.default_rng(3), _scanner(72)
    odd = _during(72, 40, 1)
    values = rng.normal(size=72) + 12 * odd
    t = scan.scan(values, rng)
    assert t.p_value == 1.0 and (t.cutoff, t.end) == (40, 41)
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


def test_ends_that_were_fixed_before():
    rng = np.random.default_rng(5)
    y = rng.normal(size=60) + 2.2 * _during(60, 25, 5)
    free, fixed = _scanner(60).scan(y, rng), _scanner(60, ends=(25, 30)).scan(y, rng)
    assert (fixed.cutoff, fixed.end) == (25, 30)
    assert fixed.p_value < free.p_value and fixed.p_value <= 0.05
    one = _scanner(60, ends=(40, 41)).scan(y + 9 * _during(60, 40, 1), rng)
    assert one.p_value <= 0.01  # nobody chose it because it stands out
    assert "before it and after it" in _scanner(60, ends=(1, 5)).reason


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
    noise = of_rows(index, y, np.full(30, 20.0))
    assert noise.kind == "averages" and noise.alone.all()
    assert noise.variance.mean() == pytest.approx(9 / 20, rel=0.15)
    assert of_rows(index, (y > 0).astype(float), np.full(30, 20.0)).kind == "shares"
    assert of_rows(np.arange(60) // 2, rng.normal(size=60), np.full(30, 2.0)) is None
    assert of_rows(index, np.repeat(rng.normal(size=30), 20), np.full(30, 20.0)) is None
    some = Noise("averages", np.ones(3), np.array([1.0, 5.0, 40.0]))
    assert some.alone.tolist() == [False, True, True]


# ---------------------------------------------------------------------------------------
# how large it is
# ---------------------------------------------------------------------------------------


def _course(y, inside, variance=None):
    return Course(np.arange(y.size, dtype=float), y, np.ones(y.size), inside, variance)


def test_the_size_against_what_before_and_after_imply():
    rng, inside = np.random.default_rng(9), _during(60, 30, 6)
    s = size(_course(10 + 0.5 * np.arange(60) + rng.normal(0, 0.5, 60) + 8 * inside, inside))
    assert s.estimate == pytest.approx(8, abs=0.8)
    assert s.ci[0] < 8 < s.ci[1] and s.p_value < 1e-6
    assert s.level == pytest.approx(10 + 0.5 * 32.5 + 8, abs=0.8)
    assert s.line[0] == pytest.approx(25, abs=0.8) and s.line[1] == pytest.approx(0.5, abs=0.05)
    assert abs(s.remains) < 0.15  # it is back afterwards
    assert s.n == (54, 6)


def test_what_stays_afterwards():
    rng, inside = np.random.default_rng(10), _during(60, 30, 6)
    y = rng.normal(0, 0.3, 60) + 4 * inside + 3 * (np.arange(60) >= 36)
    assert size(_course(y, inside)).remains == pytest.approx(0.75, abs=0.2)


@pytest.mark.parametrize("length", [1, 4])
@pytest.mark.parametrize("rho", [0.0, 0.5])
def test_the_interval_holds_the_truth(length, rho):
    held = 0
    for seed in range(120):
        rng = np.random.default_rng([seed, 13])
        inside = _during(60, int(rng.integers(12, 44)), length)
        s = size(_course(_ar(rng, 60, rho) + 4 * inside, inside), rho=rho)
        held += s.ci[0] <= 4 <= s.ci[1]
    assert held >= 104  # 87%: with 93% that happens in one of 100 runs


def test_a_size_that_cannot_be_told():
    y = np.random.default_rng(11).normal(size=30)
    assert np.isnan(size(_course(y, np.zeros(30, bool))).estimate)
    assert np.isnan(size(_course(y, _during(30, 1, 4))).estimate)  # one period before it
