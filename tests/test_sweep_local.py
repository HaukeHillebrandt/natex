"""Effect size at a frozen cutoff, and the checks a discovered break must survive."""

import numpy as np
import pytest
from scipy import stats

from natex.sweep import local
from natex.sweep.local import (
    held_out_check,
    leave_one_group_out,
    local_fit,
    measure,
    placebo_cutoffs,
    pick_bandwidth,
    width_check,
    with_control,
)


def _rd(n=1200, tau=1.0, c=0.5, seed=0, curve=0.0):
    rng = np.random.default_rng(seed)
    x = rng.random(n)
    return x, 1.5 * x + curve * (x - c) ** 2 + tau * (x >= c) + rng.normal(size=n)


def test_jump_estimate_covers_the_truth_and_reports_both_sides():
    hits = 0
    for seed in range(20):
        x, y = _rd(seed=seed)
        f = local_fit(x, y, 0.5, "jump")
        hits += f.ci[0] <= 1.0 <= f.ci[1]
        assert f.estimate == pytest.approx(f.right - f.left)
    assert hits >= 17  # nominal 95%


def test_robust_interval_survives_curvature():
    hits = 0
    for seed in range(20):
        x, y = _rd(seed=seed, curve=12.0)
        f = local_fit(x, y, 0.5, "jump")
        hits += f.robust_ci[0] <= 1.0 <= f.robust_ci[1]
    assert hits >= 17


def test_kink_estimate_is_the_slope_change():
    rng = np.random.default_rng(1)
    x = rng.random(3000)
    y = 2 * x + 5 * np.clip(x - 0.5, 0, None) + 0.3 * rng.normal(size=x.size)
    f = local_fit(x, y, 0.5, "kink")
    assert f.ci[0] <= 5.0 <= f.ci[1] and f.ci[1] - f.ci[0] < 1.5
    assert f.estimate == pytest.approx(f.right - f.left)


BENT = {
    "straight": lambda u: u, "square": lambda u: 3 * u**2, "wave": lambda u: np.sin(2 * np.pi * u)}


@pytest.mark.parametrize("name", [*BENT, "months", "people"])
def test_the_size_of_a_bend_allows_for_a_curved_background(name):
    """The interval of two straight lines misses the truth in none of these draws on a straight
    background and in 13 to 19 of 25 on the curved ones."""
    hit, error, lines = [], [], []
    for seed in range(25):
        rng = np.random.default_rng(seed)
        size, unit, serial = 5.0 * (seed % 5 > 0), None, name == "months"
        u = np.arange(120) / 120 if serial else rng.uniform(0, 1, 2000)
        noise = rng.normal(0, 0.1 if serial else 0.3, u.size)
        if name == "people":  # ten answers each
            unit = np.repeat(np.arange(200), 10)
            u, noise = u[unit], noise + 0.3 * rng.normal(size=200)[unit]
        y = BENT.get(name, BENT["square"])(u) + size * np.maximum(u - 0.4, 0) + noise
        f = measure(u, y, 0.4, "kink", rng, serial=serial, unit=unit)
        hit.append(f.ci[0] <= size <= f.ci[1])
        error.append(abs(f.estimate - size))
        lines.append(abs(local_fit(u, y, 0.4, "kink").estimate - size))
        assert f.ci[0] <= f.estimate <= f.ci[1]
        assert f.right - f.left == pytest.approx(f.estimate)
        assert f.lines[1][1] - f.lines[0][1] == pytest.approx(f.estimate)
    assert np.mean(hit) >= 0.92
    assert np.mean(error) < np.mean(lines)


def test_a_bend_that_cannot_be_measured_has_no_size():
    u = np.repeat(np.arange(6.0), 20)  # six different values
    f = measure(u, u**2, 3.0, "kink", np.random.default_rng(0))
    assert np.isnan([f.estimate, f.se, *f.ci]).all() and f.reason


def test_a_side_without_a_trend_has_a_slope_of_zero():
    """Rounding errors were reported as "from +8.1e-15 per 10 units"."""
    flat = []
    for s in range(12):
        rng = np.random.default_rng(s)
        x = rng.uniform(0, 100, 1000)
        f = measure(x, np.maximum(x - 60, 0) + rng.normal(size=1000), 60.0, "kink", rng)
        flat += [f.left] * (abs(f.left) < 1e-9)
    assert flat and set(flat) == {0.0}


def test_bandwidth_is_wide_for_straight_lines_and_narrow_for_curves():
    x, y = _rd(n=3000)
    xc, yc = _rd(n=3000, curve=40.0)
    assert pick_bandwidth(x, y, 0.5, "jump") > pick_bandwidth(xc, yc, 0.5, "jump")


def test_a_side_without_any_scatter_needs_no_narrow_window():
    """Nobody gets an aid below 60 points, and above it half of them do. The window was always the
    narrowest one there is: 20 rows on either side, and an interval from -212 to 1814 around 801."""
    wide = covered = 0
    for seed in range(40):
        rng = np.random.default_rng(seed)
        x = rng.uniform(0, 100, 2000)
        y = np.where((x >= 60) & (rng.random(2000) < 0.5), rng.integers(5, 30, 2000) * 100.0, 0)
        for sign in (1, -1):  # with the constant side below the cutoff, or above it
            f = local_fit(sign * x, y, sign * 60.0, "jump")
            wide += f.bandwidth > 20
            covered += f.ci[0] < sign * 862.5 < f.ci[1]
    assert wide >= 60 and covered >= 72


@pytest.mark.parametrize("kind", ["jump", "kink"])
def test_a_side_without_any_scatter_may_still_be_curved(kind):
    """A tax that follows an exact curve below the cutoff is no straight line there."""
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 100, 3000)
    above = np.maximum(x - 60, 0) + (x >= 60) * (20.0 * (kind == "jump") + rng.normal(0, 2, 3000))
    straight = pick_bandwidth(x, 0.5 * x + above, 60.0, kind)
    curved = pick_bandwidth(x, 0.01 * np.minimum(x, 60) ** 2 + above, 60.0, kind)
    assert curved < 10 < 20 < straight


def test_tied_running_values_are_clusters():
    rng = np.random.default_rng(2)
    level = np.repeat(np.arange(30.0), 40)
    shock = rng.normal(size=30)[level.astype(int)]
    y = shock + 0.2 * rng.normal(size=level.size)
    f = local_fit(level, y, 15.0, "jump")
    naive = 2 * 0.2 / np.sqrt(level.size / 4)
    assert f.se > 5 * naive  # 30 independent values, not 1200 rows


@pytest.mark.parametrize("draw, jump", [
    (lambda x, rng: 0.02 * x + 0.4 * (x >= 6) + rng.normal(0, 1, x.size), 0.4),
    (lambda x, rng: (rng.random(x.size) < 0.02 + 0.10 * (x >= 6)) * 1.0, 0.10)],
    ids=["a number", "a rare answer"])
def test_intervals_hold_when_the_running_variable_has_a_dozen_values(draw, jump):
    """School years, ages, a score of 12 points: errors clustered on the score miss the truth
    in half of all cases, because a dozen averages can lie on two lines by luck."""
    rng = np.random.default_rng(5)
    x = np.repeat(np.arange(12.0), 15)
    fits = [local_fit(x, draw(x, rng), 6.0, "jump") for _ in range(300)]
    covered = np.mean([f.ci[0] <= jump <= f.ci[1] for f in fits])
    assert covered >= 0.90


def test_averages_that_a_curve_meets_exactly_are_not_certain():
    """Ages 59 to 68 and a rule from 65 on. Three of its four ages carry weight, and a curve
    meets three averages exactly, so that side had no error: 13 of 200 effects lay outside their
    own interval, such as 0.00 with 0.6 to 0.94."""
    clear = 0
    for seed in range(100):
        rng = np.random.default_rng(seed)
        f = local_fit(rng.integers(59, 69, 600).astype(float), rng.normal(size=600), 65.0, "jump")
        assert f.robust_ci[0] <= f.estimate <= f.robust_ci[1]
        clear += f.robust_p <= 0.05
    assert clear <= 5


def test_noise_along_whole_numbers_does_not_jump():
    """Each value of a rounded score fills many rows. Counting every value as one observation
    leaves so few of them that their error comes out too small: noise jumped in one of five."""
    jumped = []
    for seed in range(120):
        rng = np.random.default_rng(seed)
        age = rng.integers(18, 39, 1000).astype(float)
        jumped.append(local_fit(age, rng.normal(size=1000), 30.0, "jump").robust_p <= 0.05)
    assert np.mean(jumped) < 0.1


@pytest.mark.parametrize(("units", "rows"), [(100, 1), (40, 10)])
def test_noise_seldom_jumps_when_few_observations_carry_the_fit(units, rows):
    """100 rows, or 40 schools with ten pupils each: ordinary robust errors are too small
    near the edge of a window, so that noise jumped in 11% and 18% of such tables."""
    jumped = []
    for seed in range(200):
        rng = np.random.default_rng(seed)
        school = np.repeat(np.arange(units), rows)
        x = rng.uniform(0, 100, units)[school]
        y = rng.normal(0, 0.6, units)[school] + rng.normal(0, 0.8, school.size)
        jumped.append(local_fit(x, y, 50.0, "jump", unit=school).robust_p <= 0.05)
    assert np.mean(jumped) < 0.09


def test_the_smaller_side_tells_how_well_the_error_is_known():
    """12 rows below a cutoff and 888 above: the error of the jump is that of the 12."""
    rng = np.random.default_rng(0)
    x = np.sort(rng.normal(size=900))
    y, c = rng.normal(size=900), float(x[11:13].mean())
    fit = local_fit(x, y, c, "jump")
    assert (fit.ci[1] - fit.estimate) / fit.se == pytest.approx(stats.t.ppf(0.975, 12 - 2))
    firm = np.r_[np.repeat(np.arange(8), 5), np.repeat(np.arange(8, 100), 5)]
    x = np.r_[rng.uniform(-1, 0, 8), rng.uniform(0, 1, 92)][firm]
    fit = local_fit(x, rng.normal(size=500), 0.0, "jump", unit=firm, bandwidth=2.0)
    assert (fit.ci[1] - fit.estimate) / fit.se == pytest.approx(stats.t.ppf(0.975, 8 - 2))


def test_answers_of_a_dozen_people_seldom_look_clear():
    """All of the few next to the cutoff say yes: that happens. A p-value below 0.005 came up in
    3% of tables without a jump, and with 15 outcomes a table easily had one."""
    clear = 0
    for seed in range(200):
        rng = np.random.default_rng([seed, 0])
        x = np.sort(rng.normal(size=900))
        y = (rng.random(900) < 0.5).astype(float)
        clear += local_fit(x, y, float(x[11:13].mean()), "jump").robust_p <= 0.005
    assert clear <= 1


def test_yes_and_no_can_change_places():
    """The error of a share was that of a share only when the first row said no."""
    for seed in range(20):
        rng = np.random.default_rng(seed)
        x = rng.uniform(-1, 1, 60)
        y = (rng.random(60) < np.where(x > 0, 0.95, 0.5)).astype(float)
        yes, no = local_fit(x, y, 0.0, "jump"), local_fit(x, 1 - y, 0.0, "jump")
        assert no.estimate == pytest.approx(-yes.estimate) and no.se == pytest.approx(yes.se)
        assert no.robust_p == pytest.approx(yes.robust_p)


@pytest.mark.parametrize("level", [0.0, 1.0, 1 / 3, 5.3, 1e6])
def test_an_outcome_that_is_constant_around_the_cutoff_has_no_effect(level):
    """Rounding errors of the size 1e-16 were an "effect" with p = 0.0001 in every second table."""
    for seed in range(10):
        rng = np.random.default_rng(seed)
        x = rng.uniform(-1, 1, 400)
        y = level + np.where(np.abs(x) < 0.6, 0, rng.normal(size=400))
        fit = local_fit(x, y, 0.0, "jump", bandwidth=0.5)
        assert fit.estimate == 0 and np.isnan(fit.p_value) and "does not vary" in fit.reason


def test_nobody_has_any_of_it_on_one_side():
    """An aid that nobody gets below the limit "went from 4.5e-13 just below to 801"."""
    for seed in range(10):
        rng = np.random.default_rng(seed)
        x = rng.uniform(0, 100, 2000).round(2)
        y = np.where((x >= 60) & (rng.random(2000) < 0.5), rng.integers(5, 30, 2000) * 100.0, 0)
        fit = local_fit(x, y, 60.0, "jump")
        assert fit.left == fit.lines[0][0] == 0.0 and fit.right == pytest.approx(fit.estimate)
        fit = local_fit(-x, y, -59.995, "jump")
        assert fit.right == fit.lines[1][0] == 0.0 and fit.left == pytest.approx(-fit.estimate)
        fit = local_fit(x, -5 + y, 60.0, "jump")
        assert fit.left == pytest.approx(-5) and fit.right == pytest.approx(-5 + fit.estimate)


def test_a_side_that_rests_on_too_few_units_has_no_error():
    """Three schools above the cutoff: a bent line runs through all three of them, so nothing
    is left to tell how far off it is. That used to count as no error at all."""
    for seed in range(20):
        rng = np.random.default_rng(seed)
        school = np.repeat(np.arange(33), 20)
        x = np.r_[rng.uniform(0, 50, 30), rng.uniform(50, 80, 3)][school]
        y = rng.normal(size=33)[school] + rng.normal(size=school.size)
        f = local_fit(x, y, 50.0, "jump", unit=school)
        assert np.isnan(f.robust_p) and np.all(np.isnan(f.robust_ci))


def test_placebo_cutoffs_rank_a_real_jump_first():
    x, y = _rd(tau=1.5)
    f = local_fit(x, y, 0.5, "jump")
    p = placebo_cutoffs(x, y, 0.5, "jump", f.bandwidth)
    assert p.effects.size >= 10 and p.p_value <= 1 / (p.effects.size + 1) + 1e-12
    assert np.abs(p.effects).max() < 1.5
    assert not np.any(np.isclose(p.cutoffs, 0.5, atol=1e-3))


def test_held_out_halves_confirm_a_real_break_and_not_noise():
    rng = np.random.default_rng(3)
    x, y = _rd(tau=1.0)
    real = held_out_check(x, y, "jump", rng)
    assert real.confirmed >= 0.8 and real.n_halves == 10
    assert real.effect == pytest.approx(1.0, abs=0.4)
    noise = held_out_check(x, rng.normal(size=x.size), "jump", rng)
    assert noise.confirmed <= 0.4


def test_what_the_halves_say_does_not_hang_on_the_draw():
    """Ten halves are ten coins. Three in ten of all halves confirm the first break, and with every
    sixth seed five of ten did: the same table gave a moderate find today and a weak one tomorrow.
    While the answer is close, more halves are asked."""
    x = np.arange(200.0)
    for made, share in ((6, 0.31), (5, 0.67)):  # as 200 halves say
        y = np.random.default_rng(made).normal(size=200) + 0.7 * (x >= 100)
        seen = [held_out_check(x, y, "jump", np.random.default_rng(s)) for s in range(30)]
        assert {h.confirmed >= 0.5 for h in seen} == {share > 0.5}
        assert max(h.n_halves for h in seen) <= 100


def test_more_halves_are_asked_only_while_they_disagree(monkeypatch):
    x = np.arange(100.0)

    def asked(*p: float, **other) -> int:
        """How many halves are asked when they answer with these p-values in turn?"""
        some = local.Halves(x, None, np.random.default_rng(0), **other)
        for k, (find, test) in enumerate(some):
            assert find.sum() == test.sum() == 50 and not (find & test).any()
            some.seen.append((50.0, 1.0, 1.0, p[k % len(p)]))
        return len(some.seen)

    assert asked(0.01) == asked(0.9) == asked(np.nan) == 10
    assert asked(0.01, 0.9) == 100 and asked(0.01, 0.9, most=12) == 24
    assert 10 < asked(0.01, 0.01, 0.9) < 40
    monkeypatch.setattr(local, "ROWS", 700)  # with many rows it takes too long
    assert asked(0.01, 0.9) == 14


def test_halves_that_cannot_find_a_break_there_say_nothing_about_it():
    """Of 60 readings, 18 follow the break, 9 in each half. The scan looks at places with ten on
    either side, so it found another one, and a jump of 12 standard deviations was "confirmed in
    0 of 5 halves"."""
    x = np.arange(60.0)
    y = -0.5 * x + 12.0 * (x >= 42) + np.random.default_rng(12).normal(size=60)
    late = held_out_check(x, y, "jump", np.random.default_rng(0), serial=True, at=42.0)
    assert late.n_halves == 0 and np.isnan(late.confirmed)
    y = -0.5 * x + 12.0 * (x >= 30) + np.random.default_rng(12).normal(size=60)
    middle = held_out_check(x, y, "jump", np.random.default_rng(0), serial=True, at=30.0)
    assert middle.n_halves == 10 and middle.confirmed == 1.0


def test_halves_that_cannot_measure_a_break_there_say_nothing_about_it_either():
    """A rise in the last twelve of 255 months leaves six to each half. Most halves find it, and the
    other half is too short to measure it. Only those counted that had found something else, years
    earlier: "confirmed in the other half only 2 of 6 times" with one seed, and no answer with
    another one."""
    x = np.arange(255.0)
    noise = np.random.default_rng(1).normal(size=255)
    for after, known in ((12, False), (40, True)):
        y = noise + 1.5 * (x >= 255 - after)
        seen = [held_out_check(x, y, "jump", np.random.default_rng(s), serial=True,
                               at=255.0 - after) for s in range(6)]
        assert {h.n_halves >= 10 and h.confirmed >= 0.5 for h in seen} == {known}
        assert {h.n_halves > 0 for h in seen} == {known}


@pytest.mark.parametrize("made, after", [(15, 18), (18, 18), (0, 19)])
def test_halves_that_see_a_break_later_than_it_was_must_be_able_to_measure_it_there(made, after):
    """A half without the first month of a rise sees it begin one month later, and the month in
    between counts on neither side. Here that leaves one month too few. Nearly all halves found the
    right place and could not say more, and those that answered had found something years earlier:
    "confirmed in the other half only 0 of 2 times" with one seed, and no answer with the next."""
    x = np.arange(120.0)
    y = np.random.default_rng([made, 120, after]).normal(size=120) + 2.0 * (x >= 120 - after)
    seen = [held_out_check(x, y, "jump", np.random.default_rng(seed), serial=True, at=101.0)
            for seed in range(8)]
    assert [h.n_halves for h in seen] == [0] * 8 and np.isnan([h.confirmed for h in seen]).all()
    assert [h.drawn for h in seen] == [10] * 8


def test_held_out_halves_never_share_a_unit_or_a_running_value():
    rng = np.random.default_rng(6)
    week = np.repeat(np.arange(60.0), 30)  # noise is shared by all rows of a week
    y = rng.normal(size=60)[week.astype(int)] + 0.05 * rng.normal(size=week.size)
    assert held_out_check(week, y, "jump", rng).confirmed <= 0.4
    few = np.repeat(np.arange(12.0), 100)
    assert np.isnan(held_out_check(few, rng.normal(size=1200), "jump", rng).confirmed)


def test_width_check_flags_an_effect_that_needs_one_bandwidth():
    x, y = _rd(tau=1.0)
    w = width_check(x, y, 0.5, "jump", 0.3)
    assert w.stable and set(w.estimates) == {0.5, 0.75, 1.0, 1.5, 2.0}
    bend = 3 / (1 + np.exp(-(x - 0.5) / 0.08)) + 0.2 * np.random.default_rng(0).normal(size=x.size)
    assert not width_check(x, bend, 0.5, "jump", 0.3).stable


def test_one_group_carrying_the_whole_jump_is_exposed():
    rng = np.random.default_rng(4)
    x = rng.random(1000)
    who = rng.choice(["a", "b", "c"], 1000)
    y = 3.0 * ((x >= 0.5) & (who == "a")) + rng.normal(size=1000)
    one = leave_one_group_out(x, y, 0.5, "jump", 0.5, {"who": who})
    assert not one.stable and one.worst == ("who", "a")
    every = leave_one_group_out(
        x, 1.0 * (x >= 0.5) + rng.normal(size=1000), 0.5, "jump", 0.5, {"who": who}
    )
    assert every.stable


def test_a_jump_caused_by_another_variable_disappears_under_control():
    rng = np.random.default_rng(5)
    size = rng.random(1500)
    date = 0.5 * size + 0.4 * (size >= 0.5) + 0.1 * rng.normal(size=1500)  # big ones are newer
    y = 3.0 * date + 0.3 * rng.normal(size=1500)  # only the date matters
    raw = local_fit(size, y, 0.5, "jump")
    kept = with_control(size, y, 0.5, "jump", raw.bandwidth, date)
    assert raw.robust_p < 0.01 and raw.estimate == pytest.approx(1.2, abs=0.2)
    assert abs(kept) < 0.25 * abs(raw.estimate)


def test_impossible_fits_are_nan_with_a_reason():
    f = local_fit(np.arange(10.0), np.arange(10.0), 50.0, "jump")
    assert np.isnan(f.estimate) and np.isnan(f.p_value) and f.reason


def test_placebo_kinks_use_the_same_window_and_stay_away_from_the_edges():
    rng = np.random.default_rng(11)
    x = rng.uniform(0, 1, 2500)
    y = 100 * np.clip(x - 0.6, 0, None) + rng.normal(0, 4, x.size)
    f = local_fit(x, y, 0.6, "kink")
    p = placebo_cutoffs(x, y, 0.6, "kink", f.bandwidth)
    assert p.effects.size >= 15 and p.p_value < 0.07
    assert np.abs(p.effects).max() < 0.7 * f.estimate  # an edge window gave 6 times the effect
    assert p.own == pytest.approx(100, rel=0.25)
    assert np.all((p.cutoffs > 0.05) & (p.cutoffs < 0.95))


def test_whole_numbers_leave_enough_different_values_in_the_window():
    """Many rows share each school grade. The window counted rows, shrank to one grade per side,
    and the size of a jump could not be measured in half of the tables."""
    found = []
    for seed in range(20):
        rng = np.random.default_rng(seed)
        grade = rng.integers(0, 15, 2000).astype(float)
        score = 0.05 * grade + (grade >= 9) + rng.normal(size=2000)
        fit = local_fit(grade, score, 9.0, "jump")
        assert np.isfinite([fit.estimate, fit.se]).all(), fit.reason
        found.append(fit.estimate)
    assert np.mean(found) == pytest.approx(1.0, abs=0.1)
