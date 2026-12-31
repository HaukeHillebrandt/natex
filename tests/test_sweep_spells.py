"""Changes that last only for a while: both ends, what looks like one, and how large they are."""

import numpy as np
import pandas as pd
import pytest

from natex.data.parse import dates_to_decimal_years
from natex.sweep.breaks import BreakScanner, bin_series
from natex.sweep.columns import build_table
from natex.sweep.designs import ROWS, Job, failed_tests, plan, run_job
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
    more = rng.integers((a - first).days, (b - first).days, int(rush * n * (b - a) / (last - first)))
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
    assert t.cutoff == pytest.approx(2019 + 8 / 12) and t.end == pytest.approx(2019 + 9 / 12)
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
