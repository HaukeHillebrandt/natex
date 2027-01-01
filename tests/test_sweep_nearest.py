"""What the values right beside a date or a cutoff say about the break that was found there."""

import numpy as np
import pandas as pd
import pytest

from natex.sweep.columns import build_table
from natex.sweep.designs import Job, run_job
from natex.sweep.findings import examine
from natex.sweep.nearest import Steps, at_the_levels, climb, edge_of_a_run


def _found(df, design, target, seed=0, **kw):
    """The jump of one question, examined as the sweep does it."""
    table, rng = build_table(df), np.random.default_rng(seed)
    job = Job(design, kw.pop("running", "date"), (target,), only=("jump",), **kw)
    return examine(table, run_job(table, job, rng, replicas=99)[0], rng)


def _check(f):
    return next(c for c in f.checks if c.name.endswith("itself"))


def _output(steps=4, size=6.0, seed=3, n=100, noise=0.4):
    """Output per hour, by quarter: it grows, and within ``steps`` quarters it rises by ``size``."""
    rng, t = np.random.default_rng(seed), np.arange(n)
    return pd.DataFrame({
        "date": pd.period_range("1990Q1", periods=n, freq="Q").to_timestamp().strftime("%Y-%m-%d"),
        "output": (60 + 0.1 * t + size * np.clip((t - 49) / steps, 0, 1)
                   + rng.normal(0, noise, n)).round(2)})


@pytest.mark.parametrize("size", [6.0, -6.0])
def test_a_climb_over_four_quarters_is_no_jump_in_one_of_them(size):
    """Productivity rose by 6.5% from Oct 2008 to Oct 2009, in four steps. It was told as a jump
    in Apr 2009, from a level "just before" that the series had never reached."""
    f = _found(_output(size=size), "its", "output")
    rise, rises = ("rise", "rises") if size > 0 else ("fall", "falls")
    assert f.headline == f"A gradual {rise} in output between Apr 2002 and Apr 2003"
    assert f"output {rises} from 6" in f.sentence and "step by step" in f.sentence
    assert "jump" not in f.sentence and "just before" not in f.sentence
    assert "during that time" in f.assumption and "at that moment" not in f.assumption
    assert f.grade == "moderate" and _check(f).passed is None and _check(f).needed
    lo, hi = f.effect.ci
    assert lo < size < hi and abs(f.effect.estimate - size) < 1  # the whole climb


def test_the_ends_of_a_climb_stand_in_the_table():
    df = _output()
    f = _found(df, "its", "output")
    first, last = (df.output[df.date == day].item() for day in ("2002-04-01", "2003-04-01"))
    assert f"rises from {first:.1f} in Apr 2002 to {last:.1f} in Apr 2003" in f.sentence


def test_a_jump_stays_a_jump_at_its_date():
    f = _found(_output(steps=1, noise=1.5), "its", "output")
    assert f.headline == "A jump in output in Jul 2002"
    assert _check(f).passed and "two levels" in _check(f).detail


def test_a_climb_of_one_town_is_told_for_that_town():
    rng, n = np.random.default_rng(5), 3000
    day, town = rng.integers(0, 900, n), rng.choice(["Ash", "Elm", "Oak"], n)
    df = pd.DataFrame({
        "date": (pd.Timestamp("2020-01-01") + pd.to_timedelta(day, "D")).strftime("%Y-%m-%d"),
        "town": town, "score": (20 + rng.normal(0, 2, n) + 6 * (town == "Ash")
                                * np.clip((day / 30 - 15) / 4, 0, 1)).round(1)})
    f = _found(df, "did", "score", group="town = Ash")
    assert f.headline.startswith("A gradual rise in score for Ash between 2021-0")
    assert f.headline.endswith(", but not for the others")
    assert "for town = Ash rises from 20" in f.sentence and "all other rows imply" in f.sentence


def test_a_number_of_rows_that_climbs_is_told_with_both_ends():
    rng = np.random.default_rng(1)
    many = rng.poisson(20 + 40 * np.clip((np.arange(60) - 29) / 4, 0, 1))
    day = np.concatenate([30.4 * i + rng.uniform(0, 30, k) for i, k in enumerate(many)])
    df = pd.DataFrame({
        "date": (pd.Timestamp("2015-01-01") + pd.to_timedelta(day, "D")).strftime("%Y-%m-%d"),
        "score": rng.normal(size=day.size).round(2)})
    f = _found(df, "arrivals", "number of rows")
    assert f.headline.startswith("The number of rows rises gradually between ")
    assert "The number of rows per month rises from " in f.sentence and "step by" in f.sentence


def _steps(y, c, before, after, width=np.inf):
    at = np.arange(len(y), dtype=float)
    return Steps(at, at, at, np.asarray(y, dtype=float), np.ones(len(y)),
                 ((before, 0.0), (after, 0.0)), width)


def test_the_nearest_values_have_to_lie_at_the_two_levels():
    low, high = [0.1, -0.1] * 10, [10.1, 9.9] * 10
    assert at_the_levels(_steps(low + high, 20, 0, 10), 20, ((0, 0), (10, 0)), np.inf) is True
    late = low + [0.0, 0.1] + high  # the level changes two values after the date
    assert at_the_levels(_steps(late, 20, 0, 10), 20, ((0, 0), (10, 0)), np.inf) is False
    early = low + high  # and two values before it
    assert at_the_levels(_steps(early, 22, 0, 10), 22, ((0, 0), (10, 0)), np.inf) is False


def test_one_value_that_scatters_proves_nothing():
    """With noise of half the size of the jump every sixth value lies nearer to the other level."""
    rng = np.random.default_rng(0)
    y = np.r_[rng.normal(0, 1, 40), rng.normal(2, 1, 40)]
    y[40] = 0.5  # the first value after the date, and the next three at their level
    y[41:44] = 2.0
    s = _steps(y, 40, 0, 2)
    assert at_the_levels(s, 40, s.lines, np.inf) is True
    y = rng.normal(0, 1, 30)
    s = _steps(y, 15, -0.2, 0.2)  # here no few values could tell
    assert at_the_levels(s, 15, s.lines, np.inf) is None


def test_true_jumps_hardly_ever_look_like_climbs():
    rng, told = np.random.default_rng(0), 0
    for _ in range(100):
        y = rng.normal(0, 1, 80) + 3 * (np.arange(80) >= 40)
        s = _steps(y, 40, 0, 3)
        there = at_the_levels(s, 40, s.lines, np.inf)
        told += there is False or climb(s, 40, there) is not None
    assert told <= 5


def _jobs(seed=0):
    """Scores of 30 jobs of 40 runs each, minutes apart, and days between two jobs. Since the 16th
    job they are higher."""
    rng = np.random.default_rng(seed)
    start = np.cumsum(rng.uniform(3, 9, 30))
    day = np.concatenate([s + np.sort(rng.uniform(0, 0.1, 40)) for s in start])
    job = np.repeat(np.arange(30), 40)
    return day, 50 + 10 * (job >= 15) + rng.normal(0, 4, day.size), start


def test_no_cut_goes_through_the_runs_of_one_job():
    """The date was midnight, inside of one job of 63 runs from 22:17 to 01:00."""
    day, score, start = _jobs()
    inside = day[15 * 40 + 12]  # twelve runs of the first better job lie before the cut
    last, first = edge_of_a_run(day, score, inside, 50.0, 60.0)
    assert last == day[15 * 40 - 1] and first == day[15 * 40]
    last, first = edge_of_a_run(day, score, day[15 * 40 - 12], 50.0, 60.0)
    assert last == day[15 * 40 - 1] and first == day[15 * 40]
    assert edge_of_a_run(day, score, first, 50.0, 60.0) is None  # between two jobs: it stays
    days = np.arange(200.0)
    assert edge_of_a_run(days, (days >= 100) * 1.0, 100.0, 0.0, 1.0) is None


def test_the_sweep_moves_the_date_to_the_edge_of_the_job():
    from dataclasses import replace

    day, score, start = _jobs()
    when = pd.Timestamp("2024-01-01") + pd.to_timedelta(day, "D")
    df = pd.DataFrame({"started": when.strftime("%Y-%m-%d %H:%M:%S"), "score": score.round(1)})
    table, rng = build_table(df), np.random.default_rng(0)
    x = np.sort(table["started"].values)
    job = Job("its", "started", ("score",), at=float(x[15 * 40 + 12]), only=("jump",))
    t = replace(run_job(table, job, rng, replicas=99)[0], p_value=1e-5, named=float("nan"),
                label=None)
    f = examine(table, t, rng)
    assert abs(f.test.cutoff - x[15 * 40]) < 1e-9
