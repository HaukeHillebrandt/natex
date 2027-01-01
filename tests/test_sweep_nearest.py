"""What the values right beside a date or a cutoff say about the break that was found there."""

import numpy as np
import pandas as pd
import pytest

from natex.sweep.columns import build_table
from natex.sweep.designs import Job, run_job
from natex.sweep.findings import examine
from natex.sweep.nearest import Steps, at_the_levels, climb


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


def _fields(steps, months=48, units=40, size=0.3, seed=0):
    """Papers a month in 40 fields. Those of mathematics double within ``steps`` months."""
    rng, t = np.random.default_rng(seed), np.arange(months)
    maths = np.arange(units) < 0.3 * units
    y = (rng.normal(2, 0.3, units)[:, None] + 0.003 * t + rng.normal(0, 0.05, (units, months))
         + size * maths[:, None] * np.clip((t - 29) / steps, 0, 1))
    u, k = (x.ravel() for x in np.indices(y.shape))
    return pd.DataFrame({
        "month": pd.period_range("2022-01", periods=months, freq="M").strftime("%Y-%m")[k],
        "subfield": [f"F{i:02d}" for i in u], "field": np.where(maths, "maths", "other")[u],
        "papers": (10 ** y.ravel()).round(1)})


def test_a_climb_of_many_units_is_told_as_one():
    """Mathematics papers rose from June to September 2026, and the finding said "a jump in August",
    graded strong: with many fields to compare, nobody looked at the months next to the date."""
    df = _fields(5)
    f = _found(df, "did", "papers", running="month", group="field = maths")
    assert "adoption" in f.evidence
    assert f.headline == ("A gradual rise in papers for maths between Jun 2024 and Nov 2024, "
                          "but not for the others")
    assert "for field = maths rises from " in f.sentence and "step by step" in f.sentence
    assert ". From then on it is " in f.sentence and "than all other rows imply" in f.sentence
    assert "12 of 40 units (subfield)" in f.sentence
    assert f.grade == "moderate" and _check(f).passed is None and _check(f).needed
    lo, hi = f.effect.ci
    assert lo < 0.3 < hi  # all of it, and not what the middle of the climb leaves
    level = df[df.field == "maths"].groupby("month").papers.apply(lambda q: np.log10(q).mean())
    for month in ("2024-06", "2024-11"):  # as the table holds them
        assert f"{10 ** level[month]:.0f}" in f.sentence.partition(", step by step")[0]


def test_the_figure_shows_the_months_on_the_way_of_many_units(tmp_path):
    plt = pytest.importorskip("matplotlib.pyplot")
    from natex.sweep.figures import lead_figure

    df, axes = _fields(5), []
    table, f = build_table(df), _found(df, "did", "papers", running="month", group="field = maths")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(plt, "close", lambda fig: axes.extend(fig.axes))
        lead_figure(table, f, tmp_path)
    assert "step by step" in {t.get_text() for t in axes[0].texts}
    (a, b), x = f.evidence["climb"], table["month"].values
    level = np.log10(df.papers[df.field == "maths"]).groupby(x[df.field == "maths"]).mean()
    on = level[(level.index >= a) & (level.index < b)]
    dots = np.vstack([c.get_offsets() for c in axes[0].collections])
    assert len(on) == 4 and all(np.isclose(dots, q).all(axis=1).any() for q in on.items())
    lines = [q.get_xdata() for q in axes[0].lines if len(q.get_xdata()) > 2]
    assert not any(q[0] < a and q[-1] >= b for q in lines)  # none runs across the way


def test_a_jump_of_many_units_stays_one():
    df = _fields(1, months=36, units=100)
    f = _found(df, "did", "papers", running="month", group="field = maths")
    assert f.headline == "A jump in papers for maths in Jul 2024, but not for the others"
    assert "adoption" in f.evidence and _check(f).passed and f.grade == "strong"


def test_few_periods_leave_nothing_to_say_about_the_nearest_ones():
    """Three years on a side: their own ups and downs cannot be told from a climb."""
    f = _found(_fields(1, months=33), "did", "papers", running="month", group="field = maths")
    assert "adoption" in f.evidence and f.grade == "strong"
    assert not [c for c in f.checks if c.name.endswith("itself") and c.passed is False]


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


def test_the_figure_of_a_climb_shows_the_values_on_the_way(tmp_path):
    """The sentence said "step by step", and the figure showed a hole and one clean jump."""
    plt = pytest.importorskip("matplotlib.pyplot")
    from natex.sweep.figures import lead_figure

    df, axes = _output(), []
    table, f = build_table(df), _found(df, "its", "output")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(plt, "close", lambda fig: axes.extend(fig.axes))
        lead_figure(table, f, tmp_path)
    assert "step by step" in {t.get_text() for t in axes[0].texts}
    x, (a, b) = table["date"].values, f.evidence["climb"]
    dots = np.vstack([c.get_offsets() for c in axes[0].collections])
    on = (x >= a) & (x < b)
    assert on.sum() == 3 and all(np.isclose(dots, q).all(axis=1).any()
                                 for q in zip(x[on], df.output.values[on]))
