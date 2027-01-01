"""One launch fills many rows, and it is one event (:mod:`natex.sweep.lots`)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from natex.sweep.columns import build_table
from natex.sweep.designs import count_edges
from natex.sweep.lots import arrivals, rows_per_event
from natex.sweep.report import lead_figure
from natex.sweep.runner import sweep

FIRST = pd.Timestamp("2014-01-01")


def _each(day: np.ndarray) -> float:
    r = build_table(pd.DataFrame({"filed": FIRST + pd.to_timedelta(day, unit="D")}))["filed"]
    return rows_per_event(r, r.values, count_edges(r.values, True))


def _arrivals(rng, per_day, lot=1, days=2920, apart=0):
    day = np.repeat(np.repeat(np.arange(days), rng.poisson(np.resize(per_day, days) / lot)), lot)
    return np.minimum(day + rng.integers(0, apart + 1, day.size), days - 1)


@pytest.mark.parametrize("per_day", [0.1, 1.0, 30.0, [1.4, 1.4, 1.4, 0, 0, 1.4, 1.4]])
def test_rows_that_come_one_by_one(per_day):
    for seed in range(4):
        assert _each(_arrivals(np.random.default_rng(seed), per_day)) == 1


@pytest.mark.parametrize("per_day", [0.1, 1.0, 10.0])
def test_rows_that_come_in_lots_of_five(per_day):
    for seed in range(4):
        assert _each(_arrivals(np.random.default_rng(seed), per_day, lot=5)) == pytest.approx(
            5, abs=0.6)
    if per_day < 1:  # where hardly anything else arrives, a launch may take a few days
        assert _each(_arrivals(np.random.default_rng(0), per_day, lot=5, apart=2)) > 3.5


def test_busy_years_and_quiet_days_make_no_lots():
    """Twice as many rows every two years, fewer in summer, hardly any at Christmas."""
    k = np.arange(2920)
    rate = (1 + 0.4 * np.sin(2 * np.pi * k / 365)) * np.where(k % 365 > 357, 0.2, 1) * 2 ** (k / 730)
    assert _each(_arrivals(np.random.default_rng(0), rate)) == 1


def test_days_that_stand_for_a_month_are_no_event():
    rng = np.random.default_rng(0)
    month = FIRST + pd.to_timedelta(_arrivals(rng, 1.0), unit="D")
    begins = month.to_period("M").to_timestamp()
    for known in (0.0, 0.5):  # all rows are dated at the first of the month, or half of them
        when = pd.DatetimeIndex(np.where(rng.random(month.size) < known, month, begins))
        assert _each((when - FIRST).days.to_numpy()) == 1


def _launches(seed: int, busy: float = 1.0) -> pd.DataFrame:
    """Six makers bring out models on random days of eight years. Every model is tested with one
    to twelve settings, and every setting is a row. In May 2017 maker A brings out ``busy`` times
    as many models as usual."""
    rng = np.random.default_rng(seed)
    parts = []
    for maker in "ABCDEF":
        rate = np.full(2920, 0.08)
        if maker == "A":
            rate[1216:1247] *= busy
        day = np.repeat(np.arange(2920), rng.poisson(rate))
        day = np.repeat(day, rng.choice([1, 1, 2, 4, 8, 12], day.size))
        parts.append(pd.DataFrame({"released": FIRST + pd.to_timedelta(day, unit="D"),
                                   "maker": maker}))
    return pd.concat(parts, ignore_index=True)


def _told(df: pd.DataFrame, **more):
    out = sweep(df, rng=np.random.default_rng(0), designs=["arrivals"], rows="models", **more)
    return [f for f in out.findings if f.grade != "weak"]


def _more_every_year(seed: int) -> pd.DataFrame:
    """200 launches in six years, hardly any in the first two, as lists of AI models have them. Who
    made which, and how many rows it fills, is luck: nobody has a special month."""
    rng = np.random.default_rng(seed)
    day = np.floor(2200 * np.log1p(299 * rng.random(200)) / np.log(300)).astype(int)
    maker = rng.choice(list("ABCDEF"), 200, p=[0.3, 0.2, 0.2, 0.1, 0.1, 0.1])
    size = np.where(maker == "A", rng.choice([1, 1, 1, 2, 2, 3, 4, 7], 200),
                    rng.choice([1, 1, 1, 1, 2, 3, 6], 200))
    k = rng.permutation(np.repeat(np.arange(200), size))
    return pd.DataFrame({"released": pd.Timestamp("2019-11-05") + pd.to_timedelta(day[k], "D"),
                         "maker": maker[k]})


@pytest.mark.parametrize("seed", [1, 10, 16, 26])
def test_one_launch_with_many_settings_is_no_rush(seed):
    """With every row as an event, 7 of the first 30 of these tables (these four among them) had a
    maker with a special month or a sudden jump. With days as events none of the 30 has."""
    assert _told(_more_every_year(seed)) == []


@pytest.mark.parametrize("seed", [3, 7])
def test_many_launches_in_one_month_are_one(seed, tmp_path):
    """23 and 19 launches instead of 2.4. Divided by the size of a usual lot, the number of rows
    shows that in 2 of 20 such tables, the number of days with new rows in 25 of 40."""
    df = _launches(seed, busy=8.0)
    f, = _told(df)
    assert f.headline == ("A temporary rise in the number of days with new models with maker = A "
                          "in May 2017")
    may = df[(df.maker == "A") & (df.released.dt.to_period("M") == "2017-05")]
    assert f"there are {may.released.nunique()} days with new models with maker = A" in f.sentence
    rows = df[df.maker == "A"]
    assert (f"so every day counts once, however many there are: these are {len(rows)} models with "
            f"maker = A on {rows.released.nunique()} days") in f.sentence
    assert "no single day" not in {c.name for c in f.checks}  # no day counts twice
    assert lead_figure(build_table(df, rows="models"), f, tmp_path).png.stat().st_size > 10_000


def test_where_the_days_are_crowded_rows_are_counted():
    """Sixty events of five rows a month: on most days there are two or three of them."""
    day = _arrivals(np.random.default_rng(0), 10.0, lot=5)
    r = build_table(pd.DataFrame({"filed": FIRST + pd.to_timedelta(day, unit="D")}))["filed"]
    what = arrivals(r, r.values, count_edges(r.values, True))
    assert not what.days and what.x.size == day.size and what.lot == pytest.approx(5, abs=0.6)
    assert "One event brings about" in what.why("rows", day.size)
