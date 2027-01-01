"""One launch fills many rows, and it is one event (:mod:`natex.sweep.lots`)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from natex.sweep.columns import build_table
from natex.sweep.designs import count_edges
from natex.sweep.lots import arrivals, by_event, rows_per_event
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
    rate = (
        (1 + 0.4 * np.sin(2 * np.pi * k / 365)) * np.where(k % 365 > 357, 0.2, 1) * 2 ** (k / 730)
    )
    assert _each(_arrivals(np.random.default_rng(0), rate)) == 1


def test_days_that_stand_for_a_month_are_no_event():
    rng = np.random.default_rng(0)
    month = FIRST + pd.to_timedelta(_arrivals(rng, 1.0), unit="D")
    begins = month.to_period("M").to_timestamp()
    for known in (0.0, 0.5):  # all rows are dated at the first of the month, or half of them
        when = pd.DatetimeIndex(np.where(rng.random(month.size) < known, month, begins))
        assert _each((when - FIRST).days.to_numpy()) == 1


def _machines(seed: int, days: tuple[str, ...] = ("06-01", "11-01")) -> pd.DataFrame:
    """A list of the fastest computers comes out twice a year, now with five new machines and now
    with fifteen. The others are known from the news, with a day of their own."""
    rng = np.random.default_rng(seed)
    news = FIRST + pd.to_timedelta(rng.integers(0, 3650, 120), unit="D")
    lists = pd.to_datetime([f"{y}-{d}" for y in range(2014, 2024) for d in days])
    new = rng.poisson(rng.choice([5, 15], lists.size, p=[0.8, 0.2]) * 2 / len(days))
    when = news.append(lists.repeat(new))
    return pd.DataFrame({"installed": when, "size": rng.normal(10, 2, when.size)})


def test_the_days_of_a_list_are_one_event_each():
    """All that is new in it has one date. That is no day that stands for some day of the month, or
    of the year."""
    def each(df):
        return _each((df.installed - FIRST).dt.days.to_numpy())

    assert min(each(_machines(s)) for s in range(4)) > 3
    assert max(each(_machines(s, ("01-01",))) for s in range(4)) == 1


def test_a_long_list_is_no_rush():
    told = [f.headline for s in range(4) for f in _told(_machines(s)) if f.grade != "weak"]
    assert not told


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


def _released(seed: int, more: float = 0.0, alone: bool = False) -> pd.DataFrame:
    """Ninety launches in four years. Each fills one to twelve rows that have its maker and its
    licence in common, and nearly its score. From the middle on ``more`` of them are open, and
    score 50 times that higher. ``alone``: every row has values of its own."""
    rng = np.random.default_rng(seed)
    day, size = np.sort(rng.integers(0, 1500, 90)), rng.choice([1, 1, 2, 4, 8, 12], 90)
    k = np.repeat(np.arange(90), size)
    day, mine = (day[k], np.arange(k.size)) if alone else (day, k)
    late, n = day > 750, day.size
    licence = np.where(rng.random(n) < 0.3 + more * late, "open", "closed")
    score, maker = rng.normal(50, 10, n) + 50 * more * late, rng.choice(list("ABCDE"), n)
    return pd.DataFrame({
        "released": pd.Timestamp("2019-03-01") + pd.to_timedelta(day[mine], unit="D"),
        "licence": licence[mine], "maker": maker[mine],
        "score": np.round(score[mine] + rng.normal(0, 2, k.size), 1)})


def _by_event(df: pd.DataFrame, key: str, **more):
    table = build_table(df)
    return table[key], by_event(table, "released", [key], **more)[key]


@pytest.mark.parametrize("key", ["score", "maker = A", "licence = open"])
def test_rows_of_one_launch_count_as_what_they_are_worth(key):
    for seed in range(5):
        df = _released(seed)
        rows, events = _by_event(df, key)
        days = df.released.nunique()
        assert events.rows == rows.n == len(df) and days <= events.n < 1.35 * days
        mean = pd.Series(rows.values).groupby(df.released).mean()
        assert pd.Series(events.values).groupby(df.released).mean().to_numpy() == pytest.approx(
            mean.to_numpy())


@pytest.mark.parametrize("key", ["score", "maker = A", "licence = open"])
def test_rows_with_values_of_their_own_all_count(key):
    """Those that come in lots, and those that come one by one, with a jump or without."""
    lost = []
    for seed in range(10):
        rows, events = _by_event(_released(seed, alone=True), key)
        lost.append(1 - events.n / rows.n)
        rng = np.random.default_rng(seed)
        day = rng.integers(0, 1500, 600)
        df = pd.DataFrame({"released": FIRST + pd.to_timedelta(day, unit="D"),
                           "licence": np.where(rng.random(600) < 0.2 + 0.5 * (day > 750), "open",
                                               "closed"), "maker": rng.choice(list("ABCDE"), 600),
                           "score": rng.normal(50, 10, 600) + 30 * (day > 750)})
        rows, events = _by_event(df, key)
        assert events is rows
    assert np.median(lost) == 0 and np.mean(lost) < 0.1


def test_a_group_and_a_unit_are_compared_with_themselves():
    """On every day there is one row of each maker, and makers differ: nothing comes in lots."""
    rng = np.random.default_rng(0)
    day = np.repeat(rng.choice(1500, 120, replace=False), 5)
    maker = np.tile(list("ABCDE"), 120)
    df = pd.DataFrame({"released": FIRST + pd.to_timedelta(day, unit="D"), "maker": maker,
                       "score": rng.normal(10 * np.tile(np.arange(5), 120), 1)})
    rows, events = _by_event(df, "score", unit="maker")
    assert events is rows
    twice = pd.concat([df, df.assign(score=df.score + 0.1)], ignore_index=True)
    rows, events = _by_event(twice, "score", unit="maker")
    assert rows.n == 1200 and events.n == 600


def test_ten_rows_of_two_launches_are_no_change_in_a_share():
    """Nobody has a special month. Row by row, natex told of a rise for a while in one of the
    makers' shares in two of these tables, and in none where a launch is one event."""
    for seed in (1, 5):
        out = sweep(_released(seed), rng=np.random.default_rng(seed), replicas=199, rows="models",
                    designs=["its", "did", "subset"])
        assert [f.headline for f in out.findings if f.grade != "weak"] == []


def test_a_change_that_many_launches_share_is_seen():
    df = _released(3, more=0.6)
    out = sweep(df, rng=np.random.default_rng(0), replicas=199, rows="models", designs=["its"])
    f = next(f for f in out.findings if f.grade != "weak" and f.test.target in (
        "score", "licence = open", "licence = closed"))
    assert abs(f.test.cutoff - 2021.2) < 0.3
    assert (f"One event often brings several models on one day, and those are much alike here, so "
            f"the {len(df):,} models with a value count as ") in f.sentence
