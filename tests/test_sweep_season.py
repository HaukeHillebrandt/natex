"""The season is taken out before anything is compared over time."""

import numpy as np
import pandas as pd
import pytest

from natex.data.parse import dates_to_decimal_years
from natex.sweep.runner import sweep
from natex.sweep.season import cycles_of, seasonal


def _season(t, y, **kw):
    s = seasonal(y, cycles_of("date", t, dated=True), **kw)
    return None if s is None else s.values


def _months(n=132, start="2008-01-01"):
    d = pd.Series(pd.date_range(start, periods=n, freq="MS"))
    return dates_to_decimal_years(d), d.dt.month.to_numpy()


def test_the_monthly_pattern_is_measured_and_a_jump_is_left_alone():
    rng = np.random.default_rng(0)
    t, month = _months()
    pattern = 10 * np.cos(2 * np.pi * (month - 1) / 12)
    y = 100 + 1.5 * (t - 2008) + 12 * (t >= 2013.5) + pattern + rng.normal(0, 1, t.size)
    season = _season(t, y)
    assert abs(season.mean()) < 1e-9
    assert np.corrcoef(season, pattern)[0, 1] > 0.99 and season.std() == pytest.approx(
        pattern.std(), rel=0.06)


def test_no_pattern_no_correction():
    rng = np.random.default_rng(1)
    t, _ = _months()
    found = [_season(t, 3 * (t - 2008) + rng.normal(0, 1, t.size)) is not None
             for _ in range(60)]
    assert np.mean(found) <= 0.07
    years = np.arange(1950.0, 2020)
    assert _season(years, rng.normal(size=70)) is None  # yearly data have no season
    assert _season(t[:20], rng.normal(size=20)) is None  # two years cannot show one


def test_a_break_known_by_now_leaves_nothing_in_the_pattern():
    rng = np.random.default_rng(5)
    t, month = _months(36)
    left, after = [], (np.arange(36) >= 18).astype(float)
    for _ in range(40):
        y = 3 * np.cos(2 * np.pi * month / 12) + 4 * after + rng.normal(0, 0.5, 36)
        plain, told = _season(t, y), _season(t, y, shape=after)
        left.append([(y - s)[18:22].mean() - (y - s)[14:18].mean() for s in (plain, told)])
    plain, told = np.mean(left, axis=0)
    assert plain < 3.7 and told == pytest.approx(4, abs=0.15)


def test_weekdays_and_counted_periods():
    rng = np.random.default_rng(6)
    days = pd.Series(pd.date_range("2024-03-04", periods=210, freq="D"))
    y = 50 - 20 * (days.dt.dayofweek >= 5) + rng.normal(0, 3, 210)
    s = seasonal(y.to_numpy(), cycles_of("day", dates_to_decimal_years(days), dated=True))
    assert s.every == "week" and np.corrcoef(s.values, days.dt.dayofweek >= 5)[0, 1] < -0.98
    period = np.arange(1.0, 121)
    s = seasonal(5 * (period % 12 == 0) + rng.normal(0, 1, 120), cycles_of("t", period, False))
    assert s.every == "12 periods"
    assert cycles_of("year", period, False) == []


def test_a_season_of_one_group_only():
    """Both groups peak in December, one of them twice as high: the gap has a season too."""
    rng = np.random.default_rng(7)
    t, month = _months(120)
    t, month = np.tile(t, 2), np.tile(month, 2)
    group = np.repeat([1.0, 0.0], 120)
    y = 10 * (month == 12) * (1 + group) + rng.normal(0, 1, 240)
    s = seasonal(y, cycles_of("date", t, True), group)
    rest = y - s.values
    for g in (0, 1):
        assert abs(rest[(group == g) & (month == 12)].mean()
                   - rest[(group == g) & (month != 12)].mean()) < 1


def test_quarters_and_single_rows_have_seasons_too():
    rng = np.random.default_rng(2)
    quarters = 2000 + np.arange(80) / 4 + 0.001
    y = np.tile([5.0, 0, -3, -2], 20) + rng.normal(0, 0.5, 80)
    assert np.corrcoef(_season(quarters, y), np.tile([5.0, 0, -3, -2], 20))[0, 1] > 0.99
    t = 2015 + 6 * rng.random(4000)  # dated sales
    month = np.floor((t % 1) * 12)
    price = 200 + 8 * (month == 11) + rng.normal(0, 10, 4000)
    assert _season(t, price)[month == 11].mean() == pytest.approx(8 * 11 / 12, abs=2)


def test_a_law_is_found_under_a_strong_season():
    """Monthly accidents swing by 15% within every year; the law lowers them by 6%."""
    rng = np.random.default_rng(3)
    t, month = _months(108, "1981-01-01")
    n = 4000 * np.exp(0.02 * (t - 1981) + 0.08 * np.sin(2 * np.pi * month / 12)
                      - 0.06 * (t >= 1986) + rng.normal(0, 0.015, 108))
    df = pd.DataFrame({"month": pd.date_range("1981-01-01", periods=108, freq="MS").astype(str),
                       "accidents": n.round(), "belt law": (t >= 1986).astype(int),
                       "miles": 100 + 2 * (t - 1981) + rng.normal(0, 1, 108)})
    out = sweep(df, replicas=199)
    lead = out.findings[0]
    assert lead.test.target == "accidents" and lead.test.label == "belt law"
    assert lead.effect.estimate / 4100 == pytest.approx(-0.06, abs=0.02)
    assert "season" in lead.sentence and lead.evidence["season"]


def test_births_by_season_are_no_break_in_the_number_of_rows():
    rng = np.random.default_rng(4)
    t = 2005 + 9 * rng.random(9000)
    t = t[rng.random(9000) < 0.6 + 0.35 * np.sin(2 * np.pi * t)]
    df = pd.DataFrame({"born": pd.to_datetime("2005-01-01") + pd.to_timedelta(
        (t - 2005) * 365.25, "D"), "weight": rng.normal(3400, 400, t.size)})
    out = sweep(df, replicas=199)
    assert not out.findings
