"""Units of a panel that come and go: a group changes when its units change, not when one of them
joins or leaves."""

import numpy as np
import pandas as pd
import pytest

from natex.sweep.columns import build_table
from natex.sweep.designs import Job, run_job
from natex.sweep.did import group_series
from natex.sweep.follow import follow, share_kept


def _units(change, periods=60, units=20, seed=0, kept=1.0, stay=0.3):
    """Every unit has a level of its own and new numbers in each period, of which it keeps the
    share ``kept``. Most join in the first third of the time and leave in the last one, and the
    share ``stay`` is always there. ``change``: what each has more from the middle on."""
    rng = np.random.default_rng([seed, periods, units])
    unit, t = (v.ravel() for v in np.indices((units, periods)))
    own = rng.normal(size=(units, periods + 50))
    for k in range(1, own.shape[1]):
        own[:, k] += kept * own[:, k - 1]
    first = rng.integers(0, periods // 3, units)
    last = rng.integers(2 * periods // 3, periods + 1, units)
    always = rng.random(units) < stay
    first[always], last[always] = 0, periods
    there = (t >= first[unit]) & (t < last[unit])
    y = rng.normal(20, 5, units)[unit] + own[:, 50:].ravel() + np.broadcast_to(change, units)[
        unit] * (t >= periods // 2)
    return unit[there], t[there].astype(float), y[there]


def _course(y, t):
    return np.array([y[t == k].mean() for k in np.unique(t)])


def test_a_unit_that_grew_for_years_and_leaves_moves_nobody():
    """Nine shops sell the same all the time. The tenth sells one more in every year and closes:
    by then it is far above its own average."""
    rng = np.random.default_rng(0)
    unit, t = (v.ravel() for v in np.indices((10, 60)))
    y = np.where(unit == 0, t, 50.0) + 0.1 * rng.normal(size=unit.size)
    there = (unit > 0) | (t < 30)
    unit, t, y = unit[there], t[there].astype(float), y[there]
    steps = np.diff(_course(follow(y, unit, t, np.zeros(t.size)), t))
    assert abs(steps[29]) < 0.2 and abs(steps).max() < 0.3  # it was a drop by 1.4
    assert np.allclose(steps[:29], 0.1, atol=0.15)  # one of ten sells one more


@pytest.mark.parametrize("kept, low, high", [(0.0, 0.0, 0.1), (0.6, 0.45, 0.75), (1.0, 0.95, 1.0)])
def test_the_units_tell_how_much_of_its_last_value_each_keeps(kept, low, high):
    for seed in range(5):
        unit, t, y = _units(0.0, periods=120, seed=seed, kept=kept, stay=1.0)
        course = pd.Series(y).groupby(t).transform("mean").to_numpy()
        level = pd.Series(y - course).groupby(unit).transform("mean").to_numpy()
        assert low <= share_kept(y - course - level, unit, t.astype(int)) <= high


def test_a_change_of_all_units_stays_what_it_is():
    for kept in (0.0, 0.6):
        size = []
        for seed in range(10):
            unit, t, y = _units(5.0, seed=seed, kept=kept)
            course = _course(follow(y, unit, t, np.zeros(t.size)), t)
            size.append(course[30:36].mean() - course[24:30].mean())
        assert abs(np.mean(size) - 5.0) < 0.4


def test_nothing_changes_where_every_unit_is_always_there():
    unit, t = (v.ravel() for v in np.indices((10, 20)))
    y = np.random.default_rng(0).normal(size=unit.size)
    assert follow(y, unit, t.astype(float), np.zeros(t.size)) is None


def test_the_average_of_a_group_stays_what_it_is():
    unit, t, y = _units(0.0)
    side = (unit < 10).astype(float)
    out = follow(y, unit, t, side)
    for one in (0, 1):
        assert out[side == one].mean() == pytest.approx(y[side == one].mean())


def test_a_period_has_as_many_days_where_few_units_are_there():
    """Periods with the same number of rows were five days long at the start, when few shops were
    open, and one or two days later on. A longer one is a longer way to go for what wanders."""
    unit, t, y = _units(0.0, periods=200)
    s = group_series(t, y, (unit < 10).astype(float), panel=True)
    assert s.center.size == 100 and set(s.end - s.start) == {1.0}


@pytest.mark.parametrize("periods", [120, 200])
def test_units_that_wander_and_come_and_go_make_no_break(periods):
    """Half of the shops against the others, and nothing happens: of 50 such tables every fourth
    had a jump with p <= 0.01, and every eighth one with p <= 0.001."""
    p = []
    for seed in range(16):
        unit, t, y = _units(0.0, periods=periods, seed=seed)
        df = pd.DataFrame({"day": pd.Timestamp("2016-01-01") + pd.to_timedelta(t, unit="D"),
                           "shop": [f"shop {u}" for u in unit],
                           "firm": np.where(unit < 10, "A", "B"), "sales": y.round(2)})
        job = Job("did", "day", ("sales",), group="firm = A", only=("jump", "kink"))
        p += [x.p_value for x in run_job(build_table(df), job, np.random.default_rng(0),
                                         replicas=39) if x.between is None]
    assert len(p) == 32 and np.sum(np.array(p) <= 0.01) <= 1 and min(p) > 0.001


def test_places_that_wander_all_the_time_make_no_break_of_their_average():
    """200 days, and every place keeps what it had the day before. A third of these averages had
    a bend where some values of the average were those of one day and others those of two."""
    rng, p = np.random.default_rng(3), []
    for seed in range(25):
        unit, t, y = _units(0.0, periods=200, seed=seed, stay=1.0)
        table = build_table(pd.DataFrame({
            "day": pd.Timestamp("2021-01-01") + pd.to_timedelta(t, unit="D"),
            "place": [f"p{u}" for u in unit], "sales": y.round(2)}))
        p += [q.p_value for q in run_job(
            table, Job("its", "day", ("sales",), only=("jump", "kink")), rng, replicas=99)
            if q.between is None]
    assert len(p) == 50 and np.mean(np.array(p) <= 0.05) <= 0.1


def test_who_is_left_out_has_no_say_in_what_is_left():
    """What every second unit says is what a table says in which the others never were."""
    unit, t, y = _units(0.0, seed=4)
    df = pd.DataFrame({"month": pd.Timestamp("2016-01-01") + pd.to_timedelta(31 * t, unit="D"),
                       "shop": [f"shop {u}" for u in unit], "sales": y.round(2)})
    half, table = unit % 2 == 0, build_table(df)
    v = table.along("month", "sales")
    left = _course(table.among(table["month"], v, half), t[half])
    alone = _course(build_table(df[half].reset_index(drop=True)).along("month", "sales").values,
                    t[half])
    assert np.allclose(left - left.mean(), alone - alone.mean(), atol=0.02)
    everybody = _course(v.values[half], t[half])
    assert np.abs(everybody - everybody.mean() - alone + alone.mean()).max() > 0.5
    # where all are there all the time nothing is followed, and every value is its own
    unit, t, y = _units(0.0, stay=1.0)
    table = build_table(pd.DataFrame({"month": t, "shop": unit.astype(str), "sales": y}))
    v = table.along("month", "sales")
    assert v.single is None and np.array_equal(
        table.among(table["month"], v, unit < 5), v.values[unit < 5])
