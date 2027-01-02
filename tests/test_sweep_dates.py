"""How sure is the date of a change? Who differs from whom is no doubt about when it was."""

import numpy as np
import pandas as pd
import pytest
from scipy.signal import lfilter

from natex.sweep.breaks import (
    carried_on,
    no_surer_than_bins,
    refine_jump,
    refined,
    row_scanner,
)
from natex.sweep.columns import build_table
from natex.sweep.designs import ROWS, Job, run_job


def test_who_differs_from_whom_on_one_day_does_not_blur_the_date():
    """Shops with levels of their own made the interval of a date as wide as the search looks."""
    rng = np.random.default_rng(2)
    day = np.tile(np.arange(60.0), 12)
    y = np.repeat(rng.normal(100, 20, 12), 60) + 9 * (day >= 31) + rng.normal(0, 3, day.size)
    assert refine_jump(day, y, 30, 20, 45) == (31, (30, 31), (30, 31))


def test_where_every_value_is_a_bin_the_scan_has_tried_them_all():
    """The rows of the six values around the jump were asked once more, as if nothing else were
    known. That made the interval too narrow: 25 of 192 missed the place."""
    rng = np.random.default_rng(2)
    x = rng.integers(0, 140, 170).astype(float)
    y = 2.0 * (x >= 84) + rng.normal(size=x.size)
    scanner, b = row_scanner(x)
    t = scanner.scan(b.mean(y), rng, replicas=99, rows=y, kinds=("jump",))["jump"]
    assert t.p_value <= 0.01 and np.array_equal(b.start, b.end)
    assert refined(t, x, y, b.start, b.end) is t


def test_a_small_jump_can_lie_far_from_the_place_that_describes_it_best():
    """The rows were asked about three bins on either side and no more, whatever the bins had said.
    So the 95% interval of a jump of 0.6 standard deviations held its place in 54 of 80 tables."""
    rng, held = np.random.default_rng(1), 0
    for _ in range(80):
        x = rng.uniform(0, 100, 600)
        y = 0.6 * (x >= 57.3) + rng.normal(size=x.size)
        scanner, b = row_scanner(x, kinds=("jump",))
        t = scanner.scan(b.mean(y), rng, replicas=19, rows=y)["jump"]
        low, high = refined(t, x, y, b.start, b.end).cutoff_ci
        held += low < 57.3 <= high
    assert held >= 74


def test_a_series_that_carries_on_is_less_sure_of_the_day():
    """Every day takes after the day before, so that twenty days say less than twenty numbers. The
    days were taken for independent, and 24 of 40 intervals of a jump held its day."""
    rng, day, held = np.random.default_rng(1), np.arange(900.0), 0
    for _ in range(40):
        y = lfilter([1], [1, -0.6], rng.normal(size=day.size)) + 2 * (day >= 520)
        scanner, b = row_scanner(day, serial=True, kinds=("jump",))
        t = scanner.scan(b.mean(y), rng, replicas=19, rows=y)["jump"]
        low, high = refined(t, day, y, b.start, b.end).cutoff_ci
        held += low < 520 <= high
    assert held >= 36


def test_where_more_rows_begin_is_no_surer_than_the_bins_say():
    """From 57.3 on there are 1.4 times as many rows. The exact place was sought beside the best
    one only, and 31 of 40 intervals held the true one."""
    rng, held = np.random.default_rng(0), 0
    for _ in range(40):
        low = rng.random(3000) < 57.3 / (57.3 + 42.7 * 1.4)
        x = np.where(low, rng.uniform(0, 57.3, low.size), rng.uniform(57.3, 100, low.size))
        t = next(t for t in run_job(build_table(pd.DataFrame({"x": x})), Job(
            "density", "x", (ROWS,), only=("jump",)), rng, replicas=19) if t.kind == "jump")
        held += t.cutoff_ci[0] < 57.3 <= t.cutoff_ci[1]
    assert held >= 35


def test_where_more_rows_begin_among_whole_numbers_is_told_in_whole_numbers():
    """"The point lies between 48.5 and 60.5", and no row has a half."""
    ends = []
    for seed in range(12):
        rng = np.random.default_rng(seed)
        x = np.r_[rng.integers(0, 100, 1500), rng.integers(57, 100, 230)]
        t = next(t for t in run_job(build_table(pd.DataFrame({"points": x})), Job(
            "density", "points", (ROWS,), only=("jump",)), rng, replicas=39) if t.kind == "jump")
        ends += [t.cutoff, *t.cutoff_ci] if t.p_value <= 0.05 else []
    assert len(ends) >= 15 and all(c == round(c) for c in ends)


@pytest.mark.parametrize("design, apart", [("its", 24), ("did", 60)])
def test_another_jump_close_by_does_not_blur_the_date(design, apart):
    """Two steps lie some weeks apart. Each was measured with the rows beyond the other one as
    well, which looked like noise that carries on: a day that everybody can see lay "between
    25 May and 10 June"."""
    day = np.arange(900)
    for seed in range(3):
        rng = np.random.default_rng(seed)
        steps = 6 * (day >= 520) + 6 * (day >= 520 + apart)
        df = pd.DataFrame({"day": day, "y": steps + rng.normal(size=900), "mine": "yes"})
        if design == "did":
            df = pd.concat([df, pd.DataFrame({"day": day, "y": rng.normal(size=900),
                                              "mine": "no"})])
        _, *both = run_job(build_table(df), Job(design, "day", ("y",), only=("jump",), **(
            {"group": "mine = yes"} if design == "did" else {})), rng, replicas=99)
        assert len(both) == 2
        for t, true in zip(both, (520, 520 + apart), strict=True):
            assert t.cutoff_ci[0] < true <= t.cutoff_ci[1] and np.ptp(t.cutoff_ci) <= 6


def test_what_the_bins_doubt_the_rows_do_not_settle():
    """Half of the models come from firms, and the other half moves from month to month by chance.
    Seen from the firms alone the date was sure to a few weeks, and wrong."""
    edges = np.arange(0.0, 100, 5)
    assert no_surer_than_bins((31, 33), (29, 35), edges) == (31, 33)
    assert no_surer_than_bins((31, 33), (19, 55), edges) == (19, 55)
    assert no_surer_than_bins((11, 62), (19, 55), edges) == (11, 62)
    left = np.random.default_rng(0).normal(size=4000)
    assert carried_on(left, 3) == pytest.approx(1, abs=0.1)
    assert carried_on(lfilter([1], [1, -0.6], left), 3) == pytest.approx(4, abs=0.5)


def _shops(rng, days, sales):
    """Twelve shops with levels of their own; the first four have a new owner."""
    return pd.DataFrame([
        {"shop": f"Shop {i:02d}", "new_owner": "yes" if i < 4 else "no", "day": d,
         "sales": 60 + 30 * (i % 4) + sales(i, d) + rng.normal(0, 5)}
        for i in range(12) for d in range(days)])


def _asked(df, design, kind, rng):
    job = Job(design, "day", ("sales",), only=(kind,),
              **({"group": "new_owner"} if design == "did" else {}))
    return next(t for t in run_job(build_table(df), job, rng, replicas=99) if t.kind == kind)


@pytest.mark.parametrize("design", ["did", "its"])
def test_the_date_of_a_panel_is_as_sure_as_its_averages_are(design):
    """A jump on day 12 of 22 that nobody can miss was said to lie somewhere between 9 and 14."""
    rng = np.random.default_rng(0)
    t = _asked(_shops(rng, 22, lambda i, d: 20 * (d >= 12 and (i < 4 or design == "its"))),
               design, "jump", rng)
    assert (t.cutoff, t.cutoff_ci) == (12, (11, 12))


def test_a_day_that_moves_all_shops_does_not_blur_the_date():
    rng = np.random.default_rng(1)
    weather = rng.normal(0, 8, 300)
    t = _asked(_shops(rng, 300, lambda i, d: weather[d] + 8 * (d >= 170 and i < 4)), "did",
               "jump", rng)
    assert abs(t.cutoff - 170) <= 2 and t.cutoff_ci[0] < 170 <= t.cutoff_ci[1]
    assert np.ptp(t.cutoff_ci) <= 8


@pytest.mark.parametrize("design", ["did", "its"])
def test_the_start_of_what_ends_again_is_as_sure_as_the_averages_are(design):
    rng = np.random.default_rng(3)
    t = _asked(_shops(rng, 300, lambda i, d: 8 * (170 <= d < 215 and (i < 4 or design == "its"))),
               design, "spell", rng)
    assert abs(t.cutoff - 170) <= 2 and t.cutoff_ci[0] < 170 <= t.cutoff_ci[1]
    assert np.ptp(t.cutoff_ci) <= 8
