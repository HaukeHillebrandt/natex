"""How sure is the date of a change? Who differs from whom is no doubt about when it was."""

import numpy as np
import pandas as pd
import pytest

from natex.sweep.breaks import refine_jump, refined, row_scanner
from natex.sweep.columns import build_table
from natex.sweep.designs import Job, run_job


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
