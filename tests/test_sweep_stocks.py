"""Whole numbers that seldom move: what counts are the moves, and not the days."""

import numpy as np
import pandas as pd
import pytest

from natex.sweep.columns import build_table
from natex.sweep.designs import Job, run_job
from natex.sweep.findings import examine
from natex.sweep.runner import sweep

DAYS, AT = 215, 130


def _staff(seed, *, base=40, step=0, leave=0, moves=(-2, -1, 1, 2)):
    """Staff per day. On one day in six somebody comes or goes. ``step`` come on one day, and
    ``leave`` go one by one within the next twelve."""
    rng = np.random.default_rng(seed)
    s = rng.choice(moves, DAYS) * (rng.random(DAYS) < 0.17)
    s[AT] += step
    np.add.at(s, rng.integers(AT, AT + 12, leave), -1)
    return pd.DataFrame({"day": pd.date_range("2026-01-01", periods=DAYS),
                         "staff": base + np.cumsum(s), "calls": rng.normal(50, 5, DAYS).round(1)})


def _check(df, *, at=AT, end=None, target="staff", group=None):
    from natex.sweep.stocks import more_than_its_usual_steps

    table, rng = build_table(df), np.random.default_rng(0)
    job = Job("did" if group else "its", "day", (target,), group, label="named",
              at=2026 + at / 365, end=None if end is None else 2026 + end / 365,
              only=("jump",) if end is None else ("spell",))
    t = run_job(table, job, rng, replicas=99)[0]
    return more_than_its_usual_steps(table, t, examine(table, t, rng).effect, rng)


@pytest.mark.parametrize("seed", range(3))
def test_one_step_far_beyond_the_others_stands_out(seed):
    c = _check(_staff(seed, step=35))
    assert c.passed and "no other step is nearly as large as this one (3" in c.detail


@pytest.mark.parametrize("seed", range(3))
def test_many_small_moves_within_days_stand_out(seed):
    """In a panic banks fail one by one, and no single day is remarkable."""
    c = _check(_staff(seed, base=90, leave=30), at=AT + 6)
    assert c.passed and "never so much within a short time" in c.detail


@pytest.mark.parametrize("seed", range(3))
def test_a_step_of_four_is_one_of_many(seed):
    c = _check(_staff(seed, step=4, moves=(-3, -1, 1, 3)))
    assert (
        c.passed is False and "the number stays the same most of the time and moved on" in c.detail
    )


def test_a_unit_of_a_panel_is_looked_at_in_the_same_way():
    rng, rows = np.random.default_rng(0), []
    for k, land in enumerate(("Spain", "Sweden", "Peru", "Chile", "Ghana")):
        open_ones = _staff(k, step=4 if land == "Peru" else 0)
        rows.append(open_ones.assign(land=land)[["day", "land", "staff"]])
    df = pd.concat(rows, ignore_index=True).sample(frac=1, random_state=int(rng.integers(99)))
    c = _check(df.reset_index(drop=True), group="land = Peru")
    assert c.passed is False


def _adverts(extra=1, seed=0):
    """Open adverts per day, town and firm. Most rows are there for some months only. In Ghent there
    is one advert, and from one day on there are ``1 + extra``; the town's row under "all firms" has
    the same numbers, and a third firm leaves after a while."""
    rng, rows = np.random.default_rng(seed), []
    days = np.arange(DAYS)
    for k in range(14):
        for firm in "AB":
            first, last = int(rng.integers(0, 60)), int(rng.integers(150, DAYS + 1))
            there = (days >= first) & (days < last) if k % 3 else days >= 0
            open_ones = _staff(100 * seed + 10 * k + (firm == "B"), base=int(rng.integers(8, 60)))
            rows.append(open_ones.assign(town=f"town {k}", firm=firm)[there])
    for firm, there in (("A", days >= 20), ("all firms", days >= 20), ("B", days < 70)):
        rows.append(pd.DataFrame({"day": pd.date_range("2026-01-01", periods=DAYS),
                                  "staff": 1 + extra * (days >= AT) * (firm != "B"),
                                  "town": "Ghent", "firm": firm})[there])
    return pd.concat(rows, ignore_index=True)[["day", "town", "firm", "staff"]]


def test_units_that_come_and_go_are_followed_one_by_one():
    """One advert more, in a town whose number of rows changes: the days on which every unit had a
    row were too few to be looked at, so that nothing was asked."""
    c = _check(_adverts(), group="town = Ghent")
    assert c.passed is False and "there is no other step to compare with the 1 here" in c.detail
    c = _check(_adverts(extra=40), group="town = Ghent")
    assert c.passed is False  # nothing to compare it with: no other step has been seen


def _for_a_while(df, size, days):
    return df.assign(staff=df.staff + size * ((df.index >= AT) & (df.index < AT + days)))


@pytest.mark.parametrize("size, days, passed", [(35, 30, True), (2, 30, False), (2, 2, False)])
def test_what_ends_again_has_to_stand_out_at_both_ends(size, days, passed):
    df = _for_a_while(_staff(0, moves=(-1, 1)), size, days)
    assert _check(df, end=AT + days).passed is passed


def test_what_happens_on_a_day_is_no_stock():
    """An outage on every fourth day, and three a day for two weeks: most days are like the one
    before, but each of them was counted anew."""
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"day": pd.date_range("2026-01-01", periods=DAYS),
                       "outages": (rng.random(DAYS) < 0.2).astype(int)})
    df.loc[AT:AT + 13, "outages"] = 3
    assert (np.diff(df.outages) == 0).mean() > 0.5
    assert _check(df, end=AT + 14, target="outages") is None


def test_a_blip_of_two_staff_is_no_find():
    """35 on every day but two, when it was 37: with the other firms as comparison this was a
    moderate finding."""
    r = sweep(_adverts(seed=1), rng=np.random.default_rng(0), designs=["did"], replicas=199)
    assert r.findings and {f.grade for f in r.findings} == {"weak"}


@pytest.mark.parametrize("change", [lambda s: s + 0.25, lambda s: s + np.arange(len(s)) % 3])
def test_other_series_are_left_alone(change):
    """What has decimals, or moves every day, is no such number."""
    df = _staff(0, step=35)
    assert _check(df.assign(staff=change(df.staff))) is None


def test_such_a_break_is_weak():
    """Twelve open adverts, now and then one more for a day, and sixteen from the middle of May."""
    rng = np.random.default_rng(3)
    df = pd.DataFrame({"day": pd.date_range("2026-01-01", periods=DAYS),
                       "adverts": 12 + (rng.random(DAYS) < 0.1) + 4 * (np.arange(DAYS) >= AT)})
    r = sweep(df, rng=np.random.default_rng(0), designs=["its"], replicas=199)
    f = next(f for f in r.findings if f.test.kind == "jump")
    assert f.test.clear and f.grade == "weak"
    assert any(c.name == "more than its usual steps" and c.passed is False for c in f.checks)
