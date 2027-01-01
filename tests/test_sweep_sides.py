"""Who moved: the group, all others, or both? (natex.sweep.sides and what findings say about it)"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from natex.sweep.columns import build_table
from natex.sweep.designs import Job, run_job
from natex.sweep.did import GroupSeries
from natex.sweep.findings import examine
from natex.sweep.sides import who_moved


def _states(own: float, others: float, *, states: int = 20, years: int = 30, seed: int = 0,
            noise: float = 1.0, course=lambda u: 0 * u, flat: bool = False) -> pd.DataFrame:
    """A panel in which S00 changes by ``own`` in 1985 and all others by ``others``."""
    rng = np.random.default_rng(seed)
    u = np.arange(years) - years // 2
    y = 50 + rng.normal(0, noise, (states, years)) + rng.normal(0, 2, states)[:, None] + course(u)
    y[0] += own * (u >= 0)
    y[1:] += others * (u >= 0)
    if flat:
        y[0] = 50 + rng.normal(0, 0.1, years)
    return _long(y)


def _long(y: np.ndarray) -> pd.DataFrame:
    states, years = y.shape
    return pd.DataFrame({"state": np.repeat([f"S{i:02d}" for i in range(states)], years),
                         "year": np.tile(1985 - years // 2 + np.arange(years), states),
                         "y": y.ravel()})


def _examined(df: pd.DataFrame, target: str = "y", group: str = "state = S00", at: float = 1985.0,
              running: str = "year", kind: str = "jump"):
    """What the sweep says about one group at a date that is known, as if it were clear."""
    table, rng = build_table(df), np.random.default_rng(0)
    test = next(t for t in run_job(table, Job("did", running, (target,), group=group, at=at), rng,
                                   replicas=199) if t.kind == kind)
    assert np.isfinite(test.p_value), test.reason
    return examine(table, replace(test, q_value=0.001), rng)


def _check(f, name: str):
    return next(c for c in f.checks if c.name == name)


def test_only_others_that_do_nothing_are_called_calm():
    f = _examined(_states(4.0, 0.0))
    assert f.headline == "A jump in y for state = S00 in 1985, but not for the others"
    assert _check(f, "others stay calm").passed
    assert "hardly change" in _check(f, "others stay calm").detail


def test_others_that_change_less_are_said_to_change():
    # an amount that matters from a date on: nearly everybody falls, one county falls most
    f = _examined(_states(-8.0, -2.0))
    assert f.headline == "A drop in y for state = S00 in 1985, more than for the others"
    calm = _check(f, "others stay calm")
    assert calm.passed and "change as well at that moment, but less (" in calm.detail
    assert "lower)" in calm.detail


def test_a_group_that_feels_more_of_what_hits_everybody_is_no_experiment():
    """All states count in another way since 1985, and one gains 10 points instead of 4. Somebody
    who knows what happened in that state may still ask."""
    f = _examined(_states(10.0, 4.0))
    calm = _check(f, "others stay calm")
    assert f.grade == "weak" and calm.passed is False
    assert (
        "something happened to everybody, and state = S00 may just feel more of it" in calm.detail
    )
    table = build_table(_states(10.0, 4.0))
    test = next(
        t
        for t in run_job(
            table,
            Job("did", "year", ("y",), group="state = S00", at=1985.0),
            np.random.default_rng(0),
            replicas=199,
        )
        if t.kind == "jump"
    )
    named = replace(test, q_value=0.001, label="a law", named=1985.0)
    assert _check(examine(table, named, np.random.default_rng(0)), "others stay calm").passed


def test_two_periods_after_the_date_are_enough_to_see_a_step_of_everybody():
    """No line can be drawn through two values. The step between two neighbouring periods can be
    compared with those between all others."""
    y = np.r_[50 + np.random.default_rng(0).normal(0, 0.3, 7), 58.1, 57.9]
    s = GroupSeries(**{k: np.arange(9.0) + d 
                       for k, d in (("center", 0.5), ("start", 0), ("end", 1))},
                    treated=y - 5 * (np.arange(9) >= 7), control=y, n_treated=np.full(9, 6.0),
                    n_control=np.full(9, 54.0))
    sides = who_moved(s, 7.0, "jump", -5.0, np.random.default_rng(0))
    assert sides.story == "both" and sides.others.estimate == pytest.approx(8, abs=1)
    calm = who_moved(replace(s, control=y - 8 * (np.arange(9) >= 7), treated=y), 7.0, "jump", 8.0,
                     np.random.default_rng(0))
    assert calm.story == "group"


def test_others_that_go_the_other_way_are_said_to():
    f = _examined(_states(2.5, -2.5))
    assert f.headline == "A jump in y for state = S00 in 1985, and a drop for the others"
    assert _check(f, "others stay calm").passed is False


def test_a_group_that_stays_what_it_is_does_not_drop():
    f = _examined(_states(0.0, 4.0, noise=0.6, seed=1))
    assert f.headline == "A jump in y for the others in 1985, but not for state = S00"
    assert "and not state = S00" in _check(f, "others stay calm").detail
    assert f.grade != "strong"


@pytest.mark.parametrize("seed", [0, 2, 3, 4])
def test_a_slow_rise_of_the_others_is_no_drop_of_the_group(seed):
    f = _examined(_states(0.0, 0.0, seed=seed, noise=0.5, flat=True,
                          course=lambda u: 6 / (1 + np.exp(-u / 5))))
    assert "drop" not in f.headline and "jump" not in f.headline
    calm = _check(f, "others stay calm")
    assert calm.passed is False and f.grade == "weak"
    if "gradually" in f.headline:  # a climb is told with its first and its last year
        assert f.headline.startswith("Y rises gradually between 19")
        assert f.headline.endswith("and for state = S00 less than for the others")
        assert (
            ", while that of all other rows goes from 5" in f.sentence and "falls" not in f.sentence
        )
    else:
        assert f.headline.startswith("The distance between state = S00 and the others in y changes")
        assert calm.decisive and "may have grown slowly" in calm.detail


def test_good_and_bad_years_of_all_hide_who_moved():
    # only the comparison can show the break, and that is what it is for
    shared = np.random.default_rng(5).normal(0, 3, 30).cumsum()
    f = _examined(_states(5.0, 0.0, seed=2, course=lambda u: shared))
    calm = _check(f, "others stay calm")
    assert "may have grown slowly" not in calm.detail and not calm.decisive
    assert f.effect.estimate == pytest.approx(5.0, abs=1.2)


def _recounted(share: float, seed: int = 0, own: float = 5.0) -> pd.DataFrame:
    """Many states are counted in another way from 1985 on, and S00 changes most."""
    rng = np.random.default_rng(seed)
    y = 50 + rng.normal(0, 0.5, (30, 30)) + rng.normal(0, 2, 30)[:, None]
    after = np.arange(30) >= 15
    moved = rng.permutation(np.arange(1, 30))[:round(share * 29)]
    y[moved] += (rng.choice([-1, 1], moved.size) * rng.uniform(1.5, 3.5, moved.size))[
        :, None
    ] * after
    y[0] -= own * after
    return _long(y)


@pytest.mark.parametrize("own", [5.0, 12.0])  # by more than all others, or by far more
def test_a_date_at_which_many_others_jump_up_and_down_is_no_news_of_one(own):
    f = _examined(_recounted(0.5, own=own))
    calm = _check(f, "others stay calm")
    assert calm.passed is False and calm.decisive and f.grade == "weak"
    assert "of 29 other groups jump at that moment as well, some up and some down" in calm.detail
    assert "counted in another way" in calm.detail
    assert "but not for the others" not in f.headline


def test_groups_that_are_left_out_count_among_those_that_jump():
    """The search compares a group only with those that it has not seen changing. That so many
    others change is the point here, so they are counted all the same."""
    df = _recounted(0.5)
    table, year = build_table(df), df["year"] >= 1985
    moved = [q for q, d in df.groupby("state") if q != "S00" and abs(
        d["y"][year].mean() - d["y"][~year].mean()) > 1.2]
    g = table.beside("state = S00", df["state"].isin(moved[:-2]).to_numpy(), moved[:-2])
    test = next(t for t in run_job(table, Job("did", "year", ("y",), group=g.key, at=1985.0),
                                   np.random.default_rng(0), replicas=199) if t.kind == "jump")
    f = examine(table, replace(test, q_value=0.001), np.random.default_rng(0))
    assert "of 29 other groups jump at that moment" in _check(f, "others stay calm").detail
    assert f.grade == "weak"


def test_few_others_that_jump_are_no_other_way_of_counting():
    f = _examined(_recounted(0.07))
    assert _check(f, "others stay calm").passed
    assert f.headline == "A drop in y for state = S00 in 1985, compared with the others" or (
        f.headline == "A drop in y for state = S00 in 1985, but not for the others")


def test_one_of_thirty_others_with_as_large_a_change_is_one_too_many():
    df = _states(3.0, 0.0, states=31, seed=3)
    late = df["year"] >= 1985
    df.loc[(df["state"] == "S07") & late, "y"] -= 5.0
    f = _examined(df)
    places = _check(f, "placebo groups")
    assert places.passed is False and "p = 0.065" in places.detail
    assert "but not for the others" not in f.headline


@pytest.mark.parametrize("others, words", [
    (0.0, "but not for the others"), (2.0, "more than for the others")])
def test_a_temporary_change_says_what_the_others_did_at_that_time(others, words):
    df = _states(0.0, 0.0, seed=4)
    inside = df["year"].between(1985, 1989)
    df.loc[inside, "y"] += np.where(df["state"][inside] == "S00", 8.0, others)
    table, rng = build_table(df), np.random.default_rng(0)
    test = next(t for t in run_job(table, Job("did", "year", ("y",), group="state = S00",
                                              at=1985.0, end=1990.0), rng, replicas=199)
                if t.kind == "spell")
    f = examine(table, replace(test, q_value=0.001), rng)
    assert f.headline.startswith("A temporary rise in y for state = S00 ")
    assert f.headline.endswith(words)
    assert ("but less" in _check(f, "others stay calm").detail) == (others > 0)
