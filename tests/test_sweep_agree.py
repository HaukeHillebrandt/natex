"""Luck picks a place for every column by itself, so two that break at one place are no luck.

In a table of deaths by age, all deaths, those in cars and suicides jump on the 21st birthday. One
of them alone is just clear enough among all ages and columns (q = 0.025). Of breaks that are only
so clear, more than half were luck or faults of the table: 7 of 13 in made-up tables, and all five
from Epoch's tables that independent checkers looked at."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from natex.sweep.agree import second_column, shared
from natex.sweep.columns import build_table
from natex.sweep.designs import Test as Asked
from natex.sweep.findings import Check, after_search, grade_of
from natex.sweep.runner import _ask_at, sweep


def _break(target, q, at=21.0, kind="jump", **more):
    return Asked(design="rd", running="age", target=target, kind=kind, group=None, unit=None,
                 cutoff=at, cutoff_ci=(at, at), gap=(at - 0.1, at), gain=9.0, p_value=q / 10,
                 p_sharp=q / 10, rho=0.0, df=3, n=48, n_left=24, n_right=24, label=None, reason="",
                 q_value=q, **more)


def _deaths(seed=0, *, cars=0.0, suicides=0.0, common=0.0, n=48):
    """Deaths by age: the scatter of cars shows up in the other column by the part ``common``."""
    rng, age = np.random.default_rng(seed), np.linspace(19, 23, n, endpoint=False)
    first = rng.normal(0, 1, n) + cars * (age >= 21)
    return pd.DataFrame({"age": age, "cars": 30 + np.sin(age) + first, "suicides": 11 + age / 9 +
                         common * first + rng.normal(0, 1, n) + suicides * (age >= 21)})


def test_what_two_columns_share_is_read_off_neighbours():
    rng, x = np.random.default_rng(0), np.linspace(0, 1, 400)
    noise = rng.normal(0, 1, 400)
    a = noise + 9 * np.sin(4 * x) + 20 * (x >= 0.5)
    b = 0.4 * noise + rng.normal(0, 0.3, 400) - 30 * x**2 - 50 * (x >= 0.5)
    assert shared(x, a, b, 0.5) == pytest.approx(0.4, abs=0.05)  # no curve counts, and no jump
    several = np.repeat(x[::4], 4)  # many people of one age
    assert shared(several, a, b, several[200]) == pytest.approx(0.4, abs=0.2)
    assert np.isnan(shared(x[:10], a[:10], b[:10], x[5]))
    assert np.isnan(shared(x, np.zeros(400), b, 0.5))


@pytest.mark.parametrize("seed", range(3))
def test_two_columns_without_a_common_scatter(seed):
    def found(df, *members, enough=6):
        table = build_table(df)
        return second_column(table, members or (_break("cars", 0.03), _break("suicides", 0.04)),
                             lambda t, o: _ask_at(t, o, np.random.default_rng(0), 199), enough,
                             0.01)

    both = _deaths(seed, cars=4, suicides=4)
    a, b, p = found(both)
    assert (a, b) == ("cars", "suicides") and p < 0.05
    assert found(both, _break("cars", 0.03)) is None  # one alone
    assert found(both, _break("cars", 0.03), replace(_break("suicides", 0.9), q_value=0.9)) is None
    assert found(_deaths(seed, cars=4)) is None  # nothing happens in the other one
    # a part of it, or the same number told twice, jumps only as far as the first one does
    assert found(_deaths(seed, cars=4, common=1.0)) is None


@pytest.mark.parametrize("what", ["notes", "names"])
def test_who_fills_in_the_table_says_nothing_about_the_world(what):
    """Two columns of notes that begin at one place, or two that say "unknown" there, are no luck:
    somebody worked on the table. That is no reason to believe a third column."""
    df, rng = _deaths(0), np.random.default_rng(1)
    late = df.age >= 21
    for k in ("first", "second"):
        seen = rng.random(len(df)) < np.where(late, 0.95, 0.15)
        df[k] = np.where(
            seen, rng.choice(["a", "b"], len(df)), None if what == "notes" else "unknown"
        )
    table = build_table(df)
    keys = [
        f"{k} is reported" if what == "notes" else f"{k} = unknown" for k in ("first", "second")
    ]
    assert all(k in table for k in keys)
    two = [_break(k, q) for k, q in zip(keys, (0.001, 0.03))]
    assert second_column(table, two, lambda t, o: _ask_at(t, o, np.random.default_rng(0), 199),
                         4, 0.01) is None


def test_a_place_that_was_only_found_needs_more():
    fine = [Check(k, True, "") for k in ("sharp", "window", "held-out halves", "clear size")]
    found, named = (after_search(_break("cars", 0.03), known) for known in (False, True))
    assert found.passed is named.passed is None
    assert grade_of([*fine, found], comparison=True) == "weak"
    assert grade_of([*fine, named], comparison=True) == "moderate"
    for known in (False, True):
        assert grade_of([*fine, after_search(_break("cars", 0.005), known)], True) == "strong"
    policy = after_search(replace(_break("cars", 0.03), design="policy"))  # a law that exists
    assert grade_of([*fine, policy], comparison=True) == "moderate"


def test_an_odd_month_has_a_measure_of_its_own():
    """Its p-value allows for months that lie far outside by nature, and is never very small."""
    for kind, known, decisive in (("spell", False, False), ("jump", False, True),
                                  ("jump", True, False)):
        check = after_search(replace(_break("sold", 0.012, kind=kind), design="its"), known)
        assert (check.passed, check.decisive) == (None, decisive)


@pytest.mark.parametrize("seed", [5, 18])
def test_two_jumps_at_one_age_are_told_and_one_of_them_may_be_luck(seed):
    df = _deaths(seed, cars=2.6, suicides=2.6)
    (alone,), (both,) = (sweep(d, rng=np.random.default_rng(0)).findings
                         for d in (df.drop(columns="suicides"), df))
    assert alone.headline == both.headline == "A jump in cars at age = 21"
    assert (alone.grade, both.grade) == ("weak", "moderate")
    luck = [next(c for c in f.checks if c.name == "clear after the search") for f in (alone, both)]
    assert luck[0].passed is None and luck[1].passed
    assert "cars and suicides both change at this point" in luck[1].detail
