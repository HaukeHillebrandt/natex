"""Reading who took up a policy, and when, from every common way a table records it."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from natex.did.adoption import (
    periods_of,
    read_policies,
    show_time,
    smallest_p,
    unit_changes,
    unit_columns,
)

ADOPTERS = ("s01", "s04", "s07")


def table(n_units: int = 12, years=range(1995, 2009), start: int = 2002) -> pd.DataFrame:
    """Three of twelve states get a law in 2002; every way to write that down."""
    d = pd.DataFrame([(f"s{i:02d}", y) for i in range(n_units) for y in years],
                     columns=["state", "year"])
    d["treated"] = d["state"].isin(ADOPTERS).astype(int)
    d["post"] = (d["year"] >= start).astype(int)
    d["law"] = d["treated"] * d["post"]
    return d


def read(d: pd.DataFrame, wanted, units=("state",), time="year", **options):
    t = periods_of(d[time].to_numpy(dtype=float))
    return read_policies(d, t, unit_columns(d, t, list(units)), wanted, flags=wanted, **options)


def dates_of(policy, d: pd.DataFrame, time="year") -> dict:
    ids, names = pd.factorize(d[policy.unit])
    dates = policy.dates(ids, d[time].to_numpy(dtype=float))
    return {names[i]: t for i, t in dates.items() if np.isfinite(t)}


def test_a_law_that_switches_on_names_its_adopters_and_their_date():
    d = table()
    r = read(d, ["law"])
    (p,) = r.policies
    assert (p.name, p.unit, p.left_out) == ("law", "state", 0)
    assert dates_of(p, d) == dict.fromkeys(ADOPTERS, 2002.0)
    np.testing.assert_array_equal(p.on, d["law"])


@pytest.mark.parametrize("wanted, name", [
    (["treated", "post", "law"], "law"),  # a policy column explains the date: no second policy
    (["treated", "post"], "treated (2002)"),  # who and when in two columns
])
def test_treated_and_post_make_one_policy(wanted, name):
    d = table()
    r = read(d, wanted)
    assert [p.name for p in r.policies] == [name]
    np.testing.assert_array_equal(r.policies[0].on, d["law"])


def test_a_fixed_group_alone_says_who_but_not_when():
    r = read(table(), ["treated"])
    assert r.policies == [] and r.groups == ["treated"]


def test_a_change_for_everybody_has_no_comparison_group():
    r = read(table(), ["post"])
    assert r.policies == [] and r.everyone == {"post": 2002.0}
    assert "nobody to compare with" in r.roles["post"]


def test_two_waves_and_a_group_are_a_policy():
    d = table(years=(1992, 1993), start=1993)
    r = read(d, ["treated"])
    assert [p.name for p in r.policies] == ["treated (1993)"]
    np.testing.assert_array_equal(r.policies[0].on, d["law"])


def test_an_exemption_that_ends_is_a_policy_that_starts():
    d = table()
    r = read(d.assign(exempt=1 - d["law"]), ["exempt"])
    assert [p.name for p in r.policies] == ["end of exempt"]
    np.testing.assert_array_equal(r.policies[0].on, d["law"])


def test_a_repealed_law_counts_until_its_repeal():
    d = table()
    d.loc[d["year"] >= 2006, "law"] = 0
    (p,) = read(d, ["law"]).policies
    gone = d["state"].isin(ADOPTERS) & (d["year"] >= 2006)
    assert np.isnan(p.on[gone]).all() and np.isfinite(p.on[~gone]).all()


def test_a_unit_with_the_policy_from_the_start_is_left_out_and_counted():
    d = table()
    d.loc[d["state"] == "s11", "law"] = 1
    (p,) = read(d, ["law"]).policies
    assert p.left_out == 1
    assert np.isnan(p.on[d["state"] == "s11"]).all()
    assert dates_of(p, d) == dict.fromkeys(ADOPTERS, 2002.0)


def test_people_in_a_state_are_not_separate_experiments():
    """Interviews of new people every year: the law belongs to the state, not to them."""
    d = pd.concat([table()] * 5, ignore_index=True)
    d["person"] = [f"p{i}" for i in range(len(d))]
    d["female"] = np.arange(len(d)) % 7 % 2
    r = read(d, ["law", "female"], units=("person", "state"))
    assert [(p.name, p.unit) for p in r.policies] == [("law", "state")]
    assert r.take_up == ["female"]


def test_the_period_of_the_switch_may_be_mixed():
    d = pd.concat([table()] * 6, ignore_index=True)
    first_year = d["state"].isin(ADOPTERS) & (d["year"] == 2002)
    d.loc[first_year, "law"] = np.arange(first_year.sum()) % 2
    (p,) = read(d, ["law"]).policies
    assert np.isnan(p.on[first_year]).all()
    assert set(dates_of(p, d).values()) == {2003.0}


@pytest.mark.parametrize("adopters", [ADOPTERS, tuple(f"s{i:02d}" for i in range(8))])
def test_a_rule_set_number_that_steps_is_a_policy_and_a_measured_one_is_not(adopters):
    d = table()
    law = d["state"].isin(adopters) * d["post"]
    d["min_wage"] = 5 + 0.1 * (d["year"] - 1995) + 2.5 * law  # indexed everywhere, raised in some
    d["income"] = 30 + 0.4 * d["year"] + 3 * law + np.random.default_rng(0).normal(size=len(d))
    r = read(d, [], numbers=["min_wage", "income"])
    assert [p.name for p in r.policies] == ["higher min_wage"]
    np.testing.assert_array_equal(r.policies[0].on, law)


def test_a_policy_that_follows_a_two_valued_column_says_so():
    """Shops in New Jersey and Pennsylvania: 45 shops, but in truth two states."""
    d = pd.DataFrame([(f"shop{i:02d}", "NJ" if i < 9 else "PA", w)
                      for i in range(30) for w in (1992, 1993)], columns=["shop", "state", "year"])
    d["law"] = ((d["state"] == "NJ") & (d["year"] == 1993)).astype(int)
    (p,) = read(d, ["law"], units=("shop", "state")).policies
    assert (p.unit, p.follows) == ("shop", "state")


def test_the_smallest_reachable_p_value_counts_the_possible_assignments():
    def p(first):
        return smallest_p(pd.Series(first))
    assert p([2000, *[np.inf] * 9]) == pytest.approx(1 / 10)
    assert p([2000, 2000, *[np.inf] * 8]) == pytest.approx(1 / 45)


def test_unit_changes_are_net_of_what_happened_to_everybody():
    periods = np.arange(8.0)
    Y = np.arange(5.0)[:, None] * 10 + periods**2  # levels differ, a common curve
    Y[0, 4:] += 2.0
    Y[3, 2] = np.nan
    first = np.array([4.0, *[np.inf] * 4])
    np.testing.assert_allclose(unit_changes(Y, first, periods), [2, 0, 0, 0, 0], atol=1e-9)


def test_times_are_shown_and_grouped_the_way_people_write_them():
    assert show_time(2005.0) == "2005"
    assert show_time(2005 + 2.5 / 12) == "Mar 2005"
    days = 2000 + np.arange(0, 4 * 365) / 365.25
    months = np.unique(periods_of(days))
    assert 48 <= months.size <= 49
