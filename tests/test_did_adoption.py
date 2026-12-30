"""Reading who took up a policy, and when, from every common way a table records it."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from natex.did.adoption import (
    one_of,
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


def test_dummies_for_years_and_units_are_no_policies():
    """Economists' tables carry one yes/no column per year and per city. Crossed with each
    other they used to make hundreds of invented policies."""
    d = table()
    years = {f"d{y}": (d["year"] == y).astype(int) for y in range(1996, 2009)}
    states = {f"c_{s}": (d["state"] == s).astype(int) for s in d["state"].unique()}
    d = d.drop(columns=["treated", "post"]).assign(**years, **states)
    r = read(d, [c for c in d if c not in ("state", "year")])
    assert [p.name for p in r.policies] == ["law"]
    assert dates_of(r.policies[0], d) == dict.fromkeys(ADOPTERS, 2002.0)
    assert r.roles["d2003"] == "marks the period 2003"
    assert r.roles["c_s05"] == "marks one state: s05"
    assert not (r.everyone or r.groups or r.take_up)


def test_year_dummies_do_not_date_a_fixed_group():
    d = table()
    d["north"], d["coast"] = d["state"].isin(["s02", "s03"]), d["state"].isin(["s03", "s08"])
    d = d.drop(columns=["treated", "post", "law"]).assign(
        **{f"y{y}": d["year"] == y for y in range(1996, 2009)})
    r = read(d, [c for c in d if c not in ("state", "year")])
    assert not (r.policies or r.everyone)
    assert r.groups == ["north", "coast"]


def test_a_flag_for_the_later_of_two_waves_is_still_a_date():
    d = table(years=(1978, 1981), start=1981)
    d["y78"], d["y81"] = d["year"] == 1978, d["year"] == 1981
    for wanted in (["treated", "y81"], ["treated", "y78", "y81"]):
        (p,) = read(d, wanted).policies
        np.testing.assert_array_equal(p.on, d["law"])


def test_what_comes_and_goes_for_everybody_is_not_searched_for_groups():
    """A column for elections, or for winter, is the same in every state."""
    d = table()
    d["election"] = (d["year"] % 4 == 0).astype(int)
    r = read(d, ["election"])
    assert not (r.policies or r.take_up)
    assert r.roles["election"] == "comes and goes for everybody: nobody to compare with"


def test_a_programme_for_one_group_counts_while_it_runs():
    d = table()
    d["active"] = d["year"].between(2002, 2004).astype(int)
    (p,) = read(d, ["treated", "active"]).policies
    assert dates_of(p, d) == dict.fromkeys(ADOPTERS, 2002.0)
    assert np.isnan(p.on[(d["treated"] == 1) & (d["year"] > 2004)]).all()


def test_lags_leads_and_changes_of_a_policy_are_not_further_policies():
    d = table()
    d.loc[d["state"].eq("s04"), "law"] = (d["year"] >= 2004)[d["state"].eq("s04")].astype(int)
    by = d.groupby("state")["law"]
    d["law_1"], d["law_lead"], d["claw"] = by.shift(1), by.shift(-1), by.diff()
    d["d_reform"], d["reform"] = d["claw"], d["law"]  # the same start under another name
    for wanted in (["law", "law_1", "law_lead", "claw"], ["claw", "law_lead", "law_1", "law"]):
        r = read(d, wanted)
        assert [p.name for p in r.policies] == ["law"]
        assert dates_of(r.policies[0], d) == {"s01": 2002.0, "s04": 2004.0, "s07": 2002.0}
        assert np.isfinite(r.policies[0].on).all()
        assert set(r.roles) == set(wanted)
        assert r.policies[0].together == ()
    r = read(d, ["law", "reform", "d_reform"])
    assert [(p.name, p.together) for p in r.policies] == [("law", ("reform",))]
    assert r.roles["d_reform"] == "repeats reform"


def test_two_laws_in_the_same_states_stay_two_when_their_dates_differ():
    d = table()
    d["ban"] = d["treated"] * (d["year"] >= 2005)
    assert [p.name for p in read(d, ["law", "ban"]).policies] == ["law", "ban"]


def test_a_law_in_force_for_part_of_its_first_year():
    """0.25 for a law that starts in October: common in tables of state laws."""
    d = table()
    starts = {"s01": 2001.75, "s04": 2004.5, "s07": 1999.0}
    d["law"] = (d["year"] + 1 - d["state"].map(starts)).clip(0, 1).fillna(0.0)
    rng = np.random.default_rng(0)
    d["share_urban"] = rng.integers(0, 5, len(d)) / 4  # touches 0 and 1 as well: measured
    r = read(d, [], numbers=["law", "share_urban"])
    (p,) = r.policies
    assert dates_of(p, d) == {"s01": 2002.0, "s04": 2005.0, "s07": 1999.0}
    part = ~d["law"].isin([0.0, 1.0])
    assert part.sum() == 2 and np.isnan(p.on[part]).all() and np.isfinite(p.on[~part]).all()


def test_a_law_that_ends_during_a_year_counts_until_the_year_before():
    d = table()
    d["law"] = d["law"].astype(float).where(d["year"] < 2006, 0.0)
    d.loc[(d["state"] == "s01") & (d["year"] == 2005), "law"] = 0.5
    d.loc[(d["state"] == "s04") & (d["year"] == 2006), "law"] = 0.25
    d.loc[(d["state"] == "s07") & (d["year"] == 2006), "law"] = 0.75
    (p,) = read(d, [], numbers=["law"]).policies
    assert dates_of(p, d) == dict.fromkeys(ADOPTERS, 2002.0)
    last = {s: d["year"][(d["state"] == s) & (p.on == 1)].max() for s in ADOPTERS}
    assert last == {"s01": 2004, "s04": 2005, "s07": 2005}
    treated = d["state"].isin(ADOPTERS) & (d["year"] > 2005)
    assert np.isnan(p.on[treated]).all()


def test_a_law_by_parts_of_years_that_comes_and_goes_is_neither_policy_nor_outcome():
    """An older blood-alcohol limit is replaced by a stricter one: in most states it ends, in
    some it had to start first. No single start or end describes it."""
    d = table()
    starts = d["state"].map({f"s{i:02d}": s for i, s in enumerate(
        [0, 0, 0, 0, 0, 1996.5, 1998.25, 1997, 1999.75, 1996, 2100, 2100])})
    ends = d["state"].map({f"s{i:02d}": s for i, s in enumerate(
        [2001.5, 2003, 2100, 2100, 2004.25, 2003.75, 2006, 2002, 2100, 2001.5, 0, 0])})
    whole = d["year"] + 1
    d["limit10"] = ((np.minimum(whole, ends) - np.maximum(d["year"], starts)).clip(0, 1))
    r = read(d, [], numbers=["limit10"])
    assert not (r.policies or r.take_up)
    assert r.roles["limit10"] == "a law by parts of years that starts and ends more than once"


def test_columns_of_which_one_is_always_true_answer_one_question():
    """Region and industry, each spread over yes/no columns: whoever moves to one region leaves
    another. A union card or a law says nothing about either."""
    rng = np.random.default_rng(0)
    region, job = rng.integers(0, 3, 400), rng.integers(0, 4, 400)
    flags = {f"r{i}": (region == i).astype(float) for i in range(3)}
    flags |= {f"j{i}": (job == i).astype(float) for i in range(4)}
    flags |= {"union": rng.integers(0, 2, 400).astype(float),
              "urban": np.where(region == 0, 0.0, rng.integers(0, 2, 400))}  # never with r0
    order = sorted(flags, key=lambda c: c[::-1])  # as in tables sorted by name
    found = one_of({c: flags[c] for c in order})
    assert found == {**{f"r{i}": {f"r{j}" for j in range(3)} - {f"r{i}"} for i in range(3)},
                     **{f"j{i}": {f"j{j}" for j in range(4)} - {f"j{i}"} for i in range(4)}}


def test_the_left_out_category_does_not_hide_that_columns_exclude_each_other():
    """Regressions need one region less. The other three still never occur together, which
    unrelated columns of this size would do dozens of times. A ban and what it ends are only
    two such columns: that is an effect, not a definition."""
    rng = np.random.default_rng(1)
    region = rng.integers(0, 4, 400)
    flags = {name: (region == i).astype(float) for i, name in enumerate(("south", "west", "north"))}
    ban = rng.integers(0, 2, 400).astype(float)
    flags |= {"ban": ban, "smoking": np.where(ban == 1, 0.0, rng.integers(0, 2, 400))}
    regions = {"south": {"west", "north"}, "west": {"south", "north"}, "north": {"south", "west"}}
    assert one_of(flags) == regions
    for name in ("south", "west", "north"):
        flags[name][:100] = np.nan  # a quarter of the people did not say where they live
    flags["ban"][200:220] = np.nan
    assert one_of(flags) == regions
    flags["south"][:300] = np.nan  # hardly anybody did: no reason to believe anything
    assert "south" not in one_of(flags)


def test_months_are_neither_groups_nor_policies():
    """One state by month, eight years, two laws for everybody: "higher in August since the
    law" is no comparison of treated and untreated."""
    names = ["feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
    d = pd.DataFrame({"year": np.repeat(np.arange(1981, 1989), 12), "m": np.tile(range(12), 8)})
    for i, name in enumerate(names, start=1):
        d[name] = (d["m"] == i).astype(int)
    d["beltlaw"] = (d["year"] >= 1986).astype(int)
    d["spdlaw"] = (d["year"] + d["m"] / 12 >= 1987 + 4 / 12).astype(int)
    r = read(d, [*names, "beltlaw", "spdlaw"], units=[*names, "beltlaw", "spdlaw"])
    assert not (r.policies or r.groups) and list(r.everyone) == ["beltlaw"]
    assert r.roles["aug"] == "marks a month or a day of the week"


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


@pytest.mark.parametrize("dtype", [int, float, bool, "Int64", "boolean"])
def test_the_storage_type_of_a_policy_column_does_not_matter(dtype):
    """A yes/no column with one empty cell is stored as decimals; the table stays untouched."""
    d = table()
    d["law"] = d["law"].astype(dtype)
    before = d["law"].copy()
    (p,) = read(d, ["law"]).policies
    assert dates_of(p, d) == dict.fromkeys(ADOPTERS, 2002.0)
    pd.testing.assert_series_equal(d["law"], before)


def test_a_unit_with_the_policy_from_the_start_is_left_out_and_counted():
    d = table()
    d.loc[d["state"] == "s11", "law"] = 1
    (p,) = read(d, ["law"]).policies
    assert p.left_out == 1
    assert np.isnan(p.on[d["state"] == "s11"]).all()
    assert dates_of(p, d) == dict.fromkeys(ADOPTERS, 2002.0)


@pytest.mark.parametrize("adopters", [("s01",), ADOPTERS])
@pytest.mark.parametrize("state, year", [("s09", 1998), ("s09", 2004), ("s01", 2004), ("s01", 1999)])
@pytest.mark.parametrize("ends", [False, True])
def test_a_single_wrong_cell_neither_hides_nor_invents_an_adopter(adopters, state, year, ends):
    """A 1 typed into the wrong row used to count as an adoption, a 0 as going on and off."""
    d = table()
    d["law"] *= d["state"].isin(adopters)
    if ends:
        d["law"] = 1 - d["law"]
    wrong = (d["state"] == state) & (d["year"] == year)
    d.loc[wrong, "law"] = 1 - d.loc[wrong, "law"]
    (p,) = read(d, ["law"]).policies
    assert p.name == ("end of law" if ends else "law")
    assert dates_of(p, d) == dict.fromkeys(adopters, 2002.0)
    assert (p.left_out, p.slips) == (0, 1)
    assert np.isnan(p.on[wrong]).all() and np.isfinite(p.on[~wrong]).all()


@pytest.mark.parametrize("ends", [False, True])
def test_a_wrong_first_cell_costs_one_unit_and_not_the_design(ends):
    d = table()
    d["law"] *= d["state"] == "s01"
    d.loc[(d["state"] == "s09") & (d["year"] == 1995), "law"] = 1  # from the start, then gone
    if ends:
        d["law"] = 1 - d["law"]
    (p,) = read(d, ["law"]).policies
    assert dates_of(p, d) == {"s01": 2002.0} and p.left_out == 1


def test_wrong_cells_in_a_group_or_an_after_column():
    d = table()
    d.loc[(d["state"] == "s01") & (d["year"] == 2004), "treated"] = 0
    d.loc[(d["state"] == "s09") & (d["year"] == 1998), "post"] = 1
    (p,) = read(d, ["treated", "post"]).policies
    assert p.name == "treated (2002)" and dates_of(p, d) == dict.fromkeys(ADOPTERS, 2002.0)


def test_one_wrong_cell_is_forgiven_in_a_small_table_too():
    d = table(n_units=5, years=range(1998, 2006))
    d.loc[(d["state"] == "s03") & (d["year"] == 2000), ["post", "law"]] = 1
    assert read(d, ["post"]).everyone == {"post": 2002.0}
    (p,) = read(d, ["law"]).policies
    assert p.slips == 1 and dates_of(p, d) == {"s01": 2002.0, "s04": 2002.0}


def test_an_event_that_lasts_one_period_is_no_slip_when_it_is_all_there_is():
    d = table()
    d["flood"] = ((d["state"] == "s04") & (d["year"] == 2003)).astype(int)
    (p,) = read(d, ["flood"]).policies
    assert dates_of(p, d) == {"s04": 2003.0} and p.slips == 0


def test_a_column_that_goes_on_and_off_is_not_tidied_into_a_policy():
    d = table()
    d["festival"] = ((d["year"] + d["state"].str[1:].astype(int)) % 3 == 0).astype(int)
    r = read(d, ["festival"])
    assert r.policies == [] and r.take_up == ["festival"]


def test_people_in_a_state_are_not_separate_experiments():
    """Interviews of new people every year: the law belongs to the state, not to them."""
    d = pd.concat([table()] * 5, ignore_index=True)
    d["person"] = [f"p{i}" for i in range(len(d))]
    d["female"] = np.arange(len(d)) % 5 % 2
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
