"""Reading who took up a policy, and when, from every common way a table records it."""

from __future__ import annotations

import calendar

import numpy as np
import pandas as pd
import pytest

from natex.data.parse import dates_to_decimal_years
from natex.did.adoption import (
    group_name,
    made_for_regressions,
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


def test_dummies_for_a_region_in_one_year_are_no_policies():
    """Regional shocks are often taken out with one yes/no column per region and year. Read as
    policies, each of them was a programme that ran for a single year."""
    d = table().drop(columns=["treated", "post"])
    north = d["state"].isin(["s02", "s03", "s04", "s05"])
    for y in range(1995, 2009):
        d[f"r{y}1"] = (north & (d["year"] == y)).astype(int)
        d[f"r{y}2"] = (~north & (d["year"] == y)).astype(int)
    d["flood"] = (north & (d["year"] == 1998)).astype(int)  # the same cells as r19981
    d["strike"] = (d["state"].isin(["s08", "s09"]) & (d["year"] == 2003)).astype(int)
    d = d[~((d["state"] == "s03") & (d["year"] == 1999))]  # not every state is there every year
    r = read(d, [c for c in d if c not in ("state", "year")])
    assert [p.name for p in r.policies] == ["law", "strike"]
    assert r.roles["r20031"] == "marks 2003 in some state values, one of a set"
    assert not (r.take_up or r.groups or r.everyone)


def test_the_columns_of_an_event_study_are_no_policies():
    """lead2, lead1, lag0, lag1: a column for every year before and after the law. In one state
    the law started a year late, so the leads and lags fit each other better than the law."""
    d = table()
    since = d["year"] - d["state"].map({"s01": 2001, "s04": 2003, "s07": 2004, "s09": 2001})
    d = d.drop(columns=["treated", "post"])
    d["law"] = (since >= 1 + (d["state"] == "s09")).astype(int)
    marks = {f"lead{k}": since == -k for k in range(1, 7)} | {
        f"lag{k}": since == k for k in range(4)} | {"lag4plus": since >= 4}
    d = d.assign(**{c: x.astype(int) for c, x in marks.items()})
    d["ban"] = (d["state"].isin(["s01", "s02", "s03"]) & (d["year"] >= 2003)).astype(int)
    r = read(d, [c for c in d if c not in ("state", "year")])
    assert [p.name for p in r.policies] == ["law", "ban"] and not r.take_up
    assert {r.roles[c] for c in marks} == {"marks a time before or after law starts, one of a set"}


def test_year_dummies_do_not_date_a_fixed_group():
    d = table()
    d["north"], d["coast"] = d["state"].isin(["s02", "s03"]), d["state"].isin(["s03", "s08"])
    d = d.drop(columns=["treated", "post", "law"]).assign(
        **{f"y{y}": d["year"] == y for y in range(1996, 2009)})
    r = read(d, [c for c in d if c not in ("state", "year")])
    assert not (r.policies or r.everyone)
    assert r.groups == ["north", "coast"]


def test_year_dummies_are_known_in_a_table_of_months():
    months = dates_to_decimal_years(pd.Series(pd.date_range("2001-01-01", periods=48, freq="MS")))
    d = table(years=months, start=2003.4).drop(columns=["treated", "post"])
    d["north"] = d["state"].isin(["s02", "s03"])
    d = d.assign(**{f"y{y}": np.floor(d["year"]) == y for y in (2002, 2003, 2004)})
    r = read(d, [c for c in d if c not in ("state", "year")])
    assert [p.name for p in r.policies] == ["law"] and not r.everyone
    assert r.roles["y2003"] == "marks the period 2003"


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
    assert np.isnan(p.on[(d["treated"] == 1) & (d["year"] > 2004)]).all() and p.ended == 3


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


def test_a_yes_no_column_is_read_once_even_if_it_also_counts_as_a_measurement():
    """"occupation = 4" is a possible treatment and a possible outcome; it was scanned twice."""
    d = table()
    d["south"] = d["state"].isin(["s02", "s03"]).astype(int)
    d["job"] = np.random.default_rng(0).integers(0, 2, len(d))
    r = read(d, ["south", "job"], numbers=["south", "job"])
    assert r.groups == ["south"] and r.take_up == ["job"]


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


def test_year_dummies_do_not_turn_an_effect_into_a_definition():
    """The law ends all closures, and none happened in 1996. Together with the dummy for 1996
    these are three columns that never occur together, but only the dummy is made up."""
    d = table(n_units=40)
    d["law"] = (d["state"].str[1:].astype(int).lt(10) & (d["year"] >= 2002)).astype(int)
    luck = np.random.default_rng(0).random(len(d))
    d["closed"] = ((luck < 0.3) & (d["law"] == 0) & (d["year"] != 1996)).astype(int)
    d = d.drop(columns=["treated", "post"]).assign(
        **{f"y{y}": (d["year"] == y).astype(int) for y in range(1996, 2009)})
    r = read(d, [c for c in d if c not in ("state", "year")])
    assert [p.name for p in r.policies] == ["law"] and r.one_of == {}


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
    assert not (r.policies or r.groups) and r.everyone == {"beltlaw": 1986.0, "spdlaw": 1988.0}
    assert r.roles["aug"] == "marks a month or a day of the week"
    assert r.roles["spdlaw"] == ("changes for everybody in 1988, the first full period: "
                                 "nobody to compare with")


@pytest.mark.parametrize("people", [1, 40])
@pytest.mark.parametrize("column", ["month", "weekends"])
def test_a_law_for_everybody_in_the_middle_of_a_year_is_not_decided_by_months(column, people):
    """In 1987 it holds from July on, so months with and without it stand side by side. But all
    twelve have it a year later: the date decided. The same goes for the days off in a month."""
    d = pd.DataFrame({"year": np.repeat(np.arange(1981, 1990), 12), "month": np.tile(
        np.arange(1, 13), 9)}).loc[lambda d: d.index.repeat(people)].reset_index(drop=True)
    d["weekends"] = 12 + (5 * d["year"] + 3 * d["month"]) % 4
    d["law"] = (d["year"] + d["month"] / 12 > 1987.5).astype(int)
    d["name"] = d["month"].map(dict(enumerate(calendar.month_name)))
    for role in ({"units": [column]}, {"units": [], "levels": [column]}, {"units": ["name"]}):
        r = read(d, ["law"], **role)
        assert not (r.policies or r.take_up) and r.everyone == {"law": 1988.0}


def test_two_waves_of_adoption_that_reach_every_state_are_still_a_policy():
    """Half of the states a year after the other half: for one year there is a comparison."""
    d = table()
    d["law"] = (d["year"] >= 2002 + d["state"].isin(ADOPTERS)).astype(int)
    (p,) = read(d, ["law"]).policies
    assert set(dates_of(p, d).values()) == {2002.0, 2003.0} and len(dates_of(p, d)) == 12


def test_the_year_times_a_number_is_no_policy_set_by_that_number():
    """Regressions carry columns such as "education in 1984, else 0"."""
    d = in_ten_ages(table())
    rng = np.random.default_rng(0)
    d["educ"] = rng.integers(0, 18, len(d))
    d["later"] = d["educ"] * (d["year"] >= 2004)
    d["wage"] = np.where(d["fips"].isin([4, 13, 22]) & (d["year"] >= 2002), 7.0 + d["fips"] / 10, 5)
    t = d["year"].to_numpy(dtype=float)
    r = read_policies(d, t, [], [], numbers=["later", "wage"], levels=["educ", "fips"])
    assert [(p.name, p.unit) for p in r.policies] == [("higher wage", "fips")]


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
    assert p.ended == 3


def test_a_law_that_is_not_recorded_any_more_has_not_ended():
    d = table()
    d.loc[d["year"] >= 2006, "law"] = np.nan
    (p,) = read(d, ["law"]).policies
    assert dates_of(p, d) == dict.fromkeys(ADOPTERS, 2002.0) and p.ended == 0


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
@pytest.mark.parametrize("state, year", [
    ("s09", 1998), ("s09", 2004), ("s01", 2004), ("s01", 1999)])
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


def in_ten_ages(d: pd.DataFrame) -> pd.DataFrame:
    """Ten cells per state and year, followed over time; the state is also given as a number."""
    d = d.merge(pd.DataFrame({"age": range(15, 65, 5)}), how="cross")
    d["fips"] = 3 * d["state"].str[1:].astype(int) + 1
    d["cell"] = d["state"] + "-" + d["age"].astype(str)
    return d


@pytest.mark.parametrize("columns", [["cell"], ["cell", "state"], []])
def test_a_state_law_is_decided_by_states_even_if_states_are_numbers(columns):
    """120 cells of twelve states are twelve chances for a law, whether the states have names
    or codes, and whether or not anything in the table is followed over time."""
    d = in_ten_ages(table())
    r = read(d, ["law"], units=columns, levels=["age", "fips"])
    (p,) = r.policies
    assert p.unit == ("state" if "state" in columns else "fips")
    assert len(dates_of(p, d)) == 3 and set(dates_of(p, d).values()) == {2002.0}
    assert "3 of 12 values" in r.roles["law"] and p.shared is None


def test_a_treated_group_of_numbered_states_and_a_date():
    d = in_ten_ages(table())
    r = read(d, ["treated", "post"], units=[], levels=["age", "fips"])
    (p,) = r.policies
    assert (p.name, p.unit) == ("treated (2002)", "fips")
    np.testing.assert_array_equal(p.on, d["law"])


def test_a_group_cut_out_of_a_quantity_is_no_treated_group():
    """Interviews with new people every year. "Part-time" is fixed for given hours, as a law is
    for a given state, but hours are measured, and may be the outcome. A column that is called
    treated counts even if the treated states come first in the list."""
    d = in_ten_ages(table())
    d["hours"] = np.random.default_rng(0).integers(10, 60, len(d))
    d["parttime"] = (d["hours"] < 30).astype(int)
    r = read(d, ["parttime", "post"], units=[], levels=["hours", "fips"])
    assert not r.policies and r.take_up == ["parttime"] and r.everyone == {"post": 2002.0}
    d["treated"] = (d["fips"] < 10).astype(int)
    (p,) = read(d, ["treated", "post"], units=[], levels=["hours", "fips"]).policies
    assert (p.name, p.unit) == ("treated (2002)", "fips") and len(dates_of(p, d)) == 3


@pytest.mark.parametrize("form", ["text", "zero", "missing", "later", "first"])
def test_a_column_that_only_repeats_the_dates_is_no_unit(form):
    """The year of adoption splits forty states into a few groups. The law is the same within
    each of them, but by construction, not because so few groups decided."""
    d = table(n_units=40)
    number = d["state"].str[1:].astype(int)
    first = number.map(lambda i: [2000, 2003, 2006][i % 3] if i < 15 else 0)
    d["law"] = ((first > 0) & (d["year"] >= first)).astype(int)
    d["cohort"] = {
        "text": first.map(lambda y: str(y) if y else "never"),
        "zero": first,
        "missing": first.where(first > 0) + (number == 0),  # empty: never; one date is wrong
        "later": first.where(first > 0, 2015 + number % 3),  # everybody will have it one day
        "first": first.where(first != 2006, 2030).where(first != 2003, 2020)}[form]  # so far, one
    if form == "first":
        d["law"] = ((first == 2000) & (d["year"] >= 2000)).astype(int)
    named = ["state", "cohort"] if form == "text" else ["state"]
    (p,) = read(d, ["law"], units=named, levels=["cohort"]).policies
    assert p.unit == "state" and p.shared is None
    assert len(dates_of(p, d)) == (5 if form == "first" else 15)


@pytest.mark.parametrize("others", [0, 3, 80])
def test_a_firm_alone_in_its_industry_does_not_make_an_industry_policy(others):
    """Two treated firms: one is its industry, the other has colleagues without the policy. Read
    by industry, the second one would count as untreated."""
    d = pd.DataFrame([(f"f{i:03d}", y) for i in range(120) for y in range(2000, 2012)],
                     columns=["firm", "year"])
    number = d["firm"].str[1:].astype(int)
    d["industry"] = "ind" + (np.where(number == 0, 99, np.where(
        number <= 1 + others, 98, number % 12))).astype(str)
    d["law"] = ((number <= 1) & (d["year"] >= 2006)).astype(int)
    (p,) = read(d, ["law"], units=["industry", "firm"]).policies
    if others:
        assert (p.unit, dates_of(p, d)) == ("firm", {"f000": 2006.0, "f001": 2006.0})
    else:  # both industries are treated as a whole, but no two firms ever changed together
        assert p.unit == "firm"


@pytest.mark.parametrize("marked", [True, False])
def test_a_law_for_the_young_only_is_still_decided_by_states(marked):
    """In every state the law covers two age groups, from that state's own year on. If a column
    says who is young, "the young of a state" are the unit. If not, those with the law and the
    rest of the state are: forty cells share twenty decisions."""
    d = in_ten_ages(table(n_units=30))
    d["young"] = (d["age"] <= 20).astype(int)
    start = d["fips"].map(lambda c: 1999 + c % 5 if c < 61 else 9999)
    d["law"] = d["young"] * (d["year"] >= start)
    t = d["year"].to_numpy(dtype=float)
    r = read_policies(d, t, ["cell"], ["law"], flags=["law", *["young"] * marked],
                      levels=["age", "fips"])
    (p,) = r.policies
    if marked:
        assert (p.unit, p.shared) == ("fips and young", None)
        assert "20 of 60 values" in r.roles["law"]
        d = d.assign(**r.combined)
        assert set(d.loc[p.on == 1, "young"]) == {1} and "1 and 1" in dates_of(p, d)
    else:
        assert (p.unit, p.shared) == ("part of fips", None)
        assert "20 of 50 values" in r.roles["law"]  # ten states have no law and stay whole
        d = d.assign(**r.combined)
        assert set(d.loc[p.on == 1, "young"]) == {1} and "1" in dates_of(p, d)
        assert set(d.loc[d["part of fips"] == "rest of 1", "young"]) == {0}


@pytest.mark.parametrize("groups, treated, within, follows", [
    (20, [0, 1, 2, 10, 11, 12], "state", None),  # in two states of twenty
    (20, [0, 1, 2], "state", None),
    (20, [*range(0, 200, 7), *range(60)], "state", None),  # in all, but in some much more often
    (4, [0, 1, 2, 3, 4, 5], "state", None),
    (2, [*range(6)], "state", None),  # half of one of two
    (2, [*range(11)], None, "state"),  # nearly all of one and none of the other
    (20, [0, 11, 22, 33, 44, 55], None, None),  # scattered as if each decided for itself
])
def test_counties_that_follow_their_state_are_compared_inside_it(groups, treated, within, follows):
    """Whatever else happens to a state looks like the law if most of its counties have it, and
    those of other states do not."""
    d = pd.DataFrame([(f"c{s:02d}{c}", f"S{s:02d}", y) for s in range(groups)
                      for c in range(10 if groups == 20 else 12)
                      for y in range(2000, 2010)], columns=["county", "state", "year"])
    d["law"] = (np.isin(pd.factorize(d["county"])[0], treated) & (d["year"] >= 2005)).astype(int)
    (p,) = read(d, ["law"], units=["state", "county"]).policies
    assert (p.unit, p.within, p.follows) == ("county", within, follows)
    if groups == 2:  # "northern", yes or no, instead of two names
        d["northern"] = (d["state"] == "S00").astype(int)
        (p,) = read(d, ["law", "northern"], units=["county"]).policies
        assert (p.within, p.follows) == (within and "northern", follows and "northern")


def test_how_much_of_it_a_county_got_is_no_place():
    """The number of new schools, 0 where the programme never came, was taken for five groups
    that decided, one of them without it: too few for any test."""
    d = pd.DataFrame([(f"c{i:02d}", y, i % 5) for i in range(40) for y in range(2000, 2008)],
                     columns=["county", "year", "schools"])
    d["programme"] = ((d["schools"] > 0) & (d["year"] >= 2004)).astype(int)
    (p,) = read(d, ["programme"], units=["county"], levels=["schools"]).policies
    assert (p.unit, p.within, p.follows) == ("county", None, None)


def test_of_nested_groups_the_finest_one_with_differences_of_its_own_counts():
    """Most counties follow in the south and few in the north, but states of a region differ, too.
    Compared inside a region, what else happens to a state would still look like the law. The
    districts of a state do not differ, so nothing is gained by looking at each on its own."""
    state, county, year = (x.ravel() for x in np.indices((20, 12, 8)))
    follow = np.array([1, 6, 1, 1, 4, 1, 6, 1, 1, 5, 11, 6, 11, 11, 8, 11, 7, 11, 11, 8])
    d = pd.DataFrame({"county": [f"c{s:02d}{c:02d}" for s, c in zip(state, county, strict=True)],
                      "district": [f"d{s:02d}{c % 4}" for s, c in zip(state, county, strict=True)],
                      "state": [f"s{s:02d}" for s in state],
                      "region": [f"r{s // 5}" for s in state],
                      "year": 2000 + year,
                      "law": ((county < follow[state]) & (year >= 4)).astype(int)})
    places = ["region", "state", "district", "county"]
    (p,) = read(d, ["law"], units=places).policies
    assert (p.unit, p.within) == ("county", "state")
    for missing, then in (("state", "region"), ("region", "state")):
        units = [c for c in places if c != missing]
        assert read(d, ["law"], units=units).policies[0].within == then


def test_counties_are_compared_inside_the_group_that_matters_most():
    """Who has the programme depends on the state and not on the climate. A column that only says
    since when, or how much of it, explains everything and is no group of counties."""
    rng, (county, year) = np.random.default_rng(1), (x.ravel() for x in np.indices((240, 10)))
    ever = rng.random(240) < np.tile([0.1, 0.3, 0.7, 0.9], 60)
    d = pd.DataFrame({"county": [f"c{i:03d}" for i in county], "year": 2000 + year,
                      "state": np.array(["AL", "GA", "OH", "PA"])[county % 4],
                      "climate": np.array(["wet", "dry", "mild"])[rng.integers(0, 3, 240)][county],
                      "since": np.where(ever, 2005, 0)[county],
                      "percent": np.where(ever, rng.integers(5, 25, 240), 0)[county]})
    d["programme"] = (ever[county] & (d["year"] >= 2005)).astype(int)
    (p,) = read(d, ["programme"], units=["climate", "state", "county"],
                levels=["since", "percent"]).policies
    assert (p.unit, p.within, p.follows) == ("county", "state", None)


def test_what_nobody_has_at_first_is_no_fixed_group():
    """New people are interviewed every year. Being a woman is a lasting trait; being covered
    by a law for the young that some states pass in 2002 is not, so a later date of another law
    is no "covered people against others, before and after"."""
    d = in_ten_ages(table(years=range(1999, 2013)))
    rng = np.random.default_rng(0)
    d["age"], d["woman"] = rng.integers(16, 66, len(d)), rng.integers(0, 2, len(d))
    d["covered"] = d["law"] * (d["age"] < 26)
    d["reform"] = (d["year"] >= 2007).astype(int)
    r = read(d, ["covered", "woman", "reform"], units=["covered", "woman"], levels=["age", "fips"])
    assert [p.name for p in r.policies] == ["woman (2007)"] and r.take_up == ["covered"]


def test_a_declared_unit_is_kept_and_the_coarser_decision_is_named():
    d = in_ten_ages(table())
    (p,) = read(d, ["law"], units=["cell"], levels=["age", "state"], keep_units=True).policies
    assert (p.unit, p.shared) == ("cell", ("state", 3))


def test_the_period_of_the_switch_may_be_mixed():
    d = pd.concat([table()] * 6, ignore_index=True)
    first_year = d["state"].isin(ADOPTERS) & (d["year"] == 2002)
    d.loc[first_year, "law"] = np.arange(first_year.sum()) % 2
    (p,) = read(d, ["law"]).policies
    assert np.isnan(p.on[first_year]).all()
    assert set(dates_of(p, d).values()) == {2003.0}


def test_amounts_paid_for_a_while_are_told_from_counts_of_rare_events():
    """Both are zero most of the time. A grant that nobody declared must be the same in all of
    its periods, at least two; strikes and floods come once, and never twice alike."""
    d, rng = table(n_units=30, years=range(1985, 2009)), np.random.default_rng(3)
    size = d["state"].map(lambda s: 1 + int(s[1:]) / 7)
    d["grant"] = d["law"] * (d["year"] < 2006) * size
    d["growing_grant"] = d["grant"] * (d["year"] - 2000)
    d["strikes"] = (rng.random(len(d)) < 0.01) * rng.integers(1, 9, len(d))
    d["damage"] = (d["law"] * (d["year"] == 2002)) * size  # one storm
    numbers = ["grant", "growing_grant", "strikes", "damage"]
    r = read(d, [], numbers=numbers)
    assert [p.name for p in r.policies] == ["any grant"]
    on = r.policies[0].on
    np.testing.assert_array_equal(on == 1, d["grant"] > 0)
    assert np.isnan(on[(d["law"] == 1) & (d["year"] >= 2006)]).all()  # after it has ended
    for c in ("growing_grant", "damage"):
        assert [p.name for p in read(d, [c]).policies] == [f"any {c}"]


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


def test_trends_made_for_a_regression_are_told_from_measurements():
    d = table()
    rng, code = np.random.default_rng(0), d["state"].str[1:].astype(int)
    clock, north = d["year"] - 1994, d["state"].isin(["s02", "s03", "s04"])
    made = {"trend_s05": clock * (code == 5), "north_trend": 0.5 * clock * north,
            "own_trend": code * clock, "north_square": clock**2 * north,
            "age": 1950 + code + clock}
    d["income"] = 30 + clock + rng.normal(size=len(d))
    measured = {
        "income_s05": d["income"] * (code == 5) + d["income"].shift(12, fill_value=0) * north,
        "closed": ((code == 3) & (clock >= 6)).astype(int),  # one bankruptcy
        "min_wage": 5.0 + (d["state"].isin(ADOPTERS) & (clock >= 8)),  # one step in three states
        "area": 100 + code, "deaths": rng.poisson(0.05, len(d)), "income": d["income"]}
    d = d.assign(**made, **measured)
    t = d["year"].to_numpy(dtype=float)
    assert set(made_for_regressions(d, t, "state", [*made, *measured])) == set(made)
    two = d["year"].isin([1995, 1996]).to_numpy()  # two waves: everything is a straight line
    assert made_for_regressions(d[two], t[two], "state", [*made, *measured]) == {}


def test_unit_changes_are_net_of_what_happened_to_everybody():
    periods = np.arange(8.0)
    Y = np.arange(5.0)[:, None] * 10 + periods**2  # levels differ, a common curve
    Y[0, 4:] += 2.0
    Y[3, 2] = np.nan
    first = np.array([4.0, *[np.inf] * 4])
    np.testing.assert_allclose(unit_changes(Y, first, periods), [2, 0, 0, 0, 0], atol=1e-9)


def test_the_other_units_are_shown_over_as_long_a_time_as_the_treated_ones():
    """After a programme of one year the figure compared single years of the treated states
    with the mean of six years elsewhere, so any effect stood out from "what happens anyway"."""
    Y, first = np.random.default_rng(0).normal(size=(60, 12)), np.full(60, np.inf)
    first[:5], Y[:5, 7:] = 6.0, np.nan
    others = unit_changes(Y, first, np.arange(12.0))[5:]
    assert np.std(others) == pytest.approx(np.sqrt(1 + 1 / 6), rel=0.2)  # and not sqrt(1/6 + 1/6)


def test_groups_are_named_the_way_people_write_them():
    assert group_name("state", ["CA", "NY"]) == "state = CA or NY"
    assert group_name("shop", [3.0]) == "shop = 3" and group_name("female", [1]) == "female = 1"
    assert group_name("job = cook", [1.0]) == "job = cook"
    assert group_name("job = cook", [0]) == "not job = cook"


def test_times_are_shown_and_grouped_the_way_people_write_them():
    assert show_time(2005.0) == "2005"
    assert show_time(2005 + 2.5 / 12) == "Mar 2005"
    assert show_time(2005.0, dated=True) == "Jan 2005"
    days = 2000 + np.arange(0, 4 * 365) / 365.25
    months = np.unique(periods_of(days))
    assert 48 <= months.size <= 49


@pytest.mark.parametrize("years, first, n", [
    (4, "Feb 2001", 48), (7, "Apr 2001", 28), (20, "Jan 2002", 20)])
def test_months_quarters_and_years_begin_where_the_calendar_says(years, first, n):
    """1 October is day 273 of 365, a little less than three quarters of the year. It was put
    into the quarter before, so a law of 1 October changed "during" the summer."""
    days = pd.date_range("2001-01-01", f"{2000 + years}-12-31", freq="3D")
    t = periods_of(dates_to_decimal_years(pd.Series(days)))
    names = [show_time(x, dated=True) for x in np.unique(t)]
    assert len(names) == n and names[1] == first
    size = {4: "M", 7: "Q", 20: "Y"}[years]
    assert pd.Series(t).groupby(days.to_period(size)).nunique().eq(1).all()


def test_a_table_of_months_stays_one():
    months = dates_to_decimal_years(pd.Series(pd.date_range("2001-01-31", periods=90, freq="ME")))
    np.testing.assert_array_equal(periods_of(months), months)
