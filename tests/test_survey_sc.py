"""The synthetic-control family of the survey, on tables as people have them."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from survey_helpers import run_family


def _table(seed=0, starts=(2000,), n=20, periods=16, effect=5.0, noise=0.5, trend=0.0):
    """States by year from 1990; the first ones pass a law. Every state has its own level
    and reacts in its own way to two common shocks."""
    rng, t = np.random.default_rng(seed), np.arange(1990, 1990 + periods)
    first = np.full(n, 9999)
    first[: len(starts)] = starts
    law = (t >= first[:, None]).astype(int)
    shocks = np.cumsum(rng.normal(scale=0.5, size=(2, periods)), axis=1)
    y = rng.normal(50, 8, n)[:, None] + 0.4 * (t - 1990) + rng.normal(size=(n, 2)) @ shocks
    y += rng.normal(scale=noise, size=y.shape) + effect * law
    y[: len(starts)] += trend * (t - 1990)
    return pd.DataFrame({"state": np.repeat([f"s{i:02d}" for i in range(n)], periods),
                         "year": np.tile(t, n), "law": law.ravel(), "sales": y.ravel()})


def test_one_treated_state():
    art: dict = {}
    r = run_family(_table(), "sc", artifacts=art)
    k = r.key_numbers
    assert r.status == "credible", r.reason
    assert (k["policy"], k["group"], k["date"], k["outcome"]) == (
        "law", "state = s00", "2000", "sales")
    assert k["effect"] == pytest.approx(5.0, abs=1.0) and k["ci_low"] < 5.0 < k["ci_high"]
    assert k["p_value"] == pytest.approx(1 / 20)
    assert (k["n_control"], k["n_donors"], k["n_placebos"]) == (19, 19, 19)
    assert "law switches on in state = s00 (2000)" in r.reason.lower()
    assert all(c["passed"] for c in r.diagnostics["checks"].values())
    lead = art["leads"][0]
    assert lead["row"]["outcome"] == "sales" and list(lead["dates"]) == [2000]
    np.testing.assert_allclose(lead["treated"], _table().query("state == 's00'").sales)
    assert len(lead["expected"]) == len(lead["times"]) == 16
    assert lead["placebo_gaps"].shape == (19, len(lead["event_time"]))
    assert sum(lead["unit_effects"]["treated"]) == 1 and len(lead["unit_effects"]["unit"]) == 20
    assert "s00" not in lead["donors"] and sum(lead["donors"].values()) > 0.9


@pytest.mark.parametrize("name", ["time", "unit"])
def test_the_outcome_may_be_a_time(name):
    """The time a race took overwrote the years: "attempt to get argmax of an empty sequence"."""
    df = _table()
    as_wage = run_family(df, "sc")
    outcome = as_wage.key_numbers["outcome"]
    r = run_family(df.rename(columns={outcome: name}), "sc")
    assert (r.status, r.key_numbers["outcome"]) == ("credible", name)
    assert r.key_numbers["effect"] == as_wage.key_numbers["effect"]


def test_every_treated_state_gets_its_own_mix_and_date():
    """They used to be averaged into one series that started with the first of them."""
    r = run_family(_table(starts=(1997, 2000, 2003), noise=0.2), "sc")
    assert r.status == "credible", r.reason
    assert r.key_numbers["effect"] == pytest.approx(5.0, abs=0.6)
    assert r.key_numbers["n_treated"] == 3 and r.key_numbers["date"] == "1997 to 2003"
    assert r.diagnostics["treated_units"] == ["s00", "s01", "s02"]


def test_a_group_and_a_date_are_a_policy():
    """The layout of most textbooks: who was treated in one column, and since when in another."""
    d = _table(starts=(2000, 2000), noise=0.2)
    d["treated"] = d["east"] = d["state"].isin(["s00", "s01"]).astype(int)
    d["after"] = (d["year"] >= 2000).astype(int)
    r = run_family(d[["state", "year", "treated", "after", "sales"]], "sc")
    assert r.status == "credible", r.reason
    assert (r.key_numbers["policy"], r.key_numbers["n_treated"]) == ("treated (2000)", 2)
    assert r.key_numbers["effect"] == pytest.approx(5.0, abs=0.6)
    r = run_family(d[["state", "year", "east", "after", "sales"]], "sc")  # east and west: two
    assert r.status == "inconclusive" and "divides the table in two groups" in r.reason, r.reason


def test_sixty_shops_in_two_states_are_two_groups():
    """Whatever else happens in one of the states moves all of its shops, and no mix of shops in
    the other state can follow that. Counting the shops made it "credible"."""
    rng, shop, t = np.random.default_rng(2), np.repeat(np.arange(40), 12), np.tile(range(12), 40)
    first = shop < 15
    d = pd.DataFrame({"shop": [f"shop{i:02d}" for i in shop], "year": 1990 + t,
                      "state": np.where(first, "NJ", "PA"), "law": (first & (t >= 6)).astype(int),
                      "staff": rng.normal(20, 3, 40)[shop] + rng.normal(0, 2, (2, 12))[1 * first, t]
                      + rng.normal(size=480)})
    r = run_family(d, "sc")
    assert r.status == "inconclusive" and "divides the table in two groups" in r.reason, r.reason


@pytest.mark.parametrize("effect, boom", [(2.0, 0.0), (0.0, 2.0)])
def test_a_boom_in_the_south_is_not_the_law_of_its_states(effect, boom):
    """Eight of the twelve states of one region pass a law, and one of two in the far north. A mix
    of states from everywhere would take a boom of the whole South for the effect of the law."""
    rng, (state, year) = np.random.default_rng(3), (x.ravel() for x in np.indices((38, 16)))
    law, south = ((state < 8) | (state == 36)) & (year >= 8), (state < 12) & (year >= 8)
    d = pd.DataFrame({"state": [f"s{i:02d}" for i in state], "year": 1990 + year,
                      "region": np.array(["south", "north", "east", "far north"])[state // 12],
                      "law": law.astype(int), "wage": rng.normal(20, 2, 38)[state] + effect * law
                      + boom * south + rng.normal(size=state.size)})
    r = run_family(d, "sc")
    k, caveats = r.key_numbers, " ".join(r.diagnostics["caveats"])
    assert "every state is only compared with others in the same region." in caveats
    assert "no synthetic control for 1 of its 9 treated units" in caveats, caveats
    assert (k["n_treated"], k["n_donors"]) == (8, 4) and k["ci_low"] < effect < k["ci_high"]
    assert r.status == ("credible" if effect else "design"), r.reason
    assert not effect or "in the mix of other state values in the same region" in r.reason


def test_two_kinds_of_people_cannot_be_mixed():
    """Interviews with new people: a state's law can be judged, mothers since a reform cannot."""
    d, rng = _table(noise=0.2), np.random.default_rng(0)
    d = d.loc[d.index.repeat(6)].reset_index(drop=True)
    d = d.assign(mother=rng.integers(0, 2, len(d)), reform=(d["year"] >= 1996).astype(int))
    r = run_family(d, "sc")
    assert r.status == "credible" and r.key_numbers["group"] == "state = s00", r.reason
    assert r.diagnostics["searched"]["policies"] == ["law"]
    r = run_family(d.drop(columns="law"), "sc")
    assert r.status == "inconclusive"
    assert r.reason.startswith("mother (1996) divides the table in two groups")


def test_a_law_without_consequence_is_a_design_without_effect():
    found = [run_family(_table(i, effect=0.0), "sc") for i in range(40)]
    status = [r.status for r in found]
    assert status.count("credible") <= 8  # 4 expected at the 10% level, more than 8 in 1.5%
    assert status.count("design") >= 25
    r = found[status.index("design")]
    assert r.key_numbers["p_value"] > 0.10 and "no outcome clearly left that path" in r.reason
    assert r.reason.endswith(f"(corrected p = {r.key_numbers['p_value']:.2g} at best, 1 pair "
                             "tried)")


def test_states_seen_too_briefly_before_the_law_are_left_out_and_counted():
    """Three of five states start after three years, too little to fit a mix to. The report
    said "the law starts in 2 of 17 states" and nothing about the other three."""
    r = run_family(_table(starts=(2000, 2000, 1993, 1993, 1993), effect=0.0), "sc")
    assert r.status == "design" and r.key_numbers["n_treated"] == 2
    assert r.reason.startswith("law starts in 5 of 20 units (state, 1993 to 2000) and a mix of "
                               "other units follows 2 of them before")
    assert any(c.startswith("law: no synthetic control for 3 of its 5 treated units, with fewer "
                            "than 5 periods before the start") for c in r.diagnostics["caveats"])


def test_without_an_effect_the_verdict_rests_on_states_that_can_be_followed():
    """Three laws without effect. The people of the first law's states come and go in a rhythm
    of their own, which no mix of other states has: that comparison is the closest to an
    effect, but it is no design. The second closest is one."""
    rng = np.random.default_rng(5)
    states, years = [f"s{i:02d}" for i in range(24)], np.arange(1995, 2011)
    d = pd.DataFrame({"state": np.repeat(states, 16), "year": np.tile(years, 24)})
    order = rng.permutation(states)
    for k, name in enumerate(("law", "ban", "tax")):
        d[name] = (d["state"].isin(order[3 * k: 3 * k + 3]) & (d["year"] >= 2004)).astype(int)
    rhythm = np.isin(states, order[:3])[:, None] * np.sin(np.arange(16) * 1.1) * 3
    d["wage"] = (rng.normal(20, 2, (24, 1)) + np.cumsum(rng.normal(0.2, 0.4, 16))
                 + rng.normal(size=(24, 16))).ravel()
    d["people"] = (rng.normal(50, 2, (24, 1)) + rhythm + rng.normal(size=(24, 16))).ravel()
    r = run_family(d, "sc")
    assert r.status == "design", r.reason
    closest = r.diagnostics["pairs"][0]
    assert (closest["policy"], closest["outcome"]) == ("law", "people")
    assert "followed before: FAILED" in closest["checks"]
    assert (r.key_numbers["policy"], r.key_numbers["outcome"]) == ("ban", "wage")
    assert r.diagnostics["checks"]["followed before"]["passed"] is True


@pytest.mark.parametrize("starts", [(2000,), (1998, 2000, 2002)])
def test_states_that_drift_away_all_along_are_not_an_effect(starts):
    """Nothing asked what the gap did before the law: 13 of 24 such tables passed."""
    found = [run_family(_table(i, starts, effect=0.0, trend=0.5), "sc") for i in range(12)]
    assert sum(r.status == "credible" for r in found) <= 2
    assert sum(r.key_numbers["p_value"] <= 0.10 for r in found) >= 6  # the test alone is fooled
    checks = [r.diagnostics["checks"] for r in found]
    assert sum(c["drift continued"]["passed"] is False for c in checks) >= 8


def test_few_states_say_nothing_either_way():
    """With seven units the p-value cannot fall below 1/7, however large the effect."""
    r = run_family(_table(n=7, effect=50.0), "sc")
    assert r.status == "inconclusive"
    assert r.key_numbers["effect"] == pytest.approx(50.0, abs=3.0)
    assert "0.14" in r.reason and "placebo" in r.reason


def test_every_outcome_and_every_policy_is_tried():
    """The first outcome and the first yes/no column used to be the only ones."""
    d = _table(starts=(1998, 2000, 2002))
    other = _table(1, starts=(9999, 9999, 9999, 1999, 2001), effect=0.0)
    d.insert(2, "aid", other.law)
    d.insert(3, "jobs", other.sales)
    d["age"] = d.year - 1950
    r = run_family(d, "sc", outcomes=("jobs", "sales", "age"))
    skipped = r.diagnostics["searched"]["not_compared"]
    assert {p: list(why) for p, why in skipped.items()} == {"aid": ["age"], "law": ["age"]}
    pairs = pd.DataFrame(r.diagnostics["pairs"]).set_index(["policy", "outcome"])
    assert set(pairs.index) == {(p, y) for p in ("aid", "law") for y in ("jobs", "sales")}
    assert (r.key_numbers["policy"], r.key_numbers["outcome"]) == ("law", "sales")
    assert r.status == "credible" and r.key_numbers["n_pairs"] == 4
    assert (pairs["corrected_p"] >= pairs["p_value"] - 1e-12).all()
    assert pairs["corrected_p"].drop(("law", "sales")).min() > 0.10


def test_states_with_another_policy_are_no_donors():
    d = _table(starts=(2000, 2000))
    d["tax"] = ((d.state >= "s16") & (d.year >= 1995)).astype(int)
    d.loc[d.tax == 1, "sales"] += 30
    r = run_family(d, "sc")
    law = next(p for p in r.diagnostics["pairs"] if p["policy"] == "law")
    assert law["n_donors"] == 14 and law["n_control"] == 18
    assert law["effect"] == pytest.approx(5.0, abs=1.0)


def test_a_few_holes_in_the_table_do_not_cost_the_donors():
    d = _table()
    years = np.random.default_rng(1).integers(0, 16, 20)
    d.loc[np.arange(20) * 16 + years, "sales"] = np.nan  # one hole in every state
    r = run_family(d, "sc")
    assert r.status == "credible", r.reason
    assert (r.key_numbers["n_control"], r.key_numbers["n_donors"]) == (19, 19)
    r = run_family(d[~((d.state == "s07") & (d.year < 1996))], "sc")
    assert r.key_numbers["n_donors"] == 18  # a third of its history is missing


def test_a_law_that_ends_and_one_that_was_always_there():
    d = _table(starts=(2000, 2000, 2000))
    d["law"] = 1 - d["law"]
    r = run_family(d, "sc")
    assert r.status == "credible" and r.key_numbers["policy"] == "end of law"
    d = _table(starts=(2000, 2000, 2000))
    d.loc[d.state == "s19", "law"] = 1
    r = run_family(d, "sc")
    assert r.status == "credible" and r.key_numbers["n_donors"] == 16
    assert any("1 of the state values left out" in c for c in r.diagnostics["caveats"])


@pytest.mark.parametrize("family", ["did", "sc"])
@pytest.mark.parametrize("state, year", [("s11", 1990), ("s11", 1998), ("s00", 2003)])
def test_one_wrong_cell_in_the_policy_column_changes_nothing(family, state, year):
    """It moved the date, halved the effect, or let the search name another state."""
    d = _table()
    clean = run_family(d, family).key_numbers
    wrong = (d.state == state) & (d.year == year)
    d.loc[wrong, "law"] = 1 - d.loc[wrong, "law"]
    r = run_family(d, family)
    assert r.status == "credible", r.reason
    assert (r.key_numbers["policy"], r.key_numbers["group"]) == ("law", "state = s00")
    assert r.key_numbers["date"] == "2000"
    assert r.key_numbers["effect"] == pytest.approx(clean["effect"], abs=0.5)


def test_a_declared_state_and_date_need_no_policy_column():
    d = _table().drop(columns="law")
    assert run_family(d, "sc").status == "needs_input"
    r = run_family(d, "sc", treated_unit="s00", t0=2000.0)
    assert r.status == "credible" and r.key_numbers["group"] == "state = s00"


def _one_state(*columns):
    """20 states, 18 years. s04 has the policy from 2010 on, four others another law from 2013."""
    rng = np.random.default_rng(6)
    state, year = np.repeat(np.arange(20), 18), np.tile(np.arange(2000, 2018), 20)
    d = pd.DataFrame({
        "state": [f"s{i:02d}" for i in state], "year": year, "treated": state == 4,
        "post": year >= 2010, "policy": (state == 4) & (year >= 2010), "urban": state % 3 == 0,
        "other_law": (state % 7 == 1) & (year >= 2013)})
    d = d.assign(**d.iloc[:, 2:].astype(int), sales=rng.normal(size=360) + state % 5 + 6 * d.policy)
    return d[["state", "year", *columns, "sales"]]


@pytest.mark.parametrize("family", ["did", "sc"])
@pytest.mark.parametrize("known, columns, policy", [
    ({"treated_unit": "s04"}, ("post", "other_law"), "post"),  # its date is that of "post"
    ({"treated_unit": "s04"}, ("other_law", "policy"), "policy"),
    ({"t0": 2010.0}, ("treated", "other_law"), "treated (2010)"),
    ({"t0": 2010.0}, ("other_law", "policy"), "policy"),  # the other law starts in 2013
    ({"t0": 2010.0}, ("urban", "policy"), "policy"),
])
def test_the_treated_unit_or_the_date_alone_is_enough_if_a_column_tells_the_rest(
    family, known, columns, policy,
):
    """An analyst names one of the two. "post" made everybody treated, and every law of the
    table was moved to the declared date."""
    r = run_family(_one_state(*columns), family, **known)
    assert r.status == "credible", r.reason
    k = r.key_numbers
    assert (k["policy"], k["group"], k["date"]) == (policy, "state = s04", "2010")
    assert k["effect"] == pytest.approx(6.0, abs=1.0)
    assert r.diagnostics["searched"]["policies"] == [policy]


@pytest.mark.parametrize("known, note", [
    ({"t0": 2000.0}, None),  # when the first of them started
    ({"t0": 1998.0}, "nothing starts in 1998"),
    ({"t0": 2030.0}, "2030 is outside the time of the table"),
    ({"treated_unit": "Bavaria"}, "no unit is called Bavaria"),
])
def test_what_does_not_fit_the_table_does_not_change_the_dates_in_it(known, note):
    """All three laws were moved to the declared date, so half of the effect was missing."""
    r = run_family(_table(starts=(2000, 2002, 2003), noise=0.2), "sc", **known)
    assert r.status == "credible" and r.key_numbers["date"] == "2000 to 2003", r.reason
    assert r.key_numbers["effect"] == pytest.approx(5.0, abs=0.6)
    notes = r.diagnostics["caveats"][1:]
    assert notes == ([] if note is None else [note])


@pytest.mark.parametrize("known, says", [
    ({}, "name a treated unit (treated_unit) and the date (t0)"),
    ({"treated_unit": "s00"}, "name the date (t0)"),
    ({"t0": 2000.0}, "name a treated unit (treated_unit)"),
    ({"treated_unit": "Bavaria", "t0": 2000.0}, "no unit is called Bavaria"),
    ({"treated_unit": "s00", "t0": 2030.0}, "2030 is outside the time of the table"),
])
def test_the_question_is_about_what_is_missing(known, says):
    """A date after the last year ended in an IndexError."""
    r = run_family(_table().drop(columns="law"), "sc", **known)
    assert r.status == "needs_input" and r.reason.endswith("; " + says), r.reason


def test_a_law_for_everybody_leaves_nobody_to_compare_with():
    r = run_family(_table(starts=(2000,) * 20), "sc")
    assert r.status == "inconclusive" and "everybody" in r.reason


def test_of_many_treated_states_a_sample_is_used():
    """It is drawn from those that can have a synthetic control: 20 states start too early."""
    r = run_family(_table(starts=(2000,) * 40 + (1992,) * 20, n=90), "sc")
    assert r.status == "credible" and r.key_numbers["n_treated"] == 30
    assert r.key_numbers["effect"] == pytest.approx(5.0, abs=0.5)
    notes = [c for c in r.diagnostics["caveats"] if c.startswith("law: ")]
    assert "no synthetic control for 20 of its 60 treated units" in notes[0]
    assert "for 30 of the other 40, drawn at random" in notes[1]


def test_an_outcome_on_a_ratio_scale_is_reported_in_percent():
    d = _table(effect=0.0)
    d["revenue"] = np.exp(d.pop("sales") / 5) * np.where(d.law == 1, 3.0, 1.0)
    r = run_family(d, "sc")
    assert r.key_numbers["effect_in"] == "percent of revenue"
    assert r.key_numbers["effect"] == pytest.approx(200, abs=60)


def test_the_same_seed_gives_the_same_numbers():
    a, b = (run_family(_table(starts=(1999, 2001, 2001)), "sc", seed=3) for _ in range(2))
    assert a.key_numbers == b.key_numbers
