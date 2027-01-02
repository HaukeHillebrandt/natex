"""The difference-in-differences family: every layout, every policy, every outcome."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from survey_helpers import run_family

from natex.survey.families.did import _between_two_groups
from natex.survey.figures import render_family_figures
from natex.sweep.did import AdoptionEffect
from natex.sweep.figures import _draw_policy

STATES = [f"s{i:02d}" for i in range(24)]
ADOPTERS = STATES[1:18:3]  # six of 24
YEARS = np.arange(1995, 2011)


def panel(effect: float = 3.0, seed: int = 0, drift: float = 0.0, start: int = 2004,
          persistent: float = 0.0) -> pd.DataFrame:
    """24 states, 16 years; six get a law in 2004 and their wages rise by ``effect``."""
    rng = np.random.default_rng(seed)
    noise = rng.normal(scale=0.8, size=(24, 16))
    for j in range(1, 16):
        noise[:, j] = persistent * noise[:, j - 1] + np.sqrt(1 - persistent**2) * noise[:, j]
    ever = np.isin(STATES, ADOPTERS)[:, None]
    law = ever & (YEARS >= start)
    wage = (rng.normal(20, 2.5, 24)[:, None] + np.cumsum(rng.normal(0.3, 0.5, 16)) + noise
            + effect * law + drift * ever * (YEARS - 1995))
    d = pd.DataFrame({"state": np.repeat(STATES, 16), "year": np.tile(YEARS, 24)})
    return d.assign(treated=np.repeat(ever, 16).astype(int),
                    post=(d["year"] >= start).astype(int), law=law.ravel().astype(int),
                    wage=wage.ravel())


# ---------------------------------------------------------------------------------------
# the same experiment written down in different ways
# ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("columns, policy", [
    (["state", "year", "law"], "law"),
    (["state", "year", "treated", "post", "law"], "law"),
    (["state", "year", "treated", "post"], "treated (2004)"),
    (["state", "year", "exempt"], "end of exempt"),
    (["state", "year", "treated"], "(none recorded)"),  # who, but not when: searched
    (["year", "treated", "post", "law"], "law"),  # no state names: two groups over time
])
def test_the_same_law_is_found_in_every_layout(columns, policy):
    d = panel().assign(exempt=lambda x: 1 - x["law"])
    r = run_family(d[[*columns, "wage"]], "did")
    k = r.key_numbers
    assert r.status == "credible", r.reason
    assert (k["policy"], k["outcome"], k["date"]) == (policy, "wage", "2004")
    assert k["ci_low"] < 3.0 < k["ci_high"] and k["p_value"] < 0.01


@pytest.mark.parametrize("spell", [str.upper, "{} ".format], ids=["capitals", "blank"])
def test_a_state_that_is_spelled_otherwise_later_stays_one_state(spell):
    """Two files put together: "s01" until 2003 and "S01" or "s01 " from then on, when the law
    starts, were two states, and "no column records a policy that some units took up"."""
    d = panel()
    later = d["year"] >= 2004
    d["state"] = d["state"].where(~later, d["state"].map(spell))
    r = run_family(d[["state", "year", "law", "wage"]], "did")
    assert (r.status, r.key_numbers["date"]) == ("credible", "2004"), r.reason
    r = run_family(d[["state", "year", "wage"]], "did", treated_unit=spell("s01"), t0=2004.0)
    assert r.key_numbers["policy"] == "declared treatment", r.reason


@pytest.mark.parametrize("mark", ["n.a.", "..", " "])
def test_rows_without_the_name_of_their_state_are_no_state(mark):
    """All rows with "n.a." for the state were one more state, partly under the law."""
    d = panel()[["state", "year", "law", "wage"]]
    lost = np.random.default_rng(0).random(len(d)) < 0.08
    marked, empty = (run_family(d.assign(state=d["state"].mask(lost, cell)), "did")
                     for cell in (mark, None))
    assert empty.status == "credible" and marked.reason == empty.reason


@pytest.mark.parametrize("clock, first", [
    (lambda year: (year - 1995) / 2, "clock 4.5"), (lambda year: year - 2004.0, "clock 0"),
    (lambda year: (year - 1995) / 20, "clock 0.45"), (lambda year: year + 0.5, "Jul 2004")],
    ids=["half hours", "years since", "shares of a day", "dates"])
def test_time_is_told_in_its_own_units(clock, first):
    """4.5 hours were read as a date in the year 4, and the family stopped with an error."""
    d = panel().assign(clock=lambda x: clock(x["year"]))
    for who in ("law", "treated"):  # recorded, and searched for
        r = run_family(d[["state", "clock", who, "wage"]], "did", time="clock")
        assert r.status == "credible" and r.key_numbers["date"] == first, r.reason
        assert who == "treated" or f"first in {first}. Afterwards" in r.reason
    d["after"] = (d["year"] >= 2004).astype(int)
    r = run_family(d[["state", "clock", "treated", "after", "wage"]], "did", time="clock")
    assert r.key_numbers["policy"] == f"treated ({first})"


@pytest.mark.parametrize("who", ["a group", "a unit"])
def test_july_may_be_written_as_a_half_year(who):
    """1 July 2004 is 2004.4973. With 2004.5 the law began in August, a month too late."""
    month = np.tile(pd.date_range("2003-01-01", periods=36, freq="MS"), 12)
    d = pd.DataFrame({"state": np.repeat(STATES[:12], 36), "month": month})
    d["north"] = d["state"].isin(STATES[:4] if who == "a group" else STATES[:1]).astype(int)
    rng = np.random.default_rng(0)
    d["wage"] = (np.repeat(rng.normal(20, 2, 12), 36) + rng.normal(size=432)
                 + 3 * d["north"] * (d["month"] >= "2004-07-01"))
    named = {"treatment": "north"} if who == "a group" else {"treated_unit": STATES[0]}
    r = run_family(d if who == "a group" else d.drop(columns="north"), "did", t0=2004.5, **named)
    assert r.key_numbers["date"] == "Jul 2004", r.reason


@pytest.mark.parametrize("name", [int, "S{}".format], ids=["numbers", "text"])
@pytest.mark.parametrize("years", [6, 14])
def test_a_state_that_breaks_away_is_found_under_its_number_too(years, name):
    """Counties of six states and no policy in the table: states were only searched if their
    column held text, and with numbers the answer was that no group could be compared."""
    rng = np.random.default_rng(0)
    d = pd.DataFrame([(c, y) for c in range(60) for y in range(2000, 2000 + years)],
                     columns=["county", "year"])
    state = rng.choice([4, 17, 23, 36, 41, 55], 60)[d["county"]]
    d["state_code"] = pd.Series(state).map(name)
    d["crime"] = rng.normal(50, 5, 60)[d["county"]] + rng.normal(size=len(d))
    d["crime"] += 3 * ((state == 36) & (d["year"] >= 2000 + years // 2))
    r = run_family(d, "did")
    k = r.key_numbers
    assert r.status == "credible", r.reason
    assert (k["policy"], k["group"]) == ("(none recorded)", f"state_code = {name(36)}")
    assert k["date"] == str(2000 + years // 2) and k["ci_low"] < 3 < k["ci_high"]


def test_a_state_that_breaks_away_and_comes_back_is_told_with_both_years():
    d = counties(12, 5, 24)
    d["crime"] += 4 * ((d["state"] == "S13") & d["year"].between(2010, 2012))
    r = run_family(d, "did")
    assert r.status == "credible", r.reason
    assert (r.key_numbers["group"], r.key_numbers["date"]) == ("state = S13", "2010 to 2012")
    pair = r.diagnostics["pairs"][0]
    assert pair["kind"] == "spell" and pair["ci_low"] < 4 < pair["ci_high"]
    assert r.reason.startswith("From 2010 to 2012 ")


def counties(states: int, per_state: int, years: int = 14, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    d = pd.DataFrame([(c, 2000 + y) for c in range(states * per_state) for y in range(years)],
                     columns=["county", "year"])
    d["state"] = "S" + (10 + d["county"] // per_state).astype(str)
    d["crime"] = rng.normal(50, 5, states * per_state)[d["county"]] + rng.normal(size=len(d))
    return d


@pytest.mark.parametrize("years", [14, 18])
def test_every_state_is_tried_and_not_only_the_first_ones(years):
    d = counties(40, 6, years)
    d["crime"] += 5 * ((d["state"] == "S48") & (d["year"] >= 2007))
    r = run_family(d, "did")
    assert r.status == "credible", r.reason
    assert (r.key_numbers["group"], r.key_numbers["date"]) == ("state = S48", "2007")
    # forty states and three shapes of a change; 240 single counties are no groups
    assert r.key_numbers["n_pairs"] <= 120


def eight_states(change) -> pd.DataFrame:
    """45 years of eight states, with no word about any policy."""
    unit, year = (g.ravel() for g in np.meshgrid(np.arange(8), np.arange(1965, 2010)))
    noise = np.random.default_rng(5).normal(0, 0.6, unit.size)
    return pd.DataFrame({"state": np.array(["Ohio", "Iowa", "Utah", "Maine", "Texas", "Idaho",
                                            "Nevada", "Oregon"])[unit], "year": year,
                         "wage": 10 + unit / 3 + (year - 1965) / 10 + noise + change(unit, year)})


def test_a_state_that_leaves_the_others_and_comes_back_is_told_with_both_dates():
    """Both dates had the later one's effect (-3 in 1980, where wages rose by 3), and the two
    answers to one question counted as further pairs. Told as one change that ended, its first
    date alone still has the smaller p-value, and was told as if it had lasted."""
    r = run_family(eight_states(lambda unit, year: 3.0 * (
        (unit == 2) & (year >= 1980) & (year < 1995))), "did")
    assert r.status == "credible", r.reason
    k = r.key_numbers
    assert (k["group"], k["date"]) == ("state = Utah", "1980 to 1994")
    assert k["ci_low"] < 3 < k["ci_high"]
    assert [p["reason"] for p in r.diagnostics["pairs"] if p["date"] == "1980"] == [
        "a part of the change of state = Utah in 1980 to 1994"]
    assert r.key_numbers["n_pairs"] == 24  # eight states, each with a jump, a bend and a spell


def test_two_states_that_change_together_are_told_together():
    """Each was a "placebo" of the other: "1 of 7 other groups show a change at least as large"."""
    r = run_family(eight_states(lambda unit, year: 3.0 * (
        np.isin(unit, (2, 5)) & (year >= 1985))), "did")
    k = r.key_numbers
    assert (r.status, k["group"], k["date"]) == ("credible", "state = Idaho or Utah", "1985")
    assert k["ci_low"] < 3 < k["ci_high"] and (k["n_treated"], k["n_pairs"]) == (2, 24)


@pytest.mark.parametrize("seed", [1, 2, 4])
def test_a_state_that_reacts_differently_to_a_change_for_everybody_is_no_natural_experiment(seed):
    """The census recorded something differently from 1993 on, and one state moved less. The other
    nine did not "move more" than it: both sides tell of the same change for everybody."""
    d = counties(10, 6, seed=seed)
    d["crime"] += (d["year"] >= 2007) * np.where(d["state"] == "S13", 3, 8)
    r = run_family(d, "did")
    assert (r.status, r.key_numbers["date"]) == ("null", "2007"), r.reason
    assert "something happened to everybody" in r.reason


def test_a_group_that_a_text_column_names_is_called_by_its_name():
    """Texts become yes/no columns, "job = cook": the report said "in job = cook = 1"."""
    rng = np.random.default_rng(3)
    d = pd.DataFrame({"person": np.repeat(np.arange(240), 2), "wave": np.tile([1, 2], 240),
                      "job": np.repeat(rng.choice(["cook", "driver", "nurse"], 240), 2)})
    d["pay"] = rng.normal(20, 3, 240)[d["person"]] + rng.normal(size=480)
    d["pay"] += 3 * ((d["job"] == "cook") & (d["wave"] == 2))
    k = run_family(d, "did").key_numbers
    assert (k["group"], k["date"]) == ("job = cook", "wave 2")
    assert k["ci_low"] < 3 < k["ci_high"]


def _shops(rng: np.random.Generator, groups=("NJ", "PA"), waves=2, effect=4.0, shock=0.0):
    """60 shops visited several times. One group gets a law halfway; ``shock`` is what else moves
    all shops of a group from visit to visit."""
    d = pd.DataFrame([(f"shop{i:02d}", groups[i >= 20], w) for i in range(60)
                      for w in range(1992, 1992 + waves)], columns=["shop", "state", "wave"])
    first = d["state"] == groups[0]
    d["law"] = (first & (d["wave"] >= 1992 + waves // 2)).astype(int)
    common = rng.normal(0, shock, (2, waves))[first.astype(int), d["wave"] - 1992]
    return d.assign(staff=np.repeat(rng.normal(20, 3, 60), waves) + effect * d["law"] + common
                    + rng.normal(0, 1.5, len(d)))


def test_two_waves_of_shops():
    """The textbook table: 60 shops, one state raises the minimum wage between two visits. The
    number is right, but only two states decided: whatever else happened in one of them would
    look the same, however many shops were visited."""
    r = run_family(_shops(np.random.default_rng(1)), "did")
    k = r.key_numbers
    assert (r.status, k["policy"], k["group"]) == ("inconclusive", "law", "state = NJ"), r.reason
    assert k["ci_low"] < 4.0 < k["ci_high"] and np.isnan(k["p_value"])
    assert r.reason.startswith("Law switches on in state = NJ (1993). From 1993 on, the average of")
    assert "counting every shop as independent" in r.reason and "only two groups" in r.reason


def test_what_else_happens_in_one_of_two_states_is_not_the_law():
    """Without any effect every third such table was "credible", because the shops were counted
    and not the states. From four visits on, the gap between the states shows by itself how much
    it moves without a law."""
    for seed in range(6):
        d = _shops(np.random.default_rng(seed), effect=0.0, shock=2.0)
        r = run_family(d, "did", seed=seed)
        assert r.status == "inconclusive" and "two groups" in r.reason, r.reason
    p = [run_family(_shops(np.random.default_rng(seed), waves=6, effect=0.0, shock=2.0), "did",
                    seed=seed).key_numbers["p_value"] for seed in range(20)]
    assert np.mean(np.array(p) <= 0.05) <= 0.15  # counting shops: .75


@pytest.mark.parametrize("columns", [["state", "law"], ["nj", "law"], ["nj", "after"]])
def test_two_states_are_two_states_however_they_are_written(columns):
    """A yes/no column for New Jersey made sixty decisions out of two."""
    for waves in (2, 6):
        d = _shops(np.random.default_rng(1), waves=waves)
        d["nj"] = (d["state"] == "NJ").astype(int)
        d["after"] = (d["wave"] >= 1992 + waves // 2).astype(int)
        r = run_family(d[["shop", "wave", *columns, "staff"]], "did")
        k = r.key_numbers
        assert r.status == ("credible" if waves == 6 else "inconclusive"), r.reason
        assert k["group"] == ("state = NJ" if "state" in columns else "nj = 1")
        assert k["ci_low"] < 4.0 < k["ci_high"] and "counting every shop" in r.reason or waves == 6
        assert any("only two values" in c for c in r.diagnostics["caveats"])


@pytest.mark.parametrize("visited", [1.0, 0.8])
def test_two_states_that_both_get_the_law_are_compared_until_the_second_gets_it(visited):
    """New Jersey first and Pennsylvania three visits later: from then on nobody is left to
    compare with. A few shops that were not visited in the end counted as "without the law"."""
    d = _shops(np.random.default_rng(1), waves=8)
    late = (d["state"] == "PA") & (d["wave"] >= 1999)
    d = d.assign(law=d["law"] | late, staff=d["staff"] + 4.0 * late)
    r = run_family(d.sample(frac=visited, random_state=1).sort_values(["shop", "wave"]), "did")
    k = r.key_numbers
    assert r.status == "credible" and k["ci_low"] < 4.0 < k["ci_high"], r.reason
    assert (k["group"], k["date"], k["n_treated"]) == ("state = NJ", "1996", 20)
    assert "law: from 1999 on state = PA has it as well, and that time is left out" in (
        r.diagnostics["caveats"])


def test_a_visit_that_was_missed_is_no_later_start():
    """"Law switches on in New Jersey (1995 to 1997)": it did in 1995, but not every shop was
    visited then. Nor is Pennsylvania the state with the law if one of its shops has it."""
    d = _shops(np.random.default_rng(1), waves=6)
    d.loc[(d["shop"] == "shop59") & (d["wave"] >= 1995), "law"] = 1
    some = d.sample(frac=0.7, random_state=1).sort_values(["shop", "wave"], ascending=[False, True])
    for table in (some, some.drop(columns="state")):
        r = run_family(table, "did")
        assert r.key_numbers["date"] == "1995" and "1997" not in r.reason, r.reason
        assert r.key_numbers["group"].startswith("state = NJ" if "state" in table else "shop = ")


def test_the_area_of_two_states_is_no_outcome():
    """With one average per state and year nothing shows whether a column moves by itself, so the
    area of the states was tried as well. It changed by 0 with an interval from 0 to 0, which
    passed for the clearest change of all and was reported instead of the jobs."""
    rng = np.random.default_rng(0)
    d = pd.DataFrame({"state": np.tile(["NJ", "PA"], 60), "year": np.repeat([1992, 1993], 60)})
    d["law"] = ((d["state"] == "NJ") & (d["year"] == 1993)).astype(int)
    d["area"] = np.where(d["state"] == "NJ", 19.5, 119.3)
    d["staff"] = 20 + 2.0 * d["law"] + rng.normal(size=len(d))
    r = run_family(d, "did")
    assert r.key_numbers["outcome"] == "staff" and "average of staff is" in r.reason
    assert r.key_numbers["effect"] == pytest.approx(2.0, abs=0.8)
    assert [p["outcome"] for p in r.diagnostics["pairs"]] == ["staff"]
    assert "changes nowhere by itself" in r.diagnostics["searched"]["not_compared"]["law"]["area"]


def test_a_region_that_leaves_the_table_does_not_stop_the_search():
    """The states of the South sent no numbers for the last two years. The search for a group that
    broke away tried these years for the South as well, found nobody there, and crashed."""
    d = panel(effect=0.0).query("year < 2003")[["state", "year", "wage"]]
    number = d["state"].str[1:].astype(int) % 4
    d["region"] = np.where(number == 0, "South", "R" + number.astype(str))
    r = run_family(d[(number > 0) | (d["year"] < 2001)], "did")
    assert r.status == "null", r.reason
    dates = {p["date"] for p in r.diagnostics["pairs"] if p["group"] == "region = South"}
    others = {p["date"] for p in r.diagnostics["pairs"] if p["group"] == "region = R1"}
    assert len(dates) == 5 and len(others) == 7


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize("silent, line", [("NJ", "treated"), ("PA", "comparison")])
def test_a_year_without_any_answer_from_one_state_is_a_gap_in_its_line(silent, line):
    """Thirty people a year in two states, but nobody was asked in one of them in 1991. The state
    was then no longer taken for the one that decided, "no column names groups that could be
    compared", or the wage was said to change "nowhere by itself"."""
    rng = np.random.default_rng(0)
    d = pd.DataFrame(
        {"state": np.tile(["NJ", "PA"], 90), "year": np.repeat([1990, 1991, 1992], 60)}
    )
    d["law"] = ((d["state"] == "NJ") & (d["year"] == 1992)).astype(int)
    d["wage"] = 10 + 2.0 * d["law"] + rng.normal(size=len(d))
    artifacts: dict = {}
    r = run_family(d[(d["state"] != silent) | (d["year"] != 1991)], "did", artifacts=artifacts)
    assert r.status == "inconclusive" and "only two groups are compared" in r.reason, r.reason
    assert r.key_numbers["effect"] == pytest.approx(2.0, abs=0.6)
    lines = {k: np.isnan(artifacts["leads"][0][k]).tolist() for k in ("treated", "comparison")}
    assert lines == {k: [False, k == line, False] for k in lines}


def test_the_gap_between_two_states_is_judged_by_its_own_movement():
    """Two yardsticks, and the change has to pass both: exchanging shops (p = .001), and how much
    the gap between the states moves from year to year. The second one took the noise of the shops
    for that of the gap whenever it was larger, and found half of what it could."""
    gap = np.array([0.0, 0.1, -0.1, 0.0, 2.0, 2.1, 1.9, 2.0])
    e = AdoptionEffect(2.0, 0.5, (1.02, 2.98), 0.001, 0.0, 0.9, 20, 10**6, 8,
                       path={"event_time": np.arange(-4.0, 4.0), "gap": gap, "n": np.full(8, 20)})
    two = _between_two_groups(e)
    assert two.p_value == 0.001 and two.ci == pytest.approx((1.02, 2.98))
    wild = _between_two_groups(replace(e, path=e.path | {"gap": gap + np.tile([1.0, -1.0], 4)}))
    k = np.arange(8) >= 4
    assert wild.p_value == pytest.approx(stats.ttest_ind(
        (gap + np.tile([1.0, -1.0], 4))[k], (gap + np.tile([1.0, -1.0], 4))[~k]).pvalue, rel=1e-3)
    assert wild.ci[0] < 0.2 and wild.ci[1] > 3.8


def test_two_states_are_shown_beside_what_their_gap_does_anyway():
    """The figure had the effect of 300 random sets of shops beside it, as if every shop had
    decided for itself, and an empty panel for two visits."""
    plt = pytest.importorskip("matplotlib.pyplot")
    for waves, title in ((8, "How much the gap moves anyway"), (2, "The same effect elsewhere")):
        found: dict = {}
        run_family(_shops(np.random.default_rng(1), waves=waves), "did", artifacts=found)
        lead = found["leads"][0]
        assert lead["reassigned_effects"].size == (8 if waves == 8 else 0)
        assert np.abs(lead["reassigned_effects"]).max(initial=0.0) < 1.5
        fig = _draw_policy(plt, lead["table"], lead["finding"])
        side = fig.axes[1]
        assert side.get_title(loc="left").startswith(title)
        assert ("nothing to compare with" in [t.get_text() for t in side.texts]) == (waves == 2)
        plt.close(fig)


def test_a_break_that_no_column_records_gets_its_own_date():
    """States that broke away in 2004 look different from 2002, 2003 or 2005 on as well, each with
    p at the bottom of what can be told. The report said 2002 or 2003, and the seven dates of one
    group filled the list of findings."""
    for seed in range(4):
        found: dict = {}
        d = panel(seed=seed).query("2000 <= year <= 2007")[["state", "year", "treated", "wage"]]
        r = run_family(d, "did", artifacts=found)
        assert r.key_numbers["date"] == "2004", r.reason
        assert len(found["leads"]) == 1
        rows = {p["date"]: p for p in r.diagnostics["pairs"]}
        assert len(rows) == r.key_numbers["n_pairs"] == 7  # every date tried still counts
        assert rows["2004"]["reason"] is None and "2004" in rows["2003"]["reason"]


def test_twelve_years_are_enough_for_an_answer_of_no():
    """That neither a region nor a single state broke away is an answer; the table is not "too
    short to search". Twelve years of a single state were too few for a long time."""
    d = panel(effect=0.0).query("year < 2007")[["state", "year", "wage"]]
    d["region"] = [f"R{int(s[1:]) % 4}" for s in d["state"]]
    r = run_family(d, "did")
    assert r.status == "null" and "no group's outcome left the path" in r.reason, r.reason
    reasons = {p["unit"]: p["reason"] for p in r.diagnostics["pairs"]}
    assert reasons == {"region": None, "state": None}


def test_a_trait_of_a_single_state_can_be_too_rare_to_search():
    """One of four states lies at the coast, for nine years: the search over all dates needs more
    rows than that, does not keep the column, and crashed when it was asked for it."""
    d = panel(effect=0.0).query("year < 2004 and state in ['s00', 's01', 's02', 's03']")
    d = d[["state", "year", "wage"]].assign(coast=(d["state"] == "s00").astype(int))
    r = run_family(d, "did")
    assert r.status == "inconclusive", r.reason
    assert "too short or too small to search" in r.reason


def test_the_good_years_of_a_region_are_no_break():
    """Eight states of a region share its good and bad years. Counted one by one they made a break
    out of them in 16 of 40 tables. A column that says who was treated is no such region."""
    found = 0
    for seed in range(12):
        rng = np.random.default_rng(seed)
        state, year = (x.ravel() for x in np.indices((48, 8)))
        wage = (rng.normal(0, 3, 48)[state] + rng.normal(0, 0.5, (6, 8))[state % 6, year]
                + rng.normal(size=384))
        r = run_family(pd.DataFrame({"state": [f"s{i:02d}" for i in state], "wage": wage,
                                     "region": [f"R{i % 6}" for i in state], "year": 2000 + year}),
                       "did")
        found += r.status == "credible"
    assert found <= 1
    d = panel().query("2000 <= year <= 2007")
    judged = [run_family(d[["state", "year", "wage"]].assign(**{c: d["treated"]}), "did")
              .diagnostics["pairs"][0]["judged_by"] for c in ("treated", "coastal")]
    assert judged == ["other state units", "how much the gap moves in other periods"]


@pytest.mark.parametrize("periods, words", [
    (4, "with so few periods and 18 pairs tried"), (2, "only two groups are compared")])
def test_so_few_periods_cannot_say_that_no_region_broke_away(periods, words):
    """A region that jumps by four standard deviations in the third of four periods was reported
    as "no group's outcome left the path of the others": two periods on each side do not show how
    much a gap moves anyway."""
    rng = np.random.default_rng(1)
    state, year = (x.ravel() for x in np.indices((48, periods)))
    own = state % 6 == 2
    d = pd.DataFrame({"state": [f"s{i:02d}" for i in state], "year": 2000 + year,
                      "region": [f"R{i % 6}" for i in state],
                      "wage": rng.normal(0, 3, 48)[state] + rng.normal(size=state.size)
                      + 4.0 * own * (year >= periods // 2)})
    r = run_family(d, "did")
    assert r.status == "inconclusive" and words in r.reason, r.reason
    assert ("Nothing in the table says that anything happened" in r.reason) == (periods == 2)


def test_a_group_that_drifts_all_along_did_not_break_away():
    """No year is recorded, so the report claims a break in the year that looks most like one. A
    region that gains .3 standard deviations every year has such a year as well, and the three
    years before it are too few to see its drift. Half of these tables were called credible."""
    for effect, drift, least, most in ((0.0, 0.3, 0, 2), (3.0, 0.0, 7, 10)):
        found = 0
        for seed in range(10):
            rng = np.random.default_rng(seed)
            state, year = (x.ravel() for x in np.indices((48, 8)))
            south = state < 8
            wage = (rng.normal(0, 3, 48)[state] + rng.normal(0, 1, 8)[year] + rng.normal(size=384)
                    + south * (drift * year + effect * (year >= 4)))
            r = run_family(pd.DataFrame({"state": [f"s{i:02d}" for i in state], "wage": wage,
                                         "year": 2000 + year, "south": south.astype(int)}), "did")
            found += r.status == "credible"
            assert drift or r.key_numbers["date"] == "2004"
        assert least <= found <= most, (effect, drift, found)


def test_the_figure_says_no_more_than_the_sentence():
    """It spoke of units that adopt and of "treated = 1 (2004) switches on", although the table
    only shows that these states moved apart in 2004. A recorded law keeps its name."""
    plt = pytest.importorskip("matplotlib.pyplot")
    few = panel().query("2000 <= year <= 2007")[["state", "year", "treated", "wage"]]
    for d, group, event in ((few, "treated = 1", "2004"),
                            (_shops(np.random.default_rng(1), waves=8), "state = NJ",
                             "law switches on, 1996")):
        found: dict = {}
        run_family(d, "did", artifacts=found)
        lead = found["leads"][0]
        assert lead["row"]["group"] == group and lead["finding"].test.design == "policy"
        fig = _draw_policy(plt, lead["table"], lead["finding"])
        ax = fig.axes[0]
        assert [t.get_text() for t in ax.get_legend().get_texts()] == [
            "all others", f"{group}, if parallel to the others", group]
        assert event in [t.get_text() for t in ax.texts]
        said = [t.get_text() for t in fig.texts] + [c.detail for c in lead["finding"].checks]
        assert "adopting" not in " ".join([*said, lead["finding"].assumption])
        plt.close(fig)


def test_a_later_start_hidden_by_another_policy_is_a_later_start():
    """Half of the states get the law in 2003 and half of those in 2008. The second half had
    subsidies in between, and those years are left out."""
    state, year = (x.ravel() for x in np.indices((40, 14)))
    late = (state % 4 == 1)
    d = pd.DataFrame({"state": [f"s{i:02d}" for i in state], "year": 2000 + year,
                      "law": ((state % 4 == 0) & (year >= 3) | late & (year >= 8)).astype(int),
                      "subsidy": (late & (year >= 3) & (year < 8)).astype(int)})
    rng = np.random.default_rng(0)
    d["wage"] = rng.normal(20, 2, 40)[state] + 2.0 * d["law"] + rng.normal(size=len(d))
    law = [p for p in run_family(d, "did").diagnostics["pairs"] if p["policy"] == "law"]
    assert law[0]["date"] == "2003 to 2008", law


def test_two_arms_are_not_two_places():
    """A column that says who got the drug adds nothing to the policy: the patients count."""
    d = _shops(np.random.default_rng(1), groups=("treatment", "control")).rename(
        columns={"shop": "patient", "state": "arm", "law": "drug", "staff": "pressure"})
    r = run_family(d, "did")
    assert r.status == "credible", r.reason
    assert (r.key_numbers["n_treated"], r.key_numbers["n_control"]) == (20, 40)


def test_the_arms_of_a_trial_are_compared_with_each_other():
    """One patient in ten does not do what the arm says. Compared inside each arm, the few who
    refused would stand for the control group."""
    rng, (patient, week) = np.random.default_rng(2), (x.ravel() for x in np.indices((120, 8)))
    arm = np.array(["control", "leaflet", "phone call"])[patient % 3]
    other = (rng.random(120) < 0.1)[patient]
    d = pd.DataFrame({"patient": [f"p{i:03d}" for i in patient], "week": 1 + week, "arm": arm,
                      "exercises": (((arm != "control") != other) & (week >= 4)).astype(int)})
    d["pressure"] = 130 - 3.0 * d["exercises"] + rng.normal(0, 8, 120)[patient] + rng.normal(
        0, 2, len(d))
    r = run_family(d, "did")
    k = r.key_numbers
    assert r.status == "credible" and k["ci_low"] < -3.0 < k["ci_high"], r.reason
    assert k["n_treated"] + k["n_control"] == 120 and "same arm" not in str(
        r.diagnostics["caveats"]
    )


def test_states_in_two_years_are_enough_for_a_test():
    """24 states before and after a law are 48 rows: the re-assignments decide, not the rows."""
    d = panel()[["state", "year", "law", "wage"]]
    r = run_family(d[d["year"].isin([2002, 2008])], "did")
    assert r.status == "credible", r.reason
    assert r.key_numbers["ci_low"] < 3.0 < r.key_numbers["ci_high"]


@pytest.mark.parametrize("columns", [
    ["year", "near", "y81", "near_y81"],  # with the product, as in regression tables
    ["year", "near"],  # only the place: the later wave is "after"
])
def test_two_groups_and_two_waves_give_the_textbook_number_and_its_limits(columns, tmp_path):
    """Houses near a planned incinerator and elsewhere, sold in 1978 and 1981. The classical
    difference in differences is reported, but two places cannot prove anything."""
    rng = np.random.default_rng(4)
    d = pd.DataFrame({"year": rng.choice([1978, 1981], 320), "near": rng.integers(0, 2, 320)})
    d["y81"] = (d["year"] == 1981).astype(int)
    d["near_y81"] = d["near"] * d["y81"]
    d["price"] = 80 - 18 * d["near"] + 20 * d["y81"] - 12 * d["near_y81"] + rng.normal(0, 9, 320)
    d["rooms"] = rng.normal(6, 1, 320)
    d["y81_rooms"] = d["y81"] * d["rooms"]  # another regression column: no outcome
    kept = {}
    r = run_family(d[[*columns, "price", "rooms", "y81_rooms"]], "did", artifacts=kept)
    assert r.diagnostics["searched"]["outcomes"] == ["price", "rooms"]
    assert r.diagnostics["columns"]["y81_rooms"] == "rooms, set to zero in other periods"
    cells = d.groupby(["near", "y81"])["price"].agg(["mean", "var", "size"])
    m = cells["mean"]
    number = (m[1, 1] - m[1, 0]) - (m[0, 1] - m[0, 0])
    se = np.sqrt((cells["var"] / cells["size"]).sum())
    k = r.key_numbers
    assert (k["outcome"], k["n_treated"], k["n_control"]) == ("price", 1, 1)
    assert k["effect"] == pytest.approx(number)
    assert (k["ci_low"], k["ci_high"]) == pytest.approx((number - 1.96 * se, number + 1.96 * se))
    assert r.status == "inconclusive" and np.isnan(k["p_value"])
    assert "only two groups" in r.reason and "lower in near = 1" in r.reason
    figs, _ = render_family_figures("did", kept, tmp_path)
    assert figs and all((tmp_path / f).exists() for f in figs.values())


def _two_waves(group: str) -> pd.DataFrame:
    """200 people asked twice; the wages of one group catch up in between."""
    rng = np.random.default_rng(3)
    d = pd.DataFrame({"person": np.repeat(np.arange(200), 2), "year": np.tile([1978, 1985], 200)})
    member = np.repeat(rng.integers(0, 2, 200), 2)
    later = (d["year"] == 1985).to_numpy()
    d[group], d["south"] = member, np.repeat(rng.integers(0, 2, 200), 2)
    d["wage"] = (np.repeat(rng.normal(20, 3, 200), 2) + 1.5 * later - 2 * member
                 + 1.2 * member * later + rng.normal(0, 1, 400))
    return d


def test_a_gap_that_changed_between_two_waves_is_no_experiment_by_itself():
    """Women caught up with men between two interviews: true, but nobody treated the women.
    With a column that names a treated group, or a declared one, it is the textbook design."""
    r = run_family(_two_waves("female"), "did")
    k = r.key_numbers
    assert r.status == "inconclusive", r.reason
    assert (k["group"], k["outcome"], k["policy"]) == ("female = 1", "wage", "(none recorded)")
    assert k["ci_low"] < 1.2 < k["ci_high"] and k["p_value"] < 0.05
    assert "nothing in the table says" in r.reason and "declare it as the treatment" in r.reason
    assert r.reason.startswith("From 1985 on, the average of wage is 1 higher in female = 1")
    assert r.diagnostics["columns"]["female"] == "a fixed group: says who, but not when"
    for d, how in ((_two_waves("treated"), {}), (_two_waves("female"), {"treatment": "female"})):
        r = run_family(d, "did", **how)
        assert r.status == "credible", r.reason
        assert r.key_numbers["policy"].endswith("(1985)")
        assert "too few earlier periods" in r.reason
        # the other attributes are not tried as policies when one column is the treatment
        assert {p["policy"] for p in r.diagnostics["pairs"]} == {r.key_numbers["policy"]}


def _workers(rng: np.random.Generator) -> pd.DataFrame:
    """150 people over 8 years. Everybody works in one of three branches and sometimes changes;
    nothing ever happens to the wages."""
    branch = rng.integers(0, 3, (150, 1)) * np.ones((1, 8), dtype=int)
    for j in range(1, 8):
        move = rng.random(150) < (0.25 if j == 3 else 0.05)  # many leave in 1983
        branch[:, j] = np.where(move, (branch[:, j - 1] + rng.integers(1, 3, 150)) % 3,
                                branch[:, j - 1])
    d = pd.DataFrame(
        {"person": np.repeat(np.arange(150), 8), "year": np.tile(range(1980, 1988), 150)}
    )
    for i, name in enumerate(("farm", "public", "trade")):
        d[name] = (branch.ravel() == i).astype(int)
    return d.assign(wage=(rng.normal(20, 3, (150, 1)) + rng.normal(size=(150, 8))).ravel())


def test_a_change_of_job_has_no_effect_on_the_job():
    """Who starts to work in trade stops working on a farm. That was "credible" once."""
    r = run_family(_workers(np.random.default_rng(0)), "did")
    assert r.status in ("design", "null", "inconclusive"), r.reason
    assert not any(
        {p["policy"].removeprefix("change in "), p["outcome"]} <= {"farm", "public", "trade"}
        for p in r.diagnostics.get("pairs", [])
    )


def test_people_who_switch_by_themselves_are_no_group_to_search_for():
    """The scan would list exactly those who left the farms: nobody chose them but themselves.
    With their villages in the table, a village where take-up changed is a group."""
    rng = np.random.default_rng(1)
    d = _workers(rng)
    r = run_family(d, "did")
    assert r.diagnostics["searched"]["take_up_scans"] == []
    assert any("farm" in c and "own decision" in c for c in r.diagnostics["caveats"])
    d["village"] = "v" + (d["person"] % 15).astype(str).str.zfill(2)
    hit = (d["village"] < "v03") & (d["year"] >= 1984)
    d["farm"] = np.where(hit, 1, d["farm"])  # everybody there has to work on the farm
    r = run_family(d[["person", "village", "year", "farm", "wage"]], "did", q=39)
    scan, = r.diagnostics["searched"]["take_up_scans"]
    assert (scan["group"], scan["date"]) == ("village = v00, v01 or v02", 1984)
    r = run_family(d[["person", "year", "farm", "wage"]], "did", treatment="farm")
    assert len(r.diagnostics["searched"]["take_up_scans"]) == 1  # because the user asks for it

    # asked for or not, the villages are the group; and what a job is not compared with is said
    for job in ("farm", "public", "trade"):
        d[job] = np.where(hit, int(job == "farm"), d[job])
    searched = run_family(d, "did", treatment="farm", q=39).diagnostics["searched"]
    assert searched["take_up_scans"][0]["group"] == "village = v00, v01 or v02"
    assert searched["not_compared"] == {
        "change in farm": dict.fromkeys(("public", "trade"),
                                        "is another answer to the same question")}


def test_a_short_table_without_a_policy_says_what_is_missing():
    """Ten districts, seven years, no column about any policy: nothing to test."""
    d = panel()[lambda x: x["state"].isin(STATES[:10]) & (x["year"] < 2002)][["state", "year"]]
    d["wage"] = np.random.default_rng(0).normal(20, 1, len(d))
    r = run_family(d, "did")
    assert r.status == "inconclusive"
    assert r.reason.startswith("no column records a policy that some units took up, and the table")


def test_a_before_and_after_column_is_called_by_its_name():
    """The published table of benefit increases knows no year, only a column 'afchnge'."""
    rng = np.random.default_rng(5)
    d = pd.DataFrame({"afchnge": rng.integers(0, 2, 400), "highearn": rng.integers(0, 2, 400)})
    d["afhigh"] = d["afchnge"] * d["highearn"]
    d["ky"] = 1  # one state only: a column without any difference is no policy
    d["ldurat"] = 1 + 0.3 * d["highearn"] + 0.2 * d["afhigh"] + rng.normal(0, 0.5, 400)
    r = run_family(d, "did", time="afchnge", outcomes=("ldurat",))
    assert r.status == "inconclusive" and np.isfinite(r.key_numbers["effect"])
    assert r.key_numbers["date"] == "afchnge = 1" and "From afchnge = 1 on" in r.reason
    assert r.diagnostics["columns"]["ky"] == "the same in every row"
    assert not r.diagnostics["searched"]["take_up_scans"]


def test_interviews_with_new_people_every_year():
    """Nobody is followed, but their states are: averaged to one number per state and year."""
    rng = np.random.default_rng(2)
    d = panel(effect=0.0)
    d = d.loc[d.index.repeat(4)].reset_index(drop=True)
    d["wage"] = d["wage"] + 3 * d["law"] + rng.normal(0, 2, len(d))
    d.insert(0, "person", [f"p{i:04d}" for i in range(len(d))])
    r = run_family(d[["person", "state", "year", "law", "wage"]], "did")
    assert r.status == "credible", r.reason
    assert (r.key_numbers["n_treated"], r.key_numbers["n_control"]) == (6, 18)
    assert r.key_numbers["ci_low"] < 3.0 < r.key_numbers["ci_high"]


def numbered(followed: bool, effect: float = 2.5) -> pd.DataFrame:
    """The panel of 24 states with ten rows per state and year and only a number for the state:
    either the same ten groups of people every year or ten new people."""
    rng = np.random.default_rng(3)
    d = panel(effect).drop(columns=["treated", "post"])
    d = d.loc[d.index.repeat(10)].reset_index(drop=True)
    d["fips"] = 3 * d["state"].str[1:].astype(int) + 1
    d["age"] = np.tile(np.arange(20, 70, 5), 384) if followed else rng.integers(18, 65, len(d))
    if followed:
        d["cell"] = pd.factorize(d["fips"] * 100 + d["age"])[0] + 1
    d["wage"] += rng.normal(0, 1, len(d))
    return d.drop(columns="state")


@pytest.mark.parametrize("followed", [True, False])
def test_states_that_are_only_a_number_are_still_the_ones_that_decide(followed):
    """Every group of people used to count as a decision of its own (40% false alarms), and
    interviews with new people every year were not compared at all."""
    r = run_family(numbered(followed).sample(frac=1, random_state=1), "did")
    assert r.status == "credible", r.reason
    k = r.key_numbers
    assert k["group"] == "fips = 4, 13, 22 or 3 more"  # in order, whatever the rows' order
    assert (k["n_treated"], k["n_control"]) == (6, 18)
    assert k["ci_low"] < 2.5 < k["ci_high"]
    assert "fips" in r.diagnostics["units"]
    assert {p["outcome"] for p in r.diagnostics["pairs"]} == {"wage"} | (
        set() if followed else {"age"})


def test_a_change_that_reached_all_states_alike_costs_no_rows():
    """A tax reform for everybody in 2000 makes "women since 2000" and "the married since 2000"
    changes of their own. They are as common in states with the law as in the others, so they
    cannot explain it; leaving out their rows would cost most interviews and the find."""
    d = numbered(followed=False, effect=1.2)
    rng = np.random.default_rng(5)
    alone = next(p for p in run_family(d, "did").diagnostics["pairs"] if p["outcome"] == "wage")
    d["reform"] = (d["year"] >= 2000).astype(int)
    for c in ("woman", "married", "farm"):
        d[c] = rng.integers(0, 2, len(d))
    r = run_family(d, "did")
    k = next(p for p in r.diagnostics["pairs"] if (p["policy"], p["outcome"]) == ("law", "wage"))
    assert {"woman (2000)", "married (2000)"} <= set(r.diagnostics["searched"]["policies"])
    assert k["effect"] == pytest.approx(alone["effect"]) and r.status == "credible", r.reason
    assert not any(c.startswith("law: overlaps") for c in r.diagnostics["caveats"])


def test_words_about_people_do_not_hide_who_decided():
    """A trade is no unit that is followed over time, so the number of the state may still
    have decided, or an age. Only the numbers were read when there was no text column."""
    d = numbered(followed=False)
    rng = np.random.default_rng(8)
    d["trade"] = rng.choice(["cook", "driver", "nurse", "clerk"], len(d))
    r = run_family(d, "did")
    assert r.status == "credible" and r.diagnostics["units"] == ["trade", "fips"], r.reason
    d["age"] = rng.integers(16, 60, len(d))
    d["law"] = ((d["age"] < 26) & (d["year"] >= 2004)).astype(int)
    r = run_family(d, "did")
    assert r.diagnostics["columns"]["law"] == "policy: starts in 10 of 44 values of age (2004)"


@pytest.mark.parametrize("state", ["a name", "a number", "missing"])
def test_mothers_since_the_tax_credit(state):
    """Interviews with new women every year and a credit for mothers from 1994 on. The group is
    an answer, the date a column of its own, and what moves is an answer again: having work."""
    rng = np.random.default_rng(1)
    d = pd.DataFrame({"year": rng.integers(1984, 2000, 12000), "state": rng.integers(0, 24, 12000)})
    d = d.assign(mother=rng.integers(0, 2, 12000), educ=rng.integers(6, 18, 12000),
                 credit=(d["year"] >= 1994).astype(int))
    local = rng.normal(0, 0.03, (24, 16))[d["state"], d["year"] - 1984]
    p = 0.6 - 0.1 * d["mother"] + local + 0.12 * d["mother"] * d["credit"]
    d["works"] = (rng.random(12000) < p).astype(int)
    if state == "missing":
        d = d.drop(columns="state")
    elif state == "a name":
        d["state"] = np.array(STATES)[d["state"]]
    r = run_family(d, "did")
    k = r.key_numbers
    assert (k["policy"], k["outcome"]) == ("mother (1994)", "works"), r.reason
    assert r.status == "credible" and k["ci_low"] < 0.12 < k["ci_high"]
    # the user knows more: the outcome, the group, the date, or the product of a regression table
    for known in (dict(outcomes=("works",)), dict(treatment="mother"), dict(treatment="credit")):
        k = run_family(d, "did", **known).key_numbers
        assert (k["policy"], k["outcome"]) == ("mother (1994)", "works")
    d["mother_credit"] = d["mother"] * d["credit"]
    assert run_family(d, "did").key_numbers["policy"] == "mother_credit"


@pytest.mark.parametrize("name", ["educ", "school"])  # the second also reads like a code
def test_columns_for_one_period_each_are_terms_of_a_regression(name):
    """In a published table "schooling in 1984" had lost its first digit (12 became 2). No
    multiple of anything any more, it was read as a policy that lowered "schooling in 1976"."""
    rng = np.random.default_rng(2)
    d = pd.DataFrame({"year": rng.choice(np.arange(72, 86, 2), 1400)})
    d[name] = np.clip(rng.normal(12.5, 2.5, 1400).round(), 1, 20)
    d["kids"] = rng.poisson(np.clip(4 - 0.12 * d[name], 0.1, None))
    terms = {f"y{y}{name}": (d["year"] == y) * d[name] % 10 for y in range(74, 86, 2)}
    r = run_family(d.assign(**terms), "did")
    assert r.status == "inconclusive" and not r.diagnostics["searched"]["policies"], r.reason
    assert not {*terms} & {*r.diagnostics["searched"]["outcomes"]}
    assert "one of a set" in r.diagnostics["columns"][f"y84{name}"]


def test_a_counter_with_fractions_is_no_calendar():
    """Letters per year run from 0.25 to 10; they used to be turned into the dates of year 0."""
    rng = np.random.default_rng(6)
    d = pd.DataFrame({"mailsyear": rng.integers(1, 41, 3000) / 4, "gift": rng.exponential(9, 3000)})
    d["member"] = rng.integers(0, 2, 3000)
    assert run_family(d, "did").status == "skipped"  # its name and values tell no time
    r = run_family(d, "did", time="mailsyear")
    assert r.status in ("null", "inconclusive"), r.reason
    d["letter"] = ((d["member"] == 1) & (d["mailsyear"] >= 5.25)).astype(int)
    r = run_family(d, "did", time="mailsyear")
    assert r.key_numbers["date"] == "mailsyear 5.25"


@pytest.mark.parametrize("reform", [True, False])
def test_a_group_is_not_judged_by_the_number_that_defines_it(reform):
    """The young are those under 25: that their age moved is no effect of anything."""
    rng = np.random.default_rng(4)
    d = pd.DataFrame({"year": rng.integers(1990, 2006, 5000), "age": rng.uniform(16, 60, 5000)})
    d = d.assign(young=(d["age"] < 25).astype(int), wage=rng.normal(20, 3, 5000))
    if reform:
        d["reform"] = (d["year"] >= 1998).astype(int)
    r = run_family(d, "did")
    assert {p["outcome"] for p in r.diagnostics["pairs"]} == {"wage"}
    if reform:
        assert r.diagnostics["searched"]["not_compared"]["young (1998)"]["age"] == (
            "says who belongs to the group")


def test_an_outcome_that_only_one_group_can_have_stays_an_outcome():
    """Only women give birth. That share changes in one group and never in the other, which is
    no sign that the column was made of the group and the year."""
    rng = np.random.default_rng(4)
    d = pd.DataFrame({"year": rng.integers(1990, 2006, 6000), "woman": rng.integers(0, 2, 6000)})
    d["birth"] = d["woman"] * (rng.random(6000) < 0.1)
    d = d.assign(leave=(d["year"] >= 1998).astype(int), wage=rng.normal(20, 3, 6000))
    r = run_family(d, "did")
    assert ("woman (1998)", "birth") in {
        (p["policy"], p["outcome"]) for p in r.diagnostics["pairs"]}, r.diagnostics["columns"]
    # without a comparison the change itself proves nothing here, however clear it is
    d["birth"] |= d["woman"] * d["leave"] * (rng.random(6000) < 0.2)
    artifacts = {}
    r = run_family(d, "did", artifacts=artifacts)
    assert r.status == "inconclusive" and "There is nobody to compare with" in r.reason, r.reason
    lead = artifacts["leads"][0]
    assert np.isnan(lead["comparison"]).all() and np.nanmax(lead["gap"]) > 0.1


def test_an_outcome_is_no_group_to_compare():
    """Nobody is insured before 2004: "the insured" have no path that they could have left."""
    rng = np.random.default_rng(3)
    d = pd.DataFrame({"year": rng.integers(1996, 2012, 4000), "age": rng.uniform(16, 60, 4000)})
    d["insured"] = ((d["year"] >= 2004) & (rng.random(4000) < 0.3)).astype(int)
    d["wage"] = 20 + 0.05 * d["age"] + rng.normal(size=4000)
    r = run_family(d, "did")
    assert r.status == "inconclusive" and not r.diagnostics["pairs"], r.reason
    d["region"] = rng.choice(["north", "south", "west"], 4000)
    pairs = run_family(d, "did").diagnostics["pairs"]
    assert pairs and all(p["group"].startswith("region") for p in pairs)


def test_a_recorded_law_is_not_lost_among_traits_and_a_common_date():
    """With twelve yes/no answers and one tax reform there are twelve more candidates ("women
    since 2000"). The correction for those must not grow at the expense of the law."""
    d = numbered(followed=False, effect=1.2)
    rng = np.random.default_rng(5)
    d = d.assign(**{f"answer{i}": rng.integers(0, 2, len(d)) for i in range(12)})
    alone = next(p for p in run_family(d, "did").diagnostics["pairs"] if p["outcome"] == "wage")
    d["reform"] = (d["year"] >= 2000).astype(int)
    r = run_family(d, "did")
    assert r.key_numbers["policy"] == "law" and r.status == "credible", r.reason
    assert r.key_numbers["n_pairs"] > 300
    k = next(p for p in r.diagnostics["pairs"] if (p["policy"], p["outcome"]) == ("law", "wage"))
    assert k["p_value"] == pytest.approx(alone["p_value"])
    assert k["corrected_p"] == pytest.approx(2 * alone["corrected_p"])  # and not 13 times that
    others = [p for p in r.diagnostics["pairs"] if p["policy"] != "law"]
    assert all(p["corrected_p"] >= min(1, 2 * p["p_value"]) for p in others)


def test_units_are_called_by_name_and_belong_to_the_calendar():
    """The number of a state came first, so the report spoke of "fips = 3"; and "years since the
    law" were followed as if they were units, because they form a table with the law's year."""
    rng = np.random.default_rng(4)
    d = pd.DataFrame([(i, f"s{i:02d}", y) for i in range(24) for y in range(1995, 2010)],
                     columns=["fips", "state", "year"])
    start = np.where(d["fips"] < 8, 2001 + d["fips"] % 4, np.nan)
    d["law"], d["law_year"], d["since"] = (d["year"] >= start) * 1, start, d["year"] - start
    d["crime"] = rng.normal(50, 5, 24)[d["fips"]] + rng.normal(size=len(d)) + 4 * d["law"]
    r = run_family(d, "did")
    assert r.status == "credible" and "s00" in r.key_numbers["group"], r.reason
    assert r.diagnostics["units"] == ["state", "fips"]


def test_a_month_of_the_year_is_no_unit():
    """The approval of one president by month: Septembers are no places where a storm came."""
    rng = np.random.default_rng(5)
    when = pd.date_range("2001-01-01", periods=84, freq="MS")
    d = pd.DataFrame({"month": when.month, "year": when.year,
                      "approve": 55 + np.cumsum(rng.normal(0, 1.5, 84)),
                      "storm": (when >= "2005-09-01").astype(int)})
    r = run_family(d, "did")
    assert r.status == "inconclusive" and not r.diagnostics["units"], r.reason
    assert "storm changes for everybody at once in Sep 2005" in r.reason


def test_a_declared_unit_gets_a_warning_when_states_decided():
    r = run_family(numbered(followed=True), "did", unit="cell", outcomes=("wage",))
    assert r.key_numbers["n_treated"] == 60
    assert any("the 60 treated cell values share 6 values of fips" in c
               for c in r.diagnostics["caveats"])


def test_firms_that_enter_late_do_not_make_the_panel_untestable():
    """A third of 150 firms appears only later. Handing the grant to other firms at random then
    always hits one that was not there before, and no p-value could be computed."""
    rng = np.random.default_rng(3)
    firm, year = np.repeat(np.arange(150), 6), np.tile(np.arange(1990, 1996), 150)
    start = np.where(np.arange(150) < 45, 1992 + np.arange(150) % 3, 9999)
    d = pd.DataFrame({"firm": firm, "year": year, "grant": (year >= start[firm]).astype(int)})
    d["scrap"] = (rng.normal(8, 2, 150)[firm] + 0.4 * (year - 1990) + rng.normal(0, 1, len(d))
                  - 1.5 * d["grant"])
    enters = np.where(rng.random(150) < 0.35, rng.integers(1991, 1994, 150), 1990)
    d = d[year >= enters[firm]]
    r = run_family(d, "did")
    assert r.status == "credible", r.reason
    k = r.key_numbers
    assert k["ci_low"] < -1.5 < k["ci_high"] and k["ci_high"] - k["ci_low"] < 1.0
    assert k["n_treated"] >= 25 and k["n_control"] >= 60
    lost, = (c for c in r.diagnostics["caveats"] if "after it had started" in c)
    assert re.match(r"grant: left out \d+ of its \d+ treated firm values and \d+ of the 105 others",
                    lost)
    alone = next(c for c in r.diagnostics["checks"].items() if c[0] == "no single group")
    assert alone[1]["passed"] is True


def test_a_unit_without_outcomes_after_the_start_is_not_said_to_lack_a_past():
    d = panel(effect=-5.0)
    after = d["law"] == 1
    d.loc[after & (d["state"] == d.loc[after, "state"].iloc[0]), "wage"] = np.nan
    r = run_family(d, "did")
    assert r.status == "credible", r.reason
    n = r.key_numbers["n_treated"] + 1
    assert (f"law: left out 1 of its {n} treated state values, with no outcome before or none "
            "after it had started somewhere") in r.diagnostics["caveats"]
    d.loc[after, "wage"] = np.nan
    r = run_family(d, "did")
    assert r.status == "inconclusive"
    assert "no unit that takes up the policy has an outcome both before and after" in r.reason


def test_a_dose_set_by_rule_gives_the_effect_per_unit_of_dose():
    d = panel(effect=-5.0)
    d["min_wage"] = 5 + 0.1 * (d["year"] - 1995) + 2.5 * d["law"]
    r = run_family(d[["state", "year", "min_wage", "wage"]], "did")
    assert r.status == "credible", r.reason
    assert r.key_numbers["policy"] == "higher min_wage"
    assert r.key_numbers["dose"] == pytest.approx(2.5)
    assert r.key_numbers["effect_per_dose"] == pytest.approx(-2.0, abs=0.25)


@pytest.mark.parametrize("declared", [True, False])
def test_an_amount_that_is_paid_for_some_years_only(declared):
    """Six states get a grant from 2004 to 2007, each another sum. "Has a grant" was read as a
    policy, the sum was not, and the answer to "what did the grant do?" was "null"."""
    d = panel(effect=-5.0)
    d["grant"] = d["law"] * (d["year"] < 2008) * d["state"].map(
        dict(zip(STATES, np.random.default_rng(0).uniform(1, 3, 24).round(2), strict=True)))
    if declared:  # then the sum may also change from year to year
        d["grant"] *= 1 + 0.1 * (d["year"] % 3)
    r = run_family(d[["state", "year", "grant", "wage"]], "did",
                   **({"treatment": "grant"} if declared else {}))
    k = r.key_numbers
    assert r.status == "credible", r.reason
    assert (k["policy"], k["date"], k["n_treated"]) == ("any grant", "2004", 6)
    assert k["ci_low"] < -5.0 < k["ci_high"]
    assert k["effect_per_dose"] == pytest.approx(-5.0 / k["dose"], rel=0.15)
    assert "any grant: lasted only for a while in 6 of the state values, and the time after " \
           "that is left out" in r.diagnostics["caveats"]


def test_the_helper_columns_of_a_published_panel_do_not_get_in_the_way():
    """Such tables carry dummies for every year, state and region in a year, the columns of an
    event study, the change and the lag of the policy, logs and a trend for every state. All
    of them used to be crossed and tested as policies and outcomes."""
    d = panel()
    by, south = d.groupby("state")["law"], d["state"] < "s10"
    helpers = dict(
        claw=by.diff(), law_1=by.shift(1), t=d["year"] - 1994, area=d["state"].str[1:],
        since=(d["year"] - 2003).clip(lower=0) * d["law"],
        age=d["year"] - 1950 + d["state"].str[1:].astype(int), code=3 + 4 * d["law"],
        fines=d["law"] * np.random.default_rng(1).integers(1, 9, len(d)),
        **{f"y{y}": (d["year"] == y).astype(int) for y in YEARS[1:]},
        **{f"d_{s}": (d["state"] == s).astype(int) for s in STATES},
        **{f"trend_{s}": (d["state"] == s) * (d["year"] - 1994) for s in STATES},
        **{f"r{y}_{k}": ((d["year"] == y) & (south == bool(k))).astype(int)
           for y in YEARS for k in (0, 1)},
        **{f"lead{k}": d["treated"] * (d["year"] == 2004 - k) for k in range(1, 5)},
        **{f"lag{k}": d["treated"] * (d["year"] == 2004 + k) for k in range(5)})
    d = pd.concat([d.drop(columns=["treated", "post"]), pd.DataFrame(helpers)], axis=1)
    r = run_family(d, "did")
    assert r.status == "credible", r.reason
    assert r.diagnostics["searched"]["policies"] == ["law"]
    assert [p["outcome"] for p in r.diagnostics["pairs"]] == ["wage"]
    skipped = r.diagnostics["searched"]["not_compared"]["law"]
    assert set(skipped) == {"fines"} and "nowhere by itself" in skipped["fines"]
    roles = r.diagnostics["columns"]
    assert "straight line" in roles["age"] and "made of state and time" in roles["since"]
    k = r.key_numbers
    assert (k["date"], k["n_treated"], k["n_control"], k["n_pairs"]) == ("2004", 6, 18, 1)


def test_an_outcome_that_exists_only_where_another_policy_always_was_is_compared():
    """Dues exist only in the 14 states with a union, most of which always had one. In the
    states without a union they never change, and only those were looked at."""
    d = panel()
    union = (d["state"] < "s12") | (d["state"].isin(["s12", "s14"]) & (d["year"] >= 2000))
    d["union"] = union.astype(int)
    d["dues"] = d["union"] * d["wage"] / 10
    r = run_family(d[["state", "year", "law", "union", "dues"]], "did")
    tried = {(p["policy"], p["outcome"]) for p in r.diagnostics["pairs"]}
    assert ("law", "dues") in tried and ("union", "dues") not in tried


def test_a_second_law_is_kept_apart_only_where_the_comparison_survives():
    d = panel()
    late = d["state"].isin(ADOPTERS[:2]) & (d["year"] >= 2008)  # a later law in two adopters
    d["late"] = late.astype(int)
    d["wage"] += 9 * late
    r = run_family(d[["state", "year", "law", "late", "wage"]], "did")
    k = next(p for p in r.diagnostics["pairs"] if p["policy"] == "law")
    assert (k["date"], k["n_treated"], k["n_control"]) == ("2004", 6, 18)
    assert k["ci_low"] < 3.0 < k["ci_high"]
    assert not any(c.startswith("law:") and "overlaps" in c for c in r.diagnostics["caveats"])

    # nearly every state without the law gets another one instead: nobody is left to compare
    # with after 2004, so that law stays in the comparison, and the report says so
    d = panel()
    other = ~d["state"].isin([*ADOPTERS, "s00", "s02"]) & (d["year"] >= 2000)
    d["other"] = other.astype(int)
    r = run_family(d[["state", "year", "law", "other", "wage"]], "did")
    k = next(p for p in r.diagnostics["pairs"] if p["policy"] == "law")
    assert (k["n_treated"], k["n_control"]) == (6, 18)
    assert any("law: overlaps with other" in c for c in r.diagnostics["caveats"])


def test_two_laws_on_the_same_day_cannot_be_told_apart_and_that_is_said():
    d = panel()
    d["ban"] = d["law"]
    r = run_family(d[["state", "year", "law", "ban", "wage"]], "did")
    assert r.key_numbers["n_pairs"] == 1
    assert any("ban starts in the same units" in c for c in r.diagnostics["caveats"])


@pytest.mark.parametrize(
    "known",
    [
        {},
        {"treatment": "insured"},
        {"treatment": "insured", "outcomes": ("wage",), "unit": "state"},
    ],
)
def test_take_up_without_a_recorded_policy_is_searched(known):
    """Only take-up is recorded, by some people and not others: the scan names who and when.
    Named as the treatment, it was read as a fixed group, and no state was looked for."""
    rng = np.random.default_rng(3)
    d = panel(effect=0.0)
    d = d.loc[d.index.repeat(6)].reset_index(drop=True)
    d["insured"] = (rng.random(len(d)) < 0.2 + 0.6 * d["law"]).astype(int)
    d["wage"] = d["wage"] + 5 * d["insured"] + rng.normal(0, 1, len(d))
    r = run_family(d[["state", "year", "insured", "wage"]], "did", q=19, **known)
    k = r.key_numbers
    assert r.status == "credible", r.reason
    assert r.diagnostics["columns"]["insured"].startswith("take-up") or not known
    assert (k["policy"], k["date"], k["n_treated"]) == ("change in insured", "2004", 6)
    assert k["dose"] == pytest.approx(0.6, abs=0.05)
    assert k["effect_per_dose"] == pytest.approx(5.0, abs=0.8)


@pytest.mark.parametrize("numbers", [False, True])
def test_take_up_is_searched_among_states_and_not_among_ages(numbers):
    """New people every year. "young" is decided by age, which makes age no place: a change in
    six states, given by their name or by their number, is looked for among the states."""
    rng = np.random.default_rng(5)
    n, codes = 6000, np.sort(rng.choice(np.arange(1, 57), 20, replace=False))
    state, year = rng.integers(0, 20, n), rng.integers(1990, 2004, n)
    age, law = rng.integers(18, 66, n), (state < 6) & (year >= 1998)
    insured = (rng.random(n) < 0.2 + 0.5 * law).astype(int)
    d = pd.DataFrame({
        "year": year, "state": codes[state] if numbers else [f"S{c:02d}" for c in codes[state]],
        "age": age, "young": (age < 25).astype(int), "insured": insured,
        "wage": np.round(20 + rng.normal(0, 1, 20)[state] + 4 * insured + rng.normal(0, 3, n), 2)})
    r = run_family(d, "did", q=99)
    k, scans = r.key_numbers, r.diagnostics["searched"]["take_up_scans"]
    assert [x["column"] for x in scans] == ["young", "insured"]
    assert all(x["group"].startswith("state = ") for x in scans)
    assert (r.status, k["policy"], k["date"], k["n_treated"]) == (
        "credible", "change in insured", "1998", 6), r.reason
    assert k["effect_per_dose"] == pytest.approx(4, abs=1.2)


def test_levels_of_states_that_come_back_every_year_are_no_noise():
    """A law of the whole south is judged by how much the gap to the north moves in other years.
    That states differ in their level, by far more than a year changes them, is no part of it."""
    rng = np.random.default_rng(7)
    state, year = np.repeat(np.arange(24), 16), np.tile(np.arange(1995, 2011), 24)
    law = ((state < 12) & (year >= 2003)).astype(int)
    d = pd.DataFrame({"state": [f"S{i:02d}" for i in state], "year": year, "law": law,
                      "region": np.where(state < 12, "south", "north")})
    noise = rng.normal(size=len(d))
    p = {}
    for spread in (0, 10):  # the same table, without and with differences between the states
        d["wage"] = (30 + spread * np.linspace(-1, 1, 24)[(state * 7) % 24] + 1.5 * law
                     + noise).round(3)
        pair, = [x for x in run_family(d, "did").diagnostics["pairs"] if x["kind"] == "level"]
        assert pair["judged_by"] == "how much the gap moves in other periods"
        p[spread] = pair["p_value"]
    assert p[0] < 0.01 and p[10] == pytest.approx(p[0], rel=0.3)


@pytest.mark.parametrize("seed", [17, 18, 24])
def test_a_good_year_of_one_state_is_no_break(seed):
    """Interviews without any policy. Every state has years of its own that last a while, so the
    people asked in one state and year do not show how uncertain its average is."""
    rng = np.random.default_rng(seed)
    state, t = np.repeat(np.arange(24), 17 * 8), np.tile(np.repeat(np.arange(17), 8), 24)
    d = pd.DataFrame({"state": [f"S{i:02d}" for i in state], "year": 1990 + t})
    for name in ("wage", "hours"):
        own = rng.normal(size=(24, 17))
        for j in range(1, 17):
            own[:, j] = 0.6 * own[:, j - 1] + 0.8 * own[:, j]
        d[name] = (30 + rng.normal(0, 1, 24)[state] + np.cumsum(rng.normal(0, 0.2, 17))[t]
                   + 0.35 * own[state, t] + rng.normal(size=len(d))).round(3)
    r = run_family(d, "did")
    assert r.status == "null", r.reason


def test_a_case_that_could_be_checked_comes_before_one_that_could_not():
    """Two things happened in the towns: rents jumped in the second year, by far, and fares in
    the fifth. Only for the fares are there years enough to see that the towns were not
    drifting away before, so they are the find, although the rents have the smaller p-value."""
    rng = np.random.default_rng(6)
    town, year = np.repeat(np.arange(40), 7), np.tile(np.arange(2001, 2008), 40)
    urban = (town % 5 == 0).astype(int)
    d = pd.DataFrame({"town": [f"T{i:02d}" for i in town], "year": year, "urban": urban})
    for name, start, jump in (("rent", 2002, 12.0), ("fare", 2005, 2.5)):
        d[name] = (rng.normal(50, 5, 40)[town] + rng.normal(0, 1, 7)[year - 2001]
                   + jump * (urban == 1) * (year >= start) + rng.normal(0, 1, len(d))).round(2)
    r = run_family(d, "did")
    p = {(x["outcome"], x["date"]): x["p_value"] for x in r.diagnostics["pairs"]}
    assert p["rent", "2002"] < p["fare", "2005"]
    assert (r.status, r.key_numbers["outcome"], r.key_numbers["date"]) == (
        "credible", "fare", "2005"), r.reason


def test_many_columns_of_take_up_get_the_repetitions_their_correction_needs():
    """Six yes/no columns that go on and off, one of them because of an unrecorded law."""
    rng = np.random.default_rng(3)
    d = panel(effect=0.0)[["state", "year", "law", "wage"]].query("2000 <= year <= 2007")
    d = d.loc[d.index.repeat(6)].reset_index(drop=True)
    for j in range(6):
        d[f"yes{j}"] = (rng.random(len(d)) < 0.2 + 0.6 * d["law"] * (j == 5)).astype(int)
    d = d.drop(columns="law")
    found = {q: run_family(d, "did", q=q).diagnostics for q in (None, 19)}
    assert found[None]["searched"]["policies"] == ["change in yes5"]
    assert found[19]["searched"]["policies"] == []  # six times 1/20 is above 5%
    assert not any("repetitions" in c for c in found[None]["caveats"])
    assert any("at least 120 repetitions" in c for c in found[19]["caveats"])


@pytest.mark.parametrize("time, unit", [("year", "wage per year"), ("week", "wage per week")])
@pytest.mark.parametrize("recorded", [True, False])
def test_a_change_of_slope_is_given_per_unit_of_time(time, unit, recorded):
    """One of nine regions starts to pull away in period 12, by 1.5 more in every period."""
    rng = np.random.default_rng(5)
    regions, t = (
        [f"r{i}" for i in range(9)],
        np.arange(1995, 2021) - (0 if time == "year" else 1994),
    )
    since = np.clip(np.arange(t.size) - 11, 0, None)
    y = (rng.normal(20, 2, 9)[:, None] + np.cumsum(rng.normal(0.3, 0.3, t.size))
         + rng.normal(scale=0.5, size=(9, t.size)))
    y[4] += 1.5 * since
    d = pd.DataFrame({"region": np.repeat(regions, t.size), time: np.tile(t, 9), "wage": y.ravel()})
    if recorded:
        d["law"] = ((d["region"] == "r4") & (np.tile(since, 9) > 0)).astype(int)
    r = run_family(d, "did")
    trend = next(p for p in r.diagnostics["pairs"] if p["kind"] == "trend"
                 and p["group"] == "region = r4" and np.isfinite(p["effect"]))
    assert trend["effect"] == pytest.approx(1.5, abs=0.4)
    assert trend["effect_in"] == unit


# ---------------------------------------------------------------------------------------
# what is no evidence
# ---------------------------------------------------------------------------------------


def test_a_law_without_consequence_is_a_design_without_effect():
    r = run_family(panel(effect=0.0)[["state", "year", "law", "wage"]], "did")
    assert r.status == "design" and "no outcome clearly moved" in r.reason
    assert r.key_numbers["p_value"] > 0.05


def test_without_an_effect_the_verdict_rests_on_a_usable_comparison():
    """The closest of four outcomes drifted apart before the law; the next one did not."""
    d = panel(effect=0.0, seed=24)[["state", "year", "law"]]
    rng = np.random.default_rng(24)
    for k in range(4):
        d[f"y{k}"] = (rng.normal(20, 2, (24, 1)) + np.cumsum(rng.normal(0.2, 0.4, 16))
                      + rng.normal(size=(24, 16))).ravel()
    kept = {}
    r = run_family(d, "did", artifacts=kept)
    assert r.status == "design", r.reason
    assert r.diagnostics["pairs"][0]["outcome"] == "y3"
    assert "parallel before: FAILED" in r.diagnostics["pairs"][0]["checks"]
    assert (r.key_numbers["outcome"], kept["leads"][0]["outcome"]) == ("y1", "y1")
    assert r.diagnostics["checks"]["parallel before"]["passed"] is True


@pytest.mark.parametrize("family", ["did", "sc"])
def test_a_policy_without_an_outcome_to_judge_it_by_is_still_named(family):
    """A law and the days of arrest it demands. The days are zero wherever the law is not in
    force, so they cannot show what it did. "No column records a policy" was the answer."""
    start = np.where(np.arange(24) < 8, 2003 + np.arange(24) % 3, 9999)
    state, year = np.repeat(np.arange(24), 10), np.tile(np.arange(2000, 2010), 24)
    since = year - start[state]
    d = pd.DataFrame({"state": [f"S{i:02d}" for i in state], "year": year,
                      "law": (since >= 0).astype(int), "recession": (year >= 2006).astype(int),
                      "days": 30 * (since >= 0) * (1 + (state + (since >= 3)) % 4)})
    r = run_family(d, family)
    assert r.status == "inconclusive" and r.diagnostics["searched"]["policies"] == ["law"]
    assert r.reason == ("law was taken up, but no outcome can show what it did: days changes "
                        "nowhere by itself, so there is nothing to compare with")


def _counties(seed: int, effect: float, shock: float = 1.0, shares=None) -> pd.DataFrame:
    """20 states with 10 counties each. Half of the counties in three states get a law in the
    same year, or each decides for itself and ``shares`` tells how many do in every state. The
    states have good and bad years of their own."""
    rng = np.random.default_rng(seed)
    state, county, year = (x.ravel() for x in np.indices((20, 10, 12)))
    law = np.isin(state, rng.permutation(20)[:3]) & (county < 5)
    if shares is not None:
        law = (rng.random((20, 10)) < np.asarray(shares)[:, None])[state, county]
    law = (law & (year >= 6)).astype(int)
    wage = (rng.normal(20, 2, (20, 10))[state, county] + rng.normal(0, shock, (20, 12))[state, year]
            + effect * law + rng.normal(size=law.size))
    return pd.DataFrame({"county": [f"c{s:02d}{c}" for s, c in zip(state, county, strict=True)],
                         "state": [f"S{s:02d}" for s in state], "year": 2000 + year, "law": law,
                         "wage": wage})


def test_a_state_that_is_missing_in_the_first_row_is_still_known():
    """The state of some counties is not recorded in their first year."""
    d = _counties(4, 1.0)
    whole = run_family(d, "did").key_numbers
    d.loc[(d["year"] == 2000) & d["county"].str.endswith(("1", "7")), "state"] = None
    r = run_family(d, "did")
    k = r.key_numbers
    assert (k["n_treated"], k["n_control"]) == (15, 15)
    assert r.diagnostics["caveats"][-1].endswith("in values of state where all or none have it")
    assert k["effect"] == pytest.approx(whole["effect"], abs=0.1) and k["p_value"] <= 0.05


def test_what_happens_to_a_whole_state_is_not_the_law_of_its_counties():
    """15 counties, but three states: good years are shared by a state. Counting counties, one
    in eight of these tables was "credible" without any effect."""
    for seed in (102, 105, 106, 109):
        r = run_family(_counties(seed, 0.0), "did", seed=seed)
        assert r.status == "design" and r.key_numbers["n_treated"] == 15, r.reason
    r = run_family(_counties(4, 1.0), "did")
    k = r.key_numbers
    assert r.status == "credible" and (k["n_treated"], k["n_control"]) == (15, 15), r.reason
    assert "than the units without it in the same state imply" in r.reason
    assert k["ci_low"] < 1.0 < k["ci_high"]


def test_one_county_that_the_user_named_is_compared_with_all_others():
    """Its state has five counties without the law, too few for a test. Handing the date to every
    other county in turn is fair as well: their states have good and bad years, too."""
    d = _counties(4, 6.0)
    name = d["county"][d["law"] == 1].iloc[0]
    r = run_family(d, "did", treated_unit=name)
    k = r.key_numbers
    assert r.status == "credible" and k["group"] == f"county = {name}", r.reason
    assert (k["n_treated"], k["n_control"]) == (1, 185)
    assert not any("in the same state" in c for c in r.diagnostics["caveats"])


def test_a_trait_is_no_place():
    """"The units without it in the same urban" is no English."""
    d = _counties(0, 1.5, shock=0.0, shares=np.repeat([0.1, 0.8], 10))
    d["urban"] = (d.pop("state") >= "S10").astype(int)
    r = run_family(d, "did")
    assert "than the units without it with the same value of urban imply" in r.reason, r.reason
    assert (
        "is only compared with others with the same value of urban." in r.diagnostics["caveats"][1]
    )


def test_an_outcome_that_nobody_else_in_the_state_has_cannot_be_judged():
    """The wages of the counties without the law are only known in other states."""
    d = _counties(4, 1.0)
    d.loc[d["state"].isin(d["state"][d["law"] == 1]) & d["county"].str[-1].ge("5"), "wage"] = np.nan
    r = run_family(d, "did")
    assert r.status == "inconclusive" and not r.key_numbers
    assert "too few comparison units in the same state" in r.reason, r.reason


def test_counties_that_mostly_follow_their_state_are_compared_inside_it():
    """Each county decides for itself, but nearly all do in some states and hardly any in others.
    Two in five of these tables were "already drifting" without any reason, and with fewer and
    larger states a third was "significant" at 5%."""
    shares, results = np.linspace(0.05, 0.95, 20), []
    for seed in range(12):
        results.append(run_family(_counties(seed, 0.0, shares=shares), "did", seed=seed))
    assert [r.status for r in results].count("design") >= 10
    assert results[0].diagnostics["caveats"][1:] == [
        "law: more common in some values of state than in others, so every county is only compared "
        "with others in the same state. Whatever else happened there moved both sides",
        "law: left out 10 of its 89 treated county values and 30 of the 111 others, in values of "
        "state where all or none have it"]
    found: dict = {}
    r = run_family(_counties(0, 0.8, shares=shares), "did", artifacts=found)
    k, own = r.key_numbers, found["leads"][0]["unit_effects"]
    assert r.status == "credible" and k["ci_low"] < 0.8 < k["ci_high"], r.reason
    assert len(own["unit"]) == k["n_treated"] + k["n_control"] == own["treated"].size
    assert np.mean(own["effect"][own["treated"]]) == pytest.approx(0.8, abs=0.3)
    assert np.mean(own["effect"][~own["treated"]]) == pytest.approx(0.0, abs=0.1)


@pytest.mark.parametrize("effect, boom", [(1.5, 0.0), (0.0, 1.5)])
def test_a_boom_in_the_south_is_not_the_law_of_its_states(effect, boom):
    """Eight of the twelve states of one region pass a law. If the whole region booms, so do its
    other four states."""
    rng, (state, year) = np.random.default_rng(3), (x.ravel() for x in np.indices((48, 16)))
    law, south = (state < 8) & (year >= 8), (state < 12) & (year >= 8)
    d = pd.DataFrame({"state": [f"s{i:02d}" for i in state], "year": 1990 + year,
                      "region": np.array(["south", "north", "east", "west"])[state // 12],
                      "law": law.astype(int), "wage": rng.normal(20, 2, 48)[state] + effect * law
                      + boom * south + rng.normal(size=state.size)})
    r = run_family(d, "did")
    assert (
        "every state is only compared with others in the same region" in r.diagnostics["caveats"][1]
    )
    assert (r.key_numbers["n_treated"], r.key_numbers["n_control"]) == (8, 4)
    assert r.status == ("credible" if effect else "design"), r.reason


@pytest.mark.parametrize("effect, boom", [(5.0, 0.0), (0.0, 5.0)])
def test_three_of_five_states_of_a_region_are_compared_with_the_other_two(effect, boom):
    """So few that no exchange of dates can tell. Then the gap to the other states has to jump, but
    again only to those of the same region."""
    rng, (state, year) = np.random.default_rng(3), (x.ravel() for x in np.indices((50, 16)))
    law, south = (state < 3) & (year >= 8), (state < 5) & (year >= 8)
    d = pd.DataFrame({"state": [f"s{i:02d}" for i in state], "year": 1990 + year,
                      "region": [f"r{i // 5}" for i in state], "law": law.astype(int),
                      "wage": rng.normal(20, 2, 50)[state] + effect * law + boom * south
                      + rng.normal(size=state.size)})
    r = run_family(d, "did")
    assert (
        "every state is only compared with others in the same region" in r.diagnostics["caveats"][1]
    )
    assert (r.key_numbers["n_treated"], r.key_numbers["n_control"]) == (3, 2), r.key_numbers
    assert r.status == ("credible" if effect else "design"), r.reason


def test_a_change_for_everybody_has_nobody_to_compare_with():
    d = panel(effect=0.0)
    d["wage"] += 3.0 * d["post"]
    r = run_family(d[["state", "year", "post", "wage"]], "did")
    assert r.status == "inconclusive" and "no comparison group" in r.reason
    assert "no group's outcome left the path of the others" in r.reason


def test_a_change_for_everybody_does_not_end_the_search():
    """Every table with a column for the recession, or one per year, was sent back with "no
    comparison group", whatever else had happened in it."""
    d = panel(effect=0.0)
    d["wage"] += 8.0 * ((d["state"] == "s05") & (d["year"] >= 2001))
    r = run_family(d[["state", "year", "post", "wage"]], "did", q=None)
    assert r.status == "credible", r.reason
    assert (r.key_numbers["group"], r.key_numbers["date"]) == ("state = s05", "2001")
    assert r.diagnostics["searched"]["changed_for_everybody"] == ["post"]
    assert r.reason.endswith("The table does not say what happened there at that time.")


def test_a_search_that_finds_nothing_says_so_and_shows_the_closest_case():
    """No policy is recorded and no state broke away: that is a result, not a missing test."""
    kept = {}
    r = run_family(panel(effect=0.0)[["state", "year", "wage"]], "did", q=None, artifacts=kept)
    assert r.status == "null" and "no group's outcome left the path" in r.reason
    assert r.key_numbers["n_pairs"] == 72  # 24 states, a jump, a change of slope or a spell
    assert np.isfinite(r.key_numbers["effect"]) and len(kept["leads"]) == 1


@pytest.mark.parametrize("moved, words", [
    (False, "no group's take-up of voucher changed unlike that of the others (corrected p = "),
    (True, "take-up of voucher changed in state = s01, s04, s07 or 3 more in 2004 (corrected p = "),
])
def test_what_became_of_a_declared_treatment_is_said(moved, words):
    """The answer was about outcomes only, as if nobody had asked about the vouchers. In the
    second table four of the six states used them more in the year before the change."""
    d, rng = panel(effect=0.0), np.random.default_rng(1)
    early = d["state"].isin(ADOPTERS[:4]) & (d["year"] == 2003)
    d["voucher"] = rng.normal(0.4, 0.05, len(d)) + moved * (0.5 * d["law"] + 0.25 * early)
    r = run_family(d[["state", "year", "voucher", "wage"]], "did", treatment="voucher", q=99)
    assert r.status == "null", r.reason
    assert r.reason.startswith(words) and ", and no group's outcome left" in r.reason
    assert ("moved there before" in r.reason) == moved


@pytest.mark.parametrize("seed", [203, 141, 55, 233])
def test_a_state_that_moves_no_more_than_the_others_is_no_evidence(seed):
    """Capital stocks wander smoothly and apart. One state's turn can be sharp for its own
    history and still be of a size that many states show."""
    rng = np.random.default_rng(seed)
    growth = 0.03 + 0.01 * rng.normal(size=(24, 1)) + np.cumsum(
        0.004 * rng.normal(size=(24, 16)), axis=1)
    d = panel()[["state", "year"]].assign(
        capital=np.exp(np.cumsum(growth, axis=1) + rng.normal(9, 1, (24, 1))).ravel())
    r = run_family(d, "did", q=None)
    assert r.status == "null" and r.key_numbers["p_value"] <= 0.05
    assert r.diagnostics["checks"]["placebo groups"]["passed"] is False
    assert "left the path of the others in" in r.reason


def test_groups_that_drift_apart_are_not_an_effect():
    r = run_family(panel(effect=0.0, drift=0.3)[["state", "year", "law", "wage"]], "did")
    assert r.status == "null", r.reason
    assert "drifting away before" in r.reason


def test_bad_years_for_everybody_leave_open_whose_take_up_changed():
    """Vouchers rise by half in six states, on top of ups and downs of that size everywhere."""
    d, rng = panel(effect=0.0), np.random.default_rng(1)
    for size in (0.0, 0.5):
        d["voucher"] = (0.5 * d["law"] + rng.normal(0, 0.05, len(d))
                        + size * rng.normal(size=16)[d["year"] - 1995])
        r = run_family(d[["state", "year", "voucher", "wage"]], "did", treatment="voucher", q=19)
        doubts = [c for c in r.diagnostics["caveats"] if "it may be the others that changed" in c]
        assert len(doubts) == (size > 0)
        assert all(c.startswith("voucher in state = ") for c in doubts)


def test_a_single_state_that_took_up_more_is_named_not_tested():
    """Its change stays in all draws of the simulation test, whose p-value looked like a no."""
    d, rng = panel(effect=0.0), np.random.default_rng(1)
    d["voucher"] = (rng.normal(0.4, 0.05, len(d))
                    + 0.5 * ((d["state"] == "s05") & (d["year"] >= 1999)))
    r = run_family(d[["state", "year", "voucher", "wage"]], "did", treatment="voucher", q=39)
    words = "named, not tested"
    assert "take-up of voucher changed in state = s05 in 1999, but this is " + words in r.reason
    assert any(c.startswith("voucher: changed in state = s05 in 1999. This is " + words)
               for c in r.diagnostics["caveats"])
    scan, = r.diagnostics["searched"]["take_up_scans"]
    assert "only one unit changed" in scan["not_tested"] and scan["corrected_p"] is None


@pytest.mark.parametrize("noise, sure", [(0.02, True), (0.25, False)])
def test_a_group_that_may_have_moved_early_is_used_with_that_caveat(noise, sure):
    """With much noise the quiet check lets an early move of more than half of the change pass."""
    d, rng = panel(), np.random.default_rng(3)
    d["voucher"] = 0.5 * d["law"] + rng.normal(0, noise, len(d))
    r = run_family(d[["state", "year", "voucher", "wage"]], "did", treatment="voucher", q=39)
    scan, = r.diagnostics["searched"]["take_up_scans"]
    assert scan["corrected_p"] <= 0.05 and scan["quiet_before"] is True
    words = "was quiet before 2004, but an earlier move"
    said = [c for c in r.diagnostics["caveats"] if words in c]
    assert len(said) == (not sure), r.diagnostics["caveats"]


def test_a_column_that_could_not_describe_who_took_up_says_so():
    d, rng = panel(effect=0.0), np.random.default_rng(1)
    d["voucher"] = 0.5 * d["law"] + rng.normal(0, 0.05, len(d))
    d["paid_by"] = rng.choice(["state", "city", "nobody"], len(d))
    r = run_family(d[["state", "year", "voucher", "wage", "paid_by"]], "did",
                   treatment="voucher", q=19)
    assert [c for c in r.diagnostics["caveats"] if "to describe the group" in c] == [
        "voucher: not used to describe the group, because the values change within a unit: paid_by"]


def test_a_take_up_that_could_not_be_searched_completely_says_so():
    d, rng = panel(effect=0.0), np.random.default_rng(1)
    d["voucher"] = 0.5 * d["law"] + rng.normal(0, 0.05, len(d))
    names = d["state"].unique()
    for column in ("river", "party", "coast"):  # with twelve values each for the 24 states
        values = rng.permutation(24) % 12
        d[column] = d["state"].map({s: f"{column}{v:02d}" for s, v in zip(names, values)})
    r = run_family(d[["state", "year", "voucher", "wage", "river", "party", "coast"]], "did",
                   treatment="voucher", q=19)
    said = [c for c in r.diagnostics["caveats"] if "search not complete" in c]
    assert len(said) == 1 and said[0].startswith("voucher: search not complete: ")


@pytest.mark.parametrize("n_units, words", [(12, "with so few units"), (6, "too few units")])
def test_too_few_units_say_nothing_either_way(n_units, words):
    """One of 12 units: the largest effect of all is still only p = 1/12. The size of the
    change is reported all the same."""
    d = panel(effect=6.0)
    keep = [ADOPTERS[0], *[s for s in STATES if s not in ADOPTERS][: n_units - 1]]
    d = d[d["state"].isin(keep) & d["year"].between(2000, 2007)]
    d = pd.concat([d, d], ignore_index=True)  # two people each, to have enough rows
    r = run_family(d[["state", "year", "law", "wage"]], "did")
    assert r.status == "inconclusive" and words in r.reason
    assert r.key_numbers["effect"] == pytest.approx(6.0, abs=1.5)


@pytest.mark.parametrize("effect", [0.0, 6.0])
def test_one_state_with_one_row_a_year_still_gets_an_effect(effect):
    """14 rows are too few to judge the gap by its own past, and with a second outcome chance
    alone reaches p = 2/19. The answer was the first half of this, without any effect."""
    d = panel(effect=effect)
    d = d[~d["state"].isin(ADOPTERS[1:]) & (d["year"] >= 1996)]
    d["gdp"] = np.random.default_rng(1).normal(size=len(d))
    r = run_family(d[["state", "year", "law", "gdp", "wage"]], "did")
    assert r.status == "inconclusive" and "with so few units and 2 pairs tried" in r.reason
    effects = {p["outcome"]: p["effect"] for p in r.diagnostics["pairs"]}
    assert effects["wage"] == pytest.approx(effect, abs=1.5) and np.isfinite(effects["gdp"])


def test_noise_policies_are_rarely_credible():
    """Six policies without any effect in each of 12 tables: at most two false alarms."""
    status = Counter()
    for seed in range(12):
        rng = np.random.default_rng(100 + seed)
        d = panel(effect=0.0, seed=seed, persistent=0.7)[["state", "year", "wage"]]
        for j in range(6):
            who = rng.choice(STATES, 7, replace=False)
            d[f"law{j}"] = (d["state"].isin(who) & (d["year"] >= rng.integers(1999, 2008))
                            ).astype(int)
        status[run_family(d, "did", seed=seed).status] += 1
    assert status["credible"] <= 2 and status["failed"] == 0


# ---------------------------------------------------------------------------------------
# all pairs, one correction, and what the user declared
# ---------------------------------------------------------------------------------------


def test_every_policy_meets_every_outcome_with_one_correction():
    rng = np.random.default_rng(4)
    d = panel()
    d["ban"] = (d["state"].isin(STATES[0:20:4]) & (d["year"] >= 2001)).astype(int)
    for j in range(4):
        d[f"other{j}"] = rng.normal(size=len(d))
    r = run_family(d[["state", "year", "ban", "law", "other0", "other1", "other2", "other3",
                      "wage"]], "did")
    rows = pd.DataFrame(r.diagnostics["pairs"])
    assert set(zip(rows["policy"], rows["outcome"], strict=True)) == {
        (p, o) for p in ("law", "ban") for o in ("other0", "other1", "other2", "other3", "wage")}
    assert np.all(rows["corrected_p"] >= rows["p_value"] - 1e-12)
    assert r.status == "credible"
    assert (r.key_numbers["policy"], r.key_numbers["outcome"]) == ("law", "wage")
    assert r.key_numbers["n_pairs"] == 10


def test_policies_and_groups_are_read_without_the_outcome():
    d = panel()[["state", "year", "treated", "post", "wage"]]
    shuffled = d.assign(wage=np.random.default_rng(5).permutation(d["wage"]))
    a, b = (run_family(x, "did").diagnostics for x in (d, shuffled))
    assert a["searched"]["policies"] == b["searched"]["policies"]
    assert a["columns"] == b["columns"]


def test_a_state_with_the_law_from_the_start_is_set_aside():
    d = panel()
    d.loc[d["state"] == "s23", "law"] = 1
    r = run_family(d[["state", "year", "law", "wage"]], "did")
    assert r.status == "credible"
    assert (r.key_numbers["n_treated"], r.key_numbers["n_control"]) == (6, 17)
    assert any("1 of the state values left out" in c for c in r.diagnostics["caveats"])


def test_a_declared_unit_and_date_compare_with_untreated_units_only():
    """s01 is declared; the five other adopters must not serve as its comparison."""
    d = panel()[["state", "year", "law", "wage"]]
    r = run_family(d, "did", treated_unit="s01", t0=2004.0, unit="state", time="year")
    assert r.key_numbers["n_treated"] == 1
    assert r.key_numbers["policy"] == "declared treatment"
    assert r.key_numbers["group"] == "state = s01" and r.key_numbers["date"] == "2004"
    assert r.key_numbers["effect"] == pytest.approx(3.0, abs=1.0)


def test_the_figure_data_belong_to_the_reported_pair():
    art: dict = {}
    r = run_family(panel()[["state", "year", "law", "wage"]], "did", artifacts=art)
    lead = art["leads"][0]
    assert lead["row"]["policy"] == r.key_numbers["policy"] == "law"
    assert lead["effect"] == r.key_numbers["effect"]
    after = lead["event_time"] >= 0
    gap = np.average(lead["gap"][after], weights=lead["gap_n"][after])
    assert gap == pytest.approx(r.key_numbers["effect"])
    np.testing.assert_allclose(lead["treated"] - lead["expected"], lead["gap"], atol=1e-9)
    units = lead["unit_effects"]
    assert np.sum(units["treated"]) == 6 and len(units["unit"]) == 24
    assert np.mean(units["effect"][units["treated"]]) == pytest.approx(gap)
    assert abs(np.mean(units["effect"][~units["treated"]])) < 0.5


def test_figures_are_drawn_from_the_reported_pair(tmp_path):
    pytest.importorskip("matplotlib")
    art: dict = {}
    run_family(panel()[["state", "year", "law", "wage"]], "did", artifacts=art)
    figures, reason = render_family_figures("did", art, tmp_path)
    assert reason is None and list(figures) == [
        "A rise in wage once law switches on", "The change in wage of every single state"]
    assert all((tmp_path / f).exists() for f in figures.values())
