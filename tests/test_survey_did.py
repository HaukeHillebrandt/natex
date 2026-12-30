"""The difference-in-differences family: every layout, every policy, every outcome."""

from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd
import pytest
from survey_helpers import run_family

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


def test_two_waves_of_shops():
    """The textbook table: 60 shops, one state raises the minimum wage between two visits."""
    rng = np.random.default_rng(1)
    d = pd.DataFrame([(f"shop{i:02d}", "NJ" if i < 20 else "PA", w)
                      for i in range(60) for w in (1992, 1993)], columns=["shop", "state", "wave"])
    d["law"] = ((d["state"] == "NJ") & (d["wave"] == 1993)).astype(int)
    d["staff"] = np.repeat(rng.normal(20, 3, 60), 2) + 4 * d["law"] + rng.normal(0, 1.5, 120)
    r = run_family(d, "did")
    assert r.status == "credible", r.reason
    assert r.key_numbers["ci_low"] < 4.0 < r.key_numbers["ci_high"]
    # sixty shops, but only two states: that must be said
    assert any("only two values" in c for c in r.diagnostics["caveats"])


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
    alone = next(c for c in r.diagnostics["checks"].items() if c[0] == "no single group")
    assert alone[1]["passed"] is True


def test_a_dose_set_by_rule_gives_the_effect_per_unit_of_dose():
    d = panel(effect=-5.0)
    d["min_wage"] = 5 + 0.1 * (d["year"] - 1995) + 2.5 * d["law"]
    r = run_family(d[["state", "year", "min_wage", "wage"]], "did")
    assert r.status == "credible", r.reason
    assert r.key_numbers["policy"] == "higher min_wage"
    assert r.key_numbers["dose"] == pytest.approx(2.5)
    assert r.key_numbers["effect_per_dose"] == pytest.approx(-2.0, abs=0.25)


def test_the_helper_columns_of_a_published_panel_do_not_get_in_the_way():
    """Such tables carry dummies for every year and state, the change and the lag of the
    policy, logs and trends. All of them used to be crossed and tested as policies."""
    d = panel()
    by = d.groupby("state")["law"]
    d = d.assign(claw=by.diff(), law_1=by.shift(1), t=d["year"] - 1994,
                 since=(d["year"] - 2003).clip(lower=0) * d["law"], area=d["state"].str[1:],
                 age=d["year"] - 1950 + d["state"].str[1:].astype(int), code=3 + 4 * d["law"],
                 **{f"y{y}": (d["year"] == y).astype(int) for y in YEARS[1:]},
                 **{f"d_{s}": (d["state"] == s).astype(int) for s in STATES})
    r = run_family(d.drop(columns=["treated", "post"]), "did")
    assert r.status == "credible", r.reason
    assert r.diagnostics["searched"]["policies"] == ["law"]
    assert [p["outcome"] for p in r.diagnostics["pairs"]] == ["wage"]
    k = r.key_numbers
    assert (k["date"], k["n_treated"], k["n_control"], k["n_pairs"]) == ("2004", 6, 18, 1)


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


def test_take_up_without_a_recorded_policy_is_searched():
    """Only take-up is recorded, by some people and not others: the scan names who and when."""
    rng = np.random.default_rng(3)
    d = panel(effect=0.0)
    d = d.loc[d.index.repeat(6)].reset_index(drop=True)
    d["insured"] = (rng.random(len(d)) < 0.2 + 0.6 * d["law"]).astype(int)
    d["wage"] = d["wage"] + 5 * d["insured"] + rng.normal(0, 1, len(d))
    r = run_family(d[["state", "year", "insured", "wage"]], "did", q=19)
    k = r.key_numbers
    assert r.status == "credible", r.reason
    assert (k["policy"], k["date"], k["n_treated"]) == ("change in insured", "2004", 6)
    assert k["dose"] == pytest.approx(0.6, abs=0.05)
    assert k["effect_per_dose"] == pytest.approx(5.0, abs=0.8)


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
    regions, t = [f"r{i}" for i in range(9)], np.arange(1995, 2021) - (0 if time == "year" else 1994)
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


def test_a_change_for_everybody_has_nobody_to_compare_with():
    d = panel(effect=0.0)
    d["wage"] += 3.0 * d["post"]
    r = run_family(d[["state", "year", "post", "wage"]], "did")
    assert r.status == "inconclusive" and "no comparison group" in r.reason


def test_a_search_that_finds_nothing_says_so_and_shows_the_closest_case():
    """No policy is recorded and no state broke away: that is a result, not a missing test."""
    kept = {}
    r = run_family(panel(effect=0.0)[["state", "year", "wage"]], "did", q=None, artifacts=kept)
    assert r.status == "null" and "no group's outcome left the path" in r.reason
    assert r.key_numbers["n_pairs"] == 48  # 24 states, a jump or a change of slope
    assert np.isfinite(r.key_numbers["effect"]) and len(kept["leads"]) == 1


@pytest.mark.parametrize("seed", [234, 151, 187])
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
    assert any("left out" in c for c in r.diagnostics["caveats"])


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
    from natex.survey.figures import render_family_figures

    art: dict = {}
    run_family(panel()[["state", "year", "law", "wage"]], "did", artifacts=art)
    figures, reason = render_family_figures("did", art, tmp_path)
    assert reason is None and set(figures) == {"pretrend", "effect_forest"}
    assert all((tmp_path / f).exists() for f in figures.values())
