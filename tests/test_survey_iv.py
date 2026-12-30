"""The instrument family of the survey: what it calls a finding, and what it refuses to.

Rates quoted in comments are shares of simulated tables, before and after the repair.
"""

import itertools

import numpy as np
import pandas as pd
import pytest

from natex.data.parse import typed_frame
from natex.intake.analyst import study
from natex.survey.families.iv import run_iv
from natex.survey.registry import DeclaredInputs


def _run(df, instruments, seed=0, art=None, **declared):
    df, _ = typed_frame(df)
    rng = np.random.default_rng(seed)
    return run_iv(df, study(df, rng=rng), DeclaredInputs(instruments=list(instruments), **declared),
                  None, None, rng, None, {} if art is None else art)


def _lottery(rng, effect=0.0, n=1200, by_parents=0.0, silent_losers=0.0):
    """A school lottery with covariates, missing scores and unobserved talent."""
    parents, talent = rng.integers(8, 19, n), rng.normal(size=n)
    won = (rng.random(n) < 0.5 + by_parents * (parents - 13)).astype(int)
    attended = (1.3 * won + 0.8 * talent + rng.normal(size=n) > 0.7).astype(int)
    math = 50 + 10 * (0.7 * talent + 0.7 * rng.normal(size=n) + effect * attended)
    math += 1.5 * (parents - 13)
    math[rng.random(n) < 0.08 + silent_losers * (1 - won)] = np.nan
    return pd.DataFrame({
        "age": rng.integers(10, 16, n), "income": np.exp(rng.normal(10, 0.7, n)).round(),
        "female": rng.choice(["yes", "no"], n), "region": rng.choice(["north", "south", "east"], n),
        "parents_years": parents, "won_lottery": won, "attended": attended, "math": math.round(1)})


DECLARED = {"treatment": "attended", "outcomes": ["math"]}


def test_a_lottery_with_an_effect_is_credible_and_says_what_it_rests_on():
    art = {}
    r = _run(_lottery(np.random.default_rng(1), effect=1.0), ["won_lottery"], art=art, **DECLARED)
    assert r.status == "credible", r.reason
    k = r.key_numbers
    assert k["ar_ci_low"] < 10 < k["ar_ci_high"] and k["ar_q"] < 0.001 and k["first_stage_F"] > 100
    assert k["n_estimation"] == 1200 and k["n_discovery"] == 0  # nothing had to be picked
    assert "attended is 0.4" in r.reason and "higher where won_lottery is 1" in r.reason
    assert "None of the 5 other columns moves with won_lottery" in r.reason
    assert "No table can show that attended is the only way from won_lottery to math" in r.reason
    assert "would be enough to explain the result away" in r.reason
    # a direct effect of that size on math removes the significance and no more
    assert 0 < k["direct_effect_to_explain"] < 10 * 0.45
    assert k["direct_effect_to_explain_sd"] == pytest.approx(
        k["direct_effect_to_explain"] / np.nanstd(_lottery(np.random.default_rng(1), 1.0).math), rel=0.02)
    # what a figure needs
    first, second = art["first_stage"], art["reduced_form"]
    assert first["x"].tolist() == second["x"].tolist() == [0, 1]
    assert np.diff(first["mean"])[0] == pytest.approx(0.45, abs=0.1)
    assert np.diff(second["mean"])[0] == pytest.approx(np.diff(second["line"][1])[0])
    assert (second["low"] < second["mean"]).all() and (second["mean"] < second["high"]).all()
    assert [m["role"] for m in art["moved"][:3]] == ["treatment", "outcome", "not moved"]


def test_false_alarms_and_detection_on_lottery_tables():
    # Without an effect the old family called every one of these tables credible.
    rng = np.random.default_rng(2)
    quiet = [_run(_lottery(rng), ["won_lottery"], **DECLARED).status for _ in range(60)]
    assert quiet.count("credible") <= 5  # 0.05 nominal
    assert quiet.count("design") >= 48
    loud = [_run(_lottery(rng, 0.7), ["won_lottery"], **DECLARED).status for _ in range(30)]
    assert loud.count("credible") >= 24


def test_a_lottery_with_unequal_odds_names_the_column_and_compares_within_it():
    r = _run(_lottery(np.random.default_rng(3), by_parents=0.05), ["won_lottery"], **DECLARED)
    assert r.status == "inconclusive"
    assert "But won_lottery also moves parents_years" in r.reason
    assert "among rows with the same parents_years it is" in r.reason
    assert "declare it as an outcome" in r.reason
    assert r.diagnostics["other_columns"]["moved"].keys() == {"parents_years"}


def test_a_lottery_that_decides_who_reports_a_score_is_inconclusive():
    r = _run(_lottery(np.random.default_rng(4), silent_losers=0.2), ["won_lottery"], **DECLARED)
    assert r.status == "inconclusive" and "whether math is reported" in r.reason


def test_without_declared_outcomes_two_moved_columns_leave_the_question_open():
    df = _lottery(np.random.default_rng(5), effect=1.0)
    df["reading"] = df.math + np.random.default_rng(6).normal(0, 6, len(df))
    r = _run(df, ["won_lottery"])
    assert r.status == "inconclusive"
    assert "But won_lottery moves" in r.reason and "math" in r.reason and "reading" in r.reason
    assert "Declare the outcomes" in r.reason
    assert _run(df, ["won_lottery"], outcomes=["math", "reading"]).status == "credible"


def test_the_order_of_the_columns_does_not_change_the_answer():
    # Old: 8 of the 24 orders credible, 8 null (the treatment was "urban"), 8 asked for input
    # (the voucher itself was taken for the treatment).
    rng = np.random.default_rng(7)
    voucher, ability = rng.integers(0, 2, 1500), rng.normal(size=1500)
    private = (1.2 * voucher + 0.7 * ability + rng.normal(size=1500) > 0.8).astype(int)
    df = pd.DataFrame({
        "voucher": voucher, "private_school": private, "urban": rng.integers(0, 2, 1500),
        "test_score": 0.8 * private + ability + rng.normal(size=1500)})
    results = [_run(df[list(order)], ["voucher"]) for order in itertools.permutations(df)]
    assert {r.status for r in results} == {"credible"}
    assert {(r.diagnostics["treatment"], r.diagnostics["outcome"]) for r in results} == {
        ("private_school", "test_score")}
    assert len({r.key_numbers["tau"] for r in results}) == 1


def test_the_seed_does_not_change_the_answer_of_a_single_instrument():
    rng = np.random.default_rng(8)
    z, u = rng.normal(size=(2, 500))
    d = (0.35 * z + u + rng.normal(size=500) > 0).astype(int)
    df = pd.DataFrame({"y": 3 * d + u + rng.normal(size=500), "d": d, "z": z})
    results = [_run(df, ["z"], seed=s) for s in range(6)]
    assert len({(r.status, r.key_numbers["tau"]) for r in results}) == 1


def _states(rng, n_states, size):
    """A useless instrument with one value per state; states differ in take-up and outcome."""
    s = np.repeat(np.arange(n_states), size)
    a, u = rng.normal(0, 0.7, n_states)[s], rng.normal(size=s.size)
    d = (a + u + rng.normal(size=s.size) > 0).astype(int)
    return pd.DataFrame({"y": d + 1.5 * u + a + rng.normal(size=s.size), "d": d,
                         "state": [f"s{k}" for k in s], "z": rng.normal(size=n_states)[s]})


def test_noise_that_is_shared_by_whole_states_is_no_finding():
    # Old: credible in 0.50 of these tables, with an effect of about 5 where the truth is 1.
    rng = np.random.default_rng(9)
    results = [_run(_states(rng, 20, 250), ["z"]) for _ in range(15)]
    assert {r.status for r in results} <= {"inconclusive", "design"}
    assert results[0].diagnostics["level"]["n_groups"] == 20
    few = _run(_states(rng, 7, 150), ["z"])
    assert few.status == "inconclusive" and "only 7 independent draws" in few.reason


def _distance(rng, n=1200, by_wealth=1.0):
    wealth, lottery = rng.normal(size=n), rng.integers(0, 2, n)
    distance = 20 - 5 * by_wealth * wealth + rng.normal(0, 6, n)
    college = wealth + 1.2 * lottery - 0.05 * distance + rng.normal(size=n) > -0.6
    return pd.DataFrame({"log_wage": 1.2 * wealth + rng.normal(size=n),
                         "college": college.astype(int), "lottery": lottery,
                         "distance_km": distance})


def test_instruments_that_contradict_each_other_are_no_finding():
    # The lottery is valid, distance follows wealth; the true effect is zero. Old: credible always.
    r = _run(_distance(np.random.default_rng(10)), ["lottery", "distance_km"],
             treatment="college", outcomes=["log_wage"])
    assert r.status == "null"
    assert "contradict each other" in r.reason and "distance_km alone gives" in r.reason
    assert set(r.diagnostics["each_instrument"]) == {"lottery", "distance_km"}
    fine = _run(_distance(np.random.default_rng(10), by_wealth=0), ["lottery", "distance_km"],
                treatment="college", outcomes=["log_wage"])
    assert fine.status == "design" and "2 instruments agree" in fine.reason


def test_an_impossible_effect_and_an_open_direction_are_no_finding():
    # z follows the same hidden cause as d and y; d does nothing. Old: credible always.
    rng = np.random.default_rng(11)
    u = rng.normal(size=1000)
    df = pd.DataFrame({"y": 1.5 * u + rng.normal(size=1000), "z": u + rng.normal(size=1000),
                       "d": (u + rng.normal(size=1000) > 0).astype(int)})
    r = _run(df, ["z"], treatment="d", outcomes=["y"])
    assert r.status == "null" and "more than all the variation of y" in r.reason
    r = _run(df, ["z"])
    assert r.status == "inconclusive" and "Declare the treatment" in r.reason
    verdicts = {(q["treatment"], q["outcome"]): q["verdict"] for q in r.diagnostics["pairs"]}
    assert verdicts == {("y", "d"): "inconclusive", ("d", "y"): "inconclusive"}


@pytest.mark.parametrize("as_text", [True, False])
def test_judges_are_an_instrument_as_names_and_as_numbers(as_text):
    # Old: "not numeric" for names; for numbers mostly "no instrument selected".
    rng = np.random.default_rng(12)
    j, u = rng.integers(0, 30, 3000), rng.normal(size=3000)
    held = (rng.normal(0, 0.8, 30)[j] + u + rng.normal(size=3000) > 0).astype(int)
    df = pd.DataFrame({"score": -held + u + rng.normal(size=3000), "held": held,
                       "judge": [f"J{k}" for k in j] if as_text else j})
    art = {}
    r = _run(df, ["judge"], art=art, treatment="held", outcomes=["score"])
    assert r.status == "credible", r.reason
    assert r.key_numbers["n_groups"] == 30 and r.key_numbers["ar_ci_low"] < -1 < r.key_numbers["ar_ci_high"]
    assert "the other rows of the same judge" in r.reason
    assert art["first_stage"]["x"].size == 30  # one dot per judge
    assert (art["first_stage"]["label"][0].startswith("J")) == as_text


def test_a_measured_treatment_needs_no_yes_no_column():
    # Years of schooling, moved by tuition; a yes/no column that has nothing to do with it.
    rng = np.random.default_rng(13)
    tuition, u = rng.normal(size=(2, 2000))
    years = 12 + 0.8 * tuition + u + rng.normal(size=2000)
    df = pd.DataFrame({"lwage": 0.3 * years + 0.3 * u + rng.normal(0, 0.4, 2000),
                       "educ_years": years, "female": rng.integers(0, 2, 2000), "tuition": tuition})
    for declared in ({}, {"treatment": "educ_years", "outcomes": ["lwage"]}):
        r = _run(df, ["tuition"], **declared)
        assert r.status == "credible", r.reason
        assert r.diagnostics["treatment"] == "educ_years" and "per unit of educ_years" in r.reason
        assert r.key_numbers["ar_ci_low"] < 0.3 < r.key_numbers["ar_ci_high"]


def test_arms_of_a_trial_are_encoded():
    rng = np.random.default_rng(14)
    arm, u = rng.choice(["control", "letter", "call"], 1500), rng.normal(size=1500)
    push = np.select([arm == "letter", arm == "call"], [0.8, 1.4], 0.0)
    took = (push + u + rng.normal(size=1500) > 0.8).astype(int)
    df = pd.DataFrame({"saved": 1.5 * took + u + rng.normal(size=1500), "enrolled": took, "arm": arm})
    r = _run(df, ["arm"], treatment="enrolled", outcomes=["saved"])
    assert r.status == "credible", r.reason
    assert len(r.diagnostics["selected"]) == 2 and r.key_numbers["j_p"] is not None


def test_a_weak_or_outcomeless_instrument_says_nothing_either_way():
    rng = np.random.default_rng(15)
    df = _lottery(rng, effect=1.0)
    df["coin"] = rng.integers(0, 2, len(df))
    r = _run(df, ["coin"], **DECLARED)
    assert r.status == "inconclusive" and "at least 10 is needed" in r.reason
    r = _run(df[["won_lottery", "attended"]], ["won_lottery"])
    assert r.status == "inconclusive" and "no column that could be its outcome" in r.reason
    assert r.no_figure_reason
    r = _run(df, ["nowhere"], **DECLARED)
    assert r.status == "needs_input" and "nowhere is not in the table" in r.reason
