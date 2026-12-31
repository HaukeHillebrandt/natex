"""The instrument family of the survey: what it calls a finding, and what it refuses to.

Rates quoted in comments are shares of simulated tables, before and after the repair.
"""

import itertools
import re

import numpy as np
import pandas as pd
import pytest

from natex.data.parse import typed_frame
from natex.intake.analyst import study
from natex.iv.study import binned
from natex.survey.families.iv import run_iv
from natex.survey.registry import DeclaredInputs


def _run(df, instruments, seed=0, art=None, **declared):
    rng = np.random.default_rng(seed)
    return run_iv(typed_frame(df)[0], study(df, rng=rng),
                  DeclaredInputs(instruments=list(instruments), **declared), None, None, rng, None,
                  {} if art is None else art)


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
    assert ("attended is 40 percentage points more common where won_lottery is 1 (first stage"
            in r.reason)
    assert "None of the 5 other columns clearly moves with won_lottery" in r.reason
    assert "those whose attended changes with won_lottery" in r.diagnostics["caveats"][1]
    assert "No table can show that attended is the only way from won_lottery to math" in r.reason
    assert "would be enough to explain the result away" in r.reason
    # a direct effect of that size on math removes the significance and no more
    assert 0 < k["direct_effect_to_explain"] < 10 * 0.45
    assert k["direct_effect_to_explain_sd"] == pytest.approx(
        k["direct_effect_to_explain"] / np.nanstd(_lottery(np.random.default_rng(1), 1.0).math),
        rel=0.02)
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


def test_the_interval_allows_for_every_outcome_that_was_tried():
    """The closest of twelve outcomes is quoted. Without an effect its plain 95% interval left out
    zero in 0.43 of tables, right after the words "none shows a clear effect"."""
    rng = np.random.default_rng(23)
    names = [f"score_{i}" for i in range(12)]
    quiet = []
    for _ in range(10):
        talent, won = rng.normal(size=800), rng.integers(0, 2, 800)
        df = pd.DataFrame(0.7 * talent[:, None] + rng.normal(size=(800, 12)), columns=names).assign(
            won=won, attended=(1.2 * won + talent + rng.normal(size=800) > 0.6).astype(int))
        r = _run(df, ["won"], treatment="attended", outcomes=names)
        k = r.key_numbers
        quiet.append(k["ar_ci_low"] <= 0 <= k["ar_ci_high"])
        assert quiet[-1] == (r.status == "design") == (k["ar_q"] > 0.05), r.reason
    assert sum(quiet) >= 9
    assert "allowing for 12 pairs)" in r.reason, r.reason
    alone = _run(df, ["won"], treatment="attended", outcomes=[r.diagnostics["outcome"]])
    assert "allowing for" not in alone.reason and alone.key_numbers["tau"] == k["tau"]
    assert k["ar_ci_low"] < alone.key_numbers["ar_ci_low"]


def test_a_lottery_with_unequal_odds_names_the_column_and_compares_within_it():
    r = _run(_lottery(np.random.default_rng(3), by_parents=0.05), ["won_lottery"], **DECLARED)
    assert r.status == "inconclusive"
    assert "But won_lottery also moves parents_years" in r.reason
    assert "among rows with the same parents_years it is" in r.reason
    assert "declare it as an outcome" in r.reason
    assert r.diagnostics["other_columns"]["moved"].keys() == {"parents_years"}


def test_a_total_next_to_its_parts_is_held_fixed_like_any_other_column():
    """Before: "after a straight-line adjustment for income, from_work and from_capital won no
    longer varies", because the third column follows from the two others."""
    rng = np.random.default_rng(8)
    a, b, u = rng.normal(size=(3, 1500))
    won = (rng.random(1500) < 1 / (1 + np.exp(-a - b))).astype(int)
    attended = (1.4 * won + u + rng.normal(size=1500) > 0.7).astype(int)
    df = pd.DataFrame({
        "won": won, "attended": attended, "from_work": (30000 + 8000 * a).round(2),
        "from_capital": (9000 + 8000 * b).round(2),
        "score": attended + 0.8 * u + 0.7 * (a + b) + rng.normal(size=1500)})
    df["income"] = df.from_work + df.from_capital
    r = _run(df, ["won"], treatment="attended", outcomes=["score"])
    assert r.status == "inconclusive" and "no longer varies" not in r.reason, r.reason
    low, high = map(float, re.search(
        r"straight-line adjustment for .* it is .* \(95% interval (\S+) to (\S+)\);?",
        r.reason).groups())
    assert low < 1 < high < 2


def test_a_column_of_ones_and_twos_says_which_of_them_is_yes():
    """Surveys write 1 for yes and 2 for no. The reason said that attending costs ten points of
    math, and it was about those who did not attend."""
    df = _lottery(np.random.default_rng(3), effect=1.0)
    ones = df.assign(won_lottery=2 - df.won_lottery, attended=2 - df.attended)
    plain, coded = (_run(d, ["won_lottery"], **DECLARED) for d in (df, ones))
    assert coded.key_numbers["tau"] == pytest.approx(-plain.key_numbers["tau"])
    assert "In won_lottery, attended the value 2 counts as yes and 1 as no." in coded.reason
    assert "counts as yes" not in plain.reason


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


def test_a_quiet_table_says_which_column_it_took_for_the_treatment():
    """Everyone who won attended, so only the score is left to move. Before: "a usable natural
    experiment: the closest is math on age", without a word that score is only a guess."""
    df = _lottery(np.random.default_rng(2))[["age", "won_lottery", "math"]]
    df["math"] += 5 * df.won_lottery
    r = _run(df, ["won_lottery"])
    assert r.status == "design" and r.diagnostics["treatment"] == "math"
    assert "This takes math as the treatment; declare it if that is wrong." in r.reason, r.reason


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
    # Not "so at least one of them reaches the outcome without the treatment": a letter that moves
    # the old and a call that moves the young may both be right, about different people.
    assert "or they move different people, for whom" in r.reason
    assert set(r.diagnostics["each_instrument"]) == {"lottery", "distance_km"}
    fine = _run(_distance(np.random.default_rng(10), by_wealth=0), ["lottery", "distance_km"],
                treatment="college", outcomes=["log_wage"])
    assert fine.status == "design" and "The instruments do not contradict each other" in fine.reason


def test_two_good_instruments_and_many_outcomes_do_not_contradict_each_other():
    """Every outcome asks anew whether the two agree. Before: in 0.40 of tables without any effect
    they "contradicted each other" about one of twelve outcomes, and the verdict was null."""
    rng = np.random.default_rng(31)
    names = [f"score_{i}" for i in range(12)]
    said = []
    for _ in range(10):
        talent, a, b = rng.normal(size=800), *rng.integers(0, 2, (2, 800))
        df = pd.DataFrame(0.7 * talent[:, None] + rng.normal(size=(800, 12)), columns=names).assign(
            lottery=a, letter=b,
            attended=(1.1 * (a + b) + talent + rng.normal(size=800) > 1.1).astype(int))
        said.append(_run(df, ["lottery", "letter"], treatment="attended", outcomes=names).status)
    assert said.count("null") <= 1, said
    df["score_0"] += 0.8 * df.letter  # the letter does act on one of them directly
    r = _run(df, ["lottery", "letter"], treatment="attended", outcomes=names)
    assert r.status == "null" and "about the effect of attended on score_0" in r.reason, r.reason


def test_an_experiment_that_everybody_follows_is_the_strongest_first_stage():
    """Without a single exception the F is infinite. Before: "won does not clearly move attended
    (too few rows, or nothing varies)"."""
    rng = np.random.default_rng(4)
    won = np.tile([0, 1], 200)
    df = pd.DataFrame({"age": rng.integers(18, 70, 400), "won": won, "attended": won,
                       "score": rng.normal(size=400) + 0.7 * won})
    r = _run(df, ["won"], treatment="attended", outcomes=["score"])
    assert r.status == "credible" and r.reason.startswith(
        "attended is 100 percentage points more common where won is 1 (every row follows it; "
        "each of the 400 rows counts as a draw of its own)."), r.reason
    assert r.key_numbers["ar_ci_low"] < 0.7 < r.key_numbers["ar_ci_high"]
    # The dose follows the arm. Before: "arm counts only 3 independent draws (arm is the same for
    # all rows with the same dose)", as if the treatment had been there before the draw.
    arm = rng.choice(["none", "half", "full"], 400)
    dose = pd.Series(arm).map({"none": 0.0, "half": 5.0, "full": 10.0}).to_numpy()
    df = pd.DataFrame({"age": rng.integers(18, 70, 400), "arm": arm, "dose": dose,
                       "score": rng.normal(size=400) + 0.1 * dose})
    r = _run(df, ["arm"], treatment="dose", outcomes=["score"])
    assert r.status == "credible" and r.key_numbers["n_groups"] == 400, r.reason


def _trial(rng, n=2000):
    """Three arms, as a word and as yes/no columns, and what they do to attendance and score."""
    arm, talent = rng.choice(["control", "letter", "call"], n), rng.normal(size=n)
    pushed = np.select([arm == "letter", arm == "call"], [1.0, 1.8])
    attended = (pushed + talent + rng.normal(size=n) > 1.0).astype(int)
    df = pd.DataFrame({"age": rng.integers(18, 70, n), "attended": attended,
                       "score": attended + 0.7 * talent + rng.normal(size=n)})
    columns = {f"arm_{a}": (arm == a).astype(int) for a in ("control", "letter", "call")}
    return df.assign(**columns, arm=arm)


def test_several_instruments_are_drawn_with_a_direction_and_an_interval():
    """Before: a multiple correlation, which is never below zero and had no interval, so every
    column of the table seemed to move a little with the arms."""
    art, df = {}, _trial(np.random.default_rng(5))[["age", "attended", "arm", "score"]]
    r = _run(df.assign(debt=-df.score), ["arm"], art=art, treatment="attended",
             outcomes=["score", "debt"])
    assert r.status == "credible", r.reason
    moved = {m["name"]: m for m in art["moved"]}
    assert set(moved) == {"attended", "score", "age"}
    assert all(m["low"] < m["r"] < m["high"] for m in moved.values())
    assert moved["age"]["low"] < 0 < moved["age"]["high"] and moved["score"]["low"] > 0
    assert moved["attended"]["r"] ** 2 == pytest.approx(r.key_numbers["partial_r2"])


def test_the_arms_of_a_trial_may_be_spread_over_columns():
    """Before: "arm_letter and arm_call also move arm_control", "arm also moves arm_letter", and
    inconclusive in all of these ways to write down one and the same trial."""
    df = _trial(np.random.default_rng(5))
    alone = _run(df[["age", "attended", "arm", "score"]], ["arm"], treatment="attended",
                 outcomes=["score"])
    assert alone.status == "credible"
    for columns, instruments, again in (
            ([*df], ["arm"], "arm_control, arm_letter and arm_call go with arm"),
            ([*df][::-1], ["arm"], "arm_call, arm_letter and arm_control go with arm"),
            ([*df][:-1], ["arm_letter", "arm_call"], "arm_control goes with")):
        r = _run(df[columns], instruments, treatment="attended", outcomes=["score"])
        assert r.status == "credible" and again in r.reason and "in every row" in r.reason, r.reason
        assert r.key_numbers["tau"] == pytest.approx(alone.key_numbers["tau"])
    df["won"] = (df.arm != "control").astype(int)
    df["group"] = np.where(df.arm == "control", "b", "a")
    r = _run(df[["age", "won", "group", "attended", "score"]], ["won"], treatment="attended",
             outcomes=["score"])
    assert ". group goes with won in every row" in r.reason, r.reason
    df["arm_id"] = df.arm.map({"control": 1, "letter": 2, "call": 3})
    r = _run(df[["age", "arm", "arm_id", "attended", "score"]], ["arm"], treatment="attended",
             outcomes=["score"])
    assert r.status == "credible" and "in every row" not in r.reason, r.reason
    df = df.drop(columns=["won", "group", "arm_id"])
    # One arm against the mixture of the two others: the way out has to be said.
    r = _run(df.drop(columns=["arm", "arm_control"]), ["arm_call"], treatment="attended",
             outcomes=["score"])
    assert "are arms of one trial, declare them all as instruments" in r.reason, r.reason
    assert "arm_letter is a consequence" not in r.reason
    r = _run(df.drop(columns=["arm", "arm_control"]), ["arm_call"])
    assert "If arm_call and arm_letter are arms of one trial, declare them all" in r.reason
    df["school"] = df.arm.map({"control": "Hill", "letter": "Lake", "call": "Park"})
    r = _run(df[["age", "arm", "school", "attended", "score"]], ["arm"], treatment="attended",
             outcomes=["score"])
    assert "arm counts only 3 independent draws" in r.reason
    assert r.reason.endswith("If school is only another name for arm, leave it out of the table.")
    r = _run(df.drop(columns="school"), ["arm_call"], treatment="attended", outcomes=["score"])
    assert "arm_call counts only 3 independent draws" in r.reason
    assert "If arm was drawn for every row on its own, as in a trial, declare arm as the " \
           "instrument instead." in r.reason, r.reason


def test_five_arms_are_one_instrument():
    """Before: five yes/no columns were a pool to choose from, which cost half of the rows, while
    the same five arms in one column were used as they are."""
    rng = np.random.default_rng(9)
    arm, talent = rng.integers(0, 6, 1500), rng.normal(size=1500)
    df = pd.DataFrame({f"T{a}": (arm == a).astype(int) for a in range(1, 6)}).assign(
        age=rng.integers(18, 70, 1500),
        attended=(np.arange(6)[arm] / 3 + talent + rng.normal(size=1500) > 1).astype(int))
    df["score"] = df.attended + talent + rng.normal(size=1500)
    arms = [f"T{a}" for a in range(1, 6)]
    r = _run(df, arms, treatment="attended", outcomes=["score"])
    assert r.key_numbers["n_discovery"] == 0 and r.key_numbers["n_selected"] == 5
    assert r.status == "credible", r.reason
    df["draw"], df["luck"], df["coin"] = rng.integers(0, 2, (3, 1500))
    r = _run(df, [*arms, "draw", "luck", "coin"], treatment="attended", outcomes=["score"])
    assert r.key_numbers["n_discovery"] == 750  # four instruments: the useful one is searched for


def test_two_laws_that_always_came_together_are_named():
    """Before: "None of the other columns moves with law", with a second law in the same states."""
    rng = np.random.default_rng(6)
    state = np.repeat(np.arange(40), 60)
    law, nerve = rng.permutation(np.repeat([0, 1], 20))[state], rng.normal(size=state.size)
    df = pd.DataFrame({"state": [f"s{k}" for k in state], "age": rng.integers(18, 70, state.size),
                       "law": law, "second_law": law,
                       "joined": (1.2 * law + nerve + rng.normal(size=2400) > 0.7).astype(int),
                       "score": law + 0.5 * nerve + rng.normal(size=state.size)})
    r = _run(df, ["law"], treatment="joined", outcomes=["score"])
    assert "second_law goes with law in every row; if it is more than another name for law, " \
           "their effects cannot be told apart." in r.reason, r.reason


def test_an_outcome_that_is_one_figure_per_state_counts_as_such():
    """No column names the 40 states, but the outcome is their crime rate. Before: 4,000
    independent draws as soon as crime was declared as the outcome, and credible in 0.85 of tables
    without an effect."""
    said = []
    for seed in range(12):
        rng = np.random.default_rng(700 + seed)
        state, law = np.repeat(np.arange(40), 100), rng.permutation(np.repeat([0, 1], 20))
        df = pd.DataFrame({
            "age": rng.integers(18, 70, 4000), "law": law[state],
            "joined": (rng.random(4000) < 0.2 + 0.4 * law[state]).astype(int),
            "crime": rng.normal(50, 9, 40).round(1)[state]})
        r = _run(df, ["law"], treatment="joined", outcomes=["crime"])
        assert 35 <= r.key_numbers["n_groups"] <= 40, r.reason
        said.append(r.status)
    assert said.count("credible") <= 1, said


def test_an_implausible_effect_and_an_open_direction_are_no_finding():
    # z follows the same hidden cause as d and y; d does nothing. Old: credible always.
    rng = np.random.default_rng(11)
    u = rng.normal(size=1000)
    df = pd.DataFrame({"y": 1.5 * u + rng.normal(size=1000), "z": u + rng.normal(size=1000),
                       "d": (u + rng.normal(size=1000) > 0).astype(int)})
    r = _run(df, ["z"], treatment="d", outcomes=["y"])
    assert r.status == "inconclusive" and "more than all the variation of y" in r.reason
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
    k = r.key_numbers
    assert k["n_groups"] == 30 and k["ar_ci_low"] < -1 < k["ar_ci_high"]
    assert "the other rows of the same judge" in r.reason
    assert art["first_stage"]["x"].size == 30  # one dot per judge
    assert art["instruments"] == ["judge"]
    assert (art["first_stage"]["label"][0].startswith("J")) == as_text


def test_a_dot_is_a_county_only_if_the_county_has_one_rainfall():
    """Rain that changes from year to year was drawn as one average per county: a cloud in the
    middle of a long line."""
    rng = np.random.default_rng(3)
    county = np.repeat(np.arange(40), 25)
    once, yearly, crop = rng.normal(size=40)[county], rng.normal(size=1000), rng.normal(size=1000)
    assert binned(once, once + crop, county)["x"].size == 40
    dots = binned(yearly, yearly + crop, county)
    assert dots["x"].size == 20 and np.ptp(dots["x"]) > 3
    assert np.mean((dots["low"] < dots["x"]) & (dots["x"] < dots["high"])) >= 0.8  # the truth
    # A law is there or not, whether states keep it or start with it: two dots, not 40 on two lines.
    kept = (county < 15).astype(float)
    started = (np.tile(np.arange(25), 40) >= rng.integers(5, 20, 40)[county]).astype(float)
    for law in (kept, started):
        assert binned(law, crop, county)["x"].tolist() == [0, 1]


def test_yes_and_no_stay_yes_and_no_in_the_figure():
    """Before: compared within the year, a yes/no law was drawn at values between -0.3 and 1.2."""
    rng = np.random.default_rng(8)
    state, year = np.repeat(np.arange(40), 25), np.tile(np.arange(1990, 2015), 40)
    law = (year >= rng.integers(1992, 2030, 40)[state]).astype(int)
    talent, boom = rng.normal(size=1000), np.cumsum(rng.normal(size=25))[year - 1990]
    school = 1.2 * law + talent + boom + rng.normal(size=1000)
    df = pd.DataFrame({"state": [f"s{i}" for i in state], "year": year, "law": law,
                       "school": school, "wage": school + talent + boom + rng.normal(size=1000)})
    art = {}
    r = _run(df, ["law"], art=art, treatment="school", outcomes=["wage"], time="year", unit="state")
    assert r.diagnostics["level"]["within"] == "year"
    dots = art["first_stage"]
    assert dots["x"].tolist() == [0, 1]
    assert np.diff(dots["mean"]) == pytest.approx(np.diff(dots["line"][1]))  # the effect in a year
    assert abs(np.diff(dots["mean"])[0] - 1.2) < 0.4 < abs(school[law == 1].mean() -
                                                           school[law == 0].mean() - 1.2)


def test_the_arms_of_villages_are_drawn_by_arm():
    """Before: one dot per village, twenty of them on top of each other for each arm."""
    rng = np.random.default_rng(12)
    village = np.repeat(np.arange(48), 25)
    arm, talent = np.array(["none", "letter", "call"])[village % 3], rng.normal(size=1200)
    push = np.select([arm == "letter", arm == "call"], [1.0, 1.8])
    took = push + talent + rng.normal(size=1200) > 1
    df = pd.DataFrame({"village": [f"v{i}" for i in village], "arm": arm, "took": took.astype(int),
                       "score": took + talent + rng.normal(size=1200)})
    art = {}
    r = _run(df, ["arm"], art=art, treatment="took", outcomes=["score"])
    assert r.key_numbers["n_groups"] == 48
    assert art["first_stage"]["label"].tolist() == ["none", "letter", "call"]


def test_of_many_columns_one_that_moves_by_chance_is_no_treatment():
    """A lottery raises pay through a course that nobody recorded. Of 60 unrelated columns one
    moves with it by chance (F = 12), and was credible as the treatment: 2 of 40 such tables."""
    rng = np.random.default_rng(13)
    n = 800
    u, won = rng.normal(size=n), rng.integers(0, 2, n)
    course = (1.6 * won + u + rng.normal(size=n) > 0.8).astype(int)
    df = pd.DataFrame(rng.normal(size=(n, 60)), columns=[f"x{j}" for j in range(60)]).assign(
        won=won, pay=10 + 2 * course + u + rng.normal(size=n))
    r = _run(df, ["won"], outcomes=["pay"])
    assert r.status == "inconclusive" and 11 < r.key_numbers["first_stage_F"] < 13, r.reason
    assert ("won does not clearly move any column that could be the treatment (at best x58: first "
            "stage F = 12, but among 60 columns one can move that much by chance), so nothing "
            "follows about its effects. If x58 is the treatment, declare it: then it is the only "
            "one that is tried.") in r.reason
    r = _run(df.assign(course=course), ["won"], outcomes=["pay"])
    assert r.status == "credible" and r.diagnostics["treatment"] == "course", r.reason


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
    saved = 1.5 * took + u + rng.normal(size=1500)
    df = pd.DataFrame({"saved": saved, "enrolled": took, "arm": arm})
    art = {}
    r = _run(df, ["arm"], art=art, treatment="enrolled", outcomes=["saved"])
    assert r.status == "credible", r.reason
    assert art["instruments"] == ["arm"]  # in the title of the figure
    assert len(r.diagnostics["selected"]) == 2 and r.key_numbers["j_p"] is not None
    # Before: "where arm predicts one standard deviation more of enrolled". Now from the arm with
    # the least of it to the arm with the most.
    least, most = (100 * df.enrolled[df.arm == a].mean() for a in ("control", "call"))
    assert r.reason.startswith(f"enrolled is {most - least:.2g} percentage points more common "
                               "where arm is call instead of control (first stage F = ")
    direct = r.key_numbers["direct_effect_to_explain"]
    assert f"a direct effect of {direct:.2g} where arm is call instead of control" in r.reason
    assert "The values of arm do not contradict each other (p = " in r.reason
    assert "None of" not in r.reason and "to check arm against" in r.reason


def test_sentences_about_yes_no_columns_speak_of_percentage_points():
    """Before: "course is 0.28 lower where arm = nothing is 1 ... the effect of course is 0.3"."""
    rng = np.random.default_rng(12)
    letter, will = rng.random(2000) < 0.5, rng.normal(size=2000)
    course = 1.3 * letter + will + rng.normal(size=2000) > 0.6
    df = pd.DataFrame({
        "arm": np.where(letter, "letter", "nothing"), "course": course.astype(int),
        "hired": (0.9 * course + will + rng.normal(size=2000) > 0.5).astype(int),
        "age": rng.integers(18, 65, 2000)})
    r = _run(df, ["arm"], treatment="course", outcomes=["hired"])
    assert r.status == "credible" and 0.1 < r.key_numbers["tau"] < 0.5, r.reason
    assert re.search(r"^course is \d\d(\.\d)? percentage points more common where "
                     r"arm is letter instead of nothing \(first stage", r.reason)
    assert re.search(r"the effect of course is \d\d(\.\d)? percentage points "
                     r"\(95% interval [\d.]+ to [\d.]+\), p", r.reason)
    assert re.search(r"a direct effect of [\d.]+ percentage points where arm is letter instead of "
                     r"nothing \(", r.reason)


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


# ---------------------------------------------------------------------------------------
# instruments that change over time
# ---------------------------------------------------------------------------------------


def _years(rng, law, n_years=30, each=40, countries=False, own=0.0, pull=0.0, effect=0.0,
           trend=0.0):
    """People (or the same countries) seen year after year. Shocks hit everybody in a year.

    ``law`` turns the years 0, 1, 2, ... into the instrument, ``own`` adds a part per row.
    """
    t = np.repeat(np.arange(n_years), each)
    shock, u = rng.normal(0, 0.5, n_years)[t] + trend * t / n_years, rng.normal(size=t.size)
    z = np.asarray(law(np.arange(n_years)), dtype=float)[t] + own * rng.normal(size=t.size)
    x = pull * z + shock + 0.7 * u + rng.normal(size=t.size)
    df = pd.DataFrame({"year": 1980 + t, "law": z, "schooling": x,
                       "age": rng.integers(20, 60, t.size),
                       "wage": effect * x + 0.8 * shock + 0.7 * u + rng.normal(size=t.size)})
    if countries:
        df.insert(0, "country", [f"c{k:02d}" for k in np.tile(np.arange(each), n_years)])
    return df


OVER_TIME = {"treatment": "schooling", "outcomes": ["wage"]}


@pytest.mark.parametrize("countries", [False, True])
@pytest.mark.parametrize("law", [lambda y: y >= 15, lambda y: y / 10 + np.sin(y) / 5])
def test_a_law_that_starts_or_creeps_up_is_about_one_draw(countries, law):
    # Everything trends and nothing has an effect. Counting years or countries as draws, 0.92 to
    # 0.96 of these tables were credible.
    df = _years(np.random.default_rng(20), law, countries=countries, trend=2.0)
    r = _run(df, ["law"], **OVER_TIME)
    assert r.status == "inconclusive", r.reason
    assert "changes so slowly over year that its 30 values count as about" in r.reason


def test_a_yearly_price_is_drawn_by_year_and_not_by_country():
    # The same for all 20 countries of a year. Counting countries: 0.12 of noise prices credible.
    rng = np.random.default_rng(21)
    results = [_run(_years(rng, lambda y: rng.normal(size=y.size), each=20, countries=True),
                    ["law"], **OVER_TIME) for _ in range(20)]
    assert {r.status for r in results} == {"inconclusive"}
    # else in stretches
    assert sum(r.diagnostics["level"]["column"] == "year" for r in results) >= 17
    assert max(r.diagnostics["level"]["n_groups"] for r in results) == 30


def test_an_instrument_with_a_national_part_is_compared_within_the_year():
    # Rain differs by country, but some years are wet everywhere, and those years are special in
    # other ways too. Without comparing within the year the interval covered the truth in 0.75 of
    # tables without an effect, and 0.08 were credible.
    rng = np.random.default_rng(22)
    def rain(years):
        return rng.normal(0, 0.8, years.size)
    quiet = [_run(_years(rng, rain, 18, 40, True, own=1.0, pull=0.6), ["law"], **OVER_TIME)
             for _ in range(30)]
    covers = [r.key_numbers["ar_ci_low"] < 0 < r.key_numbers["ar_ci_high"] for r in quiet]
    assert np.mean(covers) >= 0.86 and [r.status for r in quiet].count("credible") <= 4
    loud = _run(_years(rng, rain, 18, 40, True, own=1.0, pull=0.6, effect=0.7), ["law"],
                **OVER_TIME)
    assert loud.status == "credible" and "in the same year" in loud.reason
    assert loud.diagnostics["level"]["within"] == "year"
    # People asked once: the table does not say that "year" is its clock, so the year is named.
    people = _years(rng, rain, 18, 200, own=1.0, pull=0.6)
    r = _run(people, ["law"], **OVER_TIME)
    assert r.status == "inconclusive" and "differs from one year to another" in r.reason
    assert "Declare year as the time column to compare only rows of the same year" in r.reason
    assert _run(people, ["law"], time="year", **OVER_TIME).diagnostics["level"]["within"] == "year"
    # A year of birth has to be held fixed as well, but it is no clock of the table.
    r = _run(people.rename(columns={"year": "birth_year"}), ["law"], **OVER_TIME)
    assert r.status == "inconclusive" and "among rows with the same birth_year it is" in r.reason
    assert "as the time column" not in r.reason


def test_rain_that_neighbouring_counties_share_is_not_sixty_draws():
    """Ten states share most of their rain and of their unrest every year. Without a column for
    the state, 19 of 60 such tables were credible without any effect. With one, rain "differs from
    one state to another" in all of them, which is so only where a state is wet year after year."""
    def table(effect=0.0, climate=0.0):
        rng = np.random.default_rng(4)
        county, year = np.repeat(np.arange(60), 20), np.tile(np.arange(20), 60)
        state, noise = county % 10, rng.normal(size=(5, 1200))
        wet, unrest = 2 * rng.normal(size=(2, 10, 20))[:, state, year]
        rain = climate * rng.normal(size=10)[state] + wet + noise[0]
        own = noise[4, :60][county] + unrest + noise[1]
        crops = 0.8 * rain + own + noise[2]
        return pd.DataFrame({
            "county": county, "state": [f"s{k}" for k in state], "year": 2000 + year,
            "rain": rain.round(3), "crops": crops.round(3),
            "unrest": (effect * crops + own + noise[3]).round(3)})

    how = dict(treatment="crops", outcomes=["unrest"], unit="county", time="year")
    r = _run(table().drop(columns="state"), ["rain"], **how)
    assert r.status == "design" and r.key_numbers["n_groups"] == 60, r.reason
    assert ("60 independent draws, because rows of the same county belong together; what several "
            "of them share in the same year is allowed for)") in r.reason
    assert len(r.diagnostics["caveats"]) == 2
    few = _run(table()[lambda d: d.year < 2008].drop(columns="state"), ["rain"], **how)
    assert few.diagnostics["caveats"][2] == (
        "Neighbours often have the same weather. If several of the 60 draws are alike in the same "
        "year, they count for less, and the table covers too few dates to allow for that: at least "
        "10 are needed.")
    r = _run(table(effect=0.5), ["rain"], **how)
    assert r.status == "credible", r.reason
    assert r.key_numbers["ar_ci_low"] < 0.5 < r.key_numbers["ar_ci_high"]
    r = _run(table(effect=0.5, climate=1.5), ["rain"], **how)
    assert r.status == "inconclusive" and "rain differs from one state to another" in r.reason


def test_rows_that_do_not_say_their_year_or_state_are_left_out():
    """A quarter of the rows lack the year. They were compared with each other across all years,
    and 0.50 of tables without any effect were credible. Where they lacked the state, every row
    counted as a draw of its own, and the interval covered the truth in 0.45 of tables."""
    rng = np.random.default_rng(23)
    quiet = []
    for _ in range(10):
        df = _years(rng, lambda years: rng.normal(0, 0.8, years.size), 18, 40, True, own=1.0,
                    pull=0.6)
        df["wage"] += 2 * df.groupby("year").law.transform("mean")  # wet years are good years
        df.loc[rng.random(len(df)) < 0.25, "year"] = np.nan
        quiet.append(_run(df, ["law"], **OVER_TIME))
    assert [r.status for r in quiet].count("credible") <= 1, [r.status for r in quiet]
    assert quiet[-1].key_numbers["n_estimation"] == df.year.count()
    share = f"The {df.year.isna().mean():.0%} of the rows that do not report year were left out."
    assert share in quiet[-1].reason, quiet[-1].reason
    covers, state = [], np.repeat(np.arange(40), 60)
    for _ in range(12):
        law, (own, luck) = rng.permutation(np.arange(40) % 2), rng.normal(0, 0.5, (2, 40))
        u, told = rng.normal(size=state.size), rng.random(state.size) > 0.3
        joined = (1.4 * law + own)[state] + u + rng.normal(size=state.size) > 0.5
        df = pd.DataFrame({"state": pd.Series([f"s{k}" for k in state]).where(told),
                           "law": law[state], "joined": joined.astype(int),
                           "score": luck[state] + u + rng.normal(size=state.size)})
        r = _run(df, ["law"], treatment="joined", outcomes=["score"])
        assert r.key_numbers["n_groups"] == 40, r.reason
        covers.append(r.key_numbers["ar_ci_low"] < 0 < r.key_numbers["ar_ci_high"])
    assert np.mean(covers) >= 0.8 and "do not report state were left out" in r.reason


def test_a_law_that_goes_with_who_names_the_state_is_inconclusive():
    """Where there is no law the poor keep their state to themselves. The rows left over were
    credible in 16 of 16 tables without any effect."""
    rng = np.random.default_rng(29)
    state = np.repeat(np.arange(40), 60)
    law, own = (np.arange(40) % 2)[state], rng.normal(0, 0.3, 40)[state]
    u = rng.normal(size=state.size)
    joined = (1.4 * law + own + u + rng.normal(size=state.size) > 0.7).astype(int)
    names = pd.Series([f"s{k}" for k in state])
    df = pd.DataFrame({"law": law, "joined": joined,
                       "score": 1.5 * u + rng.normal(size=state.size)})
    poor = names.where(rng.random(state.size) < np.where((law == 0) & (u < 0), 0.3, 0.95))
    # that some states answer less often than others is no such sign
    some = names.where(rng.random(state.size) < rng.normal(0.7, 0.1, 40)[state])
    hidden, fine = (_run(df.assign(state=s), ["law"], treatment="joined", outcomes=["score"])
                    for s in (poor, some))
    assert hidden.status == "inconclusive" and hidden.key_numbers["ar_p"] < 0.01, hidden.reason
    assert ("But law also moves whether state is reported. The rows that do report it are then no "
            "fair comparison.") in hidden.reason
    assert fine.status == "design" and "whether state" not in fine.reason, fine.reason


def test_an_instrument_on_record_mainly_for_the_treated_is_inconclusive():
    """The lottery number was written down when people enrolled, and for one in ten of the others.
    The losers in such a table are those who got in without luck: credible in 18 of 24 tables
    without any effect. Gaps that have nothing to do with the course are only reported."""
    rng = np.random.default_rng(2)
    n = 1500
    u, won = rng.normal(size=n), rng.integers(0, 2, n).astype(float)
    course = (1.2 * won + u + rng.normal(size=n) > 0.6).astype(int)
    df = pd.DataFrame({"course": course, "pay": 10 + 1.5 * u + rng.normal(size=n),
                       "age": rng.integers(18, 65, n)})
    late, some = (np.where(known, won, np.nan) for known in (
        (course == 1) | (rng.random(n) < 0.1), rng.random(n) < 0.7))
    r = _run(df.assign(won=late), ["won"], treatment="course", outcomes=["pay"])
    assert r.status == "inconclusive" and r.key_numbers["ar_p"] < 0.01, r.reason
    assert ("But won is reported for 100% of the rows with course and for 10% of those without. If "
            "it was recorded because of course, the rows that have it are no fair comparison. If "
            "it was drawn only for some, as judges are for those who go to court, search a table "
            "with only them.") in r.reason
    r = _run(df.assign(won=some), ["won"], treatment="course", outcomes=["pay"])
    assert r.status == "design", r.reason
    assert r.reason.endswith("The 30% of the rows that do not report won were left out.")


def test_a_lottery_that_decides_who_reports_the_other_instrument_is_inconclusive():
    """Losers told how far they live only if they were able. Rows without a distance were left
    out in silence, and the winners that remained looked worse than the losers."""
    rng = np.random.default_rng(1)
    n = 2000
    u, won, km = rng.normal(size=n), rng.integers(0, 2, n), np.exp(rng.normal(size=n))
    course = (1.2 * won - 0.5 * np.log(km) + u + rng.normal(size=n) > 0.5).astype(int)
    df = pd.DataFrame({"won": won, "course": course, "age": rng.integers(18, 65, n),
                       "km": np.where((won == 1) | (u > 0), km.round(3), np.nan),
                       "pay": 10 + 1.5 * u + rng.normal(size=n)})
    r = _run(df, ["won", "km"], treatment="course", outcomes=["pay"])
    assert r.status == "inconclusive" and r.key_numbers["ar_p"] < 0.01, r.reason
    assert ("won and km also move whether km is reported. The rows that do report it are then no "
            "fair comparison.") in r.reason


def test_a_year_that_only_some_people_have_is_no_basis_for_comparing_within_it():
    """Only the enrolled have a year of enrolment. Compared within the same year they had nobody
    to be compared with: inconclusive in 8 of 8 tables. Where the winners had a year as well, all
    losers with one were enrolled: the effect was 5.0 instead of 1.5, and credible in 8 of 8."""
    rng = np.random.default_rng(31)
    n = 2000
    u, won = rng.normal(size=n), rng.integers(0, 2, n)
    enrolled = (1.2 * won + 0.5 * u + rng.normal(size=n) > 0.8).astype(int)
    df = pd.DataFrame({"won": won, "enrolled": enrolled, "age": rng.integers(20, 60, n),
                       "pay": 20 + 1.5 * enrolled + 2 * u + rng.normal(size=n)})
    year = rng.integers(2010, 2020, n).astype(float)
    answers = [_run(df.assign(year=np.where(who, year, np.nan)), ["won"], treatment="enrolled",
                    outcomes=["pay"], time="year") for who in (enrolled == 1, won + enrolled > 0)]
    for r in answers:
        k = r.key_numbers
        assert k["n_estimation"] == n and k["ar_ci_low"] < 1.5 < k["ar_ci_high"], r.reason
        assert "Rows were not compared within the same year: who has one depends on won" in r.reason
    assert [r.status for r in answers] == ["credible", "inconclusive"], r.reason
    # All rows are compared, so it is not the comparison that suffers.
    assert "won also moves whether year is reported. If that was settled before" in r.reason
    assert "If year is a consequence of enrolled, declare it as an outcome" in r.reason
    assert "no fair comparison" not in r.reason and "Declare year as the time" not in r.reason


# ---------------------------------------------------------------------------------------
# what else moves, how large an effect can be, and what cannot be computed
# ---------------------------------------------------------------------------------------


def test_other_ways_to_write_a_role_are_no_second_thing_moved():
    # The hours behind "attended", the logarithm of the score and its bands move because the
    # treatment and the outcome do. In a fish market the price stood next to its logarithm and
    # passed for a second way from the waves to the sales.
    rng = np.random.default_rng(31)
    df = _lottery(rng, effect=1.0)
    df["hours"] = np.where(df.attended == 1, rng.integers(5, 60, len(df)), 0)
    df["log_math"] = np.log(df.math)
    df["passed"] = (df.math > 55).astype(float).where(df.math.notna())
    r = _run(df, ["won_lottery"], **DECLARED)
    assert r.status == "credible", r.reason
    # What only winners get is another matter: a second gift is a second way.
    df["laptop"] = ((df.won_lottery == 1) & (rng.random(len(df)) < 0.5)).astype(int)
    r = _run(df, ["won_lottery"], **DECLARED)
    assert r.status == "inconclusive" and "also moves laptop" in r.reason


def _two_programs(both_open, n=1500):
    """An offer, and two programs of which nobody takes both. Training raises earnings by 1."""
    rng = np.random.default_rng(3)
    drive, won = rng.normal(size=n), rng.integers(0, 2, n)
    takes = drive + 0.9 * won * both_open + rng.normal(size=n) > 0.6
    first = rng.random(n) < (0.5 if both_open else 0.2 + 0.5 * won)
    earnings = drive + rng.normal(size=n) + (takes & (first | both_open))
    return pd.DataFrame({
        "age": rng.integers(18, 70, n), "won": won, "training": (takes & first).astype(int),
        "counselling": (takes & ~first).astype(int), "earnings": earnings})


def test_a_second_program_that_the_offer_opens_is_no_consequence_of_the_first():
    """Counselling helps as much as training, and the offer opens both. Before: "the effect of
    training is 2.2. None of the 2 other columns moves with won", because a yes/no column that is
    never yes together with training passed for another way to write it."""
    df = _two_programs(both_open=True)
    asked = {"treatment": "training", "outcomes": ["earnings"]}
    r = _run(df, ["won"], **asked)
    assert r.status == "inconclusive" and r.key_numbers["tau"] > 1.5
    assert ("counselling moves with won in the same direction as training, although nobody has "
            "both" in r.reason), r.reason
    assert r.diagnostics["other_columns"]["moved"].keys() == {"counselling"}
    # calling it an outcome does not make it one
    assert _run(df, ["won"], treatment="training",
                outcomes=["earnings", "counselling"]).status == "inconclusive"
    # the same in one column of words, in whatever order they come
    names = np.select([df.training == 1, df.counselling == 1], ["training", "counselling"], "none")
    words = df.drop(columns=["training", "counselling"]).assign(program=names)
    for frame in (words, words.sort_values("program"), words.sort_values("program")[::-1]):
        r = _run(frame.reset_index(drop=True), ["won"], treatment="program = training",
                 outcomes=["earnings"])
        assert r.status == "inconclusive" and "program = counselling moves with won" in r.reason
    # Where the offer only draws people from one to the other, the effect stands.
    r = _run(_two_programs(both_open=False), ["won"], **asked)
    assert r.status == "credible" and "age does not clearly move with won" in r.reason
    assert ("counselling becomes rarer where training becomes more common, so for some the "
            "alternative to training is counselling" in r.reason)


def test_other_ways_to_write_a_role_are_not_counted_among_the_other_columns():
    """Before: "None of the 3 other columns moves with won_lottery", one of them the hours."""
    df = _lottery(np.random.default_rng(1), effect=1.0)[
        ["age", "female", "won_lottery", "attended", "math"]]
    df["hours"] = np.where(df.attended == 1, 3 + df.age % 4, 0)
    df["result"] = np.where(df.math.isna(), None, np.where(df.math > 55, "passed", "failed"))
    art = {}
    r = _run(df, ["won_lottery"], art=art, **DECLARED)
    assert r.status == "credible" and "None of the 2 other columns clearly moves" in r.reason
    assert not {m["name"] for m in art["moved"]} & {"hours", "result", "result = passed"}
    r = _run(df.drop(columns="math"), ["won_lottery"], treatment="attended",
             outcomes=["result = passed"])
    assert r.status == "credible" and "None of the 2 other columns clearly moves" in r.reason


def test_outcomes_in_words_can_be_declared():
    """Before: with all three outcomes declared "won_lottery differs from one result to another"."""
    rng = np.random.default_rng(3)
    df = _lottery(rng, effect=1.0)[["age", "won_lottery", "attended", "math"]]
    df["result"] = np.where(rng.normal(size=1200) + 1.2 * df.attended > 0.6, "passed", "failed")
    works = rng.normal(size=1200) + 1.2 * df.attended > 0.9
    df["status"] = np.where(works, "employed", rng.choice(["student", "idle"], 1200))
    asked = {"treatment": "attended", "outcomes": ["math", "result = passed", "status = employed"]}
    r = _run(df, ["won_lottery"], **asked)
    assert r.status == "credible" and "age does not clearly move with won_lottery" in r.reason
    r = _run(df, ["won_lottery"], **asked | {"outcomes": ["math", "result = passed"]})
    assert r.status == "inconclusive" and "from one status to another" in r.reason
    assert "If status is a consequence of attended, declare it as an outcome" in r.reason


def test_a_strong_first_stage_from_a_handful_of_states_says_what_is_missing():
    # F = 16 "but at least 10 is needed" was no help.
    rng = np.random.default_rng(33)
    df = _states(rng, 40, 30)
    policy = pd.factorize(df.state)[0] < 3
    df["d"] = (df.d + 0.9 * policy + rng.normal(size=len(df)) > 1).astype(int)
    df["z"] = policy.astype(int)
    r = _run(df, ["z"], treatment="d", outcomes=["y"])
    first = r.diagnostics["first_stages"][0]
    assert first["F"] > 10 and first["p"] > 0.01
    assert r.status == "inconclusive" and "so few independent draws carry it" in r.reason
    assert "at least 10" not in r.reason


@pytest.mark.parametrize("named", [True, False])
def test_what_else_a_county_has_is_checked(named):
    # Rich counties open the office longer, and riches raise the score; enrolling does nothing.
    # The county's income was taken for another name of its office hours: 0.90 credible.
    rng = np.random.default_rng(23)
    i, rich = np.repeat(np.arange(40), 40), rng.normal(size=40)
    office, u = 0.8 * rich + 0.6 * rng.normal(size=40), rng.normal(size=i.size)
    df = pd.DataFrame({
        "score": 0.8 * rich[i] + u + rng.normal(size=i.size), "county_income": 50 + 9 * rich[i],
        "enrolled": (0.8 * office[i] + u + rng.normal(size=i.size) > 0).astype(int),
        "office_hours": 40 + 5 * office[i], "age": rng.integers(20, 60, i.size)})
    if named:
        df["county"] = [f"county {k}" for k in i]
    r = _run(df, ["office_hours"], treatment="enrolled", outcomes=["score"])
    assert r.status == "inconclusive" and "also moves county_income" in r.reason
    assert r.diagnostics["level"]["n_groups"] == 40


def test_places_with_few_rows_are_compared_too():
    # Rain is measured at the house, so every house has its own figure, but a village shares
    # nearly all of it. Eleven rows per village are too few for a yes/no column per village, and
    # the column was not compared at all: 0.08 of 300 tables without any effect were credible.
    rng = np.random.default_rng(29)
    seen = []
    for _ in range(12):
        village = np.repeat(np.arange(60), 11)
        shared, u = rng.normal(size=60)[village], rng.normal(size=village.size)
        rain = rng.normal(100, 20, 60)[village] + rng.normal(size=village.size)
        treated = shared + 0.03 * (rain - 100) + u + rng.normal(size=village.size) > 0
        df = pd.DataFrame({"y": shared + u + rng.normal(size=village.size), "rain": rain,
                           "treated": treated.astype(int), "village": [f"v{k}" for k in village]})
        r = _run(df, ["rain"], treatment="treated", outcomes=["y"])
        assert r.status == "inconclusive", r.reason
        seen.append(r.reason)
    assert sum("rain differs from one village to another" in reason for reason in seen) >= 10
    assert any("among rows with the same village" in reason for reason in seen)


def test_any_pattern_in_another_column_counts_not_only_a_line():
    # The odds of winning are best for the youngest and the oldest; so are the scores.
    rng = np.random.default_rng(24)
    df = _lottery(rng, n=2000)
    far = np.abs(df.age - 12.5) - 1.5
    df["won_lottery"] = (rng.random(2000) < 0.5 + 0.12 * far).astype(int)
    df["attended"] = (1.3 * df.won_lottery + rng.normal(size=2000) > 0.7).astype(int)
    r = _run(df, ["won_lottery"], **DECLARED)
    assert r.status == "inconclusive" and "also moves age" in r.reason


def test_a_large_effect_is_questioned_and_only_an_impossible_one_refuted():
    # A market: storms raise the price, and dear fish sells less (elasticity -2.5). The effect
    # exceeds the spread of the quantity because demand pushes price and quantity up together.
    # Such valid instruments were "refuted" in 0.96 of tables.
    rng = np.random.default_rng(35)
    demand, supply, storm = rng.normal(0, [[0.5], [0.3], [0.5]], (3, 600))
    price = (demand + storm + supply) / 3.5
    df = pd.DataFrame({"log_price": price, "log_quantity": demand - 2.5 * price, "storm": storm,
                       "temperature": rng.normal(20, 5, 600)})
    r = _run(df, ["storm"], treatment="log_price", outcomes=["log_quantity"])
    assert r.status == "inconclusive"
    assert r.key_numbers["ar_ci_low"] < -2.5 < r.key_numbers["ar_ci_high"]
    assert "more than all the variation of log_quantity" in r.reason and "refuted" not in r.reason
    # Nobody can be employed with a probability of more than 1.
    z, u = rng.integers(0, 2, 3000), rng.normal(size=3000)
    trained = (0.3 * z + u + rng.normal(size=3000) > 0.5).astype(int)
    df = pd.DataFrame({"employed": (u + 0.9 * z + rng.normal(size=3000) > 0).astype(int),
                       "trained": trained, "letter": z})
    r = _run(df, ["letter"], treatment="trained", outcomes=["employed"])
    assert r.status == "null" and "no yes/no treatment can" in r.reason


def test_an_effect_that_cannot_be_computed_is_no_design():
    rng = np.random.default_rng(26)
    df = _lottery(rng, effect=1.0)
    winners = df.assign(math=df.math.where(df.won_lottery == 1))
    r = _run(winners, ["won_lottery"], **DECLARED)
    assert r.status == "inconclusive" and "n/a" not in r.reason
    assert "math is reported only where won_lottery has one and the same value" in r.reason
    assert np.isnan(r.key_numbers["tau"])
    r = _run(df.assign(math=df.math.where(df.index < 9)), ["won_lottery"], **DECLARED)
    assert r.status == "inconclusive" and "report math" in r.reason
    r = _run(df.assign(math=3.0), ["won_lottery"], **DECLARED)  # stopped with an error
    assert r.status == "inconclusive" and "math has the same value in every row" in r.reason


def test_a_column_that_cannot_be_compared_has_not_passed_the_check():
    df = _lottery(np.random.default_rng(27), effect=1.0)
    score = np.random.default_rng(28).normal(50, 10, len(df))
    df["baseline"] = np.where(df.won_lottery == 1, score, np.nan)  # asked of winners only
    r = _run(df, ["won_lottery"], **DECLARED)
    assert r.status == "credible", r.reason
    assert "None of the 5 other columns clearly moves with won_lottery" in r.reason
    assert "baseline cannot be compared" in r.reason
    r = _run(df[["won_lottery", "attended", "math", "baseline"]], ["won_lottery"], **DECLARED)
    assert "no other column to check won_lottery against" in r.reason


# ---------------------------------------------------------------------------------------
# several instruments
# ---------------------------------------------------------------------------------------


def test_instruments_drawn_by_state_and_by_year_do_not_share_one_analysis():
    rng = np.random.default_rng(28)
    df = _years(rng, lambda y: rng.normal(size=y.size), 24, 40, True, pull=0.8)
    df["state_rule"] = rng.normal(size=40)[pd.factorize(df.country)[0]]
    df["schooling"] += 0.8 * df.state_rule
    r = _run(df, ["law", "state_rule"], **OVER_TIME)
    assert r.diagnostics["selected"] == ["state_rule"]
    assert "cut across each other" in r.diagnostics["dropped_instruments"]["law"]
    assert "law was not used: it has to be declared on its own" in r.reason
    assert "law" not in r.diagnostics["other_columns"]["moved"]  # it is no covariate either


def test_two_series_on_one_clock_are_used_together():
    # The waves of today and of yesterday share their dates, however fast each of them changes.
    rng = np.random.default_rng(32)
    storm = rng.normal(size=401)
    for i in range(1, 401):
        storm[i] += 0.5 * storm[i - 1]
    demand = rng.normal(size=400)
    price = storm[1:] + storm[:-1] + demand + rng.normal(size=400)
    df = pd.DataFrame({"week": np.arange(400), "waves": storm[1:] + storm[:-1], "wind": storm[1:],
                       "price": price, "sales": 2 * demand - 0.5 * price})
    r = _run(df, ["waves", "wind"], treatment="price", outcomes=["sales"])
    assert r.diagnostics["selected"] == ["waves", "wind"], r.reason
    assert r.status == "credible"
    assert r.key_numbers["ar_ci_low"] < -0.5 < r.key_numbers["ar_ci_high"]


def test_two_declared_instruments_use_every_state():
    # Choosing between two instruments in 15 of 30 states found neither, in all of 60 tables,
    # though each alone was found in most of them. What the user declared needs no choosing.
    rng = np.random.default_rng(30)
    verdicts = []
    for seed in range(8):
        state = np.repeat(np.arange(30), 50)
        z, u = rng.normal(size=(30, 2))[state], rng.normal(size=state.size)
        shared = rng.normal(0, 0.3, 30)[state]
        d = (1.2 * z.sum(axis=1) + shared + u + rng.normal(size=state.size) > 0).astype(int)
        df = pd.DataFrame({"y": d + shared + u + rng.normal(size=state.size), "d": d,
                           "rain": z[:, 0], "wind": z[:, 1], "state": [f"s{k}" for k in state]})
        r = _run(df, ["rain", "wind"], seed=seed, treatment="d", outcomes=["y"])
        assert r.key_numbers["n_estimation"] == 1500 and r.key_numbers["n_discovery"] == 0
        verdicts.append(r.status)
    assert verdicts.count("credible") >= 5, verdicts


def test_the_choice_among_many_instruments_never_reads_the_outcome():
    """Six offers, two of which bring people into the program. Which ones are chosen, and how well
    they work, has to be the same whatever became of the people."""
    rng = np.random.default_rng(41)
    offers, talent = rng.normal(size=(1500, 6)), rng.normal(size=1500)
    df = pd.DataFrame(offers.round(3), columns=[f"offer_{c}" for c in "abcdef"])
    df["joined"] = (0.6 * offers[:, 0] + 0.6 * offers[:, 3] + talent + rng.normal(size=1500) > 0)
    df["joined"] = df.joined.astype(int)
    df["wage"] = (df.joined + talent + rng.normal(size=1500)).round(2)
    other = df.assign(wage=(5 * offers[:, 1] + 5 * offers[:, 2]).round(2))
    a, b = (_run(d, list(df)[:6], treatment="joined", outcomes=["wage"]) for d in (df, other))
    assert a.diagnostics["selected"] == b.diagnostics["selected"] == ["offer_a", "offer_d"]
    assert a.diagnostics["first_stages"] == b.diagnostics["first_stages"]
    assert a.key_numbers["n_discovery"] == b.key_numbers["n_discovery"] > 700
    assert a.key_numbers["tau"] != b.key_numbers["tau"]
    # Before: "599 independent draws, because offer_a takes only 1,199 different values"
    assert ("draws in the half of the table that did not choose the instruments, because offer_a "
            "takes only") in a.reason


def test_fourteen_states_cannot_choose_among_many_and_test_at_once():
    # Seven states to pick instruments and seven to test them are too few of both.
    rng = np.random.default_rng(29)
    df = _states(rng, 14, 60)
    names = ["z", *(f"z{j}" for j in range(2, 6))]
    for name in names[1:]:
        df[name] = rng.normal(size=14)[pd.factorize(df.state)[0]]
    r = _run(df, names, treatment="d", outcomes=["y"])
    assert r.status == "inconclusive" and "14 independent draws" in r.reason
    assert "Declare at most 3 of them" in r.reason and "at least 10" not in r.reason
