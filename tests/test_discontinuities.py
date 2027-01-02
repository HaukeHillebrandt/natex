"""What natex says about discontinuities, on tables whose truth is known.

Every table is one that somebody could upload: unless a test says so, nothing is declared,
and treatment, running variable and outcome have to be found.
"""

import json
import re

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from natex.data.parse import typed_frame
from natex.data.spec import Dataset, DatasetSpec
from natex.discover import discover
from natex.intake.analyst import study
from natex.intake.prep import Subsample
from natex.rdd.evidence import RANK
from natex.survey.families.rdd import run_rdd
from natex.survey.registry import DeclaredInputs
from natex.survey.runner import survey

USABLE = {"credible", "design"}


def look(df, tmp_path, seed=0, roles=None, artifacts=None, budget=None, **declared):
    """The survey's answer on discontinuities, without the other families and the figures."""
    rng = np.random.default_rng(seed)
    intake = study(df, rng=rng)
    intake.prep_plan.column_roles.update(roles or {})
    return run_rdd(typed_frame(df)[0], intake, DeclaredInputs(**declared), None, budget, rng,
                   tmp_path, {} if artifacts is None else artifacts)


def designs(found):
    return {(d["treatment"], d["where"]): d for d in found.diagnostics["designs"]}


@pytest.mark.parametrize("name,least,most,decimals,cut,exceptions", [
    ("age", 8, 34, 0, 18, 0.0), ("age", 8, 34, 0, 18, 0.15), ("score", 0, 99, 0, 59, 0.0),
    ("gpa", 1.2, 3.8, 3, 2.345, 0.0)])
def test_a_rule_is_named_by_the_first_value_that_it_covers(
        name, least, most, decimals, cut, exceptions, tmp_path):
    """A benefit from 18 on jumped "at age = 17", one from 2.345 grade points on "at gpa = 2.3"."""
    rng = np.random.default_rng(0)
    x = rng.uniform(least, most, 1500).round(decimals)
    benefit = ((x >= cut) ^ (rng.random(1500) < exceptions)).astype(int)
    found = look(pd.DataFrame({name: x, "benefit": benefit,
                               "pay": 2.0 * benefit + rng.normal(size=1500)}), tmp_path)
    assert ("benefit", f"{name} = {cut}") in designs(found), found.reason
    assert found.key_numbers["cutoff"] == cut


def scholarship(effect, n=300, seed=0):
    """A grant from 70 points on; ``effect`` is in standard deviations of the grades."""
    rng = np.random.default_rng(seed)
    score = rng.uniform(40, 100, n).round(2)
    grant = (score >= 70).astype(int)
    return pd.DataFrame({
        "student_id": np.arange(1, n + 1), "age": rng.normal(18.5, 1, n).round(2),
        "female": rng.binomial(1, 0.5, n), "score": score, "scholarship": grant,
        "gpa": 2 + 0.012 * (score - 70) + 0.5 * effect * grant + rng.normal(0, 0.5, n),
        "graduated": rng.binomial(1, np.clip(0.3 + 0.2 * effect * grant, 0, 0.98)),
    })


# -- the outcome plays no part in the discovery ---------------------------------------------


def test_a_larger_effect_never_makes_a_design_less_credible(tmp_path):
    found = [look(scholarship(effect), tmp_path) for effect in (0, 1, 2, 3)]
    ranks = [RANK[f.status] for f in found]
    assert ranks == sorted(ranks, reverse=True) and found[-1].status == "credible"
    for f in found:
        assert designs(f)["scholarship", "score = 70"]["rule"]


def test_shuffling_or_deleting_the_outcomes_leaves_the_discovery_unchanged():
    rng = np.random.default_rng(3)
    df = scholarship(2)
    df["scholarship"] = rng.binomial(1, np.where(df["score"] >= 70, 0.9, 0.1))
    # every job is held by grant holders only or by others only, like a school that is treated
    df["job"] = [f"job {i + 20 * grant}" for i, grant in
                 zip(rng.integers(0, 20, 300), df["scholarship"], strict=True)]
    outcomes = ["gpa", "graduated", "job"]
    mixed = df.assign(**{c: rng.permutation(df[c]) for c in outcomes})

    def places(table):
        roles = dict.fromkeys([c for c in outcomes if c in table], "outcome")
        report = discover(
            Dataset(table, DatasetSpec(treatment="scholarship", outcome=None, forcing=["score"],
                                       covariates=["score"])),
            design="rdd", rng=np.random.default_rng(0), profile=study(
                table, rng=np.random.default_rng(0)).profile, known_outcomes=set(), roles=roles)
        return [(d.where, d.cutoff, d.boundary.p_value, d.boundary.p_corrected)
                for d in report.designs if d.treatment == "scholarship"]

    first = places(df)
    assert first and first[0][0] == "score = 70"
    assert places(mixed) == first == places(df.drop(columns=outcomes))


# -- no design where there is none ----------------------------------------------------------


def test_coin_flips_and_noise_are_no_design(tmp_path):
    for seed in range(6):
        rng = np.random.default_rng(seed)
        table = pd.DataFrame({f"flip{i}": rng.integers(0, 2, 150) for i in range(3)}
                             | {f"x{i}": rng.normal(size=150) for i in range(3)})
        assert look(table, tmp_path).status == "null"


@pytest.mark.parametrize("share", [
    lambda z: 0.1 + 0.8 * np.exp(-((z - 0.4) ** 2) / 0.02),
    lambda z: 0.5 + 0.4 * np.sin(18 * z),
    lambda z: 1 / (1 + np.exp(-36 * (z - 0.5))),
], ids=["hump", "wave", "steep"])
def test_smooth_selection_is_no_cutoff(share, tmp_path):
    usable = 0
    for seed in range(8):
        rng = np.random.default_rng(seed)
        z = rng.uniform(0, 1, 500)
        usable += look(pd.DataFrame({
            "wage": z + rng.normal(size=500), "trained": rng.binomial(1, share(z)), "age": z,
        }), tmp_path).status in USABLE
    assert usable <= 1


@pytest.mark.parametrize("outcome", [
    lambda t, rng: rng.lognormal(3, 1, t.size) * (1 + 1.5 * t),
    lambda t, rng: 10 + t + rng.uniform(0, 1.5, t.size),
    lambda t, rng: rng.lognormal(3, 0.5, t.size) + 200 * t,
    lambda t, rng: t * rng.uniform(5, 40, t.size),
    lambda t, rng: 8 * t + rng.normal(size=t.size),
], ids=["lognormal", "bounded", "far apart", "dose", "eight sd"])
def test_a_trial_is_not_certified_by_its_own_outcome(outcome, tmp_path):
    """A coin decided the treatment. The outcome then predicts the treatment, sometimes
    perfectly, but it was not what decided it."""
    for seed in range(4):
        rng = np.random.default_rng(seed)
        t = rng.integers(0, 2, 300)
        found = look(pd.DataFrame({
            "trained": t, "baseline": rng.normal(size=300), "result": outcome(t, rng),
        }), tmp_path)
        assert found.status not in USABLE, found.reason


def test_a_result_and_its_start_value_are_no_rule(tmp_path):
    """Whoever was treated has more revenue than the start value promises: along the two
    columns together the arms of a trial lie apart. Before: a "design" in half of the tables,
    because no exception among 100 neighbours counted as a rule."""
    for seed in range(4):
        rng = np.random.default_rng(seed)
        treated, start = rng.integers(0, 2, 400), rng.lognormal(3, 0.8, 400)
        revenue = start * np.exp(1.2 * treated + rng.normal(0, 0.3, 400))
        df = pd.DataFrame({"start": start.round(2), "treated": treated,
                           "revenue": revenue.round(2)})
        assert look(df, tmp_path / str(seed), seed=seed).status not in USABLE


def test_a_file_sorted_by_treatment_arm_is_no_design(tmp_path):
    rng = np.random.default_rng(0)
    arm = np.repeat([1, 0], 150)
    found = look(pd.DataFrame({
        "participant": np.arange(1001, 1301), "result": 0.3 * arm + rng.normal(size=300),
        "treated": arm}), tmp_path)
    assert found.status == "null"
    left_out = {e["column"]: e["reason"] for e in found.diagnostics["searched"]["excluded"]}
    assert "names rows" in left_out["participant"]


@pytest.mark.parametrize("n, refused", [(100, 0), (500, 20)])
def test_a_rank_in_a_sorted_file_is_named_and_asked_about(n, refused, tmp_path):
    """1, 2, 3 ... may be a rank or only number the rows of a file that was sorted by the
    treatment. The numbers look the same, so the cutoff is reported and left to the user."""
    rng = np.random.default_rng(0)
    rank, last = np.arange(1, n + 1), n * 2 // 5
    support = (rank <= last).astype(int)
    support[rng.choice(last, refused, replace=False)] = 0
    df = pd.DataFrame({"rank": rank, "support": support, "savings": rng.normal(size=n)})
    where = f"support drops at rank = {last + 1}"
    found = look(df, tmp_path / "asked")
    assert found.status == "inconclusive"
    for words in (where, "it numbers the rows in their order", "natex discover --forcing rank"):
        assert words in found.reason, found.reason
    said = look(df, tmp_path / "declared", roles={"rank": "forcing"})
    assert said.status in USABLE and where in said.reason, said.reason


@pytest.mark.parametrize("name, first", [("from_23", -60), ("rank", 1)])
def test_a_distance_and_a_rank_in_random_order_do_not_number_the_rows(name, first, tmp_path):
    """Months to the 23rd birthday, one row each from -60 to 60: no row has the number -60."""
    x = np.arange(first, first + 121)
    uninsured = (x > first + 60).astype(int)
    df = pd.DataFrame({name: x, "uninsured": uninsured,
                       "visits": np.random.default_rng(1).normal(size=121) - 2 * uninsured})
    if first > 0:
        df = df.sample(frac=1, random_state=1, ignore_index=True)
    found = look(df, tmp_path)
    assert found.status == "credible" and f"{name} = {first + 61}" in found.reason, found.reason


def test_a_number_of_the_row_hides_no_other_cutoff(tmp_path):
    """Sorted by age, and sorted by who was treated: the numbers follow both."""
    df = scholarship(1.0, seed=3).drop(columns="student_id")
    for by in ("score", "scholarship"):
        table = df.sort_values(by, kind="stable", ignore_index=True)
        table.insert(0, "position", np.arange(1, len(df) + 1))
        found = look(table, tmp_path / by)
        assert found.status == "credible" and "score = 70" in found.reason, found.reason
        assert not any("position" in d["running"] and d["status"] in USABLE
                       for d in found.diagnostics["designs"])
        assert "position" in found.diagnostics["searched"]["role_space"]["forcing"]


@pytest.mark.parametrize("ids", ["text", "code", "none"])
def test_ten_rows_of_one_firm_are_one_firm(ids, tmp_path):
    """A coin decided for each of 40 firms; every firm has ten rows and hardly changes size."""
    for seed in range(4):
        rng = np.random.default_rng(seed)
        firm = np.repeat(rng.choice(np.arange(1001, 9999), 40, replace=False), 10)
        df = pd.DataFrame({
            "size": np.repeat(rng.normal(size=40), 10) + rng.normal(0, 0.05, 400),
            "policy": np.repeat(rng.integers(0, 2, 40), 10), "profit": rng.normal(size=400)})
        if ids != "none":
            df.insert(0, "firm", [f"f{i}" for i in firm] if ids == "text" else firm)
        assert look(df, tmp_path).status not in USABLE


def test_a_rule_for_firms_with_ten_rows_each_raises_no_doubt(tmp_path):
    """Ten nearly equal sizes, then a step to the next firm: that is no gap at the cutoff."""
    usable = 0
    for seed in range(8):
        rng = np.random.default_rng(seed)
        size = rng.normal(100, 15, 80)
        usable += look(pd.DataFrame({
            "firm": np.repeat([f"f{i}" for i in range(80)], 10),
            "size": np.repeat(size, 10) + rng.normal(0, 0.1, 800),
            "audited": np.repeat(size >= 105, 10).astype(int),
            "profit": np.repeat(rng.normal(size=80), 10) + rng.normal(size=800)}),
            tmp_path).status in USABLE
    assert usable >= 7


@pytest.mark.parametrize("n, draw", [
    (24, lambda rng: rng.uniform(size=24)), (60, lambda rng: rng.normal(size=60)),
    (100, lambda rng: -rng.lognormal(0, 0.5, 100)),
], ids=["tiny", "normal", "skewed"])
def test_an_effect_that_just_separates_the_arms_is_no_design(n, draw, tmp_path):
    """The two groups touch, so there was no empty stretch between them, and in every second
    small trial the result passed for a running variable with a perfect rule."""
    fooled = 0
    for seed in range(12):
        rng = np.random.default_rng(seed)
        arm, y = rng.permutation(np.arange(n) % 2), draw(rng)
        effect = 1.1 * (y[arm == 0].max() - y[arm == 1].min())
        fooled += look(pd.DataFrame({"arm": arm, "weight": (y + effect * arm).round(3),
                                     "age": rng.normal(40, 9, n).round(1)}),
                       tmp_path).status in USABLE
    assert fooled <= 2


def test_groups_that_differ_in_many_columns_are_no_design(tmp_path):
    """The share of the sick climbs steeply along each of twelve blood values. Whether such a
    climb is a jump was asked twelve times without a correction, so that every third table
    gave a cutoff in one of them, or in several together."""
    fooled = 0
    for seed in range(8):
        rng = np.random.default_rng([seed, 300, 12, 47])
        sick = rng.permutation(np.arange(300) % 2)
        blood = 3 * sick[:, None] * rng.uniform(0.5, 1.5, 12) + rng.normal(size=(300, 12))
        fooled += look(pd.DataFrame(blood.round(3), columns=[f"value_{j}" for j in range(12)])
                       .assign(sick=sick), tmp_path).status in USABLE
    assert fooled <= 1


# -- real designs are found and named -------------------------------------------------------


def test_the_reason_names_place_shares_outcome_and_effect(tmp_path):
    found = look(scholarship(2), tmp_path)
    assert re.fullmatch(
        r"scholarship jumps at score = 70 \(0% just below, 100% just above\); gpa is [\d.]+ "
        r"higher just above \(95% interval [\d.]+ to [\d.]+\); graduated also moved",
        found.reason)
    k = found.key_numbers
    assert k["cutoff"] == 70 and k["cutoff_low"] <= 70 <= k["cutoff_high"]
    assert k["treated_below"] == 0 and k["treated_above"] == 1
    assert k["effect_low"] < 1 < k["effect_high"]
    assert k["p_value"] <= k["p_corrected"] < 0.05
    row = next(r for r in found.diagnostics["effects"] if r["outcome"] == "graduated")
    assert row["moved"] and row["low"] < 0.4 < row["high"]


def test_every_yes_no_outcome_is_measured(tmp_path):
    rng = np.random.default_rng(0)
    score = rng.uniform(0, 100, 400)
    training = (score >= 50).astype(int)
    found = look(pd.DataFrame({
        "baseline": rng.normal(size=400), "training": training, "score": score,
        "employed": rng.binomial(1, 0.2 + 0.6 * training)}), tmp_path)
    assert found.status == "credible"
    assert "employed is" in found.reason and "percentage points higher" in found.reason


def test_a_rule_and_its_take_up_are_both_designs(tmp_path):
    rng = np.random.default_rng(1)
    score = rng.uniform(0, 100, 600)
    eligible = (score >= 60).astype(int)
    enrolled = rng.binomial(1, 0.1 + 0.7 * eligible)
    found = look(pd.DataFrame({
        "earnings": 0.02 * score + 2 * enrolled + rng.normal(size=600),
        "eligible": eligible, "enrolled": enrolled, "score": score}), tmp_path)
    assert found.status == "credible"
    assert {d["treatment"] for d in found.diagnostics["designs"] if d["status"] in USABLE
            } == {"eligible", "enrolled"}


def test_a_recoded_column_does_not_hide_the_design_beside_it(tmp_path):
    rng = np.random.default_rng(1)
    age, income = rng.uniform(18, 90, 600), rng.uniform(10, 60, 600)
    subsidy = rng.binomial(1, np.where(income < 30, 0.9, 0.1))
    found = look(pd.DataFrame({
        "health": 0.01 * age + 1.5 * subsidy + rng.normal(size=600),
        "is_senior": (age >= 65).astype(int), "subsidy": subsidy, "age": age, "income": income,
    }), tmp_path)
    assert found.status == "credible"
    assert found.reason.startswith("subsidy drops at income = 30 ")
    assert ("is_senior", "age = 65") in designs(found)


def test_the_design_with_the_clearest_effect_speaks_first(tmp_path):
    """Two programmes, both with an effect. The rule moves every row across its cutoff, but
    what it does to hearing is small; the subsidy reaches fewer rows and changes spending a lot."""
    rng = np.random.default_rng(6)
    age, income = rng.uniform(40, 90, 1500), rng.uniform(10, 60, 1500)
    screened, subsidy = (age >= 65).astype(int), rng.binomial(1, np.where(income < 30, 0.8, 0.2))
    found = look(pd.DataFrame({
        "hearing": -0.02 * age + 0.6 * screened + rng.normal(size=1500), "age": age,
        "spending": 3 * subsidy + rng.normal(size=1500), "income": income,
        "screened": screened, "subsidy": subsidy}), tmp_path)
    usable = [d for d in found.diagnostics["designs"] if d["status"] == "credible"]
    assert [d["treatment"] for d in usable] == ["subsidy", "screened"]
    assert found.reason.startswith("subsidy drops at income = 30 ")


def test_a_rejected_rule_speaks_before_the_places_that_it_explains(tmp_path):
    """Whoever was short of a rule in two scores by less than 8 points got over it. The report
    spoke of the outcome instead, along which the treated share rises because the treatment
    works."""
    rng = np.random.default_rng(3)
    scores = rng.uniform(40, 100, (600, 2)).round(1)
    short = 150 - scores.sum(axis=1)
    lifted = (short > 0) & (short < 8)
    scores[lifted, 1] += (short[lifted] + rng.uniform(0, 3, lifted.sum())).round(1) + 0.1
    award = (scores.sum(axis=1) >= 150).astype(int)
    df = pd.DataFrame(scores, columns=["reading", "maths"]).assign(
        award=award, later=(0.02 * scores.sum(axis=1) + 3 * award + rng.normal(size=600)).round(2),
        age=rng.normal(17, 1, 600).round(2))
    found = look(df, tmp_path)
    assert found.status == "null" and "rows may have chosen their side" in found.reason
    assert re.search(r"\(\d+ just above for each one just below", found.reason)
    assert [d["running"] for d in found.diagnostics["designs"]] == [["reading", "maths"], ["later"]]


def test_the_treatment_in_other_words_is_no_effect(tmp_path):
    """The amount of a grant (0 for everybody without it), its label, a longer list with the
    grant among its values and the reversed column jump with it. None of them is a result or
    another change at the same place, and none is a second treatment."""
    rng = np.random.default_rng(2)
    need = rng.normal(50, 10, 300).round(1)
    grant = (need >= 55).astype(int)
    found = look(pd.DataFrame({
        "test_gain": rng.normal(size=300), "grant": grant, "need_index": need,
        "grant_amount": (grant * np.exp(rng.normal(6, 0.5, 300))).round(),
        "arm": np.where(grant == 1, "programme", "control"), "refused": 1 - grant,
        "support": np.where(grant == 1, "grant", rng.choice(["loan", "none"], 300))}), tmp_path)
    assert found.status == "design" and list(designs(found)) == [("grant", "need_index = 55")]
    design = found.diagnostics["designs"][0]
    assert design["also_changes"] == []
    why = {o["outcome"]: o["reason"] for o in design["outcomes"]}
    assert why == {"test_gain": None, "refused": "it is grant in other words",
                   "arm = programme": "it is grant in other words",
                   "support = grant": "it is grant in other words",
                   "support = loan": "a value of support, and it is grant in more detail",
                   "support = none": "a value of support, and it is grant in more detail",
                   "grant_amount": "it is the amount of grant: 0 in every row without it"}


def test_a_category_in_numbers_is_no_outcome_of_its_own_value(tmp_path):
    """Group 2 was listed as "the amount of group = 2: 2 in every row with it"."""
    rng = np.random.default_rng(2)
    points = rng.uniform(0, 100, 600).round(1)
    found = look(pd.DataFrame({
        "points": points, "gain": rng.normal(size=600),
        "group": np.where(points >= 60, 2, rng.choice([1, 3], 600))}), tmp_path)
    assert found.status == "design"
    design = designs(found)["group = 2", "points = 60"]
    assert [o["outcome"] for o in design["outcomes"]] == ["gain", "group = 1", "group = 3"]


def test_the_other_values_of_a_treatment_are_no_effect(tmp_path):
    """A published table has one yes/no column per region. Where one region ended along a
    number, the next one began, and that was reported as a credible effect of the region."""
    rng = np.random.default_rng(2)
    points = rng.uniform(0, 100, 900).round(1)
    grant = np.select([points >= 60, points >= 30], ["large", "small"], "none")
    df = pd.DataFrame(
        {
            "points": points,
            "gain": rng.normal(size=900),
            **{f"grant_{g}": (grant == g).astype(int) for g in ("none", "small", "large")},
        }
    )
    found = look(df, tmp_path)
    assert found.status == "design" and "none of" not in found.reason
    for design in found.diagnostics["designs"]:
        assert design["also_changes"] == []
        why = {o["outcome"]: o["reason"] for o in design["outcomes"]}
        assert why.pop("gain") is None and len(why) == 2
        assert set(why.values()) == {
            f"another answer to the same question as {design['treatment']} (no row has both)"}
    found = look(df, tmp_path, outcomes=("grant_none",))
    assert found.status == "null" or not found.diagnostics["designs"]


def test_the_outcome_in_other_words_is_no_treatment(tmp_path):
    """Passed was declared as the outcome, and the search took "failed" for a treatment."""
    rng = np.random.default_rng(2)
    score = rng.uniform(0, 100, 600)
    tutor = (score < 50).astype(int)
    passed = (rng.random(600) < np.where(tutor == 1, 0.8, 0.3)).astype(int)
    df = pd.DataFrame({"failed": 1 - passed, "score": score, "tutor": tutor, "passed": passed,
                       "result": np.where(passed == 1, "pass", "fail")})
    found = look(df, tmp_path, outcomes=("passed",))
    assert {d["treatment"] for d in found.diagnostics["designs"]} == {"tutor"}
    assert found.status == "credible" and "passed is" in found.reason
    left_out = {e["column"]: e["reason"] for e in found.diagnostics["searched"]["excluded"]}
    assert left_out["failed"] == "it is passed in other words"


def test_a_search_that_was_not_needed_reports_no_numbers(tmp_path):
    """The score alone decides the treatment, which leaves nothing for score and age together.
    That search does not run, and a p-value of 1 would claim that it did."""
    look(scholarship(1), tmp_path)
    report = json.loads((tmp_path / "discover_report.json").read_text())
    joint = [c for c in report["configs"] if c["candidate"]["treatment"] == "scholarship"
             and {"score", "age"} <= set(c["candidate"]["forcing"])]
    assert joint
    for c in joint:
        assert c["status"] == "scanned" and c["p_value"] is None and c["llr"] is None
        assert c["summary"]["note"].startswith("score = 70 alone decides scholarship")


def test_text_and_gaps_in_other_columns_cost_no_rows(tmp_path):
    clean = scholarship(2)
    rng = np.random.default_rng(5)
    messy = clean.assign(comment=[f"note {i} {rng.integers(1e9)}" for i in range(300)])
    for i in range(4):
        messy[f"gappy{i}"] = np.where(rng.random(300) < 0.45, np.nan, rng.integers(0, 9, 300))
    for df in (clean, messy):
        found = look(df, tmp_path)
        assert found.status == "credible"
        assert found.key_numbers["cutoff"] == 70 and found.key_numbers["n_rows"] == 300


@pytest.mark.parametrize("declared", [{}, {"outcomes": ["gpa"]}])
def test_an_outcome_known_for_a_third_of_the_rows_is_measured(declared, tmp_path):
    """The plan leaves out columns with many gaps. Here they cost nothing but their own rows."""
    df = scholarship(3, n=900)[["score", "scholarship", "gpa"]]
    df.loc[np.random.default_rng(1).random(900) < 0.65, "gpa"] = np.nan
    found = look(df, tmp_path, **declared)
    assert found.status == "credible" and "gpa is" in found.reason, found.reason
    assert found.key_numbers["n_rows"] == 900


@pytest.mark.parametrize("raised_by, status", [(0.0, "design"), (9.0, "credible")])
def test_an_outcome_known_for_other_people_needs_a_large_jump(raised_by, status, tmp_path):
    """A training gives one in three a job, mostly people who earn less. Wages are only known
    for people with a job, so their mean falls although nobody's wage changes."""
    rng = np.random.default_rng(1)
    score, able = rng.uniform(0, 100, 3000), rng.normal(size=3000)
    training = (score >= 70).astype(int)
    wage = 10 + 3 * able + raised_by * training + rng.normal(size=3000)
    job = rng.random(3000) < expit(3 * able + 3 * training - 1)
    found = look(pd.DataFrame({"score": score, "training": training,
                               "wage": np.where(job, wage, np.nan)}), tmp_path)
    assert found.status == status, found.reason
    (row,) = found.diagnostics["effects"]
    said = [row["note" if raised_by else "reason"],
            " ".join(found.diagnostics["caveats"]) if raised_by else found.reason]
    assert all("known for" in text and "just above" in text for text in said)


def test_rows_that_the_plan_leaves_out_are_counted(tmp_path):
    """Large tables are analysed on a sample. Whoever reads the row count has to know."""
    df, rng = scholarship(2, n=600), np.random.default_rng(0)
    df.loc[:19, "score"] = np.nan
    intake = study(df, rng=rng)
    intake.prep_plan.subsample = Subsample(n=400, seed=1)
    found = run_rdd(typed_frame(df)[0], intake, DeclaredInputs(), None, None, rng, tmp_path, {})
    numbers = found.key_numbers
    assert numbers["n_rows"] + numbers["n_rows_lost"] == 600 and numbers["n_rows"] <= 400
    assert any("400 of 600 rows" in c for c in found.diagnostics["caveats"])


@pytest.mark.parametrize("n", [300, 2000])
def test_whole_number_scores_are_ordinary_running_variables(n, tmp_path):
    rng = np.random.default_rng(n)
    score = rng.integers(0, 41, n)
    passed = (score >= 20).astype(int)
    found = look(pd.DataFrame({
        "earnings": 0.05 * score + 2 * passed + rng.normal(size=n), "passed": passed,
        "exam_score": score}), tmp_path)
    assert found.status == "credible" and found.key_numbers["cutoff"] == 20


@pytest.mark.parametrize("n, step", [(300, 1), (1000, 1), (1000, 2)])
def test_a_score_that_was_rounded_after_the_rule_was_applied(n, step, tmp_path):
    """69.6 points are no 70, but the file says 70 for both. One value with both kinds of
    students looked like a steep slope, or like a rule in two variables that sorts them."""
    df = scholarship(1.5, n=n, seed=1).drop(columns="student_id")
    df["score"] = step * np.round(df["score"] / step)
    at_70 = df.loc[df["score"] == 70, "scholarship"]
    assert set(at_70) == {0, 1}
    found = look(df, tmp_path)
    best = found.diagnostics["designs"][0]
    assert found.status == "credible" and best["rule"] and best["where"] == "score = 70"
    assert (best["treated_below"], best["treated_above"]) == (0, 1)
    assert found.key_numbers["n_rows"] == n - at_70.size
    assert any(f"{at_70.size} rows at score = 70 are left out" in c
               for c in found.diagnostics["caveats"])


@pytest.mark.parametrize("name, least, most, cut, exceptions, few", [
    ("grade", 1, 9, 5, 0.05, "grade has only 9 different values"),
    ("age", 50, 66, 65, 0.0, "age has only 2 different values from there on")])
def test_a_rule_that_few_values_show_is_not_denied(
        name, least, most, cut, exceptions, few, tmp_path):
    """Everybody from 65 on was insured, in a table of people from 50 to 66. The answer was
    "no treatment switches at a value of a running variable", in 5 of 5 such tables."""
    rng = np.random.default_rng(0)
    x = rng.integers(least, most + 1, 800)
    insured = ((x >= cut) ^ (rng.random(800) < exceptions)).astype(int)
    found = look(pd.DataFrame({name: x, "insured": insured, "height": rng.normal(170, 9, 800),
                               "visits": insured + rng.normal(size=800)}), tmp_path)
    assert found.status == "inconclusive"
    assert found.reason.startswith(f"insured may jump at {name} = {cut} (")
    assert found.reason.endswith(f"but {few}: too few to tell a cutoff from a slope")


def test_answers_on_scales_from_one_to_seven_are_no_cutoffs(tmp_path):
    """Four columns with few values each, and a treatment by lot that moves one of them."""
    for seed in range(4):
        rng = np.random.default_rng(seed)
        trained = rng.integers(0, 2, 500)
        df = pd.DataFrame({
            "trained": trained, "satisfied": (4 + 1.2 * trained + 1.4 * rng.normal(size=500)),
            "trust": 4 + 1.5 * rng.normal(size=500), "health": 5 + 1.5 * rng.normal(size=500)})
        df = df.round().clip(1, 7).assign(trained=trained, children=rng.binomial(7, 0.25, 500))
        found = look(df, tmp_path)
        assert found.status == "null", found.reason


def test_two_variables_that_both_decide_the_treatment_leave_the_question_open(tmp_path):
    """In a small table an outcome can separate the two groups as cleanly as the rule does.
    Nothing in the numbers says which of them came first."""
    rng = np.random.default_rng(2)
    score = rng.uniform(40, 100, 100).round(1)
    grant = (score >= 70).astype(int)
    df = pd.DataFrame({"score": score, "grant": grant,
                       "gpa": (3.4 * grant + rng.uniform(0, 3.3, 100)).round(2)})
    found = look(df, tmp_path)
    assert found.status == "inconclusive"
    assert "decides grant just as completely" in found.reason
    assert not found.diagnostics["effects_by_outcome"]
    found = look(df, tmp_path, roles={"score": "forcing"})
    assert found.status == "credible" and "gpa is" in found.reason
    others = [d for d in found.diagnostics["designs"] if d["where"].startswith("gpa")]
    assert [d["status"] for d in others] == ["null"]


@pytest.mark.parametrize("second", ["birth_year", "age_group"])
def test_one_measure_in_two_columns_is_no_rival_of_itself(tmp_path, second):
    """Everybody was asked in the course of 2018, so an age tells the year of birth up to one
    year. "Pension jumps at age = 65, but age may be a result of pension: birth_year = 1953
    decides pension just as completely" is not a doubt about the age."""
    rng = np.random.default_rng(0)
    born, asked = rng.uniform(1935, 1990, 1500), rng.uniform(2018, 2019, 1500)
    age = np.floor(asked - born)
    pension = (age >= 65) * 1
    df = pd.DataFrame({"age": age, "pension": pension,
                       "birth_year": np.floor(born), "age_group": np.floor(age / 5),
                       "health": 3 * pension - 0.05 * age + rng.normal(size=1500)})
    found = look(df[["age", second, "pension", "health"]], tmp_path)
    assert found.status == "credible", found.reason
    assert found.reason.startswith("pension jumps at age = 65 ")
    assert 2.5 < found.key_numbers["effect"] < 3.5
    others = [d for d in found.diagnostics["designs"] if d["running"] == [second]]
    assert all("is the boundary at age = 65 once more" in d["reason"] for d in others)


def test_the_order_of_the_rows_changes_nothing(tmp_path):
    """Whole-number scores tie, and which of them were the 50 nearest rows depended on the file."""
    df = scholarship(1.5, n=500, seed=2)
    df["score"] = np.floor(df["score"])
    df = df.drop(columns="student_id")
    facts = []
    for table in (df, df.sample(frac=1, random_state=1), df.sample(frac=1, random_state=2)):
        found = look(table.reset_index(drop=True), tmp_path)
        numbers = [found.key_numbers[k] for k in ("cutoff", "llr", "effect", "effect_low")]
        facts.append([found.status, *np.round(numbers, 6)])
    assert facts[0] == facts[1] == facts[2] and facts[0][:2] == ["credible", 70]


def test_few_requested_draws_do_not_hide_a_design(tmp_path):
    """With nine drawn tables no p-value can be below 0.10, and a perfect rule was "null"."""
    df = scholarship(3)
    df["scholarship"] = np.random.default_rng(1).binomial(1, np.where(df["score"] >= 70, .95, .05))
    df["gpa"] += 1.5 * (df["scholarship"] - (df["score"] >= 70))
    assert look(df, tmp_path, budget={"q": 9}).status == "credible"


def test_the_search_gains_from_more_rows(tmp_path):
    """The treated share moves from 35% to 65%: too little for 300 rows, enough for 4000."""
    def share_found(n):
        found = 0
        for seed in range(6):
            rng = np.random.default_rng(seed)
            z = rng.uniform(0, 100, n)
            f = look(pd.DataFrame({"y": rng.normal(size=n), "z": z,
                                   "t": rng.binomial(1, np.where(z >= 60, 0.65, 0.35))}),
                     tmp_path, outcomes=("y",))
            found += f.status in USABLE and abs(f.key_numbers["cutoff"] - 60) < 5
        return found

    assert share_found(300) < share_found(4000) >= 5


@pytest.mark.parametrize("rule, where", [
    (lambda a, b: (a >= 30) & (a < 70), r"\ba = 30\b"),
    (lambda a, b: a + b >= 100, r"\b[ab] \+ ((0\.9|1\.0)\d x )?[ab] = (99|100|101)"),
], ids=["treated band", "sum of two scores"])
def test_rules_with_two_edges_or_two_variables(rule, where, tmp_path):
    rng = np.random.default_rng(2)
    a, b = rng.uniform(0, 100, (2, 500))
    t = rule(a, b).astype(int)
    found = look(pd.DataFrame({"y": 2 * t + rng.normal(size=500), "t": t, "a": a, "b": b,
                               "unrelated": rng.normal(size=500)}), tmp_path)
    assert found.status == "credible"
    usable = [d["where"] for d in found.diagnostics["designs"] if d["status"] in USABLE]
    assert re.search(where, " ".join(usable)), usable
    assert not any("unrelated" in place for place in usable)  # the same rule, not another one


def test_a_rule_in_three_columns_leaves_the_outcome_to_be_measured(tmp_path):
    """Three scores are only searched together with all other columns. The outcome passed for a
    fourth part of the rule, so that there was nothing left to compare."""
    rng = np.random.default_rng(3)
    scores = rng.uniform(40, 100, (400, 3)).round(1)
    award = (scores.sum(axis=1) >= 225).astype(int)
    df = pd.DataFrame(scores, columns=["reading", "maths", "science"]).assign(
        award=award, later=(2 * award + rng.normal(size=400)).round(2),
        age=np.where(np.arange(400) % 10 == 0, np.nan, rng.normal(17, 1, 400).round(2)))
    found = look(df, tmp_path)
    best = found.diagnostics["designs"][0]
    assert found.status == "credible" and found.diagnostics["headline_outcome"] == "later"
    assert set(best["running"]) == {"reading", "maths", "science"}
    assert best["n_rows"] == 400  # a gap in the age costs nothing


# -- what decides the verdict ---------------------------------------------------------------


def test_only_a_declared_covariate_can_reject_a_design(tmp_path):
    df = scholarship(0)
    df["family_income"] = 50 + 20 * df["scholarship"] + np.random.default_rng(1).normal(0, 5, 300)
    guessed = look(df, tmp_path)
    assert guessed.status in USABLE  # an effect, or a rival explanation: nobody said which
    declared = look(df, tmp_path, roles={"family_income": "covariate"})
    assert declared.status == "null"
    assert "family_income, fixed before the treatment, jumps there, too" in declared.reason


@pytest.mark.parametrize("role", ["covariate", "ignore"])
def test_a_declared_covariate_is_held_constant(role, tmp_path):
    """Talent explains nearly all of the grades and hid an effect of one standard deviation."""
    df = scholarship(1.0, n=1000).drop(columns="graduated")
    df["talent"] = np.random.default_rng(1).normal(size=1000)
    df["gpa"] += 4.0 * df["talent"]
    drawn = {}
    found = look(df, tmp_path, roles={"talent": role}, artifacts=drawn)
    said = "with talent held constant" in found.reason
    assert said == (role == "covariate") == (found.status == "credible"), found.reason
    held = designs(found)["scholarship", "score = 70"]["outcomes"][0]["held"]
    assert list(held) == ["talent"] * said
    shown = {o["name"]: o["values"] for o in drawn["designs"][0]["outcomes"]}
    # the figure shows what was measured
    assert (np.std(shown["gpa" + " (talent held constant)" * said]) < 1.0) == said


@pytest.mark.parametrize("role", ["covariate", "ignore"])
def test_an_older_column_enters_the_background_of_the_search(role, tmp_path):
    rng = np.random.default_rng(2)
    df = pd.DataFrame({"size": rng.uniform(0, 100, 900).round(2), "need": rng.normal(size=900)})
    df["grant"] = 2 * df["need"] + 0.8 * (df["size"] >= 60) + 0.5 * rng.normal(size=900)
    df["result"] = df["grant"] + rng.normal(size=900)
    found = look(df, tmp_path, roles={"size": "forcing", "need": role}, treatment="grant",
                 outcomes=("result",))
    said = any("cutoffs of grant were searched with need held constant" in c
               for c in found.diagnostics["caveats"])
    assert said == (role == "covariate") == (found.status == "credible"), found.reason
    assert found.diagnostics["designs"][0]["where"].startswith("size = 60") or not said


def test_an_age_group_is_not_held_constant_along_the_age(tmp_path):
    """It changes exactly where the pension starts and would take its jump away."""
    rng = np.random.default_rng(0)
    age, own = rng.uniform(0, 100, 900).round(1), rng.normal(size=900)
    df = pd.DataFrame({"age": age, "own": own, "group": np.digitize(age, [20, 40, 70])})
    df["pension"] = (rng.random(900) < np.where(age >= 70, 0.8, 0.2)).astype(int)
    df["spending"] = 0.03 * age + 2 * df["pension"] + own + rng.normal(size=900)
    found = look(df, tmp_path, roles={"age": "forcing", "own": "covariate", "group": "covariate"},
                 treatment="pension", outcomes=("spending",))
    assert found.status == "credible" and "with own held constant" in found.reason, found.reason
    assert ("cutoffs of pension were searched with group, own held constant: declared as fixed "
            "before the treatment (but not group along age, beside which it says nothing)"
            ) in found.diagnostics["caveats"]


def income_limit(effect, seed, n=500):
    """A subsidy below an income of 45, with the columns that people compute from incomes."""
    rng = np.random.default_rng(seed)
    income = rng.gamma(4, 12, n) + 5
    subsidy = (income < 45).astype(int)
    return pd.DataFrame({
        "income": income, "subsidy": subsidy,
        "spending": 100 + 0.5 * income + 8 * effect * subsidy + rng.normal(0, 8, n),
        "log_income": np.log(income), "income_group": np.floor(income / 15) * 15,
        "tax": 0.2 * np.maximum(income - 45, 0), "gap_to_limit": np.abs(income - 45),
        "band": pd.cut(income, [0, 15, 30, 45, 60, 1e9], labels=list("abcde")).astype(str)})


COMPUTED = {"log_income", "income_group", "tax", "gap_to_limit", "band"}


def test_columns_computed_from_the_running_variable_are_no_effects(tmp_path):
    """They have no scatter, so any error of approximation looked like a certain jump:
    three of four tables without an effect were called credible."""
    for seed in range(4):
        found = look(income_limit(0, seed), tmp_path, seed)
        assert found.status != "credible", found.reason
        assert not COMPUTED & {r["outcome"] for r in found.diagnostics["effects"] if r["moved"]}
        changed = {c["column"] for d in found.diagnostics["designs"] for c in d["also_changes"]}
        assert not COMPUTED & changed


@pytest.mark.parametrize("column", sorted(COMPUTED))
def test_a_computed_covariate_cannot_reject_a_design(tmp_path, column):
    df = income_limit(2, 0)[["income", "subsidy", "spending", column]]
    found = look(df, tmp_path, roles={column: "covariate", "income": "forcing"})
    assert found.status == "credible", found.reason
    check = found.diagnostics["designs"][0]["checks"]["fixed_before"][column]
    assert np.isnan(check["p_value"]) and "determined by the running variable" in check["reason"]


@pytest.mark.parametrize("name", ["time_to_treat", "eventtime"])
def test_the_start_of_a_policy_is_no_cutoff_in_event_time(name, tmp_path):
    """Each state starts the policy in its own year, so it switches at time_to_treat = 0 by
    construction. A policy that did nothing was a usable design in 10 of 10 panels."""
    rng = np.random.default_rng(0)
    state, year = np.divmod(np.arange(14 * 24), 24)
    since = year - rng.integers(6, 19, 14)[state]
    df = pd.DataFrame({name: since, "state": state, "year": 1985 + year, "policy": (since >= 0) * 1,
                       "deaths": rng.normal(50, 5, 14)[state] + rng.normal(size=336)})
    for declared in ({}, {"unit": "state", "time": "year"}):
        found = look(df, tmp_path, **declared)
        assert found.status == "inconclusive"
        assert f"policy is a deterministic step in the time column {name}" in found.reason


def test_a_date_of_birth_is_a_running_variable(tmp_path):
    """Before and after a day in calendar time are no two groups of comparable rows, so dates
    are left to the search over time, unless the name or a declaration tells that a date is
    one of birth. The answer names the month and not 1990.5."""
    rng = np.random.default_rng(0)
    born = pd.Timestamp("1985-01-01") + pd.to_timedelta(rng.integers(0, 3650, 800), unit="D")
    reform = (born >= "1990-07-01").astype(int)
    df = pd.DataFrame({"born": born.strftime("%Y-%m-%d"), "reform": reform,
                       "income": 2 * reform + rng.normal(size=800)})
    asked = df.rename(columns={"born": "asked_on"})
    assert look(asked, tmp_path).status == "inconclusive"
    for found in (look(df, tmp_path), look(asked, tmp_path, roles={"asked_on": "forcing"})):
        assert found.status == "credible" and abs(found.key_numbers["cutoff"] - 1990.5) < 0.05
        assert " = Jul 1990 (0% just below, 100% just above)" in found.reason


@pytest.mark.parametrize("first, name", [("1990-08-31", "31 Aug 1990"), ("1990-09-01", "Sep 1990")])
def test_a_rule_by_day_of_birth_names_the_day(first, name, tmp_path):
    """A rule for everybody born from 31 August 1990 on was at "born = Aug 1990", which reads
    as if it began four weeks earlier. The first of a month needs no day."""
    rng = np.random.default_rng(0)
    days = rng.permutation(np.arange(800) % 365)
    born = pd.Timestamp("1990-03-01") + pd.to_timedelta(days, unit="D")
    later = (born >= first).astype(int)
    df = pd.DataFrame({"born": born.strftime("%Y-%m-%d"), "later": later,
                       "income": 2 * later + rng.normal(size=800)})
    artifacts = {}
    found = look(df, tmp_path, artifacts=artifacts)
    assert found.status == "credible"
    assert f"later jumps at born = {name} (0% just below, 100% just above)" in found.reason
    assert artifacts["designs"][0]["running_scale"] == "date"  # else the axis says 1990, 1990, 1991


def test_a_year_of_birth_hides_no_rule_by_age(tmp_path):
    """With the year of birth in the table, a pension from 65 on only seemed to tell the time.
    It was not tested, and the answer was "no treatment switches"."""
    rng = np.random.default_rng(0)
    born = rng.integers(1930, 2000, 1500)
    pension = (born <= 1955).astype(int)
    df = pd.DataFrame({"age": 2020 - born, "birth_year": born, "pension": pension,
                       "health": 3 * pension + rng.normal(size=1500) - 0.1 * (2020 - born)})
    for frame, where in ((df, "jumps at age "
                              "= 65"), (df.drop(columns="age"), "drops at birth_year = 1956")):
        found = look(frame, tmp_path)
        assert found.status == "credible" and found.reason.startswith(f"pension {where} ")


def test_rows_that_chose_their_side_reject_the_design(tmp_path):
    rng = np.random.default_rng(0)
    df = scholarship(1, n=1500)
    pushed = df["score"].between(64, 69.99) & (rng.random(1500) < 0.7)
    df.loc[pushed, "score"] = rng.uniform(70, 76, int(pushed.sum())).round(2)
    df["scholarship"] = (df["score"] >= 70).astype(int)
    found = look(df, tmp_path)
    assert found.status == "null" and "rows may have chosen their side" in found.reason
    assert found.key_numbers["density_ratio"] > 1.5
    assert not found.diagnostics["effects_by_outcome"]  # no numbers that somebody could quote


def test_points_guessed_in_fives_raise_no_doubt_about_the_rule(tmp_path):
    """On a scale from 0 to 30 the pile at 15 made the stretch below it look empty, as if the
    treatment had pushed the points apart."""
    for seed in range(6):
        rng = np.random.default_rng(seed)
        points = rng.uniform(0, 30, 2000)
        points = np.where(rng.random(2000) < 0.4, 5 * np.round(points / 5), np.round(points))
        found = look(pd.DataFrame({"points": points, "course": (points >= 15).astype(int),
                                   "grade": rng.normal(0, 1, 2000).round(2)}), tmp_path)
        assert found.status in USABLE and found.key_numbers["cutoff"] == 15


@pytest.mark.parametrize("least", [0, 1000])  # an income of zero has no logarithm
def test_skewed_incomes_guessed_in_round_thousands_accuse_nobody(least, tmp_path):
    """Equal bins from the lowest to the highest income describe the rows near the cutoff badly,
    and on a logarithmic scale they hold one round thousand here and two there."""
    accused = 0
    for seed in range(16):
        rng = np.random.default_rng(seed)
        income = np.exp(rng.normal(10.3, 1.3, 4000))
        guess = np.maximum(1000 * np.round(income / 1000), least)
        found = look(pd.DataFrame({
            "income": np.where(rng.random(4000) < 0.6, guess, np.round(income)),
            "benefit": (income < 30_000).astype(int),
            "rent": rng.normal(500, 100, 4000).round()}), tmp_path)
        assert found.key_numbers["cutoff"] == 30_000
        accused += found.status not in USABLE
    assert accused <= 3


def test_declared_outcomes_are_measured_and_never_searched_along(tmp_path):
    found = look(scholarship(2), tmp_path, outcomes=("gpa",))
    searched = {z for c in found.diagnostics["searched"]["role_space"]["forcing"] for z in [c]}
    assert "gpa" not in searched
    assert {r["outcome"] for r in found.diagnostics["effects"]} == {"gpa"}


def test_a_dose_that_is_declared_as_the_treatment_is_searched(tmp_path):
    """Without a yes/no column nobody can guess the treatment, but somebody named it."""
    rng = np.random.default_rng(0)
    age = rng.uniform(20, 80, 800).round(1)
    dose = (rng.gamma(4, 1, 800) + 4 * (age >= 60)).round(2)
    df = pd.DataFrame({"age": age, "dose": dose, "weight": rng.normal(75, 12, 800).round(1),
                       "pressure": (90 + 0.5 * age - 2 * dose + rng.normal(0, 5, 800)).round(1)})

    def ask(**declared):
        return survey(df, rng=np.random.default_rng(1), out_dir=tmp_path / str(len(declared)),
                      **declared).families["rdd"]

    assert ask().status == "skipped"
    found = ask(treatment="dose", outcomes=["pressure"])
    assert found.status == "credible", found.reason
    assert found.reason.startswith("dose jumps at age = 60"), found.reason


def test_the_interval_of_the_effect_narrows_with_the_table(tmp_path):
    width = {}
    for n in (400, 6400):
        k = look(scholarship(1, n=n, seed=4), tmp_path, outcomes=("gpa",)).key_numbers
        assert k["effect_low"] < 0.5 < k["effect_high"]
        width[n] = k["effect_high"] - k["effect_low"]
    assert width[6400] < width[400] / 2.5  # four times the precision would be the ideal


# -- what figures and DEE are given ---------------------------------------------------------


def test_artifacts_describe_the_best_design(tmp_path):
    art = {}
    found = look(scholarship(2), tmp_path, artifacts=art, budget={"q": 5})
    best = art["designs"][0]
    assert (best["treatment"], best["running"], best["cutoff"]) == ("scholarship", ["score"], 70)
    assert best["running_values"].shape == best["treatment_values"].shape == (300,)
    gpa = next(o for o in best["outcomes"] if o["name"] == "gpa")
    (below, _), (above, _) = gpa["lines"]
    assert above - below == pytest.approx(1, abs=0.4) and gpa["bandwidth"] > 0
    # DEE compares rows that are alike in everything, not only in the score
    spec = art["dee"]["ds"].spec
    assert (spec.treatment, set(spec.forcing)) == ("scholarship", {"score", "age"})
    assert spec.outcome == found.diagnostics["headline_outcome"] == "gpa"


def hidden_cause(seed, n=2500):
    """Money from score 0.2 on, and to the ambitious, who also earn more whatever they get."""
    rng = np.random.default_rng(seed)
    score, drive = rng.normal(size=(2, n))
    grant = 3.2 * ((score >= 0.2) - 0.5) + 0.9 * drive + 0.6 * rng.normal(size=n) > 0
    pay = 0.5 * score + grant + drive + 0.5 * rng.normal(size=n)
    return pd.DataFrame({"score": score.round(3), "distance": rng.normal(size=n).round(3),
                         "grant": grant.astype(int), "pay": pay.round(3)})


def test_what_the_treatment_moves_does_not_decide_about_it(tmp_path):
    """Before: "grant jumps at pay + 1.1 x score = 0.66" was a second design. Pay tells who is
    ambitious and who got the grant, so the share with a grant is steep along it."""
    for seed in range(3):
        best, *others = designs(
            look(hidden_cause(seed), tmp_path / str(seed), seed=seed)).values()
        assert (best["running"], best["status"]) == (["score"], "credible")
        assert not [d for d in others if d["status"] in ("credible", "design")]
        for d in others:
            if d["status"] == "null" and "pay" in d["running"]:
                assert "but pay itself changes at score = 0.2" in d["reason"]


def test_a_second_rule_for_the_same_treatment_survives(tmp_path):
    rng = np.random.default_rng(4)
    n = 3000
    age, income = rng.uniform(20, 90, n), rng.uniform(0, 100, n)
    entitled = (age >= 65) | (income < 30)
    help_ = rng.random(n) < np.where(entitled, 0.9, 0.1)
    df = pd.DataFrame({"age": age.round(1), "income": income.round(1), "help": help_.astype(int),
                       "health": (50 - 0.1 * age + 8 * help_ + rng.normal(0, 5, n)).round(1)})
    usable = [d for d in designs(look(df, tmp_path)).values() if d["status"] == "credible"]
    assert {tuple(d["running"]) for d in usable} >= {("age",), ("income",)}


def test_a_boundary_is_reported_with_the_variables_it_needs(tmp_path):
    """The line through reading and maths is found again when a third variable takes part."""
    rng = np.random.default_rng(5)
    n = 3000
    reading, maths, height = rng.uniform(0, 100, n), rng.uniform(0, 100, n), rng.normal(0, 1, n)
    place = rng.random(n) < np.where(reading + maths >= 110, 0.9, 0.1)
    df = pd.DataFrame({"reading": reading.round(1), "maths": maths.round(1),
                       "height": height.round(2), "place": place.astype(int),
                       "wage": (10 + 0.02 * reading + 4 * place + rng.normal(0, 3, n)).round(2)})
    usable = [
        d for d in designs(look(df, tmp_path)).values() if d["status"] in ("credible", "design")
    ]
    assert usable  # one line may be found at two of its places
    assert all(set(d["running"]) == {"reading", "maths"} for d in usable)


@pytest.mark.parametrize("seed", [0, 2])
def test_a_number_for_the_whole_country_does_not_tell_who_is_treated(tmp_path, seed):
    """Fifty states adopted a law in years of their own, and the interest rate was the same for
    all of them. "The law drops at policy_rate = 2.8" was a jump from one year to another."""
    rng = np.random.default_rng(seed)
    state, year = np.divmod(np.arange(1000), 20)
    start = rng.choice([*range(4, 18), 99], 50)
    nation = np.cumsum(rng.normal(size=20)) * 0.6 + 6
    rate = 3 + np.sin(np.arange(20) / 3) + 0.2 * rng.normal(size=20)
    df = pd.DataFrame({
        "state": [f"s{i:02d}" for i in state], "year": 2000 + year,
        "law": (year >= start[state]) * 1, "us_unemployment": nation[year].round(2),
        "policy_rate": rate[year].round(2),
        "income": rng.normal(size=50)[state] + 0.05 * year + 0.5 * rng.normal(size=1000)})
    found = look(df, tmp_path)
    assert found.status == "null", found.reason
    left_out = {e["column"]: e["reason"] for e in found.diagnostics["searched"]["excluded"]}
    assert left_out["policy_rate"] == (
        "the same for all rows at the same year, so it cannot tell who of them is treated")


def test_a_declared_number_for_the_whole_country_is_judged_by_its_dates(tmp_path):
    """A thousand rows are 40 interest rates. With each row on its own, a law that had nothing
    to do with the rate jumped at 2.3, and income was "0.73 higher (0.44 to 1.5)"."""
    rng = np.random.default_rng(0)
    state, year = np.divmod(np.arange(50 * 40), 40)
    start = rng.choice([*range(4, 38), 99], 50)
    rate = 3 + np.sin(np.arange(40) / 3) + 0.2 * rng.normal(size=40)
    df = pd.DataFrame({
        "state": [f"s{i:02d}" for i in state], "year": 1970 + year,
        "law": (year >= start[state]) * 1, "policy_rate": rate[year].round(2),
        "income": rng.normal(size=50)[state] + 0.05 * year + 0.5 * rng.normal(size=2000)})
    found = look(df, tmp_path, roles={"policy_rate": "forcing", "law": "treatment"})
    assert found.status in ("null", "inconclusive"), found.reason


def test_a_declared_year_with_few_values_is_no_date(tmp_path):
    """People born in 14 years, in a column that is just called year: they are 1,500 people."""
    rng = np.random.default_rng(0)
    year = rng.integers(0, 14, 1500)
    drafted = (year >= 7) * 1
    df = pd.DataFrame({"year": 1940 + year, "drafted": drafted,
                       "wage": 30 - 0.1 * year + 2 * drafted + 3 * rng.normal(size=1500)})
    found = look(df, tmp_path, roles={"year": "forcing"})
    assert found.status == "credible", found.reason
    assert found.reason.startswith("drafted jumps at year = 1947 ")


def test_a_column_for_one_year_is_no_treatment(tmp_path):
    """Pass rates rise over the years, so many reach 100 in the last ones. "y96 jumps at a pass
    rate of 100" was credible, and other tables had y96 as an effect of their treatment."""
    rng = np.random.default_rng(0)
    school, year = np.divmod(np.arange(1500), 5)
    passed = np.minimum(100, 80 + 4 * year + rng.normal(size=300)[school] * 8
                        + 6 * rng.normal(size=1500)).round(1)
    df = pd.DataFrame({"school": school + 1001, "year": 1993 + year, "pass_rate": passed,
                       "y96": (year == 3) * 1, "price_index": (3 * rng.normal(size=5) + 90)[year],
                       "spending": rng.normal(50, 5, 1500)})
    df["y94"] = (year == 1) * 1
    for column, found in (("y96", look(df, tmp_path)),
                          ("y94", look(df, tmp_path, treatment="y94"))):
        assert found.status == "inconclusive" and found.reason == (
            f"nothing could be tested: {column}: the same for all rows at the same year, so "
            "nothing that differs between them decides it; the search over time (natex sweep) "
            "covers this")
    df["grant"] = (df["spending"] < 48) * 1
    found = look(df, tmp_path)
    assert found.reason.startswith("grant drops at spending = 48 ")
    d, = [d for d in found.diagnostics["designs"] if d["treatment"] == "grant"]
    assert [o["outcome"] for o in d["outcomes"]] == ["pass_rate"]


def test_an_alarm_for_everybody_follows_a_number_of_the_day(tmp_path):
    """All hospitals have the same air and the same alarm. A day is one observation of the
    rule, and what differs between the hospitals cannot be its reason."""
    rng = np.random.default_rng(0)
    hospital, day = np.divmod(np.arange(12 * 500), 500)
    air = np.zeros(500)
    for i, e in enumerate(rng.normal(size=499)):
        air[i + 1] = 0.6 * air[i] + e
    air = (100 + 20 * air).round(1)
    alarm = (rng.random(500) < np.where(air >= 100, 0.9, 0.1)) * 1
    df = pd.DataFrame({
        "hospital": [f"h{i:02d}" for i in hospital],
        "date": (pd.Timestamp("2015-01-01") + pd.to_timedelta(day, "D")).strftime("%Y-%m-%d"),
        "air_quality": air[day], "alarm": alarm[day], "staff": rng.integers(50, 99, 6000),
        "visits": 40 + (3 * rng.normal(size=500) + 4 * alarm)[day] + rng.normal(size=6000)})
    found = look(df, tmp_path)
    assert found.status == "credible", found.reason
    assert found.reason.startswith("alarm jumps at air_quality = 100 ")
    assert found.key_numbers["n_configs_scanned"] == 1
