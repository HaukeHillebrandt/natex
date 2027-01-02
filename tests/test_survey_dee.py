"""The DEE family of the survey: a check of the discontinuity result, never a finding of its own.

Rates quoted in comments are shares of simulated tables, before and after the repair.
"""

import importlib.util
import re
import tracemalloc
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from natex.data.parse import dates_to_decimal_years, typed_frame
from natex.data.spec import Dataset, DatasetSpec
from natex.dee.cutoffs import one_row_each
from natex.intake.analyst import study
from natex.survey import survey
from natex.survey.families import RUNNERS
from natex.survey.families import dee as dee_family
from natex.survey.families.common import FamilyResult
from natex.survey.families.dee import run_dee, where_it_differs
from natex.survey.registry import DeclaredInputs
from natex.sweep.columns import Variable

_RUNNING = ["score", "distance", "age", "height", "rooms"]


def _table(rng, n=2000, effect=1.0, jump=3.2, columns=2):
    """Grants start at a score of 0.2, about 7% break the rule on either side, and those who
    break it differ in drive, which nobody recorded. With and without a grant, people alike
    in everything on record differ by about 1.7 in income without any effect of the grant."""
    x, drive = rng.normal(size=(n, columns)), rng.normal(size=n)
    pull = jump * ((x[:, 0] >= 0.2) - 0.5) + 0.9 * drive + 0.6 * rng.normal(size=n)
    df = pd.DataFrame(x, columns=_RUNNING[:columns])
    df["grant"] = (pull > 0).astype(int)
    df["income"] = 0.5 * x[:, 0] + effect * df.grant + drive + 0.5 * rng.normal(size=n)
    df["mood"] = 0.3 * x[:, 0] + rng.normal(size=n)
    return df


def _given(df, cutoffs=(0.2,), also=(), running=None, p_values=None, outcome="income"):
    """What the discontinuity family hands over: its designs, and the table with every running
    variable that the grant leaves alone. ``also`` are other columns that jump at the cutoff,
    ``p_values`` those of the outcomes."""
    running = running or [c for c in df.columns if c in _RUNNING]
    x = df["score"].to_numpy(dtype=float)
    designs = [SimpleNamespace(
        treatment="grant", running=["score"], where=f"score = {c:g}", status="credible",
        yes_no=df["grant"].nunique() == 2, also_changes=[{"column": a} for a in also],
        outcomes=[SimpleNamespace(outcome=o, p_value=p, moved=p < 0.05)
                  for o, p in (p_values or {}).items()],
        boundary=SimpleNamespace(
            position=np.where((x >= low) & (x < high), x, np.nan), cutoff=c, interval=(c, c),
            running=(Variable("score", "score", "numeric", x),), p_corrected=0.0),
    ) for low, c, high in zip(
        (-np.inf, *cutoffs[:-1]), cutoffs, (*cutoffs[1:], np.inf), strict=True)]
    return {"rdd": {"designs": designs, "ds": Dataset(df, DatasetSpec(
        treatment="grant", outcome=outcome, forcing=running, covariates=running))}}


def _run(df, given=None, seed=0, **declared):
    rng = np.random.default_rng(seed)
    art = {} if given is None else dict(given)
    r = run_dee(typed_frame(df)[0], study(df, rng=rng), DeclaredInputs(**declared), None, None, rng,
                None, art)
    return r, art


@pytest.fixture(scope="module")
def corrected():
    df = _table(np.random.default_rng(1))
    return _run(df, _given(df), treatment="grant", outcomes=["income"])


def test_the_plain_comparison_is_corrected_toward_the_truth(corrected):
    r, art = corrected
    k = r.key_numbers
    assert r.status == "design"  # computed; a check is never a credible finding of its own
    assert k["plain"] > 2.3  # the truth is 1.0
    assert k["ci_low"] < 1.0 < k["ci_high"] < k["plain"]
    # each of the two models on its own: the plain comparison minus its error, and the jumps
    assert [k["debiased"], k["direct"]] == pytest.approx([1.0, 1.0], abs=0.4)
    assert k["n_places"] >= 3
    assert "not separate evidence" in r.reason
    assert f"The jumps at {k['n_places']} places along score = 0.2 correct" in r.reason
    assert f"income is {k['plain']:.2g} higher with grant than without" in r.reason
    assert f"the difference to {k['effect']:.2g} (95% interval" in r.reason
    assert "of the plain difference has other causes" in r.reason


def test_the_answer_is_about_those_who_follow_the_rule():
    """Half of those above the cutoff decline the grant, and whoever gains most takes it. The
    jumps then show 1.33, the gain of those who follow the rule; the average over all is 1."""
    rng = np.random.default_rng(501)
    x, drive = rng.normal(size=(2500, 2)), rng.normal(size=2500)
    wish = 0.9 * drive + 0.6 * rng.normal(size=2500)
    above, below = wish > 0, wish > 1.8  # with and without the offer
    df = pd.DataFrame(x, columns=["score", "distance"])
    df["grant"] = np.where(df.score >= 0.2, above, below).astype(int)
    gain = 1 + 0.6 * drive
    df["income"] = 0.5 * df.score + gain * df.grant + drive + 0.5 * rng.normal(size=2500)
    r, _ = _run(df, _given(df), treatment="grant", outcomes=["income"])
    k, follow = r.key_numbers, gain[above & ~below].mean()
    assert follow > 1.25 and k["ci_low"] < follow < k["ci_high"] < k["plain"] - 1
    assert any("the effect for those who follow the rule" in c for c in r.diagnostics["caveats"])


def test_a_treatment_of_ones_and_twos_says_which_of_them_is_yes():
    df = _table(np.random.default_rng(1))
    df["grant"] = 2 - df.grant  # 1 for a grant, 2 for none
    r, _ = _run(df, _given(typed_frame(df)[0]), treatment="grant", outcomes=["income"])
    assert r.key_numbers["effect"] < 0
    assert r.reason.endswith("In grant the value 2 counts as yes and 1 as no.")


def test_a_single_cutoff_says_what_it_takes_for_granted(corrected):
    """With a cutoff one standard deviation off the middle and an effect that rises by .6 per
    standard deviation of the score, the interval was right in 27 of 35 tables."""
    says = ("All places lie at score = 0.2: if the effect or the error of the plain comparison "
            "depends on score, the average is off")
    assert any(says in c for c in corrected[0].diagnostics["caveats"])


def test_the_headline_is_the_estimate_the_model_weights_choose(corrected):
    # Before: the mean of the debiasing model alone, without an interval, whatever its weight.
    k = corrected[0].key_numbers
    w = k["w_debias"]
    assert k["effect"] == pytest.approx(w * k["debiased"] + (1 - w) * k["direct"])
    assert k["ci_high"] - k["effect"] == pytest.approx(k["effect"] - k["ci_low"])
    assert k["se"] > 0.05


def test_the_artifacts_hold_what_a_figure_needs(corrected):
    r, art = corrected
    n = r.key_numbers["n_places"]
    for key in ("tau", "se", "plain", "labels"):
        assert len(art[key]) == n
    assert np.mean(art["plain"]) > np.mean(art["tau"]) + 0.8  # the gap the figure shows
    assert art["along"] == "score = 0.2" and art["labels"][0].startswith("distance near −")
    assert art["average"]["low"] < art["average"]["effect"] < art["average"]["high"]
    assert art["average"]["plain"] == r.key_numbers["plain"]


@pytest.mark.parametrize("plain, low, high, says", [
    (2.0, 0.5, 1.5, "25% to 75% of the plain difference has other causes"),
    (-2.0, -1.5, -0.5, "25% to 75% of the plain difference has other causes"),
    (2.0, -0.5, 1.5, "may come entirely from other causes"),
    (2.0, 1.5, 2.5, "nothing here speaks against the plain comparison"),
    (2.0, -1.0, 2.5, "fits the plain comparison as well as no effect at all"),
    (2.0, -1.5, -0.5, "points the wrong way"),
    (2.0, 2.5, 3.5, "shows too little"),
])
def test_the_last_words_follow_the_interval(plain, low, high, says):
    a = {"plain": plain, "effect": (low + high) / 2, "ci_low": low, "ci_high": high}
    assert says in dee_family._verdict(a)


def test_it_checks_the_cutoff_it_is_given_and_searches_no_other():
    # Before: the first candidate of the search plan, scanned again, whatever had been found.
    df = _table(np.random.default_rng(2))
    r, art = _run(df, _given(df, cutoffs=(-0.6,)))
    assert r.status == "inconclusive" and not art
    assert "along score = -0.6, the jump in grant is clear at only 0 of them" in r.reason
    assert "at least 3 are needed" in r.reason


def test_every_outcome_is_answered():
    df = _table(np.random.default_rng(4))
    r, art = _run(df, _given(df))
    answers = {a["outcome"]: a for a in r.diagnostics["outcomes"]}
    assert set(answers) == {"income", "mood"}
    assert art["outcome"] == "income"  # the outcome of the discontinuity result leads
    assert answers["mood"]["ci_low"] < 0 < answers["mood"]["ci_high"]
    a = answers["income"]  # both intervals hold together: 97.5% each
    assert (a["ci_high"] - a["ci_low"]) / a["se"] == pytest.approx(
        2 * stats.t.isf(0.0125, a["n_places"] - 1))


def _with_spending(rng):
    """The grant moves a second outcome, and nothing in the table says that it is one."""
    df = _table(rng)
    drive = df.income - 0.5 * df.score - df.grant
    return df.assign(spending=0.9 * df.grant + 0.5 * drive + 0.4 * rng.normal(size=len(df)))


def test_a_second_outcome_is_not_held_against_a_place():
    # Before: a place counted as unbalanced for income when spending jumped there as well.
    df = _with_spending(np.random.default_rng(102))
    r, art = _run(df, _given(df), seed=2)
    assert {"income", "spending"} <= {a["outcome"] for a in r.diagnostics["outcomes"]}
    assert art["outcome"] == "income"


def test_with_many_outcomes_the_clearest_are_checked(monkeypatch):
    # A full check takes a second or two, and a wide table has hundreds of columns.
    monkeypatch.setattr(dee_family, "MAX_OUTCOMES", 2)
    rng = np.random.default_rng(12)
    df = _with_spending(rng)
    noise = {f"m{j}": rng.normal(size=len(df)) for j in range(3)}
    df = df.assign(**noise)[["mood", *noise, "spending", "income", "score", "distance", "grant"]]
    r, _ = _run(df, _given(df, p_values={"mood": 0.4, "spending": 1e-9, "m0": np.nan}))
    assert {a["outcome"] for a in r.diagnostics["outcomes"]} == {"income", "spending"}
    assert set(r.diagnostics["not_computed"]) == {"mood", *noise}
    assert r.key_numbers["n_outcomes"] == 6  # the intervals allow for all that were looked at
    k = r.key_numbers
    assert (k["ci_high"] - k["ci_low"]) / k["se"] == pytest.approx(
        2 * stats.t.isf(0.025 / 6, k["n_places"] - 1))


def test_nobody_is_made_alike_in_something_that_the_grant_moves():
    # Hours of training follow from the grant, and nobody declared them as an outcome.
    rng = np.random.default_rng(17)
    df = _table(rng)
    df["training"] = 20 + 6 * df.grant + 5 * rng.normal(size=len(df))
    df["region"] = rng.choice(["north", "south", "east"], len(df))
    r, _ = _run(df, _given(df, also=["training"]), treatment="grant", outcomes=["income"])
    assert r.status == "design", r.reason
    # the other possibility is no less real: with a trait that jumps by half a standard deviation
    # the corrected effect was off by 0.6
    assert ("Rows were not made alike in training, because that may be an effect of grant. If it "
            "is not, it may be what moves income.") in r.reason
    assert r.diagnostics["alike_in"] == ["score", "distance", "mood", "region"]


def test_who_is_eligible_is_the_rule_and_no_effect_of_the_grant():
    df = _table(np.random.default_rng(1))
    df["eligible"] = np.where(df.score >= 0.2, "yes", "no")
    df = typed_frame(df)[0]
    r, _ = _run(df, _given(df, also=["eligible"]), treatment="grant", outcomes=["income"])
    assert r.status == "design" and "Rows were not made alike" not in r.reason, r.reason
    assert ("eligible only tells on which side of score = 0.2 a row lies, so nothing can be "
            "compared in it. If it is more than the rule, such as another benefit from the same "
            "point on, that may be what moves income.") in r.reason
    assert r.diagnostics["alike_in"] == ["score", "distance", "mood"]
    assert r.key_numbers["ci_low"] < 1.0 < r.key_numbers["ci_high"]


def test_the_plain_comparison_uses_every_column_on_record():
    # Parents' wealth drives grants and income and is on record, so a comparison without it
    # would be a straw man.
    rng = np.random.default_rng(19)
    df = _table(rng)
    wealth = rng.normal(size=len(df))
    df["grant"] = (2.4 * ((df.score >= 0.2) - 0.5) + wealth
                   + rng.normal(size=len(df)) > 0).astype(int)
    df["income"] = 0.5 * df.score + df.grant + 2 * wealth + 0.5 * rng.normal(size=len(df))
    blind, _ = _run(df, _given(df), outcomes=["income"])
    r, _ = _run(df.assign(wealth=wealth), _given(df.assign(wealth=wealth)), outcomes=["income"])
    assert blind.key_numbers["plain"] > 2.5
    assert "of the plain difference has other causes" in blind.reason
    assert 0.8 < r.key_numbers["plain"] < 1.4  # the truth is 1.0
    assert "nothing here speaks against the plain comparison" in r.reason


def test_many_columns_do_not_hide_the_places(monkeypatch):
    # Before: along six columns at once the 50 nearest rows are far apart, and no place was
    # found in any of 12 tables; and five columns gave 8^5 lattice points, 8.6 GB.
    encode, encoded = Dataset.covariate_table, []
    monkeypatch.setattr(Dataset, "covariate_table", lambda self: encoded.append(1) or encode(self))
    df = _table(np.random.default_rng(19)).assign(
        **{f"m{j}": np.random.default_rng(j).normal(size=2000) for j in range(5)})
    given = _given(df, running=["m0", "m1", "distance", "score", "m2", "m3", "m4"])
    tracemalloc.start()
    r, _ = _run(df, given, treatment="grant", outcomes=["income"])
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert r.status == "design", r.reason
    assert "alike in score, m0, m1 and 5 more" in r.reason
    assert r.key_numbers["ci_low"] < 1.0 < r.key_numbers["ci_high"] < r.key_numbers["plain"]
    assert peak < 100e6 and len(encoded) <= 3  # not once per column


@pytest.mark.parametrize("bend", [np.exp, lambda x: x**3])
def test_a_bend_is_not_taken_for_a_jump(bend):
    """Straight lines through all 2,000 rows made -1.3 of a true effect of 1 when income rose
    with the cube of the score, and the interval covered the truth in none of 20 tables."""
    df = _table(np.random.default_rng(22))
    df["income"] += 0.5 * bend(df.score)
    r, _ = _run(df, _given(df), outcomes=["income"])
    assert r.status == "design", r.reason
    assert r.key_numbers["ci_low"] < 1.0 < r.key_numbers["ci_high"] < r.key_numbers["plain"]


def test_a_smaller_jump_gives_fewer_places_not_weaker_ones():
    # 47% instead of 86% change sides at the cutoff. The scan for places found none.
    df = _table(np.random.default_rng(23), n=3000, jump=1.3)
    r, _ = _run(df, _given(df), outcomes=["income"])
    assert r.status == "design", r.reason
    assert r.key_numbers["ci_low"] < 1.0 < r.key_numbers["ci_high"] < r.key_numbers["plain"]


@pytest.mark.parametrize("shuffled", [False, True])
def test_five_rows_of_one_person_are_one_person(shuffled):
    """No cutoff at all, but everybody has one score, one grant and five years of income. The
    same people found the places and measured them: 0.80 of such tables had an answer, and it
    excluded the truth in 0.75."""
    rng = np.random.default_rng(20)
    for _ in range(3):
        df = _table(rng, n=400, jump=0)
        df.insert(0, "person", [f"p{i}" for i in rng.permutation(400)])
        df = df.loc[np.repeat(np.arange(400), 5)].reset_index(drop=True)
        df["income"] += rng.normal(size=2000)
        if shuffled:
            df = df.sample(frac=1, random_state=1).reset_index(drop=True)
        r, _ = _run(df, _given(df), treatment="grant", outcomes=["income"])
        assert r.status == "inconclusive", r.reason
        assert r.key_numbers["n_rows"] == 400


def _repeated(kind, rng):
    """A table of 2,000 rows and how many observations it holds."""
    x, t = rng.normal(size=2000), rng.integers(0, 2, 2000)
    whole, person = np.round(50 + 15 * x), np.repeat(np.arange(400), 5)
    fixed = rng.normal(size=400)[person]
    born = pd.Series(pd.Timestamp("1980-01-01") + pd.to_timedelta(np.round(500 * x), unit="D"))
    income = 40_000 + 10_000 * x
    return {
        "whole numbers": (dict(score=whole), t, 2000),
        "their names": (dict(score=whole, label=[f"s{v:.0f}" for v in whole]), t, 2000),
        "bands of them": (dict(score=x, band=pd.qcut(x, 12).astype(str)), t, 2000),
        **{f"{unit} of birth": (dict(score=dates_to_decimal_years(
            born.dt.to_period(unit[0].upper()).dt.start_time)), t, 2000)
            for unit in ("days", "weeks", "months")},
        "round sums and a few exact ones": (dict(score=np.where(
            np.arange(2000) % 40 == 0, np.round(income), 500 * np.round(income / 500))), t, 2000),
        "logarithms of thousands": (  # the search takes those of a skewed amount
            dict(score=np.log10(1000 * np.round(30 * np.exp(0.8 * x) + 1))), t, 2000),
        "a third at zero": (dict(score=np.where(x < -0.5, 0, x)), t, 2000),
        "people": (dict(score=fixed, person=[f"p{i}" for i in person]), t, 400),
        "people without a name": (dict(score=fixed), t, 400),
        "people with whole numbers": (
            dict(score=np.round(50 + 15 * fixed), person=[f"p{i}" for i in person]), t, 400),
    }[kind]


@pytest.mark.parametrize("kind", ["whole numbers", "their names", "bands of them",
                                  "days of birth", "weeks of birth", "months of birth",
                                  "round sums and a few exact ones", "logarithms of thousands",
                                  "a third at zero", "people", "people without a name",
                                  "people with whole numbers"])
def test_what_counts_as_one_observation(kind):
    rng = np.random.default_rng(24)
    columns, t, n = _repeated(kind, rng)
    order = rng.permutation(2000)
    frame = pd.DataFrame(columns).iloc[order].reset_index(drop=True)
    rows = one_row_each(
        frame, None, t[order].astype(float), frame["score"].to_numpy(dtype=float), rng)
    assert rows.size == n


def test_the_discontinuity_family_hands_over_what_is_needed():
    # Its cutoff, and what else jumps there.
    rng = np.random.default_rng(21)
    df = _table(rng, columns=3)
    df["training"] = 20 + 6 * df.grant + 5 * rng.normal(size=len(df))
    df, _ = typed_frame(df)
    declared = DeclaredInputs(treatment="grant", outcomes=("income",))
    intake, found = study(df, rng=np.random.default_rng(0)), {}
    rdd = RUNNERS["rdd"](df, intake, declared, None, None, np.random.default_rng(1), None, found)
    assert rdd.status == "credible"
    r = run_dee(df, intake, declared, None, None, np.random.default_rng(2), None,
                {"rdd": found["dee"]})
    assert r.status == "design", r.reason
    assert r.diagnostics["cutoffs"] == [found["designs"][0]["where"]]
    assert r.diagnostics["alike_in"] == ["score", "distance", "age", "mood"]
    assert r.diagnostics["left_out"] == ["income", "training"]
    assert r.key_numbers["ci_low"] < 1.0 < r.key_numbers["ci_high"] < r.key_numbers["plain"]


def test_the_distance_of_a_person_is_no_copy_of_the_score():
    """Five rows for each person: every score goes with one distance. The search took the distance
    for the score in other units and left it out, so nothing told the places apart."""
    rng = np.random.default_rng(1)
    df = _table(rng, n=1200)
    df.insert(0, "person", [f"p{i}" for i in rng.permutation(1200)])
    df = df.loc[np.repeat(np.arange(1200), 5)].reset_index(drop=True)
    df["income"] += rng.normal(size=len(df))
    df, _ = typed_frame(df)
    declared = DeclaredInputs(treatment="grant", outcomes=("income",))
    intake, found = study(df, rng=np.random.default_rng(0)), {}
    RUNNERS["rdd"](df, intake, declared, None, None, np.random.default_rng(1), None, found)
    r = run_dee(df, intake, declared, None, None, np.random.default_rng(2), None,
                {"rdd": found["dee"]})
    assert r.status == "design", r.reason
    assert r.diagnostics["alike_in"] == ["score", "distance", "mood"]
    assert r.key_numbers["ci_low"] < 1.0 < r.key_numbers["ci_high"] < r.key_numbers["plain"]


def test_places_where_nobody_follows_the_rule_do_not_count():
    """The rule holds for those who live far away; the others choose for themselves. Eight places
    lie along the cutoff, and only the four far ones can tell the effect of the grant."""
    rng = np.random.default_rng(0)
    near, far = (_table(rng, n=1500, jump=jump) for jump in (0, 3.2))
    df = pd.concat([near.assign(distance=-near.distance.abs()),
                    far.assign(distance=far.distance.abs())], ignore_index=True)
    r, art = _run(df, _given(df), treatment="grant", outcomes=["income"])
    assert r.status == "design" and r.key_numbers["n_places"] == 4, r.reason
    assert not any("−" in label for label in art["labels"]), art["labels"]
    assert r.key_numbers["ci_low"] < 1.0 < r.key_numbers["ci_high"] < r.key_numbers["plain"]


@pytest.mark.parametrize("smooth", [False, True])
def test_without_a_jump_it_says_that_it_cannot_tell(smooth):
    """Coin flips, and a treatment that rises smoothly with the score. Before: "credible" in 10
    of 10 and 11 of 12 tables, because the fit completed."""
    rng = np.random.default_rng(5)
    for _ in range(3):
        df = _table(rng, n=1200, jump=0)
        if smooth:
            pull = df.score + rng.normal(size=1200)
            df["grant"] = (pull > 0).astype(int)
        r, _ = _run(df, _given(df))
        assert r.status == "inconclusive", r.reason
        assert "effect" not in r.key_numbers
        assert "at least 3" in r.reason


def test_a_rule_without_exceptions_leaves_nothing_to_compare():
    """If the score alone decides, no two people alike in the score differ in the grant. The
    learner still returned a "plain comparison", and the family corrected it."""
    df = _table(np.random.default_rng(11), jump=40)
    r, art = _run(df, _given(df))
    assert r.status == "inconclusive"
    assert "hardly any rows alike" in r.reason and "score" in r.reason
    assert not art


def test_a_yes_no_outcome_is_told_in_percentage_points():
    """Before: "hired is 0.36 higher with grant than without ... correct the difference to 0.2"."""
    df = _table(np.random.default_rng(33), n=3000)
    df["hired"] = (df.pop("income") > 0.5).astype(int)
    r, _ = _run(df, _given(df, outcome="hired"), treatment="grant", outcomes=["hired"])
    assert r.status == "design" and 0.1 < r.key_numbers["effect"] < 0.6, r.reason
    assert re.search(r"hired is \d\d percentage points more common with grant than without\. The "
                     r"jumps at \d places along score = 0.2 correct the difference to [\d.]+ "
                     r"percentage points \(95% interval [\d.]+ to [\d.]+\), ", r.reason), r.reason


def test_a_rule_in_two_columns_is_followed_along_its_whole_line():
    """A grant for score + distance >= 0.3. The search looks at the rows around one point of
    that line, 500 here. With those alone 7% of 40 such tables were answered, now all."""
    rng = np.random.default_rng(31)
    df = _table(rng)
    across = (df.score + df.distance - 0.3).to_numpy() / np.sqrt(2)
    drive = rng.normal(size=len(df))
    df["grant"] = (3.2 * ((across >= 0) - 0.5) + 0.9 * drive + 0.6 * rng.normal(size=len(df))
                   > 0).astype(int)
    df["income"] = 0.5 * df.score + df.grant + drive + 0.5 * rng.normal(size=len(df))
    given = _given(df)
    design, point = given["rdd"]["designs"][0], np.array([0.15, 0.15])
    away = np.linalg.norm(df[["score", "distance"]] - point, axis=1)
    design.running, design.where = ["score", "distance"], "score + distance = 0.3"
    design.boundary = SimpleNamespace(
        position=np.where(away <= np.sort(away)[500], across, np.nan), cutoff=0.0, interval=(0, 0),
        running=[Variable(c, c, "numeric", df[c].to_numpy()) for c in ("score", "distance")],
        normal=np.full(2, 0.5**0.5), center=point, scale=np.ones(2), p_corrected=0.0)
    r, _ = _run(df, given, treatment="grant", outcomes=["income"])
    k = r.key_numbers
    assert r.status == "design" and "places along score + distance = 0.3" in r.reason, r.reason
    assert k["n_places"] >= 6 and k["n_rows"] == 2000
    assert k["ci_low"] < 1.0 < k["ci_high"] < k["plain"]
    assert ("All places lie at score + distance = 0.3: if the effect or the error of the plain "
            "comparison depends on the distance from it, the average is off and its interval too "
            "narrow. Only another cutoff could show that.") in r.diagnostics["caveats"]


def test_a_second_column_with_gaps_still_tells_the_places_apart():
    """Three in ten do not report their distance. Before: "no second running variable is left"."""
    rng = np.random.default_rng(70)
    df = _table(rng, columns=3)
    df.loc[rng.random(2000) < 0.3, "distance"] = np.nan
    df.loc[rng.random(2000) < 0.7, "age"] = np.nan  # too few rows would be left
    r, art = _run(df, _given(df), treatment="grant", outcomes=["income"])
    k = r.key_numbers
    assert r.status == "design" and art["labels"][0].startswith("distance near"), r.reason
    assert k["ci_low"] < 1.0 < k["ci_high"] < k["plain"] and k["n_rows"] == df.distance.count()
    assert "The 30% of the rows that do not report distance were left out." in r.reason
    df["age"] = rng.normal(size=2000)  # better a column that every row reports
    r, art = _run(df, _given(df), treatment="grant", outcomes=["income"])
    assert r.key_numbers["n_rows"] == 2000 and art["labels"][0].startswith("age near")
    assert "left out" not in r.reason


def test_one_cutoff_in_one_column_is_one_place():
    df = _table(np.random.default_rng(6), columns=1).drop(columns="mood")
    r, _ = _run(df, _given(df))
    assert r.status == "inconclusive"
    assert ("the jump in grant is clear at 1 place (score = 0.2), and no second running "
            "variable is left along which to divide it") in r.reason


def test_a_second_column_that_jumps_as_well_is_named():
    """In 7 of 60 tables with a score and a distance the distance jumped by chance. The reason said
    only that no second running variable is left, and no word about the distance."""
    df = _table(np.random.default_rng(6), columns=3).drop(columns="mood")
    for also, names in ((["distance", "age"], "distance and age jump"),
                        (["distance"], "distance jumps")):
        r, _ = _run(df, _given(df, also=also), outcomes=["income"])
        assert r.status == "inconclusive"
        assert ("no second running variable is left along which to divide it, since "
                f"{names} there, too; at least 3 are needed") in r.reason
        df = df.drop(columns="age", errors="ignore")


def test_three_cutoffs_in_one_column_are_three_places():
    rng = np.random.default_rng(25)
    df = _table(rng, n=3000, columns=1).drop(columns="mood")
    drive = df.income - 0.5 * df.score - df.grant
    df["score"] = rng.uniform(-3, 3, len(df))
    rule = np.floor((df.score + 3) / 1.5).astype(int) % 2  # on from -1.5, off from 0, on from 1.5
    df["grant"] = (3.2 * (rule - 0.5) + 0.9 * drive + 0.6 * rng.normal(size=3000) > 0).astype(int)
    df["income"] = 0.5 * df.score + df.grant + drive
    r, art = _run(df, _given(df, cutoffs=(-1.5, 0.0, 1.5)), outcomes=["income"])
    assert r.status == "design", r.reason
    assert art["labels"] == ["score = -1.5", "score = 0", "score = 1.5"]
    assert "3 places along the 3 cutoffs of score" in r.reason
    assert "The cutoffs agree" in r.reason and r.key_numbers["p_same_effect"] > 0.05
    assert r.key_numbers["ci_low"] < 1.0 < r.key_numbers["ci_high"]


def _two_rules(rng, n=6000):
    """The grant is likelier from a score of 1 on (a large jump) and from an age of 0 on (a smaller
    one). It gives 1 + 0.6 x score: at the first cutoff 1.6, on average about 1."""
    score, age, drive = rng.normal(size=(3, n))
    grant = (-1.0 + 2.2 * (score >= 1) + 1.3 * (age >= 0) + drive > 0).astype(int)
    return pd.DataFrame({"score": score, "age": age, "grant": grant,
                         "income": (1 + 0.6 * score) * grant + 0.8 * drive + 0.3 * score
                         + 0.7 * rng.normal(size=n)})


def test_an_error_that_is_the_same_on_both_sides_is_not_mentioned():
    df = _table(np.random.default_rng(3))
    r, _ = _run(df, _given(df), treatment="grant", outcomes=["income"])
    assert r.status == "design" and "different amounts" not in r.reason


def test_different_errors_are_named_only_when_they_are_no_noise():
    side = {"cutoff": "score = 0", "effect": 1.0, "plain_error_just_below": 1.4,
            "plain_error_just_above": 2.1}
    for p_same, named in ((0.2, False), (float("nan"), False), (0.01, True)):
        said = where_it_differs([side | {"p_same_error": p_same}], 0.5, None, 2.4, False)
        assert ("wrong by different amounts" in said) is named


def test_of_six_cutoffs_one_looks_odd_by_chance():
    """With six cutoffs and one error everywhere, the page called it different on the two sides of
    one of them in a tenth of the tables."""
    def said(odd):
        return where_it_differs([
            {"cutoff": f"score = {i}", "effect": 1.0, "plain_error_just_below": 1.4,
             "plain_error_just_above": 2.1 + 0.1 * i, "p_same_error": odd if i == 3 else 0.4}
            for i in range(6)], 0.5, None, 2.4, False)

    assert "wrong by different amounts" not in said(0.03)
    assert "wrong by different amounts on the two sides of score = 3" in said(0.005)


def test_an_error_of_the_plain_comparison_may_jump_at_the_cutoff():
    """Below the cutoff the driven get the grant, above it chance decides. The plain comparison is
    wrong by 3.1 below and right above; corrected by one smooth surface, the answer was 1.27 on
    average and right in 21 of 30 tables. Every side has to be corrected by its own error."""
    rng = np.random.default_rng(5)
    n = 8000
    score, age, drive = rng.normal(size=n), rng.uniform(20, 60, n), rng.normal(size=n)
    grant = np.where(score >= 1, rng.random(n) < 0.75, drive > 1.476).astype(int)
    df = pd.DataFrame({"score": score, "age": age, "grant": grant,
                       "income": grant + 1.5 * drive + 0.3 * score + 0.7 * rng.normal(size=n)})
    r, _ = _run(df, _given(df, cutoffs=(1.0,)), treatment="grant", outcomes=["income"])
    k = r.key_numbers
    assert r.status == "design", r.reason
    assert k["plain"] > 3 and k["ci_low"] < 1 < k["ci_high"]
    assert abs(k["debiased"] - 1) < 0.35 and abs(k["effect"] - 1) < 0.35
    said = re.search(r"wrong by different amounts on the two sides of score = 1 \((\S+) just "
                     r"below, (\S+) just above\), so each side was corrected by its own", r.reason)
    below, above = (float(x.replace("−", "-")) for x in said.groups())
    assert below > 2.4 and abs(above) < 0.8


def _at(design, df, column, cutoff):
    """The same design for a cutoff in another column."""
    x = df[column].to_numpy(dtype=float)
    boundary = SimpleNamespace(position=x, cutoff=cutoff, interval=(cutoff, cutoff),
                               running=(Variable(column, column, "numeric", x),), p_corrected=0.0)
    return SimpleNamespace(**{**vars(design), "running": [column], "boundary": boundary,
                              "where": f"{column} = {cutoff:g}"})


def test_cutoffs_in_two_columns_are_used_together():
    """Every place along score = 1 shows about 1.6. Only the other cutoff crosses all scores. In
    19 tables the interval held the average effect 7 times with the best cutoff alone, and 15 times
    with both."""
    df = _two_rules(np.random.default_rng(200))
    given = _given(df, cutoffs=(1.0,))
    given["rdd"]["designs"].append(_at(given["rdd"]["designs"][0], df, "age", 0.0))
    r, art = _run(df, given, treatment="grant", outcomes=["income"])
    k = r.key_numbers
    assert r.status == "design", r.reason
    assert r.diagnostics["cutoffs"] == ["score = 1", "age = 0"]
    assert (f"The jumps at {k['n_places']} places along the cutoffs score = 1 and age = 0"
            in r.reason)
    assert {label.split(", ")[0] for label in art["labels"]} == {"score = 1", "age = 0"}
    assert any("score = 1, age near" in label for label in art["labels"])
    assert k["ci_low"] < 0.95 < k["ci_high"] < 1.6
    # every place, and every cutoff from all rows of its places at once
    places, cutoffs = r.diagnostics["effects_by_place"], r.diagnostics["effects_by_cutoff"]
    assert [p["place"] for p in places] == art["labels"]
    assert [p["effect"] for p in places] == art["tau"]
    assert [c["cutoff"] for c in cutoffs] == ["score = 1", "age = 0"]
    assert sum(c["places"] for c in cutoffs) == k["n_places"]
    assert abs(cutoffs[0]["effect"] - 1.6) < 3 * cutoffs[0]["se"]
    assert abs(cutoffs[1]["effect"] - 0.85) < 3 * cutoffs[1]["se"]
    assert re.search(r"The effect is \S+ at score = 1 and \S+ at age = 0", r.reason)
    assert 0 <= k["p_same_effect"] <= 1
    assert not any("All places lie at" in c for c in r.diagnostics["caveats"])


def test_a_cutoff_in_a_column_that_the_grant_moves_is_not_used():
    """Hours of training jump at the cutoff, so they may be a result of the grant."""
    df = _two_rules(np.random.default_rng(201)).rename(columns={"age": "training"})
    given = _given(df, cutoffs=(1.0,), also=["training"], running=["score", "training"])
    given["rdd"]["designs"].append(_at(given["rdd"]["designs"][0], df, "training", 0.0))
    r, _ = _run(df, given, treatment="grant", outcomes=["income"])
    assert r.diagnostics["cutoffs"] == ["score = 1"]
    assert r.diagnostics["not_used"] == {
        "training = 0": "training itself changes at score = 1, so it may be an effect of grant"}


def test_the_same_cutoff_in_a_copy_of_the_column_counts_once():
    """The search can find one slanted line twice. Shared out between the two copies, the rows above
    one of them came from other scores than those below, and it showed 2.1 instead of 1."""
    df = _two_rules(np.random.default_rng(203))
    df["points"] = df.score + 0.05 * np.random.default_rng(1).normal(size=len(df))
    given = _given(df, cutoffs=(1.0,))
    given["rdd"]["designs"].append(_at(given["rdd"]["designs"][0], df, "points", 1.0))
    r, _ = _run(df, given, treatment="grant", outcomes=["income"])
    assert r.diagnostics["cutoffs"] == ["score = 1"]
    assert r.diagnostics["not_used"] == {
        "points = 1": "it goes along with score = 1 so closely that rows cannot be shared out "
                      "between the two"}


def test_a_cutoff_that_few_rows_report_is_not_used():
    df = _two_rules(np.random.default_rng(202))
    df.loc[np.arange(len(df)) % 3 == 0, "age"] = np.nan
    given = _given(df, cutoffs=(1.0,))
    given["rdd"]["designs"].append(_at(given["rdd"]["designs"][0], df, "age", 0.0))
    r, _ = _run(df, given, treatment="grant", outcomes=["income"])
    assert r.diagnostics["cutoffs"] == ["score = 1"]
    assert r.diagnostics["not_used"] == {"age = 0": "33% of the rows do not report age"}
    # the page shows the caveats; before, the reason was in the file alone
    assert ("The cutoff age = 0 is not used: 33% of the rows do not report age."
            in r.diagnostics["caveats"])


def test_a_treatment_with_many_values_is_left_alone():
    df = _table(np.random.default_rng(7), n=600)
    df["grant"] = df.grant * 100 + df.score.round(1)
    r, _ = _run(df, _given(df))
    assert r.status == "inconclusive"
    assert "either on or off" in r.reason


@pytest.mark.parametrize("given", [None, {"rdd": {}}, {"rdd": {"ds": None, "designs": []}}])
def test_without_a_discontinuity_there_is_nothing_to_check(given):
    """The discontinuity family hands over an empty list when it found none."""
    r, art = _run(_table(np.random.default_rng(8), n=300), given=given)
    assert r.status == "inconclusive" and "no discontinuity" in r.reason and not art


def test_the_survey_runs_it_without_torch(monkeypatch, tmp_path):
    """The computation is plain numpy, so the gp extra is no condition."""
    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a: None
                        if name.split(".")[0] in ("torch", "gpytorch") else real(name, *a))
    monkeypatch.setitem(RUNNERS, "rdd", lambda *a, **k: FamilyResult(
        family="rdd", status="credible", reason="forced (test)"))
    monkeypatch.setitem(RUNNERS, "dee", lambda *a, **k: FamilyResult(
        family="dee", status="design", reason="ran"))
    res = survey(_table(np.random.default_rng(10), n=300), rng=np.random.default_rng(0),
                 out_dir=tmp_path / "out")
    assert res.families["dee"].reason == "ran"
