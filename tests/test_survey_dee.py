"""The DEE family of the survey: a check of the discontinuity result, never a finding of its own.

Rates quoted in comments are shares of simulated tables, before and after the repair.
"""

import importlib.util
import tracemalloc

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from natex.data.parse import typed_frame
from natex.data.spec import Dataset, DatasetSpec
from natex.dee import voronoi_knn_repair
from natex.intake.analyst import study
from natex.rdd.lord3 import Discovery
from natex.survey import survey
from natex.survey.families import RUNNERS
from natex.survey.families import dee as dee_family
from natex.survey.families.common import FamilyResult
from natex.survey.families.dee import run_dee
from natex.survey.registry import DeclaredInputs

_RUNNING = ["score", "distance", "age", "height", "rooms"]
NULL = np.full(19, 11.0)  # best scores of scans without a jump have their 95% point near 11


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


def _given(df, forcing=None, covariates=(), **more):
    """What the survey hands over: the best configuration of the discontinuity family."""
    forcing = forcing or [c for c in df.columns if c in _RUNNING]
    ds = Dataset(df, DatasetSpec(treatment="grant", outcome="income",
                                 forcing=forcing, covariates=[*forcing, *covariates]))
    return {"rdd": {"ds": ds, "k": 50, "degree": 1, "null_max": NULL, **more}}


def _run(df, given=None, seed=0, **declared):
    df, _ = typed_frame(df)
    rng = np.random.default_rng(seed)
    art = {} if given is None else dict(given)
    r = run_dee(df, study(df, rng=rng), DeclaredInputs(**declared), None, None, rng, None, art)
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
    assert k["n_places"] >= 3 and k["n_experiments_used"] >= k["n_places"]
    assert "not separate evidence" in r.reason
    assert f"income is {k['plain']:.2g} higher with grant than without" in r.reason
    assert f"correct the difference to {k['effect']:.2g} (95% interval" in r.reason
    assert "of the plain difference has other causes" in r.reason


def test_the_headline_is_the_estimate_the_model_weights_choose(corrected):
    # Before: the mean of the debiasing model alone, without an interval, whatever its weight.
    k = corrected[0].key_numbers
    w = k["w_debias"]
    assert k["effect"] == pytest.approx(w * k["debiased"] + (1 - w) * k["direct"])
    assert k["ci_high"] - k["effect"] == pytest.approx(k["effect"] - k["ci_low"])
    assert k["se"] > 0.05


def test_the_artifacts_hold_what_a_figure_needs(corrected):
    r, art = corrected
    n = r.key_numbers["n_experiments_used"]
    for key in ("tau", "se", "plain", "labels"):
        assert len(art[key]) == n
    assert np.mean(art["plain"]) > np.mean(art["tau"]) + 0.8  # the gap the figure shows
    assert art["labels"][0].startswith("score = ")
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


def test_it_checks_the_configuration_it_is_given(monkeypatch):
    # Before: the first candidate of the search plan, scanned again, whatever had been found.
    df = _table(np.random.default_rng(2)).assign(
        member=np.random.default_rng(3).integers(0, 2, 2000))
    monkeypatch.setattr(dee_family, "rdd_dataset", lambda *a: pytest.fail("ignored what it got"))
    monkeypatch.setattr(dee_family, "lord3_scan", lambda *a, **k: pytest.fail("scanned again"))
    r, art = _run(df, _given(df.drop(columns="member"), k=40))
    assert (art["treatment"], r.diagnostics["k"]) == ("grant", 40)
    assert r.diagnostics["forcing"] == ["score", "distance"]


def test_every_outcome_is_answered():
    df = _table(np.random.default_rng(4))
    r, art = _run(df, _given(df))
    answers = {a["outcome"]: a for a in r.diagnostics["outcomes"]}
    assert set(answers) == {"income", "mood"}
    assert art["outcome"] == "income"  # the outcome of the discontinuity result leads
    assert answers["mood"]["ci_low"] < 0 < answers["mood"]["ci_high"]
    a = answers["income"]  # both intervals hold together: 97.5% each
    assert (a["ci_high"] - a["ci_low"]) / a["se"] == pytest.approx(
        2 * stats.t.isf(0.0125, a["n_experiments_used"] - 1))


def _with_spending(rng):
    """The grant moves a second outcome, and nothing in the table says that it is one."""
    df = _table(rng)
    drive = df.income - 0.5 * df.score - df.grant
    return df.assign(spending=0.9 * df.grant + 0.5 * drive + 0.4 * rng.normal(size=len(df)))


def test_a_second_outcome_is_not_held_against_a_place():
    # Before: a place counted as unbalanced for income when spending jumped there as well.
    df = _with_spending(np.random.default_rng(102))
    given = _given(df, forcing=["score", "distance"], covariates=["spending", "mood"])
    r, art = _run(df, given, seed=2)
    assert {"income", "spending"} <= {a["outcome"] for a in r.diagnostics["outcomes"]}
    assert art["outcome"] == "income"


def test_finding_a_place_reads_no_outcome_even_if_none_is_declared():
    # Before: spending served as a predictor of the treatment in the search for jumps.
    df = _with_spending(np.random.default_rng(14))
    shuffled = df.copy()
    order = np.random.default_rng(0).permutation(len(df))
    shuffled[["income", "spending", "mood"]] = df[["income", "spending", "mood"]].to_numpy()[order]
    counts = []
    for table in (df, shuffled):
        given = _given(table, forcing=["score", "distance"], covariates=["spending", "mood"])
        r, _ = _run(table, given)
        counts.append([r.key_numbers[k] for k in ("n_candidates", "n_experiments")]
                      + [a["n_places"] for a in r.diagnostics["outcomes"]])
    assert counts[0] == counts[1]


def test_with_many_outcomes_the_clearest_are_checked(monkeypatch):
    # A full check takes a second or two, and a wide table has hundreds of columns.
    monkeypatch.setattr(dee_family, "MAX_OUTCOMES", 2)
    rng = np.random.default_rng(12)
    df = _with_spending(rng)
    noise = {f"m{j}": rng.normal(size=len(df)) for j in range(3)}
    df = df.assign(**noise)[["mood", *noise, "spending", "income", "score", "distance", "grant"]]
    r, _ = _run(df, _given(df, forcing=["score", "distance"]))
    assert {a["outcome"] for a in r.diagnostics["outcomes"]} == {"income", "spending"}
    assert set(r.diagnostics["not_computed"]) == {"mood", *noise}
    assert r.key_numbers["n_outcomes"] == 6  # the intervals allow for all that were looked at
    k = r.key_numbers
    assert (k["ci_high"] - k["ci_low"]) / k["se"] == pytest.approx(
        2 * stats.t.isf(0.025 / 6, k["n_experiments_used"] - 1))


def test_places_where_something_else_jumps_do_not_count():
    # People above the cutoff are older as well, so the jump in income mixes the two.
    rng = np.random.default_rng(13)
    df = _table(rng)
    df["age"] = 40 + 15 * (df.score >= 0.2) + 10 * rng.normal(size=len(df))
    given = _given(df, forcing=["score", "distance"], covariates=["age"])
    r, _ = _run(df, given, outcomes=["income"])
    assert r.status == "inconclusive"
    assert "of them age jumps as well" in r.reason
    assert r.key_numbers["n_places"] < 3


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


def test_one_cutoff_in_one_column_is_one_place():
    df = _table(np.random.default_rng(6), columns=1)
    r, _ = _run(df, _given(df))
    assert r.status == "inconclusive"
    assert r.key_numbers["n_places"] < 3


def test_a_treatment_with_many_values_is_left_alone():
    df = _table(np.random.default_rng(7), n=600)
    df["grant"] = df.grant * 100 + df.score.round(1)
    r, _ = _run(df, _given(df))
    assert r.status == "inconclusive"
    assert "either on or off" in r.reason


def test_without_a_handover_it_scans_the_table_itself():
    df = _table(np.random.default_rng(8))
    r, art = _run(df, treatment="grant", outcomes=["income"])
    assert r.status == "design", r.reason
    assert art["treatment"] == "grant" and r.key_numbers["ci_high"] < r.key_numbers["plain"]
    assert r.diagnostics["forcing"] == ["score", "distance", "mood"]  # but never the outcome


def _along_the_cutoff(ds, **options):
    """Four places at a score of 0.2, given instead of searched."""
    z, cutoff = ds.Z_std, (0.2 - ds.Z[:, 0].mean()) / ds.Z[:, 0].std()
    found = []
    for distance in (-1.5, -0.5, 0.5, 1.5):
        center = int(np.argmin((z[:, 0] - cutoff) ** 2 + (z[:, 1] - distance) ** 2))
        near = np.argsort(((z - z[center]) ** 2).sum(axis=1))[:50]
        found.append(Discovery(center, 50, 20.0, np.eye(z.shape[1])[0], near,
                               z[near, 0] >= z[center, 0]))
    return voronoi_knn_repair(ds, found, m_prime=4)


def test_five_columns_need_no_lattice(monkeypatch):
    # Before: 8^5 lattice points and their covariance matrix, 8.6 GB.
    df = _table(np.random.default_rng(9), columns=5)
    monkeypatch.setattr(dee_family, "honest_experiments", _along_the_cutoff)
    tracemalloc.start()
    r, _ = _run(df, _given(df), outcomes=["income"])
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert r.status == "design", r.reason  # the surfaces were fitted
    assert peak < 100e6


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
