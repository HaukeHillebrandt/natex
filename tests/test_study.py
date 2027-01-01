"""natex.study() Stage-0 analyst pipeline + IntakeReport (phase llm-analyst task 6).

Contract under test: fixed task order (understand, prepare, search_plan) — the
MockBackend contract; uniform fallback-to-NullBackend policy recorded in
guidance_errors; PrepPlan validated against the real df and applied only by
natex code; subsample seed drawn from the pipeline Generator and stored IN the
plan; outcome-snooping warning is advisory only; explicit-Generator requirement.
"""

import json
import re

import numpy as np
import pandas as pd
import pytest

from natex import Dataset, IntakeReport, PrepPlan, discover, study
from natex.data.parse import typed_frame
from natex.data.synthetic import make_synthetic
from natex.llm import MockBackend, NullBackend
from natex.survey.applicability import resolve_applicability
from natex.survey.families.common import declared_outcomes, outcome_columns, treatment_columns
from natex.survey.registry import DeclaredInputs


def _write_fake_test_score(root, n=60):
    """Fake of the MDRC test-score CSV (columns as tests/test_cli.py; continuous
    posttest as tests/test_llm_null.py so NullBackend yields rdd candidates)."""
    rng = np.random.default_rng(0)
    cols = [
        "ID", "gender", "sped", "frlunch", "esol", "black", "white", "hispanic",
        "asian", "age", "pretest", "cutoff", "treat", "posttest",
    ]
    df = pd.DataFrame({c: rng.integers(0, 2, n) for c in cols})
    df["pretest"] = rng.integers(170, 268, n)
    df["posttest"] = rng.normal(220.0, 20.0, n)
    df["treat"] = (df["pretest"] < 215).astype(int)
    path = root / "RDD_Guide_Dataset_0.csv"
    df.to_csv(path, index=False)
    return path


def _write_synthetic_csv(root):
    """make_synthetic binary-treatment CSV with a decoy binary column 'holiday'
    inserted BEFORE T, so NullBackend ranks a holiday candidate first."""
    ds, _ = make_synthetic(n=400, px=3, pz=2, zeta=6.0, kind="binary", rng=np.random.default_rng(0))
    df = ds.df.copy()
    df.insert(df.columns.get_loc("T"), "holiday", np.random.default_rng(1).integers(0, 2, len(df)))
    path = root / "synthetic.csv"
    df.to_csv(path, index=False)
    return path


def test_rng_required():
    with pytest.raises(ValueError, match="Generator"):
        study(pd.DataFrame({"a": [1.0, 2.0]}))


def test_null_end_to_end_fake_test_score(tmp_path):
    csv = _write_fake_test_score(tmp_path)
    out = tmp_path / "out"
    report = study(csv, context="MDRC test score demo", rng=np.random.default_rng(0), out=out)

    assert (out / "intake_report.json").exists()
    assert (out / "prep_plan.json").exists()
    log_path = out / "guidance_log.jsonl"
    assert log_path.exists()
    lines = [json.loads(ln) for ln in log_path.read_text().splitlines() if ln.strip()]
    assert [e["task"] for e in lines] == ["understand", "prepare", "search_plan"]
    assert all(e["backend"] == "null" for e in lines)

    assert report.understanding.shape == "cross-section"
    assert report.source == str(csv)
    assert report.guidance_log_path == str(log_path)
    note, = report.guidance_errors  # the context was given, and nobody could read it
    assert "context" in note and "not used" in note
    assert all(option in note for option in ("--backend", "--treatment", "--outcome", "--cutoff"))
    assert study(csv, rng=np.random.default_rng(0)).guidance_errors == []
    treatments = [c.treatment for c in report.search_plan.candidates]
    assert "treat" in treatments

    loaded = IntakeReport.load(out / "intake_report.json")
    assert loaded.search_plan == report.search_plan
    assert loaded.prep_plan == report.prep_plan
    assert loaded.understanding == report.understanding

    ranked = report.search_plan.ranked()
    idx = next(i for i, c in enumerate(ranked) if c.treatment == "treat")
    ds = report.prepare(candidate=idx)
    assert isinstance(ds, Dataset)
    assert ds.spec.treatment == "treat"
    assert ds.n > 0
    # loaded report has _df=None but source is an existing csv path
    ds2 = IntakeReport.load(out / "intake_report.json").prepare(candidate=idx)
    assert ds2.spec.treatment == "treat"

    with pytest.raises(ValueError, match="candidate"):
        report.prepare(candidate=len(ranked))


def test_determinism_same_seed_same_json(tmp_path):
    csv = _write_fake_test_score(tmp_path)
    r1 = study(csv, context="ctx", rng=np.random.default_rng(0))
    r2 = study(csv, context="ctx", rng=np.random.default_rng(0))
    assert r1.to_json() == r2.to_json()


def test_issue_33_saved_report_replays_relative_source_from_another_directory(
    tmp_path, monkeypatch
):
    """Issue #33: study() serialized a relative CSV source verbatim and
    prepare() resolved it against the CURRENT working directory, so a saved
    report could not use its advertised recorded-source fallback after a
    chdir. The report now also records the resolved absolute path for replay
    while ``source`` keeps the user's original spelling for display."""
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    _write_fake_test_score(a)
    monkeypatch.chdir(a)
    report = study("RDD_Guide_Dataset_0.csv", rng=np.random.default_rng(0), out="out")
    assert report.source == "RDD_Guide_Dataset_0.csv"  # original spelling, for display

    loaded = IntakeReport.load(a / "out" / "intake_report.json")
    monkeypatch.chdir(b)
    ds = loaded.prepare()
    assert isinstance(ds, Dataset)
    assert ds.n > 0

    # a report saved by an OLDER natex (no resolved path) still resolves the
    # relative source against the cwd, exactly as before
    payload = json.loads((a / "out" / "intake_report.json").read_text())
    payload.pop("source_resolved", None)
    legacy = a / "out" / "legacy_report.json"
    legacy.write_text(json.dumps(payload))
    monkeypatch.chdir(a)
    assert IntakeReport.load(legacy).prepare().n > 0


def test_mock_prepare_fallback_to_null(tmp_path):
    csv = _write_synthetic_csv(tmp_path)
    mock = MockBackend([
        {"shape": "cross-section"},
        {"version": 1, "drop_cols": ["no_such_column"]},
        {"candidates": [{"design": "rdd", "treatment": "T", "outcome": "y",
                         "forcing": ["x0"]}], "budget": {}},
    ])
    report = study(csv, guidance=mock, rng=np.random.default_rng(0))
    matching = [e for e in report.guidance_errors if re.search(r"prepare:.*unknown", e)]
    assert len(matching) == 1
    # the applied plan is the Null one (profile-only: nothing to drop here)
    assert report.prep_plan.drop_cols == []
    assert report.prep_plan.filters == []
    assert report.prep_plan.subsample is None
    # the run still completed with the mock search plan
    assert report.search_plan.candidates[0].treatment == "T"


def test_mock_prepare_failure_strict_raises(tmp_path):
    csv = _write_synthetic_csv(tmp_path)
    mock = MockBackend([
        {"shape": "cross-section"},
        {"version": 1, "drop_cols": ["no_such_column"]},
    ])
    with pytest.raises(ValueError, match="prepare"):
        study(csv, guidance=mock, rng=np.random.default_rng(0), strict=True)


def test_mock_search_plan_bogus_candidate_dropped(tmp_path):
    csv = _write_synthetic_csv(tmp_path)
    mock = MockBackend([
        {"shape": "cross-section"},
        {"version": 1},
        {"candidates": [
            {"design": "rdd", "treatment": "T", "outcome": "y", "forcing": ["x0", "x1"],
             "priority": 0},
            {"design": "rdd", "treatment": "T", "outcome": "y", "forcing": ["bogus_col"],
             "priority": 1},
        ], "budget": {}},
    ])
    report = study(csv, guidance=mock, rng=np.random.default_rng(0))
    assert len(report.search_plan.candidates) == 1
    assert report.search_plan.candidates[0].forcing == ["x0", "x1"]
    dropped = [e for e in report.guidance_errors if "bogus_col" in e]
    assert len(dropped) == 1 and "search_plan" in dropped[0]


def test_mock_ranks_truth_first_null_ranks_decoy(tmp_path):
    csv = _write_synthetic_csv(tmp_path)
    mock = MockBackend([
        {"shape": "cross-section", "treatments": [{"column": "T", "reason": "known"}]},
        {"version": 1},
        {"candidates": [
            {"design": "rdd", "treatment": "T", "outcome": "y", "forcing": ["x0", "x1"],
             "priority": 0},
            {"design": "rdd", "treatment": "holiday", "outcome": "y", "forcing": ["x0"],
             "priority": 1},
        ], "budget": {}},
    ])
    informed = study(csv, guidance=mock, rng=np.random.default_rng(0))
    assert informed.search_plan.ranked()[0].treatment == "T"
    # Null on the same csv ranks the decoy first (guards task-10 eval discrimination)
    blind = study(csv, rng=np.random.default_rng(0))
    assert blind.search_plan.ranked()[0].treatment == "holiday"


def test_null_chain_consistent_when_prepare_drops_guessed_columns(tmp_path):
    """Dogfood regression (Fitbit run): when the preparation drops a column that the first
    step guessed to be the treatment, the search plan must be built from the columns that
    are left, so no surviving candidate references a dropped column and the fallback never
    returns the identical invalid plan."""
    class Drops(NullBackend):
        def complete(self, request):
            answer = super().complete(request)
            if request.task == "prepare":
                answer.content["drop_cols"] = ["T"]
            return answer

    csv = _write_synthetic_csv(tmp_path)
    report = study(csv, guidance=Drops(), rng=np.random.default_rng(0))
    assert "T" in [g.column for g in report.understanding.treatments]
    assert {c.treatment for c in report.search_plan.candidates} == {"holiday"}
    assert not any("unknown columns" in e for e in report.guidance_errors)


def test_statistical_settings_never_come_from_guidance(tmp_path):
    """A suggestion of k = 30 changed a p-value from .15 to .40. A backend may say what to
    look at first; how it is tested is not its business."""
    csv = _write_synthetic_csv(tmp_path)
    candidate = {"design": "rdd", "treatment": "T", "outcome": "y", "forcing": ["x0"]}
    mock = MockBackend([{"shape": "cross-section"}, {}, {
        "candidates": [candidate], "budget": {"k": 30, "q": 19, "max_configs": 1}}])
    report = study(csv, context="read by the mock", guidance=mock, rng=np.random.default_rng(0))
    own = study(csv, rng=np.random.default_rng(0))
    assert report.search_plan.budget == own.search_plan.budget
    assert own.search_plan.budget == {"k": 50, "q": 99, "coarse": False, "n_coarse": 2000}
    note, = report.guidance_errors
    assert "k, max_configs, q" in note and "not used" in note
    assert own.guidance_errors == []


def test_declared_outcomes_come_first_and_no_guess_removes_them():
    """An analyst named two outcomes and the whole plan was thrown away; a duration that looks
    like a year could not be an outcome even when it was the only one named."""
    rng = np.random.default_rng(0)
    df = pd.DataFrame({
        "score": rng.normal(size=80), "treated": rng.integers(0, 2, 80),
        "year": rng.integers(1990, 2020, 80), "employed": rng.integers(0, 2, 80),
        "wage": rng.normal(size=80), "country": rng.choice(["fr", "de"], 80)})
    roles = {"employed": "outcome", "year": "outcome", "country": "outcome"}
    mock = MockBackend([
        {"shape": "cross-section", "outcomes": [{"column": "wage"}, {"column": "employed"}]},
        {"column_roles": roles}, {"candidates": []}])
    report = study(df, guidance=mock, rng=np.random.default_rng(0))
    assert report.prep_plan.column_roles == roles
    frame = typed_frame(df)[0]
    country, = [c for c in frame if c.startswith("country = ")]
    assert report.outcome_candidates(frame) == ["employed", "year", country, "wage"]
    assert outcome_columns(report, frame) == ["employed", "year", country, "wage", "treated"]
    assert outcome_columns(report, frame, DeclaredInputs(outcomes=["wage"])) == ["wage"]


def test_columns_made_from_a_category_share_its_role():
    """"country = fr" is as much an outcome as country, so it explains no treatment."""
    rng = np.random.default_rng(0)
    df = pd.DataFrame({
        "score": rng.normal(size=90), "treated": rng.integers(0, 2, 90),
        "wage": rng.normal(size=90),
        "country": rng.choice(["fr", "de"], 90), "city": rng.choice(["a", "b", "c"], 90),
        "tier": rng.choice(["gold", "tin", "zinc"], 90)})
    mock = MockBackend([{"shape": "cross-section"},
                        {"column_roles": {"country": "outcome", "city": "ignore"}},
                        {"candidates": [{"design": "rdd", "treatment": "treated",
                                         "outcome": "wage", "forcing": ["score"]}]}])
    report = study(df, guidance=mock, rng=np.random.default_rng(0))
    frame = typed_frame(df)[0]
    made = {c for c in frame if c.startswith("country = ")}
    assert report.known_outcomes() == {"country"} | made and len(made) == 1
    covariates = report.prepare(df).spec.covariates
    assert "score" in covariates and "tier" in covariates
    assert not [c for c in covariates if c.startswith(("country", "city"))]


def test_the_other_values_of_an_outcome_explain_no_treatment():
    """With "tier = gold" as an outcome, tier itself stayed among the controls: the search for
    the treatment read the outcome of another design."""
    rng = np.random.default_rng(0)
    df = pd.DataFrame({
        "score": rng.normal(size=90), "treated": rng.integers(0, 2, 90),
        "wage": rng.normal(size=90),
        "tier": rng.choice(["gold", "tin", "zinc"], 90)})
    first = {"design": "rdd", "treatment": "treated", "outcome": "wage", "forcing": ["score"]}
    for roles, more in (({"tier = gold": "outcome"}, []),
                        ({}, [{**first, "outcome": "tier = gold"}])):
        mock = MockBackend([{"shape": "cross-section"}, {"column_roles": roles},
                            {"candidates": [first, *more]}])
        report = study(df, guidance=mock, rng=np.random.default_rng(0))
        assert report.prepare(df).spec.covariates == ["score"]
    declared = {"tier", "tier = gold", "tier = tin", "tier = zinc"}
    mock = MockBackend([{"shape": "cross-section"}, {"column_roles": {"tier = tin": "outcome"}},
                        {"candidates": [first]}])
    report = study(df, guidance=mock, rng=np.random.default_rng(0))
    assert report.known_outcomes() == declared == declared_outcomes(report)


def _tiers(n: int = 120) -> pd.DataFrame:
    """A tier that starts at 60 points, a trial arm in words, and an ordinary yes/no column."""
    rng = np.random.default_rng(0)
    points = rng.uniform(0, 100, n)
    return pd.DataFrame({
        "points": points, "wage": rng.normal(size=n), "member": rng.integers(0, 2, n),
        "tier": np.where(points > 60, "gold", rng.choice(["tin", "zinc"], n)),
        "arm": rng.choice(["drug", "placebo"], n)})


def test_a_value_of_a_category_is_tried_along_every_number():
    """The rules took the first number for the outcome, so nobody asked whether "tier = gold"
    starts at 60 points; and what a language model did not think of was never tried."""
    df = _tiers().drop(columns="arm")
    forgot = MockBackend([{"shape": "cross-section"}, {}, {"candidates": [
        {"design": "rdd", "treatment": "member", "outcome": "wage", "forcing": ["points"]}]}])
    for guidance in (None, forgot):
        first, *plan = study(
            df, guidance=guidance, rng=np.random.default_rng(0)
        ).search_plan.ranked()
        assert first.treatment == "member"
        assert {c.treatment for c in plan} == {"tier = gold", "tier = tin", "tier = zinc"}
        assert all(c.forcing == ["points", "wage"] and c.outcome is None for c in plan)


@pytest.mark.parametrize("instrument", ["lottery", "lottery = won", "tier", "arm_a"])
def test_an_instrument_in_words_is_not_its_own_treatment(instrument):
    """A lottery written "won" and "lost" was also a treatment and an outcome of itself, so
    half of the comparisons it was corrected for were none. Drawing one arm of a trial means
    not drawing another, which is no effect either."""
    df = pd.DataFrame({"lottery": ["won", "lost"] * 60, "tier": ["gold", "tin", "zinc"] * 40,
                       "arm_a": [1, 0, 0] * 40, "arm_b": [0, 1, 0] * 40,
                       "school": [0, 1, 1, 0] * 30,
                       "score": np.random.default_rng(0).normal(size=120)})
    frame, _ = typed_frame(df)
    report = study(df, rng=np.random.default_rng(0))
    source = instrument.split(" = ")[0].removesuffix("_a")
    named = [*treatment_columns(report, frame, exclude=[instrument]),
             *outcome_columns(report, frame, exclude=[instrument])]
    assert "school" in named and "score" in named and not [c for c in named if source in c]


def test_an_analyst_can_name_a_category_by_its_own_name():
    """A treatment called arm, with the words drug and placebo, ended in "could not convert
    string to float"."""
    ask = [{"design": "rdd", "treatment": "arm", "outcome": "wage", "forcing": ["points"]},
           {"design": "rdd", "treatment": "member", "outcome": "arm", "forcing": ["points"]},
           {"design": "rdd", "treatment": "note", "outcome": "wage", "forcing": ["points"]},
           {"design": "rdd", "treatment": "member", "outcome": "wage", "forcing": ["tier"]}]
    df = _tiers().assign(note=[f"text {i}" for i in range(120)])
    mock = MockBackend([{"shape": "cross-section", "outcomes": [{"column": "arm"}]}, {},
                        {"candidates": ask}])
    report = study(df, guidance=mock, rng=np.random.default_rng(0))
    named = [(c.treatment, c.outcome) for c in report.search_plan.ranked()]
    assert named[:2] == [("arm = drug", "wage"), ("member", "arm = drug")]
    assert set(report.prepare(candidate=0).T) == set(report.prepare(candidate=1).y) == {0.0, 1.0}
    assert report.outcome_candidates(typed_frame(df)[0]) == ["arm = drug"]
    dropped = [e for e in report.guidance_errors if "dropped candidate" in e]
    assert len(dropped) == 2 and "note" in dropped[0] and "tier" in dropped[1]
    assert all("text" in e for e in dropped)


def test_a_table_without_a_treatment_says_what_is_missing():
    df = pd.DataFrame({"x": np.arange(50.0), "dose": np.arange(50) % 3 * 1.5,
                       "y": np.random.default_rng(0).normal(size=50)})
    report = study(df, rng=np.random.default_rng(0))
    note, = report.guidance_errors
    assert note.startswith("nothing to search with a treatment: no column has exactly two values")
    assert "dose comes closest with 3" in note and "natex sweep" in note
    with pytest.raises(ValueError, match="dose comes closest with 3"):
        report.prepare()


def test_time_alone_is_nothing_to_jump_along():
    """One row per day with a policy, but no other units and no other number to compare with."""
    df = pd.DataFrame({"date": pd.date_range("2020-01-01", periods=80),
                       "policy": (np.arange(80) > 40).astype(int)})
    report = study(df, rng=np.random.default_rng(0))
    note, = report.guidance_errors
    assert "apart from the time (date) no number has 6 different values" in note
    plans, _ = resolve_applicability(report.profile, None, DeclaredInputs(), None)
    assert not plans["rdd"].run and "apart from the time (date)" in plans["rdd"].reason


def test_columns_that_an_analyst_drops_are_listed_with_the_reason(tmp_path):
    mock = MockBackend([{"shape": "cross-section"}, {"drop_cols": ["x2"]}, {"candidates": []}])
    df = pd.read_csv(_write_synthetic_csv(tmp_path)).assign(always=1)
    report = study(df, guidance=mock, rng=np.random.default_rng(0))
    assert report.profile.not_scanned == {
        "x2": "dropped by the preparation plan", "always": "the same value in every row"}


def test_a_report_of_another_version_is_refused_in_plain_words(tmp_path):
    study(_write_synthetic_csv(tmp_path), rng=np.random.default_rng(0), out=tmp_path)
    path = tmp_path / "intake_report.json"
    old = json.loads(path.read_text())
    old["profile"]["columns"][0]["first_valid_index"] = 0
    path.write_text(json.dumps(old))
    with pytest.raises(ValueError, match="another version of natex.*run natex study again"):
        IntakeReport.load(path)


def test_a_cutoff_is_found_in_a_running_variable_with_gaps():
    """Permits at emissions 25 were found with 53% of the emissions known and not with 47%:
    the column was gone, and the report did not say so."""
    rng = np.random.default_rng(0)
    n = 500
    emissions = rng.uniform(0, 50, n)
    df = pd.DataFrame({
        "emissions": np.where(rng.random(n) < 0.6, np.nan, emissions),
        "permit": (rng.random(n) < np.where(emissions >= 25, 0.95, 0.05)).astype(int),
        "staff": rng.poisson(40, n),
    })
    report = study(df, rng=np.random.default_rng(0))
    rep = discover(report.prepare(candidate=0), search_plan=report.search_plan,
                   profile=report.profile, design="rdd", rng=np.random.default_rng(1),
                   budget={"q": 19, "k": 40}, known_outcomes=set())
    best = rep.best()
    assert best.candidate.forcing == ["emissions"] and best.p_value <= 0.05
    assert best.n_rows_used == df.emissions.notna().sum()  # and the other column uses all rows
    assert {r.n_rows_used for r in rep.configs if r.candidate.forcing == ["staff"]} == {n}
    assert abs(best.summary["center_z"][0] - 25) < 3


def test_prepare_covariates_respect_ignore_time_unit_roles(tmp_path):
    """Dogfood regression (Fitbit run): prep-plan column roles were validated
    but never consumed — ``ignore``/``time``/``unit`` columns leaked into the
    covariate set (and hence the placebo battery and listwise deletion)."""
    csv = _write_synthetic_csv(tmp_path)
    mock = MockBackend([
        {"shape": "cross-section"},
        {"version": 1, "column_roles": {"holiday": "ignore", "x2": "time"}},
        {"candidates": [{"design": "rdd", "treatment": "T", "outcome": "y",
                         "forcing": ["x0"]}], "budget": {}},
    ])
    report = study(csv, guidance=mock, rng=np.random.default_rng(0))
    ds = report.prepare(candidate=0)
    assert "holiday" not in ds.spec.covariates  # role: ignore
    assert "x2" not in ds.spec.covariates  # role: time, unused by the candidate
    assert "x0" in ds.spec.covariates  # the candidate's own forcing stays


def test_issue_7_prepare_reserves_every_known_outcome(tmp_path):
    """Issue #7: prepare(candidate=0) excluded only the CURRENT candidate's
    outcome, so another candidate's outcome leaked into the covariates — it
    fed the treatment background model and a single NaN in it silently
    listwise-deleted scan rows. Role-declared outcomes leaked the same way."""
    csv = _write_synthetic_csv(tmp_path)
    mock = MockBackend([
        {"shape": "cross-section"},
        {"version": 1, "column_roles": {"x2": "outcome"}},
        {"candidates": [
            {"design": "rdd", "treatment": "T", "outcome": "y", "forcing": ["x0"],
             "priority": 0},
            {"design": "rdd", "treatment": "T", "outcome": "x1", "forcing": ["x0"],
             "priority": 1},
        ], "budget": {}},
    ])
    report = study(csv, guidance=mock, rng=np.random.default_rng(0))
    ds = report.prepare(candidate=0)
    assert ds.spec.outcome == "y"
    assert "x1" not in ds.spec.covariates  # candidate 1's outcome
    assert "x2" not in ds.spec.covariates  # role-declared outcome
    assert "x0" in ds.spec.covariates
    # a NaN in the other candidate's outcome must not delete scan rows
    df = pd.read_csv(csv)
    df.loc[0, "x1"] = np.nan
    assert report.prepare(df=df, candidate=0).n == len(df)
    # the candidate's own outcome still rides along in the frame for estimation
    assert "y" in report.prepare(df=df, candidate=0).df.columns


def test_issue_7_candidate_role_wins_over_foreign_outcome(tmp_path):
    """Issue #7: a column that is another candidate's outcome but THIS
    candidate's forcing keeps the forcing role (forcing must stay a subset of
    the covariates); the collision is recorded as an advisory warning only."""
    csv = _write_synthetic_csv(tmp_path)
    mock = MockBackend([
        {"shape": "cross-section"},
        {"version": 1},
        {"candidates": [
            {"design": "rdd", "treatment": "T", "outcome": "y", "forcing": ["x0", "x1"],
             "priority": 0},
            {"design": "rdd", "treatment": "T", "outcome": "x1", "forcing": ["x0"],
             "priority": 1},
        ], "budget": {}},
    ])
    report = study(csv, guidance=mock, rng=np.random.default_rng(0))
    ds = report.prepare(candidate=0)
    assert "x1" in ds.spec.forcing
    assert "x1" in ds.spec.covariates  # the candidate's own role wins
    warnings = [e for e in report.guidance_errors if "'x1'" in e and "collision" in e]
    assert len(warnings) == 1
    report.prepare(candidate=0)  # repeated calls never duplicate the warning
    assert [e for e in report.guidance_errors if "collision" in e] == warnings


def test_snooping_warning_advisory_only(tmp_path):
    csv = _write_synthetic_csv(tmp_path)
    mock = MockBackend([
        {"shape": "cross-section"},
        {"version": 1, "filters": [{"col": "y", "op": ">", "value": 0.0}]},
        {"candidates": [{"design": "rdd", "treatment": "T", "outcome": "y",
                         "forcing": ["x0"]}], "budget": {}},
    ])
    report = study(csv, guidance=mock, rng=np.random.default_rng(0))
    warnings = [e for e in report.guidance_errors if "outcome" in e and "snooping" in e]
    assert warnings and "'y'" in warnings[0]
    # warning only: the plan was still applied
    assert report.prep_plan == PrepPlan.model_validate(
        {"version": 1, "filters": [{"col": "y", "op": ">", "value": 0.0}]}
    )
    assert any(ln.startswith("filter y > 0.0") for ln in report.prep_log)


def test_filters_name_values_as_the_table_writes_them():
    """Reading turns dates, answers and two arms into numbers. An analyst who kept arm 1 got
    arm 2 instead, "Yes" left no row, and a date ended in a Python error."""
    rng = np.random.default_rng(0)
    n = 400
    when = pd.date_range("2005-01-01", periods=n, freq="W")
    income = rng.normal(30_000, 5_000, n).round()
    df = pd.DataFrame({
        "when": when.strftime("%Y-%m-%d"), "member": rng.choice(["Yes", "No"], n),
        "arm": rng.integers(1, 3, n), "tier": rng.choice(["gold", "tin", "Tin", "zinc "], n),
        "income": [f"${v:,.0f}" for v in income], "x": rng.normal(size=n)})

    def filtered(col, op, value):
        plan = {"filters": [{"col": col, "op": op, "value": value}]}
        return study(df, guidance=MockBackend([{"shape": "cross-section"}, plan, {}]),
                     rng=np.random.default_rng(0))

    for col, op, value, keep in [
        ("when", ">=", "2010-01-01", when >= "2010-01-01"),
        ("when", "<", 2010, when < "2010-01-01"),
        ("member", "==", "Yes", df["member"] == "Yes"),
        ("member", "in", [False], df["member"] == "No"),
        ("arm", "in", [1], df["arm"] == 1), ("arm", ">=", 2, df["arm"] == 2),
        ("tier", "!=", "tin", ~df["tier"].isin(["tin", "Tin"])),
        ("tier", "in", ["zinc ", "GOLD"], df["tier"].isin(["zinc ", "gold"])),
        ("income", ">", "$30,000", income > 30_000),
    ]:
        report = filtered(col, op, value)
        assert report.prep_log[0].endswith(f"{n} -> {keep.sum()} rows")
        rows = report.prep_plan.apply(typed_frame(df)[0])[0]
        assert rows["x"].tolist() == df["x"][np.asarray(keep)].tolist(), (col, value)
    for col, op, value, why in [
        ("income", ">", "a lot", "neither a number nor a date: 'a lot'"),
        ("x", ">", [1, 2], "neither a number nor a date: [1, 2]"),
        ("tier", ">", 3, "filter tier > 3: the column holds text"),
        ("x", ">", 1e9, "no row passes the filters"),
    ]:
        report = filtered(col, op, value)
        assert why in report.guidance_errors[0] and report.prep_plan.filters == []
        assert report.prep_log == []
